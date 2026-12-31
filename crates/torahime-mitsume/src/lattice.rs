use rustc_hash::FxHashMap;

use crate::dict::{Dictionary, UserLexicon};

pub const NO_RANK: u16 = 255;
pub const KIND_DICT: u8 = 1;
pub const KIND_SUDACHI: u8 = 2;
pub const KIND_NUM: u8 = 4;
pub const KIND_LATIN: u8 = 8;
pub const KIND_PASS: u8 = 16;

pub const MAX_SPAN: usize = 16;
pub const MAX_EDGES_PER_POS: usize = 128;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Edge {
    pub start: u16,
    pub end: u16,
    pub surface: String,
    pub kinds: u8,
    pub mozc_rank: u16,
    pub mozc_cost: i32,
    pub sudachi_rank: u16,
    pub sudachi_cost: i32,
    pub is_user: bool,
}

#[inline]
pub fn kata_to_hira(c: char) -> char {
    if ('\u{30A1}'..='\u{30F6}').contains(&c) {
        char::from_u32(c as u32 - 0x60).unwrap_or(c)
    } else {
        c
    }
}

#[inline]
pub fn hira_to_kata(s: &str) -> String {
    s.chars()
        .map(|c| {
            if ('\u{3041}'..='\u{3096}').contains(&c) {
                char::from_u32(c as u32 + 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

/// Builds the reading edge lattice `[0..n)` from dictionary + user lexicon + katakana/hiragana/digit rules.
pub fn build_lattice(
    reading: &str,
    dict: &Dictionary,
    user: &UserLexicon,
) -> (Vec<Edge>, usize) {
    let chars: Vec<char> = reading.chars().map(kata_to_hira).collect();
    let n = chars.len();
    if n == 0 {
        return (Vec::new(), 0);
    }

    let mut edges: Vec<Edge> = Vec::with_capacity(n * 8);
    let mut span_buf = String::with_capacity(MAX_SPAN * 4);
    let max_span = MAX_SPAN.min(dict.max_span.max(1));

    for start in 0..n {
        let mut by_surf: FxHashMap<String, usize> = FxHashMap::default();
        let start_edge_idx = edges.len();
        span_buf.clear();
        let max_end = (start + max_span).min(n);

        for end in (start + 1)..=max_end {
            span_buf.push(chars[end - 1]);
            by_surf.clear();

            if let Some(ri) = dict.lookup(&span_buf) {
                for (rank, (surf, cost)) in dict.mozc_entries(ri).enumerate() {
                    let rank_u = rank.min(NO_RANK as usize - 1) as u16;
                    let idx = edges.len();
                    edges.push(Edge {
                        start: start as u16,
                        end: end as u16,
                        surface: surf.to_string(),
                        kinds: KIND_DICT,
                        mozc_rank: rank_u,
                        mozc_cost: cost,
                        sudachi_rank: NO_RANK,
                        sudachi_cost: -1,
                        is_user: false,
                    });
                    by_surf.insert(surf.to_string(), idx);
                }
                for (rank, (surf, cost)) in dict.sudachi_entries(ri).enumerate() {
                    let rank_u = rank.min(NO_RANK as usize - 1) as u16;
                    if let Some(&existing) = by_surf.get(surf) {
                        let e = &mut edges[existing];
                        e.kinds |= KIND_SUDACHI;
                        if rank_u < e.sudachi_rank {
                            e.sudachi_rank = rank_u;
                            e.sudachi_cost = cost;
                        }
                    } else {
                        let idx = edges.len();
                        edges.push(Edge {
                            start: start as u16,
                            end: end as u16,
                            surface: surf.to_string(),
                            kinds: KIND_SUDACHI,
                            mozc_rank: NO_RANK,
                            mozc_cost: -1,
                            sudachi_rank: rank_u,
                            sudachi_cost: cost,
                            is_user: false,
                        });
                        by_surf.insert(surf.to_string(), idx);
                    }
                }
            }

            for (surf, cost) in user.lookup(&span_buf) {
                if let Some(&existing) = by_surf.get(surf) {
                    let e = &mut edges[existing];
                    e.is_user = true;
                    e.mozc_cost = e.mozc_cost.min(*cost);
                } else {
                    edges.push(Edge {
                        start: start as u16,
                        end: end as u16,
                        surface: surf.clone(),
                        kinds: KIND_DICT,
                        mozc_rank: 0,
                        mozc_cost: *cost,
                        sudachi_rank: NO_RANK,
                        sudachi_cost: -1,
                        is_user: true,
                    });
                }
            }

            // Always allow passthrough for single char & katakana for pure kana spans <= 8.
            let span_len = end - start;
            if span_len == 1 {
                let raw: String = reading.chars().skip(start).take(1).collect();
                if let Some(&existing) = by_surf.get(&raw) {
                    edges[existing].kinds |= KIND_PASS;
                } else {
                    let is_digit = raw.chars().all(|c| c.is_ascii_digit());
                    let is_latin = raw.chars().all(|c| c.is_ascii_alphabetic());
                    let kind = if is_digit {
                        KIND_NUM | KIND_PASS
                    } else if is_latin {
                        KIND_LATIN | KIND_PASS
                    } else {
                        KIND_PASS
                    };
                    edges.push(Edge {
                        start: start as u16,
                        end: end as u16,
                        surface: raw,
                        kinds: kind,
                        mozc_rank: NO_RANK,
                        mozc_cost: 9000,
                        sudachi_rank: NO_RANK,
                        sudachi_cost: -1,
                        is_user: false,
                    });
                }
            }
        }

        // Enforce per-position cap preserving passthrough, user words, and lowest cost entries.
        let pos_len = edges.len() - start_edge_idx;
        if pos_len > MAX_EDGES_PER_POS {
            let slice = &mut edges[start_edge_idx..];
            slice.sort_by(|a, b| {
                let pa = a.is_user || (a.kinds & KIND_PASS != 0);
                let pb = b.is_user || (b.kinds & KIND_PASS != 0);
                pb.cmp(&pa)
                    .then_with(|| a.mozc_rank.min(a.sudachi_rank).cmp(&b.mozc_rank.min(b.sudachi_rank)))
                    .then_with(|| (b.end - b.start).cmp(&(a.end - a.start)))
            });
            edges.truncate(start_edge_idx + MAX_EDGES_PER_POS);
        }
    }

    (edges, n)
}
