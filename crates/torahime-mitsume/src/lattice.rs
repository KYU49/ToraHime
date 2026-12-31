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

            let mut mozc_rank = 0usize;
            let mut sud_tmp: Vec<(String, i32)> = Vec::new();
            dict.visit_entries(
                &span_buf,
                |surf, cost| {
                    let rank_u = mozc_rank.min(NO_RANK as usize - 1) as u16;
                    mozc_rank += 1;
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
                },
                |surf, cost| {
                    sud_tmp.push((surf.to_string(), cost));
                },
            );
            for (rank, (surf, cost)) in sud_tmp.into_iter().enumerate() {
                let rank_u = rank.min(NO_RANK as usize - 1) as u16;
                if let Some(&existing) = by_surf.get(&surf) {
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
                        surface: surf.clone(),
                        kinds: KIND_SUDACHI,
                        mozc_rank: NO_RANK,
                        mozc_cost: -1,
                        sudachi_rank: rank_u,
                        sudachi_cost: cost,
                        is_user: false,
                    });
                    by_surf.insert(surf, idx);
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

/// Ensures that every contiguous span bridged by user-deleted (`forbidden`) boundaries has at least
/// one valid candidate edge respecting `pinned` boundaries so `kbest_paths` always honors merges.
pub fn ensure_merged_span_edges(
    reading: &str,
    edges: &mut Vec<Edge>,
    constraints: &crate::crf::BoundaryConstraints,
) {
    if constraints.forbidden.is_empty() {
        return;
    }
    let chars: Vec<char> = reading.chars().collect();
    let n = chars.len();
    if n == 0 {
        return;
    }
    // Collect allowed boundary indices (positions 0..=n that are NOT forbidden).
    let mut allowed: Vec<usize> = Vec::new();
    for pos in 0..=n {
        if pos == 0 || pos == n || !constraints.forbidden.contains(&pos) {
            allowed.push(pos);
        }
    }
    // First pass: for each forbidden boundary p, join the longest/lowest-cost edges ending at p and starting at p
    // so deleting `|` between e.g. `今日|は` synthesizes `[0..4] = 今日は` (and chains cleanly for multi-merges).
    let edge_cost = |e: &Edge| -> i32 {
        let mc = if e.mozc_cost >= 0 { e.mozc_cost } else { i32::MAX };
        let sc = if e.sudachi_cost >= 0 { e.sudachi_cost } else { i32::MAX };
        mc.min(sc).min(9000)
    };
    let forbidden_list: Vec<usize> = constraints.forbidden.iter().copied().filter(|&p| p > 0 && p < n).collect();
    for p in forbidden_list {
        let best_left = edges
            .iter()
            .filter(|e| e.end as usize == p && (e.start as usize) < p && !constraints.forbidden.contains(&(e.start as usize)))
            .min_by_key(|e| (edge_cost(e), std::cmp::Reverse(e.end - e.start)))
            .map(|e| (e.start as usize, e.surface.clone(), edge_cost(e)));
        let best_right = edges
            .iter()
            .filter(|e| e.start as usize == p && (e.end as usize) > p && !constraints.forbidden.contains(&(e.end as usize)))
            .min_by_key(|e| (edge_cost(e), std::cmp::Reverse(e.end - e.start)))
            .map(|e| (e.end as usize, e.surface.clone(), edge_cost(e)));
        if let (Some((a, ls, lc)), Some((b, rs, rc))) = (best_left, best_right) {
            let has_pinned_inside = constraints.pinned.range((a + 1)..b).next().is_some();
            if !has_pinned_inside && !edges.iter().any(|e| e.start as usize == a && e.end as usize == b) {
                let merged_surf = format!("{ls}{rs}");
                let merged_cost = (lc.saturating_add(rc) / 2).min(4500);
                edges.push(Edge {
                    start: a as u16,
                    end: b as u16,
                    surface: merged_surf,
                    kinds: KIND_PASS,
                    mozc_rank: 0,
                    mozc_cost: merged_cost,
                    sudachi_rank: NO_RANK,
                    sudachi_cost: -1,
                    is_user: false,
                });
            }
        }
    }

    // Second pass: guarantee at least one fallback edge for every consecutive allowed segment [a, b]
    // containing a forbidden position even if no clean word pair ended/started at p.
    for pair in allowed.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if b <= a + 1 {
            continue;
        }
        let has_forbidden_inside = constraints.forbidden.range((a + 1)..b).next().is_some();
        if !has_forbidden_inside {
            continue;
        }
        let has_pinned_inside = constraints.pinned.range((a + 1)..b).next().is_some();
        if has_pinned_inside {
            continue;
        }
        let already_exists = edges.iter().any(|e| e.start as usize == a && e.end as usize == b);
        if already_exists {
            continue;
        }
        // Best greedy surface concatenation across [a..b] for nicer merged text.
        let mut concat = String::new();
        let mut pos = a;
        while pos < b {
            let best = edges
                .iter()
                .filter(|e| e.start as usize == pos && (e.end as usize) <= b && (e.end as usize) > pos)
                .min_by_key(|e| (edge_cost(e), std::cmp::Reverse(e.end)));
            if let Some(e) = best {
                concat.push_str(&e.surface);
                pos = e.end as usize;
            } else {
                concat.push(chars[pos]);
                pos += 1;
            }
        }
        let raw_span: String = chars[a..b].iter().collect();
        edges.push(Edge {
            start: a as u16,
            end: b as u16,
            surface: raw_span.clone(),
            kinds: KIND_PASS,
            mozc_rank: NO_RANK,
            mozc_cost: 6000,
            sudachi_rank: NO_RANK,
            sudachi_cost: -1,
            is_user: false,
        });
        if concat != raw_span {
            edges.push(Edge {
                start: a as u16,
                end: b as u16,
                surface: concat,
                kinds: KIND_PASS,
                mozc_rank: 0,
                mozc_cost: 5000,
                sudachi_rank: NO_RANK,
                sudachi_cost: -1,
                is_user: false,
            });
        }
    }
}
