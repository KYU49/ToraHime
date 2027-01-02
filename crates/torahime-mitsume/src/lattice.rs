use rustc_hash::FxHashMap;

use crate::dict::{AddonLexicon, Dictionary, UserLexicon};

pub const NO_RANK: u16 = 255;
pub const KIND_DICT: u8 = 1;
pub const KIND_SUDACHI: u8 = 2;
pub const KIND_NUM: u8 = 4;
pub const KIND_LATIN: u8 = 8;
pub const KIND_PASS: u8 = 16;

pub const MAX_SPAN: usize = 16;
pub const MAX_EDGES_PER_POS: usize = 128;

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

#[inline]
fn is_pure_kana_str(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| ('\u{3041}'..='\u{309F}').contains(&c) || ('\u{30A1}'..='\u{30FA}').contains(&c) || c == 'ー')
}

#[inline]
fn is_katakana_word_surf(s: &str) -> bool {
    let mut has_kata = false;
    for c in s.chars() {
        if ('\u{30A1}'..='\u{30FA}').contains(&c) {
            has_kata = true;
        } else if !matches!(c, 'ー' | '・' | 'ヴ' | 'ヵ' | 'ヶ') {
            return false;
        }
    }
    has_kata
}

#[inline]
fn is_ascii_en_surf(s: &str) -> bool {
    let mut has_alpha = false;
    for c in s.chars() {
        if c.is_ascii_alphabetic() {
            has_alpha = true;
        } else if !c.is_ascii_digit()
            && !matches!(c, '-' | '\'' | '.' | '_' | ' ' | '&' | '+' | '#' | '/')
        {
            return false;
        }
    }
    has_alpha
}

#[inline]
fn is_fullwidth_digit(c: char) -> bool {
    ('\u{FF10}'..='\u{FF19}').contains(&c)
}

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

/// Normalizes heuristic lexicon costs so Sudachi-only entries (whose raw costs can be 0)
/// never outrank real Mozc dictionary words. Neural `MitsumePruner` still receives raw `sudachi_cost`.
#[inline]
pub fn effective_lexicon_cost(e: &Edge) -> i32 {
    if e.mozc_cost >= 0 {
        e.mozc_cost
    } else if e.sudachi_cost >= 0 {
        5200 + (e.sudachi_cost / 2).clamp(0, 4500)
    } else {
        9000
    }
}

/// Builds the reading edge lattice `[0..n)` from dictionary + user lexicon + katakana/hiragana/digit rules.
pub fn build_lattice(
    reading: &str,
    dict: &Dictionary,
    user: &UserLexicon,
) -> (Vec<Edge>, usize) {
    let empty_addon = AddonLexicon::default();
    build_lattice_with_addons(reading, dict, user, &empty_addon)
}

/// Builds the reading edge lattice `[0..n)` including optional add-on dictionaries,
/// strict bracket isolation (`（こんにちは）` -> `（ | こんにちは | ）`, `（）` -> `（ | ）`),
/// full-width digit runs, and Katakana > English cost preference for kana readings.
pub fn build_lattice_with_addons(
    reading: &str,
    dict: &Dictionary,
    user: &UserLexicon,
    addon: &AddonLexicon,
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
            let span_len = end - start;
            let span_has_bracket = span_buf.chars().any(crate::symbols::is_bracket_char);
            let block_non_user_multi = span_len >= 2 && span_has_bracket;
            let span_edge_start = edges.len();

            if !block_non_user_multi {
                let mut mozc_rank = 0usize;
                let mut sud_tmp: Vec<(String, i32)> = Vec::new();
                dict.visit_entries(
                    &span_buf,
                    |surf, cost| {
                        if user.is_suppressed(&span_buf, surf) {
                            return;
                        }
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
                        if user.is_suppressed(&span_buf, surf) {
                            return;
                        }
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

                // Add-on downloadable/toggleable dictionary entries.
                for (surf, cost) in addon.lookup(&span_buf) {
                    if user.is_suppressed(&span_buf, surf) {
                        continue;
                    }
                    if let Some(&existing) = by_surf.get(surf) {
                        let e = &mut edges[existing];
                        if e.mozc_cost < 0 || *cost < e.mozc_cost {
                            e.mozc_cost = *cost;
                        }
                        e.kinds |= KIND_DICT;
                    } else {
                        let idx = edges.len();
                        edges.push(Edge {
                            start: start as u16,
                            end: end as u16,
                            surface: surf.clone(),
                            kinds: KIND_DICT,
                            mozc_rank: 0,
                            mozc_cost: *cost,
                            sudachi_rank: NO_RANK,
                            sudachi_cost: -1,
                            is_user: false,
                        });
                        by_surf.insert(surf.clone(), idx);
                    }
                }
            }

            // Explicit user dictionary entries always win (even across brackets if registered explicitly).
            for (surf, cost) in user.lookup(&span_buf) {
                if user.is_suppressed(&span_buf, surf) {
                    continue;
                }
                if let Some(&existing) = by_surf.get(surf) {
                    let e = &mut edges[existing];
                    e.is_user = true;
                    e.mozc_cost = e.mozc_cost.min(*cost);
                } else {
                    let idx = edges.len();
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
                    by_surf.insert(surf.clone(), idx);
                }
            }

            // Nudge ASCII English edges behind Katakana on pure kana spans so Katakana wins by default.
            if is_pure_kana_str(&span_buf) {
                let mut min_kata_cost: Option<i32> = None;
                for e in &edges[span_edge_start..] {
                    if is_katakana_word_surf(&e.surface) {
                        let ec = effective_lexicon_cost(e);
                        min_kata_cost = Some(min_kata_cost.map_or(ec, |m| m.min(ec)));
                    }
                }
                if let Some(mk) = min_kata_cost {
                    let floor = mk.saturating_add(400);
                    for e in &mut edges[span_edge_start..] {
                        if !e.is_user && is_ascii_en_surf(&e.surface) {
                            if e.mozc_cost >= 0 && e.mozc_cost < floor {
                                e.mozc_cost = floor;
                            }
                            if e.sudachi_cost >= 0 && e.sudachi_cost < floor {
                                e.sudachi_cost = floor;
                            }
                        }
                    }
                }
            }

            if !block_non_user_multi && by_surf.is_empty() {
                if let Some(sym) = crate::symbols::primary_lattice_symbol(&span_buf) {
                    if !user.is_suppressed(&span_buf, sym) {
                        let idx = edges.len();
                        edges.push(Edge {
                            start: start as u16,
                            end: end as u16,
                            surface: sym.to_string(),
                            kinds: KIND_DICT,
                            mozc_rank: 0,
                            mozc_cost: 4800,
                            sudachi_rank: NO_RANK,
                            sudachi_cost: -1,
                            is_user: false,
                        });
                        by_surf.insert(sym.to_string(), idx);
                    }
                }
            }

            // Always allow passthrough for single char & contiguous ASCII/digit runs.
            if span_len == 1 {
                let raw: String = reading.chars().skip(start).take(1).collect();
                if let Some(&existing) = by_surf.get(&raw) {
                    edges[existing].kinds |= KIND_PASS;
                } else {
                    let is_digit = raw.chars().all(|c| c.is_ascii_digit() || is_fullwidth_digit(c));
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

        // Contiguous ASCII digit, full-width digit, or alphabetic run edges so mixed inputs like
        // `きょうは100えん` / `１２３` / `にほんごIME` stay intact as single convertible segments.
        let ch0 = chars[start];
        if ch0.is_ascii_digit() && (start == 0 || !chars[start - 1].is_ascii_digit()) {
            let mut run_end = start + 1;
            while run_end < max_end && chars[run_end].is_ascii_digit() {
                run_end += 1;
            }
            if run_end - start >= 2 {
                let run_surf: String = reading.chars().skip(start).take(run_end - start).collect();
                if !edges.iter().skip(start_edge_idx).any(|e| e.end as usize == run_end && e.surface == run_surf) {
                    edges.push(Edge {
                        start: start as u16,
                        end: run_end as u16,
                        surface: run_surf,
                        kinds: KIND_NUM | KIND_PASS,
                        mozc_rank: 0,
                        mozc_cost: 1200,
                        sudachi_rank: NO_RANK,
                        sudachi_cost: -1,
                        is_user: false,
                    });
                }
            }
        } else if is_fullwidth_digit(ch0) && (start == 0 || !is_fullwidth_digit(chars[start - 1])) {
            let mut run_end = start + 1;
            while run_end < max_end && is_fullwidth_digit(chars[run_end]) {
                run_end += 1;
            }
            if run_end - start >= 2 {
                let run_surf: String = reading.chars().skip(start).take(run_end - start).collect();
                if !edges.iter().skip(start_edge_idx).any(|e| e.end as usize == run_end && e.surface == run_surf) {
                    edges.push(Edge {
                        start: start as u16,
                        end: run_end as u16,
                        surface: run_surf,
                        kinds: KIND_NUM | KIND_PASS,
                        mozc_rank: 0,
                        mozc_cost: 1200,
                        sudachi_rank: NO_RANK,
                        sudachi_cost: -1,
                        is_user: false,
                    });
                }
            }
        } else if ch0.is_ascii_alphabetic() && (start == 0 || !chars[start - 1].is_ascii_alphabetic()) {
            let mut run_end = start + 1;
            while run_end < max_end && chars[run_end].is_ascii_alphabetic() {
                run_end += 1;
            }
            if run_end - start >= 2 {
                let run_surf: String = reading.chars().skip(start).take(run_end - start).collect();
                if !edges.iter().skip(start_edge_idx).any(|e| e.end as usize == run_end && e.surface == run_surf) {
                    edges.push(Edge {
                        start: start as u16,
                        end: run_end as u16,
                        surface: run_surf,
                        kinds: KIND_LATIN | KIND_PASS,
                        mozc_rank: 0,
                        mozc_cost: 1200,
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
    // First pass: for each forbidden boundary p, join top-3 left edges ending at p with top-2 right edges
    // starting at p so multi-morpheme merges like `言っ|た` -> `言った` / `行った` compete even when a rare
    // dictionary entry like `いった -> 一太` already exists on `[a..b]`.
    let edge_cost = effective_lexicon_cost;
    let forbidden_list: Vec<usize> = constraints.forbidden.iter().copied().filter(|&p| p > 0 && p < n).collect();
    for p in forbidden_list {
        let mut left_cands: Vec<(usize, String, i32)> = edges
            .iter()
            .filter(|e| e.end as usize == p && (e.start as usize) < p && !constraints.forbidden.contains(&(e.start as usize)))
            .map(|e| (e.start as usize, e.surface.clone(), edge_cost(e)))
            .collect();
        left_cands.sort_by_key(|(s, _, c)| (*c, std::cmp::Reverse(p - *s)));
        left_cands.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
        left_cands.truncate(3);

        let mut right_cands: Vec<(usize, String, i32)> = edges
            .iter()
            .filter(|e| e.start as usize == p && (e.end as usize) > p && !constraints.forbidden.contains(&(e.end as usize)))
            .map(|e| (e.end as usize, e.surface.clone(), edge_cost(e)))
            .collect();
        right_cands.sort_by_key(|(en, _, c)| (*c, std::cmp::Reverse(*en - p)));
        right_cands.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
        right_cands.truncate(2);

        let mut to_add: Vec<Edge> = Vec::new();
        for (a, ls, lc) in &left_cands {
            for (b, rs, rc) in &right_cands {
                let has_pinned_inside = constraints.pinned.range((*a + 1)..*b).next().is_some();
                if has_pinned_inside {
                    continue;
                }
                let merged_surf = format!("{ls}{rs}");
                let dup = edges.iter().any(|e| {
                    e.start as usize == *a && e.end as usize == *b && e.surface == merged_surf
                }) || to_add.iter().any(|e| {
                    e.start as usize == *a && e.end as usize == *b && e.surface == merged_surf
                });
                if !dup {
                    let merged_cost = (lc.saturating_add(*rc) / 2).min(3800);
                    to_add.push(Edge {
                        start: *a as u16,
                        end: *b as u16,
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
        edges.extend(to_add);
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
