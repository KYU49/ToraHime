use std::collections::BTreeSet;

use rustc_hash::FxHashMap;
use torahime_tensor::dot_f32;

use crate::lattice::Edge;

/// Boundary constraints set by the user tapping `|` dividers in the live conversion bar.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BoundaryConstraints {
    /// Positions `p in 1..n` where a segment boundary MUST exist (user inserted `|`).
    pub pinned: BTreeSet<usize>,
    /// Positions `p in 1..n` where a segment boundary is FORBIDDEN (user deleted `|`).
    pub forbidden: BTreeSet<usize>,
}

impl BoundaryConstraints {
    pub fn clear(&mut self) {
        self.pinned.clear();
        self.forbidden.clear();
    }

    /// Returns true if an edge spanning `[start, end)` respects all pinned & forbidden boundaries.
    #[inline]
    pub fn allows_edge(&self, start: usize, end: usize) -> bool {
        // An edge cannot skip over a pinned boundary (`start < p < end`).
        if self.pinned.range((start + 1)..end).next().is_some() {
            return false;
        }
        // An edge cannot start or end at a forbidden boundary.
        if self.forbidden.contains(&start) || self.forbidden.contains(&end) {
            return false;
        }
        true
    }
}

/// Exact forward-backward Semi-Markov CRF edge marginals with optional temperature `temp`.
#[allow(clippy::too_many_arguments)]
pub fn marginals_with_temp(
    phi: &[f32],
    lp: &[f32],
    rp: &[f32],
    rank: usize,
    bos: &[f32],
    eos: &[f32],
    starts: &[u16],
    ends: &[u16],
    n: usize,
    temp: f32,
) -> Vec<f32> {
    let e_count = phi.len();
    if e_count == 0 || n == 0 {
        return Vec::new();
    }
    let inv_t = if temp > 0.0 && temp.is_finite() {
        1.0 / temp as f64
    } else {
        1.0
    };
    let scale = if rank > 0 {
        (1.0 / (rank as f64).sqrt()) * inv_t
    } else {
        0.0
    };

    let (start_at, by_start) = group_by_pos(starts, n);
    let (end_at, by_end) = group_by_pos(ends, n);

    let mut alpha = vec![f64::NEG_INFINITY; e_count];
    for &e in &by_start[start_at[0]..start_at[1]] {
        let eu = e as usize;
        let t0 = if rank > 0 {
            dot_f32(&rp[eu * rank..(eu + 1) * rank], bos) as f64 * scale
        } else {
            0.0
        };
        alpha[eu] = phi[eu] as f64 * inv_t + t0;
    }

    for pos in 1..n {
        let inc = &by_end[end_at[pos]..end_at[pos + 1]];
        let out = &by_start[start_at[pos]..start_at[pos + 1]];
        if inc.is_empty() || out.is_empty() {
            continue;
        }
        for &o in out {
            let ou = o as usize;
            let r_vec = if rank > 0 {
                &rp[ou * rank..(ou + 1) * rank]
            } else {
                &[]
            };
            let mut max_v = f64::NEG_INFINITY;
            for &p in inc {
                let pu = p as usize;
                if !alpha[pu].is_finite() {
                    continue;
                }
                let tr = if rank > 0 {
                    dot_f32(&lp[pu * rank..(pu + 1) * rank], r_vec) as f64 * scale
                } else {
                    0.0
                };
                let v = alpha[pu] + tr;
                if v > max_v {
                    max_v = v;
                }
            }
            if max_v.is_finite() {
                let mut sum = 0.0f64;
                for &p in inc {
                    let pu = p as usize;
                    if !alpha[pu].is_finite() {
                        continue;
                    }
                    let tr = if rank > 0 {
                        dot_f32(&lp[pu * rank..(pu + 1) * rank], r_vec) as f64 * scale
                    } else {
                        0.0
                    };
                    sum += (alpha[pu] + tr - max_v).exp();
                }
                alpha[ou] = phi[ou] as f64 * inv_t + max_v + sum.ln();
            }
        }
    }

    // Total log partition Z
    let mut max_z = f64::NEG_INFINITY;
    let mut beta = vec![f64::NEG_INFINITY; e_count];
    for &e in &by_end[end_at[n]..end_at[n + 1]] {
        let eu = e as usize;
        let te = if rank > 0 {
            dot_f32(&lp[eu * rank..(eu + 1) * rank], eos) as f64 * scale
        } else {
            0.0
        };
        beta[eu] = te;
        let v = alpha[eu] + te;
        if v > max_z {
            max_z = v;
        }
    }
    if !max_z.is_finite() {
        return vec![0.0; e_count];
    }
    let mut sum_z = 0.0f64;
    for &e in &by_end[end_at[n]..end_at[n + 1]] {
        let eu = e as usize;
        let v = alpha[eu] + beta[eu];
        if v.is_finite() {
            sum_z += (v - max_z).exp();
        }
    }
    let log_z = max_z + sum_z.ln();

    // Backward pass
    for pos in (1..n).rev() {
        let inc = &by_end[end_at[pos]..end_at[pos + 1]];
        let out = &by_start[start_at[pos]..start_at[pos + 1]];
        if inc.is_empty() || out.is_empty() {
            continue;
        }
        for &p in inc {
            let pu = p as usize;
            let l_vec = if rank > 0 {
                &lp[pu * rank..(pu + 1) * rank]
            } else {
                &[]
            };
            let mut max_v = f64::NEG_INFINITY;
            for &o in out {
                let ou = o as usize;
                if !beta[ou].is_finite() {
                    continue;
                }
                let tr = if rank > 0 {
                    dot_f32(l_vec, &rp[ou * rank..(ou + 1) * rank]) as f64 * scale
                } else {
                    0.0
                };
                let v = phi[ou] as f64 * inv_t + tr + beta[ou];
                if v > max_v {
                    max_v = v;
                }
            }
            if max_v.is_finite() {
                let mut sum = 0.0f64;
                for &o in out {
                    let ou = o as usize;
                    if !beta[ou].is_finite() {
                        continue;
                    }
                    let tr = if rank > 0 {
                        dot_f32(l_vec, &rp[ou * rank..(ou + 1) * rank]) as f64 * scale
                    } else {
                        0.0
                    };
                    sum += (phi[ou] as f64 * inv_t + tr + beta[ou] - max_v).exp();
                }
                beta[pu] = max_v + sum.ln();
            }
        }
    }

    let mut marg = vec![0.0f32; e_count];
    for e in 0..e_count {
        if alpha[e].is_finite() && beta[e].is_finite() {
            marg[e] = (alpha[e] + beta[e] - log_z).exp().clamp(0.0, 1.0) as f32;
        }
    }
    marg
}

/// Builds `[n, E]` row-major coverage matrix for self-conditioning feedback.
pub fn compute_coverage(marginals: &[f32], starts: &[u16], ends: &[u16], n: usize) -> Vec<f32> {
    let e_count = marginals.len();
    let mut cov = vec![0.0f32; n * e_count];
    for e in 0..e_count {
        let m = marginals[e];
        if m <= 0.0 {
            continue;
        }
        let s = starts[e] as usize;
        let t = (ends[e] as usize).min(n);
        for p in s..t {
            cov[p * e_count + e] = m;
        }
    }
    cov
}

pub const REL_SELF: u8 = 0;
pub const REL_PREV_ADJ: u8 = 1;
pub const REL_NEXT_ADJ: u8 = 2;
pub const REL_BEFORE: u8 = 3;
pub const REL_AFTER: u8 = 4;
pub const REL_OVERLAP: u8 = 5;

#[derive(Debug, Clone)]
pub struct EdgeStackPlan {
    pub indices: Vec<usize>,
    pub rel: Vec<u8>,
    pub log_m: Vec<f32>,
}

impl EdgeStackPlan {
    pub fn build(
        starts: &[u16],
        ends: &[u16],
        marginals: &[f32],
        n_reading: usize,
        per_char: f64,
        min_keep: usize,
    ) -> Self {
        let e_count = starts.len();
        if e_count == 0 {
            return Self {
                indices: Vec::new(),
                rel: Vec::new(),
                log_m: Vec::new(),
            };
        }
        let want = ((n_reading as f64) * per_char).ceil().max(0.0) as usize;
        let k = want.max(min_keep.max(8)).min(e_count);
        let mut indices: Vec<usize> = (0..e_count).collect();
        if k < e_count {
            indices.select_nth_unstable_by(k - 1, |&a, &b| {
                marginals[b].total_cmp(&marginals[a]).then_with(|| a.cmp(&b))
            });
            indices.truncate(k);
        }
        let log_m: Vec<f32> = indices.iter().map(|&i| marginals[i].max(1e-6).ln()).collect();
        let spans: Vec<(u16, u16)> = indices.iter().map(|&i| (starts[i], ends[i])).collect();
        let mut rel = vec![REL_OVERLAP; k * k];
        for (i, &(si, ti)) in spans.iter().enumerate() {
            let row = &mut rel[i * k..(i + 1) * k];
            for (cell, &(sj, tj)) in row.iter_mut().zip(&spans) {
                *cell = if sj == ti {
                    REL_NEXT_ADJ
                } else if sj > ti {
                    REL_AFTER
                } else if tj == si {
                    REL_PREV_ADJ
                } else if tj < si {
                    REL_BEFORE
                } else {
                    REL_OVERLAP
                };
            }
            row[i] = REL_SELF;
        }
        Self { indices, rel, log_m }
    }
}

/// K-best Viterbi search over the Semi-Markov CRF respecting user boundary constraints.
/// Returns ranked `(total_score, edge_indices)` paths covering `0..n`.
#[allow(clippy::too_many_arguments)]
pub fn kbest_paths(
    phi: &[f32],
    lp: &[f32],
    rp: &[f32],
    rank: usize,
    bos: &[f32],
    eos: &[f32],
    starts: &[u16],
    ends: &[u16],
    n: usize,
    k: usize,
    constraints: &BoundaryConstraints,
) -> Vec<(f32, Vec<usize>)> {
    let e_count = phi.len();
    if e_count == 0 || n == 0 || k == 0 {
        return Vec::new();
    }
    let scale = if rank > 0 {
        1.0f32 / (rank as f32).sqrt()
    } else {
        0.0
    };
    let (start_at, by_start) = group_by_pos(starts, n);
    let (end_at, by_end) = group_by_pos(ends, n);

    // State per edge: top-k `(score, prev_edge_or_none, prev_rank)`.
    let mut dp: Vec<Vec<(f32, usize, usize)>> = vec![Vec::new(); e_count];

    for &e in &by_start[start_at[0]..start_at[1]] {
        let eu = e as usize;
        if !constraints.allows_edge(starts[eu] as usize, ends[eu] as usize) {
            continue;
        }
        let t0 = if rank > 0 {
            dot_f32(&rp[eu * rank..(eu + 1) * rank], bos) * scale
        } else {
            0.0
        };
        dp[eu].push((phi[eu] + t0, usize::MAX, 0));
    }

    for pos in 1..n {
        let inc = &by_end[end_at[pos]..end_at[pos + 1]];
        let out = &by_start[start_at[pos]..start_at[pos + 1]];
        if inc.is_empty() || out.is_empty() {
            continue;
        }
        for &o in out {
            let ou = o as usize;
            if !constraints.allows_edge(starts[ou] as usize, ends[ou] as usize) {
                continue;
            }
            let r_vec = if rank > 0 {
                &rp[ou * rank..(ou + 1) * rank]
            } else {
                &[]
            };
            let mut cands: Vec<(f32, usize, usize)> = Vec::new();
            for &p in inc {
                let pu = p as usize;
                if dp[pu].is_empty() {
                    continue;
                }
                let tr = if rank > 0 {
                    dot_f32(&lp[pu * rank..(pu + 1) * rank], r_vec) * scale
                } else {
                    0.0
                };
                for (rk, &(pscore, _, _)) in dp[pu].iter().enumerate() {
                    cands.push((pscore + tr + phi[ou], pu, rk));
                }
            }
            if cands.len() > k {
                cands.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
                cands.truncate(k);
            }
            cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            dp[ou] = cands;
        }
    }

    let mut finals: Vec<(f32, usize, usize)> = Vec::new();
    for &e in &by_end[end_at[n]..end_at[n + 1]] {
        let eu = e as usize;
        if dp[eu].is_empty() {
            continue;
        }
        let te = if rank > 0 {
            dot_f32(&lp[eu * rank..(eu + 1) * rank], eos) * scale
        } else {
            0.0
        };
        for (rk, &(score, _, _)) in dp[eu].iter().enumerate() {
            finals.push((score + te, eu, rk));
        }
    }
    finals.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    finals.truncate(k);

    let mut results = Vec::with_capacity(finals.len());
    for (score, end_e, end_rk) in finals {
        let mut path = Vec::new();
        let mut cur_e = end_e;
        let mut cur_rk = end_rk;
        while cur_e != usize::MAX {
            path.push(cur_e);
            let (_, prev_e, prev_rk) = dp[cur_e][cur_rk];
            cur_e = prev_e;
            cur_rk = prev_rk;
        }
        path.reverse();
        results.push((score, path));
    }
    results
}

/// Simple cost-based Viterbi K-best fallback when no neural pruner is loaded (or boundary forces fallback).
pub fn lexicon_kbest(
    edges: &[Edge],
    n: usize,
    k: usize,
    constraints: &BoundaryConstraints,
) -> Vec<(f32, Vec<usize>)> {
    if edges.is_empty() || n == 0 {
        return Vec::new();
    }
    let starts: Vec<u16> = edges.iter().map(|e| e.start).collect();
    let ends: Vec<u16> = edges.iter().map(|e| e.end).collect();
    let phi: Vec<f32> = edges
        .iter()
        .map(|e| {
            let raw_cost = if e.mozc_cost >= 0 {
                e.mozc_cost
            } else if e.sudachi_cost >= 0 {
                e.sudachi_cost + 500
            } else {
                9000
            };
            let span_bonus = (e.end - e.start) as f32 * 1.4;
            let user_bonus = if e.is_user { 4.0 } else { 0.0 };
            -(raw_cost as f32) / 1000.0 + span_bonus + user_bonus
        })
        .collect();
    let res = kbest_paths(&phi, &[], &[], 0, &[], &[], &starts, &ends, n, k, constraints);
    if !res.is_empty() {
        return res;
    }
    // If forbidden constraints made every path unreachable, relax constraints rather than failing.
    kbest_paths(
        &phi,
        &[],
        &[],
        0,
        &[],
        &[],
        &starts,
        &ends,
        n,
        k,
        &BoundaryConstraints::default(),
    )
}

/// Collects deduplicated candidate surfaces for a specific `[start, end)` reading span.
pub fn span_candidates(edges: &[Edge], phi: Option<&[f32]>, start: usize, end: usize) -> Vec<(String, f32)> {
    let mut best: FxHashMap<&str, f32> = FxHashMap::default();
    for (i, e) in edges.iter().enumerate() {
        if e.start as usize == start && e.end as usize == end {
            let s = if let Some(p) = phi {
                p[i]
            } else {
                let c = if e.mozc_cost >= 0 {
                    e.mozc_cost
                } else if e.sudachi_cost >= 0 {
                    e.sudachi_cost + 500
                } else {
                    9000
                };
                -(c as f32) / 1000.0 + if e.is_user { 4.0 } else { 0.0 }
            };
            best.entry(e.surface.as_str())
                .and_modify(|prev| {
                    if s > *prev {
                        *prev = s;
                    }
                })
                .or_insert(s);
        }
    }
    let mut list: Vec<(String, f32)> = best.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    list.sort_by(|a, b| b.1.total_cmp(&a.1));
    list
}

fn group_by_pos(key: &[u16], n: usize) -> (Vec<usize>, Vec<u32>) {
    let mut offsets = vec![0usize; n + 2];
    for &k in key {
        let ku = (k as usize).min(n);
        offsets[ku + 1] += 1;
    }
    for i in 0..=n {
        offsets[i + 1] += offsets[i];
    }
    let mut fill = offsets.clone();
    let mut order = vec![0u32; key.len()];
    for (e, &k) in key.iter().enumerate() {
        let ku = (k as usize).min(n);
        order[fill[ku]] = e as u32;
        fill[ku] += 1;
    }
    (offsets, order)
}
