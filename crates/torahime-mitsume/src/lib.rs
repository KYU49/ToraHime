pub mod charlm;
pub mod config;
pub mod crf;
pub mod dict;
pub mod inflate;
pub mod lattice;
pub mod pruner;
pub mod symbols;

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use thiserror::Error;
use torahime_tensor::{SafetensorsFile, ScratchArena, TensorError, ThreadPool};

pub use charlm::MitsumeCharLm;
pub use config::{ModelConfig, Vocab};
pub use crf::{kbest_paths, lexicon_kbest, marginals_with_temp, span_candidates, BoundaryConstraints};
pub use dict::{builtin_fallback_dict, AddonLexicon, Dictionary, UserDictEntry, UserLexicon};
pub use lattice::{
    build_lattice, build_lattice_with_addons, effective_lexicon_cost, ensure_merged_span_edges,
    hira_to_kata, kata_to_hira, Edge, KIND_PASS,
};
pub use pruner::MitsumePruner;

#[derive(Debug, Error)]
pub enum MitsumeError {
    #[error("I/O error on {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("format error: {0}")]
    Format(String),
    #[error("tensor error: {0}")]
    Tensor(#[from] TensorError),
}

#[derive(Debug, Clone)]
pub struct MitsumeSegment {
    pub reading_start: usize,
    pub reading_end: usize,
    pub reading: String,
    pub surface: String,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct MitsumeCandidate {
    pub text: String,
    pub score: f32,
    pub segments: Vec<MitsumeSegment>,
}

#[derive(Debug, Clone)]
pub struct MitsumeConversion {
    pub reading: String,
    pub candidates: Vec<MitsumeCandidate>,
    pub latency_us: u64,
    pub used_neural: bool,
}

/// Complete Pure Rust Mitsume-v1 engine (dictionary lattice + CRF pruner + forward/reverse CharLM).
pub struct MitsumeEngine {
    pub config: Option<ModelConfig>,
    pub vocab: Option<Vocab>,
    pub dict: Dictionary,
    pub user_lexicon: UserLexicon,
    pub addon_lexicon: AddonLexicon,
    pruner: Option<MitsumePruner>,
    lm_fwd: Option<MitsumeCharLm>,
    lm_rev: Option<MitsumeCharLm>,
    arena: ScratchArena,
    pool: ThreadPool,
}

impl MitsumeEngine {
    /// Creates a lightweight dictionary-only Mitsume engine (zero external model files required).
    pub fn fallback_only() -> Self {
        Self {
            config: None,
            vocab: None,
            dict: builtin_fallback_dict(),
            user_lexicon: UserLexicon::default(),
            addon_lexicon: AddonLexicon::default(),
            pruner: None,
            lm_fwd: None,
            lm_rev: None,
            arena: ScratchArena::with_capacity_bytes(64 * 1024),
            pool: ThreadPool::default_for_platform(),
        }
    }

    /// Loads an official `mitsume-v1-{nano,xsmall,small,medium}` directory bundle.
    pub fn load_bundle(dir: &Path, n_threads: Option<usize>) -> Result<Self, MitsumeError> {
        let cfg = ModelConfig::load(&dir.join("config.json"))?;
        let vocab = Vocab::load(&dir.join("vocab.json"))?;
        let dict_candidates = [
            Some(dir.join("lexicon.dict")),
            dir.parent().map(|p| p.join("lexicon.dict")),
            dir.parent().map(|p| p.join("mitsume-nano").join("lexicon.dict")),
            Some(dir.join("lexicon_lite.dict")),
            dir.parent().map(|p| p.join("lexicon_lite.dict")),
        ];
        let dict_path = dict_candidates.into_iter().flatten().find(|p| p.exists());
        let dict = if let Some(dp) = dict_path {
            Dictionary::open(&dp)?
        } else {
            builtin_fallback_dict()
        };
        let st = SafetensorsFile::open(&dir.join("model.safetensors"))?;
        let pruner = MitsumePruner::load(&st, &cfg.pruner)?;
        let (lm_fwd, lm_rev) = if let Some(ref lm_sec) = cfg.lm {
            if let Some(ref shared) = lm_sec.shared {
                let pfx = shared.name.as_deref().unwrap_or("lm.shared");
                let fwd = MitsumeCharLm::load(&st, shared, pfx)?;
                let rev = if shared.rev_bos.is_some() {
                    Some(MitsumeCharLm::load(&st, shared, pfx)?)
                } else {
                    None
                };
                (Some(fwd), rev)
            } else {
                let fwd = match &lm_sec.fwd {
                    Some(fc) => Some(MitsumeCharLm::load(&st, fc, fc.name.as_deref().unwrap_or("lm.fwd"))?),
                    None => None,
                };
                let rev = match &lm_sec.rev {
                    Some(rc) => Some(MitsumeCharLm::load(&st, rc, rc.name.as_deref().unwrap_or("lm.rev"))?),
                    None => None,
                };
                (fwd, rev)
            }
        } else {
            (None, None)
        };
        let pool = match n_threads {
            Some(t) => ThreadPool::new(t),
            None => ThreadPool::default_for_platform(),
        };
        Ok(Self {
            config: Some(cfg),
            vocab: Some(vocab),
            dict,
            user_lexicon: UserLexicon::default(),
            addon_lexicon: AddonLexicon::default(),
            pruner: Some(pruner),
            lm_fwd,
            lm_rev,
            arena: ScratchArena::with_capacity_bytes(2 * 1024 * 1024),
            pool,
        })
    }

    /// Replaces the active dictionary directly (e.g., bundled `lexicon_lite.dict` before AI weights are downloaded).
    pub fn load_lexicon_file(&mut self, path: &Path) -> Result<(), MitsumeError> {
        self.dict = Dictionary::open(path)?;
        Ok(())
    }

    pub fn is_neural_loaded(&self) -> bool {
        self.pruner.is_some()
    }

    pub fn has_full_dict(&self) -> bool {
        self.dict.reading_count > 1000
    }

    pub fn clear_cache(&mut self) {
        if let Some(ref mut lm) = self.lm_fwd {
            lm.clear_cache();
        }
        if let Some(ref mut lm) = self.lm_rev {
            lm.clear_cache();
        }
    }

    /// Runs live bidirectional kana-kanji conversion respecting pinned/forbidden `|` boundaries.
    pub fn convert(
        &mut self,
        reading: &str,
        left_context: &str,
        right_context: &str,
        constraints: &BoundaryConstraints,
        top_k: usize,
    ) -> MitsumeConversion {
        self.convert_with_options(
            reading,
            left_context,
            right_context,
            constraints,
            top_k,
            true,
            config::MAX_CONTEXT,
            None,
        )
        .unwrap_or(MitsumeConversion {
            reading: reading.to_string(),
            candidates: Vec::new(),
            latency_us: 0,
            used_neural: false,
        })
    }

    /// Runs conversion with explicit CharLM toggle, pruner context limit, and optional cancellation flag.
    #[allow(clippy::too_many_arguments)]
    pub fn convert_with_options(
        &mut self,
        reading: &str,
        left_context: &str,
        right_context: &str,
        constraints: &BoundaryConstraints,
        top_k: usize,
        use_lm: bool,
        max_ctx_chars: usize,
        cancel: Option<&AtomicBool>,
    ) -> Option<MitsumeConversion> {
        let start = Instant::now();
        let (mut edges, n) = build_lattice_with_addons(reading, &self.dict, &self.user_lexicon, &self.addon_lexicon);
        ensure_merged_span_edges(reading, &mut edges, constraints);
        if n == 0 || edges.is_empty() {
            return Some(MitsumeConversion {
                reading: reading.to_string(),
                candidates: Vec::new(),
                latency_us: start.elapsed().as_micros() as u64,
                used_neural: false,
            });
        }

        let reading_chars: Vec<char> = reading.chars().collect();
        let (paths, used_neural) = if n <= 200 {
            if let (Some(ref pruner), Some(ref vocab)) = (&self.pruner, &self.vocab) {
            let po = pruner.score_lattice_with_ctx_limit(
                vocab,
                left_context,
                reading,
                &edges,
                max_ctx_chars,
                Some(&self.pool),
                &mut self.arena,
            );
            let starts: Vec<u16> = edges.iter().map(|e| e.start).collect();
            let ends: Vec<u16> = edges.iter().map(|e| e.end).collect();
            let raw_k = (top_k.max(1) * 3).clamp(10, 18);
            let k = kbest_paths(
                &po.phi,
                &po.left,
                &po.right,
                pruner.cfg.rank,
                &pruner.cfg.bos,
                &pruner.cfg.eos,
                &starts,
                &ends,
                n,
                raw_k,
                constraints,
            );
            let mut p = if k.is_empty() {
                kbest_paths(
                    &po.phi,
                    &po.left,
                    &po.right,
                    pruner.cfg.rank,
                    &pruner.cfg.bos,
                    &pruner.cfg.eos,
                    &starts,
                    &ends,
                    n,
                    raw_k,
                    &BoundaryConstraints::default(),
                )
            } else {
                k
            };

            // Deduplicate identical concatenated surface strings across segmentations before CharLM/Nagamochi.
            {
                let mut seen: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();
                let mut deduped = Vec::with_capacity(top_k.max(1).min(8));
                for item in p.into_iter() {
                    let surf: String = item.1.iter().map(|&ei| edges[ei].surface.as_str()).collect();
                    if seen.insert(surf) {
                        deduped.push(item);
                        if deduped.len() >= top_k.max(1).min(8) {
                            break;
                        }
                    }
                }
                p = deduped;
            }

            // Finalist CharLM reranking with left context KV cache + prefix-trie sharing + optional right context reverse scoring.
            if use_lm && p.len() > 1 {
                if let Some(ref mut fwd) = self.lm_fwd {
                    let crf_w = fwd.cfg.exact_pruner_weight.or(fwd.cfg.crf_weight).unwrap_or(0.45);
                    let rev_w = fwd.cfg.rev_ctx_weight.unwrap_or(0.4);
                    let surfs: Vec<String> = p
                        .iter()
                        .map(|(_, path)| path.iter().map(|&ei| edges[ei].surface.as_str()).collect())
                        .collect();
                    let surf_refs: Vec<&str> = surfs.iter().map(|s| s.as_str()).collect();
                    let fwd_lps = fwd.score_candidates_trie_cancellable(
                        vocab,
                        left_context,
                        &surf_refs,
                        Some(&self.pool),
                        cancel,
                    )?;
                    let mut rescored = Vec::with_capacity(p.len());
                    for (((crf_score, path), surf), lp_fwd) in
                        p.drain(..).zip(surfs.iter()).zip(fwd_lps.into_iter())
                    {
                        let lp_rev = if !right_context.is_empty() {
                            if let Some(ref rev) = self.lm_rev {
                                rev.score_reverse_candidate(vocab, surf, right_context, Some(&self.pool))
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        };
                        rescored.push((lp_fwd + rev_w * lp_rev + crf_w * crf_score, path));
                    }
                    rescored.sort_by(|a, b| b.0.total_cmp(&a.0));
                    p = rescored;
                }
            }
            (p, true)
            } else {
                (lexicon_kbest(&edges, n, top_k.max(1), constraints), false)
            }
        } else {
            (lexicon_kbest(&edges, n, top_k.max(1), constraints), false)
        };

        let candidates: Vec<MitsumeCandidate> = paths
            .into_iter()
            .map(|(score, path)| {
                let mut text = String::new();
                let mut segments = Vec::with_capacity(path.len());
                for ei in path {
                    let e = &edges[ei];
                    let seg_r: String = reading_chars[e.start as usize..e.end as usize].iter().collect();
                    text.push_str(&e.surface);
                    segments.push(MitsumeSegment {
                        reading_start: e.start as usize,
                        reading_end: e.end as usize,
                        reading: seg_r,
                        surface: e.surface.clone(),
                        score,
                    });
                }
                MitsumeCandidate { text, score, segments }
            })
            .collect();

        Some(MitsumeConversion {
            reading: reading.to_string(),
            candidates,
            latency_us: start.elapsed().as_micros() as u64,
            used_neural,
        })
    }

    /// Lists ranked alternate candidates for a specific reading span `[start, end)`.
    pub fn candidates_for_span(&self, reading: &str, start: usize, end: usize) -> Vec<(String, f32)> {
        let (edges, _) = build_lattice_with_addons(reading, &self.dict, &self.user_lexicon, &self.addon_lexicon);
        let span_len = end.saturating_sub(start);
        let span_r: String = reading.chars().skip(start).take(span_len).collect();
        let mut cands = span_candidates(&edges, None, start, end);

        // Cap POS-free multi-morpheme combinations below strong full-span Mozc words so entries
        // like `括弧` and `心` are never buried behind spurious splits such as `買っこ` or `こ頃`.
        let mut strong_full_scores: Vec<f32> = edges
            .iter()
            .filter(|e| {
                e.start as usize == start
                    && e.end as usize == end
                    && !e.is_user
                    && e.mozc_cost >= 0
                    && e.mozc_cost <= 6000
                    && ((e.kinds & KIND_PASS) == 0 || e.surface != span_r)
            })
            .map(|e| -(e.mozc_cost as f32) / 1000.0)
            .collect();
        strong_full_scores.sort_by(|a, b| b.total_cmp(a));
        let multi_score_cap: Option<f32> = if !strong_full_scores.is_empty() {
            let anchor_idx = strong_full_scores.len().min(3) - 1;
            Some(strong_full_scores[anchor_idx] - 0.5)
        } else {
            None
        };

        // Include multi-morpheme combinations (e.g. `言っ+た`, `行っ+た` for `いった`) using
        // additive cost + split penalty so garbage 1-char splits never bury real dictionary words.
        if span_len >= 2 {
            let sub_edges: Vec<Edge> = edges
                .iter()
                .filter(|e| {
                    e.start as usize >= start
                        && e.end as usize <= end
                        && (e.end - e.start) > 0
                        && !(e.mozc_cost < 0
                            && e.end - e.start == 1
                            && !e.is_user
                            && (e.kinds & KIND_PASS == 0))
                })
                .map(|e| {
                    let mut c = e.clone();
                    c.start -= start as u16;
                    c.end -= start as u16;
                    c
                })
                .collect();
            let paths = lexicon_kbest(&sub_edges, span_len, 16, &BoundaryConstraints::default());
            let mut added = 0usize;
            let mut seen_multi: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();
            for (_, path) in paths {
                if path.len() < 2 {
                    continue;
                }
                if !path
                    .iter()
                    .any(|&ei| sub_edges[ei].end - sub_edges[ei].start >= 2)
                {
                    continue;
                }
                let has_user_edge = path.iter().any(|&ei| sub_edges[ei].is_user);
                let mut surf = String::new();
                let mut cost_sum = 0.0f32;
                for &ei in &path {
                    let e = &sub_edges[ei];
                    surf.push_str(&e.surface);
                    let mut ec = effective_lexicon_cost(e);
                    if !e.is_user && (e.end - e.start) == 1 && (e.kinds & KIND_PASS) == 0 {
                        ec = ec.max(3800);
                    }
                    cost_sum += -(ec as f32) / 1000.0 + if e.is_user { 4.0 } else { 0.0 };
                }
                if self.user_lexicon.is_suppressed(&span_r, &surf) || !seen_multi.insert(surf.clone()) {
                    continue;
                }
                let mut score = cost_sum - 2.0 * (path.len() - 1) as f32;
                if !has_user_edge {
                    if let Some(cap) = multi_score_cap {
                        if score > cap {
                            score = cap - 0.01 * added as f32;
                        }
                    }
                }
                if let Some(pos) = cands.iter().position(|(s, _)| s == &surf) {
                    if score > cands[pos].1 {
                        cands[pos].1 = score;
                    }
                } else {
                    cands.push((surf, score));
                }
                added += 1;
                if added >= 8 {
                    break;
                }
            }
            cands.sort_by(|a, b| b.1.total_cmp(&a.1));
        }

        let sym_list = symbols::lookup_symbol_candidates(&span_r);
        if !sym_list.is_empty() {
            if symbols::is_single_symbol_char(&span_r) {
                cands.retain(|(s, _)| s != &span_r && !sym_list.contains(&s.as_str()));
                let mut merged = Vec::with_capacity(1 + sym_list.len() + cands.len());
                merged.push((span_r.clone(), 0.0));
                for (i, &sym) in sym_list.iter().enumerate() {
                    if sym != span_r && !self.user_lexicon.is_suppressed(&span_r, sym) {
                        merged.push((sym.to_string(), -0.1 - i as f32 * 0.01));
                    }
                }
                merged.extend(cands);
                cands = merged;
            } else {
                let is_bracket = symbols::is_bracket_reading(&span_r);
                let keep_top: usize = if is_bracket { 2 } else { 4 };
                let top_anchor = cands
                    .get(keep_top.saturating_sub(1))
                    .or_else(|| cands.first())
                    .map_or(-4.0, |(_, sc)| *sc);
                let base_score = if is_bracket {
                    top_anchor - 0.05
                } else {
                    top_anchor - 0.15
                };
                for (i, &sym) in sym_list.iter().enumerate() {
                    if self.user_lexicon.is_suppressed(&span_r, sym) {
                        continue;
                    }
                    let target_score = base_score - i as f32 * 0.01;
                    if let Some(pos) = cands.iter().position(|(s, _)| s == sym) {
                        if cands[pos].1 < target_score {
                            cands[pos].1 = target_score;
                        }
                    } else {
                        cands.push((sym.to_string(), target_score));
                    }
                }
                cands.sort_by(|a, b| b.1.total_cmp(&a.1));
            }
        }
        // Inject opposite half/full-width variants for symbols, numbers, brackets, and Latin runs
        // (strictly leaving prolonged sound mark `ー` U+30FC untouched).
        let is_width_toggleable_span = !span_r.is_empty()
            && span_r != "ー"
            && span_r.chars().all(|c| {
                c == 'ー'
                    || c.is_ascii_graphic()
                    || c == ' '
                    || ('\u{FF01}'..='\u{FF5E}').contains(&c)
                    || matches!(c, '〜' | '～' | '−' | '　')
            });
        let hw = symbols::to_halfwidth_str(&span_r);
        let fw = symbols::to_fullwidth_str(&span_r);
        for (idx, variant) in [hw, fw].into_iter().enumerate() {
            if variant != span_r
                && !variant.is_empty()
                && !self.user_lexicon.is_suppressed(&span_r, &variant)
            {
                if is_width_toggleable_span {
                    if !cands.iter().any(|(s, _)| s == &variant) {
                        let insert_pos = if cands.first().map_or(false, |(s, _)| s == &span_r) {
                            1.min(cands.len())
                        } else {
                            0
                        };
                        cands.insert(insert_pos, (variant, -0.05 - idx as f32 * 0.03));
                    }
                } else if !cands.iter().any(|(s, _)| s == &variant) {
                    cands.push((variant, -4.5 - idx as f32 * 0.05));
                }
            }
        }

        cands.retain(|(s, _)| !self.user_lexicon.is_suppressed(&span_r, s));
        if !cands.iter().any(|(s, _)| s == &span_r) && !self.user_lexicon.is_suppressed(&span_r, &span_r) {
            cands.push((span_r.clone(), -5.0));
        }
        let kata = hira_to_kata(&span_r);
        if kata != span_r
            && !cands.iter().any(|(s, _)| s == &kata)
            && !self.user_lexicon.is_suppressed(&span_r, &kata)
        {
            cands.push((kata, -6.0));
        }
        prioritize_katakana_over_english(&span_r, &mut cands);
        cands
    }
}

/// Returns true if `reading` consists solely of Japanese hiragana, katakana, or `ー`.
pub fn is_kana_reading_str(reading: &str) -> bool {
    !reading.is_empty()
        && reading.chars().all(|c| {
            ('\u{3041}'..='\u{309F}').contains(&c)
                || ('\u{30A1}'..='\u{30FA}').contains(&c)
                || c == 'ー'
        })
}

fn is_katakana_cand(s: &str) -> bool {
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

fn is_english_cand(s: &str) -> bool {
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

/// Stably moves Katakana candidates ahead of the first ASCII English candidate for kana readings,
/// while preserving Kanji / user-dict entries above both and leaving ASCII-typed input untouched.
pub fn prioritize_katakana_over_english(reading: &str, cands: &mut Vec<(String, f32)>) {
    if !is_kana_reading_str(reading) {
        return;
    }
    let Some(first_en_idx) = cands.iter().position(|(s, _)| is_english_cand(s)) else {
        return;
    };
    let has_kata_after = cands[first_en_idx + 1..]
        .iter()
        .any(|(s, _)| is_katakana_cand(s));
    if !has_kata_after {
        return;
    }
    let anchor_score = cands[first_en_idx].1;
    let mut before = Vec::with_capacity(cands.len());
    let mut moved_kata = Vec::new();
    let mut after = Vec::new();
    for (i, item) in cands.drain(..).enumerate() {
        if i < first_en_idx {
            before.push(item);
        } else if is_katakana_cand(&item.0) {
            moved_kata.push(item);
        } else {
            after.push(item);
        }
    }
    let k_cnt = moved_kata.len();
    for (k, (_, sc)) in moved_kata.iter_mut().enumerate() {
        let boosted = anchor_score + 0.05 + (k_cnt - k) as f32 * 0.005;
        if *sc < boosted {
            *sc = boosted;
        }
    }
    cands.extend(before);
    cands.extend(moved_kata);
    cands.extend(after);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fallback_conversion_and_boundary_constraints() {
        let mut eng = MitsumeEngine::fallback_only();
        let res = eng.convert("きょうはいいてんきです", "", "", &BoundaryConstraints::default(), 4);
        assert!(!res.candidates.is_empty());
        assert_eq!(res.candidates[0].text, "今日はいい天気です");

        // Force split between てん|き
        let mut bc = BoundaryConstraints::default();
        bc.pinned.insert(8);
        let split_res = eng.convert("きょうはいいてんきです", "", "", &bc, 3);
        let segs = &split_res.candidates[0].segments;
        assert!(segs.iter().any(|s| s.reading_end == 8), "expected pinned boundary at 8: {segs:?}");

        // Forbid boundary between きょう|は -> forces alternate merge path or graceful relaxation
        let mut bc2 = BoundaryConstraints::default();
        bc2.forbidden.insert(3);
        let merged = eng.convert("きょうはいいてんきです", "", "", &bc2, 3);
        assert!(!merged.candidates.is_empty());
    }

    #[test]
    fn test_crf_marginals_sum_to_one_at_start() {
        let starts = vec![0u16, 0, 1, 2];
        let ends = vec![1u16, 2, 2, 3];
        let phi = vec![0.5f32, 1.2, 0.3, 0.7];
        let bos = vec![0.1f32, -0.2];
        let eos = vec![0.0f32, 0.1];
        let lp = vec![0.1, 0.2, -0.1, 0.3, 0.0, 0.1, 0.2, -0.1];
        let rp = vec![0.2, -0.1, 0.1, 0.0, 0.3, 0.1, -0.2, 0.1];
        let m = marginals_with_temp(&phi, &lp, &rp, 2, &bos, &eos, &starts, &ends, 3, 1.0);
        let sum_start = m[0] + m[1];
        assert!((sum_start - 1.0).abs() < 1e-5, "start marginals sum={sum_start}");
        assert!((m[3] - 1.0).abs() < 1e-5, "final edge marginal={}", m[3]);
    }

    #[test]
    fn test_dict_roundtrip_and_user_lexicon() {
        let mut eng = MitsumeEngine::fallback_only();
        eng.user_lexicon.add("とらひめ", "寅姫IME", 100);
        let cands = eng.candidates_for_span("とらひめ", 0, 4);
        assert!(cands.iter().any(|(s, _)| s == "寅姫IME"));
    }

    #[test]
    fn test_symbol_and_bracket_candidates_for_span() {
        let eng = MitsumeEngine::fallback_only();

        let kakko = eng.candidates_for_span("かっこ", 0, 3);
        let texts: Vec<&str> = kakko.iter().map(|(s, _)| s.as_str()).collect();
        for expected in ["（）", "()", "「」", "『』", "【】"] {
            assert!(texts.contains(&expected), "missing {expected} in {texts:?}");
        }

        let sumi = eng.candidates_for_span("すみつきかっこ", 0, 7);
        let sumi_texts: Vec<&str> = sumi.iter().map(|(s, _)| s.as_str()).collect();
        assert!(sumi_texts.contains(&"【】"), "missing 【】 in {sumi_texts:?}");

        let arrow = eng.candidates_for_span("やじるし", 0, 4);
        let arrow_texts: Vec<&str> = arrow.iter().map(|(s, _)| s.as_str()).collect();
        for expected in ["→", "←", "↑", "↓"] {
            assert!(arrow_texts.contains(&expected), "missing {expected} in {arrow_texts:?}");
        }

        let open_p = eng.candidates_for_span("（", 0, 1);
        assert_eq!(open_p[0].0, "（");
        assert!(open_p.iter().any(|(s, _)| s == "「"));
        assert!(open_p.iter().any(|(s, _)| s == "("));

        let close_p = eng.candidates_for_span("）", 0, 1);
        assert_eq!(close_p[0].0, "）");
        assert!(close_p.iter().any(|(s, _)| s == "」"));
        assert!(close_p.iter().any(|(s, _)| s == ")"));

        let pair_p = eng.candidates_for_span("（）", 0, 2);
        assert!(pair_p.iter().any(|(s, _)| s == "()"), "missing () in {pair_p:?}");

        let num_hw = eng.candidates_for_span("123", 0, 3);
        assert!(num_hw.iter().any(|(s, _)| s == "１２３"), "missing １２３ in {num_hw:?}");
        let num_fw = eng.candidates_for_span("１２３", 0, 3);
        assert!(num_fw.iter().any(|(s, _)| s == "123"), "missing 123 in {num_fw:?}");

        assert_eq!(symbols::to_halfwidth_str("ー"), "ー");
        assert_eq!(symbols::to_fullwidth_str("ー"), "ー");
    }

    #[test]
    fn test_bracket_isolation_in_lattice() {
        let mut eng = MitsumeEngine::fallback_only();
        eng.dict = Dictionary::build_simple(&[
            ("（）", &[("（）", 100)]),
            ("こんにちは", &[("こんにちは", 1200)]),
        ]);
        let r1 = eng.convert("（こんにちは）", "", "", &BoundaryConstraints::default(), 1);
        let segs1: Vec<&str> = r1.candidates[0].segments.iter().map(|s| s.surface.as_str()).collect();
        assert_eq!(segs1, vec!["（", "こんにちは", "）"]);

        let r2 = eng.convert("（）", "", "", &BoundaryConstraints::default(), 1);
        let segs2: Vec<&str> = r2.candidates[0].segments.iter().map(|s| s.surface.as_str()).collect();
        assert_eq!(segs2, vec!["（", "）"]);
    }

    #[test]
    fn test_katakana_prioritized_over_english_and_addon_lexicon() {
        let mut eng = MitsumeEngine::fallback_only();
        eng.dict = Dictionary::build_simple(&[
            ("すわいぷ", &[("Swype", 1200), ("スワイプ", 1800)]),
            ("きょう", &[("今日", 1500), ("京", 4200)]),
        ]);
        let cands_sw = eng.candidates_for_span("すわいぷ", 0, 4);
        let pos_kata = cands_sw.iter().position(|(s, _)| s == "スワイプ").unwrap();
        let pos_en = cands_sw.iter().position(|(s, _)| s == "Swype").unwrap();
        assert!(pos_kata < pos_en, "expected スワイプ before Swype: {cands_sw:?}");

        let cands_ky = eng.candidates_for_span("きょう", 0, 3);
        assert_eq!(cands_ky[0].0, "今日");

        // Add-on lexicon lookup + suppression interaction.
        eng.addon_lexicon.load_tsv_str("# test\nぴかちゅう\tPikachu\tアルファベット\tgen\nぴかちゅう\tピカチュウ\t固有名詞\tnico-pixiv\n");
        let conv = eng.convert("ぴかちゅう", "", "", &BoundaryConstraints::default(), 1);
        assert_eq!(conv.candidates[0].text, "ピカチュウ");
        let cands_pk = eng.candidates_for_span("ぴかちゅう", 0, 5);
        let pk_kata = cands_pk.iter().position(|(s, _)| s == "ピカチュウ").unwrap();
        let pk_en = cands_pk.iter().position(|(s, _)| s == "Pikachu").unwrap();
        assert!(pk_kata < pk_en, "expected ピカチュウ before Pikachu: {cands_pk:?}");

        eng.user_lexicon.import_mozc_tsv("ぴかちゅう\tピカチュウ\t抑制単語\n");
        let cands_supp = eng.candidates_for_span("ぴかちゅう", 0, 5);
        assert!(!cands_supp.iter().any(|(s, _)| s == "ピカチュウ"));
    }

    #[test]
    fn test_multi_morpheme_candidates_for_itta() {
        let mut eng = MitsumeEngine::fallback_only();
        eng.user_lexicon.add("いっ", "言っ", 0);
        eng.user_lexicon.add("いっ", "行っ", 8);
        eng.user_lexicon.add("た", "た", 0);
        eng.user_lexicon.add("いった", "一太", 0);

        let cands = eng.candidates_for_span("いった", 0, 3);
        let texts: Vec<&str> = cands.iter().map(|(s, _)| s.as_str()).collect();
        assert!(texts.contains(&"言った"), "missing 言った in {texts:?}");
        assert!(texts.contains(&"行った"), "missing 行った in {texts:?}");
        // Both should rank near the very top (top 4).
        let pos_iu = texts.iter().position(|&s| s == "言った").unwrap();
        let pos_iku = texts.iter().position(|&s| s == "行った").unwrap();
        assert!(pos_iu < 4 && pos_iku < 4, "expected 言った/行った in top 4: {texts:?}");
    }

    #[test]
    fn test_mozc_user_dict_suppression_and_export() {
        let mut eng = MitsumeEngine::fallback_only();
        let tsv = "# comment line\nとらひめ\t寅姫IME\t固有名詞\tメイン\nきょう\t京\t抑制単語\t誤変換防止\n*\t辺境\t抑制単語\n";
        let loaded = eng.user_lexicon.import_mozc_tsv(tsv);
        assert_eq!(loaded, 3);
        assert!(eng.user_lexicon.is_suppressed("きょう", "京"));
        assert!(eng.user_lexicon.is_suppressed("へんかん", "辺境"));
        assert!(!eng.user_lexicon.is_suppressed("きょう", "今日"));

        let cands_kyou = eng.candidates_for_span("きょう", 0, 3);
        assert!(cands_kyou.iter().any(|(s, _)| s == "今日"));
        assert!(!cands_kyou.iter().any(|(s, _)| s == "京"), "京 should be suppressed: {cands_kyou:?}");

        let cands_torahime = eng.candidates_for_span("とらひめ", 0, 4);
        assert!(cands_torahime.iter().any(|(s, _)| s == "寅姫IME"));

        let exported = eng.user_lexicon.export_mozc_tsv();
        assert!(exported.contains("きょう\t京\t抑制単語\t誤変換防止"));
        assert!(exported.contains("*\t辺境\t抑制単語"));
    }

    #[test]
    fn test_candidates_for_span_prefers_full_mozc_word_over_sudachi_1char_splits() {
        let mut eng = MitsumeEngine::fallback_only();
        // Simulate Sudachi-only low-cost 1-char noise vs real Mozc full-span word.
        let dict = Dictionary::build_simple(&[
            ("かっこ", &[("括弧", 4800)]),
            ("か", &[("か", 1000)]),
            ("っ", &[("っ", 1000)]),
            ("こ", &[("子", 3500)]),
        ]);
        eng.dict = dict;
        let cands = eng.candidates_for_span("かっこ", 0, 3);
        assert_eq!(cands[0].0, "括弧", "expected 括弧 first, got {cands:?}");
        assert!(cands.iter().any(|(s, _)| s == "（）"));
    }

    #[test]
    fn test_user_dict_reading_empty_kaomoji_preserved_and_ignored_for_conversion() {
        let mut eng = MitsumeEngine::fallback_only();
        let tsv = "\t( ˘ω˘ )\t顔文字\tねむい\nかお\t(・∀・)\t顔文字\n\t無視名詞\t名詞\n*\t(￣▽￣)\t顔文字\n";
        let loaded = eng.user_lexicon.import_mozc_tsv(tsv);
        assert_eq!(loaded, 2);
        assert!(eng.user_lexicon.lookup("").is_empty());
        assert!(eng.user_lexicon.lookup("かお").iter().any(|(s, _)| s == "(・∀・)"));

        let exported = eng.user_lexicon.export_mozc_tsv();
        assert!(exported.contains("\t( ˘ω˘ )\t顔文字\tねむい\n"), "exported={exported:?}");
        assert!(exported.contains("かお\t(・∀・)\t顔文字\n"), "exported={exported:?}");
        assert!(!exported.contains("無視名詞"), "exported={exported:?}");
        assert!(!exported.contains("(￣▽￣)"), "exported={exported:?}");
    }
}
