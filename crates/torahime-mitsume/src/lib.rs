pub mod charlm;
pub mod config;
pub mod crf;
pub mod dict;
pub mod inflate;
pub mod lattice;
pub mod pruner;

use std::path::Path;
use std::time::Instant;

use thiserror::Error;
use torahime_tensor::{SafetensorsFile, ScratchArena, TensorError, ThreadPool};

pub use charlm::MitsumeCharLm;
pub use config::{ModelConfig, Vocab};
pub use crf::{kbest_paths, lexicon_kbest, marginals_with_temp, span_candidates, BoundaryConstraints};
pub use dict::{builtin_fallback_dict, Dictionary, UserLexicon};
pub use lattice::{build_lattice, ensure_merged_span_edges, hira_to_kata, kata_to_hira, Edge};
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
        let start = Instant::now();
        let (mut edges, n) = build_lattice(reading, &self.dict, &self.user_lexicon);
        ensure_merged_span_edges(reading, &mut edges, constraints);
        if n == 0 || edges.is_empty() {
            return MitsumeConversion {
                reading: reading.to_string(),
                candidates: Vec::new(),
                latency_us: start.elapsed().as_micros() as u64,
                used_neural: false,
            };
        }

        let reading_chars: Vec<char> = reading.chars().collect();
        let (paths, used_neural) = if let (Some(ref pruner), Some(ref vocab)) = (&self.pruner, &self.vocab) {
            let po = pruner.score_lattice(vocab, left_context, reading, &edges, Some(&self.pool), &mut self.arena);
            let starts: Vec<u16> = edges.iter().map(|e| e.start).collect();
            let ends: Vec<u16> = edges.iter().map(|e| e.end).collect();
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
                top_k.max(1).min(8),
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
                    top_k.max(1).min(8),
                    &BoundaryConstraints::default(),
                )
            } else {
                k
            };

            // Finalist CharLM reranking with left context KV cache + prefix-trie sharing + optional right context reverse scoring.
            if p.len() > 1 {
                if let Some(ref mut fwd) = self.lm_fwd {
                    let crf_w = fwd.cfg.exact_pruner_weight.or(fwd.cfg.crf_weight).unwrap_or(0.45);
                    let rev_w = fwd.cfg.rev_ctx_weight.unwrap_or(0.4);
                    let surfs: Vec<String> = p
                        .iter()
                        .map(|(_, path)| path.iter().map(|&ei| edges[ei].surface.as_str()).collect())
                        .collect();
                    let surf_refs: Vec<&str> = surfs.iter().map(|s| s.as_str()).collect();
                    let fwd_lps = fwd.score_candidates_trie(vocab, left_context, &surf_refs, Some(&self.pool));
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

        MitsumeConversion {
            reading: reading.to_string(),
            candidates,
            latency_us: start.elapsed().as_micros() as u64,
            used_neural,
        }
    }

    /// Lists ranked alternate candidates for a specific reading span `[start, end)`.
    pub fn candidates_for_span(&self, reading: &str, start: usize, end: usize) -> Vec<(String, f32)> {
        let (edges, _) = build_lattice(reading, &self.dict, &self.user_lexicon);
        let mut cands = span_candidates(&edges, None, start, end);
        let span_r: String = reading.chars().skip(start).take(end.saturating_sub(start)).collect();
        if !cands.iter().any(|(s, _)| s == &span_r) {
            cands.push((span_r.clone(), -5.0));
        }
        let kata = hira_to_kata(&span_r);
        if kata != span_r && !cands.iter().any(|(s, _)| s == &kata) {
            cands.push((kata, -6.0));
        }
        cands
    }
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
}
