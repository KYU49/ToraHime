pub mod model;
pub mod state;
pub mod tokenizer;
pub mod wkv7;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use thiserror::Error;
use torahime_tensor::{logsumexp, TensorError, ThreadPool};

pub use model::{normalize_2d_gguf_dims, Rwkv7Config, Rwkv7Model, Rwkv7Scratch};
pub use state::{CompactRwkv7State, HistoryRecord, HistoryStateManager, Rwkv7State};
pub use tokenizer::{NagamochiTokenizer, BOS_ID, EOS_ID, PAD_ID, UNK_ID};

#[derive(Debug, Error)]
pub enum NagamochiError {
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
pub struct NagamochiGeneration {
    pub text: String,
    pub score: f32,
    pub used_correction_rag: bool,
    pub latency_us: u64,
}

/// Complete Pure Rust Nagamochi-v1 (RWKV-7) engine with persistent history,
/// Undo restoration, LRU post-correction state RAG, incremental prompt prefix cache,
/// and prefix-trie candidate rescoring.
pub struct NagamochiEngine {
    pub model: Rwkv7Model,
    pub tokenizer: NagamochiTokenizer,
    pub history: HistoryStateManager,
    pub reference_text: Option<String>,
    scratch: Rwkv7Scratch,
    prompt_state: Rwkv7State,
    // Prompt prefix cache state
    cache_gen: u64,
    cached_base_gen: u64,
    cached_rag_key: Option<String>,
    cached_prompt_ids: Vec<u32>,
    cached_prompt_state: Rwkv7State,
    cached_first_logits: Vec<f32>,
    pool: ThreadPool,
}

impl NagamochiEngine {
    fn from_parts(
        model: Rwkv7Model,
        tokenizer: NagamochiTokenizer,
        max_snapshots: usize,
        n_threads: Option<usize>,
    ) -> Self {
        let history = HistoryStateManager::new(
            model.cfg.num_layers,
            model.cfg.hidden_size,
            model.cfg.num_heads,
            model.cfg.head_dim,
            max_snapshots,
        );
        let scratch = model.new_scratch();
        let prompt_state = model.new_state();
        let cached_prompt_state = model.new_state();
        let cached_first_logits = vec![0.0f32; model.cfg.vocab_size];
        let pool = match n_threads {
            Some(t) => ThreadPool::new(t),
            None => ThreadPool::default_for_platform(),
        };
        Self {
            model,
            tokenizer,
            history,
            reference_text: None,
            scratch,
            prompt_state,
            cache_gen: 1,
            cached_base_gen: 0,
            cached_rag_key: None,
            cached_prompt_ids: Vec::new(),
            cached_prompt_state,
            cached_first_logits,
            pool,
        }
    }

    pub fn load_gguf(
        path: &Path,
        repack_q8: bool,
        max_snapshots: usize,
        n_threads: Option<usize>,
    ) -> Result<Self, NagamochiError> {
        let (model, tokenizer) = Rwkv7Model::load_gguf(path, repack_q8)?;
        Ok(Self::from_parts(model, tokenizer, max_snapshots, n_threads))
    }

    pub fn load_safetensors_dir(
        dir: &Path,
        max_snapshots: usize,
        n_threads: Option<usize>,
    ) -> Result<Self, NagamochiError> {
        let (model, tokenizer) = Rwkv7Model::load_safetensors_dir(dir)?;
        Ok(Self::from_parts(model, tokenizer, max_snapshots, n_threads))
    }

    fn invalidate_prompt_cache(&mut self) {
        self.cache_gen = self.cache_gen.wrapping_add(1);
        self.cached_prompt_ids.clear();
        self.cached_rag_key = None;
    }

    /// Updates persistent history with a committed sentence or explicit correction.
    /// Normal commits pass `reading_kata = None, is_correction = false`.
    /// Explicit user corrections pass `reading_kata = Some(kata), is_correction = true` and cache an LRU snapshot.
    pub fn record_commit(&mut self, reading_kata: Option<&str>, surface: &str, is_correction: bool) {
        if self.history.incognito || surface.is_empty() {
            return;
        }
        self.history.begin_commit();
        let ids = self.tokenizer.encode_history_entry(reading_kata, surface);
        self.model.prefill_tokens_with_scratch(
            &ids,
            &mut self.history.main_state,
            &mut self.scratch,
            false,
            Some(&self.pool),
        );
        self.history.finish_commit(
            reading_kata.map(|s| s.to_string()),
            surface.to_string(),
            is_correction,
        );
        self.invalidate_prompt_cache();
    }

    pub fn undo_last_commit(&mut self) -> bool {
        let ok = self.history.undo_last_commit();
        if ok {
            self.invalidate_prompt_cache();
        }
        ok
    }

    pub fn clear_history(&mut self) {
        self.history.clear();
        self.invalidate_prompt_cache();
    }

    pub fn set_incognito(&mut self, incognito: bool) {
        self.history.incognito = incognito;
    }

    /// Prepares `self.prompt_state` and `self.cached_first_logits` for the given prompt and optional
    /// on-demand dictionary prefix injections, reusing the cached prefix state whenever the new
    /// prompt extends the previously cached prompt!
    /// Returns `None` if cancelled before completion (leaving cache untouched).
    fn prepare_prompt_cancellable_with_injections(
        &mut self,
        katakana_reading: &str,
        left_context: &str,
        right_context: &str,
        dict_pairs: &[(String, String)],
        cancel: Option<&AtomicBool>,
    ) -> Option<bool> {
        let prompt_ids = self.tokenizer.build_prompt_with_injections(
            dict_pairs,
            self.reference_text.as_deref(),
            left_context,
            right_context,
            katakana_reading,
        );
        let used_rag = self
            .history
            .recall_correction_state(katakana_reading, &mut self.prompt_state);
        let rag_key = if used_rag {
            Some(katakana_reading.to_string())
        } else {
            None
        };

        let same_base = self.cached_base_gen == self.cache_gen && self.cached_rag_key == rag_key;
        if same_base && self.cached_prompt_ids == prompt_ids && !prompt_ids.is_empty() {
            self.prompt_state.copy_from(&self.cached_prompt_state);
            return Some(used_rag);
        }

        let completed = if same_base
            && !self.cached_prompt_ids.is_empty()
            && prompt_ids.len() > self.cached_prompt_ids.len()
            && prompt_ids.starts_with(&self.cached_prompt_ids)
        {
            // Fast path: live typing appended tokens to the prompt! Reuse cached RWKV-7 state directly.
            let start = self.cached_prompt_ids.len();
            self.prompt_state.copy_from(&self.cached_prompt_state);
            self.model.prefill_tokens_cancellable(
                &prompt_ids[start..],
                &mut self.prompt_state,
                &mut self.scratch,
                true,
                Some(&self.pool),
                cancel,
            )
        } else {
            if !used_rag {
                self.prompt_state.copy_from(&self.history.main_state);
            }
            self.model.prefill_tokens_cancellable(
                &prompt_ids,
                &mut self.prompt_state,
                &mut self.scratch,
                true,
                Some(&self.pool),
                cancel,
            )
        };
        if !completed {
            return None;
        }

        self.cached_base_gen = self.cache_gen;
        self.cached_rag_key = rag_key;
        self.cached_prompt_ids = prompt_ids;
        self.cached_prompt_state.copy_from(&self.prompt_state);
        self.cached_first_logits.copy_from_slice(&self.scratch.logits);
        Some(used_rag)
    }

    fn prepare_prompt_cancellable(
        &mut self,
        katakana_reading: &str,
        left_context: &str,
        right_context: &str,
        cancel: Option<&AtomicBool>,
    ) -> Option<bool> {
        self.prepare_prompt_cancellable_with_injections(
            katakana_reading,
            left_context,
            right_context,
            &[],
            cancel,
        )
    }

    #[allow(dead_code)]
    fn prepare_prompt(
        &mut self,
        katakana_reading: &str,
        left_context: &str,
        right_context: &str,
    ) -> bool {
        self.prepare_prompt_cancellable(katakana_reading, left_context, right_context, None)
            .unwrap_or(false)
    }

    /// Rescores a batch of candidate strings against left+right context and persistent/correction history
    /// using a prefix Trie so shared prefixes are only evaluated once!
    /// Returns `(log_probs, used_correction_rag)`.
    pub fn rescore_candidates(
        &mut self,
        katakana_reading: &str,
        left_context: &str,
        right_context: &str,
        candidates: &[&str],
    ) -> (Vec<f32>, bool) {
        self.rescore_candidates_cancellable(
            katakana_reading,
            left_context,
            right_context,
            candidates,
            None,
        )
        .unwrap_or_else(|| (vec![0.0; candidates.len()], false))
    }

    pub fn rescore_candidates_cancellable(
        &mut self,
        katakana_reading: &str,
        left_context: &str,
        right_context: &str,
        candidates: &[&str],
        cancel: Option<&AtomicBool>,
    ) -> Option<(Vec<f32>, bool)> {
        if candidates.is_empty() {
            return Some((Vec::new(), false));
        }
        let used_rag =
            self.prepare_prompt_cancellable(katakana_reading, left_context, right_context, cancel)?;

        let mut root = TrieNode::default();
        for (idx, &cand) in candidates.iter().enumerate() {
            let mut toks = self.tokenizer.encode(cand);
            toks.push(EOS_ID);
            let mut cur = &mut root;
            for t in toks {
                cur = cur.children.entry(t).or_default();
            }
            cur.leaf_indices.push(idx);
        }

        let mut scores = vec![0.0f32; candidates.len()];
        let first_logits = self.cached_first_logits.clone();
        let base_state = self.prompt_state.clone();
        if !score_trie_node(
            &self.model,
            &root,
            base_state,
            first_logits,
            0.0,
            &mut scores,
            &mut self.scratch,
            Some(&self.pool),
            cancel,
        ) {
            return None;
        }
        Some((scores, used_rag))
    }

    /// Pure Nagamochi greedy conversion using left+right context and persistent/correction history.
    pub fn generate(
        &mut self,
        katakana_reading: &str,
        left_context: &str,
        right_context: &str,
        max_new_tokens: usize,
        budget_ms: u64,
    ) -> NagamochiGeneration {
        self.generate_cancellable(
            katakana_reading,
            left_context,
            right_context,
            max_new_tokens,
            budget_ms,
            None,
        )
        .unwrap_or(NagamochiGeneration {
            text: String::new(),
            score: 0.0,
            used_correction_rag: false,
            latency_us: 0,
        })
    }

    pub fn generate_cancellable(
        &mut self,
        katakana_reading: &str,
        left_context: &str,
        right_context: &str,
        max_new_tokens: usize,
        budget_ms: u64,
        cancel: Option<&AtomicBool>,
    ) -> Option<NagamochiGeneration> {
        self.generate_cancellable_with_injections(
            katakana_reading,
            left_context,
            right_context,
            &[],
            max_new_tokens,
            budget_ms,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_cancellable_with_injections(
        &mut self,
        katakana_reading: &str,
        left_context: &str,
        right_context: &str,
        dict_pairs: &[(String, String)],
        max_new_tokens: usize,
        budget_ms: u64,
        cancel: Option<&AtomicBool>,
    ) -> Option<NagamochiGeneration> {
        let start = Instant::now();
        let used_rag = self.prepare_prompt_cancellable_with_injections(
            katakana_reading,
            left_context,
            right_context,
            dict_pairs,
            cancel,
        )?;
        self.scratch.logits.copy_from_slice(&self.cached_first_logits);

        // Measure decode budget separately from prefill so a long prompt never aborts at 0 tokens.
        let decode_start = Instant::now();
        let mut out_ids = Vec::with_capacity(max_new_tokens);
        let mut total_score = 0.0f32;
        for step in 0..max_new_tokens {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return None;
            }
            if step > 0 && budget_ms > 0 && decode_start.elapsed().as_millis() as u64 >= budget_ms {
                break;
            }
            let (mut best_id, mut best_val) = (EOS_ID, f32::NEG_INFINITY);
            for (i, &val) in self.scratch.logits.iter().enumerate() {
                if val > best_val && i != PAD_ID as usize && i != BOS_ID as usize {
                    best_val = val;
                    best_id = i as u32;
                }
            }
            total_score += best_val;
            if best_id == EOS_ID {
                break;
            }
            out_ids.push(best_id);
            self.model.forward_token_with_scratch(
                best_id,
                &mut self.prompt_state,
                &mut self.scratch,
                true,
                Some(&self.pool),
            );
        }

        Some(NagamochiGeneration {
            text: self.tokenizer.decode(&out_ids),
            score: total_score,
            used_correction_rag: used_rag,
            latency_us: start.elapsed().as_micros() as u64,
        })
    }
}

#[derive(Default)]
struct TrieNode {
    children: BTreeMap<u32, TrieNode>,
    leaf_indices: Vec<usize>,
}

/// Scores a candidate Trie while eliminating per-token `Rwkv7State` (~2.4 MB) clones:
/// single-child chains advance `state` strictly in place, and multi-child forks move `state`
/// into the final child (cloning at most `candidates.len() - 1` times total instead of per token).
#[allow(clippy::too_many_arguments)]
fn score_trie_node(
    model: &Rwkv7Model,
    mut node: &TrieNode,
    mut state: Rwkv7State,
    mut logits: Vec<f32>,
    mut acc_lp: f32,
    out_scores: &mut [f32],
    scratch: &mut Rwkv7Scratch,
    pool: Option<&ThreadPool>,
    cancel: Option<&AtomicBool>,
) -> bool {
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return false;
        }
        if node.children.is_empty() {
            return true;
        }
        let lse = logsumexp(&logits);
        let v_len = logits.len();

        if node.children.len() == 1 {
            let (&tok, child) = node.children.iter().next().unwrap();
            let tid = (tok as usize).min(v_len - 1);
            let next_lp = acc_lp + (logits[tid] - lse);
            for &idx in &child.leaf_indices {
                out_scores[idx] = next_lp;
            }
            if child.children.is_empty() {
                return true;
            }
            model.forward_token_with_scratch(tok, &mut state, scratch, true, pool);
            logits.copy_from_slice(&scratch.logits);
            node = child;
            acc_lp = next_lp;
            continue;
        }

        // Branch point (at most `candidates.len() - 1` times across the entire Trie).
        let mut active_children: Vec<(u32, &TrieNode, f32)> = Vec::with_capacity(node.children.len());
        for (&tok, child) in &node.children {
            let tid = (tok as usize).min(v_len - 1);
            let next_lp = acc_lp + (logits[tid] - lse);
            for &idx in &child.leaf_indices {
                out_scores[idx] = next_lp;
            }
            if !child.children.is_empty() {
                active_children.push((tok, child, next_lp));
            }
        }
        if active_children.is_empty() {
            return true;
        }
        let last_idx = active_children.len() - 1;
        for (ci, &(tok, child, next_lp)) in active_children.iter().enumerate() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return false;
            }
            if ci < last_idx {
                let mut branch_state = state.clone();
                model.forward_token_with_scratch(tok, &mut branch_state, scratch, true, pool);
                let child_logits = scratch.logits.clone();
                if !score_trie_node(
                    model,
                    child,
                    branch_state,
                    child_logits,
                    next_lp,
                    out_scores,
                    scratch,
                    pool,
                    cancel,
                ) {
                    return false;
                }
            } else {
                // Move ownership into the final active child without cloning `state` or `logits`.
                model.forward_token_with_scratch(tok, &mut state, scratch, true, pool);
                logits.copy_from_slice(&scratch.logits);
                node = child;
                acc_lp = next_lp;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wkv7::{wkv7_step_all_heads, wkv7_step_head_scalar};

    fn pseudo(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 0.6 - 0.3
            })
            .collect()
    }

    #[test]
    fn test_wkv7_simd_matches_scalar() {
        let heads = 4;
        let hd = 64;
        let mut s_ref = pseudo(heads * hd * hd, 1);
        let mut s_simd = s_ref.clone();
        let r = pseudo(heads * hd, 2);
        let w_log = pseudo(heads * hd, 3).into_iter().map(|v| -v.abs() - 0.05).collect::<Vec<_>>();
        let k = pseudo(heads * hd, 4);
        let v = pseudo(heads * hd, 5);
        let kk = pseudo(heads * hd, 6);
        let a = pseudo(heads * hd, 7).into_iter().map(|x| x.abs() + 0.1).collect::<Vec<_>>();

        let mut o_ref = vec![0.0f32; heads * hd];
        let mut o_simd = vec![0.0f32; heads * hd];
        for h in 0..heads {
            wkv7_step_head_scalar(
                &mut s_ref[h * hd * hd..(h + 1) * hd * hd],
                hd,
                &r[h * hd..(h + 1) * hd],
                &w_log[h * hd..(h + 1) * hd],
                &k[h * hd..(h + 1) * hd],
                &v[h * hd..(h + 1) * hd],
                &kk[h * hd..(h + 1) * hd],
                &a[h * hd..(h + 1) * hd],
                &mut o_ref[h * hd..(h + 1) * hd],
            );
        }
        wkv7_step_all_heads(&mut s_simd, heads, hd, &r, &w_log, &k, &v, &kk, &a, &mut o_simd);

        for (x, y) in o_ref.iter().zip(o_simd.iter()) {
            assert!((x - y).abs() < 1e-4, "wkv7 out mismatch: {x} vs {y}");
        }
        for (x, y) in s_ref.iter().zip(s_simd.iter()) {
            assert!((x - y).abs() < 1e-4, "wkv7 state mismatch: {x} vs {y}");
        }
    }

    #[test]
    fn test_tokenizer_roundtrip_and_history_rag_undo() {
        let tok = NagamochiTokenizer::byte_fallback_for_tests();
        let text = "今日は寅姫で変換テスト";
        let ids = tok.encode(text);
        assert_eq!(tok.decode(&ids), text);

        let mut mgr = HistoryStateManager::new(2, 16, 2, 8, 4);
        mgr.begin_commit();
        mgr.main_state.wkv[0][0] = 3.5;
        mgr.finish_commit(Some("カナエ".into()), "佳苗".into(), true);
        assert_eq!(mgr.snapshot_count(), 1);

        let mut recalled = Rwkv7State::new(2, 16, 2, 8);
        assert!(mgr.recall_correction_state("カナエサン", &mut recalled));
        assert!((recalled.wkv[0][0] - 3.5).abs() < 0.01);

        assert!(mgr.undo_last_commit());
        assert_eq!(mgr.snapshot_count(), 0);
        assert_eq!(mgr.main_state.wkv[0][0], 0.0);
    }

    #[test]
    fn test_normalize_2d_gguf_dims_and_prompt_injection() {
        assert_eq!(normalize_2d_gguf_dims(&[768, 6000]), Some((768, 6000)));
        assert_eq!(normalize_2d_gguf_dims(&[768, 6000, 1, 1]), Some((768, 6000)));
        assert_eq!(normalize_2d_gguf_dims(&[768, 64, 1]), Some((768, 64)));
        assert_eq!(normalize_2d_gguf_dims(&[768, 1, 1, 6]), None);
        assert_eq!(normalize_2d_gguf_dims(&[768]), None);

        let tok = NagamochiTokenizer::byte_fallback_for_tests();
        let pairs = vec![("ピカチュウ".to_string(), "ピカチュウ".to_string())];
        let ids = tok.build_prompt_with_injections(&pairs, None, "きのう", "", "ピカチュウト");
        let dec = tok.decode(&ids);
        assert!(dec.starts_with("\u{EE00}ピカチュウ\u{EE01}ピカチュウ\u{EE02}きのう\u{EE00}ピカチュウト\u{EE01}"));
    }
}
