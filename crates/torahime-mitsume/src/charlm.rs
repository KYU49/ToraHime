use std::collections::BTreeMap;

use torahime_tensor::{
    dot_f32, gelu_erf, gemv, layernorm, logsumexp, rmsnorm, rope_neox_inplace, silu_mul_inplace,
    PackedWeight, SafetensorsFile, ThreadPool,
};

use crate::config::{CharLmConfig, Vocab, BOS, SEP};
use crate::MitsumeError;

#[derive(Default)]
struct CharTrieNode {
    children: BTreeMap<u32, CharTrieNode>,
    leaf_indices: Vec<usize>,
}

struct LmBlock {
    ln1_w: Vec<f32>,
    ln1_b: Option<Vec<f32>>,
    ln2_w: Vec<f32>,
    ln2_b: Option<Vec<f32>>,
    qkv: PackedWeight,
    proj: PackedWeight,
    fc_gate: Option<PackedWeight>,
    fc_up: PackedWeight,
    fc_down: PackedWeight,
}

#[derive(Clone)]
struct KvCache {
    prefix_ids: Vec<u32>,
    /// Per layer `[kv_heads * prefix_len * head_dim]`
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// Final normalized hidden state at the end of prefix (`[d_model]`).
    last_norm: Vec<f32>,
}

/// Pure Rust SIMD CharLM supporting:
/// - `mitsume-v1-nano` (decoupled shared GQA + RMSNorm + SwiGLU + 2-band adaptive tied embeddings)
/// - `mitsume-v1-xsmall/small/medium` (MHA + LayerNorm + GELU + optional reverse context scoring)
/// - Lossless left-context Prefix KV cache reused across live-typing keystrokes.
pub struct MitsumeCharLm {
    pub cfg: CharLmConfig,
    d_model: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    use_rmsnorm: bool,
    emb_rows: usize,
    emb_f32: Vec<f32>,
    emb_head: PackedWeight,
    norm_w: Vec<f32>,
    norm_b: Option<Vec<f32>>,
    blocks: Vec<LmBlock>,
    cache: Option<KvCache>,
}

impl MitsumeCharLm {
    pub fn load(st: &SafetensorsFile, cfg: &CharLmConfig, prefix: &str) -> Result<Self, MitsumeError> {
        let d = cfg.d_model;
        let heads = cfg.heads;
        let kv_heads = cfg.kv_heads.unwrap_or(heads);
        let head_dim = d / heads;

        // 1. Embeddings (standard OR 2-band adaptive tied embeddings expanded once at load!)
        let (emb_rows, emb_f32) = if st.get(&format!("{prefix}.emb.weight")).is_some() {
            let (sh, v) = st.read_f32_vec(&format!("{prefix}.emb.weight"))?;
            (sh[0], v)
        } else {
            let (hs, h) = st.read_f32_vec(&format!("{prefix}.emb_head.weight"))?;
            let (ts, t) = st.read_f32_vec(&format!("{prefix}.emb_tail.weight"))?;
            let (_, proj) = st.read_f32_vec(&format!("{prefix}.emb_tail_proj.weight"))?;
            let cut = hs[0];
            let n_tail = ts[0];
            let td = ts[1];
            let mut full = vec![0.0f32; (cut + n_tail) * d];
            full[..h.len()].copy_from_slice(&h);
            for r in 0..n_tail {
                let trow = &t[r * td..(r + 1) * td];
                let out = &mut full[(cut + r) * d..(cut + r + 1) * d];
                for c in 0..d {
                    out[c] = dot_f32(trow, &proj[c * td..(c + 1) * td]);
                }
            }
            (cut + n_tail, full)
        };
        let emb_head = PackedWeight::from_safetensors_f16(
            emb_rows,
            d,
            torahime_tensor::DType::F32,
            bytemuck_f32_as_bytes(&emb_f32),
        )?;

        let norm_w = st.read_f32_vec(&format!("{prefix}.norm.weight"))?.1;
        let norm_b = st.get(&format!("{prefix}.norm.bias")).map(|m| {
            torahime_tensor::safetensors::decode_bytes_to_f32(m.dtype, st.raw_bytes(m)).unwrap()
        });
        let use_rmsnorm = norm_b.is_none();
        let is_decoupled = st.get(&format!("{prefix}.attns.0.qkv.weight")).is_some();

        let mut blocks = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let (ln_p, attn_p, ffn_p) = if is_decoupled {
                let ai = cfg
                    .attn_map
                    .as_ref()
                    .and_then(|m| m.get(l).copied())
                    .unwrap_or(l % 2);
                let fi = cfg
                    .ffn_map
                    .as_ref()
                    .and_then(|m| m.get(l).copied())
                    .unwrap_or(l);
                (
                    format!("{prefix}.layers.{l}"),
                    format!("{prefix}.attns.{ai}"),
                    format!("{prefix}.ffns.{fi}"),
                )
            } else {
                let bi = cfg
                    .layer_map
                    .as_ref()
                    .and_then(|m| m.get(l).copied())
                    .unwrap_or(l);
                let p = format!("{prefix}.blocks.{bi}");
                let lp = if st.get(&format!("{prefix}.layers.{l}.ln1.weight")).is_some() {
                    format!("{prefix}.layers.{l}")
                } else {
                    p.clone()
                };
                (lp, p.clone(), p)
            };

            let ln1_w = st.read_f32_vec(&format!("{ln_p}.ln1.weight"))?.1;
            let ln1_b = if !use_rmsnorm {
                Some(st.read_f32_vec(&format!("{ln_p}.ln1.bias"))?.1)
            } else {
                None
            };
            let ln2_w = st.read_f32_vec(&format!("{ln_p}.ln2.weight"))?.1;
            let ln2_b = if !use_rmsnorm {
                Some(st.read_f32_vec(&format!("{ln_p}.ln2.bias"))?.1)
            } else {
                None
            };

            let (qkv_meta, qkv_bytes) = st.tensor_bytes(&format!("{attn_p}.qkv.weight"))?;
            let qkv = PackedWeight::from_safetensors_f16(
                qkv_meta.shape[0],
                qkv_meta.shape[1],
                qkv_meta.dtype,
                qkv_bytes,
            )?;
            let (proj_meta, proj_bytes) = st.tensor_bytes(&format!("{attn_p}.proj.weight"))?;
            let proj = PackedWeight::from_safetensors_f16(
                proj_meta.shape[0],
                proj_meta.shape[1],
                proj_meta.dtype,
                proj_bytes,
            )?;

            let is_swiglu = st.get(&format!("{ffn_p}.fc_gate.weight")).is_some();
            let (fc_gate, fc_up, fc_down) = if is_swiglu {
                let (gm, gb) = st.tensor_bytes(&format!("{ffn_p}.fc_gate.weight"))?;
                let (um, ub) = st.tensor_bytes(&format!("{ffn_p}.fc_up.weight"))?;
                let (dm, db) = st.tensor_bytes(&format!("{ffn_p}.fc_down.weight"))?;
                (
                    Some(PackedWeight::from_safetensors_f16(gm.shape[0], gm.shape[1], gm.dtype, gb)?),
                    PackedWeight::from_safetensors_f16(um.shape[0], um.shape[1], um.dtype, ub)?,
                    PackedWeight::from_safetensors_f16(dm.shape[0], dm.shape[1], dm.dtype, db)?,
                )
            } else {
                let (u_m, u_b) = st.tensor_bytes(&format!("{ffn_p}.fc1.weight"))?;
                let (d_m, d_b) = st.tensor_bytes(&format!("{ffn_p}.fc2.weight"))?;
                (
                    None,
                    PackedWeight::from_safetensors_f16(u_m.shape[0], u_m.shape[1], u_m.dtype, u_b)?,
                    PackedWeight::from_safetensors_f16(d_m.shape[0], d_m.shape[1], d_m.dtype, d_b)?,
                )
            };

            blocks.push(LmBlock {
                ln1_w,
                ln1_b,
                ln2_w,
                ln2_b,
                qkv,
                proj,
                fc_gate,
                fc_up,
                fc_down,
            });
        }

        Ok(Self {
            cfg: cfg.clone(),
            d_model: d,
            heads,
            kv_heads,
            head_dim,
            use_rmsnorm,
            emb_rows,
            emb_f32,
            emb_head,
            norm_w,
            norm_b,
            blocks,
            cache: None,
        })
    }

    pub fn clear_cache(&mut self) {
        self.cache = None;
    }

    #[inline]
    fn apply_norm(&self, x: &[f32], w: &[f32], b: Option<&[f32]>, out: &mut [f32]) {
        if self.use_rmsnorm {
            rmsnorm(x, w, 1e-5, out);
        } else {
            layernorm(x, w, b, 1e-5, out);
        }
    }

    /// Ensures the left-context Prefix KV cache holds `[BOS] + tail(context) + [SEP]`.
    pub fn prefill_prefix(&mut self, vocab: &Vocab, left_context: &str, pool: Option<&ThreadPool>) {
        let chars: Vec<char> = left_context.chars().collect();
        let max_c = self.cfg.max_context;
        let tail = &chars[chars.len().saturating_sub(max_c)..];
        let mut ids = Vec::with_capacity(tail.len() + 2);
        ids.push(BOS);
        ids.extend(tail.iter().map(|&c| vocab.id(c)));
        ids.push(SEP);

        if let Some(ref c) = self.cache {
            if c.prefix_ids == ids {
                return;
            }
        }

        let n_layers = self.blocks.len();
        let mut k_cache = vec![Vec::new(); n_layers];
        let mut v_cache = vec![Vec::new(); n_layers];
        let mut last_norm = vec![0.0f32; self.d_model];
        for (pos, &tok) in ids.iter().enumerate() {
            let h = self.step_token(tok, pos, &mut k_cache, &mut v_cache, pool);
            if pos + 1 == ids.len() {
                last_norm = h;
            }
        }
        self.cache = Some(KvCache {
            prefix_ids: ids,
            k: k_cache,
            v: v_cache,
            last_norm,
        });
    }

    /// Computes exact total log-probability of `surface` given the currently cached left context.
    /// Reuses the cached Prefix KV states without mutating them (clones only the tiny delta!).
    pub fn score_candidate(
        &mut self,
        vocab: &Vocab,
        left_context: &str,
        surface: &str,
        pool: Option<&ThreadPool>,
    ) -> f32 {
        self.prefill_prefix(vocab, left_context, pool);
        let base = self.cache.as_ref().unwrap();
        let p_len = base.prefix_ids.len();
        let mut k_work = base.k.clone();
        let mut v_work = base.v.clone();
        let mut prev_h = base.last_norm.clone();
        let mut logits = vec![0.0f32; self.emb_rows];
        let mut total_lp = 0.0f32;
        let out_v = self.cfg.vocab_size.min(self.emb_rows);

        for (step, ch) in surface.chars().enumerate() {
            let tok = vocab.id(ch);
            gemv(&self.emb_head, &prev_h, &mut logits, pool);
            let lse = logsumexp(&logits[..out_v]);
            let tid = (tok as usize).min(out_v - 1);
            total_lp += logits[tid] - lse;
            prev_h = self.step_token(tok, p_len + step, &mut k_work, &mut v_work, pool);
        }
        total_lp
    }

    /// Scores multiple candidate strings sharing left-context KV cache AND common surface character prefixes
    /// (avoids re-running Transformer blocks & `emb_head` projection on shared prefixes).
    pub fn score_candidates_trie(
        &mut self,
        vocab: &Vocab,
        left_context: &str,
        surfaces: &[&str],
        pool: Option<&ThreadPool>,
    ) -> Vec<f32> {
        if surfaces.is_empty() {
            return Vec::new();
        }
        self.prefill_prefix(vocab, left_context, pool);
        let base = self.cache.as_ref().unwrap();
        let p_len = base.prefix_ids.len();
        let mut root = CharTrieNode::default();
        for (idx, &surf) in surfaces.iter().enumerate() {
            let mut cur = &mut root;
            for ch in surf.chars() {
                cur = cur.children.entry(vocab.id(ch)).or_default();
            }
            cur.leaf_indices.push(idx);
        }
        let mut scores = vec![0.0f32; surfaces.len()];
        let k_base = base.k.clone();
        let v_base = base.v.clone();
        let h_base = base.last_norm.clone();
        let mut logits = vec![0.0f32; self.emb_rows];
        self.walk_char_trie(
            &root,
            p_len,
            &k_base,
            &v_base,
            &h_base,
            0.0,
            &mut logits,
            &mut scores,
            pool,
        );
        scores
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_char_trie(
        &self,
        node: &CharTrieNode,
        pos: usize,
        k_state: &[Vec<f32>],
        v_state: &[Vec<f32>],
        prev_h: &[f32],
        acc_lp: f32,
        logits: &mut [f32],
        out_scores: &mut [f32],
        pool: Option<&ThreadPool>,
    ) {
        if node.children.is_empty() {
            return;
        }
        let out_v = self.cfg.vocab_size.min(self.emb_rows);
        gemv(&self.emb_head, prev_h, logits, pool);
        let lse = logsumexp(&logits[..out_v]);
        for (&tok, child) in &node.children {
            let tid = (tok as usize).min(out_v - 1);
            let next_lp = acc_lp + (logits[tid] - lse);
            for &idx in &child.leaf_indices {
                out_scores[idx] = next_lp;
            }
            if !child.children.is_empty() {
                let mut kw = k_state.to_vec();
                let mut vw = v_state.to_vec();
                let next_h = self.step_token(tok, pos, &mut kw, &mut vw, pool);
                self.walk_char_trie(
                    child,
                    pos + 1,
                    &kw,
                    &vw,
                    &next_h,
                    next_lp,
                    logits,
                    out_scores,
                    pool,
                );
            }
        }
    }

    /// Computes reverse-context log-probability (for models supporting `rev_bos` right context).
    pub fn score_reverse_candidate(
        &self,
        vocab: &Vocab,
        surface: &str,
        right_context: &str,
        pool: Option<&ThreadPool>,
    ) -> f32 {
        let Some(rev_bos) = self.cfg.rev_bos else {
            return 0.0;
        };
        let rmax = self.cfg.rev_max_context.unwrap_or(32);
        let rchars: Vec<char> = right_context.chars().take(rmax).collect();
        let n_layers = self.blocks.len();
        let mut k_cache = vec![Vec::new(); n_layers];
        let mut v_cache = vec![Vec::new(); n_layers];
        let mut pos = 0usize;
        let mut prev_h = self.step_token(rev_bos, pos, &mut k_cache, &mut v_cache, pool);
        pos += 1;
        for &rc in rchars.iter().rev() {
            prev_h = self.step_token(vocab.id(rc), pos, &mut k_cache, &mut v_cache, pool);
            pos += 1;
        }
        let mut logits = vec![0.0f32; self.emb_rows];
        let out_v = self.cfg.vocab_size.min(self.emb_rows);
        let mut total_lp = 0.0f32;
        for sc in surface.chars().rev() {
            let tok = vocab.id(sc);
            gemv(&self.emb_head, &prev_h, &mut logits, pool);
            let lse = logsumexp(&logits[..out_v]);
            let tid = (tok as usize).min(out_v - 1);
            total_lp += logits[tid] - lse;
            prev_h = self.step_token(tok, pos, &mut k_cache, &mut v_cache, pool);
            pos += 1;
        }
        total_lp
    }

    fn step_token(
        &self,
        tok: u32,
        pos: usize,
        k_cache: &mut [Vec<f32>],
        v_cache: &mut [Vec<f32>],
        pool: Option<&ThreadPool>,
    ) -> Vec<f32> {
        let d = self.d_model;
        let h_cnt = self.heads;
        let kv_cnt = self.kv_heads;
        let hd = self.head_dim;
        let kv_dim = kv_cnt * hd;
        let gqa_group = h_cnt / kv_cnt;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let tid = (tok as usize).min(self.emb_rows - 1);
        let mut x = self.emb_f32[tid * d..(tid + 1) * d].to_vec();
        let mut norm = vec![0.0f32; d];
        let mut qkv = vec![0.0f32; (h_cnt + 2 * kv_cnt) * hd];
        let mut ctx = vec![0.0f32; d];
        let mut proj = vec![0.0f32; d];

        for (l, blk) in self.blocks.iter().enumerate() {
            self.apply_norm(&x, &blk.ln1_w, blk.ln1_b.as_deref(), &mut norm);
            gemv(&blk.qkv, &norm, &mut qkv, pool);

            for h in 0..h_cnt {
                rope_neox_inplace(&mut qkv[h * hd..(h + 1) * hd], pos, 10000.0);
            }
            for kh in 0..kv_cnt {
                let off = d + kh * hd;
                rope_neox_inplace(&mut qkv[off..off + hd], pos, 10000.0);
            }
            k_cache[l].extend_from_slice(&qkv[d..d + kv_dim]);
            v_cache[l].extend_from_slice(&qkv[d + kv_dim..d + 2 * kv_dim]);
            let t_kv = k_cache[l].len() / kv_dim;

            ctx.fill(0.0);
            let mut scores = vec![0.0f32; t_kv];
            for h in 0..h_cnt {
                let kh = h / gqa_group;
                let q = &qkv[h * hd..(h + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for s in 0..t_kv {
                    let k = &k_cache[l][s * kv_dim + kh * hd..s * kv_dim + (kh + 1) * hd];
                    let v = dot_f32(q, k) * scale;
                    scores[s] = v;
                    if v > max_s {
                        max_s = v;
                    }
                }
                let mut sum = 0.0f32;
                for v in &mut scores {
                    let e = (*v - max_s).exp();
                    *v = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                let out_h = &mut ctx[h * hd..(h + 1) * hd];
                for s in 0..t_kv {
                    let wt = scores[s] * inv;
                    let vvec = &v_cache[l][s * kv_dim + kh * hd..s * kv_dim + (kh + 1) * hd];
                    for c in 0..hd {
                        out_h[c] += wt * vvec[c];
                    }
                }
            }
            gemv(&blk.proj, &ctx, &mut proj, pool);
            for i in 0..d {
                x[i] += proj[i];
            }

            self.apply_norm(&x, &blk.ln2_w, blk.ln2_b.as_deref(), &mut norm);
            let f = blk.fc_up.rows();
            let mut up = vec![0.0f32; f];
            gemv(&blk.fc_up, &norm, &mut up, pool);
            if let Some(ref fg) = blk.fc_gate {
                let mut gate = vec![0.0f32; f];
                gemv(fg, &norm, &mut gate, pool);
                silu_mul_inplace(&mut gate, &up);
                gemv(&blk.fc_down, &gate, &mut proj, pool);
            } else {
                for v in &mut up {
                    *v = gelu_erf(*v);
                }
                gemv(&blk.fc_down, &up, &mut proj, pool);
            }
            for i in 0..d {
                x[i] += proj[i];
            }
        }

        let mut out_norm = vec![0.0f32; d];
        self.apply_norm(&x, &self.norm_w, self.norm_b.as_deref(), &mut out_norm);
        out_norm
    }
}

fn bytemuck_f32_as_bytes(s: &[f32]) -> &[u8] {
    // SAFETY: plain f32 slice viewed as immutable bytes for conversion helper.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}
