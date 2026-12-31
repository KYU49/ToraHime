use rustc_hash::FxHashMap;
use torahime_tensor::{
    dot_f32, gelu_erf, gemm_batch, gemv, layernorm, PackedWeight, SafetensorsFile, ScratchArena,
    ThreadPool,
};

use crate::config::{
    PrunerConfig, Vocab, BOS, EOS, MAX_CONTEXT, MAX_SURFACE_CHARS, MAX_TOKENS, PAD, SEP,
};
use crate::crf::{marginals_with_temp, EdgeStackPlan, REL_OVERLAP};
use crate::lattice::Edge;
use crate::MitsumeError;

struct LnW {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct LinW {
    w: PackedWeight,
    b: Option<Vec<f32>>,
}

struct AttnW {
    in_w: PackedWeight,
    in_b: Vec<f32>,
    out_w: PackedWeight,
    out_b: Vec<f32>,
}

struct CrossAttnW {
    q_w: PackedWeight,
    q_b: Vec<f32>,
    kv_w: PackedWeight,
    kv_b: Vec<f32>,
    out_w: PackedWeight,
    out_b: Vec<f32>,
}

struct EncLayerW {
    norm1: LnW,
    norm2: LnW,
    attn: AttnW,
    fc1: LinW,
    fc2: LinW,
}

struct StackLayerW {
    norm1: LnW,
    norm2: LnW,
    norm3: LnW,
    self_attn: AttnW,
    cross_attn: CrossAttnW,
    fc1: LinW,
    fc2: LinW,
    rel_emb: Vec<f32>,    // [heads, 6]
    marg_scale: Vec<f32>, // [heads]
}

struct ScoreHeadW {
    unary_norm: LnW,
    out_norm: LnW,
    unary_fc1: LinW,
    unary_fc2: LinW,
    factor_w: PackedWeight,
    factor_b: Vec<f32>,
}

pub struct PrunerOutput {
    pub phi: Vec<f32>,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

pub struct MitsumePruner {
    pub cfg: PrunerConfig,
    char_vocab: usize,
    char_emb: Vec<f32>,
    seg_emb: Vec<f32>,
    pos_emb: Vec<f32>,
    surf_len_emb: Vec<f32>,
    feat_tables: [Vec<f32>; 5],
    feat_rows: [usize; 5],
    word_dim: usize,
    word_buckets: usize,
    word_emb_i8: Vec<i8>,
    word_emb_scale: Vec<f32>,
    word_emb_f32: Vec<f32>,
    word_hash: Option<[[i64; MAX_SURFACE_CHARS]; 2]>,
    surf_proj: LinW,
    word_proj: Option<PackedWeight>,
    span_proj: LinW,
    inter_span_proj: Option<LinW>,
    cond_proj: Option<LinW>,
    enc_norm: LnW,
    edge_norm: LnW,
    inter_norm: Option<LnW>,
    inter_edge_norm: Option<LnW>,
    stack_mem_norm: Option<LnW>,
    enc_layers: Vec<EncLayerW>,
    stack_layers: Vec<StackLayerW>,
    final_scores: ScoreHeadW,
    inter_scores: Option<ScoreHeadW>,
}

fn load_vec(st: &SafetensorsFile, name: &str) -> Result<Vec<f32>, MitsumeError> {
    Ok(st.read_f32_vec(name)?.1)
}

fn load_ln(st: &SafetensorsFile, prefix: &str) -> Result<LnW, MitsumeError> {
    Ok(LnW {
        w: load_vec(st, &format!("{prefix}.weight"))?,
        b: load_vec(st, &format!("{prefix}.bias"))?,
    })
}

fn load_pw_f32(st: &SafetensorsFile, name: &str) -> Result<PackedWeight, MitsumeError> {
    let (shape, data) = st.read_f32_vec(name)?;
    if shape.len() != 2 {
        return Err(MitsumeError::Format(format!("{name}: expected 2D weight")));
    }
    Ok(PackedWeight::F32 {
        rows: shape[0],
        cols: shape[1],
        data,
    })
}

fn load_lin(st: &SafetensorsFile, prefix: &str, has_bias: bool) -> Result<LinW, MitsumeError> {
    Ok(LinW {
        w: load_pw_f32(st, &format!("{prefix}.weight"))?,
        b: if has_bias {
            Some(load_vec(st, &format!("{prefix}.bias"))?)
        } else {
            None
        },
    })
}

fn load_pw_q8(st: &SafetensorsFile, name: &str) -> Result<PackedWeight, MitsumeError> {
    let (meta, bytes) = st.tensor_bytes(name)?;
    if meta.shape.len() != 2 {
        return Err(MitsumeError::Format(format!("{name}: expected 2D weight")));
    }
    Ok(PackedWeight::from_safetensors_q8(
        meta.shape[0],
        meta.shape[1],
        meta.dtype,
        bytes,
    )?)
}

fn load_lin_q8(st: &SafetensorsFile, prefix: &str, has_bias: bool) -> Result<LinW, MitsumeError> {
    Ok(LinW {
        w: load_pw_q8(st, &format!("{prefix}.weight"))?,
        b: if has_bias {
            Some(load_vec(st, &format!("{prefix}.bias"))?)
        } else {
            None
        },
    })
}

fn load_attn(st: &SafetensorsFile, prefix: &str) -> Result<AttnW, MitsumeError> {
    Ok(AttnW {
        in_w: load_pw_q8(st, &format!("{prefix}.in_proj_weight"))?,
        in_b: load_vec(st, &format!("{prefix}.in_proj_bias"))?,
        out_w: load_pw_q8(st, &format!("{prefix}.out_proj.weight"))?,
        out_b: load_vec(st, &format!("{prefix}.out_proj.bias"))?,
    })
}

fn load_cross_attn(st: &SafetensorsFile, prefix: &str) -> Result<CrossAttnW, MitsumeError> {
    let (in_shape, in_all) = st.read_f32_vec(&format!("{prefix}.in_proj_weight"))?;
    let in_b_all = load_vec(st, &format!("{prefix}.in_proj_bias"))?;
    let d = in_shape[1];
    let q_w = PackedWeight::Q8(torahime_tensor::Q8Matrix::from_f32_row_major(
        d,
        d,
        &in_all[..d * d],
    ));
    let kv_w = PackedWeight::Q8(torahime_tensor::Q8Matrix::from_f32_row_major(
        2 * d,
        d,
        &in_all[d * d..],
    ));
    Ok(CrossAttnW {
        q_w,
        q_b: in_b_all[..d].to_vec(),
        kv_w,
        kv_b: in_b_all[d..].to_vec(),
        out_w: load_pw_q8(st, &format!("{prefix}.out_proj.weight"))?,
        out_b: load_vec(st, &format!("{prefix}.out_proj.bias"))?,
    })
}

fn load_score_head(st: &SafetensorsFile, pfx: &str, inter: bool) -> Result<ScoreHeadW, MitsumeError> {
    let (un_pfx, u_pfx, o_pfx, l_pfx, r_pfx) = if inter {
        (
            format!("{pfx}.inter_edge_norm"),
            format!("{pfx}.inter_unary"),
            format!("{pfx}.inter_out_norm"),
            format!("{pfx}.inter_left"),
            format!("{pfx}.inter_right"),
        )
    } else {
        (
            format!("{pfx}.edge_norm"),
            format!("{pfx}.unary"),
            format!("{pfx}.out_norm"),
            format!("{pfx}.left"),
            format!("{pfx}.right"),
        )
    };
    let (ls, lw) = st.read_f32_vec(&format!("{l_pfx}.weight"))?;
    let (_, rw) = st.read_f32_vec(&format!("{r_pfx}.weight"))?;
    let lb = load_vec(st, &format!("{l_pfx}.bias"))?;
    let rb = load_vec(st, &format!("{r_pfx}.bias"))?;
    let rank = ls[0];
    let d = ls[1];
    let mut factor_w = Vec::with_capacity(2 * rank * d);
    factor_w.extend_from_slice(&lw);
    factor_w.extend_from_slice(&rw);
    let mut factor_b = Vec::with_capacity(2 * rank);
    factor_b.extend_from_slice(&lb);
    factor_b.extend_from_slice(&rb);
    let _ = un_pfx;
    Ok(ScoreHeadW {
        unary_norm: load_ln(st, &format!("{u_pfx}.0"))?,
        out_norm: load_ln(st, &o_pfx)?,
        unary_fc1: load_lin(st, &format!("{u_pfx}.1"), true)?,
        unary_fc2: load_lin(st, &format!("{u_pfx}.3"), true)?,
        factor_w: PackedWeight::F32 {
            rows: 2 * rank,
            cols: d,
            data: factor_w,
        },
        factor_b,
    })
}

fn load_span_proj(st: &SafetensorsFile, prefix: &str, d: usize) -> Result<LinW, MitsumeError> {
    let (shape, w_raw) = st.read_f32_vec(&format!("{prefix}.weight"))?;
    if shape.len() != 2 || shape[0] != d || shape[1] != 3 * d {
        return Err(MitsumeError::Format(format!(
            "{prefix}.weight: expected [{d}, {}], got {shape:?}",
            3 * d
        )));
    }
    let mut w_re = vec![0.0f32; 3 * d * d];
    for part in 0..3 {
        for out_c in 0..d {
            for in_c in 0..d {
                w_re[(part * d + out_c) * d + in_c] =
                    w_raw[out_c * 3 * d + part * d + in_c];
            }
        }
    }
    Ok(LinW {
        w: PackedWeight::F32 {
            rows: 3 * d,
            cols: d,
            data: w_re,
        },
        b: Some(load_vec(st, &format!("{prefix}.bias"))?),
    })
}

impl MitsumePruner {
    pub fn load(st: &SafetensorsFile, cfg: &PrunerConfig) -> Result<Self, MitsumeError> {
        let p = "pruner";
        let d = cfg.d_model;
        let (char_vocab, char_emb) = if st.get(&format!("{p}.char_emb.weight")).is_some() {
            let (sh, v) = st.read_f32_vec(&format!("{p}.char_emb.weight"))?;
            (sh[0], v)
        } else {
            let (hs, h) = st.read_f32_vec(&format!("{p}.char_emb_head.weight"))?;
            let (ts, t) = st.read_f32_vec(&format!("{p}.char_emb_tail.weight"))?;
            let (_, proj) = st.read_f32_vec(&format!("{p}.char_emb_tail_proj.weight"))?;
            let n_head = hs[0];
            let n_tail = ts[0];
            let td = ts[1];
            let mut full = vec![0.0f32; (n_head + n_tail) * d];
            full[..h.len()].copy_from_slice(&h);
            for r in 0..n_tail {
                let trow = &t[r * td..(r + 1) * td];
                let out = &mut full[(n_head + r) * d..(n_head + r + 1) * d];
                for c in 0..d {
                    let prow = &proj[c * td..(c + 1) * td];
                    out[c] = dot_f32(trow, prow);
                }
            }
            (n_head + n_tail, full)
        };

        let seg_emb = load_vec(st, &format!("{p}.seg_emb.weight"))?;
        let pos_emb = load_vec(st, &format!("{p}.pos_emb.weight"))?;
        let surf_len_emb = load_vec(st, &format!("{p}.surf_len_emb.weight"))?;

        let ft_names = [
            "kind_emb",
            "rank_emb",
            "mcost_emb",
            "scost_emb",
            "len_emb",
        ];
        let mut feat_rows = [0usize; 5];
        let mut feat_tables: [Vec<f32>; 5] = Default::default();
        for i in 0..5 {
            let (sh, v) = st.read_f32_vec(&format!("{p}.{}.weight", ft_names[i]))?;
            feat_rows[i] = sh[0];
            feat_tables[i] = v;
        }

        let mut word_dim = 0usize;
        let mut word_buckets = 0usize;
        let mut word_emb_i8 = Vec::new();
        let mut word_emb_scale = Vec::new();
        let mut word_emb_f32 = Vec::new();
        let mut word_proj = None;
        if let Some(wb) = cfg.surface_buckets {
            if wb > 0 {
                word_buckets = wb as usize;
                if st.get(&format!("{p}.word_emb.int8")).is_some() {
                    let (sh, v) = st.read_i8_vec(&format!("{p}.word_emb.int8"))?;
                    word_dim = sh[1];
                    word_emb_i8 = v;
                    word_emb_scale = load_vec(st, &format!("{p}.word_emb.scale"))?;
                } else {
                    let (sh, v) = st.read_f32_vec(&format!("{p}.word_emb.weight"))?;
                    word_dim = sh[1];
                    word_emb_f32 = v;
                }
                word_proj = Some(load_pw_f32(st, &format!("{p}.word_proj.weight"))?);
            }
        }

        let word_hash = cfg.word_hash.as_ref().and_then(|wh| {
            if wh.len() == 2 && wh[0].len() == MAX_SURFACE_CHARS && wh[1].len() == MAX_SURFACE_CHARS {
                let mut h = [[0i64; MAX_SURFACE_CHARS]; 2];
                h[0].copy_from_slice(&wh[0]);
                h[1].copy_from_slice(&wh[1]);
                Some(h)
            } else {
                None
            }
        });

        let mut enc_layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let lp = format!("{p}.encoder.layers.{l}");
            enc_layers.push(EncLayerW {
                norm1: load_ln(st, &format!("{lp}.norm1"))?,
                norm2: load_ln(st, &format!("{lp}.norm2"))?,
                attn: load_attn(st, &format!("{lp}.self_attn"))?,
                fc1: load_lin_q8(st, &format!("{lp}.linear1"), true)?,
                fc2: load_lin_q8(st, &format!("{lp}.linear2"), true)?,
            });
        }

        let self_cond = cfg.self_cond.unwrap_or(false) && cfg.inter_layer.unwrap_or(0) > 0;
        let inter_span_proj = if self_cond {
            Some(load_span_proj(st, &format!("{p}.inter_span_proj"), d)?)
        } else {
            None
        };
        let cond_proj = if self_cond {
            Some(load_lin(st, &format!("{p}.cond_proj"), true)?)
        } else {
            None
        };
        let inter_norm = if self_cond {
            Some(load_ln(st, &format!("{p}.inter_norm"))?)
        } else {
            None
        };
        let inter_edge_norm = if self_cond {
            Some(load_ln(st, &format!("{p}.inter_edge_norm"))?)
        } else {
            None
        };
        let inter_scores = if self_cond {
            Some(load_score_head(st, p, true)?)
        } else {
            None
        };

        let mut stack_layers = Vec::new();
        let mut stack_mem_norm = None;
        if let Some(ref hc) = cfg.head {
            if hc.kind == "edge_stack" && hc.layers > 0 {
                stack_mem_norm = Some(load_ln(st, &format!("{p}.stack.memory_norm"))?);
                for l in 0..hc.layers {
                    let sp = format!("{p}.stack.layers.{l}");
                    stack_layers.push(StackLayerW {
                        norm1: load_ln(st, &format!("{sp}.norm1"))?,
                        norm2: load_ln(st, &format!("{sp}.norm2"))?,
                        norm3: load_ln(st, &format!("{sp}.norm3"))?,
                        self_attn: load_attn(st, &format!("{sp}.self_attn"))?,
                        cross_attn: load_cross_attn(st, &format!("{sp}.cross_attn"))?,
                        fc1: load_lin_q8(st, &format!("{sp}.linear1"), true)?,
                        fc2: load_lin_q8(st, &format!("{sp}.linear2"), true)?,
                        rel_emb: load_vec(st, &format!("{sp}.rel_emb"))?,
                        marg_scale: load_vec(st, &format!("{sp}.marg_scale"))?,
                    });
                }
            }
        }

        // Load actual edge_norm for final scores head (note load_score_head set identity for unary_norm).
        let final_scores = load_score_head(st, p, false)?;
        let edge_norm = load_ln(st, &format!("{p}.edge_norm"))?;

        Ok(Self {
            cfg: cfg.clone(),
            char_vocab,
            char_emb,
            seg_emb,
            pos_emb,
            surf_len_emb,
            feat_tables,
            feat_rows,
            word_dim,
            word_buckets,
            word_emb_i8,
            word_emb_scale,
            word_emb_f32,
            word_hash,
            surf_proj: load_lin(st, &format!("{p}.surf_proj"), true)?,
            word_proj,
            span_proj: load_span_proj(st, &format!("{p}.span_proj"), d)?,
            inter_span_proj,
            cond_proj,
            enc_norm: load_ln(st, &format!("{p}.enc_norm"))?,
            edge_norm,
            inter_norm,
            inter_edge_norm,
            stack_mem_norm,
            enc_layers,
            stack_layers,
            final_scores,
            inter_scores,
        })
    }

    pub fn score_lattice(
        &self,
        vocab: &Vocab,
        left_context: &str,
        reading: &str,
        edges: &[Edge],
        pool: Option<&ThreadPool>,
        arena: &mut ScratchArena,
    ) -> PrunerOutput {
        self.score_lattice_with_ctx_limit(vocab, left_context, reading, edges, MAX_CONTEXT, pool, arena)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn score_lattice_with_ctx_limit(
        &self,
        vocab: &Vocab,
        left_context: &str,
        reading: &str,
        edges: &[Edge],
        max_ctx_chars: usize,
        pool: Option<&ThreadPool>,
        arena: &mut ScratchArena,
    ) -> PrunerOutput {
        arena.reset();
        let d = self.cfg.d_model;
        let rank = self.cfg.rank;
        let e_count = edges.len();
        let read_chars: Vec<char> = reading.chars().collect();
        let n = read_chars.len();
        if n == 0 || e_count == 0 {
            return PrunerOutput {
                phi: vec![0.0; e_count],
                left: vec![0.0; e_count * rank],
                right: vec![0.0; e_count * rank],
            };
        }

        // Tokenize [BOS] + tail(left_context) + [SEP] + reading + [EOS]
        let ctx_chars: Vec<char> = left_context.chars().collect();
        let room = max_ctx_chars
            .min(MAX_CONTEXT)
            .min(MAX_TOKENS.min(self.cfg.max_tokens).saturating_sub(n + 3));
        let ctx_slice = &ctx_chars[ctx_chars.len().saturating_sub(room)..];
        let sep = 1 + ctx_slice.len();
        let t_len = sep + n + 2;
        let mut tokens = Vec::with_capacity(t_len);
        tokens.push(BOS);
        tokens.extend(ctx_slice.iter().map(|&c| vocab.id(c)));
        tokens.push(SEP);
        tokens.extend(read_chars.iter().map(|&c| vocab.id(c)));
        tokens.push(EOS);
        let read_pos: Vec<usize> = (sep + 1..sep + 1 + n).collect();

        // Unique surfaces
        let mut surf_map: FxHashMap<[u32; MAX_SURFACE_CHARS], usize> = FxHashMap::default();
        let mut surf_unique: Vec<[u32; MAX_SURFACE_CHARS]> = Vec::new();
        let mut edge_surf_idx = Vec::with_capacity(e_count);
        for e in edges {
            let mut row = [PAD; MAX_SURFACE_CHARS];
            for (slot, c) in row.iter_mut().zip(e.surface.chars()) {
                *slot = vocab.id(c);
            }
            let idx = *surf_map.entry(row).or_insert_with(|| {
                let id = surf_unique.len();
                surf_unique.push(row);
                id
            });
            edge_surf_idx.push(idx);
        }
        let u_count = surf_unique.len();

        // 1. Token embeddings [T, D]
        let mut x = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            let cid = (tokens[t] as usize).min(self.char_vocab - 1);
            let sid = if t < sep { 0 } else { 1 };
            let pid = t.min(self.cfg.max_tokens - 1);
            let dst = &mut x[t * d..(t + 1) * d];
            let ce = &self.char_emb[cid * d..(cid + 1) * d];
            let se = &self.seg_emb[sid * d..(sid + 1) * d];
            let pe = &self.pos_emb[pid * d..(pid + 1) * d];
            for c in 0..d {
                dst[c] = ce[c] + se[c] + pe[c];
            }
        }

        // 2. Surface bag + hashed word embeddings [U, D]
        let mut surf_bag = vec![0.0f32; u_count * d];
        let mut word_sum = if self.word_buckets > 0 {
            vec![0.0f32; u_count * self.word_dim]
        } else {
            Vec::new()
        };
        for (u, srow) in surf_unique.iter().enumerate() {
            let cnt = srow.iter().take_while(|&&id| id != 0).count();
            let dst = &mut surf_bag[u * d..(u + 1) * d];
            if cnt > 0 {
                let share = 1.0f32 / cnt as f32;
                for &tid in &srow[..cnt] {
                    let cid = (tid as usize).min(self.char_vocab - 1);
                    let ce = &self.char_emb[cid * d..(cid + 1) * d];
                    for c in 0..d {
                        dst[c] += share * ce[c];
                    }
                }
            }
            let le_idx = cnt.min((self.surf_len_emb.len() / d) - 1);
            let le = &self.surf_len_emb[le_idx * d..(le_idx + 1) * d];
            for c in 0..d {
                dst[c] += le[c];
            }
            if let (Some(wh), true) = (self.word_hash.as_ref(), self.word_buckets > 0) {
                let b = self.word_buckets as i64;
                let mut h0: i64 = 0;
                let mut h1: i64 = 0;
                for j in 0..MAX_SURFACE_CHARS {
                    let id = srow[j] as i64;
                    h0 = h0.wrapping_add(id.wrapping_mul(wh[0][j]));
                    h1 = h1.wrapping_add(id.wrapping_mul(wh[1][j]));
                }
                let b0 = (h0 % b).unsigned_abs() as usize;
                let b1 = (h1 % b).unsigned_abs() as usize;
                let wd = self.word_dim;
                let wdst = &mut word_sum[u * wd..(u + 1) * wd];
                if !self.word_emb_i8.is_empty() {
                    let s0 = self.word_emb_scale[b0];
                    let s1 = self.word_emb_scale[b1];
                    let r0 = &self.word_emb_i8[b0 * wd..(b0 + 1) * wd];
                    let r1 = &self.word_emb_i8[b1 * wd..(b1 + 1) * wd];
                    for c in 0..wd {
                        wdst[c] = (r0[c] as f32) * s0 + (r1[c] as f32) * s1;
                    }
                } else {
                    let r0 = &self.word_emb_f32[b0 * wd..(b0 + 1) * wd];
                    let r1 = &self.word_emb_f32[b1 * wd..(b1 + 1) * wd];
                    for c in 0..wd {
                        wdst[c] = r0[c] + r1[c];
                    }
                }
            }
        }

        let mut surf_out = vec![0.0f32; u_count * d];
        linear_batch(&surf_bag, u_count, &self.surf_proj, &mut surf_out, pool);
        if let Some(ref wp) = self.word_proj {
            let mut wout = vec![0.0f32; u_count * d];
            linear_pw_batch(&word_sum, u_count, wp, None, &mut wout, pool);
            for (dst, src) in surf_out.iter_mut().zip(wout.iter()) {
                *dst += *src;
            }
        }

        // 3. Per-edge base feature embeddings [E, D]
        let mut edge_feat = vec![0.0f32; e_count * d];
        for (e_idx, e) in edges.iter().enumerate() {
            let dst = &mut edge_feat[e_idx * d..(e_idx + 1) * d];
            let su = edge_surf_idx[e_idx];
            dst.copy_from_slice(&surf_out[su * d..(su + 1) * d]);
            let rk = e.mozc_rank.min(e.sudachi_rank);
            let rank_b = match rk {
                r if r >= 255 => 7,
                r if r < 5 => r as usize,
                r if r < 10 => 5,
                _ => 6,
            };
            let mc_b = if e.mozc_cost < 0 { 0 } else { 1 + (e.mozc_cost / 1000).min(14) as usize };
            let sc = if e.sudachi_cost >= 0 { e.sudachi_cost / 2 } else { -1 };
            let sc_b = if sc < 0 { 0 } else { 1 + (sc / 1000).min(14) as usize };
            let len_b = ((e.end - e.start) as usize).min(16);
            let idxs = [e.kinds as usize, rank_b, mc_b, sc_b, len_b];
            for f in 0..5 {
                let id = idxs[f].min(self.feat_rows[f] - 1);
                let ft = &self.feat_tables[f][id * d..(id + 1) * d];
                for c in 0..d {
                    dst[c] += ft[c];
                }
            }
        }

        // 4. Lower encoder layers
        let self_cond = self.cfg.self_cond.unwrap_or(false) && self.cfg.inter_layer.unwrap_or(0) > 0;
        let n_lower = if self_cond {
            self.cfg.inter_layer.unwrap_or(0).min(self.cfg.layers)
        } else {
            0
        };
        for l in 0..n_lower {
            run_enc_layer(&mut x, t_len, d, self.cfg.heads, &self.enc_layers[l], pool);
        }

        let starts: Vec<u16> = edges.iter().map(|e| e.start).collect();
        let ends: Vec<u16> = edges.iter().map(|e| e.end).collect();
        let mut inter_marginals = Vec::new();

        // 5. Intermediate head + EXACT linearity self-conditioning feedback
        if self_cond {
            if let (Some(ref inorm), Some(ref isp), Some(ref ienorm), Some(ref iscore), Some(ref cp)) = (
                &self.inter_norm,
                &self.inter_span_proj,
                &self.inter_edge_norm,
                &self.inter_scores,
                &self.cond_proj,
            ) {
                let mut r_in = vec![0.0f32; n * d];
                for r in 0..n {
                    layernorm(
                        &x[read_pos[r] * d..(read_pos[r] + 1) * d],
                        &inorm.w,
                        Some(&inorm.b),
                        1e-5,
                        &mut r_in[r * d..(r + 1) * d],
                    );
                }
                let mut r_proj = vec![0.0f32; n * 3 * d];
                linear_pw_batch(&r_in, n, &isp.w, None, &mut r_proj, pool);
                let mut q_inter = vec![0.0f32; e_count * d];
                span_plus_feat(
                    &r_proj,
                    n,
                    isp.b.as_deref().unwrap_or(&[]),
                    &starts,
                    &ends,
                    &edge_feat,
                    d,
                    &mut q_inter,
                    Some(ienorm),
                );
                let mut iphi = vec![0.0f32; e_count];
                let mut il = vec![0.0f32; e_count * rank];
                let mut ir = vec![0.0f32; e_count * rank];
                run_score_head(&q_inter, e_count, d, rank, iscore, &mut iphi, &mut il, &mut ir, pool);

                let ibos = self.cfg.inter_bos.as_deref().unwrap_or(&self.cfg.bos);
                let ieos = self.cfg.inter_eos.as_deref().unwrap_or(&self.cfg.eos);
                inter_marginals = marginals_with_temp(&iphi, &il, &ir, rank, ibos, ieos, &starts, &ends, n, 1.0);
                let mut agg = vec![0.0f32; n * d];
                let mut csum = vec![0.0f32; n];
                for e in 0..e_count {
                    let m = inter_marginals[e];
                    if m <= 1e-6 {
                        continue;
                    }
                    let s = starts[e] as usize;
                    let en = (ends[e] as usize).min(n);
                    let ef = &edge_feat[e * d..(e + 1) * d];
                    for pos in s..en {
                        csum[pos] += m;
                        let adst = &mut agg[pos * d..(pos + 1) * d];
                        for c in 0..d {
                            adst[c] += m * ef[c];
                        }
                    }
                }
                let mut proj = vec![0.0f32; n * d];
                linear_pw_batch(&agg, n, &cp.w, None, &mut proj, pool);
                let cb = cp.b.as_deref().unwrap_or(&[]);
                for pos in 0..n {
                    let dst = &mut x[read_pos[pos] * d..(read_pos[pos] + 1) * d];
                    let pr = &proj[pos * d..(pos + 1) * d];
                    let cs = csum[pos];
                    for c in 0..d {
                        dst[c] += pr[c] + cs * cb.get(c).copied().unwrap_or(0.0);
                    }
                }
            }
        }

        // 6. Upper encoder layers + enc_norm + span_proj
        for l in n_lower..self.cfg.layers {
            run_enc_layer(&mut x, t_len, d, self.cfg.heads, &self.enc_layers[l], pool);
        }
        let mut mem = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            layernorm(
                &x[t * d..(t + 1) * d],
                &self.enc_norm.w,
                Some(&self.enc_norm.b),
                1e-5,
                &mut mem[t * d..(t + 1) * d],
            );
        }
        let mut r_in = vec![0.0f32; n * d];
        for r in 0..n {
            r_in[r * d..(r + 1) * d].copy_from_slice(&mem[read_pos[r] * d..(read_pos[r] + 1) * d]);
        }
        let mut r_proj = vec![0.0f32; n * 3 * d];
        linear_pw_batch(&r_in, n, &self.span_proj.w, None, &mut r_proj, pool);
        let mut q0 = vec![0.0f32; e_count * d];
        span_plus_feat(
            &r_proj,
            n,
            self.span_proj.b.as_deref().unwrap_or(&[]),
            &starts,
            &ends,
            &edge_feat,
            d,
            &mut q0,
            Some(&self.edge_norm),
        );

        // 7. EdgeStack structural attention
        if let (Some(ref hc), Some(ref mem_norm)) = (&self.cfg.head, &self.stack_mem_norm) {
            if !self.stack_layers.is_empty() && !inter_marginals.is_empty() {
                let plan = EdgeStackPlan::build(
                    &starts,
                    &ends,
                    &inter_marginals,
                    n,
                    hc.per_char,
                    hc.min_keep.unwrap_or(8),
                );
                let k = plan.indices.len();
                if k > 0 {
                    let mut cur = vec![0.0f32; k * d];
                    for (i, &ei) in plan.indices.iter().enumerate() {
                        cur[i * d..(i + 1) * d].copy_from_slice(&q0[ei * d..(ei + 1) * d]);
                    }
                    let mut mem_n = vec![0.0f32; t_len * d];
                    for t in 0..t_len {
                        layernorm(
                            &mem[t * d..(t + 1) * d],
                            &mem_norm.w,
                            Some(&mem_norm.b),
                            1e-5,
                            &mut mem_n[t * d..(t + 1) * d],
                        );
                    }
                    let heads = hc.heads;
                    let mut bias = vec![0.0f32; heads * k * k];
                    let mut norm_buf = vec![0.0f32; k * d];
                    for sl in &self.stack_layers {
                        for h in 0..heads {
                            let ms = sl.marg_scale[h];
                            let re = &sl.rel_emb[h * 6..(h + 1) * 6];
                            for i in 0..k {
                                for j in 0..k {
                                    let code = plan.rel[i * k + j];
                                    bias[(h * k + i) * k + j] = if code == REL_OVERLAP {
                                        f32::NEG_INFINITY
                                    } else {
                                        re[code as usize] + ms * plan.log_m[j]
                                    };
                                }
                            }
                        }
                        for i in 0..k {
                            layernorm(&cur[i * d..(i + 1) * d], &sl.norm1.w, Some(&sl.norm1.b), 1e-5, &mut norm_buf[i * d..(i + 1) * d]);
                        }
                        run_mha_self(&norm_buf, k, d, heads, &sl.self_attn, Some(&bias), &mut cur, pool);
                        for i in 0..k {
                            layernorm(&cur[i * d..(i + 1) * d], &sl.norm2.w, Some(&sl.norm2.b), 1e-5, &mut norm_buf[i * d..(i + 1) * d]);
                        }
                        run_mha_cross(&norm_buf, k, &mem_n, t_len, d, heads, &sl.cross_attn, &mut cur, pool);
                        for i in 0..k {
                            layernorm(&cur[i * d..(i + 1) * d], &sl.norm3.w, Some(&sl.norm3.b), 1e-5, &mut norm_buf[i * d..(i + 1) * d]);
                        }
                        run_ffn_gelu(&norm_buf, k, d, &sl.fc1, &sl.fc2, &mut cur, pool);
                    }
                    for (i, &ei) in plan.indices.iter().enumerate() {
                        q0[ei * d..(ei + 1) * d].copy_from_slice(&cur[i * d..(i + 1) * d]);
                    }
                }
            }
        }

        // 8. Final unary + factor head
        let mut phi = vec![0.0f32; e_count];
        let mut left = vec![0.0f32; e_count * rank];
        let mut right = vec![0.0f32; e_count * rank];
        run_score_head(&q0, e_count, d, rank, &self.final_scores, &mut phi, &mut left, &mut right, pool);
        PrunerOutput { phi, left, right }
    }
}

fn linear_pw_batch(
    x: &[f32],
    m: usize,
    w: &PackedWeight,
    b: Option<&[f32]>,
    out: &mut [f32],
    pool: Option<&ThreadPool>,
) {
    let k = w.cols();
    let n = w.rows();
    let xs: Vec<&[f32]> = (0..m).map(|i| &x[i * k..(i + 1) * k]).collect();
    let mut outs: Vec<&mut [f32]> = out.chunks_exact_mut(n).collect();
    gemm_batch(w, &xs, &mut outs, pool);
    if let Some(bias) = b {
        for r in 0..m {
            let row = &mut out[r * n..(r + 1) * n];
            for c in 0..n {
                row[c] += bias[c];
            }
        }
    }
}

fn linear_batch(x: &[f32], m: usize, lin: &LinW, out: &mut [f32], pool: Option<&ThreadPool>) {
    linear_pw_batch(x, m, &lin.w, lin.b.as_deref(), out, pool);
}

fn run_mha_self(
    x: &[f32],
    t_len: usize,
    d: usize,
    heads: usize,
    w: &AttnW,
    bias: Option<&[f32]>, // [heads, t_len, t_len]
    residual_out: &mut [f32],
    pool: Option<&ThreadPool>,
) {
    let hd = d / heads;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut qkv = vec![0.0f32; t_len * 3 * d];
    linear_pw_batch(x, t_len, &w.in_w, Some(&w.in_b), &mut qkv, pool);
    let mut ctx = vec![0.0f32; t_len * d];
    let mut scores = vec![0.0f32; t_len];
    for h in 0..heads {
        for i in 0..t_len {
            let q = &qkv[i * 3 * d + h * hd..i * 3 * d + (h + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..t_len {
                let b_val = bias.map_or(0.0, |bb| bb[(h * t_len + i) * t_len + j]);
                if b_val == f32::NEG_INFINITY {
                    scores[j] = f32::NEG_INFINITY;
                    continue;
                }
                let k = &qkv[j * 3 * d + d + h * hd..j * 3 * d + d + (h + 1) * hd];
                let s = dot_f32(q, k) * scale + b_val;
                scores[j] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            if !max_s.is_finite() {
                continue;
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                if s.is_finite() {
                    let e = (*s - max_s).exp();
                    *s = e;
                    sum += e;
                } else {
                    *s = 0.0;
                }
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let out_h = &mut ctx[i * d + h * hd..i * d + (h + 1) * hd];
            for j in 0..t_len {
                let wt = scores[j] * inv;
                if wt == 0.0 {
                    continue;
                }
                let v = &qkv[j * 3 * d + 2 * d + h * hd..j * 3 * d + 2 * d + (h + 1) * hd];
                for c in 0..hd {
                    out_h[c] += wt * v[c];
                }
            }
        }
    }
    let mut proj = vec![0.0f32; t_len * d];
    linear_pw_batch(&ctx, t_len, &w.out_w, Some(&w.out_b), &mut proj, pool);
    for (dst, src) in residual_out.iter_mut().zip(proj.iter()) {
        *dst += *src;
    }
}

fn run_mha_cross(
    q_in: &[f32],
    k_len: usize,
    mem: &[f32],
    t_len: usize,
    d: usize,
    heads: usize,
    w: &CrossAttnW,
    residual_out: &mut [f32],
    pool: Option<&ThreadPool>,
) {
    let hd = d / heads;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut q_all = vec![0.0f32; k_len * d];
    let mut kv_all = vec![0.0f32; t_len * 2 * d];
    linear_pw_batch(q_in, k_len, &w.q_w, Some(&w.q_b), &mut q_all, pool);
    linear_pw_batch(mem, t_len, &w.kv_w, Some(&w.kv_b), &mut kv_all, pool);
    let mut ctx = vec![0.0f32; k_len * d];
    let mut scores = vec![0.0f32; t_len];
    for h in 0..heads {
        for i in 0..k_len {
            let q = &q_all[i * d + h * hd..i * d + (h + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..t_len {
                let k = &kv_all[j * 2 * d + h * hd..j * 2 * d + (h + 1) * hd];
                let s = dot_f32(q, k) * scale;
                scores[j] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                let e = (*s - max_s).exp();
                *s = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            let out_h = &mut ctx[i * d + h * hd..i * d + (h + 1) * hd];
            for j in 0..t_len {
                let wt = scores[j] * inv;
                let v = &kv_all[j * 2 * d + d + h * hd..j * 2 * d + d + (h + 1) * hd];
                for c in 0..hd {
                    out_h[c] += wt * v[c];
                }
            }
        }
    }
    let mut proj = vec![0.0f32; k_len * d];
    linear_pw_batch(&ctx, k_len, &w.out_w, Some(&w.out_b), &mut proj, pool);
    for (dst, src) in residual_out.iter_mut().zip(proj.iter()) {
        *dst += *src;
    }
}

fn run_ffn_gelu(
    x: &[f32],
    m: usize,
    d: usize,
    fc1: &LinW,
    fc2: &LinW,
    residual_out: &mut [f32],
    pool: Option<&ThreadPool>,
) {
    let f = fc1.w.rows();
    let mut hid = vec![0.0f32; m * f];
    linear_batch(x, m, fc1, &mut hid, pool);
    for v in &mut hid {
        *v = gelu_erf(*v);
    }
    let mut out = vec![0.0f32; m * d];
    linear_batch(&hid, m, fc2, &mut out, pool);
    for (dst, src) in residual_out.iter_mut().zip(out.iter()) {
        *dst += *src;
    }
}

fn run_enc_layer(
    x: &mut [f32],
    t_len: usize,
    d: usize,
    heads: usize,
    layer: &EncLayerW,
    pool: Option<&ThreadPool>,
) {
    let mut norm = vec![0.0f32; t_len * d];
    for t in 0..t_len {
        layernorm(&x[t * d..(t + 1) * d], &layer.norm1.w, Some(&layer.norm1.b), 1e-5, &mut norm[t * d..(t + 1) * d]);
    }
    run_mha_self(&norm, t_len, d, heads, &layer.attn, None, x, pool);
    for t in 0..t_len {
        layernorm(&x[t * d..(t + 1) * d], &layer.norm2.w, Some(&layer.norm2.b), 1e-5, &mut norm[t * d..(t + 1) * d]);
    }
    run_ffn_gelu(&norm, t_len, d, &layer.fc1, &layer.fc2, x, pool);
}

#[allow(clippy::too_many_arguments)]
fn span_plus_feat(
    r_proj: &[f32],
    n: usize,
    bias: &[f32],
    starts: &[u16],
    ends: &[u16],
    edge_feat: &[f32],
    d: usize,
    out: &mut [f32],
    ln: Option<&LnW>,
) {
    // Prefix sum of middle slices r_proj[:, 2*d..3*d]
    let mut psum = vec![0.0f32; (n + 1) * d];
    for i in 0..n {
        let mid = &r_proj[i * 3 * d + 2 * d..i * 3 * d + 3 * d];
        for c in 0..d {
            psum[(i + 1) * d + c] = psum[i * d + c] + mid[c];
        }
    }
    let e_count = starts.len();
    let mut tmp = vec![0.0f32; d];
    for e in 0..e_count {
        let lo = starts[e] as usize;
        let hi = (ends[e] as usize).min(n);
        let span_len = hi.saturating_sub(lo).max(1);
        let inv_len = 1.0f32 / span_len as f32;
        let p_first = &r_proj[lo * 3 * d..lo * 3 * d + d];
        let p_last = &r_proj[(hi.saturating_sub(1)) * 3 * d + d..(hi.saturating_sub(1)) * 3 * d + 2 * d];
        let ef = &edge_feat[e * d..(e + 1) * d];
        let dst = &mut out[e * d..(e + 1) * d];
        for c in 0..d {
            let b = bias.get(c).copied().unwrap_or(0.0);
            dst[c] = p_first[c] + p_last[c] + b + ef[c] + (psum[hi * d + c] - psum[lo * d + c]) * inv_len;
        }
        if let Some(norm) = ln {
            tmp.copy_from_slice(dst);
            layernorm(&tmp, &norm.w, Some(&norm.b), 1e-5, dst);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_score_head(
    q_in: &[f32],
    e_count: usize,
    d: usize,
    rank: usize,
    sw: &ScoreHeadW,
    out_phi: &mut [f32],
    out_left: &mut [f32],
    out_right: &mut [f32],
    pool: Option<&ThreadPool>,
) {
    let mut norm_u = vec![0.0f32; e_count * d];
    for e in 0..e_count {
        layernorm(
            &q_in[e * d..(e + 1) * d],
            &sw.unary_norm.w,
            Some(&sw.unary_norm.b),
            1e-5,
            &mut norm_u[e * d..(e + 1) * d],
        );
    }
    let f = sw.unary_fc1.w.rows();
    let mut hid = vec![0.0f32; e_count * f];
    linear_batch(&norm_u, e_count, &sw.unary_fc1, &mut hid, pool);
    for v in &mut hid {
        *v = gelu_erf(*v);
    }
    let mut phi_mat = vec![0.0f32; e_count];
    linear_batch(&hid, e_count, &sw.unary_fc2, &mut phi_mat, pool);
    out_phi.copy_from_slice(&phi_mat);

    let mut norm_q = vec![0.0f32; e_count * d];
    for e in 0..e_count {
        layernorm(&q_in[e * d..(e + 1) * d], &sw.out_norm.w, Some(&sw.out_norm.b), 1e-5, &mut norm_q[e * d..(e + 1) * d]);
    }
    let mut both = vec![0.0f32; e_count * 2 * rank];
    linear_pw_batch(&norm_q, e_count, &sw.factor_w, Some(&sw.factor_b), &mut both, pool);
    for e in 0..e_count {
        out_left[e * rank..(e + 1) * rank].copy_from_slice(&both[e * 2 * rank..e * 2 * rank + rank]);
        out_right[e * rank..(e + 1) * rank].copy_from_slice(&both[e * 2 * rank + rank..(e + 1) * 2 * rank]);
    }
    let _ = gemv;
}
