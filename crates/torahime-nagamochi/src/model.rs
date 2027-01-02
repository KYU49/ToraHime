use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use torahime_tensor::{
    gemv_with_q8, groupnorm, layernorm, logsumexp, quantize_row_q8_0, relu_sq_inplace,
    GgufFile, PackedWeight, Q8Matrix, Q8_BLOCK_SIZE, SafetensorsFile, ThreadPool,
};

use crate::state::Rwkv7State;
use crate::tokenizer::NagamochiTokenizer;
use crate::wkv7::wkv7_step_all_heads;
use crate::NagamochiError;

/// `exp(-0.5)` = 0.60653066 used by RWKV-7 log-decay parameterization.
const INV_SQRT_E: f32 = 0.606_530_66;

#[derive(Debug, Clone)]
pub struct Rwkv7Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
}

struct Rwkv7BlockW {
    ln0: Option<(Vec<f32>, Vec<f32>)>,
    ln1: (Vec<f32>, Vec<f32>),
    ln2: (Vec<f32>, Vec<f32>),
    // Token shift mixes
    x_r: Vec<f32>,
    x_w: Vec<f32>,
    x_k: Vec<f32>,
    x_v: Vec<f32>,
    x_a: Vec<f32>,
    x_g: Vec<f32>,
    // Attention projections (Q8 packed on load for blazing-fast CPU GEMV!)
    receptance: PackedWeight,
    key: PackedWeight,
    value: PackedWeight,
    output: PackedWeight,
    // LoRA gates (row-major [out, in])
    w0: Vec<f32>,
    w1: PackedWeight,
    w2: PackedWeight,
    a0: Vec<f32>,
    a1: PackedWeight,
    a2: PackedWeight,
    g1: PackedWeight,
    g2: PackedWeight,
    v0: Option<Vec<f32>>,
    v1: Option<PackedWeight>,
    v2: Option<PackedWeight>,
    k_k: Vec<f32>,
    k_a: Vec<f32>,
    r_k: Vec<f32>,
    ln_x: (Vec<f32>, Vec<f32>),
    // FFN (channel mix)
    ffn_x_k: Vec<f32>,
    ffn_key: PackedWeight,
    ffn_value: PackedWeight,
}

pub struct Rwkv7Model {
    pub cfg: Rwkv7Config,
    emb: PackedWeight,
    ln_out: (Vec<f32>, Vec<f32>),
    head: PackedWeight,
    blocks: Vec<Rwkv7BlockW>,
}

fn load_gguf_vec(gguf: &GgufFile, name: &str) -> Result<Vec<f32>, NagamochiError> {
    Ok(gguf.read_f32_vec(name)?.1)
}

/// Normalizes GGML tensor dimensions for 2D matrices, stripping trailing singleton axes
/// (e.g. `[768, 6000, 1, 1]` emitted by `gguf.GGUFWriter` for `torahime-engine` models).
pub fn normalize_2d_gguf_dims(dims: &[usize]) -> Option<(usize, usize)> {
    if dims.len() < 2 {
        return None;
    }
    if dims.len() > 2 && !dims[2..].iter().all(|&d| d == 1) {
        return None;
    }
    Some((dims[0], dims[1]))
}

fn load_gguf_pw(gguf: &GgufFile, name: &str, repack_q8: bool) -> Result<PackedWeight, NagamochiError> {
    let (meta, bytes) = gguf.tensor_bytes(name)?;
    // GGML dims = [cols, rows, ...] (ne[0] contiguous inner dimension).
    let Some((cols, rows)) = normalize_2d_gguf_dims(&meta.dims) else {
        return Err(NagamochiError::Format(format!("GGUF {name}: expected 2D tensor, got {:?}", meta.dims)));
    };
    let pw = PackedWeight::from_gguf_bytes(rows, cols, meta.ggml_type, bytes)?;
    if repack_q8 {
        Ok(pw.to_q8()?)
    } else {
        Ok(pw)
    }
}

fn load_st_bf16_transposed_q8(st: &SafetensorsFile, name: &str) -> Result<PackedWeight, NagamochiError> {
    let (meta, bytes) = st.tensor_bytes(name)?;
    if meta.shape.len() != 2 {
        return Err(NagamochiError::Format(format!("{name}: expected 2D")));
    }
    let m = Q8Matrix::from_bf16_transposed(meta.shape[0], meta.shape[1], bytes);
    Ok(PackedWeight::Q8(m))
}

fn load_st_pw_q8(st: &SafetensorsFile, name: &str) -> Result<PackedWeight, NagamochiError> {
    let (meta, bytes) = st.tensor_bytes(name)?;
    if meta.shape.len() != 2 {
        return Err(NagamochiError::Format(format!("{name}: expected 2D")));
    }
    Ok(PackedWeight::from_safetensors_q8(meta.shape[0], meta.shape[1], meta.dtype, bytes)?)
}

impl Rwkv7Model {
    /// Loads `model-Q5_K_M.gguf` (or any RWKV-7 GGUF) and returns `(model, bundled_tokenizer)`.
    /// When `repack_q8` is true, dequantizes Q5_K/Q6_K once at load into cache-aligned INT8 `Q8Matrix`
    /// for dramatically faster NEON DotProd / AVX2 INT8 GEMV on CPU.
    pub fn load_gguf(path: &Path, repack_q8: bool) -> Result<(Self, NagamochiTokenizer), NagamochiError> {
        let gguf = GgufFile::open(path)?;
        let tokenizer = NagamochiTokenizer::from_gguf(&gguf)?;
        let hidden = gguf
            .metadata
            .get("rwkv7.embedding_length")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| NagamochiError::Format("missing rwkv7.embedding_length".into()))? as usize;
        let num_layers = gguf
            .metadata
            .get("rwkv7.block_count")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| NagamochiError::Format("missing rwkv7.block_count".into()))? as usize;
        let head_dim = gguf
            .metadata
            .get("rwkv7.wkv.head_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(64) as usize;
        let ffn_dim = gguf
            .metadata
            .get("rwkv7.feed_forward_length")
            .and_then(|v| v.as_u64())
            .unwrap_or((hidden * 4) as u64) as usize;
        let norm_eps = gguf
            .metadata
            .get("rwkv7.attention.layer_norm_epsilon")
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-5);
        let cfg = Rwkv7Config {
            vocab_size: tokenizer.vocab_size(),
            hidden_size: hidden,
            intermediate_size: ffn_dim,
            num_layers,
            num_heads: hidden / head_dim,
            head_dim,
            norm_eps,
        };

        let emb = load_gguf_pw(&gguf, "token_embd.weight", false)?;
        let head = load_gguf_pw(&gguf, "output.weight", repack_q8)?;
        let ln_out = (
            load_gguf_vec(&gguf, "output_norm.weight")?,
            load_gguf_vec(&gguf, "output_norm.bias")?,
        );
        let emb_ln0 = (
            load_gguf_vec(&gguf, "token_embd_norm.weight")?,
            load_gguf_vec(&gguf, "token_embd_norm.bias")?,
        );

        let mut blocks = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let p = format!("blk.{l}");
            let lerp = load_gguf_vec(&gguf, &format!("{p}.time_mix_lerp_fused.weight"))?;
            let x_r = lerp[0..hidden].to_vec();
            let x_w = lerp[hidden..2 * hidden].to_vec();
            let x_k = lerp[2 * hidden..3 * hidden].to_vec();
            let x_v = lerp[3 * hidden..4 * hidden].to_vec();
            let x_a = lerp[4 * hidden..5 * hidden].to_vec();
            let x_g = lerp[5 * hidden..6 * hidden].to_vec();

            let (v0, v1, v2) = if l == 0 {
                (None, None, None)
            } else {
                (
                    Some(load_gguf_vec(&gguf, &format!("{p}.time_mix_v0.weight"))?),
                    Some(load_gguf_pw(&gguf, &format!("{p}.time_mix_v1.weight"), true)?),
                    Some(load_gguf_pw(&gguf, &format!("{p}.time_mix_v2.weight"), true)?),
                )
            };

            blocks.push(Rwkv7BlockW {
                ln0: if l == 0 { Some(emb_ln0.clone()) } else { None },
                ln1: (
                    load_gguf_vec(&gguf, &format!("{p}.attn_norm.weight"))?,
                    load_gguf_vec(&gguf, &format!("{p}.attn_norm.bias"))?,
                ),
                ln2: (
                    load_gguf_vec(&gguf, &format!("{p}.attn_norm_2.weight"))?,
                    load_gguf_vec(&gguf, &format!("{p}.attn_norm_2.bias"))?,
                ),
                x_r,
                x_w,
                x_k,
                x_v,
                x_a,
                x_g,
                receptance: load_gguf_pw(&gguf, &format!("{p}.time_mix_receptance.weight"), repack_q8)?,
                key: load_gguf_pw(&gguf, &format!("{p}.time_mix_key.weight"), repack_q8)?,
                value: load_gguf_pw(&gguf, &format!("{p}.time_mix_value.weight"), repack_q8)?,
                output: load_gguf_pw(&gguf, &format!("{p}.time_mix_output.weight"), repack_q8)?,
                w0: load_gguf_vec(&gguf, &format!("{p}.time_mix_w0.weight"))?,
                w1: load_gguf_pw(&gguf, &format!("{p}.time_mix_w1.weight"), true)?,
                w2: load_gguf_pw(&gguf, &format!("{p}.time_mix_w2.weight"), true)?,
                a0: load_gguf_vec(&gguf, &format!("{p}.time_mix_a0.weight"))?,
                a1: load_gguf_pw(&gguf, &format!("{p}.time_mix_a1.weight"), true)?,
                a2: load_gguf_pw(&gguf, &format!("{p}.time_mix_a2.weight"), true)?,
                g1: load_gguf_pw(&gguf, &format!("{p}.time_mix_g1.weight"), true)?,
                g2: load_gguf_pw(&gguf, &format!("{p}.time_mix_g2.weight"), true)?,
                v0,
                v1,
                v2,
                k_k: load_gguf_vec(&gguf, &format!("{p}.time_mix_k_k.weight"))?,
                k_a: load_gguf_vec(&gguf, &format!("{p}.time_mix_k_a.weight"))?,
                r_k: load_gguf_vec(&gguf, &format!("{p}.time_mix_r_k.weight"))?,
                ln_x: (
                    load_gguf_vec(&gguf, &format!("{p}.time_mix_ln.weight"))?,
                    load_gguf_vec(&gguf, &format!("{p}.time_mix_ln.bias"))?,
                ),
                ffn_x_k: load_gguf_vec(&gguf, &format!("{p}.channel_mix_lerp_k.weight"))?,
                ffn_key: load_gguf_pw(&gguf, &format!("{p}.channel_mix_key.weight"), repack_q8)?,
                ffn_value: load_gguf_pw(&gguf, &format!("{p}.channel_mix_value.weight"), repack_q8)?,
            });
        }

        Ok((
            Self {
                cfg,
                emb,
                ln_out,
                head,
                blocks,
            },
            tokenizer,
        ))
    }

    /// Loads `model.safetensors` + `config.json` + `tokenizer.json` from a Hugging Face directory.
    pub fn load_safetensors_dir(dir: &Path) -> Result<(Self, NagamochiTokenizer), NagamochiError> {
        let cfg_txt = std::fs::read_to_string(dir.join("config.json")).map_err(|e| NagamochiError::Io {
            path: dir.join("config.json").display().to_string(),
            source: e,
        })?;
        let cv: serde_json::Value = serde_json::from_str(&cfg_txt)
            .map_err(|e| NagamochiError::Format(format!("config.json: {e}")))?;
        let hidden = cv["hidden_size"].as_u64().unwrap_or(768) as usize;
        let num_layers = cv["num_hidden_layers"].as_u64().unwrap_or(12) as usize;
        let head_dim = cv["head_dim"].as_u64().unwrap_or(64) as usize;
        let num_heads = cv["num_heads"].as_u64().unwrap_or((hidden / head_dim) as u64) as usize;
        let ffn_dim = cv["intermediate_size"].as_u64().unwrap_or((hidden * 4) as u64) as usize;
        let norm_eps = cv["norm_eps"].as_f64().unwrap_or(1e-5) as f32;
        let tokenizer = NagamochiTokenizer::from_tokenizer_json(&dir.join("tokenizer.json"))?;
        let cfg = Rwkv7Config {
            vocab_size: tokenizer.vocab_size(),
            hidden_size: hidden,
            intermediate_size: ffn_dim,
            num_layers,
            num_heads,
            head_dim,
            norm_eps,
        };

        let st = SafetensorsFile::open(&dir.join("model.safetensors"))?;
        let emb = load_st_pw_q8(&st, "rwkv7.emb.weight")?;
        let head = load_st_pw_q8(&st, "head.weight")?;
        let ln_out = (
            st.read_f32_vec("rwkv7.ln_out.weight")?.1,
            st.read_f32_vec("rwkv7.ln_out.bias")?.1,
        );

        let mut blocks = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let bp = format!("rwkv7.blocks.{l}");
            let ap = format!("{bp}.att");
            let fp = format!("{bp}.ffn");
            let ln0 = if l == 0 {
                Some((
                    st.read_f32_vec(&format!("{bp}.ln0.weight"))?.1,
                    st.read_f32_vec(&format!("{bp}.ln0.bias"))?.1,
                ))
            } else {
                None
            };
            let (v0, v1, v2) = if l == 0 {
                (None, None, None)
            } else {
                (
                    Some(st.read_f32_vec(&format!("{ap}.v0"))?.1),
                    Some(load_st_bf16_transposed_q8(&st, &format!("{ap}.v1"))?),
                    Some(load_st_bf16_transposed_q8(&st, &format!("{ap}.v2"))?),
                )
            };
            blocks.push(Rwkv7BlockW {
                ln0,
                ln1: (
                    st.read_f32_vec(&format!("{bp}.ln1.weight"))?.1,
                    st.read_f32_vec(&format!("{bp}.ln1.bias"))?.1,
                ),
                ln2: (
                    st.read_f32_vec(&format!("{bp}.ln2.weight"))?.1,
                    st.read_f32_vec(&format!("{bp}.ln2.bias"))?.1,
                ),
                x_r: st.read_f32_vec(&format!("{ap}.x_r"))?.1,
                x_w: st.read_f32_vec(&format!("{ap}.x_w"))?.1,
                x_k: st.read_f32_vec(&format!("{ap}.x_k"))?.1,
                x_v: st.read_f32_vec(&format!("{ap}.x_v"))?.1,
                x_a: st.read_f32_vec(&format!("{ap}.x_a"))?.1,
                x_g: st.read_f32_vec(&format!("{ap}.x_g"))?.1,
                receptance: load_st_pw_q8(&st, &format!("{ap}.receptance.weight"))?,
                key: load_st_pw_q8(&st, &format!("{ap}.key.weight"))?,
                value: load_st_pw_q8(&st, &format!("{ap}.value.weight"))?,
                output: load_st_pw_q8(&st, &format!("{ap}.output.weight"))?,
                w0: st.read_f32_vec(&format!("{ap}.w0"))?.1,
                w1: load_st_bf16_transposed_q8(&st, &format!("{ap}.w1"))?,
                w2: load_st_bf16_transposed_q8(&st, &format!("{ap}.w2"))?,
                a0: st.read_f32_vec(&format!("{ap}.a0"))?.1,
                a1: load_st_bf16_transposed_q8(&st, &format!("{ap}.a1"))?,
                a2: load_st_bf16_transposed_q8(&st, &format!("{ap}.a2"))?,
                g1: load_st_bf16_transposed_q8(&st, &format!("{ap}.g1"))?,
                g2: load_st_bf16_transposed_q8(&st, &format!("{ap}.g2"))?,
                v0,
                v1,
                v2,
                k_k: st.read_f32_vec(&format!("{ap}.k_k"))?.1,
                k_a: st.read_f32_vec(&format!("{ap}.k_a"))?.1,
                r_k: st.read_f32_vec(&format!("{ap}.r_k"))?.1,
                ln_x: (
                    st.read_f32_vec(&format!("{ap}.ln_x.weight"))?.1,
                    st.read_f32_vec(&format!("{ap}.ln_x.bias"))?.1,
                ),
                ffn_x_k: st.read_f32_vec(&format!("{fp}.x_k"))?.1,
                ffn_key: load_st_pw_q8(&st, &format!("{fp}.key.weight"))?,
                ffn_value: load_st_pw_q8(&st, &format!("{fp}.value.weight"))?,
            });
        }
        Ok((
            Self {
                cfg,
                emb,
                ln_out,
                head,
                blocks,
            },
            tokenizer,
        ))
    }

    pub fn new_state(&self) -> Rwkv7State {
        Rwkv7State::new(
            self.cfg.num_layers,
            self.cfg.hidden_size,
            self.cfg.num_heads,
            self.cfg.head_dim,
        )
    }
}

/// Reusable per-engine scratch buffers eliminating 100% of heap allocations inside RWKV-7 token steps.
pub struct Rwkv7Scratch {
    x: Vec<f32>,
    h_norm: Vec<f32>,
    delta: Vec<f32>,
    xr: Vec<f32>,
    xw: Vec<f32>,
    xk: Vec<f32>,
    xv: Vec<f32>,
    xa: Vec<f32>,
    xg: Vec<f32>,
    r: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    v_first: Vec<f32>,
    kk: Vec<f32>,
    w_log: Vec<f32>,
    a: Vec<f32>,
    g: Vec<f32>,
    v_gate: Vec<f32>,
    y: Vec<f32>,
    y_gn: Vec<f32>,
    att_out: Vec<f32>,
    ffn_mid: Vec<f32>,
    ffn_out: Vec<f32>,
    lora_mid: Vec<f32>,
    act_s: Vec<f32>,
    act_q: Vec<i8>,
    act_s_ffn: Vec<f32>,
    act_q_ffn: Vec<i8>,
    act_s_lora: Vec<f32>,
    act_q_lora: Vec<i8>,
    pub logits: Vec<f32>,
}

impl Rwkv7Scratch {
    pub fn new(cfg: &Rwkv7Config) -> Self {
        let c = cfg.hidden_size;
        let ffn_dim = cfg.intermediate_size;
        let bpr_c = (c + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE;
        let bpr_ffn = (ffn_dim + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE;
        let max_lora = 256usize;
        let bpr_lora = (max_lora + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE;
        Self {
            x: vec![0.0; c],
            h_norm: vec![0.0; c],
            delta: vec![0.0; c],
            xr: vec![0.0; c],
            xw: vec![0.0; c],
            xk: vec![0.0; c],
            xv: vec![0.0; c],
            xa: vec![0.0; c],
            xg: vec![0.0; c],
            r: vec![0.0; c],
            k: vec![0.0; c],
            v: vec![0.0; c],
            v_first: vec![0.0; c],
            kk: vec![0.0; c],
            w_log: vec![0.0; c],
            a: vec![0.0; c],
            g: vec![0.0; c],
            v_gate: vec![0.0; c],
            y: vec![0.0; c],
            y_gn: vec![0.0; c],
            att_out: vec![0.0; c],
            ffn_mid: vec![0.0; ffn_dim],
            ffn_out: vec![0.0; c],
            lora_mid: vec![0.0; max_lora],
            act_s: vec![0.0; bpr_c],
            act_q: vec![0i8; bpr_c * Q8_BLOCK_SIZE],
            act_s_ffn: vec![0.0; bpr_ffn],
            act_q_ffn: vec![0i8; bpr_ffn * Q8_BLOCK_SIZE],
            act_s_lora: vec![0.0; bpr_lora],
            act_q_lora: vec![0i8; bpr_lora * Q8_BLOCK_SIZE],
            logits: vec![0.0; cfg.vocab_size],
        }
    }
}

impl Rwkv7Model {
    pub fn new_scratch(&self) -> Rwkv7Scratch {
        Rwkv7Scratch::new(&self.cfg)
    }

    /// Zero-allocation single token forward pass updating `state` in place.
    /// When `want_logits` is true, computes `output_norm + head` into `scratch.logits`.
    pub fn forward_token_with_scratch(
        &self,
        tok_id: u32,
        state: &mut Rwkv7State,
        sc: &mut Rwkv7Scratch,
        want_logits: bool,
        pool: Option<&ThreadPool>,
    ) {
        let c = self.cfg.hidden_size;
        let h_cnt = self.cfg.num_heads;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.norm_eps;
        let tid = (tok_id as usize).min(self.emb.rows() - 1);

        self.emb.read_row(tid, &mut sc.x);

        for (l, blk) in self.blocks.iter().enumerate() {
            if let Some((ref lw, ref lb)) = blk.ln0 {
                layernorm(&sc.x, lw, Some(lb), eps, &mut sc.h_norm);
                sc.x.copy_from_slice(&sc.h_norm);
            }

            // Attention pre-norm + token shift
            layernorm(&sc.x, &blk.ln1.0, Some(&blk.ln1.1), eps, &mut sc.h_norm);
            let att_shift = &mut state.att_shift[l];
            for i in 0..c {
                let hn = sc.h_norm[i];
                let d = att_shift[i] - hn;
                sc.delta[i] = d;
                sc.xr[i] = hn + blk.x_r[i] * d;
                sc.xw[i] = hn + blk.x_w[i] * d;
                sc.xk[i] = hn + blk.x_k[i] * d;
                sc.xv[i] = hn + blk.x_v[i] * d;
                sc.xa[i] = hn + blk.x_a[i] * d;
                sc.xg[i] = hn + blk.x_g[i] * d;
            }
            att_shift.copy_from_slice(&sc.h_norm);

            // Linear projections (pre-quantize once for Q8, zero heap alloc)
            quantize_row_q8_0(&sc.xr, &mut sc.act_s, &mut sc.act_q);
            gemv_with_q8(&blk.receptance, &sc.xr, Some((&sc.act_s, &sc.act_q)), &mut sc.r, pool);
            quantize_row_q8_0(&sc.xk, &mut sc.act_s, &mut sc.act_q);
            gemv_with_q8(&blk.key, &sc.xk, Some((&sc.act_s, &sc.act_q)), &mut sc.k, pool);
            quantize_row_q8_0(&sc.xv, &mut sc.act_s, &mut sc.act_q);
            gemv_with_q8(&blk.value, &sc.xv, Some((&sc.act_s, &sc.act_q)), &mut sc.v, pool);

            // Fused LoRA gates run inline (small matrices; skip thread pool sync overhead!)
            run_lora_chain_scratch(
                &blk.w1, &blk.w2, Some(&blk.w0), &sc.xw, LoraAct::TanhThenNegDecay, &mut sc.w_log,
                &mut sc.lora_mid, &mut sc.act_s, &mut sc.act_q, &mut sc.act_s_lora, &mut sc.act_q_lora,
            );
            run_lora_chain_scratch(
                &blk.a1, &blk.a2, Some(&blk.a0), &sc.xa, LoraAct::LinearThenSigmoid, &mut sc.a,
                &mut sc.lora_mid, &mut sc.act_s, &mut sc.act_q, &mut sc.act_s_lora, &mut sc.act_q_lora,
            );
            run_lora_chain_scratch(
                &blk.g1, &blk.g2, None, &sc.xg, LoraAct::SigmoidBetween, &mut sc.g,
                &mut sc.lora_mid, &mut sc.act_s, &mut sc.act_q, &mut sc.act_s_lora, &mut sc.act_q_lora,
            );

            if l == 0 {
                sc.v_first.copy_from_slice(&sc.v);
            } else if let (Some(ref v1), Some(ref v2), Some(ref v0)) = (&blk.v1, &blk.v2, &blk.v0) {
                run_lora_chain_scratch(
                    v1, v2, Some(v0), &sc.xv, LoraAct::LinearThenSigmoid, &mut sc.v_gate,
                    &mut sc.lora_mid, &mut sc.act_s, &mut sc.act_q, &mut sc.act_s_lora, &mut sc.act_q_lora,
                );
                for i in 0..c {
                    sc.v[i] += (sc.v_first[i] - sc.v[i]) * sc.v_gate[i];
                }
            }

            // kk = normalize(k * k_k) per head; k = k * (1 + (a - 1) * k_a)
            for h in 0..h_cnt {
                let off = h * hd;
                let mut ss = 0.0f32;
                for i in 0..hd {
                    let val = sc.k[off + i] * blk.k_k[off + i];
                    sc.kk[off + i] = val;
                    ss += val * val;
                }
                let inv = 1.0f32 / ss.sqrt().max(1e-12);
                for i in 0..hd {
                    sc.kk[off + i] *= inv;
                }
            }
            for i in 0..c {
                sc.k[i] *= 1.0f32 + (sc.a[i] - 1.0f32) * blk.k_a[i];
            }

            // Hand-optimized L1-cache-resident WKV-7 recurrence
            wkv7_step_all_heads(
                &mut state.wkv[l],
                h_cnt,
                hd,
                &sc.r,
                &sc.w_log,
                &sc.k,
                &sc.v,
                &sc.kk,
                &sc.a,
                &mut sc.y,
            );

            // GroupNorm eps = norm_eps * head_dim (exact RWKV-7 specification!)
            groupnorm(&sc.y, h_cnt, &blk.ln_x.0, &blk.ln_x.1, eps * hd as f32, &mut sc.y_gn);

            // Bonus = sum_hd(r * k * r_k) * v, then output = W_o @ ((y_gn + bonus) * g)
            for h in 0..h_cnt {
                let off = h * hd;
                let mut s = 0.0f32;
                for i in 0..hd {
                    s += sc.r[off + i] * sc.k[off + i] * blk.r_k[off + i];
                }
                for i in 0..hd {
                    sc.y_gn[off + i] = (sc.y_gn[off + i] + s * sc.v[off + i]) * sc.g[off + i];
                }
            }
            quantize_row_q8_0(&sc.y_gn, &mut sc.act_s, &mut sc.act_q);
            gemv_with_q8(&blk.output, &sc.y_gn, Some((&sc.act_s, &sc.act_q)), &mut sc.att_out, pool);
            for i in 0..c {
                sc.x[i] += sc.att_out[i];
            }

            // Channel-mixing FFN: ReLU(W_k @ x_k)^2 -> W_v
            layernorm(&sc.x, &blk.ln2.0, Some(&blk.ln2.1), eps, &mut sc.h_norm);
            let ffn_shift = &mut state.ffn_shift[l];
            for i in 0..c {
                let hn = sc.h_norm[i];
                sc.xk[i] = hn + blk.ffn_x_k[i] * (ffn_shift[i] - hn);
            }
            ffn_shift.copy_from_slice(&sc.h_norm);
            quantize_row_q8_0(&sc.xk, &mut sc.act_s, &mut sc.act_q);
            gemv_with_q8(&blk.ffn_key, &sc.xk, Some((&sc.act_s, &sc.act_q)), &mut sc.ffn_mid, pool);
            relu_sq_inplace(&mut sc.ffn_mid);
            quantize_row_q8_0(&sc.ffn_mid, &mut sc.act_s_ffn, &mut sc.act_q_ffn);
            gemv_with_q8(
                &blk.ffn_value,
                &sc.ffn_mid,
                Some((&sc.act_s_ffn, &sc.act_q_ffn)),
                &mut sc.ffn_out,
                pool,
            );
            for i in 0..c {
                sc.x[i] += sc.ffn_out[i];
            }
        }

        if want_logits {
            layernorm(&sc.x, &self.ln_out.0, Some(&self.ln_out.1), eps, &mut sc.h_norm);
            quantize_row_q8_0(&sc.h_norm, &mut sc.act_s, &mut sc.act_q);
            gemv_with_q8(&self.head, &sc.h_norm, Some((&sc.act_s, &sc.act_q)), &mut sc.logits, pool);
        }
    }

    /// Runs a single token forward through all 12 RWKV-7 layers, updating `state` in place.
    /// When `logits_out` is `Some`, also computes `output_norm + head` logits.
    pub fn forward_token(
        &self,
        tok_id: u32,
        state: &mut Rwkv7State,
        logits_out: Option<&mut [f32]>,
        pool: Option<&ThreadPool>,
    ) {
        let mut sc = self.new_scratch();
        let want = logits_out.is_some();
        self.forward_token_with_scratch(tok_id, state, &mut sc, want, pool);
        if let Some(out) = logits_out {
            out.copy_from_slice(&sc.logits);
        }
    }

    pub fn prefill_tokens_cancellable(
        &self,
        tokens: &[u32],
        state: &mut Rwkv7State,
        sc: &mut Rwkv7Scratch,
        want_last_logits: bool,
        pool: Option<&ThreadPool>,
        cancel: Option<&AtomicBool>,
    ) -> bool {
        let len = tokens.len();
        for (i, &t) in tokens.iter().enumerate() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return false;
            }
            self.forward_token_with_scratch(t, state, sc, want_last_logits && i + 1 == len, pool);
        }
        true
    }

    pub fn prefill_tokens_with_scratch(
        &self,
        tokens: &[u32],
        state: &mut Rwkv7State,
        sc: &mut Rwkv7Scratch,
        want_last_logits: bool,
        pool: Option<&ThreadPool>,
    ) {
        let _ = self.prefill_tokens_cancellable(tokens, state, sc, want_last_logits, pool, None);
    }

    pub fn prefill_tokens(
        &self,
        tokens: &[u32],
        state: &mut Rwkv7State,
        mut last_logits: Option<&mut [f32]>,
        pool: Option<&ThreadPool>,
    ) {
        let mut sc = self.new_scratch();
        self.prefill_tokens_with_scratch(tokens, state, &mut sc, last_logits.is_some(), pool);
        if let Some(out) = last_logits.as_deref_mut() {
            out.copy_from_slice(&sc.logits);
        }
    }

    /// Scores `candidate_tokens` starting from a cloned `base_state` and `base_logits` (zero mutation to `base_state`).
    pub fn score_tokens_from_state(
        &self,
        base_state: &Rwkv7State,
        first_logits: &[f32],
        candidate_tokens: &[u32],
        work_state: &mut Rwkv7State,
        pool: Option<&ThreadPool>,
    ) -> f32 {
        let mut sc = self.new_scratch();
        let v_len = first_logits.len();
        let mut total = 0.0f32;
        if candidate_tokens.is_empty() {
            return total;
        }
        let lse0 = logsumexp(first_logits);
        let t0 = (candidate_tokens[0] as usize).min(v_len - 1);
        total += first_logits[t0] - lse0;
        if candidate_tokens.len() == 1 {
            return total;
        }
        work_state.copy_from(base_state);
        for i in 0..(candidate_tokens.len() - 1) {
            self.forward_token_with_scratch(candidate_tokens[i], work_state, &mut sc, true, pool);
            let lse = logsumexp(&sc.logits);
            let next_t = (candidate_tokens[i + 1] as usize).min(v_len - 1);
            total += sc.logits[next_t] - lse;
        }
        total
    }
}

#[derive(Clone, Copy)]
enum LoraAct {
    TanhThenNegDecay,
    LinearThenSigmoid,
    SigmoidBetween,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn run_lora_chain_scratch(
    w1: &PackedWeight,
    w2: &PackedWeight,
    bias: Option<&[f32]>,
    x: &[f32],
    act: LoraAct,
    out: &mut [f32],
    lora_mid: &mut Vec<f32>,
    act_s: &mut [f32],
    act_q: &mut [i8],
    act_s_lora: &mut Vec<f32>,
    act_q_lora: &mut Vec<i8>,
) {
    let mid_len = w1.rows();
    if mid_len > lora_mid.len() {
        lora_mid.resize(mid_len, 0.0);
        let bpr = (mid_len + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE;
        act_s_lora.resize(bpr, 0.0);
        act_q_lora.resize(bpr * Q8_BLOCK_SIZE, 0);
    }
    let mid = &mut lora_mid[..mid_len];
    let bpr = (mid_len + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE;
    quantize_row_q8_0(x, act_s, act_q);
    gemv_with_q8(w1, x, Some((act_s, act_q)), mid, None);
    match act {
        LoraAct::TanhThenNegDecay => {
            for v in mid.iter_mut() {
                *v = v.tanh();
            }
            quantize_row_q8_0(mid, &mut act_s_lora[..bpr], &mut act_q_lora[..bpr * Q8_BLOCK_SIZE]);
            gemv_with_q8(
                w2,
                mid,
                Some((&act_s_lora[..bpr], &act_q_lora[..bpr * Q8_BLOCK_SIZE])),
                out,
                None,
            );
            if let Some(b) = bias {
                for (o, &bv) in out.iter_mut().zip(b.iter()) {
                    *o = -INV_SQRT_E * sigmoid(*o + bv);
                }
            }
        }
        LoraAct::LinearThenSigmoid => {
            quantize_row_q8_0(mid, &mut act_s_lora[..bpr], &mut act_q_lora[..bpr * Q8_BLOCK_SIZE]);
            gemv_with_q8(
                w2,
                mid,
                Some((&act_s_lora[..bpr], &act_q_lora[..bpr * Q8_BLOCK_SIZE])),
                out,
                None,
            );
            if let Some(b) = bias {
                for (o, &bv) in out.iter_mut().zip(b.iter()) {
                    *o = sigmoid(*o + bv);
                }
            }
        }
        LoraAct::SigmoidBetween => {
            for v in mid.iter_mut() {
                *v = sigmoid(*v);
            }
            quantize_row_q8_0(mid, &mut act_s_lora[..bpr], &mut act_q_lora[..bpr * Q8_BLOCK_SIZE]);
            gemv_with_q8(
                w2,
                mid,
                Some((&act_s_lora[..bpr], &act_q_lora[..bpr * Q8_BLOCK_SIZE])),
                out,
                None,
            );
        }
    }
}
