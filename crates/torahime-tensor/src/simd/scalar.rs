//! Exact scalar reference implementations for parity testing and unsupported architectures.

use half::f16;

use crate::quant::{Q8Matrix, Q8_BLOCK_SIZE};

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
pub fn dot_f16_f32(w: &[u16], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&wb, &xv) in w.iter().zip(x.iter()) {
        sum += f16::from_bits(wb).to_f32() * xv;
    }
    sum
}

#[inline]
pub fn dot_q8_q8(
    w_scales: &[f32],
    w_qs: &[i8],
    x_scales: &[f32],
    x_qs: &[i8],
) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..w_scales.len() {
        let base = b * Q8_BLOCK_SIZE;
        let mut isum = 0i32;
        for i in 0..Q8_BLOCK_SIZE {
            isum += (w_qs[base + i] as i32) * (x_qs[base + i] as i32);
        }
        sum += (isum as f32) * w_scales[b] * x_scales[b];
    }
    sum
}

pub fn gemv_f32_range(
    w: &[f32],
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    for r in row_start..row_end {
        out[r - row_start] = dot_f32(&w[r * cols..(r + 1) * cols], x);
    }
}

pub fn gemv_f16_range(
    w: &[u16],
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    for r in row_start..row_end {
        out[r - row_start] = dot_f16_f32(&w[r * cols..(r + 1) * cols], x);
    }
}

pub fn gemv_q8_range(
    w: &Q8Matrix,
    x_scales: &[f32],
    x_qs: &[i8],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    let bpr = w.blocks_per_row;
    let padded = bpr * Q8_BLOCK_SIZE;
    for r in row_start..row_end {
        out[r - row_start] = dot_q8_q8(
            &w.scales[r * bpr..(r + 1) * bpr],
            &w.qs[r * padded..(r + 1) * padded],
            x_scales,
            x_qs,
        );
    }
}

#[inline]
pub fn vec_dot_q4_k_q8_k(row_bytes: &[u8], x: &[crate::quant::BlockQ8K]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(144).zip(x.iter()) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32() * xb.d;
        let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32() * xb.d;
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut is = 0usize;
        let mut q_off = 0usize;
        let mut y_off = 0usize;
        let mut sumi = 0i32;
        let mut sum_m = 0i32;
        for _ in 0..4 {
            let (sc1, m1) = crate::gguf::get_scale_min_k4(is, scales);
            let (sc2, m2) = crate::gguf::get_scale_min_k4(is + 1, scales);
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                s1 += (qs[q_off + l] & 0x0F) as i32 * xb.qs[y_off + l] as i32;
                s2 += (qs[q_off + l] >> 4) as i32 * xb.qs[y_off + 32 + l] as i32;
            }
            sumi += sc1 as i32 * s1 + sc2 as i32 * s2;
            let b1 = xb.bsums[is * 2] as i32 + xb.bsums[is * 2 + 1] as i32;
            let b2 = xb.bsums[(is + 1) * 2] as i32 + xb.bsums[(is + 1) * 2 + 1] as i32;
            sum_m += m1 as i32 * b1 + m2 as i32 * b2;
            q_off += 32;
            y_off += 64;
            is += 2;
        }
        total += d * sumi as f32 - dmin * sum_m as f32;
    }
    total
}

#[inline]
pub fn vec_dot_q5_k_q8_k(row_bytes: &[u8], x: &[crate::quant::BlockQ8K]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(176).zip(x.iter()) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32() * xb.d;
        let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32() * xb.d;
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let mut is = 0usize;
        let mut q_off = 0usize;
        let mut y_off = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        let mut sumi = 0i32;
        let mut sum_m = 0i32;
        for _ in 0..4 {
            let (sc1, m1) = crate::gguf::get_scale_min_k4(is, scales);
            let (sc2, m2) = crate::gguf::get_scale_min_k4(is + 1, scales);
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                let hi1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let hi2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                s1 += ((qs[q_off + l] & 0x0F) + hi1) as i32 * xb.qs[y_off + l] as i32;
                s2 += ((qs[q_off + l] >> 4) + hi2) as i32 * xb.qs[y_off + 32 + l] as i32;
            }
            sumi += sc1 as i32 * s1 + sc2 as i32 * s2;
            let b1 = xb.bsums[is * 2] as i32 + xb.bsums[is * 2 + 1] as i32;
            let b2 = xb.bsums[(is + 1) * 2] as i32 + xb.bsums[(is + 1) * 2 + 1] as i32;
            sum_m += m1 as i32 * b1 + m2 as i32 * b2;
            q_off += 32;
            y_off += 64;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        total += d * sumi as f32 - dmin * sum_m as f32;
    }
    total
}

#[inline]
pub fn unpack_q3k_scales(scales_raw: &[u8]) -> [i32; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let a0 = u32::from_le_bytes([scales_raw[0], scales_raw[1], scales_raw[2], scales_raw[3]]);
    let a1 = u32::from_le_bytes([scales_raw[4], scales_raw[5], scales_raw[6], scales_raw[7]]);
    let tmp = u32::from_le_bytes([scales_raw[8], scales_raw[9], scales_raw[10], scales_raw[11]]);
    let u0 = (a0 & KMASK2) | ((tmp & KMASK1) << 4);
    let u1 = (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let u2 = ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    let u3 = ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    let mut sc = [0u8; 16];
    sc[0..4].copy_from_slice(&u0.to_le_bytes());
    sc[4..8].copy_from_slice(&u1.to_le_bytes());
    sc[8..12].copy_from_slice(&u2.to_le_bytes());
    sc[12..16].copy_from_slice(&u3.to_le_bytes());
    let mut out = [0i32; 16];
    for i in 0..16 {
        out[i] = sc[i] as i32 - 32;
    }
    out
}

#[inline]
pub fn vec_dot_q3_k_q8_k(row_bytes: &[u8], x: &[crate::quant::BlockQ8K]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(110).zip(x.iter()) {
        let hm = &blk[0..32];
        let qs = &blk[32..96];
        let sc = unpack_q3k_scales(&blk[96..108]);
        let d_all = half::f16::from_le_bytes([blk[108], blk[109]]).to_f32() * xb.d;
        let mut is = 0usize;
        let mut m: u8 = 1;
        let mut y = 0usize;
        let mut sumi = 0i32;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let mut s0 = 0i32;
                for l in 0..16 {
                    let qv = ((q[l] >> shift) & 3) as i32 - if (hm[l] & m) != 0 { 0 } else { 4 };
                    s0 += qv * xb.qs[y + l] as i32;
                }
                sumi += sc[is] * s0;
                is += 1;
                y += 16;
                let mut s1 = 0i32;
                for l in 0..16 {
                    let qv = ((q[l + 16] >> shift) & 3) as i32 - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                    s1 += qv * xb.qs[y + l] as i32;
                }
                sumi += sc[is] * s1;
                is += 1;
                y += 16;
                m = m.wrapping_shl(1);
            }
        }
        total += d_all * sumi as f32;
    }
    total
}

#[inline]
pub fn vec_dot_q6_k_q8_k(row_bytes: &[u8], x: &[crate::quant::BlockQ8K]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row_bytes.chunks_exact(210).zip(x.iter()) {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = half::f16::from_le_bytes([blk[208], blk[209]]).to_f32() * xb.d;
        let mut y_off = 0usize;
        let mut ql_off = 0usize;
        let mut qh_off = 0usize;
        let mut sc_off = 0usize;
        let mut sumi = 0i32;
        for _ in 0..2 {
            let mut s0 = [0i32; 2];
            let mut s1 = [0i32; 2];
            let mut s2 = [0i32; 2];
            let mut s3 = [0i32; 2];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[ql_off + l] & 0x0F) | ((qh[qh_off + l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32 - 32;
                s0[is] += q1 * xb.qs[y_off + l] as i32;
                s1[is] += q2 * xb.qs[y_off + l + 32] as i32;
                s2[is] += q3 * xb.qs[y_off + l + 64] as i32;
                s3[is] += q4 * xb.qs[y_off + l + 96] as i32;
            }
            for is in 0..2 {
                sumi += (sc[sc_off + is] as i8) as i32 * s0[is];
                sumi += (sc[sc_off + is + 2] as i8) as i32 * s1[is];
                sumi += (sc[sc_off + is + 4] as i8) as i32 * s2[is];
                sumi += (sc[sc_off + is + 6] as i8) as i32 * s3[is];
            }
            y_off += 128;
            ql_off += 64;
            qh_off += 32;
            sc_off += 8;
        }
        total += d * sumi as f32;
    }
    total
}

pub fn gemv_ggml_q8k_range(
    ty: crate::gguf::GgmlType,
    data: &[u8],
    row_bytes: usize,
    x: &[crate::quant::BlockQ8K],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    for r in row_start..row_end {
        let row = &data[r * row_bytes..(r + 1) * row_bytes];
        out[r - row_start] = match ty {
            crate::gguf::GgmlType::Q3K => vec_dot_q3_k_q8_k(row, x),
            crate::gguf::GgmlType::Q4K => vec_dot_q4_k_q8_k(row, x),
            crate::gguf::GgmlType::Q5K => vec_dot_q5_k_q8_k(row, x),
            crate::gguf::GgmlType::Q6K => vec_dot_q6_k_q8_k(row, x),
            _ => unreachable!("unsupported K-quant type"),
        };
    }
}

pub fn gemm_ggml_q8k_batch4(
    ty: crate::gguf::GgmlType,
    data: &[u8],
    row_bytes: usize,
    xs: &[&[crate::quant::BlockQ8K]],
    outs: &mut [&mut [f32]],
    row_start: usize,
    row_end: usize,
) {
    let nt = xs.len();
    for r in row_start..row_end {
        let row = &data[r * row_bytes..(r + 1) * row_bytes];
        let o = r - row_start;
        for t in 0..nt {
            outs[t][o] = match ty {
                crate::gguf::GgmlType::Q3K => vec_dot_q3_k_q8_k(row, xs[t]),
                crate::gguf::GgmlType::Q4K => vec_dot_q4_k_q8_k(row, xs[t]),
                crate::gguf::GgmlType::Q5K => vec_dot_q5_k_q8_k(row, xs[t]),
                crate::gguf::GgmlType::Q6K => vec_dot_q6_k_q8_k(row, xs[t]),
                _ => unreachable!("unsupported K-quant type"),
            };
        }
    }
}

pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

pub fn layernorm(x: &[f32], w: &[f32], b: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let n = x.len();
    let inv_n = 1.0f32 / (n as f32);
    let mut mean = 0.0f32;
    for &v in x {
        mean += v;
    }
    mean *= inv_n;
    let mut var = 0.0f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv = 1.0f32 / (var * inv_n + eps).sqrt();
    if let Some(bias) = b {
        for i in 0..n {
            out[i] = (x[i] - mean) * inv * w[i] + bias[i];
        }
    } else {
        for i in 0..n {
            out[i] = (x[i] - mean) * inv * w[i];
        }
    }
}

pub fn groupnorm(x: &[f32], groups: usize, w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let c = x.len();
    let gsize = c / groups;
    for g in 0..groups {
        let off = g * gsize;
        layernorm(&x[off..off + gsize], &w[off..off + gsize], Some(&b[off..off + gsize]), eps, &mut out[off..off + gsize]);
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[inline]
pub fn gelu_erf(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 erf approximation (< 1.5e-7 error).
    const INV_SQRT2: f32 = 0.707_106_77;
    let z = x * INV_SQRT2;
    let sign = if z < 0.0 { -1.0f32 } else { 1.0f32 };
    let az = z.abs();
    let t = 1.0f32 / (1.0f32 + 0.3275911f32 * az);
    let y = 1.0f32
        - (((((1.061405429f32 * t - 1.453152027f32) * t) + 1.421413741f32) * t - 0.284496736f32) * t
            + 0.254829592f32)
            * t
            * (-az * az).exp();
    0.5f32 * x * (1.0f32 + sign * y)
}

#[inline]
pub fn relu_sq_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        let r = if *v > 0.0 { *v } else { 0.0 };
        *v = r * r;
    }
}

pub fn silu_mul_inplace(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        *g = silu(*g) * u;
    }
}

pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut m = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > m {
            m = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - m).exp();
        *v = e;
        sum += e;
    }
    let inv = 1.0f32 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

pub fn logsumexp(x: &[f32]) -> f32 {
    if x.is_empty() {
        return f32::NEG_INFINITY;
    }
    let mut m = f32::NEG_INFINITY;
    for &v in x {
        if v > m {
            m = v;
        }
    }
    if !m.is_finite() {
        return m;
    }
    let mut sum = 0.0f32;
    for &v in x {
        sum += (v - m).exp();
    }
    m + sum.ln()
}

/// NeoX-style rotary position embedding applied in-place on `vec` (`len == head_dim`).
pub fn rope_neox_inplace(vec: &mut [f32], pos: usize, theta_base: f32) {
    let half = vec.len() / 2;
    let dim_f = vec.len() as f32;
    let pos_f = pos as f32;
    for i in 0..half {
        let freq = pos_f / theta_base.powf((2 * i) as f32 / dim_f);
        let (sin, cos) = freq.sin_cos();
        let x0 = vec[i];
        let x1 = vec[i + half];
        vec[i] = x0 * cos - x1 * sin;
        vec[i + half] = x0 * sin + x1 * cos;
    }
}
