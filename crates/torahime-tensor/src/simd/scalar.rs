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
