//! AArch64 NEON & DotProd (`vdotq_s32`) SIMD kernels for Android ARM64 & Apple Silicon.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

use crate::quant::{Q8Matrix, Q8_BLOCK_SIZE};

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn hsum_f32x4(v: float32x4_t) -> f32 {
    vaddvq_f32(v)
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    while i + 8 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a.as_ptr().add(i + 4)), vld1q_f32(b.as_ptr().add(i + 4)));
        i += 8;
    }
    let mut sum = hsum_f32x4(vaddq_f32(acc0, acc1));
    while i < n {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

/// 4-row unrolled F32 NEON GEMV reusing `x` loads across 4 weight rows.
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_f32_neon_range(
    w: &[f32],
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    let mut r = row_start;
    let xp = x.as_ptr();
    while r + 4 <= row_end {
        let w0 = w.as_ptr().add(r * cols);
        let w1 = w.as_ptr().add((r + 1) * cols);
        let w2 = w.as_ptr().add((r + 2) * cols);
        let w3 = w.as_ptr().add((r + 3) * cols);
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let mut b0 = vdupq_n_f32(0.0);
        let mut b1 = vdupq_n_f32(0.0);
        let mut b2 = vdupq_n_f32(0.0);
        let mut b3 = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c + 8 <= cols {
            let x0 = vld1q_f32(xp.add(c));
            let x1 = vld1q_f32(xp.add(c + 4));
            a0 = vfmaq_f32(a0, vld1q_f32(w0.add(c)), x0);
            b0 = vfmaq_f32(b0, vld1q_f32(w0.add(c + 4)), x1);
            a1 = vfmaq_f32(a1, vld1q_f32(w1.add(c)), x0);
            b1 = vfmaq_f32(b1, vld1q_f32(w1.add(c + 4)), x1);
            a2 = vfmaq_f32(a2, vld1q_f32(w2.add(c)), x0);
            b2 = vfmaq_f32(b2, vld1q_f32(w2.add(c + 4)), x1);
            a3 = vfmaq_f32(a3, vld1q_f32(w3.add(c)), x0);
            b3 = vfmaq_f32(b3, vld1q_f32(w3.add(c + 4)), x1);
            c += 8;
        }
        while c + 4 <= cols {
            let x0 = vld1q_f32(xp.add(c));
            a0 = vfmaq_f32(a0, vld1q_f32(w0.add(c)), x0);
            a1 = vfmaq_f32(a1, vld1q_f32(w1.add(c)), x0);
            a2 = vfmaq_f32(a2, vld1q_f32(w2.add(c)), x0);
            a3 = vfmaq_f32(a3, vld1q_f32(w3.add(c)), x0);
            c += 4;
        }
        let mut s0 = hsum_f32x4(vaddq_f32(a0, b0));
        let mut s1 = hsum_f32x4(vaddq_f32(a1, b1));
        let mut s2 = hsum_f32x4(vaddq_f32(a2, b2));
        let mut s3 = hsum_f32x4(vaddq_f32(a3, b3));
        while c < cols {
            let xv = *xp.add(c);
            s0 += *w0.add(c) * xv;
            s1 += *w1.add(c) * xv;
            s2 += *w2.add(c) * xv;
            s3 += *w3.add(c) * xv;
            c += 1;
        }
        let o = r - row_start;
        out[o] = s0;
        out[o + 1] = s1;
        out[o + 2] = s2;
        out[o + 3] = s3;
        r += 4;
    }
    while r < row_end {
        out[r - row_start] = dot_f32_neon(&w[r * cols..(r + 1) * cols], x);
        r += 1;
    }
}

/// 4-row unrolled Q8×Q8 DotProd (`sdot` / `vdotq_s32`) GEMV for ARMv8.2+ Android SoCs.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemv_q8_dotprod_range(
    w: &Q8Matrix,
    x_scales: &[f32],
    x_qs: &[i8],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    let bpr = w.blocks_per_row;
    let padded = bpr * Q8_BLOCK_SIZE;
    let mut r = row_start;
    while r + 4 <= row_end {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for b in 0..bpr {
            let off = b * Q8_BLOCK_SIZE;
            let xs = *x_scales.get_unchecked(b);
            let x0 = vld1q_s8(x_qs.as_ptr().add(off));
            let x1 = vld1q_s8(x_qs.as_ptr().add(off + 16));
            macro_rules! blk_dot {
                ($ri:expr) => {{
                    let wq = w.qs.as_ptr().add(($ri) * padded + off);
                    let z = vdupq_n_s32(0);
                    let d0 = vdotq_s32(z, vld1q_s8(wq), x0);
                    let d1 = vdotq_s32(d0, vld1q_s8(wq.add(16)), x1);
                    (vaddvq_s32(d1) as f32) * *w.scales.get_unchecked(($ri) * bpr + b) * xs
                }};
            }
            s0 += blk_dot!(r);
            s1 += blk_dot!(r + 1);
            s2 += blk_dot!(r + 2);
            s3 += blk_dot!(r + 3);
        }
        let o = r - row_start;
        out[o] = s0;
        out[o + 1] = s1;
        out[o + 2] = s2;
        out[o + 3] = s3;
        r += 4;
    }
    while r < row_end {
        let mut s = 0.0f32;
        for b in 0..bpr {
            let off = b * Q8_BLOCK_SIZE;
            let wq = w.qs.as_ptr().add(r * padded + off);
            let z = vdupq_n_s32(0);
            let d0 = vdotq_s32(z, vld1q_s8(wq), vld1q_s8(x_qs.as_ptr().add(off)));
            let d1 = vdotq_s32(d0, vld1q_s8(wq.add(16)), vld1q_s8(x_qs.as_ptr().add(off + 16)));
            s += (vaddvq_s32(d1) as f32)
                * *w.scales.get_unchecked(r * bpr + b)
                * *x_scales.get_unchecked(b);
        }
        out[r - row_start] = s;
        r += 1;
    }
}

/// 4-token batched Q8×Q8 DotProd GEMM reusing each quantized weight load across up to 4 tokens.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemm_q8_dotprod_batch4(
    w: &Q8Matrix,
    x_scales: &[&[f32]],
    x_qs: &[&[i8]],
    outs: &mut [&mut [f32]],
    row_start: usize,
    row_end: usize,
) {
    let nt = x_scales.len();
    let bpr = w.blocks_per_row;
    let padded = bpr * Q8_BLOCK_SIZE;
    let z = vdupq_n_s32(0);
    for r in row_start..row_end {
        let ws = w.scales.as_ptr().add(r * bpr);
        let wq = w.qs.as_ptr().add(r * padded);
        let mut sums = [0.0f32; 4];
        for b in 0..bpr {
            let off = b * Q8_BLOCK_SIZE;
            let w0 = vld1q_s8(wq.add(off));
            let w1 = vld1q_s8(wq.add(off + 16));
            let w_sc = *ws.add(b);
            for t in 0..nt {
                let xq = x_qs[t].as_ptr().add(off);
                let d0 = vdotq_s32(z, w0, vld1q_s8(xq));
                let d1 = vdotq_s32(d0, w1, vld1q_s8(xq.add(16)));
                sums[t] += (vaddvq_s32(d1) as f32) * (w_sc * *x_scales[t].get_unchecked(b));
            }
        }
        let o = r - row_start;
        for t in 0..nt {
            outs[t][o] = sums[t];
        }
    }
}

/// Baseline NEON Q8×Q8 GEMV for ARMv8.0 devices without DotProd.
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_q8_neon_range(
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
        let mut s = 0.0f32;
        for b in 0..bpr {
            let off = b * Q8_BLOCK_SIZE;
            let wq = w.qs.as_ptr().add(r * padded + off);
            let xq = x_qs.as_ptr().add(off);
            let w0 = vld1q_s8(wq);
            let x0 = vld1q_s8(xq);
            let w1 = vld1q_s8(wq.add(16));
            let x1 = vld1q_s8(xq.add(16));
            let p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
            let p1 = vmull_s8(vget_high_s8(w0), vget_high_s8(x0));
            let p2 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
            let p3 = vmull_s8(vget_high_s8(w1), vget_high_s8(x1));
            let acc = vaddq_s32(
                vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)),
            );
            s += (vaddvq_s32(acc) as f32)
                * *w.scales.get_unchecked(r * bpr + b)
                * *x_scales.get_unchecked(b);
        }
        out[r - row_start] = s;
    }
}

/// F16 GEMV using portable NEON F32 widening (or hardware `fp16` where available).
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_f16_neon_range(
    w: &[u16],
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    for r in row_start..row_end {
        let wr = w.as_ptr().add(r * cols);
        let mut acc = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c + 4 <= cols {
            let tmp = [
                half::f16::from_bits(*wr.add(c)).to_f32(),
                half::f16::from_bits(*wr.add(c + 1)).to_f32(),
                half::f16::from_bits(*wr.add(c + 2)).to_f32(),
                half::f16::from_bits(*wr.add(c + 3)).to_f32(),
            ];
            acc = vfmaq_f32(acc, vld1q_f32(tmp.as_ptr()), vld1q_f32(x.as_ptr().add(c)));
            c += 4;
        }
        let mut s = hsum_f32x4(acc);
        while c < cols {
            s += half::f16::from_bits(*wr.add(c)).to_f32() * *x.get_unchecked(c);
            c += 1;
        }
        out[r - row_start] = s;
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn rmsnorm_neon(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let v = vld1q_f32(x.as_ptr().add(i));
        ss = vfmaq_f32(ss, v, v);
        i += 4;
    }
    let mut total = hsum_f32x4(ss);
    while i < n {
        let v = *x.get_unchecked(i);
        total += v * v;
        i += 1;
    }
    let inv = 1.0f32 / (total / (n as f32) + eps).sqrt();
    let vinv = vdupq_n_f32(inv);
    i = 0;
    while i + 4 <= n {
        let xv = vld1q_f32(x.as_ptr().add(i));
        let wv = vld1q_f32(w.as_ptr().add(i));
        vst1q_f32(out.as_mut_ptr().add(i), vmulq_f32(vmulq_f32(xv, vinv), wv));
        i += 4;
    }
    while i < n {
        out[i] = x[i] * inv * w[i];
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn layernorm_neon(x: &[f32], w: &[f32], b: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let n = x.len();
    let inv_n = 1.0f32 / (n as f32);
    let mut sum_v = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        sum_v = vaddq_f32(sum_v, vld1q_f32(x.as_ptr().add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(sum_v);
    while i < n {
        sum += *x.get_unchecked(i);
        i += 1;
    }
    let mean = sum * inv_n;
    let vmean = vdupq_n_f32(mean);
    let mut var_v = vdupq_n_f32(0.0);
    i = 0;
    while i + 4 <= n {
        let d = vsubq_f32(vld1q_f32(x.as_ptr().add(i)), vmean);
        var_v = vfmaq_f32(var_v, d, d);
        i += 4;
    }
    let mut var = vaddvq_f32(var_v);
    while i < n {
        let d = *x.get_unchecked(i) - mean;
        var += d * d;
        i += 1;
    }
    let inv = 1.0f32 / (var * inv_n + eps).sqrt();
    let vinv = vdupq_n_f32(inv);
    i = 0;
    if let Some(bias) = b {
        while i + 4 <= n {
            let d = vsubq_f32(vld1q_f32(x.as_ptr().add(i)), vmean);
            let norm = vmulq_f32(d, vinv);
            let res = vfmaq_f32(vld1q_f32(bias.as_ptr().add(i)), norm, vld1q_f32(w.as_ptr().add(i)));
            vst1q_f32(out.as_mut_ptr().add(i), res);
            i += 4;
        }
        while i < n {
            out[i] = (x[i] - mean) * inv * w[i] + bias[i];
            i += 1;
        }
    } else {
        while i + 4 <= n {
            let d = vsubq_f32(vld1q_f32(x.as_ptr().add(i)), vmean);
            let res = vmulq_f32(vmulq_f32(d, vinv), vld1q_f32(w.as_ptr().add(i)));
            vst1q_f32(out.as_mut_ptr().add(i), res);
            i += 4;
        }
        while i < n {
            out[i] = (x[i] - mean) * inv * w[i];
            i += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn groupnorm_neon(
    x: &[f32],
    groups: usize,
    w: &[f32],
    b: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    let gsize = x.len() / groups;
    for g in 0..groups {
        let off = g * gsize;
        layernorm_neon(
            &x[off..off + gsize],
            &w[off..off + gsize],
            Some(&b[off..off + gsize]),
            eps,
            &mut out[off..off + gsize],
        );
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn relu_sq_inplace_neon(x: &mut [f32]) {
    let n = x.len();
    let zero = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let p = x.as_mut_ptr().add(i);
        let r = vmaxq_f32(vld1q_f32(p), zero);
        vst1q_f32(p, vmulq_f32(r, r));
        i += 4;
    }
    while i < n {
        let v = x[i];
        x[i] = if v > 0.0 { v * v } else { 0.0 };
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn quant_store_16(src_ptr: *const f32, v_id: float32x4_t, min_v: float32x4_t, max_v: float32x4_t, dst_ptr: *mut i8) -> int8x16_t {
    let q0 = vcvtaq_s32_f32(vmaxq_f32(vminq_f32(vmulq_f32(vld1q_f32(src_ptr), v_id), max_v), min_v));
    let q1 = vcvtaq_s32_f32(vmaxq_f32(vminq_f32(vmulq_f32(vld1q_f32(src_ptr.add(4)), v_id), max_v), min_v));
    let q2 = vcvtaq_s32_f32(vmaxq_f32(vminq_f32(vmulq_f32(vld1q_f32(src_ptr.add(8)), v_id), max_v), min_v));
    let q3 = vcvtaq_s32_f32(vmaxq_f32(vminq_f32(vmulq_f32(vld1q_f32(src_ptr.add(12)), v_id), max_v), min_v));
    let h0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
    let h1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
    let packed = vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1));
    vst1q_s8(dst_ptr, packed);
    packed
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn quantize_row_q8_0_neon(src: &[f32], scales: &mut [f32], qs: &mut [i8]) {
    let cols = src.len();
    let n_blocks = scales.len();
    let min_v = vdupq_n_f32(-127.0);
    let max_v = vdupq_n_f32(127.0);
    for b in 0..n_blocks {
        let start = b * Q8_BLOCK_SIZE;
        let end = (start + Q8_BLOCK_SIZE).min(cols);
        let len = end.saturating_sub(start);
        if len == Q8_BLOCK_SIZE {
            let sp = src.as_ptr().add(start);
            let mut m0 = vabsq_f32(vld1q_f32(sp));
            let mut m1 = vabsq_f32(vld1q_f32(sp.add(4)));
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(sp.add(8))));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(sp.add(12))));
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(sp.add(16))));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(sp.add(20))));
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(sp.add(24))));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(sp.add(28))));
            let amax = vmaxvq_f32(vmaxq_f32(m0, m1));
            let d = amax / 127.0f32;
            let id = if d > 0.0 { 1.0f32 / d } else { 0.0 };
            scales[b] = d;
            let v_id = vdupq_n_f32(id);
            let dp = qs.as_mut_ptr().add(start);
            let _ = quant_store_16(sp, v_id, min_v, max_v, dp);
            let _ = quant_store_16(sp.add(16), v_id, min_v, max_v, dp.add(16));
        } else {
            let mut amax = 0.0f32;
            for &v in &src[start..end] {
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let d = amax / 127.0f32;
            let id = if d > 0.0 { 1.0f32 / d } else { 0.0 };
            scales[b] = d;
            let q_blk = &mut qs[start..start + Q8_BLOCK_SIZE];
            for i in 0..len {
                q_blk[i] = (src[start + i] * id).round().clamp(-127.0, 127.0) as i8;
            }
            for i in len..Q8_BLOCK_SIZE {
                q_blk[i] = 0;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn quantize_row_q8_k_neon(src: &[f32], dst: &mut [crate::quant::BlockQ8K]) {
    let cols = src.len();
    let min_v = vdupq_n_f32(-127.0);
    let max_v = vdupq_n_f32(127.0);
    for (b, blk) in dst.iter_mut().enumerate() {
        let start = b * crate::quant::QK_K;
        let end = (start + crate::quant::QK_K).min(cols);
        let len = end.saturating_sub(start);
        if len == crate::quant::QK_K {
            let sp = src.as_ptr().add(start);
            let mut m0 = vdupq_n_f32(0.0);
            let mut m1 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i < crate::quant::QK_K {
                m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(sp.add(i))));
                m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(sp.add(i + 4))));
                i += 8;
            }
            let amax = vmaxvq_f32(vmaxq_f32(m0, m1));
            if amax == 0.0 {
                *blk = crate::quant::BlockQ8K::default();
                continue;
            }
            blk.d = amax / 127.0f32;
            let v_id = vdupq_n_f32(127.0f32 / amax);
            let dp = blk.qs.as_mut_ptr();
            for k in 0..16 {
                let packed = quant_store_16(sp.add(k * 16), v_id, min_v, max_v, dp.add(k * 16));
                blk.bsums[k] = vaddvq_s16(vpaddlq_s8(packed));
            }
        } else {
            crate::quant::quantize_row_q8_k_scalar(
                if start < cols { &src[start..end] } else { &[] },
                std::slice::from_mut(blk),
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot16_s8_neon(w: int8x16_t, x: int8x16_t) -> i32 {
    let p0 = vmull_s8(vget_low_s8(w), vget_low_s8(x));
    let p1 = vmull_s8(vget_high_s8(w), vget_high_s8(x));
    vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemm_q4k_q8k_dotprod_batch4(
    data: &[u8],
    row_bytes: usize,
    xs: &[&[crate::quant::BlockQ8K]],
    outs: &mut [&mut [f32]],
    row_start: usize,
    row_end: usize,
) {
    let nt = xs.len();
    let n_blocks = row_bytes / 144;
    let mask_low = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    for r in row_start..row_end {
        let row_ptr = data.as_ptr().add(r * row_bytes);
        let mut sums = [0.0f32; 4];
        for b in 0..n_blocks {
            let blk = std::slice::from_raw_parts(row_ptr.add(b * 144), 144);
            let d_w = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let dmin_w = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);
            let mut sumi = [0i32; 4];
            let mut sum_m = [0i32; 4];
            for g in 0..4 {
                let is = g * 2;
                let (sc1, m1) = crate::gguf::get_scale_min_k4(is, scales);
                let (sc2, m2) = crate::gguf::get_scale_min_k4(is + 1, scales);
                let q0 = vld1q_u8(qs_ptr.add(g * 32));
                let q1 = vld1q_u8(qs_ptr.add(g * 32 + 16));
                let w_lo0 = vreinterpretq_s8_u8(vandq_u8(q0, mask_low));
                let w_lo1 = vreinterpretq_s8_u8(vandq_u8(q1, mask_low));
                let w_hi0 = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                let w_hi1 = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
                for t in 0..nt {
                    let xb = xs[t].get_unchecked(b);
                    let xp = xb.qs.as_ptr().add(g * 64);
                    let s1 = vdotq_s32(vdotq_s32(zero, w_lo0, vld1q_s8(xp)), w_lo1, vld1q_s8(xp.add(16)));
                    let s2 = vdotq_s32(vdotq_s32(zero, w_hi0, vld1q_s8(xp.add(32))), w_hi1, vld1q_s8(xp.add(48)));
                    sumi[t] += sc1 as i32 * vaddvq_s32(s1) + sc2 as i32 * vaddvq_s32(s2);
                    let b1 = xb.bsums[is * 2] as i32 + xb.bsums[is * 2 + 1] as i32;
                    let b2 = xb.bsums[(is + 1) * 2] as i32 + xb.bsums[(is + 1) * 2 + 1] as i32;
                    sum_m[t] += m1 as i32 * b1 + m2 as i32 * b2;
                }
            }
            for t in 0..nt {
                let xd = xs[t].get_unchecked(b).d;
                sums[t] += (d_w * xd) * sumi[t] as f32 - (dmin_w * xd) * sum_m[t] as f32;
            }
        }
        let o = r - row_start;
        for t in 0..nt {
            outs[t][o] = sums[t];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemv_q4k_q8k_dotprod_range(
    data: &[u8],
    row_bytes: usize,
    x: &[crate::quant::BlockQ8K],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    let xs = [x];
    let mut outs = [out];
    gemm_q4k_q8k_dotprod_batch4(data, row_bytes, &xs, &mut outs, row_start, row_end);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemm_q5k_q8k_dotprod_batch4(
    data: &[u8],
    row_bytes: usize,
    xs: &[&[crate::quant::BlockQ8K]],
    outs: &mut [&mut [f32]],
    row_start: usize,
    row_end: usize,
) {
    let nt = xs.len();
    let n_blocks = row_bytes / 176;
    let mask_low = vdupq_n_u8(0x0F);
    let sixteen = vdupq_n_u8(16);
    let zero = vdupq_n_s32(0);
    for r in row_start..row_end {
        let row_ptr = data.as_ptr().add(r * row_bytes);
        let mut sums = [0.0f32; 4];
        for b in 0..n_blocks {
            let blk = std::slice::from_raw_parts(row_ptr.add(b * 176), 176);
            let d_w = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let dmin_w = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
            let scales = &blk[4..16];
            let qh0 = vld1q_u8(blk.as_ptr().add(16));
            let qh1 = vld1q_u8(blk.as_ptr().add(32));
            let qs_ptr = blk.as_ptr().add(48);
            let mut sumi = [0i32; 4];
            let mut sum_m = [0i32; 4];
            for g in 0..4 {
                let is = g * 2;
                let (sc1, m1) = crate::gguf::get_scale_min_k4(is, scales);
                let (sc2, m2) = crate::gguf::get_scale_min_k4(is + 1, scales);
                let q0 = vld1q_u8(qs_ptr.add(g * 32));
                let q1 = vld1q_u8(qs_ptr.add(g * 32 + 16));
                let u1 = vdupq_n_u8(1u8 << (g * 2));
                let u2 = vdupq_n_u8(2u8 << (g * 2));
                let w_lo0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, mask_low), vandq_u8(vtstq_u8(qh0, u1), sixteen)));
                let w_lo1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, mask_low), vandq_u8(vtstq_u8(qh1, u1), sixteen)));
                let w_hi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q0, 4), vandq_u8(vtstq_u8(qh0, u2), sixteen)));
                let w_hi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q1, 4), vandq_u8(vtstq_u8(qh1, u2), sixteen)));
                for t in 0..nt {
                    let xb = xs[t].get_unchecked(b);
                    let xp = xb.qs.as_ptr().add(g * 64);
                    let s1 = vdotq_s32(vdotq_s32(zero, w_lo0, vld1q_s8(xp)), w_lo1, vld1q_s8(xp.add(16)));
                    let s2 = vdotq_s32(vdotq_s32(zero, w_hi0, vld1q_s8(xp.add(32))), w_hi1, vld1q_s8(xp.add(48)));
                    sumi[t] += sc1 as i32 * vaddvq_s32(s1) + sc2 as i32 * vaddvq_s32(s2);
                    let b1 = xb.bsums[is * 2] as i32 + xb.bsums[is * 2 + 1] as i32;
                    let b2 = xb.bsums[(is + 1) * 2] as i32 + xb.bsums[(is + 1) * 2 + 1] as i32;
                    sum_m[t] += m1 as i32 * b1 + m2 as i32 * b2;
                }
            }
            for t in 0..nt {
                let xd = xs[t].get_unchecked(b).d;
                sums[t] += (d_w * xd) * sumi[t] as f32 - (dmin_w * xd) * sum_m[t] as f32;
            }
        }
        let o = r - row_start;
        for t in 0..nt {
            outs[t][o] = sums[t];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemv_q5k_q8k_dotprod_range(
    data: &[u8],
    row_bytes: usize,
    x: &[crate::quant::BlockQ8K],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    let xs = [x];
    let mut outs = [out];
    gemm_q5k_q8k_dotprod_batch4(data, row_bytes, &xs, &mut outs, row_start, row_end);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemm_q3k_q8k_dotprod_batch4(
    data: &[u8],
    row_bytes: usize,
    xs: &[&[crate::quant::BlockQ8K]],
    outs: &mut [&mut [f32]],
    row_start: usize,
    row_end: usize,
) {
    let nt = xs.len();
    let n_blocks = row_bytes / 110;
    let mask2 = vdupq_n_u8(0x03);
    let four = vdupq_n_u8(4);
    let zero = vdupq_n_s32(0);
    for r in row_start..row_end {
        let row_ptr = data.as_ptr().add(r * row_bytes);
        let mut sums = [0.0f32; 4];
        for b in 0..n_blocks {
            let blk = std::slice::from_raw_parts(row_ptr.add(b * 110), 110);
            let hm0 = vld1q_u8(blk.as_ptr());
            let hm1 = vld1q_u8(blk.as_ptr().add(16));
            let sc = crate::simd::scalar::unpack_q3k_scales(&blk[96..108]);
            let d_w = half::f16::from_le_bytes([blk[108], blk[109]]).to_f32();
            let mut sumi = [0i32; 4];
            let mut is = 0usize;
            let mut m_bit: u8 = 1;
            let mut y = 0usize;
            for half_i in 0..2 {
                let q0 = vld1q_u8(blk.as_ptr().add(32 + half_i * 32));
                let q1 = vld1q_u8(blk.as_ptr().add(32 + half_i * 32 + 16));
                for j in 0..4 {
                    let (l0, l1) = match j {
                        0 => (vandq_u8(q0, mask2), vandq_u8(q1, mask2)),
                        1 => (vandq_u8(vshrq_n_u8(q0, 2), mask2), vandq_u8(vshrq_n_u8(q1, 2), mask2)),
                        2 => (vandq_u8(vshrq_n_u8(q0, 4), mask2), vandq_u8(vshrq_n_u8(q1, 4), mask2)),
                        _ => (vshrq_n_u8(q0, 6), vshrq_n_u8(q1, 6)),
                    };
                    let mv = vdupq_n_u8(m_bit);
                    let sub0 = vbicq_u8(four, vtstq_u8(hm0, mv));
                    let sub1 = vbicq_u8(four, vtstq_u8(hm1, mv));
                    let w0 = vsubq_s8(vreinterpretq_s8_u8(l0), vreinterpretq_s8_u8(sub0));
                    let w1 = vsubq_s8(vreinterpretq_s8_u8(l1), vreinterpretq_s8_u8(sub1));
                    let sc0 = sc[is];
                    let sc1 = sc[is + 1];
                    for t in 0..nt {
                        let xp = xs[t].get_unchecked(b).qs.as_ptr().add(y);
                        let d0 = vaddvq_s32(vdotq_s32(zero, w0, vld1q_s8(xp)));
                        let d1 = vaddvq_s32(vdotq_s32(zero, w1, vld1q_s8(xp.add(16))));
                        sumi[t] += sc0 * d0 + sc1 * d1;
                    }
                    is += 2;
                    y += 32;
                    m_bit = m_bit.wrapping_shl(1);
                }
            }
            for t in 0..nt {
                sums[t] += (d_w * xs[t].get_unchecked(b).d) * sumi[t] as f32;
            }
        }
        let o = r - row_start;
        for t in 0..nt {
            outs[t][o] = sums[t];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemv_q3k_q8k_dotprod_range(
    data: &[u8],
    row_bytes: usize,
    x: &[crate::quant::BlockQ8K],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    let xs = [x];
    let mut outs = [out];
    gemm_q3k_q8k_dotprod_batch4(data, row_bytes, &xs, &mut outs, row_start, row_end);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemm_q6k_q8k_dotprod_batch4(
    data: &[u8],
    row_bytes: usize,
    xs: &[&[crate::quant::BlockQ8K]],
    outs: &mut [&mut [f32]],
    row_start: usize,
    row_end: usize,
) {
    let nt = xs.len();
    let n_blocks = row_bytes / 210;
    let mask4 = vdupq_n_u8(0x0F);
    let mask2 = vdupq_n_u8(0x03);
    let c32 = vdupq_n_s8(32);
    let zero = vdupq_n_s32(0);
    for r in row_start..row_end {
        let row_ptr = data.as_ptr().add(r * row_bytes);
        let mut sums = [0.0f32; 4];
        for b in 0..n_blocks {
            let blk = std::slice::from_raw_parts(row_ptr.add(b * 210), 210);
            let ql_ptr = blk.as_ptr();
            let qh_ptr = blk.as_ptr().add(128);
            let sc = &blk[192..208];
            let d_w = half::f16::from_le_bytes([blk[208], blk[209]]).to_f32();
            let mut sumi = [0i32; 4];
            for h in 0..2 {
                let ql0a = vld1q_u8(ql_ptr.add(h * 64));
                let ql0b = vld1q_u8(ql_ptr.add(h * 64 + 16));
                let ql1a = vld1q_u8(ql_ptr.add(h * 64 + 32));
                let ql1b = vld1q_u8(ql_ptr.add(h * 64 + 48));
                let qha = vld1q_u8(qh_ptr.add(h * 32));
                let qhb = vld1q_u8(qh_ptr.add(h * 32 + 16));
                let ws = [
                    (
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0a, mask4), vshlq_n_u8(vandq_u8(qha, mask2), 4))), c32),
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0b, mask4), vshlq_n_u8(vandq_u8(qhb, mask2), 4))), c32),
                    ),
                    (
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1a, mask4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qha, 2), mask2), 4))), c32),
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1b, mask4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhb, 2), mask2), 4))), c32),
                    ),
                    (
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0a, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qha, 4), mask2), 4))), c32),
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0b, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhb, 4), mask2), 4))), c32),
                    ),
                    (
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1a, 4), vshlq_n_u8(vshrq_n_u8(qha, 6), 4))), c32),
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1b, 4), vshlq_n_u8(vshrq_n_u8(qhb, 6), 4))), c32),
                    ),
                ];
                let sc_base = h * 8;
                let y_base = h * 128;
                for q_idx in 0..4 {
                    let s0 = (sc[sc_base + q_idx * 2] as i8) as i32;
                    let s1 = (sc[sc_base + q_idx * 2 + 1] as i8) as i32;
                    let (wa, wb) = ws[q_idx];
                    for t in 0..nt {
                        let xp = xs[t].get_unchecked(b).qs.as_ptr().add(y_base + q_idx * 32);
                        let d0 = vaddvq_s32(vdotq_s32(zero, wa, vld1q_s8(xp)));
                        let d1 = vaddvq_s32(vdotq_s32(zero, wb, vld1q_s8(xp.add(16))));
                        sumi[t] += s0 * d0 + s1 * d1;
                    }
                }
            }
            for t in 0..nt {
                sums[t] += (d_w * xs[t].get_unchecked(b).d) * sumi[t] as f32;
            }
        }
        let o = r - row_start;
        for t in 0..nt {
            outs[t][o] = sums[t];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn gemv_q6k_q8k_dotprod_range(
    data: &[u8],
    row_bytes: usize,
    x: &[crate::quant::BlockQ8K],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    let xs = [x];
    let mut outs = [out];
    gemm_q6k_q8k_dotprod_batch4(data, row_bytes, &xs, &mut outs, row_start, row_end);
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_ggml_q8k_neon_batch4(
    ty: crate::gguf::GgmlType,
    data: &[u8],
    row_bytes: usize,
    xs: &[&[crate::quant::BlockQ8K]],
    outs: &mut [&mut [f32]],
    row_start: usize,
    row_end: usize,
) {
    let nt = xs.len();
    let mask_low = vdupq_n_u8(0x0F);
    let mask2 = vdupq_n_u8(0x03);
    let sixteen = vdupq_n_u8(16);
    let four = vdupq_n_u8(4);
    let c32 = vdupq_n_s8(32);
    for r in row_start..row_end {
        let row_ptr = data.as_ptr().add(r * row_bytes);
        let mut sums = [0.0f32; 4];
        match ty {
            crate::gguf::GgmlType::Q4K => {
                let n_blocks = row_bytes / 144;
                for b in 0..n_blocks {
                    let blk = std::slice::from_raw_parts(row_ptr.add(b * 144), 144);
                    let d_w = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let dmin_w = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                    let scales = &blk[4..16];
                    let qs_ptr = blk.as_ptr().add(16);
                    let mut sumi = [0i32; 4];
                    let mut sum_m = [0i32; 4];
                    for g in 0..4 {
                        let is = g * 2;
                        let (sc1, m1) = crate::gguf::get_scale_min_k4(is, scales);
                        let (sc2, m2) = crate::gguf::get_scale_min_k4(is + 1, scales);
                        let q0 = vld1q_u8(qs_ptr.add(g * 32));
                        let q1 = vld1q_u8(qs_ptr.add(g * 32 + 16));
                        let w_lo0 = vreinterpretq_s8_u8(vandq_u8(q0, mask_low));
                        let w_lo1 = vreinterpretq_s8_u8(vandq_u8(q1, mask_low));
                        let w_hi0 = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                        let w_hi1 = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
                        for t in 0..nt {
                            let xb = xs[t].get_unchecked(b);
                            let xp = xb.qs.as_ptr().add(g * 64);
                            let s1 = dot16_s8_neon(w_lo0, vld1q_s8(xp)) + dot16_s8_neon(w_lo1, vld1q_s8(xp.add(16)));
                            let s2 = dot16_s8_neon(w_hi0, vld1q_s8(xp.add(32))) + dot16_s8_neon(w_hi1, vld1q_s8(xp.add(48)));
                            sumi[t] += sc1 as i32 * s1 + sc2 as i32 * s2;
                            let b1 = xb.bsums[is * 2] as i32 + xb.bsums[is * 2 + 1] as i32;
                            let b2 = xb.bsums[(is + 1) * 2] as i32 + xb.bsums[(is + 1) * 2 + 1] as i32;
                            sum_m[t] += m1 as i32 * b1 + m2 as i32 * b2;
                        }
                    }
                    for t in 0..nt {
                        let xd = xs[t].get_unchecked(b).d;
                        sums[t] += (d_w * xd) * sumi[t] as f32 - (dmin_w * xd) * sum_m[t] as f32;
                    }
                }
            }
            crate::gguf::GgmlType::Q5K => {
                let n_blocks = row_bytes / 176;
                for b in 0..n_blocks {
                    let blk = std::slice::from_raw_parts(row_ptr.add(b * 176), 176);
                    let d_w = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let dmin_w = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                    let scales = &blk[4..16];
                    let qh0 = vld1q_u8(blk.as_ptr().add(16));
                    let qh1 = vld1q_u8(blk.as_ptr().add(32));
                    let qs_ptr = blk.as_ptr().add(48);
                    let mut sumi = [0i32; 4];
                    let mut sum_m = [0i32; 4];
                    for g in 0..4 {
                        let is = g * 2;
                        let (sc1, m1) = crate::gguf::get_scale_min_k4(is, scales);
                        let (sc2, m2) = crate::gguf::get_scale_min_k4(is + 1, scales);
                        let q0 = vld1q_u8(qs_ptr.add(g * 32));
                        let q1 = vld1q_u8(qs_ptr.add(g * 32 + 16));
                        let u1 = vdupq_n_u8(1u8 << (g * 2));
                        let u2 = vdupq_n_u8(2u8 << (g * 2));
                        let w_lo0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, mask_low), vandq_u8(vtstq_u8(qh0, u1), sixteen)));
                        let w_lo1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, mask_low), vandq_u8(vtstq_u8(qh1, u1), sixteen)));
                        let w_hi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q0, 4), vandq_u8(vtstq_u8(qh0, u2), sixteen)));
                        let w_hi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q1, 4), vandq_u8(vtstq_u8(qh1, u2), sixteen)));
                        for t in 0..nt {
                            let xb = xs[t].get_unchecked(b);
                            let xp = xb.qs.as_ptr().add(g * 64);
                            let s1 = dot16_s8_neon(w_lo0, vld1q_s8(xp)) + dot16_s8_neon(w_lo1, vld1q_s8(xp.add(16)));
                            let s2 = dot16_s8_neon(w_hi0, vld1q_s8(xp.add(32))) + dot16_s8_neon(w_hi1, vld1q_s8(xp.add(48)));
                            sumi[t] += sc1 as i32 * s1 + sc2 as i32 * s2;
                            let b1 = xb.bsums[is * 2] as i32 + xb.bsums[is * 2 + 1] as i32;
                            let b2 = xb.bsums[(is + 1) * 2] as i32 + xb.bsums[(is + 1) * 2 + 1] as i32;
                            sum_m[t] += m1 as i32 * b1 + m2 as i32 * b2;
                        }
                    }
                    for t in 0..nt {
                        let xd = xs[t].get_unchecked(b).d;
                        sums[t] += (d_w * xd) * sumi[t] as f32 - (dmin_w * xd) * sum_m[t] as f32;
                    }
                }
            }
            crate::gguf::GgmlType::Q3K => {
                let n_blocks = row_bytes / 110;
                for b in 0..n_blocks {
                    let blk = std::slice::from_raw_parts(row_ptr.add(b * 110), 110);
                    let hm0 = vld1q_u8(blk.as_ptr());
                    let hm1 = vld1q_u8(blk.as_ptr().add(16));
                    let sc = crate::simd::scalar::unpack_q3k_scales(&blk[96..108]);
                    let d_w = half::f16::from_le_bytes([blk[108], blk[109]]).to_f32();
                    let mut sumi = [0i32; 4];
                    let mut is = 0usize;
                    let mut m_bit: u8 = 1;
                    let mut y = 0usize;
                    for half_i in 0..2 {
                        let q0 = vld1q_u8(blk.as_ptr().add(32 + half_i * 32));
                        let q1 = vld1q_u8(blk.as_ptr().add(32 + half_i * 32 + 16));
                        for j in 0..4 {
                            let (l0, l1) = match j {
                                0 => (vandq_u8(q0, mask2), vandq_u8(q1, mask2)),
                                1 => (vandq_u8(vshrq_n_u8(q0, 2), mask2), vandq_u8(vshrq_n_u8(q1, 2), mask2)),
                                2 => (vandq_u8(vshrq_n_u8(q0, 4), mask2), vandq_u8(vshrq_n_u8(q1, 4), mask2)),
                                _ => (vshrq_n_u8(q0, 6), vshrq_n_u8(q1, 6)),
                            };
                            let mv = vdupq_n_u8(m_bit);
                            let w0 = vsubq_s8(vreinterpretq_s8_u8(l0), vreinterpretq_s8_u8(vbicq_u8(four, vtstq_u8(hm0, mv))));
                            let w1 = vsubq_s8(vreinterpretq_s8_u8(l1), vreinterpretq_s8_u8(vbicq_u8(four, vtstq_u8(hm1, mv))));
                            for t in 0..nt {
                                let xp = xs[t].get_unchecked(b).qs.as_ptr().add(y);
                                sumi[t] += sc[is] * dot16_s8_neon(w0, vld1q_s8(xp))
                                    + sc[is + 1] * dot16_s8_neon(w1, vld1q_s8(xp.add(16)));
                            }
                            is += 2;
                            y += 32;
                            m_bit = m_bit.wrapping_shl(1);
                        }
                    }
                    for t in 0..nt {
                        sums[t] += (d_w * xs[t].get_unchecked(b).d) * sumi[t] as f32;
                    }
                }
            }
            crate::gguf::GgmlType::Q6K => {
                let n_blocks = row_bytes / 210;
                for b in 0..n_blocks {
                    let blk = std::slice::from_raw_parts(row_ptr.add(b * 210), 210);
                    let ql_ptr = blk.as_ptr();
                    let qh_ptr = blk.as_ptr().add(128);
                    let sc = &blk[192..208];
                    let d_w = half::f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                    let mut sumi = [0i32; 4];
                    for h in 0..2 {
                        let ql0a = vld1q_u8(ql_ptr.add(h * 64));
                        let ql0b = vld1q_u8(ql_ptr.add(h * 64 + 16));
                        let ql1a = vld1q_u8(ql_ptr.add(h * 64 + 32));
                        let ql1b = vld1q_u8(ql_ptr.add(h * 64 + 48));
                        let qha = vld1q_u8(qh_ptr.add(h * 32));
                        let qhb = vld1q_u8(qh_ptr.add(h * 32 + 16));
                        let ws = [
                            (
                                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0a, mask_low), vshlq_n_u8(vandq_u8(qha, mask2), 4))), c32),
                                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0b, mask_low), vshlq_n_u8(vandq_u8(qhb, mask2), 4))), c32),
                            ),
                            (
                                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1a, mask_low), vshlq_n_u8(vandq_u8(vshrq_n_u8(qha, 2), mask2), 4))), c32),
                                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1b, mask_low), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhb, 2), mask2), 4))), c32),
                            ),
                            (
                                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0a, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qha, 4), mask2), 4))), c32),
                                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0b, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhb, 4), mask2), 4))), c32),
                            ),
                            (
                                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1a, 4), vshlq_n_u8(vshrq_n_u8(qha, 6), 4))), c32),
                                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1b, 4), vshlq_n_u8(vshrq_n_u8(qhb, 6), 4))), c32),
                            ),
                        ];
                        let sc_base = h * 8;
                        let y_base = h * 128;
                        for q_idx in 0..4 {
                            let s0 = (sc[sc_base + q_idx * 2] as i8) as i32;
                            let s1 = (sc[sc_base + q_idx * 2 + 1] as i8) as i32;
                            let (wa, wb) = ws[q_idx];
                            for t in 0..nt {
                                let xp = xs[t].get_unchecked(b).qs.as_ptr().add(y_base + q_idx * 32);
                                sumi[t] += s0 * dot16_s8_neon(wa, vld1q_s8(xp))
                                    + s1 * dot16_s8_neon(wb, vld1q_s8(xp.add(16)));
                            }
                        }
                    }
                    for t in 0..nt {
                        sums[t] += (d_w * xs[t].get_unchecked(b).d) * sumi[t] as f32;
                    }
                }
            }
            _ => unreachable!("unsupported K-quant type"),
        }
        let o = r - row_start;
        for t in 0..nt {
            outs[t][o] = sums[t];
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_ggml_q8k_neon_range(
    ty: crate::gguf::GgmlType,
    data: &[u8],
    row_bytes: usize,
    x: &[crate::quant::BlockQ8K],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    let xs = [x];
    let mut outs = [out];
    gemm_ggml_q8k_neon_batch4(ty, data, row_bytes, &xs, &mut outs, row_start, row_end);
}

