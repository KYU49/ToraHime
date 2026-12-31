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

#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_f32_neon_range(
    w: &[f32],
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    for r in row_start..row_end {
        out[r - row_start] = dot_f32_neon(&w[r * cols..(r + 1) * cols], x);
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
