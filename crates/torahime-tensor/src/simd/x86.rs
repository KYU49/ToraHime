//! x86-64 SIMD kernels: AVX2+FMA+F16C (lossless FP16 & fast Q8 INT8) and AVX-512 VNNI.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::quant::{Q8Matrix, Q8_BLOCK_SIZE};

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(sum2, sum2);
    _mm_cvtss_f32(_mm_add_ss(sum2, shuf2))
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    while i + 16 <= n {
        let a0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
        let a1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
        let b1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let a0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

/// 4-row unrolled lossless F16C+AVX2+FMA GEMV.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv_f16_avx2_range(
    w: &[u16],
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    let mut r = row_start;
    let x_ptr = x.as_ptr();
    while r + 4 <= row_end {
        let w0 = w.as_ptr().add(r * cols);
        let w1 = w.as_ptr().add((r + 1) * cols);
        let w2 = w.as_ptr().add((r + 2) * cols);
        let w3 = w.as_ptr().add((r + 3) * cols);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 8 <= cols {
            let xv = _mm256_loadu_ps(x_ptr.add(c));
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(w0.add(c) as *const __m128i));
            let v1 = _mm256_cvtph_ps(_mm_loadu_si128(w1.add(c) as *const __m128i));
            let v2 = _mm256_cvtph_ps(_mm_loadu_si128(w2.add(c) as *const __m128i));
            let v3 = _mm256_cvtph_ps(_mm_loadu_si128(w3.add(c) as *const __m128i));
            a0 = _mm256_fmadd_ps(v0, xv, a0);
            a1 = _mm256_fmadd_ps(v1, xv, a1);
            a2 = _mm256_fmadd_ps(v2, xv, a2);
            a3 = _mm256_fmadd_ps(v3, xv, a3);
            c += 8;
        }
        let mut s0 = hsum256_ps(a0);
        let mut s1 = hsum256_ps(a1);
        let mut s2 = hsum256_ps(a2);
        let mut s3 = hsum256_ps(a3);
        while c < cols {
            let xv = *x.get_unchecked(c);
            s0 += half::f16::from_bits(*w0.add(c)).to_f32() * xv;
            s1 += half::f16::from_bits(*w1.add(c)).to_f32() * xv;
            s2 += half::f16::from_bits(*w2.add(c)).to_f32() * xv;
            s3 += half::f16::from_bits(*w3.add(c)).to_f32() * xv;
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
        let wr = w.as_ptr().add(r * cols);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 16 <= cols {
            let x0 = _mm256_loadu_ps(x_ptr.add(c));
            let x1 = _mm256_loadu_ps(x_ptr.add(c + 8));
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(wr.add(c) as *const __m128i));
            let v1 = _mm256_cvtph_ps(_mm_loadu_si128(wr.add(c + 8) as *const __m128i));
            a0 = _mm256_fmadd_ps(v0, x0, a0);
            a1 = _mm256_fmadd_ps(v1, x1, a1);
            c += 16;
        }
        while c + 8 <= cols {
            let x0 = _mm256_loadu_ps(x_ptr.add(c));
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(wr.add(c) as *const __m128i));
            a0 = _mm256_fmadd_ps(v0, x0, a0);
            c += 8;
        }
        let mut s = hsum256_ps(_mm256_add_ps(a0, a1));
        while c < cols {
            s += half::f16::from_bits(*wr.add(c)).to_f32() * *x.get_unchecked(c);
            c += 1;
        }
        out[r - row_start] = s;
        r += 1;
    }
}

/// 4-row unrolled F32 AVX2+FMA GEMV.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_f32_avx2_range(
    w: &[f32],
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    let mut r = row_start;
    let x_ptr = x.as_ptr();
    while r + 4 <= row_end {
        let w0 = w.as_ptr().add(r * cols);
        let w1 = w.as_ptr().add((r + 1) * cols);
        let w2 = w.as_ptr().add((r + 2) * cols);
        let w3 = w.as_ptr().add((r + 3) * cols);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 8 <= cols {
            let xv = _mm256_loadu_ps(x_ptr.add(c));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0.add(c)), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1.add(c)), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2.add(c)), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3.add(c)), xv, a3);
            c += 8;
        }
        let mut s0 = hsum256_ps(a0);
        let mut s1 = hsum256_ps(a1);
        let mut s2 = hsum256_ps(a2);
        let mut s3 = hsum256_ps(a3);
        while c < cols {
            let xv = *x.get_unchecked(c);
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
        out[r - row_start] = dot_f32_avx2(&w[r * cols..(r + 1) * cols], x);
        r += 1;
    }
}

/// Signed-signed 32-element INT8 dot product using AVX2 `sign + maddubs + madd`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_32_avx2(w_ptr: *const i8, x_ptr: *const i8) -> __m256 {
    let w = _mm256_loadu_si256(w_ptr as *const __m256i);
    let x = _mm256_loadu_si256(x_ptr as *const __m256i);
    // |w| as u8, sign(x) applied according to w (exact for w in [-127, 127], and our quantizer clamps to [-127, 127]).
    let aw = _mm256_sign_epi8(w, w);
    let sx = _mm256_sign_epi8(x, w);
    let p16 = _mm256_maddubs_epi16(aw, sx);
    let ones = _mm256_set1_epi16(1);
    let p32 = _mm256_madd_epi16(p16, ones);
    _mm256_cvtepi32_ps(p32)
}

/// 4-row unrolled Q8×Q8 AVX2+FMA GEMV.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_q8_avx2_range(
    w: &Q8Matrix,
    x_scales: &[f32],
    x_qs: &[i8],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    let bpr = w.blocks_per_row;
    let padded = bpr * Q8_BLOCK_SIZE;
    let xs_ptr = x_scales.as_ptr();
    let xq_ptr = x_qs.as_ptr();
    let mut r = row_start;

    while r + 4 <= row_end {
        let ws0 = w.scales.as_ptr().add(r * bpr);
        let ws1 = w.scales.as_ptr().add((r + 1) * bpr);
        let ws2 = w.scales.as_ptr().add((r + 2) * bpr);
        let ws3 = w.scales.as_ptr().add((r + 3) * bpr);
        let wq0 = w.qs.as_ptr().add(r * padded);
        let wq1 = w.qs.as_ptr().add((r + 1) * padded);
        let wq2 = w.qs.as_ptr().add((r + 2) * padded);
        let wq3 = w.qs.as_ptr().add((r + 3) * padded);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        for b in 0..bpr {
            let off = b * Q8_BLOCK_SIZE;
            let xs = *xs_ptr.add(b);
            let xq = xq_ptr.add(off);
            let sc0 = _mm256_set1_ps(*ws0.add(b) * xs);
            let sc1 = _mm256_set1_ps(*ws1.add(b) * xs);
            let sc2 = _mm256_set1_ps(*ws2.add(b) * xs);
            let sc3 = _mm256_set1_ps(*ws3.add(b) * xs);
            a0 = _mm256_fmadd_ps(dot_i8_32_avx2(wq0.add(off), xq), sc0, a0);
            a1 = _mm256_fmadd_ps(dot_i8_32_avx2(wq1.add(off), xq), sc1, a1);
            a2 = _mm256_fmadd_ps(dot_i8_32_avx2(wq2.add(off), xq), sc2, a2);
            a3 = _mm256_fmadd_ps(dot_i8_32_avx2(wq3.add(off), xq), sc3, a3);
        }
        let o = r - row_start;
        out[o] = hsum256_ps(a0);
        out[o + 1] = hsum256_ps(a1);
        out[o + 2] = hsum256_ps(a2);
        out[o + 3] = hsum256_ps(a3);
        r += 4;
    }
    while r < row_end {
        let ws = w.scales.as_ptr().add(r * bpr);
        let wq = w.qs.as_ptr().add(r * padded);
        let mut a = _mm256_setzero_ps();
        for b in 0..bpr {
            let off = b * Q8_BLOCK_SIZE;
            let sc = _mm256_set1_ps(*ws.add(b) * *xs_ptr.add(b));
            a = _mm256_fmadd_ps(dot_i8_32_avx2(wq.add(off), xq_ptr.add(off)), sc, a);
        }
        out[r - row_start] = hsum256_ps(a);
        r += 1;
    }
}

/// 4-row unrolled F16C GEMM (reuses each weight row load across up to 4 input tokens!).
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemm_f16_avx2_batch4(
    w: &[u16],
    cols: usize,
    x_rows: &[&[f32]], // len <= 4
    outs: &mut [&mut [f32]],
    row_start: usize,
    row_end: usize,
) {
    let nt = x_rows.len();
    debug_assert!(nt >= 1 && nt <= 4);
    for r in row_start..row_end {
        let wr = w.as_ptr().add(r * cols);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut c = 0usize;
        while c + 8 <= cols {
            let wv = _mm256_cvtph_ps(_mm_loadu_si128(wr.add(c) as *const __m128i));
            for t in 0..nt {
                let xv = _mm256_loadu_ps(x_rows[t].as_ptr().add(c));
                acc[t] = _mm256_fmadd_ps(wv, xv, acc[t]);
            }
            c += 8;
        }
        let mut sums = [0.0f32; 4];
        for t in 0..nt {
            sums[t] = hsum256_ps(acc[t]);
        }
        while c < cols {
            let wv = half::f16::from_bits(*wr.add(c)).to_f32();
            for t in 0..nt {
                sums[t] += wv * *x_rows[t].get_unchecked(c);
            }
            c += 1;
        }
        let o = r - row_start;
        for t in 0..nt {
            outs[t][o] = sums[t];
        }
    }
}

/// 4-token batched Q8×Q8 GEMM reusing each quantized weight load across up to 4 tokens.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_q8_avx2_batch4(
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
    for r in row_start..row_end {
        let ws = w.scales.as_ptr().add(r * bpr);
        let wq = w.qs.as_ptr().add(r * padded);
        let mut acc = [_mm256_setzero_ps(); 4];
        for b in 0..bpr {
            let off = b * Q8_BLOCK_SIZE;
            let wv = _mm256_loadu_si256(wq.add(off) as *const __m256i);
            let aw = _mm256_sign_epi8(wv, wv);
            let w_scale = *ws.add(b);
            let ones = _mm256_set1_epi16(1);
            for t in 0..nt {
                let xv = _mm256_loadu_si256(x_qs[t].as_ptr().add(off) as *const __m256i);
                let sx = _mm256_sign_epi8(xv, wv);
                let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                let sc = _mm256_set1_ps(w_scale * *x_scales[t].get_unchecked(b));
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), sc, acc[t]);
            }
        }
        let o = r - row_start;
        for t in 0..nt {
            outs[t][o] = hsum256_ps(acc[t]);
        }
    }
}

/// Fused AVX2 RMSNorm.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn rmsnorm_avx2(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        ss = _mm256_fmadd_ps(v, v, ss);
        i += 8;
    }
    let mut total = hsum256_ps(ss);
    while i < n {
        let v = *x.get_unchecked(i);
        total += v * v;
        i += 1;
    }
    let inv = 1.0f32 / (total / (n as f32) + eps).sqrt();
    let vinv = _mm256_set1_ps(inv);
    i = 0;
    while i + 8 <= n {
        let xv = _mm256_loadu_ps(x.as_ptr().add(i));
        let wv = _mm256_loadu_ps(w.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(_mm256_mul_ps(xv, vinv), wv));
        i += 8;
    }
    while i < n {
        out[i] = x[i] * inv * w[i];
        i += 1;
    }
}

/// Computes `sum(x_blk)` as i32 for each 32-element Q8 block (used to correct unsigned `u8 = w ^ 0x80` bias in AVX-512 VNNI).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn compute_block_sums_i32(x_qs: &[i8], bpr: usize, dst: &mut [i32]) {
    let ones16 = _mm256_set1_epi16(1);
    for b in 0..bpr {
        let v = _mm256_loadu_si256(x_qs.as_ptr().add(b * Q8_BLOCK_SIZE) as *const __m256i);
        // Sign-extend low/high 16 bytes -> 16-bit lanes, then sum pairs with madd.
        let lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v));
        let hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1));
        let s16 = _mm256_add_epi16(lo, hi);
        let s32 = _mm256_madd_epi16(s16, ones16);
        let sum4 = _mm_add_epi32(
            _mm256_castsi256_si128(s32),
            _mm256_extracti128_si256(s32, 1),
        );
        let sum2 = _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, 0x4E));
        let sum1 = _mm_add_epi32(sum2, _mm_shuffle_epi32(sum2, 0xB1));
        *dst.get_unchecked_mut(b) = _mm_cvtsi128_si32(sum1);
    }
}

/// Reduces a 256-bit `i32x8` vector into a scalar `i32`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_epi32(v: __m256i) -> i32 {
    let sum4 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    let sum2 = _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, 0x4E));
    let sum1 = _mm_add_epi32(sum2, _mm_shuffle_epi32(sum2, 0xB1));
    _mm_cvtsi128_si32(sum1)
}

/// 4-row unrolled AVX-512 VNNI (`vpdpbusd`) Q8×Q8 GEMV processing two 32-element blocks per instruction.
/// Uses exact unsigned-shifted weight trick: `sum((w + 128) * x) - 128 * sum(x) == sum(w * x)`.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn gemv_q8_avx512vnni_range(
    w: &Q8Matrix,
    x_scales: &[f32],
    x_qs: &[i8],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    let bpr = w.blocks_per_row;
    let padded = bpr * Q8_BLOCK_SIZE;
    let xs_ptr = x_scales.as_ptr();
    let xq_ptr = x_qs.as_ptr();

    // Small stack buffer for typical hidden/FFN dims (up to 8192 elems = 256 blocks), fallback heap if larger.
    let mut stack_sums = [0i32; 256];
    let mut heap_sums;
    let x_sums: &mut [i32] = if bpr <= 256 {
        &mut stack_sums[..bpr]
    } else {
        heap_sums = vec![0i32; bpr];
        &mut heap_sums
    };
    compute_block_sums_i32(x_qs, bpr, x_sums);
    let xsum_ptr = x_sums.as_ptr();
    let bias_xor = _mm512_set1_epi8(-128i8);
    let zero512 = _mm512_setzero_si512();
    let zero256 = _mm256_setzero_si256();
    let bias_xor256 = _mm256_set1_epi8(-128i8);

    let mut r = row_start;
    while r + 4 <= row_end {
        let ws0 = w.scales.as_ptr().add(r * bpr);
        let ws1 = w.scales.as_ptr().add((r + 1) * bpr);
        let ws2 = w.scales.as_ptr().add((r + 2) * bpr);
        let ws3 = w.scales.as_ptr().add((r + 3) * bpr);
        let wq0 = w.qs.as_ptr().add(r * padded);
        let wq1 = w.qs.as_ptr().add((r + 1) * padded);
        let wq2 = w.qs.as_ptr().add((r + 2) * padded);
        let wq3 = w.qs.as_ptr().add((r + 3) * padded);

        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;

        let mut b = 0usize;
        while b + 2 <= bpr {
            let off = b * Q8_BLOCK_SIZE;
            let xv = _mm512_loadu_si512(xq_ptr.add(off) as *const __m512i);
            let xs0 = *xs_ptr.add(b);
            let xs1 = *xs_ptr.add(b + 1);
            let c0 = *xsum_ptr.add(b) * 128;
            let c1 = *xsum_ptr.add(b + 1) * 128;

            macro_rules! pair_acc {
                ($wq:expr, $ws:expr, $s:expr) => {{
                    let wv = _mm512_xor_si512(
                        _mm512_loadu_si512($wq.add(off) as *const __m512i),
                        bias_xor,
                    );
                    let dp = _mm512_dpbusd_epi32(zero512, wv, xv);
                    let lo = _mm512_castsi512_si256(dp);
                    let hi = _mm512_extracti64x4_epi64(dp, 1);
                    $s += (hsum256_epi32(lo) - c0) as f32 * (*$ws.add(b) * xs0);
                    $s += (hsum256_epi32(hi) - c1) as f32 * (*$ws.add(b + 1) * xs1);
                }};
            }
            pair_acc!(wq0, ws0, s0);
            pair_acc!(wq1, ws1, s1);
            pair_acc!(wq2, ws2, s2);
            pair_acc!(wq3, ws3, s3);
            b += 2;
        }
        while b < bpr {
            let off = b * Q8_BLOCK_SIZE;
            let xv = _mm256_loadu_si256(xq_ptr.add(off) as *const __m256i);
            let xs = *xs_ptr.add(b);
            let corr = *xsum_ptr.add(b) * 128;
            macro_rules! one_acc {
                ($wq:expr, $ws:expr, $s:expr) => {{
                    let wv = _mm256_xor_si256(
                        _mm256_loadu_si256($wq.add(off) as *const __m256i),
                        bias_xor256,
                    );
                    let dp = _mm256_dpbusd_epi32(zero256, wv, xv);
                    $s += (hsum256_epi32(dp) - corr) as f32 * (*$ws.add(b) * xs);
                }};
            }
            one_acc!(wq0, ws0, s0);
            one_acc!(wq1, ws1, s1);
            one_acc!(wq2, ws2, s2);
            one_acc!(wq3, ws3, s3);
            b += 1;
        }
        let o = r - row_start;
        out[o] = s0;
        out[o + 1] = s1;
        out[o + 2] = s2;
        out[o + 3] = s3;
        r += 4;
    }
    while r < row_end {
        let ws = w.scales.as_ptr().add(r * bpr);
        let wq = w.qs.as_ptr().add(r * padded);
        let mut s = 0.0f32;
        let mut b = 0usize;
        while b + 2 <= bpr {
            let off = b * Q8_BLOCK_SIZE;
            let xv = _mm512_loadu_si512(xq_ptr.add(off) as *const __m512i);
            let wv = _mm512_xor_si512(
                _mm512_loadu_si512(wq.add(off) as *const __m512i),
                bias_xor,
            );
            let dp = _mm512_dpbusd_epi32(zero512, wv, xv);
            let lo = _mm512_castsi512_si256(dp);
            let hi = _mm512_extracti64x4_epi64(dp, 1);
            s += (hsum256_epi32(lo) - *xsum_ptr.add(b) * 128) as f32 * (*ws.add(b) * *xs_ptr.add(b));
            s += (hsum256_epi32(hi) - *xsum_ptr.add(b + 1) * 128) as f32 * (*ws.add(b + 1) * *xs_ptr.add(b + 1));
            b += 2;
        }
        while b < bpr {
            let off = b * Q8_BLOCK_SIZE;
            let xv = _mm256_loadu_si256(xq_ptr.add(off) as *const __m256i);
            let wv = _mm256_xor_si256(
                _mm256_loadu_si256(wq.add(off) as *const __m256i),
                bias_xor256,
            );
            let dp = _mm256_dpbusd_epi32(zero256, wv, xv);
            s += (hsum256_epi32(dp) - *xsum_ptr.add(b) * 128) as f32 * (*ws.add(b) * *xs_ptr.add(b));
            b += 1;
        }
        out[r - row_start] = s;
        r += 1;
    }
}

/// 4-token batched Q8×Q8 AVX-512 VNNI GEMM reusing each quantized weight load across up to 4 tokens.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn gemm_q8_avx512vnni_batch4(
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
    let mut x_sums = vec![0i32; nt * bpr];
    for t in 0..nt {
        compute_block_sums_i32(x_qs[t], bpr, &mut x_sums[t * bpr..(t + 1) * bpr]);
    }
    let bias_xor = _mm512_set1_epi8(-128i8);
    let zero512 = _mm512_setzero_si512();
    let zero256 = _mm256_setzero_si256();
    let bias_xor256 = _mm256_set1_epi8(-128i8);

    for r in row_start..row_end {
        let ws = w.scales.as_ptr().add(r * bpr);
        let wq = w.qs.as_ptr().add(r * padded);
        let mut sums = [0.0f32; 4];
        let mut b = 0usize;
        while b + 2 <= bpr {
            let off = b * Q8_BLOCK_SIZE;
            let wv = _mm512_xor_si512(
                _mm512_loadu_si512(wq.add(off) as *const __m512i),
                bias_xor,
            );
            let ws0 = *ws.add(b);
            let ws1 = *ws.add(b + 1);
            for t in 0..nt {
                let xv = _mm512_loadu_si512(x_qs[t].as_ptr().add(off) as *const __m512i);
                let dp = _mm512_dpbusd_epi32(zero512, wv, xv);
                let lo = _mm512_castsi512_si256(dp);
                let hi = _mm512_extracti64x4_epi64(dp, 1);
                let c0 = *x_sums.get_unchecked(t * bpr + b) * 128;
                let c1 = *x_sums.get_unchecked(t * bpr + b + 1) * 128;
                sums[t] += (hsum256_epi32(lo) - c0) as f32 * (ws0 * *x_scales[t].get_unchecked(b));
                sums[t] += (hsum256_epi32(hi) - c1) as f32 * (ws1 * *x_scales[t].get_unchecked(b + 1));
            }
            b += 2;
        }
        while b < bpr {
            let off = b * Q8_BLOCK_SIZE;
            let wv = _mm256_xor_si256(
                _mm256_loadu_si256(wq.add(off) as *const __m256i),
                bias_xor256,
            );
            let ws0 = *ws.add(b);
            for t in 0..nt {
                let xv = _mm256_loadu_si256(x_qs[t].as_ptr().add(off) as *const __m256i);
                let dp = _mm256_dpbusd_epi32(zero256, wv, xv);
                let c0 = *x_sums.get_unchecked(t * bpr + b) * 128;
                sums[t] += (hsum256_epi32(dp) - c0) as f32 * (ws0 * *x_scales[t].get_unchecked(b));
            }
            b += 1;
        }
        let o = r - row_start;
        for t in 0..nt {
            outs[t][o] = sums[t];
        }
    }
}
