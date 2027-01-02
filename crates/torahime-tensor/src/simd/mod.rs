pub mod scalar;

#[cfg(target_arch = "x86_64")]
pub mod x86;

#[cfg(target_arch = "aarch64")]
pub mod aarch64;

use std::sync::OnceLock;

use half::f16;

use crate::gguf::{dequant_q3k_block, dequant_q4k_block, dequant_q5k_block, dequant_q6k_block, GgmlType};
use crate::pool::ThreadPool;
use crate::quant::{
    quantize_row_q8_0, quantize_row_q8_k, BlockQ8K, PackedWeight, Q8Matrix, Q8_BLOCK_SIZE, QK_K,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdCaps {
    X86Avx512Vnni,
    X86Avx2FmaF16c,
    Aarch64DotProd,
    Aarch64Neon,
    Scalar,
}

impl SimdCaps {
    pub fn detect() -> Self {
        static CAPS: OnceLock<SimdCaps> = OnceLock::new();
        *CAPS.get_or_init(|| {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("fma")
                    && is_x86_feature_detected!("f16c")
                {
                    if is_x86_feature_detected!("avx512f")
                        && is_x86_feature_detected!("avx512bw")
                        && is_x86_feature_detected!("avx512vl")
                        && is_x86_feature_detected!("avx512vnni")
                    {
                        return SimdCaps::X86Avx512Vnni;
                    }
                    return SimdCaps::X86Avx2FmaF16c;
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    return SimdCaps::Aarch64DotProd;
                }
                return SimdCaps::Aarch64Neon;
            }
            #[cfg(not(target_arch = "aarch64"))]
            SimdCaps::Scalar
        })
    }
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    match SimdCaps::detect() {
        #[cfg(target_arch = "x86_64")]
        SimdCaps::X86Avx512Vnni | SimdCaps::X86Avx2FmaF16c => unsafe { x86::dot_f32_avx2(a, b) },
        #[cfg(target_arch = "aarch64")]
        SimdCaps::Aarch64DotProd | SimdCaps::Aarch64Neon => unsafe { aarch64::dot_f32_neon(a, b) },
        _ => scalar::dot_f32(a, b),
    }
}

#[inline]
fn is_kquant_supported(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q3K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
}

#[inline]
fn dispatch_ggml_q8k_range(
    ty: GgmlType,
    data: &[u8],
    row_bytes: usize,
    x_q8k: &[BlockQ8K],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
    caps: SimdCaps,
) {
    match caps {
        #[cfg(target_arch = "x86_64")]
        SimdCaps::X86Avx512Vnni | SimdCaps::X86Avx2FmaF16c => unsafe {
            match ty {
                GgmlType::Q3K => x86::gemv_q3k_q8k_avx2_range(data, row_bytes, x_q8k, out, row_start, row_end),
                GgmlType::Q4K => x86::gemv_q4k_q8k_avx2_range(data, row_bytes, x_q8k, out, row_start, row_end),
                GgmlType::Q5K => x86::gemv_q5k_q8k_avx2_range(data, row_bytes, x_q8k, out, row_start, row_end),
                GgmlType::Q6K => x86::gemv_q6k_q8k_avx2_range(data, row_bytes, x_q8k, out, row_start, row_end),
                _ => unreachable!(),
            }
        },
        #[cfg(target_arch = "aarch64")]
        SimdCaps::Aarch64DotProd => unsafe {
            match ty {
                GgmlType::Q3K => aarch64::gemv_q3k_q8k_dotprod_range(data, row_bytes, x_q8k, out, row_start, row_end),
                GgmlType::Q4K => aarch64::gemv_q4k_q8k_dotprod_range(data, row_bytes, x_q8k, out, row_start, row_end),
                GgmlType::Q5K => aarch64::gemv_q5k_q8k_dotprod_range(data, row_bytes, x_q8k, out, row_start, row_end),
                GgmlType::Q6K => aarch64::gemv_q6k_q8k_dotprod_range(data, row_bytes, x_q8k, out, row_start, row_end),
                _ => unreachable!(),
            }
        },
        #[cfg(target_arch = "aarch64")]
        SimdCaps::Aarch64Neon => unsafe {
            aarch64::gemv_ggml_q8k_neon_range(ty, data, row_bytes, x_q8k, out, row_start, row_end);
        },
        _ => scalar::gemv_ggml_q8k_range(ty, data, row_bytes, x_q8k, out, row_start, row_end),
    }
}

#[inline]
fn dispatch_ggml_q8k_batch4(
    ty: GgmlType,
    data: &[u8],
    row_bytes: usize,
    xs_q8k: &[&[BlockQ8K]],
    outs: &mut [&mut [f32]],
    row_start: usize,
    row_end: usize,
    caps: SimdCaps,
) {
    match caps {
        #[cfg(target_arch = "x86_64")]
        SimdCaps::X86Avx512Vnni | SimdCaps::X86Avx2FmaF16c => unsafe {
            match ty {
                GgmlType::Q3K => x86::gemm_q3k_q8k_avx2_batch4(data, row_bytes, xs_q8k, outs, row_start, row_end),
                GgmlType::Q4K => x86::gemm_q4k_q8k_avx2_batch4(data, row_bytes, xs_q8k, outs, row_start, row_end),
                GgmlType::Q5K => x86::gemm_q5k_q8k_avx2_batch4(data, row_bytes, xs_q8k, outs, row_start, row_end),
                GgmlType::Q6K => x86::gemm_q6k_q8k_avx2_batch4(data, row_bytes, xs_q8k, outs, row_start, row_end),
                _ => unreachable!(),
            }
        },
        #[cfg(target_arch = "aarch64")]
        SimdCaps::Aarch64DotProd => unsafe {
            match ty {
                GgmlType::Q3K => aarch64::gemm_q3k_q8k_dotprod_batch4(data, row_bytes, xs_q8k, outs, row_start, row_end),
                GgmlType::Q4K => aarch64::gemm_q4k_q8k_dotprod_batch4(data, row_bytes, xs_q8k, outs, row_start, row_end),
                GgmlType::Q5K => aarch64::gemm_q5k_q8k_dotprod_batch4(data, row_bytes, xs_q8k, outs, row_start, row_end),
                GgmlType::Q6K => aarch64::gemm_q6k_q8k_dotprod_batch4(data, row_bytes, xs_q8k, outs, row_start, row_end),
                _ => unreachable!(),
            }
        },
        #[cfg(target_arch = "aarch64")]
        SimdCaps::Aarch64Neon => unsafe {
            aarch64::gemm_ggml_q8k_neon_batch4(ty, data, row_bytes, xs_q8k, outs, row_start, row_end);
        },
        _ => scalar::gemm_ggml_q8k_batch4(ty, data, row_bytes, xs_q8k, outs, row_start, row_end),
    }
}

/// Dispatches `out = W * x` for a single row range `[row_start, row_end)` writing into `out[0..len]`.
pub fn gemv_range(
    w: &PackedWeight,
    x: &[f32],
    x_q8: Option<(&[f32], &[i8])>,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    gemv_range_with_q8k(w, x, x_q8, None, out, row_start, row_end);
}

pub fn gemv_range_with_q8k(
    w: &PackedWeight,
    x: &[f32],
    x_q8: Option<(&[f32], &[i8])>,
    x_q8k: Option<&[BlockQ8K]>,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    let caps = SimdCaps::detect();
    match w {
        PackedWeight::F32 { cols, data, .. } => match caps {
            #[cfg(target_arch = "x86_64")]
            SimdCaps::X86Avx512Vnni | SimdCaps::X86Avx2FmaF16c => unsafe {
                x86::gemv_f32_avx2_range(data, *cols, x, out, row_start, row_end)
            },
            #[cfg(target_arch = "aarch64")]
            SimdCaps::Aarch64DotProd | SimdCaps::Aarch64Neon => unsafe {
                aarch64::gemv_f32_neon_range(data, *cols, x, out, row_start, row_end)
            },
            _ => scalar::gemv_f32_range(data, *cols, x, out, row_start, row_end),
        },
        PackedWeight::F16 { cols, data, .. } => match caps {
            #[cfg(target_arch = "x86_64")]
            SimdCaps::X86Avx512Vnni | SimdCaps::X86Avx2FmaF16c => unsafe {
                x86::gemv_f16_avx2_range(data, *cols, x, out, row_start, row_end)
            },
            #[cfg(target_arch = "aarch64")]
            SimdCaps::Aarch64DotProd | SimdCaps::Aarch64Neon => unsafe {
                aarch64::gemv_f16_neon_range(data, *cols, x, out, row_start, row_end)
            },
            _ => scalar::gemv_f16_range(data, *cols, x, out, row_start, row_end),
        },
        PackedWeight::Q8(m) => {
            if let Some((xs, xq)) = x_q8 {
                dispatch_q8_range(m, xs, xq, out, row_start, row_end, caps);
            } else {
                let mut xs = vec![0.0f32; m.blocks_per_row];
                let mut xq = vec![0i8; m.blocks_per_row * Q8_BLOCK_SIZE];
                quantize_row_q8_0(x, &mut xs, &mut xq);
                dispatch_q8_range(m, &xs, &xq, out, row_start, row_end, caps);
            }
        }
        PackedWeight::GgmlRaw {
            cols,
            ggml_type,
            row_bytes,
            data,
            ..
        } => {
            if is_kquant_supported(*ggml_type) && (*cols % QK_K == 0) {
                if let Some(q8k) = x_q8k {
                    dispatch_ggml_q8k_range(*ggml_type, data, *row_bytes, q8k, out, row_start, row_end, caps);
                } else {
                    let nb = *cols / QK_K;
                    let mut tmp = vec![BlockQ8K::default(); nb];
                    quantize_row_q8_k(x, &mut tmp);
                    dispatch_ggml_q8k_range(*ggml_type, data, *row_bytes, &tmp, out, row_start, row_end, caps);
                }
                return;
            }
            let mut row_buf = vec![0.0f32; *cols];
            for r in row_start..row_end {
                let src = &data[r * *row_bytes..(r + 1) * *row_bytes];
                match ggml_type {
                    GgmlType::Q4_0 => {
                        for (dst, blk) in row_buf.chunks_exact_mut(32).zip(src.chunks_exact(18)) {
                            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                            for i in 0..16 {
                                let q = blk[2 + i];
                                dst[i] = ((q & 0x0F) as i32 - 8) as f32 * d;
                                dst[i + 16] = ((q >> 4) as i32 - 8) as f32 * d;
                            }
                        }
                    }
                    GgmlType::Q3K => {
                        for (dst, blk) in row_buf.chunks_exact_mut(256).zip(src.chunks_exact(110)) {
                            dequant_q3k_block(blk, dst);
                        }
                    }
                    GgmlType::Q4K => {
                        for (dst, blk) in row_buf.chunks_exact_mut(256).zip(src.chunks_exact(144)) {
                            dequant_q4k_block(blk, dst);
                        }
                    }
                    GgmlType::Q5K => {
                        for (dst, blk) in row_buf.chunks_exact_mut(256).zip(src.chunks_exact(176)) {
                            dequant_q5k_block(blk, dst);
                        }
                    }
                    GgmlType::Q6K => {
                        for (dst, blk) in row_buf.chunks_exact_mut(256).zip(src.chunks_exact(210)) {
                            dequant_q6k_block(blk, dst);
                        }
                    }
                    _ => unreachable!(),
                }
                out[r - row_start] = dot_f32(&row_buf, x);
            }
        }
    }
}

#[inline]
fn dispatch_q8_range(
    m: &Q8Matrix,
    xs: &[f32],
    xq: &[i8],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
    caps: SimdCaps,
) {
    match caps {
        #[cfg(target_arch = "x86_64")]
        SimdCaps::X86Avx512Vnni => unsafe {
            x86::gemv_q8_avx512vnni_range(m, xs, xq, out, row_start, row_end)
        },
        #[cfg(target_arch = "x86_64")]
        SimdCaps::X86Avx2FmaF16c => unsafe {
            x86::gemv_q8_avx2_range(m, xs, xq, out, row_start, row_end)
        },
        #[cfg(target_arch = "aarch64")]
        SimdCaps::Aarch64DotProd => unsafe {
            aarch64::gemv_q8_dotprod_range(m, xs, xq, out, row_start, row_end)
        },
        #[cfg(target_arch = "aarch64")]
        SimdCaps::Aarch64Neon => unsafe {
            aarch64::gemv_q8_neon_range(m, xs, xq, out, row_start, row_end)
        },
        _ => scalar::gemv_q8_range(m, xs, xq, out, row_start, row_end),
    }
}

/// Parallel `out = W * x` using `pool` when row count justifies synchronization.
pub fn gemv(w: &PackedWeight, x: &[f32], out: &mut [f32], pool: Option<&ThreadPool>) {
    let rows = w.rows();
    debug_assert_eq!(out.len(), rows);
    debug_assert_eq!(x.len(), w.cols());

    match w {
        PackedWeight::Q8(m) => {
            let mut xs_buf = vec![0.0f32; m.blocks_per_row];
            let mut xq_buf = vec![0i8; m.blocks_per_row * Q8_BLOCK_SIZE];
            quantize_row_q8_0(x, &mut xs_buf, &mut xq_buf);
            gemv_with_q8(w, x, Some((xs_buf.as_slice(), xq_buf.as_slice())), out, pool);
        }
        PackedWeight::GgmlRaw { cols, ggml_type, .. }
            if is_kquant_supported(*ggml_type) && (*cols % QK_K == 0) =>
        {
            let mut q8k = vec![BlockQ8K::default(); *cols / QK_K];
            quantize_row_q8_k(x, &mut q8k);
            gemv_with_q8k(w, x, &q8k, out, pool);
        }
        _ => {
            gemv_with_q8(w, x, None, out, pool);
        }
    }
}

/// Parallel `out = W * x` reusing a pre-quantized input vector across projections sharing `x`
/// (huge win in RWKV-7 Q/K/V and Transformer QKV/Gate/Up!).
pub fn gemv_with_q8(
    w: &PackedWeight,
    x: &[f32],
    x_q8: Option<(&[f32], &[i8])>,
    out: &mut [f32],
    pool: Option<&ThreadPool>,
) {
    let rows = w.rows();
    let work = rows * w.cols();
    let min_rows = 256;
    if let Some(p) = pool {
        if p.num_threads() > 1 && rows >= min_rows && work >= 128 * 1024 {
            let out_ptr = out.as_mut_ptr() as usize;
            p.parallel_for(rows, min_rows, |rs, re| {
                // SAFETY: disjoint `[rs..re)` row slices partition `out`.
                let slice = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(rs), re - rs) };
                gemv_range(w, x, x_q8, slice, rs, re);
            });
            return;
        }
    }
    gemv_range(w, x, x_q8, out, 0, rows);
}

/// Parallel `out = W * x` reusing a pre-quantized `Q8_K` activation superblock buffer.
pub fn gemv_with_q8k(
    w: &PackedWeight,
    x: &[f32],
    x_q8k: &[BlockQ8K],
    out: &mut [f32],
    pool: Option<&ThreadPool>,
) {
    let rows = w.rows();
    let work = rows * w.cols();
    let min_rows = 256;
    if let Some(p) = pool {
        if p.num_threads() > 1 && rows >= min_rows && work >= 128 * 1024 {
            let out_ptr = out.as_mut_ptr() as usize;
            p.parallel_for(rows, min_rows, |rs, re| {
                // SAFETY: disjoint `[rs..re)` row slices partition `out`.
                let slice = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(rs), re - rs) };
                gemv_range_with_q8k(w, x, None, Some(x_q8k), slice, rs, re);
            });
            return;
        }
    }
    gemv_range_with_q8k(w, x, None, Some(x_q8k), out, 0, rows);
}

/// Batched matrix multiply `outs[t] = W * xs[t]` reusing weight loads in groups of 4 tokens.
pub fn gemm_batch(
    w: &PackedWeight,
    xs: &[&[f32]],
    outs: &mut [&mut [f32]],
    pool: Option<&ThreadPool>,
) {
    let nt = xs.len();
    if nt == 0 {
        return;
    }
    if nt == 1 {
        gemv(w, xs[0], outs[0], pool);
        return;
    }
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
    let rows = w.rows();
    let caps = SimdCaps::detect();
    let mut base = 0usize;
    while base < nt {
        let take = (nt - base).min(4);
        let x_grp = &xs[base..base + take];
        match (w, caps) {
            #[cfg(target_arch = "x86_64")]
            (PackedWeight::F16 { cols, data, .. }, SimdCaps::X86Avx512Vnni | SimdCaps::X86Avx2FmaF16c) => {
                let mut out_ptrs = [0usize; 4];
                for t in 0..take {
                    out_ptrs[t] = outs[base + t].as_mut_ptr() as usize;
                }
                let run_chunk = |rs: usize, re: usize| {
                    unsafe {
                        // SAFETY: disjoint row slices `[rs..re)` per output token.
                        let mut refs: Vec<&mut [f32]> = (0..take)
                            .map(|t| std::slice::from_raw_parts_mut((out_ptrs[t] as *mut f32).add(rs), re - rs))
                            .collect();
                        x86::gemm_f16_avx2_batch4(data, *cols, x_grp, &mut refs, rs, re);
                    }
                };
                if let Some(p) = pool {
                    if p.num_threads() > 1 && rows >= 256 && rows * *cols >= 64 * 1024 {
                        p.parallel_for(rows, 256, run_chunk);
                    } else {
                        run_chunk(0, rows);
                    }
                } else {
                    run_chunk(0, rows);
                }
            }
            #[cfg(target_arch = "x86_64")]
            (PackedWeight::Q8(m), SimdCaps::X86Avx512Vnni | SimdCaps::X86Avx2FmaF16c) => {
                let bpr = m.blocks_per_row;
                let padded = bpr * Q8_BLOCK_SIZE;
                let mut xs_q: Vec<Vec<f32>> = vec![vec![0.0f32; bpr]; take];
                let mut xq_q: Vec<Vec<i8>> = vec![vec![0i8; padded]; take];
                for t in 0..take {
                    quantize_row_q8_0(x_grp[t], &mut xs_q[t], &mut xq_q[t]);
                }
                let xs_refs: Vec<&[f32]> = xs_q.iter().map(|v| v.as_slice()).collect();
                let xq_refs: Vec<&[i8]> = xq_q.iter().map(|v| v.as_slice()).collect();
                let mut out_ptrs = [0usize; 4];
                for t in 0..take {
                    out_ptrs[t] = outs[base + t].as_mut_ptr() as usize;
                }
                let use_vnni = caps == SimdCaps::X86Avx512Vnni;
                let run_chunk = |rs: usize, re: usize| unsafe {
                    let mut refs: Vec<&mut [f32]> = (0..take)
                        .map(|t| std::slice::from_raw_parts_mut((out_ptrs[t] as *mut f32).add(rs), re - rs))
                        .collect();
                    if use_vnni {
                        x86::gemm_q8_avx512vnni_batch4(m, &xs_refs, &xq_refs, &mut refs, rs, re);
                    } else {
                        x86::gemm_q8_avx2_batch4(m, &xs_refs, &xq_refs, &mut refs, rs, re);
                    }
                };
                if let Some(p) = pool {
                    if p.num_threads() > 1 && rows >= 256 && rows * m.cols >= 64 * 1024 {
                        p.parallel_for(rows, 256, run_chunk);
                    } else {
                        run_chunk(0, rows);
                    }
                } else {
                    run_chunk(0, rows);
                }
            }
            #[cfg(target_arch = "aarch64")]
            (PackedWeight::Q8(m), SimdCaps::Aarch64DotProd) => {
                let bpr = m.blocks_per_row;
                let padded = bpr * Q8_BLOCK_SIZE;
                let mut xs_q: Vec<Vec<f32>> = vec![vec![0.0f32; bpr]; take];
                let mut xq_q: Vec<Vec<i8>> = vec![vec![0i8; padded]; take];
                for t in 0..take {
                    quantize_row_q8_0(x_grp[t], &mut xs_q[t], &mut xq_q[t]);
                }
                let xs_refs: Vec<&[f32]> = xs_q.iter().map(|v| v.as_slice()).collect();
                let xq_refs: Vec<&[i8]> = xq_q.iter().map(|v| v.as_slice()).collect();
                let mut out_ptrs = [0usize; 4];
                for t in 0..take {
                    out_ptrs[t] = outs[base + t].as_mut_ptr() as usize;
                }
                let run_chunk = |rs: usize, re: usize| unsafe {
                    let mut refs: Vec<&mut [f32]> = (0..take)
                        .map(|t| std::slice::from_raw_parts_mut((out_ptrs[t] as *mut f32).add(rs), re - rs))
                        .collect();
                    aarch64::gemm_q8_dotprod_batch4(m, &xs_refs, &xq_refs, &mut refs, rs, re);
                };
                if let Some(p) = pool {
                    if p.num_threads() > 1 && rows >= 256 && rows * m.cols >= 64 * 1024 {
                        p.parallel_for(rows, 256, run_chunk);
                    } else {
                        run_chunk(0, rows);
                    }
                } else {
                    run_chunk(0, rows);
                }
            }
            (
                PackedWeight::GgmlRaw {
                    cols,
                    ggml_type,
                    row_bytes,
                    data,
                    ..
                },
                _,
            ) if is_kquant_supported(*ggml_type) && (*cols % QK_K == 0) => {
                let nb = *cols / QK_K;
                let mut xs_q8k: Vec<Vec<BlockQ8K>> = vec![vec![BlockQ8K::default(); nb]; take];
                for t in 0..take {
                    quantize_row_q8_k(x_grp[t], &mut xs_q8k[t]);
                }
                let q8k_refs: Vec<&[BlockQ8K]> = xs_q8k.iter().map(|v| v.as_slice()).collect();
                let mut out_ptrs = [0usize; 4];
                for t in 0..take {
                    out_ptrs[t] = outs[base + t].as_mut_ptr() as usize;
                }
                let run_chunk = |rs: usize, re: usize| unsafe {
                    let mut refs: Vec<&mut [f32]> = (0..take)
                        .map(|t| std::slice::from_raw_parts_mut((out_ptrs[t] as *mut f32).add(rs), re - rs))
                        .collect();
                    dispatch_ggml_q8k_batch4(*ggml_type, data, *row_bytes, &q8k_refs, &mut refs, rs, re, caps);
                };
                if let Some(p) = pool {
                    if p.num_threads() > 1 && rows >= 256 && rows * *cols >= 64 * 1024 {
                        p.parallel_for(rows, 256, run_chunk);
                    } else {
                        run_chunk(0, rows);
                    }
                } else {
                    run_chunk(0, rows);
                }
            }
            _ => {
                for t in 0..take {
                    gemv(w, x_grp[t], outs[base + t], pool);
                }
            }
        }
        base += take;
    }
}

pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    match SimdCaps::detect() {
        #[cfg(target_arch = "x86_64")]
        SimdCaps::X86Avx512Vnni | SimdCaps::X86Avx2FmaF16c => unsafe { x86::rmsnorm_avx2(x, w, eps, out) },
        #[cfg(target_arch = "aarch64")]
        SimdCaps::Aarch64DotProd | SimdCaps::Aarch64Neon => unsafe { aarch64::rmsnorm_neon(x, w, eps, out) },
        _ => scalar::rmsnorm(x, w, eps, out),
    }
}

pub fn layernorm(x: &[f32], w: &[f32], b: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { aarch64::layernorm_neon(x, w, b, eps, out) };
        return;
    }
    #[allow(unreachable_code)]
    scalar::layernorm(x, w, b, eps, out);
}

pub fn groupnorm(x: &[f32], groups: usize, w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { aarch64::groupnorm_neon(x, groups, w, b, eps, out) };
        return;
    }
    #[allow(unreachable_code)]
    scalar::groupnorm(x, groups, w, b, eps, out);
}

pub fn relu_sq_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { aarch64::relu_sq_inplace_neon(x) };
        return;
    }
    #[allow(unreachable_code)]
    scalar::relu_sq_inplace(x);
}

pub use scalar::{gelu_erf, logsumexp, rope_neox_inplace, silu, silu_mul_inplace, softmax_inplace};
