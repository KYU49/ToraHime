pub mod arena;
pub mod gguf;
pub mod pool;
pub mod quant;
pub mod safetensors;
pub mod simd;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum TensorError {
    #[error("I/O error on {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("format error: {0}")]
    Format(String),
    #[error("unsupported dtype: {0}")]
    UnsupportedDType(String),
    #[error("missing tensor: {0}")]
    MissingTensor(String),
}

pub use arena::ScratchArena;
pub use gguf::{GgmlType, GgufFile, GgufTensorMeta, GgufValue};
pub use pool::ThreadPool;
pub use quant::{quantize_row_q8_0, PackedWeight, Q8Matrix, Q8_BLOCK_SIZE};
pub use safetensors::{encode_safetensors, DType, SafetensorMeta, SafetensorsFile};
pub use simd::{
    dot_f32, gelu_erf, gemm_batch, gemv, gemv_with_q8, groupnorm, layernorm, logsumexp,
    relu_sq_inplace, rmsnorm, rope_neox_inplace, silu, silu_mul_inplace, softmax_inplace, SimdCaps,
};

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};

    fn pseudo_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn test_simd_gemv_f32_and_f16_parity() {
        let rows = 131;
        let cols = 77;
        let w_f32 = pseudo_vec(rows * cols, 42);
        let x = pseudo_vec(cols, 99);

        let mut out_scalar = vec![0.0f32; rows];
        simd::scalar::gemv_f32_range(&w_f32, cols, &x, &mut out_scalar, 0, rows);

        let wf = PackedWeight::F32 {
            rows,
            cols,
            data: w_f32.clone(),
        };
        let mut out_simd = vec![0.0f32; rows];
        gemv(&wf, &x, &mut out_simd, None);
        for (a, b) in out_scalar.iter().zip(out_simd.iter()) {
            assert!((a - b).abs() < 1e-4, "f32 mismatch: {a} vs {b}");
        }

        let w_f16: Vec<u16> = w_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let mut out_f16_ref = vec![0.0f32; rows];
        simd::scalar::gemv_f16_range(&w_f16, cols, &x, &mut out_f16_ref, 0, rows);

        let wh = PackedWeight::F16 {
            rows,
            cols,
            data: w_f16,
        };
        let mut out_f16_simd = vec![0.0f32; rows];
        gemv(&wh, &x, &mut out_f16_simd, None);
        for (a, b) in out_f16_ref.iter().zip(out_f16_simd.iter()) {
            assert!((a - b).abs() < 1e-4, "f16 mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn test_q8_quant_and_simd_parity() {
        let rows = 129;
        let cols = 192;
        let w_f32 = pseudo_vec(rows * cols, 7);
        let x = pseudo_vec(cols, 13);

        let m = Q8Matrix::from_f32_row_major(rows, cols, &w_f32);
        let mut xs = vec![0.0f32; m.blocks_per_row];
        let mut xq = vec![0i8; m.blocks_per_row * Q8_BLOCK_SIZE];
        quantize_row_q8_0(&x, &mut xs, &mut xq);

        let mut out_ref = vec![0.0f32; rows];
        simd::scalar::gemv_q8_range(&m, &xs, &xq, &mut out_ref, 0, rows);

        let mut out_simd = vec![0.0f32; rows];
        let pool = ThreadPool::new(2);
        gemv_with_q8(&PackedWeight::Q8(m), &x, Some((&xs, &xq)), &mut out_simd, Some(&pool));

        for (a, b) in out_ref.iter().zip(out_simd.iter()) {
            assert!((a - b).abs() < 1e-4, "q8 simd vs scalar mismatch: {a} vs {b}");
        }

        let mut out_f32 = vec![0.0f32; rows];
        simd::scalar::gemv_f32_range(&w_f32, cols, &x, &mut out_f32, 0, rows);
        let max_err = out_f32
            .iter()
            .zip(out_simd.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.25, "q8 accuracy error too large: {max_err}");
    }

    #[test]
    fn test_gemm_batch_matches_gemv() {
        let rows = 64;
        let cols = 128;
        let w_f32 = pseudo_vec(rows * cols, 123);
        let w_f16: Vec<u16> = w_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let w = PackedWeight::F16 {
            rows,
            cols,
            data: w_f16,
        };
        let x0 = pseudo_vec(cols, 1);
        let x1 = pseudo_vec(cols, 2);
        let x2 = pseudo_vec(cols, 3);
        let xs = [x0.as_slice(), x1.as_slice(), x2.as_slice()];
        let mut o0 = vec![0.0f32; rows];
        let mut o1 = vec![0.0f32; rows];
        let mut o2 = vec![0.0f32; rows];
        let mut outs: Vec<&mut [f32]> = vec![&mut o0, &mut o1, &mut o2];
        gemm_batch(&w, &xs, &mut outs, None);

        for (t, x) in xs.iter().enumerate() {
            let mut ref_o = vec![0.0f32; rows];
            gemv(&w, x, &mut ref_o, None);
            for (a, b) in outs[t].iter().zip(ref_o.iter()) {
                assert!((a - b).abs() < 1e-4, "gemm mismatch t={t}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn test_rmsnorm_and_safetensors_roundtrip() {
        let x = pseudo_vec(64, 55);
        let w = pseudo_vec(64, 66);
        let mut o_ref = vec![0.0f32; 64];
        let mut o_simd = vec![0.0f32; 64];
        simd::scalar::rmsnorm(&x, &w, 1e-5, &mut o_ref);
        rmsnorm(&x, &w, 1e-5, &mut o_simd);
        for (a, b) in o_ref.iter().zip(o_simd.iter()) {
            assert!((a - b).abs() < 1e-5);
        }

        let bf_bytes: Vec<u8> = x.iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect();
        let blob = encode_safetensors(&[("test.w", DType::BF16, &[8, 8], &bf_bytes)]);
        let tmp = std::env::temp_dir().join("torahime_test.safetensors");
        std::fs::write(&tmp, blob).unwrap();
        let st = SafetensorsFile::open(&tmp).unwrap();
        let (shape, decoded) = st.read_f32_vec("test.w").unwrap();
        assert_eq!(shape, vec![8, 8]);
        for (a, b) in x.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 0.02);
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_arena_alignment() {
        let mut arena = ScratchArena::with_capacity_bytes(1024);
        let a = arena.alloc_f32(13);
        assert_eq!(a.as_ptr() as usize % 64, 0);
        let b = arena.alloc_f32(17);
        assert_eq!(b.as_ptr() as usize % 64, 0);
        arena.reset();
        assert_eq!(arena.bytes_used(), 0);
    }

    #[test]
    fn test_q8_odd_blocks_and_batch4_parity() {
        for &cols in &[32usize, 96, 160, 224] {
            let rows = 37;
            let w_f32 = pseudo_vec(rows * cols, 313 + cols as u64);
            let m = Q8Matrix::from_f32_row_major(rows, cols, &w_f32);
            let w = PackedWeight::Q8(m.clone());
            let xs_v: Vec<Vec<f32>> = (0..4)
                .map(|t| pseudo_vec(cols, 500 + t as u64 + cols as u64))
                .collect();
            let xs: Vec<&[f32]> = xs_v.iter().map(|v| v.as_slice()).collect();
            let mut o0 = vec![0.0f32; rows];
            let mut o1 = vec![0.0f32; rows];
            let mut o2 = vec![0.0f32; rows];
            let mut o3 = vec![0.0f32; rows];
            let mut outs: Vec<&mut [f32]> = vec![&mut o0, &mut o1, &mut o2, &mut o3];
            gemm_batch(&w, &xs, &mut outs, None);

            for t in 0..4 {
                let mut xs_s = vec![0.0f32; m.blocks_per_row];
                let mut xs_q = vec![0i8; m.blocks_per_row * Q8_BLOCK_SIZE];
                quantize_row_q8_0(xs[t], &mut xs_s, &mut xs_q);
                let mut ref_o = vec![0.0f32; rows];
                simd::scalar::gemv_q8_range(&m, &xs_s, &xs_q, &mut ref_o, 0, rows);
                let mut gemv_o = vec![0.0f32; rows];
                gemv_with_q8(&w, xs[t], Some((&xs_s, &xs_q)), &mut gemv_o, None);
                for r in 0..rows {
                    assert!(
                        (ref_o[r] - gemv_o[r]).abs() < 1e-3,
                        "gemv q8 mismatch cols={cols} t={t} r={r}: {} vs {}",
                        ref_o[r],
                        gemv_o[r]
                    );
                    assert!(
                        (ref_o[r] - outs[t][r]).abs() < 1e-3,
                        "gemm q8 mismatch cols={cols} t={t} r={r}: {} vs {}",
                        ref_o[r],
                        outs[t][r]
                    );
                }
            }
        }
    }

    #[test]
    fn test_thread_pool_stress() {
        let pool = ThreadPool::new(4);
        let mut buf = vec![0usize; 512];
        for iter in 0..1000usize {
            let ptr = buf.as_mut_ptr() as usize;
            pool.parallel_for(512, 64, |s, e| unsafe {
                let sl = std::slice::from_raw_parts_mut((ptr as *mut usize).add(s), e - s);
                for (i, v) in sl.iter_mut().enumerate() {
                    *v = (s + i) ^ iter;
                }
            });
            for (i, &v) in buf.iter().enumerate() {
                assert_eq!(v, i ^ iter);
            }
        }
    }

    #[test]
    fn test_thread_pool_rapid_tiny_bursts() {
        let pool = ThreadPool::new(4);
        let mut buf = vec![0usize; 512];
        for iter in 0..5000usize {
            let len = 8 + (iter * 37) % 505; // 8..=512
            let ptr = buf.as_mut_ptr() as usize;
            pool.parallel_for(len, 8, |s, e| unsafe {
                let sl = std::slice::from_raw_parts_mut((ptr as *mut usize).add(s), e - s);
                for (i, v) in sl.iter_mut().enumerate() {
                    *v = (s + i).wrapping_mul(31) ^ iter;
                }
            });
            for i in 0..len {
                assert_eq!(buf[i], i.wrapping_mul(31) ^ iter, "mismatch at iter={iter} len={len} i={i}");
            }
        }
    }

    #[test]
    fn test_q3k_dequant_and_packed_weight_roundtrip() {
        use half::f16;
        let mut blk = [0u8; 110];
        // Set hmask[0] bit 0 = 1 (no -4 offset) and hmask[1] bit 0 = 0 (-4 offset).
        blk[0] = 0x01;
        // qs[0] = 0b00_00_00_11 -> qv=3 for l=0 (with hm=1 -> +3).
        blk[32] = 0x03;
        // qs[1] = 0b00_00_00_01 -> qv=1 for l=1 (with hm=0 -> -3).
        blk[33] = 0x01;
        // Set scales_raw so scale[0] = 34 (34 - 32 = +2): low nibble 2, tmp bits 0..1 = 2 -> 0x22 = 34.
        blk[96] = 0x02;
        blk[104] = 0x02;
        // d_all = 0.5 in f16.
        let d_bits = f16::from_f32(0.5).to_le_bytes();
        blk[108] = d_bits[0];
        blk[109] = d_bits[1];

        let mut out = [0.0f32; 256];
        gguf::dequant_q3k_block(&blk, &mut out);
        // dl = 0.5 * (34 - 32) = 1.0 -> out[0] = +3.0, out[1] = -3.0.
        assert!((out[0] - 3.0).abs() < 1e-5, "out[0]={}", out[0]);
        assert!((out[1] + 3.0).abs() < 1e-5, "out[1]={}", out[1]);

        let pw = PackedWeight::from_gguf_bytes(1, 256, GgmlType::Q3K, &blk).unwrap();
        let mut row = [0.0f32; 256];
        pw.read_row(0, &mut row);
        assert_eq!(row, out);

        let x = vec![1.0f32; 256];
        let mut o_raw = [0.0f32; 1];
        gemv(&pw, &x, &mut o_raw, None);
        let q8 = pw.to_q8().unwrap();
        let mut o_q8 = [0.0f32; 1];
        gemv(&q8, &x, &mut o_q8, None);
        assert!(
            (o_raw[0] - o_q8[0]).abs() <= o_raw[0].abs() * 1e-3 + 0.1,
            "raw={} q8={}",
            o_raw[0],
            o_q8[0]
        );
    }
}
