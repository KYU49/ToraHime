use half::{bf16, f16};

use crate::gguf::{dequant_q3k_block, dequant_q4k_block, dequant_q5k_block, dequant_q6k_block, GgmlType};
use crate::safetensors::DType;
use crate::TensorError;

/// Block size for symmetric INT8 quantization (`Q8_0`).
pub const Q8_BLOCK_SIZE: usize = 32;

/// Aligned symmetric INT8 block used for fast CPU SIMD GEMV/GEMM.
/// Stores `scale` in `f32` (4 bytes) and `qs` (32 bytes) with 32-byte alignment
/// inside a compact 36-byte representation? Actually split arrays (`scales: Vec<f32>`, `qs: Vec<i8>`)
/// give **perfect 32-byte alignment** for SIMD loads and zero padding waste!
#[derive(Clone)]
pub struct Q8Matrix {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    /// `rows * blocks_per_row` scales (row-major).
    pub scales: Vec<f32>,
    /// `rows * blocks_per_row * 32` quantized values (row-major, zero-padded per row to multiple of 32).
    pub qs: Vec<i8>,
}

impl Q8Matrix {
    pub fn from_f32_row_major(rows: usize, cols: usize, data: &[f32]) -> Self {
        let blocks_per_row = (cols + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE;
        let padded_cols = blocks_per_row * Q8_BLOCK_SIZE;
        let mut scales = vec![0.0f32; rows * blocks_per_row];
        let mut qs = vec![0i8; rows * padded_cols];
        for r in 0..rows {
            let src_row = &data[r * cols..(r + 1) * cols];
            let s_row = &mut scales[r * blocks_per_row..(r + 1) * blocks_per_row];
            let q_row = &mut qs[r * padded_cols..(r + 1) * padded_cols];
            quantize_row_q8_0(src_row, s_row, q_row);
        }
        Self {
            rows,
            cols,
            blocks_per_row,
            scales,
            qs,
        }
    }

    pub fn from_bf16_row_major(rows: usize, cols: usize, bytes: &[u8]) -> Self {
        let blocks_per_row = (cols + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE;
        let padded_cols = blocks_per_row * Q8_BLOCK_SIZE;
        let mut scales = vec![0.0f32; rows * blocks_per_row];
        let mut qs = vec![0i8; rows * padded_cols];
        let mut tmp = vec![0.0f32; cols];
        for r in 0..rows {
            let row_bytes = &bytes[r * cols * 2..(r + 1) * cols * 2];
            for (dst, c) in tmp.iter_mut().zip(row_bytes.chunks_exact(2)) {
                *dst = bf16::from_le_bytes([c[0], c[1]]).to_f32();
            }
            let s_row = &mut scales[r * blocks_per_row..(r + 1) * blocks_per_row];
            let q_row = &mut qs[r * padded_cols..(r + 1) * padded_cols];
            quantize_row_q8_0(&tmp, s_row, q_row);
        }
        Self {
            rows,
            cols,
            blocks_per_row,
            scales,
            qs,
        }
    }

    pub fn from_f16_row_major(rows: usize, cols: usize, bytes: &[u8]) -> Self {
        let blocks_per_row = (cols + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE;
        let padded_cols = blocks_per_row * Q8_BLOCK_SIZE;
        let mut scales = vec![0.0f32; rows * blocks_per_row];
        let mut qs = vec![0i8; rows * padded_cols];
        let mut tmp = vec![0.0f32; cols];
        for r in 0..rows {
            let row_bytes = &bytes[r * cols * 2..(r + 1) * cols * 2];
            for (dst, c) in tmp.iter_mut().zip(row_bytes.chunks_exact(2)) {
                *dst = f16::from_le_bytes([c[0], c[1]]).to_f32();
            }
            let s_row = &mut scales[r * blocks_per_row..(r + 1) * blocks_per_row];
            let q_row = &mut qs[r * padded_cols..(r + 1) * padded_cols];
            quantize_row_q8_0(&tmp, s_row, q_row);
        }
        Self {
            rows,
            cols,
            blocks_per_row,
            scales,
            qs,
        }
    }

    /// Quantizes a transposed matrix `[cols, rows]` (PyTorch RWKV LoRA `w1/a1/g1/v1` layout)
    /// into row-major `[rows, cols]` Q8.
    pub fn from_bf16_transposed(src_rows: usize, src_cols: usize, bytes: &[u8]) -> Self {
        let rows = src_cols;
        let cols = src_rows;
        let mut tmp = vec![0.0f32; rows * cols];
        for i in 0..src_rows {
            for j in 0..src_cols {
                let off = (i * src_cols + j) * 2;
                tmp[j * cols + i] = bf16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32();
            }
        }
        Self::from_f32_row_major(rows, cols, &tmp)
    }

    pub fn byte_size(&self) -> usize {
        self.scales.len() * 4 + self.qs.len()
    }
}

/// Block size for K-quant superblocks (`Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`).
pub const QK_K: usize = 256;

/// Symmetric 256-element INT8 activation superblock matching GGML `block_q8_K`.
/// `qs` is strictly clamped to `[-127, 127]` so x86 `_mm256_maddubs_epi16` never overflows.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
}

impl Default for BlockQ8K {
    fn default() -> Self {
        Self {
            d: 0.0,
            qs: [0i8; QK_K],
            bsums: [0i16; QK_K / 16],
        }
    }
}

/// Dynamic per-superblock `Q8_K` activation quantization (`f32` vector -> `BlockQ8K` slice).
#[inline]
pub fn quantize_row_q8_k(src: &[f32], dst: &mut [BlockQ8K]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            crate::simd::aarch64::quantize_row_q8_k_neon(src, dst);
        }
        return;
    }
    #[allow(unreachable_code)]
    quantize_row_q8_k_scalar(src, dst);
}

#[inline]
pub fn quantize_row_q8_k_scalar(src: &[f32], dst: &mut [BlockQ8K]) {
    let cols = src.len();
    for (b, blk) in dst.iter_mut().enumerate() {
        let start = b * QK_K;
        let end = (start + QK_K).min(cols);
        let len = end.saturating_sub(start);
        if len == 0 {
            *blk = BlockQ8K::default();
            continue;
        }
        let mut amax = 0.0f32;
        for &v in &src[start..end] {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 {
            *blk = BlockQ8K::default();
            continue;
        }
        let d = amax / 127.0f32;
        let id = 127.0f32 / amax;
        blk.d = d;
        for i in 0..len {
            blk.qs[i] = (src[start + i] * id).round().clamp(-127.0, 127.0) as i8;
        }
        for i in len..QK_K {
            blk.qs[i] = 0;
        }
        for k in 0..(QK_K / 16) {
            let mut sum = 0i16;
            let base = k * 16;
            for i in 0..16 {
                sum += blk.qs[base + i] as i16;
            }
            blk.bsums[k] = sum;
        }
    }
}

/// Dynamic per-block activation quantization (`f32` vector -> `scales`, `qs`).
#[inline]
pub fn quantize_row_q8_0(src: &[f32], scales: &mut [f32], qs: &mut [i8]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            crate::simd::aarch64::quantize_row_q8_0_neon(src, scales, qs);
        }
        return;
    }
    #[allow(unreachable_code)]
    quantize_row_q8_0_scalar(src, scales, qs);
}

#[inline]
pub fn quantize_row_q8_0_scalar(src: &[f32], scales: &mut [f32], qs: &mut [i8]) {
    let cols = src.len();
    let n_blocks = scales.len();
    for b in 0..n_blocks {
        let start = b * Q8_BLOCK_SIZE;
        let end = (start + Q8_BLOCK_SIZE).min(cols);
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
        for i in 0..(end - start) {
            let q = (src[start + i] * id).round().clamp(-127.0, 127.0) as i8;
            q_blk[i] = q;
        }
        for i in (end - start)..Q8_BLOCK_SIZE {
            q_blk[i] = 0;
        }
    }
}

/// Row-major weight matrix representation supporting lossless F16/F32 and fast quantized Q8_0 / GGML formats.
#[derive(Clone)]
pub enum PackedWeight {
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    F16 {
        rows: usize,
        cols: usize,
        /// IEEE-754 half-precision bit patterns (`u16`), row-major.
        data: Vec<u16>,
    },
    Q8(Q8Matrix),
    /// Raw GGML block-quantized row-major weights kept compact for memory-bound mobile devices.
    GgmlRaw {
        rows: usize,
        cols: usize,
        ggml_type: GgmlType,
        row_bytes: usize,
        data: Vec<u8>,
    },
}

impl PackedWeight {
    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. }
            | Self::F16 { rows, .. }
            | Self::GgmlRaw { rows, .. } => *rows,
            Self::Q8(m) => m.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. }
            | Self::F16 { cols, .. }
            | Self::GgmlRaw { cols, .. } => *cols,
            Self::Q8(m) => m.cols,
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            Self::F32 { data, .. } => data.len() * 4,
            Self::F16 { data, .. } => data.len() * 2,
            Self::Q8(m) => m.byte_size(),
            Self::GgmlRaw { data, .. } => data.len(),
        }
    }

    pub fn from_safetensors_f16(rows: usize, cols: usize, dtype: DType, bytes: &[u8]) -> Result<Self, TensorError> {
        let data = match dtype {
            DType::F16 => bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
            DType::BF16 => bytes
                .chunks_exact(2)
                .map(|c| f16::from_f32(bf16::from_le_bytes([c[0], c[1]]).to_f32()).to_bits())
                .collect(),
            DType::F32 => bytes
                .chunks_exact(4)
                .map(|c| f16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_bits())
                .collect(),
            other => return Err(TensorError::UnsupportedDType(format!("{other:?} -> PackedWeight::F16"))),
        };
        Ok(Self::F16 { rows, cols, data })
    }

    pub fn from_safetensors_q8(rows: usize, cols: usize, dtype: DType, bytes: &[u8]) -> Result<Self, TensorError> {
        match dtype {
            DType::BF16 => Ok(Self::Q8(Q8Matrix::from_bf16_row_major(rows, cols, bytes))),
            DType::F16 => Ok(Self::Q8(Q8Matrix::from_f16_row_major(rows, cols, bytes))),
            DType::F32 => {
                let f: Vec<f32> = bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Ok(Self::Q8(Q8Matrix::from_f32_row_major(rows, cols, &f)))
            }
            other => Err(TensorError::UnsupportedDType(format!("{other:?} -> PackedWeight::Q8"))),
        }
    }

    pub fn from_gguf_bytes(rows: usize, cols: usize, ggml_type: GgmlType, bytes: &[u8]) -> Result<Self, TensorError> {
        match ggml_type {
            GgmlType::F32 => {
                let data = bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Ok(Self::F32 { rows, cols, data })
            }
            GgmlType::F16 => {
                let data = bytes
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                Ok(Self::F16 { rows, cols, data })
            }
            GgmlType::BF16 => Ok(Self::Q8(Q8Matrix::from_bf16_row_major(rows, cols, bytes))),
            GgmlType::Q8_0 if cols % 32 == 0 => {
                let blocks_per_row = cols / 32;
                let mut scales = Vec::with_capacity(rows * blocks_per_row);
                let mut qs = Vec::with_capacity(rows * cols);
                for blk in bytes.chunks_exact(34) {
                    scales.push(f16::from_le_bytes([blk[0], blk[1]]).to_f32());
                    qs.extend(blk[2..34].iter().map(|&b| b as i8));
                }
                Ok(Self::Q8(Q8Matrix {
                    rows,
                    cols,
                    blocks_per_row,
                    scales,
                    qs,
                }))
            }
            ty => {
                let (block_elems, block_bytes) = ty.block_layout()?;
                if cols % block_elems != 0 {
                    // Dequantize irregular shape to Q8.
                    let f = crate::gguf::dequantize_to_f32(ty, bytes, rows * cols)?;
                    return Ok(Self::Q8(Q8Matrix::from_f32_row_major(rows, cols, &f)));
                }
                let row_bytes = (cols / block_elems) * block_bytes;
                Ok(Self::GgmlRaw {
                    rows,
                    cols,
                    ggml_type: ty,
                    row_bytes,
                    data: bytes.to_vec(),
                })
            }
        }
    }

    /// Re-packs `GgmlRaw` or `F16` weights into `Q8` on-load when optimizing for peak CPU throughput.
    pub fn to_q8(&self) -> Result<Self, TensorError> {
        match self {
            Self::Q8(_) => Ok(self.clone()),
            Self::F32 { rows, cols, data } => Ok(Self::Q8(Q8Matrix::from_f32_row_major(*rows, *cols, data))),
            Self::F16 { rows, cols, data } => {
                let mut f = vec![0.0f32; *rows * *cols];
                for (dst, &bits) in f.iter_mut().zip(data.iter()) {
                    *dst = f16::from_bits(bits).to_f32();
                }
                Ok(Self::Q8(Q8Matrix::from_f32_row_major(*rows, *cols, &f)))
            }
            Self::GgmlRaw {
                rows,
                cols,
                ggml_type,
                data,
                ..
            } => {
                let f = crate::gguf::dequantize_to_f32(*ggml_type, data, *rows * *cols)?;
                Ok(Self::Q8(Q8Matrix::from_f32_row_major(*rows, *cols, &f)))
            }
        }
    }

    /// Extracts a single row into `out` (`len == cols`) — used for embedding lookups.
    #[inline]
    pub fn read_row(&self, row: usize, out: &mut [f32]) {
        let cols = self.cols();
        debug_assert_eq!(out.len(), cols);
        match self {
            Self::F32 { data, .. } => {
                out.copy_from_slice(&data[row * cols..(row + 1) * cols]);
            }
            Self::F16 { data, .. } => {
                let src = &data[row * cols..(row + 1) * cols];
                for (o, &bits) in out.iter_mut().zip(src.iter()) {
                    *o = f16::from_bits(bits).to_f32();
                }
            }
            Self::Q8(m) => {
                let padded = m.blocks_per_row * Q8_BLOCK_SIZE;
                let s_row = &m.scales[row * m.blocks_per_row..(row + 1) * m.blocks_per_row];
                let q_row = &m.qs[row * padded..(row + 1) * padded];
                for b in 0..m.blocks_per_row {
                    let s = s_row[b];
                    let start = b * Q8_BLOCK_SIZE;
                    let end = (start + Q8_BLOCK_SIZE).min(cols);
                    for i in start..end {
                        out[i] = q_row[i] as f32 * s;
                    }
                }
            }
            Self::GgmlRaw {
                ggml_type,
                row_bytes,
                data,
                ..
            } => {
                let src = &data[row * *row_bytes..(row + 1) * *row_bytes];
                match ggml_type {
                    GgmlType::Q4_0 => {
                        for (dst, blk) in out.chunks_exact_mut(32).zip(src.chunks_exact(18)) {
                            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                            for i in 0..16 {
                                let q = blk[2 + i];
                                dst[i] = ((q & 0x0F) as i32 - 8) as f32 * d;
                                dst[i + 16] = ((q >> 4) as i32 - 8) as f32 * d;
                            }
                        }
                    }
                    GgmlType::Q3K => {
                        for (dst, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(110)) {
                            dequant_q3k_block(blk, dst);
                        }
                    }
                    GgmlType::Q4K => {
                        for (dst, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(144)) {
                            dequant_q4k_block(blk, dst);
                        }
                    }
                    GgmlType::Q5K => {
                        for (dst, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(176)) {
                            dequant_q5k_block(blk, dst);
                        }
                    }
                    GgmlType::Q6K => {
                        for (dst, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(210)) {
                            dequant_q6k_block(blk, dst);
                        }
                    }
                    _ => unreachable!("unsupported raw ggml row format"),
                }
            }
        }
    }
}
