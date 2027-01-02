use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use half::{bf16, f16};
use memmap2::Mmap;

use crate::TensorError;

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" LE

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    BF16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self, TensorError> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            30 => Ok(Self::BF16),
            other => Err(TensorError::UnsupportedDType(format!("ggml type id {other}"))),
        }
    }

    /// (block_elems, block_bytes)
    pub fn block_layout(self) -> Result<(usize, usize), TensorError> {
        match self {
            Self::F32 => Ok((1, 4)),
            Self::F16 | Self::BF16 => Ok((1, 2)),
            Self::Q4_0 => Ok((32, 18)),  // f16 d + 16 qs
            Self::Q4_1 => Ok((32, 20)),  // f16 d + f16 m + 16 qs
            Self::Q5_0 => Ok((32, 22)),  // f16 d + 4 qh + 16 qs
            Self::Q5_1 => Ok((32, 24)),  // f16 d + f16 m + 4 qh + 16 qs
            Self::Q8_0 => Ok((32, 34)),  // f16 d + 32 qs
            Self::Q8_1 => Ok((32, 36)),  // f16 d + f16 s + 32 qs
            Self::Q3K => Ok((256, 110)), // hmask[32], qs[64], scales[12], d(f16)
            Self::Q4K => Ok((256, 144)), // d, dmin, scales[12], qs[128]
            Self::Q5K => Ok((256, 176)), // d, dmin, scales[12], qh[32], qs[128]
            Self::Q6K => Ok((256, 210)), // ql[128], qh[64], scales[16], d
            other => Err(TensorError::UnsupportedDType(format!("{other:?} layout unsupported"))),
        }
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorMeta {
    pub name: String,
    /// GGML dimension order (ne[0] is contiguous inner dimension).
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub offset: usize,
    pub nbytes: usize,
}

impl GgufTensorMeta {
    pub fn numel(&self) -> usize {
        self.dims.iter().product()
    }
}

pub struct GgufFile {
    mmap: Mmap,
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorMeta>,
    data_offset: usize,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], TensorError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| TensorError::Format("gguf offset overflow".into()))?;
        if end > self.buf.len() {
            return Err(TensorError::Format("gguf unexpected EOF".into()));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, TensorError> {
        Ok(self.read_bytes(1)?[0])
    }
    fn i8(&mut self) -> Result<i8, TensorError> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> Result<u16, TensorError> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16, TensorError> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, TensorError> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, TensorError> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, TensorError> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64, TensorError> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, TensorError> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, TensorError> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, TensorError> {
        let len = self.u64()? as usize;
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|e| TensorError::Format(format!("gguf utf8 string: {e}")))
    }
    fn value(&mut self, vtype: u32) -> Result<GgufValue, TensorError> {
        Ok(match vtype {
            0 => GgufValue::U8(self.u8()?),
            1 => GgufValue::I8(self.i8()?),
            2 => GgufValue::U16(self.u16()?),
            3 => GgufValue::I16(self.i16()?),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(self.i32()?),
            6 => GgufValue::F32(self.f32()?),
            7 => GgufValue::Bool(self.u8()? != 0),
            8 => GgufValue::String(self.string()?),
            9 => {
                let elem_type = self.u32()?;
                let len = self.u64()? as usize;
                let mut arr = Vec::with_capacity(len.min(1 << 20));
                for _ in 0..len {
                    arr.push(self.value(elem_type)?);
                }
                GgufValue::Array(arr)
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.i64()?),
            12 => GgufValue::F64(self.f64()?),
            other => return Err(TensorError::Format(format!("unknown gguf metadata type {other}"))),
        })
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self, TensorError> {
        let file = File::open(path).map_err(|e| TensorError::Io {
            path: path.display().to_string(),
            source: e,
        })?;
        // SAFETY: read-only memory map.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| TensorError::Io {
            path: path.display().to_string(),
            source: e,
        })?;
        let mut cur = Cursor { buf: &mmap, pos: 0 };
        let magic = cur.u32()?;
        if magic != GGUF_MAGIC {
            return Err(TensorError::Format(format!("invalid GGUF magic: 0x{magic:08x}")));
        }
        let version = cur.u32()?;
        if !(2..=3).contains(&version) {
            return Err(TensorError::Format(format!("unsupported GGUF version: {version}")));
        }
        let n_tensors = cur.u64()? as usize;
        let n_kv = cur.u64()? as usize;

        let mut metadata = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            let val = cur.value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .filter(|&v| v > 0 && v.is_power_of_two())
            .unwrap_or(32);

        let mut raw_tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.string()?;
            let n_dims = cur.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.u64()? as usize);
            }
            let ggml_type = GgmlType::from_u32(cur.u32()?)?;
            let rel_offset = cur.u64()? as usize;
            raw_tensors.push((name, dims, ggml_type, rel_offset));
        }

        let data_offset = (cur.pos + alignment - 1) & !(alignment - 1);
        let mut tensors = HashMap::with_capacity(n_tensors);
        for (name, dims, ggml_type, rel_offset) in raw_tensors {
            let numel: usize = dims.iter().product();
            let (block_elems, block_bytes) = ggml_type.block_layout()?;
            if numel % block_elems != 0 {
                return Err(TensorError::Format(format!(
                    "gguf tensor {name} numel {numel} not divisible by block_elems {block_elems}"
                )));
            }
            let nbytes = (numel / block_elems) * block_bytes;
            let offset = data_offset
                .checked_add(rel_offset)
                .ok_or_else(|| TensorError::Format(format!("gguf tensor {name} offset overflow")))?;
            if offset + nbytes > mmap.len() {
                return Err(TensorError::Format(format!("gguf tensor {name} exceeds file size")));
            }
            tensors.insert(
                name.clone(),
                GgufTensorMeta {
                    name,
                    dims,
                    ggml_type,
                    offset,
                    nbytes,
                },
            );
        }

        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            data_offset,
        })
    }

    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&GgufTensorMeta, &[u8]), TensorError> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| TensorError::MissingTensor(name.to_string()))?;
        Ok((meta, &self.mmap[meta.offset..meta.offset + meta.nbytes]))
    }

    pub fn read_f32_vec(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), TensorError> {
        let (meta, bytes) = self.tensor_bytes(name)?;
        let out = dequantize_to_f32(meta.ggml_type, bytes, meta.numel())?;
        Ok((meta.dims.clone(), out))
    }
}

/// Dequantizes a full GGML tensor buffer into `f32`.
pub fn dequantize_to_f32(ty: GgmlType, bytes: &[u8], numel: usize) -> Result<Vec<f32>, TensorError> {
    let mut out = vec![0.0f32; numel];
    match ty {
        GgmlType::F32 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GgmlType::F16 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = f16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = bf16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::Q8_0 => {
            for (blk_out, blk) in out.chunks_exact_mut(32).zip(bytes.chunks_exact(34)) {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                for i in 0..32 {
                    blk_out[i] = (blk[2 + i] as i8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_0 => {
            for (blk_out, blk) in out.chunks_exact_mut(32).zip(bytes.chunks_exact(18)) {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                for i in 0..16 {
                    let q = blk[2 + i];
                    blk_out[i] = ((q & 0x0F) as i32 - 8) as f32 * d;
                    blk_out[i + 16] = ((q >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q3K => {
            for (blk_out, blk) in out.chunks_exact_mut(256).zip(bytes.chunks_exact(110)) {
                dequant_q3k_block(blk, blk_out);
            }
        }
        GgmlType::Q4K => {
            for (blk_out, blk) in out.chunks_exact_mut(256).zip(bytes.chunks_exact(144)) {
                dequant_q4k_block(blk, blk_out);
            }
        }
        GgmlType::Q5K => {
            for (blk_out, blk) in out.chunks_exact_mut(256).zip(bytes.chunks_exact(176)) {
                dequant_q5k_block(blk, blk_out);
            }
        }
        GgmlType::Q6K => {
            for (blk_out, blk) in out.chunks_exact_mut(256).zip(bytes.chunks_exact(210)) {
                dequant_q6k_block(blk, blk_out);
            }
        }
        other => return Err(TensorError::UnsupportedDType(format!("dequant {other:?}"))),
    }
    Ok(out)
}

#[inline]
pub fn dequant_q3k_block(blk: &[u8], out: &mut [f32]) {
    let hm = &blk[0..32];
    let qs = &blk[32..96];
    let scales_raw = &blk[96..108];
    let d_all = f16::from_le_bytes([blk[108], blk[109]]).to_f32();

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

    let mut is = 0usize;
    let mut m: u8 = 1;
    let mut y = 0usize;
    for half in 0..2 {
        let q = &qs[half * 32..(half + 1) * 32];
        for j in 0..4 {
            let shift = j * 2;
            let dl0 = d_all * (sc[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let qv = ((q[l] >> shift) & 3) as i32 - if (hm[l] & m) != 0 { 0 } else { 4 };
                out[y] = dl0 * qv as f32;
                y += 1;
            }
            let dl1 = d_all * (sc[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let qv = ((q[l + 16] >> shift) & 3) as i32 - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                out[y] = dl1 * qv as f32;
                y += 1;
            }
            m = m.wrapping_shl(1);
        }
    }
}

#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[inline]
pub fn dequant_q4k_block(blk: &[u8], out: &mut [f32]) {
    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
    let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
    let scales = &blk[4..16];
    let qs = &blk[16..144];
    let mut is = 0usize;
    let mut q_off = 0usize;
    let mut y_off = 0usize;
    for _ in 0..4 {
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let d1 = d * sc1 as f32;
        let min1 = dmin * m1 as f32;
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d2 = d * sc2 as f32;
        let min2 = dmin * m2 as f32;
        for l in 0..32 {
            out[y_off + l] = d1 * (qs[q_off + l] & 0x0F) as f32 - min1;
        }
        for l in 0..32 {
            out[y_off + 32 + l] = d2 * (qs[q_off + l] >> 4) as f32 - min2;
        }
        q_off += 32;
        y_off += 64;
        is += 2;
    }
}

#[inline]
pub fn dequant_q5k_block(blk: &[u8], out: &mut [f32]) {
    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
    let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
    let scales = &blk[4..16];
    let qh = &blk[16..48];
    let qs = &blk[48..176];
    let mut is = 0usize;
    let mut q_off = 0usize;
    let mut y_off = 0usize;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    for _ in 0..4 {
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let d1 = d * sc1 as f32;
        let min1 = dmin * m1 as f32;
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d2 = d * sc2 as f32;
        let min2 = dmin * m2 as f32;
        for l in 0..32 {
            let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
            out[y_off + l] = d1 * ((qs[q_off + l] & 0x0F) + hi) as f32 - min1;
        }
        for l in 0..32 {
            let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
            out[y_off + 32 + l] = d2 * ((qs[q_off + l] >> 4) + hi) as f32 - min2;
        }
        q_off += 32;
        y_off += 64;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

#[inline]
pub fn dequant_q6k_block(blk: &[u8], out: &mut [f32]) {
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let sc = &blk[192..208];
    let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
    let mut y_off = 0usize;
    let mut ql_off = 0usize;
    let mut qh_off = 0usize;
    let mut sc_off = 0usize;
    for _ in 0..2 {
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[ql_off + l] & 0x0F) | (((qh[qh_off + l]) & 3) << 4)) as i32 - 32;
            let q2 = ((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32 - 32;
            out[y_off + l] = d * (sc[sc_off + is] as i8) as f32 * q1 as f32;
            out[y_off + l + 32] = d * (sc[sc_off + is + 2] as i8) as f32 * q2 as f32;
            out[y_off + l + 64] = d * (sc[sc_off + is + 4] as i8) as f32 * q3 as f32;
            out[y_off + l + 96] = d * (sc[sc_off + is + 6] as i8) as f32 * q4 as f32;
        }
        y_off += 128;
        ql_off += 64;
        qh_off += 32;
        sc_off += 8;
    }
}
