use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use half::{bf16, f16};
use memmap2::Mmap;
use serde::Deserialize;

use crate::TensorError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    I8,
    U8,
    I32,
    U32,
}

impl DType {
    pub fn from_safetensors_str(s: &str) -> Result<Self, TensorError> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "I8" => Ok(Self::I8),
            "U8" => Ok(Self::U8),
            "I32" => Ok(Self::I32),
            "U32" => Ok(Self::U32),
            other => Err(TensorError::UnsupportedDType(other.to_string())),
        }
    }

    pub fn byte_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::I8 | Self::U8 => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SafetensorMeta {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

impl SafetensorMeta {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Deserialize)]
struct RawTensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

pub struct SafetensorsFile {
    mmap: Mmap,
    pub tensors: HashMap<String, SafetensorMeta>,
}

impl SafetensorsFile {
    pub fn open(path: &Path) -> Result<Self, TensorError> {
        let file = File::open(path).map_err(|e| TensorError::Io {
            path: path.display().to_string(),
            source: e,
        })?;
        // SAFETY: read-only memory map of model file; caller keeps file immutable while loaded.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| TensorError::Io {
            path: path.display().to_string(),
            source: e,
        })?;
        Self::from_mmap(mmap)
    }

    fn from_mmap(mmap: Mmap) -> Result<Self, TensorError> {
        if mmap.len() < 8 {
            return Err(TensorError::Format("safetensors truncated header length".into()));
        }
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_offset = 8usize
            .checked_add(header_len)
            .ok_or_else(|| TensorError::Format("safetensors header length overflow".into()))?;
        if data_offset > mmap.len() {
            return Err(TensorError::Format("safetensors header exceeds file length".into()));
        }
        let header_json: serde_json::Value = serde_json::from_slice(&mmap[8..data_offset])
            .map_err(|e| TensorError::Format(format!("safetensors header JSON: {e}")))?;
        let obj = header_json
            .as_object()
            .ok_or_else(|| TensorError::Format("safetensors header is not an object".into()))?;

        let mut tensors = HashMap::with_capacity(obj.len());
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let info: RawTensorInfo = serde_json::from_value(val.clone())
                .map_err(|e| TensorError::Format(format!("safetensors tensor {name}: {e}")))?;
            let dtype = DType::from_safetensors_str(&info.dtype)?;
            let start = data_offset
                .checked_add(info.data_offsets[0])
                .ok_or_else(|| TensorError::Format(format!("tensor {name} offset overflow")))?;
            let end = data_offset
                .checked_add(info.data_offsets[1])
                .ok_or_else(|| TensorError::Format(format!("tensor {name} end overflow")))?;
            if end < start || end > mmap.len() {
                return Err(TensorError::Format(format!("tensor {name} out of bounds")));
            }
            let expected = info
                .shape
                .iter()
                .try_fold(dtype.byte_size(), |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| TensorError::Format(format!("tensor {name} shape overflow")))?;
            if end - start != expected {
                return Err(TensorError::Format(format!(
                    "tensor {name} size mismatch: got {} expected {expected}",
                    end - start
                )));
            }
            tensors.insert(
                name.clone(),
                SafetensorMeta {
                    dtype,
                    shape: info.shape,
                    start,
                    end,
                },
            );
        }

        Ok(Self { mmap, tensors })
    }

    pub fn get(&self, name: &str) -> Option<&SafetensorMeta> {
        self.tensors.get(name)
    }

    pub fn raw_bytes(&self, meta: &SafetensorMeta) -> &[u8] {
        &self.mmap[meta.start..meta.end]
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&SafetensorMeta, &[u8]), TensorError> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| TensorError::MissingTensor(name.to_string()))?;
        Ok((meta, self.raw_bytes(meta)))
    }

    pub fn read_f32_vec(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), TensorError> {
        let (meta, bytes) = self.tensor_bytes(name)?;
        let out = decode_bytes_to_f32(meta.dtype, bytes)?;
        Ok((meta.shape.clone(), out))
    }

    pub fn read_f16_vec(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>), TensorError> {
        let (meta, bytes) = self.tensor_bytes(name)?;
        let out = match meta.dtype {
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
            other => return Err(TensorError::UnsupportedDType(format!("{other:?} -> F16"))),
        };
        Ok((meta.shape.clone(), out))
    }

    pub fn read_i8_vec(&self, name: &str) -> Result<(Vec<usize>, Vec<i8>), TensorError> {
        let (meta, bytes) = self.tensor_bytes(name)?;
        if meta.dtype != DType::I8 {
            return Err(TensorError::UnsupportedDType(format!(
                "expected I8 for {name}, got {:?}",
                meta.dtype
            )));
        }
        Ok((meta.shape.clone(), bytes.iter().map(|&b| b as i8).collect()))
    }
}

pub fn decode_bytes_to_f32(dtype: DType, bytes: &[u8]) -> Result<Vec<f32>, TensorError> {
    match dtype {
        DType::F32 => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        DType::F16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        DType::BF16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        other => Err(TensorError::UnsupportedDType(format!("{other:?} -> F32"))),
    }
}

/// Helper for building synthetic safetensors blobs in unit tests.
pub fn encode_safetensors(entries: &[(&str, DType, &[usize], &[u8])]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for &(name, dtype, shape, bytes) in entries {
        let dtype_str = match dtype {
            DType::F32 => "F32",
            DType::F16 => "F16",
            DType::BF16 => "BF16",
            DType::I8 => "I8",
            DType::U8 => "U8",
            DType::I32 => "I32",
            DType::U32 => "U32",
        };
        let start = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": dtype_str,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data);
    out
}
