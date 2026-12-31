use std::path::Path;

use rustc_hash::FxHashMap;
use serde::Deserialize;

use crate::MitsumeError;

pub const PAD: u32 = 0;
pub const UNK: u32 = 1;
pub const BOS: u32 = 2;
pub const SEP: u32 = 3;
pub const EOS: u32 = 4;
pub const MAX_SURFACE_CHARS: usize = 12;
pub const MAX_CONTEXT: usize = 120;
pub const MAX_TOKENS: usize = 256;

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub model: String,
    pub pruner: PrunerConfig,
    pub lm: Option<LmSection>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LmSection {
    pub shared: Option<CharLmConfig>,
    pub fwd: Option<CharLmConfig>,
    pub rev: Option<CharLmConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PrunerConfig {
    pub layers: usize,
    pub heads: usize,
    pub d_model: usize,
    pub rank: usize,
    pub max_tokens: usize,
    pub bos: Vec<f32>,
    pub eos: Vec<f32>,
    pub inter_layer: Option<usize>,
    pub self_cond: Option<bool>,
    pub inter_bos: Option<Vec<f32>>,
    pub inter_eos: Option<Vec<f32>>,
    pub surface_buckets: Option<i32>,
    pub surface_dim: Option<usize>,
    pub word_hash: Option<Vec<Vec<i64>>>,
    pub head: Option<PrunerHeadConfig>,
    pub style: Option<PrunerStyleConfig>,
    pub history: Option<PrunerHistoryConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PrunerHeadConfig {
    #[serde(rename = "type")]
    pub kind: String,
    pub layers: usize,
    pub heads: usize,
    pub ffn: usize,
    pub per_char: f64,
    pub min_keep: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PrunerStyleConfig {
    pub scale: f32,
    pub axes: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PrunerHistoryConfig {
    pub scale: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CharLmConfig {
    pub name: Option<String>,
    pub arch: Option<String>,
    pub d_model: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: Option<usize>,
    #[serde(default)]
    pub ffn: usize,
    pub vocab_size: usize,
    pub max_context: usize,
    pub rev_max_context: Option<usize>,
    pub rev_bos: Option<u32>,
    pub weight: Option<f32>,
    pub rev_ctx_weight: Option<f32>,
    pub crf_weight: Option<f32>,
    pub exact_pruner_weight: Option<f32>,
    pub gate: Option<f32>,
    pub layer_map: Option<Vec<usize>>,
    pub attn_map: Option<Vec<usize>>,
    pub ffn_map: Option<Vec<usize>>,
    pub unique_ffn_dims: Option<Vec<usize>>,
    pub emb_cutoff: Option<usize>,
    pub tail_dim: Option<usize>,
    pub shared_bidir: Option<bool>,
}

impl ModelConfig {
    pub fn load(path: &Path) -> Result<Self, MitsumeError> {
        let txt = std::fs::read_to_string(path).map_err(|e| MitsumeError::Io {
            path: path.display().to_string(),
            source: e,
        })?;
        serde_json::from_str(&txt).map_err(|e| MitsumeError::Format(format!("config.json: {e}")))
    }
}

#[derive(Clone)]
pub struct Vocab {
    stoi: FxHashMap<char, u32>,
    itos: Vec<char>,
}

impl Vocab {
    pub fn load(path: &Path) -> Result<Self, MitsumeError> {
        let txt = std::fs::read_to_string(path).map_err(|e| MitsumeError::Io {
            path: path.display().to_string(),
            source: e,
        })?;
        let chars: Vec<String> = serde_json::from_str(&txt)
            .map_err(|e| MitsumeError::Format(format!("vocab.json: {e}")))?;
        Ok(Self::from_chars(&chars))
    }

    pub fn from_chars(chars: &[String]) -> Self {
        let mut stoi = FxHashMap::default();
        let mut itos = vec!['\0'; 5 + chars.len()];
        for (i, entry) in chars.iter().enumerate() {
            let mut it = entry.chars();
            if let (Some(c), None) = (it.next(), it.next()) {
                stoi.entry(c).or_insert(5 + i as u32);
                itos[5 + i] = c;
            }
        }
        Self { stoi, itos }
    }

    #[inline]
    pub fn id(&self, c: char) -> u32 {
        *self.stoi.get(&c).unwrap_or(&UNK)
    }

    #[inline]
    pub fn char_of(&self, id: u32) -> Option<char> {
        let idx = id as usize;
        if idx >= 5 && idx < self.itos.len() {
            Some(self.itos[idx])
        } else {
            None
        }
    }

    pub fn len(&self) -> usize {
        self.itos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.itos.is_empty()
    }
}
