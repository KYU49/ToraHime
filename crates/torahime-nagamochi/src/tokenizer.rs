use std::path::Path;

use rustc_hash::FxHashMap;
use torahime_tensor::{GgufFile, GgufValue};

use crate::NagamochiError;

pub const UNK_ID: u32 = 0;
pub const PAD_ID: u32 = 1;
pub const BOS_ID: u32 = 2;
pub const EOS_ID: u32 = 3;

/// Nagamochi-v1 special Unicode private-use prompt markers.
pub const MARK_READING_START: char = '\u{EE00}';
pub const MARK_OUTPUT_START: char = '\u{EE01}';
pub const MARK_LEFT_CTX: char = '\u{EE02}';
pub const MARK_REF_TEXT: char = '\u{EE04}';
pub const MARK_RIGHT_CTX: char = '\u{EE07}';

/// Exact GPT-2 byte-level BPE tokenizer matching Nagamochi's `tokenizer.json` and GGUF metadata.
#[derive(Clone)]
pub struct NagamochiTokenizer {
    vocab: FxHashMap<String, u32>,
    id_to_token: Vec<String>,
    merges: FxHashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: FxHashMap<char, u8>,
    byte_to_id: [u32; 256],
    id_merges: FxHashMap<(u32, u32), (usize, u32)>,
    fast_bpe_ready: bool,
}

impl NagamochiTokenizer {
    fn finalize(
        vocab: FxHashMap<String, u32>,
        id_to_token: Vec<String>,
        merges: FxHashMap<(String, String), usize>,
        byte_to_char: [char; 256],
        char_to_byte: FxHashMap<char, u8>,
    ) -> Self {
        let mut byte_to_id = [UNK_ID; 256];
        let mut fast_bpe_ready = true;
        let mut buf = [0u8; 4];
        for (b, &ch) in byte_to_char.iter().enumerate() {
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = vocab.get(s) {
                byte_to_id[b] = id;
            } else {
                fast_bpe_ready = false;
            }
        }
        let mut id_merges = FxHashMap::with_capacity_and_hasher(merges.len(), Default::default());
        if fast_bpe_ready {
            let mut joined = String::new();
            for ((a, b), &rank) in &merges {
                let (Some(&ia), Some(&ib)) = (vocab.get(a), vocab.get(b)) else {
                    fast_bpe_ready = false;
                    id_merges.clear();
                    break;
                };
                joined.clear();
                joined.push_str(a);
                joined.push_str(b);
                if let Some(&im) = vocab.get(&joined) {
                    id_merges.insert((ia, ib), (rank, im));
                } else {
                    fast_bpe_ready = false;
                    id_merges.clear();
                    break;
                }
            }
        }
        Self {
            vocab,
            id_to_token,
            merges,
            byte_to_char,
            char_to_byte,
            byte_to_id,
            id_merges,
            fast_bpe_ready,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, NagamochiError> {
        let tokens = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_array)
            .ok_or_else(|| NagamochiError::Format("GGUF missing tokenizer.ggml.tokens".into()))?;
        let mut id_to_token = Vec::with_capacity(tokens.len());
        let mut vocab = FxHashMap::with_capacity_and_hasher(tokens.len(), Default::default());
        for (i, t) in tokens.iter().enumerate() {
            let s = t
                .as_str()
                .ok_or_else(|| NagamochiError::Format("GGUF token entry not string".into()))?;
            id_to_token.push(s.to_string());
            vocab.insert(s.to_string(), i as u32);
        }
        let mut merges = FxHashMap::default();
        if let Some(arr) = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(GgufValue::as_array)
        {
            for (rank, m) in arr.iter().enumerate() {
                if let Some(line) = m.as_str() {
                    if let Some((a, b)) = line.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }
        let (byte_to_char, char_to_byte) = gpt2_byte_maps();
        Ok(Self::finalize(vocab, id_to_token, merges, byte_to_char, char_to_byte))
    }

    pub fn from_tokenizer_json(path: &Path) -> Result<Self, NagamochiError> {
        let txt = std::fs::read_to_string(path).map_err(|e| NagamochiError::Io {
            path: path.display().to_string(),
            source: e,
        })?;
        let val: serde_json::Value = serde_json::from_str(&txt)
            .map_err(|e| NagamochiError::Format(format!("tokenizer.json: {e}")))?;
        let v_obj = val["model"]["vocab"]
            .as_object()
            .ok_or_else(|| NagamochiError::Format("tokenizer.json missing model.vocab".into()))?;
        let mut id_to_token = vec![String::new(); v_obj.len()];
        let mut vocab = FxHashMap::with_capacity_and_hasher(v_obj.len(), Default::default());
        for (tok, id_v) in v_obj {
            let id = id_v
                .as_u64()
                .ok_or_else(|| NagamochiError::Format("vocab id not integer".into()))?
                as usize;
            if id >= id_to_token.len() {
                id_to_token.resize(id + 1, String::new());
            }
            id_to_token[id] = tok.clone();
            vocab.insert(tok.clone(), id as u32);
        }
        let mut merges = FxHashMap::default();
        if let Some(arr) = val["model"]["merges"].as_array() {
            for (rank, m) in arr.iter().enumerate() {
                if let Some(pair) = m.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merges.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                } else if let Some(s) = m.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }
        let (byte_to_char, char_to_byte) = gpt2_byte_maps();
        Ok(Self::finalize(vocab, id_to_token, merges, byte_to_char, char_to_byte))
    }

    /// Tiny deterministic byte-level tokenizer for synthetic unit tests.
    pub fn byte_fallback_for_tests() -> Self {
        let (byte_to_char, char_to_byte) = gpt2_byte_maps();
        let mut id_to_token = vec![
            "[UNK]".to_string(),
            "[PAD]".to_string(),
            "<s>".to_string(),
            "</s>".to_string(),
        ];
        let mut vocab = FxHashMap::default();
        for (i, s) in id_to_token.iter().enumerate() {
            vocab.insert(s.clone(), i as u32);
        }
        for &ch in &byte_to_char {
            let s = ch.to_string();
            let id = id_to_token.len() as u32;
            id_to_token.push(s.clone());
            vocab.insert(s, id);
        }
        Self::finalize(vocab, id_to_token, FxHashMap::default(), byte_to_char, char_to_byte)
    }

    /// Encodes UTF-8 text into Nagamochi BPE token IDs (no BOS/EOS added).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        if self.fast_bpe_ready {
            let mut ids: Vec<u32> = text
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_id[b as usize])
                .collect();
            if !self.id_merges.is_empty() {
                while ids.len() >= 2 {
                    let mut best_rank = usize::MAX;
                    let mut best_pair = (0u32, 0u32);
                    let mut best_merged = 0u32;
                    for w in ids.windows(2) {
                        if let Some(&(rk, merged)) = self.id_merges.get(&(w[0], w[1])) {
                            if rk < best_rank {
                                best_rank = rk;
                                best_pair = (w[0], w[1]);
                                best_merged = merged;
                            }
                        }
                    }
                    if best_rank == usize::MAX {
                        break;
                    }
                    let mut read = 0usize;
                    let mut write = 0usize;
                    let len = ids.len();
                    while read < len {
                        if read + 1 < len && ids[read] == best_pair.0 && ids[read + 1] == best_pair.1
                        {
                            ids[write] = best_merged;
                            read += 2;
                        } else {
                            ids[write] = ids[read];
                            read += 1;
                        }
                        write += 1;
                    }
                    ids.truncate(write);
                }
            }
            return ids;
        }
        self.encode_string_loop(text)
    }

    fn encode_string_loop(&self, text: &str) -> Vec<u32> {
        let mut syms: Vec<String> = text
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();

        if !self.merges.is_empty() {
            loop {
                if syms.len() < 2 {
                    break;
                }
                let mut best_rank = usize::MAX;
                let mut best_idx = usize::MAX;
                for i in 0..(syms.len() - 1) {
                    if let Some(&rk) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                        if rk < best_rank {
                            best_rank = rk;
                            best_idx = i;
                        }
                    }
                }
                if best_idx == usize::MAX {
                    break;
                }
                let merged = format!("{}{}", syms[best_idx], syms[best_idx + 1]);
                syms[best_idx] = merged;
                syms.remove(best_idx + 1);
            }
        }

        syms.into_iter()
            .map(|s| self.vocab.get(&s).copied().unwrap_or(UNK_ID))
            .collect()
    }

    /// Reference slow string-based BPE encoder for parity testing against fast integer BPE.
    pub fn encode_reference_slow(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        self.encode_string_loop(text)
    }

    /// Decodes token IDs back to UTF-8 (lossy on partial multi-byte sequences).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            if matches!(id, UNK_ID | PAD_ID | BOS_ID | EOS_ID) {
                continue;
            }
            if let Some(tok) = self.id_to_token.get(id as usize) {
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn format_context_prefix_with_injections(
        dict_pairs: &[(String, String)],
        reference_text: Option<&str>,
        left_context: &str,
        right_context: &str,
    ) -> String {
        let mut s = String::new();
        for (rk, surf) in dict_pairs.iter().take(4) {
            if !rk.is_empty() && !surf.is_empty() {
                s.push(MARK_READING_START);
                s.push_str(rk);
                s.push(MARK_OUTPUT_START);
                s.push_str(surf);
            }
        }
        if let Some(ref_t) = reference_text {
            if !ref_t.is_empty() {
                s.push(MARK_REF_TEXT);
                for ch in ref_t.chars().take(64) {
                    s.push(ch);
                }
            }
        }
        if !left_context.is_empty() {
            let lchars: Vec<char> = left_context.chars().collect();
            let start = lchars.len().saturating_sub(40);
            s.push(MARK_LEFT_CTX);
            for &ch in &lchars[start..] {
                s.push(ch);
            }
        }
        if !right_context.is_empty() {
            s.push(MARK_RIGHT_CTX);
            for ch in right_context.chars().take(40) {
                s.push(ch);
            }
        }
        s.push(MARK_READING_START);
        s
    }

    /// Builds only the reusable context prefix ending at `\uEE00` (without reading or `\uEE01`).
    pub fn build_context_prefix_with_injections(
        &self,
        dict_pairs: &[(String, String)],
        reference_text: Option<&str>,
        left_context: &str,
        right_context: &str,
    ) -> Vec<u32> {
        let s = Self::format_context_prefix_with_injections(
            dict_pairs,
            reference_text,
            left_context,
            right_context,
        );
        self.encode(&s)
    }

    /// Builds prompt token IDs with optional on-demand dictionary prefix injections
    /// (up to 4 `(kata_reading, surface)` pairs formatted as `\uEE00{kata}\uEE01{surface}`):
    /// `[\uEE00 k \uEE01 s]* [\uEE04 ref] [\uEE02 left_ctx (<=40 chars)] [\uEE07 right_ctx (<=40 chars)] \uEE00 KATA \uEE01`
    pub fn build_prompt_with_injections(
        &self,
        dict_pairs: &[(String, String)],
        reference_text: Option<&str>,
        left_context: &str,
        right_context: &str,
        katakana_reading: &str,
    ) -> Vec<u32> {
        let mut s = Self::format_context_prefix_with_injections(
            dict_pairs,
            reference_text,
            left_context,
            right_context,
        );
        s.push_str(katakana_reading);
        s.push(MARK_OUTPUT_START);
        self.encode(&s)
    }

    /// Builds prompt token IDs following Nagamochi-v1 Stage 2 format:
    /// `[\uEE04 ref] [\uEE02 left_ctx (<=40 chars)] [\uEE07 right_ctx (<=40 chars)] \uEE00 KATA \uEE01`
    pub fn build_prompt(
        &self,
        reference_text: Option<&str>,
        left_context: &str,
        right_context: &str,
        katakana_reading: &str,
    ) -> Vec<u32> {
        self.build_prompt_with_injections(&[], reference_text, left_context, right_context, katakana_reading)
    }

    /// Encodes a committed history entry (with trailing EOS token 3).
    pub fn encode_history_entry(&self, katakana_reading: Option<&str>, surface: &str) -> Vec<u32> {
        let mut s = String::new();
        if let Some(rk) = katakana_reading {
            s.push(MARK_READING_START);
            s.push_str(rk);
            s.push(MARK_OUTPUT_START);
            s.push_str(surface);
        } else {
            s.push_str(surface);
        }
        let mut ids = self.encode(&s);
        ids.push(EOS_ID);
        ids
    }
}

fn gpt2_byte_maps() -> ([char; 256], FxHashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = FxHashMap::with_capacity_and_hasher(256, Default::default());
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}
