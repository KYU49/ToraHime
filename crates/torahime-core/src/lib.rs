pub mod symbol_width;
pub mod typo;

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use thiserror::Error;
pub use symbol_width::{InputState, SymbolWidthConfig, WidthRule};
use torahime_layout::{
    cycle_kana_modifier, romaji_to_hiragana, FlickDirection, GlideCandidate, KeyAction,
    LanguageHint, LayoutManager, TouchPoint,
};
use torahime_mitsume::{
    ensure_merged_span_edges, hira_to_kata, BoundaryConstraints, MitsumeEngine, MitsumeError,
};
use torahime_nagamochi::{NagamochiEngine, NagamochiError};
pub use typo::TypoLearner;

const MAX_COMPOSING_UNDO: usize = 32;
const MAX_COMMIT_UNDO: usize = 16;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("mitsume error: {0}")]
    Mitsume(#[from] MitsumeError),
    #[error("nagamochi error: {0}")]
    Nagamochi(#[from] NagamochiError),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineMode {
    TorahimeEngineOnly,
    Hybrid,
    MitsumeOnly,
    NagamochiOnly,
    LexiconOnly,
}

impl EngineMode {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "torahime_engine_only" | "torahime_engine" | "torahime" | "torahimeonly" => {
                Some(Self::TorahimeEngineOnly)
            }
            "hybrid" => Some(Self::Hybrid),
            "mitsume" | "mitsume_only" | "mitsumeonly" => Some(Self::MitsumeOnly),
            "nagamochi" | "nagamochi_only" | "nagamochionly" => Some(Self::NagamochiOnly),
            "lexicon" | "lexicon_only" | "lexicononly" | "fallback" => Some(Self::LexiconOnly),
            _ => None,
        }
    }

    pub fn is_rwkv_direct(self) -> bool {
        matches!(self, Self::TorahimeEngineOnly | Self::NagamochiOnly)
    }
}

/// Configurable Glide (swipe) typing behaviors (all enabled by default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlideConfig {
    #[serde(default = "default_true")]
    pub auto_space: bool,
    #[serde(default = "default_true")]
    pub auto_capitalize_first: bool,
    #[serde(default = "default_true")]
    pub backspace_delete_word: bool,
}

fn default_true() -> bool {
    true
}

impl Default for GlideConfig {
    fn default() -> Self {
        Self {
            auto_space: true,
            auto_capitalize_first: true,
            backspace_delete_word: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QwertyInputSource {
    None,
    Romaji,
    EnglishGlide,
    JapaneseGlide,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridConfig {
    pub mitsume_weight: f32,
    pub nagamochi_weight: f32,
    /// Skip Nagamochi rescoring in Hybrid mode for very short readings unless history exists.
    pub min_reading_chars_for_rescore: usize,
    pub max_rescore_candidates: usize,
    /// Latency budget (ms) for Nagamochi generation in NagamochiOnly mode.
    pub nagamochi_budget_ms: u64,
    /// When Mitsume neural is confident by at least this margin and no history/right-context exists,
    /// skip Nagamochi rescoring in Hybrid mode to keep live typing ultra-responsive.
    pub confidence_skip_margin: f32,
}

impl Default for HybridConfig {
    fn default() -> Self {
        Self {
            mitsume_weight: 0.45,
            nagamochi_weight: 0.55,
            min_reading_chars_for_rescore: 2,
            max_rescore_candidates: 8,
            nagamochi_budget_ms: 250,
            confidence_skip_margin: 4.5,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveSegment {
    pub reading_start: usize,
    pub reading_end: usize,
    pub reading: String,
    pub surface: String,
    pub display_start: usize,
    pub display_end: usize,
    #[serde(default)]
    pub locked: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockedSegment {
    pub reading_start: usize,
    pub reading_end: usize,
    pub reading: String,
    pub surface: String,
    pub user_locked: bool,
}

#[derive(Debug, Clone)]
struct ComposingSnapshot {
    reading: String,
    raw_romaji: String,
    cursor_pos: usize,
    constraints: BoundaryConstraints,
    display_pinned: BTreeSet<usize>,
    display_forbidden: BTreeSet<usize>,
    overrides: FxHashMap<(usize, usize), String>,
    locked_prefix: Vec<LockedSegment>,
    human_boundary_positions: BTreeSet<usize>,
    has_explicit_correction: bool,
    english_suggestion: Option<String>,
    glide_word_spans: Vec<(usize, usize)>,
    last_qwerty_source: QwertyInputSource,
    standalone_i_span: Option<(usize, usize, bool)>,
    last_state: LiveConversionState,
}

#[derive(Debug, Clone)]
struct LastCommitSnapshot {
    #[allow(dead_code)]
    committed_text: String,
    prev_left_context: String,
    composing: ComposingSnapshot,
    undo_stack: Vec<ComposingSnapshot>,
    last_state: LiveConversionState,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateItem {
    pub text: String,
    pub score: f32,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveConversionState {
    pub mode: EngineMode,
    pub reading: String,
    pub raw_romaji: String,
    pub display_text: String,
    /// Format with `|` at active segment boundaries for debugging / compact rendering.
    pub segmented_text: String,
    pub segments: Vec<LiveSegment>,
    pub used_mitsume_neural: bool,
    pub used_nagamochi: bool,
    pub used_correction_rag: bool,
    pub latency_us: u64,
    pub english_suggestion: Option<String>,
    #[serde(default)]
    pub cursor_reading_pos: usize,
    #[serde(default)]
    pub cursor_display_pos: usize,
    #[serde(default)]
    pub frozen_reading_len: usize,
}

/// Unified ToraHime IME Engine orchestrating torahime-engine, Mitsume, Nagamochi (RWKV-7),
/// bidirectional context, `|` boundary editing, in-composing cursor editing,
/// stable prefix auto-freeze, undo/reconversion, and adaptive layouts/glide.
pub struct ToraHimeEngine {
    pub mode: EngineMode,
    pub hybrid_cfg: HybridConfig,
    pub glide_cfg: GlideConfig,
    pub mitsume: MitsumeEngine,
    pub nagamochi: Option<NagamochiEngine>,
    pub torahime_engine: Option<NagamochiEngine>,
    pub layouts: LayoutManager,
    pub symbol_width: SymbolWidthConfig,
    pub typo_learner: TypoLearner,
    pub raw_romaji: String,
    pub reading: String,
    pub cursor_pos: usize,
    pub left_context: String,
    pub right_context: String,
    pub constraints: BoundaryConstraints,
    pub display_pinned: BTreeSet<usize>,
    pub display_forbidden: BTreeSet<usize>,
    pub overrides: FxHashMap<(usize, usize), String>,
    pub locked_prefix: Vec<LockedSegment>,
    prev_active_segments: Vec<(usize, usize, String)>,
    human_boundary_positions: BTreeSet<usize>,
    glide_word_spans: Vec<(usize, usize)>,
    last_qwerty_source: QwertyInputSource,
    standalone_i_span: Option<(usize, usize, bool)>,
    composing_undo_stack: Vec<ComposingSnapshot>,
    commit_undo_stack: Vec<LastCommitSnapshot>,
    last_deleted_char: Option<(char, Instant)>,
    last_glide_alternates: Vec<String>,
    last_typo_map: FxHashMap<String, String>,
    incognito: bool,
    pub auto_cursor_inside_brackets: bool,
    pub has_explicit_correction: bool,
    pub english_suggestion: Option<String>,
    pub last_state: LiveConversionState,
}

impl Default for ToraHimeEngine {
    fn default() -> Self {
        Self::new_fallback()
    }
}

impl ToraHimeEngine {
    pub fn new_fallback() -> Self {
        Self {
            mode: EngineMode::TorahimeEngineOnly,
            hybrid_cfg: HybridConfig::default(),
            glide_cfg: GlideConfig::default(),
            mitsume: MitsumeEngine::fallback_only(),
            nagamochi: None,
            torahime_engine: None,
            layouts: LayoutManager::default(),
            symbol_width: SymbolWidthConfig::default(),
            typo_learner: TypoLearner::default(),
            raw_romaji: String::new(),
            reading: String::new(),
            cursor_pos: 0,
            left_context: String::new(),
            right_context: String::new(),
            constraints: BoundaryConstraints::default(),
            display_pinned: BTreeSet::new(),
            display_forbidden: BTreeSet::new(),
            overrides: FxHashMap::default(),
            locked_prefix: Vec::new(),
            prev_active_segments: Vec::new(),
            human_boundary_positions: BTreeSet::new(),
            glide_word_spans: Vec::new(),
            last_qwerty_source: QwertyInputSource::None,
            standalone_i_span: None,
            composing_undo_stack: Vec::new(),
            commit_undo_stack: Vec::new(),
            last_deleted_char: None,
            last_glide_alternates: Vec::new(),
            last_typo_map: FxHashMap::default(),
            incognito: false,
            auto_cursor_inside_brackets: true,
            has_explicit_correction: false,
            english_suggestion: None,
            last_state: LiveConversionState {
                mode: EngineMode::TorahimeEngineOnly,
                reading: String::new(),
                raw_romaji: String::new(),
                display_text: String::new(),
                segmented_text: String::new(),
                segments: Vec::new(),
                used_mitsume_neural: false,
                used_nagamochi: false,
                used_correction_rag: false,
                latency_us: 0,
                english_suggestion: None,
                cursor_reading_pos: 0,
                cursor_display_pos: 0,
                frozen_reading_len: 0,
            },
        }
    }

    pub fn load_mitsume_bundle(&mut self, dir: &Path, n_threads: Option<usize>) -> Result<(), CoreError> {
        let prev_user = std::mem::take(&mut self.mitsume.user_lexicon);
        let prev_addon = std::mem::take(&mut self.mitsume.addon_lexicon);
        match MitsumeEngine::load_bundle(dir, n_threads) {
            Ok(mut m) => {
                m.user_lexicon = prev_user;
                m.addon_lexicon = prev_addon;
                self.mitsume = m;
                Ok(())
            }
            Err(e) => {
                self.mitsume.user_lexicon = prev_user;
                self.mitsume.addon_lexicon = prev_addon;
                Err(CoreError::Mitsume(e))
            }
        }
    }

    pub fn load_lexicon_file(&mut self, path: &Path) -> Result<(), CoreError> {
        self.mitsume.load_lexicon_file(path)?;
        Ok(())
    }

    pub fn set_addon_dict_files(&mut self, paths: &[&Path]) -> usize {
        self.mitsume.addon_lexicon.clear();
        let mut total = 0usize;
        for p in paths {
            if p.exists() {
                if let Ok(cnt) = self.mitsume.addon_lexicon.load_tsv_file(p) {
                    total += cnt;
                }
            }
        }
        total
    }

    pub fn load_nagamochi_gguf(
        &mut self,
        path: &Path,
        repack_q8: bool,
        max_snapshots: usize,
        n_threads: Option<usize>,
    ) -> Result<(), CoreError> {
        let mut eng = NagamochiEngine::load_gguf(path, repack_q8, max_snapshots, n_threads)?;
        eng.set_incognito(self.incognito);
        self.nagamochi = Some(eng);
        Ok(())
    }

    pub fn load_torahime_engine_gguf(
        &mut self,
        path: &Path,
        repack_q8: bool,
        max_snapshots: usize,
        n_threads: Option<usize>,
    ) -> Result<(), CoreError> {
        let mut eng = NagamochiEngine::load_gguf(path, repack_q8, max_snapshots, n_threads)?;
        eng.set_incognito(self.incognito);
        self.torahime_engine = Some(eng);
        Ok(())
    }

    pub fn load_nagamochi_safetensors_dir(
        &mut self,
        dir: &Path,
        max_snapshots: usize,
        n_threads: Option<usize>,
    ) -> Result<(), CoreError> {
        let mut eng = NagamochiEngine::load_safetensors_dir(dir, max_snapshots, n_threads)?;
        eng.set_incognito(self.incognito);
        self.nagamochi = Some(eng);
        Ok(())
    }

    pub fn set_mode(&mut self, mode: EngineMode) {
        self.mode = mode;
    }

    pub fn is_mitsume_loaded(&self) -> bool {
        self.mitsume.is_neural_loaded()
    }

    pub fn is_mitsume_dict_loaded(&self) -> bool {
        self.mitsume.has_full_dict()
    }

    pub fn is_nagamochi_loaded(&self) -> bool {
        self.nagamochi.is_some()
    }

    pub fn is_torahime_engine_loaded(&self) -> bool {
        self.torahime_engine.is_some()
    }

    pub fn is_rwkv_direct_loaded(&self) -> bool {
        (self.mode == EngineMode::TorahimeEngineOnly && self.torahime_engine.is_some())
            || (self.mode == EngineMode::NagamochiOnly && self.nagamochi.is_some())
    }

    pub fn drop_last_commit_snapshot(&mut self) -> bool {
        self.commit_undo_stack.pop().is_some()
    }

    pub fn clear_commit_history(&mut self) {
        self.commit_undo_stack.clear();
    }

    pub fn update_surrounding_text(&mut self, left: &str, right: &str) {
        self.left_context = left.to_string();
        self.right_context = right.to_string();
    }

    pub fn prewarm_context_cancellable(&mut self, cancel: Option<&AtomicBool>) -> bool {
        if !self.reading.is_empty() {
            return false;
        }
        let left = &self.left_context;
        let right = &self.right_context;
        match self.mode {
            EngineMode::TorahimeEngineOnly => {
                if let Some(ref mut te) = self.torahime_engine {
                    te.prewarm_context_cancellable(left, right, cancel)
                } else {
                    false
                }
            }
            EngineMode::NagamochiOnly => {
                if let Some(ref mut ng) = self.nagamochi {
                    ng.prewarm_context_cancellable(left, right, cancel)
                } else {
                    false
                }
            }
            EngineMode::Hybrid => {
                if let Some(ref mut ng) = self.nagamochi {
                    ng.prewarm_context_cancellable(left, right, cancel)
                } else if let Some(ref mut te) = self.torahime_engine {
                    te.prewarm_context_cancellable(left, right, cancel)
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn unfreeze_from(&mut self, r_pos: usize) {
        self.locked_prefix.retain(|seg| seg.reading_end <= r_pos);
        self.prev_active_segments.clear();
    }

    fn shift_constraints_and_overrides(&mut self, at: usize, delta: isize) {
        if delta == 0 {
            return;
        }
        let shift_set = |set: &mut BTreeSet<usize>| {
            let mut next = BTreeSet::new();
            for &p in set.iter() {
                if delta > 0 {
                    let d = delta as usize;
                    if p >= at {
                        next.insert(p + d);
                    } else {
                        next.insert(p);
                    }
                } else {
                    // Deletion of single char at `at`: drop boundary at `at + 1` (merged end).
                    if p <= at {
                        next.insert(p);
                    } else if p > at + 1 {
                        next.insert(p - 1);
                    }
                }
            }
            *set = next;
        };
        shift_set(&mut self.constraints.pinned);
        shift_set(&mut self.constraints.forbidden);
        shift_set(&mut self.human_boundary_positions);

        let mut next_ov = FxHashMap::default();
        for ((s, e), surf) in self.overrides.drain() {
            if delta > 0 {
                let d = delta as usize;
                if e <= at {
                    next_ov.insert((s, e), surf);
                } else if s >= at {
                    next_ov.insert((s + d, e + d), surf);
                }
                // Drop overrides strictly spanning `at`.
            } else {
                // Deleting char at `at`: drop any override overlapping `[at, at + 1)`.
                if e <= at {
                    next_ov.insert((s, e), surf);
                } else if s > at {
                    next_ov.insert((s - 1, e - 1), surf);
                }
            }
        }
        self.overrides = next_ov;

        let mut next_spans = Vec::with_capacity(self.glide_word_spans.len());
        for (s, e) in self.glide_word_spans.drain(..) {
            if delta > 0 {
                let d = delta as usize;
                if e <= at {
                    next_spans.push((s, e));
                } else if s >= at {
                    next_spans.push((s + d, e + d));
                }
            } else if e <= at {
                next_spans.push((s, e));
            } else if s > at {
                next_spans.push((s - 1, e - 1));
            } else if e > s + 1 {
                next_spans.push((s, e - 1));
            }
        }
        self.glide_word_spans = next_spans;

        if let Some((is, ie, is_en)) = self.standalone_i_span {
            self.standalone_i_span = if delta > 0 {
                let d = delta as usize;
                if ie <= at {
                    Some((is, ie, is_en))
                } else if is >= at {
                    Some((is + d, ie + d, is_en))
                } else {
                    None
                }
            } else if ie <= at {
                Some((is, ie, is_en))
            } else if is > at {
                Some((is - 1, ie - 1, is_en))
            } else {
                None
            };
        }
    }

    fn capture_composing_snapshot(&self) -> ComposingSnapshot {
        ComposingSnapshot {
            reading: self.reading.clone(),
            raw_romaji: self.raw_romaji.clone(),
            cursor_pos: self.cursor_pos,
            constraints: self.constraints.clone(),
            display_pinned: self.display_pinned.clone(),
            display_forbidden: self.display_forbidden.clone(),
            overrides: self.overrides.clone(),
            locked_prefix: self.locked_prefix.clone(),
            human_boundary_positions: self.human_boundary_positions.clone(),
            has_explicit_correction: self.has_explicit_correction,
            english_suggestion: self.english_suggestion.clone(),
            glide_word_spans: self.glide_word_spans.clone(),
            last_qwerty_source: self.last_qwerty_source,
            standalone_i_span: self.standalone_i_span,
            last_state: self.last_state.clone(),
        }
    }

    fn push_undo_snapshot(&mut self) {
        let snap = self.capture_composing_snapshot();
        if self.composing_undo_stack.len() >= MAX_COMPOSING_UNDO {
            self.composing_undo_stack.remove(0);
        }
        self.composing_undo_stack.push(snap);
    }

    fn restore_composing_snapshot(&mut self, snap: ComposingSnapshot) {
        self.reading = snap.reading;
        self.raw_romaji = snap.raw_romaji;
        self.cursor_pos = snap.cursor_pos;
        self.constraints = snap.constraints;
        self.display_pinned = snap.display_pinned;
        self.display_forbidden = snap.display_forbidden;
        self.overrides = snap.overrides;
        self.locked_prefix = snap.locked_prefix;
        self.human_boundary_positions = snap.human_boundary_positions;
        self.has_explicit_correction = snap.has_explicit_correction;
        self.english_suggestion = snap.english_suggestion;
        self.glide_word_spans = snap.glide_word_spans;
        self.last_qwerty_source = snap.last_qwerty_source;
        self.standalone_i_span = snap.standalone_i_span;
        self.prev_active_segments.clear();
    }

    pub fn set_reading(&mut self, reading: &str) {
        self.reading = reading.to_string();
        self.cursor_pos = self.reading.chars().count();
        self.raw_romaji.clear();
        self.constraints.clear();
        self.display_pinned.clear();
        self.display_forbidden.clear();
        self.overrides.clear();
        self.locked_prefix.clear();
        self.prev_active_segments.clear();
        self.human_boundary_positions.clear();
        self.glide_word_spans.clear();
        self.last_qwerty_source = QwertyInputSource::None;
        self.standalone_i_span = None;
        self.composing_undo_stack.clear();
        self.commit_undo_stack.clear();
        self.has_explicit_correction = false;
        self.english_suggestion = None;
    }

    fn append_kana_inner(&mut self, text: &str, push_undo: bool) {
        if !text.is_empty() && push_undo {
            self.push_undo_snapshot();
            if !self.incognito && text.chars().count() == 1 {
                if let (Some(intended), Some((deleted, ts))) =
                    (text.chars().next(), self.last_deleted_char.take())
                {
                    if ts.elapsed().as_millis() <= 1500
                        && typo::is_same_or_adjacent_kana(deleted, intended)
                    {
                        self.typo_learner.record_char_slip(deleted, intended);
                    }
                }
            } else {
                self.last_deleted_char = None;
            }
        }
        let r_len = self.reading.chars().count();
        self.cursor_pos = self.cursor_pos.min(r_len);
        let insert_start = self.cursor_pos;
        if self.cursor_pos >= r_len {
            self.reading.push_str(text);
            self.cursor_pos = self.reading.chars().count();
        } else {
            let ins_chars = text.chars().count();
            let byte_idx = char_to_byte_idx(&self.reading, self.cursor_pos);
            self.reading.insert_str(byte_idx, text);
            self.raw_romaji.clear();
            self.unfreeze_from(self.cursor_pos);
            self.shift_constraints_and_overrides(self.cursor_pos, ins_chars as isize);
            self.display_pinned.clear();
            self.display_forbidden.clear();
            self.cursor_pos += ins_chars;
        }
        if self.auto_cursor_inside_brackets {
            if is_matched_bracket_pair_str(text) {
                let split_pos = insert_start + 1;
                self.cursor_pos = split_pos;
                self.constraints.forbidden.remove(&split_pos);
                self.constraints.pinned.insert(split_pos);
            } else if text.chars().count() == 1 && insert_start > 0 {
                let ch = text.chars().next().unwrap();
                if let Some((open, close, false)) = matching_bracket_pair(ch) {
                    let chars_after: Vec<char> = self.reading.chars().collect();
                    if chars_after.get(insert_start - 1) == Some(&open)
                        && chars_after.get(insert_start + 1) != Some(&close)
                    {
                        self.cursor_pos = insert_start;
                    }
                }
            }
        }
        self.english_suggestion = None;
        self.last_glide_alternates.clear();
    }

    pub fn append_kana(&mut self, text: &str) {
        self.standalone_i_span = None;
        self.last_qwerty_source = QwertyInputSource::None;
        self.append_kana_inner(text, true);
    }

    fn is_preceded_by_english_glide_context(&self) -> bool {
        if self.last_qwerty_source == QwertyInputSource::EnglishGlide {
            return true;
        }
        let before = if self.cursor_pos > 0 {
            let b = char_to_byte_idx(&self.reading, self.cursor_pos);
            self.reading[..b].trim_end_matches(|c| c == ' ' || c == '\t')
        } else {
            self.left_context.trim_end_matches(|c| c == ' ' || c == '\t')
        };
        if before.is_empty() {
            return false;
        }
        let mut ascii_word_len = 0usize;
        let mut last_ch = None;
        for c in before.chars().rev() {
            if c.is_ascii_alphabetic() {
                if last_ch.is_none() {
                    last_ch = Some(c);
                }
                ascii_word_len += 1;
            } else {
                break;
            }
        }
        ascii_word_len >= 2 || (ascii_word_len == 1 && last_ch == Some('I'))
    }

    fn needs_auto_space_before_english(&self) -> bool {
        if !self.glide_cfg.auto_space {
            return false;
        }
        let prev = if self.cursor_pos > 0 {
            let b = char_to_byte_idx(&self.reading, self.cursor_pos);
            self.reading[..b].chars().last()
        } else {
            self.left_context.chars().last()
        };
        prev.map_or(false, |c| {
            c.is_ascii_alphanumeric() || matches!(c, '.' | ',' | '!' | '?' | ':' | ';')
        })
    }

    fn is_sentence_start_before_cursor(&self) -> bool {
        let mut combined = String::with_capacity(self.left_context.len() + self.reading.len());
        combined.push_str(&self.left_context);
        let b = char_to_byte_idx(&self.reading, self.cursor_pos.min(self.reading.chars().count()));
        combined.push_str(&self.reading[..b]);
        let trimmed = combined.trim_end_matches(|c| c == ' ' || c == '\t');
        if trimmed.is_empty() {
            return true;
        }
        trimmed
            .chars()
            .last()
            .map_or(true, |c| matches!(c, '\n' | '.' | '!' | '?' | '。' | '！' | '？'))
    }

    fn replace_char_span_literal(&mut self, start: usize, end: usize, repl: &str) {
        let old_len = end.saturating_sub(start);
        let new_len = repl.chars().count();
        let delta = new_len as isize - old_len as isize;
        let sb = char_to_byte_idx(&self.reading, start);
        let eb = char_to_byte_idx(&self.reading, end);
        self.reading.replace_range(sb..eb, repl);
        if self.cursor_pos >= end {
            self.cursor_pos = (self.cursor_pos as isize + delta).max(0) as usize;
        } else if self.cursor_pos > start {
            self.cursor_pos = start + new_len;
        }
        self.unfreeze_from(start);
        if delta != 0 {
            self.shift_constraints_and_overrides(end, delta);
        }
    }

    pub fn append_romaji(&mut self, ch: &str) {
        if !ch.is_empty() {
            self.push_undo_snapshot();
        }
        let r_len = self.reading.chars().count();
        self.cursor_pos = self.cursor_pos.min(r_len);

        // Context-aware standalone QWERTY `i` -> `I` vs `い`.
        if ch == "i" || ch == "I" {
            let pending_consonant = if self.cursor_pos >= r_len && !self.raw_romaji.is_empty() {
                let mut trail = String::new();
                for c in self.raw_romaji.chars().rev() {
                    if c.is_ascii_alphabetic() {
                        trail.push(c);
                    } else {
                        break;
                    }
                    if trail.len() >= 3 {
                        break;
                    }
                }
                let trail_rev: String = trail.chars().rev().collect();
                let trial = format!("{trail_rev}i");
                let conv = romaji_to_hiragana(&trial);
                conv != format!("{}い", romaji_to_hiragana(&trail_rev)) && !conv.ends_with("い")
            } else {
                let b = char_to_byte_idx(&self.reading, self.cursor_pos);
                let prev_ascii = self.reading[..b].chars().last();
                if let Some(pc) = prev_ascii {
                    if pc.is_ascii_alphabetic() {
                        let trial = format!("{pc}i");
                        let conv = romaji_to_hiragana(&trial);
                        !conv.ends_with("い") && conv != trial
                    } else {
                        false
                    }
                } else {
                    false
                }
            };

            if !pending_consonant {
                if ch == "I" || self.is_preceded_by_english_glide_context() {
                    let prefix = if self.needs_auto_space_before_english() { " " } else { "" };
                    let ins = format!("{prefix}I");
                    self.raw_romaji.clear();
                    self.append_kana_inner(&ins, false);
                    let i_end = self.cursor_pos;
                    self.standalone_i_span = Some((i_end.saturating_sub(1), i_end, true));
                    self.last_qwerty_source = QwertyInputSource::EnglishGlide;
                    return;
                }
                // Romaji standalone `i` -> `い` (can retroactively flip to `I` on following English glide).
                if self.cursor_pos >= r_len && (!self.raw_romaji.is_empty() || self.reading.is_empty()) {
                    self.raw_romaji.push_str(ch);
                    self.reading = romaji_to_hiragana(&self.raw_romaji);
                    self.cursor_pos = self.reading.chars().count();
                } else {
                    self.raw_romaji.clear();
                    self.append_kana_inner("い", false);
                }
                let i_end = self.cursor_pos;
                self.standalone_i_span = Some((i_end.saturating_sub(1), i_end, false));
                self.last_qwerty_source = QwertyInputSource::Romaji;
                self.english_suggestion = None;
                return;
            }
        }

        // Standard Romaji input clears standalone `i` tracking.
        self.standalone_i_span = None;
        self.last_qwerty_source = QwertyInputSource::Romaji;

        if self.cursor_pos >= r_len && (!self.raw_romaji.is_empty() || self.reading.is_empty()) {
            self.raw_romaji.push_str(ch);
            self.reading = romaji_to_hiragana(&self.raw_romaji);
            self.cursor_pos = self.reading.chars().count();
            // Surface English hypothesis seamlessly when typing ASCII letters!
            if self.raw_romaji.chars().all(|c| c.is_ascii_alphabetic()) && self.raw_romaji.len() >= 2 {
                self.english_suggestion = Some(self.raw_romaji.clone());
            } else {
                self.english_suggestion = None;
            }
            return;
        }

        // Mid-composing (or tail after cursor move) QWERTY romaji insertion.
        self.raw_romaji.clear();
        let chars: Vec<char> = self.reading.chars().collect();
        let mut lookback = 0usize;
        while lookback < 2
            && self.cursor_pos > lookback
            && chars[self.cursor_pos - 1 - lookback].is_ascii_alphabetic()
        {
            lookback += 1;
        }
        let start_c = self.cursor_pos - lookback;
        let mut buf: String = chars[start_c..self.cursor_pos].iter().collect();
        buf.push_str(ch);
        let converted = romaji_to_hiragana(&buf);
        let conv_len = converted.chars().count();

        let s_byte = char_to_byte_idx(&self.reading, start_c);
        let e_byte = char_to_byte_idx(&self.reading, self.cursor_pos);
        self.reading.replace_range(s_byte..e_byte, &converted);
        self.unfreeze_from(start_c);
        let delta = conv_len as isize - lookback as isize;
        if delta > 0 {
            self.shift_constraints_and_overrides(self.cursor_pos, delta);
        } else if delta < 0 {
            for _ in 0..(-delta as usize) {
                self.shift_constraints_and_overrides(start_c, -1);
            }
        }
        self.display_pinned.clear();
        self.display_forbidden.clear();
        self.cursor_pos = start_c + conv_len;
        self.english_suggestion = None;
    }

    pub fn apply_modifier_cycle(&mut self) -> bool {
        let r_len = self.reading.chars().count();
        self.cursor_pos = self.cursor_pos.min(r_len);
        if self.cursor_pos == 0 {
            return false;
        }
        let target_idx = self.cursor_pos - 1;
        let s_byte = char_to_byte_idx(&self.reading, target_idx);
        let ch = match self.reading[s_byte..].chars().next() {
            Some(c) => c,
            None => return false,
        };
        if let Some(next) = cycle_kana_modifier(ch) {
            self.push_undo_snapshot();
            let e_byte = s_byte + ch.len_utf8();
            let mut buf = [0u8; 4];
            self.reading.replace_range(s_byte..e_byte, next.encode_utf8(&mut buf));
            self.raw_romaji.clear();
            self.unfreeze_from(target_idx);
            self.overrides.retain(|&(s, e), _| e <= target_idx || s > target_idx);
            return true;
        }
        false
    }

    pub fn backspace(&mut self) -> bool {
        let r_len = self.reading.chars().count();
        self.cursor_pos = self.cursor_pos.min(r_len);
        if self.cursor_pos == 0 {
            return false;
        }

        // Glide whole-word backspace (enabled by default).
        if self.glide_cfg.backspace_delete_word {
            if let Some(idx) = self
                .glide_word_spans
                .iter()
                .position(|&(s, e)| e == self.cursor_pos && s < e && e <= r_len)
            {
                self.push_undo_snapshot();
                let (s, e) = self.glide_word_spans.remove(idx);
                let del_len = e - s;
                let s_byte = char_to_byte_idx(&self.reading, s);
                let e_byte = char_to_byte_idx(&self.reading, e);
                self.reading.drain(s_byte..e_byte);
                self.raw_romaji.clear();
                self.cursor_pos = s;
                self.unfreeze_from(s);
                for _ in 0..del_len {
                    self.shift_constraints_and_overrides(s, -1);
                }
                let n = self.reading.chars().count();
                self.constraints.pinned.retain(|&p| p < n);
                self.constraints.forbidden.retain(|&p| p < n);
                self.human_boundary_positions.retain(|&p| p < n);
                self.display_pinned.clear();
                self.display_forbidden.clear();
                self.overrides.retain(|&(_, oe), _| oe <= n);
                self.english_suggestion = None;
                self.last_glide_alternates.clear();
                return true;
            }
        }

        if !self.raw_romaji.is_empty() && self.cursor_pos >= r_len {
            self.push_undo_snapshot();
            self.raw_romaji.pop();
            self.reading = romaji_to_hiragana(&self.raw_romaji);
            self.cursor_pos = self.reading.chars().count();
            if self.raw_romaji.len() < 2 {
                self.english_suggestion = None;
            }
            self.unfreeze_from(self.cursor_pos);
            let n = self.cursor_pos;
            self.constraints.pinned.retain(|&p| p < n);
            self.constraints.forbidden.retain(|&p| p < n);
            self.human_boundary_positions.retain(|&p| p < n);
            self.overrides.retain(|&(_, e), _| e <= n);
            self.glide_word_spans.retain(|&(_, e)| e <= n);
            if let Some((_, ie, _)) = self.standalone_i_span {
                if ie > n {
                    self.standalone_i_span = None;
                }
            }
            self.display_pinned.clear();
            self.display_forbidden.clear();
            true
        } else if !self.reading.is_empty() {
            self.push_undo_snapshot();
            let del_idx = self.cursor_pos - 1;
            let s_byte = char_to_byte_idx(&self.reading, del_idx);
            let e_byte = char_to_byte_idx(&self.reading, self.cursor_pos);
            if let Some(ch) = self.reading[s_byte..e_byte].chars().next() {
                self.last_deleted_char = Some((ch, Instant::now()));
            }
            self.reading.drain(s_byte..e_byte);
            self.raw_romaji.clear();
            self.cursor_pos = del_idx;
            let n = self.reading.chars().count();
            self.unfreeze_from(del_idx);
            self.shift_constraints_and_overrides(del_idx, -1);
            self.constraints.pinned.retain(|&p| p < n);
            self.constraints.forbidden.retain(|&p| p < n);
            self.human_boundary_positions.retain(|&p| p < n);
            self.display_pinned.clear();
            self.display_forbidden.clear();
            self.overrides.retain(|&(_, e), _| e <= n);
            true
        } else {
            false
        }
    }

    /// Moves the editing cursor inside the uncommitted composing reading without committing.
    pub fn move_cursor(&mut self, delta: isize) -> LiveConversionState {
        if self.reading.is_empty() {
            return self.last_state.clone();
        }
        if !self.raw_romaji.is_empty() {
            self.raw_romaji.clear();
        }
        let r_len = self.reading.chars().count();
        self.cursor_pos = (self.cursor_pos as isize)
            .saturating_add(delta)
            .clamp(0, r_len as isize) as usize;
        self.last_state.raw_romaji = self.raw_romaji.clone();
        self.last_state.cursor_reading_pos = self.cursor_pos;
        self.last_state.cursor_display_pos =
            map_reading_to_display_pos(&self.last_state.segments, self.cursor_pos);
        self.last_state.clone()
    }

    /// Repositions the composing cursor from a display character offset (e.g., user tapped inside composing span).
    pub fn set_cursor_by_display(&mut self, display_pos: usize) -> LiveConversionState {
        if self.reading.is_empty() {
            return self.last_state.clone();
        }
        let r_len = self.reading.chars().count();
        let next_r = map_display_to_reading_pos(&self.last_state.segments, display_pos, r_len);
        self.cursor_pos = next_r;
        if next_r < r_len && !self.raw_romaji.is_empty() {
            self.raw_romaji.clear();
        }
        self.last_state.raw_romaji = self.raw_romaji.clone();
        self.last_state.cursor_reading_pos = self.cursor_pos;
        self.last_state.cursor_display_pos =
            map_reading_to_display_pos(&self.last_state.segments, self.cursor_pos);
        self.last_state.clone()
    }

    pub fn handle_glide(&mut self, points: &[TouchPoint]) -> Vec<GlideCandidate> {
        let cands = self.layouts.glide.decode(points, 6);
        self.apply_glide_candidates(&cands);
        cands
    }

    pub fn apply_glide_candidates(&mut self, cands: &[GlideCandidate]) {
        self.apply_glide_candidates_with_options(cands, false, false);
    }

    pub fn apply_glide_candidates_with_options(
        &mut self,
        cands: &[GlideCandidate],
        prefer_english: bool,
        force_capitalize: bool,
    ) {
        let chosen = if prefer_english {
            cands
                .iter()
                .find(|c| c.lang == LanguageHint::English)
                .or_else(|| cands.first())
        } else {
            cands.first()
        };
        let Some(top) = chosen else {
            return;
        };
        let alternates: Vec<String> = cands
            .iter()
            .filter(|c| c.text != top.text)
            .map(|c| c.text.clone())
            .collect();

        match top.lang {
            LanguageHint::JapaneseKana => {
                self.push_undo_snapshot();
                // Retroactively flip standalone `I` back to `い` if followed by a Japanese glide.
                if let Some((is, ie, true)) = self.standalone_i_span {
                    if ie == self.cursor_pos && ie <= self.reading.chars().count() {
                        let sb = char_to_byte_idx(&self.reading, is);
                        let eb = char_to_byte_idx(&self.reading, ie);
                        if &self.reading[sb..eb] == "I" {
                            self.replace_char_span_literal(is, ie, "い");
                        }
                    }
                }
                let span_start = self.cursor_pos;
                self.raw_romaji.clear();
                self.append_kana_inner(&top.text, false);
                let span_end = self.cursor_pos;
                if span_end > span_start {
                    self.glide_word_spans.push((span_start, span_end));
                }
                if let Some(en) = cands
                    .iter()
                    .find(|c| c.lang == LanguageHint::English && top.score - c.score <= 1.2)
                {
                    self.english_suggestion = Some(en.text.clone());
                }
                self.last_glide_alternates = alternates;
                self.standalone_i_span = None;
                self.last_qwerty_source = QwertyInputSource::JapaneseGlide;
            }
            LanguageHint::English => {
                self.push_undo_snapshot();
                // Retroactively flip sentence-initial standalone `い` -> `I` when followed by an English glide!
                let mut replaced_initial_i = false;
                if let Some((is, ie, false)) = self.standalone_i_span {
                    if ie == self.cursor_pos && ie <= self.reading.chars().count() {
                        let sb = char_to_byte_idx(&self.reading, is);
                        let eb = char_to_byte_idx(&self.reading, ie);
                        if &self.reading[sb..eb] == "い" {
                            self.replace_char_span_literal(is, ie, "I");
                            replaced_initial_i = true;
                        }
                    }
                }

                let mut word = top.text.clone();
                let is_start = self.is_sentence_start_before_cursor();
                let should_cap = force_capitalize
                    || word == "i"
                    || word.starts_with("i'")
                    || (self.glide_cfg.auto_capitalize_first && is_start && !replaced_initial_i);
                if should_cap {
                    word = capitalize_first_ascii(&word);
                }

                let needs_space = self.needs_auto_space_before_english() || replaced_initial_i;
                let insert = if needs_space && self.glide_cfg.auto_space {
                    format!(" {word}")
                } else {
                    word
                };
                let span_start = self.cursor_pos;
                self.raw_romaji.clear();
                self.append_kana_inner(&insert, false);
                let span_end = self.cursor_pos;
                if span_end > span_start {
                    self.glide_word_spans.push((span_start, span_end));
                }
                self.english_suggestion = None;
                self.last_glide_alternates = alternates;
                self.standalone_i_span = None;
                self.last_qwerty_source = QwertyInputSource::EnglishGlide;
            }
        }
    }

    pub fn handle_12key_touch(
        &mut self,
        key_id: &str,
        touch_x: f32,
        touch_y: f32,
        dx: f32,
        dy: f32,
    ) -> Option<KeyAction> {
        let dir = self.layouts.distortion_12key.resolve_flick_direction(key_id, dx, dy);
        let key = self.layouts.twelve_key.find_key(key_id)?;
        let action = if let Some(ref fm) = key.flick {
            fm.get(dir)
                .cloned()
                .or_else(|| if dir == FlickDirection::Center { Some(key.tap.clone()) } else { None })
        } else if dir == FlickDirection::Center {
            Some(key.tap.clone())
        } else {
            None
        }?;
        self.layouts.distortion_12key.record_confirmed_stroke(
            &self.layouts.twelve_key,
            key_id,
            touch_x,
            touch_y,
            dir,
            dx,
            dy,
        );
        Some(action)
    }

    /// Read-only flick direction lookup for live drag petal preview (does not mutate EMA stats).
    pub fn resolve_12key_flick_dir(&self, key_id: &str, dx: f32, dy: f32) -> FlickDirection {
        self.layouts.distortion_12key.resolve_flick_direction(key_id, dx, dy)
    }

    /// Fast keystroke conversion:
    /// - In RWKV-direct modes (`TorahimeEngineOnly` / `NagamochiOnly`) with a loaded model, carries
    ///   over already-converted prefix/suffix segments and leaves only newly edited spans verbatim
    ///   so there is zero flicker from a different lexicon converter.
    /// - Otherwise uses MitsumePruner + CRF Viterbi only (skips 6L CharLM & Nagamochi).
    pub fn convert_live_fast(&mut self) -> LiveConversionState {
        if self.is_rwkv_direct_loaded() {
            return self.convert_rwkv_carryover_preview(false);
        }
        self.convert_live_with_mode(false, None)
            .unwrap_or_else(|| self.last_state.clone())
    }

    /// Second-stage cancellable refinement running full Mitsume CharLM + Nagamochi (when enabled).
    /// Returns `None` if cancelled mid-flight (leaving `locked_prefix`, `prev_active_segments`, and `last_state` intact).
    pub fn refine_live_cancellable(&mut self, cancel: Option<&AtomicBool>) -> Option<LiveConversionState> {
        if self.reading.is_empty() {
            return Some(self.convert_live_fast());
        }
        let r_len = self.reading.chars().count();
        if r_len == 1 && self.overrides.is_empty() && self.locked_prefix.is_empty() {
            return Some(self.last_state.clone());
        }
        if self.mode == EngineMode::LexiconOnly {
            return Some(self.last_state.clone());
        }
        if self.mode == EngineMode::MitsumeOnly && !self.mitsume.is_neural_loaded() {
            return Some(self.last_state.clone());
        }
        self.convert_live_with_mode(true, cancel)
    }

    /// Second-stage refinement using full Mitsume CharLM + Nagamochi.
    pub fn refine_live_nagamochi(&mut self) -> LiveConversionState {
        self.refine_live_cancellable(None)
            .unwrap_or_else(|| self.last_state.clone())
    }

    /// Executes real-time conversion according to active `EngineMode`.
    pub fn convert_live(&mut self) -> LiveConversionState {
        self.convert_live_with_mode(true, None)
            .unwrap_or_else(|| self.last_state.clone())
    }

    #[allow(clippy::too_many_arguments)]
    fn convert_rwkv_gap_with_constraints(
        &mut self,
        use_torahime_engine: bool,
        gap_reading: &str,
        gap_left_ctx: &str,
        gap_right_ctx: &str,
        local_constraints: &BoundaryConstraints,
        cancel: Option<&AtomicBool>,
    ) -> Option<(Vec<(usize, usize, String, String)>, bool, bool, bool)> {
        let g_chars: Vec<char> = gap_reading.chars().collect();
        let g_len = g_chars.len();
        if g_len == 0 {
            return Some((Vec::new(), false, false, false));
        }

        let mut split_points = Vec::with_capacity(local_constraints.pinned.len() + 2);
        split_points.push(0usize);
        for &p in local_constraints.pinned.range(1..g_len) {
            split_points.push(p);
        }
        split_points.push(g_len);

        let mut cur_left = gap_left_ctx.to_string();
        let mut out_segs: Vec<(usize, usize, String, String)> = Vec::new();
        let mut used_mitsume_neural = false;
        let mut used_nagamochi = false;
        let mut used_rag = false;
        let empty_display_set = BTreeSet::new();

        for win in split_points.windows(2) {
            if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                return None;
            }
            let sub_start = win[0];
            let sub_end = win[1];
            if sub_end <= sub_start {
                continue;
            }
            let sub_reading: String = g_chars[sub_start..sub_end].iter().collect();
            let sub_len = sub_end - sub_start;
            let mut sub_bc = BoundaryConstraints::default();
            for &f in local_constraints.forbidden.range((sub_start + 1)..sub_end) {
                sub_bc.forbidden.insert(f - sub_start);
            }
            let sub_right = if sub_end == g_len { gap_right_ctx } else { "" };

            let exact_user_special = if use_torahime_engine {
                self.mitsume
                    .user_lexicon
                    .lookup(&sub_reading)
                    .iter()
                    .find(|(surf, _)| {
                        !self.mitsume.user_lexicon.is_suppressed(&sub_reading, surf)
                            && (surf.contains('@')
                                || surf.contains("://")
                                || surf.chars().any(|c| {
                                    !('\u{3040}'..='\u{30FF}').contains(&c)
                                        && !('\u{3400}'..='\u{9FFF}').contains(&c)
                                        && !c.is_ascii_alphanumeric()
                                }))
                    })
                    .map(|(surf, _)| surf.clone())
            } else {
                None
            };

            let has_kana = sub_reading.chars().any(|c| {
                ('\u{3041}'..='\u{309F}').contains(&c)
                    || ('\u{30A1}'..='\u{30FA}').contains(&c)
            });
            let target_rwkv_loaded = if use_torahime_engine {
                self.torahime_engine.is_some()
            } else {
                self.nagamochi.is_some()
            };

            let sub_segs: Vec<(usize, usize, String, String)> =
                if let Some(direct_surf) = exact_user_special {
                    vec![(0, sub_len, sub_reading.clone(), direct_surf)]
                } else if has_kana && target_rwkv_loaded {
                    let kata = hira_to_kata(&sub_reading);
                    let gen = if use_torahime_engine {
                        let injections = collect_dict_injections(
                            &sub_reading,
                            &self.mitsume.dict,
                            &self.mitsume.user_lexicon,
                            &self.mitsume.addon_lexicon,
                        );
                        let te = self.torahime_engine.as_mut().unwrap();
                        te.generate_cancellable_with_injections(
                            &kata,
                            &cur_left,
                            sub_right,
                            &injections,
                            sub_len * 3 + 8,
                            self.hybrid_cfg.nagamochi_budget_ms,
                            cancel,
                        )?
                    } else {
                        let ng = self.nagamochi.as_mut().unwrap();
                        ng.generate_cancellable(
                            &kata,
                            &cur_left,
                            sub_right,
                            sub_len * 3 + 8,
                            self.hybrid_cfg.nagamochi_budget_ms,
                            cancel,
                        )?
                    };
                    let suppressed = use_torahime_engine
                        && !gen.text.is_empty()
                        && self.mitsume.user_lexicon.is_suppressed(&sub_reading, &gen.text);
                    if !gen.text.is_empty() && !suppressed {
                        let raw_segs = segment_surface_with_reading(
                            &sub_reading,
                            &gen.text,
                            &empty_display_set,
                            &empty_display_set,
                        );
                        if !sub_bc.forbidden.is_empty()
                            && violates_forbidden_reading_boundaries(&raw_segs, &sub_bc.forbidden)
                        {
                            let conv = self.mitsume.convert_with_options(
                                &sub_reading,
                                &cur_left,
                                sub_right,
                                &sub_bc,
                                1,
                                true,
                                torahime_mitsume::config::MAX_CONTEXT,
                                cancel,
                            )?;
                            let mitsume_segs: Vec<(usize, usize, String, String)> = conv
                                .candidates
                                .first()
                                .map(|c| {
                                    c.segments
                                        .iter()
                                        .map(|s| {
                                            (
                                                s.reading_start,
                                                s.reading_end,
                                                s.reading.clone(),
                                                s.surface.clone(),
                                            )
                                        })
                                        .collect()
                                })
                                .unwrap_or_default();
                            let mitsume_surface: String =
                                mitsume_segs.iter().map(|s| s.3.as_str()).collect();
                            if !mitsume_segs.is_empty()
                                && (mitsume_surface != sub_reading
                                    || !violates_forbidden_reading_boundaries(
                                        &mitsume_segs,
                                        &sub_bc.forbidden,
                                    ))
                            {
                                used_mitsume_neural |= conv.used_neural;
                                enforce_forbidden_reading_boundaries(
                                    mitsume_segs,
                                    &sub_bc.forbidden,
                                )
                            } else {
                                used_nagamochi = true;
                                used_rag |= gen.used_correction_rag;
                                enforce_forbidden_reading_boundaries(raw_segs, &sub_bc.forbidden)
                            }
                        } else {
                            used_nagamochi = true;
                            used_rag |= gen.used_correction_rag;
                            raw_segs
                        }
                    } else {
                        let conv = self.mitsume.convert_with_options(
                            &sub_reading,
                            &cur_left,
                            sub_right,
                            &sub_bc,
                            1,
                            true,
                            torahime_mitsume::config::MAX_CONTEXT,
                            cancel,
                        )?;
                        used_mitsume_neural |= conv.used_neural;
                        let m_segs = conv
                            .candidates
                            .first()
                            .map(|c| {
                                c.segments
                                    .iter()
                                    .map(|s| {
                                        (
                                            s.reading_start,
                                            s.reading_end,
                                            s.reading.clone(),
                                            s.surface.clone(),
                                        )
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        enforce_forbidden_reading_boundaries(m_segs, &sub_bc.forbidden)
                    }
                } else {
                    let conv = self.mitsume.convert_with_options(
                        &sub_reading,
                        &cur_left,
                        sub_right,
                        &sub_bc,
                        1,
                        true,
                        torahime_mitsume::config::MAX_CONTEXT,
                        cancel,
                    )?;
                    used_mitsume_neural |= conv.used_neural;
                    let m_segs = conv
                        .candidates
                        .first()
                        .map(|c| {
                            c.segments
                                .iter()
                                .map(|s| {
                                    (
                                        s.reading_start,
                                        s.reading_end,
                                        s.reading.clone(),
                                        s.surface.clone(),
                                    )
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    enforce_forbidden_reading_boundaries(m_segs, &sub_bc.forbidden)
                };

            for (rs, re, r, s) in sub_segs {
                cur_left.push_str(&s);
                out_segs.push((rs + sub_start, re + sub_start, r, s));
            }
        }

        Some((out_segs, used_mitsume_neural, used_nagamochi, used_rag))
    }

    #[allow(clippy::too_many_arguments)]
    fn convert_gap_with_mode(
        &mut self,
        gap_reading: &str,
        gap_start: usize,
        gap_left_ctx: &str,
        gap_right_ctx: &str,
        local_constraints: &BoundaryConstraints,
        allow_heavy: bool,
        cancel: Option<&AtomicBool>,
    ) -> Option<(Vec<(usize, usize, String, String)>, bool, bool, bool)> {
        let g_len = gap_reading.chars().count();
        if g_len == 0 {
            return Some((Vec::new(), false, false, false));
        }
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return None;
        }
        let mut used_mitsume_neural = false;
        let mut used_nagamochi = false;
        let mut used_rag = false;

        let local_segs: Vec<(usize, usize, String, String)> = match self.mode {
            EngineMode::LexiconOnly => {
                let (mut edges, n) = torahime_mitsume::build_lattice_with_addons(
                    gap_reading,
                    &self.mitsume.dict,
                    &self.mitsume.user_lexicon,
                    &self.mitsume.addon_lexicon,
                );
                ensure_merged_span_edges(gap_reading, &mut edges, local_constraints);
                let paths = torahime_mitsume::lexicon_kbest(&edges, n, 1, local_constraints);
                let rchars: Vec<char> = gap_reading.chars().collect();
                paths
                    .first()
                    .map(|(_, path)| {
                        path.iter()
                            .map(|&ei| {
                                let e = &edges[ei];
                                let r: String = rchars[e.start as usize..e.end as usize].iter().collect();
                                (e.start as usize, e.end as usize, r, e.surface.clone())
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            }
            EngineMode::MitsumeOnly => {
                let conv = if allow_heavy {
                    self.mitsume.convert_with_options(
                        gap_reading,
                        gap_left_ctx,
                        gap_right_ctx,
                        local_constraints,
                        4,
                        true,
                        torahime_mitsume::config::MAX_CONTEXT,
                        cancel,
                    )?
                } else {
                    self.mitsume.convert_with_options(
                        gap_reading,
                        gap_left_ctx,
                        gap_right_ctx,
                        local_constraints,
                        1,
                        false,
                        32,
                        cancel,
                    )?
                };
                used_mitsume_neural = conv.used_neural;
                conv.candidates
                    .first()
                    .map(|c| {
                        c.segments
                            .iter()
                            .map(|s| (s.reading_start, s.reading_end, s.reading.clone(), s.surface.clone()))
                            .collect()
                    })
                    .unwrap_or_default()
            }
            EngineMode::TorahimeEngineOnly => {
                if allow_heavy {
                    let (segs, um, un, ur) = self.convert_rwkv_gap_with_constraints(
                        true,
                        gap_reading,
                        gap_left_ctx,
                        gap_right_ctx,
                        local_constraints,
                        cancel,
                    )?;
                    used_mitsume_neural = um;
                    used_nagamochi = un;
                    used_rag = ur;
                    segs
                } else {
                    let conv = self.mitsume.convert_with_options(
                        gap_reading,
                        gap_left_ctx,
                        gap_right_ctx,
                        local_constraints,
                        1,
                        false,
                        32,
                        cancel,
                    )?;
                    used_mitsume_neural = conv.used_neural;
                    conv.candidates
                        .first()
                        .map(|c| {
                            c.segments
                                .iter()
                                .map(|s| (s.reading_start, s.reading_end, s.reading.clone(), s.surface.clone()))
                                .collect()
                        })
                        .unwrap_or_default()
                }
            }
            EngineMode::NagamochiOnly => {
                if allow_heavy {
                    let (segs, um, un, ur) = self.convert_rwkv_gap_with_constraints(
                        false,
                        gap_reading,
                        gap_left_ctx,
                        gap_right_ctx,
                        local_constraints,
                        cancel,
                    )?;
                    used_mitsume_neural = um;
                    used_nagamochi = un;
                    used_rag = ur;
                    segs
                } else {
                    let conv = self.mitsume.convert_with_options(
                        gap_reading,
                        gap_left_ctx,
                        gap_right_ctx,
                        local_constraints,
                        1,
                        false,
                        32,
                        cancel,
                    )?;
                    used_mitsume_neural = conv.used_neural;
                    conv.candidates
                        .first()
                        .map(|c| {
                            c.segments
                                .iter()
                                .map(|s| (s.reading_start, s.reading_end, s.reading.clone(), s.surface.clone()))
                                .collect()
                        })
                        .unwrap_or_default()
                }
            }
            EngineMode::Hybrid => {
                if !self.mitsume.has_full_dict()
                    && allow_heavy
                    && g_len <= 36
                    && (self.nagamochi.is_some() || self.torahime_engine.is_some())
                {
                    let use_te = self.nagamochi.is_none();
                    let (segs, um, un, ur) = self.convert_rwkv_gap_with_constraints(
                        use_te,
                        gap_reading,
                        gap_left_ctx,
                        gap_right_ctx,
                        local_constraints,
                        cancel,
                    )?;
                    return Some((
                        segs.into_iter()
                            .map(|(rs, re, r, s)| (rs + gap_start, re + gap_start, r, s))
                            .collect(),
                        um,
                        un,
                        ur,
                    ));
                }
                let conv = if allow_heavy {
                    self.mitsume.convert_with_options(
                        gap_reading,
                        gap_left_ctx,
                        gap_right_ctx,
                        local_constraints,
                        self.hybrid_cfg.max_rescore_candidates,
                        true,
                        torahime_mitsume::config::MAX_CONTEXT,
                        cancel,
                    )?
                } else {
                    self.mitsume.convert_with_options(
                        gap_reading,
                        gap_left_ctx,
                        gap_right_ctx,
                        local_constraints,
                        1,
                        false,
                        32,
                        cancel,
                    )?
                };
                used_mitsume_neural = conv.used_neural;
                let mut best_idx = 0usize;

                if allow_heavy && g_len <= 36 && conv.candidates.len() > 1 {
                    let rwkv = self.nagamochi.as_mut().or(self.torahime_engine.as_mut());
                    if let Some(ng) = rwkv {
                        let margin = conv.candidates[0].score - conv.candidates[1].score;
                        let top_is_all_kana = conv.candidates[0]
                            .text
                            .chars()
                            .all(|c| ('\u{3041}'..='\u{309F}').contains(&c) || c == 'ー');
                        let confident_skip = conv.used_neural
                            && !top_is_all_kana
                            && !ng.history.has_history()
                            && gap_right_ctx.is_empty()
                            && margin >= self.hybrid_cfg.confidence_skip_margin;
                        let should_rescore = !confident_skip
                            && (ng.history.has_history()
                                || !gap_right_ctx.is_empty()
                                || g_len >= self.hybrid_cfg.min_reading_chars_for_rescore);
                        if should_rescore {
                            let kata = hira_to_kata(gap_reading);
                            let texts: Vec<&str> = conv.candidates.iter().map(|c| c.text.as_str()).collect();
                            let (ng_scores, rag) = ng.rescore_candidates_cancellable(
                                &kata,
                                gap_left_ctx,
                                gap_right_ctx,
                                &texts,
                                cancel,
                            )?;
                            used_nagamochi = true;
                            used_rag = rag;
                            let mut best_fused = f32::NEG_INFINITY;
                            for (i, (c, &ns)) in conv.candidates.iter().zip(ng_scores.iter()).enumerate() {
                                let fused = self.hybrid_cfg.mitsume_weight * c.score
                                    + self.hybrid_cfg.nagamochi_weight * ns;
                                if fused > best_fused {
                                    best_fused = fused;
                                    best_idx = i;
                                }
                            }
                        }
                    }
                }

                conv.candidates
                    .get(best_idx)
                    .map(|c| {
                        c.segments
                            .iter()
                            .map(|s| (s.reading_start, s.reading_end, s.reading.clone(), s.surface.clone()))
                            .collect()
                    })
                    .unwrap_or_default()
            }
        };

        // Typo-tolerant fallback: if a 3..=10 char kana gap with no exact dictionary/user entry
        // fragmented completely into single chars, offer a single high-confidence Mozc correction.
        let mut final_segs = local_segs;
        if (3..=10).contains(&g_len)
            && final_segs.len() == g_len
            && final_segs.iter().all(|(rs, re, r, s)| re - rs == 1 && r == s)
            && gap_reading
                .chars()
                .all(|c| ('\u{3041}'..='\u{3096}').contains(&c) || c == 'ー')
        {
            let has_exact_cell = std::cell::Cell::new(!self.mitsume.user_lexicon.lookup(gap_reading).is_empty());
            if !has_exact_cell.get() {
                self.mitsume.dict.visit_entries(
                    gap_reading,
                    |_, _| has_exact_cell.set(true),
                    |_, _| has_exact_cell.set(true),
                );
            }
            if !has_exact_cell.get() {
                let hyps = typo::generate_typo_hypotheses(
                    gap_reading,
                    &self.typo_learner,
                    &self.mitsume.dict,
                    &self.mitsume.user_lexicon,
                    1,
                );
                if let Some((corr_r, corr_surf, score)) = hyps.into_iter().next() {
                    if score >= -5.2 {
                        self.last_typo_map
                            .insert(format!("{gap_reading}\t{corr_surf}"), corr_r);
                        final_segs = vec![(0, g_len, gap_reading.to_string(), corr_surf)];
                    }
                }
            }
        }

        Some((
            final_segs
                .into_iter()
                .map(|(rs, re, r, s)| (rs + gap_start, re + gap_start, r, s))
                .collect(),
            used_mitsume_neural,
            used_nagamochi,
            used_rag,
        ))
    }

    fn collect_anchors(
        &self,
        r_chars: &[char],
        valid_locked: &[LockedSegment],
    ) -> Vec<(usize, usize, String, String, bool)> {
        let r_len = r_chars.len();
        let locked_end = valid_locked.last().map_or(0, |s| s.reading_end);
        let mut anchors: Vec<(usize, usize, String, String, bool)> = Vec::new();
        for seg in valid_locked {
            anchors.push((
                seg.reading_start,
                seg.reading_end,
                seg.reading.clone(),
                seg.surface.clone(),
                true,
            ));
        }
        let mut ov_list: Vec<((usize, usize), String)> = self
            .overrides
            .iter()
            .filter(|&(&(s, e), _)| s >= locked_end && e > s && e <= r_len)
            .map(|(&k, v)| (k, v.clone()))
            .collect();
        ov_list.sort_by_key(|&((s, e), _)| (s, e));
        let mut ov_cursor = locked_end;
        for ((s, e), surf) in ov_list {
            if s >= ov_cursor {
                let r_slice: String = r_chars[s..e].iter().collect();
                anchors.push((s, e, r_slice, surf, true));
                ov_cursor = e;
            }
        }

        // Treat any uncovered literal ASCII/full-width space as a verbatim anchor so RWKV never eats it.
        let mut covered = vec![false; r_len];
        for &(s, e, _, _, _) in &anchors {
            for idx in s..e.min(r_len) {
                covered[idx] = true;
            }
        }
        let mut added_space = false;
        for (idx, &ch) in r_chars.iter().enumerate() {
            if !covered[idx] && (ch == ' ' || ch == '　') {
                let sp = ch.to_string();
                anchors.push((idx, idx + 1, sp.clone(), sp, false));
                added_space = true;
            }
        }
        if added_space {
            anchors.sort_by_key(|&(s, e, _, _, _)| (s, e));
        }
        anchors
    }

    pub(crate) fn convert_rwkv_carryover_preview(
        &mut self,
        preserve_neural_flag: bool,
    ) -> LiveConversionState {
        let start = Instant::now();
        if self.reading.is_empty() {
            self.cursor_pos = 0;
            self.locked_prefix.clear();
            self.prev_active_segments.clear();
            let st = LiveConversionState {
                mode: self.mode,
                reading: String::new(),
                raw_romaji: String::new(),
                display_text: String::new(),
                segmented_text: String::new(),
                segments: Vec::new(),
                used_mitsume_neural: false,
                used_nagamochi: false,
                used_correction_rag: false,
                latency_us: 0,
                english_suggestion: self.english_suggestion.clone(),
                cursor_reading_pos: 0,
                cursor_display_pos: 0,
                frozen_reading_len: 0,
            };
            self.last_state = st.clone();
            return st;
        }

        let r_chars: Vec<char> = self.reading.chars().collect();
        let r_len = r_chars.len();
        self.cursor_pos = self.cursor_pos.min(r_len);

        if r_len == 1 && self.overrides.is_empty() && self.locked_prefix.is_empty() {
            let r = self.reading.clone();
            return self.finalize_live_state_locked(
                vec![(0, 1, r.clone(), r, false)],
                false,
                false,
                false,
                start.elapsed().as_micros() as u64,
            );
        }

        let valid_locked: Vec<LockedSegment> = self
            .locked_prefix
            .iter()
            .filter(|s| s.reading_end <= r_len)
            .cloned()
            .collect();
        let anchors = self.collect_anchors(&r_chars, &valid_locked);
        let prev_segs = self.last_state.segments.clone();
        let prev_r_len = self.last_state.reading.chars().count();
        let prev_used_ng = preserve_neural_flag && self.last_state.used_nagamochi;
        let prev_used_rag = preserve_neural_flag && self.last_state.used_correction_rag;

        let push_carryover_gap = |gap_start: usize,
                                  gap_end: usize,
                                  out: &mut Vec<(usize, usize, String, String, bool)>| {
            if gap_start >= gap_end {
                return;
            }
            let mut cur = gap_start;
            while cur < gap_end {
                let matched = prev_segs.iter().find(|ps| {
                    ps.reading_start == cur
                        && ps.reading_end > cur
                        && ps.reading_end <= gap_end
                        && (ps.reading_end == gap_end
                            || !self.constraints.forbidden.contains(&ps.reading_end))
                        && self
                            .constraints
                            .pinned
                            .range((cur + 1)..ps.reading_end)
                            .next()
                            .is_none()
                        && r_chars[cur..ps.reading_end]
                            .iter()
                            .copied()
                            .eq(ps.reading.chars())
                });
                if let Some(ps) = matched {
                    out.push((
                        ps.reading_start,
                        ps.reading_end,
                        ps.reading.clone(),
                        ps.surface.clone(),
                        ps.locked,
                    ));
                    cur = ps.reading_end;
                } else {
                    break;
                }
            }

            let mut tail_cur = gap_end;
            let mut suffix_segs: Vec<(usize, usize, String, String, bool)> = Vec::new();
            let delta = r_len as isize - prev_r_len as isize;
            for ps in prev_segs.iter().rev() {
                if tail_cur <= cur {
                    break;
                }
                let ns = ps.reading_start as isize + delta;
                let ne = ps.reading_end as isize + delta;
                if ns >= cur as isize && ne == tail_cur as isize && ns < ne {
                    let ns_u = ns as usize;
                    let ne_u = ne as usize;
                    let forbidden_edge =
                        ns_u > cur && self.constraints.forbidden.contains(&ns_u);
                    let pinned_inside = self
                        .constraints
                        .pinned
                        .range((ns_u + 1)..ne_u)
                        .next()
                        .is_some();
                    if !forbidden_edge
                        && !pinned_inside
                        && r_chars[ns_u..ne_u]
                            .iter()
                            .copied()
                            .eq(ps.reading.chars())
                    {
                        suffix_segs.push((
                            ns_u,
                            ne_u,
                            ps.reading.clone(),
                            ps.surface.clone(),
                            ps.locked,
                        ));
                        tail_cur = ns_u;
                    }
                }
            }

            // Unmatched newly edited span: emit verbatim reading slices split only at pinned boundaries.
            if cur < tail_cur {
                let mut seg_start = cur;
                for &p in self.constraints.pinned.range((cur + 1)..tail_cur) {
                    let slice: String = r_chars[seg_start..p].iter().collect();
                    out.push((seg_start, p, slice.clone(), slice, false));
                    seg_start = p;
                }
                let slice: String = r_chars[seg_start..tail_cur].iter().collect();
                out.push((seg_start, tail_cur, slice.clone(), slice, false));
            }
            for seg in suffix_segs.into_iter().rev() {
                out.push(seg);
            }
        };

        let mut assembled: Vec<(usize, usize, String, String, bool)> = Vec::new();
        let mut cursor = 0usize;
        for (as_start, as_end, ar, asurf, is_locked) in anchors {
            if as_start > cursor {
                push_carryover_gap(cursor, as_start, &mut assembled);
            }
            assembled.push((as_start, as_end, ar, asurf, is_locked));
            cursor = as_end;
        }
        if cursor < r_len {
            push_carryover_gap(cursor, r_len, &mut assembled);
        }

        self.locked_prefix = valid_locked;
        self.finalize_live_state_locked(
            assembled,
            false,
            prev_used_ng,
            prev_used_rag,
            start.elapsed().as_micros() as u64,
        )
    }

    fn convert_live_with_mode(
        &mut self,
        allow_heavy: bool,
        cancel: Option<&AtomicBool>,
    ) -> Option<LiveConversionState> {
        let start = Instant::now();
        if self.reading.is_empty() {
            self.cursor_pos = 0;
            self.locked_prefix.clear();
            self.prev_active_segments.clear();
            let st = LiveConversionState {
                mode: self.mode,
                reading: String::new(),
                raw_romaji: String::new(),
                display_text: String::new(),
                segmented_text: String::new(),
                segments: Vec::new(),
                used_mitsume_neural: false,
                used_nagamochi: false,
                used_correction_rag: false,
                latency_us: 0,
                english_suggestion: self.english_suggestion.clone(),
                cursor_reading_pos: 0,
                cursor_display_pos: 0,
                frozen_reading_len: 0,
            };
            self.last_state = st.clone();
            return Some(st);
        }

        let r_chars: Vec<char> = self.reading.chars().collect();
        let r_len = r_chars.len();
        self.cursor_pos = self.cursor_pos.min(r_len);

        // Single-character input stays unconverted until the user taps it to choose a candidate.
        if r_len == 1 && self.overrides.is_empty() && self.locked_prefix.is_empty() {
            let r = self.reading.clone();
            return Some(self.finalize_live_state_locked(
                vec![(0, 1, r.clone(), r, false)],
                false,
                false,
                false,
                start.elapsed().as_micros() as u64,
            ));
        }

        // Snapshot valid locked prefix without mutating `self.locked_prefix` before cancellation check.
        let valid_locked: Vec<LockedSegment> = self
            .locked_prefix
            .iter()
            .filter(|s| s.reading_end <= r_len)
            .cloned()
            .collect();
        let locked_end = valid_locked.last().map_or(0, |s| s.reading_end);

        // Gather non-overlapping fixed anchors: locked_prefix + overrides + literal space anchors.
        let anchors = self.collect_anchors(&r_chars, &valid_locked);

        let mut used_mitsume_neural = false;
        let mut used_nagamochi = false;
        let mut used_rag = false;

        let mut assembled: Vec<(usize, usize, String, String, bool)> = Vec::new();
        let mut resolved_left = self.left_context.clone();
        let mut cursor = 0usize;

        for (ai, anchor) in anchors.iter().enumerate() {
            let (as_start, as_end, ref ar, ref asurf, is_locked) = *anchor;
            if as_start > cursor {
                let gap_reading: String = r_chars[cursor..as_start].iter().collect();
                let mut local_bc = BoundaryConstraints::default();
                for &p in self.constraints.pinned.range((cursor + 1)..as_start) {
                    local_bc.pinned.insert(p - cursor);
                }
                for &p in self.constraints.forbidden.range((cursor + 1)..as_start) {
                    local_bc.forbidden.insert(p - cursor);
                }
                let mut gap_right = asurf.clone();
                for (_, _, _, ns, _) in &anchors[ai + 1..] {
                    gap_right.push_str(ns);
                }
                gap_right.push_str(&self.right_context);
                let (gap_segs, um, un, ur) = self.convert_gap_with_mode(
                    &gap_reading,
                    cursor,
                    &resolved_left,
                    &gap_right,
                    &local_bc,
                    allow_heavy,
                    cancel,
                )?;
                used_mitsume_neural |= um;
                used_nagamochi |= un;
                used_rag |= ur;
                for (rs, re, r, s) in gap_segs {
                    resolved_left.push_str(&s);
                    assembled.push((rs, re, r, s, false));
                }
            }
            resolved_left.push_str(asurf);
            assembled.push((as_start, as_end, ar.clone(), asurf.clone(), is_locked));
            cursor = as_end;
        }

        if cursor < r_len {
            let gap_reading: String = r_chars[cursor..r_len].iter().collect();
            let mut local_bc = BoundaryConstraints::default();
            for &p in self.constraints.pinned.range((cursor + 1)..r_len) {
                local_bc.pinned.insert(p - cursor);
            }
            for &p in self.constraints.forbidden.range((cursor + 1)..r_len) {
                local_bc.forbidden.insert(p - cursor);
            }
            let right_ctx = self.right_context.clone();
            let (gap_segs, um, un, ur) = self.convert_gap_with_mode(
                &gap_reading,
                cursor,
                &resolved_left,
                &right_ctx,
                &local_bc,
                allow_heavy,
                cancel,
            )?;
            used_mitsume_neural |= um;
            used_nagamochi |= un;
            used_rag |= ur;
            for (rs, re, r, s) in gap_segs {
                assembled.push((rs, re, r, s, false));
            }
        }

        // Only mutate `locked_prefix` / `prev_active_segments` once conversion finished uncancelled.
        self.locked_prefix = valid_locked;

        // Auto-freeze stable prefix segments well behind the tail when cursor is at the end.
        let mut next_prev_active: Vec<(usize, usize, String)> = Vec::new();
        for &(rs, re, _, ref s, is_locked) in &assembled {
            if !is_locked {
                next_prev_active.push((rs, re, s.clone()));
            }
        }
        if self.cursor_pos == r_len && !self.mode.is_rwkv_direct() {
            let mut freeze_cursor = locked_end;
            for seg in assembled.iter_mut() {
                let (rs, re, ref r, ref s, ref mut is_locked) = *seg;
                if rs != freeze_cursor || *is_locked {
                    if rs >= freeze_cursor && *is_locked {
                        // Do not auto-freeze past user overrides before intervening gaps.
                        break;
                    }
                    continue;
                }
                if self.overrides.contains_key(&(rs, re)) || s == " " || s == "　" {
                    break;
                }
                let stable_margin = re + 8 <= r_len;
                let very_far = re + 12 <= r_len;
                let seen_prev = self
                    .prev_active_segments
                    .iter()
                    .any(|&(prs, pre, ref ps)| prs == rs && pre == re && ps == s);
                let forbidden_end = self.constraints.forbidden.contains(&re);
                if stable_margin && (seen_prev || very_far) && !forbidden_end {
                    self.locked_prefix.push(LockedSegment {
                        reading_start: rs,
                        reading_end: re,
                        reading: r.clone(),
                        surface: s.clone(),
                        user_locked: false,
                    });
                    *is_locked = true;
                    freeze_cursor = re;
                } else {
                    break;
                }
            }
        }
        self.prev_active_segments = next_prev_active;

        Some(self.finalize_live_state_locked(
            assembled,
            used_mitsume_neural,
            used_nagamochi,
            used_rag,
            start.elapsed().as_micros() as u64,
        ))
    }

    fn finalize_live_state_locked(
        &mut self,
        raw_segments: Vec<(usize, usize, String, String, bool)>,
        used_mitsume_neural: bool,
        used_nagamochi: bool,
        used_rag: bool,
        latency_us: u64,
    ) -> LiveConversionState {
        let mut display_text = String::new();
        let mut segmented_text = String::new();
        let mut segments = Vec::with_capacity(raw_segments.len());
        let mut d_cursor = 0usize;
        for (idx, (rs, re, r, s, locked)) in raw_segments.into_iter().enumerate() {
            let final_surf = self.overrides.get(&(rs, re)).cloned().unwrap_or(s);
            let slen = final_surf.chars().count();
            if idx > 0 {
                segmented_text.push('|');
            }
            segmented_text.push_str(&final_surf);
            display_text.push_str(&final_surf);
            segments.push(LiveSegment {
                reading_start: rs,
                reading_end: re,
                reading: r,
                surface: final_surf,
                display_start: d_cursor,
                display_end: d_cursor + slen,
                locked,
            });
            d_cursor += slen;
        }
        let frozen_reading_len = self.locked_prefix.last().map_or(0, |s| s.reading_end);
        let cursor_display_pos = map_reading_to_display_pos(&segments, self.cursor_pos);

        let st = LiveConversionState {
            mode: self.mode,
            reading: self.reading.clone(),
            raw_romaji: self.raw_romaji.clone(),
            display_text,
            segmented_text,
            segments,
            used_mitsume_neural,
            used_nagamochi,
            used_correction_rag: used_rag,
            latency_us,
            english_suggestion: self.english_suggestion.clone(),
            cursor_reading_pos: self.cursor_pos,
            cursor_display_pos,
            frozen_reading_len,
        };
        self.last_state = st.clone();
        st
    }

    fn promote_prior_human_prefix(&mut self, affect_start: usize, r_pos: usize) {
        if let Some(&p_prev) = self
            .human_boundary_positions
            .range(..r_pos)
            .filter(|&&p| p <= affect_start)
            .next_back()
        {
            let cur_locked_end = self.locked_prefix.last().map_or(0, |s| s.reading_end);
            if p_prev > cur_locked_end {
                for seg in &self.last_state.segments {
                    if seg.reading_start >= cur_locked_end && seg.reading_end <= p_prev {
                        let expected_start = self.locked_prefix.last().map_or(0, |s| s.reading_end);
                        if seg.reading_start == expected_start {
                            self.locked_prefix.push(LockedSegment {
                                reading_start: seg.reading_start,
                                reading_end: seg.reading_end,
                                reading: seg.reading.clone(),
                                surface: seg.surface.clone(),
                                user_locked: true,
                            });
                        }
                    }
                }
            }
        }
    }

    /// Toggles a `|` segment divider:
    /// - If `display_idx` matches an existing `|` divider, removes it (forbids split -> merges segments).
    /// - Otherwise inserts a `|` divider at that display position (and proportionally mapped reading position).
    pub fn toggle_boundary_at_display_char(&mut self, display_idx: usize) -> LiveConversionState {
        if self.last_state.segments.is_empty() {
            return self.convert_live_fast();
        }
        let r_len = self.reading.chars().count();
        let d_len = self.last_state.display_text.chars().count();
        let mut target_rpos: Option<(usize, usize, bool)> = None; // (r_pos, affect_start, is_merge)

        // Check existing segment dividers first.
        for seg in &self.last_state.segments {
            if seg.display_end == display_idx && display_idx > 0 && display_idx < d_len {
                let r_pos = seg.reading_end;
                if r_pos > 0 && r_pos < r_len {
                    target_rpos = Some((r_pos, seg.reading_start, true));
                }
                break;
            }
        }
        if target_rpos.is_none() {
            for seg in &self.last_state.segments {
                if display_idx > seg.display_start && display_idx < seg.display_end {
                    let d_span = (seg.display_end - seg.display_start).max(1);
                    let r_span = seg.reading_end.saturating_sub(seg.reading_start);
                    if r_span > 1 {
                        let frac = (display_idx - seg.display_start) as f32 / d_span as f32;
                        let off = ((frac * r_span as f32).round() as usize).clamp(1, r_span - 1);
                        let r_pos = seg.reading_start + off;
                        target_rpos = Some((r_pos, seg.reading_start, false));
                    }
                    break;
                }
            }
        }

        let Some((r_pos, affect_start, is_merge)) = target_rpos else {
            return self.last_state.clone();
        };

        // Preserve previously human-validated prefix strictly before the affected segment.
        self.push_undo_snapshot();
        self.promote_prior_human_prefix(affect_start, r_pos);
        // Only remove overrides conflicting directly with this toggle; keep all other human selections!
        if is_merge {
            self.overrides.retain(|&(s, e), _| e != r_pos && s != r_pos);
            self.constraints.pinned.remove(&r_pos);
            self.constraints.forbidden.insert(r_pos);
        } else {
            self.overrides.retain(|&(s, e), _| !(s < r_pos && e > r_pos));
            self.constraints.forbidden.remove(&r_pos);
            self.constraints.pinned.insert(r_pos);
        }
        self.display_pinned.clear();
        self.display_forbidden.clear();
        self.unfreeze_from(affect_start);
        self.human_boundary_positions.insert(r_pos);

        if self.is_rwkv_direct_loaded() {
            self.convert_live()
        } else {
            self.convert_live_fast()
        }
    }

    /// Toggles a `|` divider directly at a reading character boundary index,
    /// preserving all non-conflicting human overrides and previously validated prefix segments,
    /// and reconverting atomically with the updated constraints.
    pub fn toggle_boundary_at_reading_pos(&mut self, r_pos: usize) -> LiveConversionState {
        let n = self.reading.chars().count();
        if r_pos == 0 || r_pos >= n {
            return self.convert_live_fast();
        }
        self.push_undo_snapshot();

        let existing_seg = self
            .last_state
            .segments
            .iter()
            .find(|s| s.reading_end == r_pos)
            .cloned();

        if let Some(left_seg) = existing_seg {
            // Merge: remove divider at `r_pos`, drop only overrides touching `r_pos`.
            let affect_start = left_seg.reading_start;
            self.promote_prior_human_prefix(affect_start, r_pos);
            self.overrides.retain(|&(s, e), _| e != r_pos && s != r_pos);
            self.unfreeze_from(affect_start);
            self.constraints.pinned.remove(&r_pos);
            self.constraints.forbidden.insert(r_pos);
        } else {
            // Split: insert divider at `r_pos`, drop only override strictly spanning `r_pos`.
            let enclosing = self
                .last_state
                .segments
                .iter()
                .find(|s| s.reading_start < r_pos && r_pos < s.reading_end)
                .cloned();
            let affect_start = enclosing.as_ref().map_or(r_pos, |s| s.reading_start);
            self.promote_prior_human_prefix(affect_start, r_pos);
            self.overrides.retain(|&(s, e), _| !(s < r_pos && e > r_pos));
            self.unfreeze_from(affect_start);
            self.constraints.forbidden.remove(&r_pos);
            self.constraints.pinned.insert(r_pos);
        }
        self.display_pinned.clear();
        self.display_forbidden.clear();
        self.human_boundary_positions.insert(r_pos);
        if self.is_rwkv_direct_loaded() {
            self.convert_live()
        } else {
            self.convert_live_fast()
        }
    }

    /// Returns ranked alternative candidates for segment `seg_idx` immediately (< 2 ms, no Nagamochi stall).
    /// Also appends up to 3 high-confidence typo-tolerant candidates and any seamless Glide alternates.
    pub fn segment_candidates(&mut self, seg_idx: usize) -> Vec<CandidateItem> {
        let Some(seg) = self.last_state.segments.get(seg_idx).cloned() else {
            return Vec::new();
        };
        let raw = self.mitsume.candidates_for_span(&self.reading, seg.reading_start, seg.reading_end);
        let mut items: Vec<CandidateItem> = raw
            .into_iter()
            .filter(|(text, _)| !self.mitsume.user_lexicon.is_suppressed(&seg.reading, text))
            .map(|(text, score)| CandidateItem {
                text,
                score,
                source: "mitsume".to_string(),
            })
            .collect();
        if !items.iter().any(|i| i.text == seg.surface) {
            items.insert(
                0,
                CandidateItem {
                    text: seg.surface.clone(),
                    score: 10.0,
                    source: "current".to_string(),
                },
            );
        }

        // Allow toggling half-width <-> full-width when tapping an uncommitted literal space.
        if seg.reading == " " || seg.reading == "　" {
            for sp in [" ", "　"] {
                if !items.iter().any(|i| i.text == sp) {
                    items.push(CandidateItem {
                        text: sp.to_string(),
                        score: 9.0,
                        source: "width".to_string(),
                    });
                }
            }
        }

        // Belt-and-suspenders: if a user manually split a kana-origin bracket pair (e.g. `(|)`),
        // tapping `(` or `)` still lists matching single-bracket candidates like `「`, `『`, `（`.
        if seg.reading != seg.surface && seg.surface.chars().count() == 1 {
            if let Some(ch) = seg.surface.chars().next() {
                if torahime_mitsume::symbols::is_bracket_char(ch) {
                    let mut insert_at = items
                        .iter()
                        .position(|i| i.text == seg.surface)
                        .map_or(0, |p| p + 1);
                    for &sym in torahime_mitsume::symbols::lookup_symbol_candidates(&seg.surface) {
                        if !items.iter().any(|i| i.text == sym) {
                            items.insert(
                                insert_at.min(items.len()),
                                CandidateItem {
                                    text: sym.to_string(),
                                    score: 8.5 - insert_at as f32 * 0.05,
                                    source: "symbol".to_string(),
                                },
                            );
                            insert_at += 1;
                        }
                    }
                }
            }
        }

        // Inject alternate Glide candidates if the user just glided this segment.
        if !self.last_glide_alternates.is_empty() && seg_idx + 1 == self.last_state.segments.len() {
            for (i, alt) in self.last_glide_alternates.iter().enumerate() {
                if !items.iter().any(|it| it.text == *alt) {
                    items.insert(
                        (i + 1).min(items.len()),
                        CandidateItem {
                            text: alt.clone(),
                            score: -0.5 - i as f32 * 0.1,
                            source: "glide".to_string(),
                        },
                    );
                }
            }
        }

        // Append up to 3 high-confidence typo-tolerant candidates (flick/adjacent/transposition slips).
        let typo_hyps = typo::generate_typo_hypotheses(
            &seg.reading,
            &self.typo_learner,
            &self.mitsume.dict,
            &self.mitsume.user_lexicon,
            3,
        );
        for (corr_r, corr_surf, score) in typo_hyps {
            if self.mitsume.user_lexicon.is_suppressed(&corr_r, &corr_surf) {
                continue;
            }
            if !items.iter().any(|it| it.text == corr_surf) {
                self.last_typo_map
                    .insert(format!("{}\t{corr_surf}", seg.reading), corr_r);
                items.push(CandidateItem {
                    text: corr_surf,
                    score,
                    source: "typo".to_string(),
                });
            }
        }
        // Ensure Katakana ranks ahead of ASCII English for kana readings even after Glide/typo injection.
        if torahime_mitsume::is_kana_reading_str(&seg.reading) {
            let mut pairs: Vec<(String, f32)> =
                items.iter().map(|it| (it.text.clone(), it.score)).collect();
            let orig_order: Vec<String> = pairs.iter().map(|(s, _)| s.clone()).collect();
            torahime_mitsume::prioritize_katakana_over_english(&seg.reading, &mut pairs);
            if pairs.iter().map(|(s, _)| s.as_str()).ne(orig_order.iter().map(String::as_str)) {
                let mut reordered = Vec::with_capacity(items.len());
                for (surf, sc) in pairs {
                    if let Some(pos) = items.iter().position(|it| it.text == surf) {
                        let mut it = items.remove(pos);
                        it.score = sc;
                        reordered.push(it);
                    }
                }
                items = reordered;
            }
        }
        items
    }

    pub fn select_segment_candidate(&mut self, seg_idx: usize, surface: &str) -> LiveConversionState {
        let Some(seg) = self.last_state.segments.get(seg_idx).cloned() else {
            return self.convert_live_fast();
        };
        if seg.surface != surface {
            self.push_undo_snapshot();
            self.has_explicit_correction = true;
        }
        if !self.incognito {
            self.symbol_width.record_width_choice(surface);
        }

        // Case 0: Typo-tolerant correction replacement — update underlying reading & learn slip tendency.
        let typo_key = format!("{}\t{surface}", seg.reading);
        if let Some(intended_reading) = self.last_typo_map.remove(&typo_key) {
            if intended_reading != seg.reading {
                if !self.incognito {
                    self.typo_learner
                        .record_correction_diff(&seg.reading, &intended_reading);
                }
                self.replace_reading_span(seg.reading_start, seg.reading_end, &intended_reading, false);
                let new_end = seg.reading_start + intended_reading.chars().count();
                self.overrides
                    .insert((seg.reading_start, new_end), surface.to_string());
                return if self.is_rwkv_direct_loaded() {
                    self.convert_rwkv_carryover_preview(true)
                } else {
                    self.convert_live_fast()
                };
            }
        }

        // Case B: Simultaneous paired bracket conversion (supports nesting!).
        // Must run before Case A so changing e.g. `「` -> `（` converts its matching partner `」` -> `）`
        // rather than short-circuiting as a standalone literal symbol replacement.
        let old_chars: Vec<char> = seg.surface.chars().collect();
        let new_chars: Vec<char> = surface.chars().collect();
        if old_chars.len() == 1 && new_chars.len() == 1 {
            if let (Some((old_open, old_close, old_is_open)), Some((new_open, new_close, new_is_open))) = (
                matching_bracket_pair(old_chars[0]),
                matching_bracket_pair(new_chars[0]),
            ) {
                if old_is_open == new_is_open && old_chars[0] != new_chars[0] {
                    let partner_idx = if old_is_open {
                        let mut depth = 0usize;
                        let mut found = None;
                        for j in (seg_idx + 1)..self.last_state.segments.len() {
                            let st = self.last_state.segments[j].surface.as_str();
                            if st.chars().count() == 1 {
                                let ch = st.chars().next().unwrap();
                                if ch == old_open {
                                    depth += 1;
                                } else if ch == old_close {
                                    if depth == 0 {
                                        found = Some(j);
                                        break;
                                    }
                                    depth -= 1;
                                }
                            }
                        }
                        found
                    } else {
                        let mut depth = 0usize;
                        let mut found = None;
                        for j in (0..seg_idx).rev() {
                            let st = self.last_state.segments[j].surface.as_str();
                            if st.chars().count() == 1 {
                                let ch = st.chars().next().unwrap();
                                if ch == old_close {
                                    depth += 1;
                                } else if ch == old_open {
                                    if depth == 0 {
                                        found = Some(j);
                                        break;
                                    }
                                    depth -= 1;
                                }
                            }
                        }
                        found
                    };

                    let new_partner = if old_is_open { new_close } else { new_open };
                    if let Some(pidx) = partner_idx {
                        let partner = self.last_state.segments[pidx].clone();
                        let p_str = new_partner.to_string();
                        self.apply_single_segment_override(&partner, &p_str);
                    }
                    self.apply_single_segment_override(&seg, surface);
                    return if self.is_rwkv_direct_loaded() {
                        self.convert_rwkv_carryover_preview(true)
                    } else {
                        self.convert_live_fast()
                    };
                }
            }
        }

        // Case A: Selecting a literal symbol/bracket (e.g. `「」`, `（）`, `→`) replaces the underlying
        // reading span so editing inside `「」` inserts `「あいうえお」` instead of `かっあいうえおこ`.
        if seg.reading != surface && is_literal_symbol_surface(surface) {
            let is_matched_pair = is_matched_bracket_pair_str(surface);
            self.replace_reading_span(seg.reading_start, seg.reading_end, surface, is_matched_pair);
            if is_matched_pair && self.auto_cursor_inside_brackets {
                self.cursor_pos = seg.reading_start + 1;
            }
            return if self.is_rwkv_direct_loaded() {
                self.convert_rwkv_carryover_preview(true)
            } else {
                self.convert_live_fast()
            };
        }

        self.apply_single_segment_override(&seg, surface);
        if self.is_rwkv_direct_loaded() {
            self.convert_rwkv_carryover_preview(true)
        } else {
            self.convert_live_fast()
        }
    }

    fn apply_single_segment_override(&mut self, seg: &LiveSegment, surface: &str) {
        let r_len = self.reading.chars().count();
        // Keep single literal bracket/symbol reading synced with its chosen surface.
        if seg.reading_end - seg.reading_start == 1
            && surface.chars().count() == 1
            && is_literal_symbol_surface(&seg.reading)
            && is_literal_symbol_surface(surface)
        {
            let s_byte = char_to_byte_idx(&self.reading, seg.reading_start);
            let e_byte = char_to_byte_idx(&self.reading, seg.reading_end);
            self.reading.replace_range(s_byte..e_byte, surface);
        }
        self.overrides
            .retain(|&(s, e), _| e <= seg.reading_start || s >= seg.reading_end);
        self.overrides
            .insert((seg.reading_start, seg.reading_end), surface.to_string());
        if seg.reading_start > 0 {
            self.constraints.forbidden.remove(&seg.reading_start);
            self.constraints.pinned.insert(seg.reading_start);
            self.human_boundary_positions.insert(seg.reading_start);
        }
        if seg.reading_end < r_len {
            self.constraints.forbidden.remove(&seg.reading_end);
            self.constraints.pinned.insert(seg.reading_end);
            self.human_boundary_positions.insert(seg.reading_end);
        }
        self.constraints
            .pinned
            .retain(|&p| !(p > seg.reading_start && p < seg.reading_end));

        // If this segment already lives inside `locked_prefix`, update in place and mark user_locked.
        for lp in &mut self.locked_prefix {
            if lp.reading_start == seg.reading_start && lp.reading_end == seg.reading_end {
                lp.surface = surface.to_string();
                lp.user_locked = true;
            }
        }
    }

    fn replace_reading_span(
        &mut self,
        start: usize,
        end: usize,
        replacement: &str,
        split_pair_boundary: bool,
    ) {
        let old_len = end.saturating_sub(start);
        let new_len = replacement.chars().count();
        let delta = new_len as isize - old_len as isize;
        let s_byte = char_to_byte_idx(&self.reading, start);
        let e_byte = char_to_byte_idx(&self.reading, end);
        self.reading.replace_range(s_byte..e_byte, replacement);
        self.raw_romaji.clear();

        if self.cursor_pos >= end {
            self.cursor_pos = (self.cursor_pos as isize + delta).max(0) as usize;
        } else if self.cursor_pos > start {
            self.cursor_pos = start + new_len;
        }

        let shift_set = |set: &mut BTreeSet<usize>| {
            let mut next = BTreeSet::new();
            for &p in set.iter() {
                if p <= start {
                    next.insert(p);
                } else if p >= end {
                    let np = (p as isize + delta).max(0) as usize;
                    next.insert(np);
                }
            }
            *set = next;
        };
        shift_set(&mut self.constraints.pinned);
        shift_set(&mut self.constraints.forbidden);
        shift_set(&mut self.human_boundary_positions);

        let mut next_ov = FxHashMap::default();
        for ((os, oe), surf) in self.overrides.drain() {
            if oe <= start {
                next_ov.insert((os, oe), surf);
            } else if os >= end {
                let ns = (os as isize + delta).max(0) as usize;
                let ne = (oe as isize + delta).max(0) as usize;
                next_ov.insert((ns, ne), surf);
            }
        }
        self.overrides = next_ov;
        self.unfreeze_from(start);
        self.display_pinned.clear();
        self.display_forbidden.clear();

        let total_r = self.reading.chars().count();
        if start > 0 {
            self.constraints.forbidden.remove(&start);
            self.constraints.pinned.insert(start);
            self.human_boundary_positions.insert(start);
        }
        if start + new_len < total_r {
            self.constraints.forbidden.remove(&(start + new_len));
            self.constraints.pinned.insert(start + new_len);
            self.human_boundary_positions.insert(start + new_len);
        }
        if split_pair_boundary && new_len == 2 {
            self.constraints.forbidden.remove(&(start + 1));
            self.constraints.pinned.insert(start + 1);
            self.human_boundary_positions.insert(start + 1);
        }
    }

    /// Commits current conversion, advances Nagamochi's persistent RWKV-7 history state
    /// (saving an LRU correction snapshot if the user corrected a segment!), preserves a reconversion
    /// snapshot for post-commit `↶`, and resets composing buffer.
    pub fn commit(&mut self) -> String {
        let r_len = self.reading.chars().count();
        let needs_rwkv_finalize = self.is_rwkv_direct_loaded()
            && r_len >= 2
            && !self.last_state.used_nagamochi
            && !self.overrides.contains_key(&(0, r_len));
        if (self.last_state.display_text.is_empty() && !self.reading.is_empty())
            || needs_rwkv_finalize
        {
            self.convert_live();
        }
        let committed = self.last_state.display_text.clone();
        let reading_snapshot = self.reading.clone();
        let is_corr = self.has_explicit_correction;
        let prev_left_context = self.left_context.clone();
        let composing_snap = self.capture_composing_snapshot();
        let undo_stack_snap = self.composing_undo_stack.clone();

        if !committed.is_empty() && !reading_snapshot.is_empty() {
            if self.commit_undo_stack.len() >= MAX_COMMIT_UNDO {
                self.commit_undo_stack.remove(0);
            }
            self.commit_undo_stack.push(LastCommitSnapshot {
                committed_text: committed.clone(),
                prev_left_context,
                composing: composing_snap,
                undo_stack: undo_stack_snap,
                last_state: self.last_state.clone(),
            });
        }

        if !committed.is_empty() {
            let rk = if is_corr {
                Some(hira_to_kata(&reading_snapshot))
            } else {
                None
            };
            if let Some(ref mut ng) = self.nagamochi {
                ng.record_commit(rk.as_deref(), &committed, is_corr);
            }
            if let Some(ref mut te) = self.torahime_engine {
                te.record_commit(rk.as_deref(), &committed, is_corr);
            }
            self.left_context.push_str(&committed);
            let lc: Vec<char> = self.left_context.chars().collect();
            if lc.len() > 160 {
                self.left_context = lc[lc.len() - 160..].iter().collect();
            }
        }
        self.clear_composing();
        self.last_state = LiveConversionState {
            mode: self.mode,
            reading: String::new(),
            raw_romaji: String::new(),
            display_text: String::new(),
            segmented_text: String::new(),
            segments: Vec::new(),
            used_mitsume_neural: false,
            used_nagamochi: false,
            used_correction_rag: false,
            latency_us: 0,
            english_suggestion: None,
            cursor_reading_pos: 0,
            cursor_display_pos: 0,
            frozen_reading_len: 0,
        };
        committed
    }

    /// Commits arbitrary text directly (e.g., tapping the seamless English suggestion chip on QWERTY),
    /// advances `left_context` and RWKV persistent history, and clears composing state.
    pub fn commit_direct(&mut self, text: &str) -> String {
        let prev_left_context = self.left_context.clone();
        if !text.is_empty() && !self.reading.is_empty() {
            if self.commit_undo_stack.len() >= MAX_COMMIT_UNDO {
                self.commit_undo_stack.remove(0);
            }
            self.commit_undo_stack.push(LastCommitSnapshot {
                committed_text: text.to_string(),
                prev_left_context,
                composing: self.capture_composing_snapshot(),
                undo_stack: self.composing_undo_stack.clone(),
                last_state: self.last_state.clone(),
            });
        }
        if !text.is_empty() {
            if let Some(ref mut ng) = self.nagamochi {
                ng.record_commit(None, text, false);
            }
            if let Some(ref mut te) = self.torahime_engine {
                te.record_commit(None, text, false);
            }
            self.left_context.push_str(text);
            let lc: Vec<char> = self.left_context.chars().collect();
            if lc.len() > 160 {
                self.left_context = lc[lc.len() - 160..].iter().collect();
            }
        }
        self.clear_composing();
        self.last_state = LiveConversionState {
            mode: self.mode,
            reading: String::new(),
            raw_romaji: String::new(),
            display_text: String::new(),
            segmented_text: String::new(),
            segments: Vec::new(),
            used_mitsume_neural: false,
            used_nagamochi: false,
            used_correction_rag: false,
            latency_us: 0,
            english_suggestion: None,
            cursor_reading_pos: 0,
            cursor_display_pos: 0,
            frozen_reading_len: 0,
        };
        text.to_string()
    }

    /// Pops and restores the previous composing snapshot (for `↶` while editing).
    pub fn undo_composing(&mut self) -> Option<LiveConversionState> {
        let snap = self.composing_undo_stack.pop()?;
        let snap_state = snap.last_state.clone();
        self.restore_composing_snapshot(snap);
        if self.reading.is_empty() {
            return Some(self.convert_live_fast());
        }
        if snap_state.reading == self.reading && !snap_state.display_text.is_empty() {
            self.last_state = snap_state.clone();
            return Some(snap_state);
        }
        Some(self.convert_live_fast())
    }

    /// Rolls back the most recent commit and restores its exact composing state for reconversion.
    pub fn reconvert_last_commit(&mut self) -> Option<LiveConversionState> {
        if !self.reading.is_empty() {
            return None;
        }
        let snap = self.commit_undo_stack.pop()?;
        if let Some(ref mut ng) = self.nagamochi {
            ng.undo_last_commit();
        }
        if let Some(ref mut te) = self.torahime_engine {
            te.undo_last_commit();
        }
        self.left_context = snap.prev_left_context;
        self.restore_composing_snapshot(snap.composing);
        self.composing_undo_stack = snap.undo_stack;
        if !snap.last_state.display_text.is_empty() && snap.last_state.reading == self.reading {
            self.last_state = snap.last_state.clone();
            return Some(snap.last_state);
        }
        Some(self.convert_live_fast())
    }

    pub fn clear_composing(&mut self) {
        self.raw_romaji.clear();
        self.reading.clear();
        self.cursor_pos = 0;
        self.constraints.clear();
        self.display_pinned.clear();
        self.display_forbidden.clear();
        self.overrides.clear();
        self.locked_prefix.clear();
        self.prev_active_segments.clear();
        self.human_boundary_positions.clear();
        self.glide_word_spans.clear();
        self.last_qwerty_source = QwertyInputSource::None;
        self.standalone_i_span = None;
        self.composing_undo_stack.clear();
        self.last_deleted_char = None;
        self.last_glide_alternates.clear();
        self.last_typo_map.clear();
        self.has_explicit_correction = false;
        self.english_suggestion = None;
    }

    pub fn undo_last_commit(&mut self) -> bool {
        let ng_ok = self.nagamochi.as_mut().map_or(false, |ng| ng.undo_last_commit());
        let te_ok = self.torahime_engine.as_mut().map_or(false, |te| te.undo_last_commit());
        ng_ok || te_ok
    }

    pub fn clear_history(&mut self) {
        if let Some(ref mut ng) = self.nagamochi {
            ng.clear_history();
        }
        if let Some(ref mut te) = self.torahime_engine {
            te.clear_history();
        }
        self.mitsume.clear_cache();
        self.typo_learner.clear();
    }

    pub fn set_incognito(&mut self, incognito: bool) {
        self.incognito = incognito;
        if let Some(ref mut ng) = self.nagamochi {
            ng.set_incognito(incognito);
        }
        if let Some(ref mut te) = self.torahime_engine {
            te.set_incognito(incognito);
        }
    }

    pub fn set_auto_cursor_inside_brackets(&mut self, enabled: bool) {
        self.auto_cursor_inside_brackets = enabled;
    }
}

fn violates_forbidden_reading_boundaries(
    segs: &[(usize, usize, String, String)],
    forbidden: &BTreeSet<usize>,
) -> bool {
    if segs.len() <= 1 || forbidden.is_empty() {
        return false;
    }
    segs[..segs.len() - 1]
        .iter()
        .any(|s| forbidden.contains(&s.1))
}

fn enforce_forbidden_reading_boundaries(
    segs: Vec<(usize, usize, String, String)>,
    forbidden: &BTreeSet<usize>,
) -> Vec<(usize, usize, String, String)> {
    if segs.len() <= 1 || forbidden.is_empty() {
        return segs;
    }
    let mut out: Vec<(usize, usize, String, String)> = Vec::with_capacity(segs.len());
    for seg in segs {
        if let Some(prev) = out.last_mut() {
            if forbidden.contains(&prev.1) && prev.1 == seg.0 {
                prev.1 = seg.1;
                prev.2.push_str(&seg.2);
                prev.3.push_str(&seg.3);
                continue;
            }
        }
        out.push(seg);
    }
    out
}

fn is_literal_symbol_surface(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            !('\u{3041}'..='\u{309F}').contains(&c)
                && !('\u{30A1}'..='\u{30FF}').contains(&c)
                && !('\u{3400}'..='\u{9FFF}').contains(&c)
                && !c.is_ascii_alphanumeric()
        })
}

/// Returns `(open, close, is_open)` if `ch` belongs to a supported paired bracket family.
fn matching_bracket_pair(ch: char) -> Option<(char, char, bool)> {
    const PAIRS: &[(char, char)] = &[
        ('（', '）'),
        ('(', ')'),
        ('「', '」'),
        ('『', '』'),
        ('【', '】'),
        ('〈', '〉'),
        ('《', '》'),
        ('〔', '〕'),
        ('〖', '〗'),
        ('〚', '〛'),
        ('［', '］'),
        ('[', ']'),
        ('｛', '｝'),
        ('{', '}'),
        ('＜', '＞'),
        ('<', '>'),
        ('“', '”'),
        ('‘', '’'),
    ];
    for &(o, c) in PAIRS {
        if ch == o {
            return Some((o, c, true));
        }
        if ch == c {
            return Some((o, c, false));
        }
    }
    None
}

fn is_matched_bracket_pair_str(s: &str) -> bool {
    let mut chars = s.chars();
    let (Some(o), Some(c), None) = (chars.next(), chars.next(), chars.next()) else {
        return false;
    };
    matching_bracket_pair(o).map_or(false, |(po, pc, is_open)| is_open && po == o && pc == c)
}

fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map_or(s.len(), |(i, _)| i)
}

fn map_reading_to_display_pos(segments: &[LiveSegment], r_pos: usize) -> usize {
    if r_pos == 0 {
        return 0;
    }
    for seg in segments {
        if r_pos <= seg.reading_start {
            return seg.display_start;
        }
        if r_pos == seg.reading_end {
            return seg.display_end;
        }
        if r_pos < seg.reading_end {
            let r_span = (seg.reading_end - seg.reading_start).max(1);
            let d_span = seg.display_end - seg.display_start;
            let off = ((r_pos - seg.reading_start) * d_span + r_span / 2) / r_span;
            return (seg.display_start + off).min(seg.display_end);
        }
    }
    segments.last().map_or(0, |s| s.display_end)
}

fn map_display_to_reading_pos(segments: &[LiveSegment], d_pos: usize, r_len: usize) -> usize {
    if d_pos == 0 {
        return 0;
    }
    for seg in segments {
        if d_pos <= seg.display_start {
            return seg.reading_start.min(r_len);
        }
        if d_pos == seg.display_end {
            return seg.reading_end.min(r_len);
        }
        if d_pos < seg.display_end {
            let d_span = (seg.display_end - seg.display_start).max(1);
            let r_span = seg.reading_end.saturating_sub(seg.reading_start);
            let off = ((d_pos - seg.display_start) * r_span + d_span / 2) / d_span;
            return (seg.reading_start + off).min(r_len);
        }
    }
    r_len
}

fn norm_align_char(c: char) -> char {
    let code = c as u32;
    if (0xFF01..=0xFF5E).contains(&code) {
        return char::from_u32(code - 0xFEE0)
            .map(|ch| ch.to_ascii_lowercase())
            .unwrap_or(c);
    }
    match c {
        '。' | '．' => '.',
        '、' | '，' => ',',
        '　' => ' ',
        _ => {
            if c.is_ascii_uppercase() {
                c.to_ascii_lowercase()
            } else {
                torahime_mitsume::lattice::kata_to_hira(c)
            }
        }
    }
}

fn to_large_kana(c: char) -> char {
    match c {
        'ぁ' => 'あ',
        'ぃ' => 'い',
        'ぅ' => 'う',
        'ぇ' => 'え',
        'ぉ' => 'お',
        'ゃ' => 'や',
        'ゅ' => 'ゆ',
        'ょ' => 'よ',
        'っ' => 'つ',
        'ゎ' => 'わ',
        other => other,
    }
}

fn align_step_cost(sc: char, r_slice: &[char]) -> f32 {
    let len = r_slice.len();
    let is_kanji = ('\u{4E00}'..='\u{9FFF}').contains(&sc)
        || ('\u{3400}'..='\u{4DBF}').contains(&sc)
        || matches!(sc, '々' | 'ヶ' | '〆' | '〇');
    if is_kanji {
        return match len {
            0 => 6.0,
            1..=5 => 0.4 + 0.15 * (len as f32 - 2.0).abs(),
            _ => 1.5 + 0.5 * (len - 5) as f32,
        };
    }

    let is_kana = ('\u{3041}'..='\u{309F}').contains(&sc)
        || ('\u{30A1}'..='\u{30FA}').contains(&sc)
        || sc == 'ー';
    if is_kana {
        let ns = norm_align_char(sc);
        return match len {
            0 => 8.0,
            1 => {
                let nr = norm_align_char(r_slice[0]);
                if nr == ns {
                    0.0
                } else if to_large_kana(nr) == to_large_kana(ns) {
                    0.5
                } else if ns == 'ー' && matches!(nr, 'あ' | 'い' | 'う' | 'え' | 'お' | 'ー') {
                    0.5
                } else if nr == 'ー' && matches!(ns, 'あ' | 'い' | 'う' | 'え' | 'お') {
                    0.5
                } else {
                    6.0
                }
            }
            _ => 8.0 + 4.0 * (len - 1) as f32,
        };
    }

    let ns = norm_align_char(sc);
    if ns.is_ascii_alphanumeric() {
        return match len {
            0 => 4.0,
            1 if norm_align_char(r_slice[0]) == ns => 0.0,
            1..=6 => 1.5 + 0.35 * (len as f32 - 2.0).abs(),
            _ => 3.5 + 0.6 * (len - 6) as f32,
        };
    }

    match len {
        0 => 5.0,
        1 if norm_align_char(r_slice[0]) == ns => 0.0,
        1 => 2.5,
        _ => 3.0 + 1.5 * (len - 1) as f32,
    }
}

/// Monotonic DP aligner mapping each surface boundary index `0..=s_chars.len()` to a reading index.
fn align_surface_to_reading(r_chars: &[char], s_chars: &[char]) -> Vec<usize> {
    let s_len = s_chars.len();
    let r_len = r_chars.len();
    if s_len == 0 {
        return vec![0];
    }
    if r_len == 0 {
        return vec![0; s_len + 1];
    }
    let cols = r_len + 1;
    let mut dp = vec![f32::INFINITY; (s_len + 1) * cols];
    let mut prev = vec![0usize; (s_len + 1) * cols];
    dp[0] = 0.0;

    for i in 0..s_len {
        let sc = s_chars[i];
        let row = i * cols;
        let next_row = (i + 1) * cols;
        for j in 0..=r_len {
            let cur = dp[row + j];
            if !cur.is_finite() {
                continue;
            }
            if i + 1 == s_len {
                let cost = cur + align_step_cost(sc, &r_chars[j..r_len]);
                if cost < dp[next_row + r_len] {
                    dp[next_row + r_len] = cost;
                    prev[next_row + r_len] = j;
                }
            } else {
                let max_len = 8usize.min(r_len - j);
                for len in 0..=max_len {
                    let nj = j + len;
                    let cost = cur + align_step_cost(sc, &r_chars[j..nj]);
                    if cost < dp[next_row + nj] {
                        dp[next_row + nj] = cost;
                        prev[next_row + nj] = j;
                    }
                }
            }
        }
    }

    if !dp[s_len * cols + r_len].is_finite() {
        return (0..=s_len)
            .map(|sa| (sa * r_len) / s_len.max(1))
            .collect();
    }
    let mut pos = vec![0usize; s_len + 1];
    let mut cur_r = r_len;
    for i in (1..=s_len).rev() {
        pos[i] = cur_r;
        cur_r = prev[i * cols + cur_r];
    }
    pos[0] = 0;
    pos
}

fn capitalize_first_ascii(s: &str) -> String {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(s.len());
    out.push(first.to_ascii_uppercase());
    out.push_str(chars.as_str());
    out
}

/// Collects up to 4 `(katakana_reading, surface)` pairs matching sub-spans of `gap_reading`
/// for `torahime-engine` Method A on-demand prompt injection.
fn collect_dict_injections(
    gap_reading: &str,
    base_dict: &torahime_mitsume::Dictionary,
    user: &torahime_mitsume::UserLexicon,
    addon: &torahime_mitsume::AddonLexicon,
) -> Vec<(String, String)> {
    let r_chars: Vec<char> = gap_reading
        .chars()
        .map(torahime_mitsume::kata_to_hira)
        .collect();
    let n = r_chars.len();
    let mut out: Vec<(String, String)> = Vec::new();
    let mut seen: rustc_hash::FxHashSet<(String, String)> = rustc_hash::FxHashSet::default();

    // 1. User dictionary entries matching sub-spans (highest priority, non-suppressed).
    for len in (1..=n.min(12)).rev() {
        for start in 0..=(n - len) {
            let sub: String = r_chars[start..start + len].iter().collect();
            for (surf, _) in user.lookup(&sub) {
                if !user.is_suppressed(&sub, surf) {
                    let kata = hira_to_kata(&sub);
                    if seen.insert((kata.clone(), surf.clone())) {
                        out.push((kata, surf.clone()));
                        if out.len() >= 4 {
                            return out;
                        }
                    }
                }
            }
        }
    }

    // 2. Add-on dictionary entries matching sub-spans >= 2 chars whose top surface isn't already #1 in base_dict.
    if addon.entry_count() > 0 {
        for len in (2..=n.min(12)).rev() {
            for start in 0..=(n - len) {
                let sub: String = r_chars[start..start + len].iter().collect();
                let addon_hits = addon.lookup(&sub);
                if addon_hits.is_empty() {
                    continue;
                }
                let base_top = std::cell::RefCell::new(None::<String>);
                base_dict.visit_entries(
                    &sub,
                    |sf, _| {
                        let mut bt = base_top.borrow_mut();
                        if bt.is_none() {
                            *bt = Some(sf.to_string());
                        }
                    },
                    |_, _| {},
                );
                let bt = base_top.into_inner();
                for (surf, _) in addon_hits {
                    if user.is_suppressed(&sub, surf) || surf == &sub {
                        continue;
                    }
                    if bt.as_deref() == Some(surf.as_str()) {
                        continue;
                    }
                    let kata = hira_to_kata(&sub);
                    if seen.insert((kata.clone(), surf.clone())) {
                        out.push((kata, surf.clone()));
                        if out.len() >= 4 {
                            return out;
                        }
                    }
                    break;
                }
            }
        }
    }
    out
}

/// Heuristic script-transition segmenter for pure `NagamochiOnly` / `TorahimeEngineOnly` output,
/// isolating brackets (`（こんにちは）` -> `（ | こんにちは | ）`) and respecting exact display `|` indices.
fn segment_surface_with_reading(
    reading: &str,
    surface: &str,
    display_pinned: &BTreeSet<usize>,
    display_forbidden: &BTreeSet<usize>,
) -> Vec<(usize, usize, String, String)> {
    let r_chars: Vec<char> = reading.chars().collect();
    let s_chars: Vec<char> = surface.chars().collect();
    if s_chars.is_empty() {
        return Vec::new();
    }
    let char_class = |c: char| -> u8 {
        if torahime_mitsume::symbols::is_bracket_char(c) {
            4 // Brackets always isolate
        } else if ('\u{4E00}'..='\u{9FFF}').contains(&c) || ('\u{3400}'..='\u{4DBF}').contains(&c) {
            1 // Kanji
        } else if ('\u{30A1}'..='\u{30FA}').contains(&c) || c == 'ー' {
            2 // Katakana
        } else if c.is_ascii_alphanumeric() {
            3 // Latin/Digit
        } else {
            0 // Hiragana / punct
        }
    };
    let pos = align_surface_to_reading(&r_chars, &s_chars);
    let mut cuts = vec![0usize];
    for i in 1..s_chars.len() {
        let prev_ch = s_chars[i - 1];
        let curr_ch = s_chars[i];
        let prev_c = char_class(prev_ch);
        let curr_c = char_class(curr_ch);
        let is_matched_empty_pair = matching_bracket_pair(prev_ch)
            .is_some_and(|(o, c, is_open)| is_open && o == prev_ch && c == curr_ch);
        let reading_span_has_bracket = {
            let ra = pos[i - 1].min(r_chars.len());
            let rb = pos[i + 1].min(r_chars.len()).max(ra);
            r_chars[ra..rb]
                .iter()
                .any(|&ch| torahime_mitsume::symbols::is_bracket_char(ch))
        };
        let keep_kana_bracket_pair = is_matched_empty_pair && !reading_span_has_bracket;
        let bracket_edge = !keep_kana_bracket_pair
            && (torahime_mitsume::symbols::is_bracket_char(prev_ch)
                || torahime_mitsume::symbols::is_bracket_char(curr_ch));
        if display_pinned.contains(&i)
            || ((prev_c != curr_c || bracket_edge) && !display_forbidden.contains(&i))
        {
            cuts.push(i);
        }
    }
    cuts.push(s_chars.len());
    let mut out = Vec::new();
    for w in cuts.windows(2) {
        let (sa, sb) = (w[0], w[1]);
        let ra = pos[sa];
        let rb = pos[sb].max(ra);
        out.push((
            ra,
            rb,
            r_chars[ra..rb.min(r_chars.len())].iter().collect(),
            s_chars[sa..sb].iter().collect(),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unified_live_bar_boundary_toggle_and_commit() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.update_surrounding_text("あさのてんきは", "でした");
        eng.append_kana("きょうはいいてんきです");
        let st = eng.convert_live();
        assert_eq!(st.display_text, "今日はいい天気です");
        assert!(st.segmented_text.contains('|'), "expected segment dividers: {}", st.segmented_text);

        // Pick an alternate candidate for segment 0 (今日 -> 京) -> marks explicit correction
        let cands = eng.segment_candidates(0);
        assert!(cands.len() >= 2);
        let st2 = eng.select_segment_candidate(0, "京");
        assert!(st2.display_text.starts_with("京"));
        assert!(eng.has_explicit_correction);

        // Toggle existing boundary after segment 0
        let div_idx = st2.segments[0].display_end;
        let _st3 = eng.toggle_boundary_at_display_char(div_idx);

        // Mode switch check
        eng.set_mode(EngineMode::MitsumeOnly);
        assert_eq!(eng.convert_live().mode, EngineMode::MitsumeOnly);
        eng.set_mode(EngineMode::LexiconOnly);
        assert_eq!(eng.convert_live().mode, EngineMode::LexiconOnly);

        let committed = eng.commit();
        assert!(!committed.is_empty());
        assert!(eng.left_context.ends_with(&committed));
    }

    #[test]
    fn test_boundary_delete_merges_and_insert_splits_lexicon_only() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);
        eng.append_kana("きょうはいいてんきです");
        let st = eng.convert_live_fast();
        let initial_count = st.segments.len();
        assert!(initial_count >= 2, "expected multiple segments: {}", st.segmented_text);

        // Deleting an existing divider MUST merge and reduce segment count.
        let first_div = st.segments[0].display_end;
        let merged = eng.toggle_boundary_at_display_char(first_div);
        assert!(
            merged.segments.len() < initial_count,
            "expected deleting | at {first_div} to merge segments: before={} after={}",
            st.segmented_text,
            merged.segmented_text
        );

        // Inserting a divider inside a multi-char segment MUST split and increase segment count.
        let multi = merged
            .segments
            .iter()
            .find(|s| s.display_end - s.display_start >= 2)
            .cloned()
            .expect("expected a multi-char segment to split");
        let before_split = merged.segments.len();
        let split_pos = multi.display_start + 1;
        let split = eng.toggle_boundary_at_display_char(split_pos);
        assert!(
            split.segments.len() > before_split,
            "expected inserting | at {split_pos} to split segment: before={} after={}",
            merged.segmented_text,
            split.segmented_text
        );
    }

    #[test]
    fn test_segment_surface_with_reading_honors_exact_display_boundaries() {
        let mut pinned = BTreeSet::new();
        let mut forbidden = BTreeSet::new();
        let base = segment_surface_with_reading("きょうはいいてんき", "今日はいい天気", &pinned, &forbidden);
        let base_surfaces: Vec<&str> = base.iter().map(|s| s.3.as_str()).collect();
        assert_eq!(base_surfaces, vec!["今日", "はいい", "天気"]);

        // Forbid divider after "今日" (display idx 2) -> merges "今日" + "はいい"
        forbidden.insert(2);
        let merged = segment_surface_with_reading("きょうはいいてんき", "今日はいい天気", &pinned, &forbidden);
        let merged_surfaces: Vec<&str> = merged.iter().map(|s| s.3.as_str()).collect();
        assert_eq!(merged_surfaces, vec!["今日はいい", "天気"]);

        // Pin divider inside "はいい" (display idx 3) -> splits "今日は" | "いい"
        pinned.insert(3);
        let split = segment_surface_with_reading("きょうはいいてんき", "今日はいい天気", &pinned, &forbidden);
        let split_surfaces: Vec<&str> = split.iter().map(|s| s.3.as_str()).collect();
        assert_eq!(split_surfaces, vec!["今日は", "いい", "天気"]);
    }

    #[test]
    fn test_toggle_boundary_at_reading_pos_splits_and_merges_cleanly() {
        for mode in [EngineMode::LexiconOnly, EngineMode::MitsumeOnly] {
            let mut eng = ToraHimeEngine::new_fallback();
            eng.set_mode(mode);
            eng.append_kana("きょうはいいてんきです");
            let base = eng.convert_live_fast();
            assert!(
                base.segments.len() >= 2,
                "mode={mode:?}: expected multiple segments: {}",
                base.segmented_text
            );

            // Delete existing divider after きょう (reading_pos = 3) -> merges segments.
            let div_rpos = 3usize;
            assert!(
                base.segments.iter().any(|s| s.reading_end == div_rpos),
                "mode={mode:?}: expected initial segment ending at r_pos={div_rpos}, got {:?}",
                base.segments
            );
            let merged = eng.toggle_boundary_at_reading_pos(div_rpos);
            assert!(
                merged.segments.len() < base.segments.len(),
                "mode={mode:?}: expected merge at r_pos={div_rpos}: before={} after={}",
                base.segmented_text,
                merged.segmented_text
            );

            // Insert divider inside きょう (reading_pos = 1) -> splits segment.
            let split = eng.toggle_boundary_at_reading_pos(1);
            assert!(
                split.segments.len() > merged.segments.len(),
                "mode={mode:?}: expected split at r_pos=1: before={} after={}",
                merged.segmented_text,
                split.segmented_text
            );
            assert!(
                split.segments.iter().any(|s| s.reading_end == 1),
                "mode={mode:?}: expected segment ending at reading_end=1, got {:?}",
                split.segments
            );

            // Delete the newly added divider at reading_pos = 1 -> merges back.
            let remerged = eng.toggle_boundary_at_reading_pos(1);
            assert!(
                remerged.segments.len() < split.segments.len(),
                "mode={mode:?}: expected re-merge at r_pos=1: before={} after={}",
                split.segmented_text,
                remerged.segmented_text
            );
        }
    }

    #[test]
    fn test_seamless_romaji_and_english_suggestion() {
        let mut eng = ToraHimeEngine::new_fallback();
        for ch in "hello".chars() {
            eng.append_romaji(&ch.to_string());
        }
        let st = eng.convert_live();
        assert_eq!(st.english_suggestion.as_deref(), Some("hello"));
    }

    #[test]
    fn test_cursor_move_insert_delete_modifier_in_middle() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);
        eng.append_kana("きょうはてんき");
        let st0 = eng.convert_live_fast();
        assert_eq!(st0.cursor_reading_pos, 7);
        assert_eq!(st0.cursor_display_pos, st0.display_text.chars().count());

        // Move left 3 chars (before てんき, right after は).
        let st1 = eng.move_cursor(-3);
        assert_eq!(st1.cursor_reading_pos, 4);
        assert_eq!(st1.display_text, st0.display_text); // moving cursor does NOT commit or clear!

        // Insert いい in the middle.
        eng.append_kana("いい");
        let st2 = eng.convert_live_fast();
        assert_eq!(eng.reading, "きょうはいいてんき");
        assert_eq!(st2.display_text, "今日はいい天気");
        assert_eq!(st2.cursor_reading_pos, 6);

        // Delete one char before cursor (removes one い).
        assert!(eng.backspace());
        assert_eq!(eng.reading, "きょうはいてんき");
        assert_eq!(eng.cursor_pos, 5);

        // Cycle modifier on character before cursor (い -> ぃ).
        assert!(eng.apply_modifier_cycle());
        assert_eq!(eng.reading, "きょうはぃてんき");

        // Moving to position 0 makes backspace return false without corrupting reading.
        let st_start = eng.move_cursor(-100);
        assert_eq!(st_start.cursor_reading_pos, 0);
        assert!(!eng.backspace());
        assert_eq!(eng.reading, "きょうはぃてんき");
    }

    #[test]
    fn test_prefix_auto_freeze_keeps_stable_prefix_and_unfreezes_on_edit() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);
        // 15 chars -> きょう (end=3) satisfies re + 12 <= r_len (15 <= 15).
        eng.append_kana("きょうはいいてんきですねあした");
        let st1 = eng.convert_live_fast();
        assert!(st1.frozen_reading_len >= 3, "expected leading segment frozen: {st1:?}");
        assert!(st1.segments[0].locked);

        // Moving cursor into frozen prefix and deleting must unfreeze from edit point.
        let frozen_end = st1.frozen_reading_len;
        eng.move_cursor(-(eng.reading.chars().count() as isize - (frozen_end as isize - 1)));
        assert!(eng.backspace());
        let st2 = eng.convert_live_fast();
        assert!(st2.frozen_reading_len < frozen_end, "expected unfreeze on prefix edit: before={frozen_end} after={}", st2.frozen_reading_len);
    }

    #[test]
    fn test_human_boundary_and_override_preserved_on_subsequent_edits() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::MitsumeOnly);
        eng.append_kana("きょうはいいてんきです");
        let base = eng.convert_live_fast();
        assert!(base.segments.len() >= 3, "expected >=3 segs: {}", base.segmented_text);

        // Human overrides segment 0 (今日 -> 京) -> pins [0..3].
        let ov = eng.select_segment_candidate(0, "京");
        assert!(ov.display_text.starts_with("京"), "got {}", ov.display_text);
        assert!(eng.overrides.contains_key(&(0, 3)));

        // Adjusting a later boundary (inside てんき at r_pos = 8) must NOT clear the earlier override!
        let later = eng.toggle_boundary_at_reading_pos(8);
        assert!(later.display_text.starts_with("京"), "expected override preserved: {}", later.segmented_text);
        assert!(eng.overrides.contains_key(&(0, 3)));
        assert!(later.segments.iter().any(|s| s.reading_end == 8));
        // Previously human-validated segment [0..3] should now be locked in prefix!
        assert!(later.segments[0].locked, "expected prior human-validated segment locked: {:?}", later.segments);
    }

    #[test]
    fn test_single_char_does_not_auto_convert_until_candidate_selected() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::MitsumeOnly);
        eng.append_kana("あ");
        let st = eng.convert_live_fast();
        assert_eq!(st.display_text, "あ");
        assert_eq!(st.segments.len(), 1);
        assert_eq!(st.segments[0].surface, "あ");

        let refined = eng.refine_live_cancellable(None).expect("refine result");
        assert_eq!(refined.display_text, "あ");

        let cands = eng.segment_candidates(0);
        assert!(!cands.is_empty());
        let picked = eng.select_segment_candidate(0, "亜");
        assert_eq!(picked.display_text, "亜");
    }

    #[test]
    fn test_undo_composing_and_reconvert_last_commit() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);
        eng.append_kana("きょうは");
        let s1 = eng.convert_live_fast();
        assert_eq!(s1.display_text, "今日は");

        eng.append_kana("てんき");
        let s2 = eng.convert_live_fast();
        assert_eq!(s2.display_text, "今日は天気");

        // Undo restores previous composing snapshot ("きょうは").
        let u1 = eng.undo_composing().expect("undo composing should succeed");
        assert_eq!(u1.reading, "きょうは");
        assert_eq!(u1.display_text, "今日は");

        // Commit then reconvert restores the exact composing state.
        let committed = eng.commit();
        assert_eq!(committed, "今日は");
        assert!(eng.reading.is_empty());

        let reconv = eng.reconvert_last_commit().expect("reconvert should succeed");
        assert_eq!(reconv.reading, "きょうは");
        assert_eq!(reconv.display_text, "今日は");
        assert!(eng.left_context.is_empty());
        assert!(eng.reconvert_last_commit().is_none(), "cannot reconvert while composing");
    }

    #[test]
    fn test_reconvert_last_commit_preserves_exact_state_and_first_char() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);
        eng.append_kana("きょうはいいてんき");
        let before_commit = eng.convert_live();
        assert!(!before_commit.display_text.is_empty());
        assert_eq!(before_commit.reading, "きょうはいいてんき");

        let committed = eng.commit();
        assert_eq!(committed, before_commit.display_text);
        assert!(eng.reading.is_empty());

        let restored = eng
            .reconvert_last_commit()
            .expect("reconvert should restore exact pre-commit state");
        assert_eq!(restored.display_text, before_commit.display_text);
        assert_eq!(restored.reading, before_commit.reading);
        assert_eq!(restored.segments, before_commit.segments);
        assert_eq!(restored.cursor_display_pos, before_commit.cursor_display_pos);
        assert_eq!(
            restored.display_text.chars().next(),
            before_commit.display_text.chars().next()
        );

        // Subsequent edits continue from the restored composing state cleanly.
        eng.append_kana("です");
        let after_edit = eng.convert_live_fast();
        assert!(after_edit.reading.starts_with("きょうはいいてんき"));
        assert!(after_edit.reading.ends_with("です"));
    }

    #[test]
    fn test_bracket_candidates_and_inline_brackets() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);
        eng.append_kana("かっこ");
        let _ = eng.convert_live_fast();
        let cands = eng.segment_candidates(0);
        let texts: Vec<&str> = cands.iter().map(|c| c.text.as_str()).collect();
        assert!(
            texts.contains(&"（）") || texts.contains(&"「」") || texts.contains(&"()"),
            "expected bracket candidates for かっこ, got {texts:?}"
        );

        eng.clear_composing();
        eng.append_kana("「きょう」");
        let inline = eng.convert_live_fast();
        assert!(inline.display_text.contains('「') && inline.display_text.contains('」'), "got {}", inline.display_text);
        assert!(inline.display_text.contains("今日"), "got {}", inline.display_text);
    }

    #[test]
    fn test_mixed_ascii_digits_in_composing() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);
        eng.append_kana("きょうは100です");
        let s1 = eng.convert_live_fast();
        assert_eq!(s1.segmented_text, "今日|は|100|です");

        eng.clear_composing();
        eng.append_kana("にほんごIME");
        let s2 = eng.convert_live_fast();
        assert_eq!(s2.segmented_text, "日本語|IME");
    }

    #[test]
    fn test_refine_cancellation_preserves_state() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::Hybrid);
        eng.append_kana("きょうはいいてんきですねあした");
        let fast = eng.convert_live_fast();
        let frozen_before = eng.locked_prefix.clone();
        let prev_active_before = eng.prev_active_segments.clone();
        let last_state_before = eng.last_state.clone();

        let cancel = AtomicBool::new(true);
        assert!(eng.refine_live_cancellable(Some(&cancel)).is_none());
        assert_eq!(eng.locked_prefix.len(), frozen_before.len());
        assert_eq!(eng.prev_active_segments, prev_active_before);
        assert_eq!(eng.last_state.display_text, last_state_before.display_text);
        assert_eq!(eng.last_state.display_text, fast.display_text);
    }

    #[test]
    fn test_bracket_reading_replacement_and_paired_conversion() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);
        eng.append_kana("かっこ");
        let _ = eng.convert_live_fast();
        let after_pick = eng.select_segment_candidate(0, "「」");
        assert_eq!(eng.reading, "「」");
        assert_eq!(after_pick.display_text, "「」");
        assert_eq!(after_pick.cursor_reading_pos, 1, "cursor should auto-move inside 「」");
        assert_eq!(after_pick.segments.len(), 2, "expected split pair segments: {:?}", after_pick.segments);

        // Cursor is already between 「 and 」 so typing あいうえお -> 「あいうえお」 (NOT かっあいうえおこ!).
        eng.append_kana("あいうえお");
        let inserted = eng.convert_live_fast();
        assert_eq!(inserted.display_text, "「あいうえお」");

        // Convert opening bracket 「 to （ -> matching closing 」 converts to ） simultaneously!
        let paired = eng.select_segment_candidate(0, "（");
        assert_eq!(paired.display_text, "（あいうえお）");

        // Nested brackets: （a（b）c） -> change outer （ to [ -> only outer ） becomes ]!
        eng.clear_composing();
        eng.append_kana("（a（b）c）");
        let nested = eng.convert_live_fast();
        assert_eq!(nested.display_text, "（a（b）c）");
        let nested_after = eng.select_segment_candidate(0, "[");
        assert_eq!(nested_after.display_text, "[a（b）c]");
    }

    #[test]
    fn test_auto_cursor_inside_brackets_variants() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);

        // Pair insertion from symbol palette moves cursor inside and pins split boundary.
        eng.append_kana("()");
        let st_pair = eng.convert_live_fast();
        assert_eq!(st_pair.display_text, "()");
        assert_eq!(st_pair.cursor_reading_pos, 1);
        assert_eq!(st_pair.segments.len(), 2);
        eng.append_kana("x");
        assert_eq!(eng.convert_live_fast().display_text, "(x)");

        // Consecutive open + close brackets move cursor inside.
        eng.clear_composing();
        eng.append_kana("（");
        eng.append_kana("）");
        assert_eq!(eng.cursor_pos, 1);
        eng.append_kana("y");
        assert_eq!(eng.convert_live_fast().display_text, "（y）");

        // When disabled, cursor remains at the end.
        eng.clear_composing();
        eng.set_auto_cursor_inside_brackets(false);
        eng.append_kana("()");
        assert_eq!(eng.cursor_pos, 2);
        eng.clear_composing();
        eng.append_kana("(");
        eng.append_kana(")");
        assert_eq!(eng.cursor_pos, 2);
        eng.clear_composing();
        eng.append_kana("かっこ");
        let _ = eng.convert_live_fast();
        let after_pick = eng.select_segment_candidate(0, "「」");
        assert_eq!(after_pick.cursor_reading_pos, 2);
    }

    #[test]
    fn test_nagamochi_only_boundary_toggle_reconverts_constraints() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::NagamochiOnly);
        eng.reading = "きょうはいいてんき".into();
        eng.last_state = LiveConversionState {
            mode: EngineMode::NagamochiOnly,
            reading: "きょうはいいてんき".into(),
            raw_romaji: String::new(),
            display_text: "今日はいい天気".into(),
            segmented_text: "今日|はいい|天気".into(),
            segments: vec![
                LiveSegment { reading_start: 0, reading_end: 3, reading: "きょう".into(), surface: "今日".into(), display_start: 0, display_end: 2, locked: false },
                LiveSegment { reading_start: 3, reading_end: 6, reading: "はいい".into(), surface: "はいい".into(), display_start: 2, display_end: 5, locked: false },
                LiveSegment { reading_start: 6, reading_end: 9, reading: "てんき".into(), surface: "天気".into(), display_start: 5, display_end: 7, locked: false },
            ],
            used_mitsume_neural: false,
            used_nagamochi: true,
            used_correction_rag: false,
            latency_us: 0,
            english_suggestion: None,
            cursor_reading_pos: 9,
            cursor_display_pos: 7,
            frozen_reading_len: 0,
        };
        let merged = eng.toggle_boundary_at_reading_pos(3);
        assert!(eng.constraints.forbidden.contains(&3));
        assert!(merged.segments.iter().all(|s| s.reading_end != 3 || s.reading_end == 9));

        let split_pos = merged
            .segments
            .iter()
            .find(|s| s.reading_end - s.reading_start >= 2)
            .map(|s| s.reading_start + 1)
            .expect("expected at least one multi-char segment to split");
        let split = eng.toggle_boundary_at_reading_pos(split_pos);
        assert!(eng.constraints.pinned.contains(&split_pos));
        assert!(split.segments.iter().any(|s| s.reading_end == split_pos));
    }

    #[test]
    fn test_boundary_toggle_reverts_and_reconverts_constraints() {
        // Split repro matching screenshot: くぎり | せんそうさ | の -> split at 5 -> くぎり | せん | そうさ | の
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::TorahimeEngineOnly);
        eng.mitsume
            .user_lexicon
            .import_mozc_tsv(
                "くぎり\t区切り\t名詞\nせん\t線\t名詞\nそうさ\t操作\t名詞\nせんそうさ\t戦争\t名詞\nの\tの\t助詞\nきょう\t今日\t名詞\nと\tと\t助詞\nきょうと\t京都\t地名\n",
            );
        eng.append_kana("くぎりせんそうさの");
        let _initial = eng.convert_live();
        // Force a known starting state representing `くぎり | せんそうさ | の` (no split at 5)
        eng.constraints.clear();
        eng.constraints.pinned.insert(3);
        eng.constraints.pinned.insert(8);
        eng.constraints.forbidden.insert(5);
        let before = eng.convert_live();
        assert_eq!(before.display_text, "区切り戦争の");
        let split = eng.toggle_boundary_at_reading_pos(5);
        assert_eq!(split.display_text, "区切り線操作の");
        assert!(split.segments.iter().any(|s| s.reading == "せん" && s.surface == "線"));
        assert!(split.segments.iter().any(|s| s.reading == "そうさ" && s.surface == "操作"));

        // Merge repro: きょう | と -> remove divider at 3 -> 京都
        eng.clear_composing();
        eng.append_kana("きょうと");
        eng.constraints.pinned.insert(3);
        let split_kt = eng.convert_live();
        assert_eq!(split_kt.display_text, "今日と");
        let merged_kt = eng.toggle_boundary_at_reading_pos(3);
        assert_eq!(merged_kt.display_text, "京都");
    }

    #[test]
    fn test_english_glide_inserts_english_directly() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);
        let cands = vec![
            GlideCandidate { text: "answer".into(), raw_keys: "answer".into(), lang: LanguageHint::English, score: 1.2 },
            GlideCandidate { text: "あんせr".into(), raw_keys: "anser".into(), lang: LanguageHint::JapaneseKana, score: -2.2 },
        ];
        eng.apply_glide_candidates(&cands);
        let st = eng.convert_live_fast();
        assert_eq!(st.display_text, "Answer");
        assert_eq!(st.english_suggestion, None);
    }

    #[test]
    fn test_typo_fallback_auto_suggests_transposition() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);
        eng.append_kana("こにんちは");
        let st = eng.convert_live_fast();
        assert_eq!(st.display_text, "こんにちは");
        let _ = eng.select_segment_candidate(0, "こんにちは");
        assert!(eng.typo_learner.transposition_count >= 1);
    }

    #[test]
    fn test_dp_surface_to_reading_alignment_for_nagamochi_only() {
        let empty = BTreeSet::new();

        // Exact screenshot repro: ディレクトリ|名|について (large い & small ぃ)
        let dir1 = segment_surface_with_reading("でいれくとりめいについて", "ディレクトリ名について", &empty, &empty);
        let pairs1: Vec<(&str, &str)> = dir1.iter().map(|s| (s.2.as_str(), s.3.as_str())).collect();
        assert_eq!(pairs1, vec![("でいれくとり", "ディレクトリ"), ("めい", "名"), ("について", "について")]);

        let dir2 = segment_surface_with_reading("でぃれくとりめいについて", "ディレクトリ名について", &empty, &empty);
        let pairs2: Vec<(&str, &str)> = dir2.iter().map(|s| (s.2.as_str(), s.3.as_str())).collect();
        assert_eq!(pairs2, vec![("でぃれくとり", "ディレクトリ"), ("めい", "名"), ("について", "について")]);

        // Kanji compression across multiple segments: きょう|はいい|てんき
        let wx = segment_surface_with_reading("きょうはいいてんき", "今日はいい天気", &empty, &empty);
        let wx_reads: Vec<&str> = wx.iter().map(|s| s.2.as_str()).collect();
        assert_eq!(wx_reads, vec!["きょう", "はいい", "てんき"]);

        // ASCII acronym read in kana: pdfとファイル
        let pdf = segment_surface_with_reading("ぴーでぃーえふとふぁいる", "pdfとファイル", &empty, &empty);
        let pdf_pairs: Vec<(&str, &str)> = pdf.iter().map(|s| (s.2.as_str(), s.3.as_str())).collect();
        assert_eq!(pdf_pairs, vec![("ぴーでぃーえふ", "pdf"), ("と", "と"), ("ふぁいる", "ファイル")]);

        // NagamochiOnly split at reading boundary 3 inside merged "きょうはいい" / "今日はいい"
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::NagamochiOnly);
        eng.reading = "きょうはいい".into();
        eng.last_state = LiveConversionState {
            mode: EngineMode::NagamochiOnly,
            reading: "きょうはいい".into(),
            raw_romaji: String::new(),
            display_text: "今日はいい".into(),
            segmented_text: "今日はいい".into(),
            segments: vec![LiveSegment {
                reading_start: 0,
                reading_end: 6,
                reading: "きょうはいい".into(),
                surface: "今日はいい".into(),
                display_start: 0,
                display_end: 5,
                locked: false,
            }],
            used_mitsume_neural: false,
            used_nagamochi: true,
            used_correction_rag: false,
            latency_us: 0,
            english_suggestion: None,
            cursor_reading_pos: 6,
            cursor_display_pos: 5,
            frozen_reading_len: 0,
        };
        let split = eng.toggle_boundary_at_reading_pos(3);
        assert!(eng.constraints.pinned.contains(&3));
        assert!(split.segments.iter().any(|s| s.reading_end == 3 && s.surface == "今日"));
        assert!(split.segments.iter().any(|s| s.reading_start == 3));
    }

    #[test]
    fn test_torahime_engine_only_mode_default_and_fallback() {
        let mut eng = ToraHimeEngine::new_fallback();
        assert_eq!(eng.mode, EngineMode::TorahimeEngineOnly);
        assert!(eng.mode.is_rwkv_direct());
        assert!(!eng.is_torahime_engine_loaded());

        eng.append_kana("きょうはいいてんき");
        let st = eng.convert_live();
        assert_eq!(st.mode, EngineMode::TorahimeEngineOnly);
        assert_eq!(st.display_text, "今日はいい天気");
        assert!(st.segmented_text.contains('|'));
    }

    #[test]
    fn test_bracket_segmentation_and_halfwidth_conversion() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);

        eng.append_kana("（こんにちは）");
        let st = eng.convert_live_fast();
        let surfaces: Vec<&str> = st.segments.iter().map(|s| s.surface.as_str()).collect();
        assert_eq!(surfaces, vec!["（", "こんにちは", "）"], "got {surfaces:?}");

        // Selecting half-width opening bracket converts partner closing bracket too!
        let cands = eng.segment_candidates(0);
        let texts: Vec<&str> = cands.iter().map(|c| c.text.as_str()).collect();
        assert!(texts.contains(&"("), "expected half-width '(' candidate, got {texts:?}");
        let converted = eng.select_segment_candidate(0, "(");
        assert_eq!(converted.display_text, "(こんにちは)");

        // Empty pair （） must also split into two segments.
        eng.clear_composing();
        eng.append_kana("（）");
        let empty_pair = eng.convert_live_fast();
        let pair_surfaces: Vec<&str> = empty_pair.segments.iter().map(|s| s.surface.as_str()).collect();
        assert_eq!(pair_surfaces, vec!["（", "）"], "got {pair_surfaces:?}");

        // Also check heuristic segment_surface_with_reading for RWKV direct modes.
        let empty = BTreeSet::new();
        let rwkv_segs = segment_surface_with_reading("（こんにちは）", "（こんにちは）", &empty, &empty);
        let rwkv_surfaces: Vec<&str> = rwkv_segs.iter().map(|s| s.3.as_str()).collect();
        assert_eq!(rwkv_surfaces, vec!["（", "こんにちは", "）"]);

        // Non-kana gaps must stay intact during heavy refine in TorahimeEngineOnly.
        eng.set_mode(EngineMode::TorahimeEngineOnly);
        eng.clear_composing();
        eng.append_kana("（）");
        let _ = eng.convert_live_fast();
        let refined_brackets = eng.refine_live_cancellable(None).expect("refine");
        assert_eq!(refined_brackets.display_text, "（）");
    }

    #[test]
    fn test_glide_auto_space_auto_cap_and_word_backspace() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);
        // Defaults are all true.
        assert!(eng.glide_cfg.auto_space);
        assert!(eng.glide_cfg.auto_capitalize_first);
        assert!(eng.glide_cfg.backspace_delete_word);

        let hello = vec![GlideCandidate {
            text: "hello".into(),
            raw_keys: "hello".into(),
            lang: LanguageHint::English,
            score: 1.5,
        }];
        let world = vec![GlideCandidate {
            text: "world".into(),
            raw_keys: "world".into(),
            lang: LanguageHint::English,
            score: 1.5,
        }];

        eng.apply_glide_candidates(&hello);
        assert_eq!(eng.convert_live_fast().display_text, "Hello");
        eng.apply_glide_candidates(&world);
        assert_eq!(eng.convert_live_fast().display_text, "Hello world");

        // Whole-word glide backspace deletes " world".
        assert!(eng.backspace());
        assert_eq!(eng.convert_live_fast().display_text, "Hello");

        // Turn all options OFF -> lowercase, no space, single-char backspace.
        eng.glide_cfg = GlideConfig {
            auto_space: false,
            auto_capitalize_first: false,
            backspace_delete_word: false,
        };
        eng.clear_composing();
        eng.apply_glide_candidates(&hello);
        assert_eq!(eng.convert_live_fast().display_text, "hello");
        eng.apply_glide_candidates(&world);
        assert_eq!(eng.convert_live_fast().display_text, "helloworld");
        assert!(eng.backspace());
        assert_eq!(eng.convert_live_fast().display_text, "helloworl");
    }

    #[test]
    fn test_qwerty_context_aware_i_switching() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);

        // Case 1: standalone tap 'i' -> 'い', then English glide "think" -> retroactively flips to "I think".
        eng.append_romaji("i");
        assert_eq!(eng.reading, "い");
        eng.apply_glide_candidates(&[GlideCandidate {
            text: "think".into(),
            raw_keys: "think".into(),
            lang: LanguageHint::English,
            score: 1.2,
        }]);
        assert_eq!(eng.convert_live_fast().display_text, "I think");

        // Case 2: English glide "hello", then tap 'i' -> "Hello I".
        eng.clear_composing();
        eng.apply_glide_candidates(&[GlideCandidate {
            text: "hello".into(),
            raw_keys: "hello".into(),
            lang: LanguageHint::English,
            score: 1.2,
        }]);
        eng.append_romaji("i");
        assert_eq!(eng.convert_live_fast().display_text, "Hello I");

        // Case 3: Japanese romaji "きょうは" + tap 'i' -> "きょうはい" (kana, NOT I).
        eng.clear_composing();
        for ch in "kyouha".chars() {
            eng.append_romaji(&ch.to_string());
        }
        eng.append_romaji("i");
        assert_eq!(eng.reading, "きょうはい");

        // Case 4: consonant "k" + "i" -> "き".
        eng.clear_composing();
        eng.append_romaji("k");
        eng.append_romaji("i");
        assert_eq!(eng.reading, "き");

        // Case 5: "Hello I" followed by Japanese glide -> flips "I" back to "い".
        eng.clear_composing();
        eng.apply_glide_candidates(&[GlideCandidate {
            text: "hello".into(),
            raw_keys: "hello".into(),
            lang: LanguageHint::English,
            score: 1.2,
        }]);
        eng.append_romaji("i");
        assert_eq!(eng.convert_live_fast().display_text, "Hello I");
        eng.apply_glide_candidates(&[GlideCandidate {
            text: "てんき".into(),
            raw_keys: "tenki".into(),
            lang: LanguageHint::JapaneseKana,
            score: 1.2,
        }]);
        assert!(
            eng.reading.contains("いてんき") || eng.reading.contains("い てんき"),
            "expected 'I' to flip back to 'い' before JP glide, got reading={:?}",
            eng.reading
        );
    }

    #[test]
    fn test_katakana_prioritized_over_english_in_segment_candidates() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);

        let dir = std::env::temp_dir().join("torahime_core_addon_test");
        let _ = std::fs::create_dir_all(&dir);
        let tsv = dir.join("pokemon.tsv");
        std::fs::write(
            &tsv,
            "ぴかちゅう\tPikachu\tアルファベット\nぴかちゅう\tピカチュウ\t固有名詞\n",
        )
        .unwrap();
        assert!(eng.set_addon_dict_files(&[tsv.as_path()]) >= 2);

        eng.append_kana("ぴかちゅう");
        let _ = eng.convert_live_fast();
        let cands = eng.segment_candidates(0);
        let texts: Vec<&str> = cands.iter().map(|c| c.text.as_str()).collect();
        let kata_pos = texts.iter().position(|&t| t == "ピカチュウ").expect("ピカチュウ missing");
        let eng_pos = texts.iter().position(|&t| t == "Pikachu").expect("Pikachu missing");
        assert!(
            kata_pos < eng_pos,
            "expected カタカナ before English, got {texts:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_rwkv_carryover_preview_no_lexicon_flicker_and_mid_edit() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::TorahimeEngineOnly);
        eng.reading = "どろわー".to_string();
        eng.cursor_pos = 4;
        eng.last_state = LiveConversionState {
            mode: EngineMode::TorahimeEngineOnly,
            reading: "どろわー".to_string(),
            raw_romaji: String::new(),
            display_text: "ドロワー".to_string(),
            segmented_text: "ドロワー".to_string(),
            segments: vec![LiveSegment {
                reading_start: 0,
                reading_end: 4,
                reading: "どろわー".to_string(),
                surface: "ドロワー".to_string(),
                display_start: 0,
                display_end: 4,
                locked: false,
            }],
            used_mitsume_neural: false,
            used_nagamochi: true,
            used_correction_rag: false,
            latency_us: 0,
            english_suggestion: None,
            cursor_reading_pos: 4,
            cursor_display_pos: 4,
            frozen_reading_len: 0,
        };

        // Append "は": carryover MUST keep "ドロワー" intact (never flicker to "ドロわーは").
        eng.append_kana("は");
        let st = eng.convert_rwkv_carryover_preview(false);
        assert_eq!(st.display_text, "ドロワーは");
        assert!(!st.used_nagamochi);
        assert!(!st.used_mitsume_neural);

        // Undo composing MUST restore exact previous LiveConversionState ("ドロワー", used_nagamochi=true).
        let undone = eng.undo_composing().expect("expected composing undo");
        assert_eq!(undone.display_text, "ドロワー");
        assert!(undone.used_nagamochi);

        // Mid-phrase edit preserves both prefix and suffix segments.
        eng.reading = "きょうはれ".to_string();
        eng.cursor_pos = 5;
        eng.last_state = LiveConversionState {
            mode: EngineMode::TorahimeEngineOnly,
            reading: "きょうはれ".to_string(),
            raw_romaji: String::new(),
            display_text: "今日晴れ".to_string(),
            segmented_text: "今日|晴れ".to_string(),
            segments: vec![
                LiveSegment {
                    reading_start: 0,
                    reading_end: 3,
                    reading: "きょう".to_string(),
                    surface: "今日".to_string(),
                    display_start: 0,
                    display_end: 2,
                    locked: false,
                },
                LiveSegment {
                    reading_start: 3,
                    reading_end: 5,
                    reading: "はれ".to_string(),
                    surface: "晴れ".to_string(),
                    display_start: 2,
                    display_end: 4,
                    locked: false,
                },
            ],
            used_mitsume_neural: false,
            used_nagamochi: true,
            used_correction_rag: false,
            latency_us: 0,
            english_suggestion: None,
            cursor_reading_pos: 5,
            cursor_display_pos: 4,
            frozen_reading_len: 0,
        };
        eng.cursor_pos = 3;
        eng.append_kana("は");
        let mid = eng.convert_rwkv_carryover_preview(false);
        assert_eq!(mid.display_text, "今日は晴れ");
    }

    #[test]
    fn test_kana_kakko_bracket_pair_stays_single_segment_and_converts_to_kagikakko() {
        let pinned = BTreeSet::new();
        let forbidden = BTreeSet::new();

        // Standalone kana "かっこ" -> "()" stays one segment.
        let solo = segment_surface_with_reading("かっこ", "()", &pinned, &forbidden);
        assert_eq!(solo.len(), 1, "expected single segment for かっこ->(), got {solo:?}");
        assert_eq!(solo[0].2, "かっこ");
        assert_eq!(solo[0].3, "()");

        // Inside a sentence: "せっていでかっこ" -> "設定で()" keeps ("かっこ", "()") as one segment.
        let sent = segment_surface_with_reading("せっていでかっこ", "設定で()", &pinned, &forbidden);
        let surfaces: Vec<&str> = sent.iter().map(|s| s.3.as_str()).collect();
        assert!(
            surfaces.contains(&"()"),
            "expected () unsplit in sentence segments, got {sent:?}"
        );
        let kakko_seg = sent.iter().find(|s| s.3 == "()").unwrap();
        assert_eq!(kakko_seg.2, "かっこ");

        // Literal "()" -> "()" still isolates brackets into "(" | ")".
        let lit = segment_surface_with_reading("()", "()", &pinned, &forbidden);
        let lit_surfaces: Vec<&str> = lit.iter().map(|s| s.3.as_str()).collect();
        assert_eq!(lit_surfaces, vec!["(", ")"]);

        // segment_candidates on ("かっこ", "()") includes "「」", "（）", "括弧".
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::TorahimeEngineOnly);
        eng.reading = "かっこ".to_string();
        eng.cursor_pos = 3;
        eng.last_state = LiveConversionState {
            mode: EngineMode::TorahimeEngineOnly,
            reading: "かっこ".to_string(),
            raw_romaji: String::new(),
            display_text: "()".to_string(),
            segmented_text: "()".to_string(),
            segments: vec![LiveSegment {
                reading_start: 0,
                reading_end: 3,
                reading: "かっこ".to_string(),
                surface: "()".to_string(),
                display_start: 0,
                display_end: 2,
                locked: false,
            }],
            used_mitsume_neural: false,
            used_nagamochi: true,
            used_correction_rag: false,
            latency_us: 0,
            english_suggestion: None,
            cursor_reading_pos: 3,
            cursor_display_pos: 2,
            frozen_reading_len: 0,
        };
        let cands = eng.segment_candidates(0);
        let texts: Vec<&str> = cands.iter().map(|c| c.text.as_str()).collect();
        assert!(texts.contains(&"「」"), "missing 「」 in {texts:?}");
        assert!(texts.contains(&"（）"), "missing （） in {texts:?}");
        assert!(texts.contains(&"括弧"), "missing 括弧 in {texts:?}");
    }

    #[test]
    fn test_move_cursor_saturating_start_end() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);
        eng.append_kana("きょうはいいてんき");
        let _ = eng.convert_live_fast();

        let to_start = eng.move_cursor(-1_000_000);
        assert_eq!(to_start.cursor_reading_pos, 0);
        assert_eq!(to_start.cursor_display_pos, 0);
        assert_eq!(eng.reading, "きょうはいいてんき");

        let to_end = eng.move_cursor(1_000_000);
        assert_eq!(to_end.cursor_reading_pos, 9);
        assert_eq!(to_end.cursor_display_pos, to_end.display_text.chars().count());
    }

    #[test]
    fn test_commit_undo_stack_persists_across_edits_and_multiple_commits() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);

        eng.append_kana("きょう");
        let c1 = eng.commit();
        assert!(!c1.is_empty());

        eng.append_kana("てんき");
        let c2 = eng.commit();
        assert!(!c2.is_empty());

        // Starting new composing edits and backspacing must NOT wipe commit_undo_stack.
        eng.append_kana("あ");
        eng.backspace();
        assert!(eng.reading.is_empty());

        let r2 = eng.reconvert_last_commit().expect("expected c2 reconvert");
        assert_eq!(r2.reading, "てんき");
        eng.clear_composing();

        let r1 = eng.reconvert_last_commit().expect("expected c1 reconvert");
        assert_eq!(r1.reading, "きょう");
    }

    #[test]
    fn test_whitespace_in_reading_is_literal_anchor_with_width_candidates() {
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::LexiconOnly);
        eng.append_kana("きょう はれ");
        let st = eng.convert_live_fast();
        assert!(
            st.display_text.contains(' '),
            "expected literal ASCII space preserved in {}",
            st.display_text
        );
        let sp_idx = st
            .segments
            .iter()
            .position(|s| s.reading == " ")
            .expect("expected literal space segment");
        let cands = eng.segment_candidates(sp_idx);
        let texts: Vec<&str> = cands.iter().map(|c| c.text.as_str()).collect();
        assert!(texts.contains(&" "), "missing half-width space in {texts:?}");
        assert!(texts.contains(&"　"), "missing full-width space in {texts:?}");
    }

    #[test]
    #[ignore = "requires TORAHIME_TEST_GGUF_DIR"]
    fn test_real_gguf_torahime_engine_boundary_reconvert() {
        let dir = std::env::var("TORAHIME_TEST_GGUF_DIR")
            .expect("set TORAHIME_TEST_GGUF_DIR to run real GGUF boundary repro");
        let model_path = Path::new(&dir).join("torahime_engine_s8_q4_k_m.gguf");
        assert!(model_path.exists(), "missing model: {}", model_path.display());
        let mut eng = ToraHimeEngine::new_fallback();
        eng.set_mode(EngineMode::TorahimeEngineOnly);
        eng.load_torahime_engine_gguf(&model_path, false, 16, Some(4))
            .expect("failed to load s8_q4_k_m");
        eng.append_kana("くぎりせんそうさの");
        let initial = eng.convert_live();
        println!("initial: display={:?} segs={:?}", initial.display_text, initial.segmented_text);
        let split = eng.toggle_boundary_at_reading_pos(5);
        println!("after split(5): display={:?} segs={:?}", split.display_text, split.segmented_text);
        assert_eq!(split.display_text, "区切り線操作の");
        assert!(
            split.segments.iter().any(|s| s.reading == "せん" && s.surface == "線"),
            "expected segment (せん, 線), got {:?}",
            split.segments
        );
        assert!(
            split.segments.iter().any(|s| s.reading == "そうさ" && s.surface == "操作"),
            "expected segment (そうさ, 操作), got {:?}",
            split.segments
        );
    }
}
