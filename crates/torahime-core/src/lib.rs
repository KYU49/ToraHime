use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use torahime_layout::{
    cycle_kana_modifier, romaji_to_hiragana, FlickDirection, GlideCandidate, KeyAction,
    LanguageHint, LayoutManager, TouchPoint,
};
use torahime_mitsume::{
    ensure_merged_span_edges, hira_to_kata, BoundaryConstraints, MitsumeEngine, MitsumeError,
};
use torahime_nagamochi::{NagamochiEngine, NagamochiError};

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
    Hybrid,
    MitsumeOnly,
    NagamochiOnly,
    LexiconOnly,
}

impl EngineMode {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "hybrid" => Some(Self::Hybrid),
            "mitsume" | "mitsume_only" | "mitsumeonly" => Some(Self::MitsumeOnly),
            "nagamochi" | "nagamochi_only" | "nagamochionly" => Some(Self::NagamochiOnly),
            "lexicon" | "lexicon_only" | "lexicononly" | "fallback" => Some(Self::LexiconOnly),
            _ => None,
        }
    }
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
            min_reading_chars_for_rescore: 3,
            max_rescore_candidates: 4,
            nagamochi_budget_ms: 250,
            confidence_skip_margin: 2.5,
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
}

/// Unified ToraHime IME Engine orchestrating Mitsume, Nagamochi (RWKV-7),
/// bidirectional context, `|` boundary editing, and adaptive layouts/glide.
pub struct ToraHimeEngine {
    pub mode: EngineMode,
    pub hybrid_cfg: HybridConfig,
    pub mitsume: MitsumeEngine,
    pub nagamochi: Option<NagamochiEngine>,
    pub layouts: LayoutManager,
    pub raw_romaji: String,
    pub reading: String,
    pub left_context: String,
    pub right_context: String,
    pub constraints: BoundaryConstraints,
    pub display_pinned: BTreeSet<usize>,
    pub display_forbidden: BTreeSet<usize>,
    pub overrides: FxHashMap<(usize, usize), String>,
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
            mode: EngineMode::Hybrid,
            hybrid_cfg: HybridConfig::default(),
            mitsume: MitsumeEngine::fallback_only(),
            nagamochi: None,
            layouts: LayoutManager::default(),
            raw_romaji: String::new(),
            reading: String::new(),
            left_context: String::new(),
            right_context: String::new(),
            constraints: BoundaryConstraints::default(),
            display_pinned: BTreeSet::new(),
            display_forbidden: BTreeSet::new(),
            overrides: FxHashMap::default(),
            has_explicit_correction: false,
            english_suggestion: None,
            last_state: LiveConversionState {
                mode: EngineMode::Hybrid,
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
            },
        }
    }

    pub fn load_mitsume_bundle(&mut self, dir: &Path, n_threads: Option<usize>) -> Result<(), CoreError> {
        self.mitsume = MitsumeEngine::load_bundle(dir, n_threads)?;
        Ok(())
    }

    pub fn load_lexicon_file(&mut self, path: &Path) -> Result<(), CoreError> {
        self.mitsume.load_lexicon_file(path)?;
        Ok(())
    }

    pub fn load_nagamochi_gguf(
        &mut self,
        path: &Path,
        repack_q8: bool,
        max_snapshots: usize,
        n_threads: Option<usize>,
    ) -> Result<(), CoreError> {
        self.nagamochi = Some(NagamochiEngine::load_gguf(path, repack_q8, max_snapshots, n_threads)?);
        Ok(())
    }

    pub fn load_nagamochi_safetensors_dir(
        &mut self,
        dir: &Path,
        max_snapshots: usize,
        n_threads: Option<usize>,
    ) -> Result<(), CoreError> {
        self.nagamochi = Some(NagamochiEngine::load_safetensors_dir(dir, max_snapshots, n_threads)?);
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

    pub fn update_surrounding_text(&mut self, left: &str, right: &str) {
        self.left_context = left.to_string();
        self.right_context = right.to_string();
    }

    pub fn set_reading(&mut self, reading: &str) {
        self.reading = reading.to_string();
        self.raw_romaji.clear();
        self.constraints.clear();
        self.display_pinned.clear();
        self.display_forbidden.clear();
        self.overrides.clear();
        self.has_explicit_correction = false;
        self.english_suggestion = None;
    }

    pub fn append_kana(&mut self, text: &str) {
        self.reading.push_str(text);
        self.english_suggestion = None;
    }

    pub fn append_romaji(&mut self, ch: &str) {
        self.raw_romaji.push_str(ch);
        self.reading = romaji_to_hiragana(&self.raw_romaji);
        // Surface English hypothesis seamlessly when typing ASCII letters!
        if self.raw_romaji.chars().all(|c| c.is_ascii_alphabetic()) && self.raw_romaji.len() >= 2 {
            self.english_suggestion = Some(self.raw_romaji.clone());
        } else {
            self.english_suggestion = None;
        }
    }

    pub fn apply_modifier_cycle(&mut self) -> bool {
        if let Some(last) = self.reading.pop() {
            if let Some(next) = cycle_kana_modifier(last) {
                self.reading.push(next);
                return true;
            }
            self.reading.push(last);
        }
        false
    }

    pub fn backspace(&mut self) -> bool {
        if !self.raw_romaji.is_empty() {
            self.raw_romaji.pop();
            self.reading = romaji_to_hiragana(&self.raw_romaji);
            if self.raw_romaji.len() < 2 {
                self.english_suggestion = None;
            }
            self.display_pinned.clear();
            self.display_forbidden.clear();
            true
        } else if !self.reading.is_empty() {
            self.reading.pop();
            let n = self.reading.chars().count();
            self.constraints.pinned.retain(|&p| p < n);
            self.constraints.forbidden.retain(|&p| p < n);
            self.display_pinned.clear();
            self.display_forbidden.clear();
            self.overrides.retain(|&(_, e), _| e <= n);
            true
        } else {
            false
        }
    }

    pub fn handle_glide(&mut self, points: &[TouchPoint]) -> Vec<GlideCandidate> {
        let cands = self.layouts.glide.decode(points, 6);
        self.apply_glide_candidates(&cands);
        cands
    }

    pub fn apply_glide_candidates(&mut self, cands: &[GlideCandidate]) {
        if let Some(top) = cands.first() {
            match top.lang {
                LanguageHint::JapaneseKana => {
                    self.append_kana(&top.text);
                    if let Some(en) = cands.iter().find(|c| c.lang == LanguageHint::English) {
                        self.english_suggestion = Some(en.text.clone());
                    }
                }
                LanguageHint::English => {
                    self.english_suggestion = Some(top.text.clone());
                    if let Some(ja) = cands.iter().find(|c| c.lang == LanguageHint::JapaneseKana) {
                        self.append_kana(&ja.text);
                    } else {
                        self.append_kana(&top.text);
                    }
                }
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

    /// Fast keystroke conversion skipping Nagamochi neural inference for instant typing feedback.
    pub fn convert_live_fast(&mut self) -> LiveConversionState {
        self.convert_live_with_mode(false)
    }

    /// Second-stage refinement using Nagamochi (Hybrid rescoring or NagamochiOnly generation).
    pub fn refine_live_nagamochi(&mut self) -> LiveConversionState {
        if self.reading.is_empty() {
            return self.convert_live_with_mode(false);
        }
        if self.nagamochi.is_none() || matches!(self.mode, EngineMode::LexiconOnly | EngineMode::MitsumeOnly) {
            if self.last_state.reading != self.reading {
                return self.convert_live_with_mode(false);
            }
            return self.last_state.clone();
        }
        self.convert_live_with_mode(true)
    }

    /// Executes real-time conversion according to active `EngineMode`.
    pub fn convert_live(&mut self) -> LiveConversionState {
        self.convert_live_with_mode(true)
    }

    fn convert_live_with_mode(&mut self, allow_nagamochi: bool) -> LiveConversionState {
        let start = Instant::now();
        if self.reading.is_empty() {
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
            };
            self.last_state = st.clone();
            return st;
        }

        let mut used_mitsume_neural = false;
        let mut used_nagamochi = false;
        let mut used_rag = false;
        let r_len = self.reading.chars().count();

        let raw_segments: Vec<(usize, usize, String, String)> = match self.mode {
            EngineMode::LexiconOnly => {
                let (mut edges, n) = torahime_mitsume::build_lattice(
                    &self.reading,
                    &self.mitsume.dict,
                    &self.mitsume.user_lexicon,
                );
                ensure_merged_span_edges(&self.reading, &mut edges, &self.constraints);
                let paths = torahime_mitsume::lexicon_kbest(&edges, n, 1, &self.constraints);
                let rchars: Vec<char> = self.reading.chars().collect();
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
                let conv = self.mitsume.convert(
                    &self.reading,
                    &self.left_context,
                    &self.right_context,
                    &self.constraints,
                    4,
                );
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
            EngineMode::NagamochiOnly => {
                if allow_nagamochi {
                    if let Some(ref mut ng) = self.nagamochi {
                        let kata = hira_to_kata(&self.reading);
                        let gen = ng.generate(
                            &kata,
                            &self.left_context,
                            &self.right_context,
                            r_len * 3 + 8,
                            self.hybrid_cfg.nagamochi_budget_ms,
                        );
                        used_nagamochi = true;
                        used_rag = gen.used_correction_rag;
                        segment_surface_with_reading(
                            &self.reading,
                            &gen.text,
                            &self.display_pinned,
                            &self.display_forbidden,
                        )
                    } else {
                        let conv = self.mitsume.convert(
                            &self.reading,
                            &self.left_context,
                            &self.right_context,
                            &self.constraints,
                            1,
                        );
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
                } else {
                    let conv = self.mitsume.convert(
                        &self.reading,
                        &self.left_context,
                        &self.right_context,
                        &self.constraints,
                        1,
                    );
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
                if !self.mitsume.has_full_dict() && allow_nagamochi {
                    if let Some(ref mut ng) = self.nagamochi {
                        let kata = hira_to_kata(&self.reading);
                        let gen = ng.generate(
                            &kata,
                            &self.left_context,
                            &self.right_context,
                            r_len * 3 + 8,
                            self.hybrid_cfg.nagamochi_budget_ms,
                        );
                        used_nagamochi = true;
                        used_rag = gen.used_correction_rag;
                        let segs = segment_surface_with_reading(
                            &self.reading,
                            &gen.text,
                            &self.display_pinned,
                            &self.display_forbidden,
                        );
                        return self.finalize_live_state(
                            segs,
                            false,
                            used_nagamochi,
                            used_rag,
                            start.elapsed().as_micros() as u64,
                        );
                    }
                }
                let conv = self.mitsume.convert(
                    &self.reading,
                    &self.left_context,
                    &self.right_context,
                    &self.constraints,
                    self.hybrid_cfg.max_rescore_candidates,
                );
                used_mitsume_neural = conv.used_neural;
                let mut best_idx = 0usize;

                if allow_nagamochi && conv.candidates.len() > 1 {
                    if let Some(ref mut ng) = self.nagamochi {
                        let margin = conv.candidates[0].score - conv.candidates[1].score;
                        let confident_skip = conv.used_neural
                            && !ng.history.has_history()
                            && self.right_context.is_empty()
                            && margin >= self.hybrid_cfg.confidence_skip_margin;
                        let should_rescore = !confident_skip
                            && (ng.history.has_history()
                                || !self.right_context.is_empty()
                                || r_len >= self.hybrid_cfg.min_reading_chars_for_rescore);
                        if should_rescore {
                            let kata = hira_to_kata(&self.reading);
                            let texts: Vec<&str> = conv.candidates.iter().map(|c| c.text.as_str()).collect();
                            let (ng_scores, rag) = ng.rescore_candidates(
                                &kata,
                                &self.left_context,
                                &self.right_context,
                                &texts,
                            );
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

        self.finalize_live_state(
            raw_segments,
            used_mitsume_neural,
            used_nagamochi,
            used_rag,
            start.elapsed().as_micros() as u64,
        )
    }

    fn finalize_live_state(
        &mut self,
        raw_segments: Vec<(usize, usize, String, String)>,
        used_mitsume_neural: bool,
        used_nagamochi: bool,
        used_rag: bool,
        latency_us: u64,
    ) -> LiveConversionState {
        // Apply any user-selected candidate overrides for matching reading spans.
        let mut display_text = String::new();
        let mut segmented_text = String::new();
        let mut segments = Vec::with_capacity(raw_segments.len());
        let mut d_cursor = 0usize;
        for (idx, (rs, re, r, s)) in raw_segments.into_iter().enumerate() {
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
            });
            d_cursor += slen;
        }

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
        };
        self.last_state = st.clone();
        st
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
        let mut changed = false;

        // Check existing segment dividers first.
        for seg in &self.last_state.segments {
            if seg.display_end == display_idx && display_idx > 0 && display_idx < d_len {
                let r_pos = seg.reading_end;
                if r_pos > 0 && r_pos < r_len {
                    self.constraints.pinned.remove(&r_pos);
                    self.constraints.forbidden.insert(r_pos);
                }
                self.display_pinned.remove(&display_idx);
                self.display_forbidden.insert(display_idx);
                self.overrides.clear();
                changed = true;
                break;
            }
        }
        if !changed {
            // Otherwise locate the enclosing segment and insert a pinned boundary.
            for seg in &self.last_state.segments {
                if display_idx > seg.display_start && display_idx < seg.display_end {
                    let d_span = (seg.display_end - seg.display_start).max(1);
                    let r_span = seg.reading_end.saturating_sub(seg.reading_start);
                    if r_span > 1 {
                        let frac = (display_idx - seg.display_start) as f32 / d_span as f32;
                        let off = ((frac * r_span as f32).round() as usize).clamp(1, r_span - 1);
                        let r_pos = seg.reading_start + off;
                        self.constraints.forbidden.remove(&r_pos);
                        self.constraints.pinned.insert(r_pos);
                    }
                    self.display_forbidden.remove(&display_idx);
                    self.display_pinned.insert(display_idx);
                    self.overrides.clear();
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            return self.last_state.clone();
        }
        // In NagamochiOnly mode, re-segment the already generated surface instantaneously with exact display indices.
        if self.mode == EngineMode::NagamochiOnly
            && self.last_state.mode == EngineMode::NagamochiOnly
            && self.last_state.reading == self.reading
            && !self.last_state.display_text.is_empty()
        {
            let start = Instant::now();
            let surface = self.last_state.display_text.clone();
            let used_mitsume = self.last_state.used_mitsume_neural;
            let used_ng = self.last_state.used_nagamochi;
            let used_rag = self.last_state.used_correction_rag;
            let segs = segment_surface_with_reading(
                &self.reading,
                &surface,
                &self.display_pinned,
                &self.display_forbidden,
            );
            return self.finalize_live_state(
                segs,
                used_mitsume,
                used_ng,
                used_rag,
                start.elapsed().as_micros() as u64,
            );
        }
        // Re-solve lattice immediately without blocking on Nagamochi neural generation.
        self.convert_live_with_mode(false)
    }

    /// Toggles a `|` divider directly at a reading character boundary index.
    pub fn toggle_boundary_at_reading_pos(&mut self, r_pos: usize) -> LiveConversionState {
        let n = self.reading.chars().count();
        if r_pos == 0 || r_pos >= n {
            return self.convert_live_fast();
        }
        let existing_seg = self
            .last_state
            .segments
            .iter()
            .find(|s| s.reading_end == r_pos)
            .map(|s| s.display_end);
        if let Some(d_pos) = existing_seg {
            self.constraints.pinned.remove(&r_pos);
            self.constraints.forbidden.insert(r_pos);
            self.display_pinned.remove(&d_pos);
            self.display_forbidden.insert(d_pos);
        } else {
            self.constraints.forbidden.remove(&r_pos);
            self.constraints.pinned.insert(r_pos);
        }
        self.overrides.clear();
        self.convert_live_fast()
    }

    /// Returns ranked alternative candidates for segment `seg_idx` (re-ranked by Nagamochi in Hybrid mode).
    pub fn segment_candidates(&mut self, seg_idx: usize) -> Vec<CandidateItem> {
        let Some(seg) = self.last_state.segments.get(seg_idx).cloned() else {
            return Vec::new();
        };
        let raw = self.mitsume.candidates_for_span(&self.reading, seg.reading_start, seg.reading_end);
        let mut items: Vec<CandidateItem> = raw
            .into_iter()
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
        if matches!(self.mode, EngineMode::Hybrid) && items.len() > 1 {
            if let Some(ref mut ng) = self.nagamochi {
                let left_seg: String = self.last_state.segments[..seg_idx]
                    .iter()
                    .map(|s| s.surface.as_str())
                    .collect();
                let right_seg: String = self.last_state.segments[seg_idx + 1..]
                    .iter()
                    .map(|s| s.surface.as_str())
                    .collect();
                let full_left = format!("{}{}", self.left_context, left_seg);
                let full_right = format!("{}{}", right_seg, self.right_context);
                let kata = hira_to_kata(&seg.reading);
                let top_n = items.len().min(6);
                let refs: Vec<&str> = items[..top_n].iter().map(|i| i.text.as_str()).collect();
                let (ns, _) = ng.rescore_candidates(&kata, &full_left, &full_right, &refs);
                for (it, &score) in items[..top_n].iter_mut().zip(ns.iter()) {
                    it.score = self.hybrid_cfg.mitsume_weight * it.score
                        + self.hybrid_cfg.nagamochi_weight * score;
                    it.source = "hybrid".to_string();
                }
                items[..top_n].sort_by(|a, b| b.score.total_cmp(&a.score));
            }
        }
        items
    }

    pub fn select_segment_candidate(&mut self, seg_idx: usize, surface: &str) -> LiveConversionState {
        if let Some(seg) = self.last_state.segments.get(seg_idx).cloned() {
            if seg.surface != surface {
                self.has_explicit_correction = true;
            }
            self.overrides.insert((seg.reading_start, seg.reading_end), surface.to_string());
        }
        self.convert_live()
    }

    /// Commits current conversion, advances Nagamochi's persistent RWKV-7 history state
    /// (saving an LRU correction snapshot if the user corrected a segment!), and resets composing buffer.
    pub fn commit(&mut self) -> String {
        if self.last_state.display_text.is_empty() && !self.reading.is_empty() {
            self.convert_live();
        }
        let committed = self.last_state.display_text.clone();
        let reading_snapshot = self.reading.clone();
        let is_corr = self.has_explicit_correction;
        if !committed.is_empty() {
            if let Some(ref mut ng) = self.nagamochi {
                let rk = if is_corr {
                    Some(hira_to_kata(&reading_snapshot))
                } else {
                    None
                };
                ng.record_commit(rk.as_deref(), &committed, is_corr);
            }
            self.left_context.push_str(&committed);
            let lc: Vec<char> = self.left_context.chars().collect();
            if lc.len() > 160 {
                self.left_context = lc[lc.len() - 160..].iter().collect();
            }
        }
        self.raw_romaji.clear();
        self.reading.clear();
        self.constraints.clear();
        self.display_pinned.clear();
        self.display_forbidden.clear();
        self.overrides.clear();
        self.has_explicit_correction = false;
        self.english_suggestion = None;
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
        };
        committed
    }

    /// Commits arbitrary text directly (e.g., tapping the seamless English suggestion chip on QWERTY),
    /// advances `left_context` and Nagamochi persistent history, and clears composing state.
    pub fn commit_direct(&mut self, text: &str) -> String {
        if !text.is_empty() {
            if let Some(ref mut ng) = self.nagamochi {
                ng.record_commit(None, text, false);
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
        };
        text.to_string()
    }

    pub fn clear_composing(&mut self) {
        self.raw_romaji.clear();
        self.reading.clear();
        self.constraints.clear();
        self.display_pinned.clear();
        self.display_forbidden.clear();
        self.overrides.clear();
        self.has_explicit_correction = false;
        self.english_suggestion = None;
    }

    pub fn undo_last_commit(&mut self) -> bool {
        self.nagamochi.as_mut().map_or(false, |ng| ng.undo_last_commit())
    }

    pub fn clear_history(&mut self) {
        if let Some(ref mut ng) = self.nagamochi {
            ng.clear_history();
        }
        self.mitsume.clear_cache();
    }

    pub fn set_incognito(&mut self, incognito: bool) {
        if let Some(ref mut ng) = self.nagamochi {
            ng.set_incognito(incognito);
        }
    }
}

/// Heuristic script-transition segmenter for pure `NagamochiOnly` output, respecting exact display `|` indices.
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
        if ('\u{4E00}'..='\u{9FFF}').contains(&c) || ('\u{3400}'..='\u{4DBF}').contains(&c) {
            1 // Kanji
        } else if ('\u{30A1}'..='\u{30FA}').contains(&c) || c == 'ー' {
            2 // Katakana
        } else if c.is_ascii_alphanumeric() {
            3 // Latin/Digit
        } else {
            0 // Hiragana / punct
        }
    };
    let mut cuts = vec![0usize];
    for i in 1..s_chars.len() {
        let prev_c = char_class(s_chars[i - 1]);
        let curr_c = char_class(s_chars[i]);
        if display_pinned.contains(&i)
            || (prev_c != curr_c && !display_forbidden.contains(&i))
        {
            cuts.push(i);
        }
    }
    cuts.push(s_chars.len());
    let mut out = Vec::new();
    for w in cuts.windows(2) {
        let (sa, sb) = (w[0], w[1]);
        let ra = (sa * r_chars.len()) / s_chars.len().max(1);
        let rb = (sb * r_chars.len()) / s_chars.len().max(1);
        out.push((
            ra,
            rb.max(ra),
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
}
