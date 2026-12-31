use serde::{Deserialize, Serialize};

use crate::schema::{KeyAction, KeyboardLayoutSpec};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TouchPoint {
    pub x: f32,
    pub y: f32,
    pub t_ms: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LanguageHint {
    JapaneseKana,
    English,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlideCandidate {
    /// Either a hiragana reading (for `JapaneseKana`) or an English word (for `English`).
    pub text: String,
    /// Raw romaji/letter sequence decoded from the trajectory.
    pub raw_keys: String,
    pub lang: LanguageHint,
    pub score: f32,
}

/// Seamless Japanese-Romaji + English QWERTY glide (swipe) decoder.
/// Ranks both English vocabulary words and Japanese romaji->hiragana words simultaneously
/// so users can glide in Japanese OR English without switching modes!
pub struct GlideDecoder {
    key_centers: Vec<(char, f32, f32)>,
    en_words: Vec<(String, f32)>,
    ja_words: Vec<(String, String, f32)>, // (romaji, hiragana, log_prior)
}

impl GlideDecoder {
    pub fn from_layout(layout: &KeyboardLayoutSpec) -> Self {
        let mut key_centers = Vec::new();
        for key in &layout.keys {
            if let KeyAction::Romaji(ref s) = key.tap {
                if let Some(ch) = s.chars().next() {
                    if ch.is_ascii_alphabetic() {
                        key_centers.push((ch.to_ascii_lowercase(), key.rect.cx(), key.rect.cy()));
                    }
                }
            }
        }
        let en_words = builtin_english_vocab();
        let ja_words = builtin_japanese_romaji_vocab();
        Self {
            key_centers,
            en_words,
            ja_words,
        }
    }

    pub fn update_layout(&mut self, layout: &KeyboardLayoutSpec) {
        self.key_centers.clear();
        for key in &layout.keys {
            if let KeyAction::Romaji(ref s) = key.tap {
                if let Some(ch) = s.chars().next() {
                    if ch.is_ascii_alphabetic() {
                        self.key_centers
                            .push((ch.to_ascii_lowercase(), key.rect.cx(), key.rect.cy()));
                    }
                }
            }
        }
    }

    pub fn add_english_word(&mut self, word: &str, prior: f32) {
        let low = word.to_ascii_lowercase();
        if !low.is_empty() && low.chars().all(|c| c.is_ascii_alphabetic()) {
            self.en_words.push((low, prior));
        }
    }

    pub fn add_japanese_reading(&mut self, romaji: &str, hiragana: &str, prior: f32) {
        self.ja_words
            .push((romaji.to_ascii_lowercase(), hiragana.to_string(), prior));
    }

    /// Decodes a normalized QWERTY swipe polyline into unified ranked JP/EN candidates.
    pub fn decode(&self, raw_points: &[TouchPoint], max_candidates: usize) -> Vec<GlideCandidate> {
        if raw_points.len() < 2 || self.key_centers.is_empty() {
            return Vec::new();
        }
        let pts = resample_points(raw_points, 28);
        let start = pts[0];
        let end = *pts.last().unwrap();

        let mut results: Vec<GlideCandidate> = Vec::new();
        let sigma2 = 0.085f32 * 0.085f32;
        let end_bonus_sigma2 = 0.075f32 * 0.075f32;

        // Helper scoring how well an alphabetic word aligns monotonically with `pts`.
        let score_word = |word: &str, prior: f32| -> Option<f32> {
            let bytes = word.as_bytes();
            if bytes.is_empty() {
                return None;
            }
            let first = self.key_pos(bytes[0] as char)?;
            let last = self.key_pos(bytes[bytes.len() - 1] as char)?;
            let d_start = sq_dist(start.x, start.y, first.0, first.1);
            let d_end = sq_dist(end.x, end.y, last.0, last.1);
            // Quick spatial reject for words starting/ending far from gesture endpoints.
            if d_start > 0.065 || d_end > 0.065 {
                return None;
            }

            // Greedy monotonic alignment (DTW-lite) across resampled trajectory points.
            let mut p_idx = 0usize;
            let mut cost = 0.0f32;
            let mut hit_count = 0usize;
            for (ci, &b) in bytes.iter().enumerate() {
                let Some((kx, ky)) = self.key_pos(b as char) else {
                    return None;
                };
                let max_look = pts.len();
                let target_pos = if bytes.len() > 1 {
                    (ci * (pts.len() - 1)) / (bytes.len() - 1)
                } else {
                    0
                };
                let search_hi = (target_pos + 7).min(max_look);
                let mut best_d = f32::INFINITY;
                let mut best_p = p_idx;
                let lo = p_idx.min(max_look - 1);
                for p in lo..search_hi.max(lo + 1) {
                    let dd = sq_dist(pts[p].x, pts[p].y, kx, ky);
                    if dd < best_d {
                        best_d = dd;
                        best_p = p;
                    }
                }
                cost += best_d / sigma2;
                p_idx = best_p;
                if best_d < 0.015 {
                    hit_count += 1;
                }
            }
            // Length / coverage regularization so short words don't hijack long swipes.
            let traj_len = path_length(&pts);
            let mut word_len = 0.0f32;
            for w in bytes.windows(2) {
                if let (Some(a), Some(b)) = (self.key_pos(w[0] as char), self.key_pos(w[1] as char)) {
                    word_len += sq_dist(a.0, a.1, b.0, b.1).sqrt();
                }
            }
            let len_penalty = (traj_len - word_len).abs() * 3.8;
            let endpoint_score = -(d_start + d_end) / end_bonus_sigma2;
            let avg_align = -cost / (bytes.len() as f32);
            let coverage_bonus = (hit_count as f32 / bytes.len() as f32) * 1.2;
            Some(avg_align + endpoint_score * 0.65 - len_penalty + coverage_bonus + prior)
        };

        for (word, prior) in &self.en_words {
            if let Some(score) = score_word(word, *prior) {
                results.push(GlideCandidate {
                    text: word.clone(),
                    raw_keys: word.clone(),
                    lang: LanguageHint::English,
                    score,
                });
            }
        }
        for (romaji, hira, prior) in &self.ja_words {
            if let Some(score) = score_word(romaji, *prior) {
                results.push(GlideCandidate {
                    text: hira.clone(),
                    raw_keys: romaji.clone(),
                    lang: LanguageHint::JapaneseKana,
                    score,
                });
            }
        }

        // Also include an open-vocabulary corner-extracted romaji->kana hypothesis!
        let anchor_keys = extract_anchor_keys(self, &pts);
        if anchor_keys.len() >= 2 {
            let hira = crate::romaji_to_hiragana(&anchor_keys);
            if hira.chars().any(|c| ('\u{3041}'..='\u{3096}').contains(&c))
                && !results.iter().any(|r| r.text == hira)
            {
                results.push(GlideCandidate {
                    text: hira,
                    raw_keys: anchor_keys,
                    lang: LanguageHint::JapaneseKana,
                    score: -2.2,
                });
            }
        }

        results.sort_by(|a, b| b.score.total_cmp(&a.score));
        results.truncate(max_candidates.max(1));
        results
    }

    #[inline]
    fn key_pos(&self, c: char) -> Option<(f32, f32)> {
        let low = c.to_ascii_lowercase();
        self.key_centers
            .iter()
            .find(|&&(k, _, _)| k == low)
            .map(|&(_, x, y)| (x, y))
    }

    fn nearest_key(&self, x: f32, y: f32) -> Option<char> {
        let mut best_c = None;
        let mut best_d = f32::INFINITY;
        for &(c, kx, ky) in &self.key_centers {
            let d = sq_dist(x, y, kx, ky);
            if d < best_d {
                best_d = d;
                best_c = Some(c);
            }
        }
        best_c
    }
}

fn sq_dist(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let dx = ax - bx;
    let dy = ay - by;
    dx * dx + dy * dy
}

fn path_length(pts: &[TouchPoint]) -> f32 {
    pts.windows(2)
        .map(|w| sq_dist(w[0].x, w[0].y, w[1].x, w[1].y).sqrt())
        .sum()
}

fn resample_points(pts: &[TouchPoint], target: usize) -> Vec<TouchPoint> {
    if pts.len() <= 1 || target <= 1 {
        return pts.to_vec();
    }
    let total_len = path_length(pts);
    if total_len < 1e-4 {
        return vec![pts[0]; 2];
    }
    let step = total_len / (target - 1) as f32;
    let mut out = Vec::with_capacity(target);
    out.push(pts[0]);
    let mut acc = 0.0f32;
    for i in 1..pts.len() {
        let mut prev = pts[i - 1];
        let curr = pts[i];
        let mut seg = sq_dist(prev.x, prev.y, curr.x, curr.y).sqrt();
        while acc + seg >= step && out.len() < target - 1 {
            let t = (step - acc) / seg.max(1e-6);
            let nx = prev.x + t * (curr.x - prev.x);
            let ny = prev.y + t * (curr.y - prev.y);
            let nt = prev.t_ms + t * (curr.t_ms - prev.t_ms);
            let np = TouchPoint { x: nx, y: ny, t_ms: nt };
            out.push(np);
            prev = np;
            seg = sq_dist(prev.x, prev.y, curr.x, curr.y).sqrt();
            acc = 0.0;
        }
        acc += seg;
    }
    out.push(*pts.last().unwrap());
    out
}

fn extract_anchor_keys(decoder: &GlideDecoder, pts: &[TouchPoint]) -> String {
    let mut keys = Vec::new();
    for (i, p) in pts.iter().enumerate() {
        let is_endpoint = i == 0 || i + 1 == pts.len();
        let is_turn = if i > 0 && i + 1 < pts.len() {
            let v1x = p.x - pts[i - 1].x;
            let v1y = p.y - pts[i - 1].y;
            let v2x = pts[i + 1].x - p.x;
            let v2y = pts[i + 1].y - p.y;
            let n1 = (v1x * v1x + v1y * v1y).sqrt();
            let n2 = (v2x * v2x + v2y * v2y).sqrt();
            if n1 > 1e-4 && n2 > 1e-4 {
                let cos = (v1x * v2x + v1y * v2y) / (n1 * n2);
                cos < 0.80
            } else {
                false
            }
        } else {
            false
        };
        if is_endpoint || is_turn {
            if let Some(ch) = decoder.nearest_key(p.x, p.y) {
                if keys.last() != Some(&ch) {
                    keys.push(ch);
                }
            }
        }
    }
    keys.into_iter().collect()
}

fn builtin_english_vocab() -> Vec<(String, f32)> {
    let words = [
        ("hello", 0.5), ("world", 0.4), ("the", 0.6), ("this", 0.4), ("that", 0.4),
        ("with", 0.4), ("from", 0.4), ("have", 0.4), ("good", 0.45), ("time", 0.4),
        ("today", 0.45), ("tomorrow", 0.4), ("thanks", 0.45), ("thank", 0.4), ("please", 0.45),
        ("sorry", 0.4), ("android", 0.45), ("windows", 0.45), ("rust", 0.4), ("github", 0.45),
        ("google", 0.45), ("test", 0.4), ("code", 0.4), ("build", 0.4), ("app", 0.4),
        ("keyboard", 0.45), ("glide", 0.4), ("input", 0.4), ("email", 0.4), ("meeting", 0.4),
        ("tokyo", 0.4), ("japan", 0.4), ("open", 0.35), ("file", 0.35), ("work", 0.35),
        ("home", 0.35), ("love", 0.35), ("music", 0.35), ("video", 0.35), ("photo", 0.35),
        ("quick", 0.35), ("fast", 0.4), ("smart", 0.35), ("update", 0.35), ("settings", 0.35),
    ];
    words.iter().map(|&(w, p)| (w.to_string(), p)).collect()
}

fn builtin_japanese_romaji_vocab() -> Vec<(String, String, f32)> {
    let entries = [
        ("konnitiha", "こんにちは", 0.55),
        ("konnichiwa", "こんにちは", 0.55),
        ("konbanha", "こんばんは", 0.5),
        ("ohayou", "おはよう", 0.5),
        ("arigatou", "ありがとう", 0.55),
        ("gozaimasu", "ございます", 0.45),
        ("kyou", "きょう", 0.5),
        ("kyouha", "きょうは", 0.45),
        ("ashita", "あした", 0.45),
        ("asita", "あした", 0.45),
        ("kinou", "きのう", 0.45),
        ("nihongo", "にほんご", 0.55),
        ("nihon", "にほん", 0.45),
        ("tokyo", "とうきょう", 0.4),
        ("toukyou", "とうきょう", 0.5),
        ("kyouto", "きょうと", 0.5),
        ("oosaka", "おおさか", 0.45),
        ("tenki", "てんき", 0.5),
        ("watasi", "わたし", 0.5),
        ("watashi", "わたし", 0.5),
        ("boku", "ぼく", 0.45),
        ("desu", "です", 0.45),
        ("masu", "ます", 0.45),
        ("torahime", "とらひめ", 0.55),
        ("henkan", "へんかん", 0.5),
        ("nyuuryoku", "にゅうりょく", 0.5),
        ("kaisyha", "かいしゃ", 0.3),
        ("kaisya", "かいしゃ", 0.45),
        ("kaisha", "かいしゃ", 0.45),
        ("kaigi", "かいぎ", 0.45),
        ("jikan", "じかん", 0.45),
        ("zikan", "じかん", 0.45),
        ("densya", "でんしゃ", 0.45),
        ("densha", "でんしゃ", 0.45),
        ("kuruma", "くるま", 0.45),
        ("taberu", "たべる", 0.45),
        ("miru", "みる", 0.45),
        ("ringo", "りんご", 0.45),
        ("mizu", "みず", 0.45),
        ("sumaho", "すまほ", 0.45),
        ("apuri", "あぷり", 0.45),
        ("tesuto", "てすと", 0.45),
        ("kanae", "かなえ", 0.45),
        ("yume", "ゆめ", 0.45),
        ("settei", "せってい", 0.45),
        ("jisho", "じしょ", 0.45),
        ("kanji", "かんじ", 0.45),
    ];
    entries
        .iter()
        .map(|&(r, h, p)| (r.to_string(), h.to_string(), p))
        .collect()
}
