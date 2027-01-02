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
            let m = bytes.len();
            let n = pts.len();
            if m == 0 || n == 0 {
                return None;
            }
            let first = self.key_pos(bytes[0] as char)?;
            let last = self.key_pos(bytes[m - 1] as char)?;
            let d_start = sq_dist(start.x, start.y, first.0, first.1);
            let d_end = sq_dist(end.x, end.y, last.0, last.1);
            // Quick spatial reject for words starting/ending far from gesture endpoints.
            if d_start > 0.065 || d_end > 0.065 {
                return None;
            }
            let mut coords = Vec::with_capacity(m);
            for &b in bytes {
                coords.push(self.key_pos(b as char)?);
            }

            // Exact O(M * N) monotonic prefix-min DP aligning letter 0 -> pts[0] and letter M-1 -> pts[N-1].
            const MAX_PTS: usize = 32;
            debug_assert!(n <= MAX_PTS);
            let mut dp_prev = [f32::INFINITY; MAX_PTS];
            dp_prev[0] = d_start / sigma2;
            let mut parent: Vec<[u8; MAX_PTS]> = vec![[0u8; MAX_PTS]; m];

            for ci in 1..m {
                let (kx, ky) = coords[ci];
                let mut dp_curr = [f32::INFINITY; MAX_PTS];
                let mut best_val = f32::INFINITY;
                let mut best_prev_p = 0usize;
                for p in 0..n {
                    if dp_prev[p] < best_val {
                        best_val = dp_prev[p];
                        best_prev_p = p;
                    }
                    if best_val.is_finite() {
                        dp_curr[p] = best_val + sq_dist(pts[p].x, pts[p].y, kx, ky) / sigma2;
                        parent[ci][p] = best_prev_p as u8;
                    }
                }
                dp_prev = dp_curr;
            }

            let cost = dp_prev[n - 1];
            if !cost.is_finite() {
                return None;
            }
            let mut hit_count = 0usize;
            let mut cur = n - 1;
            for ci in (0..m).rev() {
                let (kx, ky) = coords[ci];
                if sq_dist(pts[cur].x, pts[cur].y, kx, ky) < 0.015 {
                    hit_count += 1;
                }
                if ci > 0 {
                    cur = parent[ci][cur] as usize;
                }
            }

            // Length / coverage regularization so short words don't hijack long swipes.
            let traj_len = path_length(&pts);
            let mut word_len = 0.0f32;
            for w in coords.windows(2) {
                word_len += sq_dist(w[0].0, w[0].1, w[1].0, w[1].1).sqrt();
            }
            let len_penalty = (traj_len - word_len).abs() * 3.8;
            let endpoint_score = -(d_start + d_end) / end_bonus_sigma2;
            let avg_align = -cost / (m as f32);
            let coverage_bonus = (hit_count as f32 / m as f32) * 1.2;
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

        // Also include open-vocabulary corner-extracted romaji->kana and English hypotheses.
        let anchor_keys = extract_anchor_keys(self, &pts);
        if anchor_keys.len() >= 2 {
            let hira = crate::romaji_to_hiragana(&anchor_keys);
            if hira.chars().any(|c| ('\u{3041}'..='\u{3096}').contains(&c))
                && !results.iter().any(|r| r.text == hira)
            {
                results.push(GlideCandidate {
                    text: hira,
                    raw_keys: anchor_keys.clone(),
                    lang: LanguageHint::JapaneseKana,
                    score: -2.2,
                });
            }
            if anchor_keys.len() >= 3
                && !results
                    .iter()
                    .any(|r| r.lang == LanguageHint::English && r.text == anchor_keys)
            {
                results.push(GlideCandidate {
                    text: anchor_keys.clone(),
                    raw_keys: anchor_keys,
                    lang: LanguageHint::English,
                    score: -2.5,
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
    crate::en_vocab::english_vocab()
}

fn builtin_japanese_romaji_vocab() -> Vec<(String, String, f32)> {
    let entries = [
        ("konnitiha", "こんにちは", 0.55), ("konnichiwa", "こんにちは", 0.55),
        ("konbanha", "こんばんは", 0.5), ("konbanwa", "こんばんは", 0.5),
        ("ohayou", "おはよう", 0.5), ("arigatou", "ありがとう", 0.55),
        ("gozaimasu", "ございます", 0.45), ("sumimasen", "すみません", 0.5),
        ("gomennasai", "ごめんなさい", 0.45), ("onegaisimasu", "おねがいします", 0.45),
        ("onegaishimasu", "おねがいします", 0.45), ("yoroshiku", "よろしく", 0.45),
        ("yorosiku", "よろしく", 0.45), ("otukaresama", "おつかれさま", 0.45),
        ("otsukaresama", "おつかれさま", 0.45), ("ryoukai", "りょうかい", 0.45),
        ("syouti", "しょうち", 0.4), ("shouchi", "しょうち", 0.4),
        ("kyou", "きょう", 0.5), ("kyouha", "きょうは", 0.45),
        ("ashita", "あした", 0.45), ("asita", "あした", 0.45),
        ("kinou", "きのう", 0.45), ("ima", "いま", 0.45),
        ("mainiti", "まいにち", 0.45), ("mainichi", "まいにち", 0.45),
        ("nihongo", "にほんご", 0.55), ("nihon", "にほん", 0.45),
        ("eigo", "えいご", 0.45), ("tokyo", "とうきょう", 0.4),
        ("toukyou", "とうきょう", 0.5), ("kyouto", "きょうと", 0.5),
        ("oosaka", "おおさか", 0.45), ("tenki", "てんき", 0.5),
        ("watasi", "わたし", 0.5), ("watashi", "わたし", 0.5),
        ("boku", "ぼく", 0.45), ("anata", "あなた", 0.45),
        ("desu", "です", 0.45), ("masu", "ます", 0.45),
        ("desita", "でした", 0.45), ("deshita", "でした", 0.45),
        ("masita", "ました", 0.45), ("mashita", "ました", 0.45),
        ("dakedo", "だけど", 0.4), ("dakara", "だから", 0.4),
        ("torahime", "とらひめ", 0.55), ("henkan", "へんかん", 0.5),
        ("nyuuryoku", "にゅうりょく", 0.5), ("kaisyha", "かいしゃ", 0.3),
        ("kaisya", "かいしゃ", 0.45), ("kaisha", "かいしゃ", 0.45),
        ("kaigi", "かいぎ", 0.45), ("shigoto", "しごと", 0.45),
        ("sigoto", "しごと", 0.45), ("jikan", "じかん", 0.45),
        ("zikan", "じかん", 0.45), ("yotei", "よてい", 0.45),
        ("denwa", "でんわ", 0.45), ("meeru", "めーる", 0.45),
        ("renraku", "れんらく", 0.45), ("kakunin", "かくにん", 0.45),
        ("henji", "へんじ", 0.45), ("henzi", "へんじ", 0.45),
        ("kotae", "こたえ", 0.45), ("situmon", "しつもん", 0.45),
        ("shitsumon", "しつもん", 0.45), ("mondai", "もんだい", 0.45),
        ("daijoubu", "だいじょうぶ", 0.5), ("daizyoubu", "だいじょうぶ", 0.5),
        ("wakatta", "わかった", 0.45), ("wakarimasita", "わかりました", 0.45),
        ("wakarimashita", "わかりました", 0.45), ("arimasu", "あります", 0.45),
        ("arimasen", "ありません", 0.45), ("hontou", "ほんとう", 0.45),
        ("tabun", "たぶん", 0.45), ("yappari", "やっぱり", 0.45),
        ("chotto", "ちょっと", 0.45), ("tyotto", "ちょっと", 0.45),
        ("densya", "でんしゃ", 0.45), ("densha", "でんしゃ", 0.45),
        ("kuruma", "くるま", 0.45), ("eki", "えき", 0.4),
        ("taberu", "たべる", 0.45), ("nomu", "のむ", 0.4),
        ("miru", "みる", 0.45), ("kiku", "きく", 0.4),
        ("kaku", "かく", 0.4), ("yomu", "よむ", 0.4),
        ("iku", "いく", 0.4), ("kuru", "くる", 0.4),
        ("kaeru", "かえる", 0.45), ("neru", "ねる", 0.4),
        ("okiru", "おきる", 0.4), ("ringo", "りんご", 0.45),
        ("mizu", "みず", 0.45), ("gohan", "ごはん", 0.45),
        ("koohii", "こーひー", 0.4), ("sumaho", "すまほ", 0.45),
        ("pasokon", "ぱそこん", 0.45), ("apuri", "あぷり", 0.45),
        ("tesuto", "てすと", 0.45), ("kanae", "かなえ", 0.45),
        ("yume", "ゆめ", 0.45), ("settei", "せってい", 0.45),
        ("jisho", "じしょ", 0.45), ("zisyo", "じしょ", 0.45),
        ("kanji", "かんじ", 0.45), ("kanzi", "かんじ", 0.45),
        ("kakko", "かっこ", 0.45), ("kigou", "きごう", 0.45),
        ("emoji", "えもじ", 0.45), ("tango", "たんご", 0.45),
        ("bunpou", "ぶんぽう", 0.4), ("gakusei", "がくせい", 0.4),
        ("sensei", "せんせい", 0.45), ("tomodati", "ともだち", 0.45),
        ("tomodachi", "ともだち", 0.45), ("kazoku", "かぞく", 0.45),
        ("namae", "なまえ", 0.45), ("basho", "ばしょ", 0.45),
        ("basyo", "ばしょ", 0.45), ("okane", "おかね", 0.45),
        ("kaimono", "かいもの", 0.45), ("ryokou", "りょこう", 0.45),
        ("kirei", "きれい", 0.45), ("kawaii", "かわいい", 0.45),
        ("oishii", "おいしい", 0.45), ("oisii", "おいしい", 0.45),
        ("tanosii", "たのしい", 0.45), ("tanoshii", "たのしい", 0.45),
        ("uresii", "うれしい", 0.45), ("ureshii", "うれしい", 0.45),
        ("ittayo", "いったよ", 0.4), ("itta", "いった", 0.45),
        ("denai", "でない", 0.45), ("kaketeru", "かけてる", 0.45),
        ("mikokoro", "みこころ", 0.45),
    ];
    entries
        .iter()
        .map(|&(r, h, p)| (r.to_string(), h.to_string(), p))
        .collect()
}
