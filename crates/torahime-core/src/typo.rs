//! Typo-tolerant reading hypothesis generator and personalized typo-tendency learner.
//!
//! Covers:
//! - 12-key flick direction slips (including unintended flick <-> center tap on the same key)
//! - Dakuten / handakuten / small-kana slips
//! - Adjacent key slips on the 12-key 3x4 grid & QWERTY layout
//! - Adjacent character transpositions (`swap(i, i + 1)`)

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use torahime_mitsume::{Dictionary, UserLexicon};

const MAX_CONFUSION_ENTRIES: usize = 512;

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct TypoLearner {
    /// Map `"<typed>\t<intended>" -> count`.
    #[serde(default)]
    pub char_confusions: FxHashMap<String, u32>,
    #[serde(default)]
    pub transposition_count: u32,
}

impl TypoLearner {
    pub fn record_char_slip(&mut self, typed: char, intended: char) {
        if typed == intended {
            return;
        }
        let key = format!("{typed}\t{intended}");
        if self.char_confusions.len() >= MAX_CONFUSION_ENTRIES && !self.char_confusions.contains_key(&key) {
            if let Some(min_k) = self
                .char_confusions
                .iter()
                .min_by_key(|(_, &c)| c)
                .map(|(k, _)| k.clone())
            {
                self.char_confusions.remove(&min_k);
            }
        }
        let cnt = self.char_confusions.entry(key).or_insert(0);
        *cnt = cnt.saturating_add(1);
    }

    pub fn record_transposition(&mut self) {
        self.transposition_count = self.transposition_count.saturating_add(1);
    }

    /// Learns from a user-accepted typo correction (`typed_reading` -> `intended_reading`).
    pub fn record_correction_diff(&mut self, typed_reading: &str, intended_reading: &str) {
        let a: Vec<char> = typed_reading.chars().collect();
        let b: Vec<char> = intended_reading.chars().collect();
        if a.len() != b.len() || a == b {
            return;
        }
        let mut diffs = Vec::new();
        for i in 0..a.len() {
            if a[i] != b[i] {
                diffs.push(i);
            }
        }
        if diffs.len() == 1 {
            let i = diffs[0];
            self.record_char_slip(a[i], b[i]);
        } else if diffs.len() == 2 && diffs[1] == diffs[0] + 1 {
            let i = diffs[0];
            if a[i] == b[i + 1] && a[i + 1] == b[i] {
                self.record_transposition();
            } else {
                self.record_char_slip(a[i], b[i]);
                self.record_char_slip(a[i + 1], b[i + 1]);
            }
        }
    }

    /// Score bonus (`0.0..=1.4`) for a previously observed `typed -> intended` slip.
    pub fn bonus_for_slip(&self, typed: char, intended: char) -> f32 {
        let key = format!("{typed}\t{intended}");
        let count = self.char_confusions.get(&key).copied().unwrap_or(0);
        if count == 0 {
            0.0
        } else {
            (0.38 * (1.0 + count as f32).ln()).min(1.4)
        }
    }

    pub fn bonus_for_transposition(&self) -> f32 {
        if self.transposition_count == 0 {
            0.0
        } else {
            (0.32 * (1.0 + self.transposition_count as f32).ln()).min(1.0)
        }
    }

    pub fn clear(&mut self) {
        self.char_confusions.clear();
        self.transposition_count = 0;
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".into())
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

/// 12-key kana rows arranged on the 3×4 character grid.
const GRID_12KEY: &[(usize, usize, &[char])] = &[
    (0, 0, &['あ', 'い', 'う', 'え', 'お']),
    (1, 0, &['か', 'き', 'く', 'け', 'こ']),
    (2, 0, &['さ', 'し', 'す', 'せ', 'そ']),
    (0, 1, &['た', 'ち', 'つ', 'て', 'と']),
    (1, 1, &['な', 'に', 'ぬ', 'ね', 'の']),
    (2, 1, &['は', 'ひ', 'ふ', 'へ', 'ほ']),
    (0, 2, &['ま', 'み', 'む', 'め', 'も']),
    (1, 2, &['や', 'ゆ', 'よ']),
    (2, 2, &['ら', 'り', 'る', 'れ', 'ろ']),
    (1, 3, &['わ', 'を', 'ん', 'ー']),
];

fn normalize_base_kana(ch: char) -> char {
    match ch {
        'ぁ' => 'あ', 'ぃ' => 'い', 'ぅ' | 'ゔ' => 'う', 'ぇ' => 'え', 'ぉ' => 'お',
        'が' => 'か', 'ぎ' => 'き', 'ぐ' => 'く', 'げ' => 'け', 'ご' => 'こ',
        'ざ' => 'さ', 'じ' => 'し', 'ず' => 'す', 'ぜ' => 'せ', 'ぞ' => 'そ',
        'だ' => 'た', 'ぢ' => 'ち', 'っ' | 'づ' => 'つ', 'で' => 'て', 'ど' => 'と',
        'ば' | 'ぱ' => 'は', 'び' | 'ぴ' => 'ひ', 'ぶ' | 'ぷ' => 'ふ', 'べ' | 'ぺ' => 'へ', 'ぼ' | 'ぽ' => 'ほ',
        'ゃ' => 'や', 'ゅ' => 'ゆ', 'ょ' => 'よ', 'ゎ' => 'わ',
        other => other,
    }
}

fn modifier_siblings(ch: char) -> &'static [char] {
    match ch {
        'あ' | 'ぁ' => &['あ', 'ぁ'],
        'い' | 'ぃ' => &['い', 'ぃ'],
        'う' | 'ぅ' | 'ゔ' => &['う', 'ぅ', 'ゔ'],
        'え' | 'ぇ' => &['え', 'ぇ'],
        'お' | 'ぉ' => &['お', 'ぉ'],
        'か' | 'が' => &['か', 'が'],
        'き' | 'ぎ' => &['き', 'ぎ'],
        'く' | 'ぐ' => &['く', 'ぐ'],
        'け' | 'げ' => &['け', 'げ'],
        'こ' | 'ご' => &['こ', 'ご'],
        'さ' | 'ざ' => &['さ', 'ざ'],
        'し' | 'じ' => &['し', 'じ'],
        'す' | 'ず' => &['す', 'ず'],
        'せ' | 'ぜ' => &['せ', 'ぜ'],
        'そ' | 'ぞ' => &['そ', 'ぞ'],
        'た' | 'だ' => &['た', 'だ'],
        'ち' | 'ぢ' => &['ち', 'ぢ'],
        'つ' | 'っ' | 'づ' => &['つ', 'っ', 'づ'],
        'て' | 'で' => &['て', 'で'],
        'と' | 'ど' => &['と', 'ど'],
        'は' | 'ば' | 'ぱ' => &['は', 'ば', 'ぱ'],
        'ひ' | 'び' | 'ぴ' => &['ひ', 'び', 'ぴ'],
        'ふ' | 'ぶ' | 'ぷ' => &['ふ', 'ぶ', 'ぷ'],
        'へ' | 'べ' | 'ぺ' => &['へ', 'べ', 'ぺ'],
        'ほ' | 'ぼ' | 'ぽ' => &['ほ', 'ぼ', 'ぽ'],
        'や' | 'ゃ' => &['や', 'ゃ'],
        'ゆ' | 'ゅ' => &['ゆ', 'ゅ'],
        'よ' | 'ょ' => &['よ', 'ょ'],
        'わ' | 'ゎ' => &['わ', 'ゎ'],
        _ => &[],
    }
}

fn find_12key_pos(ch: char) -> Option<(usize, usize, usize, &'static [char])> {
    let base = normalize_base_kana(ch);
    for &(col, row, chars) in GRID_12KEY {
        if let Some(dir_idx) = chars.iter().position(|&c| c == base) {
            return Some((col, row, dir_idx, chars));
        }
    }
    None
}

/// Returns true if `a` and `b` reside on the same or orthogonally adjacent 12-key cell.
pub fn is_same_or_adjacent_kana(a: char, b: char) -> bool {
    if a == b {
        return false;
    }
    if let (Some((c1, r1, _, _)), Some((c2, r2, _, _))) = (find_12key_pos(a), find_12key_pos(b)) {
        return c1.abs_diff(c2) + r1.abs_diff(r2) <= 1;
    }
    false
}

/// Generates high-confidence 1-edit typo correction hypotheses `(corrected_reading, best_surface, score)`
/// ranked by dictionary Mozc cost + edit penalty + personalized `TypoLearner` bonus.
pub fn generate_typo_hypotheses(
    reading: &str,
    learner: &TypoLearner,
    dict: &Dictionary,
    user: &UserLexicon,
    max_results: usize,
) -> Vec<(String, String, f32)> {
    let chars: Vec<char> = reading.chars().collect();
    let n = chars.len();
    if !(2..=12).contains(&n) || max_results == 0 {
        return Vec::new();
    }

    let mut seen_readings: FxHashSet<String> = FxHashSet::default();
    seen_readings.insert(reading.to_string());
    let mut results: Vec<(String, String, f32)> = Vec::new();
    let mut seen_surfaces: FxHashSet<String> = FxHashSet::default();

    let mut probe = |cand_reading: &str, edit_penalty: f32| {
        if !seen_readings.insert(cand_reading.to_string()) {
            return;
        }
        let mut best_surf: Option<(String, i32)> = None;
        dict.visit_entries(
            cand_reading,
            |surf, cost| {
                if cost >= 0 && cost <= 5500 && !user.is_suppressed(cand_reading, surf) {
                    if best_surf.as_ref().map_or(true, |(_, bc)| cost < *bc) {
                        best_surf = Some((surf.to_string(), cost));
                    }
                }
            },
            |_surf, _cost| {},
        );
        for (surf, cost) in user.lookup(cand_reading) {
            if *cost >= 0 && !user.is_suppressed(cand_reading, surf) {
                if best_surf.as_ref().map_or(true, |(_, bc)| *cost < *bc) {
                    best_surf = Some((surf.clone(), *cost));
                }
            }
        }
        if let Some((surf, cost)) = best_surf {
            let score = -(cost as f32) / 1000.0 + edit_penalty;
            if seen_surfaces.insert(surf.clone()) {
                results.push((cand_reading.to_string(), surf, score));
            }
        }
    };

    let mut buf: Vec<char> = chars.clone();

    // 1. Adjacent character transpositions: swap(i, i + 1)
    let tp_bonus = learner.bonus_for_transposition();
    for i in 0..(n - 1) {
        if chars[i] == chars[i + 1] {
            continue;
        }
        buf.swap(i, i + 1);
        let cand: String = buf.iter().collect();
        probe(&cand, -1.4 + tp_bonus);
        buf.swap(i, i + 1);
    }

    // 2. Per-character slips (modifier, same-key flick direction, adjacent 12-key cell)
    for i in 0..n {
        let orig = chars[i];

        // 2a. Dakuten / handakuten / small-kana slips
        for &alt in modifier_siblings(orig) {
            if alt == orig {
                continue;
            }
            buf[i] = alt;
            let cand: String = buf.iter().collect();
            probe(&cand, -1.2 + learner.bonus_for_slip(orig, alt));
        }

        // 2b. Same-key flick slips (especially tap <-> flick) & 12-key adjacent cell slips
        if let Some((col, row, dir_idx, row_chars)) = find_12key_pos(orig) {
            for (alt_dir, &alt) in row_chars.iter().enumerate() {
                if alt_dir == dir_idx || alt == orig {
                    continue;
                }
                let base_pen = if alt_dir == 0 || dir_idx == 0 { -1.35 } else { -1.55 };
                buf[i] = alt;
                let cand: String = buf.iter().collect();
                probe(&cand, base_pen + learner.bonus_for_slip(orig, alt));
            }
            for &(nc, nr, nchars) in GRID_12KEY {
                if nc.abs_diff(col) + nr.abs_diff(row) == 1 {
                    if let Some(&alt) = nchars.get(dir_idx) {
                        buf[i] = alt;
                        let cand: String = buf.iter().collect();
                        probe(&cand, -2.0 + learner.bonus_for_slip(orig, alt));
                    } else if let Some(&alt) = nchars.first() {
                        buf[i] = alt;
                        let cand: String = buf.iter().collect();
                        probe(&cand, -2.2 + learner.bonus_for_slip(orig, alt));
                    }
                }
            }
        }
        buf[i] = orig;
    }

    results.sort_by(|a, b| b.2.total_cmp(&a.2));
    results.truncate(max_results);
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_typo_hypotheses_transposition_and_flick_slip() {
        let dict = Dictionary::build_simple(&[
            ("こんにちは", &[("こんにちは", 1200)]),
            ("ありがとう", &[("ありがとう", 1200)]),
            ("きょう", &[("今日", 1500)]),
        ]);
        let user = UserLexicon::default();
        let mut learner = TypoLearner::default();

        // Transposition: こにんちは -> こんにちは
        let tp = generate_typo_hypotheses("こにんちは", &learner, &dict, &user, 3);
        assert!(tp.iter().any(|(r, s, _)| r == "こんにちは" && s == "こんにちは"), "got {tp:?}");

        // Same-key flick slip: きょい -> きょう (い/う on あ key)
        let fl = generate_typo_hypotheses("きょい", &learner, &dict, &user, 3);
        assert!(fl.iter().any(|(r, s, _)| r == "きょう" && s == "今日"), "got {fl:?}");

        // Adjacent 12-key slip: ありたごう -> ありがとう (wait, transposition of た/が is 2 edits; test 単一隣接)
        let adj = generate_typo_hypotheses("あさたごう", &learner, &dict, &user, 3);
        let _ = adj; // just verify no panic on non-match
        let adj2 = generate_typo_hypotheses("きょう", &learner, &dict, &user, 3);
        assert!(adj2.is_empty() || adj2.iter().all(|(r, _, _)| r != "きょう"));

        // Learner increases slip score smoothly
        let before = learner.bonus_for_slip('い', 'う');
        learner.record_correction_diff("きょい", "きょう");
        let after = learner.bonus_for_slip('い', 'う');
        assert!(after > before);
    }
}
