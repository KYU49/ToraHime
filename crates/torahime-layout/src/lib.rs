pub mod distortion;
mod en_vocab;
pub mod glide;
pub mod presets;
pub mod schema;

pub use distortion::{CalibrationStroke, DistortionProfile, KeyDistortion, KeyDistortionDelta, KeyPolygon};
pub use glide::{GlideCandidate, GlideDecoder, LanguageHint, TouchPoint};
pub use presets::{
    compact_qwerty_layout, default_12key_en_layout, default_12key_layout, default_qwerty_layout,
    pc_jis_qwerty_layout, pc_us_qwerty_layout,
};
pub use schema::{
    FlickDirection, FlickMap, KeyAction, KeyRect, KeyRole, KeySpec, KeyboardKind,
    KeyboardLayoutSpec,
};

/// Cycles Japanese dakuten / handakuten / small-kana modifier (`゛゜小` key on 12-key),
/// and toggles ASCII letter case (`a` <-> `A`).
pub fn cycle_kana_modifier(ch: char) -> Option<char> {
    if ch.is_ascii_lowercase() {
        return Some(ch.to_ascii_uppercase());
    }
    if ch.is_ascii_uppercase() {
        return Some(ch.to_ascii_lowercase());
    }
    let table: &[&[char]] = &[
        &['あ', 'ぁ'], &['い', 'ぃ'], &['う', 'ぅ', 'ゔ'], &['え', 'ぇ'], &['お', 'ぉ'],
        &['か', 'が'], &['き', 'ぎ'], &['く', 'ぐ'], &['け', 'げ'], &['こ', 'ご'],
        &['さ', 'ざ'], &['し', 'じ'], &['す', 'ず'], &['せ', 'ぜ'], &['そ', 'ぞ'],
        &['た', 'だ'], &['ち', 'ぢ'], &['つ', 'っ', 'づ'], &['て', 'で'], &['と', 'ど'],
        &['は', 'ば', 'ぱ'], &['ひ', 'び', 'ぴ'], &['ふ', 'ぶ', 'ぷ'], &['へ', 'べ', 'ぺ'], &['ほ', 'ぼ', 'ぽ'],
        &['や', 'ゃ'], &['ゆ', 'ゅ'], &['よ', 'ょ'], &['わ', 'ゎ'],
    ];
    for cycle in table {
        if let Some(pos) = cycle.iter().position(|&c| c == ch) {
            return Some(cycle[(pos + 1) % cycle.len()]);
        }
    }
    None
}

/// Converts ASCII romaji input (supporting Hepburn & Kunrei, `nn`/`n`, gemination `tt` -> `っt`, `ー`) to hiragana.
pub fn romaji_to_hiragana(input: &str) -> String {
    let mut out = String::new();
    let lower = input.to_ascii_lowercase();
    let chars: Vec<char> = lower.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        // Long dash
        if chars[i] == '-' {
            out.push('ー');
            i += 1;
            continue;
        }
        // Double consonant gemination -> っ
        if i + 1 < chars.len()
            && chars[i] == chars[i + 1]
            && chars[i].is_ascii_alphabetic()
            && !matches!(chars[i], 'a' | 'i' | 'u' | 'e' | 'o' | 'n')
        {
            out.push('っ');
            i += 1;
            continue;
        }
        // 3-char match
        if i + 3 <= chars.len() {
            let s3: String = chars[i..i + 3].iter().collect();
            if let Some(h) = match_romaji_3(&s3) {
                out.push_str(h);
                i += 3;
                continue;
            }
        }
        // 2-char match
        if i + 2 <= chars.len() {
            let s2: String = chars[i..i + 2].iter().collect();
            if s2 == "nn" {
                out.push('ん');
                i += 2;
                continue;
            }
            if let Some(h) = match_romaji_2(&s2) {
                out.push_str(h);
                i += 2;
                continue;
            }
        }
        // Single vowel or standalone 'n' before consonant
        match chars[i] {
            'a' => { out.push('あ'); i += 1; }
            'i' => { out.push('い'); i += 1; }
            'u' => { out.push('う'); i += 1; }
            'e' => { out.push('え'); i += 1; }
            'o' => { out.push('お'); i += 1; }
            'n' => {
                if i + 1 < chars.len() && !matches!(chars[i + 1], 'a' | 'i' | 'u' | 'e' | 'o' | 'y') {
                    out.push('ん');
                    i += 1;
                } else {
                    out.push('n');
                    i += 1;
                }
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    out
}

fn match_romaji_3(s: &str) -> Option<&'static str> {
    Some(match s {
        "kya" => "きゃ", "kyu" => "きゅ", "kyo" => "きょ",
        "sha" | "sya" => "しゃ", "shu" | "syu" => "しゅ", "sho" | "syo" => "しょ", "shi" => "し",
        "cha" | "tya" => "ちゃ", "chu" | "tyu" => "ちゅ", "cho" | "tyo" => "ちょ", "chi" => "ち",
        "tsu" => "つ",
        "nya" => "にゃ", "nyu" => "にゅ", "nyo" => "にょ",
        "hya" => "ひゃ", "hyu" => "ひゅ", "hyo" => "ひょ",
        "mya" => "みゃ", "myu" => "みゅ", "myo" => "みょ",
        "rya" => "りゃ", "ryu" => "りゅ", "ryo" => "りょ",
        "gya" => "ぎゃ", "gyu" => "ぎゅ", "gyo" => "ぎょ",
        "jya" | "zya" => "じゃ", "jyu" | "zyu" => "じゅ", "jyo" | "zyo" => "じょ",
        "bya" => "びゃ", "byu" => "びゅ", "byo" => "びょ",
        "pya" => "ぴゃ", "pyu" => "ぴゅ", "pyo" => "ぴょ",
        "dya" => "ぢゃ", "dyu" => "ぢゅ", "dyo" => "ぢょ",
        "xya" | "lya" => "ゃ", "xyu" | "lyu" => "ゅ", "xyo" | "lyo" => "ょ",
        "xtu" | "ltu" => "っ",
        "she" => "しぇ", "che" => "ちぇ", "fua" => "ふぁ",
        _ => return None,
    })
}

fn match_romaji_2(s: &str) -> Option<&'static str> {
    Some(match s {
        "ka" => "か", "ki" => "き", "ku" => "く", "ke" => "け", "ko" => "こ",
        "sa" => "さ", "si" => "し", "su" => "す", "se" => "せ", "so" => "そ",
        "ta" => "た", "ti" => "ち", "tu" => "つ", "te" => "て", "to" => "と",
        "na" => "な", "ni" => "に", "nu" => "ぬ", "ne" => "ね", "no" => "の",
        "ha" => "は", "hi" => "ひ", "hu" | "fu" => "ふ", "he" => "へ", "ho" => "ほ",
        "ma" => "ま", "mi" => "み", "mu" => "む", "me" => "め", "mo" => "も",
        "ya" => "や", "yu" => "ゆ", "yo" => "よ",
        "ra" => "ら", "ri" => "り", "ru" => "る", "re" => "れ", "ro" => "ろ",
        "wa" => "わ", "wi" => "うぃ", "we" => "うぇ", "wo" => "を",
        "ga" => "が", "gi" => "ぎ", "gu" => "ぐ", "ge" => "げ", "go" => "ご",
        "za" => "ざ", "zi" | "ji" => "じ", "zu" => "ず", "ze" => "ぜ", "zo" => "ぞ",
        "da" => "だ", "di" => "ぢ", "du" => "づ", "de" => "で", "do" => "ど",
        "ba" => "ば", "bi" => "び", "bu" => "ぶ", "be" => "べ", "bo" => "ぼ",
        "pa" => "ぱ", "pi" => "ぴ", "pu" => "ぷ", "pe" => "ぺ", "po" => "ぽ",
        "ja" => "じゃ", "ju" => "じゅ", "jo" => "じょ", "je" => "じぇ",
        "fa" => "ふぁ", "fi" => "ふぃ", "fe" => "ふぇ", "fo" => "ふぉ",
        "va" => "ゔぁ", "vi" => "ゔぃ", "vu" => "ゔ", "ve" => "ゔぇ", "vo" => "ゔぉ",
        "xa" | "la" => "ぁ", "xi" | "li" => "ぃ", "xu" | "lu" => "ぅ",
        "xe" | "le" => "ぇ", "xo" | "lo" => "ぉ",
        _ => return None,
    })
}

/// Manages active 12-key & QWERTY layouts, distortion profiles, and glide decoder together.
pub struct LayoutManager {
    pub twelve_key: KeyboardLayoutSpec,
    pub qwerty: KeyboardLayoutSpec,
    pub distortion_12key: DistortionProfile,
    pub glide: GlideDecoder,
}

impl Default for LayoutManager {
    fn default() -> Self {
        let twelve_key = default_12key_layout();
        let qwerty = default_qwerty_layout();
        let distortion_12key = DistortionProfile::new(&twelve_key.id);
        let glide = GlideDecoder::from_layout(&qwerty);
        Self {
            twelve_key,
            qwerty,
            distortion_12key,
            glide,
        }
    }
}

impl LayoutManager {
    pub fn set_qwerty_layout(&mut self, layout: KeyboardLayoutSpec) {
        self.glide.update_layout(&layout);
        self.qwerty = layout;
    }

    pub fn set_12key_layout(&mut self, layout: KeyboardLayoutSpec) {
        self.twelve_key = layout;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_globe_and_enter_locked_across_layouts() {
        let l12 = default_12key_layout();
        let l12_en = default_12key_en_layout();
        let lqw = default_qwerty_layout();
        let lqwc = compact_qwerty_layout();
        let lpj = pc_jis_qwerty_layout();
        let lpu = pc_us_qwerty_layout();

        assert_eq!(l12.globe_rect(), l12_en.globe_rect());
        assert_eq!(l12.globe_rect(), lqw.globe_rect());
        assert_eq!(l12.globe_rect(), lqwc.globe_rect());
        assert_eq!(l12.globe_rect(), lpj.globe_rect());
        assert_eq!(l12.globe_rect(), lpu.globe_rect());
        for lay in [&l12, &l12_en, &lqw, &lqwc, &lpj, &lpu] {
            assert_eq!(lay.find_key("globe").unwrap().label, "あa");
            assert_eq!(l12.find_key("enter").unwrap().rect, lay.find_key("enter").unwrap().rect);
        }
        // Verify ☆123 is full 1-cell width (0.20) with no long-press or flick action.
        let sym = l12.find_key("symbols").unwrap();
        assert!((sym.rect.w - 0.20).abs() < 1e-6);
        assert!(sym.long_press.is_none());
        assert!(sym.flick.is_none());
        let sym_en = l12_en.find_key("symbols").unwrap();
        assert!((sym_en.rect.w - 0.20).abs() < 1e-6);
        assert!(sym_en.long_press.is_none());
        assert!(sym_en.flick.is_none());
    }

    #[test]
    fn test_pc_jis_and_pc_us_presets_keys_and_glide() {
        let jis = pc_jis_qwerty_layout();
        let us = pc_us_qwerty_layout();

        for lay in [&jis, &us] {
            for ch in 'a'..='z' {
                let s = ch.to_string();
                assert!(lay.find_key(&s).is_some(), "missing letter {s} in {}", lay.id);
            }
            for row in 0..4 {
                let ry = row as f32 * 0.25;
                let mut rkeys: Vec<&KeySpec> = lay
                    .keys
                    .iter()
                    .filter(|k| (k.rect.y - ry).abs() < 1e-4)
                    .collect();
                rkeys.sort_by(|a, b| a.rect.x.partial_cmp(&b.rect.x).unwrap());
                assert!(!rkeys.is_empty(), "empty row {row} in {}", lay.id);
                let mut cur = 0.0f32;
                for k in rkeys {
                    assert!(
                        (k.rect.x - cur).abs() < 1e-4,
                        "gap/overlap in {} row {row} at {} (expected {cur}, got {})",
                        lay.id,
                        k.id,
                        k.rect.x
                    );
                    cur += k.rect.w;
                }
                assert!((cur - 1.0).abs() < 1e-4, "row {row} in {} ended at {cur}", lay.id);
            }

            let mut mgr = LayoutManager::default();
            mgr.set_qwerty_layout(lay.clone());
            let pts_for = |word: &str| -> Vec<TouchPoint> {
                word.chars()
                    .enumerate()
                    .map(|(i, ch)| {
                        let k = mgr.qwerty.find_key(&ch.to_string()).unwrap();
                        TouchPoint {
                            x: k.rect.cx(),
                            y: k.rect.cy(),
                            t_ms: (i * 50) as f32,
                        }
                    })
                    .collect()
            };
            let en = mgr.glide.decode(&pts_for("hello"), 5);
            assert_eq!(en[0].text, "hello", "failed hello glide on {}", lay.id);
            assert_eq!(en[0].lang, LanguageHint::English);

            let ja = mgr.glide.decode(&pts_for("nihongo"), 5);
            assert_eq!(ja[0].text, "にほんご", "failed nihongo glide on {}", lay.id);
            assert_eq!(ja[0].lang, LanguageHint::JapaneseKana);
        }

        for id in ["at", "lbracket", "semicolon", "colon", "rbracket", "slash", "backslash"] {
            assert!(jis.find_key(id).is_some(), "missing {id} in pc_jis_qwerty");
        }
        for id in ["lbracket", "rbracket", "semicolon", "apostrophe", "backslash", "minus", "slash"] {
            assert!(us.find_key(id).is_some(), "missing {id} in pc_us_qwerty");
        }
    }

    #[test]
    fn test_empty_flick_slot_assignment_and_json_roundtrip() {
        let mut l12 = default_12key_layout();
        let ya_fm = l12.find_key("ya").unwrap().flick.as_ref().unwrap();
        assert_eq!(ya_fm.get(FlickDirection::Left), Some(&KeyAction::Text("（".into())));
        assert_eq!(ya_fm.get(FlickDirection::Right), Some(&KeyAction::Text("）".into())));

        for arrow_id in ["left", "right"] {
            let fm = l12.find_key(arrow_id).unwrap().flick.as_ref().unwrap();
            assert_eq!(fm.get(FlickDirection::Up), Some(&KeyAction::CursorUp));
            assert_eq!(fm.get(FlickDirection::Down), Some(&KeyAction::CursorDown));
            assert_eq!(fm.get(FlickDirection::Left), Some(&KeyAction::CursorLeft));
            assert_eq!(fm.get(FlickDirection::Right), Some(&KeyAction::CursorRight));
        }

        let empty = l12.find_key("wa").unwrap().flick.as_ref().unwrap().empty_directions();
        assert!(empty.contains(&FlickDirection::Down));

        assert!(l12.assign_flick_slot("wa", FlickDirection::Down, Some(KeyAction::Text("〜".into()))));
        let json = l12.to_json_pretty().unwrap();
        let parsed = KeyboardLayoutSpec::from_json(&json).unwrap();
        assert_eq!(
            parsed.find_key("wa").unwrap().flick.as_ref().unwrap().get(FlickDirection::Down),
            Some(&KeyAction::Text("〜".into()))
        );
    }

    #[test]
    fn test_distortion_warps_hit_area_and_flick_angle() {
        let l12 = default_12key_layout();
        let mut prof = DistortionProfile::new(&l12.id);
        let mut d = KeyDistortion::default();
        // Shift `ka` center right by 0.06 and expand its Voronoi weight.
        d.center_offset = [0.06, 0.0];
        d.voronoi_weight = 0.01;
        // Twist flick frame so slightly tilted right-down gesture still maps to Right.
        d.rotation_rad = 0.45;
        prof.set_key("ka", d);

        let key_hit = prof.resolve_touch_key(&l12, 0.62, 0.125);
        assert_eq!(key_hit, Some("ka"), "expected warped ka to capture borderline touch");

        let dir = prof.resolve_flick_direction("ka", 0.09, 0.05);
        assert_eq!(dir, FlickDirection::Right, "expected rotated flick to resolve to Right");

        let polys = prof.compute_key_polygons(&l12, 25, 16);
        assert_eq!(polys.len(), l12.keys.len());
        assert!(polys.iter().all(|p| !p.vertices.is_empty()));
    }

    #[test]
    fn test_seamless_jp_en_qwerty_glide() {
        let mgr = LayoutManager::default();
        let pts_for = |word: &str| -> Vec<TouchPoint> {
            word.chars()
                .enumerate()
                .map(|(i, ch)| {
                    let k = mgr.qwerty.find_key(&ch.to_string()).unwrap();
                    TouchPoint {
                        x: k.rect.cx(),
                        y: k.rect.cy(),
                        t_ms: (i * 50) as f32,
                    }
                })
                .collect()
        };

        let en = mgr.glide.decode(&pts_for("hello"), 5);
        assert_eq!(en[0].text, "hello");
        assert_eq!(en[0].lang, LanguageHint::English);

        let ja = mgr.glide.decode(&pts_for("nihongo"), 5);
        assert_eq!(ja[0].text, "にほんご");
        assert_eq!(ja[0].lang, LanguageHint::JapaneseKana);

        assert_eq!(romaji_to_hiragana("konnnitiha"), "こんにちは");
        assert_eq!(romaji_to_hiragana("konnitiha"), "こんいちは");
        assert_eq!(romaji_to_hiragana("torahime"), "とらひめ");
        assert_eq!(cycle_kana_modifier('つ'), Some('っ'));
        assert_eq!(cycle_kana_modifier('っ'), Some('づ'));
    }

    #[test]
    fn test_fit_from_strokes_auto_calibrates_center_and_rotation() {
        let l12 = default_12key_layout();
        let ka = l12.find_key("ka").unwrap();
        let cx = ka.rect.cx();
        let cy = ka.rect.cy();
        // User consistently hits slightly right-down (+0.03, +0.02) and twists flicks by +0.3 rad.
        let rot = 0.30f32;
        let rot_vec = |dx: f32, dy: f32| -> (f32, f32) {
            let (s, c) = rot.sin_cos();
            (dx * c - dy * s, dx * s + dy * c)
        };
        let (dx_u, dy_u) = rot_vec(0.0, -0.09);
        let (dx_r, dy_r) = rot_vec(0.09, 0.0);
        let (dx_l, dy_l) = rot_vec(-0.09, 0.0);
        let (dx_d, dy_d) = rot_vec(0.0, 0.09);
        let strokes = vec![
            CalibrationStroke { expected_key_id: "ka".into(), expected_dir: FlickDirection::Center, touch_x: cx + 0.03, touch_y: cy + 0.02, dx: 0.005, dy: 0.004 },
            CalibrationStroke { expected_key_id: "ka".into(), expected_dir: FlickDirection::Up, touch_x: cx + 0.032, touch_y: cy + 0.018, dx: dx_u, dy: dy_u },
            CalibrationStroke { expected_key_id: "ka".into(), expected_dir: FlickDirection::Right, touch_x: cx + 0.028, touch_y: cy + 0.022, dx: dx_r, dy: dy_r },
            CalibrationStroke { expected_key_id: "ka".into(), expected_dir: FlickDirection::Left, touch_x: cx + 0.03, touch_y: cy + 0.02, dx: dx_l, dy: dy_l },
            CalibrationStroke { expected_key_id: "ka".into(), expected_dir: FlickDirection::Down, touch_x: cx + 0.03, touch_y: cy + 0.02, dx: dx_d, dy: dy_d },
        ];
        let prof = DistortionProfile::fit_from_strokes(&l12, &strokes);
        let fitted = prof.get_or_default("ka");
        assert!((fitted.center_offset[0] - 0.03).abs() < 0.005, "ox={}", fitted.center_offset[0]);
        assert!((fitted.center_offset[1] - 0.02).abs() < 0.005, "oy={}", fitted.center_offset[1]);
        assert!((fitted.rotation_rad - rot).abs() < 0.05, "rot={}", fitted.rotation_rad);
        // Locked globe key must stay unshifted.
        assert_eq!(prof.per_key.get("globe"), None);
        // Unmeasured char key, modifier, and side-rail keys receive IDW interpolated offset/rotation.
        let sa = prof.get_or_default("sa");
        assert!(sa.center_offset[0] > 0.01 && sa.rotation_rad > 0.1);
        assert!(prof.per_key.contains_key("modifier"), "modifier should receive IDW distortion");
        assert!(prof.per_key.contains_key("backspace"), "backspace should receive IDW distortion");
        assert!(prof.per_key.contains_key("left"), "left should receive IDW distortion");
        // Convex hull polygons produced cleanly.
        let polys = prof.compute_key_polygons(&l12, 30, 20);
        assert!(polys.iter().all(|p| p.vertices.len() >= 3));
    }

    #[test]
    fn test_en_12key_all_digits_on_down_swipe() {
        let l12_en = default_12key_en_layout();
        let expected = [
            ("sym_en", "1"),
            ("abc", "2"),
            ("def", "3"),
            ("ghi", "4"),
            ("jkl", "5"),
            ("mno", "6"),
            ("pqrs", "7"),
            ("tuv", "8"),
            ("wxyz", "9"),
            ("quote", "0"),
        ];
        for (key_id, digit) in expected {
            let key = l12_en.find_key(key_id).unwrap();
            let fm = key.flick.as_ref().unwrap();
            assert_eq!(
                fm.get(FlickDirection::Down),
                Some(&KeyAction::Text(digit.into())),
                "expected digit {digit} on down-swipe of {key_id}"
            );
        }
        assert_eq!(cycle_kana_modifier('a'), Some('A'));
        assert_eq!(cycle_kana_modifier('Z'), Some('z'));
    }

    #[test]
    fn test_glide_decodes_answer_as_english() {
        let mgr = LayoutManager::default();
        let pts_for = |word: &str| -> Vec<TouchPoint> {
            word.chars()
                .enumerate()
                .map(|(i, ch)| {
                    let k = mgr.qwerty.find_key(&ch.to_string()).unwrap();
                    TouchPoint {
                        x: k.rect.cx(),
                        y: k.rect.cy(),
                        t_ms: (i * 50) as f32,
                    }
                })
                .collect()
        };
        let cands = mgr.glide.decode(&pts_for("answer"), 5);
        assert!(!cands.is_empty());
        assert_eq!(cands[0].text, "answer", "got {cands:?}");
        assert_eq!(cands[0].lang, LanguageHint::English, "got {cands:?}");
    }

    #[test]
    fn test_non_destructive_adaptive_delta() {
        let l12 = default_12key_layout();
        let ka = l12.find_key("ka").unwrap();
        let mut prof = DistortionProfile::new(&l12.id);
        let mut base = KeyDistortion::default();
        base.center_offset = [0.02, -0.01];
        base.rotation_rad = 0.15;
        prof.set_key("ka", base.clone());

        for _ in 0..10 {
            prof.record_confirmed_stroke(
                &l12,
                "ka",
                ka.rect.cx() + 0.05,
                ka.rect.cy() + 0.02,
                FlickDirection::Right,
                0.09,
                0.03,
            );
        }
        // Baseline `per_key` MUST remain completely untouched!
        assert_eq!(prof.per_key.get("ka").unwrap(), &base);
        // Effective key reflects learned delta!
        let eff = prof.effective_key("ka");
        assert!(eff.center_offset[0] > base.center_offset[0], "eff={eff:?}");
        assert!(prof.adaptive_delta.get("ka").unwrap().sample_count == 10);

        // Resetting adaptation restores exact baseline.
        prof.reset_adaptation();
        assert!(prof.adaptive_delta.is_empty());
        assert_eq!(prof.effective_key("ka"), base);
    }
}
