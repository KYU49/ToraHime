//! Mozc-style per-symbol, per-state half-width / full-width configuration.
//!
//! Strictly NEVER transforms `ー` (U+30FC prolonged sound mark).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WidthRule {
    FullWidth,
    HalfWidth,
    Remember,
    AsIs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputState {
    Composing,
    PreComposition,
    English,
}

impl InputState {
    pub fn from_str_name(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "composing" => Self::Composing,
            "english" | "en" => Self::English,
            _ => Self::PreComposition,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolStateRules {
    pub composing: WidthRule,
    pub pre_composition: WidthRule,
    pub english: WidthRule,
}

impl SymbolStateRules {
    pub fn new(composing: WidthRule, pre_composition: WidthRule, english: WidthRule) -> Self {
        Self {
            composing,
            pre_composition,
            english,
        }
    }

    pub fn for_state(&self, state: InputState) -> WidthRule {
        match state {
            InputState::Composing => self.composing,
            InputState::PreComposition => self.pre_composition,
            InputState::English => self.english,
        }
    }
}

pub const ALL_SYMBOL_KEYS: &[&str] = &[
    "paren",
    "square",
    "curly",
    "angle",
    "exclamation",
    "question",
    "period",
    "comma",
    "colon",
    "semicolon",
    "slash",
    "tilde",
    "at",
    "hash",
    "percent",
    "ampersand",
    "plus",
    "minus",
    "equals",
    "asterisk",
    "space",
    "digits",
    "alphabets",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolWidthConfig {
    pub rules: BTreeMap<String, SymbolStateRules>,
    #[serde(default)]
    pub remembered_full: BTreeMap<String, bool>,
}

impl Default for SymbolWidthConfig {
    fn default() -> Self {
        use WidthRule::*;
        let mut rules = BTreeMap::new();
        // Mozc-style defaults
        rules.insert("paren".into(), SymbolStateRules::new(Remember, Remember, HalfWidth));
        rules.insert("square".into(), SymbolStateRules::new(FullWidth, FullWidth, HalfWidth));
        rules.insert("curly".into(), SymbolStateRules::new(FullWidth, FullWidth, HalfWidth));
        rules.insert("angle".into(), SymbolStateRules::new(FullWidth, FullWidth, HalfWidth));
        rules.insert("exclamation".into(), SymbolStateRules::new(Remember, Remember, HalfWidth));
        rules.insert("question".into(), SymbolStateRules::new(Remember, Remember, HalfWidth));
        rules.insert("period".into(), SymbolStateRules::new(FullWidth, FullWidth, HalfWidth));
        rules.insert("comma".into(), SymbolStateRules::new(FullWidth, FullWidth, HalfWidth));
        rules.insert("colon".into(), SymbolStateRules::new(HalfWidth, HalfWidth, HalfWidth));
        rules.insert("semicolon".into(), SymbolStateRules::new(HalfWidth, HalfWidth, HalfWidth));
        rules.insert("slash".into(), SymbolStateRules::new(HalfWidth, HalfWidth, HalfWidth));
        rules.insert("tilde".into(), SymbolStateRules::new(FullWidth, FullWidth, HalfWidth));
        rules.insert("at".into(), SymbolStateRules::new(HalfWidth, HalfWidth, HalfWidth));
        rules.insert("hash".into(), SymbolStateRules::new(HalfWidth, HalfWidth, HalfWidth));
        rules.insert("percent".into(), SymbolStateRules::new(HalfWidth, HalfWidth, HalfWidth));
        rules.insert("ampersand".into(), SymbolStateRules::new(HalfWidth, HalfWidth, HalfWidth));
        rules.insert("plus".into(), SymbolStateRules::new(HalfWidth, HalfWidth, HalfWidth));
        rules.insert("minus".into(), SymbolStateRules::new(HalfWidth, HalfWidth, HalfWidth));
        rules.insert("equals".into(), SymbolStateRules::new(HalfWidth, HalfWidth, HalfWidth));
        rules.insert("asterisk".into(), SymbolStateRules::new(HalfWidth, HalfWidth, HalfWidth));
        rules.insert("space".into(), SymbolStateRules::new(HalfWidth, HalfWidth, HalfWidth));
        rules.insert("digits".into(), SymbolStateRules::new(HalfWidth, HalfWidth, HalfWidth));
        rules.insert("alphabets".into(), SymbolStateRules::new(HalfWidth, HalfWidth, HalfWidth));
        Self {
            rules,
            remembered_full: BTreeMap::new(),
        }
    }
}

impl SymbolWidthConfig {
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let mut cfg: Self = serde_json::from_str(json)?;
        // Backfill any newly added symbol keys with defaults so partial configs stay complete.
        let def = Self::default();
        for (k, v) in def.rules {
            cfg.rules.entry(k).or_insert(v);
        }
        Ok(cfg)
    }

    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Applies the configured width rule for `state` to every matching character in `input`.
    /// Never modifies `ー` (U+30FC prolonged sound mark).
    pub fn apply(&self, input: &str, state: InputState) -> String {
        if input.is_empty() {
            return String::new();
        }
        let mut out = String::with_capacity(input.len());
        for ch in input.chars() {
            // Hard guarantee: NEVER alter prolonged sound mark `ー` (U+30FC).
            if ch == 'ー' {
                out.push(ch);
                continue;
            }
            if let Some((key, is_full, half, full)) = classify_char(ch) {
                let rule = self
                    .rules
                    .get(key)
                    .map(|r| r.for_state(state))
                    .unwrap_or(WidthRule::AsIs);
                let target = match rule {
                    WidthRule::FullWidth => full,
                    WidthRule::HalfWidth => half,
                    WidthRule::Remember => {
                        match self.remembered_full.get(key).copied() {
                            Some(true) => full,
                            Some(false) => half,
                            None => if is_full { full } else { half },
                        }
                    }
                    WidthRule::AsIs => ch,
                };
                out.push(target);
            } else {
                out.push(ch);
            }
        }
        out
    }

    /// Updates `remembered_full` for any symbol group appearing in `text` whose rule uses `Remember`.
    pub fn record_width_choice(&mut self, text: &str) {
        for ch in text.chars() {
            if ch == 'ー' {
                continue;
            }
            if let Some((key, is_full, _, _)) = classify_char(ch) {
                let uses_remember = self.rules.get(key).map_or(false, |r| {
                    r.composing == WidthRule::Remember
                        || r.pre_composition == WidthRule::Remember
                        || r.english == WidthRule::Remember
                });
                if uses_remember {
                    self.remembered_full.insert(key.to_string(), is_full);
                }
            }
        }
    }
}

/// Maps a single character to `(rule_key, is_fullwidth, half_variant, full_variant)`.
/// Strictly excludes `ー` (U+30FC).
fn classify_char(ch: char) -> Option<(&'static str, bool, char, char)> {
    match ch {
        '(' => Some(("paren", false, '(', '（')),
        '（' => Some(("paren", true, '(', '（')),
        ')' => Some(("paren", false, ')', '）')),
        '）' => Some(("paren", true, ')', '）')),
        '[' => Some(("square", false, '[', '［')),
        '［' => Some(("square", true, '[', '［')),
        ']' => Some(("square", false, ']', '］')),
        '］' => Some(("square", true, ']', '］')),
        '{' => Some(("curly", false, '{', '｛')),
        '｛' => Some(("curly", true, '{', '｛')),
        '}' => Some(("curly", false, '}', '｝')),
        '｝' => Some(("curly", true, '}', '｝')),
        '<' => Some(("angle", false, '<', '＜')),
        '＜' => Some(("angle", true, '<', '＜')),
        '>' => Some(("angle", false, '>', '＞')),
        '＞' => Some(("angle", true, '>', '＞')),
        '!' => Some(("exclamation", false, '!', '！')),
        '！' => Some(("exclamation", true, '!', '！')),
        '?' => Some(("question", false, '?', '？')),
        '？' => Some(("question", true, '?', '？')),
        '.' => Some(("period", false, '.', '。')),
        '。' => Some(("period", true, '.', '。')),
        '．' => Some(("period", true, '.', '．')),
        ',' => Some(("comma", false, ',', '、')),
        '、' => Some(("comma", true, ',', '、')),
        '，' => Some(("comma", true, ',', '，')),
        ':' => Some(("colon", false, ':', '：')),
        '：' => Some(("colon", true, ':', '：')),
        ';' => Some(("semicolon", false, ';', '；')),
        '；' => Some(("semicolon", true, ';', '；')),
        '/' => Some(("slash", false, '/', '／')),
        '／' => Some(("slash", true, '/', '／')),
        '~' => Some(("tilde", false, '~', '〜')),
        '〜' => Some(("tilde", true, '~', '〜')),
        '～' => Some(("tilde", true, '~', '～')),
        '@' => Some(("at", false, '@', '＠')),
        '＠' => Some(("at", true, '@', '＠')),
        '#' => Some(("hash", false, '#', '＃')),
        '＃' => Some(("hash", true, '#', '＃')),
        '%' => Some(("percent", false, '%', '％')),
        '％' => Some(("percent", true, '%', '％')),
        '&' => Some(("ampersand", false, '&', '＆')),
        '＆' => Some(("ampersand", true, '&', '＆')),
        '+' => Some(("plus", false, '+', '＋')),
        '＋' => Some(("plus", true, '+', '＋')),
        '-' => Some(("minus", false, '-', '－')),
        '－' => Some(("minus", true, '-', '－')),
        '−' => Some(("minus", true, '-', '－')),
        '=' => Some(("equals", false, '=', '＝')),
        '＝' => Some(("equals", true, '=', '＝')),
        '*' => Some(("asterisk", false, '*', '＊')),
        '＊' => Some(("asterisk", true, '*', '＊')),
        ' ' => Some(("space", false, ' ', '　')),
        '　' => Some(("space", true, ' ', '　')),
        '0'..='9' => {
            let full = char::from_u32(ch as u32 + 0xFEE0).unwrap_or(ch);
            Some(("digits", false, ch, full))
        }
        '０'..='９' => {
            let half = char::from_u32(ch as u32 - 0xFEE0).unwrap_or(ch);
            Some(("digits", true, half, ch))
        }
        'A'..='Z' | 'a'..='z' => {
            let full = char::from_u32(ch as u32 + 0xFEE0).unwrap_or(ch);
            Some(("alphabets", false, ch, full))
        }
        'Ａ'..='Ｚ' | 'ａ'..='ｚ' => {
            let half = char::from_u32(ch as u32 - 0xFEE0).unwrap_or(ch);
            Some(("alphabets", true, half, ch))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_symbol_width_per_state_and_choonpu_immunity() {
        let mut cfg = SymbolWidthConfig::default();
        cfg.rules.insert(
            "paren".into(),
            SymbolStateRules::new(WidthRule::FullWidth, WidthRule::Remember, WidthRule::HalfWidth),
        );
        assert_eq!(cfg.apply("()", InputState::Composing), "（）");
        assert_eq!(cfg.apply("（）", InputState::English), "()");
        cfg.record_width_choice("(");
        assert_eq!(cfg.apply("（）", InputState::PreComposition), "()");
        assert_eq!(cfg.apply("（）", InputState::Composing), "（）");

        // Prolonged sound mark `ー` (U+30FC) MUST NEVER be converted in any state!
        assert_eq!(cfg.apply("らーめん", InputState::English), "らーめん");
        assert_eq!(cfg.apply("ー", InputState::English), "ー");
        assert_eq!(cfg.apply("ー", InputState::Composing), "ー");
        assert_eq!(cfg.apply("ー", InputState::PreComposition), "ー");
    }
}
