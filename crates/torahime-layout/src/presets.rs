use crate::schema::{FlickMap, KeyAction, KeyRect, KeyRole, KeySpec, KeyboardKind, KeyboardLayoutSpec};

fn t(s: &str) -> Option<KeyAction> {
    Some(KeyAction::Text(s.to_string()))
}

fn r(s: &str) -> KeyAction {
    KeyAction::Romaji(s.to_string())
}

fn flick_5(c: &str, l: &str, u: &str, ri: &str, d: &str) -> FlickMap {
    FlickMap {
        center: t(c),
        left: t(l),
        up: t(u),
        right: t(ri),
        down: t(d),
    }
}

/// Default Japanese 12-key Gboard-style layout:
/// - `☆123` is full 1-cell width (0.20) with `long_press = OpenEmoji` (no split emoji key!).
/// - `🌐` is full 1-cell width (0.20) at bottom-left (`x=0.00, y=0.75, w=0.20, h=0.25`),
///   identical in position & shape to the QWERTY layout.
/// - Empty flick directions (`や` left/right, `わ` down, `゛゜小` directions, etc.) stay `None`
///   so users can freely bind custom characters or commands.
pub fn default_12key_layout() -> KeyboardLayoutSpec {
    let cw = 0.20f32;
    let rh = 0.25f32;
    let k = |id: &str, col: usize, row: usize, label: &str, role: KeyRole, tap: KeyAction, lp: Option<KeyAction>, flick: Option<FlickMap>| {
        KeySpec {
            id: id.to_string(),
            label: label.to_string(),
            sub_label: None,
            rect: KeyRect::new(col as f32 * cw, row as f32 * rh, cw, rh),
            role,
            tap,
            long_press: lp,
            flick,
        }
    };

    let keys = vec![
        // Row 0
        k("undo", 0, 0, "↶", KeyRole::Function, KeyAction::Undo, None, None),
        k("a", 1, 0, "あ", KeyRole::Character, KeyAction::Text("あ".into()), None, Some(flick_5("あ", "い", "う", "え", "お"))),
        k("ka", 2, 0, "か", KeyRole::Character, KeyAction::Text("か".into()), None, Some(flick_5("か", "き", "く", "け", "こ"))),
        k("sa", 3, 0, "さ", KeyRole::Character, KeyAction::Text("さ".into()), None, Some(flick_5("さ", "し", "す", "せ", "そ"))),
        k(
            "backspace",
            4,
            0,
            "⌫",
            KeyRole::Function,
            KeyAction::Backspace,
            Some(KeyAction::CustomCommand("delete_word".into())),
            Some(FlickMap {
                center: Some(KeyAction::Backspace),
                left: Some(KeyAction::CustomCommand("delete_word".into())),
                ..Default::default()
            }),
        ),
        // Row 1
        KeySpec {
            id: "left".to_string(),
            label: "←".to_string(),
            sub_label: Some("↑↓".to_string()),
            rect: KeyRect::new(0.0, rh, cw, rh),
            role: KeyRole::Function,
            tap: KeyAction::CursorLeft,
            long_press: None,
            flick: Some(FlickMap {
                center: Some(KeyAction::CursorLeft),
                left: Some(KeyAction::CursorLeft),
                up: Some(KeyAction::CursorUp),
                right: Some(KeyAction::CursorRight),
                down: Some(KeyAction::CursorDown),
            }),
        },
        k("ta", 1, 1, "た", KeyRole::Character, KeyAction::Text("た".into()), None, Some(flick_5("た", "ち", "つ", "て", "と"))),
        k("na", 2, 1, "な", KeyRole::Character, KeyAction::Text("な".into()), None, Some(flick_5("な", "に", "ぬ", "ね", "の"))),
        k("ha", 3, 1, "は", KeyRole::Character, KeyAction::Text("は".into()), None, Some(flick_5("は", "ひ", "ふ", "へ", "ほ"))),
        KeySpec {
            id: "right".to_string(),
            label: "→".to_string(),
            sub_label: Some("↑↓".to_string()),
            rect: KeyRect::new(4.0 * cw, rh, cw, rh),
            role: KeyRole::Function,
            tap: KeyAction::CursorRight,
            long_press: None,
            flick: Some(FlickMap {
                center: Some(KeyAction::CursorRight),
                left: Some(KeyAction::CursorLeft),
                up: Some(KeyAction::CursorUp),
                right: Some(KeyAction::CursorRight),
                down: Some(KeyAction::CursorDown),
            }),
        },
        // Row 2: ☆123 is full 1-cell width (long-press opens Emoji panel!)
        k(
            "symbols",
            0,
            2,
            "☆123",
            KeyRole::Symbols,
            KeyAction::OpenSymbols,
            Some(KeyAction::OpenEmoji),
            Some(FlickMap {
                center: Some(KeyAction::OpenSymbols),
                up: Some(KeyAction::OpenEmoji),
                left: None,
                right: None,
                down: None,
            }),
        ),
        k("ma", 1, 2, "ま", KeyRole::Character, KeyAction::Text("ま".into()), None, Some(flick_5("ま", "み", "む", "め", "も"))),
        // や: default left/right are （ and ） (still user-customizable in flick slot editor).
        k(
            "ya",
            2,
            2,
            "や",
            KeyRole::Character,
            KeyAction::Text("や".into()),
            None,
            Some(FlickMap {
                center: t("や"),
                left: t("（"),
                up: t("ゆ"),
                right: t("）"),
                down: t("よ"),
            }),
        ),
        k("ra", 3, 2, "ら", KeyRole::Character, KeyAction::Text("ら".into()), None, Some(flick_5("ら", "り", "る", "れ", "ろ"))),
        k("space", 4, 2, "空白", KeyRole::Space, KeyAction::Space, None, None),
        // Row 3: あa locked to (0.00, 0.75, 0.20, 0.25)
        k(
            "globe",
            0,
            3,
            "あa",
            KeyRole::Globe,
            KeyAction::GlobeSwitch,
            Some(KeyAction::CustomCommand("switch_qwerty".into())),
            None,
        ),
        k(
            "modifier",
            1,
            3,
            "゛゜小",
            KeyRole::Function,
            KeyAction::ModifierCycle,
            None,
            Some(FlickMap {
                center: Some(KeyAction::ModifierCycle),
                left: None,
                up: None,
                right: None,
                down: None,
            }),
        ),
        // わ: down is empty for user custom bindings!
        k(
            "wa",
            2,
            3,
            "わ",
            KeyRole::Character,
            KeyAction::Text("わ".into()),
            None,
            Some(FlickMap {
                center: t("わ"),
                left: t("を"),
                up: t("ん"),
                right: t("ー"),
                down: None,
            }),
        ),
        k("punct", 3, 3, "、。?!", KeyRole::Character, KeyAction::Text("、".into()), None, Some(flick_5("、", "。", "？", "！", "…"))),
        k("enter", 4, 3, "⏎", KeyRole::PrimaryAction, KeyAction::Enter, None, None),
    ];

    KeyboardLayoutSpec {
        id: "default_12key".to_string(),
        name: "日本語 12キー (寅姫)".to_string(),
        kind: KeyboardKind::TwelveKey,
        keys,
    }
}

/// Default seamless JP/EN QWERTY layout (glide-enabled, hot-swappable JSON).
/// - `🌐` is locked to the EXACT same rectangle `(0.00, 0.75, 0.20, 0.25)` as 12-key!
/// - `⏎` is locked to the EXACT same rectangle `(0.80, 0.75, 0.20, 0.25)` as 12-key!
/// - `?123` long-press opens Emoji panel consistently.
pub fn default_qwerty_layout() -> KeyboardLayoutSpec {
    let mut keys = Vec::new();
    let rh = 0.25f32;

    // Row 0: Q..P (10 keys, width 0.10) with long-press digits 1..0
    let row0 = [
        ("q", "1"), ("w", "2"), ("e", "3"), ("r", "4"), ("t", "5"),
        ("y", "6"), ("u", "7"), ("i", "8"), ("o", "9"), ("p", "0"),
    ];
    for (i, (ch, digit)) in row0.iter().enumerate() {
        keys.push(KeySpec {
            id: (*ch).to_string(),
            label: (*ch).to_string(),
            sub_label: Some((*digit).to_string()),
            rect: KeyRect::new(i as f32 * 0.10, 0.0, 0.10, rh),
            role: KeyRole::Character,
            tap: r(ch),
            long_press: t(digit),
            flick: None,
        });
    }

    // Row 1: A..L (9 keys centered with 0.05 margin) with JIS shifted 1..9 symbols
    let row1 = [
        ("a", "!"), ("s", "\""), ("d", "#"), ("f", "$"), ("g", "%"),
        ("h", "&"), ("j", "'"), ("k", "("), ("l", ")"),
    ];
    for (i, (ch, sym)) in row1.iter().enumerate() {
        keys.push(KeySpec {
            id: (*ch).to_string(),
            label: (*ch).to_string(),
            sub_label: Some((*sym).to_string()),
            rect: KeyRect::new(0.05 + i as f32 * 0.10, rh, 0.10, rh),
            role: KeyRole::Character,
            tap: r(ch),
            long_press: t(sym),
            flick: None,
        });
    }

    // Row 2: [⇧ 0.15] [z..m 0.10*7] [⌫ 0.15]
    keys.push(KeySpec {
        id: "shift".to_string(),
        label: "⇧".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.0, rh * 2.0, 0.15, rh),
        role: KeyRole::Function,
        tap: KeyAction::Shift,
        long_press: None,
        flick: None,
    });
    let row2 = [
        ("z", "-"), ("x", "@"), ("c", "["), ("v", "]"), ("b", ";"),
        ("n", ":"), ("m", "/"),
    ];
    for (i, (ch, sym)) in row2.iter().enumerate() {
        keys.push(KeySpec {
            id: (*ch).to_string(),
            label: (*ch).to_string(),
            sub_label: Some((*sym).to_string()),
            rect: KeyRect::new(0.15 + i as f32 * 0.10, rh * 2.0, 0.10, rh),
            role: KeyRole::Character,
            tap: r(ch),
            long_press: t(sym),
            flick: None,
        });
    }
    keys.push(KeySpec {
        id: "backspace".to_string(),
        label: "⌫".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.85, rh * 2.0, 0.15, rh),
        role: KeyRole::Function,
        tap: KeyAction::Backspace,
        long_press: Some(KeyAction::CustomCommand("delete_word".into())),
        flick: None,
    });

    // Row 3: [あa 0.20 LOCKED] [?123 0.12] [, 0.10] [空白 0.28] [. 0.10] [⏎ 0.20 LOCKED]
    keys.push(KeySpec {
        id: "globe".to_string(),
        label: "あa".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.0, rh * 3.0, 0.20, rh),
        role: KeyRole::Globe,
        tap: KeyAction::GlobeSwitch,
        long_press: Some(KeyAction::CustomCommand("switch_12key".into())),
        flick: None,
    });
    keys.push(KeySpec {
        id: "symbols".to_string(),
        label: "?123".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.20, rh * 3.0, 0.12, rh),
        role: KeyRole::Symbols,
        tap: KeyAction::OpenSymbols,
        long_press: Some(KeyAction::OpenEmoji),
        flick: None,
    });
    keys.push(KeySpec {
        id: "comma".to_string(),
        label: "、,".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.32, rh * 3.0, 0.10, rh),
        role: KeyRole::Character,
        tap: KeyAction::Text("、".into()),
        long_press: t(","),
        flick: None,
    });
    keys.push(KeySpec {
        id: "space".to_string(),
        label: "日本語 / EN".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.42, rh * 3.0, 0.28, rh),
        role: KeyRole::Space,
        tap: KeyAction::Space,
        long_press: None,
        flick: None,
    });
    keys.push(KeySpec {
        id: "period".to_string(),
        label: "。.".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.70, rh * 3.0, 0.10, rh),
        role: KeyRole::Character,
        tap: KeyAction::Text("。".into()),
        long_press: t("."),
        flick: None,
    });
    keys.push(KeySpec {
        id: "enter".to_string(),
        label: "⏎".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.80, rh * 3.0, 0.20, rh),
        role: KeyRole::PrimaryAction,
        tap: KeyAction::Enter,
        long_press: None,
        flick: None,
    });

    KeyboardLayoutSpec {
        id: "default_qwerty".to_string(),
        name: "日英シームレス QWERTY (寅姫)".to_string(),
        kind: KeyboardKind::QwertySeamless,
        keys,
    }
}

/// Alternate compact QWERTY preset keeping `あa` & `⏎` locked at 0.20 width with wider space bar.
pub fn compact_qwerty_layout() -> KeyboardLayoutSpec {
    let mut layout = default_qwerty_layout();
    layout.id = "compact_qwerty".to_string();
    layout.name = "QWERTY ワイドスペース".to_string();
    layout.keys.retain(|k| k.id != "comma" && k.id != "period" && k.id != "space" && k.id != "symbols");
    let rh = 0.25f32;
    layout.keys.push(KeySpec {
        id: "symbols".to_string(),
        label: "?123".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.20, rh * 3.0, 0.14, rh),
        role: KeyRole::Symbols,
        tap: KeyAction::OpenSymbols,
        long_press: Some(KeyAction::OpenEmoji),
        flick: None,
    });
    layout.keys.push(KeySpec {
        id: "space".to_string(),
        label: "日本語 / EN".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.34, rh * 3.0, 0.34, rh),
        role: KeyRole::Space,
        tap: KeyAction::Space,
        long_press: None,
        flick: None,
    });
    layout.keys.push(KeySpec {
        id: "punct".to_string(),
        label: "、。,.?!".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.68, rh * 3.0, 0.12, rh),
        role: KeyRole::Character,
        tap: KeyAction::Text("、".into()),
        long_press: t("。"),
        flick: Some(FlickMap {
            center: t("、"),
            left: t("。"),
            up: t("？"),
            right: t("！"),
            down: t("."),
        }),
    });
    layout
}

fn push_qwerty_locked_row3(keys: &mut Vec<KeySpec>, rh: f32) {
    keys.push(KeySpec {
        id: "globe".to_string(),
        label: "あa".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.0, rh * 3.0, 0.20, rh),
        role: KeyRole::Globe,
        tap: KeyAction::GlobeSwitch,
        long_press: Some(KeyAction::CustomCommand("switch_12key".into())),
        flick: None,
    });
    keys.push(KeySpec {
        id: "symbols".to_string(),
        label: "?123".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.20, rh * 3.0, 0.12, rh),
        role: KeyRole::Symbols,
        tap: KeyAction::OpenSymbols,
        long_press: Some(KeyAction::OpenEmoji),
        flick: None,
    });
    keys.push(KeySpec {
        id: "comma".to_string(),
        label: "、,".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.32, rh * 3.0, 0.10, rh),
        role: KeyRole::Character,
        tap: KeyAction::Text("、".into()),
        long_press: t(","),
        flick: None,
    });
    keys.push(KeySpec {
        id: "space".to_string(),
        label: "日本語 / EN".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.42, rh * 3.0, 0.28, rh),
        role: KeyRole::Space,
        tap: KeyAction::Space,
        long_press: None,
        flick: None,
    });
    keys.push(KeySpec {
        id: "period".to_string(),
        label: "。.".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.70, rh * 3.0, 0.10, rh),
        role: KeyRole::Character,
        tap: KeyAction::Text("。".into()),
        long_press: t("."),
        flick: None,
    });
    keys.push(KeySpec {
        id: "enter".to_string(),
        label: "⏎".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.80, rh * 3.0, 0.20, rh),
        role: KeyRole::PrimaryAction,
        tap: KeyAction::Enter,
        long_press: None,
        flick: None,
    });
}

/// PC JIS full QWERTY preset exposing `@ [ ; : ] / \` directly on the main keyboard
/// while keeping `あa` and `⏎` locked identically to 12-key.
pub fn pc_jis_qwerty_layout() -> KeyboardLayoutSpec {
    let mut keys = Vec::new();
    let rh = 0.25f32;
    let w12 = 1.0f32 / 12.0f32;

    // Row 0: Q..P + @ + [
    let row0_alpha = [
        ("q", "1"), ("w", "2"), ("e", "3"), ("r", "4"), ("t", "5"),
        ("y", "6"), ("u", "7"), ("i", "8"), ("o", "9"), ("p", "0"),
    ];
    for (i, (ch, digit)) in row0_alpha.iter().enumerate() {
        keys.push(KeySpec {
            id: (*ch).to_string(),
            label: (*ch).to_string(),
            sub_label: Some((*digit).to_string()),
            rect: KeyRect::new(i as f32 * w12, 0.0, w12, rh),
            role: KeyRole::Character,
            tap: r(ch),
            long_press: t(digit),
            flick: None,
        });
    }
    let row0_syms = [("at", "@", "`"), ("lbracket", "[", "{")];
    for (j, (id, sym, sub)) in row0_syms.iter().enumerate() {
        keys.push(KeySpec {
            id: (*id).to_string(),
            label: (*sym).to_string(),
            sub_label: Some((*sub).to_string()),
            rect: KeyRect::new((10 + j) as f32 * w12, 0.0, w12, rh),
            role: KeyRole::Character,
            tap: KeyAction::Text((*sym).into()),
            long_press: t(sub),
            flick: None,
        });
    }

    // Row 1: A..L + ; + : + ]
    let row1_alpha = [
        ("a", "!"), ("s", "\""), ("d", "#"), ("f", "$"), ("g", "%"),
        ("h", "&"), ("j", "'"), ("k", "("), ("l", ")"),
    ];
    for (i, (ch, sym)) in row1_alpha.iter().enumerate() {
        keys.push(KeySpec {
            id: (*ch).to_string(),
            label: (*ch).to_string(),
            sub_label: Some((*sym).to_string()),
            rect: KeyRect::new(i as f32 * w12, rh, w12, rh),
            role: KeyRole::Character,
            tap: r(ch),
            long_press: t(sym),
            flick: None,
        });
    }
    let row1_syms = [("semicolon", ";", "+"), ("colon", ":", "*"), ("rbracket", "]", "}")];
    for (j, (id, sym, sub)) in row1_syms.iter().enumerate() {
        keys.push(KeySpec {
            id: (*id).to_string(),
            label: (*sym).to_string(),
            sub_label: Some((*sub).to_string()),
            rect: KeyRect::new((9 + j) as f32 * w12, rh, w12, rh),
            role: KeyRole::Character,
            tap: KeyAction::Text((*sym).into()),
            long_press: t(sub),
            flick: None,
        });
    }

    // Row 2: [⇧ 0.12] + Z..M + / + \ (9 keys, w = 0.76 / 9) + [⌫ 0.12]
    keys.push(KeySpec {
        id: "shift".to_string(),
        label: "⇧".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.0, rh * 2.0, 0.12, rh),
        role: KeyRole::Function,
        tap: KeyAction::Shift,
        long_press: None,
        flick: None,
    });
    let w9 = 0.76f32 / 9.0f32;
    let row2_alpha = [
        ("z", "-"), ("x", "^"), ("c", "¥"), ("v", "="), ("b", "~"),
        ("n", "|"), ("m", "・"),
    ];
    for (i, (ch, sym)) in row2_alpha.iter().enumerate() {
        keys.push(KeySpec {
            id: (*ch).to_string(),
            label: (*ch).to_string(),
            sub_label: Some((*sym).to_string()),
            rect: KeyRect::new(0.12 + i as f32 * w9, rh * 2.0, w9, rh),
            role: KeyRole::Character,
            tap: r(ch),
            long_press: t(sym),
            flick: None,
        });
    }
    let row2_syms = [("slash", "/", "?"), ("backslash", "\\", "_")];
    for (j, (id, sym, sub)) in row2_syms.iter().enumerate() {
        keys.push(KeySpec {
            id: (*id).to_string(),
            label: (*sym).to_string(),
            sub_label: Some((*sub).to_string()),
            rect: KeyRect::new(0.12 + (7 + j) as f32 * w9, rh * 2.0, w9, rh),
            role: KeyRole::Character,
            tap: KeyAction::Text((*sym).into()),
            long_press: t(sub),
            flick: None,
        });
    }
    keys.push(KeySpec {
        id: "backspace".to_string(),
        label: "⌫".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.88, rh * 2.0, 0.12, rh),
        role: KeyRole::Function,
        tap: KeyAction::Backspace,
        long_press: Some(KeyAction::CustomCommand("delete_word".into())),
        flick: None,
    });

    push_qwerty_locked_row3(&mut keys, rh);

    KeyboardLayoutSpec {
        id: "pc_jis_qwerty".to_string(),
        name: "PC JIS フル配列 (寅姫)".to_string(),
        kind: KeyboardKind::QwertySeamless,
        keys,
    }
}

/// PC US ANSI full QWERTY preset exposing `[ ] ; ' \ - /` directly on the main keyboard
/// while keeping `あa` and `⏎` locked identically to 12-key.
pub fn pc_us_qwerty_layout() -> KeyboardLayoutSpec {
    let mut keys = Vec::new();
    let rh = 0.25f32;
    let w12 = 1.0f32 / 12.0f32;

    // Row 0: Q..P + [ + ]
    let row0_alpha = [
        ("q", "1"), ("w", "2"), ("e", "3"), ("r", "4"), ("t", "5"),
        ("y", "6"), ("u", "7"), ("i", "8"), ("o", "9"), ("p", "0"),
    ];
    for (i, (ch, digit)) in row0_alpha.iter().enumerate() {
        keys.push(KeySpec {
            id: (*ch).to_string(),
            label: (*ch).to_string(),
            sub_label: Some((*digit).to_string()),
            rect: KeyRect::new(i as f32 * w12, 0.0, w12, rh),
            role: KeyRole::Character,
            tap: r(ch),
            long_press: t(digit),
            flick: None,
        });
    }
    let row0_syms = [("lbracket", "[", "{"), ("rbracket", "]", "}")];
    for (j, (id, sym, sub)) in row0_syms.iter().enumerate() {
        keys.push(KeySpec {
            id: (*id).to_string(),
            label: (*sym).to_string(),
            sub_label: Some((*sub).to_string()),
            rect: KeyRect::new((10 + j) as f32 * w12, 0.0, w12, rh),
            role: KeyRole::Character,
            tap: KeyAction::Text((*sym).into()),
            long_press: t(sub),
            flick: None,
        });
    }

    // Row 1: A..L + ; + ' + \
    let row1_alpha = [
        ("a", "@"), ("s", "#"), ("d", "$"), ("f", "%"), ("g", "^"),
        ("h", "&"), ("j", "*"), ("k", "("), ("l", ")"),
    ];
    for (i, (ch, sym)) in row1_alpha.iter().enumerate() {
        keys.push(KeySpec {
            id: (*ch).to_string(),
            label: (*ch).to_string(),
            sub_label: Some((*sym).to_string()),
            rect: KeyRect::new(i as f32 * w12, rh, w12, rh),
            role: KeyRole::Character,
            tap: r(ch),
            long_press: t(sym),
            flick: None,
        });
    }
    let row1_syms = [("semicolon", ";", ":"), ("apostrophe", "'", "\""), ("backslash", "\\", "|")];
    for (j, (id, sym, sub)) in row1_syms.iter().enumerate() {
        keys.push(KeySpec {
            id: (*id).to_string(),
            label: (*sym).to_string(),
            sub_label: Some((*sub).to_string()),
            rect: KeyRect::new((9 + j) as f32 * w12, rh, w12, rh),
            role: KeyRole::Character,
            tap: KeyAction::Text((*sym).into()),
            long_press: t(sub),
            flick: None,
        });
    }

    // Row 2: [⇧ 0.12] + Z..M + - + / (9 keys, w = 0.76 / 9) + [⌫ 0.12]
    keys.push(KeySpec {
        id: "shift".to_string(),
        label: "⇧".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.0, rh * 2.0, 0.12, rh),
        role: KeyRole::Function,
        tap: KeyAction::Shift,
        long_press: None,
        flick: None,
    });
    let w9 = 0.76f32 / 9.0f32;
    let row2_alpha = [
        ("z", "!"), ("x", "`"), ("c", "~"), ("v", "="), ("b", "+"),
        ("n", "<"), ("m", ">"),
    ];
    for (i, (ch, sym)) in row2_alpha.iter().enumerate() {
        keys.push(KeySpec {
            id: (*ch).to_string(),
            label: (*ch).to_string(),
            sub_label: Some((*sym).to_string()),
            rect: KeyRect::new(0.12 + i as f32 * w9, rh * 2.0, w9, rh),
            role: KeyRole::Character,
            tap: r(ch),
            long_press: t(sym),
            flick: None,
        });
    }
    let row2_syms = [("minus", "-", "_"), ("slash", "/", "?")];
    for (j, (id, sym, sub)) in row2_syms.iter().enumerate() {
        keys.push(KeySpec {
            id: (*id).to_string(),
            label: (*sym).to_string(),
            sub_label: Some((*sub).to_string()),
            rect: KeyRect::new(0.12 + (7 + j) as f32 * w9, rh * 2.0, w9, rh),
            role: KeyRole::Character,
            tap: KeyAction::Text((*sym).into()),
            long_press: t(sub),
            flick: None,
        });
    }
    keys.push(KeySpec {
        id: "backspace".to_string(),
        label: "⌫".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.88, rh * 2.0, 0.12, rh),
        role: KeyRole::Function,
        tap: KeyAction::Backspace,
        long_press: Some(KeyAction::CustomCommand("delete_word".into())),
        flick: None,
    });

    push_qwerty_locked_row3(&mut keys, rh);

    KeyboardLayoutSpec {
        id: "pc_us_qwerty".to_string(),
        name: "PC US フル配列 (寅姫)".to_string(),
        kind: KeyboardKind::QwertySeamless,
        keys,
    }
}

/// Gboard-style 12-key English flick layout sharing identical locked bottom-left `あa` & `⏎` rects.
pub fn default_12key_en_layout() -> KeyboardLayoutSpec {
    let cw = 0.20f32;
    let rh = 0.25f32;
    let k = |id: &str, col: usize, row: usize, label: &str, sub: Option<&str>, role: KeyRole, tap: KeyAction, lp: Option<KeyAction>, flick: Option<FlickMap>| {
        KeySpec {
            id: id.to_string(),
            label: label.to_string(),
            sub_label: sub.map(|s| s.to_string()),
            rect: KeyRect::new(col as f32 * cw, row as f32 * rh, cw, rh),
            role,
            tap,
            long_press: lp,
            flick,
        }
    };
    let fm_opt = |c: &str, l: Option<&str>, u: Option<&str>, ri: Option<&str>, d: Option<&str>| FlickMap {
        center: t(c),
        left: l.and_then(t),
        up: u.and_then(t),
        right: ri.and_then(t),
        down: d.and_then(t),
    };

    let keys = vec![
        // Row 0
        k("undo", 0, 0, "↶", None, KeyRole::Function, KeyAction::Undo, None, None),
        k("sym_en", 1, 0, "@#/", Some("1"), KeyRole::Character, KeyAction::Text("@".into()), None, Some(fm_opt("@", Some("#"), Some("/"), Some("_"), Some("1")))),
        k("abc", 2, 0, "ABC", Some("2"), KeyRole::Character, KeyAction::Text("a".into()), None, Some(fm_opt("a", Some("b"), Some("c"), None, Some("2")))),
        k("def", 3, 0, "DEF", Some("3"), KeyRole::Character, KeyAction::Text("d".into()), None, Some(fm_opt("d", Some("e"), Some("f"), None, Some("3")))),
        k(
            "backspace",
            4,
            0,
            "⌫",
            None,
            KeyRole::Function,
            KeyAction::Backspace,
            Some(KeyAction::CustomCommand("delete_word".into())),
            Some(FlickMap {
                center: Some(KeyAction::Backspace),
                left: Some(KeyAction::CustomCommand("delete_word".into())),
                ..Default::default()
            }),
        ),
        // Row 1
        KeySpec {
            id: "left".to_string(),
            label: "←".to_string(),
            sub_label: Some("↑↓".to_string()),
            rect: KeyRect::new(0.0, rh, cw, rh),
            role: KeyRole::Function,
            tap: KeyAction::CursorLeft,
            long_press: None,
            flick: Some(FlickMap {
                center: Some(KeyAction::CursorLeft),
                left: Some(KeyAction::CursorLeft),
                up: Some(KeyAction::CursorUp),
                right: Some(KeyAction::CursorRight),
                down: Some(KeyAction::CursorDown),
            }),
        },
        k("ghi", 1, 1, "GHI", Some("4"), KeyRole::Character, KeyAction::Text("g".into()), None, Some(fm_opt("g", Some("h"), Some("i"), None, Some("4")))),
        k("jkl", 2, 1, "JKL", Some("5"), KeyRole::Character, KeyAction::Text("j".into()), None, Some(fm_opt("j", Some("k"), Some("l"), None, Some("5")))),
        k("mno", 3, 1, "MNO", Some("6"), KeyRole::Character, KeyAction::Text("m".into()), None, Some(fm_opt("m", Some("n"), Some("o"), None, Some("6")))),
        KeySpec {
            id: "right".to_string(),
            label: "→".to_string(),
            sub_label: Some("↑↓".to_string()),
            rect: KeyRect::new(4.0 * cw, rh, cw, rh),
            role: KeyRole::Function,
            tap: KeyAction::CursorRight,
            long_press: None,
            flick: Some(FlickMap {
                center: Some(KeyAction::CursorRight),
                left: Some(KeyAction::CursorLeft),
                up: Some(KeyAction::CursorUp),
                right: Some(KeyAction::CursorRight),
                down: Some(KeyAction::CursorDown),
            }),
        },
        // Row 2
        k(
            "symbols",
            0,
            2,
            "☆123",
            None,
            KeyRole::Symbols,
            KeyAction::OpenSymbols,
            Some(KeyAction::OpenEmoji),
            Some(FlickMap {
                center: Some(KeyAction::OpenSymbols),
                up: Some(KeyAction::OpenEmoji),
                ..Default::default()
            }),
        ),
        k("pqrs", 1, 2, "PQRS", Some("7"), KeyRole::Character, KeyAction::Text("p".into()), None, Some(fm_opt("p", Some("q"), Some("r"), Some("s"), Some("7")))),
        k("tuv", 2, 2, "TUV", Some("8"), KeyRole::Character, KeyAction::Text("t".into()), None, Some(fm_opt("t", Some("u"), Some("v"), None, Some("8")))),
        k("wxyz", 3, 2, "WXYZ", Some("9"), KeyRole::Character, KeyAction::Text("w".into()), None, Some(fm_opt("w", Some("x"), Some("y"), Some("z"), Some("9")))),
        k("space", 4, 2, "空白", None, KeyRole::Space, KeyAction::Space, None, None),
        // Row 3: あa locked identically at (0.00, 0.75, 0.20, 0.25)
        k(
            "globe",
            0,
            3,
            "あa",
            None,
            KeyRole::Globe,
            KeyAction::GlobeSwitch,
            Some(KeyAction::CustomCommand("switch_qwerty".into())),
            None,
        ),
        k("case", 1, 3, "a/A", None, KeyRole::Function, KeyAction::CustomCommand("case_toggle".into()), None, None),
        k("quote", 2, 3, "'\"", Some("0"), KeyRole::Character, KeyAction::Text("'".into()), None, Some(fm_opt("'", Some("\""), Some(":"), Some(";"), Some("0")))),
        k("punct_en", 3, 3, ".,?!", Some("-"), KeyRole::Character, KeyAction::Text(".".into()), None, Some(fm_opt(".", Some(","), Some("?"), Some("!"), Some("-")))),
        k("enter", 4, 3, "⏎", None, KeyRole::PrimaryAction, KeyAction::Enter, None, None),
    ];

    KeyboardLayoutSpec {
        id: "default_12key_en".to_string(),
        name: "英語 12キー (寅姫)".to_string(),
        kind: KeyboardKind::TwelveKey,
        keys,
    }
}
