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
        k("left", 0, 1, "←", KeyRole::Function, KeyAction::CursorLeft, None, None),
        k("ta", 1, 1, "た", KeyRole::Character, KeyAction::Text("た".into()), None, Some(flick_5("た", "ち", "つ", "て", "と"))),
        k("na", 2, 1, "な", KeyRole::Character, KeyAction::Text("な".into()), None, Some(flick_5("な", "に", "ぬ", "ね", "の"))),
        k("ha", 3, 1, "は", KeyRole::Character, KeyAction::Text("は".into()), None, Some(flick_5("は", "ひ", "ふ", "へ", "ほ"))),
        k("right", 4, 1, "→", KeyRole::Function, KeyAction::CursorRight, None, None),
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
        // や: left/right are intentionally empty for user custom bindings!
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
                left: None,
                up: t("ゆ"),
                right: None,
                down: t("よ"),
            }),
        ),
        k("ra", 3, 2, "ら", KeyRole::Character, KeyAction::Text("ら".into()), None, Some(flick_5("ら", "り", "る", "れ", "ろ"))),
        k("space", 4, 2, "空白", KeyRole::Space, KeyAction::Space, None, None),
        // Row 3: 🌐 locked to (0.00, 0.75, 0.20, 0.25)
        k(
            "globe",
            0,
            3,
            "🌐",
            KeyRole::Globe,
            KeyAction::GlobeSwitch,
            Some(KeyAction::CustomCommand("ime_picker".into())),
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

    // Row 1: A..L (9 keys centered with 0.05 margin)
    let row1 = ["a", "s", "d", "f", "g", "h", "j", "k", "l"];
    for (i, ch) in row1.iter().enumerate() {
        keys.push(KeySpec {
            id: (*ch).to_string(),
            label: (*ch).to_string(),
            sub_label: None,
            rect: KeyRect::new(0.05 + i as f32 * 0.10, rh, 0.10, rh),
            role: KeyRole::Character,
            tap: r(ch),
            long_press: None,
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
    let row2 = ["z", "x", "c", "v", "b", "n", "m"];
    for (i, ch) in row2.iter().enumerate() {
        keys.push(KeySpec {
            id: (*ch).to_string(),
            label: (*ch).to_string(),
            sub_label: None,
            rect: KeyRect::new(0.15 + i as f32 * 0.10, rh * 2.0, 0.10, rh),
            role: KeyRole::Character,
            tap: r(ch),
            long_press: None,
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

    // Row 3: [🌐 0.20 LOCKED] [?123 0.12] [, 0.10] [空白 0.28] [. 0.10] [⏎ 0.20 LOCKED]
    keys.push(KeySpec {
        id: "globe".to_string(),
        label: "🌐".to_string(),
        sub_label: None,
        rect: KeyRect::new(0.0, rh * 3.0, 0.20, rh),
        role: KeyRole::Globe,
        tap: KeyAction::GlobeSwitch,
        long_press: Some(KeyAction::CustomCommand("ime_picker".into())),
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

/// Alternate compact QWERTY preset keeping `🌐` & `⏎` locked at 0.20 width with wider space bar.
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
