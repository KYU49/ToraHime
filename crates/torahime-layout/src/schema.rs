use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyboardKind {
    TwelveKey,
    QwertySeamless,
    SymbolPanel,
    EmojiPanel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlickDirection {
    Center,
    Left,
    Up,
    Right,
    Down,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum KeyAction {
    Text(String),
    Romaji(String),
    Backspace,
    Enter,
    Space,
    Undo,
    CursorLeft,
    CursorRight,
    CursorUp,
    CursorDown,
    Shift,
    ModifierCycle, // ゛゜小
    GlobeSwitch,
    OpenSymbols,
    OpenEmoji,
    CustomCommand(String),
    None,
}

/// 5-direction flick map where empty directions are `None` and freely assignable by the user.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlickMap {
    pub center: Option<KeyAction>,
    pub left: Option<KeyAction>,
    pub up: Option<KeyAction>,
    pub right: Option<KeyAction>,
    pub down: Option<KeyAction>,
}

impl FlickMap {
    pub fn get(&self, dir: FlickDirection) -> Option<&KeyAction> {
        match dir {
            FlickDirection::Center => self.center.as_ref(),
            FlickDirection::Left => self.left.as_ref(),
            FlickDirection::Up => self.up.as_ref(),
            FlickDirection::Right => self.right.as_ref(),
            FlickDirection::Down => self.down.as_ref(),
        }
    }

    pub fn set(&mut self, dir: FlickDirection, action: Option<KeyAction>) {
        match dir {
            FlickDirection::Center => self.center = action,
            FlickDirection::Left => self.left = action,
            FlickDirection::Up => self.up = action,
            FlickDirection::Right => self.right = action,
            FlickDirection::Down => self.down = action,
        }
    }

    pub fn empty_directions(&self) -> Vec<FlickDirection> {
        let mut v = Vec::new();
        for d in [
            FlickDirection::Left,
            FlickDirection::Up,
            FlickDirection::Right,
            FlickDirection::Down,
        ] {
            if self.get(d).is_none() {
                v.push(d);
            }
        }
        v
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyRole {
    Character,
    Function,
    PrimaryAction, // Enter / Commit
    Globe,
    Space,
    Symbols,
}

/// Normalized rectangle in `[0.0, 1.0]` keyboard coordinates (`x, y` top-left).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KeyRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl KeyRect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    #[inline]
    pub fn cx(&self) -> f32 {
        self.x + self.w * 0.5
    }

    #[inline]
    pub fn cy(&self) -> f32 {
        self.y + self.h * 0.5
    }

    #[inline]
    pub fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px < self.x + self.w && py >= self.y && py < self.y + self.h
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeySpec {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub sub_label: Option<String>,
    pub rect: KeyRect,
    pub role: KeyRole,
    pub tap: KeyAction,
    #[serde(default)]
    pub long_press: Option<KeyAction>,
    #[serde(default)]
    pub flick: Option<FlickMap>,
}

/// Declarative, hot-swappable keyboard layout specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyboardLayoutSpec {
    pub id: String,
    pub name: String,
    pub kind: KeyboardKind,
    pub keys: Vec<KeySpec>,
}

impl KeyboardLayoutSpec {
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn find_key(&self, id: &str) -> Option<&KeySpec> {
        self.keys.iter().find(|k| k.id == id)
    }

    pub fn find_key_mut(&mut self, id: &str) -> Option<&mut KeySpec> {
        self.keys.iter_mut().find(|k| k.id == id)
    }

    pub fn globe_rect(&self) -> Option<KeyRect> {
        self.keys.iter().find(|k| k.role == KeyRole::Globe).map(|k| k.rect)
    }

    /// Assigns a custom action to a flick direction (e.g. an empty slot on `や` or `わ` or `゛゜小`).
    pub fn assign_flick_slot(&mut self, key_id: &str, dir: FlickDirection, action: Option<KeyAction>) -> bool {
        let Some(key) = self.find_key_mut(key_id) else {
            return false;
        };
        if key.flick.is_none() {
            key.flick = Some(FlickMap {
                center: Some(key.tap.clone()),
                ..Default::default()
            });
        }
        if let Some(ref mut fm) = key.flick {
            fm.set(dir, action);
        }
        true
    }
}
