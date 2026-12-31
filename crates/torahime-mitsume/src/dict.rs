use std::fs::File;
use std::ops::Range;
use std::path::Path;

use memmap2::Mmap;
use rustc_hash::FxHashMap;

use crate::MitsumeError;

const MAGIC: &[u8; 8] = b"MTSMDICT";
const HEADER_LEN: usize = 64;

enum DictBytes {
    Mapped(Mmap),
    Owned(Vec<u8>),
}

impl std::ops::Deref for DictBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Mapped(m) => m,
            Self::Owned(v) => v,
        }
    }
}

/// Zero-copy mmap reader for Mitsume's `MTSMDICT` (`lexicon.dict`) binary dictionary.
pub struct Dictionary {
    bytes: DictBytes,
    pub reading_count: usize,
    pub entry_count: usize,
    pub surface_count: usize,
    pub max_span: usize,
    reading_offsets: usize,
    entry_starts: usize,
    sudachi_starts: usize,
    entries_at: usize,
    surface_offsets: usize,
    readings_blob: Range<usize>,
    surfaces_blob: Range<usize>,
}

impl Dictionary {
    pub fn open(path: &Path) -> Result<Self, MitsumeError> {
        let file = File::open(path).map_err(|e| MitsumeError::Io {
            path: path.display().to_string(),
            source: e,
        })?;
        // SAFETY: read-only memory map.
        let map = unsafe { Mmap::map(&file) }.map_err(|e| MitsumeError::Io {
            path: path.display().to_string(),
            source: e,
        })?;
        Self::parse(DictBytes::Mapped(map), path)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, MitsumeError> {
        Self::parse(DictBytes::Owned(bytes), Path::new("<memory>"))
    }

    fn parse(bytes: DictBytes, path: &Path) -> Result<Self, MitsumeError> {
        if bytes.len() < HEADER_LEN || &bytes[..8] != MAGIC {
            return Err(MitsumeError::Format(format!(
                "{}: invalid MTSMDICT magic",
                path.display()
            )));
        }
        let field = |i: usize| -> usize {
            u32::from_le_bytes(bytes[8 + 4 * i..12 + 4 * i].try_into().unwrap()) as usize
        };
        let version = field(0);
        if version != 1 && version != 2 {
            return Err(MitsumeError::Format(format!(
                "{}: unsupported MTSMDICT version {version}",
                path.display()
            )));
        }
        let (_top_n, max_span, readings, surfaces, entries) =
            (field(1), field(2), field(3), field(4), field(5));
        let (readings_len, surfaces_len) = (field(6), field(7));
        let mut at = HEADER_LEN;
        let mut sec = |len: usize| {
            let s = at;
            at += len;
            s
        };
        let reading_offsets = sec(4 * (readings + 1));
        let entry_starts = sec(4 * (readings + 1));
        let sudachi_starts = sec(4 * readings);
        let entries_at = sec(8 * entries);
        let surface_offsets = sec(4 * (surfaces + 1));
        let readings_blob_start = sec(readings_len.next_multiple_of(4));
        let surfaces_blob_start = sec(surfaces_len);
        if at > bytes.len() {
            return Err(MitsumeError::Format(format!(
                "{}: truncated MTSMDICT",
                path.display()
            )));
        }
        Ok(Self {
            bytes,
            reading_count: readings,
            entry_count: entries,
            surface_count: surfaces,
            max_span,
            reading_offsets,
            entry_starts,
            sudachi_starts,
            entries_at,
            surface_offsets,
            readings_blob: readings_blob_start..readings_blob_start + readings_len,
            surfaces_blob: surfaces_blob_start..surfaces_blob_start + surfaces_len,
        })
    }

    #[inline]
    fn u32_at(&self, base: usize, idx: usize) -> usize {
        let off = base + idx * 4;
        if off + 4 > self.bytes.len() {
            return 0;
        }
        u32::from_le_bytes(self.bytes[off..off + 4].try_into().unwrap()) as usize
    }

    #[inline]
    fn reading_bytes(&self, i: usize) -> &[u8] {
        let s = self.u32_at(self.reading_offsets, i);
        let e = self.u32_at(self.reading_offsets, i + 1);
        if s <= e && e <= self.readings_blob.len() {
            &self.bytes[self.readings_blob.start + s..self.readings_blob.start + e]
        } else {
            &[]
        }
    }

    #[inline]
    fn surface_str(&self, id: usize) -> Option<&str> {
        if id >= self.surface_count {
            return None;
        }
        let s = self.u32_at(self.surface_offsets, id);
        let e = self.u32_at(self.surface_offsets, id + 1);
        if s <= e && e <= self.surfaces_blob.len() {
            std::str::from_utf8(&self.bytes[self.surfaces_blob.start + s..self.surfaces_blob.start + e]).ok()
        } else {
            None
        }
    }

    pub fn lookup(&self, reading: &str) -> Option<usize> {
        let key = reading.as_bytes();
        let (mut lo, mut hi) = (0usize, self.reading_count);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.reading_bytes(mid).cmp(key) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    /// Returns `(surface, cost)` pairs from Mozc entries for reading index `i`.
    pub fn mozc_entries(&self, i: usize) -> impl Iterator<Item = (&str, i32)> + '_ {
        let start = self.u32_at(self.entry_starts, i);
        let end = self.u32_at(self.sudachi_starts, i);
        self.iter_entries(start, end)
    }

    /// Returns `(surface, cost)` pairs from Sudachi entries for reading index `i`.
    pub fn sudachi_entries(&self, i: usize) -> impl Iterator<Item = (&str, i32)> + '_ {
        let start = self.u32_at(self.sudachi_starts, i);
        let end = self.u32_at(self.entry_starts, i + 1);
        self.iter_entries(start, end)
    }

    fn iter_entries(&self, start: usize, end: usize) -> impl Iterator<Item = (&str, i32)> + '_ {
        let safe_end = end.min(self.entry_count);
        let safe_start = start.min(safe_end);
        (safe_start..safe_end).filter_map(move |idx| {
            let off = self.entries_at + idx * 8;
            if off + 8 > self.bytes.len() {
                return None;
            }
            let id = u32::from_le_bytes(self.bytes[off..off + 4].try_into().unwrap()) as usize;
            let cost = i32::from_le_bytes(self.bytes[off + 4..off + 8].try_into().unwrap());
            Some((self.surface_str(id)?, cost))
        })
    }

    /// Builds a tiny in-memory `MTSMDICT` dictionary (useful for unit tests and zero-asset fallback).
    pub fn build_simple(entries: &[(&str, &[(&str, i32)])]) -> Self {
        let mut sorted: Vec<(&str, &[(&str, i32)])> = entries.to_vec();
        sorted.sort_by_key(|&(r, _)| r.as_bytes());
        let mut surf_map: FxHashMap<&str, u32> = FxHashMap::default();
        let mut surfaces: Vec<&str> = Vec::new();
        let mut readings_blob = Vec::new();
        let mut r_off = Vec::new();
        let mut e_starts = Vec::new();
        let mut s_starts = Vec::new();
        let mut recs: Vec<(u32, i32)> = Vec::new();
        for (reading, list) in sorted {
            r_off.push(readings_blob.len() as u32);
            readings_blob.extend_from_slice(reading.as_bytes());
            e_starts.push(recs.len() as u32);
            for &(surf, cost) in list {
                let id = *surf_map.entry(surf).or_insert_with(|| {
                    surfaces.push(surf);
                    (surfaces.len() - 1) as u32
                });
                recs.push((id, cost));
            }
            s_starts.push(recs.len() as u32);
        }
        r_off.push(readings_blob.len() as u32);
        e_starts.push(recs.len() as u32);
        let mut surf_blob = Vec::new();
        let mut surf_off = Vec::with_capacity(surfaces.len() + 1);
        for s in &surfaces {
            surf_off.push(surf_blob.len() as u32);
            surf_blob.extend_from_slice(s.as_bytes());
        }
        surf_off.push(surf_blob.len() as u32);
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        for f in [
            2u32,
            60,
            16,
            r_off.len().saturating_sub(1) as u32,
            surfaces.len() as u32,
            recs.len() as u32,
            readings_blob.len() as u32,
            surf_blob.len() as u32,
            0,
            0,
            0,
        ] {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.resize(HEADER_LEN, 0);
        for sec in [&r_off, &e_starts, &s_starts] {
            for v in sec {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for (id, cost) in &recs {
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&cost.to_le_bytes());
        }
        for v in &surf_off {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&readings_blob);
        out.resize(out.len().next_multiple_of(4), 0);
        out.extend_from_slice(&surf_blob);
        Self::from_bytes(out).unwrap()
    }
}

/// Built-in minimal Japanese dictionary for instant startup before full `lexicon.dict` is downloaded.
pub fn builtin_fallback_dict() -> Dictionary {
    Dictionary::build_simple(&[
        ("きょう", &[("今日", 1500), ("京", 4200), ("教", 4500), ("強", 4600)]),
        ("あした", &[("明日", 1600)]),
        ("きのう", &[("昨日", 1600)]),
        ("は", &[("は", 800), ("葉", 3800), ("歯", 3900)]),
        ("が", &[("が", 800)]),
        ("を", &[("を", 800)]),
        ("に", &[("に", 800)]),
        ("で", &[("で", 800)]),
        ("の", &[("の", 800), ("野", 4800)]),
        ("と", &[("と", 800), ("戸", 4500)]),
        ("も", &[("も", 800)]),
        ("へ", &[("へ", 800)]),
        ("から", &[("から", 1200), ("空", 3800), ("殻", 4500)]),
        ("まで", &[("まで", 1200)]),
        ("です", &[("です", 1000)]),
        ("ます", &[("ます", 1000), ("枡", 5500)]),
        ("でした", &[("でした", 1100)]),
        ("ました", &[("ました", 1100)]),
        ("いい", &[("いい", 1400), ("良い", 2000), ("飯", 4500)]),
        ("てんき", &[("天気", 1800), ("転機", 3500), ("転記", 4200)]),
        ("いいでんき", &[("いい電気", 4200)]),
        ("でんき", &[("電気", 2000), ("伝記", 4100)]),
        ("こんにちは", &[("こんにちは", 1200), ("今日は", 2800)]),
        ("こんばんは", &[("こんばんは", 1200), ("今晩は", 2600)]),
        ("おはよう", &[("おはよう", 1300)]),
        ("ありがとう", &[("ありがとう", 1200)]),
        ("ございます", &[("ございます", 1200)]),
        ("わたし", &[("私", 1400), ("渡し", 4200)]),
        ("ぼく", &[("僕", 1600)]),
        ("あなた", &[("あなた", 1500), ("貴方", 3200)]),
        ("にほん", &[("日本", 1200), ("二本", 3100)]),
        ("にほんご", &[("日本語", 1300)]),
        ("とうきょう", &[("東京", 1300)]),
        ("きょうと", &[("京都", 1400)]),
        ("おおさか", &[("大阪", 1400)]),
        ("はたらく", &[("働く", 1800)]),
        ("たべる", &[("食べる", 1700)]),
        ("みる", &[("見る", 1800), ("診る", 3500), ("観る", 3400)]),
        ("いく", &[("行く", 1700)]),
        ("くる", &[("来る", 1700)]),
        ("する", &[("する", 1000), ("刷る", 4200), ("擦る", 4300)]),
        ("ある", &[("ある", 1000), ("或る", 3800), ("在る", 3900)]),
        ("いる", &[("いる", 1100), ("居る", 3500), ("要る", 3600)]),
        ("へんかん", &[("変換", 1600), ("返還", 3200), ("辺境", 6000)]),
        ("かなえ", &[("かなえ", 2500), ("香苗", 3800), ("佳苗", 4100), ("叶え", 3000)]),
        ("かなえさん", &[("かなえさん", 2800), ("香苗さん", 3600), ("佳苗さん", 3900)]),
        ("かなえる", &[("叶える", 2000)]),
        ("ゆめ", &[("夢", 1800)]),
        ("いし", &[("石", 2200), ("医師", 2400), ("意思", 2500), ("意志", 2600)]),
        ("かいしゃ", &[("会社", 1600)]),
        ("かいぎ", &[("会議", 1700)]),
        ("じかん", &[("時間", 1500)]),
        ("でんしゃ", &[("電車", 1700)]),
        ("くるま", &[("車", 1700)]),
        ("りんご", &[("りんご", 2200), ("林檎", 2600)]),
        ("みず", &[("水", 1700), ("見ず", 4200)]),
        ("とらひめ", &[("寅姫", 1200)]),
        ("きしゃ", &[("記者", 2100), ("汽車", 2400), ("貴社", 2600), ("帰社", 2800)]),
        ("きかい", &[("機会", 2000), ("機械", 2100), ("奇怪", 3600)]),
        ("せいど", &[("精度", 2100), ("制度", 2200)]),
        ("こうかい", &[("公開", 1900), ("後悔", 2600), ("航海", 3400)]),
        ("かく", &[("書く", 1900), ("描く", 2500), ("欠く", 2900), ("角", 2600)]),
        ("かいた", &[("書いた", 1900), ("描いた", 2500), ("欠いた", 2800)]),
        ("せいさい", &[("精彩", 2400), ("制裁", 2500), ("正妻", 3900)]),
        ("にゅうりょく", &[("入力", 1600)]),
        ("ぶんみゃく", &[("文脈", 2100)]),
        ("れい", &[("例", 2200), ("礼", 2600), ("零", 3000)]),
        ("げんご", &[("言語", 1800)]),
        ("もでる", &[("モデル", 1900)]),
        ("てすと", &[("テスト", 1800)]),
        ("すまほ", &[("スマホ", 1800)]),
        ("ぱそこん", &[("パソコン", 1800)]),
        ("めーる", &[("メール", 1800)]),
        ("あぷり", &[("アプリ", 1800)]),
        ("きーぼーど", &[("キーボード", 1900)]),
        ("ぐらいど", &[("グライド", 2300)]),
        ("ふりっく", &[("フリック", 2200)]),
        ("かんじ", &[("漢字", 1800), ("感じ", 2000), ("幹事", 2600)]),
        ("よみ", &[("読み", 2100)]),
        ("たんご", &[("単語", 1900)]),
        ("じしょ", &[("辞書", 1900)]),
        ("せってい", &[("設定", 1700)]),
        ("もーど", &[("モード", 2000)]),
    ])
}

/// Simple user lexicon TSV (`reading\tsurface[\tcost]`).
#[derive(Default, Clone)]
pub struct UserLexicon {
    entries: FxHashMap<String, Vec<(String, i32)>>,
}

impl UserLexicon {
    pub fn add(&mut self, reading: &str, surface: &str, cost: i32) {
        let list = self.entries.entry(reading.to_string()).or_default();
        if let Some(item) = list.iter_mut().find(|(s, _)| s == surface) {
            item.1 = item.1.min(cost);
        } else {
            list.push((surface.to_string(), cost));
        }
    }

    pub fn lookup(&self, reading: &str) -> &[(String, i32)] {
        self.entries.get(reading).map_or(&[], Vec::as_slice)
    }
}
