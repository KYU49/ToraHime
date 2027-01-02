use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::Mutex;

use memmap2::Mmap;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::inflate::inflate_raw;
use crate::MitsumeError;

const MAGIC: &[u8; 8] = b"MTSMDICT";
const HEADER_LEN: usize = 64;
const BLOCK_CACHE_CAP: usize = 192;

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

struct FlatLayout {
    reading_offsets: usize,
    entry_starts: usize,
    sudachi_starts: usize,
    entries_at: usize,
    surface_offsets: usize,
    readings_blob: Range<usize>,
    surfaces_blob: Range<usize>,
}

struct DecodedBlock {
    readings: Vec<String>,
    entries: Vec<(String, i32)>,
    /// `(mozc_start, sudachi_start, end)` indices into `entries`.
    spans: Vec<(u32, u32, u32)>,
}

struct BlockCache {
    tick: u64,
    slots: Vec<(usize, u64, DecodedBlock)>,
}

impl BlockCache {
    fn new() -> Self {
        Self {
            tick: 0,
            slots: Vec::with_capacity(BLOCK_CACHE_CAP),
        }
    }

    fn get_mut(&mut self, block_idx: usize) -> Option<&mut DecodedBlock> {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        for (bi, stamp, block) in &mut self.slots {
            if *bi == block_idx {
                *stamp = t;
                return Some(block);
            }
        }
        None
    }

    fn insert_and_get(&mut self, block_idx: usize, block: DecodedBlock) -> &DecodedBlock {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if self.slots.len() < BLOCK_CACHE_CAP {
            self.slots.push((block_idx, t, block));
            return &self.slots.last().unwrap().2;
        }
        let mut victim = 0usize;
        let mut oldest = u64::MAX;
        for (i, (_, stamp, _)) in self.slots.iter().enumerate() {
            if *stamp < oldest {
                oldest = *stamp;
                victim = i;
            }
        }
        self.slots[victim] = (block_idx, t, block);
        &self.slots[victim].2
    }
}

struct BlockedV3Layout {
    block_count: usize,
    #[allow(dead_code)]
    block_size: usize,
    key_offsets_at: usize,
    data_offsets_at: usize,
    keys_blob: Range<usize>,
    blocks_offset: usize,
    blocks_len: usize,
    cache: Mutex<BlockCache>,
}

enum DictInner {
    Flat(FlatLayout),
    Blocked(BlockedV3Layout),
}

/// Zero-copy mmap reader for Mitsume's `MTSMDICT` dictionary:
/// - v1/v2: flat uncompressed tables (`lexicon.dict`)
/// - v3: front-coded, block-deflated random-access tables (`lexicon_lite.dict`, ~6.6 MiB)
pub struct Dictionary {
    bytes: DictBytes,
    pub reading_count: usize,
    pub entry_count: usize,
    pub surface_count: usize,
    pub max_span: usize,
    inner: DictInner,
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
        match version {
            1 | 2 => {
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
                        "{}: truncated MTSMDICT v{version}",
                        path.display()
                    )));
                }
                Ok(Self {
                    bytes,
                    reading_count: readings,
                    entry_count: entries,
                    surface_count: surfaces,
                    max_span,
                    inner: DictInner::Flat(FlatLayout {
                        reading_offsets,
                        entry_starts,
                        sudachi_starts,
                        entries_at,
                        surface_offsets,
                        readings_blob: readings_blob_start..readings_blob_start + readings_len,
                        surfaces_blob: surfaces_blob_start..surfaces_blob_start + surfaces_len,
                    }),
                })
            }
            3 => {
                let (_top_n, max_span, readings, entries) =
                    (field(1), field(2), field(3), field(4));
                let (block_count, block_size) = (field(5), field(6));
                let (index_offset, index_len) = (field(7), field(8));
                let (blocks_offset, blocks_len) = (field(9), field(10));
                let min_index_hdr = 8usize
                    .checked_mul(block_count.saturating_add(1))
                    .ok_or_else(|| MitsumeError::Format(format!("{}: index overflow", path.display())))?;
                if index_offset
                    .checked_add(index_len)
                    .map_or(true, |end| end > bytes.len())
                    || min_index_hdr > index_len
                    || blocks_offset
                        .checked_add(blocks_len)
                        .map_or(true, |end| end > bytes.len())
                {
                    return Err(MitsumeError::Format(format!(
                        "{}: truncated MTSMDICT v3",
                        path.display()
                    )));
                }
                let key_offsets_at = index_offset;
                let data_offsets_at = index_offset + 4 * (block_count + 1);
                let keys_blob_start = data_offsets_at + 4 * (block_count + 1);
                let keys_blob_end = index_offset + index_len;
                Ok(Self {
                    bytes,
                    reading_count: readings,
                    entry_count: entries,
                    surface_count: 0,
                    max_span,
                    inner: DictInner::Blocked(BlockedV3Layout {
                        block_count,
                        block_size,
                        key_offsets_at,
                        data_offsets_at,
                        keys_blob: keys_blob_start..keys_blob_end,
                        blocks_offset,
                        blocks_len,
                        cache: Mutex::new(BlockCache::new()),
                    }),
                })
            }
            _ => Err(MitsumeError::Format(format!(
                "{}: unsupported MTSMDICT version {version}",
                path.display()
            ))),
        }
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
    fn reading_bytes_flat(&self, flat: &FlatLayout, i: usize) -> &[u8] {
        let s = self.u32_at(flat.reading_offsets, i);
        let e = self.u32_at(flat.reading_offsets, i + 1);
        if s <= e && e <= flat.readings_blob.len() {
            &self.bytes[flat.readings_blob.start + s..flat.readings_blob.start + e]
        } else {
            &[]
        }
    }

    #[inline]
    fn surface_str_flat(&self, flat: &FlatLayout, id: usize) -> Option<&str> {
        if id >= self.surface_count {
            return None;
        }
        let s = self.u32_at(flat.surface_offsets, id);
        let e = self.u32_at(flat.surface_offsets, id + 1);
        if s <= e && e <= flat.surfaces_blob.len() {
            std::str::from_utf8(&self.bytes[flat.surfaces_blob.start + s..flat.surfaces_blob.start + e]).ok()
        } else {
            None
        }
    }

    #[inline]
    fn block_first_key(&self, b: &BlockedV3Layout, bi: usize) -> &[u8] {
        let s = self.u32_at(b.key_offsets_at, bi);
        let e = self.u32_at(b.key_offsets_at, bi + 1);
        if s <= e && e <= b.keys_blob.len() {
            &self.bytes[b.keys_blob.start + s..b.keys_blob.start + e]
        } else {
            &[]
        }
    }

    fn decode_block_v3(&self, b: &BlockedV3Layout, bi: usize) -> Option<DecodedBlock> {
        let s = self.u32_at(b.data_offsets_at, bi);
        let e = self.u32_at(b.data_offsets_at, bi + 1);
        if s > e || e > b.blocks_len {
            return None;
        }
        let raw = inflate_raw(&self.bytes[b.blocks_offset + s..b.blocks_offset + e]).ok()?;
        let mut readings = Vec::with_capacity(b.block_size.min(256));
        let mut entries = Vec::with_capacity(b.block_size.min(256) * 2);
        let mut spans = Vec::with_capacity(b.block_size.min(256));
        let mut prev_r: Vec<u8> = Vec::with_capacity(32);
        let mut p = 0usize;

        while p < raw.len() {
            if p + 2 > raw.len() {
                return None;
            }
            let lcp = raw[p] as usize;
            let suf_len = raw[p + 1] as usize;
            p += 2;
            if lcp > prev_r.len() || p + suf_len + 2 > raw.len() {
                return None;
            }
            prev_r.truncate(lcp);
            prev_r.extend_from_slice(&raw[p..p + suf_len]);
            p += suf_len;
            let r_str = std::str::from_utf8(&prev_r).ok()?.to_string();

            let mozc_cnt = raw[p] as usize;
            let sud_cnt = raw[p + 1] as usize;
            p += 2;

            let m_start = entries.len() as u32;
            for _ in 0..mozc_cnt {
                if p + 1 > raw.len() {
                    return None;
                }
                let slen = raw[p] as usize;
                p += 1;
                if p + slen + 2 > raw.len() {
                    return None;
                }
                let surf = std::str::from_utf8(&raw[p..p + slen]).ok()?.to_string();
                p += slen;
                let cost = i16::from_le_bytes([raw[p], raw[p + 1]]) as i32;
                p += 2;
                entries.push((surf, cost));
            }
            let s_start = entries.len() as u32;
            for _ in 0..sud_cnt {
                if p + 1 > raw.len() {
                    return None;
                }
                let slen = raw[p] as usize;
                p += 1;
                if p + slen + 2 > raw.len() {
                    return None;
                }
                let surf = std::str::from_utf8(&raw[p..p + slen]).ok()?.to_string();
                p += slen;
                let cost = i16::from_le_bytes([raw[p], raw[p + 1]]) as i32;
                p += 2;
                entries.push((surf, cost));
            }
            let end = entries.len() as u32;
            readings.push(r_str);
            spans.push((m_start, s_start, end));
        }

        Some(DecodedBlock {
            readings,
            entries,
            spans,
        })
    }

    /// Unified lookup invoking callbacks for Mozc and Sudachi entries without extra copies.
    /// Works seamlessly for flat v1/v2 and block-compressed v3 dictionaries.
    pub fn visit_entries<FM, FS>(&self, reading: &str, mut on_mozc: FM, mut on_sudachi: FS) -> bool
    where
        FM: FnMut(&str, i32),
        FS: FnMut(&str, i32),
    {
        match &self.inner {
            DictInner::Flat(flat) => {
                let Some(ri) = self.lookup_flat(flat, reading) else {
                    return false;
                };
                let ms = self.u32_at(flat.entry_starts, ri);
                let ss = self.u32_at(flat.sudachi_starts, ri);
                let ee = self.u32_at(flat.entry_starts, ri + 1);
                for (surf, cost) in self.iter_entries_flat(flat, ms, ss) {
                    on_mozc(surf, cost);
                }
                for (surf, cost) in self.iter_entries_flat(flat, ss, ee) {
                    on_sudachi(surf, cost);
                }
                true
            }
            DictInner::Blocked(b) => {
                if b.block_count == 0 {
                    return false;
                }
                let key = reading.as_bytes();
                if key < self.block_first_key(b, 0) {
                    return false;
                }
                // Find the largest block index `bi` such that `first_key(bi) <= key`.
                let (mut lo, mut hi) = (0usize, b.block_count);
                while lo + 1 < hi {
                    let mid = lo + (hi - lo) / 2;
                    if self.block_first_key(b, mid) <= key {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let bi = lo;
                let Ok(mut cache) = b.cache.lock() else {
                    return false;
                };
                let block = if let Some(hit) = cache.get_mut(bi) {
                    &*hit
                } else {
                    let Some(decoded) = self.decode_block_v3(b, bi) else {
                        return false;
                    };
                    cache.insert_and_get(bi, decoded)
                };
                let Ok(ri) = block.readings.binary_search_by(|r| r.as_str().cmp(reading)) else {
                    return false;
                };
                let (m_start, s_start, end) = block.spans[ri];
                for (surf, cost) in &block.entries[m_start as usize..s_start as usize] {
                    on_mozc(surf.as_str(), *cost);
                }
                for (surf, cost) in &block.entries[s_start as usize..end as usize] {
                    on_sudachi(surf.as_str(), *cost);
                }
                true
            }
        }
    }

    fn lookup_flat(&self, flat: &FlatLayout, reading: &str) -> Option<usize> {
        let key = reading.as_bytes();
        let (mut lo, mut hi) = (0usize, self.reading_count);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.reading_bytes_flat(flat, mid).cmp(key) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    pub fn lookup(&self, reading: &str) -> Option<usize> {
        match &self.inner {
            DictInner::Flat(flat) => self.lookup_flat(flat, reading),
            DictInner::Blocked(_) => None,
        }
    }

    /// Returns `(surface, cost)` pairs from Mozc entries for reading index `i` (v1/v2 only).
    pub fn mozc_entries(&self, i: usize) -> impl Iterator<Item = (&str, i32)> + '_ {
        let (flat_opt, start, end) = match &self.inner {
            DictInner::Flat(flat) => (
                Some(flat),
                self.u32_at(flat.entry_starts, i),
                self.u32_at(flat.sudachi_starts, i),
            ),
            DictInner::Blocked(_) => (None, 0, 0),
        };
        let safe_end = end.min(self.entry_count);
        let safe_start = start.min(safe_end);
        (safe_start..safe_end).filter_map(move |idx| {
            let flat = flat_opt?;
            let off = flat.entries_at + idx * 8;
            if off + 8 > self.bytes.len() {
                return None;
            }
            let id = u32::from_le_bytes(self.bytes[off..off + 4].try_into().unwrap()) as usize;
            let cost = i32::from_le_bytes(self.bytes[off + 4..off + 8].try_into().unwrap());
            Some((self.surface_str_flat(flat, id)?, cost))
        })
    }

    /// Returns `(surface, cost)` pairs from Sudachi entries for reading index `i` (v1/v2 only).
    pub fn sudachi_entries(&self, i: usize) -> impl Iterator<Item = (&str, i32)> + '_ {
        let (flat_opt, start, end) = match &self.inner {
            DictInner::Flat(flat) => (
                Some(flat),
                self.u32_at(flat.sudachi_starts, i),
                self.u32_at(flat.entry_starts, i + 1),
            ),
            DictInner::Blocked(_) => (None, 0, 0),
        };
        let safe_end = end.min(self.entry_count);
        let safe_start = start.min(safe_end);
        (safe_start..safe_end).filter_map(move |idx| {
            let flat = flat_opt?;
            let off = flat.entries_at + idx * 8;
            if off + 8 > self.bytes.len() {
                return None;
            }
            let id = u32::from_le_bytes(self.bytes[off..off + 4].try_into().unwrap()) as usize;
            let cost = i32::from_le_bytes(self.bytes[off + 4..off + 8].try_into().unwrap());
            Some((self.surface_str_flat(flat, id)?, cost))
        })
    }

    fn iter_entries_flat<'a>(
        &'a self,
        flat: &'a FlatLayout,
        start: usize,
        end: usize,
    ) -> impl Iterator<Item = (&'a str, i32)> + 'a {
        let safe_end = end.min(self.entry_count);
        let safe_start = start.min(safe_end);
        (safe_start..safe_end).filter_map(move |idx| {
            let off = flat.entries_at + idx * 8;
            if off + 8 > self.bytes.len() {
                return None;
            }
            let id = u32::from_le_bytes(self.bytes[off..off + 4].try_into().unwrap()) as usize;
            let cost = i32::from_le_bytes(self.bytes[off + 4..off + 8].try_into().unwrap());
            Some((self.surface_str_flat(flat, id)?, cost))
        })
    }

    /// Builds a tiny in-memory `MTSMDICT` v2 dictionary (useful for unit tests and zero-asset fallback).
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

#[cfg(test)]
mod v3_tests {
    use super::*;

    fn stored_deflate(payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0x01u8]; // bfinal=1, btype=0
        let len = payload.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    fn encode_block(records: &[(&str, &[(&str, i16)], &[(&str, i16)])]) -> Vec<u8> {
        let mut raw = Vec::new();
        let mut prev = b"".as_slice();
        for &(reading, mozc, sud) in records {
            let rb = reading.as_bytes();
            let lcp = prev
                .iter()
                .zip(rb.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let suf = &rb[lcp..];
            raw.push(lcp as u8);
            raw.push(suf.len() as u8);
            raw.extend_from_slice(suf);
            raw.push(mozc.len() as u8);
            raw.push(sud.len() as u8);
            for &(surf, cost) in mozc.iter().chain(sud.iter()) {
                let sb = surf.as_bytes();
                raw.push(sb.len() as u8);
                raw.extend_from_slice(sb);
                raw.extend_from_slice(&cost.to_le_bytes());
            }
            prev = rb;
        }
        stored_deflate(&raw)
    }

    #[test]
    fn test_v3_blocked_dict_visit_entries() {
        let b0 = encode_block(&[
            ("きょう", &[("今日", 1500), ("京", 4200)], &[("きょう", 8000)]),
            ("きょうと", &[("京都", 1400)], &[]),
        ]);
        let b1 = encode_block(&[("すわいぷ", &[], &[("Swype", 5000), ("スワイプ", 9000)])]);

        let mut key_offs = Vec::new();
        let mut keys_blob = Vec::new();
        for k in ["きょう", "すわいぷ"] {
            key_offs.push(keys_blob.len() as u32);
            keys_blob.extend_from_slice(k.as_bytes());
        }
        key_offs.push(keys_blob.len() as u32);

        let data_offs = vec![0u32, b0.len() as u32, (b0.len() + b1.len()) as u32];
        let mut index = Vec::new();
        for v in &key_offs {
            index.extend_from_slice(&v.to_le_bytes());
        }
        for v in &data_offs {
            index.extend_from_slice(&v.to_le_bytes());
        }
        index.extend_from_slice(&keys_blob);
        let index_len = index.len();
        let blocks_offset = HEADER_LEN + index_len.next_multiple_of(4);
        let mut blocks = Vec::new();
        blocks.extend_from_slice(&b0);
        blocks.extend_from_slice(&b1);

        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        for f in [
            3u32,
            60,
            10,
            3,
            6,
            2,
            2,
            HEADER_LEN as u32,
            index_len as u32,
            blocks_offset as u32,
            blocks.len() as u32,
        ] {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.resize(HEADER_LEN, 0);
        out.extend_from_slice(&index);
        out.resize(blocks_offset, 0);
        out.extend_from_slice(&blocks);

        let dict = Dictionary::from_bytes(out).expect("parse v3 dict");
        assert_eq!(dict.reading_count, 3);
        assert_eq!(dict.entry_count, 6);

        let mut m = Vec::new();
        let mut s = Vec::new();
        assert!(dict.visit_entries("きょう", |sf, c| m.push((sf.to_string(), c)), |sf, c| s.push((sf.to_string(), c))));
        assert_eq!(m, vec![("今日".into(), 1500), ("京".into(), 4200)]);
        assert_eq!(s, vec![("きょう".into(), 8000)]);

        m.clear();
        s.clear();
        assert!(dict.visit_entries("きょうと", |sf, c| m.push((sf.to_string(), c)), |sf, c| s.push((sf.to_string(), c))));
        assert_eq!(m, vec![("京都".into(), 1400)]);
        assert!(s.is_empty());

        m.clear();
        s.clear();
        assert!(dict.visit_entries("すわいぷ", |sf, c| m.push((sf.to_string(), c)), |sf, c| s.push((sf.to_string(), c))));
        assert!(m.is_empty());
        assert_eq!(s, vec![("Swype".into(), 5000), ("スワイプ".into(), 9000)]);

        assert!(!dict.visit_entries("あああ", |_, _| {}, |_, _| {}));
        assert!(!dict.visit_entries("んんん", |_, _| {}, |_, _| {}));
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

/// Entry stored inside the Mozc-compatible user dictionary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserDictEntry {
    pub reading: String,
    pub surface: String,
    pub pos: String,
    pub comment: String,
    pub cost: i32,
}

/// Mozc-format TSV user dictionary (`reading\tsurface\tpos[\tcomment]`) with `抑制単語` suppression.
#[derive(Default, Clone)]
pub struct UserLexicon {
    entries: FxHashMap<String, Vec<(String, i32)>>,
    raw_entries: Vec<UserDictEntry>,
    suppressed: FxHashSet<(String, String)>,
    suppressed_any_reading: FxHashSet<String>,
}

impl UserLexicon {
    pub fn add(&mut self, reading: &str, surface: &str, cost: i32) {
        let norm_r = normalize_reading(reading);
        let list = self.entries.entry(norm_r.clone()).or_default();
        if let Some(item) = list.iter_mut().find(|(s, _)| s == surface) {
            item.1 = item.1.min(cost);
        } else {
            list.push((surface.to_string(), cost));
        }
        if let Some(raw) = self
            .raw_entries
            .iter_mut()
            .find(|e| e.reading == norm_r && e.surface == surface && e.pos != "抑制単語")
        {
            raw.cost = raw.cost.min(cost);
        } else {
            self.raw_entries.push(UserDictEntry {
                reading: norm_r,
                surface: surface.to_string(),
                pos: "名詞".to_string(),
                comment: String::new(),
                cost,
            });
        }
    }

    pub fn lookup(&self, reading: &str) -> &[(String, i32)] {
        self.entries.get(reading).map_or(&[], Vec::as_slice)
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.raw_entries.clear();
        self.suppressed.clear();
        self.suppressed_any_reading.clear();
    }

    pub fn entry_count(&self) -> usize {
        self.raw_entries.len()
    }

    pub fn entries(&self) -> &[UserDictEntry] {
        &self.raw_entries
    }

    /// Returns true if `(reading, surface)` is suppressed by a `抑制単語` entry.
    #[inline]
    pub fn is_suppressed(&self, reading: &str, surface: &str) -> bool {
        if self.suppressed.is_empty() && self.suppressed_any_reading.is_empty() {
            return false;
        }
        if self.suppressed_any_reading.contains(surface) {
            return true;
        }
        let norm_r = normalize_reading(reading);
        self.suppressed.contains(&(norm_r, surface.to_string()))
    }

    /// Replaces user dictionary contents from Mozc TSV (`reading\tsurface\tpos[\tcomment]`).
    /// Lines starting with `#` or empty lines are skipped. Returns total loaded entries.
    pub fn import_mozc_tsv(&mut self, tsv: &str) -> usize {
        self.clear();
        for line in tsv.lines() {
            let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
            if trimmed.trim().is_empty() || trimmed.trim_start().starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            if cols.len() < 2 {
                continue;
            }
            let raw_r = cols[0].trim();
            let surface = cols[1].trim();
            if surface.is_empty() {
                continue;
            }
            let pos = cols.get(2).map(|s| s.trim()).filter(|s| !s.is_empty()).unwrap_or("名詞");
            let comment = cols.get(3).map(|s| s.trim()).unwrap_or("");
            let norm_r = if raw_r == "*" || raw_r.is_empty() {
                raw_r.to_string()
            } else {
                normalize_reading(raw_r)
            };

            if pos == "抑制単語" {
                if norm_r == "*" || norm_r.is_empty() {
                    self.suppressed_any_reading.insert(surface.to_string());
                } else {
                    self.suppressed.insert((norm_r.clone(), surface.to_string()));
                }
                self.raw_entries.push(UserDictEntry {
                    reading: norm_r,
                    surface: surface.to_string(),
                    pos: pos.to_string(),
                    comment: comment.to_string(),
                    cost: 0,
                });
            } else if pos == "顔文字" && norm_r.is_empty() {
                self.raw_entries.push(UserDictEntry {
                    reading: String::new(),
                    surface: surface.to_string(),
                    pos: pos.to_string(),
                    comment: comment.to_string(),
                    cost: 0,
                });
            } else {
                if norm_r.is_empty() || norm_r == "*" {
                    continue;
                }
                let cost = if pos == "サジェストのみ" { 400 } else { 100 };
                let list = self.entries.entry(norm_r.clone()).or_default();
                if let Some(item) = list.iter_mut().find(|(s, _)| s == surface) {
                    item.1 = item.1.min(cost);
                } else {
                    list.push((surface.to_string(), cost));
                }
                self.raw_entries.push(UserDictEntry {
                    reading: norm_r,
                    surface: surface.to_string(),
                    pos: pos.to_string(),
                    comment: comment.to_string(),
                    cost,
                });
            }
        }
        self.raw_entries.len()
    }

    /// Exports all user dictionary entries (including `抑制単語`) in standard Mozc TSV format.
    pub fn export_mozc_tsv(&self) -> String {
        let mut out = String::new();
        for e in &self.raw_entries {
            out.push_str(&e.reading);
            out.push('\t');
            out.push_str(&e.surface);
            out.push('\t');
            out.push_str(&e.pos);
            if !e.comment.is_empty() {
                out.push('\t');
                out.push_str(&e.comment);
            }
            out.push('\n');
        }
        out
    }
}

fn normalize_reading(s: &str) -> String {
    s.chars()
        .map(|c| {
            if ('\u{30A1}'..='\u{30F6}').contains(&c) {
                char::from_u32(c as u32 - 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

#[inline]
fn is_ascii_english_surface(s: &str) -> bool {
    let mut has_alpha = false;
    for c in s.chars() {
        if c.is_ascii_alphabetic() {
            has_alpha = true;
        } else if !c.is_ascii_digit()
            && !matches!(c, '-' | '\'' | '.' | '_' | ' ' | '&' | '+' | '#' | '/')
        {
            return false;
        }
    }
    has_alpha
}

/// Separate read-only lexicon holding enabled downloadable/add-on dictionaries
/// (e.g., nico-pixiv game/meme/anime dictionary, Wikipedia, SKK propernoun/jinmei/station)
/// without polluting the user's personal `UserLexicon`.
#[derive(Default, Clone)]
pub struct AddonLexicon {
    entries: FxHashMap<String, Vec<(String, i32)>>,
    total_entries: usize,
}

impl AddonLexicon {
    pub fn clear(&mut self) {
        self.entries.clear();
        self.total_entries = 0;
    }

    pub fn lookup(&self, reading: &str) -> &[(String, i32)] {
        self.entries.get(reading).map_or(&[], Vec::as_slice)
    }

    pub fn entry_count(&self) -> usize {
        self.total_entries
    }

    fn load_tsv_line(&mut self, line: &str) -> bool {
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.trim().is_empty() || trimmed.trim_start().starts_with('#') {
            return false;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() < 2 {
            return false;
        }
        let raw_r = cols[0].trim();
        let surface = cols[1].trim();
        if raw_r.is_empty() || raw_r == "*" || surface.is_empty() {
            return false;
        }
        let pos = cols.get(2).map(|s| s.trim()).unwrap_or("");
        if pos == "抑制単語" {
            return false;
        }
        let norm_r = normalize_reading(raw_r);
        if norm_r.chars().count() == 1 && surface == norm_r {
            return false;
        }
        let cost = if surface == norm_r {
            4200
        } else if pos == "アルファベット" || is_ascii_english_surface(surface) {
            3400
        } else {
            2000
        };
        let list = self.entries.entry(norm_r).or_default();
        if let Some(existing) = list.iter_mut().find(|(s, _)| s == surface) {
            existing.1 = existing.1.min(cost);
            false
        } else {
            list.push((surface.to_string(), cost));
            self.total_entries += 1;
            true
        }
    }

    /// Appends normalized UTF-8 Mozc/Gboard TSV entries (`reading\tsurface[\tpos[\tcomment]]`).
    pub fn load_tsv_str(&mut self, tsv: &str) -> usize {
        let mut added = 0usize;
        for line in tsv.lines() {
            if self.load_tsv_line(line) {
                added += 1;
            }
        }
        added
    }

    pub fn load_tsv_file(&mut self, path: &Path) -> std::io::Result<usize> {
        use std::io::BufRead;
        let file = std::fs::File::open(path)?;
        let reader = std::io::BufReader::with_capacity(64 * 1024, file);
        let mut added = 0usize;
        for line in reader.lines() {
            let line = line?;
            if self.load_tsv_line(&line) {
                added += 1;
            }
        }
        Ok(added)
    }
}
