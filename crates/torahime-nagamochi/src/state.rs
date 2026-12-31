use std::collections::VecDeque;

use half::f16;

/// Constant-size recurrent state for RWKV-7 (`O(1)` memory regardless of history length!).
#[derive(Clone)]
pub struct Rwkv7State {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// Per layer WKV matrix: `[heads * head_dim * head_dim]` laid out `(head, value_row, key_col)`.
    pub wkv: Vec<Vec<f32>>,
    /// Per layer attention token-shift state `[hidden]`.
    pub att_shift: Vec<Vec<f32>>,
    /// Per layer FFN token-shift state `[hidden]`.
    pub ffn_shift: Vec<Vec<f32>>,
}

impl Rwkv7State {
    pub fn new(layers: usize, hidden: usize, heads: usize, head_dim: usize) -> Self {
        let mat_len = heads * head_dim * head_dim;
        Self {
            layers,
            hidden,
            heads,
            head_dim,
            wkv: (0..layers).map(|_| vec![0.0f32; mat_len]).collect(),
            att_shift: (0..layers).map(|_| vec![0.0f32; hidden]).collect(),
            ffn_shift: (0..layers).map(|_| vec![0.0f32; hidden]).collect(),
        }
    }

    pub fn zero_out(&mut self) {
        for m in &mut self.wkv {
            m.fill(0.0);
        }
        for s in &mut self.att_shift {
            s.fill(0.0);
        }
        for s in &mut self.ffn_shift {
            s.fill(0.0);
        }
    }

    /// Zero-allocation copy from `src` into `self`.
    pub fn copy_from(&mut self, src: &Rwkv7State) {
        for l in 0..self.layers {
            self.wkv[l].copy_from_slice(&src.wkv[l]);
            self.att_shift[l].copy_from_slice(&src.att_shift[l]);
            self.ffn_shift[l].copy_from_slice(&src.ffn_shift[l]);
        }
    }

    /// Compresses state to FP16 (~1.2MB for Nagamochi-v1) for high-capacity mobile LRU snapshots.
    pub fn to_compact_snapshot(&self) -> CompactRwkv7State {
        let wkv = self
            .wkv
            .iter()
            .map(|v| v.iter().map(|&x| f16::from_f32(x).to_bits()).collect())
            .collect();
        let att_shift = self
            .att_shift
            .iter()
            .map(|v| v.iter().map(|&x| f16::from_f32(x).to_bits()).collect())
            .collect();
        let ffn_shift = self
            .ffn_shift
            .iter()
            .map(|v| v.iter().map(|&x| f16::from_f32(x).to_bits()).collect())
            .collect();
        CompactRwkv7State {
            layers: self.layers,
            hidden: self.hidden,
            heads: self.heads,
            head_dim: self.head_dim,
            wkv,
            att_shift,
            ffn_shift,
        }
    }
}

#[derive(Clone)]
pub struct CompactRwkv7State {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    wkv: Vec<Vec<u16>>,
    att_shift: Vec<Vec<u16>>,
    ffn_shift: Vec<Vec<u16>>,
}

impl CompactRwkv7State {
    pub fn restore_into(&self, dst: &mut Rwkv7State) {
        for l in 0..self.layers {
            for (o, &b) in dst.wkv[l].iter_mut().zip(self.wkv[l].iter()) {
                *o = f16::from_bits(b).to_f32();
            }
            for (o, &b) in dst.att_shift[l].iter_mut().zip(self.att_shift[l].iter()) {
                *o = f16::from_bits(b).to_f32();
            }
            for (o, &b) in dst.ffn_shift[l].iter_mut().zip(self.ffn_shift[l].iter()) {
                *o = f16::from_bits(b).to_f32();
            }
        }
    }

    pub fn byte_size(&self) -> usize {
        (self.wkv.iter().map(|v| v.len()).sum::<usize>()
            + self.att_shift.iter().map(|v| v.len()).sum::<usize>()
            + self.ffn_shift.iter().map(|v| v.len()).sum::<usize>())
            * 2
    }
}

#[derive(Debug, Clone)]
pub struct HistoryRecord {
    pub reading_kata: Option<String>,
    pub surface: String,
    pub is_correction: bool,
}

struct SnapshotEntry {
    reading_key: String,
    snapshot: CompactRwkv7State,
}

/// Manages Nagamochi persistent confirmed history, Undo state restoration, and
/// LRU post-correction RWKV-7 snapshot RAG (per Nagamochi-v1 design).
pub struct HistoryStateManager {
    pub main_state: Rwkv7State,
    pub incognito: bool,
    pub max_correction_snapshots: usize,
    pub records: VecDeque<HistoryRecord>,
    max_records: usize,
    snapshots: VecDeque<SnapshotEntry>,
    prev_state_backup: Option<CompactRwkv7State>,
}

impl HistoryStateManager {
    pub fn new(layers: usize, hidden: usize, heads: usize, head_dim: usize, max_snapshots: usize) -> Self {
        Self {
            main_state: Rwkv7State::new(layers, hidden, heads, head_dim),
            incognito: false,
            max_correction_snapshots: max_snapshots,
            records: VecDeque::with_capacity(64),
            max_records: 32,
            snapshots: VecDeque::with_capacity(max_snapshots.min(64)),
            prev_state_backup: None,
        }
    }

    pub fn clear(&mut self) {
        self.main_state.zero_out();
        self.records.clear();
        self.snapshots.clear();
        self.prev_state_backup = None;
    }

    /// Saves a rollback point right before advancing main_state on commit.
    pub fn begin_commit(&mut self) {
        if !self.incognito {
            self.prev_state_backup = Some(self.main_state.to_compact_snapshot());
        }
    }

    pub fn finish_commit(&mut self, reading_kata: Option<String>, surface: String, is_correction: bool) {
        if self.incognito {
            return;
        }
        if is_correction {
            if let Some(ref rk) = reading_kata {
                if self.max_correction_snapshots > 0 {
                    // Refresh LRU slot if key already exists.
                    self.snapshots.retain(|e| e.reading_key != *rk);
                    if self.snapshots.len() >= self.max_correction_snapshots {
                        self.snapshots.pop_front();
                    }
                    self.snapshots.push_back(SnapshotEntry {
                        reading_key: rk.clone(),
                        snapshot: self.main_state.to_compact_snapshot(),
                    });
                }
            }
        }
        if self.records.len() >= self.max_records {
            self.records.pop_front();
        }
        self.records.push_back(HistoryRecord {
            reading_kata,
            surface,
            is_correction,
        });
    }

    /// Rolls back the most recent commit (Undo).
    pub fn undo_last_commit(&mut self) -> bool {
        let Some(rec) = self.records.pop_back() else {
            return false;
        };
        if let Some(prev) = self.prev_state_backup.take() {
            prev.restore_into(&mut self.main_state);
        }
        if rec.is_correction {
            if let Some(rk) = rec.reading_kata {
                self.snapshots.retain(|e| e.reading_key != rk);
            }
        }
        true
    }

    /// Looks up the most recent correction snapshot whose reading overlaps or shares a key with `query_kata`.
    /// Promotes hit to MRU. Caller borrows snapshot transiently without mutating `main_state`.
    pub fn recall_correction_state(&mut self, query_kata: &str, out: &mut Rwkv7State) -> bool {
        if self.incognito || self.snapshots.is_empty() || query_kata.is_empty() {
            return false;
        }
        let found = self
            .snapshots
            .iter()
            .rposition(|e| {
                !e.reading_key.is_empty()
                    && (query_kata.contains(&e.reading_key) || e.reading_key.contains(query_kata))
            });
        if let Some(idx) = found {
            let entry = self.snapshots.remove(idx).unwrap();
            entry.snapshot.restore_into(out);
            self.snapshots.push_back(entry);
            return true;
        }
        false
    }

    pub fn has_history(&self) -> bool {
        !self.incognito && !self.records.is_empty()
    }

    pub fn snapshot_count(&self) -> usize {
        self.snapshots.len()
    }
}
