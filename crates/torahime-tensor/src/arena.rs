/// Cache-line-aligned reusable bump arena so per-keystroke inference performs zero heap allocations.
#[repr(align(64))]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct CacheLine([u8; 64]);

pub struct ScratchArena {
    buf: Vec<CacheLine>,
    offset_bytes: usize,
}

impl ScratchArena {
    pub fn with_capacity_bytes(bytes: usize) -> Self {
        let lines = (bytes + 63) / 64;
        Self {
            buf: vec![CacheLine([0u8; 64]); lines.max(1)],
            offset_bytes: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.offset_bytes = 0;
    }

    #[inline]
    pub fn byte_capacity(&self) -> usize {
        self.buf.len() * 64
    }

    #[inline]
    pub fn bytes_used(&self) -> usize {
        self.offset_bytes
    }

    /// Reserves space for `len` floats without returning a borrow; ensures no realloc during a pass.
    pub fn reserve_f32(&mut self, bytes_needed: usize) {
        let lines_needed = (bytes_needed + 63) / 64;
        if lines_needed > self.buf.len() {
            self.buf.resize(lines_needed, CacheLine([0u8; 64]));
        }
    }

    /// Allocates an aligned mutable slice of `f32` (not guaranteed zeroed on reuse; caller initializes).
    #[inline]
    pub fn alloc_f32(&mut self, len: usize) -> &mut [f32] {
        let align = 64usize;
        let start = (self.offset_bytes + align - 1) & !(align - 1);
        let bytes = len * std::mem::size_of::<f32>();
        let end = start + bytes;
        if end > self.buf.len() * 64 {
            let new_lines = ((end * 3 / 2) + 63) / 64;
            self.buf.resize(new_lines, CacheLine([0u8; 64]));
        }
        self.offset_bytes = end;
        let ptr = self.buf.as_mut_ptr() as *mut u8;
        // SAFETY: `start` is 64-byte aligned, `end <= buf.len() * 64`, and exclusive `&mut self` prevents aliasing.
        unsafe { std::slice::from_raw_parts_mut(ptr.add(start) as *mut f32, len) }
    }

    /// Allocates a zero-initialized aligned mutable slice of `f32`.
    #[inline]
    pub fn alloc_f32_zeroed(&mut self, len: usize) -> &mut [f32] {
        let s = self.alloc_f32(len);
        s.fill(0.0);
        s
    }

    /// Saves the current cursor so nested scopes can reclaim scratch space.
    #[inline]
    pub fn mark(&self) -> usize {
        self.offset_bytes
    }

    #[inline]
    pub fn rewind(&mut self, mark: usize) {
        debug_assert!(mark <= self.offset_bytes);
        self.offset_bytes = mark;
    }
}

impl Default for ScratchArena {
    fn default() -> Self {
        Self::with_capacity_bytes(1024 * 1024)
    }
}
