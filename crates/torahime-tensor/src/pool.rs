use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type JobFn = unsafe fn(usize, *const ());

#[derive(Clone, Copy)]
struct JobDesc {
    func: JobFn,
    ctx: usize,
    total_chunks: usize,
}

/// Bit packing inside `SharedState::state_word`:
/// - Upper 48 bits (`>> 16`): generation counter (even = idle/closed, odd = active job).
/// - Lower 16 bits (`& 0xFFFF`): number of worker threads currently executing the active job.
const IN_FLIGHT_MASK: u64 = 0xFFFF;
const GEN_SHIFT: u32 = 16;
const GEN_STEP: u64 = 1u64 << GEN_SHIFT;

struct SharedState {
    state_word: AtomicU64,
    next_chunk: AtomicUsize,
    sleeping_workers: AtomicUsize,
    shutdown: std::sync::atomic::AtomicBool,
    job: UnsafeCell<Option<JobDesc>>,
    wait_lock: Mutex<()>,
    cv: Condvar,
    done_cv: Condvar,
}

// SAFETY: `job` is written exclusively by the holder of `ThreadPool::dispatch_lock` while the
// generation is even and `in_flight == 0`, published via `state_word.store(active_gen << 16, SeqCst)`,
// and read by a worker only after successfully incrementing `in_flight` on that exact odd generation
// with `AcqRel`. `parallel_for` closes the generation (odd -> even) and waits until `in_flight == 0`
// before clearing `job` or returning (guaranteeing `desc.ctx` stays alive for every worker).
unsafe impl Sync for SharedState {}

struct InFlightGuard<'a> {
    state: &'a SharedState,
    active_gen: u64,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        let prev = self.state.state_word.fetch_sub(1, Ordering::AcqRel);
        let prev_gen = prev >> GEN_SHIFT;
        let prev_in_flight = prev & IN_FLIGHT_MASK;
        if prev_gen != self.active_gen && prev_in_flight == 1 {
            let _g = self.state.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.state.done_cv.notify_one();
        }
    }
}

/// Lightweight persistent worker thread pool for low-jitter parallel GEMV/GEMM row dispatch.
/// Uses a packed `(gen, in_flight)` atomic word to eliminate epoch-overlap use-after-free races.
pub struct ThreadPool {
    n_threads: usize,
    dispatch_lock: Mutex<()>,
    state: Arc<SharedState>,
    workers: Vec<JoinHandle<()>>,
}

impl ThreadPool {
    pub fn new(requested_threads: usize) -> Self {
        let n_threads = requested_threads.max(1);
        let state = Arc::new(SharedState {
            state_word: AtomicU64::new(0),
            next_chunk: AtomicUsize::new(0),
            sleeping_workers: AtomicUsize::new(0),
            shutdown: std::sync::atomic::AtomicBool::new(false),
            job: UnsafeCell::new(None),
            wait_lock: Mutex::new(()),
            cv: Condvar::new(),
            done_cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(n_threads.saturating_sub(1));
        for worker_idx in 1..n_threads {
            let st = Arc::clone(&state);
            let handle = thread::Builder::new()
                .name(format!("torahime-w{worker_idx}"))
                .spawn(move || worker_loop(st))
                .expect("failed to spawn worker thread");
            workers.push(handle);
        }

        Self {
            n_threads,
            dispatch_lock: Mutex::new(()),
            state,
            workers,
        }
    }

    pub fn default_for_platform() -> Self {
        let avail = thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
        #[cfg(target_os = "android")]
        let cap = 4; // Stick to big cores on mobile to avoid synchronization overhead & heat.
        #[cfg(not(target_os = "android"))]
        let cap = 8;
        Self::new(avail.min(cap))
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    /// Executes `f(start, end)` partitioning `0..total` into contiguous chunks across worker threads.
    /// Falls back inline with zero synchronization when `total < min_parallel` or single-threaded.
    pub fn parallel_for<F>(&self, total: usize, min_parallel: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if self.n_threads <= 1 || total < min_parallel {
            f(0, total);
            return;
        }
        let _dispatch_guard = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());

        let n_chunks = (self.n_threads * 2).min(total);
        let chunk_size = (total + n_chunks - 1) / n_chunks;
        let actual_chunks = (total + chunk_size - 1) / chunk_size;

        struct Pack<'a, F> {
            f: &'a F,
            chunk_size: usize,
            total: usize,
        }
        unsafe fn run_pack<F: Fn(usize, usize) + Sync>(chunk: usize, ctx: *const ()) {
            let pack = &*(ctx as *const Pack<'_, F>);
            let start = chunk * pack.chunk_size;
            if start < pack.total {
                let end = (start + pack.chunk_size).min(pack.total);
                (pack.f)(start, end);
            }
        }
        let pack = Pack {
            f: &f,
            chunk_size,
            total,
        };
        let desc = JobDesc {
            func: run_pack::<F>,
            ctx: &pack as *const Pack<'_, F> as usize,
            total_chunks: actual_chunks,
        };

        let cur = self.state.state_word.load(Ordering::Acquire);
        debug_assert_eq!((cur >> GEN_SHIFT) & 1, 0, "pool generation must be even/idle before dispatch");
        debug_assert_eq!(cur & IN_FLIGHT_MASK, 0, "pool in_flight must be 0 before dispatch");
        let active_gen = (cur >> GEN_SHIFT) + 1;

        // SAFETY: `dispatch_lock` held and `in_flight == 0` with even generation.
        unsafe {
            *self.state.job.get() = Some(desc);
        }
        self.state.next_chunk.store(0, Ordering::Relaxed);
        self.state
            .state_word
            .store(active_gen << GEN_SHIFT, Ordering::SeqCst);

        // Skip futex syscall completely when all workers are spinning.
        if self.state.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let _g = self.state.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.state.cv.notify_all();
        }

        // Execute chunks on calling thread lock-free.
        drain_chunks(&self.state, desc);

        // Close active generation (odd -> even) so no new worker can enter this job.
        let prev = self.state.state_word.fetch_add(GEN_STEP, Ordering::AcqRel);
        if (prev & IN_FLIGHT_MASK) != 0 {
            let mut spins = 0u32;
            while (self.state.state_word.load(Ordering::Acquire) & IN_FLIGHT_MASK) != 0 {
                if spins < 4000 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    let guard = self.state.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
                    if (self.state.state_word.load(Ordering::Acquire) & IN_FLIGHT_MASK) == 0 {
                        break;
                    }
                    drop(self.state.done_cv.wait(guard));
                }
            }
        }

        // SAFETY: generation is now even and `in_flight == 0`; no worker holds a reference to `job`/`ctx`.
        unsafe {
            *self.state.job.get() = None;
        }
    }
}

#[inline]
fn drain_chunks(state: &SharedState, desc: JobDesc) {
    loop {
        let c = state.next_chunk.fetch_add(1, Ordering::Relaxed);
        if c >= desc.total_chunks {
            return;
        }
        // SAFETY: `parallel_for` guarantees `desc.ctx` stays live until generation is closed AND `in_flight == 0`.
        unsafe { (desc.func)(c, desc.ctx as *const ()) };
    }
}

fn worker_loop(state: Arc<SharedState>) {
    let mut seen_gen = 0u64;
    let mut spins = 0u32;
    loop {
        if state.shutdown.load(Ordering::Acquire) {
            return;
        }
        let w = state.state_word.load(Ordering::Acquire);
        let g = w >> GEN_SHIFT;
        if (g & 1) == 1 && g != seen_gen {
            // Try to join active odd generation before it closes.
            if (w & IN_FLIGHT_MASK) < IN_FLIGHT_MASK
                && state
                    .state_word
                    .compare_exchange_weak(w, w + 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                let _guard = InFlightGuard {
                    state: &state,
                    active_gen: g,
                };
                // SAFETY: we incremented `in_flight` while `gen == g` was odd, so `job` is immutable and live until `_guard` drops.
                let desc = unsafe { *state.job.get() };
                if let Some(d) = desc {
                    drain_chunks(&state, d);
                }
                seen_gen = g;
                spins = 0;
            }
            continue;
        }

        if spins < 2500 {
            std::hint::spin_loop();
            spins += 1;
        } else {
            let mut guard = state.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
            state.sleeping_workers.fetch_add(1, Ordering::SeqCst);
            while !state.shutdown.load(Ordering::SeqCst) {
                let cw = state.state_word.load(Ordering::SeqCst);
                let cg = cw >> GEN_SHIFT;
                if (cg & 1) == 1 && cg != seen_gen {
                    break;
                }
                guard = state.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            state.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
            drop(guard);
            spins = 0;
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.state.shutdown.store(true, Ordering::SeqCst);
        {
            let _g = self.state.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.state.cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
