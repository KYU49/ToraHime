use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type JobFn = unsafe fn(usize, *const ());

#[derive(Clone, Copy)]
struct JobDesc {
    func: JobFn,
    ctx: usize,
    total_chunks: usize,
}

struct SharedState {
    epoch: AtomicUsize,
    remaining: AtomicUsize,
    next_chunk: AtomicUsize,
    shutdown: AtomicBool,
    job: UnsafeCell<Option<JobDesc>>,
    wait_lock: Mutex<()>,
    cv: Condvar,
    done_cv: Condvar,
}

// SAFETY: `job` is only written by the single owning `ThreadPool::parallel_for` call
// while all workers are quiescent (`remaining == 0`), published via `epoch.fetch_add(1, Release)`,
// and read by workers only after observing the new `epoch` with `Acquire`.
unsafe impl Sync for SharedState {}

/// Lightweight persistent worker thread pool for low-jitter parallel GEMV/GEMM row dispatch.
/// Hot-path chunk claiming is completely lock-free using atomics with brief spinning before parking.
pub struct ThreadPool {
    n_threads: usize,
    state: Arc<SharedState>,
    workers: Vec<JoinHandle<()>>,
}

impl ThreadPool {
    pub fn new(requested_threads: usize) -> Self {
        let n_threads = requested_threads.max(1);
        let state = Arc::new(SharedState {
            epoch: AtomicUsize::new(0),
            remaining: AtomicUsize::new(0),
            next_chunk: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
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
        // SAFETY: `&mut self` is not required because `parallel_for` is called sequentially on a
        // given pool inside inference; guard against concurrent external callers would require a
        // lock, whereas our engines own a private `ThreadPool` per engine.
        unsafe {
            *self.state.job.get() = Some(desc);
        }
        self.state.next_chunk.store(0, Ordering::Relaxed);
        self.state.remaining.store(actual_chunks, Ordering::Release);
        self.state.epoch.fetch_add(1, Ordering::Release);

        // Wake any parked workers (fast path when workers are spinning only touches uncontended lock briefly).
        let _g = self.state.wait_lock.lock().unwrap();
        self.state.cv.notify_all();
        drop(_g);

        // Execute chunks on calling thread lock-free.
        drain_chunks(&self.state, desc);

        // Wait until all workers finish this epoch.
        let mut spins = 0u32;
        while self.state.remaining.load(Ordering::Acquire) != 0 {
            if spins < 4000 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                let guard = self.state.wait_lock.lock().unwrap();
                if self.state.remaining.load(Ordering::Acquire) == 0 {
                    break;
                }
                drop(self.state.done_cv.wait(guard));
            }
        }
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
        // SAFETY: `parallel_for` waits until `remaining == 0`, guaranteeing `desc.ctx` stays live.
        unsafe { (desc.func)(c, desc.ctx as *const ()) };
        if state.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _g = state.wait_lock.lock().unwrap();
            state.done_cv.notify_one();
            drop(_g);
            return;
        }
    }
}

fn worker_loop(state: Arc<SharedState>) {
    let mut seen_epoch = 0usize;
    loop {
        // Brief spin before sleeping to eliminate futex latency during rapid GEMV bursts.
        let mut spins = 0u32;
        let mut next_epoch = state.epoch.load(Ordering::Acquire);
        while next_epoch == seen_epoch && !state.shutdown.load(Ordering::Acquire) {
            if spins < 2500 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                let mut guard = state.wait_lock.lock().unwrap();
                while !state.shutdown.load(Ordering::Acquire)
                    && state.epoch.load(Ordering::Acquire) == seen_epoch
                {
                    guard = state.cv.wait(guard).unwrap();
                }
                drop(guard);
                spins = 0;
            }
            next_epoch = state.epoch.load(Ordering::Acquire);
        }
        if state.shutdown.load(Ordering::Acquire) {
            return;
        }
        seen_epoch = next_epoch;
        let desc = unsafe { *state.job.get() };
        if let Some(d) = desc {
            drain_chunks(&state, d);
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.state.shutdown.store(true, Ordering::Release);
        {
            let _g = self.state.wait_lock.lock().unwrap();
            self.state.cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
