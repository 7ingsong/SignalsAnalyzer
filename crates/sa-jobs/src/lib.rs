//! `sa-jobs` — background jobs with progress and cancellation (G-6, G-7).
//!
//! A job is a closure run on its own background thread. It receives a [`JobContext`] to report
//! progress and to poll for cancellation; the UI polls the [`JobHandle`] every frame and never
//! blocks on it.
//!
//! ```
//! use sa_jobs::{spawn, JobOutcome};
//! let h = spawn("sum", |ctx| {
//!     let mut acc = 0u64;
//!     for i in 0..1000u64 {
//!         ctx.check()?; // returns Err(Cancelled) after cancel()
//!         ctx.set_progress(i as f32 / 1000.0);
//!         acc += i;
//!     }
//!     Ok(acc)
//! });
//! assert!(matches!(h.join(), Some(JobOutcome::Done(499500))));
//! ```
//!
//! TODO: thread pool / rayon integration and a result cache when jobs become numerous (M1+).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

/// Marker error returned by a job that observed cancellation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// Shared cancellation flag.
#[derive(Debug, Clone, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    /// New, not cancelled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cancellation.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    /// `true` once cancellation was requested.
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// Progress value in `[0, 1]`, shared between job and handle.
#[derive(Debug, Clone, Default)]
struct Progress(Arc<AtomicU32>);

impl Progress {
    /// Progress never goes back: the stored value is the maximum ever set (for non-negative
    /// `f32` the bit patterns order like the values, so `fetch_max` on the bits is exact).
    fn set(&self, v: f32) {
        let v = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        self.0.fetch_max(v.to_bits(), Ordering::Relaxed);
    }

    fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
}

/// Passed to the job closure: progress reporter and cancellation check.
#[derive(Debug, Clone)]
pub struct JobContext {
    cancel: CancelToken,
    progress: Progress,
}

impl JobContext {
    /// Report progress in `[0, 1]` (values are clamped; progress never decreases).
    pub fn set_progress(&self, fraction: f32) {
        self.progress.set(fraction);
    }

    /// `true` once the job was asked to stop.
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    /// `Err(Cancelled)` once the job was asked to stop; use with `?` in loops.
    pub fn check(&self) -> Result<(), Cancelled> {
        if self.is_cancelled() {
            Err(Cancelled)
        } else {
            Ok(())
        }
    }

    /// The job's cancellation token, e.g. to pass into nested work.
    pub fn cancel_token(&self) -> &CancelToken {
        &self.cancel
    }
}

/// Final state of a job.
#[derive(Debug)]
pub enum JobOutcome<T> {
    /// Finished with a value.
    Done(T),
    /// Stopped after cancellation.
    Cancelled,
    /// The job panicked; the panic message.
    Panicked(String),
}

/// Handle to a running job. Dropping the handle cancels the job.
#[derive(Debug)]
pub struct JobHandle<T> {
    id: u64,
    name: String,
    ctx: JobContext,
    result: Arc<Mutex<Option<JobOutcome<T>>>>,
    finished: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

/// Run `f` on a new background thread.
pub fn spawn<T, F>(name: impl Into<String>, f: F) -> JobHandle<T>
where
    T: Send + 'static,
    F: FnOnce(&JobContext) -> Result<T, Cancelled> + Send + 'static,
{
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let name = name.into();
    let ctx = JobContext {
        cancel: CancelToken::new(),
        progress: Progress::default(),
    };
    let result = Arc::new(Mutex::new(None));
    let finished = Arc::new(AtomicBool::new(false));
    let thread = {
        let ctx = ctx.clone();
        let result = Arc::clone(&result);
        let finished = Arc::clone(&finished);
        std::thread::Builder::new()
            .name(format!("job: {name}"))
            .spawn(move || {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&ctx)));
                let outcome = match r {
                    Ok(Ok(v)) => {
                        ctx.set_progress(1.0);
                        JobOutcome::Done(v)
                    }
                    Ok(Err(Cancelled)) => JobOutcome::Cancelled,
                    Err(p) => JobOutcome::Panicked(
                        p.downcast_ref::<&str>()
                            .map(|s| s.to_string())
                            .or_else(|| p.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "unknown panic".into()),
                    ),
                };
                *result.lock().unwrap_or_else(|e| e.into_inner()) = Some(outcome);
                finished.store(true, Ordering::Release);
            })
            .expect("failed to spawn job thread")
    };
    JobHandle {
        id,
        name,
        ctx,
        result,
        finished,
        thread: Some(thread),
    }
}

impl<T> JobHandle<T> {
    /// Identifier of this job, unique within the process (never 0): lets the UI follow a job
    /// from frame to frame (U-38 busy indicator).
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Job name given at spawn.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Last reported progress in `[0, 1]`.
    pub fn progress(&self) -> f32 {
        self.ctx.progress.get()
    }

    /// Ask the job to stop. The job observes this at its next [`JobContext::check`].
    pub fn cancel(&self) {
        self.ctx.cancel.cancel();
    }

    /// `true` if cancellation was requested.
    pub fn is_cancel_requested(&self) -> bool {
        self.ctx.is_cancelled()
    }

    /// `true` once the job has finished (successfully, cancelled or panicked).
    pub fn is_finished(&self) -> bool {
        self.finished.load(Ordering::Acquire)
    }

    /// Take the outcome if the job has finished; `None` while running or if already taken.
    pub fn take_result(&mut self) -> Option<JobOutcome<T>> {
        if !self.is_finished() {
            return None;
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        self.result.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    /// Block until the job finishes and return its outcome (for CLI and tests; never call
    /// from the UI thread).
    pub fn join(mut self) -> Option<JobOutcome<T>> {
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        self.result.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

impl<T> Drop for JobHandle<T> {
    fn drop(&mut self) {
        if !self.is_finished() {
            self.cancel();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    fn wait_until(mut cond: impl FnMut() -> bool) {
        let t0 = Instant::now();
        while !cond() {
            assert!(t0.elapsed() < Duration::from_secs(10), "timeout");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn reports_progress_and_result() {
        let (tx, rx) = mpsc::channel::<()>();
        let (ack_tx, ack_rx) = mpsc::channel::<()>();
        let mut h = spawn("p", move |ctx| {
            ctx.set_progress(0.5);
            ack_tx.send(()).unwrap();
            rx.recv().unwrap();
            Ok(42)
        });
        ack_rx.recv().unwrap();
        assert_eq!(h.progress(), 0.5);
        assert!(!h.is_finished());
        assert!(h.take_result().is_none());
        tx.send(()).unwrap();
        wait_until(|| h.is_finished());
        assert_eq!(h.progress(), 1.0);
        assert!(matches!(h.take_result(), Some(JobOutcome::Done(42))));
        assert!(h.take_result().is_none(), "result is taken once");
    }

    #[test]
    fn cancel_stops_job() {
        let mut h = spawn("loop", |ctx| {
            loop {
                ctx.check()?;
                std::thread::sleep(Duration::from_millis(1));
            }
            #[allow(unreachable_code)]
            Ok(())
        });
        assert!(!h.is_cancel_requested());
        h.cancel();
        assert!(h.is_cancel_requested());
        wait_until(|| h.is_finished());
        assert!(matches!(h.take_result(), Some(JobOutcome::Cancelled)));
    }

    #[test]
    fn panic_is_captured() {
        let h = spawn::<(), _>("boom", |_| panic!("bad input"));
        match h.join() {
            Some(JobOutcome::Panicked(m)) => assert!(m.contains("bad input")),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn progress_is_clamped() {
        let h = spawn("c", |ctx| {
            ctx.set_progress(f32::NAN);
            let a = ctx.progress.get();
            ctx.set_progress(7.0);
            Ok((a, ctx.progress.get()))
        });
        assert!(matches!(h.join(), Some(JobOutcome::Done((0.0, 1.0)))));
    }

    #[test]
    fn progress_never_goes_back() {
        let h = spawn("m", |ctx| {
            ctx.set_progress(0.5);
            ctx.set_progress(0.3);
            Ok(ctx.progress.get())
        });
        assert!(matches!(h.join(), Some(JobOutcome::Done(0.5))));
    }

    #[test]
    fn ids_are_unique_and_nonzero() {
        let a = spawn("a", |_| Ok(()));
        let b = spawn("b", |_| Ok(()));
        assert_ne!(a.id(), 0);
        assert_ne!(a.id(), b.id());
        let _ = (a.join(), b.join());
    }

    #[test]
    fn drop_cancels() {
        let token = Arc::new(Mutex::new(None::<CancelToken>));
        let t2 = Arc::clone(&token);
        let h = spawn("d", move |ctx| {
            *t2.lock().unwrap() = Some(ctx.cancel_token().clone());
            while !ctx.is_cancelled() {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err::<(), _>(Cancelled)
        });
        wait_until(|| token.lock().unwrap().is_some());
        drop(h);
        assert!(token.lock().unwrap().as_ref().unwrap().is_cancelled());
    }
}
