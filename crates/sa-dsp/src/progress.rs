//! Progress reporting and cancellation for long DSP operations (G-6).
//!
//! Every long operation takes a [`Progress`] callback: it receives the completed fraction in
//! `[0, 1]` and returns [`ControlFlow::Break`] to request cancellation, after which the
//! operation returns [`Cancelled`] at its next check. The callback must be `Sync` because
//! parallel operations call it from rayon worker threads.

use std::ops::ControlFlow;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

pub use crate::stft::Cancelled;

/// Progress callback: fraction done in `[0, 1]`; `Break` requests cancellation.
pub type Progress<'a> = &'a (dyn Fn(f32) -> ControlFlow<()> + Sync);

/// A callback that ignores progress and never cancels.
pub fn no_progress(_: f32) -> ControlFlow<()> {
    ControlFlow::Continue(())
}

/// Map the `[0, 1]` progress of one stage onto `[a, b]` of the whole operation.
pub fn stage<'a>(p: Progress<'a>, a: f32, b: f32) -> impl Fn(f32) -> ControlFlow<()> + Sync + 'a {
    move |f| p(a + (b - a) * f.clamp(0.0, 1.0))
}

/// Counts finished work units from many threads and forwards the fraction to a callback.
///
/// Reports are serialized and **monotonic**: a value is forwarded only if it is larger than
/// the last one forwarded (threads finishing out of order never make progress go back), and
/// the final report is exactly `1.0` once all units are done.
pub(crate) struct Tracker<'a> {
    p: Progress<'a>,
    total: usize,
    done: AtomicUsize,
    stop: AtomicBool,
    /// Last forwarded fraction; the lock also serializes calls of the callback.
    last: Mutex<f32>,
}

impl<'a> Tracker<'a> {
    pub(crate) fn new(p: Progress<'a>, total: usize) -> Self {
        Tracker {
            p,
            total: total.max(1),
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            last: Mutex::new(f32::NEG_INFINITY),
        }
    }

    /// `Err(Cancelled)` if cancellation was requested (by this or another thread).
    pub(crate) fn check(&self) -> Result<(), Cancelled> {
        if self.stop.load(Ordering::Relaxed) {
            Err(Cancelled)
        } else {
            Ok(())
        }
    }

    /// Record `n` finished units and report; `Err(Cancelled)` if the callback asks to stop.
    pub(crate) fn add(&self, n: usize) -> Result<(), Cancelled> {
        self.check()?;
        let d = self.done.fetch_add(n, Ordering::Relaxed) + n;
        let f = if d >= self.total {
            1.0
        } else {
            d as f32 / self.total as f32
        };
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        // Read `done` again under the lock: a later thread may already have reported more.
        let f =
            f.max((self.done.load(Ordering::Relaxed).min(self.total) as f32) / self.total as f32);
        if f <= *last {
            return self.check();
        }
        *last = f;
        if (self.p)(f).is_break() {
            self.stop.store(true, Ordering::Relaxed);
            return Err(Cancelled);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn tracker_reports_and_cancels() {
        let seen = Mutex::new(Vec::new());
        let cb = |f: f32| {
            seen.lock().unwrap().push(f);
            if f >= 0.5 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        let t = Tracker::new(&cb, 4);
        assert!(t.add(1).is_ok());
        assert_eq!(t.add(1), Err(Cancelled));
        assert_eq!(t.check(), Err(Cancelled));
        assert_eq!(t.add(1), Err(Cancelled));
        assert_eq!(*seen.lock().unwrap(), vec![0.25, 0.5]);
    }

    #[test]
    fn stage_maps_range() {
        let last = Mutex::new(0.0f32);
        let cb = |f: f32| {
            *last.lock().unwrap() = f;
            ControlFlow::Continue(())
        };
        let s = stage(&cb, 0.5, 1.0);
        let _ = s(0.5);
        assert_eq!(*last.lock().unwrap(), 0.75);
        assert!(no_progress(0.3).is_continue());
    }
}
