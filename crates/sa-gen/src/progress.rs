//! Progress reporting and cancellation of long generators (G-6).
//!
//! The callback has the same signature as `sa_dsp::Progress`: it receives the completed
//! fraction in `[0, 1]` and returns [`ControlFlow::Break`] to request cancellation, after
//! which the generator returns [`Cancelled`] at its next check.

use std::ops::ControlFlow;

/// Progress callback: fraction done in `[0, 1]`; `Break` requests cancellation.
pub type Progress<'a> = &'a (dyn Fn(f32) -> ControlFlow<()> + Sync);

/// A callback that ignores progress and never cancels.
pub fn no_progress(_: f32) -> ControlFlow<()> {
    ControlFlow::Continue(())
}

/// The generator was cancelled through its [`Progress`] callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// Samples between two progress checks.
const TICK: usize = 1 << 15;

/// Per-sample progress of a generator loop over `total` samples, mapped onto `[a, b]` of the
/// whole operation. Without a callback every check is free.
#[derive(Clone, Copy)]
pub(crate) struct Ticker<'a> {
    p: Option<Progress<'a>>,
    total: usize,
    a: f32,
    b: f32,
}

impl std::fmt::Debug for Ticker<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ticker")
            .field("total", &self.total)
            .finish_non_exhaustive()
    }
}

impl<'a> Ticker<'a> {
    /// No progress, never cancels.
    pub(crate) fn none() -> Ticker<'static> {
        Ticker {
            p: None,
            total: 1,
            a: 0.0,
            b: 1.0,
        }
    }

    /// Report sample `i` of `total` as `a + (b − a)·i/total`.
    pub(crate) fn new(p: Progress<'a>, total: usize, a: f32, b: f32) -> Ticker<'a> {
        Ticker {
            p: Some(p),
            total: total.max(1),
            a,
            b,
        }
    }

    /// Check at every [`TICK`]-th sample `i`.
    #[inline]
    pub(crate) fn tick(&self, i: usize) -> Result<(), Cancelled> {
        if i.is_multiple_of(TICK) {
            self.report(i)
        } else {
            Ok(())
        }
    }

    /// Check now (sample `i` done).
    pub(crate) fn report(&self, i: usize) -> Result<(), Cancelled> {
        match self.p {
            Some(p) => {
                let f = self.a + (self.b - self.a) * (i as f32 / self.total as f32).min(1.0);
                if p(f).is_break() {
                    Err(Cancelled)
                } else {
                    Ok(())
                }
            }
            None => Ok(()),
        }
    }
}

/// Unwrap a generator result that cannot be cancelled (no callback).
pub(crate) fn uncancelled<T>(r: Result<T, Cancelled>) -> T {
    match r {
        Ok(v) => v,
        Err(Cancelled) => unreachable!("a generator without a progress callback never cancels"),
    }
}
