//! M2 tester: G-6 cancellation and progress of the long M2 operations.
//!
//! Each operation runs on a signal large enough to take a while; the progress callback asks
//! to stop at the first report ≥ 20 %, and the time from that request to the return of the
//! call must be < 200 ms. Uncancelled runs must report monotonically non-decreasing progress
//! ending at 1.0.

use std::ops::ControlFlow;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use sa_core::{Complex32, Samples};
use sa_dsp::Cancelled;
use sa_dsp::resample::{IQ_TO_REAL_CUTOFF, ResampleParams, iq_to_real, resample};
use sa_dsp::spectral::{BandSpec, filter_band, invert, remove_rect, shift, translate_down};

type Run<'a> =
    Box<dyn Fn(&(dyn Fn(f32) -> ControlFlow<()> + Sync)) -> Result<(), Cancelled> + Sync + 'a>;

fn big_real(n: usize) -> Samples {
    (0..n)
        .map(|i| ((i as f32) * 0.37).sin() * 0.3)
        .collect::<Vec<f32>>()
        .into()
}

fn big_complex(n: usize) -> Samples {
    (0..n)
        .map(|i| Complex32::from_polar(0.3, (i as f32) * 0.37))
        .collect::<Vec<Complex32>>()
        .into()
}

fn ops<'a>(r: &'a Samples, c: &'a Samples, cv: &'a [Complex32]) -> Vec<(&'static str, Run<'a>)> {
    let sr = 8000.0;
    let s = BandSpec::default();
    vec![
        (
            "filter real",
            Box::new(move |p| filter_band(r, sr, (1500.0, 2100.0), true, &s, p).map(drop)),
        ),
        (
            "remove band complex",
            Box::new(move |p| filter_band(c, sr, (-500.0, 700.0), false, &s, p).map(drop)),
        ),
        (
            "remove rect real",
            Box::new(move |p| {
                remove_rect(r, sr, (1000, r.len() - 1000), (1500.0, 2100.0), 40, &s, p).map(drop)
            }),
        ),
        (
            "shift real",
            Box::new(move |p| shift(r, sr, 123.4, &s, p).map(drop)),
        ),
        (
            "shift complex",
            Box::new(move |p| shift(c, sr, 123.4, &s, p).map(drop)),
        ),
        (
            "translate real",
            Box::new(move |p| translate_down(r, sr, (1500.0, 2100.0), 30.0, true, &s, p).map(drop)),
        ),
        (
            "invert band real",
            Box::new(move |p| invert(r, sr, Some((1500.0, 2100.0)), &s, p).map(drop)),
        ),
        (
            "resample real 8000→7014.32",
            Box::new(move |p| resample(r, sr, 7014.32, &ResampleParams::default(), p).map(drop)),
        ),
        (
            "resample complex 8000→1000",
            Box::new(move |p| resample(c, sr, 1000.0, &ResampleParams::default(), p).map(drop)),
        ),
        (
            "iq_to_real",
            Box::new(move |p| iq_to_real(cv, sr, IQ_TO_REAL_CUTOFF, p).map(drop)),
        ),
    ]
}

/// One cancelled run: stop at the first report ≥ 20 %; returns the result, the whole run time
/// and the time from the stop request to the return of the call.
fn cancelled_run(run: &Run<'_>) -> (Result<(), Cancelled>, Duration, Duration) {
    let asked: Mutex<Option<Instant>> = Mutex::new(None);
    let cb = |f: f32| {
        let mut a = asked.lock().unwrap();
        if a.is_some() {
            return ControlFlow::Break(());
        }
        if f >= 0.2 {
            *a = Some(Instant::now());
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    };
    let t = Instant::now();
    let res = run(&cb);
    let end = Instant::now();
    let latency = asked.lock().unwrap().map_or(Duration::ZERO, |a| end - a);
    (res, end - t, latency)
}

#[test]
fn g6_every_long_op_cancels_promptly() {
    // 20 M samples: every op reports progress in chunks whose cost does not grow with the
    // length, so the stop latency is the same on a longer signal (and larger in debug, the
    // build the fast suite runs, than in release).
    let n = 20_000_000;
    let r = big_real(n);
    let c = big_complex(n);
    let cv = c.as_complex().unwrap();
    // The ops run on rayon. On the global pool, a worker waiting inside this op's
    // `try_for_each` may steal the root job of a parallel test in this binary (the
    // progress test below) and can only return after finishing it: on a slow CI runner
    // that showed up as a 10 s "stop latency" that was not the op's own. A dedicated pool
    // keeps the measurement to this op's own chunks.
    let pool = rayon::ThreadPoolBuilder::new()
        .thread_name(|i| format!("m2-cancel-{i}"))
        .build()
        .unwrap();
    let mut failures = Vec::new();
    for (name, run) in ops(&r, &c, cv) {
        pool.install(|| {
            // (No uncancelled reference run: its time was only printed, and every op runs to
            // completion in `g6_progress_is_monotonic_and_completes`.)
            // Cancel at the first report ≥ 20 %. One retry absorbs a single preemption
            // spike on a loaded runner; a real uncancellable stretch fails both runs.
            let report = |(res, total, latency): &(Result<(), Cancelled>, Duration, Duration),
                          tag: &str| {
                println!(
                    "{name}: cancelled run {:.0} ms, stop latency {:.1} ms, result {:?}{tag}",
                    total.as_secs_f64() * 1e3,
                    latency.as_secs_f64() * 1e3,
                    res.as_ref().err(),
                );
            };
            let mut attempt = cancelled_run(&run);
            report(&attempt, "");
            if attempt.0 == Err(Cancelled) && attempt.2 > Duration::from_millis(200) {
                attempt = cancelled_run(&run);
                report(&attempt, " (retry)");
            }
            let (res, _, latency) = attempt;
            if res != Err(Cancelled) || latency > Duration::from_millis(200) {
                failures.push(format!("{name}: {res:?} latency {latency:?}"));
            }
        });
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn g6_progress_is_monotonic_and_completes() {
    let n = 8_000_000;
    let r = big_real(n);
    let c = big_complex(n);
    let cv = c.as_complex().unwrap();
    let mut failures = Vec::new();
    for (name, run) in ops(&r, &c, cv) {
        let seen = Mutex::new(Vec::<f32>::new());
        run(&|f| {
            seen.lock().unwrap().push(f);
            ControlFlow::Continue(())
        })
        .unwrap();
        let v = seen.into_inner().unwrap();
        let back = v.windows(2).filter(|w| w[1] < w[0]).count();
        let last = v.last().copied().unwrap_or(f32::NAN);
        let in_range = v.iter().all(|f| (0.0..=1.0).contains(f));
        println!(
            "{name}: {} reports, {back} backward steps, last {last}, all in [0,1]: {in_range}",
            v.len()
        );
        if back > 0 || last != 1.0 || !in_range {
            failures.push(format!("{name}: {back} backward steps, last {last}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
