//! Integration tests for `sa-jobs` (G-6/G-7 groundwork): prompt cooperative cancellation,
//! monotonic progress, drop semantics, panic capture.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use sa_jobs::{Cancelled, JobOutcome, spawn};

fn wait_finished<T>(h: &sa_jobs::JobHandle<T>, timeout: Duration) -> Duration {
    let t0 = Instant::now();
    while !h.is_finished() {
        assert!(
            t0.elapsed() < timeout,
            "job did not finish within {timeout:?}"
        );
        std::thread::yield_now();
    }
    t0.elapsed()
}

/// A cooperative job doing ~0.2 ms work units between checks.
fn busy_work(units: u64) -> impl FnOnce(&sa_jobs::JobContext) -> Result<u64, Cancelled> {
    move |ctx| {
        let mut acc = 0u64;
        for u in 0..units {
            ctx.check()?;
            let t = Instant::now();
            while t.elapsed() < Duration::from_micros(200) {
                acc = acc.wrapping_mul(6364136223846793005).wrapping_add(u);
            }
            ctx.set_progress(u as f32 / units as f32);
        }
        Ok(acc)
    }
}

#[test]
fn cancel_mid_job_is_prompt() {
    let mut worst = Duration::ZERO;
    for _ in 0..20 {
        let mut h = spawn("busy", busy_work(1_000_000));
        // Let it get going.
        while h.progress() == 0.0 {
            std::thread::yield_now();
        }
        let p_before = h.progress();
        assert!(p_before > 0.0 && p_before < 0.5);
        h.cancel();
        let dt = wait_finished(&h, Duration::from_secs(5));
        worst = worst.max(dt);
        assert!(matches!(h.take_result(), Some(JobOutcome::Cancelled)));
        assert!(
            h.progress() < 1.0,
            "a cancelled job must not report completion"
        );
    }
    println!("cancel latency worst of 20: {worst:?} (target < 100 ms)");
    assert!(
        worst < Duration::from_millis(100),
        "cancel latency {worst:?}"
    );
}

#[test]
fn progress_is_monotonic_and_ends_at_one() {
    let steps = 2000u32;
    let mut h = spawn("ramp", move |ctx| {
        for i in 0..=steps {
            ctx.set_progress(i as f32 / steps as f32 * 0.9);
            if i % 50 == 0 {
                std::thread::sleep(Duration::from_micros(200));
            }
        }
        Ok(())
    });
    let mut seen = vec![h.progress()];
    while !h.is_finished() {
        seen.push(h.progress());
        std::thread::yield_now();
    }
    seen.push(h.progress());
    assert!(
        seen.windows(2).all(|w| w[0] <= w[1]),
        "progress went backwards: {:?}",
        seen.windows(2).find(|w| w[0] > w[1])
    );
    assert!(seen.iter().all(|p| (0.0..=1.0).contains(p)));
    assert_eq!(*seen.last().unwrap(), 1.0, "Done sets progress to 1.0");
    assert!(seen.len() > 2, "observer saw intermediate values");
    assert!(matches!(h.take_result(), Some(JobOutcome::Done(()))));
}

#[test]
fn drop_cancels_and_does_not_block() {
    let observed = Arc::new(AtomicBool::new(false));
    let o2 = Arc::clone(&observed);
    let (started_tx, started_rx) = mpsc::channel();
    let h = spawn("bg", move |ctx| {
        started_tx.send(()).unwrap();
        loop {
            if ctx.is_cancelled() {
                o2.store(true, Ordering::SeqCst);
                return Err::<(), _>(Cancelled);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    });
    started_rx.recv().unwrap();
    let t0 = Instant::now();
    drop(h);
    assert!(
        t0.elapsed() < Duration::from_millis(20),
        "drop must not join"
    );
    let t0 = Instant::now();
    while !observed.load(Ordering::SeqCst) {
        assert!(
            t0.elapsed() < Duration::from_millis(100),
            "job did not see the cancel"
        );
        std::thread::yield_now();
    }

    // Dropping the handle of a job that ignores cancellation returns immediately too.
    let h = spawn("stubborn", |_| {
        std::thread::sleep(Duration::from_millis(300));
        Ok(1)
    });
    let t0 = Instant::now();
    drop(h);
    assert!(t0.elapsed() < Duration::from_millis(20));
}

#[test]
fn drop_after_finish_is_fine() {
    let h = spawn("quick", |_| Ok(5));
    wait_finished(&h, Duration::from_secs(5));
    assert!(!h.is_cancel_requested());
    drop(h); // must not panic
}

#[test]
fn panic_payloads_are_captured() {
    let h = spawn::<(), _>("str", |_| panic!("static message"));
    assert!(matches!(h.join(), Some(JobOutcome::Panicked(m)) if m == "static message"));

    let n = 42;
    let h = spawn::<(), _>("string", move |_| panic!("formatted {n}"));
    assert!(matches!(h.join(), Some(JobOutcome::Panicked(m)) if m == "formatted 42"));

    let h = spawn::<(), _>("other", |_| std::panic::panic_any(17u32));
    assert!(matches!(h.join(), Some(JobOutcome::Panicked(_))));

    // Index out of bounds inside DSP-like code.
    let mut h = spawn("oob", |_| {
        let v: Vec<f32> = vec![1.0; 3];
        let i = v.len() + std::hint::black_box(2);
        Ok(v[i])
    });
    wait_finished(&h, Duration::from_secs(5));
    match h.take_result() {
        Some(JobOutcome::Panicked(m)) => assert!(m.contains("out of bounds"), "{m}"),
        other => panic!("unexpected {other:?}"),
    }
    // The process (and other jobs) keep working after a panic.
    assert!(matches!(
        spawn("after", |_| Ok(1)).join(),
        Some(JobOutcome::Done(1))
    ));
}

#[test]
fn many_concurrent_jobs_independent() {
    let counter = Arc::new(AtomicUsize::new(0));
    let handles: Vec<_> = (0..32)
        .map(|i| {
            let c = Arc::clone(&counter);
            spawn(format!("job {i}"), move |ctx| {
                for _ in 0..100 {
                    ctx.check()?;
                    std::thread::sleep(Duration::from_micros(100));
                }
                c.fetch_add(1, Ordering::SeqCst);
                Ok(i)
            })
        })
        .collect();
    // Cancel the odd ones.
    for (i, h) in handles.iter().enumerate() {
        assert_eq!(h.name(), format!("job {i}"));
        if i % 2 == 1 {
            h.cancel();
        }
    }
    let mut done = 0;
    for (i, h) in handles.into_iter().enumerate() {
        match h.join() {
            Some(JobOutcome::Done(v)) => {
                assert_eq!(v, i);
                assert_eq!(i % 2, 0, "cancelled job {i} completed");
                done += 1;
            }
            Some(JobOutcome::Cancelled) => assert_eq!(i % 2, 1),
            other => panic!("job {i}: {other:?}"),
        }
    }
    assert!(done >= 16);
    assert_eq!(counter.load(Ordering::SeqCst), done);
}

#[test]
fn join_and_take_result_semantics() {
    let mut h = spawn("x", |_| Ok("value".to_string()));
    wait_finished(&h, Duration::from_secs(5));
    assert!(matches!(h.take_result(), Some(JobOutcome::Done(ref s)) if s == "value"));
    assert!(h.take_result().is_none());
    assert!(h.join().is_none(), "join after take returns None");

    // Cancel before the job even checks: first check() returns Cancelled.
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let h = spawn("late", move |ctx| {
        go_rx.recv().unwrap();
        ctx.check()?;
        Ok(())
    });
    h.cancel();
    go_tx.send(()).unwrap();
    assert!(matches!(h.join(), Some(JobOutcome::Cancelled)));

    // A nested token shares state with the handle.
    let h = spawn("nested", |ctx| {
        let tok = ctx.cancel_token().clone();
        let t0 = Instant::now();
        while !tok.is_cancelled() {
            if t0.elapsed() > Duration::from_secs(5) {
                return Ok(false);
            }
            std::thread::yield_now();
        }
        Err(Cancelled)
    });
    h.cancel();
    assert!(matches!(h.join(), Some(JobOutcome::Cancelled)));
}
