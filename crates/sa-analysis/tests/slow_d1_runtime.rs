//! D-1 runtime: the auto phase sync of a 15-minute phase-detector output at 48 kHz,
//! 24 000.256 Bd GMSK (≈ 2 samples per symbol: the candidates compared on windows of an
//! upsampled copy, the winner timed over the whole fragment block-wise), Br entered 24 000:
//! within a few seconds, and the auto demodulation within that of the manual one. The resident
//! memory each step adds is printed (sampled with `ps` where available). Release build
//! (`scripts/test.sh slow`).

mod d1t_common;

use d1t_common::*;
use sa_analysis::fsk;
use sa_core::Selection;
use sa_dsp::no_progress;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Resident set size of this process, MB (None where `ps` is not available).
fn rss_mb() -> Option<f64> {
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()?;
    let kb: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    Some(kb / 1024.0)
}

/// Runs `f`, returning its result, the seconds it took and the peak resident memory above the
/// level before it (MB, sampled every 20 ms; NaN without `ps`).
fn measured<T: Send>(f: impl FnOnce() -> T + Send) -> (T, f64, f64) {
    let before = rss_mb().unwrap_or(f64::NAN);
    let peak = AtomicU64::new(0f64.to_bits());
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                if let Some(m) = rss_mb() {
                    let p = f64::from_bits(peak.load(Ordering::Relaxed));
                    peak.store(p.max(m).to_bits(), Ordering::Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        });
        let t0 = std::time::Instant::now();
        let r = f();
        let el = t0.elapsed().as_secs_f64();
        done.store(true, Ordering::Relaxed);
        let p = f64::from_bits(peak.load(Ordering::Relaxed));
        (r, el, p - before)
    })
}

#[test]
fn d1_two_sps_timing_of_15_minutes_at_48k() {
    let sr = 48_000.0;
    let br = 24_000.256;
    let n_sym = (15.0 * 60.0 * br) as usize;
    let c = make(Kind::Gmsk { bt: 0.3 }, sr, sr / br, n_sym, 5, Some(30.0));
    let x = c.sig.samples.as_real().unwrap();
    let n = x.len();
    let range = (1000, n - 1000);
    let (t, el, mem) =
        measured(|| fsk::demod::symbol_timing_with(x, range, sr, 24_000.0, &no_progress).unwrap());
    println!(
        "15 min @ 48 kHz, 24000.256 Bd GMSK, Br 24000: timing {el:.2} s (+{mem:.0} MB), \
         tracked {:.4}, line {:.1} dB, locked {}, mirror ambiguous {}",
        t.br_tracked, t.line_db, t.locked, t.mirror_ambiguous
    );
    assert!((t.br_tracked - br).abs() < 0.01, "tracked {}", t.br_tracked);
    assert!(t.locked && !t.mirror_ambiguous);
    // The whole demodulation (timing and decisions), and with the manual phase.
    let sel = Selection::default().with_time(range.0, range.1);
    let (r, el_dem, mem_dem) = measured(|| c.demod(&sel, &c.params(24_000.0)));
    let n_dem = r.symbols.len();
    drop(r);
    let mut p = c.params(br);
    p.auto_phase = false;
    let (r, el_man, mem_man) = measured(|| c.demod(&sel, &p));
    drop(r);
    // SA's `A` (phase only, no Br tracking) at the true Br.
    let mut pp = c.params(br);
    pp.track = false;
    let (r, el_ph, mem_ph) = measured(|| c.demod(&sel, &pp));
    let ph_locked = r.timing.locked;
    drop(r);
    println!(
        "demodulate (track): {el_dem:.2} s (+{mem_dem:.0} MB), {n_dem} symbols; manual phase: \
         {el_man:.2} s (+{mem_man:.0} MB); phase only: {el_ph:.2} s (+{mem_ph:.0} MB)"
    );
    assert!(ph_locked, "phase only at the true Br: eye open");
    // A few seconds on a desktop (≈ 3…5.5 s on the reference Mac); the shared CI runners (`CI`
    // set) are up to about 6× slower here (32.5 s measured on GitHub's Linux runner): there the
    // bound only catches a gross slowdown.
    let limit = if std::env::var_os("CI").is_some() {
        60.0
    } else {
        10.0
    };
    assert!(el <= limit, "timing {el} s (limit {limit} s)");
    assert!(
        el_dem <= limit + el_man,
        "demodulate {el_dem} s (manual {el_man} s)"
    );
    // The phase search reads at most 50 000 instants: about the manual phase's time.
    assert!(
        el_ph <= 0.5 * limit + el_man,
        "phase only {el_ph} s (manual {el_man} s)"
    );
}
