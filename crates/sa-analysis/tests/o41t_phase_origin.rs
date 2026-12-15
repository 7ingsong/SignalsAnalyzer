//! Tester's O-41 checks of `ChannelParams::phase_origin` / `ChannelAnalysis::first_symbol`
//! (GitHub #35): the same grid analysed from many starts (as the app's `channels_from` does,
//! a slice of the input with the timing and the origin moved), on exact and fractional LS
//! (SR ≠ Fd), with a virtual shift: `first_symbol` counts from the symbol at the origin (0
//! when the slice starts at the origin), and the values agree on the common symbols.

use sa_analysis::ofdm::{ChannelAnalysis, ChannelParams, analyze_channels};
use sa_core::{Complex32, Samples};

fn analytic(s: &Samples, sr: f64) -> Vec<Complex32> {
    sa_dsp::detect::analytic(s, sr, None, None, &sa_dsp::no_progress).unwrap()
}

/// Analysis of `z[start..]` with `c` given in `z` coordinates; the result back in them.
fn from(z: &[Complex32], sr: f64, c: &ChannelParams, start: usize) -> ChannelAnalysis {
    let mut q = *c;
    q.timing -= start as f64;
    q.phase_origin -= start as f64;
    let mut a = analyze_channels(&z[start..], sr, true, &q, &sa_dsp::no_progress).unwrap();
    for u in &mut a.symbol_starts {
        *u += start as f64;
    }
    a
}

/// Returns the worst relative difference on the first symbol of the analysis from the origin
/// (checked against `tol0`) and on the others (against 2e-3).
fn sweep(z: &[Complex32], sr: f64, c0: ChannelParams, starts: &[usize], tol0: f32) -> (f32, f32) {
    let mut worst = (0.0f32, 0.0f32);
    let ls = c0.ls;
    let mut c = c0;
    c.max_symbols = 120;
    for &f in starts {
        c.phase_origin = f as f64;
        // From the origin (the app without the option): symbol 0 is the symbol at the origin.
        let a = from(z, sr, &c, f);
        assert_eq!(a.first_symbol, 0, "start {f}: {}", a.symbol_starts[0]);
        let w0 = a.symbol_starts[0] - c.backoff - f as f64;
        assert!(
            (-1e-6..ls).contains(&w0),
            "start {f}: first window {w0} samples after the start"
        );
        // From sample 0 (the option): the same grid, first_symbol = −(symbols added).
        let b = from(z, sr, &c, 0);
        let d = (a.symbol_starts[0] - b.symbol_starts[0]) / ls;
        assert!((d - d.round()).abs() < 1e-6, "start {f}: grid {d}");
        let d = d.round() as usize;
        assert_eq!(b.first_symbol, -(d as i64), "start {f}");
        let n = a.nsym.min(b.nsym - d).min(40);
        for &bin in &a.channel_bins {
            for k in 0..n {
                let (va, vb) = (a.value(k, bin).unwrap(), b.value(k + d, bin).unwrap());
                let e = (va - vb).norm() / va.norm().max(1e-6);
                let tol = if k == 0 { tol0 } else { 2e-3 };
                assert!(
                    e <= tol,
                    "start {f} bin {bin} symbol {k}: {va} vs {vb} ({e:.2e})"
                );
                if k == 0 {
                    worst.0 = worst.0.max(e);
                } else {
                    worst.1 = worst.1.max(e);
                }
            }
        }
    }
    eprintln!(
        "worst relative difference: first symbol {:.2e}, others {:.2e}",
        worst.0, worst.1
    );
    worst
}

/// test2 at SR = Fd (exact LS 96), 12.3 Hz virtual shift: starts on and around symbol
/// boundaries of the FFT windows.
#[test]
fn first_symbol_and_values_exact_ls() {
    let mut p = sa_gen::OfdmParams::test2().with_duration(3.0);
    p.offset_hz = 12.3;
    let z = analytic(&sa_gen::ofdm(&p), 6400.0);
    let mut c = ChannelParams::new(80, 16, 96.0, 16.0);
    c.offset_hz = 12.3;
    // Window starts at 12 + k·96 (backoff 4).
    let mut starts = vec![0, 1, 11, 12, 13, 107, 108, 109];
    starts.extend((0..20).map(|i| 300 + i * 37));
    sweep(&z, 6400.0, c, &starts, 2e-3);
}

/// WinDRM-like at 8000 Hz: LS ≈ 213.35 samples (fractional), 3 Hz shift; many starts,
/// including ones a fraction of a sample around a window start.
#[test]
fn first_symbol_and_values_fractional_ls() {
    let (z, c, starts) = windrm_case();
    // The first symbol of the analysis from the origin: its FFT window may start within the
    // interpolator's half-length (32 samples) of the slice start, where the slice has no
    // samples (zeros); see `fractional_ls_first_symbol_exact`.
    sweep(&z, 8000.0, c, &starts, 0.1);
}

fn windrm_case() -> (Vec<Complex32>, ChannelParams, Vec<usize>) {
    let sr = 8000.0;
    let mut p = sa_gen::OfdmParams::windrm(sr).with_duration(6.0);
    p.offset_hz = 3.0;
    let z = analytic(&sa_gen::ofdm(&p), sr);
    let r = sr / p.fd;
    let ls = p.ls() as f64 * r;
    let mut c = ChannelParams::new(
        p.lu,
        (p.lg as f64 * r).round() as usize,
        ls,
        p.lg as f64 * r,
    );
    c.lu_frac = Some(p.lu as f64 * r);
    c.offset_hz = 3.0;
    let mut starts: Vec<usize> = (0..25).map(|i| 50 + i * 131).collect();
    // Around the window starts t0 − backoff + k·LS.
    for k in [3.0, 17.0, 29.0] {
        let w = c.timing - c.backoff + k * ls;
        starts.extend([w.floor() as usize, w.ceil() as usize, w.ceil() as usize + 1]);
    }
    (z, c, starts)
}

/// O-41 says the values agree on all common symbols. At SR ≠ Fd the analysis from the start
/// of the search interpolates its first window from a slice that begins at the search start,
/// so a window starting less than 32 samples after it is computed with zeros in place of the
/// samples before (≈1 % off); with the option the same symbol has its real neighbours.
#[test]
#[ignore = "FINDING (minor): first symbol differs by ~1 % across the toggle at SR != Fd (interpolator edge at the search start)"]
fn fractional_ls_first_symbol_exact() {
    let (z, c, starts) = windrm_case();
    sweep(&z, 8000.0, c, &starts, 2e-3);
}
