//! Shared helpers of the M5 tester suites (`m5t_*.rs`): FSK synthesis with known symbols,
//! noise at a given Es/N0 or in-band SNR, phase detector through the op registry, SER
//! against the source.
#![allow(dead_code)]

use sa_analysis::fsk::{self, FskDemodParams, FskDemodResult};
use sa_analysis::{OpKind, Operation};
use sa_core::{Samples, Selection, Signal, SignalParams};
use sa_dsp::no_progress;
use sa_gen::{FmParams, FreqPulse, FskParams};

pub fn fsk_p(
    levels: u32,
    shift: f64,
    baud: f64,
    sr: f64,
    fc: f64,
    secs: f64,
    seed: u64,
) -> FskParams {
    FskParams {
        sample_rate: sr,
        carrier: fc,
        shift,
        levels,
        baud,
        len: (secs * sr) as usize,
        amp: 0.5,
        complex: false,
        seed,
    }
}

/// Full band of a signal kind: sr/2 (real) or sr (complex).
pub fn full_band(x: &Samples, sr: f64) -> f64 {
    match x {
        Samples::Real(_) => sr / 2.0,
        Samples::Complex(_) => sr,
    }
}

/// AWGN for a given Es/N0 (dB) at symbol rate `br`.
pub fn awgn_esn0(x: &Samples, sr: f64, br: f64, esn0_db: f64, seed: u64) -> Samples {
    // SNR(full band) = Es/N0 · Br / B_full.
    let snr = esn0_db - 10.0 * (full_band(x, sr) / br).log10();
    sa_gen::add_awgn(x, snr, seed)
}

/// AWGN for a given SNR (dB) inside a bandwidth `bw` (Hz).
pub fn awgn_inband(x: &Samples, sr: f64, bw: f64, snr_db: f64, seed: u64) -> Samples {
    let snr = snr_db - 10.0 * (full_band(x, sr) / bw).log10();
    sa_gen::add_awgn(x, snr, seed)
}

pub fn real(s: &Signal) -> &[f32] {
    s.samples.as_real().unwrap()
}

/// Phase detector over the op registry. `br`: document Br (auto LPF 1.5·Br); `fc`: explicit
/// LPF cut-off; `lpf_off`: no LPF.
pub fn pd_full(
    sig: &Signal,
    band: (f64, f64),
    br: Option<f64>,
    fc: Option<f64>,
    lpf_off: bool,
) -> sa_analysis::ops::Derived {
    let mut parent = SignalParams::default();
    parent.set_baud_rate(br, sa_core::ParamSource::Manual);
    let mut op = Operation::new(OpKind::PhaseDetector);
    op.params.cutoff_hz = fc;
    if lpf_off {
        op.params.lpf = Some(false);
    }
    let sel = Selection::default().with_freq(band.0, band.1);
    op.apply(sig, &sel, &parent, &no_progress).unwrap()
}

pub fn pd(sig: &Signal, band: (f64, f64), br: Option<f64>) -> Signal {
    let d = pd_full(sig, band, br, None, false);
    assert!(d.params.hz_scale);
    d.signal
}

pub fn fm(sr: f64, fc: f64, br: f64, dev: &[f64], pulse: FreqPulse, complex: bool) -> Samples {
    let len = ((dev.len() as f64 - 2.0) / br * sr) as usize;
    sa_gen::fm_symbols(
        &FmParams {
            sample_rate: sr,
            carrier: fc,
            baud: br,
            len,
            amp: 0.5,
            pulse,
            complex,
        },
        dev,
    )
}

pub fn demod(f: &Signal, br: f64, m: u32, lo: f64, hi: f64) -> FskDemodResult {
    let dp = FskDemodParams::new(br, m, lo, hi);
    fsk::demodulate(f, &Selection::default(), &dp, &no_progress).unwrap()
}

/// [`demod`] with the Br tracking on (`Track`: Br search, bursts timed one by one).
pub fn demod_track(f: &Signal, br: f64, m: u32, lo: f64, hi: f64) -> FskDemodResult {
    let mut dp = FskDemodParams::new(br, m, lo, hi);
    dp.track = true;
    fsk::demodulate(f, &Selection::default(), &dp, &no_progress).unwrap()
}

/// SER of a demodulation against the source symbols: the instant `t` belongs to source
/// symbol `round(t/sps − ½) + off`; the best offset in −2…2 is used. Returns
/// `(ser, symbols compared, offset)`. Symbols with index in `skip` (predicate) are ignored.
pub fn ser_off(
    r: &FskDemodResult,
    src: &[u32],
    sps: f64,
    skip: &dyn Fn(usize) -> bool,
) -> (f64, usize, i64) {
    let mut best = (f64::INFINITY, 0usize, 0i64);
    for off in -2i64..=2 {
        let (mut e, mut n) = (0usize, 0usize);
        for (&t, &s) in r.instants.iter().zip(&r.symbols) {
            let k = (t / sps - 0.5).round() as i64 + off;
            if k < 2 || k as usize + 2 >= src.len() || skip(k as usize) {
                continue;
            }
            n += 1;
            if src[k as usize] != s {
                e += 1;
            }
        }
        let rate = e as f64 / n.max(1) as f64;
        if rate < best.0 {
            best = (rate, n, off);
        }
    }
    best
}

pub fn ser(r: &FskDemodResult, src: &[u32], sps: f64) -> (f64, usize) {
    let (e, n, _) = ser_off(r, src, sps, &|_| false);
    (e, n)
}

/// Q function.
pub fn q(x: f64) -> f64 {
    0.5 * (1.0 - sa_gen::erf(x / std::f64::consts::SQRT_2))
}

pub fn db(x: f64) -> f64 {
    10f64.powf(x / 10.0)
}

/// Eb/N0 (dB) where a monotone curve `(ebn0_db, rate)` crosses `target` (log-linear interp).
pub fn crossing(curve: &[(f64, f64)], target: f64) -> Option<f64> {
    for w in curve.windows(2) {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        if y0 >= target && y1 <= target && y0 > 0.0 {
            // A point without errors counts as 0.3 errors (below one in the sample).
            let y1 = y1.max(1e-7);
            let (l0, l1, lt) = (y0.ln(), y1.ln(), target.ln());
            return Some(x0 + (x1 - x0) * (l0 - lt) / (l0 - l1));
        }
    }
    None
}
