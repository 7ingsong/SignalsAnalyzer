//! The live upper graph of PhasePlane (P-36…P-39, GitHub #25): SA's ISD-corrector graph
//! shows, as soon as `Mode`, `N` or `Blocks` change, the spectrum of one window of
//! `Blocks × 512` samples of the record:
//!
//! * **AM** — the spectrum of the envelope `|z|²` (DC removed), 0…Fs/2: its line at Br shows
//!   the symbol rate; a click on it sets BR ([`IsdViewSpectrum::value_at_peak`]).
//! * **X^N** — the spectrum of `b^N` with `b = z·e^{−j2π·Carrier·t}` (the record mixed down
//!   by the current carrier) and `b^N` normalized to the magnitude of `b`
//!   ([`sa_dsp::involution::Normalize::Magnitude`]). It is shown on the axis
//!   `N·Carrier + f`, so the line of a PSK-M signal (`M | N`) sits at `N·Fc`; a click on it
//!   sets `Carrier = f_peak / N`, and the re-computed graph then has the line at its centre
//!   (SA's fixed centre cursor). A line farther than `Fs/2` from `N·Carrier` (a carrier
//!   more than `Fs/(2N)` off) wraps around.
//!
//! `z` is the analytic signal of the window (real input) or the samples (I/Q input); in X^N mode
//! it is limited to the H band of the selection when there is one (FFT mask over the window),
//! in AM mode it is the whole band, as SA shows the envelope (its spectrum has a floor up to
//! Fs/2 instead of ending at the width of the H band). Non-finite samples count as 0. The spectrum is a Welch average (segments of about a quarter of the window,
//! ×4 zero padding), so a line is found within one bin `df` of [`IsdViewSpectrum::spec`]
//! after [`snap_peak`] (parabolic interpolation of the strongest bin near the click): BR within
//! `df`, Carrier within `df / N`.
//!
//! The window is `[start, start + Blocks·512)` inside the V range of the selection (the whole
//! record without V markers), clamped to it; a record shorter than the window is used whole.

use std::f64::consts::TAU;

use rustfft::FftPlanner;
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_dsp::progress::Progress;
use sa_dsp::spectrum::{PowerSpectrum, WelchParams};
use serde::{Deserialize, Serialize};

use crate::ops::OpError;

/// Samples of one block (SA: "one block is 512 samples").
pub const BLOCK_LEN: usize = 512;
/// Most blocks of a window (the `More ▾` field of the corrector goes to 200).
pub const MAX_BLOCKS: usize = 200;
/// Fewest samples of a window the graph is computed for.
pub const MIN_WINDOW: usize = 64;
/// Lowest AM line taken as a BR, in bins of the spectrum (below: DC leakage; `sa isd-view`
/// skips the same bins).
pub const AM_MIN_BINS: f64 = 3.0;

/// What the graph shows.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ViewMode {
    /// Spectrum of the envelope (symbol-rate line).
    Am,
    /// Spectrum of the N-th power of the record mixed down by the carrier (line at N·Fc).
    Xn(u32),
}

/// Parameters of [`compute`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IsdViewParams {
    pub mode: ViewMode,
    /// Window length in blocks of [`BLOCK_LEN`] samples (clamped to 1…[`MAX_BLOCKS`]).
    pub blocks: usize,
    /// First sample of the window (absolute; clamped into the selection).
    pub start: usize,
    /// Carrier (Hz) the record is mixed down by in X^N mode (ignored in AM).
    pub carrier: f64,
}

/// Result of [`compute`].
#[derive(Debug, Clone, PartialEq)]
pub struct IsdViewSpectrum {
    /// The parameters it was computed with.
    pub params: IsdViewParams,
    /// The spectrum: 0…Fs/2 (AM) or −Fs/2…Fs/2 relative to `N·carrier` (X^N).
    pub spec: PowerSpectrum,
    /// The analysed window `[start, end)` (absolute samples).
    pub window: (usize, usize),
    /// The V range of the selection the window moves in (absolute samples).
    pub range: (usize, usize),
}

impl IsdViewSpectrum {
    /// Offset of the display axis: frequency of the spectrum's 0 Hz (`N·carrier` in X^N
    /// mode, 0 in AM).
    pub fn axis_offset(&self) -> f64 {
        match self.params.mode {
            ViewMode::Am => 0.0,
            ViewMode::Xn(n) => f64::from(n.max(1)) * self.params.carrier,
        }
    }

    /// The value a peak at display frequency `f` gives: BR = `f` (AM), Carrier = `f / N`
    /// (X^N).
    pub fn value_at_peak(&self, f: f64) -> f64 {
        match self.params.mode {
            ViewMode::Am => f,
            ViewMode::Xn(n) => f / f64::from(n.max(1)),
        }
    }

    /// Least prominence of a line of this graph ([`AM_LINE_MIN_PROMINENCE_DB`] in AM,
    /// [`LINE_MIN_PROMINENCE_DB`] in X^N).
    pub fn min_prominence_db(&self) -> f64 {
        match self.params.mode {
            ViewMode::Am => AM_LINE_MIN_PROMINENCE_DB,
            ViewMode::Xn(_) => LINE_MIN_PROMINENCE_DB,
        }
    }

    /// The strongest line of the graph, in display Hz (AM: from [`AM_MIN_BINS`] bins up), as
    /// [`strongest_line`]; `None` on a spectrum without a line (noise, a flat record).
    pub fn strongest(&self) -> Option<f64> {
        let lo = match self.params.mode {
            ViewMode::Am => AM_MIN_BINS as usize,
            ViewMode::Xn(_) => 0,
        };
        strongest_line(&self.spec, lo, self.min_prominence_db()).map(|f| f + self.axis_offset())
    }

    /// Snap a click at display frequency `f` to the strongest line within `tol_hz`
    /// ([`line_near`]: a bin that is no line, e.g. noise or a flat record, gives nothing).
    /// Returns the line (display Hz) and [`Self::value_at_peak`] of it. In AM a line below
    /// [`AM_MIN_BINS`] bins (DC leakage) gives nothing.
    pub fn pick_line(&self, f: f64, tol_hz: f64) -> Option<(f64, f64)> {
        let off = self.axis_offset();
        let line = line_near(&self.spec, f - off, tol_hz, self.min_prominence_db())? + off;
        let v = self.value_at_peak(line);
        let ok = match self.params.mode {
            ViewMode::Am => v >= AM_MIN_BINS * self.spec.df,
            ViewMode::Xn(_) => true,
        };
        (v.is_finite() && ok).then_some((line, v))
    }

    /// The value of [`Self::pick_line`]: BR (AM) or Carrier (X^N).
    pub fn pick(&self, f: f64, tol_hz: f64) -> Option<f64> {
        self.pick_line(f, tol_hz).map(|(_, v)| v)
    }

    /// X^N mode: [`line_to_noise_db`] of the line at the centre `N·carrier` (the red cursor)
    /// for the symbol rate `br`, with or without the ±Br sidebands in the noise (SA's `(B)`,
    /// P-54). `None` in AM mode.
    pub fn line_to_noise_db(&self, br: f64, exclude_sidebands: bool) -> Option<f64> {
        match self.params.mode {
            ViewMode::Am => None,
            ViewMode::Xn(_) => line_to_noise_db(&self.spec, 0.0, br, exclude_sidebands),
        }
    }
}

/// The window `[s, e)` of `blocks × 512` samples from `start` inside `range`: clamped to it,
/// the whole range when it is shorter.
pub fn window_of(range: (usize, usize), blocks: usize, start: usize) -> (usize, usize) {
    let (a, b) = (range.0.min(range.1), range.0.max(range.1));
    let len = (blocks.clamp(1, MAX_BLOCKS) * BLOCK_LEN).min(b - a);
    let s = start.clamp(a, b - len);
    (s, s + len)
}

/// The V range of `sel` in a record of `len` samples (the whole record without V markers).
pub fn range_of(sel: &Selection, len: usize) -> (usize, usize) {
    sel.time_clamped(len).unwrap_or((0, len))
}

/// A bin is an X^N line when it stands at least this much above the median level of its
/// neighbourhood ([`PowerSpectrum::prominence`], the rule of the spectrum peak lists).
pub const LINE_MIN_PROMINENCE_DB: f64 = sa_dsp::spectrum::DEFAULT_MIN_PROMINENCE_DB;

/// Least prominence of an AM (clock) line. The envelope's clock line is weak next to its
/// continuous spectrum when a Welch segment holds few symbols (RRC 0.35, 48 kHz, 2400 Bd,
/// 30 blocks: 4.8…5.2 dB), while the strongest noise bin within ±5 px of a click reads at most
/// about 4 dB (8 / 11 / 48 kHz, 600…16000 Bd, SNR 12 / 25 dB, 10…50 blocks; near DC at the
/// default zoom −7…4 dB).
pub const AM_LINE_MIN_PROMINENCE_DB: f64 = 4.5;

/// [`snap_peak`], but only when the strongest bin near `f` is a line (prominence at least
/// `min_db`): a click on noise or on a flat record gives `None`.
pub fn line_near(spec: &PowerSpectrum, f: f64, tol_hz: f64, min_db: f64) -> Option<f64> {
    let (k, f) = snap_bin(spec, f, tol_hz)?;
    (spec.prominence(k) >= min_db).then_some(f)
}

/// The strongest line of `spec` from bin `lo` up: the highest bin among those with a
/// prominence of at least `min_db`, refined as in [`snap_peak`] (spectrum Hz); `None` when no
/// bin is a line.
pub fn strongest_line(spec: &PowerSpectrum, lo: usize, min_db: f64) -> Option<f64> {
    let k = (lo..spec.db.len())
        .filter(|&k| spec.db[k].is_finite())
        .filter(|&k| spec.prominence(k) >= min_db)
        .max_by(|&a, &b| spec.db[a].total_cmp(&spec.db[b]))?;
    snap_bin(spec, spec.freq(k), spec.df).map(|(_, f)| f)
}

/// Half-width (Br) of the neighbourhood of an X^N line whose bins are its noise in
/// [`line_to_noise_db`]: it holds the expected ±Br sidebands.
pub const NOISE_SPAN_BR: f64 = 1.5;

/// Peak-to-noise of the X^N line near `line` (spectrum Hz), dB — the figure of the X^N graph
/// that SA's **`(B)`** checkbox changes (P-54).
///
/// The line is the strongest bin within one main lobe (±4 segment bins of the Blackman-Harris
/// window) of `line`; the noise is the mean power (linear) of the bins within
/// ±[`NOISE_SPAN_BR`]·`br` of it, without the line's own main lobe. With `exclude_sidebands`
/// (`(B)` on) the main lobes at `line ± br` are left out of the noise as well: the sidebands
/// of the symbol rate (the clock lines of `|z|^N`) are a property of the signal, not noise,
/// so the figure is the line over the noise floor alone. `None` when the spectrum has no
/// finite bin at `line`, no noise bin is left, or `br` is not positive.
pub fn line_to_noise_db(
    spec: &PowerSpectrum,
    line: f64,
    br: f64,
    exclude_sidebands: bool,
) -> Option<f64> {
    let n = spec.db.len();
    if n == 0 || !(br.is_finite() && br > 0.0 && spec.df > 0.0) {
        return None;
    }
    let pad = (spec.fft_len / spec.seg_len.max(1)).max(1);
    let lobe = (4 * pad) as f64;
    let kc = spec.bin_of(line).round();
    if !kc.is_finite() {
        return None;
    }
    let lo = (kc - lobe).max(0.0);
    let hi = (kc + lobe).min((n - 1) as f64);
    if lo > hi {
        return None;
    }
    let kl = (lo as usize..=hi as usize)
        .filter(|&k| spec.db[k].is_finite())
        .max_by(|&a, &b| spec.db[a].total_cmp(&spec.db[b]))?;
    let fl = spec.freq(kl);
    let sb = br / spec.df;
    let excluded = |k: usize| {
        let d = k as f64 - kl as f64;
        d.abs() <= lobe || exclude_sidebands && ((d - sb).abs() <= lobe || (d + sb).abs() <= lobe)
    };
    let span = (NOISE_SPAN_BR * br / spec.df).ceil();
    let a = (spec.bin_of(fl) - span).max(0.0) as usize;
    let b = ((spec.bin_of(fl) + span) as usize).min(n - 1);
    let (mut sum, mut cnt) = (0.0f64, 0usize);
    for (k, &v) in spec.db.iter().enumerate().take(b + 1).skip(a) {
        if excluded(k) || !v.is_finite() {
            continue;
        }
        sum += 10f64.powf(f64::from(v) / 10.0);
        cnt += 1;
    }
    if cnt == 0 || sum <= 0.0 {
        return None;
    }
    Some(f64::from(spec.db[kl]) - 10.0 * (sum / cnt as f64).log10())
}

/// The strongest bin of `spec` within `tol_hz` of `f` (spectrum frequency), refined by a
/// parabola through it and its neighbours (dB); `None` without a finite bin there. No line
/// test: see [`line_near`].
pub fn snap_peak(spec: &PowerSpectrum, f: f64, tol_hz: f64) -> Option<f64> {
    snap_bin(spec, f, tol_hz).map(|(_, f)| f)
}

/// [`snap_peak`] with the bin index.
fn snap_bin(spec: &PowerSpectrum, f: f64, tol_hz: f64) -> Option<(usize, f64)> {
    let n = spec.db.len();
    if n == 0 || !f.is_finite() || !spec.df.is_finite() || spec.df <= 0.0 {
        return None;
    }
    let tol = if tol_hz.is_finite() {
        tol_hz.max(spec.df)
    } else {
        spec.df
    };
    let lo = spec.bin_of(f - tol).ceil().max(0.0);
    let hi = spec.bin_of(f + tol).floor().min((n - 1) as f64);
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return None;
    }
    let (lo, hi) = (lo as usize, hi as usize);
    let k = (lo..=hi)
        .filter(|&k| spec.db[k].is_finite())
        .max_by(|&a, &b| spec.db[a].total_cmp(&spec.db[b]))?;
    let mut d = 0.0;
    if k > 0 && k + 1 < n {
        let (y0, y1, y2) = (
            f64::from(spec.db[k - 1]),
            f64::from(spec.db[k]),
            f64::from(spec.db[k + 1]),
        );
        let den = y0 - 2.0 * y1 + y2;
        if y0.is_finite() && y2.is_finite() && den < 0.0 {
            d = (0.5 * (y0 - y2) / den).clamp(-0.5, 0.5);
        }
    }
    Some((k, spec.freq(k) + d * spec.df))
}

/// Compute the graph for `p` on `signal` (V range and H band of `sel`). Cancellable through
/// `progress`.
pub fn compute(
    signal: &Signal,
    sel: &Selection,
    p: &IsdViewParams,
    progress: Progress<'_>,
) -> Result<IsdViewSpectrum, OpError> {
    let sr = signal.info.sample_rate;
    if !(sr.is_finite() && sr > 0.0) {
        return Err(OpError::Invalid("no valid sample rate".into()));
    }
    if let ViewMode::Xn(n) = p.mode
        && !(1..=64).contains(&n)
    {
        return Err(OpError::Invalid(format!("N = {n} is out of range")));
    }
    let range = range_of(sel, signal.samples.len());
    let window = window_of(range, p.blocks, p.start);
    let len = window.1 - window.0;
    if len < MIN_WINDOW {
        return Err(OpError::Invalid(format!(
            "the record is too short for the graph ({len} samples, at least {MIN_WINDOW})"
        )));
    }
    if progress(0.0).is_break() {
        return Err(OpError::Cancelled);
    }
    // AM: the envelope of the whole band, as SA shows it (a flat floor up to Fs/2). The
    // envelope |z|² of a band of width W has nothing above W and a continuous part that falls
    // towards W (the band's autocorrelation): with the H band of the selection the graph
    // sloped down and was zero above ≈ 2.6 kHz on STANAG 4285 (tester's comparison). X^N keeps
    // the H band (it isolates the signal whose line is sought).
    let band = match p.mode {
        ViewMode::Am => None,
        ViewMode::Xn(_) => sel.freq,
    };
    let z = analytic_window(&signal.samples, window, sr, band);
    if progress(0.4).is_break() {
        return Err(OpError::Cancelled);
    }
    let x: Samples = match p.mode {
        ViewMode::Am => {
            let e: Vec<f32> = z.iter().map(|v| v.norm_sqr()).collect();
            let mean = e.iter().map(|&v| f64::from(v)).sum::<f64>() / e.len() as f64;
            Samples::Real(
                e.iter()
                    .map(|&v| v - mean as f32)
                    .collect::<Vec<_>>()
                    .into(),
            )
        }
        ViewMode::Xn(n) => {
            let w = -TAU * p.carrier / sr;
            let b: Vec<Complex32> = z
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let ph = w * i as f64;
                    v * Complex32::new(ph.cos() as f32, ph.sin() as f32)
                })
                .collect();
            Samples::Complex(
                sa_dsp::involution::power(&b, n, sa_dsp::involution::Normalize::Magnitude).into(),
            )
        }
    };
    // Segments of about a quarter of the window (a power of two, 512…8192; one segment of
    // the whole window when it is shorter).
    let q = (len / 4).clamp(BLOCK_LEN, 8192);
    let seg = 1usize << (usize::BITS - 1 - q.leading_zeros());
    let wp = WelchParams {
        fft_size: seg,
        zero_pad: 4,
        ..WelchParams::default()
    };
    let sub = |f: f32| progress(0.5 + 0.5 * f);
    let spec = sa_dsp::spectrum::welch(&x, (0, len), sr, &wp, &sub).map_err(|e| match e {
        sa_dsp::spectrum::SpectrumError::Cancelled => OpError::Cancelled,
        sa_dsp::spectrum::SpectrumError::Invalid(m) => OpError::Invalid(m),
    })?;
    Ok(IsdViewSpectrum {
        params: *p,
        spec,
        window,
        range,
    })
}

/// Analytic signal of `x[window]` limited to `band` (Hz) by an FFT mask over the window: the
/// positive frequencies ×2 of a real record, the band of an I/Q one. Non-finite samples
/// count as 0.
fn analytic_window(
    x: &Samples,
    (a, b): (usize, usize),
    sr: f64,
    band: Option<(f64, f64)>,
) -> Vec<Complex32> {
    let len = b - a;
    let clean = |v: f32| if v.is_finite() { v } else { 0.0 };
    let mut buf: Vec<rustfft::num_complex::Complex<f32>> = match x {
        Samples::Real(v) => v[a..b]
            .iter()
            .map(|&s| rustfft::num_complex::Complex::new(clean(s), 0.0))
            .collect(),
        Samples::Complex(v) => v[a..b]
            .iter()
            .map(|s| rustfft::num_complex::Complex::new(clean(s.re), clean(s.im)))
            .collect(),
    };
    let real = matches!(x, Samples::Real(_));
    let band = band.filter(|(lo, hi)| lo.is_finite() && hi.is_finite() && hi > lo);
    if !real && band.is_none() {
        return buf.iter().map(|c| Complex32::new(c.re, c.im)).collect();
    }
    let mut planner = FftPlanner::<f32>::new();
    planner.plan_fft_forward(len).process(&mut buf);
    for (k, c) in buf.iter_mut().enumerate() {
        // Signed frequency of bin k.
        let f = if k <= len / 2 {
            k as f64 * sr / len as f64
        } else {
            (k as f64 - len as f64) * sr / len as f64
        };
        let in_band = band.is_none_or(|(lo, hi)| {
            if real {
                f >= lo && f <= hi
            } else {
                // An I/Q band may be given beyond ±Fs/2 (wrapped).
                let w = (f - lo).rem_euclid(sr);
                w <= hi - lo
            }
        });
        let g = if real {
            if k == 0 || (len % 2 == 0 && k == len / 2) {
                1.0
            } else if k < len.div_ceil(2) {
                2.0
            } else {
                0.0
            }
        } else {
            1.0
        };
        let g = if in_band { g } else { 0.0 };
        *c *= g / len as f32;
    }
    planner.plan_fft_inverse(len).process(&mut buf);
    buf.iter().map(|c| Complex32::new(c.re, c.im)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn psk(c: sa_gen::Constellation, carrier: f64, baud: f64, len: usize, complex: bool) -> Signal {
        let p = sa_gen::ShapedParams {
            constellation: c,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: 8000.0,
            carrier,
            baud,
            len,
            amp: 0.3,
            complex,
            seed: 11,
        };
        Signal::new(sa_gen::add_awgn(&sa_gen::shaped(&p), 25.0, 3), 8000.0, "t")
    }

    fn strongest(v: &IsdViewSpectrum, lo: f64, hi: f64) -> f64 {
        let off = v.axis_offset();
        let s = &v.spec;
        let k = (0..s.db.len())
            .filter(|&k| {
                let f = s.freq(k) + off;
                f >= lo && f <= hi
            })
            .max_by(|&a, &b| s.db[a].total_cmp(&s.db[b]))
            .unwrap();
        s.freq(k) + off
    }

    /// A hand-made spectrum: flat 0 dB floor, a line of +30 dB at 0 Hz and sidebands of +20 dB
    /// at ±100 Hz (df 1 Hz, no zero padding: main lobe ±4 bins).
    fn line_spectrum() -> PowerSpectrum {
        let n = 1001;
        let mut db = vec![0.0f32; n];
        db[500] = 30.0;
        db[400] = 20.0;
        db[600] = 20.0;
        PowerSpectrum {
            kind: sa_core::SignalKind::Complex,
            sample_rate: 1001.0,
            seg_len: 1001,
            fft_len: 1001,
            segments: 1,
            averaging: sa_dsp::spectrum::Averaging::Mean,
            f0: -500.0,
            df: 1.0,
            db,
            enbw_hz: 1.0,
        }
    }

    /// P-54: `(B)` leaves the ±Br sidebands out of the noise. Without it the two sideband bins
    /// of 100× the floor raise the mean of the 301 − 9 noise bins by 2·99/292.
    #[test]
    fn b_leaves_the_sidebands_out_of_the_noise() {
        let s = line_spectrum();
        let with_b = line_to_noise_db(&s, 0.0, 100.0, true).unwrap();
        let without = line_to_noise_db(&s, 2.0, 100.0, false).unwrap();
        assert!((with_b - 30.0).abs() < 1e-6, "{with_b}");
        let expect = 30.0 - 10.0 * (1.0 + 2.0 * 99.0 / 292.0f64).log10();
        assert!((without - expect).abs() < 1e-3, "{without} vs {expect}");
        // No sidebands in the spectrum: the same figure either way.
        let mut flat = line_spectrum();
        flat.db[400] = 0.0;
        flat.db[600] = 0.0;
        let a = line_to_noise_db(&flat, 0.0, 100.0, true).unwrap();
        let b = line_to_noise_db(&flat, 0.0, 100.0, false).unwrap();
        assert!(
            (a - 30.0).abs() < 1e-6 && (b - 30.0).abs() < 1e-6,
            "{a} {b}"
        );
        // Edge cases.
        assert_eq!(line_to_noise_db(&s, 0.0, 0.0, true), None);
        assert_eq!(line_to_noise_db(&s, 0.0, f64::NAN, true), None);
        assert_eq!(line_to_noise_db(&s, 1e6, 100.0, true), None);
        let mut empty = line_spectrum();
        empty.db.clear();
        assert_eq!(line_to_noise_db(&empty, 0.0, 100.0, true), None);
    }

    /// P-54 on a generated BPSK RRC record: the X^2 graph's line stands well above the noise,
    /// `(B)` never lowers the figure, and the AM graph has none.
    #[test]
    fn xn_graph_line_to_noise() {
        let s = psk(sa_gen::Constellation::Bpsk, 1800.0, 1200.0, 40_000, false);
        let mut p = IsdViewParams {
            mode: ViewMode::Xn(2),
            blocks: 30,
            start: 0,
            carrier: 1800.0,
        };
        let v = compute(&s, &Selection::default(), &p, &sa_dsp::no_progress).unwrap();
        let b = v.line_to_noise_db(1200.0, true).unwrap();
        let nb = v.line_to_noise_db(1200.0, false).unwrap();
        assert!(b > 15.0, "line {b} dB over the noise");
        assert!(b >= nb, "(B) {b} < {nb}");
        p.mode = ViewMode::Am;
        let a = compute(&s, &Selection::default(), &p, &sa_dsp::no_progress).unwrap();
        assert_eq!(a.line_to_noise_db(1200.0, true), None);
    }

    #[test]
    fn window_is_clamped_into_the_range() {
        assert_eq!(window_of((0, 100_000), 30, 0), (0, 15_360));
        assert_eq!(window_of((0, 100_000), 30, 99_000), (84_640, 100_000));
        assert_eq!(window_of((1000, 2000), 30, 0), (1000, 2000));
        assert_eq!(window_of((0, 100_000), 0, 10), (10, 522));
        assert_eq!(
            window_of((0, 200_000), 10_000, 0),
            (0, MAX_BLOCKS * BLOCK_LEN)
        );
    }

    /// AM mode on BPSK RRC 1200 Bd: a click near the Br line gives BR within one bin.
    #[test]
    fn am_click_gives_br_within_a_bin() {
        let s = psk(sa_gen::Constellation::Bpsk, 1800.0, 1200.0, 40_000, false);
        let p = IsdViewParams {
            mode: ViewMode::Am,
            blocks: 30,
            start: 0,
            carrier: 1800.0,
        };
        let v = compute(&s, &Selection::default(), &p, &sa_dsp::no_progress).unwrap();
        assert_eq!(v.window, (0, 15_360));
        // The clock line is the strongest one between 600 and 3000 Hz.
        let line = strongest(&v, 600.0, 3000.0);
        assert!((line - 1200.0).abs() <= v.spec.df, "line at {line}");
        // Near 0 Hz: DC leakage is no BR.
        assert_eq!(v.pick(0.5 * v.spec.df, 2.0 * v.spec.df), None);
        assert_eq!(v.pick(0.0, 1.0), None);
        // A click 15 Hz off snaps to it.
        let br = v.pick(1215.0, 40.0).unwrap();
        assert!(
            (br - 1200.0).abs() <= v.spec.df,
            "BR {br}, df {}",
            v.spec.df
        );
    }

    /// X^N mode: N = 2 on BPSK and N = 4 on QPSK (real and I/Q input) give the carrier within
    /// df / N, and the re-computed spectrum has its line at the centre (N·Carrier).
    #[test]
    fn xn_click_gives_the_carrier_and_centres_the_line() {
        for (c, n, complex, fc) in [
            (sa_gen::Constellation::Bpsk, 2, false, 1830.0),
            (sa_gen::Constellation::Qpsk, 4, false, 1790.0),
            (sa_gen::Constellation::Qpsk, 4, true, 310.0),
        ] {
            let s = psk(c, fc, 1200.0, 40_000, complex);
            // Start 40 Hz off the true carrier: the line sits at N·40 Hz from the centre.
            let guess = fc - 40.0;
            let p = IsdViewParams {
                mode: ViewMode::Xn(n),
                blocks: 30,
                start: 5000,
                carrier: guess,
            };
            let v = compute(&s, &Selection::default(), &p, &sa_dsp::no_progress).unwrap();
            let nf = f64::from(n);
            let line = strongest(&v, nf * guess - 1000.0, nf * guess + 1000.0);
            assert!(
                (line - nf * fc).abs() <= v.spec.df,
                "{c:?} N={n}: line {line}"
            );
            let carrier = v.pick(line + 10.0, 30.0).unwrap();
            assert!(
                (carrier - fc).abs() <= v.spec.df / nf,
                "{c:?} N={n}: carrier {carrier}, df {}",
                v.spec.df
            );
            // Re-computed at the new carrier: the line is at the centre.
            let v2 = compute(
                &s,
                &Selection::default(),
                &IsdViewParams { carrier, ..p },
                &sa_dsp::no_progress,
            )
            .unwrap();
            let line2 = strongest(&v2, nf * carrier - 1000.0, nf * carrier + 1000.0);
            assert!(
                (line2 - nf * carrier).abs() <= v2.spec.df,
                "{c:?} N={n}: line {line2} not at the centre {}",
                nf * carrier
            );
        }
    }

    /// The window moves through the record: the two halves have different carriers.
    #[test]
    fn start_selects_the_analysed_part() {
        let a = psk(sa_gen::Constellation::Bpsk, 1500.0, 1200.0, 30_000, false);
        let b = psk(sa_gen::Constellation::Bpsk, 2100.0, 1200.0, 30_000, false);
        let mut v = a.samples.as_real().unwrap().to_vec();
        v.extend_from_slice(b.samples.as_real().unwrap());
        let s = Signal::new(Samples::Real(v.into()), 8000.0, "t");
        let at = |start| {
            let p = IsdViewParams {
                mode: ViewMode::Xn(2),
                blocks: 20,
                start,
                carrier: 1800.0,
            };
            let v = compute(&s, &Selection::default(), &p, &sa_dsp::no_progress).unwrap();
            strongest(&v, 3600.0 - 1900.0, 3600.0 + 1900.0) / 2.0
        };
        assert!((at(0) - 1500.0).abs() < 2.0, "first half {}", at(0));
        assert!(
            (at(40_000) - 2100.0).abs() < 2.0,
            "second half {}",
            at(40_000)
        );
    }

    /// A record shorter than the window is used whole; Blocks at its limits; NaN samples;
    /// too short a record is refused.
    #[test]
    fn edge_cases() {
        let s = psk(sa_gen::Constellation::Bpsk, 1800.0, 1200.0, 3000, false);
        let p = IsdViewParams {
            mode: ViewMode::Am,
            blocks: 50,
            start: 0,
            carrier: 1800.0,
        };
        let v = compute(&s, &Selection::default(), &p, &sa_dsp::no_progress).unwrap();
        assert_eq!(v.window, (0, 3000));
        for blocks in [0, 1, MAX_BLOCKS, usize::MAX] {
            let v = compute(
                &s,
                &Selection::default(),
                &IsdViewParams { blocks, ..p },
                &sa_dsp::no_progress,
            )
            .unwrap();
            assert!(v.window.1 - v.window.0 >= BLOCK_LEN.min(3000));
        }
        // NaN samples: a finite spectrum.
        let mut x = s.samples.as_real().unwrap().to_vec();
        for k in (0..x.len()).step_by(97) {
            x[k] = f32::NAN;
        }
        let sn = Signal::new(Samples::Real(x.into()), 8000.0, "t");
        for mode in [ViewMode::Am, ViewMode::Xn(4)] {
            let v = compute(
                &sn,
                &Selection::default(),
                &IsdViewParams { mode, ..p },
                &sa_dsp::no_progress,
            )
            .unwrap();
            assert!(v.spec.db.iter().all(|d| d.is_finite()), "{mode:?}");
        }
        // A NaN click / no spectrum: nothing picked.
        assert_eq!(v.pick(f64::NAN, 10.0), None);
        // Too short.
        let short = Signal::new(Samples::Real(vec![0.1f32; 10].into()), 8000.0, "t");
        assert!(compute(&short, &Selection::default(), &p, &sa_dsp::no_progress).is_err());
        // Bad N.
        assert!(
            compute(
                &s,
                &Selection::default(),
                &IsdViewParams {
                    mode: ViewMode::Xn(0),
                    ..p
                },
                &sa_dsp::no_progress
            )
            .is_err()
        );
        // Cancelled.
        let stop = |_: f32| std::ops::ControlFlow::Break(());
        assert_eq!(
            compute(&s, &Selection::default(), &p, &stop),
            Err(OpError::Cancelled)
        );
    }

    /// The V range and the H band of the selection: the window starts inside the range, and
    /// a band that leaves the carrier out leaves no line.
    #[test]
    fn selection_range_and_band() {
        let s = psk(sa_gen::Constellation::Bpsk, 1800.0, 1200.0, 40_000, false);
        let sel = Selection::default().with_time(10_000, 30_000);
        let p = IsdViewParams {
            mode: ViewMode::Xn(2),
            blocks: 10,
            start: 0,
            carrier: 1800.0,
        };
        let v = compute(&s, &sel, &p, &sa_dsp::no_progress).unwrap();
        assert_eq!(v.range, (10_000, 30_000));
        assert_eq!(v.window, (10_000, 15_120));
        let centre = |v: &IsdViewSpectrum| v.spec.level_at(0.0).unwrap();
        let with_band =
            compute(&s, &sel.with_freq(1000.0, 2600.0), &p, &sa_dsp::no_progress).unwrap();
        let off_band =
            compute(&s, &sel.with_freq(3200.0, 3900.0), &p, &sa_dsp::no_progress).unwrap();
        assert!(centre(&with_band) > centre(&off_band) + 20.0);
    }

    /// The AM graph is the envelope of the whole band (as SA): an H band does not change it,
    /// so it does not end at the band's width (1.6 kHz here) — the floor goes on to Fs/2.
    #[test]
    fn am_graph_ignores_the_h_band() {
        let s = psk(sa_gen::Constellation::Bpsk, 1800.0, 1200.0, 40_000, false);
        let p = IsdViewParams {
            mode: ViewMode::Am,
            blocks: 30,
            start: 0,
            carrier: 0.0,
        };
        let sel = Selection::default();
        let whole = compute(&s, &sel, &p, &sa_dsp::no_progress).unwrap();
        let band = compute(&s, &sel.with_freq(1000.0, 2600.0), &p, &sa_dsp::no_progress).unwrap();
        assert_eq!(whole.spec, band.spec);
        // Above the band's width the envelope still has its floor (noise beats), within
        // 40 dB of the level just below it.
        let at = |f: f64| f64::from(band.spec.level_at(f).unwrap());
        assert!(
            at(3000.0) > at(1500.0) - 40.0,
            "{} {}",
            at(3000.0),
            at(1500.0)
        );
    }
}
