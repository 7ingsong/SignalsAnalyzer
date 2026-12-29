//! Precise single-tone measurements: [`tone`] (used by the golden tests), [`line`] — C-3
//! Measurement of Freq with SNR, significance and uncertainty, zooming into long records —
//! and [`quick_freq`] (W-5, short fragments).
//!
//! # Algorithm of [`tone`] / [`line`]
//! 1. **Detection** on a ×4 zero-padded FFT with the 4-term Blackman-Harris window (side lobes
//!    −92 dB): the strongest bin inside the band. BH is used here because it is immune to
//!    leakage from strong components elsewhere in the spectrum.
//! 2. **Choice of the refinement window.** BH is a poor *estimator*: its frequency error is
//!    ≈ 2.2× the Cramér-Rao bound (CRB). The rectangular window gives the maximum-likelihood
//!    estimate of a single tone in white noise (≈ 1.0× CRB) and Hann ≈ 1.5× CRB, but both
//!    leak. From the BH spectrum the leakage of every other component (outside the line's
//!    main lobe and, for real signals, its mirror image) into the line is predicted with the
//!    side-lobe envelope of the candidate window (rect `1/(πd)`, Hann `1/(πd|d²−1|)`, `d` in
//!    bins) and *summed* over all bins holding a component (> 4× the noise); the most efficient window whose total predicted leakage
//!    stays below a tenth of the noise in its bin is used. Rect / Hann re-detect the peak on their own spectrum (rect is ~3 dB more
//!    sensitive than BH, which removes outliers near the detection threshold).
//! 3. **Refinement:** golden-section maximization (`f64`) of the energy of a windowed
//!    least-squares fit of `A·cos ωn + B·sin ωn` (real input; models the mirror image at −f
//!    exactly) or of the windowed |DTFT| (complex input). Near 0 Hz / sr/2 a ±6-bin scan
//!    precedes it. A clean tone is located to ~1e-9 relative.
//! 4. **Statistics:** the noise level is the median of the BH-spectrum bins outside the main
//!    lobe in the band (or locally around the line) / ln 2, converted to the refinement window; SNR is the line's peak power over it in the
//!    analysis bin; the per-sample SNR ρ follows from the amplitude. The reported
//!    `uncertainty_hz` is an *expanded* uncertainty with coverage factor k = 2 (≈ 95 %):
//!    `2 · k_w · CRB(ρ, N)` with the exact bound for real (`12/((2π)²ηN³)`, η = A²/2σ²) or
//!    complex (`6/((2π)²ηN³)`, η = A²/σ²) tones, where `k_w` is the efficiency of the window
//!    used ([`window_factor`]: rect 1.15 and BH 2.4 from 200-seed Monte-Carlo runs at
//!    N = 4000…40000 and −10…+10 dB (rect 0.94…1.13, BH 2.0…2.3), Hann 1.65 from the
//!    weighted least-squares efficiency `√(Σw²n²·Σn²)/Σwn² = 1.53`; rounded up).
//! 5. **Status** ([`LineStatus`]): `NoSignal` (silence), `IllConditioned` (real input with
//!    fewer than 3 cycles between the line and 0 Hz or sr/2 in the analysed span: the line and
//!    its mirror are not resolved), `NoClearLine` (the peak is not significant: its SNR is
//!    below `10·log10(ln K) + 6 dB` for K independent bins in the band — the level the
//!    largest of K noise bins reaches with probability ≈ K⁻³), or `Ok`. Except for `Ok` the
//!    uncertainty is at least one bin (`sr/N`): the frequency is then only a hint.
//!
//! Amplitudes are exact for a real sine of amplitude `A` or a complex exponential of
//! magnitude `A`.

use rustfft::FftPlanner;
use sa_core::{Complex32, Samples};

use crate::fir::{self, C64, Fir, Input};
use crate::progress::{Cancelled, Progress};
use crate::window::{Window, WindowKind};

/// A measured spectral line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneEstimate {
    /// Frequency in Hz.
    pub freq: f64,
    /// Amplitude (real sine amplitude, or complex exponential magnitude).
    pub amp: f64,
}

/// Strongest line of `x` within `[lo, hi]` Hz (real signals: positive frequencies; complex:
/// signed). `None` for an empty signal or a band without FFT bins.
pub fn tone(x: &Samples, sr: f64, lo: f64, hi: f64) -> Option<ToneEstimate> {
    tone_detail(x, sr, lo, hi).map(|d| d.est)
}

/// Window used for the refinement of a line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefineWindow {
    /// Rectangular (maximum likelihood; used when no other component leaks into the line).
    Rect,
    /// Hann.
    Hann,
    /// 4-term Blackman-Harris (strong neighbours).
    BlackmanHarris,
}

/// Ratio of the frequency error (RMS) to the Cramér-Rao bound for a refinement window
/// (empirical, rounded up; see the module docs).
pub fn window_factor(w: RefineWindow) -> f64 {
    match w {
        RefineWindow::Rect => 1.15,
        RefineWindow::Hann => 1.65,
        RefineWindow::BlackmanHarris => 2.4,
    }
}

/// [`tone`] with the quantities needed for the SNR, significance and uncertainty.
#[derive(Debug, Clone, Copy)]
struct ToneDetail {
    est: ToneEstimate,
    /// Mean |X|² of the noise in the zero-padded FFT of the refinement window; `None` if
    /// there are too few bins outside the main lobe.
    noise: Option<f64>,
    /// Σw and Σw² of the refinement window.
    s1: f64,
    s2: f64,
    n: usize,
    real: bool,
    window: RefineWindow,
    /// Independent (true) bins in the band.
    band_bins: f64,
    /// `true` if every sample is zero.
    silent: bool,
}

fn coeffs(w: RefineWindow, n: usize) -> Vec<f64> {
    match w {
        RefineWindow::Rect => vec![1.0; n],
        RefineWindow::Hann => Window::new(WindowKind::Hann, n).coeffs,
        RefineWindow::BlackmanHarris => Window::new(WindowKind::BlackmanHarris, n).coeffs,
    }
}

/// Side-lobe envelope (power, relative to the main-lobe peak) at `d` bins.
fn leak(w: RefineWindow, d: f64) -> f64 {
    let d = d.max(1.5);
    match w {
        RefineWindow::Rect => 1.0 / (std::f64::consts::PI * d).powi(2),
        RefineWindow::Hann => 1.0 / (std::f64::consts::PI * d * (d * d - 1.0)).powi(2),
        RefineWindow::BlackmanHarris => 1e-9,
    }
}

/// Zero-padded FFT of `raw · w` (length `g`).
fn padded_fft(raw: &[C64], w: &[f64], g: usize) -> Vec<C64> {
    let mut buf: Vec<C64> = raw.iter().zip(w).map(|(v, c)| v * *c).collect();
    buf.resize(g, C64::new(0.0, 0.0));
    FftPlanner::<f64>::new()
        .plan_fft_forward(g)
        .process(&mut buf);
    buf
}

fn tone_detail(x: &Samples, sr: f64, lo: f64, hi: f64) -> Option<ToneDetail> {
    let n = x.len();
    if n == 0 || sr.is_nan() || sr <= 0.0 {
        return None;
    }
    let raw: Vec<C64> = match x {
        Samples::Real(v) => v.iter().map(|&s| C64::new(f64::from(s), 0.0)).collect(),
        Samples::Complex(v) => v
            .iter()
            .map(|s| C64::new(f64::from(s.re), f64::from(s.im)))
            .collect(),
    };
    let silent = raw.iter().all(|v| v.re == 0.0 && v.im == 0.0);
    let real = matches!(x, Samples::Real(_));
    let g = (4 * n).next_power_of_two();
    let pad = g / n;
    let df = sr / g as f64;
    let freq_of = |k: usize| {
        if k <= g / 2 {
            k as f64 * df
        } else {
            (k as f64 - g as f64) * df
        }
    };
    let in_band: Vec<usize> = (0..g)
        .filter(|&k| {
            let f = freq_of(k);
            f >= lo && f <= hi
        })
        .collect();
    let argmax = |buf: &[C64]| -> Option<usize> {
        in_band
            .iter()
            .copied()
            .max_by(|&a, &b| buf[a].norm_sqr().total_cmp(&buf[b].norm_sqr()))
    };
    // Circular distance in padded bins; distance to the mirror image (real signals).
    let dist = |k: usize, c: usize| {
        let d = (k as isize - c as isize).rem_euclid(g as isize);
        d.min(g as isize - d) as usize
    };
    let mirror = |c: usize| (g - c) % g;
    let excl = 6 * pad.max(1);
    let half = if real { g / 2 + 1 } else { g };
    // Noise mean of a spectrum around the line at padded bin `c` (module docs).
    let noise_of = |buf: &[C64], c: usize| -> Option<f64> {
        let ok = |k: usize| dist(k, c) > excl && (!real || dist(k, mirror(c)) > excl);
        let mut v: Vec<f64> = in_band
            .iter()
            .copied()
            .filter(|&k| k < half && ok(k))
            .map(|k| buf[k].norm_sqr())
            .collect();
        if v.len() < 32 {
            let reach = 64 * pad.max(1);
            v = (0..half)
                .filter(|&k| ok(k) && dist(k, c) <= reach)
                .map(|k| buf[k].norm_sqr())
                .collect();
        }
        if v.len() < 8 {
            return None;
        }
        let m = v.len() / 2;
        let (_, med, _) = v.select_nth_unstable_by(m, f64::total_cmp);
        Some(*med / std::f64::consts::LN_2)
    };
    // 1. Detection with Blackman-Harris.
    let bh = coeffs(RefineWindow::BlackmanHarris, n);
    let buf_bh = padded_fft(&raw, &bh, g);
    let best_bh = argmax(&buf_bh)?;
    let s1_bh: f64 = bh.iter().sum();
    let s2_bh: f64 = bh.iter().map(|c| c * c).sum();
    // 2. Window choice from the predicted leakage of the other components.
    let window = match noise_of(&buf_bh, best_bh) {
        Some(noise_bh) if noise_bh > 0.0 => {
            // Amplitude² scale: |X|²/S1²; noise of window w: σ²·S2_w/S1_w² (σ² = noise/S2).
            let sigma2 = noise_bh / s2_bh;
            // Total predicted leakage into the line: the sum over all other bins that hold a
            // component (power above 4× the noise, noise subtracted — noise itself is not
            // leakage, it passes through any window as noise), ÷ pad (the zero-padded bins
            // are not independent).
            let worst = |w: RefineWindow| -> f64 {
                (0..half)
                    .filter(|&k| {
                        dist(k, best_bh) > excl && (!real || dist(k, mirror(best_bh)) > excl)
                    })
                    .map(|k| {
                        let d = dist(k, best_bh) as f64 / pad as f64;
                        let p = buf_bh[k].norm_sqr();
                        let excess = if p > 4.0 * noise_bh {
                            p - noise_bh
                        } else {
                            0.0
                        };
                        excess / (s1_bh * s1_bh) * leak(w, d)
                    })
                    .sum::<f64>()
                    / pad as f64
            };
            let clean = |w: RefineWindow| {
                let c = coeffs(w, n);
                let (s1, s2): (f64, f64) = (c.iter().sum(), c.iter().map(|v| v * v).sum());
                worst(w) < 0.1 * sigma2 * s2 / (s1 * s1)
            };
            if clean(RefineWindow::Rect) {
                RefineWindow::Rect
            } else if clean(RefineWindow::Hann) {
                RefineWindow::Hann
            } else {
                RefineWindow::BlackmanHarris
            }
        }
        // Noise-free (synthetic) signals: the rectangular window would leak the f32 rounding
        // of any other component; keep BH.
        _ => RefineWindow::BlackmanHarris,
    };
    let wc = if window == RefineWindow::BlackmanHarris {
        bh
    } else {
        coeffs(window, n)
    };
    let best = if window == RefineWindow::BlackmanHarris {
        best_bh
    } else {
        argmax(&padded_fft(&raw, &wc, g))?
    };
    let sw: f64 = wc.iter().sum();
    let s2: f64 = wc.iter().map(|c| c * c).sum();
    // 3. Refinement.
    let data: Vec<C64> = raw.iter().zip(&wc).map(|(v, c)| v * *c).collect();
    let win: Vec<C64> = if real {
        wc.iter().map(|&c| C64::new(c, 0.0)).collect()
    } else {
        Vec::new()
    };
    // Real signals: windowed least-squares fit of `A·cos ωn + B·sin ωn` (models the mirror
    // image at −f exactly, so it does not bias the estimate); returns (explained energy,
    // amplitude). Complex: |DTFT| and its amplitude.
    let fit = |f: f64| -> (f64, f64) {
        let xw = dtft(&data, f / sr);
        if !real {
            return (xw.norm(), xw.norm() / sw);
        }
        let w2 = dtft(&win, 2.0 * f / sr);
        let (gcc, gss, gcs) = ((sw + w2.re) / 2.0, (sw - w2.re) / 2.0, -w2.im / 2.0);
        let (b1, b2) = (xw.re, -xw.im);
        let det = gcc * gss - gcs * gcs;
        if det.abs() < 1e-300 {
            return (xw.norm(), 2.0 * xw.norm() / sw);
        }
        let a = (gss * b1 - gcs * b2) / det;
        let b = (gcc * b2 - gcs * b1) / det;
        (a * b1 + b * b2, a.hypot(b))
    };
    let mag = |f: f64| fit(f).0;
    let fc = freq_of(best);
    let (mut a, mut b) = (fc - df, fc + df);
    if real {
        // Within 6 bins of 0 Hz or sr/2 the mirror image shifts the coarse peak by more than
        // one bin: scan ±6 bins with the least-squares model first.
        let edge = 6.0 * sr / n as f64;
        if fc < edge || fc > sr / 2.0 - edge {
            let (lo_s, hi_s) = ((fc - edge).max(0.0), (fc + edge).min(sr / 2.0));
            let steps = 96;
            let h = (hi_s - lo_s) / steps as f64;
            let k = (0..=steps)
                .max_by(|&i, &j| mag(lo_s + i as f64 * h).total_cmp(&mag(lo_s + j as f64 * h)))
                .unwrap_or(0);
            let c = lo_s + k as f64 * h;
            (a, b) = (c - h, c + h);
        }
        (a, b) = (a.max(0.0), b.min(sr / 2.0));
    }
    let gr = (5f64.sqrt() - 1.0) / 2.0;
    let mut c = b - gr * (b - a);
    let mut d = a + gr * (b - a);
    let (mut fcv, mut fdv) = (mag(c), mag(d));
    for _ in 0..80 {
        if fcv > fdv {
            b = d;
            d = c;
            fdv = fcv;
            c = b - gr * (b - a);
            fcv = mag(c);
        } else {
            a = c;
            c = d;
            fcv = fdv;
            d = a + gr * (b - a);
            fdv = mag(d);
        }
        if b - a < 1e-10 * sr / n as f64 {
            break;
        }
    }
    let freq = (a + b) / 2.0;
    // 4. Noise around the refined line, always from the BH spectrum (the line's own side lobes
    //    would count as noise in a rect / Hann spectrum), converted to the refinement window:
    //    σ² = noise_BH / Σw²_BH, noise_w = σ²·Σw².
    let kb = ((freq / df).round() as isize).rem_euclid(g as isize) as usize;
    let noise = noise_of(&buf_bh, kb).map(|nb| nb / s2_bh * s2);
    let band_bins = ((hi - lo).min(if real { sr / 2.0 } else { sr }) * n as f64 / sr).max(1.0);
    Some(ToneDetail {
        est: ToneEstimate {
            freq,
            amp: fit(freq).1,
        },
        noise,
        s1: sw,
        s2,
        n,
        real,
        window,
        band_bins,
        silent,
    })
}

/// A Measurement of Freq result (C-3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineMeasurement {
    /// Frequency of the line in Hz.
    pub freq: f64,
    /// Amplitude (real sine amplitude, or complex exponential magnitude).
    pub amp: f64,
    /// Signal-to-noise ratio of the line in the analysis bin (noise in the equivalent noise
    /// bandwidth [`LineMeasurement::noise_bw_hz`] of the window over the used length), dB.
    /// `f64::INFINITY` if no noise could be estimated.
    pub snr_db: f64,
    /// Noise bandwidth of the analysis bin in Hz.
    pub noise_bw_hz: f64,
    /// Expanded uncertainty of `freq` in Hz with coverage factor 2 (≈ 95 %):
    /// `2 · window_factor · CRB` for the measured SNR and length, at least the numerical
    /// resolution of the search; at least one bin (`sr/N`) unless `status` is `Ok`.
    pub uncertainty_hz: f64,
    /// Number of samples analysed (after decimation).
    pub samples_used: usize,
    /// Decimation factor of the zoom stage (1 = the samples were analysed directly).
    pub decimation: usize,
    /// Duration of the analysed data in seconds.
    pub duration_s: f64,
    /// Whether the line is a trustworthy measurement.
    pub status: LineStatus,
    /// Window used for the refinement.
    pub window: RefineWindow,
}

/// Reliability of a [`LineMeasurement`] (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineStatus {
    /// A significant, well-conditioned line.
    Ok,
    /// The strongest peak does not stand out from the noise of the band: probably noise.
    NoClearLine,
    /// Real input, line within 3 cycles (of the analysed span) of 0 Hz or sr/2: the line and
    /// its mirror image are not resolved.
    IllConditioned,
    /// The fragment is silent (all zeros).
    NoSignal,
}

impl LineStatus {
    /// `true` for [`LineStatus::Ok`].
    pub fn is_ok(self) -> bool {
        self == LineStatus::Ok
    }

    /// User-facing explanation (empty for `Ok`).
    pub fn warning(self) -> &'static str {
        match self {
            LineStatus::Ok => "",
            LineStatus::NoClearLine => {
                "No clear line: the strongest peak does not stand out from the noise in the band"
            }
            LineStatus::IllConditioned => {
                "Ill-conditioned: fewer than 3 cycles between the line and 0 Hz / sr/2 in the \
                 fragment (the line and its mirror image are not resolved) — use a longer \
                 fragment"
            }
            LineStatus::NoSignal => "No signal: the fragment is silent",
        }
    }
}

/// Significance threshold of a line in a band of `k` independent bins, dB
/// (`10·log10(ln K) + 6`).
pub fn significance_db(k: f64) -> f64 {
    10.0 * k.max(2.0).ln().log10() + 6.0
}

/// Longest signal (after decimation) that [`line`] analyses; longer selections use their
/// central part (the 4× zero-padded `f64` FFT of this length needs 64 MB).
pub const MAX_LINE_SAMPLES: usize = 1 << 20;

/// C-3 Measurement of Freq: the strongest spectral line of the samples `range` (`[start,
/// end)`, clamped) of `x` inside `band` (Hz), with its SNR and an uncertainty estimate.
///
/// Short signals (≤ [`MAX_LINE_SAMPLES`]) are measured directly with [`tone`] (Blackman-Harris
/// window, ×4 zero-padded FFT, `f64` least-squares refinement: ~1e-6 Hz on clean tones of
/// 10⁵ samples, far below the 0.01 Hz target). Longer ones go through a zoom stage: the band
/// centre is mixed to 0 Hz (`f64` phase from the sample index), the band is low-pass filtered
/// (80 dB FIR, overlap-save, in chunks of bounded memory) and decimated so that the band
/// fills about two thirds of the new rate; the line is then measured on the decimated complex
/// signal, which keeps the full duration (and so the full frequency precision) of the record.
/// If even the decimated signal is longer than [`MAX_LINE_SAMPLES`], its central part is used.
///
/// Returns `Ok(None)` for an empty signal or band.
pub fn line(
    x: &Samples,
    range: (usize, usize),
    sr: f64,
    band: (f64, f64),
    progress: Progress<'_>,
) -> Result<Option<LineMeasurement>, Cancelled> {
    let (lo, hi) = (band.0.min(band.1), band.0.max(band.1));
    let (r0, r1) = (range.0.min(x.len()), range.1.min(x.len()));
    let (r0, r1) = (r0.min(r1), r0.max(r1));
    let n = r1 - r0;
    if n < 4 || !(sr.is_finite() && sr > 0.0) || hi <= lo || !lo.is_finite() || !hi.is_finite() {
        return Ok(None);
    }
    let real = matches!(x, Samples::Real(_));
    let bw = hi - lo;
    let guard = (0.1 * bw).max(sr / 4096.0);
    let half = bw / 2.0 + guard;
    let tw = half;
    let d = (sr / (3.0 * half)).floor().max(1.0) as usize;
    // A real signal can only be zoomed if the mirror image of the band stays in the stopband.
    let zoom_ok = d >= 2 && (!real || lo >= bw / 4.0 + guard + tw * 0.01);
    if n <= MAX_LINE_SAMPLES || !zoom_ok {
        let (a, b) = central(n, MAX_LINE_SAMPLES);
        let seg = crate::pointwise::copy_range(x, (r0 + a, r0 + b));
        let _ = progress(0.5);
        let r = tone_detail(&seg, sr, lo, hi).map(|t| finish(t, sr, 1, 1.0, 0.0));
        let _ = progress(1.0);
        return Ok(r);
    }
    let fc = (lo + hi) / 2.0;
    let (a, b) = central(n, d.saturating_mul(MAX_LINE_SAMPLES));
    let y = zoom(x, (r0 + a, r0 + b), sr, fc, half, tw, d, progress)?;
    let sr2 = sr / d as f64;
    let sig: Samples = y.into();
    Ok(tone_detail(&sig, sr2, lo - fc, hi - fc)
        .map(|t| finish(t, sr2, d, if real { 2.0 } else { 1.0 }, fc)))
}

/// Central `[a, b)` of at most `max` samples out of `n`.
fn central(n: usize, max: usize) -> (usize, usize) {
    if n <= max {
        (0, n)
    } else {
        let a = (n - max) / 2;
        (a, a + max)
    }
}

/// Mix `x[a..b]` by `−fc`, low-pass to `half` (transition `tw`) and keep every `d`-th sample.
#[allow(clippy::too_many_arguments)]
fn zoom(
    x: &Samples,
    (a, b): (usize, usize),
    sr: f64,
    fc: f64,
    half: f64,
    tw: f64,
    d: usize,
    progress: Progress<'_>,
) -> Result<Vec<Complex32>, Cancelled> {
    let taps = fir::lowpass((half + tw / 2.0) / sr, tw / sr, 80.0);
    let h = Fir::from_real(&taps);
    let delay = h.delay();
    const CHUNK: usize = 1 << 20;
    let len = b - a;
    let mut out = Vec::with_capacity(len / d + 1);
    let mut buf: Vec<Complex32> = Vec::new();
    let mut filt: Vec<Complex32> = Vec::new();
    let mut o = 0usize;
    while o < len {
        if progress(o as f32 / len as f32).is_break() {
            return Err(Cancelled);
        }
        let l = CHUNK.min(len - o);
        // Input covering outputs [o, o + l) (relative to a), zeros outside the segment.
        buf.clear();
        for j in 0..l + 2 * delay {
            let r = o as isize + j as isize - delay as isize;
            buf.push(if r < 0 || r >= len as isize {
                Complex32::new(0.0, 0.0)
            } else {
                let k = a + r as usize;
                let v = match x {
                    Samples::Real(v) => C64::new(f64::from(v[k]), 0.0),
                    Samples::Complex(v) => C64::new(f64::from(v[k].re), f64::from(v[k].im)),
                };
                let z = v * crate::spectral::phasor(k, -fc, sr);
                Complex32::new(z.re as f32, z.im as f32)
            });
        }
        filt.clear();
        filt.resize(l, Complex32::new(0.0, 0.0));
        h.process(
            Input::Complex(&buf),
            &mut filt,
            delay,
            &|_, y, dst: &mut [Complex32]| {
                for (o, v) in dst.iter_mut().zip(y) {
                    *o = Complex32::new(v.re as f32, v.im as f32);
                }
            },
            &crate::progress::no_progress,
        )?;
        let first = (d - o % d) % d;
        out.extend(filt.iter().skip(first).step_by(d).copied());
        o += l;
    }
    let _ = progress(1.0);
    Ok(out)
}

fn finish(t: ToneDetail, sr: f64, d: usize, amp_scale: f64, f_offset: f64) -> LineMeasurement {
    let n = t.n as f64;
    let peak = if t.real {
        (t.est.amp * t.s1 / 2.0).powi(2)
    } else {
        (t.est.amp * t.s1).powi(2)
    };
    let (snr, rho) = match t.noise {
        Some(nm) if nm > 0.0 => {
            let sigma2 = nm / t.s2;
            let rho = if t.real {
                t.est.amp * t.est.amp / (2.0 * sigma2)
            } else {
                t.est.amp * t.est.amp / sigma2
            };
            (peak / nm, rho)
        }
        _ if peak > 0.0 => (f64::INFINITY, f64::INFINITY),
        _ => (0.0, 0.0),
    };
    let snr_db = if snr > 0.0 {
        10.0 * snr.log10()
    } else {
        f64::NEG_INFINITY
    };
    // Cramér-Rao bound (Kay, Fundamentals of Statistical Signal Processing I, ex. 3.14):
    // real `A cos`: var f ≥ 12 / ((2π)² η N(N²−1)), η = A²/(2σ²); complex: 6 / (…), η = A²/σ².
    let k = if t.real { 12.0 } else { 6.0 };
    let crb = sr * (k / (4.0 * std::f64::consts::PI.powi(2) * rho * n * (n * n - 1.0))).sqrt();
    let floor = 1e-10 * sr / n;
    let bin = sr / n;
    // Cycles between the line and 0 Hz / sr/2 (real input; the zoom path is complex).
    let f = t.est.freq;
    let edge_cycles = (f.abs().min(sr / 2.0 - f.abs())) * n / sr;
    let status = if t.silent || peak <= 0.0 {
        LineStatus::NoSignal
    } else if t.real && edge_cycles < 3.0 {
        LineStatus::IllConditioned
    } else if snr_db < significance_db(t.band_bins) {
        LineStatus::NoClearLine
    } else {
        LineStatus::Ok
    };
    let mut u = (2.0 * window_factor(t.window) * crb).max(floor);
    if !status.is_ok() || !u.is_finite() {
        u = if u.is_finite() { u.max(bin) } else { bin };
    }
    LineMeasurement {
        freq: f + f_offset,
        amp: t.est.amp * amp_scale,
        snr_db,
        noise_bw_hz: sr * t.s2 / (t.s1 * t.s1),
        uncertainty_hz: u,
        samples_used: t.n,
        decimation: d,
        duration_s: n / sr,
        status,
        window: t.window,
    }
}

/// W-5 quick frequency of a short fragment.
///
/// * Real: the mean is removed, the times of the rising zero crossings are found with linear
///   interpolation, and the period is the least-squares slope of crossing time vs. crossing
///   number (using only rising crossings makes it insensitive to DC offsets and asymmetric
///   half-waves). Needs at least two rising crossings.
/// * Complex: the mean phase advance `arg Σ z[n]·z*[n−1]`.
pub fn quick_freq(x: &Samples, sr: f64) -> Option<f64> {
    match x {
        Samples::Real(v) => {
            if v.len() < 3 {
                return None;
            }
            let m = v.iter().map(|&s| f64::from(s)).sum::<f64>() / v.len() as f64;
            let mut times = Vec::new();
            for i in 1..v.len() {
                let (p, q) = (f64::from(v[i - 1]) - m, f64::from(v[i]) - m);
                if p < 0.0 && q >= 0.0 {
                    times.push((i - 1) as f64 + p / (p - q));
                }
            }
            if times.len() < 2 {
                return None;
            }
            let k = times.len() as f64;
            let mk = (k - 1.0) / 2.0;
            let mt = times.iter().sum::<f64>() / k;
            let (mut num, mut den) = (0.0, 0.0);
            for (i, t) in times.iter().enumerate() {
                let di = i as f64 - mk;
                num += di * (t - mt);
                den += di * di;
            }
            let period = num / den;
            (period > 0.0).then_some(sr / period)
        }
        Samples::Complex(v) => {
            if v.len() < 2 {
                return None;
            }
            let mut acc = C64::new(0.0, 0.0);
            for i in 1..v.len() {
                let a = C64::new(f64::from(v[i].re), f64::from(v[i].im));
                let b = C64::new(f64::from(v[i - 1].re), f64::from(v[i - 1].im));
                acc += a * b.conj();
            }
            (acc.norm() > 0.0).then(|| acc.arg() * sr / std::f64::consts::TAU)
        }
    }
}

/// `Σ x[n]·e^{−j2πfn}` (`f` in cycles per sample), by phasor rotation with periodic
/// re-normalization.
fn dtft(x: &[C64], f: f64) -> C64 {
    let rot = C64::from_polar(1.0, -std::f64::consts::TAU * f);
    let mut p = C64::new(1.0, 0.0);
    let mut acc = C64::new(0.0, 0.0);
    for (i, &v) in x.iter().enumerate() {
        acc += v * p;
        p *= rot;
        if i % 1024 == 1023 {
            p = C64::from_polar(1.0, -std::f64::consts::TAU * (f * (i + 1) as f64).fract());
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_real_and_complex_tones() {
        let sr = 8000.0;
        let x = sa_gen::tone(sr, 40_000, 1_234.567_891, 0.3, 0.4);
        let t = tone(&x, sr, 1000.0, 1500.0).unwrap();
        assert!((t.freq - 1_234.567_891).abs() < 1e-6, "{}", t.freq);
        assert!((t.amp - 0.3).abs() < 1e-5, "{}", t.amp);
        let x = sa_gen::complex_tone(sr, 30_000, -2000.123, 0.7);
        let t = tone(&x, sr, -4000.0, 4000.0).unwrap();
        assert!((t.freq + 2000.123).abs() < 1e-6, "{}", t.freq);
        assert!((t.amp - 0.7).abs() < 1e-5);
        assert!(tone(&Samples::from(Vec::<f32>::new()), sr, 0.0, 1.0).is_none());
    }

    #[test]
    fn short_real_tone_is_unbiased_for_any_phase() {
        // 720 samples, the mirror image 2f away: the LS fit keeps the error < 1e-9.
        let f = 24.0 * 0.345_678_9;
        for k in 0..40 {
            let x = sa_gen::tone(24.0, 720, f, 0.3, k as f64 * 0.157);
            let e = tone(&x, 24.0, f - 0.24, f + 0.24).unwrap();
            assert!(((e.freq - f) / f).abs() < 1e-9, "phase {k}: {}", e.freq);
            assert!((e.amp - 0.3).abs() < 1e-6, "{}", e.amp);
        }
    }

    #[test]
    fn line_direct_accuracy_snr_and_uncertainty() {
        let sr = 8000.0;
        // Clean tone, 2 s: far better than 0.01 Hz; SNR limited by f32 rounding.
        let x = sa_gen::tone(sr, 16_000, 1234.5678, 0.5, 0.1);
        let m = line(&x, (0, 16_000), sr, (1000.0, 1500.0), &crate::no_progress)
            .unwrap()
            .unwrap();
        assert!((m.freq - 1234.5678).abs() < 1e-4, "{}", m.freq);
        assert!((m.amp - 0.5).abs() < 1e-4);
        assert!(m.snr_db > 100.0, "{}", m.snr_db);
        assert_eq!(m.decimation, 1);
        // Noisy tone: per-sample SNR 0 dB → line SNR ≈ 10·log10(N/(2·ENBW_bins)) ≈ 36 dB.
        let n = 16_000;
        let x = sa_gen::tone(sr, n, 1500.25, 1.0, 0.0);
        let noise = sa_gen::white_noise(n, 1.0 / 2f64.sqrt(), false, 4);
        let y: Samples = x
            .as_real()
            .unwrap()
            .iter()
            .zip(noise.as_real().unwrap())
            .map(|(a, b)| a + b)
            .collect::<Vec<f32>>()
            .into();
        let m = line(&y, (0, n), sr, (1400.0, 1600.0), &crate::no_progress)
            .unwrap()
            .unwrap();
        // ≈ 10·log10(N/(2·ENBW_bins)) for the window used (rect: 1 bin).
        let enbw_bins = m.noise_bw_hz * n as f64 / sr;
        let want = 10.0 * (n as f64 / (2.0 * enbw_bins)).log10();
        assert_eq!(m.window, RefineWindow::Rect);
        assert!((m.snr_db - want).abs() < 2.0, "{} vs {want}", m.snr_db);
        assert!((m.freq - 1500.25).abs() < 5.0 * m.uncertainty_hz, "{m:?}");
        assert!(m.uncertainty_hz < 0.01 && m.uncertainty_hz > 1e-5, "{m:?}");
        // A range selects part of the signal.
        let m2 = line(&y, (4000, 8000), sr, (1400.0, 1600.0), &crate::no_progress)
            .unwrap()
            .unwrap();
        assert_eq!(m2.samples_used, 4000);
        assert!(
            line(&y, (0, n), sr, (5.0, 5.0), &crate::no_progress)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn line_zoom_on_long_record() {
        // 1.5 M samples (> MAX_LINE_SAMPLES): the zoom stage decimates the 100 Hz band.
        let sr = 48_000.0;
        let n = 1_500_000;
        let x = sa_gen::multitone(sr, n, &[(7_000.123_45, 0.3, 0.0), (7040.0, 0.6, 0.0)]);
        let m = line(&x, (0, n), sr, (6950.0, 7020.0), &crate::no_progress)
            .unwrap()
            .unwrap();
        assert!(m.decimation > 1, "{m:?}");
        assert!((m.freq - 7_000.123_45).abs() < 1e-4, "{}", m.freq);
        assert!((m.amp - 0.3).abs() < 1e-3, "{}", m.amp);
        // Complex input, negative frequency.
        let c = sa_gen::complex_tone(sr, n, -3210.987, 0.4);
        let m = line(&c, (0, n), sr, (-3300.0, -3100.0), &crate::no_progress)
            .unwrap()
            .unwrap();
        assert!(m.decimation > 1);
        assert!((m.freq + 3210.987).abs() < 1e-4, "{}", m.freq);
        assert!((m.amp - 0.4).abs() < 1e-3);
    }

    #[test]
    fn quick_freq_real_and_complex() {
        let sr = 48_000.0;
        // 5 cycles of 1000.5 Hz with a DC offset.
        let x: Samples = (0..240)
            .map(|i| (0.2 + 0.5 * (std::f64::consts::TAU * 1000.5 * i as f64 / sr).sin()) as f32)
            .collect::<Vec<f32>>()
            .into();
        let f = quick_freq(&x, sr).unwrap();
        assert!((f - 1000.5).abs() < 0.05, "{f}");
        let c = sa_gen::complex_tone(sr, 100, -2500.0, 1.0);
        assert!((quick_freq(&c, sr).unwrap() + 2500.0).abs() < 1e-3);
        assert!(quick_freq(&Samples::from(vec![1.0f32; 10]), sr).is_none());
    }
}
