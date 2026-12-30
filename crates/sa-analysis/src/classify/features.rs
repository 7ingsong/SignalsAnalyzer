//! K-1 cheap features of the classifier: the averaged spectrum of the selection (floor, SNR,
//! occupied band, discrete lines, flatness, AM symmetry) and the analytic signal of the band
//! (envelope kurtosis, on/off activity, level variation, frequency centroid track and chirps).
//! See the module docs of [`super`] for how they are used.

use rustfft::num_complex::Complex;
use sa_core::{Complex32, Signal, SignalKind};
use sa_dsp::WindowKind;
use sa_dsp::progress::{Progress, stage};
use sa_dsp::spectrum::{Averaging, PeakRanking, PowerSpectrum, WelchParams};
use serde::Serialize;

use crate::ops::OpError;

/// A discrete line of the averaged spectrum.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SpecLine {
    /// Frequency, Hz.
    pub freq: f64,
    /// Level, dB (SP-1 calibration: a tone reads its amplitude).
    pub level_db: f64,
    /// Prominence over the local floor, dB.
    pub prominence_db: f64,
    /// Share of the band's power above the floor (0…1).
    pub share: f64,
}

/// Occupied bandwidth (SP-1) of the band: `(lo, hi)` edges, Hz.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Occupied {
    /// Frequency of the strongest bin, Hz.
    pub peak_hz: f64,
    /// −3 dB edges.
    pub x3_db: (f64, f64),
    /// −10 dB edges.
    pub x10_db: (f64, f64),
    /// 99 % power edges.
    pub p99: (f64, f64),
}

/// The cheap feature vector (K-1).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Features {
    /// Length of the analysed segment, s.
    pub duration_s: f64,
    /// Sample rate, Hz.
    pub sample_rate: f64,
    /// I/Q record.
    pub iq: bool,
    /// Non-finite samples in the segment (counted as 0).
    pub nonfinite: usize,
    /// Analysed H band, Hz.
    pub band: (f64, f64),
    /// Noise floor: 10th percentile of the bins of the band widened by its width on each
    /// side, dB (spectrum level).
    pub floor_db: f64,
    /// In-band SNR: power above the floor over the floor's power in the band, dB.
    pub snr_db: f64,
    /// How far `floor_db` lies above the record-wide floor (the 10th percentile of every
    /// usable bin of the segment), dB: ≈ 0 for noise; a signal that fills the band and its
    /// surroundings at a low SNR makes the "floor" near the band its own level (K-4).
    pub floor_rise_db: f64,
    /// The raised floor (≥ 6 dB) is a flat passband with steep skirts around the band: receiver
    /// noise or the flat top of a wider band-limited signal (RRC, OFDM), which the spectrum
    /// cannot tell apart (K-4).
    pub flat_passband: bool,
    /// Occupied bandwidth of the band (SP-1).
    pub occupied: Option<Occupied>,
    /// 0.5 % / 99.5 % edges of the power above the floor, Hz.
    pub active_band: (f64, f64),
    /// Spectral flatness (geometric / arithmetic mean) of the middle 80 % of the active
    /// band: 1 for a flat top, low for a hump or lines.
    pub flatness: f64,
    /// Discrete lines (prominence ≥ 10 dB), strongest share first.
    pub lines: Vec<SpecLine>,
    /// Share of the power above the floor in the strongest line.
    pub strongest_line_share: f64,
    /// Share of the power above the floor in all the lines.
    pub line_share: f64,
    /// SNR of what is left without the lines (the modulation around a carrier), dB.
    pub residual_snr_db: f64,
    /// Mirror symmetry of the spectrum above the floor about the strongest line (−1…1; AM
    /// sidebands ≈ 1).
    pub am_symmetry: f64,
    /// Envelope kurtosis `E|z|⁴ / (E|z|²)²` over the active blocks (constant envelope 1,
    /// Gaussian noise / OFDM 2). NaN (JSON `null`) when the band holds no power at all
    /// (digital silence): the envelope gates then do not fire.
    pub kurtosis: f64,
    /// The envelope shape without the slow level changes: the kurtosis of local blocks (at
    /// least 20 ms and 40 / active bandwidth, so Gaussian noise still reads ≈ 2) with the
    /// floor's noise removed (`E|s+n|⁴ = E|s|⁴ + 4SN + 2N²`, for blocks at least 3 dB above
    /// it), the power-weighted median over the active blocks. Fading, keying on/off and level
    /// steps do not raise it (an FSK on a fading HF path still reads ≈ 1); equal to
    /// `kurtosis` when no block qualifies.
    pub kurtosis_corrected: f64,
    /// Share of the time the signal is on (1 for a continuous signal).
    pub duty: f64,
    /// On-runs (bursts or pulses) when on/off.
    pub bursts: usize,
    /// Median length of the on-runs, s (when on/off).
    pub median_burst_s: Option<f64>,
    /// On over off level (99th over 10th percentile of the block power), dB.
    pub on_off_db: f64,
    /// Standard deviation of the 20 ms block levels while on, dB (speech and fading high,
    /// digital modems low).
    pub level_std_db: f64,
    /// Spread of the frequency centroid of short frames over the active band (0…≈0.5).
    pub centroid_spread: f64,
    /// Share of the frame windows whose centroid sweeps linearly (LFM chirps).
    pub chirp_share: f64,
    /// Median sweep rate of those windows, Hz/s.
    pub chirp_rate_hz_s: Option<f64>,
    /// K-4: share of the short blocks (about one over the band's width each, at least 1 ms)
    /// whose power lies [`DROPOUT_DB`] or more under the median block's: the envelope drops
    /// to the floor (a keyed carrier, the mark tone of an FSK whose space tone lies outside
    /// the band). A carrier with AM keeps its level (A·(1 + m·x), m ≤ 1): 0.
    pub dropout_share: f64,
    /// K-4: share of the power above the floor within [`CLUSTER_HZ`] of the strongest line
    /// (its main lobe and a slow fading's sidebands, QSB at 0.05–2 Hz; on a spectrum too
    /// coarse for that only part of the main lobe), 0 without a line.
    pub line_cluster_share: f64,
    /// K-4: SNR of what is left without that cluster, dB (a carrier under QSB: nothing; AM:
    /// its audio sidebands).
    pub cluster_residual_snr_db: f64,
    /// K-4: mirror symmetry (−1…1) of the spectrum about the strongest line over the bins of
    /// the whole band outside its main lobe where either side stands [`SIDEBAND_GATE_DB`]
    /// above the floor (at least [`SIDEBAND_MIN_PAIRS`] pairs with both sides above it, else
    /// 0): AM's sidebands ≈ 1, also when they hold a small share of the power (a lightly
    /// modulated carrier, whose 99 % band is the carrier alone and so has no
    /// [`Features::am_symmetry`]).
    pub sideband_symmetry: f64,
    /// K-4: the envelope kurtosis with the envelope normalised by its own moving average
    /// over [`NORM_WINDOW_S`] (noise-corrected): a slow fading (QSB) does not raise it, a
    /// keying faster than the window does (a carrier under QSB ≈ 1; one keyed FSK tone, or
    /// on/off keying, well above).
    pub kurtosis_normalised: f64,
}

/// [`Features::line_cluster_share`]: half-width of the strongest line's cluster, Hz.
pub const CLUSTER_HZ: f64 = 3.0;
/// [`Features::sideband_symmetry`]: a bin counts when it lies this many dB above the floor.
pub const SIDEBAND_GATE_DB: f64 = 3.0;
/// [`Features::sideband_symmetry`]: fewest mirrored pairs with both sides above the gate.
pub const SIDEBAND_MIN_PAIRS: usize = 8;
/// [`Features::kurtosis_normalised`]: the moving-average window, s (short against QSB, long
/// against a keying of 50 Bd and more).
pub const NORM_WINDOW_S: f64 = 0.1;

/// [`Features::dropout_share`]: a block this many dB under the median block power is a dropout
/// (a quarter of the envelope's median amplitude).
pub const DROPOUT_DB: f64 = 12.0;

fn percentile(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut c = v.to_vec();
    c.sort_by(f64::total_cmp);
    let i = ((p * (c.len() - 1) as f64).round() as usize).min(c.len() - 1);
    c[i]
}

fn median(v: &[f64]) -> f64 {
    percentile(v, 0.5)
}

/// Bins `[k0, k1]` of `ps` inside `(lo, hi)`.
fn bins_of(ps: &PowerSpectrum, (lo, hi): (f64, f64)) -> (usize, usize) {
    let n = ps.db.len();
    let k0 = ps.bin_of(lo).ceil().max(0.0) as usize;
    let k1 = (ps.bin_of(hi).floor().max(0.0) as usize).min(n.saturating_sub(1));
    (k0.min(k1), k1)
}

/// Segment length of the averaged spectrum: ≈ 1000 bins over the band, at most a quarter of
/// the fragment (a power of two: at least 7 segments with 50 % overlap).
fn welch_len(len: usize, sr: f64, bw: f64) -> usize {
    let want = (sr / (bw / 1000.0).max(sr / 65536.0)).log2().ceil().exp2() as usize;
    let most = (len / 4).max(64);
    let most = 1usize << (usize::BITS - 1 - most.leading_zeros());
    want.clamp(256, 65536).min(most).max(16)
}

/// The spectrum part of the features and the spectrum itself.
pub(crate) struct SpectrumPart {
    pub ps: PowerSpectrum,
    pub floor_db: f64,
    pub snr_db: f64,
    pub floor_rise_db: f64,
    pub flat_passband: bool,
    pub occupied: Option<Occupied>,
    pub active_band: (f64, f64),
    pub flatness: f64,
    pub lines: Vec<SpecLine>,
    pub strongest_line_share: f64,
    pub line_share: f64,
    pub residual_snr_db: f64,
    pub am_symmetry: f64,
    pub line_cluster_share: f64,
    pub cluster_residual_snr_db: f64,
    pub sideband_symmetry: f64,
    /// Power of the floor through the band filter of [`analytic`] (skirts included), |z|²
    /// units: the noise in the analytic signal.
    pub noise_power: f64,
}

pub(crate) fn spectrum_part(
    frag: &Signal,
    band: (f64, f64),
    progress: Progress<'_>,
) -> Result<SpectrumPart, OpError> {
    let sr = frag.info.sample_rate;
    let len = frag.info.len;
    let bw = (band.1 - band.0).max(sr / 65536.0);
    let p = WelchParams {
        fft_size: welch_len(len, sr, bw),
        zero_pad: 1,
        window: WindowKind::BlackmanHarris,
        overlap: 0.5,
        averaging: Averaging::Mean,
    };
    let ps = sa_dsp::spectrum::welch(&frag.samples, (0, len), sr, &p, progress).map_err(
        |e| match e {
            sa_dsp::spectrum::SpectrumError::Cancelled => OpError::Cancelled,
            sa_dsp::spectrum::SpectrumError::Invalid(m) => OpError::Invalid(m),
        },
    )?;
    let (k0, k1) = bins_of(&ps, band);
    let lin: Vec<f64> = ps
        .db
        .iter()
        .map(|&d| 10f64.powf(f64::from(d) / 10.0))
        .collect();
    let top = ps.db[k0..=k1]
        .iter()
        .map(|&d| f64::from(d))
        .fold(f64::NEG_INFINITY, f64::max);
    // Floor near the band: the band widened by its width on each side (receiver noise around
    // a narrow signal), without the guard zones of a real record.
    let guard = ps.edge_guard_hz();
    let (fmin, fmax) = match frag.info.kind {
        SignalKind::Real => (guard, sr / 2.0 - guard),
        SignalKind::Complex => (-sr / 2.0, sr / 2.0),
    };
    let wide = (
        (band.0 - bw).max(fmin).min(band.0),
        (band.1 + bw).min(fmax).max(band.1),
    );
    let (w0, w1) = bins_of(&ps, wide);
    let near: Vec<f64> = ps.db[w0..=w1].iter().map(|&d| f64::from(d)).collect();
    // The 10th percentile of averaged bins lies below their mean: undo that bias (χ² with
    // 2·K degrees of freedom, K ≈ the averaged segments).
    let floor_db = (percentile(&near, 0.1) - p10_bias_db(ps.segments)).max(top - 120.0);
    let floor = 10f64.powf(floor_db / 10.0);
    let unit = ps.df / ps.enbw_hz;
    let total: f64 = lin[k0..=k1].iter().sum::<f64>() * unit;
    // Noise in the analytic signal of `envelope_part`: the floor through the band filter
    // `|H(f)|²` of [`analytic`], skirts included (not just the bins inside the band).
    let w = analytic_transition_eff(sr, band);
    let gain = band_filter_gain(frag.info.kind, sr, band, w);
    let enb_bins: f64 = (0..ps.db.len()).map(|k| gain(ps.freq(k)).powi(2)).sum();
    let noise_power = floor * enb_bins.max((k1 - k0 + 1) as f64) * unit;
    let noise_inband = floor * (k1 - k0 + 1) as f64 * unit;
    let ex: Vec<f64> = lin[k0..=k1].iter().map(|&x| (x - floor).max(0.0)).collect();
    let excess: f64 = ex.iter().sum::<f64>() * unit;
    let snr_db = 10.0 * (excess.max(1e-300) / noise_inband.max(1e-300)).log10();
    // The record-wide floor over every usable bin: next to the floor near the band it tells a
    // signal that fills the band and its surroundings (whose "floor" is its own level) from
    // noise.
    let (u0, u1) = bins_of(&ps, (fmin, fmax));
    let usable: Vec<f64> = ps.db[u0..=u1.max(u0)]
        .iter()
        .map(|&d| f64::from(d))
        .collect();
    let floor_wide_db = (percentile(&usable, 0.1) - p10_bias_db(ps.segments)).max(top - 120.0);
    let floor_rise_db = (floor_db - floor_wide_db).max(0.0);
    // A receiver's noise passband also lifts the floor near a selection inside it: its flat
    // top ends in steep filter skirts. So does a wider band-limited signal's flat top: named,
    // never taken for the record's floor.
    let flat_passband = floor_rise_db >= PASSBAND_MIN_RISE_DB
        && noise_passband(
            &ps.db,
            (u0, u1),
            (w0, w1),
            floor_wide_db,
            passband_smoothing(ps.df),
        );
    let occupied = ps.occupied_bandwidth(Some(band)).map(|o| Occupied {
        peak_hz: o.peak_hz,
        x3_db: o.x3_db,
        x10_db: o.x10_db,
        p99: o.p99,
    });
    // Active band: 0.5 % / 99.5 % of the power above the floor.
    let ex_total: f64 = ex.iter().sum();
    let active_band = if ex_total > 0.0 {
        let (mut a, mut b) = (0, ex.len() - 1);
        let mut cum = 0.0;
        let mut found = false;
        for (i, v) in ex.iter().enumerate() {
            cum += v;
            if !found && cum >= 0.005 * ex_total {
                a = i;
                found = true;
            }
            if cum >= 0.995 * ex_total {
                b = i;
                break;
            }
        }
        (
            ps.freq(k0 + a),
            ps.freq(k0 + b).max(ps.freq(k0 + a) + ps.df),
        )
    } else {
        band
    };
    // Flatness of the middle 80 % of the active band.
    let (a0, a1) = bins_of(
        &ps,
        (
            active_band.0 + 0.1 * (active_band.1 - active_band.0),
            active_band.1 - 0.1 * (active_band.1 - active_band.0),
        ),
    );
    let mid = &lin[a0..=a1.max(a0)];
    let am = mid.iter().sum::<f64>() / mid.len() as f64;
    let gm = (mid.iter().map(|x| x.max(1e-300).ln()).sum::<f64>() / mid.len() as f64).exp();
    let flatness = if am > 0.0 {
        (gm / am).clamp(0.0, 1.0)
    } else {
        0.0
    };
    // Lines.
    let peaks = ps.clean_peaks(24, Some(band), PeakRanking::Prominence);
    let ref_power = excess.max(1e-300);
    let mut lines: Vec<SpecLine> = peaks
        .iter()
        .filter(|p| p.prominence_db >= LINE_PROMINENCE_DB)
        .map(|p| {
            let pw = 10f64.powf(p.level_db / 10.0) - floor;
            SpecLine {
                freq: p.freq,
                level_db: p.level_db,
                prominence_db: p.prominence_db,
                share: (pw.max(0.0) / ref_power).min(1.0),
            }
        })
        .collect();
    lines.sort_by(|a, b| b.share.total_cmp(&a.share));
    lines.truncate(MAX_LINES);
    let strongest_line_share = lines.first().map_or(0.0, |l| l.share);
    let line_share = lines.iter().map(|l| l.share).sum::<f64>().min(1.0);
    // AM symmetry about the strongest line.
    let am_symmetry = lines.first().map_or(0.0, |l| {
        let c = ps.bin_of(l.freq).round() as isize;
        let lobe = 4 * (ps.fft_len / ps.seg_len.max(1)).max(1) as isize;
        let reach = ((active_band.1 - active_band.0) / ps.df).ceil() as isize;
        let mut pairs: Vec<(f64, f64)> = Vec::new();
        for d in lobe + 1..=reach.max(lobe + 1) {
            let (u, v) = (c + d, c - d);
            if u < k0 as isize || v < k0 as isize || u > k1 as isize || v > k1 as isize {
                continue;
            }
            pairs.push((f64::from(ps.db[u as usize]), f64::from(ps.db[v as usize])));
        }
        // Pearson correlation of the two sides (dB).
        let n = pairs.len() as f64;
        if n < 8.0 {
            return 0.0;
        }
        let (mx, my) = (
            pairs.iter().map(|p| p.0).sum::<f64>() / n,
            pairs.iter().map(|p| p.1).sum::<f64>() / n,
        );
        let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
        for (x, y) in &pairs {
            sxy += (x - mx) * (y - my);
            sxx += (x - mx) * (x - mx);
            syy += (y - my) * (y - my);
        }
        if sxx > 0.0 && syy > 0.0 {
            sxy / (sxx * syy).sqrt()
        } else {
            0.0
        }
    });
    let _ = total;
    // The strongest line's cluster (main lobe, QSB sidebands) and what is left without it.
    let (line_cluster_share, cluster_residual_snr_db) = lines.first().map_or((0.0, 99.0), |l| {
        // Only ±CLUSTER_HZ: on a coarse spectrum (a short fragment) the main lobe alone is
        // wider, the sum holds part of the line and the line's own share stays the larger.
        let (c0, c1) = bins_of(&ps, (l.freq - CLUSTER_HZ, l.freq + CLUSTER_HZ));
        let cl: f64 = (c0.max(k0)..=c1.min(k1))
            .map(|k| (lin[k] - floor).max(0.0))
            .sum::<f64>()
            * unit;
        let share = (cl / excess.max(1e-300)).min(1.0);
        let rest = (excess - cl).max(0.0);
        (
            share,
            (10.0 * (rest.max(1e-300) / noise_inband.max(1e-300)).log10()).max(-99.0),
        )
    });
    // Mirror symmetry about the strongest line over the gated bins of the whole band.
    let sideband_symmetry = lines.first().map_or(0.0, |l| {
        let c = ps.bin_of(l.freq).round() as isize;
        let lobe = 4 * (ps.fft_len / ps.seg_len.max(1)).max(1) as isize;
        let gate = floor_db + SIDEBAND_GATE_DB;
        let (mut pairs, mut both) = (Vec::new(), 0usize);
        let mut d = lobe + 1;
        loop {
            let (u, v) = (c + d, c - d);
            if u > k1 as isize || v < k0 as isize {
                break;
            }
            let (a, b) = (f64::from(ps.db[u as usize]), f64::from(ps.db[v as usize]));
            if a >= gate || b >= gate {
                pairs.push((a, b));
                if a >= gate && b >= gate {
                    both += 1;
                }
            }
            d += 1;
        }
        if both < SIDEBAND_MIN_PAIRS {
            return 0.0;
        }
        let n = pairs.len() as f64;
        let (mx, my) = (
            pairs.iter().map(|p| p.0).sum::<f64>() / n,
            pairs.iter().map(|p| p.1).sum::<f64>() / n,
        );
        let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
        for (x, y) in &pairs {
            sxy += (x - mx) * (y - my);
            sxx += (x - mx) * (x - mx);
            syy += (y - my) * (y - my);
        }
        if sxx > 0.0 && syy > 0.0 {
            sxy / (sxx * syy).sqrt()
        } else {
            0.0
        }
    });
    // What is left without the lines, over the floor's power in the band.
    let line_power: f64 = lines.iter().map(|l| l.share).sum::<f64>() * ref_power;
    let residual = (excess - line_power).max(0.0);
    let residual_snr_db = 10.0 * (residual.max(1e-300) / noise_inband.max(1e-300)).log10();
    Ok(SpectrumPart {
        ps,
        floor_db,
        snr_db,
        floor_rise_db,
        flat_passband,
        occupied,
        active_band,
        flatness,
        lines,
        strongest_line_share,
        line_share,
        residual_snr_db: residual_snr_db.max(-99.0),
        am_symmetry,
        line_cluster_share,
        cluster_residual_snr_db,
        sideband_symmetry,
        noise_power,
    })
}

/// Lines of the features: prominence at least this, dB.
pub const LINE_PROMINENCE_DB: f64 = 10.0;
/// Most lines kept.
pub const MAX_LINES: usize = 12;
/// On/off contrast (99th over 10th percentile of the block power) for an on/off signal, dB.
pub const ON_OFF_DB: f64 = 10.0;
/// Frames per chirp window.
pub const CHIRP_FRAMES: usize = 12;
/// A chirp window's linear fit explains this share of the centroid variance.
pub const CHIRP_R2: f64 = 0.9;
/// … and sweeps at least this share of the active band.
pub const CHIRP_SPAN: f64 = 0.2;
/// Frame lengths of the chirp search, in units of `sr / active_bw` (several scales: a fast
/// sweep needs short frames, a slow one long frames).
pub const CHIRP_SCALES: [f64; 3] = [4.0, 16.0, 64.0];

/// Envelope and frequency-track part of the features.
pub(crate) struct EnvelopePart {
    pub kurtosis: f64,
    pub kurtosis_corrected: f64,
    pub duty: f64,
    pub bursts: usize,
    pub median_burst_s: Option<f64>,
    pub on_off_db: f64,
    pub level_std_db: f64,
    pub centroid_spread: f64,
    pub chirp_share: f64,
    pub chirp_rate_hz_s: Option<f64>,
    pub dropout_share: f64,
    pub kurtosis_normalised: f64,
}

/// Block powers of `z` (blocks of `b` samples).
fn block_power(z: &[Complex32], b: usize) -> Vec<f64> {
    z.chunks_exact(b.max(1))
        .map(|c| c.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / c.len() as f64)
        .collect()
}

/// On/off mask of block powers: above the dB midpoint of the 10th and 99th percentiles when
/// they are [`ON_OFF_DB`] apart, else all on. Returns the mask and the contrast.
fn on_mask(p: &[f64]) -> (Vec<bool>, f64) {
    let d: Vec<f64> = p.iter().map(|&x| 10.0 * x.max(1e-300).log10()).collect();
    let (lo, hi) = (percentile(&d, 0.1), percentile(&d, 0.99));
    let contrast = hi - lo;
    if contrast >= ON_OFF_DB {
        let thr = 0.5 * (lo + hi);
        (d.iter().map(|&x| x > thr).collect(), contrast)
    } else {
        (vec![true; p.len()], contrast)
    }
}

pub(crate) fn envelope_part(
    z: &[Complex32],
    sr: f64,
    active_bw: f64,
    band_bw: f64,
    noise_power: f64,
    snr_db: f64,
) -> EnvelopePart {
    let bw = active_bw.max(sr / 65536.0);
    // Activity blocks: 1 ms, at least 8 degrees of freedom of the active band.
    let b = ((1e-3 * sr).round() as usize)
        .max((8.0 * sr / bw).round() as usize)
        .max(4)
        .min((z.len() / 16).max(1));
    let bp = block_power(z, b);
    let (on, contrast) = on_mask(&bp);
    let on_count = on.iter().filter(|&&x| x).count();
    let duty = if bp.is_empty() {
        1.0
    } else {
        on_count as f64 / bp.len() as f64
    };
    let mut runs: Vec<usize> = Vec::new();
    let mut cur = 0usize;
    for &o in &on {
        if o {
            cur += 1;
        } else if cur > 0 {
            runs.push(cur);
            cur = 0;
        }
    }
    if cur > 0 {
        runs.push(cur);
    }
    let onoff = contrast >= ON_OFF_DB && duty < 0.97;
    let bursts = if onoff { runs.len() } else { 0 };
    let median_burst_s = onoff.then(|| {
        let r: Vec<f64> = runs.iter().map(|&n| (n * b) as f64 / sr).collect();
        median(&r)
    });
    // Kurtosis over the on blocks.
    let (mut m2, mut m4, mut n) = (0.0f64, 0.0f64, 0usize);
    for (i, blk) in z.chunks_exact(b.max(1)).enumerate() {
        if !on.get(i).copied().unwrap_or(true) {
            continue;
        }
        for v in blk {
            let p = f64::from(v.norm_sqr());
            m2 += p;
            m4 += p * p;
            n += 1;
        }
    }
    let (m2, m4) = if n > 0 {
        (m2 / n as f64, m4 / n as f64)
    } else {
        (0.0, 0.0)
    };
    // No power at all (digital silence): the envelope shape is undefined (NaN), not constant.
    let kurtosis = if m2 > 0.0 { m4 / (m2 * m2) } else { f64::NAN };
    let kurtosis_corrected = local_kurtosis(z, sr, bw, noise_power, snr_db).unwrap_or(kurtosis);
    let kurtosis_normalised = normalised_kurtosis(z, sr, noise_power, snr_db).unwrap_or(kurtosis);
    // Level variation: 20 ms blocks while on.
    let lb = ((0.02 * sr).round() as usize)
        .max(b)
        .min((z.len() / 4).max(1));
    let lp = block_power(z, lb);
    let (lon, _) = on_mask(&lp);
    let ld: Vec<f64> = lp
        .iter()
        .zip(&lon)
        .filter(|(_, o)| **o)
        .map(|(&x, _)| 10.0 * x.max(1e-300).log10())
        .collect();
    let level_std_db = if ld.len() >= 2 {
        let m = ld.iter().sum::<f64>() / ld.len() as f64;
        (ld.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (ld.len() - 1) as f64).sqrt()
    } else {
        0.0
    };
    // Frequency centroid of short frames; its spread at the finest scale.
    let w = ((CHIRP_SCALES[0] * sr / bw).round() as usize).clamp(4, ((0.05 * sr) as usize).max(4));
    let (frames, fon) = centroid_frames(z, sr, w);
    let act: Vec<f64> = frames
        .iter()
        .zip(&fon)
        .filter(|(_, o)| **o)
        .map(|(f, _)| f.0)
        .collect();
    let centroid_spread = if act.len() >= 4 {
        let m = act.iter().sum::<f64>() / act.len() as f64;
        (act.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / act.len() as f64).sqrt() / bw
    } else {
        0.0
    };
    // Chirps: the best share over the frame scales.
    let (mut chirp_share, mut chirp_rate) = (0.0f64, None);
    for (i, scale) in CHIRP_SCALES.iter().enumerate() {
        let wi = ((scale * sr / bw).round() as usize).clamp(4, ((0.2 * sr) as usize).max(4));
        let (fr, on) = if i == 0 {
            (frames.clone(), fon.clone())
        } else {
            centroid_frames(z, sr, wi)
        };
        let (share, rate) = chirp_search(&fr, &on, sr, wi, bw);
        if share > chirp_share {
            chirp_share = share;
            chirp_rate = rate;
        }
    }
    // Dropouts: blocks of about one over the band's width (the analytic signal's resolution),
    // at least 1 ms, against the median block.
    let db_len = ((sr / band_bw.max(1e-9)).round() as usize)
        .max((1e-3 * sr).round() as usize)
        .max(1)
        .min((z.len() / 16).max(1));
    let dp = block_power(z, db_len);
    let dropout_share = if dp.len() >= 16 {
        let med = median(&dp);
        let lim = med * 10f64.powf(-DROPOUT_DB / 10.0);
        dp.iter().filter(|&&x| x < lim).count() as f64 / dp.len() as f64
    } else {
        0.0
    };
    EnvelopePart {
        dropout_share,
        kurtosis_normalised,
        kurtosis,
        kurtosis_corrected,
        duty,
        bursts,
        median_burst_s,
        on_off_db: contrast,
        level_std_db,
        centroid_spread,
        chirp_share,
        chirp_rate_hz_s: chirp_rate,
    }
}

/// [`Features::kurtosis_normalised`]: the kurtosis of `|z|²` against its centred moving
/// average `S` over [`NORM_WINDOW_S`], noise-corrected as [`local_kurtosis`]
/// (`E|s+n|⁴ = E|s|⁴ + 4SN + 2N²`, `s = S − N`), over the samples whose local level is at
/// least 3 dB above the noise; `None` when none is.
fn normalised_kurtosis(z: &[Complex32], sr: f64, noise_power: f64, snr_db: f64) -> Option<f64> {
    let n = z.len();
    let w = ((NORM_WINDOW_S * sr).round() as usize).max(8);
    if n < 2 * w {
        return None;
    }
    let nn = noise_power.max(0.0) * clamp01(snr_db / NOISE_CORRECTION_FULL_DB);
    let mut cum = Vec::with_capacity(n + 1);
    cum.push(0.0f64);
    for v in z {
        let last = *cum.last().unwrap_or(&0.0);
        cum.push(last + f64::from(v.norm_sqr()));
    }
    let half = w / 2;
    let (mut acc, mut cnt) = (0.0f64, 0usize);
    for (i, v) in z.iter().enumerate().take(n - half).skip(half) {
        let (a, b) = (i - half, (i + half + 1).min(n));
        let m = (cum[b] - cum[a]) / (b - a) as f64;
        let s = m - nn;
        if m <= 0.0 || s < nn {
            continue;
        }
        let p = f64::from(v.norm_sqr());
        acc += (p * p - 4.0 * s * nn - 2.0 * nn * nn) / (s * s);
        cnt += 1;
    }
    (cnt > 0).then(|| (acc / cnt as f64).max(0.5))
}

/// Noise-corrected kurtosis of local blocks, power-weighted median (see
/// [`Features::kurtosis_corrected`]); `None` when no block is 3 dB above the noise.
fn local_kurtosis(z: &[Complex32], sr: f64, bw: f64, noise_power: f64, snr_db: f64) -> Option<f64> {
    let lb = ((0.02 * sr).max(40.0 * sr / bw).round() as usize)
        .max(16)
        .min(z.len().max(1));
    // Near 0 dB in-band SNR the noise estimate dominates: the correction fades in between 0
    // and 3 dB (no switch).
    let nn = noise_power.max(0.0) * clamp01(snr_db / NOISE_CORRECTION_FULL_DB);
    let mut ks: Vec<(f64, f64)> = z
        .chunks_exact(lb)
        .filter_map(|c| {
            let (mut m2, mut m4) = (0.0f64, 0.0f64);
            for v in c {
                let p = f64::from(v.norm_sqr());
                m2 += p;
                m4 += p * p;
            }
            let n = c.len() as f64;
            let (m2, m4) = (m2 / n, m4 / n);
            let s = m2 - nn;
            // Blocks at least 3 dB above the noise.
            (m2 > 0.0 && s >= nn).then(|| {
                let k = (m4 - 4.0 * s * nn - 2.0 * nn * nn) / (s * s);
                (k.clamp(0.5, (m4 / (m2 * m2)).max(0.5)), s)
            })
        })
        .collect();
    if ks.is_empty() {
        return None;
    }
    ks.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = ks.iter().map(|x| x.1).sum();
    let mut acc = 0.0;
    for (k, w) in &ks {
        acc += w;
        if acc >= 0.5 * total {
            return Some(*k);
        }
    }
    ks.last().map(|x| x.0)
}

/// Frequency centroids `(Hz, power)` of frames of `w` samples (arg Σ z[n]·z*[n−1]) and their
/// on mask.
fn centroid_frames(z: &[Complex32], sr: f64, w: usize) -> (Vec<(f64, f64)>, Vec<bool>) {
    let frames: Vec<(f64, f64)> = z
        .chunks_exact(w.max(2))
        .map(|c| {
            let mut acc = Complex::new(0.0f64, 0.0f64);
            let mut p = 0.0f64;
            for k in 1..c.len() {
                let a = Complex::new(f64::from(c[k].re), f64::from(c[k].im));
                let b = Complex::new(f64::from(c[k - 1].re), f64::from(c[k - 1].im));
                acc += a * b.conj();
                p += a.norm_sqr();
            }
            (acc.arg() * sr / std::f64::consts::TAU, p)
        })
        .collect();
    let fp: Vec<f64> = frames.iter().map(|f| f.1).collect();
    let (on, _) = on_mask(&fp);
    (frames, on)
}

/// Share of the windows of [`CHIRP_FRAMES`] consecutive on frames whose centroid follows a
/// line (R² ≥ [`CHIRP_R2`]) across at least [`CHIRP_SPAN`] of the band, and the median sweep
/// rate of those windows, Hz/s.
fn chirp_search(
    frames: &[(f64, f64)],
    on: &[bool],
    sr: f64,
    w: usize,
    bw: f64,
) -> (f64, Option<f64>) {
    let k = CHIRP_FRAMES;
    let (mut windows, mut chirps) = (0usize, 0usize);
    let mut rates: Vec<f64> = Vec::new();
    let xm = (k as f64 - 1.0) / 2.0;
    let sxx: f64 = (0..k).map(|i| (i as f64 - xm).powi(2)).sum();
    if frames.len() >= k {
        for s in 0..=frames.len() - k {
            if !on[s..s + k].iter().all(|&o| o) {
                continue;
            }
            windows += 1;
            let ys: Vec<f64> = frames[s..s + k].iter().map(|f| f.0).collect();
            let ym = ys.iter().sum::<f64>() / k as f64;
            let sxy: f64 = ys
                .iter()
                .enumerate()
                .map(|(i, y)| (i as f64 - xm) * (y - ym))
                .sum();
            let syy: f64 = ys.iter().map(|y| (y - ym).powi(2)).sum();
            if syy <= 0.0 {
                continue;
            }
            let slope = sxy / sxx;
            let r2 = sxy * sxy / (sxx * syy);
            if r2 >= CHIRP_R2 && slope.abs() * (k - 1) as f64 >= CHIRP_SPAN * bw {
                chirps += 1;
                rates.push(slope.abs() * sr / w as f64);
            }
        }
    }
    let share = if windows >= k {
        chirps as f64 / windows as f64
    } else {
        0.0
    };
    (share, (!rates.is_empty()).then(|| median(&rates)))
}

/// The noise correction of the kurtosis is complete from this in-band SNR on, dB (faded in
/// linearly from 0 dB).
pub const NOISE_CORRECTION_FULL_DB: f64 = 3.0;

fn clamp01(x: f64) -> f64 {
    if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) }
}

/// [`noise_passband`] is tested from this floor rise (dB) up: a signal at a low SNR lifts the
/// floor near its band by a few dB only (1.5–4 dB in the K-4 sweep).
const PASSBAND_MIN_RISE_DB: f64 = 6.0;

/// Half-width (bins) of the smoothing of [`noise_passband`]: ±[`PASSBAND_SMOOTH_HZ`], at least
/// 2 bins, so the noise of a fine FFT (≈ 1 Hz bins at 11025 Hz on a long record) does not stop
/// the −3 dB expansion at a dip.
fn passband_smoothing(df: f64) -> usize {
    if df > 0.0 && df.is_finite() {
        ((PASSBAND_SMOOTH_HZ / df).round() as usize).max(2)
    } else {
        2
    }
}

/// Smoothing half-width of [`noise_passband`], Hz.
const PASSBAND_SMOOTH_HZ: f64 = 25.0;

/// The bins `near` (around the band) lie on the flat top of a receiver's noise passband: the
/// spectrum smoothed over ±`half` bins stays within 3 dB of the median of `near` out to two edges, and
/// beyond each edge that is not the end of the usable bins `usable` it falls to within 3 dB
/// of the record floor `floor_db` within a quarter of the passband width (at least 3 bins) —
/// filter skirts (an 8th-order Butterworth SSB passband 300–2700 Hz at 8 kHz falls 27 dB in
/// ≈ 17 % of its width). A sinc² hump or a slowly falling one is not; a band-limited (RRC)
/// signal's flat top is as steep as a receiver's passband, so this only names the two
/// readings ([`Features::flat_passband`]); it never confirms noise.
fn noise_passband(
    db: &[f32],
    (u0, u1): (usize, usize),
    (w0, w1): (usize, usize),
    floor_db: f64,
    half: usize,
) -> bool {
    if u1 <= u0 + 8 || w1 < w0 {
        return false;
    }
    let sm = |k: usize| {
        let (a, b) = (k.saturating_sub(half).max(u0), (k + half).min(u1));
        let p: f64 = db[a..=b]
            .iter()
            .map(|&d| 10f64.powf(f64::from(d) / 10.0))
            .sum::<f64>()
            / (b - a + 1) as f64;
        10.0 * p.max(1e-300).log10()
    };
    let near: Vec<f64> = db[w0..=w1].iter().map(|&d| f64::from(d)).collect();
    let top = percentile(&near, 0.5);
    let (mut a, mut b) = (w0, w1);
    while a > u0 && sm(a - 1) >= top - 3.0 {
        a -= 1;
    }
    while b < u1 && sm(b + 1) >= top - 3.0 {
        b += 1;
    }
    let step = ((0.25 * (b - a) as f64).round() as usize).max(3);
    let low = floor_db + 3.0;
    let left = a == u0 || (a.saturating_sub(step).max(u0)..a).any(|k| sm(k) <= low);
    let right = b == u1 || (b + 1..=(b + step).min(u1)).any(|k| sm(k) <= low);
    (a > u0 || b < u1) && left && right
}

/// Bias of the 10th percentile of noise bins averaged over `segments` Welch segments against
/// their mean, dB (negative): the χ² quantile with `2K` degrees of freedom (Wilson–Hilferty).
/// `K` is taken as 0.9 × the segments (50 % overlap of the Blackman–Harris window).
pub(crate) fn p10_bias_db(segments: usize) -> f64 {
    // Standard normal 10 % quantile.
    let z = -1.281_551_565_5;
    let nu = 2.0 * (0.9 * segments.max(1) as f64).max(1.0);
    let a = 2.0 / (9.0 * nu);
    let q = (1.0 - a + z * a.sqrt()).max(0.05).powi(3);
    10.0 * q.log10()
}

/// Transition width asked of the band filter of [`analytic`]: the detectors' default
/// `sr/256`, at most an eighth of the band, so a narrow band does not take in several times
/// its own width of noise through the skirts.
pub(crate) fn analytic_transition(sr: f64, band: (f64, f64)) -> f64 {
    (sr * sa_dsp::detect::DEFAULT_TRANSITION_FRACTION).min((band.1 - band.0).abs() / 8.0)
}

/// The transition width the filter really gets (widened if the taps would not fit).
fn analytic_transition_eff(sr: f64, band: (f64, f64)) -> f64 {
    sa_dsp::spectral::BandSpec {
        transition_hz: Some(analytic_transition(sr, band)),
        atten_db: sa_dsp::detect::DETECTOR_ATTEN_DB,
    }
    .transition(sr)
}

/// Amplitude gain of the band filter of [`analytic`] at `f` (in-band 1), as designed by
/// `sa_dsp::detect::analytic` (a real record: the band kept clear of 0 Hz and sr/2, positive
/// frequencies only).
fn band_filter_gain(kind: SignalKind, sr: f64, band: (f64, f64), w: f64) -> impl Fn(f64) -> f64 {
    let (lo, hi) = (band.0.min(band.1), band.0.max(band.1));
    let half = sr / 2.0;
    move |f: f64| match kind {
        SignalKind::Real => {
            let lo = lo.max(0.75 * w).min(half);
            let hi = hi.min(half - 0.75 * w).max(lo);
            if f > 0.0 {
                sa_dsp::spectral::band_gain(f, lo, hi, w)
            } else {
                0.0
            }
        }
        SignalKind::Complex => sa_dsp::spectral::band_gain_circular(f, lo, hi, w, sr),
    }
}

/// The analytic signal of the band of `frag` (whole fragment), with the band filter of
/// [`analytic_transition`].
pub(crate) fn analytic(
    frag: &Signal,
    band: (f64, f64),
    progress: Progress<'_>,
) -> Result<Vec<Complex32>, OpError> {
    let sr = frag.info.sample_rate;
    Ok(sa_dsp::detect::analytic(
        &frag.samples,
        sr,
        Some(band),
        Some(analytic_transition(sr, band)),
        &stage(progress, 0.0, 1.0),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat passband with steep skirts is a receiver's noise passband; a hump that falls
    /// slowly (a signal) is not, nor a spectrum that never reaches the floor.
    #[test]
    fn noise_passband_needs_steep_skirts() {
        let n = 200;
        let flat: Vec<f32> = (0..n)
            .map(|k| if (30..170).contains(&k) { -40.0 } else { -70.0 })
            .collect();
        assert!(noise_passband(&flat, (0, n - 1), (90, 110), -70.0, 2));
        // Filter skirts falling 30 dB over 20 bins (14 % of the passband's width).
        let skirts: Vec<f32> = (0..n)
            .map(|k| {
                let out = (30i32 - k as i32).max(k as i32 - 169).max(0) as f32;
                (-40.0 - 1.5 * out).max(-70.0)
            })
            .collect();
        assert!(noise_passband(&skirts, (0, n - 1), (90, 110), -70.0, 2));
        let hump: Vec<f32> = (0..n)
            .map(|k| (-40.0 - 0.3 * (k as f32 - 100.0).abs()).max(-70.0))
            .collect();
        assert!(!noise_passband(&hump, (0, n - 1), (90, 110), -70.0, 2));
        // Smoothing over ±25 Hz: wide in bins on a fine FFT, at least 2 bins.
        assert_eq!(passband_smoothing(0.5), 50);
        assert_eq!(passband_smoothing(15.6), 2);
        assert_eq!(passband_smoothing(0.0), 2);
        let all = vec![-40.0f32; n];
        assert!(!noise_passband(&all, (0, n - 1), (90, 110), -70.0, 2));
    }

    /// The analytic signal of a carrier with the amplitude `a(t)`.
    fn carrier(sr: f64, secs: f64, a: impl Fn(f64) -> f64) -> Vec<Complex32> {
        (0..(sr * secs) as usize)
            .map(|i| {
                let t = i as f64 / sr;
                let ph = std::f64::consts::TAU * 300.0 * t;
                let g = a(t);
                Complex32::new((g * ph.cos()) as f32, (g * ph.sin()) as f32)
            })
            .collect()
    }

    /// K-4: the normalised kurtosis ignores a slow fading (QSB at 0.2–1 Hz, 50–90 % deep,
    /// whose plain kurtosis is above 1.05) but not an on/off keying at 50 Bd.
    #[test]
    fn normalised_kurtosis_ignores_qsb_not_keying() {
        let sr = 8000.0;
        for (rate, depth) in [(0.2, 0.5), (0.5, 0.8), (1.0, 0.9)] {
            let z = carrier(sr, 10.0, |t| {
                1.0 - depth * (0.5 + 0.5 * (std::f64::consts::TAU * rate * t).sin())
            });
            let k = normalised_kurtosis(&z, sr, 0.0, 99.0).unwrap();
            let p: Vec<f64> = z.iter().map(|v| f64::from(v.norm_sqr())).collect();
            let m2 = p.iter().sum::<f64>() / p.len() as f64;
            let m4 = p.iter().map(|x| x * x).sum::<f64>() / p.len() as f64;
            // At most a little under 1 (a deep fade's bottom is under its window's mean).
            assert!(k > 0.85 && k < 1.03, "QSB {rate} Hz {depth}: {k}");
            assert!(
                m4 / (m2 * m2) > 1.05,
                "QSB {rate} Hz {depth}: plain {}",
                m4 / m2 / m2
            );
        }
        // On/off keying at 50 Bd (random bits): far above the CW bound.
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let bits: Vec<bool> = (0..600)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x & 1 == 1
            })
            .collect();
        let z = carrier(sr, 10.0, |t| {
            if bits[((t * 50.0) as usize).min(bits.len() - 1)] {
                1.0
            } else {
                0.05
            }
        });
        let k = normalised_kurtosis(&z, sr, 0.0, 99.0).unwrap();
        assert!(k > 1.3, "keyed: {k}");
        // Too short for the window: none.
        assert!(normalised_kurtosis(&z[..1000], sr, 0.0, 99.0).is_none());
    }
}
