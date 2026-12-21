//! Quick preview of a whole file for the Open file explorer (SA 6.1.1.5 "Auto preview": "the
//! graphic is constructed for the whole file … preliminary scaling of signal's amplitude,
//! tentative estimation of the signal").
//!
//! Input: one chunk of samples per preview column, spread over the file (`sa_io::read_strided`
//! reads them with a byte budget, so multi-gigabyte files cost the same as small ones).
//! Output:
//! * an amplitude envelope per column — min / max and RMS of the values (complex signals:
//!   ±max |z| and RMS |z|);
//! * a quick sonogram — per column the bin-wise maximum of the Hann-windowed spectra of the
//!   chunk (one FFT per [`PreviewParams::fft_size`] samples, no overlap), complex signals
//!   centred on 0 Hz;
//! * automatic display levels on SA's scale `20·log10(|X|/N + 1)` (0 dB = silence), the same
//!   rule as the sonogram window ([`crate::levels::auto_levels`]); `sono` stays in dBFS and
//!   [`FilePreview::level_k`] converts it (`sa_dsp::level::sa_level`).
//!
//! When the file was read only in parts, the envelope and the sonogram show those parts
//! (`FilePreview::whole == false`): bursts between chunks can be missed, which is the price of
//! a preview that never takes more than a fraction of a second.

use rayon::prelude::*;
use sa_core::{Samples, SignalKind};
use sa_dsp::{Stft, StftParams, WindowKind};

use crate::levels::{self, LevelStats};

/// Preview parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreviewParams {
    /// FFT size of the quick sonogram (power of two recommended).
    pub fft_size: usize,
    /// Fixed range (dB) below the automatic Top, like Image; `None`: automatic range.
    pub image_db: Option<f32>,
}

impl Default for PreviewParams {
    /// 512-point FFT, automatic range.
    fn default() -> Self {
        PreviewParams {
            fft_size: 512,
            image_db: None,
        }
    }
}

/// The preview of a file.
#[derive(Debug, Clone, PartialEq)]
pub struct FilePreview {
    /// Sample rate used (Hz).
    pub sample_rate: f64,
    /// Real or complex (I/Q).
    pub kind: SignalKind,
    /// Frames in the whole file.
    pub total_frames: u64,
    /// `true` if every frame contributed.
    pub whole: bool,
    /// Envelope per column: minimum (complex: −max |z|).
    pub env_min: Vec<f32>,
    /// Envelope per column: maximum (complex: max |z|).
    pub env_max: Vec<f32>,
    /// RMS per column (complex: of |z|).
    pub env_rms: Vec<f32>,
    /// Largest absolute value seen.
    pub peak: f32,
    /// Quick sonogram, `cols × bins` dB values, column-major; bin 0 is the lowest frequency
    /// (0 Hz for real, −SR/2 for complex signals).
    pub sono: Vec<f32>,
    /// Columns of `sono` (= envelope columns).
    pub cols: usize,
    /// Bins per column.
    pub bins: usize,
    /// Column maxima of `sono`.
    pub peaks: Vec<f32>,
    /// FFT size used.
    pub fft_size: usize,
    /// Automatic Top level (SA dB).
    pub top_db: f32,
    /// Range below Top (dB).
    pub range_db: f32,
    /// Median of the sonogram (≈ noise floor, SA dB).
    pub floor_db: f32,
    /// SA level factor of `sono` (`sa_dsp::level::sa_level_k`).
    pub level_k: f32,
}

impl FilePreview {
    /// Duration of the file in seconds.
    pub fn duration_secs(&self) -> f64 {
        self.total_frames as f64 / self.sample_rate
    }

    /// Frequency (Hz) of the centre of bin `k`.
    pub fn bin_freq(&self, k: usize) -> f64 {
        let df = self.sample_rate / self.fft_size as f64;
        match self.kind {
            SignalKind::Real => k as f64 * df,
            SignalKind::Complex => (k as f64 - (self.fft_size / 2) as f64) * df,
        }
    }

    /// The strongest bin over the whole preview (ignoring DC of real signals), as
    /// `(frequency Hz, SA dB)`; `None` if empty.
    pub fn strongest(&self) -> Option<(f64, f32)> {
        let skip = usize::from(self.kind == SignalKind::Real);
        let mut best: Option<(usize, f32)> = None;
        for c in 0..self.cols {
            let col = &self.sono[c * self.bins..(c + 1) * self.bins];
            for (k, &v) in col.iter().enumerate().skip(skip) {
                if best.is_none_or(|(_, b)| v > b) {
                    best = Some((k, v));
                }
            }
        }
        best.map(|(k, v)| (self.bin_freq(k), sa_dsp::level::sa_level(v, self.level_k)))
    }
}

/// Preview was cancelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

/// Build the preview from per-column `chunks` (all of the same kind). `total_frames` and
/// `whole` describe how the chunks were read. Polls `cancel` per column.
pub fn compute(
    chunks: &[Samples],
    total_frames: u64,
    whole: bool,
    sample_rate: f64,
    p: &PreviewParams,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<FilePreview, Cancelled> {
    let kind = chunks.first().map_or(SignalKind::Real, Samples::kind);
    let fft = p.fft_size.max(8);
    let sp = StftParams {
        avg: 1,
        fft_size: fft,
        hop: fft,
        window: WindowKind::Hann,
    };
    let stft = Stft::new(sp, kind).expect("valid STFT parameters");
    let level_k = sa_dsp::level::sa_level_k(&sp, kind) as f32;
    let bins = stft.n_bins();
    let cols = chunks.len();
    type Col = (f32, f32, f32, Vec<f32>, f32);
    let per_col: Vec<Col> = chunks
        .par_iter()
        .map(|ch| {
            if cancel() {
                return Err(Cancelled);
            }
            let (lo, hi, rms) = envelope(ch);
            let mut out = vec![sa_dsp::FLOOR_DB; bins];
            let mut peak = [sa_dsp::FLOOR_DB];
            // Only full FFT frames (a trailing fragment would be zero-padded and striped); a
            // chunk shorter than one FFT gives one padded frame.
            let n = if ch.len() >= fft {
                ch.len() / fft
            } else {
                stft.n_columns(ch.len())
            };
            if n > 0 && ch.kind() == kind {
                stft.compute_pooled(ch, 0, n, &mut out, &mut peak, &|| cancel())
                    .map_err(|_| Cancelled)?;
            }
            Ok((lo, hi, rms, out, peak[0]))
        })
        .collect::<Result<_, _>>()?;
    let mut pv = FilePreview {
        sample_rate,
        kind,
        total_frames,
        whole,
        env_min: Vec::with_capacity(cols),
        env_max: Vec::with_capacity(cols),
        env_rms: Vec::with_capacity(cols),
        peak: 0.0,
        sono: Vec::with_capacity(cols * bins),
        cols,
        bins,
        peaks: Vec::with_capacity(cols),
        fft_size: fft,
        top_db: 80.0,
        range_db: p.image_db.unwrap_or(60.0),
        floor_db: 0.0,
        level_k,
    };
    for (lo, hi, rms, col, peak) in per_col {
        pv.env_min.push(lo);
        pv.env_max.push(hi);
        pv.env_rms.push(rms);
        pv.peak = pv.peak.max(lo.abs()).max(hi.abs());
        pv.sono.extend_from_slice(&col);
        pv.peaks.push(peak);
    }
    if let Some(st) = stats(&pv.sono, level_k) {
        (pv.top_db, pv.range_db) = match p.image_db {
            Some(r) => (levels::auto_top_sa(&st, r), r),
            None => levels::auto_levels(&st),
        };
        pv.floor_db = st.median_db;
    }
    Ok(pv)
}

/// Min, max and RMS of a chunk (complex: −max |z|, max |z|, RMS |z|).
fn envelope(s: &Samples) -> (f32, f32, f32) {
    if s.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    match s {
        Samples::Real(v) => {
            let (mut lo, mut hi, mut e) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f64);
            for &x in v.iter() {
                if x.is_finite() {
                    lo = lo.min(x);
                    hi = hi.max(x);
                    e += f64::from(x) * f64::from(x);
                }
            }
            if lo > hi {
                return (0.0, 0.0, 0.0);
            }
            (lo, hi, (e / v.len() as f64).sqrt() as f32)
        }
        Samples::Complex(v) => {
            let (mut hi, mut e) = (0.0f32, 0.0f64);
            for z in v.iter() {
                let m = z.norm_sqr();
                if m.is_finite() {
                    hi = hi.max(m);
                    e += f64::from(m);
                }
            }
            let hi = hi.sqrt();
            (-hi, hi, (e / v.len() as f64).sqrt() as f32)
        }
    }
}

/// Level statistics of the sonogram values (sub-sampled) on SA's scale (`k`), digital
/// silence left out unless everything is silent ([`levels::sa_values`], [`levels::stats_sa`]).
fn stats(v: &[f32], k: f32) -> Option<LevelStats> {
    let stride = v.len().div_ceil(levels::MAX_SAMPLES).max(1);
    let vals: Vec<f32> = v
        .iter()
        .step_by(stride)
        .copied()
        .filter(|x| x.is_finite())
        .collect();
    levels::stats_sa(levels::sa_values(vals, k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sa_core::Complex32;

    fn chunks_of(s: &Samples, cols: usize) -> Vec<Samples> {
        let n = s.len();
        (0..cols)
            .map(|c| {
                let (a, b) = (c * n / cols, (c + 1) * n / cols);
                match s {
                    Samples::Real(v) => Samples::Real(v[a..b].to_vec().into()),
                    Samples::Complex(v) => Samples::Complex(v[a..b].to_vec().into()),
                }
            })
            .collect()
    }

    #[test]
    fn real_tone_envelope_and_line() {
        let sr = 8000.0;
        let s = sa_gen::tone(sr, 80_000, 1000.0, 0.5, 0.0);
        let ch = chunks_of(&s, 100);
        let pv = compute(&ch, 80_000, true, sr, &PreviewParams::default(), &|| false).unwrap();
        assert_eq!(pv.cols, 100);
        assert_eq!(pv.bins, 257);
        assert!((pv.peak - 0.5).abs() < 0.01, "peak {}", pv.peak);
        assert!(pv.env_max.iter().all(|&m| (m - 0.5).abs() < 0.02));
        assert!(pv.env_min.iter().all(|&m| (m + 0.5).abs() < 0.02));
        assert!((pv.env_rms[10] - 0.5 / 2f32.sqrt()).abs() < 0.01);
        let (f, _) = pv.strongest().unwrap();
        assert!((f - 1000.0).abs() <= 8000.0 / 512.0, "line at {f}");
        assert!((pv.duration_secs() - 10.0).abs() < 1e-9);
        assert!(pv.top_db > pv.floor_db);
    }

    #[test]
    fn complex_tone_is_on_the_right_side() {
        let sr = 48_000.0;
        let w = 2.0 * std::f64::consts::PI * -6000.0 / sr;
        let v: Vec<Complex32> = (0..48_000)
            .map(|i| {
                let ph = w * i as f64;
                Complex32::new(0.3 * ph.cos() as f32, 0.3 * ph.sin() as f32)
            })
            .collect();
        let ch = chunks_of(&Samples::Complex(v.into()), 64);
        let pv = compute(&ch, 48_000, true, sr, &PreviewParams::default(), &|| false).unwrap();
        assert_eq!(pv.kind, SignalKind::Complex);
        assert_eq!(pv.bins, 512);
        let (f, _) = pv.strongest().unwrap();
        assert!((f + 6000.0).abs() <= sr / 512.0, "line at {f}");
        assert!((pv.env_max[3] - 0.3).abs() < 1e-3);
        assert!((pv.env_min[3] + 0.3).abs() < 1e-3);
    }

    /// S-8: a quiet recording (noise ≈ −105 dBFS, a tone ≈ −82 dBFS) with a fixed Image gets
    /// the quiet rule of the sonogram (`levels::auto_top_sa`): the palette starts at the
    /// floor's Bottom, so the noise is dark and the tone bright. (The plain rule clamps Top to
    /// median + 1 dB with Image 4: the noise sat at ≈ 75 % of the palette.)
    #[test]
    fn quiet_recording_with_a_fixed_image_uses_the_quiet_rule() {
        let sr = 8000.0;
        let n = 80_000;
        let (Samples::Real(t), Samples::Real(w)) = (
            sa_gen::tone(sr, n, 1000.0, 1.1e-4, 0.0),
            sa_gen::white_noise(n, 8e-6, false, 3),
        ) else {
            panic!("real")
        };
        let s = Samples::Real(t.iter().zip(w.iter()).map(|(a, b)| a + b).collect());
        let ch = chunks_of(&s, 100);
        let p = PreviewParams {
            image_db: Some(4.0),
            ..PreviewParams::default()
        };
        let pv = compute(&ch, n as u64, true, sr, &p, &|| false).unwrap();
        let st = stats(&pv.sono, pv.level_k).unwrap();
        assert!(st.median_db < 0.5, "not quiet: {st:?}");
        assert_eq!(pv.top_db, levels::auto_top_sa(&st, 4.0));
        assert_eq!(pv.range_db, 4.0);
        let at = |top: f32, v: f32| (v - (top - 4.0)) / 4.0;
        let (_, tone) = pv.strongest().unwrap();
        let (noise, old) = (
            at(pv.top_db, st.median_db),
            at(levels::auto_top_db(&st, 4.0), st.median_db),
        );
        println!(
            "top {} noise {noise:.2} (old {old:.2}) tone {:.2}",
            pv.top_db,
            at(pv.top_db, tone)
        );
        assert!(
            (0.0..0.1).contains(&noise),
            "noise at {noise} of the palette"
        );
        assert!(old > 0.5, "old rule: noise at {old}");
        assert!(at(pv.top_db, tone) > 0.9, "tone {tone} not bright");
    }

    #[test]
    fn empty_and_cancel() {
        let pv = compute(&[], 0, true, 8000.0, &PreviewParams::default(), &|| false).unwrap();
        assert_eq!(pv.cols, 0);
        assert!(pv.strongest().is_none());
        let ch = vec![Samples::Real(vec![0.1f32; 4096].into()); 8];
        assert_eq!(
            compute(&ch, 1, true, 8000.0, &PreviewParams::default(), &|| true),
            Err(Cancelled)
        );
    }
}
