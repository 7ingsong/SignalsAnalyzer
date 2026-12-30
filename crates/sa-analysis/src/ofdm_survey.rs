//! OFDM **Survey** (O-8): the spectrum of the analysis window at a chosen point of the
//! fragment, so that the user can see where a preamble tone ends and the OFDM band begins
//! before choosing the start of Find CT.
//!
//! The window is one Find CT block: `Symbols × LS_max` samples, where `LS_max` is the longest
//! symbol of the search range (`SR / MinBr`, or the LS max in samples). As in SA, positions
//! are counted in units of `LS_max`: **Total LS** = fragment length / `LS_max`, **Current
//! LS** = window start / `LS_max`.
//!
//! The spectrum is the averaged power spectrum of [`sa_dsp::spectrum::welch`] (the level
//! calibration of its module docs) of the document's samples in the window: one-sided for a
//! real record, two-sided for I/Q. The window is capped at [`MAX_SURVEY_SAMPLES`] (the first
//! samples of a longer block), which keeps one evaluation within a few milliseconds.

use sa_core::Signal;
use sa_dsp::progress::Progress;
use sa_dsp::spectrum::{Averaging, PowerSpectrum, SpectrumError, WelchParams, welch};
use sa_dsp::window::WindowKind;

use crate::OpError;
use crate::ofdm::CtParams;

/// Longest survey window, samples.
pub const MAX_SURVEY_SAMPLES: usize = 1 << 19;
/// Default FFT size (SizeFFT) of the survey spectrum.
pub const DEFAULT_SURVEY_FFT: usize = 2048;
/// FFT sizes offered for the survey spectrum.
pub const SURVEY_FFT_SIZES: [usize; 7] = [256, 512, 1024, 2048, 4096, 8192, 16384];

/// Geometry of the survey over a fragment of `len` samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurveyLayout {
    /// `LS_max` of the search range: the unit of Total LS / Current LS, samples.
    pub unit: usize,
    /// `LS_min` of the search range, samples.
    pub ls_min: usize,
    /// Window length (one Find CT block, capped), samples.
    pub window: usize,
    /// Fragment length / `unit` (SA's Total LS).
    pub total: usize,
    /// Last window start that keeps the whole window inside the fragment, samples.
    pub max_pos: usize,
}

impl SurveyLayout {
    /// Layout of the search range `p` at `sr` over `len` samples.
    pub fn new(p: &CtParams, sr: f64, len: usize) -> Result<SurveyLayout, String> {
        let (ls_min, ls_max) = p.ls_bounds(sr)?;
        let window = (p.symbols.max(1) * ls_max).min(MAX_SURVEY_SAMPLES);
        Ok(SurveyLayout {
            unit: ls_max,
            ls_min,
            window,
            total: len / ls_max.max(1),
            max_pos: len.saturating_sub(window),
        })
    }

    /// SA's Current LS of window start `pos`.
    pub fn current(&self, pos: usize) -> usize {
        pos / self.unit.max(1)
    }

    /// Window start of Current LS `ls` (clamped to [`SurveyLayout::max_pos`]).
    pub fn pos_of(&self, ls: usize) -> usize {
        ls.saturating_mul(self.unit).min(self.max_pos)
    }

    /// The window `[start, end)` at `pos` (clamped), in fragment samples.
    pub fn range(&self, pos: usize, len: usize) -> (usize, usize) {
        let a = pos.min(self.max_pos);
        (a, (a + self.window).min(len))
    }
}

/// Survey spectrum of the document `sig` over its samples `range` (`[start, end)`, document
/// coordinates) with FFT size `fft_size` (a power of two; Blackman-Harris, 50 % overlap,
/// mean averaging). A window shorter than the FFT gives one segment of its own length.
pub fn survey_spectrum(
    sig: &Signal,
    range: (usize, usize),
    fft_size: usize,
    progress: Progress<'_>,
) -> Result<PowerSpectrum, OpError> {
    let p = WelchParams {
        fft_size,
        zero_pad: 1,
        window: WindowKind::BlackmanHarris,
        overlap: 0.5,
        averaging: Averaging::Mean,
    };
    welch(&sig.samples, range, sig.info.sample_rate, &p, progress).map_err(|e| match e {
        SpectrumError::Cancelled => OpError::Cancelled,
        SpectrumError::Invalid(m) => OpError::Invalid(m),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sa_core::Samples;
    use sa_dsp::progress::no_progress;

    /// 1 s of a 1500 Hz preamble tone, then 4 s of the `test2` OFDM (30 channels from bin 5,
    /// bins of 80 Hz: 400…2720 Hz) at 6400 Hz.
    fn preamble_then_ofdm() -> Signal {
        let sr = 6400.0;
        let tone = sa_gen::tone(sr, 6400, 1500.0, 0.5, 0.0);
        let ofdm = sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(4.0));
        let (Samples::Real(a), Samples::Real(b)) = (tone, ofdm) else {
            panic!("real signals expected");
        };
        let v: Vec<f32> = a.iter().chain(b.iter()).copied().collect();
        Signal::new(Samples::Real(v.into()), sr, "survey")
    }

    #[test]
    fn layout_counts_in_units_of_the_longest_symbol() {
        let p = CtParams {
            min_br: 20.0,
            max_br: 480.0,
            symbols: 20,
            ..CtParams::default()
        };
        // SR 9600: LS_max = 480, LS_min = 20; 66 s → 1320 LS.
        let l = SurveyLayout::new(&p, 9600.0, 66 * 9600).unwrap();
        assert_eq!((l.unit, l.ls_min, l.window), (480, 20, 9600));
        assert_eq!(l.total, 1320);
        assert_eq!(l.max_pos, 66 * 9600 - 9600);
        assert_eq!(l.current(470 * 480 + 479), 470);
        assert_eq!(l.pos_of(470), 470 * 480);
        assert_eq!(
            l.pos_of(100_000),
            l.max_pos,
            "clamped to the last full window"
        );
        assert_eq!(l.range(l.max_pos + 5, 66 * 9600), (l.max_pos, 66 * 9600));
        // A huge block is capped.
        let big = CtParams {
            symbols: 2000,
            ls_range: Some((100, 30_000)),
            ..CtParams::default()
        };
        assert_eq!(
            SurveyLayout::new(&big, 8000.0, 1 << 24).unwrap().window,
            MAX_SURVEY_SAMPLES
        );
        // A fragment shorter than the window: one position.
        let short = SurveyLayout::new(&p, 9600.0, 5000).unwrap();
        assert_eq!((short.max_pos, short.total), (0, 10));
        assert_eq!(short.range(0, 5000), (0, 5000));
        // Bad range.
        let bad = CtParams {
            min_br: 50.0,
            max_br: 40.0,
            ..CtParams::default()
        };
        assert!(SurveyLayout::new(&bad, 8000.0, 10_000).is_err());
    }

    /// O-8: in the preamble the window shows one line at the tone; in the OFDM part a flat
    /// band over the channels (400…2720 Hz) and no line standing out of it.
    #[test]
    fn spectrum_tells_the_preamble_from_the_ofdm_band() {
        let s = preamble_then_ofdm();
        let p = CtParams {
            min_br: 50.0,
            max_br: 300.0,
            symbols: 20,
            ..CtParams::default()
        };
        let l = SurveyLayout::new(&p, 6400.0, s.info.len).unwrap();
        assert_eq!((l.unit, l.window), (128, 2560));
        let band_level = |sp: &PowerSpectrum, lo: f64, hi: f64| -> f64 {
            let v: Vec<f64> = (0..sp.db.len())
                .filter(|&k| (lo..=hi).contains(&sp.freq(k)))
                .map(|k| f64::from(sp.db[k]))
                .collect();
            v.iter().sum::<f64>() / v.len() as f64
        };
        // Preamble: the tone stands > 40 dB over the band around it.
        let pre = survey_spectrum(&s, l.range(0, s.info.len), 1024, &no_progress).unwrap();
        let k = pre
            .db
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert!((pre.freq(k) - 1500.0).abs() <= pre.df, "{}", pre.freq(k));
        let peak = f64::from(pre.db[k]);
        assert!(peak - band_level(&pre, 500.0, 1200.0) > 40.0);
        // OFDM: the channels are a band well above the spectrum beyond them (the sinc skirts of
        // the rectangular symbols limit the contrast), without a line.
        let pos = l.pos_of(l.current(2 * 6400));
        let ofdm = survey_spectrum(&s, l.range(pos, s.info.len), 1024, &no_progress).unwrap();
        let inband = band_level(&ofdm, 600.0, 2500.0);
        let outband = band_level(&ofdm, 2900.0, 3150.0);
        assert!(inband - outband > 12.0, "{inband} vs {outband}");
        let top = (0..ofdm.db.len())
            .filter(|&k| (600.0..=2500.0).contains(&ofdm.freq(k)))
            .map(|k| f64::from(ofdm.db[k]))
            .fold(f64::MIN, f64::max);
        assert!(
            top - inband < 12.0,
            "no tone in the OFDM band: {top} vs {inband}"
        );
        assert_eq!(ofdm.kind, sa_core::SignalKind::Real);
        // Bad FFT size.
        assert!(matches!(
            survey_spectrum(&s, (0, 4000), 1000, &no_progress),
            Err(OpError::Invalid(_))
        ));
    }
}
