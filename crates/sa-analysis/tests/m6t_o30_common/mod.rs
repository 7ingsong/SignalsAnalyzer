//! Shared helpers of the tester's O-30 / GitHub #34 tests (`m6t_o30_symbol_grid.rs`,
//! `slow_m6t_o30_grid_property.rs`): an OFDM record of a data section followed by a section
//! on another frequency grid (and possibly another timing), prepared and analysed as the app
//! and `sa ofdm channels` do.
#![allow(dead_code)]

use sa_analysis::ofdm::channels::{ShownSpectrum, symbol_spectrum_shown};
use sa_analysis::ofdm::{self, ChannelAnalysis, ChannelParams, Prepared};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmModulation, OfdmParams, add_awgn, ofdm as gen_ofdm};

/// Two sections of one OFDM record (LU, LG at the sample rate `sr`).
#[derive(Debug, Clone)]
pub struct TwoSections {
    pub sr: f64,
    pub lu: usize,
    pub lg: usize,
    pub channels: usize,
    pub first_bin: i64,
    pub modulation: OfdmModulation,
    pub data_symbols: usize,
    /// 0: a record with the data section only.
    pub tail_symbols: usize,
    /// Virtual shift (frequency offset) of the data section, Hz.
    pub off_data: f64,
    /// Offset of the tail section, Hz.
    pub off_tail: f64,
    /// Timing of the tail relative to the data symbols' grid, samples: negative = the tail
    /// starts that much early (the data section is cut), positive = a gap of silence first.
    pub tail_shift: i64,
    /// AWGN SNR, dB (`None`: clean).
    pub snr: Option<f64>,
    pub seed: u64,
    /// Complex (I/Q) output.
    pub complex: bool,
    /// Multipath echoes `(delay s, re, im)` of both sections.
    pub echoes: Vec<(f64, f64, f64)>,
}

impl TwoSections {
    /// LU 256 / LG 64 at 9600 Hz, 60 QPSK channels from bin 10, 40 data + 20 tail symbols,
    /// the tail 16.5 Hz (0.44 bin) off and 40 samples early, 20 dB.
    pub fn new() -> Self {
        TwoSections {
            sr: 9600.0,
            lu: 256,
            lg: 64,
            channels: 60,
            first_bin: 10,
            modulation: OfdmModulation::Qpsk,
            data_symbols: 40,
            tail_symbols: 20,
            off_data: 0.0,
            off_tail: 16.5,
            tail_shift: -40,
            snr: Some(20.0),
            seed: 1,
            complex: false,
            echoes: Vec::new(),
        }
    }

    pub fn shift(&self) -> f64 {
        self.sr / self.lu as f64
    }

    fn params(&self, symbols: usize, offset: f64, seed: u64) -> OfdmParams {
        let mut p = OfdmParams::test2();
        (p.fd, p.sample_rate) = (self.sr, self.sr);
        (p.lu, p.lg, p.channels, p.first_bin) = (self.lu, self.lg, self.channels, self.first_bin);
        p.modulation = self.modulation;
        (p.symbols, p.seed, p.amp, p.offset_hz) = (symbols, seed, 0.2, offset);
        p.complex = self.complex;
        p.echoes = self.echoes.clone();
        p
    }

    pub fn samples(&self) -> Samples {
        let d = gen_ofdm(&self.params(self.data_symbols, self.off_data, self.seed));
        let x = if self.tail_symbols == 0 {
            d
        } else {
            let t = gen_ofdm(&self.params(
                self.tail_symbols,
                self.off_tail,
                self.seed.wrapping_add(1000),
            ));
            splice(d, t, self.tail_shift)
        };
        match self.snr {
            Some(s) => add_awgn(&x, s, self.seed.wrapping_add(7)),
            None => x,
        }
    }

    /// The data symbols' channel parameters (as ADP gives them on the data part): LS = LU +
    /// LG, the useful part of symbol 0 at LG, the data offset.
    pub fn channel_params(&self) -> ChannelParams {
        let mut c =
            ChannelParams::new(self.lu, self.lg, (self.lu + self.lg) as f64, self.lg as f64);
        c.offset_hz = self.off_data;
        c
    }

    /// Index of the first analysis symbol of the tail (its useful part starts at or after
    /// the boundary): the data symbols before it.
    pub fn boundary(&self) -> usize {
        self.data_symbols
    }

    pub fn signal(&self) -> Signal {
        Signal::new(self.samples(), self.sr, "o30")
    }

    /// Prepared and analysed with [`Self::channel_params`].
    pub fn run(&self) -> (Prepared, ChannelAnalysis) {
        self.run_with(&self.channel_params())
    }

    pub fn run_with(&self, c: &ChannelParams) -> (Prepared, ChannelAnalysis) {
        let pr = ofdm::prepare(&self.signal(), &Selection::default(), &no_progress).unwrap();
        let a = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, c, &no_progress).unwrap();
        (pr, a)
    }
}

impl Default for TwoSections {
    fn default() -> Self {
        Self::new()
    }
}

/// `d` then `t`: `shift < 0` cuts `-shift` samples off the end of `d`, `shift > 0` inserts
/// that many zeros.
pub fn splice(d: Samples, t: Samples, shift: i64) -> Samples {
    fn join<T: Copy + Default>(mut d: Vec<T>, t: &[T], shift: i64) -> Vec<T> {
        if shift < 0 {
            d.truncate(d.len().saturating_sub((-shift) as usize));
        } else {
            d.extend(std::iter::repeat_n(T::default(), shift as usize));
        }
        d.extend_from_slice(t);
        d
    }
    match (d, t) {
        (Samples::Real(d), Samples::Real(t)) => Samples::Real(join(d.to_vec(), &t, shift).into()),
        (Samples::Complex(d), Samples::Complex(t)) => {
            Samples::Complex(join(d.to_vec(), &t, shift).into())
        }
        _ => unreachable!("one kind of output"),
    }
}

/// The shown spectrum of every analysed symbol.
pub fn shown_all(pr: &Prepared, a: &ChannelAnalysis) -> Vec<ShownSpectrum> {
    (0..a.nsym)
        .map(|k| symbol_spectrum_shown(&pr.z, a, k))
        .collect()
}

/// The symbols shown on their own grid.
pub fn switched(shown: &[ShownSpectrum]) -> Vec<usize> {
    shown
        .iter()
        .enumerate()
        .filter(|(_, s)| s.own_grid.is_some())
        .map(|(k, _)| k)
        .collect()
}

/// Deterministic xorshift generator for the random sweeps.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform in `[a, b)`.
    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[(self.next() % v.len() as u64) as usize]
    }
}
