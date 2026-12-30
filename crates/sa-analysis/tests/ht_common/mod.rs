//! Shared helpers of the task H tester (P-12: the PhasePlane carrier PLL holds the carrier at
//! every speed): synthetic PSK / π/4-DQPSK / QAM records through an optional two-path
//! Rayleigh-fading channel (sum-of-sinusoids gains, paths 1 ms apart), a linear drift, a
//! carrier step and AWGN at a given Es/N0; bursts with their own carrier offsets after noise;
//! the demodulation and the carrier deviation measures.

#![allow(dead_code)]

use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, DemodResult, PllSpeed};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_gen::{Constellation, Pulse, Rng, ShapedExtra, ShapedParams};

/// Modulation of a test record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mod {
    Bpsk,
    Qpsk,
    Psk8,
    /// π/4-DQPSK (demodulated as `ConstellationKind::Pi4Dqpsk`).
    Pi4,
    Qam16,
    Qam64,
}

impl Mod {
    pub fn name(self) -> &'static str {
        match self {
            Mod::Bpsk => "BPSK",
            Mod::Qpsk => "QPSK",
            Mod::Psk8 => "8-PSK",
            Mod::Pi4 => "pi/4-DQPSK",
            Mod::Qam16 => "QAM-16",
            Mod::Qam64 => "QAM-64",
        }
    }

    /// The demodulator's n-Ary and kind.
    pub fn demod(self) -> (u32, ConstellationKind) {
        match self {
            Mod::Bpsk => (2, ConstellationKind::Psk),
            Mod::Qpsk => (4, ConstellationKind::Psk),
            Mod::Psk8 => (8, ConstellationKind::Psk),
            Mod::Pi4 => (4, ConstellationKind::Pi4Dqpsk),
            Mod::Qam16 => (16, ConstellationKind::Qam16),
            Mod::Qam64 => (64, ConstellationKind::Qam64),
        }
    }

    fn generator(self) -> Constellation {
        match self {
            Mod::Bpsk => Constellation::Bpsk,
            Mod::Qpsk | Mod::Pi4 => Constellation::Qpsk,
            Mod::Psk8 => Constellation::Psk8,
            Mod::Qam16 => Constellation::Qam16,
            Mod::Qam64 => Constellation::Qam64,
        }
    }
}

/// Sum-of-sinusoids Rayleigh fading gain (unit mean power) with Doppler spread `fd` Hz.
pub struct Fader {
    w: Vec<(f64, f64)>,
}

impl Fader {
    pub fn new(rng: &mut Rng, fd: f64) -> Fader {
        let w = (0..16)
            .map(|_| {
                let a = std::f64::consts::TAU * rng.uniform();
                (
                    std::f64::consts::TAU * fd * a.cos(),
                    std::f64::consts::TAU * rng.uniform(),
                )
            })
            .collect();
        Fader { w }
    }

    pub fn at(&self, t: f64) -> Complex32 {
        let n = self.w.len() as f64;
        let (mut re, mut im) = (0.0, 0.0);
        for &(om, ph) in &self.w {
            let (s, c) = (om * t + ph).sin_cos();
            re += c;
            im += s;
        }
        Complex32::new((re / n.sqrt()) as f32, (im / n.sqrt()) as f32)
    }
}

/// One test record (complex I/Q).
#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub m: Mod,
    pub sr: f64,
    pub br: f64,
    pub fc: f64,
    /// Es/N0 at the receiver input (mean over the fading), dB.
    pub esn0: f64,
    /// Mean power of the second path (1 ms later) relative to the first (0: one path).
    pub echo: f64,
    /// Doppler spread, Hz (0: static channel).
    pub fd: f64,
    /// Linear carrier drift, Hz/s.
    pub drift: f64,
    /// Carrier step `(at s, Hz)` (0 Hz: none).
    pub jump: (f64, f64),
    pub secs: f64,
    pub seed: u64,
}

impl Case {
    /// A clean static record at [`sr_for`] `br`, 1800 Hz.
    pub fn new(m: Mod, br: f64, esn0: f64, secs: f64, seed: u64) -> Case {
        Case {
            m,
            sr: sr_for(br),
            br,
            fc: 1800.0,
            esn0,
            echo: 0.0,
            fd: 0.0,
            drift: 0.0,
            jump: (0.0, 0.0),
            secs,
            seed,
        }
    }

    /// The true carrier at symbol `k`.
    pub fn truth(&self, k: usize) -> f64 {
        let t = k as f64 / self.br;
        self.fc + self.drift * t + if t >= self.jump.0 { self.jump.1 } else { 0.0 }
    }
}

/// The sample rate used for a symbol rate: 8 kHz up to 2400 Bd (as the developer's
/// `h_carrier_hold.rs`), then 10 samples per symbol.
pub fn sr_for(br: f64) -> f64 {
    if br <= 2400.0 { 8000.0 } else { 10.0 * br }
}

/// The clean complex envelope at `c.fc` with `c.drift` (no channel, no noise).
fn clean(c: &Case, len: usize) -> Vec<Complex32> {
    let p = ShapedParams {
        constellation: c.m.generator(),
        pulse: Pulse::rrc(0.35),
        sample_rate: c.sr,
        carrier: c.fc,
        baud: c.br,
        len,
        amp: 1.0,
        complex: true,
        seed: c.seed,
    };
    let symbols = (c.m == Mod::Pi4)
        .then(|| sa_gen::pi4_dqpsk_points(sa_gen::shaped_symbol_count(&p), c.seed).0);
    let x = sa_gen::shaped_with(
        &p,
        &ShapedExtra {
            symbols,
            carrier_rate: c.drift,
            ..ShapedExtra::default()
        },
    );
    let Samples::Complex(x) = x else {
        unreachable!()
    };
    x.to_vec()
}

/// The record of `c`.
pub fn build(c: &Case) -> Signal {
    let len = (c.secs * c.sr) as usize;
    let x = clean(c, len);
    let mut rng = Rng::new(c.seed ^ 0x5eed_fade);
    let (f1, f2) = (Fader::new(&mut rng, c.fd), Fader::new(&mut rng, c.fd));
    let d = (1e-3 * c.sr) as usize;
    let a2 = c.echo.sqrt() as f32;
    let y: Vec<Complex32> = (0..len)
        .map(|i| {
            let t = i as f64 / c.sr;
            let (g1, g2) = if c.fd > 0.0 {
                (f1.at(t), f2.at(t))
            } else {
                (Complex32::new(1.0, 0.0), Complex32::new(0.0, 0.7))
            };
            let e = if i >= d {
                x[i - d]
            } else {
                Complex32::new(0.0, 0.0)
            };
            let step = if t >= c.jump.0 && c.jump.1 != 0.0 {
                let ph = std::f64::consts::TAU * c.jump.1 * (t - c.jump.0);
                Complex32::from_polar(1.0, ph as f32)
            } else {
                Complex32::new(1.0, 0.0)
            };
            (x[i] * g1 + e * g2 * a2) * step
        })
        .collect();
    let snr = c.esn0 - 10.0 * (c.sr / c.br).log10();
    let y = sa_gen::add_awgn(&Samples::from(y), snr, c.seed.wrapping_add(77));
    Signal::new(y, c.sr, "ht")
}

/// Bursts after noise: the record `c` (its fading, drift and step are ignored) gated to
/// `bursts` `(from s, to s, carrier offset Hz)`, white noise over the whole record at the
/// Es/N0 of `c` (relative to the bursts' power). Between the bursts there is noise only.
pub fn bursts(c: &Case, bursts: &[(f64, f64, f64)]) -> Signal {
    let len = (c.secs * c.sr) as usize;
    let x = clean(c, len);
    let p = x.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / len as f64;
    let mut y = vec![Complex32::new(0.0, 0.0); len];
    for &(a, b, df) in bursts {
        let (i0, i1) = ((a * c.sr) as usize, ((b * c.sr) as usize).min(len));
        for (i, v) in y.iter_mut().enumerate().take(i1).skip(i0) {
            let ph = std::f64::consts::TAU * df * (i as f64 / c.sr);
            *v = x[i] * Complex32::from_polar(1.0, ph as f32);
        }
    }
    // Noise power for the Es/N0 over the full complex band.
    let n0 = p / 10f64.powf((c.esn0 - 10.0 * (c.sr / c.br).log10()) / 10.0);
    let Samples::Complex(n) = sa_gen::white_noise(len, n0.sqrt(), true, c.seed + 99) else {
        unreachable!()
    };
    for (a, b) in y.iter_mut().zip(n.iter()) {
        *a += *b;
    }
    Signal::new(Samples::Complex(y.into()), c.sr, "ht bursts")
}

/// Demodulation parameters of `m` at `br` from the entered carrier `fc`.
pub fn params(m: Mod, pll: PllSpeed, fc: f64, br: f64) -> DemodParams {
    let (n_ary, kind) = m.demod();
    DemodParams {
        carrier: fc,
        br,
        n_ary,
        kind,
        rrc: Some(0.35),
        pll,
        ..DemodParams::default()
    }
}

pub fn demod(s: &Signal, p: &DemodParams) -> DemodResult {
    phaseplane::demodulate(s, &Selection::default(), p, &sa_dsp::no_progress).expect("demod")
}

/// Largest distance of the tracked carrier from `truth(symbol)` over the symbols `from..to`.
pub fn max_dev_in(r: &DemodResult, from: usize, to: usize, truth: impl Fn(usize) -> f64) -> f64 {
    r.track
        .iter()
        .filter(|t| (from..to).contains(&t.symbol))
        .map(|t| (t.carrier_hz - truth(t.symbol)).abs())
        .fold(0.0, f64::max)
}

/// Largest distance of the tracked carrier from `truth(symbol)` after `skip` symbols.
pub fn max_dev(r: &DemodResult, skip: usize, truth: impl Fn(usize) -> f64) -> f64 {
    max_dev_in(r, skip, usize::MAX, truth)
}

/// The first symbol from which the tracked carrier stays within `tol` Hz of `truth` (None:
/// it never settles).
pub fn settle(r: &DemodResult, tol: f64, truth: impl Fn(usize) -> f64) -> Option<usize> {
    let mut at = None;
    for t in &r.track {
        if (t.carrier_hz - truth(t.symbol)).abs() > tol {
            at = None;
        } else if at.is_none() {
            at = Some(t.symbol);
        }
    }
    at
}

/// P-12's limits after the acquisition: 3 Hz for Slow / Medium, 6 Hz for Fast / Hard.
pub fn limit(pll: PllSpeed) -> f64 {
    match pll {
        PllSpeed::Slow | PllSpeed::Medium => 3.0,
        PllSpeed::Fast | PllSpeed::Hard => 6.0,
    }
}

/// The false-lock offsets P-12 names: ±20 Hz, ±Br/M and 200 Hz (within `tol` of any).
pub fn false_lock(dev: f64, br: f64, m: u32, tol: f64) -> bool {
    [20.0, br / f64::from(m.max(1)), 200.0]
        .iter()
        .any(|&o| (dev.abs() - o).abs() <= tol)
}
