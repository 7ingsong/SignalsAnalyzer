//! Tester helpers for the PhasePlane adaptive equalizer (P-35 stage 1, P-46…P-48): sa-gen
//! signals with known symbols, a multipath channel applied here as an FIR on the samples
//! (not through sa-gen's channel option), and a ground-truth symbol comparison.

#![allow(dead_code)]

use sa_analysis::phaseplane::{
    self, ConstellationKind, DemodParams, DemodResult, EqParams, PllSpeed,
};
use sa_core::{Complex32, Samples, Selection, Signal};

pub const SR: f64 = 8000.0;
pub const BR: f64 = 1000.0;
/// Samples per symbol (integer, so a symbol-spaced echo is an integer sample delay).
pub const SPS: usize = 8;
/// Carrier of the real records.
pub const FC_REAL: f64 = 1800.0;
/// Carrier of the I/Q records.
pub const FC_IQ: f64 = 1500.0;

pub type C = sa_dsp::fir::C64;

pub fn cpx(mag: f64, rad: f64) -> C {
    C::from_polar(mag, rad)
}

/// Multipath channel: `(delay in symbols, complex gain)` per path.
pub type Channel = Vec<(usize, C)>;

/// A test record with its sent points (gen scale).
pub struct Rec {
    pub sig: Signal,
    pub sent: Vec<C>,
    pub fc: f64,
    pub iq: bool,
}

/// `symbols` symbols of `c` with `pulse`, real at [`FC_REAL`] or I/Q at [`FC_IQ`], through
/// `ch` (FIR on the samples; real records accept only real gains), `snr` dB (None: clean).
pub fn record(
    c: sa_gen::Constellation,
    pulse: sa_gen::Pulse,
    iq: bool,
    symbols: usize,
    ch: &Channel,
    snr: Option<f64>,
    seed: u64,
) -> Rec {
    let fc = if iq { FC_IQ } else { FC_REAL };
    let p = sa_gen::ShapedParams {
        constellation: c,
        pulse,
        sample_rate: SR,
        carrier: fc,
        baud: BR,
        len: symbols * SPS,
        amp: 0.3,
        complex: iq,
        seed,
    };
    let x = sa_gen::shaped(&p);
    let sent = sa_gen::shaped_symbols(&p)
        .into_iter()
        .map(|i| {
            let (re, im) = c.point(i);
            C::new(re, im)
        })
        .collect();
    let y = apply_channel(&x, ch);
    let y = match snr {
        Some(s) => sa_gen::add_awgn(&y, s, seed ^ 0x5eed),
        None => y,
    };
    Rec {
        sig: Signal::new(y, SR, "pp46t"),
        sent,
        fc,
        iq,
    }
}

/// `y[n] = Σ g·x[n − d·SPS]` (empty channel: identity).
pub fn apply_channel(x: &Samples, ch: &Channel) -> Samples {
    if ch.is_empty() {
        return x.clone();
    }
    match x {
        Samples::Real(v) => {
            assert!(
                ch.iter().all(|(_, g)| g.im == 0.0),
                "real records take real gains"
            );
            let mut y = vec![0.0f32; v.len()];
            for &(d, g) in ch {
                let k = d * SPS;
                for n in k..v.len() {
                    y[n] += (g.re * f64::from(v[n - k])) as f32;
                }
            }
            y.into()
        }
        Samples::Complex(v) => {
            let mut y = vec![Complex32::new(0.0, 0.0); v.len()];
            for &(d, g) in ch {
                let k = d * SPS;
                let g = Complex32::new(g.re as f32, g.im as f32);
                for n in k..v.len() {
                    y[n] += g * v[n - k];
                }
            }
            y.into()
        }
    }
}

/// The channel the complex envelope sees at carrier `fc`: a delay of `d` symbols on the
/// passband rotates the gain by `e^{−j2π·fc·d·SPS/SR}`.
pub fn envelope(ch: &Channel, fc: f64) -> Vec<C> {
    let n = ch.iter().map(|(d, _)| *d).max().unwrap_or(0) + 1;
    let mut h = vec![C::new(0.0, 0.0); n];
    for &(d, g) in ch {
        h[d] += g * cpx(1.0, -std::f64::consts::TAU * fc * (d * SPS) as f64 / SR);
    }
    h
}

/// Inter-symbol energy of `h ⊛ w` relative to its largest tap, dB.
pub fn residual_isi_db(h: &[C], w: &[Complex32]) -> f64 {
    let mut c = vec![C::new(0.0, 0.0); w.len() + h.len() - 1];
    for (i, wi) in w.iter().enumerate() {
        for (j, hj) in h.iter().enumerate() {
            c[i + j] += C::new(f64::from(wi.re), f64::from(wi.im)) * hj;
        }
    }
    let p: Vec<f64> = c.iter().map(|v| v.norm_sqr()).collect();
    let main = p.iter().copied().fold(0.0, f64::max);
    10.0 * ((p.iter().sum::<f64>() - main) / main).log10()
}

pub fn params(kind: ConstellationKind, n_ary: u32, fc: f64, rrc: Option<f64>) -> DemodParams {
    DemodParams {
        carrier: fc,
        br: BR,
        n_ary,
        kind,
        rrc,
        pll: PllSpeed::Medium,
        ..DemodParams::default()
    }
}

pub fn with_eq(mut p: DemodParams, taps: u32, mu: f64) -> DemodParams {
    p.eq = EqParams {
        enabled: true,
        taps,
        mu,
        ..EqParams::default()
    };
    p
}

pub fn demod(s: &Signal, p: &DemodParams) -> DemodResult {
    phaseplane::demodulate(s, &Selection::default(), p, &sa_dsp::no_progress)
        .unwrap_or_else(|e| panic!("demodulate: {e:?}"))
}

/// Best alignment of the demodulated decisions with the sent points over `[from, to)` of the
/// stored symbols: `(lag, share of matches)`, lag ∈ −4…4 (stored symbol `k` ↔ sent `k + lag`),
/// over 16 rotations of π/8 (the phase ambiguity of the PLL and the constellations' offsets).
pub fn align(r: &DemodResult, sent: &[C], from: usize, to: usize) -> (i64, f64) {
    let c = &r.constellation;
    let rms_c = (c
        .points()
        .iter()
        .map(|p| f64::from(p.norm_sqr()))
        .sum::<f64>()
        / c.points().len() as f64)
        .sqrt();
    let rms_s = (sent.iter().map(|p| p.norm_sqr()).sum::<f64>() / sent.len() as f64).sqrt();
    let to = to.min(r.symbols.len());
    let mut best = (0i64, -1.0f64);
    for lag in -4i64..=4 {
        for m in 0..16 {
            let rot = cpx(rms_c / rms_s, std::f64::consts::PI / 8.0 * f64::from(m));
            let (mut ok, mut n) = (0usize, 0usize);
            for (k, sym) in r.symbols.iter().enumerate().take(to).skip(from) {
                let j = k as i64 + lag;
                if j < 0 || j as usize >= sent.len() {
                    continue;
                }
                let g = sent[j as usize] * rot;
                let want = c.decide(Complex32::new(g.re as f32, g.im as f32));
                n += 1;
                if u32::from(sym.index) == want {
                    ok += 1;
                }
            }
            if n > 0 {
                let share = ok as f64 / n as f64;
                if share > best.1 {
                    best = (lag, share);
                }
            }
        }
    }
    best
}

/// `(lag, symbol error rate)` over the second half of the stored symbols.
pub fn ser_second_half(r: &DemodResult, sent: &[C]) -> (i64, f64) {
    let n = r.symbols.len();
    let (lag, share) = align(r, sent, n / 2, n.saturating_sub(16));
    (lag, 1.0 - share)
}

pub fn kind_of(c: sa_gen::Constellation) -> (ConstellationKind, u32) {
    match c {
        sa_gen::Constellation::Bpsk => (ConstellationKind::Psk, 2),
        sa_gen::Constellation::Qpsk => (ConstellationKind::Psk, 4),
        sa_gen::Constellation::Psk8 => (ConstellationKind::Psk, 8),
        sa_gen::Constellation::Qam16 => (ConstellationKind::Qam16, 4),
        sa_gen::Constellation::Qam32 => (ConstellationKind::Qam32, 4),
        sa_gen::Constellation::Qam64 => (ConstellationKind::Qam64, 4),
    }
}
