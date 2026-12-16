//! `sa-gen` — synthetic test signals with known parameters (the OCG equivalent).
//!
//! * Tones, Gaussian noise at a given SNR.
//! * [`psk`]: BPSK/QPSK with rectangular pulses (the original M0 generator).
//! * [`shaped`]: BPSK/QPSK/PSK-8/QAM-16 with rectangular, root-raised-cosine (α) or Gaussian
//!   (B·T) pulses; [`shaped_with`] adds explicit symbols (e.g. [`pi4_dqpsk_points`]), OQPSK,
//!   a linear carrier drift (Doppler) and a multipath channel; [`shaped_symbols`] exposes the
//!   random symbols for tests.
//! * [`msk`]: MSK and GMSK (B·T); [`fsk`]: continuous-phase FSK-2/MFSK (shift, levels),
//!   [`fsk_symbols`] its symbols; [`fm_symbols`]: CP-FM with explicit deviations and a shaped
//!   frequency pulse (rectangular, Gaussian B·T, raised cosine), [`c4fm`]: APCO-25-like C4FM.
//!
//! * [`ofdm`]: OFDM with a cyclic prefix (N channels, LU/LG at Fd, per-channel modulation,
//!   pilots, service symbols, frequency offset, any output SR) with presets for the §14
//!   reference signals; [`pseudo_ofdm`]: MT-63-like tones without CP; [`multitone_grid`]:
//!   on/off-keyed tones on an orthogonal grid (parallel multitone, T-25).
//!
//! All generators are deterministic: random content (noise, symbols) comes from a seeded
//! [`Rng`] so tests are reproducible across platforms and crate versions.

pub mod demo;
mod ofdm;
mod progress;
mod rng;
pub mod spec;

use std::f64::consts::{PI, TAU};

use sa_core::{Complex32, Samples};

pub use ofdm::{
    MultitoneGridParams, OfdmModulation, OfdmParams, PseudoOfdmParams, SMOOTH_RAMP, ToneKeying,
    multitone_grid, multitone_grid_pattern, ofdm, ofdm_data, ofdm_with_data, pseudo_ofdm,
};
pub use progress::{Cancelled, Progress, no_progress};
pub use rng::Rng;
pub use spec::{GenError, GenKind, GenSpec, Generated, OfdmPreset, OfdmSpec, PulseKind, generate};

use progress::{Ticker, uncancelled};

/// Real sine `amp * sin(2π f t + phase)` with `n` samples at `sample_rate`.
///
/// The phase of sample `i` is computed directly as `2π·frac(i·f/sr)` in `f64` (not accumulated),
/// so there is no drift and the frequency error is far below 0.001 Hz for any practical length.
pub fn tone(sample_rate: f64, n: usize, freq: f64, amp: f64, phase: f64) -> Samples {
    multitone(sample_rate, n, &[(freq, amp, phase)])
}

/// Sum of real sines; each tone is `(freq_hz, amplitude, phase_rad)`.
pub fn multitone(sample_rate: f64, n: usize, tones: &[(f64, f64, f64)]) -> Samples {
    uncancelled(multitone_impl(sample_rate, n, tones, &Ticker::none()))
}

pub(crate) fn multitone_impl(
    sample_rate: f64,
    n: usize,
    tones: &[(f64, f64, f64)],
    t: &Ticker<'_>,
) -> Result<Samples, Cancelled> {
    Ok((0..n)
        .map(|i| {
            t.tick(i)?;
            Ok(tones
                .iter()
                .map(|&(f, a, p)| a * (cycle_phase(i, f, sample_rate) + p).sin())
                .sum::<f64>() as f32)
        })
        .collect::<Result<Vec<f32>, Cancelled>>()?
        .into())
}

/// Phase `2π·frac(i·f/sr)` of sample `i` of a tone at `f` Hz, in `[0, 2π)` (`(-2π, 0]` for
/// negative `f`). Taking the fractional part first keeps full `f64` precision for long signals.
fn cycle_phase(i: usize, f: f64, sample_rate: f64) -> f64 {
    TAU * (i as f64 * f / sample_rate).fract()
}

/// Index of the symbol that sample `i` belongs to: `floor(i·baud/sr)`.
///
/// Computed from the sample index (not from a rounded time `i/sr`), so integer SR/Br ratios give
/// exact symbol boundaries (e.g. 9600/1200 → a new symbol every 8 samples).
pub fn symbol_index(i: usize, sample_rate: f64, baud: f64) -> u64 {
    (i as f64 * baud / sample_rate).floor() as u64
}

/// Complex exponential `amp * exp(j 2π f t)`; negative `freq` gives a tone below DC.
pub fn complex_tone(sample_rate: f64, n: usize, freq: f64, amp: f64) -> Samples {
    uncancelled(complex_tone_impl(
        sample_rate,
        n,
        freq,
        amp,
        &Ticker::none(),
    ))
}

pub(crate) fn complex_tone_impl(
    sample_rate: f64,
    n: usize,
    freq: f64,
    amp: f64,
    t: &Ticker<'_>,
) -> Result<Samples, Cancelled> {
    Ok((0..n)
        .map(|i| {
            t.tick(i)?;
            let ph = cycle_phase(i, freq, sample_rate);
            Ok(Complex32::new(
                (amp * ph.cos()) as f32,
                (amp * ph.sin()) as f32,
            ))
        })
        .collect::<Result<Vec<_>, Cancelled>>()?
        .into())
}

/// White Gaussian noise with the given RMS. Complex noise has `rms` total
/// (`rms / √2` per component).
pub fn white_noise(n: usize, rms: f64, complex: bool, seed: u64) -> Samples {
    uncancelled(white_noise_impl(n, rms, complex, seed, &Ticker::none()))
}

pub(crate) fn white_noise_impl(
    n: usize,
    rms: f64,
    complex: bool,
    seed: u64,
    t: &Ticker<'_>,
) -> Result<Samples, Cancelled> {
    let mut rng = Rng::new(seed);
    Ok(if complex {
        let s = rms / 2f64.sqrt();
        (0..n)
            .map(|i| {
                t.tick(i)?;
                Ok(Complex32::new(
                    (rng.gaussian() * s) as f32,
                    (rng.gaussian() * s) as f32,
                ))
            })
            .collect::<Result<Vec<_>, Cancelled>>()?
            .into()
    } else {
        (0..n)
            .map(|i| {
                t.tick(i)?;
                Ok((rng.gaussian() * rms) as f32)
            })
            .collect::<Result<Vec<f32>, Cancelled>>()?
            .into()
    })
}

/// Mean power (mean |x|²) of a signal, accumulated in `f64`.
pub fn power(samples: &Samples) -> f64 {
    let n = samples.len().max(1) as f64;
    match samples {
        Samples::Real(s) => s.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / n,
        Samples::Complex(s) => s.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / n,
    }
}

/// Add white Gaussian noise so that signal power / noise power = `snr_db`.
///
/// **SNR definition:** the ratio of the *measured* mean signal power ([`power`] of `samples`)
/// to the noise power over the full band — `[0, sr/2]` for real signals, `[-sr/2, sr/2]` for
/// complex ones. It is **not** Es/N0 or Eb/N0: for a signal occupying bandwidth B the in-band
/// SNR is higher by `10·log10(sr / (2B))` dB (real) or `10·log10(sr / B)` dB (complex).
///
/// The noise is real or complex to match `samples`. A zero-power (silent or empty) signal gets
/// zero noise and is returned unchanged.
pub fn add_awgn(samples: &Samples, snr_db: f64, seed: u64) -> Samples {
    uncancelled(add_awgn_impl(samples, snr_db, seed, &Ticker::none()))
}

pub(crate) fn add_awgn_impl(
    samples: &Samples,
    snr_db: f64,
    seed: u64,
    t: &Ticker<'_>,
) -> Result<Samples, Cancelled> {
    let p = power(samples);
    let rms = (p / 10f64.powf(snr_db / 10.0)).sqrt();
    let noise = white_noise_impl(
        samples.len(),
        rms,
        matches!(samples, Samples::Complex(_)),
        seed,
        t,
    )?;
    Ok(match (samples, &noise) {
        (Samples::Real(s), Samples::Real(n)) => s
            .iter()
            .zip(n.iter())
            .map(|(a, b)| a + b)
            .collect::<Vec<f32>>()
            .into(),
        (Samples::Complex(s), Samples::Complex(n)) => s
            .iter()
            .zip(n.iter())
            .map(|(a, b)| a + b)
            .collect::<Vec<Complex32>>()
            .into(),
        _ => unreachable!("noise kind matches signal kind"),
    })
}

/// PSK modulation order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Psk {
    /// Binary PSK: phases {0, π}.
    Bpsk,
    /// Quadrature PSK: phases {π/4, 3π/4, 5π/4, 7π/4}.
    Qpsk,
}

impl Psk {
    /// Number of constellation points.
    pub fn order(self) -> u32 {
        match self {
            Psk::Bpsk => 2,
            Psk::Qpsk => 4,
        }
    }

    fn phase(self, symbol: u32) -> f64 {
        match self {
            Psk::Bpsk => PI * f64::from(symbol),
            Psk::Qpsk => PI / 4.0 + PI / 2.0 * f64::from(symbol),
        }
    }
}

/// Parameters of a PSK test signal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PskParams {
    /// Modulation.
    pub modulation: Psk,
    /// Sample rate in Hz.
    pub sample_rate: f64,
    /// Carrier frequency in Hz (for complex output: offset from DC, may be negative).
    pub carrier: f64,
    /// Symbol rate Br in Bd (need not divide the sample rate).
    pub baud: f64,
    /// Number of output samples.
    pub len: usize,
    /// Amplitude.
    pub amp: f64,
    /// `true` → complex I/Q output `exp(j(ωt+φ))`; `false` → real `cos(ωt+φ)`.
    pub complex: bool,
    /// Seed for the random symbol sequence.
    pub seed: u64,
}

/// PSK with rectangular pulses and random symbols: symbol `k` occupies
/// `t ∈ [k/baud, (k+1)/baud)`, with symbol timing computed in `f64` (exact fractional Br).
pub fn psk(p: &PskParams) -> Samples {
    uncancelled(psk_impl(p, &Ticker::none()))
}

pub(crate) fn psk_impl(p: &PskParams, t: &Ticker<'_>) -> Result<Samples, Cancelled> {
    let mut rng = Rng::new(p.seed);
    let order = p.modulation.order();
    let mut sym_index = u64::MAX;
    let mut phase = 0.0;
    let mut out_re = Vec::with_capacity(if p.complex { 0 } else { p.len });
    let mut out_c = Vec::with_capacity(if p.complex { p.len } else { 0 });
    for i in 0..p.len {
        t.tick(i)?;
        let k = symbol_index(i, p.sample_rate, p.baud);
        // Draw one symbol per symbol period (also covers periods shorter than a sample).
        while sym_index == u64::MAX || sym_index < k {
            phase = p
                .modulation
                .phase((rng.next_u64() % u64::from(order)) as u32);
            sym_index = sym_index.wrapping_add(1);
        }
        let th = cycle_phase(i, p.carrier, p.sample_rate) + phase;
        if p.complex {
            out_c.push(Complex32::new(
                (p.amp * th.cos()) as f32,
                (p.amp * th.sin()) as f32,
            ));
        } else {
            out_re.push((p.amp * th.cos()) as f32);
        }
    }
    Ok(if p.complex {
        out_c.into()
    } else {
        out_re.into()
    })
}

/// Error function, |error| < 1.2e-7 (Numerical Recipes `erfcc`, Chebyshev fit).
pub fn erf(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t
        * (-z * z - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
            .exp();
    if x >= 0.0 { 1.0 - r } else { r - 1.0 }
}

/// Constellation of a linearly modulated test signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Constellation {
    /// Phases {0, π}.
    Bpsk,
    /// Phases {π/4, 3π/4, 5π/4, 7π/4}.
    Qpsk,
    /// Phases {k·π/4}.
    Psk8,
    /// Square 16-QAM, I and Q in {±1, ±3}/(3√2) (peak magnitude 1).
    Qam16,
    /// Cross 32-QAM: the 6×6 grid {±1, ±3, ±5}² without its corners, scaled to peak
    /// magnitude 1; index in row-major order (Q from −5 up, then I), as PhasePlane's QAM-32.
    Qam32,
    /// Square 64-QAM, I and Q in {±1, …, ±7}/(7√2); index `i + 8q`.
    Qam64,
}

impl Constellation {
    /// Number of points.
    pub fn order(self) -> u32 {
        match self {
            Constellation::Bpsk => 2,
            Constellation::Qpsk => 4,
            Constellation::Psk8 => 8,
            Constellation::Qam16 => 16,
            Constellation::Qam32 => 32,
            Constellation::Qam64 => 64,
        }
    }

    /// Point `symbol` as `(re, im)`.
    pub fn point(self, symbol: u32) -> (f64, f64) {
        let polar = |ph: f64| (ph.cos(), ph.sin());
        match self {
            Constellation::Bpsk => polar(PI * f64::from(symbol % 2)),
            Constellation::Qpsk => polar(PI / 4.0 + PI / 2.0 * f64::from(symbol % 4)),
            Constellation::Psk8 => polar(PI / 4.0 * f64::from(symbol % 8)),
            Constellation::Qam16 => {
                let lv = |b: u32| f64::from(2 * (b % 4)) - 3.0;
                let s = 1.0 / (3.0 * 2f64.sqrt());
                (lv(symbol) * s, lv(symbol / 4) * s)
            }
            Constellation::Qam32 => {
                let lv = |i: u32| f64::from(2 * i) - 5.0;
                let s = 1.0 / 34f64.sqrt();
                let pts: Vec<(f64, f64)> = (0..36)
                    .map(|k| (lv(k % 6), lv(k / 6)))
                    .filter(|(a, b)| !(a.abs() == 5.0 && b.abs() == 5.0))
                    .collect();
                let (a, b) = pts[(symbol % 32) as usize];
                (a * s, b * s)
            }
            Constellation::Qam64 => {
                let lv = |b: u32| f64::from(2 * (b % 8)) - 7.0;
                let s = 1.0 / (7.0 * 2f64.sqrt());
                (lv(symbol) * s, lv(symbol / 8) * s)
            }
        }
    }
}

impl From<Psk> for Constellation {
    fn from(p: Psk) -> Self {
        match p {
            Psk::Bpsk => Constellation::Bpsk,
            Psk::Qpsk => Constellation::Qpsk,
        }
    }
}

/// Symbol pulse shape of [`shaped`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Pulse {
    /// Rectangular, one symbol long (symbol `k` occupies `[k/Br, (k+1)/Br)` exactly).
    #[default]
    Rect,
    /// Root-raised cosine with roll-off `alpha` (0 < α ≤ 1), truncated to `span` symbols.
    Rrc {
        /// Roll-off factor α.
        alpha: f64,
        /// Total length in symbols.
        span: usize,
    },
    /// Rectangular pulse through a Gaussian filter with bandwidth-time product `bt`,
    /// truncated to `span` symbols.
    Gaussian {
        /// B·T.
        bt: f64,
        /// Total length in symbols.
        span: usize,
    },
}

impl Pulse {
    /// Root-raised cosine with roll-off `alpha` over 16 symbols.
    pub fn rrc(alpha: f64) -> Pulse {
        Pulse::Rrc { alpha, span: 16 }
    }

    /// Gaussian-filtered rectangle with B·T = `bt` over 6 symbols.
    pub fn gaussian(bt: f64) -> Pulse {
        Pulse::Gaussian { bt, span: 6 }
    }

    /// Value at `tau` symbol periods from the pulse centre.
    pub fn value(self, tau: f64) -> f64 {
        match self {
            Pulse::Rect => {
                if (-0.5..0.5).contains(&tau) {
                    1.0
                } else {
                    0.0
                }
            }
            Pulse::Rrc { alpha, span } => {
                if tau.abs() > span as f64 / 2.0 {
                    0.0
                } else {
                    rrc(tau, alpha)
                }
            }
            Pulse::Gaussian { bt, span } => {
                if tau.abs() > span as f64 / 2.0 {
                    0.0
                } else {
                    gauss_rect(tau, bt)
                }
            }
        }
    }

    fn half_span(self) -> f64 {
        match self {
            Pulse::Rect => 0.5,
            Pulse::Rrc { span, .. } | Pulse::Gaussian { span, .. } => span as f64 / 2.0,
        }
    }
}

/// Root-raised-cosine impulse response at `t` symbol periods (unit energy per symbol:
/// `∫ p² dt = T`; RRC ⊛ RRC is a raised cosine with zero ISI).
pub fn rrc(t: f64, alpha: f64) -> f64 {
    let a = alpha.clamp(1e-6, 1.0);
    if t.abs() < 1e-12 {
        return 1.0 - a + 4.0 * a / PI;
    }
    let q = 4.0 * a * t;
    if (q.abs() - 1.0).abs() < 1e-9 {
        let x = PI / (4.0 * a);
        return a / 2f64.sqrt() * ((1.0 + 2.0 / PI) * x.sin() + (1.0 - 2.0 / PI) * x.cos());
    }
    ((PI * t * (1.0 - a)).sin() + q * (PI * t * (1.0 + a)).cos()) / (PI * t * (1.0 - q * q))
}

/// σ of the Gaussian filter with bandwidth-time product `bt`, in symbol periods.
fn gauss_sigma(bt: f64) -> f64 {
    2f64.ln().sqrt() / (TAU * bt.max(1e-6))
}

/// One-symbol rectangle convolved with a Gaussian of B·T = `bt` (unit area in symbol units).
pub fn gauss_rect(t: f64, bt: f64) -> f64 {
    let c = gauss_sigma(bt) * 2f64.sqrt();
    0.5 * (erf((t + 0.5) / c) - erf((t - 0.5) / c))
}

/// Integral of [`gauss_rect`] from −∞ to `t` (0 → 1 across the symbol).
fn gauss_rect_integral(t: f64, bt: f64) -> f64 {
    let c = gauss_sigma(bt) * 2f64.sqrt();
    // ∫₀ᵘ erf(v/c) dv = u·erf(u/c) + c/√π·(e^{−u²/c²} − 1)
    let g = |u: f64| u * erf(u / c) + c / PI.sqrt() * ((-(u * u) / (c * c)).exp() - 1.0);
    0.5 * (g(t + 0.5) - g(t - 0.5)) + 0.5
}

/// Parameters of a linearly modulated (PSK/QAM) test signal with pulse shaping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShapedParams {
    /// Constellation.
    pub constellation: Constellation,
    /// Pulse shape.
    pub pulse: Pulse,
    /// Sample rate in Hz.
    pub sample_rate: f64,
    /// Carrier in Hz (complex output: offset from DC).
    pub carrier: f64,
    /// Symbol rate Br in Bd.
    pub baud: f64,
    /// Number of output samples.
    pub len: usize,
    /// Amplitude (a constellation point of magnitude 1 with an unshaped pulse → `amp`).
    pub amp: f64,
    /// Complex I/Q output instead of real.
    pub complex: bool,
    /// Seed of the random symbols.
    pub seed: u64,
}

/// Linear modulation with pulse shaping: `amp · Σ a_k p(t·Br − k − ½)` on the carrier, with
/// random symbols `a_k` from the constellation. Symbol `k` is centred at `(k + ½)/Br`
/// (rectangular pulses: exactly `[k/Br, (k+1)/Br)`, as [`psk`]).
pub fn shaped(p: &ShapedParams) -> Samples {
    uncancelled(shaped_impl(p, &Ticker::none()))
}

fn shaped_impl(p: &ShapedParams, t: &Ticker<'_>) -> Result<Samples, Cancelled> {
    let mut rng = Rng::new(p.seed);
    let order = p.constellation.order();
    let half = p.pulse.half_span();
    let n_sym = ((p.len as f64 * p.baud / p.sample_rate).ceil() as usize) + 2;
    let syms: Vec<(f64, f64)> = (0..n_sym)
        .map(|_| {
            p.constellation
                .point((rng.next_u64() % u64::from(order)) as u32)
        })
        .collect();
    let mut out_re = Vec::with_capacity(if p.complex { 0 } else { p.len });
    let mut out_c = Vec::with_capacity(if p.complex { p.len } else { 0 });
    for i in 0..p.len {
        t.tick(i)?;
        let (bi, bq) = if p.pulse == Pulse::Rect {
            syms[symbol_index(i, p.sample_rate, p.baud) as usize]
        } else {
            let tau = i as f64 * p.baud / p.sample_rate;
            let k0 = (tau - 0.5 - half).ceil().max(0.0) as usize;
            let k1 = ((tau - 0.5 + half).floor().max(-1.0) + 1.0) as usize;
            let (mut a, mut b) = (0.0, 0.0);
            for (k, s) in syms.iter().enumerate().take(k1.min(n_sym)).skip(k0) {
                let w = p.pulse.value(tau - k as f64 - 0.5);
                a += w * s.0;
                b += w * s.1;
            }
            (a, b)
        };
        let th = cycle_phase(i, p.carrier, p.sample_rate);
        let (c, sn) = (th.cos(), th.sin());
        let re = bi * c - bq * sn;
        if p.complex {
            let im = bi * sn + bq * c;
            out_c.push(Complex32::new((p.amp * re) as f32, (p.amp * im) as f32));
        } else {
            out_re.push((p.amp * re) as f32);
        }
    }
    Ok(if p.complex {
        out_c.into()
    } else {
        out_re.into()
    })
}

/// Indices of the random symbols that [`shaped`] (and [`shaped_with`] without explicit
/// symbols) draws for `p`, in time order; `Constellation::point(index)` is the sent point.
/// Symbol `k` is centred at `(k + ½)/Br`. Used by tests to compare demodulated symbols and
/// bits with the source.
pub fn shaped_symbols(p: &ShapedParams) -> Vec<u32> {
    let mut rng = Rng::new(p.seed);
    let order = p.constellation.order();
    (0..shaped_symbol_count(p))
        .map(|_| (rng.next_u64() % u64::from(order)) as u32)
        .collect()
}

/// Number of symbols [`shaped`] draws (covers the signal plus two).
pub fn shaped_symbol_count(p: &ShapedParams) -> usize {
    ((p.len as f64 * p.baud / p.sample_rate).ceil() as usize) + 2
}

/// π/4-DQPSK points: phase `θₖ = θₖ₋₁ + (2m+1)·π/4` with random `m ∈ 0..4` (`θ₋₁ = 0`).
/// Returns the points and the dibit values `m`.
pub fn pi4_dqpsk_points(n: usize, seed: u64) -> (Vec<(f64, f64)>, Vec<u32>) {
    let mut rng = Rng::new(seed);
    let mut th = 0.0f64;
    let mut pts = Vec::with_capacity(n);
    let mut ms = Vec::with_capacity(n);
    for _ in 0..n {
        let m = (rng.next_u64() % 4) as u32;
        th = (th + (2.0 * f64::from(m) + 1.0) * PI / 4.0).rem_euclid(TAU);
        pts.push((th.cos(), th.sin()));
        ms.push(m);
    }
    (pts, ms)
}

/// Impairments and options of [`shaped_with`] (all off by default, which gives exactly
/// [`shaped`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ShapedExtra {
    /// Points to send instead of random ones (`(re, im)`, one per symbol; missing symbols
    /// are 0). See [`shaped_symbol_count`] for the number needed.
    pub symbols: Option<Vec<(f64, f64)>>,
    /// Offset QPSK (OQPSK): the Q component is delayed by half a symbol.
    pub q_offset: bool,
    /// Linear carrier drift in Hz/s (Doppler): the instantaneous carrier is
    /// `carrier + carrier_rate·t`.
    pub carrier_rate: f64,
    /// Multipath channel applied to the complex envelope: `(delay in symbols, (re, im) gain)`
    /// per path, e.g. `[(0, (1, 0)), (1, 0.4·e^{j0.7}), (2, (−0.2, 0))]`. Empty → no channel.
    pub channel: Vec<(f64, (f64, f64))>,
}

/// [`shaped`] with the options of [`ShapedExtra`] (explicit symbols, OQPSK, carrier drift,
/// multipath). With `ShapedExtra::default()` the output is identical to [`shaped`].
pub fn shaped_with(p: &ShapedParams, extra: &ShapedExtra) -> Samples {
    uncancelled(shaped_with_impl(p, extra, &Ticker::none()))
}

pub(crate) fn shaped_with_impl(
    p: &ShapedParams,
    extra: &ShapedExtra,
    t: &Ticker<'_>,
) -> Result<Samples, Cancelled> {
    if extra == &ShapedExtra::default() {
        return shaped_impl(p, t);
    }
    let half = p.pulse.half_span();
    let n_sym = shaped_symbol_count(p);
    let syms: Vec<(f64, f64)> = match &extra.symbols {
        Some(s) => (0..n_sym)
            .map(|k| s.get(k).copied().unwrap_or((0.0, 0.0)))
            .collect(),
        None => shaped_symbols(p)
            .into_iter()
            .map(|i| p.constellation.point(i))
            .collect(),
    };
    let channel: Vec<(f64, (f64, f64))> = if extra.channel.is_empty() {
        vec![(0.0, (1.0, 0.0))]
    } else {
        extra.channel.clone()
    };
    // Sum of the pulses of one component at `tau` symbol periods.
    let train = |tau: f64, q: bool| -> f64 {
        let k0 = (tau - 0.5 - half).ceil().max(0.0) as usize;
        let k1 = ((tau - 0.5 + half).floor().max(-1.0) + 1.0) as usize;
        let mut a = 0.0;
        for (k, s) in syms.iter().enumerate().take(k1.min(n_sym)).skip(k0) {
            let w = p.pulse.value(tau - k as f64 - 0.5);
            a += w * if q { s.1 } else { s.0 };
        }
        a
    };
    let mut out_re = Vec::with_capacity(if p.complex { 0 } else { p.len });
    let mut out_c = Vec::with_capacity(if p.complex { p.len } else { 0 });
    let qd = if extra.q_offset { 0.5 } else { 0.0 };
    for i in 0..p.len {
        t.tick(i)?;
        let tau = i as f64 * p.baud / p.sample_rate;
        let (mut bi, mut bq) = (0.0, 0.0);
        for &(d, (hr, hi)) in &channel {
            let ei = train(tau - d, false);
            let eq = train(tau - d - qd, true);
            bi += hr * ei - hi * eq;
            bq += hr * eq + hi * ei;
        }
        let t = i as f64 / p.sample_rate;
        let th = cycle_phase(i, p.carrier, p.sample_rate)
            + TAU * (0.5 * extra.carrier_rate * t * t).fract();
        let (c, sn) = (th.cos(), th.sin());
        let re = bi * c - bq * sn;
        if p.complex {
            let im = bi * sn + bq * c;
            out_c.push(Complex32::new((p.amp * re) as f32, (p.amp * im) as f32));
        } else {
            out_re.push((p.amp * re) as f32);
        }
    }
    Ok(if p.complex {
        out_c.into()
    } else {
        out_re.into()
    })
}

/// Parameters of a continuous-phase binary signal (MSK / GMSK).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MskParams {
    /// Sample rate in Hz.
    pub sample_rate: f64,
    /// Carrier in Hz (complex output: offset from DC).
    pub carrier: f64,
    /// Symbol rate Br in Bd.
    pub baud: f64,
    /// Number of output samples.
    pub len: usize,
    /// Amplitude.
    pub amp: f64,
    /// Gaussian B·T (`None` → MSK, rectangular frequency pulse).
    pub bt: Option<f64>,
    /// Complex I/Q output instead of real.
    pub complex: bool,
    /// Seed of the random bits.
    pub seed: u64,
}

/// MSK (`bt = None`) or GMSK (`bt = Some(B·T)`): modulation index ½, frequency deviation
/// `±Br/4`, phase `π/2 · Σ a_k q(t·Br − k − ½)` with the exact integral `q` of the frequency
/// pulse (no accumulation error), `a_k ∈ {±1}` random.
pub fn msk(p: &MskParams) -> Samples {
    uncancelled(msk_impl(p, &Ticker::none()))
}

pub(crate) fn msk_impl(p: &MskParams, t: &Ticker<'_>) -> Result<Samples, Cancelled> {
    let mut rng = Rng::new(p.seed);
    let n_sym = ((p.len as f64 * p.baud / p.sample_rate).ceil() as usize) + 2;
    let bits: Vec<f64> = (0..n_sym)
        .map(|_| if rng.next_u64() & 1 == 1 { 1.0 } else { -1.0 })
        .collect();
    // cum[k] = Σ_{j<k} a_j
    let mut cum = vec![0.0f64; n_sym + 1];
    for k in 0..n_sym {
        cum[k + 1] = cum[k] + bits[k];
    }
    let half = match p.bt {
        None => 0.5,
        Some(bt) => (0.5 + 7.0 * gauss_sigma(bt)).ceil(),
    };
    let q = |t: f64| match p.bt {
        None => (t + 0.5).clamp(0.0, 1.0),
        Some(bt) => gauss_rect_integral(t, bt),
    };
    let mut out_re = Vec::with_capacity(if p.complex { 0 } else { p.len });
    let mut out_c = Vec::with_capacity(if p.complex { p.len } else { 0 });
    for i in 0..p.len {
        t.tick(i)?;
        let tau = i as f64 * p.baud / p.sample_rate;
        // Symbols fully in the past contribute a_k each; those in reach contribute a_k·q.
        let k0 = ((tau - 0.5 - half).ceil().max(0.0) as usize).min(n_sym);
        let k1 = (((tau - 0.5 + half).floor() + 1.0).max(0.0) as usize).min(n_sym);
        let mut acc = cum[k0];
        for (k, &a) in bits.iter().enumerate().take(k1).skip(k0) {
            acc += a * q(tau - k as f64 - 0.5);
        }
        // Phase in cycles: ¼·acc (π/2 per symbol), plus the carrier.
        let cycles = (0.25 * acc).fract() + (i as f64 * p.carrier / p.sample_rate).fract();
        let th = TAU * cycles;
        if p.complex {
            out_c.push(Complex32::new(
                (p.amp * th.cos()) as f32,
                (p.amp * th.sin()) as f32,
            ));
        } else {
            out_re.push((p.amp * th.cos()) as f32);
        }
    }
    Ok(if p.complex {
        out_c.into()
    } else {
        out_re.into()
    })
}

/// Parameters of a continuous-phase FSK / MFSK signal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FskParams {
    /// Sample rate in Hz.
    pub sample_rate: f64,
    /// Centre frequency in Hz (complex output: offset from DC).
    pub carrier: f64,
    /// Spacing between adjacent tones ("Shift") in Hz.
    pub shift: f64,
    /// Number of tones M (2 = FSK-2).
    pub levels: u32,
    /// Symbol rate Br in Bd.
    pub baud: f64,
    /// Number of output samples.
    pub len: usize,
    /// Amplitude.
    pub amp: f64,
    /// Complex I/Q output instead of real.
    pub complex: bool,
    /// Seed of the random symbols.
    pub seed: u64,
}

/// Frequency of tone `s` (`0 ≤ s < M`): `carrier + (s − (M−1)/2)·shift`.
pub fn fsk_tone(p: &FskParams, s: u32) -> f64 {
    p.carrier + (f64::from(s) - f64::from(p.levels.max(1) - 1) / 2.0) * p.shift
}

/// Continuous-phase FSK/MFSK with rectangular keying and random symbols: during symbol `k`
/// (exactly `[k/Br, (k+1)/Br)`) the frequency is [`fsk_tone`]; the phase is continuous at
/// symbol boundaries and computed in closed form from the symbol history (no drift).
pub fn fsk(p: &FskParams) -> Samples {
    uncancelled(fsk_impl(p, &Ticker::none()))
}

pub(crate) fn fsk_impl(p: &FskParams, t: &Ticker<'_>) -> Result<Samples, Cancelled> {
    let m = p.levels.max(1);
    let mut rng = Rng::new(p.seed);
    let n_sym = ((p.len as f64 * p.baud / p.sample_rate).ceil() as usize) + 2;
    let dev: Vec<f64> = (0..n_sym)
        .map(|_| (rng.next_u64() % u64::from(m)) as f64 - f64::from(m - 1) / 2.0)
        .collect();
    // cum[k] = Σ_{j<k} d_j (deviation cycles per symbol / shift)
    let mut cum = vec![0.0f64; n_sym + 1];
    for k in 0..n_sym {
        cum[k + 1] = cum[k] + dev[k];
    }
    let mut out_re = Vec::with_capacity(if p.complex { 0 } else { p.len });
    let mut out_c = Vec::with_capacity(if p.complex { p.len } else { 0 });
    for i in 0..p.len {
        t.tick(i)?;
        let k = symbol_index(i, p.sample_rate, p.baud) as usize;
        let into = i as f64 / p.sample_rate - k as f64 / p.baud;
        let dev_cycles = p.shift * (cum[k] / p.baud + dev[k] * into);
        let cycles = dev_cycles.fract() + (i as f64 * p.carrier / p.sample_rate).fract();
        let th = TAU * cycles;
        if p.complex {
            out_c.push(Complex32::new(
                (p.amp * th.cos()) as f32,
                (p.amp * th.sin()) as f32,
            ));
        } else {
            out_re.push((p.amp * th.cos()) as f32);
        }
    }
    Ok(if p.complex {
        out_c.into()
    } else {
        out_re.into()
    })
}

/// Random symbols of [`fsk`] with the same parameters (`0 ≤ s < M`, symbol `k` covers
/// `[k/Br, (k+1)/Br)`); a few more than the signal contains.
pub fn fsk_symbols(p: &FskParams) -> Vec<u32> {
    let m = p.levels.max(1);
    let mut rng = Rng::new(p.seed);
    let n_sym = ((p.len as f64 * p.baud / p.sample_rate).ceil() as usize) + 2;
    (0..n_sym)
        .map(|_| (rng.next_u64() % u64::from(m)) as u32)
        .collect()
}

/// Frequency pulse of [`fm_symbols`] (shape of the instantaneous frequency of one symbol).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum FreqPulse {
    /// Rectangular: the frequency is `dev_k` during `[k/Br, (k+1)/Br)` (CP-FSK / MFSK).
    #[default]
    Rect,
    /// Rectangle through a Gaussian filter of bandwidth-time product `bt` (GFSK / GMSK).
    Gaussian {
        /// B·T.
        bt: f64,
    },
    /// Raised-cosine (Nyquist) pulse with roll-off `alpha`, truncated to ±8 symbols: the
    /// frequency equals `dev_k` exactly at the symbol centre `(k + ½)/Br` (C4FM-like).
    RaisedCosine {
        /// Roll-off α.
        alpha: f64,
    },
}

impl FreqPulse {
    /// Value at `tau` symbol periods from the pulse centre.
    pub fn value(self, tau: f64) -> f64 {
        match self {
            FreqPulse::Rect => {
                if (-0.5..0.5).contains(&tau) {
                    1.0
                } else {
                    0.0
                }
            }
            FreqPulse::Gaussian { bt } => gauss_rect(tau, bt),
            FreqPulse::RaisedCosine { alpha } => raised_cosine(tau, alpha),
        }
    }

    /// Half the support used, in symbols.
    fn half_span(self) -> f64 {
        match self {
            FreqPulse::Rect => 0.5,
            FreqPulse::Gaussian { bt } => (0.5 + 7.0 * gauss_sigma(bt)).ceil(),
            FreqPulse::RaisedCosine { .. } => 8.0,
        }
    }
}

/// Raised-cosine (Nyquist) pulse at `t` symbol periods: 1 at 0, 0 at the other integers.
pub fn raised_cosine(t: f64, alpha: f64) -> f64 {
    let a = alpha.clamp(0.0, 1.0);
    let sinc = if t.abs() < 1e-12 {
        1.0
    } else {
        (PI * t).sin() / (PI * t)
    };
    let d = 1.0 - (2.0 * a * t).powi(2);
    if d.abs() < 1e-9 {
        // Limit at t = ±1/(2α).
        return PI / 4.0 * sinc;
    }
    sinc * (PI * a * t).cos() / d
}

/// Parameters of a continuous-phase FM signal with a shaped frequency pulse ([`fm_symbols`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FmParams {
    /// Sample rate in Hz.
    pub sample_rate: f64,
    /// Centre frequency in Hz (complex output: offset from DC).
    pub carrier: f64,
    /// Symbol rate Br in Bd.
    pub baud: f64,
    /// Number of output samples.
    pub len: usize,
    /// Amplitude.
    pub amp: f64,
    /// Frequency pulse.
    pub pulse: FreqPulse,
    /// Complex I/Q output instead of real.
    pub complex: bool,
}

/// Continuous-phase FM: instantaneous frequency `carrier + Σ_k dev[k]·g(t·Br − k − ½)` (Hz,
/// `g` = [`FreqPulse::value`]); symbols beyond `dev` are 0. The phase is integrated per
/// sample with the midpoint rule in `f64` (exact for rectangular pulses away from symbol
/// boundaries, error ≪ 1e-9 cycles per sample for the smooth pulses).
pub fn fm_symbols(p: &FmParams, dev: &[f64]) -> Samples {
    uncancelled(fm_symbols_impl(p, dev, &Ticker::none()))
}

pub(crate) fn fm_symbols_impl(
    p: &FmParams,
    dev: &[f64],
    t: &Ticker<'_>,
) -> Result<Samples, Cancelled> {
    let half = p.pulse.half_span();
    let freq = |t_sym: f64| -> f64 {
        // Symbols whose centre k + ½ is within `half` of t_sym.
        let k0 = (t_sym - 0.5 - half).floor().max(0.0) as usize;
        let k1 = ((t_sym - 0.5 + half).ceil().max(0.0) as usize + 1).min(dev.len());
        let mut f = 0.0;
        for (k, &d) in dev.iter().enumerate().take(k1).skip(k0) {
            f += d * p.pulse.value(t_sym - k as f64 - 0.5);
        }
        f
    };
    let mut out_re = Vec::with_capacity(if p.complex { 0 } else { p.len });
    let mut out_c = Vec::with_capacity(if p.complex { p.len } else { 0 });
    // Deviation phase in cycles (kept in [0, 1)).
    let mut cyc = 0.0f64;
    for i in 0..p.len {
        t.tick(i)?;
        let cycles = cyc + (i as f64 * p.carrier / p.sample_rate).fract();
        let th = TAU * cycles;
        if p.complex {
            out_c.push(Complex32::new(
                (p.amp * th.cos()) as f32,
                (p.amp * th.sin()) as f32,
            ));
        } else {
            out_re.push((p.amp * th.cos()) as f32);
        }
        let mid = (i as f64 + 0.5) * p.baud / p.sample_rate;
        cyc = (cyc + freq(mid) / p.sample_rate).rem_euclid(1.0);
    }
    Ok(if p.complex {
        out_c.into()
    } else {
        out_re.into()
    })
}

/// APCO-25 C4FM deviation of a dibit (`b1 b0` as 0…3): 01 → +1800 Hz, 00 → +600 Hz,
/// 10 → −600 Hz, 11 → −1800 Hz.
pub fn c4fm_deviation(dibit: u8) -> f64 {
    match dibit & 3 {
        0b01 => 1800.0,
        0b00 => 600.0,
        0b10 => -600.0,
        _ => -1800.0,
    }
}

/// C4FM-like test signal (APCO-25 phase 1): 4800 Bd, random dibits mapped by
/// [`c4fm_deviation`], raised-cosine frequency pulse α = 0.2 (the inverse-sinc shaping of the
/// standard is omitted, so the frequency equals the level exactly at the symbol centres).
/// Returns the signal and the dibits (one per symbol, a few more than the signal contains).
pub fn c4fm(sample_rate: f64, carrier: f64, len: usize, amp: f64, seed: u64) -> (Samples, Vec<u8>) {
    uncancelled(c4fm_impl(
        sample_rate,
        carrier,
        len,
        amp,
        seed,
        false,
        &Ticker::none(),
    ))
}

/// [`c4fm`] with I/Q output when `complex` (the carrier may then be 0 or negative).
pub(crate) fn c4fm_impl(
    sample_rate: f64,
    carrier: f64,
    len: usize,
    amp: f64,
    seed: u64,
    complex: bool,
    t: &Ticker<'_>,
) -> Result<(Samples, Vec<u8>), Cancelled> {
    let baud = 4800.0;
    let mut rng = Rng::new(seed);
    let n_sym = ((len as f64 * baud / sample_rate).ceil() as usize) + 10;
    let dibits: Vec<u8> = (0..n_sym).map(|_| (rng.next_u64() & 3) as u8).collect();
    let dev: Vec<f64> = dibits.iter().map(|&d| c4fm_deviation(d)).collect();
    let p = FmParams {
        sample_rate,
        carrier,
        baud,
        len,
        amp,
        pulse: FreqPulse::RaisedCosine { alpha: 0.2 },
        complex,
    };
    Ok((fm_symbols_impl(&p, &dev, t)?, dibits))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frequency (Hz) of the strongest bin of a direct DFT, searching `[f_lo, f_hi]` in
    /// `step` Hz increments. Real input uses positive frequencies; complex input any sign.
    fn dft_peak(s: &Samples, sr: f64, f_lo: f64, f_hi: f64, step: f64) -> f64 {
        let x: Vec<(f64, f64)> = match s {
            Samples::Real(v) => v.iter().map(|&a| (f64::from(a), 0.0)).collect(),
            Samples::Complex(v) => v
                .iter()
                .map(|c| (f64::from(c.re), f64::from(c.im)))
                .collect(),
        };
        let mut best = (f64::MIN, 0.0);
        let mut f = f_lo;
        while f <= f_hi {
            let w = -TAU * f / sr;
            let (mut re, mut im) = (0.0, 0.0);
            for (n, &(a, b)) in x.iter().enumerate() {
                let (s, c) = (w * n as f64).sin_cos();
                re += a * c - b * s;
                im += a * s + b * c;
            }
            let m = re * re + im * im;
            if m > best.0 {
                best = (m, f);
            }
            f += step;
        }
        best.1
    }

    fn map(s: &Samples, f: impl Fn(Complex32) -> Complex32) -> Samples {
        match s {
            Samples::Real(v) => v
                .iter()
                .map(|&a| f(Complex32::new(a, 0.0)).re)
                .collect::<Vec<f32>>()
                .into(),
            Samples::Complex(v) => v.iter().map(|&c| f(c)).collect::<Vec<_>>().into(),
        }
    }

    #[test]
    fn tone_frequency() {
        let s = tone(8000.0, 2000, 1234.0, 0.5, 0.0);
        assert_eq!(dft_peak(&s, 8000.0, 100.0, 3900.0, 2.0), 1234.0);
        assert!((power(&s) - 0.125).abs() < 1e-3);
    }

    #[test]
    fn multitone_strongest() {
        let s = multitone(8000.0, 2000, &[(500.0, 0.2, 0.0), (1500.0, 0.6, 1.0)]);
        assert_eq!(dft_peak(&s, 8000.0, 100.0, 3900.0, 4.0), 1500.0);
        assert_eq!(dft_peak(&s, 8000.0, 100.0, 1000.0, 4.0), 500.0);
    }

    #[test]
    fn complex_tone_negative() {
        let s = complex_tone(10000.0, 1000, -2500.0, 1.0);
        assert_eq!(dft_peak(&s, 10000.0, -4900.0, 4900.0, 10.0), -2500.0);
    }

    #[test]
    fn noise_is_reproducible_and_scaled() {
        let a = white_noise(20000, 0.3, false, 7);
        assert_eq!(a, white_noise(20000, 0.3, false, 7));
        assert_ne!(a, white_noise(20000, 0.3, false, 8));
        assert!((power(&a).sqrt() - 0.3).abs() < 0.01);
        let c = white_noise(20000, 0.3, true, 7);
        assert!((power(&c).sqrt() - 0.3).abs() < 0.01);
    }

    #[test]
    fn awgn_snr() {
        let clean = tone(8000.0, 40000, 1000.0, 1.0, 0.0);
        for snr in [0.0, 10.0, 20.0] {
            let noisy = add_awgn(&clean, snr, 1);
            let (Samples::Real(a), Samples::Real(b)) = (&clean, &noisy) else {
                panic!()
            };
            let noise: Samples = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| y - x)
                .collect::<Vec<f32>>()
                .into();
            let measured = 10.0 * (power(&clean) / power(&noise)).log10();
            assert!(
                (measured - snr).abs() < 0.2,
                "snr {snr}: measured {measured}"
            );
        }
    }

    #[test]
    fn bpsk_carrier_via_squaring() {
        // BPSK²: phase 2φ ∈ {0, 2π} → a clean line at 2·fc.
        let p = PskParams {
            modulation: Psk::Bpsk,
            sample_rate: 8000.0,
            carrier: 1800.0,
            baud: 300.0,
            len: 2000,
            amp: 1.0,
            complex: false,
            seed: 3,
        };
        let s = psk(&p);
        assert_eq!(s.len(), 2000);
        let sq = map(&s, |c| c * c);
        assert_eq!(dft_peak(&sq, 8000.0, 2000.0, 3990.0, 4.0), 3600.0);
        // Coherent demodulation per symbol: both phases must occur.
        let v = s.as_real().unwrap();
        let spb = 8000.0 / 300.0;
        let signs: std::collections::BTreeSet<bool> = (0..70)
            .map(|k| {
                let (a, b) = (
                    (k as f64 * spb).ceil() as usize,
                    ((k + 1) as f64 * spb) as usize,
                );
                (a..b)
                    .map(|i| f64::from(v[i]) * (TAU * 1800.0 * i as f64 / 8000.0).cos())
                    .sum::<f64>()
                    > 0.0
            })
            .collect();
        assert_eq!(signs.len(), 2);
    }

    #[test]
    fn qpsk_carrier_via_fourth_power() {
        let p = PskParams {
            modulation: Psk::Qpsk,
            sample_rate: 9600.0,
            carrier: 1000.0,
            baud: 1200.0,
            len: 1920,
            amp: 1.0,
            complex: true,
            seed: 11,
        };
        let s = psk(&p);
        let q4 = map(&s, |c| c * c * c * c);
        assert_eq!(dft_peak(&q4, 9600.0, -4795.0, 4795.0, 5.0), 4000.0);
        // Without the 4th power the spectrum has no line at fc·4 and symbols vary:
        let v = s.as_complex().unwrap();
        let distinct: std::collections::BTreeSet<i32> = (0..v.len())
            .step_by(8)
            .map(|i| {
                let t = i as f64 / 9600.0;
                let base = Complex32::from_polar(1.0, (-TAU * 1000.0 * t) as f32);
                ((v[i] * base).arg().to_degrees().round() as i32).rem_euclid(360)
            })
            .collect();
        assert_eq!(distinct, [45, 135, 225, 315].into_iter().collect());
    }

    #[test]
    fn symbol_rate_equal_to_sample_rate() {
        // Br == SR: every sample is its own symbol, so roughly half the samples flip phase.
        let p = PskParams {
            modulation: Psk::Bpsk,
            sample_rate: 1000.0,
            carrier: 0.0,
            baud: 1000.0,
            len: 1000,
            amp: 1.0,
            complex: false,
            seed: 5,
        };
        let s = psk(&p);
        let v = s.as_real().unwrap();
        let flips = v.windows(2).filter(|w| w[0] != w[1]).count();
        assert!(flips > 400 && flips < 600, "{flips}");
    }

    #[test]
    fn symbol_starts_integer_ratio() {
        // 9600 / 1200: a new symbol exactly every 8 samples (t = i/sr rounding used to give
        // e.g. symbol 54 instead of 55 at i = 440).
        for i in 0..200_000usize {
            assert_eq!(symbol_index(i, 9600.0, 1200.0), (i / 8) as u64, "i = {i}");
        }
    }

    #[test]
    fn symbol_starts_fractional_ratio() {
        // 8000 / 1234.5 = 16000 / 2469: exact rational reference floor(i·2469 / 16000).
        for i in 0..200_000usize {
            let reference = (i as u64 * 2469) / 16000;
            assert_eq!(symbol_index(i, 8000.0, 1234.5), reference, "i = {i}");
        }
    }

    #[test]
    fn psk_symbols_are_constant_within_reference_periods() {
        // Baseband BPSK (carrier 0): the value may only change where the exact reference
        // symbol index changes.
        for (sr, baud, num, den) in [(9600.0, 1200.0, 1u64, 8u64), (8000.0, 1234.5, 2469, 16000)] {
            let s = psk(&PskParams {
                modulation: Psk::Bpsk,
                sample_rate: sr,
                carrier: 0.0,
                baud,
                len: 50_000,
                amp: 1.0,
                complex: false,
                seed: 9,
            });
            let v = s.as_real().unwrap();
            let mut changes = 0;
            for i in 1..v.len() {
                let same_symbol = (i as u64 * num) / den == ((i - 1) as u64 * num) / den;
                if v[i] != v[i - 1] {
                    assert!(
                        !same_symbol,
                        "change inside a symbol at i = {i} ({sr}/{baud})"
                    );
                    changes += 1;
                }
            }
            assert!(changes > 100, "symbols vary");
        }
    }

    #[test]
    fn awgn_zero_power_signal_unchanged() {
        let z: Samples = vec![0.0f32; 100].into();
        assert_eq!(add_awgn(&z, 10.0, 1), z);
    }

    /// Instantaneous frequency (Hz) between complex samples `i−1` and `i`.
    fn inst_freq(v: &[Complex32], i: usize, sr: f64) -> f64 {
        let d = v[i] * v[i - 1].conj();
        f64::from(d.im).atan2(f64::from(d.re)) * sr / TAU
    }

    /// Power of a direct DFT at `f` Hz.
    fn dft_pow(v: &[Complex32], sr: f64, f: f64) -> f64 {
        let w = -TAU * f / sr;
        let (mut re, mut im) = (0.0, 0.0);
        for (n, c) in v.iter().enumerate() {
            let (s, co) = (w * n as f64).sin_cos();
            re += f64::from(c.re) * co - f64::from(c.im) * s;
            im += f64::from(c.re) * s + f64::from(c.im) * co;
        }
        re * re + im * im
    }

    #[test]
    fn erf_values() {
        assert!(erf(0.0).abs() < 1e-7);
        assert!((erf(1.0) - 0.842_700_792_9).abs() < 2e-7);
        assert!((erf(-0.5) + 0.520_499_877_8).abs() < 2e-7);
        assert!((erf(4.0) - 1.0).abs() < 1e-7);
    }

    #[test]
    fn rrc_squared_has_no_isi() {
        // ∫ p(t) p(t − n) dt = δ_n for a root-raised cosine (truncated at ±8 symbols).
        for alpha in [0.2, 0.35, 0.5] {
            let step = 1.0 / 256.0;
            for n in 0..4 {
                let mut acc = 0.0;
                let mut t = -12.0;
                while t < 12.0 {
                    acc += rrc(t, alpha) * rrc(t - n as f64, alpha) * step;
                    t += step;
                }
                let want = if n == 0 { 1.0 } else { 0.0 };
                assert!((acc - want).abs() < 2e-3, "α {alpha} lag {n}: {acc}");
            }
        }
        // Special points are continuous.
        let a = 0.25;
        let x = 1.0 / (4.0 * a);
        assert!((rrc(x, a) - rrc(x + 1e-6, a)).abs() < 1e-4);
        assert!((rrc(0.0, a) - rrc(1e-7, a)).abs() < 1e-6);
    }

    #[test]
    fn gaussian_pulse_area_and_integral() {
        for bt in [0.25, 0.3, 0.5, 1.0] {
            let step = 1.0 / 512.0;
            let mut area = 0.0;
            let mut t = -6.0;
            while t < 6.0 {
                area += gauss_rect(t, bt) * step;
                t += step;
            }
            assert!((area - 1.0).abs() < 1e-4, "bt {bt}: {area}");
            assert!(gauss_rect_integral(-6.0, bt).abs() < 1e-6);
            assert!((gauss_rect_integral(6.0, bt) - 1.0).abs() < 1e-6);
            assert!((gauss_rect_integral(0.0, bt) - 0.5).abs() < 1e-6);
            let h = 1e-4;
            for t in [-1.0, -0.3, 0.2, 0.9] {
                let d =
                    (gauss_rect_integral(t + h, bt) - gauss_rect_integral(t - h, bt)) / (2.0 * h);
                assert!((d - gauss_rect(t, bt)).abs() < 1e-4, "bt {bt} t {t}");
            }
        }
    }

    fn base(c: Constellation, pulse: Pulse) -> ShapedParams {
        ShapedParams {
            constellation: c,
            pulse,
            sample_rate: 8000.0,
            carrier: 0.0,
            baud: 500.0,
            len: 8192,
            amp: 1.0,
            complex: true,
            seed: 7,
        }
    }

    #[test]
    fn qam16_points_at_symbol_centres() {
        let s = shaped(&base(Constellation::Qam16, Pulse::Rect));
        let v = s.as_complex().unwrap();
        let k = 3.0 * 2f64.sqrt();
        let pts: std::collections::BTreeSet<(i32, i32)> = (0..v.len() / 16)
            .map(|j| {
                let c = v[j * 16 + 8];
                (
                    (f64::from(c.re) * k).round() as i32,
                    (f64::from(c.im) * k).round() as i32,
                )
            })
            .collect();
        assert_eq!(pts.len(), 16);
        assert!(
            pts.iter()
                .all(|&(a, b)| [-3, -1, 1, 3].contains(&a) && [-3, -1, 1, 3].contains(&b))
        );
        assert_eq!(Constellation::from(Psk::Qpsk), Constellation::Qpsk);
        assert_eq!(Constellation::Psk8.order(), 8);
    }

    #[test]
    fn rrc_shaping_limits_the_band() {
        // Br 500, α 0.35: occupied band ±337.5 Hz. Rectangular pulses leak far outside.
        let alpha = 0.35;
        let edge = (1.0 + alpha) * 500.0 / 2.0;
        let ratio = |pulse: Pulse| {
            let s = shaped(&base(Constellation::Qpsk, pulse));
            let v = s.as_complex().unwrap();
            let inside: f64 = (-6..=6).map(|k| dft_pow(v, 8000.0, k as f64 * 50.0)).sum();
            let outside: f64 = (0..20)
                .map(|k| dft_pow(v, 8000.0, edge * 1.3 + k as f64 * 97.0))
                .sum();
            10.0 * (outside / inside).log10()
        };
        let r_rrc = ratio(Pulse::rrc(alpha));
        let r_rect = ratio(Pulse::Rect);
        assert!(r_rrc < -40.0, "rrc {r_rrc}");
        assert!(r_rect > -25.0, "rect {r_rect}");
        // Gaussian pulses are also narrower than rectangular ones.
        assert!(ratio(Pulse::gaussian(0.5)) < r_rect - 10.0);
    }

    fn msk_p(bt: Option<f64>) -> MskParams {
        MskParams {
            sample_rate: 8000.0,
            carrier: 0.0,
            baud: 1000.0,
            len: 16_000,
            amp: 1.0,
            bt,
            complex: true,
            seed: 3,
        }
    }

    #[test]
    fn msk_phase_steps_by_quarter_cycle() {
        let s = msk(&msk_p(None));
        let v = s.as_complex().unwrap();
        // 8 samples per bit: the phase changes by exactly ±π/2 per bit with constant slope.
        for k in 1..1000 {
            let mut d = 0.0;
            for i in k * 8 + 1..=(k + 1) * 8 {
                d += inst_freq(v, i, 8000.0);
            }
            let dphi = d / 8000.0 * TAU;
            assert!((dphi.abs() - PI / 2.0).abs() < 1e-5, "bit {k}: {dphi}");
        }
        // MSK² has lines at ±Br/2.
        let sq = map(&s, |c| c * c);
        let f = dft_peak(&sq, 8000.0, 100.0, 3000.0, 10.0);
        assert_eq!(f, 500.0);
    }

    #[test]
    fn gmsk_is_continuous_and_narrower() {
        let g = msk(&msk_p(Some(0.3)));
        let v = g.as_complex().unwrap();
        let max_f = (1..v.len())
            .map(|i| inst_freq(v, i, 8000.0).abs())
            .fold(0.0, f64::max);
        assert!(max_f <= 250.0 + 1e-3, "{max_f}");
        assert!(max_f > 200.0);
        let m = msk(&msk_p(None));
        let out = |s: &Samples| {
            // Hann-windowed so that window leakage does not mask the far-out spectrum.
            let v: Vec<Complex32> = s.as_complex().unwrap()[..4000]
                .iter()
                .enumerate()
                .map(|(i, c)| c * (0.5 - 0.5 * (TAU * i as f64 / 4000.0).cos()) as f32)
                .collect();
            let total: f64 = (-20..=20)
                .map(|k| dft_pow(&v, 8000.0, k as f64 * 50.0))
                .sum();
            let far: f64 = (0..10)
                .map(|k| dft_pow(&v, 8000.0, 1200.0 + k as f64 * 100.0))
                .sum();
            far / total
        };
        assert!(out(&g) < out(&m) / 100.0);
        // Real output is the real part of the complex one.
        let mut p = msk_p(Some(0.3));
        p.complex = false;
        let r = msk(&p);
        assert!((r.as_real().unwrap()[100] - v[100].re).abs() < 1e-6);
    }

    #[test]
    fn mfsk_tones_and_continuity() {
        let p = FskParams {
            sample_rate: 8000.0,
            carrier: 1500.0,
            shift: 200.0,
            levels: 4,
            baud: 100.0,
            len: 40_000,
            amp: 0.5,
            complex: true,
            seed: 5,
        };
        let s = fsk(&p);
        let v = s.as_complex().unwrap();
        let mut seen = std::collections::BTreeSet::new();
        for k in 0..(v.len() / 80) {
            let f = inst_freq(v, k * 80 + 40, 8000.0);
            let s = ((f - fsk_tone(&p, 0)) / 200.0).round();
            assert!((f - fsk_tone(&p, s as u32)).abs() < 1e-3, "{f}");
            seen.insert(s as i32);
        }
        assert_eq!(seen.into_iter().collect::<Vec<_>>(), vec![0, 1, 2, 3]);
        assert_eq!(fsk_tone(&p, 0), 1200.0);
        assert_eq!(fsk_tone(&p, 3), 1800.0);
        // Continuous phase: no jumps larger than the highest tone's step.
        let max_step = TAU * 1800.0 / 8000.0 * 0.5 * 1.0001;
        for i in 1..v.len() {
            let d = f64::from((v[i] - v[i - 1]).norm());
            assert!(d <= max_step, "jump at {i}: {d}");
        }
    }

    fn qpsk_params(len: usize) -> ShapedParams {
        ShapedParams {
            constellation: Constellation::Qpsk,
            pulse: Pulse::rrc(0.35),
            sample_rate: 8000.0,
            carrier: 1000.0,
            baud: 1000.0,
            len,
            amp: 0.5,
            complex: true,
            seed: 9,
        }
    }

    #[test]
    fn shaped_with_default_is_shaped_and_symbols_match() {
        let p = qpsk_params(4000);
        assert_eq!(shaped_with(&p, &ShapedExtra::default()), shaped(&p));
        let idx = shaped_symbols(&p);
        assert_eq!(idx.len(), shaped_symbol_count(&p));
        // Explicit symbols equal to the random ones give the same signal (other path).
        let pts: Vec<(f64, f64)> = idx.iter().map(|&i| p.constellation.point(i)).collect();
        let extra = ShapedExtra {
            symbols: Some(pts),
            carrier_rate: 1e-30,
            ..ShapedExtra::default()
        };
        let a = shaped(&p);
        let b = shaped_with(&p, &extra);
        let (a, b) = (a.as_complex().unwrap(), b.as_complex().unwrap());
        let err = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).norm())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-5, "{err}");
    }

    #[test]
    fn multipath_and_offset_and_doppler() {
        let mut p = qpsk_params(8000);
        p.carrier = 0.0;
        p.pulse = Pulse::Rect;
        // A single path delayed by exactly one symbol shifts the envelope by 8 samples.
        let d = ShapedExtra {
            channel: vec![(1.0, (0.0, 1.0))],
            ..ShapedExtra::default()
        };
        let a = shaped(&p);
        let b = shaped_with(&p, &d);
        let (a, b) = (a.as_complex().unwrap(), b.as_complex().unwrap());
        for i in 100..7000 {
            let want = a[i - 8] * Complex32::new(0.0, 1.0);
            assert!((b[i] - want).norm() < 1e-5, "{i}");
        }
        // OQPSK: Q changes half a symbol after I.
        let o = shaped_with(
            &p,
            &ShapedExtra {
                q_offset: true,
                ..ShapedExtra::default()
            },
        );
        let o = o.as_complex().unwrap();
        for i in 100..7000 {
            assert!((o[i].re - a[i].re).abs() < 1e-6);
            assert!((o[i].im - a[i - 4].im).abs() < 1e-6, "{i}");
        }
        // Doppler: instantaneous frequency rises by carrier_rate·t.
        let mut q = p;
        q.constellation = Constellation::Bpsk;
        q.len = 80_000;
        let tone_like: Vec<(f64, f64)> = vec![(1.0, 0.0); 20_000];
        let dd = shaped_with(
            &q,
            &ShapedExtra {
                symbols: Some(tone_like),
                carrier_rate: 5.0,
                ..ShapedExtra::default()
            },
        );
        let z = dd.as_complex().unwrap();
        let f = |i: usize| f64::from((z[i + 1] * z[i].conj()).arg()) * 8000.0 / TAU;
        assert!((f(8000) - 5.0).abs() < 0.05, "{}", f(8000));
        assert!((f(72_000) - 45.0).abs() < 0.05, "{}", f(72_000));
    }

    #[test]
    fn pi4_dqpsk_steps() {
        let (pts, ms) = pi4_dqpsk_points(100, 3);
        let mut prev = 0.0f64;
        for (p, m) in pts.iter().zip(&ms) {
            let th = p.1.atan2(p.0);
            let d = (th - prev).rem_euclid(TAU);
            assert!((d - (2.0 * f64::from(*m) + 1.0) * PI / 4.0).abs() < 1e-9);
            prev = th;
        }
    }

    #[test]
    fn fm_symbols_levels_and_symbols() {
        // Rectangular pulse with explicit symbols equals fsk() with the same symbols.
        let p = FskParams {
            sample_rate: 8000.0,
            carrier: 1500.0,
            shift: 200.0,
            levels: 4,
            baud: 100.0,
            len: 8000,
            amp: 0.5,
            complex: true,
            seed: 5,
        };
        let syms = fsk_symbols(&p);
        let dev: Vec<f64> = syms.iter().map(|&s| fsk_tone(&p, s) - p.carrier).collect();
        let a = fsk(&p);
        let b = fm_symbols(
            &FmParams {
                sample_rate: p.sample_rate,
                carrier: p.carrier,
                baud: p.baud,
                len: p.len,
                amp: p.amp,
                pulse: FreqPulse::Rect,
                complex: true,
            },
            &dev,
        );
        let (a, b) = (a.as_complex().unwrap(), b.as_complex().unwrap());
        for k in 0..70 {
            let i = k * 80 + 40;
            assert!((inst_freq(a, i, 8000.0) - inst_freq(b, i, 8000.0)).abs() < 1e-3);
        }
        // C4FM: the frequency at the symbol centres equals the level.
        let (c, dibits) = c4fm(48_000.0, 0.0, 48_000, 0.5, 3);
        assert_eq!(c.len(), 48_000);
        let mut cp = FmParams {
            sample_rate: 48_000.0,
            carrier: 0.0,
            baud: 4800.0,
            len: 48_000,
            amp: 0.5,
            pulse: FreqPulse::RaisedCosine { alpha: 0.2 },
            complex: true,
        };
        let dev: Vec<f64> = dibits.iter().map(|&d| c4fm_deviation(d)).collect();
        let z = fm_symbols(&cp, &dev);
        let z = z.as_complex().unwrap();
        for (k, &want) in dev.iter().enumerate().take(400).skip(20) {
            // Centre of symbol k at sample 10k + 5 (10 samples per symbol): mean of the
            // phase steps just before and after it.
            let i = k * 10 + 5;
            let f = 0.5 * (inst_freq(z, i, 48_000.0) + inst_freq(z, i + 1, 48_000.0));
            assert!((f - want).abs() < 20.0, "symbol {k}: {f} vs {want}");
        }
        // `sa gen c4fm --complex` is I/Q: the same frequency path as above, both signs.
        let (zc, _) = uncancelled(c4fm_impl(
            48_000.0,
            0.0,
            48_000,
            0.5,
            3,
            true,
            &Ticker::none(),
        ));
        assert_eq!(zc.as_complex().unwrap(), z);
        cp.complex = false;
        assert_eq!(fm_symbols(&cp, &dev), c);
        cp.complex = true;
        assert!((raised_cosine(0.0, 0.2) - 1.0).abs() < 1e-12);
        assert!(raised_cosine(1.0, 0.2).abs() < 1e-12);
        assert!((raised_cosine(2.5, 0.2) - raised_cosine(2.5 + 1e-7, 0.2)).abs() < 1e-5);
        // Gaussian pulse: GMSK-like with h = 0.5 has a peak deviation ≤ Br/4.
        cp.pulse = FreqPulse::Gaussian { bt: 0.3 };
        let dev: Vec<f64> = (0..600)
            .map(|k| if k % 3 == 0 { 1200.0 } else { -1200.0 })
            .collect();
        let g = fm_symbols(&cp, &dev);
        let g = g.as_complex().unwrap();
        let mx = (1..g.len())
            .map(|i| inst_freq(g, i, 48_000.0).abs())
            .fold(0.0, f64::max);
        assert!(mx <= 1200.0 + 1.0 && mx > 900.0, "{mx}");
    }
}
