//! OFDM test signals (GEN-1, OFDM part) and a pseudo-OFDM (MT-63-like, no cyclic prefix)
//! generator for the OFDM module (M6).
//!
//! # OFDM with a cyclic prefix
//! The modem works at the formation rate `Fd`: every OFDM symbol is `LS = LU + LG` samples,
//! the IFFT of size `LU` (subcarrier spacing `Shift = Fd/LU`) preceded by its last `LG`
//! samples (the cyclic prefix, CP). The symbol rate is `Br = Fd/LS`, `K = LG/LU`.
//!
//! [`ofdm`] evaluates that signal **in continuous time** at any output rate `sr`: sample `n`
//! sits at `u = n·Fd/sr` formation samples, in symbol `k = ⌊u/LS⌋` at position
//! `m = u − k·LS − LG ∈ [−LG, LU)` of the useful part, and its value is
//! `Σ_c X[k][c]·e^{j2π·b_c·m/LU}` (`b_c` the FFT bin of channel `c`). The CP is therefore an
//! exact copy for `m < 0`. At `sr = Fd` this is exactly the IFFT modem's output; at other
//! rates it is the ideal (rectangular-symbol) analog signal sampled at `sr`, which is the
//! situation of a real record whose SR differs from Fd (the transitions between symbols are
//! not band-limited, so a small part of their energy aliases — like a modem without output
//! filtering). A frequency offset is applied on top as `e^{j2π·offset·n/sr}` (absolute time,
//! like a receiver LO error). Real output is the real part.
//!
//! Per-channel modulation ([`OfdmModulation`]): BPSK, QPSK, 8-PSK, 16-QAM (absolute) or
//! DBPSK, DQPSK, π/4-DQPSK (differential per channel, the phase of every channel starting
//! at 0). Pilots are channels carrying the constant value `pilot_boost·(1 + 0j)` in every
//! symbol; `sync_every = N` makes every N-th symbol (k ≡ 0 mod N) a known pattern on all
//! data channels (a fixed random QPSK point per channel) — a service symbol for the
//! Each / Start+ display (O-32). Scattered pilots ([`OfdmParams::scattered`]) carry
//! `scattered_boost·(1 + 0j)` on interleaved sets of channels, one set per symbol of a cycle.
//! A burst ([`OfdmBurst`]) adds an HF-modem preamble (tone, single-carrier BPSK, even- and
//! odd-only symbols) and an odd-only tail; `echoes` add a static multipath channel and
//! `wander` a sinusoidal drift of the offset (both before the real part is taken).
//!
//! The presets reproduce the reference signals of REQUIREMENTS §14 synthetically:
//! [`OfdmParams::windrm`], [`OfdmParams::mil39`], [`OfdmParams::cis12`], [`OfdmParams::drm`],
//! [`OfdmParams::test2`]; [`OfdmParams::hf_modem_like`] is an HF modem with fixed and scattered
//! pilots and a preamble.
//!
//! # Pseudo-OFDM
//! [`pseudo_ofdm`]: `N` tones with spacing `dF`, each DBPSK keyed at `Br` with a half-sine
//! envelope per symbol (all tones keyed synchronously, no cyclic prefix), like MT-63.
//!
//! # Parallel multitone (T-25)
//! [`multitone_grid`]: the on/off-keyed relative of pseudo-OFDM — `N` continuous-phase tones
//! on the orthogonal grid `f0 + c/T` (spacing exactly `Br = 1/T`), `K` of them on in every
//! symbol (a fixed `K`, or random in a range), rectangular or smoothed keying and a frequency
//! offset; [`multitone_grid_pattern`] is the activation truth for tests.

use std::f64::consts::{PI, TAU};

use num_complex::Complex64;
use sa_core::{Complex32, Samples};

use crate::progress::{Cancelled, Ticker, uncancelled};
use crate::{Constellation, Rng};

/// Modulation of the data channels of [`ofdm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OfdmModulation {
    /// BPSK (absolute).
    Bpsk,
    /// QPSK (absolute), points at π/4 + k·π/2.
    Qpsk,
    /// 8-PSK (absolute).
    Psk8,
    /// Square 16-QAM, unit mean power.
    Qam16,
    /// Differential BPSK: phase steps {0, π}.
    Dbpsk,
    /// Differential QPSK: phase steps {0, π/2, π, 3π/2}.
    Dqpsk,
    /// π/4-DQPSK: phase steps {±π/4, ±3π/4}.
    Pi4Dqpsk,
}

impl OfdmModulation {
    /// Parse a name (`bpsk`, `qpsk`, `psk8`, `qam16`, `dbpsk`, `dqpsk`, `pi4dqpsk`).
    pub fn parse(s: &str) -> Option<OfdmModulation> {
        Some(
            match s
                .trim()
                .to_ascii_lowercase()
                .replace(['-', '_', '/'], "")
                .as_str()
            {
                "bpsk" => OfdmModulation::Bpsk,
                "qpsk" => OfdmModulation::Qpsk,
                "psk8" | "8psk" => OfdmModulation::Psk8,
                "qam16" | "16qam" => OfdmModulation::Qam16,
                "dbpsk" | "dpsk" => OfdmModulation::Dbpsk,
                "dqpsk" => OfdmModulation::Dqpsk,
                "pi4dqpsk" | "π4dqpsk" => OfdmModulation::Pi4Dqpsk,
                _ => return None,
            },
        )
    }

    /// All modulations (UI order).
    pub const ALL: [OfdmModulation; 7] = [
        OfdmModulation::Bpsk,
        OfdmModulation::Qpsk,
        OfdmModulation::Psk8,
        OfdmModulation::Qam16,
        OfdmModulation::Dbpsk,
        OfdmModulation::Dqpsk,
        OfdmModulation::Pi4Dqpsk,
    ];

    /// CLI name (accepted by [`OfdmModulation::parse`]).
    pub fn name(self) -> &'static str {
        match self {
            OfdmModulation::Bpsk => "bpsk",
            OfdmModulation::Qpsk => "qpsk",
            OfdmModulation::Psk8 => "psk8",
            OfdmModulation::Qam16 => "qam16",
            OfdmModulation::Dbpsk => "dbpsk",
            OfdmModulation::Dqpsk => "dqpsk",
            OfdmModulation::Pi4Dqpsk => "pi4dqpsk",
        }
    }

    /// UI label.
    pub fn label(self) -> &'static str {
        match self {
            OfdmModulation::Bpsk => "BPSK",
            OfdmModulation::Qpsk => "QPSK",
            OfdmModulation::Psk8 => "8-PSK",
            OfdmModulation::Qam16 => "QAM-16",
            OfdmModulation::Dbpsk => "DBPSK",
            OfdmModulation::Dqpsk => "DQPSK",
            OfdmModulation::Pi4Dqpsk => "π/4-DQPSK",
        }
    }

    /// Differential modulation.
    pub fn is_differential(self) -> bool {
        matches!(
            self,
            OfdmModulation::Dbpsk | OfdmModulation::Dqpsk | OfdmModulation::Pi4Dqpsk
        )
    }
}

/// Parameters of [`ofdm`]. See the module docs for the signal model.
#[derive(Debug, Clone, PartialEq)]
pub struct OfdmParams {
    /// Formation rate Fd (Hz): the modem's sample rate.
    pub fd: f64,
    /// Useful symbol length LU (IFFT size), samples at Fd.
    pub lu: usize,
    /// Guard interval (cyclic prefix) LG, samples at Fd.
    pub lg: usize,
    /// Number of channels.
    pub channels: usize,
    /// FFT bin of channel 0 (frequency `first_bin·Shift`; negative bins for complex output).
    pub first_bin: i64,
    /// Data modulation.
    pub modulation: OfdmModulation,
    /// Channels (0-based) carrying a constant pilot.
    pub pilots: Vec<usize>,
    /// Amplitude of the pilots relative to the data channels.
    pub pilot_boost: f64,
    /// Rotation per symbol of the fixed pilots' own value, rad (0: constant; a pilot with a
    /// phase drift of its own, for tests of a disagreeing pilot).
    pub pilot_rotation: f64,
    /// Every N-th symbol is a known service symbol on the data channels (0 = none).
    pub sync_every: usize,
    /// Frequency offset of the whole signal, Hz.
    pub offset_hz: f64,
    /// Output sample rate, Hz (may differ from `fd`, fractional).
    pub sample_rate: f64,
    /// Number of OFDM symbols.
    pub symbols: usize,
    /// RMS of the output.
    pub amp: f64,
    /// Complex (I/Q) output instead of real.
    pub complex: bool,
    /// Seed of the data.
    pub seed: u64,
    /// Scattered pilots: channels (0-based) each carrying the pilot `scattered_boost·(1 + 0j)`
    /// in every `scattered_cycle`-th symbol, entry `i` of the list in the symbols
    /// `k ≡ i (mod scattered_cycle)` (interleaved sets, as in HF modems with a pilot cycle of
    /// 3 symbols); data in the other symbols. Empty: none.
    pub scattered: Vec<usize>,
    /// Cycle of the scattered pilots, symbols (≥ 1).
    pub scattered_cycle: usize,
    /// Amplitude of the scattered pilots relative to the data.
    pub scattered_boost: f64,
    /// Burst structure (preamble and tail symbols), `None`: every symbol carries data.
    pub burst: Option<OfdmBurst>,
    /// Multipath: echoes `(delay s, gain re, gain im)` added to the direct path (gain 1),
    /// applied before the frequency offset (delays rounded to the output sample).
    pub echoes: Vec<(f64, f64, f64)>,
    /// Sinusoidal wander of the frequency offset `(amplitude Hz, period s)`: the offset at time
    /// `t` is `offset_hz + A·sin(2π·t/P)` (ionospheric Doppler); `(0, 0)`: none.
    pub wander: (f64, f64),
}

/// Burst structure of [`OfdmParams::burst`] (HF modem preamble): the first symbols are
/// `tone_symbols` of an unmodulated tone on channel `tone_channel` (all the power in it), then
/// `bpsk_symbols` symbol slots of a non-OFDM single-carrier BPSK (rectangular chips at
/// `bpsk_baud`, carrier `bpsk_offset_hz` from the tone, the power of an OFDM symbol), then
/// `even_symbols` symbols with the channels on even FFT bins only and `odd_symbols` with the
/// odd bins only (pilots of the other parity off); the last `tail_odd_symbols` symbols carry
/// the odd bins only. The data symbols lie in between.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OfdmBurst {
    /// Tone symbols at the start.
    pub tone_symbols: usize,
    /// Channel (0-based) of the tone.
    pub tone_channel: usize,
    /// Symbol slots of the single-carrier BPSK.
    pub bpsk_symbols: usize,
    /// Chip rate of the BPSK, Bd.
    pub bpsk_baud: f64,
    /// Carrier of the BPSK relative to the tone, Hz.
    pub bpsk_offset_hz: f64,
    /// Even-bin-only symbols.
    pub even_symbols: usize,
    /// Odd-bin-only symbols.
    pub odd_symbols: usize,
    /// Odd-bin-only symbols at the end.
    pub tail_odd_symbols: usize,
}

/// What symbol `k` of a burst carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SymbolKind {
    Tone,
    Bpsk,
    Even,
    Odd,
    Data,
}

impl OfdmBurst {
    fn kind(&self, k: usize, symbols: usize) -> SymbolKind {
        let t = self.tone_symbols;
        let b = t + self.bpsk_symbols;
        let e = b + self.even_symbols;
        let o = e + self.odd_symbols;
        if k < t {
            SymbolKind::Tone
        } else if k < b {
            SymbolKind::Bpsk
        } else if k < e {
            SymbolKind::Even
        } else if k < o || k + self.tail_odd_symbols >= symbols {
            SymbolKind::Odd
        } else {
            SymbolKind::Data
        }
    }

    /// Symbols before the first data symbol.
    pub fn preamble_symbols(&self) -> usize {
        self.tone_symbols + self.bpsk_symbols + self.even_symbols + self.odd_symbols
    }
}

impl OfdmParams {
    /// Subcarrier spacing `Shift = Fd/LU`, Hz.
    pub fn shift(&self) -> f64 {
        self.fd / self.lu as f64
    }

    /// Symbol length `LS = LU + LG`, samples at Fd.
    pub fn ls(&self) -> usize {
        self.lu + self.lg
    }

    /// OFDM symbol rate `Br = Fd/LS`, Bd.
    pub fn br(&self) -> f64 {
        self.fd / self.ls() as f64
    }

    /// `K = LG/LU`.
    pub fn k(&self) -> f64 {
        self.lg as f64 / self.lu as f64
    }

    /// Nominal frequency of channel `c` (without the offset), Hz.
    pub fn channel_freq(&self, c: usize) -> f64 {
        (self.first_bin + c as i64) as f64 * self.shift()
    }

    /// Output length in samples at `sample_rate`.
    pub fn len(&self) -> usize {
        (self.symbols as f64 * self.ls() as f64 * self.sample_rate / self.fd).floor() as usize
    }

    /// No output samples.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of symbols for `secs` seconds.
    pub fn with_duration(mut self, secs: f64) -> Self {
        self.symbols = (secs * self.br()).floor().max(1.0) as usize;
        self
    }

    fn base(fd: f64, lu: usize, lg: usize, channels: usize, first_bin: i64) -> OfdmParams {
        OfdmParams {
            fd,
            lu,
            lg,
            channels,
            first_bin,
            modulation: OfdmModulation::Qpsk,
            pilots: Vec::new(),
            pilot_boost: 1.0,
            pilot_rotation: 0.0,
            sync_every: 0,
            offset_hz: 0.0,
            sample_rate: fd,
            symbols: 400,
            amp: 0.25,
            complex: false,
            seed: 1,
            scattered: Vec::new(),
            scattered_cycle: 1,
            scattered_boost: 1.0,
            burst: None,
            echoes: Vec::new(),
            wander: (0.0, 0.0),
        }
    }

    /// HF-modem-like (from a public modem description): Fd 9600 Hz, LU 256 / LG 64
    /// (K = 1/4), Shift 37.5 Hz, Br 30 Bd, 73 QPSK channels on bins 9…81 (337.5…3037.5 Hz); a
    /// fixed pilot on the top channel (bin 81) and scattered pilots on the other odd bins,
    /// taken in turn from three interleaved sets (cycle 3 symbols); a preamble of 13 tone
    /// symbols on bin 40 (1500 Hz), 2 symbol slots of 2400 Bd BPSK 60 Hz below the tone, 1
    /// even-only and 3 odd-only symbols, and 3 odd-only symbols at the end. No multipath or
    /// offset (set `echoes`, `offset_hz`, `wander`).
    pub fn hf_modem_like(sr: f64) -> OfdmParams {
        let mut p = OfdmParams::base(9600.0, 256, 64, 73, 9);
        p.pilots = vec![72];
        // Channel c is on bin 9 + c: odd bins are the even c.
        p.scattered = (0..72).step_by(2).collect();
        p.scattered_cycle = 3;
        p.burst = Some(OfdmBurst {
            tone_symbols: 13,
            tone_channel: 31,
            bpsk_symbols: 2,
            bpsk_baud: 2400.0,
            bpsk_offset_hz: -60.0,
            even_symbols: 1,
            odd_symbols: 3,
            tail_odd_symbols: 3,
        });
        p.sample_rate = sr;
        p
    }

    /// WinDRM-like: Br 37.495728 Bd, LU 172 / LG 43 (K = 1/4) at Fd = 215·Br ≈ 8061.58 Hz,
    /// Shift ≈ 46.87 Hz, 51 QPSK channels (328…2672 Hz) with 3 boosted pilots; output at
    /// `sr` (a record at 8000 Hz is the usual case).
    pub fn windrm(sr: f64) -> OfdmParams {
        let mut p = OfdmParams::base(37.495728 * 215.0, 172, 43, 51, 7);
        p.pilots = vec![8, 25, 42];
        p.pilot_boost = 2f64.sqrt();
        p.sample_rate = sr;
        p
    }

    /// MIL-188-110B-39-like: Br 43.298284 Bd, LS 162, K = 17/64 (LU 128, LG 34),
    /// Fd = 162·Br ≈ 7014.32 Hz, Shift ≈ 54.80 Hz, 39 DQPSK tones (548…2630 Hz).
    pub fn mil39(sr: f64) -> OfdmParams {
        let mut p = OfdmParams::base(43.298284 * 162.0, 128, 34, 39, 10);
        p.modulation = OfdmModulation::Dqpsk;
        p.sample_rate = sr;
        p
    }

    /// CIS-12-like: Fd 7200 Hz, LU 36 / LG 24 (K = 2/3), Shift 200 Hz, Br 120 Bd,
    /// 12 DQPSK channels (800…3000 Hz).
    pub fn cis12(sr: f64) -> OfdmParams {
        let mut p = OfdmParams::base(7200.0, 36, 24, 12, 4);
        p.modulation = OfdmModulation::Dqpsk;
        p.sample_rate = sr;
        p
    }

    /// DRM-like (robustness mode A): Fd 12000 Hz, LU 288 / LG 32 (K = 1/9), Shift 41.67 Hz,
    /// Br 37.5 Bd, 101 16-QAM channels (917…5083 Hz) with 3 boosted continuous pilots and a
    /// service symbol every 15 symbols.
    pub fn drm(sr: f64) -> OfdmParams {
        let mut p = OfdmParams::base(12000.0, 288, 32, 101, 22);
        p.modulation = OfdmModulation::Qam16;
        p.pilots = vec![17, 50, 83];
        p.pilot_boost = 2f64.sqrt();
        p.sync_every = 15;
        p.sample_rate = sr;
        p
    }

    /// test2.wav-like (OCG): 30 π/4-DQPSK channels, Shift 80 Hz, Br 66.67 Bd, LU 80 / LG 16 at
    /// SR = Fd = 6400 Hz (channels 400…2720 Hz).
    pub fn test2() -> OfdmParams {
        let mut p = OfdmParams::base(6400.0, 80, 16, 30, 5);
        p.modulation = OfdmModulation::Pi4Dqpsk;
        p
    }
}

/// Fixed QPSK pattern of the service symbols (one point per channel).
fn sync_pattern(channels: usize) -> Vec<Complex64> {
    let mut rng = Rng::new(0x0051_C0FD);
    (0..channels)
        .map(|_| {
            let (re, im) = Constellation::Qpsk.point((rng.next_u64() % 4) as u32);
            Complex64::new(re, im)
        })
        .collect()
}

/// Relative power of all channels of a full symbol (data 1, pilots `pilot_boost²`).
fn symbol_power(p: &OfdmParams) -> f64 {
    (0..p.channels)
        .map(|c| {
            if p.pilots.contains(&c) {
                p.pilot_boost * p.pilot_boost
            } else {
                1.0
            }
        })
        .sum::<f64>()
        .max(1e-30)
}

fn symbol_kind(p: &OfdmParams, k: usize) -> SymbolKind {
    p.burst.map_or(SymbolKind::Data, |b| b.kind(k, p.symbols))
}

/// Transmitted values `X[k][c]` of every symbol and channel (pilots and service symbols
/// included), unscaled: data have unit mean power, pilots `pilot_boost`, scattered pilots
/// `scattered_boost`. Burst symbols ([`OfdmParams::burst`]): the tone symbols carry
/// `√(total power)` on the tone channel only, the BPSK slots zeros (they are not OFDM), the
/// even / odd-only symbols zeros on the channels of the other bin parity.
pub fn ofdm_data(p: &OfdmParams) -> Vec<Vec<Complex64>> {
    let mut rng = Rng::new(p.seed);
    let sync = sync_pattern(p.channels);
    let qam_scale = 1.0 / (10f64.sqrt() / (3.0 * 2f64.sqrt())); // 16-QAM → unit power
    let mut state = vec![Complex64::new(1.0, 0.0); p.channels];
    let cycle = p.scattered_cycle.max(1);
    let zero = Complex64::new(0.0, 0.0);
    (0..p.symbols)
        .map(|k| {
            let is_sync = p.sync_every > 0 && k % p.sync_every == 0;
            let kind = symbol_kind(p, k);
            (0..p.channels)
                .map(|c| {
                    let odd_bin = (p.first_bin + c as i64).rem_euclid(2) == 1;
                    match kind {
                        SymbolKind::Tone => {
                            let tone = p.burst.map_or(0, |b| b.tone_channel);
                            return if c == tone {
                                Complex64::new(symbol_power(p).sqrt(), 0.0)
                            } else {
                                zero
                            };
                        }
                        SymbolKind::Bpsk => return zero,
                        SymbolKind::Even if odd_bin => return zero,
                        SymbolKind::Odd if !odd_bin => return zero,
                        _ => {}
                    }
                    if p.pilots.contains(&c) {
                        return Complex64::from_polar(p.pilot_boost, p.pilot_rotation * k as f64);
                    }
                    if kind == SymbolKind::Data
                        && let Some(i) = p.scattered.iter().position(|&s| s == c)
                        && k % cycle == i % cycle
                    {
                        return Complex64::new(p.scattered_boost, 0.0);
                    }
                    if is_sync {
                        state[c] = sync[c];
                        return sync[c];
                    }
                    let r = rng.next_u64();
                    let pt = |cst: Constellation, s: u64| {
                        let (re, im) = cst.point(s as u32);
                        Complex64::new(re, im)
                    };
                    match p.modulation {
                        OfdmModulation::Bpsk => pt(Constellation::Bpsk, r % 2),
                        OfdmModulation::Qpsk => pt(Constellation::Qpsk, r % 4),
                        OfdmModulation::Psk8 => pt(Constellation::Psk8, r % 8),
                        OfdmModulation::Qam16 => pt(Constellation::Qam16, r % 16) * qam_scale,
                        OfdmModulation::Dbpsk
                        | OfdmModulation::Dqpsk
                        | OfdmModulation::Pi4Dqpsk => {
                            let step = match p.modulation {
                                OfdmModulation::Dbpsk => PI * (r % 2) as f64,
                                OfdmModulation::Dqpsk => PI / 2.0 * (r % 4) as f64,
                                _ => (2.0 * (r % 4) as f64 + 1.0) * PI / 4.0,
                            };
                            let v = state[c] * Complex64::from_polar(1.0, step);
                            state[c] = v / v.norm();
                            state[c]
                        }
                    }
                })
                .collect()
        })
        .collect()
}

/// Generate the OFDM signal of `p` (see the module docs).
///
/// # Panics
/// If `lu`, `fd` or `sample_rate` is zero / not finite.
pub fn ofdm(p: &OfdmParams) -> Samples {
    uncancelled(ofdm_impl(p, &Ticker::none()))
}

/// The OFDM signal of `p` carrying the given values `data[k][c]` instead of
/// [`ofdm_data`]'s (symbol `k`, channel `c`; `p.symbols` and `p.channels` are taken from
/// `data`), e.g. a constellation or a carrier model the presets do not have (64-QAM, model-B
/// continuous carriers `X·e^{j2π·K·b·k}`) for tests. Pilots, service symbols and scattered
/// pilots of `p` are ignored (put them into `data`); a burst's BPSK slots are still drawn.
///
/// # Panics
/// As [`ofdm`], and if the rows of `data` differ in length.
pub fn ofdm_with_data(p: &OfdmParams, data: &[Vec<Complex64>]) -> Samples {
    let mut q = p.clone();
    q.symbols = data.len();
    q.channels = data.first().map_or(0, Vec::len);
    assert!(
        data.iter().all(|r| r.len() == q.channels),
        "ragged OFDM data"
    );
    q.pilots.clear();
    q.pilot_boost = 1.0;
    q.scattered.clear();
    q.sync_every = 0;
    uncancelled(ofdm_synth(&q, data, &Ticker::none()))
}

pub(crate) fn ofdm_impl(p: &OfdmParams, t: &Ticker<'_>) -> Result<Samples, Cancelled> {
    let data = ofdm_data(p);
    ofdm_synth(p, &data, t)
}

fn ofdm_synth(
    p: &OfdmParams,
    data: &[Vec<Complex64>],
    t: &Ticker<'_>,
) -> Result<Samples, Cancelled> {
    assert!(
        p.lu > 0 && p.fd.is_finite() && p.fd > 0.0,
        "bad OFDM parameters"
    );
    assert!(
        p.sample_rate.is_finite() && p.sample_rate > 0.0,
        "bad sample rate"
    );
    let n = p.len();
    let ls = p.ls() as f64;
    let lu = p.lu as f64;
    let lg = p.lg as f64;
    let exact = (p.fd - p.sample_rate).abs() <= 1e-12 * p.fd;
    let ratio = p.fd / p.sample_rate;
    let u = |i: usize| -> f64 { if exact { i as f64 } else { i as f64 * ratio } };
    let sym = |i: usize| -> usize { (u(i) / ls).floor() as usize };
    // Scale to the requested RMS.
    let pw = symbol_power(p);
    let scale = p.amp
        / if p.complex {
            pw.sqrt()
        } else {
            (pw / 2.0).sqrt()
        };
    let mut out = vec![Complex64::new(0.0, 0.0); n];
    let mut i0 = 0usize;
    for (k, xs) in data.iter().enumerate() {
        if i0 >= n {
            break;
        }
        t.report(i0)?;
        let mut i1 = ((k + 1) as f64 * ls / ratio).ceil() as usize;
        while i1 > i0 && sym(i1 - 1) > k {
            i1 -= 1;
        }
        while i1 < n && sym(i1) <= k {
            i1 += 1;
        }
        let i1 = i1.min(n);
        if i1 <= i0 {
            continue;
        }
        if symbol_kind(p, k) == SymbolKind::Bpsk
            && let Some(b) = p.burst
        {
            // Single-carrier BPSK (rectangular chips), the power of a whole OFDM symbol.
            let f = (p.first_bin + b.tone_channel as i64) as f64 * p.shift() + b.bpsk_offset_hz;
            let amp = scale * pw.sqrt();
            for (j, o) in out[i0..i1].iter_mut().enumerate() {
                let t = u(i0 + j) / p.fd;
                let chip = (t * b.bpsk_baud).floor() as u64;
                let d = if Rng::new(p.seed ^ 0xB95C ^ chip.wrapping_mul(0x9E37_79B9))
                    .next_u64()
                    .is_multiple_of(2)
                {
                    1.0
                } else {
                    -1.0
                };
                *o = Complex64::from_polar(d * amp, TAU * (t * f).fract());
            }
            i0 = i1;
            continue;
        }
        let m0 = u(i0) - k as f64 * ls - lg;
        for (c, x) in xs.iter().enumerate() {
            let b = (p.first_bin + c as i64) as f64;
            let w = TAU * b / lu;
            let mut ph = Complex64::from_polar(1.0, w * m0) * x * scale;
            let step = Complex64::from_polar(1.0, w * ratio);
            for (j, o) in out[i0..i1].iter_mut().enumerate() {
                if j % 256 == 0 && j > 0 {
                    // Re-anchor the recursion (keeps f64 rounding negligible).
                    let m = u(i0 + j) - k as f64 * ls - lg;
                    ph = Complex64::from_polar(1.0, w * m) * x * scale;
                }
                *o += ph;
                ph *= step;
            }
        }
        i0 = i1;
    }
    if !p.echoes.is_empty() {
        let direct = out.clone();
        for &(delay, gr, gi) in &p.echoes {
            let d = (delay * p.sample_rate).round().max(0.0) as usize;
            let g = Complex64::new(gr, gi);
            for (o, x) in out.iter_mut().skip(d).zip(&direct) {
                *o += x * g;
            }
        }
    }
    let (wa, wp) = p.wander;
    let wander = wa != 0.0 && wp > 0.0;
    if p.offset_hz != 0.0 || wander {
        for (i, o) in out.iter_mut().enumerate() {
            let t = i as f64 / p.sample_rate;
            // Phase (cycles) of offset + A·sin(2πt/P): offset·t + A·P·(1 − cos(2πt/P))/(2π).
            let mut cyc = (i as f64 * p.offset_hz / p.sample_rate).fract();
            if wander {
                cyc += wa * wp * (1.0 - (TAU * t / wp).cos()) / TAU;
            }
            *o *= Complex64::from_polar(1.0, TAU * cyc.fract());
        }
    }
    Ok(if p.complex {
        out.iter()
            .map(|v| Complex32::new(v.re as f32, v.im as f32))
            .collect::<Vec<_>>()
            .into()
    } else {
        out.iter().map(|v| v.re as f32).collect::<Vec<f32>>().into()
    })
}

/// Parameters of [`pseudo_ofdm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PseudoOfdmParams {
    /// Sample rate, Hz.
    pub sample_rate: f64,
    /// Number of tones N.
    pub tones: usize,
    /// Tone spacing dF, Hz.
    pub spacing: f64,
    /// Frequency of the lowest tone, Hz.
    pub first_freq: f64,
    /// Symbol rate Br, Bd.
    pub baud: f64,
    /// Length in samples.
    pub len: usize,
    /// RMS of the output.
    pub amp: f64,
    /// Complex output.
    pub complex: bool,
    /// Data seed.
    pub seed: u64,
}

impl PseudoOfdmParams {
    /// MT-63-1000-like: 64 tones spaced 15.625 Hz from 500 Hz, 10 Bd, at 8000 Hz.
    pub fn mt63_like(secs: f64) -> PseudoOfdmParams {
        PseudoOfdmParams {
            sample_rate: 8000.0,
            tones: 64,
            spacing: 15.625,
            first_freq: 500.0,
            baud: 10.0,
            len: (secs * 8000.0) as usize,
            amp: 0.25,
            complex: false,
            seed: 7,
        }
    }
}

/// Pseudo-OFDM without a cyclic prefix (see the module docs).
pub fn pseudo_ofdm(p: &PseudoOfdmParams) -> Samples {
    uncancelled(pseudo_ofdm_impl(p, &Ticker::none()))
}

pub(crate) fn pseudo_ofdm_impl(p: &PseudoOfdmParams, t: &Ticker<'_>) -> Result<Samples, Cancelled> {
    let nsym = (p.len as f64 * p.baud / p.sample_rate).ceil() as usize + 1;
    let mut rng = Rng::new(p.seed);
    let mut bits = vec![vec![1.0f64; p.tones]; nsym];
    for k in 1..nsym {
        for c in 0..p.tones {
            let flip = rng.next_u64() % 2 == 1;
            bits[k][c] = if flip {
                -bits[k - 1][c]
            } else {
                bits[k - 1][c]
            };
        }
    }
    // Half-sine envelope: mean power 1/2 per tone (complex), 1/4 (real).
    let pw = p.tones as f64 * if p.complex { 0.5 } else { 0.25 };
    let scale = p.amp / pw.sqrt();
    let out: Vec<Complex64> = (0..p.len)
        .map(|i| {
            t.tick(i)?;
            let tb = i as f64 * p.baud / p.sample_rate;
            let k = tb.floor() as usize;
            let env = (PI * tb.fract()).sin();
            let mut s = Complex64::new(0.0, 0.0);
            for (c, &b) in bits[k].iter().enumerate() {
                let f = p.first_freq + c as f64 * p.spacing;
                s += Complex64::from_polar(b, TAU * (i as f64 * f / p.sample_rate).fract());
            }
            Ok(s * env * scale)
        })
        .collect::<Result<_, Cancelled>>()?;
    Ok(to_samples(&out, p.complex))
}

/// Keying of the tones of [`multitone_grid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ToneKeying {
    /// Rectangular on/off keying: a tone switches at the symbol boundary.
    #[default]
    Rect,
    /// Smoothed keying: a raised-cosine ramp of [`SMOOTH_RAMP`] symbols centred on the
    /// boundary.
    Smooth,
}

impl ToneKeying {
    /// Both keyings.
    pub const ALL: [ToneKeying; 2] = [ToneKeying::Rect, ToneKeying::Smooth];

    /// CLI name.
    pub fn name(self) -> &'static str {
        match self {
            ToneKeying::Rect => "rect",
            ToneKeying::Smooth => "smooth",
        }
    }

    /// UI label.
    pub fn label(self) -> &'static str {
        match self {
            ToneKeying::Rect => "Rectangular",
            ToneKeying::Smooth => "Smoothed",
        }
    }

    /// Parse a CLI name.
    pub fn parse(s: &str) -> Option<ToneKeying> {
        let s = s.trim().to_ascii_lowercase();
        ToneKeying::ALL.into_iter().find(|k| k.name() == s)
    }
}

/// Width of the [`ToneKeying::Smooth`] ramp, symbols.
pub const SMOOTH_RAMP: f64 = 0.25;

/// Parameters of [`multitone_grid`]: a parallel multitone, i.e. on/off-keyed tones on an
/// orthogonal grid (OFDM without a cyclic prefix).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultitoneGridParams {
    /// Sample rate, Hz.
    pub sample_rate: f64,
    /// Number of grid positions N.
    pub tones: usize,
    /// Frequency of grid position 0, Hz (before `offset_hz`).
    pub first_freq: f64,
    /// Symbol rate Br, Bd; the symbol length is T = 1/Br and the grid spacing is 1/T = Br.
    pub baud: f64,
    /// Tones on per symbol: a random count in `active.0 ..= active.1` (equal: a fixed K;
    /// clamped to N).
    pub active: (usize, usize),
    /// Keying of the tones.
    pub keying: ToneKeying,
    /// Frequency offset of the whole signal, Hz (a receiver LO error).
    pub offset_hz: f64,
    /// Length in samples.
    pub len: usize,
    /// RMS of the output (for the mean K).
    pub amp: f64,
    /// Complex output.
    pub complex: bool,
    /// Data seed (the activation pattern and the tones' initial phases).
    pub seed: u64,
}

impl MultitoneGridParams {
    /// A 66-tone grid at 11025/234 ≈ 47.12 Bd from 420 Hz, 6…9 tones per symbol, at 11025 Hz.
    pub fn example(secs: f64) -> MultitoneGridParams {
        MultitoneGridParams {
            sample_rate: 11025.0,
            tones: 66,
            first_freq: 420.0,
            baud: 11025.0 / 234.0,
            active: (6, 9),
            keying: ToneKeying::Rect,
            offset_hz: 0.0,
            len: (secs * 11025.0) as usize,
            amp: 0.25,
            complex: false,
            seed: 1,
        }
    }

    /// Number of symbols that cover `len` samples (symbol 0 starts at sample 0).
    pub fn symbols(&self) -> usize {
        (self.len as f64 * self.baud / self.sample_rate).ceil() as usize + 1
    }

    /// Frequency of grid position `c`, Hz (offset included).
    pub fn tone_freq(&self, c: usize) -> f64 {
        self.first_freq + self.offset_hz + c as f64 * self.baud
    }

    /// The K range clamped to `0..=N`, ordered.
    pub fn active_range(&self) -> (usize, usize) {
        let hi = self.active.0.max(self.active.1).min(self.tones);
        (self.active.0.min(self.active.1).min(hi), hi)
    }
}

/// The activation pattern of [`multitone_grid`]: `[symbol][position]`, `true` = tone on.
/// Symbol `k` covers `[k·T, (k+1)·T)` from sample 0.
pub fn multitone_grid_pattern(p: &MultitoneGridParams) -> Vec<Vec<bool>> {
    let (lo, hi) = p.active_range();
    let mut rng = Rng::new(p.seed);
    let mut idx: Vec<usize> = (0..p.tones).collect();
    (0..p.symbols())
        .map(|_| {
            let k = lo + (rng.next_u64() % (hi - lo + 1) as u64) as usize;
            // Partial Fisher–Yates: the first k of a random permutation.
            for i in 0..k {
                let j = i + (rng.next_u64() % (p.tones - i) as u64) as usize;
                idx.swap(i, j);
            }
            let mut row = vec![false; p.tones];
            for &c in &idx[..k] {
                row[c] = true;
            }
            row
        })
        .collect()
}

/// Parallel multitone on an orthogonal grid (see [`MultitoneGridParams`]): N continuous-phase
/// tones `first_freq + offset + c·Br` (random initial phases), of which K are on in every
/// symbol of length T = 1/Br; rectangular or smoothed on/off keying. The power is scaled for
/// the mean K, so the output RMS is ≈ `amp`.
pub fn multitone_grid(p: &MultitoneGridParams) -> Samples {
    uncancelled(multitone_grid_impl(p, &Ticker::none()))
}

pub(crate) fn multitone_grid_impl(
    p: &MultitoneGridParams,
    t: &Ticker<'_>,
) -> Result<Samples, Cancelled> {
    let pattern = multitone_grid_pattern(p);
    let mut rng = Rng::new(p.seed ^ 0x5eed_7013);
    let phase0: Vec<f64> = (0..p.tones).map(|_| TAU * rng.uniform()).collect();
    let (lo, hi) = p.active_range();
    let k_mean = ((lo + hi) as f64 / 2.0).max(1.0);
    let pw = k_mean * if p.complex { 1.0 } else { 0.5 };
    let scale = p.amp / pw.sqrt();
    let w = SMOOTH_RAMP;
    let on = |k: usize, c: usize| f64::from(u8::from(pattern[k][c]));
    // Ramp r(x) = ½(1 + sin(πx/w)) for x ∈ [−w/2, w/2] around a boundary.
    let ramp = |x: f64| 0.5 * (1.0 + (PI * x / w).sin());
    // Amplitude of position c at the fraction u of symbol k.
    let amp_of = |k: usize, c: usize, u: f64| -> f64 {
        match p.keying {
            ToneKeying::Rect => on(k, c),
            ToneKeying::Smooth if u < w / 2.0 && k > 0 => {
                on(k - 1, c) + (on(k, c) - on(k - 1, c)) * ramp(u)
            }
            ToneKeying::Smooth if u > 1.0 - w / 2.0 && k + 1 < pattern.len() => {
                on(k, c) + (on(k + 1, c) - on(k, c)) * ramp(u - 1.0)
            }
            ToneKeying::Smooth => on(k, c),
        }
    };
    let out: Vec<Complex64> = (0..p.len)
        .map(|i| {
            t.tick(i)?;
            let tb = i as f64 * p.baud / p.sample_rate;
            let k = (tb.floor() as usize).min(pattern.len() - 1);
            let u = tb - k as f64;
            let mut s = Complex64::new(0.0, 0.0);
            for (c, &ph) in phase0.iter().enumerate() {
                let a = amp_of(k, c, u);
                if a != 0.0 {
                    let f = p.tone_freq(c);
                    s +=
                        Complex64::from_polar(a, TAU * (i as f64 * f / p.sample_rate).fract() + ph);
                }
            }
            Ok(s * scale)
        })
        .collect::<Result<_, Cancelled>>()?;
    Ok(to_samples(&out, p.complex))
}

fn to_samples(out: &[Complex64], complex: bool) -> Samples {
    if complex {
        out.iter()
            .map(|v| Complex32::new(v.re as f32, v.im as f32))
            .collect::<Vec<_>>()
            .into()
    } else {
        out.iter().map(|v| v.re as f32).collect::<Vec<f32>>().into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn as_c(s: &Samples) -> Vec<Complex64> {
        match s {
            Samples::Complex(v) => v
                .iter()
                .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
                .collect(),
            Samples::Real(v) => v
                .iter()
                .map(|&x| Complex64::new(f64::from(x), 0.0))
                .collect(),
        }
    }

    #[test]
    fn presets_match_the_reference_table() {
        let w = OfdmParams::windrm(8000.0);
        assert!((w.br() - 37.495728).abs() < 1e-9);
        assert_eq!((w.lu, w.lg, w.ls()), (172, 43, 215));
        assert!((w.k() - 0.25).abs() < 1e-12);
        let m = OfdmParams::mil39(8000.0);
        assert!((m.br() - 43.298284).abs() < 1e-9);
        assert_eq!(m.ls(), 162);
        assert_eq!(m.lg * 64, m.lu * 17);
        let c = OfdmParams::cis12(7200.0);
        assert_eq!((c.shift(), c.br(), c.lu, c.lg), (200.0, 120.0, 36, 24));
        let d = OfdmParams::drm(12000.0);
        assert!((d.shift() - 41.6667).abs() < 1e-3 && (d.k() - 1.0 / 9.0).abs() < 1e-12);
        let t = OfdmParams::test2();
        assert_eq!((t.shift(), t.lu, t.lg, t.channels), (80.0, 80, 16, 30));
        assert!((t.br() - 66.6667).abs() < 1e-3);
    }

    /// At sr = Fd the CP is an exact copy of the end of the useful part, and the FFT of the
    /// useful part returns the transmitted values.
    #[test]
    fn cyclic_prefix_and_fft_values_at_fd() {
        let mut p = OfdmParams::test2();
        p.complex = true;
        p.symbols = 6;
        let x = as_c(&ofdm(&p));
        assert_eq!(x.len(), 6 * 96);
        let data = ofdm_data(&p);
        let rms = (x.iter().map(|v| v.norm_sqr()).sum::<f64>() / x.len() as f64).sqrt();
        assert!((rms - p.amp).abs() < 0.05 * p.amp, "rms {rms}");
        for (k, row) in data.iter().enumerate().take(6) {
            let s = k * 96;
            for i in 0..16 {
                assert!((x[s + i] - x[s + i + 80]).norm() < 1e-6);
            }
            // DFT of bin first_bin + 3.
            let b = (p.first_bin + 3) as f64;
            let mut acc = Complex64::new(0.0, 0.0);
            for m in 0..80 {
                acc += x[s + 16 + m] * Complex64::from_polar(1.0, -TAU * b * m as f64 / 80.0);
            }
            let want = row[3];
            let got = acc / acc.norm() * want.norm();
            assert!((got - want).norm() < 1e-6, "symbol {k}: {got} vs {want}");
        }
        // π/4-DQPSK: consecutive symbols differ by an odd multiple of π/4.
        for k in 1..6 {
            let d = (data[k][0] * data[k - 1][0].conj()).arg();
            let q = d / (PI / 4.0);
            assert!((q - q.round()).abs() < 1e-9 && (q.round() as i64).rem_euclid(2) == 1);
        }
    }

    #[test]
    fn pilots_sync_and_offset() {
        let mut p = OfdmParams::drm(12000.0);
        p.symbols = 31;
        let d = ofdm_data(&p);
        for row in &d {
            assert_eq!(row[17], Complex64::new(p.pilot_boost, 0.0));
        }
        assert_eq!(d[0][3], d[15][3]);
        assert_eq!(d[15][40], d[30][40]);
        // Offset: a single-channel complex OFDM moves by exactly offset_hz.
        let mut q = OfdmParams::test2();
        q.channels = 1;
        q.complex = true;
        q.lg = 0;
        q.symbols = 1;
        q.offset_hz = 12.5;
        q.modulation = OfdmModulation::Bpsk;
        let x = as_c(&ofdm(&q));
        let f = (x[41] * x[40].conj()).arg() / TAU * 6400.0;
        assert!((f - (5.0 * 80.0 + 12.5)).abs() < 1e-3, "{f}");
    }

    /// At another sample rate the signal is the same continuous-time waveform: compare with
    /// the Fd version at coinciding instants (sr = Fd/2 hits every second formation sample).
    #[test]
    fn other_rate_samples_the_same_waveform() {
        let mut a = OfdmParams::cis12(7200.0);
        a.symbols = 10;
        a.complex = true;
        let mut b = a.clone();
        b.sample_rate = 3600.0;
        let xa = as_c(&ofdm(&a));
        let xb = as_c(&ofdm(&b));
        assert_eq!(xb.len(), xa.len() / 2);
        for (i, v) in xb.iter().enumerate() {
            assert!((v - xa[2 * i]).norm() < 1e-5, "sample {i}");
        }
        let mut c = a.clone();
        c.sample_rate = 8000.0;
        assert_eq!(
            ofdm(&c).len(),
            (10.0 * 60.0 * 8000.0 / 7200.0f64).floor() as usize
        );
    }

    /// The HF-modem burst: preamble symbols, fixed and scattered pilots, odd-only tail.
    #[test]
    fn hf_modem_like_burst_structure() {
        let mut p = OfdmParams::hf_modem_like(9600.0);
        p.symbols = 60;
        assert_eq!((p.shift(), p.br(), p.k()), (37.5, 30.0, 0.25));
        let d = ofdm_data(&p);
        let b = p.burst.unwrap();
        let nz = |row: &Vec<Complex64>| -> Vec<usize> {
            (0..row.len()).filter(|&c| row[c].norm() > 0.0).collect()
        };
        // Tone symbols: channel 31 (bin 40) only, all the power in it.
        for row in &d[..13] {
            assert_eq!(nz(row), vec![31]);
            assert!((row[31].norm() - 73f64.sqrt()).abs() < 1e-9);
        }
        // BPSK slots: no OFDM values.
        assert!(d[13..15].iter().all(|r| nz(r).is_empty()));
        // Even-only, then odd-only (bin = 9 + c: odd bins are the even c).
        assert!(nz(&d[15]).iter().all(|c| c % 2 == 1) && nz(&d[15]).len() == 36);
        for row in &d[16..19] {
            assert!(nz(row).iter().all(|c| c % 2 == 0) && nz(row).len() == 37);
        }
        assert_eq!(b.preamble_symbols(), 19);
        // Data: the fixed pilot, and channel 2·i a pilot in the symbols k ≡ i (mod 3).
        for (k, row) in d.iter().enumerate().take(57).skip(19) {
            assert_eq!(row[72], Complex64::new(1.0, 0.0));
            for i in 0..36 {
                let pilot = row[2 * i] == Complex64::new(1.0, 0.0);
                assert_eq!(pilot, k % 3 == i % 3, "symbol {k}, channel {}", 2 * i);
            }
            assert_eq!(nz(row).len(), 73);
        }
        // Tail: odd bins only.
        for row in &d[57..] {
            assert!(nz(row).iter().all(|c| c % 2 == 0));
        }
        // The BPSK slots carry a signal at 1440 Hz (60 Hz below the tone).
        p.complex = true;
        let x = as_c(&ofdm(&p));
        let s = 13 * 320 + 40;
        let f = (x[s + 1] * x[s].conj()).arg() / TAU * 9600.0;
        assert!((f - 1440.0).abs() < 1.0, "{f}");
        // Echoes and wander: an echo adds a delayed copy; the wander moves the offset.
        let mut q = OfdmParams::test2();
        q.complex = true;
        q.channels = 1;
        q.lg = 0;
        q.symbols = 40;
        q.modulation = OfdmModulation::Bpsk;
        let base = as_c(&ofdm(&q));
        q.echoes = vec![(10.0 / 6400.0, 0.5, 0.0)];
        let e = as_c(&ofdm(&q));
        // Samples are stored as f32.
        let want = base[100] + base[90] * 0.5;
        assert!(
            (e[100] - want).norm() < 1e-5 * (1.0 + want.norm()),
            "{:?} {want:?}",
            e[100]
        );
        q.echoes.clear();
        q.wander = (2.0, 0.25);
        let w = as_c(&ofdm(&q));
        // At t = P/4 the offset is +2 Hz.
        let i = 400;
        let fw =
            ((w[i + 1] * w[i].conj()) * (base[i + 1] * base[i].conj()).conj()).arg() / TAU * 6400.0;
        assert!((fw - 2.0).abs() < 0.05, "{fw}");
    }

    #[test]
    fn pseudo_ofdm_power_and_envelope() {
        let p = PseudoOfdmParams::mt63_like(2.0);
        let x = pseudo_ofdm(&p);
        assert_eq!(x.len(), 16000);
        let Samples::Real(v) = &x else { panic!() };
        let rms = (v.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / 16000.0).sqrt();
        assert!((rms - 0.25).abs() < 0.05, "{rms}");
        // Zero envelope at the symbol boundaries.
        assert!(v[800].abs() < 1e-6 && v[1600].abs() < 1e-6);
        assert!(OfdmModulation::parse("pi/4-dqpsk").is_some());
        assert_eq!(OfdmModulation::parse("QAM-16"), Some(OfdmModulation::Qam16));
    }

    /// T-25: the pattern has K on per symbol (fixed or within A…B, every value used), is
    /// reproducible from the seed and clamps K to N.
    #[test]
    fn multitone_pattern_counts() {
        let mut p = MultitoneGridParams::example(2.0);
        let pat = multitone_grid_pattern(&p);
        assert_eq!(pat.len(), p.symbols());
        assert!(pat.iter().all(|s| s.len() == 66));
        let ks: Vec<usize> = pat
            .iter()
            .map(|s| s.iter().filter(|&&b| b).count())
            .collect();
        assert!(ks.iter().all(|k| (6..=9).contains(k)));
        for k in 6..=9 {
            assert!(ks.contains(&k), "K {k} never used");
        }
        assert_eq!(pat, multitone_grid_pattern(&p));
        p.seed += 1;
        assert_ne!(pat, multitone_grid_pattern(&p));
        p.active = (4, 4);
        assert!(
            multitone_grid_pattern(&p)
                .iter()
                .all(|s| s.iter().filter(|&&b| b).count() == 4)
        );
        p.tones = 3;
        p.active = (5, 7);
        assert_eq!(p.active_range(), (3, 3));
        assert!(
            multitone_grid_pattern(&p)
                .iter()
                .all(|s| s.iter().all(|&b| b))
        );
    }

    /// T-25: the tones of a symbol sit on the 1/T grid — the FFT of exactly one symbol has
    /// its power on the bins of the pattern (rect keying, no noise).
    #[test]
    fn multitone_symbols_are_orthogonal() {
        let p = MultitoneGridParams {
            sample_rate: 8000.0,
            tones: 16,
            first_freq: 1000.0,
            baud: 125.0,
            active: (3, 5),
            keying: ToneKeying::Rect,
            offset_hz: 0.0,
            len: 64 * 40,
            amp: 0.25,
            complex: true,
            seed: 5,
        };
        let pat = multitone_grid_pattern(&p);
        let Samples::Complex(z) = multitone_grid(&p) else {
            panic!("I/Q expected")
        };
        // Power spectrum of 64 samples (plain DFT).
        let dft = |x: &[Complex32]| -> Vec<f32> {
            (0..64)
                .map(|b| {
                    let mut acc = Complex64::new(0.0, 0.0);
                    for (n, v) in x.iter().enumerate() {
                        let ph = -TAU * (b * n) as f64 / 64.0;
                        acc += Complex64::new(f64::from(v.re), f64::from(v.im))
                            * Complex64::new(ph.cos(), ph.sin());
                    }
                    acc.norm_sqr() as f32
                })
                .collect()
        };
        for (k, row) in pat.iter().enumerate().take(40) {
            let pw = dft(&z[k * 64..(k + 1) * 64]);
            let total: f32 = pw.iter().sum();
            // Bin of tone c: (1000 + 125·c) / 125 = 8 + c.
            let on: f32 = (0..16).filter(|&c| row[c]).map(|c| pw[8 + c]).sum();
            assert!(on > 0.999 * total, "symbol {k}: {on} of {total}");
            for c in (0..16).filter(|&c| row[c]) {
                assert!(pw[8 + c] > 0.1 * total / 5.0, "symbol {k} tone {c}");
            }
        }
        // Smoothed keying: still mostly on the grid, but ramps leak a little.
        let q = MultitoneGridParams {
            keying: ToneKeying::Smooth,
            ..p
        };
        let Samples::Complex(z) = multitone_grid(&q) else {
            panic!()
        };
        let pw = dft(&z[640..704]);
        let on: f32 = (0..16).filter(|&c| pat[10][c]).map(|c| pw[8 + c]).sum();
        assert!(on > 0.8 * pw.iter().sum::<f32>());
        assert_eq!(ToneKeying::parse("smooth"), Some(ToneKeying::Smooth));
        assert_eq!(ToneKeying::parse("RECT"), Some(ToneKeying::Rect));
        assert_eq!(ToneKeying::parse("x"), None);
    }

    /// `ofdm_with_data` with `ofdm_data`'s own values is `ofdm` (no pilots; real at SR = Fd and
    /// I/Q at SR ≠ Fd), and its values define the output (a 64-QAM point on one channel).
    #[test]
    fn ofdm_with_data_matches_ofdm() {
        for (complex, sr) in [(false, 6400.0), (true, 8000.0)] {
            let mut p = OfdmParams::test2();
            p.symbols = 20;
            p.complex = complex;
            p.sample_rate = sr;
            p.offset_hz = 1.25;
            assert_eq!(ofdm_with_data(&p, &ofdm_data(&p)), ofdm(&p));
        }
        let mut p = OfdmParams::test2();
        p.symbols = 4;
        p.channels = 1;
        p.complex = true;
        let v = Complex64::new(7.0, -5.0) / 42f64.sqrt();
        let x = as_c(&ofdm_with_data(&p, &vec![vec![v]; 4]));
        // One channel of unit power: the useful part is `v·scale·e^{j2π·b·m/LU}`.
        let m0 = x[p.lg] / v;
        assert!((m0.norm() - p.amp).abs() < 1e-5, "{m0}");
    }
}
