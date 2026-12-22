//! Adaptive equalizer of the PhasePlane demodulator (P-35 stage 1, P-46…P-48). Not in the
//! original SA: a modern alternative to the ISD corrector that works *during* the
//! demodulation, symbol by symbol.
//!
//! # Structure
//! A **symbol-spaced linear FIR** (`Taps` odd, 3…63; the centre tap is the reference
//! delay `D = (Taps − 1)/2`) on the strobes of the symbol synchronizer:
//!
//! ```text
//! matched filter → Gardner strobes x_k (AGC: E|x|² = 1) → y_k = Σ_i w_i·x_{k−i}
//!                → carrier PLL derotation z_k = y_k·e^{−jθ_k} → decision â_k
//! ```
//!
//! Symbol-spaced rather than fractionally spaced because the clock loop already samples the
//! matched-filter output at the symbol instants, the taps then *are* the (scaled, rotated,
//! delayed) inverse of the symbol-rate channel, and the read-out stays meaningful. The order
//! keeps the three adaptive loops out of each other's way:
//! * **Clock recovery** (Gardner) runs on the matched-filter output *before* the equalizer,
//!   so the equalizer never drags the timing (it follows the strobes the loop chose).
//! * **AGC** normalizes the equalizer's *input* power to 1 (the equalizer owns the output
//!   gain: CMA scales it to the dispersion constant, LMS to the constellation).
//! * **Carrier PLL** derotates the equalizer's *output*; the taps are therefore free to
//!   carry any constant phase (CMA is phase-blind) and the decision-directed LMS error is
//!   rotated back into the equalizer's domain, `e = (z − â)·e^{jθ}`. A residual carrier
//!   offset rotates the input slowly; for a time-invariant FIR that is the same as a fixed
//!   rotation per tap, which the PLL's frequency term tracks.
//!
//! The decisions use the window's n-Ary / PSK / QAM / π/4-DQPSK setting. Not available with
//! n-Ary 1 (no decisions) or OQPSK (I and Q on different instants): the demodulator then
//! runs without it and says so in its warnings.
//!
//! # Adaptation
//! Normalized step `w_i ← w_i − μ·e·x*_{k−i} / (‖x‖² + ε)` (NLMS, stable for μ < 2; `μ` is
//! limited to (0, 1]). `Taps/μ` symbols is only the fastest mode's time constant: on coloured
//! (multipath) input the slow modes take far longer and long filters converge much more
//! slowly (tester, 40 000 symbols at μ 0.02 on a min-phase channel: 21 taps 26.7 dB, 63 taps
//! 18 dB); 11–21 taps suit most records:
//! 1. **CMA** (blind, from the centre tap): `e = y·(|y|² − R₂)`, `R₂ = E|a|⁴/E|a|²`.
//! 2. **DD-LMS** once converged: the decision-directed MER of the last ≈ 256 symbols
//!    ([`EQ_MER_WINDOW`]) reaches [`Equalizer::switch_db`], the larger of
//!    `20·log10(3/d_min)` (an RMS error of a third of the minimum point distance, ≈ 4 % of
//!    wrong decisions with Gaussian errors, which DD-LMS tolerates) and the decision-directed
//!    MER of noise + [`EQ_NOISE_MARGIN_DB`] ([`super::noise_baseline`]): BPSK 3.6, QPSK
//!    6.9, PSK-8 11.9, QAM-16 13.5, QAM-32 16.5, QAM-64 19.75 dB; after at least
//!    [`EQ_MIN_MODE_SYMBOLS`] in CMA. It falls back to CMA when that MER drops
//!    [`EQ_FALLBACK_DB`] below the threshold. Acquisition gear: while the MER is
//!    [`EQ_LMS_BOOST_DB`] above the threshold, LMS starts with μ × [`EQ_LMS_BOOST`] (at
//!    most 1) and glides back to μ over [`EQ_LMS_GEAR`] symbols, so a strong signal reaches
//!    its noise floor sooner (QPSK 45 dB over the floor, μ 0.02: MER over symbols
//!    600…2000 45.6 dB instead of 40.9; 47.5 without the equalizer).
//! 3. **Outlier guard**: no adaptation while a strobe in the delay line is 20 dB above the
//!    running input power, or the line 20 dB below it ([`EQ_OUTLIER`]): an impulse in the
//!    record, or the AGC catching up after it, would otherwise throw the taps away.
//! 4. **Divergence guard**: a non-finite output or tap, or a tap energy above
//!    [`EQ_MAX_TAP_ENERGY`] (μ too large), resets the taps to the centre spike and the mode
//!    to CMA; the resets are counted and reported.
//!
//! **Accuracy target** (unit tests, sa-gen RRC 0.35 at 25 dB S/N through the multipath
//! channel `h = [1, 0.4·e^{jπ/3}, 0.2]`, 12 000 symbols, 11 taps, μ 0.02): QPSK and QAM-16,
//! which do not lock without the equalizer (MER ≈ 7 dB), lock with it and gain more than
//! 10 dB of MER (measured ≈ 15.5 dB, to ≈ 23 dB), end in LMS (QPSK after ≈ 255 symbols,
//! QAM-16 ≈ 1800), the combined response `h ⊛ w` has its inter-symbol energy ≤ −20 dB
//! (measured −26 dB) and the taps match the channel's truncated zero-forcing inverse
//! (|cos| ≥ 0.95); on a clean signal the loss is below 0.5 dB (measured < 0.05 dB). Longer
//! filters converge much more slowly (see above).
//!
//! # Fades
//! [`FadeGuard`]: during a fade (raw strobe power 20 dB under its long-term level) the input
//! AGC is frozen and the taps are held, so the next burst is equalized at once (tested on
//! fades of 100…3000 symbols, 25…40 dB deep, slow fades, and on digital silence). A fade whose
//! strobes still carry a usable signal (gain-normalized MER within [`EQ_FADE_FOLLOW_DB`] of
//! the MER before it) is a lasting level drop and is followed after [`EQ_FADE_CHECK`] symbols
//! (tested on drops of 10…25 dB: the MER stays within 3 dB); a fade of noise only after
//! [`EQ_FADE_MAX`]. An impulse (strobes 10 dB over the long-term level) does not reach the AGC
//! and holds the taps (tested at 30…60 dB over the signal); a median power over the last
//! [`EQ_RISE_WINDOW`] strobes 6 dB up is a lasting rise. On a new level the input gain is set
//! from it at once (after a rise, once more a window later). A fade of noise taken as the
//! level after [`EQ_FADE_MAX`] keeps the taps ([`Equalizer::save`]); a rise of 10 dB or more
//! after it brings them back (tested on gaps of 9000…10 000 symbols: back after 40…64), and
//! one while still in CMA without them (a burst after a noise lead-in) restarts the
//! equalizer. Either way the carrier loop goes back to the AFC's offset and the clock
//! integrator to the entered rate, and with the AFC on the carrier is measured again on the
//! burst (tested at ±12 and 30 Hz behind a 2000-symbol lead-in, and a 15 Hz jump across a
//! 10 000-symbol gap). The new carrier is taken only when its X^M line on the burst is
//! clearly stronger than at the carrier in use and at the entered one (the AFC can pick a
//! wrong line through multipath). Outputs made while a held strobe is in the line, or in
//! the warm-up after a restart, are limited to [`EQ_OUT_CLAMP`] times the constellation for
//! storage and display.

use std::collections::VecDeque;

use sa_core::Complex32;
use sa_dsp::fir::C64;
use serde::{Deserialize, Serialize};

use super::Constellation;
use super::probe::{EqTraining, ProbeReport};

/// Fewest taps.
pub const EQ_TAPS_MIN: u32 = 3;
/// Most taps.
pub const EQ_TAPS_MAX: u32 = 63;
/// Default number of taps.
pub const EQ_TAPS_DEFAULT: u32 = 11;
/// Default step size μ.
pub const EQ_MU_DEFAULT: f64 = 0.02;
/// Largest step size μ.
pub const EQ_MU_MAX: f64 = 1.0;
/// Symbols of the running MER that decides CMA ↔ LMS.
pub const EQ_MER_WINDOW: f64 = 256.0;
/// Symbols at least in a mode before it changes.
pub const EQ_MIN_MODE_SYMBOLS: usize = 256;
/// LMS falls back to CMA this far below the switch threshold, dB.
pub const EQ_FALLBACK_DB: f64 = 3.0;
/// Strobes at the start (and after NonStop AutoReset) without adaptation, while the input
/// AGC settles.
pub const EQ_WARMUP: usize = 64;
/// Fade guard: a fade starts when the short-term raw strobe power drops this far below the
/// long-term reference (20 dB) …
pub const EQ_FADE_ENTER: f64 = 0.01;
/// … and ends when it is back within this (10 dB).
pub const EQ_FADE_LEAVE: f64 = 0.1;
/// Strobes of the short-term power average of the fade guard.
pub const EQ_FADE_SHORT: f64 = 4.0;
/// Strobes of the long-term reference power (and of its first mean).
pub const EQ_FADE_REF: f64 = 1024.0;
/// A fade longer than this many strobes is taken as a new level (the reference follows),
/// even when its strobes do not look like a usable signal (see [`EQ_FADE_CHECK`]).
pub const EQ_FADE_MAX: usize = 8192;
/// Faded outputs of the usable-signal check of a fade (a lasting level drop is followed
/// after this many strobes, then checked every [`EQ_FADE_CHECK_EVERY`]).
pub const EQ_FADE_CHECK: usize = 256;
/// Strobes between the usable-signal checks of a fade.
pub const EQ_FADE_CHECK_EVERY: usize = 32;
/// A fade is a lasting level drop when the gain-normalized MER of its outputs is at most this
/// far below the equalizer's MER before it, dB (and at least the CMA → LMS threshold).
pub const EQ_FADE_FOLLOW_DB: f64 = 6.0;
/// Strobes of the fade's raw power average (the level a lasting drop re-anchors on).
pub const EQ_FADE_LEVEL: f64 = 64.0;
/// Impulse: a raw strobe power above this times the fade guard's reference (10 dB).
pub const EQ_IMPULSE: f64 = 10.0;
/// Strobes of the window of the lasting-rise check (its median power, so a level step is
/// followed after half of it and an impulse shorter than half of it is not).
pub const EQ_RISE_WINDOW: usize = 32;
/// Strobes in a row back over the 10 dB mark that end a drop ([`FadeGuard::take_drop_end`]):
/// a fade a few dB under the mark flickers across it with the noise (8-PSK at Es/N0 14 dB,
/// 0.3 s at −12 dB: pieces of 200…400 strobes).
pub const EQ_DROP_HOLD: usize = 4 * EQ_RISE_WINDOW;
/// A lasting level rise: the median raw strobe power of the last [`EQ_RISE_WINDOW`] strobes
/// above this times the fade guard's reference (6 dB).
pub const EQ_RISE: f64 = 4.0;
/// A lasting rise at least this large (10 dB) while the equalizer is still blind (CMA)
/// restarts it (centre spike, new warm-up): its taps adapted on what came before, e.g. the
/// noise ahead of a burst.
pub const EQ_RESTART_RISE: f64 = 10.0;
/// Outlier guard: no adaptation while a strobe in the delay line has more than this times
/// the running mean input power (20 dB), or the line's mean power is this much below it.
pub const EQ_OUTLIER: f64 = 100.0;
/// The CMA → LMS threshold is at least this far above the decision-directed MER of noise
/// ([`super::noise_baseline`]), dB.
pub const EQ_NOISE_MARGIN_DB: f64 = 3.0;
/// LMS acquisition gear: μ starts this many times larger in LMS …
pub const EQ_LMS_BOOST: f64 = 4.0;
/// … and glides back to the entered μ over this many LMS symbols (geometrically, as the
/// loops' P-44 acquisition gears) …
pub const EQ_LMS_GEAR: usize = 4096;
/// … while the running MER is at least this far above the CMA → LMS threshold, dB (the
/// decisions are reliable; a marginal signal keeps the entered μ).
pub const EQ_LMS_BOOST_DB: f64 = 10.0;
/// Divergence: tap energy `Σ|w|²` above this (30 dB of gain on unit-power input).
pub const EQ_MAX_TAP_ENERGY: f64 = 1.0e3;
/// Stored and drawn outputs made while a held strobe (fade, impulse) is in the delay line are
/// limited to this many times the constellation's largest radius (the decisions and loops use
/// the unlimited output): the burst's first strobes after noise, still at the noise's gain,
/// would otherwise spike the display's autoscale.
pub const EQ_OUT_CLAMP: f32 = 4.0;
/// Most tap snapshots kept in a result (the interval doubles when they would be more).
pub const EQ_MAX_SNAPSHOTS: usize = 1024;
/// First interval between tap snapshots, symbols.
pub const EQ_SNAPSHOT_EVERY: usize = 64;
/// The input AGC runs at this fraction of the PLL speed's AGC step with the equalizer on.
pub const EQ_AGC_SLOW: f64 = 0.1;
/// Symbols of one block of the before / after MER fit ([`EqReport::mer_before_db`]).
pub const EQ_FIT_BLOCK: usize = 256;

/// Equalizer settings (part of [`super::DemodParams`]; sessions before P-46 load it off).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EqParams {
    /// `Equalizer` checkbox.
    pub enabled: bool,
    /// Number of taps (odd, [`EQ_TAPS_MIN`]…[`EQ_TAPS_MAX`]).
    pub taps: u32,
    /// Step size μ (normalized, (0, [`EQ_MU_MAX`]]).
    pub mu: f64,
    /// Training on a known probe (P-57…P-60, [`super::probe`]); sessions before it load
    /// `None` (blind).
    pub training: EqTraining,
}

impl Default for EqParams {
    fn default() -> Self {
        EqParams {
            enabled: false,
            taps: EQ_TAPS_DEFAULT,
            mu: EQ_MU_DEFAULT,
            training: EqTraining::None,
        }
    }
}

impl EqParams {
    /// Check the settings (only when enabled).
    pub fn check(&self) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        if !(EQ_TAPS_MIN..=EQ_TAPS_MAX).contains(&self.taps) || self.taps.is_multiple_of(2) {
            return Err(format!(
                "Equalizer Taps must be odd, {EQ_TAPS_MIN}…{EQ_TAPS_MAX} (got {})",
                self.taps
            ));
        }
        if !(self.mu.is_finite() && self.mu > 0.0 && self.mu <= EQ_MU_MAX) {
            return Err(format!(
                "Equalizer μ must be in (0, {EQ_MU_MAX}] (got {})",
                self.mu
            ));
        }
        Ok(())
    }

    /// Nearest valid tap count (odd, clamped).
    pub fn odd_taps(n: u32) -> u32 {
        let n = n.clamp(EQ_TAPS_MIN, EQ_TAPS_MAX);
        if n.is_multiple_of(2) { n + 1 } else { n }
    }
}

/// Lenient deserializer of [`EqParams`] (sessions): if the equalizer setting has a field of
/// the wrong type (`"taps": "x"`, `"mu": null`, a NaN μ saved as `null`) or is not an object,
/// the whole setting takes its defaults (off), so a damaged equalizer setting never loses the
/// rest of the window's state. Missing fields take their defaults; range errors are left to
/// the restore (odd taps, μ clamped).
pub fn deserialize_lenient<'de, D>(d: D) -> Result<EqParams, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = serde_json::Value::deserialize(d)?;
    Ok(serde_json::from_value(v).unwrap_or_default())
}

/// Adaptation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EqMode {
    /// Blind constant-modulus algorithm.
    Cma,
    /// Decision-directed LMS.
    Lms,
}

impl EqMode {
    /// UI / CLI name.
    pub fn name(self) -> &'static str {
        match self {
            EqMode::Cma => "CMA",
            EqMode::Lms => "LMS",
        }
    }
}

/// The taps at one moment of the run.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EqSnapshot {
    /// Stored symbol index the snapshot was taken at.
    pub symbol: usize,
    /// Mode at that symbol.
    pub mode: EqMode,
    /// Taps (`w_0` applies to the newest strobe; the centre tap is the reference).
    pub taps: Vec<Complex32>,
    /// Running decision-directed MER, dB.
    pub mer_db: f64,
}

/// What the equalizer did during a demodulation ([`super::DemodResult::eq`]).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EqReport {
    /// Taps and μ used.
    pub params: EqParams,
    /// Final taps.
    pub taps: Vec<Complex32>,
    /// Final mode.
    pub mode: EqMode,
    /// Stored symbol at which it first switched to LMS.
    pub lms_from: Option<usize>,
    /// Divergence resets (taps back to the centre spike).
    pub resets: usize,
    /// Stored symbol of the last reset.
    pub last_reset: Option<usize>,
    /// MER of the strobes before the equalizer, dB: per block of [`EQ_FIT_BLOCK`] symbols
    /// the best complex gain fit of the derotated centre-tap input onto the decisions
    /// (`Σ|a|² / Σ|c·u − a|²`), over the statistics region of the run.
    pub mer_before_db: f64,
    /// MER of the equalizer's output by the same fit, dB.
    pub mer_after_db: f64,
    /// Taps over the run, every few symbols ([`EqReport::at`]).
    pub snapshots: Vec<EqSnapshot>,
    /// The probe training (P-57…P-60), `None` without training.
    pub probe: Option<ProbeReport>,
}

impl EqReport {
    /// MER gain of the equalizer, dB.
    pub fn gain_db(&self) -> f64 {
        self.mer_after_db - self.mer_before_db
    }

    /// The snapshot shown at stored symbol `n` (playback): the last one at or before `n`,
    /// else the first.
    pub fn at(&self, n: usize) -> Option<&EqSnapshot> {
        let k = self.snapshots.partition_point(|s| s.symbol <= n);
        self.snapshots.get(k.saturating_sub(1))
    }
}

/// One strobe in the delay line.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct EqTap {
    /// Gain-normalized strobe.
    pub x: C64,
    /// Gain-normalized half-symbol sample before it (clock lock indicator).
    pub xm: C64,
    /// Digital silence.
    pub silent: bool,
    /// Strobe time (synchronizer samples).
    pub t: f64,
    /// Timing error of the clock loop at this strobe.
    pub e_t: f32,
    /// A strobe of the record (not the zeros of an empty line or of the end-of-pass
    /// padding).
    pub real: bool,
    /// Taken during a fade or an impulse ([`FadeGuard`]): no adaptation while it is in the line.
    pub faded: bool,
    /// An M-PSK's residual carrier removed from `x` (gain-normalized, not derotated; 0 when
    /// none was removed): the display adds it back (P-12 follow-up).
    pub resid: C64,
}

/// Streaming equalizer state (see the module docs).
#[derive(Debug, Clone)]
pub struct Equalizer {
    w: Vec<C64>,
    line: VecDeque<EqTap>,
    mu: f64,
    r2: f64,
    mode: EqMode,
    in_mode: usize,
    err: f64,
    refp: f64,
    mer_init: bool,
    switch_db: f64,
    resets: usize,
    /// Running mean input power (outlier guard), `None` before the first strobe.
    pin: Option<f64>,
    /// Active strobes seen (the warm-up, [`EQ_WARMUP`]) and their power sum.
    warm: usize,
    psum: f64,
    /// The state kept over a long fade of noise ([`Equalizer::save`]).
    saved: Option<Box<EqSaved>>,
    /// Restarts so far (taps back to the centre spike: a divergence or a reset), the
    /// acquisition counter of the probe training ([`super::probe`]) starts over on each.
    generation: u64,
}

/// Equalizer state kept over a long fade of noise: taps, mode, running MER, input power.
#[derive(Debug, Clone)]
struct EqSaved {
    w: Vec<C64>,
    mode: EqMode,
    err: f64,
    refp: f64,
    mer_init: bool,
    pin: Option<f64>,
}

/// MER (dB) at which decisions on `c` are reliable enough for decision-directed
/// adaptation: the larger of `20·log10(3/d_min)` (an RMS error of a third of the minimum
/// point distance, ≈ 4 % of wrong decisions with Gaussian errors, which DD-LMS tolerates)
/// and the decision-directed MER of noise ([`super::noise_baseline`]) +
/// [`EQ_NOISE_MARGIN_DB`]: BPSK 3.6, QPSK 6.9, PSK-8 11.9, QAM-16 13.5, QAM-32 16.5,
/// QAM-64 19.75 dB. The CMA → LMS switch of the [`Equalizer`] ([`Equalizer::switch_db`])
/// and the blind → decision-directed switch of the ISD corrector
/// ([`crate::isd::IsdSession`]) share it.
pub fn dd_switch_db(c: &Constellation) -> f64 {
    let d = f64::from(c.min_distance()) / 3.0;
    let (_, base_mer) = super::noise_baseline(c);
    (10.0 * (1.0 / (d * d).max(1e-12)).log10()).max(base_mer + EQ_NOISE_MARGIN_DB)
}

impl Equalizer {
    /// New equalizer with `taps` taps (made odd and clamped) and step `mu` for decisions on
    /// `c`, starting at the centre spike in CMA.
    pub fn new(taps: u32, mu: f64, c: &Constellation) -> Equalizer {
        let n = EqParams::odd_taps(taps) as usize;
        let mut e = Equalizer {
            w: vec![C64::new(0.0, 0.0); n],
            line: VecDeque::with_capacity(n + 1),
            mu: if mu.is_finite() && mu > 0.0 {
                mu.min(EQ_MU_MAX)
            } else {
                EQ_MU_DEFAULT
            },
            r2: c.cma_radius(),
            mode: EqMode::Cma,
            in_mode: 0,
            err: 0.0,
            refp: 0.0,
            mer_init: false,
            switch_db: dd_switch_db(c),
            resets: 0,
            pin: None,
            warm: 0,
            psum: 0.0,
            saved: None,
            generation: 0,
        };
        e.reset_taps();
        e.clear();
        e
    }

    /// Number of taps.
    pub fn len(&self) -> usize {
        self.w.len()
    }

    /// Always `false` (at least [`EQ_TAPS_MIN`] taps).
    pub fn is_empty(&self) -> bool {
        self.w.is_empty()
    }

    /// The reference delay (centre tap index).
    pub fn delay(&self) -> usize {
        self.w.len() / 2
    }

    /// Current mode.
    pub fn mode(&self) -> EqMode {
        self.mode
    }

    /// MER threshold of the CMA → LMS switch, dB.
    pub fn switch_db(&self) -> f64 {
        self.switch_db
    }

    /// Divergence resets so far.
    pub fn resets(&self) -> usize {
        self.resets
    }

    /// The step size now: μ, or in the LMS acquisition gear up to μ × [`EQ_LMS_BOOST`].
    fn mu_now(&self) -> f64 {
        if self.mode != EqMode::Lms || self.in_mode >= EQ_LMS_GEAR {
            return self.mu;
        }
        // NaN (no MER yet) is no boost.
        let strong = self.mer_db() >= self.switch_db + EQ_LMS_BOOST_DB;
        if !strong {
            return self.mu;
        }
        let f = self.in_mode as f64 / EQ_LMS_GEAR as f64;
        (self.mu * EQ_LMS_BOOST.powf(1.0 - f)).min(EQ_MU_MAX.max(self.mu))
    }

    /// Running decision-directed MER, dB (NaN before the first symbol).
    pub fn mer_db(&self) -> f64 {
        if !self.mer_init {
            f64::NAN
        } else if self.err > 0.0 {
            10.0 * (self.refp / self.err).log10()
        } else {
            f64::INFINITY
        }
    }

    /// Taps as `f32`.
    pub fn taps(&self) -> Vec<Complex32> {
        self.w
            .iter()
            .map(|w| Complex32::new(w.re as f32, w.im as f32))
            .collect()
    }

    /// Taps (`f64`).
    pub fn taps64(&self) -> &[C64] {
        &self.w
    }

    /// Taps back to the centre spike.
    fn reset_taps(&mut self) {
        self.w.iter_mut().for_each(|w| *w = C64::new(0.0, 0.0));
        let d = self.delay();
        self.w[d] = C64::new(1.0, 0.0);
    }

    /// After a divergence: centre spike, CMA, running MER cleared.
    fn restart(&mut self) {
        self.generation += 1;
        self.reset_taps();
        self.mode = EqMode::Cma;
        self.in_mode = 0;
        self.mer_init = false;
        self.err = 0.0;
        self.refp = 0.0;
    }

    /// Keep the current state (a fade of noise is taken as the new level after
    /// [`EQ_FADE_MAX`]; the taps, held over the fade, are the last burst's). Dropped once the
    /// equalizer reaches LMS on its own.
    pub fn save(&mut self) {
        self.saved = Some(Box::new(EqSaved {
            w: self.w.clone(),
            mode: self.mode,
            err: self.err,
            refp: self.refp,
            mer_init: self.mer_init,
            pin: self.pin,
        }));
    }

    /// Back to the [`Self::save`]d state (the burst after the long fade); `false` without one.
    pub fn restore(&mut self) -> bool {
        let Some(s) = self.saved.take() else {
            return false;
        };
        self.w = s.w;
        self.mode = s.mode;
        self.in_mode = 0;
        self.err = s.err;
        self.refp = s.refp;
        self.mer_init = s.mer_init;
        self.pin = s.pin;
        true
    }

    /// Full reset (NonStop AutoReset, with the AGC; a burst after a noise lead-in):
    /// [`Self::restart`] and a new warm-up. A [`Self::save`]d state stays.
    pub fn reset(&mut self) {
        self.restart();
        self.pin = None;
        self.warm = 0;
        self.psum = 0.0;
    }

    /// Index of the largest tap (the equalizer's actual reference delay; the centre unless
    /// the CMA settled on another one).
    pub fn main_tap(&self) -> usize {
        let mut best = (self.delay(), 0.0);
        for (i, w) in self.w.iter().enumerate() {
            if w.norm_sqr() > best.1 {
                best = (i, w.norm_sqr());
            }
        }
        best.0
    }

    /// Scale the strobes in the delay line by `k` (the input gain changed at once on a new
    /// level: the line stays consistent with the strobes that follow).
    pub(crate) fn scale_line(&mut self, k: f64) {
        for t in &mut self.line {
            t.x *= k;
            t.xm *= k;
        }
    }

    /// A strobe held as a fade or an impulse is in the delay line (the output is not the
    /// signal's).
    pub(crate) fn held(&self) -> bool {
        self.line.iter().any(|t| t.faded)
    }

    /// Empty the delay line (zeros: a new pass of the record).
    pub fn clear(&mut self) {
        self.line.clear();
        for _ in 0..self.w.len() {
            self.line.push_back(EqTap::default());
        }
    }

    /// Shift a new strobe in (index 0 is the newest).
    pub(crate) fn push(&mut self, tap: EqTap) {
        let p = tap.x.norm_sqr();
        if tap.real && !tap.silent && !tap.faded && p.is_finite() && p > 0.0 {
            self.warm += 1;
            if self.warm <= EQ_WARMUP {
                // The mean over the warm-up, then a running mean without the outliers.
                self.psum += p;
                self.pin = Some(self.psum / self.warm as f64);
            } else if let Some(m) = self.pin
                && p <= EQ_OUTLIER * m
            {
                self.pin = Some(m + (p - m) / EQ_MER_WINDOW);
            }
        }
        self.line.push_front(tap);
        self.line.truncate(self.w.len());
    }

    /// The delay line entry `i` strobes back (0 = newest).
    pub(crate) fn entry(&self, i: usize) -> Option<&EqTap> {
        self.line.get(i)
    }

    /// Mutable newest entry (to record its timing error after the clock loop).
    pub(crate) fn newest_mut(&mut self) -> Option<&mut EqTap> {
        self.line.front_mut()
    }

    /// The strobes of the delay line (index 0 the newest) into `out`.
    pub(crate) fn line_x(&self, out: &mut Vec<C64>) {
        out.clear();
        out.extend(self.line.iter().map(|t| t.x));
    }

    /// The taps may adapt on the delay line now: after the warm-up, no strobe of a fade in
    /// the line, no outlier (a strobe 20 dB above the running input power, or the line
    /// 20 dB below it). The guards of [`Self::adapt`], also used by the probe training.
    pub(crate) fn can_adapt(&self) -> bool {
        if self.warm < EQ_WARMUP || self.line.iter().any(|t| t.faded) {
            return false;
        }
        let p: f64 = self.line.iter().map(|t| t.x.norm_sqr()).sum();
        !self.pin.is_some_and(|m| {
            self.line.iter().any(|t| t.x.norm_sqr() > EQ_OUTLIER * m)
                || p < m * self.w.len() as f64 / EQ_OUTLIER
        })
    }

    /// Restarts so far (divergences and resets: the taps back to the centre spike).
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// Data-aided normalized LMS step on a known symbol (probe training, P-58): the delay
    /// line `x` that made an output, the derotation `rot` it had and the reference `a` (in
    /// the derotated domain). Returns `true` on divergence (taps reset as in [`Self::adapt`]).
    pub(crate) fn train(&mut self, x: &[C64], rot: C64, a: C64, mu: f64) -> bool {
        let y: C64 = self.w.iter().zip(x).map(|(w, x)| w * x).sum();
        let p: f64 = x.iter().map(|v| v.norm_sqr()).sum();
        let e = (y * rot - a) * rot.conj();
        let step = mu / (p + 1e-9);
        let mut energy = 0.0;
        for (w, v) in self.w.iter_mut().zip(x) {
            *w -= e * v.conj() * step;
            energy += w.norm_sqr();
        }
        if !(y.re.is_finite() && y.im.is_finite())
            || !energy.is_finite()
            || energy > EQ_MAX_TAP_ENERGY
        {
            self.resets += 1;
            self.restart();
            return true;
        }
        false
    }

    /// After a probe training: decision-directed LMS from here (the gear of a new LMS
    /// phase, the running MER kept).
    pub(crate) fn force_lms(&mut self) {
        if self.mode != EqMode::Lms {
            self.mode = EqMode::Lms;
            self.in_mode = 0;
            self.saved = None;
        }
    }

    /// Outputs `(y, y_w)`: the filtered strobes and the filtered half-symbol samples.
    pub fn output(&self) -> (C64, C64) {
        let mut y = C64::new(0.0, 0.0);
        let mut yw = C64::new(0.0, 0.0);
        for (w, e) in self.w.iter().zip(&self.line) {
            y += w * e.x;
            yw += w * e.xm;
        }
        (y, yw)
    }

    /// Adapt the taps after output `y`, derotated by the unit `rot = e^{−jθ}` onto decision
    /// `a`; updates the running MER and the mode. Returns `true` on divergence (the taps
    /// were reset to the centre spike and the mode to CMA).
    pub fn adapt(&mut self, y: C64, rot: C64, a: Complex32) -> bool {
        // Outlier guard: an impulse in the delay line would throw the taps away, and a deep
        // fade (the AGC catching up after one) would blow the CMA gain up; hold the taps
        // while either passes (the MER and the mode stay too).
        // Warm-up: the input AGC (and its power watchdog) settles first; CMA's error grows
        // with the cube of the level, so a level far from 1 would throw the taps away.
        if !self.can_adapt() {
            return false;
        }
        let p: f64 = self.line.iter().map(|t| t.x.norm_sqr()).sum();
        let a = C64::new(f64::from(a.re), f64::from(a.im));
        let z = y * rot;
        let ed = z - a;
        // Running MER (EMA over EQ_MER_WINDOW symbols).
        let (e2, r2) = (ed.norm_sqr(), a.norm_sqr());
        if self.mer_init {
            let k = 1.0 / EQ_MER_WINDOW;
            self.err += k * (e2 - self.err);
            self.refp += k * (r2 - self.refp);
        } else if e2.is_finite() {
            self.err = e2;
            self.refp = r2;
            self.mer_init = true;
        }
        let e = match self.mode {
            EqMode::Cma => y * (y.norm_sqr() - self.r2),
            // Decision error rotated back into the equalizer's domain.
            EqMode::Lms => ed * rot.conj(),
        };
        let step = self.mu_now() / (p + 1e-9);
        let mut energy = 0.0;
        for (w, t) in self.w.iter_mut().zip(&self.line) {
            *w -= e * t.x.conj() * step;
            energy += w.norm_sqr();
        }
        if !(y.re.is_finite() && y.im.is_finite())
            || !energy.is_finite()
            || energy > EQ_MAX_TAP_ENERGY
        {
            self.resets += 1;
            self.restart();
            return true;
        }
        self.in_mode += 1;
        let mer = self.mer_db();
        match self.mode {
            EqMode::Cma if self.in_mode >= EQ_MIN_MODE_SYMBOLS && mer >= self.switch_db => {
                self.mode = EqMode::Lms;
                self.saved = None;
                self.in_mode = 0;
            }
            EqMode::Lms
                if self.in_mode >= EQ_MIN_MODE_SYMBOLS && mer < self.switch_db - EQ_FALLBACK_DB =>
            {
                self.mode = EqMode::Cma;
                self.in_mode = 0;
            }
            _ => {}
        }
        false
    }
}

/// Fade guard of the equalizer (P-46). The input AGC (and its power watchdog) would bring
/// the noise of a fade to unit power within ≈ 32 symbols; the equalizer would then adapt on
/// noise and the returning burst would hit the raised gain. The guard compares the short-term
/// power of the *raw* strobes (before the AGC) with a slow long-term reference that does not
/// follow fades or impulses:
/// * **Fade**: in at −20 dB, out at −10 dB. During a fade the AGC is frozen (the gain stays
///   the burst's), the taps and the outlier guard's running power are held, so the next burst
///   is equalized at once. A fade that still carries a usable signal is a lasting level drop:
///   every 32 strobes after [`EQ_FADE_CHECK`] the gain-normalized decision-directed MER of
///   the faded outputs ([`FadeGuard::observe`]) is checked, and once it reaches the
///   equalizer's MER before the fade less [`EQ_FADE_FOLLOW_DB`] (at least the CMA → LMS
///   threshold) the reference re-anchors on the new level and the AGC follows. A fade of
///   noise only is followed after [`EQ_FADE_MAX`] strobes.
/// * **Impulse**: a strobe more than [`EQ_IMPULSE`] (10 dB) above the reference does not
///   reach the AGC (nor its watchdog), the short-term power or the reference, and the taps
///   are held while it is in the line.
/// * **Rise**: the median raw power of the last [`EQ_RISE_WINDOW`] strobes more than
///   [`EQ_RISE`] (6 dB) above the reference is a lasting level rise (a step up, a burst after
///   noise): the reference re-anchors on the newest half of the window, and once more on
///   the next full window.
/// * **Lasting drop**: a median power of the last [`EQ_RISE_WINDOW`] strobes more than
///   10 dB ([`EQ_FADE_LEAVE`]) under the reference for [`EQ_FADE_MAX`] strobes in a row
///   (out of a fade) is a new, lower level: the reference follows it quietly (no rescale, the
///   taps are not saved). A noise gap 10…20 dB under a burst is no fade and never followed
///   by the reference otherwise, so the next burst was no rise (P-12: a burst after noise is
///   acquired again).
///
/// The first reference is the mean of the first strobes without those more than
/// [`EQ_IMPULSE`] above their median (an impulse at the start does not set it).
#[derive(Debug, Clone, Default)]
pub(crate) struct FadeGuard {
    refp: Option<f64>,
    first: Vec<f64>,
    short: Option<f64>,
    held: usize,
    fading: bool,
    /// Raw power of the fade (EMA over [`EQ_FADE_LEVEL`] strobes).
    level: f64,
    /// Faded outputs (the last [`EQ_FADE_CHECK`]) and the strobes since the last check.
    zs: VecDeque<Complex32>,
    since: usize,
    /// The last strobe was an impulse.
    spike: bool,
    /// Raw powers of the last [`EQ_RISE_WINDOW`] strobes (the lasting-rise check).
    ring: VecDeque<f64>,
    /// After a rise: the level is measured again on the next full window (the rise is found
    /// on the burst's leading edge).
    refine: bool,
    /// Raw power of the new level of the last re-anchor, its ratio to the old reference and
    /// whether it is a fade of noise taken as a level ([`EQ_FADE_MAX`]), until taken.
    rescale: Option<(f64, f64, bool)>,
    /// Strobes in a row out of a fade whose window median is more than 10 dB under the
    /// reference, and their raw power (EMA over [`EQ_FADE_LEVEL`] strobes): the lasting drop.
    low: usize,
    low_level: f64,
    /// The reference follows a level of noise or a lasting drop (a fade of noise after
    /// [`EQ_FADE_MAX`], a lasting drop): until the next rise or a carrier lock the strobes are most likely a
    /// gap's ([`FadeGuard::dropped`]).
    quiet: bool,
    /// The current drop (a fade or a counted lasting drop, until both have ended for
    /// [`EQ_DROP_HOLD`] strobes in a row): its strobes down, the sum of their raw powers
    /// (impulses left out), the strobes in a row back up and the reference at its start (the
    /// reference creeps down during a long drop whose short-term power crosses the 10 dB
    /// mark now and then).
    drop_run: Option<(usize, f64, usize, f64)>,
    /// A drop ended with the signal back within 10 dB of the reference (not followed by
    /// the reference): `(its strobes, the reference at its start over its mean raw power)`,
    /// until taken.
    drop_end: Option<(usize, f64)>,
}

impl FadeGuard {
    /// The last drop that ended back at the reference's level (a fade, or a gap 10…20 dB
    /// under the burst that was not followed as a lasting drop, neither of which re-anchors
    /// the reference, so the next burst is no rise): `(its strobes, the reference at its
    /// start over its mean raw power)`; taken once (P-12: the AFC measures a burst after a gap
    /// again).
    pub fn take_drop_end(&mut self) -> Option<(usize, f64)> {
        self.drop_end.take()
    }

    /// In a fade now.
    pub fn fading(&self) -> bool {
        self.fading
    }

    /// The last strobe was an impulse.
    pub fn spike(&self) -> bool {
        self.spike
    }

    /// In a fade, counting a lasting drop, or at a level of noise or a lasting drop taken as
    /// the reference (until the next rise or a carrier lock, [`Self::clear_quiet`]): the strobes are most likely of a gap or a fade,
    /// whose carrier lines are not the signal's (P-12: the AFC's re-check takes no new
    /// carrier from them on its strength alone).
    pub fn dropped(&self) -> bool {
        self.fading || self.low > 0 || self.quiet
    }

    /// The carrier locked: a level taken as noise or a lasting drop is the signal's after all
    /// (it got weaker, or a burst returned less than [`EQ_RISE`] over the gap), so the strobes
    /// are no longer a gap's ([`Self::dropped`]).
    pub fn clear_quiet(&mut self) {
        self.quiet = false;
    }

    /// After a re-anchor on a new level: `(its raw strobe power, its ratio to the old
    /// reference, a fade of noise taken as the level after EQ_FADE_MAX)` (the input gain
    /// becomes the inverse square root of the power at once); taken once.
    pub fn take_rescale(&mut self) -> Option<(f64, f64, bool)> {
        self.rescale.take()
    }

    /// Re-anchor the reference on the level `lvl` and leave a fade.
    fn anchor(&mut self, lvl: f64) {
        self.refine = false;
        let lvl = lvl.max(1e-300);
        let ratio = self.refp.map_or(1.0, |r| lvl / r.max(1e-300));
        self.rescale = Some((lvl, ratio, false));
        self.refp = Some(lvl);
        self.ring.clear();
        self.fading = false;
        self.zs.clear();
        self.low = 0;
        self.quiet = false;
        self.drop_run = None;
    }

    /// Add the raw power of an active strobe; returns `true` when the guard's state changed in
    /// a way that should restart the AGC watchdog (a fade began or ended, a new level).
    pub fn update(&mut self, p: f64) -> bool {
        let changed = self.update_level(p);
        if let Some(r) = self.refp
            && p.is_finite()
            && p >= 0.0
            && !self.spike
        {
            // Once in a drop (a fade, or a counted lasting drop), the signal is back when its
            // short-term power has stayed within 10 dB of the reference at the drop's start for
            // [`EQ_DROP_HOLD`] strobes in a row: the reference creeps down during a long noise
            // gap whose short-term power crosses the 10 dB mark now and then (8-PSK at Es/N0
            // 12 dB, a 3 s gap: the drop had "ended" 0.8 s before the burst), and a fade a few
            // dB under the mark flickers across it with the noise.
            let short = self.short.unwrap_or(p);
            match self.drop_run.as_mut() {
                Some((n, sum, up, r0)) => {
                    if short < EQ_FADE_LEAVE * *r0 {
                        *n += 1;
                        *sum += p;
                        *up = 0;
                    } else {
                        *up += 1;
                        if *up >= EQ_DROP_HOLD {
                            let mean = (*sum / *n as f64).max(1e-300);
                            self.drop_end = Some((*n, *r0 / mean));
                            self.drop_run = None;
                        }
                    }
                }
                None if self.fading || self.low > 0 => self.drop_run = Some((1, p, 0, r)),
                None => {}
            }
        }
        changed
    }

    /// [`Self::update`] without the drop's bookkeeping.
    fn update_level(&mut self, p: f64) -> bool {
        if !(p.is_finite() && p >= 0.0) {
            return false;
        }
        let Some(r) = self.refp else {
            self.first.push(p);
            if self.first.len() >= EQ_FADE_REF as usize / 16 {
                let mut v = self.first.clone();
                v.sort_by(f64::total_cmp);
                let med = v[v.len() / 2];
                let kept: Vec<f64> = v.into_iter().filter(|&x| x <= EQ_IMPULSE * med).collect();
                self.refp = Some(kept.iter().sum::<f64>() / kept.len().max(1) as f64);
                self.short = Some(med);
                self.first = Vec::new();
            }
            return false;
        };
        self.ring.push_back(p);
        if self.ring.len() > EQ_RISE_WINDOW {
            self.ring.pop_front();
        }
        if self.ring.len() == EQ_RISE_WINDOW {
            let mut v: Vec<f64> = self.ring.iter().copied().collect();
            let (_, &mut med, _) = v.select_nth_unstable_by(EQ_RISE_WINDOW / 2, f64::total_cmp);
            let rise = med > EQ_RISE * r;
            if rise || self.refine {
                // A lasting rise: a new level, from the newest half without impulses (then
                // once more from the next full window).
                let skip = if rise { EQ_RISE_WINDOW / 2 } else { 0 };
                let new: Vec<f64> = self
                    .ring
                    .iter()
                    .skip(skip)
                    .copied()
                    .filter(|&x| x <= EQ_IMPULSE * med)
                    .collect();
                let lvl = new.iter().sum::<f64>() / new.len().max(1) as f64;
                // A rise out of a drop over a reference that crept down during it (the burst
                // after a long noise gap): the drop ends there, unless the rise is a restart's
                // ([`EQ_RESTART_RISE`], which the caller handles as a burst after noise).
                if rise
                    && lvl < EQ_RESTART_RISE * r
                    && let Some((n, sum, _, r0)) = self.drop_run
                {
                    self.drop_end = Some((n, r0 / (sum / n as f64).max(1e-300)));
                }
                self.anchor(lvl);
                self.refine = rise;
                self.short = Some(lvl);
                self.spike = false;
                return true;
            }
            // Counted out of a fade only (a fade 20 dB down keeps its own handling); a fade
            // of a few strobes within the drop does not restart the count.
            if !self.fading && med < EQ_FADE_LEAVE * r {
                self.low_level = if self.low == 0 {
                    med
                } else {
                    self.low_level + (p - self.low_level) / EQ_FADE_LEVEL
                };
                self.low += 1;
                if self.low >= EQ_FADE_MAX {
                    // A lasting drop: the reference follows it (no rescale; see the type's
                    // docs).
                    let lvl = self.low_level.max(1e-300);
                    self.refp = Some(lvl);
                    self.short = Some(lvl);
                    self.zs.clear();
                    self.ring.clear();
                    self.low = 0;
                    self.quiet = true;
                    self.drop_run = None;
                    return false;
                }
            } else if !self.fading {
                self.low = 0;
            }
        }
        self.spike = p > EQ_IMPULSE * r;
        if self.spike {
            return false;
        }
        let short = match self.short {
            Some(v) => v + (p - v) / EQ_FADE_SHORT,
            None => p,
        };
        self.short = Some(short);
        let was = self.fading;
        if self.fading {
            self.held += 1;
            self.level += (p - self.level) / EQ_FADE_LEVEL;
            if short > EQ_FADE_LEAVE * r {
                self.fading = false;
            } else if self.held >= EQ_FADE_MAX {
                // A new level: follow it (most likely noise: the caller keeps the taps).
                self.anchor(self.level);
                self.quiet = true;
                if let Some(r) = &mut self.rescale {
                    r.2 = true;
                }
            }
        } else if short < EQ_FADE_ENTER * r {
            self.fading = true;
            self.held = 0;
            self.level = p;
            self.zs.clear();
            self.since = 0;
        }
        if !self.fading && short >= EQ_FADE_LEAVE * r {
            self.refp = Some(r + (p - r) / EQ_FADE_REF);
        }
        was != self.fading
    }

    /// Add the equalized, derotated output `z` of a faded strobe (decisions on `c`); `need_db`
    /// is the MER that makes the faded signal usable. Returns `true` when the fade is taken as
    /// a lasting level drop (the reference re-anchors, the fade ends).
    pub fn observe(&mut self, z: Complex32, c: &Constellation, need_db: f64) -> bool {
        if !self.fading || !(z.re.is_finite() && z.im.is_finite()) {
            return false;
        }
        self.zs.push_back(z);
        if self.zs.len() > EQ_FADE_CHECK {
            self.zs.pop_front();
        }
        self.since += 1;
        if self.zs.len() < EQ_FADE_CHECK || self.since < EQ_FADE_CHECK_EVERY {
            return false;
        }
        self.since = 0;
        if faded_mer_db(&self.zs, c) >= need_db {
            self.anchor(self.level);
            self.short = Some(self.level);
            return true;
        }
        false
    }
}

/// Decision-directed MER of `zs` scaled to the constellation's mean power, dB.
fn faded_mer_db(zs: &VecDeque<Complex32>, c: &Constellation) -> f64 {
    let pts = c.points();
    let pc = pts.iter().map(|p| f64::from(p.norm_sqr())).sum::<f64>() / pts.len().max(1) as f64;
    let pz = zs.iter().map(|z| f64::from(z.norm_sqr())).sum::<f64>() / zs.len().max(1) as f64;
    if !(pz > 0.0 && pz.is_finite()) {
        return f64::NEG_INFINITY;
    }
    let g = (pc / pz).sqrt() as f32;
    let (mut e, mut s) = (0.0f64, 0.0f64);
    for z in zs {
        let v = z * g;
        let a = c.point(c.decide(v));
        e += f64::from((v - a).norm_sqr());
        s += f64::from(a.norm_sqr());
    }
    if e > 0.0 {
        10.0 * (s / e).log10()
    } else {
        f64::INFINITY
    }
}

/// Before / after MER accumulator of the equalizer ([`EqReport::mer_before_db`]): per block
/// of [`EQ_FIT_BLOCK`] symbols the residual of the best complex gain fit `c·u ≈ a`.
#[derive(Debug, Clone, Default)]
pub(crate) struct EqFit {
    aa: f64,
    au: [C64; 2],
    uu: [f64; 2],
    n: usize,
    /// Totals of the closed blocks: reference power, residual before, residual after.
    tot: (f64, f64, f64),
}

impl EqFit {
    /// Add one symbol: decision `a`, derotated input `u` (before) and output `z` (after).
    pub fn add(&mut self, a: Complex32, u: C64, z: Complex32) {
        let a = C64::new(f64::from(a.re), f64::from(a.im));
        let z = C64::new(f64::from(z.re), f64::from(z.im));
        if !(u.re.is_finite() && u.im.is_finite() && z.re.is_finite() && z.im.is_finite()) {
            return;
        }
        self.aa += a.norm_sqr();
        for (k, v) in [u, z].into_iter().enumerate() {
            self.au[k] += a * v.conj();
            self.uu[k] += v.norm_sqr();
        }
        self.n += 1;
        if self.n >= EQ_FIT_BLOCK {
            self.tot = self.totals();
            *self = EqFit {
                tot: self.tot,
                ..EqFit::default()
            };
        }
    }

    /// Totals including the open block.
    fn totals(&self) -> (f64, f64, f64) {
        let res = |k: usize| {
            if self.uu[k] > 0.0 {
                (self.aa - self.au[k].norm_sqr() / self.uu[k]).max(0.0)
            } else {
                self.aa
            }
        };
        (
            self.tot.0 + self.aa,
            self.tot.1 + res(0),
            self.tot.2 + res(1),
        )
    }

    /// `(before, after)` MER in dB (NaN without symbols).
    pub fn mer_db(&self) -> (f64, f64) {
        let (r, b, a) = self.totals();
        let db = |e: f64| {
            if r <= 0.0 {
                f64::NAN
            } else if e > 0.0 {
                10.0 * (r / e).log10()
            } else {
                f64::INFINITY
            }
        };
        (db(b), db(a))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phaseplane::ConstellationKind;

    #[test]
    fn params_check_and_odd_taps() {
        let mut p = EqParams::default();
        assert!(p.check().is_ok());
        p.enabled = true;
        assert!(p.check().is_ok());
        for bad in [1, 2, 12, 65] {
            p.taps = bad;
            assert!(p.check().is_err(), "taps {bad}");
        }
        p.taps = 63;
        assert!(p.check().is_ok());
        for bad in [0.0, -0.1, 1.5, f64::NAN, f64::INFINITY] {
            p.mu = bad;
            assert!(p.check().is_err(), "mu {bad}");
        }
        assert_eq!(EqParams::odd_taps(0), 3);
        assert_eq!(EqParams::odd_taps(12), 13);
        assert_eq!(EqParams::odd_taps(64), 63);
        // A disabled equalizer is never checked.
        p.enabled = false;
        assert!(p.check().is_ok());
    }

    /// A damaged session equalizer setting falls back to its defaults as a whole; the rest of
    /// the parameters stay; missing fields take their defaults.
    #[test]
    fn lenient_session_values() {
        use crate::phaseplane::DemodParams;
        let base = serde_json::to_value(DemodParams {
            br: 2400.0,
            ..DemodParams::default()
        })
        .unwrap();
        for (eq, want) in [
            (
                serde_json::json!({"enabled": true, "taps": "x", "mu": null}),
                EqParams::default(),
            ),
            (
                serde_json::json!({"enabled": "yes", "taps": 21, "mu": 0.05}),
                EqParams::default(),
            ),
            (
                serde_json::json!({"enabled": true, "taps": 22}),
                EqParams {
                    enabled: true,
                    taps: 22,
                    ..EqParams::default()
                },
            ),
            (serde_json::json!(5), EqParams::default()),
            (serde_json::json!(null), EqParams::default()),
            (
                serde_json::json!({"taps": -3, "mu": "0.1"}),
                EqParams::default(),
            ),
        ] {
            let mut v = base.clone();
            v["eq"] = eq.clone();
            let p: DemodParams = serde_json::from_value(v).unwrap_or_else(|e| panic!("{eq}: {e}"));
            assert_eq!(p.eq, want, "{eq}");
            assert_eq!(p.br, 2400.0);
        }
    }

    /// Fade guard: a fade is found 20 dB down and left 10 dB down; noise spikes in the fade do
    /// not end it; impulses are flagged and do not raise the reference; a lasting new level
    /// is followed (and the gain told) after EQ_FADE_MAX strobes.
    #[test]
    fn fade_guard_states() {
        let mut g = FadeGuard::default();
        for _ in 0..200 {
            assert!(!g.update(1.0));
        }
        assert_eq!(g.take_rescale(), None);
        // An impulse: flagged, no fade, the reference stays.
        g.update(1e6);
        assert!(g.spike());
        g.update(1.0);
        assert!(!g.spike());
        assert!(!g.fading());
        // A fade to −30 dB: in within a few strobes.
        let mut n = 0;
        while !g.fading() {
            g.update(1e-3);
            n += 1;
            assert!(n < 20, "{n}");
        }
        // A noise spike of −12 dB does not end it, the signal does.
        for _ in 0..3 {
            g.update(0.06);
        }
        assert!(g.fading());
        for _ in 0..10 {
            g.update(1.0);
        }
        assert!(!g.fading());
        assert_eq!(g.take_rescale(), None);
        // A new level 30 dB down for good: followed after EQ_FADE_MAX strobes.
        for _ in 0..EQ_FADE_MAX + 100 {
            g.update(1e-3);
        }
        assert!(!g.fading());
        let (k, ratio, noise) = g.take_rescale().expect("re-anchored");
        assert!(noise);
        assert!((k / 1e-3 - 1.0).abs() < 0.01, "{k}");
        assert!((ratio / 1e-3 - 1.0).abs() < 0.05, "{ratio}");
        for _ in 0..100 {
            g.update(1e-3);
        }
        assert!(!g.fading());
    }

    /// Impulses are flagged strobe by strobe and do not move the level; a lasting rise is
    /// followed after half of EQ_RISE_WINDOW (re-anchored, the gain told), also when its
    /// strobes straddle the impulse threshold; an impulse in the first strobes does not set
    /// the first reference.
    #[test]
    fn fade_guard_impulses_and_rises() {
        let mut g = FadeGuard::default();
        for k in 0..200 {
            // Three strobes of +60 dB among the first ones.
            g.update(if k % 20 == 5 { 1e6 } else { 1.0 });
        }
        assert!(!g.fading());
        // The reference is ≈ 1: −13 dB is no fade, −30 dB is.
        for _ in 0..50 {
            g.update(0.05);
        }
        assert!(!g.fading());
        for _ in 0..20 {
            g.update(1e-3);
        }
        assert!(g.fading());
        for _ in 0..20 {
            g.update(1.0);
        }
        assert!(!g.fading());
        // An impulse of 12 strobes (+60 dB): flagged, no new level.
        for _ in 0..12 {
            assert!(!g.update(1e6));
            assert!(g.spike());
        }
        for _ in 0..40 {
            assert!(!g.update(1.0));
        }
        assert_eq!(g.take_rescale(), None);
        // +30 dB for good: impulses until half the window is up, then a new level.
        let mut n = 0;
        while !g.update(1e3) {
            assert!(g.spike());
            n += 1;
            assert!(n < EQ_RISE_WINDOW, "{n}");
        }
        assert_eq!(n + 1, EQ_RISE_WINDOW / 2);
        assert!(!g.spike());
        let (k, ratio, noise) = g.take_rescale().expect("re-anchored");
        assert!(!noise);
        assert!((k / 1e3 - 1.0).abs() < 1e-6, "{k}");
        assert!((ratio / 1e3 - 1.0).abs() < 0.05, "{ratio}");
        assert!(!g.update(1e3));
        assert!(!g.spike());
        // +12 dB whose strobes straddle the impulse threshold (7…15 dB): followed once the
        // window (emptied by the re-anchor) is full.
        let mut n = 0;
        while !g.update(if n % 2 == 0 { 5e3 } else { 3e4 }) {
            n += 1;
            assert!(n < EQ_RISE_WINDOW, "{n}");
        }
        assert_eq!(n + 2, EQ_RISE_WINDOW);
        let (k, _, _) = g.take_rescale().expect("re-anchored");
        assert!((k / 1.75e4 - 1.0).abs() < 0.01, "{k}");
    }

    /// P-12 follow-up: a lasting drop 10…20 dB down (a noise gap between bursts: no fade) is
    /// followed quietly after EQ_FADE_MAX strobes (no rescale), so the next burst is a rise
    /// of its full size; a shorter drop is not, and the burst after it is no rise.
    #[test]
    fn fade_guard_follows_a_lasting_drop() {
        // Exponential power (noise-like strobes) of mean `m`.
        let mut rng = sa_gen::Rng::new(11);
        let mut draw = |m: f64| -m * (1.0 - rng.uniform()).max(1e-12).ln();
        let mut g = FadeGuard::default();
        for _ in 0..2000 {
            g.update(draw(1.0));
        }
        assert_eq!(g.take_rescale(), None);
        assert!(!g.dropped());
        // −14 dB for a little less than EQ_FADE_MAX strobes, then back up: nothing.
        for _ in 0..EQ_FADE_MAX - 200 {
            g.update(draw(0.04));
        }
        assert!(!g.fading());
        assert!(g.dropped(), "counting a lasting drop");
        for _ in 0..200 {
            g.update(draw(1.0));
        }
        assert_eq!(g.take_rescale(), None, "a short drop is no new level");
        assert!(!g.dropped());
        // −14 dB for longer: the reference follows quietly …
        for _ in 0..EQ_FADE_MAX + 200 {
            g.update(draw(0.04));
        }
        assert_eq!(g.take_rescale(), None, "no rescale on the drop itself");
        assert!(
            g.dropped(),
            "a lasting drop taken as the level is still a gap"
        );
        // A lock on the new level (the signal got weaker) ends the gap; the level itself and
        // the next rise are not touched.
        let mut weaker = g.clone();
        weaker.clear_quiet();
        assert!(!weaker.dropped(), "a lock ends the gap");
        for _ in 0..1000 {
            weaker.update(draw(0.04));
        }
        assert!(!weaker.dropped(), "the new level is no drop");
        assert_eq!(weaker.take_rescale(), None);
        // … and the burst after it is a rise of ≈ 14 dB (an equalizer restart, the AFC again).
        let mut n = 0;
        while !g.update(draw(1.0)) {
            n += 1;
            assert!(n < EQ_RISE_WINDOW, "{n}");
        }
        let (_, ratio, noise) = g.take_rescale().expect("a rise");
        assert!(!noise);
        assert!(ratio >= EQ_RESTART_RISE, "{ratio}");
        assert!(!g.dropped(), "the rise ends the gap");
    }

    /// A fade that still carries a usable signal (gain-normalized MER above the need) is
    /// followed after EQ_FADE_CHECK strobes; one of noise is held.
    #[test]
    fn fade_guard_follows_a_usable_drop() {
        let c = Constellation::new(ConstellationKind::Psk, 4);
        let sa_core::Samples::Complex(nz) = sa_gen::white_noise(4096, 0.03, true, 7) else {
            unreachable!()
        };
        let faded = || {
            let mut g = FadeGuard::default();
            for _ in 0..200 {
                g.update(1.0);
            }
            for _ in 0..20 {
                g.update(1e-3);
            }
            assert!(g.fading());
            g
        };
        // QPSK 30 dB down with ≈ 20 dB S/N: followed, the reference re-anchors on the level.
        let mut g = faded();
        let mut at = None;
        for (k, v) in nz.iter().take(1000).enumerate() {
            g.update(1e-3);
            let z = c.point((k % 4) as u32) * 0.03 + v * 0.1;
            if g.observe(z, &c, 15.0) {
                at = Some(k + 1);
                break;
            }
        }
        assert_eq!(at, Some(EQ_FADE_CHECK), "{at:?}");
        assert!(!g.fading());
        let (k, _, _) = g.take_rescale().expect("re-anchored");
        assert!((k / 1e-3 - 1.0).abs() < 0.05, "{k}");
        assert!(faded_mer_db(&VecDeque::from(vec![c.point(0); 4]), &c).is_infinite());
        // Noise only: held.
        let mut g = faded();
        for v in nz.iter().take(2000) {
            g.update(1e-3);
            assert!(!g.observe(*v, &c, 6.9));
        }
        assert!(g.fading());
        assert_eq!(g.take_rescale(), None);
    }

    /// The state kept over a long fade of noise comes back once (taps, mode, MER, input
    /// power); a full reset in between does not lose it; without a save nothing changes.
    #[test]
    fn saved_state_over_a_long_fade() {
        let c = Constellation::new(ConstellationKind::Psk, 4);
        let mut e = Equalizer::new(5, 0.02, &c);
        assert!(!e.restore());
        e.w[1] = C64::new(0.3, -0.2);
        e.mode = EqMode::Lms;
        e.mer_init = true;
        e.err = 0.01;
        e.refp = 1.0;
        e.pin = Some(0.8);
        let (w, mer) = (e.taps(), e.mer_db());
        e.save();
        e.reset();
        assert_eq!(e.mode(), EqMode::Cma);
        assert_ne!(e.taps(), w);
        assert!(e.restore());
        assert_eq!(e.taps(), w);
        assert_eq!(e.mode(), EqMode::Lms);
        assert_eq!(e.mer_db(), mer);
        assert_eq!(e.pin, Some(0.8));
        assert!(!e.restore());
    }

    /// LMS acquisition gear: 4·μ at the switch with a strong signal, gliding back to μ over
    /// EQ_LMS_GEAR symbols; μ in CMA, with a marginal MER, and never above EQ_MU_MAX.
    #[test]
    fn lms_acquisition_gear() {
        let c = Constellation::new(ConstellationKind::Psk, 4);
        let mut e = Equalizer::new(11, 0.02, &c);
        let at = |e: &mut Equalizer, mode, n, mer_db: f64| {
            e.mode = mode;
            e.in_mode = n;
            e.mer_init = true;
            e.refp = 1.0;
            e.err = 10f64.powf(-mer_db / 10.0);
            e.mu_now()
        };
        let strong = e.switch_db() + EQ_LMS_BOOST_DB + 1.0;
        assert!((at(&mut e, EqMode::Lms, 0, strong) - 0.08).abs() < 1e-12);
        assert!((at(&mut e, EqMode::Lms, EQ_LMS_GEAR / 2, strong) - 0.04).abs() < 1e-12);
        assert_eq!(at(&mut e, EqMode::Lms, EQ_LMS_GEAR, strong), 0.02);
        assert_eq!(at(&mut e, EqMode::Cma, 0, strong), 0.02);
        let marginal = e.switch_db() + 2.0;
        assert_eq!(at(&mut e, EqMode::Lms, 0, marginal), 0.02);
        let mut e = Equalizer::new(11, 0.5, &c);
        assert_eq!(at(&mut e, EqMode::Lms, 0, 60.0), EQ_MU_MAX);
    }

    #[test]
    fn switch_thresholds_follow_the_constellation() {
        let thr = |k, n| Equalizer::new(11, 0.02, &Constellation::new(k, n)).switch_db();
        // d_min/3 (BPSK 3.5, QPSK 6.5, QAM-16 13.5, QAM-64 19.75 dB), at least 3 dB above
        // the noise baseline (BPSK 0.6, QPSK 3.9 dB).
        assert!((thr(ConstellationKind::Psk, 2) - 3.61).abs() < 0.05);
        assert!((thr(ConstellationKind::Psk, 4) - 6.93).abs() < 0.05);
        assert!((thr(ConstellationKind::Psk, 8) - 11.87).abs() < 0.05);
        assert!((thr(ConstellationKind::Qam16, 4) - 13.52).abs() < 0.05);
        assert!((thr(ConstellationKind::Qam64, 4) - 19.75).abs() < 0.05);
    }

    /// The centre spike passes the strobes through, delayed by `D`.
    #[test]
    fn centre_spike_is_a_delay() {
        let c = Constellation::new(ConstellationKind::Psk, 4);
        let mut e = Equalizer::new(7, 0.02, &c);
        assert_eq!(e.delay(), 3);
        for k in 0..10 {
            e.push(EqTap {
                x: C64::new(k as f64, 0.0),
                ..EqTap::default()
            });
            let (y, _) = e.output();
            assert_eq!(y.re, (k as f64 - 3.0).max(0.0), "k {k}");
        }
    }

    /// Divergence guard: μ = 1 with a strong input explodes the CMA taps; they come back to
    /// the centre spike, the mode to CMA, and the reset is counted. A NaN strobe too.
    #[test]
    fn divergence_resets_to_the_centre_tap() {
        let c = Constellation::new(ConstellationKind::Psk, 4);
        let mut e = Equalizer::new(11, 1.0, &c);
        let mut diverged = false;
        for k in 0..EQ_WARMUP + 50 {
            let x = C64::from_polar(30.0, 0.7 * k as f64);
            e.push(EqTap {
                x,
                real: true,
                ..EqTap::default()
            });
            // No adaptation during the warm-up.
            if k < EQ_WARMUP - 1 {
                let (y, _) = e.output();
                assert!(!e.adapt(y, C64::new(1.0, 0.0), Complex32::new(1.0, 0.0)));
                assert_eq!(e.taps()[e.delay()], Complex32::new(1.0, 0.0));
                continue;
            }
            let (y, _) = e.output();
            if e.adapt(
                y,
                C64::new(1.0, 0.0),
                c.point(c.decide(Complex32::new(1.0, 1.0))),
            ) {
                diverged = true;
                break;
            }
        }
        assert!(diverged);
        assert_eq!(e.resets(), 1);
        assert_eq!(e.mode(), EqMode::Cma);
        let w = e.taps();
        assert_eq!(w[e.delay()], Complex32::new(1.0, 0.0));
        assert!(
            w.iter()
                .enumerate()
                .all(|(i, t)| i == e.delay() || t.norm() == 0.0)
        );
        // A non-finite strobe in the line.
        e.clear();
        e.push(EqTap {
            x: C64::new(f64::NAN, 0.0),
            ..EqTap::default()
        });
        let (y, _) = e.output();
        assert!(e.adapt(y, C64::new(1.0, 0.0), Complex32::new(1.0, 0.0)));
        assert_eq!(e.resets(), 2);
        assert!(
            e.taps()
                .iter()
                .all(|t| t.re.is_finite() && t.im.is_finite())
        );
    }

    /// The fit is gain- and phase-blind: a scaled, rotated copy of the decisions is perfect;
    /// added noise gives the expected MER.
    #[test]
    fn fit_is_gain_and_phase_blind() {
        let c = Constellation::new(ConstellationKind::Psk, 4);
        let mut f = EqFit::default();
        let mut rng = 1u64;
        for k in 0..1000u32 {
            let a = c.point(k % 4);
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let n = ((rng >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 0.2;
            let u = C64::new(f64::from(a.re), f64::from(a.im)) * C64::from_polar(0.5, 1.0);
            f.add(a, u, a + Complex32::new(n as f32, 0.0));
        }
        let (b, a) = f.mer_db();
        assert!(b > 100.0 || b.is_infinite(), "{b}");
        // Uniform ±0.1 on I: variance 0.01/3 → MER = 10·log10(1 / 0.00333) ≈ 24.8 dB.
        assert!((a - 24.8).abs() < 1.0, "{a}");
    }
}
