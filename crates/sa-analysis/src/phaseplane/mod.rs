//! PhasePlane: coherent PSK/QAM demodulator and constellation data (P-10…P-25), the bit
//! stream (P-21, E-3) and the shared front-end of the ISD corrector.
//!
//! # Signal path
//! 1. **Front-end** ([`FrontEnd`]): the V fragment (or the whole record) is mixed down by the
//!    carrier `Fc` (phase from the sample index in `f64`, recursive oscillator re-anchored
//!    every 4096 samples), filtered by the matched **RRC** filter (P-14, roll-off α, 16
//!    symbols, unit DC gain) — or, with RRC off, a Kaiser low-pass of ±1.15·Br — with the
//!    zero-phase FFT overlap-save FIR of `sa-dsp`, and decimated by an integer `D` so that
//!    8…16 samples per symbol remain (fewer if the record has fewer; an I/Q record with
//!    fewer than 2, Br above Fd/2 up to 0.8·Fd, is upsampled by an integer `L` inside the
//!    filter to at least 4 — [`upsampling`], P-11). Real input needs no
//!    analytic signal: the image at −2·Fc is in the stopband as long as the band does not
//!    touch 0 Hz. The fragment is processed in chunks of 2²⁰ input samples, so memory does
//!    not grow with the record.
//! 2. **AFC** (coarse carrier, on by default): on the first 512 symbols, the strongest line
//!    of `x^M/|x|^(M−1)` (M = n-Ary for PSK, 4 for QAM) within ±M·R·Br is measured with
//!    `sa_dsp::measure::tone`, R the auto carrier range of that symmetry (0.225 for QPSK and
//!    QAM, 0.25 for BPSK, 0.1125 for 8-PSK, 0.1 from PSK-16; GitHub #27: a carrier the loops
//!    may reach is measured, not left to a wide loop that can land on a false-lock point).
//!    Because X^M of a shaped PSK has a comb `M·Fc + k·Br` (almost flat for PSK-16) and an
//!    offset of Br/M is invisible to the decisions, the comb member is chosen with a
//!    decision-free carrier estimate over 2048 symbols: the **cyclic carrier check**
//!    ([`cyclic`], P-12: the centre of the band-edge coherence at cycle frequency Br, taken
//!    from a wide front-end of the same input, which a channel's tilt hardly moves), and a pick
//!    more than Br/(2M) from it is an alias (the AFC abstains). Without a significant cyclic
//!    feature, the mean phase increment ([`coarse_offset`]) and a prior centred on the entered
//!    carrier choose it, and when the comb points beyond the search the AFC abstains.
//!    `Δf = f/M` and the phase of the line (advanced to the first strobe) initialize the PLL.
//!    Lock is independent of the initial Fc error (tested to ±5 % of Br).
//!
//!    After a lead-in of noise or silence (> 10 dB under the burst, [`AFC_ONSET_DB`]) the
//!    blocks start at the burst (the AFC waits until a full block of it is buffered).
//!
//!    **Without a significant X^M line** on the first block (QAM: after the de-chirp search and
//!    a retry on 512 symbols), in this order — steps 1–4 only with a line that dominates the
//!    band ([`line_dominates`], 3 dB over any other line outside its comb; through multipath
//!    the X^M self-noise is coloured and a framed HF modem puts a comb of lines into X^M, so
//!    the CFAR tests alone took lines far from the carrier, GitHub #27):
//!    1. PSK: the strongest group of periodogram bins if it passes a strict CFAR test
//!       ([`peak_significant`], false alarm ≈ 1e-4);
//!    2. PSK: the X^M line of the 2048-symbol block (a fragment that starts in the noise
//!       before a burst; a weak line);
//!    3. PSK: a peak that passes a loose test (≈ 1e-2) and is confirmed at the same frequency
//!       (± a drift allowance) by the same test on the next, independent block;
//!    4. the symbol-rate X^M at the best of 8 timing phases;
//!    5. otherwise the entered carrier is kept. (fix6: the old fallback "strongest peak > 5 %
//!       of the mean magnitude" sat below the noise maximum and pulled a GMSK burst +730 Hz in
//!       every PLL mode. #27: the decision-free estimate of the first block, once step 5, is
//!       no longer used: a dispersive channel tilts the spectrum and biased it by 80–90 Hz
//!       at 1000 Bd.)
//!
//!    **Limitation:** cross QAM-32 has no usable 4th-power line (its normalized 4th moment
//!    nearly cancels): it needs the carrier within the PLL's pull-in range (a few Hz at 1200 Bd) and is never reported locked otherwise.
//!    **Known limitation (drift):** with a carrier drift of ≈ 5 Hz/s *and* a large initial
//!    carrier error, the comb-member pick of PSK-8/16 can rarely land exactly Br/M off while
//!    both lock lamps are green (4 of 72 randomized runs in the M4 review); the pick does not
//!    model the drift over its 2048-symbol window. The no-drift case is covered by the
//!    regression tests (AFC to ±5 % of Br). Workaround: a shorter V fragment, or enter the
//!    carrier to within Br/(2M).
//! 3. **Symbol synchronizer**: a cubic Farrow interpolator ([`sa_dsp::interp`]) samples the
//!    matched-filter output at the strobe `t_k` and half a symbol before it. Timing recovery
//!    (P-13) is a **Gardner** detector `e = Re[(y_{k−1} − y_k)·y*_{k−½}]` (carrier-phase
//!    independent; OQPSK: the I part on the strobes plus the Q part on the half-symbol
//!    samples, after derotation), normalized by the AGC, driving a 2nd-order loop
//!    (proportional + integral) on the strobe period. Without clock recovery the strobes are
//!    at the nominal Br with the manual clock phase. The
//!    tracked `BR` is a running mean of the strobe period rather than the loop's integrator
//!    (`SymbolSync::average_period`, see *Tracked Carrier / BR*).
//! 4. **Carrier PLL** (P-10, P-12): decision-directed phase detector `arg(z·â*)` (â the
//!    nearest constellation point) into a 2nd-order type-2 loop (phase + frequency) at the
//!    symbol rate. n-Ary 1 switches it off (the constellation then rotates with the residual
//!    carrier, as in SA; the clock loop stays). An AGC normalizes the symbols: constant
//!    modulus for PSK, decision-directed (`|â|² − Re(z·â*)`) for QAM.
//!
//! Loop bandwidths `B_n·T` (noise bandwidth × symbol period, damping ζ = 0.707):
//!
//! | PLL | carrier | clock | AGC step |
//! |---|---|---|---|
//! | Slow | 0.002 | 0.001 | 0.002 |
//! | Medium | 0.01 | 0.004 | 0.005 |
//! | Fast (SA's Quick) | 0.04 | 0.01 | 0.02 |
//! | Hard | 0.16 | 0.02 | 0.04 |
//!
//! SA's PLL buttons scale the gain of its second-order carrier loop by 0.1 / 1 / 5 / 20 (Slow /
//! Medium / Quick / Hard); Hard keeps SA's Hard : Quick ratio. Slow and Fast keep their
//! earlier values (SA's ratio would put Slow at ≈ 0.001 and Quick at 0.05). SA's gains are
//! per sample, so its loops have a fixed width in Hz (Hard ≈ 85 Hz); ours scale with Br, so
//! the carrier loops of Fast and Hard are capped at 50 and 100 Hz. Fast's cap blends in over
//! [`PLL_CAP_BLEND`] symbols once the carrier has locked: its acquisition keeps the uncapped
//! pull-in range, for at most [`PLL_ACQ_WINDOW`] symbols (then back to the start carrier);
//! a burst 10 dB over a noise lead-in starts a new acquisition, with or without the
//! equalizer. An entered carrier range ([`DemodParams::carrier_known`]) skips the wide
//! acquisition: the capped loops run from the first symbol, and their unlocked leak
//! (below) does not wait for a first lock outside half the range.
//! Hard acquires at its cap or Fast's uncapped width ([`PllSpeed::acquisition_bn_at`])
//! ([`PllSpeed::carrier_max_hz`]; no change up to 1250 / 625 Bd).
//!
//! **Carrier range** (GitHub #27, [`DemodParams::carrier_range`]): neither the AFC nor the
//! carrier loop moves the carrier more than the range from the entered value (auto:
//! [`auto_carrier_range`], inside the first decision-directed false-lock point Br/M). With
//! the AFC on, a PSK loop that has locked and then stays clearly unlocked
//! ([`PLL_UNLOCKED_BELOW`], [`PLL_UNLOCKED_HOLD`] symbols) leaks back towards the AFC's
//! offset ([`PLL_UNLOCKED_LEAK`]): an unlocked decision-directed loop takes wrong decisions
//! as its error and its frequency random-walks. Never during an acquisition (from a reset
//! or an equalizer restart until the first lock), which it would fight. With the AFC on, a
//! PSK loop clearly unlocked for [`PLL_UNLOCKED_HOLD`] symbols (locked before or not) is also
//! measured again by the AFC, then at doubling intervals up to [`AFC_RECHECK_MAX`] (PLL
//! follow-up, `SymbolSync::recheck_afc`): a carrier step the loop does not follow, or a wide
//! loop that wandered, is taken from the new line when it is the entered or the previous
//! AFC carrier, or clearly stronger than at the tracked carrier outside a gap or a fade (the
//! leak then pulls towards it, not towards the old carrier); a steady tone (a line that goes
//! with the tone at its carrier, [`modulated_line_share`]) is never taken.
//!
//! **Residual carrier of an M-PSK** (P-12 follow-up): an unsuppressed carrier of 7 % or more
//! of an 8-PSK's power bends the points so far that the X^8 line collapses and the decisions
//! fail. The AFC then measures again with the strongest plain-spectrum line removed and takes
//! the line only at that tone's carrier (`SymbolSync::measure_afc`); the re-check compares
//! its lines without it; the loop removes the running mean of the derotated symbols (or of
//! the equalizer's input) before the decisions (QPSK and 8-PSK; a BPSK's points are bent
//! too little to matter and its loop follows the carrier as a pilot) while it holds
//! [`RESIDUAL_ON_SHARE`]…[`RESIDUAL_ON_MAX_SHARE`] of their power (stays
//! on up to [`RESIDUAL_MAX_SHARE`]; not while the signal is carrier-dominated, a state left
//! only when it looked like an unmodulated preamble, a 128-symbol mean over
//! [`RESIDUAL_PREAMBLE_SHARE`], and then stayed [`RESIDUAL_RELEASE_SYMBOLS`] under
//! [`RESIDUAL_RELEASE_SHARE`]; after such a release it latches again from
//! [`RESIDUAL_RELATCH_SHARE`], so a residual carrier over ≈ 15 % after a long preamble stays
//! uncleaned, as on main) and is
//! confirmed as a carrier, not a mean of the data (by the decisions, [`RESIDUAL_DD_SHARE`],
//! with the modulus test as a veto, [`RESIDUAL_VAR_VETO`]; with the equalizer by the modulus
//! test, [`RESIDUAL_VAR_ON`]) (`ResidualMean`). The stored symbols and the trajectory stay as
//! received; [`DemodStats::residual_carrier_share`] reports the removal. Without a residual
//! carrier the demodulation is unchanged.
//!
//! **Integral gain on unreliable decisions** (task H, [`PllSpeed::carrier_ki_max`]): once the
//! carrier has locked or the AFC has measured it, the carrier loop's integral gain of an
//! M-PSK follows its running decision-free M2M4 S/N. From the level where the decisions are
//! reliable (`20·log10(3/d_min)` or the noise baseline + 3 dB: QPSK 6.9, 8-PSK 11.9 dB) on it
//! is the full gain ([`PllSpeed::carrier_ki_full`]: the loop design's; Hard's no larger than
//! Fast's from 625 Bd up to 3 dB over that level, its own from 6 dB over it); 3 dB or more below that
//! level it is capped at `K/Br²` (Medium 200, Fast 800, Hard 1600 rad/s²), geometrically
//! blended in between. The proportional gain is kept, so
//! the phase tracking keeps the speed's width. Wrong decisions drive the frequency integrator
//! of a wide loop as a random walk: on a STANAG 4285 record (8-PSK, 2400 Bd, MER 5…9 dB)
//! Fast ran to 1769 Hz and Hard over 1806…1828 Hz from 1817.4 Hz; now Medium stays within
//! 1 Hz, Fast within 2.5 Hz and Hard within 2.1 Hz, while a clean 8-PSK at Es/N0 12 dB still
//! follows a 20 Hz/s drift. A line the AFC took makes the carrier known as an entered range
//! does (Fast / Hard skip the wide acquisition). With the AFC on, a burst 10 dB over a noise
//! lead-in or gap (also the equalizer's restart; a gap 10…20 dB under the burst becomes the
//! fade guard's level after [`equalizer::EQ_FADE_MAX`] strobes) starts a new acquisition at
//! every speed, from the AFC's carrier, and the AFC measures the burst again, unless the
//! loop stayed locked through the drop (a shallow fade). QAM keeps the
//! design gains. With the AFC off the full gain stays on for the acquisition window (up to
//! 6.8 s at 2400 Bd) until the first lock; with the AFC on but without a line (it abstained
//! on a poor signal) the acquisition's integral gain follows the running S/N as after a
//! lock (the design gain from the reliable level, capped 3 dB under it), at every speed,
//! except for the first [`PLL_CMA_FULL_GAIN`] symbols of a blind equalizer's convergence: a
//! full-gain pull-in on such a signal wandered 20…78 Hz (8-PSK through fading at a MER of
//! 7…9 dB).
//!
//! Fast tracks a linear Doppler drift `ḟ` while the steady-state phase error
//! `2π·ḟ/(Br²·ω_n²)` stays small (5 Hz/s at 300 Bd: ≈ 0.1 rad; Medium ≈ 1 rad).
//!
//! # Outputs
//! Per symbol ([`Symbol`]): soft symbol after AGC and derotation, hard decision, carrier
//! phase error, timing error, carrier frequency estimate. Per result: oversampled trajectory
//! (8 points per symbol, for transitions/trajectory/eye diagram, P-15, P-24), MER/EVM and the
//! S/N estimate (P-20: MER = Es/N0 at the matched-filter output), carrier and clock lock
//! indicators, final Fc and Br. [`DemodResult`] derives the relative (differential)
//! constellation (P-16), angles and their histogram (P-17), eye traces and the bit stream.
//!
//! **Accuracy targets** (unit tests, sa-gen RRC α = 0.35, 20 dB SNR over the full band, Fc
//! error up to ±2 % of Br, Br error 100 ppm): lock on BPSK/QPSK/PSK-8/QAM-16 with MER within
//! 2 dB of the theoretical `Es/N0 = SNR + 10·log10(sr/(2·Br))` (real input).
//!
//! # Offset modes (P-22)
//! OQPSK has Q delayed by T/2. [`OffsetMode::Auto`] demodulates the first 4000 symbols both
//! ways and keeps the mode with the better MER; the result reports both MERs and a confidence
//! (`clamp((ΔMER − 1 dB)/6 dB)`), because the decision can be wrong for poor signals.
//!
//! # Continuous / NonStop (P-19)
//! `passes > 1` demodulates the fragment repeatedly (Continuous); with `non_stop` all loops
//! (and the AFC) are reset at the start of every pass, otherwise the loop state carries over.
//!
//! # Tracked Carrier / BR
//! As in SA, where the `Carrier` and `BR` fields of the running PhasePlane follow the
//! demodulator's generators, the loops' running estimates are exposed as [`TrackPoint`]s:
//! carrier `Fc + ω·Br_t/2π` (AFC + carrier PLL frequency, ω in rad per symbol) and clock
//! `Br_t = Br/(1 + i)`: during the clock loop's acquisition `i` is its integral term, then
//! a running mean of the applied relative period correction over a growing window of up to
//! [`PllSpeed::clock_track_tau`] symbols (P-13, [`CLOCK_TAU_GROWTH`]); `Br` when `Synch BR`
//! is off. They are recorded every [`TRACK_EVERY`] symbols
//! ([`DemodResult::track`], ending with the final estimates of [`DemodStats`]: the carrier
//! [`DemodStats::final_carrier_hz`], the BR [`DemodStats::tracked_br`], the running mean's
//! last value) and streamed to
//! the caller of [`demodulate_tracked`] once per processed chunk. Accuracy (unit test, PSK-4
//! 1200 Bd, 20 dB SNR, entered carrier 37.3 Hz and BR 0.3 % off): final carrier within
//! 0.3 Hz, final BR within 0.05 Bd of the truth.

pub mod bits;
pub mod constellation;
pub mod cyclic;
pub mod equalizer;
pub mod probe;

use std::f64::consts::TAU;

use sa_core::{Complex32, Samples, Selection, Signal};
use sa_dsp::fir::{self, C64, Fir, Input};
use sa_dsp::interp;
use sa_dsp::involution::{self, Normalize};
use sa_dsp::progress::{Progress, stage};
use serde::{Deserialize, Serialize};

pub use bits::BitFormat;
pub use constellation::{Constellation, ConstellationKind, MAX_N_ARY};
pub use equalizer::{EqMode, EqParams, EqReport, EqSnapshot, Equalizer};
pub use probe::{EqTraining, ProbeHit, ProbeId, ProbeReport, ProbeSymbols};

use crate::measure::selection_range;
use crate::ops::OpError;

/// PLL speed (P-12).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PllSpeed {
    /// Narrow loops: precise measurements, slow acquisition.
    Slow,
    /// Default.
    #[default]
    Medium,
    /// Fast acquisition and tracking (Doppler). SA's "Quick".
    Fast,
    /// SA's "Hard": the widest loop, 4× Fast (SA's gain A: Slow 0.1, Medium 1, Quick 5,
    /// Hard 20). Tracks a fast frequency drift but passes more noise into the phase.
    Hard,
}

impl PllSpeed {
    /// All speeds.
    pub const ALL: [PllSpeed; 4] = [
        PllSpeed::Slow,
        PllSpeed::Medium,
        PllSpeed::Fast,
        PllSpeed::Hard,
    ];

    /// UI name.
    pub fn name(self) -> &'static str {
        match self {
            PllSpeed::Slow => "Slow",
            PllSpeed::Medium => "Medium",
            PllSpeed::Fast => "Fast",
            PllSpeed::Hard => "Hard",
        }
    }

    /// Parse `slow`/`medium`/`fast`/`quick`/`hard`.
    pub fn parse(s: &str) -> Option<PllSpeed> {
        match s.trim().to_ascii_lowercase().as_str() {
            "slow" => Some(PllSpeed::Slow),
            "medium" | "med" => Some(PllSpeed::Medium),
            "fast" | "quick" => Some(PllSpeed::Fast),
            "hard" => Some(PllSpeed::Hard),
            _ => None,
        }
    }

    /// Carrier loop `B_n·T` at the symbol rate `br`: [`Self::carrier_bn`], for Fast and
    /// Hard capped at [`Self::carrier_max_hz`] (#27), but never under twice the next
    /// narrower speed's (the speeds stay ordered at a high Br: at 12 000 Bd Medium is a
    /// 120 Hz loop, Fast 240 Hz, Hard 480 Hz).
    pub fn carrier_bn_at(self, br: f64) -> f64 {
        let bn = self.carrier_bn();
        let capped = match self.carrier_max_hz() {
            Some(hz) if br > 0.0 && br.is_finite() => bn.min(hz / br),
            _ => return bn,
        };
        let floor = match self {
            PllSpeed::Fast => 2.0 * PllSpeed::Medium.carrier_bn(),
            PllSpeed::Hard => 2.0 * PllSpeed::Fast.carrier_bn_at(br),
            PllSpeed::Slow | PllSpeed::Medium => 0.0,
        };
        capped.max(floor)
    }

    /// Carrier loop `B_n·T` during an acquisition at the symbol rate `br` (#27): uncapped
    /// for Slow, Medium and Fast (Fast keeps its full pull-in range), Hard no wider than its
    /// cap or Fast's uncapped loop, whichever is wider (an uncapped Hard, 384 Hz at 2400 Bd,
    /// jumps hundreds of Hz in the first symbols).
    pub fn acquisition_bn_at(self, br: f64) -> f64 {
        let u = self.carrier_bn();
        u.min(self.carrier_bn_at(br).max(PllSpeed::Fast.carrier_bn()))
    }

    /// Largest carrier loop noise bandwidth `B_n` in Hz (None: no cap). SA's loop gains are
    /// per sample, fixed in Hz: its Hard (G1 = 0.04, G2 ≈ 1e-4 at 8 kHz, damping ≈ 2) has
    /// `B_n` ≈ 85 Hz whatever Br, Quick a quarter of that. Ours scale with Br, which at
    /// 2400 Bd made Fast a 96 Hz and Hard a 384 Hz loop that wandered hundreds of Hz on an HF
    /// modem. Fast is capped at 50 Hz (unchanged up to 1250 Bd), Hard at 100 Hz (unchanged
    /// up to 625 Bd).
    pub fn carrier_max_hz(self) -> Option<f64> {
        match self {
            PllSpeed::Slow | PllSpeed::Medium => None,
            PllSpeed::Fast => Some(50.0),
            PllSpeed::Hard => Some(100.0),
        }
    }

    /// Largest integral gain of the carrier loop on an M-PSK whose decisions are unreliable,
    /// in rad/s² (`k_i·Br²`, `k_i` per symbol; None: no cap; task H, see
    /// `SymbolSync::carrier_ki` for when it applies). A linear drift `ḟ` (Hz/s) leaves a
    /// steady phase lag of `2π·ḟ/K`: Medium follows 1 Hz/s, Fast 5 Hz/s and Hard 10 Hz/s with
    /// ≈ 0.04 rad. The loops of [`loop_gains`] (damping 0.707) have a large integral gain at a
    /// high Br (Fast at 2400 Bd ≈ 8600 rad/s²): on a low-MER M-PSK (the decisions often wrong,
    /// through multipath and fades) their frequency integrator random-walks by tens of Hz (a
    /// STANAG 4285 record, 8-PSK at 2400 Bd, MER 5…9 dB: Fast 1769…1828 Hz, Hard
    /// 1806…1828 Hz from a carrier of 1817.4 Hz). The cap leaves the proportional gain (the
    /// phase tracking) as it is and raises the damping at 2400 Bd to ≈ 2.3 (Medium, Fast) and
    /// 3.2 (Hard; SA's loops ≈ 2); it binds from ≈ 760 Bd (Medium), 390 Bd (Fast) and 150 Bd
    /// (Hard). Slow is not capped (its integral gain is small, 82 rad/s² at 2400 Bd).
    pub fn carrier_ki_max(self) -> Option<f64> {
        match self {
            PllSpeed::Slow => None,
            PllSpeed::Medium => Some(200.0),
            PllSpeed::Fast => Some(800.0),
            PllSpeed::Hard => Some(1600.0),
        }
    }

    /// The integral gain per symbol after an acquisition (task H) from the loop design's `ki`
    /// at the symbol rate `br` while the decisions are reliable but the S/N is not high
    /// (`SymbolSync::carrier_ki`): Hard's no larger than Fast's design gain where Hard's Hz cap
    /// binds (from 625 Bd; Hard keeps its wider proportional gain, damping ≈ 1.4 at
    /// 2400 Bd), its own below. Hard's own design gain (≈ 4× Fast's
    /// at 2400 Bd) random-walks its frequency integrator by 10…40 Hz on a fading or
    /// multipath 8-PSK whose M2M4 S/N still reads 10…17 dB (the decision-free S/N does not
    /// see the intersymbol interference as noise); it comes back over a high S/N (a fast
    /// frequency swing) and in the acquisition.
    pub fn carrier_ki_full(self, ki: f64, br: f64) -> f64 {
        match self {
            PllSpeed::Hard if self.carrier_bn_at(br) < self.carrier_bn() => {
                ki.min(loop_gains(PllSpeed::Fast.carrier_bn_at(br)).1)
            }
            _ => ki,
        }
    }

    /// The integral gain per symbol `ki` capped at [`Self::carrier_ki_max`] at the symbol rate
    /// `br`.
    pub fn carrier_ki_at(self, ki: f64, br: f64) -> f64 {
        match self.carrier_ki_max() {
            Some(k) if br > 0.0 && br.is_finite() => ki.min(k / (br * br)),
            _ => ki,
        }
    }

    /// Carrier loop `B_n·T` (uncapped, see [`Self::carrier_bn_at`]).
    pub fn carrier_bn(self) -> f64 {
        match self {
            PllSpeed::Slow => 0.002,
            PllSpeed::Medium => 0.01,
            PllSpeed::Fast => 0.04,
            // SA's ratio Hard : Quick = 20 : 5. B_n·T 0.16 at the symbol rate is still stable
            // for the 2nd-order loop with the one-symbol update delay (proportional gain
            // 0.35, integral 0.074; the discrete loop is stable up to B_n·T ≈ 0.5).
            PllSpeed::Hard => 0.16,
        }
    }

    /// Clock loop `B_n·T`.
    pub fn clock_bn(self) -> f64 {
        match self {
            PllSpeed::Slow => 0.001,
            PllSpeed::Medium => 0.004,
            PllSpeed::Fast => 0.01,
            // Twice Fast's: a faster clock loop adds timing jitter, which a fast carrier
            // drift does not need.
            PllSpeed::Hard => 0.02,
        }
    }

    /// Longest averaging time constant of the tracked `BR` (P-11, P-13), symbols
    /// (`SymbolSync::average_period`). A channel whose delay moves by `D` symbols (HF
    /// multipath) moves the mean strobe period over `τ` symbols by about `D/τ` (relative).
    pub fn clock_track_tau(self) -> f64 {
        match self {
            PllSpeed::Slow => 65536.0,
            PllSpeed::Medium => 32768.0,
            PllSpeed::Fast => 16384.0,
            PllSpeed::Hard => 8192.0,
        }
    }

    /// AGC step per symbol.
    pub fn agc_step(self) -> f64 {
        match self {
            PllSpeed::Slow => 0.002,
            PllSpeed::Medium => 0.005,
            PllSpeed::Fast => 0.02,
            PllSpeed::Hard => 0.04,
        }
    }
}

/// Offset (staggered) modulation (P-22).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OffsetMode {
    /// I and Q change together.
    #[default]
    Off,
    /// OQPSK: Q delayed by half a symbol.
    On,
    /// Detect automatically (QPSK only).
    Auto,
}

/// Parameters of the demodulator.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DemodParams {
    /// Carrier frequency (Hz) in the document (P-11).
    pub carrier: f64,
    /// Symbol rate Br (Bd, P-11).
    pub br: f64,
    /// n-Ary 1…32 (PSK; 1 = carrier PLL off). Ignored for QAM.
    pub n_ary: u32,
    /// Constellation family.
    pub kind: ConstellationKind,
    /// Matched RRC filter roll-off (P-14); `None` = RRC off.
    pub rrc: Option<f64>,
    /// Loop speed (P-12).
    pub pll: PllSpeed,
    /// Clock (symbol timing) recovery (P-13).
    pub clock_recovery: bool,
    /// Manual clock phase in symbols (start phase; the only timing without clock recovery).
    pub timing_offset: f64,
    /// Exact phase tune: constant rotation of the output, degrees.
    pub phase_offset_deg: f64,
    /// OQPSK mode (P-22).
    pub offset: OffsetMode,
    /// Coarse carrier acquisition from the X^M line.
    pub afc: bool,
    /// Carrier range (#27): neither the AFC nor the carrier PLL moves the carrier more than
    /// this many Hz from the entered carrier; 0 = auto ([`auto_carrier_range`] × Br).
    /// Older sessions load with 0.
    pub carrier_range: f64,
    /// Passes over the fragment (Continuous mode when > 1).
    pub passes: u32,
    /// NonStop (P-19): reset the loops at the start of every pass.
    pub non_stop: bool,
    /// Most symbols stored (later symbols only update the statistics).
    pub max_symbols: usize,
    /// Symbols with a stored trajectory (8 points each).
    pub trajectory_symbols: usize,
    /// Adaptive equalizer (P-35 stage 1, P-46; [`equalizer`]); off in older sessions, and a
    /// damaged value falls back to the defaults on its own ([`equalizer::deserialize_lenient`]).
    #[serde(deserialize_with = "equalizer::deserialize_lenient")]
    pub eq: EqParams,
}

impl Default for DemodParams {
    fn default() -> Self {
        DemodParams {
            carrier: 0.0,
            br: 1200.0,
            n_ary: 4,
            kind: ConstellationKind::Psk,
            rrc: Some(0.35),
            pll: PllSpeed::Medium,
            clock_recovery: true,
            timing_offset: 0.0,
            phase_offset_deg: 0.0,
            offset: OffsetMode::Off,
            afc: true,
            carrier_range: 0.0,
            passes: 1,
            non_stop: false,
            max_symbols: DEFAULT_MAX_SYMBOLS,
            trajectory_symbols: DEFAULT_TRAJECTORY_SYMBOLS,
            eq: EqParams::default(),
        }
    }
}

impl DemodParams {
    /// The carrier range in Hz ([`Self::carrier_range`], resolved).
    pub fn carrier_range_hz(&self) -> f64 {
        if self.carrier_range > 0.0 && self.carrier_range.is_finite() {
            self.carrier_range
        } else {
            auto_carrier_range(self.kind, self.n_ary) * self.br
        }
    }

    /// The carrier is known: an explicit carrier range ([`Self::carrier_range`] > 0).
    pub fn carrier_known(&self) -> bool {
        self.carrier_range > 0.0 && self.carrier_range.is_finite()
    }

    /// Carrier loop `B_n·T` of `s` during an acquisition (#27): with a known carrier
    /// ([`Self::carrier_known`]) the capped loop from the start
    /// ([`PllSpeed::carrier_bn_at`]), else [`PllSpeed::acquisition_bn_at`].
    pub fn acquisition_bn(&self, s: PllSpeed) -> f64 {
        if self.carrier_known() {
            s.carrier_bn_at(self.br)
        } else {
            s.acquisition_bn_at(self.br)
        }
    }

    /// The reference constellation.
    pub fn constellation(&self) -> Constellation {
        Constellation::new(self.kind, self.n_ary)
    }

    /// Non-fatal warnings for these parameters on `sig` (shown by the UI and the CLI).
    pub fn warnings(&self, sig: &Signal) -> Vec<String> {
        let mut w = Vec::new();
        let a = self.rrc.unwrap_or(1.0);
        if sig.info.kind == sa_core::SignalKind::Real
            && self.carrier.abs() < (1.0 + a) * self.br / 2.0
        {
            w.push(format!(
                "real input with the carrier ({:.1} Hz) below (1+α)·Br/2 = {:.1} Hz: the signal \
                 overlaps its mirror image at 0 Hz and cannot be demodulated cleanly — shift it \
                 up (Shift spectrum) or use I/Q",
                self.carrier,
                (1.0 + a) * self.br / 2.0
            ));
        }
        let sr = sig.info.sample_rate;
        if let Some(a) = self.rrc
            && sig.info.kind == sa_core::SignalKind::Complex
            && (1.0 + a) * self.br > sr
        {
            w.push(format!(
                "the occupied band (1+α)·Br = {:.1} Hz is wider than the sample rate \
                 ({:.1} Hz): the band edges of this I/Q record overlap (aliased)",
                (1.0 + a) * self.br,
                sr
            ));
        }
        if let Some(why) = self.eq_unavailable() {
            w.push(format!("Equalizer off: {why}"));
        } else if self.eq.enabled
            && let Some(why) = self.eq.training.unavailable(&self.constellation())
        {
            w.push(format!("Training off: {why}; the equalizer runs blind"));
        }
        w
    }

    /// Why the equalizer cannot run with these parameters (`None`: it runs when enabled).
    pub fn eq_unavailable(&self) -> Option<&'static str> {
        if !self.eq.enabled {
            None
        } else if self.constellation().is_unmodulated() {
            Some("n-Ary 1 makes no decisions")
        } else if self.offset == OffsetMode::On {
            Some("not available in the OQPSK offset mode")
        } else {
            None
        }
    }

    /// Check the parameters against a signal.
    pub fn check(&self, sig: &Signal) -> Result<(), String> {
        let sr = sig.info.sample_rate;
        if !(sr.is_finite() && sr > 0.0) {
            return Err("the signal has no valid sample rate".into());
        }
        if !(self.br.is_finite() && self.br > 0.0) {
            return Err("set Br (symbol rate) first".into());
        }
        if sig.info.kind == sa_core::SignalKind::Real {
            if self.br > sr / 2.0 {
                return Err(format!(
                    "Br {} Bd is above half the sample rate ({} Hz) of this real record: its \
                     band 0…{} Hz cannot hold the signal (converting it to I/Q does not \
                     widen it; record at a higher rate, or open the original I/Q record)",
                    self.br,
                    sr / 2.0,
                    sr / 2.0
                ));
            }
        } else if self.br > MAX_BR_IQ * sr {
            return Err(format!(
                "Br {} Bd is above {} Bd, the limit for an I/Q record at {} Hz ({}·Fd: the \
                 occupied band (1 + α)·Br must fit in the sample rate)",
                self.br,
                MAX_BR_IQ * sr,
                sr,
                MAX_BR_IQ
            ));
        }
        if !self.carrier.is_finite() {
            return Err("set the carrier first".into());
        }
        if self.kind == ConstellationKind::Psk && !(1..=MAX_N_ARY).contains(&self.n_ary) {
            return Err(format!("n-Ary must be 1…{MAX_N_ARY}"));
        }
        if let Some(a) = self.rrc
            && !(a > 0.0 && a <= 1.0)
        {
            return Err("RRC α must be in (0, 1]".into());
        }
        if !(self.carrier_range.is_finite() && self.carrier_range >= 0.0) {
            return Err("the carrier range must be 0 (auto) or a positive number of Hz".into());
        }
        self.eq.check()?;
        Ok(())
    }
}

/// Default cap of stored symbols.
pub const DEFAULT_MAX_SYMBOLS: usize = 1 << 23;
/// Default number of symbols with a stored trajectory.
pub const DEFAULT_TRAJECTORY_SYMBOLS: usize = 200_000;
/// Trajectory points per symbol.
pub const TRAJ_PTS: usize = 8;
/// Matched-filter span in symbols.
pub const RRC_SPAN: usize = 16;
/// Symbols used by the AFC's X^M line measurement.
pub const AFC_SYMBOLS: usize = 512;
/// Symbols used by the AFC's decision-free coarse estimate (comb disambiguation).
pub const AFC_COARSE_SYMBOLS: usize = 2048;
/// A carrier measured again on a burst after noise (equalizer restart) replaces the one in
/// use only when its X^M line is this much stronger.
pub const AFC_AGAIN_MARGIN: f64 = 1.2;
/// Drift rates (Hz/s of the carrier) tried by the AFC to de-chirp QAM's X^4 block when its
/// line is smeared (Doppler).
pub const AFC_CHIRP_RATES: [f64; 7] = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0];
/// Smallest AFC search range, fraction of Br (the search covers the auto carrier range of
/// the X^M symmetry, [`auto_carrier_range`], at least this).
pub const AFC_RANGE: f64 = 0.1;
/// Largest auto carrier range ([`auto_carrier_range`]), fraction of Br: Br/4 (BPSK), beyond
/// the AFC's search range [`AFC_RANGE`] with room for a Doppler drift the PLL follows
/// (5 Hz/s over 8 s at 300 Bd: 40 Hz).
pub const AUTO_CARRIER_RANGE: f64 = 0.25;

/// Auto carrier range as a fraction of Br (#27): `min(1/4, max(AFC_RANGE, 0.9/M))`, `M` the
/// constellation's rotational symmetry (PSK: n-Ary; QAM: 4, its π/2 symmetry). A
/// decision-directed loop `k·Br/M` off the carrier sees the same decisions every symbol (the
/// constellation turns by `k·2π/M` per symbol) and false-locks there, so the range stays
/// inside the first of those points (90 %: 0.225·Br for QPSK and QAM, 0.1125·Br for 8-PSK),
/// never under the AFC's search range [`AFC_RANGE`] (which it must not cut: PSK-16 keeps
/// 0.1·Br) and never over [`AUTO_CARRIER_RANGE`] (BPSK: Br/4).
pub fn auto_carrier_range(kind: ConstellationKind, n_ary: u32) -> f64 {
    let m = if kind.is_qam() { 4 } else { n_ary.max(1) };
    AUTO_CARRIER_RANGE.min(AFC_RANGE.max(0.9 / f64::from(m)))
}
/// Leak of the carrier loop's frequency towards the AFC's offset (the entered carrier
/// without it) while a PSK carrier has been clearly not locked for [`PLL_UNLOCKED_HOLD`]
/// symbols after it had locked, × the loop's integral gain per symbol (#27; with the AFC
/// on). An unlocked decision-directed loop (heavy multipath, a fade, a gap) takes wrong
/// decisions as its error and its frequency random-walks; at 2400 Bd Fast walked 400 Hz from
/// a known carrier over 10 minutes of an HF modem. A locked loop, an acquisition (no lock
/// yet since the reset or an equalizer restart: a pull-in from a carrier error, with the AFC
/// off or without a confident line) and QAM (whose lock metric stays low while an equalizer
/// converges) are not touched.
pub const PLL_UNLOCKED_LEAK: f64 = 1.0;
/// Acquisition window (symbols after a reset, an equalizer restart or a burst after noise) of
/// Fast and Hard where their Hz cap binds and the carrier is not known (no entered carrier
/// range, [`DemodParams::carrier_known`]) (#27): without a lock by then the loop goes back to
/// the carrier it started from, narrows to the cap and the unlocked leak may act. QPSK
/// +200 Hz at 2400 Bd, 10 dB, AFC off locks after 11 264…12 288 symbols with the uncapped Fast
/// loop (a window of 11 264 loses it), so 16 384 (6.8 s at 2400 Bd) keeps a third of margin;
/// a wide loop that cannot lock (heavy ISI without the equalizer) wanders up to the carrier
/// range meanwhile.
pub const PLL_ACQ_WINDOW: usize = 64 * LOCK_WINDOW;
/// Symbols over which the Hz cap of Fast / Hard ([`PllSpeed::carrier_bn_at`]) blends in
/// after the first lock (#27; the acquisition keeps the uncapped loop's pull-in range).
pub const PLL_CAP_BLEND: usize = 4 * LOCK_WINDOW;
/// Length (symbols) of the running M2M4 S/N that sets the carrier loop's integral gain
/// (task H, [`PllSpeed::carrier_ki_max`]).
pub const KI_SNR_SYMBOLS: f64 = 128.0;
/// Over this many dB below the decision threshold (`SymbolSync::ki_snr_db`, where the gain
/// is full) the integral gain goes from its cap to the full gain (task H,
/// [`PllSpeed::carrier_ki_full`]).
pub const KI_SNR_BLEND_DB: f64 = 3.0;
/// Symbols in a row of a clearly unlocked PSK carrier before [`PLL_UNLOCKED_LEAK`] acts.
pub const PLL_UNLOCKED_HOLD: usize = 4 * LOCK_WINDOW;
/// The longest interval (symbols) between two AFC re-checks of a PSK carrier that stays
/// clearly unlocked (P-12 follow-up, `SymbolSync::recheck_afc`): the first after
/// [`PLL_UNLOCKED_HOLD`] symbols, then twice as long each time up to this.
pub const AFC_RECHECK_MAX: usize = 16 * PLL_UNLOCKED_HOLD;
/// A re-check takes a new carrier only when its X^M line on the block is this many times the
/// line at the tracked, the entered and the previous AFC carrier (`SymbolSync::recheck_afc`).
pub const AFC_RECHECK_MARGIN: f64 = 3.0;
/// A re-checked line within this many of its bins (`Br/(2048·M)`: 2.3 Hz for 8-PSK at
/// 2400 Bd) of the tracked carrier leaves the loop as it is (`SymbolSync::recheck_afc`).
pub const AFC_RECHECK_NEAR_BINS: f64 = 16.0;
/// A re-checked line that keeps less than this fraction of its X^M line once the steady tone
/// at its carrier is removed ([`modulated_line_share`]) is a tone's (a CW interferer), not an
/// M-PSK's, whose line stays with the modulation also when it carries a residual carrier
/// (`SymbolSync::recheck_afc`).
pub const AFC_RECHECK_CW_RATIO: f64 = 0.5;
/// Smallest share of the AFC block's power in a plain-spectrum line taken as an M-PSK's
/// residual carrier and removed before the X^M measurement when the AFC found no line
/// (`SymbolSync::measure_afc`; 8-PSK with 7 % or more of its power in the carrier has no
/// X^8 line, with 5 % it still has).
pub const AFC_RESIDUAL_MIN_SHARE: f64 = 0.02;
/// Symbols per chunk of the piecewise removal of a drifting residual carrier, tried when the
/// removal of one tone over the AFC's block leaves no line (`SymbolSync::measure_afc`):
/// short enough that a drift of 5 Hz/s moves the carrier by 0.5 Hz within a chunk at
/// 2400 Bd, long enough for the tone to stand out (bin Br/256).
pub const AFC_RESIDUAL_CHUNK: usize = 256;
/// Symbols after an equalizer (re)start or a new acquisition for which the acquisition keeps
/// the full integral gain while the equalizer is blind (CMA), without an AFC line: the CMA's
/// warm-up and its shortest stretch in a mode (`SymbolSync::carrier_ki`).
pub const PLL_CMA_FULL_GAIN: usize = equalizer::EQ_WARMUP + equalizer::EQ_MIN_MODE_SYMBOLS;
/// Normalized lock metric (see [`DemodStats::carrier_lock`]) under which the loop counts as
/// clearly unlocked for [`PLL_UNLOCKED_LEAK`].
pub const PLL_UNLOCKED_BELOW: f64 = 0.5 * CARRIER_LOCK_THRESHOLD;
/// Chunk (symbols) of the AFC's burst-onset search after a lead-in.
pub const AFC_ONSET_CHUNK: usize = 16;
/// A lead-in chunk is this many dB under the burst level.
pub const AFC_ONSET_DB: f64 = 10.0;
/// Longest lead-in the AFC skips, symbols.
pub const AFC_ONSET_MAX: usize = 4 * AFC_COARSE_SYMBOLS;
/// A drop of the fade guard at least this many strobes long that the carrier loop did not
/// stay locked through is a gap: the AFC measures the burst after it again
/// (`SymbolSync::gap_ended`).
pub const AFC_GAP_MIN: usize = LOCK_WINDOW;
/// … and the fade guard's reference at its start over its mean raw power at least this (7 dB;
/// the drop's median is 10 dB under the reference by its definition, its mean holds the
/// noise's spread: a fade of 0.3 s at −12 dB of an 8-PSK at Es/N0 14 dB reads 9.2…9.4).
pub const AFC_GAP_RATIO: f64 = 5.0;
/// Strobes of such a drop from which an AFC measurement without a line after it still starts
/// a new carrier acquisition (`SymbolSync::gap_afc`): a gap at least as long as the AFC's
/// block (0.85 s at 2400 Bd). A shorter one is a fade, whose two-path Rayleigh block often
/// shows no X^M line while the loop still holds the carrier (8-PSK at 1200 Bd, a second path
/// at −6 dB, 2 Hz Doppler, Hard with the equalizer: such a restart let p90 of the carrier
/// error go 1.9 → 10.9 Hz). The threshold is in strobes, so it is 2048·T: 0.85 s at 2400 Bd
/// but 6.8 s at 300 Bd (at a low Br a shorter gap without a line keeps the tracked carrier).
pub const AFC_GAP_LONG: usize = AFC_COARSE_SYMBOLS;
/// Symbols demodulated each way by the OQPSK detection.
pub const OFFSET_DETECT_SYMBOLS: usize = 4000;
/// Input chunk of the front-end.
const CHUNK: usize = 1 << 20;
/// Symbols between two recorded [`TrackPoint`]s.
pub const TRACK_EVERY: usize = 64;

/// Running estimates of the demodulator's generators (SA's tracked `Carrier` / `BR`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct TrackPoint {
    /// Symbols demodulated so far (all passes).
    pub symbol: usize,
    /// Carrier: entered `Fc` + AFC + carrier PLL frequency, Hz (document frequency).
    pub carrier_hz: f64,
    /// Clock: entered `Br` corrected by the clock loop's integral term, Bd.
    pub br: f64,
}

/// Consumer of streamed [`TrackPoint`]s.
pub type TrackSink<'a> = dyn FnMut(TrackPoint) + 'a;

/// One demodulated symbol.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Symbol {
    /// Soft symbol after AGC, carrier derotation and phase tune.
    pub z: Complex32,
    /// Hard decision (constellation index).
    pub index: u8,
    /// Carrier phase error, rad.
    pub phase_err: f32,
    /// Timing error (normalized Gardner output).
    pub timing_err: f32,
    /// Carrier frequency estimate, Hz (document frequency; the tracked carrier of
    /// [`SymbolSync::tracked`]).
    pub freq_hz: f32,
}

/// Highest symbol rate PhasePlane accepts on an I/Q (complex) input, as a fraction of the
/// sample rate (P-11). The complex band −Fd/2…Fd/2 holds a signal whose occupied band
/// `(1 + α)·Br` is at most Fd: Br up to Fd/(1 + α), 0.8·Fd for α = 0.25 (0.74·Fd for
/// α = 0.35); the loops and the matched filter run on an upsampled copy
/// ([`FrontEnd::for_input`]). A real input keeps the limit Fd/2 (its band 0…Fd/2 cannot hold
/// more; converting it to I/Q does not widen it).
pub const MAX_BR_IQ: f64 = 0.8;

/// An I/Q input with fewer samples per symbol than this is upsampled by the front-end
/// ([`upsampling`]).
pub const UPSAMPLE_BELOW_SPS: f64 = 2.0;

/// Samples per symbol the upsampled front-end gives at least ([`upsampling`]).
pub const UPSAMPLED_MIN_SPS: f64 = 4.0;

/// Integer upsampling factor of the front-end for sample rate `sr`, symbol rate `br` and a
/// `real` or I/Q input: 1 for a real input or at least [`UPSAMPLE_BELOW_SPS`] samples per
/// symbol, else the smallest `L` with `L·sr/br ≥` [`UPSAMPLED_MIN_SPS`] (Br = 0.8·Fd → 4,
/// 5 samples per symbol; Br = Fd/2 + ε → 3).
pub fn upsampling(sr: f64, br: f64, real: bool) -> usize {
    let sps = sr / br;
    if real || !(sps.is_finite() && sps > 0.0) || sps >= UPSAMPLE_BELOW_SPS {
        1
    } else {
        ((UPSAMPLED_MIN_SPS / sps).ceil() as usize).clamp(1, 16)
    }
}

/// Matched filter, mixer and decimator (see the module docs).
#[derive(Debug)]
pub struct FrontEnd {
    fir: Fir,
    sr: f64,
    carrier: f64,
    decim: usize,
    /// Integer upsampling factor `L` ahead of the filter (1 unless an I/Q input has fewer
    /// than [`UPSAMPLE_BELOW_SPS`] samples per symbol, see [`upsampling`]).
    up: usize,
    br: f64,
}

impl FrontEnd {
    /// Front-end for sample rate `sr`, carrier `carrier`, symbol rate `br`, matched RRC
    /// roll-off `rrc` (`None` → a wide ±2.5·Br low-pass, see [`wide_lowpass_taps`]).
    pub fn new(sr: f64, carrier: f64, br: f64, rrc: Option<f64>) -> FrontEnd {
        Self::for_input(sr, carrier, br, rrc, false)
    }

    /// [`FrontEnd::new`] for a real (`real = true`) or complex input. With RRC off a real
    /// input's wide low-pass stays below its image at −2·Fc ([`wide_lowpass_taps_real`]).
    ///
    /// An I/Q input with fewer than [`UPSAMPLE_BELOW_SPS`] samples per symbol (Br above
    /// Fd/2 up to [`MAX_BR_IQ`]·Fd, P-11) is upsampled by the integer [`upsampling`] factor
    /// `L` inside the filter (zero-stuffing, the filter at `L·Fd` both interpolates and
    /// matches): the synchronizer then sees at least 4 samples per symbol. The factor depends
    /// only on `sr`, `br` and `real`, so the wide front-end of the AFC's cyclic check stays
    /// aligned with the matched one.
    pub fn for_input(sr: f64, carrier: f64, br: f64, rrc: Option<f64>, real: bool) -> FrontEnd {
        let up = upsampling(sr, br, real);
        let fr = sr * up as f64;
        let sps_in = fr / br;
        let decim = ((sps_in / 8.0).floor() as usize).max(1);
        let taps = match rrc {
            Some(a) => fir::rrc_taps(sps_in, a, RRC_SPAN),
            None if real => wide_lowpass_taps_real(sr, br, carrier),
            None if up > 1 => {
                // The images of the zero-stuffing start beyond ±Fd/2: the wide low-pass
                // (±2.5·Br, wider than the record's band here) is cut to ±0.45·Fd with its
                // stop band from ±Fd/2 — the whole I/Q band but its edges passes.
                lowpass_odd((2.5 * br).min(0.45 * sr), (0.1 * sr).min(br), fr)
            }
            None => wide_lowpass_taps(sr, br),
        };
        // Zero-stuffing leaves the in-band amplitude at 1/L: the taps' DC gain L restores it.
        let taps: Vec<f64> = taps.iter().map(|t| t * up as f64).collect();
        FrontEnd {
            fir: Fir::from_real(&taps),
            sr,
            carrier,
            decim,
            up,
            br,
        }
    }

    /// Decimation factor.
    pub fn decimation(&self) -> usize {
        self.decim
    }

    /// Upsampling factor ahead of the filter (1: none).
    pub fn upsampling(&self) -> usize {
        self.up
    }

    /// Output sample rate.
    pub fn out_rate(&self) -> f64 {
        self.sr * self.up as f64 / self.decim as f64
    }

    /// Output samples per symbol.
    pub fn sps(&self) -> f64 {
        self.out_rate() / self.br
    }

    /// Baseband samples for the input positions `a + j·D/L` in `[a + j0·D/L, min(b, a + j1·D/L))`
    /// (`L` the [upsampling](Self::upsampling) factor, 1 for most inputs).
    pub fn block(
        &self,
        x: &Samples,
        (a, b): (usize, usize),
        (j0, j1): (usize, usize),
        progress: Progress<'_>,
    ) -> Result<Vec<Complex32>, OpError> {
        let (d, up) = (self.decim, self.up);
        // Indices on the filter's grid (`L·Fd`, relative to `a`).
        let m0 = j0 * d;
        let m1 = (j1 * d).min(b.saturating_sub(a) * up);
        if m1 <= m0 {
            return Ok(Vec::new());
        }
        let delay = self.fir.delay();
        // Mixed (zero-stuffed) input over [m0 − delay, m1 + delay), zero outside [a, b).
        let lo = m0 as isize - delay as isize;
        let len = m1 - m0 + 2 * delay;
        let mut u = vec![Complex32::new(0.0, 0.0); len];
        let w = -TAU * self.carrier / self.sr;
        let step = C64::from_polar(1.0, w);
        let mut ph = C64::new(0.0, 0.0);
        // The input sample the recursive oscillator `ph` is at, and samples since anchoring.
        let mut ph_at = usize::MAX;
        let mut since = 0usize;
        for (i, o) in u.iter_mut().enumerate() {
            let m = lo + i as isize;
            if m < 0 || !(m as usize).is_multiple_of(up) {
                continue;
            }
            let n = a + m as usize / up;
            if n >= b {
                continue;
            }
            // L = 1: the anchor of before (every 4096 buffer positions), bit-identical; with
            // upsampling every 4096 input samples and after any gap.
            let anchor = if up == 1 {
                i % 4096 == 0 || ph.re == 0.0 && ph.im == 0.0
            } else {
                n != ph_at || since >= 4096
            };
            if anchor {
                ph = sa_dsp::spectral::phasor(n, -self.carrier, self.sr);
                since = 0;
            }
            let v = match x {
                Samples::Real(r) => C64::new(f64::from(r[n]), 0.0),
                Samples::Complex(c) => C64::new(f64::from(c[n].re), f64::from(c[n].im)),
            } * ph;
            *o = Complex32::new(v.re as f32, v.im as f32);
            ph *= step;
            ph_at = n + 1;
            since += 1;
        }
        let mut full = vec![Complex32::new(0.0, 0.0); m1 - m0];
        self.fir.process(
            Input::Complex(&u),
            &mut full,
            delay,
            &|_, y, dst: &mut [Complex32]| {
                for (o, v) in dst.iter_mut().zip(y) {
                    *o = Complex32::new(v.re as f32, v.im as f32);
                }
            },
            progress,
        )?;
        Ok(full.into_iter().step_by(d).collect())
    }

    /// Number of output samples for the input range `[a, b)`.
    pub fn out_len(&self, (a, b): (usize, usize)) -> usize {
        (b.saturating_sub(a) * self.up).div_ceil(self.decim)
    }
}

/// `z` with its magnitude limited to `lim` (the phase kept); unchanged without a limit.
fn limit(z: Complex32, lim: Option<f32>) -> Complex32 {
    match lim {
        Some(l) if z.norm() > l => z * (l / z.norm()),
        _ => z,
    }
}

/// How much of the X^M line (magnitude-normalized, at `m·f`) of `block` (sample rate `sr`)
/// is left once the steady tone at its carrier `f` is removed: the first-moment line (the
/// raw block's) is searched within ±`res` of `f` (17 points), its tone (that frequency, its
/// complex amplitude) is subtracted, and the ratio of the X^M lines after and before, each
/// over its local floor (4…11 bins either side), is returned (the line before counted as at
/// least three floors). An M-PSK keeps its line (a residual
/// carrier of the signal is a line of the PSK at the same carrier: removing it leaves the
/// modulation, ≥ 1); a line made by a tone collapses with the tone (a CW in a gap, or a tone
/// as strong as a PSK at another carrier: ≪ 1). Scale-free, so a residual carrier of any
/// size short of the whole signal is no tone (P-12 follow-up, `SymbolSync::recheck_afc`).
pub fn modulated_line_share(block: &[Complex32], sr: f64, m: u32, f: f64, res: f64) -> f64 {
    let mf = f64::from(m);
    let n = block.len().max(1) as f64;
    // The X^M line's power over its local floor (the mean power 4…11 bins of the block either
    // side: the X^M self-noise of a shaped PSK is not white), and the floor.
    let bin = sr / n;
    let excess = |x: &[Complex32]| {
        let w = involution::power(x, m, Normalize::Magnitude);
        let at = |g: f64| dtft(&w, sr, g).norm_sqr();
        let line = at(mf * f);
        let fl = (4..12)
            .flat_map(|k| [-1.0, 1.0].map(|sg| at(mf * f + sg * f64::from(k) * bin)))
            .sum::<f64>()
            / 16.0;
        ((line - fl).max(0.0), fl)
    };
    // At least a few floors (a line barely over the floor, or a PSK whose large residual
    // carrier bends its constellation: its line comes back with the carrier removed).
    let (before, fl) = excess(block);
    let before = before.max(3.0 * fl);
    if before.is_nan() || before <= 0.0 {
        return 0.0;
    }
    let (f1, a) = (-8..=8)
        .map(|k| {
            let g = f + f64::from(k) * res / 8.0;
            (g, dtft(block, sr, g))
        })
        .fold((f, C64::new(0.0, 0.0)), |b, c| {
            if c.1.norm() > b.1.norm() { c } else { b }
        });
    let rest: Vec<Complex32> = block
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let t = a * sa_dsp::spectral::phasor(i, f1, sr);
            x - Complex32::new(t.re as f32, t.im as f32)
        })
        .collect();
    (excess(&rest).0 / before).sqrt()
}

/// `block` with the tone `a·e^{j2πfi/sr}` subtracted.
fn remove_tone(block: &[Complex32], sr: f64, f: f64, a: C64) -> Vec<Complex32> {
    block
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let t = a * sa_dsp::spectral::phasor(i, f, sr);
            x - Complex32::new(t.re as f32, t.im as f32)
        })
        .collect()
}

/// `x` with a drifting tone near `f` Hz removed piecewise over its first `span` samples, in
/// chunks of `chunk` samples (the last one takes the remainder): per chunk its frequency by
/// Measurement of Freq within ±2 of the chunk's bins of the previous chunk's (the first:
/// of `f`) and its amplitude there, subtracted from the chunk. The rest of `x` is kept.
/// Returns the cleaned samples and the tone's mean frequency over the first `first` samples
/// (the chunks within them); `None` when a chunk has no tone.
fn remove_tone_tracked(
    x: &[Complex32],
    sr: f64,
    f: f64,
    span: usize,
    chunk: usize,
    first: usize,
) -> Option<(Vec<Complex32>, f64)> {
    let span = span.min(x.len());
    if chunk < 64 || span < chunk {
        return None;
    }
    let mut out = x.to_vec();
    let n = span / chunk;
    let (mut fk, mut sum, mut cnt) = (f, 0.0, 0usize);
    for k in 0..n {
        let a0 = k * chunk;
        let b0 = if k + 1 == n { span } else { a0 + chunk };
        let c = &x[a0..b0];
        let bin = sr / c.len() as f64;
        let cs: Samples = c.to_vec().into();
        fk = sa_dsp::measure::tone(&cs, sr, fk - 2.0 * bin, fk + 2.0 * bin)?.freq;
        let a = dtft(c, sr, fk);
        for (o, v) in out[a0..b0].iter_mut().zip(remove_tone(c, sr, fk, a)) {
            *o = v;
        }
        if a0 < first {
            sum += fk;
            cnt += 1;
        }
    }
    Some((out, sum / cnt.max(1) as f64))
}

/// `Σ w[i]·e^{−j2πfi/sr} / n`.
pub fn dtft(w: &[Complex32], sr: f64, f: f64) -> C64 {
    let mut acc = C64::new(0.0, 0.0);
    let step = C64::from_polar(1.0, -TAU * f / sr);
    let mut ph = C64::new(1.0, 0.0);
    for (i, v) in w.iter().enumerate() {
        if i % 4096 == 0 {
            ph = sa_dsp::spectral::phasor(i, -f, sr);
        }
        acc += C64::new(f64::from(v.re), f64::from(v.im)) * ph;
        ph *= step;
    }
    acc / w.len().max(1) as f64
}

/// Decision-free coarse carrier offset (Hz) of baseband samples: the mean phase increment
/// `arg Σ x[n+1]·x̄[n]` (unbiased for a symmetric spectrum; a filter centred on the old guess
/// halves it).
pub fn coarse_offset(x: &[Complex32], sr: f64) -> f64 {
    let mut acc = C64::new(0.0, 0.0);
    for w in x.windows(2) {
        let v = w[1] * w[0].conj();
        acc += C64::new(f64::from(v.re), f64::from(v.im));
    }
    acc.arg() * sr / TAU
}

/// `true` if the strongest line of `w` within ±`lim` Hz stands out of the band's noise
/// (the AFC's strict fallback test, false alarm ≈ 1e-4 per block): a group of 3, 7 or 15
/// adjacent periodogram bins (a line smeared by drift spreads into its neighbours, a noise
/// peak does not) exceeds the CFAR threshold for its width over the band's bins, the mean
/// bin power estimated robustly as median / ln 2. The periodogram is computed at the block's
/// own length (no zero padding: independent bins; the zero-padded first version had 13–300×
/// the false alarms whenever the length was not a power of two).
///
/// It guards the AFC's fallback peak (taken when Measurement of Freq found no significant
/// line). The old fallback, a fixed 5 % of the mean magnitude, sat below the noise maximum:
/// X^4 of matched-filtered noise is coloured, and on pure noise its strongest peak in the band
/// is ≈ 11 % of the mean magnitude. A GMSK burst with the V marker in the noise before it
/// pulled the carrier +730 Hz in every PLL mode (`fix6`).
pub fn peak_significant(w: &[Complex32], sr: f64, lim: f64) -> bool {
    band_peak(w, sr, -lim, lim, AFC_LN_PFA_STRICT).is_some()
}

/// Periodogram of `w` (FFT at its own length: no zero padding, so the bins are independent)
/// restricted to `[lo, hi]` Hz: `(frequencies, powers)` in frequency order.
fn band_periodogram(w: &[Complex32], sr: f64, lo: f64, hi: f64) -> (Vec<f64>, Vec<f64>) {
    use rustfft::num_complex::Complex as C;
    let n = w.len();
    let mut buf: Vec<C<f64>> = w
        .iter()
        .map(|v| C::new(f64::from(v.re), f64::from(v.im)))
        .collect();
    rustfft::FftPlanner::new()
        .plan_fft_forward(n)
        .process(&mut buf);
    let df = sr / n as f64;
    let half = n / 2;
    (0..n)
        .map(|j| (j + n - half) % n)
        .map(|k| {
            let f = if k < n - half {
                k as f64 * df
            } else {
                (k as f64 - n as f64) * df
            };
            (f, buf[k].norm_sqr())
        })
        .filter(|(f, _)| *f >= lo && *f <= hi)
        .unzip()
}

/// Group widths (bins) of the CFAR line test: a stable line falls in 1–2 bins (3 holds it
/// wherever it lies), a drifting or Doppler-smeared one spreads over more.
const PEAK_WIDTHS: [usize; 3] = [3, 7, 15];

/// The most significant group of adjacent periodogram bins of `w` in `[lo, hi]` Hz (widths
/// [`PEAK_WIDTHS`]) if it passes a CFAR test with a false-alarm probability `e^{−ln_pfa}` over
/// the band and all widths (see [`peak_significant`]): returns its centre frequency.
fn band_peak(w: &[Complex32], sr: f64, lo: f64, hi: f64, ln_pfa: f64) -> Option<f64> {
    if w.len() < 16 {
        return None;
    }
    let (f, p) = band_periodogram(w, sr, lo, hi);
    if p.len() < 8 {
        return None;
    }
    let mut sorted = p.clone();
    sorted.sort_by(f64::total_cmp);
    let mean = sorted[sorted.len() / 2] / std::f64::consts::LN_2;
    if mean <= 0.0 {
        return None;
    }
    let widths: Vec<usize> = PEAK_WIDTHS
        .into_iter()
        .filter(|&k| k == PEAK_WIDTHS[0] || 4 * k <= p.len())
        .collect();
    // Bonferroni over the widths.
    let ln_pfa = ln_pfa + (widths.len() as f64).ln();
    let mut best: Option<(f64, f64)> = None;
    for k in widths {
        let t = group_threshold(p.len() as f64, k, ln_pfa);
        let mut sum: f64 = p[..k].iter().sum();
        let mut top = (sum, 0usize);
        for i in k..p.len() {
            sum += p[i] - p[i - k];
            if sum > top.0 {
                top = (sum, i + 1 - k);
            }
        }
        let excess = top.0 / (t * mean);
        if excess > 1.0 && best.is_none_or(|b| excess > b.0) {
            best = Some((excess, f[top.1 + k / 2]));
        }
    }
    best.map(|b| b.1)
}

/// Threshold (in mean bin powers) of the largest of `b` sums of `k` independent exponential
/// bins for a false alarm `e^{−ln_pfa}`: per sum `P(X > t) ≈ e^{−t}·t^{k−1}/(k−1)!`, so
/// `t = ln b + ln_pfa + (k−1)·ln t − ln (k−1)!` (fixed point).
fn group_threshold(b: f64, k: usize, ln_pfa: f64) -> f64 {
    let b = b.max(2.0);
    let lnfact: f64 = (1..k).map(|i| (i as f64).ln()).sum();
    let mut t = b.ln() + ln_pfa + k as f64;
    for _ in 0..30 {
        t = (b.ln() + ln_pfa + (k as f64 - 1.0) * t.ln() - lnfact).max(1.0);
    }
    t
}

/// `true` if the line of `w` at `f0` dominates the band `[lo, hi]` Hz: the strongest group of
/// [`PEAK_WIDTHS`]`[0]` adjacent periodogram bins within ±2 bins of `f0` holds at least
/// `ratio` × the power of the strongest such group elsewhere in the band, outside
/// ±max([`AFC_DOMINANCE_GUARD`] bins, `guard` Hz) of `f0` and of its comb members
/// `f0 + j·comb` (`comb` 0: none; `guard` covers the spread of a drifting line). The clock sidelines of X^M (`M·Fc ± k·Br`) are expected and are handled by
/// [`comb_centre`]; any other line of comparable strength makes the estimate ambiguous.
///
/// Both are measured near their peaks (task H): `f0`'s group on a grid shifted so that `f0`
/// falls on a bin, the others on that grid and on one half a bin from it (on the plain grid a
/// line half a bin off loses 0.7 dB to the sidelobes and another line can gain as much). On a
/// STANAG 4285 record the carrier's X^8 line and its strongest other line swapped 1.4 dB of
/// their ratio with the entered carrier, and the AFC abstained on every third 0.2 Hz step of
/// the entered carrier.
pub fn line_dominates(
    w: &[Complex32],
    sr: f64,
    f0: f64,
    band: (f64, f64),
    comb: f64,
    guard: f64,
    ratio: f64,
) -> bool {
    line_dominates_on(w, sr, f0, band, comb, guard, ratio, true)
}

/// [`line_dominates`]; `peaks` false: the plain bin grid only (QAM, as before task H).
#[allow(clippy::too_many_arguments)]
fn line_dominates_on(
    w: &[Complex32],
    sr: f64,
    f0: f64,
    (lo, hi): (f64, f64),
    comb: f64,
    guard: f64,
    ratio: f64,
    peaks: bool,
) -> bool {
    if w.len() < 16 {
        return false;
    }
    let df = sr / w.len() as f64;
    // The periodogram on the grid shifted by `eps` (its bins at `j·df + eps`).
    let on_grid = |eps: f64| {
        let shifted: Vec<Complex32> = w
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let ph = -std::f64::consts::TAU * eps * i as f64 / sr;
                v * Complex32::from_polar(1.0, ph as f32)
            })
            .collect();
        let (f, p) = band_periodogram(&shifted, sr, lo - eps, hi - eps);
        (f.into_iter().map(|x| x + eps).collect::<Vec<f64>>(), p)
    };
    let eps = if peaks {
        f0 - (f0 / df).round() * df
    } else {
        0.0
    };
    let grids: &[f64] = if peaks { &[0.0, 0.5] } else { &[0.0] };
    let k = PEAK_WIDTHS[0];
    let near_comb = |x: f64| {
        let d = x - f0;
        let d = if comb > 0.0 {
            d - (d / comb).round() * comb
        } else {
            d
        };
        d.abs() <= (AFC_DOMINANCE_GUARD as f64 * df).max(guard)
    };
    let (mut own, mut other) = (0.0f64, 0.0f64);
    // `f0` on a bin, and half a bin from it: every line is measured at least once within a
    // quarter bin of its peak.
    for (j, &g) in grids.iter().enumerate() {
        let (f, p) = on_grid(eps + g * df);
        if p.len() < 2 * k + 2 * AFC_DOMINANCE_GUARD {
            return true;
        }
        for i in 0..=p.len() - k {
            let sum: f64 = p[i..i + k].iter().sum();
            let c = f[i + k / 2];
            if (c - f0).abs() <= 2.0 * df {
                if j == 0 {
                    own = own.max(sum);
                }
            } else if !near_comb(c) {
                other = other.max(sum);
            }
        }
    }
    own > 0.0 && own >= ratio * other
}

/// Power ratio (3 dB) by which an AFC fallback line must dominate the other lines of the
/// band ([`line_dominates`]). A line that passed the strict CFAR test stands ≈ 4 dB over the
/// largest noise peak of a white floor; a periodic frame (the probe of a serial-tone HF modem
/// puts lines at Br/256 spacing into X^M) or the coloured self-noise of multipath gives
/// several lines of comparable strength, none of them reliably the carrier.
pub const AFC_DOMINANCE: f64 = 2.0;
/// Bins around the line (and its comb members) excluded from the runner-up of
/// [`line_dominates`].
pub const AFC_DOMINANCE_GUARD: usize = 6;

/// `ln(1/P_fa)` of the AFC's strict fallback-peak test (P_fa ≈ 1.2e-4 per block).
pub const AFC_LN_PFA_STRICT: f64 = 9.0;
/// `ln(1/P_fa)` of the loose test (P_fa ≈ 1e-2), used only with a confirming second block.
pub const AFC_LN_PFA_LOOSE: f64 = 4.6;
/// Carrier drift (fraction of Br) allowed between the two blocks of the loose test.
pub const AFC_CONFIRM_DRIFT: f64 = 0.005;

/// Largest distance (fraction of the comb spacing Br/M, in carrier units) between a member
/// of the AFC's X^M comb (inside the search, within 10 dB of the strongest line) and the
/// decision-free coarse estimate for the member to be taken without the comb pick
/// ([`comb_centre`]) (#27). QPSK at 1200 Bd, carrier +210…+265 Hz at 8 and
/// 20 dB: the coarse estimate is 7…36 Hz under the line (the matched filter centred on the
/// entered carrier cuts the far band edge), ≤ 0.12 of Br/4.
pub const AFC_CONFIRM_SPACING: f64 = 0.25;

// #27 / P-12: the near-edge gates below (AFC_CONFIRM_SPACING / _EDGE / _AMP / _SIGMAS) are
// empirical, fitted on QPSK near the edge and random 3-path channels with narrow margins;
// a deeply tilted channel with a small offset can pass them (a +Br/4 alias). They act only
// on the fallback path, where the cyclic carrier check (`cyclic`) is not used: no
// significant feature (offset QPSK has none at Br, nor a band without excess bandwidth),
// PSK-16 and up (`CYCLIC_MAX_ORDER`), a PSK comb with a clear winner (the check is
// skipped). Without them that path took the sideline Br/4 away on near-edge OQPSK (31 of
// 360 records, P-12 tester).

/// Smallest carrier offset (fraction of Br) of a comb member confirmed by the coarse estimate
/// (#27, [`AFC_CONFIRM_SPACING`]). Below it the comb pick with the prior takes the carrier of
/// a clean signal (QPSK at 1200 Bd, +225 Hz = 0.1875·Br at 8 and 20 dB: all right) and a
/// confirmation could only follow a coarse estimate biased by multipath (QPSK at 1000 Bd
/// through random 3-path channels: members at 0.18…0.19·Br "confirmed" 250 Hz from the
/// carrier, two of them with no other test failing). The first QPSK record that needed it
/// is at 0.1933·Br (+232 Hz at 1200 Bd, 8 dB): a narrow margin on both sides.
pub const AFC_CONFIRM_EDGE: f64 = 0.1925;

/// Smallest amplitude of the confirmed member's X^M line relative to the comb pick's
/// ([`AFC_CONFIRM_SPACING`]). Near the edge the carrier's line is about as strong as the
/// sideline the prior picks (QPSK at 1200 Bd, +232…+265 Hz: 0.886…1.31); the two wrongly
/// confirmed members through multipath that pass the other tests are weaker (0.587, 0.791).
pub const AFC_CONFIRM_AMP: f64 = 0.84;

/// Largest distance of the coarse estimate from a confirmed member, in its σ
/// ([`AFC_CONFIRM_SPACING`]; QPSK at 1200 Bd near the edge: 0.3…3.1σ, the matched filter's
/// cut of the far band edge pulling it up to 41 Hz under the carrier).
pub const AFC_CONFIRM_SIGMAS: f64 = 4.0;

/// Smallest significance (matched score over its noise σ, [`cyclic::cyclic_carrier`]) of the
/// cyclic feature at cycle frequency Br for the AFC to choose the X^M comb member with it
/// (P-12). Pure noise: median 1.3, under 6 in 2000 blocks; a shaped BPSK / QPSK / 8-PSK /
/// QAM-16 (roll-off 0.2…0.5, Es/N0 6 dB, 2048 symbols): over 40; a deep multipath notch at a
/// band edge can bring it under, and the comb pick then falls back to the coarse estimate and
/// the prior. An offset QPSK (balanced I / Q half a symbol apart) has no feature at Br.
pub const CYCLIC_MIN_Z: f64 = 8.0;

/// Half-width (bins of the X^M block) of the refinement around a comb member that is not the
/// measured line ([`comb_centre`]).
pub const AFC_REFINE_BINS: f64 = 4.0;

/// Largest X^M order M for which the cyclic check chooses the comb member (P-12). Half the
/// comb step, Br/(2M), must exceed the estimate's bias through multipath (up to ≈ 0.1·Br at
/// roll-off 0.5; 8-PSK: 0.0625·Br, no wrong member in the sweep); for PSK-16 it is
/// 0.031·Br, where a biased estimate would pick the neighbouring member or abstain, so PSK-16
/// and up keep the coarse estimate and the prior.
pub const CYCLIC_MAX_ORDER: u32 = 8;

/// Roll-off assumed by the cyclic check's kernel with the RRC filter off.
pub const CYCLIC_DEFAULT_ALPHA: f64 = 0.35;

/// Prior standard deviation of the carrier error, fraction of Br ([`comb_centre`]).
pub const AFC_PRIOR: f64 = 0.05;

/// Amplitude ratio (10 dB) above which the strongest comb candidate wins outright in
/// [`comb_centre`] (a dominant centre line, e.g. QPSK: ≈ 14 dB over its sidelines). Smaller
/// margins are not decisive: the members of a flat comb (PSK-16 at N = 16) scatter by several
/// dB with noise — a sideline was measured 7.8 dB above the true centre.
pub const COMB_CLEAR_RATIO: f64 = 3.162_277_7;

/// Weight of the line-amplitude evidence against the coarse estimate in [`comb_centre`].
const COMB_AMP_WEIGHT: f64 = 5.0;

/// Carrier line among the comb `f + j·br` (j = −3…3, accepted by `allowed`) of `x^M`. If the
/// strongest candidate's triplet evidence `S_j` beats the runner-up by more than 10 dB it is
/// the carrier; otherwise, among the candidates within 10 dB, the maximum of `5·ln(S_j/S_max) − ½·((c_j/M − coarse)/σ)² − ½·(c_j/M / prior)²` (the
/// last term, optional: the entered carrier is normally within a few % of Br), where `S_j = |A(c)| +
/// 2·min(|A(c − br)|, |A(c + br)|)` is the triplet evidence (decisive when the comb has a
/// clear centre, PSK-8) and `coarse ± σ` the decision-free estimate of the offset (decisive
/// for a flat comb, PSK-16; σ is at least Br/(4M) because the estimate can be biased).
#[allow(clippy::too_many_arguments)]
pub fn comb_centre(
    w: &[Complex32],
    sr: f64,
    f: f64,
    br: f64,
    m: f64,
    coarse: f64,
    sigma: f64,
    prior: Option<f64>,
    allowed: impl Fn(f64) -> bool,
) -> f64 {
    let cands = comb_evidence(w, sr, f, br, allowed);
    let smax = cands.iter().map(|c| c.1).fold(0.0, f64::max);
    if smax <= 0.0 {
        return f;
    }
    // A clear amplitude winner (> 10 dB over the runner-up) is taken as it is: the coarse
    // estimate may be biased (noise, a clipped band) and only decides among the candidates
    // within 10 dB.
    if let Some(c) = clear_winner(&cands) {
        return c;
    }
    // The coarse estimate's uncertainty is at least a quarter of the ambiguity Br/M (bias).
    let sigma = sigma.max(br / (4.0 * m));
    cands
        .iter()
        .filter(|c| c.1 * COMB_CLEAR_RATIO >= smax)
        .map(|&(c, sc)| {
            let d = (c / m - coarse) / sigma;
            let pr = prior.map_or(0.0, |p| c / m / p);
            (
                c,
                COMB_AMP_WEIGHT * (sc / smax).max(1e-9).ln() - 0.5 * d * d - 0.5 * pr * pr,
            )
        })
        .max_by(|x, y| x.1.total_cmp(&y.1))
        .map_or(f, |c| c.0)
}

/// The comb members `f + j·br` (j = −3…3, accepted by `allowed`) of `x^M` (`w` at `sr`) with
/// their triplet evidence `|A(c)| + 2·min(|A(c − br)|, |A(c + br)|)` ([`comb_centre`]).
fn comb_evidence(
    w: &[Complex32],
    sr: f64,
    f: f64,
    br: f64,
    allowed: impl Fn(f64) -> bool,
) -> Vec<(f64, f64)> {
    let a = |x: f64| dtft(w, sr, x).norm();
    (-3..=3)
        .map(|j| f + f64::from(j) * br)
        .filter(|c| allowed(*c))
        .map(|c| (c, a(c) + 2.0 * a(c - br).min(a(c + br))))
        .collect()
}

/// The member of `cands` ([`comb_evidence`]) whose evidence is over [`COMB_CLEAR_RATIO`]
/// (10 dB) times every other's, if any (a single candidate is one; none without evidence).
fn clear_winner(cands: &[(f64, f64)]) -> Option<f64> {
    let mut sorted: Vec<&(f64, f64)> = cands.iter().collect();
    sorted.sort_by(|x, y| y.1.total_cmp(&x.1));
    let top = sorted.first().filter(|c| c.1 > 0.0)?;
    (sorted.len() < 2 || top.1 >= COMB_CLEAR_RATIO * sorted[1].1).then_some(top.0)
}

/// Front-end filter with RRC off: Kaiser low-pass, −6 dB at 2.5·Br, transition Br, 60 dB,
/// unit DC gain. Wide enough that rectangular chips keep their value at the chip centre (the
/// Gibbs ripple of a narrow ±1.15·Br filter biased DCF77-like ±15.6° to ±18°) and that
/// constant-envelope signals (GMSK, OQPSK) keep their shape; rejects the image at −2·Fc.
pub fn wide_lowpass_taps(sr: f64, br: f64) -> Vec<f64> {
    lowpass_odd(2.5 * br, br, sr)
}

/// [`wide_lowpass_taps`] for a real input at carrier `carrier`: after the mixer its image sits
/// at −2·Fc with the signal's width, taken as ±0.75·Br (roll-off up to 0.5; a rectangular
/// pulse's image has no edge). Only when the image's inner edge `2·|Fc| − 0.75·Br` comes
/// inside the wide filter's −6 dB point 2.5·Br (the image in its passband or the upper half
/// of its transition, not just grazing its stop band) is the transition halved to Br/2 and the
/// cut-off lowered (not below 0.75·Br, the signal's own band) so that the stop band starts at
/// the image. A real signal saved from I/Q (E-6) at an audio carrier (1800 Hz, 1200 Bd)
/// otherwise lost about 15 dB of MER to its image; rectangular pulses whose image only grazes
/// the stop band (1000 Hz, 600 Bd) keep the wide filter, which suits them better.
pub fn wide_lowpass_taps_real(sr: f64, br: f64, carrier: f64) -> Vec<f64> {
    let image = 2.0 * carrier.abs() - 0.75 * br;
    if image >= 2.5 * br {
        return wide_lowpass_taps(sr, br);
    }
    let tw = br / 2.0;
    lowpass_odd((image - tw / 2.0).clamp(0.75 * br, 2.5 * br), tw, sr)
}

/// Kaiser low-pass, −6 dB at `cut_hz`, transition `tw_hz`, 60 dB, odd length, unit DC gain.
fn lowpass_odd(cut_hz: f64, tw_hz: f64, sr: f64) -> Vec<f64> {
    let cut = (cut_hz / sr).min(0.45);
    let tw = (tw_hz / sr).clamp(fir::min_transition(60.0), 0.2);
    let mut h = fir::lowpass(cut, tw, 60.0);
    if h.len().is_multiple_of(2) {
        h.push(0.0);
    }
    h
}

/// Noise baseline of a constellation: `(E[cos(S·φ)], MER dB)` when the "symbols" are
/// complex Gaussian noise — at the power the AGC settles to on noise — decided against the
/// constellation (S its
/// symmetry, φ the decision-directed phase error). Dense constellations (QAM-64) have a large
/// baseline (≈ 0.78, 11.6 dB): the lock indicator and the MER are referenced to it.
/// Deterministic (fixed generator), cached per constellation.
pub fn noise_baseline(c: &Constellation) -> (f64, f64) {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Cache = Mutex<HashMap<(ConstellationKind, u32), (f64, f64)>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let key = (c.kind(), c.order());
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(v) = cache.lock().ok().and_then(|m| m.get(&key).copied()) {
        return v;
    }
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut uni = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        ((x >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let noise: Vec<Complex32> = (0..40_000)
        .map(|_| {
            let (u1, u2) = (uni(), uni());
            Complex32::from_polar((-u1.ln()).sqrt() as f32, (TAU * u2) as f32)
        })
        .collect();
    // Power of noise at the decision input: the AGC's equilibrium (1 for the constant-modulus
    // AGC of PSK; for QAM where β·(1 − k²) + E[|â|² − Re(z·â*)] = 0, ≈ 0.8 for QAM-16).
    let agc_err = |k: f32| {
        let mut e = 0.0;
        for &v in &noise {
            let z = v * k;
            let a = c.point(c.decide(z));
            e += f64::from(a.norm_sqr() - (z * a.conj()).re)
                + QAM_AGC_ANCHOR * (1.0 - f64::from(z.norm_sqr()));
        }
        e / noise.len() as f64
    };
    let k = if c.kind().is_qam() {
        // The error decreases with the gain: bisection on [0.2, 2].
        let (mut lo, mut hi) = (0.2f32, 2.0f32);
        for _ in 0..30 {
            let mid = 0.5 * (lo + hi);
            if agc_err(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    } else {
        1.0
    };
    let sym = f64::from(c.symmetry());
    let (mut cs, mut e, mut r) = (0.0, 0.0, 0.0);
    for &v in &noise {
        let z = v * k;
        let a = c.point(c.decide(z));
        let w = z * a.conj();
        cs += (sym * f64::from(w.im.atan2(w.re))).cos();
        e += f64::from((z - a).norm_sqr());
        r += f64::from(a.norm_sqr());
    }
    let n = noise.len() as f64;
    let v = (cs / n, 10.0 * (r / e).log10());
    if let Ok(mut m) = cache.lock() {
        m.insert(key, v);
    }
    v
}

/// Symbols of the AGC power watchdog's mean.
pub const POWER_WATCH_SYMBOLS: usize = 32;
/// The watchdog re-normalizes the gain when the mean |z|² leaves `[0.5, 2]` (±3 dB).
pub const POWER_WATCH_LOW: f64 = 0.5;
/// Upper bound of the watchdog's power range.
pub const POWER_WATCH_HIGH: f64 = 2.0;

/// Weight β of the decision-free power anchor of the QAM AGC.
pub const QAM_AGC_ANCHOR: f64 = 0.1;

/// The strobes' mean holds more than this share of their power: a carrier-dominated
/// (low-index PSK) signal, whose timing error is scaled by its modulation share.
pub const CARRIER_DOMINANT: f64 = 0.6;

/// Symbols before the modulation share scales the timing error (its estimate settles).
pub const AC_WARMUP_SYMBOLS: usize = 256;
/// Largest timing-gain boost of a carrier-dominated signal. Bounded so the clock loop of a
/// BPSK with a strong residual carrier stays tight (20× loosened its Br by ≈ 4 ppm).
pub const MAX_AC_GAIN: f64 = 8.0;
/// Least modulation share for the boost: an (almost) unmodulated carrier has no timing to
/// restore, only noise to amplify.
pub const MIN_AC_SHARE: f64 = 0.02;

/// Strobe samples with less power than this (re the input scale) are digital silence: the
/// AGC, its watchdog and the clock loop hold still.
pub const SILENCE_POWER: f32 = 1e-24;
/// Bounds of the AGC gain (×/÷), so a long weak or silent stretch cannot overflow it.
pub const MAX_GAIN: f64 = 1e12;

/// Lowest S/N reported by the decision-free M2M4 estimate (no signal), dB.
pub const M2M4_FLOOR_DB: f64 = -10.0;

/// Standard deviations the decision-free signal power must exceed for an unlocked result to
/// count as a constellation (`mer_floor`; [`m2m4_significant`]). With 1000 symbols an S/N
/// of about 0 dB at the strobes (constant-modulus constellation), with 150 symbols about
/// 6 dB; pure noise of any seed stays below it.
pub const M2M4_SIGNIFICANCE: f64 = 4.0;

/// The M2M4 signal power is significant: `T = 2 − M4/M2²` (the signal power
/// `(2·M2² − M4)/M2²` relative to the measured M2²) exceeds [`M2M4_SIGNIFICANCE`] standard
/// deviations of its value on complex Gaussian noise. There `E|z|² = 1`, `E|z|⁴ = 2` and,
/// with `Var|z|² = 1`, `Var|z|⁴ = 20`, `Cov(|z|², |z|⁴) = 4`, the delta method gives
/// `Var T = (20 + 16 − 2·4·4)/n = 4/n`: σ = 2/√n (`n` the number of strobes).
pub fn m2m4_significant(m2: f64, m4: f64, n: usize) -> bool {
    n > 0 && m2 > 0.0 && 2.0 - m4 / (m2 * m2) > M2M4_SIGNIFICANCE * 2.0 / (n as f64).sqrt()
}

/// Normalized carrier-lock metric above which the carrier counts as locked (measured: 0.50…0.82
/// at the BER 1e-3…1e-2 operating points of BPSK 5 dB, QPSK 9 dB, PSK-8 14 dB, PSK-16 20 dB,
/// QAM-16 17 dB, QAM-64 23 dB; ≤ 0.31 rotating or with a wrong carrier; ≈ 0 on noise).
pub const CARRIER_LOCK_THRESHOLD: f64 = 0.4;
/// Clock-lock threshold (dB of the half-symbol-shifted error over the strobe error):
/// noise ≤ 1.1 dB, BPSK at Es/N0 5 dB ≥ 2.6 dB in the tests.
pub const CLOCK_LOCK_THRESHOLD_DB: f64 = 2.0;
/// The decision-directed MER must exceed the noise baseline by this much for a lock (dB).
pub const LOCK_MER_MARGIN_DB: f64 = 3.0;
/// QAM lock needs resolved clusters: at least this share of the symbols within `d_min/4` of
/// their decided point ([`DemodStats::cluster`]). Circular Gaussian noise of total variance
/// `Es/MER` around each point gives `P(|n| < r) = 1 − exp(−r²·MER/Es)` with `r = d_min/4`:
/// 0.4 is reached at a MER of ≈ 13.1 dB (QAM-16, `r²/Es = 1/40`) and 16.1 dB (QAM-32,
/// `1/80`), about 4 dB under their BER 1e-2 operating points (QAM-16 17 dB, where it reads
/// ≈ 0.71). On Gaussian clusters the test therefore is an effective MER floor (QAM-16
/// 13.1 dB, QAM-32 16.1 dB), not a detector of a ring's shape; it rejects a smeared
/// constellation because its spread inside the decision cells (evenly spread points read
/// π/16 ≈ 0.2) is that of a low MER, while the decision-directed MER, folded into the cells,
/// reads higher. An HF QAM-32 burst with frequency-selective fading: MER 15.4 dB, "locked"
/// by the other tests, clusters 0.22…0.24 (Gaussian clusters of that MER: 0.35); its locked
/// short burst: 0.64…0.67. QAM-64 uses [`CLUSTER_LOCK_THRESHOLD_QAM64`]
/// ([`cluster_lock_threshold`]). PSK keeps its angle metric (`cos(S·φ)` already is a
/// cluster test in angle).
pub const CLUSTER_LOCK_THRESHOLD: f64 = 0.4;
/// [`CLUSTER_LOCK_THRESHOLD`] of QAM-64 (`r²/Es = 1/168`): 0.4 would need a MER of 19.3 dB,
/// only 3.7 dB under its operating point (23 dB, ≈ 0.70), and the Fast PLL loses ≈ 2 dB
/// there (Es/N0 21 dB: MER 18.7 dB, 0.375 measured). 0.3 needs 17.8 dB (≈ 5 dB under the
/// operating point): the MER floor of QAM-64, 0.1 above evenly spread points (≈ 0.2).
pub const CLUSTER_LOCK_THRESHOLD_QAM64: f64 = 0.3;

/// The cluster share a QAM of `kind` needs for a carrier lock ([`DemodStats::cluster`]);
/// 0 for PSK (no cluster test).
pub fn cluster_lock_threshold(kind: ConstellationKind) -> f64 {
    match kind {
        ConstellationKind::Qam64 => CLUSTER_LOCK_THRESHOLD_QAM64,
        k if k.is_qam() => CLUSTER_LOCK_THRESHOLD,
        _ => 0.0,
    }
}

/// Clock loop gains of a PLL speed (per Gardner detector gain).
fn clock_gains(s: PllSpeed) -> (f64, f64) {
    let (a, b) = loop_gains(s.clock_bn());
    (a / GARDNER_GAIN, b / GARDNER_GAIN)
}

/// 2nd-order loop gains `(proportional, integral)` for `B_n·T` and damping 0.707 with a
/// detector gain of 1 (Gardner / Lindsey).
pub fn loop_gains(bn: f64) -> (f64, f64) {
    let zeta = std::f64::consts::FRAC_1_SQRT_2;
    let th = bn / (zeta + 0.25 / zeta);
    let d = 1.0 + 2.0 * zeta * th + th * th;
    (4.0 * zeta * th / d, 4.0 * th * th / d)
}

/// Length of the clock loop's acquisition, in design integral time constants
/// `kp/ki = ζ/(B_n·T/(ζ + 1/(4ζ)))` (Slow 750, Medium 188, Fast 75, Hard 38 symbols): Slow
/// 12 000, Medium 3 000, Fast 1 200, Hard 600 symbols after the clock's last restart (P-13).
/// Until then the tracked `BR` is the loop's integrator; afterwards it is a running mean of
/// the strobe period (`SymbolSync::average_period`). Slow's pull-in from an entered Br 0.1 % off
/// takes about that long (≈ 12 000 symbols to within 0.5 Bd at 2400 Bd).
pub const CLOCK_ACQ_TAUS: f64 = 16.0;

/// Growth per symbol after the clock loop's acquisition ([`CLOCK_ACQ_TAUS`], P-13) of the
/// tracked `BR`'s averaging time constant (`SymbolSync::average_period`; at least the
/// loop's design integral time constant, at most [`PllSpeed::clock_track_tau`]):
/// `τ = n`, i.e. until the cap the plain mean of the strobe period since the acquisition
/// (the value it starts from and a timing excursion of the channel by `D` symbols weigh
/// `1/n` and `D/n`). A rate step `n₀` symbols after the acquisition shows half at `2·n₀`
/// (90 % at `10·n₀`) while the window grows, then within `ln 10 ·` cap. On a STANAG 4285
/// record (MER 7…9 dB) from 10 s on Slow's shown BR stayed within ±0.15 Hz of its mean
/// (±0.26 Hz with `τ = 0.5·n`, ±0.19 Hz with `0.75·n`).
pub const CLOCK_TAU_GROWTH: f64 = 1.0;

/// Gardner detector gain (normalized output per symbol of timing error) used to scale the
/// clock loop (measured on RRC α = 0.35 QPSK; the loop is robust to ±2× errors).
pub const GARDNER_GAIN: f64 = 2.0;

/// Exponential average.
#[derive(Debug, Clone, Copy)]
struct Ema {
    v: f64,
    k: f64,
    init: bool,
}

impl Ema {
    fn new(len: f64) -> Ema {
        Ema {
            v: 0.0,
            k: 1.0 / len,
            init: false,
        }
    }
    fn add(&mut self, x: f64) {
        if self.init {
            self.v += self.k * (x - self.v);
        } else {
            self.v = x;
            self.init = true;
        }
    }
}

/// Symbols of the running mean of the derotated symbols that estimates an M-PSK's residual
/// carrier ([`ResidualMean`]).
pub const RESIDUAL_SYMBOLS: f64 = 512.0;
/// Symbols of the mean before the removal may turn on when the AFC found the residual
/// carrier by the piecewise removal of a drifting one ([`ResidualMean`]): the mean of 128
/// symbols of a PSK without one holds ≈ 0.008 of their power, under [`RESIDUAL_ON_SHARE`].
pub const RESIDUAL_PRIOR_SYMBOLS: usize = 128;
/// The residual carrier is removed before the decisions from this share of the derotated
/// symbols' power in their running mean (off again under half of it; never on a BPSK). The mean of 512
/// symbols of a PSK without one holds ≈ 0.001 of their power (exceeding 0.03: e^−30).
pub const RESIDUAL_ON_SHARE: f64 = 0.03;
/// … and up to this share (with the noise in the symbols' power): above it the signal is
/// carrier-dominated (a low-index PSK, see [`CARRIER_DOMINANT`]), whose loop locks on the
/// carrier as before.
pub const RESIDUAL_MAX_SHARE: f64 = 0.4;

/// Without the equalizer, the residual carrier removal turns on only when the running mean of
/// the decision errors `z − â` holds at least this fraction of the share the mean needs
/// ([`RESIDUAL_ON_SHARE`]; it stays on by [`RESIDUAL_VAR_VETO`]): wrong decisions on the bent points
/// shorten it (8-PSK with 10 % at Hard, its loop wandering ±1 Hz before the removal), a mean
/// of the data leaves it at the noise of 512 symbols (≈ 0.0002 of the power).
pub const RESIDUAL_DD_SHARE: f64 = 0.25;
/// With the equalizer, the residual carrier is removed (from its input) only while the
/// variance of `|z − μ|²` is under this fraction of the variance of `|z|²` (off again over
/// [`RESIDUAL_VAR_OFF`]): a residual carrier leaves the PSK's constant modulus around `μ`
/// (`|z − μ|` constant, `|z|` not), a mean of the data around 0 (`|z|` constant, `|z − μ|`
/// not). 8-PSK at Es/N0 14 dB with 7 % in the carrier ≈ 0.35; a PSK with a mean of its data
/// > 1.
pub const RESIDUAL_VAR_ON: f64 = 0.5;
/// See [`RESIDUAL_VAR_ON`].
pub const RESIDUAL_VAR_OFF: f64 = 0.7;
/// Without the equalizer, a removal that is on stops when the variance of `|z − μ|²` exceeds
/// this many times the variance of `|z|²` (the modulus test as a veto; it confirms the turn
/// on only with the equalizer): a carrier the loop tracks keeps `|z − μ|` nearly constant
/// (8-PSK at 14 dB with 10 %: ≈ 0.3), a carrier that vanished under unbalanced data leaves
/// `|z|` constant and `|z − μ|` not (many times).
pub const RESIDUAL_VAR_VETO: f64 = 1.0;
/// The removal turns on only up to this share of the symbols' power in their mean (it stays
/// on up to [`RESIDUAL_MAX_SHARE`]), and never once the mean held more than that (a
/// carrier-dominated signal, whose share dips while its loop wanders: QPSK at 10 dB with
/// 60 % of the signal in the carrier reads 0.18…0.5). A carrier of up to about a third of
/// the signal's power is removed (BPSK at 10 dB with 15 %: 0.14).
pub const RESIDUAL_ON_MAX_SHARE: f64 = 0.3;
/// A carrier-dominated state ([`RESIDUAL_MAX_SHARE`]) that looked like an unmodulated
/// preamble (the share once over [`RESIDUAL_PREAMBLE_SHARE`]) is released when the share stays
/// under this for [`RESIDUAL_RELEASE_SYMBOLS`] symbols in a row: the preamble (symbol 0 for
/// more than the window) is over. Half of [`RESIDUAL_ON_MAX_SHARE`]; a residual carrier up to
/// ≈ 15 % of the signal's power reads under it.
pub const RESIDUAL_RELEASE_SHARE: f64 = 0.15;
/// The share of the symbols' power in the mean of [`RESIDUAL_PREAMBLE_SYMBOLS`] symbols over
/// which a carrier-dominated state is an unmodulated preamble's, which
/// [`RESIDUAL_RELEASE_SHARE`] may release: a preamble of symbol 0 reads 1/(1 + N/S) (0.96 at
/// Es/N0 14 dB, 0.8 at 6 dB), a PSK with a carrier of a share `c` of its power at most `c`
/// (60 %: 0.6). Without it a carrier-dominated PSK, whose share dips under 0.15 while its loop
/// wanders, was released and cleaned (QPSK / 8-PSK with 50…60 % at 6…14 dB, 24 of 1280 runs).
pub const RESIDUAL_PREAMBLE_SHARE: f64 = 0.8;
/// Symbols of the short running mean whose share marks a preamble
/// ([`RESIDUAL_PREAMBLE_SHARE`]): a preamble shorter than the 512-symbol window still fills
/// it (one of 256…430 symbols puts the long mean's share at 0.45…0.7 only, which latched the
/// carrier-dominated state for good). Its noise share is ≈ 1/128 of the power.
pub const RESIDUAL_PREAMBLE_SYMBOLS: f64 = 128.0;
/// After a preamble's release the carrier-dominated state latches again from this share
/// (instead of [`RESIDUAL_MAX_SHARE`]): a 50…60 % carrier after a preamble read 0.399 with its
/// new mean and stayed cleaned (22 of 576 runs) where without the preamble it latched on a
/// fluctuation over 0.4; with a latch at 0.35 some settled at 0.32 and were still cleaned
/// (2 of 1152). Under [`RESIDUAL_ON_MAX_SHARE`] at no cost: the release needs the share under
/// [`RESIDUAL_RELEASE_SHARE`] for [`RESIDUAL_RELEASE_SYMBOLS`], so a residual carrier released
/// after a preamble holds at most ≈ 15 % of the power (one over that stays uncleaned after a
/// long preamble, by design, as on main). The removal also waits for the share to settle in
/// its turn-on window (`ResidualMean::released`).
pub const RESIDUAL_RELATCH_SHARE: f64 = 0.25;
/// See [`RESIDUAL_RELEASE_SHARE`]: twice the running mean's window, so the mean holds only
/// the symbols after the preamble.
pub const RESIDUAL_RELEASE_SYMBOLS: usize = 1024;

/// Running estimate of an M-PSK's residual (unsuppressed) carrier in the derotated symbols
/// (P-12 follow-up): while the carrier loop tracks, the carrier is a constant point `μ`
/// (`E[a] = 0` for the PSK's symbols), the mean over [`RESIDUAL_SYMBOLS`]; while the loop is
/// off, the carrier turns and its mean decays. Removed from the symbols before the decisions
/// and the phase error (with the equalizer: from its input) when it holds
/// [`RESIDUAL_ON_SHARE`]…[`RESIDUAL_ON_MAX_SHARE`] of their power (it stays on from half of
/// the first up to [`RESIDUAL_MAX_SHARE`]) and is confirmed as a carrier,
/// not a mean of the data (an unmodulated preamble, unbalanced, idle or unscrambled data):
/// - without the equalizer by the decisions: the running mean of `z − â` (the received
///   symbol less its decision, made on it cleaned) holds [`RESIDUAL_DD_SHARE`] of that share. A
///   residual carrier is left over by the decisions (`z − â ≈ μ`), a mean of the data is in
///   them (`z − â` is noise, its errors symmetric about each point). A modulus test would
///   miss a carrier the loop tracks a little off (Fast on 8-PSK with 10 %: 1…2 Hz off before
///   the removal, the mean turning within its window). Once on, the decisions are made on
///   the cleaned symbols and `z − â` keeps a mean along whatever `μ` is removed, so it stays
///   on by the modulus test as a veto ([`RESIDUAL_VAR_VETO`]): a carrier that vanished under
///   unbalanced data is dropped;
/// - with the equalizer by the modulus test [`RESIDUAL_VAR_ON`] on its input (the decisions
///   come from its output, where the taps, adapting on the carrier as an error, have
///   notched it).
///
/// A carrier of 10 % of an 8-PSK's power (a third of its amplitude) bends the points by up
/// to 20°, nearly the decision distance (22.5°). Off, the symbols are untouched.
#[derive(Debug, Clone, Default)]
struct ResidualMean {
    /// Confirm by the modulus test (the equalizer's input), not by the decisions.
    modulus: bool,
    /// The share of the symbols' power in their mean from which the removal turns on (off
    /// under half of it): [`RESIDUAL_ON_SHARE`]; never for a BPSK, whose points a carrier
    /// within [`RESIDUAL_ON_MAX_SHARE`] bends by at most 40° of their 90° and whose loop
    /// follows it as a pilot (removing it cost Hard 1…2 Hz more wander at Es/N0 10 dB).
    on_share: f64,
    mean: C64,
    /// Running mean of `z − â`.
    dd: C64,
    /// Running `E|z|²`, `E|z|⁴`, `E|z − μ|²`, `E|z − μ|⁴`.
    m2: f64,
    m4: f64,
    c2: f64,
    c4: f64,
    n: usize,
    on: bool,
    /// The removal was on at some point (since the last reset of the loops).
    seen: bool,
    /// The mean held more than [`RESIDUAL_MAX_SHARE`] at some point since the last reset of
    /// the loops: a carrier-dominated signal, not cleaned until the share stays under
    /// [`RESIDUAL_RELEASE_SHARE`] for [`RESIDUAL_RELEASE_SYMBOLS`] (an unmodulated preamble
    /// that is over).
    dominated: bool,
    /// Symbols in a row under [`RESIDUAL_RELEASE_SHARE`] while `dominated`.
    below: usize,
    /// Running mean over [`RESIDUAL_PREAMBLE_SYMBOLS`] (the plain mean until then).
    fast: C64,
    /// The largest share of the symbols' power in `fast` (from [`RESIDUAL_PREAMBLE_SYMBOLS`]
    /// symbols on) since the last reset or release (see [`RESIDUAL_PREAMBLE_SHARE`]).
    peak: f64,
    /// A preamble's carrier-dominated state was released since the last reset of the loops:
    /// the state latches again from [`RESIDUAL_RELATCH_SHARE`], and the removal turns on only
    /// once the share has stayed in its turn-on window ([`RESIDUAL_ON_SHARE`] …
    /// [`RESIDUAL_ON_MAX_SHARE`]) for [`RESIDUAL_SYMBOLS`] symbols in a row (`settled`): a
    /// 50…60 % carrier's new mean dips into it while its loop wanders, turned the removal on
    /// and was reported removed (0.35…0.4) before it latched again.
    released: bool,
    /// Symbols in a row with the share in the turn-on window (see `released`).
    settled: usize,
    /// `(seen, share_on)` at the preamble's release: a removal after it that ends in the
    /// carrier-dominated state again (a 50…60 % carrier whose loop wandered, so its new mean
    /// read in the turn-on window for a while) is withdrawn from the report.
    before_release: (bool, Option<f64>),
    /// The `(seen, share_on)` withdrawn by the last latch after a release, restored when that
    /// latch turns out to be a preamble's again (the short mean's share over
    /// [`RESIDUAL_PREAMBLE_SHARE`] while latched): a second preamble late in a record with a
    /// residual carrier, removed for seconds before it, keeps its report.
    withdrawn: Option<(bool, Option<f64>)>,
    /// The carrier's share of the symbols' power the last time the removal was on.
    share_on: Option<f64>,
    /// Symbols of the mean before the removal may turn on: [`RESIDUAL_SYMBOLS`], or
    /// [`RESIDUAL_PRIOR_SYMBOLS`] after the AFC found the residual carrier
    /// ([`Self::found_by_afc`]).
    warm_at: usize,
}

impl ResidualMean {
    /// A new estimate for an `order`-PSK; `modulus`: confirmed by the modulus test (with the
    /// equalizer).
    fn new(modulus: bool, order: u32) -> ResidualMean {
        ResidualMean {
            modulus,
            on_share: if order > 2 {
                RESIDUAL_ON_SHARE
            } else {
                f64::INFINITY
            },
            ..ResidualMean::default()
        }
    }

    /// The averaging factor of the next symbol: the plain mean until the window is full (no
    /// start-up bias), then the running one.
    fn k(&self) -> f64 {
        1.0 / ((self.n + 1) as f64).min(RESIDUAL_SYMBOLS)
    }

    /// Add the derotated symbol `z` and return it with the residual carrier removed (when on).
    fn clean(&mut self, z: Complex32) -> Complex32 {
        let k = self.k();
        let v = C64::new(f64::from(z.re), f64::from(z.im));
        self.mean += (v - self.mean) * k;
        self.fast += (v - self.fast) / ((self.n + 1) as f64).min(RESIDUAL_PREAMBLE_SYMBOLS);
        let (r2, d2) = (v.norm_sqr(), (v - self.mean).norm_sqr());
        self.m2 += (r2 - self.m2) * k;
        self.m4 += (r2 * r2 - self.m4) * k;
        self.c2 += (d2 - self.c2) * k;
        self.c4 += (d2 * d2 - self.c4) * k;
        self.offset().map_or(z, |m| z - m)
    }

    /// Add the decision error `e = z − â` of the symbol (`z` as received, the decision made
    /// on it cleaned) and update whether the removal is on.
    fn decided(&mut self, e: Complex32) {
        let k = self.k();
        self.n += 1;
        self.dd += (C64::new(f64::from(e.re), f64::from(e.im)) - self.dd) * k;
        let share = |v: C64| {
            if self.m2 > 0.0 {
                v.norm_sqr() / self.m2
            } else {
                0.0
            }
        };
        let (sm, sd, sf) = (share(self.mean), share(self.dd), share(self.fast));
        let (var_z, var_d) = (self.m4 - self.m2 * self.m2, self.c4 - self.c2 * self.c2);
        let modulus = |max: f64| var_z > 0.0 && var_d < max * var_z;
        let warm = self.n >= self.warm_at();
        if self.n as f64 >= RESIDUAL_PREAMBLE_SYMBOLS {
            self.peak = self.peak.max(sf);
        }
        // After a preamble's release: symbols in a row with the share in the turn-on window.
        self.settled = if (self.on_share..=RESIDUAL_ON_MAX_SHARE).contains(&sm) {
            self.settled + 1
        } else {
            0
        };
        if self.dominated
            && self.peak > RESIDUAL_PREAMBLE_SHARE
            && let Some(w) = self.withdrawn.take()
        {
            (self.seen, self.share_on) = w;
        }
        let latch = if self.released {
            RESIDUAL_RELATCH_SHARE
        } else {
            RESIDUAL_MAX_SHARE
        };
        if warm && sm > latch {
            if self.released && !self.dominated {
                // Withdrawn for now; decided while latched (see `withdrawn`).
                self.withdrawn = Some((self.seen, self.share_on));
                (self.seen, self.share_on) = self.before_release;
            }
            self.dominated = true;
            self.below = 0;
        } else if self.dominated && warm && self.peak > RESIDUAL_PREAMBLE_SHARE {
            // An unmodulated preamble longer than the window is no carrier-dominated
            // signal: once its mean has gone for good, the data after it are judged again,
            // from a new mean (the plain mean of the data, without the preamble's tail).
            self.below = if sm < RESIDUAL_RELEASE_SHARE {
                self.below + 1
            } else {
                0
            };
            if self.below >= RESIDUAL_RELEASE_SYMBOLS {
                *self = ResidualMean {
                    seen: self.seen,
                    released: true,
                    before_release: (self.seen, self.share_on),
                    share_on: self.share_on,
                    on_share: self.on_share,
                    warm_at: self.warm_at,
                    ..ResidualMean::new(self.modulus, 2)
                };
                return;
            }
        }
        self.on = warm
            && !self.dominated
            && if self.on {
                // Stays on while the share lasts and the modulus test does not veto: once on,
                // the decisions are made on the cleaned symbols, so `z − â` keeps a mean
                // along any `μ` removed (it would hold a carrier that vanished).
                sm >= 0.5 * self.on_share
                    && sm <= RESIDUAL_MAX_SHARE
                    && modulus(if self.modulus {
                        RESIDUAL_VAR_OFF
                    } else {
                        RESIDUAL_VAR_VETO
                    })
            } else {
                sm >= self.on_share
                    && sm <= RESIDUAL_ON_MAX_SHARE
                    // After a release, also after a modulus-veto drop-out or a `restart()`
                    // (both keep `released`; `restart()` zeroes `settled`).
                    && (!self.released || self.settled >= RESIDUAL_SYMBOLS as usize)
                    && if self.modulus {
                        modulus(RESIDUAL_VAR_ON)
                    } else {
                        sd >= RESIDUAL_DD_SHARE * self.on_share && modulus(RESIDUAL_VAR_VETO)
                    }
            };
        if self.on {
            self.seen = true;
            // After a release, not while the short mean is over the latch: a second preamble
            // starting (the long mean rising towards the latch) would be reported as the
            // carrier's share.
            if !(self.released && sf > RESIDUAL_RELATCH_SHARE) || self.share_on.is_none() {
                self.share_on = Some(sm);
            }
        }
    }

    fn warm_at(&self) -> usize {
        if self.warm_at == 0 {
            RESIDUAL_SYMBOLS as usize
        } else {
            self.warm_at
        }
    }

    /// The AFC found the residual carrier (and set the loops from it): the removal may turn
    /// on after [`RESIDUAL_PRIOR_SYMBOLS`], before a drifting carrier turns the mean away
    /// from the loop's start (8-PSK with 10 %, −5 Hz/s: 0.7 Hz off after 512 symbols, the
    /// mean turning, never locked).
    fn found_by_afc(&mut self) {
        self.warm_at = RESIDUAL_PRIOR_SYMBOLS;
    }

    /// The residual carrier being removed, if any.
    fn offset(&self) -> Option<Complex32> {
        self.on
            .then(|| Complex32::new(self.mean.re as f32, self.mean.im as f32))
    }

    /// Start over (the carrier's phase or frequency jumped: the mean would be at the wrong
    /// phase), keeping what was seen. `warm_at` goes back to [`RESIDUAL_SYMBOLS`]: the AFC
    /// path that set the loops from a drifting residual carrier sets it again
    /// ([`Self::found_by_afc`], right after this restart in `SymbolSync::run_afc`).
    fn restart(&mut self) {
        *self = ResidualMean {
            seen: self.seen,
            dominated: self.dominated,
            peak: self.peak,
            released: self.released,
            before_release: self.before_release,
            withdrawn: self.withdrawn,
            share_on: self.share_on,
            on_share: self.on_share,
            ..ResidualMean::new(self.modulus, 2)
        };
    }
}

/// Symbols of the lock-indicator window.
pub const LOCK_WINDOW: usize = 256;

/// Running mean over the last [`LOCK_WINDOW`] values.
#[derive(Debug, Clone, Default)]
struct Window {
    v: std::collections::VecDeque<f64>,
    sum: f64,
}

impl Window {
    fn add(&mut self, x: f64) {
        self.v.push_back(x);
        self.sum += x;
        if self.v.len() > LOCK_WINDOW {
            self.sum -= self.v.pop_front().unwrap_or(0.0);
        }
    }
    fn mean(&self) -> f64 {
        if self.v.is_empty() {
            0.0
        } else {
            self.sum / self.v.len() as f64
        }
    }
}

/// The input of a pass and a wide front-end over it: the AFC's cyclic carrier check takes its
/// block from here ([`SymbolSync::set_wide_source`]).
#[derive(Debug)]
struct WideSource {
    samples: Samples,
    range: (usize, usize),
    sr: f64,
    real: bool,
    /// Built on first use: most AFC runs (a clear X^M line, the quality strip's blocks)
    /// never need it, and its filter design and FFT plan cost more than the check.
    fe: std::cell::OnceCell<FrontEnd>,
}

/// Loop and output state of the symbol synchronizer (streaming; see the module docs).
#[derive(Debug)]
pub struct SymbolSync {
    p: DemodParams,
    c: Constellation,
    sps: f64,
    out_rate: f64,
    carrier0: f64,
    buf: Vec<Complex32>,
    base: usize,
    t_next: f64,
    t_prev: Option<f64>,
    prev_s: Complex32,
    prev_mq: Complex32,
    prev_ok: bool,
    integ: f64,
    theta: f64,
    omega: f64,
    gain: f64,
    gain_init: bool,
    afc_pending: bool,
    /// Equalizer restart on a burst after noise: the AFC runs again on the samples from this
    /// one on (the first AFC measured the noise ahead of it), once enough are buffered.
    afc_again: Option<usize>,
    /// The pending `afc_again` is a re-check of a carrier that stays unlocked
    /// ([`Self::recheck_afc`]), not a burst's new measurement.
    afc_recheck: bool,
    /// `unlocked_run` at which the next re-check is made, and the interval after it
    /// ([`AFC_RECHECK_MAX`]).
    recheck_at: usize,
    recheck_gap: usize,
    /// The last [`Self::run_afc`] took a line.
    afc_took: bool,
    /// The equalizer's restart generation last seen and the symbol count at which it
    /// changed (the time limit of the CMA's full gain, [`PLL_CMA_FULL_GAIN`]).
    eq_gen: (u64, usize),
    /// In [`Self::flush`]: no more samples will come.
    flushing: bool,
    afc_offset: Option<f64>,
    /// Resolution of the last AFC's line in carrier units, Hz (`out_rate / (n·M)`): the
    /// tolerance of the carrier range check ([`Self::run_afc`]).
    afc_res: f64,
    kc: (f64, f64),
    kt: (f64, f64),
    /// AGC step per symbol (the PLL speed's).
    agc_step: f64,
    /// Symbol count at which the gear shift from [`PllSpeed::Fast`] reaches the entered
    /// speed (P-44 acquisition, [`Self::set_fast_until`]); 0: the entered speed throughout.
    fast_until: usize,
    /// Mean |z|² of the AGC watchdog and the symbols since its last reset.
    power: Ema,
    power_n: usize,
    /// Last `LOCK_WINDOW` values of `cos(S·φ_err)`.
    lock_c: Window,
    /// `noise_baseline(c).0`: the lock metric on noise (for the unlocked leak).
    lock_base: f64,
    /// Symbols the PSK carrier loop has been clearly unlocked in a row (#27).
    unlocked_run: usize,
    /// Running M2M4 moments `(E|z|², E|z|⁴)` of the symbols over about [`KI_SNR_SYMBOLS`]
    /// (task H, [`Self::carrier_ki`]).
    snr_mom: (Ema, Ema),
    /// The decisions are reliable from this S/N on (dB, task H): `20·log10(3/d_min)` or the
    /// constellation's noise baseline + 3 dB, the larger.
    ki_snr_db: f64,
    /// `ki_snr_db` of Slow / Medium: π/4-DQPSK QPSK's level, otherwise the same.
    ki_snr_db_slow: f64,
    /// The carrier has been locked since the last reset / equalizer restart (#27: the
    /// unlocked leak never acts during an acquisition).
    locked_once: bool,
    /// Symbol of the first lock since the last reset / equalizer restart: from it the Hz cap
    /// of Fast and Hard ([`PllSpeed::carrier_bn_at`]) blends in over [`PLL_CAP_BLEND`]
    /// symbols (#27); an acquisition keeps the uncapped loop and its pull-in range.
    cap_from: Option<usize>,
    /// Symbol of the last reset / equalizer restart: the start of the acquisition window
    /// [`PLL_ACQ_WINDOW`] (#27).
    acq_from: usize,
    /// Symbol of the clock loop's last restart (a reset, an equalizer restart, a burst after
    /// noise): the start of its acquisition (P-13, [`CLOCK_ACQ_TAUS`]).
    clock_from: usize,
    /// Running mean of the strobe period correction after the clock's acquisition (P-13,
    /// [`Self::average_period`]); `None` during it.
    period_avg: Option<f64>,
    err_s: Ema,
    err_w: Ema,
    /// Carrier-dominated signals (low-index PSK, DCF77 ±15°): mean of the strobes (re, im)
    /// and the power of the modulation component `z − mean` (its share scales the timing
    /// error).
    ac_mean: (Ema, Ema),
    ac_s: Ema,
    /// An M-PSK's residual carrier in the derotated symbols (removed before the decisions).
    resid: ResidualMean,
    /// With the equalizer: running means of `â·conj(u)` and `|u|²` (`u` the derotated input at
    /// the main tap, the residual carrier removed) and their count — the complex gain from
    /// the equalizer's input to its output that the data see, by which the removed residual
    /// carrier is added back to the displayed symbol ([`Self::eq_emit`]). The least-squares
    /// gain `E[â·u*]/E|u|²` includes the noise in `|u|²`, so it is short of the data's by
    /// ≈ S/N/(1 + S/N) (0.96 at 14 dB): the shown carrier is that much smaller. Started over
    /// with the loops, new taps (the equalizer's generation) and an AFC line.
    resid_gain: (C64, f64, usize),
    /// Output symbols.
    pub symbols: Vec<Symbol>,
    /// Trajectory points (TRAJ_PTS per symbol).
    pub trajectory: Vec<Complex32>,
    /// Raw (not derotated) half-symbol samples `[y(t_k − T/2), y(t_k)]` per symbol, if
    /// captured (ISD corrector input).
    pub halves: Option<Vec<Complex32>>,
    /// Symbols seen (also beyond `max_symbols`).
    pub count: usize,
    /// Half-symbol samples are captured for the first `halves_limit` symbols only.
    pub halves_limit: usize,
    /// Second and fourth moments of the strobes (stats region) for the M2M4 S/N.
    moments: (f64, f64, usize),
    /// Index of the first symbol of every pass.
    pub pass_starts: Vec<usize>,
    /// Tracked carrier / BR every [`TRACK_EVERY`] symbols (while symbols are stored).
    pub track: Vec<TrackPoint>,
    /// Running sums for the final statistics: (err², ref², n) after `stats_from`.
    sums: (f64, f64, usize),
    /// Symbols (after `stats_from`) within a quarter of the minimum point distance of their
    /// decision ([`DemodStats::cluster`]).
    near: usize,
    /// Squared radius of the cluster test, `(d_min/4)²`.
    near_r2: f32,
    stats_from: usize,
    period_sum: (f64, usize),
    rot: f32,
    /// Symbols that were not digital silence (the lock metrics and statistics use only
    /// those).
    active: usize,
    /// The adaptive equalizer ([`equalizer`]), when enabled and available.
    eq: Option<Equalizer>,
    /// Equalizer outputs so far (all passes; its symbol number for the statistics).
    eq_out: usize,
    /// The AFC took a line of the X^M spectrum since the last reset (task H): the carrier is
    /// known as with an entered carrier range ([`Self::carrier_known`]).
    afc_line: bool,
    /// The AFC's last line came from the piecewise removal of a drifting residual carrier
    /// ([`remove_tone_tracked`]): it sets the carrier, not a known one.
    afc_tracked: bool,
    /// The AFC block (its first [`AFC_COARSE_SYMBOLS`] symbols) with the residual carrier
    /// (and a second tone) removed, when the AFC's last measurement took its line only once
    /// they were removed ([`Self::measure_afc`]): the re-check ([`Self::recheck_afc`])
    /// compares the X^M lines on it (on the received block the carrier bends the points and
    /// the line has collapsed), the burst's check ([`Self::validate_afc`]) takes such a line.
    afc_clean: Option<Vec<Complex32>>,
    /// The pending re-measure ([`Self::afc_again`]) is of the signal after a drop the loop
    /// lost it in ([`Self::gap_ended`]).
    afc_after_gap: bool,
    /// That drop lasted [`AFC_GAP_LONG`] strobes or more.
    afc_gap_long: bool,
    /// Wide (RRC-free) front-end of the same input for the AFC's cyclic carrier check
    /// ([`cyclic`]; the matched filter centred on the entered carrier cuts the band edge the
    /// check needs). `None`: the buffer is already wide (RRC off), or no input is attached.
    wide: Option<WideSource>,
    /// Absolute output index (within the pass) of the AFC block's first sample.
    afc_abs: usize,
    /// Before / after MER fit of the equalizer.
    eq_fit: equalizer::EqFit,
    /// Tap snapshots and their current interval.
    eq_snaps: Vec<EqSnapshot>,
    eq_every: usize,
    /// Stored symbol of the first switch to LMS and of the last divergence reset.
    eq_lms_from: Option<usize>,
    eq_last_reset: Option<usize>,
    /// Fade guard of the equalizer's input.
    eq_fade: equalizer::FadeGuard,
    /// Outputs still settling after an equalizer restart / restore (limited like those of
    /// held strobes, [`equalizer::EQ_OUT_CLAMP`]).
    eq_settle: usize,
    /// Probe search and training of the equalizer (P-57…P-60), with a training probe.
    eq_probe: Option<probe::ProbeTrainer>,
}

impl SymbolSync {
    /// New synchronizer for baseband samples at `out_rate` (`carrier0`: the front-end's
    /// carrier, for the frequency estimate).
    pub fn new(p: &DemodParams, out_rate: f64, carrier0: f64) -> SymbolSync {
        let sps = out_rate / p.br;
        let c = p.constellation();
        let near_r2 = (c.min_distance() / 4.0).powi(2);
        let eq = (p.eq.enabled && p.eq_unavailable().is_none())
            .then(|| Equalizer::new(p.eq.taps, p.eq.mu, &c));
        let eq_probe = eq
            .as_ref()
            .and_then(|_| p.eq.training.probe(&c))
            .map(|pr| probe::ProbeTrainer::new(pr, &c, p.eq.mu));
        let (lock_base, base_mer) = noise_baseline(&c);
        let level = |c: &Constellation, base_mer: f64| {
            (20.0 * (3.0 / f64::from(c.min_distance())).log10()).max(base_mer + 3.0)
        };
        let ki_snr_db = level(&c, base_mer);
        // π/4-DQPSK is decided on the 8 PSK points, but each symbol is one of the 4 of its
        // set: Slow / Medium use QPSK's level (a 20 Hz/s drift at 4800 Bd, Es/N0 11 dB, is
        // followed as before task H); Fast / Hard keep 8-PSK's (their wider loops wander on a
        // fading π/4-DQPSK with QPSK's).
        let ki_snr_db_slow = if c.kind() == ConstellationKind::Pi4Dqpsk {
            let q = Constellation::new(ConstellationKind::Psk, 4);
            level(&q, noise_baseline(&q).1)
        } else {
            ki_snr_db
        };
        let mut s = SymbolSync {
            p: *p,
            c,
            sps,
            out_rate,
            carrier0,
            buf: Vec::new(),
            base: 0,
            t_next: 0.0,
            t_prev: None,
            prev_s: Complex32::new(0.0, 0.0),
            prev_mq: Complex32::new(0.0, 0.0),
            prev_ok: false,
            integ: 0.0,
            theta: 0.0,
            omega: 0.0,
            gain: 1.0,
            gain_init: false,
            afc_pending: false,
            afc_again: None,
            afc_recheck: false,
            recheck_at: PLL_UNLOCKED_HOLD,
            recheck_gap: PLL_UNLOCKED_HOLD,
            afc_took: false,
            eq_gen: (0, 0),
            flushing: false,
            afc_offset: None,
            afc_res: 0.0,
            kc: loop_gains(p.acquisition_bn(p.pll)),
            kt: clock_gains(p.pll),
            agc_step: p.pll.agc_step(),
            fast_until: 0,
            lock_c: Window::default(),
            lock_base,
            unlocked_run: 0,
            snr_mom: (Ema::new(KI_SNR_SYMBOLS), Ema::new(KI_SNR_SYMBOLS)),
            ki_snr_db,
            ki_snr_db_slow,
            locked_once: false,
            cap_from: None,
            acq_from: 0,
            clock_from: 0,
            period_avg: None,
            power: Ema::new(POWER_WATCH_SYMBOLS as f64),
            power_n: 0,
            err_s: Ema::new(256.0),
            err_w: Ema::new(256.0),
            ac_mean: (Ema::new(256.0), Ema::new(256.0)),
            ac_s: Ema::new(256.0),
            resid: ResidualMean::new(eq.is_some(), p.constellation().order()),
            resid_gain: Default::default(),
            symbols: Vec::new(),
            trajectory: Vec::new(),
            halves: None,
            count: 0,
            halves_limit: usize::MAX,
            moments: (0.0, 0.0, 0),
            pass_starts: Vec::new(),
            track: Vec::new(),
            sums: (0.0, 0.0, 0),
            near: 0,
            near_r2,
            stats_from: 0,
            period_sum: (0.0, 0),
            rot: (p.phase_offset_deg.to_radians()) as f32,
            active: 0,
            eq,
            eq_out: 0,
            afc_line: false,
            afc_tracked: false,
            afc_clean: None,
            afc_after_gap: false,
            afc_gap_long: false,
            wide: None,
            afc_abs: 0,
            eq_fit: equalizer::EqFit::default(),
            eq_snaps: Vec::new(),
            eq_every: equalizer::EQ_SNAPSHOT_EVERY,
            eq_lms_from: None,
            eq_last_reset: None,
            eq_fade: equalizer::FadeGuard::default(),
            eq_settle: 0,
            eq_probe,
        };
        s.reset_loops();
        s
    }

    /// Attach the input of the passes (`samples` over `range`, sample rate `sr`, `real` or
    /// I/Q) for the AFC's cyclic carrier check ([`cyclic`]): with the RRC filter on, its block
    /// comes from a wide front-end ([`wide_lowpass_taps`], the same mixer and decimation, so
    /// aligned with the buffer); with RRC off the buffer is wide already and nothing is kept.
    pub fn set_wide_source(
        &mut self,
        samples: &Samples,
        range: (usize, usize),
        sr: f64,
        real: bool,
    ) {
        self.wide = self.p.rrc.is_some().then(|| WideSource {
            samples: samples.clone(),
            range,
            sr,
            real,
            fe: std::cell::OnceCell::new(),
        });
    }

    /// Running estimates of the carrier and the clock (SA's tracked `Carrier` / `BR`).
    pub fn tracked(&self) -> TrackPoint {
        let br = self.p.br / (1.0 + self.clock_estimate());
        TrackPoint {
            // With the equalizer the stored symbols lag the strobes by its delay: tag the
            // point with the output symbol it belongs to.
            symbol: if self.eq.is_some() {
                self.eq_out
            } else {
                self.count
            },
            carrier_hz: self.carrier0 + self.omega * br / TAU,
            br,
        }
    }

    fn pll_on(&self) -> bool {
        !self.c.is_unmodulated()
    }

    fn offset(&self) -> bool {
        self.p.offset == OffsetMode::On
    }

    /// Reset all loops (start, NonStop).
    pub fn reset_loops(&mut self) {
        self.integ = 0.0;
        self.restart_clock();
        self.theta = 0.0;
        self.omega = 0.0;
        self.gain_init = false;
        self.prev_ok = false;
        self.t_prev = None;
        self.afc_pending = self.p.afc && self.pll_on();
        self.afc_again = None;
        self.afc_recheck = false;
        self.afc_after_gap = false;
        self.recheck_at = PLL_UNLOCKED_HOLD;
        self.recheck_gap = PLL_UNLOCKED_HOLD;
        self.lock_c = Window::default();
        self.unlocked_run = 0;
        self.snr_mom = (Ema::new(KI_SNR_SYMBOLS), Ema::new(KI_SNR_SYMBOLS));
        self.locked_once = false;
        self.acq_from = self.count;
        self.uncap();
        // The AFC runs again: until it takes a line the carrier is not known (nor from the
        // piecewise removal of a drifting residual carrier, which `carrier_ki` reads).
        self.afc_tracked = false;
        if std::mem::take(&mut self.afc_line) {
            self.carrier_gains();
        }
        self.power = Ema::new(POWER_WATCH_SYMBOLS as f64);
        self.power_n = 0;
        self.err_s = Ema::new(256.0);
        self.err_w = Ema::new(256.0);
        self.ac_mean = (Ema::new(256.0), Ema::new(256.0));
        self.ac_s = Ema::new(256.0);
        self.resid = ResidualMean::new(self.eq.is_some(), self.c.order());
        self.resid_gain = Default::default();
        if let Some(e) = &mut self.eq {
            e.reset();
        }
        if let Some(t) = &mut self.eq_probe {
            t.clear();
        }
        self.eq_fade = equalizer::FadeGuard::default();
        self.eq_settle = 0;
    }

    /// Start a new pass over the fragment (buffer cleared; loops reset if NonStop).
    pub fn start_pass(&mut self) {
        self.pass_starts.push(self.count);
        self.buf.clear();
        self.base = 0;
        let ph = (0.5 + self.p.timing_offset).rem_euclid(1.0);
        self.t_next = self.sps * (1.0 + ph);
        self.t_prev = None;
        self.prev_ok = false;
        // The equalizer's delay line starts empty (the record starts again).
        if let Some(e) = &mut self.eq {
            e.clear();
        }
        // The probe figures are those of the last pass (the one shown).
        if let Some(t) = &mut self.eq_probe {
            t.clear();
            t.new_pass();
        }
        if self.p.non_stop && self.count > 0 && self.count <= self.p.max_symbols {
            // AutoReset: the tracked values step back to the entered ones (the value before
            // the reset at the same symbol, so the record shows a step, not a ramp).
            self.track.push(self.tracked());
            self.reset_loops();
            self.track.push(self.tracked());
        } else if self.p.non_stop || self.count == 0 {
            self.reset_loops();
        }
    }

    /// Statistics are accumulated from symbol `n` on.
    pub fn set_stats_from(&mut self, n: usize) {
        self.stats_from = n;
        if let Some(t) = &mut self.eq_probe {
            t.set_stats_from(n);
        }
    }

    /// Gear shift (P-44): run the carrier, clock and AGC loops at [`PllSpeed::Fast`] for the
    /// first `n / 2` symbols, then narrow their bandwidths geometrically to the entered
    /// speed's at symbol `n`. A slow loop started near its unstable point (a clock half a
    /// symbol off) can hang there for thousands of symbols, the fast one acquires within a
    /// few hundred; an abrupt switch would leave the fast loop's frequency jitter to the slow
    /// loop, which takes thousands of symbols to remove it. No effect with the entered speed
    /// `Fast` or `Hard`, or `n < 2`.
    pub fn set_fast_until(&mut self, n: usize) {
        if n < 2 || matches!(self.p.pll, PllSpeed::Fast | PllSpeed::Hard) {
            return;
        }
        self.fast_until = n;
        self.gear();
    }

    /// The loop gains of the gear shift at the current symbol.
    fn gear(&mut self) {
        let (n, h) = (self.fast_until, self.fast_until / 2);
        let f = (self.count.saturating_sub(h) as f64 / (n - h) as f64).clamp(0.0, 1.0);
        let (fast, to) = (PllSpeed::Fast, self.p.pll);
        let mix = |a: f64, b: f64| a * (b / a).powf(f);
        self.kc = loop_gains(mix(self.carrier_bn_now(fast), self.carrier_bn_now(to)));
        let (a, b) = loop_gains(mix(fast.clock_bn(), to.clock_bn()));
        self.kt = (a / GARDNER_GAIN, b / GARDNER_GAIN);
        self.agc_step = mix(fast.agc_step(), to.agc_step());
    }

    /// Carrier `B_n·T` of `s` at the current symbol (#27): the acquisition width
    /// ([`PllSpeed::acquisition_bn_at`]) until the first lock (or the end of the acquisition
    /// window), then blending geometrically to the Hz cap ([`PllSpeed::carrier_bn_at`]) over
    /// [`PLL_CAP_BLEND`] symbols.
    fn carrier_bn_now(&self, s: PllSpeed) -> f64 {
        let (u, c) = (self.acq_bn(s), s.carrier_bn_at(self.p.br));
        match self.cap_from {
            Some(k0) if c < u => {
                let f = (self.count.saturating_sub(k0) as f64 / PLL_CAP_BLEND as f64).min(1.0);
                u * (c / u).powf(f)
            }
            _ => u,
        }
    }

    /// The carrier is known (task H): an entered carrier range
    /// ([`DemodParams::carrier_known`]) or a line the AFC took since the last reset. Fast and
    /// Hard then skip the wide acquisition (their Hz-capped loops from the first symbol), and
    /// with the AFC's line the integral gain is capped from the start while the decisions are
    /// unreliable ([`Self::carrier_ki`]).
    fn carrier_known(&self) -> bool {
        self.p.carrier_known() || self.afc_line
    }

    /// Carrier loop `B_n·T` of `s` during an acquisition: [`DemodParams::acquisition_bn`]
    /// with the AFC's line counted as a known carrier ([`Self::carrier_known`]).
    fn acq_bn(&self, s: PllSpeed) -> f64 {
        if self.carrier_known() {
            s.carrier_bn_at(self.p.br)
        } else {
            s.acquisition_bn_at(self.p.br)
        }
    }

    /// Whether the Hz cap binds for a speed in use (the entered one, or Fast during a gear
    /// shift): only then do the carrier gains change with the lock state.
    fn cap_binds(&self) -> bool {
        let br = self.p.br;
        let binds = |s: PllSpeed| s.carrier_bn_at(br) < self.acq_bn(s);
        binds(self.p.pll) || (self.fast_until >= 2 && binds(PllSpeed::Fast))
    }

    /// The entered speed's carrier loop is capped in Hz at this symbol rate (Fast from
    /// 1250 Bd, Hard from 625 Bd; #27).
    fn hz_capped(&self) -> bool {
        self.p.pll.carrier_bn_at(self.p.br) < self.p.pll.carrier_bn()
    }

    /// The carrier gains for the current symbol and lock state (gear shift included).
    fn carrier_gains(&mut self) {
        if self.fast_until >= 2 && self.count < self.fast_until {
            let (n, h) = (self.fast_until, self.fast_until / 2);
            let f = (self.count.saturating_sub(h) as f64 / (n - h) as f64).clamp(0.0, 1.0);
            let (a, b) = (
                self.carrier_bn_now(PllSpeed::Fast),
                self.carrier_bn_now(self.p.pll),
            );
            self.kc = loop_gains(a * (b / a).powf(f));
        } else {
            self.kc = loop_gains(self.carrier_bn_now(self.p.pll));
        }
    }

    /// The carrier loop's integral gain per symbol (task H). The loop design's
    /// ([`loop_gains`]) during an acquisition with the AFC off (no lock yet since the last
    /// reset or new acquisition, for at most [`PLL_ACQ_WINDOW`] symbols: a pull-in from a
    /// carrier error, also at a low S/N); with the AFC on but without a line (PLL follow-up)
    /// the design gain from `ki_snr_db` on and capped as below under it (capped for the first
    /// [`KI_SNR_SYMBOLS`] symbols of the acquisition, while the running S/N settles).
    /// Afterwards it follows the running decision-free
    /// M2M4 S/N of the symbols (over [`KI_SNR_SYMBOLS`]; the modulus does not depend on the
    /// carrier phase, so a slipping loop after a carrier jump still sees a strong signal),
    /// with `B` = [`KI_SNR_BLEND_DB`] and the speed in use (Fast during a gear shift):
    /// - from `ki_snr_db` (8-PSK 11.9 dB, QPSK 6.9 dB) on, the decisions are reliable:
    ///   [`PllSpeed::carrier_ki_full`] (the design gain; Hard's Fast's), so a clean 8-PSK at
    ///   Es/N0 12 dB keeps it for a 20 Hz/s drift;
    /// - `B` or more below it (a low MER, a fade, heavy multipath): at most
    ///   [`PllSpeed::carrier_ki_max`]`/Br²`;
    /// - Hard from `ki_snr_db + 2·B` on: its own design gain (a fast frequency swing at a
    ///   high S/N);
    ///
    /// geometrically blended in between. With the AFC off there is no AFC line, so the full
    /// gain stays on for the whole acquisition window (up to [`PLL_ACQ_WINDOW`] symbols,
    /// 6.8 s at 2400 Bd) unless the carrier locks before.
    fn carrier_ki(&self) -> f64 {
        let ki = self.kc.1;
        let acquiring =
            !(self.locked_once || self.afc_line) && self.count < self.acq_from + PLL_ACQ_WINDOW;
        if self.c.kind().is_qam() || (acquiring && !self.p.afc) {
            return ki;
        }
        let s = if self.fast_until >= 2 && self.count < self.fast_until {
            PllSpeed::Fast
        } else {
            self.p.pll
        };
        let thr = match s {
            PllSpeed::Slow | PllSpeed::Medium => self.ki_snr_db_slow,
            PllSpeed::Fast | PllSpeed::Hard => self.ki_snr_db,
        };
        let x = (self.symbol_snr_db() - thr) / KI_SNR_BLEND_DB;
        if acquiring {
            // The AFC on but without a line (P-12 follow-up): the design gain where the
            // decisions are reliable, capped below as after a lock — a signal whose X^M line
            // the AFC cannot see is too poor for a full-gain decision-directed pull-in, whose
            // integrator random-walks (8-PSK through fading at a MER of 7…9 dB: Fast / Hard
            // 20…78 Hz off). Capped until the running S/N has its length of symbols (its
            // first values read a strong signal). Not for the first [`PLL_CMA_FULL_GAIN`]
            // symbols of a blind (CMA) equalizer's convergence (from its restart or the new
            // acquisition): the S/N of its output rises with its taps, not with the decisions,
            // and its switch to LMS needs the carrier the pull-in finds (8-PSK through
            // multipath 60 / 150 Hz off, the AFC without a line: locked 4000 symbols later or
            // not at all with the cap from the start, also with the design gain down to `B`
            // under the level). A longer blind stretch (a poor signal the CMA cannot open)
            // gets the schedule, so its pull-in does not wander either.
            // Not from a line of a drifting residual carrier ([`Self::afc_tracked`]): its
            // carrier is measured, and the full gain from it wandered 13…25 Hz off within
            // 0.2 s (8-PSK with 7…10 % at −5 Hz/s, Hard).
            if !self.afc_tracked
                && self.eq.as_ref().is_some_and(|e| e.mode() == EqMode::Cma)
                && self.count < self.acq_from.max(self.eq_gen.1) + PLL_CMA_FULL_GAIN
            {
                return ki;
            }
            let cap = s.carrier_ki_at(ki, self.p.br);
            if self.count < self.acq_from + KI_SNR_SYMBOLS as usize {
                return cap;
            }
            return cap * (ki / cap).powf((x + 1.0).clamp(0.0, 1.0));
        }
        let mid = s.carrier_ki_full(ki, self.p.br);
        let cap = s.carrier_ki_at(mid, self.p.br);
        if x >= 1.0 {
            mid * (ki / mid).powf((x - 1.0).min(1.0))
        } else {
            cap * (mid / cap).powf((x + 1.0).clamp(0.0, 1.0))
        }
    }

    /// The running M2M4 S/N of the symbols in dB (−∞ before the first symbol or on noise):
    /// `S = √((2·M2² − M4)/(2 − k_a))`, `N = M2 − S`.
    fn symbol_snr_db(&self) -> f64 {
        let (m2, m4) = (self.snr_mom.0.v, self.snr_mom.1.v);
        if !(self.snr_mom.0.init && m2 > 0.0) {
            return f64::NEG_INFINITY;
        }
        let ka = self.c.cma_radius();
        let sig = ((2.0 * m2 * m2 - m4).max(0.0) / (2.0 - ka).max(0.05)).sqrt();
        let noise = m2 - sig;
        if noise <= 0.0 {
            f64::INFINITY
        } else {
            10.0 * (sig / noise).log10()
        }
    }

    /// Back to the uncapped carrier loop (a reset or an equalizer restart: a new
    /// acquisition).
    fn uncap(&mut self) {
        if self.cap_from.take().is_some() && self.cap_binds() {
            self.carrier_gains();
        }
    }

    /// A new acquisition (a burst after noise): no leak and the uncapped loop until the
    /// carrier locks again, for another [`PLL_ACQ_WINDOW`] symbols.
    fn reopen_acquisition(&mut self) {
        self.unlocked_run = 0;
        self.recheck_at = PLL_UNLOCKED_HOLD;
        self.recheck_gap = PLL_UNLOCKED_HOLD;
        self.afc_recheck = false;
        self.locked_once = false;
        self.acq_from = self.count;
        self.restart_clock();
        self.uncap();
    }

    /// Without the equalizer (#27): the rise detection of the equalizer's fade guard on the
    /// raw strobe power `p` while an acquisition can end capped (Fast / Hard where the Hz cap
    /// binds, carrier unknown). A burst [`equalizer::EQ_RESTART_RISE`] (10 dB) over a noise
    /// lead-in longer than the acquisition window would otherwise meet the capped loop at the
    /// start carrier and not be pulled in.
    ///
    /// Task H: likewise where the AFC's line made the carrier known (the cap would bind for
    /// an unknown carrier): the new acquisition starts from the AFC's carrier with the wide
    /// loop and the AFC measures the burst again. PLL follow-up: with the AFC on, at every
    /// speed and also without a line (the first AFC abstained on the lead-in, or Hard, whose
    /// acquisition is its capped loop): before, a burst 100 Hz off after 8 s of noise was
    /// not followed (8-PSK at 12 dB, Fast / Hard 108 / 103 Hz off). A loop that stayed
    /// locked through the drop ([`Self::held_lock`]: a shallow fade of a continuous signal)
    /// keeps its carrier.
    ///
    /// P-13: the clock loop starts its acquisition over on such a burst too (also with the
    /// AFC off or the carrier PLL off): the tracked `BR`'s running mean would take tens of
    /// seconds to forget the noise ahead of it.
    fn watch_rise(&mut self, p: f32) {
        let br = self.p.br;
        let binds = |s: PllSpeed| s.carrier_bn_at(br) < s.acquisition_bn_at(br);
        let afc_known = self.afc_line
            && !self.p.carrier_known()
            && (binds(self.p.pll) || (self.fast_until >= 2 && binds(PllSpeed::Fast)));
        // With the AFC on, at every speed (P-12 follow-up): the AFC measures the burst again.
        let afc = self.p.afc;
        let carrier = self.pll_on() && (self.cap_binds() || afc_known || afc);
        if !(carrier || self.p.clock_recovery) {
            return;
        }
        let changed = self.eq_fade.update(f64::from(p));
        self.gap_ended();
        if !changed {
            return;
        }
        if let Some((_, ratio, noise)) = self.eq_fade.take_rescale()
            && !noise
            && ratio >= equalizer::EQ_RESTART_RISE
            && !(self.pll_on() && self.held_lock())
        {
            self.restart_clock();
            if !carrier {
                return;
            }
            self.reopen_acquisition();
            if afc {
                // Back to the AFC's carrier (the entered one without a line; the loop may have
                // wandered on the noise), which no longer counts as known until the AFC
                // measures the burst.
                self.omega = self.afc_offset.map_or(0.0, |df| TAU * df / br);
                if std::mem::take(&mut self.afc_line) {
                    self.carrier_gains();
                }
                self.afc_again = Some(self.t_next.max(0.0) as usize);
                self.afc_recheck = false;
                self.afc_after_gap = false;
            }
        }
    }

    /// After a drop the fade guard does not re-anchor on (a fade, or a gap 10…20 dB under the
    /// burst that the guard did not take as the level: the next burst is no rise for
    /// [`Self::watch_rise`]; a noise gap whose strobes dip into the fade's −20 dB now and then
    /// never reaches [`equalizer::EQ_FADE_MAX`] strobes of a lasting drop, and its reference
    /// creeps down so the burst is a rise of less than 10 dB, which restarts nothing), with
    /// the AFC on and an M-PSK: a drop ([`equalizer::FadeGuard::take_drop_end`]) of at least
    /// [`AFC_GAP_MIN`] strobes, [`AFC_GAP_RATIO`] under the reference, that the loop did not
    /// stay locked through (it has been clearly unlocked for half of the drop, at most
    /// [`PLL_UNLOCKED_HOLD`]) has the AFC measure the signal after it again
    /// ([`Self::gap_afc`], P-12); the loops keep their state until then. Before, the loop met
    /// the burst where it had wandered or at the old AFC line, which a drifting carrier had
    /// left (8-PSK at Es/N0 14 dB with 10 % of its power in a residual carrier drifting
    /// +3 Hz/s, a 2 s gap: burst 2 30 Hz off; drifting ±2 Hz/s, a 0.5 s fade at −20 dB or
    /// 0.3 s at −12 dB, Hard: 9…20 Hz off; without a residual carrier, ±3 Hz/s and a 4 s gap:
    /// 22…35 Hz off).
    ///
    /// Not with a re-measure pending (it measures the same signal), and not for a QAM (its
    /// loops wandered 120…190 Hz after a new uncapped acquisition in Rayleigh fading).
    fn gap_ended(&mut self) {
        let Some((len, ratio)) = self.eq_fade.take_drop_end() else {
            return;
        };
        // The loop stayed locked through the drop when it has been clearly unlocked for less
        // than half of it (its lock window lags the drop: a 0.5 s fade at −20 dB at 2400 Bd
        // ended 1004 symbols into the unlock, [`Self::held_lock`]'s hold being 1024).
        let held = self.locked_once && self.unlocked_run < (len / 2).min(PLL_UNLOCKED_HOLD);
        if !(self.p.afc && self.pll_on())
            || self.c.kind().is_qam()
            || self.afc_again.is_some()
            || len < AFC_GAP_MIN
            || ratio < AFC_GAP_RATIO
            || held
        {
            return;
        }
        // No re-check is pending (`afc_recheck` goes with a pending `afc_again`).
        self.afc_again = Some(self.t_next.max(0.0) as usize);
        self.afc_after_gap = true;
        self.afc_gap_long = len >= AFC_GAP_LONG;
    }

    /// The AFC's measurement after a gap ([`Self::gap_ended`]) on the buffered block (from
    /// the absolute output index `abs0`, a full [`AFC_COARSE_SYMBOLS`] block): a line more
    /// than [`AFC_RECHECK_NEAR_BINS`] of its resolution off the tracked carrier (after the
    /// burst check, [`Self::validate_afc`]) starts a new carrier acquisition from it
    /// ([`Self::reacquire`]); without a line, after a drop of [`AFC_GAP_LONG`] strobes or
    /// more, the acquisition starts again from the tracked carrier. Otherwise (a line near
    /// the tracked carrier: a fade of a carrier the loop kept; one the burst's check
    /// rejects) nothing changes; before, every such drop restarted the acquisition, which in
    /// continuous Rayleigh or QSB fading cost lock and MER (QAM-16 at 20 dB, 1 Hz Doppler,
    /// Medium with the equalizer: MER 12.7 → 6.5 dB) and let the carrier wander (8-PSK,
    /// Hard: 2 → 20 Hz).
    fn gap_afc(&mut self, abs0: usize) {
        let saved = (
            self.omega,
            self.theta,
            self.afc_offset,
            self.afc_line,
            self.afc_res,
            self.afc_abs,
            self.afc_tracked,
            self.afc_took,
        );
        let resid_saved = (self.resid.clone(), self.resid_gain);
        let clean_saved = self.afc_clean.take();
        let kc = self.kc;
        let cur = self.omega * self.p.br / TAU;
        let prev = self.afc_offset;
        let in_range = self.run_afc(0, abs0);
        let mut took = in_range && self.afc_took;
        // No line measured (not one beyond the carrier range, nor one the burst's check
        // rejects) after a long drop: a gap, not a fade.
        let no_line = in_range && !self.afc_took && self.afc_gap_long;
        let measured = self.afc_offset;
        if took {
            // The burst's check: a line it does not confirm (it keeps the previous or the
            // entered carrier instead) changes nothing here (it put the loop at the entered
            // carrier 27 Hz off a drifting one in QSB fading).
            self.validate_afc(prev);
            took = self.afc_offset == measured;
        }
        let n = self.buf.len().min(self.coarse_len());
        let res = self.out_rate / (n as f64 * f64::from(self.c.order()));
        let far = took
            && n >= 64
            && measured.is_some_and(|new| (new - cur).abs() > AFC_RECHECK_NEAR_BINS * res);
        if !far {
            (
                self.omega,
                self.theta,
                self.afc_offset,
                self.afc_line,
                self.afc_res,
                self.afc_abs,
                self.afc_tracked,
                self.afc_took,
            ) = saved;
            (self.resid, self.resid_gain) = resid_saved;
            self.afc_clean = clean_saved;
            self.kc = kc;
            // Without a line after a gap of [`AFC_GAP_LONG`] strobes or more the loop, which
            // lost the signal in it, acquires again from where it is with the uncapped loop
            // (8-PSK with a residual carrier drifting +3 Hz/s after a 2 s gap, Hard: the AFC
            // took no line on the burst, which the capped loop met 15 Hz off and never pulled
            // in).
            if no_line {
                self.reacquire();
            }
            return;
        }
        self.reacquire();
        if self.eq.is_some() {
            self.integ = 0.0;
        }
        // A line of a drifting residual carrier sets the carrier, not a known one.
        if self.afc_tracked {
            self.afc_line = false;
        }
        self.carrier_gains();
    }

    /// [`Self::reopen_acquisition`] of the carrier loop only: the clock loop keeps its state
    /// (a fade of a continuous signal; restarting it in the fades of a two-path Rayleigh
    /// channel let Hard's tracked Br wander 4.5 Bd instead of 1.5 at 2400 Bd).
    fn reacquire(&mut self) {
        let clock = (self.clock_from, self.period_avg);
        self.reopen_acquisition();
        (self.clock_from, self.period_avg) = clock;
    }

    /// The carrier loop has locked and has not been clearly unlocked for
    /// [`PLL_UNLOCKED_HOLD`] symbols: a rise after a drop it stayed locked through (a shallow
    /// fade of a continuous signal) keeps the tracked carrier; only a loop that lost the
    /// signal (a gap, a noise lead-in) starts over from the AFC's carrier.
    fn held_lock(&self) -> bool {
        self.locked_once && self.unlocked_run < PLL_UNLOCKED_HOLD
    }

    /// Append baseband samples and process every complete symbol.
    pub fn push(&mut self, x: &[Complex32]) {
        self.buf.extend_from_slice(x);
        if self.afc_pending {
            let need = (AFC_COARSE_SYMBOLS as f64 * self.sps) as usize;
            // After a noise lead-in the AFC measures the burst: wait until a full block of
            // it is buffered (or the lead-in reaches its cap).
            let wait = |o: usize| o > 0 && self.buf.len() < o + need;
            if self.buf.len() < need || wait(self.afc_onset()) {
                return;
            }
            self.run_afc(self.base, self.base);
        }
        self.run();
    }

    /// Start (buffer index) of a burst after a lead-in of noise or silence: the leading
    /// chunks of [`AFC_ONSET_CHUNK`] symbols whose power is more than [`AFC_ONSET_DB`] under
    /// the burst level (the second-strongest chunk, so one impulse does not set it), at most
    /// [`AFC_ONSET_MAX`] symbols; 0 without such a lead-in (at least two chunks). The X^M of a
    /// block that holds the lead-in and the first symbols of a burst 25 dB stronger is the
    /// short burst segment's self-noise (an "Ok" line 49…98 Hz off through multipath).
    fn afc_onset(&self) -> usize {
        let ch = (AFC_ONSET_CHUNK as f64 * self.sps) as usize;
        let max = (AFC_ONSET_MAX as f64 * self.sps) as usize;
        if ch == 0 {
            return 0;
        }
        let end = self
            .buf
            .len()
            .min(max + (AFC_COARSE_SYMBOLS as f64 * self.sps) as usize);
        let p: Vec<f64> = self.buf[..end]
            .chunks_exact(ch)
            .map(|c| c.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>())
            .collect();
        if p.len() < 4 {
            return 0;
        }
        let mut s = p.clone();
        s.sort_by(|a, b| b.total_cmp(a));
        let level = s[1];
        if level.is_nan() || level <= 0.0 {
            return 0;
        }
        let floor = level * 10f64.powf(-AFC_ONSET_DB / 10.0);
        let lead = p.iter().take_while(|&&x| x < floor).count();
        if lead < 2 || lead == p.len() {
            return 0;
        }
        (lead * ch).min(max)
    }

    /// The AFC ([`Self::measure_afc`]) on the burst after a lead-in ([`Self::afc_onset`]),
    /// otherwise on the buffer from its start. `start`: the strobe time of `buf[0]` (the
    /// buffer's base for a pass; 0 when [`Self::rerun_afc`] has already moved `t_next` to its
    /// sub-buffer); `abs0`: the output index (within the pass) of `buf[0]`, for the wide
    /// block of the cyclic check. Returns false when the measured offset was beyond the
    /// carrier range and not taken.
    fn run_afc(&mut self, start: usize, abs0: usize) -> bool {
        let before = (self.omega, self.theta, self.afc_offset);
        // Whether this measurement takes a line (without one the offset in use stays).
        self.afc_offset = None;
        let o = self.afc_onset();
        if o == 0 || self.buf.len() - o < (AFC_SYMBOLS as f64 * self.sps) as usize / 4 {
            self.afc_abs = abs0;
            self.measure_afc();
        } else {
            let full = std::mem::take(&mut self.buf);
            self.buf = full[o..].to_vec();
            let t = self.t_next;
            // The phase of the line is extrapolated back to the first strobe.
            self.t_next = t - (start + o) as f64;
            self.afc_abs = abs0 + o;
            self.measure_afc();
            self.t_next = t;
            self.buf = full;
        }
        // #27: an offset beyond the carrier range is not taken (the entered carrier, or the
        // offset in use, stays). One line resolution of tolerance: a carrier on the edge of the
        // range measured 270.01 Hz (QPSK at 1200 Bd) is kept, not left to the loops, which
        // lock on the sideline −30 Hz from there.
        if self
            .afc_offset
            .is_some_and(|df| df.abs() > self.p.carrier_range_hz() + self.afc_res)
        {
            (self.omega, self.theta, self.afc_offset) = before;
            return false;
        }
        self.afc_took = self.afc_offset.is_some();
        if self.afc_took {
            // The carrier's phase and frequency jumped: the residual carrier's mean starts over
            // (after [`RESIDUAL_PRIOR_SYMBOLS`] when the line came from the piecewise removal,
            // or from any removal after a drop the loop lost the carrier in: before a drift
            // turns the mean away from the loop's start; a drifting carrier through a 0.5 s
            // fade at −20 dB, ±2 Hz/s, was 8 Hz off 3 s later with the 512-symbol wait).
            self.resid.restart();
            self.resid_gain = Default::default();
            if self.afc_tracked || (self.afc_after_gap && self.afc_clean.is_some()) {
                self.resid.found_by_afc();
            }
        }
        if self.afc_offset.is_none() {
            self.afc_offset = before.2;
        } else if !self.afc_line && !self.c.kind().is_qam() && !self.afc_tracked {
            // Task H: a measured carrier is a known one (M-PSK; QAM as before).
            self.afc_line = true;
            self.carrier_gains();
        }
        true
    }

    /// End of a pass: run the AFC on whatever is buffered and process the remaining symbols.
    pub fn flush(&mut self) {
        if self.afc_pending {
            self.run_afc(self.base, self.base);
        }
        self.flushing = true;
        self.run();
        self.flushing = false;
        self.eq_flush();
    }

    /// The AFC's measurement ([`Self::measure_afc_line`]); when it takes no line on an M-PSK,
    /// again with a residual carrier removed ([`Self::residual_carrier`]): a carrier of 7 %
    /// or more of an 8-PSK's power (a third of its amplitude) bends the points by up to 20°,
    /// so the X^8 line collapses (P-12 follow-up). The line measured without the tone is
    /// taken only when it is the tone's carrier (within [`AFC_REFINE_BINS`] of its
    /// resolution): a residual carrier moves with the signal, a CW interferer elsewhere in the
    /// band does not, and a tone alone leaves no line. Nothing changes where the first
    /// measurement takes a line or no strong tone is found.
    fn measure_afc(&mut self) {
        self.afc_tracked = false;
        self.afc_clean = None;
        self.measure_afc_line();
        if self.afc_offset.is_some() || self.c.kind().is_qam() {
            return;
        }
        let Some((f, a)) = self.residual_carrier() else {
            return;
        };
        let saved = (self.omega, self.theta, self.afc_res);
        let clean = remove_tone(&self.buf, self.out_rate, f, a);
        let full = std::mem::replace(&mut self.buf, clean);
        self.measure_afc_line();
        let clean = std::mem::replace(&mut self.buf, full);
        let tol = AFC_REFINE_BINS * self.afc_res.max(self.out_rate / self.buf.len() as f64);
        if self.afc_offset.is_some_and(|df| (df - f).abs() > tol) {
            self.afc_offset = None;
            (self.omega, self.theta, self.afc_res) = saved;
        }
        if self.afc_offset.is_some() {
            self.afc_clean = Some(self.coarse_block(clean));
            return;
        }
        // A drifting carrier (8-PSK with 10 %, 5 Hz/s: 4.3 Hz over the block) is not removed
        // by one tone over the block: a carrier 1.7 Hz off over the first 512 symbols is left
        // as strong as it was. Again with the tone followed piecewise
        // ([`remove_tone_tracked`]); the line must be the carrier of the first chunks (the
        // X^M block's).
        let (sr, span) = (self.out_rate, self.coarse_len());
        let chunk = (AFC_RESIDUAL_CHUNK as f64 * self.sps) as usize;
        let first = (AFC_SYMBOLS as f64 * self.sps) as usize;
        let tracked = |x: &[Complex32], f: f64| remove_tone_tracked(x, sr, f, span, chunk, first);
        let Some((clean, f_first)) = tracked(&self.buf, f) else {
            return;
        };
        let full = std::mem::replace(&mut self.buf, clean);
        self.measure_afc_line();
        let clean = std::mem::replace(&mut self.buf, full);
        let tol = AFC_REFINE_BINS * self.afc_res.max(self.out_rate / self.buf.len() as f64);
        if self.afc_offset.is_some_and(|df| (df - f_first).abs() > tol) {
            self.afc_offset = None;
            (self.omega, self.theta, self.afc_res) = saved;
        }
        self.afc_tracked = self.afc_offset.is_some();
        if self.afc_tracked {
            self.afc_clean = Some(self.coarse_block(clean));
            return;
        }
        // A second tone (a CW interferer next to the residual carrier, either the stronger:
        // the X^M of the PSK and a CW holds the CW's line M times its offset, so neither
        // alone leaves the PSK's line): the strongest line left once the first is removed
        // ([`Self::residual_carrier_in`], away from the first tone), followed piecewise as
        // well. The line is taken only at the carrier of one of the two tones (a residual
        // carrier; two CWs off the PSK's carrier leave its line elsewhere, a CW alone none).
        let bin = self.out_rate / clean.len().min(self.coarse_len()).max(1) as f64;
        let Some((f2, _)) = self
            .residual_carrier_in(&clean)
            .filter(|&(f2, _)| (f2 - f).abs() > AFC_REFINE_BINS * bin)
        else {
            return;
        };
        let Some((clean2, f2_first)) = tracked(&clean, f2) else {
            return;
        };
        let full = std::mem::replace(&mut self.buf, clean2);
        self.measure_afc_line();
        let clean2 = std::mem::replace(&mut self.buf, full);
        let tol = AFC_REFINE_BINS * self.afc_res.max(self.out_rate / self.buf.len() as f64);
        if self
            .afc_offset
            .is_some_and(|df| (df - f_first).abs() > tol && (df - f2_first).abs() > tol)
        {
            self.afc_offset = None;
            (self.omega, self.theta, self.afc_res) = saved;
        }
        self.afc_tracked = self.afc_offset.is_some();
        if self.afc_tracked {
            self.afc_clean = Some(self.coarse_block(clean2));
        }
    }

    /// Samples in the AFC's long block ([`AFC_COARSE_SYMBOLS`] symbols).
    fn coarse_len(&self) -> usize {
        (AFC_COARSE_SYMBOLS as f64 * self.sps) as usize
    }

    /// The first [`AFC_COARSE_SYMBOLS`] symbols of `v` (a copy of the AFC's buffer).
    fn coarse_block(&self, mut v: Vec<Complex32>) -> Vec<Complex32> {
        v.truncate(self.coarse_len());
        v
    }

    /// A residual carrier of an M-PSK on the AFC's block (its first
    /// [`AFC_COARSE_SYMBOLS`] symbols): the strongest line of the plain spectrum within the
    /// AFC's search (the strict CFAR test of [`band_peak`]), refined by Measurement of Freq
    /// within ±2 bins, holding at least [`AFC_RESIDUAL_MIN_SHARE`] of the block's power.
    /// Returns its frequency (Hz from the guess) and complex amplitude at sample 0.
    fn residual_carrier(&self) -> Option<(f64, C64)> {
        self.residual_carrier_in(&self.buf)
    }

    /// [`Self::residual_carrier`] on the samples `x` (the AFC's buffer or a copy of it with
    /// a tone removed).
    fn residual_carrier_in(&self, x: &[Complex32]) -> Option<(f64, C64)> {
        let n = x.len().min((AFC_COARSE_SYMBOLS as f64 * self.sps) as usize);
        if n < 64 {
            return None;
        }
        let block = &x[..n];
        let mf = f64::from(self.c.order());
        let search = AUTO_CARRIER_RANGE.min(AFC_RANGE.max(0.9 / mf));
        let lim = (search * self.p.br).min(0.45 * self.out_rate);
        let f0 = band_peak(block, self.out_rate, -lim, lim, AFC_LN_PFA_STRICT)?;
        let bin = self.out_rate / n as f64;
        let bs: Samples = block.to_vec().into();
        let f = sa_dsp::measure::tone(&bs, self.out_rate, f0 - 2.0 * bin, f0 + 2.0 * bin)
            .map_or(f0, |t| t.freq);
        let a = dtft(block, self.out_rate, f);
        let power = block.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / n as f64;
        (a.norm_sqr() >= AFC_RESIDUAL_MIN_SHARE * power).then_some((f, a))
    }

    fn measure_afc_line(&mut self) {
        self.afc_pending = false;
        self.afc_res = 0.0;
        let br = self.p.br;
        let nc = self
            .buf
            .len()
            .min((AFC_COARSE_SYMBOLS as f64 * self.sps) as usize);
        // QAM's X^4 line is weak (QAM-32: |E a⁴|/E|a|⁴ ≈ 0.15): use the long block.
        let fine_syms = if self.c.kind().is_qam() {
            AFC_COARSE_SYMBOLS
        } else {
            AFC_SYMBOLS
        };
        let n = self.buf.len().min((fine_syms as f64 * self.sps) as usize);
        if n < 64 {
            return;
        }
        let m = if self.c.kind().is_qam() {
            4
        } else {
            self.c.order()
        };
        let mf = f64::from(m);
        // Decision-free coarse estimate: mean phase increment of the matched-filter output,
        // ×2 because the filter centred on the guess halves the apparent offset.
        let coarse = 2.0 * coarse_offset(&self.buf[..nc], self.out_rate);
        // P-12 (#27 follow-up): the cyclic carrier check on the same block, from the wide
        // front-end. When the spectral correlation at cycle frequency Br shows the band edges
        // ([`cyclic`], significance [`CYCLIC_MIN_Z`]), its decision-free carrier estimate
        // chooses the X^M comb member (the line keeps the measurement): it replaces the coarse
        // estimate and the prior centred on the entered carrier in the comb pick, a pick more
        // than half a comb step (Br/(2M)) from it is an alias (the AFC abstains), and it
        // resolves the Br/M ambiguity of the symbol-rate fallback. Unlike the mean phase
        // increment it does not follow the matched filter's cut of the far band edge (QPSK at
        // 1200 Bd +250 Hz at 20 dB: coarse +227.6 Hz, the prior took the sideline −50 Hz) and a
        // channel's tilt moves it by a fraction of the excess band, not of the whole band (QPSK
        // at 1000 Bd through a deeply tilted 3-path channel, −50 Hz: the coarse estimate
        // pointed at the +Br/4 alias +200 Hz). This replaced the empirical near-edge gates.
        // Only up to M = [`CYCLIC_MAX_ORDER`]: half the comb step Br/(2M) must exceed the
        // estimate's multipath bias. Computed only where a member is to be chosen (below).
        let cyc_of = |s: &Self| {
            (m <= CYCLIC_MAX_ORDER)
                .then(|| s.cyclic_check(nc))
                .flatten()
                .filter(|c| c.z >= CYCLIC_MIN_Z)
                .map(|c| c.offset_hz)
        };
        // #27: the search covers the auto carrier range of the X^M symmetry (QPSK / QAM
        // ±0.225·Br, BPSK ±Br/4, 8-PSK and π/4-DQPSK ±0.1125·Br; at least ±0.1·Br): a carrier
        // the loops may reach is measured.
        let search = AUTO_CARRIER_RANGE.min(AFC_RANGE.max(0.9 / mf));
        let lim = (mf * search * br).min(0.45 * self.out_rate);
        let measure_on = |n: usize| {
            let w = involution::power(&self.buf[..n], m, Normalize::Magnitude);
            let ws: Samples = w.clone().into();
            let line = sa_dsp::measure::line(
                &ws,
                (0, n),
                self.out_rate,
                (-lim, lim),
                &sa_dsp::no_progress,
            )
            .ok()
            .flatten()
            .filter(|l| l.status.is_ok());
            (w, ws, line)
        };
        let (mut w, mut ws, mut line) = measure_on(n);
        // The line came from the de-chirp search (a drift was detected).
        let mut dechirped = false;
        let mut n = n;
        // A Doppler drift smears QAM's weak X^4 line over the long block: try de-chirped
        // versions for a few drift rates and keep the most significant line (the frequency
        // of a de-chirped line is the one at the start of the block).
        if line.is_none() && self.c.kind().is_qam() {
            let mut best: Option<(f64, Vec<Complex32>, sa_dsp::measure::LineMeasurement)> = None;
            for &rate in &AFC_CHIRP_RATES {
                for sign in [-1.0, 1.0] {
                    let r = sign * rate * mf;
                    let v: Vec<Complex32> = w
                        .iter()
                        .enumerate()
                        .map(|(i, x)| {
                            let t = i as f64 / self.out_rate;
                            let ph = -std::f64::consts::PI * r * t * t;
                            x * Complex32::from_polar(1.0, ph as f32)
                        })
                        .collect();
                    let vs: Samples = v.clone().into();
                    if let Some(l) = sa_dsp::measure::line(
                        &vs,
                        (0, n),
                        self.out_rate,
                        (-lim, lim),
                        &sa_dsp::no_progress,
                    )
                    .ok()
                    .flatten()
                    .filter(|l| l.status.is_ok())
                        && best.as_ref().is_none_or(|b| l.snr_db > b.2.snr_db)
                    {
                        best = Some((r, v, l));
                    }
                }
            }
            if let Some((_, v, l)) = best {
                ws = v.clone().into();
                w = v;
                line = Some(l);
                dechirped = true;
            }
        }
        // A Doppler drift smears the line of the long QAM block: retry on 512 symbols.
        let n_short = self.buf.len().min((AFC_SYMBOLS as f64 * self.sps) as usize);
        if line.is_none() && n > n_short && n_short >= 64 {
            (w, ws, line) = measure_on(n_short);
            n = n_short;
        }
        // Without a significant line (weak QAM-32 X^4, a line smeared by Doppler, a fragment
        // that starts in the noise), in this order (module docs): 1. PSK strict peak; 2. PSK
        // long block; 3. PSK loose peak confirmed by the next block; 4. the symbol-rate X^M at
        // the best timing phase; 5. the coarse estimate of the *first* block if > 3σ from 0;
        // otherwise the entered carrier is kept.
        // The fallback peak of the X^M block `w` near `f0` (refined by Measurement of Freq
        // within ±2 bins), if it holds > 5 % of the mean magnitude.
        let out_rate = self.out_rate;
        let peak_line = |w: &[Complex32], ws: &Samples, f0: f64| {
            let n = w.len();
            let df = out_rate / n as f64;
            let t = sa_dsp::measure::tone(ws, out_rate, f0 - 2.0 * df, f0 + 2.0 * df)?;
            let mean_abs = w.iter().map(|v| f64::from(v.norm())).sum::<f64>() / n as f64;
            (t.amp > 0.05 * mean_abs).then_some(sa_dsp::measure::LineMeasurement {
                freq: t.freq,
                amp: t.amp,
                snr_db: f64::NAN,
                noise_bw_hz: 0.0,
                uncertainty_hz: f64::NAN,
                samples_used: n,
                decimation: 1,
                duration_s: n as f64 / out_rate,
                status: sa_dsp::measure::LineStatus::Ok,
                window: sa_dsp::measure::RefineWindow::Rect,
            })
        };
        let psk = !self.c.kind().is_qam();
        // A fallback line must dominate the band of its block ([`line_dominates`]): the
        // band-wide CFAR tests assume a flat noise floor, but through a dispersive channel the
        // X^M self-noise (the cross terms of the echoes) is coloured, and the strict test
        // passed a self-noise peak 313 Hz from the line at 0 (QPSK through
        // [1, 0.5∠1.2, 0.3∠−2.5]: AFC −78.2 Hz instead of 0); the probe of a framed HF modem
        // puts a comb of genuine lines into X^M. Without a dominant line the AFC keeps the
        // entered carrier rather than guess.
        let dominant = |w: &[Complex32], f0: f64| {
            // The guard covers a drift over the block (the confirmation's allowance).
            let guard = mf * AFC_CONFIRM_DRIFT * br;
            line_dominates(w, out_rate, f0, (-lim, lim), br, guard, AFC_DOMINANCE)
        };
        // PSK: also the line of Measurement of Freq must dominate (8-PSK through a 3-path
        // channel: an "Ok" X^8 self-noise line 700 Hz from the carrier, AFC ±87 Hz at 1000 Bd).
        let line = line.filter(|l| !psk || dominant(&w[..n], l.freq));
        // 1. PSK: a peak that passes the strict test (false alarm ≈ 1e-4, [`peak_significant`]).
        let mut line = line.or_else(|| {
            if !psk {
                return None;
            }
            let f0 = band_peak(&w[..n], out_rate, -lim, lim, AFC_LN_PFA_STRICT)?;
            if !dominant(&w[..n], f0) {
                return None;
            }
            peak_line(&w[..n], &ws, f0)
        });
        // 2. PSK: the long block (e.g. the V fragment starts in the noise before a burst; a weak
        //    line such as the X^4 line of GMSK). After the strict peak, because a drift smears
        //    the long block's line and the comb pick can then land Br/M off (module docs).
        if line.is_none() && psk && nc > n {
            let (w2, ws2, l2) = measure_on(nc);
            if l2.as_ref().is_some_and(|l| dominant(&w2, l.freq)) {
                (w, ws, line, n) = (w2, ws2, l2, nc);
            }
        }
        // 3. PSK: a weaker peak (false alarm ≈ 1e-2) of the first block, confirmed at the same
        //    frequency (± a drift allowance) by an equally loose local test on the next,
        //    independent block of as many samples: a noise peak practically never repeats
        //    (≈ 1e-2 · 1e-2), a weak or drifting line does.
        if line.is_none() && psk && self.buf.len() >= 2 * n {
            let fa = band_peak(&w[..n], out_rate, -lim, lim, AFC_LN_PFA_LOOSE);
            let confirmed = fa.filter(|&fa| {
                let wb = involution::power(&self.buf[n..2 * n], m, Normalize::Magnitude);
                let tol = 3.0 * out_rate / n as f64 + mf * AFC_CONFIRM_DRIFT * br;
                band_peak(&wb, out_rate, fa - tol, fa + tol, AFC_LN_PFA_LOOSE).is_some()
            });
            if let Some(fa) = confirmed.filter(|&fa| dominant(&w[..n], fa)) {
                line = peak_line(&w[..n], &ws, fa);
            }
        }
        let Some(t) = line else {
            if let Some((df, th)) = self.symbol_rate_afc(nc, m, &|s: &Self| cyc_of(s)) {
                self.omega = TAU * df / br;
                self.theta = th;
                self.afc_offset = Some(df);
                return;
            }
            // No line: the entered carrier is kept. (The decision-free estimate of the first
            // block, the former last resort, is the spectrum's centroid: a dispersive channel
            // tilts the spectrum and moved it 80–90 Hz at 1000 Bd, GitHub #27.)
            return;
        };
        // The strongest line can be a clock sideline M·Fc ± k·Br (PSK-8/16 with α ≤ 0.35 show
        // an almost flat comb): an offset of Br/M is invisible to the decisions (one
        // constellation step per symbol). The comb member is chosen by [`comb_centre`].
        let sigma = (0.5 * br / (nc as f64 / self.sps).max(1.0).sqrt()).max(1e-3 * br);
        let res = self.out_rate / (n as f64 * mf);
        self.afc_res = res;
        // The member must lie within the search range (the prior and the coarse estimate
        // decide among the members). With a detected drift (de-chirped line) it is
        // bounded more tightly by the ±5 % prior (+20 %): the likelihood could otherwise pick
        // a member Br/M away, which the decisions cannot detect.
        let allowed = |c: f64| {
            let lim = if dechirped {
                1.2 * AFC_PRIOR * br
            } else {
                search * br + res
            };
            (c / mf).abs() <= lim
        };
        // PSK: with a clear winner among all the comb's members (> 10 dB,
        // [`COMB_CLEAR_RATIO`], inside the search) the cyclic check is skipped (it cost the
        // quality strip ≈ 20 % on every block): the fallback below takes the winner as before
        // the check. Not QAM: its weak X^4 line can be out-shone by a self-noise line through
        // multipath, which the check rejects as an alias (2 of the 1728 records of
        // `slow_pp27c_cyclic_afc`).
        let all = comb_evidence(&w, self.out_rate, t.freq, br, |c| {
            c.abs() < 0.5 * self.out_rate
        });
        let clear = clear_winner(&all).is_some_and(|c| psk && allowed(c));
        let cyc = if clear { None } else { cyc_of(self) };
        // P-12: with the cyclic estimate, the comb pick without the prior, and no alias.
        if let Some(fc) = cyc {
            let pick = comb_centre(
                &w,
                self.out_rate,
                t.freq,
                br,
                mf,
                fc,
                br / (4.0 * mf),
                None,
                allowed,
            );
            if (pick / mf - fc).abs() > 0.5 * br / mf {
                return;
            }
            self.take_afc_line(&w, &ws, t.freq, pick, m);
            return;
        }
        // The fallback, as before the check (P-12): without a significant cyclic feature
        // (offset QPSK, no excess band, a short or weak block), for PSK-16 and up, and for a
        // PSK comb with a clear winner, the comb pick uses the coarse estimate and the prior,
        // with the near-edge confirmation below.
        // #27: a comb member of the line (within 10 dB of it, inside the search) confirmed by
        // the decision-free coarse estimate (within a quarter of the member spacing Br/M) is
        // the carrier; the prior centred on the entered carrier would otherwise pick the
        // sideline `M·Δf − Br` near the edge of the search (QPSK at 1200 Bd, +250 Hz at 20 dB:
        // line +250.0 Hz, coarse +227.6 Hz, the prior took −50.0 Hz, where Medium reported a
        // lock; another record: the sideline the stronger line, 0.0776 vs 0.0774). Through
        // multipath the coarse estimate is biased by up to ≈ Br/M (QPSK at 1000 Bd: −233…−278 Hz
        // with the carrier at 0 or +20 Hz), so a member is taken only with the near-edge
        // signature below; otherwise the comb pick decides as before.
        let a_line = dtft(&w, self.out_rate, t.freq).norm();
        let near = (-3..=3)
            .map(|j| t.freq + f64::from(j) * br)
            .filter(|&c| {
                c.abs() < 0.5 * self.out_rate
                    && (c / mf - coarse).abs() <= AFC_CONFIRM_SPACING * br / mf
                    && dtft(&w, self.out_rate, c).norm() * COMB_CLEAR_RATIO >= a_line
            })
            .min_by(|x, y| (x / mf - coarse).abs().total_cmp(&(y / mf - coarse).abs()));
        // #27: a carrier beyond the search: its line lies outside, a sideline `M·Δf ∓ Br`
        // inside, which is the false-lock point `Δf ∓ Br/M`, and the decision-directed loops
        // lock on it from the entered carrier (QPSK at 1200 Bd: +285 Hz → −15 Hz; +405 Hz →
        // +105 Hz). When the decision-free coarse estimate is beyond the search too and the
        // comb pick without the search bound and the prior (coarse estimate and line
        // amplitudes) lands there, within the coarse estimate's σ, the AFC abstains. QPSK at
        // 1200 Bd, +405 Hz: coarse
        // +402.8 Hz (σ 13.3 Hz), free pick +405.0 Hz; 8-PSK at 2400 Bd, +405 Hz: 404.4 / 405.0 Hz
        // (σ 26.5 Hz). Through multipath the coarse estimate is biased by up to ≈ Br/M and can
        // sit on the member beyond (QPSK at 1000 Bd through a non-minimum-phase channel: coarse
        // −254.2 Hz, member −250.0 Hz, 0.4σ; a STANAG 4285 recording: +274.2 / +300.1 Hz, 1.0σ),
        // where the free pick lands on it too although the stronger line is inside (0.0471 vs
        // 0.0369; 0.0005 vs 0.0002). The abstention is harmless there (the loops start from the
        // entered carrier, which is right), but no lock may be vetoed on this evidence: at a
        // false point the line amplitudes (0.76 of the strongest at +285 Hz, 8 dB) and the
        // distance overlap with the multipath cases.
        if coarse.abs() > search * br {
            let free = comb_centre(
                &w,
                self.out_rate,
                t.freq,
                br,
                mf,
                coarse,
                sigma,
                None,
                |c| c.abs() < 0.5 * self.out_rate,
            );
            if !allowed(free) && (free / mf - coarse).abs() <= sigma {
                return;
            }
        }
        let pick = comb_centre(
            &w,
            self.out_rate,
            t.freq,
            br,
            mf,
            coarse,
            sigma,
            Some(AFC_PRIOR * br),
            allowed,
        );
        // The near-edge signature (QPSK at 1200 Bd +232…+265 Hz: the prior took the adjacent
        // sideline): the member is one comb step from the pick, at least
        // [`AFC_CONFIRM_EDGE`]·Br off, the coarse estimate between the entered carrier and the
        // member (the matched filter centred on the entered carrier cuts the far band edge,
        // which pulls the coarse estimate towards it, never past the member) within
        // [`AFC_CONFIRM_SIGMAS`]σ, and the member's line [`AFC_CONFIRM_AMP`] of the pick's or
        // stronger. Through multipath (QPSK at 1000 Bd, carriers +40 / −60 / +70 Hz through
        // random 3-path channels) a biased coarse estimate "confirmed" the sideline 250 Hz
        // off in 15 of 240 records; each of them fails at least one of these tests.
        let confirmed = near.filter(|&c| {
            let (cc, step) = (c / mf, (c - pick).abs() / br);
            allowed(c)
                && (0.5..1.5).contains(&step)
                && cc.abs() >= AFC_CONFIRM_EDGE * br
                && coarse * cc > 0.0
                && coarse.abs() <= cc.abs()
                && (cc - coarse).abs() <= AFC_CONFIRM_SIGMAS * sigma
                && dtft(&w, self.out_rate, c).norm()
                    >= AFC_CONFIRM_AMP * dtft(&w, self.out_rate, pick).norm()
        });
        let centre = confirmed.unwrap_or(pick);
        self.take_afc_line(&w, &ws, t.freq, centre, m);
    }

    /// The cyclic carrier check ([`cyclic::cyclic_carrier`]) on the AFC block's first `n`
    /// samples, within ±Br/2: from the wide front-end of the input when the buffer is the
    /// matched filter's output ([`Self::set_wide_source`]), from the buffer with RRC off;
    /// `None` with RRC on and no input attached.
    fn cyclic_check(&self, n: usize) -> Option<cyclic::CyclicCarrier> {
        let br = self.p.br;
        let alpha = self.p.rrc.unwrap_or(CYCLIC_DEFAULT_ALPHA);
        let lim = 0.5 * br;
        match &self.wide {
            // RRC on without an attached input: the buffer is the matched filter's output,
            // whose cut of the far band edge biases or removes the feature.
            None if self.p.rrc.is_some() => None,
            None => cyclic::cyclic_carrier(
                &self.buf[..n.min(self.buf.len())],
                self.out_rate,
                br,
                alpha,
                lim,
            ),
            Some(ws) => {
                let j0 = self.afc_abs;
                let fe = ws
                    .fe
                    .get_or_init(|| FrontEnd::for_input(ws.sr, self.carrier0, br, None, ws.real));
                let x = fe
                    .block(&ws.samples, ws.range, (j0, j0 + n), &sa_dsp::no_progress)
                    .ok()?;
                cyclic::cyclic_carrier(&x, self.out_rate, br, alpha, lim)
            }
        }
    }

    /// Take the comb member `centre` of the X^M block `w` (`ws`; `line` the measured line) as
    /// the AFC's carrier: refined near it, `Δf = f/M`, and the line's phase at the first strobe.
    fn take_afc_line(&mut self, w: &[Complex32], ws: &Samples, line: f64, centre: f64, m: u32) {
        let (br, mf) = (self.p.br, f64::from(m));
        let f = if (centre - line).abs() > 1e-9 {
            // Refine near the chosen centre: a member lies a whole number of Br from the
            // measured line, so within a few bins of the block (P-12; ±Br/4 let a weak
            // member's refinement land on a noise or self-noise peak 40…60 Hz off in carrier
            // units: QPSK at 6 dB through multipath, QAM-16 at 6 dB).
            let half = (AFC_REFINE_BINS * self.out_rate / w.len().max(1) as f64).min(br / 4.0);
            sa_dsp::measure::tone(ws, self.out_rate, centre - half, centre + half)
                .map_or(centre, |x| x.freq)
        } else {
            line
        };
        let acc = dtft(w, self.out_rate, f);
        let df = f / mf;
        self.omega = TAU * df / br;
        let mom = self.c.moment(m);
        let ref_arg = f64::from(mom.im).atan2(f64::from(mom.re));
        // Phase of the line at sample 0, advanced to the first strobe (at t_next).
        self.theta = (acc.arg() - ref_arg) / mf + self.omega * self.t_next / self.sps;
        self.afc_offset = Some(df);
    }

    /// The AFC again ([`Self::run_afc`]) on the buffered samples from the absolute sample
    /// `from` on, for the next strobe (an equalizer restart on a burst after noise). Without a
    /// line the carrier stays where the restart put it.
    fn rerun_afc(&mut self, from: usize) {
        self.afc_again = None;
        let o = from.saturating_sub(self.base).min(self.buf.len());
        let full = std::mem::take(&mut self.buf);
        self.buf = full[o..].to_vec();
        let t = self.t_next;
        self.t_next = t - (self.base + o) as f64;
        let prev = self.afc_offset;
        // `t_next` is relative to the sub-buffer already. After a range revert nothing was
        // measured: keep the offset in use.
        if std::mem::take(&mut self.afc_recheck) {
            self.recheck_afc(self.base + o);
        } else if self.afc_after_gap {
            self.gap_afc(self.base + o);
        } else if self.run_afc(0, self.base + o) {
            self.validate_afc(prev);
        }
        self.afc_after_gap = false;
        self.t_next = t;
        self.buf = full;
    }

    /// A re-check of the carrier (P-12 follow-up) on the buffered block (from the absolute
    /// output index `abs0`), for a PSK carrier loop that has stayed clearly unlocked for
    /// `recheck_at` symbols with the AFC on: a carrier step the loop does not follow (Hard on
    /// a QPSK +60 Hz step at Es/N0 10 dB slipped for 4 s; the unlocked leak pulled it back
    /// to the old AFC carrier meanwhile), or a wide loop that wandered off a poor signal. The
    /// AFC's line is taken (carrier, phase, the leak's target, a known carrier) when the loop
    /// is more than [`AFC_RECHECK_NEAR_BINS`] of the line's resolution off it and either
    /// - it is the entered or the previous AFC carrier (within [`AFC_REFINE_BINS`]), or
    /// - its X^M line on the block is [`AFC_RECHECK_MARGIN`] times the line at the tracked,
    ///   the entered and the previous carrier, the running S/N is at most
    ///   [`KI_SNR_BLEND_DB`] under the level where the decisions are reliable, the block is
    ///   not of a gap or a fade ([`equalizer::FadeGuard::dropped`]) and the line is not a
    ///   comb alias (within [`AFC_RECHECK_NEAR_BINS`] of a whole Br/M from the tracked, the
    ///   entered or the previous AFC carrier: the comb's ambiguity, which the decisions do
    ///   not see — so a real step that close to a whole Br/M, 8-PSK at 2400 Bd 300 ± 2.3 Hz,
    ///   is not taken on its strength);
    ///
    /// and in both cases it is modulated: a line that keeps less than
    /// [`AFC_RECHECK_CW_RATIO`] of its X^M line once the steady tone at its carrier is removed
    /// ([`modulated_line_share`]) is a tone's (a CW interferer in a gap, whose M2M4 S/N reads
    /// high and on which an M-PSK loop then reads locked); a PSK with a residual carrier keeps
    /// it. Otherwise nothing changes, also the AFC's resolution and block.
    fn recheck_afc(&mut self, abs0: usize) {
        let saved = (
            self.omega,
            self.theta,
            self.afc_offset,
            self.afc_line,
            self.afc_res,
            self.afc_abs,
        );
        let resid_saved = self.resid.clone();
        let br = self.p.br;
        let cur = self.omega * br / TAU;
        let restore = |s: &mut Self| {
            s.resid = resid_saved.clone();
            let line = s.afc_line;
            (
                s.omega,
                s.theta,
                s.afc_offset,
                s.afc_line,
                s.afc_res,
                s.afc_abs,
            ) = saved;
            if line != s.afc_line {
                s.carrier_gains();
            }
        };
        if !(self.run_afc(0, abs0) && self.afc_took) {
            return restore(self);
        }
        let Some(new) = self.afc_offset else {
            return restore(self);
        };
        let m = self.c.order();
        let mf = f64::from(m);
        let n = self
            .buf
            .len()
            .min((AFC_COARSE_SYMBOLS as f64 * self.sps) as usize);
        if n < 64 {
            return restore(self);
        }
        let block = &self.buf[..n];
        let res = self.out_rate / (n as f64 * mf);
        // A residual carrier at the line's carrier ([`Self::residual_carrier`], within
        // [`AFC_REFINE_BINS`]) of a signal whose loop has confirmed one (the modulus test of
        // [`ResidualMean`]; unbalanced data or an unmodulated preamble make the same plain
        // line but fail it): the lines are compared without it (it bends the M-PSK's points,
        // so its X^M lines shrink: 8-PSK with 5 % after a 30 Hz step, the new line 2.9 times
        // the old one with it, 4…5 times without).
        let resid = self
            .resid
            .seen
            .then(|| self.residual_carrier())
            .flatten()
            .filter(|&(f, _)| (f - new).abs() <= AFC_REFINE_BINS * res);
        // A line the AFC measured only once a residual carrier was removed
        // ([`Self::measure_afc`], at that carrier: the measurement is the test that it is no
        // tone's) is compared on the block it was measured on, without the carrier, also on a
        // signal whose loop never confirmed one (it never locked: a burst after a noise
        // lead-in or a gap whose AFC line the loop lost).
        let removed = self.afc_clean.take();
        let clean: Vec<Complex32>;
        let lines = if let Some((f, a)) = resid {
            clean = remove_tone(block, self.out_rate, f, a);
            &clean[..]
        } else if let Some(c) = &removed {
            c
        } else {
            block
        };
        let w = involution::power(lines, m, Normalize::Magnitude);
        let score = |df: f64| dtft(&w, self.out_rate, mf * df).norm();
        // Near the tracked carrier (within the loop's reach) the loop is right: it is finer
        // than a line re-measured on a poor block (on a real STANAG 4285 record ±1 Hz, which
        // Slow then took seconds to pull back), so nothing changes.
        if (new - cur).abs() <= AFC_RECHECK_NEAR_BINS * res {
            return restore(self);
        }
        // A line of the piecewise removal of a drifting residual carrier
        // ([`remove_tone_tracked`]: at the tone's carrier, so modulated) on a signal whose
        // loop has confirmed one: a drifting carrier the loop lost (a slip turns the mean away
        // from the removed one), which neither the old carrier nor the X^M lines of the whole
        // block (smeared by the drift) confirm. Not on a gap's or a fade's block, never a comb
        // alias of the tracked or the previous carrier. No [`modulated_line_share`] test: it
        // removes one steady tone over the block, which a drifting carrier survives (the test
        // would read the PSK's line as a tone's), and the tracked path already is that test
        // with the tone followed: its line is measured with the tone removed piecewise and
        // taken only at the tone's carrier, and a tone alone (a CW, also a drifting one)
        // leaves no X^M line there once removed. Likewise a line of the one-tone (or
        // two-tone) removal, also taken only at a removed tone's carrier: the X^M lines over
        // the block, smeared by a drift (3 Hz/s: 20 Hz of X^8 over 2048 symbols at 2400 Bd),
        // read 2.5 times the others on a carrier the loop lost after a gap.
        if removed.is_some() && resid_saved.seen && !self.eq_fade.dropped() {
            let step = br / mf;
            let alias = |a: f64| {
                let d = (new - a) / step;
                d.round() != 0.0 && (d - d.round()).abs() * step <= AFC_RECHECK_NEAR_BINS * res
            };
            if ![Some(cur), saved.2].iter().flatten().any(|&a| alias(a)) {
                return self.recheck_took();
            }
        }
        // An unmodulated line: a steady tone, not the M-PSK (its X^M line goes with the tone).
        let line = score(new);
        if removed.is_none()
            && modulated_line_share(block, self.out_rate, m, new, res) < AFC_RECHECK_CW_RATIO
        {
            return restore(self);
        }
        // The loop is off a carrier the AFC confirms: the entered one or the previous AFC
        // carrier (within a few bins of the line; also back from a comb sideline) …
        let same = |a: f64| (a - new).abs() <= AFC_REFINE_BINS * res;
        let refs = [Some(0.0), saved.2];
        if refs.iter().flatten().any(|&a| same(a)) {
            return self.recheck_took();
        }
        // … or a new carrier: never on a gap's or a fade's block, and never a comb alias.
        let step = br / mf;
        let alias = |a: f64| {
            let d = (new - a) / step;
            d.round() != 0.0 && (d - d.round()).abs() * step <= AFC_RECHECK_NEAR_BINS * res
        };
        let others = [Some(cur), Some(0.0), saved.2];
        if self.eq_fade.dropped() || others.iter().flatten().any(|&a| alias(a)) {
            return restore(self);
        }
        // A line far over those at the tracked, the entered and the previous carrier, and a
        // signal whose decisions are nearly reliable (on the record, in fades at an S/N of
        // 4…7 dB, the AFC took lines 68 / 108 Hz off at 1.6…2.4 times the others; carrier
        // steps 4.5…35 times at 9.6…12.7 dB).
        let best = others
            .iter()
            .flatten()
            .map(|&a| score(a))
            .fold(0.0, f64::max);
        let thr = match self.p.pll {
            PllSpeed::Slow | PllSpeed::Medium => self.ki_snr_db_slow,
            PllSpeed::Fast | PllSpeed::Hard => self.ki_snr_db,
        };
        // A line with a confirmed residual carrier at its carrier (`resid` above: the plain
        // line at the X^M line's carrier and the loop's modulus test agree) needs no S/N: the
        // running M2M4 S/N reads a residual carrier that turns against the loop as noise
        // (8-PSK with 10 % of its power in the carrier, 30 Hz off at Es/N0 14 dB: 7…8 dB,
        // under the level 8.9 dB).
        let strong =
            resid.is_some() || removed.is_some() || self.symbol_snr_db() >= thr - KI_SNR_BLEND_DB;
        if strong && line > AFC_RECHECK_MARGIN * best {
            self.recheck_took();
        } else {
            restore(self);
        }
    }

    /// [`Self::recheck_afc`] took the line: the next re-check after the current interval
    /// (the unlocked run goes on: the loop counts as unlocked through it until it locks).
    fn recheck_took(&mut self) {
        self.recheck_at = self.unlocked_run + self.recheck_gap;
    }

    /// After [`Self::rerun_afc`]: the re-measured offset is taken only when its X^M line on
    /// the burst is clearly stronger ([`AFC_AGAIN_MARGIN`]) than at the offset in use before
    /// (the previous AFC) and at the entered carrier; otherwise the stronger of those two
    /// stays. Decision-free and phase-blind (the equalizer is not converged yet): on a burst
    /// through multipath the AFC can pick a wrong line.
    fn validate_afc(&mut self, prev: Option<f64>) {
        let Some(new) = self.afc_offset else {
            return;
        };
        // A line measured only once a residual carrier was removed ([`Self::measure_afc`]) is
        // that carrier's, which the burst's plain spectrum shows: the X^M lines cannot
        // confirm it (on the received block the carrier bends the points, so the line has
        // collapsed: 8-PSK with 10 % of its power in the carrier after a noise lead-in, the
        // entered carrier was kept; a drifting carrier smears them over the block: 3 Hz/s,
        // 20 Hz of X^8 over 2048 symbols at 2400 Bd).
        if self.afc_clean.is_some() {
            return;
        }
        let br = self.p.br;
        let m = if self.c.kind().is_qam() {
            4
        } else {
            self.c.order()
        };
        let mf = f64::from(m);
        let n = self
            .buf
            .len()
            .min((AFC_COARSE_SYMBOLS as f64 * self.sps) as usize);
        if n < 64 {
            return;
        }
        let w = involution::power(&self.buf[..n], m, Normalize::Magnitude);
        let score = |df: f64| dtft(&w, self.out_rate, mf * df).norm();
        let mut keep = (0.0, score(0.0));
        if let Some(p) = prev
            && (p - new).abs() > 1e-9
        {
            let sp = score(p);
            if sp > keep.1 {
                keep = (p, sp);
            }
        }
        // Within the line's resolution the new (finer) value is the same carrier.
        let res = self.out_rate / (n as f64 * mf);
        if score(new) > AFC_AGAIN_MARGIN * keep.1 || (keep.0 - new).abs() <= res {
            return;
        }
        let (df, _) = keep;
        let acc = dtft(&w, self.out_rate, mf * df);
        let mom = self.c.moment(m);
        let ref_arg = f64::from(mom.im).atan2(f64::from(mom.re));
        self.omega = TAU * df / br;
        self.theta = (acc.arg() - ref_arg) / mf + self.omega * self.t_next / self.sps;
        self.afc_offset = Some(df);
        self.resid.restart();
        self.resid_gain = Default::default();
    }

    /// Symbol-rate X^M carrier estimate on the first `n` buffered samples: for 8 timing
    /// phases, `u_k = x(k·sps + φ)^M/|x|^(M−1)` and its strongest line within ±Br/2 (sample
    /// rate Br) by Measurement of Freq; the phase with the strongest significant line wins.
    /// Unambiguous for |Δf| < Br/(2M); with the cyclic carrier estimate (`cyc`, evaluated
    /// only when a line was found, P-12) the alias nearest it is taken, within the AFC's
    /// search. Returns `(Δf Hz, θ at the first
    /// strobe)`.
    fn symbol_rate_afc(
        &self,
        n: usize,
        m: u32,
        cyc: &dyn Fn(&Self) -> Option<f64>,
    ) -> Option<(f64, f64)> {
        let br = self.p.br;
        let mf = f64::from(m);
        let nsym = (n as f64 / self.sps) as usize;
        if nsym < 64 {
            return None;
        }
        let mut best: Option<(f64, f64, f64, f64, Vec<Complex32>)> = None;
        for j in 0..8 {
            let ph = self.sps * f64::from(j) / 8.0;
            let u: Vec<Complex32> = (0..nsym - 1)
                .map(|k| {
                    let t = k as f64 * self.sps + ph;
                    let i = t.floor() as usize;
                    let mu = (t - t.floor()) as f32;
                    let x0 = self.buf.get(i).copied().unwrap_or_default();
                    let x1 = self.buf.get(i + 1).copied().unwrap_or_default();
                    involution::power_one(x0 + (x1 - x0) * mu, m, Normalize::Magnitude)
                })
                .collect();
            let us: Samples = u.clone().into();
            let Some(l) = sa_dsp::measure::line(
                &us,
                (0, u.len()),
                br,
                (-0.5 * br, 0.5 * br),
                &sa_dsp::no_progress,
            )
            .ok()
            .flatten()
            .filter(|l| l.status.is_ok()) else {
                continue;
            };
            if best.as_ref().is_none_or(|b| l.snr_db > b.0) {
                let acc = dtft(&u, br, l.freq);
                best = Some((l.snr_db, l.freq, acc.arg(), ph, u));
            }
        }
        let (_, f, arg, ph, u) = best?;
        // Ambiguous without a dominant line (see `run_afc`: multipath, a framed modem). QAM
        // keeps the plain bin grid (task H changed PSK only).
        let guard = mf * AFC_CONFIRM_DRIFT * br;
        let band = (-0.5 * br, 0.5 * br);
        let peaks = !self.c.kind().is_qam();
        if !line_dominates_on(&u, br, f, band, 0.0, guard, AFC_DOMINANCE, peaks) {
            return None;
        }
        let mut df = f / mf;
        // P-12: the line is ambiguous by Br/M (the symbol-rate X^M aliases by Br); the cyclic
        // carrier check, when significant, chooses the alias and widens the bound to the
        // AFC's search.
        let bound = if let Some(fc) = cyc(self) {
            let step = br / mf;
            df += ((fc - df) / step).round() * step;
            AUTO_CARRIER_RANGE.min(AFC_RANGE.max(0.9 / mf))
        } else {
            AFC_RANGE
        };
        if df.abs() > bound * br {
            return None;
        }
        let mom = self.c.moment(m);
        let ref_arg = f64::from(mom.im).atan2(f64::from(mom.re));
        let omega = TAU * df / br;
        // Phase at sample `ph` → at the first strobe.
        let th = (arg - ref_arg) / mf + omega * (self.t_next - ph) / self.sps;
        Some((df, th))
    }

    #[inline]
    fn at(&self, t: f64) -> Complex32 {
        let i = t.floor();
        let mu = (t - i) as f32;
        let k = i as isize - self.base as isize;
        let get = |j: isize| {
            if j >= 0 && (j as usize) < self.buf.len() {
                self.buf[j as usize]
            } else {
                Complex32::new(0.0, 0.0)
            }
        };
        interp::eval(
            interp::farrow([get(k - 1), get(k), get(k + 1), get(k + 2)]),
            mu,
        )
    }

    fn rotor(&self, theta: f64) -> Complex32 {
        let (s, c) = (-theta).sin_cos();
        Complex32::new(c as f32, s as f32) * self.gain as f32
    }

    /// Exact phase tune: applied to the displayed symbols only (after the decisions and the
    /// loops), so it visibly rotates the plane.
    fn tune(&self) -> Complex32 {
        Complex32::from_polar(1.0, self.rot)
    }

    fn run(&mut self) {
        loop {
            if let Some(from) = self.afc_again {
                let need = (AFC_COARSE_SYMBOLS as f64 * self.sps) as usize;
                let have = (self.base + self.buf.len()).saturating_sub(from);
                if have < need && !self.flushing {
                    break;
                }
                // At the end of the pass a gap's check ([`Self::gap_afc`]) needs a full block:
                // on a short tail its line is noise's (a check 512 samples before the end
                // measured 0.0 Hz on a carrier 10 Hz off and put the loop there); without one
                // the carrier stays. Other re-measures run on what is left, as before (a
                // burst's measurement on a 390-symbol tail took its carrier, 18 Hz off).
                if self.afc_after_gap && have < need {
                    self.afc_again = None;
                    self.afc_recheck = false;
                    self.afc_after_gap = false;
                } else {
                    self.rerun_afc(from);
                }
            }
            let half = self.sps / 2.0;
            let reach = self.t_next + if self.offset() { half } else { 0.0 } + 3.0;
            // A NaN time also ends the loop (never expected: `step` keeps it finite).
            if !reach.is_finite() || reach >= (self.base + self.buf.len()) as f64 {
                break;
            }
            if self.eq.is_some() {
                self.step_eq();
            } else {
                self.step();
            }
            // Drop samples that are no longer needed.
            // The equalizer's trajectory reaches `Taps` symbols back.
            let span = self
                .eq
                .as_ref()
                .map_or(0.0, |e| (e.len() + 2) as f64 * self.sps);
            let keep_from = (self.t_prev.unwrap_or(self.t_next) - 3.0 - span).max(0.0) as usize;
            if keep_from > self.base + 8192 {
                let k = keep_from - self.base;
                self.buf.drain(..k);
                self.base = keep_from;
            }
        }
    }

    fn step(&mut self) {
        let sps = self.sps;
        let t = self.t_next;
        let (s, m, silent) = self.strobe(t);
        if !silent {
            self.watch_rise(s.norm_sqr());
        }
        let rot = self.rotor(self.theta);
        let mut z = s * rot;
        let mq = if self.offset() {
            let mq = self.at(t + sps / 2.0);
            let rq = self.rotor(self.theta + self.omega / 2.0);
            z = Complex32::new(z.re, (mq * rq).im);
            mq
        } else {
            Complex32::new(0.0, 0.0)
        };
        let pll = self.pll_on();
        // The displayed symbol stays as received (as in SA); the decisions, the loops and
        // the statistics see it without an M-PSK's residual carrier ([`ResidualMean`]).
        let shown = z;
        if pll && !self.c.kind().is_qam() && !silent {
            z = self.resid.clean(z);
        }
        let idx = self.c.decide(z);
        let a = self.c.point(idx);
        if pll && !self.c.kind().is_qam() && !silent {
            self.resid.decided(shown - a);
        }
        let e_c = if pll {
            let v = z * a.conj();
            v.im.atan2(v.re)
        } else {
            0.0
        };
        // Lock metrics: the "wrong" sample (half a symbol off) for the clock indicator.
        let zw = if self.offset() {
            let rq = self.rotor(self.theta - self.omega / 2.0);
            Complex32::new((m * rq).re, z.im)
        } else {
            m * self.rotor(self.theta - self.omega / 2.0)
        };
        self.lock_metrics(z, zw, a, e_c, silent, self.count);
        self.carrier_update(e_c);
        // AGC: constant modulus for PSK; decision-directed for QAM (the per-symbol power of
        // QAM varies with the data and would jitter the gain: ≈ −31 dB of MER at Medium).
        let e_g = if self.c.kind().is_qam() && pll {
            // Decision-directed plus a slow decision-free power anchor: the decision-directed
            // term alone has a false equilibrium at half amplitude (QAM-16's outer points fall
            // into the inner decision regions: e = 0.2 − 0.4k = 0 at k = ½), where a level
            // step or a loud preamble would leave it as a "QPSK".
            f64::from(a.norm_sqr() - (z * a.conj()).re)
                + QAM_AGC_ANCHOR * (1.0 - f64::from(z.norm_sqr()))
        } else {
            1.0 - f64::from(z.norm_sqr())
        };
        self.agc_update(e_g, f64::from(z.norm_sqr()), silent);
        let (e_t, v) = self.clock_update((s, m, mq), rot, silent);
        if self.count >= self.stats_from {
            self.period_sum.0 += v;
            self.period_sum.1 += 1;
        }
        // Trajectory between the previous strobe and this one.
        if self.symbols.len() < self.p.trajectory_symbols && self.symbols.len() < self.p.max_symbols
        {
            let tp = self.t_prev.unwrap_or(t - sps);
            for j in 0..TRAJ_PTS {
                let tt = tp + (t - tp) * j as f64 / TRAJ_PTS as f64;
                self.trajectory.push(self.at(tt) * rot * self.tune());
            }
        }
        if let Some(h) = &mut self.halves
            && self.count < self.halves_limit
        {
            h.push(m);
            h.push(s);
        }
        if self.symbols.len() < self.p.max_symbols {
            self.symbols.push(Symbol {
                z: shown * self.tune(),
                index: idx as u8,
                phase_err: e_c,
                timing_err: e_t as f32,
                freq_hz: self.tracked().carrier_hz as f32,
            });
        }
        self.advance(t, s, mq, v);
    }

    /// The strobe and the half-symbol sample before it at `t` (non-finite values as 0),
    /// whether they are digital silence; counts the active symbols and sets the initial AGC.
    fn strobe(&mut self, t: f64) -> (Complex32, Complex32, bool) {
        let sps = self.sps;
        let finite = |v: Complex32| {
            if v.is_finite() {
                v
            } else {
                Complex32::new(0.0, 0.0)
            }
        };
        let s = finite(self.at(t));
        let m = finite(self.at(t - sps / 2.0));
        // Digital silence (a zero tail, an all-zero file): nothing to regulate or measure.
        // The AGC and its power watchdog would otherwise raise the gain without bound
        // (1 − |z|² = 1 every symbol), the timing error became 0·∞ = NaN and the strobe time
        // NaN, so the loop never reached the end of the input (hang on DCF77 signal234_f.wav).
        // Silent symbols are output but do not feed the loops, the lock metrics or the
        // statistics.
        let silent = !(s.norm_sqr() > SILENCE_POWER || m.norm_sqr() > SILENCE_POWER);
        if !silent {
            self.active += 1;
        }
        if !self.gain_init && !silent {
            // Initial AGC from the samples around the first strobe.
            let lo = (t - 2.0 * sps).max(self.base as f64) as usize - self.base;
            let hi = ((t + 2.0 * sps) as usize - self.base).min(self.buf.len());
            let p = self.buf[lo..hi]
                .iter()
                .map(|v| f64::from(v.norm_sqr()))
                .sum::<f64>()
                / (hi - lo).max(1) as f64;
            self.gain = if p > 0.0 { 1.0 / p.sqrt() } else { 1.0 };
            self.gain_init = true;
        }
        (s, m, silent)
    }

    /// Lock metrics and statistics of output symbol `n` (`z` derotated, `zw` the "wrong"
    /// sample half a symbol off, `a` the decision, `e_c` the carrier phase error).
    fn lock_metrics(
        &mut self,
        z: Complex32,
        zw: Complex32,
        a: Complex32,
        e_c: f32,
        silent: bool,
        n: usize,
    ) {
        let pll = self.pll_on();
        let ew = (zw - self.c.point(self.c.decide(zw))).norm_sqr();
        let es = (z - a).norm_sqr();
        if !silent {
            let r2 = f64::from(z.norm_sqr());
            self.snr_mom.0.add(r2);
            self.snr_mom.1.add(r2 * r2);
            self.err_s.add(f64::from(es));
            self.err_w.add(f64::from(ew));
            let mu = Complex32::new(self.ac_mean.0.v as f32, self.ac_mean.1.v as f32);
            self.ac_mean.0.add(f64::from(z.re));
            self.ac_mean.1.add(f64::from(z.im));
            self.ac_s.add(f64::from((z - mu).norm_sqr()));
            if pll {
                let sym = f64::from(self.c.symmetry());
                self.lock_c.add((sym * f64::from(e_c)).cos());
            }
            if n >= self.stats_from {
                let r2 = f64::from(z.norm_sqr());
                self.moments.0 += r2;
                self.moments.1 += r2 * r2;
                self.moments.2 += 1;
            }
            if n >= self.stats_from && pll {
                self.sums.0 += f64::from(es);
                self.sums.1 += f64::from(a.norm_sqr());
                self.sums.2 += 1;
                if es < self.near_r2 {
                    self.near += 1;
                }
            }
        }
    }

    /// Carrier loop.
    fn carrier_update(&mut self, e_c: f32) {
        if self.pll_on() {
            let e = f64::from(e_c);
            self.theta += self.omega + self.kc.0 * e;
            let ki = self.carrier_ki();
            self.omega += ki * e;
            let br = self.p.br;
            let w0 = self.afc_offset.map_or(0.0, |df| TAU * df / br);
            // The carrier range in loop units (ω is the phase advance per tracked symbol
            // 1/Br_t, as in `tracked`).
            let br_t = br / (1.0 + self.integ);
            let wmax = TAU * self.p.carrier_range_hz() / br_t;
            if self.lock_c.v.len() >= LOCK_WINDOW {
                let base = self.lock_base;
                let lock = (self.lock_c.mean() - base) / (1.0 - base).max(1e-6);
                if lock > CARRIER_LOCK_THRESHOLD {
                    self.locked_once = true;
                    // #27: from the first lock the Hz cap of Fast / Hard blends in.
                    if self.cap_from.is_none() {
                        self.cap_from = Some(self.count);
                    }
                    self.recheck_at = PLL_UNLOCKED_HOLD;
                    self.recheck_gap = PLL_UNLOCKED_HOLD;
                    // The level the fade guard took as a gap's is the signal's.
                    self.eq_fade.clear_quiet();
                }
                if lock < PLL_UNLOCKED_BELOW {
                    self.unlocked_run += 1;
                } else {
                    self.unlocked_run = 0;
                }
                // P-12 follow-up: a PSK carrier clearly unlocked for a long stretch is measured
                // again by the AFC ([`Self::recheck_afc`]), at growing intervals.
                if self.p.afc
                    && !self.c.kind().is_qam()
                    && self.afc_again.is_none()
                    && self.unlocked_run >= self.recheck_at
                {
                    self.recheck_gap = (2 * self.recheck_gap).min(AFC_RECHECK_MAX);
                    self.recheck_at = self.unlocked_run + self.recheck_gap;
                    self.afc_recheck = true;
                    self.afc_again = Some(self.t_next.max(0.0) as usize);
                    self.afc_after_gap = false;
                }
                // #27: a PSK loop that was locked and then stays clearly unlocked for a long
                // stretch leaks back towards the AFC's carrier (with the AFC on; never during
                // an acquisition, which it would fight). With a known carrier (an entered
                // range) a Hz-capped Fast / Hard has no wide acquisition: before the first
                // lock it leaks only outside half the range (a pull-in within it is free, a
                // walk towards the edge is resisted).
                let leak_ok = self.locked_once
                    || (self.carrier_known()
                        && self.hz_capped()
                        && (self.omega - w0).abs() > 0.5 * wmax);
                if self.p.afc
                    && !self.c.kind().is_qam()
                    && leak_ok
                    && self.unlocked_run >= PLL_UNLOCKED_HOLD
                {
                    self.omega -= PLL_UNLOCKED_LEAK * ki * (self.omega - w0);
                }
            }
            // #27: never beyond the carrier range around the entered carrier.
            self.omega = self.omega.clamp(-wmax, wmax);
            if self.theta.abs() > 1e6 {
                self.theta = self.theta.rem_euclid(TAU);
            }
        }
    }

    /// AGC step with error `e_g`; `power` is the symbol power the watchdog watches.
    fn agc_update(&mut self, e_g: f64, power: f64, silent: bool) {
        if !silent {
            let g = 1.0 + self.agc_step * e_g;
            self.gain *= g.clamp(0.5, 2.0);
            // Power watchdog: a level step (or a loud preamble that set the initial gain)
            // leaves the mean power far from 1; re-normalize the gain from power at once
            // instead of waiting for the slow loop.
            self.power.add(power);
            self.power_n += 1;
            if self.power_n >= POWER_WATCH_SYMBOLS
                && !(POWER_WATCH_LOW..=POWER_WATCH_HIGH).contains(&self.power.v)
            {
                self.gain /= self.power.v.max(1e-12).sqrt();
                self.power = Ema::new(POWER_WATCH_SYMBOLS as f64);
                self.power_n = 0;
            }
            if !self.gain.is_finite() || self.gain <= 0.0 {
                self.gain = 1.0;
            }
            self.gain = self.gain.clamp(1.0 / MAX_GAIN, MAX_GAIN);
        }
    }

    /// Clock loop on the strobe `s`, the half-symbol sample `m` before it and (OQPSK) `mq`
    /// after it; `rot` the rotor of the strobe. Returns `(timing error, period correction)`.
    fn clock_update(
        &mut self,
        (s, m, mq): (Complex32, Complex32, Complex32),
        rot: Complex32,
        silent: bool,
    ) -> (f64, f64) {
        let mut e_t = 0.0f64;
        let mut v = 0.0;
        if self.p.clock_recovery && self.prev_ok {
            let g2 = self.gain * self.gain;
            e_t = if self.offset() {
                let sd = s * rot;
                let md = m * self.rotor(self.theta - self.omega / 2.0);
                let pd = self.prev_s * rot;
                let qd = mq * self.rotor(self.theta + self.omega / 2.0);
                let pq = self.prev_mq * self.rotor(self.theta - self.omega / 2.0);
                f64::from((pd.re - sd.re) * md.re + (pq.im - qd.im) * sd.im)
            } else {
                f64::from(((self.prev_s - s) * m.conj()).re) * g2
            };
            // Carrier-dominated (low-index PSK): only the modulation component carries the
            // timing, so the detector's slope is its power share — restore the loop gain.
            if let Some(share) = self.modulation_share()
                && self.count >= AC_WARMUP_SYMBOLS
                && share >= MIN_AC_SHARE
            {
                e_t /= share.max(1.0 / MAX_AC_GAIN);
            }
            e_t = if e_t.is_finite() && !silent {
                e_t.clamp(-4.0, 4.0)
            } else {
                0.0
            };
            self.integ += self.kt.1 * e_t;
            self.integ = self.integ.clamp(-0.05, 0.05);
            v = (self.kt.0 * e_t + self.integ).clamp(-0.25, 0.25);
            self.average_period(v);
        }
        (e_t, v)
    }

    /// Symbols since the clock's last restart, less its acquisition ([`CLOCK_ACQ_TAUS`]
    /// design integral time constants of the entered speed), and that time constant.
    fn clock_age(&self) -> (f64, f64) {
        let (kp0, ki0) = clock_gains(self.p.pll);
        let tau0 = kp0 / ki0;
        let n = self.count.saturating_sub(self.clock_from) as f64;
        (n - CLOCK_ACQ_TAUS * tau0, tau0)
    }

    /// Update the tracked `BR` (P-11, P-13) with the applied period correction `v`
    /// (proportional + integral): after the clock's acquisition a running mean of `v`, i.e.
    /// of the strobe period itself, starting from the integrator.
    /// Its time constant grows as [`CLOCK_TAU_GROWTH`] × the symbols since that start, from
    /// the loop's design integral time constant up to [`PllSpeed::clock_track_tau`].
    ///
    /// On HF multipath the channel's delay moves the best timing by symbols within a
    /// second. The loop must follow it (a loop narrowed as a whole lost 1.4 dB of MER on
    /// STANAG 4285; narrowing only Slow's integral gain without the equalizer raised its MER
    /// there but slipped for good on rate changes and some fading channels, so the loop
    /// gains are those of 0.14.0), but its integrator takes the motion for a symbol-rate
    /// change: shown as the BR it wandered ±1…2.5 Hz at Medium on that record (±0.7…1 /
    /// ±2…5 / ±4…28 Hz at Slow / Fast / Hard, SA ±0.1 Hz). The mean strobe period over
    /// tens of seconds holds still: from 10 s on ±0.08…0.15 Hz at Slow, ±0.10…0.12 Hz at
    /// Medium with and without the equalizer, ±0.17…0.19 / ±0.31 Hz at Fast / Hard with the
    /// equalizer (without it their loops slip on a MER of 3…7 dB and the mean moves by up to
    /// ±0.6 / ±10 Hz).
    fn average_period(&mut self, v: f64) {
        let (n, tau0) = self.clock_age();
        if n < 0.0 {
            return;
        }
        let tau = (CLOCK_TAU_GROWTH * n).clamp(tau0, self.p.pll.clock_track_tau());
        let m = self.period_avg.get_or_insert(self.integ);
        *m += (v - *m) / tau;
    }

    /// The clock's relative period correction shown as the tracked `BR`: the integrator
    /// during the acquisition, then the running mean of [`Self::average_period`].
    fn clock_estimate(&self) -> f64 {
        self.period_avg.unwrap_or(self.integ)
    }

    /// Start the clock's acquisition over (a reset, an equalizer restart, a burst after
    /// noise).
    fn restart_clock(&mut self) {
        self.clock_from = self.count;
        self.period_avg = None;
    }

    /// After a strobe: count it, shift the loop gears, record the tracked values and move
    /// to the next strobe (period correction `v`).
    fn advance(&mut self, t: f64, s: Complex32, mq: Complex32, v: f64) {
        let sps = self.sps;
        self.count += 1;
        if self.count <= self.fast_until && self.count >= self.fast_until / 2 {
            self.gear();
        }
        // #27: an acquisition with the uncapped loop that has not locked within the window
        // is given up: back to the carrier it started from (the AFC's or the entered one),
        // the Hz cap and, from now on, the leak (the wide loop on wrong decisions would
        // otherwise walk to the edge of the carrier range and stay there).
        if self.cap_from.is_none()
            && self.count == self.acq_from + PLL_ACQ_WINDOW
            && self.pll_on()
            && !self.carrier_known()
            && self.hz_capped()
        {
            self.omega = self.afc_offset.map_or(0.0, |df| TAU * df / self.p.br);
            self.locked_once = true;
            self.cap_from = Some(self.count);
        }
        // #27: the Hz cap blending in after the first lock.
        if let Some(k0) = self.cap_from
            && self.count <= k0 + PLL_CAP_BLEND + 1
            && self.cap_binds()
        {
            self.carrier_gains();
        }
        if self.count.is_multiple_of(TRACK_EVERY) && self.count <= self.p.max_symbols {
            self.track.push(self.tracked());
        }
        self.prev_s = s;
        self.prev_mq = mq;
        self.prev_ok = true;
        self.t_prev = Some(t);
        // Always advance (v is within ±0.25; a non-finite step falls back to one symbol).
        let next = t + sps * (1.0 + v);
        self.t_next = if next.is_finite() && next > t {
            next
        } else {
            t + sps
        };
    }

    /// One strobe with the equalizer on ([`equalizer`]): the gain-normalized strobe enters
    /// the delay line, the symbol `D` strobes back leaves it equalized ([`Self::eq_emit`]);
    /// the AGC normalizes the input power, the clock loop runs on the raw strobes as without
    /// the equalizer.
    fn step_eq(&mut self) {
        let t = self.t_next;
        let (s, m, silent) = self.strobe(t);
        let g = self.gain;
        let c64 = |v: Complex32| C64::new(f64::from(v.re) * g, f64::from(v.im) * g);
        let (mut x, mut xm) = (c64(s), c64(m));
        let mut removed = C64::new(0.0, 0.0);
        // An M-PSK's residual carrier ([`ResidualMean`]) is removed from the equalizer's
        // input, derotated by the loop's current phase (the delay line's constant lag adds a
        // constant phase only): the CMA and the LMS then see the PSK alone, so their taps do
        // not shape the carrier.
        if self.pll_on() && !self.c.kind().is_qam() && !silent {
            let r = C64::from_polar(1.0, -self.theta);
            let v = x * r;
            self.resid.clean(Complex32::new(v.re as f32, v.im as f32));
            if let Some(mu) = self.resid.offset() {
                let mu = C64::new(f64::from(mu.re), f64::from(mu.im));
                removed = mu / r;
                x -= removed;
                xm -= mu / C64::from_polar(1.0, -(self.theta - self.omega / 2.0));
            }
        }
        // Fade guard on the raw strobe power: the AGC watchdog is restarted at both edges of
        // a fade, so the strobes of the fade's edges do not set the gain. A fade or an
        // impulse freezes the AGC and holds the taps.
        if !silent && self.eq_fade.update(f64::from(s.norm_sqr())) {
            self.eq_fade_edge();
        }
        if !silent {
            self.gap_ended();
        }
        let faded = !silent && (self.eq_fade.fading() || self.eq_fade.spike());
        if let Some(g) = self.eq.as_ref().map(|e| e.generation())
            && g != self.eq_gen.0
        {
            self.eq_gen = (g, self.count);
            // New taps: a new gain from the equalizer's input to its output.
            self.resid_gain = Default::default();
        }
        let Some(eq) = self.eq.as_mut() else {
            // Not reached (dispatched only with the equalizer on): move on.
            return self.advance(t, s, Complex32::new(0.0, 0.0), 0.0);
        };
        eq.push(equalizer::EqTap {
            x,
            xm,
            silent,
            t,
            e_t: 0.0,
            real: true,
            faded,
            resid: removed,
        });
        let d = eq.delay();
        if eq.entry(d).is_some_and(|e| e.real) {
            self.eq_emit(true);
        }
        // Input power AGC, slowed down: the per-symbol power of QAM (and of ISI) varies with
        // the data and would jitter the gain; the equalizer owns the output gain.
        // Frozen during a fade (the gain stays the burst's).
        let p = x.norm_sqr();
        self.agc_update(equalizer::EQ_AGC_SLOW * (1.0 - p), p, silent || faded);
        let rot = self.rotor(self.theta);
        let mq = Complex32::new(0.0, 0.0);
        let (e_t, v) = self.clock_update((s, m, mq), rot, silent);
        if let Some(e) = self.eq.as_mut().and_then(|e| e.newest_mut()) {
            e.e_t = e_t as f32;
        }
        if self.count >= self.stats_from {
            self.period_sum.0 += v;
            self.period_sum.1 += 1;
        }
        if let Some(h) = &mut self.halves
            && self.count < self.halves_limit
        {
            h.push(m);
            h.push(s);
        }
        self.advance(t, s, mq, v);
    }

    /// An edge of the fade guard (a fade began or ended, a new level): restart the AGC
    /// watchdog; on a new level the input gain follows it at once.
    fn eq_fade_edge(&mut self) {
        self.power = Ema::new(POWER_WATCH_SYMBOLS as f64);
        self.power_n = 0;
        if let Some((lvl, ratio, noise)) = self.eq_fade.take_rescale()
            && lvl.is_finite()
            && lvl > 0.0
        {
            // The input AGC brings the strobe power to 1.
            let old = self.gain;
            self.gain = (1.0 / lvl.sqrt()).clamp(1.0 / MAX_GAIN, MAX_GAIN);
            let Some(eq) = self.eq.as_mut() else {
                return;
            };
            if old > 0.0 && old.is_finite() {
                eq.scale_line(self.gain / old);
                // The delay lines kept for the probe training follow the new gain too.
                if let Some(t) = self.eq_probe.as_mut() {
                    t.scale_lines(self.gain / old);
                }
            }
            if noise {
                // A long fade of noise taken as the level: keep the last burst's taps.
                eq.save();
            } else if ratio >= equalizer::EQ_RESTART_RISE {
                // A burst after noise: back to the taps kept over a long fade of noise, or
                // (a noise lead-in, still blind) start over at the centre spike. The carrier
                // and clock loops wandered on the noise: back to the AFC's carrier offset
                // (the entered carrier without an AFC; with it the AFC runs again on the
                // burst) and the entered symbol rate.
                let restored = eq.restore();
                if restored || eq.mode() == EqMode::Cma {
                    if !restored {
                        eq.reset();
                    }
                    self.eq_settle = equalizer::EQ_WARMUP + eq.len();
                    // P-12 follow-up: a carrier loop that stayed locked through the drop
                    // keeps its carrier and clock.
                    if self.held_lock() {
                        return;
                    }
                    self.omega = self.afc_offset.map_or(0.0, |df| TAU * df / self.p.br);
                    self.integ = 0.0;
                    self.reopen_acquisition();
                    // Task H: the AFC's line (maybe of the noise) no longer makes the carrier
                    // known; the new acquisition gets the wide loop and the full gain.
                    if std::mem::take(&mut self.afc_line) {
                        self.carrier_gains();
                    }
                    // With the AFC on: measure the carrier again on the burst (the first AFC
                    // may have measured the noise ahead of it).
                    if self.p.afc && self.pll_on() {
                        self.afc_again = Some(self.t_next.max(0.0) as usize);
                        self.afc_recheck = false;
                        self.afc_after_gap = false;
                    }
                } else if !self.held_lock() {
                    // LMS taps kept going through the noise: the loops keep their state,
                    // but the tracked BR's mean of the noise's strobe periods starts over.
                    self.restart_clock();
                }
            }
        }
    }

    /// Output the symbol at the equalizer's centre tap: derotate, decide, run the carrier
    /// loop and the lock metrics, adapt the taps (`adapt`; not for the end-of-pass padding),
    /// store the symbol, its equalized trajectory and the tap snapshots.
    fn eq_emit(&mut self, adapt: bool) {
        let Some(eq) = self.eq.as_ref() else {
            return;
        };
        let sps = self.sps;
        let d = eq.delay();
        let Some(c) = eq.entry(d).copied() else {
            return;
        };
        let t_prev = eq.entry(d + 1).filter(|e| e.real).map(|e| e.t);
        let (y, yw) = eq.output();
        // Stored / drawn outputs while a held strobe is in the line, or settling after a
        // restart: limited.
        let settling = self.eq_settle > 0;
        self.eq_settle = self.eq_settle.saturating_sub(1);
        let held_limit = (eq.held() || settling).then(|| {
            equalizer::EQ_OUT_CLAMP * self.c.points().iter().map(|p| p.norm()).fold(0.0, f32::max)
        });
        // The input at the main tap (the before fit): the centre, unless the CMA settled on
        // another delay.
        let main = eq.entry(eq.main_tap()).copied().unwrap_or(c);
        let u = main.x;
        let to32 = |v: C64| Complex32::new(v.re as f32, v.im as f32);
        let rot = C64::from_polar(1.0, -self.theta);
        let z = to32(y * rot);
        let zw = to32(yw * C64::from_polar(1.0, -(self.theta - self.omega / 2.0)));
        let idx = self.c.decide(z);
        let a = self.c.point(idx);
        // As received (shown as in SA, and the decision error of [`ResidualMean`]): with an
        // M-PSK's residual carrier removed from the equalizer's input ([`Self::step_eq`]),
        // the output plus the removed carrier at the main tap, scaled and turned by the gain
        // the equalizer gives the data (so the carrier keeps its share of the received
        // power). Not the taps applied to the record's strobes: taps that adapted before the
        // removal turned on notch the carrier and relearn it only slowly (8-PSK with 10 % at
        // Hard: 2…7 % shown over the first 4000 symbols).
        let v = u * rot;
        if !c.silent && v.re.is_finite() && v.im.is_finite() {
            let g = &mut self.resid_gain;
            g.2 = g.2.saturating_add(1);
            let k = 1.0 / (g.2 as f64).min(RESIDUAL_SYMBOLS);
            let a64 = C64::new(f64::from(a.re), f64::from(a.im));
            g.0 += (a64 * v.conj() - g.0) * k;
            g.1 += (v.norm_sqr() - g.1) * k;
        }
        let shown = match self.resid.offset() {
            Some(_) if self.resid_gain.1 > 0.0 => {
                let gain = self.resid_gain.0 / self.resid_gain.1;
                z + to32(gain * main.resid * rot)
            }
            _ => z,
        };
        if !self.c.kind().is_qam() && !c.silent {
            self.resid.decided(shown - a);
        }
        let e_c = {
            let v = z * a.conj();
            v.im.atan2(v.re)
        };
        let n = self.eq_out;
        // A fade that still carries a usable signal is a lasting level drop: follow it.
        if c.faded && !c.silent {
            let need = (eq.mer_db() - equalizer::EQ_FADE_FOLLOW_DB).max(eq.switch_db());
            if self.eq_fade.observe(z, &self.c, need) {
                self.eq_fade_edge();
            }
        }
        self.lock_metrics(z, zw, a, e_c, c.silent, n);
        self.carrier_update(e_c);
        if n >= self.stats_from && !c.silent {
            self.eq_fit.add(a, u * rot, z);
        }
        let stored = self.symbols.len();
        // The snapshot holds the taps that made this symbol.
        if stored < self.p.max_symbols && stored.is_multiple_of(self.eq_every) {
            self.eq_snapshot(stored);
        }
        if let Some(eq) = self.eq.as_mut()
            && adapt
            && !c.silent
        {
            let was = eq.mode();
            if eq.adapt(y, rot, a) {
                self.eq_last_reset = Some(stored);
            } else if was == EqMode::Cma && eq.mode() == EqMode::Lms && self.eq_lms_from.is_none() {
                self.eq_lms_from = Some(stored);
            }
        }
        // Probe training (P-57…P-60): search this output, train on a probe found.
        if let (Some(eq), Some(tr)) = (self.eq.as_mut(), self.eq_probe.as_mut()) {
            let ok = adapt && c.real && !c.silent && eq.can_adapt();
            let (was, resets) = (eq.mode(), eq.resets());
            tr.push(eq, y * rot, rot, ok, n);
            if eq.resets() > resets {
                self.eq_last_reset = Some(stored);
            } else if was == EqMode::Cma && eq.mode() == EqMode::Lms && self.eq_lms_from.is_none() {
                self.eq_lms_from = Some(stored);
            }
        }
        if stored < self.p.trajectory_symbols && stored < self.p.max_symbols {
            // The equalized matched-filter output between the previous strobe and this one:
            // y(τ) = Σ_i w_i·g·x(τ + (D − i)·T).
            let tp = t_prev.unwrap_or(c.t - sps);
            let g = self.gain;
            let w: Vec<(usize, C64)> = {
                let eq = self.eq.as_ref().map_or(&[][..], |e| e.taps64());
                let wmax = eq.iter().map(|w| w.norm_sqr()).fold(0.0, f64::max);
                eq.iter()
                    .copied()
                    .enumerate()
                    .filter(|(_, w)| w.norm_sqr() >= 1e-4 * wmax)
                    .collect()
            };
            let tune = self.tune();
            let lim = held_limit;
            for j in 0..TRAJ_PTS {
                let tt = tp + (c.t - tp) * j as f64 / TRAJ_PTS as f64;
                let mut v = C64::new(0.0, 0.0);
                for &(i, wi) in &w {
                    let x = self.at(tt + (d as f64 - i as f64) * sps);
                    v += wi * C64::new(f64::from(x.re), f64::from(x.im));
                }
                self.trajectory.push(limit(to32(v * rot * g), lim) * tune);
            }
        }
        if stored < self.p.max_symbols {
            self.symbols.push(Symbol {
                z: limit(shown, held_limit) * self.tune(),
                index: idx as u8,
                phase_err: e_c,
                timing_err: c.e_t,
                freq_hz: self.tracked().carrier_hz as f32,
            });
        }
        self.eq_out += 1;
    }

    /// Record the taps at stored symbol `n`; beyond [`equalizer::EQ_MAX_SNAPSHOTS`] every
    /// other snapshot is dropped and the interval doubles.
    fn eq_snapshot(&mut self, n: usize) {
        let Some(eq) = self.eq.as_ref() else {
            return;
        };
        self.eq_snaps.push(EqSnapshot {
            symbol: n,
            mode: eq.mode(),
            taps: eq.taps(),
            mer_db: eq.mer_db(),
        });
        if self.eq_snaps.len() > equalizer::EQ_MAX_SNAPSHOTS {
            self.eq_every *= 2;
            let every = self.eq_every;
            self.eq_snaps.retain(|s| s.symbol.is_multiple_of(every));
        }
    }

    /// End of a pass: the last `D` symbols are still in the equalizer's delay line; shift
    /// them out with zeros (no adaptation, no clock loop).
    fn eq_flush(&mut self) {
        let Some(eq) = self.eq.as_ref() else {
            return;
        };
        let d = eq.delay();
        let t0 = eq.entry(0).filter(|e| e.real).map_or(self.t_next, |e| e.t);
        for k in 1..=d {
            let Some(eq) = self.eq.as_mut() else {
                return;
            };
            eq.push(equalizer::EqTap {
                t: t0 + k as f64 * self.sps,
                ..equalizer::EqTap::default()
            });
            if eq.entry(d).is_some_and(|e| e.real) {
                self.eq_emit(false);
            }
        }
        if let Some(eq) = self.eq.as_mut() {
            eq.clear();
        }
    }

    /// What the equalizer did (`None` when it was off).
    pub fn eq_report(&self) -> Option<EqReport> {
        let eq = self.eq.as_ref()?;
        let (mer_before_db, mer_after_db) = self.eq_fit.mer_db();
        let mut snapshots = self.eq_snaps.clone();
        let n = self.symbols.len();
        if snapshots.last().is_none_or(|s| s.symbol < n) {
            snapshots.push(EqSnapshot {
                symbol: n,
                mode: eq.mode(),
                taps: eq.taps(),
                mer_db: eq.mer_db(),
            });
        }
        Some(EqReport {
            params: self.p.eq,
            taps: eq.taps(),
            mode: eq.mode(),
            lms_from: self.eq_lms_from,
            resets: eq.resets(),
            last_reset: self.eq_last_reset,
            mer_before_db,
            mer_after_db,
            snapshots,
            probe: self.eq_probe.as_ref().map(|t| t.report()),
        })
    }

    /// Share of the strobes' power in the modulation component, if the signal is
    /// carrier-dominated ([`CARRIER_DOMINANT`]).
    fn modulation_share(&self) -> Option<f64> {
        let mean_p = self.ac_mean.0.v.powi(2) + self.ac_mean.1.v.powi(2);
        let total = mean_p + self.ac_s.v;
        (self.ac_s.v > 0.0 && mean_p > CARRIER_DOMINANT * total).then_some(self.ac_s.v / total)
    }

    /// Statistics of the symbols after `stats_from`.
    pub fn stats(&self) -> DemodStats {
        let (e, r, n) = self.sums;
        let mer = if n > 0 && e > 0.0 {
            10.0 * (r / e).log10()
        } else if n > 0 {
            f64::INFINITY
        } else {
            f64::NAN
        };
        let evm = if n > 0 && r > 0.0 {
            100.0 * (e / r).sqrt()
        } else {
            f64::NAN
        };
        let (base_c, base_mer) = noise_baseline(&self.c);
        let lock = if self.active > 0 {
            (self.lock_c.mean() - base_c) / (1.0 - base_c).max(1e-6)
        } else {
            0.0
        };
        // M2M4 S/N (no decisions): S = √((2·M2² − M4)/(2 − k_a)), N = M2 − S.
        // Significance of S (`m2m4_significant`): on noise (2·M2² − M4)/M2² scatters around 0
        // with σ = 2/√n; within M2M4_SIGNIFICANCE·σ it is no evidence of a constellation.
        let (m2m4, m2m4_significant) = if self.moments.2 > 0 {
            let n = self.moments.2 as f64;
            let (m2, m4) = (self.moments.0 / n, self.moments.1 / n);
            let ka = self.c.cma_radius();
            let excess = 2.0 * m2 * m2 - m4;
            let s = (excess.max(0.0) / (2.0 - ka).max(0.05)).sqrt();
            let nn = (m2 - s).max(1e-12 * m2.max(1e-30));
            let significant = m2m4_significant(m2, m4, self.moments.2);
            (
                (10.0 * (s.max(1e-12 * m2) / nn).log10()).max(M2M4_FLOOR_DB),
                significant,
            )
        } else {
            (f64::NAN, false)
        };
        let clock_db = if self.active == 0 {
            f64::NEG_INFINITY
        } else if self.err_s.v > 0.0 {
            10.0 * (self.err_w.v / self.err_s.v).log10()
        } else {
            f64::INFINITY
        };
        let clock_locked = clock_db > CLOCK_LOCK_THRESHOLD_DB;
        // The carrier lamp also needs the clock: with the timing lost the decision-directed
        // metric can stay above its threshold while few symbols are right (QAM-64, strong
        // Doppler with a large carrier error).
        let cluster = if n > 0 {
            self.near as f64 / n as f64
        } else {
            f64::NAN
        };
        // QAM also needs resolved clusters: the S-fold phase metric of a dense constellation
        // stays high (≈ 0.7) and the decision-directed MER above the noise baseline on a ring
        // that a rotating carrier or frequency-selective fading has smeared over the decision
        // cells (P-25, an HF QAM-32 burst with multipath read "locked" at MER 15.4 dB).
        let resolved = !self.c.kind().is_qam() || cluster >= cluster_lock_threshold(self.c.kind());
        let carrier_locked = self.pll_on()
            && clock_locked
            && lock > CARRIER_LOCK_THRESHOLD
            && mer >= base_mer + LOCK_MER_MARGIN_DB
            && resolved;
        // Without lock the decision-directed MER is biased up by the geometry (QAM-64 on noise
        // reads ≈ 11.6 dB): report the smaller of it and the decision-free M2M4 estimate.
        // Without lock and without a significant decision-free signal power (or at its floor)
        // the strobes are indistinguishable from noise: flagged `mer_floor`, never a
        // measurement.
        let mer_dd = mer;
        let unlocked_noise = !carrier_locked
            && mer.is_finite()
            && !m2m4.is_nan()
            && (!m2m4_significant || m2m4 <= M2M4_FLOOR_DB);
        let (mer, evm, mer_floor) =
            if carrier_locked || !mer.is_finite() || m2m4.is_nan() || m2m4 >= mer {
                (mer, evm, unlocked_noise)
            } else {
                // EVM consistent with the reported MER.
                (m2m4, 100.0 * 10f64.powf(-m2m4 / 20.0), unlocked_noise)
            };
        let vbar = if self.period_sum.1 > 0 {
            self.period_sum.0 / self.period_sum.1 as f64
        } else {
            0.0
        };
        let final_br = self.p.br / (1.0 + vbar);
        let tracked_br = self.period_avg.map_or(final_br, |m| self.p.br / (1.0 + m));
        DemodStats {
            symbols: self.count,
            mer_db: mer,
            evm_pct: evm,
            snr_db: mer,
            mer_dd_db: mer_dd,
            mer_floor,
            carrier_lock: if self.pll_on() { lock } else { f64::NAN },
            carrier_locked,
            clock_lock_db: clock_db,
            clock_locked,
            // ω is the phase advance per strobe interval 1/Br_t.
            final_carrier_hz: self.carrier0 + self.omega * final_br / TAU,
            final_br,
            tracked_br,
            afc_offset_hz: self.afc_offset,
            cluster,
            residual_carrier_share: self.resid.share_on,
        }
    }

    /// Samples per symbol.
    pub fn sps(&self) -> f64 {
        self.sps
    }
}

/// Summary of a demodulation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct DemodStats {
    /// Symbols demodulated (all passes).
    pub symbols: usize,
    /// Modulation error ratio, dB (after the first quarter of the symbols). Without carrier
    /// lock the smaller of the decision-directed value and the decision-free M2M4 estimate.
    /// With a residual carrier removed ([`Self::residual_carrier_share`]), on the symbols
    /// without it.
    pub mer_db: f64,
    /// RMS EVM, % of the RMS constellation.
    pub evm_pct: f64,
    /// S/N estimate (P-20), dB: the MER (Es/N0 at the matched-filter output).
    pub snr_db: f64,
    /// The decision-directed MER, dB (biased up by the constellation geometry without lock).
    pub mer_dd_db: f64,
    /// `mer_db` is not a measurement: without carrier lock the decision-free M2M4 estimate
    /// found no signal power significantly above noise ([`M2M4_SIGNIFICANCE`]) or sits at
    /// [`M2M4_FLOOR_DB`] (the strobes look like noise — wrong Fc / Br / band, or not this
    /// modulation). Report "no constellation" rather than the value.
    pub mer_floor: bool,
    /// Carrier lock metric `E[cos(S·φ_err)]` (S the symmetry, last 256 symbols) referenced
    /// to its value on noise for this constellation: `(m − m_noise)/(1 − m_noise)`
    /// (1 = locked, ≈ 0 = noise or rotating).
    pub carrier_lock: f64,
    /// Carrier locked: `carrier_lock > 0.4`, the MER at least 3 dB above its noise baseline
    /// ([`noise_baseline`]), the clock locked, for QAM resolved clusters
    /// (`cluster ≥` [`cluster_lock_threshold`]: 0.4, QAM-64 0.3).
    pub carrier_locked: bool,
    /// Clock lock metric: error of the half-symbol-shifted samples over the error at the
    /// strobes, dB.
    pub clock_lock_db: f64,
    /// Clock locked (`clock_lock_db > 2 dB`).
    pub clock_locked: bool,
    /// Final carrier estimate, Hz.
    pub final_carrier_hz: f64,
    /// Br estimate from the clock loop, Bd: the mean strobe rate of the whole run (the
    /// acquisition included; the time mapping and the ISD use it).
    pub final_br: f64,
    /// The tracked BR left in the field after the run (P-11, P-13), Bd: the running mean of
    /// the strobe period after the clock's acquisition (`SymbolSync::average_period`), the
    /// same value the tracked BR showed last; [`Self::final_br`] when the run ended within
    /// the acquisition.
    pub tracked_br: f64,
    /// Carrier offset found by the AFC, Hz.
    pub afc_offset_hz: Option<f64>,
    /// Cluster test (P-25): share of the symbols (after the first quarter) within a quarter
    /// of the minimum point distance of their decided point. Resolved clusters read ≈ 0.6…0.9
    /// at the lock operating points; points spread evenly over the decision cells (a ring
    /// smeared by a rotating carrier or by frequency-selective fading) read ≈ π/16 ≈ 0.2.
    /// NaN without symbols.
    pub cluster: f64,
    /// An M-PSK's residual carrier was removed before the decisions (P-12 follow-up,
    /// `ResidualMean`): its share of the symbols' power the last time it was. The MER, the
    /// EVM, the lock and the cluster test are then those of the modulation without it; the
    /// stored symbols and the trajectory stay as received. `None`: nothing was removed.
    pub residual_carrier_share: Option<f64>,
}

/// Result of the OQPSK detection (P-22).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct OffsetDetection {
    /// OQPSK detected.
    pub offset: bool,
    /// Confidence 0…1 (low: the decision may be wrong).
    pub confidence: f64,
    /// MER without offset, dB.
    pub mer_normal_db: f64,
    /// MER with offset, dB.
    pub mer_offset_db: f64,
}

/// Result of [`demodulate`].
#[derive(Debug, Clone)]
pub struct DemodResult {
    /// Effective parameters (offset mode resolved).
    pub params: DemodParams,
    /// Reference constellation.
    pub constellation: Constellation,
    /// Symbols (at most `params.max_symbols`).
    pub symbols: Vec<Symbol>,
    /// Index of the first symbol of every pass.
    pub pass_starts: Vec<usize>,
    /// Trajectory, [`TRAJ_PTS`] points per symbol for the first symbols.
    pub trajectory: Vec<Complex32>,
    /// Statistics.
    pub stats: DemodStats,
    /// OQPSK detection, if run.
    pub offset_detection: Option<OffsetDetection>,
    /// Non-fatal warnings ([`DemodParams::warnings`]).
    pub warnings: Vec<String>,
    /// More symbols than `max_symbols` (only the first are stored).
    pub truncated: bool,
    /// Samples demodulated `[start, end)`.
    pub range: (usize, usize),
    /// Samples per symbol at the synchronizer.
    pub sps: f64,
    /// Tracked carrier / BR every [`TRACK_EVERY`] symbols of the stored symbols, ending with
    /// the final estimates ([`DemodStats::final_carrier_hz`], [`DemodStats::final_br`]).
    pub track: Vec<TrackPoint>,
    /// What the adaptive equalizer did (P-46…P-48); `None` when it was off or not available.
    pub eq: Option<EqReport>,
}

/// Text of the PhasePlane hint of [`isd_hint`].
pub const ISD_HINT: &str = "Not locked: try the ISD corrector (X^N, N = 4…12, Auto)";
/// [`isd_hint`]: the MER is "near the noise cloud" when it is less than this far above the
/// constellation's noise baseline ([`noise_baseline`]: QPSK 3.9 dB, QAM-16 8.5 dB, QAM-64
/// 13.2 dB), dB. The QAM-16 recording of SA article item101 reads 11.0 dB before and 17.5 dB
/// after the ISD corrector.
pub const ISD_HINT_MARGIN_DB: f64 = 6.0;

/// PhasePlane hint (SA article item101 workflow): a PSK (n-Ary ≥ 2) or QAM demodulation whose
/// carrier is not locked although the clock is known — `clock_known` (Br from ADP /
/// Measurement of Freq agrees with the window's BR) or the clock loop locked (`Synch BR`) —
/// and whose MER stays within [`ISD_HINT_MARGIN_DB`] of the noise cloud: the intersymbol
/// distortion of the channel hides the constellation and the ISD corrector is the next step.
/// `None` once the carrier locks (or for n-Ary 1, π/4-DQPSK, a high MER, an unknown clock).
pub fn isd_hint(r: &DemodResult, clock_known: bool) -> Option<&'static str> {
    let k = r.params.kind;
    let psk_or_qam = k.is_qam() || (k == ConstellationKind::Psk && r.params.n_ary >= 2);
    if !psk_or_qam || r.stats.carrier_locked || !(clock_known || r.stats.clock_locked) {
        return None;
    }
    let (_, base) = noise_baseline(&r.constellation);
    // At the M2M4 floor there is no signal at all (silence): nothing to correct.
    let m = r.stats.mer_db;
    (m.is_finite() && m > M2M4_FLOOR_DB + 1.0 && m < base + ISD_HINT_MARGIN_DB).then_some(ISD_HINT)
}

/// Fragment of a demodulation: the V interval (whole record without V markers).
pub fn demod_range(sig: &Signal, sel: &Selection) -> (usize, usize) {
    selection_range(sig, sel)
}

/// Demodulate the V fragment of `sig` (whole record without V markers) with `params`.
pub fn demodulate(
    sig: &Signal,
    sel: &Selection,
    params: &DemodParams,
    progress: Progress<'_>,
) -> Result<DemodResult, OpError> {
    demodulate_tracked(sig, sel, params, progress, &mut |_| {})
}

/// [`demodulate`], streaming the running carrier / BR estimates to `on_track` once per
/// processed chunk (2²⁰ input samples) and at the end (the final estimates). The OQPSK
/// detection of [`OffsetMode::Auto`] does not report.
pub fn demodulate_tracked(
    sig: &Signal,
    sel: &Selection,
    params: &DemodParams,
    progress: Progress<'_>,
    on_track: &mut TrackSink<'_>,
) -> Result<DemodResult, OpError> {
    params.check(sig).map_err(OpError::Invalid)?;
    let range = demod_range(sig, sel);
    let sr = sig.info.sample_rate;
    if (range.1 - range.0) as f64 * params.br / sr < 16.0 {
        return Err(OpError::Invalid(
            "the fragment is too short (fewer than 16 symbols)".into(),
        ));
    }
    let mut p = *params;
    let mut detection = None;
    let mut prog_main = (0.0f32, 1.0f32);
    if p.offset == OffsetMode::Auto {
        if p.kind == ConstellationKind::Psk && p.n_ary == 4 {
            let d = detect_offset(sig, range, &p, &stage(progress, 0.0, 0.2))?;
            p.offset = if d.offset {
                OffsetMode::On
            } else {
                OffsetMode::Off
            };
            detection = Some(d);
            prog_main = (0.2, 1.0);
        } else {
            p.offset = OffsetMode::Off;
        }
    }
    let mut r = run(
        sig,
        range,
        &p,
        &stage(progress, prog_main.0, prog_main.1),
        Some(&mut *on_track),
    )?;
    if let Some(t) = r.track.last() {
        on_track(*t);
    }
    r.offset_detection = detection;
    r.warnings = params.warnings(sig);
    // Auto resolved to OQPSK: the equalizer was dropped by the detection (not already for
    // another reason, which `warnings` reports).
    if params.offset == OffsetMode::Auto
        && p.offset == OffsetMode::On
        && params.eq_unavailable().is_none()
        && let Some(why) = p.eq_unavailable()
    {
        r.warnings
            .push(format!("Equalizer off: {why} (OQPSK detected)"));
    }
    // P-60: a training probe that was never found: the equalizer ran blind.
    if let Some(pr) = r.eq.as_ref().and_then(|e| e.probe.as_ref())
        && !pr.found()
    {
        r.warnings.push(pr.summary());
    }
    Ok(r)
}

/// Run the front-end and the synchronizer over `range` (`track`: stream the running
/// estimates).
fn run<'a>(
    sig: &Signal,
    range: (usize, usize),
    p: &DemodParams,
    progress: Progress<'_>,
    track: Option<&'a mut TrackSink<'a>>,
) -> Result<DemodResult, OpError> {
    let (sync, _) = run_sync_with(
        sig,
        range,
        p,
        progress,
        &mut SyncOptions {
            track,
            ..SyncOptions::default()
        },
    )?;
    let truncated = sync.count > sync.symbols.len();
    let stats = sync.stats();
    let eq = sync.eq_report();
    let sps = sync.sps();
    let pass_starts = sync.pass_starts.clone();
    let mut track = sync.track;
    // The last point: the final (averaged) estimates, at the last stored symbol.
    track.retain(|t| t.symbol < sync.symbols.len());
    track.push(TrackPoint {
        symbol: sync.symbols.len(),
        carrier_hz: stats.final_carrier_hz,
        br: stats.tracked_br,
    });
    Ok(DemodResult {
        params: *p,
        constellation: p.constellation(),
        symbols: sync.symbols,
        pass_starts,
        trajectory: sync.trajectory,
        stats,
        offset_detection: None,
        warnings: Vec::new(),
        truncated,
        range,
        sps,
        track,
        eq,
    })
}

/// Statistics of one pass of the demodulator over `range` of `sig`, accumulated from input
/// sample `stats_at` on (P-44): the loops run from the start of `range` (a lead-in to
/// acquire), only the symbols from `stats_at` count. The offset mode `Auto` is taken as
/// `Off` (resolve it first with [`detect_offset`]); passes, NonStop and the stored symbols
/// and trajectory are ignored (one pass, nothing stored but the statistics).
pub fn demod_stats_from(
    sig: &Signal,
    range: (usize, usize),
    params: &DemodParams,
    stats_at: usize,
    progress: Progress<'_>,
) -> Result<DemodStats, OpError> {
    demod_stats_acquired(sig, range, params, None, stats_at, progress)
}

/// [`demod_stats_from`] with the loops at [`PllSpeed::Fast`] up to input sample
/// `fast_until` (acquisition, [`SymbolSync::set_fast_until`]), then at the entered speed.
pub fn demod_stats_acquired(
    sig: &Signal,
    range: (usize, usize),
    params: &DemodParams,
    fast_until: Option<usize>,
    stats_at: usize,
    progress: Progress<'_>,
) -> Result<DemodStats, OpError> {
    params.check(sig).map_err(OpError::Invalid)?;
    let sr = sig.info.sample_rate;
    let (a, b) = (
        range.0.min(sig.samples.len()),
        range.1.min(sig.samples.len()),
    );
    if (b.saturating_sub(a)) as f64 * params.br / sr < 16.0 {
        return Err(OpError::Invalid(
            "the fragment is too short (fewer than 16 symbols)".into(),
        ));
    }
    let mut p = *params;
    if p.offset == OffsetMode::Auto {
        p.offset = OffsetMode::Off;
    }
    p.passes = 1;
    p.non_stop = false;
    p.max_symbols = 0;
    p.trajectory_symbols = 0;
    let sym = |s: usize| (s.saturating_sub(a) as f64 * p.br / sr).floor() as usize;
    let from = sym(stats_at);
    let (sync, _) = run_sync_with(
        sig,
        (a, b),
        &p,
        progress,
        &mut SyncOptions {
            stats_from: Some(from),
            fast_until: fast_until.map(sym),
            ..SyncOptions::default()
        },
    )?;
    Ok(sync.stats())
}

/// Consumer of streamed half-symbol samples.
pub(crate) type HalvesSink<'a> = dyn FnMut(&[Complex32]) + 'a;

/// Options of [`run_sync_with`].
#[derive(Default)]
pub(crate) struct SyncOptions<'a> {
    /// Capture the half-symbol samples of the first `n` symbols (`SymbolSync::halves`).
    pub capture: Option<usize>,
    /// Stop after this many symbols.
    pub stop_after: Option<usize>,
    /// Stream the half-symbol samples (raw, `[y(t_k − T/2), y(t_k)]` per symbol) of every
    /// symbol to this callback, chunk by chunk (instead of keeping them).
    pub stream: Option<&'a mut HalvesSink<'a>>,
    /// Stream the running carrier / BR estimates ([`SymbolSync::tracked`]) after every chunk.
    pub track: Option<&'a mut TrackSink<'a>>,
    /// Accumulate the statistics from this symbol on (default: after the first quarter of
    /// the last pass).
    pub stats_from: Option<usize>,
    /// Run the loops at [`PllSpeed::Fast`] up to this symbol ([`SymbolSync::set_fast_until`]).
    pub fast_until: Option<usize>,
}

impl std::fmt::Debug for SyncOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SyncOptions")
            .field("capture", &self.capture)
            .field("stop_after", &self.stop_after)
            .field("track", &self.track.is_some())
            .finish_non_exhaustive()
    }
}

/// The synchronizer after all passes (and the front-end used), with capture limits, early
/// stop and streaming of the half-symbol samples and of the tracked carrier / BR.
pub(crate) fn run_sync_with(
    sig: &Signal,
    range: (usize, usize),
    p: &DemodParams,
    progress: Progress<'_>,
    opts: &mut SyncOptions<'_>,
) -> Result<(SymbolSync, FrontEnd), OpError> {
    let sr = sig.info.sample_rate;
    let real = sig.info.kind == sa_core::SignalKind::Real;
    let fe = FrontEnd::for_input(sr, p.carrier, p.br, p.rrc, real);
    let mut sync = SymbolSync::new(p, fe.out_rate(), p.carrier);
    if p.afc {
        sync.set_wide_source(&sig.samples, range, sr, real);
    }
    if let Some(n) = opts.capture {
        sync.halves = Some(Vec::new());
        sync.halves_limit = n;
    }
    if opts.stream.is_some() {
        sync.halves = Some(Vec::new());
        sync.halves_limit = usize::MAX;
    }
    let total = fe.out_len(range);
    let per_chunk = (CHUNK * fe.upsampling() / fe.decimation()).max(1024);
    let passes = p.passes.max(1) as usize;
    let est_symbols = (total as f64 / fe.sps()) as usize;
    sync.set_stats_from(
        opts.stats_from
            .unwrap_or((passes - 1) * est_symbols + est_symbols / 4),
    );
    sync.set_fast_until(opts.fast_until.unwrap_or(0));
    'passes: for pass in 0..passes {
        sync.start_pass();
        let mut j = 0;
        while j < total {
            let j1 = (j + per_chunk).min(total);
            let f0 = (pass as f32 + j as f32 / total as f32) / passes as f32;
            let f1 = (pass as f32 + j1 as f32 / total as f32) / passes as f32;
            let x = fe.block(&sig.samples, range, (j, j1), &stage(progress, f0, f1))?;
            sync.push(&x);
            if let (Some(cb), Some(h)) = (opts.stream.as_mut(), sync.halves.as_mut()) {
                cb(h);
                h.clear();
            }
            if let Some(cb) = opts.track.as_mut() {
                cb(sync.tracked());
            }
            j = j1;
            if opts.stop_after.is_some_and(|n| sync.count >= n) {
                // The symbols still in the equalizer's delay line come out too.
                sync.eq_flush();
                break 'passes;
            }
        }
        sync.flush();
        if let (Some(cb), Some(h)) = (opts.stream.as_mut(), sync.halves.as_mut()) {
            cb(h);
            h.clear();
        }
    }
    let _ = progress(1.0);
    Ok((sync, fe))
}

/// P-22: demodulate the first [`OFFSET_DETECT_SYMBOLS`] symbols as QPSK and as OQPSK and
/// compare the MERs.
pub fn detect_offset(
    sig: &Signal,
    range: (usize, usize),
    p: &DemodParams,
    progress: Progress<'_>,
) -> Result<OffsetDetection, OpError> {
    let sr = sig.info.sample_rate;
    let n = ((OFFSET_DETECT_SYMBOLS as f64 * sr / p.br) as usize).min(range.1 - range.0);
    let sub = (range.0, range.0 + n);
    let mut q = *p;
    q.passes = 1;
    q.trajectory_symbols = 0;
    q.max_symbols = 0;
    q.pll = PllSpeed::Medium;
    // Both ways alike: the equalizer is not available with OQPSK.
    q.eq.enabled = false;
    q.offset = OffsetMode::Off;
    let a = run(sig, sub, &q, &stage(progress, 0.0, 0.5), None)?;
    q.offset = OffsetMode::On;
    let b = run(sig, sub, &q, &stage(progress, 0.5, 1.0), None)?;
    let (ma, mb) = (finite_or(a.stats.mer_db), finite_or(b.stats.mer_db));
    let diff = (mb - ma).abs();
    Ok(OffsetDetection {
        offset: mb > ma,
        confidence: ((diff - 1.0) / 6.0).clamp(0.0, 1.0),
        mer_normal_db: a.stats.mer_db,
        mer_offset_db: b.stats.mer_db,
    })
}

fn finite_or(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else if v > 0.0 {
        100.0
    } else {
        -100.0
    }
}

/// Angle histogram (P-17).
#[derive(Debug, Clone, PartialEq)]
pub struct AngleHistogram {
    /// Counts per bin, bin `k` covers `[−180 + k·w, −180 + (k+1)·w)` degrees.
    pub counts: Vec<u32>,
    /// Bin width in degrees.
    pub bin_deg: f64,
}

impl AngleHistogram {
    /// Centre of bin `k` in degrees.
    pub fn centre(&self, k: usize) -> f64 {
        -180.0 + (k as f64 + 0.5) * self.bin_deg
    }

    /// Angles (degrees) of the local maxima holding at least `min_share` of the counts within
    /// ±`half_width` bins, strongest first.
    pub fn peaks(&self, min_share: f64, half_width: usize) -> Vec<f64> {
        let n = self.counts.len();
        let total: u64 = self.counts.iter().map(|&c| u64::from(c)).sum();
        if n == 0 || total == 0 {
            return Vec::new();
        }
        let at = |k: isize| self.counts[k.rem_euclid(n as isize) as usize];
        let mut out: Vec<(u64, f64)> = Vec::new();
        for k in 0..n as isize {
            let c = at(k);
            let is_max = (1..=half_width as isize).all(|d| c >= at(k - d) && c > at(k + d));
            if !is_max {
                continue;
            }
            let mass: u64 = (-(half_width as isize)..=half_width as isize)
                .map(|d| u64::from(at(k + d)))
                .sum();
            if mass as f64 >= min_share * total as f64 {
                out.push((mass, self.centre(k as usize)));
            }
        }
        out.sort_by_key(|a| std::cmp::Reverse(a.0));
        out.into_iter().map(|(_, a)| a).collect()
    }
}

impl DemodResult {
    /// Tracked carrier / BR after `n` stored symbols (playback position): linear
    /// interpolation of [`DemodResult::track`]; the entered values before the first point,
    /// the final estimates from the last stored symbol on.
    pub fn tracked_at(&self, n: usize) -> TrackPoint {
        let first = TrackPoint {
            symbol: 0,
            carrier_hz: self.params.carrier,
            br: self.params.br,
        };
        let k = self.track.partition_point(|t| t.symbol <= n);
        let a = if k == 0 { first } else { self.track[k - 1] };
        let Some(b) = self.track.get(k) else {
            return TrackPoint { symbol: n, ..a };
        };
        let span = (b.symbol - a.symbol).max(1) as f64;
        let f = (n.saturating_sub(a.symbol) as f64 / span).clamp(0.0, 1.0);
        TrackPoint {
            symbol: n,
            carrier_hz: a.carrier_hz + (b.carrier_hz - a.carrier_hz) * f,
            br: a.br + (b.br - a.br) * f,
        }
    }

    /// Final tracked carrier / BR (the values SA leaves in the fields after the run).
    pub fn tracked_final(&self) -> TrackPoint {
        TrackPoint {
            symbol: self.symbols.len(),
            carrier_hz: self.stats.final_carrier_hz,
            br: self.stats.tracked_br,
        }
    }

    /// Input samples per stored symbol (P-41, P-42): the demodulated range over the symbols
    /// of one whole pass when one is stored completely (exact for the record's own clock),
    /// else `sr / Br` with the clock loop's final Br (the entered BR when it is not finite).
    pub fn samples_per_symbol(&self, sr: f64) -> f64 {
        let len = self.range.1.saturating_sub(self.range.0) as f64;
        let first = self.pass_starts.first().copied().unwrap_or(0);
        let pass = match self.pass_starts.get(1) {
            Some(&s) => Some(s.saturating_sub(first)),
            None if !self.truncated => Some(self.symbols.len().saturating_sub(first)),
            None => None,
        };
        match pass {
            Some(m) if m > 0 && len > 0.0 => len / m as f64,
            _ => {
                let br = if self.stats.final_br.is_finite() && self.stats.final_br > 0.0 {
                    self.stats.final_br
                } else {
                    self.params.br
                };
                if sr.is_finite() && sr > 0.0 && br > 0.0 {
                    sr / br
                } else {
                    0.0
                }
            }
        }
    }

    /// Start of the pass stored symbol `k` belongs to (0 for one pass).
    fn pass_base(&self, k: usize) -> usize {
        let p = self.pass_starts.partition_point(|&s| s <= k);
        if p == 0 { 0 } else { self.pass_starts[p - 1] }
    }

    /// The record sample (absolute) of stored symbol `k` (`k = symbols.len()`: the end of
    /// its pass): symbols of every pass map onto the same demodulated range, clamped to it.
    /// Accuracy: the symbol period of [`Self::samples_per_symbol`] (one whole pass: exact on
    /// average; a truncated result drifts by the Br error of the clock loop).
    pub fn sample_of(&self, k: usize, sr: f64) -> usize {
        let base = self.pass_base(k);
        let off = (k - base) as f64 * self.samples_per_symbol(sr);
        let (a, b) = self.range;
        let s = a as f64 + off;
        if s.is_finite() {
            (s.round().max(a as f64) as usize).min(b)
        } else {
            a
        }
    }

    /// The record samples `[s, e)` of the stored symbols `[a, b)` (the symbols shown, P-42).
    /// A span that wraps into the next pass (`NonStop`) is cut at the start of the pass of
    /// its last symbol.
    pub fn segment_of(&self, (a, b): (usize, usize), sr: f64) -> (usize, usize) {
        let b = b.max(a);
        let a = if b > a {
            a.max(self.pass_base(b - 1))
        } else {
            a
        };
        let (s, e) = (self.sample_of(a, sr), self.sample_of(b, sr));
        if b > a && e <= s {
            // The last symbol ends its pass: map it to the end of the range.
            (s, self.range.1.max(s))
        } else {
            (s.min(e), e.max(s))
        }
    }

    /// Relative (differential) constellation `z_k·z*_{k−1}/|z_{k−1}|` (P-16).
    pub fn relative(&self) -> Vec<Complex32> {
        relative(&self.symbols)
    }

    /// Angles in degrees of the absolute or relative symbols (P-17).
    pub fn angles(&self, relative: bool) -> Vec<f32> {
        let pts: Vec<Complex32> = if relative {
            self.relative()
        } else {
            self.symbols.iter().map(|s| s.z).collect()
        };
        pts.iter().map(|z| z.im.atan2(z.re).to_degrees()).collect()
    }

    /// Histogram of [`DemodResult::angles`] with `bins` bins over 360°.
    pub fn angle_histogram(&self, relative: bool, bins: usize) -> AngleHistogram {
        histogram(&self.angles(relative), bins)
    }

    /// Eye-diagram traces (P-24): for each symbol with a trajectory, the I and Q values over
    /// two symbols centred on the strobe (`2·TRAJ_PTS + 1` points from −T to +T).
    pub fn eye_traces(&self, max: usize) -> Vec<Vec<Complex32>> {
        let n = self.trajectory.len() / TRAJ_PTS;
        let mut out = Vec::new();
        // Symbol k's segment covers [t_{k−1}, t_k): the trace of strobe k is segment k,
        // segment k+1 and the first point of segment k+2.
        for k in 1..n.saturating_sub(2) {
            if out.len() >= max {
                break;
            }
            let mut t: Vec<Complex32> = self.trajectory[k * TRAJ_PTS..(k + 2) * TRAJ_PTS].to_vec();
            t.push(self.trajectory[(k + 2) * TRAJ_PTS]);
            out.push(t);
        }
        out
    }

    /// Bit stream (P-21, E-3) of the symbols (Gray labels; `differential`: PSK phase
    /// differences). Empty if the constellation has no bit labels.
    pub fn bits(&self, differential: bool) -> Vec<u8> {
        let idx: Vec<u32> = self.symbols.iter().map(|s| u32::from(s.index)).collect();
        bits::symbol_bits(&idx, &self.constellation, differential)
    }

    /// Hard decisions (constellation indices).
    pub fn indices(&self) -> Vec<u32> {
        self.symbols.iter().map(|s| u32::from(s.index)).collect()
    }
}

/// `z_k·z*_{k−1}/|z_{k−1}|` of consecutive symbols.
pub fn relative(symbols: &[Symbol]) -> Vec<Complex32> {
    symbols
        .windows(2)
        .map(|w| {
            let p = w[0].z;
            let r = p.norm();
            if r > 0.0 {
                w[1].z * p.conj() / r
            } else {
                Complex32::new(0.0, 0.0)
            }
        })
        .collect()
}

/// Histogram of angles in degrees over [−180, 180) with `bins` bins.
pub fn histogram(angles: &[f32], bins: usize) -> AngleHistogram {
    let bins = bins.max(1);
    let w = 360.0 / bins as f64;
    let mut counts = vec![0u32; bins];
    for &a in angles {
        if !a.is_finite() {
            continue;
        }
        let k = ((f64::from(a) + 180.0) / w).floor() as isize;
        counts[k.rem_euclid(bins as isize) as usize] += 1;
    }
    AngleHistogram { counts, bin_deg: w }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Derotated 8-PSK symbols at Es/N0 `esn0` dB with a residual carrier of `resid` of the
    /// signal's power at the phase `ph` (`turn` rad per symbol: a loop off the carrier);
    /// `bias`: extra probability of symbol 0 (unbalanced data, no carrier).
    fn resid_symbols(
        n: usize,
        esn0: f64,
        resid: f64,
        ph: f64,
        turn: f64,
        bias: f64,
    ) -> Vec<Complex32> {
        let mut rng = sa_gen::Rng::new(11);
        let sn = (0.5 * 10f64.powf(-esn0 / 10.0)).sqrt();
        (0..n)
            .map(|k| {
                let i = if rng.uniform() < bias {
                    0
                } else {
                    rng.next_u64() % 8
                };
                let a = C64::from_polar((1.0 - resid).sqrt(), TAU * i as f64 / 8.0);
                let c = C64::from_polar(resid.sqrt(), ph + turn * k as f64);
                let v = a + c + C64::new(sn * rng.gaussian(), sn * rng.gaussian());
                Complex32::new(v.re as f32, v.im as f32)
            })
            .collect()
    }

    /// [`ResidualMean`] over `syms` as the loop runs it (the decision on the cleaned symbol,
    /// its error on the received one): the cleaned symbols.
    fn resid_run(r: &mut ResidualMean, syms: &[Complex32]) -> Vec<Complex32> {
        let step = std::f32::consts::TAU / 8.0;
        syms.iter()
            .map(|&z| {
                let c = r.clean(z);
                let a = Complex32::from_polar(1.0, (c.arg() / step).round() * step);
                r.decided(z - a);
                c
            })
            .collect()
    }

    /// P-12 follow-up: the residual carrier of the derotated symbols ([`ResidualMean`]) is
    /// never removed from an 8-PSK without one (Es/N0 6…20 dB, 200 000 symbols), nor while it
    /// turns against the loop (10 Hz at 2400 Bd), nor from data with a mean of its own
    /// (symbol 0 with an extra probability of 0.25 / 0.4, by the decisions and by the modulus
    /// test); from 7 % of the power on (3 % is the threshold) it is, and the symbols then
    /// have no mean left; a carrier-dominated signal (60 % in the carrier) keeps it, and so
    /// does a BPSK.
    #[test]
    fn residual_mean_removes_only_a_residual_carrier() {
        for modulus in [false, true] {
            for esn0 in [6.0, 12.0, 20.0] {
                let syms = resid_symbols(200_000, esn0, 0.0, 0.0, 0.0, 0.0);
                let mut r = ResidualMean::new(modulus, 8);
                assert_eq!(resid_run(&mut r, &syms), syms, "Es/N0 {esn0}: removed");
            }
            let syms = resid_symbols(50_000, 14.0, 0.1, 0.0, TAU * 10.0 / 2400.0, 0.0);
            let mut r = ResidualMean::new(modulus, 8);
            assert_eq!(resid_run(&mut r, &syms), syms, "removed a turning carrier");
            for bias in [0.25, 0.4] {
                let syms = resid_symbols(50_000, 16.0, 0.0, 0.0, 0.0, bias);
                let mut r = ResidualMean::new(modulus, 8);
                assert_eq!(
                    resid_run(&mut r, &syms),
                    syms,
                    "modulus test {modulus}: removed the mean of unbalanced data {bias}"
                );
                assert!(!r.seen);
            }
            for resid in [0.07, 0.1, 0.15] {
                let syms = resid_symbols(20_000, 14.0, resid, 1.0, 0.0, 0.0);
                let mut r = ResidualMean::new(modulus, 8);
                let out = resid_run(&mut r, &syms);
                assert!(r.offset().is_some(), "residual {resid}: not removed");
                let tail = &out[out.len() / 2..];
                let mean = tail.iter().sum::<Complex32>() / tail.len() as f32;
                assert!(mean.norm_sqr() < 0.003, "residual {resid}: mean {mean}");
                assert!(r.share_on.is_some_and(|s| (s - resid).abs() < 0.03));
            }
            let syms = resid_symbols(20_000, 14.0, 0.6, 1.0, 0.0, 0.0);
            let mut r = ResidualMean::new(modulus, 8);
            assert_eq!(resid_run(&mut r, &syms), syms, "carrier-dominated: removed");
            // The gate reads only the mean's share (the decisions here are the 8-PSK's).
            let syms = resid_symbols(20_000, 14.0, 0.15, 1.0, 0.0, 0.0);
            let mut r = ResidualMean::new(modulus, 2);
            assert_eq!(resid_run(&mut r, &syms), syms, "BPSK: removed");
        }
    }

    /// P-12 follow-up: the re-check's tone test. An 8-PSK (RRC 0.35, 4 samples per symbol,
    /// Es/N0 14 dB) keeps its X^M line when its residual carrier (0, 1, 10, 25 % of its power)
    /// is removed (measured 1.0 / 1.1 / 4.6 / 6.4); a tone 10 dB over the in-band noise alone
    /// (0.005), or 3 / 6 dB over an 8-PSK 100 Hz away, loses it.
    #[test]
    fn modulated_line_share_tells_a_residual_carrier_from_a_tone() {
        let (br, sps) = (2400.0, 4usize);
        let sr = br * sps as f64;
        let n = 2048 * sps;
        let res = sr / (n as f64 * 8.0);
        let psk = |df: f64, seed: u64| {
            let x = sa_gen::shaped(&sa_gen::ShapedParams {
                constellation: sa_gen::Constellation::Psk8,
                pulse: sa_gen::Pulse::rrc(0.35),
                sample_rate: sr,
                carrier: df,
                baud: br,
                len: n,
                amp: 1.0,
                complex: true,
                seed,
            });
            let Samples::Complex(v) = x else {
                unreachable!()
            };
            let p = v.iter().map(|z| f64::from(z.norm_sqr())).sum::<f64>() / n as f64;
            v.iter().map(|z| z / p.sqrt() as f32).collect::<Vec<_>>()
        };
        let tone = |df: f64, pw: f64| {
            (0..n)
                .map(|i| {
                    let t = sa_dsp::spectral::phasor(i, df, sr) * pw.sqrt();
                    Complex32::new(t.re as f32, t.im as f32)
                })
                .collect::<Vec<_>>()
        };
        // Noise at Es/N0 14 dB (a unit-power signal) per sample, as on the matched filter's
        // output the re-check measures (its noise is in-band).
        let noisy = |x: Vec<Complex32>, seed: u64| {
            let n0 = 10f64.powf(-1.4);
            let Samples::Complex(w) = sa_gen::white_noise(n, n0.sqrt(), true, seed) else {
                unreachable!()
            };
            x.iter()
                .zip(w.iter())
                .map(|(a, b)| a + b)
                .collect::<Vec<_>>()
        };
        let add = |a: Vec<Complex32>, b: Vec<Complex32>| {
            a.iter().zip(&b).map(|(x, y)| x + y).collect::<Vec<_>>()
        };
        let share = |x: &[Complex32], f: f64| modulated_line_share(x, sr, 8, f, res);
        for resid in [0.0, 0.01, 0.1, 0.25] {
            let x = noisy(add(psk(30.0, 3), tone(30.0, resid)), 4);
            let r = share(&x, 30.0);
            assert!(r >= 0.8, "residual {resid}: {r:.3}");
        }
        let gap = noisy(tone(100.0, 10.0 * 10f64.powf(-1.4)), 5);
        let r = share(&gap, 100.0);
        assert!(r < AFC_RECHECK_CW_RATIO / 2.0, "a tone in a gap: {r:.3}");
        // A tone 3 / 6 dB over an 8-PSK 100 Hz away: its X^8 line is the block's strongest
        // (the line the AFC takes), and it goes with the tone.
        for pw in [2.0, 4.0] {
            let both = noisy(add(psk(30.0, 6), tone(130.0, pw)), 7);
            let l = |f: f64| {
                dtft(
                    &involution::power(&both, 8, Normalize::Magnitude),
                    sr,
                    8.0 * f,
                )
                .norm()
            };
            assert!(
                l(130.0) > l(30.0),
                "tone {pw}: its line is not the strongest"
            );
            let r = share(&both, 130.0);
            assert!(
                r < AFC_RECHECK_CW_RATIO,
                "a tone {pw} times the PSK: {r:.3}"
            );
        }
        // Off by a fraction of the line's resolution: the search finds the tone.
        let r = share(&gap, 100.0 + 0.6 * res);
        assert!(
            r < AFC_RECHECK_CW_RATIO / 2.0,
            "a tone a little off: {r:.3}"
        );
    }

    /// P-12: the cyclic check reads the wide input when one is attached, the buffer with RRC
    /// off, and nothing with RRC on but no input attached (the buffer is then the matched
    /// filter's output, which cuts the band edge the feature lives on).
    #[test]
    fn cyclic_check_needs_a_wide_input_with_rrc_on() {
        let (br, sps) = (1200.0, 8usize);
        let sr = br * sps as f64;
        let df = 210.0;
        let x = sa_gen::shaped(&sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: sr,
            carrier: df,
            baud: br,
            len: 2100 * sps,
            amp: 0.3,
            complex: true,
            seed: 5,
        });
        // Es/N0 20 dB (a noiseless block has no noise floor to measure the feature against:
        // its significance stays low and the AFC falls back to the coarse estimate).
        let x = sa_gen::add_awgn(&x, 20.0 - 10.0 * (sps as f64).log10(), 6);
        let Samples::Complex(v) = &x else {
            unreachable!()
        };
        let n = 2048 * sps;
        let p = |rrc| DemodParams {
            carrier: 0.0,
            br,
            n_ary: 4,
            rrc,
            ..DemodParams::default()
        };
        let near = |c: Option<cyclic::CyclicCarrier>| {
            c.is_some_and(|c| (c.offset_hz - df).abs() <= 0.02 * br && c.z >= CYCLIC_MIN_Z)
        };
        // RRC off: the buffer is wide.
        let mut s = SymbolSync::new(&p(None), sr, 0.0);
        s.buf = v.to_vec();
        assert!(near(s.cyclic_check(n)));
        // RRC on, no input attached: no estimate from the matched filter's buffer.
        let mut s = SymbolSync::new(&p(Some(0.35)), sr, 0.0);
        s.buf = v.to_vec();
        assert!(s.cyclic_check(n).is_none());
        // RRC on with the input attached: from the wide front-end.
        s.set_wide_source(&x, (0, v.len()), sr, false);
        s.afc_abs = 0;
        assert!(near(s.cyclic_check(n)));
    }

    /// P-20: on noise the reported MER is the M2M4 floor and flagged (`mer_floor`), so it is
    /// shown as "no constellation", with the decision-directed value kept; a clean BPSK is
    /// never flagged.
    #[test]
    fn mer_floor_is_flagged_on_noise() {
        let sr = 8000.0;
        let dp = DemodParams {
            carrier: 1500.0,
            br: 250.0,
            n_ary: 2,
            ..DemodParams::default()
        };
        let noise = Signal::new(sa_gen::white_noise(8000 * 3, 0.2, false, 9), sr, "n");
        let r = demodulate(&noise, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
        assert!(r.stats.mer_floor, "{:?}", r.stats);
        assert_eq!(r.stats.mer_db, M2M4_FLOOR_DB);
        assert!(r.stats.mer_dd_db.is_finite(), "{:?}", r.stats);
        // Any noise seed: flagged, whatever M2M4 value the seed gives.
        for seed in 1..=12 {
            let noise = Signal::new(sa_gen::white_noise(8000 * 4, 0.2, false, seed), sr, "n");
            let r = demodulate(&noise, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
            assert!(r.stats.mer_floor, "seed {seed}: {:?}", r.stats);
        }
        let p = sa_gen::PskParams {
            modulation: sa_gen::Psk::Bpsk,
            sample_rate: sr,
            carrier: 1500.0,
            baud: 250.0,
            len: 8000 * 3,
            amp: 0.3,
            complex: false,
            seed: 3,
        };
        let clean = Signal::new(sa_gen::add_awgn(&sa_gen::psk(&p), 20.0, 4), sr, "b");
        let r = demodulate(&clean, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
        assert!(!r.stats.mer_floor, "{:?}", r.stats);
        assert!(r.stats.mer_db > 10.0, "{:?}", r.stats);
    }

    /// The significance threshold: σ = 2/√n of `2 − M4/M2²` on noise (delta method). Noise
    /// moments (M4 = 2·M2²) are never significant; a clean constant-modulus constellation
    /// (M4 = M2², T = 1) is from 65 strobes on (4·2/√65 < 1); a 6 dB one (signal 0.8 of M2:
    /// T = 0.64) from 160.
    #[test]
    fn m2m4_significance_threshold() {
        assert!(!m2m4_significant(1.0, 2.0, 100_000));
        assert!(!m2m4_significant(0.0, 0.0, 1000));
        assert!(!m2m4_significant(1.0, 1.0, 0));
        assert!(m2m4_significant(1.0, 1.0, 150));
        assert!(!m2m4_significant(1.0, 1.0, 60));
        // Constant modulus s = 0.8 plus Gaussian noise 0.2: M4 = s² + 4·s·σ² + 2·σ⁴.
        let (s, v) = (0.8, 0.2);
        let m4 = s * s + 4.0 * s * v + 2.0 * v * v;
        assert!(m2m4_significant(1.0, m4, 200));
        assert!(!m2m4_significant(1.0, m4, 100));
    }

    /// A short (≈ 150-symbol) clean PSK that the carrier loop does not lock (a 40 Hz carrier
    /// error) is a constellation, not noise.
    #[test]
    fn short_clean_unlocked_psk_is_not_flagged() {
        let sr = 8000.0;
        let p = sa_gen::PskParams {
            modulation: sa_gen::Psk::Bpsk,
            sample_rate: sr,
            carrier: 1540.0,
            baud: 250.0,
            len: 8000 * 6 / 10,
            amp: 0.3,
            complex: false,
            seed: 21,
        };
        let x = Signal::new(sa_gen::add_awgn(&sa_gen::psk(&p), 30.0, 22), sr, "s");
        let dp = DemodParams {
            carrier: 1500.0,
            br: 250.0,
            n_ary: 2,
            ..DemodParams::default()
        };
        let r = demodulate(&x, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
        assert!(r.stats.symbols <= 200, "{:?}", r.stats);
        assert!(!r.stats.mer_floor, "{:?}", r.stats);
    }

    /// P-20: weak but real BPSK / QPSK (5…10 dB S/N over the 4 kHz band) is still measured,
    /// never flagged as noise.
    #[test]
    fn weak_psk_is_measured_not_flagged() {
        let sr = 8000.0;
        for (modulation, n_ary) in [(sa_gen::Psk::Bpsk, 2), (sa_gen::Psk::Qpsk, 4)] {
            for snr in [5.0, 7.5, 10.0] {
                let p = sa_gen::PskParams {
                    modulation,
                    sample_rate: sr,
                    carrier: 1500.0,
                    baud: 250.0,
                    len: 8000 * 4,
                    amp: 0.3,
                    complex: false,
                    seed: 11,
                };
                let x = Signal::new(sa_gen::add_awgn(&sa_gen::psk(&p), snr, 12), sr, "w");
                let dp = DemodParams {
                    carrier: 1500.0,
                    br: 250.0,
                    n_ary,
                    ..DemodParams::default()
                };
                let r = demodulate(&x, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
                assert!(
                    !r.stats.mer_floor && r.stats.mer_db > 3.0,
                    "PSK-{n_ary} at {snr} dB: {:?}",
                    r.stats
                );
            }
        }
    }

    #[test]
    fn loop_gains_are_small_and_positive() {
        let (a, b) = loop_gains(0.01);
        assert!(a > 0.0 && b > 0.0 && b < a && a < 0.1);
        assert_eq!(PllSpeed::parse("quick"), Some(PllSpeed::Fast));
    }

    /// Hard's loop gains stay those of a stable 2nd-order loop (the discrete loop
    /// `z² − (2 − kp − ki)·z + (1 − kp)` has its roots inside the unit circle).
    #[test]
    fn hard_loop_is_stable() {
        let (kp, ki) = loop_gains(PllSpeed::Hard.carrier_bn());
        let (b, c) = (-(2.0 - kp - ki), 1.0 - kp);
        let disc = b * b - 4.0 * c;
        let r = if disc >= 0.0 {
            ((-b).abs() + disc.sqrt()) / 2.0
        } else {
            c.sqrt()
        };
        assert!(r < 0.99, "pole radius {r} (kp {kp}, ki {ki})");
    }

    /// Task H: the integral-gain cap binds at a high Br only (Medium from ≈ 760 Bd, Fast from
    /// ≈ 390 Bd, Hard from ≈ 150 Bd, Slow never), and at 2400 Bd it raises the damping of the
    /// Hz-capped loops to ≈ 2.3 (Medium, Fast) and ≈ 3.2 (Hard).
    #[test]
    fn integral_gain_cap_binds_at_a_high_br() {
        let ki = |s: PllSpeed, br: f64| loop_gains(s.carrier_bn_at(br)).1;
        for (s, free, bound) in [
            (PllSpeed::Medium, 700.0, 800.0),
            (PllSpeed::Fast, 380.0, 400.0),
            (PllSpeed::Hard, 140.0, 160.0),
        ] {
            assert_eq!(s.carrier_ki_at(ki(s, free), free), ki(s, free), "{s:?}");
            assert!(s.carrier_ki_at(ki(s, bound), bound) < ki(s, bound), "{s:?}");
        }
        for br in [50.0, 1200.0, 2400.0, 9600.0] {
            let k = ki(PllSpeed::Slow, br);
            assert_eq!(PllSpeed::Slow.carrier_ki_at(k, br), k);
        }
        for (s, zeta) in [
            (PllSpeed::Medium, 2.3),
            (PllSpeed::Fast, 2.3),
            (PllSpeed::Hard, 3.2),
        ] {
            let (kp, k) = loop_gains(s.carrier_bn_at(2400.0));
            let kc = s.carrier_ki_at(k, 2400.0);
            assert!((kc * 2400.0 * 2400.0 - s.carrier_ki_max().unwrap()).abs() < 1e-6);
            let z = kp / (2.0 * kc.sqrt());
            assert!((z - zeta).abs() < 0.1, "{s:?}: damping {z}");
        }
        // Not finite or zero Br: no cap.
        assert_eq!(PllSpeed::Fast.carrier_ki_at(0.01, 0.0), 0.01);
        assert_eq!(PllSpeed::Fast.carrier_ki_at(0.01, f64::NAN), 0.01);
        // Hard's full gain after an acquisition is Fast's design gain (damping ≈ 1.4 at
        // 2400 Bd); the other speeds keep their own.
        let (kp, k) = loop_gains(PllSpeed::Hard.carrier_bn_at(2400.0));
        let full = PllSpeed::Hard.carrier_ki_full(k, 2400.0);
        assert_eq!(full, ki(PllSpeed::Fast, 2400.0));
        assert!((kp / (2.0 * full.sqrt()) - 1.4).abs() < 0.1);
        for s in [PllSpeed::Slow, PllSpeed::Medium, PllSpeed::Fast] {
            assert_eq!(s.carrier_ki_full(ki(s, 2400.0), 2400.0), ki(s, 2400.0));
        }
        // Below 625 Bd (Hard's Hz cap does not bind) Hard keeps its own.
        for br in [300.0, 600.0] {
            let k = ki(PllSpeed::Hard, br);
            assert_eq!(PllSpeed::Hard.carrier_ki_full(k, br), k);
        }
    }

    /// #27: Fast and Hard are capped in Hz (50 / 100 Hz), Slow and Medium never; below the
    /// caps' symbol rates nothing changes.
    #[test]
    fn fast_and_hard_are_capped_in_hz() {
        for br in [50.0, 300.0, 1200.0] {
            assert_eq!(PllSpeed::Fast.carrier_bn_at(br), 0.04);
        }
        assert_eq!(PllSpeed::Hard.carrier_bn_at(600.0), 0.16);
        assert!((PllSpeed::Fast.carrier_bn_at(2400.0) * 2400.0 - 50.0).abs() < 1e-9);
        assert!((PllSpeed::Hard.carrier_bn_at(2400.0) * 2400.0 - 100.0).abs() < 1e-9);
        for s in [PllSpeed::Slow, PllSpeed::Medium] {
            assert_eq!(s.carrier_bn_at(1e5), s.carrier_bn());
        }
        // The speeds stay ordered at every symbol rate, each at least twice the narrower.
        for br in [100.0, 1000.0, 2400.0, 9600.0, 12_000.0, 48_000.0] {
            let bn = PllSpeed::ALL.map(|s| s.carrier_bn_at(br));
            assert!(
                bn.windows(2).all(|w| w[1] >= 2.0 * w[0] - 1e-12),
                "{br}: {bn:?}"
            );
        }
        // Acquisition: Fast uncapped (its pull-in range), Hard at its cap or Fast's
        // uncapped width, Slow / Medium as always.
        for br in [300.0, 1200.0, 2400.0, 9600.0] {
            assert_eq!(PllSpeed::Fast.acquisition_bn_at(br), 0.04);
            let h = PllSpeed::Hard.acquisition_bn_at(br);
            let want = PllSpeed::Hard.carrier_bn_at(br).clamp(0.04, 0.16);
            assert!((h - want).abs() < 1e-15, "{br}: {h}");
            for s in [PllSpeed::Slow, PllSpeed::Medium] {
                assert_eq!(s.acquisition_bn_at(br), s.carrier_bn());
            }
            // An entered carrier range: the capped loop from the start; auto: as above.
            for s in PllSpeed::ALL {
                let mut p = DemodParams {
                    br,
                    pll: s,
                    ..DemodParams::default()
                };
                assert!(!p.carrier_known());
                assert_eq!(p.acquisition_bn(s), s.acquisition_bn_at(br));
                p.carrier_range = 20.0;
                assert!(p.carrier_known());
                assert_eq!(p.acquisition_bn(s), s.carrier_bn_at(br));
            }
        }
        // At 12 000 Bd the floors hold: Fast 2× Medium (240 Hz), Hard 2× Fast (480 Hz).
        assert!((PllSpeed::Fast.carrier_bn_at(12_000.0) - 0.02).abs() < 1e-12);
        assert!((PllSpeed::Hard.carrier_bn_at(12_000.0) - 0.04).abs() < 1e-12);
    }

    /// #27 review: the AFC again after an equalizer restart ([`SymbolSync::rerun_afc`]) with
    /// a lead-in inside its sub-buffer moves the strobe time by the onset only (it was moved
    /// by the buffer's base twice: a wrong initial phase once the buffer had been drained).
    /// Measured from the start of the gap or from the burst itself, the phase is the same.
    #[test]
    fn rerun_afc_with_a_lead_in_keeps_the_phase() {
        let p = DemodParams {
            carrier: 0.0,
            br: 1000.0,
            n_ary: 4,
            kind: ConstellationKind::Psk,
            rrc: None,
            ..DemodParams::default()
        };
        let (sps, df) = (8usize, 12.0);
        let (a_syms, gap_syms, b_syms) = (20_000usize, 640usize, 4000usize);
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut sig = Vec::new();
        for k in 0..a_syms + gap_syms + b_syms {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let q = (x >> 62) as f64;
            let amp = if (a_syms..a_syms + gap_syms).contains(&k) {
                0.001
            } else {
                1.0
            };
            for j in 0..sps {
                let n = (k * sps + j) as f64;
                let ph = TAU * df * n / 8000.0 + 0.3 + q * TAU / 4.0 + TAU / 8.0;
                sig.push(Complex32::from_polar(amp, ph as f32));
            }
        }
        let a_end = a_syms * sps;
        let gap_end = (a_syms + gap_syms) * sps;
        let run = |from_abs: usize| {
            let mut s = SymbolSync::new(&p, 8000.0, 0.0);
            s.push(&sig[..a_end]);
            assert!(s.base > 0, "the buffer was drained");
            assert!(s.afc_offset.is_some_and(|d| (d - df).abs() < 0.5));
            let have = s.base + s.buf.len();
            s.buf.extend_from_slice(&sig[have..]);
            s.rerun_afc(from_abs);
            (s.afc_offset.unwrap(), s.theta)
        };
        let (d1, th1) = run(a_end);
        let (d2, th2) = run(gap_end);
        assert!((d1 - df).abs() < 0.1 && (d1 - d2).abs() < 1e-9, "{d1} {d2}");
        let q = TAU / 4.0;
        let e = ((th1 - th2) / q).round() * q - (th1 - th2);
        assert!(
            e.abs() < 1e-6,
            "phase from the gap {th1}, from the burst {th2}"
        );
    }

    /// #27: the auto carrier range stays inside the first false-lock point Br/M, never under
    /// the AFC's search range and never over Br/4.
    #[test]
    fn auto_carrier_range_per_constellation() {
        use ConstellationKind as K;
        let r = auto_carrier_range;
        assert_eq!(r(K::Psk, 2), 0.25);
        assert!((r(K::Psk, 4) - 0.225).abs() < 1e-12);
        assert!((r(K::Psk, 8) - 0.1125).abs() < 1e-12);
        assert_eq!(r(K::Psk, 16), AFC_RANGE);
        for n in 1..=MAX_N_ARY {
            let a = r(K::Psk, n);
            assert!((AFC_RANGE..=AUTO_CARRIER_RANGE).contains(&a), "{n}: {a}");
            if (2..=8).contains(&n) {
                assert!(a < 1.0 / f64::from(n), "{n}: {a}");
            }
        }
        for k in ConstellationKind::ALL.into_iter().filter(|k| k.is_qam()) {
            assert!((r(k, 16) - 0.225).abs() < 1e-12, "{k:?}");
        }
        let p = DemodParams {
            br: 2400.0,
            n_ary: 8,
            ..DemodParams::default()
        };
        assert!((p.carrier_range_hz() - 270.0).abs() < 1e-9);
    }

    /// A single line dominates; two lines of equal strength (not one comb spacing apart) make
    /// it ambiguous; a comb member (`comb` apart) does not count against it.
    #[test]
    fn line_dominance() {
        let sr = 8000.0;
        let n = 4096;
        let tone = |f: f64, a: f32| -> Vec<Complex32> {
            (0..n)
                .map(|i| Complex32::from_polar(a, (TAU * f * i as f64 / sr) as f32))
                .collect()
        };
        let noise = |k: usize| {
            let mut x: u64 = 0x2545_F491_4F6C_DD1D ^ k as u64;
            (0..n)
                .map(move |_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.5
                })
                .collect::<Vec<f32>>()
        };
        let mix = |parts: &[Vec<Complex32>]| -> Vec<Complex32> {
            let (a, b) = (noise(1), noise(2));
            (0..n)
                .map(|i| parts.iter().map(|p| p[i]).sum::<Complex32>() + Complex32::new(a[i], b[i]))
                .collect()
        };
        let dom = |w: &[Complex32], comb: f64| {
            line_dominates(w, sr, 100.0, (-400.0, 400.0), comb, 0.0, AFC_DOMINANCE)
        };
        assert!(dom(&mix(&[tone(100.0, 0.3)]), 0.0));
        assert!(!dom(&mix(&[tone(100.0, 0.3), tone(-250.0, 0.3)]), 0.0));
        // The second line one comb spacing (300 Hz) away is a comb member.
        let comb = mix(&[tone(100.0, 0.3), tone(-200.0, 0.3)]);
        assert!(dom(&comb, 300.0));
        assert!(!dom(&comb, 0.0));
        // A guard of 400 Hz covers the second line (a drifting line's spread).
        assert!(line_dominates(
            &comb,
            sr,
            100.0,
            (-400.0, 400.0),
            0.0,
            400.0,
            AFC_DOMINANCE
        ));
    }

    /// Task H: the verdict does not depend on where the lines lie between the bins. A line
    /// 2.2× (3.4 dB) the power of another dominates at every fraction of a bin of both (on
    /// the plain grid it lost at half a bin while the other sat on a bin); at 1.6× it never
    /// does. QAM's plain grid is unchanged.
    #[test]
    fn line_dominance_does_not_depend_on_the_bin_grid() {
        let (sr, n) = (1024.0, 1024usize);
        let w = |f0: f64, f1: f64, r: f64| -> Vec<Complex32> {
            (0..n)
                .map(|i| {
                    let t = i as f64 / sr;
                    Complex32::from_polar(r.sqrt() as f32, (TAU * f0 * t) as f32)
                        + Complex32::from_polar(1.0, (TAU * f1 * t) as f32)
                })
                .collect()
        };
        let band = (-400.0, 400.0);
        let mut plain_lost = false;
        for k in 0..10 {
            let d = f64::from(k) / 10.0;
            for f1 in [-200.0, -200.5, -200.25] {
                let x = w(100.0 + d, f1, 2.2);
                assert!(
                    line_dominates(&x, sr, 100.0 + d, band, 0.0, 0.0, AFC_DOMINANCE),
                    "2.2x at +{d} bin, other at {f1}"
                );
                plain_lost |=
                    !line_dominates_on(&x, sr, 100.0 + d, band, 0.0, 0.0, AFC_DOMINANCE, false);
                let y = w(100.0 + d, f1, 1.6);
                assert!(
                    !line_dominates(&y, sr, 100.0 + d, band, 0.0, 0.0, AFC_DOMINANCE),
                    "1.6x at +{d} bin, other at {f1}"
                );
            }
        }
        assert!(plain_lost, "the plain grid scallops");
    }

    #[test]
    fn histogram_wraps_and_finds_peaks() {
        let mut a = Vec::new();
        for k in 0..8 {
            for j in 0..100 {
                a.push(
                    (k as f32 * 45.0 - 180.0 + (j % 5) as f32 * 0.5 - 1.0 + 360.0) % 360.0 - 180.0,
                );
            }
        }
        let h = histogram(&a, 360);
        assert_eq!(h.counts.iter().sum::<u32>(), 800);
        let pk = h.peaks(0.05, 3);
        assert_eq!(pk.len(), 8, "{pk:?}");
    }

    /// PSK-4, 1200 Bd at 1800 Hz (8 kHz, RRC 0.35, 20 dB), as a [`Signal`].
    fn psk4(len: usize) -> Signal {
        let p = sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: 8000.0,
            carrier: 1800.0,
            baud: 1200.0,
            len,
            amp: 0.3,
            complex: false,
            seed: 11,
        };
        Signal::new(
            sa_gen::add_awgn(&sa_gen::shaped(&p), 20.0, 111),
            8000.0,
            "t",
        )
    }

    /// Entered carrier 37.3 Hz below and BR 0.3 % above the truth (SA: the fields converge).
    fn off_params() -> DemodParams {
        DemodParams {
            carrier: 1800.0 - 37.3,
            br: 1200.0 * 1.003,
            pll: PllSpeed::Fast,
            ..DemodParams::default()
        }
    }

    #[test]
    fn tracked_carrier_and_br_converge_to_the_truth() {
        let s = psk4(200_000);
        let dp = off_params();
        let mut streamed = Vec::new();
        let r = demodulate_tracked(
            &s,
            &Selection::default(),
            &dp,
            &sa_dsp::no_progress,
            &mut |t| streamed.push(t),
        )
        .unwrap();
        assert!(
            r.stats.carrier_locked && r.stats.clock_locked,
            "{:?}",
            r.stats
        );
        let f = r.tracked_final();
        assert!((f.carrier_hz - 1800.0).abs() < 0.3, "{f:?}");
        assert!((f.br - 1200.0).abs() < 0.05, "{f:?}");
        // The record starts at the entered values and ends at the final estimates.
        let t0 = r.tracked_at(0);
        assert_eq!((t0.carrier_hz, t0.br), (dp.carrier, dp.br));
        let end = r.tracked_at(r.symbols.len());
        assert_eq!((end.carrier_hz, end.br), (f.carrier_hz, f.br));
        assert_eq!(r.tracked_at(usize::MAX).carrier_hz, f.carrier_hz);
        // Monotonic, sparse record; the running estimates are close after 1/4 of the symbols.
        assert!(r.track.windows(2).all(|w| w[0].symbol < w[1].symbol));
        assert!(r.track.len() <= r.symbols.len() / TRACK_EVERY + 1);
        let mid = r.tracked_at(r.symbols.len() / 4);
        assert!((mid.carrier_hz - 1800.0).abs() < 1.0, "{mid:?}");
        assert!((mid.br - 1200.0).abs() < 0.5, "{mid:?}");
        // Streamed: at least one running snapshot and the final values last.
        assert!(streamed.len() >= 2, "{streamed:?}");
        let last = *streamed.last().unwrap();
        assert_eq!((last.carrier_hz, last.br), (f.carrier_hz, f.br));
    }

    #[test]
    fn running_snapshots_stream_per_chunk() {
        // Three chunks of the front-end: three running snapshots plus the final one, in
        // symbol order, each already moved from the entered values.
        let s = psk4(CHUNK * 5 / 2);
        let mut streamed = Vec::new();
        demodulate_tracked(
            &s,
            &Selection::default(),
            &off_params(),
            &sa_dsp::no_progress,
            &mut |t| streamed.push(t),
        )
        .unwrap();
        assert_eq!(streamed.len(), 4, "{streamed:?}");
        assert!(streamed.windows(2).all(|w| w[0].symbol <= w[1].symbol));
        for t in &streamed {
            assert!((t.carrier_hz - 1800.0).abs() < 1.0, "{t:?}");
            assert!((t.br - 1200.0).abs() < 0.5, "{t:?}");
        }
    }

    #[test]
    fn nothing_tracked_without_the_loops() {
        let s = psk4(60_000);
        // Synch BR off: BR stays as entered.
        let dp = DemodParams {
            clock_recovery: false,
            br: 1200.0,
            ..off_params()
        };
        let r = demodulate(&s, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
        assert!(r.track.iter().all(|t| t.br == 1200.0));
        assert!((r.tracked_final().carrier_hz - 1800.0).abs() < 0.5);
        // n-Ary 1 (carrier PLL and AFC off): the carrier stays as entered.
        let dp = DemodParams {
            n_ary: 1,
            ..off_params()
        };
        let r = demodulate(&s, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
        assert!(
            r.track
                .iter()
                .all(|t| t.carrier_hz == dp.carrier || t.symbol == 0)
        );
        assert_eq!(r.tracked_final().carrier_hz, dp.carrier);
        assert!((r.tracked_final().br - 1200.0).abs() < 0.5);
    }

    #[test]
    fn autoreset_steps_back_to_the_entered_values() {
        let s = psk4(60_000);
        let dp = DemodParams {
            passes: 2,
            non_stop: true,
            ..off_params()
        };
        let r = demodulate(&s, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
        let b = r.pass_starts[1];
        let before = r.tracked_at(b - 1);
        assert!((before.carrier_hz - 1800.0).abs() < 1.0, "{before:?}");
        let at = r.tracked_at(b);
        assert_eq!((at.carrier_hz, at.br), (dp.carrier, dp.br));
        // Without AutoReset the loops carry over: no step.
        let dp = DemodParams {
            non_stop: false,
            ..dp
        };
        let r = demodulate(&s, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
        let at = r.tracked_at(r.pass_starts[1]);
        assert!((at.carrier_hz - 1800.0).abs() < 1.0, "{at:?}");
        // The symbols' frequency estimate is the tracked carrier.
        let last = r.symbols.last().unwrap();
        assert!((f64::from(last.freq_hz) - 1800.0).abs() < 1.0);
    }

    /// Complex QAM-32 at 24 kHz, 9600 Bd, carrier −433.6 Hz, RRC 0.35, 0.5 s; `imp(i, z)`
    /// impairs sample `i` (`z` the clean signal), then AWGN at `snr` dB over the band.
    fn qam32_burst(snr: f64, imp: impl Fn(usize, &[Complex32]) -> Complex32) -> Signal {
        qam_burst(sa_gen::Constellation::Qam32, snr, imp)
    }

    /// [`qam32_burst`] of another constellation. `snr` is over the full 24 kHz: Es/N0 is
    /// 10·log10(24000/9600) ≈ 4.0 dB higher.
    fn qam_burst(
        constellation: sa_gen::Constellation,
        snr: f64,
        imp: impl Fn(usize, &[Complex32]) -> Complex32,
    ) -> Signal {
        let sr = 24_000.0;
        let n = 12_000;
        let x = sa_gen::shaped(&sa_gen::ShapedParams {
            constellation,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: sr,
            carrier: -433.6,
            baud: 9600.0,
            len: n,
            amp: 0.3,
            complex: true,
            seed: 5,
        });
        let Samples::Complex(z) = &x else {
            panic!("complex")
        };
        let y: Vec<Complex32> = (0..n).map(|i| imp(i, z)).collect();
        Signal::new(
            sa_gen::add_awgn(&Samples::Complex(y.into()), snr, 6),
            sr,
            "q32",
        )
    }

    fn qam32_params(pll: PllSpeed) -> DemodParams {
        DemodParams {
            carrier: -433.6,
            br: 9600.0,
            kind: ConstellationKind::Qam32,
            pll,
            ..DemodParams::default()
        }
    }

    /// The lock decision without the cluster test (the rule before P-25's fix).
    fn old_lock(st: &DemodStats, c: &Constellation) -> bool {
        st.clock_locked
            && st.carrier_lock > CARRIER_LOCK_THRESHOLD
            && st.mer_dd_db >= noise_baseline(c).1 + LOCK_MER_MARGIN_DB
    }

    /// P-25: a clean QAM-32 at 20 dB is locked with resolved clusters (the PLL speeds of the
    /// CLI and the app).
    #[test]
    fn clean_qam32_is_locked_with_resolved_clusters() {
        let s = qam32_burst(20.0, |i, z| z[i]);
        for pll in [PllSpeed::Medium, PllSpeed::Fast] {
            let dp = qam32_params(pll);
            let r = demodulate(&s, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
            let st = r.stats;
            println!("clean {pll:?}: {st:?}");
            assert!(st.carrier_locked && st.clock_locked, "{pll:?}: {st:?}");
            assert!(st.cluster > 0.6, "{pll:?}: {st:?}");
            assert!((st.final_carrier_hz + 433.6).abs() < 2.0, "{st:?}");
        }
    }

    /// P-25: QAM-64 at Es/N0 ≈ 21 dB (and QAM-16 at ≈ 15 dB) still locks with the cluster
    /// test at both PLL speeds (Gaussian clusters at that MER: 0.53 / 0.54; the Fast PLL
    /// loses ≈ 2 dB on QAM-64: 0.375, under 0.4, hence [`CLUSTER_LOCK_THRESHOLD_QAM64`]).
    #[test]
    fn qam64_near_its_operating_point_is_locked() {
        for (c, kind, esn0) in [
            (sa_gen::Constellation::Qam64, ConstellationKind::Qam64, 21.0),
            (sa_gen::Constellation::Qam16, ConstellationKind::Qam16, 15.0),
        ] {
            let s = qam_burst(c, esn0 - 4.0, |i, z| z[i]);
            for pll in [PllSpeed::Medium, PllSpeed::Fast] {
                let dp = DemodParams {
                    kind,
                    ..qam32_params(pll)
                };
                let r = demodulate(&s, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
                let st = r.stats;
                println!(
                    "{kind:?} Es/N0 {esn0} {pll:?}: cluster {:.3} {st:?}",
                    st.cluster
                );
                assert!(
                    st.carrier_locked && st.clock_locked,
                    "{kind:?} {pll:?}: {st:?}"
                );
            }
        }
        // Its lower threshold still rejects a QAM-64 smeared by the carrier walk of
        // `smeared_qam32_is_not_locked`.
        let wander = qam_burst(sa_gen::Constellation::Qam64, 25.0, |i, z| {
            let t = i as f64 / 24_000.0;
            let ph = 0.9 * ((TAU * 20.0 * t).sin() + (TAU * 54.0 * t + 1.0).sin());
            z[i] * Complex32::from_polar(1.0, ph as f32)
        });
        for pll in [PllSpeed::Medium, PllSpeed::Fast] {
            let dp = DemodParams {
                kind: ConstellationKind::Qam64,
                ..qam32_params(pll)
            };
            let st = demodulate(&wander, &Selection::default(), &dp, &sa_dsp::no_progress)
                .unwrap()
                .stats;
            println!("QAM-64 wander {pll:?}: cluster {:.3} {st:?}", st.cluster);
            assert!(!st.carrier_locked, "{pll:?}: {st:?}");
            assert!(st.cluster < CLUSTER_LOCK_THRESHOLD_QAM64, "{pll:?}: {st:?}");
        }
    }

    /// P-25: strong frequency-selective two-path fading (an echo of 0.9 two symbols late
    /// whose phase turns at 3 Hz: a notch sweeping the band) or a carrier walk the loops
    /// cannot follow (up to ±1.8 rad of phase at 20 and 54 Hz) smears QAM-32 over the
    /// decision cells. On the walk the phase metric, the decision-directed MER and the clock
    /// pass (the old rule said "locked" at both PLL speeds, clusters 0.28 / 0.36); the cluster
    /// test does not. (The echo loses the clock as well.)
    #[test]
    fn smeared_qam32_is_not_locked() {
        let echo = qam32_burst(25.0, |i, z| {
            let d = 5; // two symbols at 2.5 samples per symbol
            let g = Complex32::from_polar(0.9, (TAU * 3.0 * i as f64 / 24_000.0) as f32);
            if i >= d { z[i] + z[i - d] * g } else { z[i] }
        });
        let wander = qam32_burst(25.0, |i, z| {
            let t = i as f64 / 24_000.0;
            let ph = 0.9 * ((TAU * 20.0 * t).sin() + (TAU * 54.0 * t + 1.0).sin());
            z[i] * Complex32::from_polar(1.0, ph as f32)
        });
        let c = Constellation::new(ConstellationKind::Qam32, 4);
        let mut old_said_locked = 0;
        for (name, s) in [("echo", &echo), ("wander", &wander)] {
            // At 9600 Bd Fast is capped (#27: B_n·T 0.02, twice Medium's); Hard is the
            // B_n·T 0.04 loop Fast was.
            for pll in [PllSpeed::Medium, PllSpeed::Fast, PllSpeed::Hard] {
                let dp = qam32_params(pll);
                let r = demodulate(s, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
                let st = r.stats;
                println!("{name} {pll:?}: old lock {}, {st:?}", old_lock(&st, &c));
                old_said_locked += usize::from(old_lock(&st, &c));
                assert!(!st.carrier_locked, "{name} {pll:?}: {st:?}");
                assert!(
                    st.cluster < CLUSTER_LOCK_THRESHOLD,
                    "{name} {pll:?}: {st:?}"
                );
            }
        }
        assert!(
            old_said_locked >= 2,
            "the walk must exercise the old false lock"
        );
    }

    /// The cluster radius is a quarter of the minimum point distance (unit-power
    /// constellations): QAM-16 2/√10, cross QAM-32 2/√20, QAM-64 2/√42, PSK-n 2·sin(π/n).
    #[test]
    fn min_distance_of_the_constellations() {
        let d = |k, n| Constellation::new(k, n).min_distance();
        assert!((d(ConstellationKind::Qam16, 4) - 2.0 / 10f32.sqrt()).abs() < 1e-5);
        assert!((d(ConstellationKind::Qam32, 4) - 2.0 / 20f32.sqrt()).abs() < 1e-5);
        assert!((d(ConstellationKind::Qam64, 4) - 2.0 / 42f32.sqrt()).abs() < 1e-5);
        let p8 = 2.0 * (std::f32::consts::PI / 8.0).sin();
        assert!((d(ConstellationKind::Psk, 8) - p8).abs() < 1e-5);
        assert_eq!(d(ConstellationKind::Psk, 1), 2.0);
    }

    /// P-41 / P-42: stored symbols map onto the record (also over two passes), a shown span
    /// gives the samples around it, and the statistics from a lead-in count only from
    /// `stats_at`.
    #[test]
    fn symbols_map_to_record_samples() {
        let s = psk4(80_000);
        let sel = Selection::default().with_time(8_000, 72_000);
        let p = DemodParams {
            carrier: 1800.0,
            br: 1200.0,
            pll: PllSpeed::Fast,
            ..DemodParams::default()
        };
        let r = demodulate(&s, &sel, &p, &sa_dsp::no_progress).unwrap();
        let n = r.symbols.len();
        assert!((r.samples_per_symbol(8000.0) - 8000.0 / 1200.0).abs() < 0.01);
        assert_eq!(r.sample_of(0, 8000.0), 8_000);
        assert_eq!(r.sample_of(n, 8000.0), 72_000);
        let mid = r.sample_of(n / 2, 8000.0);
        assert!(mid.abs_diff(40_000) <= 7, "{mid}");
        assert_eq!(r.segment_of((0, n), 8000.0), (8_000, 72_000));
        let (a, b) = r.segment_of((n / 4, n / 2), 8000.0);
        assert!(
            a.abs_diff(24_000) <= 7 && b.abs_diff(40_000) <= 7,
            "{a} {b}"
        );
        // Two passes: the second maps onto the same range; a span that wraps is cut at the
        // start of the pass of its last symbol.
        let p2 = DemodParams { passes: 2, ..p };
        let r2 = demodulate(&s, &sel, &p2, &sa_dsp::no_progress).unwrap();
        let k = r2.pass_starts[1];
        assert_eq!(r2.sample_of(k, 8000.0), 8_000);
        assert!(r2.sample_of(k + n / 2, 8000.0).abs_diff(40_000) <= 7);
        let (a, b) = r2.segment_of((k - 100, k + 120), 8000.0);
        assert_eq!(a, 8_000);
        assert!(b.abs_diff(8_000 + 800) <= 7, "{b}");
        // The span that ends exactly at the end of the first pass reaches the range end.
        assert_eq!(r2.segment_of((k - 120, k), 8000.0).1, 72_000);
        // Truncated: the clock loop's Br.
        let pt = DemodParams {
            max_symbols: 1000,
            ..p
        };
        let rt = demodulate(&s, &sel, &pt, &sa_dsp::no_progress).unwrap();
        assert!(rt.truncated);
        assert!((rt.samples_per_symbol(8000.0) - 8000.0 / 1200.0).abs() < 0.01);
        // Statistics from `stats_at`: the noisy lead-in does not count.
        let mut v = s.samples.as_real().unwrap().to_vec();
        let noise = sa_gen::add_awgn(&Samples::Real(vec![0.0f32; 20_000].into()), 0.0, 5);
        v[..20_000].copy_from_slice(&noise.as_real().unwrap()[..20_000]);
        let bad = Signal::new(v.into(), 8000.0, "t");
        let st = demod_stats_from(&bad, (0, 60_000), &p, 30_000, &sa_dsp::no_progress).unwrap();
        let all = demod_stats_from(&bad, (0, 60_000), &p, 0, &sa_dsp::no_progress).unwrap();
        assert!(st.carrier_locked && st.mer_db > 15.0, "{st:?}");
        assert!(st.mer_db > all.mer_db + 3.0, "{} {}", st.mer_db, all.mer_db);
        assert!(demod_stats_from(&bad, (0, 60), &p, 0, &sa_dsp::no_progress).is_err());
    }
}

#[cfg(test)]
mod eq_tests;
#[cfg(test)]
mod pp27c_tester_tests;
#[cfg(test)]
mod probe_tests;
