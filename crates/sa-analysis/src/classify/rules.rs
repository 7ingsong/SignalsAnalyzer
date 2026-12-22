//! K-1 / K-4 decision rules: the support of every class from the features and the tools, the
//! confidence model and the parameters of the report. The thresholds are physical (see the
//! comments) and were checked on synthetic signals and on labelled off-air recordings; none
//! is tied to a particular recording.
//!
//! # Envelope kurtosis `k = E|z|⁴/(E|z|²)²` (noise-corrected)
//! A constant envelope (FSK, MSK, CW) gives 1; linear modulations with pulse shaping 1.2–1.8
//! (rect PSK ≈ 1, RRC 0.35 QPSK ≈ 1.4–1.6, QAM-16 a bit more); the sum of many independent
//! carriers (OFDM, parallel tones) and noise 2; on/off gating `1/duty`; speech > 2.
//!
//! # Supports (0…1), caps and confirmations (K-4)
//! A class without its *specific confirmation* (last column) is a guess: its support is capped
//! at [`GUESS_CAP`] (0.45), so a wrong unconfirmed answer stays at or below 0.45.
//!
//! | class | defining evidence | cap | specific confirmation (above 0.45) |
//! |---|---|---|---|
//! | noise | in-band SNR < 4 dB and no tool found any structure | 0.8 | in-band SNR < 1 dB and the floor near the band within [`NOISE_FLOOR_RISE_DB`] of the record's floor (a raised floor is a signal filling the band) |
//! | CW | one line holds ≥ 50 % of the power above the floor (full at 90 %) | 0.9 | X^N "only a tone", or one line with ≥ 90 % of the power and a residual SNR < 3 dB; a steady envelope (corrected kurtosis ≤ [`CW_KC_MAX`]: not one keyed tone of an FSK) and no second AOF tone with ≥ [`SECOND_TONE_SHARE`] of the blocks (an FSK idling on its mark) |
//! | FSK-2 | AOF: exactly 2 tones (good blocks ≥ 25 %); ADP clock; constant envelope (× 0.3 when it varies); X^N FSK-like; tones ≥ Br/5 apart; ½ when within 1.5 Br of an X^N MSK pair | 0.95 | ADP clock, confidence ≥ 0.5; with an X^N PSK line also h a multiple of ½ (within 0.05), or AOF good in ≥ 90 % of the blocks with kurtosis ≤ 1.05, or two AOF tones ≥ 0.9 Br apart that each dwell ≥ [`TRANSITION_RUN_SYMBOLS`] of a symbol and each hold ≥ [`SECOND_TONE_SHARE`] of the blocks with the X^N carrier on one of them or halfway between (an FSK-2's line: X³ on an ITA-2's mark tone, X² between the tones of an FSK idling on mark); no tone at a PSK carrier dominating the AOF blocks (on the X^N carrier line with ≥ [`DWELL_RATIO`] × the blocks of any other tone, or a centred middle tone with ≥ 50 % of them); a −3 dB width ≤ 1.6 × the shift (h < 0.75); two tones that rest on dropped AOF tones ([`effective_aof`]) only when these are plain transitions ([`TRANSITION_RUN_CONFIRM_SYMBOLS`], [`TRANSITION_SHARE_CONFIRM`]) |
//! | MFSK | AOF: ≥ 3 tones on a grid (½ when most grid positions are empty; three tones ≥ 0.9 Br apart with no dominant tone are not damped as a PSK hump; a symmetric triple narrower than 0.4·Br is a hump with an X^N line or, without one, a non-constant envelope ≥ [`SHOULDER_KC`]), or a pseudo-OFDM comb with a near-constant envelope (not more than [`MFSK_COMB_MAX_TONES`] tones, nor many more and much closer tones than AOF resolved: a periodic keying's line spectrum, an idle RTTY), or (a guess) a C4FM-like X⁴ comb Br/8 off the centre with a constant envelope; ADP clock; the same damping as FSK-2, and ½ for a sweeping carrier | 0.9 | ADP clock, confidence ≥ 0.5, on a regular grid; with an X^N PSK line also a spacing a multiple of Br/2, or AOF good in ≥ 90 % of the blocks with kurtosis ≤ 1.05; no tone at a PSK carrier dominating the AOF blocks (on the X^N carrier line with ≥ [`DWELL_RATIO`] × the blocks of any other tone, or a centred middle tone with ≥ 50 % of them); weak AOF tones between a balanced pair are a two-tone keying's transitions ([`effective_aof`]); not when X^N's integer-index FSK line pair is on the outer AOF tones and every inner tone is off their Br/2 lattice (the two tones mixed by an echo) |
//! | MSK/GMSK | X^N line pair without a centre line, or 2 AOF tones with shift = Br/2; constant envelope | 0.9 | ADP (≥ 0.5) at the pair's Br or Br/2, kurtosis < 1.08, AOF's two tones, if resolved (good blocks ≥ 50 %), not more than 0.65 Br apart, no AOF tone at the carrier with ≥ 2× the blocks of every other tone (≤ 3 tones) (or shift = Br/2 against an ADP Br of confidence ≥ 0.7: h within 0.1 of ½ with a clock other than Envelope (MFSK or Square), within 0.05 with an Envelope clock, no dominant AOF tone at a PSK carrier, and the two tones explain the −3 dB width; half of ADP's Br is never used); MSK/OQPSK-like: the pair with ADP, kurtosis ≥ 1.16 and SNR ≥ 10 dB; neither when the pair lies on the clock lines k·Br of z² at ≤ [`CLOCK_FEW_SPS`] samples per symbol with a rect pulse's sinc nulls at the carrier ± Br or AOF good in fewer than [`PAIR_AOF_GOOD_MIN`] of the blocks (a rect PSK at 4–5 samples per symbol) |
//! | PSK | X^N n-Ary (high 0.85 / medium 0.65 / low 0.4; a π/4 line pair whose hump's channel-robust carrier is Br/8 from the line at least 0.65, labelled π/4-DQPSK — confirmed only from firm steep edges (quarter- and half-height midpoints within 0.01·Br) with kurtosis < 1.3, a guess from nulls or unfirm edges, a QPSK guess (carrier on the line) from firm edges with kurtosis ≥ 1.3; × 0.4 for a C4FM-like comb); MSK/OQPSK-like pair with a varying envelope | 0.9 | ADP's clock (≥ 0.5) agrees with the X^N Br (×1, ×2 or ×½, within 1 %; not ×½ when X^N's Br has at most [`CLOCK_FEW_SPS`] samples per symbol, where ADP at half of it is a subharmonic lock of a rect clock), the carrier is no tooth of an FM comb (sidelines within 4 dB of the line, a constant envelope) at least [`XN_OFF_CENTRE_BR`] off the band centre X^N measured nor half of a π/4 line pair the hump does not settle (π/4-DQPSK or a tilted QPSK), and the carrier is not on (or halfway between two) AOF tones of a grid ≥ 0.9 Br apart (≥ 3 tones, good blocks ≥ 50 %; X^N's Br when ADP is at twice it) that share the blocks (an MFSK), nor on (or halfway between) the two AOF tones of an FSK-2 ≥ 0.9 Br apart that both dwell half a symbol or longer; no weak envelope-only ADP clock (< [`ENVELOPE_CLOCK_MIN`]); and nothing else unsettles the line (`unsettled_line`: FSK tone lines in the plain spectrum, an X² line of an n-Ary ≥ 4, a strong X² pair about the carrier off the k·Br/4 grid, an X⁴ line of a PSK-8 (a clear one, or [`X4_COMB_LINES`] distinct comb positions of [`X4_COMB_DB`] or more: read as QPSK), a chosen line not clear and under [`WEAK_LINE_DB`], an offset ≥ [`XN_OFF_UNSETTLED_BR`] from the centre with a ±Br sideline within [`OFF_SIDE_DB`], a hump carrier off the line, an n-Ary 4 sideline within [`PI4_OPEN_DB`] with a flat envelope (π/4-DQPSK)); X^N's own clock pair at twice the Br it took from ADP, stronger than its ±Br sidelines, at few samples per symbol (a subharmonic lock); a weak X⁴ line whose equalized symbols keep rings that are not the same in every window (`QamEvidence::is_ambiguous`: a QAM or a QPSK through fading); an order outside [`STANDARD_PSK_ORDERS`] (PSK-3 / 6 / 16) without a high-confidence line (a PSK-16 reads as PSK-8) |
//! | QAM | X^N QAM hint (weak X⁴ line confirmed by the equalized constellation: `E|y|⁴`, the QAM fit, and the same rings in every window of 256 symbols unless the fit is strong), neither an FM comb's tooth off the centre nor a π/4 line pair | 0.7 | as PSK |
//! | CP-OFDM | Find CT + ADP for OFDM: reliable triangle 0.85, weak 0.4, no clock 0 (0.5 with Am ≥ 0.6) | 0.9 | ADP for OFDM: Reliable (or Weak) |
//! | multitone | pseudo-OFDM comb plausible (× 0.6 below 4 tones); or ≥ 4 steady lines with a varying envelope; × 0.4 when the comb spacing is a pulse / burst rate; × (1 − 0.8 · constant envelope); a confident Multitone grid (K-6, T-25): at least 0.6 + 0.3 · its confidence (× (1 − 0.8 · constant envelope) too unless it confirms) | 0.8 (0.9 with a confident grid) | the comb's keying rate clocked by ADP on the envelope (confidence ≥ 0.5, the same Br within 1 %), or a confident Multitone grid (on/off contrast, symbol boundaries, a median of ≥ 2 tones per symbol) with a corrected kurtosis above 1.40 (not one tone at a time: an MFSK, also through an echo; unequal parallel tones read lower than equal ones, 3 dB apart 1.44) |
//! | pulsed | ADP pulse-train PRF (0.75 with a low duty or kurtosis ≥ 3, else 0.45); short bursts with a low duty (0.4); LFM chirps of the centroid | 0.9 | ADP PRF with our own gating evidence, or linear sweeps in ≥ 25 % of the frames |
//! | noise-like | Gaussian envelope, flat top, no lines, no CP, no clock (one below bandwidth/20 counts half); a residual class | 0.45 | never |
//! | analog | no clock / line / tones / CP, and a 20 ms level spread ≥ 4 dB (speech; more with kurtosis ≥ 2.5) or AM sidebands | 0.6 | a carrier with mirror-symmetric sidebands (AM) on a fragment of at least 0.5 s whose envelope does not drop to the floor (dropouts in fewer than [`AM_DROPOUT_MAX`] of the short blocks: a keyed mark tone does; two AOF tones rule analog out anyway) |
//!
//! # Confidence
//! `conf = s·(1 − κ·min(1, s_rival/s))` with the rival that costs the most (κ = ½ for an
//! unrelated class, ¼ for a related one). "Unknown" leads when the best confidence is below
//! [`UNKNOWN_BELOW`], with at least that confidence so no class
//! listed after it shows more, and at most [`GUESS_CAP`] ("unknown" is no confirmed answer);
//! otherwise it is listed after the best class with `0.5·(1 − s_best)`.

use super::{Features, OfdmParams, OfdmReliability, Parameters, Ranked, SignalClass, Tools};
use crate::measure::Detector;

/// Below this best confidence the answer is "unknown".
pub const UNKNOWN_BELOW: f64 = 0.3;
/// K-4: highest support of a class without a specific confirmation (a guess).
pub const GUESS_CAP: f64 = 0.45;
/// K-4: an MSK from two AOF tones against ADP's envelope clock is confirmed only with h =
/// shift/Br within this of ½ (a clock other than Envelope, MFSK or Square, confirms the whole ±0.1).
const MSK_H_CONFIRM: f64 = 0.05;
/// K-4: shortest fragment, s, on which a carrier with mirror-symmetric sidebands confirms AM.
/// AM carries audio: 0.5 s holds 2 or more syllables of speech and 25 of the 20 ms level
/// blocks. A shorter fragment is averaged over a few coarse Welch segments (at least 7 of at
/// most a quarter of the fragment: 0.1 s gives 40 Hz bins), where the main lobe of a digital
/// signal (rect BPSK at 300 Bd, an FSK-2) reads as a "carrier" with symmetric "sidebands".
pub const AM_MIN_S: f64 = 0.5;
/// Rivalry factor against an unrelated class.
pub const RIVAL_UNRELATED: f64 = 0.5;
/// ADP name of the pulse-train periodicity kind.
const PULSE_KIND: &str = "pulse train PRF";

/// Median spacing of the spectral lines (at least 4 lines), Hz.
fn line_spacing(lines: &[super::features::SpecLine]) -> Option<f64> {
    if lines.len() < 4 {
        return None;
    }
    let mut f: Vec<f64> = lines.iter().map(|l| l.freq).collect();
    f.sort_by(f64::total_cmp);
    let mut d: Vec<f64> = f.windows(2).map(|w| w[1] - w[0]).collect();
    d.sort_by(f64::total_cmp);
    Some(d[d.len() / 2]).filter(|&x| x > 0.0)
}

/// Rivalry factor against a related class.
pub const RIVAL_RELATED: f64 = 0.25;

/// K-4: an X^N carrier at least this far (× Br) from the band centre the X^N tool measured
/// (its clock-feature centre, else the spectral centroid) may be no carrier of a PSK / QAM.
/// The carrier line of a linear modulation lies on the centre of its hump: within 0.08·Br on
/// PSK-2/4/8 and QAM-16 with RRC and rect pulses at 8000–22050 Hz, 0–20 dB, without
/// multipath (the worst a rect BPSK at 8000 Hz, 1200 Bd, whose sidelobes the Nyquist edge
/// cuts). Lines off the centre: a π/4 rotation per symbol (π/4-DQPSK, C4FM) puts the X⁴
/// lines at `4·Fc ± Br/2`, a "carrier" at Fc ± Br/8 (0.10–0.13·Br measured); an MFSK-4 with
/// h = ½ an X² line at a tone ±Br/4 (0.19–0.25·Br).
///
/// The offset alone demotes nothing: multipath moves the centre estimate of a real PSK by
/// 0.12–0.31·Br. An off-centre line loses the PSK confirmation only when it is a tooth of an
/// FM comb ([`XnOffset::fm_comb`]); a π/4 line pair ([`Pi4::Linear`]) names π/4-DQPSK.
pub const XN_OFF_CENTRE_BR: f64 = 0.09;
/// Offsets beyond this (× Br) are a broken centre estimate (a low-Br PSK whose clock-feature
/// centre is 1–7 Br away), not an FSK tone: the centre is then not used.
pub const XN_OFF_MAX_BR: f64 = 0.35;
/// A π/4 rotation's X⁴ line: the offset from the centre within this (× Br) of Br/8.
const PI4_TOL_BR: f64 = 0.035;
/// FM comb: both X^N sidelines (at the line ± Br) within this many dB of the line. A PSK's
/// sidelines are 6–45 dB under it without multipath; FSK / C4FM combs −4…+5 dB.
const COMB_SIDE_DB: f64 = 4.0;
/// FM comb: a constant envelope, corrected kurtosis below this (FSK / C4FM 0.97–1.02;
/// multipath PSK, whose X^N sidelines can look like a comb, 1.32–1.49).
const COMB_KC: f64 = 1.1;
/// [`Pi4::Linear`] and [`Pi4::Ambiguous`] need a corrected kurtosis below this: π/4-DQPSK
/// 0.83–1.24; a multipath / echo QPSK, whose centre estimate can land Br/8 off with lopsided
/// sidelines, 1.32–1.49 (also with firm hump edges Br/8 off: [`Pi4::Multipath`]).
const PI4_LINEAR_KC: f64 = 1.3;
/// The damping of AOF's FSK-2 / MFSK candidates under a confirmed π/4-DQPSK
/// ([`Pi4::Linear`]): its phase steps give AOF four "tones" (support up to the cap 0.45, which
/// held a clean RRC π/4-DQPSK at 0.42 through the rival penalty).
const PI4_AOF_DAMP: f64 = 0.3;

/// A tone at a PSK's carrier dominates the AOF blocks when it holds at least this many times
/// the blocks of every other tone: the dwell of a rect-pulse PSK between its phase steps
/// (rect PSK and OQPSK 1.6–85×; FSK / MFSK / C4FM tones share the blocks, ≤ 1.3×).
const DWELL_RATIO: f64 = 1.5;
/// K-4: X^N carrier offsets from the band centre (× Br) from this up to [`XN_OFF_MAX_BR`] are
/// neither a carrier on the centre (≤ 0.08·Br without multipath, ≤ 0.17·Br through the K-4
/// sweep's echoes, tilts and notches) nor a π/4 line (Br/8 ± [`PI4_TOL_BR`]): a sideline of
/// the X^N comb (the true carrier k·Br/N away) or a centre a notch moved. Either way the
/// carrier is not settled: no PSK / QAM confirmation.
pub const XN_OFF_UNSETTLED_BR: f64 = 0.19;
/// K-4: noise is confirmed only while the floor near the band lies less than this (dB) above
/// the record-wide floor ([`Features::floor_rise_db`]; white noise ≈ 0).
pub const NOISE_FLOOR_RISE_DB: f64 = 1.5;
/// AOF tones holding less than this share of the blocks of the strongest tone are transitions
/// (an echo or a tilt smears the keying of a two-tone FSK into weak in-between "tones"), not
/// symbols: a random MFSK alphabet gives every tone a comparable share.
const WEAK_TONE_SHARE: f64 = 0.25;
/// AOF's inner tones between X^N's FSK pair are transitions only below this share of the
/// blocks of the weaker extreme tone ([`effective_aof`]).
const INNER_TONE_SHARE: f64 = 0.5;
/// K-4: the hump's channel-robust carrier ([`super::hump`]) at least this far (× Br) from
/// X^N's line names another carrier (a PSK / QAM line is within 0.04·Br of it through the K-4
/// sweep's echoes, tilts and notches).
const HUMP_AGREE_BR: f64 = 0.06;
/// K-4: a QPSK line without hump edges whose stronger ±Br sideline is within this (dB) is
/// also a π/4-DQPSK's X⁴ line pair through a channel (single-path QPSK sidelines: 6–45 dB
/// under the line; a π/4-DQPSK pair 0 dB, tilted 7 dB).
const PI4_OPEN_DB: f64 = 7.0;
/// K-4: the π/4 reading of [`PI4_OPEN_DB`] is raised only below this corrected envelope
/// kurtosis: a π/4-DQPSK avoids the zero crossings and is flatter (1.0–1.26 through the K-4
/// sweep's channels, rarely more) than a QPSK (RRC 1.3–1.6 and more with multipath, whose
/// raised clock sidelines look like the pair).
const PI4_OPEN_KC: f64 = 1.3;
/// K-4: an X^N line [`XN_OFF_UNSETTLED_BR`] or more off the band centre is a comb tooth when
/// a ±Br sideline is within this (dB) of it (an MSK's X² pair −1…2.8 dB, a notched QPSK's comb
/// tooth 1.7 dB; the multipath BPSK / QPSK goldens 3.0–6.2 dB, a PSK-8 comb tooth 3.6 dB).
/// The two populations overlap: the threshold sits in a 0.5 dB gap between the multipath
/// golden at 3.0 dB (which must stay confirmed) and the comb teeth that were confidently
/// wrong (≤ 1.7 dB in the K-4 sweep's original failures); an MSK pair at 2.6–2.8 dB stays a
/// confident (wrong) PSK, and a sideline measured 0.5 dB differently flips the decision.
const OFF_SIDE_DB: f64 = 2.5;
/// K-4: an ADP clock from the envelope detector alone (not seen by the MFSK clock) below this
/// confidence confirms no PSK / QAM Br (a frame comb's line: an 8-PSK with 9.375 Hz frames
/// read at 0.67; PSK clocks in the K-4 sweep: 0.9–1.0, or seen by both detectors).
pub const ENVELOPE_CLOCK_MIN: f64 = 0.7;
/// K-4: AOF's tone runs ([`super::AofSummary::run_p25_s`]) whose lower quartile lasts at least
/// this many symbols of ADP's Br: no symbol lasts 1/Br, so ADP locked on a harmonic of the
/// keying rate (an ITA-2 at 50 Bd with 1.5 stop bits read at 300 Bd: 5.8). FSK / MFSK / MSK
/// in the K-4 sweep with ADP's Br right: 0.25–1.7; with ADP at 3 × or 11 × the Br: 2.7–3.4.
pub const KEYING_HARMONIC_MIN: f64 = 2.5;
/// K-4: [`KEYING_HARMONIC_MIN`] with AOF blocks of at most [`FINE_BLOCK_SYMBOLS`] of ADP's
/// symbol, where the runs are measured finely: one-symbol runs of random FSK / MSK data read
/// 1.14–1.16 symbols (50–300 Bd), the half-bit lattice of an ITA-2 with 1.5 stop bits read at
/// 2 × its rate 2.07–2.14.
pub const KEYING_HARMONIC_FINE: f64 = 1.75;
/// AOF block length (× ADP's symbol) up to which [`KEYING_HARMONIC_FINE`] applies (ITA-2 at
/// 45–100 Bd with ADP at 2 ×: 0.32–0.34; random 600 Bd at 8000 Hz: 0.6, 1200 Bd at 9600 Hz:
/// 1.0, whose one-symbol runs read up to 1.75 symbols).
const FINE_BLOCK_SYMBOLS: f64 = 0.4;
/// K-4: an ADP clock below this confidence, from one detector and not backed by X^N's MSK
/// line pair, confirms no FSK-2 / MSK whose shift is [`MSK_COMB_H`] × it but more than
/// [`MSK_COMB_H_TOL`] off ½ ([`weak_tone_clock`]): MSKs with ITA-2-like framed keying locked
/// on character-comb lines at 0.50–0.69 (h 0.47–0.54); random FSK / MSK data at 20 dB
/// 0.97–1.0. Random FSK / MFSK at a low SNR or through a channel also reads 0.57–0.69, with h
/// or the tone spacing / Br at 1, 1.5 or 2, so the guard needs the MSK-like shift.
pub const TONE_CLOCK_MIN: f64 = 0.7;
/// Range of shift / ADP's Br of [`TONE_CLOCK_MIN`]'s guard.
const MSK_COMB_H: (f64, f64) = (0.4, 0.6);
/// Distance of shift / ADP's Br from ½ beyond which a weak clock next to an MSK's Br is
/// suspect ([`TONE_CLOCK_MIN`]).
const MSK_COMB_H_TOL: f64 = 0.02;
/// Tolerance (× Br) of a line of another X^N order at the comb position of the chosen line.
const ORDER_LINE_TOL_BR: f64 = 0.02;
/// K-1: least prominence (dB) of an unclear X⁴ line of [`X4_COMB_LINES`] (noise peaks of
/// the X⁴ candidates of a PSK-8 through echoes and fading reach 13.6 dB).
const X4_COMB_DB: f64 = 14.0;
/// K-1: X⁴ lines (clear or not, each at least [`X4_COMB_DB`]) on distinct positions of the
/// comb `4·Fc + k·Br/2` (|k| ≤ 8) that unsettle a PSK-8 reading: a PSK-8 has no X⁴ line through any linear
/// channel, a QPSK through a strong echo leaves its comb there, its carrier line notched (a
/// QPSK at 2400 Bd through a one-symbol echo of 0.7 read a confirmed PSK-8 with three
/// 15–18 dB X⁴ lines, none clear).
const X4_COMB_LINES: usize = 2;
/// K-4: the support of the QAM guess listed next to the PSK guess when PSK or QAM is open
/// (`QamEvidence::is_ambiguous`), as a share of the PSK support: just under it, so the PSK
/// reading of the X^N line stays first.
const QAM_OPEN_SHARE: f64 = 0.95;
/// K-1: the PSK orders reported from an X^N line of medium (or low) confidence; another
/// order (PSK-3, PSK-6, PSK-16 — a first line at X³, X⁶ or X^16 that multipath, fading, a
/// line comb of periodic keying or the noise gave) needs a high-confidence line to be
/// confirmed, and a PSK-16 reads as the standard PSK-8 (its X^16 line is also a PSK-8's).
pub const STANDARD_PSK_ORDERS: [u32; 3] = [2, 4, 8];
/// K-1: least corrected envelope kurtosis of a linear modulation's hump read by AOF as a
/// centre and two shoulders when X^N has no line (an FSK's envelope is constant, ≈ 1.0).
const SHOULDER_KC: f64 = 1.15;
/// K-1: an X^N line that is not clear and under this prominence (dB) does not settle a PSK
/// (a QPSK under 2 Hz flat fading read a confirmed PSK-8 from an 8.3 dB X⁸ noise peak: the
/// fade spreads every line of `z^N` over ±N·fd).
const WEAK_LINE_DB: f64 = 10.0;
/// K-1: most tones of an MFSK alphabet read from a pseudo-OFDM comb with a constant envelope
/// (MFSK-64 / Olivia 64; Olivia's rare 128 / 256 tones are left to AOF): a longer comb is the
/// line spectrum of a periodic keying (an idling RTTY: lines at the character rate).
pub const MFSK_COMB_MAX_TONES: usize = 64;
/// Samples per symbol up to which a rect pulse puts unfolded clock lines `k·Br` into `z^N`
/// ([`at_clock_line`]).
const CLOCK_FEW_SPS: f64 = 6.0;
/// K-4: an X^N MSK line pair on the clock lines `k·Br` of `z²` at most [`CLOCK_FEW_SPS`]
/// samples per symbol is a rect PSK's (no MSK confirmation) when AOF is good in fewer than
/// this share of its blocks: an MSK's continuous phase keeps AOF good in 95–100 % of the
/// blocks from 6 dB (2400 Bd at 9600 / 12000 Hz, 1800 Hz; 35 % at 6 dB / 9600 Hz, where the
/// MSK is not confirmed anyway), a rect QPSK / PSK-8 at 4–5 samples per symbol steps its phase
/// in every block (52–64 % at 12–25 dB).
const PAIR_AOF_GOOD_MIN: f64 = 0.8;
/// K-4: inner AOF tones holding less than this share of the blocks of the weaker extreme tone
/// are passes between two tones ([`effective_aof`] (3)); an MFSK's inner symbols hold about as
/// many blocks as its outer ones.
const TRANSITION_TONE_SHARE: f64 = 0.25;
/// The classifier's AOF block with ADP's Br (confidence ≥ 0.5), in symbols:
/// `fsk::aof::default_params` makes it ⅓ of a symbol.
const AOF_BLOCK_SYMBOLS: f64 = 1.0 / crate::fsk::aof::DEFAULT_BLOCKS_PER_SYMBOL;
/// The classifier's AOF step in symbols: a quarter of [`AOF_BLOCK_SYMBOLS`] (1/12).
const AOF_STEP_SYMBOLS: f64 = AOF_BLOCK_SYMBOLS / crate::fsk::aof::DEFAULT_STEPS_PER_BLOCK as f64;
/// K-4: a tone whose long runs (90th percentile) last under this share of a symbol is a
/// transition, not a symbol ([`effective_aof`]); a symbol's run reads about 1.1–1.2 symbols.
/// A block and two steps, ½ (compared with `<`: at most two AOF points, see
/// [`TRANSITION_RUN_CONFIRM_SYMBOLS`]).
const TRANSITION_RUN_SYMBOLS: f64 = AOF_BLOCK_SYMBOLS + 2.0 * AOF_STEP_SYMBOLS;
/// K-4: a two-tone reading that rests on dropped tones ([`effective_aof`]) may still be
/// confirmed when every dropped tone's long runs (90th percentile) last at most this share of a
/// symbol and it holds less than [`TRANSITION_SHARE_CONFIRM`] of all AOF blocks: plain
/// transitions (FSK-2 through echoes, tilts, notches: 1/6–1/3 of a symbol, 4–8 % of the
/// blocks). Between this and [`TRANSITION_RUN_SYMBOLS`] the reading stays a guess; a rare
/// MFSK symbol lasts about 1.1 symbols.
///
/// Coupled to the classifier's AOF block: with ADP's Br (confidence ≥ 0.5) the block is a
/// third of a symbol and the step a quarter of the block (`fsk::aof::default_params`), and a
/// run of `n` points lasts `block + (n − 1)·step` — ⅓, 5/12, ½… of a symbol. One block and a
/// fifth of a step, 0.35, therefore means "a single AOF point" (a tone seen in one block only;
/// the fifth of a step is the margin for the block's rounding), and [`TRANSITION_RUN_SYMBOLS`]
/// (½, compared with `<`) "at most two points". The block is rounded to whole samples, so a
/// one-point run reads up to ⅓ + 0.5/sps of a symbol (sps: samples per symbol): just above
/// 0.35 where the block was rounded up near 25–30 samples per symbol, and the reading then
/// stays a guess. The block is at least 8 samples: below 24 samples per symbol it spans more
/// than ⅓ of a symbol (8000 Hz at 600 Bd: 0.6), no run is that short, and nothing is
/// confirmed this way. Both errors refuse rather than guess. A change of the block or step in
/// `default_params` must revisit both bounds.
const TRANSITION_RUN_CONFIRM_SYMBOLS: f64 = AOF_BLOCK_SYMBOLS + 0.2 * AOF_STEP_SYMBOLS;
/// K-4: share of all AOF blocks under which a dropped tone counts as a plain transition for
/// [`TRANSITION_RUN_CONFIRM_SYMBOLS`].
const TRANSITION_SHARE_CONFIRM: f64 = 0.1;

/// A confident Multitone grid confirms "Parallel multitone" only while the envelope's
/// one-tone-at-a-time measure (1 at kurtosis 1.2, 0 from 1.7 on) stays below this, i.e. a
/// corrected kurtosis above 1.40. Two tones in parallel with amplitudes a and b give
/// `1 + 2a²b²/(a² + b²)²`: 1.5 when equal and less when not (3 dB apart 1.44, 6 dB apart
/// 1.32), and more tones per symbol more; an MFSK through an echo of half its amplitude
/// reads about 1.32 (the echo is a second, weaker "tone"). The bound lies between the two:
/// unequal parallel pairs up to about 4 dB apart still confirm, an echoed MFSK does not.
const MULTITONE_ONE_TONE_MAX: f64 = 0.6;
/// Tolerance (× Br) of two plain-spectrum lines spaced a multiple of Br/2 (FSK tones).
const TONE_LINES_TOL_BR: f64 = 0.03;
/// K-4: AOF's second-strongest tone holding at least this share of all its blocks is a second
/// tone the signal switches to: no CW (an FSK idling on its mark, 85 % of the time, leaves
/// the space tone 15 % of the blocks).
const SECOND_TONE_SHARE: f64 = 0.1;
/// K-4: AM is confirmed only while fewer than this share of the short blocks drop to the
/// floor ([`Features::dropout_share`]): an AM carrier keeps its level (synthetic AM speech
/// 0 %), a keyed carrier does not (the mark tone of an FSK idling on mark 85 % of the time,
/// alone in the band, 10–15 %).
///
/// By design an AM through deep selective fading (an HF path whose carrier fades 12 dB or
/// more in 3 % of the blocks; the QSB of a carrier at 1 Hz, 90 % deep: 13 %) is therefore
/// no confirmed AM but a guess (≤ [`GUESS_CAP`]): the envelope cannot tell a deep fade from
/// keying, and a confident AM of a keyed mark tone is the worse error (K-4).
pub const AM_DROPOUT_MAX: f64 = 0.03;
/// K-4: a CW / carrier is confirmed only with a steady envelope, a corrected kurtosis up to
/// this: a carrier in noise reads 0.96–1.02 (−6…10 dB, 8000–48000 Hz); one tone line of an
/// FSK-2 at 0 dB that the automatic band isolated (h = 1, 1200 Bd: the tone is there half of
/// the time) 1.25.
///
/// QSB caveat: the corrected kurtosis's blocks last 40 / bandwidth, seconds for a lone
/// carrier, so a slow fading raises it (a carrier under QSB at 0.2–1 Hz, 50–90 % deep:
/// 1.20–1.78) and alone it refused such a carrier. The bound therefore applies to the smaller
/// of it and [`Features::kurtosis_normalised`] (the envelope over its own 0.1 s moving
/// average: 0.92–1.00 under that QSB, a keyed tone stays high), so only a keying (faster than
/// 0.1 s) withholds the confirmation; a fading so fast that it modulates within 0.1 s
/// (flutter of several Hz) still does.
pub const CW_KC_MAX: f64 = 1.12;
/// K-4: AOF's frequency track repeating with an image line's period
/// ([`super::AofSummary::track_period`]) at this autocorrelation or more, two or more AOF tones
/// (good blocks ≥ 50 %), no ADP clock (< 0.5) and no X^N line: an analog FM (facsimile /
/// SSTV) reading, when that period is the track's fundamental (at least the shortest image
/// line of [`super::TRACK_PERIOD_S`]) and a real peak ([`FM_PEAK_MARGIN`]). An FM facsimile
/// off-air (120 lines per minute) reads 0.86, a synthetic one 0.8–0.9. An ITA-2 idling on a
/// repeated character repeats too, but every character (0.15 s at 50 Bd, 1.5 stop bits):
/// its multiples inside the image range are no fundamental.
pub const FM_TRACK_MIN: f64 = 0.5;
/// K-4: the analog FM reading needs the fundamental period of the track
/// ([`super::track_period`]) to stand this much above the autocorrelation at half of it (a
/// real peak, not the slope of a shorter repetition).
pub const FM_PEAK_MARGIN: f64 = 0.15;
/// The label of the analog FM reading.
pub const FM_LABEL: &str = "Analog FM (fax-like)";
/// K-1 / K-4: the coherence of [`super::AofSummary::run_grid`] from which AOF's track is a
/// keying, not an image's frequency ([`keyed_runs`]): ITA-2 RTTY 0.97–1.0, the synthetic
/// facsimile 0.32–0.48.
pub const RUN_GRID_KEYED: f64 = 0.8;
/// K-4: the analog FM reading is confirmed from this autocorrelation of the frequency track.
pub const FM_TRACK_CONFIRM: f64 = 0.7;
/// K-4: FSK-2 / MFSK readings of a frequency track that repeats with an image line's period
/// are damped by this factor.
const FM_FSK_DAMP: f64 = 0.3;
/// K-4: the mirror symmetry of the gated sidebands ([`Features::sideband_symmetry`]) from
/// which a carrier is modulated (AM): no CW confirmation, an AM reading.
pub const SIDEBAND_SYMMETRY_MIN: f64 = 0.6;
/// K-4: X^N's plain-spectrum FSK pair replaces AOF's two tones in the parameters when each line
/// is within this share of the shift of an AOF tone: an integer-index FSK's tone lines are
/// exact, AOF's estimates are pulled towards the centre by noise (h = 1 at 0–3 dB: the shift
/// 6 % low).
const TONE_LINE_SNAP: f64 = 0.15;

/// AOF's tone set as the rules use it, and a note when it was reduced: tones that are the
/// transitions of a two-tone FSK through a channel are dropped, leaving the FSK's two tones —
/// (1) all but two tones hold less than [`WEAK_TONE_SHARE`] of the blocks of the strongest,
/// or (2) X^N found two plain-spectrum tones of an integer-index FSK ([`super::XnSummary::fsk_like`])
/// on AOF's extreme tones and every inner tone holds less than [`INNER_TONE_SHARE`] of the
/// blocks of either of them, or (3) AOF's extreme tones are its two strongest and every inner
/// tone holds less than [`TRANSITION_TONE_SHARE`] of the blocks of the weaker of them (the
/// passes between the tones of a biased FSK-2, 85 % mark: the space tone holds 14 % of the
/// mark's blocks, each in-between "tone" 7 % of the space tone's).
///
/// A tone's share of the blocks cannot tell a rare symbol from a transition (an MFSK-4 whose
/// inner symbols are sent a quarter as often as its outer ones), its dwell can: every dropped
/// tone must also be short-lived — its long runs ([`super::AofSummary::tone_run_p90_s`])
/// under [`TRANSITION_RUN_SYMBOLS`] of a symbol (ADP's Br with confidence ≥ 0.5, else of the
/// shorter of the two kept tones' long runs), the kept tones not. Without the runs nothing is
/// dropped.
pub(super) fn effective_aof(t: &Tools) -> Option<(super::AofSummary, Option<String>)> {
    reduce_aof(t).map(|(a, r)| (a, r.map(|r| r.note)))
}

/// A reduction of AOF's tone set by [`effective_aof`].
#[derive(Debug, Clone)]
pub(super) struct AofReduction {
    /// The evidence note naming the dropped tones.
    pub note: String,
    /// Every dropped tone is a plain transition ([`TRANSITION_RUN_CONFIRM_SYMBOLS`],
    /// [`TRANSITION_SHARE_CONFIRM`]): the two-tone reading may be confirmed.
    pub firm: bool,
}

/// [`effective_aof`] with the reduction's details.
pub(super) fn reduce_aof(t: &Tools) -> Option<(super::AofSummary, Option<AofReduction>)> {
    let a = t.aof.as_ref()?;
    let n = a.tones.len();
    if n < 3 || a.counts.len() != n {
        return Some((a.clone(), None));
    }
    let max = a.counts.iter().copied().max().unwrap_or(0) as f64;
    let strong: Vec<usize> = (0..n)
        .filter(|&i| a.counts[i] as f64 >= WEAK_TONE_SHARE * max)
        .collect();
    let pair_ends = t
        .harmonics
        .as_ref()
        .and_then(|x| x.fsk_like)
        .filter(|&(f1, f2)| {
            let tol = 0.05 * (f2 - f1).abs();
            let (lo, hi) = (a.tones[0], a.tones[n - 1]);
            // With a margin: an MFSK-3 / MFSK-4 with an integer h also has its outer tones as
            // plain-spectrum lines, and its inner tones comparable to them.
            let inner_fewer = (1..n - 1).all(|i| {
                (a.counts[i] as f64) < INNER_TONE_SHARE * a.counts[0].min(a.counts[n - 1]) as f64
            });
            (lo - f1.min(f2)).abs() <= tol && (hi - f1.max(f2)).abs() <= tol && inner_fewer
        });
    // FSK tones share the blocks: a pair with one tone at more than twice the other's blocks
    // is a carrier dwell, not two tones.
    let balanced = |i: usize, j: usize| {
        let (a, b) = (a.counts[i] as f64, a.counts[j] as f64);
        a.max(b) <= 2.0 * a.min(b)
    };
    let ends_min = a.counts[0].min(a.counts[n - 1]) as f64;
    let transitions_only =
        (1..n - 1).all(|i| (a.counts[i] as f64) < TRANSITION_TONE_SHARE * ends_min);
    let (keep, why) = if strong.len() == 2 && balanced(strong[0], strong[1]) {
        (
            strong,
            format!(
                "hold less than {:.0} % of the blocks of the strongest",
                100.0 * WEAK_TONE_SHARE
            ),
        )
    } else if let Some((f1, f2)) = pair_ends {
        (
            vec![0, n - 1],
            format!(
                "lie between the two plain-spectrum tones {f1:.1} / {f2:.1} Hz of X^N and hold \
                 less than half their blocks"
            ),
        )
    } else if transitions_only {
        (
            vec![0, n - 1],
            format!(
                "lie between AOF's two strongest tones and hold less than {:.0} % of the blocks of \
                 the weaker one",
                100.0 * TRANSITION_TONE_SHARE
            ),
        )
    } else {
        return Some((a.clone(), None));
    };
    // Dwell: a dropped tone's runs are short, a kept tone's are not (the 90th percentile of
    // each tone's runs: its long runs).
    let p90 = |i: usize| a.tone_run_p90_s.get(i).copied().flatten();
    let symbol = t
        .adp
        .as_ref()
        .filter(|d| d.confidence >= 0.5)
        .and_then(|d| d.br)
        .filter(|b| *b > 0.0)
        .map(|b| 1.0 / b)
        .or_else(|| {
            keep.iter()
                .map(|&i| p90(i))
                .collect::<Option<Vec<f64>>>()
                .and_then(|v| v.into_iter().reduce(f64::min))
        });
    let Some(symbol) = symbol else {
        return Some((a.clone(), None));
    };
    let short = |i: usize| p90(i).is_some_and(|m| m < TRANSITION_RUN_SYMBOLS * symbol);
    let dwell_ok = (0..n).all(|i| {
        if keep.contains(&i) {
            p90(i).is_some() && !short(i)
        } else {
            short(i)
        }
    });
    if !dwell_ok {
        return Some((a.clone(), None));
    }
    let dropped: Vec<String> = (0..n)
        .filter(|i| !keep.contains(i))
        .map(|i| format!("{:.1}", a.tones[i]))
        .collect();
    let total = a.counts.iter().sum::<usize>().max(1) as f64;
    let firm = (0..n).filter(|i| !keep.contains(i)).all(|i| {
        p90(i).is_some_and(|m| m <= TRANSITION_RUN_CONFIRM_SYMBOLS * symbol)
            && (a.counts[i] as f64) < TRANSITION_SHARE_CONFIRM * total
    });
    let mut r = a.clone();
    r.tones = keep.iter().map(|&i| a.tones[i]).collect();
    r.counts = keep.iter().map(|&i| a.counts[i]).collect();
    r.tone_run_p90_s = keep.iter().map(|&i| p90(i)).collect();
    r.spacing = Some(r.tones[1] - r.tones[0]);
    r.grid_n = Some(2);
    Some((
        r,
        Some(AofReduction {
            note: format!(
                "AOF: the tones {} Hz {why} and dwell under {:.0} % of a symbol: transitions of \
                 a two-tone keying through the channel, not symbols",
                dropped.join(" / "),
                100.0
                    * if firm {
                        TRANSITION_RUN_CONFIRM_SYMBOLS
                    } else {
                        TRANSITION_RUN_SYMBOLS
                    }
            ),
            firm,
        }),
    ))
}

/// Where X^N's carrier lies against the band centre the tool measured (only when X^N has its
/// own Br and the offset is at most [`XN_OFF_MAX_BR`]).
#[derive(Debug, Clone, Copy)]
struct XnOffset {
    /// X^N's carrier line, Hz.
    carrier: f64,
    /// The band centre, Hz.
    centre: f64,
    /// X^N's Br, Bd.
    br: f64,
    /// `(carrier − centre) / Br`.
    off: f64,
    /// X^N's line level, dB.
    line_db: Option<f64>,
    /// The sidelines at the line − Br and + Br, dB.
    sides_db: Option<(f64, f64)>,
    /// Corrected envelope kurtosis.
    kc: f64,
    /// The hump's carrier from its steep edges or sinc nulls (channel-robust).
    hump: Option<super::hump::Hump>,
}

impl XnOffset {
    /// At least [`XN_OFF_CENTRE_BR`] off the centre.
    fn off_centre(&self) -> bool {
        self.off.abs() >= XN_OFF_CENTRE_BR
    }

    /// The X^N line is a tooth of an FM comb: both sidelines within [`COMB_SIDE_DB`] of the
    /// line and a constant envelope (corrected kurtosis below [`COMB_KC`]).
    fn fm_comb(&self) -> bool {
        self.kc < COMB_KC
            && self
                .line_db
                .zip(self.sides_db)
                .is_some_and(|(l, (lo, hi))| lo >= l - COMB_SIDE_DB && hi >= l - COMB_SIDE_DB)
    }

    /// The carrier of a π/4 rotation: X^N's line moved Br/8 towards the centre (the line is
    /// exact; the centre estimate is off by up to 0.023·Br).
    fn pi4_carrier(&self) -> f64 {
        self.carrier - self.off.signum() * self.br / 8.0
    }
}

/// [`XnOffset`] of an X^N n-Ary line (`None` without a line, a centre or X^N's own Br, or
/// with an offset beyond [`XN_OFF_MAX_BR`]).
fn xn_offset(t: &Tools, kc: f64) -> Option<XnOffset> {
    let x = t.harmonics.as_ref()?;
    x.n_ary?;
    let (carrier, centre) = (x.carrier?, x.centre?);
    let br = x.br.filter(|b| b.is_finite() && *b > 0.0)?;
    let off = (carrier - centre) / br;
    (off.abs() <= XN_OFF_MAX_BR).then_some(XnOffset {
        carrier,
        centre,
        br,
        off,
        line_db: x.line_db,
        sides_db: x.sides_db,
        kc,
        hump: x.hump_carrier,
    })
}

/// What a π/4 rotation's X⁴ line (n-Ary 4, carrier Br/8 off the centre) says.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Pi4 {
    /// The X⁴ line pair `4·Fc ± Br/2` of a linear π/4-shifted QPSK (π/4-DQPSK): the sideline
    /// towards the centre (the pair's other line) within 4 dB of the line, and the hump's
    /// channel-robust carrier ([`super::hump`]) Br/8 from the line (within [`PI4_TOL_BR`]),
    /// not on it — from steep edges whose midpoints at two levels agree
    /// ([`super::hump::Hump::firm`]), with a single-path envelope (corrected kurtosis below
    /// [`PI4_LINEAR_KC`]). Confirmed as PSK, the carrier Br/8 from the line.
    Linear(super::hump::Hump),
    /// The same, but the hump's carrier comes from sinc nulls or from edges whose levels
    /// disagree: an echo about a symbol long puts ripple and notches ~Br/2 apart on a rect
    /// QPSK's hump that can fake it. Labelled π/4-DQPSK with the carrier Br/8 from the line,
    /// but a guess (not confirmed, so "Apply" asks); the evidence names the QPSK reading
    /// (carrier on the line) too.
    Likely(super::hump::Hump),
    /// Firm steep edges Br/8 from the line, but a multipath-like envelope (corrected kurtosis
    /// [`PI4_LINEAR_KC`] or more): a QPSK through a channel notching one band edge (a strong
    /// echo a few samples late) moves the hump's edges and the centre estimate Br/8 the same
    /// way. A QPSK guess with the carrier on the line, not confirmed, no QAM; the evidence
    /// names the π/4-DQPSK reading and its carrier.
    Multipath,
    /// The line pair without the hump's carrier, lopsided as a single path makes it (the
    /// outer sideline at least 6 dB under the line; RRC and rect π/4-DQPSK, 0–25 dB: 7–34
    /// dB) with a single-path envelope (corrected kurtosis below [`PI4_LINEAR_KC`]): a
    /// π/4-DQPSK, or a QPSK whose band a channel tilted
    /// (an echo one sample late moves the centre estimate Br/8 and skews the X⁴ sidelines the
    /// same way). The two differ only in where the pulse spectrum is centred; no π/4 label,
    /// no carrier move, no PSK confirmation and no QAM evidence.
    Ambiguous,
    /// A comb of X⁴ lines Br apart ([`XnOffset::fm_comb`]): a 4-level CPFSK with h = ¼, tones
    /// at ±Br/8 and ±3Br/8 (C4FM), whose phase also turns by ±π/4 or ±3π/4 per symbol.
    Fsk,
}

/// [`Pi4`] of the X^N line (`None`: no n-Ary 4 line Br/8 off the centre, or neither
/// signature).
fn pi4(o: Option<XnOffset>, t: &Tools) -> Option<Pi4> {
    let o = o?;
    let x = t.harmonics.as_ref()?;
    if x.n_ary != Some(4) || (o.off.abs() - 0.125).abs() > PI4_TOL_BR {
        return None;
    }
    let (line, (lo, hi)) = (o.line_db?, o.sides_db?);
    let (toward, away) = if o.off > 0.0 { (lo, hi) } else { (hi, lo) };
    if o.fm_comb() {
        Some(Pi4::Fsk)
    } else if toward >= line - 4.0 {
        // The hump's carrier must be π/4-DQPSK's (Br/8 from the line), not the line's. It does
        // not depend on the channel, so it also names a π/4-DQPSK through multipath (whose
        // outer sideline multipath can lift); without it the lopsided pair of a single-path
        // envelope is ambiguous, and anything else (a QPSK whose centre estimate multipath
        // moved) is left to the plain PSK rules.
        let pc = o.pi4_carrier();
        let at_pi4 = o.hump.filter(|h| {
            (h.carrier - pc).abs() <= PI4_TOL_BR * o.br
                && (h.carrier - o.carrier).abs() >= XN_OFF_CENTRE_BR * o.br
        });
        match at_pi4 {
            // Steep edges at two levels agreeing, and a single-path envelope: nothing an echo
            // could have faked.
            Some(h) if h.method == super::hump::HumpMethod::Edges && h.firm => {
                if o.kc < PI4_LINEAR_KC {
                    Some(Pi4::Linear(h))
                } else {
                    Some(Pi4::Multipath)
                }
            }
            Some(h) => Some(Pi4::Likely(h)),
            None if toward - away >= 6.0 && o.kc < PI4_LINEAR_KC => Some(Pi4::Ambiguous),
            None => None,
        }
    } else {
        None
    }
}

fn clamp01(x: f64) -> f64 {
    if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) }
}

fn rel_err(v: f64, want: f64) -> f64 {
    if want == 0.0 {
        f64::INFINITY
    } else {
        ((v - want) / want).abs()
    }
}

/// A tone spacing tied to Br: a multiple of Br/2 (h = ½, 1, 1½…) within 0.05 of h.
fn tied(spacing: f64, br: f64) -> bool {
    if !(br > 0.0 && spacing > 0.0) {
        return false;
    }
    let h2 = 2.0 * spacing / br;
    h2.round() >= 1.0 && (h2 - h2.round()).abs() <= 0.1
}

/// Classes whose evidence overlaps (one is a special case or a near neighbour of the other).
fn related(a: SignalClass, b: SignalClass) -> bool {
    use SignalClass::*;
    matches!(
        (a, b),
        (Fsk2, Msk)
            | (Msk, Fsk2)
            | (Psk, Qam)
            | (Qam, Psk)
            | (Msk, Psk)
            | (Psk, Msk)
            | (Ofdm, Multitone)
            | (Multitone, Ofdm)
            | (Noise, NoiseLike)
            | (NoiseLike, Noise)
            | (Fsk2, Mfsk)
            | (Mfsk, Fsk2)
    )
}

struct Cand {
    class: SignalClass,
    label: String,
    support: f64,
    evidence: Vec<String>,
    /// Rests on a specific confirmation (K-4); otherwise the support is capped at
    /// [`GUESS_CAP`].
    confirmed: bool,
}

fn psk_label(n: u32) -> String {
    match n {
        2 => "BPSK".into(),
        4 => "QPSK".into(),
        n => format!("PSK-{n}"),
    }
}

/// K-1: pseudo-OFDM's comb `p` is the line spectrum of a periodic keying, not an MFSK alphabet
/// (an RTTY idling on a repeated character: a comb at the character rate, 118 tones 6.67 Hz
/// apart at 50 Bd between and around its two tones): more tones than any MFSK alphabet
/// ([`MFSK_COMB_MAX_TONES`]); or AOF (good blocks ≥ 50 %) on one tone most of the time (an
/// idle LTRS on its mark tone: a 64-tone comb at 10 Hz with one AOF tone; an MFSK alphabet
/// moves between its tones); or many more tones than AOF's, much closer.
fn keying_comb(p: &super::PseudoSummary, aof: Option<&super::AofSummary>) -> bool {
    p.tones > MFSK_COMB_MAX_TONES
        || aof.filter(|a| a.good_fraction >= 0.5).is_some_and(|a| {
            a.tones.len() == 1
                || (a.tones.len() >= 2
                    && p.tones >= 2 * a.tones.len()
                    && a.spacing.is_some_and(|sp| sp >= 2.0 * p.spacing_hz))
        })
}

/// Supports of the classes, the ranked list with confidences and the parameters.
pub fn decide(f: &Features, t: &Tools) -> (Vec<Ranked>, Parameters) {
    let kc = f.kurtosis_corrected;
    // 1 for a constant envelope (k ≤ 1.1), 0 from 1.3 on (RRC PSK, QAM, OFDM).
    let const_env = clamp01((1.3 - kc) / 0.2);
    // Softer: one tone at a time (MFSK) rather than tones in parallel (k → 2).
    let one_tone = clamp01((1.7 - kc) / 0.5);
    // 1 for a Gaussian-like envelope (1.9 ≤ k ≤ 2.3).
    let gauss_env = clamp01((kc - 1.6) / 0.3) * clamp01((2.8 - kc) / 0.5);
    let adp = t.adp.as_ref();
    let adp_br = adp.and_then(|a| a.br);
    let adp_conf = adp.filter(|a| a.br.is_some()).map_or(0.0, |a| a.confidence);
    let adp_ev = |out: &mut Vec<String>| {
        if let Some(a) = adp {
            match a.br {
                Some(br) => out.push(format!(
                    "ADP: Br {br:.3} Bd, confidence {:.2} ({}{})",
                    a.confidence,
                    a.detector.map_or("?", Detector::name),
                    if a.both { ", both detectors" } else { "" }
                )),
                None => out.push(match a.periodicity {
                    Some((p, k)) => format!("ADP: no clock (strongest periodicity {p:.3} Hz, {k})"),
                    None => "ADP: no clock".into(),
                }),
            }
        }
    };
    let xn = t.harmonics.as_ref();
    let aof_eff = reduce_aof(t);
    let aof = aof_eff.as_ref().map(|(a, _)| a);
    let aof_reduction = aof_eff.as_ref().and_then(|(_, r)| r.clone());
    let aof_tones = aof
        .filter(|a| a.good_fraction >= 0.25)
        .map_or(0, |a| a.tones.len());
    // AOF's own tones (not the effective set) for the FSK pair of the plain spectrum.
    let raw_aof_tones: &[f64] = t.aof.as_ref().map_or(&[], |a| a.tones.as_slice());
    let ct = t.find_ct.as_ref();
    let ct_rel = ct.and_then(|c| c.reliability);
    let pseudo = t.pseudo.as_ref();
    let grid = t.multitone.as_ref().filter(|m| m.confident);
    let env_ev = format!(
        "envelope kurtosis {:.2} (raw {:.2}; 1 = constant, 2 = Gaussian)",
        kc, f.kurtosis
    );
    let mut c: Vec<Cand> = Vec::new();

    // Noise: nothing above the floor and no tool found structure.
    let structure = adp_conf >= 0.3
        || xn.is_some_and(|x| x.n_ary.is_some() || x.msk_like.is_some())
        || aof_tones >= 2
        || ct.is_some_and(|c| c.am >= 0.35)
        || !f.lines.is_empty();
    {
        let s = clamp01((4.0 - f.snr_db) / 4.0) * if structure { 0.3 } else { 1.0 };
        // The floor near the band well above the record's floor: the "noise" is a signal that
        // fills the band and its surroundings (a wideband PSK at 0–2 dB), not the floor.
        let raised = f.floor_rise_db >= NOISE_FLOOR_RISE_DB;
        let mut ev = vec![
            format!("in-band SNR {:.1} dB above the floor", f.snr_db),
            if structure {
                "but a tool found some structure".to_string()
            } else {
                "no clock, no lines, no tones, no CP".to_string()
            },
        ];
        if raised && s > 0.0 {
            ev.push(if f.flat_passband {
                format!(
                    "the floor near the band is {:.1} dB above the record's floor, and the band \
                     lies on a flat passband with steep skirts: receiver noise or the flat top of \
                     a wider signal",
                    f.floor_rise_db
                )
            } else {
                format!(
                    "the floor near the band is {:.1} dB above the record's floor: a signal \
                     filling the band at a low SNR, not only noise",
                    f.floor_rise_db
                )
            });
        }
        c.push(Cand {
            class: SignalClass::Noise,
            label: SignalClass::Noise.name().into(),
            support: s.min(0.8),
            evidence: ev,
            // Confirmed: no power above the floor at all (also against the record's floor), and
            // no tool found structure.
            confirmed: !structure && f.snr_db < 1.0 && !raised,
        });
    }

    // AOF (its own tones, before any reduction) switches between two or more tones: the
    // second-strongest holds at least SECOND_TONE_SHARE of the blocks.
    let second_tone = t
        .aof
        .as_ref()
        .filter(|a| a.good_fraction >= 0.25)
        .and_then(|a| {
            let total = a.counts.iter().sum::<usize>();
            let mut c = a.counts.clone();
            c.sort_unstable_by(|x, y| y.cmp(x));
            (a.tones.len() >= 2 && total > 0 && c.len() >= 2)
                .then(|| c[1] as f64 / total as f64)
                .filter(|&sh| sh >= SECOND_TONE_SHARE)
        });
    // CW.
    {
        // The line with its cluster (a slow fading's sidebands, QSB, spread the line over
        // a few Hz: its peak bin alone left them as a residual).
        let share = f.strongest_line_share.max(f.line_cluster_share);
        let residual = f.residual_snr_db.min(f.cluster_residual_snr_db);
        // Unmodulated: what is left without the lines is not above the floor's power.
        let mut s = clamp01((share - 0.5) / 0.4)
            * clamp01((f.snr_db - 3.0) / 6.0)
            * clamp01((6.0 - residual) / 6.0);
        let mut ev = Vec::new();
        if let Some(l) = f.lines.first() {
            ev.push(format!(
                "line at {:.3} Hz holds {:.0} % of the power above the floor",
                l.freq,
                100.0 * share
            ));
        }
        let tone_only = xn.is_some_and(|x| x.tone_only);
        if tone_only {
            s = s.max(0.85);
            ev.push("X^N: only a tone (nothing left after removing it)".into());
        }
        if adp_conf >= 0.5 {
            s *= 0.5;
            adp_ev(&mut ev);
        }
        if let Some(sh) = second_tone {
            ev.push(format!(
                "AOF: a second tone holds {:.0} % of the blocks: the signal switches between \
                 tones (an FSK idling on one of them), not a carrier",
                100.0 * sh
            ));
        }
        // Steady: the corrected kurtosis, or the one of the envelope normalised by its
        // moving average (a slow fading, QSB, raises the first, whose blocks are 40 / bandwidth
        // long — seconds for a carrier —, not the second; a keying raises both).
        let kn = f.kurtosis_normalised;
        let unsteady = kc.min(kn) > CW_KC_MAX;
        if unsteady && s > GUESS_CAP {
            ev.push(format!(
                "the envelope is not steady (corrected kurtosis {kc:.2}, normalised {kn:.2} > \
                 {CW_KC_MAX}): a keyed tone (one tone of an FSK in the band), not a carrier"
            ));
        }
        // Mirror-symmetric sidebands above the floor: a modulated carrier (AM), however light.
        let sidebands = f.sideband_symmetry >= SIDEBAND_SYMMETRY_MIN;
        if sidebands && s > 0.0 {
            ev.push(format!(
                "mirror-symmetric sidebands above the floor around the line ({:.2}): a \
                 modulated carrier (AM), not CW",
                f.sideband_symmetry
            ));
        }
        c.push(Cand {
            class: SignalClass::Cw,
            label: SignalClass::Cw.name().into(),
            support: s.min(0.9),
            evidence: ev,
            confirmed: (tone_only || (share >= 0.9 && residual < 3.0))
                && second_tone.is_none()
                && !unsteady
                && !sidebands,
        });
    }

    // FSK-2, MSK and MFSK from AOF.
    // FSK has a constant envelope: tones AOF finds in a varying envelope are a weak hint.
    let env_fsk = 0.3 + 0.7 * const_env;
    // An X^N MSK line pair (Br) explains narrow AOF tone sets (the two MSK tones, GMSK's
    // smeared frequency) unless they span much more than Br.
    let msk_pair_br = xn.and_then(|x| x.msk_like).map(|m| m.1);
    let xn_psk = xn.and_then(|x| x.n_ary.map(|n| (n, x.confidence.unwrap_or("low"))));
    let psk_strong = xn_psk.is_some_and(|(_, c)| c == "high");
    // X^N found a PSK carrier line (any confidence): AOF tones then need a spacing tied to Br
    // to be confirmed (the hump and shoulders of a near-constant-envelope PSK look like tones).
    let xn_line = xn_psk.is_some();
    // AOF resolves two tones (good blocks ≥ 50 %) more than 0.65 × the X^N line pair's Br
    // apart: an FSK-2 whose X^N pair is no MSK evidence (an FSK-2 with h 0.74 has an X⁴ pair
    // at its Br as well). Only the upper side: at a low SNR AOF under-measures an MSK's h
    // (0.33 at −3 dB), and an FSK-2 with h < 0.35 has no X² pair at its Br (the X⁴ pair of
    // h = ¼ gives shift / pair Br = ½).
    let aof_h_off_half = aof
        .filter(|a| aof_tones == 2 && a.good_fraction >= 0.5)
        .zip(msk_pair_br)
        .is_some_and(|(a, pb)| {
            let shift = (a.tones[1] - a.tones[0]).abs();
            pb > 0.0 && shift / pb > 0.65
        });
    // An MFSK with h ≥ 1 whose X^N "carrier" sits on one of its tones or halfway between two:
    // continuous phase leaves a discrete line on a tone (the middle one of MFSK-3) or, for an
    // even alphabet, an X² line at the centre between the middle tones; X^N reads it as a PSK
    // carrier and ADP's clock agrees. A PSK's tone at the carrier dominates the AOF blocks
    // (≥ DWELL_RATIO × every other tone, its dwell) and its shoulders are less than Br apart;
    // MFSK tones share the blocks and lie ≥ 0.9 Br apart (h ≥ 1, less AOF's error). Such a
    // grid confirms no PSK and is no PSK hump. `wide_fsk_grid`: the grid itself (≥ 3 tones,
    // good blocks ≥ 50 %, spacing ≥ 0.9 of a confident ADP Br, no dominant tone);
    // `fsk_grid_on_carrier`: X^N's carrier on one of its tones or halfway between two
    // neighbours.
    let grid_dominant = |a: &super::AofSummary, i: usize| {
        let count = |i: usize| a.counts.get(i).copied().unwrap_or(0);
        (0..a.tones.len()).all(|j| j == i || DWELL_RATIO * count(j) as f64 <= count(i) as f64)
    };
    // The grid's Br: ADP's (confidence ≥ 0.5), or X^N's when ADP locked on twice it (the PSK
    // confirmation accepts ADP at 2× the X^N Br: an MFSK-3 at 600 Bd with ADP at 1200 Bd).
    let grid_br = adp_br.filter(|_| adp_conf >= 0.5).map(|b| {
        xn.and_then(|x| x.br)
            .filter(|&xb| xb > 0.0 && rel_err(b, 2.0 * xb) <= 0.01)
            .unwrap_or(b)
    });
    let wide_grid = aof
        .filter(|a| aof_tones >= 3 && a.good_fraction >= 0.5)
        .and_then(|a| {
            let (Some(sp), Some(b)) = (a.spacing, grid_br) else {
                return None;
            };
            (sp >= 0.9 * b).then_some((a, sp))
        });
    let wide_fsk_grid =
        wide_grid.is_some_and(|(a, _)| !(0..a.tones.len()).any(|i| grid_dominant(a, i)));
    let fsk_grid_on_carrier = wide_grid.is_some_and(|(a, sp)| {
        xn.filter(|x| x.n_ary.is_some())
            .and_then(|x| x.carrier)
            .is_some_and(|fc| {
                (0..a.tones.len())
                    .any(|i| (a.tones[i] - fc).abs() <= 0.05 * sp && !grid_dominant(a, i))
                    || a.tones.windows(2).enumerate().any(|(i, w)| {
                        (0.5 * (w[0] + w[1]) - fc).abs() <= 0.05 * sp
                            && !grid_dominant(a, i)
                            && !grid_dominant(a, i + 1)
                    })
            })
    });
    // The two-tone case of the same: AOF's two tones at least 0.9 Br apart, both of them
    // symbols (the long runs of each, their 90th percentile, last TRANSITION_RUN_SYMBOLS of a
    // symbol or more: a rect PSK's shoulder "tone" is a phase step's transient), and X^N's
    // carrier on one of them or halfway between: the line an FSK-2 with an integer-like index
    // leaves (X³ on the mark tone of an ITA-2 with h 5.7, X² halfway between the tones of an
    // FSK idling on mark), not a PSK carrier — a PSK's carrier tone, if any, has short-lived
    // shoulders. The weaker tone must also hold SECOND_TONE_SHARE of the blocks (an FSK idling
    // on mark leaves its space tone 15 %): the run test alone passes a rect PSK's shoulder at
    // 13 samples per symbol, where the 8-sample AOF block makes one point 0.6 of a symbol (a
    // rect BPSK at 1800 Bd / 24000 Hz with its carrier tone in 95 % of the blocks).
    let fsk_pair_on_carrier = t
        .aof
        .as_ref()
        .filter(|a| a.tones.len() == 2 && a.good_fraction >= 0.5)
        .is_some_and(|a| {
            let (Some(b), Some(fc)) = (
                grid_br,
                xn.filter(|x| x.n_ary.is_some()).and_then(|x| x.carrier),
            ) else {
                return false;
            };
            let sp = a.tones[1] - a.tones[0];
            let near = |f: f64| (f - fc).abs() <= 0.05 * sp;
            let symbols = (0..2).all(|i| {
                a.tone_run_p90_s
                    .get(i)
                    .copied()
                    .flatten()
                    .is_some_and(|r| r * b >= TRANSITION_RUN_SYMBOLS)
            });
            let total = a.counts.iter().sum::<usize>();
            let weaker = a.counts.iter().copied().min().unwrap_or(0);
            let shared = total > 0 && weaker as f64 >= SECOND_TONE_SHARE * total as f64;
            sp >= 0.9 * b
                && (near(a.tones[0]) || near(a.tones[1]) || near(0.5 * (a.tones[0] + a.tones[1])))
                && symbols
                && shared
        });
    // X^N's carrier against the band centre it measured: off the centre and a tooth of an FM
    // comb it is no PSK carrier (an FSK tone, C4FM's X⁴ comb); off the centre by Br/8 with
    // the π/4 line pair it is π/4-DQPSK's. The offset alone (multipath) demotes nothing; see
    // XN_OFF_CENTRE_BR.
    let xn_off = xn_offset(t, kc);
    let pi4 = pi4(xn_off, t);
    let off_centre = xn_off.is_some_and(|o| o.off_centre() && o.fm_comb());
    // Labelled π/4-DQPSK (confirmed or a guess); the carrier Br/8 from the line.
    let pi4_linear = matches!(pi4, Some(Pi4::Linear(_) | Pi4::Likely(_)));
    // Not confirmed as PSK: the class (π/4-DQPSK or a QPSK through a channel) is open.
    let pi4_ambiguous = matches!(pi4, Some(Pi4::Ambiguous | Pi4::Likely(_) | Pi4::Multipath));
    let off_ev = xn_off.filter(|_| off_centre || pi4.is_some()).map(|o| {
        format!(
            "X^N: the carrier is {:+.3} × Br from the band centre {:.1} Hz: {}",
            o.off,
            o.centre,
            match pi4 {
                Some(Pi4::Linear(h)) => format!(
                    "the line pair 4·Fc ± Br/2 of a π/4 rotation per symbol (π/4-DQPSK); the \
                     hump's steep edges (two levels agreeing) put the carrier at {:.1} Hz",
                    h.carrier
                ),
                Some(Pi4::Multipath) => format!(
                    "the line pair 4·Fc ± Br/2 of a QPSK through a channel notching a band \
                     edge (multipath-like envelope; carrier on the line) — or of a π/4-DQPSK \
                     (carrier {:.1} Hz, where the hump's steep edges put it): a guess",
                    o.pi4_carrier()
                ),
                Some(Pi4::Likely(h)) => {
                    let why = match h.method {
                        super::hump::HumpMethod::Nulls => {
                            "sinc nulls, which an echo's notches can fake"
                        }
                        super::hump::HumpMethod::Edges => {
                            "edges whose levels disagree (echo ripple)"
                        }
                    };
                    format!(
                        "the line pair 4·Fc ± Br/2 of a π/4-DQPSK (carrier {:.1} Hz from the \
                         hump's {why}) — or a QPSK through an echo (carrier on the line, \
                         {:.1} Hz): a guess",
                        o.pi4_carrier(),
                        o.carrier
                    )
                }
                Some(Pi4::Ambiguous) => format!(
                    "the line pair 4·Fc ± Br/2 of a π/4-DQPSK (carrier {:.1} Hz) or a QPSK whose \
                     band a channel tilted (carrier on the line): the hump's edges do not tell, \
                     so the carrier stays on the line and nothing is confirmed",
                    o.pi4_carrier()
                ),
                Some(Pi4::Fsk) => "a comb of X⁴ lines with a constant envelope: a 4-level \
                                   CPFSK with h = ¼ (C4FM-like), not a PSK carrier"
                    .to_string(),
                None => "sidelines as strong as the line and a constant envelope: a tone of an \
                         FM comb, not the carrier of a PSK / QAM"
                    .to_string(),
            }
        )
    });
    if let Some(a) = aof.filter(|_| aof_tones >= 2) {
        let lo = a.tones.first().copied().unwrap_or(0.0);
        let hi = a.tones.last().copied().unwrap_or(0.0);
        let shift = hi - lo;
        // With an X^N PSK line, tones not spaced a multiple of Br/2 are confirmed only by a clean
        // FSK: AOF good in nearly every block and a constant envelope (C4FM, h ¼). The hump and
        // shoulders of a PSK (π/4-DQPSK, OQPSK) have bad blocks at the phase steps and dips.
        let fsk_clean = a.good_fraction >= 0.9 && kc <= 1.05;
        // A rect-pulse PSK dwells at its carrier between the phase steps: AOF puts a tone there
        // that dominates the blocks — on X^N's carrier line (at least DWELL_RATIO × the blocks of any
        // other tone), or (odd tone sets) the middle tone at the centre of the span (≥ 50 % of
        // all blocks). FSK tones share the blocks (X^N's spurious "carrier" of an FSK often sits
        // on one of its tones, so the position alone is no evidence). Rect PSK: 45–98 % of the
        // blocks on that tone, 1.6–85× the next one; FSK / MFSK / C4FM: 0.2–0.54, ≤ 1.2×.
        let rep_sp = rep_spacing(a);
        let count = |i: usize| a.counts.get(i).copied().unwrap_or(0);
        let total = a.counts.iter().sum::<usize>().max(1) as f64;
        let on_xn_carrier = xn_line
            && xn
                .and_then(|x| x.carrier)
                .is_some_and(|fc| dwell_tone(a, fc));
        let mid = a.tones.len() / 2;
        let odd_centre = a.tones.len() % 2 == 1
            && (a.tones[mid] - 0.5 * (lo + hi)).abs() <= 0.05 * rep_sp
            && count(mid) as f64 / total >= 0.5;
        let carrier_tone = on_xn_carrier || odd_centre;
        let spacing_ok = |sp: f64| {
            !carrier_tone
                && (!xn_line
                    || fsk_clean
                    || fsk_pair_on_carrier
                    || adp_br.is_some_and(|b| tied(sp, b)))
        };
        // Two tones of an FSK-2 / MSK explain a −3 dB width of at most ~1.5 × the shift
        // (h < 0.75); a wider hump means more tones than AOF resolved (the inner pair of an
        // MFSK-4 / C4FM at a low SNR) or a PSK hump (π/4-DQPSK).
        let w3 = f.occupied.map(|o| o.x3_db.1 - o.x3_db.0);
        let two_tones_explain =
            |h: Option<f64>| h.is_some_and(|h| h >= 0.75) || w3.is_none_or(|w| w <= 1.6 * shift);
        let mut ev = vec![format!(
            "AOF: {} tones {} (good blocks {:.0} %)",
            a.tones.len(),
            a.tones
                .iter()
                .map(|t| format!("{t:.1}"))
                .collect::<Vec<_>>()
                .join(" / "),
            100.0 * a.good_fraction
        )];
        if let Some(r) = &aof_reduction {
            ev.push(r.note.clone());
            if aof_tones == 2 && !r.firm {
                ev.push(format!(
                    "the two tones rest on AOF's reduced tone set and a dropped tone dwells \
                     {:.0} % of a symbol or longer, or holds {:.0} % of the blocks or more: a \
                     two-tone reading only, not confirmed",
                    100.0 * TRANSITION_RUN_CONFIRM_SYMBOLS,
                    100.0 * TRANSITION_SHARE_CONFIRM
                ));
            }
        }
        // Two tones only because tones were dropped: confirmed only when every dropped tone is
        // a plain transition (short and rare).
        let reduced = aof_reduction.as_ref().is_some_and(|r| !r.firm);
        adp_ev(&mut ev);
        ev.push(env_ev.clone());
        // ADP's clock at a harmonic of the keying rate confirms no FSK (its Br is wrong).
        let harmonic = keying_harmonic(t, f.sample_rate);
        if let Some((r, k, b)) = harmonic {
            ev.push(format!(
                "AOF: a quarter of the tone runs last {:.1} ms or longer, {r:.1} symbols of \
                 ADP's Br: ADP's clock is about {k} × the rate of a keying at about {b:.1} Bd, \
                 not the Br (no Br reported)",
                1000.0 * r / adp_br.unwrap_or(1.0)
            ));
        }
        // ADP's clock off the grid of the keyed runs (an ITA-2 idling on RY at 75 Bd / 850 Hz:
        // ADP at 35.0 Bd, a line of the 5 Hz two-character period): not the keying's Br.
        let off_grid_clock = clock_off_run_grid(t);
        if let Some((b, step)) = off_grid_clock {
            ev.push(format!(
                "AOF: the keyed runs lie on a grid of {:.2} ms (or a quarter of them is that \
                 short), and ADP's symbol is {:.2} of it — no whole or half step: a line of the \
                 keying's repetition, not the Br {b:.3} Bd (no Br reported)",
                1000.0 * step,
                1.0 / (b * step)
            ));
        }
        // A weak clock of one detector that no X^N line pair backs, a few % off twice the
        // shift of two tones about Br/2 apart: periodic keying (ITA-2-like characters) puts
        // lines at every multiple of the character rate, and ADP can lock on one of them next
        // to an MSK's Br (an MSK at 600 Bd with 7.5-bit characters read at 560 Bd = 7 × 80 Hz).
        let comb_h = adp_br.map(|b| shift / b).filter(|&h| {
            aof_tones == 2
                && (MSK_COMB_H.0..=MSK_COMB_H.1).contains(&h)
                && (h - 0.5).abs() > MSK_COMB_H_TOL
        });
        let weak_clock = comb_h.is_some() && weak_tone_clock(t);
        if let (true, Some(h)) = (weak_clock, comb_h) {
            ev.push(format!(
                "ADP: the clock is a weak line of one detector (confidence {adp_conf:.2} < \
                 {TONE_CLOCK_MIN}) that no X^N line pair backs, and the shift is {h:.3} × it — \
                 near, not at, the ½ of an MSK, whose Br is twice its shift: a comb line of \
                 periodic keying can give it, so it does not confirm the Br"
            ));
        }
        let fsk_like = xn.is_some_and(|x| x.fsk_like.is_some());
        if fsk_like {
            ev.push("X^N: FSK-like pair of tones in the plain spectrum".into());
        }
        let quality = if a.good_fraction >= 0.5 { 0.15 } else { 0.0 };
        let mut damp = if psk_strong && !fsk_grid_on_carrier && !fsk_pair_on_carrier && !off_centre
        {
            0.5
        } else {
            1.0
        };
        // A confirmed π/4-DQPSK (the X⁴ line pair and the hump's firm steep edges Br/8 from
        // the line, a single-path envelope): AOF's "tones" are the frequency excursions of its
        // ±π/4 / ±3π/4 phase steps (four of them, about ±Br/8 and ±3·Br/8 around the carrier),
        // explained as the hump and shoulders of a PSK are. Damped as those (× 0.4), and a
        // little more: the rival would otherwise hold a clean π/4-DQPSK (0.65) at the cap.
        if matches!(pi4, Some(Pi4::Linear(_))) {
            damp *= PI4_AOF_DAMP;
            ev.push(
                "the frequency excursions of a confirmed π/4-DQPSK's phase steps (X⁴ line pair, \
                 hump edges Br/8 from the line), not FSK tones"
                    .into(),
            );
        }
        // A sweeping carrier visits every frequency: AOF sees its extremes as tones.
        if f.chirp_share >= 0.25 {
            damp *= 0.5;
            ev.push(format!(
                "the frequency sweeps linearly in {:.0} % of the frames",
                100.0 * f.chirp_share
            ));
        }
        if let Some(pb) = msk_pair_br.filter(|&pb| shift <= 1.5 * pb && !aof_h_off_half) {
            damp *= 0.5;
            ev.push(format!(
                "tone span within 1.5 × the X^N MSK pair Br ({pb:.2} Bd)"
            ));
        }
        // Tones closer than a fifth of Br are not separate FSK tones (the spectrum of a
        // linear modulation seen by AOF).
        let gap = if aof_tones == 2 {
            shift
        } else {
            a.spacing.unwrap_or(shift / (a.tones.len() - 1) as f64)
        };
        if let Some(b) = adp_br.filter(|&b| gap < 0.2 * b) {
            damp *= 0.3;
            ev.push(format!(
                "tone spacing {gap:.1} Hz below Br/5 ({:.1} Hz)",
                b / 5.0
            ));
        }
        // Three tones around the X^N carrier of a PSK: the hump and its shoulders.
        let xn_fc = xn.filter(|x| x.n_ary.is_some()).and_then(|x| x.carrier);
        if a.tones.len() == 3 {
            let tol = adp_br.map_or(20.0, |b| (0.05 * b).max(20.0));
            let (d1, d2) = (a.tones[1] - a.tones[0], a.tones[2] - a.tones[1]);
            // … or a symmetric triple narrower than Br (the shoulders of a PSK hump; FSK
            // tones are at least ~Br/2 apart and rarely three).
            // Without an X^N line (a QPSK under fast flat fading) a non-constant envelope
            // tells the hump too: an FSK's is constant (K-1).
            let symmetric = (d1 - d2).abs() <= 0.15 * d1.max(d2)
                && adp_br.is_some_and(|b| d1.max(d2) < 0.4 * b)
                && (xn.is_some_and(|x| x.n_ary.is_some()) || kc >= SHOULDER_KC);
            let centred = xn_fc.is_some_and(|fc| (a.tones[1] - fc).abs() <= tol);
            // Tones ≥ 0.9 Br apart that share the blocks are an MFSK grid, not a hump and its
            // shoulders (an MFSK-3 with h ≥ 1 whose X^N line falls near its middle tone).
            if (centred || symmetric) && !fsk_grid_on_carrier && !wide_fsk_grid {
                damp *= 0.4;
                ev.push(
                    "3 tones: a centre and two shoulders narrower than Br (the spectrum of a PSK)"
                        .into(),
                );
            }
        }
        if aof_tones == 2 {
            let h = adp_br.map(|b| shift / b);
            // MSK is the FSK-2 with h = ½: shift = Br/2 for a credible Br (ADP with confidence
            // ≥ 0.7). Half of ADP's Br is not tried: it turns every h = ¼ (an FSK-2, or the
            // shoulders of a PSK hump) into h = ½, and X^N, given a confident Br, does not
            // report a pair at half of it. An MSK on which ADP locks at 2·Br is therefore
            // reported as FSK-2 with h ≈ ¼ (K-4: a known recall loss). The X^N Br of an n-Ary
            // line is not used: on an FSK it is a spurious line.
            let msk_br =
                adp_br.filter(|&b| adp_conf >= 0.7 && b > 0.0 && (shift / b - 0.5).abs() <= 0.1);
            let narrow = two_tones_explain(h);
            if !narrow {
                ev.push(
                    "the −3 dB band is wider than 1.6 × the shift: more tones than AOF resolved, \
                     or a PSK hump"
                        .into(),
                );
            }
            if carrier_tone {
                ev.push(
                    "a tone at the carrier holds most AOF blocks: the dwell of a rect-pulse PSK"
                        .into(),
                );
            }
            let msk_h = msk_br.is_some() || (msk_pair_br.is_some() && !aof_h_off_half);
            // The X⁴ comb of a 4-level CPFSK (C4FM-like) and a band two tones do not explain:
            // AOF resolved the inner pair of an MFSK-4, the MFSK-4 guess goes first.
            let comb4 = pi4 == Some(Pi4::Fsk) && !narrow;
            if comb4 {
                ev.push("the X⁴ comb of a 4-level CPFSK: more than two tones".into());
            }
            let s = (0.45 + quality + 0.3 * adp_conf + if fsk_like { 0.15 } else { 0.0 })
                * env_fsk
                * damp
                * if msk_h { 0.6 } else { 1.0 };
            // Below the MFSK-4 guess from the comb (support GUESS_CAP · (½ + ½ · ADP's conf.)).
            let s = if comb4 {
                s.min(0.8 * GUESS_CAP * (0.5 + 0.5 * adp_conf))
            } else {
                s
            };
            if let Some(h) = h {
                ev.push(format!("shift {shift:.1} Hz, h = shift/Br = {h:.2}"));
            }
            c.push(Cand {
                class: SignalClass::Fsk2,
                label: "FSK-2".into(),
                support: s.min(0.95),
                evidence: ev.clone(),
                confirmed: adp_conf >= 0.5
                    && spacing_ok(shift)
                    && narrow
                    && harmonic.is_none()
                    && off_grid_clock.is_none()
                    && !weak_clock
                    && !reduced,
            });
            // A shift of 0.4 to 0.6 Br is a candidate (filtering moves the AOF tones). The envelope
            // of a constant-envelope FSK has only weak transients, and ADP may lock on 3·Br of a
            // slow FSK (h ≈ 0.6): an Envelope clock confirms only h within MSK_H_CONFIRM of ½.
            if let Some(b) = msk_br {
                let s = (0.5 + 0.3 * adp_conf) * (0.6 + 0.4 * const_env) * damp;
                let mut ev2 = ev.clone();
                ev2.push(format!(
                    "shift = {:.2} × Br {b:.2} Bd ≈ ½: minimum shift keying",
                    shift / b
                ));
                c.push(Cand {
                    class: SignalClass::Msk,
                    label: "MSK/GMSK".into(),
                    support: s.min(0.9),
                    evidence: ev2,
                    confirmed: narrow
                        && !carrier_tone
                        && harmonic.is_none()
                        && off_grid_clock.is_none()
                        && !weak_clock
                        && !reduced
                        && ((shift / b - 0.5).abs() <= MSK_H_CONFIRM
                            || adp.and_then(|a| a.detector) != Some(Detector::Envelope)),
                });
            }
        } else {
            let n = a.grid_n.unwrap_or(a.tones.len()).max(a.tones.len());
            let s = (0.45 + if a.tones.len() >= 4 { 0.1 } else { 0.0 } + quality + 0.25 * adp_conf)
                * env_fsk
                * damp
                // Most grid positions empty: the tones are not one MFSK alphabet.
                * if 2 * a.tones.len() < n { 0.5 } else { 1.0 };
            if let Some(sp) = a.spacing {
                ev.push(format!("grid: {n} positions, spacing {sp:.2} Hz"));
            }
            if let Some((lines, step)) = xn.and_then(|x| xn_tone_comb(x, &a.tones)) {
                ev.push(format!(
                    "X^N: a regular comb of lines at {} Hz (step {step:.2} Hz) on AOF's tones: \
                     the tones of a continuous-phase keying, exact where AOF's are pulled \
                     towards the centre",
                    lines
                        .iter()
                        .map(|l| format!("{l:.1}"))
                        .collect::<Vec<_>>()
                        .join(" / ")
                ));
            }
            if carrier_tone {
                ev.push(
                    "a tone at the carrier holds most AOF blocks: the dwell of a rect-pulse PSK"
                        .into(),
                );
            }
            // X^N's plain-spectrum line pair of an integer-index FSK on AOF's outer tones, and
            // no inner tone a multiple of Br/2 from them: the inner "tones" are the two
            // tones mixed (an echo of the previous symbol under the current one pulls AOF's
            // estimate towards it for the whole overlap), not symbols of an MFSK — whose tones
            // on a Br/2 lattice keep the outer pair's lines.
            let off_lattice_pair = a.tones.len() >= 3
                && xn.and_then(|x| x.fsk_like).is_some_and(|(f1, f2)| {
                    let tol = 0.05 * shift;
                    (lo - f1.min(f2)).abs() <= tol && (hi - f1.max(f2)).abs() <= tol
                })
                && adp_br.filter(|_| adp_conf >= 0.5).is_some_and(|b| {
                    a.tones[1..a.tones.len() - 1]
                        .iter()
                        .all(|&t| !tied(t - lo, b))
                });
            if off_lattice_pair {
                ev.push(
                    "X^N's integer-index FSK line pair is on the outer tones, every inner tone \
                     is off its Br/2 lattice: mixes of the two tones (an echo), not confirmed"
                        .into(),
                );
            }
            c.push(Cand {
                class: SignalClass::Mfsk,
                label: format!("MFSK-{n}"),
                support: s.min(0.9),
                evidence: ev,
                // Confirmed: an ADP clock and a regular grid (no PSK hump with its shoulders)
                // whose spacing passes `spacing_ok`.
                confirmed: adp_conf >= 0.5
                    && a.spacing.is_some_and(spacing_ok)
                    && harmonic.is_none()
                    && off_grid_clock.is_none()
                    && !off_lattice_pair,
            });
        }
    } else if let Some((f1, f2)) = xn.and_then(|x| x.fsk_like) {
        let mut ev = vec![format!(
            "X^N: FSK-like tones {f1:.1} / {f2:.1} Hz in the plain spectrum"
        )];
        adp_ev(&mut ev);
        c.push(Cand {
            class: SignalClass::Fsk2,
            label: "FSK-2".into(),
            support: ((0.4 + 0.3 * adp_conf) * env_fsk).min(0.8),
            evidence: ev,
            confirmed: adp_conf >= 0.5,
        });
    }

    // MSK / OQPSK-like X^N pair.
    if let Some((fc, br, t1, t2)) = xn.and_then(|x| x.msk_like) {
        // A confident ADP clock (≥ 0.5) at the pair's Br, or at Br/2 (the OQPSK symbol rate).
        // Not at 2·Br: X⁴ of an FSK-2 with h = ¼ has a pair at Br/2, and a weak ADP Br would
        // then "agree" with it.
        let agree = adp_conf >= 0.5
            && adp_br.is_some_and(|b| [br, 0.5 * br].iter().any(|&r| rel_err(b, r) < 0.02));
        // Rect OQPSK dwells at the carrier between its ±90° steps: AOF has a tone there (with
        // two shoulders: at most 3 tones); MSK's tones are at ±Br/4. A GMSK / GFSK smears its
        // frequency over many AOF tones, one of which may fall near the carrier. As for FSK the
        // carrier tone must dominate (≥ 2× the blocks of every other tone): a GMSK with a low
        // BT (0.25) gives AOF three balanced tones with the middle one at the carrier, a rect
        // OQPSK a carrier tone with 3× or more the blocks of its shoulders.
        let carrier_dwell = aof
            .filter(|a| aof_tones >= 2 && a.tones.len() <= 3)
            .is_some_and(|a| {
                let count = |i: usize| a.counts.get(i).copied().unwrap_or(0);
                (0..a.tones.len()).any(|i| {
                    (a.tones[i] - fc).abs() <= 0.04 * br
                        && count(i) > 0
                        && (0..a.tones.len()).all(|j| j == i || 2 * count(j) <= count(i))
                })
            });
        // A rect PSK at a few samples per symbol (Br = the pair's Br) puts clock lines k·Br into
        // z² (the analytic signal's spectrum spills over 0 Hz / the Nyquist frequency); at a
        // carrier of (2m + 1)·Br/4 (1800 Hz at 2400 Bd) two of them are exactly an MSK's X²
        // pair 2·Fc ± Br/2. What tells them apart: a rect pulse's sinc nulls at Fc ± Br (one
        // may lie beyond 0 Hz / the Nyquist frequency; an MSK's are at ±0.75·Br), or AOF's
        // blocks — an MSK's phase is continuous, so nearly every block is good, while a rect
        // PSK steps its phase every symbol (at 4–5 samples per symbol every AOF block holds a
        // step). See PAIR_AOF_GOOD_MIN.
        let rect_pulse = xn.is_some_and(|x| x.pair_sinc_nulls)
            || t.aof
                .as_ref()
                .is_some_and(|a| a.good_fraction < PAIR_AOF_GOOD_MIN);
        let rect_clock_pair = rect_pulse
            && br > 0.0
            && f.sample_rate / br <= CLOCK_FEW_SPS
            && [t1, t2]
                .iter()
                .all(|&t| at_clock_line(2.0 * t, br, f.sample_rate, fc, true));
        let base = if agree {
            0.6 + 0.25 * adp_conf.max(0.5)
        } else if adp.is_some() && adp_br.is_none() {
            // ADP saw no clock at all: the pair alone.
            0.5
        } else {
            0.6
        };
        let mut ev = vec![format!(
            "X^N: line pair {t1:.1} / {t2:.1} Hz without a centre line, carrier {fc:.1} Hz, Br {br:.2} Bd"
        )];
        adp_ev(&mut ev);
        ev.push(env_ev.clone());
        // MSK and GMSK keep a constant envelope (k ≈ 1.0–1.05 after the noise correction);
        // band-limited OQPSK dips at every half-symbol (k ≈ 1.15–1.2). From k = 1.08 on the
        // pair is more and more "OQPSK-like", fully from 1.16.
        let oq = clamp01((kc - 1.08) / 0.08);
        let mut ev_msk = ev.clone();
        if carrier_dwell {
            ev_msk.push(
                "an AOF tone at the carrier: the dwell of a rect OQPSK, not MSK's ±Br/4".into(),
            );
        }
        if aof_h_off_half {
            ev_msk.push(
                "AOF's two tones are more than 0.65 × the pair Br apart: an FSK-2, not MSK".into(),
            );
        }
        let rect_ev = format!(
            "the pair lies on the clock lines k·Br of z² at {:.1} samples per symbol, and {}: \
             the clock lines of a rect PSK at {br:.1} Bd, not an MSK",
            f.sample_rate / br.max(1e-9),
            if xn.is_some_and(|x| x.pair_sinc_nulls) {
                format!(
                    "the spectrum has a rect pulse's sinc nulls at {fc:.1} ± {br:.1} Hz (an MSK's are at ±0.75·Br)"
                )
            } else {
                format!(
                    "AOF is good in only {:.0} % of the blocks (an MSK's phase is continuous: \
                     {:.0} % or more)",
                    100.0 * t.aof.as_ref().map_or(0.0, |a| a.good_fraction),
                    100.0 * PAIR_AOF_GOOD_MIN
                )
            }
        );
        if rect_clock_pair {
            ev_msk.push(rect_ev.clone());
        }
        c.push(Cand {
            class: SignalClass::Msk,
            label: "MSK/GMSK".into(),
            support: (base * (0.6 + 0.4 * const_env) * (1.0 - 0.6 * oq)).min(0.9),
            evidence: ev_msk,
            // Inside the OQPSK ramp both labels are guesses. A rect-pulse OQPSK with a constant
            // envelope is otherwise as close to MSK as the classifier can see.
            confirmed: agree && oq <= 0.0 && !carrier_dwell && !aof_h_off_half && !rect_clock_pair,
        });
        let mut ev2 = ev;
        ev2.push("the envelope is not constant: OQPSK cannot be excluded".into());
        if rect_clock_pair {
            ev2.push(rect_ev);
        }
        c.push(Cand {
            class: SignalClass::Psk,
            label: "MSK/OQPSK-like".into(),
            support: (base * 0.8 * (1.0 - const_env).max(oq)).min(0.7),
            evidence: ev2,
            // The envelope tells OQPSK from MSK only at a good SNR.
            confirmed: agree && oq >= 1.0 && f.snr_db >= 10.0 && !rect_clock_pair,
        });
    }

    // PSK / QAM from X^N.
    if let Some(x) = xn {
        let br_ok = x.br.is_some() || adp_conf >= 0.5;
        // K-4 confirmation: ADP's clock (confidence ≥ 0.5) agrees with the X^N Br, its double
        // (OQPSK, MSK-like line spacing) or its half (X^N's sidelines at 2·Br: a QPSK at
        // 300 Bd through multipath read at 600 Bd) within 1 %. Not with the half when X^N's Br
        // has at most CLOCK_FEW_SPS samples per symbol: there ADP at half of it is a
        // subharmonic lock (a rect BPSK at 2400 Bd sampled at 9600 Hz, 4 samples per symbol,
        // read at 1200 Bd by the envelope detector), and either Br may be the wrong one.
        let few_sps = |xb: f64| xb > 0.0 && f.sample_rate / xb <= CLOCK_FEW_SPS;
        let adp_half = adp_conf >= 0.5
            && adp_br
                .zip(x.br)
                .is_some_and(|(b, xb)| few_sps(xb) && ((b - 0.5 * xb) / (0.5 * xb)).abs() <= 0.01);
        let br_confirmed = adp_conf >= 0.5
            && !adp_half
            && adp_br.is_some_and(|b| {
                x.br.is_none_or(|xb| {
                    [xb, 2.0 * xb, 0.5 * xb]
                        .iter()
                        .any(|&r| r > 0.0 && ((b - r) / r).abs() <= 0.01)
                })
            });
        // A weak clock from the envelope detector alone: periodic data (a frame's preamble and
        // probes) puts envelope lines at every multiple of the frame rate, and ADP can lock on
        // one of them (an 8-PSK at 2400 Bd with 9.375 Hz frames read at 1387.5 Bd = 148
        // frame lines). X^N's sidelines at ±Br sit on the same comb, so X^N agreeing with it
        // confirms nothing.
        let weak_env_clock = weak_envelope_clock(t) && br_confirmed;
        // AOF's tones are FSK-like evidence against the PSK, unless one of them is the dwell of
        // a rect-pulse PSK on X^N's carrier.
        let fsk_seen = aof_tones >= 2
            && aof.is_some_and(|a| {
                a.good_fraction >= 0.5 && !x.carrier.is_some_and(|fc| dwell_tone(a, fc))
            })
            && const_env >= 0.75
            && !psk_strong;
        // An FM comb's tooth or the π/4 line pair (confirmed or not) is no QAM evidence (the
        // weak X⁴ line of a π/4-DQPSK at a low SNR is Br/8 off with a QAM hint).
        let qam = x.qam_hint && !off_centre && !pi4_linear && !pi4_ambiguous;
        // K-4: what else the tools saw must fit the chosen line; each misfit withholds the
        // PSK / QAM confirmation (its carrier or class is not settled) and is named.
        let Unsettled {
            reasons: mut unsettled,
            x4_rules_out_psk8,
        } = unsettled_line(
            f,
            x,
            raw_aof_tones,
            xn_off,
            pi4,
            adp_br.filter(|_| adp_conf >= 0.5),
        );
        // K-4: a weak X⁴ line whose equalized symbols keep rings, only not the same in every
        // window (a QAM through slow fading — or a QPSK through it): PSK or QAM is open.
        if let Some(e) = x.qam_unsettled.filter(|_| !qam) {
            unsettled.push(format!(
                "X^N: the equalized symbols keep rings (E|y|^4 {:.2}, lower decile over windows \
                 of {} symbols {:.2}, spread {:.2}; QAM vs QPSK fit {:+.3}/symbol) that are not \
                 the same in every window: a QAM or a QPSK through a fading channel — PSK or \
                 QAM is not settled",
                e.k4,
                crate::involution::QAM_WINDOW_SYMBOLS,
                e.k4_low,
                e.k4_spread,
                e.llr
            ));
        }
        // An integer-index FSK's tones in the plain spectrum are evidence for the FSK, not only
        // against this line: the PSK / QAM support is halved (an ITA-2 with h = 9, read at a
        // harmonic of its keying rate, kept a QAM guess from X^12 level with its FSK-2).
        let tone_lines =
            x.br.or(adp_br.filter(|_| adp_conf >= 0.5))
                .filter(|b| b.is_finite() && *b > 0.0)
                .and_then(|b| fsk_tone_lines(f, x, raw_aof_tones, b))
                .is_some();
        let tone_damp = if tone_lines { 0.5 } else { 1.0 };
        // K-4: X^N took ADP's Br (as given), but its own clock pair sits at twice it with
        // few samples per symbol at that rate: ADP's lock is then a subharmonic of a rect
        // clock (a rect BPSK at 2400 Bd sampled at 12000 Hz read a confirmed BPSK at 1200 Bd:
        // the ±1200 Hz lines of z² are unfolded clock lines k·2400 Hz, its pair at ±2400 Hz).
        let pair_double = x.clock_pair.zip(x.br).filter(|&(p, xb)| {
            adp_br.is_some_and(|b| rel_err(b, xb) <= 0.01)
                && few_sps(2.0 * xb)
                && rel_err(p.spacing, 2.0 * xb) <= 0.01
                && x.sides_db
                    .is_some_and(|(lo, hi)| lo.min(hi) < p.weaker_db())
        });
        if let Some((p, xb)) = pair_double {
            unsettled.push(format!(
                "X^N: its own clock sidelines at ±{:.3} Hz are twice its Br {xb:.3} Bd (taken \
                 from ADP) and stronger than the ±Br ones, at {:.1} samples per symbol of the \
                 double rate: a subharmonic lock of a rect clock — the Br is not settled",
                p.spacing,
                f.sample_rate / p.spacing.max(1e-9)
            ));
        }
        // K-1: a Br at the spacing of a keying comb ([`keying_comb`]) is the rate of a periodic
        // keying (an idle RTTY's character rate: ADP at 10 Bd on a 75 Bd ITA-2 idling on LTRS,
        // X² on its mark tone read a confirmed BPSK), not a symbol clock.
        if let Some((p, b)) = pseudo
            .filter(|p| p.plausible && keying_comb(p, aof))
            .zip(x.br.or(adp_br))
            .filter(|(p, b)| p.spacing_hz > 0.0 && rel_err(*b, p.spacing_hz) <= 0.01)
        {
            unsettled.push(format!(
                "pseudo-OFDM: Br {b:.3} Bd is the spacing of a comb of {} tones {:.1}–{:.1} Hz, \
                 the line spectrum of a periodic keying (an idling RTTY's character rate), not \
                 a symbol clock",
                p.tones, p.tones_hz.0, p.tones_hz.1
            ));
        }
        if adp_half {
            unsettled.push(format!(
                "ADP: Br {:.3} Bd is half of X^N's Br {:.3} Bd at {:.1} samples per symbol: a \
                 subharmonic lock of a rect clock, or X^N's sidelines at twice the Br — the Br is \
                 not settled",
                adp_br.unwrap_or(0.0),
                x.br.unwrap_or(0.0),
                f.sample_rate / x.br.unwrap_or(1.0).max(1e-9)
            ));
        }
        if weak_env_clock {
            unsettled.push(format!(
                "ADP: the clock is a weak envelope line (confidence {adp_conf:.2} < \
                 {ENVELOPE_CLOCK_MIN}, Envelope detector only): a frame comb of periodic data \
                 can give it, so it does not confirm the Br{}",
                if periodic_data(x, t) {
                    " (a line comb of the plain spectrum or of X^N: periodic data; not reported)"
                } else {
                    ""
                }
            ));
        }
        // K-4: the line of a periodic part of the symbols (a sync / probes) does not give the
        // data's n-Ary: the order measured on the equalized symbols does.
        let periodic = periodic_reading(f, x, t);
        let mut periodic_note: Option<String> = None;
        let mut periodic_ok = false;
        if let Some(p) = periodic {
            unsettled.retain(|e| !e.starts_with("ADP: the clock is a weak envelope line"));
            let br_note = if p.br_from_pair {
                format!("X^N's own clock sidelines at ±{:.3} Hz", p.br)
            } else {
                format!("Br {:.3} Bd", p.br)
            };
            let mut note = format!(
                "X^{n}: the line holds {:.1} % of z^{n}'s power and is flanked by a frame comb \
                 {:.3} Hz apart (within {:.1} dB of it; {br_note}: {:.1} symbols per frame): \
                 periodic symbols (a sync / probes) between data of a higher order, n-Ary >= {}",
                100.0 * x.line_share.unwrap_or(0.0),
                p.frame_hz,
                x.side_pair.map_or(0.0, |s| s.below_line_db()),
                p.frame_symbols,
                2 * p.n,
                n = p.n
            );
            if let Some(so) = &t.symbols {
                let rd = &so.reading;
                note.push_str(&format!(
                    "; equalized symbols (blind CMA → LMS at {:.3} Bd, {:.1} Hz; {} data symbols, \
                     {} periodic frame positions dropped): |E[s^M]|/E[|s|^M] = {:.2} / {:.2} / \
                     {:.2} for M = 2 / 4 / 8 — {}",
                    so.br,
                    so.carrier,
                    rd.symbols,
                    rd.periodic_positions,
                    rd.r(2),
                    rd.r(4),
                    rd.r(8),
                    match measured_order(t) {
                        Some(m) => format!("the data are {}", psk_label(m)),
                        None if rd.qam_like => format!(
                            "the modulus has rings (its kurtosis {:.2}, < {} for rings; its \
                             two-ring split explains {:.2} of its spread, ≥ {} for rings): \
                             QAM-like, no PSK order and no n-Ary",
                            rd.radial_kurtosis,
                            super::symbol_order::RADIAL_KURTOSIS_MIN,
                            rd.ring_split,
                            super::symbol_order::RING_SPLIT_MIN
                        ),
                        None => "no clear order: the n-Ary is open".into(),
                    }
                ));
                if let Some(fc) = tooth_carrier(t, &p, x.carrier) {
                    note.push_str(&format!(
                        "; the demodulator's carrier {fc:.2} Hz replaces X^N's {:.2} Hz (a tooth \
                         of the frame comb next to the line)",
                        x.carrier.unwrap_or(0.0)
                    ));
                }
                if so.s4285 {
                    note.push_str(&format!(
                        "; the STANAG 4285 probe found on {} of {} frames",
                        so.s4285_hits, so.s4285_frames
                    ));
                }
            }
            // Settled by a clear order on the symbols (which a wrong Br or carrier would not
            // give), unless ADP's clock disagrees with the Br — a line of the frame comb (a
            // multiple of the frame rate) is no disagreement.
            let adp_disagrees = adp_conf >= 0.5
                && !weak_envelope_clock(t)
                && adp_br.is_some_and(|b| rel_err(b, p.br) > 0.01 && !frame_multiple(b, &p));
            periodic_ok = measured_order(t).is_some() && !adp_disagrees;
            if periodic_ok {
                periodic_note = Some(note);
            } else {
                unsettled.push(note);
            }
        }
        // K-4 / H-4: the symbols at the line's Br and carrier check its order.
        let line_syms = line_symbols(f, x, t);
        let mut line_note: Option<String> = None;
        if let (Some(n), false) = (x.n_ary, qam) {
            // K-1: a standard order unless the line is strong (STANDARD_PSK_ORDERS).
            let nonstandard = !STANDARD_PSK_ORDERS.contains(&n)
                && x.confidence != Some("high")
                && periodic.is_none()
                && !pi4_linear;
            // An X⁴ line on the carrier's comb rules a PSK-8 out (E[a⁴] = 0): the X⁸ line is a
            // QPSK's whose X⁴ carrier line the channel notched (K-1).
            let x4_notched = n == 8 && x4_rules_out_psk8 && periodic.is_none() && !pi4_linear;
            // The 8-fold symmetry on the symbols (and not the 4-fold one, which a QPSK or QAM
            // always has) names a PSK-8 over the X⁴ line or the notched-QPSK reading.
            // On an X⁸ line the 8-fold symmetry is the line's own order: clear, it confirms it
            // as any clear order does; not clear (rings: a rect PSK-8's transitions at 20
            // samples per symbol, r₈ 0.96) it says nothing the line does not. Only where it
            // changes the order (an X⁴ line, the notched-QPSK reading) is it a reading of its
            // own. Over the notched-QPSK reading only from a line on X^N's band centre: a QPSK
            // demodulated Br/8 off its carrier turns 45° a symbol and has the 8-fold symmetry
            // too (a QPSK through an echo whose X⁸ line is 0.13·Br off the centre: r₄ 0.03, r₈
            // 0.64; the real PSK-8 records are within 0.01·Br of it).
            let line_syms = match line_syms {
                Some(LineSymbols::Eight { r8, clear, .. }) if n == 8 && !x4_notched => {
                    clear.then_some(LineSymbols::Clear { n: 8, r: r8 })
                }
                Some(LineSymbols::Eight { .. }) if x4_notched && !line_on_centre(f, x, t) => None,
                o => o,
            };
            let eight = matches!(line_syms, Some(LineSymbols::Eight { .. }));
            let n_label = if eight {
                8
            } else if x4_notched {
                4
            } else if nonstandard && n == 16 {
                8
            } else {
                n
            };
            match line_syms {
                Some(LineSymbols::Eight { r4, r8, clear }) => {
                    let note = format!(
                        "symbols demodulated at the line's Br and carrier: |E[s^M]|/E[|s|^M] = \
                         {r4:.2} / {r8:.2} for M = 4 / 8 — the 8-fold symmetry without the \
                         4-fold one: a PSK-8{}, read as PSK-8{}",
                        if n == 4 {
                            " (its X⁴ line comes from the pulse, not the symbols)"
                        } else {
                            ""
                        },
                        if x4_notched {
                            "; the X⁴ lines rule a PSK-8 out, so it is not confirmed"
                        } else if clear {
                            ""
                        } else {
                            "; their modulus is not constant (a star 8-QAM / 8-APSK, or a PSK-8 \
                             through the channel), so it is not confirmed"
                        }
                    );
                    if clear && !x4_notched {
                        line_note = Some(note);
                    } else {
                        unsettled.push(note);
                    }
                }
                Some(LineSymbols::Clear { n: m, r }) if m == n_label => {
                    line_note = Some(format!(
                        "symbols demodulated at the line's Br and carrier: |E[s^{m}]|/E[|s|^{m}] \
                         = {r:.2} with a constant modulus — clearly {}: the order as a strong \
                         line gives it",
                        psk_label(m)
                    ));
                }
                Some(LineSymbols::Clear { n: m, r }) => unsettled.push(format!(
                    "symbols demodulated at the line's Br and carrier: |E[s^{m}]|/E[|s|^{m}] = \
                     {r:.2} with a constant modulus — clearly {}, not the {} the line reads: the \
                     order is not settled",
                    psk_label(m),
                    psk_label(n_label)
                )),
                Some(LineSymbols::Moved { carrier, demod }) => unsettled.push(format!(
                    "symbols demodulated at the line's Br and carrier: the demodulator's AFC \
                     moved the carrier from the line's {carrier:.1} Hz to {demod:.1} Hz before \
                     the symbols had an order — the line is not the carrier, which is not settled"
                )),
                Some(LineSymbols::NoOrder { n, r }) => unsettled.push(format!(
                    "symbols demodulated at the line's Br and carrier: |E[s^{n}]|/E[|s|^{n}] = \
                     {r:.2} and a modulus with rings — no {n}-fold symmetry: a QAM (or a PSK the \
                     demodulator could not follow), PSK or QAM is not settled"
                )),
                None => {}
            }
            if x4_notched && !eight {
                unsettled.push(
                    "read as QPSK: its X⁸ line is also a QPSK's, and the X⁴ lines rule a PSK-8 out"
                        .into(),
                );
            }
            if nonstandard {
                unsettled.push(format!(
                    "X^{}: a first line at a non-standard order with {} confidence only: \
                     multipath, fading or a line comb gives such lines{}",
                    x.order.unwrap_or(n),
                    x.confidence.unwrap_or("low"),
                    if n_label != n {
                        format!(
                            "; read as the standard {} (its X^{n} line is also a {}'s)",
                            psk_label(n_label),
                            psk_label(n_label)
                        )
                    } else {
                        String::new()
                    }
                ));
            }
            let mut base: f64 = match x.confidence {
                Some("high") => 0.85,
                Some("medium") => 0.65,
                _ => 0.4,
            };
            if x.qam_hint {
                base = 0.4;
            }
            // The X⁴ line pair of a π/4 rotation names the modulation: as a medium line.
            if pi4_linear {
                base = base.max(0.65);
            }
            // The order measured on the symbols names it as a medium line would.
            if periodic.is_some() {
                base = base.min(0.65);
            }
            // The line's own order clear on its symbols: as a strong line — when the line is
            // the carrier and the Br explains z² (`line_boost_ok`).
            let line_confirms = match line_syms {
                Some(LineSymbols::Clear { n: m, .. }) => m == n_label,
                _ => false,
            };
            if line_confirms && !x.qam_hint && line_boost_ok(f, x, t) {
                base = base.max(0.85);
            }
            // A Gaussian-like envelope (k → 2) is not a single carrier; ADP without any
            // clock weakens the X^N Br.
            let gauss = 1.0 - 0.5 * clamp01((kc - 1.6) / 0.3);
            let no_clock = if adp.is_some() && adp_br.is_none() {
                0.75
            } else {
                1.0
            };
            let s: f64 = base
                * if br_ok { 1.0 } else { 0.85 }
                * if fsk_seen { 0.6 } else { 1.0 }
                * tone_damp
                * gauss
                * no_clock
                // The X⁴ comb of a constant-envelope 4-level CPFSK (C4FM) is no PSK.
                * if pi4 == Some(Pi4::Fsk) { 0.4 } else { 1.0 };
            let mut ev = vec![format!("X^N: {}", x.verdict)];
            if let Some(b) = x.br {
                ev.push(format!("X^N: Br {b:.3} Bd"));
            }
            adp_ev(&mut ev);
            ev.push(env_ev.clone());
            if let Some(e) = &off_ev {
                ev.push(e.clone());
            }
            if fsk_grid_on_carrier {
                ev.push(
                    "AOF: tones ≥ 0.9 Br apart sharing the blocks, the carrier on one of them or \
                     halfway between two: an MFSK's line, not a PSK carrier"
                        .into(),
                );
            }
            if fsk_pair_on_carrier {
                ev.push(
                    "AOF: two tones ≥ 0.9 Br apart, each dwelling half a symbol or longer, the \
                     carrier on one of them or halfway between: an FSK-2's line, not a PSK carrier"
                        .into(),
                );
            }
            ev.extend(periodic_note.iter().cloned());
            ev.extend(line_note.iter().cloned());
            ev.extend(unsettled.iter().cloned());
            c.push(Cand {
                class: SignalClass::Psk,
                label: if let Some(p) = periodic {
                    p.label(t)
                } else if pi4_linear {
                    "π/4-DQPSK".into()
                } else {
                    psk_label(n_label)
                },
                support: s.min(0.9),
                evidence: ev,
                // An FM comb's tooth off the centre is no PSK carrier; the π/4 line pair
                // without the hump's carrier leaves the carrier (and so the class) open.
                confirmed: (br_confirmed || periodic_ok)
                    && !fsk_grid_on_carrier
                    && !fsk_pair_on_carrier
                    && !off_centre
                    && !pi4_ambiguous
                    && unsettled.is_empty(),
            });
            // K-4: with PSK or QAM open (the ambiguous QAM evidence, or symbols without the
            // line's symmetry) the QAM reading is listed next to the PSK guess, a guess
            // itself, a little under it (no n-Ary).
            let open_ev = x
                .qam_unsettled
                .filter(|_| periodic.is_none() && !pi4_linear)
                .map(|e| {
                    format!(
                        "X^N: the equalized symbols keep rings (E|y|^4 {:.2}, lower decile {:.2}, \
                         spread {:.2} over windows of {} symbols; QAM vs QPSK fit {:+.3}/symbol) \
                         that are not the same in every window: a QAM through a fading channel, \
                         or a QPSK — PSK or QAM is not settled",
                        e.k4,
                        e.k4_low,
                        e.k4_spread,
                        crate::involution::QAM_WINDOW_SYMBOLS,
                        e.llr
                    )
                })
                .or_else(|| match line_syms {
                    Some(LineSymbols::NoOrder { n, r }) => Some(format!(
                        "symbols demodulated at the line's Br and carrier: |E[s^{n}]|/E[|s|^{n}] \
                         = {r:.2} and a modulus with rings — no {n}-fold symmetry: a QAM, or a \
                         PSK the demodulator could not follow — PSK or QAM is not settled"
                    )),
                    Some(LineSymbols::Eight {
                        r8, clear: false, ..
                    }) => Some(format!(
                        "symbols demodulated at the line's Br and carrier: the 8-fold symmetry \
                         (|E[s^8]|/E[|s|^8] = {r8:.2}) with a modulus that is not constant: a \
                         star 8-QAM / 8-APSK, or a PSK-8 through the channel — PSK or QAM is not \
                         settled"
                    )),
                    _ => None,
                });
            if let Some(e) = open_ev {
                let mut ev = vec![format!("X^N: {}", x.verdict)];
                adp_ev(&mut ev);
                ev.push(env_ev.clone());
                ev.push(e);
                c.push(Cand {
                    class: SignalClass::Qam,
                    label: "QAM".into(),
                    support: QAM_OPEN_SHARE * s.min(GUESS_CAP),
                    evidence: ev,
                    confirmed: false,
                });
            }
        }
        if qam {
            let s: f64 = 0.6 * if br_ok { 1.0 } else { 0.85 } * tone_damp;
            let mut ev = vec![format!("X^N: {}", x.verdict)];
            adp_ev(&mut ev);
            ev.push(env_ev.clone());
            ev.extend(unsettled.iter().cloned());
            c.push(Cand {
                class: SignalClass::Qam,
                label: "QAM".into(),
                support: s.min(0.7),
                evidence: ev,
                confirmed: br_confirmed && unsettled.is_empty() && !fsk_pair_on_carrier,
            });
        }
    }
    // The X⁴ comb of a 4-level CPFSK with h = ¼ (C4FM-like) when AOF cannot resolve its tones
    // (at 5 samples per symbol AOF's shortest block spans more than a symbol): an MFSK-4 guess.
    if let (Some(Pi4::Fsk), Some(o)) = (pi4, xn_off) {
        let mut ev = vec![off_ev.clone().unwrap_or_default()];
        ev.push(format!(
            "tones expected at {:.1} ± {:.1} / {:.1} Hz (±Br/8, ±3·Br/8)",
            o.pi4_carrier(),
            o.br / 8.0,
            3.0 * o.br / 8.0
        ));
        adp_ev(&mut ev);
        ev.push(env_ev.clone());
        c.push(Cand {
            class: SignalClass::Mfsk,
            label: "MFSK-4".into(),
            support: GUESS_CAP * (0.5 + 0.5 * adp_conf),
            evidence: ev,
            confirmed: false,
        });
    }
    // A clock and a hump without an X^N line: a linear modulation of unknown order (a guess).
    if adp_conf >= 0.5
        && xn.is_some_and(|x| x.n_ary.is_none() && x.msk_like.is_none() && !x.qam_hint)
        && aof_tones < 2
        && (1.15..1.9).contains(&kc)
    {
        let mut ev = vec!["X^N: no carrier line".to_string()];
        adp_ev(&mut ev);
        ev.push(env_ev.clone());
        c.push(Cand {
            class: SignalClass::Psk,
            label: "PSK/QAM (order unknown)".into(),
            support: 0.3 * adp_conf,
            evidence: ev,
            confirmed: false,
        });
    }

    // CP-OFDM.
    if let Some(o) = ct {
        let s: f64 = match ct_rel {
            Some(OfdmReliability::Reliable) => 0.85,
            Some(OfdmReliability::Weak) => 0.4,
            // No symbol clock: only a strong triangle counts (a weak guess).
            Some(_) if o.am >= 0.6 => 0.5,
            Some(_) => 0.0,
            None if o.am >= 0.5 => 0.45,
            None => 0.0,
        } * if o.stable == Some(false) { 0.7 } else { 1.0 };
        let mut ev = vec![format!(
            "Find CT: Am {:.2}, LU {} LG {} (Δf {:.3} Hz, {:.3} Bd, K {:.3})",
            o.am, o.lu, o.lg, o.shift, o.br, o.k
        )];
        if let Some(r) = &o.reliability {
            ev.push(format!(
                "ADP for OFDM: {r:?}{}{}",
                o.br_exact
                    .map(|b| format!(", Br {b:.4} Bd"))
                    .unwrap_or_default(),
                o.channels
                    .map(|n| format!(", {n} channels"))
                    .unwrap_or_default()
            ));
        }
        ev.push(env_ev.clone());
        c.push(Cand {
            class: SignalClass::Ofdm,
            label: "CP-OFDM".into(),
            support: s.min(0.9),
            evidence: ev,
            confirmed: matches!(
                ct_rel,
                Some(OfdmReliability::Reliable | OfdmReliability::Weak)
            ),
        });
    }

    // Repetition rates of a periodic gating (pulse train PRF, burst / frame rate).
    let rep_rates: Vec<f64> = adp
        .map(|a| {
            let mut v: Vec<f64> = [a.pulse_prf, a.burst_rate].into_iter().flatten().collect();
            if let Some((r, _)) = a.periodicity.filter(|(_, k)| *k == PULSE_KIND) {
                v.push(r);
            }
            v
        })
        .unwrap_or_default()
        .into_iter()
        .filter(|&r| r > 0.0)
        .collect();

    // Parallel multitone.
    {
        let mut s: f64 = 0.0;
        let mut ev = Vec::new();
        if let Some(p) = pseudo.filter(|p| p.plausible) {
            s = (0.55
                + 0.2 * clamp01((p.contrast_db - 3.0) / 6.0)
                + if p.br.is_some() { 0.05 } else { 0.0 })
                // Three tones are a weak comb (an FSK, two signals, a pulse spectrum).
                * if p.tones < 4 { 0.6 } else { 1.0 };
            ev.push(format!(
                "pseudo-OFDM: {} tones {:.1}–{:.1} Hz, spacing {:.3} Hz, contrast {:.1} dB{}",
                p.tones,
                p.tones_hz.0,
                p.tones_hz.1,
                p.spacing_hz,
                p.contrast_db,
                p.br.map(|b| format!(", Br {b:.3} Bd")).unwrap_or_default()
            ));
        }
        let steady = f.lines.iter().filter(|l| l.prominence_db >= 15.0).count();
        if steady >= 4 && kc >= 1.4 && aof_tones < 3 {
            s = s.max(0.4);
            ev.push(format!(
                "{steady} steady lines in the band with a varying envelope (tones in parallel)"
            ));
        }
        // A comb at the pulse / burst repetition rate is the line spectrum of a periodic
        // gating, not parallel tones.
        let comb = pseudo
            .filter(|p| p.plausible)
            .map(|p| p.spacing_hz)
            .or_else(|| line_spacing(&f.lines));
        if let Some(sp) = comb.filter(|&sp| rep_rates.iter().any(|&r| ((sp - r) / r).abs() <= 0.01))
        {
            s *= 0.4;
            ev.push(format!(
                "comb spacing {sp:.3} Hz = the pulse / burst repetition rate"
            ));
        }
        // Tones in parallel add up to a varying envelope; a constant one means one tone at a
        // time (an FSK alphabet).
        if s > 0.0 && one_tone > 0.0 {
            s *= 1.0 - 0.8 * one_tone;
            ev.push("but the envelope is nearly constant: one tone at a time".into());
        }
        // K-6: a confident Multitone grid measured several tones per symbol itself. It
        // confirms only with at least two tones per symbol and an envelope that is not one
        // tone at a time ([`MULTITONE_ONE_TONE_MAX`]): one tone per symbol is an MFSK, and so
        // is a grid whose second tone is an echo of the previous symbol.
        let parallel_grid =
            grid.is_some_and(|m| m.k_median >= 2 && one_tone < MULTITONE_ONE_TONE_MAX);
        if let Some(m) = grid {
            // Otherwise the grid's floor takes the same constant-envelope damping.
            let damp = if parallel_grid {
                1.0
            } else {
                1.0 - 0.8 * one_tone
            };
            s = s.max((0.6 + 0.3 * m.confidence) * damp);
            ev.push(format!(
                "Multitone grid: N {} positions{}, spacing {:.4} Hz, Br {:.4} Bd, {} tones per \
                 symbol, contrast {:.1} dB, confidence {:.2}",
                m.positions,
                m.tones_hz
                    .map(|(a, b)| format!(" {a:.1}–{b:.1} Hz"))
                    .unwrap_or_default(),
                m.spacing_hz,
                m.br,
                m.k_constant
                    .map(|k| format!("{k}-of-{}", m.positions))
                    .unwrap_or_else(|| format!("median {}", m.k_median)),
                m.contrast_db,
                m.confidence
            ));
            if !parallel_grid {
                ev.push(format!(
                    "but the grid is not confirmed: {}",
                    if m.k_median < 2 {
                        "one tone per symbol (an MFSK)"
                    } else {
                        "the envelope is nearly constant (an MFSK, the second tone an echo)"
                    }
                ));
            }
        }
        if s > 0.0 {
            ev.push(env_ev.clone());
            c.push(Cand {
                class: SignalClass::Multitone,
                label: "Parallel multitone".into(),
                support: s.min(if grid.is_some() { 0.9 } else { 0.8 }),
                evidence: ev,
                // Confirmed: a plausible comb whose keying ADP clocks on the envelope (the
                // classifier's ADP with confidence ≥ 0.5 at pseudo-OFDM's Br within 1 %:
                // pseudo-OFDM reports ADP's best candidate at any confidence).
                confirmed: parallel_grid
                    || pseudo.is_some_and(|p| {
                        p.plausible
                            && adp_conf >= 0.5
                            && p.br
                                .zip(adp_br)
                                .is_some_and(|(pb, b)| pb > 0.0 && ((b - pb) / pb).abs() <= 0.01)
                    }),
            });
        }
    }
    // A comb of tones with a constant envelope: an MFSK alphabet seen by pseudo-OFDM (when AOF
    // did not resolve it), unless it is the line spectrum of a periodic keying ([`keying_comb`]).
    if let Some(p) =
        pseudo.filter(|p| p.plausible && p.tones >= 3 && one_tone >= 0.5 && !keying_comb(p, aof))
    {
        let mut ev = vec![format!(
            "pseudo-OFDM: comb of {} tones {:.1}–{:.1} Hz, spacing {:.3} Hz, with a nearly constant envelope",
            p.tones, p.tones_hz.0, p.tones_hz.1, p.spacing_hz
        )];
        adp_ev(&mut ev);
        ev.push(env_ev.clone());
        c.push(Cand {
            class: SignalClass::Mfsk,
            label: format!("MFSK-{}", p.tones),
            support: ((0.4 + 0.2 * adp_conf) * one_tone).min(0.6),
            evidence: ev,
            confirmed: adp_conf >= 0.5,
        });
    }

    // Pulsed / radar.
    {
        let mut s: f64 = 0.0;
        let mut ev = Vec::new();
        let mut chirp = false;
        let mut confirmed = false;
        let prf = adp.and_then(|a| {
            a.pulse_prf.or(a
                .periodicity
                .filter(|(_, k)| *k == PULSE_KIND)
                .map(|(r, _)| r))
        });
        if let Some(prf) = prf {
            // Gating evidence of our own: a low duty, or the peaky envelope of short pulses
            // (kurtosis ≈ 1/duty).
            let gated = f.duty < 0.35 || f.kurtosis >= 3.0;
            // A PRF alone is a guess (a keyed or noise-modulated carrier has one too).
            s = s.max(if gated { 0.75 } else { 0.45 });
            confirmed |= gated;
            ev.push(format!("ADP: pulse train, PRF {prf:.3} Hz"));
            if gated {
                ev.push(env_ev.clone());
            }
        }
        let short = f.median_burst_s.is_some_and(|m| m < 0.02);
        if f.duty < 0.35 && short && f.bursts >= 5 {
            // Without a steady PRF short bursts are a guess (speech pitch pulses look alike).
            s = s.max(0.4);
            ev.push(format!(
                "{} pulses of {:.2} ms, duty {:.0} % ({:.0} dB on/off)",
                f.bursts,
                1e3 * f.median_burst_s.unwrap_or(0.0),
                100.0 * f.duty,
                f.on_off_db
            ));
        }
        if f.chirp_share >= 0.25 {
            let sc = 0.45 + 0.4 * clamp01((f.chirp_share - 0.25) / 0.5);
            s = if s > 0.0 {
                (s.max(sc) + 0.1).min(0.9)
            } else {
                sc
            };
            chirp = true;
            confirmed = true;
            ev.push(format!(
                "frequency centroid sweeps linearly in {:.0} % of the frames{}",
                100.0 * f.chirp_share,
                f.chirp_rate_hz_s
                    .map(|r| format!(" ({:.0} Hz/s)", r))
                    .unwrap_or_default()
            ));
        }
        if s > 0.0 {
            c.push(Cand {
                class: SignalClass::Pulsed,
                label: if chirp {
                    "Chirp (LFM) / radar".into()
                } else {
                    "Pulse train / radar".into()
                },
                support: s.min(0.9),
                evidence: ev,
                confirmed,
            });
        }
    }

    // Noise-like / spread.
    {
        let ct_struct = matches!(
            ct_rel,
            Some(OfdmReliability::Reliable | OfdmReliability::Weak)
        ) || ct.is_some_and(|c| c.am >= 0.6);
        let comb = pseudo.is_some_and(|p| p.plausible);
        // A clock far below the band (Br < bandwidth / 20) is an implausible symbol rate for
        // a signal this wide: it counts at half its confidence.
        let abw = f.active_band.1 - f.active_band.0;
        let clock = if adp_br.is_some_and(|b| b < abw / 20.0) {
            0.5 * adp_conf
        } else {
            adp_conf
        };
        let s = 0.55
            * gauss_env
            * clamp01((f.flatness - 0.4) / 0.3)
            * clamp01((0.25 - f.line_share) / 0.15)
            * clamp01((f.snr_db - 2.0) / 4.0)
            * (1.0 - clock)
            * if ct_struct || comb { 0.3 } else { 1.0 };
        if s > 0.0 {
            let mut ev = vec![
                env_ev.clone(),
                format!(
                    "flat band (flatness {:.2}) {:.0}–{:.0} Hz, {:.0} % of the power in lines",
                    f.flatness,
                    f.active_band.0,
                    f.active_band.1,
                    100.0 * f.line_share
                ),
            ];
            adp_ev(&mut ev);
            c.push(Cand {
                class: SignalClass::NoiseLike,
                label: SignalClass::NoiseLike.name().into(),
                // A residual class (no structure found): never more than a guess.
                support: s.min(0.45),
                evidence: ev,
                confirmed: false,
            });
        }
    }

    // Analog.
    {
        let none_digital = adp_conf < 0.5
            && xn.is_none_or(|x| x.n_ary.is_none() && x.msk_like.is_none())
            && aof_tones < 2
            && !matches!(ct_rel, Some(OfdmReliability::Reliable));
        let mut s: f64 = 0.0;
        let mut label = "Analog (SSB/voice-like)";
        let mut ev = Vec::new();
        if none_digital && f.snr_db >= 3.0 {
            if f.level_std_db >= 4.0 && f.flatness < 0.7 {
                // Speech also has a peaky envelope (k ≥ 2.5).
                s = 0.3
                    + if f.kurtosis >= 2.5 { 0.15 } else { 0.0 }
                    + 0.15 * clamp01((f.level_std_db - 4.0) / 6.0);
                ev.push(format!(
                    "level varies by {:.1} dB (std of 20 ms blocks) like speech",
                    f.level_std_db
                ));
            }
            let sh = f.strongest_line_share;
            if sh >= 0.1 && f.residual_snr_db >= 3.0 && f.am_symmetry >= 0.6 {
                s = s.max(0.5);
                label = "Analog (AM)";
                ev.push(format!(
                    "carrier with {:.0} % of the power and mirror-symmetric sidebands ({:.2})",
                    100.0 * sh,
                    f.am_symmetry
                ));
            } else if sh >= 0.1 && f.sideband_symmetry >= SIDEBAND_SYMMETRY_MIN {
                // A lightly modulated carrier: its 99 % band is the carrier alone, but the
                // sidebands stand above the floor on both sides, mirrored.
                s = s.max(0.5);
                label = "Analog (AM)";
                ev.push(format!(
                    "carrier with {:.0} % of the power and weak mirror-symmetric sidebands above \
                     the floor ({:.2}): a lightly modulated AM",
                    100.0 * sh,
                    f.sideband_symmetry
                ));
            }
            if s > 0.0 {
                ev.push(env_ev.clone());
                adp_ev(&mut ev);
            }
        }
        // A keyed carrier is no AM: its envelope drops to the floor (the mark tone of an FSK
        // idling on mark that the automatic band isolated; with both tones in the band AOF's
        // two tones already rule analog out).
        let dropouts = f.dropout_share >= AM_DROPOUT_MAX;
        if label == "Analog (AM)" && s > 0.0 && dropouts {
            ev.push(format!(
                "the envelope drops to the floor in {:.0} % of the short blocks: a keyed \
                 carrier (the mark of an FSK whose space tone lies outside the band), not AM",
                100.0 * f.dropout_share
            ));
        }
        if s > 0.0 {
            c.push(Cand {
                class: SignalClass::Analog,
                label: label.into(),
                support: s.min(0.6),
                evidence: ev,
                // Confirmed: a carrier with mirror-symmetric sidebands (AM) over at least
                // AM_MIN_S that keeps its level; speech-like level changes alone are a guess.
                confirmed: label == "Analog (AM)" && f.duration_s >= AM_MIN_S && !dropouts,
            });
        }
    }

    // A track that repeats with an image line's period but dwells in runs of whole bits: a
    // periodic keying (an idling RTTY), named in the FSK readings.
    if let (Some((per, _, _, _)), Some(g)) = (fm_track(t), keyed_runs(t)) {
        for x in c
            .iter_mut()
            .filter(|x| matches!(x.class, SignalClass::Fsk2 | SignalClass::Mfsk))
        {
            x.evidence.push(format!(
                "AOF: the frequency track repeats every {per:.3} s, but the intervals between \
                 its transitions are whole multiples of {:.2} ms (coherence {:.2} over {} \
                 intervals): a periodic keying (an idling RTTY), not an image's lines",
                1000.0 * g.step_s,
                g.coherence,
                g.intervals
            ));
        }
    }
    // Analog FM: a facsimile / SSTV whose frequency track repeats with its image lines.
    if let Some((per, corr, lo, hi)) = fm_image(t) {
        let mut ev = vec![
            format!(
                "AOF: the frequency track repeats every {per:.3} s ({:.0} lines per minute; \
                 autocorrelation {corr:.2}) between {lo:.1} and {hi:.1} Hz: the lines of an image \
                 (facsimile / SSTV), not data",
                60.0 / per
            ),
            env_ev.clone(),
        ];
        adp_ev(&mut ev);
        if let Some(b) = adp.and_then(|a| a.burst_rate)
            && rel_err(b * per, 1.0) <= 0.02
        {
            ev.push(format!("ADP: a line rate of {b:.3} Hz"));
        }
        // The keying of FSK data does not repeat with a line period: its readings are damped.
        for x in c
            .iter_mut()
            .filter(|x| matches!(x.class, SignalClass::Fsk2 | SignalClass::Mfsk))
        {
            x.support *= FM_FSK_DAMP;
            x.evidence.push(format!(
                "AOF: the frequency track repeats every {per:.3} s without a keying clock: an \
                 image's lines (facsimile), not FSK data"
            ));
        }
        c.push(Cand {
            class: SignalClass::Analog,
            label: FM_LABEL.into(),
            support: 0.6 * clamp01((corr - 0.3) / 0.4),
            evidence: ev,
            confirmed: corr >= FM_TRACK_CONFIRM,
        });
    }

    // K-4: without a specific confirmation a class is a guess.
    for x in &mut c {
        if !x.confirmed && x.support > GUESS_CAP {
            x.support = GUESS_CAP;
            x.evidence.push(format!(
                "no specific confirmation: a guess, at most {GUESS_CAP}"
            ));
        }
    }
    // Keep the best candidate per class.
    c.sort_by(|a, b| b.support.total_cmp(&a.support));
    let mut seen = Vec::new();
    c.retain(|x| {
        if seen.contains(&x.class) || x.support <= 0.02 {
            false
        } else {
            seen.push(x.class);
            true
        }
    });
    // Confidence: support reduced by the strongest rival.
    let mut ranked: Vec<Ranked> = c
        .iter()
        .map(|x| {
            let (rival, kappa) = c
                .iter()
                .filter(|o| o.class != x.class)
                .map(|o| {
                    let k = if related(x.class, o.class) {
                        RIVAL_RELATED
                    } else {
                        RIVAL_UNRELATED
                    };
                    (o.support, k)
                })
                // The rival that costs the most: κ·min(1, s_rival/s).
                .max_by(|a, b| {
                    let pen = |(s, k): (f64, f64)| k * (s / x.support.max(1e-12)).min(1.0);
                    pen(*a).total_cmp(&pen(*b))
                })
                .unwrap_or((0.0, 0.0));
            let r = if x.support > 0.0 {
                (rival / x.support).min(1.0)
            } else {
                1.0
            };
            Ranked {
                class: x.class,
                label: x.label.clone(),
                confidence: x.support * (1.0 - kappa * r),
                support: x.support,
                evidence: x.evidence.clone(),
            }
        })
        .collect();
    ranked.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let top_conf = ranked.first().map_or(0.0, |r| r.confidence);
    let top_support = ranked.first().map_or(0.0, |r| r.support);
    // A leading "unknown" is at least UNKNOWN_BELOW, so it is never below a class listed after
    // it (all of them are below UNKNOWN_BELOW).
    let unknown_leads = top_conf < UNKNOWN_BELOW;
    let unknown = Ranked {
        class: SignalClass::Unknown,
        label: SignalClass::Unknown.name().into(),
        // Not leading, it is at most the top class's confidence (the support of a top class
        // the rivals pulled to UNKNOWN_BELOW can leave 0.5·(1 − s) above it): the list stays
        // ordered and the first line is the top class.
        // Leading, it is never above GUESS_CAP: "unknown" is no confirmed answer (it read
        // 0.50 when no class had any support, more than a confirmed class may show at 0.46).
        confidence: if unknown_leads {
            (0.5 * (1.0 - top_support))
                .max((0.5 - top_conf).max(UNKNOWN_BELOW))
                .min(GUESS_CAP)
        } else {
            (0.5 * (1.0 - top_support)).min(top_conf)
        },
        support: 0.0,
        evidence: vec![if unknown_leads {
            format!(
                "the best class has confidence {top_conf:.2} (< {UNKNOWN_BELOW}): the evidence \
                 is weak or contradictory"
            )
        } else {
            "the evidence may not cover this signal".to_string()
        }],
    };
    if unknown_leads {
        ranked.insert(0, unknown);
    } else {
        // Never above a class that reached UNKNOWN_BELOW: "unknown" leads only below it.
        let at = ranked
            .iter()
            .skip(1)
            .position(|r| r.confidence < unknown.confidence)
            .map_or(ranked.len(), |i| i + 1);
        ranked.insert(at, unknown);
    }
    for r in &mut ranked {
        r.confidence = (r.confidence * 1000.0).round() / 1000.0;
        r.support = (r.support * 1000.0).round() / 1000.0;
    }
    let params = parameters(ranked[0].class, &ranked[0].label, f, t);
    (ranked, params)
}

/// K-4: the reasons why X^N's chosen line `x` does not settle a PSK / QAM carrier (empty: it
/// does), each an evidence line:
/// * X^N's switching FSK pair of the plain spectrum spaced a multiple of Br/2 (within
///   [`TONE_LINES_TOL_BR`]): the tones of an FSK with an integer index, whose X^N lines sit on
///   or between its tones (a PSK has a suppressed carrier, an unbalanced one at most a line);
/// * n-Ary ≥ 4 and a clear X² line at 2·Fc or 2·Fc ± Br/2 ([`ORDER_LINE_TOL_BR`]): a QPSK,
///   PSK-8, π/4-DQPSK or QAM has no X² line through any linear channel (E[a²] = 0), an MSK /
///   GMSK / OQPSK has its X² pair there (its X⁴ line is on its carrier) and a BPSK its line;
/// * n-Ary ≥ 4 and a strong X² pair (≥ [`X2_PAIR_UNSETTLE_DB`], within
///   [`X2_PAIR_UNSETTLE_MAX_BR`] × Br) symmetric about the carrier off the `k·Br/4` grid
///   ([`x2_pair`]): an OQPSK / MSK's pair at another rate than the Br (a rect OQPSK with
///   ADP's Br 1800 for 1200 Bd);
/// * the chosen line not clear and under [`WEAK_LINE_DB`] over its floor: a noise peak (a fade
///   spreads the lines of `z^N`);
/// * n-Ary 8 and a clear X⁴ line on the comb `4·Fc + k·Br/2` (|k| ≤ 8), or
///   [`X4_COMB_LINES`] distinct comb positions with lines of [`X4_COMB_DB`] or more, none
///   clear: a PSK-8 has no X⁴ line through any linear channel (E[a⁴] = 0); a QPSK or
///   π/4-DQPSK whose X⁴ line a channel notched leaves its comb there (and an X⁸ line that
///   looks like a PSK-8's). Flagged in [`Unsettled::x4_rules_out_psk8`];
/// * the line [`XN_OFF_UNSETTLED_BR`]…[`XN_OFF_MAX_BR`] × Br off the band centre (no π/4
///   line) with a ±Br sideline within [`OFF_SIDE_DB`] of it, unless the hump's carrier is on
///   the line: a tooth of the X^N comb (an MSK's X² pair, a notched carrier's neighbour);
/// * the hump's carrier at least [`HUMP_AGREE_BR`] × Br from the line;
/// * n-Ary 4 without a hump carrier, a flat envelope (corrected kurtosis below
///   [`PI4_OPEN_KC`]) and a ±Br sideline within [`PI4_OPEN_DB`] of the line: also the X⁴ pair
///   of a π/4-DQPSK Br/8 away;
/// * (in `decide`) a weak envelope-only ADP clock ([`ENVELOPE_CLOCK_MIN`]).
///
/// Br is X^N's, else ADP's (`adp_br`, confidence ≥ 0.5).
fn unsettled_line(
    f: &Features,
    x: &super::XnSummary,
    aof_tones: &[f64],
    xn_off: Option<XnOffset>,
    pi4: Option<Pi4>,
    adp_br: Option<f64>,
) -> Unsettled {
    let pi4_linear = matches!(pi4, Some(Pi4::Linear(_) | Pi4::Likely(_)));
    let mut out = Vec::new();
    let mut x4_rules_out_psk8 = false;
    let (Some(n), Some(fc)) = (x.n_ary, x.carrier) else {
        return Unsettled::default();
    };
    let Some(br) = x.br.or(adp_br).filter(|b| b.is_finite() && *b > 0.0) else {
        return Unsettled::default();
    };
    if let Some(l) = x
        .order_lines
        .iter()
        .find(|l| Some(l.n) == x.order && (l.carrier - fc).abs() <= ORDER_LINE_TOL_BR * br)
        && !l.clear
        && l.prominence_db < WEAK_LINE_DB
    {
        out.push(format!(
            "X^{}: the line is {:.1} dB over its floor and not clear: a noise peak can give it \
             (a fade spreads the lines of z^N)",
            l.n, l.prominence_db
        ));
    }
    if let Some((f1, f2, k)) = fsk_tone_lines(f, x, aof_tones, br) {
        out.push(format!(
            "plain spectrum: two switching lines at {f1:.1} / {f2:.1} Hz, {k}·Br/2 apart: the \
             tones of an FSK with an integer index, not a PSK / QAM carrier"
        ));
    }
    // A rect pulse: the hump's sinc nulls were found.
    let rect = x
        .hump_carrier
        .is_some_and(|h| h.method == super::hump::HumpMethod::Nulls);
    // A clear line of order `m` at one of the carrier offsets `offs` (× Br).
    let line_at = |m: u32, offs: &[f64]| {
        x.order_lines.iter().copied().find(|l| {
            l.n == m
                && l.clear
                && offs
                    .iter()
                    .any(|o| ((l.carrier - fc) / br - o).abs() <= ORDER_LINE_TOL_BR)
                && !at_clock_line(f64::from(m) * l.carrier, br, f.sample_rate, fc, rect)
        })
    };
    if n >= 4
        && let Some(l) = line_at(2, &[0.0, -0.25, 0.25])
    {
        out.push(format!(
            "X²: a clear line at 2 × {:.1} Hz ({:+.2} × Br from the carrier): the X² structure \
             of an MSK / GMSK / OQPSK or a BPSK — a QPSK, PSK-8 or QAM has no X² line",
            l.carrier,
            (l.carrier - fc) / br
        ));
    }
    // A strong X² pair about the carrier off the k·Br/4 grid: the Br does not explain z² (a
    // rect OQPSK, whose X² pair is at ± its own Br/2, with ADP's Br 1800 for 1200 Bd or 1600
    // for 1800 Bd: a confirmed QPSK 0.49–0.51 at that Br).
    // Only a pair within ±0.75·Br of at least X2_PAIR_UNSETTLE_DB (the OQPSK pairs: 0.33–0.56
    // × ADP's Br, 32–35 dB; a clean rect QPSK at 300 Bd has folded X² lines of 17 dB at
    // ±2.8·Br).
    // A pair whose two lines both lie on clock lines of z² (k·Br, also folded at the sample
    // rate) is the clock's, not an OQPSK's: a rect QPSK with its carrier at sr/4 and a
    // non-integer number of samples per symbol (8000 Hz, 1200 Bd, 2000 Hz: X² lines at
    // 2·Br and sr − 2·Br, ±0.667·Br about the carrier, 31 / 26 dB).
    let sr = f.sample_rate;
    if n >= 4
        && let Some((off, lo, hi)) = x2_pair(x, fc, br, X2_PAIR_UNSETTLE_DB, |q| {
            let d = q * br / 4.0;
            q <= 4.0 * X2_PAIR_UNSETTLE_MAX_BR
                && (q - q.round()).abs() / 4.0 > X2_PAIR_GRID_TOL_BR
                && !(z2_clock_line(2.0 * (fc - d), br, sr) && z2_clock_line(2.0 * (fc + d), br, sr))
        })
    {
        out.push(format!(
            "X²: a pair of lines ({lo:.1} / {hi:.1} dB) at ±{off:.1} Hz about the carrier, \
             {:.3} × Br — off the k·Br/4 grid the Br puts clock and MSK lines on: the X² pair of \
             an OQPSK / MSK at another rate, so the Br is not settled",
            off / br
        ));
    }
    if n == 8 {
        let comb: Vec<f64> = (-8..=8).map(|k| f64::from(k) * 0.125).collect();
        if let Some(l) = line_at(4, &comb) {
            x4_rules_out_psk8 = true;
            out.push(format!(
                "X⁴: a clear line at 4 × {:.1} Hz ({:+.3} × Br from the carrier): a PSK-8 has no \
                 X⁴ line — a QPSK / π/4-DQPSK whose X⁴ carrier line a channel notched",
                l.carrier,
                (l.carrier - fc) / br
            ));
        } else {
            // Several strong X⁴ lines on distinct comb positions, none clear (K-1; one
            // smeared line found twice counts once). A rect pulse's clock lines are left out as
            // above; an RRC signal has none there.
            let mut on_comb: Vec<(i32, f64)> = x
                .order_lines
                .iter()
                .filter_map(|l| {
                    let off = (l.carrier - fc) / br;
                    let k = (off * 8.0).round();
                    (l.n == 4
                        && l.prominence_db >= X4_COMB_DB
                        && k.abs() <= 8.0
                        && (off - k / 8.0).abs() <= ORDER_LINE_TOL_BR
                        && !(rect && at_clock_line(4.0 * l.carrier, br, f.sample_rate, fc, rect)))
                    .then_some((k as i32, off))
                })
                .collect();
            on_comb.sort_by_key(|c| c.0);
            on_comb.dedup_by_key(|c| c.0);
            let on_comb: Vec<f64> = on_comb.into_iter().map(|c| c.1).collect();
            if on_comb.len() >= X4_COMB_LINES {
                x4_rules_out_psk8 = true;
                out.push(format!(
                    "X⁴: {} lines of {X4_COMB_DB} dB or more on the comb 4·Fc + k·Br/2 (at {} × Br \
                     from the carrier): a PSK-8 has no X⁴ line — a QPSK whose X⁴ carrier line a \
                     strong echo notched",
                    on_comb.len(),
                    on_comb
                        .iter()
                        .map(|o| format!("{o:+.3}"))
                        .collect::<Vec<_>>()
                        .join(" / ")
                ));
            }
        }
    }
    // A hump carrier on the line (from features no channel moves) settles it: the channel
    // moved only the centre estimate.
    let hump_on_line = x
        .hump_carrier
        .is_some_and(|h| x.br.is_some() && (h.carrier - fc).abs() < HUMP_AGREE_BR * br);
    // A comb tooth has a neighbour as strong as itself (the notched carrier line's other
    // tooth, an MSK's X² pair); a carrier line whose centre estimate multipath moved keeps its
    // ±Br sidelines well below it (3.0 dB and more in the K-4 goldens).
    let strong_side = |l: f64, (lo, hi): (f64, f64)| lo.max(hi) >= l - OFF_SIDE_DB;
    if !pi4_linear
        && !hump_on_line
        && let Some(o) = xn_off.filter(|o| o.off.abs() >= XN_OFF_UNSETTLED_BR)
        && let (Some(l), Some(sides)) = (x.line_db, x.sides_db)
        && strong_side(l, sides)
    {
        out.push(format!(
            "X^N: the line is {:+.3} × Br from the band centre {:.1} Hz — neither on it nor a π/4 \
             offset — with a ±Br sideline {:.1} dB from it: a tooth of the X^N comb, the carrier \
             is not settled",
            o.off,
            o.centre,
            l - sides.0.max(sides.1)
        ));
    }
    // The hump's carrier from its steep edges or sinc nulls (computed with X^N's Br), which no
    // channel moves: within 0.04·Br of a PSK / QAM carrier line through the K-4 sweep's
    // channels. Off the line it names another carrier (a comb tooth, X^12's Br/12 teeth of a
    // QAM through an echo; Br/8 is π/4-DQPSK's, handled by `pi4`).
    if !pi4_linear
        && let Some(h) = x
            .hump_carrier
            .filter(|_| x.br.is_some())
            .filter(|h| (h.carrier - fc).abs() >= HUMP_AGREE_BR * br)
    {
        out.push(format!(
            "the hump's {} put the carrier at {:.1} Hz, {:+.3} × Br from the line: the line is \
             not the carrier",
            h.method.name(),
            h.carrier,
            (h.carrier - fc) / br
        ));
    }
    // A QPSK line with a ±Br sideline within PI4_OPEN_DB of it and no hump carrier: a
    // π/4-DQPSK at the line ∓ Br/8 has the same X⁴ lines (its pair 4·Fc ± Br/2, one of them
    // lowered by the channel), and nothing channel-robust tells the two apart.
    if n == 4
        && pi4.is_none()
        && !x.qam_hint
        && x.hump_carrier.is_none()
        && f.kurtosis_corrected < PI4_OPEN_KC
        && let (Some(l), Some((lo, hi))) = (x.line_db, x.sides_db)
        && lo.max(hi) >= l - PI4_OPEN_DB
    {
        let k = if lo >= hi { -1.0 } else { 1.0 };
        out.push(format!(
            "X⁴: a sideline {:.1} dB under the line and no hump edges: also the line pair \
             4·Fc ± Br/2 of a π/4-DQPSK at {:.1} Hz through the channel, so the carrier is not \
             settled",
            l - lo.max(hi),
            fc + k * br / 8.0
        ));
    }
    Unsettled {
        reasons: out,
        x4_rules_out_psk8,
    }
}

/// [`unsettled_line`]'s result.
#[derive(Debug, Default)]
struct Unsettled {
    /// The reasons, each an evidence line (empty: the line settles the carrier).
    reasons: Vec<String>,
    /// n-Ary 8 and X⁴ lines on the carrier's comb (a clear one, or several strong ones): a
    /// PSK-8 is ruled out, the X⁸ line is a QPSK's whose X⁴ carrier line a channel notched.
    x4_rules_out_psk8: bool,
}

/// ADP's clock is a weak line of the envelope detector alone (below [`ENVELOPE_CLOCK_MIN`],
/// not seen by the MFSK clock): it can be a frame comb's line of periodic data.
/// K-4: the symmetric pair around X^N's line of [`periodic_symbols`] lies at most this far
/// (× Br) from it: a frame comb, not the clock sidelines (±Br).
pub const FRAME_COMB_MAX_BR: f64 = 0.05;
/// K-4: the stronger line of the frame comb's pair within this (dB) of X^N's line (STANAG
/// 4285, 80 of its 256 symbols a BPSK sync: 2.4–4.2 dB off-air, 4.4–5.8 dB synthetic through
/// multipath); a frame comb of the cross terms of periodic BPSK data through an echo stays
/// ≥ 12 dB under the line. Not both: at 10 dB X^N can take a tooth next to the line for it
/// (a QPSK under a BPSK sync: the carrier one tooth / 2 off, the line on one side, the next
/// tooth 11 dB under it on the other).
pub const FRAME_COMB_DB: f64 = 8.0;
/// K-4: the frame comb's lines stand at least this far (dB) out of the local floor.
const FRAME_COMB_MIN_DB: f64 = 10.0;
/// K-4: [`periodic_symbols`] needs X^N's line to hold less than this share of what a line of
/// every symbol would hold at the in-band SNR ([`FULL_LINE_SHARE`]), times the envelope's duty
/// (the noise of the off time holds the rest): a modulation whose every symbol has the order's
/// symmetry puts most of `z^N`'s power into the line (BPSK 0.82–0.92 at 20 dB, RRC and rect;
/// QPSK's X⁴ 0.31; gated, the duty times that), a periodic part alone does not (STANAG 4285's
/// X²: 0.025–0.034 off-air at duty 0.54–1, 0.05–0.11 synthetic). 0.3 of the full share is
/// 0.25 at 20 dB, as the fixed bound it replaces.
pub const FRAME_LINE_SHARE_MAX: f64 = 0.3;
/// K-4: [`periodic_symbols`] needs the envelope on for at least this share of the time (short
/// bursts modulate `z^N` at their own rate).
const FRAME_MIN_DUTY: f64 = 0.35;
/// K-4: [`periodic_symbols`] needs X^N's line to hold less than [`FRAME_LINE_SHARE_MAX`]
/// of the share a line of every symbol would hold at the measured in-band SNR: the noiseless
/// share of the order ([`FULL_LINE_SHARE`]) times `(S/(S+N))^N` (the noise's power in
/// `z^N`), times the duty.
const FULL_LINE_SHARE: [(u32, f64); 2] = [(2, 0.85), (4, 0.31)];
/// K-4: with a clear order measured on the symbols, the demodulator's carrier replaces X^N's
/// when they differ by more than this share of a frame-comb tooth (`frame rate / N` in Hz of
/// the carrier): X^N took a tooth next to the line.
const CARRIER_TOOTH_SHARE: f64 = 0.5;
/// K-4: [`periodic_symbols`] is no PSK reading of two or more AOF tones each dwelling at
/// least this many of the line's symbols (the 90th percentile of its runs): a PSK's
/// frequency does not dwell (an FSK whose idle characters make a frame comb of X²).
const FSK_DWELL_SYMBOLS: f64 = 8.0;

/// X^N's chosen line comes from periodic symbols only ([`periodic_symbols`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct PeriodicSymbols {
    /// The order N of the line.
    pub n: u32,
    /// The frame rate (the comb's spacing), Hz.
    pub frame_hz: f64,
    /// The Br the comb was measured against, Bd: X^N's own clock sidelines, else X^N's Br,
    /// else ADP's.
    pub br: f64,
    /// The Br is X^N's own clock sidelines ([`super::XnSummary::clock_pair`]).
    pub br_from_pair: bool,
    /// Br / frame rate, the symbols per frame.
    pub frame_symbols: f64,
}

impl PeriodicSymbols {
    /// The label: the order measured on the symbols ([`measured_order`]); without a clear one
    /// only its lower bound.
    pub fn label(&self, t: &Tools) -> String {
        match measured_order(t) {
            Some(m) => psk_label(m),
            None => format!("PSK (n-Ary >= {})", 2 * self.n),
        }
    }

    /// The n-Ary of the report: the order measured on the symbols, else open.
    pub fn n_ary(&self, t: &Tools) -> Option<u32> {
        measured_order(t)
    }
}

/// The clear order of the data measured on the equalized symbols
/// ([`super::symbol_order`]), when higher than 2.
fn measured_order(t: &Tools) -> Option<u32> {
    t.symbols
        .as_ref()
        .and_then(|s| s.reading.clear_order())
        .filter(|&m| m > 2)
}

/// K-4 / H-4: X^N's line whose order the symbols check ([`line_symbols_at`]): an X⁸ line (a
/// QAM-32's first line is at X⁸ as a PSK-8's is), or an X⁴ line that is weak (share below
/// [`crate::involution::QAM_SHARE`]: a QAM's, a faded QPSK's — or a PSK-8's whose rect pulse
/// at 4 samples per symbol leaves an X⁴ line through `z⁴/|z|³`) or not of high confidence.
/// `(Br, carrier)` to demodulate at: X^N's Br, else ADP's (confidence ≥ 0.5). Not for a QAM
/// hint, an MSK pair or a line of periodic symbols (measured by [`periodic_symbols`]' own
/// run).
pub(super) fn line_symbols_at(f: &Features, x: &super::XnSummary, t: &Tools) -> Option<(f64, f64)> {
    let n = x.n_ary?;
    let weak = match n {
        8 => true,
        4 => {
            x.confidence != Some("high")
                || x.line_share
                    .is_some_and(|s| s < crate::involution::QAM_SHARE)
        }
        _ => false,
    };
    // The π/4 line pair is left alone: a π/4-DQPSK's symbols alternate between two QPSK
    // grids (`r₄` → 0, `r₈` → 1) as a PSK-8's do.
    if !weak
        || x.qam_hint
        || x.msk_like.is_some()
        || periodic_symbols(f, x, t).is_some()
        || pi4(xn_offset(t, f.kurtosis_corrected), t).is_some()
    {
        return None;
    }
    let br =
        x.br.or(t
            .adp
            .as_ref()
            .filter(|a| a.confidence >= 0.5)
            .and_then(|a| a.br))
            .filter(|b| b.is_finite() && *b > 0.0)?;
    Some((br, x.carrier?))
}

/// What the symbols demodulated at X^N's Br and carrier ([`line_symbols_at`]) say about the
/// line's order (moments `r_M` of [`super::symbol_order`]).
#[derive(Debug, Clone, Copy, PartialEq)]
enum LineSymbols {
    /// An X⁴ or X⁸ line whose symbols have the 8-fold symmetry and not the 4-fold one: `r₈`
    /// at least [`super::symbol_order::ORDER_CLEAR_8`] and `r₄` at most
    /// [`super::symbol_order::ORDER_LOWER_MAX`] of it (a QPSK has `r₄ ≥ r₈` at any SNR, a QAM
    /// too: noiseless 16-QAM 0.36 / 0.08). A PSK-8: rect at 2400 Bd sampled at 9600 Hz reads
    /// r₄ 0.05, r₈ 0.66 where its `z⁴/|z|³` has a clear X⁴ line; an X⁸ line the X⁴ lines
    /// would read as a notched QPSK reads r₄ 0.03–0.04, r₈ 0.91–0.98 on real PSK-8 records.
    /// `clear`: the reading is clear (constant modulus), so the PSK-8 may be confirmed; not
    /// clear, a star 8-QAM / 8-APSK is listed next to it.
    Eight { r4: f64, r8: f64, clear: bool },
    /// The symbols have no symmetry of the line's order: `r_N` below
    /// [`super::symbol_order::ORDER_MIN`] and a modulus with rings
    /// ([`super::symbol_order::OrderReading::qam_like`]). A QAM (QAM-32 at 25 dB, X⁸ line
    /// medium: r₈ 0.10; QAM-64 at 4 samples per symbol through 0.2 Hz fading, weak X⁴ line:
    /// r₄ 0.14), or a PSK the demodulator could not follow (5 Hz fading: r₈ 0.09) — the PSK
    /// reading is not settled, QAM is listed as its alternative. A PSK-8 / QPSK it follows
    /// reads r_N 0.25–0.96 (clean to two-path fading at 20 dB).
    NoOrder { n: u32, r: f64 },
    /// The symbols have a clear order `n` ([`super::symbol_order::OrderReading::
    /// clear_order`]: the moment above what any QAM gives, the lower ones small beside it, a
    /// constant modulus). The line's order: a demodulation at the line's Br and carrier
    /// confirms it as a strong line does (a clean PSK-8 whose X⁸ line is medium, its AOF hump
    /// a rival FSK guess) when [`line_boost_ok`]. Another order: the order is not settled.
    Clear { n: u32, r: f64 },
    /// The symbols have the line's order (or the 8-fold symmetry of [`Self::Eight`]), but only
    /// after the demodulator's AFC moved the carrier more than [`LINE_CARRIER_AGREE_BR`] × Br
    /// from the line: the line is not the carrier (a rect QPSK through an echo whose X⁴ line
    /// X^N took 0.14–0.31·Br off), so neither its carrier nor its order is settled.
    Moved { carrier: f64, demod: f64 },
}

/// [`LineSymbols::Moved`]: the demodulator's final carrier at most this × Br from the line's
/// (the K-4 tolerance of a carrier).
const LINE_CARRIER_AGREE_BR: f64 = 0.03;

/// [`LineSymbols`] of the run of [`line_symbols_at`] ([`super::Tools::line_order`]; `None`:
/// not run, or nothing to say).
fn line_symbols(f: &Features, x: &super::XnSummary, t: &Tools) -> Option<LineSymbols> {
    use super::symbol_order::{ORDER_CLEAR_8, ORDER_LOWER_MAX, ORDER_MIN};
    let n = x.n_ary?;
    let (br, carrier) = line_symbols_at(f, x, t)?;
    let so = t.line_order.as_ref()?;
    let rd = &so.reading;
    let (r4, r8) = (rd.r(4), rd.r(8));
    let r = rd.r(n);
    let reading = if (n == 4 || n == 8) && r8 >= ORDER_CLEAR_8 && r4 <= ORDER_LOWER_MAX * r8 {
        LineSymbols::Eight {
            r4,
            r8,
            clear: rd.clear_order() == Some(8),
        }
    } else if let Some(m) = rd.clear_order() {
        LineSymbols::Clear { n: m, r: rd.r(m) }
    } else {
        return (r < ORDER_MIN && rd.qam_like).then_some(LineSymbols::NoOrder { n, r });
    };
    // An order found only at another carrier confirms nothing about the line.
    let demod = so.final_carrier_hz;
    Some(
        if demod.is_finite() && (demod - carrier).abs() > LINE_CARRIER_AGREE_BR * br {
            LineSymbols::Moved { carrier, demod }
        } else {
            reading
        },
    )
}

/// [`line_boost_ok`]: X^N's line at most this × Br from the band centre X^N measured
/// independently (its clock centre): a line one tooth of a comb off (a PSK-8 through two-path
/// fading whose X⁸ line X^N took 0.125·Br below its carrier, the AFC following it) is not.
const LINE_CENTRE_AGREE_BR: f64 = 0.03;

/// [`line_boost_ok`]: the two X² lines of a pair symmetric about the carrier (within
/// [`LINE_CENTRE_AGREE_BR`] × Br) are at least this over their floor, dB…
const X2_PAIR_MIN_DB: f64 = 15.0;
/// …and within this of each other, dB.
const X2_PAIR_SPREAD_DB: f64 = 6.0;
/// [`line_boost_ok`]: an X² pair's offset from the carrier on the `k·Br/4` grid within this
/// × Br is explained by the Br (a rect pulse's clock lines, an MSK pair) — except a pair at
/// ±Br/2 without an established rect pulse ([`super::XnSummary::pair_sinc_nulls`] or the
/// hump's sinc nulls): the X² pair of an OQPSK at its own Br (rect OQPSK at 2400 Bd / 9600 Hz:
/// 34.6 / 31.3 dB at ±0.5·Br, clear QPSK symbols, raised 0.51 → 0.71 without this).
const X2_PAIR_GRID_TOL_BR: f64 = 0.03;

/// X^N's line checked on the symbols ([`line_symbols_at`]) is within
/// [`LINE_CENTRE_AGREE_BR`] × Br of the band centre X^N measured independently (no centre: no).
fn line_on_centre(f: &Features, x: &super::XnSummary, t: &Tools) -> bool {
    line_symbols_at(f, x, t).is_some_and(|(br, fc)| {
        x.centre
            .is_some_and(|c| (fc - c).abs() <= LINE_CENTRE_AGREE_BR * br)
    })
}

/// K-4 / H-4: a clear order on the symbols demodulated at X^N's line ([`LineSymbols`])
/// confirms the order as a strong line would only when nothing says the line or the Br is a
/// wrong one:
/// * X^N's line is medium or high (a low line is a weak argument for Br and carrier: a rect
///   OQPSK whose X⁴ line is low and its Br ADP's weak 2760 Bd for 1800 Bd still gives clear
///   QPSK symbols — the equalizer follows a wrong Br on a constant-modulus signal);
/// * the line agrees with X^N's band centre within [`LINE_CENTRE_AGREE_BR`] × Br (a comb's
///   tooth next to the carrier gives clear symbols once the AFC moved there; a rect OQPSK at
///   300 Bd whose X⁴ line is 0.25·Br off the centre);
/// * no strong X² pair symmetric about the carrier at an offset the Br does not explain (off
///   the `k·Br/4` grid: the X² structure of an OQPSK / MSK whose Br X^N did not get), nor at
///   ±Br/2 without an established rect pulse (an OQPSK at its own Br,
///   [`X2_PAIR_GRID_TOL_BR`]).
///
/// Without these the reading is still a line note (the PSK may be confirmed at the line's own
/// confidence); only the raise to a strong line's support is withheld.
fn line_boost_ok(f: &Features, x: &super::XnSummary, t: &Tools) -> bool {
    let Some((br, fc)) = line_symbols_at(f, x, t) else {
        return false;
    };
    if !matches!(x.confidence, Some("medium" | "high")) || !line_on_centre(f, x, t) {
        return false;
    }
    let rect = x.pair_sinc_nulls
        || x.hump_carrier
            .is_some_and(|h| h.method == super::hump::HumpMethod::Nulls);
    x2_pair(x, fc, br, X2_PAIR_MIN_DB, |q| {
        let off_grid = (q - q.round()).abs() / 4.0 > X2_PAIR_GRID_TOL_BR;
        // ±Br/2: an OQPSK's pair unless a rect pulse explains it.
        off_grid || q.round() == 2.0 && !rect
    })
    .is_none()
}

/// `fz`, a frequency of `z²` in `[0, sr)`, lies on a low clock line `k·Br` (1 ≤ k ≤ 4) or
/// on its image `sr − k·Br`, within [`ORDER_LINE_TOL_BR`] × Br. Higher harmonics or further
/// folds are not taken: with them nearly any frequency is a clock line (an OQPSK's X² line at
/// 3000 Hz is 7 × 1800 − 9600).
fn z2_clock_line(fz: f64, br: f64, sr: f64) -> bool {
    let fz = fz.rem_euclid(sr);
    (1..=4).any(|k| {
        let kb = f64::from(k) * br;
        (fz - kb).abs() <= ORDER_LINE_TOL_BR * br
            || (fz - (sr - kb)).abs() <= ORDER_LINE_TOL_BR * br
    })
}

/// `unsettled_line`: an X² pair off the `k·Br/4` grid unsettles the Br from this strength,
/// dB…
const X2_PAIR_UNSETTLE_DB: f64 = 25.0;
/// …within this × Br of the carrier.
const X2_PAIR_UNSETTLE_MAX_BR: f64 = 0.75;

/// A strong X² pair symmetric about the carrier `fc` (within [`LINE_CENTRE_AGREE_BR`] × Br;
/// both at least `min_db`, within [`X2_PAIR_SPREAD_DB`] of each other) whose offset `q` in
/// quarters of `br` passes `pick`: `(offset Hz, lower dB, upper dB)`.
fn x2_pair(
    x: &super::XnSummary,
    fc: f64,
    br: f64,
    min_db: f64,
    pick: impl Fn(f64) -> bool,
) -> Option<(f64, f64, f64)> {
    let x2: Vec<&super::XnLine> = x.order_lines.iter().filter(|l| l.n == 2).collect();
    x2.iter().enumerate().find_map(|(i, a)| {
        x2[i + 1..].iter().find_map(|b| {
            let off = (a.carrier - fc).abs();
            ((a.carrier + b.carrier - 2.0 * fc).abs() <= LINE_CENTRE_AGREE_BR * br
                && a.prominence_db.min(b.prominence_db) >= min_db
                && (a.prominence_db - b.prominence_db).abs() <= X2_PAIR_SPREAD_DB
                && pick(4.0 * off / br))
            .then_some((off, a.prominence_db, b.prominence_db))
        })
    })
}

/// `b` is a multiple of the frame rate (within 0.02 of a frame line): a line of the frame
/// comb. The frame rate is `Br / symbols per frame` with the frame length rounded to whole
/// symbols (STANAG 4285: 2400.03 / 256 = 9.3751 Hz, ADP's 1387.495 Bd 148.0 of it), not the
/// comb's measured spacing.
fn frame_multiple(b: f64, p: &PeriodicSymbols) -> bool {
    let fs = p.frame_symbols.round();
    fs >= 1.0 && p.br > 0.0 && {
        let k = b / (p.br / fs);
        k >= 0.5 && (k - k.round()).abs() <= 0.02
    }
}

/// With a clear order measured on the symbols, the demodulator's carrier when X^N's `xc`
/// differs from it by more than [`CARRIER_TOOTH_SHARE`] of a comb tooth.
fn tooth_carrier(t: &Tools, ps: &PeriodicSymbols, xc: Option<f64>) -> Option<f64> {
    let so = t.symbols.as_ref()?;
    ps.n_ary(t)?;
    let fc = xc?;
    ((so.final_carrier_hz - fc).abs() > CARRIER_TOOTH_SHARE * ps.frame_hz / f64::from(ps.n))
        .then_some(so.final_carrier_hz)
}

/// [`periodic_symbols`] unless the symbols measured the line's own order or lower (the data
/// have the line's symmetry: no periodic part needed).
pub(super) fn periodic_reading(
    f: &Features,
    x: &super::XnSummary,
    t: &Tools,
) -> Option<PeriodicSymbols> {
    let p = periodic_symbols(f, x, t)?;
    let low = t
        .symbols
        .as_ref()
        .and_then(|s| s.reading.clear_order())
        .is_some_and(|m| m <= p.n);
    (!low).then_some(p)
}

/// K-4: X^N's chosen line of order N = 2 or 4 is the line of a periodic part of the symbols
/// (a serial-tone modem's sync and probes), not of every symbol. A modulation whose every
/// symbol has the order's symmetry makes `z^N` constant apart from the clock (BPSK: `z²` = 1
/// at every symbol): its line holds most of `z^N`'s power and has no neighbours closer than
/// the clock sidelines ±Br (an RRC pulse is orthogonal to its shifts, so even periodic data
/// leaves the cross terms without a line next to the carrier). When only some symbols have
/// the symmetry (STANAG 4285: an 80-symbol BPSK sync in each 256-symbol frame of scrambled
/// 8-PSK), `z^N` is switched at the frame rate: its line holds a small share
/// ([`FRAME_LINE_SHARE_MAX`] of a full line's at the SNR, [`FULL_LINE_SHARE`]) and is flanked
/// by a frame comb as strong as itself ([`FRAME_COMB_DB`]) at a spacing far below Br
/// ([`FRAME_COMB_MAX_BR`]), on a signal that is mostly on ([`FRAME_MIN_DUTY`]) and is no FSK
/// ([`FSK_DWELL_SYMBOLS`]). The rest of the symbols then have a higher order, at least 2·N;
/// which one is measured on the equalized symbols ([`super::symbol_order`]).
pub(super) fn periodic_symbols(
    f: &Features,
    x: &super::XnSummary,
    t: &Tools,
) -> Option<PeriodicSymbols> {
    let n = x
        .order
        .filter(|&n| (n == 2 || n == 4) && x.n_ary == Some(n))?;
    if x.msk_like.is_some() || x.qam_hint || f.duty < FRAME_MIN_DUTY {
        return None;
    }
    let snr = 10f64.powf(f.snr_db.clamp(-30.0, 60.0) / 10.0);
    let full = FULL_LINE_SHARE
        .iter()
        .find(|(k, _)| *k == n)
        .map_or(0.85, |(_, v)| *v)
        * (snr / (1.0 + snr)).powi(n as i32);
    if x.line_share
        .is_none_or(|s| s >= FRAME_LINE_SHARE_MAX * full * f.duty.min(1.0))
    {
        return None;
    }
    let sp = x.side_pair?;
    if sp.weaker_db() < FRAME_COMB_MIN_DB
        || sp.line_db - sp.lower_db.max(sp.upper_db) > FRAME_COMB_DB
    {
        return None;
    }
    // X^N's own clock sidelines, unless a strong ADP clock is within 1 % of them (the
    // sidelines are flanked by the frame comb too, and its tooth can win: 2388 for 2400 Bd
    // with 12 Hz frames).
    let adp_strong = t
        .adp
        .as_ref()
        .filter(|a| a.confidence >= 0.5 && !weak_envelope_clock(t))
        .and_then(|a| a.br);
    let (br, br_from_pair) = match (x.clock_pair, adp_strong) {
        (Some(c), Some(b)) if rel_err(b, c.spacing) <= 0.01 => (b, false),
        (Some(c), _) => (c.spacing, true),
        (None, _) => (x.br.or(t.adp.as_ref().and_then(|a| a.br))?, false),
    };
    if !(br.is_finite() && br > 0.0 && sp.spacing > 0.0 && sp.spacing <= FRAME_COMB_MAX_BR * br) {
        return None;
    }
    // Two AOF tones dwelling for many symbols: an FSK, whose idle characters repeat.
    let dwelling = t.aof.as_ref().map_or(0, |a| {
        a.tone_run_p90_s
            .iter()
            .flatten()
            .filter(|&&d| d * br >= FSK_DWELL_SYMBOLS)
            .count()
    });
    if dwelling >= 2 {
        return None;
    }
    Some(PeriodicSymbols {
        n,
        frame_hz: sp.spacing,
        br,
        br_from_pair,
        frame_symbols: br / sp.spacing,
    })
}

/// The analog FM reading of [`FM_TRACK_MIN`]: `(period s, autocorrelation, lowest and highest
/// AOF tone Hz)`; none for a keyed track ([`keyed_runs`]).
fn fm_image(t: &Tools) -> Option<(f64, f64, f64, f64)> {
    fm_track(t).filter(|_| keyed_runs(t).is_none())
}

/// [`clock_off_run_grid`]: ADP's symbol `1/Br` in grid steps within this of a whole number
/// fits the grid.
const RUN_GRID_CLOCK_TOL: f64 = 0.15;

/// ADP's clock `(Br, step)` that does not fit the grid of keyed runs ([`keyed_runs`]): its
/// symbol `1/Br` is no whole number of grid steps (`1/(Br·step)` more than
/// [`RUN_GRID_CLOCK_TOL`] from a whole number ≥ 1). The grid is the finest step every interval
/// is a multiple of — a bit, half a bit (ITA-2's 1.5 stop bits), or a fraction of it where
/// AOF's hop quantises the runs (an FSK at 50 Bd, 24 kHz: 6.67 ms, a third of a bit) — so the
/// keying's symbol is a whole number of steps (and ADP at twice its rate, on a half-bit grid,
/// one step); a line of
/// the keying's repetition (an ITA-2 idling on RY at 75 Bd: ADP at 35.0 Bd, 4.29 steps of
/// 1/150 s) is not.
///
/// Where AOF's blocks are too long for the grid (an RY at 75 Bd / 850 Hz: blocks of 9.5 ms,
/// coherence 0.69), a weak clock (confidence below [`TONE_CLOCK_MIN`]) is tested against the
/// tone runs instead: a quarter of them shorter than [`RUN_CLOCK_SHORT`] of its symbol
/// (random keying has a quarter of its runs one symbol long) — the step is then that lower
/// quartile.
fn clock_off_run_grid(t: &Tools) -> Option<(f64, f64)> {
    let adp = t.adp.as_ref()?;
    let b = adp.br.filter(|b| b.is_finite() && *b > 0.0)?;
    if let Some(g) = keyed_runs(t) {
        let x = 1.0 / (b * g.step_s);
        return (g.step_s > 0.0 && (x.round() < 1.0 || (x - x.round()).abs() > RUN_GRID_CLOCK_TOL))
            .then_some((b, g.step_s));
    }
    let p = t.aof.as_ref()?.run_p25_s?;
    (adp.confidence < TONE_CLOCK_MIN && p > 0.0 && p * b < RUN_CLOCK_SHORT).then_some((b, p))
}

/// [`clock_off_run_grid`]: the lower quartile of the tone runs under this × a weak clock's
/// symbol `1/Br` (RY at 75 Bd / 850 Hz: 11.9 ms against ADP's 35.0 Bd, 0.42).
const RUN_CLOCK_SHORT: f64 = 0.5;

/// K-1 / K-4: the intervals between the transitions of AOF's track lie on a grid
/// ([`super::AofSummary::run_grid`], coherence at least [`RUN_GRID_KEYED`]): the tones dwell
/// in runs of whole bits (half bits: ITA-2's 1.5 stop bits), a keying. An ITA-2 idling on RY
/// at 75 Bd repeats every two characters (0.2 s, an image line's period) and its 1.5 stop
/// bits put every other character half a bit off the bit clock, so ADP's clock at 75 Bd
/// cancels; its intervals still lie on half bits (coherence 0.97–1.0 over 45.45–75 Bd, 170–850
/// Hz, 12–30 dB) where an image's frequency runs have any length (the synthetic facsimile:
/// 0.32–0.48).
fn keyed_runs(t: &Tools) -> Option<super::RunGrid> {
    t.aof
        .as_ref()?
        .run_grid
        .filter(|g| g.coherence >= RUN_GRID_KEYED)
}

/// The image-line repetition of AOF's track that [`fm_image`] reads as an analog FM, keyed or
/// not.
fn fm_track(t: &Tools) -> Option<(f64, f64, f64, f64)> {
    let a = t.aof.as_ref()?;
    let adp_conf = t
        .adp
        .as_ref()
        .filter(|a| a.br.is_some())
        .map_or(0.0, |a| a.confidence);
    let tp = a.track_period?;
    let (per, corr) = (tp.period_s, tp.corr);
    (a.good_fraction >= 0.5
        && per >= super::TRACK_PERIOD_S.0
        && corr >= tp.half_corr + FM_PEAK_MARGIN
        && a.tones.len() >= 2
        && adp_conf < 0.5
        && t.harmonics
            .as_ref()
            .is_none_or(|x| x.n_ary.is_none() && x.msk_like.is_none())
        && corr >= FM_TRACK_MIN)
        .then(|| (per, corr, a.tones[0], a.tones[a.tones.len() - 1]))
}

fn weak_envelope_clock(t: &Tools) -> bool {
    t.adp.as_ref().is_some_and(|a| {
        a.br.is_some()
            && a.detector == Some(Detector::Envelope)
            && !a.both
            && a.confidence < ENVELOPE_CLOCK_MIN
    })
}

/// Clear lines of X^N's chosen order, away from its carrier and its ±Br/2 sidelines, that
/// make an order-line comb ([`periodic_data`]).
const ORDER_COMB_LINES: usize = 3;

/// Periodic data (a frame's preamble and probes): a line comb in the plain spectrum (≥ 5
/// lines in band) or in X^N's chosen order (≥ [`ORDER_COMB_LINES`] clear lines that are not
/// its carrier or a ±Br/2 sideline of X^N's Br — else ADP's —, within 0.05·Br; without
/// either Br the order comb is not tested). A frame-less PSK has neither: X^N's order shows
/// its carrier and at most the ±Br/2 sidelines.
fn periodic_data(x: &super::XnSummary, t: &Tools) -> bool {
    if x.plain_comb {
        return true;
    }
    let br = x.br.or(t.adp.as_ref().and_then(|a| a.br));
    let (Some(n), Some(fc), Some(b)) = (x.order, x.carrier, br.filter(|b| *b > 0.0)) else {
        return false;
    };
    let explained = |d: f64| {
        [0.0, 0.5, -0.5]
            .iter()
            .any(|k| (d - k * b).abs() <= 0.05 * b)
    };
    x.order_lines
        .iter()
        .filter(|l| l.n == n && l.clear && !explained(l.carrier - fc))
        .count()
        >= ORDER_COMB_LINES
}

/// ADP's clock for an FSK / MFSK / MSK is weak: below [`TONE_CLOCK_MIN`], one detector only,
/// and the Br of X^N's MSK line pair does not agree within 1 % (X^N's other Br is often
/// ADP's own) — a line of a
/// character comb of periodic keying can give it.
fn weak_tone_clock(t: &Tools) -> bool {
    let Some(a) = t.adp.as_ref() else {
        return false;
    };
    let Some(b) = a.br.filter(|b| *b > 0.0) else {
        return false;
    };
    let backed = t
        .harmonics
        .as_ref()
        .and_then(|x| x.msk_like)
        .is_some_and(|m| m.1 > 0.0 && rel_err(m.1, b) <= 0.01);
    !a.both && a.confidence < TONE_CLOCK_MIN && !backed
}

/// ADP's Br as a harmonic of the keying rate: `(runs, k, Br/k)` when the lower quartile of
/// AOF's tone runs lasts `runs` ≥ [`KEYING_HARMONIC_MIN`] symbols of ADP's Br (`k` = the
/// nearest integer; an estimate only, as the runs of a channel-smeared keying can be split).
///
/// With AOF's blocks short against ADP's symbol (block ≤ [`FINE_BLOCK_SYMBOLS`] of a symbol at
/// the sample rate `sr`, so a one-symbol run measures ≈ 1.1–1.2 symbols) the bound is
/// [`KEYING_HARMONIC_FINE`]: twice the keying rate, the half-bit lattice of an ITA-2 with 1.5
/// stop bits (runs of 2, 3, 4… half bits, never one).
///
/// Not when X^N's own Br is that keying rate (within 1 %): the rate is then measured
/// ([`xn_keying_br`]; an MFSK-3 at 600 Bd with h = 1 on which ADP locked at 1200 Bd).
fn keying_harmonic(t: &Tools, sr: f64) -> Option<(f64, u32, f64)> {
    run_harmonic(t, sr).filter(|_| xn_keying_br(t, sr).is_none())
}

/// X^N's Br when it is the keying rate that AOF's tone runs put ADP's Br a harmonic of
/// ([`run_harmonic`]).
fn xn_keying_br(t: &Tools, sr: f64) -> Option<f64> {
    let (_, k, _) = run_harmonic(t, sr)?;
    let b = t.adp.as_ref().and_then(|a| a.br)?;
    t.harmonics
        .as_ref()
        .and_then(|x| x.br)
        .filter(|&xb| xb > 0.0 && rel_err(xb, b / f64::from(k)) <= 0.01)
}

/// AOF's tone runs put ADP's Br at a harmonic of the keying rate ([`keying_harmonic`]).
fn run_harmonic(t: &Tools, sr: f64) -> Option<(f64, u32, f64)> {
    let b = t.adp.as_ref().and_then(|a| a.br).filter(|b| *b > 0.0)?;
    let a = t.aof.as_ref()?;
    let p = a.run_p25_s?;
    let r = p * b;
    let fine = sr > 0.0 && a.block as f64 / sr * b <= FINE_BLOCK_SYMBOLS;
    let min = if fine {
        KEYING_HARMONIC_FINE
    } else {
        KEYING_HARMONIC_MIN
    };
    (r >= min).then(|| {
        let k = r.round().max(2.0);
        (r, k as u32, b / k)
    })
}

/// The representative spacing of AOF's tones: the grid step, else the span over the gaps.
fn rep_spacing(a: &super::AofSummary) -> f64 {
    let (lo, hi) = (
        a.tones.first().copied().unwrap_or(0.0),
        a.tones.last().copied().unwrap_or(0.0),
    );
    a.spacing
        .unwrap_or((hi - lo) / (a.tones.len().max(2) - 1) as f64)
        .max(1e-9)
}

/// An AOF tone within 0.03 × [`rep_spacing`] of the carrier `fc` holds at least
/// [`DWELL_RATIO`] times the blocks of every other tone: the dwell of a rect-pulse PSK between
/// its phase steps (FSK tones share the blocks).
fn dwell_tone(a: &super::AofSummary, fc: f64) -> bool {
    let sp = rep_spacing(a);
    let count = |i: usize| a.counts.get(i).copied().unwrap_or(0);
    (0..a.tones.len()).any(|i| {
        let c = count(i);
        (a.tones[i] - fc).abs() <= 0.03 * sp
            && c > 0
            && (0..a.tones.len()).all(|j| j == i || DWELL_RATIO * count(j) as f64 <= c as f64)
    })
}

/// The frequency `fz` of a line of `z^N` lies on a clock line `k·Br` (1 ≤ k ≤ 8) folded at
/// the sample rate `sr` (`m·sr ± k·Br`, m ≠ 0): a product of the clock and aliasing (a
/// carrier near sr/N), not of the modulation. Unfolded (m = 0) clock lines count only where
/// their cause holds — a rect pulse (`rect`: the hump's sinc nulls were found) at a few
/// samples per symbol (sr/Br ≤ [`CLOCK_FEW_SPS`]) or a carrier `fc` at sr/4 (within
/// 0.1·Br): at a standard HF carrier (1800 Hz, Br 600 / 1200 / 2400; 1500 Hz, Br 1200) 2·Fc,
/// 2·Fc ± Br/2 and 4·Fc are multiples of Br, and an MSK's X² pair or a QPSK's X⁴ line there
/// is no clock line, also for an RRC signal at 2400 Bd sampled at 8000–12000 Hz. A folded
/// position that is also an unfolded multiple of Br (sr a multiple of Br: 9600 Hz at 2400 Bd)
/// is judged as unfolded.
fn at_clock_line(fz: f64, br: f64, sr: f64, fc: f64, rect: bool) -> bool {
    let unfolded = (rect && sr / br <= CLOCK_FEW_SPS) || (fc - sr / 4.0).abs() <= 0.1 * br;
    let k0 = (fz.abs() / br).round();
    if k0 >= 1.0 && (fz.abs() - k0 * br).abs() <= ORDER_LINE_TOL_BR * br {
        return unfolded;
    }
    (-4..=4).filter(|&m| m != 0).any(|m| {
        (1..=8).any(|k| {
            let c = f64::from(m) * sr;
            let kb = f64::from(k) * br;
            (fz - (c + kb)).abs() <= ORDER_LINE_TOL_BR * br
                || (fz - (c - kb)).abs() <= ORDER_LINE_TOL_BR * br
        })
    })
}

/// Fewest plain-spectrum lines in band that make a line comb (periodic data), as X^N's
/// `COMB_TONES`.
const LINE_COMB: usize = 5;

/// Two switching tones of an FSK spaced `k`·Br/2 (1 ≤ k ≤ 16, within
/// [`TONE_LINES_TOL_BR`]·Br), as `(f1, f2, k)`: X^N's FSK pair of the plain spectrum
/// ([`super::XnSummary::plain_fsk`]: two strong comparable lines that switch), else the
/// closest such pair of the plain spectrum's lines in the active band whose two lines are
/// both AOF tones (the signal dwells on each: they switch). Never with a line comb (X^N's,
/// or [`LINE_COMB`] lines in band: the frame comb of periodic data). A residual carrier
/// with a spur is none: the spur is no tone AOF dwells on.
fn fsk_tone_lines(
    f: &Features,
    x: &super::XnSummary,
    aof_tones: &[f64],
    br: f64,
) -> Option<(f64, f64, u32)> {
    let spaced = |a: f64, b: f64| {
        let d = (b - a).abs();
        let k = (2.0 * d / br).round();
        ((1.0..=16.0).contains(&k) && (d - k * br / 2.0).abs() <= TONE_LINES_TOL_BR * br)
            .then_some((a.min(b), a.max(b), k as u32))
    };
    if let Some((a, b)) = x.plain_fsk {
        return spaced(a, b);
    }
    let (lo, hi) = f.active_band;
    let v: Vec<f64> = f
        .lines
        .iter()
        .map(|l| l.freq)
        .filter(|&l| l >= lo && l <= hi)
        .collect();
    if x.plain_comb || v.len() >= LINE_COMB {
        return None;
    }
    let dwelt = |l: f64| {
        aof_tones
            .iter()
            .any(|t| (t - l).abs() <= TONE_LINES_TOL_BR * br)
    };
    let mut best: Option<(f64, f64, u32)> = None;
    for (i, &a) in v.iter().enumerate() {
        for &b in &v[i + 1..] {
            if let Some(p) = spaced(a, b).filter(|_| dwelt(a) && dwelt(b))
                && best.is_none_or(|q| q.1 - q.0 > p.1 - p.0)
            {
                best = Some(p);
            }
        }
    }
    best
}

/// Lines of an X^N order that make [`xn_tone_comb`]'s comb stand at least this much over their
/// floor (C4FM's X⁴ tone lines through 0.5–2 Hz flat fading at 15–25 dB: 14–22 dB, not
/// clear; noise peaks of the order lines up to about 11 dB).
const TONE_COMB_LINE_DB: f64 = 12.0;
/// [`xn_tone_comb`]: the comb's step lies within these shares of AOF's mean tone spacing (AOF
/// reads a 4-level CPFSK whose frequency pulse never dwells, C4FM at 10 samples per symbol,
/// 8–10 % short).
const TONE_COMB_STEP: (f64, f64) = (0.8, 1.25);
/// [`xn_tone_comb`]: each AOF tone within this share of the step of its comb line (C4FM's
/// outer tones through fading: 0.12–0.14).
const TONE_COMB_SNAP: f64 = 0.2;
/// [`xn_tone_comb`]: the comb's lines lie on a regular grid within this share of the step
/// (X^N's lines are exact to a fraction of a hertz).
const TONE_COMB_REGULAR: f64 = 0.01;

/// MFSK tones from X^N's lines: a regular comb of lines of one order (at least
/// [`TONE_COMB_LINE_DB`], spacing within [`TONE_COMB_REGULAR`] of a step), one per AOF tone,
/// with a step within [`TONE_COMB_STEP`] of AOF's mean spacing and each AOF tone within
/// [`TONE_COMB_SNAP`] of a step of its line — the lines of a continuous-phase keying at its
/// tones (C4FM: `z⁴` of a 4-level CPFSK with h = ¼ has a line on each tone). AOF's estimate
/// of a keying whose frequency never dwells is pulled towards the centre (C4FM at 48 kHz
/// through flat fading: spacing 1068–1094 Hz instead of 1200), X^N's lines are exact.
/// Returns the lines and their step (`None`: no such comb, or fewer than three AOF tones).
fn xn_tone_comb(x: &super::XnSummary, tones: &[f64]) -> Option<(Vec<f64>, f64)> {
    let k = tones.len();
    if k < 3 {
        return None;
    }
    let sp = (tones[k - 1] - tones[0]) / (k - 1) as f64;
    if sp.is_nan() || sp <= 0.0 {
        return None;
    }
    let mut orders: Vec<u32> = x.order_lines.iter().map(|l| l.n).collect();
    orders.sort_unstable();
    orders.dedup();
    let mut best: Option<(f64, Vec<f64>, f64)> = None;
    for n in orders {
        let mut lines: Vec<f64> = x
            .order_lines
            .iter()
            .filter(|l| l.n == n && l.prominence_db >= TONE_COMB_LINE_DB)
            .map(|l| l.carrier)
            .collect();
        lines.sort_by(f64::total_cmp);
        lines.dedup_by(|a, b| (*a - *b).abs() <= 1e-3 * sp);
        // The line nearest each AOF tone; a comb of k of them.
        let pick: Option<Vec<f64>> = tones
            .iter()
            .map(|&t| {
                lines
                    .iter()
                    .copied()
                    .min_by(|a, b| (a - t).abs().total_cmp(&(b - t).abs()))
            })
            .collect();
        let Some(pick) = pick else { continue };
        let step = (pick[k - 1] - pick[0]) / (k - 1) as f64;
        if !(step >= TONE_COMB_STEP.0 * sp && step <= TONE_COMB_STEP.1 * sp) {
            continue;
        }
        let regular = pick
            .iter()
            .enumerate()
            .all(|(i, &l)| (l - (pick[0] + i as f64 * step)).abs() <= TONE_COMB_REGULAR * step);
        let near = tones
            .iter()
            .zip(&pick)
            .all(|(t, l)| (t - l).abs() <= TONE_COMB_SNAP * step);
        if !(regular && near) {
            continue;
        }
        let err: f64 = tones.iter().zip(&pick).map(|(t, l)| (t - l).abs()).sum();
        if best.as_ref().is_none_or(|b| err < b.0) {
            best = Some((err, pick, step));
        }
    }
    best.map(|b| (b.1, b.2))
}

/// Whether AOF's tones are the four tones of the C4FM-like comb of `o` (carrier Br/8 from
/// the line, tones at ±Br/8 and ±3·Br/8): four tones, each within 0.1·Br of its grid
/// position.
fn on_c4fm_grid(tones: &[f64], o: XnOffset) -> bool {
    let fc = o.pi4_carrier();
    tones.len() == 4
        && tones
            .iter()
            .zip([-3.0, -1.0, 1.0, 3.0])
            .all(|(t, k)| (t - (fc + k * o.br / 8.0)).abs() <= 0.1 * o.br)
}

/// The parameters of the report for the top class.
fn parameters(class: SignalClass, label: &str, f: &Features, t: &Tools) -> Parameters {
    let mut p = Parameters::default();
    if let Some(a) = t.adp.as_ref().filter(|a| a.br.is_some()) {
        p.br = a.br;
        p.br_confidence = Some(a.confidence);
        p.br_source = Some("ADP".into());
    }
    let xn = t.harmonics.as_ref();
    let aof_eff = effective_aof(t);
    let aof = aof_eff.as_ref().map(|(a, _)| a);
    let xn_off = xn_offset(t, f.kurtosis_corrected);
    let pi4 = pi4(xn_off, t);
    match class {
        SignalClass::Cw => {
            p.carrier = f.lines.first().map(|l| l.freq);
            p.br = None;
            p.br_confidence = None;
            p.br_source = None;
        }
        SignalClass::Psk | SignalClass::Qam => {
            if let Some(x) = xn {
                p.carrier = x.carrier;
                p.n_ary = x.n_ary;
                // The label's order where `decide` read another than X^N's (a medium X^16
                // line as PSK-8, an X⁸ line over X⁴ comb lines as QPSK).
                if let Some(m) = [2u32, 4, 8].into_iter().find(|&m| label == psk_label(m)) {
                    p.n_ary = Some(m);
                }
                // The QAM guess of ambiguous QAM evidence (or of symbols without the line's
                // symmetry) has no order: only a QAM hint gives one.
                if class == SignalClass::Qam && !x.qam_hint {
                    p.n_ary = None;
                }
                if let Some((fc, br, _, _)) = x.msk_like {
                    p.carrier = Some(fc);
                    if p.br.is_none() {
                        p.br = Some(br);
                        p.br_source = Some("X^N line pair".into());
                    }
                }
                if let (Some(b), None) = (x.br, p.br) {
                    p.br = Some(b);
                    p.br_source = Some("X^N".into());
                }
                // A weak envelope-only clock (and X^N's Br given from it) with periodic data
                // (a line comb of the plain spectrum or of X^N: a frame's probes) is no Br.
                if weak_envelope_clock(t)
                    && periodic_data(x, t)
                    && p.br_source.as_deref() == Some("ADP")
                    && x.br
                        .is_none_or(|xb| p.br.is_some_and(|b| rel_err(xb, b) <= 0.01))
                {
                    p.br = None;
                    p.br_confidence = None;
                    p.br_source = None;
                }
                // The line of periodic symbols: the n-Ary is the order measured on the
                // symbols (else open), and X^N's own clock sidelines give the Br when ADP's
                // clock does not agree with them (a frame comb's line).
                if let Some(ps) = periodic_reading(f, x, t) {
                    p.n_ary = ps.n_ary(t);
                    // X^N's line can be a tooth of the frame comb next to the carrier; the
                    // demodulator that measured a clear order tracked the carrier itself.
                    if let Some(fc) = tooth_carrier(t, &ps, p.carrier) {
                        p.carrier = Some(fc);
                    }
                    let adp_agrees = !weak_envelope_clock(t)
                        && t.adp
                            .as_ref()
                            .and_then(|a| a.br.filter(|_| a.confidence >= 0.5))
                            .is_some_and(|b| rel_err(b, ps.br) <= 0.01);
                    if ps.br_from_pair && !adp_agrees {
                        p.br = Some(ps.br);
                        p.br_confidence = None;
                        p.br_source = Some("X^N clock sidelines".into());
                    }
                }
                // π/4-DQPSK: the X⁴ "carrier" is Br/8 off the carrier.
                if let (Some(Pi4::Linear(_) | Pi4::Likely(_)), Some(o)) = (pi4, xn_off) {
                    p.carrier = Some(o.pi4_carrier());
                }
            }
        }
        SignalClass::Msk => {
            if let Some((fc, br, t1, t2)) = xn.and_then(|x| x.msk_like) {
                p.carrier = Some(fc);
                p.tones = vec![t1, t2];
                p.shift_hz = Some(t2 - t1);
                if p.br.is_none() {
                    p.br = Some(br);
                    p.br_source = Some("X^N line pair".into());
                }
            } else if let Some(a) = aof {
                p.tones = a.tones.clone();
                p.shift_hz = a.tones.last().zip(a.tones.first()).map(|(h, l)| h - l);
                p.carrier = p
                    .tones
                    .first()
                    .zip(p.tones.last())
                    .map(|(l, h)| 0.5 * (l + h));
            }
            p.n_ary = Some(2);
            p.tone_count = Some(2);
            p.h = p.br.zip(p.shift_hz).map(|(b, s)| s / b);
        }
        SignalClass::Mfsk
            if pi4 == Some(Pi4::Fsk)
                && aof.is_none_or(|a| {
                    a.tones.len() < 3 || xn_off.is_some_and(|o| on_c4fm_grid(&a.tones, o))
                }) =>
        {
            // The C4FM-like MFSK-4 from the X⁴ comb: tones at ±Br/8 and ±3·Br/8 (the line
            // gives them within a fraction of a Hz; AOF's tones of a 4-level CPFSK with h = ¼
            // are 5–15 % of the spacing off, the spacing 8 % short at 48 kHz).
            if let Some(o) = xn_off {
                let fc = o.pi4_carrier();
                p.carrier = Some(fc);
                p.tones = [-3.0, -1.0, 1.0, 3.0]
                    .iter()
                    .map(|k| fc + k * o.br / 8.0)
                    .collect();
                p.spacing_hz = Some(o.br / 4.0);
                p.shift_hz = Some(0.75 * o.br);
                p.tone_count = Some(4);
                p.n_ary = Some(4);
            }
        }
        SignalClass::Fsk2 | SignalClass::Mfsk => {
            if let Some(a) = aof {
                p.tones = a.tones.clone();
                p.spacing_hz = a.spacing;
                // An FSK-2's tones as X^N's exact plain-spectrum lines when they match AOF's.
                if class == SignalClass::Fsk2
                    && a.tones.len() == 2
                    && let Some((l1, l2)) = xn.and_then(|x| x.plain_fsk.or(x.fsk_like))
                {
                    let (l1, l2) = (l1.min(l2), l1.max(l2));
                    let sh = a.tones[1] - a.tones[0];
                    if sh > 0.0
                        && (l1 - a.tones[0]).abs() <= TONE_LINE_SNAP * sh
                        && (l2 - a.tones[1]).abs() <= TONE_LINE_SNAP * sh
                    {
                        p.tones = vec![l1, l2];
                        p.spacing_hz = Some(l2 - l1);
                    }
                }
                // An MFSK's tones as X^N's comb of exact lines on them.
                if class == SignalClass::Mfsk
                    && let Some((lines, step)) = xn.and_then(|x| xn_tone_comb(x, &a.tones))
                {
                    p.tones = lines;
                    p.spacing_hz = Some(step);
                }
                p.shift_hz = p.tones.last().zip(p.tones.first()).map(|(h, l)| h - l);
                p.tone_count = Some(if class == SignalClass::Fsk2 {
                    2
                } else {
                    a.grid_n.unwrap_or(a.tones.len()).max(a.tones.len())
                });
                p.n_ary = p.tone_count.map(|n| n as u32);
                if class == SignalClass::Fsk2 {
                    p.h = p.br.zip(p.shift_hz).map(|(b, s)| s / b);
                }
            } else if let Some((f1, f2)) = xn.and_then(|x| x.fsk_like) {
                p.tones = vec![f1, f2];
                p.shift_hz = Some(f2 - f1);
                p.tone_count = Some(2);
                p.n_ary = Some(2);
                p.h = p.br.map(|b| (f2 - f1) / b);
            }
        }
        SignalClass::Ofdm => {
            if let Some(o) = &t.find_ct {
                p.ofdm = Some(OfdmParams {
                    channels: o.channels,
                    spacing_hz: o.shift_exact.unwrap_or(o.shift),
                    symbol_rate: o.br_exact.unwrap_or(o.br),
                    lu: o.lu,
                    lg: o.lg,
                    k: o.k,
                });
                p.br = Some(o.br_exact.unwrap_or(o.br));
                p.br_confidence = None;
                p.br_source = Some("ADP for OFDM".into());
                p.spacing_hz = Some(o.shift_exact.unwrap_or(o.shift));
                p.tone_count = o.channels;
            }
        }
        SignalClass::Multitone => {
            if let Some(m) = t.multitone.as_ref().filter(|m| m.confident) {
                p.spacing_hz = Some(m.spacing_hz);
                p.tone_count = Some(m.positions);
                p.br = Some(m.br);
                p.br_confidence = Some(m.confidence);
                p.br_source = Some("Multitone grid".into());
            } else if let Some(ps) = &t.pseudo {
                p.spacing_hz = Some(ps.spacing_hz);
                p.tone_count = Some(ps.tones);
                if let Some(b) = ps.br {
                    p.br = Some(b);
                    p.br_source = Some("pseudo-OFDM envelope".into());
                }
            } else {
                p.tones = f.lines.iter().map(|l| l.freq).collect();
                p.tones.sort_by(f64::total_cmp);
                p.tone_count = Some(p.tones.len());
            }
        }
        SignalClass::Pulsed => {
            p.prf_hz = t.adp.as_ref().and_then(|a| a.pulse_prf.or(a.burst_rate));
            p.chirp_rate_hz_s = f.chirp_rate_hz_s.filter(|_| f.chirp_share >= 0.25);
            p.br = None;
            p.br_confidence = None;
            p.br_source = None;
        }
        SignalClass::Analog => {
            if f.strongest_line_share >= 0.1 {
                p.carrier = f.lines.first().map(|l| l.freq);
            }
            // An analog FM (facsimile): the extreme frequencies (black / white) and their
            // centre. An AM reading (a carrier with sidebands) keeps its carrier line.
            if label == FM_LABEL
                && let Some((_, _, lo, hi)) = fm_image(t)
            {
                p.tones = vec![lo, hi];
                p.shift_hz = Some(hi - lo);
                p.carrier = Some(0.5 * (lo + hi));
            }
            p.br = None;
            p.br_confidence = None;
            p.br_source = None;
        }
        SignalClass::Noise | SignalClass::NoiseLike | SignalClass::Unknown => {}
    }
    // ADP's clock at a harmonic of the keying rate is no Br of an FSK / MFSK / MSK (Apply
    // would write it, and h from it); the rate it implies is only an estimate, in the
    // evidence.
    if matches!(
        class,
        SignalClass::Fsk2 | SignalClass::Mfsk | SignalClass::Msk
    ) && (keying_harmonic(t, f.sample_rate).is_some() || clock_off_run_grid(t).is_some())
    {
        p.br = None;
        p.br_confidence = None;
        p.br_source = None;
        p.h = None;
        // An MSK's Br from X^N's line pair is measured without ADP: kept.
        if class == SignalClass::Msk
            && let Some((_, br, _, _)) = t.harmonics.as_ref().and_then(|x| x.msk_like)
            && br.is_finite()
            && br > 0.0
        {
            p.br = Some(br);
            p.br_source = Some("X^N line pair".into());
            p.h = p.shift_hz.map(|s| s / br);
        }
    }
    // ADP at a harmonic of a keying rate X^N measured: X^N's Br.
    if matches!(
        class,
        SignalClass::Fsk2 | SignalClass::Mfsk | SignalClass::Msk
    ) && let Some(b) = xn_keying_br(t, f.sample_rate)
    {
        p.br = Some(b);
        p.br_confidence = None;
        p.br_source = Some("X^N".into());
        p.h = p
            .shift_hz
            .filter(|_| p.tone_count == Some(2))
            .map(|s| s / b);
    }
    p
}

#[cfg(test)]
#[path = "rules_tests.rs"]
mod tests;
