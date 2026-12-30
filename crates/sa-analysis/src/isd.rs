//! ISD corrector — SA's semi-automatic intersymbol distortion corrector (P-30…P-35),
//! implemented as a **blind adaptive fractionally spaced equalizer**.
//!
//! # Input
//! The PhasePlane front-end ([`crate::phaseplane::FrontEnd`]: mix by the carrier, matched
//! RRC or low-pass, decimation) and the Gardner symbol synchronizer with the carrier PLL off
//! give two samples per symbol `x[2k] = y(t_k − T/2)`, `x[2k+1] = y(t_k)` aligned to the
//! recovered clock (also for a carrier that is only roughly known). The stream is normalized
//! to unit power.
//!
//! # Equalizer
//! `y_k = Σᵢ w̄ᵢ·x[2k + 1 + L/2 − i]` with `L` taps at T/2 (default 21, ≈ 10 symbols),
//! initialized to a centre spike. Its output is normalized to unit power; the taps follow a
//! **batch gradient descent with backtracking** on the training fragment (the first
//! [`IsdParams::training`] symbols): each iteration computes the average gradient over all
//! training symbols, tries a step of relative length μ (×1.25 after a success, ×0.5 and
//! retry after a failure), and keeps it only if the cost decreases. This is deterministic,
//! cannot diverge, and converges in tens of iterations. A *Step* (P-32) runs
//! [`IsdParams::blocks`] iterations ("number of blocks": more = slower and more accurate).
//!
//! # Criteria (P-31; combinable — the costs are added, each normalized by its initial value)
//! * **AM mode**: constant modulus `J = E(|y|² − R₂)²`, `R₂ = E|a|⁴/E|a|²` (CMA). It ignores
//!   the carrier phase, so it works without knowing the carrier (PSK class), driven only by
//!   the clock.
//! * **X^N mode** (degree N = 4, 8, 12…): dispersion of `y^N` around its local mean
//!   `J = E|y^N − m_k|²` — the power of `y^N` outside its spectral line at `N·Δf`. The line
//!   rotation `Ω` (per symbol) is estimated from `arg Σ u_k·ū_{k−1}` (`u = y^N`), the rotation
//!   is removed, the mean is taken over ±32 symbols and rotated back, so a residual carrier
//!   up to `Br/(2N)` is allowed. Maximizing the line's share of the power is the SA idea of
//!   the X^N corrector (lines at `N·Fc`); for PSK-M with `M | N` the ideal output makes
//!   `y^N` constant. For **QAM** (whose `aᴺ` is not constant) the line gives the phase
//!   reference instead: `φ_k = ω·k + unwrap_k(arg(v̄_k·E[aᴺ]*))/N`, `ω` the residual carrier
//!   from the periodogram peak of `y⁴` (QAM lines are too weak for the lag-1 estimate; also
//!   the start of the PLL), `v̄_k` the ±32-symbol mean of `y^N·e^{−jNωk}`, unwrapped along k so
//!   the reference never jumps by 2π/N; the one of the N/4 candidates `φ_k + 2πj/N` with the
//!   lowest cost (QAM is only π/2-symmetric), and the criterion is the
//!   multi-modulus `E[(Re² z − R_m)² + (Im² z − R_m)²]` of `z = y·e^{−jφ_k}`,
//!   `R_m = E[a_R⁴]/E[a_R²]` — so degree 12 refines the phase reference of degree 4.
//!   The line's share of the power of `y^N` (`|E aᴺ|²/E|a|²ᴺ`) sets how steady the reference
//!   is: QAM-16 ≈ 0.15…0.27 for every multiple of 4; QAM-32 0.16…0.21 at N = 12, 16, 24, 28
//!   but only 0.012…0.027 at N = 4, 8, 20 and 0.0002 at N = 32, where the 32nd powers of the
//!   eight outer points (±5±3j, ±3±5j) almost cancel: X^32 of QAM-32 has no usable line and
//!   its reference is noise (a legitimately poor choice, not an error).
//! * **Improved algorithm**: once the decisions are reliable enough, switch to
//!   decision-directed LMS. The threshold is the PhasePlane equalizer's CMA → LMS threshold
//!   [`phaseplane::equalizer::dd_switch_db`] (the larger of `20·log10(3/d_min)` and the noise
//!   baseline + 3 dB: BPSK 3.6, QPSK 6.9, PSK-8 11.9, QAM-16 13.5, QAM-32 16.5 dB), reached
//!   after a Step in which the blind criterion has converged (its MER no more than
//!   [`PROGRESS_DB`] over the previous Step's), or at once from `10·log10(order) + 6` dB
//!   (PSK-8 15, QAM-16 18, QAM-32 21 dB: the only threshold up to 0.11.0, which an HF
//!   QAM-32 record at ≈ 19 dB never reached). Below that level a switch before the blind
//!   stage has converged can stop short: DD-LMS through a 2-symbol echo of −6 dB took PSK-8
//!   at Es/N0 17 dB from 13.95 to 14.04 dB and stalled there, the blind criterion reaches
//!   14.58 dB. DD-LMS minimizes `J = E|y·e^{−jφ_k} − â_k|²` with the phase `φ_k` of a
//!   2nd-order PLL over the equalizer output (initialized from the X^M line, M the
//!   constellation symmetry). This removes the residual dispersion of the blind criteria.
//!
//! # Metrics and output
//! Every step reports the normalized cost (dB) and the MER after PLL and decisions
//! ([`IsdStep`]), the convergence plot of the UI. The output (P-33, G-3) is the equalizer
//! applied to the whole fragment (or the part being run) at two samples per symbol,
//! interpolated to **8 samples per symbol** ([`OUTPUT_SPS`]) as a new complex document at 8 ×
//! the symbol rate the clock loop measured (the carrier becomes the residual offset estimated
//! by the PLL), which can be opened in PhasePlane and saved.
//!
//! # Training span (P-55)
//! As in SA, where the upper part of the PhasePlane (the graph and its scroll bar) belongs to
//! the corrector, the app trains it on the upper graph's window ([`IsdParams::start`],
//! [`window_training`]). On an HF record the channel changes within seconds: a fixed equalizer
//! trained on a long span learns the average channel and corrects nothing (STANAG 4285, 10 s:
//! MER 8.3 → 8.9 dB), on a 2 s window it restores the constellation (10.2 → 19 dB).

use std::f64::consts::TAU;

use sa_core::{Complex32, Samples, Selection, Signal};
use sa_dsp::fir::C64;
use sa_dsp::progress::Progress;
use sa_dsp::resample::{ResampleParams, Resampler};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::ops::OpError;
use crate::phaseplane::{self, Constellation, ConstellationKind, DemodParams, PllSpeed};

/// Parameters of the ISD corrector.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct IsdParams {
    /// Carrier (Hz), roughly known in AM mode.
    pub carrier: f64,
    /// Symbol rate (Bd).
    pub br: f64,
    /// AM (constant modulus) criterion.
    pub am: bool,
    /// X^N criterion.
    pub xn: bool,
    /// Degree N of the X^N criterion.
    pub degree: u32,
    /// Number of T/2-spaced taps (odd).
    pub taps: usize,
    /// Gradient iterations per Step.
    pub blocks: usize,
    /// Switch to decision-directed LMS once the decisions are reliable.
    pub improved: bool,
    /// Constellation family for R₂ and the decisions.
    pub kind: ConstellationKind,
    /// n-Ary for PSK.
    pub n_ary: u32,
    /// Matched RRC roll-off of the front-end (`None`: ±1.15·Br low-pass).
    pub rrc: Option<f64>,
    /// Training symbols (from [`IsdParams::start`]).
    pub training: usize,
    /// Initial relative step.
    pub mu: f64,
    /// First record sample of the training span (P-55: the PhasePlane's upper graph window,
    /// as in SA, where the corrector works on the part of the record the graph's scroll bar
    /// shows); `None`: the start of the fragment. Clamped into the fragment, and moved back
    /// when fewer than [`IsdParams::training`] symbols follow it.
    pub start: Option<usize>,
    /// Step of the **tracking** of the corrected output (P-55, P-35): from the trained taps,
    /// a normalized constant-modulus update at every symbol strobe follows a channel that
    /// changes over the run (HF multipath). 0: the trained taps unchanged. Constant-modulus
    /// constellations only (PSK, π/4-DQPSK); QAM keeps the trained taps (the CMA's
    /// misadjustment on QAM would cost more than it tracks). Default [`TRACK_MU`].
    pub track: f64,
}

impl Default for IsdParams {
    fn default() -> Self {
        IsdParams {
            carrier: 0.0,
            br: 1200.0,
            am: true,
            xn: false,
            degree: 4,
            taps: 21,
            blocks: 10,
            improved: true,
            kind: ConstellationKind::Psk,
            n_ary: 4,
            rrc: Some(0.35),
            training: 20_000,
            mu: 0.05,
            start: None,
            track: TRACK_MU,
        }
    }
}

impl IsdParams {
    fn constellation(&self) -> Constellation {
        Constellation::new(self.kind, self.n_ary)
    }

    /// n-Ary the corrector's output document records ([`sa_core::SignalParams::n_ary`]), the
    /// same in the app and in `sa op isd-correct`: the PSK n-Ary (2 and up), 4 for π/4-DQPSK.
    /// `None` (the parent's n-Ary stays) for QAM — `n_ary` is PhasePlane's PSK n-Ary and is
    /// copied into every derived document, so a QAM order there would open PhasePlane as
    /// PSK-16 / PSK-32; the family lives in the operation's `isd.kind` demodulation hint —
    /// and for n-Ary 1 (carrier only).
    pub fn output_n_ary(&self) -> Option<u32> {
        match self.kind {
            ConstellationKind::Psk => (self.n_ary >= 2).then_some(self.n_ary),
            ConstellationKind::Pi4Dqpsk => Some(4),
            ConstellationKind::Qam16 | ConstellationKind::Qam32 | ConstellationKind::Qam64 => None,
        }
    }

    /// Mode label, e.g. `"AM + X^8"`.
    pub fn mode_label(&self) -> String {
        match (self.am, self.xn) {
            (true, true) => format!("AM + X^{}", self.degree),
            (false, true) => format!("X^{}", self.degree),
            _ => "AM".to_string(),
        }
    }
}

/// Metrics of one Step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct IsdStep {
    /// Step number (1-based).
    pub step: usize,
    /// Cost relative to the start, dB.
    pub cost_db: f64,
    /// MER after PLL and decisions, dB.
    pub mer_db: f64,
    /// Decision-directed stage active.
    pub dd: bool,
    /// Relative step size μ after the step.
    pub mu: f64,
    /// The step lowered the MER below the best so far and was undone: the taps are the best
    /// ones again (a user Step, [`IsdSession::step_with`]; `mer_db` is then their MER).
    pub rolled_back: bool,
}

/// State of an ISD corrector run (Step / Stop / Reset / Auto, P-32).
#[derive(Debug, Clone)]
pub struct IsdSession {
    p: IsdParams,
    c: Constellation,
    /// T/2 stream of the training span only, normalized (shared: clones are cheap).
    x: Arc<[C64]>,
    /// Normalization applied to the raw stream (also used for the streamed output).
    scale: f64,
    nsym: usize,
    w: Vec<C64>,
    mu: f64,
    j0: (f64, f64),
    dd: bool,
    /// Remaining warm-up Steps with the AM criterion (QAM in X^N-only mode).
    warmup: usize,
    /// QAM: residual carrier rotation of the outputs (rad/symbol) from the periodogram peak
    /// of `y⁴` ([`line_rotation`]); the X^N line of degree N rotates by N times it. 0 for PSK.
    qam_omega: f64,
    history: Vec<IsdStep>,
    before: Arc<[Complex32]>,
    mer_before: f64,
    /// Best taps so far and their MER (the initial spike to start with).
    best: (Vec<C64>, f64),
    /// Smallest relative step a user Step starts its line search with (see
    /// [`IsdSession::step_with`]); lowered after a rolled-back Step.
    mu_restart: f64,
    /// Largest relative step during the current Step: after a rollback the next Step stays
    /// at the reduced μ (otherwise ×1.25 per successful iteration would retrace the same
    /// path); `f64::INFINITY` otherwise.
    mu_cap: f64,
    range: (usize, usize),
    /// Record samples the training stream was captured from (`[start, end of fragment)`).
    capture: (usize, usize),
    /// The source signal (shared samples, no copy) for the streamed output.
    sig: Signal,
    /// The corrected signal of [`Self::demodulate_corrected`] and the taps it was made with
    /// (shared by the clones that travel into the jobs: `Start` after `Start` reuses it until
    /// a corrector step changes the taps).
    corrected: Arc<std::sync::Mutex<Option<CorrectedCache>>>,
}

/// Cached corrected signal, the taps and the record range it was made with, and its residual
/// carrier.
type CorrectedCache = (Vec<C64>, (usize, usize), Signal, f64);

/// Largest number of taps.
pub const MAX_TAPS: usize = 201;

/// Symbols of the local mean of `y^N`.
const XN_HALF_WINDOW: usize = 32;

/// Steps of the AM (constant modulus) warm-up before X^N-only mode on QAM: the multi-modulus
/// X^N criterion of QAM needs a roughly open eye for its phase reference (without it 5 of 12
/// records of the §13.2 channel stalled at ≈ 10 dB).
pub const QAM_XN_WARMUP_STEPS: usize = 2;

/// A Step improves on the MER (or the cost) only by more than this, dB: Auto's stop rule
/// ([`IsdSession::auto`]) and the blind stage's convergence before the switch to
/// decision-directed LMS.
const PROGRESS_DB: f64 = 0.05;

/// A user Step that ends this many dB below the best MER so far is rolled back.
pub const ROLLBACK_DB: f64 = 0.1;

/// A user Step's line search starts from at least this fraction of the initial μ.
const MU_RESTART: f64 = 0.25;

/// A Step's metrics and whether it was an AM warm-up Step.
#[derive(Debug, Clone, Copy)]
struct InnerStep {
    step: IsdStep,
    dd_warm: bool,
}

/// Margin (symbols) captured beyond the training span.
const TRAIN_MARGIN: usize = 64;

impl IsdSession {
    /// Prepare the T/2 stream of the V fragment (whole record without V markers).
    pub fn new(
        sig: &Signal,
        sel: &Selection,
        params: &IsdParams,
        progress: Progress<'_>,
    ) -> Result<IsdSession, OpError> {
        let mut p = *params;
        p.taps = (p.taps.clamp(3, MAX_TAPS)) | 1;
        p.blocks = p.blocks.max(1);
        p.degree = p.degree.max(1);
        if !p.am && !p.xn {
            p.am = true;
        }
        let dp = DemodParams {
            carrier: p.carrier,
            br: p.br,
            n_ary: 1,
            kind: ConstellationKind::Psk,
            rrc: isd_capture_rrc(p.rrc),
            pll: PllSpeed::Medium,
            afc: false,
            max_symbols: 0,
            trajectory_symbols: 0,
            ..DemodParams::default()
        };
        dp.check(sig).map_err(OpError::Invalid)?;
        let range = phaseplane::demod_range(sig, sel);
        // Only the training span (plus the taps' reach) is kept.
        let need = p.training.max(256) + MAX_TAPS + TRAIN_MARGIN;
        let capture = capture_range(range, p.start, need, sig.info.sample_rate / p.br);
        let (sync, _) = phaseplane::run_sync_with(
            sig,
            capture,
            &dp,
            progress,
            &mut phaseplane::SyncOptions {
                capture: Some(need),
                stop_after: Some(need),
                ..Default::default()
            },
        )?;
        let halves = sync.halves.unwrap_or_default();
        let nsym = halves.len() / 2;
        if nsym < 4 * p.taps + 64 {
            return Err(OpError::Invalid(format!(
                "the fragment is too short for the ISD corrector ({nsym} symbols, at least {} \
                 needed)",
                4 * p.taps + 64
            )));
        }
        let pw = halves.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / halves.len() as f64;
        let s = if pw > 0.0 { 1.0 / pw.sqrt() } else { 1.0 };
        let x: Arc<[C64]> = halves
            .iter()
            .map(|v| C64::new(f64::from(v.re) * s, f64::from(v.im) * s))
            .collect();
        drop(halves);
        let c = p.constellation();
        let mut session = IsdSession {
            p,
            c,
            x,
            scale: s,
            nsym,
            w: Vec::new(),
            mu: p.mu,
            j0: (1.0, 1.0),
            dd: false,
            warmup: 0,
            qam_omega: 0.0,
            history: Vec::new(),
            before: Arc::from(Vec::new()),
            mer_before: f64::NAN,
            best: (Vec::new(), f64::NEG_INFINITY),
            mu_restart: p.mu * MU_RESTART,
            mu_cap: f64::INFINITY,
            range,
            capture,
            sig: sig.clone(),
            corrected: Arc::default(),
        };
        session.reset();
        // Normalized like every MER of the session (comparable with PhasePlane).
        let y = normalized(&session.outputs(&session.w));
        let (rot, mer) = session.track(&y);
        session.before = y
            .iter()
            .zip(&rot)
            .take(MAX_SHOWN)
            .map(|(v, r)| to32(v * r))
            .collect();
        session.mer_before = mer;
        session.best = (session.w.clone(), mer);
        Ok(session)
    }

    /// Parameters that need a new session (front-end, clock, training span, decisions)
    /// differ from this session's.
    pub fn needs_reset(&self, p: &IsdParams) -> bool {
        let q = &self.p;
        q.carrier != p.carrier
            || q.br != p.br
            || q.rrc != p.rrc
            || q.training != p.training
            || q.kind != p.kind
            || (q.kind == ConstellationKind::Psk && q.n_ary != p.n_ary)
    }

    /// Gradient iterations per Step from now on.
    pub fn set_blocks(&mut self, blocks: usize) {
        self.p.blocks = blocks.max(1);
    }

    /// Change the number of taps (odd), keeping the current response centred.
    pub fn set_taps(&mut self, taps: usize) {
        let l = (taps.clamp(3, MAX_TAPS)) | 1;
        if l == self.w.len() {
            return;
        }
        let old = std::mem::take(&mut self.w);
        let (ho, hn) = (old.len() as isize / 2, l as isize / 2);
        self.w = (0..l as isize)
            .map(|i| {
                let j = i - hn + ho;
                if j >= 0 && (j as usize) < old.len() {
                    old[j as usize]
                } else {
                    C64::new(0.0, 0.0)
                }
            })
            .collect();
        self.p.taps = l;
        // The zero-padded (or trimmed) current taps are the reference now: with more taps the
        // response is the same, so a later rollback must not fall back to the initial spike.
        let y = normalized(&self.outputs(&self.w));
        let (_, mer) = self.track(&y);
        self.best = (self.w.clone(), mer);
    }

    /// Back to the centre-spike taps (history cleared).
    pub fn reset(&mut self) {
        let l = self.p.taps;
        self.w = vec![C64::new(0.0, 0.0); l];
        self.w[l / 2] = C64::new(1.0, 0.0);
        self.update_qam_omega();
        self.mu = self.p.mu;
        self.mu_restart = self.p.mu * MU_RESTART;
        self.mu_cap = f64::INFINITY;
        self.dd = false;
        self.warmup = self.xn_warmup();
        self.history.clear();
        if self.mer_before.is_finite() {
            self.best = (self.w.clone(), self.mer_before);
        }
        let y = self.outputs(&self.w);
        let (ja, jx) = self.blind_costs(&normalized(&y));
        self.j0 = (ja.max(1e-12), jx.max(1e-12));
    }

    /// Parameters.
    pub fn params(&self) -> &IsdParams {
        &self.p
    }

    /// Change the criteria (keeps the taps; the cost reference is re-measured).
    pub fn set_mode(&mut self, am: bool, xn: bool, degree: u32, improved: bool) {
        self.p.am = am || !xn;
        self.p.xn = xn;
        self.p.degree = degree.max(1);
        self.p.improved = improved;
        let y = self.outputs(&self.w);
        let (ja, jx) = self.blind_costs(&normalized(&y));
        self.j0 = (ja.max(1e-12), jx.max(1e-12));
        if !improved {
            self.dd = false;
        }
        self.warmup = 0;
    }

    /// Re-estimate [`IsdSession::qam_omega`] from the current outputs (QAM only).
    fn update_qam_omega(&mut self) {
        self.qam_omega = if self.c.kind().is_qam() {
            let y = normalized(&self.outputs(&self.w));
            let u: Vec<C64> = y.iter().take(LINE_SYMBOLS).map(|v| v.powu(4)).collect();
            line_rotation(&u) / 4.0
        } else {
            0.0
        };
    }

    fn xn_warmup(&self) -> usize {
        if self.p.xn && !self.p.am && self.c.kind().is_qam() {
            QAM_XN_WARMUP_STEPS
        } else {
            0
        }
    }

    /// Criteria in use `(AM, X^N)` (the warm-up uses AM only).
    fn criteria(&self) -> (bool, bool) {
        if self.warmup > 0 {
            (true, false)
        } else {
            (self.p.am, self.p.xn)
        }
    }

    /// [`xn_degree_hint`] for the session's criteria (X^N on, its constellation and degree).
    pub fn degree_hint(&self) -> Option<String> {
        if self.p.xn {
            xn_degree_hint(self.p.kind, self.p.n_ary, self.p.degree)
        } else {
            None
        }
    }

    /// Best MER reached so far (dB) — the taps used by the output.
    pub fn best_mer(&self) -> f64 {
        self.best.1
    }

    /// Current taps.
    pub fn taps(&self) -> &[C64] {
        &self.w
    }

    /// Metrics of every Step so far.
    pub fn history(&self) -> &[IsdStep] {
        &self.history
    }

    /// Constellation before correction (PLL-derotated, at most 20 000 points).
    pub fn before(&self) -> &[Complex32] {
        &self.before
    }

    /// Symbols of the training span held in memory.
    pub fn training_symbols(&self) -> usize {
        self.nsym
    }

    /// MER before correction, dB.
    pub fn mer_before(&self) -> f64 {
        self.mer_before
    }

    /// Title of the corrected document (`taps` as shown to the user):
    /// `"ISD corrector X^8 (21 taps), MER 5.8 → 9.1 dB"` — the MER before and after the last
    /// Step. Without a Step (none run yet, every Step stopped before it finished, or a Reset
    /// since) the saved taps are the initial spike: `"…, no steps, MER 5.8 dB"` (this read
    /// "MER 5.8 → NaN dB"). A MER that cannot be measured (no symbols) reads "n/a".
    pub fn output_label(&self, taps: usize) -> String {
        let db = |v: f64| {
            if v.is_finite() {
                format!("{v:.1}")
            } else {
                "n/a".to_string()
            }
        };
        let head = format!("ISD corrector {} ({taps} taps)", self.p.mode_label());
        match self.history.last() {
            None => format!("{head}, no steps, MER {} dB", db(self.mer_before)),
            Some(l) => {
                // A NaN Step MER (no symbols) falls back to the best one reached.
                let after = if l.mer_db.is_finite() {
                    l.mer_db
                } else {
                    self.best.1
                };
                format!("{head}, MER {} → {} dB", db(self.mer_before), db(after))
            }
        }
    }

    /// Fragment `[start, end)`.
    pub fn range(&self) -> (usize, usize) {
        self.range
    }

    /// Record samples `[start, end)` of the training span (P-55), approximately (the
    /// symbols are counted at the entered Br).
    pub fn training_range(&self) -> (usize, usize) {
        let sps = self.sig.info.sample_rate / self.p.br;
        let (a, b) = self.capture;
        let (k0, k1) = self.train_range();
        let s = a + (k0 as f64 * sps) as usize;
        (s.min(b), (a + (k1 as f64 * sps) as usize).min(b))
    }

    /// Symbols in the fragment.
    pub fn symbols(&self) -> usize {
        self.nsym
    }

    fn train_range(&self) -> (usize, usize) {
        let h = self.p.taps / 2 + 1;
        let k0 = h;
        let k1 = (self.nsym - h).min(k0 + self.p.training.max(256));
        (k0, k1)
    }

    /// Equalizer outputs over the training symbols.
    fn outputs(&self, w: &[C64]) -> Vec<C64> {
        let (k0, k1) = self.train_range();
        self.outputs_range(w, k0, k1)
    }

    fn outputs_range(&self, w: &[C64], k0: usize, k1: usize) -> Vec<C64> {
        let l = w.len();
        let h = l / 2;
        let wc: Vec<C64> = w.iter().map(|v| v.conj()).collect();
        (k0..k1)
            .map(|k| {
                let c = 2 * k + 1 + h;
                let mut acc = C64::new(0.0, 0.0);
                for (i, wi) in wc.iter().enumerate() {
                    acc += wi * self.x[c - i];
                }
                acc
            })
            .collect()
    }

    /// `(J_AM, J_XN)` of normalized outputs.
    fn blind_costs(&self, y: &[C64]) -> (f64, f64) {
        let r2 = self.c.cma_radius();
        let n = y.len().max(1) as f64;
        let ja = y.iter().map(|v| (v.norm_sqr() - r2).powi(2)).sum::<f64>() / n;
        let jx = if !self.p.xn {
            0.0
        } else if self.c.kind().is_qam() {
            let rot = self.qam_reference(y);
            let rm = self.c.mma_radius();
            y.iter()
                .zip(&rot)
                .map(|(v, r)| {
                    let z = v * r;
                    (z.re * z.re - rm).powi(2) + (z.im * z.im - rm).powi(2)
                })
                .sum::<f64>()
                / n
        } else {
            let (u, m) = self.xn_means(y);
            u.iter()
                .zip(&m)
                .map(|(a, b)| (a - b).norm_sqr())
                .sum::<f64>()
                / n
        };
        (ja, jx)
    }

    /// QAM in X^N mode: derotation phasors `e^{−jφ_k}` from the local mean of `y^N`,
    /// choosing among the N/4 candidates that differ by a non-QAM-symmetric rotation the one
    /// with the lowest multi-modulus cost.
    ///
    /// `φ_k = ω·k + unwrap_k(arg(v̄_k·E[aᴺ]*))/N`: `ω` the residual carrier
    /// ([`IsdSession::qam_omega`]), `v̄_k` the local mean of `y^N·e^{−jNωk}` (the static part of
    /// the line). The angle is taken against `E[aᴺ]` (not `arg m − arg E[aᴺ]`, which sits on the
    /// ±π cut wherever `E[aᴺ] < 0`) and unwrapped along k, so `φ_k` never jumps by 2π/N — a
    /// rotation the candidates, chosen once for the span, cannot undo for N ≥ 8 (wrapped, a
    /// residual carrier put the reference 30° off between every crossing of the cut at
    /// N = 12, and a static phase near π/N flickered by ±2π/N).
    fn qam_reference(&self, y: &[C64]) -> Vec<C64> {
        let nd = self.p.degree;
        let fnd = f64::from(nd);
        let mom = self.c.moment(nd);
        let mom = C64::new(f64::from(mom.re), f64::from(mom.im)).conj();
        let om = self.qam_omega;
        let v: Vec<C64> = y
            .iter()
            .enumerate()
            .map(|(k, a)| a.powu(nd) * C64::from_polar(1.0, -om * fnd * k as f64))
            .collect();
        let mut base = Vec::with_capacity(v.len());
        let mut prev: Option<f64> = None;
        for (k, m) in local_mean(&v).iter().enumerate() {
            let mut a = (m * mom).arg();
            if let Some(p) = prev {
                a += TAU * ((p - a) / TAU).round();
            }
            prev = Some(a);
            base.push(om * k as f64 + a / fnd);
        }
        let cands = if nd.is_multiple_of(4) { nd / 4 } else { nd }.max(1);
        let rm = self.c.mma_radius();
        let mut best = (f64::INFINITY, 0.0);
        for j in 0..cands {
            let off = TAU * f64::from(j) / fnd;
            let c: f64 = y
                .iter()
                .zip(&base)
                .step_by(4)
                .map(|(v, b)| {
                    let z = v * C64::from_polar(1.0, -(b + off));
                    (z.re * z.re - rm).powi(2) + (z.im * z.im - rm).powi(2)
                })
                .sum();
            if c < best.0 {
                best = (c, off);
            }
        }
        base.iter()
            .map(|b| C64::from_polar(1.0, -(b + best.1)))
            .collect()
    }

    /// `y^N` and its local mean (rotation removed and restored).
    fn xn_means(&self, y: &[C64]) -> (Vec<C64>, Vec<C64>) {
        let nd = self.p.degree;
        let u: Vec<C64> = y.iter().map(|v| v.powu(nd)).collect();
        // PSK only: QAM's phase reference is [`Self::qam_reference`] (its lines are too
        // weak for the lag-1 estimate: X^32 of a clean QAM-32 gave 1.17 rad/symbol for 0).
        let mut acc = C64::new(0.0, 0.0);
        for w in u.windows(2) {
            acc += w[1] * w[0].conj();
        }
        let om = acc.arg();
        let v: Vec<C64> = u
            .iter()
            .enumerate()
            .map(|(k, a)| a * C64::from_polar(1.0, -om * k as f64))
            .collect();
        let m: Vec<C64> = local_mean(&v)
            .iter()
            .enumerate()
            .map(|(k, a)| a * C64::from_polar(1.0, om * k as f64))
            .collect();
        (u, m)
    }

    /// Cost of normalized outputs in the current stage.
    fn cost(&self, y: &[C64]) -> f64 {
        if self.dd {
            let (rot, _) = self.track(y);
            let n = y.len().max(1) as f64;
            y.iter()
                .zip(&rot)
                .map(|(v, r)| {
                    let z = v * r;
                    let a = self.point_of(z);
                    (z - a).norm_sqr()
                })
                .sum::<f64>()
                / n
        } else {
            let (ja, jx) = self.blind_costs(y);
            let (am, xn) = self.criteria();
            let mut j = 0.0;
            if am {
                j += ja / self.j0.0;
            }
            if xn {
                j += jx / self.j0.1;
            }
            j
        }
    }

    fn point_of(&self, z: C64) -> C64 {
        let a = self
            .c
            .point(self.c.decide(Complex32::new(z.re as f32, z.im as f32)));
        C64::new(f64::from(a.re), f64::from(a.im))
    }

    /// Gradient `E[ē_k·x_k]` of the current stage at normalized outputs `y`.
    fn gradient(&self, y: &[C64]) -> Vec<C64> {
        let (k0, _) = self.train_range();
        let n = y.len().max(1) as f64;
        let e: Vec<C64> = if self.dd {
            let (rot, _) = self.track(y);
            y.iter()
                .zip(&rot)
                .map(|(v, r)| {
                    let z = v * r;
                    let a = self.point_of(z);
                    v - a * r.conj()
                })
                .collect()
        } else {
            let r2 = self.c.cma_radius();
            let (am, xn) = self.criteria();
            let mut e: Vec<C64> = vec![C64::new(0.0, 0.0); y.len()];
            if am {
                for (o, v) in e.iter_mut().zip(y) {
                    *o += v * ((v.norm_sqr() - r2) / self.j0.0);
                }
            }
            if xn && self.c.kind().is_qam() {
                let rot = self.qam_reference(y);
                let rm = self.c.mma_radius();
                for ((o, v), r) in e.iter_mut().zip(y).zip(&rot) {
                    let z = v * r;
                    let ez = C64::new(z.re * (z.re * z.re - rm), z.im * (z.im * z.im - rm));
                    *o += ez * r.conj() / self.j0.1;
                }
            } else if xn {
                let nd = self.p.degree;
                let (u, m) = self.xn_means(y);
                for (k, o) in e.iter_mut().enumerate() {
                    let g = (u[k] - m[k]) * y[k].conj().powu(nd - 1) * f64::from(nd);
                    *o += g / self.j0.1;
                }
            }
            e
        };
        // The cost is evaluated on the power-normalized output ŷ = y/σ: its exact gradient
        // uses e'ₖ = eₖ − c·ŷₖ, c = mean Re(ēₖ·ŷₖ) (dσ/σ = mean Re(ŷ̄ₖ·dyₖ)). Without the
        // projection the step has a component along R·w (R the autocorrelation of the
        // coloured T/2 input) that is not a mere scaling: on a constant-envelope signal
        // (GMSK) it dominated, no step lowered the cost and every Auto press was a no-op.
        let c = e
            .iter()
            .zip(y)
            .map(|(ek, yk)| (ek.conj() * yk).re)
            .sum::<f64>()
            / n;
        let e: Vec<C64> = e.iter().zip(y).map(|(ek, yk)| ek - yk * c).collect();
        let l = self.w.len();
        let h = l / 2;
        let mut g = vec![C64::new(0.0, 0.0); l];
        for (j, ek) in e.iter().enumerate() {
            let k = k0 + j;
            let c = 2 * k + 1 + h;
            let ec = ek.conj();
            for (i, gi) in g.iter_mut().enumerate() {
                *gi += ec * self.x[c - i];
            }
        }
        for gi in &mut g {
            *gi /= n;
        }
        g
    }

    /// PLL over symbol-rate outputs: derotation phasors and the MER of the decisions.
    fn track(&self, y: &[C64]) -> (Vec<C64>, f64) {
        let (r, m, _) = self.track_full(y);
        (r, m)
    }

    /// [`Self::track`] plus the final PLL frequency (rad/symbol).
    fn track_full(&self, y: &[C64]) -> (Vec<C64>, f64, f64) {
        let m = self.c.symmetry();
        let qam = self.c.kind().is_qam();
        let mut omega = if qam {
            // The lag-1 estimate is noise on QAM-32's weak X⁴ line (0.145 rad/symbol on a
            // clean record: the PLL never locked and every MER read ≈ 15 dB).
            self.qam_omega
        } else {
            let mut acc = C64::new(0.0, 0.0);
            let mut prev: Option<C64> = None;
            for v in y.iter().take(4096) {
                let u = v.powu(m);
                if let Some(p) = prev {
                    acc += u * p.conj();
                }
                prev = Some(u);
            }
            acc.arg() / f64::from(m)
        };
        // Initial phase from the X^M line of the first symbols (more of them for QAM's weak
        // line).
        let mut line = C64::new(0.0, 0.0);
        for (k, v) in y.iter().take(if qam { 1024 } else { 256 }).enumerate() {
            line += v.powu(m) * C64::from_polar(1.0, -omega * f64::from(m) * k as f64);
        }
        let mom = self.c.moment(m);
        let mut theta = (line.arg() - f64::from(mom.im).atan2(f64::from(mom.re))) / f64::from(m);
        let (ka, kb) = phaseplane::loop_gains(0.01);
        let mut rot = Vec::with_capacity(y.len());
        let (mut e2, mut r2) = (0.0, 0.0);
        let skip = y.len() / 4;
        for (k, v) in y.iter().enumerate() {
            let r = C64::from_polar(1.0, -theta);
            let z = v * r;
            let a = self.point_of(z);
            let e = (z * a.conj()).arg();
            if k >= skip {
                e2 += (z - a).norm_sqr();
                r2 += a.norm_sqr();
            }
            rot.push(r);
            theta += omega + ka * e;
            omega += kb * e;
        }
        let mer = if e2 > 0.0 {
            10.0 * (r2 / e2).log10()
        } else {
            f64::INFINITY
        };
        (rot, mer, omega)
    }

    /// Run one Step ([`IsdParams::blocks`] iterations); returns its metrics. Same as
    /// [`Self::step_with`] (a user Step).
    pub fn step(&mut self) -> IsdStep {
        match self.step_with(&sa_dsp::no_progress) {
            Ok(st) => st,
            Err(_) => unreachable!("no_progress never cancels"),
        }
    }

    /// One user Step (SA's `Auto` button: "a single step"; repeated presses keep improving),
    /// stoppable between iterations (the iterations done are kept).
    ///
    /// * It continues from the current taps, and its line search restarts from at least
    ///   `μ₀/4` (μ₀ = [`IsdParams::mu`]): a Step at a (local) optimum leaves μ at its floor,
    ///   which before `fix6` made every later press a no-op.
    /// * A Step whose MER ends more than [`ROLLBACK_DB`] below the best so far is **rolled
    ///   back** to the best taps (reported with [`IsdStep::rolled_back`]); the next Step then
    ///   keeps its relative step at most 4× smaller than before for all its iterations (each
    ///   further rollback: 4× smaller again), so pressing again takes a different, finer path
    ///   instead of retracing the rejected one. The SA help does not say what a worsening step does; the output and the
    ///   displays already use the best taps, so the corrector state follows them. The AM
    ///   warm-up Steps of QAM in X^N mode are never rolled back (their MER may dip).
    pub fn step_with(&mut self, progress: Progress<'_>) -> Result<IsdStep, OpError> {
        self.mu = self.mu.max(self.mu_restart);
        let dd_before = self.dd;
        let mut st = self.step_inner(progress)?;
        let best = self.best.1;
        if !st.dd_warm && st.step.mer_db < best - ROLLBACK_DB && !self.best.0.is_empty() {
            self.w = self.best.0.clone();
            self.update_qam_omega();
            self.dd = dd_before;
            let y = normalized(&self.outputs(&self.w));
            let (_, mer) = self.track(&y);
            st.step.mer_db = mer;
            st.step.cost_db = 10.0 * self.cost(&y).max(1e-30).log10();
            st.step.dd = self.dd;
            st.step.rolled_back = true;
            self.mu_restart = (self.mu_restart * 0.25).max(self.p.mu * 1e-4);
            self.mu = self.mu_restart;
            self.mu_cap = self.mu_restart;
            st.step.mu = self.mu;
        } else {
            self.mu_restart = self.p.mu * MU_RESTART;
            self.mu_cap = f64::INFINITY;
        }
        self.history.push(st.step);
        Ok(st.step)
    }

    /// The iterations of one Step and its metrics (not yet in the history).
    fn step_inner(&mut self, progress: Progress<'_>) -> Result<InnerStep, OpError> {
        let n = self.p.blocks;
        for i in 0..n {
            if progress(i as f32 / n as f32).is_break() {
                return Err(OpError::Cancelled);
            }
            self.iterate();
        }
        let was_warm = self.warmup > 0;
        self.warmup = self.warmup.saturating_sub(1);
        self.update_qam_omega();
        let mut y = normalized(&self.outputs(&self.w));
        let (_, mut mer) = self.track(&y);
        // The blind stage has converged: a Step of the blind criterion itself (not the last AM
        // warm-up Step of QAM in X^N mode, which would compare the warm-up with itself) whose
        // MER is no new best by PROGRESS_DB over the previous Step's (or the MER before
        // correction). A Step that lowered the MER counts too (a flickering MER: Auto's stop
        // rule would end the blind stage there as well); DD then starts from the best taps.
        let prev = self.history.last().map_or(self.mer_before, |h| h.mer_db);
        let converged = !was_warm && mer < prev + PROGRESS_DB;
        if self.p.improved
            && !self.dd
            && self.warmup == 0
            && !self.c.is_unmodulated()
            && mer >= self.dd_switch_db()
            && (converged || mer >= self.reliable_db())
        {
            if self.best.1 > mer && !self.best.0.is_empty() {
                self.w = self.best.0.clone();
                self.update_qam_omega();
                y = normalized(&self.outputs(&self.w));
                mer = self.track(&y).1;
            }
            self.dd = true;
            self.mu = self.p.mu;
        }
        if mer > self.best.1 {
            self.best = (self.w.clone(), mer);
        }
        let cost = self.cost(&y);
        Ok(InnerStep {
            step: IsdStep {
                step: self.history.len() + 1,
                cost_db: 10.0 * cost.max(1e-30).log10(),
                mer_db: mer,
                dd: self.dd || was_warm && self.warmup == 0,
                mu: self.mu,
                rolled_back: false,
            },
            dd_warm: was_warm,
        })
    }

    /// One line of the corrector's state for the output window and the CLI: the last Step's
    /// MER against the MER before correction and the best so far, its cost, and whether it was
    /// rolled back or changed nothing (converged for this criterion).
    pub fn status_line(&self) -> Option<String> {
        let l = self.history.last()?;
        let prev = self.history.len().checked_sub(2).map(|i| self.history[i]);
        let mut t = format!(
            "ISD step {} ({}): MER {:.1} dB (before {:.1}, best {:.1}), cost {:.2} dB{}",
            l.step,
            self.p.mode_label(),
            l.mer_db,
            self.mer_before,
            self.best.1.max(l.mer_db),
            l.cost_db,
            if l.dd { ", DD" } else { "" }
        );
        if l.rolled_back {
            t.push_str(
                " - rolled back: the step lowered the MER; the best taps are kept, the \
                        next step is shorter",
            );
        } else if prev.is_some_and(|p| {
            (l.mer_db - p.mer_db).abs() < 0.05 && (l.cost_db - p.cost_db).abs() < 0.05
        }) || prev.is_none()
            && (l.mer_db - self.mer_before).abs() < 0.05
            && l.cost_db > -0.05
        {
            t.push_str(
                " - no further improvement with this criterion (try the other Mode, N or \
                        more taps)",
            );
        }
        Some(t)
    }

    fn iterate(&mut self) {
        let y = normalized(&self.outputs(&self.w));
        let j = self.cost(&y);
        let g = self.gradient(&y);
        let gn = g.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        let wn = self.w.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        if gn <= 0.0 || !gn.is_finite() {
            return;
        }
        for _ in 0..6 {
            let s = self.mu * wn / gn;
            let cand: Vec<C64> = self.w.iter().zip(&g).map(|(w, d)| w - d * s).collect();
            let yc = self.outputs(&cand);
            let p = yc.iter().map(|v| v.norm_sqr()).sum::<f64>() / yc.len().max(1) as f64;
            if !(p > 0.0 && p.is_finite()) {
                self.mu *= 0.5;
                continue;
            }
            let jc = self.cost(&normalized(&yc));
            if jc < j {
                let k = 1.0 / p.sqrt();
                self.w = cand.iter().map(|v| v * k).collect();
                self.mu = (self.mu * 1.25).min(0.5).min(self.mu_cap);
                return;
            }
            self.mu *= 0.5;
        }
        self.mu = self.mu.max(1e-6);
    }

    /// Auto: Steps until the MER and the cost stop improving (or `max_steps`). Stops early
    /// when `progress` asks to. At the end the taps with the best MER are restored (never
    /// worse than the initial spike), with a final history entry if that changed them.
    pub fn auto(&mut self, max_steps: usize, progress: Progress<'_>) -> Result<(), OpError> {
        let max_steps = max_steps.max(1);
        self.mu_cap = f64::INFINITY;
        let mut stall = 0;
        // A Step is progress only with a new best of the run: MER over the highest so far, or
        // cost under the lowest of its stage. Against the previous Step alone, the MER of a
        // poor eye (QAM-16 at ≈ 11 dB through a 3-symbol echo) flickering by ±0.5 dB while
        // the cost had converged counted as progress every other Step and Auto never stopped.
        let mut top: Option<(f64, f64, bool)> =
            self.history.last().map(|h| (h.mer_db, h.cost_db, h.dd));
        for i in 0..max_steps {
            let p = sa_dsp::progress::stage(
                progress,
                i as f32 / max_steps as f32,
                (i + 1) as f32 / max_steps as f32,
            );
            let st = self.step_inner(&p)?.step;
            self.history.push(st);
            let better = top.is_none_or(|(mer, cost, dd)| {
                st.dd != dd || st.mer_db > mer + PROGRESS_DB || st.cost_db < cost - PROGRESS_DB
            });
            top = Some(match top {
                // A new stage: its cost is on another scale.
                Some((mer, cost, dd)) if dd == st.dd => {
                    (mer.max(st.mer_db), cost.min(st.cost_db), dd)
                }
                Some((mer, _, _)) => (mer.max(st.mer_db), st.cost_db, st.dd),
                None => (st.mer_db, st.cost_db, st.dd),
            });
            stall = if better || self.warmup > 0 {
                0
            } else {
                stall + 1
            };
            if stall >= 3 {
                break;
            }
        }
        self.keep_best();
        let _ = progress(1.0);
        Ok(())
    }

    /// Restore the best taps if the current ones are worse (adds a history entry).
    pub fn keep_best(&mut self) {
        let cur = self.history.last().map_or(self.mer_before, |h| h.mer_db);
        if self.best.1 > cur + 0.05 && !self.best.0.is_empty() {
            self.w = self.best.0.clone();
            self.update_qam_omega();
            let y = normalized(&self.outputs(&self.w));
            let (_, mer) = self.track(&y);
            let cost = self.cost(&y);
            self.history.push(IsdStep {
                step: self.history.len() + 1,
                cost_db: 10.0 * cost.max(1e-30).log10(),
                mer_db: mer,
                dd: self.dd,
                mu: self.mu,
                rolled_back: false,
            });
        }
    }

    /// The taps that [`Self::output`] saves: the best so far by MER (never worse than the
    /// initial spike), else the current ones. The displays use them too (display == saved).
    pub fn saved_taps(&self) -> &[C64] {
        let cur = self.history.last().map_or(self.mer_before, |h| h.mer_db);
        if self.best.1 >= cur && !self.best.0.is_empty() {
            &self.best.0
        } else {
            &self.w
        }
    }

    /// Equalized, PLL-derotated symbols of the training fragment (at most `max`), with the
    /// taps that will be saved ([`Self::saved_taps`]).
    pub fn constellation(&self, max: usize) -> Vec<Complex32> {
        let y = normalized(&self.outputs(self.saved_taps()));
        let (rot, _) = self.track(&y);
        y.iter()
            .zip(&rot)
            .take(max)
            .map(|(v, r)| to32(v * r))
            .collect()
    }

    /// The equalizer (the best taps so far) applied to the whole fragment at 8
    /// samples per symbol (complex), its sample rate and the residual carrier offset (Hz)
    /// estimated by the PLL on the training span. Streamed: the front-end and the clock
    /// recovery run again chunk by chunk, the T/2 samples go through the equalizer and a ×4
    /// polyphase interpolator; only the output is held in memory.
    ///
    /// The output is re-timed by the clock loop: one symbol is exactly [`OUTPUT_SPS`]
    /// samples. Its sample rate is therefore `OUTPUT_SPS ×` the symbol rate the clock loop
    /// measured over the fragment (the entered Br corrected by the loop's mean correction,
    /// [`phaseplane::DemodStats::final_br`]; the entered Br when the loop has no estimate), so
    /// the document lasts as long as the fragment and a Br measured on it is the record's
    /// (P-33, GitHub #25: the entered Br may be a tracked value, e.g. 2399.02 for 2399.95 Bd,
    /// which gave `8 × 2399.02` Hz). Accuracy: the loop's mean, well below 10 ppm on a
    /// locked clock over thousands of symbols. The document's Br is `rate / OUTPUT_SPS`.
    pub fn output(&self, progress: Progress<'_>) -> Result<(Samples, f64, f64), OpError> {
        self.output_in(self.range, progress)
    }

    /// [`Self::output`] over the record samples `range` (clamped into the fragment; the
    /// whole fragment when empty): the part `Run segment` demodulates (P-43).
    pub fn output_in(
        &self,
        range: (usize, usize),
        progress: Progress<'_>,
    ) -> Result<(Samples, f64, f64), OpError> {
        let range = self.clamp_range(range);
        let sig = &self.sig;
        let br = self.p.br;
        let w = self.saved_taps();
        // Residual carrier on the training span.
        let (k0, k1) = self.train_range();
        let ys = normalized(&self.outputs_range(w, k0, k1));
        let (_, _, om) = self.track_full(&ys);
        let df = om * br / TAU;
        let dp = DemodParams {
            carrier: self.p.carrier,
            br,
            n_ary: 1,
            kind: ConstellationKind::Psk,
            rrc: isd_capture_rrc(self.p.rrc),
            pll: PllSpeed::Medium,
            afc: false,
            max_symbols: 0,
            trajectory_symbols: 0,
            ..DemodParams::default()
        };
        let track = if self.c.kind().is_qam() || !self.p.track.is_finite() {
            0.0
        } else {
            self.p.track.clamp(0.0, 0.5)
        };
        // BPSK (non-circular): decision-directed tracking from the residual carrier.
        let bpsk = (self.c.kind() == ConstellationKind::Psk && self.c.order() == 2).then_some(om);
        let mut eq = StreamEq::new(w, self.scale, track, self.c.cma_radius(), bpsk);
        let mut cb = |h: &[Complex32]| eq.push(h);
        let (sync, _) = phaseplane::run_sync_with(
            sig,
            range,
            &dp,
            progress,
            &mut phaseplane::SyncOptions {
                stream: Some(&mut cb),
                ..Default::default()
            },
        )?;
        let y = eq.finish();
        let br_out = measured_br(sync.stats().final_br, br);
        // The residual carrier in Hz of the output's own time axis.
        let df = df * br_out / br;
        Ok((y.into(), OUTPUT_SPS * br_out, df))
    }

    /// The corrected training fragment at 4 samples per symbol (the best taps' T/2 outputs,
    /// interpolated ×2) and its PLL frequency (rad/symbol).
    fn corrected_4sps(&self) -> Result<(Vec<Complex32>, f64), OpError> {
        let (k0, k1) = self.train_range();
        let taps = self.saved_taps();
        let y = normalized(&self.outputs_range(taps, k0, k1));
        let ys: Vec<Complex32> = y.iter().map(|v| to32(*v)).collect();
        // Interleave with the half-symbol outputs for a 2-sps stream, then ×2.
        let h = taps.len() / 2;
        let wc: Vec<C64> = taps.iter().map(|v| v.conj()).collect();
        let mut y2 = Vec::with_capacity(2 * ys.len());
        for (j, s) in ys.iter().enumerate() {
            let k = k0 + j;
            let c = 2 * k + h;
            let mut acc = C64::new(0.0, 0.0);
            for (i, wi) in wc.iter().enumerate() {
                acc += wi * self.x[c - i];
            }
            y2.push(to32(acc));
            y2.push(*s);
        }
        let br = self.p.br;
        let r = Resampler::new(2.0 * br, 4.0 * br, &ResampleParams::default());
        let y4 = r.process_complex(&y2, &sa_dsp::no_progress)?;
        let (_, _, om) = self.track_full(&y);
        Ok((y4, om))
    }

    /// Spectrum of `y^N` of the corrected training fragment (4 samples per symbol for the
    /// plot) for the P-30 display, with the lines `(F, F ± Br)` in Hz relative to N × the
    /// carrier: `F` is the strongest bin within ±0.25·Br of `N·Δf` (Δf the corrector PLL's
    /// residual carrier), refined by a parabola, so the red line stands on the peak also when
    /// a low training MER leaves the PLL's estimate off it; `N·Δf` without a finite bin there.
    pub fn xn_spectrum(
        &self,
        n: u32,
    ) -> Result<(sa_dsp::spectrum::PowerSpectrum, [f64; 3]), OpError> {
        let (y4, om) = self.corrected_4sps()?;
        let br = self.p.br;
        let w = sa_dsp::involution::power(&y4, n, sa_dsp::involution::Normalize::Magnitude);
        let spec = welch_of(w.into(), 4.0 * br)?;
        let df = om * br / TAU;
        let nf = f64::from(n) * df;
        let nf = crate::isd_view::snap_peak(&spec, nf, 0.25 * br).unwrap_or(nf);
        Ok((spec, [nf, nf - br, nf + br]))
    }

    /// AM mode's display (P-30, SA help item25: "one line of the clock frequency for AM
    /// mode"): the spectrum of the envelope `|y|²` of the corrected training fragment, 0…2·Br,
    /// with the lines `(0, Br, Br)` (DC, the clock line twice: the display draws one red and
    /// two cyan lines). The clock line grows as the corrector restores the symbol shape.
    pub fn clock_spectrum(&self) -> Result<(sa_dsp::spectrum::PowerSpectrum, [f64; 3]), OpError> {
        let (y4, _) = self.corrected_4sps()?;
        let br = self.p.br;
        let e: Vec<f32> = y4.iter().map(|v| v.norm_sqr()).collect();
        let spec = welch_of(Samples::Real(e.into()), 4.0 * br)?;
        Ok((spec, [0.0, br, br]))
    }

    /// The display of the corrector's mode: [`Self::clock_spectrum`] in AM mode, else
    /// [`Self::xn_spectrum`] of degree N.
    pub fn mode_spectrum(&self) -> Result<(sa_dsp::spectrum::PowerSpectrum, [f64; 3]), OpError> {
        if self.p.am && !self.p.xn {
            self.clock_spectrum()
        } else {
            self.xn_spectrum(self.p.degree.max(1))
        }
    }

    /// `range` clamped into the fragment; the whole fragment when the result is empty.
    fn clamp_range(&self, range: (usize, usize)) -> (usize, usize) {
        let (a, b) = self.range;
        let (s, e) = (range.0.clamp(a, b), range.1.clamp(a, b));
        if e > s { (s, e) } else { self.range }
    }

    /// The corrected signal ([`Self::output`] as a complex document at 8 samples per symbol),
    /// computed once per set of saved taps and cached (shared by the session's clones).
    pub fn corrected_signal(&self, progress: Progress<'_>) -> Result<Signal, OpError> {
        self.corrected_with_residual(progress).map(|(s, _)| s)
    }

    /// [`Self::corrected_signal`] and the residual carrier (Hz) the corrector's PLL measured
    /// on the training span ([`Self::output`]).
    pub fn corrected_with_residual(
        &self,
        progress: Progress<'_>,
    ) -> Result<(Signal, f64), OpError> {
        self.corrected_in(self.range, progress)
    }

    /// [`Self::corrected_with_residual`] over the record samples `range`
    /// ([`Self::output_in`]); cached per set of saved taps and range.
    pub fn corrected_in(
        &self,
        range: (usize, usize),
        progress: Progress<'_>,
    ) -> Result<(Signal, f64), OpError> {
        let range = self.clamp_range(range);
        let taps = self.saved_taps().to_vec();
        if let Ok(g) = self.corrected.lock()
            && let Some((t, r, sig, df)) = g.as_ref()
            && *t == taps
            && *r == range
        {
            let _ = progress(1.0);
            return Ok((sig.clone(), *df));
        }
        let (y, sr, df) = self.output_in(range, progress)?;
        let sig = Signal::new(y, sr, "ISD corrected");
        if let Ok(mut g) = self.corrected.lock() {
            *g = Some((taps, range, sig.clone(), df));
        }
        Ok((sig, df))
    }

    /// MER (dB) at which the improved algorithm switches to decision-directed LMS: the
    /// PhasePlane equalizer's CMA → LMS threshold
    /// ([`phaseplane::equalizer::dd_switch_db`]; PSK-8 11.9, QAM-16 13.5, QAM-32 16.5 dB).
    pub fn dd_switch_db(&self) -> f64 {
        phaseplane::equalizer::dd_switch_db(&self.c)
    }

    /// `10·log10(order) + 6` dB (PSK-8 15 dB, QAM-16 18 dB, QAM-32 21 dB): decisions almost
    /// free of errors ([`Self::decisions_reliable`]); from here the improved algorithm switches
    /// to decision-directed LMS without waiting for the blind stage to converge.
    fn reliable_db(&self) -> f64 {
        10.0 * f64::from(self.c.order()).log10() + 6.0
    }

    /// The corrector's decisions are reliable: its best MER reaches `10·log10(order) + 6` dB
    /// (PSK-8 15 dB, QAM-16 18 dB), enough to trust its PLL's residual carrier for the
    /// demodulation of the corrected signal. Stricter than [`Self::dd_switch_db`], from which
    /// the improved algorithm switches to decision-directed LMS once the blind stage has
    /// converged.
    pub fn decisions_reliable(&self) -> bool {
        !self.c.is_unmodulated() && self.best.1 >= self.reliable_db()
    }

    /// PhasePlane `Start` with the corrector on (`Corr-ON`, SA help item29: after the Auto
    /// steps "set … n-Ary … and press Start"): demodulate the **corrected** signal — the
    /// streamed output of [`Self::output`] (best taps, the whole fragment, re-timed at 8
    /// samples per symbol) — with `params` (document Carrier / BR, n-Ary, PLL …). The
    /// corrected signal is at baseband of the session's carrier and already matched-filtered
    /// and re-timed, so it is demodulated with the carrier `params.carrier − session carrier`,
    /// the corrected signal's own Br (its rate / 8: the symbol rate the clock loop measured),
    /// RRC and clock recovery off. The tracked carriers, the final carrier and the symbols'
    /// frequency are mapped back to the document (+ session carrier; `on_track` gets the
    /// mapped values); the tracked and final Br are the corrected signal's, i.e. the record's
    /// measured symbol rate. `params` are reported as given (the window's Carrier / BR …), so
    /// the result compares with the window's settings.
    pub fn demodulate_corrected(
        &self,
        params: &DemodParams,
        progress: Progress<'_>,
        on_track: &mut phaseplane::TrackSink<'_>,
    ) -> Result<phaseplane::DemodResult, OpError> {
        self.demodulate_corrected_in(params, self.range, progress, on_track)
    }

    /// [`Self::demodulate_corrected`] of the record samples `range` only (P-43 `Run segment`
    /// with `Corr-ON`: the corrected signal of that part, [`Self::corrected_in`]); the
    /// result's range is `range` (clamped into the fragment).
    pub fn demodulate_corrected_in(
        &self,
        params: &DemodParams,
        range: (usize, usize),
        progress: Progress<'_>,
        on_track: &mut phaseplane::TrackSink<'_>,
    ) -> Result<phaseplane::DemodResult, OpError> {
        let fc0 = self.p.carrier;
        let range = self.clamp_range(range);
        let (sig, df) = self.corrected_in(range, &sa_dsp::progress::stage(progress, 0.0, 0.5))?;
        let q = self.corrected_demod_params(params, &sig, df);
        let mut cb = |mut t: phaseplane::TrackPoint| {
            t.carrier_hz += fc0;
            on_track(t);
        };
        let mut r = phaseplane::demodulate_tracked(
            &sig,
            &Selection::default(),
            &q,
            &sa_dsp::progress::stage(progress, 0.5, 1.0),
            &mut cb,
        )?;
        let offset = r.params.offset;
        r.params = *params;
        r.params.offset = offset;
        // The record samples it covers (the corrected signal lasts as long, see `output`).
        // Its symbols map onto them at the corrected signal's own symbol period (record
        // samples per OUTPUT_SPS corrected samples): the range ends after the symbols of a
        // pass, so `sample_of` / `segment_of` (P-41, P-42) are exact within a symbol also when
        // the demodulator gives a few symbols fewer than the signal holds.
        let n_sig = sig.samples.len() as f64 / OUTPUT_SPS;
        let pass = match r.pass_starts.get(1) {
            Some(&s) => Some(s.saturating_sub(r.pass_starts[0])),
            None if !r.truncated => Some(r.symbols.len()),
            None => None,
        };
        r.range = match pass {
            Some(m) if m > 0 && n_sig >= 1.0 => {
                let per = (range.1 - range.0) as f64 / n_sig;
                (
                    range.0,
                    (range.0 + (m as f64 * per).round() as usize).min(range.1),
                )
            }
            _ => range,
        };
        r.stats.final_carrier_hz += fc0;
        for t in &mut r.track {
            t.carrier_hz += fc0;
        }
        for s in &mut r.symbols {
            s.freq_hz = (f64::from(s.freq_hz) + fc0) as f32;
        }
        Ok(r)
    }
}

impl IsdSession {
    /// The demodulator settings for the corrected signal `sig` (residual carrier `df`) from
    /// the window's `params`: the carrier relative to the session's, the corrected signal's
    /// own symbol rate (its sample rate / [`OUTPUT_SPS`]: one symbol is exactly
    /// [`OUTPUT_SPS`] samples), no RRC and no clock recovery (it is re-timed already).
    fn corrected_demod_params(&self, params: &DemodParams, sig: &Signal, df: f64) -> DemodParams {
        let mut q = *params;
        q.carrier = params.carrier - self.p.carrier;
        // Once the corrector's decisions are reliable its PLL knows the residual carrier: start
        // there and skip the coarse AFC, whose X^M search on the corrected signal can jump to
        // a wrong line (SA article item82, AM mode: −69.9 Hz, carrier lost after the
        // corrector had reached 19.9 dB).
        if self.decisions_reliable() && df.is_finite() {
            q.carrier += df;
            q.afc = false;
        }
        q.br = sig.info.sample_rate / OUTPUT_SPS;
        q.rrc = None;
        q.clock_recovery = false;
        q
    }

    /// The quality curve (P-44) of the corrected signal of `range` (record samples; clamped
    /// into the fragment, an empty range is the whole fragment), for the strip under Corr-ON
    /// (P-55): every block demodulated as [`Self::demodulate_corrected_in`] does. The blocks
    /// and the range are mapped back linearly to record samples (the corrected signal lasts
    /// as long as the range, within a symbol); `params`, the sample rate and the block size
    /// are reported as asked for, so the curve compares with the window's settings.
    pub fn quality_corrected_in(
        &self,
        params: &crate::pp_quality::QualityParams,
        range: (usize, usize),
        progress: Progress<'_>,
    ) -> Result<crate::pp_quality::QualityCurve, OpError> {
        let range = self.clamp_range(range);
        let (sig, df) = self.corrected_in(range, &sa_dsp::progress::stage(progress, 0.0, 0.3))?;
        let mut q = *params;
        q.demod = self.corrected_demod_params(&params.demod, &sig, df);
        let mut c = crate::pp_quality::compute(
            &sig,
            &Selection::default(),
            &q,
            &sa_dsp::progress::stage(progress, 0.3, 1.0),
        )?;
        let n = sig.samples.len().max(1) as f64;
        let k = (range.1 - range.0) as f64 / n;
        let map = |s: usize| (range.0 + (s as f64 * k).round() as usize).min(range.1);
        for b in &mut c.blocks {
            (b.start, b.end) = (map(b.start), map(b.end));
        }
        if let Some(b) = c.blocks.last_mut() {
            b.end = range.1;
        }
        c.range = range;
        c.sample_rate = self.sig.info.sample_rate;
        c.params = *params;
        Ok(c)
    }
}

/// Welch spectrum (FFT up to 2¹⁴) of a display stream.
fn welch_of(x: Samples, sr: f64) -> Result<sa_dsp::spectrum::PowerSpectrum, OpError> {
    let len = x.len();
    let wp = sa_dsp::spectrum::WelchParams {
        fft_size: len.next_power_of_two().clamp(256, 1 << 14),
        ..Default::default()
    };
    sa_dsp::spectrum::welch(&x, (0, len), sr, &wp, &sa_dsp::no_progress).map_err(|e| match e {
        sa_dsp::spectrum::SpectrumError::Cancelled => OpError::Cancelled,
        sa_dsp::spectrum::SpectrumError::Invalid(m) => OpError::Invalid(m),
    })
}

/// Streaming fractionally spaced equalizer followed by a ×4 interpolator (2 → 8 samples
/// per symbol): `y2[n] = Σᵢ w̄ᵢ·x[n + L/2 − i]`, then zero-stuffing and a Kaiser low-pass
/// (cut-off Br, 80 dB) in polyphase form. Delays are compensated: `y8[4n] = y2[n]`.
struct StreamEq {
    wc: Vec<C64>,
    scale: f64,
    /// Input history (normalized), `x[base..]`.
    x: Vec<C64>,
    base: usize,
    /// Next y2 index to produce.
    n: usize,
    /// y2 history for the interpolator.
    y2: Vec<C64>,
    y2_base: usize,
    m: usize,
    g: Vec<f64>,
    out: Vec<Complex32>,
    skip: usize,
    /// Tracking step (normalized CMA at the strobes; 0: static taps).
    track: f64,
    /// CMA radius R₂ of the tracking.
    r2: f64,
    /// BPSK: decision-directed tracking instead of CMA, with its own carrier loop (phase,
    /// frequency in rad/symbol; the phase is set from the first strobe). Complex CMA on the
    /// non-circular BPSK lets the taps drift into solutions that mix I and Q (BPSK through
    /// multipath at 16 dB: MER 15.2 dB tracked against 19.1 dB with the trained taps).
    bpsk: Option<(Option<f64>, f64)>,
    /// BPSK: running mean of the decision error power over R₂ (≈ 64 symbols): below
    /// [`BPSK_DD_MAX_ERR`] the tracking is decision-directed, above it (wrong decisions after
    /// a channel change) it falls back to CMA until the decisions are reliable again.
    bpsk_err: f64,
    /// Scratch: the inputs under the taps at a strobe.
    xs: Vec<C64>,
}

/// Proportional gain of the BPSK tracker's carrier loop (per symbol); the integral gain is
/// its square / 4 (critically damped).
const BPSK_PLL_GAIN: f64 = 0.02;
/// Decision error power over R₂ below which the BPSK tracking is decision-directed (a MER of
/// about 7 dB; the decisions are then mostly right).
const BPSK_DD_MAX_ERR: f64 = 0.2;

impl StreamEq {
    /// `bpsk_om`: BPSK, decision-directed tracking starting at the residual carrier
    /// `om` (rad/symbol); `None`: CMA tracking.
    fn new(w: &[C64], scale: f64, track: f64, r2: f64, bpsk_om: Option<f64>) -> StreamEq {
        // Low-pass at the 8·Br rate: −6 dB at Br (1/8), transition 0.6·Br.
        let mut g = sa_dsp::fir::lowpass(0.125, 0.075, 80.0);
        if g.len().is_multiple_of(2) {
            g.push(0.0);
        }
        let g: Vec<f64> = g.iter().map(|v| v * 4.0).collect();
        let skip = g.len() / 2;
        StreamEq {
            wc: w.iter().map(|v| v.conj()).collect(),
            scale,
            x: Vec::new(),
            base: 0,
            n: 0,
            y2: Vec::new(),
            y2_base: 0,
            m: 0,
            g,
            out: Vec::new(),
            skip,
            track,
            r2,
            bpsk: bpsk_om.map(|om| (None, if om.is_finite() { om } else { 0.0 })),
            bpsk_err: 0.0,
            xs: Vec::new(),
        }
    }

    fn x_at(&self, j: isize) -> C64 {
        if j < self.base as isize {
            return C64::new(0.0, 0.0);
        }
        self.x
            .get(j as usize - self.base)
            .copied()
            .unwrap_or(C64::new(0.0, 0.0))
    }

    fn push(&mut self, h: &[Complex32]) {
        let s = self.scale;
        self.x.extend(
            h.iter()
                .map(|v| C64::new(f64::from(v.re) * s, f64::from(v.im) * s)),
        );
        let hl = self.wc.len() / 2;
        // y2[n] needs x up to n + L/2.
        while self.n + hl < self.base + self.x.len() {
            self.emit_y2();
        }
        self.trim();
    }

    fn emit_y2(&mut self) {
        let hl = self.wc.len() as isize / 2;
        let n = self.n as isize;
        let mut acc = C64::new(0.0, 0.0);
        for (i, wi) in self.wc.iter().enumerate() {
            acc += wi * self.x_at(n + hl - i as isize);
        }
        // Tracking at the symbol strobes (odd T/2 samples, `y2[2k+1]` = symbol k): normalized
        // CMA, `w̄ᵢ ← w̄ᵢ − μ·e·y·x̄ᵢ / Σ|x|²` with the bounded error
        // `e = (|y|² − R₂) / max(|y|², R₂)` ∈ (−1, 1): every update changes the taps by at
        // most μ relative to them, and the output modulus stays anchored at R₂ (the trained
        // taps' level; a relative reference would let the gain drift: on a poor stretch of
        // STANAG 4285 it fell 30× in 30 s and the demodulator read noise).
        if self.track > 0.0 && n % 2 == 1 {
            let mut xs = std::mem::take(&mut self.xs);
            xs.clear();
            xs.extend((0..self.wc.len()).map(|i| self.x_at(n + hl - i as isize)));
            let px: f64 = xs.iter().map(|v| v.norm_sqr()).sum();
            let p = acc.norm_sqr();
            let d = p.max(self.r2);
            let err = match self.bpsk.as_mut() {
                // BPSK: decision-directed, `e = y − â·e^{jθ}` with `â = ±√R₂` the decision
                // of the derotated strobe and θ from a second-order loop on it.
                Some((theta, om)) if p.is_finite() && p > 0.0 => {
                    let th = match *theta {
                        Some(t) => t + *om,
                        // Phase of the first strobe (mod π: BPSK has no other reference).
                        None => 0.5 * (acc * acc).arg(),
                    };
                    let rot = C64::from_polar(1.0, th);
                    let z = acc * rot.conj();
                    let a = self.r2.sqrt() * z.re.signum();
                    let ep = (z.im * z.re.signum() / z.norm()).clamp(-1.0, 1.0);
                    *theta = Some((th + BPSK_PLL_GAIN * ep).rem_euclid(TAU));
                    *om += BPSK_PLL_GAIN * BPSK_PLL_GAIN / 4.0 * ep;
                    let e = acc - rot * a;
                    self.bpsk_err += (e.norm_sqr() / self.r2 - self.bpsk_err) / 64.0;
                    if self.bpsk_err <= BPSK_DD_MAX_ERR {
                        Some(e)
                    } else {
                        Some(acc * ((p - self.r2) / d))
                    }
                }
                Some(_) => None,
                None if d > 0.0 && p.is_finite() => Some(acc * ((p - self.r2) / d)),
                None => None,
            };
            if let Some(e) = err
                && px > 0.0
            {
                let g = e * (self.track / px);
                for (c, x) in self.wc.iter_mut().zip(&xs) {
                    *c -= g * x.conj();
                }
            }
            self.xs = xs;
        }
        self.y2.push(acc);
        self.n += 1;
        self.interpolate();
    }

    /// Produce the 8-sps outputs that the new y2 sample completes.
    fn interpolate(&mut self) {
        // Output m (8-sps index, before delay compensation) = Σ_k g[m − 4k]·y2[k].
        let last = self.y2_base + self.y2.len(); // y2 known for k < last
        while self.m < 4 * last {
            let m = self.m as isize;
            let mut acc = C64::new(0.0, 0.0);
            let lg = self.g.len() as isize;
            // k from ceil((m − lg + 1)/4) to floor(m/4).
            let k_hi = m.div_euclid(4);
            let k_lo = (m - lg + 1 + 3).div_euclid(4).max(0);
            for k in k_lo..=k_hi {
                let gi = m - 4 * k;
                if gi < 0 || gi >= lg {
                    continue;
                }
                let yk = if (k as usize) >= self.y2_base {
                    self.y2
                        .get(k as usize - self.y2_base)
                        .copied()
                        .unwrap_or(C64::new(0.0, 0.0))
                } else {
                    C64::new(0.0, 0.0)
                };
                acc += yk * self.g[gi as usize];
            }
            if self.skip > 0 {
                self.skip -= 1;
            } else {
                self.out.push(to32(acc));
            }
            self.m += 1;
        }
    }

    fn trim(&mut self) {
        let hl = self.wc.len();
        if self.n > self.base + hl + 4096 {
            let keep = self.n - hl;
            self.x.drain(..keep - self.base);
            self.base = keep;
        }
        let need = self.g.len() / 4 + 2;
        let last = self.y2_base + self.y2.len();
        if last > self.y2_base + need + 4096 {
            let keep = last - need;
            self.y2.drain(..keep - self.y2_base);
            self.y2_base = keep;
        }
    }

    /// Flush the delays and return the output (`4·len(y2)` samples).
    fn finish(mut self) -> Vec<Complex32> {
        let total = self.base + self.x.len();
        while self.n < total {
            self.emit_y2();
        }
        let want = 4 * self.n;
        // Zero input after the end flushes the interpolator.
        let extra = self.g.len() / 4 + 2;
        for _ in 0..extra {
            self.y2.push(C64::new(0.0, 0.0));
            self.interpolate();
        }
        self.out.truncate(want);
        self.out
    }
}

/// The record samples the training stream is captured from: from `start` (clamped into
/// `range`; the start of `range` without one) to the end of `range`, moved back so that
/// `need` symbols of `sps` samples fit when the range holds them.
fn capture_range(
    range: (usize, usize),
    start: Option<usize>,
    need: usize,
    sps: f64,
) -> (usize, usize) {
    let (a, b) = range;
    let Some(s) = start else {
        return range;
    };
    let len = if sps.is_finite() && sps > 0.0 {
        ((need as f64 + 4.0) * sps).ceil() as usize
    } else {
        0
    };
    let s = s.clamp(a, b).min(b.saturating_sub(len)).max(a);
    (s, b)
}

/// Training symbols for an upper-graph window of `window` samples (P-55): the symbols in
/// it, at least [`MIN_WINDOW_TRAINING`] (a short window at a high sample rate holds too few
/// for the taps) and at most the default [`IsdParams::training`].
pub fn window_training(window: usize, sample_rate: f64, br: f64) -> usize {
    let n = window as f64 * br / sample_rate;
    let max = IsdParams::default().training;
    if n.is_finite() {
        (n.round() as usize).clamp(MIN_WINDOW_TRAINING, max)
    } else {
        max
    }
}

/// Fewest training symbols of [`window_training`]. On STANAG 4285 (8-PSK through an HF
/// channel) 1000 symbols gave the corrector 1–3 dB less than 4000.
pub const MIN_WINDOW_TRAINING: usize = 2048;

/// Front-end filter of the ISD capture: the given RRC, or with RRC off an RRC with α = 1 — band-
/// limited to ±Br with a zero at Br, the Nyquist frequency of the 2-samples-per-symbol stream
/// (PhasePlane's wide ±2.5·Br low-pass would fold the noise between Br and 2.5·Br into the
/// band; the equalizer compensates the shape).
fn isd_capture_rrc(rrc: Option<f64>) -> Option<f64> {
    Some(rrc.unwrap_or(1.0))
}

/// Samples per symbol of the corrected output document.
pub const OUTPUT_SPS: f64 = 8.0;

/// Default [`IsdParams::track`]. On STANAG 4285 (8-PSK, 2400 Bd, HF multipath, taps trained on
/// the 2 s window at the start of each run), MER Corr-OFF / fixed taps / tracking 0.02, 0.05
/// (dB): the 2 s window 12.2 / 18.4 / 20.4, 23.2; 10 s 9.3 / 9.6 / 16.5, 19.5; 10 s at 300 s
/// 6.0 / 3.8 / 11.7, 13.2; 30 s at 2000 s 5.2 / 1.2 / 7.3, 8.9. The fixed taps are worse than
/// Corr-OFF away from their window; a larger step tracks faster but adds more gradient noise
/// on a steady channel.
pub const TRACK_MU: f64 = 0.05;

/// The symbol rate of the output ([`IsdSession::output`]): the clock loop's measured Br when
/// it is finite and within the loop's pull range (±5 % of the loop's correction, ≤ 6 % of the
/// entered `br`), else `br`.
fn measured_br(measured: f64, br: f64) -> f64 {
    if measured.is_finite() && (measured / br - 1.0).abs() <= 0.06 {
        measured
    } else {
        br
    }
}

/// Points of the constellation displays.
pub const MAX_SHOWN: usize = 20_000;

/// Below this share of the power of `y^N` in its spectral line, `|E aᴺ|²/E|a|²ᴺ` of the
/// constellation, the X^N criterion of a QAM has almost no line to take its phase reference
/// from and the corrector shows [`xn_degree_hint`] (P-56).
pub const XN_MIN_LINE_SHARE: f64 = 0.05;

/// Degrees [`xn_degree_hint`] chooses its suggestions from.
pub const XN_HINT_DEGREES: std::ops::RangeInclusive<u32> = 4..=32;

/// Share of the power of `aᴺ` in its mean, `|E aᴺ|²/E|a|²ᴺ`, over the points of `c` (the X^N
/// line's share of the power of an ideal output): QAM-16 0.15…0.27 at every multiple of 4;
/// QAM-32 0.012 / 0.027 / 0.16 / 0.17 / 0.014 / 0.21 / 0.17 / 0.0002 at N = 4…32; 0 for a QAM
/// at an N that is not a multiple of 4 (π/2 symmetry); 1 for PSK-M with M | N.
pub fn xn_line_share(c: &Constellation, n: u32) -> f64 {
    if n == 0 || c.kind().is_qam() && !n.is_multiple_of(4) {
        return 0.0;
    }
    let (m, p) = c
        .points()
        .iter()
        .fold((C64::new(0.0, 0.0), 0.0), |(m, p), a| {
            let a = C64::new(f64::from(a.re), f64::from(a.im));
            (m + a.powu(n), p + a.norm_sqr().powi(n as i32))
        });
    let k = c.points().len().max(1) as f64;
    let (m, p) = (m / k, p / k);
    if p > 0.0 { m.norm_sqr() / p } else { 0.0 }
}

/// The best one or two X^N degrees of `c` from [`XN_HINT_DEGREES`] by line share (only those
/// at or above [`XN_MIN_LINE_SHARE`]; degrees up to 16 first, as a higher power amplifies the
/// noise; equal shares → the smaller N), in increasing order. QAM-16 and QAM-32: 12 and 16.
pub fn xn_suggested_degrees(c: &Constellation) -> Vec<u32> {
    let mut good: Vec<(u32, f64)> = XN_HINT_DEGREES
        .map(|n| (n, xn_line_share(c, n)))
        .filter(|&(_, s)| s >= XN_MIN_LINE_SHARE)
        .collect();
    if good.iter().any(|&(n, _)| n <= 16) {
        good.retain(|&(n, _)| n <= 16);
    }
    good.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut best: Vec<u32> = good.iter().take(2).map(|&(n, _)| n).collect();
    best.sort_unstable();
    best
}

/// P-56: the hint shown next to the corrector's N (and as a CLI warning) when X^N is used on a
/// QAM and degree `n` gives almost no line ([`xn_line_share`] below [`XN_MIN_LINE_SHARE`]),
/// e.g. `"X^32 has almost no line for QAM-32: use 12 or 16"`. `None` for PSK, π/4-DQPSK and
/// a good degree. Nothing is blocked: the corrector runs with any N.
pub fn xn_degree_hint(kind: ConstellationKind, n_ary: u32, n: u32) -> Option<String> {
    if !kind.is_qam() {
        return None;
    }
    let c = Constellation::new(kind, n_ary);
    if xn_line_share(&c, n) >= XN_MIN_LINE_SHARE {
        return None;
    }
    let best: Vec<String> = xn_suggested_degrees(&c)
        .iter()
        .map(u32::to_string)
        .collect();
    let mut t = format!("X^{n} has almost no line for {}", c.describe());
    if !best.is_empty() {
        t.push_str(&format!(": use {}", best.join(" or ")));
    }
    Some(t)
}

/// Degrees tried by [`auto_degree`] (SA article item101: QAM-16 on an HF channel is
/// corrected at the 12th degree; 4 and 8 are the usual PSK/QAM degrees).
pub const AUTO_DEGREES: [u32; 3] = [4, 8, 12];
/// A degree must beat a lower one by this much MER to be preferred (dB).
pub const AUTO_DEGREE_MARGIN_DB: f64 = 0.1;

/// One degree of [`auto_degree`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct DegreeTrial {
    /// Degree N of the X^N criterion.
    pub degree: u32,
    /// Best MER reached ([`IsdSession::best_mer`]), dB.
    pub best_mer: f64,
}

/// Result of [`auto_degree`].
#[derive(Debug, Clone)]
pub struct AutoDegree {
    /// Every degree tried, in order.
    pub trials: Vec<DegreeTrial>,
    /// The degree kept.
    pub degree: u32,
    /// Its session (best taps kept, see [`IsdSession::keep_best`]).
    pub session: IsdSession,
}

/// Auto-ISD: run `steps` single Steps (the `Auto` button pressed `steps` times) in X^N mode
/// for every degree of `degrees` (default [`AUTO_DEGREES`]), each from a copy of `base`
/// reset to the centre spike (same capture and training span; its AM / improved settings
/// are kept, X^N is switched on), and keep the degree with the best MER — a higher degree only if it is at least
/// [`AUTO_DEGREE_MARGIN_DB`] better. Deterministic; costs `degrees.len()` corrector runs.
/// Cancellable through `progress`.
pub fn auto_degree(
    base: &IsdSession,
    degrees: &[u32],
    steps: usize,
    progress: Progress<'_>,
) -> Result<AutoDegree, OpError> {
    let degrees: &[u32] = if degrees.is_empty() {
        &AUTO_DEGREES
    } else {
        degrees
    };
    let steps = steps.max(1);
    let total = (degrees.len() * steps) as f32;
    let mut trials = Vec::with_capacity(degrees.len());
    let mut best: Option<(u32, IsdSession)> = None;
    for (i, &d) in degrees.iter().enumerate() {
        let mut s = base.clone();
        let p = *s.params();
        s.set_mode(p.am, true, d, p.improved);
        // From the centre spike with this degree (and the AM warm-up of QAM in X^N mode).
        s.reset();
        for j in 0..steps {
            let k = (i * steps + j) as f32;
            s.step_with(&sa_dsp::progress::stage(
                progress,
                k / total,
                (k + 1.0) / total,
            ))?;
        }
        s.keep_best();
        let mer = s.best_mer();
        trials.push(DegreeTrial {
            degree: d,
            best_mer: mer,
        });
        if best
            .as_ref()
            .is_none_or(|(_, b)| mer > b.best_mer() + AUTO_DEGREE_MARGIN_DB)
        {
            best = Some((d, s));
        }
    }
    let _ = progress(1.0);
    let (degree, session) = best.ok_or_else(|| OpError::Invalid("no degree to try".into()))?;
    Ok(AutoDegree {
        trials,
        degree,
        session,
    })
}

/// Mean of `v` over ±[`XN_HALF_WINDOW`] symbols around each index (shorter at the ends).
fn local_mean(v: &[C64]) -> Vec<C64> {
    let mut cum = Vec::with_capacity(v.len() + 1);
    cum.push(C64::new(0.0, 0.0));
    for a in v {
        let last = *cum.last().expect("non-empty");
        cum.push(last + a);
    }
    let n = v.len();
    (0..n)
        .map(|k| {
            let a = k.saturating_sub(XN_HALF_WINDOW);
            let b = (k + XN_HALF_WINDOW + 1).min(n);
            (cum[b] - cum[a]) / (b - a) as f64
        })
        .collect()
}

/// Symbols of the QAM residual-carrier estimate ([`line_rotation`] of `y⁴`).
const LINE_SYMBOLS: usize = 16_384;

/// Rotation per symbol (rad, in (−π, π]) of the strongest spectral line of `u`: the peak of
/// its periodogram (zero-padded to ≥ 4× its length) refined by parabolic interpolation of the
/// magnitude. The maximum-likelihood estimate of a line in white noise: unlike the lag-1
/// estimate `arg Σ u_k·ū_{k−1}`, whose noise term grows with E|u|² rather than with the
/// line's power, it holds while `n·|E u|²/E|u|²` is ≳ 20 — QAM-32's X⁴ line (1.2 % of the
/// power) from ≈ 2000 symbols. Accuracy ≈ 1/(n·√SNR) rad/symbol.
fn line_rotation(u: &[C64]) -> f64 {
    let n = u.len();
    if n < 2 {
        return 0.0;
    }
    let nfft = (4 * n).next_power_of_two();
    let mut buf: Vec<C64> = u.to_vec();
    buf.resize(nfft, C64::new(0.0, 0.0));
    rustfft::FftPlanner::<f64>::new()
        .plan_fft_forward(nfft)
        .process(&mut buf);
    let mag: Vec<f64> = buf.iter().map(|v| v.norm()).collect();
    let (k, _) =
        mag.iter().enumerate().fold(
            (0, f64::NEG_INFINITY),
            |b, (i, &v)| if v > b.1 { (i, v) } else { b },
        );
    let (a, b, c) = (mag[(k + nfft - 1) % nfft], mag[k], mag[(k + 1) % nfft]);
    let den = a - 2.0 * b + c;
    let d = if den < 0.0 {
        (0.5 * (a - c) / den).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let f = (k as f64 + d) / nfft as f64;
    let f = if f > 0.5 { f - 1.0 } else { f };
    TAU * f
}

fn to32(v: C64) -> Complex32 {
    Complex32::new(v.re as f32, v.im as f32)
}

fn normalized(y: &[C64]) -> Vec<C64> {
    let p = y.iter().map(|v| v.norm_sqr()).sum::<f64>() / y.len().max(1) as f64;
    let k = if p > 0.0 { 1.0 / p.sqrt() } else { 1.0 };
    y.iter().map(|v| v * k).collect()
}

/// Mean rotation per symbol of `y^m`, divided by m (rad/symbol).
#[cfg(test)]
fn residual_freq(y: &[C64], m: u32) -> f64 {
    let mut acc = C64::new(0.0, 0.0);
    let mut prev: Option<C64> = None;
    for v in y {
        let u = v.powu(m);
        if let Some(p) = prev {
            acc += u * p.conj();
        }
        prev = Some(u);
    }
    acc.arg() / f64::from(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The n-Ary an output document records: PSK n-Ary ≥ 2, 4 for π/4-DQPSK, none for QAM
    /// (PhasePlane would take a QAM order as a PSK n-Ary) and n-Ary 1.
    #[test]
    fn output_n_ary_per_kind() {
        let p = |kind, n_ary| IsdParams {
            kind,
            n_ary,
            ..IsdParams::default()
        };
        for n in [2, 4, 8, 16] {
            assert_eq!(p(ConstellationKind::Psk, n).output_n_ary(), Some(n));
        }
        assert_eq!(p(ConstellationKind::Psk, 1).output_n_ary(), None);
        assert_eq!(p(ConstellationKind::Pi4Dqpsk, 2).output_n_ary(), Some(4));
        for k in [
            ConstellationKind::Qam16,
            ConstellationKind::Qam32,
            ConstellationKind::Qam64,
        ] {
            assert_eq!(p(k, 16).output_n_ary(), None, "{k:?}");
        }
    }

    #[test]
    fn residual_frequency_of_rotating_qpsk() {
        let om = 0.01;
        let y: Vec<C64> = (0..2000)
            .map(|k| {
                C64::from_polar(
                    1.0,
                    std::f64::consts::FRAC_PI_4 * (1 + 2 * (k * 7 % 4)) as f64,
                ) * C64::from_polar(1.0, om * k as f64)
            })
            .collect();
        assert!((residual_freq(&y, 4) - om).abs() < 1e-9);
        let n = normalized(&[C64::new(2.0, 0.0), C64::new(0.0, 2.0)]);
        assert!((n[0].norm() - 1.0).abs() < 1e-12);
    }

    /// Round 2 (minor 6): the streamed output (front-end + clock recovery again, streaming
    /// equalizer, ×4 interpolator) carries the equalizer's training outputs at the strobes:
    /// y8[8k + 4] = y2[2k + 1].
    #[test]
    fn streamed_output_matches_equalizer_strobes() {
        let p = sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: 8000.0,
            carrier: 1800.0,
            baud: 1200.0,
            len: 40_000,
            amp: 0.3,
            complex: false,
            seed: 3,
        };
        let extra = sa_gen::ShapedExtra {
            channel: vec![(0.0, (1.0, 0.0)), (1.0, (0.3, 0.2))],
            ..Default::default()
        };
        let sig = Signal::new(sa_gen::shaped_with(&p, &extra), 8000.0, "t");
        let ip = IsdParams {
            carrier: 1800.0,
            br: 1200.0,
            training: 3000,
            // The trained taps unchanged (no tracking): the strobes are the training outputs.
            track: 0.0,
            ..IsdParams::default()
        };
        let mut ses =
            IsdSession::new(&sig, &Selection::default(), &ip, &sa_dsp::no_progress).unwrap();
        ses.auto(10, &sa_dsp::no_progress).unwrap();
        let (y, sr, _) = ses.output(&sa_dsp::no_progress).unwrap();
        assert!((sr / OUTPUT_SPS - 1200.0).abs() < 1e-3, "rate {sr}");
        let y8 = y.as_complex().unwrap();
        let (k0, k1) = ses.train_range();
        let y2 = ses.outputs_range(ses.saved_taps(), k0, k1);
        let mut worst = 0.0f64;
        let mut peak = 0.0f64;
        for (j, v) in y2.iter().enumerate() {
            let k = k0 + j;
            let o = y8[8 * k + 4];
            // Same units: both equalize the raw stream × the session's scale.
            let o = C64::new(f64::from(o.re), f64::from(o.im));
            worst = worst.max((o - v).norm());
            peak = peak.max(v.norm());
        }
        assert!(worst < 1e-3 * peak, "max deviation {worst} of {peak}");
        // Display == saved: the constellation uses the saved taps.
        assert_eq!(ses.constellation(10).len(), 10);
    }

    /// P-55 tracking: a record whose channel changes halfway (two multipath channels), the
    /// taps trained on the first half: the tracked output demodulates the whole record far
    /// better than the trained taps alone and than the record itself; QAM is not tracked.
    #[test]
    fn tracking_follows_a_changing_channel() {
        let half = |ch: Vec<(f64, (f64, f64))>, seed: u64| {
            let p = sa_gen::ShapedParams {
                constellation: sa_gen::Constellation::Psk8,
                pulse: sa_gen::Pulse::rrc(0.35),
                sample_rate: 8000.0,
                carrier: 1800.0,
                baud: 1200.0,
                len: 48_000,
                amp: 0.3,
                complex: false,
                seed,
            };
            let extra = sa_gen::ShapedExtra {
                channel: ch,
                ..Default::default()
            };
            let x = sa_gen::add_awgn(&sa_gen::shaped_with(&p, &extra), 30.0, seed + 1);
            x.as_real().unwrap().to_vec()
        };
        let mut x = half(vec![(0.0, (1.0, 0.0)), (1.0, (0.45, 0.3))], 7);
        x.extend(half(
            vec![(0.0, (1.0, 0.0)), (1.0, (-0.4, -0.35)), (2.0, (0.25, 0.0))],
            9,
        ));
        let sig = Signal::new(Samples::Real(x.into()), 8000.0, "t");
        let dp = DemodParams {
            carrier: 1800.0,
            br: 1200.0,
            n_ary: 8,
            pll: phaseplane::PllSpeed::Medium,
            ..DemodParams::default()
        };
        let mer = |track: f64| {
            let ip = IsdParams {
                carrier: 1800.0,
                br: 1200.0,
                n_ary: 8,
                am: true,
                training: 3000,
                start: Some(4000),
                track,
                ..IsdParams::default()
            };
            let mut s =
                IsdSession::new(&sig, &Selection::default(), &ip, &sa_dsp::no_progress).unwrap();
            for _ in 0..4 {
                s.step();
            }
            s.demodulate_corrected(&dp, &sa_dsp::no_progress, &mut |_| {})
                .unwrap()
                .stats
                .mer_db
        };
        let off = phaseplane::demodulate(&sig, &Selection::default(), &dp, &sa_dsp::no_progress)
            .unwrap()
            .stats
            .mer_db;
        let (fixed, tracked) = (mer(0.0), mer(TRACK_MU));
        assert!(
            tracked > fixed + 2.0 && tracked > off + 3.0,
            "off {off:.1}, fixed {fixed:.1}, tracked {tracked:.1}"
        );
    }

    /// P-55 tracking of BPSK (non-circular) is decision-directed: through multipath at 16 dB
    /// it costs at most 0.5 dB against the trained taps (complex CMA lost 4 dB there), also
    /// on a channel that changes halfway.
    #[test]
    fn bpsk_tracking_keeps_the_trained_quality() {
        let shaped = |ch: Vec<(f64, (f64, f64))>, len: usize, seed: u64| {
            let p = sa_gen::ShapedParams {
                constellation: sa_gen::Constellation::Bpsk,
                pulse: sa_gen::Pulse::rrc(0.35),
                sample_rate: 8000.0,
                carrier: 1800.0,
                baud: 1200.0,
                len,
                amp: 0.3,
                complex: false,
                seed,
            };
            let extra = sa_gen::ShapedExtra {
                channel: ch,
                ..Default::default()
            };
            let x = sa_gen::add_awgn(&sa_gen::shaped_with(&p, &extra), 16.0, seed + 1);
            x.as_real().unwrap().to_vec()
        };
        let dp = DemodParams {
            carrier: 1800.0,
            br: 1200.0,
            n_ary: 2,
            pll: phaseplane::PllSpeed::Medium,
            ..DemodParams::default()
        };
        let mer = |sig: &Signal, track: f64| {
            let ip = IsdParams {
                carrier: 1800.0,
                br: 1200.0,
                n_ary: 2,
                am: true,
                training: 3000,
                start: Some(4000),
                track,
                ..IsdParams::default()
            };
            let mut s =
                IsdSession::new(sig, &Selection::default(), &ip, &sa_dsp::no_progress).unwrap();
            for _ in 0..4 {
                s.step();
            }
            s.demodulate_corrected(&dp, &sa_dsp::no_progress, &mut |_| {})
                .unwrap()
                .stats
                .mer_db
        };
        let ch = vec![(0.0, (1.0, 0.0)), (1.0, (0.5, 0.35)), (2.0, (0.2, -0.1))];
        let x = shaped(ch.clone(), 96_000, 31);
        let sig = Signal::new(Samples::Real(x.into()), 8000.0, "t");
        let (fixed, tracked) = (mer(&sig, 0.0), mer(&sig, TRACK_MU));
        assert!(
            tracked >= fixed - 0.5,
            "steady channel: fixed {fixed:.1}, tracked {tracked:.1}"
        );
        // A channel that changes halfway: tracking is not worse than the trained taps (the
        // decision-directed tracking falls back to CMA while its decisions are unreliable).
        let mut x = shaped(ch, 48_000, 41);
        x.extend(shaped(
            vec![(0.0, (1.0, 0.0)), (1.0, (-0.45, -0.3)), (2.0, (0.25, 0.0))],
            48_000,
            43,
        ));
        let sig = Signal::new(Samples::Real(x.into()), 8000.0, "t");
        let (fixed, tracked) = (mer(&sig, 0.0), mer(&sig, TRACK_MU));
        assert!(
            tracked >= fixed - 0.5,
            "changing channel: fixed {fixed:.1}, tracked {tracked:.1}"
        );
    }

    /// P-55 tracking keeps the output level at the trained taps' (R₂): a record whose second
    /// half is 10 dB quieter (a fade) gives strobes of the same RMS in both halves (within
    /// 2 dB). A reference relative to the running output power let the gain drift (on a poor
    /// stretch of STANAG 4285 it fell 30× in 30 s and the demodulator read noise).
    #[test]
    fn tracking_keeps_the_output_level() {
        let p = sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Psk8,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: 8000.0,
            carrier: 1800.0,
            baud: 1200.0,
            len: 96_000,
            amp: 0.3,
            complex: false,
            seed: 11,
        };
        let extra = sa_gen::ShapedExtra {
            channel: vec![(0.0, (1.0, 0.0)), (1.0, (0.4, 0.25))],
            ..Default::default()
        };
        let mut x = sa_gen::shaped_with(&p, &extra).as_real().unwrap().to_vec();
        for v in &mut x[48_000..] {
            *v *= 10f32.powf(-0.5);
        }
        let x = sa_gen::add_awgn(&Samples::Real(x.into()), 35.0, 12);
        let sig = Signal::new(x, 8000.0, "t");
        let ip = IsdParams {
            carrier: 1800.0,
            br: 1200.0,
            n_ary: 8,
            training: 3000,
            start: Some(4000),
            ..IsdParams::default()
        };
        let mut s =
            IsdSession::new(&sig, &Selection::default(), &ip, &sa_dsp::no_progress).unwrap();
        for _ in 0..4 {
            s.step();
        }
        let (y, _, _) = s.output(&sa_dsp::no_progress).unwrap();
        let y = y.as_complex().unwrap();
        let rms = |a: usize, b: usize| {
            let v: Vec<f64> = y[a..b]
                .iter()
                .skip(4)
                .step_by(8)
                .map(|c| c.norm_sqr() as f64)
                .collect();
            (v.iter().sum::<f64>() / v.len() as f64).sqrt()
        };
        // Strobes at 8k + 4; the first 1.5 s of each half are skipped (the tracking's
        // settling after the start and after the fade).
        let n = y.len();
        let (a, b) = (rms(n / 8, n / 2), rms(n / 2 + n / 8, n));
        let db = 20.0 * (b / a).log10();
        assert!(
            db.abs() < 2.0,
            "first half {a:.3}, second half {b:.3} ({db:.1} dB)"
        );
    }

    /// P-44 with Corr-ON (P-55): the quality curve of the corrected signal of a multipath
    /// PSK-8 is clearly better than the record's, its blocks cover the record range in
    /// record samples, and it reports the parameters asked for.
    #[test]
    fn quality_of_the_corrected_signal() {
        let p = sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Psk8,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: 8000.0,
            carrier: 1800.0,
            baud: 1200.0,
            len: 96_000,
            amp: 0.3,
            complex: false,
            seed: 21,
        };
        let extra = sa_gen::ShapedExtra {
            channel: vec![(0.0, (1.0, 0.0)), (1.0, (0.5, 0.3)), (2.0, (0.25, 0.0))],
            ..Default::default()
        };
        let x = sa_gen::add_awgn(&sa_gen::shaped_with(&p, &extra), 30.0, 22);
        let sig = Signal::new(x, 8000.0, "t");
        let ip = IsdParams {
            carrier: 1800.0,
            br: 1200.0,
            n_ary: 8,
            training: 3000,
            ..IsdParams::default()
        };
        let mut s =
            IsdSession::new(&sig, &Selection::default(), &ip, &sa_dsp::no_progress).unwrap();
        s.auto(10, &sa_dsp::no_progress).unwrap();
        let qp = crate::pp_quality::QualityParams {
            demod: DemodParams {
                carrier: 1800.0,
                br: 1200.0,
                n_ary: 8,
                rrc: Some(0.35),
                ..DemodParams::default()
            },
            block_symbols: 0,
        };
        let off =
            crate::pp_quality::compute(&sig, &Selection::default(), &qp, &sa_dsp::no_progress)
                .unwrap();
        let on = s
            .quality_corrected_in(&qp, (8000, 88_000), &sa_dsp::no_progress)
            .unwrap();
        let median = |c: &crate::pp_quality::QualityCurve| {
            let mut v: Vec<f64> = c.blocks.iter().map(|b| b.db).collect();
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let (m_off, m_on) = (median(&off), median(&on));
        assert!(
            m_on > m_off + 3.0,
            "median S/N off {m_off:.1}, on {m_on:.1} dB"
        );
        assert_eq!(on.range, (8000, 88_000));
        assert_eq!(on.params, qp);
        assert_eq!(on.sample_rate, 8000.0);
        assert_eq!(on.blocks.first().unwrap().start, 8000);
        assert_eq!(on.blocks.last().unwrap().end, 88_000);
        assert!(on.blocks.windows(2).all(|w| w[0].end == w[1].start));
    }

    /// P-55: the training capture starts at `start` (clamped into the range), moved back so
    /// that the needed symbols fit; without a start it is the whole range.
    #[test]
    fn capture_range_and_window_training() {
        assert_eq!(capture_range((100, 10_000), None, 50, 4.0), (100, 10_000));
        assert_eq!(
            capture_range((100, 10_000), Some(2000), 50, 4.0),
            (2000, 10_000)
        );
        assert_eq!(
            capture_range((100, 10_000), Some(50), 50, 4.0),
            (100, 10_000)
        );
        // 54 symbols × 4 samples must fit before the end.
        assert_eq!(
            capture_range((100, 10_000), Some(9990), 50, 4.0),
            (9784, 10_000)
        );
        assert_eq!(capture_range((100, 200), Some(150), 50, 4.0), (100, 200));
        assert_eq!(
            capture_range((100, 10_000), Some(500), 50, f64::NAN),
            (500, 10_000)
        );
        // 30 blocks at 8 kHz, 2400 Bd: 4608 symbols; 48 kHz: at least 2048; at most 20 000.
        assert_eq!(window_training(15_360, 8000.0, 2400.0), 4608);
        assert_eq!(
            window_training(15_360, 48_000.0, 2400.0),
            MIN_WINDOW_TRAINING
        );
        assert_eq!(window_training(10_000_000, 8000.0, 2400.0), 20_000);
        assert_eq!(window_training(15_360, 0.0, 2400.0), 20_000);
        assert_eq!(measured_br(1200.5, 1200.0), 1200.5);
        assert_eq!(measured_br(f64::NAN, 1200.0), 1200.0);
        assert_eq!(measured_br(1400.0, 1200.0), 1200.0);
    }

    /// P-33 / P-55: the output's rate is 8 × the symbol rate the clock loop measured (the
    /// record's 1200.6 Bd, not the entered 1200), `output_in` covers the given part only, and
    /// the corrected demodulation of a part reports that part's record samples.
    #[test]
    fn output_rate_is_the_measured_symbol_rate() {
        let p = sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: 8000.0,
            carrier: 1800.0,
            baud: 1200.6,
            len: 80_000,
            amp: 0.3,
            complex: false,
            seed: 5,
        };
        let sig = Signal::new(sa_gen::shaped(&p), 8000.0, "t");
        let ip = IsdParams {
            carrier: 1800.0,
            br: 1200.0,
            training: 3000,
            start: Some(20_000),
            ..IsdParams::default()
        };
        let mut ses =
            IsdSession::new(&sig, &Selection::default(), &ip, &sa_dsp::no_progress).unwrap();
        let (a, b) = ses.training_range();
        assert!((a as i64 - 20_000).abs() < 200, "training from {a}");
        assert!((b as i64 - 40_000).abs() < 400, "training to {b}");
        ses.step();
        let (y, sr, _) = ses.output(&sa_dsp::no_progress).unwrap();
        assert!((sr / OUTPUT_SPS - 1200.6).abs() < 0.05, "rate {sr}");
        // The document lasts as long as the fragment (within a few symbols).
        let dur = y.len() as f64 / sr;
        assert!((dur - 10.0).abs() < 0.01, "{dur} s");
        let (y2, sr2, _) = ses
            .output_in((40_000, 64_000), &sa_dsp::no_progress)
            .unwrap();
        assert!((y2.len() as f64 / sr2 - 3.0).abs() < 0.01);
        let dp = DemodParams {
            carrier: 1800.0,
            br: 1200.0,
            n_ary: 4,
            ..DemodParams::default()
        };
        let r = ses
            .demodulate_corrected_in(&dp, (40_000, 64_000), &sa_dsp::no_progress, &mut |_| {})
            .unwrap();
        // The segment's record samples (the end within two symbols: the symbols demodulated).
        assert!(
            r.range.0 == 40_000 && r.range.1 <= 64_000 && r.range.1 + 14 >= 64_000,
            "{:?}",
            r.range
        );
        assert!(r.stats.mer_db > 20.0, "MER {}", r.stats.mer_db);
        // An empty or outside range is the whole fragment.
        assert_eq!(ses.clamp_range((5, 5)), (0, 80_000));
        assert_eq!(ses.clamp_range((70_000, 90_000)), (70_000, 80_000));
    }

    /// #27 video: a corrected document titled "MER 5.8 → NaN dB" (saved without a finished
    /// Step: none run, every Step stopped, or a Reset since). The title never shows NaN.
    #[test]
    fn output_label_without_a_step_has_no_nan() {
        let p = sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Psk8,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: 8000.0,
            carrier: 1800.0,
            baud: 1200.0,
            len: 40_000,
            amp: 0.3,
            complex: false,
            seed: 5,
        };
        let sig = Signal::new(sa_gen::shaped(&p), 8000.0, "t");
        let ip = IsdParams {
            carrier: 1800.0,
            br: 1200.0,
            am: false,
            xn: true,
            degree: 8,
            n_ary: 8,
            training: 3000,
            ..IsdParams::default()
        };
        let mut ses =
            IsdSession::new(&sig, &Selection::default(), &ip, &sa_dsp::no_progress).unwrap();
        let none = ses.output_label(21);
        assert!(
            none.starts_with("ISD corrector X^8 (21 taps), no steps, MER "),
            "{none}"
        );
        assert!(!none.contains("NaN"), "{none}");
        ses.step();
        let one = ses.output_label(21);
        assert!(one.contains(" → ") && !one.contains("NaN"), "{one}");
        ses.reset();
        assert!(ses.output_label(21).contains("no steps"));
    }

    /// A clean QAM (RRC, 35 dB S/N, complex, 4800 Bd at 48 kHz, 300 Hz carrier) and an ISD
    /// session on it in X^N mode of degree `nd`.
    fn clean_qam(kind: ConstellationKind, nd: u32) -> IsdSession {
        qam_session(kind, nd, 0.0, 0.0)
    }

    /// [`clean_qam`] with the signal's carrier `offset` Hz above the session's and rotated by
    /// `rot` rad.
    fn qam_session(kind: ConstellationKind, nd: u32, offset: f64, rot: f64) -> IsdSession {
        qam_session_snr(kind, nd, offset, rot, 35.0)
    }

    /// [`qam_session`] at the full-band S/N `snr` dB (Es/N0 ≈ `snr` + 10 dB: complex, 10
    /// samples per symbol).
    fn qam_session_snr(
        kind: ConstellationKind,
        nd: u32,
        offset: f64,
        rot: f64,
        snr: f64,
    ) -> IsdSession {
        let gc = match kind {
            ConstellationKind::Qam32 => sa_gen::Constellation::Qam32,
            _ => sa_gen::Constellation::Qam16,
        };
        let p = sa_gen::ShapedParams {
            constellation: gc,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: 48000.0,
            carrier: 300.0 + offset,
            baud: 4800.0,
            len: 96_000,
            amp: 0.3,
            complex: true,
            seed: 21,
        };
        let Samples::Complex(x) = sa_gen::add_awgn(&sa_gen::shaped(&p), snr, 22) else {
            unreachable!("complex signal")
        };
        let r = Complex32::from_polar(1.0, rot as f32);
        let x: Vec<Complex32> = x.iter().map(|v| v * r).collect();
        let sig = Signal::new(Samples::Complex(x.into()), 48000.0, "t");
        let ip = IsdParams {
            carrier: 300.0,
            br: 4800.0,
            kind,
            xn: true,
            am: false,
            degree: nd,
            ..IsdParams::default()
        };
        IsdSession::new(&sig, &Selection::default(), &ip, &sa_dsp::no_progress).unwrap()
    }

    /// The last AM warm-up Step of QAM in X^N mode is no converged blind stage: below
    /// `10·log10(order) + 6` dB the switch to DD waits for a Step of the X^N criterion itself.
    #[test]
    fn warm_up_end_does_not_switch_to_dd() {
        let mut s = qam_session_snr(ConstellationKind::Qam16, 4, 0.0, 0.0, SNR_16DB);
        assert_eq!(s.warmup, QAM_XN_WARMUP_STEPS);
        for _ in 0..QAM_XN_WARMUP_STEPS {
            let st = s.step_inner(&sa_dsp::no_progress).unwrap().step;
            s.history.push(st);
            assert!(
                st.mer_db >= s.dd_switch_db() && st.mer_db < s.reliable_db(),
                "{st:?}"
            );
            assert!(!s.dd, "{st:?}");
        }
        assert_eq!(s.warmup, 0);
    }

    /// Full-band S/N of [`qam_session_snr`] for a QAM-16 MER of ≈ 16 dB, between the DD
    /// switch (13.5 dB) and `10·log10(16) + 6` = 18 dB.
    const SNR_16DB: f64 = 6.0;

    /// A Step that lowers the MER at or above the threshold ends the blind stage (as Auto's
    /// stop rule would), and DD starts from the best taps, not from the worse current ones.
    #[test]
    fn dd_switch_on_a_down_step_starts_from_the_best_taps() {
        let mut s = qam_session_snr(ConstellationKind::Qam16, 4, 0.0, 0.0, SNR_16DB);
        s.set_mode(true, false, 4, false);
        for _ in 0..3 {
            s.step();
        }
        assert!(!s.dd);
        let (best_w, best) = s.best.clone();
        let thr = s.dd_switch_db();
        assert!(
            best >= thr + 1.0 && best < s.reliable_db(),
            "best {best:.2}, threshold {thr:.2}"
        );
        // Worse taps, still above the threshold.
        let wn = best_w.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        let (mut w, mut mer) = (best_w.clone(), best);
        for k in 1..100 {
            w = best_w
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let d = C64::new((i * 7 % 5) as f64 - 2.0, (i * 3 % 4) as f64 - 1.5);
                    v + d * (0.002 * k as f64 * wn)
                })
                .collect();
            mer = s.track(&normalized(&s.outputs(&w))).1;
            if mer < best - 0.4 {
                break;
            }
        }
        assert!(
            mer >= thr && mer < best - 0.4,
            "perturbed {mer:.2}, best {best:.2}"
        );
        s.w = w;
        s.p.improved = true;
        // No real blind progress within the Step: its MER stays the perturbed one.
        s.mu = 1e-12;
        s.mu_cap = 0.0;
        let st = s.step_inner(&sa_dsp::no_progress).unwrap().step;
        assert!(s.dd, "{st:?}");
        assert_eq!(s.w, best_w);
        assert!(st.mer_db >= best - 0.05, "{st:?}, best {best:.2}");
    }

    /// MER (dB) of `y` decided at the best fixed rotation (1° grid).
    fn fixed_phase_mer(s: &IsdSession, y: &[C64]) -> f64 {
        (0..90)
            .map(|deg| {
                let r = C64::from_polar(1.0, -f64::from(deg).to_radians());
                let (mut e2, mut r2) = (0.0, 0.0);
                for v in y {
                    let z = v * r;
                    let a = s.point_of(z);
                    e2 += (z - a).norm_sqr();
                    r2 += a.norm_sqr();
                }
                10.0 * (r2 / e2).log10()
            })
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// The MER of the session (before, and of every Step) on a clean QAM-32 is the MER of the
    /// constellation: the PLL starts from the periodogram peak of `y⁴`. With the lag-1
    /// frequency estimate on QAM-32's weak X⁴ line it started 0.145 rad/symbol off, never
    /// locked and every MER read ≈ 15 dB (42.7 dB at a fixed phase).
    #[test]
    fn qam32_session_mer_is_the_constellation_mer() {
        for nd in [4, 32] {
            let s = clean_qam(ConstellationKind::Qam32, nd);
            let y = normalized(&s.outputs(&s.w));
            let fixed = fixed_phase_mer(&s, &y);
            let (_, mer, om) = s.track_full(&y);
            assert!(fixed > 35.0, "fixed-phase MER {fixed:.1} dB");
            assert!(
                (s.mer_before() - fixed).abs() < 1.5 && (mer - fixed).abs() < 1.5,
                "N = {nd}: MER before {:.1}, track {mer:.1}, fixed phase {fixed:.1} dB",
                s.mer_before()
            );
            assert!(om.abs() < 1e-3, "residual {om} rad/symbol");
        }
    }

    /// Reference phases `φ_k` (rad, unwrapped along k) of [`IsdSession::qam_reference`] on
    /// the session's initial outputs.
    fn reference_phases(s: &IsdSession) -> Vec<f64> {
        let y = normalized(&s.outputs(&s.w));
        let mut out: Vec<f64> = Vec::with_capacity(y.len());
        for r in s.qam_reference(&y) {
            let mut a = -r.arg();
            if let Some(p) = out.last() {
                a += TAU * ((p - a) / TAU).round();
            }
            out.push(a);
        }
        out
    }

    /// Spread (degrees) of `φ_k` around its least-squares line, modulo π/2 (QAM's symmetry).
    fn detrended_spread_deg(ph: &[f64]) -> f64 {
        let n = ph.len() as f64;
        let km = (n - 1.0) / 2.0;
        let pm = ph.iter().sum::<f64>() / n;
        let (sxy, sxx) = ph.iter().enumerate().fold((0.0, 0.0), |(a, b), (k, p)| {
            let dk = k as f64 - km;
            (a + dk * (p - pm), b + dk * dk)
        });
        let slope = sxy / sxx;
        let q = std::f64::consts::FRAC_PI_2;
        let ss = ph
            .iter()
            .enumerate()
            .map(|(k, p)| {
                let e = p - pm - slope * (k as f64 - km);
                (e - q * (e / q).round()).powi(2)
            })
            .sum::<f64>();
        (ss / n).sqrt().to_degrees()
    }

    /// The X^N phase reference of QAM never jumps by 2π/N (a rotation the candidates, chosen
    /// once for the span, cannot undo for N ≥ 8). Three ways the wrapped reference
    /// `(arg m − arg E[aᴺ])/N` jumped: a negative E[aᴺ] put arg m on the ±π cut (QAM-16 at
    /// N = 12, no offset: spread 14.6° instead of 0.06°); a residual carrier (1 Hz at 4800 Bd)
    /// crosses the cut every ≈ 400 symbols at N = 12; a static phase of π/N straddles it.
    #[test]
    fn qam_reference_has_no_jumps() {
        for (kind, nd, max_sd) in [
            (ConstellationKind::Qam16, 12, 0.5),
            (ConstellationKind::Qam16, 20, 0.5),
            (ConstellationKind::Qam32, 12, 1.5),
            (ConstellationKind::Qam32, 16, 1.5),
            (ConstellationKind::Qam32, 28, 1.5),
        ] {
            let sd = detrended_spread_deg(&reference_phases(&clean_qam(kind, nd)));
            assert!(sd < max_sd, "{kind:?} N = {nd}: spread {sd:.2}°");
            let sd = detrended_spread_deg(&reference_phases(&qam_session(kind, nd, 1.0, 0.0)));
            assert!(sd < max_sd, "{kind:?} N = {nd}, 1 Hz off: spread {sd:.2}°");
            // Rotate the record so that the line's phase N·φ sits on ±π.
            let ph = reference_phases(&clean_qam(kind, nd));
            let phi = ph[ph.len() / 2];
            let rot = std::f64::consts::PI / f64::from(nd) - phi;
            let s = qam_session(kind, nd, 0.0, rot);
            let ph = reference_phases(&s);
            let at = f64::from(nd) * ph[ph.len() / 2];
            assert!(
                (at - TAU * (at / TAU).round()).abs() > 3.0,
                "{kind:?} N = {nd}: N·φ = {at:.2} is not at the cut"
            );
            let sd = detrended_spread_deg(&ph);
            assert!(sd < max_sd, "{kind:?} N = {nd}, phase π/N: spread {sd:.2}°");
        }
    }

    /// P-56: line shares of QAM-32 and the hint on the degrees with almost no line.
    #[test]
    fn xn_degree_hint_on_weak_lines() {
        let q32 = Constellation::new(ConstellationKind::Qam32, 4);
        for (n, share) in [
            (4, 0.0125),
            (8, 0.0272),
            (12, 0.1636),
            (16, 0.1683),
            (20, 0.0137),
            (24, 0.2117),
            (28, 0.1687),
            (32, 0.0002),
        ] {
            let s = xn_line_share(&q32, n);
            assert!((s - share).abs() < 1e-4, "N = {n}: share {s}");
        }
        assert_eq!(xn_line_share(&q32, 6), 0.0);
        assert_eq!(
            xn_degree_hint(ConstellationKind::Qam32, 4, 32).as_deref(),
            Some("X^32 has almost no line for QAM-32: use 12 or 16")
        );
        for n in [4, 8, 20, 6, 1] {
            let h = xn_degree_hint(ConstellationKind::Qam32, 4, n).unwrap_or_default();
            assert!(
                h.starts_with(&format!("X^{n} has almost no line")),
                "{n}: {h}"
            );
        }
        for n in [12, 16, 24, 28] {
            assert_eq!(xn_degree_hint(ConstellationKind::Qam32, 4, n), None, "{n}");
        }
        assert_eq!(xn_degree_hint(ConstellationKind::Psk, 8, 8), None);
        assert_eq!(xn_degree_hint(ConstellationKind::Psk, 8, 32), None);
        assert_eq!(xn_degree_hint(ConstellationKind::Pi4Dqpsk, 8, 5), None);
        let q16 = Constellation::new(ConstellationKind::Qam16, 4);
        assert_eq!(xn_suggested_degrees(&q16), vec![12, 16]);
        assert_eq!(xn_suggested_degrees(&q32), vec![12, 16]);
        for n in [4, 8, 12, 16, 20, 24, 28, 32] {
            assert_eq!(xn_degree_hint(ConstellationKind::Qam16, 4, n), None, "{n}");
        }
        let q64 = Constellation::new(ConstellationKind::Qam64, 4);
        let s64 = xn_suggested_degrees(&q64);
        assert!(!s64.is_empty() && s64.iter().all(|&n| n <= 16), "{s64:?}");
        // The session follows its criteria.
        let mut s = clean_qam(ConstellationKind::Qam32, 32);
        assert!(s.degree_hint().is_some());
        s.set_mode(true, false, 32, true);
        assert!(s.degree_hint().is_none());
    }

    /// [`line_rotation`] finds a weak rotating line (1 % of the power) in 4096 samples of
    /// unit-power noise within 5e-4 rad/sample (≈ 3σ), also near ±π.
    #[test]
    fn line_rotation_of_a_weak_line() {
        let noise = sa_gen::white_noise(4096, 1.0, true, 5);
        let Samples::Complex(nz) = noise else {
            unreachable!()
        };
        let p = nz.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / 4096.0;
        for om in [0.0, 0.0123, -0.7, 3.1] {
            let u: Vec<C64> = nz
                .iter()
                .enumerate()
                .map(|(k, v)| {
                    C64::new(f64::from(v.re), f64::from(v.im)) / p.sqrt()
                        + C64::from_polar(0.1, om * k as f64 + 0.3)
                })
                .collect();
            let e = line_rotation(&u);
            assert!((e - om).abs() < 5e-4, "{om}: {e}");
        }
    }
}
