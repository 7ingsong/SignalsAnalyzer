//! Shared code of the tester's O-33 / O-36 / O-42 Sync-to-pilot and Auto goldens
//! (`o33t_sync_auto.rs`, fast; `slow_o33t_grid.rs`, release): the HF-modem-like OFDM of sa-gen
//! (Fd = SR = 9600 Hz, LU 256 / LG 64, K = 1/4, Shift 37.5 Hz, Br 30 Bd, 73 QPSK channels on
//! bins 9…81) in four pilot layouts, with a known offset, and the guarded workflow as
//! REQUIREMENTS O-33 describes it for the Channels tab and `sa ofdm channels`:
//!
//! * the reference is ADP's offset (bound `alias_bound(ADP's k = 2 unc, spacing)`) or a typed
//!   shift (± 5 % of the spacing);
//! * Auto from a shift beyond the bound first analyses the channels again at the reference's
//!   shift (ADP's: offset, LS, fractional LU, known rotation; rotation 0), then corrects once;
//!   with pilots / service symbols `auto_correct_near(reference)`, without them `blind_correct`;
//!   a result beyond the bound is refused (the shift stays);
//! * Sync to pilot of bin b: `sync_source(b)` — Pilot → `sync_to_pilot_near(b, ref)` guarded;
//!   NearestPilot → the pilot's, guarded; Blind → `blind_sync_channel(b)` guarded; Tone →
//!   `sync_to_tone(b)` not guarded.

#![allow(dead_code)]

use sa_analysis::ofdm::channels::{SyncSource, alias_bound};
use sa_analysis::ofdm::{
    self, ChannelAnalysis, ChannelParams, OfdmAdpParams, OfdmAdpResult, Prepared, analyze_channels,
    ofdm_adp,
};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmParams, add_awgn};

/// True offset of every generated record, Hz.
pub const TRUE_OFFSET: f64 = 0.8;
/// Bin spacing, Hz.
pub const SPACING: f64 = 37.5;
/// Symbol rate, Bd.
pub const BR: f64 = 30.0;
/// Channel bins of the generator.
pub const FIRST_BIN: i64 = 9;
pub const LAST_BIN: i64 = 81;

/// Pilot layout of the record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// As the modem: a fixed pilot on bin 81, scattered pilots on the other odd bins (cycle 3).
    Hf,
    /// The fixed pilot on bin 81 only, no scattered pilots.
    FixedOnly,
    /// Two fixed pilots (bins 9 and 81) and the scattered pilots on the odd bins between.
    TwoPilots,
    /// No pilots at all: Auto (blind) / Sync blind (O-42).
    Blind,
}

impl Layout {
    pub const ALL: [Layout; 4] = [
        Layout::Hf,
        Layout::FixedOnly,
        Layout::TwoPilots,
        Layout::Blind,
    ];

    /// Expected fixed-pilot bins.
    pub fn pilot_bins(self) -> Vec<i64> {
        match self {
            Layout::Hf | Layout::FixedOnly => vec![81],
            Layout::TwoPilots => vec![9, 81],
            Layout::Blind => vec![],
        }
    }
}

/// One generated record.
#[derive(Debug, Clone, Copy)]
pub struct Spec {
    pub layout: Layout,
    pub snr: f64,
    pub secs: f64,
    pub seed: u64,
}

impl Spec {
    pub fn new(layout: Layout, snr: f64) -> Spec {
        Spec {
            layout,
            snr,
            secs: 12.0,
            seed: 5,
        }
    }

    pub fn params(&self) -> OfdmParams {
        let mut p = OfdmParams::hf_modem_like(9600.0).with_duration(self.secs);
        p.burst = None;
        p.offset_hz = TRUE_OFFSET;
        p.amp = 0.2;
        p.seed = self.seed;
        match self.layout {
            Layout::Hf => {}
            Layout::FixedOnly => p.scattered.clear(),
            Layout::TwoPilots => {
                p.pilots = vec![0, 72];
                p.scattered = (2..72).step_by(2).collect();
            }
            Layout::Blind => {
                p.pilots.clear();
                p.scattered.clear();
            }
        }
        p
    }

    /// The samples, with an optional tone `(Hz, amplitude)` added before the noise.
    pub fn samples(&self, tone: Option<(f64, f64)>) -> Samples {
        let mut x = sa_gen::ofdm(&self.params());
        if let Some((f, amp)) = tone {
            let Samples::Real(v) = &mut x else {
                panic!("real output expected")
            };
            let v = std::sync::Arc::make_mut(v);
            for (n, y) in v.iter_mut().enumerate() {
                *y += (amp * (std::f64::consts::TAU * f * n as f64 / 9600.0).cos()) as f32;
            }
        }
        add_awgn(&x, self.snr, self.seed + 100)
    }

    pub fn prepared(&self, tone: Option<(f64, f64)>) -> Prepared {
        self.prepared_sel(tone, &Selection::default())
    }

    pub fn prepared_sel(&self, tone: Option<(f64, f64)>, sel: &Selection) -> Prepared {
        let s = Signal::new(self.samples(tone), 9600.0, "o33t");
        ofdm::prepare(&s, sel, &no_progress).unwrap()
    }
}

/// A prepared record with its ADP result.
pub struct Rec {
    pub pr: Prepared,
    pub adp: OfdmAdpResult,
}

impl Rec {
    pub fn new(spec: &Spec) -> Rec {
        Rec::from_prepared(spec.prepared(None))
    }

    pub fn from_prepared(pr: Prepared) -> Rec {
        let adp = ofdm_adp(
            &pr.z,
            pr.sr,
            pr.real,
            &OfdmAdpParams::new(256, 64),
            &no_progress,
        )
        .expect("ADP");
        Rec { pr, adp }
    }

    /// ADP's reference.
    pub fn adp_ref(&self) -> Ref {
        Ref {
            hz: self.adp.offset_hz,
            bound: alias_bound(self.adp.offset_unc_hz, SPACING),
            typed: false,
        }
    }

    /// The channels at ADP's parameters.
    pub fn at_adp(&self) -> ChannelAnalysis {
        let cp = ChannelParams::from_adp(&self.adp, self.pr.band);
        self.analyse(&cp)
    }

    /// The channels at ADP's grid (LS, timing, fractional LU) and virtual shift `offset`
    /// (rotation 0; the known symbol rotation only at ADP's own offset, as the CLI).
    pub fn at(&self, offset: f64) -> ChannelAnalysis {
        let mut cp = ChannelParams::from_adp(&self.adp, self.pr.band);
        if offset != self.adp.offset_hz {
            cp.symbol_rotation = None;
        }
        cp.offset_hz = offset;
        self.analyse(&cp)
    }

    pub fn analyse(&self, cp: &ChannelParams) -> ChannelAnalysis {
        analyze_channels(&self.pr.z, self.pr.sr, self.pr.real, cp, &no_progress).unwrap()
    }

    /// Analyse again with the correction applied (offset, LS, rotation), as the GUI / CLI.
    pub fn apply(
        &self,
        a: &ChannelAnalysis,
        offset: f64,
        ls: f64,
        rotation: f64,
    ) -> ChannelAnalysis {
        let mut q = a.params;
        q.offset_hz = offset;
        q.ls = ls;
        q.rotation = rotation;
        self.analyse(&q)
    }
}

/// Reference of Sync / Auto (O-33).
#[derive(Debug, Clone, Copy)]
pub struct Ref {
    pub hz: f64,
    pub bound: f64,
    pub typed: bool,
}

impl Ref {
    /// A typed shift: ± 5 % of the spacing.
    pub fn typed(hz: f64) -> Ref {
        Ref {
            hz,
            bound: alias_bound(0.0, SPACING),
            typed: true,
        }
    }

    pub fn beyond(&self, offset: f64) -> bool {
        (offset - self.hz).abs() > self.bound
    }
}

/// Outcome of one guarded correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fix {
    /// Applied: the new shift.
    Applied(f64),
    /// Refused as an alias: the shift it would have given.
    Refused(f64),
    /// Nothing to correct from (no pilots; blind not coherent; bin not coherent).
    Nothing,
}

/// Result of the guarded Auto workflow.
pub struct AutoRun {
    pub fix: Fix,
    pub restarted: bool,
    /// The analysis after the workflow (re-analysed at the new shift when applied).
    pub a: ChannelAnalysis,
}

/// Auto is blind: no pilots and no service symbols (as the Channels tab).
pub fn auto_is_blind(a: &ChannelAnalysis) -> bool {
    a.pilots.is_empty() && a.service.is_none()
}

/// Auto from the analysis at shift `start` with reference `rf` (restart at the reference's
/// shift when `start` is beyond its bound).
pub fn guarded_auto(rec: &Rec, start: f64, rf: Ref) -> AutoRun {
    let a = rec.at(start);
    guarded_auto_from(rec, a, rf)
}

/// [`guarded_auto`] from an existing analysis.
pub fn guarded_auto_from(rec: &Rec, a: ChannelAnalysis, rf: Ref) -> AutoRun {
    let r = guarded_auto_once(rec, a, rf, false);
    // Blind Auto with no lock or a result beyond the bound, from a shift that is not the
    // reference's (its pull-in is narrower than the bound): once more from the reference
    // (the GUI's / CLI's rule).
    let refused = matches!(r.fix, Fix::Nothing | Fix::Refused(_));
    if refused && auto_is_blind(&r.a) && (r.a.params.offset_hz - rf.hz).abs() > 1e-9 {
        let mut again = guarded_auto_once(rec, r.a, rf, true);
        again.restarted = true;
        return again;
    }
    r
}

fn guarded_auto_once(rec: &Rec, a: ChannelAnalysis, rf: Ref, force: bool) -> AutoRun {
    let mut a = a;
    let mut restarted = false;
    if force || rf.beyond(a.params.offset_hz) {
        restarted = true;
        let mut q = a.params;
        q.offset_hz = rf.hz;
        q.ls = rec.adp.ls;
        q.lu_frac = Some(rec.adp.lu_frac);
        q.symbol_rotation = if rf.typed {
            a.params.symbol_rotation
        } else {
            rec.adp.symbol_rotation
        };
        q.rotation = 0.0;
        a = rec.analyse(&q);
    }
    let s = if auto_is_blind(&a) {
        a.blind_correct().map(|b| b.sync)
    } else {
        a.auto_correct_near(Some(rf.hz))
    };
    let Some(s) = s else {
        return AutoRun {
            fix: Fix::Nothing,
            restarted,
            a,
        };
    };
    if rf.beyond(s.offset_hz) {
        return AutoRun {
            fix: Fix::Refused(s.offset_hz),
            restarted,
            a,
        };
    }
    let b = rec.apply(&a, s.offset_hz, s.ls, s.rotation);
    AutoRun {
        fix: Fix::Applied(s.offset_hz),
        restarted,
        a: b,
    }
}

/// Sync to pilot of bin `b` on analysis `a` (guarded except for an off-grid tone); returns
/// the source and the outcome (not re-analysed).
pub fn guarded_sync(a: &ChannelAnalysis, b: i64, rf: Option<Ref>) -> (SyncSource, Fix) {
    let src = a.sync_source(b);
    let reference = rf.map(|r| r.hz);
    let (s, guarded) = match src {
        SyncSource::Blind => (a.blind_sync_channel(b).map(|s| s.sync), true),
        SyncSource::NearestPilot { pilot } => (a.sync_to_pilot_near(pilot, reference), true),
        SyncSource::Tone(x) => (a.sync_to_tone(x), false),
        SyncSource::Pilot(x) => (a.sync_to_pilot_near(x, reference), true),
    };
    let fix = match s {
        None => Fix::Nothing,
        Some(s) if guarded && rf.is_some_and(|r| r.beyond(s.offset_hz)) => {
            Fix::Refused(s.offset_hz)
        }
        Some(s) => Fix::Applied(s.offset_hz),
    };
    (src, fix)
}

/// The analysis's channel set is the generator's: bins 9…81 and the layout's fixed pilots.
pub fn assert_layout(a: &ChannelAnalysis, layout: Layout, what: &str) {
    let want: Vec<i64> = (FIRST_BIN..=LAST_BIN).collect();
    assert_eq!(
        a.channel_bins,
        want,
        "{what}: channel set changed ({} channels)",
        a.channel_bins.len()
    );
    let pilots: Vec<i64> = a.pilots.iter().map(|p| p.bin).collect();
    assert_eq!(pilots, layout.pilot_bins(), "{what}: pilots");
}

/// Offsets `TRUE_OFFSET + d` for d = −30…+30 Hz in 1.25 Hz steps (49 values).
pub fn full_grid() -> Vec<f64> {
    (-24..=24).map(|i| TRUE_OFFSET + 1.25 * i as f64).collect()
}

/// A reduced grid for the fast suite: the exact aliases (±7.5, ±15, ±30), the video's
/// distances, within-bound starts and a few in between.
pub fn reduced_grid() -> Vec<f64> {
    [
        -30.0, -15.0, -10.0, -7.5, -2.5, -1.25, 0.0, 1.25, 3.75, 7.5, 15.43, 22.89, 30.0,
    ]
    .iter()
    .map(|d| TRUE_OFFSET + d)
    .collect()
}

/// Tolerance of the final shift after Auto at `snr` dB.
pub fn auto_tol(layout: Layout, snr: f64) -> f64 {
    let base = if snr >= 25.0 {
        0.05
    } else if snr >= 15.0 {
        0.08
    } else {
        0.15
    };
    if layout == Layout::Blind {
        base * 1.5
    } else {
        base
    }
}
