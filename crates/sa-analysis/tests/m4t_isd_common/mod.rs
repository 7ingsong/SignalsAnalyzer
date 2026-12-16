//! Shared helpers of the M4 ISD corrector tester files (`m4t_isd.rs`, fast, and
//! `slow_m4t_isd.rs`, the release-only channel sweeps and the full mode matrix): the
//! generated channel signals, MER before / after and one corrector run.

#![allow(dead_code)]

use crate::m4t_common::*;
use sa_analysis::isd::{IsdParams, IsdSession, OUTPUT_SPS};
use sa_analysis::phaseplane::{ConstellationKind, DemodParams};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;

pub const BR: f64 = 1200.0;
pub const FC: f64 = 1800.0;

#[derive(Debug, Clone, Copy)]
pub struct Mode {
    pub am: bool,
    pub xn: bool,
    pub improved: bool,
}

pub fn degree(m: Modu) -> u32 {
    if m.kind == ConstellationKind::Psk {
        m.n
    } else {
        4
    }
}

pub fn build(m: Modu, channel: &[(f64, f64, f64)], snr_full: f64, seed: u64) -> Signal {
    let mut sp = Spec::new(m, None, seed);
    sp.nsym = 18_000;
    sp.extra.channel = channel
        .iter()
        .map(|&(d, db, ph)| {
            let a = 10f64.powf(db / 20.0);
            (d, (a * ph.cos(), a * ph.sin()))
        })
        .collect();
    let (s, _) = sp.build();
    Signal::new(
        sa_gen::add_awgn(&s.samples, snr_full, seed + 3),
        sp.sr,
        "isd",
    )
}

pub fn mer_plain(s: &Signal, m: Modu) -> f64 {
    demod(s, &m.dp(FC, BR)).stats.mer_db
}

pub fn mer_output(y: sa_core::Samples, sr: f64, df: f64, m: Modu) -> f64 {
    // P-33: 8 × the symbol rate the clock loop measured (the generated BR within 0.1 ‰); the
    // document's own Br is its rate / 8.
    assert!((sr / (OUTPUT_SPS * BR) - 1.0).abs() < 1e-4, "rate {sr}");
    let s = Signal::new(y, sr, "eq");
    let dp = DemodParams {
        carrier: df,
        rrc: None,
        clock_recovery: false,
        ..m.dp(df, sr / OUTPUT_SPS)
    };
    demod(&s, &dp).stats.mer_db
}

pub struct Outcome {
    pub before: f64,
    pub session_before: f64,
    pub after_session: f64,
    pub after_doc: f64,
    pub steps: usize,
    pub secs: f64,
}

pub fn correct(s: &Signal, m: Modu, mode: Mode, max_steps: usize) -> Outcome {
    let ip = IsdParams {
        carrier: FC,
        br: BR,
        am: mode.am,
        xn: mode.xn,
        degree: degree(m),
        improved: mode.improved,
        kind: m.kind,
        n_ary: m.n,
        ..IsdParams::default()
    };
    let before = mer_plain(s, m);
    let ((ses, steps), secs) = timed(|| {
        let mut ses = IsdSession::new(s, &Selection::default(), &ip, &no_progress).unwrap();
        ses.auto(max_steps, &no_progress).unwrap();
        let n = ses.history().len();
        (ses, n)
    });
    let after_session = ses.history().last().map_or(f64::NAN, |h| h.mer_db);
    let (y, sr, df) = ses.output(&no_progress).unwrap();
    Outcome {
        before,
        session_before: ses.mer_before(),
        after_session,
        after_doc: mer_output(y, sr, df, m),
        steps,
        secs,
    }
}

pub const AM_IMPROVED: Mode = Mode {
    am: true,
    xn: false,
    improved: true,
};

/// Channels: (delay in symbols, level dB, phase rad) per path; the first is the direct path.
pub type Channel = Vec<(f64, f64, f64)>;

pub fn channels() -> Vec<(String, Channel)> {
    let mut v = Vec::new();
    for &(d, db, ph) in &[
        (0.5, -12.0, 0.0),
        (0.5, -6.0, 1.2),
        (0.5, -3.0, 2.5),
        (1.0, -12.0, 2.5),
        (1.0, -6.0, 0.0),
        (1.0, -3.0, 1.2),
        (2.0, -12.0, 1.2),
        (2.0, -6.0, 2.5),
        (2.0, -3.0, 0.0),
        (3.0, -12.0, 0.0),
        (3.0, -6.0, 1.2),
        (3.0, -3.0, 2.5),
    ] {
        v.push((
            format!("2-path d {d} {db} dB φ {ph}"),
            vec![(0.0, 0.0, 0.0), (d, db, ph)],
        ));
    }
    v.push((
        "3-path (1, −8 dB) (2, −14 dB)".into(),
        vec![(0.0, 0.0, 0.0), (1.0, -8.0, 0.7), (2.0, -14.0, 3.0)],
    ));
    v.push((
        "3-path (0.5, −6 dB) (1.5, −10 dB)".into(),
        vec![(0.0, 0.0, 0.0), (0.5, -6.0, -1.0), (1.5, -10.0, 2.0)],
    ));
    v.push((
        "4-path (1, −6) (2, −10) (3, −14)".into(),
        vec![
            (0.0, 0.0, 0.0),
            (1.0, -6.0, 0.5),
            (2.0, -10.0, -2.0),
            (3.0, -14.0, 1.0),
        ],
    ));
    v.push((
        "4-path (0.5, −9) (1.5, −12) (2.5, −15)".into(),
        vec![
            (0.0, 0.0, 0.0),
            (0.5, -9.0, 2.2),
            (1.5, -12.0, -0.6),
            (2.5, -15.0, 1.4),
        ],
    ));
    v
}
