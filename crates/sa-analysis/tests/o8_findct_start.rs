//! O-8: Find CT from the Survey start (`CtParams::start` ≠ 0) takes its LU candidates (the
//! ACF) from that start, so a non-OFDM preamble before it does not hide the CP; ADP from the
//! same start measures the OFDM after it.

use sa_analysis::ofdm::{self, CtParams, OfdmAdpParams};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;

const SR: f64 = 6400.0;
/// Length of the preamble, samples (20 s).
const PRE: usize = 20 * 6400;

/// 20 s of a four-tone preamble (not removed as a single CW carrier), then 0.8 s of the
/// `test2` OFDM (LU 80 / LG 16, Br 66.667 Bd) at 6400 Hz: one search window after the start,
/// so only its own ACF can give the LU (the whole fragment's ACF is the preamble's).
fn multitone_then_ofdm() -> Signal {
    let tones = sa_gen::multitone(
        SR,
        PRE,
        &[
            (610.0, 0.3, 0.0),
            (1130.0, 0.3, 1.0),
            (1720.0, 0.3, 2.0),
            (2290.0, 0.3, 0.5),
        ],
    );
    let ofdm = sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(0.8));
    let (Samples::Real(a), Samples::Real(b)) = (tones, ofdm) else {
        panic!("real signals expected");
    };
    let v: Vec<f32> = a.iter().chain(b.iter()).copied().collect();
    Signal::new(Samples::Real(v.into()), SR, "o8")
}

#[test]
fn find_ct_and_adp_from_the_survey_start() {
    let s = multitone_then_ofdm();
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap();
    let start = PRE;
    let p = CtParams {
        start,
        max_br: 70.0,
        ..CtParams::default()
    };
    let r = ofdm::find_ct(&pr.z, pr.sr, &p, &no_progress).unwrap();
    let c = r.candidates.first().expect("a candidate");
    assert_eq!((c.lu, c.lg, c.ls), (80, 16, 96), "{:?}", r.candidates);
    // ADP from the same start (as the window passes it): timing in the OFDM, Br of test2.
    let mut q = OfdmAdpParams::new(c.lu, c.lg);
    q.ls = Some(c.ls_frac);
    q.start = start;
    q.band = pr.band;
    let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &q, &no_progress).unwrap();
    assert!(
        a.timing >= start as f64,
        "timing {} before the start",
        a.timing
    );
    let br = SR / 96.0;
    assert!(
        (a.br - br).abs() < 1e-3 * br,
        "Br {} vs {br} (± {})",
        a.br,
        a.br_uncertainty
    );
    // Find CT at start 0 is unchanged by the start handling (the same result as before on a
    // pure OFDM signal).
    let t2 = Signal::new(
        sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(3.0)),
        SR,
        "t2",
    );
    let pr2 = ofdm::prepare(&t2, &Selection::default(), &no_progress).unwrap();
    let r0 = ofdm::find_ct(&pr2.z, pr2.sr, &CtParams::default(), &no_progress).unwrap();
    assert_eq!(r0.candidates.first().map(|c| (c.lu, c.lg)), Some((80, 16)));
}
