//! P-31 / P-32: the ISD corrector's switch to decision-directed LMS (improved algorithm) uses
//! the PhasePlane equalizer's threshold (`phaseplane::equalizer::dd_switch_db`, QAM-32
//! 16.5 dB) once the blind stage has converged, instead of `10·log10(order) + 6` alone
//! (QAM-32 21 dB, never reached by an HF QAM-32 record at ≈ 19 dB). Generated signals at
//! 1200 Bd through 2-path channels (m4t ISD helpers); the "0.11.0" MERs are the corrector's
//! with the old threshold on the same signals.
//!
//! `build`'s S/N is full-band (real signal, 8000 Hz): Es/N0 = S/N + 10·log10(8000 / 2400)
//! ≈ S/N + 5.2 dB, so `snr_full` 18 is Es/N0 ≈ 23 dB, 15 ≈ 20 dB and 12 ≈ 17 dB.

mod m4t_common;
mod m4t_isd_common;
use m4t_common::*;
use m4t_isd_common::*;
use rayon::prelude::*;
use sa_analysis::isd::{IsdParams, IsdSession, QAM_XN_WARMUP_STEPS};
use sa_analysis::phaseplane::{self, ConstellationKind};
use sa_core::Selection;
use sa_dsp::no_progress;

const QAM32: Modu = Modu {
    kind: ConstellationKind::Qam32,
    n: 32,
};

const XN_IMPROVED: Mode = Mode {
    am: false,
    xn: true,
    improved: true,
};

/// Echo of −6 dB two symbols late.
fn echo_2() -> Channel {
    vec![(0.0, 0.0, 0.0), (2.0, -6.0, 2.5)]
}

/// The shared threshold: the equalizer's, QAM-32 16.5 dB (the old rule: 21 dB).
#[test]
fn qam32_threshold_is_the_equalizer_s() {
    let c = QAM32.constellation();
    let thr = phaseplane::equalizer::dd_switch_db(&c);
    assert!((thr - 16.53).abs() < 0.05, "{thr}");
    let eq = phaseplane::Equalizer::new(11, 0.02, &c);
    assert_eq!(eq.switch_db(), thr);
    let s = build(QAM32, &echo_2(), 18.0, 7);
    let ip = IsdParams {
        carrier: FC,
        br: BR,
        kind: QAM32.kind,
        n_ary: QAM32.n,
        ..IsdParams::default()
    };
    let ses = IsdSession::new(&s, &Selection::default(), &ip, &no_progress).unwrap();
    assert_eq!(ses.dd_switch_db(), thr);
}

/// QAM-32 at Es/N0 23 dB (`snr_full` 18) through the echo, X^N + improved: the blind stage
/// converges at ≈ 18.7 dB, below the old 21 dB. It now switches to DD there and gains
/// ≈ 0.5 dB (0.11.0: 18.68 dB in the session, 18.65 dB in the output document; measured now
/// 19.18 / 19.15); at least 0.2 dB is asserted.
#[test]
fn qam32_at_19_db_reaches_dd() {
    let s = build(QAM32, &echo_2(), 18.0, 7);
    let ip = IsdParams {
        carrier: FC,
        br: BR,
        am: false,
        xn: true,
        degree: 4,
        kind: QAM32.kind,
        n_ary: QAM32.n,
        ..IsdParams::default()
    };
    let mut ses = IsdSession::new(&s, &Selection::default(), &ip, &no_progress).unwrap();
    ses.auto(40, &no_progress).unwrap();
    let h = ses.history();
    // DD is reached: the last Step is decision-directed. The first DD Step after the AM
    // warm-up (whose last Step is also flagged DD in the history, for the display) is where
    // it switched.
    assert!(h.last().is_some_and(|st| st.dd), "DD not reached: {h:?}");
    let first_dd = (QAM_XN_WARMUP_STEPS..h.len())
        .find(|&i| h[i].dd)
        .expect("no DD step after the warm-up");
    let at_switch = h[first_dd - 1].mer_db.max(h[first_dd].mer_db);
    assert!(
        (16.5..21.0).contains(&at_switch),
        "switched at {at_switch:.2} dB: {h:?}"
    );
    let last = h.last().unwrap().mer_db;
    assert!(
        last >= 18.68 + 0.3,
        "session MER {last:.2} dB (0.11.0: 18.68)"
    );
    let o = correct(&s, QAM32, XN_IMPROVED, 40);
    assert!(
        o.after_doc >= 18.65 + 0.2,
        "output MER {:.2} dB (0.11.0: 18.65)",
        o.after_doc
    );
}

/// PSK and QAM-16 keep their MER (within 0.1 dB of 0.11.0's: measured −0.03…+0.11, the
/// margin covers floating-point differences between platforms), AM + improved. PSK-8 at
/// Es/N0 17 dB (`snr_full` 12) is the case a switch before the blind stage converged made worse (13.95 dB
/// in the blind stage, DD-LMS stalled at 14.04 dB against the blind 14.58).
#[test]
fn psk_and_qam16_keep_their_mer() {
    let cases = [
        (Modu::PSK8, 12.0, 14.58),
        (Modu::BPSK, 15.0, 16.93),
        (Modu::QPSK, 15.0, 17.00),
        (Modu::QAM16, 15.0, 16.88),
    ];
    let bad: Vec<String> = cases
        .par_iter()
        .filter_map(|&(m, snr, old)| {
            let s = build(m, &echo_2(), snr, 7);
            let o = correct(&s, m, AM_IMPROVED, 40);
            (o.after_session < old - 0.1).then(|| {
                format!(
                    "{} at {snr} dB: {:.2} dB (0.11.0: {old:.2})",
                    m.name(),
                    o.after_session
                )
            })
        })
        .collect();
    assert!(bad.is_empty(), "{bad:#?}");
}
