//! Tester, P-35 stage 1 / P-46 / P-47: golden tests of the PhasePlane adaptive equalizer on
//! sa-gen signals with known symbols through multipath channels applied here as an FIR on
//! the samples (independent of sa-gen's channel option and of the developer's
//! `h = [1, 0.4·e^{jπ/3}, 0.2]`):
//! * a minimum-phase channel `[1, 0.55∠−2.0, 0.25∠0.8]` (I/Q),
//! * a non-minimum-phase one, the echo twice the main path: `[0.5, 1∠1.1]` (I/Q),
//! * a 2-symbol echo `[1, 0, −0.5]` and a 3-symbol echo `[1, 0, 0, 0.45]` (real records,
//!   real gains: the envelope sees them rotated by the carrier),
//!
//! with BPSK, QPSK, PSK-8, QAM-16, RRC 0.35 and rectangular pulses, 10…30 dB S/N
//! (sa-gen's full-band definition). Asserted: the carrier locks, the decisions match the
//! sent symbols (no error over the second half), at the same lag as without the equalizer
//! (the delay is compensated), the MER gain, LMS at the end, no reset, the residual ISI of
//! `h ⊛ w`, and on clean channels a loss below 0.5 dB with the same decisions.
//!
//! Measured (debug, 12 000 symbols, μ 0.02; see the per-case `min_gain`): MER after
//! 13.6…23.3 dB from 4.9…7.0 dB before, gains 8.1…16.3 dB, residual ISI −19.2…−34.8 dB.

mod pp46t_common;
use pp46t_common::*;
use sa_analysis::phaseplane::EqMode;
use sa_gen::{Constellation as G, Pulse};

fn minphase() -> Channel {
    vec![
        (0, cpx(1.0, 0.0)),
        (1, cpx(0.55, -2.0)),
        (2, cpx(0.25, 0.8)),
    ]
}

/// The echo (delay 1) is twice the first path: a zero outside the unit circle.
fn nonmin() -> Channel {
    vec![(0, cpx(0.5, 0.0)), (1, cpx(1.0, 1.1))]
}

fn echo3() -> Channel {
    vec![(0, cpx(1.0, 0.0)), (3, C::new(0.45, 0.0))]
}

fn echo2() -> Channel {
    vec![(0, cpx(1.0, 0.0)), (2, C::new(-0.5, 0.0))]
}

/// The zeros of the min-phase channel are inside the unit circle, the non-min-phase one's
/// outside (sanity of the test channels themselves).
#[test]
fn test_channels_have_the_intended_phase() {
    // Roots of h0 + h1 z^-1 + h2 z^-2 = 0 → h0 z² + h1 z + h2 = 0.
    let roots = |h: &[C]| -> Vec<f64> {
        match h.len() {
            2 => vec![(h[1] / h[0]).norm()],
            3 => {
                let (a, b, c) = (h[0], h[1], h[2]);
                let disc = (b * b - a * c * 4.0).sqrt();
                vec![
                    ((-b + disc) / (a * 2.0)).norm(),
                    ((-b - disc) / (a * 2.0)).norm(),
                ]
            }
            _ => unreachable!(),
        }
    };
    let h = envelope(&minphase(), FC_IQ);
    assert!(roots(&h).iter().all(|r| *r < 1.0), "{:?}", roots(&h));
    let h = envelope(&nonmin(), FC_IQ);
    assert!(roots(&h).iter().all(|r| *r > 1.0), "{:?}", roots(&h));
}

struct Case {
    name: &'static str,
    g: G,
    pulse: Pulse,
    iq: bool,
    ch: Channel,
    snr: f64,
    taps: u32,
    /// Smallest accepted MER gain (dB): measured value − ≈ 1.5 dB.
    min_gain: f64,
    /// Largest accepted residual ISI of `h ⊛ w` (dB).
    max_isi: f64,
    /// The main path is the first one (the symbols keep the clean channel's lag).
    first_is_main: bool,
}

fn run_case(c: &Case) {
    let rec = record(c.g, c.pulse, c.iq, 12_000, &c.ch, Some(c.snr), 7);
    let clean = record(c.g, c.pulse, c.iq, 12_000, &Vec::new(), Some(c.snr), 7);
    let (kind, n) = kind_of(c.g);
    let rrc = matches!(c.pulse, Pulse::Rrc { .. }).then_some(0.35);
    let p = params(kind, n, rec.fc, rrc);
    let reference = demod(&clean.sig, &p);
    let off = demod(&rec.sig, &p);
    let on = demod(&rec.sig, &with_eq(p, c.taps, 0.02));
    let e = on.eq.as_ref().expect("equalizer report");
    let h = envelope(&c.ch, rec.fc);
    let isi = residual_isi_db(&h, &e.taps);
    let (lag_ref, ser_ref) = ser_second_half(&reference, &clean.sent);
    let (lag_off, _) = ser_second_half(&off, &rec.sent);
    let (lag_on, ser_on) = ser_second_half(&on, &rec.sent);
    let msg = format!(
        "{}: off MER {:.1} → on {:.1} dB (before {:.1}, after {:.1}, gain {:.1}), {:?} from \
         {:?}, resets {}, ISI {isi:.1} dB, lag ref/off/on {lag_ref}/{lag_off}/{lag_on}, \
         SER on {ser_on:.4}",
        c.name,
        off.stats.mer_db,
        on.stats.mer_db,
        e.mer_before_db,
        e.mer_after_db,
        e.gain_db(),
        e.mode,
        e.lms_from,
        e.resets
    );
    println!("{msg}");
    assert_eq!(ser_ref, 0.0, "the clean reference decodes: {msg}");
    assert!(on.stats.carrier_locked, "{msg}");
    assert_eq!(e.mode, EqMode::Lms, "{msg}");
    assert_eq!(e.resets, 0, "{msg}");
    assert!(e.gain_db() >= c.min_gain, "{msg}");
    assert!(
        on.stats.mer_db > off.stats.mer_db + c.min_gain - 1.0,
        "{msg}"
    );
    assert!((e.mer_after_db - on.stats.mer_db).abs() < 1.0, "{msg}");
    assert!((e.mer_before_db - off.stats.mer_db).abs() < 2.0, "{msg}");
    assert!(isi <= c.max_isi, "{msg}");
    assert_eq!(
        ser_on, 0.0,
        "every decision of the second half right: {msg}"
    );
    // Delay compensation: the equalized symbols sit where the unequalized ones do.
    assert_eq!(lag_on, lag_off, "{msg}");
    if c.first_is_main {
        assert_eq!(lag_on, lag_ref, "{msg}");
    }
    assert_eq!(on.symbols.len(), off.symbols.len(), "{msg}");
}

#[test]
fn psk_and_qam_through_multipath_rrc() {
    for c in [
        Case {
            name: "QPSK RRC I/Q min-phase 25 dB",
            g: G::Qpsk,
            pulse: Pulse::rrc(0.35),
            iq: true,
            ch: minphase(),
            snr: 25.0,
            taps: 11,
            min_gain: 12.0,
            max_isi: -18.0,
            first_is_main: true,
        },
        Case {
            name: "BPSK RRC real 2-symbol echo 20 dB",
            g: G::Bpsk,
            pulse: Pulse::rrc(0.35),
            iq: false,
            ch: echo2(),
            snr: 20.0,
            taps: 11,
            min_gain: 9.5,
            max_isi: -17.0,
            first_is_main: true,
        },
        Case {
            name: "PSK-8 RRC I/Q min-phase 30 dB",
            g: G::Psk8,
            pulse: Pulse::rrc(0.35),
            iq: true,
            ch: minphase(),
            snr: 30.0,
            taps: 15,
            min_gain: 11.0,
            max_isi: -21.0,
            first_is_main: true,
        },
        Case {
            name: "QAM-16 RRC I/Q min-phase 30 dB",
            g: G::Qam16,
            pulse: Pulse::rrc(0.35),
            iq: true,
            ch: minphase(),
            snr: 30.0,
            taps: 11,
            min_gain: 10.3,
            max_isi: -18.0,
            first_is_main: true,
        },
        Case {
            name: "QAM-16 RRC real 2-symbol echo 30 dB",
            g: G::Qam16,
            pulse: Pulse::rrc(0.35),
            iq: false,
            ch: echo2(),
            snr: 30.0,
            taps: 15,
            min_gain: 13.5,
            max_isi: -22.0,
            first_is_main: true,
        },
    ] {
        run_case(&c);
    }
}

#[test]
fn rect_pulses_and_long_echoes() {
    for c in [
        Case {
            name: "QPSK rect real 3-symbol echo 25 dB",
            g: G::Qpsk,
            pulse: Pulse::Rect,
            iq: false,
            ch: echo3(),
            snr: 25.0,
            taps: 21,
            min_gain: 8.0,
            max_isi: -23.0,
            first_is_main: true,
        },
        Case {
            name: "BPSK rect I/Q min-phase 15 dB",
            g: G::Bpsk,
            pulse: Pulse::Rect,
            iq: true,
            ch: minphase(),
            snr: 15.0,
            taps: 11,
            min_gain: 6.5,
            max_isi: -17.0,
            first_is_main: true,
        },
    ] {
        run_case(&c);
    }
}

/// The non-minimum-phase channel (echo stronger than the first path) needs the anticausal
/// half of the taps: 21 taps converge on it.
#[test]
fn non_minimum_phase_channel() {
    run_case(&Case {
        name: "QPSK RRC I/Q non-min-phase 25 dB",
        g: G::Qpsk,
        pulse: Pulse::rrc(0.35),
        iq: true,
        ch: nonmin(),
        snr: 25.0,
        taps: 21,
        min_gain: 14.5,
        max_isi: -28.0,
        first_is_main: false,
    });
}

/// S/N sweep 10…30 dB on QPSK through the min-phase channel: it locks and gains at every
/// level; the gain grows with the S/N until the 11 taps' truncation (≈ −20 dB ISI) limits it.
#[test]
fn snr_sweep_qpsk() {
    let mut gains = Vec::new();
    for (snr, min_gain) in [(10.0, 7.5), (15.0, 10.0), (20.0, 11.4), (30.0, 12.0)] {
        run_case(&Case {
            name: "QPSK RRC I/Q min-phase sweep",
            g: G::Qpsk,
            pulse: Pulse::rrc(0.35),
            iq: true,
            ch: minphase(),
            snr,
            taps: 11,
            min_gain,
            max_isi: -18.0,
            first_is_main: true,
        });
        let rec = record(
            G::Qpsk,
            Pulse::rrc(0.35),
            true,
            12_000,
            &minphase(),
            Some(snr),
            7,
        );
        let p = params(
            sa_analysis::phaseplane::ConstellationKind::Psk,
            4,
            FC_IQ,
            Some(0.35),
        );
        gains.push(demod(&rec.sig, &with_eq(p, 11, 0.02)).eq.unwrap().gain_db());
    }
    assert!(gains.windows(2).all(|w| w[1] > w[0] - 0.3), "{gains:?}");
}

/// More taps undo more of the min-phase channel once converged: on 40 000 symbols at 30 dB,
/// 21 taps reach a much lower residual ISI and a higher MER than 11 (measured: 11 taps
/// 20.1 dB / −20.3 dB ISI, 21 taps 26.7 dB / −33.3 dB). (31 and 63 taps converge more
/// slowly than "Taps/μ": 23.5 and 18.0 dB after 40 000 symbols, not asserted.)
#[test]
fn more_taps_reach_further() {
    let rec = record(
        G::Qpsk,
        Pulse::rrc(0.35),
        true,
        40_000,
        &minphase(),
        Some(30.0),
        9,
    );
    let p = params(
        sa_analysis::phaseplane::ConstellationKind::Psk,
        4,
        FC_IQ,
        Some(0.35),
    );
    let h = envelope(&minphase(), FC_IQ);
    let r11 = demod(&rec.sig, &with_eq(p, 11, 0.02));
    let r21 = demod(&rec.sig, &with_eq(p, 21, 0.02));
    let (e11, e21) = (r11.eq.clone().unwrap(), r21.eq.clone().unwrap());
    let (i11, i21) = (
        residual_isi_db(&h, &e11.taps),
        residual_isi_db(&h, &e21.taps),
    );
    println!(
        "11 taps: MER {:.1} ISI {i11:.1}; 21 taps: MER {:.1} ISI {i21:.1}",
        r11.stats.mer_db, r21.stats.mer_db
    );
    assert!(i21 < i11 - 8.0, "{i11} vs {i21}");
    assert!(r21.stats.mer_db > r11.stats.mer_db + 4.0);
    assert!(r21.stats.carrier_locked);
    assert_eq!(ser_second_half(&r21, &rec.sent).1, 0.0);
}

/// P-46: a clean channel loses less than 0.5 dB with the equalizer, for every constellation,
/// both pulses, real and I/Q; the decisions are the same symbols at the same place.
#[test]
fn clean_channel_loses_less_than_half_a_db_and_keeps_the_symbols() {
    for (g, pulse, iq, snr) in [
        (G::Bpsk, Pulse::rrc(0.35), false, 25.0),
        (G::Qpsk, Pulse::rrc(0.35), true, 25.0),
        (G::Psk8, Pulse::rrc(0.35), false, 30.0),
        (G::Qam16, Pulse::rrc(0.35), true, 30.0),
        (G::Qpsk, Pulse::Rect, false, 25.0),
        (G::Qam16, Pulse::Rect, true, 30.0),
        (G::Bpsk, Pulse::rrc(0.35), true, 10.0),
    ] {
        let rec = record(g, pulse, iq, 8000, &Vec::new(), Some(snr), 21);
        let (kind, n) = kind_of(g);
        let rrc = matches!(pulse, Pulse::Rrc { .. }).then_some(0.35);
        let p = params(kind, n, rec.fc, rrc);
        let off = demod(&rec.sig, &p);
        let on = demod(&rec.sig, &with_eq(p, 11, 0.02));
        let e = on.eq.as_ref().unwrap();
        let msg = format!(
            "{g:?} {pulse:?} iq {iq} {snr} dB: off {:.2} on {:.2} gain {:.2} {:?}",
            off.stats.mer_db,
            on.stats.mer_db,
            e.gain_db(),
            e.mode
        );
        println!("{msg}");
        assert!(on.stats.carrier_locked, "{msg}");
        assert!(on.stats.mer_db > off.stats.mer_db - 0.5, "{msg}");
        assert!(e.gain_db() > -0.5, "{msg}");
        assert_eq!(on.symbols.len(), off.symbols.len(), "{msg}");
        // The same decisions at the same place (up to a constant rotation of the ambiguity).
        let (lag_off, ser_off) = ser_second_half(&off, &rec.sent);
        let (lag_on, ser_on) = ser_second_half(&on, &rec.sent);
        assert_eq!(lag_on, lag_off, "{msg}");
        assert!(ser_on <= ser_off + 1e-3, "{msg}: SER {ser_off} → {ser_on}");
    }
}
