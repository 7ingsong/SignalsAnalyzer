//! Tester, P-13 / P-11: the PhasePlane window's `BR` field during a `Start` run follows the
//! clock's tracked BR (the integrator during the acquisition, then the running mean of the
//! strobe period): it settles and then holds still; after the run the field keeps the
//! tracked BR (`DemodStats::tracked_br`, the last track point), not the whole run's mean
//! strobe rate (`final_br`), which an entered BR 0.1 % off pulls away during the pull-in.

use super::*;
use crate::ui_kit::harness::Harness;
use sa_core::Samples;

const SR: f64 = 8000.0;
const BR: f64 = 2400.0;
const FC: f64 = 1800.0;

/// 8-PSK RRC 0.35 at exactly 2400 Bd, 1800 Hz, I/Q at 8 kHz, Es/N0 20 dB, `secs` long.
fn psk8(secs: f64) -> sa_core::Signal {
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Psk8,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: BR,
        len: (secs * SR) as usize,
        amp: 0.3,
        complex: true,
        seed: 131,
    });
    let y = sa_gen::add_awgn(&x, 20.0 - 10.0 * (SR / BR).log10(), 132);
    assert!(matches!(y, Samples::Complex(_)));
    sa_core::Signal::new(y, SR, "p13x")
}

fn win(br: f64, pll: PllSpeed) -> PhasePlaneWin {
    let mut sh = Shared::default();
    sh.set_br(br);
    sh.set_sc(FC);
    let mut w = PhasePlaneWin::new(
        41,
        DocId(1),
        "p13x".into(),
        Selection::default(),
        &SignalParams::default(),
        &sh,
        0.0,
    );
    w.single_run_defaults();
    w.params.n_ary = 8;
    w.params.pll = pll;
    w.sample_rate = SR;
    w
}

/// One frame; a requested demodulation runs at once as the app's job would (writing the
/// window's live snapshot, which the fields show while the job runs).
fn frame(h: &mut Harness, w: &mut PhasePlaneWin, s: &sa_core::Signal) -> bool {
    let mut acts = Vec::new();
    h.frame(Vec::new(), &mut |ui| {
        acts.extend(w.ui(ui, &SignalParams::default(), &[]));
    });
    let mut demod = false;
    for a in &acts {
        match a {
            PpAction::Demod => {
                demod = true;
                w.live = LiveTrack::default();
                let live = w.live.clone();
                let r = phaseplane::demodulate_tracked(
                    s,
                    &w.demod_sel(),
                    &w.params,
                    &sa_dsp::no_progress,
                    &mut |t| *live.lock().unwrap() = Some(t),
                )
                .unwrap();
                // While the job ran the fields showed its latest snapshot: the tracked BR of
                // the end of the record (the last chunk), already the running mean.
                let t = live.lock().unwrap().unwrap();
                if w.track_run {
                    assert_eq!(w.shown_carrier_br(), (t.carrier_hz, t.br));
                }
                w.set_result(r);
            }
            PpAction::Preview(_) => w.preview_failed(None),
            PpAction::Spectrum => w.sp_computing = false,
            _ => {}
        }
    }
    demod
}

/// Slow and Medium (equalizer off) on 14 s of 8-PSK entered 0.1 % off (2402.4 Bd): during
/// the playback the BR field moves from the entered value to the truth within the
/// acquisition + 2000 symbols (within 0.1 Bd), then from the acquisition + 8000 symbols on
/// stays within ±0.03 Bd of 2400; after the run the field is `tracked_br` (within 0.02 Bd of the truth),
/// and at Slow, whose 12 000-symbol pull-in outlasts the first quarter of the run (the
/// statistics, `final_br` among them, start there) and so moves the whole run's mean, it
/// is not `final_br`.
#[test]
fn br_field_settles_holds_still_and_keeps_the_tracked_br() {
    let s = psk8(14.0);
    let entered = BR * 1.001;
    let mut h = Harness::new();
    for pll in [PllSpeed::Slow, PllSpeed::Medium] {
        let mut w = win(entered, pll);
        assert!(frame(&mut h, &mut w, &s), "opening demodulates");
        assert_eq!(w.shown_carrier_br().1, entered, "no Start yet");
        w.press_start();
        assert!(w.playing && w.track_run);
        let n = w.result.as_ref().unwrap().symbols.len();
        // Acquisition: 16 design integral time constants (Slow 12 000, Medium 3 000).
        let acq = match pll {
            PllSpeed::Slow => 12_000,
            _ => 3_000,
        };
        // Settled: within 0.1 Bd of the truth from the acquisition + 2000 symbols (the
        // running mean still forgets the integrator it started from); still: from the
        // acquisition + 8000 symbols on within ±0.03 Bd of the truth.
        let (settle, still) = (acq + 2000, acq + 8000);
        let mut first = None;
        let mut dev_settle: f64 = 0.0;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for k in (64..n).step_by(64) {
            w.pos = k as f64;
            let br = w.shown_carrier_br().1;
            if k == 64 {
                first = Some(br);
            }
            if k >= settle {
                dev_settle = dev_settle.max((br - BR).abs());
            }
            if k >= still {
                lo = lo.min(br);
                hi = hi.max(br);
            }
        }
        let first = first.unwrap();
        println!(
            "{}: field at symbol 64 {first:.4}, |BR - truth| from {settle} on {dev_settle:.4}, \
             from {still} on {lo:.4}…{hi:.4} (p2p {:.4})",
            pll.name(),
            hi - lo
        );
        // At Slow the field starts at the integrator, near the entered value.
        if pll == PllSpeed::Slow {
            assert!((first - entered).abs() < 1.0, "Slow starts at {first}");
        }
        assert!(dev_settle <= 0.1, "{}: settled {dev_settle:.4}", pll.name());
        assert!(
            (lo - BR).abs() <= 0.03 && (hi - BR).abs() <= 0.03,
            "{}: {lo:.4}…{hi:.4}",
            pll.name()
        );
        // The playback ends: the field takes the tracked BR over.
        w.speed = 1e9;
        assert!(!frame(&mut h, &mut w, &s));
        assert!(!w.playing && !w.track_run);
        let st = w.result.as_ref().unwrap().stats;
        println!(
            "{}: after the run field {:.4}, tracked_br {:.4}, final_br {:.4}",
            pll.name(),
            w.params.br,
            st.tracked_br,
            st.final_br
        );
        assert_eq!(w.params.br, st.tracked_br, "the field keeps tracked_br");
        assert_eq!(w.shown_carrier_br().1, st.tracked_br);
        assert_eq!(w.result.as_ref().unwrap().tracked_final().br, st.tracked_br);
        assert!((st.tracked_br - BR).abs() <= 0.02, "{}", st.tracked_br);
        if pll == PllSpeed::Slow {
            // Measured: tracked 2400.0007, final 2400.0206.
            assert!(
                (st.final_br - st.tracked_br).abs() > 0.01
                    && (st.tracked_br - BR).abs() < (st.final_br - BR).abs(),
                "the case must tell final_br ({}) from tracked_br",
                st.final_br
            );
            assert_ne!(w.params.br, st.final_br);
        }
    }
}

/// Life off (the whole result at once) and Break mid playback: Start with Life off takes
/// the tracked BR over at once (`tracked_br`); Break at a position after the acquisition
/// leaves the field at the value shown there (the running mean, within 0.05 Bd of the
/// truth), not at the entered or the final value.
#[test]
fn life_off_and_break_take_the_shown_tracked_br() {
    let s = psk8(12.0);
    let entered = BR * 1.001;
    let mut h = Harness::new();
    let mut w = win(entered, PllSpeed::Medium);
    w.life = false;
    assert!(frame(&mut h, &mut w, &s));
    w.press_start();
    let _ = frame(&mut h, &mut w, &s);
    let _ = frame(&mut h, &mut w, &s);
    let st = w.result.as_ref().unwrap().stats;
    assert!(!w.track_run);
    assert_eq!(w.params.br, st.tracked_br, "Life off: tracked_br");
    assert!((st.tracked_br - BR).abs() <= 0.02, "{}", st.tracked_br);
    // Life on from 2402.4 again, Break at 2/3 of the playback.
    w.life = true;
    w.params.br = entered;
    w.dirty = true;
    let _ = frame(&mut h, &mut w, &s);
    w.press_start();
    let _ = frame(&mut h, &mut w, &s);
    let n = w.result.as_ref().unwrap().symbols.len();
    w.pos = (2 * n / 3) as f64;
    let shown = w.shown_carrier_br().1;
    let mut acts = Vec::new();
    w.press_break(&mut acts);
    let _ = frame(&mut h, &mut w, &s);
    println!(
        "Break at {} of {n}: field {:.4}, shown {shown:.4}",
        2 * n / 3,
        w.params.br
    );
    assert_eq!(w.params.br, shown);
    assert!((shown - BR).abs() <= 0.05, "{shown}");
}
