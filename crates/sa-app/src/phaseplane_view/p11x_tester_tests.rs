//! Tester, P-11: the PhasePlane window on a 48 kHz I/Q document with Br above Fd/2 (the
//! forum case, 24 000.256 Bd QPSK, and 38 000 Bd at L = 4): the window keeps the BR it was
//! opened with (no clamp to Fd/2), its run locks and is the library's; Run segment, Mark
//! segment and NonStop map symbols to record samples in the record's units.

use super::*;
use crate::ui_kit::harness::Harness;
use sa_core::Samples;

const SR: f64 = 48_000.0;

/// A complex QPSK (RRC `alpha`) at 48 kHz, Es/N0 ≈ 25 dB.
fn iq_qpsk(br: f64, fc: f64, alpha: f64, len: usize) -> sa_core::Signal {
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(alpha),
        sample_rate: SR,
        carrier: fc,
        baud: br,
        len,
        amp: 0.3,
        complex: true,
        seed: 33,
    });
    let y = sa_gen::add_awgn(&x, 25.0 - 10.0 * (SR / br).log10(), 34);
    assert!(matches!(y, Samples::Complex(_)));
    sa_core::Signal::new(y, SR, "p11x")
}

fn win(br: f64, fc: f64) -> PhasePlaneWin {
    let mut sh = Shared::default();
    sh.set_br(br);
    sh.set_sc(fc);
    let mut w = PhasePlaneWin::new(
        31,
        DocId(1),
        "p11x".into(),
        Selection::default(),
        &SignalParams::default(),
        &sh,
        0.0,
    );
    w.single_run_defaults();
    // QPSK (the window opens with the document's n-Ary, 2 by default).
    w.params.n_ary = 4;
    w.sample_rate = SR;
    w.life = false;
    w
}

fn frame(h: &mut Harness, w: &mut PhasePlaneWin, s: &sa_core::Signal) -> Vec<PpAction> {
    let mut acts = Vec::new();
    h.frame(Vec::new(), &mut |ui| {
        acts.extend(w.ui(ui, &SignalParams::default(), &[]));
    });
    for a in &acts {
        match a {
            PpAction::Demod => {
                // As `App::start_demod`: the check first, then the run on the segment.
                w.params
                    .check(s)
                    .expect("the window's parameters are accepted");
                w.demod_seg = w.segment;
                let r = phaseplane::demodulate(s, &w.demod_sel(), &w.params, &sa_dsp::no_progress)
                    .unwrap();
                w.set_result(r);
            }
            PpAction::Preview(_) => w.preview_failed(None),
            PpAction::Spectrum => w.sp_computing = false,
            _ => {}
        }
    }
    acts
}

fn markers(acts: &[PpAction]) -> Vec<(usize, usize)> {
    acts.iter()
        .filter_map(|a| match a {
            PpAction::SetMarkers(s, e) => Some((*s, *e)),
            _ => None,
        })
        .collect()
}

/// The forum case: 24 000.256 Bd at 48 kHz I/Q. The window opens with that BR, its run
/// (the window's own defaults: PLL Fast, AFC) locks at the record's Br and carrier and is
/// exactly the library's run with the same parameters; the same BR on a real document is
/// refused with the reason.
#[test]
fn window_on_iq_48k_at_24000_bd_locks() {
    let (br, fc) = (24_000.256, 528.0);
    let s = iq_qpsk(br, fc, 0.35, 96_000);
    let mut w = win(br, fc);
    assert_eq!(w.params.br, br, "the BR is not clamped to Fd/2");
    let mut h = Harness::new();
    let acts = frame(&mut h, &mut w, &s);
    assert!(acts.contains(&PpAction::Demod));
    let r = w.result.as_ref().expect("a result");
    println!(
        "MER {:.2} lock {}/{} Br {:.3} Fc {:.2} sync sps {}",
        r.stats.mer_db,
        r.stats.carrier_locked,
        r.stats.clock_locked,
        r.stats.final_br,
        r.stats.final_carrier_hz,
        r.sps
    );
    assert!(w.error.is_none(), "{:?}", w.error);
    assert!(r.stats.carrier_locked && r.stats.clock_locked);
    assert!(r.stats.mer_db > 22.0, "MER {}", r.stats.mer_db);
    assert!((r.stats.final_br / br - 1.0).abs() < 1e-4);
    assert!((r.stats.final_carrier_hz - fc).abs() < 5.0);
    assert!(r.sps >= 4.0, "{} samples per symbol at the loops", r.sps);
    assert!((r.samples_per_symbol(SR) - SR / br).abs() < 1e-3);
    let lib =
        phaseplane::demodulate(&s, &Selection::default(), &w.params, &sa_dsp::no_progress).unwrap();
    assert_eq!(r.symbols, lib.symbols);
    assert_eq!(r.stats, lib.stats);
    let real = sa_core::Signal::new(Samples::Real(vec![0.0; 4800].into()), SR, "real");
    let e = w.params.check(&real).unwrap_err();
    assert!(e.contains("real record"), "{e}");
}

/// Run segment, Mark segment and NonStop at 38 000 Bd (α 0.2, L = 4, 1.26 samples per
/// symbol): the segment's result covers exactly the V range with (b − a)·Br/Fd symbols; Mark
/// segment during a paused run gives the record samples of the shown tail (symbols ×
/// Fd/Br); NonStop runs two passes over the same range, both locked.
#[test]
fn segment_mark_and_nonstop_at_l4() {
    let (br, fc) = (38_000.0, -700.0);
    let s = iq_qpsk(br, fc, 0.2, 96_000);
    let mut w = win(br, fc);
    w.params.rrc = Some(0.2);
    let mut h = Harness::new();
    let _ = frame(&mut h, &mut w, &s);
    let r = w.result.as_ref().unwrap();
    assert!(r.stats.carrier_locked, "whole run");
    assert_eq!(r.range, (0, 96_000));
    // Mark segment during a paused run: the tail of 1000 symbols before symbol 4000.
    w.press_start();
    w.playing = true;
    w.paused = true;
    w.tail = 1000;
    w.pos = 4000.0;
    let mut acts = Vec::new();
    assert!(w.mark_segment(&mut acts));
    let (a, b) = markers(&acts)[0];
    let (wa, wb) = (3000.0 * SR / br, 4000.0 * SR / br);
    println!("Mark segment {a}..{b}, want ≈ {wa:.0}..{wb:.0}");
    assert!(
        (a as f64 - wa).abs() <= 8.0 && (b as f64 - wb).abs() <= 8.0,
        "{a} {b}"
    );
    // Run segment on V markers.
    w.paused = false;
    w.playing = false;
    w.doc_v = Some((20_000, 60_000));
    let mut acts = Vec::new();
    w.run_on_segment(&mut acts);
    let _ = frame(&mut h, &mut w, &s);
    let r = w.result.as_ref().unwrap();
    assert_eq!(r.range, (20_000, 60_000));
    let want = 40_000.0 * br / SR;
    assert!(
        (r.symbols.len() as f64 - want).abs() <= 3.0,
        "{} symbols, want {want}",
        r.symbols.len()
    );
    assert!(r.stats.carrier_locked && r.stats.clock_locked, "segment");
    // NonStop: two passes over the segment.
    w.continuous = true;
    w.params.passes = 2;
    w.dirty = true;
    let _ = frame(&mut h, &mut w, &s);
    let r = w.result.as_ref().unwrap();
    assert_eq!(r.pass_starts.len(), 2, "{:?}", r.pass_starts);
    let p1 = r.pass_starts[1];
    assert!(p1.abs_diff(r.symbols.len() - p1) <= 2);
    assert_eq!(r.sample_of(p1, SR), 20_000);
    assert!(r.stats.carrier_locked && r.stats.clock_locked, "NonStop");
}
