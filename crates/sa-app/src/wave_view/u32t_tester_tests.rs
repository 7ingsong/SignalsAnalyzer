//! Tester, U-32 (GitHub #29) at the WF window level: the remembered filter row on a
//! low-rate file is clamped to its Fd/2 without lowering the remembered values for the next
//! (faster) file; out-of-range and non-finite remembered values; a session written before
//! U-24 / U-28 (no filter type, RRC Br or α) restores its own values, not the remembered
//! ones, and does not overwrite them.

use super::*;
use crate::ui_kit::harness::Harness;

fn sig(sr: f64, secs: f64) -> Signal {
    let n = (sr * secs) as usize;
    let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin() * 0.3).collect();
    Signal::new(x.into(), sr, "t")
}

fn params(br: f64) -> (SignalParams, Shared) {
    let mut p = SignalParams::default();
    p.set_baud_rate(Some(br), sa_core::ParamSource::Adp);
    let mut sh = Shared::default();
    sh.set_br(br);
    (p, sh)
}

/// A window on `s` with the document's Br `br`, through its first frames.
fn open(h: &mut Harness, s: &Signal, br: f64, id: u64) -> WaveView {
    let mut w = WaveView::new(id, s, WaveMode::Signal);
    let (p, sh) = params(br);
    w.set_doc_params(&p, &sh);
    settle(h, &mut w, s);
    w
}

fn settle(h: &mut Harness, w: &mut WaveView, s: &Signal) {
    let t0 = std::time::Instant::now();
    while !w.is_settled() {
        assert!(t0.elapsed().as_secs() < 30, "overview job");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let mut sel = Selection::default();
    for _ in 0..4 {
        h.frame(Vec::new(), &mut |ui| {
            let _ = w.ui(ui, &mut sel, s);
        });
    }
}

fn harness() -> Harness {
    let h = Harness::new();
    crate::tour::set_active(&h.ctx, true);
    h
}

/// A record of 1 kHz after one of 48 kHz: its window is clamped to 500 Hz, the remembered
/// row keeps 3000 / 2400 and the next 48 kHz window gets them back.
#[test]
fn low_rate_window_does_not_lower_the_remembered_row() {
    let mut h = harness();
    let m = WfFilterMemory {
        filter: WfFilter::Rrc,
        lpf_fc: 3000.0,
        lpf_cycles: 4,
        rrc_br: 2400.0,
        rrc_alpha: 0.2,
    };
    remember_wf_filter(&h.ctx, Some(m));
    let slow = sig(1000.0, 2.0);
    let w = open(&mut h, &slow, 50.0, 1);
    assert_eq!(w.filter(), WfFilter::Rrc);
    assert_eq!(w.rrc_br, 500.0, "Fd/2");
    assert_eq!(w.lpf_fc, 490.0, "0.98 · Fd/2");
    assert_eq!((w.lpf_cycles, w.rrc_alpha), (4, 0.2));
    assert_eq!(
        remembered_wf_filter(&h.ctx),
        Some(m),
        "showing a clamped row is not a use: the remembered one stays"
    );
    let fast = sig(48_000.0, 0.5);
    let w2 = open(&mut h, &fast, 50.0, 2);
    assert_eq!(w2.filter_memory(), m);
}

/// Remembered values out of range are clamped (cycles 1…MAX_CYCLES, α 0.05…1, values ≥ 1 Hz
/// and ≤ Fd/2), zero / negative / non-finite values leave the Br copy; a record of 2 Hz.
#[test]
fn out_of_range_remembered_values() {
    let mut h = harness();
    let s = sig(8000.0, 1.0);
    for (m, want) in [
        (
            WfFilterMemory {
                filter: WfFilter::Lpf,
                lpf_fc: 0.25,
                lpf_cycles: 0,
                rrc_br: 0.5,
                rrc_alpha: 7.0,
            },
            (1.0, 1, 1.0, 1.0),
        ),
        (
            WfFilterMemory {
                filter: WfFilter::Lpf,
                lpf_fc: 1e12,
                lpf_cycles: u32::MAX,
                rrc_br: 1e12,
                rrc_alpha: -1.0,
            },
            (3920.0, sa_dsp::iir::MAX_CYCLES, 4000.0, 0.05),
        ),
        (
            WfFilterMemory {
                filter: WfFilter::Rrc,
                lpf_fc: -5.0,
                lpf_cycles: 2,
                rrc_br: 0.0,
                rrc_alpha: f64::INFINITY,
            },
            (300.0, 2, 300.0, 0.5),
        ),
        (
            WfFilterMemory {
                filter: WfFilter::Rrc,
                lpf_fc: f64::NEG_INFINITY,
                lpf_cycles: 3,
                rrc_br: f64::NAN,
                rrc_alpha: f64::NEG_INFINITY,
            },
            (300.0, 3, 300.0, 0.5),
        ),
    ] {
        remember_wf_filter(&h.ctx, Some(m));
        let w = open(&mut h, &s, 300.0, 3);
        assert_eq!(
            (w.lpf_fc, w.lpf_cycles, w.rrc_br, w.rrc_alpha),
            want,
            "{m:?}"
        );
        assert_eq!(w.filter(), m.filter);
        for v in [w.lpf_fc, w.rrc_br, w.rrc_alpha] {
            assert!(v.is_finite() && v > 0.0);
        }
    }
    // A 2 Hz record: Fd/2 = 1 Hz, every value at the 1 Hz floor.
    remember_wf_filter(
        &h.ctx,
        Some(WfFilterMemory {
            filter: WfFilter::Lpf,
            lpf_fc: 300.0,
            lpf_cycles: 1,
            rrc_br: 300.0,
            rrc_alpha: 0.5,
        }),
    );
    let tiny = sig(2.0, 50.0);
    let w = open(&mut h, &tiny, 0.5, 4);
    assert_eq!((w.lpf_fc, w.rrc_br), (1.0, 1.0));
}

/// A session written before the filter switch and the RRC (U-24 / U-28: only the LPF
/// cut-off and cycles): its window restores the stored cut-off with the LPF, not the
/// remembered RRC row, and the remembered row is not replaced by the session's values.
#[test]
fn old_session_without_the_filter_fields_keeps_its_values() {
    let mut h = harness();
    let m = WfFilterMemory {
        filter: WfFilter::Rrc,
        lpf_fc: 1500.0,
        lpf_cycles: 3,
        rrc_br: 600.0,
        rrc_alpha: 0.25,
    };
    remember_wf_filter(&h.ctx, Some(m));
    let s = sig(8000.0, 1.0);
    let st: WaveState =
        serde_json::from_value(serde_json::json!({"lpf_fc": 333.0, "lpf_cycles": 2}))
            .expect("an old WF state loads");
    let mut w = WaveView::new(7, &s, WaveMode::Signal);
    w.restore_session(&st, &s, &Selection::default());
    let (p, sh) = params(1200.0);
    w.set_doc_params(&p, &sh);
    settle(&mut h, &mut w, &s);
    assert_eq!(w.filter(), WfFilter::Lpf, "older sessions: LPF");
    assert_eq!((w.lpf_fc, w.lpf_cycles), (333.0, 2));
    assert_ne!(w.rrc_br, 600.0, "not the remembered RRC Br");
    assert_ne!(w.rrc_alpha, 0.25, "not the remembered α");
    assert_eq!(
        remembered_wf_filter(&h.ctx),
        Some(m),
        "the row is not replaced"
    );
    // An empty state (all defaults) as well.
    let st: WaveState = serde_json::from_value(serde_json::json!({})).unwrap();
    let mut w = WaveView::new(8, &s, WaveMode::Signal);
    w.restore_session(&st, &s, &Selection::default());
    w.set_doc_params(&p, &sh);
    settle(&mut h, &mut w, &s);
    assert_eq!(w.filter(), WfFilter::Lpf);
    assert_eq!(remembered_wf_filter(&h.ctx), Some(m));
}

/// No row used yet and a new window: Br is copied as before (spec §3.3); clamped on a slow
/// record; nothing is remembered by opening.
#[test]
fn without_a_remembered_row_br_is_copied() {
    let mut h = harness();
    let s = sig(8000.0, 1.0);
    let w = open(&mut h, &s, 1200.0, 9);
    assert_eq!(
        (w.filter(), w.lpf_fc, w.rrc_br),
        (WfFilter::Lpf, 1200.0, 1200.0)
    );
    let slow = sig(1000.0, 2.0);
    let w = open(&mut h, &slow, 1200.0, 10);
    assert_eq!((w.lpf_fc, w.rrc_br), (490.0, 500.0));
    assert_eq!(remembered_wf_filter(&h.ctx), None);
}
