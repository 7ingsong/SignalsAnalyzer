//! U-23 / U-24 tester suite (GitHub issues #15, #17, #18).
//!
//! U-23 (Peak snapping in the ACF / CCF window, refined lag):
//! * a locked marker stays while the other snaps (either side);
//! * Shift + release of a new-pair drag snaps only the dragged end; in the zero-lag lobe
//!   nothing moves;
//! * the refinement rides a two-sided U-13 wheel pan, is dropped for the moved marker on a
//!   one-sided pan, survives a zoom and show-all, is dropped when the lag signal is rebuilt;
//! * sessions: bad refinements in a session are filtered, a restored refinement is dropped by
//!   a new CCF overlay;
//! * the Peak button without a CCF / without markers changes nothing;
//! * `lag_text_fine` has enough decimals for 1/1000 sample from 8 kHz to 100 MHz;
//! * app workflow: CCF → Peak → VMW TS = refined Δt; a second CCF drops it.
//!
//! U-24 (RRC filter and the LPF / RRC switch):
//! * `▶RRC` disabled (no action) with the "Br too low" reason, enabled again with a valid Br;
//! * Br / α defaults and clamps (Br > SR/2, α out of range in a session);
//! * app workflow: RRC → LPF chain, the back icon walks to the source; RRC on I/Q;
//! * an old session (no `filter` / `rrc_br` / `refined` anywhere) restores as LPF.

use super::*;
use crate::loader::LoadSource;
use crate::ui_kit::harness::Harness;
use crate::wave_view::{WaveState, WfFilter, lag_text_fine};
use egui::{Event, Modifiers, PointerButton, Pos2};
use sa_core::{Samples, Signal, SignalParams};
use std::sync::Arc;
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;
/// 106.667 ms at 8 kHz in samples (not a whole number).
const P: f64 = 0.106_667 * SR;

/// A frame-periodic signal (period [`P`] samples), 5 s.
fn periodic(amp: f64) -> Samples {
    let f0 = SR / P;
    let tones: Vec<(f64, f64, f64)> = (1..=40)
        .map(|h| {
            let h = f64::from(h);
            (
                h * f0,
                amp / h.sqrt(),
                (h * 2.399).rem_euclid(std::f64::consts::TAU),
            )
        })
        .collect();
    sa_gen::multitone(SR, 40_000, &tones)
}

// ------------------------------------------------------------------ standalone window helpers

fn settle(h: &mut Harness, w: &mut WaveView, sel: &mut Selection, s: &Signal) {
    let t0 = Instant::now();
    while !w.is_settled() {
        assert!(t0.elapsed().as_secs() < 30, "overview job");
        std::thread::sleep(Duration::from_millis(2));
    }
    for _ in 0..4 {
        h.frame(Vec::new(), &mut |ui| {
            let _ = w.ui(ui, sel, s);
        });
    }
}

/// A frame with `events`; the view's actions.
fn frame(
    h: &mut Harness,
    w: &mut WaveView,
    sel: &mut Selection,
    s: &Signal,
    events: Vec<Event>,
) -> Vec<ViewAction> {
    let mut acts = Vec::new();
    h.frame(events, &mut |ui| acts.extend(w.ui(ui, sel, s)));
    acts
}

/// Screen x of sample `i` in the last frame (the view set by `set_time_span`).
fn x_of(w: &WaveView, i: f64) -> f32 {
    let r = w.plot_rect();
    let (t0, t1) = w.time_span().expect("a zoomed view");
    r.left() + ((i / SR - t0) / (t1 - t0)) as f32 * r.width()
}

/// The ACF window of [`periodic`] (lags up to 4000), showing `span` samples.
fn acf_window(span: (f64, f64)) -> (WaveView, Signal, Harness) {
    let r = sa_dsp::correlate::acf(&periodic(1.0), 4000, true, &sa_dsp::no_progress).unwrap();
    let s = Signal::new(r.into(), SR, "acf");
    let mut w = WaveView::new(1, &s, WaveMode::Lag);
    w.set_time_span((span.0 / SR, span.1 / SR));
    let mut h = Harness::new();
    let mut sel = Selection::default();
    settle(&mut h, &mut w, &mut sel, &s);
    (w, s, h)
}

fn ccf_overlay(x: &Samples, frag: (usize, usize)) -> CcfOverlay {
    let vals = sa_dsp::correlate::ccf(x, frag, &sa_dsp::no_progress).unwrap();
    let pyr = crate::plot_util::Pyramid::build(vals.len(), |i| vals[i]);
    CcfOverlay {
        values: vals.into(),
        pyr: Arc::new(pyr),
        frag,
    }
}

/// WF window of [`periodic`] with the CCF of the fragment 4000…4400, view 3000…7000.
fn ccf_window() -> (WaveView, Signal, Harness, Selection) {
    let x = periodic(1.0);
    let s = Signal::new(x.clone(), SR, "x");
    let mut w = WaveView::new(1, &s, WaveMode::Signal);
    w.ccf = Some(ccf_overlay(&x, (4000, 4400)));
    w.set_time_span((3000.0 / SR, 7000.0 / SR));
    let mut h = Harness::new();
    let mut sel = Selection::default().with_time(3995, 4860);
    settle(&mut h, &mut w, &mut sel, &s);
    (w, s, h, sel)
}

fn wheel(p: Pos2, dx: f32, dy: f32, modifiers: Modifiers) -> Vec<Event> {
    vec![
        Event::ModifiersChanged(modifiers),
        Event::PointerMoved(p),
        Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: egui::vec2(dx, dy),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers,
        },
    ]
}

fn refined_off(w: &WaveView, sel: &Selection, which: usize) -> f64 {
    let (a, b) = sel.time.unwrap();
    let (fa, fb) = w.marker_span(sel).unwrap();
    if which == 0 {
        fa - a as f64
    } else {
        fb - b as f64
    }
}

// ------------------------------------------------------------------------------ U-23

/// Peak with one marker locked (left or right): the locked one keeps its sample and gets no
/// refinement, the other snaps to the CCF peak with its refinement; Δt uses both.
#[test]
fn ccf_peak_with_one_marker_locked() {
    let (mut w, s, _h, _) = ccf_window();
    // Left locked (off any peak).
    let mut sel = Selection::default().with_time(3995, 4860);
    w.set_locked(Some(3995));
    assert!(w.snap_markers(&mut sel, &s, None));
    assert_eq!(sel.time, Some((3995, 4853)));
    assert_eq!(refined_off(&w, &sel, 0), 0.0, "locked: not refined");
    let off = refined_off(&w, &sel, 1);
    assert!(off != 0.0 && off.abs() <= 0.5, "{off}");
    let dt = w.marker_dt(&sel).unwrap() * SR;
    assert!((dt - (4000.0 + P - 3995.0)).abs() < 0.02, "Δt {dt}");
    // Right locked.
    w.set_locked(Some(4860));
    let mut sel = Selection::default().with_time(3995, 4860);
    assert!(w.snap_markers(&mut sel, &s, None));
    assert_eq!(sel.time, Some((4000, 4860)));
    assert_eq!(refined_off(&w, &sel, 1), 0.0);
    // Both ends locked is not possible (one lock); with the lock on the only marker that
    // could move, Peak reports nothing found.
    w.set_locked(Some(4000));
    let mut sel = Selection::default().with_time(4000, 4860);
    let before = sel;
    let found = w.snap_markers(&mut sel, &s, None);
    assert!(found, "the right marker still snaps");
    assert_eq!(sel.time, Some((4000, 4853)));
    assert_ne!(sel, before);
}

/// Shift + release of a **new-pair** drag (pressed away from the markers' triangles): only the
/// dragged end snaps (to the second ACF period), the press point stays; without Shift nothing
/// snaps; dragged into the zero-lag lobe with Shift, nothing moves.
#[test]
fn shift_release_snaps_a_new_pair_drag() {
    let (mut w, s, mut h) = acf_window((0.0, 2400.0));
    let y = w.plot_rect().center().y;
    let btn = |pos, pressed, modifiers| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers,
    };
    for (shift, from, to, want) in [
        (true, 1500.0, 1712.0, Some(1707usize)),
        (false, 1500.0, 1712.0, None),
        (true, 300.0, 4.0, None),
    ] {
        let mut sel = Selection::default().with_time(0, 2200);
        frame(&mut h, &mut w, &mut sel, &s, Vec::new());
        let (p0, p1) = (Pos2::new(x_of(&w, from), y), Pos2::new(x_of(&w, to), y));
        let mods = if shift {
            Modifiers::SHIFT
        } else {
            Modifiers::NONE
        };
        frame(&mut h, &mut w, &mut sel, &s, vec![Event::PointerMoved(p0)]);
        frame(
            &mut h,
            &mut w,
            &mut sel,
            &s,
            vec![btn(p0, true, Modifiers::NONE)],
        );
        for k in 1..=8 {
            let q = p0 + (p1 - p0) * (k as f32 / 8.0);
            frame(&mut h, &mut w, &mut sel, &s, vec![Event::PointerMoved(q)]);
        }
        frame(&mut h, &mut w, &mut sel, &s, vec![btn(p1, false, mods)]);
        frame(&mut h, &mut w, &mut sel, &s, Vec::new());
        let (a, b) = sel.time.unwrap();
        let fixed = from as usize;
        let (lo, hi) = (fixed.min(to as usize), fixed.max(to as usize));
        match want {
            Some(k) => {
                assert_eq!(a, fixed, "the press point stays (no snap of the fixed end)");
                assert_eq!(b, k, "dragged end snapped");
                assert_eq!(refined_off(&w, &sel, 0), 0.0);
                let fb = w.marker_span(&sel).unwrap().1;
                assert!((fb - 2.0 * P).abs() < 0.02, "refined {fb} vs {}", 2.0 * P);
            }
            None => {
                assert!(
                    a.abs_diff(lo) <= 3 && b.abs_diff(hi) <= 3,
                    "shift {shift} {from}→{to}: {a}..{b}"
                );
                assert_eq!(
                    w.marker_span(&sel),
                    Some((a as f64, b as f64)),
                    "no refinement"
                );
            }
        }
    }
}

/// U-13 with real wheel events: a pan moves both markers by the same samples and the
/// refinements ride along (Δt unchanged to 1e-12); with the left marker locked the right one
/// moves and loses its refinement, the locked one keeps its own. A Cmd-wheel zoom and the
/// full view keep the markers and their refinements.
#[test]
fn refinements_ride_two_sided_pans_and_zooms_not_one_sided() {
    let (mut w, s, mut h, mut sel) = ccf_window();
    assert!(w.snap_markers(&mut sel, &s, None));
    assert_eq!(sel.time, Some((4000, 4853)));
    let dt = w.marker_dt(&sel).unwrap();
    let (oa, ob) = (refined_off(&w, &sel, 0), refined_off(&w, &sel, 1));
    assert!(ob.abs() > 1e-3, "the right marker is refined: {ob}");
    // A zoom (Cmd + wheel) keeps the markers and the refinements.
    let c = w.plot_rect().center();
    frame(
        &mut h,
        &mut w,
        &mut sel,
        &s,
        wheel(c, 0.0, 60.0, Modifiers::COMMAND),
    );
    frame(
        &mut h,
        &mut w,
        &mut sel,
        &s,
        vec![Event::ModifiersChanged(Modifiers::NONE)],
    );
    for _ in 0..20 {
        frame(&mut h, &mut w, &mut sel, &s, Vec::new());
    }
    assert!(
        w.time_span().unwrap().1 - w.time_span().unwrap().0 < 0.49,
        "zoomed in"
    );
    assert_eq!(sel.time, Some((4000, 4853)), "a zoom keeps the markers");
    assert!((w.marker_dt(&sel).unwrap() - dt).abs() < 1e-12);
    // Full view: kept.
    w.show_all();
    for _ in 0..3 {
        frame(&mut h, &mut w, &mut sel, &s, Vec::new());
    }
    assert_eq!(sel.time, Some((4000, 4853)));
    assert!((w.marker_dt(&sel).unwrap() - dt).abs() < 1e-12);
    // Two-sided pan.
    w.set_time_span((3000.0 / SR, 7000.0 / SR));
    for _ in 0..3 {
        frame(&mut h, &mut w, &mut sel, &s, Vec::new());
    }
    let c = w.plot_rect().center();
    frame(
        &mut h,
        &mut w,
        &mut sel,
        &s,
        wheel(c, 0.0, -120.0, Modifiers::NONE),
    );
    for _ in 0..20 {
        frame(&mut h, &mut w, &mut sel, &s, Vec::new());
    }
    let (a, b) = sel.time.unwrap();
    assert!(a != 4000, "the pan moved the markers");
    assert_eq!(b - a, 853, "dT kept");
    assert!(
        (w.marker_dt(&sel).unwrap() - dt).abs() < 1e-12,
        "refined Δt rides the pan"
    );
    assert!((refined_off(&w, &sel, 0) - oa).abs() < 1e-15);
    assert!((refined_off(&w, &sel, 1) - ob).abs() < 1e-15);
    // One-sided pan: lock the left marker.
    w.set_locked(Some(a));
    frame(
        &mut h,
        &mut w,
        &mut sel,
        &s,
        wheel(c, 0.0, -120.0, Modifiers::NONE),
    );
    for _ in 0..20 {
        frame(&mut h, &mut w, &mut sel, &s, Vec::new());
    }
    let (a2, b2) = sel.time.unwrap();
    assert_eq!(a2, a, "the locked marker stays");
    assert!(b2 != b, "the other moved");
    assert_eq!(
        refined_off(&w, &sel, 1),
        0.0,
        "moved marker: refinement dropped"
    );
    assert!(
        (refined_off(&w, &sel, 0) - oa).abs() < 1e-15,
        "locked one keeps it"
    );
}

/// A rebuilt lag signal (a new ACF document's samples) drops the refinements; the same signal
/// shown again keeps them.
#[test]
fn rebuilt_lag_signal_drops_refinements() {
    let (mut w, s, mut h) = acf_window((0.0, 2400.0));
    let mut sel = Selection::default().with_time(0, 848);
    assert!(w.snap_markers(&mut sel, &s, None));
    let dt = w.marker_dt(&sel).unwrap();
    assert!((dt * SR - P).abs() < 0.01);
    frame(&mut h, &mut w, &mut sel, &s, Vec::new());
    assert!(
        (w.marker_dt(&sel).unwrap() - dt).abs() < 1e-15,
        "same curve: kept"
    );
    // The same values in a new buffer (the ACF recomputed; `Samples` clones share the Arc).
    let s2 = Signal::new(s.samples.as_real().unwrap().to_vec().into(), SR, "acf");
    frame(&mut h, &mut w, &mut sel, &s2, Vec::new());
    assert_eq!(sel.time, Some((0, 853)));
    assert_eq!(
        w.marker_dt(&sel),
        Some(853.0 / SR),
        "rebuilt lag signal: refinement dropped"
    );
}

/// Sessions: refinements that cannot be valid (|offset| > ½, sample beyond the signal, not on
/// a marker) are filtered on restore; a restored refinement is used until a new CCF overlay
/// replaces the curve.
#[test]
fn session_refinements_filtered_and_dropped_by_a_new_ccf() {
    let x = periodic(1.0);
    let s = Signal::new(x.clone(), SR, "x");
    let sel = Selection::default().with_time(4000, 4853);
    let st = WaveState {
        refined: vec![(4853, 0.336), (4000, 0.7), (9_999_999, 0.1), (100, 0.2)],
        ..Default::default()
    };
    let mut w = WaveView::new(1, &s, WaveMode::Signal);
    w.restore_session(&st, &s, &sel);
    let (fa, fb) = w.marker_span(&sel).unwrap();
    assert_eq!(fa, 4000.0, "an offset beyond ½ sample is dropped");
    assert!((fb - 4853.336).abs() < 1e-12);
    // JSON round trip of the state keeps the pairs exactly.
    let json = serde_json::to_string(&w.session_state()).unwrap();
    let back: WaveState = serde_json::from_str(&json).unwrap();
    assert!(back.refined.contains(&(4853, 0.336)), "{:?}", back.refined);
    // No CCF yet: shown frames keep the restored refinement…
    let mut h = Harness::new();
    let mut sel2 = sel;
    settle(&mut h, &mut w, &mut sel2, &s);
    assert!((w.marker_span(&sel2).unwrap().1 - 4853.336).abs() < 1e-12);
    // … a new CCF overlay drops it.
    w.ccf = Some(ccf_overlay(&x, (8000, 8400)));
    frame(&mut h, &mut w, &mut sel2, &s, Vec::new());
    assert_eq!(w.marker_span(&sel2), Some((4000.0, 4853.0)));
}

/// The Peak button: in WF without a CCF overlay it is disabled (a click changes nothing); with
/// a CCF but without V markers nothing happens; in the ACF window it snaps.
#[test]
fn peak_button_availability() {
    let x = periodic(1.0);
    let s = Signal::new(x.clone(), SR, "x");
    let mut w = WaveView::new(1, &s, WaveMode::Signal);
    w.set_time_span((3000.0 / SR, 7000.0 / SR));
    let mut h = Harness::new();
    crate::tour::set_active(&h.ctx, true);
    let mut sel = Selection::default().with_time(3995, 4860);
    settle(&mut h, &mut w, &mut sel, &s);
    let click = |h: &mut Harness, w: &mut WaveView, sel: &mut Selection| {
        let b = crate::tour::find_anchor(&h.ctx, "tool:Peak", None).expect("Peak button");
        h.click(b.center(), PointerButton::Primary, &mut |ui| {
            let _ = w.ui(ui, sel, &s);
        });
        h.frame(Vec::new(), &mut |ui| {
            let _ = w.ui(ui, sel, &s);
        });
    };
    assert!(!w.snap_available());
    click(&mut h, &mut w, &mut sel);
    assert_eq!(sel.time, Some((3995, 4860)), "no CCF: Peak does nothing");
    assert_eq!(w.marker_span(&sel), Some((3995.0, 4860.0)));
    // CCF, no markers.
    w.ccf = Some(ccf_overlay(&x, (4000, 4400)));
    let mut none = Selection::default();
    settle(&mut h, &mut w, &mut none, &s);
    click(&mut h, &mut w, &mut none);
    assert_eq!(none.time, None);
    // CCF and markers: snaps.
    settle(&mut h, &mut w, &mut sel, &s);
    click(&mut h, &mut w, &mut sel);
    assert_eq!(sel.time, Some((4000, 4853)));
}

/// `lag_text_fine`: enough decimals of ms for 1/1000 sample (10^-d ms ≤ 1/SR ms), at least 4,
/// at most 9; seconds from 10 s on.
#[test]
fn lag_text_fine_resolves_a_thousandth_of_a_sample() {
    for (sr, d) in [
        (8000.0, 4),
        (10_000.0, 4),
        (44_100.0, 5),
        (192_000.0, 6),
        (1e6, 6),
        (2.4e6, 7),
        (100e6, 8),
        (1e12, 9),
    ] {
        let t = 0.012_345_678_912_3;
        let txt = lag_text_fine(t, sr);
        let dec = txt
            .strip_suffix(" ms")
            .and_then(|v| v.split('.').nth(1))
            .unwrap_or_else(|| panic!("{txt}"))
            .len();
        assert_eq!(dec, d, "sr {sr}: {txt}");
        if sr <= 1e9 {
            assert!(
                10f64.powi(-(dec as i32)) <= 1000.0 / sr / 1000.0 + 1e-18,
                "sr {sr}"
            );
        }
        // Parses back within half a unit of the last digit.
        let v: f64 = txt.strip_suffix(" ms").unwrap().parse().unwrap();
        assert!((v - t * 1000.0).abs() <= 0.5 * 10f64.powi(-(dec as i32)) + 1e-12);
    }
    assert_eq!(lag_text_fine(0.0, 8000.0), "0.0000 ms");
    assert!(lag_text_fine(12.0, 8000.0).ends_with(" s"));
    assert!(lag_text_fine(-0.001, 8000.0).starts_with("-1.0000"));
}

// ------------------------------------------------------------------------------ U-24 (window)

/// `▶RRC` with a Br below SR/4096 is disabled: a click gives no operation, the reason is the
/// op's check; with a valid Br the click starts the `rrc` op with the toolbar's Br and α.
#[test]
fn rrc_run_button_disabled_when_br_is_too_low() {
    let s = Signal::new(vec![0.0f32; 16_000].into(), SR, "t");
    let mut w = WaveView::new(1, &s, WaveMode::Signal);
    let st = WaveState {
        filter: WfFilter::Rrc,
        rrc_br: 1.0,
        rrc_alpha: 0.35,
        lpf_fc: 1200.0,
        ..Default::default()
    };
    let mut sel = Selection::default();
    w.restore_session(&st, &s, &sel);
    let e = w.filter_op().check(&s, &sel).unwrap_err();
    assert!(e.contains("Br too low for this sample rate"), "{e}");
    let mut h = Harness::new();
    crate::tour::set_active(&h.ctx, true);
    settle(&mut h, &mut w, &mut sel, &s);
    let click = |h: &mut Harness, w: &mut WaveView, sel: &mut Selection| -> Vec<ViewAction> {
        let b = crate::tour::find_anchor(&h.ctx, "tool:▶RRC", None).expect("▶RRC");
        let mut acts = Vec::new();
        h.click(b.center(), PointerButton::Primary, &mut |ui| {
            acts.extend(w.ui(ui, sel, &s))
        });
        h.frame(Vec::new(), &mut |ui| acts.extend(w.ui(ui, sel, &s)));
        acts
    };
    let acts = click(&mut h, &mut w, &mut sel);
    assert!(
        !acts.iter().any(|a| matches!(a, ViewAction::OpWave(_))),
        "disabled ▶RRC started an op"
    );
    // A valid Br: the click starts `rrc` with Br and α.
    let st = WaveState {
        rrc_br: 400.0,
        ..st
    };
    w.restore_session(&st, &s, &sel);
    for _ in 0..2 {
        frame(&mut h, &mut w, &mut sel, &s, Vec::new());
    }
    let acts = click(&mut h, &mut w, &mut sel);
    let op = acts
        .iter()
        .find_map(|a| match a {
            ViewAction::OpWave(op) => Some(*op),
            _ => None,
        })
        .expect("▶RRC starts the op");
    assert_eq!(op.kind, OpKind::Rrc);
    assert_eq!((op.params.br, op.params.rrc), (Some(400.0), Some(0.35)));
}

/// Defaults and clamps: the RRC Br at open is the global Br clamped to SR/2 (the LPF value to
/// 0.98·SR/2); α from a session is clamped to 0.05…1; a non-positive RRC Br in a session falls
/// back to the LPF value.
#[test]
fn rrc_br_and_alpha_defaults_and_clamps() {
    let s = Signal::new(vec![0.0f32; 16_000].into(), SR, "t");
    let mut w = WaveView::new(1, &s, WaveMode::Signal);
    let mut p = SignalParams::default();
    p.set_baud_rate(Some(6000.0), sa_core::ParamSource::Adp);
    let mut sh = crate::info_overlay::Shared::default();
    sh.set_br(6000.0);
    w.set_doc_params(&p, &sh);
    assert_eq!(w.filter_op().params.cutoff_hz, Some(SR / 2.0 * 0.98));
    w.toggle_filter();
    assert_eq!(
        w.filter_op().params.br,
        Some(SR / 2.0),
        "Br clamped to SR/2"
    );
    assert!(w.filter_op().check(&s, &Selection::default()).is_ok());
    let sel = Selection::default();
    for (a, want) in [(3.0, 1.0), (0.0, 0.05), (-1.0, 0.05), (0.42, 0.42)] {
        let st = WaveState {
            filter: WfFilter::Rrc,
            rrc_alpha: a,
            rrc_br: -5.0,
            lpf_fc: 777.0,
            ..Default::default()
        };
        let mut w = WaveView::new(2, &s, WaveMode::Signal);
        w.restore_session(&st, &s, &sel);
        let op = w.filter_op();
        assert_eq!(op.params.rrc, Some(want), "α {a}");
        assert_eq!(op.params.br, Some(777.0), "Br from the LPF value");
        assert!(op.check(&s, &sel).is_ok(), "α {a}");
    }
}

// ------------------------------------------------------------------------------ app workflows

struct Run {
    a: SaApp,
    time: f64,
}

impl Run {
    fn new() -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, Default::default()),
            time: 0.0,
        }
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let ctx = self.a.ctx.clone();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                egui::vec2(1400.0, 900.0),
            )),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
        out.drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn pump(&mut self, what: &str, done: impl Fn(&SaApp) -> bool) {
        let t0 = Instant::now();
        loop {
            self.a.poll_jobs();
            if done(&self.a) && self.a.jobs.is_empty() {
                return;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(60),
                "{what}: timed out; errors {:?}",
                self.a.errors
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn open(&mut self, path: &Path, ch: ChannelSelection) -> DocId {
        let n = self.a.graph.len();
        self.a.start_load(path.to_path_buf(), LoadSource::Wav(ch));
        self.pump("open", |a| a.graph.len() == n + 1);
        *self.a.graph.ids().last().unwrap()
    }

    fn wave(&mut self, id: DocId) -> &mut WaveView {
        self.a.views.get_mut(&id).unwrap().wave.as_mut().unwrap()
    }

    fn ccf(&mut self, id: DocId, frag: (usize, usize)) {
        self.a.graph.get_mut(id).unwrap().selection =
            Selection::default().with_time(frag.0, frag.1);
        let old = self
            .a
            .views
            .get(&id)
            .and_then(|v| v.wave.as_ref())
            .and_then(|w| w.ccf.as_ref())
            .map(|c| c.frag);
        self.a.handle_action(id, ViewAction::Ccf);
        self.pump("ccf", |a| {
            a.views
                .get(&id)
                .and_then(|v| v.wave.as_ref())
                .and_then(|w| w.ccf.as_ref())
                .is_some_and(|c| Some(c.frag) != old)
        });
        self.frames(4);
    }

    fn run_wf_op(&mut self, id: DocId, op: Operation) -> DocId {
        let n = self.a.graph.len();
        self.a.handle_action(id, ViewAction::OpWave(op));
        self.pump("op", |a| a.graph.len() == n + 1);
        self.frames(3);
        assert!(self.a.errors.is_empty(), "{:?}", self.a.errors);
        *self.a.graph.ids().last().unwrap()
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u23t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(d: &Path, name: &str, x: &Samples) -> PathBuf {
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

/// App workflow: CCF in the WF window → Peak → VMW: TS is the
/// refined period; a second CCF (another fragment) drops the refinement and VMW then takes the
/// whole-sample Δt.
#[test]
fn app_ccf_peak_click_then_vmw_and_a_new_ccf() {
    let d = tmp("ccfclick");
    let mut r = Run::new();
    let id = r.open(&write(&d, "p.wav", &periodic(0.02)), ChannelSelection::LEFT);
    r.frames(3);
    r.ccf(id, (8000, 8400));
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(8004, 8860);
    r.wave(id).show_all();
    r.frames(3);
    // Peak (the button's own click is covered on a standalone window: the app registers tour
    // anchors only while a tour runs).
    {
        let node = r.a.graph.get_mut(id).unwrap();
        let w = r.a.views.get_mut(&id).unwrap().wave.as_mut().unwrap();
        assert!(w.snap_markers(&mut node.selection, &node.signal, None));
    }
    r.frames(2);
    let sel = r.a.graph.get(id).unwrap().selection;
    assert_eq!(sel.time, Some((8000, 8853)), "Peak clicked");
    let dt = r.wave(id).marker_dt(&sel).unwrap();
    assert!((dt * SR - P).abs() < 0.02, "{}", dt * SR);
    r.a.handle_action(id, ViewAction::Vmw);
    r.frames(2);
    let ts = r.wave(id).vmw_mut().unwrap().period();
    assert!(
        (ts * 1000.0 - 106.667).abs() < 0.001,
        "TS {} ms",
        ts * 1000.0
    );
    // A new CCF: the refinement of the old curve is gone.
    r.ccf(id, (16_000, 16_400));
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(8000, 8853);
    r.frames(2);
    let sel = r.a.graph.get(id).unwrap().selection;
    assert_eq!(
        r.wave(id).marker_dt(&sel),
        Some(853.0 / SR),
        "new CCF: refinement dropped"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// App workflow: ▶RRC then ▶LPF on its result: the back icon of the LPF result walks the whole
/// WF chain (LPF → RRC → source); RRC on an I/Q document gives an I/Q result.
#[test]
fn app_rrc_then_lpf_chain_back_and_iq() {
    let d = tmp("chain");
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 0.0,
        baud: 400.0,
        len: 24_000,
        amp: 0.3,
        complex: true,
        seed: 5,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 6.0, 6);
    let mut r = Run::new();
    let id = r.open(&write(&d, "iq.wav", &x), ChannelSelection::IQ);
    assert_eq!(
        r.a.graph.get(id).unwrap().signal.info.kind,
        sa_core::SignalKind::Complex
    );
    r.frames(2);
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(3);
    let op = {
        let w = r.wave(id);
        w.set_filter(WfFilter::Rrc);
        let mut op = w.filter_op();
        op.params.br = Some(400.0);
        op.params.rrc = Some(0.35);
        op
    };
    let rrc = r.run_wf_op(id, op);
    {
        let n = r.a.graph.get(rrc).unwrap();
        assert_eq!(n.op.name, "rrc");
        assert_eq!(n.signal.info.kind, sa_core::SignalKind::Complex, "I/Q kept");
        assert_eq!(n.signal.info.len, 24_000);
    }
    assert!(r.a.views[&rrc].wave.is_some());
    let lpf = {
        let w = r.wave(rrc);
        assert_eq!(w.filter(), WfFilter::Lpf, "a new WF window starts with LPF");
        w.filter_op()
    };
    assert_eq!(lpf.kind, OpKind::Lowpass);
    let out = r.run_wf_op(rrc, lpf);
    assert_eq!(r.a.graph.get(out).unwrap().op.name, "lowpass");
    assert_eq!(wf_back_target(&r.a.graph, &r.a.wf_made, out), Some(id));
    assert_eq!(wf_back_target(&r.a.graph, &r.a.wf_made, rrc), Some(id));
    r.a.wave_back(out);
    assert_eq!(r.a.focus, Some(id), "back to the signal before the filters");
    let _ = std::fs::remove_dir_all(&d);
}

/// Remove `keys` from every WaveForm state in a session JSON; the number removed.
fn strip_keys(v: &mut serde_json::Value, keys: &[&str]) -> usize {
    let mut n = 0;
    match v {
        serde_json::Value::Object(m) => {
            // Only the WaveForm states (they carry `rrc_alpha` since before U-24).
            if m.contains_key("rrc_alpha") {
                for k in keys {
                    if m.remove(*k).is_some() {
                        n += 1;
                    }
                }
            }
            for x in m.values_mut() {
                n += strip_keys(x, keys);
            }
        }
        serde_json::Value::Array(a) => {
            for x in a {
                n += strip_keys(x, keys);
            }
        }
        _ => {}
    }
    n
}

/// An old session (written before U-23 / U-24: no `filter`, `rrc_br`, `refined` in any WF
/// state) restores: LPF active, the RRC Br = the LPF value, no refinements; the session with an
/// RRC window and a refinement round-trips through JSON.
#[test]
fn app_old_session_without_the_new_fields() {
    let d = tmp("oldses");
    let mut r = Run::new();
    let id = r.open(&write(&d, "p.wav", &periodic(0.02)), ChannelSelection::LEFT);
    r.frames(2);
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(3);
    r.ccf(id, (8000, 8400));
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(8004, 8860);
    r.wave(id).show_all();
    r.frames(3);
    {
        let node = r.a.graph.get_mut(id).unwrap();
        let w = r.a.views.get_mut(&id).unwrap().wave.as_mut().unwrap();
        w.set_filter(WfFilter::Rrc);
        assert!(w.snap_markers(&mut node.selection, &node.signal, None));
    }
    r.frames(2);
    let snap = r.a.session_snapshot();
    let mut json = serde_json::to_value(&snap).unwrap();
    // The new fields round-trip …
    let s = json.to_string();
    assert!(s.contains("\"filter\":\"rrc\""), "filter saved");
    assert!(s.contains("\"refined\":[["), "refinement saved");
    // … and an old session without them still loads.
    let removed = strip_keys(&mut json, &["filter", "rrc_br", "refined"]);
    assert!(removed >= 3, "{removed}");
    let old = serde_json::from_value(json).expect("old session parses");
    let choices: Vec<_> = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    let mut s2 = Run::new();
    s2.a.restore_session(old, choices);
    s2.pump("restore", |a| {
        a.graph.len() == 1 && a.views.values().all(|v| v.wave.is_some())
    });
    s2.frames(4);
    assert!(s2.a.errors.is_empty(), "{:?}", s2.a.errors);
    let id2 = *s2.a.graph.ids().last().unwrap();
    let sel = s2.a.graph.get(id2).unwrap().selection;
    let w = s2.wave(id2);
    assert_eq!(w.filter(), WfFilter::Lpf, "old sessions load as LPF");
    let lpf = w.filter_op().params.cutoff_hz.unwrap();
    w.toggle_filter();
    assert_eq!(w.filter_op().params.br, Some(lpf), "RRC Br = the LPF value");
    assert_eq!(sel.time, Some((8000, 8853)));
    assert_eq!(
        w.marker_dt(&sel),
        Some(853.0 / SR),
        "no refinement in an old session"
    );
    let _ = std::fs::remove_dir_all(&d);
}
