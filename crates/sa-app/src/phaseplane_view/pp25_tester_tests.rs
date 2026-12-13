//! Tester: P-36…P-39 (GitHub #25) on the drawn PhasePlane window — the live upper graph, its
//! time bar, the AM / X^N clicks, the fixed centre cursor, the corrector's spectrum after
//! Auto, Start, sessions. The live-graph jobs are run at once in the test, as the app would.

use super::*;
use crate::ui_kit::harness::Harness;
use eframe::egui::{Event, PointerButton};

fn shaped(
    c: sa_gen::Constellation,
    carrier: f64,
    len: usize,
    complex: bool,
    seed: u64,
) -> sa_core::Signal {
    let p = sa_gen::ShapedParams {
        constellation: c,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: 8000.0,
        carrier,
        baud: 1200.0,
        len,
        amp: 0.3,
        complex,
        seed,
    };
    sa_core::Signal::new(
        sa_gen::add_awgn(&sa_gen::shaped(&p), 25.0, seed + 1),
        8000.0,
        "t",
    )
}

fn win(carrier: f64, br: f64) -> PhasePlaneWin {
    let mut sh = Shared::default();
    sh.set_br(br);
    sh.set_sc(carrier);
    let mut w = PhasePlaneWin::new(
        7,
        DocId(1),
        "t".into(),
        Selection::default(),
        &SignalParams::default(),
        &sh,
        0.0,
    );
    (w.params.carrier, w.params.br) = (carrier, br);
    w
}

fn run_previews(w: &mut PhasePlaneWin, s: &sa_core::Signal, actions: &[PpAction]) -> usize {
    let mut n = 0;
    for a in actions {
        if let PpAction::Preview(p) = a {
            n += 1;
            match sa_analysis::isd_view::compute(s, &w.sel, p, &sa_dsp::no_progress) {
                Ok(v) => w.set_preview(v),
                Err(e) => w.preview_failed(Some(e.to_string())),
            }
        }
    }
    n
}

/// One drawn step (a frame, a click or events); live-graph jobs run at once, a demodulation
/// "ends" at once. Returns the actions.
fn step(
    h: &mut Harness,
    w: &mut PhasePlaneWin,
    s: &sa_core::Signal,
    ev: Vec<Event>,
    click: Option<Pos2>,
) -> Vec<PpAction> {
    let mut acts = Vec::new();
    let mut f = |ui: &mut egui::Ui| acts.extend(w.ui(ui, &SignalParams::default(), &[]));
    match click {
        Some(p) => h.click(p, PointerButton::Primary, &mut f),
        None => h.frame(ev, &mut f),
    }
    if acts.contains(&PpAction::Demod) {
        w.computing = false;
    }
    if acts.contains(&PpAction::Spectrum) {
        w.sp_computing = false;
    }
    run_previews(w, s, &acts);
    acts
}

fn previews(a: &[PpAction]) -> Vec<IsdViewParams> {
    a.iter()
        .filter_map(|a| match a {
            PpAction::Preview(p) => Some(*p),
            _ => None,
        })
        .collect()
}

/// The strongest line of the live graph between display frequencies `lo` and `hi`.
fn live_line(w: &PhasePlaneWin, lo: f64, hi: f64) -> f64 {
    let v = w.preview.as_ref().unwrap();
    let off = v.axis_offset();
    let s = &v.spec;
    let k = (0..s.db.len())
        .filter(|&k| (lo..=hi).contains(&(s.freq(k) + off)))
        .max_by(|&a, &b| s.db[a].total_cmp(&s.db[b]))
        .unwrap();
    s.freq(k) + off
}

/// Screen x of display frequency `f` in the default (full) X^N view centred on N·Carrier.
fn xn_x(w: &PhasePlaneWin, f: f64) -> f32 {
    let v = w.preview.as_ref().unwrap();
    let n = match v.params.mode {
        ViewMode::Xn(n) => f64::from(n),
        ViewMode::Am => unreachable!(),
    };
    let half = v.spec.df * v.spec.db.len() as f64 / 2.0;
    let centre = n * w.params.carrier;
    let r = w.graph_rect;
    r.left() + ((f - (centre - half)) / (2.0 * half)) as f32 * r.width()
}

fn settle(h: &mut Harness, w: &mut PhasePlaneWin, s: &sa_core::Signal) {
    for _ in 0..3 {
        let _ = step(h, w, s, Vec::new(), None);
    }
}

/// P-39 drawn: a click on the X^4 line (I/Q, negative carrier) sets Carrier = F / 4; the
/// re-computed graph then has its line under the fixed red centre cursor (the centre of the
/// plot), and the blue cursors are at N·Carrier ± BR.
#[test]
fn drawn_xn_click_moves_the_line_under_the_centre() {
    let s = shaped(sa_gen::Constellation::Qpsk, -640.0, 40_000, true, 3);
    let mut w = win(-610.0, 1200.0);
    (w.isd.params.am, w.isd.params.xn) = (false, true);
    w.isd.params.degree = 4;
    let mut h = Harness::new();
    settle(&mut h, &mut w, &s);
    let df = w.preview.as_ref().unwrap().spec.df;
    let l = live_line(&w, -4.0 * 610.0 - 3000.0, -4.0 * 610.0 + 3000.0);
    assert!((l + 2560.0).abs() <= df, "line {l}");
    let r = w.graph_rect;
    // The line is 120 Hz left of the centre on the screen.
    let x = xn_x(&w, l);
    assert!(x < r.center().x - 2.0, "x {x} centre {}", r.center().x);
    let _ = step(
        &mut h,
        &mut w,
        &s,
        Vec::new(),
        Some(Pos2::new(x + 1.0, r.center().y)),
    );
    let c = w.params.carrier;
    assert!(
        (c + 640.0).abs() <= df / 4.0,
        "carrier {c} (df/4 {})",
        df / 4.0
    );
    settle(&mut h, &mut w, &s);
    let v = w.preview.clone().unwrap();
    assert_eq!(v.params.carrier, c, "re-computed at the new carrier");
    let l2 = live_line(&w, 4.0 * c - 3000.0, 4.0 * c + 3000.0);
    assert!((l2 - 4.0 * c).abs() <= v.spec.df, "line {l2}");
    let x2 = xn_x(&w, l2);
    assert!(
        (x2 - r.center().x).abs() <= 1.5,
        "line at x {x2}, centre cursor at {}",
        r.center().x
    );
    // The blue cursors: N·Carrier ± BR are inside the default view (BR 1200 < Fs/2).
    for f in [4.0 * c - w.params.br, 4.0 * c + w.params.br] {
        let xb = xn_x(&w, f);
        assert!(r.x_range().contains(xb), "blue cursor at {f} off the plot");
    }
}

/// P-38 drawn: a click at the left edge of the AM graph (next to 0 Hz) never takes a line
/// below AM_MIN_BINS (DC leakage); one on the Br line sets BR within a bin.
///
/// Note: at the default zoom the ±5 px snap spans ~±33 Hz (~34 bins), so such a click may
/// still set BR to the strongest noise bin a few tens of Hz up (reported as an observation:
/// the 3-bin guard only holds for the line itself, P-38 wording).
#[test]
fn drawn_am_click_near_dc_is_not_a_br() {
    let s = shaped(sa_gen::Constellation::Bpsk, 1800.0, 40_000, false, 4);
    let mut w = win(1800.0, 777.0);
    (w.isd.params.am, w.isd.params.xn) = (true, false);
    let mut h = Harness::new();
    settle(&mut h, &mut w, &s);
    let r = w.graph_rect;
    let df = w.preview.as_ref().unwrap().spec.df;
    let _ = step(
        &mut h,
        &mut w,
        &s,
        Vec::new(),
        Some(Pos2::new(r.left() + 1.0, r.center().y)),
    );
    assert!(
        w.params.br == 777.0 || w.params.br >= sa_analysis::isd_view::AM_MIN_BINS * df,
        "a DC-leakage bin gave BR {}",
        w.params.br
    );
    eprintln!("AM click at the left edge: BR {} (df {df})", w.params.br);
    let v = w.preview.clone().unwrap();
    let full = v.spec.df * v.spec.db.len() as f64;
    let x = r.left() + (1200.0 / full) as f32 * r.width();
    let _ = step(
        &mut h,
        &mut w,
        &s,
        Vec::new(),
        Some(Pos2::new(x + 2.0, r.center().y)),
    );
    assert!(
        (w.params.br - 1200.0).abs() <= v.spec.df,
        "BR {}",
        w.params.br
    );
}

/// P-37 drawn: the right arrow of the time bar steps the window to the end of the record
/// (and no further); the left arrow steps back.
#[test]
fn time_bar_steps_to_the_end_of_the_record() {
    let len = 30_000usize;
    let s = shaped(sa_gen::Constellation::Bpsk, 1800.0, len, false, 5);
    let mut w = win(1800.0, 1200.0);
    w.isd.params.blocks = 20;
    let mut h = Harness::new();
    settle(&mut h, &mut w, &s);
    assert_eq!(w.preview.as_ref().unwrap().window, (0, 10_240));
    let r = w.graph_rect;
    let right = Pos2::new(
        r.right() - ui_kit::BAR / 2.0,
        r.bottom() + ui_kit::BAR / 2.0,
    );
    let left = Pos2::new(r.left() + ui_kit::BAR / 2.0, r.bottom() + ui_kit::BAR / 2.0);
    let mut last = w.preview.as_ref().unwrap().window;
    let mut clicks = 0;
    loop {
        let _ = step(&mut h, &mut w, &s, Vec::new(), Some(right));
        let _ = step(&mut h, &mut w, &s, Vec::new(), None);
        let now = w.preview.as_ref().unwrap().window;
        assert!(now.0 >= last.0 && now.1 <= len, "{now:?}");
        clicks += 1;
        if now == last {
            break;
        }
        last = now;
        assert!(clicks < 40, "the bar never reached the end: {now:?}");
    }
    assert_eq!(
        last,
        (len - 10_240, len),
        "the last window ends at the record end"
    );
    // A click at the end does not run past it, nor ask again and again.
    let a = step(&mut h, &mut w, &s, Vec::new(), Some(right));
    assert!(previews(&a).len() <= 1, "{a:?}");
    assert!(
        w.view_start().unwrap_or(0) <= len - 10_240,
        "{:?}",
        w.view_start()
    );
    // Back.
    let _ = step(&mut h, &mut w, &s, Vec::new(), Some(left));
    let _ = step(&mut h, &mut w, &s, Vec::new(), None);
    let now = w.preview.as_ref().unwrap().window;
    assert!(now.0 < last.0, "left arrow: {now:?}");
}

/// After Auto, a click on the corrector's spectrum does nothing; a zoom then ✕ gives the full
/// view back.
#[test]
fn corrector_spectrum_is_not_clickable_and_zoom_resets() {
    let s = shaped(sa_gen::Constellation::Bpsk, 1800.0, 40_000, false, 6);
    let mut w = win(1800.0, 1200.0);
    w.isd.params.degree = 2;
    let mut h = Harness::new();
    settle(&mut h, &mut w, &s);
    // Zoom (pinch over the live graph), then ✕.
    let r = w.graph_rect;
    let _ = step(
        &mut h,
        &mut w,
        &s,
        vec![Event::PointerMoved(r.center()), Event::Zoom(2.0)],
        None,
    );
    assert!(w.fviews[1].is_some(), "{:?}", w.fviews);
    let x = Pos2::new(r.right() - 13.0, r.top() + 13.0);
    let _ = step(&mut h, &mut w, &s, Vec::new(), Some(x));
    assert!(
        w.fviews[1].is_none(),
        "✕ did not reset the view: {:?}",
        w.fviews
    );
    // The corrector's spectrum, as the app sets it after an Auto result.
    let v = w.preview.clone().unwrap();
    w.isd.view.spectrum = Some(Arc::new((v.spec.clone(), [0.0; 3])));
    w.show_corr = true;
    let before = (w.params.carrier, w.params.br);
    let a = step(&mut h, &mut w, &s, Vec::new(), Some(r.center()));
    assert_eq!((w.params.carrier, w.params.br), before);
    assert!(previews(&a).is_empty(), "{a:?}");
    assert!(w.show_corr);
    // The time bar leaves the corrector's spectrum for the live graph.
    let right = Pos2::new(
        r.right() - ui_kit::BAR / 2.0,
        r.bottom() + ui_kit::BAR / 2.0,
    );
    let a = step(&mut h, &mut w, &s, Vec::new(), Some(right));
    let _ = step(&mut h, &mut w, &s, Vec::new(), None);
    assert!(!w.show_corr, "the time bar must show the live graph");
    let _ = a;
    assert!(w.view_start().is_some_and(|s| s > 0));
}

/// Clicks on the drawn graph during a Start run are ignored.
#[test]
fn drawn_click_during_start_is_ignored() {
    let s = shaped(sa_gen::Constellation::Bpsk, 1800.0, 40_000, false, 8);
    let mut w = win(1790.0, 1100.0);
    (w.isd.params.am, w.isd.params.xn) = (true, false);
    let mut h = Harness::new();
    settle(&mut h, &mut w, &s);
    w.press_start();
    w.computing = true; // the run's demodulation goes on
    let r = w.graph_rect;
    let v = w.preview.clone().unwrap();
    let full = v.spec.df * v.spec.db.len() as f64;
    let x = r.left() + (1200.0 / full) as f32 * r.width();
    let mut f = |ui: &mut egui::Ui| {
        let _ = w.ui(ui, &SignalParams::default(), &[]);
    };
    h.click(Pos2::new(x, r.center().y), PointerButton::Primary, &mut f);
    assert_eq!(w.params.br, 1100.0, "a click during Start set BR");
    assert_eq!(w.params.carrier, 1790.0);
}

/// One live-graph job at a time: a change while one runs is asked for when it ends, with the
/// latest values (no lost update).
#[test]
fn change_while_a_job_runs_is_asked_for_after_it() {
    let s = shaped(sa_gen::Constellation::Qpsk, 1800.0, 60_000, false, 9);
    let mut w = win(1800.0, 1200.0);
    w.isd.params.degree = 4;
    let ctx = egui::Context::default();
    let frame = |w: &mut PhasePlaneWin| {
        let mut acts = Vec::new();
        let out = ctx.run_ui(Default::default(), |ui| {
            acts = w.ui(ui, &SignalParams::default(), &[]);
        });
        out.drop_without_applying_deltas();
        if acts.contains(&PpAction::Demod) {
            w.computing = false;
        }
        acts
    };
    // First request, not answered yet.
    let a = frame(&mut w);
    assert_eq!(previews(&a).len(), 1);
    assert!(w.pv_computing);
    // Two edits while it runs: nothing new asked for.
    w.isd.params.blocks = 10;
    assert!(previews(&frame(&mut w)).is_empty());
    w.isd.params.degree = 8;
    assert!(previews(&frame(&mut w)).is_empty());
    // The first job ends (with its old parameters).
    let old = previews(&a)[0];
    w.set_preview(sa_analysis::isd_view::compute(&s, &w.sel, &old, &sa_dsp::no_progress).unwrap());
    // Next frame: the latest values.
    let p = previews(&frame(&mut w));
    assert_eq!(p.len(), 1);
    assert_eq!((p[0].mode, p[0].blocks), (ViewMode::Xn(8), 10));
    // A cancelled job (no message): the window does not stay "computing".
    w.preview_failed(None);
    assert!(!w.pv_computing);
    assert!(w.stale_note().is_none(), "a cancellation is no failure");
}

/// "AM + X^N combined" shows the X^N graph; X^N needs a finite carrier, AM does not.
#[test]
fn combined_mode_and_carrier_edge() {
    let mut w = win(1800.0, 1200.0);
    (w.isd.params.am, w.isd.params.xn) = (true, true);
    w.isd.params.degree = 4;
    assert_eq!(w.wanted_preview().unwrap().mode, ViewMode::Xn(4));
    (w.isd.params.am, w.isd.params.xn) = (true, false);
    w.params.carrier = f64::INFINITY;
    let p = w.wanted_preview().unwrap();
    assert_eq!((p.mode, p.carrier), (ViewMode::Am, 0.0));
    // Degree beyond the range is clamped (N ≤ 32).
    (w.isd.params.am, w.isd.params.xn) = (false, true);
    w.params.carrier = 1000.0;
    w.isd.params.degree = 1000;
    assert_eq!(w.wanted_preview().unwrap().mode, ViewMode::Xn(32));
    w.isd.params.degree = 0;
    assert_eq!(w.wanted_preview().unwrap().mode, ViewMode::Xn(1));
}

/// Sessions: the time position round-trips through JSON; restored onto a shorter record it
/// is clamped (no panic), and the graph is re-computed after the restore.
#[test]
fn session_round_trip_and_restore_onto_a_shorter_record() {
    let long = shaped(sa_gen::Constellation::Bpsk, 1800.0, 80_000, false, 10);
    let mut w = win(1800.0, 1200.0);
    w.isd.params.degree = 2;
    w.isd.params.blocks = 20;
    let mut h = Harness::new();
    settle(&mut h, &mut w, &long);
    w.set_view_start(Some(55_000));
    settle(&mut h, &mut w, &long);
    assert_eq!(w.preview.as_ref().unwrap().window, (55_000, 65_240));
    let st = w.session_state();
    let text = serde_json::to_string(&st).unwrap();
    let back: PpState = serde_json::from_str(&text).unwrap();
    assert_eq!(back.view_start, Some(55_000));
    // Restored into a window on the same record: the same window after the first frame.
    let mut w2 = win(1000.0, 600.0);
    w2.restore_session(&back);
    let mut h2 = Harness::new();
    settle(&mut h2, &mut w2, &long);
    assert_eq!(w2.preview.as_ref().unwrap().window, (55_000, 65_240));
    // Restored onto a shorter record: clamped to its last window.
    let short = shaped(sa_gen::Constellation::Bpsk, 1800.0, 30_000, false, 11);
    let mut w3 = win(1000.0, 600.0);
    w3.restore_session(&back);
    let mut h3 = Harness::new();
    settle(&mut h3, &mut w3, &short);
    assert_eq!(
        w3.preview.as_ref().unwrap().window,
        (30_000 - 10_240, 30_000)
    );
    // A restore in an open window re-computes even with equal parameters.
    let a = {
        w.restore_session(&back);
        step(&mut h, &mut w, &long, Vec::new(), None)
    };
    assert_eq!(previews(&a).len(), 1, "{a:?}");
}
