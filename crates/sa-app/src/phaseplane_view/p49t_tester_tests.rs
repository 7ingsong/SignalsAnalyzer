//! Tester, P-49 / P-53 (GitHub #26) on the window alone: what the end of a corrector job does
//! to the run in the cases the app tests do not reach (a `Run segment` run, a paused run, a
//! cancelled or failed job, Break between `Auto` and the job's end, Auto while the corrector
//! runs), and the density plane on degenerate inputs (empty, one point, a hot pixel among
//! single hits, NaN / ∞ points, odd brightness values).

use super::*;
use crate::ui_kit::harness::Harness;
use eframe::egui::PointerButton;

const SR: f64 = 8000.0;

fn bpsk(len: usize) -> sa_core::Signal {
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Bpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1200.0,
        len,
        amp: 0.3,
        complex: false,
        seed: 15,
    });
    sa_core::Signal::new(x, SR, "t")
}

fn win() -> PhasePlaneWin {
    let mut sh = Shared::default();
    sh.set_br(1200.0);
    sh.set_sc(1800.0);
    let mut w = PhasePlaneWin::new(
        1,
        DocId(1),
        "t".into(),
        Selection::default(),
        &SignalParams::default(),
        &sh,
        0.0,
    );
    (w.params.carrier, w.params.br) = (1800.0, 1200.0);
    w.life = true;
    w
}

/// `Auto` pressed on `w`; the corrector's session after one step on `s` (what the job
/// returns).
fn auto_and_step(w: &mut PhasePlaneWin, s: &sa_core::Signal) -> sa_analysis::isd::IsdSession {
    let mut acts = Vec::new();
    w.press_auto(1, &mut acts);
    let p = match acts.as_slice() {
        [PpAction::Isd(IsdTask::NewStep(p))] => *p,
        [PpAction::Isd(IsdTask::Step)] => *w.isd.session.as_ref().unwrap().params(),
        a => panic!("Auto: {a:?}"),
    };
    assert!(w.run_after_auto);
    w.isd.busy = true;
    let mut ses = match w.isd.session.clone() {
        Some(s) => s,
        None => {
            sa_analysis::isd::IsdSession::new(s, &Selection::default(), &p, &sa_dsp::no_progress)
                .unwrap()
        }
    };
    ses.step();
    ses
}

/// A run playing at `pos` (Life on).
fn playing_at(w: &mut PhasePlaneWin, s: &sa_core::Signal, pos: f64) {
    let r = phaseplane::demodulate(s, &w.demod_sel(), &w.params, &sa_dsp::no_progress).unwrap();
    w.set_result(r);
    w.press_start();
    w.dirty = false;
    w.restart_on_result = false;
    w.set_pos(pos);
    assert!(w.playing && w.track_run);
}

/// A run on a `Run segment` part goes on from its position after Auto (P-55: the corrected
/// signal covers the part being run); a segment changed since starts from the beginning.
#[test]
fn run_segment_keeps_its_position() {
    let s = bpsk(40_000);
    let mut w = win();
    playing_at(&mut w, &s, 700.0);
    // The shown result is of a segment.
    w.result_seg = Some((8000, 24_000));
    w.segment = Some((8000, 24_000));
    let ses = auto_and_step(&mut w, &s);
    assert!(!w.isd_done(ses, IsdView::default(), false));
    assert!(w.playing && w.track_run, "the run goes on");
    assert_eq!(w.pos(), 700.0, "a segment run goes on where it was");
    assert_eq!(w.resume_pos, Some(700.0));
    assert!(!w.run_after_auto);
    // Another segment set meanwhile: the run starts from its beginning.
    let mut w = win();
    playing_at(&mut w, &s, 700.0);
    w.result_seg = Some((8000, 24_000));
    w.segment = Some((4000, 24_000));
    let ses = auto_and_step(&mut w, &s);
    assert!(!w.isd_done(ses, IsdView::default(), false));
    assert_eq!(w.pos(), 0.0, "a new segment starts from the beginning");
    assert_eq!(w.resume_pos, None);
}

/// A paused run resumes at its position: Pause is off, the position is kept for the new
/// result.
#[test]
fn paused_run_resumes_at_its_position() {
    let s = bpsk(40_000);
    let mut w = win();
    playing_at(&mut w, &s, 900.0);
    assert!(w.press_pause());
    assert!(w.paused);
    let ses = auto_and_step(&mut w, &s);
    assert!(!w.isd_done(ses, IsdView::default(), false));
    assert!(w.playing && !w.paused, "a paused run resumes");
    assert_eq!(w.pos(), 900.0);
    assert_eq!(w.resume_pos, Some(900.0));
    assert!(
        w.dirty && w.restart_on_result,
        "the corrected signal is demodulated"
    );
}

/// A cancelled job (the corrector's Break, Stop in the status bar) keeps the taps it reached
/// (the session, the upper graph on the corrector's output) but starts no run, also after a
/// pending screenshot step sequence.
#[test]
fn cancelled_job_keeps_the_taps_and_starts_nothing() {
    let s = bpsk(40_000);
    let mut w = win();
    let ses = auto_and_step(&mut w, &s);
    let g0 = w.isd.generation;
    let taps = ses.taps().to_vec();
    w.isd_more_steps = 3;
    w.start_after_isd = true;
    assert!(
        !w.isd_done(ses, IsdView::default(), true),
        "no further step"
    );
    assert!(!w.isd.busy);
    assert_eq!(w.isd.session.as_ref().unwrap().taps(), &taps[..]);
    assert_eq!(w.isd.generation, g0 + 1);
    assert!(w.show_corr);
    assert!(
        !w.playing && !w.track_run,
        "no run after a stopped corrector"
    );
    assert!(!w.run_after_auto && !w.start_after_isd);
    assert_eq!(w.isd_more_steps, 0);
}

/// A failed step starts nothing, and a later job end without a new `Auto` does not start the
/// run the failed one would have.
#[test]
fn failed_step_starts_nothing_later_either() {
    let s = bpsk(40_000);
    let mut w = win();
    let ses = auto_and_step(&mut w, &s);
    w.isd_failed(Some("boom".into()));
    assert!(!w.isd.busy);
    assert_eq!(w.isd.error.as_deref(), Some("boom"));
    assert!(!w.run_after_auto);
    assert!(!w.playing && !w.track_run);
    // A job end that was not asked for by Auto (e.g. a late result).
    assert!(!w.isd_done(ses, IsdView::default(), false));
    assert!(!w.playing && !w.track_run, "no run without Auto");
    assert_eq!(w.isd.error, None);
}

/// Break of the run between `Auto` and the job's end: the corrector's result is taken, no
/// run starts; a new `Auto` afterwards starts one again.
#[test]
fn break_between_auto_and_its_end_then_auto_again() {
    let s = bpsk(40_000);
    let mut w = win();
    playing_at(&mut w, &s, 500.0);
    let ses = auto_and_step(&mut w, &s);
    let mut acts = Vec::new();
    w.press_break(&mut acts);
    assert!(!w.run_after_auto);
    assert!(!w.isd_done(ses, IsdView::default(), false));
    assert!(w.corr_on().is_some());
    assert!(!w.playing && !w.track_run, "Break: no run");
    // Auto again: the step continues the session, and this time the run starts (from 0:
    // nothing was playing).
    let ses = auto_and_step(&mut w, &s);
    assert!(!w.isd_done(ses, IsdView::default(), false));
    assert!(w.playing && w.track_run);
    assert_eq!(w.pos(), 0.0);
    assert_eq!(w.resume_pos, None);
}

/// Without a run `Auto` shows the training symbols during the step; with a run the plane
/// stays on the run. After the step the plane shows the run either way.
#[test]
fn training_symbols_only_without_a_run() {
    let s = bpsk(40_000);
    let mut w = win();
    w.isd.show = false;
    let ses = auto_and_step(&mut w, &s);
    assert!(w.isd.show, "no run: training symbols");
    w.isd_done(ses, IsdView::default(), false);
    assert!(!w.isd.show, "the run shows the corrected signal");
    playing_at(&mut w, &s, 300.0);
    w.isd.show = false;
    let ses = auto_and_step(&mut w, &s);
    assert!(!w.isd.show, "a running playback stays on the plane");
    w.isd_done(ses, IsdView::default(), false);
    assert!(w.playing && !w.isd.show);
}

/// Auto pressed again while the corrector runs: the button is disabled (no second job on the
/// same session), the run is not disturbed.
#[test]
fn auto_is_disabled_while_the_corrector_runs() {
    let s = bpsk(40_000);
    let mut w = win();
    w.life = false;
    let r = phaseplane::demodulate(&s, &w.demod_sel(), &w.params, &sa_dsp::no_progress).unwrap();
    w.set_result(r);
    let mut h = Harness::new();
    crate::tour::set_active(&h.ctx, true);
    let sp = SignalParams::default();
    for _ in 0..3 {
        h.frame(Vec::new(), &mut |ui| {
            let _ = w.ui(ui, &sp, &[]);
        });
        w.computing = false;
        w.sp_computing = false;
        w.pv_computing = false;
    }
    let b = crate::tour::find_anchor(&h.ctx, "pp:isd", None).expect("Auto drawn");
    // Not busy: a click asks for a step.
    let mut acts = Vec::new();
    h.click(b.center(), PointerButton::Primary, &mut |ui| {
        acts.extend(w.ui(ui, &sp, &[]))
    });
    assert!(
        acts.iter().any(|a| matches!(a, PpAction::Isd(_))),
        "{acts:?}"
    );
    // Busy: the second click does nothing.
    w.isd.busy = true;
    let mut acts = Vec::new();
    h.click(b.center(), PointerButton::Primary, &mut |ui| {
        acts.extend(w.ui(ui, &sp, &[]))
    });
    assert!(
        !acts.iter().any(|a| matches!(a, PpAction::Isd(_))),
        "Auto while busy: {acts:?}"
    );
}

/// n-Ary changed while the step runs and a run plays: the run goes on from its position with
/// the new constellation on the corrected signal; Auto then reads `Auto (new)` (the
/// corrector's session was made with the old n-Ary).
#[test]
fn n_ary_change_during_the_step() {
    let s = bpsk(40_000);
    let mut w = win();
    playing_at(&mut w, &s, 1200.0);
    let ses = auto_and_step(&mut w, &s);
    w.params.n_ary = 4;
    assert!(!w.isd_done(ses, IsdView::default(), false));
    assert!(w.playing && w.track_run);
    assert_eq!(w.resume_pos, Some(1200.0));
    assert!(
        w.isd_needs_reset(),
        "n-Ary changed since the corrector started"
    );
    let r = w.result.clone().unwrap();
    assert_eq!(w.plane_label(&r), "PSK-4 (demodulating…)");
}

/// SA's defaults also when the document's n-Ary is out of range: n-Ary 2.
#[test]
fn out_of_range_document_n_ary_gives_the_default() {
    let p = SignalParams {
        n_ary: Some(phaseplane::MAX_N_ARY + 1),
        ..SignalParams::default()
    };
    let w = PhasePlaneWin::new(
        3,
        DocId(1),
        "t".into(),
        Selection::default(),
        &p,
        &Shared::default(),
        0.0,
    );
    assert_eq!(w.params.n_ary, DEFAULT_N_ARY);
    assert_eq!(w.tail, DEFAULT_POINTS);
    assert!(w.continuous && w.params.passes == 2 && w.params.rrc.is_none());
}

// ---- P-53: the density plane on degenerate inputs ----

const RANGE: f32 = 1.6;

fn px(z: Complex32, size: usize) -> usize {
    let s = size as f32;
    let x = ((z.re / RANGE + 1.0) * 0.5 * s).floor() as usize;
    let y = ((1.0 - z.im / RANGE) * 0.5 * s).floor() as usize;
    y * size + x
}

fn lit(img: &egui::ColorImage) -> usize {
    img.pixels.iter().filter(|c| c.a() > 0).count()
}

/// "Brightness" of a lit pixel: the green channel climbs first, then red and blue.
fn level(c: Color32) -> u32 {
    c.r() as u32 + c.g() as u32 + c.b() as u32
}

#[test]
fn density_empty_and_out_of_range_points_draw_nothing() {
    let img = density_image(&[], RANGE, TEX, 1.0);
    assert_eq!(img.size, [TEX, TEX]);
    assert_eq!(lit(&img), 0);
    let bad = [
        Complex32::new(f32::NAN, 0.0),
        Complex32::new(0.0, f32::NAN),
        Complex32::new(f32::INFINITY, 0.0),
        Complex32::new(0.0, f32::NEG_INFINITY),
        Complex32::new(2.0 * RANGE, 0.0),
        Complex32::new(0.0, -2.0 * RANGE),
    ];
    assert_eq!(lit(&density_image(&bad, RANGE, TEX, 1.0)), 0);
    // A size-1 plane.
    let img = density_image(&[Complex32::new(0.1, 0.1)], RANGE, 1, 1.0);
    assert_eq!(lit(&img), 1);
}

/// One point is fully bright; brightness 0, negative, NaN and tiny still draw it (the floor),
/// ∞ does not overflow.
#[test]
fn density_single_point_and_odd_brightness() {
    let z = Complex32::new(0.5, -0.25);
    let img = density_image(&[z], RANGE, TEX, 1.0);
    assert_eq!(lit(&img), 1);
    let c = img.pixels[px(z, TEX)];
    // Full scale (the top of the ramp, within a rounding step).
    assert!(
        c.r() >= 254 && c.g() == 255 && c.b() >= 219,
        "full scale: {c:?}"
    );
    for b in [0.0, -3.0, f32::NAN, 1e-9, f32::INFINITY, f32::NEG_INFINITY] {
        let img = density_image(&[z], RANGE, TEX, b);
        assert_eq!(lit(&img), 1, "brightness {b}");
        let c = img.pixels[px(z, TEX)];
        assert!(
            c.a() == 255 && level(c) > 0,
            "brightness {b}: {c:?} invisible"
        );
    }
}

/// A sparse live view with one hot pixel (many symbols at the same place, e.g. a burst of
/// DC): the single hits stay bright (the 99th percentile ignores the hot pixel), and a pixel
/// hit once on an accumulated plane is still drawn (the floor).
#[test]
fn density_hot_pixel_does_not_darken_sparse_points() {
    let mut pts: Vec<Complex32> = (0..300)
        .map(|k| Complex32::from_polar(1.0, k as f32 * 0.0209))
        .collect();
    let hot = Complex32::new(0.0, 0.0);
    pts.extend(std::iter::repeat_n(hot, 50_000));
    let img = density_image(&pts, RANGE, TEX, 1.0);
    let single = img.pixels[px(pts[0], TEX)];
    assert!(single.g() == 255, "single hit dim: {single:?}");
    let c = img.pixels[px(hot, TEX)];
    assert!(
        c.r() >= 254 && c.g() == 255 && c.b() >= 219,
        "hot pixel saturated, not overflowing: {c:?}"
    );
    // Accumulated: 99 % of occupied pixels with 400 hits each, one stray single hit.
    let mut pts = Vec::new();
    for k in 0..200 {
        let z = Complex32::new(-1.0 + k as f32 * 0.01, 0.5);
        pts.extend(std::iter::repeat_n(z, 400));
    }
    let stray = Complex32::new(0.3, -1.2);
    pts.push(stray);
    let img = density_image(&pts, RANGE, TEX, 1.0);
    let c = img.pixels[px(stray, TEX)];
    assert!(c.a() == 255 && level(c) > 0, "the floor keeps it visible");
    assert!(
        level(c) < level(img.pixels[px(pts[0], TEX)]),
        "a single hit is dimmer than a cluster"
    );
}

/// More hits are never darker (monotonic scale) and higher brightness is never darker.
#[test]
fn density_is_monotonic_in_hits_and_brightness() {
    let mut pts = Vec::new();
    let cells: Vec<Complex32> = (1..=60)
        .map(|k| Complex32::new(-1.4 + k as f32 * 0.04, 0.0))
        .collect();
    for (k, &z) in cells.iter().enumerate() {
        pts.extend(std::iter::repeat_n(z, k + 1));
    }
    let mut prev_img: Option<egui::ColorImage> = None;
    for b in [0.25, 0.5, 1.0, 2.0, 4.0] {
        let img = density_image(&pts, RANGE, TEX, b);
        let lv: Vec<u32> = cells
            .iter()
            .map(|&z| level(img.pixels[px(z, TEX)]))
            .collect();
        assert!(
            lv.windows(2).all(|w| w[0] <= w[1]),
            "brightness {b}: {lv:?}"
        );
        if let Some(p) = &prev_img {
            for &z in &cells {
                assert!(level(img.pixels[px(z, TEX)]) >= level(p.pixels[px(z, TEX)]));
            }
        }
        prev_img = Some(img);
    }
}
