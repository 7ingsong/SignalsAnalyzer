//! GitHub #26 follow-ups from the comparison with SA 6.2.6.7 (STANAG 4285 recording): the
//! upper graph's time bar keeps its position after a drag and through Mode / N / Blocks.

use super::*;
use crate::ui_kit::harness::Harness;
use eframe::egui::{Event, PointerButton};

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
        seed: 5,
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
    w.life = false;
    w
}

/// The jobs of a frame. `defer_preview`: a live-graph job "runs" until the next call (as a
/// background job does during a drag), else it ends at once.
struct Jobs {
    pending: Option<IsdViewParams>,
}

impl Jobs {
    fn run(&mut self, w: &mut PhasePlaneWin, s: &sa_core::Signal, acts: &[PpAction], defer: bool) {
        if let Some(p) = self.pending.take() {
            w.set_preview(
                sa_analysis::isd_view::compute(s, &w.sel, &p, &sa_dsp::no_progress).unwrap(),
            );
        }
        for a in acts {
            match a {
                PpAction::Preview(p) if defer => self.pending = Some(*p),
                PpAction::Preview(p) => w.set_preview(
                    sa_analysis::isd_view::compute(s, &w.sel, p, &sa_dsp::no_progress).unwrap(),
                ),
                PpAction::Demod => w.computing = false,
                PpAction::Spectrum => w.sp_computing = false,
                _ => {}
            }
        }
    }
}

fn frame(h: &mut Harness, w: &mut PhasePlaneWin, ev: Vec<Event>) -> Vec<PpAction> {
    let mut acts = Vec::new();
    h.frame(ev, &mut |ui| {
        acts.extend(w.ui(ui, &SignalParams::default(), &[]))
    });
    acts
}

/// Drag the time bar's thumb by `dx` px in `steps` moves, then release; every frame's jobs
/// run (deferred by one frame when `defer`).
fn drag_thumb(
    h: &mut Harness,
    w: &mut PhasePlaneWin,
    s: &sa_core::Signal,
    j: &mut Jobs,
    dx: f32,
    steps: usize,
    defer: bool,
) {
    let r = w.graph_rect;
    let y = r.bottom() + ui_kit::BAR / 2.0;
    // The thumb at the start of the track (just right of the left arrow).
    let (s0, e0) = w.upper_window().unwrap();
    let range = w.preview.as_ref().unwrap().range;
    let track = r.width() - 2.0 * ui_kit::BAR;
    let x0 = r.left()
        + ui_kit::BAR
        + ((s0 - range.0) as f32 + (e0 - s0) as f32 / 2.0) / (range.1 - range.0) as f32 * track;
    let mut p = Pos2::new(x0, y);
    let a = frame(h, w, vec![Event::PointerMoved(p)]);
    j.run(w, s, &a, defer);
    let a = frame(
        h,
        w,
        vec![Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed: true,
            modifiers: Default::default(),
        }],
    );
    j.run(w, s, &a, defer);
    for _ in 0..steps {
        p.x += dx / steps as f32;
        let a = frame(h, w, vec![Event::PointerMoved(p)]);
        j.run(w, s, &a, defer);
    }
    let a = frame(
        h,
        w,
        vec![Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Default::default(),
        }],
    );
    j.run(w, s, &a, defer);
}

#[test]
fn time_bar_keeps_its_position_after_a_drag_and_through_n_blocks_mode() {
    let s = bpsk(160_000);
    let mut w = win();
    w.isd.params.degree = 2;
    let mut h = Harness::new();
    let mut j = Jobs { pending: None };
    for _ in 0..3 {
        let a = frame(&mut h, &mut w, Vec::new());
        j.run(&mut w, &s, &a, false);
    }
    assert_eq!(w.preview.as_ref().unwrap().window.0, 0);
    for defer in [false, true] {
        drag_thumb(&mut h, &mut w, &s, &mut j, 120.0, 8, defer);
        let after = w.view_start().expect("moved");
        assert!(after > 10_000, "{after}");
        for _ in 0..6 {
            let a = frame(&mut h, &mut w, Vec::new());
            j.run(&mut w, &s, &a, defer);
        }
        assert_eq!(w.view_start(), Some(after), "defer {defer}");
        assert_eq!(w.preview.as_ref().unwrap().window.0, after, "defer {defer}");
        assert_eq!(w.upper_window().unwrap().0, after);
        // Back to the start for the next round.
        w.set_view_start(None);
        for _ in 0..3 {
            let a = frame(&mut h, &mut w, Vec::new());
            j.run(&mut w, &s, &a, false);
        }
    }
    // N, Blocks and Mode keep the time position.
    drag_thumb(&mut h, &mut w, &s, &mut j, 150.0, 6, false);
    let at = w.view_start().unwrap();
    for change in 0..3 {
        match change {
            0 => w.isd.params.degree = 4,
            1 => w.isd.params.blocks = 20,
            _ => (w.isd.params.am, w.isd.params.xn) = (true, false),
        }
        for _ in 0..4 {
            let a = frame(&mut h, &mut w, Vec::new());
            j.run(&mut w, &s, &a, false);
        }
        assert_eq!(w.view_start(), Some(at), "change {change}");
        assert_eq!(w.preview.as_ref().unwrap().window.0, at, "change {change}");
    }
}

/// PSK-8 1200 Bd at 1800 Hz, 8 kHz, 25 dB.
fn psk8(len: usize) -> sa_core::Signal {
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Psk8,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1200.0,
        len,
        amp: 0.3,
        complex: false,
        seed: 8,
    });
    sa_core::Signal::new(sa_gen::add_awgn(&x, 25.0, 9), SR, "t")
}

fn demod(w: &PhasePlaneWin, s: &sa_core::Signal) -> phaseplane::DemodResult {
    phaseplane::demodulate(s, &w.demod_sel(), &w.params, &sa_dsp::no_progress).unwrap()
}

/// n-Ary changed (PSK-2 → 8) while a result of the old one is shown: the plane's label says
/// the new constellation at once (demodulating…), the ISD hint of the old decisions goes
/// away, and the new result is PSK-8, locked, without the hint.
#[test]
fn n_ary_change_updates_the_label_and_drops_a_stale_hint() {
    let s = psk8(40_000);
    let mut w = win();
    w.params.rrc = Some(0.35);
    w.clock_known = true;
    assert_eq!(w.params.n_ary, 2, "SA's default");
    let r = demod(&w, &s);
    w.set_result(r);
    let r = w.result.clone().unwrap();
    assert_eq!(w.plane_label(&r), "PSK-2");
    // The old decisions may or may not ask for the corrector; after the change they do not.
    if let Some(t) = w.isd_hint_text() {
        assert!(t.contains("MER") && t.contains("noise cloud"), "{t}");
    }
    w.params.n_ary = 8;
    assert_eq!(w.plane_label(&r), "PSK-8 (demodulating…)");
    assert_eq!(w.isd_hint(), None);
    let r = demod(&w, &s);
    assert!(
        r.stats.carrier_locked,
        "PSK-8 locks, MER {}",
        r.stats.mer_db
    );
    w.set_result(r);
    let r = w.result.clone().unwrap();
    assert_eq!(w.plane_label(&r), "PSK-8");
    assert_eq!(w.isd_hint(), None, "locked: no hint");
}

/// A carrier change (a click on the upper graph) leaves the corrector's session stale: Auto
/// is not disabled any more but starts a new session with the new carrier (Reset + step).
#[test]
fn auto_after_a_carrier_change_starts_a_new_corrector() {
    let s = bpsk(40_000);
    let mut w = win();
    w.params.rrc = Some(0.35);
    let mut acts = Vec::new();
    w.press_auto(1, &mut acts);
    let Some(PpAction::Isd(IsdTask::NewStep(p))) = acts.first() else {
        panic!("{acts:?}");
    };
    assert_eq!(p.carrier, 1800.0);
    let mut ses =
        sa_analysis::isd::IsdSession::new(&s, &Selection::default(), p, &sa_dsp::no_progress)
            .unwrap();
    ses.step();
    let _ = w.isd_done(ses.clone(), IsdView::default(), false);
    assert!(!w.isd_needs_reset());
    // The click on the X^N line moves the carrier.
    w.params.carrier = 1803.0;
    assert!(w.isd_needs_reset());
    let mut acts = Vec::new();
    w.press_auto(1, &mut acts);
    let Some(PpAction::Isd(IsdTask::NewStep(p))) = acts.first() else {
        panic!("Auto must start afresh: {acts:?}");
    };
    assert_eq!(p.carrier, 1803.0);
    assert!(w.isd.session.is_none() && !w.isd_needs_reset());
    // The button is enabled with a stale session, and its click starts afresh.
    w.isd.busy = false;
    w.isd.session = Some(ses);
    assert!(w.isd_needs_reset());
    let mut h = Harness::new();
    crate::tour::set_active(&h.ctx, true);
    let mut j = Jobs { pending: None };
    for _ in 0..2 {
        let a = frame(&mut h, &mut w, Vec::new());
        j.run(&mut w, &s, &a, false);
    }
    let r = crate::tour::find_anchor(&h.ctx, "pp:isd", None).expect("Auto drawn");
    let mut acts = Vec::new();
    h.click(r.center(), PointerButton::Primary, &mut |ui| {
        acts.extend(w.ui(ui, &SignalParams::default(), &[]))
    });
    assert!(
        acts.iter()
            .any(|a| matches!(a, PpAction::Isd(IsdTask::NewStep(p)) if p.carrier == 1803.0)),
        "{acts:?}"
    );
}

/// SA's defaults for a new window; a session keeps the values it stored.
#[test]
fn new_windows_open_with_sa_defaults_sessions_keep_theirs() {
    let w = win();
    assert_eq!(w.params.n_ary, DEFAULT_N_ARY);
    assert_eq!(DEFAULT_N_ARY, 2);
    assert_eq!(w.params.rrc, None, "RRC filter off");
    assert!(w.continuous, "NonStop on");
    assert_eq!(w.params.passes, 2, "NonStop demodulates two passes");
    assert_eq!(w.tail, 2000);
    assert_eq!(w.brightness * CONTRAST_SCALE, 80.0, "Contrast 80");
    assert_eq!(DEFAULT_RRC_ALPHA, 0.5);
    // A document with an n-Ary keeps it.
    let p = SignalParams {
        n_ary: Some(8),
        ..SignalParams::default()
    };
    let w8 = PhasePlaneWin::new(
        2,
        DocId(1),
        "t".into(),
        Selection::default(),
        &p,
        &Shared::default(),
        0.0,
    );
    assert_eq!(w8.params.n_ary, 8);
    // An older session with the old defaults restores them.
    let mut old = win();
    old.params.n_ary = 4;
    old.params.rrc = Some(0.35);
    old.params.passes = 1;
    old.continuous = false;
    old.tail = 1000;
    let st = old.session_state();
    let mut w2 = win();
    w2.restore_session(&st);
    assert_eq!(w2.params.n_ary, 4);
    assert_eq!(w2.params.rrc, Some(0.35));
    assert!(!w2.continuous);
    assert_eq!(w2.params.passes, 1);
    assert_eq!(w2.tail, 1000);
}

/// 8 Gaussian clusters on the unit circle (σ per axis), `n` points.
fn clusters(n: usize, sigma: f32) -> Vec<Complex32> {
    let mut seed = 12345u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 / (1u64 << 53) as f64) as f32
    };
    (0..n)
        .map(|k| {
            let a = (k % 8) as f32 * std::f32::consts::FRAC_PI_4;
            // Box-Muller.
            let (u1, u2) = (rnd().max(1e-9), rnd());
            let r = (-2.0 * u1.ln()).sqrt() * sigma;
            let t = std::f32::consts::TAU * u2;
            Complex32::new(a.cos() + r * t.cos(), a.sin() + r * t.sin())
        })
        .collect()
}

/// Pixel index → plane point for `density_image(.., range, size, ..)`.
fn at(i: usize, range: f32, size: usize) -> Complex32 {
    let s = size as f32;
    let (x, y) = ((i % size) as f32, (i / size) as f32);
    Complex32::new(
        ((x + 0.5) / s * 2.0 - 1.0) * range,
        (1.0 - (y + 0.5) / s * 2.0) * range,
    )
}

/// The strongly lit pixels (t ≥ 0.5 of the colour ramp) and all lit ones.
fn lit(img: &egui::ColorImage) -> (Vec<usize>, Vec<usize>) {
    let mut strong = Vec::new();
    let mut any = Vec::new();
    for (i, c) in img.pixels.iter().enumerate() {
        if c.a() == 0 {
            continue;
        }
        any.push(i);
        if c.g() >= 227 {
            strong.push(i);
        }
    }
    (strong, any)
}

/// An accumulated PSK-8 run (80 000 symbols, a noisy channel) stays 8 clusters at the
/// default Contrast — not a solid disc — and a live view of 2000 points is bright.
#[test]
fn density_keeps_eight_clusters_and_a_bright_live_view() {
    let (range, size) = (1.6f32, TEX);
    let ideal: Vec<Complex32> = (0..8)
        .map(|k| Complex32::from_polar(1.0, k as f32 * std::f32::consts::FRAC_PI_4))
        .collect();
    let near = |z: Complex32, r: f32| ideal.iter().any(|p| (z - p).norm() < r);
    let img = density_image(&clusters(80_000, 0.09), range, size, 1.0);
    let (strong, any) = lit(&img);
    assert!(!strong.is_empty());
    let inside = strong
        .iter()
        .filter(|&&i| near(at(i, range, size), 0.22))
        .count();
    assert!(
        inside as f64 >= 0.97 * strong.len() as f64,
        "bright pixels off the clusters: {inside} of {}",
        strong.len()
    );
    for p in &ideal {
        assert!(
            strong
                .iter()
                .any(|&i| (at(i, range, size) - p).norm() < 0.1),
            "cluster {p} not bright"
        );
    }
    // Between the clusters on the circle (22.5° off) the image is dark or dim.
    for k in 0..8 {
        let z = Complex32::from_polar(1.0, (k as f32 + 0.5) * std::f32::consts::FRAC_PI_4);
        let x = ((z.re / range + 1.0) * 0.5 * size as f32) as usize;
        let y = ((1.0 - z.im / range) * 0.5 * size as f32) as usize;
        let c = img.pixels[y * size + x];
        assert!(c.a() == 0 || c.g() < 200, "gap {k} lit: {c:?}");
    }
    assert!(
        any.len() > strong.len() * 2,
        "the fringes are still drawn (dim)"
    );
    // Live: 2000 points of the same run are bright single points.
    let img = density_image(&clusters(2000, 0.09), range, size, 1.0);
    let (strong, any) = lit(&img);
    assert!(
        strong.len() as f64 >= 0.8 * any.len() as f64,
        "{} of {}",
        strong.len(),
        any.len()
    );
}

/// A cancelled live-graph job (Jobs window, another job of the window) is asked for again,
/// and a superseded job's late result does not put the graph back to the old window.
#[test]
fn time_bar_survives_a_cancelled_and_a_late_live_graph_job() {
    let s = bpsk(160_000);
    let mut w = win();
    w.isd.params.degree = 2;
    let mut h = Harness::new();
    let mut j = Jobs { pending: None };
    for _ in 0..3 {
        let a = frame(&mut h, &mut w, Vec::new());
        j.run(&mut w, &s, &a, false);
    }
    let old = w.preview.as_ref().unwrap().params;
    // Move the window; its job is cancelled before it ends.
    w.set_view_start(Some(40_000));
    let a = frame(&mut h, &mut w, Vec::new());
    assert!(
        a.iter()
            .any(|a| matches!(a, PpAction::Preview(p) if p.start == 40_000))
    );
    w.preview_failed(None);
    // Asked again on the next frame, and the graph follows the bar.
    let a = frame(&mut h, &mut w, Vec::new());
    assert!(
        a.iter()
            .any(|a| matches!(a, PpAction::Preview(p) if p.start == 40_000)),
        "a cancelled graph is asked for again"
    );
    // The old job's result arrives late: ignored, the current one is still awaited.
    w.set_preview(sa_analysis::isd_view::compute(&s, &w.sel, &old, &sa_dsp::no_progress).unwrap());
    assert!(w.pv_computing);
    j.run(&mut w, &s, &a, false);
    assert_eq!(w.preview.as_ref().unwrap().window.0, 40_000);
    for _ in 0..3 {
        let a = frame(&mut h, &mut w, Vec::new());
        j.run(&mut w, &s, &a, false);
    }
    assert_eq!(w.preview.as_ref().unwrap().window.0, 40_000);
    assert_eq!(w.upper_window().unwrap().0, 40_000);
}

/// After `Auto` the run goes on where it was; a corrected result shorter than that position
/// starts from the beginning instead of ending at once (P-49).
#[test]
fn resume_past_a_shorter_corrected_result_starts_from_the_beginning() {
    let s = bpsk(40_000);
    let mut w = win();
    w.life = true;
    let r = demod(&w, &s);
    let n = r.symbols.len() as f64;
    for (resume, want) in [(n / 2.0, n / 2.0), (n, 0.0), (n + 500.0, 0.0)] {
        w.dirty = false;
        w.computing = false;
        w.playing = true;
        w.restart_on_result = true;
        w.resume_pos = Some(resume);
        w.set_result(r.clone());
        assert!(w.playing, "{resume}");
        assert_eq!(w.pos, want, "resume at {resume} of {n}");
        assert_eq!(w.resume_pos, None);
    }
}
