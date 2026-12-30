//! Workflow tests of U-13 (markers stay on screen when scrolling, fixed markers) and the
//! U-5 grabs on the plot's top / right edges, on the whole application in a headless egui
//! context with synthetic pointer events.

use super::*;
use crate::loader::LoadSource;
use crate::sonogram_view::SonoState;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2};
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);
const SR: f64 = 8000.0;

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
            screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, SCREEN)),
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

    fn button(&mut self, p: Pos2, button: PointerButton, pressed: bool) {
        self.frame(vec![Event::PointerButton {
            pos: p,
            button,
            pressed,
            modifiers: Modifiers::NONE,
        }]);
    }

    fn right_click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.button(p, PointerButton::Secondary, true);
        self.button(p, PointerButton::Secondary, false);
        self.frames(2);
    }

    /// Left-drag from `p0` to `p1` in steps, then a pause (one Undo step per drag).
    fn drag(&mut self, p0: Pos2, p1: Pos2) {
        self.frame(vec![Event::PointerMoved(p0)]);
        self.button(p0, PointerButton::Primary, true);
        for k in 1..=10 {
            let p = p0 + (p1 - p0) * (k as f32 / 10.0);
            self.frame(vec![Event::PointerMoved(p)]);
        }
        self.button(p1, PointerButton::Primary, false);
        self.frames(3);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
    }

    /// A wheel / trackpad gesture at `p` (scroll pans, Cmd zooms), run to its end.
    fn wheel(&mut self, p: Pos2, delta: egui::Vec2, modifiers: Modifiers) {
        self.frame(vec![Event::ModifiersChanged(modifiers)]);
        self.frame(vec![
            Event::PointerMoved(p),
            Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta,
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers,
            },
        ]);
        self.frames(30);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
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

    fn open(&mut self, path: &Path) -> DocId {
        let n = self.a.graph.len();
        self.a
            .start_load(path.to_path_buf(), LoadSource::Wav(ChannelSelection::LEFT));
        self.pump("open", |a| a.graph.len() == n + 1);
        *self.a.graph.ids().last().unwrap()
    }

    fn sel(&self, id: DocId) -> Selection {
        self.a.graph.get(id).unwrap().selection
    }

    fn set_sel(&mut self, id: DocId, s: Selection) {
        self.a.graph.get_mut(id).unwrap().selection = s;
    }

    fn range(&self, id: DocId) -> [f64; 4] {
        self.a.views[&id].sono.session_state().range.unwrap()
    }

    fn plot(&self, id: DocId) -> egui::Rect {
        self.a.views[&id].sono.last_plot()
    }

    fn set_range(&mut self, id: DocId, range: [f64; 4]) {
        self.a
            .views
            .get_mut(&id)
            .unwrap()
            .sono
            .restore_session(&SonoState {
                range: Some(range),
                ..Default::default()
            });
        self.frames(2);
    }

    /// Screen x of sample `s` in the sonogram of `id`.
    fn x_of(&self, id: DocId, s: usize) -> f32 {
        let plot = self.plot(id);
        let [t0, t1, ..] = self.range(id);
        plot.left() + ((s as f64 / SR - t0) / (t1 - t0)) as f32 * plot.width()
    }

    /// Markers set and committed (no pending Undo edit).
    fn settle_sel(&mut self, id: DocId, s: Selection) {
        self.set_sel(id, s);
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
    }

    fn set_on_screen(&mut self, on: bool) {
        let ctx = self.a.ctx.clone();
        self.a.choose_markers_on_screen(&ctx, on);
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u13-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A QPSK recording from sa-gen: 8 kHz, `len` samples.
fn wav(d: &Path, name: &str, seed: u64, len: usize) -> PathBuf {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1200.0,
        len,
        amp: 0.3,
        complex: false,
        seed,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 30.0, seed + 1);
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

/// U-13 (on, the default): a wheel pan moves both V markers by the panned time (dT kept,
/// screen place kept) without an Undo step; a zoom does not move them; off: they keep their
/// times. Marker drags stay undoable.
#[test]
fn pan_moves_markers_with_the_screen() {
    let d = tmp("pan");
    let mut r = Run::new();
    assert!(r.a.settings.markers_on_screen, "on by default");
    assert!(crate::plot_util::markers_on_screen(&r.a.ctx));
    let id = r.open(&wav(&d, "a.wav", 1, 80_000)); // 10 s
    r.frames(3);
    r.set_range(id, [2.0, 4.0, 0.0, 4000.0]);
    let orig = Selection::default()
        .with_time(20_000, 24_000)
        .with_freq(500.0, 900.0);
    r.settle_sel(id, orig);
    let depth = r.a.history.depth();
    let x0 = r.x_of(id, 20_000);
    let c = r.plot(id).center();
    r.wheel(c, egui::vec2(0.0, -200.0), Modifiers::NONE);
    let [t0, ..] = r.range(id);
    assert!(t0 > 2.1, "panned right: {t0}");
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(e - s, 4000, "dT kept");
    let moved = (t0 - 2.0) * SR;
    assert!(
        (s as f64 - 20_000.0 - moved).abs() <= 2.0,
        "moved by the pan: {s} vs {moved}"
    );
    assert!((r.x_of(id, s) - x0).abs() < 1.0, "same screen place");
    assert_eq!(r.sel(id).freq, orig.freq, "H markers untouched");
    assert_eq!(r.a.history.depth(), depth, "no Undo step from a pan");
    // A zoom (Cmd + wheel) keeps the markers at their samples.
    let before = r.sel(id);
    r.wheel(c, egui::vec2(0.0, 100.0), Modifiers::COMMAND);
    let [z0, z1, ..] = r.range(id);
    assert!((z1 - z0 - 2.0).abs() > 1e-3, "zoomed: {z0} {z1}");
    assert_eq!(r.sel(id), before, "zoom does not move markers");
    // A drag of a marker (by its ▼ triangle) is still one Undo step, and Undo brings back the
    // panned markers.
    let (s, e) = before.time.unwrap();
    let y = r.plot(id).top() + 4.0;
    r.drag(pos2(r.x_of(id, e), y), pos2(r.x_of(id, e) + 40.0, y));
    let dragged = r.sel(id).time.unwrap();
    assert_eq!(dragged.0, s);
    assert!(dragged.1 > e);
    assert_eq!(r.a.history.depth().0, depth.0 + 1, "the drag is one step");
    let ctx = r.a.ctx.clone();
    r.a.run_command(&ctx, Command::Undo);
    r.frames(2);
    assert_eq!(
        r.sel(id),
        before,
        "Undo: the markers before the drag (after the pan)"
    );
    // Off: the markers keep their times (old behaviour), remembered in the settings.
    r.set_on_screen(false);
    assert!(!r.a.settings.markers_on_screen);
    assert!(!crate::plot_util::markers_on_screen(&r.a.ctx));
    r.set_range(id, [2.0, 4.0, 0.0, 4000.0]);
    r.settle_sel(id, orig);
    r.wheel(c, egui::vec2(0.0, -200.0), Modifiers::NONE);
    assert!(r.range(id)[0] > 2.1, "panned");
    assert_eq!(r.sel(id), orig, "off: markers keep their times");
    r.set_on_screen(true);
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13: the scroll bar and a middle-drag pan the markers too; the pair stops at the end of
/// the record keeping dT.
#[test]
fn markers_stop_at_the_record_ends() {
    let d = tmp("clamp");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 2, 16_000)); // 2 s
    r.frames(3);
    r.set_range(id, [1.4, 1.9, 0.0, 4000.0]);
    r.settle_sel(id, Selection::default().with_time(14_500, 15_500));
    // Middle-drag to the left far: the view goes to the end (and past it), the pair stops.
    let c = r.plot(id).center();
    r.frame(vec![Event::PointerMoved(c)]);
    r.button(c, PointerButton::Middle, true);
    for k in 1..=10 {
        let p = c - egui::vec2(60.0 * k as f32, 0.0);
        r.frame(vec![Event::PointerMoved(p)]);
    }
    r.button(c - egui::vec2(600.0, 0.0), PointerButton::Middle, false);
    r.frames(2);
    assert!(
        r.range(id)[1] > 2.05,
        "panned past the end: {:?}",
        r.range(id)
    );
    assert_eq!(
        r.sel(id).time,
        Some((15_000, 16_000)),
        "stopped at the end, dT kept"
    );
    // The scroll bar to the start: the pair follows to the start.
    let plot = r.plot(id);
    let bar = pos2(plot.left() + 3.0, plot.bottom() + 18.0 + 8.0);
    r.frame(vec![Event::PointerMoved(bar)]);
    r.button(bar, PointerButton::Primary, true);
    r.button(bar, PointerButton::Primary, false);
    r.frames(2);
    let [t0, ..] = r.range(id);
    assert!(t0 < 0.9, "scroll bar moved the view: {t0}");
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(e - s, 1000, "dT kept");
    assert!(s < 15_000, "followed the scroll bar: {s}");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13: a right click on a V marker fixes it (red, no popup); a pan keeps its time while the
/// other one rides; a left drag moves the other marker; freed off screen (right click on its
/// edge mark) it returns to its place on the screen. Elsewhere the popup opens.
#[test]
fn fixed_marker_keeps_its_time() {
    let d = tmp("fix");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 3, 80_000));
    r.frames(3);
    r.set_range(id, [2.0, 4.0, 0.0, 4000.0]);
    r.settle_sel(id, Selection::default().with_time(20_000, 24_000));
    let plot = r.plot(id);
    let y = plot.center().y;
    // The left marker, at 25 % of the width.
    r.right_click(pos2(r.x_of(id, 20_000) + 1.0, y));
    let sono = &r.a.views[&id].sono;
    assert_eq!(sono.fixed_marker(), Some(20_000));
    assert!(!sono.menu_open(), "no popup on a marker");
    // Pan right by about 0.5 s: the fixed one stays, the other rides; dT grows.
    let c = plot.center();
    r.wheel(c, egui::vec2(0.0, -200.0), Modifiers::NONE);
    let [t0, ..] = r.range(id);
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(s, 20_000, "fixed marker keeps its time");
    let moved = (t0 - 2.0) * SR;
    assert!(
        (e as f64 - 24_000.0 - moved).abs() <= 2.0,
        "the other rides: {e} vs {moved}"
    );
    // A left drag in the plot sets the other marker; the fixed one is the anchor.
    let p0 = pos2(plot.left() + plot.width() * 0.7, y);
    r.drag(p0, p0 + egui::vec2(50.0, 0.0));
    let (s2, e2) = r.sel(id).time.unwrap();
    assert_eq!(s2, 20_000, "anchor kept");
    assert!(e2 > e, "other marker set by the drag: {e2}");
    assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(20_000));
    // Pan far right: the fixed marker leaves the screen (red edge mark on the left).
    r.wheel(c, egui::vec2(0.0, -1500.0), Modifiers::NONE);
    let [t0, t1, ..] = r.range(id);
    assert!(t0 > 20_000.0 / SR, "fixed marker off screen: {t0}");
    assert_eq!(r.sel(id).time.unwrap().0, 20_000);
    // Right click on the edge mark: freed, back at 25 % of the width.
    r.right_click(pos2(
        plot.left() + crate::sonogram_view::fixed_edge_inset(),
        y,
    ));
    assert_eq!(r.a.views[&id].sono.fixed_marker(), None);
    assert!(!r.a.views[&id].sono.menu_open());
    let want = ((t0 + 0.25 * (t1 - t0)) * SR).round();
    let (a, b) = r.sel(id).time.unwrap();
    assert!(
        (a as f64 - want).abs() <= 2.0 || (b as f64 - want).abs() <= 2.0,
        "returned to its screen place: {a}..{b} vs {want}"
    );
    // Elsewhere a right click opens the popup.
    r.right_click(pos2(plot.left() + 10.0, plot.bottom() - 10.0));
    assert!(r.a.views[&id].sono.menu_open(), "popup elsewhere");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-5 on the plot's edges: the top band (the ▼ triangles) works as the time scale, the right
/// band as the frequency scale: between the markers a drag moves both, on a marker moves it.
#[test]
fn top_and_right_edges_grab_both_markers() {
    let d = tmp("edges");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 4, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    let orig = Selection::default()
        .with_time(4000, 8000)
        .with_freq(1000.0, 2000.0);
    r.settle_sel(id, orig);
    let plot = r.plot(id);
    let top = plot.top() + 4.0;
    // Top band between the triangles: both V markers move, width kept, H untouched.
    let x = r.x_of(id, 6000);
    r.drag(pos2(x, top), pos2(x + 80.0, top));
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(e - s, 4000, "width kept");
    assert!(s > 4500, "moved right: {s}");
    assert_eq!(r.sel(id).freq, orig.freq);
    // Top band on a triangle: only that marker.
    let xe = r.x_of(id, e);
    r.drag(pos2(xe, top), pos2(xe + 40.0, top));
    let (s2, e2) = r.sel(id).time.unwrap();
    assert_eq!(s2, s);
    assert!(e2 > e);
    // Right band between the H markers: both move, band width kept.
    let [_, _, f0, f1] = r.range(id);
    let y_of = |f: f64| plot.bottom() - ((f - f0) / (f1 - f0)) as f32 * plot.height();
    let xr = plot.right() - 4.0;
    r.drag(pos2(xr, y_of(1500.0)), pos2(xr, y_of(1500.0) - 60.0));
    let (lo, hi) = r.sel(id).freq.unwrap();
    assert!(
        (hi - lo - 1000.0).abs() < 1e-6,
        "band width kept: {lo} {hi}"
    );
    assert!(lo > 1100.0, "moved up: {lo}");
    assert_eq!(r.sel(id).time, Some((s2, e2)), "V untouched");
    // Right-click on a top triangle fixes it.
    r.right_click(pos2(r.x_of(id, s2), top));
    assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(s2));
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 with the shared selection: the separate WF window and the sonogram show the same
/// markers; a pan in the sonogram shifts them once (not once per window), and the WF window
/// keeps them where the sonogram put them.
#[test]
fn shared_markers_shift_once() {
    let d = tmp("shared");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 5, 80_000));
    r.frames(3);
    r.set_range(id, [2.0, 4.0, 0.0, 4000.0]);
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(4);
    assert!(r.a.views[&id].wave_open, "WF window open");
    r.settle_sel(id, Selection::default().with_time(20_000, 24_000));
    // Bring the sonogram to the front and pan it.
    let ctx = r.a.ctx.clone();
    r.a.mdi.activate(&ctx, doc_window_id(id));
    r.frames(3);
    let c = r.plot(id).center();
    r.wheel(c, egui::vec2(0.0, -200.0), Modifiers::NONE);
    let [t0, ..] = r.range(id);
    let moved = (t0 - 2.0) * SR;
    assert!(moved > 100.0, "panned: {moved}");
    let (s, e) = r.sel(id).time.unwrap();
    assert!(
        (s as f64 - 20_000.0 - moved).abs() <= 2.0,
        "shifted once: {s} vs {moved}"
    );
    assert_eq!(e - s, 4000);
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 (SA: "you cannot move here, you must go to the triangles"): a press on a marker line
/// inside the plot does not grab it — a horizontal drag from a V line sets a new V pair from
/// the press, a vertical drag from an H line a new H pair (the other axis kept); the ▼ / ▶
/// triangles in the edge bands move one marker; the right band still moves both H markers.
#[test]
fn markers_move_only_by_their_triangles() {
    let d = tmp("tri");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 6, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    let orig = Selection::default()
        .with_time(4000, 8000)
        .with_freq(1000.0, 2000.0);
    r.settle_sel(id, orig);
    let plot = r.plot(id);
    let [_, _, f0, f1] = r.range(id);
    let y_of = |f: f64| plot.bottom() - ((f - f0) / (f1 - f0)) as f32 * plot.height();
    let tol = 16_000 / plot.width() as usize + 2;
    // A horizontal drag starting on the right V line (mid-plot): a new V pair from the press
    // (the old right marker is not moved), H kept.
    let xe = r.x_of(id, 8000);
    let y = y_of(3000.0);
    r.drag(pos2(xe, y), pos2(xe + 100.0, y));
    let (s, e) = r.sel(id).time.unwrap();
    assert!(s.abs_diff(8000) <= tol, "new pair starts at the press: {s}");
    assert!(e > 8000 + 1000, "new pair end at the pointer: {e}");
    assert_eq!(r.sel(id).freq, orig.freq, "H kept");
    // A vertical drag starting on the upper H line (mid-plot): a new H pair from the press,
    // V kept.
    r.settle_sel(id, orig);
    let x = r.x_of(id, 12_000);
    r.drag(pos2(x, y_of(2000.0)), pos2(x, y_of(2000.0) + 80.0));
    let (lo, hi) = r.sel(id).freq.unwrap();
    assert!((hi - 2000.0).abs() < 30.0, "new pair from the press: {hi}");
    assert!(lo < 1900.0 && lo > 1000.0, "new lower end: {lo}");
    assert_eq!(r.sel(id).time, orig.time, "V kept");
    // The ▼ triangle of the right V marker (top band): only it moves.
    r.settle_sel(id, orig);
    let top = plot.top() + 4.0;
    r.drag(pos2(xe, top), pos2(xe + 60.0, top));
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(s, 4000, "left marker untouched");
    assert!(e > 8000 + 300, "right marker moved: {e}");
    assert_eq!(r.sel(id).freq, orig.freq);
    // The ▶ triangle of the upper H marker (left band): only it moves.
    r.settle_sel(id, orig);
    let xl = plot.left() + 4.0;
    r.drag(pos2(xl, y_of(2000.0)), pos2(xl, y_of(2000.0) - 60.0));
    let (lo, hi) = r.sel(id).freq.unwrap();
    assert_eq!(lo, 1000.0, "lower H untouched");
    assert!(hi > 2100.0, "upper H moved: {hi}");
    assert_eq!(r.sel(id).time, orig.time);
    // The left band between the H triangles moves both.
    r.settle_sel(id, orig);
    r.drag(pos2(xl, y_of(1500.0)), pos2(xl, y_of(1500.0) - 60.0));
    let (lo, hi) = r.sel(id).freq.unwrap();
    assert!((hi - lo - 1000.0).abs() < 1e-6 && lo > 1100.0, "{lo} {hi}");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-34 (Large cursor marks): the doubled, outlined triangles grab over their whole drawn area — a press at the
/// outer edge of the ▼ (its outline, beside the line) and at the bottom of the band moves
/// that V marker alone, the outer edge of an ▶ that H marker; just past the outer edge on
/// the outside it is a plain plot press (a new pair).
#[test]
fn triangles_grab_at_their_outer_edge() {
    use crate::marker_tri::{MarkSize, set_mark_size};
    let d = tmp("tri_edge");
    let mut r = Run::new();
    // Options ▸ Cursor marks ▸ Large (the app sets Normal at start).
    set_mark_size(MarkSize::Large);
    let tri = crate::marker_tri::marker();
    let id = r.open(&wav(&d, "a.wav", 6, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    let orig = Selection::default()
        .with_time(4000, 8000)
        .with_freq(1000.0, 2000.0);
    r.settle_sel(id, orig);
    let plot = r.plot(id);
    let [_, _, f0, f1] = r.range(id);
    let y_of = |f: f64| plot.bottom() - ((f - f0) / (f1 - f0)) as f32 * plot.height();
    // Doubled: 10 × 16 fill, ≈ 12.4 × 19.8 with the 2 pt outline.
    assert!(tri.outer_half() > 12.0 && tri.band() >= 19.0);
    let edge = tri.outer_half() - 0.5;
    // ▼ of the right V marker at its outer edge, outside the pair (old size: 5 pt).
    let xe = r.x_of(id, 8000);
    let p = pos2(xe + edge, plot.top() + 1.0);
    r.drag(p, p + egui::vec2(60.0, 0.0));
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(s, 4000, "left marker untouched");
    assert!(e > 8000 + 300, "right marker moved by its outer edge: {e}");
    assert_eq!(r.sel(id).freq, orig.freq);
    // The ▼'s tip at the bottom of the band (old band: 10 pt).
    r.settle_sel(id, orig);
    let p = pos2(xe, plot.top() + tri.band() - 0.5);
    r.drag(p, p + egui::vec2(60.0, 0.0));
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(s, 4000, "left marker untouched (tip)");
    assert!(e > 8000 + 300, "right marker moved by its tip: {e}");
    // ▶ of the upper H marker at its outer edge (above the pair).
    r.settle_sel(id, orig);
    let p = pos2(plot.left() + 1.0, y_of(2000.0) - edge);
    r.drag(p, p - egui::vec2(0.0, 60.0));
    let (lo, hi) = r.sel(id).freq.unwrap();
    assert_eq!(lo, 1000.0, "lower H untouched");
    assert!(hi > 2100.0, "upper H moved by its outer edge: {hi}");
    assert_eq!(r.sel(id).time, orig.time);
    // Just past the ▼'s outer edge on the outside: a plain press, a new pair from there.
    r.settle_sel(id, orig);
    let p = pos2(xe + tri.outer_half() + 2.0, plot.top() + 1.0);
    r.drag(p, p + egui::vec2(100.0, 60.0));
    let (s, _) = r.sel(id).time.unwrap();
    assert!(s > 8000, "a new pair from the press: {s}");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-34 (review, Large cursor marks): the fixed marker's edge mark lies inside the plot and inside the ▼ band, so
/// its lower part grabs too — a drag from it moves only the other marker (no H markers: a
/// time-scale drag, not a rectangle), a right click there frees the marker (no popup).
#[test]
fn edge_mark_grabs_over_its_whole_height() {
    use crate::marker_tri::{MarkSize, TriDir, set_mark_size};
    let d = tmp("edge_mark");
    let mut r = Run::new();
    set_mark_size(MarkSize::Large);
    let id = r.open(&wav(&d, "a.wav", 3, 80_000));
    r.frames(3);
    r.set_range(id, [2.0, 4.0, 0.0, 4000.0]);
    r.settle_sel(id, Selection::default().with_time(20_000, 24_000));
    let plot = r.plot(id);
    r.right_click(pos2(r.x_of(id, 20_000) + 1.0, plot.center().y));
    assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(20_000));
    r.wheel(plot.center(), egui::vec2(0.0, -1500.0), Modifiers::NONE);
    let [t0, ..] = r.range(id);
    assert!(t0 > 20_000.0 / SR, "fixed marker off screen: {t0}");
    let mark = crate::marker_tri::edge_mark().closed_bounds(egui::Pos2::ZERO, TriDir::Left);
    assert!(mark.height() <= crate::marker_tri::marker().band());
    let low = pos2(
        plot.left() + crate::sonogram_view::fixed_edge_inset(),
        plot.top() + mark.height() - 1.0,
    );
    r.drag(low, low + egui::vec2(80.0, 40.0));
    let sel = r.sel(id);
    assert_eq!(sel.time.unwrap().0, 20_000, "fixed marker kept");
    assert!(
        sel.freq.is_none(),
        "a time-scale drag, not a rectangle: {sel:?}"
    );
    assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(20_000));
    r.right_click(low);
    assert_eq!(r.a.views[&id].sono.fixed_marker(), None, "freed");
    assert!(!r.a.views[&id].sono.menu_open(), "no popup");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-34 (review): the right band has no ▶, so an H marker there keeps its line's pick
/// distance — 8 pt inside the pair is "between" (both move), 8 pt outside a plain press (a
/// new pair); in the left band 8 pt is on the ▶.
#[test]
fn right_band_keeps_the_line_pick() {
    let d = tmp("right_pick");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 6, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    let orig = Selection::default()
        .with_time(4000, 8000)
        .with_freq(1000.0, 2000.0);
    r.settle_sel(id, orig);
    let plot = r.plot(id);
    let [_, _, f0, f1] = r.range(id);
    let y_of = |f: f64| plot.bottom() - ((f - f0) / (f1 - f0)) as f32 * plot.height();
    let xr = plot.right() - 2.0;
    // 8 pt inside the pair: both move.
    let p = pos2(xr, y_of(2000.0) + 8.0);
    r.drag(p, p - egui::vec2(0.0, 40.0));
    let (lo, hi) = r.sel(id).freq.unwrap();
    assert!(
        (hi - lo - 1000.0).abs() < 1e-6 && lo > 1100.0,
        "both moved: {lo} {hi}"
    );
    // 8 pt above the pair: a plain press, a new pair (the lower marker does not stay).
    r.settle_sel(id, orig);
    let p = pos2(xr, y_of(2000.0) - 8.0);
    r.drag(p, p + egui::vec2(-100.0, 100.0));
    let (lo, hi) = r.sel(id).freq.unwrap();
    assert!(lo != 1000.0 && hi > 2000.0, "a new pair: {lo} {hi}");
    // The left band with Options ▸ Cursor marks ▸ Large: 8 pt above the upper line is on its
    // ▶ — only it moves.
    crate::marker_tri::set_mark_size(crate::marker_tri::MarkSize::Large);
    r.settle_sel(id, orig);
    let p = pos2(plot.left() + 1.0, y_of(2000.0) - 8.0);
    r.drag(p, p - egui::vec2(0.0, 40.0));
    let (lo, hi) = r.sel(id).freq.unwrap();
    assert_eq!(lo, 1000.0);
    assert!(hi > 2100.0, "{hi}");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-5 / U-13: an edge band is a scale only on its axis's triangles or between its pair; any
/// other press there is a plain plot press, so a selection can start at the very edge (t = 0,
/// the top / right edge). The triangles and the pairs still grab in every band.
#[test]
fn edge_bands_grab_only_triangles_and_pairs() {
    let d = tmp("bands");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 6, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    let orig = Selection::default()
        .with_time(4000, 8000)
        .with_freq(1000.0, 2000.0);
    r.settle_sel(id, orig);
    let plot = r.plot(id);
    let [_, _, f0, f1] = r.range(id);
    let y_of = |f: f64| plot.bottom() - ((f - f0) / (f1 - f0)) as f32 * plot.height();
    let f_of = |y: f32| f0 + f64::from((plot.bottom() - y) / plot.height()) * (f1 - f0);
    let tol = 16_000 / plot.width() as usize + 2;
    // Left edge at mid-height (outside the H triangles and pair): a rectangle from t ≈ 0.
    let p0 = pos2(plot.left() + 2.0, y_of(3000.0));
    r.drag(p0, p0 + egui::vec2(150.0, 60.0));
    let (s, e) = r.sel(id).time.expect("V set");
    assert!(s <= 3 * tol, "starts at t ≈ 0 (2 pt in): {s}");
    assert!(e > s + 1000, "end at the pointer: {e}");
    let (lo, hi) = r.sel(id).freq.expect("H set: a rectangle");
    assert!((hi - 3000.0).abs() < 40.0, "upper H at the press: {hi}");
    assert!(lo < 2900.0, "lower H at the pointer: {lo}");
    // Top edge outside the V triangles (and the pair): a rectangle from the top.
    r.settle_sel(id, orig);
    let p0 = pos2(r.x_of(id, 12_000), plot.top() + 2.0);
    r.drag(p0, p0 + egui::vec2(100.0, 80.0));
    let (s, e) = r.sel(id).time.expect("V set");
    assert!(s.abs_diff(12_000) <= tol, "V from the press: {s}");
    assert!(e > 12_000 + 1000, "{e}");
    let (lo, hi) = r.sel(id).freq.expect("H set: a rectangle");
    assert!(
        (hi - f_of(plot.top() + 2.0)).abs() < 40.0,
        "upper H at the top: {hi}"
    );
    assert!(lo < hi - 300.0, "{lo}");
    // Right edge outside the H triangles (below the pair): a rectangle ending at the edge.
    r.settle_sel(id, orig);
    let p0 = pos2(plot.right() - 2.0, y_of(500.0));
    r.drag(p0, p0 + egui::vec2(-120.0, -60.0));
    let (s, e) = r.sel(id).time.expect("V set");
    assert!(e > s + 1000, "V pair: {s}..{e}");
    assert!(r.sel(id).freq.expect("H set").0 < 600.0, "a rectangle");
    // The triangles and the pairs still grab: the top band between the ▼ triangles moves
    // both V markers, an ▶ triangle in the right band moves only that H marker.
    r.settle_sel(id, orig);
    let top = plot.top() + 4.0;
    let xm = r.x_of(id, 6000);
    r.drag(pos2(xm, top), pos2(xm + 60.0, top));
    let (s, e) = r.sel(id).time.unwrap();
    assert!(s > 4000 + 300 && e - s == 4000, "both moved: {s}..{e}");
    assert_eq!(r.sel(id).freq, orig.freq);
    r.settle_sel(id, orig);
    let xr = plot.right() - 4.0;
    r.drag(pos2(xr, y_of(1000.0)), pos2(xr, y_of(1000.0) + 40.0));
    let (lo, hi) = r.sel(id).freq.unwrap();
    assert_eq!(hi, 2000.0, "upper H untouched");
    assert!(lo < 900.0, "lower H moved: {lo}");
    assert_eq!(r.sel(id).time, orig.time);
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13: a fixed marker never moves by a drag — Shift + drag on it sets H markers only,
/// a drag on its triangle moves the other marker, a drag between the triangles too.
#[test]
fn fixed_marker_never_moves() {
    let d = tmp("fixshift");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 9, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    let orig = Selection::default()
        .with_time(4000, 8000)
        .with_freq(1000.0, 2000.0);
    r.settle_sel(id, orig);
    let plot = r.plot(id);
    r.right_click(pos2(r.x_of(id, 4000), plot.center().y));
    assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(4000));
    // Shift + drag on the fixed marker (plot and top band): V unchanged.
    for y in [plot.center().y, plot.top() + 4.0] {
        let x = r.x_of(id, 4000);
        r.frame(vec![Event::ModifiersChanged(Modifiers::SHIFT)]);
        r.frame(vec![Event::PointerMoved(pos2(x, y))]);
        r.frame(vec![Event::PointerButton {
            pos: pos2(x, y),
            button: PointerButton::Primary,
            pressed: true,
            modifiers: Modifiers::SHIFT,
        }]);
        for k in 1..=8 {
            r.frame(vec![Event::PointerMoved(pos2(
                x - 15.0 * k as f32,
                y + 2.0,
            ))]);
        }
        r.frame(vec![Event::PointerButton {
            pos: pos2(x - 120.0, y + 2.0),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Modifiers::SHIFT,
        }]);
        r.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        r.frames(2);
        assert_eq!(r.sel(id).time, orig.time, "Shift-drag at y {y}: fixed kept");
    }
    // Its triangle: the other marker follows; between the triangles: the same.
    let top = plot.top() + 4.0;
    let x = r.x_of(id, 4000);
    r.drag(pos2(x, top), pos2(x - 80.0, top));
    let (s, e) = r.sel(id).time.unwrap();
    assert!(s == 4000 || e == 4000, "fixed kept: {s}..{e}");
    assert!(s < 4000, "the other end at the pointer: {s}");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 review: with a fixed marker a vertical drag still sets the H markers (V kept) and a
/// rectangle drag sets H and runs V from the fixed marker.
#[test]
fn fixed_marker_anchors_only_the_v_part() {
    let d = tmp("fixrect");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 7, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    let orig = Selection::default()
        .with_time(4000, 8000)
        .with_freq(1000.0, 2000.0);
    r.settle_sel(id, orig);
    let plot = r.plot(id);
    r.right_click(pos2(r.x_of(id, 4000), plot.center().y));
    assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(4000));
    let [_, _, f0, f1] = r.range(id);
    let y_of = |f: f64| plot.bottom() - ((f - f0) / (f1 - f0)) as f32 * plot.height();
    // A vertical drag: new H markers, V unchanged.
    let x = r.x_of(id, 12_000);
    r.drag(pos2(x, y_of(2500.0)), pos2(x, y_of(3200.0)));
    let sel = r.sel(id);
    assert_eq!(sel.time, orig.time, "V kept");
    let (lo, hi) = sel.freq.unwrap();
    assert!(
        (lo - 2500.0).abs() < 30.0 && (hi - 3200.0).abs() < 30.0,
        "{lo} {hi}"
    );
    // A rectangle: H set, V from the fixed marker to the pointer.
    r.drag(
        pos2(r.x_of(id, 10_000), y_of(500.0)),
        pos2(r.x_of(id, 12_000), y_of(900.0)),
    );
    let sel = r.sel(id);
    let (s, e) = sel.time.unwrap();
    assert_eq!(s, 4000, "fixed marker kept");
    assert!(e.abs_diff(12_000) < 30, "other end at the pointer: {e}");
    let (lo, hi) = sel.freq.unwrap();
    assert!(
        (lo - 500.0).abs() < 30.0 && (hi - 900.0).abs() < 30.0,
        "{lo} {hi}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 review: a marker locked in the WF window keeps its time (and its lock) when the
/// sonogram of the same document pans; the other marker rides.
#[test]
fn wf_lock_survives_a_sonogram_pan() {
    let d = tmp("wflock");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 8, 80_000));
    r.frames(3);
    r.set_range(id, [2.0, 4.0, 0.0, 4000.0]);
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(4);
    r.settle_sel(id, Selection::default().with_time(20_000, 24_000));
    r.a.views
        .get_mut(&id)
        .unwrap()
        .wave
        .as_mut()
        .unwrap()
        .set_locked(Some(20_000));
    let ctx = r.a.ctx.clone();
    r.a.mdi.activate(&ctx, doc_window_id(id));
    r.frames(3);
    let c = r.plot(id).center();
    r.wheel(c, egui::vec2(0.0, -200.0), Modifiers::NONE);
    let [t0, ..] = r.range(id);
    let moved = (t0 - 2.0) * SR;
    assert!(moved > 100.0, "panned: {moved}");
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(s, 20_000, "the WF's locked marker keeps its time");
    assert!(
        (e as f64 - 24_000.0 - moved).abs() <= 2.0,
        "the other rides: {e} vs {moved}"
    );
    let w = r.a.views[&id].wave.as_ref().unwrap();
    assert_eq!(w.locked_marker(), Some(20_000), "lock kept");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 in the Spectrum window: a pan of the frequency axis (wheel, middle-drag) moves Fl/Fu
/// by the panned Δf (dF and screen place kept) without an Undo step; a zoom and the ✕ full
/// view do not move them; the pair stops at the ends of the spectrum keeping dF; off, Fl/Fu
/// keep their frequencies. A drag on the scale still moves them.
#[test]
fn spectrum_markers_follow_frequency_pans() {
    let d = tmp("spectrum");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 9, 16_000));
    r.frames(3);
    r.a.open_spectrum(id);
    r.frames(2);
    r.pump("spectrum", |a| {
        a.spectra
            .last()
            .is_some_and(|s| !s.computing && s.full_x().is_some())
    });
    r.frames(4);
    let sp = |r: &Run| {
        let s = r.a.spectra.last().unwrap();
        (s.full_x().unwrap(), s.last_plot(), s.view_x(), s.markers())
    };
    let (full, plot, ..) = sp(&r);
    let width = full.1 - full.0;
    let c = plot.center();
    let x_of = |f: f64, v: (f64, f64)| {
        f64::from(plot.left()) + (f - v.0) / (v.1 - v.0) * f64::from(plot.width())
    };
    let set = |r: &mut Run, m: (f64, f64)| {
        r.a.spectra.last_mut().unwrap().set_markers(Some(m));
        r.frames(2);
    };
    // Zoom in (Cmd + wheel) around the centre.
    for _ in 0..3 {
        r.wheel(c, egui::vec2(0.0, 100.0), Modifiers::COMMAND);
    }
    let (_, _, v, _) = sp(&r);
    let span = v.1 - v.0;
    assert!(span < 0.6 * width, "zoomed in: {v:?}");
    assert!(
        v.0 > full.0 + 0.1 * span && v.1 < full.1 - 0.1 * span,
        "room to pan: {v:?}"
    );
    let m0 = (v.0 + 0.4 * span, v.0 + 0.6 * span);
    set(&mut r, m0);
    let depth = r.a.history.depth();
    let sel = r.sel(id);
    // Wheel pan.
    r.wheel(c, egui::vec2(0.0, -40.0), Modifiers::NONE);
    let (_, _, v1, m1) = sp(&r);
    let m1 = m1.unwrap();
    let df = v1.0 - v.0;
    assert!(df.abs() > span * 0.01, "panned: {v:?} -> {v1:?}");
    assert!(
        ((v1.1 - v1.0) - span).abs() < span * 1e-6,
        "a pan, not a zoom"
    );
    assert!(
        ((m1.1 - m1.0) - (m0.1 - m0.0)).abs() < 1e-6,
        "dF kept: {m1:?}"
    );
    assert!(
        (m1.0 - m0.0 - df).abs() < span * 1e-6,
        "moved by df: {m1:?}"
    );
    assert!(
        (x_of(m1.0, v1) - x_of(m0.0, v)).abs() < 0.5,
        "same screen place"
    );
    assert_eq!(r.a.history.depth(), depth, "no Undo step from a pan");
    assert_eq!(r.sel(id), sel, "the document's markers untouched");
    // Middle-drag pan (the content follows the pointer: dragging left shows higher
    // frequencies).
    r.frame(vec![Event::PointerMoved(c)]);
    r.button(c, PointerButton::Middle, true);
    for k in 1..=10 {
        r.frame(vec![Event::PointerMoved(
            c + egui::vec2(-8.0 * k as f32, 0.0),
        )]);
    }
    r.button(c + egui::vec2(-80.0, 0.0), PointerButton::Middle, false);
    r.frames(3);
    let (_, _, v2, m2) = sp(&r);
    let m2 = m2.unwrap();
    assert!(
        (v2.0 - v1.0).abs() > span * 0.01,
        "middle-drag panned: {v1:?} -> {v2:?}"
    );
    assert!(
        ((v2.1 - v2.0) - span).abs() < span * 1e-6,
        "a pan, not a zoom"
    );
    assert!(((m2.1 - m2.0) - (m0.1 - m0.0)).abs() < 1e-6, "dF kept");
    assert!(
        (x_of(m2.0, v2) - x_of(m0.0, v)).abs() < 0.5,
        "same screen place after a middle-drag: {m2:?} {v2:?}"
    );
    // A zoom does not move them, nor does the full view.
    r.wheel(c, egui::vec2(0.0, -100.0), Modifiers::COMMAND);
    let (_, _, vz, mz) = sp(&r);
    assert!(((vz.1 - vz.0) - span).abs() > span * 1e-3, "zoomed: {vz:?}");
    assert_eq!(mz, Some(m2), "zoom does not move Fl/Fu");
    r.a.spectra.last_mut().unwrap().request_full_view();
    r.frames(3);
    let (_, _, vf, mf) = sp(&r);
    assert!(
        (vf.1 - vf.0 - width).abs() < width * 1e-6,
        "full view: {vf:?}"
    );
    assert_eq!(mf, Some(m2), "full view does not move Fl/Fu");
    // Clamp: zoomed in, markers near the upper end, pan a long way up.
    for _ in 0..3 {
        r.wheel(c, egui::vec2(0.0, 100.0), Modifiers::COMMAND);
    }
    let (_, _, v, _) = sp(&r);
    let dm = 0.2 * (v.1 - v.0);
    set(&mut r, (full.1 - 1.5 * dm, full.1 - 0.5 * dm));
    for _ in 0..10 {
        r.wheel(c, egui::vec2(0.0, -400.0), Modifiers::NONE);
    }
    let (_, _, v, m) = sp(&r);
    assert!(
        (v.1 - full.1).abs() < width * 1e-6,
        "view at the upper end: {v:?}"
    );
    let m = m.unwrap();
    assert!((m.1 - full.1).abs() < 1e-6, "stopped at the end: {m:?}");
    assert!(((m.1 - m.0) - dm).abs() < 1e-6, "dF kept at the end");
    // ... and at the lower end (markers off screen, below the view).
    set(&mut r, (full.0 + 0.5 * dm, full.0 + 1.5 * dm));
    for _ in 0..20 {
        r.wheel(c, egui::vec2(0.0, 400.0), Modifiers::NONE);
    }
    let (_, _, v, m) = sp(&r);
    assert!(
        (v.0 - full.0).abs() < width * 1e-6,
        "view at the lower end: {v:?}"
    );
    let m = m.unwrap();
    assert!(
        (m.0 - full.0).abs() < 1e-6,
        "stopped at the lower end: {m:?}"
    );
    assert!(((m.1 - m.0) - dm).abs() < 1e-6, "dF kept at the lower end");
    assert_eq!(r.a.history.depth(), depth, "still no Undo step");
    // A drag between the markers on the frequency scale still moves both.
    let y = plot.bottom() + 8.0;
    let xm = x_of((m.0 + m.1) / 2.0, v) as f32;
    r.drag(pos2(xm, y), pos2(xm + 60.0, y));
    let md = sp(&r).3.unwrap();
    assert!(md.0 > m.0 + 1.0, "scale drag moved them: {m:?} -> {md:?}");
    assert!(
        ((md.1 - md.0) - (m.1 - m.0)).abs() < 1e-6,
        "dF kept by the drag"
    );
    // Off: Fl/Fu keep their frequencies.
    r.set_on_screen(false);
    let (_, _, v0, m) = sp(&r);
    r.wheel(c, egui::vec2(0.0, -200.0), Modifiers::NONE);
    let (_, _, v1, m1) = sp(&r);
    assert!(v1.0 > v0.0 + 1.0, "panned: {v0:?} -> {v1:?}");
    assert_eq!(m1, m, "off: markers keep their frequencies");
    r.set_on_screen(true);
    let _ = std::fs::remove_dir_all(&d);
}

/// U-2 with U-13: a double-click in the sonogram hides the markers, a second one shows them
/// with the fixed (red) V marker fixed again; markers set while hidden forget it.
#[test]
fn double_click_keeps_the_fixed_marker() {
    let d = tmp("dbl");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 3, 80_000));
    r.frames(3);
    r.set_range(id, [2.0, 4.0, 0.0, 4000.0]);
    let sel = Selection::default()
        .with_time(20_000, 24_000)
        .with_freq(1000.0, 2500.0);
    r.settle_sel(id, sel);
    let plot = r.plot(id);
    let y = plot.center().y;
    r.right_click(pos2(r.x_of(id, 24_000) + 1.0, y));
    assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(24_000));
    let double_click = |r: &mut Run, p: Pos2| {
        r.time += 1.0;
        r.frame(vec![Event::PointerMoved(p)]);
        for _ in 0..2 {
            r.button(p, PointerButton::Primary, true);
            r.button(p, PointerButton::Primary, false);
        }
        r.frames(3);
        r.time += 2.0 * crate::history::COALESCE_SECS;
        r.frames(1);
    };
    let p = pos2(plot.left() + plot.width() * 0.8, plot.top() + 30.0);
    double_click(&mut r, p);
    assert_eq!(r.sel(id), Selection::default(), "hidden");
    assert_eq!(r.a.views[&id].sono.fixed_marker(), None);
    double_click(&mut r, p);
    assert_eq!(r.sel(id), sel, "shown");
    assert_eq!(
        r.a.views[&id].sono.fixed_marker(),
        Some(24_000),
        "comes back fixed"
    );
    // A pan keeps the fixed one (the lock works again, not only its colour).
    r.wheel(plot.center(), egui::vec2(0.0, -200.0), Modifiers::NONE);
    assert_eq!(
        r.sel(id).time.unwrap().1,
        24_000,
        "fixed marker kept its time"
    );
    // Hidden, new markers, hidden and shown: not fixed.
    double_click(&mut r, p);
    r.settle_sel(id, Selection::default().with_time(30_000, 31_000));
    double_click(&mut r, p);
    double_click(&mut r, p);
    assert_eq!(r.sel(id).time, Some((30_000, 31_000)));
    assert_eq!(r.a.views[&id].sono.fixed_marker(), None);
    let _ = std::fs::remove_dir_all(&d);
}

/// Sessions keep the sonogram's fixed V marker; older sessions (no `fixed_v`) load unfixed.
#[test]
fn session_keeps_the_fixed_marker() {
    let d = tmp("sess");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 3, 80_000));
    r.frames(3);
    r.set_range(id, [2.0, 4.0, 0.0, 4000.0]);
    r.settle_sel(id, Selection::default().with_time(20_000, 24_000));
    let y = r.plot(id).center().y;
    r.right_click(pos2(r.x_of(id, 20_000) + 1.0, y));
    let st = r.a.views[&id].sono.session_state();
    assert_eq!(st.fixed_v.map(|f| f.0), Some(20_000));
    let json = serde_json::to_value(&st).unwrap();
    let back: SonoState = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(back, st);
    // Restored on a fresh window of the same file.
    let mut s = Run::new();
    let id2 = s.open(&wav(&d, "a.wav", 3, 80_000));
    s.frames(3);
    s.settle_sel(id2, Selection::default().with_time(20_000, 24_000));
    s.a.views.get_mut(&id2).unwrap().sono.restore_session(&back);
    s.frames(2);
    assert_eq!(s.a.views[&id2].sono.fixed_marker(), Some(20_000));
    let mut old = json;
    old.as_object_mut().unwrap().remove("fixed_v");
    let old: SonoState = serde_json::from_value(old).unwrap();
    assert_eq!(old.fixed_v, None);
    s.a.views.get_mut(&id2).unwrap().sono.restore_session(&old);
    s.frames(2);
    assert_eq!(s.a.views[&id2].sono.fixed_marker(), None, "older session");
    let _ = std::fs::remove_dir_all(&d);
}
