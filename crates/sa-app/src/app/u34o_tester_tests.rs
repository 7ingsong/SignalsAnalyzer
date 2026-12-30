//! Tester's workflow / edge-case tests of the U-34 follow-up, Options ▸ Cursor marks ▸
//! Normal / Large, on the whole application (headless egui, synthetic pointer events).
//! Cases the developer's suite does not cover:
//!
//! * the style switched while a V marker / an H marker is being dragged (both directions):
//!   the drag goes on to the release, the triangle under the pointer is repainted in the new
//!   style at once, one Undo step;
//! * several windows open (sonogram, WF with H markers, VMW, FSK dem): every view repaints
//!   its triangles in the new style on the next frame, and back;
//! * the sonogram in both styles: right-click fix / free on the ▼ beside its line, a
//!   double-click on the ▼ hides the markers and the next one brings them back drawn in the
//!   style in use;
//! * Options ▸ Cursor marks by real clicks (the radio shows the style in use, also when it
//!   comes from `--cursor-marks`);
//! * a session file as 0.10.0 writes it (no `cursor_marks` anywhere) and a hand-edited one
//!   with a stray `cursor_marks`: the style in use and the remembered one are kept;
//! * corrupt `cursor_marks` values in settings.json;
//! * `--cursor-marks` is not written back when another option, or the same menu, saves the
//!   settings;
//! * screenshot mode with `--cursor-marks large`.

use super::*;
use crate::loader::LoadSource;
use crate::marker_tri::{self, MarkSize};
use crate::settings::Settings;
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, Shape, pos2};
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);
const SR: f64 = 8000.0;

struct Run {
    a: SaApp,
    time: f64,
    shapes: Vec<Shape>,
    upd: Option<egui::accesskit::TreeUpdate>,
}

fn flatten(s: &Shape, out: &mut Vec<Shape>) {
    match s {
        Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
        s => out.push(s.clone()),
    }
}

/// A painted marker triangle with its base on a plot edge: where its tip points across the
/// edge (`along`: the x of a ▼ / the y of a ▶) and its depth from the edge.
#[derive(Debug, Clone, Copy)]
struct EdgeTri {
    along: f32,
    depth: f32,
}

impl Run {
    fn with(opts: StartupOptions) -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, opts),
            time: 0.0,
            shapes: Vec::new(),
            upd: None,
        }
    }

    fn new() -> Run {
        Run::with(StartupOptions::default())
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let ctx = self.a.ctx.clone();
        ctx.enable_accesskit();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SCREEN)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let mut out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
        let mut shapes = Vec::new();
        for c in &out.shapes {
            flatten(&c.shape, &mut shapes);
        }
        self.shapes = shapes;
        self.upd = out.platform_output.accesskit_update.take();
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
        // A popup menu (a right click off the markers) closes, so it does not eat the next
        // press.
        self.frame(vec![Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }]);
        self.frames(1);
    }

    fn double_click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false, true, false] {
            self.button(p, PointerButton::Primary, pressed);
        }
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
    }

    fn pump(&mut self, what: &str, done: impl Fn(&SaApp) -> bool) {
        let t0 = Instant::now();
        loop {
            self.a.poll_jobs();
            if done(&self.a) && self.a.jobs.is_empty() {
                return;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(90),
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

    fn op(&mut self, src: DocId, kind: OpKind, open: OpenAs) -> DocId {
        let n = self.a.graph.len();
        self.a.start_op(src, Operation::new(kind), open);
        self.pump("op", |a| a.graph.len() == n + 1);
        self.frames(4);
        *self.a.graph.ids().last().unwrap()
    }

    fn wave(&mut self, id: DocId) -> &mut WaveView {
        self.a.views.get_mut(&id).unwrap().wave.as_mut().unwrap()
    }

    fn sel(&self, id: DocId) -> Selection {
        self.a.graph.get(id).unwrap().selection
    }

    fn range(&self, id: DocId) -> [f64; 4] {
        self.a.views[&id].sono.session_state().range.unwrap()
    }

    fn plot(&self, id: DocId) -> Rect {
        self.a.views[&id].sono.last_plot()
    }

    fn set_range(&mut self, id: DocId, range: [f64; 4]) {
        self.a
            .views
            .get_mut(&id)
            .unwrap()
            .sono
            .restore_session(&crate::sonogram_view::SonoState {
                range: Some(range),
                ..Default::default()
            });
        self.frames(2);
    }

    fn x_of(&self, id: DocId, s: usize) -> f32 {
        let plot = self.plot(id);
        let [t0, t1, ..] = self.range(id);
        plot.left() + ((s as f64 / SR - t0) / (t1 - t0)) as f32 * plot.width()
    }

    fn y_of(&self, id: DocId, f: f64) -> f32 {
        let plot = self.plot(id);
        let [_, _, f0, f1] = self.range(id);
        plot.bottom() - ((f - f0) / (f1 - f0)) as f32 * plot.height()
    }

    fn settle_sel(&mut self, id: DocId, s: Selection) {
        self.a.graph.get_mut(id).unwrap().selection = s;
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
    }

    /// Triangles painted with their base on the top edge of `r` (▼, base corners at
    /// `r.top()`, the tip below, within `r`'s x range ± 30 pt).
    fn top_tris(&self, r: Rect) -> Vec<EdgeTri> {
        self.edge_tris(|p| (p.x, p.y - r.top()), r.x_range().expand(30.0))
    }

    /// Triangles painted with their base on the left edge of `r` (▶).
    fn left_tris(&self, r: Rect) -> Vec<EdgeTri> {
        self.edge_tris(|p| (p.y, p.x - r.left()), r.y_range().expand(30.0))
    }

    /// `f`: a point → (along the edge, distance from the edge inwards).
    fn edge_tris(&self, f: impl Fn(Pos2) -> (f32, f32), span: egui::Rangef) -> Vec<EdgeTri> {
        self.shapes
            .iter()
            .filter_map(|s| match s {
                Shape::Path(p) if p.points.len() == 3 => {
                    let q: Vec<(f32, f32)> = p.points.iter().map(|&p| f(p)).collect();
                    let on: Vec<_> = q.iter().filter(|(_, d)| d.abs() < 0.6).collect();
                    let tip = q.iter().find(|(_, d)| *d > 2.0)?;
                    (on.len() == 2 && span.contains(tip.0)).then_some(EdgeTri {
                        along: tip.0,
                        depth: tip.1,
                    })
                }
                _ => None,
            })
            .collect()
    }

    /// Centre of the widget labelled `label` in the last frame's AccessKit tree.
    fn find(&self, label: &str) -> Option<(Pos2, Option<bool>)> {
        let upd = self.upd.as_ref()?;
        upd.nodes.iter().find_map(|(_, n)| {
            (n.label() == Some(label)).then(|| {
                let b = n.bounds()?;
                let on = n.toggled().map(|t| t == egui::accesskit::Toggled::True);
                Some((
                    pos2(((b.x0 + b.x1) / 2.0) as f32, ((b.y0 + b.y1) / 2.0) as f32),
                    on,
                ))
            })?
        })
    }

    fn click_label(&mut self, label: &str) {
        let (p, _) = self.find(label).unwrap_or_else(|| {
            let seen: Vec<_> = self
                .upd
                .iter()
                .flat_map(|u| u.nodes.iter().filter_map(|(_, n)| n.label()))
                .collect();
            panic!("no widget {label:?}: {seen:?}")
        });
        self.frame(vec![Event::PointerMoved(p)]);
        self.button(p, PointerButton::Primary, true);
        self.button(p, PointerButton::Primary, false);
        self.frames(2);
    }
}

/// Depths of a style's triangles: Normal ≤ 10 points (5 × 8, 6 × 9, 6 × 10), Large
/// ≥ 16 (the fills 10 × 16 … 12 × 20 and their outlines).
fn assert_style(tris: &[EdgeTri], size: MarkSize, what: &str) {
    assert!(!tris.is_empty(), "{what} ({size:?}): no triangles painted");
    let depths: Vec<f32> = tris.iter().map(|t| t.depth).collect();
    match size {
        MarkSize::Normal => assert!(
            depths.iter().all(|d| *d <= 10.01),
            "{what}: Normal paints only the small plain triangles: {depths:?}"
        ),
        MarkSize::Large => {
            assert!(
                depths.iter().all(|d| *d >= 15.99),
                "{what}: Large paints no small triangle: {depths:?}"
            );
            // Every fill has its outline: a deeper triangle at the same place.
            for t in tris {
                let outlined = tris
                    .iter()
                    .any(|o| (o.along - t.along).abs() < 0.5 && o.depth > t.depth + 2.0);
                let is_outline = tris
                    .iter()
                    .any(|o| (o.along - t.along).abs() < 0.5 && o.depth < t.depth - 2.0);
                assert!(
                    outlined || is_outline,
                    "{what}: Large triangle without its outline: {t:?} in {tris:?}"
                );
            }
        }
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u34ot-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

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

/// FSK-2 1300 / 1700 Hz at 50 Bd, 5 s, 30 dB SNR, as a float WAV.
fn fsk_wav(d: &Path) -> PathBuf {
    let p = sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1500.0,
        shift: 400.0,
        levels: 2,
        baud: 50.0,
        len: 40_000,
        amp: 0.5,
        complex: false,
        seed: 3,
    };
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), 30.0, 9);
    let path = d.join("fsk.wav");
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

const ORIG: (usize, usize) = (4000, 8000);

fn orig() -> Selection {
    Selection::default()
        .with_time(ORIG.0, ORIG.1)
        .with_freq(1000.0, 2000.0)
}

/// A sonogram over 0…2 s, 0…4 kHz with the markers of [`orig`].
fn sono(r: &mut Run, d: &Path) -> DocId {
    let id = r.open(&wav(d, "a.wav", 3, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    r.settle_sel(id, orig());
    id
}

/// Switching the style in the middle of a ▼ drag (both directions) and of a ▶ drag: the
/// drag continues to the release (the grab is decided at the press, not re-tested), the
/// dragged triangle is drawn in the new style on the next frame, and the drag is one Undo
/// step back to the old markers.
#[test]
fn switch_style_while_dragging() {
    let d = tmp("middrag");
    // (style at the press, style after the switch, offset of the press beside the line):
    // 8 pt beside the ▼ is on the triangle only in Large; 3 pt is on it in both.
    for (from, to, dx) in [
        (MarkSize::Large, MarkSize::Normal, 8.0),
        (MarkSize::Normal, MarkSize::Large, 3.0),
    ] {
        let mut r = Run::new();
        r.a.choose_cursor_marks(from);
        let id = sono(&mut r, &d);
        let plot = r.plot(id);
        let xe = r.x_of(id, ORIG.1);
        let p0 = pos2(xe + dx, plot.top() + 1.0);
        let step = egui::vec2(8.0, 0.0);
        r.time += 1.0;
        r.frame(vec![Event::PointerMoved(p0)]);
        r.button(p0, PointerButton::Primary, true);
        for k in 1..=5 {
            r.frame(vec![Event::PointerMoved(p0 + step * k as f32)]);
        }
        let mid = r.sel(id).time.unwrap();
        assert_eq!(mid.0, ORIG.0, "{from:?}: start kept");
        assert!(
            mid.1 > ORIG.1 + 200,
            "{from:?}: grabbed at the press: {mid:?}"
        );
        r.a.choose_cursor_marks(to);
        for k in 6..=10 {
            r.frame(vec![Event::PointerMoved(p0 + step * k as f32)]);
        }
        // Mid-drag, after the switch: the dragged ▼ is drawn in the new style.
        let x_now = r.x_of(id, r.sel(id).time.unwrap().1);
        let at: Vec<_> = r
            .top_tris(plot)
            .into_iter()
            .filter(|t| (t.along - x_now).abs() < 1.0)
            .collect();
        assert_style(&at, to, &format!("dragged ▼ after {from:?} → {to:?}"));
        let p1 = p0 + step * 10.0;
        r.button(p1, PointerButton::Primary, false);
        r.frames(3);
        r.time += 2.0 * crate::history::COALESCE_SECS;
        r.frames(2);
        let (s, e) = r.sel(id).time.unwrap();
        assert_eq!(s, ORIG.0, "{from:?} → {to:?}");
        // The marker ends under the pointer of the release (the grab does not keep the
        // press's offset from the line: up to the ▼'s half width).
        let want = f64::from((p1.x - plot.left()) / plot.width()) * 2.0 * SR;
        assert!(
            (e as f64 - want).abs() < 2.0 * 2.0 * SR / f64::from(plot.width()),
            "{from:?} → {to:?}: the drag went on to the release: {e}, want ≈ {want:.0}"
        );
        // One Undo step back to the markers before the drag.
        let ctx = r.a.ctx.clone();
        r.a.run_command(&ctx, Command::Undo);
        r.frames(2);
        assert_eq!(r.sel(id).time, Some(ORIG), "{from:?} → {to:?}: undo");
    }

    // ▶ (H marker): pressed 9 pt above the upper line in Large (on the drawn triangle only
    // there), switched to Normal half way: the upper marker follows to the release.
    let mut r = Run::new();
    r.a.choose_cursor_marks(MarkSize::Large);
    let id = sono(&mut r, &d);
    let plot = r.plot(id);
    let p0 = pos2(plot.left() + 1.0, r.y_of(id, 2000.0) - 9.0);
    let step = egui::vec2(0.0, -6.0);
    r.time += 1.0;
    r.frame(vec![Event::PointerMoved(p0)]);
    r.button(p0, PointerButton::Primary, true);
    for k in 1..=5 {
        r.frame(vec![Event::PointerMoved(p0 + step * k as f32)]);
    }
    r.a.choose_cursor_marks(MarkSize::Normal);
    for k in 6..=10 {
        r.frame(vec![Event::PointerMoved(p0 + step * k as f32)]);
    }
    let y_now = r.y_of(id, r.sel(id).freq.unwrap().1);
    let at: Vec<_> = r
        .left_tris(plot)
        .into_iter()
        .filter(|t| (t.along - y_now).abs() < 1.0)
        .collect();
    assert_style(&at, MarkSize::Normal, "dragged ▶ after Large → Normal");
    r.button(p0 + step * 10.0, PointerButton::Primary, false);
    r.frames(3);
    let (lo, hi) = r.sel(id).freq.unwrap();
    // Under the pointer of the release.
    let y1 = (p0 + step * 10.0).y;
    let want = f64::from((plot.bottom() - y1) / plot.height()) * 4000.0;
    assert_eq!(lo, 1000.0, "lower kept");
    assert!(
        (hi - want).abs() < 2.0 * 4000.0 / f64::from(plot.height()),
        "the ▶ drag went on: {hi}, want ≈ {want:.0}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// The sonogram in both styles: a right click 8 pt beside the ▼'s line in the top band
/// fixes the marker only in Large (on the drawn triangle; in Normal it is off the old 5 pt
/// pick and opens the popup menu instead), 3 pt beside it in both; again frees it. A
/// double-click on the ▼ hides the window's markers, the next one shows them again, drawn
/// in the style in use, unchanged.
#[test]
fn sonogram_fix_free_and_hide_per_style() {
    let d = tmp("sonofix");
    for size in [MarkSize::Normal, MarkSize::Large] {
        let mut r = Run::new();
        r.a.choose_cursor_marks(size);
        let id = sono(&mut r, &d);
        let plot = r.plot(id);
        let xe = r.x_of(id, ORIG.1);
        assert_style(&r.top_tris(plot), size, "sonogram ▼");
        assert_style(&r.left_tris(plot), size, "sonogram ▶");

        r.right_click(pos2(xe + 8.0, plot.top() + 1.0));
        let fixed = r.a.views[&id].sono.fixed_marker();
        match size {
            MarkSize::Normal => assert_eq!(fixed, None, "Normal: 8 pt off is not on the ▼"),
            MarkSize::Large => assert_eq!(fixed, Some(ORIG.1), "Large: on the drawn ▼"),
        }
        if fixed.is_some() {
            r.right_click(pos2(xe + 8.0, plot.top() + 1.0));
            assert_eq!(r.a.views[&id].sono.fixed_marker(), None, "{size:?}: freed");
        }
        r.right_click(pos2(xe + 3.0, plot.top() + 1.0));
        assert_eq!(
            r.a.views[&id].sono.fixed_marker(),
            Some(ORIG.1),
            "{size:?}: 3 pt"
        );
        r.right_click(pos2(xe + 3.0, plot.top() + 1.0));
        assert_eq!(r.a.views[&id].sono.fixed_marker(), None, "{size:?}: freed");
        assert_eq!(r.sel(id), orig(), "{size:?}: right clicks moved nothing");

        // Double-click on the ▼ itself.
        r.double_click(pos2(xe, plot.top() + 3.0));
        assert_eq!(r.sel(id).time, None, "{size:?}: hidden");
        assert!(
            r.top_tris(plot).iter().all(|t| (t.along - xe).abs() > 1.0),
            "{size:?}: no ▼ while hidden"
        );
        r.double_click(pos2(xe, plot.top() + 3.0));
        assert_eq!(r.sel(id), orig(), "{size:?}: shown again unchanged");
        let at: Vec<_> = r
            .top_tris(plot)
            .into_iter()
            .filter(|t| (t.along - xe).abs() < 1.0)
            .collect();
        assert_style(&at, size, "▼ after show");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Several windows open — the recording's sonogram and its WF window, the phase detector's
/// WF with H markers (histogram ▶), an envelope WF in VMW mode, the FSK dem — and the style
/// switched: every view paints its triangles in the new style on the next frame, and back.
#[test]
fn switch_style_repaints_every_open_window() {
    let d = tmp("multi");
    let mut r = Run::with(StartupOptions {
        new_windows_cascaded: true,
        ..Default::default()
    });
    let src = r.open(&fsk_wav(&d));
    r.frames(3);
    // Phase detector (Hz) with H markers.
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(0, 40_000)
        .with_freq(1000.0, 2000.0);
    let pd = r.op(src, OpKind::PhaseDetector, OpenAs::Wave);
    r.a.graph.get_mut(pd).unwrap().selection = Selection::default().with_time(8000, 16_000);
    r.wave(pd).set_h_markers([Some(1350.0), Some(1650.0)]);
    // Envelope → VMW, V markers 0.1 … 0.12 s.
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(0, 40_000);
    let env = r.op(src, OpKind::Envelope, OpenAs::Wave);
    r.a.graph.get_mut(env).unwrap().selection = Selection::default().with_time(800, 960);
    r.a.handle_action(env, ViewAction::Vmw);
    let t0 = Instant::now();
    while !r.wave(env).vmw_mut().is_some_and(|v| v.is_settled()) {
        r.frames(1);
        assert!(t0.elapsed() < Duration::from_secs(60), "VMW");
        std::thread::sleep(Duration::from_millis(2));
    }
    r.wave(env)
        .vmw_mut()
        .unwrap()
        .set_row_markers(Some((0.14, 0.2)));
    // The FSK dem on the PD output.
    r.a.open_fsk_on_pd(pd, 2, 50.0, 0);
    // The recording: V and H markers in the sonogram, its WF window open.
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(8000, 16_000)
        .with_freq(1200.0, 1800.0);
    r.a.open_wave(src);
    let t0 = Instant::now();
    loop {
        r.a.poll_jobs();
        r.frames(1);
        let fsk_ok = r.a.fsks.iter_mut().all(|w| w.is_settled());
        if fsk_ok && r.a.jobs.is_empty() && r.wave(src).is_settled() && r.wave(pd).is_settled() {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(90), "windows settle");
        std::thread::sleep(Duration::from_millis(5));
    }
    r.frames(4);
    let fsk_id = r.a.fsks[0].id;
    let views = |r: &mut Run| -> Vec<(&'static str, Vec<EdgeTri>)> {
        let sono = r.plot(src);
        let wf = r.wave(src).plot_rect();
        let pdr = r.wave(pd).plot_rect();
        let vmw = r.wave(env).vmw_panel().unwrap().raster_rect();
        let disp =
            r.a.ctx
                .read_response(egui::Id::unique(("fsk_disp", fsk_id)))
                .expect("FSK display drawn")
                .rect;
        vec![
            ("sonogram ▼", r.top_tris(sono)),
            ("sonogram ▶", r.left_tris(sono)),
            ("WF ▼", r.top_tris(wf)),
            ("PD WF ▼", r.top_tris(pdr)),
            ("PD WF histogram ▶", r.left_tris(pdr)),
            ("VMW ▼", r.top_tris(vmw)),
            ("VMW row ▶", r.left_tris(vmw)),
            ("FSK ▶", r.left_tris(disp)),
        ]
    };
    for size in [MarkSize::Normal, MarkSize::Large, MarkSize::Normal] {
        r.a.choose_cursor_marks(size);
        r.frame(Vec::new());
        for (what, tris) in views(&mut r) {
            assert_style(&tris, size, what);
        }
    }
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// Options ▸ Cursor marks by real clicks: the radio marks the style in use (also when it
/// comes from `--cursor-marks`), a click switches every window at once and is remembered.
#[test]
fn menu_by_clicks_follows_the_style_in_use() {
    let d = tmp("menu");
    let mut r = Run::with(StartupOptions {
        cursor_marks: Some(MarkSize::Large),
        ..Default::default()
    });
    let id = sono(&mut r, &d);
    let plot = r.plot(id);
    assert_style(&r.top_tris(plot), MarkSize::Large, "flag");
    r.frames(1);
    r.click_label("Options");
    r.click_label("Cursor marks");
    let (_, large_on) = r.find("Large").expect("Large radio");
    let (_, normal_on) = r.find("Normal").expect("Normal radio");
    assert_eq!(
        (large_on, normal_on),
        (Some(true), Some(false)),
        "the radio shows the flag's style"
    );
    r.click_label("Normal");
    assert_eq!(marker_tri::mark_size(), MarkSize::Normal);
    assert_eq!(r.a.settings.cursor_marks, MarkSize::Normal);
    r.frames(2);
    assert_style(&r.top_tris(plot), MarkSize::Normal, "after the menu");
    r.click_label("Options");
    r.click_label("Cursor marks");
    assert_eq!(r.find("Normal").and_then(|n| n.1), Some(true));
    r.click_label("Large");
    assert_eq!(marker_tri::mark_size(), MarkSize::Large);
    assert_eq!(r.a.settings.cursor_marks, MarkSize::Large, "remembered");
    r.frames(2);
    assert_style(&r.top_tris(plot), MarkSize::Large, "after the menu");
    let _ = std::fs::remove_dir_all(&d);
}

/// A session as 0.10.0 writes it (the session format has no cursor marks: none in the saved
/// file) restores in either style without changing it; a hand-edited session with a stray
/// `cursor_marks` (top level and in `ui`) is ignored too — the style is an app preference.
#[test]
fn session_without_cursor_marks_keeps_the_style() {
    let d = tmp("session");
    let file = d.join("s.sas");
    {
        let mut r = Run::new();
        let id = sono(&mut r, &d);
        let plot = r.plot(id);
        r.right_click(pos2(r.x_of(id, ORIG.1), plot.top() + 2.0));
        assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(ORIG.1));
        r.a.save_session(file.clone());
        r.pump("save", |_| true);
        assert!(file.exists(), "session written");
    }
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(
        !text.contains("cursor_marks") && !text.contains("mark_size"),
        "a session carries no cursor marks (as in 0.10.0)"
    );
    // The same session with stray fields (hand edited / a future build).
    let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
    v["cursor_marks"] = "large".into();
    if let Some(ui) = v.get_mut("ui").and_then(|u| u.as_object_mut()) {
        ui.insert("cursor_marks".into(), "large".into());
    }
    let stray = d.join("stray.sas");
    std::fs::write(&stray, serde_json::to_string_pretty(&v).unwrap()).unwrap();

    for (size, path) in [
        (MarkSize::Large, &file),
        (MarkSize::Normal, &file),
        (MarkSize::Normal, &stray),
    ] {
        let mut r = Run::new();
        r.a.choose_cursor_marks(size);
        r.a.open_session(path.clone());
        r.pump("restore", |a| a.graph.len() == 1 && !a.history.busy());
        r.frames(4);
        assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
        assert_eq!(marker_tri::mark_size(), size, "{path:?}: style kept");
        assert_eq!(r.a.settings.cursor_marks, size, "{path:?}: remembered kept");
        let id = r.a.graph.ids()[0];
        assert_eq!(r.sel(id).time, Some(ORIG), "markers restored");
        assert_eq!(
            r.a.views[&id].sono.fixed_marker(),
            Some(ORIG.1),
            "fixed restored"
        );
        assert_eq!(r.range(id), [0.0, 2.0, 0.0, 4000.0], "view restored");
        let plot = r.plot(id);
        assert_style(&r.top_tris(plot), size, "restored ▼");
        assert_style(&r.left_tris(plot), size, "restored ▶");
        // The restored fixed marker is freed by a right click on its ▼ beside the line:
        // 8 pt off only in Large (the drawn triangle), 3 pt off in both.
        let xe = r.x_of(id, ORIG.1);
        r.right_click(pos2(xe + 8.0, plot.top() + 1.0));
        let freed = r.a.views[&id].sono.fixed_marker().is_none();
        assert_eq!(
            freed,
            size == MarkSize::Large,
            "{size:?}: 8 pt beside the ▼"
        );
        if !freed {
            r.right_click(pos2(xe + 3.0, plot.top() + 1.0));
            assert_eq!(r.a.views[&id].sono.fixed_marker(), None, "{size:?}: 3 pt");
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Corrupt `cursor_marks` values in settings.json: the option falls back to Normal and the
/// rest of the file (here Show scales off, the theme, the Open Recent list) is kept — "a
/// broken value is dropped, not the file", as the other options. Also a hand-written
/// capitalised name.
#[test]
fn corrupt_cursor_marks_value_in_settings() {
    let dir = tmp("corrupt");
    let f = dir.join("settings.json");
    let rec = dir.join("rec.wav");
    std::fs::write(&rec, b"x").unwrap();
    let rec_s = serde_json::to_string(&rec).unwrap();
    let mut lost = Vec::new();
    let mut not_normal = Vec::new();
    for bad in [
        r#""giant""#,
        r#""""#,
        r#""Large""#,
        r#""LARGE""#,
        "5",
        "-1",
        "1.5",
        "true",
        "null",
        "[\"large\"]",
        r#"{"Large": 1}"#,
    ] {
        let text = format!(
            r#"{{"show_scales": false, "theme": "dark", "cursor_marks": {bad}, "recent": [{rec_s}]}}"#
        );
        std::fs::write(&f, &text).unwrap();
        let s = Settings::load_from(&f);
        if s.cursor_marks != MarkSize::Normal {
            not_normal.push(bad);
        }
        if s.show_scales || s.recent.paths().len() != 1 || s.theme != ThemeChoice::Dark {
            lost.push(bad);
        }
    }
    // For comparison (printed, not asserted): the same with a corrupt `theme`.
    std::fs::write(&f, r#"{"show_scales": false, "theme": 5}"#).unwrap();
    println!(
        "corrupt theme keeps Show scales off: {}",
        !Settings::load_from(&f).show_scales
    );
    assert!(not_normal.is_empty(), "not Normal: {not_normal:?}");
    assert!(
        lost.is_empty(),
        "a corrupt cursor_marks reset the whole settings.json (Show scales, Theme, Open \
         Recent lost) for the values {lost:?}"
    );
    // The good values, any field order, whitespace.
    for (good, want) in [
        (r#" "large" "#, MarkSize::Large),
        (r#""normal""#, MarkSize::Normal),
    ] {
        std::fs::write(
            &f,
            format!(r#"{{"cursor_marks":{good},"show_scales":false}}"#),
        )
        .unwrap();
        assert_eq!(Settings::load_from(&f).cursor_marks, want, "{good}");
    }
    // Truncated file: defaults, no panic.
    std::fs::write(&f, r#"{"cursor_marks": "lar"#).unwrap();
    assert_eq!(Settings::load_from(&f).cursor_marks, MarkSize::Normal);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `--cursor-marks large` over a remembered Normal: another option saved from the menu
/// writes `normal` (the flag is not persisted); choosing Normal in Cursor marks while the
/// flag is in force switches the style and writes `normal`; only an explicit Large writes
/// `large`. And the reverse (`--cursor-marks normal` over a remembered Large).
#[test]
fn flag_override_is_not_persisted_after_a_menu_change() {
    let dir = tmp("flag");
    let f = dir.join("settings.json");

    let mut r = Run::with(StartupOptions {
        cursor_marks: Some(MarkSize::Large),
        ..Default::default()
    });
    assert_eq!(marker_tri::mark_size(), MarkSize::Large);
    // Another option changed (Show scales) and saved.
    let ctx = r.a.ctx.clone();
    r.a.choose_show_scales(&ctx, false);
    r.a.settings.save_to(&f).unwrap();
    let saved = Settings::load_from(&f);
    assert!(!saved.show_scales);
    assert_eq!(
        saved.cursor_marks,
        MarkSize::Normal,
        "the flag is not written"
    );
    assert_eq!(
        marker_tri::mark_size(),
        MarkSize::Large,
        "still Large this run"
    );
    // The same menu, Normal chosen.
    r.a.choose_cursor_marks(MarkSize::Normal);
    r.a.settings.save_to(&f).unwrap();
    assert_eq!(marker_tri::mark_size(), MarkSize::Normal);
    assert_eq!(Settings::load_from(&f).cursor_marks, MarkSize::Normal);
    // Explicit Large: remembered.
    r.a.choose_cursor_marks(MarkSize::Large);
    r.a.settings.save_to(&f).unwrap();
    assert_eq!(Settings::load_from(&f).cursor_marks, MarkSize::Large);
    drop(r);

    // The reverse: remembered Large, `--cursor-marks normal` for this run. (Settings are
    // not read from disk in tests; the remembered value is put in as `with_context` would
    // load it.)
    let mut r = Run::with(StartupOptions {
        cursor_marks: Some(MarkSize::Normal),
        ..Default::default()
    });
    r.a.settings = Settings::load_from(&f);
    assert_eq!(marker_tri::mark_size(), MarkSize::Normal);
    let ctx = r.a.ctx.clone();
    r.a.choose_show_scales(&ctx, true);
    r.a.settings.save_to(&f).unwrap();
    assert_eq!(
        Settings::load_from(&f).cursor_marks,
        MarkSize::Large,
        "the remembered Large survives a run with --cursor-marks normal"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Screenshot mode with `--cursor-marks large`: the run uses Large (the triangles of the V
/// markers it places are the doubled, outlined ones) and nothing is remembered (screenshot
/// mode never saves the settings); without the flag a screenshot uses Normal, whatever the
/// remembered choice (screenshot mode does not read settings.json).
#[test]
fn screenshot_mode_with_cursor_marks_large() {
    let d = tmp("shot");
    let path = wav(&d, "a.wav", 3, 16_000);
    for (flag, want) in [
        (Some(MarkSize::Large), MarkSize::Large),
        (None, MarkSize::Normal),
    ] {
        let mut r = Run::with(StartupOptions {
            files: vec![path.clone()],
            screenshot: Some(crate::screenshot::ScreenshotOptions {
                path: d.join("shot.png"),
                select_time: Some((0.5, 1.0)),
                select_freq: Some((1000.0, 2000.0)),
                // Long: the watchdog exits the whole test process 15 s after the timeout.
                timeout: Duration::from_secs(3600),
            }),
            cursor_marks: flag,
            ..Default::default()
        });
        assert!(!r.a.persist_settings, "screenshot mode does not save");
        assert_eq!(marker_tri::mark_size(), want, "{flag:?}");
        assert_eq!(
            r.a.settings.cursor_marks,
            MarkSize::Normal,
            "not remembered"
        );
        let t0 = Instant::now();
        loop {
            r.frames(1);
            r.a.poll_jobs();
            if !r.a.graph.ids().is_empty() && r.a.jobs.is_empty() {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "screenshot load");
            std::thread::sleep(Duration::from_millis(5));
        }
        r.frames(4);
        let id = r.a.graph.ids()[0];
        assert_eq!(r.sel(id).time, Some((4000, 8000)), "markers placed");
        let plot = r.plot(id);
        assert_style(&r.top_tris(plot), want, "screenshot ▼");
        assert_style(&r.left_tris(plot), want, "screenshot ▶");
    }
    let _ = std::fs::remove_dir_all(&d);
}
