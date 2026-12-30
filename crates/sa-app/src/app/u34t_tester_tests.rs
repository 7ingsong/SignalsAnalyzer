//! Tester's workflow / edge-case tests of U-34 (GitHub #32: doubled, outlined marker
//! triangles) on the whole application in a headless egui context with synthetic pointer
//! events. Cases the developer's suite does not cover:
//!
//! * V markers at the plot's left and right edges (half of each ▼ outside the plot): grabbed
//!   and right-clicked inside the plot over the outer half of the triangle;
//! * V markers closer than 2 × the ▼ pick: in the band the nearer one is grabbed / fixed,
//!   on the time scale under the plot Between still moves both (the scale keeps its line
//!   pick, U-34);
//! * Undo / Redo after a drag that started on the new (outer) grab area of a ▼ and an ▶;
//! * switching the sonogram palette: the painted outline follows the palette's floor and
//!   contrasts with the fill;
//! * the corner of the top and left bands (`edge_zone` with the U-34 sizes).

use super::*;
use crate::loader::LoadSource;
use crate::marker_tri::{self, MarkSize, TriDir, TriSize};
use crate::markers::{LinePos, Zone};
use crate::sonogram_view::{SonoState, V_COLOR, edge_zone, palette_floor};
use egui::{Event, Modifiers, PointerButton, Pos2, pos2};
use std::time::{Duration, Instant};

/// The Large ▼ / ▶ (Options ▸ Cursor marks ▸ Large, set by [`Run::new`]).
const MARKER: TriSize = MarkSize::Large.marker();
const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);
const SR: f64 = 8000.0;
/// The sonogram's H marker colour (`sonogram_view::H_COLOR`, private there).
const H_FILL: egui::Color32 = egui::Color32::from_rgb(255, 110, 255);

struct Run {
    a: SaApp,
    time: f64,
    /// Shapes painted by the last frame.
    shapes: Vec<egui::Shape>,
}

fn flatten(s: &egui::Shape, out: &mut Vec<egui::Shape>) {
    match s {
        egui::Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
        s => out.push(s.clone()),
    }
}

impl Run {
    fn new() -> Run {
        let a = SaApp::with_context(egui::Context::default(), None, Default::default());
        // Options ▸ Cursor marks ▸ Large (the app starts with the default, Normal).
        marker_tri::set_mark_size(MarkSize::Large);
        Run {
            a,
            time: 0.0,
            shapes: Vec::new(),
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
        let mut shapes = Vec::new();
        for c in &out.shapes {
            flatten(&c.shape, &mut shapes);
        }
        self.shapes = shapes;
        out.drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn press(&mut self, p: Pos2, button: PointerButton, pressed: bool) {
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
        self.press(p, PointerButton::Secondary, true);
        self.press(p, PointerButton::Secondary, false);
        self.frames(2);
    }

    /// Left drag from `p0` to `p1` in steps, then a pause (one Undo step per drag).
    fn drag(&mut self, p0: Pos2, p1: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p0)]);
        self.press(p0, PointerButton::Primary, true);
        for k in 1..=10 {
            let p = p0 + (p1 - p0) * (k as f32 / 10.0);
            self.frame(vec![Event::PointerMoved(p)]);
        }
        self.press(p1, PointerButton::Primary, false);
        self.frames(3);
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

    fn sel(&self, id: DocId) -> Selection {
        self.a.graph.get(id).unwrap().selection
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

    /// Markers set and committed (no pending Undo edit).
    fn settle_sel(&mut self, id: DocId, s: Selection) {
        self.a.graph.get_mut(id).unwrap().selection = s;
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
    }

    fn fixed(&self, id: DocId) -> Option<usize> {
        self.a.views[&id].sono.fixed_marker()
    }

    fn undo(&mut self) {
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, Command::Undo);
        self.frames(2);
    }

    fn redo(&mut self) {
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, Command::Redo);
        self.frames(2);
    }

    /// Fill colour of the painted triangle whose corners are `pts` (±0.5 pt), if any.
    fn triangle_fill(&self, pts: [Pos2; 3]) -> Option<egui::Color32> {
        self.shapes.iter().find_map(|s| match s {
            egui::Shape::Path(p)
                if p.points.len() == 3
                    && p.points
                        .iter()
                        .zip(pts.iter())
                        .all(|(a, b)| (*a - *b).length() < 0.5) =>
            {
                Some(p.fill)
            }
            _ => None,
        })
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u34t-{tag}-{}", std::process::id()));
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

/// V markers on the plot's left and right edges (t = 0 and the record's end, with the whole
/// record shown): each ▼ is half outside the plot, and its inner half — out to the outline,
/// beyond the old 5 pt — grabs that marker alone; a right click there fixes it (no popup).
#[test]
fn markers_on_the_plot_edges_grab_by_their_inner_half() {
    let d = tmp("edges");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 3, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    let orig = Selection::default().with_time(0, 16_000);
    r.settle_sel(id, orig);
    let plot = r.plot(id);
    let (xs, xe) = (r.x_of(id, 0), r.x_of(id, 16_000));
    assert!((xs - plot.left()).abs() < 0.5, "{xs} {plot:?}");
    assert!((xe - plot.right()).abs() < 0.5, "{xe} {plot:?}");
    let inner = MARKER.outer_half() - 1.0;
    assert!(inner > 10.0, "doubled: {inner}");
    let y = plot.top() + 2.0;

    // Left ▼: 11 pt inside the plot, still on its drawn half.
    let p = pos2(xs + inner, y);
    r.drag(p, p + egui::vec2(80.0, 0.0));
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(e, 16_000, "right marker untouched");
    assert!(s > 500, "left marker moved: {s}");

    // Right ▼, likewise from the right edge.
    r.settle_sel(id, orig);
    let p = pos2(xe - inner, y);
    r.drag(p, p - egui::vec2(80.0, 0.0));
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(s, 0, "left marker untouched");
    assert!(e < 15_500, "right marker moved: {e}");

    // Right clicks on the inner halves fix the marker of that edge, again frees it.
    r.settle_sel(id, orig);
    r.right_click(pos2(xe - inner, y));
    assert_eq!(r.fixed(id), Some(16_000));
    assert!(!r.a.views[&id].sono.menu_open(), "no popup on a ▼");
    r.right_click(pos2(xe - inner, y));
    assert_eq!(r.fixed(id), None);
    r.right_click(pos2(xs + inner, y));
    assert_eq!(r.fixed(id), Some(0));
    r.right_click(pos2(xs + inner, y));
    assert_eq!(r.fixed(id), None);
    let _ = std::fs::remove_dir_all(&d);
}

/// Two V markers 16 pt apart (less than 2 × the ▼ pick, ≈ 24.7 pt: the triangles overlap).
/// In the ▼ band the nearer marker is grabbed and right-clicked — there is no Between there,
/// a press always lands on one triangle; on the time scale under the plot the pick is the
/// line's 5 pt, so the middle of the pair is Between and both move with dT kept (U-5).
#[test]
fn close_v_markers_pick_the_nearer_and_the_scale_keeps_between() {
    let d = tmp("close");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 4, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    let plot = r.plot(id);
    let per_pt = 16_000.0 / f64::from(plot.width());
    let s0 = 6000;
    let e0 = s0 + (16.0 * per_pt).round() as usize;
    let orig = Selection::default().with_time(s0, e0);
    // Half of the 60 pt drags, in samples.
    let moved = (30.0 * per_pt) as usize;
    r.settle_sel(id, orig);
    let (xs, xe) = (r.x_of(id, s0), r.x_of(id, e0));
    assert!(
        (xe - xs) < 2.0 * MARKER.pick() && (xe - xs) > 2.0 * crate::markers::PICK_PX,
        "{xs} {xe}"
    );
    let y = plot.top() + 3.0;
    let mid = 0.5 * (xs + xe);

    // 3 pt left of the right marker (13 pt right of the left one, outside its ▼): right.
    let p = pos2(xe - 3.0, y);
    r.drag(p, p + egui::vec2(60.0, 0.0));
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(s, s0, "left untouched");
    assert!(e > e0 + moved, "right moved: {e}");

    // 5 pt right of the left marker (11 pt from the right one, on both ▼): the nearer, left.
    r.settle_sel(id, orig);
    let p = pos2(xs + 5.0, y);
    r.drag(p, p - egui::vec2(60.0, 0.0));
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(e, e0, "right untouched");
    assert!(s + moved < s0, "left moved: {s}");

    // 5 pt left of the right marker: the right one.
    r.settle_sel(id, orig);
    let p = pos2(xe - 5.0, y);
    r.drag(p, p + egui::vec2(60.0, 0.0));
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(s, s0, "left untouched (5 pt)");
    assert!(e > e0 + moved, "right moved (5 pt): {e}");

    // The middle of the band: on both triangles — exactly one marker moves (the other is
    // kept), not the pair.
    r.settle_sel(id, orig);
    let p = pos2(mid, y);
    r.drag(p, p + egui::vec2(60.0, 0.0));
    let (s, e) = r.sel(id).time.unwrap();
    // (A marker dragged across the other swaps the order: compare as a set.)
    assert!(
        [s, e].contains(&s0) != [s, e].contains(&e0),
        "one marker in the band middle: {s} {e}"
    );

    // The time scale under the plot: the middle is Between — both move, dT kept.
    r.settle_sel(id, orig);
    let p = pos2(mid, plot.bottom() + 8.0);
    r.drag(p, p + egui::vec2(60.0, 0.0));
    let (s, e) = r.sel(id).time.unwrap();
    assert!(s > s0 + moved, "both moved on the scale: {s} {e}");
    assert_eq!(e - s, e0 - s0, "dT kept");

    // Right clicks in the band fix the nearer marker.
    r.settle_sel(id, orig);
    r.right_click(pos2(xe - 5.0, y));
    assert_eq!(r.fixed(id), Some(e0), "nearer: right");
    r.right_click(pos2(xe - 5.0, y));
    assert_eq!(r.fixed(id), None);
    r.right_click(pos2(xs + 5.0, y));
    assert_eq!(r.fixed(id), Some(s0), "nearer: left");
    r.right_click(pos2(xs + 5.0, y));
    assert_eq!(r.fixed(id), None);
    let _ = std::fs::remove_dir_all(&d);
}

/// Undo / Redo of drags that started on the new grab area only (the ▼'s outline beside the
/// line, the ▶'s outline above its line — both beyond the old 5 pt): one step each, back to
/// the exact markers.
#[test]
fn undo_redo_after_drags_on_the_outer_grab_area() {
    let d = tmp("undo");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 5, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    let orig = Selection::default()
        .with_time(4000, 8000)
        .with_freq(1000.0, 2000.0);
    r.settle_sel(id, orig);
    let plot = r.plot(id);
    let edge = MARKER.outer_half() - 0.5;
    assert!(edge > 2.0 * crate::markers::PICK_PX);

    // ▼ of the left marker, at its outer edge left of the line (outside the pair).
    let p = pos2(r.x_of(id, 4000) - edge, plot.top() + 2.0);
    r.drag(p, p - egui::vec2(50.0, 0.0));
    let moved_v = r.sel(id);
    let (s, e) = moved_v.time.unwrap();
    assert_eq!(e, 8000);
    assert!(s + 300 < 4000, "left marker moved: {s}");
    assert_eq!(moved_v.freq, orig.freq);

    // ▶ of the lower H marker, at its outer edge below the line (outside the pair).
    let p = pos2(plot.left() + 1.0, r.y_of(id, 1000.0) + edge);
    r.drag(p, p + egui::vec2(0.0, 40.0));
    let moved_h = r.sel(id);
    let (lo, hi) = moved_h.freq.unwrap();
    assert_eq!(hi, 2000.0);
    assert!(lo < 900.0, "lower H moved: {lo}");
    assert_eq!(moved_h.time, moved_v.time);

    r.undo();
    assert_eq!(r.sel(id), moved_v, "undo of the ▶ drag");
    r.undo();
    assert_eq!(r.sel(id), orig, "undo of the ▼ drag");
    r.redo();
    assert_eq!(r.sel(id), moved_v, "redo of the ▼ drag");
    r.redo();
    assert_eq!(r.sel(id), moved_h, "redo of the ▶ drag");
    let _ = std::fs::remove_dir_all(&d);
}

/// Switching the sonogram's palette: every painted ▼ / ▶ outline is `outline_color` of its
/// fill over the new palette's floor, and contrasts with the fill (≥ 1.5 : 1), for all
/// palettes and back to the first.
#[test]
fn palette_switch_repaints_a_valid_outline() {
    let d = tmp("palette");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 6, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    r.settle_sel(
        id,
        Selection::default()
            .with_time(4000, 8000)
            .with_freq(1000.0, 2000.0),
    );
    let plot = r.plot(id);
    let mut order: Vec<sa_render::Palette> = sa_render::Palette::ALL.to_vec();
    order.push(sa_render::Palette::ALL[0]);
    for p in order {
        r.a.views.get_mut(&id).unwrap().sono.palette = p;
        r.frames(3);
        let bg = palette_floor(p);
        let v_tri = MARKER.outer_points(pos2(r.x_of(id, 4000), plot.top()), TriDir::Down);
        let h_tri = MARKER.outer_points(pos2(plot.left(), r.y_of(id, 1000.0)), TriDir::Right);
        for (what, pts, fill) in [("▼", v_tri, V_COLOR), ("▶", h_tri, H_FILL)] {
            let got = r
                .triangle_fill(pts)
                .unwrap_or_else(|| panic!("{p:?}: the {what} outline is painted"));
            assert_eq!(got, marker_tri::outline_color(fill, bg), "{p:?} {what}");
            assert!(
                marker_tri::contrast(got, fill) >= marker_tri::MIN_CONTRAST,
                "{p:?} {what}: {got:?} on {fill:?}"
            );
            assert_eq!(got.a(), 255, "{p:?} {what}: opaque outline");
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// The corner where the top (▼, 20 pt) and left (▶, 20 pt) bands overlap: a V ▼ in reach
/// wins over an H ▶ in reach; an ▶ alone there is the frequency scale; a ▼ alone the time
/// scale; neither in reach (nor between) is the plain plot. Just below the 20 pt band the
/// ▼ no longer grabs.
#[test]
fn corner_of_the_doubled_bands() {
    marker_tri::set_mark_size(MarkSize::Large);
    let sono_tris = crate::sonogram_view::sono_tris();
    let plot = egui::Rect::from_min_size(pos2(100.0, 100.0), egui::vec2(600.0, 400.0));
    let (l, t) = (plot.left(), plot.top());
    let p = pos2(l + 15.0, t + 15.0);
    let lines = |v: Option<(f32, f32)>, h: Option<(f32, f32)>| LinePos { v, h };
    let far_v = Some((l + 300.0, l + 400.0));
    let far_h = Some((t + 300.0, t + 350.0));
    // Both in reach (V 10 pt, H 8 pt away): the ▼ wins.
    let both = lines(Some((l + 25.0, l + 400.0)), Some((t + 7.0, t + 350.0)));
    assert_eq!(
        edge_zone(plot, p, &both, None, sono_tris),
        Some(Zone::TimeAxis)
    );
    // ▶ only (V 14 pt away, beyond the ▼'s ≈ 12.4 pt; outside the pair).
    let h_only = lines(Some((l + 29.0, l + 400.0)), Some((t + 7.0, t + 350.0)));
    assert_eq!(
        edge_zone(plot, p, &h_only, None, sono_tris),
        Some(Zone::FreqAxis)
    );
    // ▼ only.
    let v_only = lines(Some((l + 25.0, l + 400.0)), far_h);
    assert_eq!(
        edge_zone(plot, p, &v_only, None, sono_tris),
        Some(Zone::TimeAxis)
    );
    // Neither (both pairs elsewhere, the press outside them).
    assert_eq!(
        edge_zone(plot, p, &lines(far_v, far_h), None, sono_tris),
        None
    );
    // Below the ▼ band (21 pt down), the ▼ 3 pt away: not a V grab; the ▶ band still is
    // the left band (x 15 pt) but no ▶ is in reach → plain plot.
    let below = pos2(l + 15.0, t + MARKER.band() + 1.0);
    let v_near = lines(Some((l + 18.0, l + 400.0)), far_h);
    assert_eq!(edge_zone(plot, below, &v_near, None, sono_tris), None);
    // The fixed marker's mark in the corner (left edge) grabs like a ▼.
    let fx = Some(l + crate::sonogram_view::fixed_edge_inset());
    assert_eq!(
        edge_zone(plot, p, &lines(far_v, far_h), fx, sono_tris),
        Some(Zone::TimeAxis)
    );
}
