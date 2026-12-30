//! U-34 follow-up: Options ▸ Cursor marks. Normal (the default) paints the marker triangles
//! and the fixed marker's edge mark exactly as before GitHub #32 (plain, 5 × 8 / 6 × 8, no
//! outline) and grabs them over the old bands; Large paints the doubled, outlined ones and
//! grabs over their drawn area. The choice is remembered and `--cursor-marks` overrides it
//! for one run.

use super::*;
use crate::loader::LoadSource;
use crate::marker_tri::{self, MarkSize, TriDir};
use crate::sonogram_view::{FIXED_COLOR, SonoState, V_COLOR, palette_floor};
use egui::{Event, Modifiers, PointerButton, Pos2, pos2};
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);
const SR: f64 = 8000.0;

struct Run {
    a: SaApp,
    time: f64,
    shapes: Vec<egui::Shape>,
}

fn flatten(s: &egui::Shape, out: &mut Vec<egui::Shape>) {
    match s {
        egui::Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
        s => out.push(s.clone()),
    }
}

impl Run {
    fn with(opts: StartupOptions) -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, opts),
            time: 0.0,
            shapes: Vec::new(),
        }
    }

    fn new() -> Run {
        Run::with(StartupOptions::default())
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

    fn wheel(&mut self, p: Pos2, delta: egui::Vec2) {
        self.frame(vec![
            Event::PointerMoved(p),
            Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta,
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: Modifiers::NONE,
            },
        ]);
        self.frames(30);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
    }

    fn open(&mut self, path: &Path) -> DocId {
        let n = self.a.graph.len();
        self.a
            .start_load(path.to_path_buf(), LoadSource::Wav(ChannelSelection::LEFT));
        let t0 = Instant::now();
        loop {
            self.a.poll_jobs();
            if self.a.graph.len() == n + 1 && self.a.jobs.is_empty() {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(90), "open timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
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

    fn settle_sel(&mut self, id: DocId, s: Selection) {
        self.a.graph.get_mut(id).unwrap().selection = s;
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
    }

    /// Fill colours of the painted triangles whose corners are `pts` (±0.3 pt).
    fn triangles_at(&self, pts: [Pos2; 3]) -> Vec<egui::Color32> {
        self.shapes
            .iter()
            .filter_map(|s| match s {
                egui::Shape::Path(p)
                    if p.points.len() == 3
                        && p.points
                            .iter()
                            .zip(pts.iter())
                            .all(|(a, b)| (*a - *b).length() < 0.3) =>
                {
                    Some(p.fill)
                }
                _ => None,
            })
            .collect()
    }

    /// Painted triangles with a corner within `r` points of `c`.
    fn triangles_near(&self, c: Pos2, r: f32) -> usize {
        self.shapes
            .iter()
            .filter(|s| match s {
                egui::Shape::Path(p) => {
                    p.points.len() == 3 && p.points.iter().any(|q| (*q - c).length() <= r)
                }
                _ => false,
            })
            .count()
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u34o-{tag}-{}", std::process::id()));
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

/// Normal is the default and paints the sonogram's ▼ / ▶ exactly as before #32 — one plain
/// triangle, (x ± 5, top) → (x, top + 8) and (left, y ± 5) → (left + 8, y) — with no outline;
/// Options ▸ Cursor marks ▸ Large paints the doubled ones over a complementary outline, and
/// is remembered in the settings.
#[test]
fn normal_by_default_large_on_choice() {
    let d = tmp("paint");
    let mut r = Run::new();
    assert_eq!(marker_tri::mark_size(), MarkSize::Normal);
    assert_eq!(r.a.settings.cursor_marks, MarkSize::Normal);
    let id = r.open(&wav(&d, "a.wav", 3, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    r.settle_sel(
        id,
        Selection::default()
            .with_time(4000, 8000)
            .with_freq(1000.0, 2000.0),
    );
    let plot = r.plot(id);
    let (x, y) = (r.x_of(id, 4000), r.y_of(id, 1000.0));
    let t = plot.top();
    let l = plot.left();
    let old_v = [pos2(x - 5.0, t), pos2(x + 5.0, t), pos2(x, t + 8.0)];
    let old_h = [pos2(l, y + 5.0), pos2(l, y - 5.0), pos2(l + 8.0, y)];
    assert_eq!(r.triangles_at(old_v), vec![V_COLOR], "old ▼");
    assert_eq!(r.triangles_at(old_h).len(), 1, "old ▶");
    // No outline: the only triangle at the ▼'s tip / the ▶'s tip is the fill.
    assert_eq!(r.triangles_near(pos2(x, t + 8.0), 4.0), 1);
    assert_eq!(r.triangles_near(pos2(l + 8.0, y), 4.0), 1);

    r.a.choose_cursor_marks(MarkSize::Large);
    r.frames(2);
    assert_eq!(r.a.settings.cursor_marks, MarkSize::Large);
    let big = MarkSize::Large.marker();
    let v_base = pos2(x, t);
    assert_eq!(r.triangles_at(old_v), vec![], "no small ▼ any more");
    assert_eq!(
        r.triangles_at(big.points(v_base, TriDir::Down)),
        vec![V_COLOR],
        "doubled ▼"
    );
    let bg = palette_floor(r.a.views[&id].sono.palette);
    assert_eq!(
        r.triangles_at(big.outer_points(v_base, TriDir::Down)),
        vec![marker_tri::outline_color(V_COLOR, bg)],
        "outline of the ▼"
    );
    assert_eq!(
        r.triangles_at(big.outer_points(pos2(l, y), TriDir::Right))
            .len(),
        1,
        "outline of the ▶"
    );

    r.a.choose_cursor_marks(MarkSize::Normal);
    r.frames(2);
    assert_eq!(r.triangles_at(old_v), vec![V_COLOR], "back to the old ▼");
    assert_eq!(r.a.settings.cursor_marks, MarkSize::Normal);
    let _ = std::fs::remove_dir_all(&d);
}

/// The fixed marker's red edge mark off screen: in Normal the pre-#32 triangle (base at
/// left + 8 from top to top + 12, tip at the plot's edge, centre 4 pt inside), plain; in
/// Large the 6 × 10 mark with its closed outline. Right-clicking the mark frees the marker
/// in both.
#[test]
fn edge_mark_per_style() {
    let d = tmp("edge");
    for size in [MarkSize::Normal, MarkSize::Large] {
        let mut r = Run::new();
        r.a.choose_cursor_marks(size);
        let id = r.open(&wav(&d, "a.wav", 3, 80_000));
        r.frames(3);
        r.set_range(id, [2.0, 4.0, 0.0, 4000.0]);
        r.settle_sel(id, Selection::default().with_time(20_000, 24_000));
        let plot = r.plot(id);
        r.right_click(pos2(r.x_of(id, 20_000) + 1.0, plot.center().y));
        assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(20_000), "{size:?}");
        r.wheel(plot.center(), egui::vec2(0.0, -1500.0));
        let [t0, ..] = r.range(id);
        assert!(
            t0 > 20_000.0 / SR,
            "{size:?}: fixed marker off screen: {t0}"
        );
        let (l, t) = (plot.left(), plot.top());
        let inset = crate::sonogram_view::fixed_edge_inset();
        match size {
            MarkSize::Normal => {
                assert_eq!(inset, 4.0);
                // TriSize::points order for ◀: base corners, then the tip.
                let old = [pos2(l + 8.0, t), pos2(l + 8.0, t + 12.0), pos2(l, t + 6.0)];
                assert_eq!(r.triangles_at(old), vec![FIXED_COLOR]);
                assert_eq!(r.triangles_near(pos2(l, t + 6.0), 3.0), 1, "no outline");
            }
            MarkSize::Large => {
                assert!(inset > 7.0, "{inset}");
                let s = MarkSize::Large.edge_mark();
                let b = s.closed_bounds(Pos2::ZERO, TriDir::Left);
                let base = pos2(l - b.left(), t - b.top());
                assert_eq!(
                    r.triangles_at(s.points(base, TriDir::Left)),
                    vec![FIXED_COLOR]
                );
                assert_eq!(
                    r.triangles_at(s.closed_outer_points(base, TriDir::Left))
                        .len(),
                    1,
                    "closed outline"
                );
            }
        }
        r.right_click(pos2(l + inset, t + 4.0));
        assert_eq!(r.a.views[&id].sono.fixed_marker(), None, "{size:?}: freed");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Picking follows the style: in Normal the ▼ grabs within the old 5 pt of its line and the
/// old 10 pt band; 8 pt beside the line is a plain press (a new pair). In Large the same
/// 8 pt press and a press 15 pt deep grab the marker.
#[test]
fn picking_per_style() {
    let d = tmp("pick");
    let path = wav(&d, "a.wav", 6, 16_000);
    let orig = Selection::default()
        .with_time(4000, 8000)
        .with_freq(1000.0, 2000.0);
    for size in [MarkSize::Normal, MarkSize::Large] {
        let mut r = Run::new();
        r.a.choose_cursor_marks(size);
        let id = r.open(&path);
        r.frames(3);
        r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
        r.settle_sel(id, orig);
        let plot = r.plot(id);
        let xe = r.x_of(id, 8000);
        let moved = |r: &mut Run, p: Pos2| {
            r.settle_sel(id, orig);
            r.drag(p, p + egui::vec2(60.0, 0.0));
            let (s, e) = r.sel(id).time.unwrap();
            s == 4000 && e > 8000 + 300
        };
        // Within the line's pick, in the band: both styles.
        assert!(moved(&mut r, pos2(xe + 4.0, plot.top() + 1.0)), "{size:?}");
        assert!(moved(&mut r, pos2(xe, plot.top() + 9.0)), "{size:?}");
        let wide = moved(&mut r, pos2(xe + 8.0, plot.top() + 1.0));
        let deep = moved(&mut r, pos2(xe, plot.top() + 15.0));
        match size {
            MarkSize::Normal => {
                assert!(!wide, "Normal: 8 pt beside the ▼ is a plain press");
                assert!(!deep, "Normal: below the 10 pt band");
            }
            MarkSize::Large => {
                assert!(wide, "Large: on the drawn ▼");
                assert!(deep, "Large: in the 20 pt band");
            }
        }
        // H ▶: 4 pt off the line in the left band grabs in both; 9 pt only in Large.
        let yh = r.y_of(id, 2000.0);
        for (dy, want) in [(4.0, true), (9.0, size == MarkSize::Large)] {
            r.settle_sel(id, orig);
            let p = pos2(plot.left() + 1.0, yh - dy);
            r.drag(p, p - egui::vec2(0.0, 60.0));
            let (lo, hi) = r.sel(id).freq.unwrap();
            assert_eq!(
                lo == 1000.0 && hi > 2100.0,
                want,
                "{size:?} ▶ {dy} pt: {lo} {hi}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// The choice is remembered (settings.json) and `--cursor-marks` wins for one run without
/// being written back.
#[test]
fn choice_is_remembered_and_the_flag_overrides_it() {
    let dir = std::env::temp_dir().join(format!("sa-u34o-settings-{}", std::process::id()));
    let f = dir.join("settings.json");
    let _ = std::fs::remove_dir_all(&dir);
    // Missing (a file written before the option) or unknown: Normal.
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(&f, r#"{"show_scales": false}"#).unwrap();
    assert_eq!(
        crate::settings::Settings::load_from(&f).cursor_marks,
        MarkSize::Normal
    );
    std::fs::write(&f, r#"{"cursor_marks": "giant"}"#).unwrap();
    let s = crate::settings::Settings::load_from(&f);
    assert_eq!(s.cursor_marks, MarkSize::Normal);
    // Chosen in the menu, saved, loaded again.
    let mut r = Run::new();
    r.a.choose_cursor_marks(MarkSize::Large);
    r.a.settings.save_to(&f).unwrap();
    let text = std::fs::read_to_string(&f).unwrap();
    assert!(text.contains(r#""cursor_marks": "large""#), "{text}");
    assert_eq!(
        crate::settings::Settings::load_from(&f).cursor_marks,
        MarkSize::Large
    );
    // The flag for one run: applied, the remembered choice untouched.
    let r = Run::with(StartupOptions {
        cursor_marks: Some(MarkSize::Large),
        ..Default::default()
    });
    assert_eq!(marker_tri::mark_size(), MarkSize::Large);
    assert_eq!(r.a.settings.cursor_marks, MarkSize::Normal);
    let r = Run::new();
    assert_eq!(marker_tri::mark_size(), MarkSize::Normal);
    drop(r);
    let _ = std::fs::remove_dir_all(&dir);
}
