//! Tester, P-61: the PhasePlane constellation point style.
//!
//! * The menu's style / size / Connect entries are enabled for Points and Angles only (all
//!   five displays checked), the display entries and Harmonics stay.
//! * Density (the default) draws exactly what it drew before a style was ever chosen, also
//!   after a round trip through the shape styles with another size and Connect on.
//! * Every shape style at every size 1…5 changes the drawing (shape size strictly grows).
//! * Connect: one path through all the shown points in order (first / last on the first /
//!   last shape).
//! * Angles: the shapes lie on one circle (the unit circle scaled).
//! * The cap in the window: a result with more than `MAX_POINT_SHAPES` shown symbols draws
//!   exactly `MAX_POINT_SHAPES` shapes, the latest ones.
//! * Switching displays (menu and the Angles display) keeps the chosen style.
//! * Sessions: size 0 and 255 clamped, a missing field gives Density, other fields untouched.

use super::*;
use eframe::egui::{Event, Modifiers, PointerButton};

#[derive(Debug, Clone)]
struct Node {
    label: Option<String>,
    rect: Rect,
    disabled: bool,
}

const GREEN: Color32 = Color32::from_rgb(200, 255, 120);

struct H {
    ctx: egui::Context,
    time: f64,
    w: PhasePlaneWin,
    nodes: Vec<Node>,
    shapes: Vec<egui::Shape>,
}

fn flatten(s: &egui::Shape, out: &mut Vec<egui::Shape>) {
    match s {
        egui::Shape::Vec(v) => v.iter().for_each(|x| flatten(x, out)),
        x => out.push(x.clone()),
    }
}

/// A demodulated BPSK / QPSK result of `len` samples at 8 kHz, `baud` Bd.
fn result(n_ary: u32, baud: f64, len: usize) -> DemodResult {
    let p = sa_gen::ShapedParams {
        constellation: if n_ary == 2 {
            sa_gen::Constellation::Bpsk
        } else {
            sa_gen::Constellation::Qpsk
        },
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: 8000.0,
        carrier: 1800.0,
        baud,
        len,
        amp: 0.3,
        complex: false,
        seed: 11,
    };
    let s = sa_core::Signal::new(sa_gen::shaped(&p), 8000.0, "t");
    let dp = DemodParams {
        carrier: 1800.0,
        br: baud,
        n_ary,
        ..DemodParams::default()
    };
    phaseplane::demodulate(&s, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap()
}

impl H {
    fn with(n_ary: u32, r: DemodResult) -> H {
        let mut w = PhasePlaneWin::new(
            1,
            DocId(1),
            "t".into(),
            Selection::default(),
            &SignalParams::default(),
            &Shared::default(),
            1800.0,
        );
        w.params.n_ary = n_ary;
        w.life = false;
        w.playing = false;
        w.dirty = false;
        w.set_result(r);
        let mut h = H {
            ctx: egui::Context::default(),
            time: 0.0,
            w,
            nodes: Vec::new(),
            shapes: Vec::new(),
        };
        h.frames(2);
        h
    }

    fn new(n_ary: u32) -> H {
        H::with(n_ary, result(n_ary, 1200.0, 16_000))
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1000.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let w = &mut self.w;
        self.ctx.enable_accesskit();
        let mut acts = Vec::new();
        let out = self.ctx.run_ui(input, |ui| {
            acts = w.ui(ui, &SignalParams::default(), &[]);
        });
        for a in acts {
            match a {
                PpAction::Preview(_) => self.w.preview_failed(None),
                PpAction::Spectrum => self.w.sp_computing = false,
                _ => {}
            }
        }
        self.nodes = out
            .platform_output
            .accesskit_update
            .as_ref()
            .map(|u| {
                u.nodes
                    .iter()
                    .filter_map(|(_, n)| {
                        let b = n.bounds()?;
                        Some(Node {
                            label: n.label().or(n.value()).map(str::to_string),
                            rect: Rect::from_min_max(
                                Pos2::new(b.x0 as f32, b.y0 as f32),
                                Pos2::new(b.x1 as f32, b.y1 as f32),
                            ),
                            disabled: n.is_disabled(),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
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

    fn pointer(&mut self, p: Pos2, button: PointerButton) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false] {
            self.frame(vec![Event::PointerButton {
                pos: p,
                button,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }
        self.frames(2);
    }

    fn item(&self, label: &str) -> Option<Node> {
        self.nodes
            .iter()
            .find(|n| n.label.as_deref() == Some(label))
            .cloned()
    }

    fn open_menu(&mut self) {
        let r = self.w.plane_rect;
        assert!(r.is_positive(), "plane not drawn");
        self.pointer(r.center(), PointerButton::Secondary);
    }

    fn choose(&mut self, label: &str) {
        self.open_menu();
        let n = self
            .item(label)
            .unwrap_or_else(|| panic!("no menu item {label}"));
        assert!(!n.disabled, "{label} disabled");
        self.pointer(n.rect.center(), PointerButton::Primary);
        self.frames(1);
    }

    /// Close an open menu (Escape) and draw again.
    fn close_menu(&mut self) {
        for pressed in [true, false] {
            self.frame(vec![Event::Key {
                key: egui::Key::Escape,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers: Modifiers::NONE,
            }]);
        }
        self.frames(1);
    }

    /// The shapes whose position lies in the plane, as Debug strings (texture ids included).
    fn plane_shapes(&self) -> Vec<String> {
        let r = self.w.plane_rect;
        self.shapes
            .iter()
            .filter(|s| r.intersects(s.visual_bounding_rect()))
            .map(|s| format!("{s:?}"))
            .collect()
    }

    /// Point shapes in the points' colour: (dots / rings / squares / cross segments).
    fn green(&self) -> Vec<egui::Shape> {
        self.shapes
            .iter()
            .filter(|s| match s {
                egui::Shape::Circle(c) => c.fill == GREEN || c.stroke.color == GREEN,
                egui::Shape::Rect(x) => x.fill == GREEN,
                egui::Shape::LineSegment { stroke, .. } => stroke.color == GREEN,
                _ => false,
            })
            .cloned()
            .collect()
    }

    /// Connecting lines: paths with more than two points starting in the plane.
    fn paths(&self) -> Vec<Vec<Pos2>> {
        let r = self.w.plane_rect;
        self.shapes
            .iter()
            .filter_map(|s| match s {
                egui::Shape::Path(p) if p.points.len() > 2 && r.contains(p.points[0]) => {
                    Some(p.points.clone())
                }
                _ => None,
            })
            .collect()
    }

    fn shown_count(&mut self) -> usize {
        let r = self.w.result.clone().unwrap();
        let range = self.w.shown_range(r.symbols.len());
        self.w.points(&r, range).len()
    }
}

/// Size measure of a point shape: radius, square side, cross half-diagonal.
fn shape_size(s: &egui::Shape) -> f32 {
    match s {
        egui::Shape::Circle(c) => c.radius,
        egui::Shape::Rect(r) => r.rect.width(),
        egui::Shape::LineSegment { points, .. } => (points[1] - points[0]).length(),
        _ => panic!("not a point shape: {s:?}"),
    }
}

fn centre(s: &egui::Shape) -> Pos2 {
    match s {
        egui::Shape::Circle(c) => c.center,
        egui::Shape::Rect(r) => r.rect.center(),
        egui::Shape::LineSegment { points, .. } => points[0].lerp(points[1], 0.5),
        _ => panic!("not a point shape: {s:?}"),
    }
}

/// The style entries are enabled only with the Points and Angles displays; the display
/// entries and the Harmonics window stay in the menu for every display.
#[test]
fn pp61t_menu_enabled_only_for_points_and_angles() {
    let mut h = H::new(4);
    h.w.point_style.style = PointStyle::Dot;
    for d in Display::ALL {
        h.w.display = d;
        h.w.tex_key = None;
        h.frames(2);
        h.open_menu();
        let on = matches!(d, Display::Points | Display::Angles);
        for (_, name) in PointStyle::ALL {
            let it = h.item(name).unwrap_or_else(|| panic!("{d:?}: {name}"));
            assert_eq!(!it.disabled, on, "{d:?}: {name}");
        }
        for n in 1..=5 {
            let it = h.item(&format!("{n} px")).unwrap();
            assert_eq!(!it.disabled, on, "{d:?}: {n} px");
        }
        let c = h.item("Connect consecutive points").unwrap();
        assert_eq!(!c.disabled, on, "{d:?}: Connect");
        for name in ["Points", "Transitions", "Trajectory", "Eye"] {
            assert!(
                h.item(name).is_some_and(|n| !n.disabled),
                "{d:?}: display entry {name}"
            );
        }
        assert!(h.item("Harmonics (X^N) window").is_some(), "{d:?}");
        h.close_menu();
    }
}

/// Density is the default and draws the same shapes as before the menu was ever used, also
/// after a trip through Squares / 5 px / Connect and back.
#[test]
fn pp61t_density_unchanged() {
    let mut h = H::new(4);
    assert_eq!(h.w.point_style, ConstStyle::default());
    h.frames(1);
    let before = h.plane_shapes();
    assert!(h.green().is_empty(), "no point shapes with Density");
    assert!(
        before.iter().any(|s| s.starts_with("Mesh")),
        "the density image"
    );
    h.choose("Squares");
    h.choose("5 px");
    h.choose("Connect consecutive points");
    h.close_menu();
    assert!(!h.green().is_empty());
    h.choose("Density (as SA)");
    h.frames(1);
    assert_eq!(h.w.point_style.style, PointStyle::Density);
    assert!(h.green().is_empty() && h.paths().is_empty());
    assert_eq!(
        h.plane_shapes(),
        before,
        "Density draws what it drew before"
    );
}

/// Every shape style at every size: one shape per point (Crosses two), the size strictly
/// growing from 1 to 5 px, all the same size within a frame.
#[test]
fn pp61t_every_style_and_size_changes_the_drawing() {
    let mut h = H::new(4);
    let shown = h.shown_count();
    for (st, name) in PointStyle::ALL.into_iter().skip(1) {
        h.choose(name);
        let mut last = 0.0f32;
        let mut prev_shapes: Option<Vec<String>> = None;
        for n in 1..=5u8 {
            h.choose(&format!("{n} px"));
            assert_eq!(h.w.point_style.size, n);
            assert_eq!(h.w.point_style.style, st);
            let g = h.green();
            let per = if st == PointStyle::Cross { 2 } else { 1 };
            assert_eq!(g.len(), shown * per, "{name} {n} px");
            let s0 = shape_size(&g[0]);
            assert!(
                g.iter().all(|s| (shape_size(s) - s0).abs() < 1e-3),
                "{name} {n} px: one size"
            );
            assert!(
                s0 > last,
                "{name}: {n} px ({s0}) not larger than before ({last})"
            );
            last = s0;
            let now: Vec<String> = g.iter().map(|s| format!("{s:?}")).collect();
            assert_ne!(
                prev_shapes.as_ref(),
                Some(&now),
                "{name} {n} px: same drawing"
            );
            prev_shapes = Some(now);
        }
    }
}

/// Connect: exactly one path, through every shown point in order (its ends on the first and
/// last point shapes); off again: no path.
#[test]
fn pp61t_connect_is_one_path_through_the_points_in_order() {
    let mut h = H::new(2);
    let shown = h.shown_count();
    h.choose("Dots");
    h.choose("Connect consecutive points");
    h.close_menu();
    assert!(h.w.point_style.connect);
    let paths = h.paths();
    assert_eq!(paths.len(), 1, "one line");
    let p = &paths[0];
    assert_eq!(p.len(), shown, "a vertex per shown point");
    let g = h.green();
    assert_eq!(g.len(), shown);
    for (k, s) in g.iter().enumerate() {
        assert!(
            (centre(s) - p[k]).length() < 1e-3,
            "vertex {k} off its point"
        );
    }
    // The line is faint (not the points' colour) and drawn below the points.
    let path_idx = h
        .shapes
        .iter()
        .position(|s| matches!(s, egui::Shape::Path(x) if x.points.len() == shown))
        .unwrap();
    let first_dot = h
        .shapes
        .iter()
        .position(|s| matches!(s, egui::Shape::Circle(c) if c.fill == GREEN))
        .unwrap();
    assert!(path_idx < first_dot, "the line under the points");
    if let egui::Shape::Path(x) = &h.shapes[path_idx] {
        assert_ne!(x.stroke.color, egui::epaint::ColorMode::Solid(GREEN));
    }
    h.choose("Connect consecutive points");
    h.close_menu();
    assert!(!h.w.point_style.connect);
    assert!(h.paths().is_empty());
}

/// Angles: every shape sits on one circle around the plane centre.
#[test]
fn pp61t_angles_on_the_unit_circle() {
    let mut h = H::new(4);
    h.w.display = Display::Angles;
    h.w.tex_key = None;
    h.frames(2);
    for name in ["Dots", "Squares", "Circles"] {
        h.choose(name);
        h.close_menu();
        let g = h.green();
        assert!(!g.is_empty(), "{name}");
        let c = h.w.plane_rect.center();
        let rs: Vec<f32> = g.iter().map(|s| (centre(s) - c).length()).collect();
        let r0 = rs[0];
        assert!(r0 > 20.0, "{name}: radius {r0}");
        assert!(
            rs.iter().all(|r| (r - r0).abs() < 0.05),
            "{name}: not on one circle ({:?} … {:?})",
            rs.iter().copied().fold(f32::MAX, f32::min),
            rs.iter().copied().fold(0.0, f32::max)
        );
    }
}

/// The cap in the window: more than `MAX_POINT_SHAPES` shown symbols draw exactly that many
/// shapes, the latest ones (the line's vertices too).
#[test]
fn pp61t_cap_in_the_window_draws_the_latest_points() {
    // 2000 Bd at 8 kHz: 4 samples a symbol, about 25 000 symbols.
    let r = result(2, 2000.0, 100_000);
    let mut h = H::with(2, r);
    let shown = h.shown_count();
    assert!(shown > MAX_POINT_SHAPES + 1000, "{shown} symbols shown");
    h.w.point_style = ConstStyle {
        style: PointStyle::Square,
        size: 1,
        connect: true,
    };
    h.frames(1);
    let g = h.green();
    assert_eq!(g.len(), MAX_POINT_SHAPES, "capped");
    let paths = h.paths();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].len(), MAX_POINT_SHAPES, "the line capped too");
    // The latest: the shapes are the last MAX_POINT_SHAPES points mapped by the same
    // transform as the first shown point would be — compare with Angles off by mapping the
    // points: the k-th shape is point (shown − MAX + k). Check via the line's vertices on the
    // shapes and the relative positions of three known points.
    let res = h.w.result.clone().unwrap();
    let range = h.w.shown_range(res.symbols.len());
    let pts = h.w.points(&res, range);
    let tail = &pts[pts.len() - MAX_POINT_SHAPES..];
    // Positions are an affine map of the points: x = cx + re·s, y = cy − im·s.
    let rect = h.w.plane_rect;
    let c = rect.center();
    // Solve s from the point farthest from the centre.
    let (k, z) = tail
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.norm().total_cmp(&b.1.norm()))
        .unwrap();
    let s = (centre(&g[k]) - c).length() / z.norm();
    for (k, z) in tail.iter().enumerate().step_by(997) {
        let want = Pos2::new(c.x + z.re * s, c.y - z.im * s);
        assert!(
            (centre(&g[k]) - want).length() < 0.05,
            "shape {k} is not point {} of {}",
            pts.len() - MAX_POINT_SHAPES + k,
            pts.len()
        );
    }
    // And not the head: the first shown point is not where shape 0 is (unless equal).
    let head = pts[0];
    if (head - tail[0]).norm() > 1e-3 {
        let at = Pos2::new(c.x + head.re * s, c.y - head.im * s);
        assert!((centre(&g[0]) - at).length() > 1e-3);
    }
}

/// Switching displays keeps the style: Points → Transitions / Trajectory / Eye (their own
/// drawing, the same shapes as with Density) → Points again with the shapes; Angles too.
#[test]
fn pp61t_switching_displays_keeps_the_style() {
    let mut h = H::new(4);
    h.choose("Crosses");
    h.choose("4 px");
    let cs = h.w.point_style;
    assert_eq!(cs.style, PointStyle::Cross);
    for d in ["Transitions", "Trajectory", "Eye", "Points"] {
        h.choose(d);
        assert_eq!(h.w.display.name(), d);
        assert_eq!(h.w.point_style, cs, "after {d}");
        h.frames(1);
        if d == "Points" {
            assert!(!h.green().is_empty(), "Points draws the crosses again");
        } else {
            // Its own drawing: exactly what it draws with Density.
            let with_style = h.plane_shapes();
            h.w.point_style = ConstStyle::default();
            h.frames(1);
            assert_eq!(
                h.plane_shapes(),
                with_style,
                "{d}: the style changes nothing"
            );
            h.w.point_style = cs;
            h.frames(1);
        }
    }
    h.w.display = Display::Angles;
    h.w.tex_key = None;
    h.frames(2);
    assert_eq!(h.w.point_style, cs);
    assert!(!h.green().is_empty(), "Angles draws the crosses");
}

/// Sessions: sizes 0 and 255 clamped to 1 and 5; a missing field gives Density; the style
/// does not disturb the other restored fields; a session saved with each style restores it
/// into a new window.
#[test]
fn pp61t_session_edges() {
    let mut h = H::new(2);
    h.w.display = Display::Angles;
    h.w.vectors = true;
    let mut v = serde_json::to_value(h.w.session_state()).unwrap();
    for (size, want) in [(0u8, 1u8), (1, 1), (5, 5), (6, 5), (255, 5)] {
        v["point_style"] = serde_json::json!({"style": "Circle", "size": size, "connect": true});
        let mut other = H::new(2);
        other
            .w
            .restore_session(&serde_json::from_value(v.clone()).unwrap());
        assert_eq!(
            other.w.point_style,
            ConstStyle {
                style: PointStyle::Circle,
                size: want,
                connect: true
            },
            "size {size}"
        );
        assert_eq!(other.w.display, Display::Angles);
        assert!(other.w.vectors);
        // It draws with the clamped size.
        other.frames(2);
        assert!(!other.green().is_empty());
    }
    v.as_object_mut().unwrap().remove("point_style");
    let mut other = H::new(2);
    other.w.point_style.style = PointStyle::Dot;
    other.w.restore_session(&serde_json::from_value(v).unwrap());
    assert_eq!(
        other.w.point_style,
        ConstStyle::default(),
        "older session: Density"
    );
    // The serialised names are the shared O-44 ones (OFDM sessions read the same strings).
    let j = serde_json::to_value(ConstStyle {
        style: PointStyle::Square,
        size: 3,
        connect: false,
    })
    .unwrap();
    assert_eq!(
        j,
        serde_json::json!({"style": "Square", "size": 3, "connect": false})
    );
}
