//! P-61 (NEW, not in SA): the point style menu of the PhasePlane constellation — the plane's
//! right-click menu offers the O-44 entries (Point style, Point size, Connect consecutive
//! points), the choice changes what the plane draws (Density keeps the density image), it is
//! kept per window in sessions, and the shape styles are capped at `MAX_POINT_SHAPES`.

use super::*;
use eframe::egui::{Event, Modifiers, PointerButton};

/// Accessibility node of the last frame.
#[derive(Debug, Clone)]
struct Node {
    label: Option<String>,
    rect: Rect,
    disabled: bool,
}

/// A headless context drawing one PhasePlane window; keeps the last frame's accessibility
/// nodes and shapes.
struct H {
    ctx: egui::Context,
    time: f64,
    w: PhasePlaneWin,
    nodes: Vec<Node>,
    shapes: Vec<egui::Shape>,
}

const GREEN: Color32 = Color32::from_rgb(200, 255, 120);

fn flatten(s: &egui::Shape, out: &mut Vec<egui::Shape>) {
    match s {
        egui::Shape::Vec(v) => v.iter().for_each(|x| flatten(x, out)),
        x => out.push(x.clone()),
    }
}

impl H {
    fn new(n_ary: u32) -> H {
        let p = sa_gen::ShapedParams {
            constellation: if n_ary == 2 {
                sa_gen::Constellation::Bpsk
            } else {
                sa_gen::Constellation::Qpsk
            },
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: 8000.0,
            carrier: 1800.0,
            baud: 1200.0,
            len: 16_000,
            amp: 0.3,
            complex: false,
            seed: 5,
        };
        let s = sa_core::Signal::new(sa_gen::shaped(&p), 8000.0, "t");
        let dp = DemodParams {
            carrier: 1800.0,
            br: 1200.0,
            n_ary,
            ..DemodParams::default()
        };
        let r =
            phaseplane::demodulate(&s, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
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

    /// Right-click the plane and click the menu item `label`.
    fn choose(&mut self, label: &str) {
        let r = self.w.plane_rect;
        assert!(r.is_positive(), "plane not drawn");
        self.pointer(r.center(), PointerButton::Secondary);
        let n = self
            .item(label)
            .unwrap_or_else(|| panic!("no menu item {label}"));
        assert!(!n.disabled, "{label} disabled");
        self.pointer(n.rect.center(), PointerButton::Primary);
    }

    /// Shapes in the plane: (point shapes in the points' colour, the density image drawn,
    /// lines through the points).
    fn plane(&self) -> (usize, bool, usize) {
        let r = self.w.plane_rect;
        let mut pts = 0;
        let mut image = false;
        let mut lines = 0;
        for s in &self.shapes {
            match s {
                egui::Shape::Circle(c) if r.contains(c.center) => {
                    if c.fill == GREEN || c.stroke.color == GREEN {
                        pts += 1;
                    }
                }
                egui::Shape::Rect(x) if r.contains(x.rect.center()) && x.fill == GREEN => {
                    pts += 1;
                }
                egui::Shape::LineSegment { points, stroke }
                    if r.contains(points[0]) && stroke.color == GREEN =>
                {
                    pts += 1;
                }
                egui::Shape::Path(p) if p.points.len() > 2 && r.contains(p.points[0]) => {
                    lines += 1;
                }
                egui::Shape::Mesh(m)
                    if m.texture_id != egui::TextureId::default()
                        && m.vertices.first().is_some_and(|v| r.contains(v.pos)) =>
                {
                    image = true;
                }
                _ => {}
            }
        }
        (pts, image, lines)
    }
}

/// The default is SA's density image; the menu lists every style, every size and Connect;
/// sizes and Connect are disabled for Density.
#[test]
fn p61_menu_on_right_click_and_density_default() {
    let mut h = H::new(4);
    assert_eq!(h.w.point_style, ConstStyle::default());
    assert_eq!(h.w.point_style.style, PointStyle::Density);
    let (pts, image, _) = h.plane();
    assert!(image, "the density image");
    assert_eq!(pts, 0, "no point shapes with Density");
    h.pointer(h.w.plane_rect.center(), PointerButton::Secondary);
    for (_, name) in PointStyle::ALL {
        assert!(h.item(name).is_some_and(|n| !n.disabled), "{name}");
    }
    for n in 1..=5 {
        let it = h.item(&format!("{n} px")).expect("size");
        assert!(it.disabled, "{n} px enabled for Density");
    }
    assert!(h.item("Connect consecutive points").unwrap().disabled);
    // The display entries and the Harmonics window are still there.
    assert!(h.item("Harmonics (X^N) window").is_some());
}

/// Every style through the menu changes the drawing: shapes, one per shown point, instead
/// of the image; sizes grow the shapes; Connect adds a line; Density brings the image back.
#[test]
fn p61_choices_change_the_drawing() {
    let mut h = H::new(4);
    let n = h.w.points(&h.w.result.clone().unwrap(), {
        let r = h.w.result.clone().unwrap();
        h.w.shown_range(r.symbols.len())
    });
    let shown = n.len();
    assert!(shown > 100, "{shown} points shown");
    for (st, name) in PointStyle::ALL.into_iter().skip(1) {
        h.choose(name);
        assert_eq!(h.w.point_style.style, st, "{name}");
        h.frames(1);
        let (pts, image, lines) = h.plane();
        assert!(!image, "{name}: no density image");
        let per = if st == PointStyle::Cross { 2 } else { 1 };
        // Points far outside the plane are clipped by the painter but still added: count
        // only those inside, at least most of them.
        assert!(
            pts >= shown * per * 9 / 10 && pts <= shown * per,
            "{name}: {pts} shapes for {shown} points"
        );
        assert_eq!(lines, 0, "{name}: no line without Connect");
    }
    // Size: the dots grow.
    h.choose("Dots");
    let radius = |h: &H| {
        h.shapes
            .iter()
            .find_map(|s| match s {
                egui::Shape::Circle(c) if c.fill == GREEN => Some(c.radius),
                _ => None,
            })
            .unwrap()
    };
    h.choose("1 px");
    h.frames(1);
    let r1 = radius(&h);
    h.choose("5 px");
    h.frames(1);
    assert_eq!(h.w.point_style.size, 5);
    assert!(radius(&h) > r1 + 1.5);
    h.choose("Connect consecutive points");
    assert!(h.w.point_style.connect);
    h.frames(1);
    assert_eq!(h.plane().2, 1, "one line through the points");
    // Back to Density: the image, no shapes (the size and Connect are kept).
    h.choose("Density (as SA)");
    h.frames(1);
    let (pts, image, lines) = h.plane();
    assert!(image && pts == 0 && lines == 0);
    assert_eq!(h.w.point_style.size, 5);
    assert!(h.w.point_style.connect);
}

/// The style is per window and kept in sessions (JSON round trip); older sessions without
/// `point_style` give Density; a damaged size is clamped.
#[test]
fn p61_session_round_trip() {
    let mut h = H::new(2);
    for (st, _) in PointStyle::ALL {
        for size in 1..=5u8 {
            for connect in [false, true] {
                let cs = ConstStyle {
                    style: st,
                    size,
                    connect,
                };
                h.w.point_style = cs;
                let json = serde_json::to_string(&h.w.session_state()).unwrap();
                h.w.point_style = ConstStyle::default();
                h.w.restore_session(&serde_json::from_str(&json).unwrap());
                assert_eq!(h.w.point_style, cs);
            }
        }
    }
    let mut v = serde_json::to_value(h.w.session_state()).unwrap();
    v.as_object_mut().unwrap().remove("point_style");
    h.w.restore_session(&serde_json::from_value(v.clone()).unwrap());
    assert_eq!(h.w.point_style, ConstStyle::default());
    v["point_style"] = serde_json::json!({"style": "Square", "size": 200, "connect": false});
    h.w.restore_session(&serde_json::from_value(v).unwrap());
    assert_eq!(h.w.point_style.style, PointStyle::Square);
    assert_eq!(h.w.point_style.size, 5);
    // Another window keeps its own style.
    let other = H::new(2);
    assert_eq!(other.w.point_style, ConstStyle::default());
}

/// Shape styles draw at most `MAX_POINT_SHAPES` points (the latest), and the transitions /
/// trajectory displays ignore the style.
#[test]
fn p61_cap_and_other_displays() {
    let pts: Vec<Complex32> = (0..MAX_POINT_SHAPES + 5000)
        .map(|k| Complex32::new((k % 7) as f32 * 0.1 - 0.3, 0.2))
        .collect();
    let ctx = egui::Context::default();
    let out = ctx.run_ui(egui::RawInput::default(), |ui| {
        crate::point_style::draw_points(
            ui.painter(),
            Rect::from_min_size(Pos2::ZERO, Vec2::splat(300.0)),
            1.6,
            &pts,
            ConstStyle {
                style: PointStyle::Square,
                size: 2,
                connect: false,
            },
            GREEN,
            MAX_POINT_SHAPES,
        );
    });
    let mut shapes = Vec::new();
    for c in &out.shapes {
        flatten(&c.shape, &mut shapes);
    }
    let n = shapes
        .iter()
        .filter(|s| matches!(s, egui::Shape::Rect(r) if r.fill == GREEN))
        .count();
    out.drop_without_applying_deltas();
    assert_eq!(n, MAX_POINT_SHAPES);
    // Transitions: its own segments and dots, whatever the style.
    let mut h = H::new(4);
    h.w.point_style.style = PointStyle::Cross;
    h.w.display = Display::Transitions;
    h.frames(2);
    let crosses = h
        .shapes
        .iter()
        .filter(|s| matches!(s, egui::Shape::LineSegment { stroke, .. } if stroke.color == GREEN))
        .count();
    assert_eq!(crosses, 0, "Transitions draws no crosses");
    // The menu's style entries are disabled there.
    h.pointer(h.w.plane_rect.center(), PointerButton::Secondary);
    assert!(h.item("Crosses").unwrap().disabled);
}
