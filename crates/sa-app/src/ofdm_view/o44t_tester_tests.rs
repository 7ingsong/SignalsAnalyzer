//! Tester's O-44 (GitHub #46) tests of the constellation point-style menu: every style, every
//! size and Connect through right-clicks on both boxes (Absolute and Relative), sizes disabled
//! for Density, the choice shared by both boxes and kept in sessions, and what `draw_points`
//! paints for each style / size; plus the OFDM window's own jobs as the busy indicator sees
//! them (labels with the window's title, Stop by id).

use super::o33t_tester_tests::{H, window};
use super::*;
use egui::PointerButton;

impl H {
    fn right_click(&mut self, p: Pos2) {
        self.pointer(p, PointerButton::Secondary);
    }

    fn menu_item(&self, label: &str) -> super::o33t_tester_tests::Node {
        self.nodes
            .iter()
            .find(|n| n.label.as_deref() == Some(label))
            .cloned()
            .unwrap_or_else(|| panic!("no menu item {label}"))
    }

    /// Right-click the box (0 Absolute, 1 Relative) and click the menu item `label`.
    fn choose(&mut self, which: usize, label: &str) {
        let r = if which == 0 {
            self.w.ch_rects.constellation
        } else {
            self.w.ch_rects.constellation_rel
        };
        assert!(r.is_positive(), "box {which} not drawn");
        self.right_click(r.center());
        let n = self.menu_item(label);
        assert!(!n.disabled, "{label} disabled");
        self.click(n.rect.center());
    }
}

/// Every style and size through either box; the choice applies to both boxes (one setting);
/// Connect toggles on and off; with Density the sizes are disabled.
#[test]
fn every_style_and_size_from_both_boxes() {
    let mut h = window();
    h.w.sel_bin = Some(40);
    h.frames(3);
    for (k, (st, name)) in PointStyle::ALL.into_iter().enumerate() {
        h.choose(k % 2, name);
        assert_eq!(h.w.const_style.style, st, "{name}");
        h.frames(1);
    }
    // Sizes (not Density).
    h.choose(0, "Dots");
    for n in 1..=5u8 {
        h.choose((n % 2) as usize, &format!("{n} px"));
        assert_eq!(h.w.const_style.size, n);
    }
    h.choose(1, "Connect consecutive points");
    assert!(h.w.const_style.connect);
    h.choose(0, "Connect consecutive points");
    assert!(!h.w.const_style.connect);
    // Density: the size items are disabled, a click on one changes nothing.
    h.choose(1, "Density (as SA)");
    let size = h.w.const_style.size;
    h.right_click(h.w.ch_rects.constellation.center());
    let n = h.menu_item("2 px");
    assert!(n.disabled, "sizes enabled for Density");
    h.click(n.rect.center());
    assert_eq!(h.w.const_style.size, size);
    assert_eq!(h.w.const_style.style, PointStyle::Density);
}

/// Every combination survives a session round trip (JSON), an older session without
/// `const_style` gives the default (Density), and the default is Density.
#[test]
fn session_round_trip_of_every_style() {
    let mut h = window();
    assert_eq!(ConstStyle::default().style, PointStyle::Density);
    for (st, _) in PointStyle::ALL {
        for size in 1..=5u8 {
            for connect in [false, true] {
                let cs = ConstStyle {
                    style: st,
                    size,
                    connect,
                };
                h.w.const_style = cs;
                let json = serde_json::to_string(&h.w.session_state()).unwrap();
                h.w.const_style = ConstStyle::default();
                let back: OfdmState = serde_json::from_str(&json).unwrap();
                h.w.restore_session(&back);
                assert_eq!(h.w.const_style, cs);
            }
        }
    }
    let mut v = serde_json::to_value(h.w.session_state()).unwrap();
    v.as_object_mut().unwrap().remove("const_style");
    let old: OfdmState = serde_json::from_value(v).unwrap();
    h.w.restore_session(&old);
    assert_eq!(h.w.const_style, ConstStyle::default());
}

/// Shapes `draw_points` paints for `pts` with `style`.
fn painted(pts: &[Complex32], style: ConstStyle) -> Vec<egui::epaint::ClippedShape> {
    let ctx = egui::Context::default();
    let rect = Rect::from_min_size(Pos2::new(50.0, 50.0), Vec2::splat(300.0));
    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
        draw_points(ui.painter(), rect, 1.8, pts, style);
    });
    out.textures_delta.clear();
    out.shapes
}

/// What each style paints: Density nothing (the image is drawn elsewhere), Dots filled
/// circles growing with the size, Crosses two segments per point, Circles rings, Squares
/// filled rectangles growing with the size; Connect adds one line through the points.
#[test]
fn draw_points_per_style_and_size() {
    let pts: Vec<Complex32> = (0..8)
        .map(|k| Complex32::from_polar(1.0, k as f32 * 0.7))
        .collect();
    let mk = |style, size, connect| ConstStyle {
        style,
        size,
        connect,
    };
    assert!(painted(&pts, mk(PointStyle::Density, 3, false)).is_empty());
    let mut last_r = 0.0;
    let mut last_w = 0.0;
    for size in 1..=5u8 {
        let s = painted(&pts, mk(PointStyle::Dot, size, false));
        assert_eq!(s.len(), pts.len(), "dots {size}");
        let r = match &s[0].shape {
            egui::Shape::Circle(c) => c.radius,
            x => panic!("{x:?}"),
        };
        assert!(r > last_r, "dot radius does not grow: {r} at {size}");
        last_r = r;
        let s = painted(&pts, mk(PointStyle::Square, size, false));
        assert_eq!(s.len(), pts.len());
        let w = match &s[0].shape {
            egui::Shape::Rect(r) => r.rect.width(),
            x => panic!("{x:?}"),
        };
        assert!(w > last_w, "square does not grow: {w} at {size}");
        last_w = w;
        let s = painted(&pts, mk(PointStyle::Cross, size, false));
        assert_eq!(s.len(), 2 * pts.len(), "crosses {size}");
        let s = painted(&pts, mk(PointStyle::Circle, size, false));
        assert_eq!(s.len(), pts.len());
        assert!(matches!(&s[0].shape, egui::Shape::Circle(c) if c.fill == Color32::TRANSPARENT));
    }
    for st in [
        PointStyle::Dot,
        PointStyle::Cross,
        PointStyle::Circle,
        PointStyle::Square,
    ] {
        let a = painted(&pts, mk(st, 2, false)).len();
        let b = painted(&pts, mk(st, 2, true)).len();
        assert_eq!(b, a + 1, "{st:?}: Connect adds one line");
    }
    // Edge cases: no points, one point (no line).
    assert!(painted(&[], mk(PointStyle::Dot, 3, true)).is_empty());
    assert_eq!(painted(&pts[..1], mk(PointStyle::Dot, 3, true)).len(), 1);
    // Out-of-range sizes are clamped (a hand-edited session).
    let big = painted(&pts, mk(PointStyle::Dot, 200, false));
    let five = painted(&pts, mk(PointStyle::Dot, 5, false));
    assert_eq!(
        format!("{:?}", big[0].shape),
        format!("{:?}", five[0].shape)
    );
}

/// The window's busy jobs during the Auto chain carry the window's title, and a channel
/// analysis (as the re-analysis of Reset to ADP shift) is listed and stopped by its id; the
/// window settles without an error and keeps its previous result.
#[test]
fn busy_jobs_listed_with_the_title_and_stopped_by_id() {
    let mut w = OfdmWin::new(
        7,
        DocId(1),
        "modem record",
        super::o33t_tester_tests::signal(true),
        Selection::default(),
    );
    w.set_auto(Auto::Channels);
    let mut seen: Vec<String> = Vec::new();
    let t0 = std::time::Instant::now();
    while !w.is_settled() {
        for (_, l, p) in w.busy_jobs() {
            assert!((0.0..=1.0).contains(&p), "{l}: progress {p}");
            if !seen.contains(&l) {
                seen.push(l);
            }
        }
        assert!(t0.elapsed() < std::time::Duration::from_secs(240));
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    eprintln!("jobs seen: {seen:?}");
    assert!(
        seen.iter().all(|l| l.ends_with(&format!(" — {}", w.title))),
        "{seen:?}"
    );
    assert!(w.title.contains("modem record"), "{}", w.title);
    for name in [
        "OFDM: analytic signal",
        "Find CT",
        "OFDM ADP",
        "OFDM channels",
    ] {
        assert!(
            seen.iter().any(|l| l.starts_with(name)),
            "{name} not listed: {seen:?}"
        );
    }
    assert!(w.busy_jobs().is_empty());
    let before = w.ch.clone().unwrap();
    let a = before.clone();
    assert!(w.reset_to_adp_shift(&a, false));
    let jobs = w.busy_jobs();
    assert_eq!(jobs.len(), 1, "{jobs:?}");
    assert!(!w.cancel_job(jobs[0].0 + 1_000_000), "a foreign id");
    assert!(w.cancel_job(jobs[0].0));
    let t0 = std::time::Instant::now();
    while !w.is_settled() {
        assert!(t0.elapsed() < std::time::Duration::from_secs(60));
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(w.error.is_none(), "{:?}", w.error);
    assert!(w.ch.is_some(), "the previous result is gone");
    let ended = std::mem::take(&mut w.ended);
    assert!(
        ended
            .iter()
            .any(|(id, f)| *id == jobs[0].0 && *f == crate::busy::Finish::Cancelled),
        "{ended:?}"
    );
}
