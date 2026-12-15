//! Level (Y) zoom of the Channels spectrum (O-30, U-10): Alt + wheel / Alt + pinch zoom only the
//! levels, plain wheel / pinch only the channels; Zoom: full reset and a double-click on the
//! level scale restore the levels; the zoom survives symbol stepping; the red label of the
//! selected bin gives its level. One OFDM window drawn as the whole screen of a headless egui
//! context, on an `sa gen` OFDM signal.

use super::*;
use egui::{Event, Key, Modifiers, PointerButton};
use std::time::{Duration, Instant};

struct H {
    ctx: egui::Context,
    w: OfdmWin,
    time: f64,
    /// Texts painted in the last frame.
    texts: Vec<String>,
    /// Shapes painted in the last frame.
    shapes: Vec<egui::epaint::ClippedShape>,
}

impl H {
    fn new() -> H {
        let mut p = sa_gen::OfdmParams::test2().with_duration(4.0);
        p.channels = 12;
        p.first_bin = 8;
        p.seed = 5;
        let s = Signal::new(sa_gen::ofdm(&p), 6400.0, "yzoom");
        let mut w = OfdmWin::new(1, DocId(1), "yzoom", s, Selection::default());
        w.set_auto(Auto::Channels);
        let mut h = H {
            ctx: egui::Context::default(),
            w,
            time: 0.0,
            texts: Vec::new(),
            shapes: Vec::new(),
        };
        let t0 = Instant::now();
        while !h.w.is_settled() {
            assert!(
                t0.elapsed() < Duration::from_secs(180),
                "the OFDM window did not settle (error {:?})",
                h.w.error
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        h.w.tab = Tab::Channels;
        h.frames(3);
        h
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1400.0, 900.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let w = &mut self.w;
        let mut out = self.ctx.run_ui(input, |ui| {
            let _ = w.ui(ui);
        });
        fn walk(s: &egui::Shape, out: &mut Vec<String>) {
            match s {
                egui::Shape::Vec(v) => v.iter().for_each(|x| walk(x, out)),
                egui::Shape::Text(t) => out.push(t.galley.text().to_string()),
                _ => {}
            }
        }
        self.texts.clear();
        for c in &out.shapes {
            walk(&c.shape, &mut self.texts);
        }
        self.shapes = std::mem::take(&mut out.shapes);
        out.drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn p(&self) -> ChProbe {
        self.w.ch_probe().expect("channel analysis")
    }

    /// A wheel step at `p` with the modifiers `mods` held, and the smooth-scroll frames after.
    fn wheel(&mut self, p: Pos2, dy: f32, mods: Modifiers) {
        self.frame(vec![Event::ModifiersChanged(mods)]);
        self.frame(vec![
            Event::PointerMoved(p),
            Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: Vec2::new(0.0, dy),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: mods,
            },
        ]);
        self.frames(30);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
    }

    fn pinch(&mut self, p: Pos2, f: f32, mods: Modifiers) {
        self.frame(vec![Event::ModifiersChanged(mods)]);
        self.frame(vec![Event::PointerMoved(p), Event::Zoom(f)]);
        self.frames(2);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
    }

    fn click(&mut self, p: Pos2, n: usize) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for _ in 0..n {
            for pressed in [true, false] {
                self.frame(vec![Event::PointerButton {
                    pos: p,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }]);
            }
        }
        self.frames(2);
    }

    fn key(&mut self, p: Pos2, key: Key) {
        for pressed in [true, false] {
            self.frame(vec![
                Event::PointerMoved(p),
                Event::Key {
                    key,
                    physical_key: None,
                    pressed,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                },
            ]);
        }
        self.frames(1);
    }

    /// The red label of the selected bin.
    fn label(&self) -> String {
        self.texts
            .iter()
            .find(|t| t.starts_with("channel bin ") || t.starts_with("bin "))
            .cloned()
            .unwrap_or_default()
    }
}

/// A point near the top of the spectrum (where the strongest bars end), away from the labels.
fn near_top(p: &ChProbe) -> Pos2 {
    Pos2::new(p.plot.center().x, p.plot.top() + 0.1 * p.plot.height())
}

#[test]
fn alt_wheel_and_alt_pinch_zoom_only_the_levels() {
    let mut h = H::new();
    let q = h.p();
    assert!(q.yaxis.is_positive(), "level scale drawn: {:?}", q.yaxis);
    assert!(
        q.yaxis.right() <= q.plot.left() + 0.5,
        "the scale is left of the plot"
    );
    assert_eq!((q.yview, q.view), (None, None));
    let at = near_top(&q);
    // Alt + wheel: Y only, around the pointer's level (near the top: the top stays near 0 dB).
    h.wheel(at, 300.0, Modifiers::ALT);
    let q = h.p();
    assert_eq!(q.view, None, "Alt + wheel must not touch the channels");
    let (y0, y1) = q.yview.expect("the levels zoomed");
    assert!(y1 - y0 < 40.0, "zoomed in: {:?}", q.yview);
    assert!(
        y1 > -6.0 && y0 > -60.0,
        "around the pointer's level: {:?}",
        q.yview
    );
    // Alt + pinch: Y only, in to the minimum span.
    h.pinch(at, 1e4, Modifiers::ALT);
    let q = h.p();
    assert_eq!(q.view, None, "Alt + pinch must not touch the channels");
    let (y0, y1) = q.yview.unwrap();
    assert!((y1 - y0 - MIN_Y_SPAN_DB).abs() < 1e-9, "{:?}", q.yview);
    assert!(y0 >= -SPEC_DB_RANGE && y1 <= 0.0, "{:?}", q.yview);
    let yv = q.yview;
    // Plain wheel and plain pinch: X only.
    h.pinch(at, 4.0, Modifiers::NONE);
    let q = h.p();
    assert!(q.view.is_some(), "plain pinch zooms the channels");
    assert_eq!(q.yview, yv, "plain pinch must not touch the levels");
    let v = q.view;
    h.wheel(at, 200.0, Modifiers::NONE);
    let q = h.p();
    assert_ne!(q.view, v, "plain wheel pans the channels");
    assert_eq!(q.yview, yv, "plain wheel must not touch the levels");
    // Alt + wheel the other way: out to the whole range (None again).
    h.wheel(at, -1e5, Modifiers::ALT);
    assert_eq!(h.p().yview, None);
}

#[test]
fn reset_button_and_level_scale_double_click_restore_the_levels() {
    let mut h = H::new();
    let at = near_top(&h.p());
    h.pinch(at, 8.0, Modifiers::ALT);
    h.pinch(at, 2.0, Modifiers::NONE);
    let q = h.p();
    assert!(q.yview.is_some() && q.view.is_some());
    // A double-click on the level scale: Y only.
    h.click(q.yaxis.center(), 2);
    let q = h.p();
    assert_eq!(q.yview, None, "double-click on the level scale");
    assert!(q.view.is_some(), "the channel zoom stays");
    // Zoom: full reset: both.
    h.pinch(at, 8.0, Modifiers::ALT);
    assert!(h.p().yview.is_some());
    let reset = h.p().reset;
    let b = Pos2::new(reset.left() + 8.0, reset.center().y);
    h.click(b, 1);
    let q = h.p();
    assert_eq!((q.yview, q.view), (None, None), "Zoom: full reset");
}

#[test]
fn the_level_zoom_survives_symbol_stepping() {
    let mut h = H::new();
    let q = h.p();
    assert!(q.nsym > 3);
    h.pinch(near_top(&q), 6.0, Modifiers::ALT);
    let yv = h.p().yview;
    assert!(yv.is_some());
    let over = h.p().plot.center();
    for _ in 0..3 {
        h.key(over, Key::PageDown);
    }
    let q = h.p();
    assert_eq!(q.cur_symbol, 3);
    assert_eq!(q.yview, yv, "kept across symbol stepping");
    h.key(over, Key::PageUp);
    assert_eq!(h.p().yview, yv);
}

#[test]
fn the_label_shows_the_level_of_the_selected_bin() {
    let mut h = H::new();
    let over = h.p().plot.center();
    h.key(over, Key::Home);
    let l = h.label();
    assert!(l.starts_with("channel bin 8 ("), "{l}");
    let db: f64 = l
        .rsplit(", ")
        .next()
        .and_then(|s| s.strip_suffix(" dB"))
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("no level in {l:?}"));
    // The data channels are within a few dB of the strongest bin, never above it.
    assert!((-20.0..=0.0).contains(&db), "{l}");
    // The level is the bar's: the strongest stored bin reads 0.0 dB.
    let a = h.w.ch.clone().unwrap();
    let spec = h.w.spec_cache.clone().unwrap().1.db;
    let (lo, hi) = spectrum_bins(&a);
    let bin0 = -((a.params.lu / 2) as i64);
    let best = (lo..=hi)
        .max_by(|x, y| spec[(x - bin0) as usize].total_cmp(&spec[(y - bin0) as usize]))
        .unwrap();
    h.w.select_bin(&a, Some(best));
    h.frames(2);
    assert!(h.label().ends_with(", 0.0 dB"), "{}", h.label());
}

#[test]
fn level_helpers() {
    // Zoom around the anchor, clamped to the range, at least the minimum span.
    let full = spec_y_full();
    assert_eq!(spec_y_nav(full, 1.0, 0.5), full);
    let v = spec_y_nav(full, 2.0, 1.0);
    assert!((v.0 + 30.0).abs() < 1e-9 && v.1.abs() < 1e-9, "{v:?}");
    let v = spec_y_nav(full, 1e9, 0.5);
    assert!(
        (v.1 - v.0 - MIN_Y_SPAN_DB).abs() < 1e-9 && (v.0 + 30.25).abs() < 1e-9,
        "{v:?}"
    );
    assert_eq!(spec_y_nav(v, 1e-9, 0.5), full);
    // Ticks: 1-2-5 steps, inside the range, readable spacing.
    let (s, t) = y_ticks((-60.0, 0.0), 200.0);
    assert_eq!(s, 10.0);
    assert_eq!(t, vec![-60.0, -50.0, -40.0, -30.0, -20.0, -10.0, 0.0]);
    let (s, t) = y_ticks((-3.2, -0.7), 200.0);
    assert_eq!(s, 0.5);
    assert_eq!(t.first().copied(), Some(-3.0));
    assert_eq!(tick_decimals(s), 1);
    assert_eq!(fmt_db(-0.04, 1), "0.0");
    assert_eq!(fmt_db(-1.06, 1), "-1.1");
    assert_eq!(fmt_db(-20.0, 0), "-20");
}

/// A zoomed and panned channel view: a partly visible bar at the left edge must not cover the
/// level scale (its visible part, the bar clipped by its clip rectangle, stays inside the plot).
#[test]
fn bars_stay_inside_the_plot_when_zoomed() {
    let mut h = H::new();
    let q = h.p();
    let (f0, _) = q.full;
    // About 4 bins with a fractional start: the first bar is half outside the view.
    h.w.ch_view = Some((f0 + 3.4, f0 + 7.4));
    h.frames(2);
    let q = h.p();
    assert_eq!(q.view, Some((f0 + 3.4, f0 + 7.4)));
    let mut bars = 0;
    for c in &h.shapes {
        let egui::Shape::LineSegment { points, stroke } = &c.shape else {
            continue;
        };
        // The bars: vertical segments from the plot's bottom, wider than any tick or line.
        let vertical = (points[0].x - points[1].x).abs() < 0.01;
        let from_bottom = (points[0].y - q.plot.bottom()).abs() < 0.5;
        if !(vertical && from_bottom && stroke.width > 6.0) {
            continue;
        }
        bars += 1;
        let r =
            Rect::from_two_pos(points[0], points[1]).expand2(Vec2::new(stroke.width / 2.0, 0.0));
        let vis = r.intersect(c.clip_rect);
        assert!(
            !vis.is_positive() || vis.left() >= q.plot.left() - 0.01,
            "a bar is drawn over the level scale: {r:?} clipped by {:?}, plot {:?}",
            c.clip_rect,
            q.plot
        );
    }
    assert!(bars >= 4, "the bars were found: {bars}");
}
