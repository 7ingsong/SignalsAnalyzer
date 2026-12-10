//! Tester's tests of U-22 (GitHub issue #16): the sonogram's lower toolbar scrolls sideways in
//! a narrow window with the program's classic scroll bar below the icons.
//!
//! Part 1 drives [`crate::ui_kit::scroll_row`] directly with a row of known width (thumb drag,
//! track paging, arrows, Shift + wheel, clamping, the boundary, degenerate widths and a large
//! UI scale). Part 2 runs the whole application headless (light / dark theme, a floating
//! window, the Waveform strip, resize sweeps across the overflow and the compact widths, the
//! Harmonics window's own lower bar, tiny windows and a large zoom). Positions are read from
//! the drawn rectangles and shapes, not from the helper's internal state.

use super::*;
use crate::loader::LoadSource;
use crate::sonogram_view::SonoState;
use crate::ui_kit::{BAR, ScrollRow, scroll_row, track_color};
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, Shape, Vec2, pos2, vec2};
use std::time::{Duration, Instant};

/// The thumb's fill (ui_kit `THUMB_FILL`, private) and its hovered / dragged fill.
const THUMB_FILL: Color32 = Color32::from_rgb(150, 214, 140);
const THUMB_FILL_HOT: Color32 = Color32::from_rgb(178, 236, 166);

const BTN: f32 = 40.0;

fn flatten(s: &Shape, out: &mut Vec<Shape>) {
    match s {
        Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
        s => out.push(s.clone()),
    }
}

fn shapes(out: &egui::FullOutput) -> Vec<Shape> {
    let mut v = Vec::new();
    for c in &out.shapes {
        flatten(&c.shape, &mut v);
    }
    v
}

/// Filled rectangles of a frame.
fn fills(sh: &[Shape]) -> Vec<(Rect, Color32)> {
    sh.iter()
        .filter_map(|s| match s {
            Shape::Rect(r) => Some((r.rect, r.fill)),
            _ => None,
        })
        .collect()
}

/// The thumb drawn inside `bar`.
fn thumb_in(sh: &[Shape], bar: Rect) -> Option<Rect> {
    fills(sh)
        .into_iter()
        .find(|&(r, c)| {
            (c == THUMB_FILL || c == THUMB_FILL_HOT) && bar.expand(0.5).contains_rect(r)
        })
        .map(|(r, _)| r)
}

fn finite(r: Rect) -> bool {
    [r.min.x, r.min.y, r.max.x, r.max.y]
        .iter()
        .all(|v| v.is_finite())
}

// ------------------------------------------------------------------ part 1: scroll_row

/// What one frame of the test row drew.
#[derive(Debug, Clone, Copy)]
struct F {
    bar: Option<Rect>,
    row: Rect,
    first: Rect,
    last: Rect,
    next: Rect,
    thumb: Option<Rect>,
}

impl F {
    /// Scroll offset of the row, from the first button's place.
    fn offset(&self) -> f32 {
        self.row.left() - self.first.left()
    }
}

/// A headless context drawing a row of `n` `BTN`-point buttons in a `w`-point column at
/// (100, 100) through `scroll_row`, then a label under it.
struct H {
    ctx: egui::Context,
    time: f64,
    w: f32,
    n: usize,
    /// Text size of the buttons (`None`: square `BTN` buttons).
    big_text: Option<f32>,
}

impl H {
    fn new(w: f32, n: usize) -> H {
        H {
            ctx: egui::Context::default(),
            time: 0.0,
            w,
            n,
            big_text: None,
        }
    }

    fn content(&self) -> f32 {
        let gap = egui::Style::default().spacing.item_spacing.x;
        self.n as f32 * BTN + (self.n.saturating_sub(1)) as f32 * gap
    }

    fn frame(&mut self, events: Vec<Event>) -> F {
        self.time += 0.05;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1600.0, 1000.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let (w, n, big) = (self.w, self.n, self.big_text);
        let mut got = None;
        let out = self.ctx.run_ui(input, |ui| {
            let mut child = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(Rect::from_min_size(pos2(100.0, 100.0), vec2(w, 600.0)))
                    .layout(egui::Layout::top_down(egui::Align::Min)),
            );
            let o: ScrollRow<(Rect, Rect)> =
                scroll_row(&mut child, egui::Id::unique("u22t_row"), |ui| {
                    ui.horizontal(|ui| {
                        let (mut first, mut last) = (Rect::NOTHING, Rect::NOTHING);
                        for k in 0..n {
                            let r = match big {
                                Some(s) => {
                                    ui.button(egui::RichText::new(format!("Tool {k}")).size(s))
                                }
                                None => {
                                    ui.add_sized([BTN, 24.0], egui::Button::new(format!("{k}")))
                                }
                            };
                            if k == 0 {
                                first = r.rect;
                            }
                            last = r.rect;
                        }
                        (first, last)
                    })
                    .inner
                });
            let next = child.label("next").rect;
            got = Some((o.bar, o.row, o.inner.0, o.inner.1, next));
        });
        let sh = shapes(&out);
        out.drop_without_applying_deltas();
        let (bar, row, first, last, next) = got.unwrap();
        F {
            bar,
            row,
            first,
            last,
            next,
            thumb: bar.and_then(|b| thumb_in(&sh, b)),
        }
    }

    fn frames(&mut self, k: usize) -> F {
        let mut f = self.frame(Vec::new());
        for _ in 1..k {
            f = self.frame(Vec::new());
        }
        f
    }

    fn click(&mut self, p: Pos2) -> F {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false] {
            self.frame(vec![Event::PointerButton {
                pos: p,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }
        // Move the pointer away so nothing stays hovered, then let the move apply.
        self.frame(vec![Event::PointerMoved(pos2(5.0, 5.0))]);
        self.frames(3)
    }

    fn drag(&mut self, p0: Pos2, p1: Pos2, steps: usize) -> F {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p0)]);
        self.frame(vec![Event::PointerButton {
            pos: p0,
            button: PointerButton::Primary,
            pressed: true,
            modifiers: Modifiers::NONE,
        }]);
        for k in 1..=steps {
            let p = p0 + (p1 - p0) * (k as f32 / steps as f32);
            self.frame(vec![Event::PointerMoved(p)]);
        }
        self.frame(vec![Event::PointerButton {
            pos: p1,
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Modifiers::NONE,
        }]);
        self.frame(vec![Event::PointerMoved(pos2(5.0, 5.0))]);
        self.frames(3)
    }

    fn wheel(&mut self, p: Pos2, delta: Vec2, modifiers: Modifiers) -> F {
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
        self.frames(40);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        self.frames(2)
    }
}

/// The common layout checks of a frame: the bar (if any) is under the icons, as wide as the
/// row, `BAR` high; the next widget comes after it.
fn check_layout(f: &F, what: &str) {
    assert!(finite(f.row), "{what}: row {:?}", f.row);
    if let Some(b) = f.bar {
        assert!(finite(b), "{what}: bar {b:?}");
        assert!(b.top() >= f.row.bottom() - 0.01, "{what}: {b:?} over {f:?}");
        if f.first.is_positive() {
            assert!(
                b.top() >= f.first.bottom() - 0.01,
                "{what}: {b:?} over an icon"
            );
        }
        assert_eq!(b.height(), BAR, "{what}");
        assert!((b.left() - f.row.left()).abs() < 0.5, "{what}: {b:?} {f:?}");
        assert!(
            (b.width() - f.row.width()).abs() < 0.5,
            "{what}: {b:?} {f:?}"
        );
        assert!(
            f.next.top() >= b.bottom() - 0.01,
            "{what}: next under {b:?}"
        );
    } else {
        assert!(f.next.top() >= f.row.bottom() - 0.01, "{what}: {f:?}");
    }
}

/// Thumb drag: the row moves in proportion to the thumb (`offset = thumb shift · max /
/// free`), and a drag past either end stops the row exactly at that end.
#[test]
fn thumb_drag_is_proportional_and_clamps() {
    let mut h = H::new(300.0, 20);
    let f0 = h.frames(3);
    check_layout(&f0, "start");
    let bar = f0.bar.expect("overflow");
    let page = f0.row.width();
    let max = h.content() - page;
    assert!(f0.offset().abs() < 0.01, "{f0:?}");
    let th = f0.thumb.expect("thumb drawn");
    let track = bar.width() - 2.0 * BAR;
    let free = track - th.width();
    assert!(free > 50.0, "track {track} thumb {th:?}");
    // The thumb's length is the visible fraction of the track (above THUMB_MIN here).
    let want_th = track * page / h.content();
    assert!((th.width() - want_th).abs() < 1.0, "{th:?} vs {want_th}");
    // Drag the thumb to the right: the row follows the thumb proportionally.
    let c = th.center();
    let f1 = h.drag(c, c + vec2(50.0, 0.0), 10);
    check_layout(&f1, "after drag");
    let th1 = f1.thumb.unwrap();
    let moved = th1.left() - th.left();
    assert!(moved > 30.0, "the thumb moved {moved}");
    let want = moved * max / free;
    assert!(
        (f1.offset() - want).abs() < 1.0,
        "thumb +{moved}: offset {} want {want} (max {max}, free {free})",
        f1.offset()
    );
    // Way past the right end: the row stops at its end (last icon at the row's right).
    let f2 = h.drag(th1.center(), th1.center() + vec2(5000.0, 0.0), 10);
    assert!(
        (f2.offset() - max).abs() < 0.5,
        "offset {} max {max}",
        f2.offset()
    );
    assert!((f2.last.right() - f2.row.right()).abs() < 0.5, "{f2:?}");
    let th2 = f2.thumb.unwrap();
    assert!(
        (th2.right() - (bar.right() - BAR)).abs() < 0.5,
        "{th2:?} {bar:?}"
    );
    // Way past the left end (pointer even left of the window): back at 0.
    let f3 = h.drag(th2.center(), pos2(-500.0, th2.center().y), 10);
    assert!(f3.offset().abs() < 0.5, "offset {}", f3.offset());
    let th3 = f3.thumb.unwrap();
    assert!((th3.left() - (bar.left() + BAR)).abs() < 0.5, "{th3:?}");
    // Drags inside the range, back and forth: always proportional, never outside [0, max].
    for dx in [120.0f32, -40.0, 75.0, -200.0, 33.0] {
        let t = h.frames(1).thumb.unwrap();
        let g = h.drag(t.center(), t.center() + vec2(dx, 0.0), 10);
        let t2 = g.thumb.unwrap();
        let u = (t2.left() - bar.left() - BAR) / free;
        assert!(
            (g.offset() - u * max).abs() < 1.0,
            "dx {dx}: offset {} thumb u {u}",
            g.offset()
        );
        assert!(g.offset() >= -0.01 && g.offset() <= max + 0.01);
    }
}

/// The grabbed point of the thumb stays under the pointer during a drag (as with any classic
/// scroll bar): a drag by `dx` moves the thumb by `dx`.
#[test]
#[ignore = "BUG: scroll_bar_at takes the grab offset at drag start from the current pointer \
            (already past egui's drag threshold), not from the press origin: the thumb lags \
            the pointer by the threshold distance (about 6-10 points)"]
fn thumb_stays_under_the_pointer() {
    for steps in [10usize, 50] {
        let mut h = H::new(300.0, 20);
        let th = h.frames(3).thumb.unwrap();
        let c = th.center();
        let f = h.drag(c, c + vec2(50.0, 0.0), steps);
        let moved = f.thumb.unwrap().left() - th.left();
        assert!(
            (moved - 50.0).abs() < 1.0,
            "{steps} steps: pointer moved 50, thumb moved {moved}"
        );
    }
}

/// Track paging: a click on the track right of the thumb moves one page to the right, left of
/// it one page back; clamped at both ends.
#[test]
fn track_paging_moves_a_page_and_clamps() {
    let mut h = H::new(300.0, 20);
    let f0 = h.frames(3);
    let bar = f0.bar.unwrap();
    let page = f0.row.width();
    let max = h.content() - page;
    let right = pos2(bar.right() - BAR - 2.0, bar.center().y);
    let left = pos2(bar.left() + BAR + 2.0, bar.center().y);
    let mut want = 0.0f32;
    let mut seen = Vec::new();
    for _ in 0..4 {
        let f = h.click(right);
        check_layout(&f, "page right");
        // At the end the click lands on the thumb (no change), else one page on.
        want = (want + page).min(max);
        seen.push(f.offset());
        assert!(
            (f.offset() - want).abs() < 0.5,
            "page right: {seen:?}, want {want}"
        );
    }
    assert!((want - max).abs() < 0.01, "reached the end");
    for _ in 0..4 {
        let f = h.click(left);
        want = (want - page).max(0.0);
        seen.push(f.offset());
        assert!(
            (f.offset() - want).abs() < 0.5,
            "page left: {seen:?}, want {want}"
        );
    }
    assert_eq!(want, 0.0);
}

/// The arrows step by a tenth of the page and stop at both ends.
#[test]
fn arrows_step_a_tenth_and_clamp() {
    let mut h = H::new(300.0, 20);
    let f0 = h.frames(3);
    let bar = f0.bar.unwrap();
    let page = f0.row.width();
    let max = h.content() - page;
    let la = pos2(bar.left() + BAR / 2.0, bar.center().y);
    let ra = pos2(bar.right() - BAR / 2.0, bar.center().y);
    // Left at the start: nothing.
    let f = h.click(la);
    assert!(f.offset().abs() < 0.01, "{}", f.offset());
    let f = h.click(ra);
    assert!((f.offset() - page / 10.0).abs() < 0.5, "{}", f.offset());
    let f = h.click(ra);
    assert!((f.offset() - page / 5.0).abs() < 0.5, "{}", f.offset());
    for _ in 0..3 {
        h.click(la);
    }
    assert!(h.frames(1).offset().abs() < 0.01);
    // Many right clicks: stops exactly at the end.
    let steps = (max / (page / 10.0)).ceil() as usize + 3;
    for _ in 0..steps {
        h.click(ra);
    }
    let f = h.frames(2);
    assert!((f.offset() - max).abs() < 0.5, "{} vs {max}", f.offset());
    assert!((f.last.right() - f.row.right()).abs() < 0.5);
}

/// Shift + vertical wheel over the icons scrolls the row sideways (a mouse without a
/// horizontal wheel); a sideways wheel scrolls it; neither moves it past either end.
#[test]
fn shift_wheel_and_sideways_wheel_scroll_the_row() {
    let mut h = H::new(300.0, 20);
    let f0 = h.frames(3);
    let max = h.content() - f0.row.width();
    let p = pos2(f0.row.center().x, f0.first.center().y);
    let f1 = h.wheel(p, vec2(0.0, -120.0), Modifiers::SHIFT);
    assert!(
        f1.offset() > 1.0,
        "Shift + wheel down did not scroll: {}",
        f1.offset()
    );
    let f2 = h.wheel(p, vec2(0.0, 120.0), Modifiers::SHIFT);
    assert!(
        f2.offset() < f1.offset() - 1.0,
        "Shift + wheel up: {} -> {}",
        f1.offset(),
        f2.offset()
    );
    // Sideways swipes far past the ends: clamped.
    let f3 = h.wheel(p, vec2(-20_000.0, 0.0), Modifiers::NONE);
    assert!(
        f3.offset() <= max + 0.5 && f3.offset() > max - 0.5,
        "{} vs {max}",
        f3.offset()
    );
    let f4 = h.wheel(p, vec2(20_000.0, 0.0), Modifiers::NONE);
    assert!(f4.offset().abs() < 0.5, "{}", f4.offset());
    // After a wheel scroll the bar's thumb shows the new place (scroll then the arrow works
    // from there).
    let f5 = h.wheel(p, vec2(-150.0, 0.0), Modifiers::NONE);
    let th = f5.thumb.unwrap();
    let bar = f5.bar.unwrap();
    let free = bar.width() - 2.0 * BAR - th.width();
    let u = (th.left() - bar.left() - BAR) / free;
    assert!(
        (u * max - f5.offset()).abs() < 2.0,
        "thumb at {u} for offset {}",
        f5.offset()
    );
    let ra = pos2(bar.right() - BAR / 2.0, bar.center().y);
    let f6 = h.click(ra);
    assert!(
        (f6.offset() - f5.offset() - f5.row.width() / 10.0).abs() < 0.5,
        "{} -> {}",
        f5.offset(),
        f6.offset()
    );
}

/// The scroll position survives many frames; widening the column clamps it (still
/// overflowing: the last icon at the right edge), and once the row fits the bar goes away
/// and the row is at its start.
#[test]
fn position_survives_frames_and_is_clamped_after_widening() {
    let mut h = H::new(300.0, 20);
    let f0 = h.frames(3);
    let bar = f0.bar.unwrap();
    let right = pos2(bar.right() - BAR - 2.0, bar.center().y);
    h.click(right);
    let f1 = h.click(right);
    assert!((f1.offset() - 600.0).abs() < 0.5, "{}", f1.offset());
    let f2 = h.frames(30);
    assert!((f2.offset() - f1.offset()).abs() < 0.01, "{f1:?} -> {f2:?}");
    // Wider: max = content − 800 < 600.
    h.w = 800.0;
    let max = h.content() - 800.0;
    assert!(max > 1.0 && max < 600.0);
    let f3 = h.frames(3);
    check_layout(&f3, "800");
    assert!(f3.bar.is_some(), "still overflowing by {max}");
    assert!((f3.offset() - max).abs() < 0.5, "{} vs {max}", f3.offset());
    assert!((f3.last.right() - f3.row.right()).abs() < 0.5, "{f3:?}");
    // The thumb is at the end of its track.
    let th = f3.thumb.unwrap();
    assert!((th.right() - (f3.bar.unwrap().right() - BAR)).abs() < 0.5);
    // Fits: no bar, row from its start, next widget right under the row.
    h.w = h.content() + 50.0;
    let f4 = h.frames(3);
    check_layout(&f4, "fits");
    assert!(f4.bar.is_none(), "{f4:?}");
    assert!(f4.offset().abs() < 0.5, "{}", f4.offset());
    // Narrow again: starts where egui left it (0), the bar is back.
    h.w = 300.0;
    let f5 = h.frames(3);
    assert!(f5.bar.is_some());
    assert!(f5.offset() >= -0.01 && f5.offset() <= h.content() - 300.0 + 0.5);
}

/// Many small resize steps across the overflow boundary, both directions: the bar appears
/// exactly once going narrower and goes away exactly once going wider; at a fixed width it
/// never changes between frames (no blinking), and it never appears while the row fits.
#[test]
fn resize_sweep_across_the_boundary_never_oscillates() {
    let mut h = H::new(300.0, 7);
    let c = h.content();
    let mut ws: Vec<f32> = (0..=80).map(|k| c + 4.0 - 0.1 * k as f32).collect();
    let back: Vec<f32> = ws.iter().rev().copied().collect();
    ws.extend(back);
    let mut prev = None;
    let mut changes = Vec::new();
    for (i, &w) in ws.iter().enumerate() {
        h.w = w;
        let f = h.frame(Vec::new());
        let shown = f.bar.is_some();
        check_layout(&f, &format!("w {w}"));
        for _ in 0..3 {
            let g = h.frame(Vec::new());
            assert_eq!(g.bar.is_some(), shown, "w {w}: blinks between frames");
            assert_eq!(g.row, f.row, "w {w}: row moves");
        }
        if w >= c - 0.01 {
            assert!(!shown, "w {w} >= content {c}: bar shown");
        }
        if w < c - 1.0 - 0.01 {
            assert!(shown, "w {w}: overflow {} > 1 without a bar", c - w);
        }
        if prev.is_some_and(|p| p != shown) {
            changes.push((i, w, shown));
        }
        prev = Some(shown);
    }
    assert_eq!(changes.len(), 2, "transitions {changes:?}");
    assert!(changes[0].2 && !changes[1].2, "{changes:?}");
    // Going narrower the bar appears only after a point of overflow; going wider it stays
    // until the row fits (hysteresis).
    assert!(changes[0].1 < c - 0.99, "{changes:?} c {c}");
    assert!(changes[1].1 >= c - 0.01, "{changes:?} c {c}");
}

/// Degenerate widths and rows: zero / one-point / tiny columns, an empty row, one icon. No
/// panic, finite rectangles, the bar (when shown) below the row; clicks on a degenerate bar
/// do nothing harmful.
#[test]
fn degenerate_widths_and_rows_do_not_break() {
    for (w, n) in [
        (0.0, 20),
        (0.5, 20),
        (1.0, 20),
        (10.0, 20),
        (2.0 * BAR, 20),
        (3.0 * BAR, 20),
        (300.0, 0),
        (300.0, 1),
        (0.0, 0),
        (35.0, 1),
    ] {
        let what = format!("w {w} n {n}");
        let mut h = H::new(w, n);
        let f = h.frames(3);
        check_layout(&f, &what);
        let over = h.content() - f.row.width();
        if n == 0 || over <= 0.0 {
            assert!(f.bar.is_none(), "{what}: {f:?}");
        }
        if over > 1.0 {
            assert!(f.bar.is_some(), "{what}: overflow {over} without a bar");
        }
        if let Some(b) = f.bar {
            for p in [
                b.left_center(),
                b.center(),
                b.right_center() - vec2(0.5, 0.0),
            ] {
                let g = h.click(p);
                check_layout(&g, &format!("{what} click {p:?}"));
                assert!(
                    g.offset() >= -0.01 && g.offset() <= over.max(0.0) + 0.5,
                    "{what}: offset {} over {over}",
                    g.offset()
                );
            }
            let g = h.drag(b.center(), b.center() + vec2(1000.0, 0.0), 10);
            check_layout(&g, &format!("{what} drag"));
            assert!(g.offset() <= over + 0.5, "{what}: {}", g.offset());
        }
    }
}

/// A large UI scale and big text: the row is taller, the bar is still under every icon, and
/// drags still map proportionally.
#[test]
fn large_ui_scale_and_font() {
    for zoom in [1.0f32, 2.5, 4.0] {
        let mut h = H::new(300.0, 12);
        h.big_text = Some(40.0);
        h.ctx.set_zoom_factor(zoom);
        let f = h.frames(4);
        let what = format!("zoom {zoom}");
        check_layout(&f, &what);
        assert!(f.row.height() > 40.0, "{what}: {f:?}");
        let b = f.bar.expect("big buttons overflow 300 points");
        assert!(b.top() >= f.last.bottom() - 0.01, "{what}");
        let th = f.thumb.unwrap();
        let g = h.drag(th.center(), th.center() + vec2(5000.0, 0.0), 10);
        assert!(
            (g.last.right() - g.row.right()).abs() < 0.5,
            "{what}: end not reached {g:?}"
        );
    }
}

// ------------------------------------------------------------------ part 2: the application

const SR: f64 = 8000.0;

struct Run {
    a: SaApp,
    time: f64,
    screen: Vec2,
    d: PathBuf,
}

impl Run {
    fn new(tag: &str, screen: Vec2, opts: StartupOptions) -> Run {
        let d = std::env::temp_dir().join(format!("sa-u22t-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Run {
            a: SaApp::with_context(egui::Context::default(), None, opts),
            time: 0.0,
            screen,
            d,
        }
    }

    fn frame_out(&mut self, events: Vec<Event>) -> egui::FullOutput {
        self.time += 0.03;
        let ctx = self.a.ctx.clone();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.screen)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f))
    }

    fn frame(&mut self) {
        self.frame_out(Vec::new()).drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame();
        }
    }

    fn shot(&mut self) -> Vec<Shape> {
        let out = self.frame_out(Vec::new());
        let sh = shapes(&out);
        out.drop_without_applying_deltas();
        sh
    }

    fn click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame_out(vec![Event::PointerMoved(p)])
            .drop_without_applying_deltas();
        for pressed in [true, false] {
            self.frame_out(vec![Event::PointerButton {
                pos: p,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }])
            .drop_without_applying_deltas();
        }
        self.frames(3);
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

    fn open(&mut self) -> DocId {
        let x = sa_gen::tone(SR, 16_000, 1500.0, 0.3, 0.0);
        let path = self.d.join("tone.wav");
        sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
        self.a
            .start_load(path, LoadSource::Wav(ChannelSelection::LEFT));
        self.pump("open", |a| a.graph.len() == 1);
        self.frames(6);
        *self.a.graph.ids().last().unwrap()
    }

    /// Frames until the sonogram is computed and drawn.
    fn settle(&mut self, id: DocId) {
        let t0 = Instant::now();
        loop {
            self.frame();
            self.a.poll_jobs();
            if self.a.views[&id].sono.is_settled() {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "settle timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
        self.frames(3);
    }

    fn sono(&self, id: DocId) -> &crate::sonogram_view::SonogramView {
        &self.a.views[&id].sono
    }

    fn bar(&self, id: DocId) -> (Rect, Option<Rect>) {
        self.sono(id).last_lower_bar()
    }

    /// Row, bar and plot of the last frame.
    fn layout(&self, id: DocId) -> (Rect, Option<Rect>, Rect) {
        let (row, bar) = self.bar(id);
        (row, bar, self.sono(id).last_plot())
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.d);
    }
}

/// The toolbar layout of a document window: row under the plot, bar (if any) under the row
/// and inside `area`.
fn check_window(r: &Run, id: DocId, area: Rect, what: &str) {
    let (row, bar, plot) = r.layout(id);
    assert!(row.is_positive() && finite(row), "{what}: row {row:?}");
    assert!(
        plot.bottom() <= row.top() + 0.01,
        "{what}: plot {plot:?} over the row {row:?}"
    );
    if let Some(b) = bar {
        assert!(b.top() >= row.bottom() - 0.01, "{what}: {b:?} over {row:?}");
        assert_eq!(b.height(), BAR, "{what}");
        assert!((b.left() - row.left()).abs() < 0.5, "{what}");
        assert!((b.width() - row.width()).abs() < 0.5, "{what}");
        assert!(
            b.bottom() <= area.bottom() + 0.5,
            "{what}: bar {b:?} below the window {area:?}"
        );
    } else {
        assert!(row.bottom() <= area.bottom() + 0.5, "{what}: {row:?}");
    }
}

fn doc_window(a: &SaApp) -> crate::mdi::WinInfo {
    a.mdi
        .windows()
        .iter()
        .find(|w| w.managed)
        .cloned()
        .expect("a document window")
}

/// Light and dark theme: the toolbar's bar is the themed track with the light-green thumb, in
/// the running application; dragging its thumb scrolls the real toolbar to its end.
#[test]
fn app_themes_draw_the_classic_bar_and_it_scrolls() {
    for theme in [egui::Theme::Light, egui::Theme::Dark] {
        let mut r = Run::new(
            &format!("{theme:?}"),
            vec2(700.0, 700.0),
            StartupOptions {
                theme: Some(theme),
                ..Default::default()
            },
        );
        let id = r.open();
        r.settle(id);
        let sh = r.shot();
        let (row, bar, _) = r.layout(id);
        let bar = bar.expect("700-point window overflows");
        let area = doc_window(&r.a).content;
        check_window(&r, id, area, &format!("{theme:?}"));
        let visuals = r.a.ctx.global_style().visuals.clone();
        assert_eq!(visuals.dark_mode, theme == egui::Theme::Dark);
        assert!(
            fills(&sh)
                .iter()
                .any(|&(rr, c)| rr == bar && c == track_color(&visuals)),
            "{theme:?}: no themed track at {bar:?}"
        );
        let th = thumb_in(&sh, bar).expect("light-green thumb");
        // Drag the thumb to the far right: the toolbar's last part comes into view, the bar
        // and the row keep their places.
        let dc0 = r.sono(id).last_dc_button();
        let p0 = th.center();
        r.frame_out(vec![Event::PointerMoved(p0)])
            .drop_without_applying_deltas();
        r.frame_out(vec![Event::PointerButton {
            pos: p0,
            button: PointerButton::Primary,
            pressed: true,
            modifiers: Modifiers::NONE,
        }])
        .drop_without_applying_deltas();
        for k in 1..=10 {
            let p = p0 + vec2(400.0 * k as f32 / 10.0, 0.0);
            r.frame_out(vec![Event::PointerMoved(p)])
                .drop_without_applying_deltas();
        }
        r.frame_out(vec![Event::PointerButton {
            pos: p0 + vec2(400.0, 0.0),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Modifiers::NONE,
        }])
        .drop_without_applying_deltas();
        r.frames(4);
        let sh = r.shot();
        assert_eq!(r.bar(id), (row, Some(bar)), "{theme:?}: layout moved");
        let th2 = thumb_in(&sh, bar).unwrap();
        assert!(
            (th2.right() - (bar.right() - BAR)).abs() < 0.5,
            "{theme:?}: thumb not at the end {th2:?} {bar:?}"
        );
        let dc1 = r.sono(id).last_dc_button();
        assert!(
            dc1.left() < dc0.left() - 10.0,
            "{theme:?}: row did not scroll ({dc0:?} -> {dc1:?})"
        );
        // A track click left of the thumb pages back by the row width.
        r.click(pos2(bar.left() + BAR + 2.0, bar.center().y));
        let dc2 = r.sono(id).last_dc_button();
        assert!(
            (dc2.left() - dc1.left() - row.width()).abs() < 0.5 || dc2.left() - dc0.left() > -0.5,
            "{theme:?}: page back {dc1:?} -> {dc2:?} (page {})",
            row.width()
        );
    }
}

/// Waveform strip (U-8) on in a narrow window: plot, strip, icon row and bar are stacked in
/// that order without overlap, inside the window.
#[test]
fn app_waveform_strip_and_bar_do_not_overlap() {
    let mut r = Run::new("wave", vec2(700.0, 800.0), StartupOptions::default());
    let id = r.open();
    r.a.views
        .get_mut(&id)
        .unwrap()
        .sono
        .restore_session(&SonoState {
            show_waveform: true,
            ..Default::default()
        });
    r.settle(id);
    let area = doc_window(&r.a).content;
    check_window(&r, id, area, "wave");
    let (row, bar, plot) = r.layout(id);
    let bar = bar.expect("overflow at 700");
    let strip = r.sono(id).last_wave_strip();
    assert!(strip.is_positive(), "strip shown: {strip:?}");
    assert!(plot.bottom() <= strip.top() + 0.01, "{plot:?} {strip:?}");
    assert!(strip.bottom() <= row.top() + 0.01, "{strip:?} {row:?}");
    assert!(!strip.intersects(bar), "{strip:?} {bar:?}");
    for _ in 0..5 {
        r.frames(1);
        assert_eq!(r.layout(id), (row, Some(bar), plot));
        assert_eq!(r.sono(id).last_wave_strip(), strip);
    }
    // Wide window with the strip: no bar, the row right under the strip.
    r.screen = vec2(2600.0, 800.0);
    r.frames(4);
    let area = doc_window(&r.a).content;
    check_window(&r, id, area, "wave wide");
    assert!(r.bar(id).1.is_none());
    assert!(r.sono(id).last_wave_strip().bottom() <= r.bar(id).0.top() + 0.01);
}

/// A floating (popped-out) document window: the toolbar's bar is under the icons inside that
/// window, and stays there after the window is docked again.
#[test]
fn app_floating_window_bar_below_the_icons() {
    let mut r = Run::new("float", vec2(700.0, 900.0), StartupOptions::default());
    let id = r.open();
    r.settle(id);
    // The app derives multi_viewport from embed_viewports each frame; without a native
    // renderer egui shows the immediate viewport as an embedded window.
    r.a.ctx.set_embed_viewports(false);
    r.frames(2);
    assert!(r.a.mdi.multi_viewport);
    let w = doc_window(&r.a).id;
    let ctx = r.a.ctx.clone();
    r.a.mdi.pop_out(&ctx, w);
    r.frames(6);
    let info =
        r.a.mdi
            .windows()
            .iter()
            .find(|x| x.id == w)
            .cloned()
            .expect("still registered");
    assert!(info.floating, "popped out");
    r.settle(id);
    let (row, bar, _) = r.layout(id);
    // Popped out of a 700-point screen: the floating window (about 480 points) is narrower
    // than the toolbar.
    assert!(row.width() < 1250.0, "{row:?}");
    let bar = bar.expect("a floating window narrower than the toolbar overflows");
    check_window(&r, id, info.content, "floating");
    assert!(
        info.content.contains_rect(bar),
        "{bar:?} out of {:?}",
        info.content
    );
    // The bar works in the floating window.
    let dc0 = r.sono(id).last_dc_button();
    r.click(pos2(bar.right() - BAR - 2.0, bar.center().y));
    let dc1 = r.sono(id).last_dc_button();
    assert!(dc1.left() < dc0.left() - 10.0, "{dc0:?} -> {dc1:?}");
    // Dock again: layout still valid.
    r.a.mdi.toggle_float(&ctx, w);
    r.frames(6);
    let area = doc_window(&r.a).content;
    check_window(&r, id, area, "docked again");
}

/// Screen widths across the toolbar's overflow width and across the compact width (1250
/// points of toolbar): at every width the layout is the same in every later frame (settles
/// in one frame, never blinks), the bar appears once going narrower and goes away once going
/// wider.
#[test]
fn app_resize_sweeps_never_oscillate() {
    let mut r = Run::new("sweep", vec2(2600.0, 800.0), StartupOptions::default());
    let id = r.open();
    r.settle(id);
    let shown_at = |r: &mut Run, w: f32| {
        r.screen = vec2(w, 800.0);
        r.frames(3);
        r.bar(id).1.is_some()
    };
    assert!(!shown_at(&mut r, 2600.0));
    assert!(shown_at(&mut r, 700.0));
    // Bisect the screen width where the bar appears, coming from wide each time.
    let (mut lo, mut hi) = (700.0f32, 2600.0f32);
    while hi - lo > 0.25 {
        let mid = 0.5 * (lo + hi);
        shown_at(&mut r, 2600.0);
        if shown_at(&mut r, mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let edge = hi;
    eprintln!("U-22: toolbar overflow screen width ≈ {edge}");
    for (name, centre, span, step) in [
        ("overflow", edge, 4.0f32, 0.25f32),
        ("compact", 0.0, 0.0, 0.0),
    ] {
        let ws: Vec<f32> = if name == "compact" {
            // The compact switch is at 1250 points of toolbar: screen widths around it.
            let mut v: Vec<f32> = (0..=40).map(|k| 1300.0 - 2.0 * k as f32).collect();
            let back: Vec<f32> = v.iter().rev().copied().collect();
            v.extend(back);
            v
        } else {
            let n = (2.0 * span / step) as usize;
            let mut v: Vec<f32> = (0..=n).map(|k| centre + span - step * k as f32).collect();
            let back: Vec<f32> = v.iter().rev().copied().collect();
            v.extend(back);
            v
        };
        let mut prev: Option<bool> = None;
        let mut changes = Vec::new();
        for &w in &ws {
            r.screen = vec2(w, 800.0);
            r.frame();
            r.frame();
            let l = r.layout(id);
            let area = doc_window(&r.a).content;
            check_window(&r, id, area, &format!("{name} w {w}"));
            for k in 0..3 {
                r.frame();
                assert_eq!(r.layout(id), l, "{name} w {w}: layout changed in frame {k}");
            }
            let shown = l.1.is_some();
            if prev.is_some_and(|p| p != shown) {
                changes.push((w, shown));
            }
            prev = Some(shown);
        }
        if name == "overflow" {
            assert_eq!(changes.len(), 2, "{name}: {changes:?}");
        } else {
            // Around the compact width the toolbar either always overflows or always fits.
            assert!(changes.is_empty(), "{name}: bar toggles {changes:?}");
        }
    }
}

/// The Harmonics window's own lower bar (a wrapped row, not the document toolbar) is not the
/// U-22 scroll row: its (q) sonogram reports no row and no bar even in a narrow window, and
/// its plot stays inside the window.
#[test]
fn app_harmonics_lower_bar_is_unaffected() {
    let mut r = Run::new("harm", vec2(700.0, 800.0), StartupOptions::default());
    let src = r.open();
    r.frames(3);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(2000, 12_000)
        .with_freq(1000.0, 2000.0);
    r.a.handle_action(src, ViewAction::Harmonics);
    r.frames(4);
    r.pump("X^N", |x| {
        x.harmonics.iter().all(|h| h.q.is_some() && !h.computing)
    });
    r.frames(8);
    let h = r.a.harmonics.last_mut().unwrap();
    let sono = h.sono_mut().expect("(q) sonogram");
    assert_eq!(
        sono.last_lower_bar(),
        (Rect::NOTHING, None),
        "the Harmonics window got the document toolbar's scroll row"
    );
    let plot = sono.last_plot();
    assert!(plot.is_positive() && finite(plot), "{plot:?}");
    assert!(plot.bottom() <= 800.0, "{plot:?}");
    // The document window still has its scroll row.
    let (row, _) = r.bar(src);
    assert!(row.is_positive(), "{row:?}");
}

/// Tiny windows and a large UI zoom: no panic, every frame's toolbar layout is finite and the
/// bar (when drawn) is under the icons.
#[test]
fn app_tiny_windows_and_large_zoom() {
    let mut r = Run::new("tiny", vec2(1400.0, 900.0), StartupOptions::default());
    let id = r.open();
    r.settle(id);
    for s in [
        vec2(300.0, 200.0),
        vec2(120.0, 90.0),
        vec2(40.0, 30.0),
        vec2(1.0, 1.0),
        vec2(0.0, 0.0),
        vec2(0.0, 900.0),
        vec2(1400.0, 0.0),
        vec2(700.0, 700.0),
    ] {
        r.screen = s;
        for _ in 0..4 {
            r.frame();
            let (row, bar) = r.bar(id);
            assert!(finite(row) || row == Rect::NOTHING, "{s:?}: {row:?}");
            if let Some(b) = bar {
                assert!(finite(b), "{s:?}: {b:?}");
                assert!(b.top() >= row.bottom() - 0.01, "{s:?}: {b:?} over {row:?}");
            }
        }
    }
    for zoom in [2.0f32, 4.0] {
        r.a.ctx.set_zoom_factor(zoom);
        // A backend reports the screen in points: 1400 × 900 pixels at this zoom.
        r.screen = vec2(1400.0 / zoom, 900.0 / zoom);
        r.frames(6);
        let (row, bar) = r.bar(id);
        let what = format!("zoom {zoom}");
        assert!(row.is_positive(), "{what}: {row:?}");
        let b = bar.unwrap_or_else(|| panic!("{what}: 1400 px at zoom {zoom} overflows"));
        assert!(b.top() >= row.bottom() - 0.01, "{what}: {b:?} over {row:?}");
        let screen_pt = r.a.ctx.content_rect();
        // At zoom 4 the screen is 350 × 225 points: the sonogram's minimum height pushes the
        // whole toolbar (row too) below the screen, as before U-22; at zoom 2 it fits.
        if zoom <= 2.0 {
            assert!(
                b.bottom() <= screen_pt.bottom() + 0.5,
                "{what}: bar {b:?} below the screen {screen_pt:?}"
            );
        }
        let plot = r.sono(id).last_plot();
        assert!(
            plot.bottom() <= row.top() + 0.01,
            "{what}: {plot:?} {row:?}"
        );
        for _ in 0..3 {
            r.frame();
            assert_eq!(r.bar(id), (row, Some(b)), "{what}: not stable");
        }
    }
}
