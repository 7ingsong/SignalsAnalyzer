//! GitHub issue #36 (ANgazu):
//! * V-17: `More ▾` is a toggle that opens a panel under the top row; the panel stays open
//!   while its controls and the raster are used, and closes by `More ▴` or its ✕.
//! * V-18: in the ▼ band at the top of the raster a press between the two V markers moves
//!   both (dT kept, U-5 as in WF and the sonogram), with the grab cursor; a locked marker
//!   (U-13) blocks it; the pair stops at the raster's edges (V-15) and the record's ends.
//!
//! The rig plays the WF window's part as in `v15_tests`: the pair the panel reports becomes
//! the document's markers of the next frame.

use super::*;
use eframe::egui::{CursorIcon, Event, Modifiers, PointerButton, Pos2, RawInput, Rect, pos2, vec2};
use std::time::{Duration, Instant};

const SR: f64 = 2366.0;
const TS: f64 = 0.149_735_513;
/// Record length (s).
const SECS: f64 = 60.0;

struct Rig {
    ctx: egui::Context,
    time: f64,
    p: VmwPanel,
    marks: VmwMarkers,
    out: VmwOut,
    cursor: CursorIcon,
    /// Modifiers held in the next frames.
    mods: Modifiers,
}

fn btn(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    }
}

fn marks_at(a: f64, b: f64, locked: Option<usize>) -> VmwMarkers {
    let (a, b) = (a.min(b), a.max(b));
    VmwMarkers {
        span: Some((a, b)),
        samples: Some((a.round() as usize, b.round() as usize)),
        locked,
    }
}

fn keyed() -> Signal {
    let n = (SECS * SR) as usize;
    let x: Vec<f32> = (0..n)
        .map(|k| if (k / 40) % 3 == 0 { 1.0 } else { -1.0 })
        .collect();
    Signal::new(x.into(), SR, "keyed")
}

impl Rig {
    fn new(start: f64, marks: VmwMarkers) -> Rig {
        let p = VmwPanel::new(1, &keyed(), 0, Some(TS), start);
        let ctx = egui::Context::default();
        crate::tour::set_active(&ctx, true);
        let mut r = Rig {
            ctx,
            time: 0.0,
            p,
            marks,
            out: VmwOut::default(),
            cursor: CursorIcon::Default,
            mods: Modifiers::NONE,
        };
        r.settle();
        r
    }

    /// Markers at columns `ca` and `cb` of row 0 of a raster from `start`.
    fn in_row0(start: f64, ca: f64, cb: f64, locked: bool) -> Rig {
        let a = ((start + ca * TS) * SR).round();
        let b = ((start + cb * TS) * SR).round();
        Rig::new(start, marks_at(a, b, locked.then_some(a as usize)))
    }

    fn dt(&self) -> Option<f64> {
        self.marks
            .span
            .map(|(a, b)| (b - a) / SR)
            .filter(|d| *d > 0.0)
    }

    fn frame(&mut self, mut events: Vec<Event>) {
        self.time += 0.05;
        events.insert(0, Event::ModifiersChanged(self.mods));
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1400.0, 900.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let dt = self.dt();
        let (p, marks) = (&mut self.p, self.marks);
        let mut o = VmwOut::default();
        let out = self.ctx.run_ui(input, |ui| {
            o = p.ui(ui, dt, marks, false);
        });
        if let Some((a, b)) = o.markers {
            let (pa, pb) = o.marker_pos.unwrap_or((a as f64, b as f64));
            assert_eq!(pa.round() as usize, a.min(self.p.len));
            assert_eq!(pb.round() as usize, b.min(self.p.len));
            let locked = self.marks.locked;
            self.marks = marks_at(pa, pb, locked);
            // A locked marker keeps its sample (the WF's rule).
            if let Some(l) = locked {
                assert!(a == l || b == l, "the locked marker {l} moved: {a}, {b}");
            }
        }
        self.out = o;
        self.cursor = out.platform_output.cursor_icon;
        out.drop_without_applying_deltas();
    }

    fn settle(&mut self) {
        let t0 = Instant::now();
        loop {
            self.frame(Vec::new());
            if self.p.is_settled() {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(30), "raster job");
            std::thread::sleep(Duration::from_millis(2));
        }
        self.frame(Vec::new());
    }

    fn drag(&mut self, a: Pos2, z: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(a)]);
        self.frame(vec![btn(a, true)]);
        for k in 1..=6 {
            self.frame(vec![Event::PointerMoved(a + (z - a) * (k as f32 / 6.0))]);
        }
        self.frame(vec![btn(z, false)]);
        self.frame(Vec::new());
    }

    /// A press at `a`, moved to `z`, not released (the cursor while dragging).
    fn press_move(&mut self, a: Pos2, z: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(a)]);
        self.frame(vec![btn(a, true)]);
        for k in 1..=3 {
            self.frame(vec![Event::PointerMoved(a + (z - a) * (k as f32 / 3.0))]);
        }
    }

    fn release(&mut self, z: Pos2) {
        self.frame(vec![btn(z, false)]);
        self.frame(Vec::new());
    }

    fn click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(vec![btn(p, true)]);
        self.frame(vec![btn(p, false)]);
        self.frame(Vec::new());
    }

    fn hover(&mut self, p: Pos2) -> CursorIcon {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(Vec::new());
        self.cursor
    }

    fn anchor(&self, name: &str) -> Rect {
        crate::tour::find_anchor(&self.ctx, name, None)
            .unwrap_or_else(|| panic!("no anchor {name}"))
    }

    fn rect(&self) -> Rect {
        self.p.raster_rect()
    }

    fn band(&self) -> f32 {
        self.rect().top() + 4.0
    }

    /// x of column `c` (0…1) of the full-line view.
    fn x(&self, c: f64) -> f32 {
        let r = self.rect();
        r.left() + (c * f64::from(r.width())) as f32
    }

    fn span(&self) -> (f64, f64) {
        self.marks.span.expect("markers")
    }

    /// Samples per point of the full-line view.
    fn spp(&self) -> f64 {
        TS * SR / f64::from(self.rect().width())
    }
}

/// V-17: the More panel stays open across clicks on its controls, on the raster and drags of
/// the markers; its controls act; × and the toggle close it.
#[test]
fn v17_more_panel_stays_open() {
    let mut r = Rig::in_row0(0.5, 0.3, 0.6, false);
    assert!(!r.p.more_open);
    let top0 = r.rect().top();
    let more = r.anchor("vmw:More");
    r.click(more.center());
    assert!(r.p.more_open, "More opens the panel");
    r.frame(Vec::new());
    assert!(
        r.rect().top() > top0,
        "the panel lies above the raster, not over it"
    );
    // Fine: the slider moves, the panel stays.
    let fine = r.anchor("vmw:fine");
    let ts0 = r.p.period();
    r.drag(fine.center(), fine.center() + vec2(fine.width() * 0.3, 0.0));
    assert!(r.p.fine > 0.0, "Fine moved: {}", r.p.fine);
    assert!(r.p.period() > ts0, "TS follows Fine");
    assert!(r.p.more_open, "open after Fine");
    // Straighten ◀ ▶: one step each, the panel stays.
    for (name, up) in [
        ("vmw:straighten_right", true),
        ("vmw:straighten_left", false),
    ] {
        let t = r.p.period();
        r.click(r.anchor(name).center());
        assert!(r.p.more_open, "open after {name}");
        assert_eq!(
            r.p.period() > t,
            up,
            "{name} changed TS: {t} → {}",
            r.p.period()
        );
    }
    // A click in the raster and a drag of a ▼: the panel stays, the raster works.
    let c = r.rect().center();
    r.click(c);
    assert!(r.p.more_open, "open after a click in the raster");
    let (a, b) = r.span();
    let col = |v: f64, r: &Rig| marker_column(v / SR, r.p.start(), r.p.period());
    let xb = r.x(col(b, &r));
    r.drag(pos2(xb, r.band()), pos2(xb + 60.0, r.band()));
    let (a2, b2) = r.span();
    assert_eq!(a2, a, "the other marker stays");
    assert!(b2 > b + 40.0 * r.spp(), "the ▼ moved: {b} → {b2}");
    assert!(r.p.more_open, "open after a marker drag");
    // Clear row markers.
    r.p.set_row_markers(Some((1.0, 1.5)));
    r.frame(Vec::new());
    r.click(r.anchor("vmw:clear_rows").center());
    assert_eq!(r.p.row_markers(), None, "row markers cleared");
    assert!(r.p.more_open, "open after Clear row markers");
    // Multitone grid… reported once.
    let m = r.anchor("vmw:multitone");
    r.time += 1.0;
    r.frame(vec![Event::PointerMoved(m.center())]);
    r.frame(vec![btn(m.center(), true)]);
    r.frame(vec![btn(m.center(), false)]);
    assert!(r.out.multitone, "Multitone grid… reported");
    r.frame(Vec::new());
    assert!(!r.out.multitone, "reported once");
    assert!(r.p.more_open, "open after Multitone grid…");
    // Auto align starts its job.
    r.click(r.anchor("vmw:auto_align").center());
    assert!(
        r.p.align_job.is_some() || r.p.status.is_some(),
        "Auto align started"
    );
    assert!(r.p.more_open, "open after Auto align");
    r.settle();
    // × closes it.
    r.click(r.anchor("vmw:more_close").center());
    assert!(!r.p.more_open, "× closes the panel");
    r.frame(Vec::new());
    assert_eq!(r.rect().top(), top0, "the raster back at its place");
    // The toggle opens and closes it.
    let more = r.anchor("vmw:More");
    r.click(more.center());
    assert!(r.p.more_open);
    r.click(r.anchor("vmw:More").center());
    assert!(!r.p.more_open, "More ▴ closes the panel");
}

/// V-17: the screenshot key `more=1` opens the panel.
#[test]
fn v17_more_key() {
    let s = Signal::new(vec![0.0f32; 4000].into(), 8000.0, "z");
    let mut p = VmwPanel::new(1, &s, 0, Some(0.01), 0.0);
    p.apply_kv("more", "1");
    assert!(p.more_open);
    p.apply_kv("more", "0");
    assert!(!p.more_open);
}

/// V-18: a drag between the ▼ moves both by the same amount (dT kept exactly), with the grab
/// cursor on hover and grabbing while dragging; a ▼ alone still moves only that marker.
#[test]
fn v18_drag_between_moves_both() {
    let mut r = Rig::in_row0(0.5, 0.3, 0.6, false);
    let (a, b) = r.span();
    let band = r.band();
    let mid = r.x(0.45);
    assert_eq!(r.hover(pos2(mid, band)), CursorIcon::Grab, "grab between");
    assert_eq!(
        r.hover(pos2(r.x(0.3), band)),
        CursorIcon::ResizeHorizontal,
        "on a ▼"
    );
    assert_eq!(
        r.hover(pos2(r.x(0.2), band)),
        CursorIcon::Crosshair,
        "outside the pair"
    );
    assert_eq!(
        r.hover(pos2(mid, r.rect().center().y)),
        CursorIcon::Crosshair,
        "below the band"
    );
    // Dragging: grabbing.
    r.press_move(pos2(mid, band), pos2(mid + 100.0, band));
    assert_eq!(r.cursor, CursorIcon::Grabbing, "grabbing while dragging");
    r.release(pos2(mid + 100.0, band));
    let (a2, b2) = r.span();
    assert_eq!(b2 - a2, b - a, "dT kept");
    let want = 100.0 * r.spp();
    assert!(
        (a2 - a - want).abs() <= 1.0,
        "moved by {} samples, want {want}",
        a2 - a
    );
    assert_eq!(a2.fract(), 0.0, "whole samples");
    // To the left.
    let mid = r.x(marker_column((a2 + b2) / 2.0 / SR, r.p.start(), TS));
    r.drag(pos2(mid, band), pos2(mid - 150.0, band));
    let (a3, b3) = r.span();
    assert_eq!(b3 - a3, b - a, "dT kept");
    assert!((a2 - a3 - 150.0 * r.spp()).abs() <= 1.0, "{a2} → {a3}");
    // A ▼ alone: only that marker moves (unchanged).
    let xa = r.x(marker_column(a3 / SR, r.p.start(), TS));
    r.drag(pos2(xa, band), pos2(xa + 30.0, band));
    let (a4, b4) = r.span();
    assert_eq!(b4, b3, "the other one stays");
    assert!(a4 > a3 + 20.0 * r.spp(), "{a3} → {a4}");
    // Between below the band: a new pair, as before.
    let y = r.rect().center().y;
    let x0 = r.x(marker_column((a4 + b4) / 2.0 / SR, r.p.start(), TS));
    r.drag(pos2(x0, y), pos2(x0 + 20.0, y));
    let (a5, b5) = r.span();
    assert!(b5 - a5 < b4 - a4, "a new short pair: {a5}..{b5}");
}

/// V-18 with a sub-sample refinement (V-15 / U-23): both keep their fractions, dT to 1e-9 s.
#[test]
fn v18_refinements_ride_along() {
    let start = 0.5;
    let a = (start + 0.3 * TS) * SR + 0.25;
    let b = (start + 0.6 * TS) * SR - 0.125;
    let mut r = Rig::new(start, marks_at(a, b, None));
    let band = r.band();
    let mid = r.x(0.45);
    r.drag(pos2(mid, band), pos2(mid + 80.0, band));
    let (a2, b2) = r.span();
    assert!(((b2 - a2) - (b - a)).abs() / SR < 1e-9, "dT kept");
    assert!(((a2 - a) - (a2 - a).round()).abs() < 1e-9, "whole samples");
    assert!(a2 > a, "moved");
}

/// V-18 / U-13: with a locked marker a press between the ▼ does not move the pair: the
/// locked one stays and the other follows the pointer (as in WF); no grab cursor.
#[test]
fn v18_locked_marker_blocks_the_pair() {
    let mut r = Rig::in_row0(0.5, 0.3, 0.6, true);
    let (a, b) = r.span();
    let band = r.band();
    let mid = r.x(0.45);
    assert_ne!(r.hover(pos2(mid, band)), CursorIcon::Grab);
    assert_eq!(
        r.hover(pos2(r.x(0.3), band)),
        CursorIcon::NotAllowed,
        "the locked ▼"
    );
    r.drag(pos2(mid, band), pos2(mid + 100.0, band));
    let (a2, b2) = r.span();
    assert_eq!(a2, a, "the locked marker stays");
    assert_ne!(b2, b, "the other one moved");
    // The time under the release (the band's row, U-13 as elsewhere in the raster).
    let want = r.p.time_at(pos2(mid + 100.0, band), r.rect()) * SR;
    assert!((b2 - want).abs() <= 2.0, "to the pointer: {b2} vs {want}");
}

/// V-18 with V-15: dragged past the left / right edge the pair stops when its earlier ▼
/// reaches the left edge (exactly on the row start) / its later ▼ the right edge (exactly a
/// line boundary); dT kept.
#[test]
fn v18_pair_stops_at_the_raster_edges() {
    let start = 0.5;
    let mut r = Rig::in_row0(start, 0.3, 0.6, false);
    let (a, b) = r.span();
    let band = r.band();
    let mid = r.x(0.45);
    r.drag(pos2(mid, band), pos2(mid - 600.0, band));
    let (a2, b2) = r.span();
    assert!(
        (a2 / SR - start).abs() < 1e-9,
        "left at the row start: {a2}"
    );
    assert!(((b2 - a2) - (b - a)).abs() / SR < 1e-9, "dT kept");
    // Right.
    let mid = r.x(0.15);
    r.drag(pos2(mid, band), pos2(mid + 2000.0, band));
    let (a3, b3) = r.span();
    assert!(
        (b3 / SR - (start + TS)).abs() < 1e-9,
        "right at the line end: {b3}"
    );
    assert!(((b3 - a3) - (b - a)).abs() / SR < 1e-9, "dT kept");
}

/// V-18: the pair stops at the record's end, dT kept.
#[test]
fn v18_pair_stops_at_the_record_end() {
    // Row 1 runs past the record's end at column 0.5; the markers in row 1.
    let start = SECS - 1.5 * TS;
    let at = |c: f64| ((start + (1.0 + c) * TS) * SR).round();
    let mut r = Rig::new(start, marks_at(at(0.1), at(0.3), None));
    assert!(
        (r.p.start() - start).abs() < 1e-9,
        "start kept: {}",
        r.p.start()
    );
    let (a, b) = r.span();
    let band = r.band();
    let mid = r.x(0.2);
    // +0.4 line: the later ▼ would land at column 0.7, past the record.
    let dx = 0.4 * r.rect().width();
    r.drag(pos2(mid, band), pos2(mid + dx, band));
    let (a2, b2) = r.span();
    let len = r.p.len as f64;
    assert_eq!(b2, len, "the later one at the end");
    assert_eq!(b2 - a2, b - a, "dT kept");
}

/// V-18: no pair grab when dT is longer than a line (the pair is not drawn within one line).
#[test]
fn v18_no_between_when_dt_exceeds_ts() {
    let start = 0.5;
    let mut r = Rig::in_row0(start, 0.3, 1.6, false);
    let band = r.band();
    assert_ne!(r.hover(pos2(r.x(0.45), band)), CursorIcon::Grab);
}

/// V-18 review: a wrapped pair (the later ▼ drawn left of the earlier one, V-7) is not
/// grabbed between, on either side of the wrap: no grab cursor, and a drag there does not
/// translate the pair (it sets a new one, as before), so no ▼ passes an edge.
#[test]
fn v18_wrapped_pair_is_not_grabbed() {
    // Earlier ▼ at column 0.8, dT = 0.5 TS: the later one drawn at 0.3.
    let mut r = Rig::in_row0(0.5, 0.8, 1.3, false);
    let (a, b) = r.span();
    let band = r.band();
    for c in [0.1, 0.9] {
        assert_ne!(r.hover(pos2(r.x(c), band)), CursorIcon::Grab, "column {c}");
    }
    for (c, dx) in [(0.1, -0.09), (0.1, 0.1), (0.9, 0.09), (0.9, -0.1)] {
        let mut r = Rig::in_row0(0.5, 0.8, 1.3, false);
        let w = r.rect().width();
        let p0 = pos2(r.x(c), band);
        r.drag(p0, p0 + vec2(dx * w, 0.0));
        let (a2, b2) = r.span();
        assert!(
            (b2 - a2 - (b - a)).abs() > 1.0,
            "column {c}, dx {dx}: a new pair, not the pair moved ({a2}..{b2})"
        );
    }
}

/// V-18 review: with dT = TS on both edges (after an edge snap, As time N = 1) the pair is not
/// grabbed between (it could not move): no grab cursor; a drag sets a new pair as before.
#[test]
fn v18_dt_equal_ts_is_not_grabbed() {
    let start = 0.5;
    let a = start * SR;
    let b = (start + TS) * SR;
    let mut r = Rig::new(start, marks_at(a, b, None));
    let band = r.band();
    assert_ne!(r.hover(pos2(r.x(0.5), band)), CursorIcon::Grab);
    let p0 = pos2(r.x(0.5), band);
    r.drag(p0, p0 + vec2(60.0, 0.0));
    let (a2, b2) = r.span();
    assert!(b2 - a2 < 0.5 * TS * SR, "a new short pair: {a2}..{b2}");
}

/// V-18 with V-11: in a view of two lines (several copies of each ▼) a drag between a pair of
/// copies moves both by the drag's share of the view; dragged right, the pair stops when the
/// rightmost copy of the later ▼ reaches the right edge (a line boundary there), dT kept.
/// Zoomed in, the earlier ▼ stops on the left edge's column.
#[test]
fn v18_zoomed_views() {
    let start = 0.5;
    let mut r = Rig::in_row0(start, 0.3, 0.6, false);
    r.p.set_x_view(0.0, 2.0);
    r.settle();
    let (a, b) = r.span();
    let band = r.band();
    let w = f64::from(r.rect().width());
    // Copies: earlier at 0.15 W and 0.65 W, later at 0.3 W and 0.8 W.
    let x = |c: f64, r: &Rig| r.rect().left() + (c * w) as f32;
    assert_eq!(r.hover(pos2(x(0.72, &r), band)), CursorIcon::Grab);
    assert_eq!(r.hover(pos2(x(0.22, &r), band)), CursorIcon::Grab);
    let p0 = pos2(x(0.72, &r), band);
    r.drag(p0, p0 + vec2((0.1 * w) as f32, 0.0));
    let (a2, b2) = r.span();
    assert_eq!(b2 - a2, b - a, "dT kept");
    let want = 0.2 * TS * SR;
    assert!((a2 - a - want).abs() <= 1.0, "moved {} vs {want}", a2 - a);
    // Far right: the copy at 0.9 W stops on the right edge (column 0 of a line).
    let p0 = pos2(x(0.85, &r), band);
    r.drag(p0, p0 + vec2((0.5 * w) as f32, 0.0));
    let (a3, b3) = r.span();
    assert!(((b3 - a3) - (b - a)).abs() / SR < 1e-9, "dT kept");
    let cb = marker_column(b3 / SR, start, TS);
    assert!(cb.min(1.0 - cb) < 1e-9, "later ▼ on a line boundary: {cb}");
    // Zoomed in: columns 0.25…0.75 shown.
    let mut r = Rig::in_row0(start, 0.3, 0.6, false);
    r.p.set_x_view(0.25, 0.5);
    r.settle();
    let (a, b) = r.span();
    let w = f64::from(r.rect().width());
    let p0 = pos2(r.rect().left() + (0.4 * w) as f32, band);
    assert_eq!(r.hover(p0), CursorIcon::Grab);
    r.drag(p0, p0 - vec2((0.6 * w) as f32, 0.0));
    let (a2, b2) = r.span();
    assert!(((b2 - a2) - (b - a)).abs() / SR < 1e-9, "dT kept");
    let ca = marker_column(a2 / SR, start, TS);
    assert!(
        (ca - 0.25).abs() < 1e-9,
        "earlier ▼ on the left edge's column: {ca}"
    );
    // The later ▼ off the zoomed view: no grab between.
    let mut r = Rig::in_row0(start, 0.3, 0.9, false);
    r.p.set_x_view(0.25, 0.5);
    r.settle();
    let w = r.rect().width();
    assert_ne!(
        r.hover(pos2(r.rect().left() + 0.5 * w, band)),
        CursorIcon::Grab
    );
}

/// V-18 / V-12: Shift + press between the ▼ still sets row markers; the V markers stay.
#[test]
fn v18_shift_between_sets_row_markers() {
    let mut r = Rig::in_row0(0.5, 0.3, 0.6, false);
    let span = r.span();
    let band = r.band();
    r.mods = Modifiers::SHIFT;
    let p0 = pos2(r.x(0.45), band);
    assert_ne!(r.hover(p0), CursorIcon::Grab);
    r.drag(p0, p0 + vec2(40.0, 60.0));
    r.mods = Modifiers::NONE;
    r.frame(Vec::new());
    assert_eq!(r.span(), span, "V markers unchanged");
    assert!(r.p.row_markers().is_some(), "row markers set");
}
