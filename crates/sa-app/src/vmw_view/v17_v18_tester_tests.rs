//! V-17 / V-18 tester suite (VMW panel level, GitHub issue #36): the record-start clamp, sub-
//! sample refinements through a middle move and an edge stop, a locked later marker, As time
//! (TS = N × dT stays bound through a pair move), strobed / merged row views, the More panel
//! next to the other top-row controls and screenshot keys, and the raster's time mapping
//! under the open panel.
//!
//! The rig plays the WF window's part as in `v17_v18_tests`: the pair the panel reports becomes
//! the document's markers of the next frame.

use super::*;
use eframe::egui::{CursorIcon, Event, Modifiers, PointerButton, Pos2, RawInput, Rect, pos2, vec2};
use std::time::{Duration, Instant};

const SR: f64 = 2366.0;
const TS: f64 = 0.149_735_513;
/// Record length (s).
const SECS: f64 = 30.0;

struct Rig {
    ctx: egui::Context,
    time: f64,
    p: VmwPanel,
    marks: VmwMarkers,
    cursor: CursorIcon,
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
            cursor: CursorIcon::Default,
        };
        r.settle();
        r
    }

    fn dt(&self) -> Option<f64> {
        self.marks
            .span
            .map(|(a, b)| (b - a) / SR)
            .filter(|d| *d > 0.0)
    }

    fn frame(&mut self, mut events: Vec<Event>) {
        self.time += 0.05;
        events.insert(0, Event::ModifiersChanged(Modifiers::NONE));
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
            // The WF window keeps the locked marker as the locked one (U-13).
            self.marks = marks_at(pa, pb, locked);
            if let Some(l) = locked {
                assert!(a == l || b == l, "the locked marker {l} moved: {a}, {b}");
            }
        }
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

    /// Samples per point of the full-line view (TS of the panel now).
    fn spp(&self) -> f64 {
        self.p.period() * SR / f64::from(self.rect().width())
    }

    /// x of the middle of the pair in the full-line view.
    fn mid_x(&self) -> f32 {
        let (a, b) = self.span();
        self.x(marker_column(
            (a + b) / 2.0 / SR,
            self.p.start(),
            self.p.period(),
        ))
    }
}

/// V-18: row 0 starts half a line before the record (V-11): dragged far left, the earlier ▼
/// would reach the left edge's column before the record's start; the pair stops at sample 0
/// instead, dT kept exactly (also with sub-sample refinements on both markers).
#[test]
fn v18t_pair_stops_at_the_record_start() {
    let start = -0.5 * TS;
    // Columns 0.6 and 0.85: times 0.1 TS and 0.35 TS, with refinements.
    let a = 0.1 * TS * SR + 0.25;
    let b = 0.35 * TS * SR - 0.375;
    let mut r = Rig::new(start, marks_at(a, b, None));
    assert!((r.p.start() - start).abs() < 1e-12, "start {}", r.p.start());
    let band = r.band();
    let mid = r.x(0.72);
    assert_eq!(r.hover(pos2(mid, band)), CursorIcon::Grab, "grab between");
    r.drag(pos2(mid, band), pos2(mid - 900.0, band));
    let (a2, b2) = r.span();
    assert_eq!(a2, 0.0, "the earlier one at the record's start");
    assert!(((b2 - a2) - (b - a)).abs() < 1e-9, "dT kept: {a2}..{b2}");
    // A further drag left: nothing moves.
    let mid = r.mid_x();
    r.drag(pos2(mid, band), pos2(mid - 200.0, band));
    assert_eq!(r.span(), (a2, b2), "stays at the start");
}

/// V-18 / U-23: a middle move keeps each marker's sub-sample fraction exactly (both moved by
/// the same whole number of samples), and repeated moves back and forth do not drift dT.
#[test]
fn v18t_refinements_kept_over_many_moves() {
    let start = 0.5;
    let a = (start + 0.3 * TS) * SR + 0.3125;
    let b = (start + 0.6 * TS) * SR - 0.4375;
    let (fa, fb) = (a - a.floor(), b - b.floor());
    let mut r = Rig::new(start, marks_at(a, b, None));
    let band = r.band();
    for (k, dx) in [70.0f32, -130.0, 45.0, 25.0, -40.0].into_iter().enumerate() {
        let m = r.mid_x();
        let (a0, _) = r.span();
        r.drag(pos2(m, band), pos2(m + dx, band));
        let (a2, b2) = r.span();
        assert_eq!(b2 - a2, b - a, "step {k}: dT bit-exact");
        assert!(
            (a2 - a2.floor() - fa).abs() < 1e-9,
            "step {k}: fraction of a"
        );
        assert!(
            (b2 - b2.floor() - fb).abs() < 1e-9,
            "step {k}: fraction of b"
        );
        let want = f64::from(dx) * r.spp();
        assert!(
            (a2 - a0 - want).abs() <= 1.0,
            "step {k}: moved {} vs {want}",
            a2 - a0
        );
    }
}

/// V-18 / V-15 with refinements: stopped on the left edge the earlier ▼ is exactly the row
/// start (its fraction replaced), the later one moved by the same sub-sample amount (dT kept
/// to 1e-9 s); stopped on the right edge the later ▼ is exactly the end of its line.
#[test]
fn v18t_edge_stop_with_refinements() {
    let start = 0.5;
    let a = (start + 0.3 * TS) * SR + 0.25;
    let b = (start + 0.6 * TS) * SR - 0.125;
    let mut r = Rig::new(start, marks_at(a, b, None));
    let band = r.band();
    let m = r.mid_x();
    r.drag(pos2(m, band), pos2(m - 700.0, band));
    let (a2, b2) = r.span();
    assert!((a2 / SR - start).abs() < 1e-9, "on the row start: {a2}");
    assert!(((b2 - a2) - (b - a)).abs() / SR < 1e-9, "dT kept");
    let m = r.mid_x();
    r.drag(pos2(m, band), pos2(m + 1500.0, band));
    let (a3, b3) = r.span();
    assert!(
        (b3 / SR - (start + TS)).abs() < 1e-9,
        "on the line end: {b3}"
    );
    assert!(((b3 - a3) - (b - a)).abs() / SR < 1e-9, "dT kept");
}

/// V-18 / U-13: the later marker locked: no grab cursor between; a press there moves the
/// unlocked marker to the time under the pointer (not a pair move), the locked one stays.
#[test]
fn v18t_locked_later_marker_blocks_the_pair() {
    let start = 0.5;
    let a = ((start + 0.3 * TS) * SR).round();
    let b = ((start + 0.6 * TS) * SR).round();
    let mut r = Rig::new(start, marks_at(a, b, Some(b as usize)));
    let band = r.band();
    let mid = r.x(0.45);
    assert_ne!(r.hover(pos2(mid, band)), CursorIcon::Grab, "no grab");
    assert_eq!(
        r.hover(pos2(r.x(0.6), band)),
        CursorIcon::NotAllowed,
        "the locked ▼"
    );
    let z = pos2(mid - 100.0, band);
    r.drag(pos2(mid, band), z);
    let (a2, b2) = r.span();
    // The pointer's marker at the time under the release (the band's row, as elsewhere).
    let want = r.p.time_at(z, r.rect()) * SR;
    let other = if a2 == b { b2 } else { a2 };
    assert!(a2 == b || b2 == b, "the locked marker stays: {a2}..{b2}");
    assert!(
        (other - want).abs() <= 2.0,
        "to the pointer: {other} vs {want}"
    );
    assert!(
        (b2 - a2 - (b - a)).abs() > 1.0,
        "not a pair move: {a2}..{b2}"
    );
}

/// V-18 with V-8: As time with TS = 3 × dT: the pair is grabbed between and moved; dT is kept,
/// so TS stays exactly 3 × dT, bound, As time on.
#[test]
fn v18t_as_time_stays_bound_through_a_pair_move() {
    let start = 0.5;
    let a = ((start + 0.2 * TS) * SR).round();
    let b = a + 50.0;
    let mut r = Rig::new(start, marks_at(a, b, None));
    let dt = 50.0 / SR;
    r.p.set_as_time(true, Some(dt));
    r.p.set_mult(3);
    r.settle();
    assert_eq!(r.p.as_time(), (true, 3));
    let ts = r.p.period();
    assert!((ts - 3.0 * dt).abs() < 1e-12, "TS = 3 dT: {ts}");
    let band = r.band();
    let m = r.mid_x();
    assert_eq!(r.hover(pos2(m, band)), CursorIcon::Grab, "grab between");
    r.drag(pos2(m, band), pos2(m + 120.0, band));
    let (a2, b2) = r.span();
    assert_eq!(b2 - a2, 50.0, "dT kept");
    assert!(a2 > a + 100.0 * r.spp() - 1.0, "moved: {a} → {a2}");
    r.settle();
    assert_eq!(r.p.as_time(), (true, 3), "As time kept");
    assert_eq!(r.p.period(), ts, "TS unchanged");
}

/// V-18 with V-11 / V-13 rows: a strobe step S = 4 (rows k·TS apart) and Y zoomed out (rows
/// merged): the band still moves both by the drag's share of one line (the step does not
/// scale the X move), dT kept.
#[test]
fn v18t_strobed_and_merged_rows() {
    for (step, yzoom) in [(4u32, None), (1, Some("0.25")), (3, Some("6"))] {
        let start = 0.5;
        let a = ((start + 0.3 * TS) * SR).round();
        let b = ((start + 0.6 * TS) * SR).round();
        let mut r = Rig::new(start, marks_at(a, b, None));
        r.p.apply_kv("step", &step.to_string());
        if let Some(z) = yzoom {
            r.p.apply_kv("yzoom", z);
        }
        r.settle();
        let band = r.band();
        let m = r.x(0.45);
        assert_eq!(
            r.hover(pos2(m, band)),
            CursorIcon::Grab,
            "step {step}, yzoom {yzoom:?}"
        );
        r.drag(pos2(m, band), pos2(m + 90.0, band));
        let (a2, b2) = r.span();
        assert_eq!(b2 - a2, b - a, "step {step}: dT kept");
        let want = 90.0 * r.spp();
        assert!(
            (a2 - a - want).abs() <= 1.0,
            "step {step}, yzoom {yzoom:?}: moved {} vs {want}",
            a2 - a
        );
    }
}

/// V-18: a press-release between the ▼ without a move leaves both markers where they were
/// (no report of a changed pair, no Undo step for the WF window).
#[test]
fn v18t_click_between_changes_nothing() {
    let start = 0.5;
    let a = (start + 0.3 * TS) * SR + 0.25;
    let b = (start + 0.6 * TS) * SR - 0.125;
    let mut r = Rig::new(start, marks_at(a, b, None));
    let p = pos2(r.x(0.45), r.band());
    r.click(p);
    assert_eq!(r.span(), (a, b), "unchanged");
}

/// V-17: the More panel stays open across the top row's other controls — As time on / off,
/// Info, a TS typed (`period`) and the strobe step — and across a pair move (V-18) under it.
#[test]
fn v17t_panel_survives_other_controls() {
    let start = 0.5;
    let a = ((start + 0.3 * TS) * SR).round();
    let b = ((start + 0.6 * TS) * SR).round();
    let mut r = Rig::new(start, marks_at(a, b, None));
    r.click(r.anchor("vmw:More").center());
    assert!(r.p.more_open);
    r.click(r.anchor("vmw:As time").center());
    assert!(r.p.as_time().0, "As time on");
    assert!(r.p.more_open, "open after As time on");
    r.click(r.anchor("vmw:As time").center());
    assert!(!r.p.as_time().0, "As time off");
    assert!(r.p.more_open, "open after As time off");
    r.click(r.anchor("vmw:Info").center());
    assert!(r.p.more_open, "open after Info");
    r.p.apply_kv("period", "120");
    r.p.apply_kv("step", "2");
    r.settle();
    assert!(r.p.more_open, "open after TS / step changes");
    let (a, b) = r.span();
    let band = r.band();
    let m = r.mid_x();
    assert_eq!(r.hover(pos2(m, band)), CursorIcon::Grab);
    r.drag(pos2(m, band), pos2(m + 50.0, band));
    let (a2, b2) = r.span();
    assert_eq!(b2 - a2, b - a, "dT kept with the panel open");
    assert!(a2 > a, "moved");
    assert!(r.p.more_open, "open after a pair move");
}

/// V-17: `--demod more=…` spellings: `0` / `off` / `false` close, anything else opens.
#[test]
fn v17t_more_key_spellings() {
    let s = Signal::new(vec![0.0f32; 4000].into(), 8000.0, "z");
    let mut p = VmwPanel::new(1, &s, 0, Some(0.01), 0.0);
    for (v, open) in [
        ("1", true),
        ("off", false),
        ("on", true),
        ("false", false),
        ("true", true),
        ("0", false),
        ("yes", true),
    ] {
        p.apply_kv("more", v);
        assert_eq!(p.more_open, open, "more={v}");
    }
}

/// V-17: not saved in sessions: the state of a panel with More open restores closed.
#[test]
fn v17t_not_in_sessions() {
    let s = Signal::new(vec![0.0f32; 4000].into(), 8000.0, "z");
    let mut p = VmwPanel::new(1, &s, 0, Some(0.01), 0.0);
    p.apply_kv("more", "1");
    let st = p.session_state();
    let json = serde_json::to_string(&st).unwrap();
    assert!(
        !json.contains("more"),
        "no More flag in the session: {json}"
    );
    let mut q = VmwPanel::new(2, &s, 0, Some(0.01), 0.0);
    q.restore_session(&st);
    assert!(!q.more_open, "restored closed");
}

/// V-17: the panel lies above the raster, which keeps its width; the time under a point at
/// the same offset from the raster's top-left corner is the same with the panel open and
/// closed, and a new pair drawn below the band with the panel open lands on the samples of
/// that mapping (row and column).
#[test]
fn v17t_open_panel_keeps_the_time_mapping() {
    let start = 0.5;
    let a = ((start + 0.3 * TS) * SR).round();
    let b = ((start + 0.6 * TS) * SR).round();
    let mut r = Rig::new(start, marks_at(a, b, None));
    let closed = r.rect();
    let offs = [(0.1f32, 3.0f32), (0.5, 9.0), (0.9, 25.0), (0.33, 41.0)];
    let t_closed: Vec<f64> = offs
        .iter()
        .map(|&(c, y)| {
            r.p.time_at(closed.left_top() + vec2(c * closed.width(), y), closed)
        })
        .collect();
    r.click(r.anchor("vmw:More").center());
    r.settle();
    let open = r.rect();
    assert!(open.top() > closed.top(), "below the panel");
    assert_eq!(open.width(), closed.width(), "same width");
    assert_eq!(open.left(), closed.left(), "same left edge");
    for (&(c, y), t0) in offs.iter().zip(&t_closed) {
        let t =
            r.p.time_at(open.left_top() + vec2(c * open.width(), y), open);
        assert_eq!(t, *t0, "offset ({c}, {y})");
    }
    // A new pair in row 3 from column 0.2 to 0.5.
    let rh = r.p.row_h();
    let y = open.top() + 3.5 * rh;
    assert!(y > r.band() + 2.0, "below the band");
    r.drag(pos2(r.x(0.2), y), pos2(r.x(0.5), y));
    let (a2, b2) = r.span();
    let want_a = (start + 3.0 * TS + 0.2 * TS) * SR;
    let want_b = (start + 3.0 * TS + 0.5 * TS) * SR;
    assert!((a2 - want_a).abs() <= 1.0, "{a2} vs {want_a}");
    assert!((b2 - want_b).abs() <= 1.5, "{b2} vs {want_b}");
    assert!(r.p.more_open);
}
