//! V/H marker interaction (M-1): hit-testing of the four marker lines and the drag state
//! machine of the sonogram windows. Pure logic, no UI types — the sonogram widget maps the
//! pointer to plot coordinates and calls these functions.
//!
//! Mouse scheme (shown in the hint line under every sonogram):
//! * as in SA a marker is moved only by its triangle or on a scale (U-13): a press on a marker
//!   line inside the plot is a press on the empty plot;
//! * left-drag in the plot → the dragged time × frequency rectangle sets the V and the H
//!   markers in one motion; an axis is set when the pointer moved more than [`MIN_RECT_PX`]
//!   along it, else it keeps its markers (a flat drag sets only V, a thin vertical one only
//!   H, a click nothing). Small or narrow rectangles (e.g. a narrow band over a long time)
//!   set both pairs;
//! * Shift + left-drag, or right-drag → new H pair (frequency);
//! * Cmd/Ctrl + left-drag → the same rectangle;
//! * drag on a scale (U-5; time scale → V markers, frequency scale → H markers): between the
//!   two markers → moves both ([`Drag::MoveV`] / [`Drag::MoveH`], kept inside the signal), on
//!   a marker → moves only that one, elsewhere → a new pair ([`scale_hit`], [`begin_scale`]);
//!   the plot's top band (the ▼ triangles of the V markers) works as the time scale, its left
//!   band (the ▶ triangles of the H markers) and right band as the frequency scale;
//! * middle-drag, wheel / two-finger scroll → pan time (the wheel rules of every plot:
//!   [`crate::plot_util`], U-10);
//! * double-click in the plot → this window's markers off, again → back on (M-1; U-2: the
//!   same in every window with markers); double-click on a scale → full view;
//! * right click on a V marker (line or ▼ triangle, also on the time scale) → fixed (red) /
//!   freed (U-13): a fixed marker keeps its time and never moves by a drag — it is the anchor
//!   of the V side of every drag;
//! * pans keep the V markers on the screen (U-13, Options ▸ Markers stay on screen when
//!   scrolling, [`follow_pan`]; a fixed one keeps its time); zooming never moves them;
//! * right click (no drag) elsewhere → context menu.

use sa_core::Selection;

/// Pick distance of a marker line in points.
pub const PICK_PX: f32 = 5.0;
/// A rectangle drag sets the markers of an axis only when the pointer moved more than this
/// (points) along it — just above hand jitter, so small selections still work.
pub const MIN_RECT_PX: f32 = 3.0;

/// One of the four marker lines. Since U-13 the windows no longer grab a line inside the
/// plot (only its triangle or a scale moves a marker), so the app always passes no line to
/// [`begin`]; the line grab of the state machine stays for its tests.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Line {
    /// Left V marker (start of the time interval).
    VStart,
    /// Right V marker.
    VEnd,
    /// Lower H marker.
    HLo,
    /// Upper H marker.
    HHi,
}

#[cfg_attr(not(test), allow(dead_code))]
impl Line {
    /// `true` for the V (time) markers.
    pub fn is_v(self) -> bool {
        matches!(self, Line::VStart | Line::VEnd)
    }
}

/// Screen positions of the marker lines: x of the V markers, y of the H markers.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LinePos {
    /// x of `(VStart, VEnd)`.
    pub v: Option<(f32, f32)>,
    /// y of `(HLo, HHi)`.
    pub h: Option<(f32, f32)>,
}

/// The marker line nearest to `(x, y)` within `pick` points, if any. V lines span the whole
/// plot height and H lines its whole width, so only the perpendicular distance counts.
#[cfg_attr(not(test), allow(dead_code))]
pub fn hit_test(pos: &LinePos, x: f32, y: f32, pick: f32) -> Option<Line> {
    let mut best: Option<(f32, Line)> = None;
    let mut consider = |d: f32, l: Line| {
        if d <= pick && best.is_none_or(|(b, _)| d < b) {
            best = Some((d, l));
        }
    };
    if let Some((s, e)) = pos.v {
        consider((x - s).abs(), Line::VStart);
        consider((x - e).abs(), Line::VEnd);
    }
    if let Some((lo, hi)) = pos.h {
        consider((y - lo).abs(), Line::HLo);
        consider((y - hi).abs(), Line::HHi);
    }
    best.map(|(_, l)| l)
}

/// Mouse button that started a drag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Button {
    Primary,
    Secondary,
    Middle,
}

/// Keyboard modifiers at the start of a drag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Mods {
    pub shift: bool,
    /// Cmd on macOS, Ctrl elsewhere.
    pub command: bool,
}

/// Where a drag started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Zone {
    /// The plot.
    Plot,
    /// The frequency axis.
    FreqAxis,
    /// The time axis.
    TimeAxis,
}

/// A drag in progress.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Drag {
    /// V markers: the other end stays at this sample (moving one line, or a new pair).
    V(usize),
    /// H markers: the other end stays at this frequency (Hz).
    H(f64),
    /// New V × H rectangle from the corner `(s0, f0)`. `orig`: the selection at the press,
    /// kept on an axis the pointer has not moved far enough along. `scale`: points per
    /// sample and per Hz ([`Drag::with_scale`]); `None`: any motion counts.
    Rect {
        s0: usize,
        f0: f64,
        orig: Selection,
        scale: Option<(f64, f64)>,
    },
    /// Both V markers move together (drag on the time scale between them, U-5): `orig` at
    /// the press, `at` = sample under the press, `len` = signal length (the pair stays
    /// inside `[0, len]`).
    MoveV {
        orig: (usize, usize),
        at: usize,
        len: usize,
    },
    /// Both H markers move together (frequency scale, U-5), inside `full` (Hz).
    MoveH {
        orig: (f64, f64),
        at: f64,
        full: (f64, f64),
    },
    /// Panning the time axis.
    Pan,
    /// Dragging the scroll-bar thumb; offset of the grab point from `t0` in seconds.
    Thumb(f64),
}

impl Drag {
    /// A rectangle drag ([`Drag::Rect`]) on a plot with `pt_per_sample` / `pt_per_hz` points
    /// per sample / Hz: an axis changes only past [`MIN_RECT_PX`].
    /// Other drags are returned unchanged.
    pub fn with_scale(self, pt_per_sample: f64, pt_per_hz: f64) -> Drag {
        match self {
            Drag::Rect { s0, f0, orig, .. } => Drag::Rect {
                s0,
                f0,
                orig,
                scale: Some((pt_per_sample.abs(), pt_per_hz.abs())),
            },
            d => d,
        }
    }
}

/// Start a drag at sample `s` / frequency `f` (the press position), with `hit` the marker
/// line under the press point.
pub fn begin(
    sel: &Selection,
    zone: Zone,
    hit: Option<Line>,
    button: Button,
    mods: Mods,
    s: usize,
    f: f64,
) -> Drag {
    match zone {
        Zone::FreqAxis => return Drag::H(f),
        Zone::TimeAxis => return Drag::V(s),
        Zone::Plot => {}
    }
    if button == Button::Middle {
        return Drag::Pan;
    }
    if let Some(line) = hit {
        // Grab one line: the opposite one stays fixed.
        match line {
            Line::VStart => {
                if let Some((_, e)) = sel.time {
                    return Drag::V(e);
                }
            }
            Line::VEnd => {
                if let Some((st, _)) = sel.time {
                    return Drag::V(st);
                }
            }
            Line::HLo => {
                if let Some((_, hi)) = sel.freq {
                    return Drag::H(hi);
                }
            }
            Line::HHi => {
                if let Some((lo, _)) = sel.freq {
                    return Drag::H(lo);
                }
            }
        }
    }
    let rect = Drag::Rect {
        s0: s,
        f0: f,
        orig: *sel,
        scale: None,
    };
    match button {
        Button::Secondary => Drag::H(f),
        _ if mods.command => rect,
        _ if mods.shift => Drag::H(f),
        _ => rect,
    }
}

/// Where a press on a scale (ruler) lies relative to its marker pair (U-5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleHit {
    /// On the first marker of the pair (V start / lower H), within the pick distance.
    First,
    /// On the second marker (V end / upper H).
    Second,
    /// Strictly between the two markers.
    Between,
    /// Elsewhere, or no markers.
    Outside,
}

/// Hit-test a press at screen coordinate `p` on a scale whose markers are at `pair` (screen
/// coordinates along the scale, in either order) with pick distance `pick` points. A marker
/// wins over "between" (the nearer one when both are close).
pub fn scale_hit(pair: Option<(f32, f32)>, p: f32, pick: f32) -> ScaleHit {
    let Some((a, b)) = pair else {
        return ScaleHit::Outside;
    };
    if !(a.is_finite() && b.is_finite() && p.is_finite()) {
        return ScaleHit::Outside;
    }
    let (da, db) = ((p - a).abs(), (p - b).abs());
    if da <= pick || db <= pick {
        return if da <= db {
            ScaleHit::First
        } else {
            ScaleHit::Second
        };
    }
    if p > a.min(b) && p < a.max(b) {
        ScaleHit::Between
    } else {
        ScaleHit::Outside
    }
}

/// Start a drag on a scale (U-5): `zone` is [`Zone::TimeAxis`] (V markers) or
/// [`Zone::FreqAxis`] (H markers), `hit` from [`scale_hit`] with the pair in the selection's
/// order, `s` / `f` the press position, `len` the signal length (samples), `full` the
/// frequency range. On a marker → that marker moves alone; between → both move; elsewhere →
/// a new pair. A press on [`Zone::Plot`] is handled by [`begin`].
pub fn begin_scale(
    sel: &Selection,
    zone: Zone,
    hit: ScaleHit,
    s: usize,
    f: f64,
    len: usize,
    full: (f64, f64),
) -> Drag {
    match zone {
        Zone::TimeAxis => match (sel.time, hit) {
            (Some((_, e)), ScaleHit::First) => Drag::V(e),
            (Some((st, _)), ScaleHit::Second) => Drag::V(st),
            (Some(orig), ScaleHit::Between) => Drag::MoveV { orig, at: s, len },
            _ => Drag::V(s),
        },
        Zone::FreqAxis => match (sel.freq, hit) {
            (Some((_, hi)), ScaleHit::First) => Drag::H(hi),
            (Some((lo, _)), ScaleHit::Second) => Drag::H(lo),
            (Some(orig), ScaleHit::Between) => Drag::MoveH { orig, at: f, full },
            _ => Drag::H(f),
        },
        Zone::Plot => Drag::V(s),
    }
}

/// Move a pair `orig` by `d` keeping it inside `[lo, hi]` (its width kept; a pair wider than
/// the range is only moved to `lo`).
pub fn shift_pair(orig: (f64, f64), d: f64, (lo, hi): (f64, f64)) -> (f64, f64) {
    let (a, b) = (orig.0.min(orig.1), orig.0.max(orig.1));
    if !d.is_finite() {
        return (a, b);
    }
    let d = d.min(hi - b).max(lo - a);
    (a + d, b + d)
}

/// U-13 ("Markers stay on screen when scrolling", SA's behaviour): the V markers `time` after
/// the view panned by `d` samples (positive: towards the end of the record), so they keep
/// their screen position. Both markers move by the same amount (dT is kept exactly) and stop
/// at the record `[0, len]`, keeping dT; a `fixed` marker (right-clicked, red) keeps its
/// sample and only the other one moves (clamped to the record on its own). A `fixed` value
/// that is not one of the markers is ignored. Zooming never calls this: the markers keep
/// their times.
pub fn follow_pan(
    time: (usize, usize),
    d: i64,
    fixed: Option<usize>,
    len: usize,
) -> (usize, usize) {
    let (a, b) = (time.0.min(time.1), time.0.max(time.1));
    let (a64, b64, len64) = (a as i64, b as i64, len as i64);
    let shift = |p: i64, d: i64| (p + d).clamp(0, len64.max(0)) as usize;
    match fixed {
        Some(f) if f == a => (a, shift(b64, d)),
        Some(f) if f == b => (shift(a64, d), b),
        _ => {
            // The pair stops at the edges with its width (a pair partly outside the record
            // is not pulled further out).
            let d = d.min((len64 - b64).max(0)).max((-a64).min(0));
            (shift(a64, d), shift(b64, d))
        }
    }
}

/// The marker that keeps its time during a pan (U-13) when this window fixed `own` and the
/// document's other window (sharing the markers) fixed `other`: `Some(None)` — none, both
/// move; `Some(Some(m))` — `m` stays; `None` — both markers are fixed, nothing moves. Values
/// that are not one of the markers are ignored.
pub fn pan_anchor(
    time: (usize, usize),
    own: Option<usize>,
    other: Option<usize>,
) -> Option<Option<usize>> {
    let is_marker = |m: &usize| *m == time.0 || *m == time.1;
    match (own.filter(is_marker), other.filter(is_marker)) {
        (Some(a), Some(b)) if a != b && time.0 != time.1 => None,
        (Some(a), _) => Some(Some(a)),
        (None, b) => Some(b),
    }
}

/// U-13 for a continuous axis (the Spectrum's Fl/Fu, Hz): the pair `pair` after the view
/// panned by `d` (positive: towards higher values), so it keeps its screen place. Both
/// markers move by the same amount (the width is kept exactly) and the pair stops at the ends
/// of `(lo, hi)` keeping its width; a pair partly outside the range is not pulled further
/// out. Zooming never calls this.
pub fn follow_pan_f64(pair: (f64, f64), d: f64, (lo, hi): (f64, f64)) -> (f64, f64) {
    let (a, b) = (pair.0.min(pair.1), pair.0.max(pair.1));
    if !d.is_finite() || !(lo.is_finite() && hi.is_finite()) {
        return (a, b);
    }
    let d = d.min((hi - b).max(0.0)).max((lo - a).min(0.0));
    (a + d, b + d)
}

/// The pan between two frames of a plot whose view `prev` became `cur` inside the axis range
/// `full` (U-13): `Some(Δ)` when the view only moved (same span, `Δ` = shift of its start),
/// `None` when the span changed (a zoom, the full view) or nothing moved. Both views are
/// first moved inside `full` (span kept, as `plot_util::clamp_range`), so a drag-pan that
/// goes past an end for a frame (egui_plot) and snaps back moves nothing in total.
pub fn view_pan(prev: (f64, f64), cur: (f64, f64), full: (f64, f64)) -> Option<f64> {
    let (fa, fb) = (full.0.min(full.1), full.0.max(full.1));
    let width = fb - fa;
    if !(width > 0.0 && width.is_finite()) {
        return None;
    }
    let inside = |(lo, hi): (f64, f64)| -> Option<(f64, f64)> {
        if !(lo.is_finite() && hi.is_finite()) {
            return None;
        }
        let span = (hi - lo).abs().min(width);
        let lo = lo.min(hi).clamp(fa, (fb - span).max(fa));
        Some((lo, lo + span))
    };
    let (p, c) = (inside(prev)?, inside(cur)?);
    let eps = width * 1e-9;
    let d = c.0 - p.0;
    ((c.1 - c.0 - (p.1 - p.0)).abs() <= eps && d.abs() > eps && d.is_finite()).then_some(d)
}

/// Sum of the moves of both markers from `old` to `new` (samples, either order).
pub fn moved_by(old: (usize, usize), new: (usize, usize)) -> i64 {
    (new.0 as i64 + new.1 as i64) - (old.0 as i64 + old.1 as i64)
}

/// [`moved_by`] of [`follow_pan`] when nothing stops at an end: `2·d` for the pair, `d` with
/// a fixed marker.
pub fn expected_move(time: (usize, usize), d: i64, fixed: Option<usize>) -> i64 {
    if fixed.is_some_and(|f| f == time.0 || f == time.1) {
        d
    } else {
        2 * d
    }
}

/// U-13: freeing the fixed marker at sample `at`, fixed at `frac` of the plot width. When
/// `at` lies outside the visible samples `view` it returns to that place on the screen (the
/// sample there, inside `[0, len]`); `None`: it is on screen and stays.
pub fn unfix_target(at: usize, frac: f64, view: (f64, f64), len: usize) -> Option<usize> {
    let (v0, v1) = view;
    let t = at as f64;
    if !(v0.is_finite() && v1.is_finite() && frac.is_finite()) || (t >= v0 && t <= v1) {
        return None;
    }
    Some(
        (v0 + frac.clamp(0.0, 1.0) * (v1 - v0))
            .round()
            .clamp(0.0, len as f64) as usize,
    )
}

/// Selection while the pointer is at sample `s` / frequency `f`.
// The app passes the screen motion (`update_moved`); the tests use the plain form.
#[cfg(test)]
pub fn update(drag: Drag, sel: Selection, s: usize, f: f64) -> Selection {
    update_moved(drag, sel, s, f, None)
}

/// [`update`] with the pointer's motion since the press in screen points `(dx, dy)`, measured
/// before the position is clamped to the signal: dragging into the empty area past a short
/// signal still counts as motion. Only [`Drag::Rect`] uses it (instead of its scale).
pub fn update_moved(
    drag: Drag,
    sel: Selection,
    s: usize,
    f: f64,
    moved: Option<(f32, f32)>,
) -> Selection {
    match drag {
        Drag::V(fixed) => sel.with_time(fixed, s),
        Drag::H(fixed) => sel.with_freq(fixed, f),
        Drag::Rect {
            s0,
            f0,
            orig,
            scale,
        } => {
            let mut r = sel;
            r.time = orig.time;
            r.freq = orig.freq;
            let (ds, df) = (s.abs_diff(s0) as f64, (f - f0).abs());
            let motion = match (moved, scale) {
                (Some((dx, dy)), _) => Some((f64::from(dx.abs()), f64::from(dy.abs()))),
                (None, Some((ps, pf))) => Some((ds * ps, df * pf)),
                (None, None) => None,
            };
            let (set_t, set_f) = match motion {
                None => (ds > 0.0, df > 0.0),
                Some((dx, dy)) => {
                    let min = f64::from(MIN_RECT_PX);
                    (dx > min, dy > min)
                }
            };
            if set_t {
                r = r.with_time(s0, s);
            }
            if set_f {
                r = r.with_freq(f0, f);
            }
            r
        }
        Drag::MoveV { orig, at, len } => {
            let d = s as f64 - at as f64;
            let (a, b) = shift_pair((orig.0 as f64, orig.1 as f64), d, (0.0, len as f64));
            sel.with_time(a.round() as usize, b.round() as usize)
        }
        Drag::MoveH { orig, at, full } => {
            let (a, b) = shift_pair(orig, f - at, full);
            sel.with_freq(a, b)
        }
        Drag::Pan | Drag::Thumb(_) => sel,
    }
}

/// Double-click in a window's plot (M-1, U-2 — in every window with markers): this window's
/// markers off (remembered in `stash`), or, when it has none, the stashed ones back on.
pub fn toggle(sel: &mut Selection, stash: &mut Option<Selection>) {
    if sel.time.is_some() || sel.freq.is_some() {
        *stash = Some(*sel);
        *sel = Selection::default();
    } else if let Some(s) = stash.take() {
        *sel = s;
    }
}

/// [`toggle`] for a pair of markers of one axis (Spectrum Fl/Fu).
pub fn toggle_pair<T: Copy>(pair: &mut Option<T>, stash: &mut Option<T>) {
    if pair.is_some() {
        *stash = pair.take();
    } else if let Some(p) = stash.take() {
        *pair = Some(p);
    }
}

/// One-line help of the markers and the mouse (Help ▸ Markers and mouse).
pub const HINT: &str = "Drag: V×H rectangle (horizontal drag: V, vertical: H) · Shift-drag / \
                        right-drag: H markers · a marker moves only by its triangle (▼ top, \
                        ▶ left) or on a scale: on a triangle moves it, between the markers \
                        moves both, elsewhere a new pair (also the plot's top / left / right \
                        edge) · right-click a V marker: fix / free it (red) · scrolling keeps \
                        the markers on screen (Options) · double-click in a plot: this \
                        window's markers off / on · double-click on a scale: full view";

#[cfg(test)]
mod tests {
    use super::*;

    fn sel() -> Selection {
        Selection::default()
            .with_time(1000, 2000)
            .with_freq(100.0, 300.0)
    }

    const POS: LinePos = LinePos {
        v: Some((100.0, 200.0)),
        h: Some((400.0, 300.0)),
    };

    #[test]
    fn hit_nearest_line() {
        assert_eq!(hit_test(&POS, 103.0, 10.0, PICK_PX), Some(Line::VStart));
        assert_eq!(hit_test(&POS, 196.0, 10.0, PICK_PX), Some(Line::VEnd));
        assert_eq!(hit_test(&POS, 150.0, 402.0, PICK_PX), Some(Line::HLo));
        assert_eq!(hit_test(&POS, 150.0, 305.0, PICK_PX), Some(Line::HHi));
        assert_eq!(hit_test(&POS, 150.0, 350.0, PICK_PX), None);
        // Near a crossing the closer line wins.
        assert_eq!(hit_test(&POS, 101.0, 304.0, PICK_PX), Some(Line::VStart));
        assert_eq!(hit_test(&POS, 104.0, 301.0, PICK_PX), Some(Line::HHi));
        assert_eq!(hit_test(&LinePos::default(), 100.0, 300.0, PICK_PX), None);
        assert!(Line::VEnd.is_v() && !Line::HLo.is_v());
    }

    #[test]
    fn each_line_moves_alone() {
        let s = sel();
        let m = Mods::default();
        // Left V line: the right one stays.
        let d = begin(
            &s,
            Zone::Plot,
            Some(Line::VStart),
            Button::Primary,
            m,
            1000,
            0.0,
        );
        let r = update(d, s, 500, 0.0);
        assert_eq!(r.time, Some((500, 2000)));
        assert_eq!(r.freq, s.freq);
        // Dragging past the other line swaps the order but keeps the fixed one.
        assert_eq!(update(d, s, 2500, 0.0).time, Some((2000, 2500)));
        let d = begin(
            &s,
            Zone::Plot,
            Some(Line::VEnd),
            Button::Primary,
            m,
            2000,
            0.0,
        );
        assert_eq!(update(d, s, 1800, 0.0).time, Some((1000, 1800)));
        let d = begin(
            &s,
            Zone::Plot,
            Some(Line::HLo),
            Button::Primary,
            m,
            0,
            100.0,
        );
        let r = update(d, s, 0, 150.0);
        assert_eq!(r.freq, Some((150.0, 300.0)));
        assert_eq!(r.time, s.time);
        let d = begin(
            &s,
            Zone::Plot,
            Some(Line::HHi),
            Button::Secondary,
            m,
            0,
            300.0,
        );
        assert_eq!(update(d, s, 0, 250.0).freq, Some((100.0, 250.0)));
    }

    #[test]
    fn new_selections() {
        let s = Selection::default();
        let m = Mods::default();
        // Plain drag: rectangle; an axis without motion keeps its markers.
        let d = begin(&s, Zone::Plot, None, Button::Primary, m, 10, 50.0);
        assert!(matches!(d, Drag::Rect { s0: 10, .. }));
        let r = update(d, s, 40, 50.0);
        assert_eq!((r.time, r.freq), (Some((10, 40)), None));
        let r = update(d, s, 40, 99.0);
        assert_eq!((r.time, r.freq), (Some((10, 40)), Some((50.0, 99.0))));
        // Shift-drag and right-drag: H pair.
        let shift = Mods { shift: true, ..m };
        assert_eq!(
            begin(&s, Zone::Plot, None, Button::Primary, shift, 10, 50.0),
            Drag::H(50.0)
        );
        let d = begin(&s, Zone::Plot, None, Button::Secondary, m, 10, 50.0);
        let r = update(d, s, 40, 20.0);
        assert_eq!((r.time, r.freq), (None, Some((20.0, 50.0))));
        // Cmd-drag: rectangle.
        let cmd = Mods { command: true, ..m };
        let d = begin(&s, Zone::Plot, None, Button::Primary, cmd, 10, 50.0);
        let r = update(d, s, 5, 70.0);
        assert_eq!((r.time, r.freq), (Some((5, 10)), Some((50.0, 70.0))));
        // Middle: pan, never changes the selection.
        let d = begin(
            &sel(),
            Zone::Plot,
            Some(Line::VStart),
            Button::Middle,
            m,
            0,
            0.0,
        );
        assert_eq!(d, Drag::Pan);
        assert_eq!(update(d, sel(), 5, 5.0), sel());
        // Axes.
        assert_eq!(
            begin(&s, Zone::FreqAxis, None, Button::Primary, m, 3, 7.0),
            Drag::H(7.0)
        );
        assert_eq!(
            begin(&s, Zone::TimeAxis, None, Button::Primary, m, 3, 7.0),
            Drag::V(3)
        );
        // A horizontal drag is a new V pair that keeps the existing H markers.
        let d = begin(&sel(), Zone::Plot, None, Button::Primary, m, 5000, 0.0);
        let r = update(d, sel(), 6000, 0.0);
        assert_eq!((r.time, r.freq), (Some((5000, 6000)), sel().freq));
    }

    /// U-2 / M-1: a double-click turns this window's markers off, the next one back on.
    #[test]
    fn double_click_toggles() {
        let mut s = sel();
        let mut stash = None;
        toggle(&mut s, &mut stash);
        assert_eq!(s, Selection::default());
        toggle(&mut s, &mut stash);
        assert_eq!(s, sel());
        assert!(stash.is_none());
        // Nothing to restore: stays empty.
        let mut e = Selection::default();
        toggle(&mut e, &mut stash);
        assert_eq!(e, Selection::default());
        // Fl/Fu pair of the Spectrum.
        let (mut p, mut st) = (Some((1.0, 2.0)), None);
        toggle_pair(&mut p, &mut st);
        assert_eq!((p, st), (None, Some((1.0, 2.0))));
        toggle_pair(&mut p, &mut st);
        assert_eq!((p, st), (Some((1.0, 2.0)), None));
        toggle_pair(&mut p, &mut st);
        p = Some((5.0, 6.0));
        toggle_pair(&mut p, &mut st);
        assert_eq!(st, Some((5.0, 6.0)));
    }

    /// U-5: a press on a scale between the markers, on one of them, or elsewhere.
    #[test]
    fn scale_hit_testing() {
        let pair = Some((100.0, 200.0));
        assert_eq!(scale_hit(pair, 150.0, PICK_PX), ScaleHit::Between);
        assert_eq!(scale_hit(pair, 103.0, PICK_PX), ScaleHit::First);
        assert_eq!(scale_hit(pair, 96.0, PICK_PX), ScaleHit::First);
        assert_eq!(scale_hit(pair, 204.0, PICK_PX), ScaleHit::Second);
        assert_eq!(scale_hit(pair, 50.0, PICK_PX), ScaleHit::Outside);
        assert_eq!(scale_hit(pair, 260.0, PICK_PX), ScaleHit::Outside);
        // Screen order reversed (H markers: the lower frequency is lower on screen).
        assert_eq!(
            scale_hit(Some((400.0, 300.0)), 350.0, PICK_PX),
            ScaleHit::Between
        );
        assert_eq!(
            scale_hit(Some((400.0, 300.0)), 398.0, PICK_PX),
            ScaleHit::First
        );
        // Markers closer than the pick distance: the nearer one, never "between".
        assert_eq!(
            scale_hit(Some((100.0, 104.0)), 103.0, PICK_PX),
            ScaleHit::Second
        );
        assert_eq!(scale_hit(None, 100.0, PICK_PX), ScaleHit::Outside);
        assert_eq!(scale_hit(pair, f32::NAN, PICK_PX), ScaleHit::Outside);
    }

    /// U-5 on the time scale: between moves both (inside the signal), on a marker moves it,
    /// elsewhere starts a new pair.
    #[test]
    fn time_scale_drags() {
        let s = sel(); // V 1000..2000, H 100..300
        let full = (0.0, 4000.0);
        let d = begin_scale(
            &s,
            Zone::TimeAxis,
            ScaleHit::Between,
            1500,
            0.0,
            10_000,
            full,
        );
        assert_eq!(
            d,
            Drag::MoveV {
                orig: (1000, 2000),
                at: 1500,
                len: 10_000
            }
        );
        let r = update(d, s, 1800, 0.0);
        assert_eq!((r.time, r.freq), (Some((1300, 2300)), s.freq));
        // Kept inside the signal with its width.
        assert_eq!(update(d, s, 0, 0.0).time, Some((0, 1000)));
        assert_eq!(update(d, s, 10_000, 0.0).time, Some((9000, 10_000)));
        // On a marker: only that one.
        let d = begin_scale(&s, Zone::TimeAxis, ScaleHit::First, 1000, 0.0, 10_000, full);
        assert_eq!(update(d, s, 700, 0.0).time, Some((700, 2000)));
        let d = begin_scale(
            &s,
            Zone::TimeAxis,
            ScaleHit::Second,
            2000,
            0.0,
            10_000,
            full,
        );
        assert_eq!(update(d, s, 2600, 0.0).time, Some((1000, 2600)));
        // Elsewhere: a new pair.
        let d = begin_scale(
            &s,
            Zone::TimeAxis,
            ScaleHit::Outside,
            5000,
            0.0,
            10_000,
            full,
        );
        assert_eq!(update(d, s, 6000, 0.0).time, Some((5000, 6000)));
        // Without V markers "between" cannot happen: a new pair.
        let e = Selection::default();
        let d = begin_scale(&e, Zone::TimeAxis, ScaleHit::Between, 10, 0.0, 100, full);
        assert_eq!(d, Drag::V(10));
    }

    /// U-5 on the frequency scale (H markers), kept inside the band.
    #[test]
    fn freq_scale_drags() {
        let s = sel();
        let full = (0.0, 4000.0);
        let d = begin_scale(&s, Zone::FreqAxis, ScaleHit::Between, 0, 200.0, 100, full);
        let r = update(d, s, 0, 250.0);
        assert_eq!((r.time, r.freq), (s.time, Some((150.0, 350.0))));
        assert_eq!(update(d, s, 0, -900.0).freq, Some((0.0, 200.0)));
        assert_eq!(update(d, s, 0, 9000.0).freq, Some((3800.0, 4000.0)));
        let d = begin_scale(&s, Zone::FreqAxis, ScaleHit::Second, 0, 300.0, 100, full);
        assert_eq!(update(d, s, 0, 280.0).freq, Some((100.0, 280.0)));
        let d = begin_scale(&s, Zone::FreqAxis, ScaleHit::First, 0, 100.0, 100, full);
        assert_eq!(update(d, s, 0, 120.0).freq, Some((120.0, 300.0)));
        let d = begin_scale(&s, Zone::FreqAxis, ScaleHit::Outside, 0, 1000.0, 100, full);
        assert_eq!(update(d, s, 0, 1200.0).freq, Some((1000.0, 1200.0)));
        assert_eq!(shift_pair((1.0, 3.0), f64::NAN, full), (1.0, 3.0));
        // Wider than the range: moved to its start.
        assert_eq!(shift_pair((0.0, 10.0), 5.0, (2.0, 6.0)), (2.0, 12.0));
    }

    /// User request: one left-drag sets the V and the H markers to the dragged rectangle; an
    /// axis moved less than the minimum extent keeps its markers (a click without a drag
    /// never makes a zero-size selection, a flat drag sets only V); moving back
    /// inside the minimum restores the markers of the press.
    #[test]
    fn drag_sets_the_rectangle() {
        let old = sel();
        let m = Mods::default();
        // 25 samples / 5 Hz per point: MIN_RECT_PX = 75 samples / 15 Hz.
        let d =
            begin(&old, Zone::Plot, None, Button::Primary, m, 3000, 1000.0).with_scale(0.04, 0.2);
        let r = update(d, old, 4000, 1500.0);
        assert_eq!(
            (r.time, r.freq),
            (Some((3000, 4000)), Some((1000.0, 1500.0)))
        );
        // Any direction.
        let r = update(d, old, 2000, 800.0);
        assert_eq!(
            (r.time, r.freq),
            (Some((2000, 3000)), Some((800.0, 1000.0)))
        );
        // Mostly horizontal: only V; the H markers of the press stay.
        let r = update(d, r, 4000, 1010.0);
        assert_eq!((r.time, r.freq), (Some((3000, 4000)), old.freq));
        // Mostly vertical: only H.
        let r = update(d, old, 3050, 400.0);
        assert_eq!((r.time, r.freq), (old.time, Some((400.0, 1000.0))));
        // A narrow band over a long time (200 pt across, 6 pt up) sets both pairs.
        let r2 = update(d, old, 8000, 1030.0);
        assert_eq!(
            (r2.time, r2.freq),
            (Some((3000, 8000)), Some((1000.0, 1030.0)))
        );
        // A small rectangle (5 × 5 pt) sets both pairs too.
        let r2 = update(d, old, 3125, 1025.0);
        assert_eq!(
            (r2.time, r2.freq),
            (Some((3000, 3125)), Some((1000.0, 1025.0)))
        );
        // Less than 3 points: not set.
        let r2 = update(d, old, 3050, 1500.0);
        assert_eq!(r2.time, old.time);
        // Back at the press point: the selection of the press.
        assert_eq!(update(d, r, 3000, 1000.0), old);
        // Without markers: a click-sized move creates nothing.
        let e = Selection::default();
        let d = begin(&e, Zone::Plot, None, Button::Primary, m, 10, 10.0).with_scale(1.0, 1.0);
        assert_eq!(update(d, e, 12, 10.5), e);
        // Grabbing a line still moves only that line; other drags ignore the extent.
        let d = begin(
            &old,
            Zone::Plot,
            Some(Line::VEnd),
            Button::Primary,
            m,
            2000,
            0.0,
        )
        .with_scale(0.04, 0.2);
        assert_eq!(d, Drag::V(1000));
    }

    /// U-13: a pan moves both markers by the same number of samples (dT kept), stopping at the
    /// record's ends with dT kept; a fixed marker keeps its sample and only the other moves.
    #[test]
    fn markers_follow_a_pan() {
        // Pan right by 500 samples: both move, dT kept.
        assert_eq!(follow_pan((1000, 2000), 500, None, 10_000), (1500, 2500));
        assert_eq!(follow_pan((1000, 2000), -700, None, 10_000), (300, 1300));
        // Stops at the ends keeping dT.
        assert_eq!(follow_pan((8000, 9000), 5000, None, 10_000), (9000, 10_000));
        assert_eq!(follow_pan((1000, 2000), -5000, None, 10_000), (0, 1000));
        assert_eq!(follow_pan((0, 1000), -10, None, 10_000), (0, 1000));
        // Either order in, sorted out.
        assert_eq!(follow_pan((2000, 1000), 10, None, 10_000), (1010, 2010));
        // A fixed marker keeps its time; the other rides (and may cross it).
        assert_eq!(
            follow_pan((1000, 2000), 500, Some(1000), 10_000),
            (1000, 2500)
        );
        assert_eq!(
            follow_pan((1000, 2000), 500, Some(2000), 10_000),
            (1500, 2000)
        );
        let r = follow_pan((1000, 2000), -1500, Some(2000), 10_000);
        assert_eq!(r, (0, 2000), "clamped alone at the start");
        let r = follow_pan((1000, 2000), 1500, Some(2000), 10_000);
        assert_eq!(
            (r.0.min(r.1), r.0.max(r.1)),
            (2000, 2500),
            "crossed the fixed one"
        );
        // A stale fixed value is ignored.
        assert_eq!(follow_pan((1000, 2000), 5, Some(7), 10_000), (1005, 2005));
        // Moves and the expected move (clamp detection).
        assert_eq!(expected_move((1000, 2000), 5, None), 10);
        assert_eq!(expected_move((1000, 2000), 5, Some(2000)), 5);
        assert_eq!(moved_by((1000, 2000), (1005, 2005)), 10);
        assert_eq!(moved_by((8000, 9000), (9000, 10_000)), 2000);
    }

    /// U-13: the anchor of a pan from this window's and the other window's fixed markers.
    #[test]
    fn pan_anchor_of_both_windows() {
        let t = (1000, 2000);
        assert_eq!(pan_anchor(t, None, None), Some(None));
        assert_eq!(pan_anchor(t, Some(1000), None), Some(Some(1000)));
        assert_eq!(pan_anchor(t, None, Some(2000)), Some(Some(2000)));
        assert_eq!(pan_anchor(t, Some(1000), Some(1000)), Some(Some(1000)));
        // Both fixed: nothing moves.
        assert_eq!(pan_anchor(t, Some(1000), Some(2000)), None);
        // Stale values are ignored.
        assert_eq!(pan_anchor(t, Some(7), Some(2000)), Some(Some(2000)));
        assert_eq!(pan_anchor(t, Some(7), Some(8)), Some(None));
    }

    /// U-13: a freed fixed marker off screen returns to its screen place; on screen it stays.
    #[test]
    fn unfix_returns_off_screen_markers() {
        // View 5000..6000 samples; fixed at 25 % of the width, now at 1200 (off screen).
        assert_eq!(
            unfix_target(1200, 0.25, (5000.0, 6000.0), 10_000),
            Some(5250)
        );
        assert_eq!(
            unfix_target(7000, 0.5, (5000.0, 6000.0), 10_000),
            Some(5500)
        );
        // On screen: stays.
        assert_eq!(unfix_target(5600, 0.25, (5000.0, 6000.0), 10_000), None);
        // Unknown place (session restore): stays.
        assert_eq!(unfix_target(1200, f64::NAN, (5000.0, 6000.0), 10_000), None);
        // Past the end of the record: inside it.
        assert_eq!(
            unfix_target(10, 1.0, (9500.0, 10_500.0), 10_000),
            Some(10_000)
        );
    }

    /// Motion in screen points counts, not the clamped signal position: past the end of a
    /// short signal the sample stays at the end, but a 40-point drag still sets V.
    #[test]
    fn motion_is_measured_before_clamping() {
        let e = Selection::default();
        let m = Mods::default();
        let d = begin(&e, Zone::Plot, None, Button::Primary, m, 990, 100.0).with_scale(0.04, 0.2);
        // Clamped at sample 1000 (10 samples = 0.4 pt by the scale), but 40 pt on screen.
        let r = update_moved(d, e, 1000, 100.0, Some((40.0, 0.0)));
        assert_eq!((r.time, r.freq), (Some((990, 1000)), None));
        // Without the screen motion the scale says 0.4 pt: nothing.
        assert_eq!(update(d, e, 1000, 100.0), e);
        // Small screen motion: nothing, whatever the values.
        assert_eq!(update_moved(d, e, 1000, 500.0, Some((2.0, 2.5))), e);
    }

    /// U-13, Spectrum: the Fl/Fu pair follows a pan by the same Δf (dF kept), stops at the
    /// ends of the spectrum keeping dF, and a pair partly outside is not pulled further out.
    #[test]
    fn follow_pan_f64_keeps_width_and_stops_at_ends() {
        let full = (0.0, 4000.0);
        assert_eq!(
            follow_pan_f64((1000.0, 1500.0), 250.0, full),
            (1250.0, 1750.0)
        );
        assert_eq!(
            follow_pan_f64((1500.0, 1000.0), -250.0, full),
            (750.0, 1250.0)
        );
        // Clamped at the ends, width kept.
        assert_eq!(
            follow_pan_f64((3000.0, 3800.0), 500.0, full),
            (3200.0, 4000.0)
        );
        assert_eq!(follow_pan_f64((100.0, 600.0), -500.0, full), (0.0, 500.0));
        // Already at an end: stays.
        assert_eq!(follow_pan_f64((0.0, 500.0), -10.0, full), (0.0, 500.0));
        // Partly outside: not pulled further out, but may move inwards.
        assert_eq!(
            follow_pan_f64((3900.0, 4100.0), 50.0, full),
            (3900.0, 4100.0)
        );
        assert_eq!(
            follow_pan_f64((3900.0, 4100.0), -50.0, full),
            (3850.0, 4050.0)
        );
        // Non-finite input: unchanged (ordered).
        assert_eq!(follow_pan_f64((2.0, 1.0), f64::NAN, full), (1.0, 2.0));
    }

    /// U-13, Spectrum: only a view that moved with the same span is a pan; a zoom, the full
    /// view or a frame past an end (snapping back) is not.
    #[test]
    fn view_pan_tells_pans_from_zooms() {
        let full = (0.0, 4000.0);
        assert_eq!(
            view_pan((1000.0, 2000.0), (1100.0, 2100.0), full),
            Some(100.0)
        );
        assert_eq!(
            view_pan((1000.0, 2000.0), (900.0, 1900.0), full),
            Some(-100.0)
        );
        assert_eq!(view_pan((1000.0, 2000.0), (1000.0, 2000.0), full), None);
        assert_eq!(
            view_pan((1000.0, 2000.0), (1100.0, 1900.0), full),
            None,
            "zoom"
        );
        assert_eq!(view_pan((1000.0, 2000.0), full, full), None, "full view");
        // Past the end (egui_plot drag-pan for one frame): only the part inside counts.
        assert_eq!(
            view_pan((2900.0, 3900.0), (3200.0, 4200.0), full),
            Some(100.0)
        );
        assert_eq!(view_pan((3000.0, 4000.0), (3200.0, 4200.0), full), None);
        assert_eq!(view_pan((3200.0, 4200.0), (3000.0, 4000.0), full), None);
        // No range yet.
        assert_eq!(view_pan((0.0, 0.0), (1.0, 2.0), (0.0, 0.0)), None);
    }
}
