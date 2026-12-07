//! V/H marker interaction (M-1): hit-testing of the four marker lines and the drag state
//! machine of the sonogram windows. Pure logic, no UI types — the sonogram widget maps the
//! pointer to plot coordinates and calls these functions.
//!
//! Mouse scheme (shown in the hint line under every sonogram):
//! * drag a marker line (within [`PICK_PX`] px, resize cursor on hover) → moves only that line;
//! * left-drag in an empty area → the dragged time × frequency rectangle sets the V and the H
//!   markers in one motion; an axis is set when the pointer moved more than [`MIN_RECT_PX`]
//!   along it, else it keeps its markers (a flat drag sets only V, a thin vertical one only
//!   H, a click nothing). Small or narrow rectangles (e.g. a narrow band over a long time)
//!   set both pairs;
//! * Shift + left-drag, or right-drag → new H pair (frequency);
//! * Cmd/Ctrl + left-drag → the same rectangle;
//! * drag on a scale (U-5; time scale → V markers, frequency scale → H markers): between the
//!   two markers → moves both ([`Drag::MoveV`] / [`Drag::MoveH`], kept inside the signal), on
//!   a marker → moves only that one, elsewhere → a new pair ([`scale_hit`], [`begin_scale`]);
//! * middle-drag, wheel / two-finger scroll → pan time (the wheel rules of every plot:
//!   [`crate::plot_util`], U-10);
//! * double-click in the plot → the markers of **every** window off (U-2; a double-click when
//!   no window has markers brings back the ones it cleared); double-click on a scale → full
//!   view;
//! * right click (no drag) → context menu.

use sa_core::Selection;

/// Pick distance of a marker line in points.
pub const PICK_PX: f32 = 5.0;
/// A rectangle drag sets the markers of an axis only when the pointer moved more than this
/// (points) along it — just above hand jitter, so small selections still work.
pub const MIN_RECT_PX: f32 = 3.0;

/// One of the four marker lines.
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

/// Double-click in a plot (U-2): `cur` holds the markers of every window that can have
/// markers (`key` names the window). If any window has markers, all are cleared and the ones
/// that had markers go to `stash`; if none has, the stashed markers come back to the windows
/// that still exist (a second double-click undoes the first, as SA's M-1 toggle did for one
/// window). Returns the new markers of the windows that change.
pub fn clear_or_restore<K: PartialEq + Clone>(
    cur: &[(K, Selection)],
    stash: &mut Vec<(K, Selection)>,
) -> Vec<(K, Selection)> {
    let has = |s: &Selection| s.time.is_some() || s.freq.is_some();
    if cur.iter().any(|(_, s)| has(s)) {
        *stash = cur.iter().filter(|(_, s)| has(s)).cloned().collect();
        cur.iter()
            .filter(|(_, s)| has(s))
            .map(|(k, _)| (k.clone(), Selection::default()))
            .collect()
    } else {
        std::mem::take(stash)
            .into_iter()
            .filter(|(k, _)| cur.iter().any(|(c, _)| c == k))
            .collect()
    }
}

/// One-line help of the markers and the mouse (Help ▸ Markers and mouse).
pub const HINT: &str = "Drag: V×H rectangle (horizontal drag: V, vertical: H) · Shift-drag / \
                        right-drag: H markers · drag a line to move it · drag on a scale: \
                        between the markers moves both, on a marker moves it, elsewhere a new \
                        pair · double-click in a plot: markers of every window off (again: \
                        back on) · double-click on a scale: full view";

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

    /// U-2: one double-click clears the markers of every window; the next one (nothing has
    /// markers) brings them back to the windows that still exist.
    #[test]
    fn double_click_clears_every_window() {
        let h = Selection::default().with_freq(10.0, 20.0);
        let mut stash = Vec::new();
        let cur = vec![(1, sel()), (2, Selection::default()), (3, h)];
        let out = clear_or_restore(&cur, &mut stash);
        assert_eq!(
            out,
            vec![(1, Selection::default()), (3, Selection::default())]
        );
        assert_eq!(stash, vec![(1, sel()), (3, h)]);
        // Window 3 closed meanwhile: only window 1 gets its markers back.
        let cur = vec![(1, Selection::default()), (2, Selection::default())];
        assert_eq!(clear_or_restore(&cur, &mut stash), vec![(1, sel())]);
        assert!(stash.is_empty());
        // Nothing to restore: nothing changes.
        assert!(clear_or_restore(&cur, &mut stash).is_empty());
        // New markers after a clear: the next double-click clears them (and stashes them).
        let mut stash = vec![(1, sel())];
        let cur = vec![(1, Selection::default()), (2, h)];
        assert_eq!(
            clear_or_restore(&cur, &mut stash),
            vec![(2, Selection::default())]
        );
        assert_eq!(stash, vec![(2, h)]);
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
}
