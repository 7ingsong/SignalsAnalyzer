//! Marker and cursor triangles (U-34): the ▼ / ▶ handles of the V and H markers in the
//! sonogram, the WF windows (also the phase-detector and ACF H markers, U-25 / U-27), VMW
//! and the FSK demodulator, and the red edge mark of a fixed V marker off screen (U-13).
//!
//! Every triangle is drawn here, in one of two styles chosen by Options ▸ Cursor marks
//! ([`MarkSize`], remembered):
//! - **Normal** (the default): the small plain triangles SA has (and this program had before
//!   0.10.0), with no outline;
//! - **Large**: twice that size, with an outline [`OUTLINE_PX`] points wide in the
//!   complementary colour of the fill ([`outline_color`]), so that it stays visible over
//!   every sonogram / VMW palette.
//!
//! The hit tests of the windows use the same geometry ([`TriSize::outer_half`],
//! [`TriSize::band`]): the area that grabs a triangle is the whole drawn triangle, outline
//! included, and never less than the window's grab band / pick distance from before U-34
//! ([`TriSize::with_min_band`], `markers::PICK_PX`), so in Normal the hit areas are those of
//! before U-34.
//!
//! The style in use is per UI thread ([`set_mark_size`], [`mark_size`]): the app sets it at
//! start and from the Options menu; the views read it while they draw and hit-test (all on
//! the UI thread). Per thread, so that a test that switches to Large leaves the other tests
//! (each on its own thread) at the default.

use std::cell::Cell;

use eframe::egui::{Color32, Painter, Pos2, Rect, Shape, Stroke, Vec2, vec2};
use serde::{Deserialize, Serialize};

/// Factor of the Large triangle sizes relative to the Normal ones (before U-34).
pub const SCALE: f32 = 2.0;

/// Width of the outline around a Large triangle (points).
pub const OUTLINE_PX: f32 = 2.0;

/// The lowest WCAG contrast ratio an outline colour must have against the fill and the
/// background ([`outline_color`]).
pub const MIN_CONTRAST: f32 = 1.5;

/// Options ▸ Cursor marks (U-34): the size and style of the marker triangles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MarkSize {
    /// Twice as large, with a complementary outline (GitHub #32).
    Large,
    /// The small plain triangles of SA (the default; also any unknown name in the settings,
    /// hence the last variant).
    #[default]
    #[serde(other)]
    Normal,
}

impl MarkSize {
    /// Every choice in menu order with its label.
    pub const ALL: [(MarkSize, &'static str); 2] =
        [(MarkSize::Normal, "Normal"), (MarkSize::Large, "Large")];

    /// The V / H marker triangles of the sonogram and VMW, the WF window's zero-line mark and
    /// its row markers: 5 × 8 (Normal), 10 × 16 outlined (Large).
    pub const fn marker(self) -> TriSize {
        match self {
            MarkSize::Normal => TriSize::plain(5.0, 8.0),
            MarkSize::Large => TriSize::large(5.0, 8.0),
        }
    }

    /// The ▼ of the WF window's V markers: 6 × 9 (Normal), 12 × 18 outlined (Large).
    pub const fn wf_marker(self) -> TriSize {
        match self {
            MarkSize::Normal => TriSize::plain(6.0, 9.0),
            MarkSize::Large => TriSize::large(6.0, 9.0),
        }
    }

    /// The ▶ of the WF window's H markers (histogram panel, U-25 / U-27 / U-28) and of the
    /// FSK demodulator's level lines: 6 × 10 (Normal), 12 × 20 outlined (Large).
    pub const fn level(self) -> TriSize {
        match self {
            MarkSize::Normal => TriSize::plain(6.0, 10.0),
            MarkSize::Large => TriSize::large(6.0, 10.0),
        }
    }

    /// The red edge mark of a fixed V marker off screen (U-13): 6 × 8 plain (Normal); 6 × 10
    /// with an outline on all three sides (Large), so that the outlined mark (≈ 19.1 points
    /// high, [`TriSize::closed_bounds`]) fits inside the bands of the Large ▼ triangles
    /// (sonogram 20, WF 22 points) and is grabbed over its whole height.
    pub const fn edge_mark(self) -> TriSize {
        match self {
            MarkSize::Normal => TriSize::plain(6.0, 8.0),
            MarkSize::Large => TriSize {
                half: 6.0,
                depth: 10.0,
                outline: OUTLINE_PX,
                min_band: 0.0,
            },
        }
    }
}

thread_local! {
    static MARK_SIZE: Cell<MarkSize> = const { Cell::new(MarkSize::Normal) };
}

/// Set the style of the marker triangles on this (the UI) thread (Options ▸ Cursor marks).
pub fn set_mark_size(size: MarkSize) {
    MARK_SIZE.with(|c| c.set(size));
}

/// The style of the marker triangles in use on this thread (Normal unless set).
pub fn mark_size() -> MarkSize {
    MARK_SIZE.with(Cell::get)
}

/// [`MarkSize::marker`] of the style in use.
pub fn marker() -> TriSize {
    mark_size().marker()
}

/// [`MarkSize::wf_marker`] of the style in use.
pub fn wf_marker() -> TriSize {
    mark_size().wf_marker()
}

/// [`MarkSize::level`] of the style in use.
pub fn level() -> TriSize {
    mark_size().level()
}

/// [`MarkSize::edge_mark`] of the style in use.
pub fn edge_mark() -> TriSize {
    mark_size().edge_mark()
}

/// Direction a triangle points to, from its base to its tip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriDir {
    /// ▼ (a V marker's handle at the top of a plot).
    Down,
    /// ▶ (an H marker's handle at the left edge of a plot).
    Right,
    /// ◀.
    Left,
}

impl TriDir {
    /// Unit vector from the base to the tip (screen coordinates, y down).
    pub fn axis(self) -> Vec2 {
        match self {
            TriDir::Down => vec2(0.0, 1.0),
            TriDir::Right => vec2(1.0, 0.0),
            TriDir::Left => vec2(-1.0, 0.0),
        }
    }
}

/// Size of an isosceles marker triangle: `half` the base width, `depth` from the base to the
/// tip (points, without the outline), the width of its `outline` (0: none), and the least
/// depth of the band where a press grabs it (`min_band`, a window's band from before U-34).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriSize {
    pub half: f32,
    pub depth: f32,
    pub outline: f32,
    pub min_band: f32,
}

impl TriSize {
    /// A plain `half` × `depth` triangle (no outline): the Normal style.
    pub const fn plain(half: f32, depth: f32) -> Self {
        TriSize {
            half,
            depth,
            outline: 0.0,
            min_band: 0.0,
        }
    }

    /// The Large style of a triangle that is `half` × `depth` in Normal: times [`SCALE`],
    /// with an [`OUTLINE_PX`] outline.
    pub const fn large(half: f32, depth: f32) -> Self {
        TriSize {
            half: half * SCALE,
            depth: depth * SCALE,
            outline: OUTLINE_PX,
            min_band: 0.0,
        }
    }

    /// This triangle with a grab band at least `band` points deep ([`Self::band`]).
    pub const fn with_min_band(self, band: f32) -> Self {
        TriSize {
            min_band: band,
            ..self
        }
    }

    fn side(self) -> f32 {
        self.half.hypot(self.depth)
    }

    /// Scale of the outlined triangle relative to the fill when the base lies on the plot's
    /// edge: each slanted side moves out by the outline, the base stays (the outlined
    /// triangle is similar to the fill, scaled about the base midpoint).
    fn open_k(self) -> f32 {
        1.0 + self.outline * self.side() / (self.half * self.depth).max(1e-6)
    }

    /// Half the base width of the drawn triangle, outline included: the horizontal (▼) or
    /// vertical (▶) pick distance of a triangle from its marker line.
    pub fn outer_half(self) -> f32 {
        self.half * self.open_k()
    }

    /// Distance from the base to the outlined tip.
    pub fn outer_depth(self) -> f32 {
        self.depth * self.open_k()
    }

    /// Depth of the band along the plot's edge where a press is on the triangle: the
    /// outlined depth, rounded up to a whole point, at least `min_band`.
    pub fn band(self) -> f32 {
        self.outer_depth().ceil().max(self.min_band)
    }

    /// Pick distance along the edge: with an outline (Large) [`Self::outer_half`], never
    /// below `markers::PICK_PX`; a plain (Normal) triangle picks within `markers::PICK_PX`,
    /// the line's pick of before U-34.
    pub fn pick(self) -> f32 {
        if self.outline > 0.0 {
            self.outer_half().max(crate::markers::PICK_PX)
        } else {
            crate::markers::PICK_PX
        }
    }

    /// The fill's corners: base midpoint `base` (on the plot's edge), pointing to `dir`; the
    /// two base corners first, the tip last, clockwise on the screen (egui's preferred
    /// winding for filled paths).
    pub fn points(self, base: Pos2, dir: TriDir) -> [Pos2; 3] {
        let a = dir.axis();
        let n = vec2(-a.y, a.x);
        [
            base + n * self.half,
            base - n * self.half,
            base + a * self.depth,
        ]
    }

    /// Corners of the outlined triangle with the base on the plot's edge (no outline along
    /// the base): the fill scaled about `base`.
    pub fn outer_points(self, base: Pos2, dir: TriDir) -> [Pos2; 3] {
        let k = self.open_k();
        self.points(base, dir).map(|p| base + (p - base) * k)
    }

    /// Bounding box of [`Self::closed_outer_points`].
    pub fn closed_bounds(self, base: Pos2, dir: TriDir) -> Rect {
        Rect::from_points(&self.closed_outer_points(base, dir))
    }

    /// Corners of the outlined triangle with an outline on all three sides (a triangle whose
    /// base lies inside the plot, as the fixed marker's edge mark): the fill scaled about
    /// its incentre by `(r + outline) / r`.
    pub fn closed_outer_points(self, base: Pos2, dir: TriDir) -> [Pos2; 3] {
        let r = self.half * self.depth / (self.half + self.side()).max(1e-6);
        let c = base + dir.axis() * r;
        let k = (r + self.outline) / r.max(1e-6);
        self.points(base, dir).map(|p| c + (p - c) * k)
    }
}

/// Whether `p` lies inside (or on) the triangle `t` (tests of the hit geometry).
#[cfg(test)]
pub fn contains(t: [Pos2; 3], p: Pos2) -> bool {
    let cross = |a: Pos2, b: Pos2| (b - a).x * (p - a).y - (b - a).y * (p - a).x;
    let d = [cross(t[0], t[1]), cross(t[1], t[2]), cross(t[2], t[0])];
    let eps = 1e-3;
    d.iter().all(|v| *v >= -eps) || d.iter().all(|v| *v <= eps)
}

/// Relative luminance of an sRGB colour (WCAG 2).
pub fn luminance(c: Color32) -> f32 {
    let lin = |v: u8| {
        let s = f32::from(v) / 255.0;
        if s <= 0.040_45 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b())
}

/// WCAG contrast ratio of two colours (1 … 21).
pub fn contrast(a: Color32, b: Color32) -> f32 {
    let (la, lb) = (luminance(a), luminance(b));
    (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
}

/// The complementary colour: the hue turned by 180° with the same lightness and saturation
/// (each channel `max + min − c`). A grey is its own complement.
pub fn complement(c: Color32) -> Color32 {
    let (r, g, b) = (u16::from(c.r()), u16::from(c.g()), u16::from(c.b()));
    let s = r.max(g).max(b) + r.min(g).min(b);
    Color32::from_rgb((s - r) as u8, (s - g) as u8, (s - b) as u8)
}

/// The RGB inverse (`255 − c` per channel).
pub fn invert(c: Color32) -> Color32 {
    Color32::from_rgb(255 - c.r(), 255 - c.g(), 255 - c.b())
}

/// Colour of a triangle's outline for the fill `fill` over the background `bg`: the
/// [`complement`] of the fill; when it does not reach [`MIN_CONTRAST`] against the fill or
/// the background (a grey, white or black fill is its own complement), the RGB [`invert`];
/// when that does not either, black or white, whichever contrasts more with the fill.
pub fn outline_color(fill: Color32, bg: Color32) -> Color32 {
    let ok = |c: Color32| contrast(c, fill) >= MIN_CONTRAST && contrast(c, bg) >= MIN_CONTRAST;
    let comp = complement(fill);
    if ok(comp) {
        return comp;
    }
    let inv = invert(fill);
    if ok(inv) {
        return inv;
    }
    // Luminance-based: the one of black / white with more contrast against the fill
    // (at least 4.58 : 1 for every fill).
    if contrast(Color32::BLACK, fill) >= contrast(Color32::WHITE, fill) {
        Color32::BLACK
    } else {
        Color32::WHITE
    }
}

/// Draw a marker triangle: base midpoint `base` on the plot's edge, pointing to `dir`,
/// filled with `fill`; with the size's outline (Large) along its two slanted sides in
/// [`outline_color`] of `fill` over `bg`.
pub fn draw_marker_triangle(
    painter: &Painter,
    base: Pos2,
    dir: TriDir,
    size: TriSize,
    fill: Color32,
    bg: Color32,
) {
    if size.outline > 0.0 {
        painter.add(Shape::convex_polygon(
            size.outer_points(base, dir).to_vec(),
            outline_color(fill, bg),
            Stroke::NONE,
        ));
    }
    painter.add(Shape::convex_polygon(
        size.points(base, dir).to_vec(),
        fill,
        Stroke::NONE,
    ));
}

/// [`draw_marker_triangle`] with the outline on all three sides (the base inside the plot).
pub fn draw_closed_triangle(
    painter: &Painter,
    base: Pos2,
    dir: TriDir,
    size: TriSize,
    fill: Color32,
    bg: Color32,
) {
    if size.outline > 0.0 {
        painter.add(Shape::convex_polygon(
            size.closed_outer_points(base, dir).to_vec(),
            outline_color(fill, bg),
            Stroke::NONE,
        ));
    }
    painter.add(Shape::convex_polygon(
        size.points(base, dir).to_vec(),
        fill,
        Stroke::NONE,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::pos2;

    // The Large sizes (most geometry tests below).
    const MARKER: TriSize = MarkSize::Large.marker();
    const WF_MARKER: TriSize = MarkSize::Large.wf_marker();
    const LEVEL: TriSize = MarkSize::Large.level();
    const EDGE_MARK: TriSize = MarkSize::Large.edge_mark();

    #[test]
    fn normal_sizes_are_those_before_u34() {
        let n = MarkSize::Normal;
        assert_eq!(n.marker(), TriSize::plain(5.0, 8.0));
        assert_eq!(n.wf_marker(), TriSize::plain(6.0, 9.0));
        assert_eq!(n.level(), TriSize::plain(6.0, 10.0));
        assert_eq!(n.edge_mark(), TriSize::plain(6.0, 8.0));
        for s in [n.marker(), n.wf_marker(), n.level(), n.edge_mark()] {
            assert_eq!(s.outline, 0.0);
            // No outline: the drawn triangle is the fill.
            assert_eq!(s.outer_half(), s.half);
            assert_eq!(s.outer_depth(), s.depth);
            let b = pos2(3.0, 4.0);
            assert_eq!(s.outer_points(b, TriDir::Down), s.points(b, TriDir::Down));
        }
        // The old ▼ of the sonogram: (x ± 5, top), (x, top + 8).
        let [l, r, t] = n.marker().points(pos2(100.0, 0.0), TriDir::Down);
        assert_eq!(
            (l, r, t),
            (pos2(95.0, 0.0), pos2(105.0, 0.0), pos2(100.0, 8.0))
        );
        // The old edge mark: 8 wide, 12 high.
        let eb = n.edge_mark().closed_bounds(pos2(0.0, 0.0), TriDir::Left);
        assert_eq!((eb.width(), eb.height()), (8.0, 12.0));
        // The grab bands and pick distances of before U-34 come from the windows' floors.
        assert_eq!(n.marker().band(), 8.0);
        assert_eq!(n.marker().with_min_band(10.0).band(), 10.0);
        // A plain triangle picks within the line's old 5 points, whatever its width.
        for s in [n.marker(), n.wf_marker(), n.level(), n.edge_mark()] {
            assert_eq!(s.pick(), crate::markers::PICK_PX, "{s:?}");
        }
    }

    #[test]
    fn large_sizes_are_doubled() {
        assert_eq!(MARKER, TriSize::large(5.0, 8.0));
        assert_eq!((MARKER.half, MARKER.depth), (10.0, 16.0));
        assert_eq!((WF_MARKER.half, WF_MARKER.depth), (12.0, 18.0));
        assert_eq!((LEVEL.half, LEVEL.depth), (12.0, 20.0));
        assert_eq!((EDGE_MARK.half, EDGE_MARK.depth), (6.0, 10.0));
        for s in [MARKER, WF_MARKER, LEVEL, EDGE_MARK] {
            assert_eq!(s.outline, OUTLINE_PX);
        }
        // The edge mark fits inside the ▼ bands with its closed outline.
        let b = EDGE_MARK.closed_bounds(pos2(0.0, 0.0), TriDir::Left);
        assert!(
            b.height() <= MARKER.band() && b.height() <= WF_MARKER.band(),
            "{b:?}"
        );
        assert!(b.height() > 18.0, "{b:?}");
        // A smaller floor does not shrink the Large band.
        assert_eq!(MARKER.with_min_band(10.0).band(), MARKER.band());
    }

    #[test]
    fn mark_size_is_per_thread_and_normal_by_default() {
        assert_eq!(mark_size(), MarkSize::Normal);
        assert_eq!(marker(), MarkSize::Normal.marker());
        set_mark_size(MarkSize::Large);
        assert_eq!(marker(), MARKER);
        assert_eq!(wf_marker(), WF_MARKER);
        assert_eq!(level(), LEVEL);
        assert_eq!(edge_mark(), EDGE_MARK);
        // Another thread keeps the default.
        let other = std::thread::spawn(mark_size).join().unwrap();
        assert_eq!(other, MarkSize::Normal);
        set_mark_size(MarkSize::Normal);
        assert_eq!(marker(), MarkSize::Normal.marker());
    }

    #[test]
    fn mark_size_serde() {
        assert_eq!(
            serde_json::to_string(&MarkSize::Large).unwrap(),
            "\"large\""
        );
        for (txt, want) in [
            ("\"normal\"", MarkSize::Normal),
            ("\"large\"", MarkSize::Large),
            ("\"huge\"", MarkSize::Normal),
        ] {
            assert_eq!(serde_json::from_str::<MarkSize>(txt).unwrap(), want);
        }
    }

    #[test]
    fn fill_points_follow_the_direction() {
        let b = pos2(100.0, 50.0);
        let [l, r, t] = MARKER.points(b, TriDir::Down);
        assert_eq!(t, pos2(100.0, 66.0));
        assert_eq!(
            {
                let mut xs = [l.x, r.x];
                xs.sort_by(f32::total_cmp);
                xs
            },
            [90.0, 110.0]
        );
        assert_eq!((l.y, r.y), (50.0, 50.0));
        let [_, _, t] = LEVEL.points(b, TriDir::Right);
        assert_eq!(t, pos2(120.0, 50.0));
        let [_, _, t] = MARKER.points(b, TriDir::Left);
        assert_eq!(t, pos2(84.0, 50.0));
    }

    /// Distance from `p` to the line through `a` and `b`.
    fn dist(a: Pos2, b: Pos2, p: Pos2) -> f32 {
        let d = b - a;
        ((p - a).x * d.y - (p - a).y * d.x).abs() / d.length()
    }

    #[test]
    fn outline_is_two_points_wide_on_the_slanted_sides() {
        for s in [MARKER, WF_MARKER, LEVEL] {
            let b = pos2(10.0, 0.0);
            let [l, r, t] = s.points(b, TriDir::Down);
            let [ol, or, ot] = s.outer_points(b, TriDir::Down);
            // The base stays on the edge.
            assert!((ol.y - 0.0).abs() < 1e-4 && (or.y - 0.0).abs() < 1e-4);
            // Each slanted side moved out by OUTLINE_PX.
            assert!((dist(ol, ot, l) - OUTLINE_PX).abs() < 1e-3, "{s:?}");
            assert!((dist(ot, or, r) - OUTLINE_PX).abs() < 1e-3, "{s:?}");
            assert!((dist(ol, ot, t) - OUTLINE_PX).abs() < 1e-3, "{s:?}");
            // The extents used by the hit tests.
            assert!((ot.y - s.outer_depth()).abs() < 1e-3);
            assert!(((or.x - ol.x).abs() * 0.5 - s.outer_half()).abs() < 1e-3);
            assert!(s.band() >= s.outer_depth() && s.band() < s.outer_depth() + 1.0);
            assert!(s.pick() >= s.outer_half());
        }
        // 10 × 16 → 12.36 × 19.77 with the outline.
        assert!((MARKER.outer_half() - 12.36).abs() < 0.01);
        assert!((MARKER.outer_depth() - 19.77).abs() < 0.01);
        assert_eq!(MARKER.band(), 20.0);
    }

    #[test]
    fn closed_outline_surrounds_all_sides() {
        let b = pos2(0.0, 30.0);
        let s = EDGE_MARK;
        let [l, r, t] = s.points(b, TriDir::Left);
        let [ol, or, ot] = s.closed_outer_points(b, TriDir::Left);
        for (a, c, p) in [(ol, ot, l), (ot, or, r), (or, ol, r)] {
            assert!((dist(a, c, p) - OUTLINE_PX).abs() < 1e-3);
        }
        assert!(contains([ol, ot, or], t));
    }

    #[test]
    fn contains_matches_the_outer_edge() {
        let b = pos2(100.0, 0.0);
        let o = MARKER.outer_points(b, TriDir::Down);
        let h = MARKER.outer_half();
        assert!(contains(o, pos2(100.0 + h - 0.1, 0.05)));
        assert!(!contains(o, pos2(100.0 + h + 0.5, 0.05)));
        assert!(contains(o, pos2(100.0, MARKER.outer_depth() - 0.1)));
        assert!(!contains(o, pos2(100.0, MARKER.outer_depth() + 0.5)));
    }

    #[test]
    fn complement_turns_the_hue() {
        assert_eq!(
            complement(Color32::from_rgb(255, 0, 0)),
            Color32::from_rgb(0, 255, 255)
        );
        assert_eq!(
            complement(Color32::from_rgb(40, 160, 40)),
            Color32::from_rgb(160, 40, 160)
        );
        assert_eq!(
            complement(Color32::from_rgb(255, 110, 255)),
            Color32::from_rgb(110, 255, 110)
        );
        // Greys are their own complement.
        for g in [0u8, 128, 255] {
            assert_eq!(complement(Color32::from_gray(g)), Color32::from_gray(g));
        }
        assert_eq!(
            invert(Color32::from_rgb(10, 200, 255)),
            Color32::from_rgb(245, 55, 0)
        );
    }

    #[test]
    fn contrast_ratio() {
        assert!((contrast(Color32::BLACK, Color32::WHITE) - 21.0).abs() < 0.01);
        assert!((contrast(Color32::RED, Color32::RED) - 1.0).abs() < 1e-6);
        assert!(luminance(Color32::WHITE) > 0.999 && luminance(Color32::BLACK) < 1e-6);
    }

    #[test]
    fn outline_uses_the_complement_when_it_contrasts() {
        let green = Color32::from_rgb(40, 160, 40);
        assert_eq!(
            outline_color(green, Color32::BLACK),
            Color32::from_rgb(160, 40, 160)
        );
        let blue = Color32::from_rgb(40, 90, 255);
        assert_eq!(outline_color(blue, Color32::BLACK), complement(blue));
    }

    #[test]
    fn outline_falls_back_for_greys_and_white() {
        // White (the sonogram's V markers) is its own complement: the inverse, black.
        assert_eq!(
            outline_color(Color32::WHITE, Color32::BLACK),
            Color32::BLACK
        );
        // A light grey over black: invert gives a dark grey with low contrast against the
        // black background; the luminance fallback gives black.
        assert_eq!(
            outline_color(Color32::from_gray(220), Color32::BLACK),
            Color32::BLACK
        );
        // A dark grey over white: white.
        assert_eq!(
            outline_color(Color32::from_gray(30), Color32::WHITE),
            Color32::WHITE
        );
        // A mid grey: whatever is chosen contrasts with the fill.
        let g = Color32::from_gray(128);
        for bg in [Color32::BLACK, Color32::WHITE, g] {
            let c = outline_color(g, bg);
            assert!(contrast(c, g) >= MIN_CONTRAST, "{bg:?} → {c:?}");
        }
    }

    /// CIE L*a*b* (D65) of an sRGB colour.
    fn lab(c: Color32) -> [f32; 3] {
        let lin = |v: u8| {
            let s = f32::from(v) / 255.0;
            if s <= 0.040_45 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        };
        let (r, g, b) = (lin(c.r()), lin(c.g()), lin(c.b()));
        let x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.950_47;
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.088_83;
        let f = |t: f32| {
            if t > 0.008_856 {
                t.cbrt()
            } else {
                7.787 * t + 16.0 / 116.0
            }
        };
        [
            116.0 * f(y) - 16.0,
            500.0 * (f(x) - f(y)),
            200.0 * (f(y) - f(z)),
        ]
    }

    /// CIE ΔE*76.
    fn delta_e(a: Color32, b: Color32) -> f32 {
        let (a, b) = (lab(a), lab(b));
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    }

    #[test]
    fn outline_is_visible_over_every_palette() {
        // Every marker colour, with the outline chosen against the palette's floor (as the
        // views do), over every colour of every palette: the outline differs from the fill,
        // and the fill or the outline stands out from the colour under it (ΔE*76 >= 40; the
        // worst case is about 50, the white marker over the grey palette's middle).
        let fills = [
            Color32::WHITE,
            Color32::from_rgb(235, 50, 50),
            Color32::from_rgb(255, 110, 255),
            Color32::from_rgb(40, 160, 40),
            Color32::from_rgb(240, 200, 60),
            Color32::from_rgb(40, 90, 255),
            Color32::from_rgb(60, 230, 60),
            Color32::from_rgb(240, 60, 60),
        ];
        for p in sa_render::colormap::Palette::ALL {
            let lut = p.lut();
            let rgb = |i: usize| Color32::from_rgb(lut[i][0], lut[i][1], lut[i][2]);
            for f in fills {
                let c = outline_color(f, crate::sonogram_view::palette_floor(p));
                assert!(
                    contrast(c, f) >= MIN_CONTRAST,
                    "{p:?}: fill {f:?} outline {c:?}"
                );
                for i in 0..lut.len() {
                    let bg = rgb(i);
                    let d = delta_e(f, bg).max(delta_e(c, bg));
                    assert!(
                        d >= 40.0,
                        "{p:?} {i} {bg:?}: fill {f:?} outline {c:?} dE {d}"
                    );
                }
            }
        }
    }
}
