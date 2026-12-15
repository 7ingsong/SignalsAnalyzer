//! Marker and cursor triangles (U-34): the ▼ / ▶ handles of the V and H markers in the
//! sonogram, the WF windows (also the phase-detector and ACF H markers, U-25 / U-27), VMW
//! and the FSK demodulator, and the red edge mark of a fixed V marker off screen (U-13).
//!
//! Every triangle is drawn here, twice the size it had before 0.9.x, with an outline
//! [`OUTLINE_PX`] points wide in the complementary colour of its fill ([`outline_color`]), so
//! that it stays visible over every sonogram / VMW palette. The hit tests of the windows use
//! the same geometry ([`TriSize::outer_half`], [`TriSize::band`]): the area that grabs a
//! triangle is the whole drawn triangle, outline included.

use eframe::egui::{Color32, Painter, Pos2, Rect, Shape, Stroke, Vec2, vec2};

/// Factor of the triangle sizes relative to the sizes before U-34.
pub const SCALE: f32 = 2.0;

/// Width of the outline around a triangle (points).
pub const OUTLINE_PX: f32 = 2.0;

/// The lowest WCAG contrast ratio an outline colour must have against the fill and the
/// background ([`outline_color`]).
pub const MIN_CONTRAST: f32 = 1.5;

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
/// tip (points, without the outline).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriSize {
    pub half: f32,
    pub depth: f32,
}

/// The V / H marker triangles of the sonogram and VMW, the WF window's zero-line mark and
/// its row markers: 5 × 8 before U-34, 10 × 16 now.
pub const MARKER: TriSize = TriSize::from_base(5.0, 8.0);
/// The ▼ of the WF window's V markers: 6 × 9 before U-34, 12 × 18 now.
pub const WF_MARKER: TriSize = TriSize::from_base(6.0, 9.0);
/// The ▶ of the WF window's H markers (histogram panel, U-25 / U-27 / U-28) and of the FSK
/// demodulator's level lines: 6 × 10 before U-34, 12 × 20 now.
pub const LEVEL: TriSize = TriSize::from_base(6.0, 10.0);
/// The red edge mark of a fixed V marker off screen (U-13): 6 × 8 before U-34; now 6 × 10
/// with an outline on all three sides, so that the outlined mark (≈ 19.1 points high,
/// [`TriSize::closed_bounds`]) fits inside the bands of the ▼ triangles (sonogram 20, WF 22
/// points) and is grabbed over its whole height.
pub const EDGE_MARK: TriSize = TriSize {
    half: 6.0,
    depth: 10.0,
};

impl TriSize {
    /// The size of a triangle that was `half` × `depth` before U-34, times [`SCALE`].
    pub const fn from_base(half: f32, depth: f32) -> Self {
        TriSize {
            half: half * SCALE,
            depth: depth * SCALE,
        }
    }

    fn side(self) -> f32 {
        self.half.hypot(self.depth)
    }

    /// Scale of the outlined triangle relative to the fill when the base lies on the plot's
    /// edge: each slanted side moves out by [`OUTLINE_PX`], the base stays (the outlined
    /// triangle is similar to the fill, scaled about the base midpoint).
    fn open_k(self) -> f32 {
        1.0 + OUTLINE_PX * self.side() / (self.half * self.depth).max(1e-6)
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

    /// Depth of the band along the plot's edge where a press is on the triangle (the
    /// outlined depth, rounded up to a whole point).
    pub fn band(self) -> f32 {
        self.outer_depth().ceil()
    }

    /// Pick distance along the edge: [`Self::outer_half`], never below `markers::PICK_PX`.
    pub fn pick(self) -> f32 {
        self.outer_half().max(crate::markers::PICK_PX)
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
    /// its incentre by `(r + OUTLINE_PX) / r`.
    pub fn closed_outer_points(self, base: Pos2, dir: TriDir) -> [Pos2; 3] {
        let r = self.half * self.depth / (self.half + self.side()).max(1e-6);
        let c = base + dir.axis() * r;
        let k = (r + OUTLINE_PX) / r.max(1e-6);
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
/// filled with `fill`, with an [`OUTLINE_PX`] outline along its two slanted sides in
/// [`outline_color`] of `fill` over `bg`.
pub fn draw_marker_triangle(
    painter: &Painter,
    base: Pos2,
    dir: TriDir,
    size: TriSize,
    fill: Color32,
    bg: Color32,
) {
    let edge = outline_color(fill, bg);
    painter.add(Shape::convex_polygon(
        size.outer_points(base, dir).to_vec(),
        edge,
        Stroke::NONE,
    ));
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
    let edge = outline_color(fill, bg);
    painter.add(Shape::convex_polygon(
        size.closed_outer_points(base, dir).to_vec(),
        edge,
        Stroke::NONE,
    ));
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

    #[test]
    fn sizes_are_doubled() {
        assert_eq!(
            MARKER,
            TriSize {
                half: 10.0,
                depth: 16.0
            }
        );
        assert_eq!(
            WF_MARKER,
            TriSize {
                half: 12.0,
                depth: 18.0
            }
        );
        assert_eq!(
            LEVEL,
            TriSize {
                half: 12.0,
                depth: 20.0
            }
        );
        // The edge mark fits inside the ▼ bands with its closed outline.
        let b = EDGE_MARK.closed_bounds(pos2(0.0, 0.0), TriDir::Left);
        assert!(
            b.height() <= MARKER.band() && b.height() <= WF_MARKER.band(),
            "{b:?}"
        );
        assert!(b.height() > 18.0, "{b:?}");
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
                let c = outline_color(f, rgb(0));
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
