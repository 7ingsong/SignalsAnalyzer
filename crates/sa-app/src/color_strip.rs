//! The colour control of a sonogram (GitHub issue #4): a narrow strip at the right of every
//! sonogram window (document windows and the Harmonics window) that replaces SA's "Image"
//! gamma box. The level is mapped linearly to the palette between two lines, Bottom and Top
//! (`sa_render::LevelMap`: Bottom = `top − range`).
//!
//! * **dB axis** in SA's dB (0 = silence, ≈ 96 = 16-bit range; with ALC relative to each
//!   column's peak). Drag outside the lines to scroll it, mouse wheel to zoom it.
//! * **Histogram** of the visible levels (0.5 dB bins, `sa_analysis::levels::histogram`);
//!   the part between the lines is highlighted and the region between them shaded.
//! * **Top / Bottom lines**: drag a line to move that level, drag between them to move both.
//!   Range 5–200 dB; levels limited to −300 … +100 dB (a level already outside is not pulled
//!   back). With ALC Top stays at 0 dB and only the range changes.
//! * **Auto** button / double click: automatic levels (`sa_analysis::levels::auto_levels`).
//! * **Right click**: palette (SA, Gray, Viridis, Inferno, Green, SA red, SA violet) and the smooth (bicubic)
//!   interpolation of stretched images (GitHub issue #1).
//!
//! The geometry and the drag rules are pure functions ([`StripAxis`], [`hit`], [`drag_to_in`]),
//! tested without a UI.
//!
//! The FSK dem's level display (GitHub #43) uses the dB strip on the number of symbols per
//! pixel in dB, with its own tooltips ([`ColorStrip::tips`]).
//!
//! The VMW raster (V-6) uses the same strip on its raw values instead of dB
//! ([`StripScale::values`]): the strip then works in *display units* (`(value − origin) ×
//! unit`, with an origin and a power of ten chosen from the raster, so the display values stay
//! near 100…1000 for f32 and the range floor of [`LevelMap`] never bites) and labels them back
//! in the signal's units; there is no smooth-drawing option, and the strip widens to its
//! labels ([`ColorStrip::needed_width`]). It starts at [`values_reserve`], wide enough for
//! the usual labels, so the labels of the first raster do not narrow the raster and start
//! another raster pass.

use eframe::egui::{self, Align2, Color32, FontId, Id, Rect, Sense, Stroke, pos2, vec2};
use sa_analysis::levels::Histogram;
use sa_render::{LevelMap, Palette};

use crate::plot_cursor::{PlotDrag, PlotHit};

/// Width of the strip (points).
pub const STRIP_W: f32 = 58.0;
/// Gap between the plot and the strip (points).
pub const STRIP_GAP: f32 = 4.0;
/// Worst-case label the VMW strip reserves room for before its first raster
/// ([`values_reserve`]): a sign and eleven digits — a flat carrier on the finest display unit
/// (`-1500.00015`, `12000.0012` with a level's extra decimal; the unit's floor is a millionth
/// of the values' magnitude) or a quiet record of 1e-4 (`0.00031234`). Labels longer than
/// that (|values| ≥ 1e5 on a flat raster, an axis scrolled far away) still widen the strip.
const VALUES_LABEL_TEMPLATE: &str = "-00000.00000";
/// Height of the Auto button (points).
const AUTO_H: f32 = 18.0;
/// Pick distance of a line (points).
const PICK: f32 = 5.0;
/// Range limits (dB). Down to 1 dB: the Auto range of a quiet recording on SA's scale is
/// ≈ 4 dB (S-8, as SA's Image 4), and dragging a line must not clamp it.
pub const RANGE_DB: (f32, f32) = (1.0, 200.0);
/// Level limits (dB).
pub const LEVEL_DB: (f32, f32) = (-300.0, 100.0);

/// Tooltips `(Auto button, strip)` of the sonogram's strip on the PSD scale (S-10).
pub const PSD_TIPS: (&str, &str) = (
    "Automatic levels from the visible picture: Top = 99.5th percentile + 5 dB (at least \
     median + 35 dB), the range 30–120 dB with the noise floor 6 dB above Bottom, in dB/Hz \
     (Scale PSD); recomputed when the view or SizeFFT, Shear, WinF, Avg change. Double-click \
     the strip does the same.",
    "Colour control: Bottom (blue) → first palette colour, Top (orange) → last, linear in \
     dB/Hz between (Scale PSD: power spectral density; with ALC dB below each column's \
     peak). Drag a line to move it, between them to move both, elsewhere to scroll the axis; \
     wheel: zoom the axis; double-click or Auto: automatic levels; right-click: palette.",
);

/// Default axis of the sonogram's strip on the PSD scale (S-10): Bottom − 5 … Top + 5 dB/Hz,
/// on 10 dB steps.
pub fn psd_axis(map: &LevelMap) -> StripAxis {
    StripAxis {
        lo: ((map.bottom() - 5.0) / 10.0).floor() * 10.0,
        hi: ((map.top() + 5.0) / 10.0).ceil() * 10.0,
    }
}

/// Units and limits of a strip's axis: the sonogram's dB ([`StripScale::DB`]) or the raw
/// values of a VMW raster ([`StripScale::values`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StripScale {
    /// Limits of Top − Bottom.
    pub range: (f32, f32),
    /// Limits of a level.
    pub level: (f32, f32),
    /// Limits of the axis span (zoom).
    pub span: (f32, f32),
    /// Raw values (VMW) instead of dB: labels, tooltips.
    pub values: bool,
    /// Display units per signal unit; 1 for dB.
    pub unit: f32,
    /// Signal value at display 0 (labels show `origin + value / unit`); 0 for dB.
    pub origin: f64,
}

impl StripScale {
    /// The sonogram's dB scale.
    pub const DB: StripScale = StripScale {
        range: RANGE_DB,
        level: LEVEL_DB,
        span: (2.0, 1000.0),
        values: false,
        unit: 1.0,
        origin: 0.0,
    };

    /// Raw values shown in display units `(value − origin) × unit`; the raster's spread in
    /// display units is 100…1000, so the range may be 0.1 (the floor of [`LevelMap`]) …
    /// 1e7 display units.
    pub fn values(unit: f32, origin: f64) -> StripScale {
        StripScale {
            range: (0.1, 1e7),
            level: (-1e9, 1e9),
            span: (1.0, 1e8),
            values: true,
            unit,
            origin,
        }
    }

    /// Text of a value `v` (display units) on ticks `step` apart; `extra` more decimals.
    pub fn label(&self, v: f32, step: f32, extra: usize) -> String {
        if !self.values {
            return format!("{v:.prec$}", prec = extra);
        }
        let u = if self.unit.is_finite() && self.unit > 0.0 {
            self.unit
        } else {
            1.0
        };
        let s = f64::from((step / u).max(1e-30));
        let dec = (-s.log10()).ceil().max(0.0) as usize + extra;
        let x = self.origin + f64::from(v) / f64::from(u);
        // No "-0.00" for a tick at zero.
        let x = if x.abs() < s * 1e-3 { 0.0 } else { x };
        format!("{x:.prec$}", prec = dec.min(12))
    }
}

impl Default for StripScale {
    fn default() -> Self {
        StripScale::DB
    }
}

const TOP_COLOR: Color32 = Color32::from_rgb(255, 150, 40);
const BOTTOM_COLOR: Color32 = Color32::from_rgb(80, 200, 255);

/// The strip's dB axis: `lo` at the bottom of the rectangle, `hi` at the top.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StripAxis {
    pub lo: f32,
    pub hi: f32,
}

impl StripAxis {
    /// Default axis for the levels of `map`: SA's 0 … 100 dB, widened to show both lines
    /// (with ALC: −range − 10 … +5 dB).
    pub fn default_for(map: &LevelMap) -> StripAxis {
        if map.alc {
            StripAxis {
                lo: map.bottom().min(-40.0) - 10.0,
                hi: 5.0,
            }
        } else {
            StripAxis {
                lo: (map.bottom() - 5.0).min(0.0),
                hi: (map.top() + 5.0).max(100.0),
            }
        }
    }

    /// y of level `db` in `[top, bottom]` (points).
    pub fn y(&self, db: f32, top: f32, bottom: f32) -> f32 {
        bottom - (db - self.lo) / (self.hi - self.lo).max(1e-3) * (bottom - top)
    }

    /// Level at `y`.
    pub fn db(&self, y: f32, top: f32, bottom: f32) -> f32 {
        self.lo + (bottom - y) / (bottom - top).max(1.0) * (self.hi - self.lo)
    }

    /// dB per point for a strip `height` points high.
    pub fn db_per_px(&self, height: f32) -> f32 {
        (self.hi - self.lo) / height.max(1.0)
    }

    /// Zoom by `factor` (> 1 zooms in) around `db`; the span stays within 2 … 1000 dB.
    #[cfg(test)]
    pub fn zoom(&mut self, factor: f32, db: f32) {
        self.zoom_in(factor, db, StripScale::DB.span);
    }

    /// [`StripAxis::zoom`] with the span limits `span`.
    pub fn zoom_in(&mut self, factor: f32, db: f32, span: (f32, f32)) {
        if !(factor.is_finite() && factor > 0.0) {
            return;
        }
        let span = ((self.hi - self.lo) / factor).clamp(span.0, span.1);
        let a = (db - self.lo) / (self.hi - self.lo).max(1e-3);
        self.lo = db - a * span;
        self.hi = self.lo + span;
    }
}

/// What a press on the strip grabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grab {
    Top,
    Bottom,
    /// Between the lines: both move.
    Both,
    /// Outside the lines: the axis scrolls.
    Axis,
}

/// What a press at `y` grabs, with the lines at `y_top` / `y_bottom` (y grows down). With ALC
/// Top is fixed: its line and the band between the lines grab Bottom.
pub fn hit(y: f32, y_top: f32, y_bottom: f32, alc: bool) -> Grab {
    let (dt, db) = ((y - y_top).abs(), (y - y_bottom).abs());
    let grab = if dt <= PICK && dt <= db {
        Grab::Top
    } else if db <= PICK {
        Grab::Bottom
    } else if y > y_top && y < y_bottom {
        Grab::Both
    } else {
        Grab::Axis
    };
    match grab {
        Grab::Top | Grab::Both if alc => Grab::Bottom,
        g => g,
    }
}

/// Clamp `v` to the level limits `lim`, but never pull back a value whose start `v0` was
/// already outside them.
fn clamp_level(v: f32, v0: f32, lim: (f32, f32)) -> f32 {
    v.clamp(lim.0.min(v0), lim.1.max(v0))
}

/// The levels after dragging `grab` by `d_db` (dB, positive = up) from `start` (the map at the
/// press). Top: Bottom stays; Bottom: Top stays; Both: the range stays. The range stays within
/// [`RANGE_DB`] (a moved line stops there). `Axis` returns `start`.
#[cfg(test)]
pub fn drag_to(start: &LevelMap, grab: Grab, d_db: f32) -> LevelMap {
    drag_to_in(&StripScale::DB, start, grab, d_db)
}

/// The levels after dragging `grab` by `d_db` (axis units, positive = up) from `start`, with
/// the range and level limits of `scale` (the rules of `drag_to`, the dB case).
pub fn drag_to_in(scale: &StripScale, start: &LevelMap, grab: Grab, d_db: f32) -> LevelMap {
    let mut m = *start;
    if !d_db.is_finite() {
        return m;
    }
    let (r0, r1) = scale.range;
    let lim = scale.level;
    let clamp_level = |v: f32, v0: f32| clamp_level(v, v0, lim);
    let top0 = start.top();
    let bottom0 = top0 - start.range_db;
    match grab {
        Grab::Top if !start.alc => {
            let top = clamp_level(top0 + d_db, top0);
            m.range_db = (top - bottom0).clamp(r0, r1);
            m.top_db = bottom0 + m.range_db;
        }
        Grab::Bottom | Grab::Top | Grab::Both if start.alc => {
            let bottom = clamp_level(bottom0 + d_db, bottom0);
            m.range_db = (top0 - bottom).clamp(r0, r1);
        }
        Grab::Bottom => {
            let bottom = clamp_level(bottom0 + d_db, bottom0);
            m.range_db = (top0 - bottom).clamp(r0, r1);
        }
        Grab::Both => {
            m.top_db = clamp_level(top0 + d_db, top0);
        }
        _ => {}
    }
    m
}

/// Something the strip asks the sonogram to do.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StripResponse {
    /// A line drag in progress this frame: what is dragged (Top, Bottom or Both) and the map
    /// at the press (S-9: Bipolar mirrors the dragged line about the centre at the press).
    pub drag: Option<(Grab, LevelMap)>,
    /// Auto button / double click: automatic levels now.
    pub auto: bool,
    /// The user moved a line: manual levels.
    pub manual: bool,
    /// The user clicked a palette in the menu (also the one already shown, V-14).
    pub palette: bool,
}

/// Width (points) the VMW strip (values mode) takes before its first raster: room for
/// [`VALUES_LABEL_TEMPLATE`] in the level labels' font, with the margins of
/// [`ColorStrip::needed_width`]. The display unit and origin, hence the labels, are only known
/// from the raster; a strip that widened then would narrow the raster and start another
/// raster pass (V-5 / V-6: one pass when VMW opens).
pub fn values_reserve(ui: &egui::Ui) -> f32 {
    let w = ui
        .painter()
        .layout_no_wrap(
            VALUES_LABEL_TEMPLATE.to_owned(),
            FontId::proportional(LEVEL_FONT),
            Color32::WHITE,
        )
        .size()
        .x;
    label_strip_w(w)
}

/// Strip width for labels `label_w` points wide: the palette column (11 points), the label
/// and a 5-point margin, at least [`STRIP_W`].
fn label_strip_w(label_w: f32) -> f32 {
    (label_w + 16.0).clamp(STRIP_W, 160.0).ceil()
}

/// Font size of the level labels (the widest labels of the strip).
const LEVEL_FONT: f32 = 10.0;

/// State of one strip.
#[derive(Debug, Clone, Default)]
pub struct ColorStrip {
    /// Axis scrolled / zoomed by the user; `None`: [`StripAxis::default_for`].
    pub axis: Option<StripAxis>,
    /// Drag in progress: what, the map and the axis at the press.
    drag: Option<(Grab, LevelMap, StripAxis)>,
    /// Histogram of the visible levels.
    pub hist: Option<Histogram>,
    /// Units and limits of the axis (dB by default).
    pub scale: StripScale,
    /// Axis used while the user has not scrolled / zoomed it, instead of
    /// [`StripAxis::default_for`] (VMW: the raster's values).
    pub fallback: Option<StripAxis>,
    /// Widest tick / level label of the last frame (points).
    label_w: f32,
    /// Tooltips `(Auto button, strip)` of a strip on another quantity than the sonogram's dB
    /// or the VMW raster's values (the FSK dem's level display, GitHub #43); `None`: the
    /// sonogram's / VMW's.
    pub tips: Option<(&'static str, &'static str)>,
}

/// Most ticks drawn on the strip's axis.
const MAX_TICKS: i64 = 200;

impl ColorStrip {
    /// Width the strip needs for the labels of the last frame (at least [`STRIP_W`]): the
    /// palette column (11 points), the label and a 5-point margin. Values mode only; the dB
    /// strip keeps [`STRIP_W`].
    pub fn needed_width(&self) -> f32 {
        if self.scale.values {
            label_strip_w(self.label_w)
        } else {
            STRIP_W
        }
    }

    /// Draw the strip in `rect` and handle its input. `auto_on`: the automatic levels are on
    /// (the Auto button is highlighted).
    #[allow(clippy::too_many_arguments)]
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        rect: Rect,
        id: Id,
        map: &mut LevelMap,
        palette: &mut Palette,
        interp: Option<&mut bool>,
        auto_on: bool,
    ) -> StripResponse {
        let scale = self.scale;
        let mut out = StripResponse::default();
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::from_gray(22));
        // Auto button.
        let auto_rect = Rect::from_min_size(rect.min, vec2(rect.width(), AUTO_H));
        // A child UI: placing the button must not move the parent's layout cursor (the scroll
        // bar and the lower toolbar follow the plot).
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(auto_rect.shrink(1.0)));
        let b = child.add_sized(
            auto_rect.shrink(1.0).size(),
            egui::Button::new(egui::RichText::new("Auto").size(11.0)).selected(auto_on),
        );
        let auto_tip = if scale.values {
            "Automatic levels from the raster: Bottom = 1st percentile, Top = 99th percentile \
             of the values shown; recomputed whenever the raster changes (TS, strobe, \
             scrolling). Double-click the strip does the same."
        } else {
            "Automatic levels from the visible picture: Top = 99.5th percentile + 5 dB (at \
             least median + 35 dB), the range 30–120 dB with the noise floor 6 dB above \
             Bottom; recomputed when the view or SizeFFT, Shear, WinF change. Double-click \
             the strip does the same."
        };
        let auto_tip = self.tips.map_or(auto_tip, |t| t.0);
        if b.on_hover_text(auto_tip).clicked() {
            out.auto = true;
        }
        let body = Rect::from_min_max(pos2(rect.left(), rect.top() + AUTO_H + 6.0), rect.max)
            .shrink2(vec2(0.0, 4.0));
        let (top_y, bot_y) = (body.top(), body.bottom());
        let axis = match self.drag {
            Some((_, _, a)) => a,
            None => self
                .axis
                .or(self.fallback)
                .unwrap_or_else(|| StripAxis::default_for(map)),
        };
        let y_of = |db: f32| axis.y(db, top_y, bot_y);

        let resp = ui.interact(body, id.with("strip"), Sense::click_and_drag());
        // Palette column: the mapping along the axis.
        let lut = palette.lut_ref();
        let bar = Rect::from_min_max(
            pos2(body.left() + 2.0, top_y),
            pos2(body.left() + 9.0, bot_y),
        );
        let mut y = top_y;
        while y < bot_y {
            let db = axis.db(y + 1.0, top_y, bot_y);
            let c = lut[LevelMap::lut_index(map.normalize_level(db))];
            painter.rect_filled(
                Rect::from_min_max(pos2(bar.left(), y), pos2(bar.right(), (y + 2.0).min(bot_y))),
                0.0,
                Color32::from_rgb(c[0], c[1], c[2]),
            );
            y += 2.0;
        }
        // Shaded band between the lines.
        let (yt, yb) = (y_of(map.top()), y_of(map.bottom()));
        let band = Rect::from_min_max(
            pos2(bar.right() + 1.0, yt.clamp(top_y, bot_y)),
            pos2(body.right(), yb.clamp(top_y, bot_y)),
        );
        painter.rect_filled(band, 0.0, Color32::from_white_alpha(18));
        // Histogram: one bar per point row, log of the counts.
        if let Some(h) = &self.hist {
            let max = (h.max_count().max(1) as f32).ln_1p();
            let x0 = bar.right() + 2.0;
            let w = body.right() - x0 - 1.0;
            let rows = body.height().ceil() as usize;
            let mut acc = vec![0u32; rows + 1];
            for (i, &c) in h.counts.iter().enumerate() {
                let db = h.lo_db + (i as f32 + 0.5) * h.bin_db;
                let r = y_of(db) - top_y;
                if r >= 0.0 && (r as usize) <= rows {
                    let a = &mut acc[r as usize];
                    *a = (*a).max(c);
                }
            }
            for (r, &c) in acc.iter().enumerate() {
                if c == 0 {
                    continue;
                }
                let y = top_y + r as f32;
                let len = w * (c as f32).ln_1p() / max;
                let inside = y >= yt - 0.5 && y <= yb + 0.5;
                let col = if inside {
                    Color32::from_gray(215)
                } else {
                    Color32::from_gray(95)
                };
                painter.line_segment([pos2(x0, y), pos2(x0 + len, y)], Stroke::new(1.0, col));
            }
        }
        // dB ticks.
        let font = FontId::proportional(9.5);
        let step = nice_step(axis.db_per_px(body.height()) * 28.0);
        // Integer tick index: `t += step` can stall in f32 for large values.
        let i0 = f64::from(axis.lo / step).ceil();
        let mut label_w: f32 = 0.0;
        for i in 0..MAX_TICKS {
            let t = ((i0 + i as f64) * f64::from(step)) as f32;
            if !t.is_finite() || t > axis.hi {
                break;
            }
            let y = y_of(t);
            painter.line_segment(
                [pos2(body.right() - 4.0, y), pos2(body.right(), y)],
                Stroke::new(1.0, Color32::from_gray(150)),
            );
            let r = painter.text(
                pos2(body.right() - 5.0, y),
                Align2::RIGHT_CENTER,
                scale.label(t, step, 0),
                font.clone(),
                Color32::from_gray(170),
            );
            label_w = label_w.max(r.width());
        }
        // The lines with their values.
        for (yv, v, c, below) in [
            (yt, map.top(), TOP_COLOR, false),
            (yb, map.bottom(), BOTTOM_COLOR, true),
        ] {
            if yv < top_y - 1.0 || yv > bot_y + 1.0 {
                // Outside the axis: a marker at the edge.
                let ye = yv.clamp(top_y, bot_y);
                painter.line_segment(
                    [pos2(body.left(), ye), pos2(body.left() + 12.0, ye)],
                    Stroke::new(2.0, c),
                );
                continue;
            }
            painter.line_segment(
                [pos2(body.left(), yv), pos2(body.right(), yv)],
                Stroke::new(1.5, c),
            );
            let r = painter.text(
                pos2(bar.right() + 2.0, if below { yv + 1.0 } else { yv - 1.0 }),
                if below {
                    Align2::LEFT_TOP
                } else {
                    Align2::LEFT_BOTTOM
                },
                scale.label(v, step, 1),
                FontId::proportional(LEVEL_FONT),
                c,
            );
            label_w = label_w.max(r.width());
        }
        self.label_w = label_w;

        // Input.
        // Cursor (U-14): resize on a line or the axis, grab between the lines (moves both),
        // grabbing while moving both.
        let zone = |g: Grab| match g {
            Grab::Both => (PlotHit::Pair, PlotDrag::Pair),
            Grab::Top | Grab::Bottom | Grab::Axis => (PlotHit::HMarker, PlotDrag::HMarker),
        };
        crate::plot_cursor::apply(
            ui.ctx(),
            resp.hover_pos().map(|p| zone(hit(p.y, yt, yb, map.alc)).0),
            self.drag
                .filter(|_| resp.dragged())
                .map(|(g, _, _)| zone(g).1),
        );
        if resp.drag_started()
            && let Some(p) = ui.input(|i| i.pointer.press_origin())
        {
            self.drag = Some((hit(p.y, yt, yb, map.alc), *map, axis));
        }
        if let (Some((grab, m0, a0)), true) = (self.drag, resp.dragged()) {
            let total = ui.input(|i| {
                i.pointer
                    .interact_pos()
                    .zip(i.pointer.press_origin())
                    .map(|(a, b)| a.y - b.y)
            });
            if let Some(dy) = total {
                let d_db = -dy * a0.db_per_px(body.height());
                if grab == Grab::Axis {
                    self.axis = Some(StripAxis {
                        lo: a0.lo - d_db,
                        hi: a0.hi - d_db,
                    });
                } else {
                    out.drag = Some((grab, m0));
                    let m = drag_to_in(&scale, &m0, grab, d_db);
                    if m != *map {
                        *map = m;
                        out.manual = true;
                    }
                }
            }
        }
        // After a line drag the axis stays where it was (the default axis follows the levels).
        if resp.drag_stopped()
            && let Some((g, _, a)) = self.drag.take()
            && g != Grab::Axis
        {
            self.axis = Some(a);
        }
        if resp.hovered() {
            let (scroll, zoom) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            let f = zoom * (scroll * 0.004).exp();
            if (f - 1.0).abs() > 1e-4
                && let Some(p) = resp.hover_pos()
            {
                let mut a = self.axis.unwrap_or(axis);
                a.zoom_in(f, a.db(p.y, top_y, bot_y), scale.span);
                self.axis = Some(a);
            }
        }
        if resp.double_clicked() {
            out.auto = true;
        }
        let resp = resp.on_hover_text(if let Some((_, tip)) = self.tips {
            tip
        } else if scale.values {
            "Colour control: Bottom (blue) → first palette colour, Top (orange) → last, linear \
             in the raster values between (the signal's units; Hz after the phase detector). \
             The histogram is that of the raster shown. Drag a line to move it, between them \
             to move both, elsewhere to scroll the axis; wheel: zoom the axis; double-click \
             or Auto: automatic levels; right-click: palette."
        } else {
            "Colour control: Bottom (blue) → first palette colour, Top (orange) → last, linear \
             in dB between (SA's level 20·log10(|X|/N + 1): 0 dB = silence). Drag a line to \
             move it, between them to move both, elsewhere to scroll the axis; wheel: zoom \
             the axis; double-click or Auto: automatic levels; right-click: palette."
        });
        resp.context_menu(|ui| {
            for p in Palette::ALL {
                if ui.radio(*palette == p, p.name()).clicked() {
                    *palette = p;
                    out.palette = true;
                    ui.close();
                }
            }
            ui.separator();
            if let Some(interp) = interp {
                ui.checkbox(interp, "Smooth (bicubic) when stretched")
                    .on_hover_text(
                        "Draw stretched images (few FFT bins or columns per many pixels) with \
                         bicubic interpolation instead of blocks. Display only; compressed \
                         images always keep the maximum so narrow lines stay visible.",
                    );
            }
            if ui.button("Reset axis").clicked() {
                self.axis = None;
                ui.close();
            }
        });
        out
    }
}

/// A 1-2-5 step not smaller than `x`.
fn nice_step(x: f32) -> f32 {
    let x = x.max(1e-30);
    let p = 10f32.powf(x.log10().floor());
    for m in [1.0, 2.0, 5.0, 10.0] {
        if m * p >= x {
            return m * p;
        }
    }
    10.0 * p
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(top: f32, range: f32, alc: bool) -> LevelMap {
        LevelMap {
            top_db: top,
            range_db: range,
            alc,
        }
    }

    #[test]
    fn axis_mapping_and_zoom() {
        let a = StripAxis { lo: 0.0, hi: 100.0 };
        assert_eq!(a.y(0.0, 10.0, 210.0), 210.0);
        assert_eq!(a.y(100.0, 10.0, 210.0), 10.0);
        assert_eq!(a.db(110.0, 10.0, 210.0), 50.0);
        assert_eq!(a.db_per_px(200.0), 0.5);
        let mut z = a;
        z.zoom(2.0, 50.0);
        assert_eq!((z.lo, z.hi), (25.0, 75.0));
        z.zoom(1e-6, 50.0);
        assert_eq!(z.hi - z.lo, 1000.0);
        let d = StripAxis::default_for(&map(80.0, 60.0, false));
        assert_eq!((d.lo, d.hi), (0.0, 100.0));
        let d = StripAxis::default_for(&map(110.0, 150.0, false));
        assert_eq!((d.lo, d.hi), (-45.0, 115.0));
        let d = StripAxis::default_for(&map(0.0, 50.0, true));
        assert_eq!((d.lo, d.hi), (-60.0, 5.0));
        assert_eq!(nice_step(7.0), 10.0);
        assert_eq!(nice_step(12.0), 20.0);
        assert_eq!(nice_step(0.3), 0.5);
    }

    #[test]
    fn hit_lines_between_and_outside() {
        // Top at y = 100, Bottom at y = 300.
        assert_eq!(hit(103.0, 100.0, 300.0, false), Grab::Top);
        assert_eq!(hit(296.0, 100.0, 300.0, false), Grab::Bottom);
        assert_eq!(hit(200.0, 100.0, 300.0, false), Grab::Both);
        assert_eq!(hit(50.0, 100.0, 300.0, false), Grab::Axis);
        assert_eq!(hit(320.0, 100.0, 300.0, false), Grab::Axis);
        // Lines close together: the nearer one.
        assert_eq!(hit(101.0, 100.0, 104.0, false), Grab::Top);
        assert_eq!(hit(103.5, 100.0, 104.0, false), Grab::Bottom);
        // ALC: Top is fixed.
        assert_eq!(hit(100.0, 100.0, 300.0, true), Grab::Bottom);
        assert_eq!(hit(200.0, 100.0, 300.0, true), Grab::Bottom);
        assert_eq!(hit(50.0, 100.0, 300.0, true), Grab::Axis);
    }

    #[test]
    fn drag_rules() {
        let m = map(80.0, 60.0, false); // Bottom 20
        // Top up 10: Bottom stays.
        let r = drag_to(&m, Grab::Top, 10.0);
        assert_eq!((r.top_db, r.bottom()), (90.0, 20.0));
        // Top down to the minimum range (1 dB): stops at Bottom + 1.
        let r = drag_to(&m, Grab::Top, -100.0);
        assert_eq!((r.top_db, r.range_db), (21.0, 1.0));
        // Bottom down 30: Top stays.
        let r = drag_to(&m, Grab::Bottom, -30.0);
        assert_eq!((r.top_db, r.range_db), (80.0, 90.0));
        // Bottom far down: range at most 200.
        let r = drag_to(&m, Grab::Bottom, -1000.0);
        assert_eq!(r.range_db, 200.0);
        // Both: the range stays.
        let r = drag_to(&m, Grab::Both, -15.0);
        assert_eq!((r.top_db, r.range_db), (65.0, 60.0));
        // Level limits: Top at most +100 …
        let r = drag_to(&m, Grab::Both, 500.0);
        assert_eq!(r.top_db, 100.0);
        // … but a level already outside is not pulled back.
        let out = map(150.0, 60.0, false);
        assert_eq!(drag_to(&out, Grab::Both, 1.0).top_db, 150.0);
        assert_eq!(drag_to(&out, Grab::Both, -1.0).top_db, 149.0);
        // ALC: Top fixed at 0, the range changes.
        let a = map(-12.0, 50.0, true);
        let r = drag_to(&a, Grab::Bottom, -10.0);
        assert_eq!((r.top_db, r.range_db, r.top()), (-12.0, 60.0, 0.0));
        assert_eq!(drag_to(&a, Grab::Both, 10.0).range_db, 40.0);
        assert_eq!(drag_to(&m, Grab::Axis, 10.0), m);
        assert_eq!(drag_to(&m, Grab::Top, f32::NAN), m);
    }
}
