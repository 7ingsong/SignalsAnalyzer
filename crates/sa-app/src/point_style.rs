//! Point style of the constellation displays (O-44 in the OFDM Channels boxes, P-61 in the
//! PhasePlane plane; both NEW, not in SA): the menu (Point style, Point size, Connect
//! consecutive points), its setting and the drawing of the points.

use eframe::egui::{self, Color32, Pos2, Rect, RichText, Stroke, Vec2};
use sa_core::Complex32;

/// How the points of a constellation are drawn (O-44, GitHub #46; P-61; not in SA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum PointStyle {
    /// A density image: brighter where more points fall (SA's look; the default).
    #[default]
    Density,
    /// Filled dots.
    Dot,
    /// Small crosses (×).
    Cross,
    /// Rings.
    Circle,
    /// Filled squares.
    Square,
}

impl PointStyle {
    /// All styles with their menu names.
    pub const ALL: [(PointStyle, &'static str); 5] = [
        (PointStyle::Density, "Density (as SA)"),
        (PointStyle::Dot, "Dots"),
        (PointStyle::Cross, "Crosses"),
        (PointStyle::Circle, "Circles"),
        (PointStyle::Square, "Squares"),
    ];
}

/// Point style, size and connecting line of a constellation, from its context menu
/// ([`point_style_menu`]); kept in the session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ConstStyle {
    pub style: PointStyle,
    /// Point size, pixels (1…5; not used by Density).
    pub size: u8,
    /// A line through consecutive points (not with Density).
    pub connect: bool,
}

impl Default for ConstStyle {
    fn default() -> Self {
        ConstStyle {
            style: PointStyle::Density,
            size: 2,
            connect: false,
        }
    }
}

/// The point style entries of a context menu: `Point style` radios (a choice closes the
/// menu), `Point size` 1…5 px and `Connect consecutive points` (both disabled for Density).
pub fn point_style_menu(ui: &mut egui::Ui, cs: &mut ConstStyle) {
    ui.label(RichText::new("Point style").strong());
    for (st, name) in PointStyle::ALL {
        if ui.radio(cs.style == st, name).clicked() {
            cs.style = st;
            ui.close();
        }
    }
    ui.separator();
    ui.add_enabled_ui(cs.style != PointStyle::Density, |ui| {
        ui.label(RichText::new("Point size").strong());
        for n in 1..=5u8 {
            if ui.radio(cs.size == n, format!("{n} px")).clicked() {
                cs.size = n;
                ui.close();
            }
        }
        ui.separator();
        ui.checkbox(&mut cs.connect, "Connect consecutive points");
    });
}

/// Points `pts` mapped into `rect` (±`range` on both axes, centred) in `style` and `colour`;
/// the connecting line in a faded `colour`. Only the last `max` points are drawn (a cap on
/// the per-point shapes; Density draws nothing here — the caller paints its image).
pub fn draw_points(
    painter: &egui::Painter,
    rect: Rect,
    range: f32,
    pts: &[Complex32],
    style: ConstStyle,
    colour: Color32,
    max: usize,
) {
    if style.style == PointStyle::Density {
        return;
    }
    let pts = &pts[pts.len().saturating_sub(max)..];
    let to = |z: &Complex32| {
        Pos2::new(
            rect.center().x + z.re / range * rect.width() / 2.0,
            rect.center().y - z.im / range * rect.height() / 2.0,
        )
    };
    let size = f32::from(style.size.clamp(1, 5));
    // Everything, the connecting line too, stays inside the box (large relative values).
    let painter = painter.with_clip_rect(rect);
    if style.connect && pts.len() > 1 {
        let line: Vec<Pos2> = pts.iter().map(to).collect();
        painter.add(egui::Shape::line(
            line,
            Stroke::new(1.0, colour.gamma_multiply(0.35)),
        ));
    }
    for z in pts {
        let p = to(z);
        match style.style {
            PointStyle::Density => {}
            PointStyle::Dot => {
                painter.circle_filled(p, size / 2.0 + 0.25, colour);
            }
            PointStyle::Cross => {
                let d = size / 2.0 + 1.0;
                let st = Stroke::new(1.0, colour);
                painter.line_segment([p + Vec2::new(-d, -d), p + Vec2::new(d, d)], st);
                painter.line_segment([p + Vec2::new(-d, d), p + Vec2::new(d, -d)], st);
            }
            PointStyle::Circle => {
                painter.circle_stroke(p, size / 2.0 + 1.0, Stroke::new(1.0, colour));
            }
            PointStyle::Square => {
                painter.rect_filled(
                    Rect::from_center_size(p, Vec2::splat(size + 0.5)),
                    0.0,
                    colour,
                );
            }
        }
    }
}
