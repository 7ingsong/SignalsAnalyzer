//! Small vector icons of SA's lower toolbar (UI-1), drawn with the egui painter so no image
//! assets or icon fonts are needed. They follow the 6.2.x toolbar of the original (help
//! screenshots item269_2 / item215_2): magnifier, red ✕, ⊘, speaker, ∩ / □ / ∪, 本, ▼,
//! dT, xⁿ, Ph, comb (ACF), ✕ (CCF), coloured grid (OFDM), square wave (phase detector), ↓/↑
//! (limiter), IQ, the two shift-down steps, the circular arrows of in-band inversion, the
//! two pages of Copy, and the letters R / S.

use eframe::egui::{
    self, Align2, Color32, FontFamily, FontId, Pos2, Rect, Response, Sense, Shape, Stroke, Vec2,
    pos2, vec2,
};

/// An icon of the lower toolbar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Icon {
    /// 1. Zoom to the H band (magnifier with +).
    ZoomIn,
    /// 2. Step back (magnifier with −).
    ZoomBack,
    /// 3. Full reset (red ✕).
    ZoomReset,
    /// 5. Stop the process (⊘).
    Stop,
    /// 6. Play (speaker).
    Play,
    /// 7. Stop playback (square in a square).
    StopPlay,
    /// 8. Keep the band between the H markers (∩).
    KeepBand,
    /// 9. Remove the V × H rectangle (□).
    RemoveRect,
    /// 10. Remove the band between the H markers (∪).
    RemoveBand,
    /// Double half-wave detector (本, 6.2.1.2).
    DoubleHalfWave,
    /// 11. Quadrature amplitude detector (▼ under a bar).
    AmDet,
    /// 12. Modified amplitude detector (▼ with "m").
    ModAmDet,
    /// First derivative (dT, 6.2.3.4).
    Derivative,
    /// Spectrum of the V fragment (a spectrum trace between two red V ticks; U-17, not an
    /// SA function).
    Spectrum,
    /// 13. Harmonics X^N (xⁿ).
    Xn,
    /// 14. PhasePlane (Ph).
    Ph,
    /// 15. ACF (comb).
    Acf,
    /// AOF (16 in 6.0.2: approximation by one frequency).
    Aof,
    /// CCF (✕ with arrows, 6.2.3.6).
    Ccf,
    /// OFDM module (coloured grid).
    Ofdm,
    /// 17. Phase (frequency) detector (square wave).
    PhaseDet,
    /// 18. Hard limiter (↓/↑).
    Limiter,
    /// 19. I/Q → Real (IQ).
    IqReal,
    /// 20. Shift the band down (step).
    ShiftDown,
    /// 21. Shift the band down with inversion (inverted step).
    ShiftDownInv,
    /// In-band inversion (circular arrows, 6.2.4.8).
    Invert,
    /// 22. Copy the V fragment (two pages).
    Copy,
    /// 23. Resample (R).
    Resample,
    /// 25. Shift (S).
    Shift,
    /// Shift & resample to the H band (step down + R; not an SA function).
    ShiftResample,
    /// Remove DC offset ("DC" struck through; U-1, not an SA function).
    RemoveDc,
    /// Harmonics window: start the calculation (Stⁿ).
    Stn,
    /// WaveForm: back to the signal before the filter (↩, U-24; SA's old `<==`).
    Back,
}

impl Icon {
    /// Every icon (tests).
    #[cfg(test)]
    pub const ALL: [Icon; 33] = [
        Icon::Back,
        Icon::Stn,
        Icon::ZoomIn,
        Icon::ZoomBack,
        Icon::ZoomReset,
        Icon::Stop,
        Icon::Play,
        Icon::StopPlay,
        Icon::KeepBand,
        Icon::RemoveRect,
        Icon::RemoveBand,
        Icon::DoubleHalfWave,
        Icon::AmDet,
        Icon::ModAmDet,
        Icon::Derivative,
        Icon::Spectrum,
        Icon::Xn,
        Icon::Ph,
        Icon::Acf,
        Icon::Aof,
        Icon::Ccf,
        Icon::Ofdm,
        Icon::PhaseDet,
        Icon::Limiter,
        Icon::IqReal,
        Icon::ShiftDown,
        Icon::ShiftDownInv,
        Icon::Invert,
        Icon::Copy,
        Icon::Resample,
        Icon::Shift,
        Icon::ShiftResample,
        Icon::RemoveDc,
    ];
}

/// Size of a toolbar button.
pub const BUTTON: Vec2 = vec2(22.0, 20.0);

const BLUE: Color32 = Color32::from_rgb(70, 130, 255);
const RED: Color32 = Color32::from_rgb(235, 55, 50);
const NAVY: Color32 = Color32::from_rgb(70, 90, 210);

/// How an icon is drawn: enabled or greyed, for the dark or the light theme, with or without
/// Options ▸ Bright icons (U-12).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ink {
    /// Enabled (else grey).
    pub enabled: bool,
    /// Dark theme.
    pub dark: bool,
    /// Options ▸ Bright icons.
    pub bright: bool,
}

impl Ink {
    /// The ink for `ui`'s theme and the Bright icons option.
    pub fn of(ui: &egui::Ui, enabled: bool) -> Ink {
        Ink {
            enabled,
            dark: ui.visuals().dark_mode,
            bright: crate::ui_kit::bright_icons(ui.ctx()),
        }
    }

    /// The drawn colour of a part designed in `c`.
    pub fn col(self, c: Color32) -> Color32 {
        crate::ui_kit::icon_ink(c, self.dark, self.enabled, self.bright)
    }

    /// A stroke of width `w` (bolder with Bright icons) in `c` (already through [`Ink::col`]).
    pub fn stroke(self, w: f32, c: Color32) -> Stroke {
        Stroke::new(crate::ui_kit::icon_width(w, self.bright), c)
    }

    /// The neutral grey of the plain icons (⊘, stop playback, zoom back): light on the dark
    /// face, dark on the light face; `strong` is the brighter variant.
    fn grey(self, strong: bool) -> Color32 {
        let g = match (self.dark, strong) {
            (true, true) => 190,
            (true, false) => 160,
            (false, true) => 70,
            (false, false) => 105,
        };
        self.col(Color32::from_gray(g))
    }
}

/// A toolbar button with `icon`, the hover hint `tip` and, when disabled, `tip` plus the
/// reason. Returns the response (clicked only when enabled). Its rectangle is the tour anchor
/// `icon:<Icon>` (X-1).
pub fn icon_button(
    ui: &mut egui::Ui,
    icon: Icon,
    tip: &str,
    check: Result<(), String>,
) -> Response {
    let enabled = check.is_ok();
    let (rect, resp) = ui.allocate_exact_size(
        BUTTON,
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    let resp = match &check {
        Ok(()) => resp.on_hover_text(tip),
        Err(m) => resp.on_hover_text(format!("{tip}\n\nUnavailable: {m}")),
    };
    if crate::tour::active(ui.ctx()) {
        crate::tour::anchor(ui, &format!("icon:{icon:?}"), rect);
    }
    if ui.is_rect_visible(rect) {
        let ink = Ink::of(ui, enabled);
        let fill = crate::ui_kit::button_fill(ui.visuals(), resp.hovered() && enabled, ink.bright);
        ui.painter().rect_filled(rect, 2.0, fill);
        if ink.bright {
            ui.painter().rect_stroke(
                rect.shrink(0.5),
                2.0,
                crate::ui_kit::button_outline(ui.visuals(), true),
                egui::StrokeKind::Inside,
            );
        }
        paint(ui.painter(), rect.shrink(2.0), icon, ink);
    }
    resp
}

/// Paint `icon` into `r` (about 18 × 16 points) with `ink`.
pub fn paint(p: &egui::Painter, r: Rect, icon: Icon, ink: Ink) {
    let dim = |c: Color32| ink.col(c);
    let blue = dim(BLUE);
    let red = dim(RED);
    let navy = dim(NAVY);
    let c = r.center();
    let s = |w: f32, col: Color32| ink.stroke(w, col);
    let at = |x: f32, y: f32| pos2(r.left() + x * r.width(), r.top() + y * r.height());
    // Bold look (the default font is light): the text drawn three times, ½ point apart.
    let text = |pos: Pos2, t: &str, size: f32, col: Color32| {
        for dx in [0.0, 0.5, 1.0] {
            p.text(
                pos + vec2(dx - 0.5, 0.0),
                Align2::CENTER_CENTER,
                t,
                FontId::new(size, FontFamily::Proportional),
                col,
            );
        }
    };
    match icon {
        Icon::ZoomIn | Icon::ZoomBack => {
            let col = if icon == Icon::ZoomIn {
                blue
            } else {
                ink.grey(false)
            };
            let o = at(0.42, 0.42);
            p.circle_stroke(o, 5.0, s(1.6, col));
            p.line_segment([o + vec2(3.6, 3.6), at(0.95, 0.98)], s(2.4, col));
            p.line_segment([o - vec2(2.5, 0.0), o + vec2(2.5, 0.0)], s(1.4, red));
            if icon == Icon::ZoomIn {
                p.line_segment([o - vec2(0.0, 2.5), o + vec2(0.0, 2.5)], s(1.4, red));
            }
        }
        Icon::ZoomReset => {
            p.line_segment([at(0.2, 0.15), at(0.8, 0.85)], s(2.4, red));
            p.line_segment([at(0.8, 0.15), at(0.2, 0.85)], s(2.4, red));
        }
        Icon::Stop => {
            let col = ink.grey(true);
            p.circle_stroke(c, 6.0, s(1.6, col));
            p.line_segment([c + vec2(-4.0, 4.0), c + vec2(4.0, -4.0)], s(1.6, col));
        }
        Icon::Play => {
            p.rect_filled(
                Rect::from_min_max(at(0.12, 0.38), at(0.32, 0.62)),
                0.0,
                navy,
            );
            p.add(Shape::convex_polygon(
                vec![
                    at(0.32, 0.38),
                    at(0.58, 0.12),
                    at(0.58, 0.88),
                    at(0.32, 0.62),
                ],
                navy,
                Stroke::NONE,
            ));
            for (k, rad) in [5.0f32, 8.0].into_iter().enumerate() {
                let o = at(0.55, 0.5);
                let pts: Vec<Pos2> = (0..=8)
                    .map(|i| {
                        let a = -0.8 + 1.6 * i as f32 / 8.0;
                        o + vec2(rad * a.cos(), rad * a.sin())
                    })
                    .collect();
                p.add(Shape::line(
                    pts,
                    s(
                        1.2,
                        if k == 0 {
                            red
                        } else {
                            dim(RED.gamma_multiply(0.7))
                        },
                    ),
                ));
            }
        }
        Icon::StopPlay => {
            let col = ink.grey(true);
            p.rect_stroke(
                Rect::from_center_size(c, vec2(13.0, 13.0)),
                0.0,
                s(1.4, col),
                egui::StrokeKind::Middle,
            );
            p.rect_filled(Rect::from_center_size(c, vec2(6.0, 6.0)), 0.0, col);
        }
        Icon::KeepBand | Icon::RemoveBand => {
            let up = icon == Icon::KeepBand;
            let pts: Vec<Pos2> = (0..=16)
                .map(|i| {
                    let a = std::f32::consts::PI * i as f32 / 16.0;
                    let x = c.x - 6.5 * a.cos();
                    let y = if up {
                        c.y + 5.0 - 10.0 * a.sin()
                    } else {
                        c.y - 5.0 + 10.0 * a.sin()
                    };
                    pos2(x, y)
                })
                .collect();
            p.add(Shape::line(pts, s(2.0, blue)));
        }
        Icon::RemoveRect => {
            p.rect_stroke(
                Rect::from_center_size(c, vec2(13.0, 11.0)),
                1.0,
                s(2.0, blue),
                egui::StrokeKind::Middle,
            );
        }
        Icon::DoubleHalfWave => {
            // 本: a stem, a bar and a roof.
            p.line_segment([at(0.5, 0.08), at(0.5, 0.95)], s(1.6, blue));
            p.line_segment([at(0.18, 0.6), at(0.82, 0.6)], s(1.6, blue));
            p.line_segment([at(0.5, 0.2), at(0.2, 0.45)], s(1.6, blue));
            p.line_segment([at(0.5, 0.2), at(0.8, 0.45)], s(1.6, blue));
        }
        Icon::AmDet | Icon::ModAmDet => {
            let top = if icon == Icon::ModAmDet { 0.4 } else { 0.3 };
            p.line_segment([at(0.12, top), at(0.88, top)], s(1.6, blue));
            p.add(Shape::convex_polygon(
                vec![
                    at(0.25, top + 0.08),
                    at(0.75, top + 0.08),
                    at(0.5, top + 0.5),
                ],
                blue,
                Stroke::NONE,
            ));
            p.line_segment([at(0.5, top + 0.45), at(0.5, 0.98)], s(1.6, blue));
            if icon == Icon::ModAmDet {
                text(at(0.3, 0.14), "m", 9.0, blue);
                text(at(0.72, 0.14), "m", 9.0, blue);
            }
        }
        Icon::Derivative => {
            p.rect_stroke(
                Rect::from_center_size(c, vec2(17.0, 13.0)),
                4.0,
                s(1.2, blue),
                egui::StrokeKind::Middle,
            );
            text(c, "dT", 10.0, blue);
        }
        Icon::Spectrum => {
            // Baseline, a spectrum trace with one strong line, and the two V markers (red).
            p.line_segment([at(0.02, 0.9), at(0.98, 0.9)], s(1.0, navy));
            let pts = vec![
                at(0.2, 0.82),
                at(0.3, 0.7),
                at(0.38, 0.76),
                at(0.46, 0.5),
                at(0.5, 0.1),
                at(0.54, 0.5),
                at(0.62, 0.72),
                at(0.7, 0.66),
                at(0.8, 0.82),
            ];
            p.add(Shape::line(pts, s(1.5, blue)));
            for x in [0.1, 0.9] {
                p.line_segment([at(x, 0.05), at(x, 0.95)], s(1.4, red));
            }
        }
        Icon::Xn => {
            text(at(0.4, 0.6), "x", 15.0, blue);
            text(at(0.82, 0.22), "n", 9.0, red);
        }
        Icon::Ph => {
            text(at(0.38, 0.42), "P", 13.0, blue);
            text(at(0.75, 0.7), "h", 10.0, blue);
        }
        Icon::Acf => {
            for i in 0..6 {
                let x = 0.1 + 0.16 * i as f32;
                p.line_segment([at(x, 0.12), at(x, 0.88)], s(1.3, blue));
            }
            p.line_segment([at(0.02, 0.5), at(0.98, 0.5)], s(1.3, blue));
        }
        Icon::Ccf => {
            p.line_segment([at(0.15, 0.12), at(0.85, 0.88)], s(2.0, blue));
            p.line_segment([at(0.85, 0.12), at(0.15, 0.88)], s(2.0, blue));
            for (a, b) in [((0.85, 0.12), (-1.0, 0.0)), ((0.85, 0.88), (-1.0, 0.0))] {
                let tip = at(a.0, a.1);
                p.line_segment([tip, tip + vec2(b.0 * 4.0, 0.0)], s(1.6, blue));
            }
        }
        Icon::Aof => {
            let pts: Vec<Pos2> = (0..=20)
                .map(|i| {
                    let t = i as f32 / 20.0;
                    at(
                        0.05 + 0.9 * t,
                        0.5 - 0.35 * (t * std::f32::consts::TAU * 1.5).sin(),
                    )
                })
                .collect();
            p.add(Shape::line(pts, s(1.5, blue)));
            text(at(0.82, 0.22), "1", 8.0, red);
        }
        Icon::Ofdm => {
            // The cells sit on the button face inside a blue frame (U-12: a filled blue frame
            // under them gave the red cell 1.7:1 contrast).
            let frame = Rect::from_center_size(c, vec2(17.0, 13.0));
            p.rect_stroke(
                frame,
                1.0,
                s(1.2, dim(Color32::from_rgb(40, 80, 200))),
                egui::StrokeKind::Inside,
            );
            let cols = [
                Color32::from_rgb(230, 70, 60),
                Color32::from_rgb(70, 200, 90),
                Color32::from_rgb(250, 210, 60),
                Color32::from_rgb(90, 200, 255),
                Color32::from_rgb(250, 150, 50),
                Color32::from_rgb(200, 120, 255),
            ];
            for (k, col) in cols.iter().enumerate() {
                let (i, j) = ((k % 3) as f32, (k / 3) as f32);
                let cell = Rect::from_min_size(
                    frame.min + vec2(2.0 + i * 5.0, 3.0 + j * 4.5),
                    vec2(4.0, 3.5),
                );
                p.rect_filled(cell, 0.0, dim(*col));
            }
        }
        Icon::PhaseDet => {
            let pts = vec![
                at(0.05, 0.85),
                at(0.2, 0.85),
                at(0.2, 0.15),
                at(0.4, 0.15),
                at(0.4, 0.85),
                at(0.6, 0.85),
                at(0.6, 0.15),
                at(0.8, 0.15),
                at(0.8, 0.85),
                at(0.95, 0.85),
            ];
            p.add(Shape::line(pts, s(1.6, blue)));
        }
        Icon::Limiter => {
            // ↓ / ↑
            p.line_segment([at(0.2, 0.1), at(0.2, 0.85)], s(1.5, blue));
            p.line_segment([at(0.2, 0.85), at(0.08, 0.65)], s(1.5, blue));
            p.line_segment([at(0.2, 0.85), at(0.32, 0.65)], s(1.5, blue));
            p.line_segment([at(0.38, 0.9), at(0.62, 0.1)], s(1.2, blue));
            p.line_segment([at(0.8, 0.9), at(0.8, 0.15)], s(1.5, blue));
            p.line_segment([at(0.8, 0.15), at(0.68, 0.35)], s(1.5, blue));
            p.line_segment([at(0.8, 0.15), at(0.92, 0.35)], s(1.5, blue));
        }
        Icon::IqReal => {
            text(at(0.3, 0.3), "I", 11.0, blue);
            text(at(0.68, 0.68), "Q", 11.0, blue);
        }
        Icon::ShiftDown => {
            let pts = vec![at(0.05, 0.2), at(0.45, 0.2), at(0.45, 0.8), at(0.95, 0.8)];
            p.add(Shape::line(pts, s(1.8, blue)));
            p.line_segment([at(0.7, 0.2), at(0.7, 0.6)], s(1.2, blue));
            p.line_segment([at(0.7, 0.6), at(0.6, 0.45)], s(1.2, blue));
            p.line_segment([at(0.7, 0.6), at(0.8, 0.45)], s(1.2, blue));
        }
        Icon::ShiftDownInv => {
            let pts = vec![
                at(0.05, 0.8),
                at(0.3, 0.8),
                at(0.3, 0.2),
                at(0.7, 0.2),
                at(0.7, 0.8),
                at(0.95, 0.8),
            ];
            p.add(Shape::line(pts, s(1.8, blue)));
            p.line_segment([at(0.5, 0.35), at(0.5, 0.65)], s(1.2, red));
        }
        Icon::Invert => {
            let col = dim(Color32::from_rgb(60, 190, 120));
            for half in [0.0f32, std::f32::consts::PI] {
                let pts: Vec<Pos2> = (0..=10)
                    .map(|i| {
                        let a = half + 0.3 + 2.4 * i as f32 / 10.0;
                        c + vec2(6.0 * a.cos(), 6.0 * a.sin())
                    })
                    .collect();
                let end = *pts.last().expect("non-empty");
                p.add(Shape::line(pts, s(2.0, col)));
                let a = half + 2.7;
                let dir = vec2(-a.sin(), a.cos());
                let nrm = vec2(a.cos(), a.sin());
                p.add(Shape::convex_polygon(
                    vec![end + dir * 3.5, end + nrm * 3.0, end - nrm * 3.0],
                    col,
                    Stroke::NONE,
                ));
            }
        }
        Icon::Copy => {
            let back = Rect::from_min_size(at(0.1, 0.05), vec2(9.0, 11.0));
            let front = Rect::from_min_size(at(0.4, 0.3), vec2(9.0, 11.0));
            for (rr, col) in [(back, navy), (front, blue)] {
                p.rect_filled(rr, 0.0, col.gamma_multiply(0.35));
                p.rect_stroke(rr, 0.0, s(1.2, col), egui::StrokeKind::Middle);
            }
        }
        Icon::Resample => text(c, "R", 15.0, blue),
        Icon::Shift => {
            text(c, "S", 15.0, blue);
        }
        Icon::ShiftResample => {
            let pts = vec![at(0.05, 0.15), at(0.3, 0.15), at(0.3, 0.85), at(0.5, 0.85)];
            p.add(Shape::line(pts, s(1.6, blue)));
            text(at(0.76, 0.5), "R", 12.0, blue);
        }
        Icon::RemoveDc => {
            text(c, "DC", 11.0, blue);
            p.line_segment([at(0.1, 0.9), at(0.9, 0.1)], s(1.6, red));
        }
        Icon::Stn => {
            text(at(0.4, 0.58), "St", 13.0, blue);
            text(at(0.88, 0.2), "n", 9.0, blue);
        }
        Icon::Back => {
            // ↩: a hook from the lower right up and round to an arrow head pointing left.
            let (cx, cy, rad) = (r.left() + 0.62 * r.width(), r.top() + 0.5 * r.height(), 4.5);
            let mut pts = vec![pos2(cx - 3.0, cy + rad)];
            pts.extend((0..=10).map(|i| {
                let a = std::f32::consts::FRAC_PI_2 - std::f32::consts::PI * i as f32 / 10.0;
                pos2(cx + rad * a.cos(), cy + rad * a.sin())
            }));
            pts.push(at(0.3, 0.5 - rad / r.height()));
            let tip = at(0.12, 0.5 - rad / r.height());
            p.add(Shape::line(pts, s(1.8, blue)));
            p.add(Shape::convex_polygon(
                vec![tip, tip + vec2(5.0, -3.5), tip + vec2(5.0, 3.5)],
                blue,
                Stroke::NONE,
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every icon paints something inside its rectangle, enabled and disabled.
    #[test]
    fn every_icon_paints_inside_its_rect() {
        let ctx = egui::Context::default();
        let r = Rect::from_min_size(pos2(10.0, 10.0), vec2(18.0, 16.0));
        let count = |icon: Option<Icon>, enabled: bool| {
            let out = ctx.run_ui(egui::RawInput::default(), |ui| {
                if let Some(icon) = icon {
                    let ink = Ink {
                        enabled,
                        dark: true,
                        bright: false,
                    };
                    paint(&ui.painter_at(r.expand(4.0)), r, icon, ink);
                }
            });
            let n = out.shapes.len();
            out.drop_without_applying_deltas();
            n
        };
        let base = count(None, true);
        for icon in Icon::ALL {
            for enabled in [true, false] {
                assert!(
                    count(Some(icon), enabled) > base,
                    "{icon:?} painted nothing"
                );
            }
        }
        // No duplicates in ALL.
        let set: std::collections::HashSet<_> = Icon::ALL.iter().collect();
        assert_eq!(set.len(), Icon::ALL.len());
    }
}
