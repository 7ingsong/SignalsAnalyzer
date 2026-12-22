//! Tester, P-61 refactor: the O-44 constellation boxes of the OFDM window draw exactly as
//! before the point drawing moved to `point_style` (shared with the PhasePlane). The
//! reference is the pre-P-61 `ofdm_view::draw_points` (commit f17193f), copied verbatim;
//! every style × size (0…6, so the clamp too) × Connect over several point sets must paint
//! the same shapes with the same clip rectangles. OFDM sessions written before P-61 load
//! unchanged.

use super::*;
use eframe::egui::{Pos2, Rect, Stroke, Vec2};

/// The O-44 drawing as of f17193f (before P-61), verbatim.
fn reference_draw_points(
    painter: &egui::Painter,
    rect: Rect,
    range: f32,
    pts: &[Complex32],
    style: ConstStyle,
) {
    let colour = Color32::from_rgb(120, 230, 255);
    let to = |z: &Complex32| {
        Pos2::new(
            rect.center().x + z.re / range * rect.width() / 2.0,
            rect.center().y - z.im / range * rect.height() / 2.0,
        )
    };
    let size = f32::from(style.size.clamp(1, 5));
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

fn paint(mut f: impl FnMut(&egui::Painter)) -> Vec<String> {
    let ctx = egui::Context::default();
    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| f(ui.painter()));
    out.textures_delta.clear();
    out.shapes
        .iter()
        .map(|c| format!("{:?} @ {:?}", c.shape, c.clip_rect))
        .collect()
}

/// Same shapes, same order, same clip rectangles as before the refactor.
#[test]
fn o44p61t_ofdm_boxes_draw_as_before() {
    let rect = Rect::from_min_size(Pos2::new(37.0, 51.0), Vec2::new(180.0, 160.0));
    let qpsk: Vec<Complex32> = (0..400)
        .map(|k| {
            let a = std::f32::consts::FRAC_PI_4 + std::f32::consts::FRAC_PI_2 * (k % 4) as f32;
            Complex32::from_polar(1.0 + 0.03 * ((k * 7 % 11) as f32 - 5.0), a)
        })
        .collect();
    let far: Vec<Complex32> = vec![
        Complex32::new(0.0, 0.0),
        Complex32::new(50.0, -40.0),
        Complex32::new(-1e6, 1e6),
        Complex32::new(0.5, 0.5),
    ];
    let sets: [(&str, Vec<Complex32>); 4] = [
        ("empty", Vec::new()),
        ("one", vec![Complex32::new(0.3, -0.7)]),
        ("qpsk", qpsk),
        ("far", far),
    ];
    let mut checked = 0;
    for (what, pts) in &sets {
        for range in [1.8f32, 0.4] {
            // Density: the boxes paint the density image and never call `draw_points`
            // (`OfdmWin` checks the style first), so only the shape styles are compared.
            // (The old function drew the connecting line even for Density with Connect on;
            // the shared one draws nothing — unreachable from the OFDM window.)
            for (st, _) in PointStyle::ALL.into_iter().skip(1) {
                for size in 0..=6u8 {
                    for connect in [false, true] {
                        let cs = ConstStyle {
                            style: st,
                            size,
                            connect,
                        };
                        let new = paint(|p| draw_points(p, rect, range, pts, cs));
                        let old = paint(|p| reference_draw_points(p, rect, range, pts, cs));
                        assert_eq!(new, old, "{what} range {range} {cs:?}");
                        checked += 1;
                    }
                }
            }
        }
    }
    assert_eq!(checked, 4 * 2 * 4 * 7 * 2);
}

/// An OFDM session written before P-61 (the `const_style` field as O-44 saved it) loads
/// into the same style; the type moved, the JSON did not change.
#[test]
fn o44p61t_old_ofdm_session_json_loads() {
    let cs: ConstStyle =
        serde_json::from_str(r#"{"style":"Cross","size":3,"connect":true}"#).unwrap();
    assert_eq!(
        cs,
        ConstStyle {
            style: PointStyle::Cross,
            size: 3,
            connect: true
        }
    );
    for (st, _) in PointStyle::ALL {
        let name = format!("{st:?}");
        let j = serde_json::to_string(&ConstStyle {
            style: st,
            size: 2,
            connect: false,
        })
        .unwrap();
        assert_eq!(
            j,
            format!(r#"{{"style":"{name}","size":2,"connect":false}}"#)
        );
    }
    // A whole OfdmState JSON with an O-44 const_style round-trips through the new type.
    let mut h = super::o33t_tester_tests::window();
    let mut v = serde_json::to_value(h.w.session_state()).unwrap();
    v["const_style"] = serde_json::json!({"style": "Circle", "size": 4, "connect": false});
    let st: OfdmState = serde_json::from_value(v).unwrap();
    h.w.restore_session(&st);
    assert_eq!(
        h.w.const_style,
        ConstStyle {
            style: PointStyle::Circle,
            size: 4,
            connect: false
        }
    );
}
