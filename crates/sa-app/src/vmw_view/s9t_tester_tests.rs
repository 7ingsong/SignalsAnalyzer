//! Tester's tests of S-9 in the VMW colour strip: a Bipolar drag of Top, Bottom or both lines
//! over many frames (the pointer goes out and back, rests, crosses the centre), with the
//! release frame; every frame keeps the levels symmetric about the centre at the press (zero
//! on a signed raster, the plain midpoint on an unsigned one), Both shifts the centre with a
//! constant range; a second drag measures from its own press. Another palette moves only the
//! dragged line. Default palette (U-35) of a new panel.

use super::*;
use crate::ui_kit::harness::Harness;
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, pos2};

const SR: f64 = 8000.0;

fn keyed_between(n: usize, lo: f32, hi: f32) -> Signal {
    let x: Vec<f32> = (0..n)
        .map(|k| if (k / 100) % 3 == 0 { hi } else { lo })
        .collect();
    Signal::new(x.into(), SR, "keyed")
}

fn settle(h: &mut Harness, p: &mut VmwPanel, marks: VmwMarkers) {
    let t0 = std::time::Instant::now();
    loop {
        h.frame(Vec::new(), &mut |ui| {
            p.ui(ui, None, marks, true);
        });
        if p.is_settled() && p.tex_key.is_some_and(|k| Some(k.0) == p.strip_key) {
            break;
        }
        assert!(t0.elapsed().as_secs() < 30, "raster job");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    h.frame(Vec::new(), &mut |ui| {
        p.ui(ui, None, marks, true);
    });
}

fn strip_rects(p: &VmwPanel) -> (egui::Rect, f32, f32) {
    let r = p.raster_rect();
    let left = r.right() + ui_kit::BAR + color_strip::STRIP_GAP;
    let rect = egui::Rect::from_min_max(pos2(left, r.top()), pos2(left + p.strip_w, r.bottom()));
    (rect, rect.top() + 18.0 + 6.0 + 4.0, rect.bottom() - 4.0)
}

/// The screen y of level `v` on the strip (after a line drag the strip keeps the axis of the
/// press, `strip.axis`; before, the default axis follows the levels).
fn y_of(p: &VmwPanel, v: f32) -> f32 {
    let (_, top_y, bot_y) = strip_rects(p);
    let ax = p.strip.axis.or(p.strip.fallback).unwrap();
    let (k, o) = p.disp.unwrap();
    ax.y(((f64::from(v) - o) * f64::from(k)) as f32, top_y, bot_y)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Which {
    Top,
    Bottom,
    Band,
}

/// Drag `which` along the offsets `path` (points, relative to the press), one frame each, then
/// a resting frame, the release frame and one more. `check(levels)` after every frame.
fn drag_path(
    h: &mut Harness,
    p: &mut VmwPanel,
    marks: VmwMarkers,
    which: Which,
    path: &[f32],
    check: &mut dyn FnMut(usize, (f32, f32)),
) {
    let ((b, t), _) = p.levels();
    let (strip, ..) = strip_rects(p);
    let y = match which {
        Which::Top => y_of(p, t),
        Which::Bottom => y_of(p, b),
        Which::Band => 0.5 * (y_of(p, t) + y_of(p, b)),
    };
    let from = pos2(strip.center().x, y);
    let btn = |pos: Pos2, pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    let mut evs = vec![vec![Event::PointerMoved(from)], vec![btn(from, true)]];
    for &dy in path {
        evs.push(vec![Event::PointerMoved(from + egui::vec2(0.0, dy))]);
    }
    let end = from + egui::vec2(0.0, *path.last().unwrap_or(&0.0));
    evs.push(Vec::new());
    evs.push(vec![btn(end, false)]);
    evs.push(Vec::new());
    for (i, ev) in evs.into_iter().enumerate() {
        h.frame(ev, &mut |ui| {
            p.ui(ui, None, marks, true);
        });
        check(i, p.levels().0);
    }
}

/// A path out and back with rests: 40 frames, sign changes, a few repeated positions.
fn wobbly(amp: f32) -> Vec<f32> {
    (1..=40)
        .map(|i| {
            let x = i as f32 / 40.0;
            let v = amp * (x * 1.7 * std::f32::consts::PI).sin();
            // A rest every 7 frames (the same position twice).
            if i % 7 == 0 {
                amp * ((i - 1) as f32 / 40.0 * 1.7 * std::f32::consts::PI).sin()
            } else {
                v
            }
        })
        .collect()
}

#[test]
fn signed_raster_drag_symmetric_every_frame_top_bottom_band() {
    let marks = VmwMarkers::default();
    let s = keyed_between(40_000, -1.0, 3.0);
    for which in [Which::Top, Which::Bottom, Which::Band] {
        let mut p = VmwPanel::new(1, &s, 0, Some(0.05), 0.0);
        p.apply_kv("palette", "bipolar");
        let mut h = Harness::new();
        settle(&mut h, &mut p, marks);
        let ((b0, t0), auto) = p.levels();
        assert!(auto && (b0 + 3.0).abs() < 1e-3 && (t0 - 3.0).abs() < 1e-3);
        let mut moved = 0usize;
        let mut last = (b0, t0);
        drag_path(
            &mut h,
            &mut p,
            marks,
            which,
            &wobbly(35.0),
            &mut |i, (b, t)| {
                if (b, t) != (b0, t0) {
                    moved += 1;
                }
                assert!(t >= b, "{which:?} frame {i}: inverted {b} {t}");
                match which {
                    Which::Band => assert!(
                        ((t - b) - (t0 - b0)).abs() < 1e-3,
                        "{which:?} frame {i}: range kept, {b} {t}"
                    ),
                    _ => assert!(
                        (b + t).abs() < 1e-4,
                        "{which:?} frame {i}: not symmetric about 0: {b} {t}"
                    ),
                }
                last = (b, t);
            },
        );
        assert!(
            moved > 20,
            "{which:?}: the drag moved the levels ({moved} frames)"
        );
        // After the release the levels stay where the drag left them, manual.
        let ((b, t), auto) = p.levels();
        assert!(!auto && (b, t) == last, "{which:?}");
        for _ in 0..3 {
            h.frame(Vec::new(), &mut |ui| {
                p.ui(ui, None, marks, true);
            });
        }
        assert_eq!(p.levels().0, last, "{which:?}: no snap back");
        if which != Which::Band {
            // A second drag from these levels, measured from its own press.
            let press = p.levels().0;
            drag_path(
                &mut h,
                &mut p,
                marks,
                which,
                &[-5.0, -10.0, -15.0, -20.0],
                &mut |i, (b, t)| {
                    assert!(
                        (b + t).abs() < 1e-4,
                        "{which:?} 2nd drag frame {i}: {b} {t}"
                    );
                },
            );
            let (b, t) = p.levels().0;
            assert_ne!((b, t), press, "{which:?}: the second drag moved");
            // Dragging up widens a Top drag, narrows a Bottom drag.
            match which {
                Which::Top => assert!(t > press.1, "{t} vs {}", press.1),
                _ => assert!(t < press.1, "{t} vs {}", press.1),
            }
        }
    }
}

/// An unsigned raster (1 … 3): Bipolar keeps the plain levels; a line drag mirrors the other
/// about the centre at the press (2), every frame; dragged past the centre the levels collapse
/// onto it without inverting or panicking.
#[test]
fn unsigned_raster_mirrors_about_the_press_centre() {
    let marks = VmwMarkers::default();
    // (1 … 3) and an absolute-Hz-like raster (1450 … 1550, a real record's phase detector).
    for (lo, hi, which) in [
        (1.0f32, 3.0f32, Which::Top),
        (1.0, 3.0, Which::Bottom),
        (1450.0, 1550.0, Which::Top),
    ] {
        let s = keyed_between(40_000, lo, hi);
        let mut p = VmwPanel::new(1, &s, 0, Some(0.05), 0.0);
        p.apply_kv("palette", "bipolar");
        let mut h = Harness::new();
        settle(&mut h, &mut p, marks);
        let ((b0, t0), _) = p.levels();
        assert!(
            (b0 - lo).abs() < 1e-3 && (t0 - hi).abs() < 1e-3,
            "{b0} {t0}"
        );
        let c = 0.5 * (b0 + t0);
        // Out (widen) and back past the centre (the strip is ~ 800 pt tall).
        let dir = if which == Which::Top { -1.0 } else { 1.0 };
        let path: Vec<f32> = (1..=30)
            .map(|i| {
                dir * if i <= 10 {
                    4.0 * i as f32
                } else {
                    40.0 - 25.0 * (i - 10) as f32
                }
            })
            .collect();
        drag_path(&mut h, &mut p, marks, which, &path, &mut |i, (b, t)| {
            assert!(t >= b, "{which:?} frame {i}: inverted {b} {t}");
            assert!(
                (0.5 * (b + t) - c).abs() < 1e-3,
                "{which:?} frame {i}: centre {} not {c}",
                0.5 * (b + t)
            );
        });
        let (b, t) = p.levels().0;
        eprintln!("{lo}…{hi} {which:?} dragged past the centre: levels {b} {t}");
        assert!(
            t - b < 0.01 * (hi - lo),
            "{which:?}: collapsed onto the centre, {b} {t}"
        );
        // The raster still colours finite values without panicking.
        for v in [0.0, lo, c, hi, 2.0 * hi] {
            let _ = p.colour_of(v);
        }
        h.frame(Vec::new(), &mut |ui| {
            p.ui(ui, None, marks, true);
        });
    }
}

/// Not Bipolar: a Top drag moves only Top (the mirror is Bipolar's alone).
#[test]
fn other_palettes_move_only_the_dragged_line() {
    let marks = VmwMarkers::default();
    let s = keyed_between(40_000, -1.0, 3.0);
    for pal in ["viridis", "sa-red"] {
        let mut p = VmwPanel::new(1, &s, 0, Some(0.05), 0.0);
        p.apply_kv("palette", pal);
        let mut h = Harness::new();
        settle(&mut h, &mut p, marks);
        let ((b0, t0), _) = p.levels();
        drag_path(
            &mut h,
            &mut p,
            marks,
            Which::Top,
            &[10.0, 20.0, 30.0],
            &mut |i, (b, _)| assert!((b - b0).abs() < 1e-4, "{pal} frame {i}: Bottom moved {b}"),
        );
        assert!(p.levels().0.1 < t0, "{pal}: Top dragged down");
    }
}

/// U-35: a new panel takes the VMW default at construction; a later default change leaves it;
/// an explicit `palette` choice wins over the default.
#[test]
fn vmw_default_applies_at_construction_only() {
    let s = keyed_between(16_000, -1.0, 1.0);
    crate::palette_defaults::set_vmw(Some(Palette::Bipolar));
    let mut p = VmwPanel::new(1, &s, 0, Some(0.05), 0.0);
    assert_eq!(p.palette(), Palette::Bipolar);
    crate::palette_defaults::set_vmw(Some(Palette::Inferno));
    assert_eq!(p.palette(), Palette::Bipolar, "an open panel keeps its own");
    p.apply_kv("palette", "viridis");
    let q = VmwPanel::new(2, &s, 0, Some(0.05), 0.0);
    assert_eq!(q.palette(), Palette::Inferno);
    assert_eq!(p.palette(), Palette::Viridis, "explicit choice kept");
    crate::palette_defaults::set_vmw(None);
    let r = VmwPanel::new(3, &s, 0, Some(0.05), 0.0);
    assert_eq!(r.palette(), Palette::SaVmwRed, "Auto (SA): V-14");
}
