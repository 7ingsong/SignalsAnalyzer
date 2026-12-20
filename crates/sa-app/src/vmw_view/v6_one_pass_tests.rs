//! V-5 / V-6: opening VMW builds its raster once. The colour strip reserves room for its
//! labels before the first raster ([`color_strip::values_reserve`]), so the display unit
//! chosen from that raster does not widen the strip and shrink the raster (which cost two
//! more raster passes: 1454 → 1437 → 1434 columns).

use super::*;
use crate::ui_kit::harness::Harness;
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

/// Open VMW on `s` and draw frames until the raster is settled and shown with its strip
/// for several frames in a row (a strip that widens after the first raster starts another
/// job); returns the panel.
fn open_and_settle(name: &str, s: &Signal, comp: usize, hz: bool, size: egui::Vec2) -> VmwPanel {
    let mut p = VmwPanel::new(1, s, comp, Some(0.02), 0.0);
    p.set_hz_units(hz);
    let mut h = Harness::new();
    h.size = size;
    let marks = VmwMarkers::default();
    let t0 = Instant::now();
    let mut calm = 0;
    while calm < 6 {
        h.frame(Vec::new(), &mut |ui| {
            p.ui(ui, None, marks, true);
        });
        if p.is_settled() && p.tex_key.is_some_and(|k| Some(k.0) == p.strip_key) {
            calm += 1;
        } else {
            calm = 0;
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(t0.elapsed().as_secs() < 30, "{name}: raster job");
    }
    eprintln!(
        "{name}: {} raster job(s), strip {}",
        p.raster_jobs, p.strip_w
    );
    p
}

fn assert_one_pass(s: &Signal, comp: usize, hz: bool) {
    assert_one_pass_at(s, comp, hz, egui::vec2(1600.0, 1000.0));
}

fn assert_one_pass_at(s: &Signal, comp: usize, hz: bool, size: egui::Vec2) {
    let name = format!("{} at {size:?}", s.info.source);
    let p = open_and_settle(&name, s, comp, hz, size);
    assert_eq!(
        p.raster_jobs, 1,
        "{name}: raster jobs from opening until settled"
    );
    // The one raster is the one shown: as wide as the raster's rectangle.
    let r = p.raster.as_ref().unwrap();
    assert_eq!(r.key.width, p.last_rect.width() as usize, "{name}");
    // The strip is still wide enough for its labels (V-6 readable).
    assert!(
        p.strip_w >= p.strip.needed_width(),
        "{name}: strip {} < labels {}",
        p.strip_w,
        p.strip.needed_width()
    );
    assert!(p.disp.is_some(), "{name}: display unit chosen");
}

/// A phase-detector output (values in Hz): FSK at 1500 ± 85 Hz with a little noise, and a
/// steady carrier (a flat raster far from zero: the longest labels).
#[test]
fn v6_one_raster_pass_on_a_phase_detector_source() {
    let mut seed = 1u32;
    let mut noise = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let fsk: Vec<f32> = (0..40_000)
        .map(|k| 1500.0 + if (k / 80) % 3 == 0 { 85.0 } else { -85.0 } + noise())
        .collect();
    assert_one_pass(&Signal::new(fsk.into(), SR, "fsk_hz"), 0, true);
    let flat: Vec<f32> = (0..40_000)
        .map(|k| 1500.0 + if k % 7 == 0 { 1.5e-4 } else { 0.0 })
        .collect();
    assert_one_pass(&Signal::new(flat.into(), SR, "carrier_hz"), 0, true);
    let neg: Vec<f32> = (0..40_000)
        .map(|k| -1500.0 + if k % 7 == 0 { 1.5e-4 } else { 0.0 })
        .collect();
    assert_one_pass(&Signal::new(neg.into(), SR, "carrier_neg_hz"), 0, true);
    let high: Vec<f32> = (0..40_000)
        .map(|k| 12_000.0 + if k % 5 == 0 { 1.2e-3 } else { 0.0 })
        .collect();
    assert_one_pass(&Signal::new(high.into(), SR, "carrier_12k_hz"), 0, true);
    let low: Vec<f32> = (0..40_000)
        .map(|k| -12_000.0 + 3.0 * noise() + if (k / 50) % 2 == 0 { 40.0 } else { 0.0 })
        .collect();
    assert_one_pass(&Signal::new(low.into(), SR, "negative_hz"), 0, true);
}

/// Plain real records: keyed ±1, a quiet one (1e-4) with an offset, 16-bit scale values.
#[test]
fn v6_one_raster_pass_on_a_real_source() {
    let keyed: Vec<f32> = (0..40_000)
        .map(|k| if (k / 100) % 3 == 0 { 1.0 } else { -1.0 })
        .collect();
    assert_one_pass(&Signal::new(keyed.into(), SR, "keyed"), 0, false);
    let quiet: Vec<f32> = (0..40_000)
        .map(|k| 3e-4 + 1e-4 * (k as f32 * 0.37).sin())
        .collect();
    assert_one_pass(&Signal::new(quiet.into(), SR, "quiet"), 0, false);
    let pcm: Vec<f32> = (0..40_000)
        .map(|k| (20_000.0 * (k as f32 * 0.05).sin()).round())
        .collect();
    assert_one_pass(&Signal::new(pcm.into(), SR, "pcm16"), 0, false);
}

/// A tall panel (finer ticks: one more decimal on the labels) and a short one: the reserve
/// still fits the labels, one raster pass.
#[test]
fn v6_one_raster_pass_on_a_tall_and_a_short_panel() {
    let flat: Vec<f32> = (0..40_000)
        .map(|k| 1500.0 + if k % 7 == 0 { 1.5e-4 } else { 0.0 })
        .collect();
    let s = Signal::new(flat.into(), SR, "carrier_hz");
    let quiet: Vec<f32> = (0..40_000)
        .map(|k| 3e-4 + 1e-4 * (k as f32 * 0.37).sin())
        .collect();
    let q = Signal::new(quiet.into(), SR, "quiet");
    for size in [egui::vec2(1600.0, 2400.0), egui::vec2(1600.0, 420.0)] {
        assert_one_pass_at(&s, 0, true, size);
        assert_one_pass_at(&q, 0, false, size);
    }
}
