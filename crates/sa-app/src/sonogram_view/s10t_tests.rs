//! Tester's tests of S-10 (GitHub #45) on the sonogram window (headless egui frames of
//! [`SonogramView::ui`], the tile model running for real):
//!
//! * PSD automatic levels: Top in dB/Hz of white noise stays put (±1.5 dB) when SizeFFT or
//!   WinF change, sits 35…45 dB over the analytic floor, real and I/Q; SA's Top moves;
//! * switching the Scale with automatic levels recomputes Top on the new scale; with a fixed
//!   Top the dBFS level the picture gets is unchanged (also with Avg ≠ 1); with ALC the Top
//!   stays relative, and a fixed Top switched while ALC was on keeps its level when ALC goes
//!   off again;
//! * the colour strip on PSD: default axis around Top / Bottom in dB/Hz, PSD tooltips, the
//!   histogram in dB/Hz around the floor; ALC: no PSD axis;
//! * the cursor readout in dB/Hz: real DC / Nyquist +3.01 dB only on those bins (a real DC
//!   record reads its one-sided density), never on I/Q;
//! * Avg through the toolbar path starts a new tile generation and keeps the PSD constant;
//!   `--scale psd --avg 8` start-up options; Undo-style `set_settings` between PSD and SA.

use super::*;
use crate::ui_kit::harness::Harness;

struct Win {
    h: Harness,
    v: SonogramView,
    sig: Signal,
    ov: Overview,
}

impl Win {
    fn new(samples: sa_core::Samples, sr: f64) -> Win {
        let sig = Signal::new(samples, sr, "s10t");
        let mut h = Harness::new();
        // Tall enough for 2049 rows of SizeFFT 4096 without max-pooling the bins (pooling
        // lifts a noise floor, a display LOD effect outside S-10's floor rule).
        h.size = egui::vec2(1600.0, 2600.0);
        let v = SonogramView::new(1, sig.samples.clone(), sig.info.clone(), &h.ctx);
        let ov = crate::overview::compute(&sig.samples, sr, crate::overview::DEFAULT_BUCKETS);
        Win { h, v, sig, ov }
    }

    fn frame(&mut self) {
        let (v, sig, ov) = (&mut self.v, &self.sig, &self.ov);
        self.h.frame(vec![], &mut |ui| {
            let mut sel = Selection::default();
            let _ = v.ui(ui, &mut sel, sig, ov, false, None, &Shared::default());
        });
    }

    /// Frames until the tiles are complete and the automatic levels are computed.
    fn settle(&mut self) {
        let t0 = std::time::Instant::now();
        loop {
            self.frame();
            if self.v.is_settled() && self.v.level_done && !self.v.level_pending {
                // A few more frames: the hysteresis / debounce of the levels.
                for _ in 0..4 {
                    self.frame();
                }
                return;
            }
            assert!(
                t0.elapsed() < std::time::Duration::from_secs(60),
                "the sonogram did not settle"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// Apply toolbar fields changed outside a frame as the end of a frame does when a combo
    /// changed them during it (a new generation, the level factors).
    fn apply(&mut self) {
        let p = self.v.params();
        if p != self.v.model.layout().params {
            self.v.model.set_params(p).unwrap();
            self.v.update_level_k();
            self.v.model.resume();
        }
    }

    /// SizeFFT / Shear / WinF as the toolbar would set them.
    fn stft(&mut self, fft: usize, window: WindowKind) {
        self.v.fft_size = fft;
        self.v.hop = fft;
        self.v.hop_ratio = Some(1);
        self.v.window = window;
        self.apply();
        self.settle();
    }
}

fn noise(sr: f64, secs: f64, sigma: f64, complex: bool) -> sa_core::Samples {
    sa_gen::white_noise((sr * secs) as usize, sigma, complex, 77)
}

#[test]
fn psd_auto_top_does_not_move_with_sizefft_or_winf() {
    let sr = 8000.0;
    let sigma = 0.05f64;
    for complex in [false, true] {
        let floor = if complex {
            10.0 * (sigma * sigma / sr).log10()
        } else {
            10.0 * (2.0 * sigma * sigma / sr).log10()
        } as f32;
        let mut w = Win::new(noise(sr, 20.0, sigma, complex), sr);
        w.v.set_scale(SonoScale::Psd);
        let mut tops = Vec::new();
        for (fft, win) in [
            (1024usize, WindowKind::Kaiser { beta: 8.0 }),
            (256, WindowKind::Kaiser { beta: 8.0 }),
            (4096, WindowKind::Kaiser { beta: 8.0 }),
            (1024, WindowKind::Rectangular),
            (1024, WindowKind::BlackmanHarris),
        ] {
            w.stft(fft, win);
            assert!(w.v.auto_level);
            let top = w.v.map.top_db;
            println!(
                "complex {complex} N {fft} {}: Top {top:.2} dB/Hz, Image {:.1} (floor {floor:.1})",
                win.name(),
                w.v.map.range_db
            );
            // Top 35…45 dB over the floor; the floor 6 dB above Bottom (range ≥ 30 dB).
            assert!(
                (floor + 33.0..floor + 47.0).contains(&top),
                "complex {complex} N {fft} {}: Top {top} vs floor {floor}",
                win.name()
            );
            tops.push(top);
        }
        let (lo, hi) = tops
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), &t| (a.min(t), b.max(t)));
        // 1.6 dB: the automatic levels' hysteresis (1.5 dB) keeps a Top that moved less.
        assert!(hi - lo < 1.6, "complex {complex}: PSD Tops {tops:?}");
        // SA's scale: Top moves by about 3 dB per SizeFFT doubling (12 dB from 256 to 4096).
        w.v.set_scale(SonoScale::Sa);
        w.stft(256, WindowKind::Kaiser { beta: 8.0 });
        let a = w.v.map.top_db;
        w.stft(4096, WindowKind::Kaiser { beta: 8.0 });
        let b = w.v.map.top_db;
        assert!(a - b > 6.0, "complex {complex}: SA Top {a} vs {b}");
    }
}

#[test]
fn scale_switch_with_auto_levels_recomputes_top_and_strip() {
    let sr = 8000.0;
    let sigma = 0.05f64;
    let mut w = Win::new(noise(sr, 10.0, sigma, false), sr);
    w.settle();
    let sa_top = w.v.map.top_db;
    assert!(sa_top > 0.0, "SA Top {sa_top}");
    assert!(w.v.strip.fallback.is_none() && w.v.strip.tips.is_none());
    w.v.set_scale(SonoScale::Psd);
    w.settle();
    let floor = 10.0 * (2.0 * sigma * sigma / sr).log10() as f32;
    let top = w.v.map.top_db;
    assert!(
        (floor + 33.0..floor + 47.0).contains(&top),
        "PSD Top {top} (floor {floor})"
    );
    // The strip: PSD axis around Bottom − 5 … Top + 5 on 10 dB steps, PSD tooltips.
    let ax = w.v.strip.fallback.expect("PSD axis");
    assert!(
        ax.lo <= w.v.map.bottom() - 5.0 && ax.hi >= top + 5.0,
        "{ax:?} vs {:?}",
        w.v.map
    );
    assert_eq!(ax.lo % 10.0, 0.0);
    assert_eq!(ax.hi % 10.0, 0.0);
    assert_eq!(w.v.strip.tips, Some(color_strip::PSD_TIPS));
    // The histogram in dB/Hz: its mode within a few dB of the noise floor (the median of the
    // dB values of exponential power lies ≈ 1.6 dB under the mean).
    let hist = w.v.strip.hist.clone().expect("histogram");
    let mode = hist
        .counts
        .iter()
        .enumerate()
        .max_by_key(|(_, c)| **c)
        .unwrap()
        .0;
    let mode_db = hist.lo_db + (mode as f32 + 0.5) * hist.bin_db;
    assert!(
        (mode_db - floor).abs() < 5.0,
        "histogram mode {mode_db} dB/Hz vs floor {floor}"
    );
    // Back to SA: the automatic Top on SA's scale again.
    w.v.set_scale(SonoScale::Sa);
    w.settle();
    assert!(
        (w.v.map.top_db - sa_top).abs() < 0.5,
        "SA Top {} vs {sa_top}",
        w.v.map.top_db
    );
    assert!(w.v.strip.fallback.is_none());
    let hist = w.v.strip.hist.clone().unwrap();
    assert!(hist.lo_db > -5.0, "SA histogram from {}", hist.lo_db);
}

#[test]
fn fixed_top_keeps_the_picture_through_scale_switches_and_avg() {
    let sr = 48_000.0;
    let mut w = Win::new(noise(sr, 3.0, 0.02, true), sr);
    w.settle();
    for avg in [1usize, 4] {
        w.v.avg = avg;
        w.v.fft_size = 2048;
        w.v.hop = 512;
        w.v.hop_ratio = Some(4);
        w.apply();
        w.settle();
        w.v.set_scale(SonoScale::Sa);
        w.v.auto_level = false;
        w.v.range_auto = false;
        w.v.map.top_db = 55.0;
        w.v.map.range_db = 40.0;
        let (m0, k0) = w.v.render_map();
        let dbfs = sa_dsp::level::dbfs_from_sa_level(m0.top_db, k0);
        w.v.set_scale(SonoScale::Psd);
        w.frame();
        let (m1, k1) = w.v.render_map();
        assert_eq!(k1, 0.0);
        assert!(
            (m1.top_db - dbfs).abs() < 1e-3,
            "Avg {avg}: PSD picture Top {} dBFS vs SA's {dbfs}",
            m1.top_db
        );
        assert_eq!(m1.range_db, 40.0);
        assert!(!w.v.auto_level, "a fixed Top stays fixed");
        // The PSD constant does not depend on Avg.
        let p = w.v.params();
        let want_off = sa_dsp::level::psd_offset_db(
            &StftParams { avg: 1, ..p },
            sa_core::SignalKind::Complex,
            sr,
        ) as f32;
        assert!((w.v.psd_off - want_off).abs() < 1e-6);
        assert!((w.v.map.top_db - (dbfs + want_off)).abs() < 1e-3);
        w.v.set_scale(SonoScale::Sa);
        assert!((w.v.map.top_db - 55.0).abs() < 0.01, "{}", w.v.map.top_db);
    }
}

/// ALC: Top is relative to each column's peak on both scales; the PSD picture is the dBFS ALC
/// (k = 0). A fixed Top switched to the other scale while ALC was on must keep its level when
/// ALC is turned off again.
#[test]
fn alc_and_scale_switch() {
    let sr = 8000.0;
    let mut w = Win::new(sa_gen::tone(sr, 40_000, 1000.0, 0.5, 0.0), sr);
    w.settle();
    w.v.auto_level = false;
    w.v.range_auto = false;
    w.v.map.top_db = 60.0;
    w.v.map.range_db = 50.0;
    let dbfs = sa_dsp::level::dbfs_from_sa_level(60.0, w.v.level_k);
    w.v.map.alc = true;
    w.v.set_scale(SonoScale::Psd);
    let (m, k) = w.v.render_map();
    assert!(m.alc && k == 0.0);
    assert_eq!(m.top(), 0.0, "ALC Top is relative");
    w.frame();
    assert!(w.v.strip.fallback.is_none(), "no dB/Hz axis with ALC");
    assert_eq!(w.v.strip.tips, Some(color_strip::PSD_TIPS));
    // ALC off again (the toolbar's check box / Command::ToggleAlc).
    w.v.map.alc = false;
    let (m, _) = w.v.render_map();
    assert!(
        (m.top_db - dbfs).abs() < 0.01,
        "after ALC off on PSD the picture's Top is {} dBFS, was {dbfs} dBFS on SA (Top {} dB/Hz)",
        m.top_db,
        w.v.map.top_db
    );
}

#[test]
fn readout_dc_nyquist_correction_real_only() {
    let sr = 8000.0;
    let n = 1024usize;
    let df = sr / n as f64;
    // Real DC record of amplitude A: the readout at 0 Hz is its one-sided density
    // A²(Σw)²/(fs·Σw²); at 1.5 kHz digital silence reads the floor.
    let a = 0.25f64;
    let dc: sa_core::Samples = vec![a as f32; 40_000].into();
    let mut w = Win::new(dc, sr);
    w.v.set_scale(SonoScale::Psd);
    w.settle();
    let p = w.v.params();
    let win = sa_dsp::Window::new_symmetric(p.window, n);
    let sum_sq: f64 = win.coeffs.iter().map(|c| c * c).sum();
    let want = 10.0 * (a * a * win.sum() * win.sum() / (sr * sum_sq)).log10();
    let t = 2.0;
    let l = w.v.model.level_at(t, 0.0).expect("level at DC");
    let txt = w.v.readout_level(l, 0.0);
    let got: f64 = txt.trim_end_matches(" dB/Hz").parse().unwrap();
    assert!((got - want).abs() < 0.06, "DC readout {txt} vs {want:.2}");
    // A frequency that rounds to bin 0 gets the correction, one that rounds to bin 1 not.
    assert_eq!(
        w.v.readout_level(-20.0, 0.4 * df),
        format!("{:.1} dB/Hz", -20.0 + w.v.psd_off + 3.0103)
    );
    assert_eq!(
        w.v.readout_level(-20.0, 0.6 * df),
        format!("{:.1} dB/Hz", -20.0 + w.v.psd_off)
    );
    assert_eq!(
        w.v.readout_level(-20.0, sr / 2.0 - 0.3 * df),
        format!("{:.1} dB/Hz", -20.0 + w.v.psd_off + 3.0103)
    );
    // Digital silence: no correction added to the floor.
    let s = w.v.readout_level(sa_dsp::FLOOR_DB, 0.0);
    assert!(s.ends_with(" dB/Hz"), "{s}");
    // I/Q: no correction anywhere (0 Hz is an ordinary bin, −fs/2 too).
    let mut q = Win::new(sa_gen::complex_tone(sr, 20_000, 1000.0, 0.5), sr);
    q.v.set_scale(SonoScale::Psd);
    q.frame();
    for f in [0.0, -sr / 2.0, sr / 2.0 - df, 1000.0] {
        assert_eq!(
            q.v.readout_level(-20.0, f),
            format!("{:.1} dB/Hz", -20.0 + q.v.psd_off),
            "I/Q at {f} Hz"
        );
    }
    // SA's scale: plain dB, no unit change.
    q.v.set_scale(SonoScale::Sa);
    assert!(q.v.readout_level(-20.0, 0.0).ends_with(" dB"));
    assert!(!q.v.readout_level(-20.0, 0.0).contains("/Hz"));
}

#[test]
fn avg_change_starts_a_generation_and_startup_options() {
    let sr = 8000.0;
    let mut w = Win::new(noise(sr, 5.0, 0.05, false), sr);
    w.settle();
    let g = w.v.model.generation();
    let off = w.v.psd_off;
    let k = w.v.level_k;
    // As the Avg combo: the field changes, the end of the frame applies it.
    w.v.avg = 8;
    w.apply();
    w.frame();
    assert!(w.v.model.generation() > g, "Avg did not start a generation");
    assert_eq!(w.v.model.layout().params.avg, 8);
    assert_eq!(w.v.psd_off, off);
    assert_eq!(w.v.level_k, k, "SA's k does not depend on Avg");
    w.settle();
    // The same Avg again: no new generation.
    let g = w.v.model.generation();
    w.frame();
    assert_eq!(w.v.model.generation(), g);
    // The scale is display only: no new generation.
    w.v.set_scale(SonoScale::Psd);
    w.frame();
    assert_eq!(w.v.model.generation(), g, "Scale started a generation");

    // Start-up options (`--scale psd --avg 8`).
    let mut s = Win::new(noise(sr, 2.0, 0.05, false), sr);
    s.v.apply_startup(&StartupView {
        psd: true,
        avg: Some(8),
        ..Default::default()
    });
    assert_eq!((s.v.scale(), s.v.avg()), (SonoScale::Psd, 8));
    assert_eq!(s.v.model.layout().params.avg, 8);
    s.settle();
    assert!(s.v.map.top_db < 0.0, "PSD Top {}", s.v.map.top_db);
}

/// Undo / Redo write the settings back with `set_settings`: PSD with a fixed Top ⇄ SA with
/// a fixed Top, each Top on its own scale; with automatic levels the Top is recomputed on the
/// restored scale.
#[test]
fn set_settings_between_scales() {
    let sr = 8000.0;
    let mut w = Win::new(noise(sr, 6.0, 0.05, false), sr);
    w.settle();
    let sa_auto = w.v.settings();
    let sa_top = w.v.map.top_db;
    w.v.set_scale(SonoScale::Psd);
    w.v.avg = 4;
    w.apply();
    w.settle();
    let psd_auto = w.v.settings();
    let psd_top = w.v.map.top_db;
    assert_eq!(psd_auto.level_scale, LEVEL_SCALE_PSD);
    assert_eq!(psd_auto.avg, 4);
    // Undo to SA / 1 with automatic levels.
    w.v.set_settings(&sa_auto);
    assert_eq!((w.v.scale(), w.v.avg()), (SonoScale::Sa, 1));
    assert_eq!(w.v.model.layout().params.avg, 1);
    w.settle();
    assert!(
        (w.v.map.top_db - sa_top).abs() < 0.5,
        "SA Top after Undo {} vs {sa_top}",
        w.v.map.top_db
    );
    // Redo.
    w.v.set_settings(&psd_auto);
    assert_eq!((w.v.scale(), w.v.avg()), (SonoScale::Psd, 4));
    w.settle();
    // The first PSD Top came from the old generation's fallback tiles (Avg 1) and was kept
    // within the hysteresis (1.5 dB) when the Avg 4 tiles arrived; Redo computes it afresh.
    assert!(
        (w.v.map.top_db - psd_top).abs() < 1.6,
        "PSD Top after Redo {} vs {psd_top}",
        w.v.map.top_db
    );
    // Fixed Tops.
    let mut fixed_psd = psd_auto;
    fixed_psd.auto_level = false;
    fixed_psd.range_auto = false;
    fixed_psd.map.top_db = -35.0;
    fixed_psd.map.range_db = 40.0;
    let mut fixed_sa = sa_auto;
    fixed_sa.auto_level = false;
    fixed_sa.range_auto = false;
    fixed_sa.map.top_db = 70.0;
    fixed_sa.map.range_db = 40.0;
    w.v.set_settings(&fixed_psd);
    w.settle();
    assert_eq!(w.v.map.top_db, -35.0);
    assert_eq!(w.v.settings(), fixed_psd);
    w.v.set_settings(&fixed_sa);
    w.settle();
    assert_eq!(w.v.map.top_db, 70.0);
    assert_eq!(w.v.settings(), fixed_sa);
}

/// Undo / Redo of a Scale switch with automatic levels: the very next frames must not draw the
/// picture with the other scale's Top (SA dB read as dB/Hz or the reverse) — the automatic
/// level is recomputed at once, as with the Scale combo (`set_scale`).
#[test]
fn set_settings_scale_switch_recomputes_auto_top_at_once() {
    let sr = 8000.0;
    let mut w = Win::new(noise(sr, 6.0, 0.05, false), sr);
    w.settle();
    let sa_auto = w.v.settings();
    let sa_top = w.v.map.top_db;
    w.v.set_scale(SonoScale::Psd);
    w.settle();
    let psd_auto = w.v.settings();
    let psd_top = w.v.map.top_db;
    // Undo (PSD → SA), then two frames.
    w.v.set_settings(&sa_auto);
    w.frame();
    w.frame();
    let a = w.v.map.top_db;
    // Redo (SA → PSD), then two frames.
    w.v.set_settings(&psd_auto);
    w.frame();
    w.frame();
    let b = w.v.map.top_db;
    assert!(
        (a - sa_top).abs() < 1.6 && (b - psd_top).abs() < 1.6,
        "two frames after Undo the Top is {a} (SA's {sa_top}), after Redo {b} (PSD's {psd_top})"
    );
}

/// U-19 into a window of another sample rate / kind: the PSD constant is the derived window's
/// own (a fixed Top in dB/Hz keeps its meaning), Scale and Avg taken over.
#[test]
fn inherit_into_another_rate_uses_its_own_psd_constant() {
    let src = Win::new(noise(8000.0, 4.0, 0.05, false), 8000.0);
    let mut s = src;
    s.v.set_scale(SonoScale::Psd);
    s.v.avg = 2;
    s.apply();
    s.v.auto_level = false;
    s.v.map.top_db = -40.0;
    let d = s.v.display_settings();
    for (sr, complex) in [(16_000.0, false), (8000.0, true), (2.0e6, true)] {
        let mut t = Win::new(noise(sr, 1.0, 0.05, complex), sr);
        t.v.inherit_display(&d, true);
        assert_eq!((t.v.scale(), t.v.avg()), (SonoScale::Psd, 2));
        assert_eq!(t.v.model.layout().params.avg, 2);
        assert_eq!(t.v.map.top_db, -40.0);
        let kind = if complex {
            sa_core::SignalKind::Complex
        } else {
            sa_core::SignalKind::Real
        };
        let want = sa_dsp::level::psd_offset_db(&t.v.params(), kind, sr) as f32;
        assert!(
            (t.v.psd_off - want).abs() < 1e-5,
            "{sr} Hz complex {complex}: PSD constant {} vs {want}",
            t.v.psd_off
        );
    }
}

/// Auto level on, a Scale switch while ALC is on: when ALC goes off (checkbox / command, or
/// Undo via `set_settings`) the automatic level is recomputed at once on the new scale.
#[test]
fn auto_level_scale_switch_under_alc() {
    let sr = 8000.0;
    let mut w = Win::new(noise(sr, 6.0, 0.05, false), sr);
    w.settle();
    let sa_top = w.v.map.top_db;
    w.v.set_scale(SonoScale::Psd);
    w.settle();
    let psd_top = w.v.map.top_db;
    assert!(psd_top < 0.0, "PSD auto Top {psd_top}");
    w.v.set_scale(SonoScale::Sa);
    w.settle();
    // ALC on, switch to PSD, ALC off: one frame later Top is the PSD level.
    w.v.map.alc = true;
    w.settle();
    w.v.set_scale(SonoScale::Psd);
    w.settle();
    w.v.map.alc = false;
    w.frame();
    assert!(
        (w.v.map.top_db - psd_top).abs() < 1.6,
        "PSD Top after ALC off {} vs {psd_top}",
        w.v.map.top_db
    );
    // The mirror: PSD → SA under ALC.
    w.v.map.alc = true;
    w.settle();
    w.v.set_scale(SonoScale::Sa);
    w.settle();
    w.v.map.alc = false;
    w.frame();
    assert!(
        (w.v.map.top_db - sa_top).abs() < 1.6,
        "SA Top after ALC off {} vs {sa_top}",
        w.v.map.top_db
    );
    // Via set_settings (Undo): ALC on + PSD, then back to the settings with ALC off on PSD.
    let mut psd_no_alc = w.v.settings();
    psd_no_alc.level_scale = LEVEL_SCALE_PSD;
    psd_no_alc.map.alc = false;
    w.v.map.alc = true;
    w.settle();
    let mut sa_alc = w.v.settings();
    sa_alc.level_scale = LEVEL_SCALE_SA;
    w.v.set_settings(&sa_alc);
    w.settle();
    w.v.set_settings(&psd_no_alc);
    w.frame();
    assert!(!w.v.map.alc);
    assert!(
        (w.v.map.top_db - psd_top).abs() < 1.6,
        "PSD Top after Undo {} vs {psd_top}",
        w.v.map.top_db
    );
}
