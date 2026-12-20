//! D-2 / D-3 / GitHub #43 in the FSK dem window, driven through `FskWin::ui`: the automatic
//! phase is SA's (phase only at the Br in the box, no Br estimation) and the window has no Br
//! tracking (no `Track`, no tracked Br, no `Use`; a session saved by development builds with `Track`
//! on opens without it); the level display's colour control is the sonogram's colour strip
//! (Auto, a drag makes the levels manual, sessions keep them); rapid Br changes never start a
//! job while a cancelled one is still running.

use super::*;
use crate::ui_kit::harness::Harness;
use sa_analysis::ops::{OpKind, Operation};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const BR: f64 = 100.0;

/// FSK-2 (shift 200 Hz, 100 Bd, 400 symbols at 8 kHz) after the phase detector, with its
/// parameters.
fn fsk2_pd() -> (Signal, SignalParams) {
    let sr = 8000.0;
    let p = sa_gen::FskParams {
        sample_rate: sr,
        carrier: 1500.0,
        shift: 200.0,
        levels: 2,
        baud: BR,
        len: (4.0 * sr) as usize,
        amp: 0.5,
        complex: false,
        seed: 17,
    };
    let sig = Signal::new(sa_gen::fsk(&p), sr, "fsk2");
    let sel = Selection::default().with_freq(1200.0, 1800.0);
    let d = Operation::new(OpKind::PhaseDetector)
        .apply(&sig, &sel, &SignalParams::default(), &sa_dsp::no_progress)
        .expect("phase detector");
    (d.signal, d.params)
}

fn window(id: u64, s: &Signal, params: &SignalParams, br: f64) -> FskWin {
    let mut w = FskWin::new(
        id,
        DocId(1),
        "t",
        s.clone(),
        Selection::default(),
        params,
        &Shared::default(),
        2,
        Some((1400.0, 1600.0)),
    );
    w.params.br = br;
    w
}

fn frame(h: &mut Harness, w: &mut FskWin, ev: Vec<egui::Event>) {
    h.frame(ev, &mut |ui: &mut egui::Ui| {
        let _ = w.ui(ui, &SignalParams::default(), &Selection::default());
    });
}

/// Frames until no job runs and the level display is drawn (at most 60 s).
fn settle(h: &mut Harness, w: &mut FskWin) {
    let t0 = Instant::now();
    loop {
        frame(h, w, Vec::new());
        if w.is_settled() {
            frame(h, w, Vec::new());
            if w.is_settled() {
                return;
            }
        }
        assert!(t0.elapsed() < Duration::from_secs(60), "not settled");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Click the anchor `name` (registered by the window's widgets while the tour is active).
fn click_anchor(h: &mut Harness, w: &mut FskWin, name: &str) {
    let r = crate::tour::find_anchor(&h.ctx, name, None).unwrap_or_else(|| panic!("{name}"));
    let mut f = |ui: &mut egui::Ui| {
        let _ = w.ui(ui, &SignalParams::default(), &Selection::default());
    };
    h.click(r.center(), egui::PointerButton::Primary, &mut f);
}

fn result(w: &FskWin) -> &FskDemodResult {
    w.result.as_deref().expect("a result")
}

/// The automatic phase is SA's `A`: phase only at the Br in the box (a wrong Br stays, no
/// tracked Br anywhere); the window has no `Track` / `Use` controls; `A` adopts the phase at
/// the entered Br. A session saved by development builds with `Track` on opens with the automatic
/// phase at its Br (phase only).
#[test]
fn auto_phase_is_phase_only_and_there_is_no_track() {
    let (s, params) = fsk2_pd();
    let mut h = Harness::new();
    crate::tour::set_active(&h.ctx, true);
    // 0.15 % high: 0.6 symbol of drift over the record.
    let wrong = 100.15;
    let mut w = window(1, &s, &params, wrong);
    settle(&mut h, &mut w);
    assert!(w.params.auto_phase && !w.params.track, "defaults");
    let r = result(&w);
    assert_eq!(r.params.timing_mode(), demod::TimingMode::Phase);
    assert_eq!(r.timing.br_tracked, wrong, "the Br is not estimated");
    assert!(r.timing.eye_contrast.is_some());
    assert!(crate::tour::find_anchor(&h.ctx, "fsk:auto", None).is_some());
    for gone in ["fsk:Track", "fsk:Use"] {
        assert!(
            crate::tour::find_anchor(&h.ctx, gone, None).is_none(),
            "{gone}"
        );
    }
    assert!(!w.header().contains("tracked"), "{}", w.header());
    assert_eq!(w.params.br, wrong, "the Br box keeps the entered Br");
    // Unticking the automatic phase: manual at the entered Br.
    click_anchor(&mut h, &mut w, "fsk:auto");
    assert!(!w.params.auto_phase && !w.params.track);
    settle(&mut h, &mut w);
    assert_eq!(result(&w).params.timing_mode(), demod::TimingMode::Manual);
    assert_eq!(result(&w).params.br, wrong);
    // A session with `track` on (saved by development builds with the Track check box).
    let mut st = w.session_state();
    st.params.auto_phase = true;
    st.params.track = true;
    let mut v = serde_json::to_value(&st).unwrap();
    assert_eq!(v["params"]["track"], serde_json::json!(true));
    v["params"]["br"] = serde_json::json!(BR);
    let old: FskState = serde_json::from_value(v).unwrap();
    let mut w3 = window(3, &s, &params, 77.0);
    w3.restore_session(&old);
    settle(&mut h, &mut w3);
    assert!(w3.params.auto_phase && !w3.params.track, "no Track");
    let r = result(&w3);
    assert_eq!(r.params.timing_mode(), demod::TimingMode::Phase);
    assert_eq!(r.params.br, BR);
    assert!(!w3.session_state().params.track, "saved again without it");
}

/// D-2 as in SA: with the automatic phase a wrong Br shows in the level display —
/// the instants run at the entered Br and the decided levels drift — and the right Br
/// straightens it: the share of point samples between the levels drops.
#[test]
fn wrong_br_is_visible_with_the_phase_only() {
    let (s, params) = fsk2_pd();
    let mut h = Harness::new();
    let gap = |r: &FskDemodResult| {
        let thr = r.threshold.unwrap();
        let half = 0.3 * (r.lines[1] - r.lines[0]);
        r.values
            .iter()
            .filter(|&&v| (f64::from(v) - thr).abs() < half)
            .count() as f64
            / r.values.len() as f64
    };
    // 0.4 % high: 1.6 symbols of drift over the record.
    let mut w = window(1, &s, &params, 100.4);
    settle(&mut h, &mut w);
    let g_wrong = gap(result(&w));
    w.apply_kv("br", "100");
    settle(&mut h, &mut w);
    let g_right = gap(result(&w));
    assert!(
        g_right < 0.01 && g_wrong > 5.0 * g_right.max(1e-3),
        "between the levels: wrong Br {g_wrong}, right Br {g_right}"
    );
}

/// GitHub #43: the level display's colour control is the sonogram's colour strip — Auto by
/// default (levels from the picture, histogram shown), a drag of the band makes the levels
/// manual and recolours the picture, Auto goes back; palette and levels are kept by
/// sessions (older sessions: Auto, the default palette).
#[test]
fn level_display_has_the_spectrogram_colour_control() {
    let (s, params) = fsk2_pd();
    let mut h = Harness::new();
    let mut w = window(1, &s, &params, BR);
    settle(&mut h, &mut w);
    assert_eq!(w.lv_palette, LV_PALETTE);
    assert!(w.lv_auto);
    let c = w.lv_counts.clone().expect("counts");
    assert_eq!(w.lv_map, auto_level_map(&c.counts));
    assert!(w.strip.hist.is_some());
    assert_eq!(w.tex_colour, Some((w.lv_map, w.lv_palette)));
    let rect = w.strip_rect;
    assert!(
        rect.width() >= crate::color_strip::STRIP_W - 1.0,
        "{rect:?}"
    );
    // Drag the band between the lines down by 30 points: both levels move, manual.
    let axis = w.strip.fallback.unwrap();
    let (top, bot) = (rect.top() + 18.0 + 6.0 + 4.0, rect.bottom() - 4.0);
    let mid = 0.5 * (w.lv_map.top() + w.lv_map.bottom());
    let p0 = Pos2::new(rect.center().x, axis.y(mid, top, bot));
    let before = w.lv_map;
    let press = |p: Pos2, pressed: bool| egui::Event::PointerButton {
        pos: p,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    frame(&mut h, &mut w, vec![egui::Event::PointerMoved(p0)]);
    frame(&mut h, &mut w, vec![press(p0, true)]);
    for k in 1..=6 {
        let p = p0 + Vec2::new(0.0, 5.0 * k as f32);
        frame(&mut h, &mut w, vec![egui::Event::PointerMoved(p)]);
    }
    let p1 = p0 + Vec2::new(0.0, 30.0);
    frame(&mut h, &mut w, vec![press(p1, false)]);
    frame(&mut h, &mut w, Vec::new());
    assert!(!w.lv_auto, "manual after a drag");
    assert!(
        w.lv_map.top_db < before.top_db,
        "{:?} → {:?}",
        before,
        w.lv_map
    );
    assert!(
        (w.lv_map.range_db - before.range_db).abs() < 1e-3,
        "the range stays"
    );
    assert_eq!(w.tex_colour, Some((w.lv_map, w.lv_palette)), "recoloured");
    // The session keeps the manual levels and the palette.
    w.lv_palette = Palette::Inferno;
    frame(&mut h, &mut w, Vec::new());
    assert_eq!(w.tex_colour, Some((w.lv_map, Palette::Inferno)));
    let st = w.session_state();
    assert_eq!(st.lv_levels, Some(w.lv_map));
    let mut w2 = window(2, &s, &params, BR);
    w2.restore_session(&st);
    assert!(!w2.lv_auto && w2.lv_map == w.lv_map && w2.lv_palette == Palette::Inferno);
    // Auto (the strip's button) goes back to the automatic levels.
    let auto = Pos2::new(rect.center().x, rect.top() + 9.0);
    let mut f = |ui: &mut egui::Ui| {
        let _ = w.ui(ui, &SignalParams::default(), &Selection::default());
    };
    h.click(auto, egui::PointerButton::Primary, &mut f);
    assert!(w.lv_auto);
    assert_eq!(w.lv_map, auto_level_map(&c.counts));
    assert_eq!(w.session_state().lv_levels, None);
    // An older session (no palette / levels, a brightness instead): Auto, the default palette.
    let mut v = serde_json::to_value(w.session_state()).unwrap();
    let o = v.as_object_mut().unwrap();
    o.remove("lv_palette");
    o.remove("lv_levels");
    o.insert("bright".into(), serde_json::json!(0.3));
    let old: FskState = serde_json::from_value(v).unwrap();
    let mut w3 = window(3, &s, &params, BR);
    w3.restore_session(&old);
    assert!(w3.lv_auto && w3.lv_palette == LV_PALETTE);
}

/// The counts, the automatic levels and the colouring of the level display: empty pixels
/// black, one symbol well visible (above a quarter of the palette), the 99.5th percentile at
/// Top; the histogram counts the lit pixels.
#[test]
fn level_counts_and_auto_levels() {
    let c = LevelCounts {
        size: [4, 1],
        counts: vec![0, 1, 10, 100],
        hist: sa_analysis::levels::Histogram {
            lo_db: 0.0,
            bin_db: 0.5,
            counts: Vec::new(),
        },
        max_db: 20.0,
    };
    assert_eq!(count_db(1), 0.0);
    assert!((count_db(100) - 20.0).abs() < 1e-5);
    let m = auto_level_map(&c.counts);
    assert!((m.top() - 20.0).abs() < 1e-4, "{m:?}");
    assert!((m.bottom() + 8.0).abs() < 1e-4, "{m:?}");
    assert!(m.normalize_level(count_db(1)) > 0.25);
    let empty = auto_level_map(&[0, 0]);
    assert_eq!((empty.top(), empty.bottom()), (3.0, -6.0));
    let img = colour_counts(&c, &m, Palette::Grayscale);
    assert_eq!(img.pixels[0], Color32::BLACK);
    assert!(img.pixels[1].r() > 60 && img.pixels[1].r() < img.pixels[2].r());
    assert_eq!(img.pixels[3], Color32::WHITE);
}

/// Rapid Br changes (a dragged field, the autorepeating arrows) never start a job while a
/// cancelled one is still running: the running job is cancelled and drains, nothing starts
/// meanwhile however many frames change the Br, and the latest Br runs once it has ended.
#[test]
fn rapid_br_steps_start_at_most_one_job() {
    let (s, params) = fsk2_pd();
    let mut h = Harness::new();
    let mut w = window(1, &s, &params, BR);
    settle(&mut h, &mut w);
    let starts = w.starts;
    // A job that ignores cancellation until released (a slow demodulation).
    let release = Arc::new(AtomicBool::new(false));
    let rel = release.clone();
    w.job = Some(sa_jobs::spawn("slow", move |_| {
        while !rel.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        Err(sa_jobs::Cancelled)
    }));
    let mut br = BR;
    for _ in 0..20 {
        br += 0.01;
        w.apply_kv("br", &format!("{br}"));
        frame(&mut h, &mut w, Vec::new());
        assert_eq!(w.starts, starts, "no job starts while one drains");
        assert!(w.job.is_none());
        let stale = w.stale_job.as_ref().expect("the cancelled job drains");
        assert!(stale.is_cancel_requested());
        assert!(w.dirty, "the latest Br waits");
    }
    release.store(true, Ordering::Release);
    let t0 = Instant::now();
    while w.stale_job.as_ref().is_some_and(|h| !h.is_finished()) {
        assert!(t0.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(2));
    }
    frame(&mut h, &mut w, Vec::new());
    assert_eq!(w.starts, starts + 1, "the latest Br starts once");
    assert!(w.stale_job.is_none());
    settle(&mut h, &mut w);
    assert_eq!(w.starts, starts + 1);
    assert_eq!(result(&w).params.br, br, "the result is of the latest Br");
    assert!(w.error.is_none(), "{:?}", w.error);
}
