//! QA of GitHub issue #4 — session compatibility of the level scale.
//!
//! Sessions saved before SA's level scale stored the fixed Top in dBFS (no `level_scale`,
//! `range_auto`, `interp` fields). Loading such a `.sasession` (version 1, through
//! `sa_session::Session::save` / `load` and the app's `"sono"` view JSON) must convert a fixed
//! Top to the same level on SA's scale (`sa_level(top_dBFS, k)` with `k` of the restored
//! SizeFFT / WinF / signal kind), keep Image as the range, leave ALC and automatic levels
//! alone, and a session written now must round-trip without a second conversion.

use super::*;
use sa_session::{NodeRecord, Recipe, Session};
use serde_json::{Value, json};

fn view(complex: bool) -> SonogramView {
    let samples = if complex {
        sa_gen::complex_tone(8000.0, 16000, 1000.0, 0.5)
    } else {
        sa_gen::tone(8000.0, 16000, 1000.0, 0.5, 0.0)
    };
    let sig = Signal::new(samples, 8000.0, "t");
    SonogramView::new(1, sig.samples, sig.info, &egui::Context::default())
}

/// The `"sono"` JSON of a session written before SA's scale: the current format minus the new
/// fields, with the given settings.
fn old_sono_json(
    window: WindowKind,
    fft: usize,
    top_dbfs: f32,
    image: f32,
    auto: bool,
    alc: bool,
) -> Value {
    let mut v = view(false);
    v.fft_size = fft;
    v.hop = fft;
    v.window = window;
    v.auto_level = auto;
    v.map = LevelMap {
        top_db: top_dbfs,
        range_db: image,
        alc,
    };
    v.range_auto = false;
    let mut j = serde_json::to_value(v.session_state()).unwrap();
    let s = j["settings"].as_object_mut().unwrap();
    for k in ["level_scale", "range_auto", "interp"] {
        assert!(s.remove(k).is_some(), "field {k} missing in the new format");
    }
    // The old writer stored the fixed Top in both places.
    s.get_mut("map").unwrap()["top_db"] = json!(top_dbfs);
    j["top_db"] = json!(top_dbfs);
    j
}

/// Write `sono` into a version-1 session file, load it back, return the restored `"sono"`.
fn through_session_file(sono: Value, tag: &str) -> SonoState {
    let mut s = Session::new();
    s.version = 1;
    s.nodes.push(NodeRecord {
        id: 1,
        parent: None,
        title: "old".into(),
        op: sa_core::OpRecord::new("open", json!({})),
        recipe: Recipe::Unavailable {
            reason: "test".into(),
        },
        params: Default::default(),
        selection: Default::default(),
        open: true,
        view: json!({ "body": "sonogram", "sono": sono }),
    });
    let dir = std::env::temp_dir().join(format!("sa-qa-issue4-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("old.sasession");
    s.save(&path).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(!text.contains("level_scale"), "not an old-format session");
    let back = Session::load(&path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    serde_json::from_value(back.nodes[0].view["sono"].clone()).expect("old sono JSON parses")
}

#[test]
fn old_session_fixed_top_is_converted() {
    for (window, fft, top, complex) in [
        (WindowKind::Kaiser { beta: 8.0 }, 1024usize, -20.0f32, false),
        (WindowKind::Rectangular, 1024, -20.0, false),
        (WindowKind::Hamming, 4096, -45.5, false),
        (WindowKind::Kaiser { beta: 8.0 }, 1024, -20.0, true),
        (WindowKind::Rectangular, 512, 0.0, false),
    ] {
        let st = through_session_file(old_sono_json(window, fft, top, 50.0, false, false), "fixed");
        let settings = st.settings.unwrap();
        assert_eq!(settings.level_scale, 0, "old session reads as dBFS");
        let mut v = view(complex);
        v.restore_session(&st);
        let p = StftParams {
            avg: 1,
            fft_size: fft,
            hop: fft,
            window,
        };
        let kind = if complex {
            sa_core::SignalKind::Complex
        } else {
            sa_core::SignalKind::Real
        };
        let k = sa_dsp::level::sa_level_k(&p, kind) as f32;
        let want = sa_dsp::level::sa_level(top, k);
        println!(
            "{window:?} N {fft} complex {complex}: {top} dBFS → Top {} dB (SA)",
            v.map.top_db
        );
        assert!(
            (v.map.top_db - want).abs() < 1e-3,
            "{window:?} N {fft}: Top {} vs {want}",
            v.map.top_db
        );
        // Strong levels: 1 dB in dBFS is 1 dB in SA dB, so Image keeps its meaning.
        assert_eq!(v.map.range_db, 50.0);
        assert!(!v.auto_level && !v.range_auto);
        assert!(v.interp, "interp defaults to on for old sessions");
        // And the session written now restores the same Top (no second conversion).
        let j = serde_json::to_value(v.session_state()).unwrap();
        let st2: SonoState = serde_json::from_value(j).unwrap();
        assert_eq!(st2.settings.as_ref().unwrap().level_scale, LEVEL_SCALE_SA);
        let mut v2 = view(complex);
        v2.restore_session(&st2);
        assert_eq!(v2.map.top_db, v.map.top_db);
        assert_eq!(v2.map.range_db, 50.0);
    }
    // The rectangular-window example in numbers: −20 dBFS → 64.29 dB.
    let st = through_session_file(
        old_sono_json(WindowKind::Rectangular, 1024, -20.0, 50.0, false, false),
        "rect",
    );
    let mut v = view(false);
    v.restore_session(&st);
    assert!((v.map.top_db - 64.29).abs() < 0.01, "{}", v.map.top_db);
}

/// Old sessions with automatic levels or ALC: nothing to convert (automatic Top is recomputed;
/// ALC's Top is relative, 0 dB); Image stays the range (`range_auto` absent = off).
#[test]
fn old_session_auto_and_alc_are_left_alone() {
    let st = through_session_file(
        old_sono_json(
            WindowKind::Kaiser { beta: 8.0 },
            1024,
            0.0,
            70.0,
            true,
            false,
        ),
        "auto",
    );
    let mut v = view(false);
    let top_before = v.map.top_db;
    v.restore_session(&st);
    assert!(v.auto_level);
    assert!(!v.range_auto);
    assert_eq!(v.map.range_db, 70.0);
    assert_eq!(
        v.map.top_db, top_before,
        "automatic Top kept until recomputed"
    );

    let st = through_session_file(
        old_sono_json(
            WindowKind::Kaiser { beta: 8.0 },
            1024,
            0.0,
            40.0,
            false,
            true,
        ),
        "alc",
    );
    let mut v = view(false);
    v.restore_session(&st);
    assert!(v.map.alc);
    assert_eq!(v.map.top(), 0.0);
    assert_eq!(v.map.range_db, 40.0);
}

/// A fixed Top on SA's scale saved now survives Undo-style `settings()` / `set_settings`
/// unchanged, and a session restore's saved range wins over SA's time scale.
#[test]
fn new_session_round_trip_and_saved_range_wins() {
    let mut v = view(false);
    v.auto_level = false;
    v.map.top_db = 61.25;
    v.map.range_db = 44.0;
    v.range_auto = false;
    let s = v.settings();
    let mut v2 = view(false);
    v2.set_settings(&s);
    assert_eq!((v2.map.top_db, v2.map.range_db), (61.25, 44.0));

    let mut st = v.session_state();
    st.range = Some([0.5, 1.25, 0.0, 4000.0]);
    let mut v3 = view(false);
    v3.restore_session(&st);
    assert_eq!(
        v3.fit_hop,
        Some(v3.hop),
        "saved range must win over SA's time scale"
    );
    assert_eq!((v3.view.r.t0, v3.view.r.t1), (0.5, 1.25));
    // The time scale step does nothing for the restored view (same hop, same width).
    v3.time_scale(800.0);
    assert_eq!((v3.view.r.t0, v3.view.r.t1), (0.5, 1.25));
    // A fresh view applies SA's scale on its first frame: 800 pt × 1024 / 8000 = 102.4 s.
    let mut v4 = view(false);
    v4.time_scale(800.0);
    assert_eq!(v4.view.r.t0, 0.0);
    assert!(
        (v4.view.span_t() - 102.4).abs() < 1e-9,
        "{}",
        v4.view.span_t()
    );
    // show_whole_record (tours): the whole record, kept on the next frame.
    let mut v5 = view(false);
    v5.show_whole_record();
    v5.time_scale(800.0);
    assert!(
        (v5.view.span_t() - 2.0).abs() < 1e-9,
        "{}",
        v5.view.span_t()
    );
}

/// `--view-time` wins over SA's time scale; `--hop` / `--fft` without it get SA's scale.
#[test]
fn startup_view_time_wins_over_sa_scale() {
    let mut v = view(false);
    v.apply_startup(&StartupView {
        view_time: Some((0.25, 1.0)),
        ..Default::default()
    });
    v.time_scale(1600.0);
    assert!(
        (v.view.r.t0 - 0.25).abs() < 1e-9 && (v.view.r.t1 - 1.0).abs() < 1e-9,
        "{:?}",
        v.view.r
    );

    let mut v = view(false);
    v.apply_startup(&StartupView {
        fft_size: Some(256),
        hop: Some(64),
        ..Default::default()
    });
    v.time_scale(1000.0);
    // 1000 pt × 64 / 8000 = 8 s (the 2 s signal from the left edge).
    assert_eq!(v.view.r.t0, 0.0);
    assert!((v.view.span_t() - 8.0).abs() < 1e-9, "{}", v.view.span_t());
    // A later Shear change: hop 16 → 2 s, the left edge kept.
    v.hop = 16;
    v.time_scale(1000.0);
    assert!((v.view.span_t() - 2.0).abs() < 1e-9, "{}", v.view.span_t());
}
