//! Tester: D-1 / D-2 / D-3 — the FSK dem window works as SA's, without Br tracking.
//!
//! * Workflow: a Baudot-like FSK-2 record at 50.09 Bd opened with Br 50.00 and the automatic
//!   phase on shows a closed eye and the "check Br" note; stepping the Br with the window's
//!   ▲ (±0.01) buttons toward 50.09 opens the eye and the note goes away. The window never
//!   changes the Br itself (the box only moves by the clicks, every result is at the box's Br).
//! * No `Track` / `Use` widget: none in the accessibility tree of the drawn window, no tour
//!   anchor, no string literal in the window's code, the tour or the screenshot keys; the
//!   `track` screenshot key is unknown (ignored).
//! * Sessions saved by development builds with `track: true`: with a manual phase they
//!   restore the manual phase; with the automatic phase they open in phase mode at their Br.
//! * `settings.json` with `fsk_track: true` and other options: the others survive, the field
//!   is gone after a save.

use super::*;
use crate::ui_kit::harness::Harness;
use egui::accesskit;
use sa_analysis::ops::{OpKind, Operation};
use std::time::{Duration, Instant};

/// True symbol rate of the Baudot-like record (a typical off-nominal teleprinter clock).
const BR_TRUE: f64 = 50.09;
/// Nominal rate entered first.
const BR_NOMINAL: f64 = 50.0;

/// Baudot-like FSK-2 (shift 170 Hz, 50.09 Bd, 30 s ≈ 1500 symbols at 8 kHz, carrier 1500 Hz)
/// after the phase detector: at 50.00 Bd the instants drift ≈ 2.7 symbols over the record.
fn baudot_pd() -> (Signal, SignalParams) {
    let sr = 8000.0;
    let p = sa_gen::FskParams {
        sample_rate: sr,
        carrier: 1500.0,
        shift: 170.0,
        levels: 2,
        baud: BR_TRUE,
        len: (30.0 * sr) as usize,
        amp: 0.5,
        complex: false,
        seed: 45,
    };
    let sig = Signal::new(sa_gen::fsk(&p), sr, "baudot");
    let sel = Selection::default().with_freq(1300.0, 1700.0);
    let d = Operation::new(OpKind::PhaseDetector)
        .apply(&sig, &sel, &SignalParams::default(), &sa_dsp::no_progress)
        .expect("phase detector");
    (d.signal, d.params)
}

/// Short FSK-2 (shift 200 Hz, 100 Bd, 4 s at 8 kHz) after the phase detector, for the session
/// checks.
fn fsk2_pd() -> (Signal, SignalParams) {
    let sr = 8000.0;
    let p = sa_gen::FskParams {
        sample_rate: sr,
        carrier: 1500.0,
        shift: 200.0,
        levels: 2,
        baud: 100.0,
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

fn window(id: u64, s: &Signal, params: &SignalParams, br: f64, tones: (f64, f64)) -> FskWin {
    let mut w = FskWin::new(
        id,
        DocId(1),
        "t",
        s.clone(),
        Selection::default(),
        params,
        &Shared::default(),
        2,
        Some(tones),
    );
    w.params.br = br;
    w
}

/// A widget of the accessibility tree: role, label, screen rectangle.
#[derive(Debug, Clone)]
struct Node {
    role: accesskit::Role,
    label: String,
    rect: Rect,
}

/// Headless frames with the accessibility tree switched on (the widgets drawn, with their
/// labels and rectangles).
struct Ak {
    ctx: egui::Context,
    t: f64,
}

impl Ak {
    fn new() -> Ak {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        Ak { ctx, t: 0.0 }
    }

    fn frame(&mut self, w: &mut FskWin, events: Vec<egui::Event>) -> Vec<Node> {
        self.t += 0.05;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1000.0))),
            time: Some(self.t),
            events,
            ..Default::default()
        };
        let mut out = self.ctx.run_ui(input, |ui| {
            let _ = w.ui(ui, &SignalParams::default(), &Selection::default());
        });
        let mut nodes = Vec::new();
        if let Some(upd) = out.platform_output.accesskit_update.take() {
            for (_, n) in &upd.nodes {
                let Some(b) = n.bounds() else { continue };
                nodes.push(Node {
                    role: n.role(),
                    label: n.label().unwrap_or_default().to_string(),
                    rect: Rect::from_min_max(
                        Pos2::new(b.x0 as f32, b.y0 as f32),
                        Pos2::new(b.x1 as f32, b.y1 as f32),
                    ),
                });
            }
        }
        out.drop_without_applying_deltas();
        nodes
    }

    fn click(&mut self, w: &mut FskWin, pos: Pos2) {
        self.frame(w, vec![egui::Event::PointerMoved(pos)]);
        for pressed in [true, false] {
            self.frame(
                w,
                vec![egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                }],
            );
        }
        // Move away so the button does not stay hovered.
        self.frame(w, vec![egui::Event::PointerMoved(Harness::nowhere())]);
    }

    /// Frames until no job runs (at most 120 s); the last frame's widgets.
    fn settle(&mut self, w: &mut FskWin) -> Vec<Node> {
        let t0 = Instant::now();
        loop {
            let nodes = self.frame(w, Vec::new());
            if w.is_settled() {
                let nodes2 = self.frame(w, Vec::new());
                if w.is_settled() {
                    let _ = nodes;
                    return nodes2;
                }
            }
            assert!(t0.elapsed() < Duration::from_secs(120), "not settled");
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

/// The ▲ buttons of the BR control, left to right: (±10, ±1 │ ±0.1 … ±0.00001).
fn br_up_buttons(nodes: &[Node]) -> Vec<Rect> {
    let mut ups: Vec<Rect> = nodes
        .iter()
        .filter(|n| n.role == accesskit::Role::Button && n.label == "▲")
        .map(|n| n.rect)
        .collect();
    ups.sort_by(|a, b| a.left().total_cmp(&b.left()));
    assert_eq!(
        ups.len(),
        BR_STEPS.iter().map(|s| s.len()).sum::<usize>(),
        "{ups:?}"
    );
    ups
}

fn result(w: &FskWin) -> &FskDemodResult {
    w.result.as_deref().expect("a result")
}

/// No widget of the drawn window is a Track check box, a Use button or shows a tracked Br.
fn assert_no_track_widget(nodes: &[Node], when: &str) {
    assert!(!nodes.is_empty(), "{when}: no accessibility tree");
    for n in nodes {
        let l = n.label.to_lowercase();
        assert!(
            !(l.contains("track") || l == "use"),
            "{when}: widget {:?} {:?}",
            n.role,
            n.label
        );
    }
}

/// Workflow (D-2, as SA): Baudot-like FSK-2 at 50.09 Bd opened at the nominal 50.00 Bd with the
/// automatic phase: the eye is closed and the header says "check Br"; the ▲ ±0.01 button
/// stepped nine times brings the Br to 50.09: the eye contrast rises, the timing locks and the
/// note goes away. Every result is in phase mode at exactly the box's Br (never estimated),
/// and the box only moves by the clicks.
#[test]
fn baudot_br_found_with_the_arrows() {
    let (s, params) = baudot_pd();
    let mut ak = Ak::new();
    let mut w = window(1, &s, &params, BR_NOMINAL, (1415.0, 1585.0));
    let nodes = ak.settle(&mut w);
    assert!(
        w.params.auto_phase && !w.params.track,
        "defaults: auto phase on"
    );
    assert_no_track_widget(&nodes, "opened");
    let ups = br_up_buttons(&nodes);
    let up_001 = ups[3];
    let mut contrasts = Vec::new();
    let mut br_want = BR_NOMINAL;
    for step in 0..=9 {
        if step > 0 {
            ak.click(&mut w, up_001.center());
            br_want = ((br_want + 0.01) * 1e5).round() / 1e5;
            let nodes = ak.settle(&mut w);
            assert_no_track_widget(&nodes, &format!("step {step}"));
        }
        assert_eq!(
            w.params.br, br_want,
            "step {step}: the box moves by the clicks only"
        );
        let r = result(&w);
        assert_eq!(
            r.params.timing_mode(),
            demod::TimingMode::Phase,
            "step {step}"
        );
        assert_eq!(
            r.params.br, br_want,
            "step {step}: the result is at the box's Br"
        );
        assert_eq!(
            r.timing.br_tracked, br_want,
            "step {step}: the Br is not estimated"
        );
        let c = r.timing.eye_contrast.expect("eye contrast");
        let note = w.header().contains("check Br");
        eprintln!(
            "Br {br_want:.2}: contrast {c:.3} locked {} note {note} ambiguous {:.4}",
            r.timing.locked, r.ambiguous
        );
        assert_eq!(
            note, !r.timing.locked,
            "step {step}: the note follows the lock"
        );
        contrasts.push((c, r.timing.locked, r.ambiguous));
    }
    let (c0, locked0, amb0) = contrasts[0];
    let (c9, locked9, amb9) = contrasts[9];
    assert!(!locked0 && c0 < 0.1, "50.00 Bd: eye closed, contrast {c0}");
    assert!(locked9 && c9 > 0.2, "50.09 Bd: eye open, contrast {c9}");
    assert!(!w.header().contains("check Br"), "{}", w.header());
    assert!(
        amb9 < 0.01 && amb0 > 5.0 * amb9.max(1e-3),
        "ambiguous {amb0} → {amb9}"
    );
    // The contrast rises toward the true Br: the best is at 50.09, and the last steps rise.
    for (k, &(c, _, _)) in contrasts.iter().enumerate().take(9) {
        assert!(c < c9, "step {k}: contrast {c} ≥ {c9} at the true Br");
    }
    assert!(
        contrasts[7].0 < contrasts[8].0 && contrasts[8].0 < contrasts[9].0,
        "{contrasts:?}"
    );
    // A few idle frames later the window has still not touched the Br.
    for _ in 0..10 {
        ak.frame(&mut w, Vec::new());
    }
    assert_eq!(w.params.br, BR_TRUE);
    assert_eq!(w.session_state().params.br, BR_TRUE);
    assert!(!w.session_state().params.track);
}

/// No `Track` / `Use` anywhere: tour anchors (tour active), the window's code (outside its
/// tests), the tours and the screenshot key list; the `track` screenshot key is ignored.
#[test]
fn no_track_or_use_in_window_tour_or_screenshot_keys() {
    let (s, params) = fsk2_pd();
    let mut h = Harness::new();
    crate::tour::set_active(&h.ctx, true);
    let mut w = window(1, &s, &params, 100.0, (1400.0, 1600.0));
    let t0 = Instant::now();
    loop {
        h.frame(Vec::new(), &mut |ui: &mut egui::Ui| {
            let _ = w.ui(ui, &SignalParams::default(), &Selection::default());
        });
        if w.is_settled() {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(crate::tour::find_anchor(&h.ctx, "fsk:auto", None).is_some());
    for gone in ["fsk:Track", "fsk:Use", "fsk:track", "fsk:use"] {
        assert!(
            crate::tour::find_anchor(&h.ctx, gone, None).is_none(),
            "{gone}"
        );
    }
    // Source anchors: the window's production code (up to its first test module).
    let src = include_str!("../fsk_view.rs");
    let prod = &src[..src.find("#[cfg(test)]").expect("test modules")];
    for needle in [
        "\"Track\"",
        "\"Use\"",
        "fsk:Track",
        "fsk:Use",
        "Br tracked",
        "tracked_br",
        "remember_fsk_track",
        "set_track",
        "\"track\" =>",
    ] {
        assert!(!prod.contains(needle), "fsk_view.rs still has {needle}");
    }
    for (name, text) in [
        ("tour.rs", include_str!("../tour.rs")),
        ("app/tours.rs", include_str!("../app/tours.rs")),
        ("screenshot.rs", include_str!("../screenshot.rs")),
        ("main.rs", include_str!("../main.rs")),
        ("app.rs", include_str!("../app.rs")),
    ] {
        for needle in ["fsk:Track", "fsk:Use", "fsk_track", "Track also tracks"] {
            assert!(!text.contains(needle), "{name} still has {needle}");
        }
    }
    // The tour's FSK steps do not mention Track.
    let tour = include_str!("../tour.rs");
    let fsk = &tour[tour.find("const FSK: &[Step]").expect("FSK steps")..];
    let fsk = &fsk[..fsk.find("];").unwrap()];
    assert!(!fsk.contains("Track"), "{fsk}");
    // The `track` screenshot key is unknown: it turns nothing on.
    w.apply_kv("track", "1");
    assert!(!w.params.track && w.params.auto_phase);
}

/// Sessions saved by development builds with `track: true` (D-2): with the manual phase the
/// manual phase is restored (mode manual, its phase, its Br); with the automatic phase the
/// window opens in phase mode at the session's Br, without tracking.
#[test]
fn old_track_sessions_restore_manual_or_phase_mode() {
    let (s, params) = fsk2_pd();
    let mut ak = Ak::new();
    let mut w = window(1, &s, &params, 100.0, (1400.0, 1600.0));
    ak.settle(&mut w);
    let base = serde_json::to_value(w.session_state()).unwrap();
    // track + manual phase.
    let mut v = base.clone();
    v["params"]["track"] = serde_json::json!(true);
    v["params"]["auto_phase"] = serde_json::json!(false);
    v["params"]["phase"] = serde_json::json!(0.37);
    v["params"]["br"] = serde_json::json!(100.02);
    let st: FskState = serde_json::from_value(v).expect("old session (manual)");
    let mut w2 = window(2, &s, &params, 77.0, (1400.0, 1600.0));
    w2.restore_session(&st);
    let nodes = ak.settle(&mut w2);
    assert_no_track_widget(&nodes, "manual session");
    assert!(!w2.params.auto_phase && !w2.params.track);
    assert_eq!(w2.params.phase, 0.37, "the manual phase is restored");
    assert_eq!(w2.params.br, 100.02);
    let r = result(&w2);
    assert_eq!(r.params.timing_mode(), demod::TimingMode::Manual);
    assert_eq!(r.params.br, 100.02);
    assert_eq!(r.params.phase, 0.37);
    assert!(r.timing.eye_contrast.is_none());
    // track + automatic phase.
    let mut v = base;
    v["params"]["track"] = serde_json::json!(true);
    v["params"]["auto_phase"] = serde_json::json!(true);
    v["params"]["br"] = serde_json::json!(100.0);
    let st: FskState = serde_json::from_value(v).expect("old session (auto)");
    let mut w3 = window(3, &s, &params, 77.0, (1400.0, 1600.0));
    w3.restore_session(&st);
    let nodes = ak.settle(&mut w3);
    assert_no_track_widget(&nodes, "auto session");
    assert!(w3.params.auto_phase && !w3.params.track);
    let r = result(&w3);
    assert_eq!(r.params.timing_mode(), demod::TimingMode::Phase);
    assert_eq!(r.params.br, 100.0);
    assert_eq!(r.timing.br_tracked, 100.0);
    assert!(r.timing.locked, "the right Br locks");
    assert!(!w3.header().contains("tracked"), "{}", w3.header());
    let again = serde_json::to_value(w3.session_state()).unwrap();
    assert_eq!(
        again["params"]["track"],
        serde_json::json!(false),
        "saved without it"
    );
}

/// `settings.json` written while the window had `Track` (`fsk_track: true`) with other
/// options: every other option is kept and the field is gone after a save (also on reload).
#[test]
fn settings_with_fsk_track_keep_the_other_options() {
    use crate::settings::Settings;
    let dir = std::env::temp_dir().join(format!("sa-d2-notrack-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let f = dir.join("settings.json");
    let s = Settings {
        show_scales: false,
        wf_sum: true,
        fsk_filter: Some(FskFilterMemory {
            rrc: true,
            value: Some(55.0),
            alpha: 0.4,
        }),
        recent: crate::recent::RecentFiles::from_paths([std::path::PathBuf::from(
            "/nowhere/baudot.wav",
        )]),
        ..Settings::default()
    };
    assert_ne!(s, Settings::default());
    let mut v = serde_json::to_value(&s).unwrap();
    assert!(v.get("fsk_track").is_none(), "no field any more");
    v["fsk_track"] = serde_json::json!(true);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(&f, serde_json::to_string_pretty(&v).unwrap()).unwrap();
    let loaded = Settings::load_from(&f);
    assert_eq!(loaded, s, "the other options survive");
    loaded.save_to(&f).unwrap();
    let text = std::fs::read_to_string(&f).unwrap();
    assert!(!text.contains("fsk_track"), "{text}");
    assert_eq!(Settings::load_from(&f), s);
    let _ = std::fs::remove_dir_all(&dir);
}
