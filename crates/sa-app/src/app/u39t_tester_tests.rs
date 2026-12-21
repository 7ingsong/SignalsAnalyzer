//! Tester's U-39 (GitHub #47) tests on the whole application, with real egui events:
//!
//! * Options ▸ Drag to change values off: a drag on every numeric control of real windows
//!   (Signal Generator, Spectrum, PhasePlane, OFDM, Bit viewer) changes nothing and opens no
//!   edit, a click still opens it; on: drags change values; the menu item is what turns it
//!   off; the choice goes into settings.json (`drag_values`), a missing or non-boolean value is
//!   on.
//! * Smoke: in each window the wheel over a control's last digit steps it, a click opens it,
//!   Up steps it, Escape leaves it.
//! * The generator's sample rate (num_field_valid): a step to 0 is refused, typing is free.
//! * Bit viewer: while Width is being edited the arrows edit it and never slip / resize the
//!   raster; with no focus they do.

use super::*;
use egui::accesskit::Role;
use egui::{Event, Modifiers, MouseWheelSource, MouseWheelUnit, PointerButton, Pos2, TouchPhase};
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);

fn app() -> SaApp {
    SaApp::with_context(egui::Context::default(), None, Default::default())
}

/// A node of the AccessKit tree (spin buttons, text inputs, labels).
#[derive(Debug, Clone)]
struct Spin {
    role: Role,
    rect: egui::Rect,
    value: Option<f64>,
    text: Option<String>,
    disabled: bool,
}

/// One frame with `events`; the spin buttons of the frame, sorted top to bottom, left to right.
fn frame(a: &mut SaApp, events: Vec<Event>) -> Vec<Spin> {
    spins(&frame_nodes(a, events))
}

fn spins(nodes: &[Spin]) -> Vec<Spin> {
    nodes
        .iter()
        .filter(|n| n.role == Role::SpinButton)
        .cloned()
        .collect()
}

/// One frame with `events`; spin buttons, text inputs and labels, sorted.
fn frame_nodes(a: &mut SaApp, events: Vec<Event>) -> Vec<Spin> {
    let ctx = a.ctx.clone();
    ctx.enable_accesskit();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, SCREEN)),
        events,
        ..Default::default()
    };
    let mut f = eframe::Frame::_new_kittest();
    let mut out = ctx.run_ui(input, |ui| eframe::App::ui(a, ui, &mut f));
    let upd = out.platform_output.accesskit_update.take();
    out.drop_without_applying_deltas();
    let mut v: Vec<Spin> = upd
        .map(|u| {
            u.nodes
                .iter()
                .filter_map(|(_, n)| {
                    let b = n.bounds()?;
                    Some(Spin {
                        role: n.role(),
                        text: n.label().or(n.value()).map(str::to_string),
                        rect: egui::Rect::from_min_max(
                            egui::pos2(b.x0 as f32, b.y0 as f32),
                            egui::pos2(b.x1 as f32, b.y1 as f32),
                        ),
                        value: n.numeric_value(),
                        disabled: n.is_disabled(),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    v.sort_by(|a, b| {
        (a.rect.min.y.round(), a.rect.min.x)
            .partial_cmp(&(b.rect.min.y.round(), b.rect.min.x))
            .unwrap()
    });
    v
}

fn frames(a: &mut SaApp, n: usize) -> Vec<Spin> {
    let mut s = Vec::new();
    for _ in 0..n {
        s = frame(a, vec![]);
    }
    s
}

fn pump(a: &mut SaApp, what: &str, done: impl Fn(&SaApp) -> bool) {
    let t0 = Instant::now();
    loop {
        a.poll_jobs();
        if done(a) && a.jobs.is_empty() {
            return;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(60),
            "{what}: timed out; errors {:?}",
            a.errors
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A short QPSK record (1 s at 8 kHz) opened as a file (its sonogram window and views).
fn doc(a: &mut SaApp) -> DocId {
    use crate::loader::LoadSource;
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: 8000.0,
        carrier: 1800.0,
        baud: 1200.0,
        len: 8_000,
        amp: 0.3,
        complex: false,
        seed: 5,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 30.0, 6);
    let dir = std::env::temp_dir().join(format!("sa-u39t-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let k = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("u39t-{k}.wav"));
    sa_io::write_wav_file(&path, &x, 8000.0, sa_io::WavSampleFormat::Float32).unwrap();
    let n = a.graph.len();
    a.start_load(path, LoadSource::Wav(ChannelSelection::LEFT));
    pump(a, "open", |a| a.graph.len() == n + 1);
    *a.graph.ids().last().unwrap()
}

/// A fresh app showing one window of `kind`; its spin buttons after the window settled.
fn open_kind(kind: &str) -> (SaApp, Vec<Spin>) {
    let mut a = app();
    match kind {
        "generator" => a.generator.open = true,
        "bits" => {
            let bits: Vec<u8> = (0..4000).map(|k| ((k * 7 / 3) & 1) as u8).collect();
            let mut w = crate::bits_view::BitWin::new(a.win_id(), "bits", bits);
            let t0 = Instant::now();
            while !w.is_settled() {
                assert!(t0.elapsed() < Duration::from_secs(60));
                std::thread::sleep(Duration::from_millis(5));
            }
            a.bitwins.push(w);
        }
        _ => {
            let d = doc(&mut a);
            frames(&mut a, 2);
            match kind {
                "sonogram" => {}
                "spectrum" => a.open_spectrum(d),
                "phaseplane" => a.open_phaseplane(d),
                "wave" => a.open_wave(d),
                "ofdm" => a.open_ofdm(d, None),
                _ => unreachable!(),
            }
        }
    }
    frames(&mut a, 3);
    pump(&mut a, kind, |_| true);
    // The OFDM window's own jobs (analytic signal…) end before its controls are read.
    let t0 = Instant::now();
    loop {
        frames(&mut a, 1);
        if a.ofdms.iter_mut().all(|w| w.is_settled()) {
            break;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(120),
            "{kind}: not settled"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    pump(&mut a, kind, |_| true);
    let s = frames(&mut a, 3);
    (a, s)
}

fn press(a: &mut SaApp, p: Pos2, pressed: bool) -> Vec<Spin> {
    frame(
        a,
        vec![Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        }],
    )
}

fn click(a: &mut SaApp, p: Pos2) -> Vec<Spin> {
    frame(a, vec![Event::PointerMoved(p)]);
    press(a, p, true);
    press(a, p, false);
    frames(a, 2)
}

fn drag(a: &mut SaApp, from: Pos2, dx: f32) -> Vec<Spin> {
    frame(a, vec![Event::PointerMoved(from)]);
    press(a, from, true);
    for i in 1..=8 {
        frame(
            a,
            vec![Event::PointerMoved(
                from + egui::vec2(dx * i as f32 / 8.0, 0.0),
            )],
        );
    }
    press(a, from + egui::vec2(dx, 0.0), false);
    pump(a, "after drag", |_| true);
    frames(a, 3)
}

fn notch(lines: f32) -> Event {
    Event::MouseWheel {
        unit: MouseWheelUnit::Line,
        delta: egui::vec2(0.0, lines),
        phase: TouchPhase::Move,
        source: MouseWheelSource::Wheel,
        modifiers: Modifiers::NONE,
    }
}

fn wheel(a: &mut SaApp, at: Pos2, lines: f32) -> Vec<Spin> {
    frame(a, vec![Event::PointerMoved(at + egui::vec2(-6.0, 0.0))]);
    frame(a, vec![Event::PointerMoved(at)]);
    frame(a, vec![notch(lines)]);
    pump(a, "after wheel", |_| true);
    frames(a, 3)
}

fn key(a: &mut SaApp, k: egui::Key, m: Modifiers) -> Vec<Spin> {
    for pressed in [true, false] {
        frame(
            a,
            vec![Event::Key {
                key: k,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers: m,
            }],
        );
    }
    frames(a, 1)
}

fn focused(a: &SaApp) -> bool {
    a.ctx.memory(|m| m.focused().is_some())
}

/// Values of the spin buttons (by position).
fn values(s: &[Spin]) -> Vec<Option<f64>> {
    s.iter().map(|x| x.value).collect()
}

/// Kinds with numeric controls in their default view.
const WITH_SPINS: [&str; 7] = [
    "generator",
    "sonogram",
    "spectrum",
    "phaseplane",
    "wave",
    "ofdm",
    "bits",
];

/// Options ▸ Drag to change values off: a drag on every enabled numeric control of a real
/// window changes no value of the window and opens no edit; a click still opens the edit. On:
/// the same drags change values.
#[test]
fn u39t_drag_off_changes_nothing_in_real_windows() {
    let (_b, base) = open_kind("sonogram");
    for kind in WITH_SPINS {
        let (mut a, s0) = open_kind(kind);
        let n = s0.iter().filter(|s| !s.disabled).count();
        assert!(n > 0, "{kind}: no enabled numeric control: {s0:?}");
        let ctx = a.ctx.clone();
        a.choose_drag_values(&ctx, false);
        let before = values(&frames(&mut a, 2));
        for i in 0..s0.len() {
            let s = frames(&mut a, 1);
            assert_eq!(s.len(), s0.len(), "{kind}: the controls changed");
            if s[i].disabled {
                continue;
            }
            let after = drag(&mut a, s[i].rect.center(), 90.0);
            assert_eq!(
                values(&after),
                before,
                "{kind}: drag on control {i} changed a value"
            );
            assert!(
                !focused(&a),
                "{kind}: a drag on control {i} opened the edit"
            );
            let after = drag(&mut a, s[i].rect.center(), -90.0);
            assert_eq!(values(&after), before, "{kind}: drag left on control {i}");
        }
        // A click still opens the edit.
        if let Some(&i) = own(kind, &s0, &base).first() {
            click(&mut a, s0[i].rect.center());
            assert!(focused(&a), "{kind}: a click opens the edit with drag off");
        }
        key(&mut a, egui::Key::Escape, Modifiers::NONE);
        frames(&mut a, 2);
        assert!(!focused(&a));
        // On: drags change values.
        a.choose_drag_values(&ctx, true);
        let before = values(&frames(&mut a, 2));
        let mut moved = 0;
        for i in 0..s0.len() {
            let s = frames(&mut a, 1);
            if s.len() != s0.len() || s[i].disabled {
                continue;
            }
            let v0 = s[i].value;
            let dx = if v0.is_some_and(|v| v > 0.0) {
                -90.0
            } else {
                90.0
            };
            let after = drag(&mut a, s[i].rect.center(), dx);
            if after.len() == s0.len() && after[i].value != v0 {
                moved += 1;
            }
        }
        assert!(
            moved > 0 || own(kind, &s0, &base).is_empty(),
            "{kind}: no drag changed a value with the option on ({before:?})"
        );
    }
}

/// The window's own controls: for a module window, not the document's sonogram fields (Fl /
/// Fu, under the module window).
fn own(kind: &str, s: &[Spin], base: &[Spin]) -> Vec<usize> {
    (0..s.len())
        .filter(|&i| !s[i].disabled)
        .filter(|&i| {
            matches!(kind, "sonogram" | "generator" | "bits")
                || !base
                    .iter()
                    .any(|b| b.rect.distance_sq_to_pos(s[i].rect.center()) < 1.0)
        })
        .collect()
}

/// The control at `r` has a disabled ▶ right of it (its range has no room upwards).
fn pinned(a: &mut SaApp, r: egui::Rect) -> bool {
    frame_nodes(a, vec![]).iter().any(|n| {
        n.role == Role::Button
            && n.text.as_deref() == Some("▶")
            && n.disabled
            && n.rect.min.x >= r.max.x - 1.0
            && n.rect.min.x - r.max.x < 30.0
            && (n.rect.center().y - r.center().y).abs() < 6.0
    })
}

/// Smoke over every window kind with numeric controls: the wheel over the last digit of each
/// own enabled control steps it; a click opens it, Up steps it, Escape leaves it.
#[test]
fn u39t_smoke_wheel_click_up_escape_in_every_window() {
    let (_b, base) = open_kind("sonogram");
    for kind in WITH_SPINS {
        let (mut a, s0) = open_kind(kind);
        let mine = own(kind, &s0, &base);
        if mine.is_empty() {
            // The WF window's own control (RRC α) is disabled without RRC.
            assert_eq!(kind, "wave", "{kind}: no own enabled control");
            continue;
        }
        for &i in &mine {
            let s = frames(&mut a, 1);
            let r = s[i].rect;
            let v0 = s[i].value.unwrap();
            // Wheel down when there is room below (a range end at 0 / 1 is common), else up.
            let lines = if v0 > 1.0 { -1.0 } else { 1.0 };
            let s = wheel(&mut a, egui::pos2(r.right() - 3.0, r.center().y), lines);
            let v1 = s[i].value.unwrap();
            if v1 == v0 && pinned(&mut a, r) {
                // A range of one value (OFDM Current LS 0…0 on a short record: ▶ disabled).
                continue;
            }
            assert!(
                (v1 - v0) * lines as f64 > 0.0,
                "{kind}: the wheel did not step control {i} at {r:?}: {v0} -> {v1}"
            );
            assert!(!focused(&a), "{kind}");
        }
        let i = mine[0];
        let r = s0[i].rect;
        let v1 = frames(&mut a, 1)[i].value.unwrap();
        click(&mut a, r.center());
        assert!(focused(&a), "{kind}: a click opens the edit");
        key(&mut a, egui::Key::ArrowUp, Modifiers::NONE);
        key(&mut a, egui::Key::Escape, Modifiers::NONE);
        let s = frames(&mut a, 2);
        assert!(!focused(&a), "{kind}: Escape leaves the edit");
        let v2 = s[i].value.unwrap();
        assert!(
            v2 > v1,
            "{kind}: Up while editing did not step: {v1} -> {v2}"
        );
    }
}

/// The Options menu item (a real click) is what switches every control: after unticking it a
/// drag in the Spectrum window changes nothing; ticking it again lets drags change values.
#[test]
fn u39t_options_menu_click_reaches_the_windows() {
    let (mut a, s0) = open_kind("spectrum");
    let item = |a: &mut SaApp, label: &str| -> Option<Pos2> {
        frame_nodes(a, vec![]);
        frame_nodes(a, vec![])
            .iter()
            .find(|n| n.text.as_deref() == Some(label))
            .map(|n| n.rect.center())
    };
    let toggle = |a: &mut SaApp| {
        let opts = item(a, "Options").expect("Options menu");
        click(a, opts);
        let it = item(a, "Drag to change values").expect("menu item");
        click(a, it);
        key(a, egui::Key::Escape, Modifiers::NONE);
        frames(a, 2);
    };
    toggle(&mut a);
    assert!(!crate::ui_kit::drag_values(&a.ctx));
    assert!(!a.settings.drag_values);
    let i = s0.iter().position(|s| !s.disabled).unwrap();
    let before = values(&frames(&mut a, 2));
    let after = drag(&mut a, s0[i].rect.center(), -80.0);
    assert_eq!(values(&after), before, "drag after unticking the menu item");
    toggle(&mut a);
    assert!(crate::ui_kit::drag_values(&a.ctx));
    let after = drag(&mut a, s0[i].rect.center(), -80.0);
    assert_ne!(values(&after), before, "drag after ticking it again");
}

/// settings.json: the app's choice is written as `drag_values` and read back; a file without
/// the key, or with a value that is not a boolean, gives on (the other options kept).
#[test]
fn u39t_settings_json_drag_values() {
    use crate::settings::Settings;
    let dir = std::env::temp_dir().join(format!("sa-u39t-settings-{}", std::process::id()));
    let f = dir.join("settings.json");
    let mut a = app();
    let ctx = a.ctx.clone();
    a.choose_drag_values(&ctx, false);
    a.settings.save_to(&f).unwrap();
    let text = std::fs::read_to_string(&f).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(json["drag_values"], serde_json::json!(false), "{text}");
    assert!(!Settings::load_from(&f).drag_values);
    a.choose_drag_values(&ctx, true);
    a.settings.save_to(&f).unwrap();
    assert!(Settings::load_from(&f).drag_values);
    // Missing key / non-boolean values: on; the file's other options are kept.
    let mut base = json.clone();
    base["show_scales"] = serde_json::json!(false);
    base.as_object_mut().unwrap().remove("drag_values");
    std::fs::write(&f, base.to_string()).unwrap();
    let s = Settings::load_from(&f);
    assert!(s.drag_values && !s.show_scales, "missing key");
    for bad in [
        serde_json::json!("false"),
        serde_json::json!("off"),
        serde_json::json!(0),
        serde_json::json!(1),
        serde_json::json!(null),
        serde_json::json!([]),
        serde_json::json!({"on": false}),
    ] {
        let mut j = base.clone();
        j["drag_values"] = bad.clone();
        std::fs::write(&f, j.to_string()).unwrap();
        let s = Settings::load_from(&f);
        assert!(s.drag_values, "{bad}");
        assert!(!s.show_scales, "{bad}: the other options kept");
    }
    let mut j = base.clone();
    j["drag_values"] = serde_json::json!(false);
    std::fs::write(&f, j.to_string()).unwrap();
    assert!(!Settings::load_from(&f).drag_values);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The text input right of the label `label` (same row).
fn input_right_of(nodes: &[Spin], label: &str) -> Spin {
    let l = nodes
        .iter()
        .find(|n| n.role == Role::Label && n.text.as_deref() == Some(label))
        .unwrap_or_else(|| panic!("no label {label}"))
        .rect;
    nodes
        .iter()
        .filter(|n| {
            n.role == Role::TextInput
                && n.rect.min.x >= l.max.x - 1.0
                && (n.rect.center().y - l.center().y).abs() < 8.0
        })
        .min_by(|a, b| a.rect.min.x.total_cmp(&b.rect.min.x))
        .unwrap_or_else(|| panic!("no input right of {label}"))
        .clone()
}

/// The Signal Generator's Sample rate (num_field_valid, > 0): the wheel steps it, a step to 0
/// is refused, typing an invalid value is not (the dialog checks it on Open / Save).
#[test]
fn u39t_generator_sample_rate_steps_stay_valid() {
    let mut a = app();
    a.generator.open = true;
    a.generator.spec.sr = 3000.0;
    frames(&mut a, 3);
    let nodes = frame_nodes(&mut a, vec![]);
    let sr = input_right_of(&nodes, "Sample rate, Hz");
    // The thousands digit is the first one, at the left of the text.
    let p = egui::pos2(sr.rect.left() + 6.0, sr.rect.center().y);
    wheel(&mut a, p, -2.0);
    assert_eq!(a.generator.spec.sr, 1000.0, "3000 − 2 × 1000");
    wheel(&mut a, p, -1.0);
    assert_eq!(a.generator.spec.sr, 1000.0, "a step to 0 is refused");
    wheel(&mut a, p, -3.0);
    assert_eq!(a.generator.spec.sr, 1000.0, "a step below 0 is refused");
    wheel(&mut a, p, 1.0);
    assert_eq!(a.generator.spec.sr, 2000.0);
    // Duration (≥ 0) at 0: down refused, up fine.
    a.generator.spec.dur = 0.0;
    frames(&mut a, 2);
    let nodes = frame_nodes(&mut a, vec![]);
    let dur = input_right_of(&nodes, "Duration, s");
    let p = egui::pos2(dur.rect.left() + 6.0, dur.rect.center().y);
    wheel(&mut a, p, -1.0);
    assert_eq!(a.generator.spec.dur, 0.0, "duration below 0 refused");
    wheel(&mut a, p, 1.0);
    assert_eq!(a.generator.spec.dur, 1.0);
    // Typing is free: "-5" + Enter in the sample rate.
    let nodes = frame_nodes(&mut a, vec![]);
    let sr = input_right_of(&nodes, "Sample rate, Hz");
    click(&mut a, sr.rect.center());
    assert!(focused(&a));
    key(&mut a, egui::Key::A, Modifiers::COMMAND);
    frame(&mut a, vec![Event::Text("-5".into())]);
    key(&mut a, egui::Key::Enter, Modifiers::NONE);
    frames(&mut a, 2);
    assert_eq!(a.generator.spec.sr, -5.0, "typed values are not restricted");
}

// ------------------------------------------------------------------ Bit viewer keys

/// A bare egui context running one Bit viewer window.
struct Bits {
    ctx: egui::Context,
    w: crate::bits_view::BitWin,
    time: f64,
    nodes: Vec<Spin>,
}

impl Bits {
    fn new() -> Bits {
        let bits: Vec<u8> = (0..4000).map(|k| ((k * 7 / 3) & 1) as u8).collect();
        let mut w = crate::bits_view::BitWin::new(1, "bits", bits);
        let t0 = Instant::now();
        while !w.is_settled() {
            assert!(t0.elapsed() < Duration::from_secs(60));
            std::thread::sleep(Duration::from_millis(5));
        }
        let mut b = Bits {
            ctx: egui::Context::default(),
            w,
            time: 0.0,
            nodes: Vec::new(),
        };
        b.frames(3);
        b
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.05;
        self.ctx.enable_accesskit();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                egui::vec2(900.0, 700.0),
            )),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let w = &mut self.w;
        let mut out = self.ctx.run_ui(input, |ui| w.ui(ui));
        let upd = out.platform_output.accesskit_update.take();
        out.drop_without_applying_deltas();
        self.nodes = upd
            .map(|u| {
                u.nodes
                    .iter()
                    .filter_map(|(_, n)| {
                        let b = n.bounds()?;
                        Some(Spin {
                            role: n.role(),
                            rect: egui::Rect::from_min_max(
                                egui::pos2(b.x0 as f32, b.y0 as f32),
                                egui::pos2(b.x1 as f32, b.y1 as f32),
                            ),
                            value: n.numeric_value(),
                            text: n.label().or(n.value()).map(str::to_string),
                            disabled: n.is_disabled(),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(vec![]);
        }
    }

    fn key(&mut self, k: egui::Key) {
        for pressed in [true, false] {
            self.frame(vec![Event::Key {
                key: k,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers: Modifiers::NONE,
            }]);
        }
        self.frames(1);
    }

    /// The spin button right of `label` on its row (it may be in edit mode: a text input).
    fn field(&self, label: &str) -> Spin {
        let l = self
            .nodes
            .iter()
            .find(|n| n.role == Role::Label && n.text.as_deref() == Some(label))
            .unwrap_or_else(|| panic!("no label {label}"))
            .rect;
        self.nodes
            .iter()
            .filter(|n| {
                matches!(n.role, Role::SpinButton | Role::TextInput)
                    && n.rect.min.x >= l.max.x - 1.0
                    && (n.rect.center().y - l.center().y).abs() < 8.0
            })
            .min_by(|a, b| a.rect.min.x.total_cmp(&b.rect.min.x))
            .unwrap_or_else(|| panic!("no field right of {label}"))
            .clone()
    }

    /// Width and Slip as shown (spin buttons; a field in edit mode reads its text).
    fn width_slip(&self) -> (f64, f64) {
        let v = |s: Spin| {
            s.value
                .or_else(|| s.text.as_deref().and_then(|t| t.trim().parse().ok()))
                .unwrap_or(f64::NAN)
        };
        (v(self.field("Width")), v(self.field("Slip")))
    }
}

/// Bit viewer: with the pointer over the raster and no focus, → slips one bit and ↓ widens by
/// Step; while Width is being edited, ↑ / ↓ step its digit and ← / → never slip the raster.
#[test]
fn u39t_bit_viewer_keys_go_to_the_focused_field_only() {
    let mut b = Bits::new();
    let raster = egui::pos2(40.0, 450.0);
    b.frame(vec![Event::PointerMoved(raster)]);
    let (w0, s0) = b.width_slip();
    // Step field: 1 by default (the explore run); ↓ widens by it.
    b.key(egui::Key::ArrowRight);
    b.key(egui::Key::ArrowDown);
    let (w1, s1) = b.width_slip();
    assert_eq!(s1, s0 + 1.0, "→ slips without a focus");
    assert!(w1 > w0, "↓ widens without a focus: {w0} -> {w1}");
    // Edit Width.
    let wf = b.field("Width").rect;
    b.frame(vec![Event::PointerMoved(wf.center())]);
    for pressed in [true, false] {
        b.frame(vec![Event::PointerButton {
            pos: wf.center(),
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        }]);
    }
    b.frames(1);
    assert!(b.ctx.memory(|m| m.focused().is_some()), "editing Width");
    // Back over the raster (the raster's keys need the pointer there).
    b.frame(vec![Event::PointerMoved(raster)]);
    b.key(egui::Key::ArrowUp);
    let (w2, s2) = b.width_slip();
    assert_eq!(
        w2,
        w1 + 1.0,
        "↑ steps Width's units digit (the raster's ↑ would narrow)"
    );
    assert_eq!(s2, s1);
    for k in [
        egui::Key::ArrowLeft,
        egui::Key::ArrowRight,
        egui::Key::ArrowRight,
        egui::Key::ArrowLeft,
    ] {
        b.key(k);
        assert_eq!(
            b.width_slip().1,
            s1,
            "{k:?} slipped the raster while Width had the focus"
        );
    }
    b.key(egui::Key::ArrowDown);
    assert_eq!(b.width_slip(), (w1, s1), "↓ steps Width back");
    // Leave the field; the keys reach the raster again.
    b.key(egui::Key::Enter);
    b.frames(1);
    assert!(b.ctx.memory(|m| m.focused().is_none()));
    b.frame(vec![Event::PointerMoved(raster + egui::vec2(4.0, 0.0))]);
    b.key(egui::Key::ArrowRight);
    assert_eq!(b.width_slip().1, s1 + 1.0, "→ slips again without a focus");
}
