//! V-14 tester suite, WF window level (the VMW panel as the body of a `WaveView`):
//!
//! * the default palette follows the WF's units: SA violet on a phase-detector (Hz) WF, SA red
//!   on any other WF, also when the units change while the VMW is shown, and the raster
//!   texture is recoloured with it;
//! * WaveForm → VMW → WaveForm → VMW keeps the palette picked in the strip menu (real clicks),
//!   also when the WF's units change in between, and also when the pick is the other units'
//!   default (SA red on a Hz WF) or the old sonogram palette SA;
//! * sessions: every palette × `palette_default` true / false / absent × Hz / not, restored
//!   through the WF window (VMW opened before the units are known); save → load → save is
//!   stable; the JSON names of the new palettes; malformed palette values fail cleanly;
//! * `apply_kv("palette", …)` (screenshot key): CLI and UI names, unknown names change
//!   nothing.

use super::*;
use crate::wave_view::{WaveMode, WaveState, WaveView};
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape, pos2, vec2};
use sa_core::Selection;
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

/// A headless egui context with one WF window (`WaveView`) of `signal`.
struct Win {
    ctx: egui::Context,
    time: f64,
    w: WaveView,
    sel: Selection,
    s: Signal,
}

fn flatten(s: &Shape, out: &mut Vec<Shape>) {
    match s {
        Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
        s => out.push(s.clone()),
    }
}

fn find_text(sh: &[Shape], want: &str) -> Option<Rect> {
    sh.iter().find_map(|s| match s {
        Shape::Text(t) if t.galley.text() == want => {
            Some(Rect::from_min_size(t.pos, t.galley.size()))
        }
        _ => None,
    })
}

/// Periodic ±1 keying, 5 s: a raster with structure.
fn keyed() -> Signal {
    let x: Vec<f32> = (0..40_000)
        .map(|k| if (k / 100) % 3 == 0 { 1.0 } else { -1.0 })
        .collect();
    Signal::new(x.into(), SR, "keyed")
}

/// A phase-detector-like output: values in Hz around 1500 ± 200.
fn pd_like() -> Signal {
    let x: Vec<f32> = (0..40_000)
        .map(|k| if (k / 160) % 2 == 0 { 1700.0 } else { 1300.0 })
        .collect();
    Signal::new(x.into(), SR, "pd")
}

impl Win {
    fn new(s: Signal, hz: bool) -> Win {
        let mut w = WaveView::new(7, &s, WaveMode::Signal);
        w.hz_scale = hz;
        Win {
            ctx: egui::Context::default(),
            time: 0.0,
            w,
            sel: Selection::default().with_time(800, 1600),
            s,
        }
    }

    fn frame(&mut self, events: Vec<Event>) -> Vec<Shape> {
        self.time += 0.05;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1500.0, 950.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let (w, sel, s) = (&mut self.w, &mut self.sel, &self.s);
        let out = self.ctx.run_ui(input, |ui| {
            let _ = w.ui(ui, sel, s);
        });
        let mut v = Vec::new();
        for c in &out.shapes {
            flatten(&c.shape, &mut v);
        }
        out.drop_without_applying_deltas();
        v
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn p(&self) -> &VmwPanel {
        self.w.vmw_panel().expect("a VMW panel")
    }

    /// Frames until the VMW raster is drawn with the current palette (30 s at most).
    fn settle(&mut self) {
        let t0 = Instant::now();
        loop {
            self.frame(Vec::new());
            let pal = self.p().palette;
            let ok = {
                let v = self.w.vmw_mut().unwrap();
                v.is_settled() && v.tex_key.is_some_and(|k| k.3 == pal)
            };
            if ok {
                break;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(30),
                "VMW raster did not settle"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        self.frames(1);
    }

    fn click(&mut self, at: Pos2, b: PointerButton) {
        self.time += 1.0;
        let ev = |pressed| Event::PointerButton {
            pos: at,
            button: b,
            pressed,
            modifiers: Modifiers::NONE,
        };
        self.frame(vec![Event::PointerMoved(at)]);
        self.frame(vec![ev(true)]);
        self.frame(vec![ev(false)]);
    }

    /// Right click on the VMW colour strip, then a click on `name` in its menu.
    fn pick_in_strip_menu(&mut self, name: &str) {
        let rr = self.p().raster_rect();
        let left = rr.right() + ui_kit::BAR + color_strip::STRIP_GAP;
        let strip = Rect::from_min_max(
            pos2(left, rr.top()),
            pos2(left + self.p().strip_w, rr.bottom()),
        );
        self.click(strip.center(), PointerButton::Secondary);
        let sh = self.frame(Vec::new());
        for n in Palette::ALL.map(|p| p.name()) {
            assert!(find_text(&sh, n).is_some(), "palette {n} in the strip menu");
        }
        let at = find_text(&sh, name).unwrap_or_else(|| panic!("{name} in the menu"));
        self.click(at.center(), PointerButton::Primary);
        self.frames(2);
    }

    /// The `WaveForm` button of the VMW toolbar (a real click): back to the WF mode.
    fn back_to_wf(&mut self) {
        let sh = self.frame(Vec::new());
        let at = find_text(&sh, "WaveForm").expect("WaveForm button");
        self.click(at.center(), PointerButton::Primary);
        self.frames(1);
        assert!(!self.w.in_vmw(), "back in the WF mode");
    }

    fn open_vmw(&mut self) {
        let (s, sel) = (self.s.clone(), self.sel);
        self.w.open_vmw(&s, &sel);
        assert!(self.w.in_vmw());
        self.settle();
    }

    fn saved(&self) -> (Option<Palette>, Option<bool>) {
        let st = self.p().session_state();
        (st.palette, st.palette_default)
    }
}

/// The colour of the top level is the top of `pal`'s LUT.
fn assert_top_colour(p: &VmwPanel, pal: Palette) {
    let lut = pal.lut();
    let ((_, t), _) = p.levels();
    assert_eq!(
        p.colour_of(t),
        Color32::from_rgb(lut[255][0], lut[255][1], lut[255][2]),
        "{pal:?}"
    );
}

/// VMW opened from a phase-detector (Hz) WF: SA violet; from an amplitude WF: SA red. The
/// raster texture is made with that palette; the session marks it as the default.
#[test]
fn default_follows_the_wf_units_and_recolours_the_raster() {
    for (s, hz, want) in [
        (pd_like(), true, Palette::SaVmwPhase),
        (keyed(), false, Palette::SaVmwRed),
    ] {
        let mut win = Win::new(s, hz);
        win.frames(2);
        win.open_vmw();
        assert_eq!(win.p().palette(), want, "hz {hz}");
        assert_eq!(win.p().tex_key.map(|k| k.3), Some(want), "texture, hz {hz}");
        assert_top_colour(win.p(), want);
        assert_eq!(win.saved(), (Some(want), Some(true)), "hz {hz}");
        // The units change while the VMW is shown (the WF's document became Hz / not Hz):
        // the default follows and the raster is recoloured.
        win.w.hz_scale = !hz;
        win.settle();
        let other = default_palette(!hz);
        assert_eq!(win.p().palette(), other, "units changed from hz {hz}");
        assert_eq!(win.p().tex_key.map(|k| k.3), Some(other));
        assert_top_colour(win.p(), other);
        assert_eq!(win.saved(), (Some(other), Some(true)));
    }
}

/// WaveForm → VMW → WaveForm → VMW keeps the palette picked in the strip menu, with the WF's
/// units changed while in the WF mode; also for a pick equal to a default (SA red on a Hz
/// WF, SA violet on a Hz WF) and for the old sonogram palette SA.
#[test]
fn wf_vmw_wf_vmw_keeps_the_choice() {
    for (start_hz, pick, want) in [
        (true, "Inferno", Palette::Inferno),
        (false, "Viridis", Palette::Viridis),
        (true, "SA red", Palette::SaVmwRed),
        (false, "SA violet", Palette::SaVmwPhase),
        (true, "SA violet", Palette::SaVmwPhase),
        (false, "SA red", Palette::SaVmwRed),
        (true, "SA", Palette::Sa),
        (false, "Grayscale", Palette::Grayscale),
    ] {
        let s = if start_hz { pd_like() } else { keyed() };
        let mut win = Win::new(s, start_hz);
        win.frames(2);
        win.open_vmw();
        assert_eq!(win.p().palette(), default_palette(start_hz));
        win.pick_in_strip_menu(pick);
        assert_eq!(win.p().palette(), want, "{pick}");
        assert_eq!(win.saved(), (Some(want), Some(false)), "{pick}: chosen");
        win.back_to_wf();
        // The document's units change while the WF is shown.
        win.w.hz_scale = !start_hz;
        win.frames(2);
        win.open_vmw();
        assert_eq!(win.p().palette(), want, "{pick}: kept after WF → VMW");
        assert_eq!(win.p().tex_key.map(|k| k.3), Some(want), "{pick}");
        win.back_to_wf();
        win.w.hz_scale = start_hz;
        win.frames(2);
        win.open_vmw();
        assert_eq!(win.p().palette(), want, "{pick}: kept on the second round");
        assert_eq!(win.saved(), (Some(want), Some(false)), "{pick}");
        // And through the WF window's session.
        let st = win.w.session_state();
        let json = serde_json::to_string(&st).unwrap();
        let back: WaveState = serde_json::from_str(&json).unwrap();
        let mut w2 = Win::new(win.s.clone(), !start_hz);
        let (s2, sel2) = (w2.s.clone(), w2.sel);
        w2.w.restore_session(&back, &s2, &sel2);
        w2.settle();
        assert_eq!(
            w2.p().palette(),
            want,
            "{pick}: restored on the other units"
        );
    }
}

/// The default (never picked) also survives WF → VMW → WF → VMW and follows the units.
#[test]
fn wf_vmw_wf_vmw_default_follows() {
    let mut win = Win::new(keyed(), false);
    win.frames(2);
    win.open_vmw();
    assert_eq!(win.p().palette(), Palette::SaVmwRed);
    win.back_to_wf();
    win.w.hz_scale = true;
    win.frames(1);
    win.open_vmw();
    assert_eq!(win.p().palette(), Palette::SaVmwPhase);
    assert_eq!(win.saved(), (Some(Palette::SaVmwPhase), Some(true)));
}

/// What a restored VMW must show: V-14 rules (sessions with `palette_default`: it decides;
/// without: SA → default, other → kept, none → grey).
fn expected(pal: Option<Palette>, def: Option<bool>, hz: bool) -> (Palette, bool) {
    let chosen = match (def, pal) {
        (Some(d), Some(_)) => !d,
        (None, Some(p)) => p != Palette::Sa,
        (_, None) => true,
    };
    let shown = match pal {
        _ if !chosen => default_palette(hz),
        Some(p) => p,
        None => Palette::Grayscale,
    };
    (shown, chosen)
}

/// Sessions through the WF window: every palette × `palette_default` true / false / absent ×
/// a Hz / amplitude WF. The VMW is opened by the restore before the units are applied (as
/// in the app); the first frame applies them. Save → JSON → load → save is stable.
#[test]
fn wf_sessions_every_palette_and_flag() {
    let mut base = Win::new(keyed(), false);
    base.frames(1);
    base.open_vmw();
    let base_ws = base.w.session_state();
    let mut cases = 0;
    for pal in Palette::ALL.map(Some).into_iter().chain([None]) {
        for def in [Some(true), Some(false), None] {
            if pal.is_none() && def.is_some() {
                // Not written by any version (see `flag_without_palette`).
                continue;
            }
            for hz in [false, true] {
                let mut ws = base_ws.clone();
                let mut vs = ws.vmw.unwrap();
                vs.palette = pal;
                vs.palette_default = def;
                ws.vmw = Some(vs);
                ws.vmw_mode = true;
                // Through JSON, as a session file.
                let ws: WaveState =
                    serde_json::from_str(&serde_json::to_string(&ws).unwrap()).unwrap();
                let s = if hz { pd_like() } else { keyed() };
                let mut win = Win::new(s, hz);
                let (s, sel) = (win.s.clone(), win.sel);
                win.w.restore_session(&ws, &s, &sel);
                assert!(win.w.in_vmw(), "{pal:?} {def:?}");
                win.settle();
                let (shown, chosen) = expected(pal, def, hz);
                let what = format!("{pal:?} default {def:?} hz {hz}");
                assert_eq!(win.p().palette(), shown, "{what}");
                assert_eq!(win.p().tex_key.map(|k| k.3), Some(shown), "{what}");
                assert_eq!(
                    win.saved(),
                    (Some(shown), Some(!chosen)),
                    "{what}: re-saved"
                );
                // The other units: a default follows, a choice stays.
                win.w.hz_scale = !hz;
                win.settle();
                let want = if chosen { shown } else { default_palette(!hz) };
                assert_eq!(win.p().palette(), want, "{what}: units changed");
                // Save → load again: same state.
                let ws2 = win.w.session_state();
                let mut again = Win::new(win.s.clone(), !hz);
                let (s, sel) = (again.s.clone(), again.sel);
                again.w.restore_session(&ws2, &s, &sel);
                again.settle();
                assert_eq!(again.p().palette(), want, "{what}: second load");
                assert_eq!(again.saved(), win.saved(), "{what}: stable");
                cases += 1;
            }
        }
    }
    assert_eq!(cases, Palette::ALL.len() * 3 * 2 + 2);
}

/// A hand-edited session with `palette_default` but no palette: no panic, a palette from the
/// rules (grey as before V-6), and the panel works.
#[test]
fn flag_without_palette() {
    for def in [Some(true), Some(false)] {
        let s = keyed();
        let mut p = VmwPanel::new(1, &s, 0, Some(0.05), 0.0);
        let st = VmwState {
            palette: None,
            palette_default: def,
            ..p.session_state()
        };
        p.restore_session(&st);
        p.set_hz_units(true);
        let got = p.palette();
        println!("palette None, palette_default {def:?} → {got:?}");
        assert!(
            got == Palette::Grayscale || got == Palette::SaVmwPhase,
            "{def:?}: {got:?}"
        );
    }
}

/// JSON of the new palettes and the flag: stable names, the flag written always; a session
/// with an unknown palette name or a bad flag fails to parse (an error, no panic); a session
/// without the flag parses (absent).
#[test]
fn session_json_names_and_bad_values() {
    assert_eq!(
        serde_json::to_string(&Palette::SaVmwRed).unwrap(),
        "\"SaVmwRed\""
    );
    assert_eq!(
        serde_json::to_string(&Palette::SaVmwPhase).unwrap(),
        "\"SaVmwPhase\""
    );
    let s = keyed();
    let p = VmwPanel::new(1, &s, 0, Some(0.05), 0.0);
    let v = serde_json::to_value(p.session_state()).unwrap();
    assert_eq!(v["palette"], serde_json::json!("SaVmwRed"));
    assert_eq!(v["palette_default"], serde_json::json!(true));
    let mut m = v.as_object().unwrap().clone();
    m.remove("palette_default");
    let st: VmwState = serde_json::from_value(serde_json::Value::Object(m.clone())).unwrap();
    assert_eq!(st.palette_default, None);
    m.insert("palette_default".into(), serde_json::Value::Null);
    let st: VmwState = serde_json::from_value(serde_json::Value::Object(m.clone())).unwrap();
    assert_eq!(st.palette_default, None, "null = absent");
    for (k, bad) in [
        ("palette", serde_json::json!("SaPurple")),
        ("palette", serde_json::json!(5)),
        ("palette_default", serde_json::json!("yes")),
        ("palette_default", serde_json::json!(1)),
    ] {
        let mut b = m.clone();
        b.insert(k.into(), bad.clone());
        let r: Result<VmwState, _> = serde_json::from_value(serde_json::Value::Object(b));
        assert!(r.is_err(), "{k} = {bad} must not parse");
    }
}

/// `apply_kv("palette", …)` (the screenshot key): CLI names and UI names in any case are a
/// choice; an unknown name changes nothing and is not a choice.
#[test]
fn apply_kv_palette_names() {
    let s = keyed();
    for (name, want) in [
        ("sa-red", Palette::SaVmwRed),
        ("SA_RED", Palette::SaVmwRed),
        ("SA red", Palette::SaVmwRed),
        ("sa violet", Palette::SaVmwPhase),
        ("SAVIOLET", Palette::SaVmwPhase),
        ("sa-violet", Palette::SaVmwPhase),
        ("sa", Palette::Sa),
        ("grey", Palette::Grayscale),
        ("Grayscale", Palette::Grayscale),
        ("inferno", Palette::Inferno),
    ] {
        let mut p = VmwPanel::new(1, &s, 0, Some(0.05), 0.0);
        p.apply_kv("palette", name);
        assert_eq!(p.palette(), want, "{name}");
        p.set_hz_units(true);
        p.set_hz_units(false);
        assert_eq!(p.palette(), want, "{name}: a choice");
        assert_eq!(p.session_state().palette_default, Some(false), "{name}");
    }
    for bad in ["", "purple", "sa-blue", "sa red violet", "SaVmwRed "] {
        let mut p = VmwPanel::new(1, &s, 0, Some(0.05), 0.0);
        p.apply_kv("palette", bad);
        assert_eq!(p.palette(), Palette::SaVmwRed, "'{bad}'");
        assert_eq!(p.session_state().palette_default, Some(true), "'{bad}'");
        p.set_hz_units(true);
        assert_eq!(
            p.palette(),
            Palette::SaVmwPhase,
            "'{bad}': still the default"
        );
    }
}
