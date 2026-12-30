//! Tester's tests of U-35 (Options ▸ Default palette) and S-9 in the app:
//!
//! * workflow: Options ▸ Default palette by clicks → new sonogram, VMW and Harmonics windows
//!   take it; windows already open and explicit choices are kept; "restart" (the settings
//!   written and read back, handed to a new app) → the same defaults and radios;
//! * the Harmonics (X^N) window's sonogram: the default when it opens, an explicit choice
//!   kept over a recalculation and a later default change;
//! * settings.json: an old file without the fields, an unknown name in one field resets only
//!   that field, the whole-file reset for wrong types elsewhere still drops the palettes too;
//! * the Large cursor-mark outline floor: Bipolar's middle `lut[128]`, others `lut[0]`.

use super::*;
use crate::loader::LoadSource;
use crate::settings::Settings;
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, pos2};
use sa_render::Palette;
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;
const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);

struct Run {
    a: SaApp,
    time: f64,
    upd: Option<egui::accesskit::TreeUpdate>,
}

impl Run {
    fn with(opts: StartupOptions) -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, opts),
            time: 0.0,
            upd: None,
        }
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let ctx = self.a.ctx.clone();
        ctx.enable_accesskit();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SCREEN)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let mut out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
        self.upd = out.platform_output.accesskit_update.take();
        out.drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn click(&mut self, p: Pos2) {
        self.time += 1.0;
        let ev = |pressed| Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(vec![ev(true)]);
        self.frame(vec![ev(false)]);
        self.frames(2);
    }

    fn find_all(&self, label: &str) -> Vec<(Pos2, Option<bool>)> {
        let Some(upd) = self.upd.as_ref() else {
            return Vec::new();
        };
        let mut v: Vec<_> = upd
            .nodes
            .iter()
            .filter(|(_, n)| n.label() == Some(label))
            .filter_map(|(_, n)| {
                let b = n.bounds()?;
                let on = n.toggled().map(|t| t == egui::accesskit::Toggled::True);
                Some((
                    pos2(((b.x0 + b.x1) / 2.0) as f32, ((b.y0 + b.y1) / 2.0) as f32),
                    on,
                ))
            })
            .collect();
        v.sort_by(|a, b| a.0.y.total_cmp(&b.0.y));
        v
    }

    fn click_label(&mut self, label: &str, nth: usize) {
        let all = self.find_all(label);
        let Some(&(p, _)) = all.get(nth) else {
            panic!("no widget {label:?} #{nth}");
        };
        self.click(p);
    }

    fn open_menu(&mut self) {
        self.frames(1);
        self.click_label("Options", 0);
        self.click_label("Default palette", 0);
    }

    /// Close the open menu (Escape).
    fn close_menu(&mut self) {
        self.frame(vec![Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }]);
        self.frames(2);
    }

    /// Toggle state of `label` in the Sonogram (`0`) or VMW (`1`) group.
    fn radio(&self, label: &str, group: usize) -> Option<bool> {
        let all = self.find_all(label);
        let k = if label == "Auto (SA)" { 0 } else { group };
        all.get(k).and_then(|x| x.1)
    }

    fn pump(&mut self, what: &str, done: impl Fn(&SaApp) -> bool) {
        let t0 = Instant::now();
        loop {
            self.a.poll_jobs();
            if done(&self.a) && self.a.jobs.is_empty() {
                return;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(60),
                "{what}: timed out; errors {:?}",
                self.a.errors
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn open(&mut self, path: &Path) -> DocId {
        let n = self.a.graph.len();
        self.a
            .start_load(path.to_path_buf(), LoadSource::Wav(ChannelSelection::LEFT));
        self.pump("open", |a| a.graph.len() == n + 1);
        self.frames(3);
        *self.a.graph.ids().last().unwrap()
    }

    fn sono_palette(&self, id: DocId) -> Palette {
        self.a.views[&id].sono.palette
    }

    fn vmw_palette_of(&mut self, id: DocId) -> Palette {
        self.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(800, 960);
        self.a.handle_action(id, ViewAction::Vmw);
        let t0 = Instant::now();
        loop {
            self.frames(1);
            let w = self.a.views.get_mut(&id).and_then(|v| v.wave.as_mut());
            if let Some(v) = w.and_then(|w| w.vmw_mut())
                && v.is_settled()
            {
                return v.palette();
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "VMW raster");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// Open the Harmonics window of `id` (H band around the FSK tones) and wait for (q).
    fn harmonics(&mut self, id: DocId) -> u64 {
        self.a.graph.get_mut(id).unwrap().selection = Selection::default()
            .with_time(200, 39_000)
            .with_freq(1300.0, 1700.0);
        let n = self.a.harmonics.len();
        self.a.handle_action(id, ViewAction::Harmonics);
        self.frames(3);
        assert_eq!(self.a.harmonics.len(), n + 1, "a Harmonics window");
        self.settle_harm();
        self.a.harmonics.last().unwrap().id
    }

    fn settle_harm(&mut self) {
        self.pump("X^N", |x| {
            x.harmonics.iter().all(|h| h.q.is_some() && !h.computing)
        });
        self.frames(3);
    }

    fn harm_palette(&mut self, win: u64) -> Palette {
        let h = self.a.harmonics.iter_mut().find(|h| h.id == win).unwrap();
        h.sono_mut().expect("the (q) sonogram").palette
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u35t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn fsk_wav(d: &Path, name: &str) -> PathBuf {
    let p = sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1500.0,
        shift: 400.0,
        levels: 2,
        baud: 50.0,
        len: 40_000,
        amp: 0.5,
        complex: false,
        seed: 5,
    };
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), 30.0, 11);
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

/// The full workflow: change both defaults by clicks, open new windows (sonogram, VMW,
/// Harmonics) and check their palettes; a window opened before keeps SA; "restart" through
/// settings.json and check again, also the radios of the new app.
#[test]
fn workflow_change_defaults_open_windows_restart() {
    let d = tmp("wf");
    let f = d.join("settings.json");
    let mut r = Run::with(StartupOptions::default());
    let old = r.open(&fsk_wav(&d, "old.wav"));
    assert_eq!(r.sono_palette(old), Palette::Sa);
    // Options ▸ Default palette ▸ Sonogram: Bipolar; ▸ VMW: Viridis.
    r.open_menu();
    r.click_label(Palette::Bipolar.name(), 0);
    r.close_menu();
    r.open_menu();
    r.click_label("Viridis", 1);
    r.close_menu();
    assert_eq!(
        (r.a.settings.sonogram_palette, r.a.settings.vmw_palette),
        (Palette::Bipolar, Some(Palette::Viridis))
    );
    assert_eq!(r.sono_palette(old), Palette::Sa, "an open window keeps SA");
    let new = r.open(&fsk_wav(&d, "new.wav"));
    assert_eq!(r.sono_palette(new), Palette::Bipolar, "new sonogram window");
    assert_eq!(r.vmw_palette_of(new), Palette::Viridis, "new VMW raster");
    assert_eq!(r.vmw_palette_of(old), Palette::Viridis, "a VMW opened now");
    let h_new = r.harmonics(new);
    assert_eq!(
        r.harm_palette(h_new),
        Palette::Bipolar,
        "Harmonics of a new window"
    );
    let h_old = r.harmonics(old);
    // U-19: the (q) sonogram takes its document window's display settings, palette included,
    // so a document window still in SA gives an SA Harmonics window.
    let p_old = r.harm_palette(h_old);
    eprintln!("Harmonics of a window opened before the change: {p_old:?}");
    assert_eq!(p_old, r.sono_palette(old));
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);

    // Restart: what the app would write, read back as the next start reads it.
    r.a.settings.save_to(&f).unwrap();
    drop(r);
    let s = Settings::load_from(&f);
    assert_eq!(
        (s.sonogram_palette, s.vmw_palette),
        (Palette::Bipolar, Some(Palette::Viridis))
    );
    // `with_context` reads no settings.json under cfg(test); the start applies
    // `opts.x.unwrap_or(settings.x)`, so the loaded values go in as the options would.
    let mut q = Run::with(StartupOptions {
        sonogram_palette: Some(s.sonogram_palette),
        vmw_palette: Some(s.vmw_palette),
        ..Default::default()
    });
    q.open_menu();
    assert_eq!(q.radio(Palette::Bipolar.name(), 0), Some(true));
    assert_eq!(q.radio("Viridis", 1), Some(true));
    assert_eq!(q.radio("SA", 0), Some(false));
    assert_eq!(q.radio("Auto (SA)", 1), Some(false));
    q.close_menu();
    let a = q.open(&fsk_wav(&d, "again.wav"));
    assert_eq!(q.sono_palette(a), Palette::Bipolar);
    assert_eq!(q.vmw_palette_of(a), Palette::Viridis);
    let h = q.harmonics(a);
    assert_eq!(q.harm_palette(h), Palette::Bipolar);
    assert!(q.a.errors.is_empty(), "{:?}", q.a.errors);
    drop(q);
    crate::palette_defaults::set_sonogram(Palette::Sa);
    crate::palette_defaults::set_vmw(None);
    let _ = std::fs::remove_dir_all(&d);
}

/// The Harmonics window's own sonogram: a palette chosen there survives a recalculation
/// (another N) and a later change of the default.
#[test]
fn harmonics_explicit_palette_not_overridden() {
    let d = tmp("harm");
    let mut r = Run::with(StartupOptions {
        sonogram_palette: Some(Palette::Inferno),
        ..Default::default()
    });
    let a = r.open(&fsk_wav(&d, "a.wav"));
    assert_eq!(r.sono_palette(a), Palette::Inferno);
    let h = r.harmonics(a);
    assert_eq!(r.harm_palette(h), Palette::Inferno);
    // The user picks Viridis in the (q) window.
    {
        let w = r.a.harmonics.iter_mut().find(|x| x.id == h).unwrap();
        w.sono_mut().unwrap().palette = Palette::Viridis;
    }
    r.a.choose_sonogram_palette(Palette::Bipolar);
    // X^4: a new (q) sonogram replaces the old one (adopting its settings).
    {
        let w = r.a.harmonics.iter_mut().find(|x| x.id == h).unwrap();
        w.set_bar(None, Some(4));
    }
    r.a.handle_harm(h, HarmonicsAction::Compute);
    r.settle_harm();
    let w = r.a.harmonics.iter_mut().find(|x| x.id == h).unwrap();
    assert_eq!(w.params().0, 4);
    assert_eq!(
        w.sono_mut().unwrap().palette,
        Palette::Viridis,
        "the window's own choice survives a recalculation and the new default"
    );
    assert_eq!(
        r.sono_palette(a),
        Palette::Inferno,
        "document window unchanged"
    );
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    drop(r);
    crate::palette_defaults::set_sonogram(Palette::Sa);
    let _ = std::fs::remove_dir_all(&d);
}

/// An explicit palette on an open sonogram window (Tools ▸ Palette) is not touched by a
/// change of the default; a window opened after it takes the new default.
#[test]
fn explicit_window_palette_not_overridden_by_default() {
    let d = tmp("expl");
    let mut r = Run::with(StartupOptions::default());
    let a = r.open(&fsk_wav(&d, "a.wav"));
    r.a.views.get_mut(&a).unwrap().sono.palette = Palette::Green;
    for p in [Palette::Bipolar, Palette::Viridis, Palette::Sa] {
        r.a.choose_sonogram_palette(p);
        r.frames(2);
        assert_eq!(r.sono_palette(a), Palette::Green, "after default {p:?}");
    }
    r.a.choose_sonogram_palette(Palette::Bipolar);
    let b = r.open(&fsk_wav(&d, "b.wav"));
    assert_eq!(r.sono_palette(b), Palette::Bipolar);
    drop(r);
    crate::palette_defaults::set_sonogram(Palette::Sa);
    let _ = std::fs::remove_dir_all(&d);
}

// ===================================================================== settings.json

/// A settings.json written before U-35 (every other option of the previous version, no
/// palette fields) loads its options and SA / Auto.
#[test]
fn old_settings_file_loads_with_sa_and_auto() {
    let d = tmp("old");
    let f = d.join("settings.json");
    std::fs::write(
        &f,
        r#"{
          "new_windows_maximized": false,
          "file_colors": false,
          "theme": "dark",
          "bright_icons": true,
          "markers_on_screen": false,
          "info_default": true,
          "show_scales": false,
          "cursor_marks": "large",
          "wf_filter": null,
          "fsk_filter": null,
          "recent": []
        }"#,
    )
    .unwrap();
    let s = Settings::load_from(&f);
    assert_eq!((s.sonogram_palette, s.vmw_palette), (Palette::Sa, None));
    assert!(!s.new_windows_maximized && !s.file_colors && s.bright_icons);
    assert!(!s.markers_on_screen && s.info_default && !s.show_scales);
    assert_eq!(s.cursor_marks, crate::marker_tri::MarkSize::Large);
    // An empty object, too.
    std::fs::write(&f, "{}").unwrap();
    assert_eq!(Settings::load_from(&f), Settings::default());
    let _ = std::fs::remove_dir_all(&d);
}

/// An unknown palette name resets only that field: the other palette field and the other
/// options keep their values.
#[test]
fn unknown_palette_name_resets_only_that_field() {
    let d = tmp("one");
    let f = d.join("settings.json");
    let body = |sono: &str, vmw: &str| {
        format!(
            r#"{{"show_scales": false, "cursor_marks": "large", "sonogram_palette": {sono}, "vmw_palette": {vmw}}}"#
        )
    };
    let cases = [
        (
            r#""Sepia""#,
            r#""Viridis""#,
            Palette::Sa,
            Some(Palette::Viridis),
        ),
        (r#""Bipolar""#, r#""Sepia""#, Palette::Bipolar, None),
        (r#""Inferno""#, "42", Palette::Inferno, None),
        (
            "null",
            r#""SaVmwPhase""#,
            Palette::Sa,
            Some(Palette::SaVmwPhase),
        ),
        (r#""""#, r#""Bipolar""#, Palette::Sa, Some(Palette::Bipolar)),
        // The externally tagged form of a unit variant.
        (
            r#"{"Green": null}"#,
            r#""Green""#,
            Palette::Green,
            Some(Palette::Green),
        ),
    ];
    for (sono, vmw, want_s, want_v) in cases {
        std::fs::write(&f, body(sono, vmw)).unwrap();
        let s = Settings::load_from(&f);
        assert_eq!(
            (s.sonogram_palette, s.vmw_palette),
            (want_s, want_v),
            "{sono} / {vmw}"
        );
        assert!(!s.show_scales, "{sono} / {vmw}: other options kept");
        assert_eq!(s.cursor_marks, crate::marker_tri::MarkSize::Large);
    }
    // The CLI / UI names are not the serde names: a hand-edited "bipolar" (lower case) or the
    // UI label is unknown in the file and falls back to SA / Auto (documented behaviour).
    for name in ["bipolar", "Bipolar (blue–red)", "sa-violet"] {
        std::fs::write(&f, body(&format!("{name:?}"), &format!("{name:?}"))).unwrap();
        let s = Settings::load_from(&f);
        eprintln!(
            "{name:?} in settings.json → {:?} / {:?}",
            s.sonogram_palette, s.vmw_palette
        );
        assert_eq!(
            (s.sonogram_palette, s.vmw_palette),
            (Palette::Sa, None),
            "{name}"
        );
        assert!(!s.show_scales);
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Every palette pair round-trips; the file names them by their serde names.
#[test]
fn round_trip_keeps_the_values() {
    let d = tmp("rt");
    let f = d.join("settings.json");
    for sono in Palette::ALL {
        for vmw in std::iter::once(None).chain(Palette::ALL.map(Some)) {
            let s = Settings {
                sonogram_palette: sono,
                vmw_palette: vmw,
                show_scales: false,
                ..Settings::default()
            };
            s.save_to(&f).unwrap();
            let back = Settings::load_from(&f);
            assert_eq!(back, s, "{sono:?} {vmw:?}");
            // Saved again unchanged (byte for byte).
            let t1 = std::fs::read_to_string(&f).unwrap();
            back.save_to(&f).unwrap();
            assert_eq!(std::fs::read_to_string(&f).unwrap(), t1);
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// The U-12 behaviour still holds with the new fields: a wrong type in a strict field
/// (theme, bright_icons) resets the whole file, the valid palettes included.
#[test]
fn wrong_type_elsewhere_still_resets_the_whole_file() {
    let d = tmp("whole");
    let f = d.join("settings.json");
    let pal = r#""sonogram_palette": "Bipolar", "vmw_palette": "Viridis""#;
    for bad in [
        r#""theme": 1"#,
        r#""bright_icons": "yes""#,
        r#""theme": null"#,
    ] {
        std::fs::write(&f, format!("{{{pal}, {bad}}}")).unwrap();
        assert_eq!(Settings::load_from(&f), Settings::default(), "{bad}");
    }
    // Broken JSON with valid palettes: defaults, no panic.
    std::fs::write(&f, format!("{{{pal}")).unwrap();
    assert_eq!(Settings::load_from(&f), Settings::default());
    // The same palettes with valid other fields load.
    std::fs::write(&f, format!(r#"{{{pal}, "theme": "dark"}}"#)).unwrap();
    let s = Settings::load_from(&f);
    assert_eq!(
        (s.sonogram_palette, s.vmw_palette),
        (Palette::Bipolar, Some(Palette::Viridis))
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// U-34 Large outline floor: Bipolar's dark middle (`lut[128]`), every other palette its
/// lowest colour; the floor is the cached table's entry.
#[test]
fn outline_floor_is_the_bipolar_middle() {
    use crate::sonogram_view::palette_floor;
    for p in Palette::ALL {
        let lut = p.lut_ref();
        let i = if p == Palette::Bipolar { 128 } else { 0 };
        let want = egui::Color32::from_rgb(lut[i][0], lut[i][1], lut[i][2]);
        assert_eq!(palette_floor(p), want, "{p:?}");
    }
    // Bipolar's floor is dark (not its light blue end).
    let f = palette_floor(Palette::Bipolar);
    assert!(f.r() < 60 && f.g() < 60 && f.b() < 60, "{f:?}");
    assert_ne!(f, egui::Color32::BLACK);
}
