//! U-35: Options ▸ Default palette (sonogram / VMW) and S-9 Bipolar in the app.
//!
//! * the menu by real clicks: two radio groups (Sonogram: the palettes; VMW: Auto (SA) and
//!   the palettes), each marking the default in use, also one given for this run only;
//! * the defaults apply to newly opened windows only: open windows keep their palettes, a
//!   window made by an operation keeps its source's palette (U-19), sessions restore their
//!   saved palettes; `--palette` / `--vmw-palette` apply for one run and are not remembered;
//! * Bipolar in both palette menus (the sonogram's strip menu and Tools ▸ Palette).

use super::*;
use crate::loader::LoadSource;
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

    /// Every widget labelled `label`, top to bottom: its centre and toggle state.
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
            let seen: Vec<_> = self
                .upd
                .iter()
                .flat_map(|u| u.nodes.iter().filter_map(|(_, n)| n.label()))
                .collect();
            panic!("no widget {label:?} #{nth}: {seen:?}")
        };
        self.click(p);
    }

    /// Open Options ▸ Default palette.
    fn open_menu(&mut self) {
        self.frames(1);
        self.click_label("Options", 0);
        self.click_label("Default palette", 0);
    }

    /// The toggle state of `label` in the Sonogram (`0`) or the VMW (`1`) group.
    fn radio(&self, label: &str, group: usize) -> Option<bool> {
        let all = self.find_all(label);
        // "Auto (SA)" is only in the VMW group.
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

    fn op(&mut self, src: DocId, kind: OpKind, open: OpenAs) -> DocId {
        let n = self.a.graph.len();
        self.a.start_op(src, Operation::new(kind), open);
        self.pump("op", |a| a.graph.len() == n + 1);
        self.frames(4);
        *self.a.graph.ids().last().unwrap()
    }

    fn wave(&mut self, id: DocId) -> &mut WaveView {
        self.a.views.get_mut(&id).unwrap().wave.as_mut().unwrap()
    }

    fn vmw(&mut self, id: DocId) -> &mut crate::vmw_view::VmwPanel {
        self.wave(id).vmw_mut().expect("a VMW panel")
    }

    fn settle_vmw(&mut self, id: DocId) {
        let t0 = Instant::now();
        loop {
            self.frames(1);
            if self
                .a
                .views
                .get_mut(&id)
                .and_then(|v| v.wave.as_mut())
                .and_then(|w| w.vmw_mut())
                .is_some_and(|v| v.is_settled())
            {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "VMW raster");
            std::thread::sleep(Duration::from_millis(2));
        }
        self.frames(3);
    }

    fn open_vmw(&mut self, id: DocId) {
        self.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(800, 960);
        self.a.handle_action(id, ViewAction::Vmw);
        self.settle_vmw(id);
        assert!(self.wave(id).in_vmw());
    }

    fn sono_palette(&self, id: DocId) -> Palette {
        self.a.views[&id].sono.palette
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u35-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// FSK-2 1300 / 1700 Hz at 50 Bd, 5 s, 30 dB SNR, as a float WAV.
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
        seed: 3,
    };
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), 30.0, 9);
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

/// The menu by clicks: two groups, each marking the default in use; a click in either group
/// sets that default (and only that one) and is remembered in the settings.
#[test]
fn menu_radios_by_clicks() {
    let mut r = Run::with(StartupOptions::default());
    r.open_menu();
    assert_eq!(r.radio("SA", 0), Some(true), "Sonogram: SA by default");
    assert_eq!(r.radio("Auto (SA)", 1), Some(true), "VMW: Auto (SA)");
    assert_eq!(r.radio("SA", 1), Some(false));
    for p in Palette::ALL {
        assert_eq!(r.find_all(p.name()).len(), 2, "{} in both groups", p.name());
    }
    // VMW ▸ Bipolar.
    r.click_label(Palette::Bipolar.name(), 1);
    assert_eq!(crate::palette_defaults::vmw(), Some(Palette::Bipolar));
    assert_eq!(r.a.settings.vmw_palette, Some(Palette::Bipolar));
    assert_eq!(
        crate::palette_defaults::sonogram(),
        Palette::Sa,
        "untouched"
    );
    // Sonogram ▸ Inferno.
    r.open_menu();
    assert_eq!(r.radio("Auto (SA)", 1), Some(false));
    assert_eq!(r.radio(Palette::Bipolar.name(), 1), Some(true));
    r.click_label("Inferno", 0);
    assert_eq!(crate::palette_defaults::sonogram(), Palette::Inferno);
    assert_eq!(r.a.settings.sonogram_palette, Palette::Inferno);
    assert_eq!(crate::palette_defaults::vmw(), Some(Palette::Bipolar));
    r.open_menu();
    assert_eq!(r.radio("Inferno", 0), Some(true));
    assert_eq!(r.radio("SA", 0), Some(false));
    // Back to Auto (SA).
    r.click_label("Auto (SA)", 0);
    assert_eq!(r.a.settings.vmw_palette, None);
    assert_eq!(crate::palette_defaults::vmw(), None);
    // Saved and loaded again.
    let d = tmp("menu");
    let f = d.join("settings.json");
    r.a.settings.save_to(&f).unwrap();
    let s = crate::settings::Settings::load_from(&f);
    assert_eq!(
        (s.sonogram_palette, s.vmw_palette),
        (Palette::Inferno, None)
    );
    // The flags for one run: the radios show them, the remembered choice is not changed.
    let mut r = Run::with(StartupOptions {
        sonogram_palette: Some(Palette::Green),
        vmw_palette: Some(Some(Palette::Viridis)),
        ..Default::default()
    });
    r.open_menu();
    assert_eq!(r.radio("Green", 0), Some(true));
    assert_eq!(r.radio("Viridis", 1), Some(true));
    assert_eq!(
        (r.a.settings.sonogram_palette, r.a.settings.vmw_palette),
        (Palette::Sa, None)
    );
    drop(r);
    // A new app without flags is back to the (test) defaults.
    let _r = Run::with(StartupOptions::default());
    assert_eq!(crate::palette_defaults::sonogram(), Palette::Sa);
    assert_eq!(crate::palette_defaults::vmw(), None);
    let _ = std::fs::remove_dir_all(&d);
}

/// The defaults apply to newly opened windows only: an open window keeps its palette, a
/// derived window keeps its source's (U-19), a new file opens with the default; the VMW of a
/// phase-detector output opens with the VMW default (kept as a choice, saved as such; the
/// real record's PD output is absolute Hz, unsigned: Bipolar keeps the plain levels); a
/// session restores its saved palettes whatever the defaults.
#[test]
fn defaults_apply_to_new_windows_only() {
    let d = tmp("new");
    let mut r = Run::with(StartupOptions::default());
    let a = r.open(&fsk_wav(&d, "a.wav"));
    assert_eq!(r.sono_palette(a), Palette::Sa);
    r.a.choose_sonogram_palette(Palette::Inferno);
    r.a.choose_vmw_palette(Some(Palette::Bipolar));
    r.frames(2);
    assert_eq!(
        r.sono_palette(a),
        Palette::Sa,
        "an open window keeps its palette"
    );
    // U-19: a derived window takes its source's palette, not the default.
    r.a.graph.get_mut(a).unwrap().selection = Selection::default().with_time(0, 20_000);
    let copy = r.op(a, OpKind::Copy, OpenAs::Sonogram);
    assert_eq!(r.sono_palette(copy), Palette::Sa, "U-19 inheritance");
    // A new file: the default.
    let b = r.open(&fsk_wav(&d, "b.wav"));
    assert_eq!(
        r.sono_palette(b),
        Palette::Inferno,
        "new window: the default"
    );
    // VMW of the phase-detector output: the VMW default, a choice.
    r.a.graph.get_mut(a).unwrap().selection = Selection::default()
        .with_time(0, 40_000)
        .with_freq(1000.0, 2000.0);
    let pd = r.op(a, OpKind::PhaseDetector, OpenAs::Wave);
    assert!(r.wave(pd).hz_scale);
    r.open_vmw(pd);
    assert_eq!(r.vmw(pd).palette(), Palette::Bipolar);
    let st = r.vmw(pd).session_state();
    assert_eq!(
        (st.palette, st.palette_default),
        (Some(Palette::Bipolar), Some(false))
    );
    let ((lo, hi), auto) = r.vmw(pd).levels();
    assert!(
        auto && lo > 1000.0 && hi < 2000.0,
        "unsigned: plain {lo} {hi}"
    );
    // Auto (SA) again: a VMW opened now follows V-14; the open one keeps Bipolar.
    r.a.choose_vmw_palette(None);
    r.open_vmw(a);
    assert_eq!(r.vmw(a).palette(), Palette::SaVmwRed);
    assert_eq!(r.vmw(pd).palette(), Palette::Bipolar);
    // Session: saved palettes come back whatever the defaults of the restoring app.
    let snap = r.a.session_snapshot();
    let want: Vec<Palette> = r.a.graph.ids().iter().map(|&i| r.sono_palette(i)).collect();
    let choices: Vec<_> = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    let mut q = Run::with(StartupOptions {
        sonogram_palette: Some(Palette::Green),
        vmw_palette: Some(Some(Palette::Viridis)),
        ..Default::default()
    });
    let n = r.a.graph.len();
    q.a.restore_session(snap, choices);
    q.pump("restore", |a| a.graph.len() == n);
    q.frames(3);
    let ids = q.a.graph.ids();
    let got: Vec<Palette> = ids.iter().map(|&i| q.sono_palette(i)).collect();
    assert_eq!(got, want, "sonogram palettes from the session");
    for &i in &ids {
        let Some(w) = q.a.views.get_mut(&i).and_then(|v| v.wave.as_mut()) else {
            continue;
        };
        let hz = w.hz_scale;
        if let Some(v) = w.vmw_mut() {
            let want = if hz {
                Palette::Bipolar
            } else {
                Palette::SaVmwRed
            };
            assert_eq!(v.palette(), want, "VMW palette from the session");
        }
    }
    assert!(r.a.errors.is_empty() && q.a.errors.is_empty());
    let _ = std::fs::remove_dir_all(&d);
}

/// Bipolar is in Tools ▸ Palette (the same list as the strip menu, `ALL`), and a
/// sonogram drawn with it maps Bottom → blue, Top → red (dB is unsigned).
#[test]
fn bipolar_in_the_palette_lists() {
    assert!(Palette::ALL.contains(&Palette::Bipolar));
    let d = tmp("lists");
    let mut r = Run::with(StartupOptions {
        sonogram_palette: Some(Palette::Bipolar),
        ..Default::default()
    });
    let a = r.open(&fsk_wav(&d, "a.wav"));
    assert_eq!(r.sono_palette(a), Palette::Bipolar);
    r.frames(1);
    r.click_label("Tools", 0);
    r.click_label("Palette", 0);
    let b = r.find_all(Palette::Bipolar.name());
    assert_eq!(b.len(), 1, "Bipolar in Tools ▸ Palette");
    assert_eq!(b[0].1, Some(true), "marks the window's palette");
    r.click_label("Viridis", 0);
    assert_eq!(r.sono_palette(a), Palette::Viridis);
    let _ = std::fs::remove_dir_all(&d);
}
