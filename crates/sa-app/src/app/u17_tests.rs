//! Workflow tests of U-17 (GitHub issue #8): the Spectrum icon of the sonogram's lower toolbar
//! and the Spectrum window's Fl/Fu following the source's H markers (one way), on the whole
//! application in a headless egui context (the harness of `u8_tests`).

use super::*;
use crate::loader::LoadSource;
use crate::sonogram_view::SonoState;
use egui::{Event, Modifiers, PointerButton, Pos2};
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);

struct Run {
    a: SaApp,
    time: f64,
}

impl Run {
    fn new() -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, Default::default()),
            time: 0.0,
        }
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let ctx = self.a.ctx.clone();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, SCREEN)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
        out.drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn button(&mut self, p: Pos2, pressed: bool) {
        self.frame(vec![Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        }]);
    }

    fn click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.button(p, true);
        self.button(p, false);
        self.frames(3);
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
        *self.a.graph.ids().last().unwrap()
    }

    fn sel(&self, id: DocId) -> Selection {
        self.a.graph.get(id).unwrap().selection
    }

    /// Markers set and committed (one Undo step, no pending edit).
    fn settle_sel(&mut self, id: DocId, s: Selection) {
        self.a.graph.get_mut(id).unwrap().selection = s;
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
    }

    fn fl_fu(&self) -> Option<(f64, f64)> {
        self.a.spectra.last().unwrap().markers()
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u17-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A QPSK recording from sa-gen: 8 kHz, 2 s.
fn wav(d: &Path) -> PathBuf {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: 8000.0,
        carrier: 1800.0,
        baud: 1200.0,
        len: 16_000,
        amp: 0.3,
        complex: false,
        seed: 3,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 30.0, 4);
    let path = d.join("a.wav");
    sa_io::write_wav_file_meta(&path, &x, 8000.0, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

fn open_whole(r: &mut Run, d: &Path) -> DocId {
    let id = r.open(&wav(d));
    r.frames(3);
    r.a.views
        .get_mut(&id)
        .unwrap()
        .sono
        .restore_session(&SonoState {
            range: Some([0.0, 2.0, 0.0, 4000.0]),
            ..Default::default()
        });
    r.frames(3);
    id
}

/// U-17: the lower toolbar's Spectrum icon opens a Spectrum window of the document with
/// Fl/Fu at the H markers; H changes (new markers, Undo, Redo) set Fl/Fu; a local Fl/Fu move
/// never moves the H markers; H off keeps Fl/Fu.
#[test]
fn icon_opens_spectrum_and_fl_fu_follow_h() {
    let d = tmp("sync");
    let mut r = Run::new();
    let id = open_whole(&mut r, &d);
    let h0 = Selection::default()
        .with_time(2000, 10_000)
        .with_freq(1200.0, 2400.0);
    r.settle_sel(id, h0);
    let b = r.a.views[&id].sono.last_spectrum_button();
    assert!(b.is_positive(), "the button is drawn: {b:?}");
    r.click(b.center());
    assert_eq!(r.a.spectra.len(), 1, "a Spectrum window opened");
    assert_eq!(r.a.spectra[0].doc, id);
    assert_eq!(r.fl_fu(), Some((1200.0, 2400.0)), "Fl/Fu = H on opening");
    r.pump("spectrum", |a| a.spectra.iter().all(|s| s.is_settled()));
    r.frames(2);
    assert_eq!(r.fl_fu(), Some((1200.0, 2400.0)), "kept after the result");

    // New H markers (a drag / new selection writes the document's selection).
    let h1 = h0.with_freq(1500.0, 2100.0);
    r.settle_sel(id, h1);
    assert_eq!(r.fl_fu(), Some((1500.0, 2100.0)));

    // Fl/Fu moved in the spectrum: the H markers stay.
    r.a.spectra[0].set_markers(Some((1700.0, 1900.0)));
    r.frames(3);
    assert_eq!(r.sel(id), h1, "moving Fl/Fu never moves H");
    assert_eq!(r.fl_fu(), Some((1700.0, 1900.0)), "kept until H changes");

    // Undo / Redo of the H change.
    let ctx = r.a.ctx.clone();
    r.a.run_command(&ctx, Command::Undo);
    r.frames(2);
    assert_eq!(r.sel(id), h0);
    assert_eq!(r.fl_fu(), Some((1200.0, 2400.0)), "Undo: Fl/Fu follow");
    r.a.run_command(&ctx, Command::Redo);
    r.frames(2);
    assert_eq!(r.fl_fu(), Some((1500.0, 2100.0)), "Redo: Fl/Fu follow");

    // H markers off: Fl/Fu stay.
    r.settle_sel(id, Selection { freq: None, ..h1 });
    assert_eq!(r.fl_fu(), Some((1500.0, 2100.0)));
    let _ = std::fs::remove_dir_all(&d);
}

/// U-17: without H markers the Spectrum window opens without Fl/Fu (as before); the first H
/// markers set afterwards show them. Tools ▸ Spectrum (the action) behaves as the icon.
#[test]
fn no_h_markers_then_first_h() {
    let d = tmp("noh");
    let mut r = Run::new();
    let id = open_whole(&mut r, &d);
    r.settle_sel(id, Selection::default().with_time(2000, 10_000));
    r.a.handle_action(id, ViewAction::Spectrum);
    r.frames(2);
    assert_eq!(r.fl_fu(), None);
    let s = r.sel(id).with_freq(900.0, 1300.0);
    r.settle_sel(id, s);
    assert_eq!(r.fl_fu(), Some((900.0, 1300.0)));
    r.pump("spectrum", |a| a.spectra.iter().all(|s| s.is_settled()));
    let _ = std::fs::remove_dir_all(&d);
}
