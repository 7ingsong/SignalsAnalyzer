//! U-27: H markers in the ACF window on the whole app — none on open, a rectangle drag sets
//! them (not the document's sonogram H markers), Undo / Redo, sessions.

use super::*;
use crate::loader::LoadSource;
use egui::{Event, Modifiers, PointerButton, Pos2};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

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
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1400.0, 900.0),
            )),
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

    fn wave(&mut self, id: DocId) -> &mut WaveView {
        self.a.views.get_mut(&id).unwrap().wave.as_mut().unwrap()
    }

    fn settle(&mut self, id: DocId) {
        let t0 = Instant::now();
        loop {
            self.frames(1);
            if self.wave(id).is_settled() {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "ACF overview");
            std::thread::sleep(Duration::from_millis(5));
        }
        self.frames(4);
    }

    fn drag(&mut self, p0: Pos2, p1: Pos2) {
        let btn = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        self.frame(vec![Event::PointerMoved(p0)]);
        self.frame(vec![btn(p0, true)]);
        for k in 1..=5 {
            self.frame(vec![Event::PointerMoved(p0 + (p1 - p0) * (k as f32 / 5.0))]);
        }
        self.frame(vec![btn(p1, false)]);
        self.frames(2);
    }

    fn command(&mut self, c: Command) {
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, c);
        self.frames(2);
    }
}

/// A periodic recording → its ACF window (lag mode).
fn acf_window(r: &mut Run, d: &Path) -> DocId {
    // Harmonics 1…20 of 9.375 Hz (a 106.67 ms frame), 5 s.
    let tones: Vec<(f64, f64, f64)> = (1..=20)
        .map(|h| (f64::from(h) * 9.375, 1.0, f64::from(h) * 2.399))
        .collect();
    let x = sa_gen::multitone(SR, 40_000, &tones);
    let path = d.join("periodic.wav");
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    let n = r.a.graph.len();
    r.a.start_load(path.clone(), LoadSource::Wav(ChannelSelection::LEFT));
    r.pump("open", |a| a.graph.len() == n + 1);
    let src = *r.a.graph.ids().last().unwrap();
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(0, 16_000);
    let n = r.a.graph.len();
    r.a.start_op(src, Operation::new(OpKind::Acf), OpenAs::Lag);
    r.pump("acf", |a| a.graph.len() == n + 1);
    let acf = *r.a.graph.ids().last().unwrap();
    r.frames(3);
    r.settle(acf);
    acf
}

#[test]
fn acf_rectangle_drag_undo_redo_and_session() {
    let d = std::env::temp_dir().join(format!("sa-u27-acf-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let mut r = Run::new();
    let acf = acf_window(&mut r, &d);
    assert_eq!(r.wave(acf).h_markers(), [None, None], "none on open");
    let freq0 = r.a.graph.get(acf).unwrap().selection.freq;

    let rect = r.wave(acf).plot_rect();
    let p0 = rect.left_top() + egui::vec2(rect.width() * 0.3, rect.height() * 0.3);
    let p1 = rect.left_top() + egui::vec2(rect.width() * 0.6, rect.height() * 0.7);
    r.drag(p0, p1);
    let (lo, hi) = r.wave(acf).hist_markers().expect("H markers");
    assert!(hi > lo, "{lo}..{hi}");
    let sel = r.a.graph.get(acf).unwrap().selection;
    assert!(sel.time.is_some(), "V markers too");
    assert_eq!(sel.freq, freq0, "not the document's H markers");
    let set = r.wave(acf).h_markers();

    r.command(Command::Undo);
    assert_eq!(r.wave(acf).h_markers(), [None, None], "Undo");
    r.command(Command::Redo);
    assert_eq!(r.wave(acf).h_markers(), set, "Redo");

    let m = [Some(0.2), Some(0.6)];
    r.wave(acf).set_h_markers(m);
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(2);
    r.command(Command::Undo);
    assert_eq!(r.wave(acf).h_markers(), set, "Undo of the H change");
    r.command(Command::Redo);
    assert_eq!(r.wave(acf).h_markers(), m);
    r.wave(acf).set_h_fixed(Some(0.6));
    r.frames(2);

    let snap = r.a.session_snapshot();
    let choices = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    let mut s = Run::new();
    s.a.restore_session(snap, choices);
    s.pump("restore", |a| {
        a.graph.len() == 2 && a.views.values().any(|v| v.wave.is_some())
    });
    s.frames(4);
    let acf2 = *s.a.graph.ids().last().unwrap();
    assert_eq!(s.wave(acf2).h_markers(), m, "the session keeps them");
    assert_eq!(s.wave(acf2).h_fixed(), Some(0.6), "and the fixed one");
    assert!(!s.wave(acf2).sum);
    let _ = std::fs::remove_dir_all(&d);
}
