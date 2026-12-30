//! U-25: H markers in the phase-detector WF window on the whole app — none on open, a
//! rectangle drag sets them (not the document's sonogram H markers), Undo / Redo, sessions.

use super::*;
use crate::history::DocState;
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

    fn open(&mut self, path: &Path) -> DocId {
        let n = self.a.graph.len();
        self.a
            .start_load(path.to_path_buf(), LoadSource::Wav(ChannelSelection::LEFT));
        self.pump("open", |a| a.graph.len() == n + 1);
        *self.a.graph.ids().last().unwrap()
    }

    fn wave(&mut self, id: DocId) -> &mut WaveView {
        self.a.views.get_mut(&id).unwrap().wave.as_mut().unwrap()
    }

    /// Frames until the WF window of `id` has its overview (the vertical mapping).
    fn settle(&mut self, id: DocId) {
        let t0 = Instant::now();
        loop {
            self.frames(1);
            if self.wave(id).is_settled() {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "WF overview");
            std::thread::sleep(Duration::from_millis(5));
        }
        self.frames(4);
    }

    /// A left drag from `p0` to `p1` in five steps.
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

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u25-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// FSK-2 at 1300 / 1700 Hz → phase detector, opened as a WF window.
fn pd_window(r: &mut Run, d: &Path) -> (DocId, DocId) {
    let p = sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1500.0,
        shift: 400.0,
        levels: 2,
        baud: 50.0,
        len: 16_000,
        amp: 0.5,
        complex: false,
        seed: 5,
    };
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), 25.0, 6);
    let path = d.join("fsk.wav");
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    let src = r.open(&path);
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(0, 16_000)
        .with_freq(1000.0, 2000.0);
    let n = r.a.graph.len();
    r.a.start_op(src, Operation::new(OpKind::PhaseDetector), OpenAs::Wave);
    r.pump("phase detector", |a| a.graph.len() == n + 1);
    let pd = *r.a.graph.ids().last().unwrap();
    r.frames(3);
    r.settle(pd);
    (src, pd)
}

/// No markers on open; a rectangle drag in the plot sets V and the window's H markers (the
/// document's sonogram H markers stay off); Undo / Redo cover the H markers; a session keeps
/// them.
#[test]
fn rectangle_drag_undo_redo_and_session() {
    let d = tmp("wf");
    let mut r = Run::new();
    let (_, pd) = pd_window(&mut r, &d);
    assert!(r.wave(pd).hz_scale, "Hz scale after the phase detector");
    assert_eq!(r.wave(pd).h_markers(), [None, None], "no H markers on open");
    let freq0 = r.a.graph.get(pd).unwrap().selection.freq;

    let rect = r.wave(pd).plot_rect();
    let p0 = rect.left_top() + egui::vec2(rect.width() * 0.3, rect.height() * 0.3);
    let p1 = rect.left_top() + egui::vec2(rect.width() * 0.6, rect.height() * 0.7);
    r.drag(p0, p1);
    let (lo, hi) = r
        .wave(pd)
        .hist_markers()
        .expect("H markers set by the rectangle");
    assert!(hi - lo > 1.0, "{lo}..{hi}");
    let sel = r.a.graph.get(pd).unwrap().selection;
    assert!(sel.time.is_some(), "V markers set too");
    assert_eq!(sel.freq, freq0, "the document's H markers are not these");
    let set = r.wave(pd).h_markers();

    // Undo: markers (V and H) back to before; Redo: again.
    r.command(Command::Undo);
    assert_eq!(r.wave(pd).h_markers(), [None, None], "Undo");
    r.command(Command::Redo);
    assert_eq!(r.wave(pd).h_markers(), set, "Redo");

    // A change of the H markers alone is one more Undo step.
    let m = [Some(1300.0), Some(1700.0)];
    r.wave(pd).set_h_markers(m);
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(2);
    r.command(Command::Undo);
    assert_eq!(r.wave(pd).h_markers(), set, "Undo of the H change");
    r.command(Command::Redo);
    assert_eq!(r.wave(pd).h_markers(), m);
    // FSK dem / Count freqs take this pair.
    assert_eq!(r.wave(pd).hist_markers(), Some((1300.0, 1700.0)));

    // Session round trip.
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
    let pd2 = *s.a.graph.ids().last().unwrap();
    assert_eq!(
        s.wave(pd2).h_markers(),
        m,
        "the session keeps the H markers"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Undo / Redo of an H-marker step on a closed WF document writes the pair into its record:
/// reopening it shows that pair.
#[test]
fn closed_record_keeps_the_h_markers() {
    let d = tmp("closed");
    let mut r = Run::new();
    let (_, pd) = pd_window(&mut r, &d);
    r.wave(pd).set_h_markers([Some(1300.0), Some(1700.0)]);
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(2);
    r.a.close_docs(&[pd], Some("close pd".into()));
    r.frames(2);
    assert!(!r.a.graph.contains(pd));
    let st = DocState {
        selection: r.a.history.closed[&pd].record.selection,
        wave_h: [Some(1250.0), Some(1750.0)],
        wave_h_fixed: None,
        sono: None,
        vmw_rows: None,
        wave_refined: (None, Vec::new()),
    };
    assert!(r.a.apply_state(pd, &st));
    let view = &r.a.history.closed[&pd].record.view;
    assert_eq!(
        view["wave"]["hist_markers"],
        serde_json::json!([1250.0, 1750.0])
    );
    // Undo of the close reopens it with that pair.
    r.command(Command::Undo);
    r.pump("reopen", |a| a.graph.contains(pd) && !a.history.busy());
    r.frames(3);
    assert_eq!(r.wave(pd).h_markers(), [Some(1250.0), Some(1750.0)]);
    let _ = std::fs::remove_dir_all(&d);
}

/// The fixed H marker (D-20) through Undo / Redo and a session: fixing it is no step of its
/// own; a step that turns the markers off and Undo bring it back fixed; Redo of a step keeps
/// it; a session keeps it.
#[test]
fn fixed_h_marker_through_undo_and_session() {
    let d = tmp("fixed");
    let mut r = Run::new();
    let (_, pd) = pd_window(&mut r, &d);
    let m = [Some(1300.0), Some(1700.0)];
    r.wave(pd).set_h_markers(m);
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(2);
    let steps = r.a.history.undo_label().map(str::to_string);
    r.wave(pd).set_h_fixed(Some(1700.0));
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(2);
    assert_eq!(
        r.a.history.undo_label().map(str::to_string),
        steps,
        "fixing a marker is not an Undo step"
    );
    // The markers off (as a double-click does): one step; Undo brings them back fixed.
    r.wave(pd).set_h_markers([None, None]);
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(2);
    assert_eq!(r.wave(pd).h_fixed(), None);
    r.command(Command::Undo);
    assert_eq!(r.wave(pd).h_markers(), m, "Undo");
    assert_eq!(r.wave(pd).h_fixed(), Some(1700.0), "Undo: fixed again");
    r.command(Command::Redo);
    assert_eq!(r.wave(pd).h_markers(), [None, None], "Redo");
    r.command(Command::Undo);
    assert_eq!(r.wave(pd).h_fixed(), Some(1700.0));

    // Session round trip.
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
    let pd2 = *s.a.graph.ids().last().unwrap();
    assert_eq!(s.wave(pd2).h_markers(), m);
    assert_eq!(s.wave(pd2).h_fixed(), Some(1700.0), "the session keeps it");
    let _ = std::fs::remove_dir_all(&d);
}

/// Undo / Redo of a step recorded before a marker was fixed do not free it: (A) a V step,
/// the fix after it; (B) an H step, the fix after its Undo.
#[test]
fn undo_redo_keep_a_later_fix() {
    let d = tmp("fixlater");
    let mut r = Run::new();
    let (_, pd) = pd_window(&mut r, &d);
    let settle = |r: &mut Run| {
        r.time += 2.0 * crate::history::COALESCE_SECS;
        r.frames(2);
    };
    r.wave(pd).set_h_markers([Some(1300.0), Some(1700.0)]);
    settle(&mut r);

    // A: move V (step S), fix 1700 (no step), Undo and Redo of S.
    r.a.graph.get_mut(pd).unwrap().selection = Selection::default().with_time(1000, 5000);
    settle(&mut r);
    r.wave(pd).set_h_fixed(Some(1700.0));
    settle(&mut r);
    r.command(Command::Undo);
    assert_ne!(
        r.a.graph.get(pd).unwrap().selection.time,
        Some((1000, 5000)),
        "A: the V step was undone"
    );
    assert_eq!(r.wave(pd).h_fixed(), Some(1700.0), "A: Undo keeps the fix");
    r.command(Command::Redo);
    assert_eq!(
        r.a.graph.get(pd).unwrap().selection.time,
        Some((1000, 5000))
    );
    assert_eq!(r.wave(pd).h_fixed(), Some(1700.0), "A: Redo keeps the fix");

    // B: free 1700, H step [1300, 1700] → [1300, 1800], Undo, fix 1300, Redo.
    r.wave(pd).set_h_fixed(None);
    settle(&mut r);
    r.wave(pd).set_h_markers([Some(1300.0), Some(1800.0)]);
    settle(&mut r);
    r.command(Command::Undo);
    assert_eq!(r.wave(pd).h_markers(), [Some(1300.0), Some(1700.0)]);
    r.wave(pd).set_h_fixed(Some(1300.0));
    settle(&mut r);
    r.command(Command::Redo);
    assert_eq!(r.wave(pd).h_markers(), [Some(1300.0), Some(1800.0)]);
    assert_eq!(r.wave(pd).h_fixed(), Some(1300.0), "B: Redo keeps the fix");
    r.command(Command::Undo);
    assert_eq!(r.wave(pd).h_fixed(), Some(1300.0), "B: Undo keeps the fix");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-28 on the whole app: a plain (not Hz) WF window — a rectangle drag sets V and the
/// window's H markers, ⌘Z restores both, ⇧⌘Z redoes them with a fix made after the step kept.
#[test]
fn plain_wf_rectangle_undo_redo_keeps_the_fix() {
    let d = tmp("plain");
    let mut r = Run::new();
    let x: Vec<f32> = (0..16_000).map(|k| 0.5 * (k as f32 * 0.03).sin()).collect();
    let path = d.join("plain.wav");
    sa_io::write_wav_file_meta(
        &path,
        &sa_core::Samples::Real(x.into()),
        SR,
        sa_io::WavSampleFormat::Float32,
        None,
    )
    .unwrap();
    let id = r.open(&path);
    r.frames(2);
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(3);
    r.settle(id);
    assert!(!r.wave(id).hz_scale, "a plain WF");
    assert_eq!(r.wave(id).h_markers(), [None, None]);
    let before = r.a.graph.get(id).unwrap().selection.time;

    let rect = r.wave(id).plot_rect();
    let p0 = rect.left_top() + egui::vec2(rect.width() * 0.3, rect.height() * 0.3);
    let p1 = rect.left_top() + egui::vec2(rect.width() * 0.6, rect.height() * 0.7);
    r.drag(p0, p1);
    let (lo, hi) = r.wave(id).hist_markers().expect("H markers on a plain WF");
    let set = r.wave(id).h_markers();
    let v = r.a.graph.get(id).unwrap().selection.time;
    assert!(v.is_some() && v != before, "V set too");
    // Fix the upper marker after the step (no step of its own).
    r.wave(id).set_h_fixed(Some(hi));
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(2);

    r.command(Command::Undo);
    assert_eq!(r.wave(id).h_markers(), [None, None], "Undo: H");
    assert_eq!(r.a.graph.get(id).unwrap().selection.time, before, "Undo: V");
    r.command(Command::Redo);
    assert_eq!(r.wave(id).h_markers(), set, "Redo: H");
    assert_eq!(r.a.graph.get(id).unwrap().selection.time, v, "Redo: V");
    assert_eq!(r.wave(id).h_fixed(), Some(hi), "Redo keeps the fix");
    assert!(lo < hi);
    let _ = std::fs::remove_dir_all(&d);
}
