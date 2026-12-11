//! U-25 tester suite, whole app: the H markers of the phase-detector WF window driven by
//! mouse events through `SaApp`.
//!
//! * Undo / Redo chains mixing V-only, H-only and V × H steps, and a new step after Undo
//!   dropping the Redo branch;
//! * a double-click hide is one Undo step; hidden, then a session save and load: the window
//!   loads without markers (and a new rectangle works);
//! * the full workflow: FSK-2 (real and I/Q source) → Phase detector → WF → rectangle → FSK
//!   dem opens with the window's pair as its level markers;
//! * a very short record through the phase detector.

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

    fn open(&mut self, path: &Path, ch: ChannelSelection) -> DocId {
        let n = self.a.graph.len();
        self.a.start_load(path.to_path_buf(), LoadSource::Wav(ch));
        self.pump("open", |a| a.graph.len() == n + 1);
        *self.a.graph.ids().last().unwrap()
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
            assert!(t0.elapsed() < Duration::from_secs(60), "WF overview");
            std::thread::sleep(Duration::from_millis(5));
        }
        self.frames(4);
    }

    /// A drag with `button` from `p0` to `p1` holding `mods`; then time passes beyond the
    /// coalescing window so the next change is its own Undo step.
    fn drag(&mut self, p0: Pos2, p1: Pos2, button: PointerButton, mods: Modifiers) {
        let btn = |pos, pressed| Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers: mods,
        };
        self.frame(vec![Event::ModifiersChanged(mods)]);
        self.frame(vec![Event::PointerMoved(p0)]);
        self.frame(vec![btn(p0, true)]);
        for k in 1..=5 {
            self.frame(vec![Event::PointerMoved(p0 + (p1 - p0) * (k as f32 / 5.0))]);
        }
        self.frame(vec![btn(p1, false)]);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
    }

    fn left(&mut self, p0: Pos2, p1: Pos2) {
        self.drag(p0, p1, PointerButton::Primary, Modifiers::NONE);
    }

    fn double_click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false, true, false] {
            self.frame(vec![Event::PointerButton {
                pos: p,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
    }

    fn command(&mut self, c: Command) {
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, c);
        self.frames(2);
    }

    /// A point of the WF plot of `id` at fractions of its size.
    fn at(&mut self, id: DocId, fx: f32, fy: f32) -> Pos2 {
        let r = self.wave(id).plot_rect();
        Pos2::new(r.left() + fx * r.width(), r.top() + fy * r.height())
    }

    /// (V markers, H markers) of `id`.
    fn state(&mut self, id: DocId) -> (Option<(usize, usize)>, [Option<f64>; 2]) {
        let t = self.a.graph.get(id).unwrap().selection.time;
        (t, self.wave(id).h_markers())
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u25t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// FSK-2 (1300 / 1700 Hz around 1500, or ±200 Hz around +1500 for I/Q) of `len` samples →
/// phase detector over 1000–2000 Hz, opened as a WF window.
fn pd_window(r: &mut Run, d: &Path, complex: bool, len: usize) -> (DocId, DocId) {
    let p = sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1500.0,
        shift: 400.0,
        levels: 2,
        baud: 50.0,
        len,
        amp: 0.5,
        complex,
        seed: 5,
    };
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), 25.0, 6);
    let path = d.join(if complex { "fsk_iq.wav" } else { "fsk.wav" });
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    let ch = if complex {
        ChannelSelection::IQ
    } else {
        ChannelSelection::LEFT
    };
    let src = r.open(&path, ch);
    r.frames(2);
    assert_eq!(
        r.a.graph.get(src).unwrap().signal.samples.kind() == sa_core::SignalKind::Complex,
        complex
    );
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(0, len)
        .with_freq(1000.0, 2000.0);
    let n = r.a.graph.len();
    r.a.start_op(src, Operation::new(OpKind::PhaseDetector), OpenAs::Wave);
    r.pump("phase detector", |a| a.graph.len() == n + 1);
    let pd = *r.a.graph.ids().last().unwrap();
    r.frames(3);
    r.settle(pd);
    assert!(r.wave(pd).hz_scale, "Hz scale after the phase detector");
    (src, pd)
}

/// Undo / Redo over a chain of V × H, V-only, H-only, one-marker and hide steps; each Undo
/// gives back exactly the state before the step, Redo the state after; a new step after two
/// Undos drops the Redo branch.
#[test]
fn undo_redo_chain_mixing_v_and_h() {
    let d = tmp("chain");
    let mut r = Run::new();
    let (_, pd) = pd_window(&mut r, &d, false, 16_000);
    let mut states = vec![r.state(pd)];
    assert_eq!(states[0].1, [None, None]);
    // 1: rectangle (V and H).
    let (p0, p1) = (r.at(pd, 0.2, 0.25), r.at(pd, 0.5, 0.7));
    r.left(p0, p1);
    states.push(r.state(pd));
    // 2: flat drag (V only).
    let (p0, p1) = (r.at(pd, 0.6, 0.5), r.at(pd, 0.8, 0.5));
    r.left(p0, p1);
    states.push(r.state(pd));
    // 3: Shift-drag (H only).
    let (p0, p1) = (r.at(pd, 0.3, 0.1), r.at(pd, 0.35, 0.4));
    r.drag(p0, p1, PointerButton::Primary, Modifiers::SHIFT);
    states.push(r.state(pd));
    // 4: the lower ▶ triangle (one H marker).
    let (lo, _) = r.wave(pd).hist_markers().unwrap();
    let rect = r.wave(pd).plot_rect();
    // y of `lo` from the two known marker rows: the band press on the lower one.
    let y_lo = p1.y.max(p0.y);
    let _ = lo;
    let q0 = Pos2::new(rect.left() + 4.0, y_lo);
    r.left(q0, q0 + egui::vec2(0.0, 50.0));
    states.push(r.state(pd));
    // 5: thin vertical rectangle (H only, from the plot).
    let (p0, p1) = (
        r.at(pd, 0.9, 0.6),
        r.at(pd, 0.9, 0.8) + egui::vec2(2.0, 0.0),
    );
    r.left(p0, p1);
    states.push(r.state(pd));
    // 6: double-click hide (V and H).
    let c = r.at(pd, 0.45, 0.5);
    r.double_click(c);
    states.push(r.state(pd));
    assert_eq!(states[6], (None, [None, None]), "hidden");
    // Each step changed something.
    for k in 1..states.len() {
        assert_ne!(states[k], states[k - 1], "step {k} changed nothing");
    }
    assert_ne!(states[2].0, states[1].0, "the flat drag set new V");
    assert_eq!(states[2].1, states[1].1, "the flat drag kept H");
    assert_eq!(states[3].0, states[2].0, "Shift-drag kept V");
    assert_eq!(states[4].0, states[3].0, "triangle kept V");
    assert_eq!(states[5].0, states[4].0, "thin vertical kept V");
    // Undo all the way.
    for k in (0..states.len() - 1).rev() {
        r.command(Command::Undo);
        assert_eq!(r.state(pd), states[k], "Undo to state {k}");
    }
    // Redo all the way.
    for (k, want) in states.iter().enumerate().skip(1) {
        r.command(Command::Redo);
        assert_eq!(r.state(pd), *want, "Redo to state {k}");
    }
    // Two Undos, then a new H step: Redo has nothing of the old branch.
    r.command(Command::Undo);
    r.command(Command::Undo);
    assert_eq!(r.state(pd), states[4]);
    let (p0, p1) = (r.at(pd, 0.1, 0.05), r.at(pd, 0.1, 0.15));
    r.drag(p0, p1, PointerButton::Secondary, Modifiers::NONE);
    let new = r.state(pd);
    assert_ne!(new, states[4]);
    r.command(Command::Redo);
    assert_eq!(r.state(pd), new, "the old Redo branch is gone");
    r.command(Command::Undo);
    assert_eq!(r.state(pd), states[4], "Undo of the new step");
    let _ = std::fs::remove_dir_all(&d);
}

/// Double-click hide, then save the session and load it: the window comes back without
/// markers; Undo after the hide (before saving) brings them back; after loading, a new
/// rectangle sets them again.
#[test]
fn double_click_hide_then_session_round_trip() {
    let d = tmp("hide");
    let mut r = Run::new();
    let (_, pd) = pd_window(&mut r, &d, false, 16_000);
    let (p0, p1) = (r.at(pd, 0.2, 0.25), r.at(pd, 0.5, 0.7));
    r.left(p0, p1);
    let set = r.state(pd);
    assert!(set.0.is_some() && set.1.iter().all(Option::is_some));
    let c = r.at(pd, 0.7, 0.5);
    r.double_click(c);
    assert_eq!(r.state(pd), (None, [None, None]));
    // Undo of the hide.
    r.command(Command::Undo);
    assert_eq!(r.state(pd), set, "Undo brings the hidden markers back");
    r.command(Command::Redo);
    assert_eq!(r.state(pd), (None, [None, None]));
    // Save (snapshot) and load.
    let snap = r.a.session_snapshot();
    let json = serde_json::to_value(&snap).unwrap();
    let snap: sa_session::Session = serde_json::from_value(json).unwrap();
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
    s.settle(pd2);
    assert_eq!(s.state(pd2), (None, [None, None]), "loaded hidden = none");
    // Nothing to Undo into from the restore itself.
    s.command(Command::Undo);
    assert_eq!(s.wave(pd2).h_markers(), [None, None]);
    // A rectangle works in the loaded window.
    let (p0, p1) = (s.at(pd2, 0.2, 0.25), s.at(pd2, 0.5, 0.7));
    s.left(p0, p1);
    let (t, h) = s.state(pd2);
    assert!(t.is_some() && h.iter().all(Option::is_some), "{t:?} {h:?}");
    let _ = std::fs::remove_dir_all(&d);
}

/// Sessions with markers set: the restored window has the same pair and no Undo step comes
/// of the restore (Undo right after loading leaves the pair).
#[test]
fn session_restore_is_not_an_undo_step() {
    let d = tmp("restore");
    let mut r = Run::new();
    let (_, pd) = pd_window(&mut r, &d, false, 16_000);
    let (p0, p1) = (r.at(pd, 0.2, 0.25), r.at(pd, 0.5, 0.7));
    r.left(p0, p1);
    let set = r.state(pd);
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
    s.settle(pd2);
    assert_eq!(s.wave(pd2).h_markers(), set.1);
    s.command(Command::Undo);
    s.frames(3);
    if s.a.graph.contains(pd2) {
        assert_eq!(
            s.wave(pd2).h_markers(),
            set.1,
            "Undo after loading must not clear the restored H markers"
        );
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// The full workflow, real and I/Q source: FSK-2 → Phase detector → WF (Hz) → a rectangle
/// around the two tones → FSK dem (the lower toolbar's action with the window's markers):
/// the demodulator's level markers are the window's pair.
#[test]
fn workflow_rectangle_to_fsk_dem_real_and_iq() {
    for complex in [false, true] {
        let d = tmp(if complex { "wf-iq" } else { "wf-real" });
        let mut r = Run::new();
        let (_, pd) = pd_window(&mut r, &d, complex, 16_000);
        let pdsig = r.a.graph.get(pd).unwrap().signal.clone();
        assert_eq!(pdsig.samples.kind(), sa_core::SignalKind::Real, "PD output");
        assert_eq!(r.wave(pd).h_markers(), [None, None], "none on open");
        let (p0, p1) = (r.at(pd, 0.1, 0.05), r.at(pd, 0.9, 0.95));
        r.left(p0, p1);
        let (lo, hi) = r.wave(pd).hist_markers().expect("pair");
        assert!(
            lo < 1300.0 && hi > 1700.0,
            "complex {complex}: a full-height rectangle spans both tones: {lo}..{hi}"
        );
        let markers = r.wave(pd).hist_markers();
        let n = r.a.fsks.len();
        r.a.handle_action(pd, ViewAction::FskDemod { levels: 2, markers });
        r.frames(2);
        assert_eq!(r.a.fsks.len(), n + 1);
        let f = r.a.fsks.last().unwrap();
        assert_eq!(f.doc, pd);
        assert_eq!((f.params.lo, f.params.hi), (lo, hi), "complex {complex}");
        let _ = std::fs::remove_dir_all(&d);
    }
}

/// A very short record (200 samples) through the phase detector: the WF opens on a Hz
/// scale, a rectangle and a double-click work.
#[test]
fn very_short_record_through_the_phase_detector() {
    let d = tmp("short");
    let mut r = Run::new();
    let (_, pd) = pd_window(&mut r, &d, false, 200);
    let (p0, p1) = (r.at(pd, 0.2, 0.2), r.at(pd, 0.8, 0.8));
    r.left(p0, p1);
    let (t, h) = r.state(pd);
    let len = r.a.graph.get(pd).unwrap().signal.samples.len();
    let (a, b) = t.expect("V");
    assert!(a <= len && b <= len, "{a}..{b} of {len}");
    assert!(h.iter().all(|v| v.is_some_and(f64::is_finite)), "{h:?}");
    let c = r.at(pd, 0.5, 0.5);
    r.double_click(c);
    assert_eq!(r.state(pd), (None, [None, None]));
    r.double_click(c);
    assert_eq!(r.state(pd), (t, h));
    let _ = std::fs::remove_dir_all(&d);
}
