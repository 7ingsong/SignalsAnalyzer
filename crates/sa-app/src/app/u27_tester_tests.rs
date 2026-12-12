//! U-27 tester suite, whole app: the ACF window's H markers driven by mouse events through
//! `SaApp`.
//!
//! * Undo / Redo over a chain of V × H, V-only, H-only, one-marker, anchored right-drag and
//!   hide steps with a fixed H marker (fixing is no step; the fix comes back where the rules
//!   of `History::track` / `apply_state` say);
//! * hidden markers through a session; Undo right after loading;
//! * the ACF run again from the source: a new window without markers, the old one keeps its;
//! * the ACF window closed and reopened by Undo: markers and the fix come back;
//! * the document's own (sonogram) H markers and the source's selection are never touched.

use super::*;
use crate::loader::LoadSource;
use egui::{Event, Modifiers, PointerButton, Pos2};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

struct Run {
    a: SaApp,
    time: f64,
}

type State = (Option<(usize, usize)>, [Option<f64>; 2], Option<f64>);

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

    /// Let the coalescing window pass so the next change is its own Undo step.
    fn gap(&mut self) {
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
    }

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
        self.gap();
    }

    fn left(&mut self, p0: Pos2, p1: Pos2) {
        self.drag(p0, p1, PointerButton::Primary, Modifiers::NONE);
    }

    fn click(&mut self, p: Pos2, button: PointerButton) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false] {
            self.frame(vec![Event::PointerButton {
                pos: p,
                button,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }
        self.gap();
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
        self.gap();
    }

    fn command(&mut self, c: Command) {
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, c);
        self.frames(2);
    }

    fn at(&mut self, id: DocId, fx: f32, fy: f32) -> Pos2 {
        let r = self.wave(id).plot_rect();
        Pos2::new(r.left() + fx * r.width(), r.top() + fy * r.height())
    }

    /// A point on the ▶ band of `id` at screen `y` (the y a drag set a marker at).
    fn band(&mut self, id: DocId, y: f32) -> Pos2 {
        let r = self.wave(id).plot_rect();
        Pos2::new(r.left() + 4.0, y)
    }

    fn state(&mut self, id: DocId) -> State {
        let t = self.a.graph.get(id).unwrap().selection.time;
        let w = self.wave(id);
        (t, w.h_markers(), w.h_fixed())
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u27t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A periodic recording (106.67 ms frame) opened; returns its id.
fn open_periodic(r: &mut Run, d: &Path) -> DocId {
    let tones: Vec<(f64, f64, f64)> = (1..=20)
        .map(|h| (f64::from(h) * 9.375, 1.0, f64::from(h) * 2.399))
        .collect();
    let x = sa_gen::multitone(SR, 40_000, &tones);
    let path = d.join("periodic.wav");
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    let n = r.a.graph.len();
    r.a.start_load(path, LoadSource::Wav(ChannelSelection::LEFT));
    r.pump("open", |a| a.graph.len() == n + 1);
    let src = *r.a.graph.ids().last().unwrap();
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(0, 16_000);
    src
}

/// The ACF of `src`'s selection, opened as the lag window.
fn run_acf(r: &mut Run, src: DocId) -> DocId {
    let n = r.a.graph.len();
    r.a.start_op(src, Operation::new(OpKind::Acf), OpenAs::Lag);
    r.pump("acf", |a| a.graph.len() == n + 1);
    let acf = *r.a.graph.ids().last().unwrap();
    r.frames(3);
    r.settle(acf);
    r.gap();
    acf
}

/// Undo / Redo across V × H, V-only, H-only, a fix (no step), the free marker's triangle, a
/// right-drag anchored on the fixed marker and a hide; each Undo gives back the markers
/// before the step, Redo after; the fixed marker follows the History rules.
#[test]
fn undo_redo_mixed_v_h_with_fixed_marker() {
    let d = tmp("chain");
    let mut r = Run::new();
    let src = open_periodic(&mut r, &d);
    let acf = run_acf(&mut r, src);
    let src_sel = r.a.graph.get(src).unwrap().selection;
    let freq0 = r.a.graph.get(acf).unwrap().selection.freq;
    let mut st: Vec<State> = vec![r.state(acf)];
    assert_eq!(st[0].1, [None, None], "none on open");
    // 1: rectangle.
    let (p0, p1) = (r.at(acf, 0.2, 0.3), r.at(acf, 0.5, 0.6));
    r.left(p0, p1);
    st.push(r.state(acf));
    // 2: flat drag (V only).
    let (p0, p1) = (r.at(acf, 0.6, 0.5), r.at(acf, 0.8, 0.5));
    r.left(p0, p1);
    st.push(r.state(acf));
    // 3: Shift-drag (H only).
    let (p0, p1) = (r.at(acf, 0.3, 0.15), r.at(acf, 0.35, 0.45));
    r.drag(p0, p1, PointerButton::Primary, Modifiers::SHIFT);
    st.push(r.state(acf));
    let (_, [Some(a3), Some(b3)], None) = st[3] else {
        panic!("{:?}", st[3]);
    };
    let hi3 = a3.max(b3);
    // Fix the upper marker: no Undo step.
    let label = r.a.history.undo_label().map(str::to_string);
    // The upper marker is at the Shift-drag's upper y, the lower at its lower y.
    let p = r.band(acf, p0.y.min(p1.y));
    r.click(p, PointerButton::Secondary);
    assert_eq!(r.wave(acf).h_fixed(), Some(hi3), "fixed");
    assert_eq!(
        r.a.history.undo_label().map(str::to_string),
        label,
        "fixing is no step"
    );
    st[3].2 = Some(hi3);
    // 4: the lower (free) marker's triangle.
    let p = r.band(acf, p0.y.max(p1.y));
    r.left(p, p + egui::vec2(0.0, 40.0));
    st.push(r.state(acf));
    // 5: right-drag: anchored on the fixed marker, the other one at the pointer.
    let (p0, p1) = (r.at(acf, 0.9, 0.1), r.at(acf, 0.9, 0.8));
    r.drag(p0, p1, PointerButton::Secondary, Modifiers::NONE);
    st.push(r.state(acf));
    // 6: double-click hide.
    let c = r.at(acf, 0.45, 0.5);
    r.double_click(c);
    st.push(r.state(acf));
    assert_eq!(st[6], (None, [None, None], None), "hidden");

    for k in 1..st.len() {
        assert_ne!(st[k], st[k - 1], "step {k} changed nothing");
    }
    assert_eq!(st[2].1, st[1].1, "flat keeps H");
    assert_eq!(st[3].0, st[2].0, "Shift keeps V");
    assert_eq!(st[4].0, st[3].0, "triangle keeps V");
    assert_eq!(st[5].0, st[4].0, "right-drag keeps V");
    assert!(
        st[4].1.contains(&Some(hi3)),
        "the fixed one stays: {:?}",
        st[4]
    );
    assert!(
        st[5].1.contains(&Some(hi3)),
        "anchored on the fixed: {:?}",
        st[5]
    );
    assert_eq!((st[4].2, st[5].2), (Some(hi3), Some(hi3)));

    // Undo all the way. The fix made after step 3 stays where its value still exists
    // (states 3…5); earlier states (other values) have no fix.
    for k in (0..st.len() - 1).rev() {
        r.command(Command::Undo);
        let got = r.state(acf);
        assert_eq!((got.0, got.1), (st[k].0, st[k].1), "Undo to {k}");
        let want_fix = if (3..=5).contains(&k) {
            Some(hi3)
        } else {
            None
        };
        assert_eq!(got.2, want_fix, "Undo to {k}: fixed");
    }
    // Redo all the way: the fixed marker as recorded (the Shift step's `after` took it).
    for (k, want) in st.iter().enumerate().skip(1) {
        r.command(Command::Redo);
        assert_eq!(r.state(acf), *want, "Redo to {k}");
    }
    // Undo of the hide brings the fixed marker back.
    r.command(Command::Undo);
    assert_eq!(r.state(acf), st[5], "Undo of the hide: fixed again");
    assert_eq!(r.a.graph.get(acf).unwrap().selection.freq, freq0);
    assert_eq!(
        r.a.graph.get(src).unwrap().selection,
        src_sel,
        "source untouched"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Hidden markers (double-click) through a session: saved and loaded as none, Undo right
/// after loading changes nothing, a rectangle works; fixed markers in a session load fixed,
/// and Undo right after loading keeps them.
#[test]
fn session_hidden_then_fixed() {
    let d = tmp("session");
    let mut r = Run::new();
    let src = open_periodic(&mut r, &d);
    let acf = run_acf(&mut r, src);
    let (p0, p1) = (r.at(acf, 0.2, 0.3), r.at(acf, 0.5, 0.6));
    r.left(p0, p1);
    let set = r.state(acf);
    let c = r.at(acf, 0.7, 0.5);
    r.double_click(c);
    assert_eq!(r.state(acf), (None, [None, None], None));
    let restore = |snap: sa_session::Session| {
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
        let id = *s.a.graph.ids().last().unwrap();
        s.settle(id);
        (s, id)
    };
    let (mut s, acf2) = restore(r.a.session_snapshot());
    assert!(s.wave(acf2).snap_available(), "the ACF window");
    assert_eq!(s.state(acf2).1, [None, None], "hidden loads as none");
    s.command(Command::Undo);
    if s.a.graph.contains(acf2) {
        assert_eq!(s.wave(acf2).h_markers(), [None, None]);
        let (p0, p1) = (s.at(acf2, 0.2, 0.3), s.at(acf2, 0.5, 0.6));
        s.left(p0, p1);
        assert!(s.wave(acf2).hist_markers().is_some(), "a rectangle works");
    }

    // Shown again with the upper one fixed → session → loaded fixed.
    r.command(Command::Undo);
    assert_eq!((r.state(acf).0, r.state(acf).1), (set.0, set.1));
    let (_, hi) = r.wave(acf).hist_markers().unwrap();
    let p = r.band(acf, p0.y);
    r.click(p, PointerButton::Secondary);
    assert_eq!(r.wave(acf).h_fixed(), Some(hi));
    let (mut s, acf3) = restore(r.a.session_snapshot());
    assert_eq!(s.state(acf3).1, set.1);
    assert_eq!(s.wave(acf3).h_fixed(), Some(hi), "loaded fixed");
    s.command(Command::Undo);
    if s.a.graph.contains(acf3) {
        assert_eq!(s.wave(acf3).h_markers(), set.1, "Undo after loading");
        assert_eq!(s.wave(acf3).h_fixed(), Some(hi));
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// The ACF run again from the same source: the new window opens without H markers (none on
/// open), the first keeps its pair; markers in one window are not the other's.
#[test]
fn acf_run_again_opens_without_markers() {
    let d = tmp("rerun");
    let mut r = Run::new();
    let src = open_periodic(&mut r, &d);
    let acf1 = run_acf(&mut r, src);
    let (p0, p1) = (r.at(acf1, 0.2, 0.3), r.at(acf1, 0.5, 0.6));
    r.left(p0, p1);
    let h1 = r.wave(acf1).h_markers();
    assert!(h1.iter().all(Option::is_some));
    let acf2 = run_acf(&mut r, src);
    assert_ne!(acf1, acf2);
    assert_eq!(r.wave(acf2).h_markers(), [None, None], "none on open");
    assert_eq!(r.wave(acf1).h_markers(), h1, "the first keeps its");
    let (p0, p1) = (r.at(acf2, 0.1, 0.1), r.at(acf2, 0.3, 0.2));
    r.left(p0, p1);
    assert_ne!(r.wave(acf2).h_markers(), h1);
    assert_eq!(r.wave(acf1).h_markers(), h1, "independent");
    // Undo the second window's step: the first is untouched.
    r.command(Command::Undo);
    assert_eq!(r.wave(acf2).h_markers(), [None, None]);
    assert_eq!(r.wave(acf1).h_markers(), h1);
    let _ = std::fs::remove_dir_all(&d);
}

/// The ACF window closed, then Undo of the close reopens it with its H markers and the fix.
#[test]
fn close_and_reopen_keeps_markers_and_fix() {
    let d = tmp("reopen");
    let mut r = Run::new();
    let src = open_periodic(&mut r, &d);
    let acf = run_acf(&mut r, src);
    let (p0, p1) = (r.at(acf, 0.2, 0.3), r.at(acf, 0.5, 0.6));
    r.left(p0, p1);
    let (lo, _) = r.wave(acf).hist_markers().unwrap();
    let p = r.band(acf, p1.y);
    r.click(p, PointerButton::Secondary);
    let st = r.state(acf);
    assert_eq!(st.2, Some(lo));
    r.a.close_docs(&[acf], Some("close acf".into()));
    r.frames(2);
    assert!(!r.a.graph.contains(acf));
    r.command(Command::Undo);
    r.pump("reopen", |a| a.graph.contains(acf) && !a.history.busy());
    r.frames(3);
    r.settle(acf);
    assert!(r.wave(acf).snap_available(), "the ACF window");
    assert_eq!(r.state(acf), st, "markers and fix back");
    let _ = std::fs::remove_dir_all(&d);
}
