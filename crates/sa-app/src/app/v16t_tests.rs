//! V-16 (GitHub issue #24), tester's workflow and edge tests through `SaApp`: hide / show
//! cycles mixed with mode switches (the real `- VMW -` action and `WaveForm`), locked V and
//! fixed H markers, Undo / Redo chains, Save / Open Session while hidden, TS changed while
//! hidden, `Zoom: full reset` (bottom-row button and the More menu) at extreme zoom, a very
//! short record, an I/Q record, and the WaveForm's own double-click (U-25) unchanged.

use super::*;
use crate::loader::LoadSource;
use egui::accesskit::{Role, TreeUpdate};
use egui::{Event, Modifiers, PointerButton, Pos2};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

/// The window's markers: V (document), the WF's H pair, the VMW row markers.
type Marks = (Option<(usize, usize)>, [Option<f64>; 2], Option<(f64, f64)>);

const HIDDEN: Marks = (None, [None, None], None);

struct Run {
    a: SaApp,
    time: f64,
    /// The accesskit tree of the last frame.
    tree: Option<TreeUpdate>,
}

impl Run {
    fn new() -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, Default::default()),
            time: 0.0,
            tree: None,
        }
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let ctx = self.a.ctx.clone();
        ctx.enable_accesskit();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                egui::vec2(1400.0, 900.0),
            )),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let mut out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
        if let Some(t) = out.platform_output.accesskit_update.take() {
            self.tree = Some(t);
        }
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
            self.frames(1);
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
                .is_some_and(|w| w.is_settled())
            {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "VMW raster");
            std::thread::sleep(Duration::from_millis(2));
        }
        self.frames(3);
    }

    /// Time passes beyond the coalescing window: the next change is its own Undo step.
    fn commit(&mut self) {
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(3);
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
        self.commit();
    }

    fn click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false] {
            self.frame(vec![Event::PointerButton {
                pos: p,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }
        self.frames(3);
    }

    fn drag(&mut self, p0: Pos2, p1: Pos2, button: PointerButton, mods: Modifiers) {
        let btn = |pos, pressed| Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers: mods,
        };
        let m = Event::ModifiersChanged(mods);
        self.frame(vec![m.clone()]);
        self.frame(vec![m.clone(), Event::PointerMoved(p0)]);
        self.frame(vec![m.clone(), btn(p0, true)]);
        for k in 1..=6 {
            let p = p0 + (p1 - p0) * (k as f32 / 6.0);
            self.frame(vec![m.clone(), Event::PointerMoved(p)]);
        }
        self.frame(vec![m, btn(p1, false)]);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        self.frames(2);
        self.commit();
    }

    fn command(&mut self, c: Command) {
        self.commit();
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, c);
        self.frames(3);
        // Undo / Redo raise the document's sonogram: the WF window in front again.
        if let Some(&id) = self.a.graph.ids().first() {
            self.a.raise.push(wave_window_id(id));
            self.frames(3);
        }
    }

    fn marks(&mut self, id: DocId) -> Marks {
        let t = self.a.graph.get(id).unwrap().selection.time;
        let h = self.wave(id).h_markers();
        let rows = self.vmw(id).row_markers();
        (t, h, rows)
    }

    fn centre(&mut self, id: DocId) -> Pos2 {
        self.vmw(id).raster_rect().center()
    }

    fn wf_centre(&mut self, id: DocId) -> Pos2 {
        self.wave(id).plot_rect().center()
    }

    fn depth(&self) -> usize {
        self.a.history.depth().0
    }

    /// `- VMW -` as the WF window's button does (open_vmw: TS / start follow the V markers).
    fn switch_vmw(&mut self, id: DocId) {
        self.a.handle_action(id, ViewAction::Vmw);
        self.settle_vmw(id);
        assert!(self.wave(id).in_vmw());
    }

    /// `WaveForm` (back to the WaveForm mode, the panel kept).
    fn switch_wf(&mut self, id: DocId) {
        self.wave(id).set_vmw_mode(false);
        self.frames(3);
        assert!(!self.wave(id).in_vmw());
    }

    /// The `Zoom: full reset` icon of the VMW bottom row: the node with its hover text just
    /// left of the bottom row's `TS` label (the lowest `TS` label in the tree).
    fn reset_button(&mut self) -> Pos2 {
        self.frames(2);
        let t = self.tree.as_ref().expect("an accesskit tree");
        let rect = |n: &egui::accesskit::Node| {
            n.bounds().map(|b| {
                egui::Rect::from_min_max(
                    egui::pos2(b.x0 as f32, b.y0 as f32),
                    egui::pos2(b.x1 as f32, b.y1 as f32),
                )
            })
        };
        let ts = t
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == Role::Label && n.label().or(n.value()) == Some("TS"))
            .filter_map(|(_, n)| rect(n))
            .max_by(|a, b| a.center().y.total_cmp(&b.center().y))
            .expect("the bottom row's TS label");
        t.nodes
            .iter()
            .filter(|(_, n)| n.label() == Some(crate::plot_util::ZOOM_RESET_TIP))
            .filter_map(|(_, n)| rect(n))
            .filter(|r| r.right() <= ts.left() + 1.0 && (r.center().y - ts.center().y).abs() < 8.0)
            .max_by(|a, b| a.right().total_cmp(&b.right()))
            .expect("the Zoom: full reset button")
            .center()
    }

    /// The node labelled `label` (any role): its centre and whether it is enabled.
    fn find(&mut self, label: &str) -> Option<(Pos2, bool)> {
        self.frames(2);
        let t = self.tree.as_ref()?;
        t.nodes.iter().find_map(|(_, n)| {
            (n.label().or(n.value()) == Some(label)).then(|| {
                let b = n.bounds()?;
                Some((
                    egui::pos2(((b.x0 + b.x1) / 2.0) as f32, ((b.y0 + b.y1) / 2.0) as f32),
                    !n.is_disabled(),
                ))
            })?
        })
    }
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-v16t-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn square(n: usize) -> sa_core::Samples {
    let x: Vec<f32> = (0..n)
        .map(|k| if (k / 160) % 2 == 0 { 0.5 } else { -0.5 })
        .collect();
    sa_core::Samples::from(x)
}

/// Open `samples` from a float WAV in a WF window in VMW with V markers `sel` (the `- VMW -`
/// action: TS = their Δt).
fn open(
    dir: &std::path::Path,
    samples: sa_core::Samples,
    src: LoadSource,
    sel: (usize, usize),
) -> (Run, DocId) {
    let path = dir.join("rec.wav");
    sa_io::write_wav_file_meta(&path, &samples, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    let mut r = Run::new();
    r.a.start_load(path, src);
    r.pump("open", |a| a.graph.len() == 1);
    let id = r.a.graph.ids()[0];
    r.frames(2);
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(sel.0, sel.1);
    r.commit();
    r.switch_vmw(id);
    (r, id)
}

fn real(dir: &std::path::Path, n: usize, sel: (usize, usize)) -> (Run, DocId) {
    open(dir, square(n), LoadSource::Wav(ChannelSelection::LEFT), sel)
}

/// V, H and rows set, As time on at 1 × dT (25 ms).
fn arm(r: &mut Run, id: DocId) -> Marks {
    r.wave(id).set_h_markers([Some(-0.2), Some(0.3)]);
    r.vmw(id).set_row_markers(Some((0.2, 0.3)));
    r.commit();
    r.vmw(id).set_as_time(true, Some(200.0 / SR));
    r.frames(2);
    assert_eq!(r.vmw(id).as_time(), (true, 1));
    let m = r.marks(id);
    assert_eq!(
        m,
        (Some((800, 1000)), [Some(-0.2), Some(0.3)], Some((0.2, 0.3)))
    );
    m
}

/// Hide / show in both modes, through the real `- VMW -` action: a WF-mode hide leaves the
/// rows (only V and H are the WF plot's), keeps As time; a VMW double-click then hides the
/// rows only and the next one brings everything back; a VMW hide shown in WF brings the rows
/// too; TS, the As time multiple and one Undo step per double-click throughout.
#[test]
fn v16t_hide_show_cycles_across_mode_switches() {
    let d = tmp("modes");
    let (mut r, id) = real(&d, 16_000, (800, 1000));
    let shown = arm(&mut r, id);
    let ts = r.vmw(id).period();
    assert!((ts - 0.025).abs() < 1e-12, "TS = dT: {ts}");
    let c = r.centre(id);

    // 1. Hide in the WaveForm mode: V and H off, the rows stay (they are VMW's).
    r.switch_wf(id);
    let pc = r.wf_centre(id);
    let n = r.depth();
    r.double_click(pc);
    assert_eq!(
        r.marks(id),
        (None, [None, None], Some((0.2, 0.3))),
        "WF hide: V, H"
    );
    assert_eq!(r.depth(), n + 1, "one Undo step");
    // 2. Back in VMW (`- VMW -` without V markers: TS and start untouched): As time kept.
    r.switch_vmw(id);
    assert_eq!(r.vmw(id).as_time(), (true, 1), "WF hide keeps As time");
    assert_eq!(r.vmw(id).period(), ts);
    // 3. VMW double-click: only the rows are shown → only they go.
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN, "rows hidden too");
    assert_eq!(r.depth(), n + 2);
    assert_eq!(r.vmw(id).as_time(), (true, 1));
    // 4. The next one: everything back (V, H from the WF stash, the rows).
    r.double_click(c);
    assert_eq!(r.marks(id), shown, "all back");
    assert_eq!(r.depth(), n + 3);
    assert_eq!(r.vmw(id).as_time(), (true, 1));
    assert_eq!(r.vmw(id).period(), ts, "TS unchanged");

    // 5. Hide in VMW, show in WF: the rows come back with V and H.
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN);
    r.switch_wf(id);
    r.double_click(pc);
    assert_eq!(r.marks(id), shown, "WF show brings the rows");
    assert_eq!(r.depth(), n + 5);
    // `- VMW -` with the markers back: TS = 1 × dT again (as before), As time on.
    r.switch_vmw(id);
    assert_eq!(r.vmw(id).as_time(), (true, 1));
    assert!((r.vmw(id).period() - ts).abs() < 1e-12);

    // 6. Hide in VMW, WF and back without a show: still hidden, the next VMW double-click
    //    shows everything.
    r.double_click(c);
    r.switch_wf(id);
    assert_eq!(r.marks(id), HIDDEN);
    r.switch_vmw(id);
    assert_eq!(r.marks(id), HIDDEN);
    assert!(r.vmw(id).as_time().0, "still hidden: As time on");
    r.double_click(c);
    assert_eq!(r.marks(id), shown);

    // 7. Many cycles: each double-click is one step, the state alternates exactly.
    let n = r.depth();
    for k in 0..6 {
        r.double_click(c);
        let want = if k % 2 == 0 { HIDDEN } else { shown };
        assert_eq!(r.marks(id), want, "cycle {k}");
        assert_eq!(r.depth(), n + k + 1, "cycle {k}: one step");
        assert_eq!(r.vmw(id).as_time(), (true, 1), "cycle {k}");
        assert_eq!(r.vmw(id).period(), ts, "cycle {k}");
    }
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// A locked (red) V marker and a fixed H marker come back locked / fixed after a VMW hide,
/// after a WF-mode show of a VMW hide, and after a WF-mode hide shown in VMW.
#[test]
fn v16t_locked_markers_come_back_locked() {
    let d = tmp("locked");
    let (mut r, id) = real(&d, 16_000, (800, 1000));
    let shown = arm(&mut r, id);
    r.wave(id).set_locked(Some(1000));
    r.wave(id).set_h_fixed(Some(0.3));
    r.frames(3);
    assert_eq!(r.wave(id).locked_marker(), Some(1000));
    assert_eq!(r.wave(id).h_fixed(), Some(0.3));
    let c = r.centre(id);
    // VMW hide / show.
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN);
    assert_eq!(
        r.wave(id).locked_marker(),
        None,
        "the lock goes with the markers"
    );
    assert_eq!(r.wave(id).h_fixed(), None);
    r.double_click(c);
    assert_eq!(r.marks(id), shown);
    assert_eq!(r.wave(id).locked_marker(), Some(1000), "back locked (VMW)");
    assert_eq!(r.wave(id).h_fixed(), Some(0.3), "back fixed (VMW)");
    // VMW hide, WF show.
    r.double_click(c);
    r.switch_wf(id);
    let pc = r.wf_centre(id);
    r.double_click(pc);
    assert_eq!(r.marks(id), shown);
    assert_eq!(
        r.wave(id).locked_marker(),
        Some(1000),
        "back locked (WF show)"
    );
    assert_eq!(r.wave(id).h_fixed(), Some(0.3));
    // WF hide, VMW show (the rows were not hidden: the first VMW double-click hides them).
    r.double_click(pc);
    assert_eq!(r.wave(id).locked_marker(), None);
    r.switch_vmw(id);
    let c = r.centre(id);
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN);
    r.double_click(c);
    assert_eq!(r.marks(id), shown);
    assert_eq!(
        r.wave(id).locked_marker(),
        Some(1000),
        "back locked (VMW show)"
    );
    assert_eq!(r.wave(id).h_fixed(), Some(0.3));
    // The lock is passed to the raster: a hide / show with the lock on the first marker.
    r.wave(id).set_locked(Some(800));
    r.frames(3);
    r.double_click(c);
    r.double_click(c);
    assert_eq!(r.wave(id).locked_marker(), Some(800));
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// Undo / Redo chain over hide, show, hide (three steps): each Undo / Redo restores the
/// exact markers; As time and TS stay; after an Undo of a hide the next double-click hides
/// again (not a second show); Redo is gone after a new double-click.
#[test]
fn v16t_undo_redo_chain() {
    let d = tmp("undo");
    let (mut r, id) = real(&d, 16_000, (800, 1000));
    let shown = arm(&mut r, id);
    let ts = r.vmw(id).period();
    let c = r.centre(id);
    let n = r.depth();
    r.double_click(c); // hide
    r.double_click(c); // show
    r.double_click(c); // hide
    assert_eq!(r.depth(), n + 3);
    assert_eq!(r.marks(id), HIDDEN);
    let states = [shown, HIDDEN, shown, HIDDEN];
    // Undo × 3.
    for k in (0..3).rev() {
        r.command(Command::Undo);
        assert!(r.wave(id).in_vmw());
        assert_eq!(r.marks(id), states[k], "Undo to state {k}");
        assert_eq!(
            r.a.history.depth(),
            (n + k, 3 - k),
            "depth after Undo to {k}"
        );
        assert_eq!(r.vmw(id).as_time(), (true, 1), "Undo to {k}: As time");
        assert_eq!(r.vmw(id).period(), ts);
    }
    // Redo × 3.
    for (k, &want) in states.iter().enumerate().skip(1) {
        r.command(Command::Redo);
        assert_eq!(r.marks(id), want, "Redo to state {k}");
        assert_eq!(r.a.history.depth(), (n + k, 3 - k));
        assert_eq!(r.vmw(id).as_time(), (true, 1), "Redo to {k}: As time");
        assert_eq!(r.vmw(id).period(), ts);
    }
    // Undo the last hide, then a double-click: the shown markers hide (one new step, Redo
    // cleared), the next shows them.
    r.command(Command::Undo);
    assert_eq!(r.marks(id), shown);
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN, "after Undo a double-click hides");
    assert_eq!(r.a.history.depth(), (n + 3, 0), "Redo cleared");
    r.double_click(c);
    assert_eq!(r.marks(id), shown);
    assert_eq!(r.vmw(id).as_time(), (true, 1));
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// Locked V marker hidden, Undo of the hide: the markers come back; the following hide /
/// show still returns the lock (V-16: "a locked V marker comes back locked").
#[test]
fn v16t_undo_of_a_locked_hide_keeps_the_lock() {
    let d = tmp("undo-lock");
    let (mut r, id) = real(&d, 16_000, (800, 1000));
    let shown = arm(&mut r, id);
    r.wave(id).set_locked(Some(1000));
    r.frames(3);
    let c = r.centre(id);
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN);
    r.command(Command::Undo);
    assert_eq!(r.marks(id), shown, "Undo of the hide");
    let after_undo = r.wave(id).locked_marker();
    r.double_click(c);
    r.double_click(c);
    assert_eq!(r.marks(id), shown);
    assert_eq!(
        (after_undo, r.wave(id).locked_marker()),
        (Some(1000), Some(1000)),
        "the lock after Undo of the hide, and after the next hide / show"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Save / Open Session while hidden (with a lock, As time, a strobe step and a zoom): the
/// window loads in VMW with none of the markers, no lock, As time off (no markers, none
/// hidden), TS, the step and the zoom kept, no Undo step; a double-click there brings
/// nothing; the original window still shows its markers afterwards.
#[test]
fn v16t_session_while_hidden() {
    let d = tmp("session");
    let (mut r, id) = real(&d, 16_000, (800, 1000));
    let shown = arm(&mut r, id);
    r.wave(id).set_locked(Some(800));
    r.vmw(id).apply_kv("step", "3");
    r.vmw(id).set_x_view(0.25, 0.5);
    r.frames(3);
    let ts = r.vmw(id).period();
    let c = r.centre(id);
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN);
    assert!(r.vmw(id).as_time().0);
    let snap = r.a.session_snapshot();
    let json = serde_json::to_string(&snap).unwrap();
    let s: sa_session::Session = serde_json::from_str(&json).expect("session parses");
    let choices: Vec<_> = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    let mut q = Run::new();
    q.a.restore_session(s, choices);
    q.pump("restore", |a| {
        a.graph.len() == 1 && a.views.values().all(|v| v.wave.is_some())
    });
    let id2 = q.a.graph.ids()[0];
    q.settle_vmw(id2);
    q.commit();
    assert!(q.wave(id2).in_vmw());
    assert_eq!(q.marks(id2), HIDDEN, "loaded without markers");
    assert_eq!(q.wave(id2).locked_marker(), None, "no lock");
    assert_eq!(q.wave(id2).h_fixed(), None);
    assert!(
        !q.vmw(id2).as_time().0,
        "no hidden markers in a session: As time off"
    );
    assert_eq!(q.vmw(id2).period(), ts, "TS kept");
    assert_eq!(q.vmw(id2).step(), 3, "step kept");
    assert_eq!(q.vmw(id2).x_view(), (0.25, 0.5), "X view kept");
    assert_eq!(q.depth(), 0);
    let c2 = q.centre(id2);
    q.double_click(c2);
    assert_eq!(q.marks(id2), HIDDEN, "nothing to bring back");
    assert_eq!(q.depth(), 0);
    // The WaveForm mode of the loaded window: nothing to bring back either.
    q.switch_wf(id2);
    let pc = q.wf_centre(id2);
    q.double_click(pc);
    assert_eq!(q.marks(id2), HIDDEN);
    assert_eq!(q.depth(), 0);
    // The saving window is untouched by the snapshot.
    r.double_click(c);
    assert_eq!(r.marks(id), shown);
    assert_eq!(r.wave(id).locked_marker(), Some(800));
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    assert!(q.a.errors.is_empty(), "{:?}", q.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// TS changed while the markers are hidden (the period set directly, a strobe step): TS
/// stays as set while hidden and after the show (As time on, no longer bound to dT, as V-15:
/// a TS set another way stays); the regulator re-binds it to whole multiples. The TS field
/// (typed) switches As time off as before.
#[test]
fn v16t_ts_changed_while_hidden() {
    let d = tmp("ts");
    let (mut r, id) = real(&d, 16_000, (800, 1000));
    let shown = arm(&mut r, id);
    let c = r.centre(id);
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN);
    r.vmw(id).apply_kv("period", "40");
    r.vmw(id).apply_kv("step", "2");
    r.frames(3);
    assert!((r.vmw(id).period() - 0.040).abs() < 1e-12);
    assert!(r.vmw(id).as_time().0, "hidden: As time on");
    r.double_click(c);
    assert_eq!(r.marks(id), shown);
    r.frames(3);
    assert!(
        (r.vmw(id).period() - 0.040).abs() < 1e-12,
        "TS kept after the show: {}",
        r.vmw(id).period()
    );
    assert_eq!(r.vmw(id).step(), 2);
    assert!(r.vmw(id).as_time().0, "As time still on with the markers");
    // A regulator step (N = 2 bound) with dT back: TS = 2 × 25 ms.
    r.vmw(id).set_mult(2);
    r.frames(3);
    assert!(
        (r.vmw(id).period() - 0.050).abs() < 1e-12,
        "bound to 2 × dT: {}",
        r.vmw(id).period()
    );
    assert_eq!(r.vmw(id).as_time(), (true, 2));
    // Hidden with N = 2: TS stays 50 ms, N kept; the show: still 2 × dT.
    r.double_click(c);
    assert_eq!(r.vmw(id).as_time(), (true, 2));
    assert!((r.vmw(id).period() - 0.050).abs() < 1e-12);
    r.double_click(c);
    assert_eq!(r.vmw(id).as_time(), (true, 2));
    assert!((r.vmw(id).period() - 0.050).abs() < 1e-12);
    // Hidden, then an explicit TS (as the ACF's lag via `retarget`): As time off; the show
    // does not switch it back on.
    r.double_click(c);
    r.vmw(id).retarget(Some(0.030), None, true);
    r.frames(3);
    assert!(!r.vmw(id).as_time().0);
    r.double_click(c);
    assert_eq!(r.marks(id), shown);
    assert!(!r.vmw(id).as_time().0, "the show does not turn As time on");
    assert!((r.vmw(id).period() - 0.030).abs() < 1e-12, "TS kept");
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// `Zoom: full reset` at the extremes of both axes: the narrowest X window (8 samples), the
/// widest (8 lines), the largest Y zoom (40 px per row) and rows merged far below a pixel;
/// X = 0…TS, Y = the preset; TS, start, step, markers (shown or hidden), As time and the
/// Undo depth stay; the hidden markers still come back after it. The More menu entry does the
/// same and is disabled at the full view. A double-click on a scale while hidden resets one
/// axis and does not show the markers.
#[test]
fn v16t_full_reset_at_extreme_zoom() {
    let d = tmp("reset");
    // 2000 lines of 25 ms; step 2: 1000 rows, more than the raster's pixel rows.
    let (mut r, id) = real(&d, 400_000, (800, 1000));
    let shown = arm(&mut r, id);
    r.vmw(id).set_y_scale(3);
    r.vmw(id).apply_kv("step", "2");
    r.frames(3);
    let keep = |r: &mut Run| {
        let v = r.vmw(id);
        (v.period(), v.start(), v.step(), v.as_time())
    };
    let k0 = keep(&mut r);
    let n = r.depth();
    let check_reset = |r: &mut Run, what: &str| {
        assert_eq!(r.vmw(id).x_view(), (0.0, 1.0), "{what}: X = 0…TS");
        assert_eq!(r.vmw(id).row_h(), 3.0, "{what}: Y = the preset");
        assert_eq!(r.vmw(id).merge(), 1, "{what}");
    };
    // Narrowest X (clamped to 8 samples of a 200-sample line), largest Y.
    r.vmw(id).set_x_view(0.6, 1e-9);
    r.vmw(id).apply_kv("yzoom", "1000");
    r.settle_vmw(id);
    let (a, w) = r.vmw(id).x_view();
    assert!(
        (w - 8.0 / 200.0).abs() < 1e-9 && a > 0.5,
        "X min span: {a} {w}"
    );
    assert_eq!(r.vmw(id).row_h(), 40.0, "Y max");
    let b = r.reset_button();
    r.click(b);
    r.settle_vmw(id);
    check_reset(&mut r, "narrowest");
    assert_eq!(keep(&mut r), k0, "TS, start, step, As time kept");
    assert_eq!(r.marks(id), shown, "markers kept");
    assert_eq!(r.depth(), n, "no Undo step");
    // Widest X (8 lines), rows merged (1e-4 px per row), markers hidden.
    let c = r.centre(id);
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN);
    let n = r.depth();
    r.vmw(id).set_x_view(0.0, 100.0);
    r.vmw(id).apply_kv("yzoom", "0.0001");
    r.settle_vmw(id);
    assert_eq!(r.vmw(id).x_view(), (0.0, 8.0), "X max: 8 lines");
    assert!(r.vmw(id).merge() > 1, "merged: {}", r.vmw(id).merge());
    let b = r.reset_button();
    r.click(b);
    r.settle_vmw(id);
    check_reset(&mut r, "widest, hidden");
    assert_eq!(keep(&mut r), k0);
    assert_eq!(r.marks(id), HIDDEN, "still hidden");
    assert_eq!(r.depth(), n);
    // The More menu: zoomed → enabled, resets; at the full view → disabled.
    r.vmw(id).set_x_view(0.4, 0.1);
    r.vmw(id).apply_kv("yzoom", "9");
    r.settle_vmw(id);
    let (more, _) = r.find("More ▾").expect("More ▾");
    r.click(more);
    let (item, on) = r
        .find("Zoom: X 0…TS, Y scale preset")
        .expect("the More menu entry");
    assert!(on, "enabled while zoomed");
    r.click(item);
    r.settle_vmw(id);
    check_reset(&mut r, "More menu");
    assert_eq!(keep(&mut r), k0);
    let (more, _) = r.find("More ▾").expect("More ▾");
    r.click(more);
    let (_, on) = r
        .find("Zoom: X 0…TS, Y scale preset")
        .expect("the More menu entry");
    assert!(!on, "disabled at the full view");
    r.frame(vec![Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    }]);
    r.frames(3);
    // Hidden: a double-click on the X scale resets X only, the Y scale Y only; no show.
    r.vmw(id).set_x_view(0.4, 0.1);
    r.vmw(id).apply_kv("yzoom", "9");
    r.settle_vmw(id);
    let rect = r.vmw(id).raster_rect();
    let n = r.depth();
    r.double_click(egui::pos2(
        rect.center().x,
        rect.bottom() + crate::scales::AXIS_H / 2.0,
    ));
    assert_eq!(r.vmw(id).x_view(), (0.0, 1.0));
    assert_eq!(r.vmw(id).row_h(), 9.0, "Y kept");
    assert_eq!(r.marks(id), HIDDEN, "a scale double-click shows nothing");
    r.vmw(id).set_x_view(0.4, 0.1);
    r.frames(2);
    let xv = r.vmw(id).x_view();
    r.double_click(egui::pos2(
        rect.left() - crate::scales::AXIS_W / 2.0,
        rect.center().y,
    ));
    assert_eq!(r.vmw(id).row_h(), 3.0, "Y reset");
    assert_eq!(r.vmw(id).x_view(), xv, "X kept");
    assert_eq!(r.marks(id), HIDDEN);
    assert_eq!(r.depth(), n, "no Undo step");
    // The hidden markers come back after all that.
    r.double_click(c);
    assert_eq!(r.marks(id), shown);
    assert_eq!(keep(&mut r), k0);
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// A very short record (240 samples, 30 ms; dT = 80 samples): hide / show, As time (N ≤ 3),
/// full reset, Undo.
#[test]
fn v16t_very_short_record() {
    let d = tmp("short");
    let (mut r, id) = real(&d, 240, (40, 120));
    let dt = 80.0 / SR;
    assert!((r.vmw(id).period() - dt).abs() < 1e-12);
    r.vmw(id).set_row_markers(Some((0.005, 0.015)));
    r.commit();
    r.vmw(id).set_as_time(true, Some(dt));
    r.frames(2);
    assert_eq!(r.vmw(id).as_time(), (true, 1));
    let shown = r.marks(id);
    assert_eq!(shown, (Some((40, 120)), [None, None], Some((0.005, 0.015))));
    let c = r.centre(id);
    let n = r.depth();
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN);
    assert_eq!(r.depth(), n + 1);
    assert!(r.vmw(id).as_time().0);
    r.vmw(id).set_x_view(0.2, 1e-9);
    r.frames(2);
    let (_, w) = r.vmw(id).x_view();
    assert!((w - 0.1).abs() < 1e-9, "8 of 80 samples: {w}");
    let b = r.reset_button();
    r.click(b);
    assert_eq!(r.vmw(id).x_view(), (0.0, 1.0));
    r.double_click(c);
    assert_eq!(r.marks(id), shown);
    assert_eq!(r.vmw(id).as_time(), (true, 1));
    assert!((r.vmw(id).period() - dt).abs() < 1e-12);
    r.command(Command::Undo);
    assert_eq!(r.marks(id), HIDDEN);
    r.command(Command::Undo);
    assert_eq!(r.marks(id), shown);
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// An I/Q record (stereo float WAV opened as I/Q): the raster shows I; hide / show of V, H
/// and rows, As time, WF-mode show and Undo work as for a real record.
#[test]
fn v16t_iq_record() {
    let d = tmp("iq");
    let z: Vec<sa_core::Complex32> = (0..16_000)
        .map(|k| {
            let ph = 2.0 * std::f32::consts::PI * 400.0 * k as f32 / SR as f32;
            sa_core::Complex32::new(0.5 * ph.cos(), 0.5 * ph.sin())
        })
        .collect();
    let (mut r, id) = open(
        &d,
        sa_core::Samples::Complex(z.into()),
        LoadSource::Wav(ChannelSelection::IQ),
        (800, 1000),
    );
    assert!(
        r.a.graph
            .get(id)
            .unwrap()
            .signal
            .samples
            .as_complex()
            .is_some(),
        "I/Q"
    );
    assert_eq!(r.vmw(id).component(), 0, "I");
    let shown = arm(&mut r, id);
    let ts = r.vmw(id).period();
    let c = r.centre(id);
    let n = r.depth();
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN);
    assert_eq!(r.depth(), n + 1);
    assert_eq!(r.vmw(id).as_time(), (true, 1));
    r.double_click(c);
    assert_eq!(r.marks(id), shown);
    assert_eq!(r.vmw(id).period(), ts);
    r.double_click(c);
    r.switch_wf(id);
    let pc = r.wf_centre(id);
    r.double_click(pc);
    assert_eq!(r.marks(id), shown, "WF show (I/Q) brings the rows");
    r.command(Command::Undo);
    assert_eq!(r.marks(id), HIDDEN);
    r.command(Command::Redo);
    assert_eq!(r.marks(id), shown);
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// Hidden in VMW, a new V pair dragged in the raster drops the hidden ones: the old markers
/// never come back. As time: observed to stay on and follow the new pair (V-8: TS = N × the
/// new dT); the requirement's wording lists "a new V … drag" among the drops that switch it
/// off — with a new V pair there are markers, so As time works with them (reported).
#[test]
fn v16t_new_v_drag_in_vmw_drops_hidden() {
    let d = tmp("vdrag");
    let (mut r, id) = real(&d, 16_000, (800, 1000));
    arm(&mut r, id);
    let c = r.centre(id);
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN);
    let rect = r.vmw(id).raster_rect();
    // The first rows (the record's 80 rows do not fill the raster).
    let y = rect.top() + 20.0;
    r.drag(
        egui::pos2(rect.left() + 0.2 * rect.width(), y),
        egui::pos2(rect.left() + 0.6 * rect.width(), y),
        PointerButton::Primary,
        Modifiers::NONE,
    );
    let new = r.marks(id);
    assert!(new.0.is_some(), "a new V pair: {new:?}");
    assert_ne!(new.0, Some((800, 1000)));
    assert_eq!(
        (new.1, new.2),
        ([None, None], None),
        "H and rows stay hidden"
    );
    let (a, b) = new.0.unwrap();
    let new_dt = (b as f64 - a as f64).abs() / SR;
    assert_eq!(
        r.vmw(id).as_time(),
        (true, 1),
        "As time works with the new pair"
    );
    assert!(
        (r.vmw(id).period() - new_dt).abs() < 1e-9,
        "TS = 1 × the new dT: {} vs {new_dt}",
        r.vmw(id).period()
    );
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN);
    r.double_click(c);
    assert_eq!(r.marks(id), new, "only the new pair comes back");
    let _ = std::fs::remove_dir_all(&d);
}

/// Rows hidden alone (no V / H markers anywhere), then a double-click in the WaveForm mode:
/// the requirement says a show in the WaveForm mode brings the hidden rows back.
#[test]
fn v16t_rows_only_hidden_shown_from_wf() {
    let d = tmp("rows-only");
    let (mut r, id) = real(&d, 16_000, (800, 1000));
    r.a.graph.get_mut(id).unwrap().selection = Selection::default();
    r.vmw(id).set_row_markers(Some((0.2, 0.3)));
    r.commit();
    let c = r.centre(id);
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN);
    r.switch_wf(id);
    let pc = r.wf_centre(id);
    let n = r.depth();
    r.double_click(pc);
    let wf_show = r.marks(id);
    // Back in VMW the rows are shown: a double-click there hides them again.
    r.switch_vmw(id);
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN, "VMW hide of the shown rows");
    assert_eq!(
        (wf_show, r.depth() - n),
        ((None, [None, None], Some((0.2, 0.3))), 2),
        "a WF double-click brings the hidden rows back (one step)"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// U-25 / U-28 unchanged: a plain WaveForm window (VMW never opened) hides / shows V and H
/// (lock and fix kept) in one Undo step each; Undo / Redo; a new V drag drops the hidden ones.
#[test]
fn v16t_u25_wf_double_click_unchanged() {
    let d = tmp("u25");
    let path = d.join("sq.wav");
    sa_io::write_wav_file_meta(
        &path,
        &square(16_000),
        SR,
        sa_io::WavSampleFormat::Float32,
        None,
    )
    .unwrap();
    let mut r = Run::new();
    r.a.start_load(path, LoadSource::Wav(ChannelSelection::LEFT));
    r.pump("open", |a| a.graph.len() == 1);
    let id = r.a.graph.ids()[0];
    r.frames(2);
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(800, 1000);
    r.commit();
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(5);
    assert!(r.wave(id).vmw_panel().is_none(), "no VMW panel");
    r.wave(id).set_h_markers([Some(-0.2), Some(0.3)]);
    r.wave(id).set_locked(Some(1000));
    r.wave(id).set_h_fixed(Some(-0.2));
    r.commit();
    let marks = |r: &mut Run| {
        (
            r.a.graph.get(id).unwrap().selection.time,
            r.wave(id).h_markers(),
            r.wave(id).locked_marker(),
            r.wave(id).h_fixed(),
        )
    };
    let shown = marks(&mut r);
    assert_eq!(
        shown,
        (
            Some((800, 1000)),
            [Some(-0.2), Some(0.3)],
            Some(1000),
            Some(-0.2)
        )
    );
    let off = (None, [None, None], None, None);
    let pc = r.wf_centre(id);
    let n = r.depth();
    r.double_click(pc);
    assert_eq!(marks(&mut r), off);
    assert_eq!(r.depth(), n + 1);
    r.double_click(pc);
    assert_eq!(marks(&mut r), shown);
    assert_eq!(r.depth(), n + 2);
    r.double_click(pc);
    r.command(Command::Undo);
    assert_eq!(
        (marks(&mut r).0, marks(&mut r).1),
        (shown.0, shown.1),
        "Undo of the hide"
    );
    r.command(Command::Redo);
    assert_eq!(marks(&mut r), off);
    // A new V drag while hidden: the old ones do not come back.
    let pr = r.wave(id).plot_rect();
    let y = pr.top() + 0.5 * pr.height();
    r.drag(
        egui::pos2(pr.left() + 0.3 * pr.width(), y),
        egui::pos2(pr.left() + 0.6 * pr.width(), y),
        PointerButton::Primary,
        Modifiers::NONE,
    );
    let new = marks(&mut r);
    assert!(new.0.is_some() && new.0 != shown.0, "{new:?}");
    assert_eq!(new.1, [None, None], "the old H pair stays dropped");
    r.double_click(pc);
    assert_eq!(marks(&mut r), off);
    r.double_click(pc);
    assert_eq!(marks(&mut r), new, "only the new pair");
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// The same in a plain WaveForm window (U-25, no VMW): a locked V marker hidden, Undo of
/// the hide, then a hide / show: is the lock still there? (Tells whether the VMW case is
/// V-16's or older.)
#[test]
fn v16t_u25_undo_of_a_locked_hide_keeps_the_lock() {
    let d = tmp("u25-undo-lock");
    let path = d.join("sq.wav");
    sa_io::write_wav_file_meta(
        &path,
        &square(16_000),
        SR,
        sa_io::WavSampleFormat::Float32,
        None,
    )
    .unwrap();
    let mut r = Run::new();
    r.a.start_load(path, LoadSource::Wav(ChannelSelection::LEFT));
    r.pump("open", |a| a.graph.len() == 1);
    let id = r.a.graph.ids()[0];
    r.frames(2);
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(800, 1000);
    r.commit();
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(5);
    r.wave(id).set_locked(Some(1000));
    r.commit();
    let pc = r.wf_centre(id);
    r.double_click(pc);
    assert_eq!(r.a.graph.get(id).unwrap().selection.time, None);
    r.command(Command::Undo);
    assert_eq!(r.a.graph.get(id).unwrap().selection.time, Some((800, 1000)));
    let after_undo = r.wave(id).locked_marker();
    r.double_click(pc);
    r.double_click(pc);
    assert_eq!(r.a.graph.get(id).unwrap().selection.time, Some((800, 1000)));
    assert_eq!(
        (after_undo, r.wave(id).locked_marker()),
        (Some(1000), Some(1000)),
        "the lock after Undo of the hide, and after the next hide / show"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// WaveForm mode: lock V → hide → Undo (locked again) → Redo (hidden again: the canvas sees no
/// markers) → double-click: the markers come back locked.
#[test]
fn v16t_redo_of_a_locked_hide_keeps_the_lock() {
    let d = tmp("redo-lock");
    let (mut r, id) = real(&d, 16_000, (800, 1000));
    r.switch_wf(id);
    r.wave(id).set_locked(Some(1000));
    r.commit();
    let pc = r.wf_centre(id);
    r.double_click(pc);
    assert_eq!(r.a.graph.get(id).unwrap().selection.time, None);
    r.command(Command::Undo);
    assert_eq!(r.a.graph.get(id).unwrap().selection.time, Some((800, 1000)));
    assert_eq!(r.wave(id).locked_marker(), Some(1000), "Undo: locked");
    r.command(Command::Redo);
    assert_eq!(r.a.graph.get(id).unwrap().selection.time, None);
    assert_eq!(r.wave(id).locked_marker(), None, "hidden: no lock shown");
    r.a.raise.push(wave_window_id(id));
    r.frames(3);
    r.double_click(pc);
    assert_eq!(r.a.graph.get(id).unwrap().selection.time, Some((800, 1000)));
    assert_eq!(
        r.wave(id).locked_marker(),
        Some(1000),
        "shown after Redo of the hide: locked"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// A show never replaces row markers shown now with stale hidden ones: rows A hidden, Undo
/// (A back, the stash still A), new rows B, a WaveForm double-click with nothing shown: B
/// stays.
#[test]
fn v16t_show_keeps_visible_rows() {
    let d = tmp("stale-rows");
    let (mut r, id) = real(&d, 16_000, (800, 1000));
    r.a.graph.get_mut(id).unwrap().selection = Selection::default();
    r.vmw(id).set_row_markers(Some((0.2, 0.3)));
    r.commit();
    let c = r.centre(id);
    r.double_click(c);
    assert_eq!(r.marks(id), HIDDEN);
    r.command(Command::Undo);
    assert_eq!(r.marks(id), (None, [None, None], Some((0.2, 0.3))));
    r.vmw(id).set_row_markers(Some((0.5, 0.7)));
    r.commit();
    r.switch_wf(id);
    r.a.raise.push(wave_window_id(id));
    r.frames(3);
    let pc = r.wf_centre(id);
    r.double_click(pc);
    assert_eq!(
        r.marks(id),
        (None, [None, None], Some((0.5, 0.7))),
        "the visible rows stay"
    );
    // The panel alone: a stash under visible rows is dropped, not restored later.
    let v = r.vmw(id);
    v.set_row_markers(Some((1.0, 1.1)));
    v.hide_markers();
    v.set_row_markers(Some((1.2, 1.3)));
    v.show_markers();
    assert_eq!(v.row_markers(), Some((1.2, 1.3)));
    v.set_row_markers(None);
    v.show_markers();
    assert_eq!(v.row_markers(), None, "the stale stash is gone");
    let _ = std::fs::remove_dir_all(&d);
}
