//! V-16 (GitHub issue #24), application workflow through `SaApp`: a double-click in the VMW
//! raster hides the window's markers (V markers, the WF window's H pair, the VMW row
//! markers) in one Undo step and the next one shows them; Undo / Redo of the hide; hidden,
//! then Save / Open Session: the window loads without markers (as U-25's WF) and a
//! double-click there brings nothing back; As time stays on while the markers are hidden and
//! goes off once the hidden markers are dropped (a new row-marker drag, a WF H drag); hidden
//! row markers come back with a show in the WaveForm mode.

use super::*;
use crate::loader::LoadSource;
use egui::{Event, Modifiers, PointerButton, Pos2};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

struct Run {
    a: SaApp,
    time: f64,
}

/// The window's markers: V (document), the WF's H pair, the VMW row markers.
type Marks = (Option<(usize, usize)>, [Option<f64>; 2], Option<(f64, f64)>);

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
                Pos2::ZERO,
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

    fn drag(&mut self, p0: Pos2, p1: Pos2, button: PointerButton, mods: Modifiers) {
        let btn = |pos, pressed| Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers: mods,
        };
        // The modifiers with every frame (as held keys).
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
}

#[test]
fn v16_double_click_hide_show_undo_session() {
    let d = std::env::temp_dir().join(format!("sa-v16-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let x: Vec<f32> = (0..16_000)
        .map(|k| if (k / 160) % 2 == 0 { 0.5 } else { -0.5 })
        .collect();
    let path = d.join("sq.wav");
    sa_io::write_wav_file_meta(
        &path,
        &sa_core::Samples::from(x),
        SR,
        sa_io::WavSampleFormat::Float32,
        None,
    )
    .unwrap();
    let mut r = Run::new();
    r.a.start_load(path.clone(), LoadSource::Wav(ChannelSelection::LEFT));
    r.pump("open", |a| a.graph.len() == 1);
    let id = r.a.graph.ids()[0];
    r.frames(2);
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(800, 1000);
    r.commit();
    r.a.handle_action(id, ViewAction::Vmw);
    r.settle_vmw(id);
    assert!(r.wave(id).in_vmw());
    // The WF's H pair and the VMW row markers.
    r.wave(id).set_h_markers([Some(-0.2), Some(0.3)]);
    r.vmw(id).set_row_markers(Some((0.2, 0.3)));
    r.commit();
    // As time on: TS = 1 × dT (25 ms).
    let dt = Some(200.0 / SR);
    r.vmw(id).set_as_time(true, dt);
    r.frames(2);
    assert_eq!(r.vmw(id).as_time(), (true, 1));
    let ts = r.vmw(id).period();
    let shown = r.marks(id);
    assert_eq!(
        shown,
        (Some((800, 1000)), [Some(-0.2), Some(0.3)], Some((0.2, 0.3)))
    );
    let depth = r.a.history.depth().0;
    // Hide: everything off in one Undo step; As time stays on.
    let c = r.centre(id);
    r.double_click(c);
    let hidden: Marks = (None, [None, None], None);
    assert_eq!(r.marks(id), hidden, "hidden");
    assert_eq!(r.a.history.depth().0, depth + 1, "one Undo step");
    assert!(r.wave(id).in_vmw(), "still VMW");
    assert!(r.vmw(id).as_time().0, "As time kept while hidden");
    // Show: everything back, As time works on the same dT, TS unchanged.
    r.double_click(c);
    assert_eq!(r.marks(id), shown, "shown again");
    assert_eq!(r.a.history.depth().0, depth + 2);
    assert_eq!(r.vmw(id).as_time(), (true, 1));
    assert_eq!(r.vmw(id).period(), ts);
    // Hide, Undo brings the markers back, Redo hides them again.
    r.double_click(c);
    assert_eq!(r.marks(id), hidden);
    r.command(Command::Undo);
    assert_eq!(r.marks(id), shown, "Undo of the hide");
    r.command(Command::Redo);
    assert_eq!(r.marks(id), hidden, "Redo of the hide");
    assert_eq!(
        r.vmw(id).as_time(),
        (true, 1),
        "Redo: As time kept while hidden"
    );
    // Save / Open Session while hidden: the window loads in VMW without markers.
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
    assert!(q.wave(id2).in_vmw(), "restored in VMW");
    assert_eq!(q.marks(id2), hidden, "loaded hidden = none");
    assert_eq!(q.vmw(id2).period(), ts, "TS kept");
    assert_eq!(q.a.history.depth().0, 0, "the load made no Undo step");
    // A double-click in the loaded window: nothing to bring back, no Undo step.
    let c2 = q.centre(id2);
    q.double_click(c2);
    assert_eq!(q.marks(id2), hidden);
    assert_eq!(q.a.history.depth().0, 0);
    // Back in the first app (hidden, As time on): a new row-marker pair drops the hidden
    // markers, As time goes off.
    // (Undo / Redo raised the document's sonogram window: the WF window in front again.)
    r.a.raise.push(wave_window_id(id));
    r.frames(3);
    let rect = r.vmw(id).raster_rect();
    r.drag(
        rect.center() - egui::vec2(0.0, 60.0),
        rect.center() + egui::vec2(0.0, 60.0),
        PointerButton::Primary,
        Modifiers::SHIFT,
    );
    assert!(r.vmw(id).row_markers().is_some(), "new row markers");
    assert!(
        !r.vmw(id).as_time().0,
        "hidden markers dropped: As time off"
    );
    let new_rows = r.vmw(id).row_markers();
    // Nothing old comes back: a double-click hides the new rows, the next shows only them.
    r.double_click(c);
    assert_eq!(r.marks(id), hidden);
    r.double_click(c);
    assert_eq!(
        r.marks(id),
        (None, [None, None], new_rows),
        "only the new rows"
    );
    // Markers again, As time on, hide; a WF H drag drops the hidden V markers.
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(800, 1000);
    r.commit();
    r.vmw(id).set_as_time(true, dt);
    r.frames(2);
    r.double_click(c);
    assert_eq!(r.marks(id), hidden);
    assert!(r.vmw(id).as_time().0, "hidden: As time kept");
    r.wave(id).set_vmw_mode(false);
    r.frames(3);
    let pr = r.wave(id).plot_rect();
    let (p0, p1) = (
        Pos2::new(pr.left() + 0.5 * pr.width(), pr.top() + 0.2 * pr.height()),
        Pos2::new(pr.left() + 0.5 * pr.width(), pr.top() + 0.6 * pr.height()),
    );
    r.drag(p0, p1, PointerButton::Secondary, Modifiers::NONE);
    assert!(
        r.wave(id).h_markers().iter().all(Option::is_some),
        "new H pair"
    );
    r.wave(id).set_vmw_mode(true);
    r.frames(3);
    assert!(
        !r.vmw(id).as_time().0,
        "WF H drag dropped them: As time off"
    );
    // Hide in VMW (H and the rows), show in the WaveForm mode: the rows come back too.
    r.vmw(id).set_row_markers(Some((0.2, 0.3)));
    r.commit();
    r.double_click(c);
    assert_eq!(r.marks(id), hidden);
    r.wave(id).set_vmw_mode(false);
    r.frames(3);
    let pc = r.wave(id).plot_rect().center();
    r.double_click(pc);
    let shown_wf = r.marks(id);
    assert!(shown_wf.1.iter().all(Option::is_some), "H back");
    assert_eq!(shown_wf.2, Some((0.2, 0.3)), "rows back with the WF show");
    // Hidden again from VMW: the rows go with them and come back with them.
    r.wave(id).set_vmw_mode(true);
    r.frames(3);
    r.double_click(c);
    assert_eq!(r.marks(id), hidden);
    r.double_click(c);
    assert_eq!(r.marks(id), shown_wf);
    // Hidden in VMW (V, H and rows), a new V pair dragged in the WaveForm mode drops them
    // all: the next double-clicks hide and show only the new pair.
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(800, 1000);
    r.commit();
    r.double_click(c);
    assert_eq!(r.marks(id), hidden);
    r.wave(id).set_vmw_mode(false);
    r.frames(3);
    let pr = r.wave(id).plot_rect();
    let y = pr.top() + 0.5 * pr.height();
    r.drag(
        Pos2::new(pr.left() + 0.3 * pr.width(), y),
        Pos2::new(pr.left() + 0.6 * pr.width(), y),
        PointerButton::Primary,
        Modifiers::NONE,
    );
    let new_pair = r.marks(id);
    assert!(new_pair.0.is_some(), "a new V pair: {new_pair:?}");
    assert_eq!(new_pair.2, None, "the rows stay hidden");
    r.double_click(pc);
    assert_eq!(r.marks(id), hidden, "the new pair hidden");
    r.double_click(pc);
    assert_eq!(
        r.marks(id),
        new_pair,
        "only the new pair comes back, not the old rows"
    );
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    assert!(q.a.errors.is_empty(), "{:?}", q.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}
