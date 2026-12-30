//! V-15 tester suite, application workflow through `SaApp`: a WAV → VMW → TS typed (not a
//! whole number of samples) → the later ▼ dragged to the right edge (dT = TS, one Undo step)
//! → Undo / Redo (the fraction comes back with Redo) → Save / Open Session (the fraction and
//! TS kept, no Undo step made by the load) → CCF computed in that window (the fraction is
//! dropped; Undo / Redo across it do not bring the stale fraction back).

use super::*;
use crate::loader::LoadSource;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;
const TS: f64 = 0.026_345_678;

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

    fn drag(&mut self, p0: Pos2, p1: Pos2) {
        let btn = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        self.frame(vec![Event::PointerMoved(p0)]);
        self.frame(vec![btn(p0, true)]);
        for k in 1..=6 {
            self.frame(vec![Event::PointerMoved(p0 + (p1 - p0) * (k as f32 / 6.0))]);
        }
        self.frame(vec![btn(p1, false)]);
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
    }

    fn command(&mut self, c: Command) {
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, c);
        self.frames(3);
    }

    fn sel(&self, id: DocId) -> Selection {
        self.a.graph.get(id).unwrap().selection
    }

    fn dt(&mut self, id: DocId) -> Option<f64> {
        let sel = self.sel(id);
        self.wave(id).marker_dt(&sel)
    }
}

#[test]
fn v15t_workflow_snap_undo_redo_session_ccf() {
    let d = std::env::temp_dir().join(format!("sa-v15t-{}", std::process::id()));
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
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(3);
    r.a.handle_action(id, ViewAction::Vmw);
    r.settle_vmw(id);
    r.vmw(id).apply_kv("period", "26.345678");
    r.settle_vmw(id);
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(3);
    let depth = r.a.history.depth().0;
    let (rect, start) = {
        let v = r.vmw(id);
        (v.raster_rect(), v.start())
    };
    assert_eq!(start, 0.1, "row 0 at the first marker");
    let col = crate::vmw_view::marker_column(1000.0 / SR, start, TS) as f32;
    let band = rect.top() + 4.0;
    r.drag(
        pos2(rect.left() + col * rect.width(), band),
        pos2(rect.right() - 2.0, band),
    );
    assert_eq!(r.sel(id).time, Some((800, 1011)), "on samples");
    let dt = r.dt(id).expect("dT");
    assert!((dt - TS).abs() < 1e-9, "dT {dt} vs TS {TS}");
    assert_eq!(r.a.history.depth().0, depth + 1, "one Undo step");
    // Undo: the pair before, without the fraction; Redo: dT = TS again.
    r.command(Command::Undo);
    assert_eq!(r.sel(id).time, Some((800, 1000)));
    assert_eq!(r.dt(id), Some(200.0 / SR), "Undo: no fraction");
    r.command(Command::Redo);
    assert_eq!(r.sel(id).time, Some((800, 1011)));
    let dt_redo = r.dt(id).unwrap();
    assert!((dt_redo - TS).abs() < 1e-9, "Redo: dT {dt_redo}");
    // Save Session → Open Session.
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
    q.time += 2.0 * crate::history::COALESCE_SECS;
    q.frames(4);
    assert_eq!(q.sel(id2).time, Some((800, 1011)));
    let dt2 = q.dt(id2).expect("dT after the restore");
    assert!((dt2 - TS).abs() < 1e-9, "restored dT {dt2}");
    assert!((q.vmw(id2).period() - TS).abs() < 1e-15);
    assert_eq!(q.a.history.depth().0, 0, "the load made no Undo step");
    // CCF of the markers' fragment in the first app: the fraction is dropped.
    r.a.handle_action(id, ViewAction::Ccf);
    r.pump("ccf", |a| {
        a.views
            .get(&id)
            .and_then(|v| v.wave.as_ref())
            .is_some_and(|w| w.ccf.is_some())
    });
    r.frames(3);
    assert_eq!(r.sel(id).time, Some((800, 1011)));
    assert_eq!(r.dt(id), Some(211.0 / SR), "the CCF dropped the fraction");
    // Undo / Redo across the CCF: the stale fraction does not come back.
    r.command(Command::Undo);
    assert_eq!(r.sel(id).time, Some((800, 1000)));
    assert_eq!(r.dt(id), Some(200.0 / SR));
    r.command(Command::Redo);
    assert_eq!(r.sel(id).time, Some((800, 1011)));
    assert_eq!(r.dt(id), Some(211.0 / SR), "Redo after the CCF: on samples");
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}
