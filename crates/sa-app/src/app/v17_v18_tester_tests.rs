//! V-17 / V-18 tester suite, application workflow through `SaApp` (VMW inside the WF window):
//! a WAV → VMW → TS typed (not a whole number of samples) → More panel open (`more=1`, the
//! raster below it) → the later ▼ to the right edge (a sub-sample refinement, V-15) → the
//! earlier ▼ moved by hand → the pair dragged right by its middle stops (the later ▼ is on
//! the right edge) → the pair moved left by its middle (V-18): both samples by the same
//! amount, dT and the later marker's fraction kept, one Undo step → Undo / Redo → back to
//! WaveForm and to VMW (the panel's More state kept) → Save / Open Session (More not saved).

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

    fn span(&mut self, id: DocId) -> (f64, f64) {
        let sel = self.sel(id);
        self.wave(id)
            .marker_span(&sel)
            .unwrap_or_else(|| panic!("markers: {sel:?}"))
    }

    /// The window in front.
    fn top(&self) -> Option<egui::Id> {
        self.a.mdi.top(&self.a.ctx)
    }

    fn rect(&mut self, id: DocId) -> egui::Rect {
        self.vmw(id).raster_rect()
    }
}

#[test]
fn v17_v18t_wf_docked_workflow() {
    let d = std::env::temp_dir().join(format!("sa-v1718t-{}", std::process::id()));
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
    let closed = r.rect(id);
    // V-17 inside the WF window: the panel takes its own row above the raster.
    r.vmw(id).apply_kv("more", "1");
    r.settle_vmw(id);
    let rect = r.rect(id);
    assert!(rect.top() > closed.top(), "the raster below the panel");
    assert_eq!(rect.width(), closed.width(), "same width");
    assert_eq!(r.vmw(id).start(), 0.1, "row 0 at the first marker");
    let band = rect.top() + 4.0;
    let w = f64::from(rect.width());
    let x_of = |c: f64| rect.left() + (c * w) as f32;
    // The later ▼ to the right edge: 800 + TS = 1010.77 samples (V-15).
    let cb = crate::vmw_view::marker_column(1000.0 / SR, 0.1, TS);
    r.drag(pos2(x_of(cb), band), pos2(rect.right() - 2.0, band));
    assert_eq!(r.sel(id).time, Some((800, 1011)));
    // The earlier ▼ by hand, ~0.06 line right: on its sample.
    r.drag(pos2(rect.left() + 1.0, band), pos2(x_of(0.06), band));
    let (a0, b0) = r.span(id);
    assert_eq!(a0.fract(), 0.0, "the earlier on its sample: {a0}");
    assert!(a0 > 805.0 && a0 < 820.0, "moved by hand: {a0}");
    let fb = b0 - b0.floor();
    assert!(
        (b0 - (800.0 + TS * SR)).abs() < 1e-6,
        "the later refined: {b0}"
    );
    let s0 = r.sel(id).time.unwrap();
    // The later ▼ on the right edge: dragged right by its middle, the pair stays (V-15 stop).
    let depth0 = r.a.history.depth().0;
    let cm = crate::vmw_view::marker_column((a0 + b0) / 2.0 / SR, 0.1, TS);
    r.drag(pos2(x_of(cm), band), pos2(x_of(cm + 0.1), band));
    assert_eq!(r.sel(id).time, Some(s0), "stopped on the right edge");
    assert_eq!(r.span(id), (a0, b0), "refinement kept at the stop");
    assert_eq!(r.a.history.depth().0, depth0, "no Undo step for no change");
    // V-18: the pair by its middle, −0.04 line (≈ −8.4 samples; the later ▼ is on the right
    // edge, so the pair cannot move right).
    let depth = r.a.history.depth().0;
    r.drag(pos2(x_of(cm), band), pos2(x_of(cm - 0.04), band));
    let s1 = r.sel(id).time.unwrap();
    let k = s1.0 as i64 - s0.0 as i64;
    assert_eq!(s1.1 as i64 - s0.1 as i64, k, "both by the same samples");
    assert!(
        (k as f64 + 0.04 * TS * SR).abs() <= 1.0,
        "moved {k} samples"
    );
    let (a1, b1) = r.span(id);
    assert_eq!(b1 - a1, b0 - a0, "dT kept");
    assert!(
        (b1 - b1.floor() - fb).abs() < 1e-9,
        "the refinement kept: {b1}"
    );
    assert_eq!(r.a.history.depth().0, depth + 1, "one Undo step");
    // Undo / Redo.
    r.command(Command::Undo);
    assert_eq!(r.sel(id).time, Some(s0), "Undo: the pair before");
    r.command(Command::Redo);
    assert_eq!(r.sel(id).time, Some(s1), "Redo: the pair moved");
    let (a2, b2) = r.span(id);
    assert!(((b2 - a2) - (b0 - a0)).abs() < 1e-9, "Redo: dT {}", b2 - a2);
    r.settle_vmw(id);
    assert_eq!(r.rect(id), rect, "the panel open after Undo / Redo");
    // Undo / Redo made in the WF window keep it in front (#36 fix in `apply_state`).
    assert_eq!(r.top(), Some(wave_window_id(id)), "the WF window in front");
    // Far left: the earlier ▼ stops on the left edge, exactly the row start (800), the later
    // one moved by the same amount (its fraction kept), one more Undo step.
    let depth = r.a.history.depth().0;
    let cm = crate::vmw_view::marker_column((a2 + b2) / 2.0 / SR, 0.1, TS);
    r.drag(pos2(x_of(cm), band), pos2(x_of(cm - 0.3), band));
    let (a3, b3) = r.span(id);
    assert_eq!(a3, 800.0, "on the left edge");
    assert_eq!(b3 - a3, b0 - a0, "dT kept");
    assert!(
        (b3 - b3.floor() - fb).abs() < 1e-9,
        "the refinement kept: {b3}"
    );
    assert_eq!(r.a.history.depth().0, depth + 1, "one Undo step");
    r.command(Command::Undo);
    assert_eq!(r.sel(id).time, Some(s1), "Undo: back to the moved pair");
    // WaveForm and back: the panel keeps its More state.
    r.wave(id).set_vmw_mode(false);
    r.frames(3);
    r.wave(id).set_vmw_mode(true);
    r.settle_vmw(id);
    assert_eq!(r.rect(id).top(), rect.top(), "open after WaveForm → VMW");
    // Save / Open Session: More is not saved; the raster at the closed place.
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
    assert_eq!(q.sel(id2).time, Some(s1));
    assert_eq!(q.rect(id2).top(), closed.top(), "restored with More closed");
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// A WAV (a square wave) open with VMW (TS 26.345678 ms) on the markers 800..900.
fn open_vmw(d: &std::path::Path) -> (Run, DocId) {
    let _ = std::fs::remove_dir_all(d);
    std::fs::create_dir_all(d).unwrap();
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
    r.a.start_load(path, LoadSource::Wav(ChannelSelection::LEFT));
    r.pump("open", |a| a.graph.len() == 1);
    let id = r.a.graph.ids()[0];
    r.frames(2);
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(800, 900);
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(3);
    r.a.handle_action(id, ViewAction::Vmw);
    r.settle_vmw(id);
    r.vmw(id).apply_kv("period", "26.345678");
    r.settle_vmw(id);
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(3);
    (r, id)
}

/// #36 regression (tester): Undo of a pair move made in the VMW raster kept the document's
/// sonogram in front of the WF window, so the next press in the raster went to the sonogram
/// (markers 16000..16000). The WF window stays in front; the same move works again.
#[test]
fn v18t_undo_keeps_the_wf_window_in_front() {
    let d = std::env::temp_dir().join(format!("sa-v1718r-{}", std::process::id()));
    let (mut r, id) = open_vmw(&d);
    let depth = r.a.history.depth().0;
    let rect = r.rect(id);
    let band = rect.top() + 4.0;
    let ts = r.vmw(id).period();
    let c = |t: f64| {
        rect.left() + (crate::vmw_view::marker_column(t, 0.1, ts) * f64::from(rect.width())) as f32
    };
    let m = c(850.0 / SR);
    r.drag(pos2(m, band), pos2(m + 40.0, band));
    let s1 = r.sel(id).time.unwrap();
    assert_eq!(s1.1 - s1.0, 100, "a pair move: {s1:?}");
    assert_eq!(r.a.history.depth().0, depth + 1);
    assert_eq!(r.top(), Some(wave_window_id(id)));
    r.command(Command::Undo);
    assert_eq!(r.sel(id).time, Some((800, 900)));
    assert_eq!(r.top(), Some(wave_window_id(id)), "the WF window in front");
    r.drag(pos2(m, band), pos2(m + 40.0, band));
    assert_eq!(
        r.sel(id).time,
        Some(s1),
        "the same pair move again after Undo"
    );
    r.command(Command::Undo);
    r.command(Command::Redo);
    assert_eq!(r.sel(id).time, Some(s1), "Redo");
    assert_eq!(
        r.top(),
        Some(wave_window_id(id)),
        "Redo: the WF window in front"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// #36 fix, the opposite case: Undo pressed while the document's sonogram is in front (the WF
/// window open behind it) keeps the sonogram in front.
#[test]
fn v18t_undo_from_the_sonogram_keeps_it_in_front() {
    let d = std::env::temp_dir().join(format!("sa-v1718s-{}", std::process::id()));
    let (mut r, id) = open_vmw(&d);
    r.a.raise.push(doc_window_id(id));
    r.frames(4);
    assert_eq!(r.top(), Some(doc_window_id(id)), "the sonogram in front");
    // A marker step made while the sonogram is in front.
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(1200, 1500);
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(3);
    r.command(Command::Undo);
    assert_eq!(r.sel(id).time, Some((800, 900)), "undone");
    assert_eq!(
        r.top(),
        Some(doc_window_id(id)),
        "the sonogram still in front"
    );
    assert!(
        r.a.views.get(&id).is_some_and(|v| v.wave.is_some()),
        "the WF window still open"
    );
    let _ = std::fs::remove_dir_all(&d);
}
