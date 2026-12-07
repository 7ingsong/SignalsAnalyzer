//! Tester's workflow / edge-case tests of GitHub issue #6 (U-2, U-3, U-4, U-5, U-6, U-10), the
//! WinF order and the MDI stacking (one raise per frame, the focus target wins), on the whole
//! application in a headless egui context with synthetic pointer events.

use super::*;
use crate::loader::LoadSource;
use crate::sonogram_view::SonoState;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2};
use sa_analysis::{OpKind, Operation};
use sa_dsp::WindowKind;
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);

/// A headless app with its own clock (double-clicks need time).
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

    /// One full frame of the app (no GPU); returns egui's output.
    fn frame_out(&mut self, events: Vec<Event>) -> egui::FullOutput {
        self.time += 0.03;
        let ctx = self.a.ctx.clone();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, SCREEN)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f))
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.frame_out(events).drop_without_applying_deltas();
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
        self.frames(2);
    }

    fn double_click(&mut self, p: Pos2) {
        // Far from earlier clicks (no triple click).
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for _ in 0..2 {
            self.button(p, true);
            self.button(p, false);
        }
        self.frames(3);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
    }

    /// Left-drag from `p0` to `p1` in steps, then a pause (one undo step per drag).
    fn drag(&mut self, p0: Pos2, p1: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p0)]);
        self.button(p0, true);
        for k in 1..=10 {
            let p = p0 + (p1 - p0) * (k as f32 / 10.0);
            self.frame(vec![Event::PointerMoved(p)]);
        }
        self.button(p1, false);
        self.frames(3);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
    }

    /// A wheel step with `modifiers` held during it and the smooth-scroll frames after it.
    fn wheel(&mut self, p: Pos2, delta: egui::Vec2, modifiers: Modifiers) {
        self.frame(vec![Event::ModifiersChanged(modifiers)]);
        self.wheel_raw(p, delta, modifiers);
        self.frames(30);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
    }

    fn wheel_raw(&mut self, p: Pos2, delta: egui::Vec2, modifiers: Modifiers) {
        self.frame(vec![
            Event::PointerMoved(p),
            Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta,
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers,
            },
        ]);
    }

    /// Run the job loop until `done` (60 s limit).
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

    fn open_src(&mut self, path: &Path, src: LoadSource) -> DocId {
        let n = self.a.graph.len();
        self.a.start_load(path.to_path_buf(), src);
        self.pump("open", |a| a.graph.len() == n + 1);
        *self.a.graph.ids().last().unwrap()
    }

    fn open(&mut self, path: &Path) -> DocId {
        self.open_src(path, LoadSource::Wav(ChannelSelection::LEFT))
    }

    fn run_op(&mut self, parent: DocId, op: Operation) -> DocId {
        let n = self.a.graph.len();
        self.a.start_op(parent, op, OpenAs::Sonogram);
        self.pump("op", |a| a.graph.len() == n + 1);
        *self.a.graph.ids().last().unwrap()
    }

    fn sel(&self, id: DocId) -> Selection {
        self.a.graph.get(id).unwrap().selection
    }

    fn set_sel(&mut self, id: DocId, s: Selection) {
        self.a.graph.get_mut(id).unwrap().selection = s;
    }

    fn range(&self, id: DocId) -> [f64; 4] {
        self.a.views[&id].sono.session_state().range.unwrap()
    }

    fn set_range(&mut self, id: DocId, range: [f64; 4]) {
        self.a
            .views
            .get_mut(&id)
            .unwrap()
            .sono
            .restore_session(&SonoState {
                range: Some(range),
                ..Default::default()
            });
        self.frames(2);
    }

    fn plot(&self, id: DocId) -> egui::Rect {
        self.a.views[&id].sono.last_plot()
    }

    fn duration(&self, id: DocId) -> f64 {
        self.a.graph.get(id).unwrap().signal.info.duration_secs()
    }

    /// The visible inner windows, bottom → top.
    fn stack(&self) -> Vec<Id> {
        let shown: Vec<Id> = self.a.mdi.windows().iter().map(|w| w.id).collect();
        self.a.ctx.memory(|m| {
            let areas = m.areas();
            m.layer_ids()
                .filter(|l| {
                    l.order == egui::Order::Middle
                        && areas.is_visible(l)
                        && areas.parent_layer(*l).is_none()
                        && shown.contains(&l.id)
                })
                .map(|l| l.id)
                .collect()
        })
    }

    fn top(&self) -> Option<Id> {
        let ctx = self.a.ctx.clone();
        self.a.mdi.top(&ctx)
    }

    fn undo(&mut self) {
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, Command::Undo);
        self.frames(2);
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u10x-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A QPSK recording from sa-gen: `sr` Hz, `len` samples (real) or an I/Q one (stereo WAV).
fn wav_sig(d: &Path, name: &str, seed: u64, len: usize, sr: f64, complex: bool) -> PathBuf {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: if complex { -0.15 * sr } else { 0.225 * sr },
        baud: 0.15 * sr,
        len,
        amp: 0.3,
        complex,
        seed,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 30.0, seed + 1);
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, &x, sr, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

fn wav(d: &Path, name: &str, seed: u64, len: usize) -> PathBuf {
    wav_sig(d, name, seed, len, 8000.0, false)
}

fn near(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn win_id(kind: &str, w: u64) -> Id {
    Id::unique((kind, w))
}

// ===================================================================== stacking

/// The windows a document can open, and how to find the new window's id.
#[derive(Debug, Clone, Copy)]
enum Module {
    Spectrum,
    PhasePlane,
    Wave,
    Harmonics,
    Aof,
    Fsk,
    Ofdm,
}

const MODULES: [Module; 7] = [
    Module::Spectrum,
    Module::PhasePlane,
    Module::Wave,
    Module::Harmonics,
    Module::Aof,
    Module::Fsk,
    Module::Ofdm,
];

impl Module {
    fn action(self) -> ViewAction {
        match self {
            Module::Spectrum => ViewAction::Spectrum,
            Module::PhasePlane => ViewAction::PhasePlane,
            Module::Wave => ViewAction::OpenWave,
            Module::Harmonics => ViewAction::Harmonics,
            Module::Aof => ViewAction::Aof,
            Module::Fsk => ViewAction::FskDemod {
                levels: 2,
                markers: None,
            },
            Module::Ofdm => ViewAction::Ofdm,
        }
    }

    /// The id of the newest window of this kind (of document `doc`).
    fn window(self, a: &SaApp, doc: DocId) -> Option<Id> {
        Some(match self {
            Module::Spectrum => win_id("spectrum", a.spectra.last()?.id),
            Module::PhasePlane => win_id("phaseplane", a.phaseplanes.last()?.id),
            Module::Wave => wave_window_id(doc),
            Module::Harmonics => win_id("harmonics", a.harmonics.last()?.id),
            Module::Aof => win_id("aof", a.aofs.last()?.id),
            Module::Fsk => win_id("fsk", a.fsks.last()?.id),
            Module::Ofdm => win_id("ofdm", a.ofdms.last()?.id),
        })
    }
}

/// Two documents; B on top. Every module opened from A — in the same frame as A gets the
/// focus (a click on A's toolbar: the developer's warning case), and in a frame of its own —
/// ends on top of A, and A ends above B.
#[test]
fn module_window_opens_on_top_of_its_document() {
    let d = tmp("stack");
    let pa = wav(&d, "a.wav", 11, 16_000);
    let pb = wav(&d, "b.wav", 12, 16_000);
    let mut failures = Vec::new();
    for same_frame_focus in [true, false] {
        for m in MODULES {
            let case = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut out = Vec::new();
                let mut r = Run::new();
                let a = r.open(&pa);
                let b = r.open(&pb);
                r.frames(4);
                assert_eq!(r.top(), Some(doc_window_id(b)));
                r.set_sel(
                    a,
                    Selection::default()
                        .with_time(2000, 10_000)
                        .with_freq(1000.0, 2600.0),
                );
                r.a.focus = Some(a);
                if !same_frame_focus {
                    r.frames(2);
                    assert_eq!(r.top(), Some(doc_window_id(a)));
                }
                r.a.handle_action(a, m.action());
                r.frames(6);
                let w = m.window(&r.a, a).expect("window created");
                let st = r.stack();
                let pos = |id: Id| st.iter().position(|x| *x == id);
                if r.top() != Some(w) {
                    out.push(format!(
                        "{m:?} (focus in the same frame: {same_frame_focus}): top {:?}, the \
                         window at {:?} of {}",
                        r.top(),
                        pos(w),
                        st.len()
                    ));
                }
                if pos(doc_window_id(a)) <= pos(doc_window_id(b)) {
                    out.push(format!(
                        "{m:?} ({same_frame_focus}): A not above B: {:?} {:?}",
                        pos(doc_window_id(a)),
                        pos(doc_window_id(b))
                    ));
                }
                out
            }));
            match case {
                Ok(v) => failures.extend(v),
                Err(e) => failures.push(format!(
                    "{m:?} ({same_frame_focus}): PANIC {}",
                    e.downcast_ref::<String>()
                        .cloned()
                        .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_default()
                )),
            }
        }
    }
    let _ = std::fs::remove_dir_all(&d);
    assert!(failures.is_empty(), "{failures:#?}");
}

/// An operation result opens on top, also when the user focuses another document in the
/// frame the result arrives; the result never ends hidden beneath its source.
#[test]
fn operation_result_opens_on_top() {
    let d = tmp("stackop");
    let mut r = Run::new();
    let a = r.open(&wav(&d, "a.wav", 13, 16_000));
    let b = r.open(&wav(&d, "b.wav", 14, 16_000));
    r.frames(4);
    r.set_sel(a, Selection::default().with_freq(1000.0, 2600.0));
    r.a.focus = Some(a);
    r.frames(2);
    let res = r.run_op(a, Operation::new(OpKind::Filter));
    r.frames(4);
    assert_eq!(r.top(), Some(doc_window_id(res)), "result on top");
    // A result arriving in the frame of a focus change: the explicit focus wins (the result
    // is still shown, above its source).
    r.a.focus = Some(b);
    r.frames(2);
    let n = r.a.graph.len();
    r.a.start_op(a, Operation::new(OpKind::Filter), OpenAs::Sonogram);
    r.pump("op", |a| a.graph.len() == n + 1);
    let res2 = *r.a.graph.ids().last().unwrap();
    r.frames(4);
    let st = r.stack();
    assert_eq!(
        r.top(),
        Some(doc_window_id(res2)),
        "second result on top: {st:?}"
    );
    assert!(st.contains(&doc_window_id(res)) && st.contains(&doc_window_id(b)));
    let _ = std::fs::remove_dir_all(&d);
}

/// WF re-shown on a document whose WF window already exists but lies behind another
/// document: the WF button of the (already focused) document brings the WaveForm to the
/// front.
#[test]
fn existing_wave_window_is_raised_by_wf_button() {
    let d = tmp("stackwf");
    let mut r = Run::new();
    let a = r.open(&wav(&d, "a.wav", 15, 16_000));
    let b = r.open(&wav(&d, "b.wav", 16, 16_000));
    r.frames(3);
    r.set_sel(a, Selection::default().with_time(1000, 9000));
    r.a.focus = Some(a);
    r.frames(2);
    r.a.handle_action(a, ViewAction::OpenWave);
    r.frames(4);
    assert_eq!(r.top(), Some(wave_window_id(a)));
    // B covers everything, then A is focused (a click on A).
    r.a.focus = Some(b);
    r.frames(3);
    r.a.focus = Some(a);
    r.frames(3);
    assert_eq!(r.top(), Some(doc_window_id(a)));
    // A's toolbar ▸ WF.
    r.a.handle_action(a, ViewAction::OpenWave);
    r.frames(4);
    assert_eq!(
        r.top(),
        Some(wave_window_id(a)),
        "the existing WF of A must come to the front: {:?}",
        r.stack()
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// WF `<==` (spec §4.2) on an LPF result made from A's WF window: the WaveForm of A (open,
/// behind) must come to the front — `wave_back` asks to raise it and focuses A in the same
/// call.
#[test]
fn wf_back_raises_the_source_waveform() {
    let d = tmp("stackback");
    let mut r = Run::new();
    let a = r.open(&wav(&d, "a.wav", 15, 16_000));
    r.frames(3);
    r.set_sel(a, Selection::default().with_time(1000, 9000));
    r.a.handle_action(a, ViewAction::OpenWave);
    r.frames(4);
    assert_eq!(r.top(), Some(wave_window_id(a)));
    let n = r.a.graph.len();
    let lpf = op(OpKind::Lowpass, |p| p.cutoff_hz = Some(1000.0));
    r.a.start_op(a, lpf, OpenAs::Wave);
    r.pump("lpf", |x| x.graph.len() == n + 1);
    let res = *r.a.graph.ids().last().unwrap();
    r.frames(4);
    assert_eq!(r.top(), Some(doc_window_id(res)), "the LPF result on top");
    r.a.wave_back(res);
    r.frames(4);
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    assert_eq!(
        r.top(),
        Some(wave_window_id(a)),
        "WF <== must raise the WaveForm of the source: {:?}",
        r.stack()
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Session restore with several windows: every window is shown again and the focused document
/// ends on top of its sibling documents.
#[test]
fn session_restore_stacking() {
    let d = tmp("stacksess");
    let mut r = Run::new();
    let a = r.open(&wav(&d, "a.wav", 17, 16_000));
    let b = r.open(&wav(&d, "b.wav", 18, 16_000));
    let c = r.open(&wav(&d, "c.wav", 19, 16_000));
    r.frames(3);
    r.set_sel(
        a,
        Selection::default()
            .with_time(1000, 9000)
            .with_freq(1000.0, 2600.0),
    );
    r.a.handle_action(a, ViewAction::Spectrum);
    r.a.handle_action(b, ViewAction::OpenWave);
    r.a.handle_action(a, ViewAction::Harmonics);
    r.frames(4);
    r.pump("modules", |a| a.spectra.iter().all(|s| !s.computing));
    r.a.focus = Some(b);
    r.frames(4);
    assert_eq!(r.a.active, Some(b));
    let before: Vec<String> = r.a.mdi.windows().iter().map(|w| w.title.clone()).collect();
    let file = d.join("s.sasession");
    r.a.save_session(file.clone());
    r.pump("save", |_| file.exists());
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);

    let mut s = Run::new();
    s.a.open_session(file.clone());
    s.pump("restore", |x| x.graph.len() == 3);
    s.frames(8);
    assert!(s.a.errors.is_empty(), "{:?}", s.a.errors);
    let after: Vec<String> = s.a.mdi.windows().iter().map(|w| w.title.clone()).collect();
    let st = s.stack();
    assert_eq!(
        st.len(),
        before.len(),
        "all windows back: {before:?} vs {after:?}"
    );
    let tb = r.a.graph.get(b).unwrap().title.clone();
    let nb =
        s.a.graph
            .iter()
            .find(|n| n.title == tb)
            .map(|n| n.id)
            .unwrap();
    assert_eq!(s.a.active, Some(nb), "the focused document is active again");
    let pos = |id: Id| st.iter().position(|x| *x == id).unwrap();
    for other in s.a.graph.ids().into_iter().filter(|i| *i != nb) {
        assert!(
            pos(doc_window_id(nb)) > pos(doc_window_id(other)),
            "focused document above {other}: {st:?}"
        );
    }
    let _ = (a, c);
    let _ = std::fs::remove_dir_all(&d);
}

/// Cascade (and Tile) then a click focus on another window: the clicked window ends on top
/// and stays there in the following frames (no late raise of the arrangement puts another
/// window over it).
#[test]
fn cascade_then_click_focus() {
    let d = tmp("stackcasc");
    for (cmd, settled) in [
        (Command::Cascade, true),
        (Command::TileHorizontally, true),
        (Command::Cascade, false),
        (Command::TileHorizontally, false),
    ] {
        let mut r = Run::new();
        // Unsettled: 10 windows, so that the arrangement's one-raise-per-frame is still going
        // on when the click comes.
        let n = if settled { 4 } else { 10 };
        let ids: Vec<DocId> = (0..n)
            .map(|k| r.open(&wav(&d, &format!("c{k}.wav"), 30 + k as u64, 8000)))
            .collect();
        r.frames(3);
        let ctx = r.a.ctx.clone();
        r.a.run_command(&ctx, cmd);
        // Click right away (the arrangement's raises may still be pending), or once the
        // arrangement has settled.
        r.frames(if settled { 24 } else { 3 });
        let target = ids[0];
        let rect = content(&r, doc_window_id(target)).expand2(egui::vec2(0.0, 0.0));
        let outer = egui::Rect::from_min_max(rect.min - egui::vec2(0.0, 28.0), rect.max);
        // A point of the target (title bar or content) at least 12 pt away from every other
        // window (egui's resize grab margins reach outside a window's frame).
        let others: Vec<egui::Rect> =
            r.a.mdi
                .windows()
                .iter()
                .filter(|w| w.id != doc_window_id(target))
                .map(|w| {
                    egui::Rect::from_min_max(w.content.min - egui::vec2(0.0, 28.0), w.content.max)
                        .expand(12.0)
                })
                .collect();
        let mut p = None;
        'search: for iy in 0..40 {
            for ix in 0..40 {
                let q = pos2(
                    outer.left() + 6.0 + (outer.width() - 12.0) * ix as f32 / 39.0,
                    outer.top() + 6.0 + (outer.height() - 12.0) * iy as f32 / 39.0,
                );
                if others.iter().all(|o| !o.contains(q)) {
                    p = Some(q);
                    break 'search;
                }
            }
        }
        let Some(p) = p else {
            eprintln!("{cmd:?}: no free point on the target");
            continue;
        };
        let hit = r.ctx_layer_at(p);
        eprintln!(
            "{cmd:?} settled {settled}: before the click {:?}, hit {hit:?}",
            r.stack()
        );
        r.click(p);
        r.frames(10);
        let st = r.stack();
        if hit == Some(doc_window_id(target)) {
            assert_eq!(
                st.last().copied(),
                Some(doc_window_id(target)),
                "{cmd:?} (settled {settled}): clicked window on top: {st:?}"
            );
        } else {
            eprintln!("{cmd:?}: click point {p:?} not on the target ({hit:?})");
        }
        assert_eq!(st.len(), n, "{cmd:?}: every window still shown");
    }
    let _ = std::fs::remove_dir_all(&d);
}

impl Run {
    fn ctx_layer_at(&self, p: Pos2) -> Option<Id> {
        self.a.ctx.layer_id_at(p).map(|l| l.id)
    }
}

// ===================================================================== U-5 (sonogram scales)

/// Sonogram helpers: screen x of sample `s`, y of frequency `f` in the current view.
fn x_of(r: &Run, id: DocId, s: f64) -> f32 {
    let plot = r.plot(id);
    let [t0, t1, ..] = r.range(id);
    let sr = r.a.graph.get(id).unwrap().signal.info.sample_rate;
    plot.left() + ((s / sr - t0) / (t1 - t0)) as f32 * plot.width()
}

fn y_of(r: &Run, id: DocId, f: f64) -> f32 {
    let plot = r.plot(id);
    let [_, _, lo, hi] = r.range(id);
    plot.top() + ((hi - f) / (hi - lo)) as f32 * plot.height()
}

/// U-5 on the time scale: a press just inside the pick distance of a marker moves only that
/// marker, one just outside makes a new pair; markers closer than the pick distance never
/// move together; a pair dragged to and past both ends keeps its width and stops at the
/// signal's ends; every drag is exactly one Undo step.
#[test]
fn time_scale_edges_close_markers_and_clamp() {
    let d = tmp("u5t");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 21, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    let pick = crate::markers::PICK_PX;
    let y = r.plot(id).bottom() + 9.0;
    let orig = Selection::default()
        .with_time(4000, 8000)
        .with_freq(500.0, 900.0);
    r.set_sel(id, orig);
    r.frames(2);
    let spp = 2.0 * 8000.0 / f64::from(r.plot(id).width()); // samples per point
    // Just inside the pick distance right of the end marker: only the end moves.
    let x = x_of(&r, id, 8000.0) + pick - 0.75;
    let s_end = |r: &Run, x: f32| {
        let plot = r.plot(id);
        let [t0, t1, ..] = r.range(id);
        (t0 + f64::from((x - plot.left()) / plot.width()) * (t1 - t0)) * 8000.0
    };
    let want = s_end(&r, x + 40.0);
    r.drag(pos2(x, y), pos2(x + 40.0, y));
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(s, 4000, "start untouched");
    assert!(
        near(e as f64, want, 1.0 * spp),
        "end follows the pointer: {e} vs {want:.0} (±{spp:.1} samples = 1 pt)"
    );
    let after1 = r.sel(id);
    // Just outside the pick distance (right of the end marker): a new pair from the press.
    let xe = x_of(&r, id, e as f64);
    let x = xe + pick + 2.0;
    r.drag(pos2(x, y), pos2(x + 30.0, y));
    let (s2, e2) = r.sel(id).time.unwrap();
    assert!(
        s2 > e,
        "a new pair right of the old end: {s2}..{e2} (old end {e})"
    );
    assert!(near((e2 - s2) as f64, 30.0 * spp, 2.0 * spp), "{s2}..{e2}");
    let after2 = r.sel(id);
    // Very close markers (about 1.5 points apart): a press between them takes one marker
    // (the nearer; at equal distance the first), never both.
    r.set_sel(id, Selection::default().with_time(6000, 6020));
    r.frames(2);
    let xm = (x_of(&r, id, 6000.0) + x_of(&r, id, 6020.0)) / 2.0;
    r.drag(pos2(xm, y), pos2(xm + 50.0, y));
    let (s3, e3) = r.sel(id).time.unwrap();
    assert!(
        s3 == 6000 || s3 == 6020 || e3 == 6000 || e3 == 6020,
        "one marker kept: {s3}..{e3}"
    );
    assert!(
        e3 - s3 > 200,
        "the other one followed the pointer: {s3}..{e3}"
    );
    // A pair dragged past the end and past the start: width kept, stopped at the ends.
    r.set_sel(id, Selection::default().with_time(4000, 8000));
    r.frames(2);
    let xm = x_of(&r, id, 6000.0);
    let plot = r.plot(id);
    r.drag(pos2(xm, y), pos2(plot.right() + 300.0, y));
    assert_eq!(r.sel(id).time, Some((12_000, 16_000)), "clamped at the end");
    let xm = x_of(&r, id, 14_000.0);
    r.drag(pos2(xm, y), pos2(plot.left() - 300.0, y));
    assert_eq!(r.sel(id).time, Some((0, 4000)), "clamped at the start");
    // Exactly to the end and back by a small amount: still the same width.
    let xm = x_of(&r, id, 2000.0);
    r.drag(pos2(xm, y), pos2(xm + 15.0, y));
    let (a, b) = r.sel(id).time.unwrap();
    assert_eq!(b - a, 4000, "width kept: {a}..{b}");
    // One Undo per drag: back through (0,4000), (12000,16000), (4000,8000) set directly…
    r.undo();
    assert_eq!(r.sel(id).time, Some((0, 4000)));
    r.undo();
    assert_eq!(r.sel(id).time, Some((12_000, 16_000)));
    let _ = (after1, after2);
    let _ = std::fs::remove_dir_all(&d);
}

/// U-5 on the frequency scale of an I/Q recording (negative frequencies): between the H
/// markers moves both (width kept), clamped to −SR/2 … +SR/2; on a marker moves it; one Undo
/// per drag.
#[test]
fn freq_scale_on_iq_negative_frequencies() {
    let d = tmp("u5iq");
    let mut r = Run::new();
    let id = r.open_src(
        &wav_sig(&d, "iq.wav", 22, 16_000, 8000.0, true),
        LoadSource::Wav(ChannelSelection::IQ),
    );
    r.frames(3);
    assert!(r.a.graph.get(id).unwrap().signal.info.kind == sa_core::SignalKind::Complex);
    r.set_range(id, [0.0, 2.0, -4000.0, 4000.0]);
    let [_, _, lo, hi] = r.range(id);
    assert!(lo <= -3999.0 && hi >= 3999.0, "I/Q band: {lo} {hi}");
    r.set_sel(
        id,
        Selection::default()
            .with_time(2000, 6000)
            .with_freq(-2000.0, -1000.0),
    );
    r.frames(2);
    let x = r.plot(id).left() - 20.0;
    let hz_per_pt = 8000.0 / f64::from(r.plot(id).height());
    // Between: up by 40 points → +40·hz_per_pt, width kept.
    let ym = y_of(&r, id, -1500.0);
    r.drag(pos2(x, ym), pos2(x, ym - 40.0));
    let (a, b) = r.sel(id).freq.unwrap();
    assert!(near(b - a, 1000.0, 1e-6), "width kept: {a} {b}");
    assert!(
        near(a, -2000.0 + 40.0 * hz_per_pt, 2.0 * hz_per_pt),
        "moved up: {a}"
    );
    assert_eq!(r.sel(id).time, Some((2000, 6000)), "V untouched");
    // Far down: clamped at −SR/2.
    let ym = y_of(&r, id, (a + b) / 2.0);
    r.drag(pos2(x, ym), pos2(x, r.plot(id).bottom() + 400.0));
    let (a, b) = r.sel(id).freq.unwrap();
    assert!(near(a, -4000.0, 1e-6) && near(b, -3000.0, 1e-6), "{a} {b}");
    // Far up across 0 Hz: clamped at +SR/2.
    let ym = y_of(&r, id, -3500.0);
    r.drag(pos2(x, ym), pos2(x, r.plot(id).top() - 400.0));
    let (a, b) = r.sel(id).freq.unwrap();
    assert!(near(a, 3000.0, 1e-6) && near(b, 4000.0, 1e-6), "{a} {b}");
    // On the lower marker: only it moves (down into negative frequencies).
    let yl = y_of(&r, id, 3000.0);
    r.drag(pos2(x, yl), pos2(x, y_of(&r, id, -500.0)));
    let (a, b) = r.sel(id).freq.unwrap();
    assert!(near(b, 4000.0, 1e-6), "upper kept: {b}");
    assert!(near(a, -500.0, 3.0 * hz_per_pt), "lower moved: {a}");
    // One Undo per drag.
    r.undo();
    let (a, b) = r.sel(id).freq.unwrap();
    assert!(
        near(a, 3000.0, 1e-6) && near(b, 4000.0, 1e-6),
        "undo 1: {a} {b}"
    );
    r.undo();
    let (a, b) = r.sel(id).freq.unwrap();
    assert!(
        near(a, -4000.0, 1e-6) && near(b, -3000.0, 1e-6),
        "undo 2: {a} {b}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

// ===================================================================== U-4

fn src_doc(r: &mut Run, d: &Path, len: usize) -> DocId {
    let id = r.open(&wav(d, "src.wav", 23, len));
    r.frames(3);
    id
}

fn op(kind: OpKind, f: impl FnOnce(&mut sa_analysis::OpParams)) -> Operation {
    let mut o = Operation::new(kind);
    f(&mut o.params);
    o
}

/// U-4 per operation class: the time span follows when the result has the source's duration
/// (resampled results too), the frequency zoom only for operations that keep the frequencies
/// and when it lies inside the result's band. An odd length (2.000125 s) checks the duration
/// tolerance of resampling.
#[test]
fn inherited_view_per_operation_class() {
    let d = tmp("u4ops");
    let mut r = Run::new();
    let src = src_doc(&mut r, &d, 16_001);
    let dur = r.duration(src);
    r.set_range(src, [0.4, 0.9, 1000.0, 2600.0]);
    r.set_sel(
        src,
        Selection::default()
            .with_time(1000, 9000)
            .with_freq(1200.0, 2400.0),
    );
    r.frames(1);
    // (name, op, time expected, freq expected)
    type Case = (&'static str, Operation, bool, Option<(f64, f64)>);
    let cases: Vec<Case> = vec![
        (
            "filter",
            Operation::new(OpKind::Filter),
            true,
            Some((1000.0, 2600.0)),
        ),
        (
            "remove band",
            Operation::new(OpKind::RemoveBand),
            true,
            Some((1000.0, 2600.0)),
        ),
        (
            "shift +300",
            op(OpKind::Shift, |p| p.hz = Some(300.0)),
            true,
            None,
        ),
        ("shift down", Operation::new(OpKind::ShiftDown), true, None),
        (
            "shift down inv",
            Operation::new(OpKind::ShiftDownInverted),
            true,
            None,
        ),
        ("invert", Operation::new(OpKind::Invert), true, None),
        (
            "resample up 16000",
            op(OpKind::Resample, |p| p.sr = Some(16_000.0)),
            true,
            Some((1000.0, 2600.0)),
        ),
        (
            "resample up 11025",
            op(OpKind::Resample, |p| p.sr = Some(11_025.0)),
            true,
            Some((1000.0, 2600.0)),
        ),
        (
            "resample down 3000",
            op(OpKind::Resample, |p| p.sr = Some(3000.0)),
            true,
            None,
        ),
        (
            "resample down 6000",
            op(OpKind::Resample, |p| p.sr = Some(6000.0)),
            true,
            Some((1000.0, 2600.0)),
        ),
        (
            "shift & resample to H",
            Operation::new(OpKind::ShiftResampleBand),
            true,
            None,
        ),
        (
            "copy V",
            Operation::new(OpKind::Copy),
            false,
            Some((1000.0, 2600.0)),
        ),
    ];
    let mut failures = Vec::new();
    for (name, o, time, freq) in cases {
        let res = r.run_op(src, o);
        r.frames(3);
        let rd = r.duration(res);
        let [t0, t1, f0, f1] = r.range(res);
        let full = r.a.views[&res].sono.session_state();
        let _ = full;
        let res_band = {
            let info = &r.a.graph.get(res).unwrap().signal.info;
            if info.kind == sa_core::SignalKind::Complex {
                (-info.sample_rate / 2.0, info.sample_rate / 2.0)
            } else {
                (0.0, info.sample_rate / 2.0)
            }
        };
        if time {
            if !(near(t0, 0.4, 1e-6) && near(t1, 0.9, 1e-6)) {
                failures.push(format!("{name}: time {t0}..{t1} (dur {rd} vs {dur})"));
            }
        } else if near(t0, 0.4, 1e-6) && near(t1, 0.9, 1e-6) {
            failures.push(format!("{name}: time span taken over for another duration"));
        }
        match freq {
            Some((a, b)) => {
                if !(near(f0, a, 1e-6) && near(f1, b, 1e-6)) {
                    failures.push(format!("{name}: band {f0}..{f1}, expected {a}..{b}"));
                }
            }
            None => {
                if !(near(f0, res_band.0, 1e-6) && near(f1, res_band.1, 1e-6)) {
                    failures.push(format!(
                        "{name}: band {f0}..{f1}, expected the full {res_band:?}"
                    ));
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&d);
    assert!(failures.is_empty(), "{failures:#?}");
}

/// U-4 edge cases: a source showing its whole record gives a result showing its whole record;
/// a source zoomed at the very end (into SA's black area past the end) gives the same span;
/// a WF result takes the source's span clamped to the record; the source's zoom changed after
/// the operation started is the one taken over at the result's arrival — and a Lag result
/// (ACF) takes nothing.
#[test]
fn inherited_view_edges() {
    let d = tmp("u4edge");
    let mut r = Run::new();
    let src = src_doc(&mut r, &d, 16_000);
    let dur = r.duration(src);
    r.set_sel(src, Selection::default().with_freq(1200.0, 2400.0));
    // Whole record.
    r.set_range(src, [0.0, dur, 0.0, 4000.0]);
    let res = r.run_op(src, Operation::new(OpKind::Filter));
    r.frames(3);
    let [t0, t1, f0, f1] = r.range(res);
    assert!(
        near(t0, 0.0, 1e-9) && near(t1, dur, 1e-9) && f0 == 0.0 && f1 == 4000.0,
        "whole record: {t0} {t1} {f0} {f1}"
    );
    // The very end, the view past the end (black area).
    r.set_range(src, [1.8, 2.3, 0.0, 4000.0]);
    let [s0, s1, ..] = r.range(src);
    assert!(s1 > dur, "the source may look past the end: {s0} {s1}");
    let res = r.run_op(src, Operation::new(OpKind::Filter));
    r.frames(3);
    let [t0, t1, ..] = r.range(res);
    assert!(
        near(t0, s0, 1e-9) && near(t1, s1, 1e-9),
        "end: {t0} {t1} vs {s0} {s1}"
    );
    // A WF result: the source's span clamped to the record.
    let n = r.a.graph.len();
    r.a.start_op(src, Operation::new(OpKind::Filter), OpenAs::Wave);
    r.pump("op wave", |a| a.graph.len() == n + 1);
    let wres = *r.a.graph.ids().last().unwrap();
    r.frames(3);
    let span = r.a.views[&wres].wave.as_ref().unwrap().time_span();
    let (a, b) = span.expect("WF result zoomed");
    assert!(
        near(a, s0, 1e-6) && b <= dur + 1e-9 && near(b, dur, 1e-3),
        "WF span {a}..{b} (source {s0}..{s1}, dur {dur})"
    );
    assert!(b > a, "{a} {b}");
    // ACF (Lag result): nothing taken over.
    r.set_range(src, [0.4, 0.9, 1000.0, 2600.0]);
    r.set_sel(src, Selection::default().with_time(1000, 5000));
    let n = r.a.graph.len();
    r.a.start_op(src, Operation::new(OpKind::Acf), OpenAs::Lag);
    r.pump("acf", |a| a.graph.len() == n + 1);
    let lag = *r.a.graph.ids().last().unwrap();
    r.frames(3);
    if let Some(w) = r.a.views[&lag].wave.as_ref() {
        if let Some((a, b)) = w.time_span() {
            assert!(
                !(near(a, 0.4, 1e-6) && near(b, 0.9, 1e-6)),
                "Lag result took the source's span"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

// ===================================================================== U-2

fn content(r: &Run, id: Id) -> egui::Rect {
    r.a.mdi
        .windows()
        .iter()
        .find(|w| w.id == id)
        .map(|w| w.content)
        .unwrap_or_else(|| panic!("window {id:?} not shown"))
}

fn raise(r: &mut Run, id: Id) {
    let ctx = r.a.ctx.clone();
    r.a.mdi.activate(&ctx, id);
    r.frames(4);
    assert_eq!(r.top(), Some(id), "raised");
}

/// U-2 isolation: two documents, a Spectrum and a Harmonics window of A and the WF of B. A
/// double-click in one window toggles that window's markers only; a restore after a new drag
/// brings back the new markers, never the forgotten ones.
#[test]
fn double_click_isolation_between_windows() {
    let d = tmp("u2iso");
    let mut r = Run::new();
    let a = r.open(&wav(&d, "a.wav", 24, 16_000));
    let b = r.open(&wav(&d, "b.wav", 25, 16_000));
    r.frames(3);
    let sa = Selection::default()
        .with_time(2000, 10_000)
        .with_freq(1000.0, 2600.0);
    let sb = Selection::default()
        .with_time(3000, 7000)
        .with_freq(500.0, 900.0);
    r.set_sel(a, sa);
    r.set_sel(b, sb);
    r.a.handle_action(a, ViewAction::Spectrum);
    r.a.handle_action(a, ViewAction::Harmonics);
    r.a.handle_action(b, ViewAction::OpenWave);
    r.frames(4);
    r.pump("windows", |x| {
        x.spectra.iter().all(|s| !s.computing)
            && x.harmonics.iter().all(|h| h.q.is_some() && !h.computing)
    });
    r.frames(6);
    r.a.spectra
        .last_mut()
        .unwrap()
        .set_markers(Some((1500.0, 2000.0)));
    let qs = Selection::default().with_freq(500.0, 700.0);
    r.a.harmonics.last_mut().unwrap().qsel = qs;
    r.frames(2);
    let sp_id = win_id("spectrum", r.a.spectra[0].id);
    let h_id = win_id("harmonics", r.a.harmonics[0].id);
    let wf_id = wave_window_id(b);
    let snap = |r: &Run| {
        (
            r.sel(a),
            r.sel(b),
            r.a.spectra[0].markers(),
            r.a.harmonics[0].qsel,
        )
    };
    let s0 = snap(&r);
    // Spectrum.
    raise(&mut r, sp_id);
    let p = r.a.spectra[0].last_plot().center();
    r.double_click(p);
    let s = snap(&r);
    assert_eq!(s.2, None, "Spectrum markers off");
    assert_eq!(
        (s.0, s.1, s.3),
        (s0.0, s0.1, s0.3),
        "others untouched (Spectrum)"
    );
    r.double_click(p);
    assert_eq!(snap(&r), s0, "Spectrum restored");
    // Harmonics.
    raise(&mut r, h_id);
    let p = content(&r, h_id).center();
    r.double_click(p);
    let s = snap(&r);
    assert_eq!(s.3, Selection::default(), "Harmonics markers off");
    assert_eq!(
        (s.0, s.1, s.2),
        (s0.0, s0.1, s0.2),
        "others untouched (Harmonics)"
    );
    r.double_click(p);
    assert_eq!(snap(&r), s0, "Harmonics restored");
    // WF of B: its V markers only (the document's H stays, A and the modules untouched).
    raise(&mut r, wf_id);
    let p = content(&r, wf_id).center();
    r.double_click(p);
    let s = snap(&r);
    assert_eq!(s.1.time, None, "WF: V off");
    assert_eq!(s.1.freq, sb.freq, "WF: H kept");
    assert_eq!((s.0, s.2, s.3), (s0.0, s0.2, s0.3), "others untouched (WF)");
    r.double_click(p);
    assert_eq!(snap(&r), s0, "WF restored");
    // A's sonogram: off, a new drag, off, on → the new markers, never the old ones.
    raise(&mut r, doc_window_id(a));
    let plot = r.plot(a);
    let p = plot.center();
    r.double_click(p);
    assert_eq!(r.sel(a), Selection::default());
    let (x0, y0) = (
        plot.left() + 0.1 * plot.width(),
        plot.top() + 0.2 * plot.height(),
    );
    r.drag(
        pos2(x0, y0),
        pos2(x0 + 0.15 * plot.width(), y0 + 0.2 * plot.height()),
    );
    let new = r.sel(a);
    assert!(new.time.is_some() && new != sa, "new markers: {new:?}");
    r.double_click(p);
    assert_eq!(r.sel(a), Selection::default());
    r.double_click(p);
    assert_eq!(r.sel(a), new, "the new markers come back, not the old ones");
    assert_eq!(r.sel(b), sb);
    // The same in the Spectrum: off, a new pair on the scale, off, on → the new pair.
    raise(&mut r, sp_id);
    let plot = r.a.spectra[0].last_plot();
    r.double_click(plot.center());
    assert_eq!(r.a.spectra[0].markers(), None);
    let y = plot.bottom() + 8.0;
    r.drag(
        pos2(plot.left() + 0.6 * plot.width(), y),
        pos2(plot.left() + 0.7 * plot.width(), y),
    );
    let newp = r.a.spectra[0].markers().expect("new pair");
    assert_ne!(Some(newp), s0.2);
    r.double_click(plot.center());
    assert_eq!(r.a.spectra[0].markers(), None);
    r.double_click(plot.center());
    assert_eq!(
        r.a.spectra[0].markers(),
        Some(newp),
        "new pair back, not the old"
    );
    let _ = std::fs::remove_dir_all(&d);
}

// ===================================================================== U-10 / U-3 (sonogram)

/// The sonogram: scrolling stays within SA's overscroll (a quarter of the view past the end,
/// black), zoom (pinch / ⌘-wheel) keeps the time under the pointer, Alt + wheel zooms the
/// frequency only, and Zoom: full reset (✕ / the command) gives the same view as a
/// double-click on either scale.
#[test]
fn sonogram_wheel_invariants_and_full_view() {
    let d = tmp("u10sono");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 26, 16_000));
    r.frames(3);
    let dur = r.duration(id);
    r.set_range(id, [0.8, 1.2, 0.0, 4000.0]);
    let plot = r.plot(id);
    let p = pos2(plot.left() + 0.3 * plot.width(), plot.center().y);
    // Zoom ×2 around the pointer.
    let [t0, t1, ..] = r.range(id);
    let at = t0 + 0.3 * (t1 - t0);
    r.frame(vec![Event::PointerMoved(p)]);
    r.frame(vec![Event::Zoom(2.0)]);
    r.frames(2);
    let [u0, u1, f0, f1] = r.range(id);
    assert!(near(u1 - u0, (t1 - t0) / 2.0, 1e-9), "zoomed ×2: {u0} {u1}");
    assert!(
        near(u0 + 0.3 * (u1 - u0), at, 1e-6),
        "time under the pointer kept: {} vs {at}",
        u0 + 0.3 * (u1 - u0)
    );
    assert_eq!((f0, f1), (0.0, 4000.0), "frequency untouched by the X zoom");
    // Alt + wheel: frequency only.
    r.wheel(p, egui::vec2(0.0, 120.0), Modifiers::ALT);
    r.frames(2);
    let [v0, v1, g0, g1] = r.range(id);
    assert!(
        near(v0, u0, 1e-12) && near(v1, u1, 1e-12),
        "Alt: time untouched"
    );
    assert!(g1 - g0 < 4000.0 - 1.0, "Alt: frequency zoomed: {g0} {g1}");
    // Scroll a long way right, then left: the span stays, the view never goes more than a
    // quarter of the view past an end.
    let span = v1 - v0;
    for dir in [-1.0f32, 1.0] {
        for _ in 0..80 {
            r.wheel_raw(p, egui::vec2(0.0, dir * 400.0), Modifiers::NONE);
        }
        r.frames(40);
        r.frames(10);
        let [w0, w1, ..] = r.range(id);
        assert!(near(w1 - w0, span, 1e-9), "span kept: {w0} {w1}");
        assert!(
            w0 >= -0.25 * span - 1e-9 && w1 <= dur + 0.25 * span + 1e-9,
            "{w0} {w1}"
        );
        if dir < 0.0 {
            assert!(w1 > dur, "the black area past the end is reachable: {w1}");
        }
    }
    // Full view: the command (the ✕ button's action), a double-click on the time scale and
    // on the frequency scale all give the same range.
    let ctx = r.a.ctx.clone();
    r.a.focus = Some(id);
    r.frames(2);
    r.a.run_command(&ctx, Command::ZoomReset);
    r.frames(2);
    let full_cmd = r.range(id);
    for q in [
        pos2(plot.center().x, plot.bottom() + 9.0),
        pos2(plot.left() - 20.0, plot.center().y),
    ] {
        r.set_range(id, [0.5, 0.7, 1000.0, 2000.0]);
        r.double_click(q);
        assert_eq!(
            r.range(id),
            full_cmd,
            "scale double-click at {q:?} = full reset"
        );
    }
    assert_eq!(full_cmd, [0.0, dur, 0.0, 4000.0]);
    let _ = std::fs::remove_dir_all(&d);
}

/// The WF window: scrolling never leaves [0, duration] (no black area), and pinch zooms
/// in.
#[test]
fn wave_window_pan_clamp() {
    let d = tmp("u10wf");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 27, 16_000));
    r.frames(3);
    let dur = r.duration(id);
    r.set_sel(id, Selection::default().with_time(7000, 9000));
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(6);
    let wid = wave_window_id(id);
    assert_eq!(r.top(), Some(wid));
    let c = content(&r, wid);
    let p = pos2(c.center().x, c.top() + 0.4 * c.height());
    let span0 = {
        let (a, b) = r.a.views[&id].wave.as_ref().unwrap().time_span().unwrap();
        b - a
    };
    for dir in [-1.0f32, 1.0] {
        for _ in 0..60 {
            r.wheel_raw(p, egui::vec2(0.0, dir * 400.0), Modifiers::NONE);
        }
        r.frames(40);
        r.frames(10);
        let (a, b) = r.a.views[&id].wave.as_ref().unwrap().time_span().unwrap();
        assert!(
            a >= -1e-9 && b <= dur + 1e-9,
            "WF inside the record: {a} {b}"
        );
        assert!(near(b - a, span0, span0 * 1e-6), "span kept: {a} {b}");
        assert!(
            near(a, 0.0, 1e-6) || near(b, dur, 1e-6),
            "at an end: {a} {b}"
        );
    }
    r.frame(vec![Event::PointerMoved(p)]);
    r.frame(vec![Event::Zoom(2.0)]);
    r.frames(2);
    let (a, b) = r.a.views[&id].wave.as_ref().unwrap().time_span().unwrap();
    assert!(b - a < 0.6 * span0, "pinch zoomed in: {a} {b}");
    let _ = std::fs::remove_dir_all(&d);
}

/// Spectrum (nav_plot): pinch keeps the frequency under the pointer; Alt + wheel leaves X
/// alone.
#[test]
fn spectrum_zoom_keeps_the_pointer_value() {
    let d = tmp("u10sp");
    let mut r = Run::new();
    let a = r.open(&wav(&d, "a.wav", 28, 16_000));
    r.frames(3);
    r.a.handle_action(a, ViewAction::Spectrum);
    r.frames(2);
    r.pump("spectrum", |x| {
        x.spectra
            .last()
            .is_some_and(|s| !s.computing && s.full_x().is_some())
    });
    r.frames(4);
    let plot = r.a.spectra[0].last_plot();
    let (lo, hi) = r.a.spectra[0].view_x();
    let p = pos2(plot.left() + 0.25 * plot.width(), plot.center().y);
    let at = lo + 0.25 * (hi - lo);
    r.frame(vec![Event::PointerMoved(p)]);
    r.frame(vec![Event::Zoom(2.0)]);
    r.frames(3);
    let (l2, h2) = r.a.spectra[0].view_x();
    assert!(
        near(h2 - l2, (hi - lo) / 2.0, (hi - lo) * 1e-3),
        "×2: {l2} {h2}"
    );
    assert!(
        near(l2 + 0.25 * (h2 - l2), at, (hi - lo) * 1e-3),
        "value under the pointer: {} vs {at}",
        l2 + 0.25 * (h2 - l2)
    );
    r.wheel(p, egui::vec2(0.0, 200.0), Modifiers::ALT);
    r.frames(3);
    let (l3, h3) = r.a.spectra[0].view_x();
    assert!(
        near(l3, l2, (hi - lo) * 1e-6) && near(h3, h2, (hi - lo) * 1e-6),
        "Alt: X kept"
    );
    let _ = std::fs::remove_dir_all(&d);
}

// ===================================================================== nav_plot (U-10/U-3)

/// Runs a bare egui_plot through `nav_plot` in a headless context: returns the X / Y bounds.
struct PlotHarness {
    ctx: egui::Context,
    time: f64,
    full_now: bool,
}

impl PlotHarness {
    fn new() -> PlotHarness {
        PlotHarness {
            ctx: egui::Context::default(),
            time: 0.0,
            full_now: false,
        }
    }

    fn frame(&mut self, events: Vec<Event>) -> ([f64; 2], [f64; 2], egui::Rect, egui::Rect) {
        self.time += 0.03;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                egui::vec2(800.0, 500.0),
            )),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let full_now = std::mem::take(&mut self.full_now);
        let mut out = ([0.0; 2], [0.0; 2], egui::Rect::NOTHING, egui::Rect::NOTHING);
        let o = self.ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                let spec = crate::plot_util::NavSpec {
                    id: Id::unique("nav_test"),
                    full_x: (0.0, 10.0),
                    min_span_x: 0.01,
                    full_y: Some((-1.0, 1.0)),
                    full_now,
                };
                let plot = egui_plot::Plot::new("nav_test_plot")
                    .include_x(0.0)
                    .include_x(10.0)
                    .include_y(-1.0)
                    .include_y(1.0);
                let nav = crate::plot_util::nav_plot(ui, plot, spec, |pu| {
                    pu.line(egui_plot::Line::new(
                        "s",
                        egui_plot::PlotPoints::from_explicit_callback(|x| x.sin(), 0.0..10.0, 200),
                    ));
                });
                let b = nav.plot.transform.bounds();
                out = (
                    [b.min()[0], b.max()[0]],
                    [b.min()[1], b.max()[1]],
                    nav.plot.response.rect,
                    nav.x_scale.rect,
                );
            });
        });
        o.drop_without_applying_deltas();
        out
    }

    fn frames(&mut self, n: usize) -> ([f64; 2], [f64; 2], egui::Rect, egui::Rect) {
        let mut o = self.frame(Vec::new());
        for _ in 1..n {
            o = self.frame(Vec::new());
        }
        o
    }

    fn double_click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for _ in 0..2 {
            for pressed in [true, false] {
                self.frame(vec![Event::PointerButton {
                    pos: p,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }]);
            }
        }
    }
}

/// nav_plot (Spectrum, AOF, FSK trace, OFDM review): the X view never leaves the signal under
/// any sequence of pans and zooms (pseudo-random), pinch keeps the X value under the pointer,
/// and the ✕ request (`full_now`) gives exactly the view of a double-click on the X or the Y
/// scale.
#[test]
fn nav_plot_invariants() {
    let mut h = PlotHarness::new();
    let (_, _, frame, _) = h.frames(3);
    assert!(frame.width() > 100.0, "{frame:?}");
    // Pseudo-random gestures.
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for k in 0..120 {
        let p = pos2(
            frame.left() + (rnd() as f32) * frame.width(),
            frame.top() + (rnd() as f32) * frame.height(),
        );
        let ev = match k % 3 {
            0 => Event::Zoom((0.3 + 3.0 * rnd()) as f32),
            _ => Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: egui::vec2(0.0, ((rnd() - 0.5) * 2000.0) as f32),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: Modifiers::NONE,
            },
        };
        h.frame(vec![Event::PointerMoved(p)]);
        let before = h.frame(Vec::new()).0;
        let anchor = f64::from((p.x - frame.left()) / frame.width());
        let is_zoom = matches!(ev, Event::Zoom(_));
        h.frame(vec![ev]);
        let (x, ..) = h.frames(40);
        assert!(
            x[0] >= -1e-9 && x[1] <= 10.0 + 1e-9 && x[1] - x[0] >= 0.01 - 1e-9,
            "step {k}: {x:?}"
        );
        // Zoom in, away from the clamps: the value under the pointer stays.
        if is_zoom {
            let at = before[0] + anchor * (before[1] - before[0]);
            let now = x[0] + anchor * (x[1] - x[0]);
            let clamped = x[0] <= 1e-9 || x[1] >= 10.0 - 1e-9 || x[1] - x[0] <= 0.01 + 1e-9;
            if !clamped {
                assert!(
                    (now - at).abs() < 1e-6 * 10.0,
                    "step {k}: under the pointer {at} → {now} ({before:?} → {x:?})"
                );
            }
        }
    }
    // Zoomed in somewhere; full view by the ✕ request.
    let (_, _, frame, xs) = h.frames(1);
    h.frame(vec![Event::PointerMoved(frame.center())]);
    h.frame(vec![Event::Zoom(3.0)]);
    h.frames(2);
    h.full_now = true;
    h.frame(Vec::new());
    let full_btn = h.frames(2);
    // Zoom again, then a double-click on the X scale; then on the Y scale.
    for q in [
        pos2(xs.center().x, xs.center().y),
        pos2(frame.left() - 10.0, frame.center().y),
    ] {
        h.frame(vec![Event::PointerMoved(frame.center())]);
        h.frame(vec![Event::Zoom(3.0)]);
        let z = h.frames(2);
        assert!(z.0[1] - z.0[0] < 5.0, "zoomed: {:?}", z.0);
        h.double_click(q);
        let full_dbl = h.frames(3);
        assert_eq!(full_dbl.0, full_btn.0, "X: scale double-click at {q:?} = ✕");
        assert_eq!(full_dbl.1, full_btn.1, "Y: scale double-click at {q:?} = ✕");
    }
    assert_eq!(full_btn.0, [0.0, 10.0]);
    assert_eq!(full_btn.1, [-1.0, 1.0]);
}

// ===================================================================== WinF

/// The accessibility nodes of one frame: (role, label, value, screen rect).
type Nodes = Vec<(egui::Role, Option<String>, Option<String>, egui::Rect)>;

fn ak_nodes(out: &egui::FullOutput) -> Nodes {
    let Some(u) = &out.platform_output.accesskit_update else {
        return Vec::new();
    };
    u.nodes
        .iter()
        .filter_map(|(_, n)| {
            let b = n.bounds()?;
            Some((
                n.role(),
                n.label().map(str::to_string),
                n.value().map(str::to_string),
                egui::Rect::from_min_max(
                    pos2(b.x0 as f32, b.y0 as f32),
                    pos2(b.x1 as f32, b.y1 as f32),
                ),
            ))
        })
        .collect()
}

impl Run {
    /// A frame with accessibility on; its nodes.
    fn nodes(&mut self, events: Vec<Event>) -> Nodes {
        self.a.ctx.enable_accesskit();
        let out = self.frame_out(events);
        let n = ak_nodes(&out);
        out.drop_without_applying_deltas();
        n
    }

    fn click_nodes(&mut self, p: Pos2) -> Nodes {
        self.time += 1.0;
        self.nodes(vec![Event::PointerMoved(p)]);
        self.nodes(vec![Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed: true,
            modifiers: Modifiers::NONE,
        }]);
        self.nodes(vec![Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed: false,
            modifiers: Modifiers::NONE,
        }]);
        self.nodes(Vec::new())
    }

    fn sono_window(&self, id: DocId) -> (WindowKind, f64) {
        let s = self.a.views[&id].sono.session_state().settings.unwrap();
        (s.window, s.beta)
    }
}

const WINF_SA_COUNT: usize = 6;

const WINF_NAMES: [&str; 10] = [
    "Kaiser 8",
    "Kaiser 6",
    "Kaiser 4",
    "Hamming",
    "Triangular",
    "None",
    "Hann",
    "Blackman",
    "Blackman-Harris",
    "Flat-top",
];

/// The WinF combo of a sonogram (the only combo showing a WinF name).
fn winf_combo(n: &Nodes) -> Option<(String, egui::Rect)> {
    n.iter()
        .find(|(role, _, v, _)| {
            *role == egui::Role::ComboBox
                && v.as_deref()
                    .is_some_and(|v| WINF_NAMES.contains(&v) || v.starts_with("Kaiser, b="))
        })
        .map(|(_, _, v, r)| (v.clone().unwrap(), *r))
}

/// WinF through the real combo: the entries in SA's order (SA's six, then ours), each one
/// sets the right window kind and β and shows its name; a session keeps Kaiser 6 (β = 6).
#[test]
fn winf_entries_through_the_combo_and_session() {
    let d = tmp("winf");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 29, 16_000));
    r.frames(3);
    let n = r.nodes(Vec::new());
    let (label0, combo) = winf_combo(&n).expect("WinF combo");
    let (w0, b0) = r.sono_window(id);
    assert_eq!(
        label0,
        if matches!(w0, WindowKind::Kaiser { .. }) && [8.0, 6.0, 4.0].contains(&b0) {
            format!("Kaiser {b0}")
        } else {
            label0.clone()
        },
        "initial label for {w0:?} β {b0}"
    );
    let expected = [
        (WindowKind::Kaiser { beta: 8.0 }, Some(8.0)),
        (WindowKind::Kaiser { beta: 6.0 }, Some(6.0)),
        (WindowKind::Kaiser { beta: 4.0 }, Some(4.0)),
        (WindowKind::Hamming, None),
        (WindowKind::Triangular, None),
        (WindowKind::Rectangular, None),
        (WindowKind::Hann, None),
        (WindowKind::Blackman, None),
        (WindowKind::BlackmanHarris, None),
        (WindowKind::FlatTop, None),
    ];
    let mut failures = Vec::new();
    for (k, name) in WINF_NAMES.iter().enumerate() {
        let mut opened = r.click_nodes(combo.center());
        // The popup is a scroll area (egui's combo height): scroll it to the end of the list
        // holding the entry.
        if let Some(first) = opened
            .iter()
            .find(|(role, l, _, _)| {
                *role != egui::Role::ComboBox && l.as_deref() == Some("Hamming")
            })
            .map(|x| x.3)
        {
            let dy = if k >= WINF_SA_COUNT { -2000.0 } else { 2000.0 };
            r.wheel_raw(first.center(), egui::vec2(0.0, dy), Modifiers::NONE);
            for _ in 0..30 {
                opened = r.nodes(Vec::new());
            }
        }
        // The popup's entries, top to bottom.
        let mut items: Vec<(String, egui::Rect)> = opened
            .iter()
            .filter(|(role, l, _, rect)| {
                *role != egui::Role::ComboBox
                    && l.as_deref().is_some_and(|l| WINF_NAMES.contains(&l))
                    && rect.top() > combo.top() - 400.0
            })
            .map(|(_, l, _, rect)| (l.clone().unwrap(), *rect))
            .collect();
        items.sort_by(|a, b| a.1.top().total_cmp(&b.1.top()));
        items.dedup_by(|a, b| a.0 == b.0);
        if k == 0 {
            let order: Vec<&str> = items.iter().map(|(l, _)| l.as_str()).collect();
            assert_eq!(order, WINF_NAMES.to_vec(), "WinF popup order");
            eprintln!(
                "WinF popup items (no scroll): {:?}",
                items
                    .iter()
                    .map(|(l, r)| (l.clone(), r.top(), r.bottom()))
                    .collect::<Vec<_>>()
            );
            // The separator after SA's six: a larger gap between "None" and "Hann".
            let gap = |i: usize| items[i + 1].1.top() - items[i].1.bottom();
            assert!(
                gap(5) > gap(4) + 2.0,
                "separator after None: {} vs {}",
                gap(5),
                gap(4)
            );
        }
        let Some((_, rect)) = items.iter().find(|(l, _)| l == name) else {
            failures.push(format!("{name}: not in the popup"));
            continue;
        };
        let after = r.click_nodes(rect.center());
        r.frames(1);
        let (w, beta) = r.sono_window(id);
        let (ew, eb) = expected[k];
        if !w.same_kind(ew) || eb.is_some_and(|b| beta != b) {
            failures.push(format!("{name}: window {w:?} β {beta}"));
        }
        let label = winf_combo(&after).map(|(l, _)| l);
        if label.as_deref() != Some(*name) {
            failures.push(format!("{name}: combo shows {label:?}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    // Kaiser 6 through a session.
    let mut opened = r.click_nodes(combo.center());
    if let Some(any) = opened
        .iter()
        .find(|(role, l, _, _)| *role != egui::Role::ComboBox && l.as_deref() == Some("Hann"))
        .map(|x| x.3)
    {
        r.wheel_raw(any.center(), egui::vec2(0.0, 2000.0), Modifiers::NONE);
        for _ in 0..30 {
            opened = r.nodes(Vec::new());
        }
    }
    let k6 = opened
        .iter()
        .find(|(role, l, _, _)| *role != egui::Role::ComboBox && l.as_deref() == Some("Kaiser 6"))
        .map(|(_, _, _, rect)| *rect)
        .expect("Kaiser 6 entry");
    r.click_nodes(k6.center());
    assert_eq!(r.sono_window(id).1, 6.0);
    let file = d.join("w.sasession");
    r.a.save_session(file.clone());
    r.pump("save", |_| file.exists());
    let mut s = Run::new();
    s.a.open_session(file);
    s.pump("restore", |x| x.graph.len() == 1);
    s.frames(3);
    let nid = s.a.graph.ids()[0];
    let (w, beta) = s.sono_window(nid);
    assert!(
        matches!(w, WindowKind::Kaiser { .. }) && beta == 6.0,
        "{w:?} {beta}"
    );
    let n = s.nodes(Vec::new());
    assert_eq!(winf_combo(&n).map(|x| x.0).as_deref(), Some("Kaiser 6"));
    let _ = std::fs::remove_dir_all(&d);
}

/// AOF from a document with V markers: the window opens and is drawn (no panic). The
/// module test above found a panic in `plot_util::clamp_range` (f64::clamp with min > max)
/// when the X view spans the whole range and the range does not start at 0.
#[test]
fn aof_window_opens_without_panic() {
    let d = tmp("aof");
    let mut r = Run::new();
    // The recording of the module test that panicked (seed 11).
    let a = r.open(&wav(&d, "a.wav", 11, 16_000));
    r.frames(3);
    r.set_sel(
        a,
        Selection::default()
            .with_time(2000, 10_000)
            .with_freq(1000.0, 2600.0),
    );
    r.a.handle_action(a, ViewAction::Aof);
    r.frames(6);
    // The AOF result comes from a background job: draw for up to 3 s of real time so
    // that the window is drawn with its result.
    for _ in 0..150 {
        r.a.poll_jobs();
        r.frames(1);
        std::thread::sleep(Duration::from_millis(20));
    }
    r.frames(6);
    assert_eq!(r.a.aofs.len(), 1);
    let _ = std::fs::remove_dir_all(&d);
}

/// `clamp_range` with a view equal to the full range: `b − (b − a)` can round below `a`,
/// which must not make `f64::clamp` panic (min > max). Every plot calls it each frame.
#[test]
fn clamp_range_full_span_rounding() {
    let mut hits = 0;
    for k in 1..20_000 {
        let a = 0.23104 + f64::from(k) * 1.37e-4;
        for span in [0.5, 1.0, 1.25, 3.3, 17.0] {
            let b = a + span;
            if b - (b - a) < a {
                hits += 1;
                let r = crate::plot_util::clamp_range((a, b), (a, b), 0.0);
                assert!(r.0 >= a - 1e-12 && r.1 <= b + 1e-12, "{r:?}");
                let w = crate::plot_util::Wheel::default();
                let r = crate::plot_util::nav_range((a, b), (a, b), 1e-3, &w, 0.5, 300.0);
                assert!(r.0.is_finite() && r.1.is_finite());
            }
        }
    }
    assert!(
        hits > 0,
        "no rounding case found (the check found nothing to test)"
    );
}

/// A module window opened in the frame its document is created and focused (screenshot mode
/// `--open`, the same path as tours opening windows on a fresh document): the module window
/// must end on top of the new document. Before this branch the Spectrum of
/// `signals-analyzer a.wav --open spectrum --screenshot x.png` was on top; on this branch the
/// screenshot shows only the sonogram.
#[test]
fn window_opened_with_a_new_document_is_on_top() {
    let d = tmp("startopen");
    let p = wav(&d, "a.wav", 41, 16_000);
    let mut failures = Vec::new();
    for (open, m) in [
        (StartupOpen::Spectrum, Module::Spectrum),
        (StartupOpen::Wave, Module::Wave),
        (StartupOpen::Harmonics, Module::Harmonics),
        (StartupOpen::PhasePlane, Module::PhasePlane),
        (StartupOpen::Fsk2, Module::Fsk),
    ] {
        let mut r = Run::new();
        r.a.startup_open = vec![open];
        r.a.startup_target_pending = true;
        let id = r.open(&p);
        r.frames(8);
        let Some(w) = m.window(&r.a, id) else {
            failures.push(format!("{m:?}: not created"));
            continue;
        };
        if r.top() != Some(w) {
            failures.push(format!("{m:?}: top {:?}, stack {:?}", r.top(), r.stack()));
        }
    }
    let _ = std::fs::remove_dir_all(&d);
    assert!(failures.is_empty(), "{failures:#?}");
}
