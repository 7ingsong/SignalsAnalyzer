//! U-23 (GitHub issue #15): Peak snapping in the ACF / CCF windows with a refined lag that VMW
//! takes; U-24 (GitHub issues #17, #18): the WaveForm RRC filter as a document operation
//! (`▶RRC`), the back icon (the old `<==`), Undo / Redo and sessions.

use super::*;
use crate::loader::LoadSource;
use crate::wave_view::WfFilter;
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;
/// 106.667 ms at 8 kHz in samples (not a whole number).
const P: f64 = 0.106_667 * SR;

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

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.time += 0.03;
            let ctx = self.a.ctx.clone();
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1400.0, 900.0),
                )),
                time: Some(self.time),
                ..Default::default()
            };
            let mut f = eframe::Frame::_new_kittest();
            let out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
            out.drop_without_applying_deltas();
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

    fn undo(&mut self) {
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, Command::Undo);
        self.frames(2);
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u23-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(d: &Path, name: &str, x: &sa_core::Samples) -> PathBuf {
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

/// A frame-periodic signal (period [`P`] samples), 5 s.
fn periodic() -> sa_core::Samples {
    let f0 = SR / P;
    let tones: Vec<(f64, f64, f64)> = (1..=40)
        .map(|h| {
            let h = f64::from(h);
            (
                h * f0,
                0.02 / h.sqrt(),
                (h * 2.399).rem_euclid(std::f64::consts::TAU),
            )
        })
        .collect();
    sa_gen::multitone(SR, 40_000, &tones)
}

/// An RRC-shaped BPSK at 400 Bd in noise.
fn bpsk() -> sa_core::Samples {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Bpsk,
        pulse: sa_gen::Pulse::rrc(0.5),
        sample_rate: SR,
        carrier: 0.0,
        baud: 400.0,
        len: 24_000,
        amp: 0.3,
        complex: false,
        seed: 23,
    };
    sa_gen::add_awgn(&sa_gen::shaped(&p), 3.0, 24)
}

/// CCF in the WF window, Peak, then VMW from the same window: TS is the refined period
/// (106.667 ms), not the whole-sample 106.625 ms; the refinement survives a session.
#[test]
fn ccf_peak_then_vmw_takes_the_refined_period() {
    let d = tmp("ccf");
    let mut r = Run::new();
    let id = r.open(&write(&d, "p.wav", &periodic()));
    r.frames(3);
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(8000, 8400);
    r.a.handle_action(id, ViewAction::Ccf);
    r.pump("ccf", |a| {
        a.views
            .get(&id)
            .and_then(|v| v.wave.as_ref())
            .is_some_and(|w| w.ccf.is_some())
    });
    r.frames(4);
    // Markers a few samples off the fragment's peak and off the next frame's; the whole
    // signal in view (the CCF opened zoomed to the fragment: ±12 px would be ±5 samples).
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(8004, 8860);
    r.wave(id).show_all();
    r.frames(3);
    {
        let node = r.a.graph.get_mut(id).unwrap();
        let w = r.a.views.get_mut(&id).unwrap().wave.as_mut().unwrap();
        assert!(w.snap_markers(&mut node.selection, &node.signal, None));
    }
    r.frames(2);
    assert_eq!(
        r.a.graph.get(id).unwrap().selection.time,
        Some((8000, 8853))
    );
    let sel = r.a.graph.get(id).unwrap().selection;
    let dt = r.wave(id).marker_dt(&sel).unwrap();
    assert!((dt * SR - P).abs() < 0.02, "refined {} vs {P}", dt * SR);
    // VMW (the sonogram's VMW action and the WF's `- VMW -` open the same mode).
    r.a.handle_action(id, ViewAction::Vmw);
    r.frames(2);
    let t = r.wave(id).vmw_mut().unwrap().period();
    assert!((t - dt).abs() < 1e-12, "TS {t} vs {dt}");
    assert!((t * 1000.0 - 106.667).abs() < 0.001, "TS {} ms", t * 1000.0);
    // Session round trip: the refinement is kept with the markers.
    let snap = r.a.session_snapshot();
    let choices = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    let mut s = Run::new();
    s.a.restore_session(snap, choices);
    s.pump("restore", |a| {
        a.graph.len() == 1 && a.views.values().all(|v| v.wave.is_some())
    });
    s.frames(4);
    let id2 = *s.a.graph.ids().last().unwrap();
    let sel2 = s.a.graph.get(id2).unwrap().selection;
    assert_eq!(sel2.time, Some((8000, 8853)));
    assert!((s.wave(id2).marker_dt(&sel2).unwrap() - dt).abs() < 1e-15);
    let _ = std::fs::remove_dir_all(&d);
}

/// ACF window (lag mode) made by the ACF operation: Peak snaps the marker off lag 0 to the
/// period with a refined lag.
#[test]
fn acf_window_peak() {
    let d = tmp("acf");
    let mut r = Run::new();
    let id = r.open(&write(&d, "p.wav", &periodic()));
    r.frames(2);
    let n = r.a.graph.len();
    r.a.start_op(id, Operation::new(OpKind::Acf), OpenAs::Lag);
    r.pump("acf", |a| a.graph.len() == n + 1);
    r.frames(4);
    let acf = *r.a.graph.ids().last().unwrap();
    r.a.graph.get_mut(acf).unwrap().selection = Selection::default().with_time(0, 857);
    r.frames(2);
    {
        let node = r.a.graph.get_mut(acf).unwrap();
        let w = r.a.views.get_mut(&acf).unwrap().wave.as_mut().unwrap();
        assert!(w.snap_markers(&mut node.selection, &node.signal, None));
    }
    let sel = r.a.graph.get(acf).unwrap().selection;
    assert_eq!(sel.time, Some((0, 853)));
    let lag = r.wave(acf).marker_dt(&sel).unwrap() * SR;
    assert!((lag - P).abs() < 0.01, "{lag} vs {P}");
    let _ = std::fs::remove_dir_all(&d);
}

/// ▶RRC from the WF window: a new WF document `rrc` (Br, α recorded), part of the WF chain
/// (the back icon raises the source), Undo / Redo, and a session replays it with the WF
/// window's filter switch, Br and α.
#[test]
fn rrc_op_back_undo_redo_and_session() {
    let d = tmp("rrc");
    let mut r = Run::new();
    let id = r.open(&write(&d, "b.wav", &bpsk()));
    r.frames(2);
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(3);
    let op = {
        let w = r.wave(id);
        w.set_filter(WfFilter::Rrc);
        assert_eq!(w.run_label(), "▶RRC");
        let mut op = w.filter_op();
        op.params.br = Some(400.0);
        op
    };
    assert_eq!(op.kind, OpKind::Rrc);
    assert_eq!(op.params.rrc, Some(0.5));
    let n = r.a.graph.len();
    r.a.handle_action(id, ViewAction::OpWave(op));
    r.pump("rrc", |a| a.graph.len() == n + 1);
    r.frames(3);
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let res = *r.a.graph.ids().last().unwrap();
    {
        let node = r.a.graph.get(res).unwrap();
        assert_eq!(node.parent, Some(id));
        assert_eq!(node.op.name, "rrc");
        assert_eq!(node.op.params["br"], 400.0);
        assert_eq!(node.op.params["rrc"], 0.5);
        assert_eq!(
            node.signal.info.len,
            r.a.graph.get(id).unwrap().signal.info.len
        );
        assert!(node.title.contains("RRC 400 Bd α 0.5"), "{}", node.title);
    }
    assert!(r.a.views[&res].wave.is_some(), "opens as WF");
    // The back icon of the result raises the source.
    assert_eq!(wf_back_target(&r.a.graph, &r.a.wf_made, res), Some(id));
    r.a.wave_back(res);
    assert_eq!(r.a.focus, Some(id));
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    // On the source itself: nothing before it.
    r.a.wave_back(id);
    assert!(
        r.a.errors.last().is_some_and(|e| e.starts_with("Back:")),
        "{:?}",
        r.a.errors
    );
    r.a.errors.clear();
    // Session with the RRC node and the source's WF switch / α.
    r.wave(id).set_filter(WfFilter::Rrc);
    let snap = r.a.session_snapshot();
    let choices: Vec<_> = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    // Undo / Redo.
    r.undo();
    r.pump("undo", |a| !a.history.busy());
    assert!(!r.a.graph.contains(res), "Undo removes the result");
    assert!(r.a.redo());
    r.pump("redo", |a| a.graph.contains(res) && !a.history.busy());
    assert_eq!(r.a.graph.get(res).unwrap().op.name, "rrc");
    r.frames(2);
    let mut s = Run::new();
    s.a.restore_session(snap, choices);
    s.pump("restore", |a| a.graph.len() == 2);
    s.frames(4);
    assert!(s.a.errors.is_empty(), "{:?}", s.a.errors);
    let ids = s.a.graph.ids();
    let (src, out) = (ids[0], ids[1]);
    assert_eq!(s.a.graph.get(out).unwrap().op.name, "rrc");
    assert_eq!(s.a.graph.get(out).unwrap().op.params["br"], 400.0);
    let w = s.wave(src);
    assert_eq!(w.filter(), WfFilter::Rrc, "filter switch restored");
    assert_eq!(w.run_label(), "▶RRC");
    let _ = std::fs::remove_dir_all(&d);
}
