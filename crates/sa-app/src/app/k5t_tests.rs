//! Tester, K-5 (GitHub #10 stage 2) through the running app, by clicks where the window has
//! the button: the Classify window's "Apply to document", "Show as markers" and "Copy"
//! (the copied text is the `sa classify` report of the same signal and selection), a guess's
//! "Set anyway" / "Cancel", Apply → Undo → Redo around later writes by other tools ("Set as
//! Carrier") and around closing / reopening the document, Apply after the document is gone,
//! Session save / open after Apply, V-only / H-only markers, cancelling mid-job and closing
//! the document while the job runs, and the screenshot mode's `--measure classify`.

use super::*;
use crate::loader::LoadSource;
use crate::results::{ParamsToApply, ResultAction, ResultKind};
use egui::accesskit::TreeUpdate;
use egui::{Event, Modifiers, PointerButton, Pos2};
use sa_analysis::classify::{ClassifyResult, GUESS_CAP, SignalClass};
use sa_core::{Param, ParamSource};
use std::time::{Duration, Instant};

struct Run {
    a: SaApp,
    time: f64,
    tree: Option<TreeUpdate>,
    /// The last text put on the clipboard (Copy).
    copied: Option<String>,
}

impl Run {
    fn new() -> Run {
        Run::with(StartupOptions::default())
    }

    fn with(o: StartupOptions) -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, o),
            time: 0.0,
            tree: None,
            copied: None,
        }
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let ctx = self.a.ctx.clone();
        ctx.enable_accesskit();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                egui::vec2(1600.0, 1000.0),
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
        for c in &out.platform_output.commands {
            if let egui::OutputCommand::CopyText(s) = c {
                self.copied = Some(s.clone());
            }
        }
        out.drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn settle(&mut self, what: &str, done: impl Fn(&SaApp) -> bool) {
        let t0 = Instant::now();
        loop {
            self.frames(1);
            self.a.poll_jobs();
            if done(&self.a) && self.a.jobs.is_empty() {
                self.frames(2);
                return;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(120),
                "{what}: timed out; errors {:?}",
                self.a.errors
            );
            std::thread::sleep(Duration::from_millis(3));
        }
    }

    fn open(&mut self, path: &Path) -> DocId {
        let n = self.a.graph.len();
        self.a
            .start_load(path.to_path_buf(), LoadSource::Wav(ChannelSelection::LEFT));
        self.settle("open", |a| a.graph.len() == n + 1);
        *self.a.graph.ids().last().unwrap()
    }

    fn classify(&mut self, doc: DocId) -> Box<ClassifyResult> {
        let n = self.a.results.len();
        self.a.start_classify(doc);
        self.settle("classify", |a| a.results.len() > n);
        self.frames(3);
        match &self.a.results.last().unwrap().kind {
            ResultKind::Classify(r) => r.clone(),
            k => panic!("not a Classify window: {k:?}"),
        }
    }

    /// The node labelled `label`: its centre and whether it is enabled.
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

    /// Click the button `label` once its place is steady (windows grow over a few frames).
    fn click(&mut self, label: &str) {
        let mut last = None;
        let mut steady = 0;
        for _ in 0..60 {
            let now = self.find(label);
            if now.is_some() && now == last {
                steady += 1;
                if steady >= 3 {
                    break;
                }
            } else {
                steady = 0;
            }
            last = now;
        }
        let (p, enabled) = last.unwrap_or_else(|| panic!("no '{label}' button"));
        assert!(enabled, "'{label}' disabled");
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
        self.frame(vec![Event::PointerGone]);
        self.frames(2);
    }

    fn command(&mut self, c: Command) {
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, c);
        self.frames(2);
    }

    fn params(&self, doc: DocId) -> sa_core::SignalParams {
        self.a.graph.get(doc).unwrap().params
    }
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-k5t-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// `sa gen SPEC` written as a float WAV `name` in `d`.
fn gen_wav(d: &Path, name: &str, spec: &str) -> PathBuf {
    let a: Vec<&str> = spec.split_whitespace().collect();
    let s = sa_gen::GenSpec::parse_args(&a).unwrap();
    let g = sa_gen::generate(&s, &sa_gen::no_progress).unwrap();
    let path = d.join(name);
    sa_io::write_wav_file_meta(
        &path,
        &g.samples,
        g.sample_rate,
        sa_io::WavSampleFormat::Float32,
        None,
    )
    .unwrap();
    path
}

const QPSK: &str =
    "qpsk --pulse rrc --alpha 0.35 --sr 8000 --dur 6 --freq 1800 --baud 1200 --snr 20 --seed 3";
/// An MFSK-4 guess (K-4: C4FM at 5 samples per symbol).
const C4FM_GUESS: &str = "c4fm --sr 24000 --dur 6 --freq 6100 --snr 20 --seed 13";

/// The report without its timings line (the stage times differ from run to run).
fn no_timings(s: &str) -> String {
    s.lines()
        .filter(|l| !l.starts_with("Timings:"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The window's buttons by click: Copy gives the report (the same as the classifier's on the
/// same signal and selection, which `sa classify` prints); Show as markers sets V / H to
/// what was analysed (Undo puts them back); Apply writes Br / carrier / n-Ary as one Undo
/// step, Undo / Redo restore them.
#[test]
fn window_buttons_by_click() {
    let d = tmp("buttons");
    let mut r = Run::new();
    let doc = r.open(&gen_wav(&d, "q.wav", QPSK));
    let c = r.classify(doc);
    assert_eq!(c.label, "QPSK", "{}", c.report());
    assert!(c.confidence > GUESS_CAP);
    // Copy.
    r.click("Copy");
    let copied = r.copied.clone().expect("Copy put text on the clipboard");
    assert_eq!(copied, c.report());
    let n = r.a.graph.get(doc).unwrap();
    let lib = sa_analysis::classify::classify(
        &n.signal,
        &n.selection,
        &sa_analysis::classify::ClassifyParams::default(),
        &sa_dsp::no_progress,
    )
    .unwrap();
    assert_eq!(no_timings(&copied), no_timings(&lib.report()));
    // Show as markers, then Undo.
    let depth = r.a.history.depth().0;
    r.click("Show as markers");
    let sel = r.a.graph.get(doc).unwrap().selection;
    assert_eq!(sel.time, Some(c.selection.range));
    assert_eq!(sel.freq, Some(c.selection.band));
    r.command(Command::Undo);
    assert_eq!(
        r.a.graph.get(doc).unwrap().selection,
        Selection::default(),
        "Undo of Show as markers"
    );
    assert_eq!(r.a.history.depth().0, depth);
    // Apply.
    let before = r.params(doc);
    // Undo raised the (maximized) document window over the Classify window, which is now
    // entirely behind it (no point of it can be clicked): bring it to the front as Windows ▸
    // would.
    let (at, _) = r.find("Apply to document").unwrap();
    assert!(
        r.a.ctx
            .layer_id_at(at)
            .is_some_and(|l| l.id == egui::Id::unique(("doc", doc.0))),
        "the Classify window is behind the document after Undo: {:?}",
        r.a.ctx.layer_id_at(at)
    );
    let wid = egui::Id::unique(("result", r.a.results[0].id));
    r.a.raise.push(wid);
    r.frames(3);
    assert_eq!(r.a.ctx.layer_id_at(at).map(|l| l.id), Some(wid));
    r.click("Apply to document");
    let after = r.params(doc);
    assert_eq!(after.baud_rate.map(|p| p.value), c.params.br);
    assert_eq!(after.carrier.map(|p| p.value), c.params.carrier);
    assert_eq!(after.n_ary, Some(4));
    assert_eq!(r.a.history.depth().0, depth + 1);
    assert!(r.a.shared.br_set && (r.a.shared.br - c.params.br.unwrap()).abs() < 1e-9);
    assert_eq!(r.a.shared.sc, c.params.carrier);
    r.command(Command::Undo);
    assert_eq!(r.params(doc), before);
    r.command(Command::Redo);
    assert_eq!(r.params(doc), after);
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// A guess (C4FM at 24 kHz, an MFSK-4 guess ≤ 0.45): "Apply to document" asks first —
/// "Cancel" writes nothing, "Set anyway" writes the values (tone spacing as the shift) as one
/// Undo step.
#[test]
fn guess_apply_cancel_then_set_anyway() {
    let d = tmp("guess");
    let mut r = Run::new();
    let doc = r.open(&gen_wav(&d, "c.wav", C4FM_GUESS));
    let c = r.classify(doc);
    assert!(
        c.confidence <= GUESS_CAP && c.class != SignalClass::Unknown,
        "{}",
        c.report()
    );
    assert!(r.a.results.last().unwrap().warning().is_some());
    let before = r.params(doc);
    let depth = r.a.history.depth().0;
    r.click("Apply to document");
    assert_eq!(r.params(doc), before, "nothing written before the answer");
    assert!(r.find("Set anyway").is_some(), "asks");
    r.click("Cancel");
    assert!(r.find("Set anyway").is_none(), "the question is gone");
    assert_eq!(r.params(doc), before);
    assert_eq!(r.a.history.depth().0, depth);
    r.click("Apply to document");
    r.click("Set anyway");
    let p = r.params(doc);
    let want = ParamsToApply::from_result(&c);
    assert_eq!(p, want.applied(&before));
    assert_eq!(
        p.shift.map(|s| s.value),
        c.params.spacing_hz,
        "{}",
        c.report()
    );
    assert_eq!(r.a.history.depth().0, depth + 1);
    r.command(Command::Undo);
    assert_eq!(r.params(doc), before);
    let _ = std::fs::remove_dir_all(&d);
}

/// Apply → Undo → ADP-like "Set as Carrier" → Redo: the carrier written since stays, Br and
/// n-Ary are written again, the status bar names the carrier.
#[test]
fn redo_of_apply_keeps_a_carrier_set_since() {
    let d = tmp("redo-sc");
    let mut r = Run::new();
    let doc = r.open(&gen_wav(&d, "q.wav", QPSK));
    let c = r.classify(doc);
    let p = ParamsToApply::from_result(&c);
    r.a.apply_result(ResultAction::ApplyParams(doc, p));
    let applied = r.params(doc);
    r.command(Command::Undo);
    r.a.apply_result(ResultAction::SetCarrier(doc, 1777.0, ParamSource::Measured));
    r.frames(2);
    r.command(Command::Redo);
    let now = r.params(doc);
    assert_eq!(now.carrier, Some(Param::new(1777.0, ParamSource::Measured)));
    assert_eq!(now.baud_rate, applied.baud_rate);
    assert_eq!(now.n_ary, applied.n_ary);
    assert!(
        r.a.status_msg
            .as_deref()
            .is_some_and(|m| m.starts_with("Redo Classify parameters") && m.contains("carrier")),
        "{:?}",
        r.a.status_msg
    );
    // Undo again: the carrier still is not Apply's, so it stays; Br / n-Ary go back.
    r.command(Command::Undo);
    let now = r.params(doc);
    assert_eq!(now.carrier, Some(Param::new(1777.0, ParamSource::Measured)));
    assert_eq!(now.baud_rate, None);
    assert_eq!(now.n_ary, None);
    let _ = std::fs::remove_dir_all(&d);
}

/// Apply, then close the document (an Undo step): Undo reopens it with the applied values,
/// Undo again puts back the values before Apply; Redo / Redo write them and close it again.
/// Apply on a document that is gone is ignored (no step, no panic), and its window is gone.
#[test]
fn apply_undo_redo_across_closing_the_document() {
    let d = tmp("closed");
    let mut r = Run::new();
    let doc = r.open(&gen_wav(&d, "q.wav", QPSK));
    let c = r.classify(doc);
    let before = r.params(doc);
    let p = ParamsToApply::from_result(&c);
    r.a.apply_result(ResultAction::ApplyParams(doc, p));
    let applied = r.params(doc);
    assert_ne!(applied, before);
    r.frames(2);
    r.a.close_docs(&[doc], Some("close q.wav".into()));
    r.frames(2);
    assert!(!r.a.graph.contains(doc));
    assert!(
        r.a.results.iter().all(|w| w.doc != doc),
        "its Classify window closes with it"
    );
    // Apply for a document that is gone: nothing happens.
    let depth = r.a.history.depth();
    r.a.apply_result(ResultAction::ApplyParams(doc, p));
    r.a.apply_result(ResultAction::SetMarkers(doc, (0, 100), (1.0, 2.0)));
    assert_eq!(r.a.history.depth(), depth);
    // Undo the close: the document comes back with the applied values.
    r.command(Command::Undo);
    r.settle("reopen", |a| a.graph.contains(doc) && !a.history.busy());
    assert_eq!(r.params(doc), applied, "reopened with Apply's values");
    r.command(Command::Undo);
    assert_eq!(r.params(doc), before, "Undo of Apply after the reopen");
    r.command(Command::Redo);
    assert_eq!(r.params(doc), applied, "Redo of Apply");
    r.command(Command::Redo);
    r.settle("close again", |a| !a.history.busy());
    assert!(!r.a.graph.contains(doc), "Redo of the close");
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// Apply → Undo → the document closed without an Undo record (a branch closed by the
/// history) → Redo: the step no longer applies, is dropped, and says so.
#[test]
fn redo_of_apply_on_a_document_gone() {
    let d = tmp("gone");
    let mut r = Run::new();
    let doc = r.open(&gen_wav(&d, "q.wav", QPSK));
    let c = r.classify(doc);
    r.a.apply_result(ResultAction::ApplyParams(
        doc,
        ParamsToApply::from_result(&c),
    ));
    r.command(Command::Undo);
    assert_eq!(r.a.history.depth().1, 1);
    r.a.close_docs(&[doc], None);
    r.frames(2);
    r.command(Command::Redo);
    assert!(
        r.a.status_msg
            .as_deref()
            .is_some_and(|m| m.contains("no longer applies")),
        "{:?}",
        r.a.status_msg
    );
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// Session save after Apply and open in a new app: the document's Br (source ADP), carrier,
/// n-Ary are back, and the session's last measurement (Br / Sc).
#[test]
fn session_after_apply() {
    let d = tmp("session");
    let mut r = Run::new();
    let doc = r.open(&gen_wav(&d, "q.wav", QPSK));
    let c = r.classify(doc);
    r.a.apply_result(ResultAction::ApplyParams(
        doc,
        ParamsToApply::from_result(&c),
    ));
    r.frames(2);
    let applied = r.params(doc);
    assert_eq!(applied.baud_rate.map(|b| b.source), Some(ParamSource::Adp));
    let file = d.join("s.sasession");
    r.a.save_session(file.clone());
    r.settle("save", |_| file.exists());
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let mut s = Run::new();
    s.a.open_session(file);
    s.settle("restore", |x| x.graph.len() == 1);
    let id = s.a.graph.ids()[0];
    let back = s.params(id);
    // Within 1e-12 (serde_json without `float_roundtrip` may read a float 1 ULP off:
    // 1199.9995292064825 came back as …823).
    let near = |a: Option<Param>, b: Option<Param>| match (a, b) {
        (Some(a), Some(b)) => {
            a.source == b.source && (a.value - b.value).abs() <= 1e-12 * b.value.abs()
        }
        (a, b) => a == b,
    };
    assert!(
        near(back.baud_rate, applied.baud_rate),
        "{back:?} vs {applied:?}"
    );
    assert!(
        near(back.carrier, applied.carrier),
        "{back:?} vs {applied:?}"
    );
    assert_eq!(back.n_ary, applied.n_ary);
    assert_eq!(back.shift, applied.shift);
    assert!(s.a.shared.br_set && (s.a.shared.br - c.params.br.unwrap()).abs() < 1e-9);
    assert_eq!(s.a.shared.sc, c.params.carrier);
    assert!(s.a.errors.is_empty(), "{:?}", s.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// V markers only: the segment as given, the band automatic. H markers only: the band as
/// given, the segment automatic. Both: nothing automatic. The report says so.
#[test]
fn classify_with_v_only_and_h_only_markers() {
    let d = tmp("vh");
    let mut r = Run::new();
    let doc = r.open(&gen_wav(&d, "q.wav", QPSK));
    r.a.graph.get_mut(doc).unwrap().selection = Selection::default().with_time(8000, 32000);
    let c = r.classify(doc);
    assert!(
        !c.selection.segment_auto && c.selection.band_auto,
        "{:?}",
        c.selection
    );
    assert_eq!(c.selection.range, (8000, 32000));
    assert!(c.report().contains("1.000–4.000 s, band"), "{}", c.report());
    assert_eq!(c.label, "QPSK", "{}", c.report());
    r.a.graph.get_mut(doc).unwrap().selection = Selection::default().with_freq(900.0, 2700.0);
    let c = r.classify(doc);
    assert!(
        c.selection.segment_auto && !c.selection.band_auto,
        "{:?}",
        c.selection
    );
    assert_eq!(c.selection.band, (900.0, 2700.0));
    assert_eq!(c.label, "QPSK", "{}", c.report());
    // Two windows, one per run.
    assert_eq!(
        r.a.results
            .iter()
            .filter(|w| matches!(w.kind, ResultKind::Classify(_)))
            .count(),
        2
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Cancel after the job has started working, then classify again: no window from the
/// cancelled run, the second run opens one. Closing the document while the job runs opens
/// no window and reports no error.
#[test]
fn cancel_mid_job_and_close_while_running() {
    let d = tmp("cancel");
    let mut r = Run::new();
    let doc = r.open(&gen_wav(
        &d,
        "long.wav",
        "qpsk --pulse rrc --sr 48000 --dur 40 --freq 9000 --baud 2400 --snr 15 --seed 5",
    ));
    r.a.start_classify(doc);
    // Let it work a little.
    for _ in 0..5 {
        r.frames(1);
        r.a.poll_jobs();
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(r.a.jobs.len(), 1, "still running");
    r.a.jobs[0].handle.cancel();
    r.settle("cancelled", |a| a.jobs.is_empty());
    assert!(r.a.results.is_empty(), "no window from a cancelled run");
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    // Close the document while a run is going.
    r.a.start_classify(doc);
    r.frames(1);
    r.a.close_docs(&[doc], Some("close".into()));
    r.settle("closed", |a| a.jobs.is_empty());
    assert!(r.a.results.is_empty(), "no window for a closed document");
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// Screenshot mode `--measure classify`: the file opened from the command line is classified
/// and its Classify window opens.
#[test]
fn startup_measure_classify() {
    let d = tmp("startup");
    let p = gen_wav(&d, "q.wav", QPSK);
    let mut r = Run::with(StartupOptions {
        files: vec![p],
        measure: vec![StartupMeasure::Classify],
        ..Default::default()
    });
    r.settle("startup classify", |a| {
        a.results
            .iter()
            .any(|w| matches!(w.kind, ResultKind::Classify(_)))
    });
    let w = r.a.results.last().unwrap();
    assert!(w.text().starts_with("Class: QPSK ("), "{}", w.text());
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}
