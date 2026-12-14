//! K-5 (GitHub #10 stage 2) through the whole app: Tools ▸ Classify runs the classifier on the
//! document's selection as a cancellable background job (`start_classify` → `run_classify`),
//! the report opens in a Classify result window, "Apply to document" writes Br / carrier /
//! n-Ary / shift into the document's parameters as one Undo step (absent values are not
//! written), and "Show as markers" sets the V / H markers to what was analysed.

use super::*;
use crate::loader::LoadSource;
use crate::results::{ParamsToApply, ResultAction, ResultKind};
use sa_analysis::classify::{GUESS_CAP, SignalClass};
use sa_core::{Param, ParamSource};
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

    /// Frames and job polls until `done` holds and no job runs.
    fn settle(&mut self, what: &str, done: impl Fn(&SaApp) -> bool) {
        let t0 = Instant::now();
        loop {
            self.frames(1);
            self.a.poll_jobs();
            if done(&self.a) && self.a.jobs.is_empty() {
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
        let t0 = Instant::now();
        while self.a.graph.len() != n + 1 || !self.a.jobs.is_empty() {
            self.a.poll_jobs();
            assert!(t0.elapsed() < Duration::from_secs(20), "open timed out");
            std::thread::sleep(Duration::from_millis(3));
        }
        *self.a.graph.ids().last().unwrap()
    }

    fn classify(&mut self, doc: DocId) -> Box<sa_analysis::classify::ClassifyResult> {
        let n = self.a.results.len();
        self.a.start_classify(doc);
        assert_eq!(self.a.jobs.len(), 1, "one background job");
        assert!(self.a.jobs[0].label.starts_with("Classify"));
        self.settle("classify", |a| a.results.len() > n);
        let w = self.a.results.last().unwrap();
        assert_eq!(w.title(), "Classify");
        assert_eq!(w.doc, doc);
        match &w.kind {
            ResultKind::Classify(r) => r.clone(),
            k => panic!("not a Classify window: {k:?}"),
        }
    }

    fn undo(&mut self) {
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, Command::Undo);
        self.frames(2);
    }

    fn redo(&mut self) {
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, Command::Redo);
        self.frames(2);
    }
}

/// QPSK RRC 0.35, 1200 Bd at 1800 Hz, 8000 Hz, 20 dB: 2 s of silence, 8 s of signal, 2 s of
/// silence (the automatic segment skips the silence).
fn qpsk_wav(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-k5-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let len = 64_000;
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1200.0,
        len,
        amp: 0.3,
        complex: false,
        seed: 55,
    });
    let x = sa_gen::add_awgn(&x, 20.0, 56);
    let x = x.as_real().unwrap();
    let mut v = vec![0.0f32; 16_000];
    v.extend_from_slice(x);
    v.extend(std::iter::repeat_n(0.0f32, 16_000));
    let path = d.join(name);
    sa_io::write_wav_file_meta(
        &path,
        &sa_core::Samples::Real(v.into()),
        SR,
        sa_io::WavSampleFormat::Float32,
        None,
    )
    .unwrap();
    path
}

/// Tools ▸ Classify without markers: one background job, the K-2 automatic segment and band,
/// the report in a Classify window (QPSK, Br, carrier, n-Ary; its Copy text is the CLI's).
#[test]
fn classify_without_markers_opens_the_report() {
    let mut r = Run::new();
    let doc = r.open(&qpsk_wav("auto.wav"));
    r.frames(1);
    let c = r.classify(doc);
    assert_eq!(c.class, SignalClass::Psk, "{}", c.report());
    assert_eq!(c.label, "QPSK", "{}", c.report());
    assert!(c.confidence > GUESS_CAP, "{}", c.report());
    assert!(c.selection.segment_auto && c.selection.band_auto);
    // The silence around the signal is not analysed.
    assert!(
        c.selection.time_s.0 >= 1.9 && c.selection.time_s.1 <= 10.1,
        "{:?}",
        c.selection
    );
    let br = c.params.br.unwrap();
    assert!((br - 1200.0).abs() < 0.5, "{br}");
    assert!((c.params.carrier.unwrap() - 1800.0).abs() < 1.0);
    assert_eq!(c.params.n_ary, Some(4));
    let w = r.a.results.last().unwrap();
    assert!(w.text().starts_with("Class: QPSK ("), "{}", w.text());
    assert!(w.text().contains("Ranked:"));
    assert!(w.warning().is_none(), "{:?}", w.warning());
    let rows = crate::results::classify_rows(&c);
    for k in ["Br", "Carrier", "n-Ary", "Bandwidth −3 dB", "In-band SNR"] {
        assert!(rows.iter().any(|(l, _)| *l == k), "{k}: {rows:?}");
    }
    // The window draws (with its collapsed sections) without trouble.
    r.frames(3);
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    // The document itself is not touched: no parameters written, no markers set.
    let n = r.a.graph.get(doc).unwrap();
    assert_eq!(n.params.baud_rate, None);
    assert_eq!(n.selection, Selection::default());
}

/// Explicit V × H markers win: the report says what was analysed, nothing automatic.
#[test]
fn classify_uses_the_markers() {
    let mut r = Run::new();
    let doc = r.open(&qpsk_wav("markers.wav"));
    r.a.graph.get_mut(doc).unwrap().selection = Selection::default()
        .with_time(24_000, 40_000)
        .with_freq(1000.0, 2600.0);
    r.frames(1);
    let c = r.classify(doc);
    assert!(!c.selection.segment_auto && !c.selection.band_auto);
    assert_eq!(c.selection.range, (24_000, 40_000));
    assert_eq!(c.selection.band, (1000.0, 2600.0));
    assert_eq!(c.class, SignalClass::Psk, "{}", c.report());
}

/// The job is cancellable: a cancelled run opens no window and reports no error.
#[test]
fn classify_is_cancellable() {
    let mut r = Run::new();
    let doc = r.open(&qpsk_wav("cancel.wav"));
    r.a.start_classify(doc);
    assert_eq!(r.a.jobs.len(), 1);
    r.a.jobs[0].handle.cancel();
    // `settle` returns only once the job list is empty (the cancelled job reported back).
    r.settle("cancel", |a| a.jobs.is_empty());
    assert!(r.a.jobs.is_empty());
    assert!(r.a.results.is_empty(), "no Classify window");
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
}

/// A fragment too short to classify is an error message, not a window.
#[test]
fn classify_error_is_reported() {
    let mut r = Run::new();
    let doc = r.open(&qpsk_wav("short.wav"));
    r.a.graph.get_mut(doc).unwrap().selection = Selection::default().with_time(20_000, 20_100);
    r.a.start_classify(doc);
    r.settle("short", |a| !a.errors.is_empty());
    assert!(r.a.results.is_empty());
    assert!(r.a.errors[0].starts_with("Classify:"), "{:?}", r.a.errors);
}

/// "Apply to document": Br (ADP), carrier, n-Ary written as one Undo step; the session's Br /
/// Sc follow; values absent from the result keep the document's (shift); Undo restores the
/// parameters exactly, Redo writes them again.
#[test]
fn apply_to_document_is_one_undo_step() {
    let mut r = Run::new();
    let doc = r.open(&qpsk_wav("apply.wav"));
    // The document has a shift of its own (the classifier measures none for a PSK).
    r.a.graph
        .get_mut(doc)
        .unwrap()
        .params
        .set_shift(Some(170.0), ParamSource::Manual);
    r.frames(1);
    let c = r.classify(doc);
    let before = r.a.graph.get(doc).unwrap().params;
    let depth = r.a.history.depth().0;
    let p = ParamsToApply::from_result(&c);
    assert_eq!(p.shift, None, "{p:?}");
    assert!(p.br.is_some_and(|(_, s)| s == ParamSource::Adp), "{p:?}");
    r.a.apply_result(ResultAction::ApplyParams(doc, p));
    r.frames(2);
    let after = r.a.graph.get(doc).unwrap().params;
    assert_eq!(after.baud_rate.map(|b| b.value), c.params.br);
    assert_eq!(after.baud_rate.map(|b| b.source), Some(ParamSource::Adp));
    assert_eq!(after.carrier.map(|b| b.value), c.params.carrier);
    assert_eq!(after.n_ary, Some(4));
    assert_eq!(after.shift, Some(Param::new(170.0, ParamSource::Manual)));
    assert_eq!(r.a.history.depth().0, depth + 1, "one Undo step");
    assert!(
        r.a.history
            .undo_label()
            .is_some_and(|l| l.starts_with("Classify parameters of")),
        "{:?}",
        r.a.history.undo_label()
    );
    assert!(r.a.shared.br_set && (r.a.shared.br - c.params.br.unwrap()).abs() < 1e-9);
    assert_eq!(r.a.shared.sc, c.params.carrier);
    r.undo();
    assert_eq!(r.a.graph.get(doc).unwrap().params, before);
    assert_eq!(r.a.history.depth(), (depth, 1));
    r.redo();
    assert_eq!(r.a.graph.get(doc).unwrap().params, after);
    // Applying the same values again changes nothing and adds no step.
    r.a.apply_result(ResultAction::ApplyParams(doc, p));
    assert_eq!(r.a.history.depth().0, depth + 1);
}

/// Undo of "Apply to document" restores only the fields Apply wrote, and only those nobody
/// wrote since: Apply → ADP's "Set as Br" → Undo keeps the new Br (with a note in the status
/// bar) and puts back the carrier and n-Ary; Redo again leaves the Br alone.
#[test]
fn undo_of_apply_keeps_a_br_set_since() {
    let mut r = Run::new();
    let doc = r.open(&qpsk_wav("apply_setbr.wav"));
    r.frames(1);
    let c = r.classify(doc);
    let before = r.a.graph.get(doc).unwrap().params;
    let p = ParamsToApply::from_result(&c);
    assert!(
        p.br.is_some() && p.carrier.is_some() && p.n_ary.is_some(),
        "{p:?}"
    );
    r.a.apply_result(ResultAction::ApplyParams(doc, p));
    r.frames(2);
    let applied = r.a.graph.get(doc).unwrap().params;
    // A later, non-undoable write: ADP's "Set as Br".
    r.a.apply_result(ResultAction::SetBr(doc, 1234.5, ParamSource::Adp));
    r.frames(2);
    let br_set = Some(Param::new(1234.5, ParamSource::Adp));
    assert_eq!(r.a.graph.get(doc).unwrap().params.baud_rate, br_set);
    r.undo();
    let now = r.a.graph.get(doc).unwrap().params;
    assert_eq!(now.baud_rate, br_set, "the Br written since stays");
    assert_eq!(now.carrier, before.carrier, "the carrier goes back");
    assert_eq!(now.n_ary, before.n_ary, "n-Ary goes back");
    assert_eq!(now.shift, before.shift);
    assert!(
        r.a.status_msg.as_deref().is_some_and(
            |m| m.starts_with("Undo Classify parameters") && m.contains("Br left as is")
        ),
        "{:?}",
        r.a.status_msg
    );
    r.redo();
    let now = r.a.graph.get(doc).unwrap().params;
    assert_eq!(now.baud_rate, br_set, "Redo leaves it too");
    assert_eq!(now.carrier, applied.carrier);
    assert_eq!(now.n_ary, applied.n_ary);
}

/// `ParamsToApply`: FSK tones give the shift (two tones: their spacing), absent values are
/// not written, an empty result disables the button.
#[test]
fn params_to_apply_from_the_report() {
    let mut r = Run::new();
    let doc = r.open(&qpsk_wav("p.wav"));
    let mut c = r.classify(doc);
    c.params = sa_analysis::classify::Parameters {
        br: Some(300.0),
        br_source: Some("ADP".into()),
        tones: vec![1700.0, 1870.0],
        tone_count: Some(2),
        shift_hz: Some(170.0),
        n_ary: Some(2),
        ..Default::default()
    };
    let p = ParamsToApply::from_result(&c);
    assert_eq!(p.shift, Some(170.0));
    assert_eq!(p.carrier, None);
    assert_eq!(p.describe(), "Br 300.000 Bd, n-Ary 2, shift 170.000 Hz");
    let mut doc_p = sa_core::SignalParams::default();
    doc_p.set_carrier(Some(1785.0), ParamSource::Manual);
    let out = p.applied(&doc_p);
    assert_eq!(out.carrier, doc_p.carrier, "absent carrier kept");
    assert_eq!(out.n_ary, Some(2));
    c.params = Default::default();
    assert!(ParamsToApply::from_result(&c).is_empty());
    // An MFSK grid gives its spacing; an OFDM its subcarrier spacing.
    c.params.spacing_hz = Some(31.25);
    c.params.tone_count = Some(8);
    c.params.shift_hz = Some(218.75);
    assert_eq!(ParamsToApply::from_result(&c).shift, Some(31.25));
}

/// A guess (≤ 0.45) or "unknown" asks before its parameters are written: "Apply to
/// document" parks them (nothing is sent to the app); a confident result sends them at once.
#[test]
fn a_guess_asks_before_apply() {
    let mut r = Run::new();
    let doc = r.open(&qpsk_wav("guess.wav"));
    let c = r.classify(doc);
    assert!(c.confidence > GUESS_CAP, "{}", c.report());
    let apply = ParamsToApply::from_result(&c);
    assert!(!apply.is_empty());
    // Confident: straight to the app.
    let mut w =
        crate::results::ResultWin::new(9, doc, "x".into(), SR, ResultKind::Classify(c.clone()));
    assert_eq!(w.warning(), None);
    let mut out = Vec::new();
    w.apply_to_document(apply, &mut out);
    assert_eq!(out, vec![ResultAction::ApplyParams(doc, apply)]);
    assert_eq!(w.pending(), None);
    // A guess: parked until "Set anyway".
    let mut g = c;
    g.confidence = 0.4;
    let mut w = crate::results::ResultWin::new(9, doc, "x".into(), SR, ResultKind::Classify(g));
    assert!(
        w.warning().is_some_and(|m| m.starts_with("A guess (0.40)")),
        "{:?}",
        w.warning()
    );
    let mut out = Vec::new();
    w.apply_to_document(apply, &mut out);
    assert!(out.is_empty(), "{out:?}");
    assert_eq!(w.pending(), Some(&ResultAction::ApplyParams(doc, apply)));
}

/// "Show as markers": the document's V / H markers become the segment and band analysed (an
/// Undo step).
#[test]
fn show_as_markers_sets_the_selection() {
    let mut r = Run::new();
    let doc = r.open(&qpsk_wav("show.wav"));
    r.frames(2);
    let c = r.classify(doc);
    r.frames(2);
    let depth = r.a.history.depth().0;
    r.a.apply_result(ResultAction::SetMarkers(
        doc,
        c.selection.range,
        c.selection.band,
    ));
    r.frames(2);
    let sel = r.a.graph.get(doc).unwrap().selection;
    assert_eq!(sel.time, Some(c.selection.range));
    assert_eq!(sel.freq, Some(c.selection.band));
    assert_eq!(r.a.history.depth().0, depth + 1, "an Undo step");
    r.undo();
    assert_eq!(r.a.graph.get(doc).unwrap().selection, Selection::default());
}
