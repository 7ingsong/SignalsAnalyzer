//! U-28 / U-29 / U-30 tester suite, whole app (`SaApp` workflows on generated WAVs).
//!
//! * U-30: the ACF's peak period against the hand-computed one (a 200-sample period at 8 kHz:
//!   25 ms, r = (N − 200) / N), the lag window's drawn `S = 1/dlag`; the ACF's sonogram does
//!   not take the source's time view, the phase detector's does (U-19); the phase detector's
//!   Hz levels (1300 / 1700 Hz) and its WF Info `Fu Fc Fl dF`; PD → LPF / Copy / Resample keep
//!   the Hz scale (HPF does not); ACF → Copy / Resample / Copy → LPF keep lag mode (through
//!   commands); Undo / Redo of ACF and PD sonograms with their WF open and markers set, and of
//!   an old-style `lag` body; sessions of both through JSON, and an old session without the
//!   `lag` flag; the FSK tour's "Its WaveForm" step with the WF closed; the screenshot ACF
//!   flag (success, refused, cancelled); AOF, CCF and the FSK dem's own phase detector
//!   unchanged.
//! * U-29: in the app, a CCF on a WF-made LPF document: the back icon first clears it, then
//!   raises the signal before the filter; the CCF is not in the session.
//! * U-28: a plain WF opened from its sonogram has H markers but its drawn Info shows none.

use super::*;
use crate::loader::LoadSource;
use egui::{Event, Modifiers, PointerButton, Pos2};
use serde_json::Value;
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

struct Run {
    a: SaApp,
    time: f64,
    texts: Vec<String>,
    rects: Vec<(String, egui::Rect)>,
}

fn texts_of(shapes: &[egui::epaint::ClippedShape]) -> Vec<(String, egui::Rect)> {
    fn walk(s: &egui::Shape, out: &mut Vec<(String, egui::Rect)>) {
        match s {
            egui::Shape::Text(t) => {
                out.push((t.galley.text().to_string(), t.visual_bounding_rect()));
            }
            egui::Shape::Vec(v) => v.iter().for_each(|s| walk(s, out)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    for c in shapes {
        walk(&c.shape, &mut out);
    }
    out
}

impl Run {
    fn new() -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, Default::default()),
            time: 0.0,
            texts: Vec::new(),
            rects: Vec::new(),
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
        self.rects = texts_of(&out.shapes);
        self.texts = self.rects.iter().map(|(s, _)| s.clone()).collect();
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
                t0.elapsed() < Duration::from_secs(90),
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

    fn focus(&mut self, id: DocId) {
        self.a.focus = Some(id);
        self.a.active = Some(id);
    }

    /// Sonogram command `c` on the focused document; waits for one new document.
    fn command_op(&mut self, c: Command, what: &str) -> DocId {
        let n = self.a.graph.len();
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, c);
        self.pump(what, |a| a.graph.len() == n + 1);
        self.frames(3);
        assert!(self.a.errors.is_empty(), "{what}: {:?}", self.a.errors);
        *self.a.graph.ids().last().unwrap()
    }

    /// `op` on `id` opened as `open_as`; waits for the new document.
    fn op(&mut self, id: DocId, op: Operation, open_as: OpenAs) -> DocId {
        let n = self.a.graph.len();
        self.a.start_op(id, op, open_as);
        self.pump("op", |a| a.graph.len() == n + 1 || !a.errors.is_empty());
        self.frames(3);
        assert!(self.a.errors.is_empty(), "{:?}", self.a.errors);
        *self.a.graph.ids().last().unwrap()
    }

    fn open_wave(&mut self, id: DocId) {
        self.a.handle_action(id, ViewAction::OpenWave);
        self.frames(2);
        self.settle(id);
    }

    fn gap(&mut self) {
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
    }

    fn all_text(&self) -> String {
        self.texts.join("\n")
    }

    /// The number after `key` in the drawn text (spaces dropped).
    fn value_after(&self, key: &str) -> Option<f64> {
        let all = self.all_text();
        let rest = all.split(key).nth(1)?;
        let num: String = rest
            .lines()
            .next()?
            .chars()
            .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | ' '))
            .filter(|c| *c != ' ')
            .collect();
        num.parse().ok()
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

    /// The back icon of the WF, left of its `■` (Stop): the point whose tooltip starts with
    /// `tip` (tour anchors exist only during a tour).
    fn find_back_icon(&mut self, tip: &str) -> Pos2 {
        // The search reads the tooltip: Help ▸ Show tooltips is off by default (U-36).
        crate::tooltips::set_show_tooltips(&self.a.ctx, true);
        self.frames(2);
        let stop = self
            .texts_with_rects()
            .into_iter()
            .find(|(s, _)| s == "■")
            .map(|(_, r)| r)
            .expect("the WF's ■");
        let y = stop.center().y;
        let mut x = stop.left() - 4.0;
        while x > stop.left() - 80.0 {
            self.frame(vec![Event::PointerMoved(Pos2::new(x, y))]);
            for _ in 0..30 {
                self.time += 0.05;
                self.frame(Vec::new());
            }
            if self.all_text().contains(tip) {
                return Pos2::new(x, y);
            }
            x -= 5.0;
        }
        panic!("no back icon with the tooltip {tip:?}");
    }

    fn texts_with_rects(&mut self) -> Vec<(String, egui::Rect)> {
        self.frame(Vec::new());
        self.rects.clone()
    }

    fn undo_until_gone(&mut self, id: DocId) {
        let ctx = self.a.ctx.clone();
        for _ in 0..40 {
            if !self.a.graph.contains(id) {
                return;
            }
            self.a.run_command(&ctx, Command::Undo);
            self.frames(2);
        }
        panic!("Undo never removed {id:?}");
    }

    fn redo_until_back(&mut self, id: DocId) {
        let ctx = self.a.ctx.clone();
        for _ in 0..40 {
            self.a.run_command(&ctx, Command::Redo);
            self.pump("redo", |_| true);
            self.frames(2);
            if self.a.graph.contains(id) {
                self.frames(3);
                return;
            }
        }
        panic!("Redo never brought {id:?} back");
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u2830t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(path: &Path, x: &sa_core::Samples, sr: f64) {
    sa_io::write_wav_file_meta(path, x, sr, sa_io::WavSampleFormat::Float32, None).unwrap();
}

/// A zero-mean pseudo-random sequence of 200 samples repeated for 2 s at 8 kHz: its ACF has
/// its strongest peak at lag 200 (25 ms, 1/lag = 40 Hz) of height (16000 − 200) / 16000.
fn period200_file(d: &Path) -> PathBuf {
    let mut s = 0x1234_5678u32;
    let mut per: Vec<f32> = (0..200)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) - 0.5
        })
        .collect();
    let m = per.iter().sum::<f32>() / 200.0;
    per.iter_mut().for_each(|v| *v -= m);
    let x: Vec<f32> = (0..16_000).map(|k| per[k % 200]).collect();
    let p = d.join("period200.wav");
    write(&p, &x.into(), SR);
    p
}

/// FSK-2 at 1300 / 1700 Hz, 50 Bd, 25 dB SNR, 2 s.
fn fsk_file(d: &Path) -> PathBuf {
    let p = sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1500.0,
        shift: 400.0,
        levels: 2,
        baud: 50.0,
        len: 16_000,
        amp: 0.5,
        complex: false,
        seed: 11,
    };
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), 25.0, 12);
    let path = d.join("fsk.wav");
    write(&path, &x, SR);
    path
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

/// Drop every `"lag": <bool>` (as a session written before U-30 has none).
fn strip_lag_flags(v: &mut Value) {
    match v {
        Value::Object(m) => {
            if m.get("lag").is_some_and(Value::is_boolean) {
                m.remove("lag");
            }
            m.values_mut().for_each(strip_lag_flags);
        }
        Value::Array(a) => a.iter_mut().for_each(strip_lag_flags),
        _ => {}
    }
}

/// A session through its JSON text, restored in a new app.
fn through_json(r: &Run, edit: impl Fn(&mut Value)) -> (Run, String) {
    let snap = r.a.session_snapshot();
    let mut v = serde_json::to_value(&snap).unwrap();
    edit(&mut v);
    let text = serde_json::to_string(&v).unwrap();
    let snap: sa_session::Session = serde_json::from_str(&text).unwrap();
    let choices = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    let n = snap.nodes.len();
    let mut s = Run::new();
    s.a.restore_session(snap, choices);
    s.pump("restore", |a| a.graph.len() == n);
    s.frames(6);
    (s, text)
}

fn by_op(r: &Run, name: &str) -> DocId {
    *r.a.graph
        .ids()
        .iter()
        .find(|&&i| r.a.graph.get(i).unwrap().op.name == name)
        .unwrap_or_else(|| panic!("no {name} document"))
}

/// U-30: the ACF of a 200-sample period. The document's samples are r[k] (r[0] = 1,
/// r[200] = 0.9875, r[400] = 0.975); its WF is the lag window whose strongest peak is
/// 25 ms; V markers on lag 0 and 200 give `S = 40` Hz in the drawn Info; - VMW - opens the
/// source's VMW with TS = 25 ms. The ACF sonogram does not take the source's time view.
#[test]
fn acf_peak_period_is_the_hand_computed_one() {
    let d = tmp("acfp");
    let mut r = Run::new();
    let src = r.open(&period200_file(&d));
    r.frames(2);
    // The source zoomed to 0.5…0.75 s.
    r.a.views
        .get_mut(&src)
        .unwrap()
        .sono
        .view
        .set_time_scale(0.5, 0.25);
    r.focus(src);
    let acf = r.command_op(Command::Acf, "acf");
    let node = r.a.graph.get(acf).unwrap();
    assert!(node.params.lag);
    let y = node.signal.samples.as_real().expect("real ACF");
    assert_eq!(y.len(), 8001, "lags 0…N/2");
    assert!((node.signal.info.sample_rate - SR).abs() < 1e-9);
    assert!((y[0] - 1.0).abs() < 1e-6, "r[0] {}", y[0]);
    for (k, want) in [(200usize, 0.9875f32), (400, 0.975), (2000, 0.875)] {
        assert!((y[k] - want).abs() < 2e-4, "r[{k}] = {}, want {want}", y[k]);
    }
    let v = &r.a.views[&acf];
    assert_eq!(v.body, OpenAs::Sonogram);
    let (span, dur) = (v.sono.view.span_t(), v.sono.view.duration());
    assert!(
        span >= dur - 1e-9 && (span - 0.25).abs() > 0.1,
        "the ACF shows its whole lag axis, not the source's 0.25 s: {span} of {dur}"
    );

    r.open_wave(acf);
    let sel = r.a.graph.get(acf).unwrap().selection;
    let w = r.wave(acf);
    assert!(w.is_lag());
    let ts = w.acf_vmw_period(&sel).expect("strongest peak");
    assert!(
        (ts - 0.025).abs() < 0.25 / SR,
        "peak lag {ts} s, want 0.025"
    );

    // V markers on lag 0 and 200: S = 1/dlag = 40 Hz in the drawn Info.
    r.a.graph.get_mut(acf).unwrap().selection = Selection::default().with_time(0, 200);
    r.wave(acf).info = true;
    r.frames(4);
    let s = r
        .value_after("S = ")
        .unwrap_or_else(|| panic!("no S in {}", r.all_text()));
    assert!((s - 40.0).abs() < 1e-9, "S = {s}");
    assert!(r.all_text().contains("dlag = "), "{}", r.all_text());

    r.a.handle_action(acf, ViewAction::VmwPeriod(ts));
    r.frames(3);
    let vmw = r.a.views[&src]
        .wave
        .as_ref()
        .and_then(|w| w.vmw_panel())
        .map(crate::vmw_view::VmwPanel::period);
    assert!(
        vmw.is_some_and(|t| (t - 0.025).abs() < 0.25 / SR),
        "{vmw:?}"
    );
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// U-30: the phase detector of FSK 1300 / 1700 Hz opens a sonogram (taking the source's time
/// view, U-19); its WF is on the Hz scale with the levels at 1300 / 1700 Hz, and H markers on
/// them give `Fu 1700 Fc 1500 Fl 1300 dF 400` in the drawn Info.
#[test]
fn phase_detector_levels_and_hz_info() {
    let d = tmp("pd");
    let mut r = Run::new();
    let src = r.open(&fsk_file(&d));
    r.frames(2);
    r.a.views
        .get_mut(&src)
        .unwrap()
        .sono
        .view
        .set_time_scale(0.5, 0.25);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(0, 16_000)
        .with_freq(1000.0, 2000.0);
    r.focus(src);
    let pd = r.command_op(Command::PhaseDetector, "pd");
    let node = r.a.graph.get(pd).unwrap();
    assert!(node.params.hz_scale && !node.params.lag);
    let y = node.signal.samples.as_real().unwrap();
    let mid = &y[y.len() / 8..y.len() * 7 / 8];
    let hi = median(mid.iter().copied().filter(|v| *v > 1500.0).collect());
    let lo = median(mid.iter().copied().filter(|v| *v < 1500.0).collect());
    assert!((hi - 1700.0).abs() < 25.0, "upper level {hi}");
    assert!((lo - 1300.0).abs() < 25.0, "lower level {lo}");
    let v = &r.a.views[&pd];
    assert_eq!(v.body, OpenAs::Sonogram);
    assert!(
        (v.sono.view.span_t() - 0.25).abs() < 0.01,
        "the PD takes the source's 0.25 s view (U-19): {}",
        v.sono.view.span_t()
    );

    r.open_wave(pd);
    let w = r.wave(pd);
    assert!(!w.is_lag() && w.hz_scale);
    w.info = true;
    w.set_h_markers([Some(1300.0), Some(1700.0)]);
    r.frames(4);
    for (k, want) in [
        ("Fu = ", 1700.0),
        ("Fc = ", 1500.0),
        ("Fl = ", 1300.0),
        ("dF = ", 400.0),
    ] {
        let got = r
            .value_after(k)
            .unwrap_or_else(|| panic!("{k} missing in {}", r.all_text()));
        assert!((got - want).abs() < 1e-6, "{k}{got}, want {want}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// U-30: PD → LPF (sonogram and the WF's own LPF), Copy, Resample keep the Hz scale; HPF does
/// not.
#[test]
fn pd_derived_docs_keep_the_hz_scale() {
    let d = tmp("pdlpf");
    let mut r = Run::new();
    let src = r.open(&fsk_file(&d));
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(0, 16_000)
        .with_freq(1000.0, 2000.0);
    r.focus(src);
    let pd = r.command_op(Command::PhaseDetector, "pd");
    r.a.graph.get_mut(pd).unwrap().selection = Selection::default().with_time(0, 12_000);
    let mut lp = Operation::new(OpKind::Lowpass);
    lp.params.cutoff_hz = Some(100.0);
    let mut rs = Operation::new(OpKind::Resample);
    rs.params.sr = Some(4000.0);
    let mut hp = Operation::new(OpKind::Highpass);
    hp.params.cutoff_hz = Some(10.0);
    for (op, keeps) in [
        (lp, true),
        (Operation::new(OpKind::Copy), true),
        (rs, true),
        (hp, false),
    ] {
        let id = r.op(pd, op, OpenAs::Sonogram);
        assert_eq!(
            r.a.graph.get(id).unwrap().params.hz_scale,
            keeps,
            "{:?}",
            op.kind
        );
        r.open_wave(id);
        let w = r.wave(id);
        assert!(!w.is_lag(), "{:?}", op.kind);
        assert_eq!(w.hz_scale, keeps, "{:?}: WF Hz scale", op.kind);
    }
    // The LPF of the PD's own WF (a WF body): Hz too; and LPF of that LPF.
    r.open_wave(pd);
    let id = r.op(pd, lp, OpenAs::Wave);
    assert_eq!(r.a.views[&id].body, OpenAs::Wave);
    r.settle(id);
    assert!(r.wave(id).hz_scale, "WF-made LPF of the PD");
    let id2 = r.op(id, lp, OpenAs::Sonogram);
    r.open_wave(id2);
    assert!(r.wave(id2).hz_scale, "PD → LPF → LPF → WF");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-30: ACF → Copy (command), → Resample, → Copy → LPF: lag documents whose WF is the ACF
/// window; a Copy of the source is not.
#[test]
fn acf_derived_docs_keep_lag_mode() {
    let d = tmp("acfcopy");
    let mut r = Run::new();
    let src = r.open(&period200_file(&d));
    r.frames(2);
    r.focus(src);
    let acf = r.command_op(Command::Acf, "acf");
    r.a.graph.get_mut(acf).unwrap().selection = Selection::default().with_time(0, 4000);
    r.focus(acf);
    let copy = r.command_op(Command::Copy, "copy of the ACF");
    assert_eq!(
        r.a.graph.get(copy).unwrap().op.name,
        OpKind::Copy.name(),
        "a Copy"
    );
    assert!(r.a.graph.get(copy).unwrap().params.lag);
    assert_eq!(r.a.views[&copy].body, OpenAs::Sonogram);
    r.open_wave(copy);
    assert!(r.wave(copy).is_lag(), "ACF → Copy → WF in lag mode");
    // The copy's own peak: still 25 ms (its axis is the ACF's lag from 0).
    let sel = r.a.graph.get(copy).unwrap().selection;
    let ts = r.wave(copy).acf_vmw_period(&sel).expect("peak");
    assert!((ts - 0.025).abs() < 0.25 / SR, "{ts}");

    let mut rs = Operation::new(OpKind::Resample);
    rs.params.sr = Some(16_000.0);
    let res = r.op(acf, rs, OpenAs::Sonogram);
    assert!(r.a.graph.get(res).unwrap().params.lag, "Resample keeps lag");
    r.open_wave(res);
    assert!(r.wave(res).is_lag(), "ACF → Resample → WF in lag mode");

    let mut lp = Operation::new(OpKind::Lowpass);
    lp.params.cutoff_hz = Some(1000.0);
    let lpf = r.op(copy, lp, OpenAs::Sonogram);
    r.open_wave(lpf);
    assert!(r.wave(lpf).is_lag(), "ACF → Copy → LPF → WF in lag mode");

    r.focus(src);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(0, 4000);
    let c = r.command_op(Command::Copy, "copy of the source");
    assert!(!r.a.graph.get(c).unwrap().params.lag);
    r.open_wave(c);
    assert!(!r.wave(c).is_lag());
    let _ = std::fs::remove_dir_all(&d);
}

/// U-30: Undo / Redo of an ACF sonogram whose lag WF is open with V and H markers, and of a
/// PD sonogram whose Hz WF is open with H markers: both come back as sonograms with the WF
/// open, in their mode, with the markers. An old-style `lag` body (an ACF opened as Lag) comes
/// back as a lag body.
#[test]
fn undo_redo_acf_and_pd_with_their_wf_open() {
    let d = tmp("undo");
    let mut r = Run::new();
    let src = r.open(&fsk_file(&d));
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(0, 16_000)
        .with_freq(1000.0, 2000.0);
    r.focus(src);
    let acf = r.command_op(Command::Acf, "acf");
    r.open_wave(acf);
    r.a.graph.get_mut(acf).unwrap().selection = Selection::default().with_time(10, 90);
    r.wave(acf).set_h_markers([Some(-0.2), Some(0.6)]);
    r.gap();
    let acf_sel = r.a.graph.get(acf).unwrap().selection;

    r.focus(src);
    let pd = r.command_op(Command::PhaseDetector, "pd");
    r.open_wave(pd);
    r.wave(pd).set_h_markers([Some(1300.0), Some(1700.0)]);
    r.gap();

    r.undo_until_gone(pd);
    r.undo_until_gone(acf);
    r.redo_until_back(acf);
    r.redo_until_back(pd);
    // The rest of the Redo stack (the PD's H-marker step).
    let ctx = r.a.ctx.clone();
    for _ in 0..5 {
        r.a.run_command(&ctx, Command::Redo);
        r.frames(2);
    }
    r.frames(4);
    for (id, lag) in [(acf, true), (pd, false)] {
        let v = &r.a.views[&id];
        assert_eq!(v.body, OpenAs::Sonogram, "{id:?}");
        assert!(v.wave_open, "{id:?}: WF open again");
        let w = r.wave(id);
        assert_eq!(w.is_lag(), lag, "{id:?}");
        assert_eq!(w.hz_scale, !lag, "{id:?}");
    }
    assert_eq!(
        r.a.graph.get(acf).unwrap().selection,
        acf_sel,
        "ACF V markers"
    );
    assert_eq!(r.wave(acf).h_markers(), [Some(-0.2), Some(0.6)], "ACF H");
    assert_eq!(r.wave(pd).h_markers(), [Some(1300.0), Some(1700.0)], "PD H");

    // An old-style Lag body survives Undo / Redo.
    let old = r.op(src, Operation::new(OpKind::Acf), OpenAs::Lag);
    assert_eq!(r.a.views[&old].body, OpenAs::Lag);
    r.gap();
    r.undo_until_gone(old);
    r.redo_until_back(old);
    assert_eq!(r.a.views[&old].body, OpenAs::Lag);
    assert!(r.wave(old).is_lag());
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// U-30: a session (through its JSON text) with an ACF and a PD sonogram, both WFs open with
/// markers, Info on: they restore as sonograms with the WF open, lag / Hz, markers and Info
/// kept. The same session without the `lag` flags (written before U-30) still gives the ACF's
/// lag WF.
#[test]
fn session_of_acf_and_pd_sonograms_with_their_wf_open() {
    let d = tmp("sess");
    let mut r = Run::new();
    let src = r.open(&fsk_file(&d));
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(0, 16_000)
        .with_freq(1000.0, 2000.0);
    r.focus(src);
    let acf = r.command_op(Command::Acf, "acf");
    r.open_wave(acf);
    r.wave(acf).set_h_markers([Some(0.1), Some(0.7)]);
    r.wave(acf).info = true;
    r.focus(src);
    let pd = r.command_op(Command::PhaseDetector, "pd");
    r.open_wave(pd);
    r.wave(pd).set_h_markers([Some(1290.0), Some(1710.0)]);
    r.frames(3);

    let check = |s: &mut Run, what: &str| {
        let acf2 = by_op(s, OpKind::Acf.name());
        let pd2 = by_op(s, OpKind::PhaseDetector.name());
        for id in [acf2, pd2] {
            let v = &s.a.views[&id];
            assert_eq!(v.body, OpenAs::Sonogram, "{what}");
            assert!(v.wave_open, "{what}: WF open");
        }
        assert!(s.wave(acf2).is_lag(), "{what}: ACF lag");
        assert!(s.wave(acf2).info, "{what}: Info kept");
        assert_eq!(s.wave(acf2).h_markers(), [Some(0.1), Some(0.7)], "{what}");
        assert!(
            !s.wave(pd2).is_lag() && s.wave(pd2).hz_scale,
            "{what}: PD Hz"
        );
        assert_eq!(
            s.wave(pd2).h_markers(),
            [Some(1290.0), Some(1710.0)],
            "{what}"
        );
    };
    let (mut s, text) = through_json(&r, |_| {});
    assert!(text.contains("\"lag\":true"), "the flag is saved");
    assert!(!text.contains("\"body\":\"lag\""), "no lag body any more");
    check(&mut s, "session");
    let (mut s, text) = through_json(&r, strip_lag_flags);
    assert!(!text.contains("\"lag\":true"));
    check(&mut s, "session without the lag flag");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-30: an old session (body `lag` for an ACF, `wave` for a PD, no `lag` flag) restores as
/// those windows; its JSON has the old bodies.
#[test]
fn old_session_bodies_through_json() {
    let d = tmp("oldsess");
    let mut r = Run::new();
    let src = r.open(&fsk_file(&d));
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(0, 16_000)
        .with_freq(1000.0, 2000.0);
    r.op(src, Operation::new(OpKind::PhaseDetector), OpenAs::Wave);
    r.op(src, Operation::new(OpKind::Acf), OpenAs::Lag);
    let (mut s, text) = through_json(&r, strip_lag_flags);
    assert!(text.contains("\"body\":\"lag\"") && text.contains("\"body\":\"wave\""));
    let acf = by_op(&s, OpKind::Acf.name());
    let pd = by_op(&s, OpKind::PhaseDetector.name());
    assert_eq!(s.a.views[&acf].body, OpenAs::Lag);
    assert_eq!(s.a.views[&pd].body, OpenAs::Wave);
    assert!(s.wave(acf).is_lag());
    assert!(!s.wave(pd).is_lag() && s.wave(pd).hz_scale);
    assert!(s.a.errors.is_empty(), "{:?}", s.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// Frames until the tour is at `step` with no fast-forward left.
fn tour_to(r: &mut Run, step: usize) {
    r.a.tour.as_mut().unwrap().run_to = Some(step);
    let t0 = Instant::now();
    loop {
        r.frame(Vec::new());
        let t = r.a.tour.as_ref().expect("tour running");
        assert!(t.error.is_none(), "step {}: {:?}", t.step + 1, t.error);
        assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
        if t.step == step && t.run_to.is_none() {
            break;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(240),
            "stuck at step {} '{}'",
            t.step + 1,
            t.current().title
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// U-30: the FSK tour's "Its WaveForm" step: not done before the WF is open, done when open,
/// not done again after the WF window is closed; "Do it for me" reopens it; the tour ends.
#[test]
fn fsk_tour_its_waveform_step_after_closing_the_wf() {
    use crate::tour::TourId;
    let steps = TourId::Fsk.steps();
    let k = steps
        .iter()
        .position(|s| s.title == "Its WaveForm")
        .expect("the step");
    assert_eq!(steps[k - 1].title, "Phase detector");
    let mut r = Run::new();
    r.a.start_tour(TourId::Fsk);
    tour_to(&mut r, k);
    let pd = r.a.tour.as_ref().unwrap().doc("pd").expect("pd");
    assert_eq!(r.a.views[&pd].body, OpenAs::Sonogram);
    r.frames(3);
    assert!(!r.a.tour.as_ref().unwrap().done, "WF not open yet");
    r.a.handle_action(pd, ViewAction::OpenWave);
    r.frames(3);
    assert!(r.a.tour.as_ref().unwrap().done, "WF open");
    // The WF window's close button.
    r.a.views.get_mut(&pd).unwrap().wave_open = false;
    r.frames(3);
    assert!(
        r.a.views[&pd].wave.is_some(),
        "the view is kept when closed"
    );
    assert!(!r.a.tour.as_ref().unwrap().done, "closed: not done");
    // "Do it for me" on this step reopens it.
    tour_to(&mut r, k + 1);
    assert!(r.a.views[&pd].wave_open, "reopened");
    let n = steps.len();
    tour_to(&mut r, n - 1);
    r.frames(10);
    assert_eq!(
        r.wave(pd).hist_grid(),
        Some(4),
        "Count freqs on the PD's WF"
    );
    assert!(r.a.fsks.iter().any(|w| w.doc == pd), "FSK dem");
}

/// U-30 screenshot `--open acf`: the ACF opens with its lag WF over the sonogram; a refused
/// ACF (1-sample file) leaves the flag off; a cancelled one too — a later ACF then opens no WF.
#[test]
fn screenshot_acf_flag() {
    let d = tmp("shot");
    // Success.
    let mut r = Run::new();
    r.a.startup_open = vec![StartupOpen::Acf];
    r.a.startup_target_pending = true;
    r.a.start_load(period200_file(&d), LoadSource::Wav(ChannelSelection::LEFT));
    r.pump("open + ACF", |a| a.graph.len() == 2);
    r.frames(4);
    let acf = by_op(&r, OpKind::Acf.name());
    assert_eq!(r.a.views[&acf].body, OpenAs::Sonogram);
    assert!(r.a.views[&acf].wave_open, "its WF over the sonogram");
    assert!(r.wave(acf).is_lag());
    assert!(!r.a.startup_acf_wave);

    // Refused: a 1-sample file.
    let one = d.join("one.wav");
    write(&one, &vec![0.5f32].into(), SR);
    let mut r = Run::new();
    r.a.startup_open = vec![StartupOpen::Acf];
    r.a.startup_target_pending = true;
    let a = r.open(&one);
    r.frames(3);
    assert_eq!(r.a.graph.len(), 1, "no ACF of 1 sample");
    assert!(!r.a.startup_acf_wave, "refused: flag off");
    let _ = a;
    r.a.errors.clear();
    let b = r.open(&period200_file(&d));
    r.focus(b);
    let acf = r.command_op(Command::Acf, "a later ACF");
    assert!(!r.a.views[&acf].wave_open, "a later ACF opens no WF");

    // Cancelled (retried: a fast machine may finish the ACF before the cancel lands).
    let long = d.join("long.wav");
    let x = sa_gen::add_awgn(
        &sa_gen::multitone(48_000.0, 1_440_000, &[(1000.0, 0.5, 0.0)]),
        0.0,
        3,
    );
    write(&long, &x, 48_000.0);
    let mut cancelled = false;
    for _ in 0..5 {
        let mut r = Run::new();
        let src = r.open(&long);
        r.a.startup_acf_wave = true;
        r.a.start_op(src, Operation::new(OpKind::Acf), OpenAs::Sonogram);
        r.a.handle_action(src, ViewAction::StopJobs);
        r.pump("cancel", |_| true);
        r.frames(2);
        if r.a.graph.len() == 2 {
            continue; // finished before the cancel
        }
        cancelled = true;
        assert!(!r.a.startup_acf_wave, "cancelled: flag off");
        let b = r.open(&period200_file(&d));
        r.focus(b);
        let acf = r.command_op(Command::Acf, "ACF after a cancelled one");
        assert!(!r.a.views[&acf].wave_open, "no WF opened later");
        break;
    }
    assert!(cancelled, "the ACF was never cancelled in 5 tries");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-30: AOF opens its window (no document); CCF is an overlay on the source's WF; the FSK
/// dem's own phase detector still opens a WF body on the Hz scale.
#[test]
fn aof_ccf_and_fsk_internal_pd_unchanged() {
    let d = tmp("aof");
    let mut r = Run::new();
    let src = r.open(&fsk_file(&d));
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(4000, 4800)
        .with_freq(1000.0, 2000.0);
    let n = r.a.graph.len();
    let aofs = r.a.aofs.len();
    r.a.handle_action(src, ViewAction::Aof);
    r.frames(3);
    assert_eq!(r.a.aofs.len(), aofs + 1, "an AOF window");
    assert_eq!(r.a.graph.len(), n, "no document");

    r.a.handle_action(src, ViewAction::Ccf);
    r.pump("ccf", |a| {
        a.views[&src].wave.as_ref().is_some_and(|w| w.ccf.is_some())
    });
    r.frames(2);
    assert_eq!(r.a.graph.len(), n, "CCF: no document");
    assert!(!r.wave(src).is_lag());

    r.a.fsk_phase_detector(src, 9_999, 2, 50.0);
    r.pump("fsk pd", |a| a.graph.len() == n + 1);
    r.frames(4);
    let pd = *r.a.graph.ids().last().unwrap();
    assert_eq!(
        r.a.graph.get(pd).unwrap().op.name,
        OpKind::PhaseDetector.name()
    );
    assert_eq!(r.a.views[&pd].body, OpenAs::Wave, "a WF, as before");
    assert!(!r.wave(pd).is_lag() && r.wave(pd).hz_scale);
    let _ = std::fs::remove_dir_all(&d);
}

/// U-29 in the app: a CCF on a WF-made LPF document (a WF body): the back icon first clears
/// the CCF (focus stays), the next press raises the signal before the LPF (its WF opens). The
/// CCF is not in the session.
#[test]
fn back_icon_clears_the_ccf_then_goes_back() {
    let d = tmp("back");
    let mut r = Run::new();
    let src = r.open(&period200_file(&d));
    r.frames(2);
    let mut lp = Operation::new(OpKind::Lowpass);
    lp.params.cutoff_hz = Some(1000.0);
    let lpf = r.op(src, lp, OpenAs::Wave);
    assert_eq!(r.a.views[&lpf].body, OpenAs::Wave);
    assert!(!r.a.views[&src].wave_open);
    r.settle(lpf);
    r.a.graph.get_mut(lpf).unwrap().selection = Selection::default().with_time(4000, 4400);
    r.a.handle_action(lpf, ViewAction::Ccf);
    r.pump("ccf", |a| {
        a.views[&lpf].wave.as_ref().is_some_and(|w| w.ccf.is_some())
    });
    r.frames(3);
    let snap = serde_json::to_string(&r.a.session_snapshot()).unwrap();
    assert!(!snap.contains("ccf"), "the CCF is not in the session");
    r.focus(lpf);
    r.frames(3);
    let back = r.find_back_icon("Clear the CCF");
    r.click(back);
    assert!(r.wave(lpf).ccf.is_none(), "first press clears the CCF");
    assert!(!r.a.views[&src].wave_open, "no back yet");
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    r.click(back);
    assert!(r.a.views[&src].wave_open, "the signal before the LPF");
    assert_eq!(
        r.a.active,
        Some(src),
        "raised (focus is a one-frame request)"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// U-28 in the app: a plain WF from its sonogram (no Hz scale, not lag) has its H markers,
/// but the drawn Info shows `t1 t2 dT S Br` only.
#[test]
fn plain_wf_from_sonogram_draws_no_h_values() {
    let d = tmp("plain");
    let mut r = Run::new();
    let src = r.open(&period200_file(&d));
    r.frames(2);
    r.open_wave(src);
    let w = r.wave(src);
    assert!(!w.is_lag() && !w.hz_scale);
    assert_eq!(w.h_markers(), [None, None]);
    w.set_h_markers([Some(-0.2), Some(0.3)]);
    w.info = true;
    r.frames(4);
    let all = r.all_text();
    assert!(all.contains("t1 = ") && all.contains("Br = "), "{all}");
    for k in ["Fu = ", "Fl = ", "dF = ", "Hz/pix", "A = ", "B/A"] {
        assert!(!all.contains(k), "plain WF draws {k:?}");
    }
    assert_eq!(r.wave(src).h_markers(), [Some(-0.2), Some(0.3)]);
    let _ = std::fs::remove_dir_all(&d);
}

/// U-30 with V-9: the `- VMW -` of an ACF-derived lag window (ACF → Copy) opens the VMW of the
/// signal the ACF was made from, as the ACF's own window does — not a VMW of the ACF document.
#[test]
fn vmw_from_a_copy_of_an_acf_is_on_the_source_signal() {
    let d = tmp("copyvmw");
    let mut r = Run::new();
    let src = r.open(&period200_file(&d));
    r.frames(2);
    r.focus(src);
    let acf = r.command_op(Command::Acf, "acf");
    r.a.graph.get_mut(acf).unwrap().selection = Selection::default().with_time(0, 4000);
    r.focus(acf);
    let copy = r.command_op(Command::Copy, "copy of the ACF");
    r.open_wave(copy);
    let sel = r.a.graph.get(copy).unwrap().selection;
    let ts = r.wave(copy).acf_vmw_period(&sel).expect("peak");
    assert!((ts - 0.025).abs() < 0.25 / SR, "{ts}");
    r.a.handle_action(copy, ViewAction::VmwPeriod(ts));
    r.frames(3);
    let on = |r: &Run, id: DocId| {
        r.a.views[&id]
            .wave
            .as_ref()
            .and_then(|w| w.vmw_panel())
            .map(crate::vmw_view::VmwPanel::period)
    };
    assert!(
        on(&r, acf).is_none(),
        "a VMW of the ACF document itself (lag axis) was opened: {:?}",
        on(&r, acf)
    );
    let t = on(&r, src);
    assert!(
        t.is_some_and(|t| (t - ts).abs() < 1e-9),
        "the source's VMW with TS {ts}: {t:?} (the ACF document's WF open: {}, the source's: {})",
        r.a.views[&acf].wave_open,
        r.a.views[&src].wave_open
    );
    let _ = std::fs::remove_dir_all(&d);
}
