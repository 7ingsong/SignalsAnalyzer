//! U-30: ACF and the phase detector open their result as a sonogram document, as in SA; the
//! sonogram's WaveForm then opens in the right mode (ACF: lag window with peaks and - VMW -;
//! phase detector: Hz scale). CCF stays an overlay on the source's WF. Sessions with a `lag`
//! / `wave` body restore as before.

use super::*;
use crate::loader::LoadSource;
use egui::Event;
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

    /// Frames until the WF window of `id` has its overview (and, in lag mode, its peaks).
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

    /// Run sonogram command `c` of the focused document and wait for one new document.
    fn command_op(&mut self, c: Command, what: &str) -> DocId {
        let n = self.a.graph.len();
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, c);
        self.pump(what, |a| a.graph.len() == n + 1);
        self.frames(3);
        assert!(self.a.errors.is_empty(), "{:?}", self.a.errors);
        *self.a.graph.ids().last().unwrap()
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u30-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// FSK-2 at 1300 / 1700 Hz, 2 s.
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
        seed: 5,
    };
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), 25.0, 6);
    let path = d.join("fsk.wav");
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

/// Harmonics 1…20 of 9.375 Hz (a 106.67 ms frame), 5 s.
fn periodic_file(d: &Path) -> PathBuf {
    let tones: Vec<(f64, f64, f64)> = (1..=20)
        .map(|h| (f64::from(h) * 9.375, 1.0, f64::from(h) * 2.399))
        .collect();
    let x = sa_gen::multitone(SR, 40_000, &tones);
    let path = d.join("periodic.wav");
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

/// The phase detector (17) opens a sonogram document; its WaveForm has the Hz scale.
#[test]
fn phase_detector_opens_a_sonogram_then_a_hz_wf() {
    let d = tmp("pd");
    let mut r = Run::new();
    let src = r.open(&fsk_file(&d));
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(0, 16_000)
        .with_freq(1000.0, 2000.0);
    r.a.focus = Some(src);
    r.a.active = Some(src);
    let pd = r.command_op(Command::PhaseDetector, "phase detector");
    let node = r.a.graph.get(pd).unwrap();
    assert_eq!(node.op.name, OpKind::PhaseDetector.name());
    assert!(node.params.hz_scale, "Hz values");
    let v = &r.a.views[&pd];
    assert_eq!(v.body, OpenAs::Sonogram, "a sonogram document");
    assert!(v.wave.is_none() && !v.wave_open, "no WF yet");

    // Its WaveForm (popup ▸ Wave Form module).
    r.a.handle_action(pd, ViewAction::OpenWave);
    r.frames(2);
    assert!(r.a.views[&pd].wave_open);
    r.settle(pd);
    let w = r.wave(pd);
    assert!(!w.is_lag(), "signal mode");
    assert!(w.hz_scale, "Hz scale (U-25)");
    assert_eq!(w.h_markers(), [None, None], "no H markers on open");
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// ACF (15) opens a sonogram document (no lag view taken from the source's time); its
/// WaveForm is the ACF window: lag mode, peak list, - VMW - of the source.
#[test]
fn acf_opens_a_sonogram_then_the_lag_wf() {
    let d = tmp("acf");
    let mut r = Run::new();
    let src = r.open(&periodic_file(&d));
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(0, 16_000);
    r.a.focus = Some(src);
    r.a.active = Some(src);
    let acf = r.command_op(Command::Acf, "acf");
    assert_eq!(r.a.graph.get(acf).unwrap().op.name, OpKind::Acf.name());
    let v = &r.a.views[&acf];
    assert_eq!(v.body, OpenAs::Sonogram, "a sonogram document");
    assert!(v.wave.is_none(), "no WF yet");

    r.a.handle_action(acf, ViewAction::OpenWave);
    r.frames(2);
    r.settle(acf);
    let sel = r.a.graph.get(acf).unwrap().selection;
    let w = r.wave(acf);
    assert!(w.is_lag(), "the ACF window (lag mode)");
    let ts = w.acf_vmw_period(&sel).expect("strongest peak's lag");
    assert!(
        (ts - 0.106_667).abs() < 0.002,
        "frame period from the peak list: {ts}"
    );
    assert_eq!(w.h_markers(), [None, None]);

    // - VMW - of the ACF window (its action carries that lag): the VMW of the source (V-9).
    r.a.handle_action(acf, ViewAction::VmwPeriod(ts));
    r.frames(3);
    let vmw_ts =
        r.a.views
            .get(&src)
            .and_then(|v| v.wave.as_ref())
            .and_then(|w| w.vmw_panel())
            .map(crate::vmw_view::VmwPanel::period);
    assert!(
        vmw_ts.is_some_and(|t| (t - ts).abs() < 1e-9),
        "{vmw_ts:?} vs {ts}"
    );
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// ACF from a WF window's toolbar also gives a sonogram document now; Redo and a session
/// bring it back as a sonogram whose saved WaveForm is the lag window again.
#[test]
fn acf_from_wf_and_its_session_restore() {
    let d = tmp("acfwf");
    let mut r = Run::new();
    let src = r.open(&periodic_file(&d));
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(0, 16_000);
    let n = r.a.graph.len();
    r.a.handle_action(src, ViewAction::OpWave(Operation::new(OpKind::Acf)));
    r.pump("acf", |a| a.graph.len() == n + 1);
    r.frames(3);
    let acf = *r.a.graph.ids().last().unwrap();
    assert_eq!(r.a.views[&acf].body, OpenAs::Sonogram);
    r.a.handle_action(acf, ViewAction::OpenWave);
    r.frames(2);
    r.settle(acf);
    assert!(r.wave(acf).is_lag());

    let snap = r.a.session_snapshot();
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
    let acf2 = *s.a.graph.ids().last().unwrap();
    assert_eq!(s.a.views[&acf2].body, OpenAs::Sonogram);
    assert!(s.a.views[&acf2].wave_open, "its WF open again");
    assert!(s.wave(acf2).is_lag(), "as the lag window");
    let _ = std::fs::remove_dir_all(&d);
}

/// Sessions saved before U-30 (an ACF with body `lag`, a phase detector with body `wave`)
/// still restore as those windows.
#[test]
fn old_lag_and_wave_bodies_still_restore() {
    let d = tmp("old");
    let mut r = Run::new();
    let src = r.open(&fsk_file(&d));
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(0, 16_000)
        .with_freq(1000.0, 2000.0);
    let n = r.a.graph.len();
    r.a.start_op(src, Operation::new(OpKind::PhaseDetector), OpenAs::Wave);
    r.pump("pd", |a| a.graph.len() == n + 1);
    let pd = *r.a.graph.ids().last().unwrap();
    r.a.start_op(src, Operation::new(OpKind::Acf), OpenAs::Lag);
    r.pump("acf", |a| a.graph.len() == n + 2);
    let acf = *r.a.graph.ids().last().unwrap();
    r.frames(3);
    assert_eq!(r.a.views[&pd].body, OpenAs::Wave);
    assert_eq!(
        r.a.views[&acf].body,
        OpenAs::Lag,
        "a lag body stays a lag body"
    );

    let snap = r.a.session_snapshot();
    let choices = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    let mut s = Run::new();
    s.a.restore_session(snap, choices);
    s.pump("restore", |a| a.graph.len() == 3);
    s.frames(4);
    let ids: Vec<DocId> = s.a.graph.ids();
    let by_op = |s: &Run, name: &str| {
        *ids.iter()
            .find(|&&i| s.a.graph.get(i).unwrap().op.name == name)
            .unwrap()
    };
    let pd2 = by_op(&s, OpKind::PhaseDetector.name());
    let acf2 = by_op(&s, OpKind::Acf.name());
    assert_eq!(s.a.views[&pd2].body, OpenAs::Wave);
    assert_eq!(s.a.views[&acf2].body, OpenAs::Lag);
    assert!(!s.wave(pd2).is_lag());
    assert!(s.wave(acf2).is_lag());
    let _ = std::fs::remove_dir_all(&d);
}

/// CCF from the sonogram toolbar is still drawn over the source's WaveForm (no new document).
#[test]
fn ccf_stays_an_overlay_on_the_source_wf() {
    let d = tmp("ccf");
    let mut r = Run::new();
    let src = r.open(&periodic_file(&d));
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(4000, 4800);
    let n = r.a.graph.len();
    r.a.handle_action(src, ViewAction::Ccf);
    r.pump("ccf", |a| {
        a.views[&src].wave.as_ref().is_some_and(|w| w.ccf.is_some())
    });
    r.frames(2);
    assert_eq!(r.a.graph.len(), n, "no new document");
    assert!(r.a.views[&src].wave_open, "on the source's WF");
    assert!(!r.wave(src).is_lag());
    let _ = std::fs::remove_dir_all(&d);
}

/// A Copy / LPF of an ACF sonogram keeps the lag axis (`SignalParams::lag`): its WaveForm is
/// the ACF window too.
#[test]
fn copy_of_an_acf_opens_a_lag_wf() {
    let d = tmp("acfcopy");
    let mut r = Run::new();
    let src = r.open(&periodic_file(&d));
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(0, 16_000);
    r.a.focus = Some(src);
    r.a.active = Some(src);
    let acf = r.command_op(Command::Acf, "acf");
    assert!(r.a.graph.get(acf).unwrap().params.lag);
    r.a.graph.get_mut(acf).unwrap().selection = Selection::default().with_time(0, 4000);
    let mut lp = Operation::new(OpKind::Lowpass);
    lp.params.cutoff_hz = Some(1000.0);
    for op in [Operation::new(OpKind::Copy), lp] {
        let n = r.a.graph.len();
        r.a.start_op(acf, op, OpenAs::Sonogram);
        r.pump("op of the ACF", |a| a.graph.len() == n + 1);
        r.frames(3);
        let res = *r.a.graph.ids().last().unwrap();
        assert!(r.a.graph.get(res).unwrap().params.lag, "{:?}", op.kind);
        r.a.handle_action(res, ViewAction::OpenWave);
        r.frames(2);
        assert!(
            r.wave(res).is_lag(),
            "{:?}: its WF is the ACF window",
            op.kind
        );
    }
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// Undo then Redo of an ACF sonogram whose WaveForm is open brings the WF back in lag mode.
#[test]
fn undo_redo_of_an_acf_with_its_wf_open() {
    let d = tmp("acfundo");
    let mut r = Run::new();
    let src = r.open(&periodic_file(&d));
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(0, 16_000);
    r.a.focus = Some(src);
    r.a.active = Some(src);
    let acf = r.command_op(Command::Acf, "acf");
    r.a.handle_action(acf, ViewAction::OpenWave);
    r.frames(2);
    r.settle(acf);
    assert!(r.wave(acf).is_lag());
    let ctx = r.a.ctx.clone();
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(1);
    while r.a.graph.contains(acf) {
        r.a.run_command(&ctx, Command::Undo);
        r.frames(2);
    }
    r.a.run_command(&ctx, Command::Redo);
    r.pump("redo", |a| a.graph.contains(acf));
    r.frames(3);
    let v = &r.a.views[&acf];
    assert_eq!(v.body, OpenAs::Sonogram);
    assert!(v.wave_open, "its WF open again");
    assert!(r.wave(acf).is_lag(), "in lag mode");
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}
