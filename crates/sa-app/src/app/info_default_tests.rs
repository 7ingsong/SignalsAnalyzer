//! Options ▸ Info by default: the Info overlay is off by default in sonogram, Harmonics and WF
//! windows (also ACF / CCF / phase-detector results); On applies to every sonogram and to new
//! Harmonics and WF windows; the choice is remembered in settings.json; sessions keep their
//! own per-window state.

use super::*;
use crate::loader::LoadSource;
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

fn new_app() -> SaApp {
    SaApp::with_context(egui::Context::default(), None, Default::default())
}

fn pump(a: &mut SaApp, what: &str, done: impl Fn(&SaApp) -> bool) {
    let t0 = Instant::now();
    loop {
        a.poll_jobs();
        if done(a) && a.jobs.is_empty() {
            return;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(60),
            "{what}: timed out; errors {:?}",
            a.errors
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-info-def-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Open a QPSK recording from sa-gen (8 kHz, 1 s) and return its document.
fn open_qpsk(a: &mut SaApp, d: &Path) -> DocId {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1200.0,
        len: 8000,
        amp: 0.3,
        complex: false,
        seed: 7,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 30.0, 8);
    let path = d.join("qpsk.wav");
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    let n = a.graph.len();
    a.start_load(path, LoadSource::Wav(ChannelSelection::LEFT));
    pump(a, "open", |a| a.graph.len() == n + 1);
    let id = *a.graph.ids().last().unwrap();
    a.graph.get_mut(id).unwrap().selection = Selection::default()
        .with_time(1000, 5000)
        .with_freq(1000.0, 2600.0);
    id
}

/// Run `op` on `src` opened as `open_as` and return the result document.
fn run_op(a: &mut SaApp, src: DocId, kind: OpKind, open_as: OpenAs) -> DocId {
    let n = a.graph.len();
    a.start_op(src, Operation::new(kind), open_as);
    pump(a, "op", |a| a.graph.len() == n + 1);
    *a.graph.ids().last().unwrap()
}

fn wave_info(a: &SaApp, id: DocId) -> bool {
    a.views[&id].wave.as_ref().expect("WF window").info
}

/// Defaults: the app, a new sonogram, its WF, a WF result, an ACF (Lag) result and a new
/// Harmonics window all start with Info off; the remembered option is off too.
#[test]
fn info_is_off_by_default_everywhere() {
    assert!(!crate::settings::Settings::default().info_default);
    let d = tmp("off");
    let mut a = new_app();
    assert!(!a.info_default);
    let src = open_qpsk(&mut a, &d);
    assert!(!a.views[&src].sono.info_on, "sonogram");
    a.open_wave(src);
    assert!(!wave_info(&a, src), "WF of the sonogram");
    let pd = run_op(&mut a, src, OpKind::PhaseDetector, OpenAs::Wave);
    assert!(!wave_info(&a, pd), "phase-detector result");
    let acf = run_op(&mut a, src, OpKind::Acf, OpenAs::Lag);
    assert!(!wave_info(&a, acf), "ACF result");
    a.open_harmonics(src, None);
    assert!(!a.harmonics.last().unwrap().info_default, "Harmonics");
    let _ = std::fs::remove_dir_all(&d);
}

/// Options ▸ Info by default On: every sonogram shows Info at once, and new WF windows
/// (the WF module, WF / Lag results) and new Harmonics windows start with it; existing WF
/// windows keep their own check box. Off again: new windows start off.
#[test]
fn info_default_on_applies_to_new_wf_windows() {
    let d = tmp("on");
    let mut a = new_app();
    let src = open_qpsk(&mut a, &d);
    let old_wf = run_op(&mut a, src, OpKind::Copy, OpenAs::Wave);
    assert!(!wave_info(&a, old_wf));
    a.choose_info_default(true);
    assert!(a.info_default && a.settings.info_default);
    assert!(a.views[&src].sono.info_on, "existing sonogram follows");
    assert!(!wave_info(&a, old_wf), "an existing WF keeps its check box");
    a.open_wave(src);
    assert!(wave_info(&a, src), "new WF module window");
    let pd = run_op(&mut a, src, OpKind::PhaseDetector, OpenAs::Wave);
    assert!(wave_info(&a, pd), "new phase-detector WF");
    let acf = run_op(&mut a, src, OpKind::Acf, OpenAs::Lag);
    assert!(wave_info(&a, acf), "new ACF window");
    assert!(a.views[&acf].sono.info_on, "its sonogram too");
    a.open_harmonics(src, None);
    assert!(a.harmonics.last().unwrap().info_default, "new Harmonics");

    a.choose_info_default(false);
    assert!(!a.settings.info_default);
    assert!(!a.views[&src].sono.info_on);
    let copy = run_op(&mut a, src, OpKind::Copy, OpenAs::Wave);
    assert!(!wave_info(&a, copy), "new WF after Off");
    let _ = std::fs::remove_dir_all(&d);
}

/// `--show info-overlay` (screenshot mode) turns Info by default on for the run.
#[test]
fn show_info_overlay_turns_info_default_on() {
    let a = SaApp::with_context(
        egui::Context::default(),
        None,
        StartupOptions {
            info_overlay: true,
            ..Default::default()
        },
    );
    assert!(a.info_default);
    assert!(!a.settings.info_default, "not remembered");
}

/// A session does not change Options ▸ Info by default (an older session stores
/// `"info_default": true`): its windows restore their own Info state, and a new WF window
/// still opens with the app's preference (Off).
#[test]
fn session_restores_window_info_but_not_info_default() {
    let d = tmp("session");
    let mut a = new_app();
    let src = open_qpsk(&mut a, &d);
    a.open_wave(src);
    // The sonogram's Info on, its WF's off (per-window state).
    a.views.get_mut(&src).unwrap().sono.info_on = true;
    assert!(!wave_info(&a, src));
    let mut s = a.session_snapshot();
    s.ui["info_default"] = serde_json::Value::Bool(true);
    let choices: Vec<_> = s
        .sources
        .iter()
        .map(|x| sa_session::SourceChoice::Use(x.path.clone()))
        .collect();

    let mut b = new_app();
    assert!(!b.settings.info_default && !b.info_default);
    b.restore_session(s, choices);
    pump(&mut b, "restore", |b| b.graph.len() == 1);
    assert!(!b.info_default, "the session does not set Info by default");
    assert!(!b.settings.info_default);
    let id = *b.graph.ids().last().unwrap();
    assert!(b.views[&id].sono.info_on, "restored sonogram keeps Info on");
    assert!(!wave_info(&b, id), "restored WF keeps Info off");
    let copy = run_op(&mut b, id, OpKind::Copy, OpenAs::Wave);
    assert!(!wave_info(&b, copy), "a new WF opens Off");
    assert!(!b.views[&copy].sono.info_on);
    let _ = std::fs::remove_dir_all(&d);
}
