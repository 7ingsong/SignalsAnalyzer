//! T-25 tester workflows in the app: Tools ▸ Multitone grid on a WaveForm document (a Copy
//! result) with V × H markers, the `ViewAction::Multitone` path the VMW `More ▾` item uses,
//! session save / restore of the window (selection, T range, Levels) and the result after the
//! restore, and closing the document while the job runs.

use super::*;
use crate::loader::LoadSource;
use std::time::{Duration, Instant};

const SR: f64 = 11025.0;
const BR: f64 = 11025.0 / 234.0;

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
    let d = std::env::temp_dir().join(format!("sa-t25t-app-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The example grid (66 positions from 420 Hz, 6…9 on, 47.12 Bd), 6 s, 25 dB.
fn open_grid(a: &mut SaApp, d: &Path) -> DocId {
    let p = sa_gen::MultitoneGridParams::example(6.0);
    let x = sa_gen::add_awgn(&sa_gen::multitone_grid(&p), 25.0, 3);
    let path = d.join("mt.wav");
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    let n = a.graph.len();
    a.start_load(path, LoadSource::Wav(ChannelSelection::LEFT));
    pump(a, "open", |a| a.graph.len() == n + 1);
    *a.graph.ids().last().unwrap()
}

fn wait_windows(a: &mut SaApp) {
    let t0 = Instant::now();
    while !a.multitones.iter_mut().all(|w| w.is_settled()) {
        assert!(t0.elapsed() < Duration::from_secs(120), "multitone job");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// A WaveForm document (Copy as Wave) with V × H markers: the window analyses exactly that
/// selection and finds the grid.
#[test]
fn multitone_on_a_waveform_copy_uses_its_selection() {
    let d = tmp("wf");
    let mut a = new_app();
    let src = open_grid(&mut a, &d);
    // Copy fragment needs V markers: the whole 6 s record.
    a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(0, 66150);
    let n = a.graph.len();
    a.start_op(src, Operation::new(OpKind::Copy), OpenAs::Wave);
    pump(&mut a, "copy", |a| a.graph.len() == n + 1);
    let copy = *a.graph.ids().last().unwrap();
    assert_eq!(a.views[&copy].body, OpenAs::Wave);
    let sel = Selection::default()
        .with_time(11025, 55125)
        .with_freq(380.0, 3560.0);
    a.graph.get_mut(copy).unwrap().selection = sel;
    a.active = Some(copy);
    let ctx = a.ctx.clone();
    a.run_command(&ctx, Command::MultitoneGrid);
    assert_eq!(a.multitones.len(), 1);
    assert_eq!(a.multitones[0].doc, copy);
    assert_eq!(a.multitones[0].session_state().sel, sel);
    wait_windows(&mut a);
    let w = &a.multitones[0];
    assert!(w.error().is_none(), "{:?}", w.error());
    let r = w.result().expect("result");
    assert_eq!(r.range, (11025, 55125));
    assert!(!r.band_auto && r.band == (380.0, 3560.0), "{:?}", r.band);
    assert!(r.confident, "{}", r.verdict_text());
    assert!((r.br / BR - 1.0).abs() < 2e-4, "Br {}", r.br);
    let _ = std::fs::remove_dir_all(&d);
}

/// The VMW `More ▾ › Multitone grid…` item ends in `ViewAction::Multitone` on the WF
/// document: a window on that document with the document's selection.
#[test]
fn view_action_multitone_from_a_wave_document() {
    let d = tmp("vmw");
    let mut a = new_app();
    let doc = open_grid(&mut a, &d);
    a.views.get_mut(&doc).unwrap().body = OpenAs::Wave;
    let sel = Selection::default().with_time(0, 44100);
    a.graph.get_mut(doc).unwrap().selection = sel;
    a.handle_action(doc, crate::sonogram_view::ViewAction::Multitone);
    a.handle_action(doc, crate::sonogram_view::ViewAction::Multitone);
    assert_eq!(a.multitones.len(), 2, "each request opens a window");
    assert_ne!(a.multitones[0].id, a.multitones[1].id);
    assert!(
        a.multitones
            .iter()
            .all(|w| w.doc == doc && w.session_state().sel == sel)
    );
    wait_windows(&mut a);
    for w in &a.multitones {
        let r = w.result().expect("result");
        assert_eq!(r.range, (0, 44100));
        assert!(r.confident, "{}", r.verdict_text());
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// E-5: a session keeps the window's selection, T range and Levels flag, and the restored
/// window runs again with them.
#[test]
fn session_restores_the_multitone_window() {
    let d = tmp("session");
    let mut a = new_app();
    let doc = open_grid(&mut a, &d);
    a.active = Some(doc);
    a.graph.get_mut(doc).unwrap().selection = Selection::default().with_time(0, 55125);
    let ctx = a.ctx.clone();
    a.run_command(&ctx, Command::MultitoneGrid);
    let st = crate::multitone_view::MultitoneState {
        sel: Selection::default()
            .with_time(5000, 60000)
            .with_freq(300.0, 3700.0),
        params: sa_analysis::multitone::MultitoneParams::default().with_br(30.0, 80.0),
        levels: true,
    };
    a.multitones[0].restore_session(&st);
    wait_windows(&mut a);
    assert!(a.multitones[0].result().is_some_and(|r| r.confident));
    let snap = a.session_snapshot();
    let choices: Vec<_> = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    let mut b = new_app();
    b.restore_session(snap, choices);
    pump(&mut b, "restore", |b| {
        b.graph.len() == 1 && b.multitones.len() == 1
    });
    let new_doc = *b.graph.ids().last().unwrap();
    assert_eq!(b.multitones[0].doc, new_doc);
    assert_eq!(b.multitones[0].session_state(), st);
    wait_windows(&mut b);
    let r = b.multitones[0].result().expect("restored result");
    assert_eq!(r.range, (5000, 60000));
    assert_eq!(r.band, (300.0, 3700.0));
    assert!(r.br >= 30.0 && r.br <= 80.0);
    assert!((r.br / BR - 1.0).abs() < 2e-4, "Br {}", r.br);
    let _ = std::fs::remove_dir_all(&d);
}

/// Closing the document while the job runs removes the window (the job is dropped), no
/// panic, nothing left running.
#[test]
fn closing_the_document_mid_job_drops_the_window() {
    let d = tmp("close");
    let mut a = new_app();
    let doc = open_grid(&mut a, &d);
    a.active = Some(doc);
    let ctx = a.ctx.clone();
    a.run_command(&ctx, Command::MultitoneGrid);
    assert_eq!(a.multitones.len(), 1);
    assert!(
        !a.multitones[0].is_settled(),
        "job finished too early to test"
    );
    a.remove_doc(doc);
    assert!(a.multitones.is_empty());
    // A new window on another document still works.
    let doc2 = open_grid(&mut a, &d);
    a.active = Some(doc2);
    a.run_command(&ctx, Command::MultitoneGrid);
    wait_windows(&mut a);
    assert!(a.multitones[0].result().is_some_and(|r| r.confident));
    let _ = std::fs::remove_dir_all(&d);
}
