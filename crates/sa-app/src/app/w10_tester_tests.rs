//! Tester, W-10 (GitHub #42) through the whole app: the WF `Sum` check box is remembered for
//! new WaveForm windows in Signal mode.
//!
//! * A click on `Sum` in a phase-detector WF: the next phase-detector WF, the WF of the
//!   file itself (OpenWave), a Copy opened as WF and a VMW-mode WF open with Sum on; the
//!   settings take it; an ACF window opens without it and leaves the memory alone.
//! * A click that unchecks it in another window: new windows open off, open windows keep
//!   theirs, the settings follow.
//! * Sessions: a session WF with Sum off restored while the memory is on stays off (and the
//!   reverse), the memory and the settings are not changed, and a WF opened after the restore
//!   follows the memory.
//! * settings.json: hand-edited / broken `wf_sum` values load as off and keep every other
//!   option.

use super::*;
use crate::loader::LoadSource;
use crate::settings::Settings;
use crate::wave_view::{remember_wf_sum, remembered_wf_sum};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

fn app() -> SaApp {
    SaApp::with_context(egui::Context::default(), None, Default::default())
}

/// One app frame with `events`; the time keeps running between calls (double-click logic).
fn frame_ev(a: &mut SaApp, events: Vec<egui::Event>) {
    let ctx = a.ctx.clone();
    let t = ctx.input(|i| i.time) + 0.05;
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1400.0, 900.0),
        )),
        time: Some(t),
        events,
        ..Default::default()
    };
    let mut f = eframe::Frame::_new_kittest();
    let out = ctx.run_ui(input, |ui| eframe::App::ui(a, ui, &mut f));
    out.drop_without_applying_deltas();
}

fn frames(a: &mut SaApp, n: usize) {
    for _ in 0..n {
        frame_ev(a, Vec::new());
    }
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
        std::thread::sleep(Duration::from_millis(3));
    }
}

fn fsk_wav(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-w10t-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let x = sa_gen::fsk(&sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1600.0,
        shift: 200.0,
        levels: 2,
        baud: 100.0,
        len: 16_000,
        amp: 0.5,
        complex: false,
        seed: 5,
    });
    let path = d.join(name);
    sa_io::write_wav_file(&path, &x, SR, sa_io::WavSampleFormat::Float32).unwrap();
    path
}

fn open(a: &mut SaApp, path: &Path) -> DocId {
    let n = a.graph.len();
    a.start_load(path.to_path_buf(), LoadSource::Wav(ChannelSelection::LEFT));
    pump(a, "open", |a| a.graph.len() == n + 1);
    *a.graph.ids().last().unwrap()
}

fn phase_detector(a: &mut SaApp, doc: DocId) -> DocId {
    a.graph.get_mut(doc).unwrap().selection = Selection::default().with_freq(1300.0, 1900.0);
    let n = a.graph.len();
    a.handle_action(doc, ViewAction::Op(Operation::new(OpKind::PhaseDetector)));
    pump(a, "phase detector", |a| a.graph.len() == n + 1);
    *a.graph.ids().last().unwrap()
}

fn run_op(a: &mut SaApp, src: DocId, kind: OpKind, open_as: OpenAs) -> DocId {
    let n = a.graph.len();
    a.start_op(src, Operation::new(kind), open_as);
    pump(a, "op", |a| a.graph.len() == n + 1);
    *a.graph.ids().last().unwrap()
}

fn wf(a: &SaApp, id: DocId) -> &crate::wave_view::WaveView {
    a.views[&id].wave.as_ref().expect("WF window")
}

/// Toggle `Sum` of the WF of `id` as its check box does (the box itself is clicked in
/// `wave_view::tests::w10_new_windows_take_the_last_sum_state`; the app turns the tour anchors
/// off outside a tour, so the box cannot be located here), then let the app run a few frames.
fn click_sum(a: &mut SaApp, id: DocId) {
    frames(a, 2);
    let ctx = a.ctx.clone();
    let w = a.views.get_mut(&id).unwrap().wave.as_mut().unwrap();
    w.sum = !w.sum;
    remember_wf_sum(&ctx, w.sum);
    frames(a, 2);
}

#[test]
fn w10t_sum_follows_the_last_click_into_new_signal_windows_not_acf() {
    let mut a = app();
    let doc = open(&mut a, &fsk_wav("a.wav"));
    let pd1 = phase_detector(&mut a, doc);
    a.show_wave(pd1, false);
    frames(&mut a, 3);
    assert!(!wf(&a, pd1).sum, "off by default");
    assert!(!a.settings.wf_sum);
    // Checked by hand in the first phase-detector WF.
    click_sum(&mut a, pd1);
    assert!(remembered_wf_sum(&a.ctx));
    assert!(a.settings.wf_sum, "written to the settings");
    // The next phase-detector run.
    let pd2 = phase_detector(&mut a, doc);
    a.show_wave(pd2, false);
    frames(&mut a, 3);
    assert!(wf(&a, pd2).sum, "next phase-detector WF: Sum on");
    // The WF of the file itself (the sonogram's WaveForm, as from the FSK dem's WF button).
    a.handle_action(doc, ViewAction::OpenWave);
    frames(&mut a, 3);
    assert!(wf(&a, doc).sum, "the file's WF: Sum on");
    // A Copy (of the first second) opened as a WF.
    a.graph.get_mut(doc).unwrap().selection = Selection::default().with_time(0, 8000);
    let copy = run_op(&mut a, doc, OpKind::Copy, OpenAs::Wave);
    frames(&mut a, 3);
    assert!(wf(&a, copy).sum, "a Copy opened as WF: Sum on");
    // An ACF (lag) window: never Sum, and the memory stays on.
    let acf = run_op(&mut a, doc, OpKind::Acf, OpenAs::Lag);
    frames(&mut a, 3);
    assert!(!wf(&a, acf).sum, "ACF: no Sum");
    assert!(remembered_wf_sum(&a.ctx) && a.settings.wf_sum);
    // Unchecked by hand in pd2: new windows off, pd1 keeps its Sum, the settings follow.
    a.show_wave(pd2, false);
    click_sum(&mut a, pd2);
    assert!(!remembered_wf_sum(&a.ctx));
    assert!(!a.settings.wf_sum, "the settings follow the uncheck");
    assert!(
        wf(&a, pd1).sum && wf(&a, doc).sum,
        "open windows keep theirs"
    );
    let pd3 = phase_detector(&mut a, doc);
    a.show_wave(pd3, false);
    frames(&mut a, 3);
    assert!(!wf(&a, pd3).sum, "after the uncheck: off");
    assert!(a.errors.is_empty(), "{:?}", a.errors);
}

/// A session restores each WF's own Sum, whatever the memory, and changes neither the memory
/// nor the settings; a WF opened afterwards follows the memory.
#[test]
fn w10t_session_keeps_its_own_sum_and_leaves_the_memory() {
    for (session_sum, memory) in [(false, true), (true, false)] {
        let mut a = app();
        let doc = open(&mut a, &fsk_wav(&format!("s{session_sum}.wav")));
        let pd = phase_detector(&mut a, doc);
        a.show_wave(pd, false);
        frames(&mut a, 3);
        a.views.get_mut(&pd).unwrap().wave.as_mut().unwrap().sum = session_sum;
        frames(&mut a, 1);
        let s = a.session_snapshot();
        let choices: Vec<_> = s
            .sources
            .iter()
            .map(|x| sa_session::SourceChoice::Use(x.path.clone()))
            .collect();

        let mut b = app();
        b.settings.wf_sum = memory;
        b.apply_remembered_filters();
        frames(&mut b, 1);
        b.restore_session(s, choices);
        pump(&mut b, "restore", |b| b.graph.len() == 2);
        frames(&mut b, 4);
        let ids: Vec<DocId> = b.graph.ids();
        let restored = ids
            .iter()
            .copied()
            .find(|id| b.views.get(id).and_then(|v| v.wave.as_ref()).is_some())
            .expect("the restored phase-detector WF");
        assert_eq!(
            wf(&b, restored).sum,
            session_sum,
            "session Sum {session_sum}, memory {memory}"
        );
        assert_eq!(remembered_wf_sum(&b.ctx), memory, "memory unchanged");
        assert_eq!(b.settings.wf_sum, memory, "settings unchanged");
        // A new WF after the restore follows the memory.
        let src = ids
            .iter()
            .copied()
            .find(|id| *id != restored)
            .expect("the source");
        let pd2 = phase_detector(&mut b, src);
        b.show_wave(pd2, false);
        frames(&mut b, 3);
        assert_eq!(wf(&b, pd2).sum, memory, "new WF after the restore");
        assert!(b.errors.is_empty(), "{:?}", b.errors);
    }
}

/// Hand-edited settings: any `wf_sum` that is not a boolean loads as off, and the other
/// options of the file survive it.
#[test]
fn w10t_broken_wf_sum_values_load_off_and_keep_the_rest() {
    let dir = std::env::temp_dir().join(format!("sa-w10t-settings-{}", std::process::id()));
    let f = dir.join("settings.json");
    let good = Settings {
        show_tooltips: true,
        show_scales: false,
        wf_sum: true,
        ..Settings::default()
    };
    good.save_to(&f).unwrap();
    let text = std::fs::read_to_string(&f).unwrap();
    assert!(text.contains(r#""wf_sum": true"#), "{text}");
    for bad in [
        "null", "1", "0", "\"true\"", "\"on\"", "{}", "[true]", "1.5",
    ] {
        let edited = text.replace(r#""wf_sum": true"#, &format!(r#""wf_sum": {bad}"#));
        assert_ne!(edited, text);
        std::fs::write(&f, &edited).unwrap();
        let s = Settings::load_from(&f);
        assert!(!s.wf_sum, "{bad}: off");
        assert_eq!(
            Settings {
                wf_sum: true,
                ..s.clone()
            },
            good,
            "{bad}: the other options kept"
        );
    }
    // The key missing (a file from 0.13.x) and the key present as false.
    let edited = text.replace(r#""wf_sum": true,"#, "");
    std::fs::write(&f, &edited).unwrap();
    assert!(!Settings::load_from(&f).wf_sum);
    assert!(Settings::load_from(&f).show_tooltips);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The memory starts off in a fresh app (and so in screenshot mode, which never reads the
/// user's settings), and setting it does not change a WF opened before.
#[test]
fn w10t_fresh_app_starts_off_and_open_windows_keep_their_state() {
    let mut a = app();
    assert!(!a.settings.wf_sum && !remembered_wf_sum(&a.ctx));
    let doc = open(&mut a, &fsk_wav("f.wav"));
    a.handle_action(doc, ViewAction::OpenWave);
    frames(&mut a, 3);
    assert!(!wf(&a, doc).sum);
    remember_wf_sum(&a.ctx, true);
    frames(&mut a, 3);
    assert!(!wf(&a, doc).sum, "an open window keeps its state");
    assert!(a.settings.wf_sum);
}
