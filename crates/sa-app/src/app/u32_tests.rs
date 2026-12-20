//! U-32 (GitHub #29) through the whole app: the last used filter row of the WaveForm window
//! (LPF / RRC, values, α, cycles) carries over to the WaveForm of the next phase-detector
//! run and of another document, and is kept in the settings (written when it changes, read
//! at start); the FSK dem's input filter group likewise.

use super::*;
use crate::fsk_view::{FskFilterMemory, remember_fsk_filter, remembered_fsk_filter};
use crate::loader::LoadSource;
use crate::wave_view::{WfFilter, WfFilterMemory, remember_wf_filter, remembered_wf_filter};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

fn app() -> SaApp {
    SaApp::with_context(egui::Context::default(), None, Default::default())
}

fn frames(a: &mut SaApp, n: usize) {
    for i in 0..n {
        let ctx = a.ctx.clone();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1400.0, 900.0),
            )),
            time: Some(i as f64 * 0.03),
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let out = ctx.run_ui(input, |ui| eframe::App::ui(a, ui, &mut f));
        out.drop_without_applying_deltas();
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

/// FSK-2, 100 Bd, tones 1500 / 1700 Hz, 2 s.
fn fsk_wav(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u32-{name}-{}", std::process::id()));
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
        seed: 3,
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

/// Phase detector (17) on the band of the tones; the id of its result.
fn phase_detector(a: &mut SaApp, doc: DocId) -> DocId {
    a.graph.get_mut(doc).unwrap().selection = Selection::default().with_freq(1300.0, 1900.0);
    let n = a.graph.len();
    a.handle_action(doc, ViewAction::Op(Operation::new(OpKind::PhaseDetector)));
    pump(a, "phase detector", |a| a.graph.len() == n + 1);
    *a.graph.ids().last().unwrap()
}

fn wf_memory(a: &SaApp, id: DocId) -> WfFilterMemory {
    a.views[&id].wave.as_ref().unwrap().filter_memory()
}

#[test]
fn wf_filter_row_carries_over_to_the_next_run_and_into_the_settings() {
    let mut a = app();
    let doc = open(&mut a, &fsk_wav("a.wav"));
    let pd1 = phase_detector(&mut a, doc);
    a.show_wave(pd1, false);
    frames(&mut a, 3);
    assert_eq!(a.settings.wf_filter, None, "nothing used yet");
    // The user switches the first WaveForm to RRC with Br 100 and α 0.35 (the window
    // remembers what its controls set).
    let m = WfFilterMemory {
        filter: WfFilter::Rrc,
        lpf_fc: 150.0,
        lpf_cycles: 2,
        rrc_br: 100.0,
        rrc_alpha: 0.35,
    };
    remember_wf_filter(&a.ctx, Some(m));
    frames(&mut a, 2);
    assert_eq!(a.settings.wf_filter, Some(m), "kept in the settings");
    // The phase detector again: its WaveForm starts with the last used row.
    let pd2 = phase_detector(&mut a, doc);
    assert_ne!(pd1, pd2);
    a.show_wave(pd2, false);
    frames(&mut a, 3);
    assert_eq!(wf_memory(&a, pd2), m);
    // Another document too.
    let doc2 = open(&mut a, &fsk_wav("b.wav"));
    let pd3 = phase_detector(&mut a, doc2);
    a.show_wave(pd3, false);
    frames(&mut a, 3);
    assert_eq!(wf_memory(&a, pd3), m);
    assert!(a.errors.is_empty(), "{:?}", a.errors);
}

/// A restart: the settings read at start give the windows their remembered rows.
#[test]
fn remembered_rows_come_from_the_settings_at_start() {
    let mut a = app();
    assert_eq!(remembered_wf_filter(&a.ctx), None);
    assert_eq!(remembered_fsk_filter(&a.ctx), None);
    let wf = WfFilterMemory {
        filter: WfFilter::Lpf,
        lpf_fc: 42.0,
        lpf_cycles: 3,
        rrc_br: 75.0,
        rrc_alpha: 0.5,
    };
    let fsk = FskFilterMemory {
        rrc: true,
        value: Some(75.0),
        alpha: 0.4,
    };
    a.settings.wf_filter = Some(wf);
    a.settings.fsk_filter = Some(fsk);
    a.apply_remembered_filters();
    assert_eq!(remembered_wf_filter(&a.ctx), Some(wf));
    assert_eq!(remembered_fsk_filter(&a.ctx), Some(fsk));
    let doc = open(&mut a, &fsk_wav("c.wav"));
    let pd = phase_detector(&mut a, doc);
    a.show_wave(pd, false);
    frames(&mut a, 3);
    assert_eq!(wf_memory(&a, pd), wf);
    // An FSK dem change is written back to the settings.
    let fsk2 = FskFilterMemory { value: None, ..fsk };
    remember_fsk_filter(&a.ctx, Some(fsk2));
    frames(&mut a, 1);
    assert_eq!(a.settings.fsk_filter, Some(fsk2));
    assert_eq!(a.settings.wf_filter, Some(wf));
}

/// One frame of the app with `events` (pointer presses).
fn frame_with(a: &mut SaApp, events: Vec<egui::Event>) {
    let ctx = a.ctx.clone();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1400.0, 900.0),
        )),
        events,
        ..Default::default()
    };
    let mut f = eframe::Frame::_new_kittest();
    let out = ctx.run_ui(input, |ui| eframe::App::ui(a, ui, &mut f));
    out.drop_without_applying_deltas();
}

/// A slider drag changes the remembered row every frame: the settings take it only when the
/// pointer is released (one write, not one per frame).
#[test]
fn settings_take_the_filter_row_after_the_pointer_is_released() {
    let mut a = app();
    frames(&mut a, 1);
    let p = egui::pos2(700.0, 450.0);
    let button = |pressed| egui::Event::PointerButton {
        pos: p,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: Default::default(),
    };
    frame_with(&mut a, vec![egui::Event::PointerMoved(p), button(true)]);
    let mut m = WfFilterMemory {
        filter: WfFilter::Rrc,
        lpf_fc: 100.0,
        lpf_cycles: 2,
        rrc_br: 50.0,
        rrc_alpha: 0.35,
    };
    for br in [60.0, 70.0, 80.0] {
        m.rrc_br = br;
        remember_wf_filter(&a.ctx, Some(m));
        frame_with(&mut a, Vec::new());
        assert_eq!(
            a.settings.wf_filter, None,
            "pointer down: not yet written ({br})"
        );
    }
    frame_with(&mut a, vec![button(false)]);
    frame_with(&mut a, Vec::new());
    assert_eq!(a.settings.wf_filter, Some(m), "written after the release");
}

/// W-10 (GitHub #42): the `Sum` state set in a WF window is written to the settings, and the
/// settings read at start give it to the new WaveForm windows.
#[test]
fn wf_sum_goes_to_the_settings_and_back() {
    let mut a = app();
    frames(&mut a, 1);
    assert!(!a.settings.wf_sum);
    crate::wave_view::remember_wf_sum(&a.ctx, true);
    frames(&mut a, 1);
    assert!(a.settings.wf_sum, "kept in the settings");
    // A restart with Sum on: the next phase-detector WaveForm opens with it.
    let mut b = app();
    b.settings.wf_sum = true;
    b.apply_remembered_filters();
    assert!(crate::wave_view::remembered_wf_sum(&b.ctx));
    let doc = open(&mut b, &fsk_wav("w10.wav"));
    let pd = phase_detector(&mut b, doc);
    b.show_wave(pd, false);
    frames(&mut b, 3);
    assert!(b.views[&pd].wave.as_ref().unwrap().sum);
    assert!(b.errors.is_empty(), "{:?}", b.errors);
}

/// D-2: the FSK dem's `Track` state remembered by a window is written to the settings, and
/// the settings read at start give it to the next windows.
#[test]
fn fsk_track_goes_to_the_settings_and_back() {
    let mut a = app();
    frames(&mut a, 1);
    assert!(!a.settings.fsk_track);
    crate::fsk_view::remember_fsk_track(&a.ctx, true);
    frames(&mut a, 1);
    assert!(a.settings.fsk_track, "kept in the settings");
    let mut b = app();
    b.settings.fsk_track = true;
    b.apply_remembered_filters();
    assert!(crate::fsk_view::remembered_fsk_track(&b.ctx));
    let c = app();
    c.apply_remembered_filters();
    assert!(
        !crate::fsk_view::remembered_fsk_track(&c.ctx),
        "off by default"
    );
}
