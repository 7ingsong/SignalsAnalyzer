//! Tester D-2 / D-3 / GitHub #43 in the FSK dem window (driven through `FskWin::ui`), beyond
//! `d2_track_tests.rs`:
//! * stepping the Br toward the truth with the phase only raises the eye contrast and clears
//!   the "Eye nearly closed … check Br" line of the text panel;
//! * a session with Track on and manual colour levels survives a JSON round trip, without
//!   touching the remembered Track of new windows; a session saved before Track existed
//!   opens with Track off even when new windows open with it;
//! * the colour strip: a double-click goes back to Auto; it is drawn only in the Levels
//!   display;
//! * rapid real Br changes (no fake job): never more than one job running plus one draining,
//!   the result is of the last Br; a cancelled demodulation ends as `Cancelled`, not as an
//!   error;
//! * real record (`SA_TEST_BAUDOT`, ignored): an async ITA-2 FSK record, channel L, phase
//!   detector 1150…1850 Hz on 100…220 s: at 50.00 Bd the eye is closed (not locked, contrast
//!   < 0.1), at 50.09 Bd locked (contrast ≥ 0.15).

use super::*;
use crate::ui_kit::harness::Harness;
use sa_analysis::ops::{OpKind, Operation};
use sa_jobs::JobOutcome;
use std::time::{Duration, Instant};

const BR: f64 = 100.0;

/// FSK-2 (shift 200 Hz, 100 Bd, 4 s at 8 kHz) after the phase detector, with its parameters.
fn fsk2_pd(secs: f64) -> (Signal, SignalParams) {
    let sr = 8000.0;
    let p = sa_gen::FskParams {
        sample_rate: sr,
        carrier: 1500.0,
        shift: 200.0,
        levels: 2,
        baud: BR,
        len: (secs * sr) as usize,
        amp: 0.5,
        complex: false,
        seed: 23,
    };
    let sig = Signal::new(sa_gen::fsk(&p), sr, "fsk2");
    let sel = Selection::default().with_freq(1200.0, 1800.0);
    let d = Operation::new(OpKind::PhaseDetector)
        .apply(&sig, &sel, &SignalParams::default(), &sa_dsp::no_progress)
        .expect("phase detector");
    (d.signal, d.params)
}

fn window(id: u64, s: &Signal, params: &SignalParams, br: f64) -> FskWin {
    let mut w = FskWin::new(
        id,
        DocId(1),
        "t",
        s.clone(),
        Selection::default(),
        params,
        &Shared::default(),
        2,
        Some((1400.0, 1600.0)),
    );
    w.params.br = br;
    w
}

fn frame(h: &mut Harness, w: &mut FskWin, ev: Vec<egui::Event>) {
    h.frame(ev, &mut |ui: &mut egui::Ui| {
        let _ = w.ui(ui, &SignalParams::default(), &Selection::default());
    });
}

fn settle(h: &mut Harness, w: &mut FskWin) {
    let t0 = Instant::now();
    loop {
        frame(h, w, Vec::new());
        if w.is_settled() {
            frame(h, w, Vec::new());
            if w.is_settled() {
                return;
            }
        }
        assert!(t0.elapsed() < Duration::from_secs(120), "not settled");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn result(w: &FskWin) -> &FskDemodResult {
    w.result.as_deref().expect("a result")
}

/// D-2 as in SA: from 0.3 % off, stepping the Br toward the truth (0.3 → 0.2 → 0.1 → 0.05 →
/// 0 %, 12…0 symbols of drift over 4 s) raises the eye contrast at every step; while the eye
/// is closed the text panel says "Eye nearly closed (contrast …): check Br", at the right Br
/// it does not; the result keeps the entered Br (no estimation) and its phase-only mode.
#[test]
fn stepping_the_br_toward_the_truth_opens_the_eye() {
    let (s, params) = fsk2_pd(4.0);
    let mut h = Harness::new();
    let mut w = window(1, &s, &params, BR * 1.003);
    settle(&mut h, &mut w);
    assert!(!w.params.track);
    let mut prev = -1.0;
    for rel in [0.003, 0.002, 0.001, 0.0005, 0.0] {
        let br = ((BR * (1.0 + rel)) * 1e5).round() / 1e5;
        w.apply_kv("br", &format!("{br}"));
        settle(&mut h, &mut w);
        let r = result(&w);
        assert_eq!(r.params.timing_mode(), demod::TimingMode::Phase);
        assert_eq!(r.timing.br_tracked, br);
        let c = r.timing.eye_contrast.unwrap();
        eprintln!("Br {br}: contrast {c:.3}, locked {}", r.timing.locked);
        assert!(c > prev, "Br {br}: contrast {c} after {prev}");
        prev = c;
        let warn = w.header().contains("Eye nearly closed");
        assert_eq!(warn, !r.timing.locked, "{}", w.header());
        if rel >= 0.002 {
            assert!(warn, "Br {br}: {}", w.header());
        }
        if rel == 0.0 {
            assert!(r.timing.locked && c > 0.3, "right Br: {c}");
            assert!(!warn);
        }
    }
}

/// E-5 with D-2 / #43: Track on, manual colour levels and a palette survive a JSON round
/// trip of the session; restoring it neither reads nor changes the remembered Track of new
/// windows (off here), and the restored window demodulates in Track mode. A session saved
/// before Track existed (no `track` field) opens with Track off even when new windows would
/// open with it.
#[test]
fn session_round_trip_with_track_and_colour_levels() {
    let (s, params) = fsk2_pd(2.0);
    let mut h = Harness::new();
    let mut w = window(1, &s, &params, BR);
    settle(&mut h, &mut w);
    w.set_track(true);
    w.lv_auto = false;
    w.lv_map = LevelMap {
        top_db: 12.5,
        range_db: 9.0,
        alc: false,
    };
    w.lv_palette = Palette::Inferno;
    let text = serde_json::to_string(&w.session_state()).unwrap();
    let st: FskState = serde_json::from_str(&text).unwrap();
    assert!(!remembered_fsk_track(&h.ctx));
    let mut w2 = window(2, &s, &params, 77.0);
    w2.restore_session(&st);
    settle(&mut h, &mut w2);
    assert!(w2.params.track && w2.params.auto_phase);
    assert!(!w2.lv_auto);
    assert_eq!(w2.lv_map, w.lv_map);
    assert_eq!(w2.lv_palette, Palette::Inferno);
    assert_eq!(result(&w2).params.timing_mode(), demod::TimingMode::Track);
    assert!(w2.tracked_br().is_some());
    assert!(
        !remembered_fsk_track(&h.ctx),
        "a restored session does not change the memory"
    );
    // A session from before Track: new windows open with Track, the session without it.
    remember_fsk_track(&h.ctx, true);
    let mut v = serde_json::to_value(&st).unwrap();
    v["params"].as_object_mut().unwrap().remove("track");
    let old: FskState = serde_json::from_value(v).unwrap();
    let mut w3 = window(3, &s, &params, BR);
    w3.restore_session(&old);
    settle(&mut h, &mut w3);
    assert!(!w3.params.track, "the old session's Track is off");
    assert_eq!(result(&w3).params.timing_mode(), demod::TimingMode::Phase);
    assert!(remembered_fsk_track(&h.ctx), "the memory stays");
    // A new window (no session) takes the memory.
    let mut w4 = window(4, &s, &params, BR);
    frame(&mut h, &mut w4, Vec::new());
    assert!(w4.params.track);
}

/// GitHub #43: a double-click on the colour strip goes back to Auto (as on the sonogram); the
/// strip is drawn only in the Levels display.
#[test]
fn colour_strip_double_click_and_displays() {
    let (s, params) = fsk2_pd(2.0);
    let mut h = Harness::new();
    let mut w = window(1, &s, &params, BR);
    settle(&mut h, &mut w);
    let c = w.lv_counts.clone().expect("counts");
    w.lv_auto = false;
    w.lv_map = LevelMap {
        top_db: 30.0,
        range_db: 6.0,
        alc: false,
    };
    frame(&mut h, &mut w, Vec::new());
    assert!(!w.lv_auto);
    let rect = w.strip_rect;
    let p = Pos2::new(rect.center().x, rect.bottom() - 30.0);
    let btn = |pressed| egui::Event::PointerButton {
        pos: p,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    frame(&mut h, &mut w, vec![egui::Event::PointerMoved(p)]);
    for pressed in [true, false, true, false] {
        frame(&mut h, &mut w, vec![btn(pressed)]);
    }
    frame(&mut h, &mut w, Vec::new());
    assert!(w.lv_auto, "double-click: Auto");
    assert_eq!(w.lv_map, auto_level_map(&c.counts));
    // Other displays: no strip.
    for (d, name) in [
        (FskDisplay::Eye, "eye"),
        (FskDisplay::Trace, "trace"),
        (FskDisplay::Histogram, "hist"),
    ] {
        w.apply_kv("display", name);
        assert_eq!(w.display, d);
        settle(&mut h, &mut w);
        w.strip_rect = Rect::NOTHING;
        frame(&mut h, &mut w, Vec::new());
        assert_eq!(w.strip_rect, Rect::NOTHING, "{name}: strip drawn");
    }
    w.apply_kv("display", "levels");
    settle(&mut h, &mut w);
    frame(&mut h, &mut w, Vec::new());
    assert!(w.strip_rect.width() > 10.0, "Levels: strip drawn");
}

/// D-1 / D-2: rapid real Br changes (one per frame, as a dragged field or a run of arrow
/// clicks) on a long record: at most one job runs and at most one cancelled job drains at any
/// frame; the latest Br's result arrives, without an error.
#[test]
fn rapid_real_br_changes_keep_one_job_in_flight() {
    let (s, params) = fsk2_pd(60.0);
    let mut h = Harness::new();
    let mut w = window(1, &s, &params, BR);
    w.set_track(true); // the slower timing: more overlap
    settle(&mut h, &mut w);
    let starts0 = w.starts;
    let mut br = BR;
    let mut drained_seen = false;
    for _ in 0..40 {
        br = ((br + 0.00137) * 1e5).round() / 1e5;
        w.apply_kv("br", &format!("{br}"));
        frame(&mut h, &mut w, Vec::new());
        drained_seen |= w.stale_job.is_some();
        assert!(
            !(w.job.is_some() && w.stale_job.is_some()),
            "a job started while a cancelled one drains"
        );
    }
    settle(&mut h, &mut w);
    let started = w.starts - starts0;
    eprintln!("40 Br changes: {started} jobs started, a cancelled job drained: {drained_seen}");
    assert!(started <= 40);
    assert_eq!(result(&w).params.br, br, "the result is of the last Br");
    assert!(w.error.is_none(), "{:?}", w.error);
}

/// A cancelled demodulation (the Br changed while it ran) ends as `Cancelled` — not as an
/// error or a result — and the window shows no error.
#[test]
fn cancelled_demodulation_ends_as_cancelled() {
    let (s, params) = fsk2_pd(120.0);
    let mut h = Harness::new();
    let mut w = window(1, &s, &params, BR);
    w.set_track(true);
    frame(&mut h, &mut w, Vec::new());
    assert!(w.job.is_some(), "the first frame starts the job");
    w.apply_kv("br", "100.01");
    frame(&mut h, &mut w, Vec::new());
    let Some(mut stale) = w.stale_job.take() else {
        // The job ended within one frame: nothing to check on this machine.
        eprintln!("the demodulation finished before the cancel: skipped");
        return;
    };
    assert!(stale.is_cancel_requested());
    let t0 = Instant::now();
    while !stale.is_finished() {
        assert!(
            t0.elapsed() < Duration::from_secs(60),
            "cancel not observed"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    let o = stale.take_result().expect("an outcome");
    assert!(matches!(o, JobOutcome::Cancelled), "{o:?}");
    settle(&mut h, &mut w);
    assert!(w.error.is_none(), "{:?}", w.error);
    assert_eq!(result(&w).params.br, 100.01);
}

/// The ITA-2 Baudot record (`SA_TEST_BAUDOT`, local only): channel L, the phase detector over
/// 1150…1850 Hz on 100…220 s, FSK-2 dem with the automatic phase (no Track): at 50.00 Bd the
/// eye is closed ("check Br"), at 50.09 Bd it is open (locked). The record is asynchronous
/// (start / stop bits): two phases half a symbol apart fit; the phase is not pinned.
#[test]
#[ignore = "needs the Baudot record: SA_TEST_BAUDOT=<path>"]
fn baudot_record_wrong_br_is_visible() {
    let Ok(path) = std::env::var("SA_TEST_BAUDOT") else {
        eprintln!("SA_TEST_BAUDOT not set: skipped");
        return;
    };
    let wav = sa_io::WavFile::open(&path).unwrap();
    let sr = f64::from(wav.format().sample_rate);
    let (t0, t1) = (100.0f64, 220.0f64);
    let x = wav
        .read_range(
            sa_io::ChannelSelection::Single(0),
            (t0 * sr) as u64,
            ((t1 - t0) * sr) as u64,
        )
        .unwrap();
    let sig = Signal::new(x, sr, "baudot");
    let d = Operation::new(OpKind::PhaseDetector)
        .apply(
            &sig,
            &Selection::default().with_freq(1150.0, 1850.0),
            &SignalParams::default(),
            &sa_dsp::no_progress,
        )
        .unwrap();
    let mut h = Harness::new();
    let mut w = FskWin::new(
        1,
        DocId(1),
        "baudot",
        d.signal.clone(),
        Selection::default(),
        &d.params,
        &Shared::default(),
        2,
        None,
    );
    let mut seen = Vec::new();
    for br in [50.0, 50.09] {
        w.params.br = br;
        w.dirty = true;
        settle(&mut h, &mut w);
        let r = result(&w);
        assert_eq!(r.params.timing_mode(), demod::TimingMode::Phase);
        let c = r.timing.eye_contrast.unwrap();
        eprintln!(
            "Baudot Br {br}: contrast {c:.3}, locked {}, phase {:.3}, markers {:.1} / {:.1}",
            r.timing.locked, r.timing.phase, r.lines[0], r.lines[1]
        );
        seen.push((c, r.timing.locked, w.header().contains("Eye nearly closed")));
    }
    let ((c0, l0, warn0), (c1, l1, warn1)) = (seen[0], seen[1]);
    assert!(
        !l0 && c0 < 0.1 && warn0,
        "50.00: contrast {c0}, locked {l0}"
    );
    assert!(
        l1 && c1 >= 0.15 && !warn1,
        "50.09: contrast {c1}, locked {l1}"
    );
}
