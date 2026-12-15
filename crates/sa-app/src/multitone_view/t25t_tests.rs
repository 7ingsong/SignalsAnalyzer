//! T-25 tester tests of the Multitone grid window: CSV export content (levels and the tone
//! histogram), Stop in the middle of a running job, errors (too-short selection, bad range)
//! and recovery, silence, and drawing the window (matrix on/off and levels, cursor, both
//! histograms) without a panic.

use super::*;
use std::time::{Duration, Instant};

fn grid_signal(secs: f64) -> Signal {
    let p = sa_gen::MultitoneGridParams::example(secs);
    Signal::new(
        sa_gen::add_awgn(&sa_gen::multitone_grid(&p), 25.0, 5),
        p.sample_rate,
        "mt",
    )
}

fn wait(w: &mut MultitoneWin) {
    let t0 = Instant::now();
    while !w.is_settled() {
        assert!(t0.elapsed() < Duration::from_secs(120), "multitone job");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn export(w: &mut MultitoneWin, what: Export) -> crate::export::CsvRequest {
    let ctx = egui::Context::default();
    w.start_export(what);
    let t0 = Instant::now();
    while w.export.is_some() {
        w.poll_export(&ctx);
        assert!(t0.elapsed() < Duration::from_secs(60), "export job");
        std::thread::sleep(Duration::from_millis(5));
    }
    let mut q = crate::export::take_csv_requests(&ctx);
    assert_eq!(q.len(), 1);
    q.pop().unwrap()
}

/// Levels and tone-histogram exports: names, headers (0.001 Hz), row counts, values.
#[test]
fn export_levels_and_tone_histogram_content() {
    let mut w = MultitoneWin::new(11, DocId(1), "mt", grid_signal(3.0), Selection::default());
    wait(&mut w);
    let r = w.result.clone().expect("result");
    assert!(r.confident, "{}", r.verdict_text());
    let nc = r.columns();
    let q = export(&mut w, Export::Levels);
    assert_eq!(q.name, "multitone_levels");
    let lines: Vec<&str> = q.csv.lines().collect();
    assert_eq!(lines.len(), r.symbols + 1);
    let head: Vec<&str> = lines[0].split(',').collect();
    assert_eq!(&head[..2], &["symbol", "time_s"]);
    assert_eq!(head.len(), nc + 2);
    for (h, f) in head[2..].iter().zip(&r.tone_freqs) {
        assert_eq!(*h, format!("{f:.3}"));
    }
    for (k, line) in lines[1..].iter().enumerate() {
        for (c, v) in line.split(',').skip(2).enumerate() {
            let x: f64 = v.parse().unwrap();
            assert!(
                (x - f64::from(r.levels_db[k * nc + c])).abs() < 0.01,
                "{k},{c}"
            );
        }
    }
    let q = export(&mut w, Export::Tones);
    assert_eq!(q.name, "multitone_tones");
    let lines: Vec<&str> = q.csv.lines().collect();
    assert_eq!(lines[0], "freq_hz,count,fraction");
    assert_eq!(lines.len(), nc + 1);
    let sum: usize = lines[1..]
        .iter()
        .map(|l| l.split(',').nth(1).unwrap().parse::<usize>().unwrap())
        .sum();
    assert_eq!(sum, r.on.iter().filter(|&&b| b).count());
}

/// Stop while the job is running (after it reported progress): no result, no error, the
/// window is settled; Start (a restored run) works afterwards. Stopping a re-run keeps the
/// previous result.
#[test]
fn stop_mid_job_then_run_again() {
    let mut w = MultitoneWin::new(12, DocId(1), "mt", grid_signal(8.0), Selection::default());
    let t0 = Instant::now();
    while w.job.as_ref().is_some_and(|j| j.progress() <= 0.0) {
        assert!(t0.elapsed() < Duration::from_secs(30), "no progress");
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(!w.is_settled(), "finished before Stop");
    w.stop();
    assert!(w.is_settled());
    assert!(w.result().is_none() && w.error().is_none());
    let st = w.session_state();
    w.restore_session(&st);
    wait(&mut w);
    let br = w.result().expect("result after the re-run").br;
    assert!((br / (11025.0 / 234.0) - 1.0).abs() < 2e-4, "Br {br}");
    w.restore_session(&st);
    w.stop();
    assert!(w.is_settled());
    assert_eq!(w.result().map(|r| r.br), Some(br), "previous result kept");
}

/// A too-short selection and a bad T range are shown as errors; a good run clears them.
#[test]
fn errors_and_recovery() {
    let sig = grid_signal(3.0);
    let mut w = MultitoneWin::new(
        13,
        DocId(1),
        "mt",
        sig,
        Selection::default().with_time(1000, 1100),
    );
    wait(&mut w);
    let e = w.error().expect("error").to_string();
    assert!(e.contains("too short"), "{e}");
    assert!(w.result().is_none());
    let mut st = w.session_state();
    st.sel = Selection::default();
    st.params.t_min_s = 0.05;
    st.params.t_max_s = 0.01;
    w.restore_session(&st);
    wait(&mut w);
    assert!(
        w.error().is_some_and(|e| e.contains("T min")),
        "{:?}",
        w.error()
    );
    st.params = MultitoneParams::default();
    w.restore_session(&st);
    wait(&mut w);
    assert!(w.error().is_none(), "{:?}", w.error());
    assert!(w.result().is_some_and(|r| r.confident));
}

/// Silence: a Silence result (no error); its summary is the verdict line only.
#[test]
fn silence_result() {
    let s = Signal::new(sa_core::Samples::from(vec![0.0f32; 22050]), 11025.0, "z");
    let mut w = MultitoneWin::new(14, DocId(1), "z", s, Selection::default());
    wait(&mut w);
    assert!(w.error().is_none());
    let r = w.result().expect("result");
    assert_eq!(r.verdict, multitone::Verdict::Silence);
    assert_eq!(summary(r, 11025.0).len(), 1);
}

/// Drawing the window with a result: matrix (on/off, then levels), cursor, histograms, the
/// toolbar — no panic; the levels texture is rebuilt when Levels changes.
#[test]
fn draws_matrix_levels_and_cursor() {
    let mut w = MultitoneWin::new(15, DocId(1), "mt", grid_signal(2.0), Selection::default());
    wait(&mut w);
    let ctx = egui::Context::default();
    let frame = |w: &mut MultitoneWin| {
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 700.0))),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| w.ui(ui));
        out.textures_delta.clear();
    };
    frame(&mut w);
    assert!(w.tex.as_ref().is_some_and(|(l, _)| !*l), "on/off texture");
    w.levels = true;
    w.tex = None;
    w.cursor = Some((3, 2));
    w.view = Some((1.5, 20.0));
    frame(&mut w);
    assert!(w.tex.as_ref().is_some_and(|(l, _)| *l), "levels texture");
    assert!(w.result().is_some(), "result kept after drawing");
}

/// The window's content stays inside the screen at a normal and a narrow width: the hint
/// line under the matrix used to be laid out beside it and push the histograms out (#31).
#[test]
fn content_fits_the_window_width() {
    let mut w = MultitoneWin::new(16, DocId(1), "mt", grid_signal(2.0), Selection::default());
    wait(&mut w);
    let ctx = egui::Context::default();
    for width in [1000.0_f32, 640.0] {
        for cursor in [None, Some((3, 2))] {
            w.cursor = cursor;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 700.0))),
                ..Default::default()
            };
            let mut used = Rect::NOTHING;
            let mut out = ctx.run_ui(input, |ui| {
                w.ui(ui);
                used = ui.min_rect();
            });
            out.textures_delta.clear();
            assert!(
                used.right() <= width + 1.0,
                "content {:.0} pt wide in a {width} pt window (cursor {cursor:?})",
                used.right()
            );
        }
    }
}
