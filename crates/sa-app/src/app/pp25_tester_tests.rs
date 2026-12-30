//! Tester: P-36…P-39 (GitHub #25) through the whole app — the live upper graph of PhasePlane
//! runs as a background job (`PpAction::Preview` → `run_pp_preview` → `set_preview`):
//!
//! * the workflow Auto → parameter change → click → Start (the corrector's spectrum stays
//!   until Mode / N / Blocks change; a click sets the carrier; clicks during Start are
//!   ignored);
//! * LoadFile while a preview job runs: no stale result of the old document is applied;
//! * a too-short V range shows the error without a retry loop.

use super::*;
use crate::loader::{IsdTask, LoadSource};
use sa_analysis::isd_view::{IsdViewSpectrum, ViewMode};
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
                // One more frame: a result may ask for the next graph.
                self.frames(1);
                if self.a.jobs.is_empty() && done(&self.a) {
                    return;
                }
            }
            assert!(
                t0.elapsed() < Duration::from_secs(25),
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

    fn pp(&self) -> &crate::phaseplane_view::PhasePlaneWin {
        self.a.phaseplanes.last().unwrap()
    }

    fn pp_mut(&mut self) -> &mut crate::phaseplane_view::PhasePlaneWin {
        self.a.phaseplanes.last_mut().unwrap()
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-pp25t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn wav(d: &Path, name: &str, c: sa_gen::Constellation, carrier: f64, len: usize) -> PathBuf {
    let p = sa_gen::ShapedParams {
        constellation: c,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier,
        baud: 1200.0,
        len,
        amp: 0.3,
        complex: false,
        seed: 25,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 25.0, 26);
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

/// The strongest line of `v` between display frequencies `lo` and `hi`.
fn line(v: &IsdViewSpectrum, lo: f64, hi: f64) -> f64 {
    let off = v.axis_offset();
    let s = &v.spec;
    let k = (0..s.db.len())
        .filter(|&k| (lo..=hi).contains(&(s.freq(k) + off)))
        .max_by(|&a, &b| s.db[a].total_cmp(&s.db[b]))
        .unwrap();
    s.freq(k) + off
}

fn preview_settled(a: &SaApp) -> bool {
    a.phaseplanes
        .last()
        .is_some_and(|w| w.preview.is_some() && !w.pv_computing)
}

/// Auto → N change → click → Start, as in SA.
#[test]
fn auto_then_change_then_click_then_start() {
    let d = tmp("flow");
    let mut r = Run::new();
    let doc = r.open(&wav(
        &d,
        "q.wav",
        sa_gen::Constellation::Qpsk,
        1800.0,
        48_000,
    ));
    r.a.handle_action(doc, ViewAction::PhasePlane);
    r.frames(1);
    {
        let w = r.pp_mut();
        (w.params.carrier, w.params.br) = (1770.0, 1200.0);
        w.params.n_ary = 4;
        (w.isd.params.am, w.isd.params.xn) = (false, true);
        w.isd.params.degree = 4;
        w.isd.params.blocks = 30;
    }
    r.settle("first graph", |a| {
        preview_settled(a)
            && a.phaseplanes[0].preview.as_ref().unwrap().params.carrier == 1770.0
            && a.phaseplanes[0].preview.as_ref().unwrap().params.mode == ViewMode::Xn(4)
    });
    let win = r.pp().id;
    let v = r.pp().preview.clone().unwrap();
    assert_eq!(v.window, (0, 15_360));
    let l = line(&v, 4.0 * 1770.0 - 3000.0, 4.0 * 1770.0 + 3000.0);
    assert!((l - 7200.0).abs() <= v.spec.df, "X^4 line {l}");

    // Auto (one corrector step): the upper graph shows the corrector's spectrum.
    let mut params = r.pp().isd.params;
    (params.carrier, params.br) = (1800.0, 1200.0);
    params.kind = r.pp().params.kind;
    params.n_ary = 4;
    params.rrc = r.pp().params.rrc;
    r.pp_mut().params.carrier = 1800.0;
    r.a.handle_pp(win, PpAction::Isd(IsdTask::NewStep(params)));
    r.settle("Auto", |a| {
        let w = &a.phaseplanes[0];
        !w.isd.busy && w.isd.view.spectrum.is_some() && preview_settled(a)
    });
    assert!(r.pp().isd.error.is_none(), "{:?}", r.pp().isd.error);
    assert!(
        r.pp().show_corr,
        "the corrector's spectrum is shown after Auto"
    );
    assert_eq!(r.pp().wanted_preview(), None);
    // Frames go by: still the corrector's spectrum, no live job.
    r.frames(3);
    assert!(r.pp().show_corr);
    assert!(
        !r.a.jobs
            .iter()
            .any(|j| j.win == Some((win, WinJob::PpPreview))),
        "no live graph job while the corrector's spectrum is shown"
    );
    // The carrier alone is not one of the controls: the corrector's spectrum stays.
    r.pp_mut().params.carrier = 1790.0;
    r.frames(2);
    assert!(
        r.pp().show_corr,
        "a carrier edit keeps the corrector's spectrum"
    );

    // N → 8: the live graph again, re-computed with the new N, no corrector step.
    r.pp_mut().isd.params.degree = 8;
    r.frames(1);
    assert!(!r.pp().show_corr);
    assert!(
        !r.a.jobs.iter().any(|j| j.win == Some((win, WinJob::Isd))),
        "N must not start the corrector"
    );
    r.settle("N = 8", |a| {
        preview_settled(a)
            && a.phaseplanes[0].preview.as_ref().unwrap().params.mode == ViewMode::Xn(8)
    });
    let v = r.pp().preview.clone().unwrap();
    assert_eq!(v.params.carrier, 1790.0);
    let l = line(&v, 8.0 * 1790.0 - 3000.0, 8.0 * 1790.0 + 3000.0);
    assert!((l - 8.0 * 1800.0).abs() <= v.spec.df, "X^8 line {l}");

    // A click on the line sets the carrier, and the re-computed line is under the centre.
    assert!(r.pp_mut().click_live(l + 5.0, 20.0));
    let c = r.pp().params.carrier;
    assert!((c - 1800.0).abs() <= v.spec.df / 8.0, "carrier {c}");
    r.settle("re-computed at the new carrier", |a| {
        preview_settled(a) && a.phaseplanes[0].preview.as_ref().unwrap().params.carrier == c
    });
    let v = r.pp().preview.clone().unwrap();
    let l = line(&v, 8.0 * c - 3000.0, 8.0 * c + 3000.0);
    assert!(
        (l - 8.0 * c).abs() <= v.spec.df,
        "line {l} off the centre {}",
        8.0 * c
    );

    // Start: the fields are read-only, a click on the graph does nothing.
    r.pp_mut().press_start();
    assert!(r.pp().shown_carrier_br().0.is_finite());
    let before = (r.pp().params.carrier, r.pp().params.br);
    assert!(!r.pp_mut().click_live(l + 400.0, 400.0));
    assert_eq!((r.pp().params.carrier, r.pp().params.br), before);
    r.frames(2);
    assert!(!r.pp_mut().click_live(l, 50.0));
    assert_eq!((r.pp().params.carrier, r.pp().params.br), before);
    // Let the run finish (the demodulation job).
    let t0 = Instant::now();
    while !r.a.jobs.is_empty() {
        r.frames(1);
        r.a.poll_jobs();
        assert!(t0.elapsed() < Duration::from_secs(25), "Start did not end");
        std::thread::sleep(Duration::from_millis(3));
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// LoadFile while the preview job of the old document runs: the graph ends up being the new
/// document's, and a late result of the old document is not applied.
#[test]
fn load_file_during_a_preview_job_applies_no_stale_result() {
    let d = tmp("load");
    let mut r = Run::new();
    let a = r.open(&wav(
        &d,
        "a.wav",
        sa_gen::Constellation::Bpsk,
        1500.0,
        60_000,
    ));
    let b = r.open(&wav(
        &d,
        "b.wav",
        sa_gen::Constellation::Bpsk,
        2100.0,
        30_000,
    ));
    r.a.handle_action(a, ViewAction::PhasePlane);
    r.frames(1);
    {
        let w = r.pp_mut();
        assert_eq!(w.doc, a);
        (w.params.carrier, w.params.br) = (1800.0, 1200.0);
        (w.isd.params.am, w.isd.params.xn) = (false, true);
        w.isd.params.degree = 2;
        w.isd.params.blocks = 200;
    }
    // This frame asks for document A's graph (the biggest window).
    r.frames(1);
    let win = r.pp().id;
    assert!(
        r.a.jobs
            .iter()
            .any(|j| j.win == Some((win, WinJob::PpPreview))),
        "a live graph job runs for A"
    );
    // LoadFile B at once, before the job's result is polled.
    r.a.handle_pp(win, PpAction::LoadDoc(b));
    assert_eq!(r.pp().doc, b);
    r.settle("B's graph", |a| {
        preview_settled(a) && a.phaseplanes[0].preview.as_ref().unwrap().range == (0, 30_000)
    });
    let v = r.pp().preview.clone().unwrap();
    assert_eq!(v.range, (0, 30_000), "the graph is of document B");
    let off = v.axis_offset();
    let c = v.value_at_peak(line(&v, off - 3900.0, off + 3900.0));
    assert!((c - 2100.0).abs() < 1.0, "B's carrier {c}");

    // A late result of document A's job (as if it had ended just now): not applied.
    let sig_a = r.a.graph.get(a).unwrap().signal.clone();
    let p_a = sa_analysis::isd_view::IsdViewParams {
        mode: ViewMode::Xn(2),
        blocks: 200,
        start: 0,
        carrier: 1800.0,
    };
    let h = sa_jobs::spawn("PhasePlane graph (a)", move |ctx| {
        crate::loader::run_pp_preview(win, a, sig_a, Selection::default(), p_a, ctx)
    });
    r.a.push_win_job("PhasePlane graph (a)".into(), h, win, WinJob::PpPreview);
    let t0 = Instant::now();
    while !r.a.jobs.is_empty() {
        r.a.poll_jobs();
        assert!(t0.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(3));
    }
    let v = r.pp().preview.clone().unwrap();
    assert_eq!(v.range, (0, 30_000), "A's late result was applied to B");
    assert!(!r.pp().pv_computing);
    r.frames(2);
    assert!(r.a.jobs.is_empty(), "no retry loop");
    let _ = std::fs::remove_dir_all(&d);
}

/// A V range shorter than the graph's minimum: the error is shown (no graph, no retry loop),
/// and the app keeps running.
#[test]
fn too_short_v_range_shows_the_error_once() {
    let d = tmp("short");
    let mut r = Run::new();
    let doc = r.open(&wav(
        &d,
        "s.wav",
        sa_gen::Constellation::Bpsk,
        1800.0,
        20_000,
    ));
    r.a.graph.get_mut(doc).unwrap().selection = Selection::default().with_time(5000, 5010);
    r.a.handle_action(doc, ViewAction::PhasePlane);
    r.frames(1);
    r.settle("error", |a| {
        a.phaseplanes
            .last()
            .is_some_and(|w| w.pv_error.is_some() && !w.pv_computing)
    });
    assert!(r.pp().preview.is_none());
    let e = r.pp().pv_error.clone().unwrap();
    assert!(e.contains("too short"), "{e}");
    for _ in 0..5 {
        r.frames(1);
        r.a.poll_jobs();
        assert!(
            !r.a.jobs
                .iter()
                .any(|j| matches!(j.win, Some((_, WinJob::PpPreview)))),
            "the failed graph is asked for again"
        );
    }
    let _ = std::fs::remove_dir_all(&d);
}
