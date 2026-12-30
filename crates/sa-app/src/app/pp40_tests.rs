//! P-40…P-44 (GitHub #25 stage 2) through the whole app: the quality curve runs as a
//! background job (`PpAction::Quality` → `run_pp_quality` → `set_quality`), `Best` / `Mark
//! segment` set the document's V markers as an Undo step, `Run segment` demodulates them
//! only, and the position of a run is drawn on the sonogram.

use super::*;
use crate::loader::LoadSource;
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
                t0.elapsed() < Duration::from_secs(60),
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

    fn undo(&mut self) {
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, Command::Undo);
        self.frames(2);
    }
}

/// BPSK 1000 Bd at 1800 Hz, 12 s: the first half at 25 dB, the second at 3 dB.
fn halves_wav(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-pp40-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let len = 96_000;
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Bpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1000.0,
        len,
        amp: 0.3,
        complex: false,
        seed: 40,
    });
    let a = sa_gen::add_awgn(&x, 25.0, 41);
    let b = sa_gen::add_awgn(&x, 3.0, 42);
    let (a, b) = (a.as_real().unwrap(), b.as_real().unwrap());
    let v: Vec<f32> = (0..len)
        .map(|i| if i < len / 2 { a[i] } else { b[i] })
        .collect();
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

#[test]
fn quality_best_marks_undo_and_run_segment() {
    let mut r = Run::new();
    let doc = r.open(&halves_wav("q.wav"));
    r.a.handle_action(doc, ViewAction::PhasePlane);
    r.frames(1);
    {
        let w = r.pp_mut();
        (w.params.carrier, w.params.br, w.params.n_ary) = (1802.0, 1000.0, 2);
        w.single_run_defaults();
        w.life = true;
        w.speed = 50.0;
        w.dirty = true;
    }
    r.settle("first demodulation", |a| {
        a.phaseplanes[0].result.is_some() && !a.phaseplanes[0].computing
    });
    let win = r.pp().id;
    assert_eq!(r.pp().sample_rate, SR);
    assert_eq!(r.a.graph.get(doc).unwrap().selection.time, None);

    // Quality: a background job; the curve is clearly worse in the noisy half.
    let p = r.pp().quality_params();
    r.a.handle_pp(win, PpAction::Quality(p));
    assert!(
        r.a.jobs
            .iter()
            .any(|j| j.win == Some((win, WinJob::PpQuality)))
    );
    r.settle("quality", |a| a.phaseplanes[0].quality.is_some());
    let c = r.pp().quality.clone().unwrap();
    assert_eq!(c.range, (0, 96_000));
    let half = 48_000;
    let mean = |f: &dyn Fn(usize) -> bool| {
        let v: Vec<f64> = c
            .blocks
            .iter()
            .filter(|b| f(b.start) && f(b.end - 1))
            .map(|b| b.db)
            .collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    let (good, bad) = (mean(&|s| s < half), mean(&|s| s >= half));
    assert!(good > bad + 8.0, "{good} {bad}");

    // Best: the V markers on the clean half — an Undo step.
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(1);
    let mut acts = Vec::new();
    let (s, e) = r.pp().select_best(&mut acts).unwrap();
    for a in acts {
        r.a.handle_pp(win, a);
    }
    r.frames(2);
    let blk = 96_000 / c.blocks.len();
    assert_eq!(r.a.graph.get(doc).unwrap().selection.time, Some((s, e)));
    assert!(s <= blk && e.abs_diff(half) <= blk, "{s} {e}");
    assert_eq!(r.pp().doc_v, Some((s, e)));
    r.undo();
    assert_eq!(r.a.graph.get(doc).unwrap().selection.time, None);

    // Mark segment during a run: the markers around the symbols shown; the run's position is
    // on the sonogram.
    r.pp_mut().press_start();
    r.frames(3);
    {
        let w = r.pp_mut();
        assert!(w.playing);
        w.set_pos(3000.0);
        w.tail = 1000;
        w.press_pause();
    }
    r.frames(2);
    let t = r.pp().position_secs().unwrap();
    assert!((t - 3.0).abs() < 0.02, "{t}");
    let cursor = r.a.views.get(&doc).unwrap().sono.pp_cursor;
    assert!(cursor.is_some_and(|c| (c - t).abs() < 1e-9), "{cursor:?}");
    let mut acts = Vec::new();
    assert!(r.pp().mark_segment(&mut acts));
    for a in acts {
        r.a.handle_pp(win, a);
    }
    r.frames(2);
    let (ms, me) = r.a.graph.get(doc).unwrap().selection.time.unwrap();
    assert!(
        ms.abs_diff(16_000) <= 8 && me.abs_diff(24_000) <= 8,
        "{ms} {me}"
    );

    // Run segment: the demodulation runs on the V markers only.
    let mut acts = Vec::new();
    r.frames(1);
    r.pp_mut().run_on_segment(&mut acts);
    for a in acts {
        r.a.handle_pp(win, a);
    }
    assert_eq!(r.pp().segment, Some((ms, me)));
    r.settle("segment run", |a| {
        let w = &a.phaseplanes[0];
        !w.computing && w.result.as_ref().is_some_and(|r| r.range == (ms, me))
    });
    // After the run, the cursor goes away.
    r.pp_mut().speed = 1e9;
    r.frames(3);
    assert!(!r.pp().playing);
    assert_eq!(r.a.views.get(&doc).unwrap().sono.pp_cursor, None);
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
}
