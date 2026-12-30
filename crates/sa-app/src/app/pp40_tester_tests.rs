//! Tester: P-42…P-44 (GitHub #25 stage 2) through the whole app on an I/Q stereo WAV opened
//! as I/Q, with a window selection that starts mid-file: the quality job covers the window's
//! selection, `Best` sets the document's V markers inside it (Undo / Redo), `Run segment`
//! demodulates exactly the markers, out-of-range markers are clamped, and closing the window
//! while the quality job runs leaves no error.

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

    fn open_iq(&mut self, path: &Path) -> DocId {
        let n = self.a.graph.len();
        self.a
            .start_load(path.to_path_buf(), LoadSource::Wav(ChannelSelection::IQ));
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

    fn command(&mut self, c: Command) {
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, c);
        self.frames(2);
    }
}

/// QPSK I/Q at −500 Hz, 1000 Bd, 14 s: clean 0…8 s, noisy 8…14 s (stereo float WAV).
fn iq_wav(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-pp40t-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let len = 112_000;
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: -500.0,
        baud: 1000.0,
        len,
        amp: 0.3,
        complex: true,
        seed: 77,
    });
    let a = sa_gen::add_awgn(&x, 25.0, 78);
    let b = sa_gen::add_awgn(&x, 2.0, 79);
    let (a, b) = (a.as_complex().unwrap(), b.as_complex().unwrap());
    let v: Vec<sa_core::Complex32> = (0..len)
        .map(|i| if i < 64_000 { a[i] } else { b[i] })
        .collect();
    let path = d.join(name);
    sa_io::write_wav_file(
        &path,
        &sa_core::Samples::Complex(v.into()),
        SR,
        sa_io::WavSampleFormat::Float32,
    )
    .unwrap();
    path
}

#[test]
fn iq_document_mid_file_selection_quality_best_redo_run_segment() {
    let mut r = Run::new();
    let doc = r.open_iq(&iq_wav("iq.wav"));
    assert!(
        r.a.graph
            .get(doc)
            .unwrap()
            .signal
            .samples
            .as_complex()
            .is_some()
    );
    // The window's selection: 2…12 s.
    r.a.graph.get_mut(doc).unwrap().selection = Selection::default().with_time(16_000, 96_000);
    r.a.handle_action(doc, ViewAction::PhasePlane);
    r.frames(1);
    {
        let w = r.pp_mut();
        assert_eq!(w.sel.time, Some((16_000, 96_000)));
        (w.params.carrier, w.params.br, w.params.n_ary) = (-498.0, 1000.0, 4);
        w.life = false;
        w.dirty = true;
    }
    r.settle("first demodulation", |a| {
        a.phaseplanes[0].result.is_some() && !a.phaseplanes[0].computing
    });
    let win = r.pp().id;
    assert_eq!(r.pp().result.as_ref().unwrap().range, (16_000, 96_000));

    // Quality over the window's selection.
    let p = r.pp().quality_params();
    r.a.handle_pp(win, PpAction::Quality(p));
    r.settle("quality", |a| a.phaseplanes[0].quality.is_some());
    let c = r.pp().quality.clone().unwrap();
    assert_eq!(c.range, (16_000, 96_000));
    let cut = 64_000;
    let mean = |lo: usize, hi: usize| {
        let v: Vec<f64> = c
            .blocks
            .iter()
            .filter(|b| b.start >= lo && b.end <= hi)
            .map(|b| b.db)
            .collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    let (good, bad) = (mean(16_000, cut), mean(cut, 96_000));
    assert!(good >= bad + 8.0, "{good} {bad}");

    // Best: inside the selection, the clean part; Undo / Redo.
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(1);
    let mut acts = Vec::new();
    let (s, e) = r.pp().select_best(&mut acts).unwrap();
    for a in acts {
        r.a.handle_pp(win, a);
    }
    r.frames(2);
    let blk = c.blocks.iter().map(|b| b.end - b.start).max().unwrap();
    assert!(
        s.abs_diff(16_000) <= blk && e.abs_diff(cut) <= blk,
        "best {s}..{e} (block {blk})"
    );
    assert_eq!(r.a.graph.get(doc).unwrap().selection.time, Some((s, e)));
    r.command(Command::Undo);
    assert_eq!(
        r.a.graph.get(doc).unwrap().selection.time,
        Some((16_000, 96_000))
    );
    r.command(Command::Redo);
    assert_eq!(r.a.graph.get(doc).unwrap().selection.time, Some((s, e)));
    assert_eq!(r.pp().doc_v, Some((s, e)));

    // Run segment: exactly the markers.
    let mut acts = Vec::new();
    r.pp_mut().run_on_segment(&mut acts);
    for a in acts {
        r.a.handle_pp(win, a);
    }
    r.settle("segment run", |a| {
        let w = &a.phaseplanes[0];
        !w.computing && w.result.as_ref().is_some_and(|x| x.range == (s, e))
    });
    // (The run, Life off, then takes the tracked Carrier / BR over: the next Start
    // demodulates again — on the segment.)
    assert_eq!(r.pp().segment, Some((s, e)));
    assert_eq!(r.pp().demod_sel().time, Some((s, e)));
    assert!(r.pp().result.as_ref().unwrap().stats.carrier_locked);

    // Markers past the end of the document are clamped; an empty span changes nothing.
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(1);
    r.a.handle_pp(win, PpAction::SetMarkers(100_000, 500_000));
    r.frames(1);
    assert_eq!(
        r.a.graph.get(doc).unwrap().selection.time,
        Some((100_000, 112_000))
    );
    r.a.handle_pp(win, PpAction::SetMarkers(200_000, 300_000));
    r.frames(1);
    assert_eq!(
        r.a.graph.get(doc).unwrap().selection.time,
        Some((100_000, 112_000))
    );

    // Close the window while a quality job runs: no error, the job result is dropped.
    let p = r.pp().quality_params();
    r.a.handle_pp(win, PpAction::Quality(p));
    r.pp_mut().open = false;
    r.settle("closed", |a| a.phaseplanes.is_empty());
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
}

/// P-45 through the app: a click on the strip (`show_at`, what a single click calls) moves
/// the upper graph's window and the app runs the live-graph job there, leaving the V markers;
/// the markers a double-click on a block gives (`select_blocks(i, i)`) are one Undo step.
/// (The strip's screen rectangle is private, so the gestures themselves are tested on the
/// window.)
#[test]
fn strip_click_and_block_markers_in_the_app() {
    let mut r = Run::new();
    let doc = r.open_iq(&iq_wav("p45.wav"));
    r.a.handle_action(doc, ViewAction::PhasePlane);
    r.frames(1);
    {
        let w = r.pp_mut();
        (w.params.carrier, w.params.br, w.params.n_ary) = (-500.0, 1000.0, 4);
        w.life = false;
        w.isd.params.blocks = 10;
        w.dirty = true;
    }
    r.settle("demodulation and live graph", |a| {
        let w = &a.phaseplanes[0];
        w.result.is_some() && !w.computing && w.preview.is_some() && !w.pv_computing
    });
    let win = r.pp().id;
    let p = r.pp().quality_params();
    r.a.handle_pp(win, PpAction::Quality(p));
    r.settle("quality", |a| a.phaseplanes[0].quality.is_some());
    let c = r.pp().quality.clone().unwrap();
    let sel0 = r.a.graph.get(doc).unwrap().selection.time;

    // A click at 60 % of the record.
    let centre = (112_000.0 * 0.6) as usize;
    assert!(r.pp_mut().show_at(centre));
    r.settle("live graph after the click", |a| {
        let w = &a.phaseplanes[0];
        !w.pv_computing && w.preview.as_ref().is_some_and(|v| v.window.0 != 0)
    });
    let st = r.pp().view_start().unwrap();
    assert_eq!(st, centre - 2560);
    assert_eq!(r.pp().preview.as_ref().unwrap().window, (st, st + 5120));
    assert_eq!(r.pp().quality_frame(), Some((st, st + 5120)));
    assert_eq!(r.a.graph.get(doc).unwrap().selection.time, sel0);

    // The markers of a double-click on block i: one Undo step.
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(1);
    let i = c.block_at((112_000.0 * 0.2) as usize).unwrap();
    let mut acts = Vec::new();
    let want = r.pp().select_blocks(i, i, &mut acts).unwrap();
    assert_eq!(want, (c.blocks[i].start, c.blocks[i].end));
    for a in acts {
        r.a.handle_pp(win, a);
    }
    r.frames(2);
    assert_eq!(r.a.graph.get(doc).unwrap().selection.time, Some(want));
    r.command(Command::Undo);
    assert_eq!(r.a.graph.get(doc).unwrap().selection.time, sel0);
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
}
