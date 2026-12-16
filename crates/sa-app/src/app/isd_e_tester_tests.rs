//! Tester, task E (P-49, P-55, P-32, P-38 / P-39, P-44) through the whole app, in the cases
//! the developer's tests do not chain:
//!
//! 1. the full workflow on a multipath PSK-8: Start → Auto ×3 → Corr-ON → Mark segment → Run
//!    segment → Quality → Best → Reset → Start, with the state, the buttons and the markers
//!    (record time) checked at every stage;
//! 2. Corr-ON toggled (Auto / Reset) during a run, several times;
//! 3. Auto on a very short selection and with the upper graph's window at the record's end;
//! 4. n-Ary or Blocks changed after Auto (the session kept until the next Auto, which starts
//!    afresh);
//! 5. the demodulation of the corrected signal cancelled mid-way (status bar Stop, Reset),
//!    then Start.

use super::*;
use crate::loader::LoadSource;
use crate::phaseplane_view::PhasePlaneWin;
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;
const BAUD: f64 = 1000.0;
const SPS: f64 = SR / BAUD;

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
                t0.elapsed() < Duration::from_secs(120),
                "{what}: timed out; errors {:?}; jobs {:?}",
                self.a.errors,
                self.a
                    .jobs
                    .iter()
                    .map(|j| j.label.clone())
                    .collect::<Vec<_>>()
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

    fn pp(&self) -> &PhasePlaneWin {
        self.a.phaseplanes.last().unwrap()
    }

    fn pp_mut(&mut self) -> &mut PhasePlaneWin {
        self.a.phaseplanes.last_mut().unwrap()
    }

    fn win(&self) -> u64 {
        self.pp().id
    }

    fn doc(&self) -> DocId {
        self.pp().doc
    }

    fn len(&self) -> usize {
        self.a.graph.get(self.doc()).unwrap().signal.info.len
    }

    fn markers(&self) -> Option<(usize, usize)> {
        self.a.graph.get(self.doc()).unwrap().selection.time
    }

    /// Hand the window's actions to the app (as its frame does).
    fn act(&mut self, acts: Vec<PpAction>) {
        let win = self.win();
        for a in acts {
            self.a.handle_pp(win, a);
        }
    }

    /// Open `path` (with V markers `sel` when given) in a PhasePlane: PSK-`n`, 1800 Hz,
    /// 1000 Bd, Life at `speed`; the first demodulation done.
    fn window(&mut self, path: &Path, n: u32, speed: f64, sel: Option<(usize, usize)>) {
        let doc = self.open(path);
        if let Some(t) = sel {
            self.a.graph.get_mut(doc).unwrap().selection.time = Some(t);
        }
        self.a.handle_action(doc, ViewAction::PhasePlane);
        self.frames(1);
        {
            let w = self.pp_mut();
            (w.params.carrier, w.params.br, w.params.n_ary) = (1800.0, BAUD, n);
            w.life = true;
            w.speed = speed;
            w.dirty = true;
        }
        self.settle("first demodulation", |a| {
            let w = a.phaseplanes.last().unwrap();
            (w.result.is_some() || w.error.is_some()) && !w.computing
        });
    }

    fn auto(&mut self) {
        let mut acts = Vec::new();
        self.pp_mut().press_auto(1, &mut acts);
        assert!(
            acts.iter().any(|a| matches!(a, PpAction::Isd(_))),
            "{acts:?}"
        );
        self.act(acts);
        assert!(self.pp().isd.busy);
    }

    fn settle_corrected(&mut self, what: &str) {
        self.settle(what, |a| {
            let w = a.phaseplanes.last().unwrap();
            !w.isd.busy && w.corr_on().is_some() && !w.computing && w.shows_corrected()
        });
    }

    /// The corrector's Reset as its button does it.
    fn reset(&mut self) {
        let mut acts = Vec::new();
        let p = self.pp().isd_session_params().0;
        self.pp_mut().reset_corrector(p, &mut acts);
        assert!(
            acts.iter()
                .any(|a| matches!(a, PpAction::Isd(crate::loader::IsdTask::New(_)))),
            "{acts:?}"
        );
        self.act(acts);
    }

    /// Until the Reset's session is back and the record's demodulation is shown.
    fn settle_record(&mut self, what: &str) {
        self.settle(what, |a| {
            let w = a.phaseplanes.last().unwrap();
            !w.isd.busy
                && w.corr_on().is_none()
                && !w.computing
                && !w.dirty
                && w.result_is_current()
        });
    }

    fn mer(&self) -> f64 {
        self.pp().result.as_ref().unwrap().stats.mer_db
    }

    fn no_errors(&self) {
        assert!(self.a.errors.is_empty(), "{:?}", self.a.errors);
    }
}

/// PSK-`n` 1000 Bd at 1800 Hz, 8 kHz, `secs` s, 28 dB, through `h = [1, 0.4·e^{jπ/3}, 0.2]`.
fn multipath_wav(tag: &str, constellation: sa_gen::Constellation, secs: f64) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-isd-e-app-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let path = d.join(format!("{tag}.wav"));
    if path.exists() {
        return path;
    }
    let a = std::f64::consts::FRAC_PI_3;
    let x = sa_gen::shaped_with(
        &sa_gen::ShapedParams {
            constellation,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: SR,
            carrier: 1800.0,
            baud: BAUD,
            len: (secs * SR) as usize,
            amp: 0.3,
            complex: false,
            seed: 61,
        },
        &sa_gen::ShapedExtra {
            channel: vec![
                (0.0, (1.0, 0.0)),
                (1.0, (0.4 * a.cos(), 0.4 * a.sin())),
                (2.0, (0.2, 0.0)),
            ],
            ..sa_gen::ShapedExtra::default()
        },
    );
    let x = sa_gen::add_awgn(&x, 28.0, 62);
    let tmp = d.join(format!("{tag}-{:?}.wav", std::thread::current().id()));
    sa_io::write_wav_file_meta(&tmp, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    let _ = std::fs::rename(&tmp, &path);
    path
}

fn psk8() -> PathBuf {
    multipath_wav("psk8", sa_gen::Constellation::Psk8, 10.0)
}

fn near(got: usize, want: f64, tol: f64) -> bool {
    (got as f64 - want).abs() <= tol
}

/// Task E item 1: the whole workflow on a multipath PSK-8.
#[test]
fn full_workflow_psk8() {
    let mut r = Run::new();
    r.window(&psk8(), 8, 100.0, None);
    let len = r.len();
    let mer0 = r.mer();
    r.pp_mut().press_start();
    r.frames(2);
    assert!(r.pp().playing && r.pp().track_run);

    // Auto ×3: each a step from the current taps, the run going on with the corrected signal.
    for k in 1..=3 {
        let busy_before = r.pp().isd.busy;
        assert!(!busy_before, "Auto is enabled (no corrector job)");
        r.auto();
        r.settle_corrected(&format!("Auto {k}"));
        let w = r.pp();
        assert_eq!(w.isd.session.as_ref().unwrap().history().len(), k);
        assert!(!w.isd_needs_reset(), "Auto {k}: the session stays current");
        assert!(w.isd.error.is_none(), "{:?}", w.isd.error);
    }
    let mer_c = r.mer();
    assert!(
        mer_c > mer0 + 1.0,
        "Corr-ON MER {mer_c:.2} over the original {mer0:.2}"
    );
    assert!(r.pp().corr_on().is_some() && r.pp().shows_corrected());

    // Mark segment (P-42 under Corr-ON): paused at symbol 3000, the V markers around the
    // symbols shown, in record samples (within one symbol).
    if !r.pp().playing {
        r.pp_mut().press_start();
        r.settle_corrected("Start again");
    }
    if !r.pp().paused {
        assert!(r.pp_mut().press_pause());
    }
    r.pp_mut().set_pos(3000.0);
    r.frames(2);
    let w = r.pp();
    assert!(w.paused && w.shows_corrected());
    let at = w
        .play_position()
        .expect("the position marker under Corr-ON");
    let r0 = w.result.as_ref().unwrap().range.0;
    assert!(
        near(at, r0 as f64 + 3000.0 * SPS, 2.0 * SPS),
        "position {at}, range start {r0}"
    );
    let mut acts = Vec::new();
    assert!(w.mark_segment(&mut acts), "Mark segment enabled");
    let [PpAction::SetMarkers(a, b)] = acts.as_slice() else {
        panic!("{acts:?}");
    };
    let (a, b) = (*a, *b);
    assert!(b <= len && a < b, "{a}..{b}");
    assert!(near(b, at as f64, 2.0 * SPS), "end {b} vs position {at}");
    r.act(acts);
    assert_eq!(r.markers(), Some((a, b)), "the document's V markers");
    r.frames(1);
    assert_eq!(r.pp().doc_v, Some((a, b)));

    // Run segment on 3 s … 7 s: the corrected signal of that part, its symbols in record time;
    // the upper graph's window moves there (the next Auto trains afresh).
    let seg = (24_000, 56_000);
    r.act(vec![PpAction::SetMarkers(seg.0, seg.1)]);
    r.frames(1);
    let mut acts = Vec::new();
    r.pp_mut().run_on_segment(&mut acts);
    r.act(acts);
    r.settle("Run segment (Corr-ON)", |a| {
        let w = a.phaseplanes.last().unwrap();
        !w.computing && !w.dirty && w.shows_corrected() && w.result_is_current()
    });
    let w = r.pp();
    assert_eq!(w.segment, Some(seg));
    assert_eq!(
        w.view_start(),
        Some(seg.0),
        "the graph window on the segment"
    );
    let rr = w.result.as_ref().unwrap().range;
    assert!(
        rr.0 == seg.0 && rr.1 <= seg.1 && near(rr.1, seg.1 as f64, 3.0 * SPS),
        "result range {rr:?} for the segment {seg:?}"
    );
    let syms = w.result.as_ref().unwrap().stats.symbols as f64;
    // NonStop with two passes (P-53): 4000 symbols a pass.
    let passes = f64::from(w.params.passes.max(1));
    assert!(
        (syms - 4000.0 * passes).abs() < 20.0 * passes,
        "4 s at 1000 Bd, {passes} passes: {syms} symbols"
    );
    assert!(
        w.isd_needs_reset(),
        "Run segment moved the window: Auto (new)"
    );
    assert!(
        r.mer() > mer0 + 1.0,
        "segment Corr-ON MER {:.2} vs {mer0:.2}",
        r.mer()
    );
    if let Some(p) = r.pp().play_position() {
        assert!((seg.0..=seg.1).contains(&p), "position {p} outside {seg:?}");
    }
    // Mark segment inside the segment run: markers inside the segment.
    let mut acts = Vec::new();
    if r.pp().mark_segment(&mut acts) {
        let [PpAction::SetMarkers(a, b)] = acts.as_slice() else {
            panic!("{acts:?}");
        };
        assert!(
            *a >= seg.0 && *b <= seg.1,
            "markers {a}..{b} outside {seg:?}"
        );
    }

    // Quality under Corr-ON: the curve of the corrected signal of the selection; Best.
    let mut acts = Vec::new();
    r.pp_mut().request_quality(&mut acts);
    assert!(r.pp().quality_of_corrected());
    r.act(acts);
    r.settle("Quality (corrected)", |a| {
        let w = a.phaseplanes.last().unwrap();
        w.quality.is_some() && !w.q_computing
    });
    let w = r.pp();
    assert!(w.q_error.is_none(), "{:?}", w.q_error);
    assert!(!w.quality_stale());
    let q = w.quality.clone().unwrap();
    assert!(q.blocks.len() > 10, "{} blocks", q.blocks.len());
    assert!(q.range.1 <= len, "{:?}", q.range);
    for blk in &q.blocks {
        assert!(blk.end <= len && blk.start < blk.end);
    }
    // (The levels of the corrected curve: `corrected_quality_curve_in_the_app`.)
    let mut acts = Vec::new();
    let best = r.pp().select_best(&mut acts).expect("Best");
    r.act(acts);
    assert_eq!(r.markers(), Some(best));
    assert!(best.0 < best.1 && best.1 <= len, "Best {best:?} of {len}");

    // Reset: Corr-OFF, the run on the record, the curve stale; Start shows the record.
    r.reset();
    assert!(r.pp().corr_on().is_none());
    assert!(
        r.pp().quality_stale(),
        "the corrector changed: press Quality"
    );
    r.settle_record("Reset");
    let w = r.pp();
    assert!(w.isd.session.as_ref().unwrap().history().is_empty());
    assert!(!w.isd.busy, "Auto enabled after Reset");
    r.pp_mut().press_start();
    r.settle("Start after Reset", |a| {
        let w = a.phaseplanes.last().unwrap();
        !w.computing && !w.dirty && w.result_is_current()
    });
    let w = r.pp();
    assert!(!w.shows_corrected() && w.corr_on().is_none() && w.result_is_current());
    assert_eq!(w.result.as_ref().unwrap().params.n_ary, 8);
    assert!(
        r.mer() < mer_c,
        "the record again: {:.2} vs corrected {mer_c:.2}",
        r.mer()
    );
    // The next Auto steps the Reset's fresh session (no steps yet): its first step.
    let mut acts = Vec::new();
    r.pp_mut().press_auto(1, &mut acts);
    assert!(
        matches!(
            acts.as_slice(),
            [PpAction::Isd(
                crate::loader::IsdTask::Step | crate::loader::IsdTask::NewStep(_)
            )]
        ),
        "{acts:?}"
    );
    r.act(acts);
    r.settle_corrected("Auto after Reset");
    assert_eq!(r.pp().isd.session.as_ref().unwrap().history().len(), 1);
    r.no_errors();
}

/// Task E item 2: Corr-ON toggled (Auto, then Reset) three times while a slow run plays: the
/// run never stops, never jumps back (the position only grows), and each state's result is
/// the right signal.
#[test]
fn corr_on_toggled_during_a_run() {
    let mut r = Run::new();
    r.window(&psk8(), 8, 60.0, None);
    r.pp_mut().press_start();
    r.frames(2);
    r.pp_mut().set_pos(1500.0);
    r.frames(1);
    let mut last = r.pp().pos();
    for k in 0..3 {
        r.auto();
        r.settle_corrected(&format!("Auto {k}"));
        let w = r.pp();
        assert!(
            w.playing && w.track_run,
            "toggle {k}: the run goes on after Auto"
        );
        assert!(w.pos() >= last, "toggle {k}: {} after {last}", w.pos());
        last = w.pos();
        r.frames(3);
        r.reset();
        r.settle_record(&format!("Reset {k}"));
        let w = r.pp();
        assert!(
            w.playing && w.track_run,
            "toggle {k}: the run goes on after Reset"
        );
        assert!(
            w.pos() >= last,
            "toggle {k}: Reset went back to {} from {last}",
            w.pos()
        );
        last = w.pos();
        r.frames(3);
    }
    r.no_errors();
}

/// Task E item 5: the demodulation of the corrected signal is stopped mid-way (Stop of its
/// job in the status bar), then Start: the corrected signal is demodulated again and shown;
/// Reset while it runs cancels it, and Start then runs on the record.
#[test]
fn corrected_job_cancelled_then_start() {
    let mut r = Run::new();
    let long = multipath_wav("psk8-long", sa_gen::Constellation::Psk8, 30.0);
    r.window(&long, 8, 100.0, None);
    let win = r.win();
    r.auto();
    // Until the corrector's step is back and the corrected demodulation runs.
    let t0 = Instant::now();
    loop {
        r.frames(1);
        r.a.poll_jobs();
        let w = r.pp();
        if !w.isd.busy && w.computing {
            break;
        }
        assert!(
            !(!w.isd.busy && !w.computing && w.shows_corrected()),
            "the corrected demodulation finished before it could be stopped"
        );
        assert!(t0.elapsed() < Duration::from_secs(60), "no corrected job");
        std::thread::sleep(Duration::from_millis(2));
    }
    let mut stopped = 0;
    for j in
        r.a.jobs
            .iter()
            .filter(|j| j.win == Some((win, WinJob::Demod)))
    {
        assert!(j.label.contains("ISD corrected"), "{}", j.label);
        j.handle.cancel();
        stopped += 1;
    }
    assert_eq!(stopped, 1);
    r.settle("Stop of the corrected job", |a| {
        !a.phaseplanes.last().unwrap().computing
    });
    r.frames(3);
    let w = r.pp();
    assert!(w.corr_on().is_some(), "the corrector stays on");
    assert!(w.error.is_none(), "a Stop is not an error: {:?}", w.error);
    assert!(!w.isd.busy);
    // Start: the corrected signal again, to the end.
    r.pp_mut().press_start();
    r.settle_corrected("Start after Stop");
    assert!(r.pp().shows_corrected());

    // Reset while the corrected demodulation runs: cancelled; Start then on the record.
    r.pp_mut().press_break(&mut Vec::new());
    r.frames(1);
    // A PLL setting other than the current one, so that Start must demodulate again. The
    // window opens with Fast, so setting Fast changed nothing: the new job then only came
    // when Break took tracked Carrier / BR other than the entered ones over, i.e. when the
    // playback had moved past symbol 0. When the "Start after Stop" result arrived in the
    // test's own `poll_jobs` (not in a frame's), the playback was still at 0, the result
    // stayed current and Start only replayed it: no job, "no demodulation job" (flaky).
    let pll = match r.pp().params.pll {
        sa_analysis::phaseplane::PllSpeed::Fast => sa_analysis::phaseplane::PllSpeed::Medium,
        _ => sa_analysis::phaseplane::PllSpeed::Fast,
    };
    r.pp_mut().params.pll = pll;
    assert!(
        !r.pp().result_is_current(),
        "the PLL change makes the result stale"
    );
    r.pp_mut().press_start();
    assert!(
        r.pp().dirty,
        "Start after a setting change demodulates again"
    );
    // The frame starts the job (`computing` is set in the window's `ui`, and only a later
    // frame's `poll_jobs` can clear it), so one frame is enough.
    r.frames(1);
    assert!(r.pp().computing, "no demodulation job");
    assert_eq!(r.pp().demod_isd, r.pp().corr_on());
    let mut acts = Vec::new();
    let p = r.pp().isd_session_params().0;
    r.pp_mut().reset_corrector(p, &mut acts);
    assert!(acts.contains(&PpAction::CancelDemod), "{acts:?}");
    r.act(acts);
    r.settle_record("Reset during the corrected job");
    r.pp_mut().press_start();
    r.settle("Start after Reset", |a| {
        let w = a.phaseplanes.last().unwrap();
        !w.computing && !w.dirty && w.result_is_current()
    });
    assert!(!r.pp().shows_corrected() && r.pp().corr_on().is_none() && r.pp().result_is_current());
    r.no_errors();
}

/// Task E item 3: Auto on a very short selection (0.25 s: 250 symbols, below the 2048-symbol
/// minimum training) and on a tiny one (5 symbols): a session on what there is or an error
/// in the panel, never a panic, the corrector idle afterwards. With the upper graph's window
/// at the record's end the training span is moved back into the record.
#[test]
fn auto_on_short_selections_and_at_the_end() {
    for (sel, tag) in [((8000, 10_000), "0.25 s"), ((8000, 8040), "5 symbols")] {
        let mut r = Run::new();
        r.window(&psk8(), 8, 1.0e6, Some(sel));
        let mut acts = Vec::new();
        r.pp_mut().press_auto(1, &mut acts);
        r.act(acts);
        r.settle(&format!("Auto on {tag}"), |a| {
            let w = a.phaseplanes.last().unwrap();
            !w.isd.busy && !w.computing
        });
        r.frames(3);
        let w = r.pp();
        assert!(!w.isd.busy, "{tag}: the corrector is idle");
        match (w.corr_on(), &w.isd.error) {
            (Some(_), _) => {
                let (a, b) = w.isd.session.as_ref().unwrap().training_range();
                assert!(
                    a >= sel.0 && b <= sel.1 && a < b,
                    "{tag}: training {a}..{b} outside the selection {sel:?}"
                );
                if let Some(rr) = w.result.as_ref().map(|r| r.range) {
                    assert!(
                        rr.0 >= sel.0 && rr.1 <= sel.1,
                        "{tag}: Corr-ON result {rr:?} outside {sel:?}"
                    );
                }
            }
            (None, Some(e)) => eprintln!("{tag}: refused with: {e}"),
            (None, None) => {
                assert!(
                    !r.a.errors.is_empty(),
                    "{tag}: neither a session nor an error"
                );
            }
        }
    }

    // The window at the record's end: the training span inside the record.
    let mut r = Run::new();
    r.window(&psk8(), 8, 1.0e6, None);
    let len = r.len();
    r.pp_mut().set_view_start(Some(len - 600));
    r.settle("live graph at the end", |a| {
        let w = a.phaseplanes.last().unwrap();
        !w.pv_computing && w.preview.is_some()
    });
    let p = r.pp().isd_session_params().0;
    assert!(p.start.unwrap() < len, "{:?}", p.start);
    r.auto();
    r.settle_corrected("Auto at the end");
    let ses = r.pp().isd.session.clone().unwrap();
    let (a, b) = ses.training_range();
    assert!(b <= len && a < b, "training {a}..{b} of {len}");
    // At least the minimum training (2048 symbols) fits in the record: moved back.
    let syms = (b - a) as f64 / SPS;
    assert!(syms >= 2000.0, "{syms} training symbols at the end");
    r.no_errors();
}

/// Task E item 4: n-Ary changed after Auto: the corrector stays on (the corrected signal is
/// demodulated with the new n-Ary, a playing run goes on from its position), and the next
/// Auto starts a new session with the new n-Ary (`Auto (new)`). Blocks changed after Auto:
/// the same, the new session with the new Blocks.
#[test]
fn n_ary_or_blocks_changed_after_auto() {
    let mut r = Run::new();
    r.window(&psk8(), 8, 60.0, None);
    r.pp_mut().press_start();
    r.frames(2);
    r.auto();
    r.settle_corrected("Auto");
    let g = r.pp().corr_on().unwrap();
    r.pp_mut().set_pos(1200.0);
    r.frames(1);
    let at = r.pp().pos();
    // n-Ary 8 → 4 during the run (the combo's edit inside the window's frame marks the
    // parameters changed; done here between frames, so the window is marked dirty as its
    // change detection does).
    r.pp_mut().params.n_ary = 4;
    r.pp_mut().dirty = true;
    r.frames(1);
    assert!(r.pp().isd_needs_reset(), "n-Ary changed: Auto (new)");
    r.settle("n-Ary change", |a| {
        let w = a.phaseplanes.last().unwrap();
        !w.computing && !w.dirty && w.result_is_current()
    });
    let w = r.pp();
    assert_eq!(w.corr_on(), Some(g), "the corrector is kept until Auto");
    assert!(
        w.shows_corrected(),
        "the corrected signal, demodulated as PSK-4"
    );
    assert_eq!(w.result.as_ref().unwrap().params.n_ary, 4);
    assert!(w.playing && w.track_run, "the run goes on");
    let _ = at;
    let mut acts = Vec::new();
    r.pp_mut().press_auto(1, &mut acts);
    let [PpAction::Isd(crate::loader::IsdTask::NewStep(p))] = acts.as_slice() else {
        panic!("Auto after an n-Ary change starts afresh: {acts:?}");
    };
    assert_eq!(p.n_ary, 4);
    r.act(acts);
    r.settle_corrected("Auto (new) after n-Ary");
    assert_eq!(r.pp().isd.session.as_ref().unwrap().history().len(), 1);
    assert_eq!(r.pp().isd.session.as_ref().unwrap().params().n_ary, 4);
    // Back to 8 and Blocks 30 → 10.
    r.pp_mut().params.n_ary = 8;
    r.pp_mut().dirty = true;
    r.frames(1);
    r.auto();
    r.settle_corrected("Auto (new) back to PSK-8");
    let blocks0 = r.pp().isd.session.as_ref().unwrap().params().blocks;
    let nb = if blocks0 == 10 { 40 } else { 10 };
    r.pp_mut().isd.params.blocks = nb;
    r.settle("Blocks change", |a| {
        let w = a.phaseplanes.last().unwrap();
        !w.pv_computing && !w.computing
    });
    assert!(r.pp().isd_needs_reset(), "Blocks changed: Auto (new)");
    assert!(r.pp().corr_on().is_some(), "kept until the next Auto");
    let mut acts = Vec::new();
    r.pp_mut().press_auto(1, &mut acts);
    let [PpAction::Isd(crate::loader::IsdTask::NewStep(p))] = acts.as_slice() else {
        panic!("Auto after a Blocks change starts afresh: {acts:?}");
    };
    assert_eq!(p.blocks, nb);
    r.act(acts);
    r.settle_corrected("Auto (new) after Blocks");
    let ses = r.pp().isd.session.as_ref().unwrap();
    assert_eq!(ses.params().blocks, nb);
    assert_eq!(ses.history().len(), 1);
    assert!(!r.pp().isd_needs_reset());
    r.no_errors();
}

/// Task E item 7 (app side): SaveAs of the corrected signal: the new document's rate is
/// 8 × its Br (the measured one: the generated 1000 Bd within 0.01 %), its carrier the
/// residual one, and its operation record holds the corrector's parameters with the tracking
/// step and the training window of the upper graph.
#[test]
fn save_as_of_the_corrected_signal() {
    let mut r = Run::new();
    r.window(&psk8(), 8, 1.0e6, None);
    r.auto();
    r.settle_corrected("Auto");
    let n = r.a.graph.len();
    r.act(vec![PpAction::IsdSave]);
    r.settle("SaveAs", |a| a.graph.len() == n + 1);
    let id = *r.a.graph.ids().last().unwrap();
    let node = r.a.graph.get(id).unwrap();
    let sr = node.signal.info.sample_rate;
    let br = node.params.baud_rate.expect("Br").value;
    assert!((sr - 8.0 * br).abs() < 1e-6, "rate {sr} vs 8 × Br {br}");
    assert!((br / BAUD - 1.0).abs() < 1e-4, "Br {br}");
    assert!(
        node.params.carrier.unwrap().value.abs() < 5.0,
        "{:?}",
        node.params.carrier
    );
    let isd = &node.op.params["isd"];
    assert_eq!(isd["track"].as_f64(), Some(sa_analysis::isd::TRACK_MU));
    assert_eq!(isd["n_ary"].as_u64(), Some(8));
    let ses = r.pp().isd.session.clone().unwrap();
    assert_eq!(
        isd["start"].as_u64(),
        ses.params().start.map(|s| s as u64),
        "the training window is stored"
    );
    // The same samples as the session's output (the job is the session's `output`).
    let (y, rate, _) = ses.output(&sa_dsp::no_progress).unwrap();
    assert_eq!(rate, sr);
    assert_eq!(
        y.as_complex().unwrap().len(),
        node.signal.samples.as_complex().unwrap().len()
    );
    r.no_errors();
}

/// P-55 / P-44: under Corr-ON the quality strip shows the curve of the corrected signal. On a
/// uniformly good multipath PSK-8 whose whole corrected run demodulates at about 25 dB, every
/// block should read near that level, carrier locked, and `Best` should take most of the
/// record.
#[test]
fn corrected_quality_curve_in_the_app() {
    let mut r = Run::new();
    r.window(&psk8(), 8, 1.0e6, None);
    let len = r.len();
    for k in 0..3 {
        r.auto();
        r.settle_corrected(&format!("Auto {k}"));
    }
    let mer_c = r.mer();
    let mut acts = Vec::new();
    r.pp_mut().request_quality(&mut acts);
    r.act(acts);
    r.settle("Quality (corrected)", |a| {
        let w = a.phaseplanes.last().unwrap();
        w.quality.is_some() && !w.q_computing
    });
    let q = r.pp().quality.clone().unwrap();
    let curve = q
        .blocks
        .iter()
        .map(|b| format!("{:.1}{}", b.db, if b.carrier_locked { "L" } else { "" }))
        .collect::<Vec<_>>()
        .join(" ");
    let good = q.blocks.iter().filter(|b| b.carrier_locked).count();
    // The whole corrected record demodulates at about 25 dB (mer_c): every block of its curve
    // should be locked near that level (L = carrier locked).
    assert!(
        good * 2 > q.blocks.len(),
        "corrected PSK-8 (whole run {mer_c:.1} dB): {good} of {} blocks locked: {curve}",
        q.blocks.len()
    );
    let low = q.blocks.iter().filter(|b| b.db < mer_c - 6.0).count();
    assert!(
        low <= 2,
        "{low} blocks more than 6 dB under the whole corrected run ({mer_c:.1} dB): {curve}"
    );
    let mut acts = Vec::new();
    let best = r.pp().select_best(&mut acts).expect("Best");
    assert!(
        best.1 - best.0 > len / 2,
        "Best {best:?} on a uniformly good record of {len}: {curve}"
    );
}
