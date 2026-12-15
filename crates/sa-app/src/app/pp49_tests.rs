//! P-49 (GitHub #26) through the whole app: after the ISD corrector's `Auto` the run goes on
//! with the corrected signal (Corr-ON) — a playing `Start` run continues from its position,
//! a paused one resumes, NonStop keeps looping, without a run one starts; repeated `Auto`
//! presses go on improving while the run continues; Break (of the run or of the corrector)
//! starts nothing; the equalizer (P-46) and the speed (P-40) keep working.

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
                t0.elapsed() < Duration::from_secs(90),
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

    /// The window as the user leaves it before the corrector: QPSK, 1800 Hz, 1000 Bd, Life
    /// at `speed`, the first demodulation done.
    fn window(&mut self, speed: f64) -> u64 {
        let doc = self.open(&multipath_wav());
        self.a.handle_action(doc, ViewAction::PhasePlane);
        self.frames(1);
        {
            let w = self.pp_mut();
            (w.params.carrier, w.params.br, w.params.n_ary) = (1800.0, 1000.0, 4);
            w.life = true;
            w.speed = speed;
            w.dirty = true;
        }
        self.settle("first demodulation", |a| {
            a.phaseplanes[0].result.is_some() && !a.phaseplanes[0].computing
        });
        self.pp().id
    }

    /// `Auto` (or Run to convergence with `steps` > 1) as the button does it.
    fn auto(&mut self, steps: usize) {
        let mut acts = Vec::new();
        self.pp_mut().press_auto(steps, &mut acts);
        let win = self.pp().id;
        assert!(
            acts.iter().any(|a| matches!(a, PpAction::Isd(_))),
            "{acts:?}"
        );
        for a in acts {
            self.a.handle_pp(win, a);
        }
        assert!(self.pp().isd.busy);
    }

    /// Until the corrector's job ended and the run's result is the corrected signal of its
    /// last step.
    fn settle_corrected(&mut self, what: &str) {
        self.settle(what, |a| {
            let w = &a.phaseplanes[0];
            !w.isd.busy && w.corr_on().is_some() && !w.computing && w.shows_corrected()
        });
    }
}

/// QPSK 1000 Bd at 1800 Hz, 8 kHz, 25 dB, 8 s, through `h = [1, 0.4·e^{jπ/3}, 0.2]`.
fn multipath_wav() -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-pp49-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let path = d.join("mp.wav");
    if path.exists() {
        return path;
    }
    let a = std::f64::consts::FRAC_PI_3;
    let x = sa_gen::shaped_with(
        &sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: SR,
            carrier: 1800.0,
            baud: 1000.0,
            len: 64_000,
            amp: 0.3,
            complex: false,
            seed: 41,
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
    let x = sa_gen::add_awgn(&x, 25.0, 42);
    // Each test writes its own copy (tests run in parallel), then moves it in place.
    let tmp = d.join(format!("mp-{:?}.wav", std::thread::current().id()));
    sa_io::write_wav_file_meta(&tmp, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    let _ = std::fs::rename(&tmp, &path);
    path
}

/// A slow run is going; `Auto`: the run keeps playing the old signal during the step, then
/// goes on with the corrected one from where it was (not from the start) and the plane shows
/// the run, not the training symbols. A second `Auto` improves again while the run goes on.
#[test]
fn auto_during_a_run_continues_it_on_the_corrected_signal() {
    let mut r = Run::new();
    r.window(100.0);
    let mer0 = r.pp().result.as_ref().unwrap().stats.mer_db;
    r.pp_mut().press_start();
    r.frames(2);
    r.pp_mut().set_pos(3000.0);
    r.frames(2);
    assert!(r.pp().playing && r.pp().track_run);
    let p0 = r.pp().pos();
    assert!(p0 >= 3000.0, "{p0}");

    r.auto(1);
    // While the step runs the run goes on (the plane shows it, not the training symbols).
    r.frames(3);
    assert!(r.pp().playing && !r.pp().isd.show);
    r.settle_corrected("first Auto");
    let g1 = r.pp().corr_on().unwrap();
    let w = r.pp();
    assert!(w.playing && w.track_run && !w.paused, "the run must go on");
    assert!(!w.isd.show, "the plane shows the run");
    assert!(!w.run_after_auto);
    let p1 = w.pos();
    assert!(p1 >= p0, "continued from {p0}, now {p1}");
    let mer1 = w.result.as_ref().unwrap().stats.mer_db;
    assert!(mer1 > mer0 + 1.0, "{mer0} → {mer1}");
    // It keeps moving.
    r.frames(10);
    assert!(r.pp().pos() > p1, "{} {p1}", r.pp().pos());

    // Second Auto: another step, the run continues on the newer correction.
    let p2 = r.pp().pos();
    r.auto(1);
    r.settle_corrected("second Auto");
    let w = r.pp();
    let g2 = w.corr_on().unwrap();
    assert!(g2 > g1);
    assert!(w.playing && w.track_run);
    assert!(w.pos() >= p2, "{} {p2}", w.pos());
    let mer2 = w.result.as_ref().unwrap().stats.mer_db;
    assert!(mer2 > mer0 + 1.0, "{mer0} → {mer2}");
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
}

/// No run going: after the step a run starts on the corrected signal (with Life it plays
/// from the beginning; without Life the whole corrected run is shown at once).
#[test]
fn auto_without_a_run_starts_one() {
    let mut r = Run::new();
    r.window(100.0);
    assert!(!r.pp().playing && !r.pp().track_run);
    r.auto(1);
    assert!(
        r.pp().isd.show,
        "no run: the training symbols during the step"
    );
    r.settle_corrected("Auto");
    let w = r.pp();
    assert!(w.playing && w.track_run, "a run must start");
    assert!(!w.isd.show);
    assert!(w.pos() < 1000.0, "from the beginning: {}", w.pos());

    // Without Life: the corrected result at once, the run ends with its tracked values.
    r.pp_mut().press_break(&mut Vec::new());
    r.frames(2);
    r.pp_mut().life = false;
    r.auto(1);
    r.settle("Auto without Life", |a| {
        let w = &a.phaseplanes[0];
        !w.isd.busy && !w.computing && w.shows_corrected() && !w.track_run
    });
    let w = r.pp();
    assert!(!w.playing);
    assert_eq!(
        w.result.as_ref().unwrap().params.n_ary,
        4,
        "the corrected signal was demodulated"
    );
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
}

/// NonStop at Speed max keeps looping; a paused run resumes; Run to convergence continues
/// the run too; the equalizer stays on for the corrected run.
#[test]
fn auto_with_nonstop_pause_convergence_and_equalizer() {
    let mut r = Run::new();
    r.window(1.0e6);
    {
        let w = r.pp_mut();
        w.continuous = true;
        w.params.eq.enabled = true;
        w.press_start();
    }
    r.settle("NonStop run", |a| {
        let w = &a.phaseplanes[0];
        !w.computing && w.result_is_current()
    });
    assert!(r.pp().playing, "NonStop keeps playing");
    r.auto(1);
    r.settle_corrected("Auto in NonStop");
    r.frames(3);
    let w = r.pp();
    assert!(w.playing && w.track_run && w.continuous);
    let res = w.result.as_ref().unwrap();
    assert!(res.eq.is_some(), "the equalizer works on the corrected run");

    // Paused: Auto resumes the run.
    r.pp_mut().speed = 50.0;
    r.pp_mut().set_pos(2000.0);
    assert!(r.pp_mut().press_pause());
    r.frames(2);
    assert!(r.pp().paused);
    r.auto(1);
    r.settle_corrected("Auto while paused");
    let w = r.pp();
    assert!(w.playing && !w.paused, "a paused run resumes");
    assert!(w.pos() >= 2000.0, "{}", w.pos());

    // More ▾ ▸ Run to convergence: the run goes on as after Auto.
    let g = r.pp().corr_on().unwrap();
    r.auto(3);
    r.settle_corrected("Run to convergence");
    let w = r.pp();
    assert!(w.corr_on().unwrap() > g);
    assert!(w.playing && w.track_run);
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
}

/// Break of the run while the step computes, or Break of the corrector: no run follows.
#[test]
fn break_drops_the_run_after_auto() {
    let mut r = Run::new();
    r.window(100.0);
    r.pp_mut().press_start();
    r.frames(2);
    r.auto(1);
    // Break of the run during the step.
    let mut acts = Vec::new();
    r.pp_mut().press_break(&mut acts);
    let win = r.pp().id;
    for a in acts {
        r.a.handle_pp(win, a);
    }
    assert!(!r.pp().run_after_auto);
    r.settle("Auto after Break", |a| !a.phaseplanes[0].isd.busy);
    r.frames(3);
    let w = r.pp();
    assert!(w.corr_on().is_some(), "the step itself is done");
    assert!(!w.playing && !w.track_run, "no run after Break");

    // Break of the corrector (IsdStop) on Run to convergence with no run going: the job
    // returns the taps it had (Ok), nothing starts.
    r.auto(40);
    r.a.handle_pp(win, PpAction::IsdStop);
    r.settle("IsdStop", |a| !a.phaseplanes[0].isd.busy);
    r.frames(3);
    let w = r.pp();
    assert!(!w.run_after_auto);
    assert!(
        !w.playing && !w.track_run,
        "no run after the corrector's Break"
    );

    // Stop of the "ISD corrector" job in the status bar: the same.
    r.auto(40);
    let mut stopped = 0;
    for j in
        r.a.jobs
            .iter()
            .filter(|j| j.win == Some((win, WinJob::Isd)))
    {
        j.handle.cancel();
        stopped += 1;
    }
    assert_eq!(stopped, 1);
    r.settle("status bar Stop", |a| !a.phaseplanes[0].isd.busy);
    r.frames(3);
    let w = r.pp();
    assert!(!w.run_after_auto);
    assert!(
        !w.playing && !w.track_run,
        "no run after Stop in the status bar"
    );
}
