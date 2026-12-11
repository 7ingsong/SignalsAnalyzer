//! VMW rework stage 1 (GitHub issue #14): the direct ACF → VMW handoff with the refined lag
//! (V-9) and the VMW colour settings in sessions (V-6), through the app.

use super::*;
use crate::loader::LoadSource;
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;
/// 106.667 ms at 8 kHz in samples (not a whole number).
const P: f64 = 0.106_667 * SR;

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

    fn pump(&mut self, what: &str, done: impl Fn(&SaApp) -> bool) {
        let t0 = Instant::now();
        loop {
            self.a.poll_jobs();
            if done(&self.a) && self.a.jobs.is_empty() {
                return;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(60),
                "{what}: timed out; errors {:?}",
                self.a.errors
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn open(&mut self, path: &Path) -> DocId {
        let n = self.a.graph.len();
        self.a
            .start_load(path.to_path_buf(), LoadSource::Wav(ChannelSelection::LEFT));
        self.pump("open", |a| a.graph.len() == n + 1);
        *self.a.graph.ids().last().unwrap()
    }

    fn wave(&mut self, id: DocId) -> &mut WaveView {
        self.a.views.get_mut(&id).unwrap().wave.as_mut().unwrap()
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-v14-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A frame-periodic signal (period [`P`] samples), 5 s.
fn periodic() -> sa_core::Samples {
    let f0 = SR / P;
    let tones: Vec<(f64, f64, f64)> = (1..=40)
        .map(|h| {
            let h = f64::from(h);
            (
                h * f0,
                0.02 / h.sqrt(),
                (h * 2.399).rem_euclid(std::f64::consts::TAU),
            )
        })
        .collect();
    sa_gen::multitone(SR, 40_000, &tones)
}

/// ACF of the signal, Peak on the first period, `- VMW -` in the ACF window: the source's
/// WaveForm opens in the VMW mode with TS = the refined lag (106.667 ms, not the whole-sample
/// 106.625 ms) and the rows start at the source's first V marker. The VMW palette is saved in
/// the session and restored.
#[test]
fn acf_to_vmw_with_the_refined_lag_and_session() {
    let d = tmp("acf");
    let path = d.join("p.wav");
    sa_io::write_wav_file_meta(
        &path,
        &periodic(),
        SR,
        sa_io::WavSampleFormat::Float32,
        None,
    )
    .unwrap();
    let mut r = Run::new();
    let src = r.open(&path);
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(8000, 16_000);
    let n = r.a.graph.len();
    r.a.start_op(src, Operation::new(OpKind::Acf), OpenAs::Lag);
    r.pump("acf", |a| a.graph.len() == n + 1);
    r.frames(4);
    let acf = *r.a.graph.ids().last().unwrap();
    assert_eq!(r.a.graph.live_parent(acf), Some(src));
    r.a.graph.get_mut(acf).unwrap().selection = Selection::default().with_time(0, 857);
    r.frames(2);
    {
        let node = r.a.graph.get_mut(acf).unwrap();
        let w = r.a.views.get_mut(&acf).unwrap().wave.as_mut().unwrap();
        assert!(w.snap_markers(&mut node.selection, &node.signal, None));
    }
    let sel = r.a.graph.get(acf).unwrap().selection;
    let ts = r.wave(acf).acf_vmw_period(&sel).expect("ACF VMW enabled");
    assert!((ts * SR - P).abs() < 0.01, "{} vs {P}", ts * SR);
    r.a.handle_action(acf, ViewAction::VmwPeriod(ts));
    r.frames(3);
    let w = r.wave(src);
    assert!(w.in_vmw(), "the source's WF in VMW mode");
    let v = w.vmw_mut().unwrap();
    assert!((v.period() - ts).abs() < 1e-15);
    assert!(
        (v.period() * 1000.0 - 106.667).abs() < 0.001,
        "{}",
        v.period()
    );
    assert_eq!(v.start(), 1.0, "rows start at the source's first marker");
    // Colour settings in the session.
    v.apply_kv("palette", "Inferno");
    let st = r.wave(src).session_state();
    let vs = st.vmw.expect("VMW state saved");
    assert_eq!(vs.palette, Some(sa_render::Palette::Inferno));
    let snap = r.a.session_snapshot();
    let choices = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    let mut s = Run::new();
    s.a.restore_session(snap, choices);
    s.pump("restore", |a| {
        a.graph.len() == 2 && a.views.values().all(|v| v.wave.is_some())
    });
    s.frames(4);
    let id2 = *s.a.graph.ids().first().unwrap();
    let w2 = s.wave(id2);
    assert!(w2.in_vmw());
    let v2 = w2.vmw_mut().unwrap();
    assert_eq!(v2.palette(), sa_render::Palette::Inferno);
    assert!((v2.period() - ts).abs() < 1e-12);
    let _ = std::fs::remove_dir_all(&d);
}
