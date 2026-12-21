//! Tester's tests of S-10 (GitHub #45) on the whole application in a headless egui context:
//!
//! * Scale and Avg changes are Undo steps ("sonogram settings"); Undo / Redo restore the
//!   scale, Avg (also in the tile model) and a fixed Top on its own scale;
//! * a session written with PSD / Avg 8 / a fixed Top in dB/Hz restores them through the
//!   session file; an older session file (no `avg`, `level_scale` 1) opens on SA / 1;
//! * U-19: derived windows (Copy, Resample to another rate, Limiter, IqToReal) take over the
//!   Scale and Avg; level-preserving operations keep a fixed Top in dB/Hz, the others switch
//!   to automatic levels on PSD.

use super::*;
use crate::loader::LoadSource;
use crate::sonogram_view::{LEVEL_SCALE_PSD, LEVEL_SCALE_SA, SonoScale, SonoSettings};
use sa_analysis::{OpKind, Operation};
use sa_core::Samples;
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);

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
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, SCREEN)),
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
            assert!(self.a.errors.is_empty(), "{what}: {:?}", self.a.errors);
            if done(&self.a) && self.a.jobs.is_empty() {
                return;
            }
            assert!(t0.elapsed() < Duration::from_secs(120), "{what}: timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn open(&mut self, path: &Path, ch: ChannelSelection) -> DocId {
        let n = self.a.graph.len();
        self.a.start_load(path.to_path_buf(), LoadSource::Wav(ch));
        self.pump("open", |a| a.graph.len() == n + 1);
        let id = *self.a.graph.ids().last().unwrap();
        self.frames(3);
        id
    }

    fn run_op(&mut self, parent: DocId, op: Operation) -> DocId {
        let n = self.a.graph.len();
        let what = format!("op {}", op.kind.name());
        self.a.start_op(parent, op, OpenAs::Sonogram);
        self.pump(&what, |a| a.graph.len() == n + 1);
        let id = *self.a.graph.ids().last().unwrap();
        self.frames(4);
        id
    }

    fn settings(&self, id: DocId) -> SonoSettings {
        self.a.views[&id].sono.settings()
    }

    fn set(&mut self, id: DocId, s: &SonoSettings) {
        self.a.views.get_mut(&id).unwrap().sono.set_settings(s);
        self.frames(3);
    }

    fn model_avg(&self, id: DocId) -> usize {
        self.a.views[&id].sono.session_state().settings.unwrap().avg
    }

    /// A pause longer than the history's coalescing time (separate Undo steps).
    fn pause(&mut self) {
        self.time += 3.0;
        self.frames(2);
    }

    fn command(&mut self, cmd: Command) {
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, cmd);
        self.frames(3);
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-s10t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(d: &Path, name: &str, x: &Samples, sr: f64) -> PathBuf {
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, x, sr, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

fn noisy_tone(sr: f64, secs: f64, complex: bool) -> Samples {
    let len = (sr * secs) as usize;
    let t = if complex {
        sa_gen::complex_tone(sr, len, sr / 8.0, 0.3)
    } else {
        sa_gen::tone(sr, len, sr / 8.0, 0.3, 0.0)
    };
    sa_gen::add_awgn(&t, 10.0, 9)
}

/// PSD, Avg 4, a fixed Top of −35 dB/Hz, Image 45 dB.
fn psd_fixed(base: SonoSettings) -> SonoSettings {
    SonoSettings {
        level_scale: LEVEL_SCALE_PSD,
        avg: 4,
        auto_level: false,
        range_auto: false,
        map: sa_render::LevelMap {
            top_db: -35.0,
            range_db: 45.0,
            alc: false,
        },
        ..base
    }
}

#[test]
fn scale_and_avg_changes_are_undo_steps() {
    let d = tmp("undo");
    let sr = 8000.0;
    let mut r = Run::new();
    let src = r.open(
        &write(&d, "t.wav", &noisy_tone(sr, 4.0, false), sr),
        ChannelSelection::LEFT,
    );
    r.frames(5);
    let s0 = r.settings(src);
    assert_eq!((s0.level_scale, s0.avg), (LEVEL_SCALE_SA, 1));
    // Scale → PSD (the combo calls set_scale).
    r.a.views
        .get_mut(&src)
        .unwrap()
        .sono
        .set_scale(SonoScale::Psd);
    r.frames(5);
    let s1 = r.settings(src);
    assert_eq!(s1.level_scale, LEVEL_SCALE_PSD);
    let l1 = r.a.history.undo_label().map(str::to_string);
    assert!(
        l1.as_deref()
            .is_some_and(|l| l.contains("sonogram settings")),
        "{l1:?}"
    );
    // Avg → 4 (after a pause: its own step).
    r.pause();
    let s2 = SonoSettings { avg: 4, ..s1 };
    r.set(src, &s2);
    r.frames(5);
    assert_eq!(r.settings(src).avg, 4);
    assert_eq!(r.model_avg(src), 4);
    // Undo: Avg 1 (the model too), PSD stays; Undo again: SA.
    r.command(Command::Undo);
    let u1 = r.settings(src);
    assert_eq!((u1.level_scale, u1.avg), (LEVEL_SCALE_PSD, 1), "first Undo");
    assert_eq!(r.a.views[&src].sono.avg(), 1);
    r.command(Command::Undo);
    let u2 = r.settings(src);
    assert_eq!((u2.level_scale, u2.avg), (LEVEL_SCALE_SA, 1), "second Undo");
    assert_eq!(r.a.views[&src].sono.scale(), SonoScale::Sa);
    // Redo twice.
    r.command(Command::Redo);
    assert_eq!(r.a.views[&src].sono.scale(), SonoScale::Psd, "first Redo");
    r.command(Command::Redo);
    assert_eq!(r.settings(src).avg, 4, "second Redo");
    // A fixed Top in dB/Hz, then back to SA with a fixed Top: Undo restores −35 dB/Hz.
    r.pause();
    let fixed = psd_fixed(r.settings(src));
    r.set(src, &fixed);
    r.frames(5);
    r.pause();
    assert_eq!(r.settings(src), fixed);
    r.a.views
        .get_mut(&src)
        .unwrap()
        .sono
        .set_scale(SonoScale::Sa);
    r.frames(5);
    let on_sa = r.settings(src);
    assert_eq!(on_sa.level_scale, LEVEL_SCALE_SA);
    assert!(!on_sa.auto_level);
    assert!(on_sa.map.top_db > 0.0, "SA Top {}", on_sa.map.top_db);
    r.command(Command::Undo);
    assert_eq!(r.settings(src), fixed, "Undo back to the fixed PSD Top");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn session_file_round_trip_and_old_session() {
    let d = tmp("sess");
    let sr = 48_000.0;
    let mut r = Run::new();
    let file = write(&d, "q.wav", &noisy_tone(sr, 2.0, true), sr);
    let src = r.open(&file, ChannelSelection::IQ);
    let want = SonoSettings {
        avg: 8,
        ..psd_fixed(r.settings(src))
    };
    r.set(src, &want);
    r.frames(5);
    let sess = d.join("s.sasession");
    r.a.save_session(sess.clone());
    r.pump("save", |_| sess.exists());
    let text = std::fs::read_to_string(&sess).unwrap();
    let mut s = Run::new();
    s.a.open_session(sess.clone());
    s.pump("restore", |x| x.graph.len() == 1);
    s.frames(5);
    let id = s.a.graph.ids()[0];
    assert_eq!(s.settings(id), want, "session: PSD / Avg 8 / fixed Top");
    assert_eq!(s.a.views[&id].sono.scale(), SonoScale::Psd);
    assert_eq!(s.a.views[&id].sono.avg(), 8);

    // The same session as an older version wrote it: no `avg`, `level_scale` 1 (SA), the
    // fixed Top as SA dB.
    let mut j: serde_json::Value = serde_json::from_str(&text).unwrap();
    let mut n = 0;
    fn strip(v: &mut serde_json::Value, n: &mut usize) {
        match v {
            serde_json::Value::Object(m) => {
                if m.contains_key("level_scale") && m.contains_key("fft_size") {
                    m.remove("avg");
                    m.insert("level_scale".into(), 1.into());
                    if let Some(map) = m.get_mut("map") {
                        map["top_db"] = 70.0.into();
                    }
                    *n += 1;
                }
                for (_, x) in m.iter_mut() {
                    strip(x, n);
                }
            }
            serde_json::Value::Array(a) => {
                for x in a {
                    strip(x, n);
                }
            }
            _ => {}
        }
    }
    strip(&mut j, &mut n);
    assert!(n >= 1, "no sonogram settings in the session file");
    // The view's own copy of the fixed Top.
    fn top(v: &mut serde_json::Value) {
        match v {
            serde_json::Value::Object(m) => {
                if m.contains_key("settings") && m.contains_key("top_db") {
                    m.insert("top_db".into(), 70.0.into());
                }
                for (_, x) in m.iter_mut() {
                    top(x);
                }
            }
            serde_json::Value::Array(a) => a.iter_mut().for_each(top),
            _ => {}
        }
    }
    top(&mut j);
    let old = d.join("old.sasession");
    std::fs::write(&old, serde_json::to_string_pretty(&j).unwrap()).unwrap();
    let mut o = Run::new();
    o.a.open_session(old);
    o.pump("restore old", |x| x.graph.len() == 1);
    o.frames(5);
    let id = o.a.graph.ids()[0];
    let st = o.settings(id);
    assert_eq!((st.level_scale, st.avg), (LEVEL_SCALE_SA, 1), "old session");
    assert_eq!(o.a.views[&id].sono.avg(), 1);
    assert!(!st.auto_level);
    assert_eq!(st.map.top_db, 70.0, "the SA Top as saved");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn derived_windows_take_over_scale_and_avg() {
    let d = tmp("u19");
    let sr = 8000.0;
    let mut r = Run::new();
    let src = r.open(
        &write(&d, "t.wav", &noisy_tone(sr, 4.0, false), sr),
        ChannelSelection::LEFT,
    );
    let want = psd_fixed(r.settings(src));
    r.set(src, &want);
    r.frames(3);
    // Copy: everything kept, the fixed Top in dB/Hz too.
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(4000, 24_000);
    r.frames(2);
    let copy = r.run_op(src, Operation::new(OpKind::Copy));
    let c = r.settings(copy);
    assert_eq!((c.level_scale, c.avg), (LEVEL_SCALE_PSD, 4), "Copy");
    assert!(
        !c.auto_level && c.map.top_db == -35.0,
        "Copy keeps the fixed Top"
    );
    // Resample to 16 kHz: level-preserving, the Top kept in dB/Hz.
    let mut op = Operation::new(OpKind::Resample);
    op.params.sr = Some(16_000.0);
    let res = r.run_op(copy, op);
    let rs = r.settings(res);
    assert_eq!((rs.level_scale, rs.avg), (LEVEL_SCALE_PSD, 4), "Resample");
    assert!(
        !rs.auto_level && rs.map.top_db == -35.0,
        "Resample keeps Top"
    );
    assert_eq!(r.model_avg(res), 4);
    // Limiter: not level-preserving: automatic levels, still PSD / Avg 4.
    let lim = r.run_op(copy, Operation::new(OpKind::Limiter));
    let l = r.settings(lim);
    assert_eq!((l.level_scale, l.avg), (LEVEL_SCALE_PSD, 4), "Limiter");
    assert!(l.auto_level, "Limiter: automatic levels");
    r.frames(10);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn iq_to_real_keeps_psd_and_avg() {
    let d = tmp("iq2r");
    let sr = 48_000.0;
    let mut r = Run::new();
    let src = r.open(
        &write(&d, "q.wav", &noisy_tone(sr, 1.0, true), sr),
        ChannelSelection::IQ,
    );
    let want = SonoSettings {
        avg: 2,
        ..psd_fixed(r.settings(src))
    };
    r.set(src, &want);
    let real = r.run_op(src, Operation::new(OpKind::IqToReal));
    let s = r.settings(real);
    assert_eq!((s.level_scale, s.avg), (LEVEL_SCALE_PSD, 2));
    assert!(!s.auto_level && s.map.top_db == -35.0);
    let _ = std::fs::remove_dir_all(&d);
}
