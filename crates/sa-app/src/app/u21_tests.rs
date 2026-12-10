//! U-21 (GitHub issue #13): X / Y scales in the WaveForm and ACF / CCF windows, Options ▸ Show
//! scales, and the Harmonics window's scales, on the whole application in a headless egui
//! context with synthetic pointer events.

use super::*;
use crate::loader::LoadSource;
use crate::scales::{AXIS_H, AXIS_W};
use crate::sonogram_view::SonoState;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2};
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);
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

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let ctx = self.a.ctx.clone();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, SCREEN)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
        out.drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn button(&mut self, p: Pos2, button: PointerButton, pressed: bool) {
        self.frame(vec![Event::PointerButton {
            pos: p,
            button,
            pressed,
            modifiers: Modifiers::NONE,
        }]);
    }

    /// Left-drag from `p0` to `p1` in steps, then a pause (one Undo step per drag).
    fn drag(&mut self, p0: Pos2, p1: Pos2) {
        self.frame(vec![Event::PointerMoved(p0)]);
        self.button(p0, PointerButton::Primary, true);
        for k in 1..=10 {
            let p = p0 + (p1 - p0) * (k as f32 / 10.0);
            self.frame(vec![Event::PointerMoved(p)]);
        }
        self.button(p1, PointerButton::Primary, false);
        self.frames(3);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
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

    fn sel(&self, id: DocId) -> Selection {
        self.a.graph.get(id).unwrap().selection
    }

    fn wave(&self, id: DocId) -> &crate::wave_view::WaveView {
        self.a.views[&id].wave.as_ref().expect("WF window")
    }

    /// A document of `len` samples with its WF window open on 2…4 s and the V markers at
    /// 20 000…24 000.
    fn with_wf(&mut self, d: &Path, len: usize) -> DocId {
        let id = self.open(&wav(d, "a.wav", len));
        self.frames(3);
        self.a
            .views
            .get_mut(&id)
            .unwrap()
            .sono
            .restore_session(&SonoState {
                range: Some([2.0, 4.0, 0.0, 4000.0]),
                ..Default::default()
            });
        self.frames(2);
        self.a.handle_action(id, ViewAction::OpenWave);
        self.frames(4);
        assert!(self.a.views[&id].wave_open, "WF window open");
        self.a
            .views
            .get_mut(&id)
            .unwrap()
            .wave
            .as_mut()
            .unwrap()
            .set_time_span((2.0, 4.0));
        self.a.graph.get_mut(id).unwrap().selection =
            Selection::default().with_time(20_000, 24_000);
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
        id
    }

    fn set_scales(&mut self, on: bool) {
        let ctx = self.a.ctx.clone();
        self.a.choose_show_scales(&ctx, on);
        self.frames(3);
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u21-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A QPSK recording from sa-gen: 8 kHz, `len` samples.
fn wav(d: &Path, name: &str, len: usize) -> PathBuf {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1200.0,
        len,
        amp: 0.3,
        complex: false,
        seed: 21,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 30.0, 22);
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

/// Options ▸ Show scales: on by default; switching it applies to an open WF window at once
/// (the plot grows by exactly the scale strips, no ticks are drawn) and is kept in the
/// settings; on again brings the scales back.
#[test]
fn show_scales_option_applies_at_once() {
    let d = tmp("opt");
    let mut r = Run::new();
    assert!(r.a.settings.show_scales, "on by default");
    assert!(crate::scales::show_scales(&r.a.ctx));
    let id = r.with_wf(&d, 80_000);
    let on = r.wave(id).plot_rect();
    let ticks = r.wave(id).scale_ticks_shown();
    assert!(ticks[0].len() >= 2 && ticks[1].len() >= 2, "{ticks:?}");
    assert!(
        ticks[0].iter().all(|t| t.label.ends_with(" s")),
        "{:?}",
        ticks[0]
    );
    r.set_scales(false);
    assert!(!r.a.settings.show_scales);
    assert!(!crate::scales::show_scales(&r.a.ctx));
    let off = r.wave(id).plot_rect();
    assert_eq!(off.left(), on.left() - AXIS_W, "{on:?} {off:?}");
    assert_eq!(off.bottom(), on.bottom() + AXIS_H, "{on:?} {off:?}");
    assert_eq!((off.top(), off.right()), (on.top(), on.right()));
    assert!(r.wave(id).scale_ticks_shown().iter().all(Vec::is_empty));
    // The sonogram keeps its scales either way.
    let sono = r.a.views[&id].sono.last_plot();
    r.set_scales(true);
    assert_eq!(r.wave(id).plot_rect(), on);
    assert_eq!(r.a.views[&id].sono.last_plot(), sono);
    let _ = std::fs::remove_dir_all(&d);
}

/// The WF window's X scale works the document's (shared) V markers as the sonogram's time
/// scale (U-5): between the markers a drag moves both, on a marker only it, elsewhere a new
/// pair; a double-click on the scale gives the full view and keeps the markers.
#[test]
fn wf_time_scale_moves_the_shared_markers() {
    let d = tmp("drag");
    let mut r = Run::new();
    let id = r.with_wf(&d, 80_000);
    let w = r.wave(id);
    let plot = w.plot_rect();
    let (t0, t1) = w.time_span().expect("zoomed to 2…4 s");
    let x_at = |s: usize| plot.left() + ((s as f64 / SR - t0) / (t1 - t0)) as f32 * plot.width();
    let y = plot.bottom() + AXIS_H / 2.0;
    r.drag(pos2(x_at(22_000), y), pos2(x_at(22_000) + 80.0, y));
    let (a, b) = r.sel(id).time.unwrap();
    assert_eq!(b - a, 4000, "both moved");
    assert!(a > 20_500, "moved right: {a}");
    r.drag(pos2(x_at(a), y), pos2(x_at(a) - 40.0, y));
    let (a2, b2) = r.sel(id).time.unwrap();
    assert_eq!(b2, b, "only the first marker moved");
    assert!(a2 < a);
    r.drag(pos2(x_at(30_000), y), pos2(x_at(30_000) + 50.0, y));
    let (a3, b3) = r.sel(id).time.unwrap();
    assert!(a3.abs_diff(30_000) <= 12 && b3 > a3, "new pair {a3}..{b3}");
    // Double-click on the scale: the full view.
    let p = pos2(plot.center().x, y);
    r.frame(vec![Event::PointerMoved(p)]);
    for _ in 0..2 {
        r.button(p, PointerButton::Primary, true);
        r.button(p, PointerButton::Primary, false);
    }
    r.frames(3);
    assert_eq!(r.wave(id).time_span(), None, "full view");
    assert_eq!(r.sel(id).time, Some((a3, b3)), "markers kept");
    let _ = std::fs::remove_dir_all(&d);
}

/// The Harmonics (X^N) window is a sonogram body: it has its time scale under the plot and its
/// frequency scale (relative to the Carrier field) left of it, also with Show scales off.
#[test]
fn harmonics_window_keeps_its_scales() {
    let d = tmp("harm");
    let mut r = Run::new();
    let src = r.open(&wav(&d, "a.wav", 16_000));
    r.frames(3);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(2000, 12_000)
        .with_freq(1000.0, 2600.0);
    r.a.handle_action(src, ViewAction::Harmonics);
    r.frames(4);
    r.pump("X^N", |x| {
        x.harmonics.iter().all(|h| h.q.is_some() && !h.computing)
    });
    r.frames(4);
    let plot = |r: &mut Run| {
        r.a.harmonics
            .last_mut()
            .unwrap()
            .sono_mut()
            .unwrap()
            .last_plot()
    };
    let on = plot(&mut r);
    assert!(on.width() > 100.0 && on.height() > 50.0, "{on:?}");
    r.set_scales(false);
    assert_eq!(
        plot(&mut r),
        on,
        "Show scales does not change the Harmonics window"
    );
    r.set_scales(true);
    let _ = std::fs::remove_dir_all(&d);
}
