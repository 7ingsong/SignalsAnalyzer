//! Workflow tests of OFDM ▸ Channels keyboard and zoom (U-11, GitHub issue #6) on the whole
//! application in a headless egui context with synthetic pointer and key events, on an
//! `sa gen` OFDM signal (test2: 30 π/4-DQPSK channels, LU 80 / LG 16 at 6400 Hz).

use super::*;
use crate::loader::LoadSource;
use crate::ofdm_view::{Auto, ChProbe, Tab};
use egui::{Event, Key, Modifiers, PointerButton, Pos2};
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
        ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f))
            .drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn button(&mut self, p: Pos2, pressed: bool) {
        self.frame(vec![Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        }]);
    }

    fn click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.button(p, true);
        self.button(p, false);
        self.frames(2);
    }

    fn double_click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for _ in 0..2 {
            self.button(p, true);
            self.button(p, false);
        }
        self.frames(3);
    }

    /// One key press (and release) with the pointer at `p`.
    fn key(&mut self, p: Pos2, key: Key) {
        let ev = |pressed| Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers: Modifiers::NONE,
        };
        self.frame(vec![Event::PointerMoved(p), ev(true)]);
        self.frame(vec![ev(false)]);
        self.frames(1);
    }

    /// A plain wheel step (pan) at `p` and the smooth-scroll frames after it.
    fn scroll(&mut self, p: Pos2, delta: egui::Vec2) {
        self.frame(vec![
            Event::PointerMoved(p),
            Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta,
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: Modifiers::NONE,
            },
        ]);
        self.frames(30);
    }

    /// A pinch (zoom factor `f`) at `p`.
    fn pinch(&mut self, p: Pos2, f: f32) {
        self.frame(vec![Event::PointerMoved(p), Event::Zoom(f)]);
        self.frames(2);
    }

    fn pump(&mut self, what: &str, done: impl Fn(&mut SaApp) -> bool) {
        let t0 = Instant::now();
        loop {
            self.a.poll_jobs();
            if done(&mut self.a) && self.a.jobs.is_empty() {
                return;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(180),
                "{what}: timed out; errors {:?}",
                self.a.errors
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn probe(&self) -> ChProbe {
        self.a
            .ofdms
            .last()
            .and_then(|w| w.ch_probe())
            .expect("channel analysis")
    }
}

/// The test2 OFDM recording from sa-gen, its OFDM window on the Channels tab with the
/// analysis done.
fn channels_window(tag: &str) -> (Run, PathBuf) {
    let d = std::env::temp_dir().join(format!("sa-u11-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let p = sa_gen::OfdmParams::test2().with_duration(4.0);
    let path = d.join("ofdm.wav");
    sa_io::write_wav_file_meta(
        &path,
        &sa_gen::ofdm(&p),
        6400.0,
        sa_io::WavSampleFormat::Float32,
        None,
    )
    .unwrap();
    let mut r = Run::new();
    let n = r.a.graph.len();
    r.a.start_load(path.clone(), LoadSource::Wav(ChannelSelection::LEFT));
    r.pump("open", |a| a.graph.len() == n + 1);
    let doc = *r.a.graph.ids().last().unwrap();
    r.frames(3);
    r.a.handle_action(doc, ViewAction::Ofdm);
    r.frames(2);
    {
        let w = r.a.ofdms.last_mut().expect("OFDM window");
        w.tab = Tab::Channels;
        w.set_auto(Auto::Channels);
    }
    let t0 = Instant::now();
    loop {
        r.frames(1);
        let w = r.a.ofdms.last_mut().unwrap();
        if w.is_settled() && w.has_channels() {
            break;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(180),
            "the channel analysis did not finish"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    r.frames(4);
    (r, d)
}

/// ←/→ and Home/End move the red channel cursor while the pointer is over the tab, clamped
/// at both ends; the keys trigger nothing else; with the pointer elsewhere they do nothing.
#[test]
fn keys_move_the_channel_cursor() {
    let (mut r, d) = channels_window("keys");
    let c = r.probe();
    assert_eq!(c.bins.len(), 30);
    let (first, last) = (c.bins[0], *c.bins.last().unwrap());
    assert!(c.plot.is_positive(), "no spectrum plot");
    let over = c.plot.center();
    let docs = r.a.graph.len();
    r.key(over, Key::Home);
    assert_eq!(r.probe().sel_bin, Some(first));
    r.key(over, Key::ArrowLeft);
    assert_eq!(r.probe().sel_bin, Some(first), "clamped at the lowest");
    r.key(over, Key::ArrowRight);
    r.key(over, Key::ArrowRight);
    assert_eq!(r.probe().sel_bin, Some(c.bins[2]));
    r.key(over, Key::ArrowLeft);
    assert_eq!(r.probe().sel_bin, Some(c.bins[1]));
    // The Symbol slider and the rest of the window do not take the keys too.
    let sym = r.probe().cur_symbol;
    r.key(over, Key::End);
    assert_eq!(r.probe().sel_bin, Some(last));
    r.key(over, Key::ArrowRight);
    assert_eq!(r.probe().sel_bin, Some(last), "clamped at the highest");
    assert_eq!(r.probe().cur_symbol, sym);
    // Over the matrix (part of the tab) the keys work too.
    let m = r.probe().matrix;
    r.key(m.center(), Key::Home);
    assert_eq!(r.probe().sel_bin, Some(first));
    assert_eq!(r.a.graph.len(), docs, "no app action");
    // The pointer outside the window (the bottom of the screen is the status bar): nothing.
    r.key(Pos2::new(SCREEN.x - 2.0, SCREEN.y - 2.0), Key::End);
    assert_eq!(r.probe().sel_bin, Some(first));
    let _ = std::fs::remove_dir_all(&d);
}

/// Pinch zooms the channels around the pointer (spectrum and matrix together), scroll pans
/// clamped to the axis, ←/→ keep the selection visible, the ✕ button and a double-click on
/// the channel scale show all channels; the bin numbers show when they fit.
#[test]
fn zoom_pan_and_full_view() {
    let (mut r, d) = channels_window("zoom");
    let c = r.probe();
    let full = c.full;
    assert_eq!(c.view, None);
    assert!(c.labels, "30 channels in ~800 points: the bin numbers fit");
    // Zoom ×4 around the middle of the plot.
    let mid = c.plot.center();
    r.pinch(mid, 4.0);
    let v = r.probe().view.expect("zoomed");
    let want = (full.1 - full.0) / 4.0;
    assert!((v.1 - v.0 - want).abs() < 1e-6, "{v:?} of {full:?}");
    let centre = (full.0 + full.1) / 2.0;
    assert!(
        ((v.0 + v.1) / 2.0 - centre).abs() < 1.0,
        "zoomed around the pointer: {v:?}"
    );
    assert!(r.probe().labels);
    // A huge zoom stops at the minimum span; the labels still fit.
    r.pinch(mid, 1000.0);
    let v = r.probe().view.unwrap();
    assert!((v.1 - v.0 - 4.0).abs() < 1e-6, "{v:?}");
    r.pinch(mid, 0.4);
    // Pan far to the right and left: clamped, the span kept.
    let span = {
        let v = r.probe().view.unwrap();
        v.1 - v.0
    };
    for _ in 0..6 {
        r.scroll(mid, egui::vec2(0.0, -2000.0));
    }
    let v = r.probe().view.unwrap();
    assert!(
        (v.1 - full.1).abs() < 1e-6 && (v.1 - v.0 - span).abs() < 1e-6,
        "{v:?}"
    );
    for _ in 0..6 {
        r.scroll(mid, egui::vec2(0.0, 2000.0));
    }
    let v = r.probe().view.unwrap();
    assert!(
        (v.0 - full.0).abs() < 1e-6 && (v.1 - v.0 - span).abs() < 1e-6,
        "{v:?}"
    );
    // The scroll bar's right arrow moves the view by a tenth of it.
    let bar = r.probe().bar;
    assert!(bar.is_positive());
    r.click(Pos2::new(bar.right() - 5.0, bar.center().y));
    let v = r.probe().view.unwrap();
    assert!(
        (v.0 - full.0 - span / 10.0).abs() < 1e-6 && (v.1 - v.0 - span).abs() < 1e-6,
        "{v:?}"
    );
    // End: the view scrolls to keep the highest channel visible.
    r.key(mid, Key::End);
    let p = r.probe();
    let b = p.sel_bin.unwrap() as f64;
    let v = p.view.unwrap();
    assert!(v.0 <= b - 0.5 && b + 0.5 <= v.1, "{b} not in {v:?}");
    // Zooming over the matrix changes the same view.
    let m = p.matrix.center();
    r.pinch(m, 0.5);
    let v2 = r.probe().view.unwrap_or(full);
    assert!(
        v2.1 - v2.0 > v.1 - v.0 + 1.0,
        "matrix zoom out: {v:?} → {v2:?}"
    );
    // ✕: all channels.
    r.pinch(mid, 3.0);
    assert!(r.probe().view.is_some());
    let x = r.probe().reset;
    assert!(x.is_positive());
    r.click(Pos2::new(x.left() + 10.0, x.center().y));
    assert_eq!(r.probe().view, None, "✕ shows all channels");
    // A double-click on the channel scale: all channels.
    r.pinch(mid, 3.0);
    assert!(r.probe().view.is_some());
    let s = r.probe().scale;
    r.double_click(Pos2::new(s.center().x, s.bottom() - 3.0));
    assert_eq!(r.probe().view, None, "double-click on the scale");
    // A double-click in the plot still selects the lowest channel.
    r.key(mid, Key::End);
    r.double_click(mid);
    assert_eq!(r.probe().sel_bin, r.probe().bins.first().copied());
    assert_eq!(r.probe().view, None);
    let _ = std::fs::remove_dir_all(&d);
}
