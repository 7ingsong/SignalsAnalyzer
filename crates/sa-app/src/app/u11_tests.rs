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
        self.key_with(p, key, Modifiers::NONE);
    }

    fn key_with(&mut self, p: Pos2, key: Key, modifiers: Modifiers) {
        let ev = |pressed| Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers,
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
    // Only without modifiers (exact match): Shift / Alt + Home do nothing here.
    r.key_with(over, Key::Home, Modifiers::SHIFT);
    r.key_with(over, Key::ArrowLeft, Modifiers::ALT);
    assert_eq!(r.probe().sel_bin, Some(last), "modifiers are not ours");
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
    // Home selects the lowest channel (the double-click in the plot sets the channel range,
    // O-38).
    r.key(mid, Key::End);
    r.key(mid, Key::Home);
    assert_eq!(r.probe().sel_bin, r.probe().bins.first().copied());
    assert_eq!(r.probe().view, None);
    let _ = std::fs::remove_dir_all(&d);
}

/// The matrix row (bin coordinate) at screen height `y` for the probe's view.
fn row_at(p: &ChProbe, y: f32) -> f64 {
    let (v0, v1) = p.view.unwrap_or(p.full);
    let (m0, m1) = (v0.max(p.rows.0), v1.min(p.rows.1));
    m0 + f64::from((p.matrix.bottom() - y) / p.matrix.height()) * (m1 - m0)
}

/// A pinch over the matrix keeps the row under the pointer, also from the full view whose
/// spectrum has margin bins without rows; every selection path (keys, Home,
/// matrix click) scrolls the zoomed view to the selected channel; a new analysis over the
/// same bins keeps the zoom.
#[test]
fn matrix_zoom_selection_paths_and_new_analysis() {
    let (mut r, d) = channels_window("matrix");
    let p = r.probe();
    assert_eq!(p.view, None);
    assert!(
        p.full.0 < p.rows.0 || p.full.1 > p.rows.1,
        "the spectrum has margin bins"
    );
    let rows = p.rows.1 - p.rows.0;
    let y = p.matrix.bottom() - 0.5 * p.matrix.height() / rows as f32;
    let at = Pos2::new(p.matrix.center().x, y);
    let before = row_at(&p, y);
    assert!((before - (p.rows.0 + 0.5)).abs() < 1e-3, "{before}");
    r.pinch(at, 2.0);
    let q = r.probe();
    let v = q.view.expect("zoomed");
    assert!((v.1 - v.0 - rows / 2.0).abs() < 1e-6, "{v:?}");
    assert!(
        (row_at(&q, y) - before).abs() < 1e-3,
        "the bottom row stays under the pointer: {} → {}",
        before,
        row_at(&q, y)
    );
    // Zoomed on the low channels: End and Home (lowest channel) scroll the view to the
    // selection.
    let mid = q.plot.center();
    r.key(mid, Key::End);
    let in_view = |p: &ChProbe| {
        let b = p.sel_bin.unwrap() as f64;
        let (v0, v1) = p.view.unwrap_or(p.full);
        v0 <= b - 0.5 && b + 0.5 <= v1
    };
    assert!(in_view(&r.probe()), "{:?}", r.probe().view);
    r.key(mid, Key::Home);
    let q = r.probe();
    assert_eq!(q.sel_bin, q.bins.first().copied());
    assert!(in_view(&q), "{:?}", q.view);
    // A matrix click selects a visible row.
    r.click(Pos2::new(q.matrix.center().x, q.matrix.top() + 3.0));
    assert!(in_view(&r.probe()));
    // Analyze again (same bins): the zoom stays, the selection stays visible.
    let v = r.probe().view.expect("zoomed");
    r.a.ofdms.last_mut().unwrap().press_channels();
    let t0 = Instant::now();
    loop {
        r.frames(1);
        let w = r.a.ofdms.last_mut().unwrap();
        if w.is_settled() && w.has_channels() {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(180), "re-analysis");
        std::thread::sleep(Duration::from_millis(5));
    }
    r.frames(2);
    let q = r.probe();
    assert_eq!(q.view, Some(v), "same bins: the zoom is kept");
    assert!(in_view(&q));
    let _ = std::fs::remove_dir_all(&d);
}

/// With the Symbol slider focused (Tab), ←/→ step the symbol, not the channel; a window on
/// top of the Channels plot gets the keys, not the plot under it.
#[test]
fn focused_widget_and_window_on_top_keep_the_keys() {
    let (mut r, d) = channels_window("focus");
    let p = r.probe();
    let over = p.plot.center();
    r.key(over, Key::Home);
    let sel = r.probe().sel_bin;
    let slider = p.slider.expect("Symbol slider");
    let sym = r.probe().cur_symbol;
    r.a.ctx.memory_mut(|m| m.request_focus(slider));
    r.frames(2);
    r.key(over, Key::ArrowRight);
    let q = r.probe();
    assert!(q.cur_symbol > sym, "the focused slider steps");
    assert_eq!(q.sel_bin, sel, "the channel stays");
    r.a.ctx.memory_mut(|m| m.surrender_focus(slider));
    r.frames(2);
    r.key(over, Key::End);
    assert_ne!(r.probe().sel_bin, sel, "no focus: the keys select channels");
    r.key(over, Key::Home);
    // Another window (a Spectrum of the document) on top of the Channels plot.
    let doc = r.a.ofdms.last().unwrap().doc;
    r.a.handle_action(doc, ViewAction::Spectrum);
    r.frames(6);
    let spec = Id::unique(("spectrum", r.a.spectra.last().expect("spectrum").id));
    let ctx = r.a.ctx.clone();
    let plot = r.probe().plot;
    let hit = (1..20)
        .flat_map(|i| (1..10).map(move |j| (i, j)))
        .map(|(i, j)| {
            Pos2::new(
                plot.left() + plot.width() * i as f32 / 20.0,
                plot.top() + plot.height() * j as f32 / 10.0,
            )
        })
        .find(|&q| ctx.layer_id_at(q).map(|l| l.id) == Some(spec))
        .expect("the Spectrum window covers part of the Channels plot");
    let sel = r.probe().sel_bin;
    r.key(hit, Key::End);
    assert_eq!(r.probe().sel_bin, sel, "the window on top has the pointer");
    let _ = std::fs::remove_dir_all(&d);
}
