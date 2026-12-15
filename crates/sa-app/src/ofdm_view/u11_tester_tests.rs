//! Tester's tests of U-11 (OFDM ▸ Channels: keys, zoom, scroll bar, bin numbers) on one OFDM
//! window in a headless egui context, on `sa gen` OFDM signals: few channels (6), many
//! channels (DRM-like, 101 with pilots), two channel blocks with a gap (two aligned `sa gen`
//! OFDM signals summed), and injected edge cases (no channel, a single channel).
//!
//! The window's `ui` is the root UI here (no MDI): the tests read the private state through
//! the module's own fields, and the drawn bin numbers from the painted shapes.

use super::*;
use egui::{Event, Key, Modifiers, PointerButton};
use sa_core::Samples;
use std::time::{Duration, Instant};

/// One OFDM window drawn as the whole screen.
struct H {
    ctx: egui::Context,
    w: OfdmWin,
    time: f64,
    size: Vec2,
    /// Painted shapes of the last frame.
    shapes: Vec<egui::epaint::ClippedShape>,
    /// Accessibility nodes of the last frame (role, label, rect).
    nodes: Vec<(egui::Role, Option<String>, Rect)>,
}

impl H {
    fn new(samples: Samples, sr: f64) -> H {
        let s = Signal::new(samples, sr, "u11");
        let mut w = OfdmWin::new(1, DocId(1), "u11", s, Selection::default());
        w.set_auto(Auto::Channels);
        let mut h = H {
            ctx: egui::Context::default(),
            w,
            time: 0.0,
            size: Vec2::new(1400.0, 900.0),
            shapes: Vec::new(),
            nodes: Vec::new(),
        };
        h.wait("auto chain");
        h.w.tab = Tab::Channels;
        h.frames(3);
        h
    }

    /// Poll the jobs until the window settles (the channel analysis done).
    fn wait(&mut self, what: &str) {
        let t0 = Instant::now();
        loop {
            if self.w.is_settled() {
                return;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(180),
                "{what}: the OFDM window did not settle (error {:?})",
                self.w.error
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let w = &mut self.w;
        self.ctx.enable_accesskit();
        let mut out = self.ctx.run_ui(input, |ui| {
            let _ = w.ui(ui);
        });
        self.shapes = std::mem::take(&mut out.shapes);
        self.nodes = out
            .platform_output
            .accesskit_update
            .as_ref()
            .map(|u| {
                u.nodes
                    .iter()
                    .filter_map(|(_, n)| {
                        let b = n.bounds()?;
                        Some((
                            n.role(),
                            n.label().map(str::to_string),
                            Rect::from_min_max(
                                Pos2::new(b.x0 as f32, b.y0 as f32),
                                Pos2::new(b.x1 as f32, b.y1 as f32),
                            ),
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default();
        out.drop_without_applying_deltas();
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

    /// `n` presses of `key` in one frame (the first a press, the others key repeats), with the
    /// pointer at `p`, then the release.
    fn keys(&mut self, p: Pos2, key: Key, n: usize) {
        let mut ev = vec![Event::PointerMoved(p)];
        for i in 0..n {
            ev.push(Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: i > 0,
                modifiers: Modifiers::NONE,
            });
        }
        self.frame(ev);
        self.frame(vec![Event::Key {
            key,
            physical_key: None,
            pressed: false,
            repeat: false,
            modifiers: Modifiers::NONE,
        }]);
        self.frames(1);
    }

    fn key(&mut self, p: Pos2, key: Key) {
        self.keys(p, key, 1);
    }

    fn pinch(&mut self, p: Pos2, f: f32) {
        self.frame(vec![Event::PointerMoved(p), Event::Zoom(f)]);
        self.frames(2);
    }

    /// A plain wheel step (pan) and the smooth-scroll frames after it.
    fn scroll(&mut self, p: Pos2, delta: Vec2) {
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

    fn p(&self) -> ChProbe {
        self.w.ch_probe().expect("channel analysis")
    }

    /// Replace the channel result by `a` (as a finished channel job does).
    fn inject(&mut self, a: ChannelAnalysis) {
        self.w.set_channels(a);
        self.frames(3);
    }

    /// The bin numbers drawn under the channel strip: (bin, screen rectangle), by x.
    fn drawn_labels(&self) -> Vec<(i64, Rect)> {
        let s = self.p().scale;
        let mut out = Vec::new();
        fn walk(shape: &egui::Shape, s: Rect, out: &mut Vec<(i64, Rect)>) {
            match shape {
                egui::Shape::Vec(v) => v.iter().for_each(|x| walk(x, s, out)),
                egui::Shape::Text(t) => {
                    let r = t.visual_bounding_rect();
                    let c = r.center();
                    if c.y > s.top() + 8.0
                        && c.y < s.bottom() + 2.0
                        && c.x > s.left() - 60.0
                        && c.x < s.right() + 60.0
                        && let Ok(b) = t.galley.text().trim().parse::<i64>()
                    {
                        out.push((b, r));
                    }
                }
                _ => {}
            }
        }
        // Only the channel scale's painter (clipped to it): a number of the next column (the
        // constellation) may come near when the spectrum title wraps in a narrow window.
        for c in self.shapes.iter().filter(|c| c.clip_rect == s) {
            walk(&c.shape, s, &mut out);
        }
        out.sort_by(|a, b| a.1.center().x.total_cmp(&b.1.center().x));
        out
    }
}

fn add(a: &Samples, b: &Samples) -> Samples {
    match (a, b) {
        (Samples::Real(a), Samples::Real(b)) => {
            Samples::Real(a.iter().zip(b.iter()).map(|(x, y)| x + y).collect())
        }
        _ => panic!("real signals expected"),
    }
}

/// test2 (LU 80 / LG 16 at 6400 Hz) with `channels` channels from `first_bin`.
fn test2(channels: usize, first_bin: i64, seed: u64) -> sa_gen::OfdmParams {
    let mut p = sa_gen::OfdmParams::test2().with_duration(4.0);
    p.channels = channels;
    p.first_bin = first_bin;
    p.seed = seed;
    p
}

fn in_view(p: &ChProbe) -> bool {
    let Some(b) = p.sel_bin else {
        return true;
    };
    let (v0, v1) = p.view.unwrap_or(p.full);
    v0 <= b as f64 - 0.5 + 1e-9 && b as f64 + 0.5 <= v1 + 1e-9
}

/// The view is finite, inside the axis and at least the minimum span (or the whole axis).
fn sane(p: &ChProbe) {
    let (f0, f1) = p.full;
    assert!(
        f0.is_finite() && f1.is_finite() && f1 > f0,
        "full {:?}",
        p.full
    );
    if let Some((v0, v1)) = p.view {
        assert!(v0.is_finite() && v1.is_finite(), "NaN view {:?}", p.view);
        assert!(
            v0 >= f0 - 1e-9 && v1 <= f1 + 1e-9,
            "{:?} outside {:?}",
            p.view,
            p.full
        );
        let min = MIN_CHAN_SPAN.min(f1 - f0);
        assert!(
            v1 - v0 >= min - 1e-9,
            "span below the minimum: {:?}",
            p.view
        );
        assert!(p.view != Some(p.full), "a full view must be None");
    }
    for r in [p.plot, p.scale, p.bar, p.matrix] {
        assert!(r.is_finite() && r.is_positive(), "{r:?}");
    }
}

/// U-11 on few channels (6, bins 10…15): every key press is one step, key repeats in one frame
/// included, clamped at both ends without wrapping; Home / End give the extremes.
#[test]
fn few_channels_key_repeat_clamps() {
    let p = test2(6, 10, 3);
    let mut h = H::new(sa_gen::ofdm(&p), 6400.0);
    let q = h.p();
    assert_eq!(
        q.bins,
        (10..=15).collect::<Vec<_>>(),
        "ground truth channels"
    );
    sane(&q);
    let over = q.plot.center();
    h.key(over, Key::Home);
    assert_eq!(h.p().sel_bin, Some(10));
    h.keys(over, Key::ArrowRight, 3);
    assert_eq!(
        h.p().sel_bin,
        Some(13),
        "3 presses (2 repeats) in one frame"
    );
    h.keys(over, Key::ArrowRight, 50);
    assert_eq!(h.p().sel_bin, Some(15), "clamped at the highest (no wrap)");
    h.keys(over, Key::ArrowLeft, 2);
    assert_eq!(h.p().sel_bin, Some(13));
    h.keys(over, Key::ArrowLeft, 50);
    assert_eq!(h.p().sel_bin, Some(10), "clamped at the lowest (no wrap)");
    h.keys(over, Key::End, 3);
    assert_eq!(h.p().sel_bin, Some(15));
    h.keys(over, Key::Home, 2);
    assert_eq!(h.p().sel_bin, Some(10));
    // Few channels: the bin numbers fit at full view.
    assert!(h.p().labels);
    let drawn = h.drawn_labels();
    assert_eq!(
        drawn.iter().map(|d| d.0).collect::<Vec<_>>(),
        (10..=15).collect::<Vec<_>>()
    );
    // Zoom: the axis has the 6 channels ± 4 margin bins (≥ 14 bins); zoom to the minimum and
    // pan to both ends.
    h.pinch(over, 1e4);
    let v = h.p().view.expect("zoomed");
    assert!((v.1 - v.0 - MIN_CHAN_SPAN).abs() < 1e-6, "{v:?}");
    for _ in 0..4 {
        h.scroll(over, Vec2::new(0.0, -3000.0));
    }
    let q = h.p();
    sane(&q);
    assert!((q.view.unwrap().1 - q.full.1).abs() < 1e-6, "{:?}", q.view);
    for _ in 0..4 {
        h.scroll(over, Vec2::new(0.0, 3000.0));
    }
    let q = h.p();
    sane(&q);
    assert!((q.view.unwrap().0 - q.full.0).abs() < 1e-6, "{:?}", q.view);
    // End from the left end: the view follows to the highest channel.
    h.key(over, Key::End);
    assert!(in_view(&h.p()), "{:?}", h.p().view);
    // A large zoom-out returns to all channels (None), not a near-full view.
    h.pinch(over, 1e-4);
    assert_eq!(h.p().view, None);
}

/// U-11 on many channels (DRM-like: 101 channels, 3 boosted pilots, service symbols): the
/// keys step over pilots like any channel; the bin numbers are hidden while they would
/// overlap and shown when zoomed in; the minimum span and both ends of the pan hold.
#[test]
fn many_channels_with_pilots() {
    let p = sa_gen::OfdmParams::drm(12000.0).with_duration(4.0);
    let mut h = H::new(sa_gen::ofdm(&p), 12000.0);
    let q = h.p();
    let truth: Vec<i64> = (22..22 + 101).collect();
    assert_eq!(q.bins, truth, "ground truth channels");
    assert_eq!(
        h.w.ch
            .as_ref()
            .unwrap()
            .pilots
            .iter()
            .map(|p| p.bin)
            .collect::<Vec<_>>(),
        vec![22 + 17, 22 + 50, 22 + 83],
        "ground truth pilots"
    );
    sane(&q);
    let over = q.plot.center();
    // Walk from the lowest to the highest one key at a time: every channel, pilots included.
    h.key(over, Key::Home);
    let mut seen = vec![h.p().sel_bin.unwrap()];
    for _ in 0..105 {
        h.key(over, Key::ArrowRight);
        seen.push(h.p().sel_bin.unwrap());
    }
    seen.dedup();
    assert_eq!(seen, truth, "→ visits every channel once, then stays");
    // 101 labels of 2–3 digits in ~860 points cannot fit: none drawn.
    assert!(!h.p().labels);
    assert!(h.drawn_labels().is_empty(), "{:?}", h.drawn_labels());
    // Zoom in until they fit.
    let mut shown = false;
    for _ in 0..12 {
        h.pinch(over, 1.5);
        let q = h.p();
        sane(&q);
        let d = h.drawn_labels();
        assert_eq!(q.labels, !d.is_empty());
        if q.labels {
            shown = true;
            break;
        }
    }
    assert!(shown, "zoomed in, the bin numbers show: {:?}", h.p().view);
    // Minimum span, then pan to both ends.
    h.pinch(over, 1e6);
    let span = {
        let v = h.p().view.unwrap();
        v.1 - v.0
    };
    assert!((span - MIN_CHAN_SPAN).abs() < 1e-6);
    for _ in 0..40 {
        h.scroll(over, Vec2::new(0.0, -5000.0));
    }
    let q = h.p();
    sane(&q);
    let v = q.view.unwrap();
    assert!(
        (v.1 - q.full.1).abs() < 1e-6 && (v.1 - v.0 - span).abs() < 1e-6,
        "right end: {v:?} of {:?}",
        q.full
    );
    for _ in 0..40 {
        h.scroll(over, Vec2::new(0.0, 5000.0));
    }
    let q = h.p();
    let v = q.view.unwrap();
    assert!(
        (v.0 - q.full.0).abs() < 1e-6 && (v.1 - v.0 - span).abs() < 1e-6,
        "left end: {v:?}"
    );
    // Home / End jump across the whole axis and keep the selection visible.
    h.key(over, Key::End);
    assert!(in_view(&h.p()) && h.p().sel_bin == Some(122));
    h.key(over, Key::Home);
    assert!(in_view(&h.p()) && h.p().sel_bin == Some(22));
    // The scroll bar thumb dragged to the far right: the view at the right end, span kept.
    let bar = h.p().bar;
    let x0 = bar.left() + 20.0;
    h.time += 1.0;
    h.frame(vec![Event::PointerMoved(Pos2::new(x0, bar.center().y))]);
    h.button(Pos2::new(x0, bar.center().y), true);
    for k in 1..=10 {
        h.frame(vec![Event::PointerMoved(Pos2::new(
            x0 + (bar.right() + 200.0 - x0) * k as f32 / 10.0,
            bar.center().y,
        ))]);
    }
    h.button(Pos2::new(bar.right() + 200.0, bar.center().y), false);
    h.frames(2);
    let q = h.p();
    sane(&q);
    let v = q.view.expect("still zoomed");
    assert!(
        (v.1 - v.0 - span).abs() < 1e-6,
        "the bar keeps the span: {v:?}"
    );
    assert!(
        (v.1 - q.full.1).abs() < 1e-3,
        "the bar dragged past its end: the right end, {v:?} of {:?}",
        q.full
    );
}

/// Two `sa gen` OFDM signals with the same timing summed: channel blocks 5…12 and 21…28 with
/// a gap of 8 bins. ←/→ jump the gap; a click in the gap selects that bin (O-38), one on the
/// channel strip under it the nearest channel, ←/→ from the gap bin the channel below / above
/// it; End from a
/// zoomed view of the low block scrolls to the high block.
#[test]
fn gapped_channel_set() {
    let a = sa_gen::ofdm(&test2(8, 5, 1));
    let b = sa_gen::ofdm(&test2(8, 21, 2));
    let mut h = H::new(add(&a, &b), 6400.0);
    let q = h.p();
    let truth: Vec<i64> = (5..=12).chain(21..=28).collect();
    assert_eq!(q.bins, truth, "ground truth channels");
    let over = q.plot.center();
    h.key(over, Key::Home);
    h.keys(over, Key::ArrowRight, 7);
    assert_eq!(h.p().sel_bin, Some(12));
    h.key(over, Key::ArrowRight);
    assert_eq!(h.p().sel_bin, Some(21), "→ jumps the gap");
    h.key(over, Key::ArrowLeft);
    assert_eq!(h.p().sel_bin, Some(12), "← jumps the gap back");
    // The labels are drawn for the channels only (none in the gap) and do not overlap.
    let d = h.drawn_labels();
    assert_eq!(d.iter().map(|x| x.0).collect::<Vec<_>>(), truth);
    for w in d.windows(2) {
        assert!(w[0].1.right() <= w[1].1.left(), "{w:?}");
    }
    // A click in the middle of the gap (bin 15, nearer to 12 than to 21): the spectrum
    // selects the bin itself (O-38), the channel strip the nearest channel.
    let x_of = |q: &ChProbe, b: f64| {
        let (v0, v1) = q.view.unwrap_or(q.full);
        q.plot.left() + ((b - v0) / (v1 - v0)) as f32 * q.plot.width()
    };
    let q = h.p();
    h.click(Pos2::new(x_of(&q, 15.0), q.plot.center().y));
    assert_eq!(h.p().sel_bin, Some(15), "the spectrum: bin 15 itself");
    h.key(over, Key::ArrowRight);
    assert_eq!(h.p().sel_bin, Some(21), "→ from the gap: the channel above");
    h.click(Pos2::new(x_of(&q, 18.0), q.plot.center().y));
    assert_eq!(h.p().sel_bin, Some(18), "the spectrum: bin 18 itself");
    h.key(over, Key::ArrowLeft);
    assert_eq!(h.p().sel_bin, Some(12), "← from the gap: the channel below");
    h.click(Pos2::new(x_of(&q, 15.0), q.scale.center().y));
    assert_eq!(
        h.p().sel_bin,
        Some(12),
        "the strip: nearest channel to bin 15"
    );
    h.click(Pos2::new(x_of(&q, 18.0), q.scale.center().y));
    assert_eq!(
        h.p().sel_bin,
        Some(21),
        "the strip: nearest channel to bin 18"
    );
    // Zoom on the low block (pointer over bin 7), then End and ← across the gap.
    h.key(over, Key::Home);
    let q = h.p();
    h.pinch(Pos2::new(x_of(&q, 7.0), q.plot.center().y), 1e4);
    let q = h.p();
    let v = q.view.unwrap();
    assert!(
        v.0 < 7.0 && 7.0 < v.1,
        "zoom around the pointer's bin: {v:?}"
    );
    h.key(over, Key::End);
    assert!(in_view(&h.p()), "End: {:?}", h.p().view);
    h.keys(over, Key::ArrowLeft, 8);
    assert_eq!(h.p().sel_bin, Some(12));
    assert!(in_view(&h.p()), "← across the gap: {:?}", h.p().view);
    sane(&h.p());
}

/// Injected edge cases: an analysis without channels and one with a single channel. No
/// panic, no NaN; the keys do nothing / stay on the one channel; zoom, pan, ✕ and the
/// double-clicks keep the view sane.
#[test]
fn empty_and_single_channel_sets() {
    let p = test2(6, 10, 3);
    let mut h = H::new(sa_gen::ofdm(&p), 6400.0);
    let base = (**h.w.ch.as_ref().unwrap()).clone();
    // No channels.
    let mut a = base.clone();
    a.channel_bins.clear();
    a.modulation.clear();
    a.pilots.clear();
    h.w.sel_bin = None;
    h.inject(a);
    let q = h.p();
    assert_eq!(q.sel_bin, None);
    sane(&q);
    let over = q.plot.center();
    for k in [Key::ArrowRight, Key::ArrowLeft, Key::Home, Key::End] {
        h.keys(over, k, 3);
        assert_eq!(h.p().sel_bin, None, "{k:?} without channels");
    }
    assert!(h.drawn_labels().is_empty());
    h.pinch(over, 1e6);
    sane(&h.p());
    h.scroll(over, Vec2::new(0.0, -1e5));
    sane(&h.p());
    h.scroll(over, Vec2::new(0.0, 1e5));
    sane(&h.p());
    let m = h.p().matrix.center();
    h.pinch(m, 3.0);
    sane(&h.p());
    h.scroll(m, Vec2::new(0.0, 500.0));
    sane(&h.p());
    // A double-click sets the first line of the channel range (O-38) on the bin under it.
    h.double_click(over);
    assert!(h.w.ch_range.is_some_and(|g| g.second.is_none()));
    sane(&h.p());
    let s = h.p().scale;
    h.double_click(Pos2::new(s.center().x, s.bottom() - 3.0));
    assert_eq!(h.p().view, None);
    h.pinch(over, 2.0);
    let x = h.p().reset;
    h.click(Pos2::new(x.left() + 10.0, x.center().y));
    assert_eq!(h.p().view, None, "✕");
    // A click in the plot without channels selects the clicked bin (nothing nearer).
    h.click(over);
    let q = h.p();
    sane(&q);
    if let Some(b) = q.sel_bin {
        assert!(q.full.0 < b as f64 && (b as f64) < q.full.1, "{b}");
    }
    // A single channel (bin 12).
    let mut a = base.clone();
    a.channel_bins = vec![12];
    a.modulation.retain(|m| m.bin == 12);
    a.pilots.clear();
    h.inject(a);
    let q = h.p();
    assert_eq!(q.sel_bin, Some(12), "the only channel is selected");
    sane(&q);
    for k in [Key::ArrowRight, Key::ArrowLeft, Key::Home, Key::End] {
        h.keys(over, k, 5);
        assert_eq!(h.p().sel_bin, Some(12), "{k:?} with one channel");
    }
    assert_eq!(
        h.drawn_labels().iter().map(|d| d.0).collect::<Vec<_>>(),
        vec![12]
    );
    h.pinch(over, 1e6);
    let q = h.p();
    sane(&q);
    let span = q.view.map_or(q.full.1 - q.full.0, |v| v.1 - v.0);
    assert!((span - MIN_CHAN_SPAN).abs() < 1e-6, "{:?}", q.view);
    for d in [-1e5, 1e5] {
        h.scroll(over, Vec2::new(0.0, d));
        let q = h.p();
        sane(&q);
        let v = q.view.unwrap();
        assert!(
            (v.0 - q.full.0).abs() < 1e-6 || (v.1 - q.full.1).abs() < 1e-6,
            "pan to an end: {v:?} of {:?}",
            q.full
        );
    }
    h.key(over, Key::End);
    assert!(in_view(&h.p()), "{:?}", h.p().view);
    h.double_click(over);
    // The click selected the bin under the pointer (O-38), the first line went on it.
    let first = h.w.ch_range.unwrap().first;
    assert_eq!(h.p().sel_bin, Some(first));
    assert!(in_view(&h.p()));
    h.key(over, Key::Home);
    assert_eq!(h.p().sel_bin, Some(12));
    assert!(in_view(&h.p()));
}

/// U-11: zoomed in, the selected channel is always visible after every kind of selection:
/// keys (Home included), a click on the spectrum and on the channel scale, a
/// matrix click, a pick in the modulation table and a new result that drops the selected
/// channel.
#[test]
fn every_selection_path_keeps_the_channel_visible() {
    let p = sa_gen::OfdmParams::test2().with_duration(4.0);
    let mut h = H::new(sa_gen::ofdm(&p), 6400.0);
    let q = h.p();
    assert_eq!(q.bins, (5..=34).collect::<Vec<_>>());
    let over = q.plot.center();
    // Zoom to the minimum span on the high channels.
    h.key(over, Key::End);
    let x_hi = q.plot.right() - 5.0;
    h.pinch(Pos2::new(x_hi, over.y), 1e4);
    assert!(h.p().view.is_some());
    // (A zoom is not a selection: it is around the pointer and may leave the cursor out.)
    // Keys.
    for k in [Key::Home, Key::End, Key::ArrowLeft] {
        h.key(over, k);
        assert!(in_view(&h.p()), "{k:?}: {:?}", h.p().view);
    }
    // Home: the lowest channel, the view follows (the plot's double-click is the channel
    // range, O-38).
    h.key(over, Key::Home);
    let q = h.p();
    assert_eq!(q.sel_bin, Some(5));
    assert!(in_view(&q), "{:?}", q.view);
    // Clicks on the spectrum and on the channel scale select a visible channel.
    h.click(Pos2::new(q.plot.right() - 3.0, q.plot.center().y));
    assert!(in_view(&h.p()), "{:?}", h.p());
    let s = h.p().scale;
    h.click(Pos2::new(s.left() + 3.0, s.bottom() - 3.0));
    assert!(in_view(&h.p()), "scale click: {:?}", h.p());
    // A matrix click at the top row of the view.
    let m = h.p().matrix;
    h.click(Pos2::new(m.center().x, m.top() + 2.0));
    assert!(in_view(&h.p()), "matrix click: {:?}", h.p());
    // The modulation table: a pick of a channel far outside the view.
    h.key(over, Key::End);
    let v_before = h.p().view.unwrap();
    assert!(
        v_before.0 > 6.0,
        "zoomed on the high channels: {v_before:?}"
    );
    let row = h
        .nodes
        .iter()
        .filter(|(r, l, _)| *r == egui::Role::Button && l.as_deref() == Some("6"))
        .map(|x| x.2)
        .next();
    let Some(row) = row else {
        panic!(
            "modulation table row \"6\" not found: {:?}",
            h.nodes
                .iter()
                .filter(|n| n.0 == egui::Role::Button)
                .collect::<Vec<_>>()
        );
    };
    h.click(row.center());
    let q = h.p();
    assert_eq!(q.sel_bin, Some(6), "table pick");
    assert!(in_view(&q), "table pick: {:?}", q.view);
    // A new result over the same bins without the selected channel: a new selection, visible.
    let mut a = (**h.w.ch.as_ref().unwrap()).clone();
    a.channel_bins.retain(|&b| b != 6);
    a.modulation.retain(|m| m.bin != 6);
    let v = h.p().view;
    h.inject(a);
    let q = h.p();
    assert_ne!(q.sel_bin, Some(6));
    assert!(
        q.bins.contains(&q.sel_bin.unwrap()),
        "the cursor is a channel"
    );
    assert!(q.view.is_some() && q.view.map(|x| x.1 - x.0) == v.map(|x| x.1 - x.0));
    assert!(in_view(&q), "new result: {:?} sel {:?}", q.view, q.sel_bin);
}

/// U-11 new analysis: Find CT gives the candidates; another LU picked (as a double-click on
/// its row: select + Analyze) → a new bin axis → all channels, and the red cursor is one of
/// the new channels (or none). The same LU again over the same bins keeps the zoom.
#[test]
fn another_lu_resets_the_view_and_the_cursor_stays_valid() {
    let p = sa_gen::OfdmParams::test2().with_duration(4.0);
    let mut h = H::new(sa_gen::ofdm(&p), 6400.0);
    let c0 = h.w.cand.expect("candidate");
    assert_eq!((c0.lu, c0.lg), (80, 16));
    let over = h.p().plot.center();
    h.key(over, Key::End);
    h.pinch(over, 4.0);
    assert!(h.p().view.is_some());
    let cands = h.w.ct_result.as_ref().unwrap().candidates.clone();
    // Another LU: a Find CT candidate if there is one, otherwise the same LS split as LU 64 /
    // LG 32 (a user's wrong guess).
    let other = cands.iter().find(|c| c.lu != c0.lu).copied().unwrap_or({
        let mut c = c0;
        c.lu = 64;
        c.lg = 32;
        c.shift = c.sr / 64.0;
        c.k = 0.5;
        c
    });
    eprintln!(
        "candidates {:?}, other LU {} LG {}",
        cands.iter().map(|c| (c.lu, c.lg, c.ls)).collect::<Vec<_>>(),
        other.lu,
        other.lg
    );
    let full_before = h.p().full;
    h.w.select(other);
    h.w.press_channels();
    h.wait("channels of the other LU");
    h.frames(3);
    let q = h.p();
    assert_eq!(h.w.chp.unwrap().lu, other.lu);
    assert_ne!(q.full, full_before, "another LU: another bin axis");
    assert_eq!(q.view, None, "another bin range shows all channels");
    sane(&q);
    match q.sel_bin {
        Some(b) => assert!(
            q.bins.contains(&b),
            "cursor {b} not a channel of {:?}",
            q.bins
        ),
        None => assert!(q.bins.is_empty()),
    }
    // The keys work on the new channel set.
    if let (Some(&f), Some(&l)) = (q.bins.first(), q.bins.last()) {
        h.key(over, Key::End);
        assert_eq!(h.p().sel_bin, Some(l));
        h.key(over, Key::Home);
        assert_eq!(h.p().sel_bin, Some(f));
    }
    // Back to the first LU: again another axis → all channels.
    h.pinch(over, 3.0);
    h.w.select(c0);
    h.w.press_channels();
    h.wait("channels of LU 80");
    h.frames(3);
    let q = h.p();
    assert_eq!(q.full, full_before);
    assert_eq!(q.view, None);
    assert!(q.bins.contains(&q.sel_bin.unwrap()));
    // The same LU again (same bins): the zoom stays, the cursor visible.
    // Zoomed around the centre, the cursor on a visible channel (so nothing has to scroll).
    h.pinch(over, 3.0);
    let v = h.p().view.expect("zoomed");
    let mid = h
        .p()
        .bins
        .iter()
        .copied()
        .find(|&b| b as f64 > v.0 + 1.0)
        .unwrap();
    h.w.select_bin(&h.w.ch.clone().unwrap(), Some(mid));
    h.frames(2);
    assert!(in_view(&h.p()));
    h.w.press_channels();
    h.wait("channels again");
    h.frames(3);
    let q = h.p();
    if q.sel_bin == Some(mid) {
        assert_eq!(
            q.view,
            Some(v),
            "same bins, cursor visible: the view is kept"
        );
    } else {
        let w = q.view.expect("same bins: still zoomed");
        assert!((w.1 - w.0 - (v.1 - v.0)).abs() < 1e-9, "{w:?} vs {v:?}");
    }
    assert!(in_view(&q), "{:?} sel {:?}", q.view, q.sel_bin);
}

/// U-11 bin numbers: at many window widths and zoom levels, the numbers drawn under the
/// channel strip never overlap, are drawn for all visible channels or none, and `labels`
/// reports what was drawn.
#[test]
fn bin_labels_never_overlap_at_any_width() {
    // I/Q with negative bins (labels "-20"…"19", the widest).
    let mut iq = test2(40, -20, 4);
    iq.complex = true;
    let sigs = [
        (sa_gen::ofdm(&iq), 6400.0, "iq"),
        (sa_gen::ofdm(&test2(30, 5, 1)), 6400.0, "test2"),
        (
            sa_gen::ofdm(&sa_gen::OfdmParams::drm(12000.0).with_duration(3.0)),
            12000.0,
            "drm",
        ),
    ];
    let mut checked = 0;
    let mut shown = 0;
    for (s, sr, name) in sigs {
        let mut h = H::new(s, sr);
        if name == "iq" {
            let b = &h.p().bins;
            assert!(b.first().is_some_and(|&f| f < 0), "negative bins: {b:?}");
        }
        for width in [
            360.0, 480.0, 600.0, 750.0, 900.0, 1100.0, 1400.0, 1900.0, 2600.0,
        ] {
            h.size = Vec2::new(width, 900.0);
            h.w.ch_view = None;
            h.frames(3);
            for step in 0..9 {
                let q = h.p();
                sane(&q);
                let d = h.drawn_labels();
                assert_eq!(
                    q.labels,
                    !d.is_empty(),
                    "{name} w {width} step {step}: flag vs drawn {d:?}"
                );
                for w in d.windows(2) {
                    assert!(
                        w[0].1.right() <= w[1].1.left() + 0.01,
                        "{name} w {width} step {step}: labels overlap {w:?}"
                    );
                }
                if !d.is_empty() {
                    // All visible channels are labelled (the centre inside the plot).
                    let (v0, v1) = q.view.unwrap_or(q.full);
                    let vis: Vec<i64> = q
                        .bins
                        .iter()
                        .copied()
                        .filter(|&b| (b as f64) > v0 && (b as f64) < v1)
                        .collect();
                    let got: Vec<i64> = d.iter().map(|x| x.0).collect();
                    for b in &vis {
                        assert!(got.contains(b), "{name} w {width}: {b} missing in {got:?}");
                    }
                    shown += 1;
                }
                checked += 1;
                h.pinch(q.plot.center(), 1.45);
            }
        }
    }
    eprintln!("label checks: {checked}, with numbers drawn: {shown}");
    assert!(shown > 10 && shown < checked, "{shown} of {checked}");
}
