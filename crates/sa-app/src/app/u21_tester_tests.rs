//! U-21 tester suite (GitHub issue #13): the X / Y scales of the WaveForm window and its ACF /
//! CCF modes, Options ▸ Show scales.
//!
//! * golden: generator signals of known amplitude / period / tones → the scales map them to the
//!   right places (sine peak, ACF period, phase-detector tone levels, CCF overlay range);
//! * the painted label texts (read from egui's shapes) parse back to their tick values, stay
//!   inside their strips, never overlap or repeat, and agree with the cursor read-out;
//! * sweeps of the tick rules over time / lag / value / Hz ranges (8 kHz … 10 MHz, µs … hours);
//! * workflows on the whole app: ACF of a tone, phase detector of an FSK-2, CCF, several WF
//!   windows toggled at once, session restore with scales off, theme, small screens;
//! * edge signals: empty, one sample, constant, NaN / inf, I/Q;
//! * the mouse on the scales does nothing beyond U-5 / U-10 / U-13.

use super::*;
use crate::loader::LoadSource;
use crate::scales::{self, AXIS_H, AXIS_W, Tick, X_TICK_PX, XUnit, Y_TICK_PX, YUnit};
use crate::wave_view::WaveState;
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, pos2, vec2};
use sa_core::Signal;
use sa_core::format::{nice_ticks, time_ticks};
use std::collections::HashSet;
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

// ------------------------------------------------------------------------------ helpers

/// A text painted in a frame: its string, screen rectangle and clip rectangle.
#[derive(Debug, Clone)]
struct Txt {
    text: String,
    rect: Rect,
    clip: Rect,
}

fn collect(shape: &egui::Shape, clip: Rect, out: &mut Vec<Txt>) {
    match shape {
        egui::Shape::Text(t) => out.push(Txt {
            text: t.galley.text().to_string(),
            rect: t.galley.rect.translate(t.pos.to_vec2()),
            clip,
        }),
        egui::Shape::Vec(v) => v.iter().for_each(|s| collect(s, clip, out)),
        _ => {}
    }
}

fn texts(shapes: &[egui::epaint::ClippedShape]) -> Vec<Txt> {
    let mut out = Vec::new();
    for s in shapes {
        collect(&s.shape, s.clip_rect, &mut out);
    }
    out
}

/// Texts whose centre lies in `r`.
fn texts_in(t: &[Txt], r: Rect) -> Vec<Txt> {
    t.iter()
        .filter(|x| r.contains(x.rect.center()))
        .cloned()
        .collect()
}

/// Texts painted by a scale strip `r`: centred in it and clipped to it (texts of windows
/// underneath, e.g. the document's sonogram, have other clip rectangles).
fn strip_texts(t: &[Txt], r: Rect) -> Vec<Txt> {
    t.iter()
        .filter(|x| r.contains(x.rect.center()) && r.expand(2.0).contains_rect(x.clip))
        .cloned()
        .collect()
}

/// The X and Y scale strips of a WF plot (as `WaveView::layout` places them).
fn strips(plot: Rect) -> (Rect, Rect) {
    (
        Rect::from_min_max(
            pos2(plot.left(), plot.bottom()),
            pos2(plot.right(), plot.bottom() + AXIS_H),
        ),
        Rect::from_min_max(
            pos2(plot.left() - AXIS_W, plot.top()),
            pos2(plot.left(), plot.bottom()),
        ),
    )
}

/// Seconds of a `format_mmss` text (`"mm:ss.mmm.uuu"`).
fn parse_mmss(t: &str) -> f64 {
    let (neg, t) = t.strip_prefix('-').map_or((false, t), |r| (true, r));
    let (m, rest) = t.split_once(':').unwrap();
    let p: Vec<&str> = rest.split('.').collect();
    let v = m.parse::<f64>().unwrap() * 60.0
        + p[0].parse::<f64>().unwrap()
        + p[1].parse::<f64>().unwrap() * 1e-3
        + p[2].parse::<f64>().unwrap() * 1e-6;
    if neg { -v } else { v }
}

/// Seconds of a `lag_text` text (`"12.345 ms"` / `"12.5 s"`).
fn parse_lag(t: &str) -> f64 {
    match t.strip_suffix(" ms") {
        Some(ms) => ms.parse::<f64>().unwrap() * 1e-3,
        None => t.strip_suffix(" s").unwrap().parse().unwrap(),
    }
}

/// The cursor read-out among the painted texts: `(x text, value, CCF value)`.
fn find_readout(t: &[Txt]) -> Option<(String, f64, Option<f64>)> {
    t.iter().find_map(|x| {
        let p: Vec<&str> = x.text.split("   ").collect();
        if p.len() < 2 || !p[0].contains(|c: char| c.is_ascii_digit()) {
            return None;
        }
        let v: f64 = p[1].trim().parse().ok()?;
        let c = p
            .get(2)
            .and_then(|c| c.strip_prefix("CCF "))
            .and_then(|c| c.parse().ok());
        Some((p[0].to_string(), v, c))
    })
}

/// Grid step of a tick list (0 with fewer than two ticks).
fn step_of(t: &[Tick]) -> f64 {
    if t.len() < 2 {
        0.0
    } else {
        (t[1].value - t[0].value).abs()
    }
}

/// Least-squares line `value = a + b·pos` through the ticks.
fn fit(t: &[Tick]) -> (f64, f64) {
    let n = t.len() as f64;
    let mx = t.iter().map(|k| f64::from(k.pos)).sum::<f64>() / n;
    let my = t.iter().map(|k| k.value).sum::<f64>() / n;
    let sxy: f64 = t
        .iter()
        .map(|k| (f64::from(k.pos) - mx) * (k.value - my))
        .sum();
    let sxx: f64 = t.iter().map(|k| (f64::from(k.pos) - mx).powi(2)).sum();
    let b = sxy / sxx;
    (my - b * mx, b)
}

/// Every label of an axis: distinct (all of them, not only neighbours), parses back within
/// half a step, and the positions are a linear function of the values.
fn check_axis(t: &[Tick], what: &str) {
    let set: HashSet<&str> = t.iter().map(|k| k.label.as_str()).collect();
    assert_eq!(set.len(), t.len(), "{what}: labels repeat: {t:?}");
    if t.len() < 2 {
        return;
    }
    let step = step_of(t);
    for k in t {
        let back = scales::parse_label(&k.label);
        assert!(
            (back - k.value).abs() <= step / 2.0 + 1e-12 * k.value.abs(),
            "{what}: label {} vs value {} (step {step})",
            k.label,
            k.value
        );
    }
    let (a, b) = fit(t);
    let px = (step / f64::from((t[1].pos - t[0].pos).abs())).abs();
    for k in t {
        let v = a + b * f64::from(k.pos);
        assert!(
            (v - k.value).abs() <= px * 0.5 + 1e-9 * k.value.abs(),
            "{what}: tick {} at {} not on the line ({v})",
            k.label,
            k.pos
        );
    }
}

/// Painted labels: inside their strip (never clipped), not overlapping, each one a tick
/// label (or that label without its unit).
fn check_drawn(drawn: &[Txt], strip: Rect, ticks: &[Tick], what: &str) {
    for d in drawn {
        assert!(
            strip.expand(1.0).contains_rect(d.rect),
            "{what}: label {:?} at {:?} outside its strip {strip:?}",
            d.text,
            d.rect
        );
        // Fully visible or (a window narrower than the plot) fully hidden; never cut.
        let shown = d.clip.intersect(d.rect);
        let cut = shown.is_positive() && !d.clip.contains_rect(d.rect.shrink(0.5));
        assert!(
            !cut,
            "{what}: label {:?} clipped ({:?} by {:?})",
            d.text, d.rect, d.clip
        );
        assert!(
            ticks
                .iter()
                .any(|t| t.label == d.text
                    || t.label.rsplit_once(' ').is_some_and(|(n, _)| n == d.text)),
            "{what}: painted {:?} is no tick label {ticks:?}",
            d.text
        );
    }
    for (i, a) in drawn.iter().enumerate() {
        for b in &drawn[i + 1..] {
            assert!(
                !a.rect.intersects(b.rect),
                "{what}: {:?} overlaps {:?}",
                a.text,
                b.text
            );
        }
    }
}

/// A deterministic pseudo-random source for the sweeps.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

// ------------------------------------------------------------------ WaveView harness

/// One WF window body in a headless context; every frame keeps the painted texts.
struct Wh {
    ctx: egui::Context,
    time: f64,
    screen: egui::Vec2,
    texts: Vec<Txt>,
}

impl Wh {
    fn new(screen: egui::Vec2) -> Wh {
        Wh {
            ctx: egui::Context::default(),
            time: 0.0,
            screen,
            texts: Vec::new(),
        }
    }

    fn frame(&mut self, w: &mut WaveView, sel: &mut Selection, s: &Signal, events: Vec<Event>) {
        self.time += 0.05;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.screen)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut out = self.ctx.run_ui(input, |ui| {
            let _ = w.ui(ui, sel, s);
        });
        let shapes = std::mem::take(&mut out.shapes);
        out.drop_without_applying_deltas();
        self.texts = texts(&shapes);
    }

    fn settle(&mut self, w: &mut WaveView, sel: &mut Selection, s: &Signal) {
        let t0 = Instant::now();
        while !w.is_settled() {
            assert!(t0.elapsed().as_secs() < 60, "overview job");
            std::thread::sleep(Duration::from_millis(2));
        }
        for _ in 0..4 {
            self.frame(w, sel, s, Vec::new());
        }
    }

    /// The read-out with the pointer at `p`.
    fn readout(
        &mut self,
        w: &mut WaveView,
        sel: &mut Selection,
        s: &Signal,
        p: Pos2,
    ) -> (String, f64, Option<f64>) {
        self.frame(w, sel, s, vec![Event::PointerMoved(p)]);
        self.frame(w, sel, s, Vec::new());
        find_readout(&self.texts).unwrap_or_else(|| panic!("no read-out at {p:?}"))
    }
}

fn real(x: Vec<f32>, sr: f64) -> Signal {
    Signal::new(x.into(), sr, "t")
}

// ------------------------------------------------------------------------ app harness

struct Run {
    a: SaApp,
    time: f64,
    screen: egui::Vec2,
    texts: Vec<Txt>,
}

impl Run {
    fn new() -> Run {
        Run::with_screen(vec2(1400.0, 900.0))
    }

    fn with_screen(screen: egui::Vec2) -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, Default::default()),
            time: 0.0,
            screen,
            texts: Vec::new(),
        }
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let ctx = self.a.ctx.clone();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.screen)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let mut out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
        let shapes = std::mem::take(&mut out.shapes);
        out.drop_without_applying_deltas();
        self.texts = texts(&shapes);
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

    fn click(&mut self, p: Pos2, button: PointerButton) {
        self.frame(vec![Event::PointerMoved(p)]);
        self.button(p, button, true);
        self.button(p, button, false);
        self.frames(2);
    }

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
                t0.elapsed() < Duration::from_secs(90),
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
        self.frames(3);
        *self.a.graph.ids().last().unwrap()
    }

    fn run_op(&mut self, src: DocId, op: Operation, open_as: OpenAs) -> DocId {
        let n = self.a.graph.len();
        self.a.start_op(src, op, open_as);
        self.pump("op", |a| a.graph.len() == n + 1);
        self.frames(3);
        *self.a.graph.ids().last().unwrap()
    }

    fn open_wf(&mut self, id: DocId) {
        if !self.a.views[&id].wave_open {
            self.a.handle_action(id, ViewAction::OpenWave);
        }
        self.frames(3);
        self.settle(id);
    }

    /// Frames until the WF window of `id` has its overview (the vertical mapping).
    fn settle(&mut self, id: DocId) {
        let t0 = Instant::now();
        loop {
            self.frames(1);
            let ok = self
                .a
                .views
                .get_mut(&id)
                .and_then(|v| v.wave.as_mut())
                .is_some_and(WaveView::is_settled);
            if ok {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "WF overview");
            std::thread::sleep(Duration::from_millis(5));
        }
        self.frames(4);
    }

    fn wave(&self, id: DocId) -> &WaveView {
        self.a.views[&id].wave.as_ref().expect("WF window")
    }

    fn wave_mut(&mut self, id: DocId) -> &mut WaveView {
        self.a
            .views
            .get_mut(&id)
            .unwrap()
            .wave
            .as_mut()
            .expect("WF window")
    }

    fn ticks(&self, id: DocId) -> [Vec<Tick>; 3] {
        self.wave(id).scale_ticks_shown().clone()
    }

    fn set_scales(&mut self, on: bool) {
        let ctx = self.a.ctx.clone();
        self.a.choose_show_scales(&ctx, on);
        self.frames(3);
    }

    fn sel(&self, id: DocId) -> Selection {
        self.a.graph.get(id).unwrap().selection
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u21t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(d: &Path, name: &str, x: &sa_core::Samples, sr: f64) -> PathBuf {
    let p = d.join(name);
    sa_io::write_wav_file_meta(&p, x, sr, sa_io::WavSampleFormat::Float32, None).unwrap();
    p
}

fn real_samples(s: &Signal) -> Vec<f32> {
    match &s.samples {
        sa_core::Samples::Real(v) => v.to_vec(),
        sa_core::Samples::Complex(v) => v.iter().map(|c| c.re).collect(),
    }
}

// ==================================================================== tick-rule sweeps

/// X time scale over 8 kHz … 10 MHz zooms and µs … hours of recording: every label distinct,
/// parses back within half a step, inside the visible range, one number of decimals per axis,
/// about one tick per 90 points.
#[test]
fn time_ticks_sweep_distinct_exact_and_dense_enough() {
    let mut r = Lcg(21);
    for i in 0..4000 {
        let lo = match i % 4 {
            0 => r.next() * 60.0,
            1 => r.next() * 3.0 * 3600.0,
            2 => 3723.0 + r.next(),
            _ => r.next() * 1e-3,
        };
        // Sub-µs (10 MHz at 64 points per sample) … several hours.
        let span = 10f64.powf(-7.5 + 11.5 * r.next());
        let width = 40.0 + 2400.0 * r.next() as f32;
        let hi = lo + span;
        let t = scales::x_ticks(XUnit::Time, lo, hi, width);
        let n = ((width / X_TICK_PX) as usize).max(2);
        let (_, step) = time_ticks(lo, hi, n);
        let what = format!("time {lo}..{hi} in {width} pt");
        assert!(!t.is_empty() || span < step, "{what}: no ticks");
        assert!(t.len() <= 2 * n + 2, "{what}: {} ticks", t.len());
        let set: HashSet<&str> = t.iter().map(|k| k.1.as_str()).collect();
        assert_eq!(set.len(), t.len(), "{what}: {t:?}");
        for (v, l) in &t {
            assert!(
                *v >= lo - 1e-12 * lo && *v <= hi + 1e-12 * hi,
                "{what}: {v}"
            );
            let back = scales::parse_label(l);
            assert!(
                (back - v).abs() <= step / 2.0 + 1e-12 * v,
                "{what}: {l} vs {v} (step {step})"
            );
        }
        let decimals = |l: &str| {
            l.trim_end_matches(" s")
                .rsplit_once('.')
                .map_or(0, |(_, f)| f.len())
        };
        let d: HashSet<usize> = t.iter().map(|k| decimals(&k.1)).collect();
        assert!(d.len() <= 1, "{what}: decimals differ {t:?}");
    }
}

/// Lag scale (ACF / CCF): ms below 10 s, s from 10 s on, one unit per axis, distinct,
/// exact; negative lags too.
#[test]
fn lag_ticks_sweep_one_unit_distinct_exact() {
    let mut r = Lcg(7);
    for i in 0..3000 {
        let hi = 10f64.powf(-7.0 + 10.5 * r.next());
        let lo = if i % 3 == 0 { -hi } else { 0.0 };
        let width = 60.0 + 2000.0 * r.next() as f32;
        let t = scales::x_ticks(XUnit::Lag, lo, hi, width);
        let what = format!("lag {lo}..{hi} in {width} pt");
        // A narrow symmetric axis may hold a single tick (0 ms).
        assert!(!t.is_empty(), "{what}: {t:?}");
        let unit: HashSet<&str> = t.iter().map(|k| k.1.rsplit_once(' ').unwrap().1).collect();
        assert_eq!(unit.len(), 1, "{what}: {t:?}");
        let want = if hi.abs().max(lo.abs()) >= 10.0 {
            "s"
        } else {
            "ms"
        };
        assert!(unit.contains(want), "{what}: {t:?}");
        let ticks: Vec<Tick> = t
            .iter()
            .enumerate()
            .map(|(k, (v, l))| Tick {
                pos: k as f32 * 100.0,
                value: *v,
                label: l.clone(),
            })
            .collect();
        check_axis(&ticks, &what);
        // One exponent per axis when the value part is in powers of ten.
        let exps: HashSet<&str> = t.iter().filter_map(|k| k.1.split('e').nth(1)).collect();
        assert!(exps.len() <= 1, "{what}: {t:?}");
    }
}

/// Value (amplitude / correlation) and Hz scales over offsets up to 1e8 and spans down to
/// 1e-9 of the value: one notation / exponent / unit per axis, distinct, exact, never "-0",
/// about one tick per 64 points.
#[test]
fn value_and_hz_ticks_sweep() {
    let mut r = Lcg(99);
    for i in 0..4000 {
        let mag = 10f64.powf(-12.0 + 21.0 * r.next());
        let centre = if i % 2 == 0 {
            0.0
        } else {
            (r.next() - 0.5) * 10f64.powf(-3.0 + 12.0 * r.next())
        };
        let span = mag.max(centre.abs() * 1e-9);
        let (lo, hi) = (centre - span * r.next(), centre + span);
        let height = 30.0 + 1200.0 * r.next() as f32;
        let n = ((height / Y_TICK_PX) as usize).max(2);
        for unit in [YUnit::Value, YUnit::Hz] {
            let t = scales::y_ticks(unit, lo, hi, height);
            let what = format!("{unit:?} {lo}..{hi} in {height} pt");
            assert!(t.len() <= 2 * n + 2, "{what}: {} ticks", t.len());
            let ticks: Vec<Tick> = t
                .iter()
                .enumerate()
                .map(|(k, (v, l))| Tick {
                    pos: -(k as f32) * 64.0,
                    value: *v,
                    label: l.clone(),
                })
                .collect();
            if ticks.len() >= 2 {
                check_axis(&ticks, &what);
            }
            assert!(
                t.iter().all(|k| !k.1.starts_with("-0")
                    || k.1
                        .trim_start_matches(['-', '0', '.'])
                        .starts_with(|c: char| c.is_ascii_digit())),
                "{what}: negative zero {t:?}"
            );
            match unit {
                YUnit::Hz => {
                    let u: HashSet<&str> =
                        t.iter().map(|k| k.1.rsplit_once(' ').unwrap().1).collect();
                    assert!(u.len() <= 1, "{what}: units {t:?}");
                }
                YUnit::Value => {
                    let sci = t.iter().filter(|k| k.1.contains('e')).count();
                    assert!(sci == 0 || sci == t.len(), "{what}: notations {t:?}");
                    let e: HashSet<&str> = t.iter().filter_map(|k| k.1.split('e').nth(1)).collect();
                    assert!(e.len() <= 1, "{what}: exponents {t:?}");
                }
            }
        }
    }
}

/// Hours: a 3-hour recording's time scale reads minutes:seconds past 60 minutes (the
/// sonogram's format, e.g. `"62:03.5"` for 1 h 2 min 3.5 s), parses back, and the read-out
/// (`mm:ss.mmm.uuu`) agrees.
#[test]
fn hour_long_time_labels() {
    let t = scales::x_ticks(XUnit::Time, 0.0, 3.0 * 3600.0, 1300.0);
    assert!(t.len() >= 5, "{t:?}");
    assert!(t.iter().any(|k| k.1 == "60:00"), "{t:?}");
    assert!(t.iter().any(|k| k.1 == "120:00"), "{t:?}");
    let t = scales::x_ticks(XUnit::Time, 3723.0, 3724.0, 1300.0);
    assert!(t.iter().any(|k| k.1 == "62:03.50"), "{t:?}");
    // Through a WF window of a 3-hour, 100 Hz recording: labels vs the read-out.
    let sr = 100.0;
    let s = real(
        (0..(3 * 3600 * 100))
            .map(|k| ((k % 977) as f32 / 977.0) - 0.5)
            .collect(),
        sr,
    );
    let mut w = WaveView::new(1, &s, WaveMode::Signal);
    let mut sel = Selection::default();
    let mut h = Wh::new(vec2(1600.0, 1000.0));
    for span in [None, Some((3720.0, 3726.0)), Some((7000.0, 7100.0))] {
        match span {
            Some(sp) => w.set_time_span(sp),
            None => w.show_all(),
        }
        h.settle(&mut w, &mut sel, &s);
        let ticks = w.scale_ticks_shown()[0].clone();
        check_axis(&ticks, &format!("hours {span:?}"));
        let plot = w.plot_rect();
        for k in ticks
            .iter()
            .filter(|k| k.pos > plot.left() + 1.0 && k.pos < plot.right() - 1.0)
        {
            let (x, ..) = h.readout(&mut w, &mut sel, &s, pos2(k.pos, plot.center().y));
            let got = parse_mmss(&x);
            assert!(
                (got - k.value).abs() <= 1.0 / sr,
                "{span:?}: tick {} vs read-out {x}",
                k.label
            );
        }
    }
}

/// One form per time axis: an axis crossing the minute mixes `"55 s"` and `"1:00"` — two
/// notations on one axis (REQUIREMENTS U-21: "one unit / notation per axis"). The sonogram's
/// time scale (same `time_tick_label`) does the same.
#[test]
#[ignore = "BUG: a time axis across 60 s mixes \"55 s\" and \"1:00\" (two notations on one axis)"]
fn time_axis_one_notation_across_the_minute() {
    let t = scales::x_ticks(XUnit::Time, 40.0, 80.0, 800.0);
    let colon = t.iter().filter(|k| k.1.contains(':')).count();
    assert!(colon == 0 || colon == t.len(), "{t:?}");
}

// ================================================================ golden: WaveView level

/// A 0.7-amplitude sine: at vzoom 1 the value range fills 90 % of the height, so the Y
/// scale's line reads +0.7/0.9 at the top and −0.7/0.9 at the bottom with 0 in the middle;
/// vzoom 2 halves it; the right scroll bar at its end moves the centre by 2·amp/vzoom. The
/// painted labels are tick labels, inside the strip, apart, and the read-out agrees.
#[test]
fn golden_sine_amplitude_scale() {
    let amp = 0.7f64;
    let x: Vec<f32> = (0..16_000)
        .map(|k| (amp * (std::f64::consts::TAU * 50.0 * k as f64 / SR).sin()) as f32)
        .collect();
    let s = real(x, SR);
    let (lo, hi) = s.samples.iter_real_range();
    let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
    let mut w = WaveView::new(1, &s, WaveMode::Signal);
    let mut sel = Selection::default();
    let mut h = Wh::new(vec2(1600.0, 1000.0));
    for (vzoom, vpos) in [(1.0, 0.45), (2.0, 0.45), (1.0, 0.9), (4.0, 0.0)] {
        w.restore_session(
            &WaveState {
                vzoom,
                vpos,
                ..WaveState::default()
            },
            &s,
            &sel,
        );
        h.settle(&mut w, &mut sel, &s);
        let what = format!("vzoom {vzoom} vpos {vpos}");
        let plot = w.plot_rect();
        let ticks = w.scale_ticks_shown().clone();
        let y = &ticks[1];
        assert!(y.len() >= 3, "{what}: {y:?}");
        check_axis(y, &what);
        let (a, b) = fit(y);
        let centre = mid + (vpos / 0.9 * 2.0 - 1.0) * 2.0 * half / vzoom;
        let top = a + b * f64::from(plot.top());
        let bottom = a + b * f64::from(plot.bottom());
        let range = half / 0.9 / vzoom;
        let px = range * 2.0 / f64::from(plot.height());
        assert!(
            (top - (centre + range)).abs() < px && (bottom - (centre - range)).abs() < px,
            "{what}: scale {bottom}..{top}, expected {}..{}",
            centre - range,
            centre + range
        );
        // The known peak is on the scale at vzoom 1, centred.
        if vzoom == 1.0 && vpos == 0.45 {
            let ypk = (f64::from(plot.top())
                + (top - amp) / (top - bottom) * f64::from(plot.height()))
                as f32;
            assert!(
                (ypk - (plot.top() + 0.05 * plot.height())).abs() < 1.0,
                "the peak sits at 5 % from the top"
            );
            assert!(
                y.iter().any(|k| k.value == 0.0 && k.label == "0.0"),
                "{y:?}"
            );
        }
        // Painted labels.
        let (xs, ys) = strips(plot);
        check_drawn(&strip_texts(&h.texts, ys), ys, y, &what);
        check_drawn(&strip_texts(&h.texts, xs), xs, &ticks[0], &what);
        assert!(
            strip_texts(&h.texts, ys).len() >= 2,
            "{what}: Y labels painted"
        );
        assert!(
            strip_texts(&h.texts, xs).len() >= 2,
            "{what}: X labels painted"
        );
        // The read-out at two ticks.
        for k in [&y[0], &y[y.len() - 1]] {
            if k.pos < plot.top() + 1.0 || k.pos > plot.bottom() - 1.0 {
                continue;
            }
            let (_, v, _) = h.readout(&mut w, &mut sel, &s, pos2(plot.center().x, k.pos));
            assert!(
                (v - k.value).abs() <= px * 0.6,
                "{what}: tick {} vs read-out {v}",
                k.label
            );
        }
    }
}

trait RealRange {
    fn iter_real_range(&self) -> (f64, f64);
}

impl RealRange for sa_core::Samples {
    fn iter_real_range(&self) -> (f64, f64) {
        match self {
            sa_core::Samples::Real(v) => v.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| {
                (a.min(f64::from(x)), b.max(f64::from(x)))
            }),
            sa_core::Samples::Complex(_) => unreachable!(),
        }
    }
}

/// Z+ / pan: after zooming to 2…4 s the X scale covers exactly that span (its line through
/// the ticks reads 2 s at the plot's left edge, 4 s at its right); a wheel pan moves the
/// ticks with the view, and the read-out agrees with every tick within a sample.
#[test]
fn golden_time_scale_follows_zoom_and_pan() {
    let s = real(
        (0..80_000)
            .map(|k| ((k as f32) * 0.37).sin() * 0.5)
            .collect(),
        SR,
    );
    let mut w = WaveView::new(1, &s, WaveMode::Signal);
    let mut sel = Selection::default();
    let mut h = Wh::new(vec2(1600.0, 1000.0));
    w.set_time_span((2.0, 4.0));
    h.settle(&mut w, &mut sel, &s);
    let plot = w.plot_rect();
    let check_span = |w: &WaveView, what: &str| {
        let (t0, t1) = w.time_span().expect("zoomed");
        let x = &w.scale_ticks_shown()[0];
        check_axis(x, what);
        let (a, b) = fit(x);
        let l = a + b * f64::from(plot.left());
        let r = a + b * f64::from(plot.right());
        let spp = (t1 - t0) / f64::from(plot.width());
        assert!(
            (l - t0).abs() < spp && (r - t1).abs() < spp,
            "{what}: scale {l}..{r} vs view {t0}..{t1}"
        );
        assert!(x.iter().all(|k| k.label.ends_with(" s")), "{x:?}");
        (t0, t1)
    };
    let (t0, t1) = check_span(&w, "2…4 s");
    assert!(
        (t0 - 2.0).abs() < 0.01 && (t1 - 4.0).abs() < 0.01,
        "{t0} {t1}"
    );
    // Pan with the wheel over the X scale.
    let ya = plot.bottom() + AXIS_H / 2.0;
    h.frame(
        &mut w,
        &mut sel,
        &s,
        vec![
            Event::PointerMoved(pos2(plot.center().x, ya)),
            Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: vec2(0.0, -300.0),
                modifiers: Modifiers::NONE,
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
            },
        ],
    );
    for _ in 0..20 {
        h.frame(&mut w, &mut sel, &s, Vec::new());
    }
    let (p0, p1) = check_span(&w, "panned");
    assert!(p0 > t0 + 0.05, "panned: {p0} vs {t0}");
    assert!(((p1 - p0) - (t1 - t0)).abs() < 1e-6, "same zoom");
    for k in w.scale_ticks_shown()[0].clone() {
        if k.pos < plot.left() + 1.0 || k.pos > plot.right() - 1.0 {
            continue;
        }
        let (x, ..) = h.readout(&mut w, &mut sel, &s, pos2(k.pos, plot.center().y));
        assert!(
            (parse_mmss(&x) - k.value).abs() <= 1.0 / SR,
            "tick {} vs read-out {x}",
            k.label
        );
    }
}

/// REQUIREMENTS U-21: "a tick's value is the cursor read-out at its position (the read-out
/// shows enough decimals to resolve a pixel)". At 10 MHz zoomed in (64 points per sample)
/// the X ticks are 0.1–0.2 µs apart, but the WF read-out (`format_mmss`, and `lag_text` in
/// lag mode) shows whole µs: neighbouring ticks read the same time.
#[test]
#[ignore = "BUG: WF/ACF X read-out has 1 µs resolution; at 10 MHz zoom it disagrees with sub-µs tick labels"]
fn high_rate_x_readout_resolves_the_ticks() {
    let sr = 1e7;
    let x: Vec<f32> = (0..100_000).map(|k| (k as f32 * 0.3).sin()).collect();
    let s = real(x, sr);
    let mut h = Wh::new(vec2(1600.0, 1000.0));
    let mut sel = Selection::default();
    let mut bad = Vec::new();
    for (mode, parse) in [
        (WaveMode::Signal, parse_mmss as fn(&str) -> f64),
        (WaveMode::Lag, parse_lag),
    ] {
        let mut w = WaveView::new(1, &s, mode);
        w.set_time_span((0.005_000_3, 0.005_000_3 + 1e-6));
        h.settle(&mut w, &mut sel, &s);
        let plot = w.plot_rect();
        let ticks = w.scale_ticks_shown()[0].clone();
        check_axis(&ticks, "10 MHz");
        let step = step_of(&ticks);
        assert!(step < 1e-6, "sub-µs grid: {step}");
        for k in ticks
            .iter()
            .filter(|k| k.pos > plot.left() + 1.0 && k.pos < plot.right() - 1.0)
        {
            let (x, ..) = h.readout(&mut w, &mut sel, &s, pos2(k.pos, plot.center().y));
            let got = parse(&x);
            // The read-out shows the nearest sample: half a sample or half a step.
            let tol = (step / 2.0).max(0.5 / sr) + 1e-12;
            if (got - k.value).abs() > tol {
                bad.push(format!(
                    "{mode:?}: tick {} ({}) vs read-out {x} (tol {tol})",
                    k.label, k.value
                ));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// Edge signals never panic and never give a broken scale: empty, one sample, constant 0,
/// constant 12345.678, NaN / inf inside, all-NaN, I/Q. Every tick label parses back, painted
/// labels stay in their strips.
#[test]
fn edge_signals_keep_a_sane_scale() {
    use sa_core::Complex32;
    let mut h = Wh::new(vec2(1600.0, 1000.0));
    let mut sel = Selection::default();
    let mut nan: Vec<f32> = (0..8000).map(|k| (k as f32 * 0.05).sin()).collect();
    nan[100] = f32::NAN;
    nan[4000] = f32::INFINITY;
    nan[4001] = f32::NEG_INFINITY;
    let iq: Vec<Complex32> = (0..8000)
        .map(|k| Complex32::from_polar(0.25, k as f32 * 0.1))
        .collect();
    let cases: Vec<(&str, Signal)> = vec![
        ("empty", real(Vec::new(), SR)),
        ("one sample", real(vec![0.5], SR)),
        ("zeros", real(vec![0.0; 8000], SR)),
        ("constant 12345.678", real(vec![12_345.678; 8000], SR)),
        ("NaN / inf inside", real(nan, SR)),
        ("all NaN", real(vec![f32::NAN; 1000], SR)),
        ("I/Q", Signal::new(iq.into(), SR, "iq")),
        ("10 MHz", real((0..1000).map(|k| k as f32).collect(), 1e7)),
    ];
    for (what, s) in cases {
        for mode in [WaveMode::Signal, WaveMode::Lag] {
            let mut w = WaveView::new(1, &s, mode);
            h.settle(&mut w, &mut sel, &s);
            let what = format!("{what} {mode:?}");
            let ticks = w.scale_ticks_shown().clone();
            for (k, t) in ticks.iter().enumerate() {
                for tk in t {
                    assert!(tk.value.is_finite(), "{what}: axis {k}: {tk:?}");
                    assert!(
                        scales::parse_label(&tk.label).is_finite(),
                        "{what}: axis {k}: {tk:?}"
                    );
                }
                if t.len() >= 2 {
                    check_axis(t, &format!("{what} axis {k}"));
                }
            }
            let plot = w.plot_rect();
            let (xs, ys) = strips(plot);
            check_drawn(&strip_texts(&h.texts, xs), xs, &ticks[0], &what);
            check_drawn(&strip_texts(&h.texts, ys), ys, &ticks[1], &what);
            if what.starts_with("I/Q") {
                // Zero in the middle, symmetric.
                let (a, b) = fit(&ticks[1]);
                let c = a + b * f64::from(plot.center().y);
                assert!(c.abs() < 1e-3, "{what}: centre {c}");
            }
            if what.starts_with("constant") {
                assert!(
                    ticks[1].iter().all(|k| (k.value - 12_345.678).abs() < 0.1),
                    "{what}: {:?}",
                    ticks[1]
                );
                assert!(ticks[1].len() >= 2, "{what}: {:?}", ticks[1]);
            }
        }
    }
}

/// A CCF overlay (W-7) on an I/Q signal: its correlation labels run 0…1 (range −0.05…1.1),
/// the left scale stays the signal's; a real signal's overlay reads 0 in the middle.
#[test]
fn ccf_overlay_scale_ranges() {
    use crate::plot_util::Pyramid;
    use crate::wave_view::CcfOverlay;
    use sa_core::Complex32;
    let mut h = Wh::new(vec2(1600.0, 1000.0));
    let mut sel = Selection::default();
    let iq: Vec<Complex32> = (0..8000)
        .map(|k| Complex32::from_polar(5.0, k as f32 * 0.1))
        .collect();
    for (what, s, lo, hi) in [
        ("I/Q", Signal::new(iq.into(), SR, "iq"), -0.05, 1.1),
        (
            "real",
            real(
                (0..8000).map(|k| 5.0 * (k as f32 * 0.1).sin()).collect(),
                SR,
            ),
            -1.1,
            1.1,
        ),
    ] {
        let vals: Vec<f32> = (0..8000).map(|k| (k as f32 * 0.01).cos().abs()).collect();
        let pyr = Pyramid::build(vals.len(), |i| vals[i]);
        let mut w = WaveView::new(1, &s, WaveMode::Signal);
        w.ccf = Some(CcfOverlay {
            values: vals.into(),
            pyr: std::sync::Arc::new(pyr),
            frag: (100, 400),
        });
        h.settle(&mut w, &mut sel, &s);
        let plot = w.plot_rect();
        let t = w.scale_ticks_shown().clone();
        check_axis(&t[2], what);
        let (a, b) = fit(&t[2]);
        let top = a + b * f64::from(plot.top());
        let bottom = a + b * f64::from(plot.bottom());
        let px = (hi - lo) / f64::from(plot.height());
        assert!(
            (top - hi).abs() < px && (bottom - lo).abs() < px,
            "{what}: CCF scale {bottom}..{top}"
        );
        assert!(
            t[1].iter().any(|k| k.value.abs() >= 4.0),
            "{what}: left = signal's"
        );
        // The CCF labels are painted inside the plot at its right edge, apart, within the
        // plot (never clipped), and the read-out shows "CCF".
        let right = Rect::from_min_max(pos2(plot.right() - AXIS_W, plot.top()), plot.max);
        let drawn: Vec<Txt> = texts_in(&h.texts, right)
            .into_iter()
            .filter(|x| t[2].iter().any(|k| k.label == x.text))
            .collect();
        assert!(drawn.len() >= 3, "{what}: {drawn:?}");
        check_drawn(&drawn, plot, &t[2], what);
        let k = &t[2][t[2].len() / 2];
        let (_, _, c) = h.readout(&mut w, &mut sel, &s, pos2(plot.center().x, k.pos));
        let c = c.expect("CCF in the read-out");
        assert!(
            (c - k.value).abs() <= px * 0.6 + 5e-5,
            "{what}: {c} vs {k:?}"
        );
    }
}

// ============================================================== painting: narrow strips

/// A label wider than a very narrow X strip (a narrow window at deep zoom) must lose its unit
/// or be left out — never be drawn clipped (REQUIREMENTS U-21).
#[test]
#[ignore = "BUG (minor): paint_x draws a label wider than the X strip; it is drawn clipped"]
fn narrow_x_strip_never_clips_a_label() {
    let mut h = crate::ui_kit::harness::Harness::new();
    let plot = Rect::from_min_max(pos2(100.0, 100.0), pos2(150.0, 200.0));
    let axis = Rect::from_min_max(pos2(100.0, 200.0), pos2(150.0, 200.0 + AXIS_H));
    let ticks = vec![
        Tick {
            pos: 105.0,
            value: 0.012_345_6,
            label: "0.0123456 s".into(),
        },
        Tick {
            pos: 145.0,
            value: 0.012_345_7,
            label: "0.0123457 s".into(),
        },
    ];
    let mut drawn = Vec::new();
    h.frame(Vec::new(), &mut |ui| {
        drawn = scales::paint_x(ui, plot, axis, &ticks);
    });
    for r in &drawn {
        assert!(
            axis.expand(1.0).contains_rect(*r),
            "label {r:?} outside the strip {axis:?} (clipped)"
        );
    }
}

/// Y strip: long labels lose their unit (all of them) or are left out; what is painted fits
/// the strip; the CCF overlay labels in a narrow plot stay inside the plot.
#[test]
fn y_labels_fit_their_strip() {
    let mut h = crate::ui_kit::harness::Harness::new();
    let plot = Rect::from_min_max(pos2(170.0, 100.0), pos2(600.0, 500.0));
    let axis = Rect::from_min_max(pos2(100.0, 100.0), pos2(170.0, 500.0));
    let labels: Vec<(f64, String)> = scales::y_ticks(YUnit::Hz, 1.234_5e9, 1.234_500_5e9, 400.0);
    assert!(labels.len() >= 3, "{labels:?}");
    let (a, b) = (labels[0].0, labels[labels.len() - 1].0);
    let ticks: Vec<Tick> = labels
        .iter()
        .map(|(v, l)| Tick {
            pos: 500.0 - ((v - a) / (b - a)) as f32 * 380.0 - 10.0,
            value: *v,
            label: l.clone(),
        })
        .collect();
    let mut drawn = Vec::new();
    h.frame(Vec::new(), &mut |ui| {
        drawn = scales::paint_y(ui, plot, axis, &ticks);
    });
    for r in &drawn {
        assert!(axis.expand(1.0).contains_rect(*r), "{r:?} vs {axis:?}");
    }
    for w in drawn.windows(2) {
        assert!(!w[0].intersects(w[1]), "{drawn:?}");
    }
    // CCF overlay labels in a narrow plot.
    let narrow = Rect::from_min_max(pos2(100.0, 100.0), pos2(140.0, 400.0));
    let ticks: Vec<Tick> = scales::y_ticks(YUnit::Value, -1.1, 1.1, 300.0)
        .into_iter()
        .map(|(v, l)| Tick {
            pos: 400.0 - ((v + 1.1) / 2.2) as f32 * 300.0,
            value: v,
            label: l,
        })
        .collect();
    h.frame(Vec::new(), &mut |ui| {
        drawn = scales::paint_overlay_y(ui, narrow, &ticks, egui::Color32::YELLOW, None);
    });
    for r in &drawn {
        assert!(narrow.expand(1.0).contains_rect(*r), "{r:?} vs {narrow:?}");
    }
}

// ======================================================================== app workflows

/// A 400 Hz tone (period 2.5 ms) → ACF (lag window): the X scale is in ms; zoomed to 0…10 ms
/// the tick labelled "2.5 ms" sits at the ACF's first peak (within a pixel), the Y scale reads
/// the correlation (≈ 1 at zero lag on the scale's line).
#[test]
fn acf_peak_lag_on_the_scale_equals_the_period() {
    let d = tmp("acf");
    let mut r = Run::new();
    let x = sa_gen::add_awgn(&sa_gen::tone(SR, 8000, 400.0, 0.5, 0.0), 20.0, 3);
    let src = r.open(&write(&d, "tone.wav", &x, SR));
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(0, 8000);
    let acf = r.run_op(src, Operation::new(OpKind::Acf), OpenAs::Lag);
    r.open_wf(acf);
    let vals = real_samples(&r.a.graph.get(acf).unwrap().signal);
    let sr = r.a.graph.get(acf).unwrap().signal.info.sample_rate;
    // First peak after the zero-lag lobe.
    let mut k = 1;
    while k + 1 < vals.len() && vals[k + 1] <= vals[k] {
        k += 1;
    }
    while k + 1 < vals.len() && vals[k + 1] > vals[k] {
        k += 1;
    }
    let period = k as f64 / sr;
    assert!((period - 2.5e-3).abs() <= 1.0 / sr, "ACF peak at {period}");
    let t = r.ticks(acf);
    assert!(t[0].iter().all(|k| k.label.ends_with(" ms")), "{:?}", t[0]);
    check_axis(&t[0], "ACF X");
    check_axis(&t[1], "ACF Y");
    r.wave_mut(acf).set_time_span((0.0, 0.01));
    r.frames(4);
    let plot = r.wave(acf).plot_rect();
    let (t0, t1) = r.wave(acf).time_span().expect("zoomed");
    let t = r.ticks(acf);
    check_axis(&t[0], "ACF X zoomed");
    // The second peak (2 periods = 5 ms) is on the 1 ms grid.
    let tick = t[0]
        .iter()
        .find(|k| k.label == "5 ms")
        .unwrap_or_else(|| panic!("no 5 ms tick: {:?}", t[0]));
    let mut k2 = 2 * k - 2;
    for j in 2 * k - 2..=2 * k + 2 {
        if vals[j] > vals[k2] {
            k2 = j;
        }
    }
    assert_eq!(k2, 2 * k, "second ACF peak");
    let x_peak = plot.left() + ((k2 as f64 / sr - t0) / (t1 - t0)) as f32 * plot.width();
    assert!(
        (tick.pos - x_peak).abs() <= 1.0,
        "5 ms tick at {} vs the second peak at {x_peak}",
        tick.pos
    );
    // The painted labels of the lag window.
    let (xs, ys) = strips(plot);
    let px = strip_texts(&r.texts, xs);
    assert!(px.iter().any(|x| x.text == "5 ms"), "{px:?}");
    check_drawn(&px, xs, &t[0], "ACF X painted");
    check_drawn(&strip_texts(&r.texts, ys), ys, &t[1], "ACF Y painted");
    let _ = std::fs::remove_dir_all(&d);
}

/// FSK-2 at 1300 / 1700 Hz → phase detector: the WF window's Y scale is in Hz (one unit), its
/// range brackets both tones and the ticks at 1300 / 1700 Hz sit where most samples are.
#[test]
fn phase_detector_hz_scale_shows_the_tones() {
    let d = tmp("pd");
    let mut r = Run::new();
    let p = sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1500.0,
        shift: 400.0,
        levels: 2,
        baud: 50.0,
        len: 16_000,
        amp: 0.5,
        complex: false,
        seed: 5,
    };
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), 25.0, 6);
    let src = r.open(&write(&d, "fsk.wav", &x, SR));
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(0, 16_000)
        .with_freq(1000.0, 2000.0);
    let pd = r.run_op(src, Operation::new(OpKind::PhaseDetector), OpenAs::Wave);
    r.open_wf(pd);
    assert!(r.wave(pd).hz_scale, "Hz scale after the phase detector");
    let t = r.ticks(pd);
    let y = &t[1];
    check_axis(y, "PD Hz");
    let units: HashSet<&str> = y
        .iter()
        .map(|k| k.label.rsplit_once(' ').unwrap().1)
        .collect();
    assert_eq!(units.len(), 1, "{y:?}");
    assert!(units.contains("Hz") || units.contains("kHz"), "{y:?}");
    let plot = r.wave(pd).plot_rect();
    let (a, b) = fit(y);
    let (top, bottom) = (
        a + b * f64::from(plot.top()),
        a + b * f64::from(plot.bottom()),
    );
    assert!(
        bottom < 1300.0 && top > 1700.0,
        "the scale {bottom}..{top} brackets both tones"
    );
    // Most PD samples lie within 40 Hz of a tone; the scale has ticks at both tones.
    let v = real_samples(&r.a.graph.get(pd).unwrap().signal);
    let near = v
        .iter()
        .filter(|&&f| (f - 1300.0).abs() < 40.0 || (f - 1700.0).abs() < 40.0)
        .count();
    assert!(near * 10 > v.len() * 7, "{near} of {}", v.len());
    let step = step_of(y);
    if 100.0 % step == 0.0 {
        for f in [1300.0, 1700.0] {
            assert!(y.iter().any(|k| k.value == f), "tick {f}: {y:?}");
        }
    }
    let (_, ys) = strips(plot);
    check_drawn(&strip_texts(&r.texts, ys), ys, y, "PD painted");
    let _ = std::fs::remove_dir_all(&d);
}

/// CCF workflow: the V fragment's CCF drawn over the WF (W-7) adds the correlation labels at
/// the plot's right edge; the left scale stays the signal's (amplitude 0.3); Clear CCF (the
/// overlay gone) removes them; Show scales off removes them too.
#[test]
fn ccf_workflow_adds_the_overlay_scale() {
    let d = tmp("ccf");
    let mut r = Run::new();
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1200.0,
        len: 16_000,
        amp: 0.3,
        complex: false,
        seed: 21,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 30.0, 22);
    let id = r.open(&write(&d, "q.wav", &x, SR));
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(4000, 4400);
    r.open_wf(id);
    assert!(r.ticks(id)[2].is_empty(), "no overlay yet");
    r.a.handle_action(id, ViewAction::Ccf);
    r.pump("CCF", |a| {
        a.views[&id].wave.as_ref().is_some_and(|w| w.ccf.is_some())
    });
    r.settle(id);
    let t = r.ticks(id);
    check_axis(&t[2], "CCF");
    assert!(t[2].len() >= 3, "{:?}", t[2]);
    assert!(t[2].iter().all(|k| k.value.abs() <= 1.1), "{:?}", t[2]);
    check_axis(&t[1], "signal");
    let (a, b) = fit(&t[1]);
    let plot = r.wave(id).plot_rect();
    let top = a + b * f64::from(plot.top());
    assert!(top < 1.0, "the left scale is the signal's (≈ ±0.4): {top}");
    // Painted at the right edge, inside the plot.
    let drawn: Vec<Txt> = r
        .texts
        .iter()
        .filter(|x| {
            plot.contains(x.rect.center())
                && x.rect.center().x > plot.right() - AXIS_W
                && t[2].iter().any(|k| k.label == x.text)
        })
        .cloned()
        .collect();
    assert!(drawn.len() >= 3, "{drawn:?}");
    check_drawn(&drawn, plot, &t[2], "CCF painted");
    r.set_scales(false);
    assert!(r.ticks(id).iter().all(Vec::is_empty));
    r.set_scales(true);
    assert!(!r.ticks(id)[2].is_empty());
    r.wave_mut(id).ccf = None;
    r.frames(3);
    assert!(r.ticks(id)[2].is_empty(), "Clear CCF");
    let _ = std::fs::remove_dir_all(&d);
}

/// Options ▸ Show scales applies to every WF / ACF window at once, in light and dark themes
/// alike (same ticks), and the sonograms do not change.
#[test]
fn show_scales_toggles_every_window_and_theme_independent() {
    let d = tmp("multi");
    let mut r = Run::new();
    let x = sa_gen::add_awgn(&sa_gen::tone(SR, 16_000, 700.0, 0.4, 0.0), 30.0, 1);
    let a = r.open(&write(&d, "a.wav", &x, SR));
    let b = r.open(&write(&d, "b.wav", &x, SR));
    r.a.graph.get_mut(a).unwrap().selection = Selection::default().with_time(0, 4000);
    let acf = r.run_op(a, Operation::new(OpKind::Acf), OpenAs::Lag);
    for id in [a, b, acf] {
        r.open_wf(id);
    }
    let ids = [a, b, acf];
    let sonos: Vec<Rect> = ids.iter().map(|i| r.a.views[i].sono.last_plot()).collect();
    for &id in &ids {
        let t = r.ticks(id);
        assert!(t[0].len() >= 2 && t[1].len() >= 2, "{id:?}: {t:?}");
    }
    let before: Vec<_> = ids.iter().map(|&i| r.ticks(i)).collect();
    r.set_scales(false);
    for &id in &ids {
        assert!(r.ticks(id).iter().all(Vec::is_empty), "{id:?} off");
    }
    r.set_scales(true);
    for (k, &id) in ids.iter().enumerate() {
        assert_eq!(r.ticks(id), before[k], "{id:?} back as before");
        assert_eq!(r.a.views[&id].sono.last_plot(), sonos[k]);
    }
    for theme in [egui::Theme::Light, egui::Theme::Dark] {
        r.a.ctx.set_theme(theme);
        r.frames(3);
        for (k, &id) in ids.iter().enumerate() {
            assert_eq!(r.ticks(id), before[k], "{theme:?}");
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Show scales is an application option, not a session one: a session restored with the
/// option off shows its WF window without scales (the off layout), and switching it on gives
/// the restored view's ticks.
#[test]
fn session_restore_honours_the_option() {
    let d = tmp("session");
    let mut r = Run::new();
    let x = sa_gen::add_awgn(&sa_gen::tone(SR, 80_000, 700.0, 0.4, 0.0), 30.0, 1);
    let id = r.open(&write(&d, "a.wav", &x, SR));
    r.open_wf(id);
    r.wave_mut(id).set_time_span((2.0, 4.0));
    r.frames(4);
    let span = r.wave(id).time_span().expect("zoomed");
    let snap = r.a.session_snapshot();
    let text = serde_json::to_string(&snap).unwrap();
    assert!(!text.contains("show_scales"), "not a session field");
    let choices: Vec<_> = snap
        .sources
        .iter()
        .map(|x| sa_session::SourceChoice::Use(x.path.clone()))
        .collect();

    let mut b = Run::new();
    b.set_scales(false);
    b.a.restore_session(snap, choices);
    b.pump("restore", |a| a.graph.len() == 1);
    let rid = *b.a.graph.ids().last().unwrap();
    b.settle(rid);
    assert!(!b.a.settings.show_scales);
    assert!(
        b.ticks(rid).iter().all(Vec::is_empty),
        "restored without scales"
    );
    let off = b.wave(rid).plot_rect();
    b.set_scales(true);
    let on = b.wave(rid).plot_rect();
    assert_eq!(on.left(), off.left() + AXIS_W);
    assert_eq!(on.bottom(), off.bottom() - AXIS_H);
    let (t0, t1) = b.wave(rid).time_span().expect("restored zoom");
    let t = b.ticks(rid);
    check_axis(&t[0], "restored");
    assert!(
        t[0].iter()
            .all(|k| k.value >= t0 - 1e-9 && k.value <= t1 + 1e-9),
        "{t0}..{t1}: {:?}",
        t[0]
    );
    // The restored view keeps the saved samples per point around the same place.
    assert!(
        (t0 - span.0).abs() < 0.5 * (span.1 - span.0),
        "{t0} vs {span:?}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// The mouse on the scales does only what U-5 / U-10 / U-13 say: a right click on the X scale
/// away from the markers, a click or a vertical drag on the Y scale change nothing (no
/// popup, no zoom, no pan, no marker); a right click on a marker on the X scale locks it; a
/// marker dragged on the WF's X scale is the document's (the sonogram sees it).
#[test]
fn scale_mouse_does_nothing_new() {
    let d = tmp("mouse");
    let mut r = Run::new();
    let x = sa_gen::add_awgn(&sa_gen::tone(SR, 80_000, 700.0, 0.4, 0.0), 30.0, 1);
    let id = r.open(&write(&d, "a.wav", &x, SR));
    r.open_wf(id);
    r.wave_mut(id).set_time_span((2.0, 4.0));
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(20_000, 24_000);
    r.frames(4);
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(2);
    let plot = r.wave(id).plot_rect();
    let (xs, ys) = strips(plot);
    let state = |r: &Run| {
        let w = r.wave(id);
        let st = w.session_state();
        (
            w.time_span(),
            st.vzoom,
            st.vpos,
            w.locked_marker(),
            r.sel(id),
        )
    };
    let s0 = state(&r);
    let (t0, t1) = s0.0.unwrap();
    let x_at = |s: usize| plot.left() + ((s as f64 / SR - t0) / (t1 - t0)) as f32 * plot.width();
    // Right click on the X scale away from the markers.
    r.click(pos2(x_at(30_000), xs.center().y), PointerButton::Secondary);
    assert_eq!(state(&r), s0, "right click away from a marker");
    assert!(!egui::Popup::is_any_open(&r.a.ctx), "no popup");
    // Clicks and drags on the Y scale.
    r.click(ys.center(), PointerButton::Primary);
    r.click(ys.center(), PointerButton::Secondary);
    assert!(!egui::Popup::is_any_open(&r.a.ctx), "no popup");
    r.drag(ys.center(), ys.center() + vec2(0.0, 120.0));
    r.drag(ys.center(), ys.center() + vec2(-30.0, -100.0));
    assert_eq!(state(&r), s0, "the Y scale has no mouse actions");
    // A right click on a marker on the X scale locks it (U-13), no popup.
    r.click(pos2(x_at(24_000), xs.center().y), PointerButton::Secondary);
    assert_eq!(r.wave(id).locked_marker(), Some(24_000));
    assert!(!egui::Popup::is_any_open(&r.a.ctx), "no popup");
    // A drag elsewhere on the scale: the locked marker anchors, the other end follows; the
    // document's markers (shared with the sonogram) change.
    r.drag(
        pos2(x_at(30_000), xs.center().y),
        pos2(x_at(30_000) + 60.0, xs.center().y),
    );
    let (a, b) = r.sel(id).time.unwrap();
    assert_eq!(a.min(b), 24_000, "locked marker kept: {a}..{b}");
    assert!(a.max(b) > 30_000, "{a}..{b}");
    // Right click again frees it.
    r.click(pos2(x_at(24_000), xs.center().y), PointerButton::Secondary);
    assert_eq!(r.wave(id).locked_marker(), None);
    let _ = std::fs::remove_dir_all(&d);
}

/// A small screen (as a huge UI zoom gives): the app draws, the WF plot keeps a usable size,
/// every painted X / Y label is a tick label inside its strip, none overlap.
#[test]
fn small_screen_scales_stay_clean() {
    let d = tmp("small");
    let x = sa_gen::add_awgn(&sa_gen::tone(SR, 16_000, 700.0, 0.4, 0.0), 30.0, 1);
    for screen in [vec2(480.0, 320.0), vec2(360.0, 260.0)] {
        let mut r = Run::with_screen(screen);
        let id = r.open(&write(&d, "a.wav", &x, SR));
        r.open_wf(id);
        r.frames(4);
        let plot = r.wave(id).plot_rect();
        let t = r.ticks(id);
        assert!(plot.width() >= 1.0 && plot.height() >= 1.0, "{plot:?}");
        let (xs, ys) = strips(plot);
        check_drawn(
            &strip_texts(&r.texts, xs),
            xs,
            &t[0],
            &format!("{screen:?} X"),
        );
        let ylab: Vec<Txt> = strip_texts(&r.texts, ys)
            .into_iter()
            .filter(|x| {
                t[1].iter()
                    .any(|k| k.label == x.text || k.label.starts_with(&x.text))
            })
            .collect();
        check_drawn(&ylab, ys, &t[1], &format!("{screen:?} Y"));
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// The sonogram's scales (now with the shared tick density) at typical zooms: the painted time
/// labels under the plot and frequency labels left of it are distinct, parse, and increase
/// left → right / bottom → top at an even spacing; about one per 90 / 64 points.
#[test]
fn sonogram_scales_still_read_right() {
    use crate::sonogram_view::SonoState;
    let d = tmp("sono");
    let mut r = Run::new();
    let x = sa_gen::add_awgn(&sa_gen::tone(SR, 80_000, 700.0, 0.4, 0.0), 30.0, 1);
    let id = r.open(&write(&d, "a.wav", &x, SR));
    for range in [
        None,
        Some([2.0, 4.0, 0.0, 4000.0]),
        Some([1.0, 1.05, 650.0, 750.0]),
    ] {
        if range.is_some() {
            r.a.views
                .get_mut(&id)
                .unwrap()
                .sono
                .restore_session(&SonoState {
                    range,
                    ..Default::default()
                });
        }
        r.frames(5);
        let plot = r.a.views[&id].sono.last_plot();
        let xs = Rect::from_min_max(
            pos2(plot.left(), plot.bottom()),
            pos2(plot.right(), plot.bottom() + AXIS_H),
        );
        let ys = Rect::from_min_max(
            pos2(plot.left() - AXIS_W, plot.top()),
            pos2(plot.left(), plot.bottom()),
        );
        for (strip, horiz, per) in [(xs, true, X_TICK_PX), (ys, false, Y_TICK_PX)] {
            let mut l = texts_in(&r.texts, strip);
            l.retain(|t| !t.text.trim().is_empty());
            l.sort_by(|a, b| {
                if horiz {
                    a.rect.center().x.total_cmp(&b.rect.center().x)
                } else {
                    b.rect.center().y.total_cmp(&a.rect.center().y)
                }
            });
            let what = format!("sonogram {range:?} {}", if horiz { "time" } else { "freq" });
            assert!(l.len() >= 2, "{what}: {l:?}");
            let set: HashSet<&str> = l.iter().map(|t| t.text.as_str()).collect();
            assert_eq!(set.len(), l.len(), "{what}: {l:?}");
            let v: Vec<f64> = l.iter().map(|t| scales::parse_label(&t.text)).collect();
            assert!(v.windows(2).all(|w| w[1] > w[0]), "{what}: {v:?}");
            let len = if horiz { plot.width() } else { plot.height() };
            assert!(
                l.len() as f32 <= 2.5 * (len / per).max(2.0) + 1.0,
                "{what}: {} labels in {len}",
                l.len()
            );
            // Even spacing: value per point is the same between all neighbours (labels at
            // the ends may be pushed inside the strip, so use the inner ones).
            if l.len() >= 4 {
                let c = |t: &Txt| {
                    if horiz {
                        t.rect.center().x
                    } else {
                        -t.rect.center().y
                    }
                };
                let k: Vec<f64> = (1..l.len() - 2)
                    .map(|i| (v[i + 1] - v[i]) / f64::from(c(&l[i + 1]) - c(&l[i])))
                    .collect();
                let m = k.iter().sum::<f64>() / k.len() as f64;
                assert!(
                    k.iter().all(|x| (x - m).abs() <= 0.05 * m.abs()),
                    "{what}: uneven {k:?} {l:?}"
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Unused-import guard for `nice_ticks` (kept for the sweeps' reference grid).
#[test]
fn reference_grid_matches_value_scale() {
    let (t, _) = nice_ticks(-1.0, 1.0, 6);
    let s = scales::y_ticks(YUnit::Value, -1.0, 1.0, 6.0 * Y_TICK_PX);
    assert_eq!(t, s.iter().map(|k| k.0).collect::<Vec<_>>());
}
