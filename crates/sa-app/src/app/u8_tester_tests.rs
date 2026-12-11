//! Tester's tests of U-8 (Waveform strip under the sonogram), U-9 (sinc reconstruction in the
//! time plots) and the lower toolbar's Remove DC offset button (U-1), on the whole application
//! in a headless egui context with synthetic events. What is drawn is read back from egui's
//! output shapes (trace paths by colour, the time-axis ticks and labels), so the checks do not
//! reuse the code's own coordinate mapping.

use super::*;
use crate::loader::LoadSource;
use crate::sonogram_view::{IqTrace, SonoState};
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, Shape, pos2};
use sa_core::{Complex32, Samples};
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);
/// Longest wait of [`Run::shot_when`] for a trace to be drawn.
const SHOT_WAIT: Duration = Duration::from_secs(20);
const SR: f64 = 8000.0;
/// Burst onset / end (samples) of the test records (2 s at 8 kHz).
const LEN: usize = 16_000;
const ON: usize = 6_123;
const OFF: usize = 12_000;

// Trace colours of the strip (wave_strip.rs) and the WF (wave_view.rs).
const STRIP_REAL: Color32 = Color32::from_rgb(80, 170, 255);
const STRIP_Q: Color32 = Color32::from_rgb(255, 160, 60);
const STRIP_MAG: Color32 = Color32::from_rgb(60, 220, 90);
const WF_TRACE: Color32 = Color32::from_rgb(40, 220, 240);
const WF_MARKER: Color32 = Color32::from_rgb(220, 220, 220);
const V_LINE: Color32 = Color32::from_rgb(255, 255, 255);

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

    fn frame_out(&mut self, events: Vec<Event>) -> egui::FullOutput {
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
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.frame_out(events).drop_without_applying_deltas();
    }

    /// One frame; the shapes it painted.
    fn shot(&mut self) -> Vec<Shape> {
        let out = self.frame_out(Vec::new());
        let sh = shapes(&out);
        out.drop_without_applying_deltas();
        sh
    }

    /// Shots until `ready` accepts the painted shapes (jobs polled in between), at most
    /// [`SHOT_WAIT`]; returns the last shapes either way (the caller's assertion reports a
    /// timeout). A slow runner (CI) can deliver a background result after `settle`, or show a
    /// window still fading in (its colours not yet the trace colours): a fixed number of
    /// frames before the read-back was flaky there.
    fn shot_when(&mut self, mut ready: impl FnMut(&mut Run, &[Shape]) -> bool) -> Vec<Shape> {
        let t0 = Instant::now();
        loop {
            let sh = self.shot();
            if ready(self, &sh) || t0.elapsed() > SHOT_WAIT {
                return sh;
            }
            self.a.poll_jobs();
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn button(&mut self, p: Pos2, b: PointerButton, pressed: bool) {
        self.frame(vec![Event::PointerButton {
            pos: p,
            button: b,
            pressed,
            modifiers: Modifiers::NONE,
        }]);
    }

    fn click_with(&mut self, p: Pos2, b: PointerButton) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.button(p, b, true);
        self.button(p, b, false);
        self.frames(3);
    }

    fn click(&mut self, p: Pos2) {
        self.click_with(p, PointerButton::Primary);
    }

    fn double_click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for _ in 0..2 {
            self.button(p, PointerButton::Primary, true);
            self.button(p, PointerButton::Primary, false);
        }
        self.frames(3);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
    }

    fn drag(&mut self, p0: Pos2, p1: Pos2) {
        self.time += 1.0;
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

    fn wheel(&mut self, p: Pos2, delta: egui::Vec2, modifiers: Modifiers) {
        self.frame(vec![Event::ModifiersChanged(modifiers)]);
        self.frame(vec![
            Event::PointerMoved(p),
            Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta,
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers,
            },
        ]);
        self.frames(30);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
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

    fn open_src(&mut self, path: &Path, src: LoadSource) -> DocId {
        let n = self.a.graph.len();
        self.a.start_load(path.to_path_buf(), src);
        self.pump("open", |a| a.graph.len() == n + 1);
        *self.a.graph.ids().last().unwrap()
    }

    /// Frames until the sonogram (and its strip's pyramid) are settled and no job runs.
    fn settle(&mut self, id: DocId) {
        let t0 = Instant::now();
        loop {
            self.frame(Vec::new());
            self.a.poll_jobs();
            if self.sono(id).is_settled() && self.a.jobs.is_empty() {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "settle timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
        self.frames(2);
    }

    fn sel(&self, id: DocId) -> Selection {
        self.a.graph.get(id).unwrap().selection
    }

    fn set_sel(&mut self, id: DocId, s: Selection) {
        self.a.graph.get_mut(id).unwrap().selection = s;
    }

    fn sono(&self, id: DocId) -> &crate::sonogram_view::SonogramView {
        &self.a.views[&id].sono
    }

    fn sono_mut(&mut self, id: DocId) -> &mut crate::sonogram_view::SonogramView {
        &mut self.a.views.get_mut(&id).unwrap().sono
    }

    fn range(&self, id: DocId) -> [f64; 4] {
        self.sono(id).session_state().range.unwrap()
    }

    /// Set the visible time span, keeping the strip's settings.
    fn set_span(&mut self, id: DocId, t0: f64, t1: f64) {
        let st = self.sono(id).session_state();
        let [_, _, f0, f1] = st.range.unwrap();
        self.sono_mut(id).restore_session(&SonoState {
            range: Some([t0, t1, f0, f1]),
            show_waveform: st.show_waveform,
            waveform_h: st.waveform_h,
            waveform_iq: st.waveform_iq,
            ..Default::default()
        });
        self.frames(2);
    }

    fn strip(&self, id: DocId) -> Rect {
        self.sono(id).last_wave_strip()
    }

    fn undo(&mut self) {
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, Command::Undo);
        self.frames(2);
    }

    fn raise(&mut self, id: Id) {
        let ctx = self.a.ctx.clone();
        self.a.mdi.activate(&ctx, id);
        self.frames(4);
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u8x-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Deterministic uniform noise in [−a, a].
fn noise(seed: u64, a: f64) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) * a) as f32
    }
}

/// 2 s at 8 kHz: low noise (±0.002), and from sample [`ON`] to [`OFF`] a 0.5-amplitude tone
/// starting at its peak (real: cos at 1000 Hz; I/Q: e^{jωt} at −1500 Hz).
fn burst(complex: bool) -> Samples {
    let mut n = noise(42, 0.002);
    if complex {
        (0..LEN)
            .map(|i| {
                let mut z = Complex32::new(n(), n());
                if (ON..OFF).contains(&i) {
                    let ph = -2.0 * std::f64::consts::PI * 1500.0 * (i - ON) as f64 / SR;
                    z += Complex32::new((0.5 * ph.cos()) as f32, (0.5 * ph.sin()) as f32);
                }
                z
            })
            .collect::<Vec<_>>()
            .into()
    } else {
        (0..LEN)
            .map(|i| {
                let mut v = n();
                if (ON..OFF).contains(&i) {
                    let ph = 2.0 * std::f64::consts::PI * 1000.0 * (i - ON) as f64 / SR;
                    v += (0.5 * ph.cos()) as f32;
                }
                v
            })
            .collect::<Vec<f32>>()
            .into()
    }
}

fn write(d: &Path, name: &str, x: &Samples) -> PathBuf {
    let p = d.join(name);
    sa_io::write_wav_file_meta(&p, x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    p
}

/// Open the burst record (real or I/Q) with the strip shown, the whole record in view.
fn open_burst(r: &mut Run, d: &Path, complex: bool) -> (DocId, Samples) {
    let x = burst(complex);
    let p = write(d, if complex { "iq.wav" } else { "re.wav" }, &x);
    let src = LoadSource::Wav(if complex {
        ChannelSelection::IQ
    } else {
        ChannelSelection::LEFT
    });
    let id = r.open_src(&p, src);
    assert_eq!(
        r.a.graph.get(id).unwrap().signal.info.kind == SignalKind::Complex,
        complex
    );
    r.frames(3);
    r.sono_mut(id).restore_session(&SonoState {
        range: Some([0.0, 2.0, if complex { -4000.0 } else { 0.0 }, 4000.0]),
        show_waveform: true,
        ..Default::default()
    });
    r.settle(id);
    (id, x)
}

// --------------------------------------------------------------------- shape read-back

fn flatten(s: &Shape, out: &mut Vec<Shape>) {
    match s {
        Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
        s => out.push(s.clone()),
    }
}

fn shapes(out: &egui::FullOutput) -> Vec<Shape> {
    let mut v = Vec::new();
    for c in &out.shapes {
        flatten(&c.shape, &mut v);
    }
    v
}

/// Points of the paths drawn in `col` with most points vertically inside `rect`.
fn trace(sh: &[Shape], col: Color32, rect: Rect) -> Vec<Pos2> {
    let mut best: Vec<Pos2> = Vec::new();
    for s in sh {
        if let Shape::Path(p) = s
            && p.stroke.color == egui::epaint::ColorMode::Solid(col)
            && !p.points.is_empty()
        {
            let inside = p
                .points
                .iter()
                .filter(|q| {
                    q.y >= rect.top() - 3.0
                        && q.y <= rect.bottom() + 3.0
                        && q.x >= rect.left() - 100.0
                        && q.x <= rect.right() + 100.0
                })
                .count();
            if inside == p.points.len() && inside > best.len() {
                best = p.points.clone();
            }
        }
    }
    best
}

/// What the strip painted (for a failed trace read-back): the strip state and the colours
/// and point counts of the paths in its rectangle.
fn strip_diag(r: &Run, id: DocId, sh: &[Shape]) -> String {
    let rect = r.strip(id);
    let paths: Vec<String> = sh
        .iter()
        .filter_map(|s| match s {
            Shape::Path(p) if p.points.iter().any(|q| rect.expand(3.0).contains(*q)) => {
                Some(format!("{:?} × {}", p.stroke.color, p.points.len()))
            }
            _ => None,
        })
        .collect();
    let v = r.sono(id);
    format!(
        "strip {rect:?}, plot {:?}, show {}, settled {}, jobs {}, range {:?}, paths {paths:?}",
        v.last_plot(),
        v.show_waveform,
        v.is_settled(),
        r.a.jobs.len(),
        v.session_state().range,
    )
}

/// Vertical line segments of colour `col` spanning `rect` (marker lines): their x.
fn v_lines(sh: &[Shape], col: Color32, rect: Rect) -> Vec<f32> {
    let mut xs: Vec<f32> = sh
        .iter()
        .filter_map(|s| match s {
            Shape::LineSegment { points, stroke }
                if stroke.color == col
                    && (points[0].x - points[1].x).abs() < 0.01
                    && (points[0].y - rect.top()).abs() < 0.5
                    && (points[1].y - rect.bottom()).abs() < 0.5 =>
            {
                Some(points[0].x)
            }
            _ => None,
        })
        .collect();
    xs.sort_by(f32::total_cmp);
    xs
}

/// The sonogram's time axis as drawn: (tick x, label value in s) pairs, from the tick marks
/// under the plot and their labels.
fn axis_ticks(sh: &[Shape], plot: Rect) -> Vec<(f32, f64)> {
    let mut ticks: Vec<f32> = sh
        .iter()
        .filter_map(|s| match s {
            Shape::LineSegment { points, .. }
                if (points[0].y - plot.bottom()).abs() < 0.01
                    && (points[1].y - (plot.bottom() + 4.0)).abs() < 0.01
                    && (points[0].x - points[1].x).abs() < 0.01 =>
            {
                Some(points[0].x)
            }
            _ => None,
        })
        .collect();
    ticks.sort_by(f32::total_cmp);
    ticks.dedup();
    let mut labels: Vec<(f32, f64)> = sh
        .iter()
        .filter_map(|s| match s {
            Shape::Text(t) if t.pos.y > plot.bottom() && t.pos.y < plot.bottom() + 16.0 => {
                let v: f64 = t.galley.text().strip_suffix(" s")?.trim().parse().ok()?;
                Some((t.pos.x + 0.5 * t.galley.size().x, v))
            }
            _ => None,
        })
        .collect();
    labels.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(
        ticks.len(),
        labels.len(),
        "tick marks {ticks:?} vs labels {labels:?}"
    );
    assert!(ticks.len() >= 2, "time axis ticks: {ticks:?}");
    ticks.into_iter().zip(labels.iter().map(|l| l.1)).collect()
}

/// x of time `t` read from the drawn time axis (first and last tick).
fn axis_x(ticks: &[(f32, f64)], t: f64) -> f32 {
    let (xa, ta) = ticks[0];
    let (xb, tb) = *ticks.last().unwrap();
    xa + ((t - ta) / (tb - ta)) as f32 * (xb - xa)
}

/// x where the drawn line first crosses half the trace's largest distance from the `zero`
/// line (linear between its vertices, as drawn).
fn onset_x(pts: &[Pos2], zero: f32) -> Option<f32> {
    let peak = pts.iter().fold(0.0f32, |a, p| a.max((p.y - zero).abs()));
    let h = 0.5 * peak;
    let k = pts.iter().position(|p| (p.y - zero).abs() > h)?;
    if k == 0 {
        return Some(pts[0].x);
    }
    let (a, b) = (pts[k - 1], pts[k]);
    let (da, db) = ((a.y - zero).abs(), (b.y - zero).abs());
    Some(a.x + (b.x - a.x) * ((h - da) / (db - da).max(1e-6)).clamp(0.0, 1.0))
}

fn median_dx(pts: &[Pos2]) -> f32 {
    let mut d: Vec<f32> = pts.windows(2).map(|w| w[1].x - w[0].x).collect();
    d.sort_by(f32::total_cmp);
    d.get(d.len() / 2).copied().unwrap_or(0.0)
}

// =================================================================== alignment (U-8)

/// The strip's burst onset is at the x of the onset time on the sonogram's drawn time axis.
fn check_alignment(r: &mut Run, id: DocId, complex: bool, what: &str) {
    let iq = r.sono(id).session_state().waveform_iq.unwrap_or_default();
    let col = if complex && iq == IqTrace::Magnitude {
        STRIP_MAG
    } else {
        STRIP_REAL
    };
    let sh = r.shot_when(|r, sh| trace(sh, col, r.strip(id)).len() > 1);
    let plot = r.sono(id).last_plot();
    let strip = r.strip(id);
    assert_eq!(
        (strip.left(), strip.right()),
        (plot.left(), plot.right()),
        "{what}: strip spans the plot"
    );
    let ticks = axis_ticks(&sh, plot);
    let [t0, t1, ..] = r.range(id);
    // The drawn axis agrees with the view range (sanity of the read-back).
    for &(x, t) in &ticks {
        let want = plot.left() + ((t - t0) / (t1 - t0)) as f32 * plot.width();
        assert!(
            (x - want).abs() < 0.05,
            "{what}: tick {t} at {x}, want {want}"
        );
    }
    // The burst jumps from ≈ 0 at sample ON − 1 to its peak at ON: the line through the
    // samples (straight or band-limited) crosses half the peak half-way, at ON − ½.
    let t_on = (ON as f64 - 0.5) / SR;
    let want = axis_x(&ticks, t_on);
    let zero = if col == STRIP_MAG {
        strip.bottom() - 3.0
    } else {
        strip.center().y
    };
    let pts = trace(&sh, col, strip);
    assert!(
        pts.len() > 1,
        "{what}: no strip trace; {}",
        strip_diag(r, id, &sh)
    );
    let got = onset_x(&pts, zero).unwrap_or_else(|| panic!("{what}: no onset"));
    let px_per_sample = plot.width() as f64 / ((t1 - t0) * SR);
    let tol = 1.5 + 0.15 * px_per_sample as f32;
    println!(
        "{what}: view {t0:.4}..{t1:.4} s, {px_per_sample:.3} px/sample, onset x {got:.2} vs \
         axis {want:.2} (Δ {:.2} px, tol {tol:.2})",
        got - want
    );
    assert!(
        (got - want).abs() <= tol,
        "{what}: strip onset at x {got}, the time axis puts {t_on} s at {want} (tol {tol})"
    );
}

fn alignment_sweep(complex: bool) {
    let d = tmp(if complex { "align-iq" } else { "align-re" });
    let mut r = Run::new();
    let (id, _) = open_burst(&mut r, &d, complex);
    let t_on = ON as f64 / SR;
    let tag = if complex { "I/Q" } else { "real" };
    check_alignment(&mut r, id, complex, &format!("{tag} full"));
    // Zoom levels: decimated, lines, sinc (2.5 / 12.5 px per sample on a ~1000 px plot);
    // onset near the left, the middle and the right; one view starting before the record.
    for span in [0.25, 0.05, 0.01, 0.003] {
        for frac in [0.15, 0.5, 0.85] {
            let t0 = t_on - frac * span;
            r.set_span(id, t0, t0 + span);
            r.settle(id);
            check_alignment(&mut r, id, complex, &format!("{tag} span {span} at {frac}"));
        }
    }
    r.set_span(id, -0.3, 1.0);
    r.settle(id);
    check_alignment(&mut r, id, complex, &format!("{tag} from before the start"));
    // After resizing the strip (drag its top edge up 120 points) and zoomed into sinc.
    r.set_span(id, t_on - 0.004, t_on + 0.006);
    r.settle(id);
    let s = r.strip(id);
    let h0 = s.height();
    r.drag(
        pos2(s.center().x, s.top() + 2.0),
        pos2(s.center().x, s.top() - 118.0),
    );
    r.settle(id);
    let h1 = r.strip(id).height();
    assert!((h1 - (h0 + 120.0)).abs() < 2.0, "resized {h0} → {h1}");
    check_alignment(&mut r, id, complex, &format!("{tag} resized"));
    if complex {
        // I and Q: the I trace (cos at the onset) lines up too.
        let st = r.sono(id).session_state();
        r.sono_mut(id).restore_session(&SonoState {
            waveform_iq: Some(IqTrace::IandQ),
            ..st
        });
        r.settle(id);
        check_alignment(&mut r, id, complex, "I/Q as I and Q");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// U-8: a burst's onset in the strip is at the sonogram time axis' x of the onset time — real
/// record, at four zoom levels × three scroll positions, from before the record start and
/// after resizing the strip.
#[test]
fn strip_onset_aligns_with_time_axis_real() {
    alignment_sweep(false);
}

/// U-8: the same for an I/Q record (|I+jQ| from the bottom line, and I and Q).
#[test]
fn strip_onset_aligns_with_time_axis_iq() {
    alignment_sweep(true);
}

// ======================================================== sinc switch in the app (U-9)

/// Strip trace for `pps` points per sample around t = 1 s (inside the burst).
fn strip_trace_at(r: &mut Run, id: DocId, pps: f64, col: Color32) -> (Vec<Pos2>, f64, f64) {
    let w = f64::from(r.strip(id).width());
    let span = w / (pps * SR);
    let t0 = 0.95;
    r.set_span(id, t0, t0 + span);
    r.settle(id);
    let sh = r.shot_when(|r, sh| trace(sh, col, r.strip(id)).len() > 1);
    let [a, b, ..] = r.range(id);
    assert!(
        ((b - a) - span).abs() < 1e-9,
        "span kept: {} vs {span}",
        b - a
    );
    (trace(&sh, col, r.strip(id)), a, b)
}

/// U-9: the strip switches to the reconstruction exactly at ≥ 4 points per sample (and back
/// below), and in sinc mode every sample of the view is a vertex at its exact value (real:
/// the value; I/Q: |I + jQ|).
#[test]
fn strip_switches_to_sinc_at_four_px_per_sample() {
    for complex in [false, true] {
        let d = tmp(if complex { "sw-iq" } else { "sw-re" });
        let mut r = Run::new();
        let (id, x) = open_burst(&mut r, &d, complex);
        let col = if complex { STRIP_MAG } else { STRIP_REAL };
        let val = |i: usize| -> f64 {
            match &x {
                Samples::Real(v) => f64::from(v[i]),
                Samples::Complex(v) => f64::from(v[i].norm()),
            }
        };
        let peak = (0..LEN).map(val).fold(0.0f64, |a, v| a.max(v.abs()));
        for pps in [3.0, 3.95, 3.99, 4.01, 4.05, 6.5, 20.0, 3.9] {
            let (pts, t0, _) = strip_trace_at(&mut r, id, pps, col);
            let strip = r.strip(id);
            let dx = median_dx(&pts);
            let sinc = dx < 1.5;
            println!(
                "{}: {pps} px/sample: {} points, median Δx {dx:.3} px → {}",
                if complex { "I/Q" } else { "real" },
                pts.len(),
                if sinc { "sinc" } else { "lines" }
            );
            assert_eq!(sinc, pps >= 4.0, "pps {pps}: median Δx {dx}");
            if !sinc {
                assert!(
                    (f64::from(dx) - pps).abs() < 0.01,
                    "one point per sample: {dx}"
                );
                continue;
            }
            // Every sample in view is a vertex with its value (y mapping of the strip:
            // real around the centre, 0.45·h per 1.1·peak; |z| from bottom − 3, (h − 19) per
            // 1.1·peak — 10 % headroom for the overshoot between samples, the label line free).
            let (zero, scale) = if complex {
                (
                    strip.bottom() - 3.0,
                    f64::from(strip.height() - 19.0) / (1.1 * peak),
                )
            } else {
                (
                    strip.center().y,
                    f64::from(strip.height() * 0.45) / (1.1 * peak),
                )
            };
            let x_of = |i: usize| strip.left() + ((i as f64 / SR - t0) * SR * pps) as f32;
            let i0 = (t0 * SR).ceil() as usize;
            let n_vis = (f64::from(strip.width()) / pps).floor() as usize;
            let mut worst = 0.0f32;
            for i in i0..i0 + n_vis {
                let xi = x_of(i);
                let p = pts
                    .iter()
                    .min_by(|a, b| (a.x - xi).abs().total_cmp(&(b.x - xi).abs()))
                    .unwrap();
                assert!(
                    (p.x - xi).abs() < 0.02,
                    "sample {i}: no vertex at {xi} ({})",
                    p.x
                );
                let want = zero - (val(i) * scale) as f32;
                worst = worst.max((p.y - want).abs());
            }
            assert!(
                worst < 0.02,
                "pps {pps}: vertex off its sample by {worst} px"
            );
        }
        let _ = std::fs::remove_dir_all(&d);
    }
}

/// U-9: the WF window switches to the reconstruction at ≥ 4 points per sample and back.
#[test]
fn wf_switches_to_sinc_at_four_px_per_sample() {
    let d = tmp("wf-sw");
    let mut r = Run::new();
    let (id, _) = open_burst(&mut r, &d, false);
    r.set_sel(id, Selection::default().with_time(7000, 9000));
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(6);
    r.pump("wf", |_| true);
    let wf = |r: &mut Run, span_s: f64| -> (Vec<Pos2>, f64) {
        let t0 = 1.0;
        r.a.views
            .get_mut(&id)
            .unwrap()
            .wave
            .as_mut()
            .unwrap()
            .set_time_span((t0, t0 + span_s));
        r.frames(4);
        let screen = Rect::from_min_size(Pos2::ZERO, SCREEN);
        let sh = r.shot_when(|r, sh| {
            let settled =
                r.a.views
                    .get_mut(&id)
                    .and_then(|v| v.wave.as_mut())
                    .is_some_and(|w| w.is_settled());
            settled && trace(sh, WF_TRACE, screen).len() > 1
        });
        let (a, b) = r.a.views[&id].wave.as_ref().unwrap().time_span().unwrap();
        (trace(&sh, WF_TRACE, screen), (b - a) * SR)
    };
    // The canvas width from a lines view: one vertex per sample.
    let (pts, samples) = wf(&mut r, 0.06);
    let dx = f64::from(median_dx(&pts));
    assert!(dx > 1.0 && dx < 4.0, "lines view: {dx} px per sample");
    let w = dx * samples;
    println!("WF canvas ≈ {w:.1} px");
    for pps in [3.0, 3.95, 4.05, 6.0, 30.0, 3.9] {
        let (pts, samples) = wf(&mut r, w / (pps * SR));
        let got_pps = w / samples;
        let dx = median_dx(&pts);
        let sinc = dx < 1.5;
        println!(
            "WF {pps} ({got_pps:.3}) px/sample: {} points, median Δx {dx:.3} → {}",
            pts.len(),
            if sinc { "sinc" } else { "lines" }
        );
        assert_eq!(sinc, pps >= 4.0, "WF at {pps} px/sample: median Δx {dx}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

// ============================================ plot_sinc / sinc_settle (FSK, OFDM review)

/// One frame of a 800×300 egui_plot showing x ∈ `bounds` (y ±1) and calling
/// [`crate::plot_util::plot_sinc`] for `x` with the mapping `x = x0 + i·dx`; `then` (if
/// given) moves the X bounds inside the closure, as a wheel / full-view does. Returns the
/// points, the plot's width and whether a repaint was requested.
struct PlotRun {
    ctx: egui::Context,
    time: f64,
    sc: crate::plot_util::SincScratch,
}

impl PlotRun {
    fn new() -> PlotRun {
        PlotRun {
            ctx: egui::Context::default(),
            time: 0.0,
            sc: Default::default(),
        }
    }

    fn frame(
        &mut self,
        x: &[f32],
        map: (f64, f64),
        clip: (usize, usize),
        bounds: Option<(f64, f64)>,
        then: Option<(f64, f64)>,
    ) -> (Option<Vec<[f64; 2]>>, f32, bool) {
        let (got, width, repaint, _) = self.frame2(x, map, clip, bounds, then);
        (got, width, repaint)
    }

    /// [`Self::frame`], plus whether the *previous* frame's repaint requests include one
    /// from plot_util.rs (sinc_settle): egui answers each request with two repaints, so the
    /// output flag alone cannot tell who asked.
    fn frame2(
        &mut self,
        x: &[f32],
        map: (f64, f64),
        clip: (usize, usize),
        bounds: Option<(f64, f64)>,
        then: Option<(f64, f64)>,
    ) -> (Option<Vec<[f64; 2]>>, f32, bool, bool) {
        self.time += 0.03;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1000.0, 600.0))),
            time: Some(self.time),
            ..Default::default()
        };
        let mut got = None;
        let mut width = 0.0;
        let mut prev_settle = false;
        let sc = &mut self.sc;
        let out = self.ctx.run_ui(input, |ui| {
            prev_settle = ui
                .ctx()
                .repaint_causes()
                .iter()
                .any(|c| c.file.ends_with("plot_util.rs"));
            let mut used = None;
            let resp = egui_plot::Plot::new("u9t")
                .width(800.0)
                .height(300.0)
                .auto_bounds(false)
                .default_x_bounds(0.0, 100.0)
                .default_y_bounds(-1.0, 1.0)
                .show(ui, |pu| {
                    if let Some((a, b)) = bounds {
                        pu.set_plot_bounds_x(a..=b);
                    }
                    width = pu.transform().frame().width();
                    let get = |i: usize| x[i];
                    got = crate::plot_util::plot_sinc(pu, x.len(), map, &get, clip, sc, &mut used);
                    if let Some((a, b)) = then {
                        pu.set_plot_bounds_x(a..=b);
                    }
                });
            crate::plot_util::sinc_settle(ui, used, &resp.transform);
        });
        let repaint = out
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .is_some_and(|v| v.repaint_delay == Duration::ZERO);
        out.drop_without_applying_deltas();
        (got, width, repaint, prev_settle)
    }

    /// Frames with fixed bounds until egui stops asking for repaints.
    fn quiet(&mut self, x: &[f32], map: (f64, f64), clip: (usize, usize)) {
        for k in 0..30 {
            let (_, _, rep) = self.frame(x, map, clip, None, None);
            if !rep && k > 2 {
                return;
            }
        }
        panic!("the plot never stops repainting with fixed bounds");
    }
}

/// U-9 in the egui_plot views: the FSK trace maps sample i to x = i/sps (map (0, 1/sps)), the
/// OFDM review to x = i (map (0, 1)); in sinc mode every sample in the clip range of the view
/// ± one span is a vertex at x0 + i·dx with its exact value, nothing lies outside the clip
/// range, and below 4 points per sample the plot keeps its samples (None).
#[test]
fn plot_sinc_x_mapping_fsk_and_ofdm() {
    let x: Vec<f32> = sa_gen::add_awgn(&sa_gen::tone(9600.0, 4000, 2100.0, 0.6, 0.4), 15.0, 9)
        .as_real()
        .unwrap()
        .to_vec();
    // (map, view in plot X, clip)
    type Case = ((f64, f64), (f64, f64), (usize, usize));
    let cases: [Case; 5] = [
        ((0.0, 1.0 / 8.0), (100.0, 110.0), (0, 4000)), // FSK, 8 samples per symbol
        ((0.0, 1.0 / 8.0), (100.0, 110.0), (820, 870)), // FSK, clipped to the slice
        ((0.0, 1.0), (1000.0, 1100.0), (0, 4000)),     // OFDM review
        ((0.0, 1.0 / 3.3), (5.0, 20.0), (0, 4000)),    // fractional sps
        ((0.0, 1.0), (3950.0, 4050.0), (0, 4000)),     // view past the end
    ];
    for (map, (b0, b1), clip) in cases {
        let mut p = PlotRun::new();
        p.frame(&x, map, clip, Some((b0, b1)), None);
        let (got, width, _) = p.frame(&x, map, clip, None, None);
        let span_samples = (b1 - b0) / map.1;
        let pps = f64::from(width) / span_samples;
        let pts = got.unwrap_or_else(|| panic!("{map:?} {b0}..{b1}: {pps} px/sample → sinc"));
        let (x0, dx) = map;
        let lo = (((b0 - (b1 - b0)) - x0) / dx).floor().max(clip.0 as f64) as usize;
        let hi = (((b1 + (b1 - b0)) - x0) / dx)
            .ceil()
            .min((clip.1 - 1) as f64) as usize;
        for (i, &xv) in x.iter().enumerate().take(hi + 1).skip(lo) {
            let xi = x0 + i as f64 * dx;
            let hit = pts.iter().find(|q| (q[0] - xi).abs() < 1e-9 * dx.max(1.0));
            assert_eq!(
                hit.map(|q| q[1]),
                Some(f64::from(xv)),
                "{map:?}: sample {i} at x {xi}"
            );
        }
        let (cmin, cmax) = (
            x0 + clip.0 as f64 * dx - 1e-9,
            x0 + (clip.1 - 1) as f64 * dx + 1e-9,
        );
        assert!(
            pts.iter().all(|q| q[0] >= cmin && q[0] <= cmax),
            "{map:?}: points outside the clip range"
        );
        assert!(pts.windows(2).all(|w| w[1][0] > w[0][0]), "monotonic x");
        println!(
            "plot_sinc {map:?} view {b0}..{b1}: {pps:.2} px/sample, {} points",
            pts.len()
        );
    }
    // Below the threshold: None (the plot draws its samples).
    let mut p = PlotRun::new();
    p.frame(&x, (0.0, 1.0 / 8.0), (0, 4000), Some((0.0, 400.0)), None);
    let (got, width, _) = p.frame(&x, (0.0, 1.0 / 8.0), (0, 4000), None, None);
    assert!(got.is_none(), "{} px/sample: no sinc", width / 3200.0);
    // Exactly around the threshold (plot width w: span = w / pps samples).
    for (pps, want) in [(3.97, false), (4.03, true)] {
        let mut p = PlotRun::new();
        let (_, w, _) = p.frame(&x, (0.0, 1.0), (0, 4000), Some((0.0, 10.0)), None);
        let span = f64::from(w) / pps;
        p.frame(
            &x,
            (0.0, 1.0),
            (0, 4000),
            Some((1000.0, 1000.0 + span)),
            None,
        );
        let (got, _, _) = p.frame(&x, (0.0, 1.0), (0, 4000), None, None);
        assert_eq!(got.is_some(), want, "{pps} px/sample");
    }
    // Empty series (FSK on I/Q: nothing to draw) and an empty clip: no panic, no points.
    let mut p = PlotRun::new();
    p.frame(&[], (0.0, 1.0), (0, 0), Some((0.0, 10.0)), None);
    let (got, _, _) = p.frame(&[], (0.0, 1.0), (0, 0), None, None);
    assert!(got.is_none_or(|v| v.is_empty()));
}

/// U-9 sinc_settle: a frame that moves the X bounds after the reconstruction was made asks
/// for exactly one more frame (one request from plot_util.rs); that frame (bounds unchanged)
/// asks for none, and once egui's own second repaint is done the plot is quiet — no endless
/// repaint, in sinc mode and zoomed out.
#[test]
fn sinc_settle_one_extra_repaint() {
    let x: Vec<f32> = sa_gen::tone(8000.0, 4000, 900.0, 0.5, 0.0)
        .as_real()
        .unwrap()
        .to_vec();
    let m = (0.0, 1.0);
    let c = (0, 4000);
    for (view, moved) in [
        ((1000.0, 1050.0), (1010.0, 1060.0)), // sinc, pan
        ((1000.0, 1050.0), (1000.0, 1020.0)), // sinc, zoom in
        ((1000.0, 1050.0), (0.0, 4000.0)),    // sinc → full view
        ((0.0, 4000.0), (1000.0, 1050.0)),    // zoomed out → sinc
    ] {
        let mut p = PlotRun::new();
        p.frame(&x, m, c, Some(view), None);
        p.quiet(&x, m, c);
        let (_, _, rep, by) = p.frame2(&x, m, c, None, None);
        assert!(!rep && !by, "{view:?}: no repaint while nothing moves");
        // The wheel / full view moves the bounds after plot_sinc in this frame.
        let (_, _, rep, _) = p.frame2(&x, m, c, None, Some(moved));
        assert!(rep, "{view:?} → {moved:?}: a repaint requested");
        let (got, w, _, by) = p.frame2(&x, m, c, None, None);
        assert!(
            by,
            "{view:?} → {moved:?}: the request came from sinc_settle"
        );
        let want = crate::plot_util::wants_sinc(moved.1 - moved.0, f64::from(w));
        assert_eq!(got.is_some(), want, "the extra frame follows the new view");
        let (_, _, _, by) = p.frame2(&x, m, c, None, None);
        assert!(
            !by,
            "{view:?} → {moved:?}: the extra frame asks for no other"
        );
        let mut n = 0;
        for _ in 0..6 {
            let (_, _, rep, by) = p.frame2(&x, m, c, None, None);
            assert!(!by, "no further sinc_settle requests");
            n += usize::from(rep);
        }
        assert_eq!(n, 0, "{view:?} → {moved:?}: no endless repaint");
    }
}

// ======================================================== strip workflows (U-8)

/// Check box off → on → off keeps the strip's settings in a session round trip (with the
/// strip off, height and I/Q choice are still saved).
#[test]
fn strip_session_round_trip_off_keeps_settings() {
    let d = tmp("sess");
    let mut r = Run::new();
    let (id, _) = open_burst(&mut r, &d, true);
    let st = r.sono(id).session_state();
    r.sono_mut(id).restore_session(&SonoState {
        waveform_h: Some(222.0),
        waveform_iq: Some(IqTrace::IandQ),
        ..st
    });
    r.frames(3);
    // Off with the check box.
    let cb = r.sono(id).last_wave_box();
    r.click(cb.center());
    assert!(!r.sono(id).show_waveform);
    let file = d.join("s.sasession");
    r.a.save_session(file.clone());
    r.pump("save", |_| file.exists());
    let mut b = Run::new();
    b.a.open_session(file.clone());
    b.pump("restore", |a| a.graph.len() == 1);
    assert!(b.a.errors.is_empty(), "{:?}", b.a.errors);
    let id2 = *b.a.graph.ids().last().unwrap();
    b.frames(3);
    let st = b.sono(id2).session_state();
    assert!(!st.show_waveform);
    assert_eq!(st.waveform_h, Some(222.0));
    assert_eq!(st.waveform_iq, Some(IqTrace::IandQ));
    // On again: the restored height and trace.
    let cb = b.sono(id2).last_wave_box();
    b.click(cb.center());
    b.settle(id2);
    assert!((b.strip(id2).height() - 222.0).abs() < 0.5);
    let sh = b.shot_when(|b, sh| {
        let s = b.strip(id2);
        trace(sh, STRIP_REAL, s).len() > 1 && trace(sh, STRIP_Q, s).len() > 1
    });
    let s = b.strip(id2);
    assert!(trace(&sh, STRIP_REAL, s).len() > 1, "I drawn");
    assert!(trace(&sh, STRIP_Q, s).len() > 1, "Q drawn");
    assert!(trace(&sh, STRIP_MAG, s).is_empty(), "no |z|");
    // Out-of-range heights in a session are clamped.
    for (h, want) in [(5.0, 40.0), (1e6, 400.0), (-3.0, 40.0)] {
        let st = b.sono(id2).session_state();
        b.sono_mut(id2).restore_session(&SonoState {
            waveform_h: Some(h),
            ..st
        });
        b.frames(2);
        assert_eq!(b.sono(id2).session_state().waveform_h, Some(want), "{h}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

fn find_text(sh: &[Shape], s: &str) -> Option<Rect> {
    sh.iter().find_map(|x| match x {
        Shape::Text(t) if t.galley.text() == s => Some(Rect::from_min_size(t.pos, t.galley.size())),
        _ => None,
    })
}

/// Right-click menu: I/Q records offer |I+jQ| / I and Q (the traces drawn follow); a real
/// record offers no I/Q entries; "Hide the Waveform strip" unticks the box.
#[test]
fn strip_context_menu() {
    let d = tmp("menu");
    let mut r = Run::new();
    let (id, _) = open_burst(&mut r, &d, true);
    let s = r.strip(id);
    let p = pos2(s.center().x, s.center().y);
    let pick = |r: &mut Run, label: &str| {
        r.click_with(p, PointerButton::Secondary);
        let sh = r.shot();
        let at = find_text(&sh, label).unwrap_or_else(|| panic!("menu entry {label:?} not shown"));
        r.click(at.center());
        r.frames(3);
    };
    pick(&mut r, "I and Q");
    assert_eq!(r.sono(id).session_state().waveform_iq, Some(IqTrace::IandQ));
    let sh =
        r.shot_when(|_, sh| trace(sh, STRIP_REAL, s).len() > 1 && trace(sh, STRIP_Q, s).len() > 1);
    assert!(trace(&sh, STRIP_REAL, s).len() > 1 && trace(&sh, STRIP_Q, s).len() > 1);
    assert!(trace(&sh, STRIP_MAG, s).is_empty());
    pick(&mut r, "|I+jQ| (envelope)");
    assert_eq!(
        r.sono(id).session_state().waveform_iq,
        Some(IqTrace::Magnitude)
    );
    let sh = r.shot_when(|_, sh| trace(sh, STRIP_MAG, s).len() > 1);
    assert!(trace(&sh, STRIP_MAG, s).len() > 1);
    assert!(trace(&sh, STRIP_Q, s).is_empty());
    assert_eq!(
        r.sel(id),
        Selection::default(),
        "menu clicks set no markers"
    );
    pick(&mut r, "Hide the Waveform strip");
    assert!(!r.sono(id).show_waveform);
    // A real record: no I/Q entries.
    let (id2, _) = open_burst(&mut r, &d, false);
    r.raise(doc_window_id(id2));
    let s2 = r.strip(id2);
    r.click_with(s2.center(), PointerButton::Secondary);
    let sh = r.shot();
    assert!(
        find_text(&sh, "Hide the Waveform strip").is_some(),
        "menu shown"
    );
    assert!(
        find_text(&sh, "I and Q").is_none(),
        "no I/Q entry for a real record"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Height: dragging the top edge clamps to 40…400 points; the sonogram plot gives / takes the
/// room in the same frame; the height is saved.
#[test]
fn strip_height_limits() {
    let d = tmp("height");
    let mut r = Run::new();
    let (id, _) = open_burst(&mut r, &d, false);
    let plot0 = r.sono(id).last_plot();
    let s = r.strip(id);
    assert!(
        (s.height() - 100.0).abs() < 0.5,
        "default 100: {}",
        s.height()
    );
    r.drag(
        pos2(s.center().x, s.top() + 2.0),
        pos2(s.center().x, s.top() - 1000.0),
    );
    r.frames(2);
    assert_eq!(r.sono(id).session_state().waveform_h, Some(400.0));
    let up = r.sono(id).last_plot();
    println!(
        "height 400: strip {:?}, plot {} → {}",
        r.strip(id),
        plot0.height(),
        up.height()
    );
    assert!((r.strip(id).height() - 400.0).abs() < 0.5);
    assert!(up.height() < plot0.height(), "plot made room");
    assert!(up.height() >= 120.0 - 0.5, "plot keeps its minimum");
    let s = r.strip(id);
    r.drag(
        pos2(s.center().x, s.top() + 2.0),
        pos2(s.center().x, s.top() + 1000.0),
    );
    r.frames(2);
    assert_eq!(r.sono(id).session_state().waveform_h, Some(40.0));
    assert!((r.strip(id).height() - 40.0).abs() < 0.5);
    assert!(
        r.sono(id).last_plot().height() > plot0.height(),
        "room given back"
    );
    assert_eq!(r.sel(id), Selection::default(), "resizing sets no markers");
    let _ = std::fs::remove_dir_all(&d);
}

/// Marker drags in the strip that run past the record's ends clamp to 0 / len; Undo restores
/// each step; a double-click with no markers changes nothing; neither changes the view.
#[test]
fn strip_marker_drags_at_the_ends() {
    let d = tmp("ends");
    let mut r = Run::new();
    let (id, _) = open_burst(&mut r, &d, false);
    // View past the end of the record (black area of the sonogram).
    r.set_span(id, 1.5, 2.5);
    r.settle(id);
    let s = r.strip(id);
    let [v0, v1, ..] = r.range(id);
    println!("view asked 1.5..2.5 s, got {v0}..{v1}");
    assert!(v1 > 2.0 + 0.1, "the view reaches past the end: {v0}..{v1}");
    let x_at = |t: f64| s.left() + ((t - v0) / (v1 - v0)) as f32 * s.width();
    let y = s.center().y;
    r.drag(pos2(x_at(1.8), y), pos2(x_at(v1 - 0.02), y));
    let (a, b) = r.sel(id).time.expect("markers");
    let tol = (SR / f64::from(s.width())) as usize + 2;
    assert!(a.abs_diff(14_400) <= tol, "start {a}");
    assert_eq!(b, LEN, "clamped to the end");
    let range = r.range(id);
    // Before the start.
    r.set_span(id, -0.5, 0.5);
    r.settle(id);
    let [v0, v1, ..] = r.range(id);
    println!("view asked -0.5..0.5 s, got {v0}..{v1}");
    assert!(v0 < -0.1, "the view starts before the record: {v0}..{v1}");
    let x_at = |t: f64| s.left() + ((t - v0) / (v1 - v0)) as f32 * s.width();
    r.drag(pos2(x_at(0.3), y), pos2(x_at(v0 + 0.02), y));
    let (a2, b2) = r.sel(id).time.unwrap();
    assert_eq!(a2, 0, "clamped to the start");
    assert!(b2.abs_diff(2400) <= tol, "end {b2}");
    r.undo();
    assert_eq!(r.sel(id).time, Some((a, b)));
    r.undo();
    assert_eq!(r.sel(id).time, None);
    // Double-click with no markers: nothing to toggle, view unchanged.
    let before = r.range(id);
    r.double_click(pos2(x_at(0.0), y));
    assert_eq!(r.sel(id), Selection::default());
    assert_eq!(r.range(id), before, "double-click leaves the view");
    assert_ne!(range, before);
    let _ = std::fs::remove_dir_all(&d);
}

/// U-10 in the strip: ⌘ + wheel zooms time around the pointer (the time under it stays),
/// plain scroll pans; the frequency range never changes.
#[test]
fn strip_wheel_zooms_around_the_pointer() {
    let d = tmp("wheel");
    let mut r = Run::new();
    let (id, _) = open_burst(&mut r, &d, false);
    r.set_span(id, 0.5, 1.5);
    r.settle(id);
    let s = r.strip(id);
    let p = pos2(s.left() + 0.25 * s.width(), s.center().y);
    let [t0, t1, f0, f1] = r.range(id);
    let t_under = t0 + 0.25 * (t1 - t0);
    r.wheel(p, egui::vec2(0.0, 120.0), Modifiers::COMMAND);
    let [a, b, g0, g1] = r.range(id);
    assert!(b - a < 0.9 * (t1 - t0), "zoomed in: {}", b - a);
    let under = a + 0.25 * (b - a);
    assert!(
        (under - t_under).abs() < 2.0 * (t1 - t0) / f64::from(s.width()),
        "time under the pointer kept: {t_under} → {under}"
    );
    assert_eq!((g0, g1), (f0, f1), "frequency untouched");
    // Pinch (zoom event) around the pointer too.
    r.frame(vec![Event::PointerMoved(p)]);
    r.frame(vec![Event::Zoom(1.5)]);
    r.frames(3);
    let [a2, b2, h0, h1] = r.range(id);
    assert!(b2 - a2 < b - a, "pinch zoomed in");
    let under2 = a2 + 0.25 * (b2 - a2);
    assert!(
        (under2 - t_under).abs() < 2.0 * (t1 - t0) / f64::from(s.width()),
        "pinch keeps the time under the pointer: {t_under} → {under2}"
    );
    assert_eq!((h0, h1), (f0, f1));
    // Plain scroll down / up pans the other way round, span kept.
    r.wheel(p, egui::vec2(0.0, 150.0), Modifiers::NONE);
    let [c0, c1, ..] = r.range(id);
    assert!(((c1 - c0) - (b2 - a2)).abs() < 1e-9);
    assert!((c0 - a2).abs() > 1e-4, "panned");
    assert_eq!(r.sel(id), Selection::default(), "wheel sets no markers");
    let _ = std::fs::remove_dir_all(&d);
}

/// Shared markers with the WF window of the same document: a drag in the WF puts the strip's
/// V lines at the new samples; a drag in the strip moves the WF's marker lines.
#[test]
fn strip_and_wf_share_markers() {
    let d = tmp("wfshare");
    let mut r = Run::new();
    let (id, _) = open_burst(&mut r, &d, false);
    r.set_sel(id, Selection::default().with_time(7000, 9000));
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(6);
    let wf_id = wave_window_id(id);
    let doc_id = doc_window_id(id);
    assert_eq!(r.a.mdi.top(&r.a.ctx.clone()), Some(wf_id));
    // WF opened on the fragment 7000…9000 (± its margin): drag inside its canvas.
    let c =
        r.a.mdi
            .windows()
            .iter()
            .find(|w| w.id == wf_id)
            .unwrap()
            .content;
    let y = c.top() + 0.45 * c.height();
    r.drag(
        pos2(c.left() + 0.3 * c.width(), y),
        pos2(c.left() + 0.6 * c.width(), y),
    );
    let (s, e) = r.sel(id).time.expect("WF set the markers");
    assert!(
        (7000..9000).contains(&s) || (6000..10_000).contains(&s),
        "{s}"
    );
    assert!(e > s + 100, "{s}..{e}");
    // The sonogram (front) and its strip show them.
    r.raise(doc_id);
    r.set_span(id, 0.0, 2.0);
    r.settle(id);
    let sh = r.shot();
    let strip = r.strip(id);
    let xs = v_lines(&sh, V_LINE, strip);
    let x_of = |i: usize| strip.left() + (i as f64 / LEN as f64) as f32 * strip.width();
    assert_eq!(xs.len(), 2, "two V lines in the strip: {xs:?}");
    assert!(
        (xs[0] - x_of(s)).abs() < 1.0 && (xs[1] - x_of(e)).abs() < 1.0,
        "{xs:?}"
    );
    // A drag in the strip inside the WF's view: new pair; the WF's marker lines move to it.
    r.raise(wf_id);
    let sh = r.shot();
    let before: Vec<f32> = v_lines_any(&sh, WF_MARKER);
    let (w0, w1) = r.a.views[&id].wave.as_ref().unwrap().time_span().unwrap();
    let (n0, n1) = (
        ((w0 + 0.2 * (w1 - w0)) * SR) as usize,
        ((w0 + 0.45 * (w1 - w0)) * SR) as usize,
    );
    r.raise(doc_id);
    let y = strip.center().y;
    r.drag(pos2(x_of(n0), y), pos2(x_of(n1), y));
    let (s2, e2) = r.sel(id).time.unwrap();
    let tol = LEN / strip.width() as usize + 2;
    assert!(
        s2.abs_diff(n0) <= tol && e2.abs_diff(n1) <= tol,
        "{s2}..{e2} vs {n0}..{n1}"
    );
    r.raise(wf_id);
    let sh = r.shot();
    let after = v_lines_any(&sh, WF_MARKER);
    assert_eq!(after.len(), 2, "two WF marker lines: {after:?}");
    assert!(
        after != before,
        "the WF's markers follow: {before:?} → {after:?}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// x of every vertical segment of colour `col` (any height > 50 points).
fn v_lines_any(sh: &[Shape], col: Color32) -> Vec<f32> {
    let mut xs: Vec<f32> = sh
        .iter()
        .filter_map(|s| match s {
            Shape::LineSegment { points, stroke }
                if stroke.color == col
                    && (points[0].x - points[1].x).abs() < 0.01
                    && (points[0].y - points[1].y).abs() > 50.0 =>
            {
                Some(points[0].x)
            }
            _ => None,
        })
        .collect();
    xs.sort_by(f32::total_cmp);
    xs
}

// ============================================================ Remove DC offset button (U-1)

fn with_offset(x: &Samples, oi: f32, oq: f32) -> Samples {
    match x {
        Samples::Real(v) => v.iter().map(|a| a + oi).collect::<Vec<f32>>().into(),
        Samples::Complex(v) => v
            .iter()
            .map(|c| Complex32::new(c.re + oi, c.im + oq))
            .collect::<Vec<_>>()
            .into(),
    }
}

/// The button: disabled (Unavailable) with no document — the Remove DC command needs an
/// active sonogram — and on a real and an I/Q record it derives exactly
/// `sa_dsp::dc::remove_dc` of the record (what `sa op dc` writes, see
/// sa-cli/tests/u8t_dc_cli.rs); Undo removes the result, Redo brings it back, the parent
/// is untouched.
#[test]
fn dc_button_real_and_iq_equals_lib_and_undo() {
    let mut r = Run::new();
    r.frames(3);
    let env = r.a.cmd_env();
    assert!(
        env.check(Command::RemoveDc).is_err(),
        "no document: Remove DC offset unavailable"
    );
    let d = tmp("dc");
    for complex in [false, true] {
        let x = with_offset(&burst(complex), -0.031, 0.017);
        let p = write(&d, if complex { "dciq.wav" } else { "dcre.wav" }, &x);
        let id = r.open_src(
            &p,
            LoadSource::Wav(if complex {
                ChannelSelection::IQ
            } else {
                ChannelSelection::LEFT
            }),
        );
        r.frames(4);
        assert!(
            r.a.cmd_env().check(Command::RemoveDc).is_ok(),
            "enabled now"
        );
        let parent = r.a.graph.get(id).unwrap().signal.samples.clone();
        let want = sa_dsp::dc::remove_dc(&parent, &sa_dsp::no_progress).unwrap();
        let n = r.a.graph.len();
        let b = r.sono(id).last_dc_button();
        assert!(b.is_positive(), "button drawn");
        r.click(b.center());
        r.pump("dc", |a| a.graph.len() == n + 1);
        r.frames(2);
        assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
        let res = *r.a.graph.ids().last().unwrap();
        let node = r.a.graph.get(res).unwrap();
        assert_eq!(node.parent, Some(id));
        assert_eq!(node.op.name, "remove_dc");
        assert_eq!(
            node.signal.info.kind,
            r.a.graph.get(id).unwrap().signal.info.kind
        );
        assert_eq!(node.signal.samples, want.0, "bit-identical to remove_dc");
        assert_eq!(r.a.views[&res].sono.dc, Some(want.1));
        println!(
            "DC button ({}): removed {:?}",
            if complex { "I/Q" } else { "real" },
            want.1
        );
        // Undo / Redo.
        r.undo();
        r.pump("undo", |a| !a.history.busy());
        assert!(!r.a.graph.contains(res), "Undo removes the result");
        assert_eq!(r.a.graph.get(id).unwrap().signal.samples, parent);
        assert!(r.a.redo());
        r.pump("redo", |a| a.graph.contains(res) && !a.history.busy());
        assert_eq!(r.a.graph.get(res).unwrap().signal.samples, want.0);
        r.frames(3);
    }
    let _ = std::fs::remove_dir_all(&d);
}
