//! Tester: GitHub #44 (P-30, P-36 "Vertical scale") on the drawn PhasePlane window. The
//! upper graph's trace sits on the noise floor and the right bar (`pp_sp_scale`) is a gain
//! that stretches it upwards: driven through the real window (arrows, thumb drag, track
//! page), on an 8-PSK 2400 Bd record at Es/N0 10 dB (AM and X^8), after a frequency zoom
//! (U-10), on the corrector's spectrum after Auto, the Angles histogram (unchanged) and the
//! click-to-snap of P-38 / P-39 at extreme gains.

use super::*;
use eframe::egui::{Event, Modifiers, PointerButton, RawInput, Shape, epaint::ColorMode};

const SR: f64 = 8000.0;

/// 8-PSK RRC 0.35, 2400 Bd, carrier 1800 Hz, 8 kHz, real, Es/N0 = `esn0` dB.
fn psk8(len: usize, esn0: f64, seed: u64) -> sa_core::Signal {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Psk8,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 2400.0,
        len,
        amp: 0.3,
        complex: false,
        seed,
    };
    // add_awgn's SNR is over 0…Fs/2: Es/N0 − 10·log10(Fs / (2·Br)).
    let snr = esn0 - 10.0 * (SR / (2.0 * 2400.0)).log10();
    sa_core::Signal::new(
        sa_gen::add_awgn(&sa_gen::shaped(&p), snr, seed + 100),
        SR,
        "t",
    )
}

/// BPSK RRC 0.35, 1200 Bd at 1800 Hz with a two-path channel (as isd_e_tests), 25 dB.
fn bpsk(len: usize) -> sa_core::Signal {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Bpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1200.0,
        len,
        amp: 0.3,
        complex: false,
        seed: 41,
    };
    let extra = sa_gen::ShapedExtra {
        channel: vec![(0.0, (1.0, 0.0)), (1.0, (0.35, 0.2))],
        ..Default::default()
    };
    sa_core::Signal::new(
        sa_gen::add_awgn(&sa_gen::shaped_with(&p, &extra), 25.0, 42),
        SR,
        "t",
    )
}

fn win(carrier: f64, br: f64, n_ary: u32) -> PhasePlaneWin {
    let mut sh = Shared::default();
    sh.set_br(br);
    sh.set_sc(carrier);
    let mut w = PhasePlaneWin::new(
        3,
        DocId(1),
        "t".into(),
        Selection::default(),
        &SignalParams::default(),
        &sh,
        0.0,
    );
    (w.params.carrier, w.params.br, w.params.n_ary) = (carrier, br, n_ary);
    w.sample_rate = SR;
    w
}

fn flatten(s: &Shape, out: &mut Vec<Shape>) {
    match s {
        Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
        s => out.push(s.clone()),
    }
}

/// A headless context that keeps the drawn shapes; the window's jobs run at once.
struct Drv {
    ctx: egui::Context,
    time: f64,
    /// Run the demodulator on `Demod` (needed by the Angles histogram only).
    demod: bool,
}

impl Drv {
    fn new() -> Self {
        Self {
            ctx: egui::Context::default(),
            time: 0.0,
            demod: false,
        }
    }

    fn frame(
        &mut self,
        w: &mut PhasePlaneWin,
        s: &sa_core::Signal,
        events: Vec<Event>,
    ) -> (Vec<PpAction>, Vec<Shape>) {
        self.time += 0.05;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1000.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut acts = Vec::new();
        let out = self.ctx.run_ui(input, |ui| {
            acts.extend(w.ui(ui, &SignalParams::default(), &[]));
        });
        let mut sh = Vec::new();
        for c in &out.shapes {
            flatten(&c.shape, &mut sh);
        }
        out.drop_without_applying_deltas();
        for a in &acts {
            match a {
                PpAction::Preview(p) => {
                    match sa_analysis::isd_view::compute(s, &w.sel, p, &sa_dsp::no_progress) {
                        Ok(v) => w.set_preview(v),
                        Err(e) => w.preview_failed(Some(e.to_string())),
                    }
                }
                PpAction::Demod if self.demod => {
                    w.demod_seg = w.segment;
                    let r =
                        phaseplane::demodulate(s, &w.demod_sel(), &w.params, &sa_dsp::no_progress)
                            .unwrap();
                    w.set_result(r);
                }
                PpAction::Demod => w.computing = false,
                PpAction::Spectrum => w.sp_computing = false,
                _ => {}
            }
        }
        (acts, sh)
    }

    /// Frames until nothing more is asked for; the last frame's shapes.
    fn settle(&mut self, w: &mut PhasePlaneWin, s: &sa_core::Signal) -> Vec<Shape> {
        let mut last = Vec::new();
        for _ in 0..4 {
            last = self.frame(w, s, Vec::new()).1;
        }
        last
    }

    /// A click at `pos` (move, press, release) then a few idle frames; all actions.
    fn click(&mut self, w: &mut PhasePlaneWin, s: &sa_core::Signal, pos: Pos2) -> Vec<PpAction> {
        let b = |pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let mut acts = Vec::new();
        for ev in [
            vec![Event::PointerMoved(pos)],
            vec![b(true)],
            vec![b(false)],
        ] {
            acts.extend(self.frame(w, s, ev).0);
        }
        // Past the double-click time.
        self.time += 1.0;
        for _ in 0..2 {
            acts.extend(self.frame(w, s, Vec::new()).0);
        }
        acts
    }

    /// A drag from `p0` to `p1` in `steps` moves; all actions.
    fn drag(
        &mut self,
        w: &mut PhasePlaneWin,
        s: &sa_core::Signal,
        p0: Pos2,
        p1: Pos2,
        steps: usize,
    ) -> Vec<PpAction> {
        let b = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let mut acts = Vec::new();
        acts.extend(self.frame(w, s, vec![Event::PointerMoved(p0)]).0);
        acts.extend(self.frame(w, s, vec![b(p0, true)]).0);
        for k in 1..=steps {
            let p = p0 + (p1 - p0) * (k as f32 / steps as f32);
            acts.extend(self.frame(w, s, vec![Event::PointerMoved(p)]).0);
        }
        acts.extend(self.frame(w, s, vec![b(p1, false)]).0);
        self.time += 1.0;
        acts.extend(
            self.frame(w, s, vec![Event::PointerMoved(Pos2::new(1590.0, 990.0))])
                .0,
        );
        acts
    }
}

/// The yellow trace of the upper graph (the longest yellow open path inside `rect`).
fn trace(sh: &[Shape], rect: Rect) -> Vec<Pos2> {
    sh.iter()
        .filter_map(|s| match s {
            Shape::Path(p)
                if !p.closed
                    && p.points.len() > 1
                    && matches!(p.stroke.color, ColorMode::Solid(c) if c == YELLOW)
                    && p.points.iter().all(|q| rect.expand(1.0).contains(*q)) =>
            {
                Some(p.points.clone())
            }
            _ => None,
        })
        .max_by_key(|v| v.len())
        .unwrap_or_default()
}

/// The yellow line segments inside `rect` (the Angles histogram's bars).
fn yellow_segments(sh: &[Shape], rect: Rect) -> Vec<[Pos2; 2]> {
    sh.iter()
        .filter_map(|s| match s {
            Shape::LineSegment { points, stroke }
                if stroke.color == YELLOW
                    && points.iter().all(|q| rect.expand(1.0).contains(*q)) =>
            {
                Some(*points)
            }
            _ => None,
        })
        .collect()
}

/// The baseline (the floor's y) and the usable height of a plot rect.
fn base_h(r: Rect) -> (f32, f32) {
    let base = r.bottom() - GraphScale::BOTTOM_PX;
    (base, base - r.top() - GraphScale::TOP_PX)
}

/// Height fraction of screen y (0 at the baseline, 1 at the top margin).
fn yfrac(r: Rect, y: f32) -> f32 {
    let (base, h) = base_h(r);
    (base - y) / h
}

fn peak_y(t: &[Pos2]) -> f32 {
    t.iter().map(|q| q.y).fold(f32::INFINITY, f32::min)
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

/// The `pp_sp_scale` bar beside the graph: (up arrow centre, down arrow centre, track).
fn gain_bar(r: Rect) -> (Pos2, Pos2, Rect) {
    let x = r.right() + ui_kit::BAR / 2.0;
    let a = ui_kit::BAR.min(r.height() / 3.0);
    (
        Pos2::new(x, r.top() + a / 2.0),
        Pos2::new(x, r.bottom() - a / 2.0),
        Rect::from_min_max(
            Pos2::new(r.right(), r.top() + a),
            Pos2::new(r.right() + ui_kit::BAR, r.bottom() - a),
        ),
    )
}

/// Height fraction of the strongest finite bin of `db` under its own [`GraphScale`] at
/// `pos`: 0.85 when it stands ≥ `MIN_SPAN_DB` above the median floor, proportionally lower
/// for a weaker line (#44 stage 2).
fn max_frac(db: &[f32], pos: f64) -> f32 {
    let mx = db
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    GraphScale::new(db, pos).frac(mx)
}

fn no_preview(acts: &[PpAction]) -> bool {
    !acts.iter().any(|a| matches!(a, PpAction::Preview(_)))
}

/// dB of the strongest bin within `±tol` Hz of display frequency `f` of the live graph.
fn live_db_near(w: &PhasePlaneWin, f: f64, tol: f64) -> f32 {
    let v = w.preview.as_ref().unwrap();
    let off = v.axis_offset();
    let s = &v.spec;
    (0..s.db.len())
        .filter(|&k| (s.freq(k) + off - f).abs() <= tol)
        .map(|k| s.db[k])
        .fold(f32::NEG_INFINITY, f32::max)
}

// --------------------------------------------------------------------------------------

/// The real window: arrows, thumb drag and track page on `pp_sp_scale`. Thumb up lowers
/// `sp_scale` and raises every point of the trace about the fixed baseline by the gain
/// `4^(Δpos/0.45)` (the floor's y stays); at the top the peak is clipped at the top margin;
/// at the bottom the peak is at its default height / 4. The gain never asks for a new live
/// graph. AM on the Es/N0 10 dB record; X^8 at 20 dB (at 10 dB its line is ≈ 4 dB over the
/// median floor and stays low by design: #44 stage 2, the 20 dB minimum span).
#[test]
fn gain_bar_drives_the_drawn_trace_about_a_fixed_floor() {
    for am in [true, false] {
        let s = psk8(40_000, if am { 10.0 } else { 20.0 }, 7);
        let mut w = win(1800.0, 2400.0, 8);
        (w.isd.params.am, w.isd.params.xn, w.isd.params.degree) = (am, !am, 8);
        let mut d = Drv::new();
        let sh = d.settle(&mut w, &s);
        assert!(w.preview.is_some(), "am {am}: no live graph");
        let r = w.graph_rect;
        let (base, h) = base_h(r);
        let t0 = trace(&sh, r);
        assert!(t0.len() > 100, "am {am}: trace of {} points", t0.len());
        assert!((w.sp_scale - SP_SCALE_DEFAULT).abs() < 1e-12);
        // Default: peak at the scale's height of the view's maximum (85 % for a strong line).
        let f0 = yfrac(r, peak_y(&t0));
        let pk = max_frac(&w.preview.as_ref().unwrap().spec.db, SP_SCALE_DEFAULT);
        assert!(
            (f0 - pk).abs() < 0.01,
            "am {am}: default peak at {f0}, scale says {pk}"
        );
        // Strong enough that ×4 clips it at the top (checked below).
        assert!(pk > 0.3, "am {am}: default peak at {pk}");

        // Three clicks on the up arrow: −0.03, gain 4^(0.03/0.45).
        let (up, down, track) = gain_bar(r);
        let mut acts = Vec::new();
        for _ in 0..3 {
            acts.extend(d.click(&mut w, &s, up));
        }
        assert!(
            no_preview(&acts),
            "am {am}: the gain asked for a graph: {acts:?}"
        );
        assert!(
            (w.sp_scale - (SP_SCALE_DEFAULT - 0.03)).abs() < 1e-9,
            "am {am}: sp_scale {}",
            w.sp_scale
        );
        let t1 = trace(&d.frame(&mut w, &s, Vec::new()).1, r);
        assert_eq!(t0.len(), t1.len(), "am {am}");
        let g = 4f32.powf(0.03 / 0.45);
        let mut worst = 0f32;
        for (a, b) in t0.iter().zip(&t1) {
            assert!((a.x - b.x).abs() < 1e-3);
            let want = (base - g * (base - a.y)).max(r.top() + GraphScale::TOP_PX);
            worst = worst.max((b.y - want).abs());
        }
        assert!(
            worst < 0.05,
            "am {am}: trace off the gain map by {worst} px"
        );
        assert!(
            peak_y(&t1) < peak_y(&t0) - 0.05 * h,
            "am {am}: peak did not rise"
        );
        eprintln!(
            "am {am}: peak {:.3} -> {:.3} of the height after 3 up clicks",
            f0,
            yfrac(r, peak_y(&t1))
        );

        // Drag the thumb from its place to the very top: sp_scale 0, the peak clipped.
        let u = w.sp_scale / SP_SCALE_MAX;
        let grab = Pos2::new(
            track.center().x,
            track.top() + (u as f32) * track.height() * 0.9 + 0.05 * track.height(),
        );
        let acts = d.drag(&mut w, &s, grab, Pos2::new(grab.x, r.top() - 200.0), 8);
        assert!(no_preview(&acts), "am {am}: {acts:?}");
        assert!(
            w.sp_scale.abs() < 1e-9,
            "am {am}: after drag up {}",
            w.sp_scale
        );
        let t2 = trace(&d.frame(&mut w, &s, Vec::new()).1, r);
        assert!(
            (peak_y(&t2) - (r.top() + GraphScale::TOP_PX)).abs() < 0.01,
            "am {am}: clipped peak at {} (top {})",
            peak_y(&t2),
            r.top()
        );
        assert!(
            t2.iter()
                .all(|q| q.y >= r.top() + GraphScale::TOP_PX - 0.01 && q.y <= base + 0.01)
        );
        // The up arrow at the top does nothing more.
        let _ = d.click(&mut w, &s, up);
        assert!(w.sp_scale.abs() < 1e-9);

        // A click on the track under the thumb pages down (−gain); the down arrow steps.
        let _ = d.click(
            &mut w,
            &s,
            Pos2::new(track.center().x, track.bottom() - 3.0),
        );
        assert!((w.sp_scale - 0.1).abs() < 1e-9, "page: {}", w.sp_scale);
        let _ = d.click(&mut w, &s, down);
        assert!(
            (w.sp_scale - 0.11).abs() < 1e-9,
            "down arrow: {}",
            w.sp_scale
        );

        // Drag the thumb to the bottom: smallest gain, the peak at its default height / 4.
        let u = w.sp_scale / SP_SCALE_MAX;
        let grab = Pos2::new(
            track.center().x,
            track.top() + (u as f32) * track.height() * 0.9 + 0.05 * track.height(),
        );
        let _ = d.drag(&mut w, &s, grab, Pos2::new(grab.x, r.bottom() + 200.0), 8);
        assert!(
            (w.sp_scale - SP_SCALE_MAX).abs() < 1e-9,
            "am {am}: {}",
            w.sp_scale
        );
        let t3 = trace(&d.frame(&mut w, &s, Vec::new()).1, r);
        let f3 = yfrac(r, peak_y(&t3));
        assert!(
            (f3 - pk / 4.0).abs() < 0.01,
            "am {am}: smallest-gain peak {f3}"
        );
        // The floor's y is the same at every gain: the lowest point never goes below it.
        for t in [&t0, &t1, &t2, &t3] {
            let low = t.iter().map(|q| q.y).fold(f32::NEG_INFINITY, f32::max);
            assert!(
                low <= base + 0.01,
                "am {am}: a point under the floor ({low} > {base})"
            );
        }
    }
}

/// The live graph of the 8-PSK record (2400 Bd, 1800 Hz, Es/N0 `esn0` dB) in AM or X^8 at
/// the default gain: the window, its spectrum and the full-view scale.
fn psk8_live(am: bool, seed: u64, esn0: f64) -> (PhasePlaneWin, Vec<Shape>, GraphScale) {
    let s = psk8(40_000, esn0, seed);
    let mut w = win(1800.0, 2400.0, 8);
    (w.isd.params.am, w.isd.params.xn, w.isd.params.degree) = (am, !am, 8);
    let mut d = Drv::new();
    let sh = d.settle(&mut w, &s);
    // Full view: every bin is visible.
    let scale = GraphScale::new(&w.preview.as_ref().unwrap().spec.db, w.sp_scale);
    (w, sh, scale)
}

/// Median dB of the live graph's bins within (`inside`) or outside `±half` Hz of `centre`.
fn live_median(w: &PhasePlaneWin, centre: f64, half: f64, inside: bool) -> f32 {
    let v = w.preview.as_ref().unwrap();
    let off = v.axis_offset();
    median(
        (0..v.spec.db.len())
            .filter(|&k| ((off + v.spec.freq(k) - centre).abs() < half) == inside)
            .map(|k| v.spec.db[k])
            .filter(|x| x.is_finite())
            .collect(),
    )
}

/// 8-PSK 2400 Bd at 1800 Hz, 8 kHz, default gain: AM (Es/N0 10 dB) shows the Br line
/// above half height (it is the view's maximum) and the empty part of the envelope
/// spectrum above (1 + α)·Br ≈ 3.2 kHz on the floor; X^8 at 20 dB shows N·fc and N·fc ± Br
/// above half height. At 10 dB the X^8 line stands only ≈ 4 dB over the median floor and
/// is not stretched (#44 stage 2: under half height, see the test below).
#[test]
fn psk8_lines_above_half_height_at_the_default_gain() {
    let br = 2400.0;
    for am in [true, false] {
        let (w, _, scale) = psk8_live(am, 11, if am { 10.0 } else { 20.0 });
        let df = w.preview.as_ref().unwrap().spec.df;
        let lines: Vec<(&str, f64)> = if am {
            vec![("Br", br)]
        } else {
            let c = 8.0 * 1800.0;
            vec![("N·fc", c), ("N·fc−Br", c - br), ("N·fc+Br", c + br)]
        };
        for (name, f) in &lines {
            let db = live_db_near(&w, *f, 2.0 * df);
            let fr = scale.frac(db);
            eprintln!("am {am}: {name} at {f} Hz: {db:.1} dB, {fr:.3} of the height");
            assert!(fr > 0.5, "am {am}: {name} at {fr:.3} of the height");
        }
        // The first line is the view's maximum.
        let pk = max_frac(&w.preview.as_ref().unwrap().spec.db, w.sp_scale);
        assert!((scale.frac(live_db_near(&w, lines[0].1, 2.0 * df)) - pk).abs() < 1e-3);
        // Absolute bounds (#44 stage 2): AM Br at 10 dB in 0.5…0.7, X^8 at 20 dB in 0.6…0.85.
        let (lo, hi) = if am { (0.5, 0.7) } else { (0.6, 0.85) };
        for (name, f) in &lines {
            let fr = scale.frac(live_db_near(&w, *f, 2.0 * df));
            assert!(
                (lo..=hi + 1e-4).contains(&fr),
                "am {am}: {name} at {fr:.3}, want {lo}…{hi}"
            );
        }
        if am {
            // Above 3.3 kHz: noise only, on the floor.
            let out = live_median(&w, 1650.0, 1650.0, false);
            let fr = scale.frac(out);
            eprintln!("am: median above 3.3 kHz {out:.1} dB, {fr:.3} of the height");
            assert!(fr < 0.05, "am: empty band at {fr:.3}");
        }
    }
}

/// The task's acceptance check for #44: on the same record at the default gain the noise
/// (median of the bins, and of the drawn trace) sits in the bottom ~15 % (≤ 20 % here).
/// AM: the "noise" is the in-band envelope continuum 0…3.2 kHz; X^8: every bin off the
/// lines.
#[test]
fn psk8_noise_sits_low_at_the_default_gain() {
    let mut bad = Vec::new();
    for am in [true, false] {
        let (w, sh, scale) = psk8_live(am, 11, 10.0);
        let r = w.graph_rect;
        let noise = if am {
            live_median(&w, 1600.0, 1600.0, true)
        } else {
            live_median(&w, 0.0, f64::INFINITY, true)
        };
        let nf = scale.frac(noise);
        let tn = median(trace(&sh, r).iter().map(|q| yfrac(r, q.y)).collect());
        eprintln!(
            "am {am}: floor {:.1} dB, span {:.1} dB; noise median {noise:.1} dB at {nf:.3} \
             (bins), drawn trace median {tn:.3} (max-pooled)",
            scale.floor, scale.span
        );
        if nf > 0.2 {
            bad.push(format!("am {am}: noise median at {nf:.3} of the height"));
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// #44 stage 2: a weak X^8 line (Es/N0 10 dB: ≈ 4 dB over the median floor) is drawn in
/// proportion to the 20 dB minimum span, not stretched to 85 %: under half height, but
/// above the noise median.
#[test]
fn psk8_weak_xn_line_is_not_stretched() {
    let (w, _, scale) = psk8_live(false, 11, 10.0);
    let df = w.preview.as_ref().unwrap().spec.df;
    let db = live_db_near(&w, 8.0 * 1800.0, 2.0 * df);
    let fr = scale.frac(db);
    let nf = scale.frac(live_median(&w, 0.0, f64::INFINITY, true));
    eprintln!("x^8 10 dB: line {db:.1} dB at {fr:.3}, noise median at {nf:.3}");
    assert!(fr < 0.5 && fr > nf, "line at {fr:.3}, noise at {nf:.3}");
    assert!((fr - (db - scale.floor) / GraphScale::MIN_SPAN_DB * 0.85).abs() < 1e-3);
}

/// U-10: a pinch over the X^8 graph (around N·fc, Es/N0 20 dB) and a pinch over the AM
/// graph (around Br, 10 dB) recompute the scale from the visible bins: the drawn peak is
/// again at the visible scale's height of the maximum, the lines in view stay above half
/// height, nothing is drawn above the plot, and the floor is the visible range's (not the
/// full view's).
#[test]
fn scale_recomputed_after_a_frequency_zoom() {
    let br = 2400.0;
    for am in [true, false] {
        let s = psk8(40_000, if am { 10.0 } else { 20.0 }, 13);
        let mut w = win(1800.0, br, 8);
        (w.isd.params.am, w.isd.params.xn, w.isd.params.degree) = (am, !am, 8);
        let mut d = Drv::new();
        let _ = d.settle(&mut w, &s);
        let r = w.graph_rect;
        let v = w.preview.clone().unwrap();
        let full = GraphScale::new(&v.spec.db, w.sp_scale);
        let off = v.axis_offset();
        let (s0, s1) = (
            off + v.spec.f0,
            off + v.spec.f0 + v.spec.df * v.spec.db.len() as f64,
        );
        // Pinch around the line of interest.
        let target = if am { br } else { 8.0 * 1800.0 };
        let x = if am {
            r.left() + ((target - s0) / (s1 - s0)) as f32 * r.width()
        } else {
            r.center().x
        };
        let acts = d
            .frame(
                &mut w,
                &s,
                vec![
                    Event::PointerMoved(Pos2::new(x, r.center().y)),
                    Event::Zoom(1.4),
                ],
            )
            .0;
        assert!(no_preview(&acts), "am {am}: zoom asked for a graph");
        let sh = d
            .frame(
                &mut w,
                &s,
                vec![Event::PointerMoved(Pos2::new(1590.0, 990.0))],
            )
            .1;
        let slot = Upper::Live.slot(!am);
        let (va, vb) = w.fviews[slot].expect("zoomed");
        let shift = if am { 0.0 } else { 8.0 * 1800.0 };
        let (fa, fb) = (va + shift, vb + shift);
        assert!(fb - fa < 0.8 * (s1 - s0), "am {am}: view {fa}..{fb}");
        assert!(
            (fa..=fb).contains(&target),
            "am {am}: {target} out of {fa}..{fb}"
        );
        let t = trace(&sh, r);
        let fp = yfrac(r, peak_y(&t));
        assert!(t.iter().all(|q| q.y >= r.top() + GraphScale::TOP_PX - 0.01));
        // The scale of the visible bins (as the window slices them).
        let n = v.spec.db.len();
        let k0 = (((fa - s0) / v.spec.df).floor().max(0.0) as usize).min(n - 1);
        let k1 = (((fb - s0) / v.spec.df).ceil().max(0.0) as usize).clamp(k0 + 1, n);
        let zs = GraphScale::new(&v.spec.db[k0..k1], w.sp_scale);
        eprintln!(
            "am {am}: full floor {:.1} span {:.1}; zoomed {fa:.0}..{fb:.0} Hz floor {:.1} span {:.1}",
            full.floor, full.span, zs.floor, zs.span
        );
        assert!(
            zs != full,
            "am {am}: the scale did not change with the view"
        );
        let zpk = max_frac(&v.spec.db[k0..k1], w.sp_scale);
        assert!(
            (fp - zpk).abs() < 0.015,
            "am {am}: zoomed peak at {fp}, scale says {zpk}"
        );
        let lines: Vec<f64> = if am {
            vec![br]
        } else {
            vec![target, target - br, target + br]
        };
        for f in lines.into_iter().filter(|f| (fa..=fb).contains(f)) {
            let fr = zs.frac(live_db_near(&w, f, 2.0 * v.spec.df));
            eprintln!("am {am}: zoomed line {f}: {fr:.3}");
            assert!(fr > 0.5, "am {am}: line {f} at {fr:.3} after zoom");
        }
        // ✕ (full view) brings the full-view scale back.
        let reset = Pos2::new(r.right() - 14.0, r.top() + 13.0);
        let _ = d.click(&mut w, &s, reset);
        assert!(
            w.fviews[slot].is_none(),
            "am {am}: ✕ did not reset {:?}",
            w.fviews
        );
        let t = trace(&d.frame(&mut w, &s, Vec::new()).1, r);
        assert!((yfrac(r, peak_y(&t)) - max_frac(&v.spec.db, w.sp_scale)).abs() < 0.01);
    }
}

/// The corrector's X^N spectrum after Auto uses the same scale: the drawn peak at 85 % (a
/// strong line) at the default gain, every drawn point on `GraphScale` of the visible
/// corrector bins, and the gain bar clips it at the top.
#[test]
fn corrector_spectrum_after_auto_uses_the_scale() {
    let s = bpsk(96_000);
    let mut w = win(1800.0, 1200.0, 2);
    (w.isd.params.am, w.isd.params.xn, w.isd.params.degree) = (false, true, 2);
    let mut d = Drv::new();
    let _ = d.settle(&mut w, &s);
    let p = w.isd_session_params().0;
    let (sig, sel) = (s.clone(), w.sel);
    let out = sa_jobs::spawn("isd", move |ctx| {
        crate::loader::run_isd(3, sig, sel, None, IsdTask::NewStep(p), ctx)
    })
    .join();
    match out {
        Some(sa_jobs::JobOutcome::Done(Ok(crate::loader::JobResult::Isd {
            session,
            view,
            ..
        }))) => {
            w.isd_done(*session, *view, false);
        }
        _ => panic!("the ISD job failed"),
    }
    assert_eq!(w.upper(), Upper::Corrector);
    let sh = d.frame(&mut w, &s, Vec::new()).1;
    let r = w.graph_rect;
    let t = trace(&sh, r);
    assert!(t.len() > 50, "corrector trace of {} points", t.len());
    let fp = yfrac(r, peak_y(&t));
    eprintln!("corrector: default peak at {fp:.3}");
    assert!((fp - 0.85).abs() < 0.01, "corrector peak at {fp}");
    // The default (full) view of the corrector's graph is its whole spectrum; the scale of
    // its finite bins maps the strongest bin to 85 %.
    let c = w.isd.view.spectrum.clone().unwrap();
    let sc = GraphScale::new(&c.0.db, w.sp_scale);
    let mx =
        c.0.db
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
    assert!((sc.frac(mx) - 0.85).abs() < 1e-4);
    // Thumb to the top: clipped.
    w.sp_scale = 0.0;
    let t = trace(&d.frame(&mut w, &s, Vec::new()).1, r);
    assert!((peak_y(&t) - (r.top() + GraphScale::TOP_PX)).abs() < 0.01);
    // Thumb to the bottom: ×¼.
    w.sp_scale = SP_SCALE_MAX;
    let t = trace(&d.frame(&mut w, &s, Vec::new()).1, r);
    let f = yfrac(r, peak_y(&t));
    assert!((f - 0.85 / 4.0).abs() < 0.01, "corrector smallest gain {f}");
}

/// The Angles histogram does not depend on the gain bar: identical bars at the top, middle
/// and bottom positions, the longest bar half the height minus 4 px (main's rule).
#[test]
fn angles_histogram_ignores_the_gain() {
    let s = bpsk(48_000);
    let mut w = win(1800.0, 1200.0, 2);
    w.display = Display::Angles;
    let mut d = Drv::new();
    d.demod = true;
    let _ = d.settle(&mut w, &s);
    assert!(w.result.is_some(), "no demodulation result");
    let r = w.graph_rect;
    let mut runs = Vec::new();
    for pos in [SP_SCALE_DEFAULT, 0.0, SP_SCALE_MAX] {
        w.sp_scale = pos;
        let sh = d.frame(&mut w, &s, Vec::new()).1;
        let mut bars = yellow_segments(&sh, r);
        bars.sort_by(|a, b| a[0].x.total_cmp(&b[0].x).then(a[1].y.total_cmp(&b[1].y)));
        assert!(!bars.is_empty(), "no bars at {pos}");
        assert!(trace(&sh, r).is_empty(), "a spectrum trace in Angles mode");
        runs.push(bars);
    }
    assert_eq!(runs[0], runs[1]);
    assert_eq!(runs[0], runs[2]);
    let longest = runs[0]
        .iter()
        .map(|b| (b[1].y - b[0].y).abs())
        .fold(0f32, f32::max);
    assert!(
        (longest - (r.height() / 2.0 - 4.0)).abs() < 0.01,
        "longest bar {longest}, half height {}",
        r.height() / 2.0
    );
}

/// P-38 / P-39 through the drawn window at the extreme gains (thumb at the top: the lines
/// clipped; at the bottom: flattened): a click near the Br line sets BR within one bin, a
/// click near the X^8 line sets Carrier within one bin / 8. AM on the Es/N0 10 dB record;
/// X^8 at 20 dB (at 10 dB the X^8 line stands only ≈ 6 dB above the floor of a 30-block
/// window and is not taken as a line, with or without this change).
#[test]
fn click_to_snap_still_sets_br_and_carrier() {
    let s = psk8(40_000, 10.0, 17);
    let s20 = psk8(40_000, 20.0, 17);
    for pos in [0.0, SP_SCALE_DEFAULT, SP_SCALE_MAX] {
        // AM: BR from 2350 to the line at 2400.
        let mut w = win(1800.0, 2350.0, 8);
        (w.isd.params.am, w.isd.params.xn, w.isd.params.degree) = (true, false, 8);
        w.sp_scale = pos;
        let mut d = Drv::new();
        let _ = d.settle(&mut w, &s);
        let r = w.graph_rect;
        let v = w.preview.clone().unwrap();
        let full = v.spec.df * v.spec.db.len() as f64;
        let x = r.left() + ((2405.0 - v.spec.f0) / full) as f32 * r.width();
        let acts = d.click(&mut w, &s, Pos2::new(x, r.center().y));
        assert!(acts.contains(&PpAction::Demod), "pos {pos}: {acts:?}");
        assert!(
            (w.params.br - 2400.0).abs() <= v.spec.df,
            "pos {pos}: BR {} (df {})",
            w.params.br,
            v.spec.df
        );
        assert_eq!(w.sp_scale, pos, "the click moved the gain");

        // X^8: Carrier from 1803 to the line at 8·1800.
        let mut w = win(1803.0, 2400.0, 8);
        (w.isd.params.am, w.isd.params.xn, w.isd.params.degree) = (false, true, 8);
        w.sp_scale = pos;
        let mut d = Drv::new();
        let _ = d.settle(&mut w, &s20);
        let r = w.graph_rect;
        let v = w.preview.clone().unwrap();
        let span = v.spec.df * v.spec.db.len() as f64;
        // The view is centred on 8·1803; the line at 8·1800 is 24 Hz left of the centre.
        let x = r.center().x + ((8.0 * 1800.0 - 8.0 * 1803.0) / span) as f32 * r.width();
        let acts = d.click(&mut w, &s20, Pos2::new(x, r.center().y));
        assert!(acts.contains(&PpAction::Demod), "pos {pos}: {acts:?}");
        assert!(
            (w.params.carrier - 1800.0).abs() <= v.spec.df / 8.0 + 1e-9,
            "pos {pos}: carrier {} (df/8 {})",
            w.params.carrier,
            v.spec.df / 8.0
        );
        // The re-computed graph has the line under the centre.
        let _ = d.settle(&mut w, &s20);
        let c = 8.0 * w.params.carrier;
        let v = w.preview.clone().unwrap();
        let off = v.axis_offset();
        let k = (0..v.spec.db.len())
            .max_by(|&a, &b| v.spec.db[a].total_cmp(&v.spec.db[b]))
            .unwrap();
        assert!(
            (v.spec.freq(k) + off - c).abs() <= v.spec.df + 1e-9,
            "pos {pos}: line at {} vs centre {c}",
            v.spec.freq(k) + off
        );
    }
}

/// "Spectrum of the signal" (Upper::Signal) keeps the 10th-percentile floor: on the 8-PSK
/// record (1800 Hz, 2400 Bd RRC 0.35, 8 kHz, Es/N0 10 dB) the hump's top (1300…2300 Hz)
/// is drawn above half height (the drawn, max-pooled trace; its bins' median above 0.4)
/// and the noise outside the RRC band 1800 ± 1620 Hz (under 150 Hz, above 3450 Hz) low.
/// With the median floor the hump, which fills ≈ 80 % of 0…4 kHz, would sit on the floor.
#[test]
fn signal_spectrum_hump_above_half_height() {
    let s = psk8(40_000, 10.0, 19);
    let mut w = win(1800.0, 2400.0, 8);
    w.mode = PpMode::Spectrum;
    let p = sa_dsp::spectrum::WelchParams {
        fft_size: s.info.len.next_power_of_two().clamp(1024, 1 << 16),
        zero_pad: 2,
        ..Default::default()
    };
    let spec = sa_analysis::measure::spectrum(&s, &w.sel, &p, &sa_dsp::no_progress).unwrap();
    w.spectrum = Some(Arc::new(spec));
    w.sp_dirty = false;
    let mut d = Drv::new();
    let sh = d.settle(&mut w, &s);
    assert_eq!(w.upper(), Upper::Signal);
    let r = w.graph_rect;
    let t = trace(&sh, r);
    assert!(t.len() > 100, "signal trace of {} points", t.len());
    let sp = w.spectrum.clone().unwrap();
    let scale = GraphScale::with_floor(&sp.db, w.sp_scale, GraphScale::FLOOR_Q_SIGNAL);
    let band = |a: f64, b: f64| {
        median(
            (0..sp.db.len())
                .filter(|&k| (a..b).contains(&sp.freq(k)))
                .map(|k| sp.db[k])
                .filter(|v| v.is_finite())
                .collect(),
        )
    };
    let hump = scale.frac(band(1300.0, 2300.0));
    let out = scale
        .frac(band(0.0, 400.0))
        .max(scale.frac(band(3400.0, 4000.0)));
    // The drawn trace agrees (x of 1800 Hz on the trace).
    let x = r.left() + ((1800.0 - sp.f0) / (sp.df * sp.db.len() as f64)) as f32 * r.width();
    let drawn = t
        .iter()
        .min_by(|a, b| (a.x - x).abs().total_cmp(&(b.x - x).abs()))
        .map(|q| yfrac(r, q.y))
        .unwrap();
    eprintln!(
        "signal: floor {:.1} dB span {:.1} dB; hump median {hump:.3}, out of band {out:.3}, \
         drawn hump median {drawn:.3}",
        scale.floor, scale.span
    );
    assert!(hump > 0.4, "hump bins at {hump:.3}");
    assert!(drawn > 0.5, "drawn hump at {drawn:.3}");
    assert!(out < 0.2, "out-of-band noise at {out:.3}");
}
