//! Tester's workflow / edge tests of O-40 (matrix channels × symbols: drag → First / Last,
//! symbol-axis zoom and pan, the texture window of long analyses) and O-41 ("From the start of
//! the selection": the same grid extended backwards, a fixed phase origin, indices following
//! their physical symbols), GitHub #35. One OFDM window drawn as the whole screen of a headless
//! egui context, on `sa gen` OFDM signals.

use super::*;
use egui::{Event, Modifiers, PointerButton};
use sa_analysis::ofdm::channels::FormationModel;
use sa_core::Samples;
use sa_dsp::fir::C64;
use std::time::{Duration, Instant};

// ------------------------------------------------------------------ harness

struct H {
    ctx: egui::Context,
    w: OfdmWin,
    time: f64,
}

impl H {
    fn new(s: Signal, sel: Selection) -> H {
        let w = OfdmWin::new(1, DocId(1), "o40t", s, sel);
        let mut h = H {
            ctx: egui::Context::default(),
            w,
            time: 0.0,
        };
        h.wait("prepare");
        h
    }

    fn wait(&mut self, what: &str) {
        let t0 = Instant::now();
        while !self.w.is_settled() {
            assert!(
                t0.elapsed() < Duration::from_secs(240),
                "{what}: the OFDM window did not settle (error {:?})",
                self.w.error
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1400.0, 900.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let w = &mut self.w;
        let out = self.ctx.run_ui(input, |ui| {
            let _ = w.ui(ui);
        });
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

    /// Press at `a`, move to `b` in steps, release there.
    fn drag(&mut self, a: Pos2, b: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(a)]);
        self.button(a, true);
        for i in 1..=6 {
            let p = a + (b - a) * (i as f32 / 6.0);
            self.frame(vec![Event::PointerMoved(p)]);
        }
        self.button(b, false);
        self.frames(2);
    }

    /// One wheel step at `p` with `mods` held and the smooth-scroll frames after it.
    fn wheel(&mut self, p: Pos2, delta: Vec2, mods: Modifiers) {
        self.frame(vec![Event::ModifiersChanged(mods)]);
        self.frame(vec![
            Event::PointerMoved(p),
            Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta,
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: mods,
            },
        ]);
        self.frames(30);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
    }

    fn pinch(&mut self, p: Pos2, f: f32, mods: Modifiers) {
        self.frame(vec![Event::ModifiersChanged(mods)]);
        self.frame(vec![Event::PointerMoved(p), Event::Zoom(f)]);
        self.frames(2);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
    }

    fn ch(&self) -> Arc<ChannelAnalysis> {
        self.w.ch.clone().expect("a channel result")
    }

    /// Screen point of the centre of symbol `k` in the matrix (its current symbol view), at
    /// height fraction `fy` from the top.
    fn sym_pos(&self, k: usize, fy: f32) -> Pos2 {
        let a = self.ch();
        let r = self.w.ch_rects.matrix;
        let v = self.w.sym_view.unwrap_or(sym_full(a.nsym));
        let x = r.left() + matrix_x_frac(k as f64 + 0.5, v) as f32 * r.width();
        Pos2::new(x, r.top() + fy * r.height())
    }

    /// Switch "From the start of the selection" as the check box does, and wait.
    fn toggle_from_sel(&mut self, on: bool) {
        self.w.ch_from_sel = on;
        self.w.start_channels();
        self.wait("toggle");
        self.frames(2);
    }

    /// Run the auto chain (Find CT → ADP → Channels) from search start `ct` (samples of the
    /// prepared signal) and show the Channels tab.
    fn auto_channels(&mut self, ct: Option<usize>) {
        if let Some(c) = ct {
            self.w.apply_kv("ct_start", &c.to_string());
        }
        self.w.set_auto(Auto::Channels);
        self.wait("auto chain");
        assert!(self.w.error.is_none(), "{:?}", self.w.error);
        self.w.tab = Tab::Channels;
        self.frames(3);
    }

    /// Channels with given parameters (no Find CT / ADP: long records stay quick).
    fn manual_channels(&mut self, p: ChannelParams) {
        self.w.chp = Some(p);
        self.w.start_channels();
        self.wait("manual channels");
        assert!(self.w.error.is_none(), "{:?}", self.w.error);
        self.w.tab = Tab::Channels;
        self.frames(3);
    }
}

fn real(s: &Samples) -> Vec<f32> {
    match s {
        Samples::Real(v) => v.to_vec(),
        Samples::Complex(_) => panic!("real expected"),
    }
}

/// Symbols by which the grid of `b` starts earlier than that of `a` (asserting the same grid).
fn shift(a: &ChannelAnalysis, b: &ChannelAnalysis) -> usize {
    let d = (a.symbol_starts[0] - b.symbol_starts[0]) / a.params.ls;
    assert!(
        (d - d.round()).abs() < 1e-6,
        "not the same grid: {} vs {}",
        a.symbol_starts[0],
        b.symbol_starts[0]
    );
    assert!(d.round() >= 0.0, "{d}");
    d.round() as usize
}

/// The values of `a` equal those of `b` `d` symbols later, on every common symbol and on
/// every bin both store; returns the worst relative error.
fn same_values(a: &ChannelAnalysis, b: &ChannelAnalysis, d: usize, tol: f32) -> f32 {
    let n = a.nsym.min(b.nsym.saturating_sub(d));
    assert!(n > 10, "common symbols {n}");
    let mut worst = 0.0f32;
    for &bin in &a.channel_bins {
        for k in 0..n {
            let (Some(va), Some(vb)) = (a.value(k, bin), b.value(k + d, bin)) else {
                continue;
            };
            let e = (va - vb).norm() / va.norm().max(1e-6);
            worst = worst.max(e);
            assert!(e <= tol, "bin {bin} symbol {k}: {va} vs {vb}");
        }
    }
    worst
}

/// `|mean unit phasor|` and its angle of channel `b` over the symbols `range` of `a`.
fn pilot_stat(a: &ChannelAnalysis, b: i64, range: std::ops::Range<usize>) -> (f64, f64) {
    let v: Vec<C64> = range
        .filter_map(|k| a.value(k, b))
        .map(|v| {
            let v = C64::new(f64::from(v.re), f64::from(v.im));
            v / v.norm().max(1e-12)
        })
        .collect();
    let m: C64 = v.iter().sum::<C64>() / v.len().max(1) as f64;
    (m.norm(), m.arg())
}

/// Sync to pilot on bin `b` as the button does.
fn sync_to_pilot(h: &mut H, b: i64) -> sa_analysis::ofdm::channels::PilotSync {
    let a = h.ch();
    let s = a.sync_to_pilot(b).expect("sync");
    let mut q = a.params;
    q.offset_hz = s.offset_hz;
    q.rotation = s.rotation;
    h.w.chp = Some(q);
    h.w.start_channels();
    h.wait("sync to pilot");
    h.frames(2);
    s
}

/// Auto (all pilots) as the button does.
fn auto_correct(h: &mut H) -> sa_analysis::ofdm::channels::PilotSync {
    let a = h.ch();
    let s = a.auto_correct().expect("auto");
    let mut q = a.params;
    q.offset_hz = s.offset_hz;
    q.ls = s.ls;
    q.rotation = s.rotation;
    h.w.chp = Some(q);
    h.w.start_channels();
    h.wait("auto");
    h.frames(2);
    s
}

/// The texture of the matrix holds every symbol the view touches, each in a column of its own
/// while the view spans at most [`MATRIX_COLS`] symbols (O-40); returns the symbols missed.
fn texture_misses(h: &H) -> Vec<usize> {
    let a = h.ch();
    let sv = h.w.sym_view.unwrap_or(sym_full(a.nsym));
    let ((_, _, k0, k1), t) = h.w.matrix_tex.as_ref().expect("matrix texture");
    let (k0, k1) = (*k0, *k1);
    let n = k1.saturating_sub(k0).max(1);
    let cols = n.min(MATRIX_COLS);
    assert_eq!(t.size(), [cols.max(1), a.nbins.max(1)], "texture size");
    let (s0, s1) = sym_window(sv, a.nsym);
    assert!(k0 <= s0 && k1 >= s1, "texture {k0}..{k1} vs view {sv:?}");
    let drawn: std::collections::HashSet<usize> = (0..cols)
        .map(|c| (k0 + c * n / cols).min(a.nsym - 1))
        .collect();
    (s0..s1).filter(|k| !drawn.contains(k)).collect()
}

/// A tiny LCG for reproducible sweeps.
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

// ------------------------------------------------------------------ signals

/// WinDRM-like with 3 pilots at 8000 Hz (fractional LS ≈ 213.35 samples), 3 Hz off, 25 dB;
/// the selection starts at sample 1000.
fn windrm_record(secs: f64) -> (Signal, Selection) {
    let mut p = sa_gen::OfdmParams::windrm(8000.0).with_duration(secs);
    p.offset_hz = 3.0;
    let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 25.0, 3);
    let n = x.len();
    (
        Signal::new(x, 8000.0, "windrm"),
        Selection::default().with_time(1000, n),
    )
}

/// test2 (LU 80 / LG 16 / LS 96 at 6400 Hz), useful parts at 16 + k·96, `secs` long.
fn test2_signal(secs: f64, offset: f64) -> Signal {
    let mut p = sa_gen::OfdmParams::test2().with_duration(secs);
    p.offset_hz = offset;
    Signal::new(sa_gen::ofdm(&p), 6400.0, "t2")
}

// ------------------------------------------------------------------ O-41 workflows

/// O-41 with Sync to pilot and Auto on a fractional-LS record with pilots and a virtual shift:
/// a sync fitted without the option holds with it (the pilot stands still on all symbols,
/// also on the symbols before the start of the search) and the other way round; values agree
/// on the common symbols after every step; the indices follow their symbols.
#[test]
fn sync_to_pilot_and_auto_hold_across_the_toggle() {
    let (s, sel) = windrm_record(10.0);
    let mut h = H::new(s, sel);
    // The true grid (the auto chain stalls on this record, see
    // `auto_chain_settles_on_windrm_at_8000`): useful parts at LG + k·LS (Fd samples) in the
    // document, the selection from 1000, the search from 3000.
    let g = sa_gen::OfdmParams::windrm(8000.0);
    let r = 8000.0 / g.fd;
    let ls = g.ls() as f64 * r;
    let mut c = ChannelParams::new(
        g.lu,
        (g.lg as f64 * r).round() as usize,
        ls,
        (g.lg as f64 * r - 1000.0).rem_euclid(ls) + 14.0 * ls,
    );
    c.lu_frac = Some(g.lu as f64 * r);
    c.offset_hz = 2.7;
    h.w.ct_start = 3000;
    h.manual_channels(c);
    let a = h.ch();
    assert!(!a.pilots.is_empty(), "pilots found");
    assert_eq!(a.first_symbol, 0, "from the search start");
    assert!(a.params.lu_frac.is_some(), "fractional LU at SR ≠ Fd");
    let pb = a.pilots[0].bin;
    // Sync without the option.
    let s1 = sync_to_pilot(&mut h, pb);
    eprintln!("sync off: {s1:?}");
    assert!((s1.offset_hz - 3.0).abs() < 0.05, "{s1:?}");
    let a = h.ch();
    let (c, ph) = pilot_stat(&a, pb, 0..a.nsym);
    assert!(c > 0.95 && ph.abs() < 0.15, "synced pilot {c} {ph}");
    h.w.cur_symbol = 10;
    h.w.const_first = Some(4);
    h.w.const_last = Some(60);
    let st10 = a.symbol_starts[10];
    // On: the pilot still stands still at the same phase, also on the added symbols.
    h.toggle_from_sel(true);
    let b = h.ch();
    let d = shift(&a, &b);
    assert!(d >= 8, "symbols added {d}");
    assert_eq!(b.first_symbol, -(d as i64));
    assert_eq!(b.params, a.params, "nothing re-estimated");
    let worst = same_values(&a, &b, d, 2e-3);
    eprintln!("sync → on: d {d}, worst relative difference {worst:.2e}");
    // Model-B constellations (2π·K·b per symbol removed by symbol index) and the relative
    // ones: the same points on the common symbols (forced model B on both results).
    let n = a.nsym.min(b.nsym - d);
    let (mut ab, mut bb) = ((*a).clone(), (*b).clone());
    ab.formation = FormationModel::B;
    bb.formation = FormationModel::B;
    let mut worst_c = 0.0f32;
    for &bin in a.channel_bins.iter().step_by(5) {
        for rel in [false, true] {
            let ca = ab.constellation(bin, rel, 1, 0, Some((1, n)));
            let cb = bb.constellation(bin, rel, 1, 0, Some((d + 1, d + n)));
            assert_eq!(ca.len(), cb.len());
            for (k, (u, v)) in ca.iter().zip(&cb).enumerate() {
                let e = (u * v.conj()).arg().abs();
                worst_c = worst_c.max(e);
                assert!(e < 2e-3, "bin {bin} rel {rel} symbol {k}: {u} vs {v}");
            }
        }
    }
    eprintln!("model-B constellations: worst phase difference {worst_c:.2e} rad");
    let (c, ph2) = pilot_stat(&b, pb, 0..b.nsym);
    assert!(
        c > 0.95 && (ph2 - ph).abs() < 0.05,
        "pilot {c} {ph2} vs {ph}"
    );
    let (c, ph3) = pilot_stat(&b, pb, 0..d);
    assert!(
        c > 0.9 && (ph3 - ph).abs() < 0.15,
        "lead-in pilot {c} {ph3}"
    );
    // (Fractional LS: the starts agree to an ulp.)
    assert!((b.symbol_starts[h.w.cur_symbol] - st10).abs() < 1e-6);
    assert_eq!(
        (h.w.const_first, h.w.const_last),
        (Some(4 + d), Some(60 + d))
    );
    // Sync again with the option on (from a slightly wrong shift), then off: still holds.
    let mut q = b.params;
    q.offset_hz += 0.4;
    h.w.chp = Some(q);
    h.w.start_channels();
    h.wait("detuned");
    let s2 = sync_to_pilot(&mut h, pb);
    eprintln!("sync on: {s2:?}");
    assert!((s2.offset_hz - 3.0).abs() < 0.05, "{s2:?}");
    let b2 = h.ch();
    let (c, phb) = pilot_stat(&b2, pb, 0..b2.nsym);
    assert!(
        c > 0.95 && phb.abs() < 0.15,
        "synced with the option {c} {phb}"
    );
    h.toggle_from_sel(false);
    let a2 = h.ch();
    assert_eq!(a2.first_symbol, 0);
    assert_eq!(shift(&a2, &b2), d);
    same_values(&a2, &b2, d, 2e-3);
    let (c, pha) = pilot_stat(&a2, pb, 0..a2.nsym);
    assert!(
        c > 0.95 && (pha - phb).abs() < 0.05,
        "off: {c} {pha} vs {phb}"
    );
    assert!(
        (a2.symbol_starts[h.w.cur_symbol] - st10).abs() < 1e-6,
        "back to symbol 10"
    );
    assert_eq!(h.w.cur_symbol, 10);
    // Auto with the option on (all pilots; may move LS too), then off.
    h.toggle_from_sel(true);
    let s3 = auto_correct(&mut h);
    eprintln!("auto on: {s3:?}");
    let b3 = h.ch();
    for p in &b3.pilots {
        let (c, _) = pilot_stat(&b3, p.bin, 0..b3.nsym);
        assert!(c > 0.9, "pilot {} after Auto: {c} ({s3:?})", p.bin);
    }
    let (_, ph_on) = pilot_stat(&b3, pb, 0..b3.nsym);
    h.toggle_from_sel(false);
    let a3 = h.ch();
    let d3 = shift(&a3, &b3);
    same_values(&a3, &b3, d3, 2e-3);
    let (c, ph_off) = pilot_stat(&a3, pb, 0..a3.nsym);
    eprintln!("Auto pilot phase on {ph_on:.4} off {ph_off:.4} (coherence {c:.4})");
    assert!(
        c > 0.9 && (ph_off - ph_on).abs() < 0.05,
        "Auto fitted with the option, read without: {c} {ph_off} vs {ph_on}"
    );
}

/// Toggling while the analysis runs: the running job is replaced, the last state wins, and
/// the indices shift exactly once (by the grid shift between the shown and the new result).
#[test]
fn toggle_during_a_running_analysis() {
    let s = test2_signal(10.0, 12.3);
    let mut h = H::new(s, Selection::default().with_time(1000, 64000));
    h.auto_channels(Some(2000));
    let a = h.ch();
    h.w.cur_symbol = 7;
    h.w.const_first = Some(5);
    h.w.const_last = Some(30);
    let st7 = a.symbol_starts[7];
    // On, and off again before the first job could finish: back to the same result.
    h.w.ch_from_sel = true;
    h.w.start_channels();
    h.w.ch_from_sel = false;
    h.w.start_channels();
    h.wait("on-off");
    h.frames(2);
    let b = h.ch();
    assert_eq!(b.symbol_starts, a.symbol_starts);
    assert_eq!(
        (h.w.cur_symbol, h.w.const_first, h.w.const_last),
        (7, Some(5), Some(30))
    );
    // On → off → on in a row: the from-selection result, indices shifted once.
    for on in [true, false, true] {
        h.w.ch_from_sel = on;
        h.w.start_channels();
        h.frame(Vec::new());
    }
    h.wait("on-off-on");
    h.frames(2);
    let c = h.ch();
    let d = shift(&a, &c);
    assert!(d > 0);
    assert_eq!(c.symbol_starts[h.w.cur_symbol], st7);
    assert_eq!(
        (h.w.const_first, h.w.const_last),
        (Some(5 + d), Some(30 + d))
    );
    // The UI check box path: the Channels tab keeps working while the job runs.
    h.w.ch_from_sel = false;
    h.w.start_channels();
    for _ in 0..5 {
        h.frame(Vec::new());
    }
    h.wait("off");
    h.frames(2);
    assert_eq!(h.ch().symbol_starts, a.symbol_starts);
    assert_eq!(h.w.cur_symbol, 7);
}

/// The search start at the selection start: the option changes nothing (same symbols, same
/// values, the same indices).
#[test]
fn search_start_at_the_selection_start_is_a_no_op() {
    let s = test2_signal(4.0, 5.0);
    let mut h = H::new(s, Selection::default());
    h.auto_channels(Some(0));
    let a = h.ch();
    assert_eq!(h.w.ct_start, 0);
    h.w.cur_symbol = 33;
    h.w.const_first = Some(3);
    h.w.sym_view = Some((20.0, 60.0));
    h.toggle_from_sel(true);
    let b = h.ch();
    assert_eq!(b.symbol_starts, a.symbol_starts);
    assert_eq!(b.first_symbol, 0);
    same_values(&a, &b, 0, 1e-6);
    assert_eq!(
        (h.w.cur_symbol, h.w.const_first, h.w.sym_view),
        (33, Some(3), Some((20.0, 60.0)))
    );
}

/// A record whose selection starts with 5 s of noise (more than the 200 symbols the channel
/// occupancy looks at) before the OFDM: with the option the channels found must not change
/// (nothing is estimated again) and the values on the common symbols agree.
#[test]
fn long_noise_lead_in_before_the_search_start() {
    lead_in(5 * 6400);
}

/// A lead-in of 1.5 s (100 symbols, fewer than the 200 of the occupancy): same channels.
#[test]
fn short_noise_lead_in_before_the_search_start() {
    lead_in(9600);
}

fn lead_in(lead: usize) {
    let mut x = vec![0.0f32; lead];
    x.extend(real(&sa_gen::ofdm(
        &sa_gen::OfdmParams::test2().with_duration(6.0),
    )));
    let x = sa_gen::add_awgn(&Samples::Real(x.into()), 25.0, 9);
    let n = x.len();
    let mut h = H::new(
        Signal::new(x, 6400.0, "lead"),
        Selection::default().with_time(0, n),
    );
    h.auto_channels(Some(lead + 200));
    let a = h.ch();
    assert!(a.channel_bins.len() >= 28, "{:?}", a.channel_bins);
    h.toggle_from_sel(true);
    assert!(h.w.error.is_none(), "{:?}", h.w.error);
    let b = h.ch();
    let d = shift(&a, &b);
    assert!(d >= lead / 96, "{d}");
    assert_eq!(
        b.channel_bins, a.channel_bins,
        "the channels found change with the option (occupancy measured on the lead-in)"
    );
    same_values(&a, &b, d, 2e-3);
}

/// The 2000-symbol cap counts from the new start (O-41), and the first analysed symbol is
/// the first whole one after the selection start.
#[test]
fn at_most_2000_symbols_from_the_new_start() {
    let s = test2_signal(40.0, 0.0);
    let sel_start = 5000;
    let mut h = H::new(s, Selection::default().with_time(sel_start, 40 * 6400));
    // Useful parts at document 16 + k·96: in the prepared signal at 16 + k·96 − 5000.
    let t = (16.0 - sel_start as f64).rem_euclid(96.0) + 96.0 * 30.0;
    h.w.ct_start = 96 * 30;
    h.manual_channels(ChannelParams::new(80, 16, 96.0, t));
    let a = h.ch();
    assert_eq!(a.nsym, 2000);
    assert_eq!(a.first_symbol, 0);
    h.toggle_from_sel(true);
    let b = h.ch();
    assert_eq!(b.nsym, 2000, "2000 counted from the new start");
    let u0 = b.symbol_starts[0];
    assert!(
        u0 - b.params.backoff >= 0.0 && u0 - b.params.backoff < 96.0,
        "{u0}"
    );
    assert_eq!(shift(&a, &b), 30);
    assert_eq!(b.first_symbol, -30);
    assert_eq!(
        b.symbol_starts[1999] + 30.0 * 96.0,
        a.symbol_starts[1999],
        "the end moves back by the symbols added"
    );
}

/// Sessions: a window restored from a session saved with the option analyses the same
/// symbols, so the stored current symbol and First / Last still point at them; the symbol
/// zoom is not stored.
#[test]
fn session_round_trip_keeps_the_symbols() {
    let s = test2_signal(10.0, 12.3);
    let sel = Selection::default().with_time(1000, 64000);
    let mut h = H::new(s.clone(), sel);
    h.auto_channels(Some(2000));
    h.toggle_from_sel(true);
    let a = h.ch();
    h.w.cur_symbol = 50;
    h.w.const_first = Some(12);
    h.w.const_last = Some(90);
    h.w.sym_view = Some((10.0, 100.0));
    let st = h.w.session_state();
    let json = serde_json::to_string(&st).unwrap();
    assert!(!json.contains("sym_view"), "the symbol zoom is not stored");
    let st: OfdmState = serde_json::from_str(&json).unwrap();
    let mut h2 = H::new(s, sel);
    h2.w.restore_session(&st);
    assert!(h2.w.ch_from_sel);
    h2.wait("restored prepare");
    h2.w.start_channels();
    h2.wait("restored channels");
    h2.w.tab = Tab::Channels;
    h2.frames(2);
    let b = h2.ch();
    assert_eq!(b.symbol_starts, a.symbol_starts);
    same_values(&a, &b, 0, 1e-6);
    assert_eq!(
        (h2.w.cur_symbol, h2.w.const_first, h2.w.const_last),
        (50, Some(12), Some(90))
    );
    assert_eq!(h2.w.sym_view, None);
}

// ------------------------------------------------------------------ O-40 with O-41

/// Zoom + drag after a re-analysis from the selection start: the zoom moved with its symbols,
/// a drag over the shown symbols sets First / Last in the new indices, a release past the
/// right edge gives the last shown symbol.
#[test]
fn zoom_and_drag_after_the_toggle() {
    let s = test2_signal(10.0, 0.0);
    let mut h = H::new(s, Selection::default().with_time(1000, 64000));
    h.auto_channels(Some(3000));
    let a = h.ch();
    h.w.sym_view = Some((100.0, 140.0));
    h.frames(2);
    let doc_x = |h: &H, k: usize| h.sym_pos(k, 0.5).x;
    let x117 = doc_x(&h, 117);
    let st117 = a.symbol_starts[117];
    h.toggle_from_sel(true);
    let b = h.ch();
    let d = shift(&a, &b);
    assert_eq!(h.w.sym_view, Some((100.0 + d as f64, 140.0 + d as f64)));
    // The same physical symbol at the same place.
    assert!((doc_x(&h, 117 + d) - x117).abs() < 0.5);
    assert_eq!(b.symbol_starts[117 + d], st117);
    // Drag over it.
    h.drag(h.sym_pos(105 + d, 0.4), h.sym_pos(120 + d, 0.6));
    assert_eq!(h.w.const_range(b.nsym), (105 + d, 120 + d));
    let r = h.w.ch_rects.matrix;
    h.drag(
        h.sym_pos(110 + d, 0.5),
        Pos2::new(r.right() + 40.0, r.center().y),
    );
    assert_eq!(h.w.const_range(b.nsym), (110 + d, 139 + d));
    // Released left of the plot: the first shown symbol.
    h.drag(
        h.sym_pos(125 + d, 0.5),
        Pos2::new(r.left() - 40.0, r.center().y),
    );
    assert_eq!(h.w.const_range(b.nsym), (100 + d, 125 + d));
    // Off again: the range moves back.
    h.toggle_from_sel(false);
    assert_eq!(h.w.const_range(h.ch().nsym), (100, 125));
    assert_eq!(h.w.sym_view, Some((100.0, 140.0)));
}

/// A press that moves less than 6 points sideways (egui's click distance) is a click even
/// when it moves far up or down (the symbol and the channel under the release); 6 points or
/// more is a drag (also inside one symbol: First = Last).
#[test]
fn click_and_drag_threshold() {
    let s = test2_signal(4.0, 0.0);
    let mut h = H::new(s, Selection::default());
    h.auto_channels(None);
    let a = h.ch();
    h.w.const_first = Some(2);
    h.w.const_last = Some(20);
    h.w.sym_view = Some((100.0, 108.0));
    h.frames(2);
    let p = h.sym_pos(103, 0.2);
    let bin_before = h.w.sel_bin;
    h.drag(p, p + Vec2::new(3.0, 120.0));
    assert_eq!(h.w.cur_symbol, 103, "a vertical press is a click");
    assert_eq!(h.w.const_range(a.nsym), (2, 20), "First / Last unchanged");
    assert_ne!(h.w.sel_bin, bin_before, "channel under the release");
    // 8 points sideways inside symbol 104 (≈ 100 points wide here): First = Last = 104.
    let p = h.sym_pos(104, 0.5);
    h.drag(p - Vec2::new(4.0, 0.0), p + Vec2::new(4.0, 0.0));
    assert_eq!(h.w.const_range(a.nsym), (104, 104));
    assert_eq!(h.w.cur_symbol, 103, "a drag leaves the current symbol");
    // A slow press (past egui's click time) that moves 3 points sideways: a click.
    let p = h.sym_pos(106, 0.5);
    slow_drag(&mut h, p, p + Vec2::new(3.0, 0.0), 1.5);
    assert_eq!(
        h.w.cur_symbol, 106,
        "a long press that hardly moved is a click"
    );
    assert_eq!(h.w.const_range(a.nsym), (104, 104));
    // A slow press that moves 5 points sideways (across the 105 | 106 boundary): still a
    // click (the same rule as a quick one).
    let r = h.w.ch_rects.matrix;
    let edge = r.left() + matrix_x_frac(106.0, h.w.sym_view.unwrap()) as f32 * r.width();
    let y = r.center().y;
    h.w.cur_symbol = 0;
    slow_drag(
        &mut h,
        Pos2::new(edge - 2.5, y),
        Pos2::new(edge + 2.5, y),
        1.5,
    );
    assert_eq!(h.w.cur_symbol, 106);
    assert_eq!(h.w.const_range(a.nsym), (104, 104));
    // 7 points sideways: a drag.
    slow_drag(
        &mut h,
        Pos2::new(edge - 3.5, y),
        Pos2::new(edge + 3.5, y),
        1.5,
    );
    assert_eq!(h.w.const_range(a.nsym), (105, 106));
    assert_eq!(h.w.cur_symbol, 106);
}

/// Press at `a`, hold `secs` while moving slowly to `b`, release there.
fn slow_drag(h: &mut H, a: Pos2, b: Pos2, secs: f64) {
    h.time += 1.0;
    h.frame(vec![Event::PointerMoved(a)]);
    h.button(a, true);
    let steps = (secs / 0.03).ceil() as usize;
    for i in 1..=steps {
        let p = a + (b - a) * (i as f32 / steps as f32);
        h.frame(vec![Event::PointerMoved(p)]);
    }
    h.button(b, false);
    h.frames(2);
}

/// O-40: a press that moves less than 6 points sideways (egui's click distance) is a click,
/// so a quick 5-point move selects the symbol; a quick 7-point move sets First / Last.
#[test]
fn quick_five_point_drag_sets_the_range() {
    let s = test2_signal(4.0, 0.0);
    let mut h = H::new(s, Selection::default());
    h.auto_channels(None);
    let a = h.ch();
    h.w.const_first = Some(2);
    h.w.const_last = Some(20);
    h.w.sym_view = Some((100.0, 108.0));
    h.frames(2);
    let r = h.w.ch_rects.matrix;
    let edge = r.left() + matrix_x_frac(104.0, (100.0, 108.0)) as f32 * r.width();
    let y = r.center().y;
    // 5 points: a click on symbol 104, the range unchanged.
    h.drag(Pos2::new(edge - 2.5, y), Pos2::new(edge + 2.5, y));
    assert_eq!(h.w.const_range(a.nsym), (2, 20));
    assert_eq!(h.w.cur_symbol, 104);
    // 7 points across the same boundary: First 103, Last 104.
    h.drag(Pos2::new(edge - 3.5, y), Pos2::new(edge + 3.5, y));
    assert_eq!(h.w.const_range(a.nsym), (103, 104));
}

/// A drag whose press predates a new result (Sync, the toggle) is dropped: no First / Last
/// from symbols of another analysis, no panic.
#[test]
fn drag_across_a_new_result_is_dropped() {
    let s = test2_signal(6.0, 0.0);
    let mut h = H::new(s, Selection::default().with_time(1000, 38000));
    h.auto_channels(Some(2000));
    let a = h.ch();
    h.w.const_first = Some(3);
    h.w.const_last = Some(9);
    let p0 = h.sym_pos(20, 0.5);
    let p1 = h.sym_pos(60, 0.5);
    h.time += 1.0;
    h.frame(vec![Event::PointerMoved(p0)]);
    h.button(p0, true);
    for i in 1..=3 {
        h.frame(vec![Event::PointerMoved(p0 + (p1 - p0) * (i as f32 / 6.0))]);
    }
    assert!(h.w.mx_drag.is_some(), "drag in progress");
    h.w.ch_from_sel = true;
    h.w.start_channels();
    h.wait("new result mid-drag");
    let d = shift(&a, &h.ch());
    for i in 4..=6 {
        h.frame(vec![Event::PointerMoved(p0 + (p1 - p0) * (i as f32 / 6.0))]);
    }
    h.button(p1, false);
    h.frames(2);
    assert_eq!(
        (h.w.const_first, h.w.const_last),
        (Some(3 + d), Some(9 + d)),
        "the interrupted drag must not set a range"
    );
}

// ------------------------------------------------------------------ O-40 zoom, pan, texture

/// Gestures: ⌥/Alt + wheel and ⌥/Alt + pinch zoom the symbols only; Shift + wheel and a
/// sideways swipe pan them only; a vertical scroll and pinch / ⌘/Ctrl + wheel keep driving
/// the channels (U-11) and leave the symbols.
#[test]
fn gestures_split_between_the_axes() {
    let s = test2_signal(6.0, 0.0);
    let mut h = H::new(s, Selection::default());
    h.auto_channels(None);
    let a = h.ch();
    let r = h.w.ch_rects.matrix;
    let at = r.center();
    // ⌥/Alt + pinch: symbols.
    h.pinch(at, 4.0, Modifiers::ALT);
    let v = h.w.sym_view.expect("⌥/Alt + pinch zooms the symbols");
    assert!((v.1 - v.0 - a.nsym as f64 / 4.0).abs() < 1.0, "{v:?}");
    assert_eq!(h.w.ch_view, None, "⌥/Alt + pinch leaves the channels");
    // Shift + wheel: pans the symbols.
    h.wheel(at, Vec2::new(0.0, 80.0), Modifiers::SHIFT);
    let v2 = h.w.sym_view.unwrap();
    assert!(
        (v2.1 - v2.0 - (v.1 - v.0)).abs() < 1e-6 && v2 != v,
        "Shift + wheel pans: {v:?} → {v2:?}"
    );
    assert_eq!(h.w.ch_view, None);
    // A sideways swipe: pans them too.
    h.wheel(at, Vec2::new(-60.0, 0.0), Modifiers::NONE);
    let v3 = h.w.sym_view.unwrap();
    assert!(
        v3 != v2 && (v3.1 - v3.0 - (v.1 - v.0)).abs() < 1e-6,
        "{v2:?} → {v3:?}"
    );
    assert_eq!(h.w.ch_view, None);
    // Plain pinch: the channels (with the spectrum), not the symbols.
    h.pinch(at, 3.0, Modifiers::NONE);
    let cv = h.w.ch_view.expect("pinch zooms the channels");
    assert_eq!(h.w.sym_view, Some(v3), "pinch leaves the symbols");
    // Vertical scroll: pans the channels.
    h.wheel(at, Vec2::new(0.0, 60.0), Modifiers::NONE);
    let cv2 = h.w.ch_view.unwrap();
    assert_ne!(cv2, cv, "vertical scroll pans the channels");
    assert_eq!(h.w.sym_view, Some(v3), "vertical scroll leaves the symbols");
    // ⌘/Ctrl + wheel: zooms the channels.
    h.wheel(at, Vec2::new(0.0, 60.0), Modifiers::COMMAND);
    let cv3 = h.w.ch_view.unwrap();
    assert!(cv3.1 - cv3.0 < cv2.1 - cv2.0 - 1e-6, "{cv2:?} → {cv3:?}");
    assert_eq!(h.w.sym_view, Some(v3));
    // ⌥/Alt + wheel out: back to all symbols, the channels kept.
    h.wheel(at, Vec2::new(0.0, -5000.0), Modifiers::ALT);
    assert_eq!(h.w.sym_view, None);
    assert_eq!(h.w.ch_view, Some(cv3));
}

/// Zoom: full reset is disabled while nothing is zoomed; zoomed (symbols or channels) it
/// shows all symbols and all channels.
#[test]
fn reset_button_enabled_only_when_zoomed() {
    let s = test2_signal(4.0, 0.0);
    let mut h = H::new(s, Selection::default());
    h.auto_channels(None);
    let reset = h.w.ch_rects.matrix_reset;
    assert!(reset.is_positive(), "{reset:?}");
    let cur = h.w.cur_symbol;
    let p = Pos2::new(reset.left() + 8.0, reset.center().y);
    h.click(p);
    assert_eq!((h.w.sym_view, h.w.ch_view), (None, None));
    assert_eq!(h.w.cur_symbol, cur);
    // Channels only zoomed: the reset is enabled and resets them.
    h.w.ch_view = Some((12.0, 20.0));
    h.frames(2);
    h.click(p);
    assert_eq!(h.w.ch_view, None, "reset of a channel-only zoom");
    // Both.
    h.w.ch_view = Some((12.0, 20.0));
    h.w.sym_view = Some((30.0, 50.0));
    h.frames(2);
    let title = h.w.ch_rects.matrix_reset;
    h.click(Pos2::new(title.left() + 8.0, title.center().y));
    assert_eq!((h.w.sym_view, h.w.ch_view), (None, None));
}

/// A failed analysis drops the symbol zoom; the next good one starts unzoomed.
#[test]
fn failed_analysis_drops_the_symbol_zoom() {
    let s = test2_signal(4.0, 0.0);
    let mut h = H::new(s, Selection::default());
    h.auto_channels(None);
    let good = h.w.chp.unwrap();
    h.w.sym_view = Some((10.0, 40.0));
    h.frames(1);
    let mut bad = good;
    // An LS longer than the record: fewer than 2 symbols, the analysis fails.
    bad.ls = 1e7;
    h.w.chp = Some(bad);
    h.w.start_channels();
    h.wait("failing");
    assert!(h.w.error.is_some());
    assert!(h.w.ch.is_none());
    assert_eq!(h.w.sym_view, None);
    h.frames(2);
    h.w.error = None;
    h.manual_channels(good);
    assert_eq!(h.w.sym_view, None);
    // The option with a failing analysis: also dropped, no panic.
    h.w.sym_view = Some((10.0, 40.0));
    h.w.chp = Some(bad);
    h.toggle_from_sel(true);
    assert!(h.w.error.is_some());
    assert_eq!(h.w.sym_view, None);
}

/// O-30 interplay: the Linear / dB toggle and the spectrum's ⌥/Alt + wheel level zoom keep the
/// symbol zoom; ⌥/Alt + wheel over the matrix keeps the level zoom.
#[test]
fn level_scale_and_level_zoom_leave_the_symbol_zoom() {
    let s = test2_signal(4.0, 0.0);
    let mut h = H::new(s, Selection::default());
    h.auto_channels(None);
    h.w.sym_view = Some((40.0, 120.0));
    h.frames(2);
    h.w.apply_kv("spectrum_scale", "db");
    h.frames(2);
    assert_eq!(h.w.sym_view, Some((40.0, 120.0)), "dB toggle");
    let plot = h.w.ch_rects.plot;
    h.wheel(
        Pos2::new(plot.center().x, plot.top() + 10.0),
        Vec2::new(0.0, 300.0),
        Modifiers::ALT,
    );
    let yv = h.w.ch_yview.expect("levels zoomed");
    assert_eq!(h.w.sym_view, Some((40.0, 120.0)), "level zoom");
    let m = h.w.ch_rects.matrix.center();
    h.wheel(m, Vec2::new(0.0, 200.0), Modifiers::ALT);
    let sv = h.w.sym_view.unwrap();
    assert!(sv.1 - sv.0 < 80.0, "{sv:?}");
    assert_eq!(
        h.w.ch_yview,
        Some(yv),
        "⌥/Alt over the matrix leaves the levels"
    );
    h.w.apply_kv("spectrum_scale", "linear");
    h.frames(2);
    assert_eq!(h.w.sym_view, Some(sv));
    // And the option keeps both scales' state sane.
    h.toggle_from_sel(true);
    assert!(h.w.error.is_none());
}

/// 2000 analysed symbols (> the 1200 texture columns): random views and gesture sweeps; every
/// symbol a view touches has a texture column of its own while the view spans ≤ 1200
/// symbols, clicks and drags map through the zoom.
#[test]
fn long_analysis_every_shown_symbol_has_a_column() {
    let s = test2_signal(32.0, 0.0);
    let mut h = H::new(s, Selection::default());
    h.manual_channels(ChannelParams::new(80, 16, 96.0, 16.0));
    let a = h.ch();
    assert_eq!(a.nsym, 2000);
    let mut rng = Lcg(42);
    let mut fails = Vec::new();
    for i in 0..300 {
        let span = 8.0 + rng.next() * 1300.0;
        let v0 = rng.next() * (2000.0 - span);
        let v = if i % 3 == 0 {
            (v0.round(), (v0 + span).round())
        } else {
            (v0, v0 + span)
        };
        h.w.sym_view = Some(v);
        h.frame(Vec::new());
        let miss = texture_misses(&h);
        let (s0, s1) = sym_window(v, a.nsym);
        if s1 - s0 <= MATRIX_COLS && !miss.is_empty() {
            fails.push((v, s1 - s0, miss.len()));
        }
    }
    assert!(fails.is_empty(), "views with skipped symbols: {fails:?}");
    // Gestures: ⌥/Alt + wheel in at many pointer places, pans, out again.
    h.w.sym_view = None;
    h.frame(Vec::new());
    let r = h.w.ch_rects.matrix;
    for i in 0..12 {
        let x = r.left() + r.width() * (0.05 + 0.9 * rng.next() as f32);
        let p = Pos2::new(x, r.center().y);
        let dy = if i < 8 { 120.0 } else { -60.0 };
        h.wheel(p, Vec2::new(0.0, dy), Modifiers::ALT);
        h.wheel(
            p,
            Vec2::new((rng.next() as f32 - 0.5) * 400.0, 0.0),
            Modifiers::NONE,
        );
        let v = h.w.sym_view.unwrap_or(sym_full(a.nsym));
        let (s0, s1) = sym_window(v, a.nsym);
        let miss = texture_misses(&h);
        if s1 - s0 <= MATRIX_COLS {
            assert!(miss.is_empty(), "{v:?}: missed {miss:?}");
        }
        // A click maps through the zoom.
        let k = (s0 + s1) / 2;
        h.click(h.sym_pos(k, 0.5));
        assert_eq!(h.w.cur_symbol, k, "view {v:?}");
    }
    // Zoom into the far end and drag past the right edge: Last = the last symbol, "end" in
    // the full view only.
    h.w.sym_view = Some((1980.0, 2000.0));
    h.frames(2);
    assert!(texture_misses(&h).is_empty());
    let r = h.w.ch_rects.matrix;
    h.drag(
        h.sym_pos(1985, 0.5),
        Pos2::new(r.right() + 30.0, r.center().y),
    );
    assert_eq!(h.w.const_range(a.nsym), (1985, 1999));
}

/// Boundary of the texture rule: a view touching exactly 1200 or 1201 symbols.
#[test]
fn texture_window_at_the_column_limit() {
    for nsym in [1201usize, 1500, 2000] {
        for (a, b) in [
            (0.0, 1200.0),
            (0.5, 1200.5),
            (0.5, 1199.5),
            (1.0, 1201.0),
            ((nsym - 1200) as f64, nsym as f64),
            ((nsym - 1200) as f64 - 0.25, nsym as f64 - 0.25),
        ] {
            let (k0, k1) = tex_window(None, (a, b), nsym);
            let (s0, s1) = sym_window((a, b), nsym);
            assert!(k0 <= s0 && k1 >= s1, "{nsym}: {a}..{b} → {k0}..{k1}");
            if s1 - s0 <= MATRIX_COLS {
                assert!(
                    k1 - k0 <= MATRIX_COLS,
                    "{nsym}: view {a}..{b} touches {} symbols, texture {k0}..{k1} ({} > {MATRIX_COLS} columns: symbols skipped)",
                    s1 - s0,
                    k1 - k0
                );
            }
        }
    }
}

/// The auto chain (Find CT → ADP → Channels) on the WinDRM-like record at 8000 Hz: Find CT's
/// candidate has LU 170, ADP refines it to another LU, and the window drops the ADP result as
/// "of another candidate" — the chain stops with no error and never settles. Not O-40/O-41
/// (pre-existing in `poll`'s ADP branch), found while writing these tests.
#[test]
fn auto_chain_settles_on_windrm_at_8000() {
    let (s, sel) = windrm_record(10.0);
    let mut h = H::new(s, sel);
    h.w.apply_kv("ct_start", "3000");
    h.w.set_auto(Auto::Channels);
    let t0 = Instant::now();
    while !h.w.is_settled() {
        assert!(
            t0.elapsed() < Duration::from_secs(60),
            "not settled: status {:?}, candidate LU {:?}, ADP {}, channels {}",
            h.w.status,
            h.w.cand.map(|c| c.lu),
            h.w.adp.is_some(),
            h.w.ch.is_some()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(h.w.ch.is_some(), "{:?}", h.w.error);
}
