//! Tester's tests of the manual channel range (O-38), the two constellation boxes (O-31), Each /
//! Start+ (O-32) and the First / Last playback (O-39): golden cases on `sa gen` OFDM signals
//! with known channels, edge cases (very few symbols, Each beyond the range, First = Last,
//! speed extremes, rapid Show / Break), the UI buttons, the screenshot keys and a workflow
//! open → Auto → range → play → session → reload. One OFDM window drawn as the whole screen of
//! a headless egui context.

use super::*;
use egui::{Event, Key, Modifiers, PointerButton};
use std::time::{Duration, Instant};

struct H {
    ctx: egui::Context,
    w: OfdmWin,
    time: f64,
    /// Accessibility nodes of the last frame (role, label, rect).
    nodes: Vec<(egui::Role, Option<String>, Rect)>,
    /// Labels of the disabled accessibility nodes of the last frame.
    disabled: Vec<String>,
}

impl H {
    fn new(w: OfdmWin) -> H {
        H {
            ctx: egui::Context::default(),
            w,
            time: 0.0,
            nodes: Vec::new(),
            disabled: Vec::new(),
        }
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

    /// One frame `dt` seconds after the previous one.
    fn frame_dt(&mut self, dt: f64, events: Vec<Event>) {
        self.time += dt;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1400.0, 900.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let w = &mut self.w;
        self.ctx.enable_accesskit();
        let out = self.ctx.run_ui(input, |ui| {
            let _ = w.ui(ui);
        });
        self.disabled = out
            .platform_output
            .accesskit_update
            .as_ref()
            .map(|u| {
                u.nodes
                    .iter()
                    .filter(|(_, n)| n.is_disabled())
                    .filter_map(|(_, n)| n.label().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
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
                            n.label().or(n.value()).map(str::to_string),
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

    fn frame(&mut self, events: Vec<Event>) {
        self.frame_dt(0.03, events);
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false] {
            self.frame(vec![Event::PointerButton {
                pos: p,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }
        self.frames(2);
    }

    fn double_click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for _ in 0..2 {
            for pressed in [true, false] {
                self.frame(vec![Event::PointerButton {
                    pos: p,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }]);
            }
        }
        self.frames(2);
    }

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

    /// Screen point of bin `b` in the spectrum (its current zoom / pan).
    fn bin_pos(&self, b: i64) -> Pos2 {
        let a = self.w.ch.clone().unwrap();
        let (v0, v1) = self.w.chan_view(&a);
        let plot = self.w.ch_probe().unwrap().plot;
        let x = plot.left() + ((b as f64 - v0) / (v1 - v0)) as f32 * plot.width();
        Pos2::new(x, plot.center().y)
    }

    /// The read-out lines the spectrum shows.
    fn range_text(&self) -> [String; 3] {
        let a = self.w.ch.clone().unwrap();
        ch_range_text(
            self.w.ch_range.filter(|g| g.lu == a.params.lu).as_ref(),
            a.shift,
            a.params.offset_hz,
        )
    }

    /// Centre of the only button labelled `label`.
    fn button(&self, label: &str) -> Pos2 {
        let v: Vec<_> = self
            .nodes
            .iter()
            .filter(|(r, l, _)| *r == egui::Role::Button && l.as_deref() == Some(label))
            .collect();
        assert_eq!(v.len(), 1, "buttons {label}: {v:?}");
        v[0].2.center()
    }

    fn has_button(&self, label: &str) -> bool {
        self.nodes
            .iter()
            .any(|(r, l, _)| *r == egui::Role::Button && l.as_deref() == Some(label))
    }

    fn label_containing(&self, text: &str) -> Option<String> {
        self.nodes
            .iter()
            .filter_map(|(_, l, _)| l.clone())
            .find(|l| l.contains(text))
    }
}

/// An OFDM window on `s` with the Auto chain up to the channels done, on the Channels tab.
fn auto_window(s: Signal) -> H {
    let mut w = OfdmWin::new(1, DocId(1), "t", s, Selection::default());
    w.set_auto(Auto::Channels);
    let mut h = H::new(w);
    h.wait("auto chain");
    assert!(h.w.error.is_none(), "{:?}", h.w.error);
    h.w.tab = Tab::Channels;
    h.frames(3);
    h
}

fn test2_window(secs: f64, snr: Option<f64>) -> H {
    let p = sa_gen::OfdmParams::test2().with_duration(secs);
    let mut x = sa_gen::ofdm(&p);
    if let Some(snr) = snr {
        x = sa_gen::add_awgn(&x, snr, 7);
    }
    auto_window(Signal::new(x, 6400.0, "t2"))
}

/// Parse "… Freq = f" / "dFreqs = f" (the last number of the line).
fn last_num(s: &str) -> f64 {
    s.rsplit(' ').next().unwrap().parse().unwrap()
}

fn first_num(s: &str) -> i64 {
    s.split(['=', ',']).nth(1).unwrap().trim().parse().unwrap()
}

/// The analysis with only its first `n` symbols.
fn truncated(a: &ChannelAnalysis, n: usize) -> ChannelAnalysis {
    let mut b = a.clone();
    b.nsym = n;
    b.values.truncate(n * b.nbins);
    b.symbol_starts.truncate(n);
    b
}

// ------------------------------------------------------------------ O-38 golden

/// O-38 golden: double-click on the lowest and click on the highest channel of a known signal
/// gives SA's read-outs: CH_Sel = the number of channels the generator made (a manual check of
/// the automatic count), dFreqs = (N−1)·Δf, the frequencies of the first / last channel, at
/// several SNRs and on two presets (test2: 30 × 80 Hz from 400 Hz; CIS-12: 12 × 200 Hz from
/// 800 Hz).
#[test]
fn golden_range_spans_all_channels() {
    // (signal, SR, channels, Δf, lowest Hz)
    let cases: Vec<(sa_gen::OfdmParams, f64, usize, f64, f64)> = vec![
        (
            sa_gen::OfdmParams::test2().with_duration(3.0),
            6400.0,
            30,
            80.0,
            400.0,
        ),
        (
            sa_gen::OfdmParams::cis12(7200.0).with_duration(3.0),
            7200.0,
            12,
            200.0,
            800.0,
        ),
    ];
    for (p, sr, n, df, f_lo) in cases {
        for snr in [None, Some(25.0), Some(12.0)] {
            let mut x = sa_gen::ofdm(&p);
            if let Some(s) = snr {
                x = sa_gen::add_awgn(&x, s, 11);
            }
            let mut h = auto_window(Signal::new(x, sr, "g"));
            let a = h.w.ch.clone().unwrap();
            let what = format!("{n} ch, SNR {snr:?}");
            assert_eq!(a.channel_bins.len(), n, "{what}: automatic count");
            assert!((a.shift - df).abs() < 0.01 * df, "{what}: Δf {}", a.shift);
            let lo = *a.channel_bins.first().unwrap();
            let hi = *a.channel_bins.last().unwrap();
            // Before a selection: 0 / 0 / 1 / 0.
            assert_eq!(h.range_text()[2], "CH_Sel = 1, dFreqs = 0");
            h.double_click(h.bin_pos(hi));
            h.click(h.bin_pos(lo));
            let t = h.range_text();
            assert_eq!(first_num(&t[0]), hi, "{what}: {t:?}");
            assert_eq!(first_num(&t[1]), lo, "{what}: {t:?}");
            assert_eq!(first_num(&t[2]) as usize, n, "{what}: CH_Sel {t:?}");
            let d = last_num(&t[2]);
            let want = (n - 1) as f64 * df;
            assert!((d - want).abs() < 0.01 * df, "{what}: dFreqs {d} vs {want}");
            let f_dn = last_num(&t[1]);
            let f_up = last_num(&t[0]);
            assert!((f_dn - f_lo).abs() < 1.0, "{what}: CH_Down Freq {f_dn}");
            assert!(
                (f_up - (f_lo + want)).abs() < 1.0,
                "{what}: CH_Up Freq {f_up}"
            );
            // The second click selected the channel under it.
            assert_eq!(h.w.sel_bin, Some(lo));
        }
    }
}

/// O-38 / O-30: a double-click no longer selects the lowest channel (the first click selects
/// the channel under the pointer); Home does.
#[test]
fn double_click_keeps_the_channel_home_selects_lowest() {
    let mut h = test2_window(3.0, None);
    let a = h.w.ch.clone().unwrap();
    let lo = a.channel_bins[0];
    h.double_click(h.bin_pos(20));
    assert_eq!(h.w.sel_bin, Some(20), "not the lowest channel");
    assert_eq!(h.w.ch_range.unwrap().first, 20);
    let c = h.w.ch_probe().unwrap().plot.center();
    h.key(c, Key::End);
    assert_eq!(h.w.sel_bin, a.channel_bins.last().copied());
    h.key(c, Key::Home);
    assert_eq!(h.w.sel_bin, Some(lo), "Home: the lowest channel");
    assert_eq!(
        h.w.ch_range.unwrap(),
        ChRange {
            lu: 80,
            first: 20,
            second: None
        },
        "the keys leave the range alone"
    );
}

/// O-38 edges: lines on the first / last bin of the spectrum (outside the channels), the same
/// bin twice, a range in a very zoomed view, then zoomed out and panned away: the range never
/// moves and the frame draws.
#[test]
fn range_at_the_edges_and_zoom() {
    let mut h = test2_window(3.0, None);
    let a = h.w.ch.clone().unwrap();
    let (lo, hi) = spectrum_bins(&a);
    let plot = h.w.ch_probe().unwrap().plot;
    // The extreme pixels of the plot.
    h.double_click(Pos2::new(plot.left() + 1.0, plot.center().y));
    assert_eq!(h.w.ch_range.unwrap().first, lo, "left edge bin");
    h.click(Pos2::new(plot.right() - 1.0, plot.center().y));
    let g = h.w.ch_range.unwrap();
    assert_eq!(g.down_up(), (lo, hi), "right edge bin");
    assert_eq!(
        first_num(&h.range_text()[2]),
        hi - lo + 1,
        "CH_Sel over the whole spectrum"
    );
    // The same bin twice: one channel, 0 Hz.
    h.double_click(h.bin_pos(12));
    h.click(h.bin_pos(12));
    assert_eq!(h.range_text()[2], "CH_Sel = 1, dFreqs = 0.00");
    // Very zoomed: the smallest span.
    let full = spectrum_full(&a);
    let span = min_chan_span(full);
    h.w.ch_view = Some((17.5, 17.5 + span));
    h.frames(2);
    let v = h.w.chan_view(&a);
    assert!((v.1 - v.0 - span).abs() < 1e-9, "{v:?}");
    let b0 = (v.0 + 0.6).round() as i64;
    let b1 = (v.1 - 0.6).round() as i64;
    h.double_click(h.bin_pos(b0));
    h.click(h.bin_pos(b1));
    let g = h.w.ch_range.unwrap();
    assert_eq!(g.down_up(), (b0.min(b1), b0.max(b1)), "zoomed {v:?}");
    // Zoom out, pan both lines off the view: the range stays.
    h.w.ch_view = None;
    h.frames(2);
    assert_eq!(h.w.ch_range.unwrap(), g);
    h.w.ch_view = Some((full.1 - span, full.1));
    h.frames(2);
    assert_eq!(h.w.ch_range.unwrap(), g);
    // Stepping to both ends of the symbols keeps it.
    let c = h.w.ch_probe().unwrap().plot.center();
    for _ in 0..3 {
        h.key(c, Key::PageDown);
    }
    h.w.cur_symbol = a.nsym - 1;
    h.frames(1);
    h.w.cur_symbol = 0;
    h.frames(1);
    assert_eq!(h.w.ch_range.unwrap(), g);
}

/// O-38: the frequencies are the channel frequencies with the virtual shift (bin·Δf + shift);
/// dFreqs does not depend on it.
#[test]
fn range_text_follows_the_virtual_shift() {
    let g = ChRange {
        lu: 80,
        first: 5,
        second: Some(34),
    };
    let t0 = ch_range_text(Some(&g), 80.0, 0.0);
    let t1 = ch_range_text(Some(&g), 80.0, 12.5);
    assert_eq!(t0[0], "CH_Up = 34, Freq = 2720.00");
    assert_eq!(t1[0], "CH_Up = 34, Freq = 2732.50");
    assert_eq!(t1[1], "CH_Down = 5, Freq = 412.50");
    assert_eq!(t0[2], t1[2]);
    assert_eq!(t0[2], "CH_Sel = 30, dFreqs = 2320.00");
    // Negative bins (a complex record): Up is the higher bin.
    let n = ChRange {
        lu: 64,
        first: 3,
        second: Some(-4),
    };
    let t = ch_range_text(Some(&n), 100.0, 0.0);
    assert_eq!(t[0], "CH_Up = 3, Freq = 300.00");
    assert_eq!(t[1], "CH_Down = -4, Freq = -400.00");
    assert_eq!(t[2], "CH_Sel = 8, dFreqs = 700.00");
}

/// O-38: a session holding a range of LU 80 restored onto a signal of another LU (CIS-12, LU
/// 36) loses the range once the analysis runs; reloaded onto the same signal it is kept.
#[test]
fn session_range_on_another_lu_is_dropped() {
    let mut h = test2_window(3.0, None);
    h.double_click(h.bin_pos(9));
    h.click(h.bin_pos(14));
    let st = h.w.session_state();
    let json = serde_json::to_string(&st).unwrap();
    let st: OfdmState = serde_json::from_str(&json).unwrap();
    let p = sa_gen::OfdmParams::cis12(7200.0).with_duration(3.0);
    let s = Signal::new(sa_gen::ofdm(&p), 7200.0, "cis");
    let mut w = OfdmWin::new(2, DocId(2), "cis", s, Selection::default());
    w.restore_session(&st);
    w.set_auto(Auto::Channels);
    let mut h2 = H::new(w);
    h2.wait("cis12 auto");
    h2.w.tab = Tab::Channels;
    h2.frames(2);
    assert_eq!(h2.w.ch.as_ref().unwrap().params.lu, 36);
    assert_eq!(h2.w.ch_range, None, "a range of LU 80 on LU 36");
    assert_eq!(h2.range_text()[2], "CH_Sel = 1, dFreqs = 0");
}

// ------------------------------------------------------------------ O-31 / O-32 golden

/// O-31 golden: π/4-DQPSK (test2) shows 8 phases in the absolute box and 4 in the relative
/// one; DQPSK (CIS-12) 4 relative phases; at several SNRs. Both boxes hold the same symbols.
#[test]
fn golden_absolute_and_relative_clusters() {
    for snr in [None, Some(25.0), Some(18.0)] {
        let mut h = test2_window(3.0, snr);
        let n = h.w.ch.as_ref().unwrap().nsym;
        h.w.set_const_range(0, n - 1, true, n);
        h.frames(2);
        let (abs, rel) = (&h.w.acc_pts.abs, &h.w.acc_pts.rel);
        assert_eq!(abs.len(), n);
        assert_eq!(rel.len(), n - 1);
        let ca = ofdm::channels::angle_clusters(abs);
        let cr = ofdm::channels::angle_clusters(rel);
        assert_eq!(cr, 4, "test2 relative, SNR {snr:?}");
        assert_eq!(ca, 8, "test2 absolute, SNR {snr:?}");
    }
    let p = sa_gen::OfdmParams::cis12(7200.0).with_duration(3.0);
    let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 20.0, 3);
    let mut h = auto_window(Signal::new(x, 7200.0, "cis"));
    let n = h.w.ch.as_ref().unwrap().nsym;
    h.w.set_const_range(0, n - 1, true, n);
    h.frames(2);
    assert_eq!(ofdm::channels::angle_clusters(&h.w.acc_pts.rel), 4, "DQPSK");
}

/// O-32 golden on the DRM-like signal (a fixed QPSK service symbol every 15 symbols): Each 15
/// with the found Start+ plays only the service symbols, which sit on one point per channel;
/// Start+ one further gives the spread 16-QAM data.
#[test]
fn golden_service_symbols_with_each_and_start_plus() {
    let p = sa_gen::OfdmParams::drm(12000.0).with_duration(5.0);
    let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 25.0, 5);
    let mut h = auto_window(Signal::new(x, 12000.0, "drm"));
    let a = h.w.ch.clone().unwrap();
    let (every, s) = a.service.expect("service symbols found");
    assert_eq!(every, 15);
    // A data channel (not a pilot).
    let b = a.channel_bins[10];
    assert!(a.pilots.iter().all(|p| p.bin != b));
    h.w.sel_bin = Some(b);
    let n = a.nsym;
    h.w.set_const_range(0, n - 1, true, n);
    h.w.each = 15;
    h.w.start_plus = s;
    h.frames(2);
    let spread = |v: &[Complex32]| {
        let m = v.iter().sum::<Complex32>() / v.len() as f32;
        v.iter().map(|x| (x - m).norm()).fold(0.0f32, f32::max)
    };
    let svc = h.w.acc_pts.abs.clone();
    assert_eq!(svc.len(), (0..n).filter(|k| k % 15 == s).count());
    assert!(svc.len() >= 4, "{} service symbols", svc.len());
    let sp_svc = spread(&svc);
    h.w.start_plus = (s + 1) % 15;
    h.frames(2);
    let sp_data = spread(&h.w.acc_pts.abs);
    assert!(
        sp_svc < 0.35 && sp_data > 3.0 * sp_svc,
        "service spread {sp_svc}, data spread {sp_data}"
    );
    // Playback with Each 15 / Start+ s visits only the service symbols.
    h.w.start_plus = s;
    h.frames(1);
    // One shown symbol per 0.1 s step.
    h.w.play_speed = 10.0;
    h.w.press_show();
    let mut seen = vec![h.w.cur_symbol];
    let mut guard = 0;
    while h.w.playing.is_some() {
        h.w.advance_play(&a, b, 0.1);
        if seen.last() != Some(&h.w.cur_symbol) {
            seen.push(h.w.cur_symbol);
        }
        guard += 1;
        assert!(guard < 10_000);
    }
    let want: Vec<usize> = (0..n).filter(|k| k % 15 == s).collect();
    assert_eq!(seen, want);
    h.frames(1);
    assert_eq!(h.w.acc_pts.abs.len(), want.len());
}

// ------------------------------------------------------------------ O-39 playback

/// O-39: the points accumulated over a playback with irregular frame steps are exactly the
/// analysis' constellation of First..=k (absolute and relative), at every step.
#[test]
fn accumulated_points_match_the_analysis() {
    let mut h = test2_window(3.0, Some(20.0));
    let a = h.w.ch.clone().unwrap();
    let b = h.w.sel_bin.unwrap();
    let n = a.nsym;
    h.w.set_const_range(7, n - 3, true, n);
    h.w.each = 2;
    h.w.start_plus = 1;
    h.w.play_speed = 37.0;
    h.w.press_show();
    let dts = [0.013, 0.2, 0.001, 0.07, 0.5, 0.033, 0.0, 0.9, 0.04];
    let mut i = 0;
    while h.w.playing.is_some() {
        h.frame_dt(dts[i % dts.len()], Vec::new());
        i += 1;
        assert!(i < 5000);
        let k = h.w.shown.unwrap().1;
        let want_abs = a.constellation(b, false, 2, 1, Some((7, k + 1)));
        let want_rel = a.constellation(b, true, 2, 1, Some((7, k + 1)));
        assert_eq!(h.w.acc_pts.abs.len(), want_abs.len(), "up to {k}");
        assert_eq!(h.w.acc_pts.rel.len(), want_rel.len(), "up to {k}");
        for (g, w) in h.w.acc_pts.abs.iter().zip(&want_abs) {
            assert!((g - w).norm() < 1e-4);
        }
        for (g, w) in h.w.acc_pts.rel.iter().zip(&want_rel) {
            assert!((g - w).norm() < 1e-4);
        }
        assert_eq!(h.w.cur_symbol, k, "the current symbol follows");
    }
    let last_odd = (0..=n - 3).rev().find(|k| k % 2 == 1).unwrap();
    assert_eq!(h.w.cur_symbol, last_odd, "the last odd symbol ≤ Last");
}

/// O-39: frame-rate independent — the same wall time gives the same number of symbols at
/// 100 fps and at 10 fps (±1).
#[test]
fn playback_is_frame_rate_independent() {
    let mut h = test2_window(4.0, None);
    let n = h.w.ch.as_ref().unwrap().nsym;
    let mut ends = Vec::new();
    for dt in [0.01f64, 0.1, 0.0333] {
        h.w.set_const_range(0, n - 1, true, n);
        h.w.play_speed = 40.0;
        h.w.press_show();
        let steps = (1.5 / dt).round() as usize;
        for _ in 0..steps {
            h.frame_dt(dt, Vec::new());
        }
        ends.push(h.w.cur_symbol);
        h.w.press_break();
    }
    // 1.5 s at 40 sym/s ≈ 60 symbols (the first frame only starts the clock).
    for e in &ends {
        assert!((56..=61).contains(e), "{ends:?}");
    }
    let (mn, mx) = (ends.iter().min().unwrap(), ends.iter().max().unwrap());
    assert!(mx - mn <= 4, "{ends:?}");
}

/// O-39 speed extremes: 1 sym/s, 500 sym/s and the maximum 5000 sym/s; the screenshot key
/// clamps to 1…5000.
#[test]
fn playback_speed_extremes() {
    let mut h = test2_window(4.0, None);
    let a = h.w.ch.clone().unwrap();
    let b = h.w.sel_bin.unwrap();
    let n = a.nsym;
    h.w.set_const_range(0, n - 1, true, n);
    h.w.play_speed = 1.0;
    h.w.press_show();
    for _ in 0..9 {
        h.w.advance_play(&a, b, 0.1);
    }
    assert_eq!(h.w.cur_symbol, 0, "0.9 s at 1 sym/s");
    h.w.advance_play(&a, b, 0.11);
    assert_eq!(h.w.cur_symbol, 1);
    h.w.play_speed = 500.0;
    h.w.press_show();
    h.w.advance_play(&a, b, 0.002);
    assert_eq!(h.w.cur_symbol, 1, "2 ms at 500 sym/s");
    h.w.advance_play(&a, b, 0.1);
    assert_eq!(h.w.cur_symbol, 51);
    h.w.press_break();
    // The maximum: 0.01 s at 5000 sym/s is 50 symbols (a 60 fps frame takes ~83, below
    // MAX_PLAY_STEP).
    h.w.play_speed = MAX_PLAY_SPEED;
    h.w.press_show();
    h.w.advance_play(&a, b, 0.01);
    assert_eq!(h.w.cur_symbol, 50.min(n - 1), "10 ms at 5000 sym/s");
    h.w.press_break();
    for (v, want) in [
        ("0", 1.0),
        ("-5", 1.0),
        ("1e9", MAX_PLAY_SPEED),
        ("5000", 5000.0),
        ("abc", DEFAULT_PLAY_SPEED),
        ("250", 250.0),
    ] {
        h.w.apply_kv("speed", v);
        assert_eq!(h.w.play_speed, want, "speed={v}");
    }
}

/// O-39 speed default: a new window plays at SA's pace (300 sym/s); a session that stored
/// another speed (30, the old default) keeps it.
#[test]
fn playback_speed_default_and_session() {
    let s = Signal::new(
        sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(1.0)),
        6400.0,
        "t2",
    );
    let mut w = OfdmWin::new(1, DocId(1), "t2", s.clone(), Selection::default());
    assert_eq!(DEFAULT_PLAY_SPEED, 300.0);
    assert_eq!(w.play_speed, DEFAULT_PLAY_SPEED, "a new window");
    for v in [30.0, 4000.0] {
        w.play_speed = v;
        let st = w.session_state();
        let mut w2 = OfdmWin::new(2, DocId(1), "t2", s.clone(), Selection::default());
        w2.restore_session(&st);
        assert_eq!(w2.play_speed, v, "a stored speed is kept");
    }
}

/// O-39 key `speed=nan` (also "inf"): the speed stays a valid number in 1…5000.
#[test]
fn playback_speed_key_not_a_number() {
    let s = Signal::new(
        sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(1.0)),
        6400.0,
        "t2",
    );
    let mut w = OfdmWin::new(1, DocId(1), "t2", s, Selection::default());
    for v in ["NaN", "nan", "inf", "-inf"] {
        w.apply_kv("speed", v);
        assert!(
            (1.0..=MAX_PLAY_SPEED).contains(&w.play_speed),
            "speed={v} gives {}",
            w.play_speed
        );
    }
}

/// O-39 edges: Each beyond the range (nothing to play), Start+ = Each − 1, First = Last
/// (with and without Loop), Last below the current symbol.
#[test]
fn playback_range_edges() {
    let mut h = test2_window(3.0, None);
    let a = h.w.ch.clone().unwrap();
    let b = h.w.sel_bin.unwrap();
    let n = a.nsym;
    // Each 5 / Start+ 2 over 10…11: no symbol; Show does not play, no points.
    h.w.set_const_range(10, 11, true, n);
    h.w.each = 5;
    h.w.start_plus = 2;
    h.frames(1);
    assert!(h.w.acc_pts.abs.is_empty() && h.w.acc_pts.rel.is_empty());
    h.w.press_show();
    assert!(h.w.playing.is_none());
    h.frames(2);
    assert!(h.w.acc_pts.abs.is_empty());
    // Start+ = Each − 1.
    h.w.set_const_range(0, 20, true, n);
    h.w.each = 4;
    h.w.start_plus = 3;
    h.w.play_speed = 10.0;
    h.w.press_show();
    let mut seen = vec![h.w.cur_symbol];
    while h.w.playing.is_some() {
        h.w.advance_play(&a, b, 0.1);
        if seen.last() != Some(&h.w.cur_symbol) {
            seen.push(h.w.cur_symbol);
        }
    }
    assert_eq!(seen, vec![3, 7, 11, 15, 19]);
    // First = Last: one point; Show stops at the first step.
    h.w.each = 1;
    h.w.start_plus = 0;
    h.w.set_const_range(33, 33, true, n);
    h.frames(1);
    assert_eq!(h.w.acc_pts.abs.len(), 1);
    h.w.press_show();
    assert_eq!(h.w.cur_symbol, 33);
    h.w.advance_play(&a, b, 0.5);
    assert!(h.w.playing.is_none());
    assert_eq!(h.w.cur_symbol, 33);
    // With Loop it keeps playing the one symbol, one point.
    h.w.play_loop = true;
    h.w.press_show();
    for _ in 0..20 {
        h.frame_dt(0.1, Vec::new());
    }
    assert!(h.w.playing.is_some());
    assert_eq!(h.w.cur_symbol, 33);
    assert_eq!(h.w.acc_pts.abs.len(), 1);
    h.w.press_break();
    h.w.play_loop = false;
    // Loop over 20…25: the points never exceed the range.
    h.w.set_const_range(20, 25, true, n);
    h.w.play_loop = true;
    h.w.press_show();
    for _ in 0..60 {
        h.frame_dt(0.05, Vec::new());
        assert!(h.w.acc_pts.abs.len() <= 6, "{}", h.w.acc_pts.abs.len());
        assert!((20..=25).contains(&h.w.cur_symbol));
    }
    h.w.press_break();
    h.w.play_loop = false;
    // Last below the current symbol: First follows down, First ≤ Last.
    h.w.const_first = None;
    h.w.const_last = None;
    h.w.cur_symbol = 50;
    h.frames(1);
    let (f, l) = h.w.const_range(n);
    h.w.set_const_range(f, 30, false, n);
    assert_eq!(h.w.const_range(n), (30, 30));
    h.frames(1);
    assert_eq!(h.w.acc_pts.abs.len(), 1);
    assert_eq!(l, n - 1);
}

/// O-39: First / Last changed during playback start it again at First (range restart); a
/// Start+ change too.
#[test]
fn playback_restarts_on_range_and_start_plus() {
    let mut h = test2_window(3.0, None);
    let a = h.w.ch.clone().unwrap();
    let b = h.w.sel_bin.unwrap();
    let n = a.nsym;
    h.w.set_const_range(10, 100.min(n - 1), true, n);
    h.w.play_speed = 50.0;
    h.w.press_show();
    h.w.advance_play(&a, b, 0.4);
    assert_eq!(h.w.cur_symbol, 30);
    // Last edited.
    h.w.set_const_range(10, 80.min(n - 1), false, n);
    h.w.advance_play(&a, b, 0.0);
    assert_eq!(h.w.cur_symbol, 10, "Last change: from First again");
    h.frames(1);
    assert!(h.w.acc_pts.abs.len() <= 3);
    h.w.advance_play(&a, b, 0.2);
    assert_eq!(h.w.cur_symbol, 20);
    // First edited.
    h.w.set_const_range(15, 80.min(n - 1), true, n);
    h.w.advance_play(&a, b, 0.0);
    assert_eq!(h.w.cur_symbol, 15, "First change: from the new First");
    h.w.advance_play(&a, b, 0.2);
    assert_eq!(h.w.cur_symbol, 25);
    // Start+ (with Each 2).
    h.w.each = 2;
    h.w.start_plus = 0;
    h.w.advance_play(&a, b, 0.0);
    assert_eq!(h.w.cur_symbol, 16);
    h.w.start_plus = 1;
    h.w.advance_play(&a, b, 0.0);
    assert_eq!(h.w.cur_symbol, 15, "Start+ change: from First again");
    assert!(h.w.playing.is_some());
}

/// O-39: rapid Show / Break toggles through the buttons do not crash, each Show starts at
/// First, each Break keeps the points; the button label follows the state.
#[test]
fn rapid_show_break_buttons() {
    let mut h = test2_window(3.0, None);
    let n = h.w.ch.as_ref().unwrap().nsym;
    h.w.set_const_range(5, n - 1, true, n);
    h.w.play_speed = 20.0;
    h.frames(1);
    for i in 0..15 {
        assert!(h.has_button("Show") && !h.has_button("Break"), "round {i}");
        let p = h.button("Show");
        h.click(p);
        assert!(h.w.playing.is_some(), "round {i}: playing");
        assert!(h.has_button("Break"));
        let p = h.button("Break");
        // The click frames advance a little.
        h.click(p);
        assert!(h.w.playing.is_none(), "round {i}: stopped");
        let k = h.w.cur_symbol;
        assert!(k >= 5, "round {i}: {k}");
        let pts = h.w.acc_pts.abs.len();
        assert_eq!(pts, k - 5 + 1, "round {i}: points of 5…{k}");
        h.frames(2);
        assert_eq!(h.w.acc_pts.abs.len(), pts, "Break keeps the points");
    }
    // No more repaints once stopped (repaints only while playing).
    h.frames(3);
    assert!(
        !h.ctx.has_requested_repaint(),
        "a repaint is still requested after Break"
    );
}

/// O-39 UI: First / Last ◀ ▶, "end" and "current" through the buttons; the read-out line.
#[test]
fn first_last_buttons() {
    let mut h = test2_window(3.0, None);
    let n = h.w.ch.as_ref().unwrap().nsym;
    h.w.cur_symbol = 40;
    h.frames(2);
    assert_eq!(h.w.const_range(n), (40, n - 1));
    assert!(
        h.label_containing(&format!("symbols 40…{} of 0…{}", n - 1, n - 1))
            .is_some(),
        "read-out"
    );
    // Last ◀ twice: buttons ◀ are many; find the ones of the First / Last row by their order
    // (Symbol ◀, First ◀, Last ◀).
    let row: Vec<Pos2> = {
        let mut v: Vec<_> = h
            .nodes
            .iter()
            .filter(|(r, l, _)| *r == egui::Role::Button && l.as_deref() == Some("◀"))
            .map(|n| n.2.center())
            .collect();
        v.sort_by(|a, b| a.y.total_cmp(&b.y).then(a.x.total_cmp(&b.x)));
        v
    };
    assert!(row.len() >= 3, "{row:?}");
    let last_left = row[row.len() - 1];
    h.click(last_left);
    h.click(last_left);
    assert_eq!(h.w.const_range(n), (40, n - 3), "Last ◀ ◀");
    assert_eq!(h.w.const_first, None, "First still follows");
    // Stepping the current symbol moves First (follow mode).
    h.w.cur_symbol = 44;
    h.frames(1);
    assert_eq!(h.w.const_range(n), (44, n - 3));
    // "end": Last = the last symbol.
    let p = h.button("end");
    h.click(p);
    assert_eq!(h.w.const_range(n), (44, n - 1));
    // First ◀ fixes First.
    let first_left = row[row.len() - 2];
    h.click(first_left);
    assert_eq!(h.w.const_first, Some(43));
    h.w.cur_symbol = 60;
    h.frames(1);
    assert_eq!(h.w.const_range(n).0, 43, "fixed");
    // "current": follows again.
    let p = h.button("current");
    h.click(p);
    assert_eq!(h.w.const_first, None);
    assert_eq!(h.w.const_range(n).0, 60);
}

/// O-39 with very few symbols (2, the fewest the analysis returns, and 1): drawing, Show and
/// the playback do not panic; the boxes hold what exists. (0 symbols cannot happen: the
/// analysis fails with fewer than 2.)
#[test]
fn very_few_symbols() {
    let mut h = test2_window(2.0, None);
    let full = h.w.ch.clone().unwrap();
    for n in [2usize, 1] {
        let t = truncated(&full, n);
        h.w.set_channels(t);
        h.w.const_first = None;
        h.w.const_last = None;
        h.w.cur_symbol = 0;
        h.frames(2);
        let a = h.w.ch.clone().unwrap();
        assert_eq!(a.nsym, n);
        assert_eq!(h.w.const_range(n), (0, n.saturating_sub(1)));
        assert_eq!(h.w.acc_pts.abs.len(), n, "nsym {n}");
        assert_eq!(h.w.acc_pts.rel.len(), n.saturating_sub(1), "nsym {n}");
        let b = h.w.sel_bin.unwrap();
        h.w.press_show();
        for _ in 0..5 {
            h.w.advance_play(&a, b, 0.5);
        }
        assert!(h.w.playing.is_none(), "nsym {n}: stopped");
        h.w.apply_kv("play_to", "5");
        h.frames(2);
        assert!(h.w.cur_symbol <= n.saturating_sub(1));
        h.w.play_loop = true;
        h.w.press_show();
        h.frames(5);
        h.w.press_break();
        h.w.play_loop = false;
        h.double_click(h.bin_pos(10));
        h.click(h.bin_pos(12));
        assert_eq!(h.w.ch_range.unwrap().down_up(), (10, 12), "nsym {n}");
    }
}

/// O-39 screenshot keys: `play_to` with an out-of-range Start+ (larger than Each − 1) still
/// shows the state at that symbol.
#[test]
fn play_to_with_start_plus_beyond_each() {
    let mut h = test2_window(3.0, None);
    let n = h.w.ch.as_ref().unwrap().nsym;
    h.w.apply_kv("first", "10");
    h.w.apply_kv("last", "80");
    h.w.apply_kv("each", "3");
    h.w.apply_kv("start_plus", "5");
    h.w.apply_kv("play_to", "40");
    h.frames(3);
    assert_eq!(h.w.start_plus, 2, "clamped to Each − 1");
    assert_eq!(h.w.cur_symbol, 40);
    assert_eq!(h.w.const_range(n), (10, 80));
    // Symbols 11, 14, …, 38 (≡ 2 mod 3, i.e. 5 mod 3).
    assert_eq!(
        h.w.acc_pts.abs.len(),
        (10..=40).filter(|k| k % 3 == 2).count(),
        "the points up to play_to, not the whole range"
    );
}

/// O-39 screenshot keys: `play_to` with Each above the field's range (64).
#[test]
fn play_to_with_each_above_the_field_range() {
    let mut h = test2_window(3.0, None);
    let n = h.w.ch.as_ref().unwrap().nsym;
    assert!(n > 150, "{n}");
    h.w.apply_kv("first", "0");
    h.w.apply_kv("each", "100");
    h.w.apply_kv("play_to", "120");
    h.frames(3);
    assert_eq!(h.w.cur_symbol, 120.min(n - 1));
    let e = h.w.each;
    assert_eq!(
        h.w.acc_pts.abs.len(),
        (0..=120).filter(|k| k % e == 0).count(),
        "Each {e}: points up to play_to"
    );
}

/// O-37 / O-39: while First follows the current symbol, the constellations follow symbol
/// stepping with PgDn; a fixed First does not.
#[test]
fn stepping_moves_a_following_first() {
    let mut h = test2_window(3.0, None);
    let n = h.w.ch.as_ref().unwrap().nsym;
    h.w.cur_symbol = 10;
    h.w.const_last = Some(30);
    h.frames(2);
    assert_eq!(h.w.acc_pts.abs.len(), 21);
    let c = h.w.ch_probe().unwrap().plot.center();
    h.key(c, Key::PageDown);
    h.key(c, Key::PageDown);
    assert_eq!(h.w.cur_symbol, 12);
    assert_eq!(h.w.const_range(n), (12, 30));
    assert_eq!(h.w.acc_pts.abs.len(), 19);
    h.w.set_const_range(12, 30, true, n);
    h.key(c, Key::PageDown);
    assert_eq!(h.w.const_range(n), (12, 30), "fixed First");
    assert_eq!(h.w.acc_pts.abs.len(), 19);
}

/// Workflow (§13 / O-38 / O-39): open a noisy test2 → Auto (Find CT, ADP, channels) → set the
/// channel range with the mouse → First / Last / speed / Loop → Show for a while → Break →
/// save the session as JSON → a new window on the same signal → restore → Auto again: the
/// range, First / Last, speed and Loop come back, nothing plays, the boxes show First…Last.
#[test]
fn workflow_range_play_session_reload() {
    let p = sa_gen::OfdmParams::test2().with_duration(3.0);
    let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 20.0, 21);
    let s = Signal::new(x, 6400.0, "wf");
    let mut h = auto_window(s.clone());
    let a = h.w.ch.clone().unwrap();
    let n = a.nsym;
    assert_eq!(
        a.channel_bins,
        (5..=34).collect::<Vec<i64>>(),
        "ground truth"
    );
    h.double_click(h.bin_pos(34));
    h.click(h.bin_pos(5));
    let g = h.w.ch_range.unwrap();
    assert_eq!(first_num(&h.range_text()[2]), 30);
    h.w.set_const_range(20, n - 10, true, n);
    h.w.play_speed = 120.0;
    h.w.play_loop = true;
    h.frames(1);
    let p = h.button("Show");
    h.click(p);
    for _ in 0..10 {
        h.frame(Vec::new());
    }
    assert!(h.w.playing.is_some());
    assert!(h.w.cur_symbol > 20);
    let p = h.button("Break");
    h.click(p);
    let st = h.w.session_state();
    let json = serde_json::to_string_pretty(&st).unwrap();
    for k in [
        "ch_range",
        "const_first",
        "const_last",
        "play_speed",
        "play_loop",
    ] {
        assert!(json.contains(k), "{k} in the session");
    }
    let st: OfdmState = serde_json::from_str(&json).unwrap();
    let mut w = OfdmWin::new(2, DocId(1), "wf", s, Selection::default());
    w.restore_session(&st);
    w.set_auto(Auto::Channels);
    let mut h2 = H::new(w);
    h2.wait("reload");
    h2.w.tab = Tab::Channels;
    h2.frames(3);
    assert_eq!(h2.w.ch_range, Some(g));
    assert_eq!(h2.range_text(), h.range_text());
    let n2 = h2.w.ch.as_ref().unwrap().nsym;
    assert_eq!(n2, n);
    assert_eq!(h2.w.const_range(n2), (20, n - 10));
    assert_eq!(h2.w.play_speed, 120.0);
    assert!(h2.w.play_loop);
    assert!(h2.w.playing.is_none());
    assert_eq!(h2.w.acc_pts.abs.len(), n - 10 - 20 + 1);
}

/// O-39 edge: a fragment too short for a channel analysis (about 2 symbols) ends with an
/// error or a result, never a panic; the Channels tab draws and Show does nothing harmful.
#[test]
fn tiny_signal_does_not_panic() {
    for secs in [0.02, 0.035, 0.06] {
        let p = sa_gen::OfdmParams::test2().with_duration(secs);
        let s = Signal::new(sa_gen::ofdm(&p), 6400.0, "tiny");
        let mut w = OfdmWin::new(1, DocId(1), "tiny", s, Selection::default());
        w.set_auto(Auto::Channels);
        let mut h = H::new(w);
        h.wait("tiny");
        h.w.tab = Tab::Channels;
        h.frames(2);
        h.w.press_show();
        h.frames(5);
        h.w.press_break();
        h.w.apply_kv("play_to", "3");
        h.frames(2);
        if let Some(a) = h.w.ch.clone() {
            assert!(a.nsym >= 2);
            assert!(h.w.cur_symbol < a.nsym);
        }
    }
}

// ------------------------------------------------------------------ O-38 exact bin pick

/// The bins of test2 (channels 5…34): a stored bin that is not a channel and a margin bin of
/// the spectrum (drawn, not analysed).
fn non_channel_bins(a: &ChannelAnalysis) -> (i64, i64) {
    assert_eq!(
        a.channel_bins,
        (5..=34).collect::<Vec<i64>>(),
        "ground truth"
    );
    let stored = (a.bin_lo..a.bin_lo + a.nbins as i64)
        .find(|b| !a.channel_bins.contains(b))
        .expect("a stored bin outside the channels");
    let (lo, _) = spectrum_bins(a);
    assert!(lo < a.bin_lo, "margin bins below the stored ones");
    (stored, lo)
}

/// O-38: a click in the spectrum selects exactly the bin under it, also when it is not a
/// channel (as SA does); the label says so, the second line of a range goes on it too.
#[test]
fn click_on_a_non_channel_bin_selects_that_bin() {
    let mut h = test2_window(3.0, Some(20.0));
    let a = h.w.ch.clone().unwrap();
    let (stored, margin) = non_channel_bins(&a);
    h.click(h.bin_pos(stored));
    assert_eq!(
        h.w.sel_bin,
        Some(stored),
        "the exact bin, not the nearest channel"
    );
    assert!(
        sel_bin_text(&a, stored).ends_with("(not a channel)"),
        "{}",
        sel_bin_text(&a, stored)
    );
    assert!(
        h.label_containing(&format!("Bin {stored} (not a channel)"))
            .is_some(),
        "the constellation title"
    );
    // A channel still reads as one.
    h.click(h.bin_pos(20));
    assert_eq!(h.w.sel_bin, Some(20));
    assert!(sel_bin_text(&a, 20).starts_with("channel bin 20 ("));
    assert!(h.label_containing("Channel 20").is_some());
    // The range: double-click on a channel, click on the non-channel bin.
    h.double_click(h.bin_pos(10));
    h.click(h.bin_pos(stored));
    assert_eq!(h.w.sel_bin, Some(stored));
    assert_eq!(h.w.ch_range.unwrap().second, Some(stored));
    assert_eq!(h.w.last_click_bin, Some(stored));
    // A margin bin: selected, labelled "not analysed", no constellation and no panic, even
    // when played.
    h.click(h.bin_pos(margin));
    assert_eq!(h.w.sel_bin, Some(margin));
    assert!(
        sel_bin_text(&a, margin).ends_with("(not a channel, not analysed)"),
        "{}",
        sel_bin_text(&a, margin)
    );
    assert!(h.label_containing("outside the analysed bins").is_some());
    assert!(h.w.acc_pts.abs.is_empty() && h.w.acc_pts.rel.is_empty());
    let p = h.button("Show");
    h.click(p);
    h.frames(5);
    h.w.press_break();
    h.frames(2);
    assert!(h.w.acc_pts.abs.is_empty(), "no stale points of another bin");
}

/// O-38: a click on the channel strip under the spectrum still snaps to the nearest channel.
#[test]
fn click_on_the_scale_snaps_to_the_nearest_channel() {
    let mut h = test2_window(3.0, None);
    let a = h.w.ch.clone().unwrap();
    let (stored, margin) = non_channel_bins(&a);
    let scale = h.w.ch_probe().unwrap().scale;
    let (_, top) = spectrum_bins(&a);
    for (b, want) in [
        (stored, nearest_channel(&a.channel_bins, stored)),
        (margin, 5),
        (top, 34),
    ] {
        let x = h.bin_pos(b).x;
        h.click(Pos2::new(x, scale.center().y));
        assert_eq!(h.w.sel_bin, Some(want), "scale click on bin {b}");
        assert!(a.channel_bins.contains(&want));
        assert_eq!(h.w.ch_range, None, "the scale sets no range line");
    }
    assert_eq!(nearest_channel(&[3, 7], 5), 3, "a tie: the lower channel");
    assert_eq!(nearest_channel(&[], 5), 5, "no channels: the bin itself");
}

/// O-38 / U-11: from a non-channel bin ←/→ go to the nearest channel below / above it (clamped
/// at the ends), Home/End to the lowest / highest channel.
#[test]
fn arrows_from_a_non_channel_bin_go_to_the_nearest_channel() {
    let mut h = test2_window(3.0, None);
    let a = h.w.ch.clone().unwrap();
    let (lo, hi) = spectrum_bins(&a);
    let c = h.w.ch_probe().unwrap().plot.center();
    // (start bin, key, expected): below, above and beyond the channel block 5…34.
    for (start, key, want) in [
        (3, Key::ArrowRight, 5),
        (3, Key::ArrowLeft, 5),
        (36, Key::ArrowLeft, 34),
        (36, Key::ArrowRight, 34),
        (lo, Key::ArrowRight, 5),
        (hi, Key::ArrowLeft, 34),
        (hi, Key::Home, 5),
        (lo, Key::End, 34),
    ] {
        h.click(h.bin_pos(start));
        assert_eq!(h.w.sel_bin, Some(start), "the click selected bin {start}");
        h.key(c, key);
        assert_eq!(h.w.sel_bin, Some(want), "{key:?} from bin {start}");
        assert!(a.channel_bins.contains(&want));
    }
    // From a gap inside a block (test2 has none: the pure stepping).
    let bins = [5, 6, 7, 12, 13];
    assert_eq!(step_channel(&bins, Some(9), ChanStep::Prev), Some(7));
    assert_eq!(step_channel(&bins, Some(9), ChanStep::Next), Some(12));
}

/// O-38 / O-31: the constellation of a non-channel bin is computed for that bin (the
/// analysis' values of it, not those of a channel), also over a playback; a new analysis
/// over the same LU and the session key keep the selection.
#[test]
fn constellation_of_a_non_channel_bin_is_that_bin() {
    let mut h = test2_window(3.0, Some(20.0));
    let a = h.w.ch.clone().unwrap();
    let (stored, _) = non_channel_bins(&a);
    let n = a.nsym;
    h.w.set_const_range(0, n - 1, true, n);
    h.click(h.bin_pos(stored));
    assert_eq!(h.w.sel_bin, Some(stored));
    h.frames(2);
    let check = |h: &H, k: usize| {
        let want_abs = a.constellation(stored, false, 1, 0, Some((0, k + 1)));
        let want_rel = a.constellation(stored, true, 1, 0, Some((0, k + 1)));
        assert!(!want_abs.is_empty());
        assert_eq!(h.w.acc_pts.abs.len(), want_abs.len(), "up to {k}");
        assert_eq!(h.w.acc_pts.rel.len(), want_rel.len(), "up to {k}");
        for (g, w) in h.w.acc_pts.abs.iter().zip(&want_abs) {
            assert!((g - w).norm() < 1e-4);
        }
        for (g, w) in h.w.acc_pts.rel.iter().zip(&want_rel) {
            assert!((g - w).norm() < 1e-4);
        }
    };
    check(&h, n - 1);
    assert_eq!(h.w.acc_pts.key.map(|k| k.1), Some(stored));
    // Not a channel's points: the nearest channel's differ.
    let other = a.constellation(5, false, 1, 0, None);
    assert!(
        h.w.acc_pts
            .abs
            .iter()
            .zip(&other)
            .any(|(g, w)| (g - w).norm() > 1e-3)
    );
    // Playback of the bin.
    h.w.play_speed = 200.0;
    h.w.press_show();
    for _ in 0..10 {
        h.frame(Vec::new());
        check(&h, h.w.shown.unwrap().1);
    }
    h.w.press_break();
    // A new analysis over the same LU (as Sync to pilot runs one) keeps the bin.
    h.w.set_channels((*a).clone());
    h.frames(2);
    assert_eq!(h.w.sel_bin, Some(stored), "kept over a new result");
    assert_eq!(h.w.acc_pts.key.map(|k| k.1), Some(stored));
    // The session / screenshot key on a non-channel bin.
    h.w.sel_bin = Some(20);
    h.w.apply_kv("bin", &stored.to_string());
    h.frames(1);
    assert_eq!(h.w.sel_bin, Some(stored));
}

/// O-38 review: the negative branches of keeping a non-channel bin over a new result — another
/// LU, a selected channel that is gone, an old result without channels, another LU across a
/// failed run (`clear_channels`) — all select a channel; the same LU across a failed run and a
/// bin set before any result keep it.
#[test]
fn non_channel_bin_is_dropped_by_another_result() {
    let mut h = test2_window(3.0, None);
    let a = (*h.w.ch.clone().unwrap()).clone();
    let (stored, _) = non_channel_bins(&a);
    let other_lu = |a: &ChannelAnalysis| {
        let mut b = a.clone();
        b.params.lu = 2 * a.params.lu;
        b
    };
    let is_channel = |h: &H| {
        let s = h.w.sel_bin.unwrap();
        assert!(a.channel_bins.contains(&s), "a channel, not {s}");
    };
    // Another LU.
    h.click(h.bin_pos(stored));
    assert_eq!(h.w.sel_bin, Some(stored));
    h.w.set_channels(other_lu(&a));
    h.frames(1);
    assert_ne!(h.w.sel_bin, Some(stored), "another LU");
    is_channel(&h);
    // Back on the test2 LU; a selected channel that is gone.
    h.w.set_channels(a.clone());
    h.frames(2);
    h.click(h.bin_pos(20));
    assert_eq!(h.w.sel_bin, Some(20));
    let mut gone = a.clone();
    gone.channel_bins.retain(|&b| b != 20);
    gone.modulation.retain(|m| m.bin != 20);
    h.w.set_channels(gone);
    h.frames(1);
    assert_ne!(h.w.sel_bin, Some(20), "the channel is gone");
    is_channel(&h);
    // An old result without channels.
    let mut empty = a.clone();
    empty.channel_bins.clear();
    empty.modulation.clear();
    empty.pilots.clear();
    h.w.set_channels(empty);
    h.frames(2);
    h.click(h.bin_pos(stored));
    assert_eq!(h.w.sel_bin, Some(stored));
    h.w.set_channels(a.clone());
    h.frames(1);
    assert_ne!(
        h.w.sel_bin,
        Some(stored),
        "picked while there were no channels"
    );
    is_channel(&h);
    // A failed run in between, then another LU: the LU of the dropped result counts.
    h.frames(1);
    h.click(h.bin_pos(stored));
    assert_eq!(h.w.sel_bin, Some(stored));
    h.w.clear_channels();
    h.frames(1);
    h.w.set_channels(other_lu(&a));
    h.frames(1);
    assert_ne!(h.w.sel_bin, Some(stored), "another LU after a failed run");
    is_channel(&h);
    // A failed run in between, then the same LU: kept.
    h.w.set_channels(a.clone());
    h.frames(2);
    h.click(h.bin_pos(stored));
    h.w.clear_channels();
    h.w.clear_channels();
    h.frames(1);
    h.w.set_channels(a.clone());
    h.frames(1);
    assert_eq!(h.w.sel_bin, Some(stored), "the same LU after a failed run");
    // Before any result (a restored session or a `bin` key): kept.
    let s = Signal::new(
        sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(3.0)),
        6400.0,
        "t2",
    );
    let mut w = OfdmWin::new(2, DocId(1), "t", s, Selection::default());
    w.apply_kv("bin", &stored.to_string());
    w.set_channels(a.clone());
    assert_eq!(w.sel_bin, Some(stored), "set before any result");
}

/// O-38 review: Sync to pilot is disabled on a margin bin of the spectrum (no analysed
/// values), enabled on a stored non-channel bin and on a channel.
#[test]
fn sync_to_pilot_is_disabled_on_a_margin_bin() {
    let mut h = test2_window(3.0, None);
    let a = h.w.ch.clone().unwrap();
    let (stored, margin) = non_channel_bins(&a);
    let disabled = |h: &H| h.disabled.iter().any(|l| l == "Sync to pilot");
    assert!(h.has_button("Sync to pilot"));
    for (b, off) in [(20, false), (stored, false), (margin, true)] {
        h.click(h.bin_pos(b));
        assert_eq!(h.w.sel_bin, Some(b));
        assert_eq!(disabled(&h), off, "bin {b}");
    }
    let generation = h.w.ch_gen;
    let p = h.button("Sync to pilot");
    h.click(p);
    h.wait("no run");
    assert_eq!(
        h.w.ch_gen, generation,
        "a disabled Sync to pilot starts nothing"
    );
    assert_eq!(h.w.sel_bin, Some(margin));
}
