//! O-40, O-41 (GitHub #35): the matrix channels × symbols — a horizontal drag sets First and Last,
//! the symbol axis zooms (⌥/Alt + wheel) and pans — and "From the start of the selection" of
//! the Channels analysis (the same grid extended backwards).

use super::*;
use egui::{Event, Modifiers, PointerButton};
use std::time::{Duration, Instant};

// ------------------------------------------------------------------ pure mappings

#[test]
fn symbol_under_the_pointer_full_and_zoomed() {
    // Full view: the unzoomed mapping ⌊fx·nsym⌋, clamped to the symbols.
    let full = sym_full(100);
    assert_eq!(full, (0.0, 100.0));
    for (fx, k) in [
        (0.0, 0),
        (0.004, 0),
        (0.5, 50),
        (0.999, 99),
        (1.0, 99),
        (-0.3, 0),
        (1.7, 99),
    ] {
        assert_eq!(matrix_symbol(fx, full, 100), k, "fx {fx}");
    }
    assert_eq!(matrix_symbol(f64::NAN, full, 100), 0);
    // Zoomed on symbols 10…29: the plot's width covers 20 symbols.
    let v = (10.0, 30.0);
    assert_eq!(matrix_symbol(0.0, v, 100), 10);
    assert_eq!(matrix_symbol(0.26, v, 100), 15);
    assert_eq!(matrix_symbol(0.999, v, 100), 29);
    assert_eq!(
        matrix_symbol(1.0, v, 100),
        29,
        "the right edge ends the last shown symbol"
    );
    assert_eq!(matrix_symbol(1.0, (10.0, 18.0), 100), 17);
    assert_eq!(matrix_symbol(1.0, (10.0, 17.5), 100), 17);
    // A fractional view: symbol 10 starts at 0.5 of the plot width.
    let v = (9.5, 10.5);
    assert_eq!(matrix_symbol(0.49, v, 100), 9);
    assert_eq!(matrix_symbol(0.51, v, 100), 10);
    // Centre of a symbol back to its fraction.
    assert!((matrix_x_frac(15.5, (10.0, 30.0)) - 0.275).abs() < 1e-12);
    // nsym 0 does not panic.
    assert_eq!(matrix_symbol(0.5, sym_full(0), 0), 0);
}

#[test]
fn symbol_zoom_keeps_the_pointer_symbol_and_clamps() {
    let zoom = |z: f64| Wheel {
        zoom_x: z,
        ..Wheel::default()
    };
    // ×2 around the middle of 100 symbols: 25…75.
    let v = sym_nav(None, 100, &zoom(2.0), 0.5, 400.0).unwrap();
    assert!(
        (v.0 - 25.0).abs() < 1e-9 && (v.1 - 75.0).abs() < 1e-9,
        "{v:?}"
    );
    // The symbol under the pointer stays under it.
    let at = |v: (f64, f64), a: f64| v.0 + a * (v.1 - v.0);
    let v2 = sym_nav(Some(v), 100, &zoom(3.0), 0.2, 400.0).unwrap();
    assert!((at(v, 0.2) - at(v2, 0.2)).abs() < 1e-9);
    // At least MIN_SYM_SPAN symbols.
    let v3 = sym_nav(Some(v2), 100, &zoom(1e6), 0.5, 400.0).unwrap();
    assert!((v3.1 - v3.0 - MIN_SYM_SPAN).abs() < 1e-9, "{v3:?}");
    // Fewer symbols than that: all of them, i.e. no zoom.
    assert_eq!(sym_nav(None, 5, &zoom(4.0), 0.5, 400.0), None);
    // Zooming out past all symbols: the full view (None).
    assert_eq!(sym_nav(Some(v), 100, &zoom(0.1), 0.5, 400.0), None);
    // Pan: 100 points of a 400-point plot of 50 symbols = 12.5 symbols to the left.
    let p = sym_nav(
        Some((25.0, 75.0)),
        100,
        &Wheel {
            pan: 100.0,
            ..Wheel::default()
        },
        0.5,
        400.0,
    )
    .unwrap();
    assert!(
        (p.0 - 12.5).abs() < 1e-9 && (p.1 - 62.5).abs() < 1e-9,
        "{p:?}"
    );
    // Panned past the start: stops at symbol 0 with the same span.
    let p = sym_nav(
        Some((5.0, 55.0)),
        100,
        &Wheel {
            pan: 1000.0,
            ..Wheel::default()
        },
        0.5,
        400.0,
    )
    .unwrap();
    assert_eq!(p, (0.0, 50.0));
    // Pan of the full view: nothing.
    assert_eq!(
        sym_nav(
            None,
            100,
            &Wheel {
                pan: 50.0,
                ..Wheel::default()
            },
            0.5,
            400.0
        ),
        None
    );
}

#[test]
fn symbol_window_of_a_view() {
    assert_eq!(sym_window((0.0, 100.0), 100), (0, 100));
    assert_eq!(sym_window((10.2, 29.7), 100), (10, 30));
    assert_eq!(sym_window((99.5, 99.6), 100), (99, 100));
    assert_eq!(sym_window((50.0, 50.0), 100), (50, 51));
    assert_eq!(sym_window((-3.0, 500.0), 100), (0, 100));
    assert_eq!(sym_window((0.0, 1.0), 0), (0, 1));
}

#[test]
fn texture_window_with_margin() {
    // Short analyses: one texture of all symbols.
    assert_eq!(tex_window(None, (10.0, 20.0), 1000), (0, 1000));
    let n = 3000;
    assert_eq!(tex_window(None, (0.0, 3000.0), n), (0, 3000));
    // A zoomed view: about 1.5× its span around it, on steps of span/8.
    let w = tex_window(None, (1000.0, 1400.0), n);
    assert!(w.0 <= 1000 && w.1 >= 1400, "{w:?}");
    let width = (w.1 - w.0) as f64;
    assert!((550.0..=700.0).contains(&width), "{w:?}");
    // Panning inside the margin keeps it; leaving it builds another.
    assert_eq!(tex_window(Some(w), (1010.0, 1410.0), n), w);
    let w2 = tex_window(Some(w), (1200.0, 1600.0), n);
    assert_ne!(w2, w);
    assert!(w2.0 <= 1200 && w2.1 >= 1600);
    // Zooming in a little keeps it, more than 2× builds a narrower one.
    assert_eq!(tex_window(Some(w), (1100.0, 1300.0), n), w);
    let w3 = tex_window(Some(w), (1150.0, 1200.0), n);
    assert!(w3.1 - w3.0 < 100, "{w3:?}");
    // At the ends: clamped to the symbols, still holding the view.
    let w4 = tex_window(None, (2900.0, 3000.0), n);
    assert!(w4.0 <= 2900 && w4.1 == 3000, "{w4:?}");
    let w5 = tex_window(None, (0.0, 8.0), n);
    assert!(w5.0 == 0 && w5.1 >= 8, "{w5:?}");
    // Never more symbols than texture columns while the view fits in them (review): the
    // full view's texture is not reused for a 700-symbol view, a 1000-symbol view gets at
    // most MATRIX_COLS symbols.
    let w6 = tex_window(Some((0, 2000)), (600.0, 1300.0), 2000);
    assert!(
        w6.0 <= 600 && w6.1 >= 1300 && w6.1 - w6.0 <= MATRIX_COLS,
        "{w6:?}"
    );
    let w7 = tex_window(None, (0.0, 1000.0), 2000);
    assert!(
        w7.0 == 0 && w7.1 >= 1000 && w7.1 - w7.0 <= MATRIX_COLS,
        "{w7:?}"
    );
    let w8 = tex_window(None, (300.5, 1499.5), 2000);
    assert!(
        w8.0 <= 300 && w8.1 >= 1500 && w8.1 - w8.0 <= MATRIX_COLS + 1,
        "{w8:?}"
    );
    for (a, b) in [
        (0.0, 1200.0),
        (17.3, 917.9),
        (1999.0, 2000.0),
        (1.0, 1201.0),
    ] {
        let w = tex_window(None, (a, b), 2000);
        assert!(
            w.0 as f64 <= a
                && w.1 as f64 >= b
                && w.1 - w.0 <= MATRIX_COLS.max((b - a).ceil() as usize + 1),
            "{a}..{b}: {w:?}"
        );
    }
}

// ------------------------------------------------------------------ UI harness

struct H {
    ctx: egui::Context,
    w: OfdmWin,
    time: f64,
}

impl H {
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

    /// Press at `p`, hold `secs` without moving, release.
    fn long_press(&mut self, p: Pos2, secs: f64) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.button(p, true);
        let steps = (secs / 0.03).ceil() as usize;
        for _ in 0..steps {
            self.frame(vec![Event::PointerMoved(p)]);
        }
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

    /// Screen point of the centre of symbol `k` in the matrix (its current symbol view), at
    /// height fraction `fy` from the top.
    fn sym_pos(&self, k: usize, fy: f32) -> Pos2 {
        let a = self.w.ch.clone().unwrap();
        let r = self.w.ch_rects.matrix;
        let v = self.w.sym_view.unwrap_or(sym_full(a.nsym));
        let x = r.left() + matrix_x_frac(k as f64 + 0.5, v) as f32 * r.width();
        Pos2::new(x, r.top() + fy * r.height())
    }
}

fn channels_window(sel: Selection) -> H {
    let p = sa_gen::OfdmParams::test2().with_duration(4.0);
    let s = Signal::new(sa_gen::ofdm(&p), 6400.0, "t2");
    let mut w = OfdmWin::new(1, DocId(1), "t2", s, sel);
    w.set_auto(Auto::Channels);
    let mut h = H {
        ctx: egui::Context::default(),
        w,
        time: 0.0,
    };
    h.wait("auto chain");
    assert!(h.w.error.is_none(), "{:?}", h.w.error);
    h.w.tab = Tab::Channels;
    h.frames(3);
    h
}

// ------------------------------------------------------------------ drag / click / zoom

/// A horizontal drag sets First and Last (ordered, either direction) and leaves the current
/// symbol and channel; a plain click still selects the symbol and channel and keeps the range.
#[test]
fn drag_sets_first_and_last_click_unchanged() {
    let mut h = channels_window(Selection::default());
    let a = h.w.ch.clone().unwrap();
    assert!(a.nsym > 100, "{}", a.nsym);
    assert!(h.w.ch_rects.matrix.width() > 200.0);
    let cur = h.w.cur_symbol;
    // Drag right to left from symbol 70 to 20: First 20, Last 70.
    h.drag(h.sym_pos(70, 0.5), h.sym_pos(20, 0.5));
    assert_eq!(h.w.const_range(a.nsym), (20, 70));
    assert_eq!(h.w.const_first, Some(20));
    assert_eq!(h.w.const_last, Some(70));
    assert_eq!(
        h.w.cur_symbol, cur,
        "a drag does not move the current symbol"
    );
    assert!(h.w.mx_drag.is_none());
    // Left to right.
    h.drag(h.sym_pos(5, 0.3), h.sym_pos(40, 0.7));
    assert_eq!(h.w.const_range(a.nsym), (5, 40));
    // A drag to beyond the right edge clamps at the last symbol (Last = "end").
    let r = h.w.ch_rects.matrix;
    h.drag(
        h.sym_pos(30, 0.5),
        Pos2::new(r.right() + 80.0, r.center().y),
    );
    assert_eq!(h.w.const_range(a.nsym), (30, a.nsym - 1));
    assert_eq!(h.w.const_last, None);
    // A long press without moving is a click, not a range of one symbol.
    h.long_press(h.sym_pos(44, 0.5), 1.5);
    assert_eq!(h.w.cur_symbol, 44);
    assert_eq!(h.w.const_range(a.nsym), (30, a.nsym - 1));
    // A click selects symbol and channel and keeps First / Last.
    h.click(h.sym_pos(55, 0.5));
    assert_eq!(h.w.cur_symbol, 55);
    assert!(h.w.sel_bin.is_some());
    assert_eq!(h.w.const_range(a.nsym), (30, a.nsym - 1));
}

/// Under a symbol zoom the click and the drag map to the shown symbols; ⌥/Alt + wheel zooms
/// the symbols at the pointer, Zoom: full reset shows them all again.
#[test]
fn zoomed_matrix_maps_clicks_and_drags() {
    let mut h = channels_window(Selection::default());
    let a = h.w.ch.clone().unwrap();
    h.w.sym_view = Some((100.0, 140.0));
    h.frames(2);
    h.click(h.sym_pos(117, 0.5));
    assert_eq!(h.w.cur_symbol, 117);
    h.drag(h.sym_pos(102, 0.5), h.sym_pos(131, 0.5));
    assert_eq!(h.w.const_range(a.nsym), (102, 131));
    // Released past the right edge of an integral view: the last shown symbol.
    h.w.sym_view = Some((100.0, 140.0));
    h.frames(1);
    let r = h.w.ch_rects.matrix;
    h.drag(
        h.sym_pos(110, 0.5),
        Pos2::new(r.right() + 50.0, r.center().y),
    );
    assert_eq!(h.w.const_range(a.nsym), (110, 139));
    // ⌥/Alt + wheel over the matrix zooms the symbols around the pointer's symbol.
    let p = h.sym_pos(120, 0.5);
    let r = h.w.ch_rects.matrix;
    let at = (p.x - r.left()) / r.width();
    let sym_at = |v: (f64, f64)| v.0 + f64::from(at) * (v.1 - v.0);
    let before = h.w.sym_view.unwrap();
    let ch_before = h.w.ch_view;
    let alt = Modifiers {
        alt: true,
        ..Modifiers::NONE
    };
    h.frame(vec![Event::ModifiersChanged(alt)]);
    h.frame(vec![Event::PointerMoved(p)]);
    for _ in 0..4 {
        h.frame(vec![Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: Vec2::new(0.0, 60.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: alt,
        }]);
    }
    h.frames(30);
    h.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
    let after = h.w.sym_view.expect("still zoomed");
    assert!(
        after.1 - after.0 < before.1 - before.0,
        "{before:?} → {after:?}"
    );
    assert!(
        (sym_at(after) - sym_at(before)).abs() < 0.5,
        "{before:?} → {after:?}"
    );
    assert_eq!(h.w.ch_view, ch_before, "⌥/Alt + wheel leaves the channels");
    // Zoom: full reset of the matrix: all symbols again.
    let reset = h.w.ch_rects.matrix_reset.center();
    h.click(reset);
    assert_eq!(h.w.sym_view, None, "reset at {reset:?}, matrix {r:?}");
}

/// The texture of a zoomed long analysis covers only the shown symbols (every symbol drawn).
#[test]
fn zoomed_texture_window() {
    let mut h = channels_window(Selection::default());
    h.w.sym_view = Some((20.0, 60.0));
    h.frames(2);
    let ((_, _, k0, k1), _) = h.w.matrix_tex.as_ref().unwrap();
    let nsym = h.w.ch.as_ref().unwrap().nsym;
    if nsym <= MATRIX_COLS {
        assert_eq!((*k0, *k1), (0, nsym));
    } else {
        assert!(
            *k0 <= 20 && *k1 >= 60 && *k1 - *k0 <= MATRIX_COLS,
            "{k0}..{k1}"
        );
    }
}

// ------------------------------------------------------------------ from the start of the selection

/// test2: LU 80, LG 16, LS 96 at 6400 Hz; useful parts start at 16 + k·96 in the document.
/// The selection starts at sample 1000, the search 2000 samples later: by default symbol 0 is
/// the first symbol after the search start; "From the start of the selection" keeps LU / LG /
/// LS, timing and shift and starts at the first whole symbol after the selection start
/// (useful part at document sample 1072 = 16 + 11·96, FFT window 4 samples before it).
#[test]
fn from_the_start_of_the_selection_extends_the_grid_backwards() {
    let mut p = sa_gen::OfdmParams::test2().with_duration(10.0);
    // A virtual shift ≠ 0 (review): the values must not turn with the start.
    p.offset_hz = 12.3;
    let x = sa_gen::ofdm(&p);
    let sel = Selection::default().with_time(1000, x.len());
    let s = Signal::new(x, 6400.0, "t2");
    let w = OfdmWin::new(1, DocId(1), "t2", s, sel);
    let mut h = H {
        ctx: egui::Context::default(),
        w,
        time: 0.0,
    };
    h.wait("prepare");
    // The Survey slider's positions are quantized: the start of the search near 2000.
    h.w.apply_kv("ct_start", "2000");
    let start = h.w.ct.start;
    assert!(start >= 1000, "search start {start}");
    h.w.set_auto(Auto::Channels);
    h.wait("auto chain");
    let a = h.w.ch.clone().expect("channels");
    assert_eq!(h.w.ct_start, start);
    assert!(a.symbol_starts[0] >= start as f64, "{}", a.symbol_starts[0]);
    let doc = |u: f64| u + 1000.0;
    assert!(
        ((doc(a.symbol_starts[0]) - 16.0).rem_euclid(96.0) - 0.0).abs() < 1.5
            || ((doc(a.symbol_starts[0]) - 16.0).rem_euclid(96.0) - 96.0).abs() < 1.5,
        "grid {}",
        a.symbol_starts[0]
    );
    let p0 = a.params;
    assert!((p0.offset_hz - 12.3).abs() < 0.5, "{p0:?}");
    assert_eq!(p0.phase_origin, start as f64);
    h.w.cur_symbol = 7;
    h.w.const_first = Some(5);
    h.w.const_last = Some(30);
    let k7 = a.symbol_starts[7];
    // Switch the option (as the check box does) and analyse again.
    h.w.ch_from_sel = true;
    h.w.start_channels();
    h.wait("from the selection");
    let b = h.w.ch.clone().expect("channels");
    // Same LU / LG / LS / timing / offset: nothing re-estimated.
    assert_eq!(b.params, p0);
    // Symbol 0: the first whole symbol after the selection start.
    let u0 = b.symbol_starts[0];
    assert!(
        (doc(u0) - 1072.0).abs() < 1.5,
        "first symbol at {}",
        doc(u0)
    );
    assert!(u0 - b.params.backoff >= 0.0);
    assert!(
        u0 - b.params.backoff - b.params.ls < 0.0,
        "a whole symbol was skipped"
    );
    // The same grid: every old symbol is a new one, `d` symbols later.
    let d = ((a.symbol_starts[0] - u0) / p0.ls).round() as usize;
    assert!(d >= start / 96, "{d}");
    for (k, &u) in a
        .symbol_starts
        .iter()
        .enumerate()
        .take(a.nsym.min(b.nsym - d))
    {
        assert!((b.symbol_starts[k + d] - u).abs() < 1e-6, "symbol {k}");
    }
    // The channel values of a common symbol are the same.
    // (With a virtual shift ≠ 0 too: the phase origin stays at the start of the search.)
    for &bin in &a.channel_bins {
        for k in 0..a.nsym.min(b.nsym - d) {
            let (va, vb) = (a.value(k, bin).unwrap(), b.value(k + d, bin).unwrap());
            assert!(
                (va - vb).norm() < 1e-3 * va.norm(),
                "bin {bin} symbol {k}: {va} vs {vb}"
            );
        }
    }
    // The current symbol and First / Last keep their symbols.
    assert_eq!(b.symbol_starts[h.w.cur_symbol], k7);
    assert_eq!(h.w.const_first, Some(5 + d));
    assert_eq!(h.w.const_last, Some(30 + d));
    // Off again: back to the start of the search.
    h.w.ch_from_sel = false;
    h.w.start_channels();
    h.wait("from the search");
    let c = h.w.ch.clone().unwrap();
    assert_eq!(c.symbol_starts[0], a.symbol_starts[0]);
    assert_eq!(h.w.cur_symbol, 7);
}

/// The option is kept in sessions (off in older ones) and set by the screenshot key
/// `from_selection`.
#[test]
fn from_selection_session_and_key() {
    let s = Signal::new(vec![0.0f32; 6400].into(), 6400.0, "s");
    let mut w = OfdmWin::new(1, DocId(1), "s", s.clone(), Selection::default());
    assert!(!w.ch_from_sel);
    w.apply_kv("from_selection", "1");
    assert!(w.ch_from_sel);
    let st = w.session_state();
    let json = serde_json::to_value(&st).unwrap();
    assert_eq!(json["ch_from_sel"], true);
    let mut w2 = OfdmWin::new(2, DocId(1), "s", s.clone(), Selection::default());
    w2.restore_session(&st);
    assert!(w2.ch_from_sel);
    // An older session without the field: off.
    let mut old = json.clone();
    old.as_object_mut().unwrap().remove("ch_from_sel");
    let st_old: OfdmState = serde_json::from_value(old).unwrap();
    w2.restore_session(&st_old);
    assert!(!w2.ch_from_sel);
    w2.apply_kv("from_selection", "0");
    assert!(!w2.ch_from_sel);
}
