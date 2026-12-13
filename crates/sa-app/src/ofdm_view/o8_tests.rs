//! Tests of the OFDM Survey (O-8), the symbol stepping (O-37), the manual channel range
//! (O-38) and the centring click on the triangle map (O-9), on one OFDM window drawn as the
//! whole screen of a headless egui context, on `sa gen` signals.

use super::*;
use egui::{Event, Key, Modifiers, PointerButton};
use sa_core::Samples;
use std::time::{Duration, Instant};

const SR: f64 = 6400.0;

struct H {
    ctx: egui::Context,
    w: OfdmWin,
    time: f64,
    /// Accessibility nodes of the last frame (role, label, rect).
    nodes: Vec<(egui::Role, Option<String>, Rect)>,
}

impl H {
    fn new(w: OfdmWin) -> H {
        H {
            ctx: egui::Context::default(),
            w,
            time: 0.0,
            nodes: Vec::new(),
        }
    }

    fn wait(&mut self, what: &str) {
        let t0 = Instant::now();
        while !self.w.is_settled() {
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
                            // A label's text is its value.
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

    /// `n` presses of `key` in one frame (key repeats after the first) with the pointer at `p`.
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

    fn wheel(&mut self, p: Pos2, unit: egui::MouseWheelUnit, dy: f32, modifiers: Modifiers) {
        self.frame(vec![
            Event::PointerMoved(p),
            Event::MouseWheel {
                unit,
                delta: Vec2::new(0.0, dy),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers,
            },
        ]);
        self.frames(2);
    }

    /// Centre of the (enabled or disabled) button labelled `label` inside `within`.
    fn button_in(&self, label: &str, within: Rect) -> Pos2 {
        self.nodes
            .iter()
            .find(|(r, l, rect)| {
                *r == egui::Role::Button
                    && l.as_deref() == Some(label)
                    && within.expand(2.0).contains(rect.center())
            })
            .map(|n| n.2.center())
            .unwrap_or_else(|| panic!("no button {label} in {within:?}"))
    }

    fn has_label(&self, text: &str) -> bool {
        self.nodes
            .iter()
            .any(|(_, l, _)| l.as_deref().is_some_and(|l| l.contains(text)))
    }
}

/// 1 s of a 1500 Hz preamble tone, then 4 s of the `test2` OFDM (LU 80 / LG 16, 30 channels
/// at 400…2720 Hz) at 6400 Hz.
fn preamble_then_ofdm() -> Signal {
    let tone = sa_gen::tone(SR, 6400, 1500.0, 0.5, 0.0);
    let ofdm = sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(4.0));
    let (Samples::Real(a), Samples::Real(b)) = (tone, ofdm) else {
        panic!("real signals expected");
    };
    let v: Vec<f32> = a.iter().chain(b.iter()).copied().collect();
    Signal::new(Samples::Real(v.into()), SR, "o8")
}

/// Frequency of the strongest bin of the cached survey spectrum.
fn survey_peak(w: &OfdmWin) -> f64 {
    let (_, sp) = w.survey_cache.as_ref().expect("survey spectrum");
    let sp = sp.as_ref().expect("spectrum ok");
    let k = sp
        .db
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    sp.freq(k)
}

/// O-8: the window opens in Survey; the slider (wheel / ◀ ▶) moves the window in LS of MinBr
/// and sets the Find CT start; the spectrum follows it (the tone in the preamble, the band
/// after it); Find CT starts there and switches Survey off; ticking it returns.
#[test]
fn survey_sets_the_find_ct_start() {
    let s = preamble_then_ofdm();
    let mut w = OfdmWin::new(1, DocId(1), "o8", s, Selection::default());
    assert!(w.survey, "Survey is on at open");
    w.ct.min_br = 40.0; // LS_max 160: a window of 40 × 160 = 6400 samples (1 s).
    let mut h = H::new(w);
    h.wait("prepare");
    h.frames(3);
    assert_eq!(h.w.tab, Tab::FindCt);
    let n = h.w.prep.as_ref().unwrap().z.len();
    let lay = SurveyLayout::new(&h.w.ct, SR, n).unwrap();
    assert_eq!((lay.unit, lay.window, lay.total), (160, 6400, n / 160));
    assert!(
        h.has_label(&format!("Total LS {}", n / 160)),
        "Total LS read-out"
    );
    assert_eq!(h.w.ct.start, 0);
    assert!(
        (survey_peak(&h.w) - 1500.0).abs() < 10.0,
        "the preamble tone at 0 s: {}",
        survey_peak(&h.w)
    );
    // The wheel over the slider row: one notch = one LS; trackpad points accumulate.
    let row = h.w.survey_row;
    assert!(row.is_positive(), "survey row drawn");
    h.wheel(
        row.center(),
        egui::MouseWheelUnit::Line,
        -1.0,
        Modifiers::NONE,
    );
    assert_eq!(h.w.ct.start, 160);
    h.wheel(
        row.center(),
        egui::MouseWheelUnit::Point,
        -3.0 * WHEEL_STEP_PT,
        Modifiers::NONE,
    );
    assert_eq!(h.w.ct.start, 4 * 160);
    let fwd = h.button_in("▶", h.w.survey_row);
    h.click(fwd);
    assert_eq!(h.w.ct.start, 5 * 160);
    let back = h.button_in("◀", h.w.survey_row);
    h.click(back);
    h.click(back);
    assert_eq!(h.w.ct.start, 3 * 160);
    // Back past the start clamps at 0.
    for _ in 0..3 {
        h.wheel(
            row.center(),
            egui::MouseWheelUnit::Line,
            2.0,
            Modifiers::NONE,
        );
    }
    assert_eq!(h.w.ct.start, 0);
    // Past the end clamps at the last full window.
    h.wheel(
        row.center(),
        egui::MouseWheelUnit::Line,
        -1000.0,
        Modifiers::NONE,
    );
    for _ in 0..200 {
        h.wheel(
            row.center(),
            egui::MouseWheelUnit::Line,
            -1.0,
            Modifiers::NONE,
        );
    }
    assert_eq!(h.w.ct.start, lay.pos_of(lay.current(lay.max_pos)));
    // To 2 s (LS 80): OFDM only; no tone line, the band.
    h.w.ct.start = lay.pos_of(80);
    h.frames(2);
    let (_, sp) = h.w.survey_cache.as_ref().unwrap();
    let sp = sp.as_ref().unwrap();
    let at = |f: f64| f64::from(sp.db[sp.bin_of(f).round() as usize]);
    assert!(
        at(1500.0) - at(1100.0) < 10.0,
        "no preamble tone at 2 s: {} vs {}",
        at(1500.0),
        at(1100.0)
    );
    assert!(at(1100.0) - at(3000.0) > 12.0, "the OFDM band");
    // Find CT from the slider: Survey off, the search and the triangle start there.
    h.w.start_find_ct();
    assert!(!h.w.survey, "Find CT switches Survey off");
    h.wait("Find CT");
    assert_eq!(h.w.ct_start, 80 * 160);
    assert_eq!(h.w.tri_start, 80 * 160, "the triangle starts at the slider");
    let c = h.w.cand.expect("candidate");
    assert_eq!((c.lu, c.lg), (80, 16));
    // ADP from the same start: the timing in the OFDM after it, the Br of test2.
    h.w.start_adp();
    h.wait("ADP");
    let a = h.w.adp.clone().expect("ADP result");
    assert!(a.timing >= (80 * 160) as f64, "timing {}", a.timing);
    assert!((a.br - SR / 96.0).abs() < 1e-3 * SR / 96.0, "Br {}", a.br);
    h.frames(3);
    assert!(h.w.survey_row.is_positive());
    // Ticking Survey again returns to it, at the same start.
    h.w.survey_row = Rect::NOTHING;
    h.w.survey = true;
    h.frames(2);
    assert!(h.w.survey_row.is_positive(), "survey panel drawn again");
    assert_eq!(h.w.ct.start, 80 * 160);
    // A longer window (more Symbols) moves the start back into the range; so does Find CT and
    // the ct_start key.
    h.w.ct.symbols = 150; // 150 × 160 = 24 000 samples: the last start is n − 24 000.
    h.frames(2);
    let lay = SurveyLayout::new(&h.w.ct, SR, n).unwrap();
    assert_eq!(h.w.ct.start, lay.max_pos.min(80 * 160));
    h.w.ct.symbols = 190;
    h.w.ct.start = n;
    h.w.start_find_ct();
    let lay = SurveyLayout::new(&h.w.ct, SR, n).unwrap();
    assert_eq!(h.w.ct.start, lay.max_pos, "Find CT clamps the start");
    h.wait("Find CT");
    h.w.apply_kv("ct_start", "1e9");
    assert_eq!(h.w.ct.start, lay.max_pos, "the ct_start key is clamped");
}

/// O-9 in the window: with Centre on click a click puts the clicked sample in the middle of
/// the full and of the zoomed triangle map; a drag moves the LU marker without re-centring.
#[test]
fn centre_on_click_in_the_window() {
    let p = sa_gen::OfdmParams::test2().with_duration(4.0);
    let s = Signal::new(sa_gen::ofdm(&p), SR, "t2");
    let mut w = OfdmWin::new(1, DocId(1), "t2", s, Selection::default());
    w.set_auto(Auto::FindCt);
    let mut h = H::new(w);
    h.wait("Find CT");
    assert!(!h.w.survey);
    // Until the triangle map of the current key is drawn.
    let t0 = Instant::now();
    while !(h.w.tri_rect.is_positive()
        && h.w.tri_cache.as_ref().map(|c| c.0) == h.w.tri_key()
        && h.w.tri_cache.as_ref().is_some_and(|c| c.1.is_some()))
    {
        assert!(t0.elapsed() < Duration::from_secs(60), "no triangle map");
        h.frame(Vec::new());
        std::thread::sleep(Duration::from_millis(5));
    }
    h.frames(2);
    let tri = h.w.tri_cache.as_ref().unwrap().1.clone().unwrap();
    let nv = tri.values.len() as f64;
    let r = h.w.tri_rect;
    // Off: a click only moves the marker.
    h.click(Pos2::new(r.left() + r.width() * 0.2, r.center().y));
    assert_eq!(h.w.tri_rot, 0.0);
    // Full view: the clicked sample comes to the middle.
    h.w.tri_follow = true;
    h.click(Pos2::new(r.left() + r.width() * 0.2, r.center().y));
    let m = h.w.marker.unwrap();
    let rel = (m - h.w.tri_rot).rem_euclid(nv);
    assert!((rel - nv / 2.0).abs() <= 1.0, "full view: {rel} of {nv}");
    // Zoomed (0.05 samples/px): the clicked sample is at the centre of the span.
    h.w.tri_spp = Some(0.05);
    h.frames(2);
    let span = f64::from(r.width() * 0.05);
    h.click(Pos2::new(r.left() + r.width() * 0.8, r.center().y));
    let m = h.w.marker.unwrap();
    let v0 = tri.apex - span / 2.0 + h.w.tri_pan;
    let rel = (m - v0).rem_euclid(nv);
    assert!((rel - span / 2.0).abs() <= 0.6, "zoomed: {rel} of {span}");
    // A drag moves the marker but does not re-centre.
    let (pan, rot) = (h.w.tri_pan, h.w.tri_rot);
    let (a, b) = (
        Pos2::new(r.left() + r.width() * 0.3, r.center().y),
        Pos2::new(r.left() + r.width() * 0.6, r.center().y),
    );
    h.time += 1.0;
    h.frame(vec![Event::PointerMoved(a)]);
    h.frame(vec![Event::PointerButton {
        pos: a,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    }]);
    for k in 1..=6 {
        h.frame(vec![Event::PointerMoved(a + (b - a) * (k as f32 / 6.0))]);
    }
    h.frame(vec![Event::PointerButton {
        pos: b,
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    }]);
    h.frames(2);
    assert_eq!(
        (h.w.tri_pan, h.w.tri_rot),
        (pan, rot),
        "a drag does not re-centre"
    );
    let m2 = h.w.marker.unwrap();
    assert!(
        (m2 - m).abs() > 1.0,
        "the drag moved the marker: {m} → {m2}"
    );
}

/// O-8: a window opened with the document's LU / LG (structure known) shows the triangle;
/// the `survey` / `ct_start` screenshot keys set the mode and the start.
#[test]
fn survey_keys_and_prefill() {
    let p = sa_gen::OfdmParams::test2().with_duration(2.0);
    let s = Signal::new(sa_gen::ofdm(&p), SR, "t2");
    let mut w = OfdmWin::new(1, DocId(1), "t2", s.clone(), Selection::default());
    w.prefill(sa_core::OfdmInfo {
        lu: 80,
        lg: 16,
        sr: SR,
        channels: None,
        offset_hz: None,
    });
    let mut h = H::new(w);
    h.wait("prepare");
    assert!(!h.w.survey, "prefilled structure: no survey");
    let mut w = OfdmWin::new(2, DocId(1), "t2", s, Selection::default());
    w.apply_kv("survey", "0");
    w.apply_kv("ct_start", "960");
    assert!(!w.survey);
    assert_eq!(w.ct.start, 960);
    w.apply_kv("survey", "1");
    assert!(w.survey);
}

/// One test2 window with the channel analysis done, on the Channels tab.
fn channels_window() -> H {
    let p = sa_gen::OfdmParams::test2().with_duration(4.0);
    let s = Signal::new(sa_gen::ofdm(&p), SR, "t2");
    let mut w = OfdmWin::new(1, DocId(1), "t2", s, Selection::default());
    w.set_auto(Auto::Channels);
    let mut h = H::new(w);
    h.wait("auto chain");
    h.w.tab = Tab::Channels;
    h.frames(3);
    h
}

/// O-37: ◀ ▶, PgUp / PgDn (key repeats too), the wheel over the stepping group and ⌘/Ctrl +
/// wheel over the constellation move exactly one symbol per step, clamped at both ends;
/// the spectrum and the constellation of the current symbol follow.
#[test]
fn symbol_stepping_moves_one_symbol() {
    let mut h = channels_window();
    let p = h.w.ch_probe().expect("channels");
    let n = p.nsym;
    assert!(n > 20, "{n} symbols");
    assert!(p.symbols.is_positive() && p.constellation.is_positive());
    let tab = p.plot.center();
    h.w.cur_symbol = 5;
    h.frames(2);
    // ◀ ▶ by exactly one.
    let fwd = h.button_in("▶", p.symbols);
    h.click(fwd);
    assert_eq!(h.w.cur_symbol, 6);
    let back = h.button_in("◀", p.symbols);
    h.click(back);
    h.click(back);
    assert_eq!(h.w.cur_symbol, 4);
    assert!(h.has_label("symbol 4 / "), "k / N read-out");
    // The read-out time is the start of the symbol's useful part.
    let a = h.w.ch.clone().unwrap();
    let t = a.symbol_starts[4] / SR;
    assert!(h.has_label(&format!("t = {t:.4} s")), "time read-out {t}");
    // PgDn / PgUp, three presses in one frame = three symbols.
    h.keys(tab, Key::PageDown, 3);
    assert_eq!(h.w.cur_symbol, 7);
    h.keys(tab, Key::PageUp, 1);
    assert_eq!(h.w.cur_symbol, 6);
    // The channel keys still select channels (U-11), not symbols.
    let bin = h.w.sel_bin;
    h.keys(tab, Key::ArrowRight, 1);
    assert_eq!(h.w.cur_symbol, 6);
    assert_ne!(h.w.sel_bin, bin);
    // Wheel over the stepping group: a notch is one symbol, trackpad points accumulate.
    let g = h.w.ch_probe().unwrap().symbols;
    let over = Pos2::new(g.left() + 8.0, g.center().y);
    h.wheel(over, egui::MouseWheelUnit::Line, -1.0, Modifiers::NONE);
    assert_eq!(h.w.cur_symbol, 7);
    h.wheel(
        over,
        egui::MouseWheelUnit::Point,
        0.5 * WHEEL_STEP_PT,
        Modifiers::NONE,
    );
    assert_eq!(h.w.cur_symbol, 7, "half a step is kept");
    h.wheel(
        over,
        egui::MouseWheelUnit::Point,
        0.5 * WHEEL_STEP_PT,
        Modifiers::NONE,
    );
    assert_eq!(h.w.cur_symbol, 6);
    // ⌘/Ctrl + wheel over the constellation; a plain wheel there does nothing.
    let k = h.w.ch_probe().unwrap().constellation.center();
    h.wheel(k, egui::MouseWheelUnit::Line, -1.0, Modifiers::COMMAND);
    assert_eq!(h.w.cur_symbol, 7);
    h.wheel(k, egui::MouseWheelUnit::Line, -1.0, Modifiers::CTRL);
    assert_eq!(h.w.cur_symbol, 8);
    h.wheel(k, egui::MouseWheelUnit::Line, -1.0, Modifiers::NONE);
    assert_eq!(h.w.cur_symbol, 8);
    // The spectrum and the constellation are those of the current symbol.
    h.frames(1);
    assert_eq!(h.w.spec_cache.as_ref().unwrap().0, (h.w.ch_gen, 8));
    // The constellations start at the current symbol until First is set (O-39).
    assert_eq!(h.w.acc_pts.key.unwrap().4, 8);
    // Clamped at both ends (no wrap).
    h.keys(tab, Key::PageUp, 50);
    assert_eq!(h.w.cur_symbol, 0);
    h.wheel(over, egui::MouseWheelUnit::Line, 3.0, Modifiers::NONE);
    assert_eq!(h.w.cur_symbol, 0);
    h.w.cur_symbol = n - 2;
    h.frames(1);
    h.keys(tab, Key::PageDown, 5);
    assert_eq!(h.w.cur_symbol, n - 1);
    let fwd = h.button_in("▶", h.w.ch_probe().unwrap().symbols);
    h.click(fwd);
    assert_eq!(h.w.cur_symbol, n - 1, "▶ at the last symbol");
    // The focused slider: ←/→ step exactly one symbol, PgUp too.
    let slider = h.w.ch_probe().unwrap().slider.expect("slider");
    h.w.cur_symbol = 10;
    h.ctx.memory_mut(|m| m.request_focus(slider));
    h.frames(1);
    h.keys(tab, Key::ArrowRight, 1);
    assert_eq!(h.w.cur_symbol, 11, "the focused slider steps by one");
    h.keys(tab, Key::ArrowLeft, 2);
    assert_eq!(h.w.cur_symbol, 9);
    h.keys(tab, Key::PageUp, 1);
    assert_eq!(h.w.cur_symbol, 8);
}

#[test]
fn step_index_clamps() {
    assert_eq!(step_index(5, 1, 10), 6);
    assert_eq!(step_index(5, -1, 10), 4);
    assert_eq!(step_index(0, -1, 10), 0);
    assert_eq!(step_index(9, 1, 10), 9);
    assert_eq!(step_index(3, -100, 10), 0);
    assert_eq!(step_index(3, 100, 10), 9);
    assert_eq!(step_index(0, 1, 0), 0);
    assert_eq!(step_index(4, 0, 10), 4);
}

/// O-9: the centring click puts the clicked sample in the middle of the full (circular) view
/// or of the zoomed view.
#[test]
fn centre_on_click_puts_the_sample_in_the_middle() {
    // Full view of 96 values: rotation so that sample 10 is at 48.
    let (rot, pan) = centre_on(10.0, 40.0, 96, true);
    assert_eq!(pan, None);
    assert_eq!((10.0 - rot).rem_euclid(96.0), 48.0);
    // Zoomed: v0 = apex − span/2 + pan = i − span/2.
    let (rot, pan) = centre_on(10.0, 40.0, 96, false);
    assert_eq!(rot, 0.0);
    let span = 30.0;
    let v0 = 40.0 - span / 2.0 + pan.unwrap();
    assert_eq!((10.0 - v0).rem_euclid(96.0), span / 2.0);
}

/// Sessions keep Survey, SizeFFT and the centring option; older sessions (without them)
/// load, with Survey on only when no candidate was stored.
#[test]
fn session_keeps_survey_state_and_old_sessions_load() {
    let p = sa_gen::OfdmParams::test2().with_duration(2.0);
    let s = Signal::new(sa_gen::ofdm(&p), SR, "t2");
    let mut w = OfdmWin::new(1, DocId(1), "t2", s.clone(), Selection::default());
    w.survey = false;
    w.survey_fft = 4096;
    w.tri_follow = true;
    w.ct.start = 1234;
    w.ct_start = 1234;
    let st = w.session_state();
    let mut w2 = OfdmWin::new(2, DocId(1), "t2", s.clone(), Selection::default());
    w2.restore_session(&st);
    assert!(!w2.survey);
    assert_eq!(w2.survey_fft, 4096);
    assert!(w2.tri_follow);
    assert_eq!(w2.ct.start, 1234);
    assert_eq!(
        w2.ct_start, 1234,
        "the start of the search the candidate came from"
    );
    // An older session: no survey keys.
    let mut v = serde_json::to_value(&st).unwrap();
    for k in ["survey", "survey_fft", "tri_follow", "ct_start"] {
        v.as_object_mut().unwrap().remove(k);
    }
    let old: OfdmState = serde_json::from_value(v.clone()).expect("old session loads");
    let mut w3 = OfdmWin::new(3, DocId(1), "t2", s.clone(), Selection::default());
    w3.restore_session(&old);
    assert!(w3.survey, "no candidate stored: Survey");
    assert_eq!(w3.survey_fft, DEFAULT_SURVEY_FFT);
    assert!(!w3.tri_follow);
    assert_eq!(w3.ct_start, 0);
    // With a candidate stored: the triangle.
    v["cand"] = serde_json::to_value(CtCandidate {
        am: 0.9,
        sr: SR,
        lu: 80,
        lg: 16,
        ls: 96,
        br: SR / 96.0,
        shift: SR / 80.0,
        k: 0.2,
        apex: 16.0,
        phase: 0.0,
        positive: true,
        symbols: 40,
        ls_frac: 96.0,
    })
    .unwrap();
    let old: OfdmState = serde_json::from_value(v).unwrap();
    let mut w4 = OfdmWin::new(4, DocId(1), "t2", s, Selection::default());
    w4.restore_session(&old);
    assert!(!w4.survey, "a candidate stored: the triangle");
}

// ---------------------------------------------------------------- O-38 channel range

impl H {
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

    /// Screen point of bin `b` in the spectrum (its current zoom / pan).
    fn bin_pos(&self, b: i64) -> Pos2 {
        let a = self.w.ch.clone().unwrap();
        let (v0, v1) = self.w.chan_view(&a);
        let plot = self.w.ch_probe().unwrap().plot;
        let x = plot.left() + ((b as f64 - v0) / (v1 - v0)) as f32 * plot.width();
        Pos2::new(x, plot.center().y)
    }

    fn range_text(&self) -> [String; 3] {
        let a = self.w.ch.clone().unwrap();
        ch_range_text(
            self.w.ch_range.filter(|g| g.lu == a.params.lu).as_ref(),
            a.shift,
            a.params.offset_hz,
        )
    }
}

/// O-38: double-click sets the first line (CH_Up = CH_Down, CH_Sel 1), a click the second;
/// the read-outs follow the lower / higher line in either order; a new double-click starts
/// again; the click still selects the nearest channel; symbol stepping keeps the range.
#[test]
fn channel_range_double_click_then_click() {
    let mut h = channels_window();
    let a = h.w.ch.clone().unwrap();
    let df = a.shift;
    let off = a.params.offset_hz;
    let fq = |b: i64| fmt_freq(b as f64 * df + off, HZ_DEC);
    assert_eq!(
        h.range_text(),
        [
            "CH_Up = 0, Freq = 0",
            "CH_Down = 0, Freq = 0",
            "CH_Sel = 1, dFreqs = 0"
        ]
    );
    // Double-click on bin 10: the first line alone.
    h.double_click(h.bin_pos(10));
    assert_eq!(
        h.w.ch_range,
        Some(ChRange {
            lu: 80,
            first: 10,
            second: None
        })
    );
    assert_eq!(h.range_text()[0], format!("CH_Up = 10, Freq = {}", fq(10)));
    assert_eq!(
        h.range_text()[1],
        format!("CH_Down = 10, Freq = {}", fq(10))
    );
    assert_eq!(h.range_text()[2], "CH_Sel = 1, dFreqs = 0.00");
    // Click on bin 30: the second line; 21 channels, 20 bins apart.
    h.click(h.bin_pos(30));
    assert_eq!(h.w.ch_range.unwrap().second, Some(30));
    assert_eq!(h.w.sel_bin, Some(30), "the click still selects the channel");
    assert_eq!(h.range_text()[0], format!("CH_Up = 30, Freq = {}", fq(30)));
    assert_eq!(
        h.range_text()[1],
        format!("CH_Down = 10, Freq = {}", fq(10))
    );
    assert_eq!(
        h.range_text()[2],
        format!("CH_Sel = 21, dFreqs = {}", fmt_freq(20.0 * df, HZ_DEC))
    );
    // Reversed: the second line below the first.
    h.click(h.bin_pos(6));
    let g = h.w.ch_range.unwrap();
    assert_eq!((g.first, g.second), (10, Some(6)));
    assert_eq!(g.down_up(), (6, 10));
    assert_eq!(
        h.range_text()[2],
        format!("CH_Sel = 5, dFreqs = {}", fmt_freq(4.0 * df, HZ_DEC))
    );
    // Re-selection: a new double-click starts again, then a click.
    h.double_click(h.bin_pos(5));
    assert_eq!(h.w.ch_range.unwrap().second, None);
    assert_eq!(h.w.ch_range.unwrap().first, 5);
    h.click(h.bin_pos(34));
    assert_eq!(h.w.ch_range.unwrap().down_up(), (5, 34));
    assert_eq!(
        h.range_text()[2],
        format!("CH_Sel = 30, dFreqs = {}", fmt_freq(29.0 * df, HZ_DEC)),
        "test2's 30 channels"
    );
    // Symbol stepping keeps it.
    let k = h.w.cur_symbol;
    h.keys(h.w.ch_probe().unwrap().plot.center(), Key::PageDown, 3);
    assert_eq!(h.w.cur_symbol, k + 3);
    assert_eq!(h.w.ch_range.unwrap().down_up(), (5, 34));
    // A double-click on the channel scale still shows all channels and keeps the range.
    h.w.ch_view = Some((10.0, 20.0));
    h.frames(1);
    let sc = h.w.ch_probe().unwrap().scale;
    h.double_click(sc.center());
    assert!(h.w.ch_view.is_none(), "zoom reset");
    assert_eq!(h.w.ch_range.unwrap().down_up(), (5, 34));
}

/// O-38 when zoomed in: the lines go on the bins under the pointer of the zoomed view.
#[test]
fn channel_range_in_a_zoomed_view() {
    let mut h = channels_window();
    h.w.ch_view = Some((14.5, 24.5));
    h.frames(2);
    assert_eq!(h.w.ch_view, Some((14.5, 24.5)));
    h.double_click(h.bin_pos(16));
    h.click(h.bin_pos(23));
    let g = h.w.ch_range.unwrap();
    assert_eq!((g.first, g.second), (16, Some(23)));
    assert_eq!(h.w.ch_view, Some((14.5, 24.5)), "the view stays");
    // Panned: the same bins are elsewhere on screen, the range does not move.
    h.w.ch_view = Some((18.5, 28.5));
    h.frames(2);
    assert_eq!(h.w.ch_range.unwrap(), g);
    h.click(h.bin_pos(27));
    assert_eq!(h.w.ch_range.unwrap().down_up(), (16, 27));
}

/// O-38: another LU clears the range; sessions keep it and older sessions load without it.
#[test]
fn channel_range_session_and_lu_change() {
    let mut h = channels_window();
    h.double_click(h.bin_pos(8));
    h.click(h.bin_pos(12));
    let g = h.w.ch_range.unwrap();
    assert_eq!(g.down_up(), (8, 12));
    let st = h.w.session_state();
    let s = Signal::new(
        sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(2.0)),
        SR,
        "t2",
    );
    let mut w2 = OfdmWin::new(2, DocId(1), "t2", s.clone(), Selection::default());
    w2.restore_session(&st);
    assert_eq!(w2.ch_range, Some(g));
    let mut v = serde_json::to_value(&st).unwrap();
    v.as_object_mut().unwrap().remove("ch_range");
    let old: OfdmState = serde_json::from_value(v).expect("old session loads");
    let mut w3 = OfdmWin::new(3, DocId(1), "t2", s, Selection::default());
    w3.restore_session(&old);
    assert_eq!(w3.ch_range, None);
    // A channel result of the same LU keeps it, another LU clears it.
    let mut a = (*h.w.ch.clone().unwrap()).clone();
    h.w.set_channels(a.clone());
    assert_eq!(h.w.ch_range, Some(g));
    a.params.lu = 160;
    h.w.set_channels(a);
    assert_eq!(h.w.ch_range, None);
}

#[test]
fn channel_range_text_without_offset() {
    // SA's example: bins 9…81 at 37.5 Hz.
    let g = ChRange {
        lu: 256,
        first: 81,
        second: Some(9),
    };
    assert_eq!(
        ch_range_text(Some(&g), 37.5, 0.0),
        [
            "CH_Up = 81, Freq = 3037.50",
            "CH_Down = 9, Freq = 337.50",
            "CH_Sel = 73, dFreqs = 2700.00"
        ]
    );
}

// ---------------------------------------------------------------- O-39 playback

/// Visited symbols of First..=Last with Each / Start+ (the brute-force reference).
fn visited(f: usize, l: usize, each: usize, sp: usize) -> Vec<usize> {
    (f..=l).filter(|k| k % each == sp % each).collect()
}

/// O-31 / O-39: both boxes are drawn side by side with the same size; First / Last clamp and
/// keep their order; the static points are those of First..=Last with Each / Start+.
#[test]
fn two_boxes_and_the_symbol_range() {
    let mut h = channels_window();
    let p = h.w.ch_probe().unwrap();
    let n = p.nsym;
    let (ab, rl) = (h.w.ch_rects.constellation, h.w.ch_rects.constellation_rel);
    assert!(ab.is_positive() && rl.is_positive(), "{ab:?} {rl:?}");
    assert_eq!(ab.size(), rl.size());
    assert!(ab.right() <= rl.left(), "absolute left of relative");
    // Defaults: First = the current symbol, Last = the last one.
    h.w.cur_symbol = 12;
    h.frames(1);
    assert_eq!(h.w.const_range(n), (12, n - 1));
    // Clamp and order.
    h.w.set_const_range(5000, 3, true, n);
    assert_eq!(h.w.const_range(n), (n - 1, n - 1), "First past the end");
    h.w.set_const_range(40, 20, true, n);
    assert_eq!(h.w.const_range(n), (40, 40), "First pushes Last");
    h.w.set_const_range(40, 20, false, n);
    assert_eq!(h.w.const_range(n), (20, 20), "Last pushes First");
    h.w.set_const_range(10, 40, true, n);
    assert_eq!(h.w.const_range(n), (10, 40));
    // The screenshot keys.
    h.w.apply_kv("first", "7");
    h.w.apply_kv("last", "100000");
    assert_eq!(h.w.const_range(n), (7, n - 1));
    h.w.set_const_range(10, 40, true, n);
    // Static points: First..=Last with Each / Start+, in both boxes (the relative one needs
    // the symbol before, present from symbol 1).
    for (each, sp) in [(1, 0), (3, 1), (4, 3), (7, 0)] {
        h.w.each = each;
        h.w.start_plus = sp;
        h.frames(1);
        let want = visited(10, 40, each, sp).len();
        assert_eq!(
            want,
            (41 - 10 - (sp + each - 10 % each) % each).div_ceil(each)
        );
        assert_eq!(h.w.acc_pts.abs.len(), want, "Each {each} Start+ {sp}");
        assert_eq!(
            h.w.acc_pts.rel.len(),
            want,
            "relative, Each {each} Start+ {sp}"
        );
    }
    // The old "All symbols" key: from the first symbol.
    h.w.apply_kv("all_symbols", "1");
    assert_eq!(h.w.const_range(n), (0, n - 1));
    h.w.each = 1;
    h.w.start_plus = 0;
    h.frames(1);
    assert_eq!(h.w.acc_pts.abs.len(), n);
    assert_eq!(
        h.w.acc_pts.rel.len(),
        n - 1,
        "no relative point at symbol 0"
    );
}

/// O-39: Show plays one shown symbol per step at the speed (an injected time step), the
/// points accumulate, the current symbol follows; it stops at Last; Break keeps the points;
/// Show starts again at First; `play_to` gives the state without real time.
#[test]
fn playback_advances_stops_and_breaks() {
    let mut h = channels_window();
    let a = h.w.ch.clone().unwrap();
    let b = h.w.sel_bin.unwrap();
    let n = a.nsym;
    h.w.set_const_range(20, 50, true, n);
    h.w.play_speed = 30.0;
    h.w.press_show();
    assert!(h.w.playing.is_some());
    assert_eq!(h.w.cur_symbol, 20);
    // 0.1 s at 30 sym/s: 3 symbols.
    h.w.advance_play(&a, b, 0.1);
    assert_eq!(h.w.cur_symbol, 23);
    h.w.advance_play(&a, b, 0.05);
    h.w.advance_play(&a, b, 0.05);
    assert_eq!(h.w.cur_symbol, 26, "fractions add up");
    // The points of 20…26 in both boxes (appended).
    let up = h.w.shown.unwrap().1;
    h.w.points_upto(&a, h.w.play_key(&a, b).0, up);
    assert_eq!(h.w.acc_pts.abs.len(), 7);
    assert_eq!(h.w.acc_pts.rel.len(), 7);
    // Break: the points stay over frames.
    h.w.press_break();
    h.frames(3);
    assert!(h.w.playing.is_none());
    assert_eq!(h.w.acc_pts.abs.len(), 7, "Break keeps the points");
    assert_eq!(h.w.cur_symbol, 26);
    // Show again: from First.
    h.w.press_show();
    assert_eq!(h.w.cur_symbol, 20);
    h.frames(1);
    assert_eq!(h.w.acc_pts.abs.len(), 1, "one point at the start");
    // A long step stops at Last; at most MAX_PLAY_STEP symbols per step.
    h.w.play_speed = 500.0;
    h.w.advance_play(&a, b, 1.0);
    assert!(h.w.playing.is_none(), "stopped at Last");
    assert_eq!(h.w.cur_symbol, 50);
    h.frames(1);
    assert_eq!(h.w.acc_pts.abs.len(), 31);
    h.w.set_const_range(0, n - 1, true, n);
    h.w.press_show();
    h.w.advance_play(&a, b, 1.0);
    assert_eq!(h.w.cur_symbol, MAX_PLAY_STEP.min(n - 1), "capped per step");
    // Loop: after Last, First again.
    h.w.set_const_range(20, 25, true, n);
    h.w.play_loop = true;
    h.w.play_speed = 30.0;
    h.w.press_show();
    h.w.advance_play(&a, b, 0.2);
    assert_eq!(h.w.cur_symbol, 20, "20 → 25, then 20 again");
    assert!(h.w.playing.is_some());
    h.w.play_loop = false;
    h.w.press_break();
    // Frames: real (harness) time advances the playback; the app is asked to repaint.
    h.w.set_const_range(0, n - 1, true, n);
    h.w.play_speed = 100.0;
    h.w.press_show();
    h.frames(11);
    let k = h.w.cur_symbol;
    assert!((25..=35).contains(&k), "10 × 0.03 s at 100 sym/s: {k}");
    assert!(h.ctx.has_requested_repaint(), "repaints while playing");
    h.w.press_break();
    // play_to: the state after playing up to symbol 60 (deterministic).
    h.w.set_const_range(30, 90, true, n);
    h.w.apply_kv("play_to", "60");
    h.w.apply_kv("speed", "45");
    h.frames(1);
    assert_eq!(h.w.cur_symbol, 60);
    assert_eq!(h.w.acc_pts.abs.len(), 31);
    assert_eq!(h.w.play_speed, 45.0);
    assert!(h.w.playing.is_none());
}

/// O-32 / O-39: Each 3 / Start+ 1 plays only symbols 1, 4, 7…; a channel change (or Each)
/// during playback starts the accumulation again at First.
#[test]
fn playback_each_start_plus_and_restart() {
    let mut h = channels_window();
    let a = h.w.ch.clone().unwrap();
    let b = h.w.sel_bin.unwrap();
    let n = a.nsym;
    h.w.set_const_range(0, 30, true, n);
    h.w.each = 3;
    h.w.start_plus = 1;
    h.w.play_speed = 10.0;
    h.w.press_show();
    let mut seen = vec![h.w.cur_symbol];
    while h.w.playing.is_some() {
        h.w.advance_play(&a, b, 0.1);
        if seen.last() != Some(&h.w.cur_symbol) {
            seen.push(h.w.cur_symbol);
        }
    }
    assert_eq!(seen, visited(0, 30, 3, 1));
    h.frames(1);
    assert_eq!(h.w.acc_pts.abs.len(), visited(0, 30, 3, 1).len());
    // A channel change during playback: from First again, without a crash.
    h.w.press_show();
    h.w.advance_play(&a, b, 0.5);
    assert_eq!(h.w.cur_symbol, 16);
    let other = *a.channel_bins.iter().find(|&&c| c != b).unwrap();
    h.w.sel_bin = Some(other);
    h.frames(1);
    assert!(h.w.playing.is_some());
    assert_eq!(h.w.shown.unwrap().0.0.1, other);
    assert!(h.w.cur_symbol <= 4, "restarted: {}", h.w.cur_symbol);
    assert!(h.w.acc_pts.abs.len() <= 2);
    // Each during playback: restarts too.
    h.w.each = 2;
    h.w.start_plus = 0;
    h.frames(1);
    assert!(h.w.cur_symbol <= 2, "{}", h.w.cur_symbol);
    h.w.press_break();
    // Stopped, then another Each: the whole range again.
    h.w.each = 1;
    h.frames(1);
    assert!(h.w.shown.is_none());
    assert_eq!(h.w.acc_pts.abs.len(), 31);
}

/// O-39 sessions: First / Last / speed / Loop round-trip; older sessions (with "All symbols"
/// and without the new fields) load.
#[test]
fn playback_session_round_trip() {
    let s = Signal::new(
        sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(2.0)),
        SR,
        "t2",
    );
    let mut w = OfdmWin::new(1, DocId(1), "t2", s.clone(), Selection::default());
    w.const_first = Some(11);
    w.const_last = Some(77);
    w.play_speed = 120.0;
    w.play_loop = true;
    let st = w.session_state();
    let mut w2 = OfdmWin::new(2, DocId(1), "t2", s.clone(), Selection::default());
    w2.restore_session(&st);
    assert_eq!((w2.const_first, w2.const_last), (Some(11), Some(77)));
    assert_eq!(w2.play_speed, 120.0);
    assert!(w2.play_loop);
    // An older session: All symbols on, no new keys.
    let mut v = serde_json::to_value(&st).unwrap();
    let o = v.as_object_mut().unwrap();
    for k in ["const_first", "const_last", "play_speed", "play_loop"] {
        o.remove(k);
    }
    o.insert("const_all".into(), serde_json::Value::Bool(true));
    o.insert("const_span".into(), serde_json::json!(200));
    o.insert("relative".into(), serde_json::Value::Bool(true));
    let old: OfdmState = serde_json::from_value(v).expect("old session loads");
    let mut w3 = OfdmWin::new(3, DocId(1), "t2", s, Selection::default());
    w3.restore_session(&old);
    assert_eq!((w3.const_first, w3.const_last), (Some(0), None));
    assert_eq!(w3.play_speed, DEFAULT_PLAY_SPEED);
    assert!(!w3.play_loop);
}

#[test]
fn next_visited_symbol() {
    assert_eq!(next_visited(0, 1, 0), 0);
    assert_eq!(next_visited(5, 1, 0), 5);
    assert_eq!(next_visited(0, 3, 1), 1);
    assert_eq!(next_visited(2, 3, 1), 4);
    assert_eq!(next_visited(4, 3, 1), 4);
    assert_eq!(next_visited(5, 3, 1), 7);
    assert_eq!(next_visited(10, 4, 3), 11);
    assert_eq!(next_visited(7, 0, 0), 7, "Each 0 acts as 1");
}

/// O-38 review: in a zoomed view without channels, the first click of a double-click selects
/// the nearest channel and scrolls the view to it; the first line still goes on the
/// double-clicked bin (not on the bin now under the same screen x).
#[test]
fn channel_range_double_click_in_a_channel_free_zoom() {
    let mut h = channels_window();
    let a = h.w.ch.clone().unwrap();
    let hi = *a.channel_bins.last().unwrap();
    let full = spectrum_full(&a);
    assert!(
        full.1 > hi as f64 + 3.0,
        "margin bins above the channels: {full:?}"
    );
    // A view of margin bins only (above the highest channel).
    let v = (full.1 - 4.0, full.1);
    h.w.ch_view = Some(v);
    h.frames(2);
    let target = (v.0 + 2.5).round() as i64;
    assert!(target > hi);
    h.double_click(h.bin_pos(target));
    assert_eq!(
        h.w.sel_bin,
        Some(hi),
        "the click selected the nearest channel"
    );
    assert_ne!(h.w.ch_view, Some(v), "and scrolled to it");
    assert_eq!(
        h.w.ch_range.unwrap().first,
        target,
        "the line on the clicked bin"
    );
}

/// O-38 review: a new Find CT result whose first candidate has another LU clears the range;
/// the same LU keeps it.
#[test]
fn channel_range_cleared_by_find_ct_of_another_lu() {
    let mut h = channels_window();
    let g = ChRange {
        lu: 80,
        first: 8,
        second: Some(20),
    };
    h.w.ch_range = Some(g);
    let r = h.w.ct_result.clone().expect("Find CT result");
    assert_eq!(r.candidates[0].lu, 80);
    h.w.set_ct_result(r.clone());
    assert_eq!(h.w.ch_range, Some(g), "the same LU keeps the range");
    let mut other = r;
    other.candidates[0].lu = 64;
    other.candidates[0].lg = 32;
    h.w.set_ct_result(other);
    assert_eq!(h.w.ch_range, None, "another LU clears it");
}

/// O-39 review: the relative box holds v(k)·v*(k−1) of the shown symbols (the same values as
/// the analysis' relative constellation); First follows the current symbol unless First was
/// edited, "current" restores that, editing Last keeps it; the clock pauses off the Channels
/// tab; stopping at Last asks for a repaint.
#[test]
fn playback_values_follow_mode_and_clock() {
    let mut h = channels_window();
    let a = h.w.ch.clone().unwrap();
    let b = h.w.sel_bin.unwrap();
    let n = a.nsym;
    // Relative values for Each 3 / Start+ 2 over 17…60.
    h.w.set_const_range(17, 60, true, n);
    h.w.each = 3;
    h.w.start_plus = 2;
    h.frames(1);
    let want = a.constellation(b, true, 3, 2, Some((17, 61)));
    let got = &h.w.acc_pts.rel;
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).norm() < 1e-4, "{g} vs {w}");
    }
    let want_abs = a.constellation(b, false, 3, 2, Some((17, 61)));
    assert_eq!(h.w.acc_pts.abs.len(), want_abs.len());
    for (g, w) in h.w.acc_pts.abs.iter().zip(&want_abs) {
        assert!((g - w).norm() < 1e-4, "{g} vs {w}");
    }
    h.w.each = 1;
    h.w.start_plus = 0;
    // Follow mode: "current" (const_first = None), then stepping moves First.
    h.w.const_first = None;
    h.w.const_last = None;
    h.w.cur_symbol = 30;
    h.frames(1);
    assert_eq!(h.w.const_range(n).0, 30);
    // Editing only Last keeps following.
    h.w.set_const_range(30, 90, false, n);
    assert_eq!(h.w.const_first, None);
    h.w.cur_symbol = 35;
    assert_eq!(h.w.const_range(n), (35, 90));
    // Last below the current symbol pushes First, which then stays.
    h.w.set_const_range(35, 20, false, n);
    assert_eq!(h.w.const_range(n), (20, 20));
    assert_eq!(h.w.const_first, Some(20));
    // Editing First fixes it.
    h.w.set_const_range(10, 90, true, n);
    h.w.cur_symbol = 50;
    assert_eq!(h.w.const_range(n).0, 10, "a fixed First");
    // Off the Channels tab the clock pauses: no jump on return.
    h.w.play_speed = 100.0;
    h.w.press_show();
    h.frames(3);
    let k = h.w.cur_symbol;
    h.w.tab = Tab::FindCt;
    for _ in 0..30 {
        h.time += 0.5;
        h.frame(Vec::new());
    }
    assert_eq!(h.w.cur_symbol, k, "no playback off the tab");
    assert!(h.w.playing.as_ref().unwrap().t.is_none(), "clock paused");
    h.w.tab = Tab::Channels;
    h.frames(2);
    let k2 = h.w.cur_symbol;
    assert!(k2 >= k && k2 <= k + 4, "resumed without a jump: {k} → {k2}");
    // Reaching Last in a frame stops and asks for a repaint.
    h.w.set_const_range(10, k2 + 2, false, n);
    h.w.press_show();
    h.w.play_speed = 500.0;
    for _ in 0..40 {
        if h.w.playing.is_none() {
            break;
        }
        h.frame(Vec::new());
    }
    assert!(h.w.playing.is_none(), "stopped at Last");
    assert_eq!(h.w.cur_symbol, k2 + 2);
    assert!(
        h.ctx.has_requested_repaint(),
        "a repaint for the final state"
    );
}

/// O-39: while the window is not drawn at all, the playback clock pauses (no jump when it is
/// drawn again).
#[test]
fn playback_pauses_while_the_window_is_not_drawn() {
    let mut h = channels_window();
    let n = h.w.ch.as_ref().unwrap().nsym;
    h.w.set_const_range(0, n - 1, true, n);
    h.w.play_speed = 100.0;
    h.w.press_show();
    h.frames(3);
    let k = h.w.cur_symbol;
    for _ in 0..20 {
        h.time += 0.5;
        let input = egui::RawInput {
            time: Some(h.time),
            ..Default::default()
        };
        h.ctx.run_ui(input, |_| {}).drop_without_applying_deltas();
    }
    h.frames(2);
    let k2 = h.w.cur_symbol;
    assert!(h.w.playing.is_some());
    assert!(k2 >= k && k2 <= k + 4, "resumed without a jump: {k} → {k2}");
}
