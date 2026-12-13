//! Tests of the OFDM Survey (O-8), the symbol stepping (O-37) and the centring click on the
//! triangle map (O-9), on one OFDM window drawn as the whole screen of a headless egui
//! context, on `sa gen` signals.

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
    let range = h.w.pts_cache.as_ref().unwrap().0.5;
    assert!(range.0 <= 8 && 8 < range.1, "{range:?}");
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
