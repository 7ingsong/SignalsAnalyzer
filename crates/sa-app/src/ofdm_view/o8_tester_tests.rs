//! Tester's tests of the OFDM Survey (O-8), the symbol stepping (O-37) and the Survey start
//! through ADP / Channels / sessions / screenshot keys, on one OFDM window drawn as the whole
//! screen of a headless egui context, on `sa gen` signals with a non-OFDM lead-in.

use super::*;
use egui::{Event, Key, Modifiers, MouseWheelUnit, PointerButton};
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

    /// `n` presses of `key` (repeats after the first) with `modifiers`, in one frame.
    fn keys_mod(&mut self, p: Pos2, key: Key, n: usize, modifiers: Modifiers) {
        let mut ev = vec![Event::PointerMoved(p)];
        for i in 0..n {
            ev.push(Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: i > 0,
                modifiers,
            });
        }
        self.frame(ev);
        self.frame(vec![Event::Key {
            key,
            physical_key: None,
            pressed: false,
            repeat: false,
            modifiers,
        }]);
        self.frames(1);
    }

    fn keys(&mut self, p: Pos2, key: Key, n: usize) {
        self.keys_mod(p, key, n, Modifiers::NONE);
    }

    /// Wheel events `(unit, delta)` in one frame, pointer at `p`.
    fn wheels(&mut self, p: Pos2, ev: &[(MouseWheelUnit, Vec2)], modifiers: Modifiers) {
        let mut v = vec![Event::PointerMoved(p)];
        for &(unit, delta) in ev {
            v.push(Event::MouseWheel {
                unit,
                delta,
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers,
            });
        }
        self.frame(v);
        self.frames(1);
    }

    fn wheel(&mut self, p: Pos2, unit: MouseWheelUnit, dy: f32, modifiers: Modifiers) {
        self.wheels(p, &[(unit, Vec2::new(0.0, dy))], modifiers);
    }

    fn button_in(&self, label: &str, within: Rect) -> Option<Pos2> {
        self.nodes
            .iter()
            .find(|(r, l, rect)| {
                *r == egui::Role::Button
                    && l.as_deref() == Some(label)
                    && within.expand(2.0).contains(rect.center())
            })
            .map(|n| n.2.center())
    }

    fn has_label(&self, text: &str) -> bool {
        self.nodes
            .iter()
            .any(|(_, l, _)| l.as_deref().is_some_and(|l| l.contains(text)))
    }

    fn label_containing(&self, text: &str) -> Option<String> {
        self.nodes
            .iter()
            .filter_map(|(_, l, _)| l.clone())
            .find(|l| l.contains(text))
    }

    fn focused(&self) -> Option<egui::Id> {
        self.ctx.memory(|m| m.focused())
    }
}

fn concat(a: Samples, b: Samples) -> Samples {
    match (a, b) {
        (Samples::Real(a), Samples::Real(b)) => a
            .iter()
            .chain(b.iter())
            .copied()
            .collect::<Vec<f32>>()
            .into(),
        (Samples::Complex(a), Samples::Complex(b)) => a
            .iter()
            .chain(b.iter())
            .copied()
            .collect::<Vec<Complex32>>()
            .into(),
        _ => panic!("kinds differ"),
    }
}

/// Length of the FSK lead-in, samples (8 s).
const LEAD: usize = 8 * 6400;

/// 8 s of FSK-2 (100 Bd, 1350 / 1850 Hz) then 3 s of the `test2` OFDM, real, 6400 Hz.
fn fsk_then_test2() -> Signal {
    let fsk = sa_gen::fsk(&sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1600.0,
        shift: 500.0,
        levels: 2,
        baud: 100.0,
        len: LEAD,
        amp: 0.35,
        complex: false,
        seed: 5,
    });
    let ofdm = sa_gen::ofdm(&sa_gen::OfdmParams::test2().with_duration(3.0));
    Signal::new(concat(fsk, ofdm), SR, "fsk+t2")
}

/// 6 s of an I/Q FSK-2 (tones −1350 / −850 Hz) then 3 s of test2 as I/Q (channels −15…14
/// around DC).
fn iq_fsk_then_test2() -> Signal {
    let fsk = sa_gen::fsk(&sa_gen::FskParams {
        sample_rate: SR,
        carrier: -1100.0,
        shift: 500.0,
        levels: 2,
        baud: 100.0,
        len: 6 * 6400,
        amp: 0.3,
        complex: true,
        seed: 5,
    });
    let mut p = sa_gen::OfdmParams::test2().with_duration(3.0);
    p.complex = true;
    p.first_bin = -15;
    Signal::new(concat(fsk, sa_gen::ofdm(&p)), SR, "iq")
}

fn open(s: Signal, sel: Selection) -> H {
    let mut w = OfdmWin::new(1, DocId(1), "o8t", s, sel);
    w.ct.min_br = 40.0; // LS_max 160 at 6400: window 40 × 160 = 6400 samples.
    w.ct.max_br = 120.0;
    let mut h = H::new(w);
    h.wait("prepare");
    h.frames(3);
    h
}

fn layout(h: &H) -> SurveyLayout {
    let pr = h.w.prep.as_ref().unwrap();
    SurveyLayout::new(&h.w.ct, pr.sr, pr.z.len()).unwrap()
}

fn peak(sp: &PowerSpectrum) -> f64 {
    let k = sp
        .db
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    sp.freq(k)
}

fn cached_spectrum(w: &OfdmWin) -> PowerSpectrum {
    w.survey_cache
        .as_ref()
        .expect("survey spectrum")
        .1
        .clone()
        .expect("spectrum ok")
}

/// Wheel `n` notches forward over the Survey row in one frame (a burst of events).
fn survey_notches(h: &mut H, n: usize) {
    let c = h.w.survey_row.center();
    let ev: Vec<(MouseWheelUnit, Vec2)> = (0..n)
        .map(|_| (MouseWheelUnit::Line, Vec2::new(0.0, -1.0)))
        .collect();
    h.wheels(c, &ev, Modifiers::NONE);
}

/// Run the Channels analysis of the current `chp` and show the Channels tab.
fn analyze_channels(h: &mut H) {
    h.w.start_channels();
    h.wait("channels");
    h.w.tab = Tab::Channels;
    h.frames(3);
}

/// Workflow (§13 for OFDM): Survey → slider past the FSK lead-in (wheel) → Find CT → ADP →
/// Channels → step symbols → save the session (JSON) → reopen: the same state; Find CT / ADP /
/// Channels again give the same result.
#[test]
fn workflow_survey_to_session_and_back() {
    let s = fsk_then_test2();
    let mut h = open(s.clone(), Selection::default());
    assert!(h.w.survey);
    let lay = layout(&h);
    assert_eq!(lay.unit, 160);
    // In the FSK: the FSK tones (1350 / 1850 Hz) are the strongest lines.
    let p0 = peak(&cached_spectrum(&h.w));
    assert!(
        (p0 - 1350.0).abs() < 30.0 || (p0 - 1850.0).abs() < 30.0,
        "FSK at 0 s: {p0}"
    );
    // 320 notches in one frame = 320 LS: exactly the end of the lead-in.
    survey_notches(&mut h, LEAD / 160);
    assert_eq!(h.w.ct.start, LEAD, "a burst of notches: one LS each");
    assert!(h.has_label("Current LS"));
    let win = h
        .label_containing("Window ")
        .expect("window read-out")
        .to_string();
    assert!(win.starts_with("Window 8.000…9.000 s"), "{win}");
    assert!(h.has_label("from 8.000 s"), "the Find CT start read-out");
    // Find CT from there.
    h.w.start_find_ct();
    assert!(!h.w.survey);
    h.wait("Find CT");
    let c = h.w.cand.expect("candidate");
    assert_eq!((c.lu, c.lg), (80, 16));
    assert_eq!((h.w.ct_start, h.w.tri_start), (LEAD, LEAD));
    h.frames(2);
    assert!(!h.w.survey, "the triangle is shown");
    // ADP from the search start.
    h.w.start_adp();
    h.wait("ADP");
    let a = h.w.adp.clone().unwrap();
    let br = SR / 96.0;
    let rel = (a.br - br).abs() / br;
    eprintln!("workflow ADP Br {} rel {rel:.2e}", a.br);
    assert!(rel < 1e-5, "Br {} ({rel:e})", a.br);
    assert!(a.timing >= LEAD as f64);
    // Channels (where its symbols start: `bug_channels_after_the_survey_start_*`).
    analyze_channels(&mut h);
    let ch = h.w.ch.clone().expect("channels");
    assert!(ch.nsym > 50, "{}", ch.nsym);
    // Step: PgDn × 5, ▶ once.
    let tab = h.w.ch_probe().unwrap().plot.center();
    h.keys(tab, Key::PageDown, 5);
    let fwd = h
        .button_in("▶", h.w.ch_probe().unwrap().symbols)
        .expect("▶");
    h.click(fwd);
    assert_eq!(h.w.cur_symbol, 6);
    let t = ch.symbol_starts[6] / SR;
    assert!(
        h.has_label(&format!("symbol 6 / {}  t = {t:.4} s", ch.nsym)),
        "read-out: {:?}",
        h.label_containing("symbol ")
    );
    // Save (as the session file does: serde_json) and reopen in a new window.
    let st = h.w.session_state();
    let json = serde_json::to_string(&st).unwrap();
    let back: OfdmState = serde_json::from_str(&json).unwrap();
    // The text round trip of serde_json (without `float_roundtrip`) may change an f64 by one
    // ulp (measured: chp.ls 95.99999995605548 → …549); the O-8 / O-37 state is exact.
    assert_eq!(
        (
            back.survey,
            back.survey_fft,
            back.ct,
            back.ct_start,
            back.tri_start,
            back.cur_symbol
        ),
        (
            st.survey,
            st.survey_fft,
            st.ct,
            st.ct_start,
            st.tri_start,
            st.cur_symbol
        )
    );
    let (ls_a, ls_b) = (back.chp.unwrap().ls, st.chp.unwrap().ls);
    assert!((ls_a - ls_b).abs() <= 1e-12 * ls_b);
    let mut w2 = OfdmWin::new(2, DocId(1), "o8t", s, Selection::default());
    w2.restore_session(&back);
    let mut h2 = H::new(w2);
    h2.wait("prepare");
    h2.frames(3);
    assert!(!h2.w.survey, "Survey stays off");
    assert_eq!(h2.w.tab, Tab::Channels);
    assert_eq!(h2.w.ct, h.w.ct, "MinBr/MaxBr/Symbols and the Survey start");
    assert_eq!(h2.w.ct.start, LEAD);
    assert_eq!((h2.w.ct_start, h2.w.tri_start), (LEAD, LEAD));
    assert_eq!(h2.w.cand, h.w.cand);
    // The LU marker: `bug_session_reopen_loses_the_lu_marker`.
    assert_eq!(h2.w.cur_symbol, 6);
    assert_eq!(h2.w.sel_bin, h.w.sel_bin);
    assert_eq!(h2.w.chp, back.chp);
    let mut now = h2.w.session_state();
    now.marker = back.marker;
    assert_eq!(now, back, "nothing else changed by reopening");
    // Analyze again: the same symbols, the same current symbol.
    analyze_channels(&mut h2);
    let ch2 = h2.w.ch.clone().unwrap();
    assert_eq!(ch2.nsym, ch.nsym);
    assert!(
        ch2.symbol_starts
            .iter()
            .zip(&ch.symbol_starts)
            .all(|(a, b)| (a - b).abs() < 1e-6),
        "the same symbols (to the ulp of LS lost in the JSON text)"
    );
    assert_eq!(h2.w.cur_symbol, 6);
    assert!(h2.has_label(&format!("symbol 6 / {}", ch.nsym)));
    // ADP again from the restored start: the same Br.
    h2.w.start_adp();
    h2.wait("ADP 2");
    assert_eq!(h2.w.adp.as_ref().unwrap().br, a.br);
    // Ticking Survey in the reopened window returns to the saved start.
    h2.w.tab = Tab::FindCt;
    h2.w.survey = true;
    h2.frames(2);
    assert!(h2.w.survey_row.is_positive());
    assert_eq!(h2.w.ct.start, LEAD);
}

/// An older session (none of survey / survey_fft / tri_follow / ct_start, a non-zero
/// `ct.start` and a candidate) loads: the triangle (no Survey), the default SizeFFT; an
/// invalid SizeFFT falls back to the default; `"survey": null` is "not stored".
#[test]
fn old_session_without_the_new_keys() {
    let s = fsk_then_test2();
    let mut w = OfdmWin::new(1, DocId(1), "o8t", s.clone(), Selection::default());
    w.cand = Some(CtCandidate {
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
    });
    w.ct.start = 5000;
    let mut v = serde_json::to_value(w.session_state()).unwrap();
    for k in ["survey", "survey_fft", "tri_follow", "ct_start"] {
        assert!(v.as_object_mut().unwrap().remove(k).is_some(), "{k}");
    }
    let old: OfdmState = serde_json::from_value(v.clone()).unwrap();
    let mut w2 = OfdmWin::new(2, DocId(1), "o8t", s.clone(), Selection::default());
    w2.restore_session(&old);
    let mut h = H::new(w2);
    h.wait("prepare");
    h.frames(3);
    assert!(!h.w.survey);
    assert_eq!(h.w.survey_fft, DEFAULT_SURVEY_FFT);
    assert_eq!(h.w.ct.start, 5000);
    assert_eq!(h.w.ct_start, 0);
    assert_eq!(h.w.cand.map(|c| (c.lu, c.lg)), Some((80, 16)));
    // Invalid SizeFFT, survey null.
    v["survey_fft"] = serde_json::json!(1000);
    v["survey"] = serde_json::Value::Null;
    v["cand"] = serde_json::Value::Null;
    let st: OfdmState = serde_json::from_value(v).unwrap();
    let mut w3 = OfdmWin::new(3, DocId(1), "o8t", s, Selection::default());
    w3.restore_session(&st);
    assert_eq!(w3.survey_fft, DEFAULT_SURVEY_FFT);
    assert!(w3.survey, "no candidate: Survey");
}

/// A fragment shorter than one window: one position (the window shortened), the wheel and
/// ▶ do nothing, the spectrum is drawn; Find CT then runs without a panic.
#[test]
fn fragment_shorter_than_one_window() {
    let p = sa_gen::OfdmParams::test2().with_duration(0.5);
    let s = Signal::new(sa_gen::ofdm(&p), SR, "short");
    // Default MinBr 10 Bd: LS_max 640, window 40 × 640 = 25 600 > 3168 samples.
    let mut h = H::new(OfdmWin::new(1, DocId(1), "short", s, Selection::default()));
    h.wait("prepare");
    h.frames(3);
    let lay = layout(&h);
    assert_eq!(lay.max_pos, 0);
    assert!(h.has_label("(shortened)"), "the shortened window is marked");
    assert!(h.has_label(&format!("Total LS {}", lay.total)));
    assert!(h.w.survey_cache.as_ref().unwrap().1.is_ok());
    survey_notches(&mut h, 5);
    assert_eq!(h.w.ct.start, 0);
    if let Some(fwd) = h.button_in("▶", h.w.survey_row) {
        h.click(fwd);
    }
    assert_eq!(h.w.ct.start, 0);
    h.w.start_find_ct();
    h.wait("Find CT");
    h.frames(2);
    // Very short (2 samples) and a single-sample fragment: no panic while drawing.
    for n in [1usize, 2, 40] {
        let s = Signal::new(Samples::Real(vec![0.1f32; n].into()), SR, "tiny");
        let mut h = H::new(OfdmWin::new(1, DocId(1), "tiny", s, Selection::default()));
        h.wait("prepare");
        h.frames(3);
        h.w.start_find_ct();
        h.wait("Find CT");
        h.frames(2);
    }
}

/// The slider at its last position (by a long wheel burst): the whole window at the end of
/// the fragment; Find CT and ADP from there measure test2.
#[test]
fn slider_at_the_last_position() {
    let mut h = open(fsk_then_test2(), Selection::default());
    let lay = layout(&h);
    let last = lay.current(lay.max_pos);
    survey_notches(&mut h, last + 50);
    assert_eq!(h.w.ct.start, lay.pos_of(last));
    let n = h.w.prep.as_ref().unwrap().z.len();
    assert!(h.w.ct.start + lay.window <= n);
    assert!(
        h.button_in("▶", h.w.survey_row).is_some(),
        "▶ shown (disabled)"
    );
    assert!(!h.has_label("(shortened)"));
    h.w.start_find_ct();
    h.wait("Find CT");
    let c = h.w.cand.expect("candidate at the end");
    assert_eq!((c.lu, c.lg), (80, 16));
    h.w.start_adp();
    h.wait("ADP");
    match (&h.w.adp, &h.w.error) {
        (Some(a), _) => {
            let rel = (a.br - SR / 96.0).abs() / (SR / 96.0);
            eprintln!("ADP at the last position: Br {} rel {rel:.2e}", a.br);
            assert!(rel < 1e-4, "Br {}", a.br);
        }
        (None, e) => panic!("ADP at the last position failed: {e:?}"),
    }
}

/// Symbols / MinBr / MaxBr changed after the slider was set: the start (samples) stays where
/// it was while the window fits, else it is moved back to the last position; Total LS and the
/// wheel step follow the new unit; "LS in samples" uses LS max as the unit.
#[test]
fn search_range_changes_after_setting_the_slider() {
    let mut h = open(fsk_then_test2(), Selection::default());
    let n = h.w.prep.as_ref().unwrap().z.len();
    survey_notches(&mut h, 100);
    assert_eq!(h.w.ct.start, 16_000);
    // MaxBr only changes LS_min: no move.
    h.w.ct.max_br = 200.0;
    h.frames(2);
    assert_eq!(h.w.ct.start, 16_000);
    // MinBr 20: unit 320; the start in samples is kept (Current LS 50).
    h.w.ct.min_br = 20.0;
    h.frames(2);
    let lay = layout(&h);
    assert_eq!(lay.unit, 320);
    assert_eq!(h.w.ct.start, 16_000);
    assert_eq!(lay.current(h.w.ct.start), 50);
    assert!(h.has_label(&format!("Total LS {}", n / 320)));
    survey_notches(&mut h, 1);
    assert_eq!(h.w.ct.start, 51 * 320);
    // MinBr 30: unit 214 (ceil 6400/30); 16 320 is not a multiple; one notch → the next LS.
    h.w.ct.min_br = 30.0;
    h.frames(2);
    let lay = layout(&h);
    assert_eq!(lay.unit, 214);
    assert_eq!(h.w.ct.start, 51 * 320, "kept");
    survey_notches(&mut h, 1);
    assert_eq!(h.w.ct.start, (16_320 / 214 + 1) * 214);
    // Symbols up so that the window no longer fits after the start: back to the last start.
    h.w.ct.min_br = 40.0;
    h.w.ct.symbols = 400; // 400 × 160 = 64 000 > n − 16 000
    h.frames(2);
    let lay = layout(&h);
    assert_eq!(h.w.ct.start, lay.max_pos);
    assert!(h.w.ct.start + lay.window <= n);
    // Symbols down again: the start stays (it was clamped, not remembered).
    h.w.ct.symbols = 40;
    h.frames(2);
    assert_eq!(h.w.ct.start, lay.max_pos);
    // "LS in samples": LS 60…200 → unit 200.
    h.w.ls_in_samples = true;
    h.w.ct.ls_range = Some((60, 200));
    h.frames(2);
    let lay = layout(&h);
    assert_eq!(lay.unit, 200);
    assert!(h.has_label(&format!("Total LS {}", n / 200)));
    h.w.ct.start = 0;
    h.frames(1);
    survey_notches(&mut h, LEAD / 200);
    assert_eq!(h.w.ct.start, LEAD);
    h.w.start_find_ct();
    h.wait("Find CT (LS in samples)");
    assert_eq!(h.w.cand.map(|c| (c.lu, c.lg)), Some((80, 16)));
    // Back to MinBr / MaxBr: the range is cleared.
    h.w.ls_in_samples = false;
    h.w.survey = true;
    h.frames(2);
    assert_eq!(h.w.ct.ls_range, None);
    assert_eq!(layout(&h).unit, 160);
}

/// An I/Q record: the Survey spectrum is two-sided (the lead-in FSK tones at −1350 / −850
/// Hz); Find CT and ADP from the slider after the FSK measure test2.
#[test]
fn iq_record() {
    let mut h = open(iq_fsk_then_test2(), Selection::default());
    let sp = cached_spectrum(&h.w);
    assert_eq!(sp.kind, sa_core::SignalKind::Complex);
    let f = peak(&sp);
    assert!(
        (f + 1350.0).abs() < 30.0 || (f + 850.0).abs() < 30.0,
        "the FSK tones are at negative frequencies: {f}"
    );
    survey_notches(&mut h, 6 * 6400 / 160);
    assert_eq!(h.w.ct.start, 6 * 6400);
    let sp = cached_spectrum(&h.w);
    let at = |f: f64| f64::from(sp.db[sp.bin_of(f).round() as usize]);
    assert!(at(-500.0) - at(2000.0) > 12.0, "the OFDM band around DC");
    h.w.start_find_ct();
    h.wait("Find CT");
    assert_eq!(h.w.cand.map(|c| (c.lu, c.lg)), Some((80, 16)));
    h.w.start_adp();
    h.wait("ADP");
    let a = h.w.adp.clone().unwrap();
    let rel = (a.br - SR / 96.0).abs() / (SR / 96.0);
    eprintln!("I/Q ADP Br {} rel {rel:.2e}", a.br);
    assert!(rel < 1e-5, "Br {}", a.br);
}

/// An H band and a V selection: positions are fragment samples, the read-outs and the
/// spectrum are in document time (the selection starts at 2 s).
#[test]
fn h_band_and_v_selection() {
    let s = fsk_then_test2();
    let sel = Selection::default()
        .with_time(2 * 6400, s.info.len)
        .with_freq(300.0, 2800.0);
    let mut h = open(s, sel);
    let pr = h.w.prep.clone().unwrap();
    assert_eq!((pr.start, pr.band), (2 * 6400, Some((300.0, 2800.0))));
    assert!(h.has_label("from 2.000 s"));
    // 6 s of FSK remain in the fragment: 240 LS.
    survey_notches(&mut h, 240);
    assert_eq!(h.w.ct.start, 6 * 6400);
    assert!(h.has_label("from 8.000 s"), "document time");
    let key = h.w.survey_cache.as_ref().unwrap().0;
    assert_eq!(key.1, (LEAD, LEAD + 6400), "document range of the window");
    h.w.start_find_ct();
    h.wait("Find CT");
    assert_eq!(h.w.cand.map(|c| (c.lu, c.lg)), Some((80, 16)));
    h.w.start_adp();
    h.wait("ADP");
    let a = h.w.adp.clone().unwrap();
    assert!((a.br - SR / 96.0).abs() / (SR / 96.0) < 1e-5, "Br {}", a.br);
    analyze_channels(&mut h);
    let ch = h.w.ch.clone().unwrap();
    // The read-out time is in the document (selection start added).
    let t = (pr.start as f64 + ch.symbol_starts[0]) / SR;
    assert!(t >= 2.0, "{t}");
    assert!(
        h.has_label(&format!("symbol 0 / {}  t = {t:.4} s", ch.nsym)),
        "{:?}",
        h.label_containing("symbol ")
    );
}

/// A window with ADP done (from the Survey start in the OFDM after the FSK), Channels
/// analysed on `max_symbols` symbols.
fn stepped_window(max_symbols: usize) -> H {
    let mut h = open(fsk_then_test2(), Selection::default());
    h.w.ct.start = LEAD;
    h.w.start_find_ct();
    h.wait("Find CT");
    h.w.start_adp();
    h.wait("ADP");
    let mut p = h.w.chp.unwrap();
    p.max_symbols = max_symbols;
    h.w.chp = Some(p);
    analyze_channels(&mut h);
    h
}

/// N = 2 (the fewest an analysis gives): ◀ ▶ / keys / wheel clamp to 0…1. N = 1 (an analysis
/// cut to one symbol): the read-out "symbol 0 / 1", everything stays at 0. N = 0
/// (step_symbol on an empty analysis) stays at 0.
#[test]
fn stepping_with_two_one_or_no_symbol() {
    let mut h = stepped_window(2);
    let p = h.w.ch_probe().unwrap();
    assert_eq!(p.nsym, 2);
    let tab = p.plot.center();
    let g = p.symbols;
    let over = Pos2::new(g.left() + 8.0, g.center().y);
    h.keys(tab, Key::PageDown, 5);
    assert_eq!(h.w.cur_symbol, 1);
    assert!(
        h.has_label("symbol 1 / 2"),
        "{:?}",
        h.label_containing("symbol ")
    );
    h.wheel(over, MouseWheelUnit::Line, 1.0, Modifiers::NONE);
    assert_eq!(h.w.cur_symbol, 0);
    h.wheel(over, MouseWheelUnit::Line, 1.0, Modifiers::NONE);
    assert_eq!(h.w.cur_symbol, 0);
    // N = 1.
    let mut a = (*h.w.ch.clone().unwrap()).clone();
    a.nsym = 1;
    a.symbol_starts.truncate(1);
    h.w.set_channels(a.clone());
    h.frames(2);
    let p = h.w.ch_probe().unwrap();
    assert_eq!(p.nsym, 1);
    assert!(
        h.has_label("symbol 0 / 1"),
        "{:?}",
        h.label_containing("symbol ")
    );
    h.keys(tab, Key::PageDown, 3);
    h.keys(tab, Key::PageUp, 3);
    assert_eq!(h.w.cur_symbol, 0);
    h.wheel(over, MouseWheelUnit::Line, -1.0, Modifiers::NONE);
    h.wheel(
        p.constellation.center(),
        MouseWheelUnit::Line,
        -1.0,
        Modifiers::COMMAND,
    );
    if let Some(b) = h.button_in("▶", p.symbols) {
        h.click(b);
    }
    assert_eq!(h.w.cur_symbol, 0);
    // A symbol beyond the analysis (the `symbol` key) is clamped by the slider.
    h.w.cur_symbol = 7;
    h.frames(2);
    assert_eq!(h.w.cur_symbol, 0, "clamped to the one symbol");
    // N = 0.
    a.nsym = 0;
    h.w.step_symbol(&a, 1);
    assert_eq!(h.w.cur_symbol, 0);
    h.w.step_symbol(&a, -1);
    assert_eq!(h.w.cur_symbol, 0);
}

/// BUG (O-8 workflow): after Survey → Find CT → ADP from a start past a lead-in, the Channels
/// analysis (ChannelParams::from_adp → analyze_channels) folds the ADP timing back to the
/// first symbol of the **fragment**: its symbols start in the lead-in (≈ 47 samples), and the
/// first 200 symbols that the channel occupancy is measured on are all FSK. Expected: the
/// Channels symbols start at the search start (as the triangle map and ADP do), or at least
/// the channels found are those of the OFDM.
#[test]
fn bug_channels_after_the_survey_start_analyse_the_lead_in() {
    let h = stepped_window(2000);
    let ch = h.w.ch.clone().unwrap();
    eprintln!(
        "channels: first symbol at {:.1} (search start {}), {} symbols, {} channels {:?}",
        ch.symbol_starts[0],
        h.w.ct_start,
        ch.nsym,
        ch.channel_bins.len(),
        ch.channel_bins
    );
    assert_eq!(h.w.ct_start, LEAD);
    assert!(
        ch.symbol_starts[0] + ch.params.ls >= LEAD as f64,
        "the first Channels symbol ({:.1}) is in the lead-in (search start {LEAD})",
        ch.symbol_starts[0]
    );
    assert_eq!(
        ch.channel_bins,
        (5..35).collect::<Vec<i64>>(),
        "test2 bins 5…34"
    );
}

/// Key-repeat burst, trackpad scrolling (points accumulate, reversal, horizontal swipe, Page
/// units), modifiers held, focus in a text field, the channel keys.
#[test]
fn stepping_input_edge_cases() {
    let mut h = stepped_window(200);
    let p = h.w.ch_probe().unwrap();
    let n = p.nsym;
    assert!(n > 100, "{n}");
    let tab = p.plot.center();
    let g = p.symbols;
    let over = Pos2::new(g.left() + 8.0, g.center().y);
    // A burst of 40 PgDn (1 press + 39 repeats) in one frame: 40 symbols exactly; two more
    // bursts spread over frames.
    h.keys(tab, Key::PageDown, 40);
    assert_eq!(h.w.cur_symbol, 40);
    h.keys(tab, Key::PageDown, 7);
    h.keys(tab, Key::PageUp, 12);
    assert_eq!(h.w.cur_symbol, 35);
    // Trackpad: 7 × 13 pt = 91 pt = 2 steps (11 pt kept), one event per frame.
    for _ in 0..7 {
        h.wheel(over, MouseWheelUnit::Point, -13.0, Modifiers::NONE);
    }
    assert_eq!(h.w.cur_symbol, 37);
    // Reversal: −26 pt against 11 pt kept: no step.
    h.wheel(over, MouseWheelUnit::Point, 13.0, Modifiers::NONE);
    h.wheel(over, MouseWheelUnit::Point, 13.0, Modifiers::NONE);
    assert_eq!(h.w.cur_symbol, 37);
    // Many small events in one frame (a fast swipe): 10 × 12 pt = 120 pt back.
    let ev: Vec<(MouseWheelUnit, Vec2)> = (0..10)
        .map(|_| (MouseWheelUnit::Point, Vec2::new(0.0, 12.0)))
        .collect();
    h.wheels(over, &ev, Modifiers::NONE);
    let after = h.w.cur_symbol;
    assert!(
        (33..=35).contains(&after),
        "120 pt back with ±1 step of residue: {after}"
    );
    // A horizontal swipe to the left: forward, 2 × 40 pt.
    h.w.cur_symbol = 20;
    h.w.sym_wheel = 0.0;
    h.frames(1);
    h.wheels(
        over,
        &[(MouseWheelUnit::Point, Vec2::new(-2.0 * WHEEL_STEP_PT, 3.0))],
        Modifiers::NONE,
    );
    assert_eq!(h.w.cur_symbol, 22, "swipe left = forward");
    // A page scroll is one step.
    h.wheel(over, MouseWheelUnit::Page, -1.0, Modifiers::NONE);
    assert_eq!(h.w.cur_symbol, 23);
    // A wheel elsewhere (over the spectrum) does not step.
    h.wheel(tab, MouseWheelUnit::Line, -1.0, Modifiers::NONE);
    assert_eq!(h.w.cur_symbol, 23);
    // Modifiers: Shift / Alt / ⌘ / Ctrl + PgDn do not step.
    for m in [
        Modifiers::SHIFT,
        Modifiers::ALT,
        Modifiers::COMMAND,
        Modifiers::CTRL,
    ] {
        h.keys_mod(tab, Key::PageDown, 1, m);
        assert_eq!(h.w.cur_symbol, 23, "{m:?} + PgDn");
    }
    // Alt + wheel over the constellation: no step; ⌘ + Shift + wheel: one.
    let k = h.w.ch_probe().unwrap().constellation.center();
    h.wheel(k, MouseWheelUnit::Line, -1.0, Modifiers::ALT);
    assert_eq!(h.w.cur_symbol, 23);
    h.wheel(
        k,
        MouseWheelUnit::Line,
        -1.0,
        Modifiers::COMMAND | Modifiers::SHIFT,
    );
    assert_eq!(h.w.cur_symbol, 24);
    // ⌘ + trackpad over the constellation: points accumulate there too.
    h.w.sym_wheel = 0.0;
    for _ in 0..4 {
        h.wheel(k, MouseWheelUnit::Point, -20.0, Modifiers::COMMAND);
    }
    assert_eq!(h.w.cur_symbol, 26);
    // The channel keys still select channels and leave the symbol.
    let bins = h.w.ch_probe().unwrap().bins;
    h.keys(tab, Key::Home, 1);
    assert_eq!(h.w.sel_bin, bins.first().copied());
    h.keys(tab, Key::End, 1);
    assert_eq!(h.w.sel_bin, bins.last().copied());
    h.keys(tab, Key::ArrowLeft, 2);
    assert_eq!(h.w.sel_bin, bins.get(bins.len() - 3).copied());
    assert_eq!(h.w.cur_symbol, 26, "channel keys do not step symbols");
    let bin = h.w.sel_bin;
    h.keys(tab, Key::PageDown, 1);
    assert_eq!(
        (h.w.cur_symbol, h.w.sel_bin),
        (27, bin),
        "PgDn keeps the channel"
    );
    // Focus in a text field (a DragValue in edit mode): PgDn and ← go to the field.
    let spin = h
        .nodes
        .iter()
        .find(|(r, _, rect)| *r == egui::Role::SpinButton && rect.top() > g.top() - 400.0)
        .map(|n| n.2.center())
        .expect("a DragValue on the Channels tab");
    h.click(spin);
    let f = h.focused();
    assert!(f.is_some(), "the DragValue is being edited");
    assert_ne!(f, h.w.ch_probe().unwrap().slider);
    h.keys(tab, Key::PageDown, 1);
    assert_eq!(h.w.cur_symbol, 27, "PgDn with a text field focused");
    h.keys(tab, Key::ArrowLeft, 1);
    assert_eq!(h.w.sel_bin, bin, "← with a text field focused");
    // Escape leaves the field: PgDn steps again.
    h.keys(tab, Key::Escape, 1);
    h.ctx.memory_mut(|m| {
        if let Some(id) = m.focused() {
            m.surrender_focus(id);
        }
    });
    h.frames(1);
    h.keys(tab, Key::PageDown, 1);
    assert_eq!(h.w.cur_symbol, 28);
    // The focused Symbol slider: PgDn still steps, → steps one symbol.
    let slider = h.w.ch_probe().unwrap().slider.unwrap();
    h.ctx.memory_mut(|m| m.request_focus(slider));
    h.frames(1);
    h.keys(tab, Key::PageDown, 3);
    assert_eq!(h.w.cur_symbol, 31);
    h.keys(tab, Key::ArrowRight, 3);
    assert_eq!(
        h.w.cur_symbol, 34,
        "→ on the focused slider: one symbol per press"
    );
    assert_eq!(
        h.w.sel_bin, bin,
        "→ on the focused slider leaves the channel"
    );
}

/// Screenshot keys (`--demod`, applied right after the window opens, before the signal is
/// prepared): survey, ct_start (clamped, negative / bad values → 0), the auto chain from that
/// start.
#[test]
fn screenshot_keys() {
    let s = fsk_then_test2();
    let mut w = OfdmWin::new(1, DocId(1), "o8t", s.clone(), Selection::default());
    for (k, v) in [
        ("min_br", "40"),
        ("max_br", "120"),
        ("ct_start", "51200"),
        ("auto", "channels"),
        ("tab", "channels"),
    ] {
        w.apply_kv(k, v);
    }
    let mut h = H::new(w);
    h.wait("auto chain");
    h.frames(3);
    assert!(!h.w.survey, "Find CT switched Survey off");
    assert_eq!((h.w.ct_start, h.w.tri_start), (LEAD, LEAD));
    assert_eq!(h.w.cand.map(|c| (c.lu, c.lg)), Some((80, 16)));
    let a = h.w.adp.clone().unwrap();
    assert!((a.br - SR / 96.0).abs() / (SR / 96.0) < 1e-5, "Br {}", a.br);
    assert!(h.w.ch.is_some());
    assert!(h.has_label("symbol 0 / "));
    // survey=1 + ct_start (Survey screenshot at a start): no Find CT, the window there.
    let mut w = OfdmWin::new(2, DocId(1), "o8t", s.clone(), Selection::default());
    w.apply_kv("min_br", "40");
    w.apply_kv("survey", "1");
    w.apply_kv("ct_start", "12800");
    let mut h = H::new(w);
    h.wait("prepare");
    h.frames(3);
    assert!(h.w.survey && h.w.ct_result.is_none());
    assert_eq!(h.w.ct.start, 12_800);
    assert!(h.has_label("from 2.000 s"));
    // Applied after the preparation: clamped at once.
    h.w.apply_kv("ct_start", "1e12");
    assert_eq!(h.w.ct.start, layout(&h).max_pos);
    h.w.apply_kv("ct_start", "-50");
    assert_eq!(h.w.ct.start, 0);
    h.w.apply_kv("ct_start", "abc");
    assert_eq!(h.w.ct.start, 0);
    h.w.apply_kv("survey", "0");
    assert!(!h.w.survey);
    // A huge ct_start before the preparation, then auto=findct: clamped when Find CT starts.
    let mut w = OfdmWin::new(3, DocId(1), "o8t", s, Selection::default());
    w.apply_kv("min_br", "40");
    w.apply_kv("ct_start", "99999999");
    w.apply_kv("auto", "findct");
    let mut h = H::new(w);
    h.wait("Find CT");
    let lay = layout(&h);
    assert_eq!(h.w.ct_start, lay.max_pos);
    assert_eq!(h.w.cand.map(|c| (c.lu, c.lg)), Some((80, 16)));
}

/// BUG (E-5, pre-existing since M7.3, met in the O-8 workflow): a session reopened in a new
/// window loses the LU marker. `restore_session` sets the marker only when a candidate is
/// already selected, which it never is in a window whose signal is still being prepared (the
/// session loader opens the window and restores at once); `apply_prefill` then selects the
/// stored candidate and puts the marker at `apex − LG/4` (12.0 here instead of the stored
/// 11.5625 that ADP set).
#[test]
fn bug_session_reopen_loses_the_lu_marker() {
    let s = fsk_then_test2();
    let mut h = open(s.clone(), Selection::default());
    h.w.ct.start = LEAD;
    h.w.start_find_ct();
    h.wait("Find CT");
    h.w.start_adp();
    h.wait("ADP");
    h.w.marker = Some(7.25);
    let st = h.w.session_state();
    let mut w2 = OfdmWin::new(2, DocId(1), "o8t", s, Selection::default());
    w2.restore_session(&st);
    let mut h2 = H::new(w2);
    h2.wait("prepare");
    h2.frames(2);
    assert_eq!(h2.w.cand, st.cand);
    assert_eq!(h2.w.marker, Some(7.25), "the stored LU marker");
}
