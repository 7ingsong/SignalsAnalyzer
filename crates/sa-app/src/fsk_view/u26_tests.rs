//! U-26: the input filter group of the FSK-2 / MFSK dem (SA 6.2.1.4): `RRC` + value combo,
//! α; `▶F` filters the dem's input (the phase-detector output) as a cancellable job and the
//! dem re-demodulates; `↺` returns to the initial input. Driven through the whole window
//! (`FskWin::ui`) with noisy MFSK from `sa_gen` sent through the phase detector as in the
//! app.

use super::*;
use eframe::egui::accesskit;
use sa_analysis::ops::{OpKind, Operation};
use std::time::{Duration, Instant};

const WIN: Rect = Rect {
    min: Pos2::new(10.0, 10.0),
    max: Pos2::new(710.0, 470.0),
};

/// A noisy `levels`-ary FSK after the phase detector (no Br known: no automatic LPF, the
/// discriminator noise stays), with its source symbols and samples per symbol.
struct Gen {
    sig: Signal,
    params: SignalParams,
    src: Vec<u32>,
    sps: f64,
    br: f64,
}

fn make_sig(levels: u32, br: f64, shift: f64, secs: f64, snr: f64, seed: u64) -> Gen {
    let sr = 48_000.0;
    let p = sa_gen::FskParams {
        sample_rate: sr,
        carrier: 6000.0,
        shift,
        levels,
        baud: br,
        len: (secs * sr) as usize,
        amp: 0.5,
        complex: false,
        seed,
    };
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), snr, seed + 100);
    let tones: Vec<f64> = (0..levels).map(|s| sa_gen::fsk_tone(&p, s)).collect();
    let sig = Signal::new(x, sr, "mfsk");
    let band = (tones[0] - shift, tones[tones.len() - 1] + shift);
    let sel = Selection::default().with_freq(band.0, band.1);
    let d = Operation::new(OpKind::PhaseDetector)
        .apply(&sig, &sel, &SignalParams::default(), &sa_dsp::no_progress)
        .expect("phase detector");
    Gen {
        sig: d.signal,
        params: d.params,
        src: sa_gen::fsk_symbols(&p),
        sps: sr / br,
        br,
    }
}

/// The dem on `g` with Br typed in and the markers on the outer tones' quantiles.
fn win(g: &Gen, levels: u32) -> FskWin {
    let mut w = FskWin::new(
        5,
        DocId(1),
        "mfsk",
        g.sig.clone(),
        Selection::default(),
        &g.params,
        &Shared::default(),
        levels,
        None,
    );
    w.params.br = g.br;
    w
}

/// Symbol error rate against the source (aligned by the instants).
fn ser(r: &FskDemodResult, src: &[u32], sps: f64) -> f64 {
    let (mut err, mut n) = (0usize, 0usize);
    for (&t, &s) in r.instants.iter().zip(&r.symbols) {
        let k = (t / sps - 0.5).round() as usize;
        if k < 2 || k + 2 >= src.len() {
            continue;
        }
        n += 1;
        if src[k] != s {
            err += 1;
        }
    }
    err as f64 / n.max(1) as f64
}

/// Spread of the level-display clouds: per level, the median distance of the point values
/// decided as that level from their median (robust to the discriminator's clicks), averaged
/// over the levels.
fn spread(r: &FskDemodResult) -> f64 {
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let levels = r.lines.len();
    let mut sum = 0.0;
    for l in 0..levels {
        let mut v: Vec<f64> = r
            .values
            .iter()
            .zip(&r.symbols)
            .filter(|&(_, &s)| s as usize == l)
            .map(|(&x, _)| f64::from(x))
            .collect();
        assert!(v.len() > 10, "level {l} has values");
        let m = median(&mut v);
        let mut d: Vec<f64> = v.iter().map(|x| (x - m).abs()).collect();
        sum += median(&mut d);
    }
    sum / levels as f64
}

struct Rig {
    ctx: egui::Context,
    time: f64,
    upd: Option<accesskit::TreeUpdate>,
}

impl Rig {
    fn new() -> Rig {
        Rig {
            ctx: egui::Context::default(),
            time: 0.0,
            upd: None,
        }
    }

    fn frame(&mut self, w: &mut FskWin, events: Vec<egui::Event>) {
        self.time += 0.05;
        self.ctx.enable_accesskit();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1000.0))),
            time: Some(self.time),
            events,
            focused: true,
            ..Default::default()
        };
        let (sp, sel) = (SignalParams::default(), Selection::default());
        let mut out = self.ctx.run_ui(input, |ui| {
            let mut c = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(WIN)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
            );
            w.ui(&mut c, &sp, &sel);
        });
        self.upd = out.platform_output.accesskit_update.take();
        out.drop_without_applying_deltas();
    }

    fn settle(&mut self, w: &mut FskWin) {
        let t0 = Instant::now();
        loop {
            self.frame(w, Vec::new());
            if w.is_settled() {
                self.frame(w, Vec::new());
                if w.is_settled() {
                    return;
                }
            }
            assert!(
                t0.elapsed() < Duration::from_secs(60),
                "window did not settle"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// The button labelled `label`: (rect, enabled).
    fn button(&self, label: &str) -> (Rect, bool) {
        let upd = self.upd.as_ref().expect("accesskit update");
        upd.nodes
            .iter()
            .find_map(|(_, n)| {
                (n.role() == accesskit::Role::Button && n.label() == Some(label)).then(|| {
                    let b = n.bounds().expect("bounds");
                    (
                        Rect::from_min_max(
                            Pos2::new(b.x0 as f32, b.y0 as f32),
                            Pos2::new(b.x1 as f32, b.y1 as f32),
                        ),
                        !n.is_disabled(),
                    )
                })
            })
            .unwrap_or_else(|| panic!("no button {label}"))
    }

    /// Whether a button labelled `label` is drawn.
    fn has_button(&self, label: &str) -> bool {
        let upd = self.upd.as_ref().expect("accesskit update");
        upd.nodes
            .iter()
            .any(|(_, n)| n.role() == accesskit::Role::Button && n.label() == Some(label))
    }

    /// Enabled state of the nodes with `role` whose value / numeric value matches.
    fn nodes(
        &self,
        role: accesskit::Role,
        pick: &dyn Fn(&accesskit::Node) -> bool,
    ) -> Vec<(Rect, bool)> {
        let upd = self.upd.as_ref().expect("accesskit update");
        upd.nodes
            .iter()
            .filter(|(_, n)| n.role() == role && pick(n))
            .map(|(_, n)| {
                let b = n.bounds().expect("bounds");
                (
                    Rect::from_min_max(
                        Pos2::new(b.x0 as f32, b.y0 as f32),
                        Pos2::new(b.x1 as f32, b.y1 as f32),
                    ),
                    !n.is_disabled(),
                )
            })
            .collect()
    }

    fn key(&mut self, w: &mut FskWin, key: egui::Key, modifiers: egui::Modifiers) {
        for pressed in [true, false] {
            self.frame(
                w,
                vec![egui::Event::Key {
                    key,
                    physical_key: None,
                    pressed,
                    repeat: false,
                    modifiers,
                }],
            );
        }
    }

    fn click_at(&mut self, w: &mut FskWin, p: Pos2) {
        let ev = |pressed| egui::Event::PointerButton {
            pos: p,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        self.frame(w, vec![egui::Event::PointerMoved(p)]);
        self.frame(w, vec![ev(true)]);
        self.frame(w, vec![ev(false)]);
    }

    fn click(&mut self, w: &mut FskWin, label: &str) {
        let (r, en) = self.button(label);
        assert!(en, "{label} disabled");
        let p = r.center();
        let ev = |pressed| egui::Event::PointerButton {
            pos: p,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        self.frame(w, vec![egui::Event::PointerMoved(p)]);
        self.frame(w, vec![ev(true)]);
        self.frame(w, vec![ev(false)]);
    }
}

fn result(w: &FskWin) -> Arc<FskDemodResult> {
    w.result.clone().expect("a result")
}

/// ▶F on the dem's window `w` (on `g`) with the filter of the controls; returns the SER and
/// cloud spread after it and checks the panel and ↺.
fn run_f(rig: &mut Rig, w: &mut FskWin, g: &Gen, rrc: bool, label: &str) -> (f64, f64) {
    w.set_filter_controls(rrc, g.br, 0.5);
    rig.click(w, "▶F");
    rig.settle(w);
    assert_eq!(w.filtered().map(|f| f.label()).as_deref(), Some(label));
    assert!(
        w.header().contains(&format!("\nFilter: {label}\n")),
        "{}",
        w.header()
    );
    assert!(rig.button("↺").1);
    let r = result(w);
    (ser(&r, &g.src, g.sps), spread(&r))
}

/// The workflow: the dem on a noisy MFSK-4 (discriminator noise, no LPF) → ▶F with the LPF
/// (cut-off = Br): the dem re-demodulates the filtered input, the level clouds get narrower
/// and the symbol errors fewer; the text panel names the filter. (The RRC is a matched filter
/// for RRC-shaped symbols: on the rectangular frequency steps of a 4-level FSK its narrower
/// band, −3 dB at Br/2, leaves inter-symbol interference across the close levels, so it is
/// checked on FSK-2 below.)
#[test]
fn lpf_lowers_mfsk_spread_and_errors() {
    let g = make_sig(4, 600.0, 600.0, 1.0, 3.0, 11);
    let mut w = win(&g, 4);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    let r0 = result(&w);
    let (ser0, sp0) = (ser(&r0, &g.src, g.sps), spread(&r0));
    assert!(ser0 > 0.05, "the unfiltered input has errors: {ser0}");
    assert!(w.filtered().is_none());
    assert!(!w.header().contains("Filter:"));
    // ↺ is disabled without a filter; ▶F is enabled.
    assert!(!rig.button("↺").1);
    assert!(rig.button("▶F").1);
    let (s1, sp1) = run_f(&mut rig, &mut w, &g, false, "LPF 600.00 Hz");
    eprintln!("MFSK-4 LPF: SER {ser0:.4} → {s1:.4}, spread {sp0:.1} → {sp1:.1} Hz");
    assert!(s1 < 0.2 * ser0, "SER {ser0} → {s1}");
    assert!(sp1 < 0.5 * sp0, "spread {sp0} → {sp1}");
}

/// FSK-2 in noise: ▶F with the LPF and then with the RRC (Br, α 0.5) both lower the errors
/// and the cloud spread; the second ▶F replaced the first (the input is the RRC of the
/// initial input, not of the LPF output); ↺ restores the initial input and its result
/// exactly.
#[test]
fn rrc_and_lpf_lower_fsk2_errors_and_back_restores() {
    let g = make_sig(2, 600.0, 600.0, 1.0, -3.0, 12);
    let mut w = win(&g, 2);
    // Point-sampled decisions: SA's auto phase at the exact Br with the default integrate-and-
    // dump has only 0.3 % errors here, too few to measure the filters against (7 % without).
    w.params.integrate = 0.0;
    w.integrate_set = true;
    let mut rig = Rig::new();
    rig.settle(&mut w);
    let r0 = result(&w);
    let (ser0, sp0) = (ser(&r0, &g.src, g.sps), spread(&r0));
    assert!(ser0 > 0.01, "the unfiltered input has errors: {ser0}");
    for (rrc, label) in [(false, "LPF 600.00 Hz"), (true, "RRC Br 600.00, α 0.50")] {
        let (s1, sp1) = run_f(&mut rig, &mut w, &g, rrc, label);
        eprintln!("FSK-2 {label}: SER {ser0:.4} → {s1:.4}, spread {sp0:.1} → {sp1:.1} Hz");
        assert!(s1 < 0.5 * ser0, "{label}: SER {ser0} → {s1}");
        assert!(sp1 < 0.7 * sp0, "{label}: spread {sp0} → {sp1}");
    }
    let direct = fsk::filter_input(
        &g.sig,
        &Selection::default(),
        &InputFilter::Rrc {
            br: 600.0,
            alpha: 0.5,
        },
        &sa_dsp::no_progress,
    )
    .unwrap();
    assert_eq!(direct.offset, 0);
    assert_eq!(w.signal.samples, direct.signal.samples, "not cumulative");

    rig.click(&mut w, "↺");
    rig.settle(&mut w);
    assert!(w.filtered().is_none());
    assert_eq!(w.signal.samples, g.sig.samples);
    assert_eq!(
        result(&w).symbols,
        r0.symbols,
        "↺ restores the initial result"
    );
    assert!(!w.header().contains("Filter:"));
    assert!(!rig.button("↺").1);
}

/// The same FSK-2 at the default integrate-and-dump (0.5 symbol) and SA's auto phase at the
/// exact Br: few errors to begin with, so ▶F (LPF, then RRC) must narrow the level clouds by
/// at least 30 % and not raise the errors (one symbol of slack: 2 → 3 errors in 600 with the
/// LPF is noise).
#[test]
fn filters_at_default_integrate_narrow_clouds_without_more_errors() {
    let g = make_sig(2, 600.0, 600.0, 1.0, -3.0, 12);
    let mut w = win(&g, 2);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    assert_eq!(w.params.integrate, demod::DEFAULT_INTEGRATE_FSK2);
    let r0 = result(&w);
    let (ser0, sp0) = (ser(&r0, &g.src, g.sps), spread(&r0));
    // One symbol, with a margin for the aligned count `ser` divides by.
    let slack = 1.5 / r0.symbols.len() as f64;
    for (rrc, label) in [(false, "LPF 600.00 Hz"), (true, "RRC Br 600.00, α 0.50")] {
        let (s1, sp1) = run_f(&mut rig, &mut w, &g, rrc, label);
        eprintln!("FSK-2 I&D 0.5 {label}: SER {ser0:.4} → {s1:.4}, spread {sp0:.1} → {sp1:.1} Hz");
        assert!(sp1 <= 0.7 * sp0, "{label}: spread {sp0} → {sp1}");
        assert!(s1 <= ser0 + slack, "{label}: SER {ser0} → {s1}");
    }
}

/// An RRC Br below the filter's limit (16 symbols in 65 537 taps: 48 kHz / 4096 ≈ 11.7 Bd) is
/// refused with the WF's message; nothing runs and the input stays. LPF / RRC values out of
/// range are refused too.
#[test]
fn rrc_below_the_limit_is_refused() {
    let g = make_sig(2, 600.0, 600.0, 0.2, 10.0, 2);
    let mut w = win(&g, 2);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    w.set_filter_controls(true, 8.0, 0.5);
    rig.click(&mut w, "▶F");
    assert!(!w.filter_running());
    let m = w.filter_message().expect("a message").to_string();
    assert!(m.starts_with("Br too low for this sample rate"), "{m}");
    assert!(w.filtered().is_none());
    assert_eq!(w.signal.samples, g.sig.samples);
    rig.settle(&mut w);
    // Below SA's 5 Hz floor / above 0.49·Fd (LPF).
    w.set_filter_controls(true, 2.0, 0.5);
    w.run_filter();
    assert!(w.filter_message().unwrap().contains("5 Hz"));
    w.set_filter_controls(false, 30_000.0, 0.5);
    w.run_filter();
    assert!(w.filter_message().unwrap().starts_with("LPF cut-off"));
    // The LPF's top is 0.49·Fd (where the IIR clamps): 23 600 Hz at 48 kHz is refused,
    // 23 520 accepted (the label is the cut-off used).
    w.set_filter_controls(false, 23_600.0, 0.5);
    w.run_filter();
    assert_eq!(
        w.filter_message(),
        Some("LPF cut-off must be 1 Hz … 0.49·Fd (23520.00 Hz)")
    );
    w.set_filter_controls(false, 23_520.0, 0.5);
    w.run_filter();
    assert!(w.filter_message().is_none());
    rig.settle(&mut w);
    assert_eq!(w.filtered(), Some(InputFilter::Lpf { cutoff: 23_520.0 }));
    // A valid one clears the message.
    w.set_filter_controls(false, 600.0, 0.5);
    w.run_filter();
    assert!(w.filter_message().is_none());
    rig.settle(&mut w);
    assert!(w.filtered().is_some());
}

/// The value combo clamps typed values to the filter's range, the RRC check box switches
/// the meaning and α follows; the default value is the dem's Br at open.
#[test]
fn controls_default_to_br_and_clamp() {
    let g = make_sig(2, 600.0, 600.0, 0.2, 10.0, 3);
    let mut p = g.params;
    p.set_baud_rate(Some(600.0), sa_core::ParamSource::Adp);
    let mut shared = Shared::default();
    shared.set_br(600.0);
    let w = FskWin::new(
        1,
        DocId(1),
        "t",
        g.sig.clone(),
        Selection::default(),
        &p,
        &shared,
        2,
        None,
    );
    assert_eq!(
        w.filter_controls(),
        InputFilter::Lpf { cutoff: 600.0 },
        "unchecked RRC, value = the dem's Br"
    );
    let mut w = w;
    w.filter_rrc = true;
    assert_eq!(
        w.filter_controls(),
        InputFilter::Rrc {
            br: 600.0,
            alpha: 0.5
        }
    );
}

/// Settings and the filtered state are saved in sessions: a restored window filters its
/// input again before demodulating (same result as the original); an older session (no
/// filter fields) loads unfiltered with the value = Br.
#[test]
fn session_round_trip_and_old_sessions() {
    let g = make_sig(4, 600.0, 600.0, 0.5, 3.0, 4);
    let mut w = win(&g, 4);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    w.set_filter_controls(true, 600.0, 0.35);
    w.run_filter();
    rig.settle(&mut w);
    let st = w.session_state();
    let json = serde_json::to_value(&st).unwrap();
    let back: FskState = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(back, st);

    let mut w2 = win(&g, 4);
    w2.restore_session(&back);
    assert!(w2.filter_running(), "the filter runs again first");
    rig.settle(&mut w2);
    assert_eq!(
        w2.filtered(),
        Some(InputFilter::Rrc {
            br: 600.0,
            alpha: 0.35
        })
    );
    assert_eq!(w2.filter_controls(), w.filter_controls());
    assert_eq!(w2.signal.samples, w.signal.samples);
    assert_eq!(result(&w2).symbols, result(&w).symbols);
    assert!(w2.header().contains("Filter: RRC Br 600.00, α 0.35"));

    // Older session: the new keys are missing.
    let mut old = json;
    for k in ["filter_rrc", "filter_value", "filter_value_set", "filtered"] {
        old.as_object_mut().unwrap().remove(k);
    }
    let old: FskState = serde_json::from_value(old).expect("an older session loads");
    let mut w3 = win(&g, 4);
    w3.restore_session(&old);
    rig.settle(&mut w3);
    assert!(w3.filtered().is_none());
    assert_eq!(w3.filter_controls(), InputFilter::Lpf { cutoff: 600.0 });
    assert_eq!(w3.signal.samples, g.sig.samples);

    // A filtered window restored with an unfiltered state goes back to the initial input.
    let mut st4 = w.session_state();
    st4.filtered = None;
    w.restore_session(&st4);
    rig.settle(&mut w);
    assert!(w.filtered().is_none());
    assert_eq!(w.signal.samples, g.sig.samples);
}

/// The filter job is cancellable: ↺ stops it (the input stays, a message says so; SA's lower
/// bar has no stop button, so there is no ■), and the job's own cancellation is reported; the
/// demodulation waits for a running filter. A long record (8 M samples) and the longest RRC (α 0.05 → 65 537
/// taps), so the job is still running when it is stopped; the dem's own demodulation is
/// switched off (`dirty = false`) to keep the test light.
#[test]
fn filter_job_cancellation() {
    let sr = 48_000.0;
    let s = Signal::new(sa_gen::white_noise(8_000_000, 100.0, false, 1), sr, "n");
    let mut w = FskWin::new(
        1,
        DocId(1),
        "n",
        s.clone(),
        Selection::default(),
        &SignalParams::default(),
        &Shared::default(),
        2,
        Some((-100.0, 100.0)),
    );
    w.dirty = false;
    w.set_filter_controls(true, 50.0, 0.05);
    let mut rig = Rig::new();
    w.run_filter();
    assert!(w.filter_running());
    rig.frame(&mut w, Vec::new());
    assert!(w.filter_running(), "still running");
    assert!(!rig.has_button("■"), "no stop button (as in SA)");
    assert!(!rig.button("▶F").1, "▶F disabled while the filter runs");
    assert!(rig.button("↺").1, "↺ enabled while the filter runs");
    rig.click(&mut w, "↺");
    assert!(!w.filter_running());
    assert_eq!(w.filter_message(), Some("Input filter stopped"));
    assert!(w.filtered().is_none());
    assert_eq!(w.signal.samples, s.samples);
    assert!(w.job.is_none(), "nothing demodulated");
    // ▶F again: the message goes; ↺ by the method stops it the same way.
    w.run_filter();
    assert!(w.filter_running());
    assert!(w.filter_message().is_none());
    w.reset_filter();
    assert!(!w.filter_running());
    assert_eq!(w.filter_message(), Some("Input filter stopped"));

    // The job's own cancellation (outcome Cancelled) is reported.
    w.run_filter();
    if let Some((_, h)) = &w.filt_job {
        h.cancel();
    }
    let t0 = Instant::now();
    while w.filter_running() {
        w.poll();
        assert!(t0.elapsed() < Duration::from_secs(30), "job did not stop");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(w.filtered().is_none());
    assert_eq!(w.filter_message(), Some("Input filter stopped"));
}

/// An I/Q input is not filtered (the dem does not demodulate it either).
#[test]
fn iq_input_has_no_filter() {
    let s = Signal::new(sa_gen::complex_tone(8000.0, 8000, 100.0, 1.0), 8000.0, "iq");
    let mut w = FskWin::new(
        1,
        DocId(1),
        "iq",
        s,
        Selection::default(),
        &SignalParams::default(),
        &Shared::default(),
        2,
        Some((-1.0, 1.0)),
    );
    let mut rig = Rig::new();
    rig.frame(&mut w, Vec::new());
    rig.frame(&mut w, Vec::new());
    assert!(!rig.button("▶F").1);
    // The whole filter group is greyed: check box, value field, α slider.
    let rrc = rig.nodes(accesskit::Role::CheckBox, &|n| n.label() == Some("RRC"));
    assert_eq!(rrc.len(), 1);
    assert!(!rrc[0].1, "RRC check box disabled for I/Q");
    let v = rig.nodes(accesskit::Role::TextInput, &|n| n.value() == Some("33.33"));
    assert_eq!(v.len(), 1, "the value field (default Br 33.33)");
    assert!(!v[0].1, "value field disabled for I/Q");
    let a = rig.nodes(accesskit::Role::Slider, &|n| {
        n.numeric_value().is_some_and(|v| (v - 0.5).abs() < 1e-9)
    });
    assert!(a.iter().all(|x| !x.1), "α disabled for I/Q");
    // A click on the check box does nothing.
    rig.click_at(&mut w, rrc[0].0.center());
    assert!(!w.filter_rrc);
    w.run_filter();
    assert!(!w.filter_running());
    assert!(w.filter_message().is_some());
}

/// Switching the RRC check box re-clamps the value to the new mode's range: an RRC Br of
/// 24 kHz (48 kHz input) becomes the LPF's top 0.49·Fd, an LPF cut-off of 2 Hz becomes the RRC's 5 Hz floor.
#[test]
fn rrc_box_reclamps_the_value() {
    let g = make_sig(2, 600.0, 600.0, 0.2, 10.0, 9);
    let mut w = win(&g, 2);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    let box_at = |rig: &Rig| {
        let b = rig.nodes(accesskit::Role::CheckBox, &|n| n.label() == Some("RRC"));
        assert_eq!(b.len(), 1);
        assert!(b[0].1);
        b[0].0.center()
    };
    w.set_filter_controls(true, 24_000.0, 0.5);
    rig.frame(&mut w, Vec::new());
    let p = box_at(&rig);
    rig.click_at(&mut w, p);
    assert!(!w.filter_rrc);
    assert_eq!(w.filter_value, 23_520.0, "LPF top 0.49·Fd");
    w.set_filter_controls(false, 2.0, 0.5);
    rig.frame(&mut w, Vec::new());
    rig.click_at(&mut w, p);
    assert!(w.filter_rrc);
    assert_eq!(w.filter_value, 5.0, "RRC floor");
    // A value inside both ranges is kept.
    w.set_filter_controls(true, 600.0, 0.5);
    rig.click_at(&mut w, p);
    assert_eq!(w.filter_value, 600.0);
}

/// With a V fragment, ▶F keeps only the filtered fragment plus margin (no full-length copy):
/// the dem's result equals the demodulation of the whole record with that piece filtered, and
/// the trace and level displays (record indices) draw from the crop.
#[test]
fn v_fragment_keeps_only_the_crop() {
    let g = make_sig(2, 600.0, 600.0, 2.0, -3.0, 13);
    let sel = Selection::default().with_time(30_000, 70_000);
    let mut w = FskWin::new(
        5,
        DocId(1),
        "mfsk",
        g.sig.clone(),
        sel,
        &g.params,
        &Shared::default(),
        2,
        None,
    );
    w.params.br = g.br;
    let mut rig = Rig::new();
    rig.settle(&mut w);
    w.set_filter_controls(true, 600.0, 0.5);
    w.run_filter();
    rig.settle(&mut w);
    let f = InputFilter::Rrc {
        br: 600.0,
        alpha: 0.5,
    };
    let m = f.margin(48_000.0);
    assert_eq!(w.sig_off, 30_000 - m);
    assert_eq!(w.signal.info.len, 40_000 + 2 * m, "only the crop is kept");
    // The record with the crop spliced in, demodulated as a whole.
    let sa_core::Samples::Real(x) = &g.sig.samples else {
        panic!()
    };
    let sa_core::Samples::Real(c) = &w.signal.samples else {
        panic!()
    };
    let mut full = x.to_vec();
    full[w.sig_off..w.sig_off + c.len()].copy_from_slice(c);
    let rec = Signal::new(full.into(), 48_000.0, "rec");
    let r = fsk::demodulate(&rec, &sel, &w.params, &sa_dsp::no_progress).unwrap();
    let got = result(&w);
    assert_eq!(got.symbols, r.symbols);
    assert_eq!(got.range, r.range);
    for (a, b) in got.instants.iter().zip(&r.instants) {
        assert!((a - b).abs() < 1e-6);
    }
    // The displays draw (trace plot and level image) from the crop.
    w.display = FskDisplay::Trace;
    rig.frame(&mut w, Vec::new());
    rig.frame(&mut w, Vec::new());
    w.display = FskDisplay::Levels;
    rig.settle(&mut w);
    assert!(w.tex.is_some());
    // ↺: the record again.
    w.reset_filter();
    rig.settle(&mut w);
    assert_eq!(w.sig_off, 0);
    assert_eq!(w.signal.samples, g.sig.samples);
}

/// As in SA 6.2.6.7: the α field and slider are disabled while RRC is unchecked and enabled
/// when it is checked; the value combo is always enabled.
#[test]
fn alpha_enabled_only_with_rrc() {
    let g = make_sig(2, 600.0, 600.0, 0.2, 10.0, 7);
    let mut w = win(&g, 2);
    w.rrc_alpha = 0.77;
    let mut rig = Rig::new();
    rig.settle(&mut w);
    let alpha = |rig: &Rig| {
        let v = rig.nodes(accesskit::Role::Slider, &|n| {
            n.numeric_value().is_some_and(|v| (v - 0.77).abs() < 1e-9)
        });
        assert_eq!(v.len(), 1, "one α slider");
        v[0].1
    };
    let value = |rig: &Rig| {
        let v = rig.nodes(accesskit::Role::TextInput, &|n| n.value() == Some("600"));
        assert_eq!(v.len(), 1, "one value field");
        v[0].1
    };
    assert!(!w.filter_rrc);
    assert!(!alpha(&rig), "α disabled with RRC unchecked");
    assert!(value(&rig), "the value combo is enabled");
    w.filter_rrc = true;
    rig.frame(&mut w, Vec::new());
    rig.frame(&mut w, Vec::new());
    assert!(alpha(&rig), "α enabled with RRC checked");
    assert!(value(&rig));
}

/// The value follows later Br edits until it is edited by hand (typed into the combo); the
/// `(Br)` list entry (here: clearing the flag) makes it follow again. The flag is saved.
#[test]
fn value_follows_br_until_edited() {
    let g = make_sig(2, 600.0, 600.0, 0.2, 10.0, 8);
    let mut w = win(&g, 2);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    assert_eq!(w.filter_value, 600.0);
    // A Br edit (BR field / spin buttons) moves the value.
    w.params.br = 1200.0;
    rig.frame(&mut w, Vec::new());
    assert_eq!(w.filter_value, 1200.0);
    assert_eq!(w.filter_controls(), InputFilter::Lpf { cutoff: 1200.0 });
    rig.settle(&mut w);
    // Typed by hand: 300 + Enter.
    rig.frame(&mut w, Vec::new());
    let f = rig.nodes(accesskit::Role::TextInput, &|n| n.value() == Some("1200"));
    assert_eq!(f.len(), 1, "the value field");
    rig.click_at(&mut w, f[0].0.center());
    rig.key(&mut w, egui::Key::A, egui::Modifiers::COMMAND);
    rig.frame(&mut w, vec![egui::Event::Text("300".into())]);
    rig.key(&mut w, egui::Key::Enter, egui::Modifiers::NONE);
    rig.frame(&mut w, Vec::new());
    assert_eq!(w.filter_value, 300.0);
    assert!(w.filter_value_set);
    // Now a Br edit leaves it.
    w.params.br = 600.0;
    rig.settle(&mut w);
    assert_eq!(w.filter_value, 300.0);
    // Saved with the flag; an unedited value is restored as the Br.
    let st = w.session_state();
    let mut w2 = win(&g, 2);
    w2.restore_session(&st);
    assert_eq!(w2.filter_value, 300.0);
    w.filter_value_set = false;
    rig.frame(&mut w, Vec::new());
    assert_eq!(w.filter_value, 600.0, "follows the Br again");
    let st = w.session_state();
    let mut w3 = win(&g, 2);
    w3.params.br = 750.0;
    let mut st3 = st.clone();
    st3.params.br = 750.0;
    w3.restore_session(&st3);
    assert_eq!(w3.filter_value, 750.0);
}

/// U-32 (GitHub #29): the input filter group set by hand (check box, value, α) is remembered;
/// a new FSK dem (another phase-detector run, another document) starts with it, a value that
/// follows Br keeps following the new dem's Br, a session keeps its own values.
#[test]
fn u32_filter_group_is_remembered_for_new_windows() {
    let g = make_sig(2, 600.0, 600.0, 0.2, 10.0, 9);
    let mut w = win(&g, 2);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    assert_eq!(
        remembered_fsk_filter(&rig.ctx),
        None,
        "nothing set by hand yet"
    );
    // Value and α typed (as the fields would), then the RRC check box clicked.
    w.set_filter_controls(false, 300.0, 0.3);
    rig.frame(&mut w, Vec::new());
    let b = rig.nodes(accesskit::Role::CheckBox, &|n| n.label() == Some("RRC"));
    rig.click_at(&mut w, b[0].0.center());
    assert!(w.filter_rrc);
    let m = FskFilterMemory {
        rrc: true,
        value: Some(300.0),
        alpha: 0.3,
    };
    assert_eq!(remembered_fsk_filter(&rig.ctx), Some(m));
    // A new dem starts with them.
    let mut w2 = win(&g, 2);
    rig.frame(&mut w2, Vec::new());
    assert_eq!(w2.filter_memory(), m);
    assert_eq!(w2.filter_controls(), w.filter_controls());
    // A remembered value that follows Br follows the new dem's Br.
    remember_fsk_filter(
        &rig.ctx,
        Some(FskFilterMemory {
            rrc: false,
            value: None,
            alpha: 0.5,
        }),
    );
    let mut w3 = win(&g, 2);
    rig.frame(&mut w3, Vec::new());
    assert!(!w3.filter_rrc && !w3.filter_value_set);
    assert_eq!(w3.filter_value, 600.0, "the dem's Br");
    // A session restores its own values.
    let st = w.session_state();
    let mut w4 = win(&g, 2);
    w4.restore_session(&st);
    rig.frame(&mut w4, Vec::new());
    assert_eq!(w4.filter_memory(), m);
}
