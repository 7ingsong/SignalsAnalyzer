//! Tester U-26: the input filter group of the FSK dem driven through the whole window
//! (`FskWin::ui`): α (field and slider) greyed without RRC, toggled by a click on the check
//! box; the whole group greyed for I/Q (also when a session asks for a filter); ↺ restores
//! the source and its result after a fragment filter; session restore with a V fragment
//! touching the record end and with a filter invalid for the sample rate; a Br edit after ▶F
//! keeps the applied filter; typed out-of-range values.

use super::*;
use eframe::egui::accesskit;
use sa_analysis::ops::{OpKind, Operation};
use std::time::{Duration, Instant};

const WIN: Rect = Rect {
    min: Pos2::new(10.0, 10.0),
    max: Pos2::new(710.0, 470.0),
};
const SR: f64 = 48_000.0;

/// Noisy FSK-2 (600 Bd, shift 600 Hz) after the phase detector without LPF.
fn pd_sig(secs: f64, snr: f64, seed: u64) -> (Signal, SignalParams) {
    let p = sa_gen::FskParams {
        sample_rate: SR,
        carrier: 6000.0,
        shift: 600.0,
        levels: 2,
        baud: 600.0,
        len: (secs * SR) as usize,
        amp: 0.5,
        complex: false,
        seed,
    };
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), snr, seed + 100);
    let sig = Signal::new(x, SR, "fsk2");
    let sel = Selection::default().with_freq(5100.0, 6900.0);
    let d = Operation::new(OpKind::PhaseDetector)
        .apply(&sig, &sel, &SignalParams::default(), &sa_dsp::no_progress)
        .expect("phase detector");
    (d.signal, d.params)
}

fn win(sig: &Signal, params: &SignalParams, sel: Selection) -> FskWin {
    let mut w = FskWin::new(
        3,
        DocId(1),
        "fsk2",
        sig.clone(),
        sel,
        params,
        &Shared::default(),
        2,
        None,
    );
    w.params.br = 600.0;
    w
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

    /// (rect, enabled) of the nodes with `role` matching `pick`.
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

    fn button(&self, label: &str) -> (Rect, bool) {
        let b = self.nodes(accesskit::Role::Button, &|n| n.label() == Some(label));
        assert_eq!(b.len(), 1, "one button {label}");
        b[0]
    }

    /// Enabled state of every α widget (slider and the drag field, value `a`).
    fn alpha_widgets(&self, a: f64) -> Vec<bool> {
        let upd = self.upd.as_ref().expect("accesskit update");
        upd.nodes
            .iter()
            .filter(|(_, n)| {
                matches!(
                    n.role(),
                    accesskit::Role::Slider | accesskit::Role::SpinButton
                ) && n.numeric_value().is_some_and(|v| (v - a).abs() < 1e-9)
            })
            .map(|(_, n)| !n.is_disabled())
            .collect()
    }

    fn rrc_box(&self) -> (Rect, bool) {
        let b = self.nodes(accesskit::Role::CheckBox, &|n| n.label() == Some("RRC"));
        assert_eq!(b.len(), 1, "one RRC check box");
        b[0]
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
        self.click_at(w, r.center());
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

    /// Type `text` + Enter into the value field showing `shown`.
    fn type_value(&mut self, w: &mut FskWin, shown: &str, text: &str) {
        self.frame(w, Vec::new());
        let f = self.nodes(accesskit::Role::TextInput, &|n| n.value() == Some(shown));
        assert_eq!(f.len(), 1, "the value field showing {shown}");
        self.click_at(w, f[0].0.center());
        self.key(w, egui::Key::A, egui::Modifiers::COMMAND);
        self.frame(w, vec![egui::Event::Text(text.into())]);
        self.key(w, egui::Key::Enter, egui::Modifiers::NONE);
        self.frame(w, Vec::new());
    }
}

fn result(w: &FskWin) -> Arc<FskDemodResult> {
    w.result.clone().expect("a result")
}

/// α (field and slider) greyed while RRC is unchecked; a click on the check box enables
/// them, another greys them again; the value combo stays enabled.
#[test]
fn alpha_follows_clicks_on_the_rrc_box() {
    let (sig, params) = pd_sig(0.2, 10.0, 1);
    let mut w = win(&sig, &params, Selection::default());
    w.rrc_alpha = 0.66;
    let mut rig = Rig::new();
    rig.settle(&mut w);
    let a = rig.alpha_widgets(0.66);
    assert!(!a.is_empty(), "α widgets drawn");
    assert!(a.iter().all(|e| !e), "α greyed without RRC: {a:?}");
    let (b, en) = rig.rrc_box();
    assert!(en);
    rig.click_at(&mut w, b.center());
    assert!(w.filter_rrc);
    rig.frame(&mut w, Vec::new());
    let a = rig.alpha_widgets(0.66);
    assert!(
        a.len() >= 2 && a.iter().all(|e| *e),
        "α enabled with RRC: {a:?}"
    );
    rig.click_at(&mut w, b.center());
    assert!(!w.filter_rrc);
    rig.frame(&mut w, Vec::new());
    assert!(rig.alpha_widgets(0.66).iter().all(|e| !e));
}

/// I/Q input: the whole group is greyed even with RRC checked (α too); ▶F and ↺ disabled; a
/// session that asks for a filter loads without running it (a message, no result change, no
/// panic).
#[test]
fn iq_group_greyed_and_session_filter_ignored() {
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
    w.filter_rrc = true;
    w.rrc_alpha = 0.66;
    let mut rig = Rig::new();
    rig.frame(&mut w, Vec::new());
    rig.frame(&mut w, Vec::new());
    assert!(!rig.rrc_box().1, "RRC box greyed");
    let a = rig.alpha_widgets(0.66);
    assert!(
        !a.is_empty() && a.iter().all(|e| !e),
        "α greyed for I/Q: {a:?}"
    );
    assert!(!rig.button("▶F").1);
    assert!(!rig.button("↺").1);
    let mut st = w.session_state();
    st.filtered = Some(InputFilter::Lpf { cutoff: 100.0 });
    w.restore_session(&st);
    assert!(!w.filter_running());
    assert!(w.filtered().is_none());
    assert!(w.filter_message().is_some());
    rig.frame(&mut w, Vec::new());
    rig.frame(&mut w, Vec::new());
    assert!(w.result.is_none(), "an I/Q input is not demodulated");
}

/// ↺ after ▶F on a V fragment: the window's input is the source again (offset 0, same
/// samples), the result equals the one before ▶F, the panel loses `Filter:`.
#[test]
fn back_restores_the_source_after_a_fragment_filter() {
    let (sig, params) = pd_sig(1.5, -2.0, 2);
    let sel = Selection::default().with_time(20_000, 50_000);
    let mut w = win(&sig, &params, sel);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    let r0 = result(&w);
    for (rrc, label) in [(false, "LPF 600.00 Hz"), (true, "RRC Br 600.00, α 0.50")] {
        w.set_filter_controls(rrc, 600.0, 0.5);
        rig.click(&mut w, "▶F");
        rig.settle(&mut w);
        assert!(
            w.sig_off > 0 && w.signal.info.len < sig.info.len,
            "{label}: a crop"
        );
        assert!(
            w.header().contains(&format!("Filter: {label}")),
            "{}",
            w.header()
        );
        assert_eq!(result(&w).range, r0.range, "{label}: same V fragment");
        rig.click(&mut w, "↺");
        rig.settle(&mut w);
        assert_eq!(w.sig_off, 0);
        assert_eq!(w.signal.samples, sig.samples, "{label}: the source again");
        assert_eq!(w.signal.info.len, sig.info.len);
        let r1 = result(&w);
        assert_eq!(r1.symbols, r0.symbols, "{label}: the initial result");
        assert_eq!(r1.instants, r0.instants);
        assert!(!w.header().contains("Filter:"));
        assert!(!rig.button("↺").1);
    }
}

/// A Br edit after ▶F: the dem demodulates the filtered input again with the new Br; the
/// applied filter (and its label) stays until the next ▶F, while the value field follows the
/// Br (not edited by hand).
#[test]
fn br_edit_keeps_the_applied_filter() {
    let (sig, params) = pd_sig(0.5, 5.0, 3);
    let mut w = win(&sig, &params, Selection::default());
    let mut rig = Rig::new();
    rig.settle(&mut w);
    assert!(!w.filter_value_set);
    rig.click(&mut w, "▶F");
    rig.settle(&mut w);
    assert_eq!(w.filtered(), Some(InputFilter::Lpf { cutoff: 600.0 }));
    let filtered = w.signal.samples.clone();
    // As a BR field edit does (a params change inside `ui` marks the window dirty).
    w.params.br = 601.0;
    w.dirty = true;
    rig.settle(&mut w);
    assert_eq!(w.filter_value, 601.0, "the value follows the Br");
    assert_eq!(w.filtered(), Some(InputFilter::Lpf { cutoff: 600.0 }));
    assert_eq!(w.signal.samples, filtered, "not filtered again");
    assert!(w.header().contains("Filter: LPF 600.00 Hz"));
    assert_eq!(
        result(&w).params.br,
        601.0,
        "demodulated again with the new Br"
    );
}

/// Sessions: a filtered window with a V fragment touching the record end is restored with
/// the same crop and result; a session whose filter is invalid at this sample rate (edited
/// file) loads unfiltered with a message and the dem still demodulates.
#[test]
fn session_restore_edge_cases() {
    let (sig, params) = pd_sig(1.0, 3.0, 4);
    let len = sig.info.len;
    let sel = Selection::default().with_time(len - 15_000, len);
    let mut w = win(&sig, &params, sel);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    w.set_filter_controls(true, 600.0, 0.25);
    w.run_filter();
    rig.settle(&mut w);
    assert_eq!(
        w.sig_off + w.signal.info.len,
        len,
        "crop ends at the record end"
    );
    let st = w.session_state();
    let json = serde_json::to_string(&st).unwrap();
    let back: FskState = serde_json::from_str(&json).unwrap();
    let mut w2 = win(&sig, &params, Selection::default());
    w2.restore_session(&back);
    rig.settle(&mut w2);
    assert_eq!(w2.sel, sel);
    assert_eq!(w2.sig_off, w.sig_off);
    assert_eq!(w2.signal.samples, w.signal.samples);
    assert_eq!(result(&w2).symbols, result(&w).symbols);
    assert_eq!(result(&w2).range, result(&w).range);
    assert_eq!(w2.rrc_alpha, 0.25);
    assert!(w2.filter_rrc);

    // Invalid filters in an edited session.
    for bad in [
        InputFilter::Lpf { cutoff: 30_000.0 },
        InputFilter::Lpf { cutoff: f64::NAN },
        InputFilter::Rrc {
            br: 600.0,
            alpha: 0.0,
        },
        InputFilter::Rrc {
            br: 2.0,
            alpha: 0.5,
        },
    ] {
        let mut st3 = st.clone();
        st3.filtered = Some(bad);
        let mut w3 = win(&sig, &params, Selection::default());
        w3.restore_session(&st3);
        assert!(!w3.filter_running(), "{bad:?}");
        assert!(w3.filter_message().is_some(), "{bad:?}: a message");
        rig.settle(&mut w3);
        assert!(w3.filtered().is_none(), "{bad:?}");
        assert_eq!(w3.signal.samples, sig.samples);
        assert!(w3.result.is_some(), "{bad:?}: the dem still demodulates");
    }
    // A session with α out of range is clamped to 0.05…1.
    let mut st4 = st.clone();
    st4.rrc_alpha = 7.0;
    let mut w4 = win(&sig, &params, Selection::default());
    w4.restore_session(&st4);
    assert_eq!(w4.rrc_alpha, 1.0);
}

/// Typed values outside the mode's range: what the field does with them (it clamps to the
/// range — LPF 1 Hz … 0.49·Fd, RRC 5 Hz … 0.6·Fd), so ▶F runs the clamped value and the label
/// names it; a NaN / text is ignored.
#[test]
fn typed_values_out_of_range() {
    let (sig, params) = pd_sig(0.2, 10.0, 5);
    let mut w = win(&sig, &params, Selection::default());
    let mut rig = Rig::new();
    rig.settle(&mut w);
    rig.type_value(&mut w, "600", "30000");
    assert_eq!(w.filter_value, 23_520.0, "LPF: clamped to 0.49·Fd");
    rig.type_value(&mut w, "23520", "0.5");
    assert_eq!(w.filter_value, 1.0, "LPF: clamped to 1 Hz");
    rig.type_value(&mut w, "1", "abc");
    assert_eq!(w.filter_value, 1.0, "text ignored");
    w.filter_rrc = true;
    rig.frame(&mut w, Vec::new());
    rig.type_value(&mut w, "1", "2");
    assert_eq!(w.filter_value, 5.0, "RRC: clamped to 5 Hz");
    rig.type_value(&mut w, "5", "99999");
    assert_eq!(w.filter_value, 28_800.0, "RRC: clamped to 0.6·Fd");
    rig.click(&mut w, "▶F");
    rig.settle(&mut w);
    assert_eq!(
        w.filtered(),
        Some(InputFilter::Rrc {
            br: 28_800.0,
            alpha: 0.5
        })
    );
}
