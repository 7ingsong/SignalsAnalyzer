//! Tester D-1 / D-2 / D-3 in the FSK dem window, driven through its widgets (headless egui
//! with AccessKit, as the user does it) on the phase-detector output of an I/Q record whose Br
//! is above Fd/2:
//! * CP-FSK-2 h 1 at 1.8 samples per symbol: auto phase found (locked, true Br, bits right);
//!   the auto check box unticked (the auto phase adopted: the same decisions at the entered
//!   Br); ticked again (the first result back); the `A` button (the same as unticking).
//! * At 1.99 samples per symbol (mirror ambiguous): the text panel names the ambiguity with
//!   auto phase, not after the check box is unticked; the manual result at the true Br decides
//!   right.
//! * MFSK-4 h 0.3 at 2.5 samples per symbol in a 4-level window: locked, symbols right, bits.

use super::*;
use eframe::egui::accesskit;
use std::time::{Duration, Instant};

const SR: f64 = 9600.0;

/// Rectangular CP-FSK with `levels` tones spaced `h`·Br (symmetric about 0), I/Q, `n_sym`
/// random symbols at `sps` samples per symbol, through the phase detector at the same rate
/// (op registry, no LPF). Returns the output, its parameters, the true Br, the symbols and the
/// extreme deviations (Hz).
fn pd(
    levels: u32,
    h: f64,
    sps: f64,
    n_sym: usize,
    seed: u64,
) -> (Signal, SignalParams, f64, Vec<u32>, (f64, f64)) {
    let br = SR / sps;
    let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let symbols: Vec<u32> = (0..n_sym)
        .map(|_| {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            (st.wrapping_mul(0x2545_F491_4F6C_DD1D) % levels as u64) as u32
        })
        .collect();
    let dev_of = |s: u32| (s as f64 - (levels - 1) as f64 / 2.0) * h * br;
    let dev: Vec<f64> = symbols.iter().map(|&s| dev_of(s)).collect();
    let x = sa_gen::fm_symbols(
        &sa_gen::FmParams {
            sample_rate: SR,
            carrier: 0.0,
            baud: br,
            len: (n_sym as f64 * sps) as usize,
            amp: 0.5,
            pulse: sa_gen::FreqPulse::Rect,
            complex: true,
        },
        &dev,
    );
    let sig = Signal::new(x, SR, "iq");
    let mut op = sa_analysis::ops::Operation::new(sa_analysis::ops::OpKind::PhaseDetector);
    op.params.lpf = Some(false);
    let b = 0.49 * SR;
    let d = op
        .apply(
            &sig,
            &Selection::default().with_freq(-b, b),
            &SignalParams::default(),
            &sa_dsp::no_progress,
        )
        .expect("phase detector");
    (
        d.signal,
        d.params,
        br,
        symbols,
        (dev_of(0), dev_of(levels - 1)),
    )
}

fn win(sig: &Signal, params: &SignalParams, levels: u32, br: f64, m: (f64, f64)) -> FskWin {
    let mut w = FskWin::new(
        71,
        DocId(1),
        "pd",
        sig.clone(),
        Selection::default(),
        params,
        &Shared::default(),
        levels,
        Some(m),
    );
    w.params.br = br;
    w
}

/// Symbols right at their instants (symbol `floor(t/sps)`), against the number of instants,
/// skipping the first and last 3 symbols.
fn match_rate(r: &FskDemodResult, br: f64, truth: &[u32]) -> f64 {
    let sps = SR / br;
    let (mut ok, mut n) = (0usize, 0usize);
    for (&t, &s) in r.instants.iter().zip(&r.symbols) {
        let k = (t / sps).floor() as usize;
        if k < 3 || k + 3 >= truth.len() {
            continue;
        }
        n += 1;
        ok += usize::from(truth[k] == s);
    }
    ok as f64 / n.max(1) as f64
}

const WIN: Rect = Rect {
    min: Pos2::new(10.0, 10.0),
    max: Pos2::new(910.0, 570.0),
};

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
            assert!(t0.elapsed() < Duration::from_secs(120), "did not settle");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn find(&self, role: accesskit::Role, label: Option<&str>) -> Vec<Rect> {
        let Some(upd) = &self.upd else {
            return Vec::new();
        };
        let mut v: Vec<Rect> = upd
            .nodes
            .iter()
            .filter_map(|(_, n)| {
                if n.role() == role && (label.is_none() || n.label().or(n.value()) == label) {
                    let b = n.bounds()?;
                    Some(Rect::from_min_max(
                        Pos2::new(b.x0 as f32, b.y0 as f32),
                        Pos2::new(b.x1 as f32, b.y1 as f32),
                    ))
                } else {
                    None
                }
            })
            .collect();
        v.sort_by(|a, b| a.left().total_cmp(&b.left()));
        v
    }

    fn click(&mut self, w: &mut FskWin, p: Pos2) {
        let b = |pressed| egui::Event::PointerButton {
            pos: p,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        self.frame(w, vec![egui::Event::PointerMoved(p)]);
        self.frame(w, vec![b(true)]);
        self.frame(w, vec![b(false)]);
    }

    fn a_button(&self) -> Rect {
        let a = self.find(accesskit::Role::Button, Some("A"));
        assert_eq!(a.len(), 1, "one A button");
        a[0]
    }

    /// The auto-phase check box: the one just left of the `A` button.
    fn auto_box(&self) -> Pos2 {
        let a = self.a_button();
        self.find(accesskit::Role::CheckBox, None)
            .into_iter()
            .filter(|r| r.right() <= a.left() + 1.0 && (r.center().y - a.center().y).abs() < 8.0)
            .max_by(|p, q| p.left().total_cmp(&q.left()))
            .expect("auto-phase check box")
            .center()
    }
}

/// D-1 / D-2 workflow above Fd/2 (1.8 samples per symbol): auto → check box off → on → `A`.
#[test]
fn ui_auto_off_on_and_a_above_half_rate() {
    let (s, p, br, truth, m) = pd(2, 1.0, 1.8, 3000, 21);
    let mut w = win(&s, &p, 2, br, m);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    assert!(w.error.is_none(), "{:?}", w.error);
    let r0 = w.result.clone().expect("auto result");
    let m0 = match_rate(&r0, br, &truth);
    eprintln!(
        "auto: tracked {:.4} (true {br:.4}), locked {}, mirror ambiguous {}, match {m0:.5}",
        r0.timing.br_tracked, r0.timing.locked, r0.timing.mirror_ambiguous
    );
    assert!(r0.params.auto_phase && r0.timing.locked && !r0.timing.mirror_ambiguous);
    assert!(((r0.timing.br_tracked - br) / br).abs() < 1e-4);
    assert!(m0 >= 0.999, "auto match {m0}");
    assert!(w.bits().is_some(), "no bits with auto phase");
    let hd = w.header();
    assert!(
        !hd.contains("Clock line weak") && !hd.contains(fsk::MIRROR_AMBIGUOUS_MSG),
        "{hd}"
    );

    // Check box off: the auto phase is adopted.
    rig.click(&mut w, rig.auto_box());
    assert!(!w.params.auto_phase, "check box unticked");
    let ph = r0.timing.phase.rem_euclid(1.0);
    assert!(
        (w.params.phase - ph).abs() < 1e-9,
        "{} vs {ph}",
        w.params.phase
    );
    rig.settle(&mut w);
    let r1 = w.result.clone().expect("manual result");
    assert!(!r1.params.auto_phase);
    assert_eq!(
        r1.timing.br_tracked, br,
        "manual phase runs at the entered Br"
    );
    let m1 = match_rate(&r1, br, &truth);
    let d0 = (r1.instants[0] - r0.instants[0]).abs();
    eprintln!("A off: match {m1:.5}, first instant moved {d0:.4} samples");
    assert!(m1 >= 0.999, "manual match {m1}");
    assert!(d0 < 0.05, "the symbol grid jumped by {d0} samples");
    assert!(w.bits().is_some(), "no bits with manual phase");

    // Check box on again: the auto result is back.
    rig.click(&mut w, rig.auto_box());
    assert!(w.params.auto_phase, "check box ticked");
    rig.settle(&mut w);
    let r2 = w.result.clone().expect("auto result again");
    assert!(r2.params.auto_phase && r2.timing.locked);
    assert_eq!(r2.timing.br_tracked, r0.timing.br_tracked);
    assert_eq!(r2.symbols, r0.symbols);

    // `A`: the same as unticking.
    let a = rig.a_button().center();
    rig.click(&mut w, a);
    assert!(!w.params.auto_phase, "A switches the auto phase off");
    assert!((w.params.phase - ph).abs() < 1e-9);
    rig.settle(&mut w);
    let r3 = w.result.clone().expect("result after A");
    assert_eq!(r3.symbols, r1.symbols);
    assert_eq!(r3.instants, r1.instants);
}

/// D-1 at 1.99 samples per symbol (rectangular FSK-2: mirror ambiguous with auto phase): the
/// text panel names the ambiguity; with the check box unticked the note goes (no auto phase)
/// and the result at the true Br decides right.
#[test]
fn ui_mirror_note_goes_with_manual_phase() {
    let (s, p, br, truth, m) = pd(2, 1.0, 1.99, 3000, 22);
    let mut w = win(&s, &p, 2, br, m);
    // The mirror ambiguity is the Br tracking's (Track).
    w.set_track(true);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    let r0 = w.result.clone().expect("auto result");
    eprintln!(
        "auto 1.99 sps: tracked {:.4} (true {br:.4}, mirror {:.4}), locked {}, mirror ambiguous {}, match {:.5}",
        r0.timing.br_tracked,
        SR - br,
        r0.timing.locked,
        r0.timing.mirror_ambiguous,
        match_rate(&r0, br, &truth)
    );
    assert!(r0.timing.mirror_ambiguous && !r0.timing.locked);
    // Following the entered (true) Br.
    assert!(((r0.timing.br_tracked - br) / br).abs() < 1e-4);
    assert!(w.header().contains(fsk::MIRROR_AMBIGUOUS_MSG));
    rig.click(&mut w, rig.auto_box());
    assert!(!w.params.auto_phase);
    rig.settle(&mut w);
    let r1 = w.result.clone().expect("manual result");
    let hd = w.header();
    assert!(!hd.contains(fsk::MIRROR_AMBIGUOUS_MSG), "{hd}");
    assert!(!hd.contains("Clock line weak"), "{hd}");
    let m1 = match_rate(&r1, br, &truth);
    eprintln!("A off 1.99 sps: match {m1:.5}");
    assert!(m1 >= 0.999, "manual match {m1}");
}

/// D-1 / D-3: MFSK-4 h 0.3 at 2.5 samples per symbol (Br 3840 at 9600 Hz) in a 4-level
/// window: auto phase locked on the true Br, symbols right, bits shown.
#[test]
fn ui_mfsk4_at_two_and_a_half_sps() {
    let (s, p, br, truth, m) = pd(4, 0.3, 2.5, 3000, 23);
    let mut w = win(&s, &p, 4, br * 1.002, m);
    // Track: the Br 0.2 % off is found.
    w.set_track(true);
    let mut rig = Rig::new();
    rig.settle(&mut w);
    assert!(w.error.is_none(), "{:?}", w.error);
    let r = w.result.clone().expect("result");
    let mr = match_rate(&r, br, &truth);
    eprintln!(
        "MFSK-4 2.5 sps: tracked {:.4} (true {br:.4}), locked {}, match {mr:.5}",
        r.timing.br_tracked, r.timing.locked
    );
    assert_eq!(r.params.levels, 4);
    assert!(r.timing.locked);
    assert!(((r.timing.br_tracked - br) / br).abs() < 1e-4);
    assert!(mr >= 0.999, "match {mr}");
    assert!(w.bits().is_some());
}
