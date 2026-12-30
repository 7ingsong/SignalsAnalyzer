//! Tester, second round on the P-12 residual-carrier follow-ups and U-36 in the PhasePlane
//! window:
//! - U-36: the status details show with the pointer resting over every status-bar text (the
//!   `F = …` field, the file name, the file name with a status message, the `F = -` and the
//!   file name before any result) and beside them, with and without the equalizer;
//! - `Reset` (the corrector's, the only Reset button of the window) and a PLL change pressed
//!   during a `Start` run with `Life` on a record with a drifting residual carrier: the result
//!   stays / becomes the library's for the window's parameters, the run goes on, and the status
//!   details report the removal of the result shown.

use super::*;
use sa_core::Samples;

const SR: f64 = 8000.0;
const BR: f64 = 2400.0;
const FC: f64 = 1800.0;

/// 8-PSK RRC 0.35 at Es/N0 14 dB, 6 s, with 10 % of its power in a residual carrier, 10 Hz
/// off the entered carrier and drifting `rate` Hz/s (the carrier moves with the signal).
fn record(rate: f64) -> sa_core::Signal {
    let len = (6.0 * SR) as usize;
    let Samples::Complex(x) = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Psk8,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: BR,
        len,
        amp: 1.0,
        complex: true,
        seed: 73,
    }) else {
        unreachable!()
    };
    let p = x.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / len as f64;
    let (a_mod, a_car) = (0.9f64.sqrt() as f32, (0.1 * p).sqrt() as f32);
    let n0 = p / 10f64.powf((14.0 - 10.0 * (SR / BR).log10()) / 10.0);
    let Samples::Complex(n) = sa_gen::white_noise(len, n0.sqrt(), true, 173) else {
        unreachable!()
    };
    let mut ph = 0.0f64;
    let y: Vec<Complex32> = (0..len)
        .map(|i| {
            let t = i as f64 / SR;
            let car = Complex32::from_polar(a_car, (std::f64::consts::TAU * FC * t) as f32);
            let v = (x[i] * a_mod + car) * Complex32::from_polar(1.0, ph as f32) + n[i];
            ph = (ph + std::f64::consts::TAU * (10.0 + rate * t) / SR) % std::f64::consts::TAU;
            v
        })
        .collect();
    sa_core::Signal::new(Samples::Complex(y.into()), SR, "p12t2 drift")
}

/// The texts of a frame's shapes with their rectangles.
fn shape_texts(out: &egui::FullOutput) -> Vec<(String, Rect)> {
    fn walk(s: &egui::Shape, v: &mut Vec<(String, Rect)>) {
        match s {
            egui::Shape::Vec(x) => x.iter().for_each(|s| walk(s, v)),
            egui::Shape::Text(t) => v.push((
                t.galley.text().to_string(),
                Rect::from_min_size(t.pos, t.galley.size()),
            )),
            _ => {}
        }
    }
    let mut v = Vec::new();
    for c in &out.shapes {
        walk(&c.shape, &mut v);
    }
    v
}

/// The window's harness: its context, the time and the record.
struct Win {
    w: PhasePlaneWin,
    ctx: egui::Context,
    t: f64,
    s: sa_core::Signal,
    /// Demodulations run (one per `PpAction::Demod`).
    demods: usize,
}

impl Win {
    /// The window on `s` (PLL `pll`, single run, n-Ary 8, equalizer `eq`, `Life` `life`),
    /// not yet run.
    fn new(s: sa_core::Signal, pll: PllSpeed, eq: bool, life: bool) -> Win {
        let mut sh = Shared::default();
        sh.set_br(BR);
        sh.set_sc(FC);
        let mut w = PhasePlaneWin::new(
            17,
            DocId(1),
            "p12t2 drift".into(),
            Selection::default(),
            &SignalParams::default(),
            &sh,
            0.0,
        );
        w.single_run_defaults();
        w.params.n_ary = 8;
        w.params.pll = pll;
        w.params.eq.enabled = eq;
        w.sample_rate = SR;
        w.life = life;
        Win {
            w,
            ctx: egui::Context::default(),
            t: 0.0,
            s,
            demods: 0,
        }
    }

    /// One frame with `events` (a Demod request is run at once): the texts drawn and the
    /// actions.
    fn frame(&mut self, events: Vec<egui::Event>) -> (Vec<(String, Rect)>, Vec<PpAction>) {
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1000.0))),
            time: Some(self.t),
            events,
            ..Default::default()
        };
        self.t += 0.05;
        let mut acts = Vec::new();
        let w = &mut self.w;
        let out = self.ctx.run_ui(input, |ui| {
            acts.extend(w.ui(ui, &SignalParams::default(), &[]));
        });
        for a in &acts {
            match a {
                PpAction::Demod => {
                    let r = phaseplane::demodulate(
                        &self.s,
                        &self.w.demod_sel(),
                        &self.w.params,
                        &sa_dsp::no_progress,
                    )
                    .unwrap();
                    self.w.set_result(r);
                    self.demods += 1;
                }
                PpAction::Preview(_) => self.w.preview_failed(None),
                PpAction::Spectrum => self.w.sp_computing = false,
                _ => {}
            }
        }
        let texts = shape_texts(&out);
        out.drop_without_applying_deltas();
        (texts, acts)
    }

    /// `n` frames without events: the last frame's texts.
    fn frames(&mut self, n: usize) -> Vec<(String, Rect)> {
        let mut texts = Vec::new();
        for _ in 0..n {
            texts = self.frame(Vec::new()).0;
        }
        texts
    }

    /// Rest the pointer at `at` (moved away first: a fresh hover) for up to 1.5 s: the first
    /// shown text that `is_details` accepts.
    fn hover(&mut self, at: Pos2, is_details: impl Fn(&str) -> bool) -> Option<String> {
        self.frame(vec![egui::Event::PointerMoved(Pos2::new(1590.0, 990.0))]);
        self.t += 0.1;
        self.frame(vec![egui::Event::PointerMoved(at)]);
        for _ in 0..30 {
            let (texts, _) = self.frame(Vec::new());
            if let Some((x, _)) = texts.iter().find(|(x, _)| is_details(x)) {
                return Some(x.clone());
            }
        }
        None
    }

    /// A click at `at`: the actions of the press and release frames.
    fn click(&mut self, at: Pos2) -> Vec<PpAction> {
        let mut acts = self.frame(vec![egui::Event::PointerMoved(at)]).1;
        let b = |pressed| egui::Event::PointerButton {
            pos: at,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        acts.extend(self.frame(vec![b(true)]).1);
        acts.extend(self.frame(vec![b(false)]).1);
        acts
    }
}

/// The rectangle of the first text drawn that `f` accepts.
fn text_rect(texts: &[(String, Rect)], f: impl Fn(&str) -> bool) -> Option<Rect> {
    texts.iter().find(|(x, _)| f(x)).map(|(_, r)| *r)
}

/// The library's result for the window's parameters.
fn library(w: &Win) -> phaseplane::DemodResult {
    phaseplane::demodulate(&w.s, &w.w.demod_sel(), &w.w.params, &sa_dsp::no_progress).unwrap()
}

/// U-36 over every status-bar text, with a result (drifting residual carrier, +5 Hz/s; PLL
/// Hard, with and without the equalizer): the pointer resting over the centre and the left end
/// of the `F = …` text, beside it, over the file name, in the name's field 40 px right of it
/// and over the file name with a status message (`w.status`) shows the details, and they
/// contain `Residual carrier removed (x %): MER without it` with the result's share.
#[test]
fn status_details_over_every_status_text_with_a_result() {
    let mut fails = Vec::new();
    for eq in [false, true] {
        let mut h = Win::new(record(5.0), PllSpeed::Hard, eq, false);
        h.w.dirty = true;
        let texts = h.frames(4);
        let share =
            h.w.result
                .as_ref()
                .expect("a result")
                .stats
                .residual_carrier_share;
        let want = share.map(|x| {
            format!(
                "Residual carrier removed ({:.1} %): MER without it",
                100.0 * x
            )
        });
        println!("eq {eq}: removed {share:?}");
        if want.is_none() {
            fails.push(format!("eq {eq}: no removal on the drifting record"));
            continue;
        }
        let f = text_rect(&texts, |x| x.starts_with("F = ")).expect("the F field");
        let name = text_rect(&texts, |x| x == "p12t2 drift").expect("the file name");
        let spots = [
            ("F centre", f.center()),
            ("F left end", Pos2::new(f.min.x + 2.0, f.center().y)),
            ("beside F", Pos2::new(f.max.x + 30.0, f.center().y)),
            ("name centre", name.center()),
            (
                "name field right",
                Pos2::new(name.max.x + 40.0, name.center().y),
            ),
        ];
        for (what, at) in spots {
            let d = h.hover(at, |x| x.starts_with("Br = "));
            let ok = d
                .as_ref()
                .is_some_and(|d| d.contains(want.as_deref().unwrap_or("-")));
            println!(
                "eq {eq} {what} at {at:?}: {:?}",
                d.as_ref().map(|d| d.len())
            );
            if !ok {
                fails.push(format!("eq {eq}: {what} at {at:?}: details {d:?}"));
            }
        }
        // The file name with a status message.
        h.w.status = Some("Bit stream copied".into());
        let texts = h.frames(2);
        match text_rect(&texts, |x| {
            x.starts_with("p12t2 drift   (Bit stream copied)")
        }) {
            Some(r) => {
                let d = h.hover(r.center(), |x| x.starts_with("Br = "));
                if !d.is_some_and(|d| d.contains(want.as_deref().unwrap_or("-"))) {
                    fails.push(format!("eq {eq}: no details over the name with a status"));
                }
            }
            None => fails.push(format!("eq {eq}: the name with the status is not drawn")),
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// U-36 before any result: the window not run (not dirty), the status bar shows `F = -` and
/// the file name; resting over either text (and beside `F = -`) shows the details `no result
/// yet`, which are not drawn before the hover.
#[test]
fn status_details_over_every_status_text_without_a_result() {
    let mut h = Win::new(record(5.0), PllSpeed::Fast, false, false);
    h.w.dirty = false;
    let texts = h.frames(3);
    assert!(h.w.result.is_none(), "no result");
    assert_eq!(h.demods, 0);
    assert!(
        !texts.iter().any(|(x, _)| x == "no result yet"),
        "the details are drawn before any hover"
    );
    let f = text_rect(&texts, |x| x == "F = -").expect("the F = - field");
    let name = text_rect(&texts, |x| x == "p12t2 drift").expect("the file name");
    let mut fails = Vec::new();
    for (what, at) in [
        ("F = -", f.center()),
        ("beside F = -", Pos2::new(f.max.x + 30.0, f.center().y)),
        ("name", name.center()),
    ] {
        if h.hover(at, |x| x == "no result yet").is_none() {
            fails.push(format!("{what}: no details"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// `Reset` pressed (a real click on the button) during a `Start` run with `Life` (slow
/// speed, the run halfway) on the drifting residual-carrier record (+5 Hz/s), PLL Hard, with
/// and without the equalizer: with the corrector off it cancels nothing and starts no new
/// demodulation — the result stays the library's for the window's parameters (same symbols
/// and statistics), the run goes on from its position and the details still report the
/// removal. A PLL change to Medium during the run then gives the library's Medium result (one
/// new demodulation), the run goes on from its position, and the details report the new
/// result's share.
#[test]
fn reset_and_pll_change_during_a_run_on_a_drifting_residual_carrier() {
    let mut fails = Vec::new();
    for eq in [false, true] {
        let mut h = Win::new(record(5.0), PllSpeed::Hard, eq, true);
        h.w.dirty = true;
        h.frames(3);
        h.w.press_start();
        h.w.speed = 2000.0;
        h.frames(6);
        let n = h.w.result.as_ref().expect("a result").symbols.len();
        h.w.set_pos(n as f64 / 2.0);
        let texts = h.frames(1);
        let demods = h.demods;
        let before = h.w.result.clone().expect("a result");
        let pos0 = h.w.pos();
        let Some(reset) = text_rect(&texts, |x| x == "Reset") else {
            fails.push(format!("eq {eq}: no Reset button drawn"));
            continue;
        };
        let acts = h.click(reset.center());
        h.frames(3);
        let r = h.w.result.clone().expect("a result");
        let lib = library(&h);
        let tag = format!("eq {eq}");
        println!(
            "{tag}: pos {pos0:.0} -> {:.0}, playing {}, demods {} -> {}, removed {:?}, \
             actions {:?}",
            h.w.pos(),
            h.w.playing,
            demods,
            h.demods,
            r.stats.residual_carrier_share,
            acts.iter()
                .map(|a| format!("{a:?}").chars().take(40).collect::<String>())
                .collect::<Vec<_>>()
        );
        if acts.contains(&PpAction::CancelDemod) {
            fails.push(format!("{tag}: Reset cancelled a demodulation"));
        }
        if h.demods != demods || r.symbols != before.symbols || r.stats != lib.stats {
            fails.push(format!(
                "{tag}: the result changed or is not the library's after Reset ({} demods)",
                h.demods - demods
            ));
        }
        if !h.w.playing || h.w.pos() < pos0 {
            fails.push(format!(
                "{tag}: the run did not go on (playing {}, pos {pos0} -> {})",
                h.w.playing,
                h.w.pos()
            ));
        }
        let texts = h.frames(1);
        let f = text_rect(&texts, |x| x.starts_with("F = ")).map(|f| f.center());
        let want = |r: &phaseplane::DemodResult| {
            r.stats
                .residual_carrier_share
                .map(|x| format!("Residual carrier removed ({:.1} %)", 100.0 * x))
        };
        let shows = |h: &mut Win, want: &Option<String>| match (f, want) {
            (Some(at), Some(w)) => h
                .hover(at, |x| x.starts_with("Br = "))
                .is_some_and(|d| d.contains(w.as_str())),
            _ => false,
        };
        if !shows(&mut h, &want(&r)) {
            fails.push(format!(
                "{tag}: the details do not report the removal after Reset"
            ));
        }
        // A PLL change during the run.
        let pos1 = h.w.pos();
        h.w.params.pll = PllSpeed::Medium;
        h.w.params_changed_during_run();
        h.w.dirty = true;
        let d0 = h.demods;
        h.frames(3);
        let r2 = h.w.result.clone().expect("a result");
        let lib2 = library(&h);
        println!(
            "{tag} Medium: pos {pos1:.0} -> {:.0}, playing {}, demods +{}, removed {:?}",
            h.w.pos(),
            h.w.playing,
            h.demods - d0,
            r2.stats.residual_carrier_share
        );
        if h.demods != d0 + 1 || r2.symbols != lib2.symbols || r2.stats != lib2.stats {
            fails.push(format!("{tag}: Medium result is not the library's"));
        }
        if !h.w.playing || h.w.pos() < pos1 {
            fails.push(format!("{tag}: the run did not go on after the PLL change"));
        }
        if want(&r2).is_none() || !shows(&mut h, &want(&r2)) {
            fails.push(format!(
                "{tag}: the details do not report the Medium result's removal {:?}",
                r2.stats.residual_carrier_share
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
