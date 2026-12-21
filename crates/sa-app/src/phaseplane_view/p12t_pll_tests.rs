//! Tester, P-12 PLL follow-ups: app / CLI parity on a burst record. The PhasePlane window
//! demodulates a burst after a noise gap with its own default PLL (Fast, SA's Quick) exactly
//! as `sa demod psk --fc 1800 --br 2400 --n-ary 8 --pll fast [--eq]` (`sa-cli`
//! `tests/p12t_pll_cli.rs` checks the CLI against the same library parameters).
//!
//! Residual carrier of an M-PSK (P-12 follow-up): the window's status details say
//! `Residual carrier removed (x %): MER without it` only when the demodulator removed one,
//! and the constellation is shown as received (the cloud sits around the carrier's offset).

use super::*;
use crate::ui_kit::harness::Harness;
use sa_core::Samples;

const SR: f64 = 8000.0;
const BR: f64 = 2400.0;
const FC: f64 = 1800.0;

/// 8-PSK RRC 0.35 at Es/N0 14 dB (as `sa-analysis/tests/ht_common` `bursts`): 2 s of noise,
/// burst 1 at `FC` (2…7 s), 8 s of noise, burst 2 100 Hz off (15…20 s).
fn bursts() -> sa_core::Signal {
    let len = (20.0 * SR) as usize;
    let Samples::Complex(x) = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Psk8,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: BR,
        len,
        amp: 1.0,
        complex: true,
        seed: 61,
    }) else {
        unreachable!()
    };
    let p = x.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / len as f64;
    let n0 = p / 10f64.powf((14.0 - 10.0 * (SR / BR).log10()) / 10.0);
    let Samples::Complex(n) = sa_gen::white_noise(len, n0.sqrt(), true, 160) else {
        unreachable!()
    };
    let y: Vec<Complex32> = (0..len)
        .map(|i| {
            let t = i as f64 / SR;
            let df = if t >= 15.0 {
                100.0
            } else if (2.0..7.0).contains(&t) {
                0.0
            } else {
                return n[i];
            };
            x[i] * Complex32::from_polar(1.0, (std::f64::consts::TAU * df * t) as f32) + n[i]
        })
        .collect();
    sa_core::Signal::new(Samples::Complex(y.into()), SR, "p12t")
}

fn frame(h: &mut Harness, w: &mut PhasePlaneWin, s: &sa_core::Signal) {
    let mut acts = Vec::new();
    h.frame(Vec::new(), &mut |ui| {
        acts.extend(w.ui(ui, &SignalParams::default(), &[]));
    });
    for a in &acts {
        match a {
            PpAction::Demod => {
                let r = phaseplane::demodulate(s, &w.demod_sel(), &w.params, &sa_dsp::no_progress)
                    .unwrap();
                w.set_result(r);
            }
            PpAction::Preview(_) => w.preview_failed(None),
            PpAction::Spectrum => w.sp_computing = false,
            _ => {}
        }
    }
}

/// The window opened on the burst record (PLL left at its default, Fast; single run, RRC
/// 0.35, n-Ary 8), with and without the equalizer: its result is the CLI's (`--pll fast`)
/// — the same symbols and statistics — and burst 2, 100 Hz off after 8 s of noise, is
/// followed (the final carrier within Fast's 6 Hz of 1900 Hz).
#[test]
fn burst_record_in_the_window_matches_the_cli() {
    let s = bursts();
    let mut sh = Shared::default();
    sh.set_br(BR);
    sh.set_sc(FC);
    let mut w = PhasePlaneWin::new(
        12,
        DocId(1),
        "p12t".into(),
        Selection::default(),
        &SignalParams::default(),
        &sh,
        0.0,
    );
    assert_eq!(w.params.pll, PllSpeed::Fast, "the window's default PLL");
    assert!(w.params.afc, "the window's AFC is on by default");
    w.single_run_defaults();
    w.params.n_ary = 8;
    w.sample_rate = SR;
    w.life = false;
    let mut h = Harness::new();
    for eq in [false, true] {
        w.params.eq.enabled = eq;
        w.dirty = true;
        frame(&mut h, &mut w, &s);
        let r = w.result.as_ref().expect("a result");
        // `sa demod psk --fc 1800 --br 2400 --n-ary 8 --pll fast [--eq]`.
        let cli = phaseplane::DemodParams {
            carrier: FC,
            br: BR,
            n_ary: 8,
            kind: ConstellationKind::Psk,
            rrc: Some(0.35),
            pll: PllSpeed::Fast,
            trajectory_symbols: 0,
            eq: phaseplane::EqParams {
                enabled: eq,
                ..phaseplane::EqParams::default()
            },
            ..phaseplane::DemodParams::default()
        };
        let c =
            phaseplane::demodulate(&s, &Selection::default(), &cli, &sa_dsp::no_progress).unwrap();
        assert_eq!(r.symbols, c.symbols, "eq {eq}: symbols");
        assert_eq!(r.stats, c.stats, "eq {eq}: statistics");
        assert!(
            (r.stats.final_carrier_hz - 1900.0).abs() <= 6.0,
            "eq {eq}: final {}",
            r.stats.final_carrier_hz
        );
    }
}

/// 8-PSK RRC 0.35 on `FC`, Es/N0 14 dB, 6 s, with `resid` of the signal's power in an
/// unmodulated residual carrier (as `sa-analysis/tests/p12t_common` `Rec`).
fn residual_record(resid: f64) -> sa_core::Signal {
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
        seed: 71,
    }) else {
        unreachable!()
    };
    let p = x.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / len as f64;
    let (a_mod, a_car) = ((1.0 - resid).sqrt() as f32, (resid * p).sqrt() as f32);
    let n0 = p / 10f64.powf((14.0 - 10.0 * (SR / BR).log10()) / 10.0);
    let Samples::Complex(n) = sa_gen::white_noise(len, n0.sqrt(), true, 171) else {
        unreachable!()
    };
    let y: Vec<Complex32> = (0..len)
        .map(|i| {
            let ph = std::f64::consts::TAU * FC * (i as f64 / SR);
            x[i] * a_mod + Complex32::from_polar(a_car, ph as f32) + n[i]
        })
        .collect();
    sa_core::Signal::new(Samples::Complex(y.into()), SR, "p12t residual")
}

/// The texts of a frame's shapes.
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

/// One frame of the window at `time` with `events` (a Demod request is run at once):
/// the texts drawn.
fn residual_frame(
    ctx: &egui::Context,
    time: f64,
    events: Vec<egui::Event>,
    w: &mut PhasePlaneWin,
    s: &sa_core::Signal,
) -> Vec<(String, Rect)> {
    let input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1000.0))),
        time: Some(time),
        events,
        ..Default::default()
    };
    let mut acts = Vec::new();
    let out = ctx.run_ui(input, |ui| {
        acts.extend(w.ui(ui, &SignalParams::default(), &[]));
    });
    for a in &acts {
        match a {
            PpAction::Demod => {
                let r = phaseplane::demodulate(s, &w.demod_sel(), &w.params, &sa_dsp::no_progress)
                    .unwrap();
                w.set_result(r);
            }
            PpAction::Preview(_) => w.preview_failed(None),
            PpAction::Spectrum => w.sp_computing = false,
            _ => {}
        }
    }
    let texts = shape_texts(&out);
    out.drop_without_applying_deltas();
    texts
}

/// The window on `s` (default PLL Fast, single run, n-Ary 8, equalizer `eq`) after its run
/// and a few frames, with its context, the time and the last frame's texts.
fn residual_window(
    s: &sa_core::Signal,
    eq: bool,
) -> (PhasePlaneWin, egui::Context, f64, Vec<(String, Rect)>) {
    let mut sh = Shared::default();
    sh.set_br(BR);
    sh.set_sc(FC);
    let mut w = PhasePlaneWin::new(
        13,
        DocId(1),
        "p12t residual".into(),
        Selection::default(),
        &SignalParams::default(),
        &sh,
        0.0,
    );
    w.single_run_defaults();
    w.params.n_ary = 8;
    w.sample_rate = SR;
    w.life = false;
    w.params.eq.enabled = eq;
    w.dirty = true;
    let ctx = egui::Context::default();
    let mut t = 0.0;
    let mut texts = Vec::new();
    for _ in 0..4 {
        texts = residual_frame(&ctx, t, Vec::new(), &mut w, s);
        t += 0.05;
    }
    assert!(w.result.is_some(), "a result");
    (w, ctx, t, texts)
}

/// Rest the pointer at `at` (after moving it away first: a fresh hover) for 1.5 s (three
/// times egui's delay): the status details (`Br = …`) if they showed.
fn hover_details(
    ctx: &egui::Context,
    mut t: f64,
    w: &mut PhasePlaneWin,
    s: &sa_core::Signal,
    at: Pos2,
) -> Option<String> {
    residual_frame(
        ctx,
        t,
        vec![egui::Event::PointerMoved(Pos2::new(1590.0, 990.0))],
        w,
        s,
    );
    t += 0.1;
    residual_frame(ctx, t, vec![egui::Event::PointerMoved(at)], w, s);
    for _ in 0..30 {
        t += 0.05;
        let texts = residual_frame(ctx, t, Vec::new(), w, s);
        if let Some((x, _)) = texts.iter().find(|(x, _)| x.starts_with("Br = ")) {
            return Some(x.clone());
        }
    }
    None
}

/// The status bar's `F = …` text and its rectangle.
fn f_field(texts: &[(String, Rect)]) -> Rect {
    texts
        .iter()
        .find(|(x, _)| x.starts_with("F = "))
        .map(|(_, r)| *r)
        .expect("the status bar's F field")
}

/// P-12 follow-up in the window (default PLL Fast, single run, n-Ary 8), with and without
/// the equalizer, on an 8-PSK at Es/N0 14 dB with 10 % of its power in a residual carrier and
/// on the same PSK without one:
/// - the result reports the removal (share within 0.04 of 0.10) only with the carrier;
/// - the displayed constellation is raw: with the carrier the stored symbols' mean holds
///   5…20 % of their power after the first 1.5 s (the cloud is off the origin), without it
///   under 1 %;
/// - hovering the status bar (its F field, beside the text: see
///   `status_details_show_over_the_status_text`) shows the details; they contain
///   `Residual carrier removed (x %): MER without it` with the result's share only with the
///   carrier (and the details are shown in both cases, so the absence is no missing hover).
#[test]
fn residual_carrier_status_and_raw_display_in_the_window() {
    let mut fails = Vec::new();
    for resid in [0.1, 0.0] {
        let s = residual_record(resid);
        for eq in [false, true] {
            let (mut w, ctx, t, texts) = residual_window(&s, eq);
            let r = w.result.as_ref().expect("a result");
            let share = r.stats.residual_carrier_share;
            let from = (1.5 * BR) as usize;
            let syms = &r.symbols[from.min(r.symbols.len())..];
            let n = syms.len().max(1) as f64;
            let (mut re, mut im, mut pw) = (0.0f64, 0.0f64, 0.0f64);
            for v in syms {
                re += f64::from(v.z.re);
                im += f64::from(v.z.im);
                pw += f64::from(v.z.norm_sqr());
            }
            let shown = (re * re + im * im) / (n * n) / (pw / n).max(1e-30);
            let f = f_field(&texts);
            let at = Pos2::new(f.max.x + 50.0, f.center().y);
            let details = hover_details(&ctx, t, &mut w, &s, at);
            let tag = format!("residual {resid} eq {eq}");
            println!("{tag}: removed {share:?}, shown mean share {shown:.4}, details {details:?}");
            let Some(details) = details else {
                fails.push(format!("{tag}: the status details never showed"));
                continue;
            };
            let has = details.contains("Residual carrier removed (");
            let ok = if resid > 0.0 {
                share.is_some_and(|x| {
                    (x - 0.1).abs() <= 0.04
                        && details.contains(&format!(
                            "Residual carrier removed ({:.1} %): MER without it",
                            100.0 * x
                        ))
                }) && (0.05..0.2).contains(&shown)
            } else {
                share.is_none() && !has && shown < 0.01
            };
            if !ok {
                fails.push(format!(
                    "{tag}: removed {share:?}, shown {shown:.4}, details {details:?}"
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Found while testing the residual carrier's status line (U-36, not P-12; the status bar
/// code is main's): the PhasePlane status details show when the pointer rests on the status
/// bar beside its texts, but not on the texts themselves (`F = …`, the file name): the
/// labels are selectable, so they take the hover from the bar's response. Expected: the
/// details show over the `F = …` text too.
#[test]
#[ignore = "BUG (U-36): the PhasePlane status details do not show while the pointer is on the status bar's text labels"]
fn status_details_show_over_the_status_text() {
    let s = residual_record(0.1);
    let (mut w, ctx, t, texts) = residual_window(&s, false);
    let f = f_field(&texts);
    let beside = hover_details(&ctx, t, &mut w, &s, Pos2::new(f.max.x + 50.0, f.center().y));
    assert!(beside.is_some(), "the details show beside the text");
    let over = hover_details(&ctx, t + 3.0, &mut w, &s, f.center());
    assert!(
        over.is_some(),
        "the details do not show over the F = … text"
    );
}
