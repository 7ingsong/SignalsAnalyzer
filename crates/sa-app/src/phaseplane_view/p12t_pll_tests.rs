//! Tester, P-12 PLL follow-ups: app / CLI parity on a burst record. The PhasePlane window
//! demodulates a burst after a noise gap with its own default PLL (Fast, SA's Quick) exactly
//! as `sa demod psk --fc 1800 --br 2400 --n-ary 8 --pll fast [--eq]` (`sa-cli`
//! `tests/p12t_pll_cli.rs` checks the CLI against the same library parameters).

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
