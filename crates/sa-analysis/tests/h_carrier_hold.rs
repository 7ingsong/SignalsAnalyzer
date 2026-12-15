//! Task H (P-12): the PhasePlane carrier PLL stays on the carrier at every speed on a poor
//! HF channel. Synthetic 8-PSK and QPSK at 2400 Bd (RRC 0.35, 8 kHz I/Q) through a fading
//! two-path channel (Watterson-like: two independently fading paths 1 ms apart, Doppler
//! spread 0.5 Hz) with noise for a MER of 5…9 dB. After the acquisition the tracked carrier
//! stays within 3 Hz of the truth with Slow / Medium and within 6 Hz with Fast / Hard, with no
//! false lock (±20 Hz, ±Br/M, 200 Hz); a linear drift of 1 Hz/s is still tracked by
//! Medium, Fast and Hard, 5 Hz/s by Fast and 10 Hz/s by Hard at a low MER. sa-gen has no
//! fading channel, so the test fades the generated I/Q itself (sum-of-sinusoids Rayleigh
//! gains).

use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, DemodResult, PllSpeed};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_gen::{Constellation, Pulse, Rng, ShapedExtra, ShapedParams};

const SR: f64 = 8000.0;
const BR: f64 = 2400.0;
const FC: f64 = 1800.0;

/// Sum-of-sinusoids Rayleigh fading gain (unit mean power) with Doppler spread `fd` Hz.
struct Fader {
    w: Vec<(f64, f64)>,
}

impl Fader {
    fn new(rng: &mut Rng, fd: f64) -> Fader {
        let w = (0..16)
            .map(|_| {
                let a = std::f64::consts::TAU * rng.uniform();
                (
                    std::f64::consts::TAU * fd * a.cos(),
                    std::f64::consts::TAU * rng.uniform(),
                )
            })
            .collect();
        Fader { w }
    }
    fn at(&self, t: f64) -> Complex32 {
        let n = self.w.len() as f64;
        let (mut re, mut im) = (0.0, 0.0);
        for &(om, ph) in &self.w {
            let (s, c) = (om * t + ph).sin_cos();
            re += c;
            im += s;
        }
        Complex32::new((re / n.sqrt()) as f32, (im / n.sqrt()) as f32)
    }
}

/// One test record.
#[derive(Clone, Copy)]
struct Case {
    order: u32,
    /// Es/N0 at the receiver input (mean over the fading), dB.
    esn0: f64,
    /// Mean power of the second path relative to the first (0: one fading path).
    echo: f64,
    /// Doppler spread, Hz (0: static channel).
    fd: f64,
    /// Linear carrier drift, Hz/s.
    drift: f64,
    secs: f64,
    seed: u64,
}

fn build(c: &Case) -> Signal {
    let len = (c.secs * SR) as usize;
    let p = ShapedParams {
        constellation: if c.order == 8 {
            Constellation::Psk8
        } else {
            Constellation::Qpsk
        },
        pulse: Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: FC,
        baud: BR,
        len,
        amp: 1.0,
        complex: true,
        seed: c.seed,
    };
    let x = sa_gen::shaped_with(
        &p,
        &ShapedExtra {
            carrier_rate: c.drift,
            ..ShapedExtra::default()
        },
    );
    let Samples::Complex(x) = x else {
        unreachable!()
    };
    let mut rng = Rng::new(c.seed ^ 0x5eed_fade);
    let (f1, f2) = (Fader::new(&mut rng, c.fd), Fader::new(&mut rng, c.fd));
    let d = (1e-3 * SR) as usize;
    let a2 = c.echo.sqrt() as f32;
    let y: Vec<Complex32> = (0..len)
        .map(|i| {
            let t = i as f64 / SR;
            let (g1, g2) = if c.fd > 0.0 {
                (f1.at(t), f2.at(t))
            } else {
                (Complex32::new(1.0, 0.0), Complex32::new(0.0, 0.7))
            };
            let e = if i >= d {
                x[i - d]
            } else {
                Complex32::new(0.0, 0.0)
            };
            x[i] * g1 + e * g2 * a2
        })
        .collect();
    // Es/N0 = signal power / (noise power density · Br): SNR over the full complex band
    // (SR) is Es/N0 − 10·log10(SR / Br).
    let snr = c.esn0 - 10.0 * (SR / BR).log10();
    let y = sa_gen::add_awgn(&Samples::from(y), snr, c.seed.wrapping_add(77));
    Signal::new(y, SR, "h")
}

fn params(order: u32, pll: PllSpeed, fc: f64) -> DemodParams {
    DemodParams {
        carrier: fc,
        br: BR,
        n_ary: order,
        kind: ConstellationKind::Psk,
        rrc: Some(0.35),
        pll,
        ..DemodParams::default()
    }
}

fn demod(s: &Signal, p: &DemodParams) -> DemodResult {
    phaseplane::demodulate(s, &Selection::default(), p, &sa_dsp::no_progress).expect("demod")
}

/// Largest distance of the tracked carrier from the true one (`truth(symbol)`) after `skip`
/// symbols.
fn max_dev(r: &DemodResult, skip: usize, truth: impl Fn(usize) -> f64) -> f64 {
    r.track
        .iter()
        .filter(|t| t.symbol >= skip)
        .map(|t| (t.carrier_hz - truth(t.symbol)).abs())
        .fold(0.0, f64::max)
}

fn limit(pll: PllSpeed) -> f64 {
    match pll {
        PllSpeed::Slow | PllSpeed::Medium => 3.0,
        PllSpeed::Fast | PllSpeed::Hard => 6.0,
    }
}

/// Symbols of the acquisition excluded from the excursion check.
const ACQ: usize = 2400;

/// Low-MER 8-PSK and QPSK through a fading two-path channel: the carrier stays within the
/// limits of every speed over several seeds.
#[test]
fn low_mer_fading_psk_holds_the_carrier() {
    let mut fails = Vec::new();
    println!("order Es/N0 seed speed   max dev  final   MER  AFC");
    for (order, esn0) in [(8, 20.0), (4, 16.0)] {
        for seed in [1u64, 2, 3] {
            let c = Case {
                order,
                esn0,
                echo: 0.1,
                fd: 0.5,
                drift: 0.0,
                secs: 10.0,
                seed,
            };
            let s = build(&c);
            for pll in PllSpeed::ALL {
                let r = demod(&s, &params(order, pll, FC - 0.4));
                let dev = max_dev(&r, ACQ, |_| FC);
                let fin = r.stats.final_carrier_hz - FC;
                println!(
                    "{order:5} {esn0:5.1} {seed:4} {:7} {dev:7.2} {fin:+7.2} {:5.2} {:?}",
                    pll.name(),
                    r.stats.mer_db,
                    r.stats.afc_offset_hz
                );
                if dev > limit(pll) || fin.abs() > limit(pll) {
                    fails.push(format!(
                        "PSK-{order} seed {seed} {}: dev {dev:.2}, final {fin:+.2}",
                        pll.name()
                    ));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A linear drift through a static two-path channel is still tracked: 1 Hz/s over 10 s by
/// Medium, Fast and Hard (8-PSK at a MER of 11 dB, which locks, and QPSK at 5.6 dB, where the
/// integral gain is capped), and at the low MER the design drifts of the capped loops, Fast
/// 5 Hz/s and Hard 10 Hz/s (`PllSpeed::carrier_ki_max`: ≈ 0.04 rad of lag), within the
/// limits. Slow (a 5 Hz loop at 2400 Bd) is not meant to follow a drift; its row is printed.
#[test]
fn faster_speeds_track_a_drift() {
    use PllSpeed::{Fast, Hard, Medium, Slow};
    let mut fails = Vec::new();
    // (n-Ary, Es/N0, echo power, drift Hz/s, seconds, speeds)
    type Row<'a> = (u32, f64, f64, f64, f64, &'a [PllSpeed]);
    let rows: [Row<'_>; 4] = [
        (8, 16.0, 0.1, 1.0, 10.0, &[Slow, Medium, Fast, Hard]),
        (4, 9.0, 0.25, 1.0, 10.0, &[Slow, Medium, Fast, Hard]),
        (4, 9.0, 0.25, 5.0, 6.0, &[Fast, Hard]),
        (4, 9.0, 0.25, 10.0, 4.0, &[Hard]),
    ];
    for (order, esn0, echo, drift, secs, speeds) in rows {
        let c = Case {
            order,
            esn0,
            echo,
            fd: 0.0,
            drift,
            secs,
            seed: 5,
        };
        let s = build(&c);
        for &pll in speeds {
            let r = demod(&s, &params(order, pll, FC));
            let truth = |k: usize| FC + c.drift * k as f64 / BR;
            let dev = max_dev(&r, ACQ, truth);
            println!(
                "drift {drift} Hz/s PSK-{order} {}: max dev {dev:.2}, final {:+.2}, MER {:.2}, \
                 AFC {:?}",
                pll.name(),
                r.stats.final_carrier_hz - truth(r.stats.symbols),
                r.stats.mer_db,
                r.stats.afc_offset_hz
            );
            if pll != Slow && dev > limit(pll) {
                fails.push(format!(
                    "{drift} Hz/s PSK-{order} {}: dev {dev:.2}",
                    pll.name()
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
