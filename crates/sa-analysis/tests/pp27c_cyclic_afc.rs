//! GitHub #27 follow-up (P-12 cyclic carrier check), quick cases: records on which the AFC
//! took a wrong X^M comb member (k·Br/M off) with the empirical near-edge gates and the coarse
//! estimate, and which the cyclic carrier check now gets right — through the comb pick, the
//! symbol-rate fallback (8-PSK at 10 dB); the first five failed with the gates (the 2-path
//! QPSK in 38 of 39 seeds, the QAM-16 in 26 of 39). The last two check the plumbing: a real
//! input (the wide front-end below its image) and RRC off (the buffer itself). The sweep is
//! `slow_pp27c_cyclic_afc.rs`.

use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, PllSpeed};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_gen::{Constellation as G, Pulse};

const BR: f64 = 1200.0;
const SPS: usize = 8;

struct Case {
    g: G,
    kind: ConstellationKind,
    n: u32,
    alpha: f64,
    /// RRC filter of the demodulator (`None`: off).
    rrc: Option<f64>,
    df: f64,
    /// Echo `(gain, phase)` one symbol late.
    echo: Option<(f64, f64)>,
    snr: f64,
    complex: bool,
    seed: u64,
}

/// The AFC's offset (Hz) on 4000 symbols of `c` (carrier 1.5·Br entered, Medium).
fn afc(c: &Case) -> Option<f64> {
    let sr = BR * SPS as f64;
    let fc = 1.5 * BR;
    let p = sa_gen::ShapedParams {
        constellation: c.g,
        pulse: Pulse::rrc(c.alpha),
        sample_rate: sr,
        carrier: fc + c.df,
        baud: BR,
        len: 4000 * SPS,
        amp: 0.3,
        complex: c.complex,
        seed: c.seed,
    };
    let x = sa_gen::shaped(&p);
    let y = match (&x, c.echo) {
        (Samples::Complex(v), Some((a, ph))) => {
            let gn = Complex32::from_polar(a as f32, ph as f32);
            let mut y = v.to_vec();
            for i in SPS..y.len() {
                y[i] += gn * v[i - SPS];
            }
            Samples::Complex(y.into())
        }
        _ => x,
    };
    // Es/N0 → the full-band S/N of `add_awgn` (a real record: half the band).
    let bw = if c.complex {
        SPS as f64
    } else {
        SPS as f64 / 2.0
    };
    let s = sa_gen::add_awgn(&y, c.snr - 10.0 * bw.log10(), c.seed ^ 0x5eed);
    let sig = Signal::new(s, sr, "pp27c");
    let dp = DemodParams {
        carrier: fc,
        br: BR,
        n_ary: c.n,
        kind: c.kind,
        rrc: c.rrc,
        pll: PllSpeed::Medium,
        max_symbols: 1,
        ..DemodParams::default()
    };
    phaseplane::demodulate(&sig, &Selection::default(), &dp, &sa_dsp::no_progress)
        .unwrap()
        .stats
        .afc_offset_hz
}

fn qpsk(alpha: f64, df: f64, echo: Option<(f64, f64)>, snr: f64, seed: u64) -> Case {
    Case {
        g: G::Qpsk,
        kind: ConstellationKind::Psk,
        n: 4,
        alpha,
        rrc: Some(alpha),
        df,
        echo,
        snr,
        complex: true,
        seed,
    }
}

#[test]
fn cyclic_check_picks_the_carrier_member() {
    let cases = [
        // Clean QPSK 0.21·Br off: the gates' ~1/10 sideline confusions (−43.5 Hz before).
        (
            "QPSK α 0.2 +256.5 Hz 20 dB",
            qpsk(0.2, 256.5, None, 20.0, 9),
        ),
        (
            "QPSK α 0.35 −256.5 Hz 6 dB",
            qpsk(0.35, -256.5, None, 6.0, 12),
        ),
        // Through a deep 2-path tilt (+111 Hz before).
        (
            "QPSK α 0.35 −189 Hz 2-path",
            qpsk(0.35, -189.0, Some((0.8, 2.0)), 10.0, 1),
        ),
        // The symbol-rate fallback (no dominant X^8 line at 10 dB; +21.7 Hz before).
        (
            "8-PSK α 0.2 −128.2 Hz 10 dB",
            Case {
                g: G::Psk8,
                kind: ConstellationKind::Psk,
                n: 8,
                alpha: 0.2,
                rrc: Some(0.2),
                df: -128.25,
                echo: None,
                snr: 10.0,
                complex: true,
                seed: 14,
            },
        ),
        (
            "QAM-16 α 0.35 −189 Hz 6 dB",
            Case {
                g: G::Qam16,
                kind: ConstellationKind::Qam16,
                n: 16,
                alpha: 0.35,
                rrc: Some(0.35),
                df: -189.0,
                echo: None,
                snr: 6.0,
                complex: true,
                seed: 1,
            },
        ),
        // A real record (the wide front-end below its image) and RRC off (the buffer).
        (
            "QPSK real α 0.35 +250 Hz",
            Case {
                complex: false,
                ..qpsk(0.35, 250.0, None, 15.0, 16)
            },
        ),
        (
            "QPSK RRC off α 0.35 −250 Hz",
            Case {
                rrc: None,
                ..qpsk(0.35, -250.0, None, 15.0, 17)
            },
        ),
    ];
    let mut fails = Vec::new();
    for (name, c) in &cases {
        let a = afc(c);
        println!("{name}: AFC {a:?}");
        if !a.is_some_and(|x| (x - c.df).abs() <= 0.005 * BR + 1.0) {
            fails.push(format!("{name}: AFC {a:?}, true {}", c.df));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// 4000 symbols of PSK-16 (sa-gen has none: RRC `alpha` shaped here), carrier 1.5·Br + `df`
/// (complex), through an optional echo one symbol late, Es/N0 `snr` dB.
fn psk16(alpha: f64, df: f64, echo: Option<(f64, f64)>, snr: f64, seed: u64) -> Signal {
    let sr = BR * SPS as f64;
    let n = 4000 * SPS;
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x >> 60
    };
    let syms: Vec<Complex32> = (0..4000)
        .map(|_| Complex32::from_polar(0.3, (std::f64::consts::TAU * next() as f64 / 16.0) as f32))
        .collect();
    let span = 8 * SPS as isize;
    let taps: Vec<f32> = (-span..=span)
        .map(|i| sa_gen::rrc(i as f64 / SPS as f64, alpha) as f32)
        .collect();
    let mut y = vec![Complex32::new(0.0, 0.0); n];
    for (k, a) in syms.iter().enumerate() {
        let c = (k * SPS + SPS / 2) as isize;
        for (j, t) in taps.iter().enumerate() {
            let i = c + j as isize - span;
            if (0..n as isize).contains(&i) {
                y[i as usize] += a * *t;
            }
        }
    }
    if let Some((g, ph)) = echo {
        let gn = Complex32::from_polar(g as f32, ph as f32);
        for i in (SPS..n).rev() {
            let d = y[i - SPS];
            y[i] += gn * d;
        }
    }
    let fc = 1.5 * BR + df;
    for (i, v) in y.iter_mut().enumerate() {
        *v *= Complex32::from_polar(1.0, (std::f64::consts::TAU * fc * i as f64 / sr) as f32);
    }
    let s = sa_gen::add_awgn(
        &Samples::Complex(y.into()),
        snr - 10.0 * (SPS as f64).log10(),
        seed ^ 0x5eed,
    );
    Signal::new(s, sr, "psk16")
}

/// P-12 review: PSK-16's half comb step (Br/32) is under the cyclic estimate's multipath
/// bias, so the check is not used there (`CYCLIC_MAX_ORDER`): the AFC is right or abstains,
/// never a comb member Br/16 off, clean and through a 2-path tilt.
#[test]
fn psk16_keeps_the_coarse_comb_pick() {
    let mut fails = Vec::new();
    for (df, echo, seed) in [
        (60.0, None, 21u64),
        (-96.0, None, 22),
        (60.0, Some((0.7, 2.0)), 23),
        (-96.0, Some((0.7, -1.0)), 24),
    ] {
        let s = psk16(0.35, df, echo, 25.0, seed);
        let dp = DemodParams {
            carrier: 1.5 * BR,
            br: BR,
            n_ary: 16,
            kind: ConstellationKind::Psk,
            rrc: Some(0.35),
            pll: PllSpeed::Medium,
            max_symbols: 1,
            ..DemodParams::default()
        };
        let a = phaseplane::demodulate(&s, &Selection::default(), &dp, &sa_dsp::no_progress)
            .unwrap()
            .stats
            .afc_offset_hz;
        println!("PSK-16 {df} Hz echo {echo:?}: AFC {a:?}");
        if a.is_some_and(|x| (x - df).abs() > 0.005 * BR + 1.0) {
            fails.push(format!("{df} Hz echo {echo:?}: AFC {a:?}"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
