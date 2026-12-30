//! Tester U-26 — golden error rates of the FSK dem with and without the input filter:
//! * LPF (cut-off = Br) on rectangular MFSK-4 / MFSK-8 and FSK-2 sent through the phase
//!   detector without its own LPF (the discriminator noise stays), several Es/N0;
//! * RRC (Br, α) on an RRC-shaped frequency track (FSK-2 and 4-level) in white noise — the
//!   matched-filter case the RRC is made for — against no filter and against the LPF.
//!
//! The filter runs as ▶F does: `filter_input` on the V fragment + margin, then
//! `demodulate_at` on the crop.

mod m5t_common;

use m5t_common::*;
use sa_analysis::fsk::{
    FskDemodParams, FskDemodResult, InputFilter, demodulate, demodulate_at, filter_input,
};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::FreqPulse;

fn rand_syms(n: usize, m: u32, seed: u64) -> Vec<u32> {
    let mut r = sa_gen::Rng::new(seed);
    (0..n)
        .map(|_| (r.next_u64() % u64::from(m)) as u32)
        .collect()
}

/// Demodulate `x` over `sel`, optionally through the input filter `f`.
fn run(x: &Signal, sel: &Selection, f: Option<InputFilter>, dp: &FskDemodParams) -> FskDemodResult {
    match f {
        None => demodulate(x, sel, dp, &no_progress).unwrap(),
        Some(f) => {
            let y = filter_input(x, sel, &f, &no_progress).unwrap();
            demodulate_at(&y.signal, y.offset, sel, dp, &no_progress).unwrap()
        }
    }
}

/// LPF golden: rectangular M-FSK, spacing = Br, phase detector without LPF; SER without the
/// input filter vs with the LPF at Br. The filtered SER is never worse (small allowance for
/// a few symbols); for MFSK-4 / 8 at Es/N0 ≥ 14 dB it is at most 0.3 of the unfiltered one
/// (FSK-2 gains little: the dem's integrate window already averages its long symbols).
#[test]
fn lpf_on_rect_mfsk_lowers_the_ser() {
    let sr = 8000.0;
    let mut fails = Vec::new();
    eprintln!("   M    Br  Es/N0   SER none    SER LPF=Br  SER LPF=0.75·Br");
    for (m, br) in [(2u32, 200.0), (4, 200.0), (8, 100.0)] {
        let nsym = 3000usize;
        let src = rand_syms(nsym, m, u64::from(m) + 40);
        let fc = 2000.0;
        let dev: Vec<f64> = src
            .iter()
            .map(|&s| (f64::from(s) - f64::from(m - 1) / 2.0) * br)
            .collect();
        let clean = fm(sr, fc, br, &dev, FreqPulse::Rect, false);
        let lo = fc - f64::from(m - 1) / 2.0 * br;
        let hi = fc + f64::from(m - 1) / 2.0 * br;
        let band = (lo - br, hi + br);
        // V fragment: all but the first and last 0.2 s.
        let len = clean.len();
        let sel = Selection::default().with_time((0.2 * sr) as usize, len - (0.2 * sr) as usize);
        for esn0 in [8.0, 11.0, 14.0, 18.0] {
            let x = awgn_esn0(&clean, sr, br, esn0, 77);
            let d = pd_full(&Signal::new(x, sr, "mfsk"), band, None, None, true).signal;
            let dp = FskDemodParams::new(br, m, lo, hi);
            let sps = sr / br;
            let s0 = ser(&run(&d, &sel, None, &dp), &src, sps).0;
            let s1 = ser(
                &run(&d, &sel, Some(InputFilter::Lpf { cutoff: br }), &dp),
                &src,
                sps,
            )
            .0;
            let s2 = ser(
                &run(&d, &sel, Some(InputFilter::Lpf { cutoff: 0.75 * br }), &dp),
                &src,
                sps,
            )
            .0;
            eprintln!("  {m:3} {br:5} {esn0:5}   {s0:.2e}    {s1:.2e}    {s2:.2e}");
            if s1 > s0 + 2.0 / nsym as f64 {
                fails.push(format!("M{m} {esn0} dB: LPF SER {s1} > none {s0}"));
            }
            if m >= 4 && esn0 >= 14.0 && s1 > 0.3 * s0 {
                fails.push(format!("M{m} {esn0} dB: LPF SER {s1} not ≤ 0.3 of {s0}"));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// A frequency track (discriminator output, Hz) of RRC-shaped symbols: levels `a_k` (Hz)
/// spaced one symbol apart, pulse `rrc(t/T, α)` truncated to ±8 symbols, plus white noise of
/// `noise_rms` Hz. Symbol `k` is centred at `(k + ½)·T`.
fn rrc_track(levels: &[f64], sr: f64, br: f64, alpha: f64, noise_rms: f64, seed: u64) -> Signal {
    let sps = sr / br;
    let n = ((levels.len() as f64) * sps) as usize;
    let mut y = vec![0.0f64; n];
    let span = 8.0;
    for (k, &a) in levels.iter().enumerate() {
        let c = (k as f64 + 0.5) * sps;
        let i0 = (c - span * sps).max(0.0) as usize;
        let i1 = ((c + span * sps) as usize).min(n);
        for (i, v) in y.iter_mut().enumerate().take(i1).skip(i0) {
            *v += a * sa_gen::rrc((i as f64 - c) / sps, alpha);
        }
    }
    let w = sa_gen::white_noise(n, noise_rms, false, seed);
    let w = w.as_real().unwrap();
    let v: Vec<f32> = y
        .iter()
        .zip(w.iter())
        .map(|(&a, &b)| a as f32 + b)
        .collect();
    Signal::new(v.into(), sr, "rrc-fsk")
}

/// Least-squares gain of the levels at the symbol centres (`y(c_k) ≈ g·a_k`): where the dem's
/// markers go for a given input (the RRC pulse's centre value is not 1, and the matched
/// filter's output is RC-shaped with another centre value).
fn level_gain(x: &Signal, levels: &[f64], sps: f64) -> f64 {
    let v = x.samples.as_real().unwrap();
    let (mut num, mut den) = (0.0, 0.0);
    for (k, &a) in levels.iter().enumerate().skip(10) {
        let i = ((k as f64 + 0.5) * sps).round() as usize;
        if i + 10 * sps as usize >= v.len() {
            break;
        }
        num += f64::from(v[i]) * a;
        den += a * a;
    }
    num / den
}

/// RRC golden: RRC-shaped symbols (α 0.35 and 0.5) in white discriminator noise. The matched
/// RRC input filter (same Br and α) removes the noise outside the band and turns the pulse
/// into a Nyquist (RC) pulse: wherever the unfiltered SER is ≥ 1 % the filtered one is at
/// least 3× lower at noise σ ≤ 3·A (FSK-2) / ≤ 2·A (4-level) and lower than unfiltered
/// everywhere; and not worse than the LPF at Br (allowance 1.25× + 2 symbols).
#[test]
fn rrc_on_rrc_shaped_fsk_lowers_the_ser() {
    let sr = 8000.0;
    let br = 100.0;
    let sps = sr / br;
    let mut fails = Vec::new();
    eprintln!("   M  α     σ/A   SER none    SER RRC     SER LPF=Br");
    for (m, alpha) in [(2u32, 0.35), (2, 0.5), (4, 0.5)] {
        let nsym = 4000usize;
        let src = rand_syms(nsym, m, u64::from(m) * 11 + (alpha * 100.0) as u64);
        let amp = 100.0; // Hz, outer levels ±amp
        let lv: Vec<f64> = src
            .iter()
            .map(|&s| (2.0 * f64::from(s) / f64::from(m - 1) - 1.0) * amp)
            .collect();
        let sel = Selection::default().with_time(20 * sps as usize, (nsym - 20) * sps as usize);
        let clean = rrc_track(&lv, sr, br, alpha, 0.0, 1);
        let rrc = InputFilter::Rrc { br, alpha };
        let lpf = InputFilter::Lpf { cutoff: br };
        // The markers for each path from the clean signal (as a user puts them on the level
        // clouds).
        let gains: Vec<f64> = [None, Some(rrc), Some(lpf)]
            .iter()
            .map(|f| match f {
                None => level_gain(&clean, &lv, sps),
                Some(f) => {
                    let y = filter_input(&clean, &Selection::default(), f, &no_progress).unwrap();
                    level_gain(&y.signal, &lv, sps)
                }
            })
            .collect();
        // Noise per sample relative to the outer level (full band 4 kHz vs Br 100 Hz).
        for rel in [1.0, 2.0, 3.0, 4.5] {
            let x = rrc_track(&lv, sr, br, alpha, rel * amp, 5 + rel as u64);
            let mut s = [0.0; 3];
            for (j, f) in [None, Some(rrc), Some(lpf)].into_iter().enumerate() {
                let g = gains[j] * amp;
                let dp = FskDemodParams::new(br, m, -g, g);
                s[j] = ser(&run(&x, &sel, f, &dp), &src, sps).0;
            }
            eprintln!(
                "  {m:2} {alpha:4} {rel:5}   {:.2e}    {:.2e}    {:.2e}",
                s[0], s[1], s[2]
            );
            let strong = if m == 2 { rel <= 3.0 } else { rel <= 2.0 };
            if s[0] >= 0.01 && (s[1] >= s[0] || (strong && s[1] > s[0] / 3.0)) {
                fails.push(format!(
                    "M{m} α{alpha} σ {rel}: RRC {} vs none {}",
                    s[1], s[0]
                ));
            }
            if s[1] > 1.25 * s[2] + 2.0 / nsym as f64 {
                fails.push(format!(
                    "M{m} α{alpha} σ {rel}: RRC {} vs LPF {}",
                    s[1], s[2]
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// The RRC filter does not move the decision instants: on the clean RRC-shaped track the
/// filtered dem decides every symbol right and its timing phase equals the unfiltered one
/// within 2 % of a symbol (zero phase, no time shift).
#[test]
fn rrc_keeps_the_timing() {
    let sr = 8000.0;
    let br = 100.0;
    let sps = sr / br;
    let src = rand_syms(1500, 2, 3);
    let lv: Vec<f64> = src
        .iter()
        .map(|&s| if s == 1 { 100.0 } else { -100.0 })
        .collect();
    let x = rrc_track(&lv, sr, br, 0.5, 0.0, 1);
    let sel = Selection::default().with_time(20 * sps as usize, 1480 * sps as usize);
    let dp = FskDemodParams::new(br, 2, -80.0, 80.0);
    let a = run(&x, &sel, None, &dp);
    let b = run(&x, &sel, Some(InputFilter::Rrc { br, alpha: 0.5 }), &dp);
    assert_eq!(ser(&b, &src, sps).0, 0.0);
    let d = (a.timing.phase - b.timing.phase).rem_euclid(1.0);
    let d = d.min(1.0 - d);
    eprintln!(
        "timing phase none {:.4}, RRC {:.4} (Δ {d:.4} symbol)",
        a.timing.phase, b.timing.phase
    );
    assert!(d < 0.02, "timing moved by {d} symbol");
    // Instants at the symbol centres (k + ½)·T within 2 % of a symbol.
    let worst = b
        .instants
        .iter()
        .map(|&t| {
            let f = (t / sps - 0.5).rem_euclid(1.0);
            f.min(1.0 - f)
        })
        .fold(0.0, f64::max);
    assert!(worst < 0.02, "instants off the centres by {worst} symbol");
}
