//! Tester M5 — Count freqs (W-8, D-20…D-23) robustness matrix through the phase detector:
//! grid size N, fraction of channels used, SNR, Br vs spacing; systematic wrong answers;
//! SA-style errors.

mod m5t_common;

use m5t_common::*;
use rayon::prelude::*;
use sa_analysis::fsk::histogram::{self, CountFreqsError};
use sa_core::Signal;
use sa_gen::FreqPulse;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Outcome {
    Ok,
    /// Correct for the channels actually used (their gcd spacing hides the true grid).
    OkIdentifiable,
    Wrong(usize),
    Err(&'static str),
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

struct Case {
    n: usize,
    frac: f64,
    snr: f64,
    h: f64,
}

fn run_case(c: &Case, seed: u64, moff: f64) -> (Outcome, usize, f64, String) {
    let sr = 8000.0;
    // Spacing: 100 Hz up to 25 lines, then the grid fills ≈ 2400 Hz.
    let d = (2400.0 / (c.n as f64 - 1.0)).min(100.0);
    let br = d / c.h;
    let mut rng = sa_gen::Rng::new(seed);
    let mut used: Vec<usize> = vec![0, c.n - 1];
    for k in 1..c.n - 1 {
        if (rng.next_u64() % 1000) as f64 / 1000.0 < c.frac {
            used.push(k);
        }
    }
    used.sort_unstable();
    let g = used.windows(2).fold(0, |a, w| gcd(a, w[1] - w[0]));
    let ident = (c.n - 1) / g + 1;
    // Enough symbols for ≈ 12 hits per used channel, at least 400.
    let nsym = (12 * used.len()).max(400);
    let f0 = 2800.0 - 0.5 * (c.n as f64 - 1.0) * d - 1200.0;
    let mut dev = vec![0.0f64; nsym];
    for (i, v) in dev.iter_mut().enumerate() {
        let k = if i < 2 {
            used[i * (used.len() - 1)]
        } else {
            used[(rng.next_u64() % used.len() as u64) as usize]
        };
        *v = k as f64 * d;
    }
    let x = fm(sr, f0, br, &dev, FreqPulse::Rect, false);
    let span = (c.n as f64 - 1.0) * d;
    let band = (f0 - 4.0 * br.min(d) - d, f0 + span + 4.0 * br.min(d) + d);
    let x = awgn_inband(&x, sr, band.1 - band.0, c.snr, seed ^ 0x55);
    let f = pd(&Signal::new(x, sr, "cf"), band, Some(br));
    let r = histogram::count_freqs_values(real(&f), f0 + moff * d, f0 + span - moff * d);
    let diag = match &r {
        Ok(cf) => format!("used {:?}; peaks (channel, mass %): {}", used, {
            let tot: f64 = cf.peaks.iter().map(|p| p.mass).sum();
            cf.peaks
                .iter()
                .map(|p| format!("({:.2}, {:.1})", (p.pos - f0) / d, 100.0 * p.mass / tot))
                .collect::<Vec<_>>()
                .join(" ")
        }),
        Err(_) => format!("used {used:?}"),
    };
    let out = match r {
        Err(CountFreqsError::TooFew(k)) if ident < 4 && k == ident => Outcome::OkIdentifiable,
        Ok(cf) if cf.grid.n == c.n => Outcome::Ok,
        Ok(cf) if cf.grid.n == ident => Outcome::OkIdentifiable,
        Ok(cf) => Outcome::Wrong(cf.grid.n),
        Err(CountFreqsError::NotOnLine { .. }) => Outcome::Err("not on line"),
        Err(CountFreqsError::NoLines) => Outcome::Err("no lines"),
        Err(CountFreqsError::TooFew(_)) => Outcome::Err("too few"),
        Err(CountFreqsError::TooMany) => Outcome::Err("too many"),
        Err(CountFreqsError::MarkersTooClose) => Outcome::Err("too close"),
    };
    (out, ident, d, diag)
}

/// The matrix of the task: N × fraction × SNR × h. Prints a success table and the wrong
/// answers; asserts the D-22 promise (works with 20–30 % of channels) at SNR ≥ 15 dB.
#[test]
fn count_freqs_matrix() {
    let ns = [4usize, 8, 16, 32, 64, 66, 81, 128, 256];
    let fracs = [1.0, 0.5, 0.3, 0.2];
    let snrs = [10.0, 15.0, 20.0, 30.0];
    let hs = [1.0, 0.5, 2.0];
    let mut cases = Vec::new();
    for &n in &ns {
        for &frac in &fracs {
            for &snr in &snrs {
                for &h in &hs {
                    cases.push(Case { n, frac, snr, h });
                }
            }
        }
    }
    let t0 = std::time::Instant::now();
    let res: Vec<(Outcome, usize, f64, String)> = cases
        .par_iter()
        .enumerate()
        .map(|(i, c)| run_case(c, 1000 + i as u64, 0.02))
        .collect();
    println!(
        "{} cases in {:.1} s",
        cases.len(),
        t0.elapsed().as_secs_f64()
    );
    // Per N × fraction: successes out of (4 SNR × 3 h).
    println!("success (correct N or the identifiable grid) per N / fraction, all SNR and h:");
    println!("   N   100%   50%   30%   20%");
    for &n in &ns {
        let mut row = format!("{n:4}");
        for &fr in &fracs {
            let (mut ok, mut tot) = (0, 0);
            for (c, r) in cases.iter().zip(&res) {
                if c.n == n && c.frac == fr {
                    tot += 1;
                    if matches!(r.0, Outcome::Ok | Outcome::OkIdentifiable) {
                        ok += 1;
                    }
                }
            }
            row.push_str(&format!("  {ok:2}/{tot}"));
        }
        println!("{row}");
    }
    println!("success per SNR / h (all N, fractions):");
    for &snr in &snrs {
        let mut row = format!("  {snr:4} dB:");
        for &h in &hs {
            let (mut ok, mut tot) = (0, 0);
            for (c, r) in cases.iter().zip(&res) {
                if c.snr == snr && c.h == h {
                    tot += 1;
                    if matches!(r.0, Outcome::Ok | Outcome::OkIdentifiable) {
                        ok += 1;
                    }
                }
            }
            row.push_str(&format!("  h={h}: {ok:3}/{tot}"));
        }
        println!("{row}");
    }
    let mut wrong = 0;
    let mut wrong_d22 = 0;
    let mut tot_d22 = 0;
    let mut ok_d22 = 0;
    for (c, r) in cases.iter().zip(&res) {
        match r.0 {
            Outcome::Ok => {}
            Outcome::OkIdentifiable => println!(
                "  N {} {:3.0}% {} dB h {}: identifiable grid {} only (gcd of the used channels)",
                c.n,
                c.frac * 100.0,
                c.snr,
                c.h,
                r.1
            ),
            Outcome::Wrong(g) => {
                wrong += 1;
                let kind = if g == (c.n - 1) / 2 + 1 {
                    "N/2"
                } else if g == 2 * c.n - 1 {
                    "2N"
                } else if g + 1 == c.n || g == c.n + 1 {
                    "N±1"
                } else {
                    "other"
                };
                println!(
                    "  WRONG N {} {:3.0}% {} dB h {} (Δf {:.2}): grid {g} [{kind}], unflagged",
                    c.n,
                    c.frac * 100.0,
                    c.snr,
                    c.h,
                    r.2
                );
                if c.n <= 32 {
                    println!("        {}", r.3);
                }
            }
            Outcome::Err(e) => println!(
                "  error  N {} {:3.0}% {} dB h {} (Δf {:.2}): {e}",
                c.n,
                c.frac * 100.0,
                c.snr,
                c.h,
                r.2
            ),
        }
        if c.snr >= 15.0 && c.n >= 4 {
            tot_d22 += 1;
            if matches!(r.0, Outcome::Ok | Outcome::OkIdentifiable) {
                ok_d22 += 1;
            }
            if matches!(r.0, Outcome::Wrong(_)) {
                wrong_d22 += 1;
            }
        }
    }
    let rate = ok_d22 as f64 / tot_d22 as f64;
    println!(
        "SNR ≥ 15 dB: {ok_d22}/{tot_d22} = {:.1} % correct, {wrong_d22} silently wrong; all: {wrong} silently wrong",
        100.0 * rate
    );
    assert!(rate >= 0.9, "success {rate}");
    assert_eq!(wrong_d22, 0, "silently wrong grids at SNR ≥ 15 dB");
}

/// A discriminator-like series: `per` symbols per line on average, each a run of 20
/// samples at a random line of `lines` plus Gaussian noise σ `w`.
fn clusters(lines: &[f64], per: usize, w: f64, seed: u64) -> Vec<f32> {
    let mut r = sa_gen::Rng::new(seed);
    let mut out = Vec::new();
    for i in 0..lines.len() * per {
        let l = if i < lines.len() {
            lines[i]
        } else {
            lines[(r.next_u64() % lines.len() as u64) as usize]
        };
        for _ in 0..20 {
            let mut s = 0.0;
            for _ in 0..12 {
                s += (r.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            }
            out.push((l + (s - 6.0) * w) as f32);
        }
    }
    out
}

/// How far from the extreme lines may the markers be (the user places them by eye)?
#[test]
fn marker_snap_tolerance() {
    println!("marker offset from the extreme lines (fraction of Δf) → result, 100 %, 20 dB, h 1:");
    let mut table = Vec::new();
    for n in [4usize, 8, 16, 32, 128] {
        let mut row = format!("  N {n:3}:");
        for off in [0.02, 0.05, 0.1, 0.2, 0.3] {
            let c = Case {
                n,
                frac: 1.0,
                snr: 20.0,
                h: 1.0,
            };
            let (o, _, d, _) = run_case(&c, 77, off);
            row.push_str(&format!(" {off}·Δf ({:.1} Hz): {:?};", off * d, o));
            table.push((n, off, o));
        }
        println!("{row}");
    }
    // Markers 2 % of a step off the lines always snap.
    for (n, off, o) in table {
        if off <= 0.02 {
            assert_eq!(o, Outcome::Ok, "N {n}");
        }
    }
}

#[test]
fn sa_style_errors_and_limits() {
    let lines: Vec<f64> = (0..8).map(|k| 1000.0 + 50.0 * f64::from(k)).collect();
    let x = clusters(&lines, 300, 0.5, 1);
    // Markers between lines.
    let e = histogram::count_freqs_values(&x, 1025.0, 1350.0).unwrap_err();
    println!("marker 1 off a line: {e}");
    assert!(
        matches!(e, CountFreqsError::NotOnLine { marker: 1, .. }),
        "{e:?}"
    );
    let e = histogram::count_freqs_values(&x, 1350.0, 1025.0).unwrap_err();
    assert!(matches!(e, CountFreqsError::NotOnLine { .. }), "{e:?}");
    // Markers on the same line / swapped order.
    assert_eq!(
        histogram::count_freqs_values(&x, 1100.0, 1100.0).unwrap_err(),
        CountFreqsError::MarkersTooClose
    );
    assert_eq!(
        histogram::count_freqs_values(&x, 1350.0, 1000.0)
            .unwrap()
            .grid
            .n,
        8
    );
    // Adjacent lines: grid of 2 → "fewer than 4".
    let e = histogram::count_freqs_values(&x, 1000.0, 1050.0).unwrap_err();
    println!("two adjacent lines: {e:?} — {e}");
    assert!(matches!(e, CountFreqsError::TooFew(2)), "{e:?}");
    // 3 lines.
    assert_eq!(
        histogram::count_freqs_values(&x, 1000.0, 1100.0).unwrap_err(),
        CountFreqsError::TooFew(3)
    );
    // Exactly 4.
    assert_eq!(
        histogram::count_freqs_values(&x, 1000.0, 1150.0)
            .unwrap()
            .grid
            .n,
        4
    );
    // Large grids: 400 lines (all used) fit; 450 / 600 → "more than 400".
    for (n, want) in [
        (300usize, Some(300usize)),
        (400, Some(400)),
        (450, None),
        (600, None),
    ] {
        let l: Vec<f64> = (0..n).map(|k| 1000.0 + 5.0 * k as f64).collect();
        let x = clusters(&l, 60, 0.15, n as u64);
        let r = histogram::count_freqs_values(&x, l[0], l[n - 1]);
        println!("{n} lines (5 Hz): {:?}", r.as_ref().map(|c| c.grid.n));
        match want {
            Some(w) => assert_eq!(r.map(|c| c.grid.n), Ok(w), "{n}"),
            None => assert_eq!(r.unwrap_err(), CountFreqsError::TooMany, "{n}"),
        }
    }
    // Empty / NaN / constant input never panics.
    for v in [vec![], vec![f32::NAN; 100], vec![1000.0f32; 1000]] {
        let r = histogram::count_freqs_values(&v, 1000.0, 1350.0);
        println!("degenerate input ({} values): {r:?}", v.len());
        assert!(r.is_err());
    }
    let r = histogram::count_freqs_values(&x, f64::NAN, 1350.0);
    assert!(r.is_err());
}
