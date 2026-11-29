//! M4 tester: Angles mode and histogram (P-16, P-17, §13.5), relative constellation of
//! π/4-DQPSK, and differential decoding of DBPSK / DQPSK (P-21).
//!
//! * DCF77-like PSK (§14: carrier ≈ 1493 Hz, clock ≈ 646 Hz, ±15° — the real DCF77 uses
//!   ±15.6°): absolute angle histogram peaks at ±15.6° within 1°, relative at 0 / ±31.2°.
//! * PSK-9 / PSK-17: peaks at multiples of 360/n within 1°.

mod m4t_common;
use m4t_common::*;
use sa_analysis::phaseplane::{DemodResult, PllSpeed, bits};

const DCF_FC: f64 = 1493.0;
const DCF_BR: f64 = 645.833;
const DCF_DEG: f64 = 15.6;

fn dcf77(pulse_rrc: bool, esn0: f64, seed: u64) -> (sa_core::Signal, Vec<u32>) {
    let mut sp = Spec::new(Modu::BPSK, Some(esn0), seed);
    sp.fc = DCF_FC;
    sp.br = DCF_BR;
    sp.alpha = if pulse_rrc { Some(0.35) } else { None };
    sp.nsym = 6000;
    let n = (sp.nsym as f64) as usize + 10;
    let idx = random_indices(n, 2, seed);
    let a = DCF_DEG.to_radians();
    sp.extra.symbols = Some(
        idx.iter()
            .map(|&i| {
                let p = if i == 0 { a } else { -a };
                (p.cos(), p.sin())
            })
            .collect(),
    );
    sp.build()
}

fn near(peaks: &[f64], want: f64, tol: f64) -> bool {
    peaks.iter().any(|p| {
        let d = (p - want + 540.0).rem_euclid(360.0) - 180.0;
        d.abs() <= tol
    })
}

/// The `n` strongest peaks of the angle histogram (720 bins of 0.5°), found on a ±3° box-
/// smoothed copy (at least `min_sep` degrees apart) and refined by the centroid of the raw
/// counts within ±4° — the mode of a noisy 0.5° histogram jitters by about a degree.
fn refined_peaks(r: &DemodResult, relative: bool, n: usize, min_sep: f64) -> Vec<f64> {
    let bins = 720usize;
    let h = r.angle_histogram(relative, bins);
    let at = |k: isize| f64::from(h.counts[k.rem_euclid(bins as isize) as usize]);
    let sm: Vec<f64> = (0..bins as isize)
        .map(|k| (-6..=6).map(|d| at(k + d)).sum())
        .collect();
    let mut order: Vec<usize> = (0..bins)
        .filter(|&k| {
            let l = sm[(k + bins - 1) % bins];
            let r = sm[(k + 1) % bins];
            sm[k] >= l && sm[k] > r
        })
        .collect();
    order.sort_by(|&a, &b| sm[b].total_cmp(&sm[a]));
    let mut out: Vec<f64> = Vec::new();
    let total: f64 = h.counts.iter().map(|&c| f64::from(c)).sum();
    for k in order {
        if out.len() == n || sm[k] < 0.1 * total / n as f64 {
            break;
        }
        let (mut sx, mut sw) = (0.0, 0.0);
        for d in -8..=8isize {
            let c = at(k as isize + d);
            sx += c * (h.centre(k) + d as f64 * h.bin_deg);
            sw += c;
        }
        let a = (sx / sw + 540.0).rem_euclid(360.0) - 180.0;
        if out
            .iter()
            .all(|&o| ((o - a + 540.0).rem_euclid(360.0) - 180.0).abs() >= min_sep)
        {
            out.push(a);
        }
    }
    out
}

#[test]
fn dcf77_like_plus_minus_15_6_degrees() {
    for (rrc, esn0) in [(true, 25.0), (true, 15.0)] {
        let (s, _) = dcf77(rrc, esn0, 61);
        // §13.5: PLL Medium for the capture, then Slow; n-Ary 2 (decisions all on one point).
        for pll in [PllSpeed::Medium, PllSpeed::Slow] {
            let mut dp = Modu::BPSK.dp(DCF_FC + 2.0, DCF_BR);
            dp.pll = pll;
            if !rrc {
                dp.rrc = None;
            }
            let r = demod(&s, &dp);
            let abs = refined_peaks(&r, false, 2, 10.0);
            let rel = refined_peaks(&r, true, 3, 10.0);
            println!(
                "DCF77-like rrc {rrc} Es/N0 {esn0} {pll:?}: abs peaks {abs:.2?} rel peaks {rel:.2?} lock {:.2} final Fc {:.3}",
                r.stats.carrier_lock, r.stats.final_carrier_hz
            );
            assert_eq!(abs.len(), 2, "{abs:?}");
            assert!(
                near(&abs, DCF_DEG, 1.0) && near(&abs, -DCF_DEG, 1.0),
                "{abs:?}"
            );
            // Relative peaks 0 / ±31.2° are resolvable only at high SNR (σ_rel ≈ 10° at 15 dB).
            if esn0 >= 20.0 {
                assert!(near(&rel, 0.0, 1.0), "{rel:?}");
                assert!(
                    near(&rel, 2.0 * DCF_DEG, 1.5) && near(&rel, -2.0 * DCF_DEG, 1.5),
                    "{rel:?}"
                );
            }
            assert!(
                (r.stats.final_carrier_hz - DCF_FC).abs() < 0.2,
                "{:?}",
                r.stats
            );
        }
        // n-Ary 1 (carrier PLL off): the relative histogram still shows 0 and ±31.2°.
        let mut dp = Modu::BPSK.dp(DCF_FC, DCF_BR);
        dp.n_ary = 1;
        if !rrc {
            dp.rrc = None;
        }
        let r = demod(&s, &dp);
        let rel = refined_peaks(&r, true, 3, 10.0);
        println!("  n-Ary 1: rel peaks {rel:.2?}");
        assert!(
            esn0 < 20.0
                || near(&rel, 0.0, 1.0)
                    && near(&rel, 2.0 * DCF_DEG, 1.5)
                    && near(&rel, -2.0 * DCF_DEG, 1.5),
            "{rel:?}"
        );
    }
}

#[test]
fn psk9_and_psk17_angle_sets() {
    for (n, esn0) in [(9u32, 30.0), (17, 35.0)] {
        let m = Modu::psk(n);
        let mut sp = Spec::new(m, Some(esn0), 62);
        sp.nsym = 20_000;
        let (s, src) = sp.build();
        let r = demod(&s, &m.dp(sp.fc + 3.0, sp.br));
        let pk = refined_peaks(&r, false, n as usize, 10.0);
        let step = 360.0 / f64::from(n);
        let worst = pk
            .iter()
            .map(|a| {
                let k = (a / step).round();
                (a - k * step).abs()
            })
            .fold(0.0f64, f64::max);
        let b = measure_ber(&r, &src, 2000, 1000);
        println!(
            "PSK-{n}: {} peaks, worst |peak − k·{step:.2}°| = {worst:.2}°, MER {:.2}, SER {:.1e}, locked {}, final Fc err {:+.2} Hz",
            pk.len(),
            r.stats.mer_db,
            b.ser(),
            r.stats.carrier_locked,
            r.stats.final_carrier_hz - sp.fc
        );
        assert_eq!(pk.len(), n as usize, "PSK-{n}: {pk:?}");
        assert!(worst < 1.0, "PSK-{n}: {pk:?}");
        assert_eq!(b.sym_errors, 0, "PSK-{n}: {b:?}");
        // No Gray labels for n not a power of two: symbols via the 32-symbol code map.
        assert!(r.bits(false).is_empty());
        let txt = bits::format(&[], &r.indices(), bits::BitFormat::Symbols);
        let maxc = *bits::CODE_MAP.get(n as usize - 1).unwrap();
        assert!(txt.iter().all(|&ch| ch <= maxc && ch != b'?'));
    }
}

/// π/4-DQPSK demodulated as PSK-8: the relative constellation has 4 points at ±45°/±135°
/// (within 1°), and the phase steps equal the source dibits (step = 2m+1 eighths).
#[test]
fn pi4_dqpsk_relative_points_and_differential_bits() {
    for (esn0, complex) in [(25.0, false), (18.0, false), (25.0, true)] {
        let mut sp = Spec::new(Modu::PSK8, Some(esn0), 63);
        sp.complex = complex;
        sp.fc = if complex { 500.0 } else { 1800.0 };
        sp.nsym = 12_000;
        let (pts, ms) = sa_gen::pi4_dqpsk_points(sp.nsym + 10, 63);
        sp.extra.symbols = Some(pts);
        let (s, _) = sp.build();
        let r = demod(&s, &Modu::PSK8.dp(sp.fc - 4.0, sp.br));
        let rel = refined_peaks(&r, true, 4, 30.0);
        let mut sorted = rel.clone();
        sorted.sort_by(f64::total_cmp);
        println!("π/4-DQPSK Es/N0 {esn0} complex {complex}: relative peaks {sorted:.2?}");
        assert_eq!(sorted.len(), 4);
        for (a, w) in sorted.iter().zip([-135.0, -45.0, 45.0, 135.0]) {
            assert!((a - w).abs() < 1.0, "{sorted:?}");
        }
        // Steps (k_n − k_{n−1}) mod 8 vs 2·m_n + 1.
        let d = r.indices();
        let steps: Vec<u32> = d.windows(2).map(|w| (w[1] + 8 - w[0]) % 8).collect();
        let want: Vec<u32> = ms.iter().map(|&m| 2 * m + 1).collect();
        let (mut best, mut bo) = (usize::MAX, 0i64);
        for o in -4i64..8 {
            let e = (500..steps.len() - 2)
                .filter(|&k| {
                    let j = k as i64 + 1 + o;
                    j < 0 || j as usize >= want.len() || steps[k] != want[j as usize]
                })
                .count();
            if e < best {
                best = e;
                bo = o;
            }
        }
        let n = steps.len() - 502;
        println!("  step errors {best}/{n} (offset {bo})");
        if esn0 >= 25.0 {
            assert_eq!(best, 0);
        } else {
            assert!((best as f64) < 1e-3 * n as f64, "{best}/{n}");
        }
        // And the same via the bit stream API (differential Gray labels of PSK-8).
        let c = &r.constellation;
        let b = r.bits(true);
        assert_eq!(b.len(), 3 * (d.len() - 1));
        let lab: Vec<u32> = b
            .chunks(3)
            .map(|t| u32::from(t[0]) << 2 | u32::from(t[1]) << 1 | u32::from(t[2]))
            .collect();
        for (k, &l) in lab.iter().enumerate().skip(500).take(2000) {
            assert_eq!(l, c.label(steps[k]));
        }
    }
}

/// DBPSK / DQPSK / D8PSK: the data are the phase steps; the differential bit stream equals the
/// source data bits under any PLL rotation (also with a carrier offset), and the differential
/// BER is ≈ 2× the coherent one (theory for differentially decoded coherent PSK).
#[test]
fn differential_decoding_dbpsk_dqpsk_d8psk() {
    for (m, esn0_hi, esn0_lo) in [
        (Modu::BPSK, 20.0, 7.0),
        (Modu::QPSK, 20.0, 10.0),
        (Modu::PSK8, 25.0, 15.0),
    ] {
        for esn0 in [esn0_hi, esn0_lo] {
            let c = m.constellation();
            let mut sp = Spec::new(m, Some(esn0), 64);
            sp.nsym = 60_000;
            let data = random_indices(sp.nsym + 10, m.n, 65);
            let mut acc = 0u32;
            let sent: Vec<u32> = data
                .iter()
                .map(|&d| {
                    acc = (acc + d) % m.n;
                    acc
                })
                .collect();
            sp.extra.symbols = Some(points_of(&c, &sent));
            let (s, _) = sp.build();
            let r = demod(&s, &m.dp(sp.fc + 9.0, sp.br));
            let coh = measure_ber(&r, &sent, 1000, 1000);
            let (e, nb) = differential_bit_errors(&r, &sent, coh.offset, 1000);
            // Directly against the data: bits of step k (demod k−1 → k) = label(data[k + o]).
            let got = r.bits(true);
            let bps = m.bits() as usize;
            let o = coh.offset;
            let mut de = 0;
            let mut dn = 0;
            for k in 1000..r.symbols.len() - 4 {
                let want = c.label(data[(k as i64 + o) as usize]);
                for b in 0..bps {
                    let bit = (want >> (bps - 1 - b)) & 1;
                    de += usize::from(u32::from(got[(k - 1) * bps + b]) != bit);
                    dn += 1;
                }
            }
            let ratio = (e as f64 / nb as f64) / coh.ber().max(1e-12);
            println!(
                "D{}: Es/N0 {esn0}: coherent BER {:.2e} (slips {}), differential {:.2e} (vs data {:.2e}), ratio {ratio:.2}",
                m.name(),
                coh.ber(),
                coh.slips,
                e as f64 / nb as f64,
                de as f64 / dn as f64
            );
            assert_eq!(e, de, "two ways of counting");
            if esn0 == esn0_hi {
                assert_eq!(de, 0);
            } else {
                assert!((1.4..2.6).contains(&ratio), "ratio {ratio}");
            }
        }
    }
}

/// Rectangular chips (as the real DCF77 phase keying) demodulated with RRC off: the ±1.15·Br
/// low-pass rings on the rectangular Q component, so the strobe angle overshoots. BUG (see the
/// report): ±18.0° measured instead of ±15.6° (target within 1°); with n-Ary 1 / RRC on the
/// result is recorded for comparison.
#[test]
fn dcf77_rect_chips_with_rrc_off() {
    let (s, _) = dcf77(false, 25.0, 61);
    let mut off = Vec::new();
    for (label, rrc) in [
        ("RRC off", None),
        ("RRC 0.35", Some(0.35)),
        ("RRC 1.0", Some(1.0)),
    ] {
        let mut dp = Modu::BPSK.dp(DCF_FC + 2.0, DCF_BR);
        dp.rrc = rrc;
        let r = demod(&s, &dp);
        let abs = refined_peaks(&r, false, 2, 10.0);
        println!("rect chips, {label}: abs peaks {abs:.2?}");
        if rrc.is_none() {
            off = abs;
        }
    }
    assert!(
        near(&off, DCF_DEG, 1.0) && near(&off, -DCF_DEG, 1.0),
        "RRC off: {off:?}"
    );
}
