//! Tester, K-4 (0.15 follow-up): the order of a serial-tone modem's data measured on its
//! symbols (`classify::symbol_order::order_of`), on synthetic symbol streams with known
//! ground truth — no demodulator, so these run in the fast suite.
//!
//! * a noise sweep of BPSK / QPSK / 8-PSK (with and without a periodic BPSK sync): the clear
//!   order is the right one or none, never a wrong one;
//! * QAM-16/32/64 and 16-APSK at every SNR and under a sync of either order: never a clear
//!   order; 16-PSK / 32-PSK: never a clear order;
//! * the moments do not depend on the carrier phase or the gain, and a slow fading of a PSK
//!   does not read as rings (QAM-like);
//! * the fold finds a frame period 1 % off the nominal one;
//! * edge cases: empty, a few symbols, all zeros, NaN / ∞ symbols, frame periods 0, 1 and
//!   far beyond the record, a huge frame period — no panic, no order.

use std::f64::consts::{PI, TAU};

use sa_analysis::classify::symbol_order::{
    ORDER_CLEAR_8, ORDER_CLEAR_LOW, OrderReading, RADIAL_KURTOSIS_MIN, RING_SPLIT_MIN, order_of,
};
use sa_core::Complex32;

/// xorshift uniform in [0, 1).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f64 {
        let (a, b) = (self.u().max(1e-300), self.u());
        (-2.0 * a.ln()).sqrt() * (TAU * b).cos()
    }
    fn pick(&mut self, n: usize) -> usize {
        ((self.u() * n as f64) as usize).min(n - 1)
    }
}

fn psk(m: u32, offset: f64) -> Vec<(f64, f64)> {
    (0..m)
        .map(|k| {
            let a = TAU * f64::from(k) / f64::from(m) + offset;
            (a.cos(), a.sin())
        })
        .collect()
}

fn square_qam(side: i32) -> Vec<(f64, f64)> {
    let mut v = Vec::new();
    for i in 0..side {
        for q in 0..side {
            v.push((f64::from(2 * i - side + 1), f64::from(2 * q - side + 1)));
        }
    }
    v
}

fn qam32() -> Vec<(f64, f64)> {
    square_qam(6)
        .into_iter()
        .filter(|(x, y)| !(x.abs() == 5.0 && y.abs() == 5.0))
        .collect()
}

/// DVB-S2 16-APSK 4 + 12 (ring ratio 2.85 this time, the reviewer's case used 2.57).
fn apsk16() -> Vec<(f64, f64)> {
    let mut v = psk(4, PI / 4.0);
    v.extend(
        psk(12, PI / 12.0)
            .into_iter()
            .map(|(x, y)| (2.85 * x, 2.85 * y)),
    );
    v
}

/// Options of [`stream`].
#[derive(Clone, Copy)]
struct Opts {
    /// Symbols.
    n: usize,
    /// SNR per symbol, dB (`None`: noiseless).
    snr_db: Option<f64>,
    /// Frame length, symbols (`0`: no frame).
    frame: usize,
    /// Periodic sync at the start of each frame, symbols.
    sync: usize,
    /// Sync alphabet: 2 (BPSK) or 4 (QPSK).
    sync_order: u32,
    /// Carrier rotation per symbol, rad.
    spin: f64,
    /// Relative depth (0…1) of a sinusoidal amplitude fading over `fade_period` symbols.
    fade: f64,
    fade_period: f64,
    seed: u64,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts {
            n: 6144,
            snr_db: None,
            frame: 0,
            sync: 0,
            sync_order: 2,
            spin: 0.0007,
            fade: 0.0,
            fade_period: 1500.0,
            seed: 1,
        }
    }
}

/// Symbols drawn from `pts` (unit mean power) with an optional periodic sync, a slow carrier
/// rotation, a slow fading and complex Gaussian noise at the given SNR per symbol.
fn stream(pts: &[(f64, f64)], o: Opts) -> Vec<Complex32> {
    let p = (pts.iter().map(|(x, y)| x * x + y * y).sum::<f64>() / pts.len() as f64).sqrt();
    let mut r = Rng::new(o.seed);
    let sync_pts = psk(o.sync_order, if o.sync_order == 4 { PI / 4.0 } else { 0.0 });
    let sync: Vec<(f64, f64)> = (0..o.sync)
        .map(|_| sync_pts[r.pick(sync_pts.len())])
        .collect();
    let sigma = o
        .snr_db
        .map_or(0.0, |s| (0.5 / 10f64.powf(s / 10.0)).sqrt());
    (0..o.n)
        .map(|i| {
            let (x, y) = if o.frame > 0 && i % o.frame < o.sync {
                sync[i % o.frame]
            } else {
                let (x, y) = pts[r.pick(pts.len())];
                (x / p, y / p)
            };
            let g = 1.0 - o.fade * 0.5 * (1.0 + (TAU * i as f64 / o.fade_period).sin());
            let (c, s) = ((o.spin * i as f64).cos(), (o.spin * i as f64).sin());
            Complex32::new(
                (g * (x * c - y * s) + sigma * r.gauss()) as f32,
                (g * (x * s + y * c) + sigma * r.gauss()) as f32,
            )
        })
        .collect()
}

fn frame_of(o: &Opts) -> Option<usize> {
    (o.frame > 0).then_some(o.frame)
}

/// The clear order is `m` or none, never another.
fn right_or_none(r: &OrderReading, m: u32, what: &str) {
    assert!(
        r.clear_order().is_none() || r.clear_order() == Some(m),
        "{what}: wrong clear order: {r:?}"
    );
}

/// PSK-2/4/8 through a noise sweep (30 … −3 dB per symbol), plain and under an 80-symbol BPSK
/// sync in 256-symbol frames: a clear order is always the true one; down to the SNR where a
/// demodulator still runs (BPSK 3 dB, QPSK 8 dB, 8-PSK 14 dB) it is found.
#[test]
fn psk_noise_sweep_never_gives_a_wrong_order() {
    let mut found = Vec::new();
    for m in [2u32, 4, 8] {
        for (frame, sync) in [(0usize, 0usize), (256, 80)] {
            if m == 2 && sync > 0 {
                continue; // BPSK data under a BPSK sync: no periodic reading (rules).
            }
            for snr in [30.0, 20.0, 14.0, 10.0, 8.0, 6.0, 3.0, 0.0, -3.0] {
                for seed in [1u64, 2] {
                    let o = Opts {
                        snr_db: Some(snr),
                        frame,
                        sync,
                        seed: seed + 10 * u64::from(m),
                        ..Opts::default()
                    };
                    let r = order_of(&stream(&psk(m, PI / 8.0), o), frame_of(&o));
                    let what = format!("PSK-{m} sync {sync} at {snr} dB seed {seed}");
                    right_or_none(&r, m, &what);
                    assert!(!r.qam_like, "{what}: {r:?}");
                    let need = match m {
                        2 => 3.0,
                        4 => 8.0,
                        _ => 14.0,
                    };
                    if snr >= need {
                        assert_eq!(r.clear_order(), Some(m), "{what}: {r:?}");
                    }
                    if sync > 0 && snr >= 10.0 {
                        assert_eq!(r.periodic_positions, 80, "{what}: {r:?}");
                    }
                    if seed == 1 && sync == 0 {
                        found.push(format!("PSK-{m} {snr:>5} dB r{m} {:.3}", r.r(m)));
                    }
                }
            }
        }
    }
    println!("{}", found.join("\n"));
}

/// QAM-16/32/64 and 16-APSK at 40 … 0 dB, under a BPSK or a QPSK sync, also with a slow
/// fading: never a clear order. At 20 dB and above the modulus of a QAM reads rings
/// (QAM-like).
#[test]
fn qam_and_apsk_never_give_a_clear_order() {
    for (name, pts) in [
        ("16-QAM", square_qam(4)),
        ("32-QAM", qam32()),
        ("64-QAM", square_qam(8)),
        ("16-APSK", apsk16()),
    ] {
        for (frame, sync, sync_order) in [(0usize, 0usize, 2u32), (256, 80, 2), (200, 40, 4)] {
            for snr in [40.0, 30.0, 25.0, 20.0, 15.0, 10.0, 5.0, 0.0] {
                for fade in [0.0, 0.5] {
                    let o = Opts {
                        snr_db: Some(snr),
                        frame,
                        sync,
                        sync_order,
                        fade,
                        seed: 7 + snr as u64,
                        ..Opts::default()
                    };
                    let r = order_of(&stream(&pts, o), frame_of(&o));
                    let what = format!(
                        "{name} sync {sync}×{sync_order} frame {frame} fade {fade} at {snr} dB"
                    );
                    assert_eq!(r.clear_order(), None, "{what}: {r:?}");
                    if snr >= 20.0 {
                        assert!(r.qam_like, "{what}: {r:?}");
                        // 16-APSK's modulus kurtosis sits at 2.2-2.66 (seed and SNR), astride
                        // the bound; its two rings are found by the split instead: see
                        // `apsk16_rings_and_the_kurtosis_bound`.
                        if name != "16-APSK" {
                            assert!(r.radial_kurtosis < RADIAL_KURTOSIS_MIN, "{what}: {r:?}");
                        }
                    }
                }
            }
        }
    }
}

/// 8-PSK data under a 40-symbol QPSK sync (an X⁴ line of periodic symbols): the fold drops
/// the sync and the order is 8; QPSK data under a QPSK sync reads 4.
#[test]
fn psk_under_a_qpsk_sync() {
    for (m, seed) in [(8u32, 3u64), (4, 4)] {
        let o = Opts {
            snr_db: Some(20.0),
            frame: 200,
            sync: 40,
            sync_order: 4,
            seed,
            ..Opts::default()
        };
        let r = order_of(&stream(&psk(m, PI / 8.0), o), Some(200));
        assert_eq!(r.periodic_positions, 40, "PSK-{m}: {r:?}");
        assert_eq!(r.clear_order(), Some(m), "PSK-{m}: {r:?}");
    }
}

/// 16-PSK and 32-PSK, clean to 10 dB, plain and under a sync: no clear order (they are no
/// BPSK / QPSK / 8-PSK); the strongest measured moment stays below the 8-PSK bound.
#[test]
fn psk16_and_psk32_have_no_clear_order() {
    for m in [16u32, 32] {
        for (frame, sync) in [(0usize, 0usize), (256, 80)] {
            for snr in [None, Some(30.0), Some(20.0), Some(10.0)] {
                let o = Opts {
                    snr_db: snr,
                    frame,
                    sync,
                    seed: u64::from(m),
                    ..Opts::default()
                };
                let r = order_of(&stream(&psk(m, 0.1), o), frame_of(&o));
                let what = format!("PSK-{m} sync {sync} at {snr:?} dB");
                assert_eq!(r.clear_order(), None, "{what}: {r:?}");
                assert!(r.r(8) < ORDER_CLEAR_8, "{what}: {r:?}");
                assert!(!r.qam_like, "{what}: {r:?}");
            }
        }
    }
}

/// π/4-QPSK symbols (QPSK points rotated by π/4 on every other symbol: the constellation at
/// the symbol instants has 8 points): never a clear QPSK or BPSK. Reported for information —
/// the measurement sees the 8 points, as PhasePlane does.
#[test]
fn pi4_qpsk_symbols_are_no_clear_qpsk() {
    let mut r = Rng::new(5);
    let z: Vec<Complex32> = (0..6144)
        .map(|i| {
            let k = r.pick(4) as f64;
            let a = PI / 4.0 + PI / 2.0 * k + if i % 2 == 1 { PI / 4.0 } else { 0.0 };
            let s = 0.05;
            Complex32::new(
                (a.cos() + s * r.gauss()) as f32,
                (a.sin() + s * r.gauss()) as f32,
            )
        })
        .collect();
    let rd = order_of(&z, None);
    println!("π/4-QPSK: {rd:?}");
    assert!(
        !matches!(rd.clear_order(), Some(2 | 4)),
        "π/4-QPSK read as a clear BPSK / QPSK: {rd:?}"
    );
    assert!(!rd.qam_like, "{rd:?}");
}

/// The moments and the reading do not depend on a constant carrier phase or the gain.
#[test]
fn reading_is_phase_and_gain_invariant() {
    for (m, snr) in [(4u32, 15.0), (8, 20.0)] {
        let o = Opts {
            snr_db: Some(snr),
            frame: 256,
            sync: 80,
            seed: 9,
            ..Opts::default()
        };
        let z = stream(&psk(m, PI / 8.0), o);
        let base = order_of(&z, Some(256));
        for (phi, gain) in [(0.7f32, 1.0f32), (2.9, 1.0), (0.0, 1e-3), (1.3, 250.0)] {
            let rot = Complex32::new(gain * phi.cos(), gain * phi.sin());
            let w: Vec<Complex32> = z.iter().map(|v| v * rot).collect();
            let r = order_of(&w, Some(256));
            assert_eq!(r.clear_order(), base.clear_order(), "φ {phi} g {gain}");
            assert_eq!(r.periodic_positions, base.periodic_positions);
            for (a, b) in r.moments.iter().zip(&base.moments) {
                assert!(
                    (a.r - b.r).abs() < 2e-3,
                    "φ {phi} g {gain}: {r:?} vs {base:?}"
                );
            }
            assert!(
                (r.radial_kurtosis - base.radial_kurtosis).abs() < 1e-2,
                "φ {phi} g {gain}: {r:?} vs {base:?}"
            );
        }
    }
}

/// A slow fading (−6 dB deep, periods of 500 and 2000 symbols — the local mean over ±32
/// symbols follows it) does not turn a PSK QAM-like; the order stays clear.
#[test]
fn slowly_fading_psk_is_not_qam_like() {
    for m in [4u32, 8] {
        for period in [500.0, 2000.0] {
            let o = Opts {
                snr_db: Some(25.0),
                fade: 0.5,
                fade_period: period,
                seed: 11,
                ..Opts::default()
            };
            let r = order_of(&stream(&psk(m, PI / 8.0), o), None);
            let what = format!("PSK-{m} fading over {period} symbols");
            assert!(!r.qam_like, "{what}: {r:?}");
            assert_eq!(r.clear_order(), Some(m), "{what}: {r:?}");
        }
    }
}

/// The frame period given 1 % off (254 or 258 for 256): the fold still finds the sync.
#[test]
fn fold_finds_a_frame_period_one_percent_off() {
    let o = Opts {
        snr_db: Some(20.0),
        frame: 256,
        sync: 80,
        spin: 0.0,
        seed: 13,
        ..Opts::default()
    };
    let z = stream(&psk(4, PI / 4.0), o);
    for given in [254usize, 258] {
        let r = order_of(&z, Some(given));
        assert_eq!(r.frame_symbols, Some(256), "given {given}: {r:?}");
        // 80 sync positions; with 24 frames a random data position passes the coherence
        // bound now and then (e^(-0.36·24) each), which costs nothing.
        assert!(
            (80..=82).contains(&r.periodic_positions),
            "given {given}: {r:?}"
        );
        assert_eq!(r.clear_order(), Some(4), "given {given}: {r:?}");
    }
    // A period far from the true one finds nothing to drop (random data does not repeat).
    let r = order_of(&z, Some(100));
    assert_eq!(r.periodic_positions, 0, "{r:?}");
}

/// Degenerate inputs: no panic, no order, finite numbers.
#[test]
fn degenerate_inputs() {
    let check = |z: &[Complex32], frame: Option<usize>, what: &str| {
        let r = order_of(z, frame);
        assert_eq!(r.order, None, "{what}: {r:?}");
        assert_eq!(r.clear_order(), None, "{what}: {r:?}");
        assert!(r.radial_kurtosis.is_finite(), "{what}: {r:?}");
        assert!(
            r.moments
                .iter()
                .all(|m| m.r.is_finite() && (0.0..=1.0).contains(&m.r)),
            "{what}: {r:?}"
        );
        r
    };
    check(&[], None, "empty");
    check(&[], Some(256), "empty, frame");
    // Fewer symbols than half a moment block (64): nothing measured.
    let few = stream(
        &psk(4, PI / 4.0),
        Opts {
            n: 40,
            ..Opts::default()
        },
    );
    check(&few, Some(8), "40 symbols");
    let zeros = vec![Complex32::new(0.0, 0.0); 4096];
    let r = check(&zeros, Some(256), "zeros");
    assert!(!r.qam_like, "zeros: {r:?}");
    let nan = vec![Complex32::new(f32::NAN, f32::NAN); 4096];
    check(&nan, Some(256), "NaN");
    let inf = vec![Complex32::new(f32::INFINITY, 0.0); 4096];
    check(&inf, None, "∞");
    // Frame periods 0, 1 and beyond the record on a stream that has no sync.
    let z = stream(
        &psk(16, 0.0),
        Opts {
            n: 2048,
            ..Opts::default()
        },
    );
    for f in [0usize, 1, 2, 10_000, 1 << 40] {
        let r = order_of(&z, Some(f));
        assert_eq!(r.clear_order(), None, "frame {f}: {r:?}");
    }
}

/// A few non-finite symbols in a clean QPSK (a demodulator glitch) are left out: the order
/// is still read.
#[test]
fn a_few_non_finite_symbols_are_left_out() {
    let mut z = stream(
        &psk(4, PI / 4.0),
        Opts {
            snr_db: Some(25.0),
            seed: 17,
            ..Opts::default()
        },
    );
    for i in (0..z.len()).step_by(97) {
        z[i] = if i % 2 == 0 {
            Complex32::new(f32::NAN, 0.0)
        } else {
            Complex32::new(f32::INFINITY, f32::NEG_INFINITY)
        };
    }
    let r = order_of(&z, None);
    assert_eq!(r.clear_order(), Some(4), "{r:?}");
    assert!(r.symbols < z.len(), "{r:?}");
}

/// A frame period at the top of `usize` (a public function's input): no overflow panic.
#[test]
fn huge_frame_period_does_not_overflow() {
    let z = stream(
        &psk(4, PI / 4.0),
        Opts {
            n: 1024,
            ..Opts::default()
        },
    );
    let r = order_of(&z, Some(usize::MAX));
    assert_eq!(r.frame_symbols, None, "{r:?}");
}

/// Sanity of the published bounds against the noiseless constellations (module docs:
/// 16-QAM r₄ 0.36, 32-QAM 0.14, 64-QAM 0.20, 16-APSK r₄ = r₈ 0.25): every QAM / APSK moment
/// is below the clear bound of its order.
#[test]
fn noiseless_qam_moments_sit_below_the_clear_bounds() {
    for (name, pts) in [
        ("16-QAM", square_qam(4)),
        ("32-QAM", qam32()),
        ("64-QAM", square_qam(8)),
        ("16-APSK", apsk16()),
    ] {
        let r = order_of(
            &stream(
                &pts,
                Opts {
                    n: 16384,
                    spin: 0.0,
                    seed: 21,
                    ..Opts::default()
                },
            ),
            None,
        );
        println!("{name}: {:?} kurtosis {:.2}", r.moments, r.radial_kurtosis);
        assert!(r.r(2) < ORDER_CLEAR_LOW, "{name}: {r:?}");
        assert!(r.r(4) < ORDER_CLEAR_LOW, "{name}: {r:?}");
        assert!(r.r(8) < ORDER_CLEAR_8, "{name}: {r:?}");
    }
}

/// 16-APSK (4 + 12) with the DVB-S2 ring ratios 2.57 … 3.15, noiseless to 20 dB, plain and
/// under an 80-symbol BPSK sync, four seeds each: never a clear order; QAM-like for every
/// case. The radial kurtosis alone (< 2.5) misses 8 of the 96 at 20 dB (2.50–2.66: an
/// unbalanced ¼ / ¾ pair of rings reads 2.33 noiseless); the two-ring split (≥ 0.8, 16-APSK
/// 0.93 or more here) catches them.
#[test]
fn apsk16_rings_and_the_kurtosis_bound() {
    let mut misses = Vec::new();
    let mut total = 0;
    for ratio in [2.57f64, 2.85, 3.15] {
        let mut pts = psk(4, PI / 4.0);
        pts.extend(
            psk(12, PI / 12.0)
                .into_iter()
                .map(|(x, y)| (ratio * x, ratio * y)),
        );
        for (frame, sync) in [(0usize, 0usize), (256, 80)] {
            for snr in [None, Some(30.0), Some(25.0), Some(20.0)] {
                for seed in 1..=4u64 {
                    let o = Opts {
                        snr_db: snr,
                        frame,
                        sync,
                        seed: 100 + seed,
                        ..Opts::default()
                    };
                    let r = order_of(&stream(&pts, o), frame_of(&o));
                    let what =
                        format!("16-APSK ratio {ratio} sync {sync} at {snr:?} dB seed {seed}");
                    assert_eq!(r.clear_order(), None, "{what}: {r:?}");
                    total += 1;
                    assert!(r.ring_split >= RING_SPLIT_MIN, "{what}: {r:?}");
                    if !r.qam_like {
                        misses.push(format!("{what}: kurtosis {:.2}", r.radial_kurtosis));
                    }
                }
            }
        }
    }
    assert!(
        misses.is_empty(),
        "{} of {total} 16-APSK cases not QAM-like:\n{}",
        misses.len(),
        misses.join("\n")
    );
}
