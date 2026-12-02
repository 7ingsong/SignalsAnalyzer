//! Tester M7 (GEN-1) — the user's scenario: signals made by the Signal Generator settings
//! (`sa_gen::GenSpec` + `sa_gen::generate`, exactly what the dialog and `sa gen` run) are
//! analysed back with the analysis library and the decoded bits are compared with the bits
//! the generator drew from its seed.
//!
//! 1. GMSK B·T 0.3 (h 0.5), Br 12000, 48000 SPS I/Q, SNR 20 dB → phase detector over
//!    ±9000 Hz (auto LPF 1.5·Br) → FSK params (h ≈ 0.5, B·T ≈ 0.3) → FSK-2 demodulator with
//!    the markers on centre ± deviation from FSK params → BER < 1e-3 (inversion and symbol
//!    offset resolved). Also GFSK h 0.5 / B·T 0.3 and MSK.
//! 2. PSK-8 and QAM-16 (and QAM-32/64) → PhasePlane → BER < 1e-3 (PLL ambiguity and
//!    alignment resolved per block).
//!
//! Run with `--nocapture` for the numbers.

mod m4t_common;

use m4t_common::{Modu, measure_ber};
use sa_analysis::fsk::{self, FskDemodParams};
use sa_analysis::phaseplane::{self, Constellation as PpConst, ConstellationKind, DemodParams};
use sa_analysis::{OpKind, Operation};
use sa_core::{Complex32, ParamSource, Selection, Signal, SignalParams};
use sa_dsp::no_progress;
use sa_gen::{GenKind, GenSpec, PulseKind, Rng, generate};

fn signal(s: &GenSpec) -> Signal {
    let g = generate(s, &sa_gen::no_progress).unwrap();
    Signal::new(g.samples, g.sample_rate, s.title())
}

/// Phase detector over `band` with the document Br `br` (auto LPF), as the app's PD button.
fn phase_detector(sig: &Signal, band: (f64, f64), br: f64) -> (Signal, Option<(f64, u32)>) {
    let mut parent = SignalParams::default();
    parent.set_baud_rate(Some(br), ParamSource::Measured);
    let op = Operation::new(OpKind::PhaseDetector);
    let sel = Selection::default().with_freq(band.0, band.1);
    let d = op.apply(sig, &sel, &parent, &no_progress).unwrap();
    assert!(d.params.hz_scale, "PD output not in Hz");
    let lpf = fsk::recorded_lpf(&d.record);
    (d.signal, lpf)
}

/// Bits of `sa_gen::msk` / GenSpec GFSK for `seed`: `next_u64 & 1` (1 → +deviation).
fn binary_source(seed: u64, n: usize) -> Vec<u32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| (rng.next_u64() & 1) as u32).collect()
}

/// BER of FSK-2 decisions against the source bits: instant `t` (samples) belongs to source
/// symbol `round(t/sps − ½) + off`; the best offset in −3…3 and polarity is used.
/// Returns (errors, bits compared, offset, inverted).
fn fsk_ber(r: &fsk::FskDemodResult, src: &[u32], sps: f64) -> (usize, usize, i64, bool) {
    let mut best = (usize::MAX, 0, 0, false);
    for inv in [false, true] {
        for off in -3i64..=3 {
            let (mut e, mut n) = (0, 0);
            for (&t, &s) in r.instants.iter().zip(&r.symbols) {
                let k = (t / sps - 0.5).round() as i64 + off;
                // Skip the first/last 4 symbols (filter edges).
                if k < 4 || k as usize + 4 >= src.len() {
                    continue;
                }
                n += 1;
                if (src[k as usize] ^ u32::from(inv)) != s {
                    e += 1;
                }
            }
            if e < best.0 {
                best = (e, n, off, inv);
            }
        }
    }
    best
}

struct CpmCase {
    kind: GenKind,
    bt: f64,
    h: f64,
    seed: u64,
}

fn cpm_workflow(c: &CpmCase) -> (f64, f64, Option<f64>) {
    let (sr, br, dur) = (48_000.0, 12_000.0, 4.0);
    let mut s = GenSpec::dialog_default();
    s.set_kind(c.kind);
    s.sr = sr;
    s.baud = br;
    s.bt = c.bt;
    s.h = c.h;
    s.complex = true;
    s.freq = 0.0;
    s.dur = dur;
    s.snr = Some(20.0);
    s.seed = c.seed;
    s.amp = 0.3;
    let sig = signal(&s);
    let what = s.cli_line();
    // 1. Phase detector over ±9000 Hz with the document Br.
    let (f, lpf) = phase_detector(&sig, (-9000.0, 9000.0), br);
    let x = f.samples.as_real().unwrap();
    let fsr = f.info.sample_rate;
    assert_eq!(
        lpf.map(|l| l.0),
        Some(fsk::AUTO_LPF_BR_FACTOR * br),
        "{what}"
    );
    // 2. FSK params.
    let shape = fsk::fsk_shape(x, (0, x.len()), fsr, br, lpf).unwrap();
    println!(
        "{what}\n  FSK params: {} | h {:.4} shift {:.1} Hz dev ±{:.1} centre {:.2} Hz, \
         BT fit {:.3} (gauss {:?}), conf {:.2}",
        shape.label,
        shape.h,
        shape.shift_hz,
        shape.deviation_hz,
        shape.centre_hz,
        shape.bt_fit,
        shape.bt,
        shape.confidence
    );
    // 3. FSK-2 with the markers on the two levels (centre ± deviation).
    let lo = shape.centre_hz - shape.deviation_hz;
    let hi = shape.centre_hz + shape.deviation_hz;
    let dp = FskDemodParams::new(br, 2, lo, hi);
    let r = fsk::demodulate(&f, &Selection::default(), &dp, &no_progress).unwrap();
    let sps = fsr / br;
    let src = binary_source(c.seed, (sig.info.len as f64 * br / sr).ceil() as usize + 2);
    let (e, n, off, inv) = fsk_ber(&r, &src, sps);
    let ber = e as f64 / n.max(1) as f64;
    println!(
        "  FSK-2: {} decisions, BER {ber:.2e} ({e}/{n}), offset {off}, inverted {inv}, \
         ambiguous {:.4}",
        r.symbols.len(),
        r.ambiguous
    );
    assert!(n as f64 > 0.95 * dur * br, "{what}: only {n} bits compared");
    assert!(ber < 1e-3, "{what}: BER {ber:.3e}");
    (shape.h, ber, shape.bt)
}

#[test]
fn gmsk_bt03_h05_12000bd_48k_iq_snr20_pd_fsk_params_fsk2_ber() {
    let (h, _ber, bt) = cpm_workflow(&CpmCase {
        kind: GenKind::Gmsk,
        bt: 0.3,
        h: 0.5,
        seed: 2026,
    });
    assert!((h - 0.5).abs() < 0.03, "h {h}");
    let bt = bt.expect("GMSK not recognised as Gaussian-shaped");
    assert!((bt - 0.3).abs() < 0.15 * 0.3, "B·T {bt}");
}

#[test]
fn gfsk_h05_bt03_and_msk_same_chain() {
    let (h, _, bt) = cpm_workflow(&CpmCase {
        kind: GenKind::Gfsk,
        bt: 0.3,
        h: 0.5,
        seed: 7,
    });
    assert!((h - 0.5).abs() < 0.03, "GFSK h {h}");
    let bt = bt.expect("GFSK not Gaussian");
    assert!((bt - 0.3).abs() < 0.15 * 0.3, "GFSK B·T {bt}");
    let (h, _, bt) = cpm_workflow(&CpmCase {
        kind: GenKind::Msk,
        bt: 0.3,
        h: 0.5,
        seed: 8,
    });
    assert!((h - 0.5).abs() < 0.03, "MSK h {h}");
    // At 4 samples per symbol the ±9000 Hz band (±0.75·Br) itself rounds the rectangular
    // frequency pulse: FSK params sees B·T ≈ 0.7 — clearly not the GMSK 0.3.
    assert!(
        bt.is_none_or(|b| b > 0.5),
        "MSK reported Gaussian B·T {bt:?}"
    );
}

// ---------------------------------------------------------------- PhasePlane

/// Source symbols in PhasePlane numbering: the generator's points (`Rng(seed) % order`
/// through `sa_gen::Constellation::point`) decided by the PhasePlane constellation after
/// scaling to unit mean power.
fn pp_source(gen_c: sa_gen::Constellation, pp: &PpConst, seed: u64, n: usize) -> Vec<u32> {
    let m = gen_c.order();
    let p: f64 = (0..m)
        .map(|i| {
            let (a, b) = gen_c.point(i);
            a * a + b * b
        })
        .sum::<f64>()
        / f64::from(m);
    let s = 1.0 / p.sqrt();
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let (a, b) = gen_c.point((rng.next_u64() % u64::from(m)) as u32);
            pp.decide(Complex32::new((a * s) as f32, (b * s) as f32))
        })
        .collect()
}

struct PpCase {
    kind: GenKind,
    order: u32,
    gen_c: sa_gen::Constellation,
    modu: Modu,
    sr: f64,
    br: f64,
    freq: f64,
    complex: bool,
    snr: f64,
    dur: f64,
}

fn pp_workflow(c: &PpCase) -> f64 {
    let mut s = GenSpec::dialog_default();
    s.set_kind(c.kind);
    s.order = Some(c.order);
    s.sr = c.sr;
    s.baud = c.br;
    s.freq = c.freq;
    s.complex = c.complex;
    s.pulse = PulseKind::Rrc;
    s.alpha = 0.35;
    s.snr = Some(c.snr);
    s.dur = c.dur;
    s.seed = 31;
    let sig = signal(&s);
    let what = s.cli_line();
    let dp = DemodParams {
        carrier: c.freq,
        br: c.br,
        n_ary: c.modu.n,
        kind: c.modu.kind,
        rrc: Some(0.35),
        ..DemodParams::default()
    };
    let r = phaseplane::demodulate(&sig, &Selection::default(), &dp, &no_progress).unwrap();
    let pp = &r.constellation;
    let n = (sig.info.len as f64 * c.br / c.sr).ceil() as usize + 2;
    let src = pp_source(c.gen_c, pp, s.seed, n);
    let b = measure_ber(&r, &src, 500, 500);
    let ber = b.ber();
    println!(
        "{what}\n  PhasePlane {}: {} symbols, BER {ber:.2e} ({}/{} bits), SER {:.2e}, \
         slips {}, offset {}, MER {:.2} dB, locked carrier {} clock {}",
        pp.describe(),
        r.symbols.len(),
        b.errors,
        b.bits,
        b.ser(),
        b.slips,
        b.offset,
        r.stats.mer_db,
        r.stats.carrier_locked,
        r.stats.clock_locked
    );
    assert!(
        b.bits as f64 > 0.8 * c.dur * c.br * f64::from(pp.bits_per_symbol()),
        "{what}: only {} bits",
        b.bits
    );
    assert!(ber < 1e-3, "{what}: BER {ber:.3e}");
    assert_eq!(b.slips, 0, "{what}: slips");
    ber
}

#[test]
fn psk8_through_phaseplane_ber() {
    let base = PpCase {
        kind: GenKind::Psk,
        order: 8,
        gen_c: sa_gen::Constellation::Psk8,
        modu: Modu::PSK8,
        sr: 48_000.0,
        br: 9600.0,
        freq: 1500.0,
        complex: true,
        snr: 20.0,
        dur: 3.0,
    };
    pp_workflow(&base);
    // The dialog default band: real record at 8000 SPS, 1200 Bd on 1800 Hz.
    pp_workflow(&PpCase {
        sr: 8000.0,
        br: 1200.0,
        freq: 1800.0,
        complex: false,
        dur: 10.0,
        ..base
    });
}

#[test]
fn qam16_through_phaseplane_ber() {
    let base = PpCase {
        kind: GenKind::Qam,
        order: 16,
        gen_c: sa_gen::Constellation::Qam16,
        modu: Modu::QAM16,
        sr: 48_000.0,
        br: 9600.0,
        freq: -2000.0,
        complex: true,
        snr: 20.0,
        dur: 3.0,
    };
    pp_workflow(&base);
    pp_workflow(&PpCase {
        sr: 8000.0,
        br: 1200.0,
        freq: 1800.0,
        complex: false,
        dur: 10.0,
        ..base
    });
}

#[test]
fn qam32_and_qam64_through_phaseplane_ber() {
    // Higher orders need more SNR: 30 dB full band (Es/N0 ≈ 37 dB at 48 k / 9600 Bd).
    let base = PpCase {
        kind: GenKind::Qam,
        order: 32,
        gen_c: sa_gen::Constellation::Qam32,
        modu: Modu {
            kind: ConstellationKind::Qam32,
            n: 32,
        },
        sr: 48_000.0,
        br: 9600.0,
        freq: 1000.0,
        complex: true,
        snr: 30.0,
        dur: 3.0,
    };
    pp_workflow(&base);
    pp_workflow(&PpCase {
        order: 64,
        gen_c: sa_gen::Constellation::Qam64,
        modu: Modu::QAM64,
        ..base
    });
}
