//! Tester, P-12 (GitHub #27 follow-up): the alignment of the cyclic check's wide block with
//! the AFC's block — `SymbolSync::cyclic_check` at `afc_abs` (a selection range that does not
//! start at 0, a decimating real input) and `SymbolSync::rerun_afc` after a drained buffer
//! and a gap (the equalizer's restart on a burst after noise).

use super::*;
use sa_gen::{Constellation as G, Pulse};

const BR: f64 = 1200.0;

fn shaped(sr: f64, alpha: f64, carrier: f64, nsym: usize, complex: bool, seed: u64) -> Samples {
    sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: G::Qpsk,
        pulse: Pulse::rrc(alpha),
        sample_rate: sr,
        carrier,
        baud: BR,
        len: (nsym as f64 * sr / BR) as usize,
        amp: 0.3,
        complex,
        seed,
    })
}

fn cat(parts: &[&Samples]) -> Samples {
    match parts[0] {
        Samples::Real(_) => parts
            .iter()
            .flat_map(|p| match p {
                Samples::Real(v) => v.to_vec(),
                Samples::Complex(_) => unreachable!(),
            })
            .collect::<Vec<f32>>()
            .into(),
        Samples::Complex(_) => parts
            .iter()
            .flat_map(|p| match p {
                Samples::Complex(v) => v.to_vec(),
                Samples::Real(_) => unreachable!(),
            })
            .collect::<Vec<Complex32>>()
            .into(),
    }
}

/// `x` plus white noise of power `power(ref) · bw / 10^(esn0/10)`.
fn noisy(x: &Samples, reference: &Samples, esn0: f64, bw: f64, seed: u64) -> Samples {
    let complex = matches!(x, Samples::Complex(_));
    let pn = sa_gen::power(reference) * bw / 10f64.powf(esn0 / 10.0);
    let n = sa_gen::white_noise(x.len(), pn.sqrt(), complex, seed);
    match (x, &n) {
        (Samples::Real(a), Samples::Real(b)) => a
            .iter()
            .zip(b.iter())
            .map(|(p, q)| p + q)
            .collect::<Vec<f32>>()
            .into(),
        (Samples::Complex(a), Samples::Complex(b)) => a
            .iter()
            .zip(b.iter())
            .map(|(p, q)| p + q)
            .collect::<Vec<Complex32>>()
            .into(),
        _ => unreachable!(),
    }
}

/// The wide block is read at the output index `afc_abs` within the pass's range: a real
/// 48 kHz record (decimation 5) whose range starts 1000 samples in, a decoy QPSK at −256.5 Hz
/// for 2500 symbols, then the target at +256.5 Hz. At the target's index the check reads
/// +256.5 Hz, at the start of the range the decoy's −256.5 Hz.
#[test]
fn cyclic_check_reads_the_wide_block_at_afc_abs() {
    let (sr, fc) = (48_000.0, 1800.0);
    let pad = sa_gen::white_noise(1000, 1e-4, false, 1);
    let decoy = shaped(sr, 0.2, fc - 256.5, 2500, false, 2);
    let tgt = shaped(sr, 0.2, fc + 256.5, 2500, false, 3);
    let x = cat(&[&pad, &decoy, &tgt]);
    let x = noisy(&x, &tgt, 20.0, sr / BR / 2.0, 4);
    let p = DemodParams {
        carrier: fc,
        br: BR,
        n_ary: 4,
        rrc: Some(0.2),
        ..DemodParams::default()
    };
    let fe = FrontEnd::for_input(sr, fc, BR, p.rrc, true);
    assert_eq!(fe.decimation(), 5);
    let mut s = SymbolSync::new(&p, fe.out_rate(), fc);
    s.set_wide_source(&x, (1000, x.len()), sr, true);
    let n = AFC_COARSE_SYMBOLS * 8;
    // Output index of the target's first sample: 2500 symbols × 8 output samples.
    for (abs, want) in [(2500 * 8, 256.5), (0, -256.5), (2500 * 8 + 300, 256.5)] {
        s.afc_abs = abs;
        let c = s.cyclic_check(n).expect("an estimate");
        println!("afc_abs {abs}: {c:?}");
        assert!(
            (c.offset_hz - want).abs() <= 0.02 * BR && c.z >= CYCLIC_MIN_Z,
            "afc_abs {abs}: {c:?}, want {want}"
        );
    }
}

/// `rerun_afc` after the buffer was drained (burst A at +20 Hz, 20 000 symbols), a gap of
/// noise and burst B at +256.5 Hz (QPSK α 0.2, the near-edge case the prior alone gets wrong):
/// the cyclic check reads burst B from the wide front-end (afc_abs = base + offset [+ onset]),
/// measured from the start of the gap or from the burst itself. Printed: the same without the
/// wide input (RRC on, no check: the fallback comb pick), for comparison.
#[test]
fn rerun_afc_reads_the_burst_from_the_wide_block() {
    let (sr, br) = (9600.0, BR);
    let (a_syms, gap_syms, b_syms) = (20_000usize, 640usize, 4000usize);
    let a = shaped(sr, 0.2, 20.0, a_syms, true, 11);
    let gap: Samples = vec![Complex32::new(0.0, 0.0); gap_syms * 8].into();
    let b = shaped(sr, 0.2, 256.5, b_syms, true, 12);
    let x = cat(&[&a, &gap, &b]);
    let x = noisy(&x, &b, 25.0, 8.0, 13);
    let len = x.len();
    let p = DemodParams {
        carrier: 0.0,
        br,
        n_ary: 4,
        rrc: Some(0.2),
        ..DemodParams::default()
    };
    let fe = FrontEnd::for_input(sr, 0.0, br, p.rrc, false);
    assert_eq!(fe.decimation(), 1);
    let mf = fe
        .block(&x, (0, len), (0, len), &sa_dsp::no_progress)
        .unwrap();
    let a_end = a_syms * 8;
    let gap_end = (a_syms + gap_syms) * 8;
    let run = |from_abs: usize, wide: bool| {
        let mut s = SymbolSync::new(&p, sr, 0.0);
        if wide {
            s.set_wide_source(&x, (0, len), sr, false);
        }
        s.push(&mf[..a_end]);
        assert!(s.base > 0, "the buffer was drained");
        assert!(
            s.afc_offset.is_some_and(|d| (d - 20.0).abs() < 1.0),
            "burst A: {:?}",
            s.afc_offset
        );
        let have = s.base + s.buf.len();
        s.buf.extend_from_slice(&mf[have..]);
        s.rerun_afc(from_abs);
        s.afc_offset
    };
    let mut fails = Vec::new();
    for from in [a_end, gap_end, gap_end + 40] {
        let got = run(from, true);
        let fallback = run(from, false);
        println!("rerun from {from}: with the check {got:?}, without {fallback:?}");
        if !got.is_some_and(|d| (d - 256.5).abs() <= 0.005 * br + 1.0) {
            fails.push(format!("rerun from {from}: {got:?}"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
