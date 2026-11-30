//! Tester M5 — §13.4 FSK/MFSK workflow through the library on a document graph: MFSK-8 at
//! 6 kHz in a 48 kHz record → copy (V fragment) → shift band down → resample → ADP → phase
//! detector (auto LPF from the ADP Br) → Count freqs → MFSK demodulator with the markers on
//! the Count-freqs extreme lines → symbols equal the source. Also W-6: a WF fragment sent
//! straight to the demodulator, and the D-23 manual grid correction.

mod m5t_common;

use m5t_common::*;
use sa_analysis::fsk::{self, FskDemodParams, histogram};
use sa_analysis::measure::{self, AdpParams};
use sa_analysis::ops::derive;
use sa_analysis::{OpKind, Operation};
use sa_core::{DocGraph, OpRecord, Param, ParamSource, Selection, Signal, SignalParams};
use sa_dsp::no_progress;
use serde_json::json;

#[test]
fn workflow_13_4_mfsk8_library() {
    let sr = 48_000.0;
    let (fc, br, shift) = (6000.0, 125.0, 125.0);
    let p = sa_gen::FskParams {
        sample_rate: sr,
        carrier: fc,
        shift,
        levels: 8,
        baud: br,
        len: (16.0 * sr) as usize,
        amp: 0.3,
        complex: false,
        seed: 77,
    };
    let src = sa_gen::fsk_symbols(&p);
    let hb = 3.5 * shift + 2.0 * br;
    let band = (fc - hb, fc + hb);
    // Es/N0 25 dB.
    let x = awgn_esn0(&sa_gen::fsk(&p), sr, br, 25.0, 9);
    let mut g = DocGraph::new();
    let root = g.insert(
        None,
        OpRecord::new("open_wav", json!({})),
        Signal::new(x, sr, "m.wav"),
        SignalParams::default(),
        "m.wav",
    );
    // 1. Copy 1…15 s.
    g.get_mut(root).unwrap().selection = Selection::default().with_time(48_000, 15 * 48_000);
    let c = derive(&mut g, root, &Operation::new(OpKind::Copy), &no_progress).unwrap();
    // 2. Shift band down.
    g.get_mut(c).unwrap().selection = Selection::default().with_freq(band.0, band.1);
    let sd = derive(&mut g, c, &Operation::new(OpKind::ShiftDown), &no_progress).unwrap();
    let s_hz = g.get(sd).unwrap().op.params["shift_hz"].as_f64().unwrap();
    // 3. Resample to 4 kHz.
    let mut rs = Operation::new(OpKind::Resample);
    rs.params.sr = Some(4000.0);
    let rd = derive(&mut g, sd, &rs, &no_progress).unwrap();
    let low = (band.0 + s_hz, band.1 + s_hz);
    println!("shift down by {s_hz} Hz → band {low:?} at 4 kHz");
    // 4. ADP on the shifted band → Br.
    g.get_mut(rd).unwrap().selection = Selection::default().with_freq(low.0, low.1);
    let a = {
        let n = g.get(rd).unwrap();
        measure::adp(&n.signal, &n.selection, &AdpParams::default(), &no_progress).unwrap()
    };
    let br_m = a.best.unwrap().br;
    println!(
        "ADP: Br {br_m:.5} Bd (err {:.1} ppm)",
        (br_m - br) / br * 1e6
    );
    assert!(((br_m - br) / br).abs() < 1e-4);
    g.get_mut(rd).unwrap().params.baud_rate = Some(Param::new(br_m, ParamSource::Measured));
    // 5. Phase detector: auto LPF 1.5·Br from the document Br.
    let pdn = derive(
        &mut g,
        rd,
        &Operation::new(OpKind::PhaseDetector),
        &no_progress,
    )
    .unwrap();
    let node = g.get(pdn).unwrap();
    assert!(node.params.hz_scale);
    assert_eq!(
        fsk::recorded_lpf(&node.op).map(|l| l.0),
        Some(fsk::AUTO_LPF_BR_FACTOR * br_m)
    );
    let f = node.signal.clone();
    // 6. Count freqs with markers near the extreme tones (2 Hz off, by eye).
    let t0 = sa_gen::fsk_tone(&p, 0) + s_hz;
    let t7 = sa_gen::fsk_tone(&p, 7) + s_hz;
    let cf = histogram::count_freqs_values(real(&f), t0 + 2.0, t7 - 2.0).unwrap();
    println!(
        "Count freqs: grid {}, Δf {:.3} Hz (true {shift}), lines {:.2}…{:.2} Hz (true {t0}…{t7})",
        cf.grid.n, cf.grid.step, cf.markers.0, cf.markers.1
    );
    assert_eq!(cf.grid.n, 8);
    assert!((cf.grid.step - shift).abs() < 0.5);
    // 7. MFSK demodulator, markers on the Count-freqs extreme lines.
    let dp = FskDemodParams::new(br_m, 8, cf.markers.0, cf.markers.1);
    let r = fsk::demodulate(&f, &Selection::default(), &dp, &no_progress).unwrap();
    // Source symbol index: the copy starts at 1 s = 125 symbols.
    let sps = 4000.0 / br;
    let src_c: Vec<u32> = src[125..].to_vec();
    let (e, n, off) = ser_off(&r, &src_c, sps, &|_| false);
    println!(
        "MFSK-8 after the chain: SER {e} over {n} symbols (offset {off}), clock line {:.1} dB",
        r.timing.line_db
    );
    assert_eq!(off, 0);
    assert_eq!(e, 0.0);
    // W-6: a WF fragment (V markers 3…5 s of the PD document) straight to the demodulator.
    let sel = Selection::default().with_time(3 * 4000, 5 * 4000);
    let r2 = fsk::demodulate(&f, &sel, &dp, &no_progress).unwrap();
    let (e2, n2, _) = ser_off(&r2, &src_c, sps, &|_| false);
    println!("fragment 3…5 s: SER {e2} over {n2}");
    assert_eq!(e2, 0.0);
    assert!(n2 >= 245);
    // D-23 manual correction: N/2+1 does not fit, 2N−1 also fits (finer grid).
    let g5 = histogram::evaluate_grid(&cf.peaks, cf.markers.0, cf.markers.1, 5, cf.tolerance);
    let g15 = histogram::evaluate_grid(&cf.peaks, cf.markers.0, cf.markers.1, 15, cf.tolerance);
    println!(
        "manual grid 5: mass fit {:.2}; grid 15: mass fit {:.2}",
        g5.mass_fit, g15.mass_fit
    );
    assert!(g5.mass_fit < 0.9);
    assert!(g15.mass_fit > 0.97);
}

/// The same chain on an I/Q record (MFSK-8 at +6 kHz in a 48 kHz complex record).
#[test]
fn workflow_13_4_mfsk8_iq() {
    let sr = 48_000.0;
    let (fc, br, shift) = (6000.0, 125.0, 125.0);
    let p = sa_gen::FskParams {
        sample_rate: sr,
        carrier: fc,
        shift,
        levels: 8,
        baud: br,
        len: (8.0 * sr) as usize,
        amp: 0.3,
        complex: true,
        seed: 78,
    };
    let src = sa_gen::fsk_symbols(&p);
    let x = awgn_esn0(&sa_gen::fsk(&p), sr, br, 25.0, 10);
    let sig = Signal::new(x, sr, "iq");
    let hb = 3.5 * shift + 2.0 * br;
    // Phase detector directly on the I/Q record (no shift needed).
    let f = pd(&sig, (fc - hb, fc + hb), Some(br));
    let t0 = sa_gen::fsk_tone(&p, 0);
    let t7 = sa_gen::fsk_tone(&p, 7);
    let cf = histogram::count_freqs_values(real(&f), t0, t7).unwrap();
    assert_eq!(cf.grid.n, 8);
    let r = demod(&f, br, 8, cf.markers.0, cf.markers.1);
    let (e, n) = ser(&r, &src, sr / br);
    println!(
        "I/Q MFSK-8: grid {}, Δf {:.3}, SER {e} over {n}",
        cf.grid.n, cf.grid.step
    );
    assert_eq!(e, 0.0);
}
