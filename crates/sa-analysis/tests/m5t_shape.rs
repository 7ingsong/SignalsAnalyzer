//! Tester M5 — D-31 h / B·T estimation: GMSK BT 0.2…0.5, GFSK h 0.5…1.0 (BT 0.5),
//! rectangular FSK h 0.5 / 1 / 2, Es/N0 10…30 dB; errors and Gaussian-vs-rectangular
//! misclassification.

mod m5t_common;

use m5t_common::*;
use sa_analysis::fsk;
use sa_core::{Samples, Signal};
use sa_gen::FreqPulse;

const SR: f64 = 8000.0;
const BR: f64 = 500.0;
const FC: f64 = 2000.0;

fn binary_dev(n: usize, h: f64, seed: u64) -> Vec<f64> {
    let mut r = sa_gen::Rng::new(seed);
    (0..n)
        .map(|_| {
            if r.next_u64() & 1 == 1 {
                h * BR / 2.0
            } else {
                -h * BR / 2.0
            }
        })
        .collect()
}

fn shape_of(x: &Samples, h: f64, esn0: f64, seed: u64, br_known: bool) -> fsk::FskShape {
    let band = (FC - h * BR / 2.0 - BR, FC + h * BR / 2.0 + BR);
    let y = awgn_esn0(x, SR, BR, esn0, seed);
    let d = pd_full(
        &Signal::new(y, SR, "s"),
        band,
        br_known.then_some(BR),
        None,
        false,
    );
    let lpf = sa_analysis::fsk::recorded_lpf(&d.record);
    let f = real(&d.signal);
    fsk::fsk_shape(f, (0, f.len()), SR, BR, lpf).unwrap()
}

#[derive(Default)]
struct Tally {
    n: usize,
    misclass: usize,
    worst_h: f64,
    worst_bt: f64,
}

#[test]
fn d31_matrix() {
    let mut fails = Vec::new();
    let mut t = Tally::default();
    println!("signal            Es/N0  LPF   h est   (err)    BT est  (err)   label");
    let mut cases: Vec<(String, Samples, f64, Option<f64>)> = Vec::new();
    for bt in [0.2, 0.25, 0.3, 0.5] {
        let s = sa_gen::msk(&sa_gen::MskParams {
            sample_rate: SR,
            carrier: FC,
            baud: BR,
            len: 40_000,
            amp: 0.5,
            bt: Some(bt),
            complex: false,
            seed: 8,
        });
        cases.push((format!("GMSK BT {bt}"), s, 0.5, Some(bt)));
    }
    for h in [0.5, 0.65, 0.8, 1.0] {
        let dev = binary_dev(2600, h, 3);
        let s = fm(SR, FC, BR, &dev, FreqPulse::Gaussian { bt: 0.5 }, false);
        cases.push((format!("GFSK h {h} BT 0.5"), s, h, Some(0.5)));
    }
    for h in [0.5, 1.0, 2.0] {
        let dev = binary_dev(2600, h, 4);
        let s = fm(SR, FC, BR, &dev, FreqPulse::Rect, false);
        cases.push((format!("FSK h {h} (rect)"), s, h, None));
    }
    for (name, s, h, bt) in &cases {
        // 20 / 30 dB: every assertion is from 20 dB (10 / 15 dB were only printed).
        for esn0 in [20.0, 30.0] {
            for br_known in [false, true] {
                let r = shape_of(s, *h, esn0, 5, br_known);
                let eh = r.h - h;
                let ebt = match (r.bt, bt) {
                    (Some(a), Some(b)) => a - b,
                    _ => f64::NAN,
                };
                let wrong_class = r.bt.is_some() != bt.is_some();
                println!(
                    "{name:17} {esn0:5}  {:4}  {:.4} ({eh:+.4})  {:7} ({ebt:+.3})  {}{}",
                    if br_known { "1.5B" } else { "off" },
                    r.h,
                    r.bt.map_or("-".to_string(), |b| format!("{b:.3}")),
                    r.label,
                    if wrong_class {
                        "   <-- MISCLASSIFIED"
                    } else {
                        ""
                    }
                );
                if esn0 >= 20.0 {
                    t.n += 1;
                    t.misclass += usize::from(wrong_class);
                    t.worst_h = t.worst_h.max(eh.abs());
                    if ebt.is_finite() {
                        t.worst_bt = t.worst_bt.max(ebt.abs() / bt.unwrap());
                    }
                    if eh.abs() > 0.03 {
                        fails.push(format!("{name} {esn0} dB: h {}", r.h));
                    }
                    if wrong_class {
                        fails.push(format!(
                            "{name} {esn0} dB LPF {br_known}: misclassified ({})",
                            r.label
                        ));
                    } else if let (Some(a), Some(b)) = (r.bt, bt)
                        && (a - b).abs() > 0.2 * b
                    {
                        fails.push(format!("{name} {esn0} dB LPF {br_known}: BT {a}"));
                    }
                }
            }
        }
    }
    println!(
        "Es/N0 ≥ 20 dB: {} runs, {} misclassified, worst |Δh| {:.4}, worst BT error {:.1} %",
        t.n,
        t.misclass,
        t.worst_h,
        100.0 * t.worst_bt
    );
    assert!(fails.is_empty(), "{fails:#?}");
}

#[test]
fn d31_errors_and_short_fragment() {
    let s = sa_gen::msk(&sa_gen::MskParams {
        sample_rate: SR,
        carrier: FC,
        baud: BR,
        len: 4000,
        amp: 0.5,
        bt: None,
        complex: false,
        seed: 1,
    });
    let f = pd(&Signal::new(s, SR, "msk"), (1000.0, 3000.0), None);
    let x = real(&f);
    // 4000 samples = 250 symbols: enough. 400 samples = 25 symbols: too short.
    let r = fsk::fsk_shape(x, (0, x.len()), SR, BR, None).unwrap();
    println!("MSK: {}", r.label);
    assert!((r.h - 0.5).abs() < 0.02 && r.bt.is_none());
    assert!(fsk::fsk_shape(x, (0, 400), SR, BR, None).is_err());
    assert!(fsk::fsk_shape(x, (0, x.len()), SR, 0.0, None).is_err());
    assert!(fsk::fsk_shape(x, (0, x.len()), SR, 5000.0, None).is_err());
    // Silence: no panic.
    let z = vec![2000.0f32; 8000];
    let r = fsk::fsk_shape(&z, (0, z.len()), SR, BR, None);
    println!("constant input: {:?}", r.as_ref().map(|r| r.label.clone()));
}
