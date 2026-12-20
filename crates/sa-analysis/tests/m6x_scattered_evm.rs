//! Tester's O-43 / O-42: EVM honesty. The equalised EVM read-out (`evm_report`, against the
//! decided constellation points) is compared with the true EVM of the same equalised values
//! against the transmitted symbols (one complex gain per channel over the record, pooled
//! over the data channels like the read-out). The read-out may not be more optimistic than
//! the truth by more than a stated margin:
//!
//! - no fading, 15 / 25 dB, with and without scattered pilots: 0.5 dB (measured ≤ 0.03);
//! - with scattered pilots and the pilot channel estimate, a static two-path channel and
//!   two-path fading with a differential Doppler of 0.5, 1 and 2 Hz, 15 / 25 dB: 1.0 dB
//!   (measured ≤ 0.6 dB at 2 Hz, 25 dB);
//! - the DRM-like 16-QAM lattice (+2.5 dB pilots) without fading, 20 / 30 dB: 0.5 dB.
//!
//! The pilot values are left out of both (the read-out's `used`).

#[path = "m6x_scattered_common/mod.rs"]
mod common;

use common::*;

/// `(read-out dB, true dB)` of `c`, with or without the pilot channel among the inputs.
fn evms(c: &Case, pilot_channel: bool) -> (f64, f64) {
    let (x, tx) = c.record();
    let ch = analyse_samples(&x, &c.p);
    let ro = ch
        .evm_report_with(None, pilot_channel)
        .expect("EVM read-out")
        .equalised_db;
    (ro, true_evm_db(c, &ch, &tx, pilot_channel))
}

#[test]
fn evm_readout_honest_without_fading() {
    let mut fails = Vec::new();
    for pilots in [true, false] {
        for snr in [15.0, 25.0] {
            let mut c = Case::hf(600, 5);
            if !pilots {
                c.lat = None;
            }
            c.snr = snr;
            let (ro, t) = evms(&c, true);
            eprintln!("pilots {pilots}, {snr} dB: read-out {ro:.2}, true {t:.2} dB");
            if ro < t - 0.5 {
                fails.push(format!(
                    "pilots {pilots}, {snr} dB: read-out {ro:.2}, true {t:.2}"
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

#[test]
fn evm_readout_honest_under_fading_with_pilots() {
    let mut fails = Vec::new();
    for (echo, dop) in [(0.7, 0.0), (0.65, 0.5), (0.65, 1.0), (0.65, 2.0)] {
        for snr in [15.0, 25.0] {
            let mut c = Case::hf(600, 5);
            c.snr = snr;
            c.fading = Some(Fading {
                echo,
                delay_s: 2e-3,
                doppler_hz: dop,
            });
            let (ro, t) = evms(&c, true);
            eprintln!("echo {echo}, Doppler {dop} Hz, {snr} dB: read-out {ro:.2}, true {t:.2} dB");
            if ro < t - 1.0 {
                fails.push(format!(
                    "echo {echo}, Doppler {dop} Hz, {snr} dB: read-out {ro:.2}, true {t:.2}"
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

#[test]
fn evm_readout_honest_qam16_boosted_pilots() {
    let mut fails = Vec::new();
    for snr in [20.0, 30.0] {
        let mut c = Case::new(73, 9, 600, 8);
        c.lat = Some(Lat {
            step: 4,
            cycle: 5,
            shift: 4,
            b0: 10,
        });
        c.boost = 10f64.powf(2.5 / 20.0);
        c.p.modulation = sa_gen::OfdmModulation::Qam16;
        c.snr = snr;
        let (ro, t) = evms(&c, true);
        eprintln!("16-QAM, {snr} dB: read-out {ro:.2}, true {t:.2} dB");
        if ro < t - 0.5 {
            fails.push(format!("{snr} dB: read-out {ro:.2}, true {t:.2}"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
