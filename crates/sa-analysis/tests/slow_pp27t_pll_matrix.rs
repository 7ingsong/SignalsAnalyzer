//! GitHub #27 (P-12) golden sweep: every PLL speed × BPSK / QPSK / 8-PSK / QAM-16 × 300 /
//! 1200 / 2400 / 4800 Bd (128 runs), AFC on, 15 dB full-band SNR, 8000 symbols, the true
//! carrier
//! * `afc`: 0.05·Br off the entered one (inside the AFC's ±0.1·Br search and the range):
//!   every speed locks with the final carrier within 1 Hz + 0.2 % Br of the truth;
//! * `out`: 1.5 auto carrier ranges off: the AFC's estimate (if any) and the tracked carrier
//!   stay within the range (+0.5 Hz), and no lock is reported at the range edge.
//!
//! Locks on a false point Br/M from the truth beyond the range are printed here and asserted
//! in `pp27t_false_lock.rs`.

mod pp27t_common;

use pp27t_common::*;
use sa_analysis::phaseplane::PllSpeed;
use sa_core::Selection;

const SYMS: usize = 8000;

#[test]
fn speeds_by_modulations_by_rates_inside_and_outside_the_range() {
    let mut fails = Vec::new();
    let mut n = 0;
    for (bi, br) in [300.0, 1200.0, 2400.0, 4800.0].into_iter().enumerate() {
        let fc = fc_for(br);
        for m in Mod::ALL {
            let range = params(m, br, fc, PllSpeed::Medium, 0.0).carrier_range_hz();
            let sign = if bi % 2 == 0 { 1.0 } else { -1.0 };
            for (where_, df) in [("afc", 0.05 * br), ("out", 1.5 * range)] {
                let truth = fc + sign * df;
                let s = record(m, br, SYMS, truth, Some(15.0), 0.0, 27 + bi as u64);
                for pll in PllSpeed::ALL {
                    n += 1;
                    let p = params(m, br, fc, pll, 0.0);
                    let r = demod(&s, &Selection::default(), &p);
                    let st = &r.stats;
                    let dev = max_dev_from(&r, fc, 0);
                    let stored = r.symbols.len();
                    let tail = mean_carrier(&r, stored * 3 / 4, usize::MAX);
                    let tol = 1.0 + 0.002 * br;
                    let name = format!(
                        "{m:?} {br} Bd {pll:?} {where_} (truth {:+.1} Hz, range {range:.1})",
                        truth - fc
                    );
                    println!(
                        "{name}: {}, max dev {dev:.1}, tail {:+.2}",
                        line(&r),
                        tail - fc
                    );
                    if dev > range + 0.5 {
                        fails.push(format!("{name}: left the range, max dev {dev:.2}"));
                    }
                    if st.afc_offset_hz.is_some_and(|a| a.abs() > range) {
                        fails.push(format!("{name}: AFC beyond the range: {}", line(&r)));
                    }
                    if where_ == "afc"
                        && (!st.carrier_locked || (st.final_carrier_hz - truth).abs() > tol)
                    {
                        fails.push(format!("{name}: {}", line(&r)));
                    }
                    // A lock at the range edge (the clamp) is never right: the truth is beyond.
                    if where_ == "out"
                        && st.carrier_locked
                        && (range - (st.final_carrier_hz - fc).abs()) < 0.05 * range
                    {
                        fails.push(format!("{name}: locked at the range edge: {}", line(&r)));
                    }
                }
            }
        }
    }
    println!("{n} runs, {} failures", fails.len());
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
