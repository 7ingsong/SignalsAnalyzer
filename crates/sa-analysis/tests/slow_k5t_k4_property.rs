//! Tester, K-4 property sweep (slow, release: `scripts/test.sh slow`): 400 (+ 16) random PSK / QAM /
//! OQPSK / π/4-DQPSK / MSK / GMSK / FSK-2 / MFSK-4 / MFSK-8 signals at 8–48 kHz through random
//! channels (clean, an echo about a symbol long, a tilt, a notch with gain 0.5–0.8, tilt plus
//! echo) at 0–30 dB SNR. K-4: no answer above GUESS_CAP has a wrong class (for PSK also the
//! n-Ary / π/4 label) or, at the top, a carrier more than 0.03·Br off.
//!
//! Very deep edge notches (gain ≥ 0.85) are a known problem from before K-5 (QPSK read as a
//! confident PSK-8, carriers ~900 Hz off): `deep_notch_report` prints them and asserts
//! nothing.
//!
//! `k4_never_confidently_wrong_400` asserts that the violations are a subset of [`KNOWN`]
//! (30 before the K-4 fixes after 0.9.0, see the CHANGELOG; five remain, each with its
//! reason). The channel is applied by `k5t_common::run`; the generator specs:
//!   #41 Psk8 48000 16393 3600 Notch(5, 0.61) 12.5 dB: `psk8 --baud 3600 --pulse rect --sr 48000 --freq 16393 --dur 4 --seed 1794` -> PSK-8 (0.55) (carrier err 0.250·Br)
//!   #51 Bpsk 24000 5160 2400 Notch(6, 0.73) 9 dB: `bpsk --baud 2400 --pulse rect --sr 24000 --freq 5160 --dur 4 --seed 1652` -> MSK/GMSK (0.78) (carrier err 0.250·Br)
//!   #107 Bpsk 24000 5597 1200 Notch(10, 0.59) 26 dB: `bpsk --baud 1200 --pulse rrc --alpha 0.8 --sr 24000 --freq 5597 --dur 4 --seed 1936` -> MSK/OQPSK-like (0.52) (carrier err 0.250·Br)
//!   #110 Pi4 8000 2114 2000 Notch(4, 0.65) 13 dB: `pi4-dqpsk --baud 2000 --pulse rrc --alpha 0.5 --sr 8000 --freq 2114 --dur 4 --seed 2123` -> QPSK (0.61) (carrier err 0.125·Br)
//!   #133 Psk8 24000 10546 300 TiltEcho(0.48, 55, 0.44) 10 dB: `psk8 --baud 300 --pulse rrc --alpha 0.35 --sr 24000 --freq 10546 --dur 4 --seed 2655` -> PSK-8 (0.65) (carrier err 0.375·Br)

mod k5t_common;
mod k_common;

use k5t_common::*;
use rayon::prelude::*;
use sa_gen::Rng;

fn sweep(seed: u64, n: usize, deep: bool) -> Vec<Outcome> {
    let mut r = Rng::new(seed);
    let cases: Vec<Case> = (0..n).map(|i| random_case(&mut r, i, deep)).collect();
    cases.par_iter().map(run).collect()
}

/// The K-4 violations left in the 400 cases, with the reason no channel-robust evidence in
/// the tools' summaries tells them apart (a fix needs a new measurement).
const KNOWN: [(&str, &str); 5] = [
    (
        "#41",
        "rect PSK-8 through a notch at the band edge: X⁸'s comb teeth are equal, the auto band \
         cut off the lower sinc null (no hump carrier) and the centre estimate is within \
         0.04·Br of the wrong tooth",
    ),
    (
        "#51",
        "rect BPSK through a notch that leaves its X² line 2·Fc and a clock sideline 2·Fc ± Br \
         as strong: exactly an MSK's pair 2·Fc' ± Br/2 at Fc' = Fc ± Br/4, with a \
         constant envelope and ADP's Br; only X⁴ (one line for BPSK, a pair for MSK) tells \
         them apart, and the auto search stops at X²",
    ),
    (
        "#107",
        "RRC BPSK through a notch, the same X² pair as #51; the varying envelope makes it \
         MSK/OQPSK-like",
    ),
    (
        "#110",
        "RRC π/4-DQPSK through a notch: its X⁴ pair 4·Fc ± Br/2 reads as a QPSK line with a \
         sideline as strong, no hump edges, and the notch raised the envelope kurtosis to 1.39 \
         — a multipath QPSK's (the π/4 reading is raised only below 1.3, or the multipath \
         QPSK goldens become guesses)",
    ),
    (
        "#133",
        "RRC PSK-8 through a tilt and an echo: X⁸ chose a comb tooth 3·Br/8 off with its \
         sidelines 3.6 dB under it, as a multipath QPSK golden's carrier line (3.0 dB) whose \
         centre estimate moved 0.21·Br",
    ),
];

#[test]
fn k4_never_confidently_wrong_400() {
    // The former short sweep (16 more random cases, another seed; it was the fast suite's
    // `k5t_k4_property.rs`): no violation at all.
    let short = sweep(0x5eed_0005, 16, false);
    let short_fails = report(&short);
    assert!(
        short_fails.is_empty(),
        "K-4 violations in the 16-case sweep:\n{}",
        short_fails.join("\n")
    );
    let out = sweep(0x4b34_0400, 400, false);
    let fails = report(&out);
    let unknown: Vec<&String> = fails
        .iter()
        .filter(|f| {
            let id = f.split(' ').next().unwrap_or("");
            !KNOWN.iter().any(|(k, _)| *k == id)
        })
        .collect();
    for (id, why) in KNOWN {
        println!("known K-4 residual {id}: {why}");
    }
    // Keep the list current: a residual that no longer violates K-4 leaves it.
    let fixed: Vec<&str> = KNOWN
        .iter()
        .map(|(k, _)| *k)
        .filter(|k| !fails.iter().any(|f| f.split(' ').next() == Some(k)))
        .collect();
    assert!(
        fixed.is_empty(),
        "known K-4 residuals that no longer violate (remove them from KNOWN): {fixed:?}"
    );
    assert!(
        unknown.is_empty(),
        "K-4 violations outside the known list ({} of {}):\n{}",
        unknown.len(),
        fails.len(),
        unknown
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// Notch-only cases with a gain of 0.85–0.95 (reported, not asserted).
#[test]
fn deep_notch_report() {
    let mut r = Rng::new(0xdee9_0085);
    let mut cases = Vec::new();
    let mut i = 0;
    while cases.len() < 60 {
        let c = random_case(&mut r, i, true);
        i += 1;
        if matches!(c.channel, Channel::Notch(..)) {
            cases.push(c);
        }
    }
    let out: Vec<Outcome> = cases.par_iter().map(run).collect();
    let fails = report(&out);
    println!(
        "deep notches: {} of {} violate K-4 (not asserted)",
        fails.len(),
        out.len()
    );
    for f in &fails {
        println!("DEEP {f}");
    }
}
