//! GitHub #27 tester: a demodulation must not report "locked" on a false-lock point (an
//! offset of k·Br/M from the true carrier, where a decision-directed loop sees valid symbols).
//! Both tests failed on head 3961416 (fixed: the AFC searches the auto range and abstains on
//! a comb sideline of a carrier beyond its search):
//!
//! * `afc_comb_sideline_beyond_the_search_range` — pre-existing (main 6c30574 gives the same
//!   numbers): with the true carrier beyond the AFC's ±0.1·Br search, the AFC takes the X^M
//!   comb sideline `M·Δf − Br` that falls inside it, i.e. the false point Δf − Br/M, and the
//!   loop reports a lock there (QPSK 1200 Bd +405 Hz → 2505 Hz; 8-PSK 2400 Bd +405 Hz →
//!   4905 Hz, MER 16 dB).
//! * `hard_qam16_beyond_the_afc_search` — new with Hard: QAM-16 at 300 Bd, the carrier
//!   0.1125·Br (+33.75 Hz) off, inside the auto range (67.5 Hz) but beyond the AFC's search
//!   (30 Hz); the AFC abstains, Hard's wide loop jumps to −41.3 Hz (truth − Br/4) and reports
//!   a lock with MER 20.5 dB and the final carrier 75 Hz off.

mod pp27t_common;

use pp27t_common::*;
use sa_analysis::phaseplane::PllSpeed;
use sa_core::Selection;

/// `(name, modulation, Br, true offset, seed, SNR)`.
type Case = (&'static str, Mod, f64, f64, u64, f64);

fn check(cases: &[Case], speeds: &[PllSpeed]) -> Vec<String> {
    let mut fails = Vec::new();
    for &(name, m, br, df, seed, snr) in cases {
        let fc = fc_for(br);
        let s = record(m, br, 6000, fc + df, Some(snr), 0.0, seed);
        for &pll in speeds {
            let r = demod(&s, &Selection::default(), &params(m, br, fc, pll, 0.0));
            let st = &r.stats;
            println!("{name} {pll:?}: {}", line(&r));
            if st.carrier_locked && (st.final_carrier_hz - (fc + df)).abs() > 1.0 + 0.002 * br {
                fails.push(format!(
                    "{name} {pll:?}: locked {:+.2} Hz from the true carrier: {}",
                    st.final_carrier_hz - (fc + df),
                    line(&r)
                ));
            }
        }
    }
    fails
}

#[test]
fn afc_comb_sideline_beyond_the_search_range() {
    let cases: [Case; 3] = [
        ("QPSK 1200 Bd +405 Hz", Mod::Qpsk, 1200.0, 405.0, 51, 20.0),
        ("QPSK 1200 Bd -405 Hz", Mod::Qpsk, 1200.0, -405.0, 51, 20.0),
        ("8-PSK 2400 Bd +405 Hz", Mod::Psk8, 2400.0, 405.0, 29, 15.0),
    ];
    let fails = check(&cases, &PllSpeed::ALL);
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn hard_qam16_beyond_the_afc_search() {
    let cases: [Case; 1] = [(
        "QAM-16 300 Bd +33.75 Hz",
        Mod::Qam16,
        300.0,
        33.75,
        27,
        15.0,
    )];
    let fails = check(&cases, &PllSpeed::ALL);
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// #27 review: QPSK at 1200 Bd with the carrier near the edge of the AFC's search
/// (0.2…0.225·Br): the X^4 sideline `4·Δf − Br` inside the search is the false point
/// `Δf − Br/4`, and the prior of the comb pick (centred on the entered carrier) took it —
/// Medium reported a lock 300 Hz off (+240 Hz 8 dB → −60 Hz; +250 Hz 20 dB → −50 Hz;
/// +265 Hz 8 / 20 dB → −35 Hz). Now the strongest line, confirmed by the decision-free coarse
/// estimate, is taken. Every speed: the true carrier, or not locked.
#[test]
fn qpsk_near_the_edge_of_the_afc_search() {
    let cases: [Case; 4] = [
        (
            "QPSK 1200 Bd +240 Hz 8 dB",
            Mod::Qpsk,
            1200.0,
            240.0,
            21,
            8.0,
        ),
        (
            "QPSK 1200 Bd +250 Hz 20 dB",
            Mod::Qpsk,
            1200.0,
            250.0,
            21,
            20.0,
        ),
        (
            "QPSK 1200 Bd +265 Hz 8 dB",
            Mod::Qpsk,
            1200.0,
            265.0,
            21,
            8.0,
        ),
        (
            "QPSK 1200 Bd +265 Hz 20 dB",
            Mod::Qpsk,
            1200.0,
            265.0,
            21,
            20.0,
        ),
    ];
    let fails = check(&cases, &PllSpeed::ALL);
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
