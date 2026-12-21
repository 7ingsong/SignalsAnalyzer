//! Tester D-33 (slow): the reviewer's Auto sweep over more seeds (9 cases × 0 / 0.5 / 1 /
//! 2 % bit errors × 12 seeds = 432 streams; the fast suite runs seed 1 in
//! `d33t_async_decode.rs`), and Auto on a stream longer than `AUTO_MAX_BITS`.

mod d33_common;

use std::ops::ControlFlow;

use d33_common::{Case, Rng, add_errors, auto_label, ita2};
use sa_analysis::fsk::async_decode::{self as ad, AUTO_MAX_BITS, StopBits, encode, ita2_encode};

/// Every case at every bit error rate and seed: Auto finds the setup the stream was sent
/// with (2-stop streams stay 2-stop with noise, 1.5 stays 1.5, 7E1 stays 7E1).
#[test]
fn slow_d33_auto_sweep() {
    let mut fails = Vec::new();
    let mut table = String::new();
    for case in Case::AUTO {
        table += &format!("{case:?}:");
        for ber in [0.0, 0.005, 0.01, 0.02] {
            let mut ok = 0;
            for seed in 1..=12u64 {
                let mut rng = Rng::new(seed);
                let (_, clean) = case.stream(&mut rng);
                let bits = add_errors(&clean, ber, &mut rng);
                let got = auto_label(&bits);
                if got.as_deref() == Some(case.want()) {
                    ok += 1;
                } else {
                    fails.push(format!(
                        "{case:?} ber {ber} seed {seed}: {got:?} (want {})",
                        case.want()
                    ));
                }
            }
            table += &format!(" {ber}: {ok}/12");
        }
        table += "\n";
    }
    eprintln!("{table}");
    assert!(fails.is_empty(), "{table}{fails:#?}");
}

/// Auto ranks on the first AUTO_MAX_BITS bits of a longer stream.
#[test]
fn slow_d33_auto_long_stream_uses_the_first_bits() {
    let text = "RYRYRYRY CQ CQ DE TEST 0123456789\n".repeat(9_000);
    let p = ita2(StopBits::OneHalf);
    let bits = encode(&ita2_encode(&text), &p, &[]);
    assert!(bits.len() > AUTO_MAX_BITS, "{}", bits.len());
    let r = ad::auto_detect(&bits, &ad::AsyncParams::default(), &|_| {
        ControlFlow::Continue(())
    })
    .unwrap();
    assert_eq!(r.bits_used, AUTO_MAX_BITS);
    let b = r.best().unwrap();
    assert_eq!(b.params.label(), "ITA-2 5N1.5");
    assert_eq!(b.errors, 0);
}
