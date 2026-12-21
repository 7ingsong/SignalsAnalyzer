//! Tester D-33 (slow): the reviewer's Auto sweep over more seeds (9 cases × 0 / 0.5 / 1 /
//! 2 % bit errors × 12 seeds = 432 streams; the fast suite runs seed 1 in
//! `d33t_async_decode.rs`), Auto on a stream longer than `AUTO_MAX_BITS`, and Auto on 2 M
//! bits of short bursts between long idle (a time bound; the reduced case runs in the fast
//! suite, `async_decode::tests::auto_on_bursts_with_long_idle_is_linear`).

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

/// Auto on 10 × (2000 random bits + 200 000 bits of mark), 2.02 M bits: linear in the
/// stream (it took 74 s when the framer's look-ahead followed the idle to the next burst
/// for every candidate). About 0.05 s on a desktop; the shared CI runners (`CI` set) get a
/// looser bound that only catches a gross slowdown.
#[test]
fn slow_d33_auto_bursts_with_long_idle() {
    let mut rng = Rng::new(7);
    let mut bits = Vec::new();
    for _ in 0..10 {
        bits.extend((0..2000).map(|_| (rng.next_u64() & 1) as u8));
        bits.extend(std::iter::repeat_n(1u8, 200_000));
    }
    for invert in [false, true] {
        let b: Vec<u8> = bits.iter().map(|&x| x ^ u8::from(invert)).collect();
        let t = std::time::Instant::now();
        let a = ad::auto_detect(&b, &ad::AsyncParams::default(), &|_| {
            ControlFlow::Continue(())
        })
        .unwrap();
        let dt = t.elapsed().as_secs_f64();
        assert!(!a.candidates.is_empty());
        let limit = if std::env::var_os("CI").is_some() {
            10.0
        } else {
            2.0
        };
        assert!(dt < limit, "invert {invert}: {dt:.2} s");
    }
}
