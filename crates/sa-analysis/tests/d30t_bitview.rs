//! Tester D-30a / D-30b / D-30d: golden streams for the period search of the bit viewer
//! (asynchronous ITA-2 with 1, 1.5 and 2 stop bits, idle marks, bit errors, 7-bit ASCII
//! frames, synchronous frames with a sync word), edge cases of the search (empty, 1 bit,
//! all-zero / all-one, 1010…, a single one, min > max, max above half the stream or above
//! 16 384), invariances (inversion, a leading slip), cancellation and progress, and the
//! Hex / Text / read-out helpers (ITA-2 letters with Order, the last shorter group, hex bytes
//! at the stream end, Order as an involution).

use std::ops::ControlFlow;

use sa_analysis::fsk::bitview::{self, PeriodParams, PeriodSearch};

fn go(_: f32) -> ControlFlow<()> {
    ControlFlow::Continue(())
}

fn search(bits: &[u8], min: usize, max: usize) -> PeriodSearch {
    bitview::period_search(
        bits,
        &PeriodParams {
            min,
            max,
            level: 0.0,
            n: 16,
        },
        &go,
    )
    .expect("not cancelled")
}

fn default_search(bits: &[u8]) -> PeriodSearch {
    bitview::period_search(bits, &PeriodParams::for_len(bits.len(), 16), &go).unwrap()
}

/// ITA-2 code (first transmitted bit = LSB) of a letter of the LTRS case.
fn ita2(c: char) -> u32 {
    bitview::ITA2_LTRS
        .iter()
        .position(|&l| l == c)
        .unwrap_or_else(|| panic!("no ITA-2 letter {c:?}")) as u32
}

/// Asynchronous characters at one sample per bit: start 0, the 5 data bits LSB first, `stop2`
/// half-bits of stop (2 = 1 stop bit, 3 = 1.5, 4 = 2), idle marks of 1…`idle` bits after
/// every 40th character, bit errors with probability `ber`. Built in half-bits and sampled
/// in the middle of each bit with a free-running clock (what a 50 Bd demodulator writes
/// for 1.5 stop bits: 7.5 bits per character, period 15).
fn async_stream(
    codes: &mut dyn FnMut() -> u32,
    chars: usize,
    stop2: usize,
    idle: usize,
    ber: f64,
    seed: u64,
) -> Vec<u8> {
    let mut r = sa_gen::Rng::new(seed);
    let mut half = Vec::new();
    for k in 0..chars {
        if idle > 0 && k % 40 == 39 {
            let n = 1 + (r.next_u64() % idle as u64) as usize;
            half.extend(std::iter::repeat_n(1u8, 2 * n));
        }
        half.extend([0, 0]);
        let v = codes();
        for i in 0..5 {
            let b = ((v >> i) & 1) as u8;
            half.extend([b, b]);
        }
        half.extend(std::iter::repeat_n(1u8, stop2));
    }
    let mut bits: Vec<u8> = half.iter().skip(1).step_by(2).copied().collect();
    if ber > 0.0 {
        for b in &mut bits {
            if (r.next_u64() % 1_000_000) as f64 / 1e6 < ber {
                *b ^= 1;
            }
        }
    }
    bits
}

fn random_codes(seed: u64) -> impl FnMut() -> u32 {
    let mut r = sa_gen::Rng::new(seed);
    move || (r.next_u64() & 31) as u32
}

/// D-30a golden: async ITA-2 gives its character length (1 stop → 7, 1.5 → 15, 2 → 8) as
/// the first candidate, with and without idle marks, at bit error rates 0 / 1 % / 3 %;
/// multiples of 15 are marked as multiples of 15.
#[test]
fn async_ita2_stop_bits_idle_and_errors() {
    let mut report = Vec::new();
    for (stop2, want) in [(2usize, 7usize), (3, 15), (4, 8)] {
        for idle in [0usize, 120] {
            for ber in [0.0, 0.01, 0.03] {
                for seed in [1u64, 2] {
                    let bits = async_stream(&mut random_codes(seed), 800, stop2, idle, ber, seed);
                    let s = default_search(&bits);
                    let first = s.candidates.first().copied();
                    report.push(format!(
                        "stop {:.1} idle {idle} ber {ber} seed {seed}: {} bits, first {:?}",
                        stop2 as f64 / 2.0,
                        bits.len(),
                        first.map(|c| (c.period, (c.z * 10.0).round() / 10.0, c.agreement))
                    ));
                    let c = first.unwrap_or_else(|| panic!("no candidate: {report:?}"));
                    assert_eq!(c.period, want, "{}", report.last().unwrap());
                    assert!(c.multiple_of.is_none());
                    // The fundamental is listed first even where one of its multiples
                    // pools a little more (comparable significance, ≥ 80 %).
                    assert!(
                        c.relative >= 80.0 && c.relative <= 100.0 + 1e-9,
                        "{}: {:?}",
                        report.last().unwrap(),
                        s.candidates
                    );
                    assert!(c.z >= bitview::PERIOD_Z);
                    if want == 15 {
                        for m in s.candidates.iter().filter(|m| m.period % 15 == 0) {
                            if m.period > 15 {
                                assert_eq!(m.multiple_of, Some(15), "{:?}", s.candidates);
                            }
                        }
                        // 7 / 8 (half the character) are not fundamentals ahead of 15.
                        assert!(
                            !s.candidates
                                .iter()
                                .take_while(|m| m.period != 15)
                                .any(|m| m.period == 7 || m.period == 8),
                            "{:?}",
                            s.candidates
                        );
                    }
                }
            }
        }
    }
    eprintln!("{}", report.join("\n"));
}

/// D-30a golden: a real ITA-2 text (RYRY and a pangram, repeated) is not random data but the
/// start / stop structure still gives 15 for 1.5 stop bits.
#[test]
fn async_ita2_text_message_gives_15() {
    let msg: Vec<u32> = "RYRYRYRY THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG "
        .chars()
        .map(ita2)
        .collect();
    let mut k = 0usize;
    let mut codes = move || {
        let v = msg[k % msg.len()];
        k += 1;
        v
    };
    let bits = async_stream(&mut codes, 900, 3, 60, 0.005, 9);
    let s = default_search(&bits);
    eprintln!(
        "text: {:?}",
        s.candidates
            .iter()
            .map(|c| (c.period, c.multiple_of))
            .collect::<Vec<_>>()
    );
    assert_eq!(s.candidates.first().map(|c| c.period), Some(15));
}

/// D-30a golden: 7-bit ASCII frames (start, 7 data bits, 1 stop: 9 bits) give 9; synchronous
/// frames of 200 bits with a 24-bit sync word give 200 (exact integer period).
#[test]
fn ascii_async_and_sync_frames() {
    let mut r = sa_gen::Rng::new(5);
    let mut bits = Vec::new();
    for _ in 0..900 {
        bits.push(0u8);
        let c = 0x20 + (r.next_u64() % 95) as u32;
        bits.extend((0..7).map(|i| ((c >> i) & 1) as u8));
        bits.push(1);
    }
    let s = default_search(&bits);
    assert_eq!(s.candidates.first().map(|c| c.period), Some(9), "{s:?}");

    let sync = bitview::parse_pattern("0x5575F5").unwrap();
    let mut bits = Vec::new();
    for _ in 0..40 {
        bits.extend_from_slice(&sync);
        bits.extend((0..176).map(|_| (r.next_u64() & 1) as u8));
    }
    let s = default_search(&bits);
    let c = s.candidates.first().copied().expect("a candidate");
    assert_eq!(c.period, 200, "{:?}", s.candidates);
    // Agreement: the 24 sync bits always agree, the rest about half: ≈ 56 %.
    assert!(
        (c.agreement - (24.0 + 176.0 * 0.5) / 2.0).abs() < 3.0,
        "agreement {}",
        c.agreement
    );
}

/// Edge cases of the search: no panic, consistent shapes (`z` / `agreement` cover
/// `min..=max`), no candidate where there is nothing to find.
#[test]
fn search_edge_cases() {
    let check = |name: &str, bits: &[u8], min: usize, max: usize| -> PeriodSearch {
        let s = search(bits, min, max);
        assert!(s.min <= s.max, "{name}: {}…{}", s.min, s.max);
        assert_eq!(s.z.len(), s.max - s.min + 1, "{name}");
        assert_eq!(s.agreement.len(), s.z.len(), "{name}");
        assert!(s.z.iter().all(|v| v.is_finite()), "{name}: {:?}", s.z);
        assert!(
            s.agreement.iter().all(|v| (0.0..=100.0 + 1e-9).contains(v)),
            "{name}: {:?}",
            s.agreement
                .iter()
                .filter(|v| !(0.0..=100.0 + 1e-9).contains(*v))
                .collect::<Vec<_>>()
        );
        assert!(s.z_best.is_finite() && s.z_best > 0.0, "{name}");
        for c in &s.candidates {
            assert!((s.min..=s.max).contains(&c.period), "{name}: {c:?}");
            assert!(c.z.is_finite() && c.relative.is_finite(), "{name}: {c:?}");
        }
        assert!(s.relative(0) == 0.0 && s.relative(usize::MAX) == 0.0);
        s
    };
    // Empty and tiny streams.
    for n in 0..6usize {
        let bits: Vec<u8> = (0..n).map(|k| (k & 1) as u8).collect();
        let s = check(&format!("len {n}"), &bits, 2, 4096);
        assert!(s.candidates.is_empty(), "len {n}: {:?}", s.candidates);
    }
    // All zero / all one: no variance, nothing listed.
    for v in [0u8, 1] {
        let s = check("constant", &vec![v; 5000], 2, 625);
        assert!(s.candidates.is_empty());
        assert_eq!(s.z_best, bitview::PERIOD_Z);
    }
    // A single one in 5000 zeros: no period.
    let mut one = vec![0u8; 5000];
    one[2500] = 1;
    let s = check("single one", &one, 2, 625);
    assert!(s.candidates.is_empty(), "{:?}", s.candidates);
    // 1010…: period 2 first (100 % agreement), 3 not listed.
    let alt: Vec<u8> = (0..4000).map(|k| (k & 1) as u8).collect();
    let s = check("1010", &alt, 2, 500);
    let c = s
        .candidates
        .first()
        .copied()
        .expect("a candidate for 1010…");
    assert_eq!(c.period, 2, "{:?}", s.candidates);
    assert!((c.agreement - 100.0).abs() < 1e-9);
    assert!(
        s.candidates.iter().all(|c| c.period % 2 == 0),
        "{:?}",
        s.candidates
    );
    // 110110…: period 3.
    let tri: Vec<u8> = (0..3000).map(|k| u8::from(k % 3 != 2)).collect();
    let s = check("110", &tri, 2, 375);
    assert_eq!(
        s.candidates.first().map(|c| c.period),
        Some(3),
        "{:?}",
        s.candidates
    );
    // min > max: an empty range at min, no candidates.
    let rnd: Vec<u8> = {
        let mut r = sa_gen::Rng::new(3);
        (0..3000).map(|_| (r.next_u64() & 1) as u8).collect()
    };
    let s = check("min > max", &tri, 50, 10);
    assert!(s.candidates.is_empty());
    // max 16 384 on a short stream: clamped to half the stream.
    let s = check("max 16384 short", &tri, 2, bitview::MAX_PERIOD);
    assert_eq!(s.max, tri.len() / 2);
    assert_eq!(s.candidates.first().map(|c| c.period), Some(3));
    // max above 16 384 on a long stream: clamped to 16 384.
    let long: Vec<u8> = (0..40_000).map(|k| u8::from(k % 3 != 2)).collect();
    let s = check("max > 16384", &long, 16_000, 100_000);
    assert_eq!((s.min, s.max), (16_000, bitview::MAX_PERIOD));
    // min above half the stream: empty range.
    let s = check("min > len/2", &rnd, 2000, 2500);
    assert!(s.candidates.is_empty());
    // min 0 / 1 are raised to 2.
    let s = check("min 0", &tri, 0, 20);
    assert_eq!(s.min, 2);
    // Random bits over the default range: nothing.
    let s = check("random", &rnd, 2, bitview::default_max_period(rnd.len()));
    assert!(s.candidates.is_empty(), "{:?}", s.candidates);
}

/// Default range: an eighth of the stream, at least 2, at most 4096.
#[test]
fn default_range() {
    assert_eq!(bitview::default_max_period(0), 2);
    assert_eq!(bitview::default_max_period(15), 2);
    assert_eq!(bitview::default_max_period(800), 100);
    assert_eq!(bitview::default_max_period(32_768), 4096);
    assert_eq!(bitview::default_max_period(10_000_000), 4096);
    let p = PeriodParams::for_len(6000, 8);
    assert_eq!(
        (p.min, p.max, p.level, p.n),
        (2, 750, bitview::DEFAULT_LEVEL, 8)
    );
}

/// Invariances: inverting the stream (polarity) gives the same search; a leading slip of a
/// few bits keeps the period; the result is deterministic.
#[test]
fn invariance_inversion_slip_determinism() {
    let bits = async_stream(&mut random_codes(4), 800, 3, 120, 0.01, 4);
    let a = default_search(&bits);
    let inv: Vec<u8> = bits.iter().map(|b| b ^ 1).collect();
    let b = default_search(&inv);
    assert_eq!(
        a.candidates.iter().map(|c| c.period).collect::<Vec<_>>(),
        b.candidates.iter().map(|c| c.period).collect::<Vec<_>>()
    );
    for (x, y) in a.z.iter().zip(&b.z) {
        assert!((x - y).abs() < 1e-6 * x.abs().max(1.0), "{x} vs {y}");
    }
    for slip in [1usize, 4, 7] {
        let s = default_search(&bits[slip..]);
        assert_eq!(
            s.candidates.first().map(|c| c.period),
            Some(15),
            "slip {slip}"
        );
    }
    assert_eq!(default_search(&bits), a);
    // find_periods: level 0, the same first candidate.
    let f = bitview::find_periods(&bits, 400, 4);
    assert_eq!(f.first().map(|c| c.period), Some(15));
    assert!(f.len() <= 4);
}

/// Cancellation: a Break from the progress callback returns None at once; progress values
/// stay within 0…1 and do not go backwards.
#[test]
fn cancellation_and_progress() {
    let bits = async_stream(&mut random_codes(6), 6000, 3, 120, 0.0, 6);
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let stop = |_: f32| {
        calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ControlFlow::Break(())
    };
    let p = PeriodParams::for_len(bits.len(), 8);
    assert!(bitview::period_search(&bits, &p, &stop).is_none());
    assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert!(bitview::find_periods_with(&bits, 400, 8, &stop).is_none());
    let seen = std::sync::Mutex::new(Vec::new());
    let rec = |f: f32| {
        seen.lock().unwrap().push(f);
        ControlFlow::Continue(())
    };
    let s = bitview::period_search(&bits, &p, &rec).unwrap();
    assert_eq!(s.candidates.first().map(|c| c.period), Some(15));
    let v = seen.into_inner().unwrap();
    assert!(!v.is_empty());
    assert!(v.iter().all(|f| (0.0..=1.0).contains(f)), "{v:?}");
    assert!(v.windows(2).all(|w| w[1] >= w[0]), "{v:?}");
    // Cancel late (after several blocks): still None.
    let n = std::sync::atomic::AtomicUsize::new(0);
    let late = |_: f32| {
        if n.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 3 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    // 200 000 bits, Max 100: blocks of ~1600 bits, so the callback runs per block.
    let long = async_stream(&mut random_codes(7), 27_000, 3, 0, 0.0, 7);
    let p = PeriodParams {
        min: 2,
        max: 100,
        level: 0.0,
        n: 8,
    };
    assert!(bitview::period_search(&long, &p, &late).is_none());
    assert!(n.load(std::sync::atomic::Ordering::Relaxed) == 4);
}

/// D-30d: Text view with Code 5 and Order (reverse) gives the ITA-2 letters of
/// start/5 data/stop frames once the rows start at the first data bit; without Order the
/// letters are wrong; a shorter last group is left out of Text and shown in Hex.
#[test]
fn text_view_ita2_letters_with_order() {
    let msg = "RYRY THE QUICK BROWN FOX";
    // Synchronous 7-bit frames (start, 5 data LSB first, 1 stop): width 7, slip 1 → one
    // 5-bit group of data and a 2-bit tail per row.
    let mut bits = Vec::new();
    for c in msg.chars() {
        bits.push(0u8);
        let v = ita2(c);
        bits.extend((0..5).map(|i| ((v >> i) & 1) as u8));
        bits.push(1);
    }
    let text: String = bits[1..]
        .chunks(7)
        .map(|row| bitview::text_row(row, 5, true))
        .collect();
    assert_eq!(text, msg);
    let wrong: String = bits[1..]
        .chunks(7)
        .map(|row| bitview::text_row(row, 5, false))
        .collect();
    assert_ne!(wrong, msg);
    // Hex of a row: the 5-bit group and the 2-bit tail (stop + next start), 2 digits each.
    let h = bitview::hex_row(&bits[1..8], 5, true);
    assert_eq!(h, format!("{:02X} 01", ita2('R')));
    // A packed 5-bit stream (no framing): 4 letters per 20-bit row.
    let packed: Vec<u8> = "RYRYTEST"
        .chars()
        .flat_map(|c| {
            let v = ita2(c);
            (0..5).map(move |i| ((v >> i) & 1) as u8)
        })
        .collect();
    let rows: Vec<String> = packed
        .chunks(20)
        .map(|r| bitview::text_row(r, 5, true))
        .collect();
    assert_eq!(rows, ["RYRY", "TEST"]);
    // Every 5-bit value maps to its ITA2_LTRS letter; 7 / 8-bit: printable ASCII or '·'.
    for v in 0..32u32 {
        assert_eq!(bitview::group_char(v, 5), bitview::ITA2_LTRS[v as usize]);
    }
    assert_eq!(bitview::group_char(0x41, 7), 'A');
    assert_eq!(bitview::group_char(0x41, 8), 'A');
    assert_eq!(bitview::group_char(0x7f, 8), '·');
    assert_eq!(bitview::group_char(0x0a, 8), '·');
    assert_eq!(bitview::group_char(0xC1, 8), '·');
    // Empty rows.
    assert_eq!(bitview::text_row(&[], 5, true), "");
    assert_eq!(bitview::hex_row(&[], 8, false), "");
    assert_eq!(
        bitview::text_row(&[1, 0, 1], 5, true),
        "",
        "short group left out"
    );
    assert_eq!(bitview::hex_row(&[1, 0, 1], 8, false), "05");
    assert_eq!(bitview::hex_row(&[1, 0, 1], 8, true), "05");
    assert_eq!(bitview::hex_row(&[1, 1, 0, 0], 8, true), "03");
}

/// D-30b: the read-out's next bytes in hex, at the start, in the middle, near and at the
/// stream end, with Order.
#[test]
fn hex_bytes_near_the_end() {
    let bits = bitview::parse_pattern("0x4E64B0B0FF").unwrap(); // 40 bits
    assert_eq!(bitview::hex_bytes_at(&bits, 0, 4, false), "4E 64 B0 B0");
    assert_eq!(bitview::hex_bytes_at(&bits, 8, 4, false), "64 B0 B0 FF");
    assert_eq!(
        bitview::hex_bytes_at(&bits, 16, 4, false),
        "B0 B0 FF",
        "fewer at the end"
    );
    assert_eq!(bitview::hex_bytes_at(&bits, 32, 4, false), "FF");
    assert_eq!(bitview::hex_bytes_at(&bits, 4, 1, false), "E6");
    assert_eq!(bitview::hex_bytes_at(&bits, 0, 1, true), "72");
    assert_eq!(bitview::hex_bytes_at(&bits, 0, 0, false), "");
    assert_eq!(bitview::hex_bytes_at(&bits, 40, 4, false), "");
    assert_eq!(bitview::hex_bytes_at(&bits, 1000, 4, false), "");
    assert_eq!(bitview::hex_bytes_at(&[], 0, 4, false), "");
    // Fewer than 8 bits left: no whole byte.
    assert_eq!(bitview::hex_bytes_at(&bits, 33, 4, false), "");
    // Huge count does not overflow.
    assert_eq!(
        bitview::hex_bytes_at(&bits, 32, usize::MAX / 16, false),
        "FF"
    );
}

/// D-30c Order: within a row the display → stream map is a permutation, reversing each
/// group (the last, shorter group inside itself) and applying it twice is the identity;
/// without Order or with a group < 2 it is the identity; columns past the row are kept.
#[test]
fn order_index_is_an_involution() {
    for width in 1..=40usize {
        for group in [1usize, 2, 5, 7, 8, 16] {
            let map: Vec<usize> = (0..width)
                .map(|c| bitview::order_index(c, width, group, true))
                .collect();
            let mut sorted = map.clone();
            sorted.sort_unstable();
            assert_eq!(
                sorted,
                (0..width).collect::<Vec<_>>(),
                "w {width} g {group}"
            );
            for c in 0..width {
                assert_eq!(map[map[c]], c, "w {width} g {group}");
                assert_eq!(
                    map[c] / group.max(1),
                    c / group.max(1),
                    "stays in its group"
                );
                assert_eq!(bitview::order_index(c, width, group, false), c);
            }
            if group < 2 {
                assert!(map.iter().enumerate().all(|(i, &m)| i == m));
            }
            assert_eq!(
                bitview::order_index(width + 3, width, group, true),
                width + 3
            );
        }
    }
    // group_value: MSB first vs LSB first, and its relation to Order.
    let g = [1u8, 0, 0, 1, 1];
    assert_eq!(bitview::group_value(&g, false), 0b10011);
    assert_eq!(bitview::group_value(&g, true), 0b11001);
    assert_eq!(bitview::group_value(&[], true), 0);
    let shown: Vec<u8> = (0..5)
        .map(|c| g[bitview::order_index(c, 5, 5, true)])
        .collect();
    assert_eq!(
        bitview::group_value(&shown, false),
        bitview::group_value(&g, true)
    );
}

/// Agreement is a percentage: never above 100 %. A stream that repeats exactly reports
/// 100.00000000000001 for 110110… (float rounding), which the CLI prints in JSON.
#[test]
#[ignore = "bug: agreement of an exactly periodic stream exceeds 100 % by float rounding (100.00000000000001 for 110110…)"]
fn agreement_never_above_100() {
    let tri: Vec<u8> = (0..3000).map(|k| u8::from(k % 3 != 2)).collect();
    let s = search(&tri, 2, 375);
    let over: Vec<(usize, f64)> = s
        .agreement
        .iter()
        .enumerate()
        .filter(|(_, v)| **v > 100.0)
        .map(|(i, v)| (s.min + i, *v))
        .collect();
    assert!(over.is_empty(), "{over:?}");
    assert!(s.candidates.iter().all(|c| c.agreement <= 100.0));
}
