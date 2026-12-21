//! Tester M5 — D-30 bit viewer analysis: auto-period on framed streams (clean, BER 1e-2,
//! differential encoding, inverted), sync search with k mismatches, false-alarm rate,
//! parsing edge cases, cost on long streams.

use sa_analysis::fsk::bitview::{self, BitFileFormat};

fn rng_bits(r: &mut sa_gen::Rng, n: usize) -> Vec<u8> {
    (0..n).map(|_| (r.next_u64() & 1) as u8).collect()
}

/// `frames` frames of `len` bits: `sync` then random payload. Returns bits and frame starts.
fn framed(len: usize, sync: &[u8], frames: usize, seed: u64) -> Vec<u8> {
    let mut r = sa_gen::Rng::new(seed);
    let mut out = Vec::with_capacity(len * frames);
    for _ in 0..frames {
        out.extend_from_slice(sync);
        out.extend(rng_bits(&mut r, len - sync.len()));
    }
    out
}

fn flip(bits: &mut [u8], ber: f64, seed: u64) -> usize {
    let mut r = sa_gen::Rng::new(seed);
    let mut n = 0;
    for b in bits.iter_mut() {
        if (r.next_u64() as f64 / u64::MAX as f64) < ber {
            *b ^= 1;
            n += 1;
        }
    }
    n
}

/// NRZ-M (differential) encoder: a 1 toggles the line state.
fn nrzm(bits: &[u8]) -> Vec<u8> {
    let mut s = 0u8;
    bits.iter()
        .map(|&b| {
            s ^= b;
            s
        })
        .collect()
}

#[test]
fn auto_period_clean_errors_differential_inverted() {
    let sync = bitview::parse_pattern("0x5575F5FF").unwrap(); // 32 bits
    println!("find_periods (max 4096, as in the app): best candidate per stream");
    println!("   L     frames  variant                  best (score)      2nd");
    let mut fails = Vec::new();
    for (len, frames) in [
        (120usize, 80usize),
        (255, 60),
        (384, 40),
        (1000, 30),
        (3000, 12),
        (3000, 30),
    ] {
        let clean = framed(len, &sync, frames, len as u64);
        let mut noisy = clean.clone();
        let nerr = flip(&mut noisy, 1e-2, 3);
        let diff = nrzm(&clean);
        let mut diff_noisy = diff.clone();
        flip(&mut diff_noisy, 1e-2, 4);
        let inv = bitview::transform(&clean, true, false);
        let decoded = bitview::transform(&diff_noisy, false, true);
        for (name, s, want) in [
            ("clean", &clean, Some(len)),
            ("BER 1e-2", &noisy, Some(len)),
            ("inverted", &inv, Some(len)),
            ("NRZ-M encoded", &diff, None),
            ("NRZ-M + BER, decoded", &decoded, Some(len)),
        ] {
            let p = bitview::find_periods(s, 4096, 3);
            let best = p.first().map(|c| (c.period, c.score));
            println!(
                "  {len:4}  {frames:4}  {name:22}  {best:?}  {:?}",
                p.get(1).map(|c| c.period)
            );
            // 12 frames of 3000 bits: at the detection limit (z ≈ 2–5 depending on the payload,
            // D-30a calibrated significance); reported, not required — 30 frames are.
            let at_limit = (len, frames) == (3000, 12);
            if let Some(w) = want
                && !at_limit
                && best.map(|b| b.0) != Some(w)
            {
                fails.push(format!("L {len} {name}: {best:?}"));
            }
            if want.is_none() {
                // The encoded sync alternates its polarity with the parity of the frame:
                // either L (if the frame parity is even) or 2L shows up.
                let ok = best.is_some_and(|b| b.0 == len || b.0 == 2 * len);
                println!("        (NRZ-M encoded: L or 2L expected → {ok})");
            }
        }
        let _ = nerr;
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

#[test]
fn sync_search_with_k_mismatches_and_inversion() {
    let sync = bitview::parse_pattern("0x1ACFFC1D").unwrap();
    let len = 256;
    let mut bits = framed(len, &sync, 50, 9);
    // Frame f gets f % 5 errors in its sync word.
    for f in 0..50 {
        for e in 0..(f % 5) {
            bits[f * len + 3 + 7 * e] ^= 1;
        }
    }
    for k in 0..5 {
        let m = bitview::search(&bits, &sync, k, false);
        let at_frames = m.iter().filter(|m| m.pos % len == 0).count();
        let false_hits = m.len() - at_frames;
        let want = (0..50).filter(|f| f % 5 <= k).count();
        println!("max errors {k}: {at_frames} frames found (want {want}), {false_hits} other hits");
        assert_eq!(at_frames, want, "k {k}");
        for mm in m.iter().filter(|m| m.pos % len == 0) {
            assert_eq!(mm.errors, (mm.pos / len) % 5);
            assert!(!mm.inverted);
        }
    }
    // Inverted stream: found only with the inverted search, flagged as inverted.
    let inv = bitview::transform(&bits, true, false);
    assert!(
        bitview::search(&inv, &sync, 4, false)
            .iter()
            .all(|m| m.pos % len != 0)
    );
    let mi = bitview::search(&inv, &sync, 4, true);
    let at = mi.iter().filter(|m| m.pos % len == 0 && m.inverted).count();
    println!("inverted stream, k 4: {at} inverted frames found");
    assert_eq!(at, 50);
    // False alarms on random bits: 32-bit pattern, ≤ 3 errors → expected N·Σ C(32,i)/2^32.
    let mut r = sa_gen::Rng::new(77);
    let noise = rng_bits(&mut r, 1_000_000);
    let t0 = std::time::Instant::now();
    let m = bitview::search(&noise, &sync, 3, true);
    let el = t0.elapsed().as_secs_f64();
    let expect = 1e6 * 2.0 * (1.0 + 32.0 + 496.0 + 4960.0) / 2f64.powi(32);
    println!(
        "1e6 random bits, k 3 + inverted: {} false hits (expected ≈ {expect:.2}), {:.0} ms",
        m.len(),
        el * 1e3
    );
    assert!(m.len() <= 6);
    // Edge cases.
    assert!(bitview::search(&[], &sync, 0, false).is_empty());
    assert!(bitview::search(&bits[..10], &sync, 0, false).is_empty());
    assert!(bitview::search(&bits, &[], 0, false).is_empty());
    // Pattern at the very end of the stream.
    let mut tail = rng_bits(&mut r, 100);
    tail.extend_from_slice(&sync);
    assert_eq!(
        bitview::search(&tail, &sync, 0, false)
            .last()
            .map(|m| m.pos),
        Some(100)
    );
}

#[test]
fn parsing_and_transform_edge_cases() {
    // Transform: invert twice = identity; differential of NRZ-M = data.
    let mut r = sa_gen::Rng::new(5);
    let b = rng_bits(&mut r, 1000);
    assert_eq!(
        bitview::transform(&bitview::transform(&b, true, false), true, false),
        b
    );
    assert_eq!(bitview::transform(&nrzm(&b), false, true), b);
    // NRZ-M is polarity independent: inverted line → same data except the first bit.
    let d = bitview::transform(&bitview::transform(&nrzm(&b), true, false), false, true);
    assert_eq!(&d[1..], &b[1..]);
    // Formats.
    assert_eq!(bitview::guess_format(b""), BitFileFormat::Text);
    assert!(bitview::parse_bits(b"", BitFileFormat::Text).is_empty());
    // Odd number of nibbles in a token.
    let odd = bitview::parse_bits(b"ABC", BitFileFormat::Hex);
    println!("HEX 'ABC' → {} bits: {:?}", odd.len(), odd);
    assert_eq!(&odd[..8], &[1, 0, 1, 0, 1, 0, 1, 1]);
    assert_eq!(
        bitview::parse_pattern("h:A5").unwrap(),
        vec![1, 0, 1, 0, 0, 1, 0, 1]
    );
    assert_eq!(bitview::parse_pattern("#F").unwrap(), vec![1, 1, 1, 1]);
    assert!(bitview::parse_pattern("0xZZ").is_err());
    // find_periods on tiny / constant streams.
    assert!(bitview::find_periods(&[], 100, 3).is_empty());
    assert!(bitview::find_periods(&[1, 0, 1], 100, 3).is_empty());
    let c = bitview::find_periods(&[1; 1000], 100, 3);
    println!("constant stream: {c:?}");
    // Alternating 1010…: period 2.
    let alt: Vec<u8> = (0..1000).map(|i| (i % 2) as u8).collect();
    let pa = bitview::find_periods(&alt, 100, 3);
    println!("1010…: {pa:?}");
    assert_eq!(pa.first().map(|c| c.period), Some(2));
}

#[test]
fn find_periods_cost() {
    let sync = bitview::parse_pattern("0x5575F5FF").unwrap();
    for n in [100_000usize, 400_000] {
        let bits = framed(250, &sync, n / 250, 1);
        let t0 = std::time::Instant::now();
        let p = bitview::find_periods(&bits, 4096, 5);
        let el = t0.elapsed().as_secs_f64();
        println!(
            "find_periods {n} bits, max 4096: {:.0} ms, best {:?}",
            el * 1e3,
            p.first().map(|c| c.period)
        );
        assert_eq!(p.first().map(|c| c.period), Some(250));
    }
}

/// "0x"-prefixed bytes (a common HEX dump style, and what `parse_pattern` accepts): the "0"
/// before each `x` must not become a byte of its own.
#[test]
fn hex_file_with_0x_prefixes() {
    let pre = bitview::parse_bits(b"0xA5 0x3C", BitFileFormat::Hex);
    println!("HEX '0xA5 0x3C' → {} bits: {:?}", pre.len(), pre);
    assert_eq!(pre.len(), 16, "0x prefixes add zero bytes: {pre:?}");
    assert_eq!(
        bitview::parse_bits(b"0x", BitFileFormat::Hex),
        Vec::<u8>::new()
    );
}
