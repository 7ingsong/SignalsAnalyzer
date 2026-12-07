//! M4 tester: bit stream formats (P-21, E-3) and Gray mapping tables (bin / bytes / HEX with
//! the `x` separator / code-map symbols), exact round trips with known symbols, and the
//! Gray property of PSK-2/4/8/16 and QAM-16/64 labels.

use sa_analysis::phaseplane::bits::{self, BitFormat, CODE_MAP};
use sa_analysis::phaseplane::{Constellation, ConstellationKind};
use sa_gen::Rng;

fn psk(n: u32) -> Constellation {
    Constellation::new(ConstellationKind::Psk, n)
}

/// Parse the formats back (test-side inverse).
fn parse_bin(t: &[u8]) -> Vec<u8> {
    t.iter().map(|&c| c - b'0').collect()
}
fn unpack(b: &[u8], nbits: usize) -> Vec<u8> {
    let mut v: Vec<u8> = b
        .iter()
        .flat_map(|&x| (0..8).rev().map(move |k| (x >> k) & 1))
        .collect();
    v.truncate(nbits);
    v
}
fn parse_hex(t: &[u8]) -> Vec<u8> {
    let s = std::str::from_utf8(t).unwrap();
    if s.is_empty() {
        return Vec::new();
    }
    s.split('x')
        .map(|h| u8::from_str_radix(h, 16).unwrap())
        .collect()
}
/// Label → index of a constellation.
fn index_of_label(c: &Constellation, l: u32) -> u32 {
    (0..c.order()).find(|&i| c.label(i) == l).unwrap()
}

#[test]
fn exact_gray_tables() {
    let tab = |c: &Constellation| (0..c.order()).map(|i| c.label(i)).collect::<Vec<_>>();
    assert_eq!(tab(&psk(2)), vec![0, 1]);
    assert_eq!(tab(&psk(4)), vec![0, 1, 3, 2]);
    assert_eq!(tab(&psk(8)), vec![0, 1, 3, 2, 6, 7, 5, 4]);
    assert_eq!(
        tab(&psk(16)),
        (0..16).map(|k: u32| k ^ (k >> 1)).collect::<Vec<_>>()
    );
    for (k, side) in [
        (ConstellationKind::Qam16, 4u32),
        (ConstellationKind::Qam64, 8),
    ] {
        let c = Constellation::new(k, 0);
        let b = side.trailing_zeros();
        for q in 0..side {
            for i in 0..side {
                let g = |v: u32| v ^ (v >> 1);
                assert_eq!(
                    c.label(i + side * q),
                    (g(i) << b) | g(q),
                    "{k:?} i {i} q {q}"
                );
            }
        }
    }
}

#[test]
fn gray_property_and_bijection() {
    for n in [2u32, 4, 8, 16, 32] {
        let c = psk(n);
        assert_eq!(c.bits_per_symbol(), n.trailing_zeros());
        let mut l: Vec<u32> = (0..n).map(|i| c.label(i)).collect();
        // Angular neighbours differ in exactly one bit (also across the wrap).
        for k in 0..n {
            assert_eq!(
                (c.label(k) ^ c.label((k + 1) % n)).count_ones(),
                1,
                "PSK-{n} {k}"
            );
        }
        l.sort_unstable();
        assert_eq!(l, (0..n).collect::<Vec<_>>(), "PSK-{n} bijection");
    }
    for k in [ConstellationKind::Qam16, ConstellationKind::Qam64] {
        let c = Constellation::new(k, 0);
        let n = c.order();
        let mut l: Vec<u32> = (0..n).map(|i| c.label(i)).collect();
        l.sort_unstable();
        assert_eq!(l, (0..n).collect::<Vec<_>>(), "{k:?} bijection");
        // Nearest neighbours (distance = grid step) differ in exactly one bit.
        let step = (0..n)
            .flat_map(|a| (0..n).map(move |b| (a, b)))
            .filter(|(a, b)| a != b)
            .map(|(a, b)| (c.point(a) - c.point(b)).norm())
            .fold(f32::INFINITY, f32::min);
        for a in 0..n {
            for b in 0..n {
                if a != b && (c.point(a) - c.point(b)).norm() < step * 1.01 {
                    assert_eq!((c.label(a) ^ c.label(b)).count_ones(), 1, "{k:?} {a}-{b}");
                }
            }
        }
    }
    // QAM-32 (cross): labels are the indices (not Gray, documented); still a bijection.
    let c = Constellation::new(ConstellationKind::Qam32, 0);
    assert_eq!(
        (0..32).map(|i| c.label(i)).collect::<Vec<_>>(),
        (0..32).collect::<Vec<_>>()
    );
}

#[test]
fn formats_round_trip_with_known_symbols() {
    let mut rng = Rng::new(5);
    for (kind, n) in [
        (ConstellationKind::Psk, 2u32),
        (ConstellationKind::Psk, 4),
        (ConstellationKind::Psk, 8),
        (ConstellationKind::Psk, 16),
        (ConstellationKind::Psk, 32),
        (ConstellationKind::Qam16, 16),
        (ConstellationKind::Qam32, 32),
        (ConstellationKind::Qam64, 64),
    ] {
        let c = Constellation::new(kind, n);
        let bps = c.bits_per_symbol() as usize;
        for len in [0usize, 1, 2, 3, 7, 8, 9, 1001] {
            let idx: Vec<u32> = (0..len)
                .map(|_| (rng.next_u64() % u64::from(c.order())) as u32)
                .collect();
            let b = bits::symbol_bits(&idx, &c, false);
            assert_eq!(b.len(), len * bps);
            // Bits → indices via the labels: exact.
            let back: Vec<u32> = b
                .chunks(bps)
                .map(|ch| index_of_label(&c, ch.iter().fold(0, |a, &x| a << 1 | u32::from(x))))
                .collect();
            assert_eq!(back, idx, "{kind:?} {n} len {len}");
            // bin.
            let t = bits::format(&b, &idx, BitFormat::Bits);
            assert!(t.iter().all(|&ch| ch == b'0' || ch == b'1'));
            assert_eq!(parse_bin(&t), b);
            // bytes (MSB first, zero-padded).
            let by = bits::format(&b, &idx, BitFormat::Bytes);
            assert_eq!(by.len(), b.len().div_ceil(8));
            assert_eq!(unpack(&by, b.len()), b);
            if !b.len().is_multiple_of(8) {
                let pad = 8 - b.len() % 8;
                assert_eq!(
                    by.last().unwrap() & ((1u8 << pad) - 1),
                    0,
                    "padding is zero"
                );
            }
            // hex with 'x'.
            let hx = bits::format(&b, &idx, BitFormat::Hex);
            assert_eq!(parse_hex(&hx), by);
            assert_eq!(
                hx.iter().filter(|&&ch| ch == b'x').count(),
                by.len().saturating_sub(1)
            );
            assert!(
                hx.iter()
                    .all(|&ch| ch == b'x' || ch.is_ascii_digit() || (b'A'..=b'F').contains(&ch))
            );
            // symbols (code map 0–9A–V; 64-point QAM has no single-character code).
            let sy = bits::format(&b, &idx, BitFormat::Symbols);
            assert_eq!(sy.len(), len);
            for (ch, &i) in sy.iter().zip(&idx) {
                if i < 32 {
                    assert_eq!(*ch, CODE_MAP[i as usize]);
                } else {
                    assert_eq!(*ch, b'?', "QAM-64 index {i} outside the 32-symbol code map");
                }
            }
        }
    }
}

#[test]
fn differential_bits_are_rotation_invariant() {
    let mut rng = Rng::new(6);
    for n in [2u32, 4, 8, 16] {
        let c = psk(n);
        let idx: Vec<u32> = (0..500)
            .map(|_| (rng.next_u64() % u64::from(n)) as u32)
            .collect();
        let d0 = bits::symbol_bits(&idx, &c, true);
        assert_eq!(
            d0.len(),
            499 * c.bits_per_symbol() as usize,
            "first symbol gives no bits"
        );
        for rot in 1..n {
            let r: Vec<u32> = idx.iter().map(|&i| (i + rot) % n).collect();
            assert_eq!(bits::symbol_bits(&r, &c, true), d0, "PSK-{n} rot {rot}");
        }
        // Steps: label of (k_n − k_{n−1}) mod n.
        for (k, ch) in d0.chunks(c.bits_per_symbol() as usize).enumerate() {
            let step = (idx[k + 1] + n - idx[k]) % n;
            let l = ch.iter().fold(0, |a, &x| a << 1 | u32::from(x));
            assert_eq!(l, c.label(step));
        }
    }
    // QAM ignores `differential` (always absolute).
    let q = Constellation::new(ConstellationKind::Qam16, 0);
    assert_eq!(
        bits::symbol_bits(&[1, 5, 9], &q, true),
        bits::symbol_bits(&[1, 5, 9], &q, false)
    );
    // Empty and single-symbol inputs.
    assert!(bits::symbol_bits(&[], &psk(4), true).is_empty());
    assert!(bits::symbol_bits(&[3], &psk(4), true).is_empty());
    assert!(bits::format(&[], &[], BitFormat::Hex).is_empty());
}

#[test]
fn format_names_parse_back() {
    for f in BitFormat::ALL {
        assert_eq!(BitFormat::parse(f.name()), Some(f));
        assert_eq!(BitFormat::parse(&f.name().to_uppercase()), Some(f));
    }
    assert_eq!(BitFormat::parse("nope"), None);
}
