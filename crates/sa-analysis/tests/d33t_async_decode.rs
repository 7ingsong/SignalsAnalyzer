//! Tester D-33: the asynchronous character decoder (`sa_analysis::fsk::async_decode`).
//!
//! * Goldens: ITA-2 5N1 / 5N1.5 / 5N2 text with LTRS / FIGS, digits and punctuation, every
//!   figures position of both tables (international, US-TTY), CR / LF variants, BELL / WRU,
//!   unshift on space; ASCII 7N1 / 7E1 / 7O1 / 7M1 / 7S1 / 7N2 / 8N1 / 8N2 / 8E1 / 8O1 over
//!   every printable code, controls, Latin-1; MSB first; inverted polarity; differential.
//! * Edges: empty, all ones, all zeros, shorter than a frame, ending mid-frame, leading
//!   garbage, a start bit at bit 0, single bit flips in start / data / parity / stop bits
//!   (counted, recovery within a few characters), a stream of more than 1 M bits,
//!   progress and cancellation of `decode_with` and `auto_detect`.
//! * Text ↔ bits: `char_at_bit` / `char_at_text` consistency, monotonic positions, text
//!   indices in characters (U+FFFD, `·`, `<BEL>`).
//! * Auto: a reduced version of the reviewer's sweep (one seed, 0 / 0.5 / 1 / 2 % bit
//!   errors); the full sweep (more seeds) is in `slow_d33_auto.rs`. Parity / mark / polarity
//!   / order cases.

mod d33_common;

use std::ops::ControlFlow;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use d33_common::{Case, Rng, add_errors, ascii, auto_label, ita2};
use sa_analysis::fsk::async_decode::{
    self as ad, AsyncCode, AsyncDecode, AsyncParams, BLANK_CHAR, CharError, ERROR_CHAR, Figures,
    Parity, StopBits, decode, encode, ita2_encode,
};
use sa_analysis::fsk::bitview;

const TEXT: &str = "ZCZC 12345 RYRYRY\nTHE QUICK BROWN FOX JUMPS OVER THE LAZY DOG\n\
                    0123456789 -?:().,'=/+ 599 73 DE TEST\nNNNN\n";

fn go(_: f32) -> ControlFlow<()> {
    ControlFlow::Continue(())
}

/// The characters of `d` other than its text agree with the stream: start bits are spaces
/// (with the setup's polarity), positions grow, the text pieces tile the text.
fn check_structure(d: &AsyncDecode, bits: &[u8]) {
    let space = u8::from(d.params.invert);
    let mut next_text = 0;
    for (i, c) in d.chars.iter().enumerate() {
        assert_eq!(bits[c.start] & 1, space, "start bit of frame {i}");
        assert!(
            c.start >= 1 && bits[c.start - 1] & 1 != space,
            "edge before frame {i}"
        );
        assert_eq!(c.text_start, next_text, "text of frame {i}");
        next_text += c.text_len;
        if i > 0 {
            assert!(c.start > d.chars[i - 1].start, "starts grow at {i}");
        }
        assert!(c.start + c.bits <= bits.len());
    }
    assert_eq!(next_text, d.text.chars().count());
    assert_eq!(
        d.errors(),
        d.chars.iter().filter(|c| c.error.is_some()).count()
    );
    assert_eq!(
        d.framing_errors,
        d.chars
            .iter()
            .filter(|c| c.error == Some(CharError::Framing))
            .count()
    );
}

// ---------------------------------------------------------------------------------------
// ITA-2 goldens

/// D-33: ITA-2 text with LTRS / FIGS shifts, digits and punctuation with 1, 1.5 and 2 stop
/// bits, back to back and with idle mark, normal and inverted, LSB and MSB first.
#[test]
fn d33t_ita2_text_every_stop_polarity_and_order() {
    let codes = ita2_encode(TEXT);
    for stop in StopBits::ALL {
        for invert in [false, true] {
            for msb_first in [false, true] {
                for idle in [&[][..], &[0, 1, 0, 0, 5, 0, 2][..]] {
                    let p = AsyncParams {
                        invert,
                        msb_first,
                        ..ita2(stop)
                    };
                    let bits = encode(&codes, &p, idle);
                    let d = decode(&bits, &p);
                    let tag = format!("{} idle {idle:?}", p.label());
                    assert_eq!(d.text, TEXT, "{tag}");
                    assert_eq!(d.errors(), 0, "{tag}");
                    assert_eq!(d.chars.len(), codes.len(), "{tag}");
                    assert_eq!(
                        d.chars.iter().map(|c| c.value).collect::<Vec<_>>(),
                        codes,
                        "{tag}"
                    );
                    check_structure(&d, &bits);
                    if idle.is_empty() {
                        let m = d.mean_stop.expect("back-to-back characters");
                        assert!((m - stop.bits()).abs() < 0.02, "{tag}: stop {m}");
                    }
                }
            }
        }
    }
}

/// The wrong polarity / order / stop setting does not give the text (the goldens above are
/// not vacuous).
#[test]
fn d33t_ita2_wrong_settings_do_not_decode() {
    let codes = ita2_encode(TEXT);
    let p = ita2(StopBits::OneHalf);
    let bits = encode(&codes, &p, &[]);
    let inv = AsyncParams { invert: true, ..p };
    let d = decode(&bits, &inv);
    assert_ne!(d.text, TEXT);
    assert!(d.error_rate() > 10.0, "{}", d.summary());
    let msb = AsyncParams {
        msb_first: true,
        ..p
    };
    assert_ne!(decode(&bits, &msb).text, TEXT);
    // 2 stop samples on a 1.5-stop stream: about every other character has a space as its
    // second stop sample.
    let two = AsyncParams {
        stop: StopBits::Two,
        ..p
    };
    assert!(decode(&bits, &two).error_rate() > 20.0);
}

/// Every figures position, international and US-TTY.
#[test]
fn d33t_ita2_figures_tables() {
    // FIGS, then every code except the shifts and the format effectors.
    let codes: Vec<u32> = (0..32u32)
        .filter(|v| !matches!(v, 0 | 2 | 4 | 8 | 27 | 31))
        .collect();
    let mut seq = vec![27u32];
    seq.extend(&codes);
    let p = ita2(StopBits::OneHalf);
    let d = decode(&encode(&seq, &p, &[]), &p);
    // Codes 1 3 5 6 7 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 28 29 30.
    let want_ita2 = "3-'87<WRU>4<BEL>,·:(5+)2·6019?·./=";
    assert_eq!(d.text, want_ita2);
    let us = AsyncParams {
        figures: Figures::UsTty,
        ..p
    };
    let d = decode(&encode(&seq, &us, &[]), &us);
    let want_us = "3-<BEL>87$4',!:(5\")2#6019?&./;";
    assert_eq!(d.text, want_us);
    // Letters of the same codes.
    let mut seq = vec![31u32];
    seq.extend(&codes);
    let d = decode(&encode(&seq, &p, &[]), &p);
    assert_eq!(d.text, "EASIUDRJNFCKTZLWHYPQOBGMXV");
    // `·` is one character in the text and points at its frame.
    let i = d.text.chars().position(|c| c == 'F').unwrap();
    let f = d.char_at_text(i).unwrap();
    assert_eq!(d.chars[f].value, 13);
    let mut seq = vec![27u32, 13, 4, 13];
    seq.insert(0, 3);
    let d = decode(&encode(&seq, &p, &[]), &p);
    assert_eq!(d.text, format!("A{BLANK_CHAR} {BLANK_CHAR}"));
    let i = d.char_at_text(3).unwrap();
    assert_eq!((d.chars[i].value, d.chars[i].text_start), (13, 3));
}

/// CR / LF: CR LF, LF CR, CR CR LF and a lone CR or LF give one break; LF LF, CR LF LF and
/// CR LF CR LF two. The collapsed codes produce no text.
#[test]
fn d33t_ita2_line_breaks() {
    const A: u32 = 3;
    const CR: u32 = 8;
    const LF: u32 = 2;
    for stop in StopBits::ALL {
        let p = ita2(stop);
        for (codes, want) in [
            (&[A, CR, LF, A][..], "A\nA"),
            (&[A, LF, CR, A], "A\nA"),
            (&[A, CR, CR, LF, A], "A\nA"),
            (&[A, CR, A], "A\nA"),
            (&[A, LF, A], "A\nA"),
            (&[A, LF, LF, A], "A\n\nA"),
            (&[A, CR, LF, LF, A], "A\n\nA"),
            (&[A, CR, LF, CR, LF, A], "A\n\nA"),
            // A shift between CR and LF does not split the pair.
            (&[A, CR, 27, LF, 31, A], "A\nA"),
            // NUL does not either.
            (&[A, CR, 0, LF, A], "A\nA"),
            // A space between makes two breaks.
            (&[A, CR, 4, LF, A], "A\n \nA"),
        ] {
            let bits = encode(codes, &p, &[]);
            let d = decode(&bits, &p);
            assert_eq!(d.text, want, "{stop:?} {codes:?}");
            check_structure(&d, &bits);
            let lens: usize = d.chars.iter().map(|c| c.text_len).sum();
            assert_eq!(lens, want.chars().count());
        }
    }
    // ita2_encode: '\n' is CR LF and decodes as one break.
    let p = ita2(StopBits::OneHalf);
    let codes = ita2_encode("A\nB\n\nC");
    assert_eq!(&codes[1..], &[3, 8, 2, 25, 8, 2, 8, 2, 14]);
    assert_eq!(decode(&encode(&codes, &p, &[]), &p).text, "A\nB\n\nC");
}

/// BELL / WRU are marked (`<BEL>`, `<WRU>`), five characters of text for one frame.
#[test]
fn d33t_ita2_bell_and_wru_markers() {
    let p = ita2(StopBits::One);
    // A FIGS J(BELL) D(WRU) LTRS B.
    let codes = [3, 27, 11, 9, 31, 25];
    let bits = encode(&codes, &p, &[]);
    let d = decode(&bits, &p);
    assert_eq!(d.text, "A<BEL><WRU>B");
    check_structure(&d, &bits);
    let bel = d.chars.iter().position(|c| c.value == 11).unwrap();
    assert_eq!((d.chars[bel].text_start, d.chars[bel].text_len), (1, 5));
    for ci in 1..6 {
        assert_eq!(d.char_at_text(ci), Some(bel), "{ci}");
    }
    for ci in 6..11 {
        assert_eq!(d.chars[d.char_at_text(ci).unwrap()].value, 9, "{ci}");
    }
    // US-TTY: BELL is S, D is $.
    let us = AsyncParams {
        figures: Figures::UsTty,
        ..p
    };
    let d = decode(&encode(&[27, 5, 9, 11], &us, &[]), &us);
    assert_eq!(d.text, "<BEL>$'");
}

/// Unshift on space: off by default (figures go on after a space), on: a space returns to
/// letters. Letters are not affected either way.
#[test]
fn d33t_ita2_unshift_on_space() {
    let p = ita2(StopBits::OneHalf);
    assert!(!p.unshift_on_space, "off by default");
    // FIGS 1 space 2 (W), LTRS A space E.
    let codes = [27, 23, 4, 19, 31, 3, 4, 1];
    assert_eq!(decode(&encode(&codes, &p, &[]), &p).text, "1 2A E");
    let on = AsyncParams {
        unshift_on_space: true,
        ..p
    };
    assert_eq!(decode(&encode(&codes, &on, &[]), &on).text, "1 WA E");
    // Unshift on space with US figures.
    let us = AsyncParams {
        figures: Figures::UsTty,
        ..on
    };
    assert_eq!(decode(&encode(&[27, 26, 4, 26], &us, &[]), &us).text, "& G");
}

/// A long text through ita2_encode round-trips (digits and letters interleaved, many shift
/// changes), and the text is the same at every idle pattern.
#[test]
fn d33t_ita2_shift_heavy_round_trip() {
    let text = "A1B2C3 D4E5F6 Q/W? (X)Y.Z, 1A2B3C\n12 34 AB CD\n".repeat(30);
    let codes = ita2_encode(&text);
    let shifts = codes.iter().filter(|&&v| v == 27 || v == 31).count();
    assert!(shifts > 300, "{shifts}");
    for idle in [&[][..], &[3][..], &[0, 0, 0, 1][..]] {
        let p = ita2(StopBits::OneHalf);
        let bits = encode(&codes, &p, idle);
        let d = decode(&bits, &p);
        assert_eq!(d.text, text, "{idle:?}");
        assert_eq!(d.errors(), 0);
        // Shifts produce no text.
        assert!(
            d.chars
                .iter()
                .filter(|c| c.value == 27 || c.value == 31)
                .all(|c| c.text_len == 0)
        );
    }
}

// ---------------------------------------------------------------------------------------
// ASCII goldens

/// Every printable ASCII code, TAB, BEL, controls (`·`), NUL (nothing), CR LF with
/// 7N1 / 7E1 / 7O1 / 7M1 / 7S1 / 7N2 / 7E1.5 and 8N1 / 8N2 / 8E1 / 8O1 / 8M2, both
/// polarities, LSB and MSB first.
#[test]
fn d33t_ascii_every_framing() {
    let mut vals: Vec<u32> = (0x20..0x7F).collect();
    vals.extend([0x09, 0x07, 0x01, 0x1B, 0x00, 0x7F, 0x0D, 0x0A, 0x41]);
    let mut want: String = (0x20u8..0x7F).map(char::from).collect();
    want.push('\t');
    want.push_str("<BEL>");
    want.push(BLANK_CHAR);
    want.push(BLANK_CHAR);
    want.push(BLANK_CHAR); // DEL
    want.push_str("\nA");
    let setups = [
        (AsyncCode::Ascii7, Parity::None, StopBits::One),
        (AsyncCode::Ascii7, Parity::Even, StopBits::One),
        (AsyncCode::Ascii7, Parity::Odd, StopBits::One),
        (AsyncCode::Ascii7, Parity::Mark, StopBits::One),
        (AsyncCode::Ascii7, Parity::Space, StopBits::One),
        (AsyncCode::Ascii7, Parity::None, StopBits::Two),
        (AsyncCode::Ascii7, Parity::Even, StopBits::OneHalf),
        (AsyncCode::Ascii8, Parity::None, StopBits::One),
        (AsyncCode::Ascii8, Parity::None, StopBits::Two),
        (AsyncCode::Ascii8, Parity::Even, StopBits::One),
        (AsyncCode::Ascii8, Parity::Odd, StopBits::One),
        (AsyncCode::Ascii8, Parity::Mark, StopBits::Two),
    ];
    for (code, parity, stop) in setups {
        for invert in [false, true] {
            for msb_first in [false, true] {
                let p = AsyncParams {
                    invert,
                    msb_first,
                    ..ascii(code, parity, stop)
                };
                for idle in [&[][..], &[0, 2, 0, 7][..]] {
                    let bits = encode(&vals, &p, idle);
                    let d = decode(&bits, &p);
                    let tag = format!("{} idle {idle:?}", p.label());
                    assert_eq!(d.text, want, "{tag}");
                    assert_eq!(d.errors(), 0, "{tag}");
                    assert_eq!(d.chars.len(), vals.len(), "{tag}");
                    check_structure(&d, &bits);
                    let head = 1 + code.data_bits() + usize::from(parity != Parity::None);
                    assert!(
                        d.chars.iter().all(|c| c.bits == head + stop.samples()),
                        "{tag}"
                    );
                }
            }
        }
    }
}

/// ASCII 8: Latin-1 (0xA0…0xFF) prints, C1 controls (0x80…0x9F) are `·`.
#[test]
fn d33t_ascii8_latin1_and_c1() {
    let p = ascii(AsyncCode::Ascii8, Parity::None, StopBits::One);
    let vals: Vec<u32> = vec![0xC4, 0xE9, 0xFF, 0xA0, 0x80, 0x9F, 0x41];
    let d = decode(&encode(&vals, &p, &[]), &p);
    assert_eq!(d.text, "Äéÿ\u{A0}··A");
    // Text indices count characters, not UTF-8 bytes.
    let a = d.chars.last().unwrap();
    assert_eq!(a.text_start, 6);
    assert_eq!(d.text.chars().nth(a.text_start), Some('A'));
}

/// Parity errors: a frame with the wrong parity is `�` and counted as a parity error; the
/// neighbours are unaffected. A parity setting on a stream without parity (7N2 read as 7E1)
/// gives about 50 % parity errors.
#[test]
fn d33t_ascii_parity_errors_are_counted() {
    let text = "Parity check 0123456789 abcdefghij";
    let vals: Vec<u32> = text.bytes().map(u32::from).collect();
    for parity in [Parity::Even, Parity::Odd, Parity::Mark, Parity::Space] {
        let p = ascii(AsyncCode::Ascii7, parity, StopBits::One);
        let bits = encode(&vals, &p, &[]);
        // Flip the parity bit of character 5 (4 idle bits, 10-bit frames).
        let k = 4 + 5 * 10 + 8;
        let mut bad = bits.clone();
        bad[k] ^= 1;
        let d = decode(&bad, &p);
        assert_eq!((d.parity_errors, d.framing_errors), (1, 0), "{parity:?}");
        let mut want: Vec<char> = text.chars().collect();
        want[5] = ERROR_CHAR;
        assert_eq!(d.text, want.iter().collect::<String>(), "{parity:?}");
        assert_eq!(d.chars[5].error, Some(CharError::Parity));
        assert!((d.error_rate() - 100.0 / text.len() as f64).abs() < 1e-9);
    }
    let p = ascii(AsyncCode::Ascii7, Parity::None, StopBits::Two);
    let bits = encode(&vals, &p, &[]);
    let d = decode(
        &bits,
        &ascii(AsyncCode::Ascii7, Parity::Even, StopBits::One),
    );
    assert_eq!(d.framing_errors, 0);
    let r = d.parity_errors as f64 / d.chars.len() as f64;
    assert!((0.2..0.8).contains(&r), "{}", d.summary());
}

/// ITA-2 ignores the parity setting.
#[test]
fn d33t_ita2_ignores_parity() {
    let codes = ita2_encode("RYRY 123");
    let p = AsyncParams {
        parity: Parity::Odd,
        ..ita2(StopBits::OneHalf)
    };
    assert_eq!(p.effective_parity(), Parity::None);
    assert_eq!(p.head_bits(), 6);
    assert_eq!(p.label(), "ITA-2 5N1.5");
    let bits = encode(&codes, &ita2(StopBits::OneHalf), &[]);
    assert_eq!(decode(&bits, &p).text, "RYRY 123");
}

/// Differential: a differentially encoded stream decodes after the viewer's differential
/// decoding (`bitview::transform`), and Invert of the viewer with the decoder's polarity
/// inverted gives the text again.
#[test]
fn d33t_differential_and_double_inversion() {
    let p = ita2(StopBits::OneHalf);
    let bits = encode(&ita2_encode(TEXT), &p, &[0, 3]);
    let mut prev = 0u8;
    let diff: Vec<u8> = bits
        .iter()
        .map(|&b| {
            prev ^= b;
            prev
        })
        .collect();
    assert_ne!(decode(&diff, &p).text, TEXT);
    let back = bitview::transform(&diff, false, true);
    assert_eq!(back, bits);
    assert_eq!(decode(&back, &p).text, TEXT);
    // The differential decoding of an inverted stream is the same (differential is
    // polarity-free) except for the first bit.
    let inv_back = bitview::transform(&diff, true, true);
    assert_eq!(&inv_back[1..], &bits[1..]);
    assert_eq!(decode(&inv_back, &p).text, TEXT);
    // Viewer Invert + decoder Invert polarity = identity.
    let inv = bitview::transform(&bits, true, false);
    let pi = AsyncParams { invert: true, ..p };
    let d = decode(&inv, &pi);
    assert_eq!(d.text, TEXT);
    assert_eq!(d.chars, decode(&bits, &p).chars);
}

// ---------------------------------------------------------------------------------------
// Edges

/// Streams without a frame: empty, one bit, all mark, all space, alternating too short,
/// shorter than one frame. No panic, nothing decoded, Auto finds nothing.
#[test]
fn d33t_streams_without_frames() {
    let alt: Vec<u8> = (0..6).map(|i| (i % 2) as u8).collect();
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", vec![]),
        ("0", vec![0]),
        ("1", vec![1]),
        ("10", vec![1, 0]),
        ("ones", vec![1; 10_000]),
        ("zeros", vec![0; 10_000]),
        ("alt6", alt),
        ("short frame", vec![1, 1, 0, 1, 0, 1, 1]),
    ];
    for (name, bits) in &cases {
        for p in [
            ita2(StopBits::OneHalf),
            ascii(AsyncCode::Ascii8, Parity::Even, StopBits::Two),
            AsyncParams {
                invert: true,
                ..ita2(StopBits::One)
            },
        ] {
            let d = decode(bits, &p);
            assert!(d.chars.is_empty() && d.text.is_empty(), "{name}");
            assert_eq!((d.errors(), d.error_rate()), (0, 0.0), "{name}");
            assert_eq!(d.mean_stop, None);
            assert_eq!(d.char_at_bit(0), None);
            assert_eq!(d.char_at_text(0), None);
            assert!(d.summary().contains("0 characters, 0 errors"), "{name}");
        }
        let r = ad::auto_detect(bits, &AsyncParams::default(), &go).unwrap();
        if matches!(*name, "empty" | "0" | "1" | "10" | "ones" | "zeros") {
            assert!(r.candidates.is_empty(), "{name}: {:?}", r.candidates);
            assert!(r.best().is_none());
        }
        assert_eq!(r.bits_used, bits.len());
    }
    // All mark inverted = all space normal: nothing either way; all space inverted is idle.
    let d = decode(
        &[0; 1000],
        &AsyncParams {
            invert: true,
            ..ita2(StopBits::One)
        },
    );
    assert!(d.chars.is_empty());
}

/// A stream cut in the middle of its last character: the complete characters decode, the
/// cut one is dropped (no error, no panic) at every cut position.
#[test]
fn d33t_stream_ending_mid_frame() {
    let p = ita2(StopBits::OneHalf);
    let codes = ita2_encode("RYRYRY");
    let bits = encode(&codes, &p, &[]);
    let full = decode(&bits, &p);
    let last = *full.chars.last().unwrap();
    for cut in last.start..last.start + last.bits {
        let d = decode(&bits[..cut], &p);
        assert_eq!(d.text, "RYRYR", "cut {cut}");
        assert_eq!(d.errors(), 0);
        assert_eq!(d.chars.len(), full.chars.len() - 1);
    }
    assert_eq!(decode(&bits[..last.start + last.bits], &p).text, "RYRYRY");
}

/// Characters of `want` lost before the decoded text falls into step: `want` minus the
/// longest common suffix of `got` and `want`.
fn lost_before_lock(got: &str, want: &str) -> usize {
    want.chars().count() - affected(got, want).1
}

/// Leading garbage (97 random bits, 50 seeds) before a clean back-to-back text: the decoder
/// falls into step, usually at once (median ≤ 1 character lost), at worst within 20
/// characters, and the rest of the text is exact.
#[test]
fn d33t_leading_garbage() {
    let text = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG 0123456789 ".repeat(3);
    // ITA-2 with unshift on space: a FIGS framed from the garbage ends at the next space.
    for p in [
        AsyncParams {
            unshift_on_space: true,
            ..ita2(StopBits::OneHalf)
        },
        ascii(AsyncCode::Ascii7, Parity::Even, StopBits::One),
        ascii(AsyncCode::Ascii8, Parity::None, StopBits::Two),
    ] {
        let vals: Vec<u32> = if p.code == AsyncCode::Ita2 {
            ita2_encode(&text)
        } else {
            text.bytes().map(u32::from).collect()
        };
        let clean = encode(&vals, &p, &[]);
        let mut lost = Vec::new();
        for seed in 0..50 {
            let mut rng = Rng::new(seed);
            let mut bits: Vec<u8> = (0..97).map(|_| (rng.next_u64() & 1) as u8).collect();
            bits.extend(&clean);
            let d = decode(&bits, &p);
            check_structure(&d, &bits);
            lost.push(lost_before_lock(&d.text, &text));
        }
        lost.sort_unstable();
        assert!(
            lost[25] <= 1 && lost[49] <= 20,
            "{}: characters lost {lost:?}",
            p.label()
        );
    }
}

/// Known weakness: 7-bit text sent back to back as 8N1 (bit 7 always 0) also frames with a
/// false alignment (start bit = bit 7 of a letter); after leading garbage the decoder may
/// stay on it for the rest of the text.
#[test]
#[ignore = "bug: 8N1 back-to-back 7-bit text after leading garbage stays misframed for the \
            whole text (18 of 50 seeds lose all 176 characters)"]
fn d33t_leading_garbage_8n1_text() {
    let text = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG ".repeat(4);
    let p = ascii(AsyncCode::Ascii8, Parity::None, StopBits::One);
    let clean = encode(&text.bytes().map(u32::from).collect::<Vec<_>>(), &p, &[]);
    let mut lost = Vec::new();
    for seed in 0..50 {
        let mut rng = Rng::new(seed);
        let mut bits: Vec<u8> = (0..97).map(|_| (rng.next_u64() & 1) as u8).collect();
        bits.extend(&clean);
        lost.push(lost_before_lock(&decode(&bits, &p).text, &text));
    }
    lost.sort_unstable();
    assert!(lost[49] <= 20, "characters lost {lost:?}");
}

/// A start bit at bit 0 of the stream (a selection that begins on the start bit, no idle
/// before): the first character is decoded.
#[test]
#[ignore = "bug: a start bit at bit 0 is never framed (the framer needs a mark before the \
            edge): a stream that begins on its start bit loses its first character (8N1 \"Hi\" \
            decodes as \"*\")"]
fn d33t_start_bit_at_stream_start() {
    let p = ascii(AsyncCode::Ascii8, Parity::None, StopBits::One);
    let bits = encode(&[0x48, 0x69], &p, &[]);
    // encode puts 4 idle bits first.
    let d = decode(&bits[4..], &p);
    assert_eq!(d.text, "Hi");
    assert_eq!(d.chars[0].start, 0);
}

/// Length of the common prefix and suffix (in characters) of `got` and `want`.
fn affected(got: &str, want: &str) -> (usize, usize) {
    let g: Vec<char> = got.chars().collect();
    let w: Vec<char> = want.chars().collect();
    let pre = g.iter().zip(&w).take_while(|(a, b)| a == b).count();
    let suf = g
        .iter()
        .rev()
        .zip(w.iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    (pre, suf)
}

/// One flipped bit in every position of each of 40 characters of a back-to-back stream
/// (start, data, parity, stop):
/// * a data or parity bit flip with parity is exactly one parity error (`�` in place of the
///   character, the rest exact); without parity exactly one wrong character, no error;
/// * a stop bit flip is counted as a framing error;
/// * after a start or stop flip the text is right again: the characters between the common
///   prefix and suffix are 6 or fewer on average (8N2 7-bit text about 5), at most 30.
///
/// ITA-2 with unshift on space (a FIGS framed from a misaligned frame ends at the next
/// space); random bytes for 8N1 (7-bit text as 8N1: `d33t_single_bit_flips_8n1_text`).
#[test]
fn d33t_single_bit_flips_recover() {
    let text = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG ".repeat(2);
    let us = |stop| AsyncParams {
        unshift_on_space: true,
        ..ita2(stop)
    };
    let mut rng = Rng::new(5);
    let rand8: Vec<u32> = (0..88).map(|_| rng.below(256) as u32).collect();
    for p in [
        us(StopBits::One),
        us(StopBits::OneHalf),
        us(StopBits::Two),
        ascii(AsyncCode::Ascii7, Parity::Even, StopBits::One),
        ascii(AsyncCode::Ascii7, Parity::Odd, StopBits::Two),
        ascii(AsyncCode::Ascii8, Parity::None, StopBits::One),
        ascii(AsyncCode::Ascii8, Parity::None, StopBits::Two),
    ] {
        let rand = p.code == AsyncCode::Ascii8 && p.stop == StopBits::One;
        let vals: Vec<u32> = if p.code == AsyncCode::Ita2 {
            // No LTRS first: one code per letter / space, so frame i is character i.
            ita2_encode(&text)[1..].to_vec()
        } else if rand {
            rand8.clone()
        } else {
            text.bytes().map(u32::from).collect()
        };
        let bits = encode(&vals, &p, &[]);
        let d0 = decode(&bits, &p);
        assert_eq!(d0.errors(), 0);
        let want = d0.text.clone();
        let n = want.chars().count();
        let head = p.head_bits();
        let (mut sum, mut cnt, mut worst) = (0usize, 0usize, 0usize);
        for (ch, c) in d0.chars.iter().enumerate().take(40) {
            for k in 0..c.bits {
                let mut bad = bits.clone();
                bad[c.start + k] ^= 1;
                let d = decode(&bad, &p);
                check_structure(&d, &bad);
                let tag = format!("{} char {ch} bit {k}", p.label());
                let (pre, suf) = affected(&d.text, &want);
                let hit = n.saturating_sub(pre + suf);
                if k >= head {
                    assert!(d.framing_errors >= 1, "{tag}: stop flip not counted");
                }
                if k == 0 || k >= head {
                    sum += hit;
                    cnt += 1;
                    worst = worst.max(hit);
                } else if p.effective_parity() != Parity::None {
                    assert_eq!((d.parity_errors, d.framing_errors), (1, 0), "{tag}");
                    assert_eq!(d.chars[ch].error, Some(CharError::Parity), "{tag}");
                    assert_eq!(d.text.chars().nth(ch), Some(ERROR_CHAR), "{tag}");
                    assert_eq!(d.text.chars().count(), n, "{tag}");
                    assert!(hit <= 1, "{tag}: {:?}", d.text);
                } else {
                    // Data bit without parity: one wrong character (a NUL / shift / CR LF
                    // may change the text length by one).
                    assert_eq!(d.errors(), 0, "{tag}");
                    assert_eq!(d.chars.len(), d0.chars.len(), "{tag}");
                    assert!(pre + suf + 5 >= n, "{tag}: {:?}", d.text);
                }
            }
        }
        let mean = sum as f64 / cnt as f64;
        assert!(
            mean <= 6.0 && worst <= 30,
            "{}: start / stop flips affect {mean:.2} characters on average, {worst} at worst",
            p.label()
        );
    }
}

/// Known weakness: 7-bit text sent back to back as 8N1. One flipped start or stop bit puts
/// the framer on the false alignment (start bit = bit 7 of a letter) and the rest of the
/// text is lost.
#[test]
#[ignore = "bug: 8N1 back-to-back 7-bit text: one flipped start / stop bit misframes the rest \
            of the stream (start / stop flips: mean 68 / 157 of 176 characters lost, worst 176)"]
fn d33t_single_bit_flips_8n1_text() {
    let text = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG ".repeat(4);
    let p = ascii(AsyncCode::Ascii8, Parity::None, StopBits::One);
    let bits = encode(&text.bytes().map(u32::from).collect::<Vec<_>>(), &p, &[]);
    let d0 = decode(&bits, &p);
    let mut worst = 0;
    for c in d0.chars.iter().take(40) {
        for k in [0, c.bits - 1] {
            let mut bad = bits.clone();
            bad[c.start + k] ^= 1;
            let (pre, suf) = affected(&decode(&bad, &p).text, &text);
            worst = worst.max(text.len().saturating_sub(pre + suf));
        }
    }
    assert!(worst <= 30, "{worst} characters lost");
}

/// More than 1 M bits decode completely, in a time reasonable in a debug build; the
/// progress goes from 0 to 1 and never backwards.
#[test]
fn d33t_long_stream() {
    let text = "RYRYRYRY THE QUICK BROWN FOX 0123456789\n".repeat(3_000);
    let p = ita2(StopBits::OneHalf);
    let bits = encode(&ita2_encode(&text), &p, &[0, 0, 1]);
    assert!(bits.len() >= 1_000_000, "{}", bits.len());
    let seen = Mutex::new(Vec::new());
    let prog = |f: f32| {
        seen.lock().unwrap().push(f);
        ControlFlow::Continue(())
    };
    let t = std::time::Instant::now();
    let d = ad::decode_with(&bits, &p, &prog).expect("not cancelled");
    let dt = t.elapsed();
    assert_eq!(d.text, text);
    assert_eq!(d.errors(), 0);
    assert!(dt.as_secs_f64() < 30.0, "{dt:?}");
    let seen = seen.into_inner().unwrap();
    assert!(seen.len() >= 10, "{} reports", seen.len());
    assert!(seen.windows(2).all(|w| w[1] >= w[0]), "{seen:?}");
    assert!(seen.iter().all(|f| (0.0..=1.0).contains(f)));
    assert_eq!(*seen.last().unwrap(), 1.0);
    // The structure on a long stream.
    check_structure(&d, &bits);
}

/// Cancellation: decode_with and auto_detect stop (None) when the progress callback breaks,
/// at the first report or later.
#[test]
fn d33t_cancellation() {
    let text = "CQ CQ DE TEST 599\n".repeat(4_000);
    let p = ita2(StopBits::OneHalf);
    let bits = encode(&ita2_encode(&text), &p, &[]);
    assert!(bits.len() > 4 * (1 << 16));
    for after in [0usize, 2] {
        let n = AtomicUsize::new(0);
        let stop = |_: f32| {
            if n.fetch_add(1, Ordering::Relaxed) >= after {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        assert!(ad::decode_with(&bits, &p, &stop).is_none(), "after {after}");
        let n2 = AtomicUsize::new(0);
        let stop2 = |_: f32| {
            if n2.fetch_add(1, Ordering::Relaxed) >= after {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        assert!(
            ad::auto_detect(&bits, &p, &stop2).is_none(),
            "auto after {after}"
        );
    }
    // Auto's progress grows from 0 to 1.
    let seen = Mutex::new(Vec::new());
    let prog = |f: f32| {
        seen.lock().unwrap().push(f);
        ControlFlow::Continue(())
    };
    let r = ad::auto_detect(&bits, &p, &prog).unwrap();
    assert_eq!(r.best().unwrap().params.label(), "ITA-2 5N1.5");
    let seen = seen.into_inner().unwrap();
    assert!(seen.windows(2).all(|w| w[1] >= w[0] - 1e-6), "{seen:?}");
    assert_eq!(*seen.last().unwrap(), 1.0);
}

// ---------------------------------------------------------------------------------------
// Text ↔ bits

/// char_at_bit / char_at_text agree with the frames on a stream with errors, shifts,
/// multi-character markers and collapsed line breaks.
#[test]
fn d33t_text_bits_linking_consistency() {
    let mut rng = Rng::new(7);
    let p = ita2(StopBits::OneHalf);
    let mut codes = ita2_encode("CQ DE TEST 599\n\nRYRY 12/34");
    codes.extend([27, 11, 9, 13, 31, 8, 8, 2, 2, 3]);
    let clean = encode(&codes, &p, &[0, 2, 0]);
    let a7 = ascii(AsyncCode::Ascii7, Parity::Even, StopBits::One);
    let vals: Vec<u32> = b"Hi\x07\x01\tthere\r\n\r\n!"
        .iter()
        .map(|&b| u32::from(b))
        .collect();
    let a7bits = encode(&vals, &a7, &[1]);
    for (p, bits) in [
        (p, clean.clone()),
        (p, add_errors(&clean, 0.02, &mut rng)),
        (a7, a7bits.clone()),
        (a7, add_errors(&a7bits, 0.02, &mut rng)),
    ] {
        let d = decode(&bits, &p);
        check_structure(&d, &bits);
        let text: Vec<char> = d.text.chars().collect();
        for (i, c) in d.chars.iter().enumerate() {
            // Text → frame.
            for ci in c.text_start..c.text_start + c.text_len {
                assert_eq!(d.char_at_text(ci), Some(i), "text {ci}");
            }
            // Its text: the error character, a marker, or the decoded glyph.
            let t: String = text[c.text_start..c.text_start + c.text_len]
                .iter()
                .collect();
            if c.error.is_some() {
                assert_eq!(t, ERROR_CHAR.to_string());
            }
            if t == "<BEL>" {
                assert_eq!(c.text_len, 5);
            }
            // Bits → frame: the bits up to the next frame's start.
            let end = d
                .chars
                .get(i + 1)
                .map_or(c.start + c.bits, |n| n.start.min(c.start + c.bits));
            for k in c.start..end {
                assert_eq!(d.char_at_bit(k), Some(i), "bit {k}");
            }
        }
        // Bits outside every frame: none.
        for k in 0..bits.len() {
            let inside = d
                .chars
                .iter()
                .any(|c| (c.start..c.start + c.bits).contains(&k));
            assert_eq!(d.char_at_bit(k).is_some(), inside, "bit {k}");
        }
        // Past the text: the last frame with text.
        let last = d.chars.iter().rposition(|c| c.text_len > 0);
        assert_eq!(d.char_at_text(text.len()), last);
        assert_eq!(d.char_at_text(text.len() + 100), last);
    }
    // A text position between frames (collapsed break, shift): the last frame with text
    // before it. "A", FIGS, "1": position 1 is the '1'.
    let d = decode(&encode(&[3, 27, 23], &p, &[]), &p);
    assert_eq!(d.text, "A1");
    assert_eq!(d.char_at_text(0), Some(0));
    assert_eq!(d.char_at_text(1), Some(2));
    // A U+FFFD and `·` are single characters of the text (indices in characters).
    let mut bits = encode(&[3, 27, 13, 31, 3, 3], &p, &[]);
    let s4 = decode(&bits, &p).chars[4].start;
    bits[s4 + 6] ^= 1; // first stop sample of the 5th frame
    let d = decode(&bits, &p);
    assert!(
        d.text.starts_with(&format!("A{BLANK_CHAR}{ERROR_CHAR}")),
        "{:?}",
        d.text
    );
    assert_eq!(d.char_at_text(2), Some(4));
    assert_eq!(d.chars[4].text_start, 2);
}

// ---------------------------------------------------------------------------------------
// Auto

/// The reviewer's Auto sweep (reduced: seed 1, 0 / 0.5 / 1 / 2 % bit errors): code, stop
/// bits, parity and polarity are found; 2-stop streams stay 2-stop with noise.
#[test]
fn d33t_auto_reduced_sweep() {
    let mut fails = Vec::new();
    for case in Case::AUTO {
        for ber in [0.0, 0.005, 0.01, 0.02] {
            let mut rng = Rng::new(1);
            let (_, clean) = case.stream(&mut rng);
            let bits = add_errors(&clean, ber, &mut rng);
            let got = auto_label(&bits);
            if got.as_deref() != Some(case.want()) {
                fails.push(format!("{case:?} {ber}: {got:?} (want {})", case.want()));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// Auto on clean streams of the setups it may report: parity (even / odd for 7 and 8 data
/// bits), mark then one stop bit = two stop bits, 7-bit text sent as 8N1 = 7S1, inverted
/// streams, and the decoded text with the setup found is the text sent.
#[test]
fn d33t_auto_clean_setups() {
    let text = "The quick brown fox jumps over the lazy dog. 0123456789\r\n".repeat(8);
    let vals: Vec<u32> = text.bytes().map(u32::from).collect();
    let mut rng = Rng::new(3);
    let rand8: Vec<u32> = (0..600).map(|_| rng.below(256) as u32).collect();
    let rand7: Vec<u32> = (0..600).map(|_| rng.below(128) as u32).collect();
    let cases: Vec<(AsyncParams, &Vec<u32>, &str)> = vec![
        (
            ascii(AsyncCode::Ascii7, Parity::Even, StopBits::One),
            &vals,
            "ASCII 7E1",
        ),
        (
            ascii(AsyncCode::Ascii7, Parity::Odd, StopBits::One),
            &vals,
            "ASCII 7O1",
        ),
        (
            ascii(AsyncCode::Ascii7, Parity::Odd, StopBits::Two),
            &rand7,
            "ASCII 7O2",
        ),
        (
            ascii(AsyncCode::Ascii7, Parity::Even, StopBits::One),
            &rand7,
            "ASCII 7E1",
        ),
        (
            ascii(AsyncCode::Ascii7, Parity::Mark, StopBits::One),
            &rand7,
            "ASCII 7N2",
        ),
        (
            ascii(AsyncCode::Ascii7, Parity::Space, StopBits::One),
            &rand7,
            "ASCII 7S1",
        ),
        (
            ascii(AsyncCode::Ascii7, Parity::None, StopBits::One),
            &rand7,
            "ASCII 7N1",
        ),
        (
            ascii(AsyncCode::Ascii8, Parity::Even, StopBits::One),
            &rand8,
            "ASCII 8E1",
        ),
        (
            ascii(AsyncCode::Ascii8, Parity::Odd, StopBits::One),
            &rand8,
            "ASCII 8O1",
        ),
        (
            ascii(AsyncCode::Ascii8, Parity::Mark, StopBits::One),
            &rand8,
            "ASCII 8N2",
        ),
        (
            ascii(AsyncCode::Ascii8, Parity::None, StopBits::One),
            &vals,
            "ASCII 7S1",
        ),
        (
            AsyncParams {
                invert: true,
                ..ascii(AsyncCode::Ascii8, Parity::None, StopBits::One)
            },
            &rand8,
            "ASCII 8N1 inverted",
        ),
        (
            AsyncParams {
                invert: true,
                ..ascii(AsyncCode::Ascii7, Parity::Even, StopBits::One)
            },
            &vals,
            "ASCII 7E1 inverted",
        ),
    ];
    let mut fails = Vec::new();
    for (p, v, want) in cases {
        let bits = encode(v, &p, &[]);
        let r = ad::auto_detect(&bits, &AsyncParams::default(), &go).unwrap();
        let best = r.best().unwrap();
        if best.params.label() != want {
            fails.push(format!(
                "{} sent: {} found, {:?}",
                p.label(),
                best.params.label(),
                &r.candidates[..3.min(r.candidates.len())]
            ));
            continue;
        }
        assert_eq!(best.errors, 0, "{want}");
        // Decoding with the setup found gives the text sent (8N1 text as 7S1: same text).
        let d = decode(&bits, &best.params);
        let sent = decode(&bits, &p);
        assert_eq!(d.text, sent.text, "{want}");
        assert_eq!(d.errors(), 0, "{want}");
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// Auto keeps MSB first, the figures table and unshift on space of the base setup, and
/// ignores its code / stop / parity / polarity.
#[test]
fn d33t_auto_keeps_order_and_ita2_options() {
    let base = AsyncParams {
        code: AsyncCode::Ascii8,
        stop: StopBits::Two,
        parity: Parity::Odd,
        invert: true,
        msb_first: true,
        figures: Figures::UsTty,
        unshift_on_space: true,
    };
    let sent = AsyncParams {
        msb_first: true,
        figures: Figures::UsTty,
        unshift_on_space: true,
        ..ita2(StopBits::OneHalf)
    };
    let text = "RYRY CQ 123 $!& DE TEST\n".repeat(20);
    // Build the US-TTY codes by hand from ita2_encode (no US-only figures there): use text
    // without them.
    let text = text.replace(['$', '!', '&'], "");
    let bits = encode(&ita2_encode(&text), &sent, &[]);
    let r = ad::auto_detect(&bits, &base, &go).unwrap();
    let b = r.best().unwrap().params;
    assert_eq!(b, sent, "{:?}", r.candidates);
    assert_eq!(b.label(), "ITA-2 5N1.5 MSB first");
    // The candidates are unique.
    let mut seen = std::collections::HashSet::new();
    assert!(r.candidates.iter().all(|c| seen.insert(c.params)));
}

/// Auto on a handful of characters and on short noisy streams: no panic, a result with
/// sane statistics.
#[test]
fn d33t_auto_short_streams() {
    let p = ita2(StopBits::OneHalf);
    for n in 1..6 {
        let codes: Vec<u32> = ita2_encode("RYRYR")[..n].to_vec();
        let bits = encode(&codes, &p, &[]);
        let r = ad::auto_detect(&bits, &AsyncParams::default(), &go).unwrap();
        assert!(!r.candidates.is_empty(), "{n}");
        for c in &r.candidates {
            assert!(c.frames > 0 && c.errors <= c.frames && c.framing_errors <= c.errors);
            assert!((0.0..=100.0).contains(&c.error_rate));
            assert!((0.0..=100.0).contains(&c.framing_rate()));
        }
    }
    let mut rng = Rng::new(9);
    for len in [3usize, 10, 37, 200] {
        let bits: Vec<u8> = (0..len).map(|_| (rng.next_u64() & 1) as u8).collect();
        let _ = ad::auto_detect(&bits, &AsyncParams::default(), &go).unwrap();
    }
}

/// Known limit (documented): 7-bit text sent as 8N1 with noise may read as "8N1 inverted".
/// Recorded, not asserted.
#[test]
#[ignore = "known limit (D-33 docs): noisy 7-bit text sent as 8N1 may be detected inverted"]
fn d33t_auto_7bit_text_as_8n1_noisy() {
    let text = "Hello there, this is plain text in 8N1. ".repeat(20);
    let vals: Vec<u32> = text.bytes().map(u32::from).collect();
    let p = ascii(AsyncCode::Ascii8, Parity::None, StopBits::One);
    for ber in [0.005, 0.01, 0.02] {
        let mut rng = Rng::new(1);
        let bits = add_errors(&encode(&vals, &p, &[]), ber, &mut rng);
        let got = auto_label(&bits).unwrap();
        assert!(!got.contains("inverted"), "{ber}: {got}");
    }
}
