//! Property tests for sa-io (F-1, F-3, E-1):
//! * RAW encode (`write_raw`) → decode (`decode_raw`) round-trip for every sample type, both
//!   endians, real and I/Q, within the quantization step of the type;
//! * WAV write → read round-trip for PCM16/f32, real and complex;
//! * the WAV parser never panics (and decoding never panics) on arbitrary bytes, either raw or
//!   prefixed by a valid RIFF/WAVE + fmt header.

use proptest::prelude::*;
use sa_core::{Complex32, Samples};
use sa_io::wav::parse_wav;
use sa_io::{
    ChannelSelection, Endianness, RawFormat, SampleType, WavFile, WavSampleFormat, decode_raw,
    write_raw, write_wav,
};

fn sample_type() -> impl Strategy<Value = SampleType> {
    prop::sample::select(SampleType::ALL.to_vec())
}

fn endian() -> impl Strategy<Value = Endianness> {
    prop_oneof![Just(Endianness::Little), Just(Endianness::Big)]
}

/// Max round-trip error for a value in `[-1, 1)`: half an LSB (rounding), floats: f32 exact.
fn tolerance(t: SampleType) -> f32 {
    match t {
        SampleType::U8 | SampleType::I8 => 0.5 / 128.0,
        SampleType::I16 | SampleType::U16 => 0.5 / 32768.0,
        SampleType::I24 => 0.5 / 8_388_608.0,
        // i32 → f32 conversion loses precision below ~6e-8 relative; half-LSB of 2^-31 is
        // swamped by f32 rounding of the decoded value.
        SampleType::I32 | SampleType::U32 => 1.0e-7,
        SampleType::F32 | SampleType::F64 => 0.0,
    }
}

/// Largest representable positive value of the type (integers saturate at `1 - LSB`).
fn max_rep(t: SampleType) -> f32 {
    match t {
        SampleType::U8 | SampleType::I8 => 127.0 / 128.0,
        SampleType::I16 | SampleType::U16 => 32767.0 / 32768.0,
        SampleType::I24 => 8_388_607.0 / 8_388_608.0,
        SampleType::I32 | SampleType::U32 | SampleType::F32 | SampleType::F64 => 1.0,
    }
}

fn values() -> impl Strategy<Value = Vec<f32>> {
    prop::collection::vec(-1.0f32..1.0, 0..200)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn raw_round_trip_real(t in sample_type(), e in endian(), v in values()) {
        let s: Samples = v.clone().into();
        let mut buf = Vec::new();
        write_raw(&mut buf, &s, t, e).unwrap();
        prop_assert_eq!(buf.len(), v.len() * t.bytes());
        let fmt = RawFormat { sample_type: t, endianness: e, interleaved_iq: false, sample_rate: 1.0, ..RawFormat::default() };
        let back = decode_raw(&buf, &fmt).unwrap();
        let back = back.as_real().unwrap();
        prop_assert_eq!(back.len(), v.len());
        let tol = tolerance(t);
        for (a, b) in v.iter().zip(back) {
            let a = &a.min(max_rep(t));
            prop_assert!((a - b).abs() <= tol, "{} {:?}: {} -> {} (tol {})", t, e, a, b, tol);
        }
    }

    #[test]
    fn raw_round_trip_iq(t in sample_type(), e in endian(), v in values()) {
        let c: Vec<Complex32> = v.as_chunks::<2>().0.iter().map(|p| Complex32::new(p[0], p[1])).collect();
        let s: Samples = c.clone().into();
        let mut buf = Vec::new();
        write_raw(&mut buf, &s, t, e).unwrap();
        let fmt = RawFormat { sample_type: t, endianness: e, interleaved_iq: true, sample_rate: 1.0, ..RawFormat::default() };
        let back = decode_raw(&buf, &fmt).unwrap();
        let back = back.as_complex().unwrap();
        prop_assert_eq!(back.len(), c.len());
        let tol = tolerance(t);
        let m = max_rep(t);
        for (a, b) in c.iter().zip(back) {
            prop_assert!((a.re.min(m) - b.re).abs() <= tol && (a.im.min(m) - b.im).abs() <= tol);
        }
    }

    #[test]
    fn integer_codes_round_trip_exactly(t in sample_type(), e in endian(), raw in prop::collection::vec(any::<u8>(), 0..64)) {
        // decode → encode must reproduce the original bytes exactly for every integer code
        // (and every non-NaN float).
        let fmt = RawFormat { sample_type: t, endianness: e, interleaved_iq: false, sample_rate: 1.0, ..RawFormat::default() };
        let n = raw.len() / t.bytes() * t.bytes();
        let raw = &raw[..n];
        let dec = decode_raw(raw, &fmt).unwrap();
        if t.is_float() && dec.as_real().unwrap().iter().any(|x| x.is_nan()) {
            return Ok(());
        }
        if t == SampleType::F64 {
            return Ok(()); // f64 → f32 narrowing is lossy by design.
        }
        let mut buf = Vec::new();
        write_raw(&mut buf, &dec, t, e).unwrap();
        if t == SampleType::I32 || t == SampleType::U32 {
            // f32 has 24 bits of mantissa: only check within 2^8 codes.
            let unsigned = t == SampleType::U32;
            for (a, b) in raw.as_chunks::<4>().0.iter().zip(buf.as_chunks::<4>().0) {
                let f = |x: &[u8]| {
                    let b4 = [x[0], x[1], x[2], x[3]];
                    match (unsigned, e == Endianness::Little) {
                        (false, true) => i64::from(i32::from_le_bytes(b4)),
                        (false, false) => i64::from(i32::from_be_bytes(b4)),
                        (true, true) => i64::from(u32::from_le_bytes(b4)),
                        (true, false) => i64::from(u32::from_be_bytes(b4)),
                    }
                };
                prop_assert!((f(a) - f(b)).abs() <= 128, "{} vs {}", f(a), f(b));
            }
        } else {
            prop_assert_eq!(&buf[..], raw);
        }
    }

    #[test]
    fn wav_round_trip(v in values(), complex in any::<bool>(), f32fmt in any::<bool>(), sr in 1u32..200_000_000) {
        let s: Samples = if complex {
            v.as_chunks::<2>().0.iter().map(|p| Complex32::new(p[0], p[1])).collect::<Vec<_>>().into()
        } else {
            v.clone().into()
        };
        let fmt = if f32fmt { WavSampleFormat::Float32 } else { WavSampleFormat::Pcm16 };
        let mut buf = Vec::new();
        write_wav(&mut buf, &s, f64::from(sr), fmt).unwrap();
        let w = WavFile::from_bytes(buf).unwrap();
        prop_assert_eq!(w.format().sample_rate, sr);
        prop_assert_eq!(w.format().frames as usize, s.len());
        let sel = if complex { ChannelSelection::IQ } else { ChannelSelection::LEFT };
        let back = w.read(sel).unwrap();
        if f32fmt {
            prop_assert_eq!(back, s);
        } else {
            let tol = 0.5 / 32768.0;
            let m = max_rep(SampleType::I16);
            match (&s, &back) {
                (Samples::Real(a), Samples::Real(b)) => {
                    for (x, y) in a.iter().zip(b.iter()) { prop_assert!((x.min(m) - y).abs() <= tol); }
                }
                (Samples::Complex(a), Samples::Complex(b)) => {
                    for (x, y) in a.iter().zip(b.iter()) {
                        prop_assert!((x.re.min(m) - y.re).abs() <= tol && (x.im.min(m) - y.im).abs() <= tol);
                    }
                }
                _ => prop_assert!(false, "kind changed"),
            }
        }
    }
}

fn header_with_fmt(tag: u16, channels: u16, sr: u32, block_align: u16, bits: u16) -> Vec<u8> {
    let mut b = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0".to_vec();
    b.extend_from_slice(&tag.to_le_bytes());
    b.extend_from_slice(&channels.to_le_bytes());
    b.extend_from_slice(&sr.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&block_align.to_le_bytes());
    b.extend_from_slice(&bits.to_le_bytes());
    b
}

fn exercise(bytes: Vec<u8>) {
    let _ = parse_wav(&bytes);
    let file_len = bytes.len();
    if let Ok(w) = WavFile::from_bytes(bytes) {
        let f = w.format().clone();
        assert!(
            f.data_offset + f.data_len <= file_len,
            "data range outside the file"
        );
        assert!(f.frames * u64::from(f.block_align) <= f.data_len as u64);
        for sel in [
            ChannelSelection::LEFT,
            ChannelSelection::RIGHT,
            ChannelSelection::IQ,
            ChannelSelection::Single(f.channels.saturating_sub(1)),
        ] {
            if let Ok(s) = w.read(sel) {
                assert_eq!(s.len() as u64, f.frames);
            }
            let _ = w.read_range(sel, f.frames / 2, 3);
        }
        let _ = w.read_signal(ChannelSelection::LEFT);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    #[test]
    fn parser_never_panics_on_random_bytes(bytes in prop::collection::vec(any::<u8>(), 0..256)) {
        exercise(bytes);
    }

    #[test]
    fn parser_never_panics_after_riff_header(tail in prop::collection::vec(any::<u8>(), 0..512)) {
        let mut b = b"RIFF\xff\xff\xff\xffWAVE".to_vec();
        b.extend_from_slice(&tail);
        exercise(b);
    }

    #[test]
    fn parser_never_panics_after_valid_fmt(
        tag in prop_oneof![Just(1u16), Just(3), Just(0xFFFE), Just(6), Just(0x55), any::<u16>()],
        channels in 0u16..9,
        sr in any::<u32>(),
        block_align in prop_oneof![0u16..33, any::<u16>()],
        bits in prop_oneof![Just(8u16), Just(16), Just(24), Just(32), Just(64), any::<u16>()],
        tail in prop::collection::vec(any::<u8>(), 0..512),
        with_data in any::<bool>(),
        data_size in prop_oneof![0u32..600, any::<u32>()],
    ) {
        let mut b = header_with_fmt(tag, channels, sr, block_align, bits);
        if with_data {
            b.extend_from_slice(b"data");
            b.extend_from_slice(&data_size.to_le_bytes());
        }
        b.extend_from_slice(&tail);
        exercise(b);
    }
}

#[test]
fn parser_never_panics_on_valid_header_with_extensible_garbage() {
    // Extensible fmt of random length 16..64 with random contents after the base 16 bytes.
    let mut state = 0xDEAD_BEEFu32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for _ in 0..20_000 {
        let fmt_len = 16 + (next() % 48) as usize;
        let mut fmt = vec![0u8; fmt_len];
        fmt[0..2].copy_from_slice(&0xFFFEu16.to_le_bytes());
        for b in fmt[2..].iter_mut() {
            *b = next() as u8;
        }
        // keep channels/block_align small and consistent half of the time
        if next() % 2 == 0 {
            fmt[2..4].copy_from_slice(&1u16.to_le_bytes());
            fmt[12..14].copy_from_slice(&2u16.to_le_bytes());
            fmt[14..16].copy_from_slice(&16u16.to_le_bytes());
        }
        let mut b = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        b.extend_from_slice(&(fmt_len as u32).to_le_bytes());
        b.extend_from_slice(&fmt);
        if fmt_len % 2 == 1 {
            b.push(0);
        }
        b.extend_from_slice(b"data");
        let dl = next() % 64;
        b.extend_from_slice(&dl.to_le_bytes());
        for _ in 0..(next() % 64) {
            b.push(next() as u8);
        }
        exercise(b);
    }
}
