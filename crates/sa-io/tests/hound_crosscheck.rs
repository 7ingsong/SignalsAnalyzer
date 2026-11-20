//! F-1 / E-1: cross-check `sa-io` against the independent `hound` WAV implementation.
//!
//! * files written by hound (8/16/24/32-bit int, 32-bit float, mono and stereo, including the
//!   `WAVE_FORMAT_EXTENSIBLE` headers hound emits for > 16 bits) must decode via `sa-io` to
//!   exactly `int / 2^(bits-1)` (U8: `(u - 128) / 128`), floats bit-exact;
//! * files written by `sa-io` (PCM16 / f32, mono real and stereo I/Q) must be read back by hound
//!   with the expected header and values.

use std::io::Cursor;

use sa_core::{Complex32, Samples};
use sa_io::{ChannelSelection, SampleType, WavFile, WavSampleFormat, write_wav};

/// Deterministic xorshift values covering the full integer range plus the extremes.
fn int_values(bits: u16, n: usize) -> Vec<i32> {
    let min = -(1i64 << (bits - 1));
    let max = (1i64 << (bits - 1)) - 1;
    let mut v = vec![min as i32, max as i32, 0, -1, 1];
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    while v.len() < n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let span = (max - min + 1) as u64;
        v.push((min + (s % span) as i64) as i32);
    }
    v
}

fn hound_int_file(bits: u16, channels: u16, values: &[i32]) -> Vec<u8> {
    let spec = hound::WavSpec {
        channels,
        sample_rate: 44_100,
        bits_per_sample: bits,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cur = Cursor::new(Vec::new());
    {
        let mut w = hound::WavWriter::new(&mut cur, spec).unwrap();
        for &x in values {
            match bits {
                8 => w.write_sample(x as i8).unwrap(),
                16 => w.write_sample(x as i16).unwrap(),
                _ => w.write_sample(x).unwrap(),
            }
        }
        w.finalize().unwrap();
    }
    cur.into_inner()
}

fn expected_norm(bits: u16, x: i32) -> f32 {
    // Same arithmetic class as sa-io: exact for <= 24 bits, f64 division for 32 bits.
    (f64::from(x) / f64::from(1u32 << (bits - 1))) as f32
}

#[test]
fn hound_written_int_decodes_identically() {
    for bits in [8u16, 16, 24, 32] {
        for channels in [1u16, 2, 4] {
            let n = 1001 * channels as usize; // odd byte count for mono 8-bit/24-bit → pad byte
            let values = int_values(bits, n);
            let bytes = hound_int_file(bits, channels, &values);
            let w = WavFile::from_bytes(bytes)
                .unwrap_or_else(|e| panic!("{bits}-bit {channels}ch: {e}"));
            let f = w.format();
            assert_eq!(f.channels, channels);
            assert_eq!(f.sample_rate, 44_100);
            assert_eq!(f.bits_per_sample, bits);
            assert_eq!(f.frames as usize, n / channels as usize);
            let want_type = match bits {
                8 => SampleType::U8,
                16 => SampleType::I16,
                24 => SampleType::I24,
                _ => SampleType::I32,
            };
            assert_eq!(f.sample_type, Some(want_type), "{bits}-bit {channels}ch");
            // hound writes WAVE_FORMAT_EXTENSIBLE for > 16 bits or > 2 channels.
            assert_eq!(
                f.extensible,
                bits > 16 || channels > 2,
                "{bits}-bit {channels}ch"
            );
            for c in 0..channels {
                let got = w.read(ChannelSelection::Single(c)).unwrap();
                let got = got.as_real().unwrap();
                for (k, &g) in got.iter().enumerate() {
                    let x = values[k * channels as usize + c as usize];
                    let e = expected_norm(bits, x);
                    assert_eq!(g, e, "{bits}-bit {channels}ch ch{c} frame {k}: int {x}");
                }
            }
            if channels == 2 {
                let iq = w.read(ChannelSelection::IQ).unwrap();
                let iq = iq.as_complex().unwrap();
                for (k, z) in iq.iter().enumerate() {
                    assert_eq!(z.re, expected_norm(bits, values[2 * k]));
                    assert_eq!(z.im, expected_norm(bits, values[2 * k + 1]));
                }
            }
        }
    }
}

#[test]
fn hound_written_float32_decodes_bit_exact() {
    for channels in [1u16, 2] {
        let spec = hound::WavSpec {
            channels,
            sample_rate: 2_400_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let values: Vec<f32> = (0..2000)
            .map(|i| ((i as f32) * 0.0137).sin() * 1.5 - 0.1)
            .chain([f32::MIN_POSITIVE, -0.0, 1.0, -1.0, 3.0e-39])
            .take(2000)
            .collect();
        let mut cur = Cursor::new(Vec::new());
        {
            let mut w = hound::WavWriter::new(&mut cur, spec).unwrap();
            for &v in &values {
                w.write_sample(v).unwrap();
            }
            w.finalize().unwrap();
        }
        let w = WavFile::from_bytes(cur.into_inner()).unwrap();
        assert_eq!(w.format().sample_type, Some(SampleType::F32));
        assert!(w.format().extensible, "hound writes float as extensible");
        assert_eq!(w.format().format_tag, 3);
        assert_eq!(w.format().sample_rate, 2_400_000);
        for c in 0..channels {
            let got = w.read(ChannelSelection::Single(c)).unwrap();
            for (k, &g) in got.as_real().unwrap().iter().enumerate() {
                let e = values[k * channels as usize + c as usize];
                assert_eq!(g.to_bits(), e.to_bits(), "ch{c} frame {k}");
            }
        }
    }
}

fn ramp_real(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f64 * 0.01).sin() * 0.999) as f32)
        .collect()
}

#[test]
fn sa_io_written_files_read_back_by_hound() {
    let real = ramp_real(1234);
    let cplx: Vec<Complex32> = (0..777)
        .map(|i| {
            let p = i as f32 * 0.05;
            Complex32::new(p.cos() * 0.7, p.sin() * 0.7)
        })
        .collect();
    let cases: Vec<(Samples, u16)> = vec![(real.clone().into(), 1), (cplx.clone().into(), 2)];
    for (s, channels) in cases {
        for fmt in [WavSampleFormat::Pcm16, WavSampleFormat::Float32] {
            let mut buf = Vec::new();
            write_wav(&mut buf, &s, 48_000.0, fmt).unwrap();
            let mut r = hound::WavReader::new(Cursor::new(buf)).unwrap();
            let spec = r.spec();
            assert_eq!(spec.channels, channels);
            assert_eq!(spec.sample_rate, 48_000);
            let flat: Vec<f32> = match &s {
                Samples::Real(v) => v.to_vec(),
                Samples::Complex(v) => v.iter().flat_map(|c| [c.re, c.im]).collect(),
            };
            assert_eq!(r.len() as usize, flat.len());
            match fmt {
                WavSampleFormat::Pcm16 => {
                    assert_eq!(spec.bits_per_sample, 16);
                    assert_eq!(spec.sample_format, hound::SampleFormat::Int);
                    let got: Vec<i16> = r.samples::<i16>().map(|x| x.unwrap()).collect();
                    for (k, (&g, &e)) in got.iter().zip(&flat).enumerate() {
                        let want = (f64::from(e) * 32768.0).round().clamp(-32768.0, 32767.0);
                        assert_eq!(f64::from(g), want, "sample {k}");
                    }
                }
                WavSampleFormat::Float32 => {
                    assert_eq!(spec.bits_per_sample, 32);
                    assert_eq!(spec.sample_format, hound::SampleFormat::Float);
                    let got: Vec<f32> = r.samples::<f32>().map(|x| x.unwrap()).collect();
                    assert_eq!(got, flat);
                }
            }
        }
    }
}

#[test]
fn sa_io_pcm16_clips_out_of_range_like_hound_expects() {
    // Values outside [-1, 1) must saturate (no wrap-around).
    let s: Samples = vec![2.0f32, -2.0, 1.0, -1.0, f32::NAN, f32::INFINITY].into();
    let mut buf = Vec::new();
    write_wav(&mut buf, &s, 8000.0, WavSampleFormat::Pcm16).unwrap();
    let mut r = hound::WavReader::new(Cursor::new(buf)).unwrap();
    let got: Vec<i16> = r.samples::<i16>().map(|x| x.unwrap()).collect();
    assert_eq!(got, vec![32767, -32768, 32767, -32768, 0, 32767]);
}
