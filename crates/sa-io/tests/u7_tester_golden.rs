//! U-7 tester suite (golden + edge cases), independent of the developer's `u7_segments.rs`.
//!
//! Golden: every segment is checked against an **independent oracle** (the values computed
//! from the integer codes written into the file, not from a full read by the same code) and
//! against the slice of a full read: WAV 8u/16/24/32/f32/f64 with 1, 2 and 3 channels (each
//! channel, I/Q pairs, a reversed pair), headerless data of every sample type and byte order
//! (I/Q, several channels, an odd data start, with and without the pre-scaler so the
//! vectorised `ci16_le` / `cf32_le` paths are covered), SigMF pairs, a multi-channel complex
//! recording with headers between captures, and a `.sigmf` archive. Segments start at odd
//! frame indices and cross the 65 536-frame decode blocks.
//!
//! Edge cases: start 0, start at the last frame, a duration past the end (clamped), past the
//! end (empty), fractional sample rates (`saSR`), the 300 MB trigger just under / just over for
//! raw cu8 / cs16 / cf32, WAV mono i16, WAV stereo I/Q, WAV 3 channels and SigMF (sparse files,
//! Unix only, nothing big is written), and the default segment of each.

use std::ops::ControlFlow;
#[cfg(unix)]
use std::path::Path;
use std::path::PathBuf;

use proptest::prelude::*;
use sa_core::{Complex32, Samples};
use sa_io::sigmf::{self, Recording};
use sa_io::{
    ChannelSelection, DECODED_BUDGET_BYTES, Endianness, Extent, RawFile, RawFormat, SampleType,
    Segment, WavFile,
};
// Used only by the sparse-file tests, which need Unix sparse files.
#[cfg(unix)]
use sa_io::LARGE_FILE_BYTES;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u7-tester-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn go() -> impl FnMut(f32) -> ControlFlow<()> {
    |_| ControlFlow::Continue(())
}

/// xorshift64*.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next() % n }
    }
}

/// Bytes of one sample of type `t` / order `e` made from the random word `r`, and the value
/// the reader must give for it (computed here from the integer code, independently of the
/// reader's decoders).
fn encode(t: SampleType, e: Endianness, r: u64) -> (Vec<u8>, f32) {
    let be = e == Endianness::Big;
    let ord = |mut b: Vec<u8>| {
        if be {
            b.reverse();
        }
        b
    };
    match t {
        SampleType::U8 => {
            let v = r as u8;
            (vec![v], (f32::from(v) - 128.0) / 128.0)
        }
        SampleType::I8 => {
            let v = r as i8;
            (vec![v as u8], f32::from(v) / 128.0)
        }
        SampleType::I16 => {
            let v = r as i16;
            (ord(v.to_le_bytes().to_vec()), f32::from(v) / 32768.0)
        }
        SampleType::U16 => {
            let v = r as u16;
            (
                ord(v.to_le_bytes().to_vec()),
                (f32::from(v) - 32768.0) / 32768.0,
            )
        }
        SampleType::I24 => {
            let v = ((r as i32) << 8) >> 8;
            (ord(v.to_le_bytes()[..3].to_vec()), v as f32 / 8_388_608.0)
        }
        SampleType::I32 => {
            let v = r as i32;
            (
                ord(v.to_le_bytes().to_vec()),
                (f64::from(v) / 2_147_483_648.0) as f32,
            )
        }
        SampleType::U32 => {
            let v = r as u32;
            (
                ord(v.to_le_bytes().to_vec()),
                ((f64::from(v) - 2_147_483_648.0) / 2_147_483_648.0) as f32,
            )
        }
        SampleType::F32 => {
            let v = (r >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
            (ord(v.to_le_bytes().to_vec()), v)
        }
        SampleType::F64 => {
            let v = (r >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
            (ord(v.to_le_bytes().to_vec()), v as f32)
        }
    }
}

/// Interleaved data: `frames` frames of `values_per_frame` samples. Returns the bytes and the
/// expected value of every sample (frame-major).
fn make_data(
    t: SampleType,
    e: Endianness,
    frames: usize,
    values_per_frame: usize,
    seed: u64,
) -> (Vec<u8>, Vec<f32>) {
    let mut rng = Rng(seed | 1);
    let mut b = Vec::with_capacity(frames * values_per_frame * t.bytes());
    let mut v = Vec::with_capacity(frames * values_per_frame);
    for _ in 0..frames * values_per_frame {
        let (x, y) = encode(t, e, rng.next());
        b.extend(x);
        v.push(y);
    }
    (b, v)
}

/// A WAV file: `fmt ` (PCM tag 1 or IEEE float tag 3), an optional `saSR` exact rate, a
/// `LIST` chunk before `data` (odd length, padded) and the data.
fn wav_bytes(channels: u16, t: SampleType, sr: u32, exact: Option<f64>, data: &[u8]) -> Vec<u8> {
    let (tag, bits): (u16, u16) = match t {
        SampleType::U8 => (1, 8),
        SampleType::I16 => (1, 16),
        SampleType::I24 => (1, 24),
        SampleType::I32 => (1, 32),
        SampleType::F32 => (3, 32),
        SampleType::F64 => (3, 64),
        _ => panic!("not a WAV type"),
    };
    let ba = channels * bits / 8;
    let mut fmt = Vec::new();
    fmt.extend(tag.to_le_bytes());
    fmt.extend(channels.to_le_bytes());
    fmt.extend(sr.to_le_bytes());
    fmt.extend((sr * u32::from(ba)).to_le_bytes());
    fmt.extend(ba.to_le_bytes());
    fmt.extend(bits.to_le_bytes());
    let mut body = b"WAVE".to_vec();
    let mut chunk = |id: &[u8], b: &[u8]| {
        body.extend(id);
        body.extend((b.len() as u32).to_le_bytes());
        body.extend(b);
        if b.len() % 2 == 1 {
            body.push(0);
        }
    };
    chunk(b"fmt ", &fmt);
    if let Some(x) = exact {
        chunk(b"saSR", &x.to_le_bytes());
    }
    chunk(b"LIST", b"INFOjunk!");
    chunk(b"data", data);
    let mut out = b"RIFF".to_vec();
    out.extend((body.len() as u32).to_le_bytes());
    out.extend(body);
    out
}

fn slice(s: &Samples, a: usize, b: usize) -> Samples {
    match s {
        Samples::Real(v) => Samples::Real(v[a..b].to_vec().into()),
        Samples::Complex(v) => Samples::Complex(v[a..b].to_vec().into()),
    }
}

/// Expected samples of `sel` for frames `[a, b)` from the oracle (`per` values per frame).
fn oracle(v: &[f32], per: usize, sel: ChannelSelection, a: usize, b: usize, g: f32) -> Samples {
    match sel {
        ChannelSelection::Single(c) => Samples::Real(
            (a..b)
                .map(|f| v[f * per + usize::from(c)] * g)
                .collect::<Vec<_>>()
                .into(),
        ),
        ChannelSelection::Iq { i, q } => Samples::Complex(
            (a..b)
                .map(|f| {
                    Complex32::new(
                        v[f * per + usize::from(i)] * g,
                        v[f * per + usize::from(q)] * g,
                    )
                })
                .collect::<Vec<_>>()
                .into(),
        ),
    }
}

/// Segments to try in a recording of `n` frames: fixed edge cases (odd starts, block
/// boundaries, the last frame, past the end) and `random` random ones. With the frames
/// `[a, b)` each must give.
fn segments(n: u64, random: usize, seed: u64) -> Vec<(Segment, u64, u64)> {
    let mut v = vec![
        Segment::new(0, 1),
        Segment::new(0, n),
        Segment::new(1, 1),
        Segment::new(3, 7),
        Segment::new(65_535, 3),
        Segment::new(65_537, 65_537),
        Segment::new(n / 2 + 1, 131_073),
        Segment::new(n - 1, 1),
        Segment::new(n - 1, 1_000_000),
        Segment::new(12_345, u64::MAX),
        Segment::new(0, n + 99),
    ];
    let mut rng = Rng(seed | 1);
    for _ in 0..random {
        let s = rng.below(n) | 1; // odd starts
        let l = 1 + rng.below(n - s.min(n) + 10);
        v.push(Segment::new(s, l));
    }
    v.into_iter()
        .filter(|s| s.start < n)
        .map(|s| {
            let c = s.clamp(n);
            (s, c.start, c.end())
        })
        .collect()
}

#[test]
fn wav_layouts_against_an_independent_oracle() {
    let d = tmp("wav");
    let frames = 140_003usize;
    for t in [
        SampleType::U8,
        SampleType::I16,
        SampleType::I24,
        SampleType::I32,
        SampleType::F32,
        SampleType::F64,
    ] {
        for ch in [1u16, 2, 3] {
            let per = usize::from(ch);
            let (data, v) = make_data(t, Endianness::Little, frames, per, 77 + u64::from(ch));
            let p = d.join(format!("w_{t}_{ch}.wav"));
            std::fs::write(&p, wav_bytes(ch, t, 22_050, None, &data)).unwrap();
            let w = WavFile::open(&p).unwrap();
            assert_eq!(w.format().frames, frames as u64, "{t} {ch}");
            let mut sels = vec![
                ChannelSelection::Single(0),
                ChannelSelection::Single(ch - 1),
            ];
            if ch >= 2 {
                sels.push(ChannelSelection::IQ);
                sels.push(ChannelSelection::Iq { i: ch - 1, q: 0 });
            }
            for sel in sels {
                let full = w.read_signal(sel).unwrap().samples;
                assert_eq!(
                    full,
                    oracle(&v, per, sel, 0, frames, 1.0),
                    "{t} {ch} {sel:?} full"
                );
                for (seg, a, b) in segments(frames as u64, 4, 5 + u64::from(ch)) {
                    let got = w
                        .read_segment_with_progress(sel, Some(seg), &mut go())
                        .unwrap();
                    let (a, b) = (a as usize, b as usize);
                    assert_eq!(got.samples.len(), b - a, "{t} {ch} {sel:?} {seg:?}");
                    assert_eq!(got.info.len, b - a);
                    assert_eq!(got.info.sample_rate, 22_050.0);
                    assert_eq!(
                        got.samples,
                        oracle(&v, per, sel, a, b, 1.0),
                        "{t} {ch} {sel:?} {seg:?}"
                    );
                    assert_eq!(got.samples, slice(&full, a, b), "{t} {ch} {sel:?} {seg:?}");
                }
            }
        }
    }
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn raw_layouts_against_an_independent_oracle() {
    let d = tmp("raw");
    let frames = 140_001usize;
    for t in SampleType::ALL {
        for e in [Endianness::Little, Endianness::Big] {
            // (I/Q, channels, channel, data start, pre-scaler)
            for (iq, channels, channel, start, g) in [
                (true, 1u16, 0u16, 0u64, 1.0f32),
                (true, 1, 0, 13, 1.0),
                (false, 1, 0, 1, 1.0),
                (false, 3, 2, 5, 1.0),
                (true, 2, 1, 0, 0.25),
            ] {
                let per = usize::from(channels) * if iq { 2 } else { 1 };
                let (data, v) = make_data(t, e, frames, per, 31);
                let mut bytes = vec![0x5Au8; start as usize];
                bytes.extend(&data);
                // A trailing partial frame and junk after Data length.
                bytes.extend(std::iter::repeat_n(0xEEu8, t.bytes() * per - 1));
                let p = d.join("r.bin");
                std::fs::write(&p, &bytes).unwrap();
                let fmt = RawFormat {
                    sample_type: t,
                    endianness: e,
                    interleaved_iq: iq,
                    sample_rate: 2_400_000.5,
                    data_start: start,
                    data_len: None,
                    channels,
                    channel,
                    prescale: g,
                };
                let r = RawFile::open(&p, fmt).unwrap();
                let ext = r.extent();
                assert_eq!(ext.frames, frames as u64, "{fmt:?}");
                assert_eq!(ext.frame_bytes, (t.bytes() * per) as u64);
                assert_eq!(ext.decoded_frame_bytes, if iq { 8 } else { 4 });
                assert_eq!(ext.sample_rate, 2_400_000.5);
                let w = if iq { 2 } else { 1 };
                let base = usize::from(channel) * w;
                let sel = if iq {
                    ChannelSelection::Iq {
                        i: base as u16,
                        q: base as u16 + 1,
                    }
                } else {
                    ChannelSelection::Single(base as u16)
                };
                let full = r.read_signal().unwrap().samples;
                for (seg, a, b) in segments(frames as u64, 3, 9) {
                    let got = r.read_segment_with_progress(Some(seg), &mut go()).unwrap();
                    let (a, b) = (a as usize, b as usize);
                    assert_eq!(
                        got.samples,
                        oracle(&v, per, sel, a, b, g),
                        "{fmt:?} {seg:?}"
                    );
                    assert_eq!(got.samples, slice(&full, a, b), "{fmt:?} {seg:?}");
                    assert_eq!(got.info.sample_rate, 2_400_000.5);
                }
            }
        }
    }
    std::fs::remove_dir_all(&d).unwrap();
}

/// Bytes of a ustar header for a regular file (or `flag`) of `size` bytes.
fn tar_header(name: &str, size: u64, flag: u8) -> [u8; 512] {
    let mut h = [0u8; 512];
    h[..name.len()].copy_from_slice(name.as_bytes());
    h[100..108].copy_from_slice(b"0000644\0");
    h[108..116].copy_from_slice(b"0000000\0");
    h[116..124].copy_from_slice(b"0000000\0");
    h[124..136].copy_from_slice(format!("{size:011o}\0").as_bytes());
    h[136..148].copy_from_slice(b"00000000000\0");
    h[156] = flag;
    h[257..263].copy_from_slice(b"ustar\0");
    h[263..265].copy_from_slice(b"00");
    h[148..156].copy_from_slice(b"        ");
    let sum: u32 = h.iter().map(|&c| u32::from(c)).sum();
    h[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
    h
}

fn tar_add(out: &mut Vec<u8>, name: &str, data: &[u8], flag: u8) {
    out.extend_from_slice(&tar_header(name, data.len() as u64, flag));
    out.extend_from_slice(data);
    out.resize(out.len().div_ceil(512) * 512, 0);
}

/// SigMF with two complex big-endian i16 channels and four captures, three of them with
/// header bytes inside the data (the first one too), as a pair and inside a `.sigmf` archive:
/// every segment equals the oracle with the headers skipped.
#[test]
fn sigmf_multichannel_captures_with_headers_pair_and_archive() {
    let d = tmp("sigmf");
    let meta = r#"{"global": {"core:datatype": "ci16_be", "core:sample_rate": 250000.5,
                   "core:num_channels": 2, "core:version": "1.0.0"},
        "captures": [{"core:sample_start": 0, "core:header_bytes": 16},
                     {"core:sample_start": 70001, "core:header_bytes": 7},
                     {"core:sample_start": 70002},
                     {"core:sample_start": 140003, "core:header_bytes": 1}],
        "annotations": []}"#;
    let total = 150_011usize;
    let per = 4usize; // 2 channels × (I, Q)
    let fb = per * 2;
    let (data, v) = make_data(SampleType::I16, Endianness::Big, total, per, 4242);
    let mut b = vec![0xC3u8; 16];
    b.extend(&data[..70_001 * fb]);
    b.extend([0xC3u8; 7]);
    b.extend(&data[70_001 * fb..140_003 * fb]);
    b.extend([0xC3u8; 1]);
    b.extend(&data[140_003 * fb..]);
    let pair = d.join("caps.sigmf-meta");
    std::fs::write(&pair, meta).unwrap();
    std::fs::write(pair.with_extension(sigmf::DATA_EXT), &b).unwrap();
    let mut tar = Vec::new();
    tar_add(&mut tar, "set/", &[], b'5');
    tar_add(&mut tar, "set/caps.sigmf-meta", meta.as_bytes(), b'0');
    tar_add(&mut tar, "set/caps.sigmf-data", &b, b'0');
    let arch = d.join("set.sigmf");
    std::fs::write(&arch, &tar).unwrap();
    for p in [&pair, &pair.with_extension(sigmf::DATA_EXT), &arch] {
        let r = Recording::open(p, 0).unwrap();
        let e = r.extent();
        assert_eq!(e.frames, total as u64, "{}", p.display());
        assert_eq!(e.frame_bytes, fb as u64);
        assert_eq!(e.decoded_frame_bytes, 8);
        assert_eq!(e.sample_rate, 250_000.5);
        for c in 0..2u16 {
            let sel = ChannelSelection::Iq {
                i: 2 * c,
                q: 2 * c + 1,
            };
            let full = r.read_signal(c).unwrap().samples;
            assert_eq!(full, oracle(&v, per, sel, 0, total, 1.0));
            let mut cases = segments(total as u64, 3, 17);
            // Across every capture boundary, one frame each side.
            for x in [70_001u64, 70_002, 140_003] {
                cases.push((Segment::new(x - 1, 2), x - 1, x + 1));
                cases.push((Segment::new(x, 1), x, x + 1));
            }
            cases.push((Segment::new(69_999, 70_010), 69_999, 140_009));
            for (seg, a, bb) in cases {
                let got = r
                    .read_segment_with_progress(c, Some(seg), &mut go())
                    .unwrap();
                let (a, bb) = (a as usize, bb as usize);
                assert_eq!(
                    got.samples,
                    oracle(&v, per, sel, a, bb, 1.0),
                    "{} ch {c} {seg:?}",
                    p.display()
                );
                assert_eq!(got.info.len, bb - a);
                assert_eq!(got.info.sample_rate, 250_000.5);
            }
        }
    }
    std::fs::remove_dir_all(&d).unwrap();
}

/// Edge cases named in the task: start 0, start at the last frame, a duration longer than the
/// file (clamped), a start past the end (empty, not an error, for the reader; the app and CLI
/// refuse it), zero length.
#[test]
fn bounds() {
    let d = tmp("bounds");
    let frames = 1001usize;
    let (data, v) = make_data(SampleType::I16, Endianness::Little, frames, 2, 3);
    let p = d.join("b.wav");
    std::fs::write(&p, wav_bytes(2, SampleType::I16, 8000, None, &data)).unwrap();
    let w = WavFile::open(&p).unwrap();
    let sel = ChannelSelection::IQ;
    let rd = |s: Segment| {
        w.read_segment_with_progress(sel, Some(s), &mut go())
            .unwrap()
            .samples
    };
    let n = frames as u64;
    assert_eq!(rd(Segment::new(0, 10)), oracle(&v, 2, sel, 0, 10, 1.0));
    assert_eq!(
        rd(Segment::new(n - 1, 1)),
        oracle(&v, 2, sel, frames - 1, frames, 1.0)
    );
    assert_eq!(
        rd(Segment::new(n - 1, 50)),
        oracle(&v, 2, sel, frames - 1, frames, 1.0)
    );
    assert_eq!(
        rd(Segment::new(5, 10 * n)),
        oracle(&v, 2, sel, 5, frames, 1.0)
    );
    assert!(rd(Segment::new(n, 5)).is_empty());
    assert!(rd(Segment::new(n + 1000, 5)).is_empty());
    assert!(rd(Segment::new(7, 0)).is_empty());
    // Raw view of the same samples (data start = WAV data offset).
    let off = w.format().data_offset as u64;
    let fmt = RawFormat {
        sample_type: SampleType::I16,
        interleaved_iq: true,
        sample_rate: 8000.0,
        data_start: off,
        ..RawFormat::default()
    };
    let r = RawFile::open(&p, fmt).unwrap();
    let got = r
        .read_segment_with_progress(Some(Segment::new(n - 1, 1)), &mut go())
        .unwrap();
    assert_eq!(got.samples, oracle(&v, 2, sel, frames - 1, frames, 1.0));
    // `Segment` arithmetic.
    assert_eq!(Segment::new(n - 1, 50).clamp(n), Segment::new(n - 1, 1));
    assert_eq!(Segment::new(0, n).clamp(n), Segment::new(0, n));
    assert!(Segment::new(0, n + 1).is_whole(n));
    assert!(!Segment::new(0, n - 1).is_whole(n));
    std::fs::remove_dir_all(&d).unwrap();
}

/// Fractional sample rates: a WAV with an exact `saSR` rate and raw / SigMF with fractional
/// rates. Seconds round to the nearest frame at the exact rate, the extent and the signal
/// carry the exact rate, the label is the segment at that rate.
#[test]
fn fractional_sample_rates() {
    let d = tmp("frac");
    let sr = 44_100.7;
    let frames = 200_000usize;
    let (data, v) = make_data(SampleType::F32, Endianness::Little, frames, 1, 8);
    let p = d.join("f.wav");
    std::fs::write(&p, wav_bytes(1, SampleType::F32, 44_101, Some(sr), &data)).unwrap();
    let w = WavFile::open(&p).unwrap();
    let e = w.extent(ChannelSelection::LEFT);
    assert_eq!(e.sample_rate, sr);
    let seg = Segment::from_secs(1.0, 0.5, e.sample_rate);
    // 44 100.7 → 44 101; 22 050.35 → 22 050.
    assert_eq!(seg, Segment::new(44_101, 22_050));
    assert_eq!(seg.label(sr), "00:00:01.000 + 00:00:00.500");
    let got = w
        .read_segment_with_progress(ChannelSelection::LEFT, Some(seg), &mut go())
        .unwrap();
    assert_eq!(got.info.sample_rate, sr);
    assert_eq!(
        got.samples,
        oracle(&v, 1, ChannelSelection::LEFT, 44_101, 66_151, 1.0)
    );
    // Seconds ↔ frames round trip at an awkward rate: every whole-millisecond start maps
    // back within half a frame.
    for ms in [0u64, 1, 999, 1001, 3_999] {
        let s = Segment::from_secs(ms as f64 / 1000.0, 0.0, sr);
        let back = s.start_secs(sr);
        assert!(
            (back - ms as f64 / 1000.0).abs() <= 0.5 / sr + 1e-12,
            "{ms} ms → {s:?} → {back}"
        );
    }
    // Default segment at a fractional rate never exceeds the budget and is whole seconds.
    let ext = Extent {
        frames: 1 << 36,
        frame_bytes: 2,
        decoded_frame_bytes: 8,
        sample_rate: 2_048_000.25,
    };
    let def = ext.default_segment(DECODED_BUDGET_BYTES);
    assert!(def.len * 8 <= DECODED_BUDGET_BYTES);
    let secs = def.duration_secs(ext.sample_rate);
    assert!(
        (secs - secs.round()).abs() < 1.0 / ext.sample_rate,
        "{secs}"
    );
    assert_eq!(secs.round(), 36.0);
    std::fs::remove_dir_all(&d).unwrap();
}

/// A sparse file of `len` bytes (`set_len`, nothing written) with `tail` written at its end.
#[cfg(unix)]
fn sparse(p: &Path, head: &[u8], len: u64, tail: &[u8]) {
    use std::io::{Seek, SeekFrom, Write};
    let mut f = std::fs::File::create(p).unwrap();
    f.write_all(head).unwrap();
    f.set_len(len).unwrap();
    f.seek(SeekFrom::Start(len - tail.len() as u64)).unwrap();
    f.write_all(tail).unwrap();
}

/// Expected default segment: the largest whole number of seconds whose frames decode into at
/// most 600 MB (the frames that fit if under a second; the whole file if it fits).
#[cfg(unix)]
fn expected_default(frames: u64, decoded: u64, sr: f64) -> Segment {
    let max = DECODED_BUDGET_BYTES / decoded;
    if max >= frames {
        return Segment::new(0, frames);
    }
    let secs = (max as f64 / sr).floor();
    if secs >= 1.0 {
        Segment::new(0, ((secs * sr).round() as u64).min(max))
    } else {
        Segment::new(0, max)
    }
}

/// The 300 MB trigger counts bytes of sample data in the file (not the file size, not decoded
/// memory): exactly 300 000 000 bytes is not large, one frame more is. Sparse files (nothing
/// big is written); the last frame of each is read from the end of the file.
#[cfg(unix)]
#[test]
fn trigger_and_default_segment_raw_formats() {
    let d = tmp("trigger-raw");
    // (name, type, I/Q, rate)
    for (name, t, sr) in [
        ("cu8", SampleType::U8, 2_400_000.0),
        ("cs16", SampleType::I16, 2_000_000.0),
        ("cf32", SampleType::F32, 1_000_000.0),
    ] {
        let fb = 2 * t.bytes() as u64;
        for (data, large) in [(LARGE_FILE_BYTES, false), (LARGE_FILE_BYTES + fb, true)] {
            let p = d.join(format!("x.{name}"));
            // The last frame: I = Q = the largest positive code.
            let (one, want) = encode(t, Endianness::Little, 0x7F7F_7F7F_7F7F_7F7F);
            let mut tail = one.clone();
            tail.extend(&one);
            // A 3-byte header skipped by Data start: the file is 3 bytes longer than its data.
            sparse(&p, b"HDR", data + 3, &tail);
            let fmt = RawFormat {
                sample_type: t,
                interleaved_iq: true,
                sample_rate: sr,
                data_start: 3,
                ..RawFormat::default()
            };
            let r = RawFile::open(&p, fmt).unwrap();
            let e = r.extent();
            assert_eq!(e.frames, data / fb, "{name}");
            assert_eq!(e.data_bytes(), data, "{name}");
            assert_eq!(e.is_large(), large, "{name} {data} bytes");
            assert_eq!(e.decoded_frame_bytes, 8);
            let def = e.default_segment(DECODED_BUDGET_BYTES);
            assert_eq!(def, expected_default(e.frames, 8, sr), "{name}");
            assert!(def.len * e.decoded_frame_bytes <= DECODED_BUDGET_BYTES);
            assert_eq!(def.start, 0);
            let last = r
                .read_segment_with_progress(Some(Segment::new(e.frames - 1, 10)), &mut go())
                .unwrap();
            assert_eq!(
                last.samples.as_complex().unwrap(),
                &[Complex32::new(want, want)],
                "{name}"
            );
        }
    }
    // cu8 and cf32 of the same duration and rate get the same default segment (memory, not
    // file size), even though the cf32 file is 4 × larger.
    let ext = |fb| Extent {
        frames: 2_400_000 * 600,
        frame_bytes: fb,
        decoded_frame_bytes: 8,
        sample_rate: 2_400_000.0,
    };
    assert_eq!(
        ext(2).default_segment(DECODED_BUDGET_BYTES),
        ext(8).default_segment(DECODED_BUDGET_BYTES)
    );
    assert_eq!(
        ext(2).default_segment(DECODED_BUDGET_BYTES),
        Segment::new(0, 31 * 2_400_000)
    );
    std::fs::remove_dir_all(&d).unwrap();
}

/// WAV mono i16, stereo i16 read as I/Q and as one channel, 3-channel i16 and SigMF cf32 at
/// the trigger: data bytes just at / just over 300 MB.
#[cfg(unix)]
#[test]
fn trigger_and_default_segment_wav_and_sigmf() {
    let d = tmp("trigger-wav");
    for (ch, sr) in [(1u16, 48_000u32), (2, 192_000), (3, 8_000)] {
        let fb = 2 * u64::from(ch);
        // Largest multiple of the frame size not over 300 MB, then one frame more.
        let under = LARGE_FILE_BYTES / fb * fb;
        for (data, large) in [(under, false), (under + fb, true)] {
            let p = d.join(format!("w{ch}.wav"));
            let mut h = wav_bytes(ch, SampleType::I16, sr, None, &[]);
            // Patch the data chunk size (last 4 bytes of the header) and the RIFF size.
            let n = h.len();
            h[n - 4..].copy_from_slice(&(data as u32).to_le_bytes());
            let riff = (n as u64 - 8 + data) as u32;
            h[4..8].copy_from_slice(&riff.to_le_bytes());
            let last: Vec<u8> = (0..ch)
                .flat_map(|c| (1000 * (c + 1)).to_le_bytes())
                .collect();
            sparse(&p, &h, n as u64 + data, &last);
            let w = WavFile::open(&p).unwrap();
            assert_eq!(w.format().frames, data / fb, "{ch} ch");
            let mut sels = vec![ChannelSelection::LEFT];
            if ch == 2 {
                sels.push(ChannelSelection::IQ);
            }
            if ch == 3 {
                sels.push(ChannelSelection::Single(2));
            }
            for sel in sels {
                let e = w.extent(sel);
                let dec = if matches!(sel, ChannelSelection::Iq { .. }) {
                    8
                } else {
                    4
                };
                assert_eq!(e.data_bytes(), data, "{ch} ch {sel:?}");
                assert_eq!(e.is_large(), large, "{ch} ch {sel:?} {data}");
                assert_eq!(e.decoded_frame_bytes, dec);
                assert_eq!(e.sample_rate, f64::from(sr));
                assert_eq!(
                    e.default_segment(DECODED_BUDGET_BYTES),
                    expected_default(e.frames, dec, f64::from(sr)),
                    "{ch} ch {sel:?}"
                );
                let s = w
                    .read_segment_with_progress(sel, Some(Segment::new(e.frames - 1, 5)), &mut go())
                    .unwrap();
                assert_eq!(s.samples.len(), 1);
                match sel {
                    ChannelSelection::Single(c) => assert_eq!(
                        s.samples.as_real().unwrap()[0],
                        f32::from(1000 * (c + 1)) / 32768.0
                    ),
                    ChannelSelection::Iq { .. } => assert_eq!(
                        s.samples.as_complex().unwrap()[0],
                        Complex32::new(1000.0 / 32768.0, 2000.0 / 32768.0)
                    ),
                }
            }
        }
    }
    // Mono i16 at 48 kHz just over: 150 M frames → 3125 s fit exactly; the file has 150 M + 1.
    let e = Extent {
        frames: 150_000_001,
        frame_bytes: 2,
        decoded_frame_bytes: 4,
        sample_rate: 48_000.0,
    };
    assert!(e.is_large());
    assert_eq!(
        e.default_segment(DECODED_BUDGET_BYTES),
        Segment::new(0, 150_000_000)
    );
    // SigMF cf32_le pair, data just at / over 300 MB.
    for (data, large) in [(LARGE_FILE_BYTES, false), (LARGE_FILE_BYTES + 8, true)] {
        let meta = d.join("s.sigmf-meta");
        std::fs::write(
            &meta,
            r#"{"global": {"core:datatype": "cf32_le", "core:sample_rate": 10000000,
                "core:version": "1.0.0"}, "captures": [{"core:sample_start": 0}]}"#,
        )
        .unwrap();
        let mut tail = 0.25f32.to_le_bytes().to_vec();
        tail.extend((-0.5f32).to_le_bytes());
        sparse(&meta.with_extension(sigmf::DATA_EXT), &[], data, &tail);
        let r = Recording::open(&meta, 0).unwrap();
        let e = r.extent();
        assert_eq!(e.frames, data / 8);
        assert_eq!(e.is_large(), large);
        assert_eq!(
            e.default_segment(DECODED_BUDGET_BYTES),
            expected_default(e.frames, 8, 1e7)
        );
        let s = r
            .read_segment_with_progress(0, Some(Segment::new(e.frames - 1, 1)), &mut go())
            .unwrap();
        assert_eq!(
            s.samples.as_complex().unwrap(),
            &[Complex32::new(0.25, -0.5)]
        );
    }
    std::fs::remove_dir_all(&d).unwrap();
}

/// The source file is never modified by a segment read (G-2).
#[test]
fn segment_read_leaves_the_file_untouched() {
    let d = tmp("ro");
    let (data, _) = make_data(SampleType::I16, Endianness::Little, 5000, 2, 1);
    let p = d.join("ro.wav");
    let bytes = wav_bytes(2, SampleType::I16, 8000, None, &data);
    std::fs::write(&p, &bytes).unwrap();
    let before = std::fs::metadata(&p).unwrap().modified().unwrap();
    let w = WavFile::open(&p).unwrap();
    for s in [
        Segment::new(0, 1),
        Segment::new(4999, 1),
        Segment::new(17, 300),
    ] {
        w.read_segment_with_progress(ChannelSelection::IQ, Some(s), &mut go())
            .unwrap();
    }
    drop(w);
    assert_eq!(std::fs::read(&p).unwrap(), bytes);
    assert_eq!(std::fs::metadata(&p).unwrap().modified().unwrap(), before);
    std::fs::remove_dir_all(&d).unwrap();
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Property: for any raw layout and segment, the segment read is the slice of the full
    /// read `[min(start, n), min(start + len, n))`.
    #[test]
    fn prop_raw_segment_is_slice(
        ti in 0usize..9,
        big in any::<bool>(),
        iq in any::<bool>(),
        channels in 1u16..4,
        frames in 1usize..3000,
        start in 0u64..3200,
        len in 0u64..3500,
        data_start in 0u64..9,
        seed in any::<u64>(),
    ) {
        let t = SampleType::ALL[ti];
        let e = if big { Endianness::Big } else { Endianness::Little };
        let per = usize::from(channels) * if iq { 2 } else { 1 };
        let (data, _) = make_data(t, e, frames, per, seed);
        let d = std::env::temp_dir().join(format!("sa-u7-tester-prop-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join(format!("{seed:x}.bin"));
        let mut b = vec![1u8; data_start as usize];
        b.extend(&data);
        std::fs::write(&p, &b).unwrap();
        let fmt = RawFormat {
            sample_type: t,
            endianness: e,
            interleaved_iq: iq,
            sample_rate: 1000.0,
            data_start,
            data_len: None,
            channels,
            channel: channels - 1,
            prescale: 1.0,
        };
        let r = RawFile::open(&p, fmt).unwrap();
        let full = r.read_signal().unwrap().samples;
        let n = frames as u64;
        let got = r
            .read_segment_with_progress(Some(Segment::new(start, len)), &mut go())
            .unwrap()
            .samples;
        let (a, z) = (start.min(n) as usize, start.saturating_add(len).min(n) as usize);
        std::fs::remove_file(&p).unwrap();
        prop_assert_eq!(got, slice(&full, a, z));
    }
}
