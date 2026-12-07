//! U-7: a segment `[start, start + len)` read straight from its position in the file equals
//! the same slice of a full read, for every format: WAV 8/16/24/32-bit and float (a channel,
//! an I/Q pair), headerless data (every sample type, byte order, I/Q, channel, data start),
//! SigMF (a pair, a channel of a multi-channel recording, later captures with headers inside
//! the data). Bounds: past the end, zero length, a last partial block. A segment at the end
//! of a sparse multi-gigabyte file is read without touching the rest of it.

use std::ops::ControlFlow;
#[cfg(unix)]
use std::path::Path;
use std::path::PathBuf;

use sa_core::{Complex32, Samples};
use sa_io::sigmf::{self, Recording};
use sa_io::{
    ChannelSelection, Endianness, RawFile, RawFormat, SampleType, Segment, WavFile, write_raw,
};

fn tmp(tag: &str) -> PathBuf {
    let base = std::env::var_os("SA_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let d = base.join(format!("sa-u7-io-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Deterministic values in [-1, 1).
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn slice(s: &Samples, a: usize, b: usize) -> Samples {
    match s {
        Samples::Real(v) => Samples::Real(v[a..b].to_vec().into()),
        Samples::Complex(v) => Samples::Complex(v[a..b].to_vec().into()),
    }
}

fn go() -> impl FnMut(f32) -> ControlFlow<()> {
    |_| ControlFlow::Continue(())
}

/// Segments to try on a recording of `n` frames, with the frames each must give.
fn cases(n: u64) -> Vec<(Segment, (u64, u64))> {
    let c = |s: u64, l: u64| {
        let a = s.min(n);
        (Segment::new(s, l), (a, s.saturating_add(l).min(n)))
    };
    vec![
        c(0, n),
        c(0, 0),
        c(0, 1),
        c(1, 17),
        c(n / 3, n / 4),
        c(n - 1, 1),
        // The last partial block: runs past the end.
        c(n - 5, 50),
        c(n, 0),
        c(n, 10),
        // Past the end.
        c(n + 7, 3),
        c(u64::MAX - 2, 10),
        c(5, u64::MAX),
    ]
}

fn check(n: u64, full: &Samples, mut read: impl FnMut(Segment) -> Samples, what: &str) {
    assert_eq!(full.len() as u64, n, "{what}");
    for (seg, (a, b)) in cases(n) {
        let got = read(seg);
        assert_eq!(
            got,
            slice(full, a as usize, b as usize),
            "{what}: segment {seg:?}"
        );
    }
}

#[test]
fn wav_every_bit_depth_channel_and_iq() {
    let d = tmp("wav");
    let frames = 3001usize;
    let ch = 3u16;
    let v = noise(frames * usize::from(ch), 11);
    for (bits, float) in [
        (8u16, false),
        (16, false),
        (24, false),
        (32, false),
        (32, true),
    ] {
        let p = d.join(format!("w{bits}{float}.wav"));
        let spec = hound::WavSpec {
            channels: ch,
            sample_rate: 12_345,
            bits_per_sample: bits,
            sample_format: if float {
                hound::SampleFormat::Float
            } else {
                hound::SampleFormat::Int
            },
        };
        let mut w = hound::WavWriter::create(&p, spec).unwrap();
        for &x in &v {
            match (bits, float) {
                (_, true) => w.write_sample(x).unwrap(),
                (8, _) => w.write_sample((x * 127.0) as i8).unwrap(),
                (16, _) => w.write_sample((x * 32767.0) as i16).unwrap(),
                (24, _) => w.write_sample((x * 8_388_607.0) as i32).unwrap(),
                _ => w
                    .write_sample((f64::from(x) * 2_147_483_647.0) as i32)
                    .unwrap(),
            }
        }
        w.finalize().unwrap();
        let wav = WavFile::open(&p).unwrap();
        let e = wav.extent(ChannelSelection::Single(0));
        assert_eq!(e.decoded_frame_bytes, 4);
        assert_eq!(wav.extent(ChannelSelection::IQ).decoded_frame_bytes, 8);
        assert_eq!(e.frames, frames as u64);
        assert_eq!(e.frame_bytes, u64::from(ch * bits / 8));
        assert_eq!(e.sample_rate, 12_345.0);
        for sel in [
            ChannelSelection::Single(0),
            ChannelSelection::Single(2),
            ChannelSelection::Iq { i: 0, q: 2 },
        ] {
            let full = wav.read_signal(sel).unwrap();
            check(
                frames as u64,
                &full.samples,
                |s| {
                    let sig = wav
                        .read_segment_with_progress(sel, Some(s), &mut go())
                        .unwrap();
                    assert_eq!(sig.info.len, sig.samples.len());
                    assert_eq!(sig.info.sample_rate, 12_345.0);
                    sig.samples
                },
                &format!("WAV {bits} bit float={float} {sel:?}"),
            );
        }
    }
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn raw_every_type_order_layout() {
    let d = tmp("raw");
    let frames = 517usize;
    for t in SampleType::ALL {
        for e in [Endianness::Little, Endianness::Big] {
            for (iq, channels, channel) in
                [(false, 1, 0), (true, 1, 0), (false, 3, 1), (true, 2, 1)]
            {
                let per = usize::from(channels) * if iq { 2 } else { 1 };
                let v = noise(frames * per, 3);
                let mut bytes = vec![0xA5u8; 7]; // a header skipped by Data start
                write_raw(&mut bytes, &Samples::Real(v.into()), t, e).unwrap();
                let data_len = (bytes.len() - 7) as u64;
                // A trailing partial frame.
                let fb = t.bytes() * per;
                bytes.extend(std::iter::repeat_n(1u8, fb - 1));
                let p = d.join(format!("r_{t}_{e:?}_{iq}_{channels}.bin"));
                std::fs::write(&p, &bytes).unwrap();
                for len in [None, Some(data_len)] {
                    let fmt = RawFormat {
                        sample_type: t,
                        endianness: e,
                        interleaved_iq: iq,
                        sample_rate: 1000.0,
                        data_start: 7,
                        data_len: len,
                        channels,
                        channel,
                        prescale: 0.5,
                    };
                    let r = RawFile::open(&p, fmt).unwrap();
                    assert_eq!(r.extent().frames, frames as u64);
                    assert_eq!(r.extent().frame_bytes, fmt.frame_bytes() as u64);
                    assert_eq!(r.extent().decoded_frame_bytes, if iq { 8 } else { 4 });
                    let full = r.read_signal().unwrap();
                    check(
                        frames as u64,
                        &full.samples,
                        |s| {
                            r.read_segment_with_progress(Some(s), &mut go())
                                .unwrap()
                                .samples
                        },
                        &format!("{fmt:?}"),
                    );
                }
            }
        }
    }
    std::fs::remove_dir_all(&d).unwrap();
}

fn le_i16(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::new();
    write_raw(
        &mut b,
        &Samples::Real(v.to_vec().into()),
        SampleType::I16,
        Endianness::Little,
    )
    .unwrap();
    b
}

#[test]
fn sigmf_pair_channels_and_later_captures() {
    let d = tmp("sigmf");
    // A cf32 pair written by Save As SigMF.
    let n = 1234usize;
    let z: Vec<Complex32> = noise(2 * n, 5)
        .chunks(2)
        .map(|c| Complex32::new(c[0], c[1]))
        .collect();
    let meta = sigmf::write_sigmf(
        &d.join("pair"),
        &Samples::Complex(z.into()),
        48_000.0,
        &sigmf::WriteOptions::default(),
    )
    .unwrap();
    let data = meta.with_extension(sigmf::DATA_EXT);
    for p in [&meta, &data] {
        let r = Recording::open(p, 0).unwrap();
        assert_eq!(r.extent().frames, n as u64);
        let full = r.read_signal(0).unwrap();
        check(
            n as u64,
            &full.samples,
            |s| {
                let sig = r.read_segment_with_progress(0, Some(s), &mut go()).unwrap();
                assert_eq!(sig.info.source, "pair");
                sig.samples
            },
            "SigMF pair",
        );
    }

    // Two real channels, four captures; later ones with header bytes inside the data:
    // 3 header bytes, 50 frames, 5 header bytes, 70 frames, (no header) 30 frames, 2 header
    // bytes, 51 frames.
    let p = d.join("caps.sigmf-meta");
    std::fs::write(
        &p,
        r#"{"global": {"core:datatype": "ri16_le", "core:sample_rate": 8000,
                       "core:num_channels": 2},
            "captures": [{"core:sample_start": 0, "core:header_bytes": 3},
                         {"core:sample_start": 50, "core:header_bytes": 5},
                         {"core:sample_start": 120},
                         {"core:sample_start": 150, "core:header_bytes": 2}]}"#,
    )
    .unwrap();
    let total = 201usize;
    let v = noise(total * 2, 9);
    let mut b = vec![9u8; 3];
    b.extend(le_i16(&v[..100]));
    b.extend([9u8; 5]);
    b.extend(le_i16(&v[100..300]));
    b.extend([9u8; 2]);
    b.extend(le_i16(&v[300..]));
    std::fs::write(p.with_extension(sigmf::DATA_EXT), &b).unwrap();
    let r = Recording::open(&p, 0).unwrap();
    assert_eq!(r.frames(), total as u64);
    assert!(!r.segments.is_empty());
    for c in 0..2u16 {
        let full = r.read_signal(c).unwrap();
        check(
            total as u64,
            &full.samples,
            |s| {
                r.read_segment_with_progress(c, Some(s), &mut go())
                    .unwrap()
                    .samples
            },
            &format!("SigMF captures, channel {c}"),
        );
        // Segments inside one later capture and across every boundary.
        for (a, l) in [(60u64, 10u64), (120, 30), (45, 120), (149, 2), (150, 51)] {
            let got = r
                .read_segment_with_progress(c, Some(Segment::new(a, l)), &mut go())
                .unwrap();
            assert_eq!(
                got.samples,
                slice(&full.samples, a as usize, (a + l) as usize),
                "channel {c} {a}+{l}"
            );
        }
    }
    // An empty segment past the end is an empty signal of the right kind.
    let e = r
        .read_segment_with_progress(1, Some(Segment::new(500, 5)), &mut go())
        .unwrap();
    assert!(e.samples.is_empty() && e.samples.as_real().is_some());
    assert!(r.read_segment_with_progress(2, None, &mut go()).is_err());
    std::fs::remove_dir_all(&d).unwrap();
}

/// Cancellation of a segment read.
#[test]
fn segment_read_cancels() {
    let d = tmp("cancel");
    let p = d.join("big.cf32");
    let n = 3 << 20;
    std::fs::write(&p, vec![0u8; n * 8]).unwrap();
    let fmt = RawFormat {
        sample_type: SampleType::F32,
        interleaved_iq: true,
        ..RawFormat::default()
    };
    let r = RawFile::open(&p, fmt).unwrap();
    let res = r.read_segment_with_progress(Some(Segment::new(1, (n - 2) as u64)), &mut |_| {
        ControlFlow::Break(())
    });
    assert!(matches!(res, Err(sa_io::Error::Cancelled)));
    std::fs::remove_dir_all(&d).unwrap();
}

/// SigMF whose first capture starts after sample 0 and whose later capture has a header:
/// the frames before the first capture are not part of the recording, so `frames()`, the
/// extent and End / clamping stop at the real end (nothing past the data is read).
#[test]
fn sigmf_first_capture_after_zero() {
    let d = tmp("late");
    let p = d.join("late.sigmf-meta");
    std::fs::write(
        &p,
        r#"{"global": {"core:datatype": "ri16_le", "core:sample_rate": 1000},
            "captures": [{"core:sample_start": 10, "core:header_bytes": 3},
                         {"core:sample_start": 50, "core:header_bytes": 5}]}"#,
    )
    .unwrap();
    // 3 header bytes, frames 0…50 (0…10 before the first capture), 5 header bytes, frames
    // 50…80.
    let v = noise(80, 21);
    let mut b = vec![9u8; 3];
    b.extend(le_i16(&v[..50]));
    b.extend([9u8; 5]);
    b.extend(le_i16(&v[50..]));
    std::fs::write(p.with_extension(sigmf::DATA_EXT), &b).unwrap();
    let r = Recording::open(&p, 0).unwrap();
    assert_eq!(r.frames(), 70);
    assert_eq!(r.extent().frames, 70);
    let full = r.read_signal(0).unwrap();
    assert_eq!(full.samples.len(), 70);
    check(
        70,
        &full.samples,
        |s| {
            r.read_segment_with_progress(0, Some(s), &mut go())
                .unwrap()
                .samples
        },
        "SigMF late first capture",
    );
    // The last 10 frames (End of a 10-frame segment) are the last 10 of the data.
    let last = r
        .read_segment_with_progress(0, Some(Segment::new(60, 10)), &mut go())
        .unwrap();
    let want: Vec<f32> = le_i16(&v[70..])
        .chunks(2)
        .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
        .collect();
    assert_eq!(last.samples.as_real().unwrap(), &want[..]);
    std::fs::remove_dir_all(&d).unwrap();
}

/// A segment at the end of a sparse 6 GiB file (WAV-less data) is read at once: nothing but
/// its own pages is touched. Unix only: NTFS zero-fills a file extended by `set_len` before
/// the write at its end (6 GB written).
#[cfg(unix)]
#[test]
fn segment_of_a_sparse_multi_gigabyte_file() {
    let d = tmp("sparse");
    let p: &Path = &d.join("huge.cs16");
    let size: u64 = 6 << 30;
    let f = std::fs::File::create(p).unwrap();
    f.set_len(size).unwrap();
    drop(f);
    // Mark the last frame.
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = std::fs::OpenOptions::new().write(true).open(p).unwrap();
        f.seek(SeekFrom::Start(size - 4)).unwrap();
        f.write_all(&16384i16.to_le_bytes()).unwrap();
        f.write_all(&(-16384i16).to_le_bytes()).unwrap();
    }
    let fmt = RawFormat {
        sample_type: SampleType::I16,
        interleaved_iq: true,
        sample_rate: 2.4e6,
        ..RawFormat::default()
    };
    let r = RawFile::open(p, fmt).unwrap();
    let e = r.extent();
    assert_eq!(e.frames, size / 4);
    assert!(e.is_large());
    let t = std::time::Instant::now();
    let s = r
        .read_segment_with_progress(Some(Segment::new(e.frames - 1000, 1000)), &mut go())
        .unwrap();
    assert!(t.elapsed().as_secs_f64() < 5.0, "{:?}", t.elapsed());
    let z = s.samples.as_complex().unwrap();
    assert_eq!(z.len(), 1000);
    assert_eq!(z[999], Complex32::new(0.5, -0.5));
    assert_eq!(z[0], Complex32::new(0.0, 0.0));
    std::fs::remove_dir_all(&d).unwrap();
}
