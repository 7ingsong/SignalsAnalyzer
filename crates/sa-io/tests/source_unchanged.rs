//! G-2: the source file is never modified. Open a file, read it through every reading API, and
//! verify that bytes, length, mtime and permissions are unchanged — including for a read-only
//! source file.

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use sa_core::{Complex32, Samples};
use sa_io::wav::parse_wav;
use sa_io::{
    ChannelSelection, Endianness, RawFile, RawFormat, SampleType, WavFile, WavSampleFormat,
    write_wav,
};

struct Snapshot {
    bytes: Vec<u8>,
    mtime: SystemTime,
    len: u64,
    readonly: bool,
}

fn snapshot(p: &Path) -> Snapshot {
    let m = std::fs::metadata(p).unwrap();
    Snapshot {
        bytes: std::fs::read(p).unwrap(),
        mtime: m.modified().unwrap(),
        len: m.len(),
        readonly: m.permissions().readonly(),
    }
}

fn assert_unchanged(p: &Path, before: &Snapshot) {
    let after = snapshot(p);
    assert_eq!(after.len, before.len, "length changed");
    assert_eq!(after.mtime, before.mtime, "mtime changed");
    assert_eq!(after.readonly, before.readonly, "permissions changed");
    assert!(after.bytes == before.bytes, "bytes changed");
}

fn set_readonly(p: &Path, ro: bool) {
    let mut perms = std::fs::metadata(p).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    perms.set_readonly(ro);
    std::fs::set_permissions(p, perms).unwrap();
}

fn dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-io-g2-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn read_wav_every_way(p: &Path) {
    let w = WavFile::open(p).unwrap();
    let f = w.format().clone();
    for c in 0..f.channels {
        let _ = w.read(ChannelSelection::Single(c)).unwrap();
        let _ = w.read_channel_range(c, 1, 100).unwrap();
    }
    if f.channels >= 2 {
        let _ = w.read(ChannelSelection::IQ).unwrap();
        let _ = w.read_signal(ChannelSelection::IQ).unwrap();
        let _ = w
            .read_range(ChannelSelection::Iq { i: 1, q: 0 }, 5, 50)
            .unwrap();
    }
    let _ = w.read_signal(ChannelSelection::LEFT).unwrap();
    let _ = w.read_signal_with_progress(ChannelSelection::LEFT, &mut |_| ControlFlow::Break(()));
    let _ = w
        .read_range(ChannelSelection::LEFT, u64::MAX, u64::MAX)
        .unwrap();
    // Two simultaneous mappings of the same file.
    let w2 = WavFile::open(p).unwrap();
    assert_eq!(w2.format(), w.format());
    drop(w2);
    drop(w);
}

fn read_raw_every_way(p: &Path) {
    for t in SampleType::ALL {
        for e in [Endianness::Little, Endianness::Big] {
            for iq in [false, true] {
                let f = RawFile::open(
                    p,
                    RawFormat {
                        sample_type: t,
                        endianness: e,
                        interleaved_iq: iq,
                        sample_rate: 8000.0,
                        ..RawFormat::default()
                    },
                )
                .unwrap();
                let _ = f.read().unwrap();
                let _ = f.read_range(3, 17).unwrap();
                let _ = f.read_signal().unwrap();
                let _ = f.read_signal_with_progress(&mut |_| ControlFlow::Break(()));
            }
        }
    }
}

#[test]
fn reading_never_modifies_source() {
    let d = dir();
    let mono: Samples = (0..4001)
        .map(|i| (i as f32 * 0.01).sin() * 0.5)
        .collect::<Vec<_>>()
        .into();
    let iq: Samples = (0..3000)
        .map(|i| Complex32::from_polar(0.4, i as f32 * 0.02))
        .collect::<Vec<_>>()
        .into();
    let mut files = Vec::new();
    for (name, s, fmt) in [
        ("mono16.wav", &mono, WavSampleFormat::Pcm16),
        ("monof32.wav", &mono, WavSampleFormat::Float32),
        ("iq16.wav", &iq, WavSampleFormat::Pcm16),
        ("iqf32.wav", &iq, WavSampleFormat::Float32),
    ] {
        let mut buf = Vec::new();
        write_wav(&mut buf, s, 8000.0, fmt).unwrap();
        let p = d.join(name);
        std::fs::write(&p, &buf).unwrap();
        files.push(p);
    }
    // Make mtimes distinguishable from "now" so an accidental touch would be detected even on
    // coarse-grained file systems.
    std::thread::sleep(Duration::from_millis(20));

    for p in &files {
        for readonly in [false, true] {
            set_readonly(p, readonly);
            let before = snapshot(p);
            read_wav_every_way(p);
            read_raw_every_way(p);
            let _ = parse_wav(&std::fs::read(p).unwrap()).unwrap();
            assert_unchanged(p, &before);
        }
        set_readonly(p, false);
    }

    // Unsupported codec, truncated, and garbage files are also untouched on failure paths.
    let mut alaw = files[0].clone();
    alaw.set_file_name("alaw.wav");
    let mut b = std::fs::read(&files[0]).unwrap();
    b[20] = 6; // format tag → A-law
    b[34] = 8; // bits
    std::fs::write(&alaw, &b).unwrap();
    let garbage = d.join("garbage.wav");
    std::fs::write(&garbage, b"RIFF\x10\0\0\0WAVEjunk\xff\xff\xff\xff").unwrap();
    let truncated = d.join("trunc.wav");
    let full = std::fs::read(&files[0]).unwrap();
    std::fs::write(&truncated, &full[..full.len() / 2 + 1]).unwrap();
    for p in [&alaw, &garbage, &truncated] {
        set_readonly(p, true);
        let before = snapshot(p);
        if let Ok(w) = WavFile::open(p) {
            let _ = w.read(ChannelSelection::LEFT);
            let _ = w.read_signal(ChannelSelection::IQ);
        }
        read_raw_every_way(p);
        assert_unchanged(p, &before);
        set_readonly(p, false);
    }
    std::fs::remove_dir_all(&d).unwrap();
}
