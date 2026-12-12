//! F-12 tester suite (GitHub issue #19), drag-and-drop and the app command line: a file that
//! is not a sound file goes to the explorer with "Please set / use options." and opens
//! nothing; a file whose format is known goes on as before (WAV / SigMF load, raw data to the
//! explorer without the message); command-line data options (`--raw`, `--sr`,
//! `--data-start`, `--prescale`) open it directly, the app's `--iq` does not count; screenshot
//! mode never opens a guess. Files are generated in temp dirs.

use super::u7_tests::{app, pump, tmp};
use super::*;

fn write(d: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = d.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

fn wav_bytes(d: &Path) -> Vec<u8> {
    let p = d.join("tmp-src.wav");
    sa_io::write_wav_file(
        &p,
        &sa_core::Samples::Real(vec![0.25f32; 2000].into()),
        11_025.0,
        sa_io::WavSampleFormat::Pcm16,
    )
    .unwrap();
    let b = std::fs::read(&p).unwrap();
    std::fs::remove_file(&p).unwrap();
    b
}

fn random_bytes(n: usize) -> Vec<u8> {
    let mut s: u32 = 0x5eed_1234;
    let mut v: Vec<u8> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 24) as u8
        })
        .collect();
    v[0] = 0;
    v
}

fn start(o: StartupOptions) -> SaApp {
    SaApp::with_context(egui::Context::default(), None, o)
}

fn last_doc(a: &SaApp) -> &sa_core::DocNode {
    a.graph.get(*a.graph.ids().last().unwrap()).unwrap()
}

/// Dropped (or Recent) files of every not-a-sound-file kind: the explorer asks, nothing
/// opens, no error.
#[test]
fn dropped_not_sound_files_go_to_the_explorer_and_ask() {
    let d = tmp("f12t-drop");
    let good = wav_bytes(&d);
    let files = [
        write(&d, "empty.txt", b""),
        write(&d, "tiny", b"abc"),
        write(&d, "blob.xyz", &random_bytes(3000)),
        write(&d, "clip.avi", b"RIFF\x10\x00\x00\x00AVI LIST0000junk"),
        write(&d, "cut.wav", &good[..30]),
        write(&d, "hdr.wav", &good[..12]),
        // A raw extension does not hide a damaged header.
        write(&d, "cut.raw", &good[..30]),
        write(&d, "cut.cs16", &good[..30]),
        write(&d, "rec_48000SPS.txt", &random_bytes(800)),
    ];
    for p in &files {
        let mut a = app();
        a.open_wav(p.clone());
        pump(&mut a, "explorer", |a| a.explorer.open);
        assert!(a.graph.ids().is_empty(), "{}: opened", p.display());
        assert!(a.errors.is_empty(), "{}: {:?}", p.display(), a.errors);
        assert!(a.explorer.use_options, "{}", p.display());
        assert!(a.explorer.asks_options(), "{}", p.display());
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Dropped files whose format is known: WAV (also with a .txt name) and SigMF load at once;
/// raw data (raw extension, sidecar, name with type and rate, a WAV named .raw) goes to the
/// explorer with Use options, without the message.
#[test]
fn dropped_confirmed_files_open_as_before() {
    let d = tmp("f12t-known");
    let good = wav_bytes(&d);
    // A valid WAV opens by its header whatever its extension (also a raw one).
    for name in ["ok.wav", "ok.txt", "ok", "wav.raw"] {
        let p = write(&d, name, &good);
        let mut a = app();
        a.open_wav(p);
        pump(&mut a, name, |a| !a.graph.ids().is_empty());
        assert!(!a.explorer.open, "{name}");
        assert_eq!(last_doc(&a).signal.info.sample_rate, 11_025.0, "{name}");
        assert_eq!(last_doc(&a).signal.samples.len(), 2000, "{name}");
    }
    let x: Vec<sa_core::Complex32> = (0..1024)
        .map(|i| sa_core::Complex32::new(i as f32, 0.0))
        .collect();
    let meta = sa_io::sigmf::write_sigmf(
        &d.join("rec.sigmf-meta"),
        &sa_core::Samples::Complex(x.into()),
        96_000.0,
        &Default::default(),
    )
    .unwrap();
    let mut a = app();
    a.open_wav(meta);
    pump(&mut a, "sigmf", |a| !a.graph.ids().is_empty());
    assert!(!a.explorer.open);
    assert_eq!(last_doc(&a).signal.info.sample_rate, 96_000.0);

    let side = write(&d, "export.dump", &random_bytes(4000));
    let side_fmt = sa_io::RawFormat {
        sample_type: sa_io::SampleType::F32,
        sample_rate: 12_000.0,
        ..Default::default()
    };
    sa_io::write_sidecar(&side, &side_fmt).unwrap();
    for (p, sr) in [
        (write(&d, "rec.raw", &random_bytes(4000)), 8000.0),
        (
            write(&d, "rec_48000SPS.cs16", &random_bytes(4000)),
            48_000.0,
        ),
        (side, 12_000.0),
        (
            write(
                &d,
                "gqrx_20250101_120000_145000000_2400000_fc.log",
                &random_bytes(4000),
            ),
            2.4e6,
        ),
    ] {
        let mut a = app();
        a.open_wav(p.clone());
        pump(&mut a, "explorer", |a| a.explorer.open);
        assert!(a.graph.ids().is_empty(), "{}", p.display());
        assert!(a.errors.is_empty(), "{}: {:?}", p.display(), a.errors);
        assert!(a.explorer.use_options, "{}", p.display());
        assert!(!a.explorer.asks_options(), "{}: asked", p.display());
        assert_eq!(a.explorer.opts.sample_rate, sr, "{}", p.display());
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// App command line on a not-sound file: no options or only the app's `--iq` → the explorer
/// asks; `--raw TYPE`, `--prescale`, `--sr`, `--data-start` → opened directly with them.
#[test]
fn command_line_options_on_not_sound_files() {
    let d = tmp("f12t-cli");
    let good = wav_bytes(&d);
    let blob = write(&d, "blob.xyz", &random_bytes(4000));
    let cut = write(&d, "cut.wav", &good[..30]);
    let avi = write(&d, "clip.avi", b"RIFF\x10\x00\x00\x00AVI LIST0000junk");
    for p in [&blob, &cut, &avi] {
        for iq in [false, true] {
            let mut a = start(StartupOptions {
                files: vec![p.clone()],
                iq,
                ..Default::default()
            });
            pump(&mut a, "explorer", |a| a.explorer.open);
            assert!(a.graph.ids().is_empty(), "{} iq={iq}", p.display());
            assert!(a.explorer.asks_options(), "{} iq={iq}", p.display());
        }
    }
    let len = 4000usize;
    // --raw u8: one byte a sample.
    let mut a = start(StartupOptions {
        files: vec![blob.clone()],
        raw: Some((sa_io::SampleType::U8, false)),
        ..Default::default()
    });
    pump(&mut a, "--raw u8", |a| !a.graph.ids().is_empty());
    assert!(!a.explorer.open);
    assert_eq!(last_doc(&a).signal.samples.len(), len);
    // --prescale alone: the default i16, 8000 Hz.
    let mut a = start(StartupOptions {
        files: vec![blob.clone()],
        prescale: Some(2.0),
        ..Default::default()
    });
    pump(&mut a, "--prescale", |a| !a.graph.ids().is_empty());
    assert_eq!(last_doc(&a).signal.samples.len(), len / 2);
    assert_eq!(last_doc(&a).signal.info.sample_rate, 8000.0);
    // --sr on a damaged header and on an AVI.
    for p in [&cut, &avi] {
        let n = std::fs::metadata(p).unwrap().len() as usize;
        let mut a = start(StartupOptions {
            files: vec![p.clone()],
            raw_sr: Some(16_000.0),
            ..Default::default()
        });
        pump(&mut a, "--sr", |a| !a.graph.ids().is_empty());
        assert!(!a.explorer.open, "{}", p.display());
        assert_eq!(last_doc(&a).signal.info.sample_rate, 16_000.0);
        assert_eq!(last_doc(&a).signal.samples.len(), n / 2, "{}", p.display());
    }
    // A valid WAV with --sr: opened by its header (the rate is not forced).
    let w = write(&d, "ok.wav", &good);
    let mut a = start(StartupOptions {
        files: vec![w],
        raw_sr: Some(16_000.0),
        ..Default::default()
    });
    pump(&mut a, "wav --sr", |a| !a.graph.ids().is_empty());
    assert_eq!(last_doc(&a).signal.info.sample_rate, 11_025.0);
    assert_eq!(last_doc(&a).signal.samples.len(), 2000);
    let _ = std::fs::remove_dir_all(&d);
}

/// Several command-line files: the WAV opens, the text file waits in the explorer.
#[test]
fn command_line_wav_and_text_file_together() {
    let d = tmp("f12t-two");
    let w = write(&d, "ok.wav", &wav_bytes(&d));
    let t = write(&d, "notes.txt", b"Plain text, not samples.\n");
    let mut a = start(StartupOptions {
        files: vec![w, t],
        ..Default::default()
    });
    pump(&mut a, "both", |a| {
        !a.graph.ids().is_empty() && a.explorer.open
    });
    assert_eq!(a.graph.ids().len(), 1);
    assert!(a.explorer.asks_options());
    assert!(a.errors.is_empty(), "{:?}", a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// Screenshot mode opens confirmed raw files directly but never a not-sound file's guess.
#[test]
fn screenshot_mode_never_opens_a_guess() {
    let d = tmp("f12t-shot");
    let t = write(&d, "blob.xyz", &random_bytes(4000));
    let shot = || crate::screenshot::ScreenshotOptions {
        path: d.join("shot.png"),
        select_time: None,
        select_freq: None,
        // Long: the watchdog exits the whole test process 15 s after the timeout.
        timeout: Duration::from_secs(3600),
    };
    let mut a = start(StartupOptions {
        files: vec![t],
        screenshot: Some(shot()),
        ..Default::default()
    });
    pump(&mut a, "explorer", |a| a.explorer.open);
    assert!(a.graph.ids().is_empty());
    assert!(a.explorer.asks_options());
    let r = write(&d, "rec_8000SPS.cs16", &random_bytes(4000));
    let mut a = start(StartupOptions {
        files: vec![r],
        screenshot: Some(shot()),
        ..Default::default()
    });
    pump(&mut a, "direct", |a| !a.graph.ids().is_empty());
    assert_eq!(last_doc(&a).signal.samples.len(), 1000);
    let _ = std::fs::remove_dir_all(&d);
}
