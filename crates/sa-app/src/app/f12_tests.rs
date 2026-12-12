//! F-12 (issue #19): a file that is not a sound file is never opened with a guessed format.
//! Dropped or given on the command line without data options it goes to the Open file
//! explorer with "Please set / use options." and Use options on; with command-line data
//! options it opens directly.

use super::u7_tests::{app, pump, tmp};
use super::*;

const TEXT: &[u8] = b"Plain text, not samples.\nSecond line of the text file.\n";

/// Drag-and-drop (and Recent): a text file opens nothing; the explorer shows it and asks.
#[test]
fn dropped_text_file_goes_to_the_explorer_and_asks_for_options() {
    let d = tmp("f12drop");
    let p = d.join("notes.txt");
    std::fs::write(&p, TEXT).unwrap();
    let mut a = app();
    a.open_wav(p.clone());
    pump(&mut a, "explorer", |a| a.explorer.open);
    assert!(a.graph.ids().is_empty(), "nothing opened");
    assert!(a.errors.is_empty(), "{:?}", a.errors);
    assert!(a.explorer.use_options);
    assert!(a.explorer.asks_options());
    // A damaged WAV header is treated the same way.
    let mut a = app();
    let w = d.join("broken.wav");
    std::fs::write(&w, b"RIFF\x10\x00\x00\x00WAVEjunkjunkjunkjunk").unwrap();
    a.open_wav(w);
    pump(&mut a, "explorer", |a| a.explorer.open);
    assert!(a.graph.ids().is_empty());
    assert!(a.explorer.asks_options());
    // A raw extension still goes to the explorer with Use options, without the message.
    let mut a = app();
    let r = d.join("rec_8000SPS.cs16");
    std::fs::write(&r, [0u8; 4000]).unwrap();
    a.open_wav(r);
    pump(&mut a, "explorer", |a| a.explorer.open);
    assert!(a.explorer.use_options);
    assert!(!a.explorer.asks_options());
    let _ = std::fs::remove_dir_all(&d);
}

/// A valid WAV opens by its header whatever its extension: dropped as `.raw`, or given on
/// the command line with `--sr` (which only applies to data), it opens at its header rate.
#[test]
fn valid_wav_with_a_raw_extension_opens_as_wav() {
    let d = tmp("f12wavraw");
    let p = d.join("ok.raw");
    let x = sa_core::Samples::Real(vec![0.1f32; 1000].into());
    sa_io::write_wav_file(&p, &x, 11_025.0, sa_io::WavSampleFormat::Pcm16).unwrap();
    let mut a = app();
    a.open_wav(p.clone());
    pump(&mut a, "open dropped", |a| !a.graph.ids().is_empty());
    assert!(!a.explorer.open);
    let n = a.graph.get(*a.graph.ids().last().unwrap()).unwrap();
    assert_eq!(n.signal.info.sample_rate, 11_025.0);
    assert_eq!(n.signal.samples.len(), 1000);
    let mut a = SaApp::with_context(
        egui::Context::default(),
        None,
        StartupOptions {
            files: vec![p.clone()],
            raw_sr: Some(16_000.0),
            ..Default::default()
        },
    );
    pump(&mut a, "open with --sr", |a| !a.graph.ids().is_empty());
    let n = a.graph.get(*a.graph.ids().last().unwrap()).unwrap();
    assert_eq!(n.signal.info.sample_rate, 11_025.0);
    assert_eq!(n.signal.samples.len(), 1000);
    let _ = std::fs::remove_dir_all(&d);
}

/// Command line: without data options the explorer asks; with `--sr` (or `--data-start`)
/// the user's options open the file directly.
#[test]
fn command_line_text_file_needs_the_users_options() {
    let d = tmp("f12cli");
    let p = d.join("notes.txt");
    std::fs::write(&p, TEXT).unwrap();
    let start = |o: StartupOptions| SaApp::with_context(egui::Context::default(), None, o);
    let mut a = start(StartupOptions {
        files: vec![p.clone()],
        ..Default::default()
    });
    pump(&mut a, "explorer", |a| a.explorer.open);
    assert!(a.graph.ids().is_empty());
    assert!(a.explorer.asks_options());
    let mut a = start(StartupOptions {
        files: vec![p.clone()],
        raw_sr: Some(16_000.0),
        ..Default::default()
    });
    pump(&mut a, "open with --sr", |a| !a.graph.ids().is_empty());
    assert!(!a.explorer.open);
    let n = a.graph.get(*a.graph.ids().last().unwrap()).unwrap();
    assert_eq!(n.signal.info.sample_rate, 16_000.0);
    // i16 (SA's default type): two bytes a sample.
    assert_eq!(n.signal.samples.len(), TEXT.len() / 2);
    let mut a = start(StartupOptions {
        files: vec![p.clone()],
        data_start: Some(2),
        ..Default::default()
    });
    pump(&mut a, "open with --data-start", |a| {
        !a.graph.ids().is_empty()
    });
    let n = a.graph.get(*a.graph.ids().last().unwrap()).unwrap();
    assert_eq!(n.signal.samples.len(), (TEXT.len() - 2) / 2);
    let _ = std::fs::remove_dir_all(&d);
}
