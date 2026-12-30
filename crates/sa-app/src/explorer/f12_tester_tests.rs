//! F-12 tester suite (GitHub issue #19), Open file explorer: Ok on a file that is not a sound
//! file opens nothing and asks for Use options; Ok on a file whose format is known opens it
//! at once. The same answer before the preview arrived (quick probe) and after; Use options
//! set for another file never opens a hidden guess. Files are generated in temp dirs.

use super::*;
use sa_core::{Complex32, Samples};

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-f12t-ex-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::path::absolute(d).unwrap()
}

fn write(d: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = d.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

fn wav_bytes(d: &Path) -> Vec<u8> {
    let p = d.join("tmp-src.wav");
    sa_io::write_wav_file(
        &p,
        &Samples::Real(vec![0.25f32; 2000].into()),
        11_025.0,
        sa_io::WavSampleFormat::Pcm16,
    )
    .unwrap();
    let b = std::fs::read(&p).unwrap();
    std::fs::remove_file(&p).unwrap();
    b
}

fn random_bytes(n: usize) -> Vec<u8> {
    let mut s: u32 = 0x0bad_cafe;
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

/// A fresh explorer with `p` selected and its preview shown (Ok or an error).
fn with_preview(p: &Path) -> Explorer {
    let mut ex = Explorer::new(false);
    ex.selected = Some(p.to_path_buf());
    wait_preview(&mut ex, p);
    ex
}

fn wait_preview(ex: &mut Explorer, p: &Path) {
    let t0 = Instant::now();
    loop {
        ex.poll();
        if !ex.preview.busy() && ex.preview.shown().is_some_and(|(k, _)| k.path == p) {
            return;
        }
        assert!(t0.elapsed() < Duration::from_secs(30), "preview timed out");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// A fresh explorer with `p` selected and no preview yet.
fn without_preview(p: &Path) -> Explorer {
    let mut ex = Explorer::new(false);
    ex.selected = Some(p.to_path_buf());
    ex
}

/// Not-a-sound-file kinds and the first line of their info box.
fn not_sound(d: &Path) -> Vec<(PathBuf, &'static str)> {
    let good = wav_bytes(d);
    let mut bad_fmt = good.clone();
    bad_fmt[22..24].copy_from_slice(&0u16.to_le_bytes()); // 0 channels
    vec![
        (
            write(d, "notes.txt", b"Some text.\nNo samples here.\n"),
            "Not a sound file",
        ),
        (write(d, "empty.txt", b""), "Not a sound file"),
        (write(d, "tiny", b"abc"), "Not a sound file"),
        (
            write(d, "blob.xyz", &random_bytes(5000)),
            "Not a sound file",
        ),
        (
            write(d, "clip.avi", b"RIFF\x10\x00\x00\x00AVI LIST0000junk"),
            "Not a sound file",
        ),
        (write(d, "cut.wav", &good[..30]), "Damaged WAV header"),
        (write(d, "badfmt.wav", &bad_fmt), "Damaged WAV header"),
        (write(d, "cut.raw", &good[..30]), "Damaged WAV header"),
        (
            write(d, "rec_48000SPS.txt", &random_bytes(800)),
            "Not a sound file",
        ),
    ]
}

/// Ok on a file that is not a sound file: nothing, the message, Use options on and prefilled
/// from the preview guess; the info box says what it is. Ok again opens with the options.
#[test]
fn ok_on_each_kind_of_not_sound_file_asks_then_opens_with_the_options() {
    let d = tmp("kinds");
    for (p, label) in not_sound(&d) {
        let name = p.display().to_string();
        let mut ex = with_preview(&p);
        if let Some((_, Ok(pd))) = ex.preview.shown() {
            let lines = pd.probe.express_lines();
            assert_eq!(lines[0], label, "{name}");
            assert_eq!(
                lines[1],
                format!("Data size = {}", std::fs::metadata(&p).unwrap().len()),
                "{name}"
            );
        }
        assert!(!ex.use_options, "{name}");
        assert_eq!(ex.choice(), None, "{name}: opened a guess");
        assert!(
            ex.use_options && ex.asks_options() && ex.focus_options,
            "{name}"
        );
        assert_eq!(ex.opts_for.as_deref(), Some(p.as_path()), "{name}");
        // The guess on show in the options is SA's default (or the rate from the name).
        let want_sr = if name.ends_with("48000SPS.txt") {
            48_000.0
        } else {
            8000.0
        };
        assert_eq!(ex.opts.sample_rate, want_sr, "{name}");
        // Ok again: opens with the options on show.
        ex.opts.sample_type = SampleType::U8;
        let Some(ExplorerAction::OpenData(q, f)) = ex.choice() else {
            panic!("{name}: second Ok did not open")
        };
        assert_eq!(q, p, "{name}");
        assert_eq!(f.sample_type, SampleType::U8, "{name}");
        assert_eq!(f.sample_rate, want_sr, "{name}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Before the preview arrived (Ok / Enter at once): the quick probe gives the same answer.
#[test]
fn ok_before_the_preview_arrived_asks_the_same_way() {
    let d = tmp("early");
    for (p, _) in not_sound(&d) {
        let name = p.display().to_string();
        let mut ex = without_preview(&p);
        assert!(ex.preview.shown().is_none());
        assert_eq!(ex.choice(), None, "{name}");
        assert!(ex.use_options && ex.asks_options(), "{name}");
        // The options are not claimed for the file until its guess is on show.
        assert_eq!(ex.opts_for, None, "{name}");
        // Ok again before the preview: still asks (the hidden guess is never opened).
        assert_eq!(ex.choice(), None, "{name}");
        // The preview arrives: the guess is put in the options; Ok opens with them.
        wait_preview(&mut ex, &p);
        assert_eq!(ex.opts_for.as_deref(), Some(p.as_path()), "{name}");
        assert!(
            matches!(ex.choice(), Some(ExplorerAction::OpenData(ref q, _)) if *q == p),
            "{name}"
        );
    }
    // A stale preview of another file counts as "not arrived".
    let a = write(&d, "a.txt", b"aaaa");
    let b = write(&d, "b.log", b"bbbb");
    let mut ex = with_preview(&a);
    ex.select(b.clone());
    assert_eq!(ex.choice(), None);
    assert!(ex.asks_options());
    let _ = std::fs::remove_dir_all(&d);
}

/// Files whose format is known open with Ok at once, without the message, with or without
/// the preview: WAV (any extension) by its header, raw extension / sidecar / file name with
/// type and rate as data with that format, SigMF by its metadata.
#[test]
fn ok_on_a_confirmed_file_opens_at_once() {
    let d = tmp("known");
    let good = wav_bytes(&d);
    let wav = write(&d, "ok.wav", &good);
    let wav_txt = write(&d, "ok.txt", &good);
    let wav_raw = write(&d, "wav.raw", &good);
    let raw = write(&d, "rec.raw", &random_bytes(4000));
    let cs16 = write(&d, "rec.cs16", &random_bytes(4000));
    let side = write(&d, "export.dump", &random_bytes(4000));
    let side_fmt = sa_io::RawFormat {
        sample_type: SampleType::F32,
        sample_rate: 12_000.0,
        ..Default::default()
    };
    sa_io::write_sidecar(&side, &side_fmt).unwrap();
    let named = write(
        &d,
        "gqrx_20250101_120000_145000000_2400000_fc.log",
        &random_bytes(4000),
    );
    let x: Vec<Complex32> = (0..1024).map(|i| Complex32::new(i as f32, 0.0)).collect();
    let meta = sa_io::sigmf::write_sigmf(
        &d.join("rec.sigmf-meta"),
        &Samples::Complex(x.into()),
        96_000.0,
        &Default::default(),
    )
    .unwrap();
    for preview in [false, true] {
        let ex_for = |p: &Path| {
            if preview {
                with_preview(p)
            } else {
                without_preview(p)
            }
        };
        let tag = if preview { "preview" } else { "quick probe" };
        for p in [&wav, &wav_txt, &wav_raw] {
            let mut ex = ex_for(p);
            assert_eq!(
                ex.choice(),
                Some(ExplorerAction::OpenHeader(p.clone())),
                "{tag}: {}",
                p.display()
            );
            assert!(!ex.asks_options() && !ex.use_options);
        }
        for (p, st, sr) in [
            (&raw, SampleType::I16, 8000.0),
            (&cs16, SampleType::I16, 8000.0),
            (&side, SampleType::F32, 12_000.0),
            (&named, SampleType::F32, 2.4e6),
        ] {
            let mut ex = ex_for(p);
            let Some(ExplorerAction::OpenData(q, f)) = ex.choice() else {
                panic!("{tag}: {} did not open", p.display())
            };
            assert_eq!(&q, p);
            assert_eq!((f.sample_type, f.sample_rate), (st, sr), "{}", p.display());
            assert!(!ex.asks_options() && !ex.use_options, "{}", p.display());
        }
        let mut ex = ex_for(&meta);
        assert!(
            matches!(ex.choice(), Some(ExplorerAction::OpenSigmf { .. })),
            "{tag}: SigMF"
        );
        assert!(!ex.asks_options());
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Use options set for one file, Ok on another one:
/// * another extension, not a sound file: asks (the other file's options are not used,
///   the hidden guess is not opened), then opens with its own guess on show;
/// * the same extension: the user's options are kept and used (a folder of one format);
/// * options taken from a WAV header never open a text file;
/// * a confirmed file opens with its own format.
#[test]
fn use_options_set_for_a_different_file() {
    let d = tmp("other");
    let a = write(&d, "a.txt", &random_bytes(4000));
    let b = write(&d, "b.log", &random_bytes(4000));
    let c = write(&d, "c.txt", &random_bytes(4000));
    let cs16 = write(&d, "rec.cs16", &random_bytes(4000));
    let wav = write(&d, "ok.wav", &wav_bytes(&d));

    // The user's options for a.txt: u8, 11025 Hz.
    let user = |ex: &mut Explorer| {
        ex.use_options = true;
        ex.opts.sample_type = SampleType::U8;
        ex.opts.sample_rate = 11_025.0;
    };
    let mut ex = with_preview(&a);
    assert_eq!(ex.choice(), None);
    user(&mut ex);
    // b.log (another extension) before its preview: asks, does not open with a's options.
    ex.select(b.clone());
    assert_eq!(ex.choice(), None);
    assert!(ex.asks_options());
    wait_preview(&mut ex, &b);
    assert_eq!(ex.opts_for.as_deref(), Some(b.as_path()));
    assert_eq!(ex.opts.sample_type, SampleType::I16, "b's own guess");
    let Some(ExplorerAction::OpenData(q, f)) = ex.choice() else {
        panic!()
    };
    assert_eq!(q, b);
    assert_eq!((f.sample_type, f.sample_rate), (SampleType::I16, 8000.0));

    // c.txt (same extension as a.txt): the user's options are kept, before and after the
    // preview.
    let mut ex = with_preview(&a);
    let _ = ex.choice();
    user(&mut ex);
    ex.select(c.clone());
    let Some(ExplorerAction::OpenData(q, f)) = ex.choice() else {
        panic!("same extension, user's options")
    };
    assert_eq!(q, c);
    assert_eq!((f.sample_type, f.sample_rate), (SampleType::U8, 11_025.0));
    wait_preview(&mut ex, &c);
    let Some(ExplorerAction::OpenData(_, f)) = ex.choice() else {
        panic!()
    };
    assert_eq!((f.sample_type, f.sample_rate), (SampleType::U8, 11_025.0));

    // Options prefilled from a WAV header, then Ok on a text file: asks.
    let mut ex = with_preview(&wav);
    ex.use_options = true;
    assert!(ex.opts_from_wav);
    ex.select(a.clone());
    assert_eq!(ex.choice(), None);
    assert!(ex.asks_options());

    // Options for a text file, Ok on a confirmed .cs16: opens with the .cs16's own format.
    let mut ex = with_preview(&a);
    let _ = ex.choice();
    user(&mut ex);
    ex.select(cs16.clone());
    assert!(!ex.asks_options(), "the message belongs to a.txt");
    let Some(ExplorerAction::OpenData(q, f)) = ex.choice() else {
        panic!()
    };
    assert_eq!(q, cs16);
    assert!(f.interleaved_iq && f.sample_type == SampleType::I16);
    let _ = std::fs::remove_dir_all(&d);
}

/// `ask_options` without a selection does nothing; the message follows the selection.
#[test]
fn ask_options_follows_the_selection() {
    let d = tmp("sel");
    let mut ex = Explorer::new(false);
    ex.ask_options();
    assert!(!ex.use_options && !ex.asks_options());
    let a = write(&d, "a.txt", b"text");
    let w = write(&d, "ok.wav", &wav_bytes(&d));
    ex.selected = Some(a.clone());
    ex.ask_options();
    assert!(ex.asks_options());
    ex.select(w.clone());
    assert!(!ex.asks_options());
    let _ = std::fs::remove_dir_all(&d);
}

/// Each preview of a not-sound file is labelled as a guess, and the guess is drawn.
#[test]
fn preview_of_a_not_sound_file_is_a_labelled_guess() {
    let d = tmp("guess");
    let p = write(&d, "blob.xyz", &random_bytes(20_000));
    let ex = with_preview(&p);
    let Some((_, Ok(pd))) = ex.preview.shown() else {
        panic!("no preview")
    };
    assert!(pd.preview.is_some());
    assert!(pd.probe.format_line().contains("preview guess"));
    assert_eq!(pd.format, Some(sa_io::RawFormat::default()));
    // The empty file's preview does not fail the explorer (no panic, a result is shown).
    let e = write(&d, "empty.txt", b"");
    let ex = with_preview(&e);
    assert!(ex.preview.shown().is_some());
    let _ = std::fs::remove_dir_all(&d);
}
