//! U-18: "Load full file" of the Open a segment dialog, on the whole application in a
//! headless egui context (the dialog is driven through its real widgets, as in the U-7
//! tests), and whole-file loads of files over [`sa_io::LARGE_FILE_BYTES`] (WAV, raw, SigMF).
//! Large files are sparse (Unix only; nothing big is written to disk). Each whole load of a
//! large file decodes ~300 MB.
//!
//! * The check box is off when the dialog opens; ticked, it disables the segment controls
//!   and Open loads the whole file as a plain document (no segment in the title or source).
//! * A file whose decoded size is over the budget shows the memory warning.
//! * A large file loaded whole: Save Session → restore and History ▸ Reopen read the whole
//!   file again without asking for a segment.
//! * The loader reads WAV / raw / SigMF files over 300 MB whole when asked (`Whole`), asks
//!   for a segment otherwise (`Auto`), and a whole load is cancellable.

use super::u7_tests::{app, button_enabled, click_at, click_button, find, has_label, pump, tmp};
use super::*;
use crate::loader::{JobResult, LoadOptions, LoadSource, SegmentAsk};
use sa_core::Complex32;
use std::io::{Seek, SeekFrom, Write};

/// Frames of the large cf32 recording: 8 bytes each, 300 MB + 8 bytes of data, 300 MB in
/// memory.
pub(super) const BIG_FRAMES: u64 = 37_500_001;
/// The last frame of the large recordings (written; the rest of the file is a hole).
pub(super) const TAIL: (f32, f32) = (0.5, -0.25);

/// A sparse file of `len` bytes with `head` at its start and `tail` at its end.
pub(super) fn sparse(p: &std::path::Path, head: &[u8], len: u64, tail: &[u8]) {
    let mut f = std::fs::File::create(p).unwrap();
    f.write_all(head).unwrap();
    f.set_len(len).unwrap();
    f.seek(SeekFrom::Start(len - tail.len() as u64)).unwrap();
    f.write_all(tail).unwrap();
}

pub(super) fn tail_cf32() -> Vec<u8> {
    let mut b = TAIL.0.to_le_bytes().to_vec();
    b.extend(TAIL.1.to_le_bytes());
    b
}

pub(super) fn cf32() -> RawFormat {
    RawFormat {
        sample_type: SampleType::F32,
        interleaved_iq: true,
        sample_rate: 8000.0,
        ..RawFormat::default()
    }
}

/// A sparse cf32 recording of `BIG_FRAMES` frames, the last one `TAIL`.
pub(super) fn big_cf32(p: &std::path::Path) {
    sparse(p, &[], BIG_FRAMES * 8, &tail_cf32());
}

/// Held by the tests that decode ~300 MB, so their large phases never overlap.
pub(super) fn heavy() -> std::sync::MutexGuard<'static, ()> {
    static HEAVY: std::sync::Mutex<()> = std::sync::Mutex::new(());
    HEAVY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Tick the "Load full file" check box (a real click on it).
pub(super) fn tick_full(a: &mut SaApp) {
    let upd = super::u7_tests::tree(a);
    let (c, _, enabled) = find(&upd, egui::accesskit::Role::CheckBox, "Load full file")
        .unwrap_or_else(|| panic!("no check box: {:?}", super::u7_tests::labels(&upd)));
    assert!(enabled);
    click_at(a, c);
}

/// Small file through Segment…: the box is off; ticked, Start / Previous / Next / End are
/// disabled and Open loads the whole file (no segment); unticked, the segment is back.
#[test]
fn load_full_file_disables_the_segment_and_opens_whole() {
    let d = tmp("u18-small");
    let small = d.join("small.wav");
    let x: sa_core::Samples = (0..8000)
        .map(|i| (i as f32 * 0.1).sin() * 0.5)
        .collect::<Vec<_>>()
        .into();
    sa_io::write_wav_file(&small, &x, 8000.0, sa_io::WavSampleFormat::Float32).unwrap();
    let mut a = app();
    a.open_wav_with(
        small.clone(),
        LoadOptions::default().with_segment(SegmentAsk::Ask),
    );
    pump(&mut a, "dialog", |a| a.segment_dialogs.len() == 1);
    assert!(!a.segment_dialogs[0].pick.full, "off when the dialog opens");
    assert!(has_label(&mut a, "Load full file"));
    a.segment_dialogs[0].pick.set_duration_secs(0.25);
    assert!(button_enabled(&mut a, "Next"));
    tick_full(&mut a);
    assert!(a.segment_dialogs[0].pick.full, "the click ticks the box");
    for b in ["Start", "Previous", "Next", "End"] {
        assert!(!button_enabled(&mut a, b), "{b} disabled by Load full file");
    }
    assert!(has_label(
        &mut a,
        "Whole file: file 32.0 kB, in memory 32.0 kB"
    ));
    assert!(!has_label(&mut a, "Needs "), "no warning for a small file");
    // Unticked: the segment controls are back.
    tick_full(&mut a);
    assert!(!a.segment_dialogs[0].pick.full);
    assert!(button_enabled(&mut a, "Next"));
    tick_full(&mut a);
    click_button(&mut a, "Open");
    assert!(a.segment_dialogs.is_empty());
    pump(&mut a, "whole", |a| a.graph.len() == 1);
    assert!(a.errors.is_empty(), "{:?}", a.errors);
    let n = a.graph.get(*a.graph.ids().last().unwrap()).unwrap();
    assert_eq!(n.title, "small.wav", "no segment in the title");
    assert_eq!(n.signal.samples, x);
    assert_eq!(a.history.sources[0].segment, None);
    // Segment… again: the box is off again (not remembered).
    a.open_wav_with(small, LoadOptions::default().with_segment(SegmentAsk::Ask));
    pump(&mut a, "dialog again", |a| a.segment_dialogs.len() == 1);
    assert!(!a.segment_dialogs[0].pick.full);
    let _ = std::fs::remove_dir_all(&d);
}

/// A cu8 file of 800 MB (3.2 GB decoded): the memory read-out next to the box; ticked, the
/// warning line (the strong one only on a computer with less memory).
#[test]
fn memory_warning_is_shown() {
    let d = tmp("u18-warn");
    let p = d.join("huge.cu8");
    sparse(&p, &[], 800_000_000, &[128, 128]);
    let mut a = app();
    let fmt = RawFormat {
        sample_type: SampleType::U8,
        interleaved_iq: true,
        sample_rate: 2.4e6,
        ..RawFormat::default()
    };
    a.start_load(p, LoadSource::Raw(fmt));
    pump(&mut a, "dialog", |a| a.segment_dialogs.len() == 1);
    assert!(has_label(&mut a, "3.20 GB in memory"));
    assert!(has_label(&mut a, "only a segment is read"));
    assert!(
        !has_label(&mut a, "Needs "),
        "no warning before the box is ticked"
    );
    tick_full(&mut a);
    assert!(has_label(&mut a, "it is read whole"));
    // The dialog picks up the physical memory once the background read is done.
    crate::segment_dialog::warm_physical_memory();
    let known = sa_analysis::ops::physical_memory();
    let t0 = std::time::Instant::now();
    while known.is_some() && a.segment_dialogs[0].physical.is_none() {
        assert!(t0.elapsed().as_secs() < 30, "physical memory never arrived");
        super::u7_tests::tree(&mut a);
    }
    assert_eq!(a.segment_dialogs[0].physical, known);
    let strong = known.is_some_and(|m| crate::segment_dialog::comfortable(m) < 3_200_000_000);
    if strong {
        assert!(has_label(
            &mut a,
            "more than this computer can comfortably hold"
        ));
    } else {
        assert!(has_label(
            &mut a,
            "Needs 3.20 GB of memory; the program may become slow or run out of memory."
        ));
    }
    // A tiny computer: the strong warning, and Open stays enabled.
    a.segment_dialogs[0].physical = Some(1_000_000_000);
    assert!(has_label(
        &mut a,
        "Needs 3.20 GB of memory, more than this computer can comfortably hold (1.00 GB in total)"
    ));
    assert!(button_enabled(&mut a, "Open"));
    click_button(&mut a, "Cancel");
    assert!(a.segment_dialogs.is_empty() && a.graph.is_empty());
    let _ = std::fs::remove_dir_all(&d);
}

/// A raw file over 300 MB loaded whole through the dialog is a plain document of all its
/// frames; Save Session → restore and History ▸ Reopen read the whole file again and never
/// ask for a segment.
#[test]
fn large_file_loaded_whole_session_and_reopen() {
    let _heavy = heavy();
    let d = tmp("u18-big");
    let p = d.join("big.cf32");
    big_cf32(&p);
    let file = d.join("s.sasession");
    {
        let mut a = app();
        a.start_load(p.clone(), LoadSource::Raw(cf32()));
        pump(&mut a, "dialog", |a| a.segment_dialogs.len() == 1);
        assert!(a.segment_dialogs[0].pick.extent.is_large());
        assert!(has_label(&mut a, "300.0 MB in memory"));
        tick_full(&mut a);
        assert!(!has_label(&mut a, "Needs "), "300 MB: within the budget");
        click_button(&mut a, "Open");
        pump(&mut a, "whole", |a| a.graph.len() == 1);
        assert!(a.errors.is_empty(), "{:?}", a.errors);
        let root = *a.graph.ids().last().unwrap();
        let check = |a: &SaApp| {
            let n = a.graph.get(root).unwrap();
            assert_eq!(n.title, "big.cf32");
            let s = n.signal.samples.as_complex().unwrap();
            assert_eq!(s.len() as u64, BIG_FRAMES);
            assert_eq!(s[s.len() - 1], sa_core::Complex32::new(TAIL.0, TAIL.1));
            assert_eq!(a.history.sources[0].segment, None);
            assert!(a.segment_dialogs.is_empty(), "never asks again");
        };
        check(&a);
        assert!(!a.views[&root].details.iter().any(|(k, _)| k == "Segment"));
        save(&mut a, &file);
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(!text.contains("\"segment\""), "{text}");
        // Reopen from the history after the kept copy is dropped: the whole file again.
        a.close_docs(&[root], Some("close".into()));
        a.history.closed.get_mut(&root).unwrap().kept = None;
        let e = crate::history::UndoEntry::Created {
            docs: vec![root],
            label: "reopen".into(),
        };
        assert!(a.reopen_step(vec![root], e, crate::history::StepDir::New));
        pump(&mut a, "reopen", |a| a.graph.contains(root));
        assert!(a.errors.is_empty(), "{:?}", a.errors);
        check(&a);
    }
    // The session of the whole file restores it whole, without the dialog.
    let mut b = app();
    b.open_session(file);
    pump(&mut b, "restore", |b| b.graph.len() == 1);
    assert!(b.errors.is_empty(), "{:?}", b.errors);
    assert!(b.segment_dialogs.is_empty(), "no segment dialog on restore");
    let n = b.graph.get(*b.graph.ids().last().unwrap()).unwrap();
    assert_eq!(n.title, "big.cf32");
    assert_eq!(n.signal.samples.len() as u64, BIG_FRAMES);
    assert_eq!(b.history.sources[0].segment, None);
    drop(b);
    let _ = std::fs::remove_dir_all(&d);
}

pub(super) fn save(a: &mut SaApp, path: &std::path::Path) {
    a.save_session(path.to_path_buf());
    pump(a, "save", |_| path.exists());
    assert!(a.errors.is_empty(), "{:?}", a.errors);
}

/// Run the loader on `path` with `ask`; `cancel`: the job is stopped before it starts.
pub(super) fn run(
    path: &std::path::Path,
    source: LoadSource,
    ask: SegmentAsk,
    cancel: bool,
) -> sa_jobs::JobOutcome<crate::loader::JobValue> {
    let p = path.to_path_buf();
    sa_jobs::spawn("load", move |ctx| {
        if cancel {
            ctx.cancel_token().cancel();
        }
        crate::loader::load_with(p, source, LoadOptions::default().with_segment(ask), ctx)
    })
    .join()
    .expect("outcome")
}

/// Check that the large file asks for a segment by default, loads whole with `Whole` (all
/// frames, the last one `last`, no segment) and that a whole load is cancellable.
pub(super) fn whole_and_cancel(
    path: &std::path::Path,
    source: LoadSource,
    frames: u64,
    last: Complex32,
) {
    let what = path.display();
    let sa_jobs::JobOutcome::Done(Ok(JobResult::NeedsSegment { extent, .. })) =
        run(path, source, SegmentAsk::Auto, false)
    else {
        panic!("{what}: a large file asks for a segment by default");
    };
    assert!(extent.is_large(), "{what}");
    assert_eq!(extent.frames, frames, "{what}");
    let sa_jobs::JobOutcome::Done(Ok(JobResult::Loaded(l))) =
        run(path, source, SegmentAsk::Whole, false)
    else {
        panic!("{what}: whole load failed");
    };
    assert_eq!(l.signal.samples.len() as u64, frames, "{what}");
    let got = match l.signal.samples.as_complex() {
        Some(c) => c[c.len() - 1],
        None => Complex32::new(
            l.signal.samples.as_real().unwrap()[frames as usize - 1],
            0.0,
        ),
    };
    assert_eq!(got, last, "{what}");
    let src = l.source.as_ref().unwrap();
    assert_eq!(src.segment, None, "{what}");
    assert!(l.op.params.get("segment").is_none(), "{what}");
    drop(l);
    assert!(
        matches!(
            run(path, source, SegmentAsk::Whole, true),
            sa_jobs::JobOutcome::Cancelled
        ),
        "{what}: a whole load is cancellable"
    );
}

/// The loader reads WAV, raw and SigMF files over 300 MB whole when asked; it never forces a
/// segment or refuses. One test so the ~300 MB loads run one after the other.
#[test]
fn loader_reads_large_files_whole() {
    let _heavy = heavy();
    let d = tmp("u18-loader");
    // Raw cf32.
    let raw = d.join("big.cf32");
    big_cf32(&raw);
    whole_and_cancel(
        &raw,
        LoadSource::Raw(cf32()),
        BIG_FRAMES,
        Complex32::new(TAIL.0, TAIL.1),
    );
    let _ = std::fs::remove_file(&raw);
    // Mono float WAV with 300 MB + 4 bytes of data.
    let frames: u64 = 75_000_001;
    let data = frames * 4;
    let wav = d.join("big.wav");
    let mut h = b"RIFF".to_vec();
    h.extend(((36 + data) as u32).to_le_bytes());
    h.extend(b"WAVEfmt ");
    h.extend(16u32.to_le_bytes());
    h.extend(3u16.to_le_bytes());
    h.extend(1u16.to_le_bytes());
    h.extend(48_000u32.to_le_bytes());
    h.extend((48_000u32 * 4).to_le_bytes());
    h.extend(4u16.to_le_bytes());
    h.extend(32u16.to_le_bytes());
    h.extend(b"data");
    h.extend((data as u32).to_le_bytes());
    sparse(&wav, &h, 44 + data, &0.75f32.to_le_bytes());
    whole_and_cancel(
        &wav,
        LoadSource::Wav(ChannelSelection::LEFT),
        frames,
        Complex32::new(0.75, 0.0),
    );
    let _ = std::fs::remove_file(&wav);
    // SigMF pair, cf32_le.
    let meta = d.join("big.sigmf-meta");
    std::fs::write(
        &meta,
        r#"{"global": {"core:datatype": "cf32_le", "core:sample_rate": 8000,
            "core:version": "1.0.0"}, "captures": [{"core:sample_start": 0}]}"#,
    )
    .unwrap();
    big_cf32(&meta.with_extension("sigmf-data"));
    whole_and_cancel(
        &meta,
        LoadSource::Sigmf {
            recording: 0,
            channel: 0,
        },
        BIG_FRAMES,
        Complex32::new(TAIL.0, TAIL.1),
    );
    let _ = std::fs::remove_dir_all(&d);
}
