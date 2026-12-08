//! U-18 tester suite: "Load full file" of the Open a segment dialog, driven through the real
//! widgets of the whole application in a headless egui context, and whole loads of large
//! sparse files (Unix only; nothing big is written to disk).
//!
//! * Ticked, the Start / Duration fields, Start / Previous / Next / End and the bar do not
//!   change the segment (clicks and drags on them are ignored); unticked, the previous segment
//!   is back and Open reads exactly it.
//! * The memory read-out and the warnings at the decoded budget (exactly 600 MB: none; one
//!   frame more: the orange one), the strong one on a file far over the physical memory; Open
//!   stays enabled.
//! * Whole loads over [`sa_io::LARGE_FILE_BYTES`]: a stereo WAV as I/Q through the dialog
//!   (then Undo of its close replays it whole: it is too large to be kept), a single channel of
//!   a 3-channel WAV, raw cu8 / cs16 of multi-channel I/Q (pair K), SigMF with headers inside
//!   the data between captures, a raw file with odd trailing bytes; a file of exactly 300 MB
//!   opens whole without the dialog; a whole load cancelled mid-way returns `Cancelled`.
//! * A session with a segment document and a whole document of the same file restores both as
//!   they were; Segment… of the Open file explorer with the box ticked opens the whole file.

use super::u7_tests::{
    app, button_enabled, click_at, click_button, find, frame_ev, has_label, labels, pump, tmp, tree,
};
use super::u18_tests::{
    BIG_FRAMES, TAIL, big_cf32, cf32, heavy, run, save, sparse, tail_cf32, tick_full,
    whole_and_cancel,
};
use super::*;
use crate::loader::{JobResult, LoadOptions, LoadSource, SegmentAsk};
use egui::accesskit::Role;
use sa_core::Complex32;
use sa_io::Segment;

/// A small float WAV of 8000 samples at 8 kHz (1 s).
fn small_wav(p: &std::path::Path) -> sa_core::Samples {
    let x: sa_core::Samples = (0..8000)
        .map(|i| (i as f32 * 0.013).sin() * 0.7)
        .collect::<Vec<_>>()
        .into();
    sa_io::write_wav_file(p, &x, 8000.0, sa_io::WavSampleFormat::Float32).unwrap();
    x
}

/// Press at `a`, move to each of `path` (one frame each), release at the last point.
fn drag(app: &mut SaApp, a: egui::Pos2, path: &[egui::Pos2]) {
    let btn = |pos, pressed| egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: Default::default(),
    };
    frame_ev(app, vec![egui::Event::PointerMoved(a)]);
    frame_ev(app, vec![btn(a, true)]);
    for &p in path {
        frame_ev(app, vec![egui::Event::PointerMoved(p)]);
    }
    let end = *path.last().unwrap_or(&a);
    frame_ev(app, vec![btn(end, false)]);
    frame_ev(app, vec![]);
}

/// Enabled state of every Start / Duration field (DragValue, AccessKit spin buttons) of the
/// dialog, with their centres.
fn fields(app: &mut SaApp) -> Vec<(egui::Pos2, bool)> {
    let upd = tree(app);
    upd.nodes
        .iter()
        .filter(|(_, n)| n.role() == Role::SpinButton)
        .filter_map(|(_, n)| {
            let b = n.bounds()?;
            Some((
                egui::pos2(((b.x0 + b.x1) / 2.0) as f32, ((b.y0 + b.y1) / 2.0) as f32),
                !n.is_disabled(),
            ))
        })
        .collect()
}

/// A point at the fraction `f` of the bar of the whole file (between the Start button and
/// the read-out of the file's total duration `total` under the bar), as in the U-7 tests.
fn bar_point(app: &mut SaApp, total: &str, f: f32) -> egui::Pos2 {
    let upd = tree(app);
    let t = upd
        .nodes
        .iter()
        .filter(|(_, n)| n.label().or(n.value()) == Some(total))
        .filter_map(|(_, n)| n.bounds())
        .next()
        .unwrap_or_else(|| panic!("no total read-out {total}: {:?}", labels(&upd)));
    let (_, startb, _) = find(&upd, Role::Button, "Start").unwrap();
    let y = (startb.bottom() + t.y0 as f32) / 2.0;
    let (left, right) = (startb.left(), t.x1 as f32);
    egui::pos2(left + f * (right - left), y)
}

/// Ticked, nothing in the segment part of the dialog changes the segment: the fields are
/// disabled (a drag on them does nothing), Start / Previous / Next / End are disabled (a click
/// on them does nothing), a click and a drag on the bar do nothing. Unticked, the segment
/// chosen before is back and Open reads exactly that segment.
#[test]
fn ticked_box_freezes_fields_buttons_and_bar() {
    let d = tmp("u18t-freeze");
    let small = d.join("small.wav");
    let x = small_wav(&small);
    let mut a = app();
    a.open_wav_with(
        small.clone(),
        LoadOptions::default().with_segment(SegmentAsk::Ask),
    );
    pump(&mut a, "dialog", |a| a.segment_dialogs.len() == 1);
    assert!(!a.segment_dialogs[0].pick.full, "off when the dialog opens");
    a.segment_dialogs[0].pick.set_duration_secs(0.1);
    a.segment_dialogs[0].pick.set_start_secs(0.4);
    let before = a.segment_dialogs[0].pick.seg;
    assert_eq!(before, Segment::new(3200, 800));
    // Unticked: the fields and the bar work (sanity of the positions used below).
    let f = fields(&mut a);
    assert_eq!(f.len(), 2, "Start and Duration fields");
    assert!(f.iter().all(|(_, e)| *e), "fields enabled when unticked");
    let p = bar_point(&mut a, "00:00:01.000", 0.75);
    click_at(&mut a, p);
    assert_ne!(
        a.segment_dialogs[0].pick.seg, before,
        "the bar moves the segment when unticked"
    );
    a.segment_dialogs[0].pick.seg = before;

    tick_full(&mut a);
    assert!(a.segment_dialogs[0].pick.full);
    let f = fields(&mut a);
    assert_eq!(f.len(), 2);
    assert!(
        f.iter().all(|(_, e)| !*e),
        "Start / Duration disabled: {f:?}"
    );
    // Drag on each field (a DragValue changes with a horizontal drag).
    for (c, _) in f {
        drag(
            &mut a,
            c,
            &[c + egui::vec2(40.0, 0.0), c + egui::vec2(120.0, 0.0)],
        );
        assert_eq!(a.segment_dialogs[0].pick.seg, before, "field drag ignored");
    }
    // Clicks on the disabled buttons.
    let upd = tree(&mut a);
    for b in ["Start", "Previous", "Next", "End"] {
        let (c, _, enabled) = find(&upd, Role::Button, b).unwrap();
        assert!(!enabled, "{b} disabled");
        click_at(&mut a, c);
        assert_eq!(a.segment_dialogs[0].pick.seg, before, "{b} click ignored");
    }
    // Click and drag on the bar.
    for f in [0.05, 0.5, 0.95] {
        let p = bar_point(&mut a, "00:00:01.000", f);
        click_at(&mut a, p);
        assert_eq!(a.segment_dialogs[0].pick.seg, before, "bar click ignored");
    }
    let p0 = bar_point(&mut a, "00:00:01.000", 0.1);
    let p1 = bar_point(&mut a, "00:00:01.000", 0.5);
    let p2 = bar_point(&mut a, "00:00:01.000", 0.9);
    drag(&mut a, p0, &[p1, p2]);
    assert_eq!(a.segment_dialogs[0].pick.seg, before, "bar drag ignored");
    assert!(a.segment_dialogs[0].pick.full, "still ticked");
    assert_eq!(a.segment_dialogs[0].pick.chosen(), None);

    // Unticked: the earlier segment is back and is what Open reads.
    tick_full(&mut a);
    assert!(!a.segment_dialogs[0].pick.full);
    assert_eq!(a.segment_dialogs[0].pick.chosen(), Some(before));
    assert!(fields(&mut a).iter().all(|(_, e)| *e), "fields back");
    click_button(&mut a, "Open");
    pump(&mut a, "segment", |a| a.graph.len() == 1);
    assert!(a.errors.is_empty(), "{:?}", a.errors);
    let n = a.graph.get(*a.graph.ids().last().unwrap()).unwrap();
    assert_eq!(n.title, "small.wav [00:00:00.400 + 00:00:00.100]");
    let want: Vec<f32> = x.as_real().unwrap()[3200..4000].to_vec();
    assert_eq!(n.signal.samples.as_real().unwrap(), &want[..]);
    assert_eq!(a.history.sources[0].segment, Some(before));
    let _ = std::fs::remove_dir_all(&d);
}

/// The warnings at the decoded budget (cf32: 8 bytes per frame in the file and in memory):
/// exactly 600 MB decoded has no warning, one frame more has the orange one; a sparse 100 GB
/// cu8 file (400 GB decoded) has the strong one on any computer whose memory is known. Open
/// stays enabled; Cancel loads nothing.
#[test]
fn memory_warning_boundaries_and_huge_file() {
    let d = tmp("u18t-warn");
    for (data, warn) in [(600_000_000u64, false), (600_000_008, true)] {
        let p = d.join(format!("b{data}.cf32"));
        sparse(&p, &[], data, &tail_cf32());
        let mut a = app();
        a.start_load(p, LoadSource::Raw(cf32()));
        pump(&mut a, "dialog", |a| a.segment_dialogs.len() == 1);
        assert_eq!(a.segment_dialogs[0].pick.full_mem_bytes(), data);
        assert!(has_label(&mut a, "600.0 MB in memory"));
        tick_full(&mut a);
        assert!(has_label(
            &mut a,
            "Whole file: file 600.0 MB, in memory 600.0 MB"
        ));
        // The strong warning cannot apply to 600 MB on a computer with > 800 MB.
        let phys = sa_analysis::ops::physical_memory();
        assert!(phys.is_none_or(|m| m > 1 << 30));
        assert_eq!(
            has_label(
                &mut a,
                "Needs 600.0 MB of memory; the program may become slow or run out of memory."
            ),
            warn,
            "{data} bytes decoded"
        );
        assert!(!has_label(&mut a, "comfortably hold"));
        assert!(button_enabled(&mut a, "Open"));
        click_button(&mut a, "Cancel");
        assert!(a.segment_dialogs.is_empty() && a.graph.is_empty());
        a.poll_jobs();
        assert!(a.jobs.is_empty() && a.errors.is_empty(), "{:?}", a.errors);
    }
    // 100 GB of cu8: 400 GB decoded.
    let p = d.join("huge.cu8");
    sparse(&p, &[], 100_000_000_000, &[1, 2]);
    let mut a = app();
    let fmt = RawFormat {
        sample_type: SampleType::U8,
        interleaved_iq: true,
        sample_rate: 2.4e6,
        ..RawFormat::default()
    };
    a.start_load(p, LoadSource::Raw(fmt));
    pump(&mut a, "dialog", |a| a.segment_dialogs.len() == 1);
    assert!(has_label(&mut a, "400.00 GB in memory"));
    tick_full(&mut a);
    crate::segment_dialog::warm_physical_memory();
    let known = sa_analysis::ops::physical_memory();
    let t0 = std::time::Instant::now();
    while known.is_some() && a.segment_dialogs[0].physical.is_none() {
        assert!(t0.elapsed().as_secs() < 30, "physical memory never arrived");
        tree(&mut a);
    }
    if cfg!(any(target_os = "macos", target_os = "linux")) {
        assert!(known.is_some(), "physical memory is found on macOS / Linux");
    }
    if known.is_some() {
        assert!(
            has_label(
                &mut a,
                "Needs 400.00 GB of memory, more than this computer can comfortably hold"
            ),
            "{:?}",
            labels(&tree(&mut a))
        );
        assert!(!has_label(&mut a, "the program may become slow"));
    }
    assert!(button_enabled(&mut a, "Open"), "Open stays enabled");
    // Unticked again: the warnings go, the segment note is back.
    tick_full(&mut a);
    assert!(!has_label(&mut a, "Needs "));
    assert!(has_label(&mut a, "only a segment is read"));
    click_button(&mut a, "Cancel");
    assert!(a.graph.is_empty());
    let _ = std::fs::remove_dir_all(&d);
}

/// The header of a PCM / float WAV with `channels`, `bits`, `data` bytes of data.
fn wav_header(channels: u16, bits: u16, float: bool, sr: u32, data: u64) -> Vec<u8> {
    let ba = channels * bits / 8;
    let mut h = b"RIFF".to_vec();
    h.extend(((36 + data) as u32).to_le_bytes());
    h.extend(b"WAVEfmt ");
    h.extend(16u32.to_le_bytes());
    h.extend((if float { 3u16 } else { 1u16 }).to_le_bytes());
    h.extend(channels.to_le_bytes());
    h.extend(sr.to_le_bytes());
    h.extend((sr * u32::from(ba)).to_le_bytes());
    h.extend(ba.to_le_bytes());
    h.extend(bits.to_le_bytes());
    h.extend(b"data");
    h.extend((data as u32).to_le_bytes());
    h
}

/// A stereo float WAV over 300 MB read as I/Q through the dialog with the box ticked: a plain
/// document of all frames (last frame exact, no segment in the title, Info, op record or
/// source). It is too large to be kept for Undo (over `KEEP_MAX_BYTES`), so Undo of its
/// close reads the whole file again, without the dialog.
#[test]
fn large_stereo_wav_iq_whole_then_undo_close() {
    let _heavy = heavy();
    let d = tmp("u18t-stereo");
    let p = d.join("big_iq.wav");
    // 37 500 001 frames of 8 bytes: 300 MB + 8 of data, 300 MB in memory.
    let frames = BIG_FRAMES;
    let data = frames * 8;
    let mut tail = 0.375f32.to_le_bytes().to_vec();
    tail.extend((-0.625f32).to_le_bytes());
    sparse(&p, &wav_header(2, 32, true, 96_000, data), 44 + data, &tail);
    let last = Complex32::new(0.375, -0.625);
    let mut a = app();
    a.start_load(p.clone(), LoadSource::Wav(ChannelSelection::IQ));
    pump(&mut a, "dialog", |a| a.segment_dialogs.len() == 1);
    assert!(a.segment_dialogs[0].pick.extent.is_large());
    assert_eq!(a.segment_dialogs[0].pick.extent.frames, frames);
    assert!(has_label(&mut a, "300.0 MB in memory"));
    tick_full(&mut a);
    click_button(&mut a, "Open");
    pump(&mut a, "whole", |a| a.graph.len() == 1);
    assert!(a.errors.is_empty(), "{:?}", a.errors);
    let root = *a.graph.ids().last().unwrap();
    let check = |a: &SaApp| {
        let n = a.graph.get(root).unwrap();
        // The I/Q selection is named; no segment part ("[start + duration]").
        assert_eq!(n.title, "big_iq.wav, I/Q (L/R)");
        let s = n.signal.samples.as_complex().expect("I/Q");
        assert_eq!(s.len() as u64, frames);
        assert_eq!(s[s.len() - 1], last);
        assert_eq!(s[0], Complex32::new(0.0, 0.0));
        assert_eq!(n.signal.info.sample_rate, 96_000.0);
        assert!(n.op.params.get("segment").is_none(), "{:?}", n.op.params);
        assert!(
            !a.views[&root]
                .details
                .iter()
                .any(|(k, _)| k.starts_with("Segment")),
            "{:?}",
            a.views[&root].details
        );
        assert_eq!(a.history.sources[0].segment, None);
        assert!(a.segment_dialogs.is_empty(), "never asks again");
    };
    check(&a);
    // Close (one undo step), then Undo: replayed from the file.
    a.close_docs(&[root], Some("close".into()));
    assert!(!a.graph.contains(root));
    assert!(
        a.history.closed[&root].kept.is_none(),
        "300 MB is over the keep limit: Undo has to read the file"
    );
    assert!(a.undo());
    pump(&mut a, "undo close", |a| a.graph.contains(root));
    assert!(a.errors.is_empty(), "{:?}", a.errors);
    check(&a);
    drop(a);
    let _ = std::fs::remove_dir_all(&d);
}

/// The loader reads whole, with the last frame exact, a single channel of a 3-channel WAV,
/// raw cu8 and cs16 multi-channel I/Q (a pair K other than the first), SigMF with headers
/// inside the data between captures, and a raw file with odd trailing bytes; each asks for a
/// segment by default and is cancellable. A file of exactly 300 MB of data opens whole
/// without asking; one frame more asks.
#[test]
fn loader_whole_more_layouts() {
    let _heavy = heavy();
    let d = tmp("u18t-layouts");

    // WAV, 3 channels of i16, channel 3: 50 000 001 frames, 300 MB + 6 of data, 200 MB decoded.
    {
        let frames = 50_000_001u64;
        let data = frames * 6;
        let p = d.join("three.wav");
        let tail: Vec<u8> = [1000i16, -2000, 12345]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        sparse(
            &p,
            &wav_header(3, 16, false, 48_000, data),
            44 + data,
            &tail,
        );
        whole_and_cancel(
            &p,
            LoadSource::Wav(ChannelSelection::Single(2)),
            frames,
            Complex32::new(12345.0 / 32768.0, 0.0),
        );
        let _ = std::fs::remove_file(&p);
    }
    // Raw cu8, 4 I/Q channels per frame (8 bytes), channel 4: 300 MB + 8, 300 MB decoded.
    {
        let p = d.join("four.cu8");
        sparse(&p, &[], BIG_FRAMES * 8, &[0, 1, 2, 3, 4, 5, 200, 7]);
        let fmt = RawFormat {
            sample_type: SampleType::U8,
            interleaved_iq: true,
            sample_rate: 2.4e6,
            channels: 4,
            channel: 3,
            ..RawFormat::default()
        };
        whole_and_cancel(
            &p,
            LoadSource::Raw(fmt),
            BIG_FRAMES,
            Complex32::new((200.0 - 128.0) / 128.0, (7.0 - 128.0) / 128.0),
        );
        let _ = std::fs::remove_file(&p);
    }
    // Raw cs16 big-endian, 2 I/Q channels per frame, channel 2, after a 5-byte data start.
    {
        let p = d.join("two.cs16");
        let mut tail = Vec::new();
        for v in [111i16, 222, -32768, 32767] {
            tail.extend(v.to_be_bytes());
        }
        sparse(&p, b"HEAD!", 5 + BIG_FRAMES * 8, &tail);
        let fmt = RawFormat {
            sample_type: SampleType::I16,
            endianness: sa_io::Endianness::Big,
            interleaved_iq: true,
            sample_rate: 2e6,
            data_start: 5,
            channels: 2,
            channel: 1,
            ..RawFormat::default()
        };
        whole_and_cancel(
            &p,
            LoadSource::Raw(fmt),
            BIG_FRAMES,
            Complex32::new(-1.0, 32767.0 / 32768.0),
        );
        let _ = std::fs::remove_file(&p);
    }
    // Raw cf32 with 3 odd trailing bytes after the last whole frame.
    {
        let p = d.join("odd.cf32");
        let mut tail = tail_cf32();
        tail.extend([0xAB, 0xCD, 0xEF]);
        sparse(&p, &[], BIG_FRAMES * 8 + 3, &tail);
        whole_and_cancel(
            &p,
            LoadSource::Raw(cf32()),
            BIG_FRAMES,
            Complex32::new(TAIL.0, TAIL.1),
        );
        let _ = std::fs::remove_file(&p);
    }
    // SigMF cf32_le pair, two captures, 16 header bytes before the first and 7 before the
    // second (inside the data): every frame of both captures, none of the header bytes.
    {
        let split = 20_000_000u64;
        let meta = d.join("caps.sigmf-meta");
        std::fs::write(
            &meta,
            format!(
                r#"{{"global": {{"core:datatype": "cf32_le", "core:sample_rate": 8000,
                    "core:version": "1.0.0"}},
                   "captures": [{{"core:sample_start": 0, "core:header_bytes": 16}},
                                {{"core:sample_start": {split}, "core:header_bytes": 7}}]}}"#
            ),
        )
        .unwrap();
        let data = meta.with_extension("sigmf-data");
        let len = 16 + BIG_FRAMES * 8 + 7;
        sparse(&data, &[0xC3; 16], len, &tail_cf32());
        // The frames on both sides of the second header, and the header itself.
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = std::fs::OpenOptions::new().write(true).open(&data).unwrap();
            f.seek(SeekFrom::Start(16 + (split - 1) * 8)).unwrap();
            let mut b = Vec::new();
            for v in [0.125f32, -0.125] {
                b.extend(v.to_le_bytes());
            }
            b.extend([0xC3; 7]);
            for v in [0.0625f32, -0.0625] {
                b.extend(v.to_le_bytes());
            }
            f.write_all(&b).unwrap();
        }
        let src = LoadSource::Sigmf {
            recording: 0,
            channel: 0,
        };
        whole_and_cancel(&meta, src, BIG_FRAMES, Complex32::new(TAIL.0, TAIL.1));
        let sa_jobs::JobOutcome::Done(Ok(JobResult::Loaded(l))) =
            run(&meta, src, SegmentAsk::Whole, false)
        else {
            panic!("SigMF whole load failed");
        };
        let s = l.signal.samples.as_complex().unwrap();
        assert_eq!(s.len() as u64, BIG_FRAMES);
        let k = split as usize;
        assert_eq!(s[k - 1], Complex32::new(0.125, -0.125), "end of capture 1");
        assert_eq!(s[k], Complex32::new(0.0625, -0.0625), "start of capture 2");
        assert_eq!(
            s[0],
            Complex32::new(0.0, 0.0),
            "the first header is skipped"
        );
        drop(l);
        let _ = std::fs::remove_file(&meta);
        let _ = std::fs::remove_file(&data);
    }
    // Exactly 300 MB of cf32 data: not large, Auto opens it whole without asking.
    {
        let p = d.join("exact.cf32");
        let frames = sa_io::LARGE_FILE_BYTES / 8;
        sparse(&p, &[], frames * 8, &tail_cf32());
        let sa_jobs::JobOutcome::Done(Ok(JobResult::Loaded(l))) =
            run(&p, LoadSource::Raw(cf32()), SegmentAsk::Auto, false)
        else {
            panic!("exactly 300 MB opens whole without the dialog");
        };
        let s = l.signal.samples.as_complex().unwrap();
        assert_eq!(s.len() as u64, frames);
        assert_eq!(s[s.len() - 1], Complex32::new(TAIL.0, TAIL.1));
        assert_eq!(l.source.as_ref().unwrap().segment, None);
        drop(l);
        let _ = std::fs::remove_file(&p);
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// A whole load of a large file cancelled while it reads (after it reported progress)
/// returns `Cancelled`.
#[test]
fn whole_load_cancelled_mid_way() {
    let _heavy = heavy();
    let d = tmp("u18t-cancel");
    let p = d.join("big.cf32");
    big_cf32(&p);
    let path = p.clone();
    let h = sa_jobs::spawn("load", move |ctx| {
        crate::loader::load_with(
            path,
            LoadSource::Raw(cf32()),
            LoadOptions::default().with_segment(SegmentAsk::Whole),
            ctx,
        )
    });
    let t0 = std::time::Instant::now();
    while h.progress() <= 0.0 && !h.is_finished() {
        assert!(t0.elapsed().as_secs() < 60, "no progress");
        std::thread::yield_now();
    }
    let p_at_cancel = h.progress();
    h.cancel();
    let out = h.join().expect("outcome");
    assert!(
        matches!(out, sa_jobs::JobOutcome::Cancelled),
        "cancelled at progress {p_at_cancel}: {:?}",
        match &out {
            sa_jobs::JobOutcome::Done(Ok(JobResult::Loaded(l))) =>
                format!("loaded {} samples", l.signal.samples.len()),
            sa_jobs::JobOutcome::Done(_) => "done (other)".into(),
            _ => "other".into(),
        }
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// One session with a segment document and a whole document of the same file: the restore
/// reads each as it was (the segment stays a segment, the whole stays whole), no dialog.
#[test]
fn session_with_segment_and_whole_documents() {
    let d = tmp("u18t-session");
    let small = d.join("small.wav");
    let x = small_wav(&small);
    let seg = Segment::new(1000, 2000);
    let mut a = app();
    // Segment through the dialog, then the whole file through the dialog with the box ticked.
    a.open_wav_with(
        small.clone(),
        LoadOptions::default().with_segment(SegmentAsk::Ask),
    );
    pump(&mut a, "dialog 1", |a| a.segment_dialogs.len() == 1);
    a.segment_dialogs[0].pick.seg = seg;
    click_button(&mut a, "Open");
    pump(&mut a, "segment", |a| a.graph.len() == 1);
    a.open_wav_with(
        small.clone(),
        LoadOptions::default().with_segment(SegmentAsk::Ask),
    );
    pump(&mut a, "dialog 2", |a| a.segment_dialogs.len() == 1);
    assert!(!a.segment_dialogs[0].pick.full, "off again");
    tick_full(&mut a);
    click_button(&mut a, "Open");
    pump(&mut a, "whole", |a| a.graph.len() == 2);
    assert!(a.errors.is_empty(), "{:?}", a.errors);
    let file = d.join("s.sasession");
    save(&mut a, &file);
    let mut b = app();
    b.open_session(file);
    pump(&mut b, "restore", |b| b.graph.len() == 2);
    assert!(b.errors.is_empty(), "{:?}", b.errors);
    assert!(b.segment_dialogs.is_empty());
    let mut titles: Vec<(String, usize)> = b
        .graph
        .iter()
        .map(|n| (n.title.clone(), n.signal.samples.len()))
        .collect();
    titles.sort();
    assert_eq!(
        titles,
        vec![
            ("small.wav".to_string(), 8000),
            ("small.wav [00:00:00.125 + 00:00:00.250]".to_string(), 2000)
        ]
    );
    for n in b.graph.iter() {
        let want: &[f32] = if n.signal.samples.len() == 8000 {
            x.as_real().unwrap()
        } else {
            &x.as_real().unwrap()[1000..3000]
        };
        assert_eq!(n.signal.samples.as_real().unwrap(), want, "{}", n.title);
    }
    let mut segs: Vec<Option<Segment>> = b.history.sources.iter().map(|s| s.segment).collect();
    segs.sort_by_key(|s| s.map(|s| s.start));
    assert_eq!(segs, vec![None, Some(seg)]);
    let _ = std::fs::remove_dir_all(&d);
}

/// Segment… of the Open file explorer on a small file: the dialog; with the box ticked Open
/// loads the whole file as a plain document.
#[test]
fn explorer_segment_button_then_load_full_file() {
    let d = tmp("u18t-explorer");
    let small = d.join("small.wav");
    let x = small_wav(&small);
    let mut a = app();
    a.explorer.show_file(&small, None);
    let t0 = std::time::Instant::now();
    loop {
        let upd = tree(&mut a);
        if let Some((_, _, true)) = find(&upd, Role::Button, "Segment…") {
            break;
        }
        assert!(
            t0.elapsed().as_secs() < 30,
            "Segment… never enabled: {:?}",
            labels(&upd)
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    click_button(&mut a, "Segment…");
    pump(&mut a, "dialog", |a| a.segment_dialogs.len() == 1);
    assert!(!a.segment_dialogs[0].pick.full, "off when the dialog opens");
    assert!(has_label(&mut a, "Open a segment"));
    a.segment_dialogs[0].pick.set_duration_secs(0.5);
    tick_full(&mut a);
    click_button(&mut a, "Open");
    pump(&mut a, "whole", |a| a.graph.len() == 1);
    assert!(a.errors.is_empty(), "{:?}", a.errors);
    let n = a.graph.get(*a.graph.ids().last().unwrap()).unwrap();
    assert_eq!(n.title, "small.wav");
    assert_eq!(n.signal.samples, x);
    assert_eq!(a.history.sources[0].segment, None);
    let _ = std::fs::remove_dir_all(&d);
}

/// An empty raw file through Segment…: there is nothing to pick, so it opens whole at once
/// (an empty plain document, no dialog, no error, no panic); the dialog's own logic lets only
/// "Load full file" open an empty file.
#[test]
fn empty_file_opens_whole_without_dialog() {
    let d = tmp("u18t-empty");
    let p = d.join("empty.cf32");
    std::fs::write(&p, []).unwrap();
    let mut a = app();
    a.start_load_with(
        p,
        LoadSource::Raw(cf32()),
        LoadOptions::default().with_segment(SegmentAsk::Ask),
    );
    pump(&mut a, "empty", |a| a.graph.len() == 1);
    assert!(a.segment_dialogs.is_empty() && a.errors.is_empty());
    let n = a.graph.get(*a.graph.ids().last().unwrap()).unwrap();
    assert_eq!(n.signal.samples.len(), 0);
    assert_eq!(n.title, "empty.cf32");
    assert_eq!(a.history.sources[0].segment, None);
    let mut pick = crate::segment_dialog::SegmentPick::new(sa_io::Extent {
        frames: 0,
        frame_bytes: 8,
        decoded_frame_bytes: 8,
        sample_rate: 8000.0,
    });
    assert!(!pick.can_open());
    pick.full = true;
    assert!(pick.can_open() && pick.chosen().is_none());
    let _ = std::fs::remove_dir_all(&d);
}
