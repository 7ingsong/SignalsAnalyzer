//! Tester's workflow tests of U-7 (large files: open a segment) on the whole application in
//! a headless egui context. The segment dialog is driven through its real widgets: buttons
//! are found by label in the AccessKit tree and clicked with pointer events, Escape is a key
//! event. Large files are sparse (Unix only; nothing big is written).
//!
//! * a file over 300 MB opens the dialog (raw, WAV through the header probe, SigMF); the
//!   default segment; Next → Open → the samples of exactly that segment, the title and Info;
//!   Filter; Save Session → restore: the same samples, title and Info.
//! * Reopen from the history after the kept copy is dropped reads the same segment again.
//! * Two large files: two dialogs in turn; Cancel / Escape load nothing.
//! * The file changes inside the segment (outside the file's first / last MiB) after the
//!   session was saved: the session check reports it; a change outside the segment does not
//!   stop the restore. The file truncated before the segment: "past the end".

use super::*;
use crate::loader::{LoadOptions, LoadSource, SegmentAsk};
use sa_analysis::{OpKind, Operation};
use sa_session::SourceStatus;
use std::time::{Duration, Instant};

pub(super) fn app() -> SaApp {
    SaApp::with_context(egui::Context::default(), None, Default::default())
}

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);

/// One frame with `events`; returns the AccessKit tree update.
pub(super) fn frame_ev(
    a: &mut SaApp,
    events: Vec<egui::Event>,
) -> Option<egui::accesskit::TreeUpdate> {
    let ctx = a.ctx.clone();
    ctx.enable_accesskit();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, SCREEN)),
        events,
        ..Default::default()
    };
    let mut f = eframe::Frame::_new_kittest();
    let mut out = ctx.run_ui(input, |ui| eframe::App::ui(a, ui, &mut f));
    let upd = out.platform_output.accesskit_update.take();
    out.drop_without_applying_deltas();
    upd
}

/// Bounds (centre, rect) and enabled state of the node with `role` and `label`.
pub(super) fn find(
    upd: &egui::accesskit::TreeUpdate,
    role: egui::accesskit::Role,
    label: &str,
) -> Option<(egui::Pos2, egui::Rect, bool)> {
    upd.nodes.iter().find_map(|(_, n)| {
        if n.role() == role && n.label().or(n.value()) == Some(label) {
            let b = n.bounds()?;
            let r = egui::Rect::from_min_max(
                egui::pos2(b.x0 as f32, b.y0 as f32),
                egui::pos2(b.x1 as f32, b.y1 as f32),
            );
            Some((r.center(), r, !n.is_disabled()))
        } else {
            None
        }
    })
}

/// All labels (any role) in the tree, for failure messages.
pub(super) fn labels(upd: &egui::accesskit::TreeUpdate) -> Vec<String> {
    upd.nodes
        .iter()
        .filter_map(|(_, n)| {
            n.label()
                .or(n.value())
                .map(|l| format!("{:?} {l}", n.role()))
        })
        .collect()
}

/// The tree of a settled frame (an area is not shown in its first, sizing frame).
pub(super) fn tree(a: &mut SaApp) -> egui::accesskit::TreeUpdate {
    frame_ev(a, vec![]);
    frame_ev(a, vec![]).expect("accesskit update")
}

/// Click at `p` (press in one frame, release in the next); returns the tree after it.
pub(super) fn click_at(a: &mut SaApp, p: egui::Pos2) -> Option<egui::accesskit::TreeUpdate> {
    let btn = |pressed| egui::Event::PointerButton {
        pos: p,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: Default::default(),
    };
    frame_ev(a, vec![egui::Event::PointerMoved(p)]);
    frame_ev(a, vec![btn(true)]);
    frame_ev(a, vec![btn(false)]);
    frame_ev(a, vec![])
}

/// Click the button labelled `label` of the dialog; panics if it is missing or disabled.
pub(super) fn click_button(a: &mut SaApp, label: &str) {
    let upd = tree(a);
    let (c, _, enabled) = find(&upd, egui::accesskit::Role::Button, label)
        .unwrap_or_else(|| panic!("no button {label}: {:?}", labels(&upd)));
    assert!(enabled, "button {label} is disabled");
    click_at(a, c);
}

pub(super) fn button_enabled(a: &mut SaApp, label: &str) -> bool {
    let upd = tree(a);
    find(&upd, egui::accesskit::Role::Button, label)
        .unwrap_or_else(|| panic!("no button {label}: {:?}", labels(&upd)))
        .2
}

pub(super) fn has_label(a: &mut SaApp, text: &str) -> bool {
    let upd = tree(a);
    labels(&upd).iter().any(|l| l.contains(text))
}

/// Run the job loop until `done` (60 s limit).
pub(super) fn pump(a: &mut SaApp, what: &str, done: impl Fn(&SaApp) -> bool) {
    let t0 = Instant::now();
    loop {
        a.poll_jobs();
        if done(a) && a.jobs.is_empty() {
            return;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(60),
            "{what}: timed out; errors {:?}",
            a.errors
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

pub(super) fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u7t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Sample rate of the large test recordings.
const SR: f64 = 8000.0;
/// Frames of the large cs16 recording: 4 bytes each, 300 MB + 1 frame of data.
const BIG_FRAMES: u64 = 75_000_001;
/// First frame of the written (non-zero) region: 4 MB into the file, past the first MiB.
const BASE: u64 = 1_000_000;
/// Frames written from `BASE`.
const WRITTEN: u64 = 48_000;

/// The i16 code of frame `f`, component `k` (0 = I, 1 = Q) of the written region.
fn code(f: u64, k: u64) -> i16 {
    let x = (f.wrapping_mul(2654435761) ^ (k * 40503)).wrapping_mul(0x9E37_79B9) >> 7;
    ((x % 40_000) as i64 - 20_000) as i16
}

/// The decoded samples of frames `[a, b)` of the large recording (0 outside the region).
fn oracle(a: u64, b: u64) -> Vec<sa_core::Complex32> {
    (a..b)
        .map(|f| {
            if (BASE..BASE + WRITTEN).contains(&f) {
                sa_core::Complex32::new(
                    f32::from(code(f, 0)) / 32768.0,
                    f32::from(code(f, 1)) / 32768.0,
                )
            } else {
                sa_core::Complex32::new(0.0, 0.0)
            }
        })
        .collect()
}

/// A sparse cs16 file of `BIG_FRAMES` frames with the region `[BASE, BASE + WRITTEN)`
/// written.
fn big_cs16(p: &std::path::Path) {
    use std::io::{Seek, SeekFrom, Write};
    let mut f = std::fs::File::create(p).unwrap();
    f.set_len(BIG_FRAMES * 4).unwrap();
    f.seek(SeekFrom::Start(BASE * 4)).unwrap();
    let mut b = Vec::with_capacity(WRITTEN as usize * 4);
    for fr in BASE..BASE + WRITTEN {
        b.extend(code(fr, 0).to_le_bytes());
        b.extend(code(fr, 1).to_le_bytes());
    }
    f.write_all(&b).unwrap();
}

fn cs16() -> RawFormat {
    RawFormat {
        sample_type: SampleType::I16,
        interleaved_iq: true,
        sample_rate: SR,
        ..RawFormat::default()
    }
}

fn by_title(a: &SaApp, title: &str) -> DocId {
    a.graph
        .iter()
        .find(|n| n.title == title)
        .map(|n| n.id)
        .unwrap_or_else(|| {
            panic!(
                "no window '{title}' in {:?}",
                a.graph.iter().map(|n| n.title.clone()).collect::<Vec<_>>()
            )
        })
}

fn save(a: &mut SaApp, path: &std::path::Path) {
    a.save_session(path.to_path_buf());
    pump(a, "save", |_| path.exists());
    assert!(a.errors.is_empty(), "{:?}", a.errors);
}

fn detail<'a>(a: &'a SaApp, id: DocId, key: &str) -> &'a str {
    a.views[&id]
        .details
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
        .unwrap_or_else(|| panic!("no Info line {key}: {:?}", a.views[&id].details))
}

/// The title of the segment opened in the main workflow: frames 1 016 000 … 1 032 000 at
/// 8 kHz = 127 s + 2 s.
const SEG_TITLE: &str = "big.cs16 [00:02:07.000 + 00:00:02.000]";
const SEG: sa_io::Segment = sa_io::Segment {
    start: BASE + 16_000,
    len: 16_000,
};

/// Open the large file through the dialog: Duration 2 s, Start 125 s (the fields' setters),
/// then the real Next and Open buttons. Returns the root document.
fn open_through_dialog(a: &mut SaApp, p: &std::path::Path) -> DocId {
    a.start_load(p.to_path_buf(), LoadSource::Raw(cs16()));
    pump(a, "dialog", |a| a.segment_dialogs.len() == 1);
    assert!(a.graph.is_empty() && a.errors.is_empty(), "{:?}", a.errors);
    {
        let d = &mut a.segment_dialogs[0];
        assert_eq!(d.pick.extent.frames, BIG_FRAMES);
        assert!(d.pick.extent.is_large());
        assert_eq!(d.pick.extent.decoded_frame_bytes, 8);
        // Default: 600 MB / 8 = 75 M frames = 9375 s at 8 kHz, whole seconds.
        assert_eq!(d.pick.seg, sa_io::Segment::new(0, 75_000_000));
        d.pick.set_duration_secs(2.0);
        d.pick.set_start_secs(125.0);
        assert_eq!(d.pick.seg, sa_io::Segment::new(BASE, 16_000));
    }
    assert!(has_label(a, "Open a segment"), "the dialog is shown");
    assert!(has_label(a, "big.cs16"));
    assert!(has_label(a, "300.0 MB of data"), "size read-out");
    click_button(a, "Next");
    assert_eq!(a.segment_dialogs[0].pick.seg, SEG, "Next: one duration on");
    click_button(a, "Open");
    assert!(a.segment_dialogs.is_empty(), "Open closes the dialog");
    pump(a, "load", |a| a.graph.len() == 1);
    assert!(a.errors.is_empty(), "{:?}", a.errors);
    *a.graph.ids().last().unwrap()
}

/// Main workflow: dialog → Next → Open → Filter → Save Session → restore.
#[test]
fn large_file_dialog_next_open_filter_session_restore() {
    let d = tmp("main");
    let p = d.join("big.cs16");
    big_cs16(&p);
    let mut a = app();
    let root = open_through_dialog(&mut a, &p);
    let n = a.graph.get(root).unwrap();
    assert_eq!(n.title, SEG_TITLE);
    assert_eq!(n.signal.info.sample_rate, SR);
    assert_eq!(
        n.signal.samples.as_complex().unwrap(),
        &oracle(SEG.start, SEG.end())[..],
        "exactly the frames of the segment"
    );
    assert_eq!(
        detail(&a, root, "Segment"),
        "00:02:07.000 … 00:02:09.000 of 02:36:15.000 (samples 1016000 … 1032000 of 75000001)"
    );
    assert!(detail(&a, root, "Segment offset").starts_with("127 s"));
    // Filter on the segment.
    a.graph.get_mut(root).unwrap().selection = Selection::default().with_freq(-1500.0, 1500.0);
    a.start_op(root, Operation::new(OpKind::Filter), OpenAs::Sonogram);
    pump(&mut a, "filter", |a| a.graph.len() == 2);
    assert!(a.errors.is_empty(), "{:?}", a.errors);
    let f = *a.graph.ids().last().unwrap();
    let ftitle = a.graph.get(f).unwrap().title.clone();
    let file = d.join("s.sasession");
    save(&mut a, &file);
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(text.contains("\"segment\""), "{text}");

    let mut b = app();
    b.open_session(file.clone());
    pump(&mut b, "restore", |b| b.graph.len() == 2);
    assert!(b.errors.is_empty(), "{:?}", b.errors);
    assert!(b.session_prompt.is_none(), "unchanged file: no prompt");
    let r2 = by_title(&b, SEG_TITLE);
    let f2 = by_title(&b, &ftitle);
    assert_eq!(
        b.graph.get(r2).unwrap().signal.samples,
        a.graph.get(root).unwrap().signal.samples
    );
    assert_eq!(
        b.graph.get(f2).unwrap().signal.samples,
        a.graph.get(f).unwrap().signal.samples
    );
    assert!(
        detail(&b, r2, "Segment").contains("samples 1016000 … 1032000"),
        "{}",
        detail(&b, r2, "Segment")
    );
    assert!(detail(&b, r2, "Segment offset").starts_with("127 s"));
    // The restored source keeps the segment (the next save writes it again).
    assert_eq!(b.history.sources[0].segment, Some(SEG));
    let _ = std::fs::remove_dir_all(&d);
}

/// Reopen from the history after the kept copy is gone: the segment is read from the file
/// again (not the whole 300 MB file, not frame 0).
#[test]
fn reopen_reads_the_same_segment() {
    let d = tmp("reopen");
    let p = d.join("big.cs16");
    big_cs16(&p);
    let mut a = app();
    let root = open_through_dialog(&mut a, &p);
    let want = a.graph.get(root).unwrap().signal.samples.clone();
    a.close_docs(&[root], Some("close".into()));
    assert!(!a.graph.contains(root));
    a.history.closed.get_mut(&root).unwrap().kept = None;
    let e = crate::history::UndoEntry::Created {
        docs: vec![root],
        label: "reopen".into(),
    };
    assert!(a.reopen_step(vec![root], e, crate::history::StepDir::New));
    pump(&mut a, "reopen", |a| a.graph.contains(root));
    assert!(a.errors.is_empty(), "{:?}", a.errors);
    let n = a.graph.get(root).unwrap();
    assert_eq!(n.signal.samples, want);
    assert_eq!(n.title, SEG_TITLE);
    assert!(detail(&a, root, "Segment").contains("samples 1016000 … 1032000"));
    let _ = std::fs::remove_dir_all(&d);
}

/// Two large files opened at once: two dialogs, one after the other. Cancel (button) and
/// Escape (key) load nothing and leave no job or error; Open on the remaining one loads it.
#[test]
fn two_large_files_queue_cancel_and_escape() {
    let d = tmp("queue");
    let one = d.join("one.cs16");
    let two = d.join("two.cs16");
    big_cs16(&one);
    big_cs16(&two);
    let three = d.join("three.cs16");
    big_cs16(&three);
    let mut a = app();
    for p in [&one, &two, &three] {
        a.start_load(p.clone(), LoadSource::Raw(cs16()));
    }
    pump(&mut a, "three dialogs", |a| a.segment_dialogs.len() == 3);
    let front = a.segment_dialogs[0].path.clone();
    let name = front.file_name().unwrap().to_string_lossy().into_owned();
    assert!(has_label(&mut a, &name), "the front dialog is shown");
    // Cancel button.
    click_button(&mut a, "Cancel");
    assert_eq!(a.segment_dialogs.len(), 2);
    assert_ne!(a.segment_dialogs[0].path, front);
    // Escape.
    frame_ev(
        &mut a,
        vec![egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Default::default(),
        }],
    );
    frame_ev(&mut a, vec![]);
    assert_eq!(
        a.segment_dialogs.len(),
        1,
        "Escape cancels the front dialog only"
    );
    a.poll_jobs();
    assert!(a.graph.is_empty() && a.jobs.is_empty() && a.errors.is_empty());
    // The last one: a short segment, Open.
    a.segment_dialogs[0].pick.set_duration_secs(1.0);
    a.segment_dialogs[0].pick.set_start_secs(125.0);
    let last = a.segment_dialogs[0].path.clone();
    click_button(&mut a, "Open");
    pump(&mut a, "open", |a| a.graph.len() == 1);
    let n = a.graph.get(*a.graph.ids().last().unwrap()).unwrap();
    assert_eq!(
        n.title,
        format!(
            "{} [00:02:05.000 + 00:00:01.000]",
            last.file_name().unwrap().to_string_lossy()
        )
    );
    assert_eq!(
        n.signal.samples.as_complex().unwrap(),
        &oracle(BASE, BASE + 8000)[..]
    );
    // A cancelled file asks again next time (nothing stale).
    a.start_load(front.clone(), LoadSource::Raw(cs16()));
    pump(&mut a, "again", |a| a.segment_dialogs.len() == 1);
    assert_eq!(a.segment_dialogs[0].path, front);
    let _ = std::fs::remove_dir_all(&d);
}

/// Start / Previous / End buttons and the bar of the whole file, through the widgets.
#[test]
fn dialog_buttons_and_bar() {
    let d = tmp("buttons");
    let p = d.join("big.cs16");
    big_cs16(&p);
    let mut a = app();
    a.start_load(p.clone(), LoadSource::Raw(cs16()));
    pump(&mut a, "dialog", |a| a.segment_dialogs.len() == 1);
    a.segment_dialogs[0].pick.set_duration_secs(1000.0);
    assert!(!button_enabled(&mut a, "Start"), "at the start");
    assert!(!button_enabled(&mut a, "Previous"));
    click_button(&mut a, "End");
    let len = 8_000_000;
    assert_eq!(
        a.segment_dialogs[0].pick.seg,
        sa_io::Segment::new(BIG_FRAMES - len, len)
    );
    assert!(!button_enabled(&mut a, "Next"), "at the end");
    assert!(!button_enabled(&mut a, "End"));
    click_button(&mut a, "Previous");
    assert_eq!(a.segment_dialogs[0].pick.seg.start, BIG_FRAMES - 2 * len);
    click_button(&mut a, "Start");
    assert_eq!(a.segment_dialogs[0].pick.seg.start, 0);
    // The bar: between the Start…End buttons and the 00:00:00.000 / total read-outs under it.
    // Find the read-out of the file's end (02:36:15.000) and the left one under the bar.
    let upd = tree(&mut a);
    let total = upd
        .nodes
        .iter()
        .filter(|(_, n)| n.label().or(n.value()) == Some("02:36:15.000"))
        .filter_map(|(_, n)| n.bounds())
        .next()
        .unwrap_or_else(|| panic!("no total read-out: {:?}", labels(&upd)));
    // The bar spans from the left edge of the Start button (the content's left) to the right
    // edge of the right read-out; vertically it lies between the buttons and the read-outs.
    let (_, startb, _) = find(&upd, egui::accesskit::Role::Button, "Start").unwrap();
    let y = (startb.bottom() + total.y0 as f32) / 2.0;
    let right = total.x1 as f32;
    let left = startb.left();
    let x = left + 0.75 * (right - left);
    click_at(&mut a, egui::pos2(x, y));
    let pick = a.segment_dialogs[0].pick;
    let (f0, f1) = pick.fractions();
    let mid = (f0 + f1) / 2.0;
    assert!(
        (mid - 0.75).abs() < 0.03,
        "the bar click centres the segment at 3/4 of the file: {:?} ({f0:.3}…{f1:.3})",
        pick.seg
    );
    assert_eq!(pick.seg.len, len, "the bar keeps the duration");
    let _ = std::fs::remove_dir_all(&d);
}

/// A WAV over 300 MB through the header probe (Recent / drop / command line) and a SigMF
/// pair over 300 MB ask for a segment; Segment… (Ask) on a small file shows the dialog with
/// the whole file as the default.
#[test]
fn large_wav_and_sigmf_ask_small_file_whole_default() {
    use std::io::Write;
    let d = tmp("formats");
    // Mono i16 WAV with 300 MB + 2 bytes of data.
    let data: u64 = 300_000_002;
    let wav = d.join("big.wav");
    {
        let mut h = b"RIFF".to_vec();
        h.extend(((36 + data) as u32).to_le_bytes());
        h.extend(b"WAVEfmt ");
        h.extend(16u32.to_le_bytes());
        h.extend(1u16.to_le_bytes());
        h.extend(1u16.to_le_bytes());
        h.extend(48_000u32.to_le_bytes());
        h.extend(96_000u32.to_le_bytes());
        h.extend(2u16.to_le_bytes());
        h.extend(16u16.to_le_bytes());
        h.extend(b"data");
        h.extend((data as u32).to_le_bytes());
        let mut f = std::fs::File::create(&wav).unwrap();
        f.write_all(&h).unwrap();
        f.set_len(44 + data).unwrap();
    }
    let meta = d.join("big.sigmf-meta");
    std::fs::write(
        &meta,
        r#"{"global": {"core:datatype": "cu8", "core:sample_rate": 2400000,
            "core:version": "1.0.0"}, "captures": [{"core:sample_start": 0}]}"#,
    )
    .unwrap();
    let f = std::fs::File::create(meta.with_extension("sigmf-data")).unwrap();
    f.set_len(300_000_002).unwrap();
    drop(f);
    let mut a = app();
    a.open_wav(wav.clone());
    pump(&mut a, "wav dialog", |a| a.segment_dialogs.len() == 1);
    let dl = &a.segment_dialogs[0];
    assert_eq!(dl.pick.extent.frames, 150_000_001);
    assert_eq!(dl.pick.extent.decoded_frame_bytes, 4);
    assert_eq!(
        dl.pick.seg,
        sa_io::Segment::new(0, 150_000_000),
        "3125 s fit"
    );
    assert_eq!(dl.source, LoadSource::Wav(ChannelSelection::LEFT));
    a.segment_dialogs.clear();
    a.open_wav(meta.clone());
    pump(&mut a, "sigmf dialog", |a| a.segment_dialogs.len() == 1);
    let dl = &a.segment_dialogs[0];
    assert_eq!(dl.pick.extent.frames, 150_000_001);
    assert_eq!(dl.pick.extent.decoded_frame_bytes, 8);
    // 75 M frames fit = 31.25 s → 31 s.
    assert_eq!(dl.pick.seg, sa_io::Segment::new(0, 31 * 2_400_000));
    a.segment_dialogs.clear();
    // Segment… on a small file: the dialog, default = whole file; Open of the whole file is a
    // plain open (no segment in the title).
    let small = d.join("small.wav");
    let x: sa_core::Samples = (0..8000)
        .map(|i| (i as f32 * 0.1).sin() * 0.5)
        .collect::<Vec<_>>()
        .into();
    sa_io::write_wav_file(&small, &x, 8000.0, sa_io::WavSampleFormat::Float32).unwrap();
    a.open_wav_with(
        small.clone(),
        LoadOptions::default().with_segment(SegmentAsk::Ask),
    );
    pump(&mut a, "small dialog", |a| a.segment_dialogs.len() == 1);
    assert_eq!(a.segment_dialogs[0].pick.seg, sa_io::Segment::new(0, 8000));
    assert!(
        !has_label(&mut a, "only a segment is read"),
        "no large-file note for a small file"
    );
    click_button(&mut a, "Open");
    pump(&mut a, "small whole", |a| a.graph.len() == 1);
    let n = a.graph.get(*a.graph.ids().last().unwrap()).unwrap();
    assert_eq!(n.title, "small.wav");
    assert_eq!(n.signal.samples.len(), 8000);
    let _ = std::fs::remove_dir_all(&d);
}

/// After Save Session: a change inside the segment (4 MB into the file: the file's first and
/// last MiB are the same) is reported by the session check; a change elsewhere in the
/// middle of the file is not (the segment's samples are the same) and the restore gives the
/// same samples; a file truncated before the segment fails with "past the end".
#[test]
fn session_check_segment_changed_and_truncated() {
    use std::io::{Seek, SeekFrom, Write};
    let d = tmp("changed");
    let p = d.join("big.cs16");
    big_cs16(&p);
    let mut a = app();
    let root = open_through_dialog(&mut a, &p);
    let want = a.graph.get(root).unwrap().signal.samples.clone();
    let file = d.join("s.sasession");
    save(&mut a, &file);
    let poke = |frame: u64, v: i16| {
        let mut f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
        f.seek(SeekFrom::Start(frame * 4)).unwrap();
        f.write_all(&v.to_le_bytes()).unwrap();
    };

    // A change outside the segment (frame 40 M, 160 MB in): no prompt, same samples.
    poke(40_000_000, 1234);
    let mut b = app();
    b.open_session(file.clone());
    pump(&mut b, "restore", |b| b.graph.len() == 1);
    assert!(
        b.session_prompt.is_none(),
        "a change outside the segment is not a change of it"
    );
    assert_eq!(
        b.graph.get(by_title(&b, SEG_TITLE)).unwrap().signal.samples,
        want
    );

    // A change inside the segment: reported as a change of the segment's samples (the
    // size and the first / last MiB are the same).
    poke(SEG.start + 4321, code(SEG.start + 4321, 0).wrapping_add(1));
    let mut c = app();
    c.open_session(file.clone());
    pump(&mut c, "check", |c| c.session_prompt.is_some());
    let row = &c.session_prompt.as_ref().unwrap().rows[0];
    assert!(
        matches!(&row.status, SourceStatus::Changed(v) if v.iter().any(|m| m.contains("segment"))
            && !v.iter().any(|m| m.contains("MiB") || m.contains("size"))),
        "{:?}",
        row.status
    );

    // Truncated before the segment: the check reports the change; Open anyway → past the end.
    let f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
    f.set_len(2_000_001).unwrap();
    drop(f);
    let mut e = app();
    e.open_session(file.clone());
    pump(&mut e, "check truncated", |e| e.session_prompt.is_some());
    {
        let pr = e.session_prompt.as_mut().unwrap();
        assert!(
            matches!(pr.rows[0].status, SourceStatus::Changed(_)),
            "{:?}",
            pr.rows[0].status
        );
        pr.rows[0].decision = super::session::Decision::OpenAnyway;
    }
    let (s, choices) = e.session_prompt.take().unwrap().resolve();
    e.restore_session(s, choices);
    pump(&mut e, "restore truncated", |e| !e.errors.is_empty());
    assert!(e.graph.is_empty(), "nothing restored from a too-short file");
    assert!(
        e.errors.iter().any(|m| m.contains("past the end")),
        "{:?}",
        e.errors
    );
    // Reopen in the first app after the truncation: past the end too, no panic.
    a.close_docs(&[root], Some("close".into()));
    a.history.closed.get_mut(&root).unwrap().kept = None;
    let en = crate::history::UndoEntry::Created {
        docs: vec![root],
        label: "reopen".into(),
    };
    a.reopen_step(vec![root], en, crate::history::StepDir::New);
    pump(&mut a, "reopen truncated", |a| !a.errors.is_empty());
    assert!(
        a.errors.iter().any(|m| m.contains("past the end")),
        "{:?}",
        a.errors
    );
    let _ = std::fs::remove_dir_all(&d);
}
