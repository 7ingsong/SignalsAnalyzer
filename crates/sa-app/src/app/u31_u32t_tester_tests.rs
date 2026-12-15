//! Tester, U-31 / U-32 through the whole app:
//!
//! * U-31: a session restore and an Undo of a close (Reopen) do not count as opens; a file
//!   that fails to open is not added; a symlink is the same entry as its target; the list
//!   survives save / load with more than ten entries and duplicates, and further opens dedupe
//!   against the loaded entries; a missing session entry asks Remove / Keep; the explorer's
//!   `Recent ▾` shows the same list.
//! * U-32: settings with non-finite or huge filter values (hand-edited, or NaN written as
//!   `null`) load without losing other options; a remembered row far above Fd/2 opens a WF on
//!   a low-rate file clamped, and the settings keep the remembered (unclamped) row.

use super::*;
use crate::recent::{MAX_RECENT, RecentAction};
use crate::settings::Settings;
use crate::wave_view::{WfFilter, WfFilterMemory};
use std::time::{Duration, Instant};

fn app() -> SaApp {
    SaApp::with_context(egui::Context::default(), None, Default::default())
}

fn pump(a: &mut SaApp, what: &str, done: impl Fn(&SaApp) -> bool) {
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
        std::thread::sleep(Duration::from_millis(3));
    }
}

fn frames(a: &mut SaApp, n: usize) {
    for i in 0..n {
        let ctx = a.ctx.clone();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1400.0, 900.0),
            )),
            time: Some(i as f64 * 0.03),
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let out = ctx.run_ui(input, |ui| eframe::App::ui(a, ui, &mut f));
        out.drop_without_applying_deltas();
    }
}

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u31t-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    crate::recent::plain(std::fs::canonicalize(&d).unwrap())
}

fn wav_sr(d: &Path, name: &str, sr: f64) -> PathBuf {
    let p = d.join(name);
    let x: Vec<f32> = (0..(sr as usize))
        .map(|i| (i as f32 * 0.1).sin() * 0.3)
        .collect();
    sa_io::write_wav_file(&p, &x.into(), sr, sa_io::WavSampleFormat::Pcm16).unwrap();
    p
}

fn wav(d: &Path, name: &str) -> PathBuf {
    wav_sr(d, name, 8000.0)
}

fn open(a: &mut SaApp, p: &Path) -> DocId {
    let n = a.graph.len();
    a.open_wav(p.to_path_buf());
    pump(a, "open", |a| a.graph.len() == n + 1);
    *a.graph.ids().last().unwrap()
}

/// Open Session adds the session file only: the documents it restores are not opens.
#[test]
fn session_restore_adds_only_the_session() {
    let d = dir("session");
    let (x, y) = (wav(&d, "x.wav"), wav(&d, "y.wav"));
    let mut a = app();
    open(&mut a, &x);
    open(&mut a, &y);
    let s = d.join("work.sasession");
    a.save_session(s.clone());
    pump(&mut a, "save", |_| s.exists());
    assert!(a.errors.is_empty(), "{:?}", a.errors);

    let mut b = app();
    // An earlier entry (opened in another run).
    let z = wav(&d, "z.wav");
    b.settings.recent.add(&z);
    b.recent_action(RecentAction::Open(s.clone()));
    pump(&mut b, "restore", |b| b.graph.len() == 2);
    assert!(b.errors.is_empty(), "{:?}", b.errors);
    assert_eq!(
        b.settings.recent.paths(),
        &[s.clone(), z.clone()],
        "the session at the top, its files not added"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Undo of a close reopens the document (a Reopen): not an open.
#[test]
fn undo_of_a_close_is_not_an_open() {
    let d = dir("undo");
    let (x, y) = (wav(&d, "x.wav"), wav(&d, "y.wav"));
    let mut a = app();
    let dx = open(&mut a, &x);
    open(&mut a, &y);
    assert_eq!(a.settings.recent.paths(), &[y.clone(), x.clone()]);
    a.close_docs(&[dx], Some("close x".into()));
    assert!(a.undo());
    pump(&mut a, "reopen", |a| a.graph.len() == 2);
    assert_eq!(
        a.settings.recent.paths(),
        &[y.clone(), x.clone()],
        "a Reopen does not move x to the top"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// A file that fails to open (a broken header) is not added; the list is unchanged.
#[test]
fn failed_open_is_not_added() {
    let d = dir("fail");
    let x = wav(&d, "x.wav");
    let bad = d.join("bad.wav");
    std::fs::write(&bad, b"RIFF\x10\x00\x00\x00WAVEjunkjunkjunk").unwrap();
    let mut a = app();
    open(&mut a, &x);
    let n = a.graph.len();
    a.open_wav(bad.clone());
    pump(&mut a, "bad open", |_| true);
    assert_eq!(a.graph.len(), n, "nothing opened");
    assert_eq!(a.settings.recent.paths(), std::slice::from_ref(&x));
    // Through Open Recent too (the entry exists on disk, it is not "File not found").
    a.settings.recent.add(&bad);
    a.recent_action(RecentAction::Open(bad.clone()));
    assert!(a.recent_missing.is_none());
    pump(&mut a, "bad reopen", |_| true);
    assert_eq!(a.graph.len(), n);
    assert_eq!(
        a.settings.recent.paths()[0],
        bad,
        "kept as it was, not duplicated"
    );
    assert_eq!(a.settings.recent.paths().len(), 2);
    let _ = std::fs::remove_dir_all(&d);
}

/// A symlink and its target are one entry (the canonical path).
#[cfg(unix)]
#[test]
fn symlink_is_the_same_entry() {
    let d = dir("link");
    let x = wav(&d, "x.wav");
    let l = d.join("link.wav");
    std::os::unix::fs::symlink(&x, &l).unwrap();
    let mut a = app();
    open(&mut a, &x);
    open(&mut a, &wav(&d, "y.wav"));
    open(&mut a, &l);
    assert_eq!(a.settings.recent.paths().len(), 2);
    assert_eq!(a.settings.recent.paths()[0], x, "the target, at the top");
    let _ = std::fs::remove_dir_all(&d);
}

/// 15 opens with repeats, saved and loaded: ten distinct entries in order; opening a loaded
/// entry again (through another spelling of its path) moves it, not duplicates it.
#[test]
fn list_across_save_and_load_with_repeats() {
    let d = dir("saveload");
    let files: Vec<PathBuf> = (0..12).map(|i| wav(&d, &format!("f{i}.wav"))).collect();
    let mut s = Settings::default();
    for i in [0, 1, 2, 1, 3, 4, 5, 6, 7, 0, 8, 9, 10, 11, 5] {
        s.recent.add(&files[i]);
    }
    let want: Vec<PathBuf> = [5, 11, 10, 9, 8, 0, 7, 6, 4, 3]
        .iter()
        .map(|&i| files[i].clone())
        .collect();
    assert_eq!(s.recent.paths(), &want[..]);
    let f = d.join("settings.json");
    s.save_to(&f).unwrap();
    let mut back = Settings::load_from(&f);
    assert_eq!(back, s);
    let other = d.join("..").join(d.file_name().unwrap()).join("f3.wav");
    back.recent.add(&other);
    assert_eq!(back.recent.paths().len(), MAX_RECENT);
    assert_eq!(back.recent.paths()[0], files[3]);
    assert_eq!(
        back.recent
            .paths()
            .iter()
            .filter(|p| **p == files[3])
            .count(),
        1
    );
    // A file with 25 entries and repeats written by hand.
    let mut v = serde_json::to_value(&s).unwrap();
    let many: Vec<String> = (0..25)
        .map(|i| files[i % 4].display().to_string())
        .collect();
    v["recent"] = serde_json::json!(many);
    std::fs::write(&f, v.to_string()).unwrap();
    let back = Settings::load_from(&f);
    assert_eq!(back.recent.paths(), &files[..4]);
    let _ = std::fs::remove_dir_all(&d);
}

/// A session entry whose file is gone: "File not found", Keep, then Remove.
#[test]
fn missing_session_entry() {
    let d = dir("missing-session");
    let s = d.join("gone.sasession");
    std::fs::write(&s, b"{}").unwrap();
    let mut a = app();
    a.settings.recent.add(&s);
    std::fs::remove_file(&s).unwrap();
    a.recent_action(RecentAction::Open(s.clone()));
    assert_eq!(a.recent_missing.as_deref(), Some(s.as_path()));
    assert!(a.jobs.is_empty() && a.confirm_open.is_none());
    frames(&mut a, 1);
    a.resolve_recent_missing(false);
    assert_eq!(a.settings.recent.paths(), std::slice::from_ref(&s));
    a.recent_action(RecentAction::Open(s.clone()));
    a.resolve_recent_missing(true);
    assert!(a.settings.recent.is_empty());
    // A second answer without a question does nothing.
    a.resolve_recent_missing(true);
    assert!(a.settings.recent.is_empty());
    let _ = std::fs::remove_dir_all(&d);
}

/// The explorer's `Recent ▾` follows the File menu's list (after a frame), also after Clear.
#[test]
fn explorer_list_follows() {
    let d = dir("explorer");
    let mut a = app();
    open(&mut a, &wav(&d, "x.wav"));
    frames(&mut a, 1);
    assert_eq!(a.explorer.recent, a.settings.recent);
    assert!(!a.explorer.recent.is_empty());
    a.recent_action(RecentAction::Clear);
    frames(&mut a, 1);
    assert!(a.explorer.recent.is_empty());
    let _ = std::fs::remove_dir_all(&d);
}

/// Non-finite filter values: NaN is written as `null`, which drops only that filter field
/// (or makes the FSK value follow Br); hand-edited huge, negative and string values likewise;
/// the other options stay.
#[test]
fn settings_with_non_finite_or_broken_filter_values() {
    let d = dir("settings");
    let f = d.join("settings.json");
    let mut s = Settings {
        new_windows_maximized: false,
        wf_filter: Some(WfFilterMemory {
            filter: WfFilter::Rrc,
            lpf_fc: f64::NAN,
            lpf_cycles: 2,
            rrc_br: f64::INFINITY,
            rrc_alpha: 0.3,
        }),
        fsk_filter: Some(crate::fsk_view::FskFilterMemory {
            rrc: true,
            value: Some(f64::NAN),
            alpha: 0.3,
        }),
        ..Settings::default()
    };
    s.recent.add(&d.join("a.wav"));
    s.save_to(&f).unwrap();
    let back = Settings::load_from(&f);
    assert!(!back.new_windows_maximized, "other options kept");
    assert_eq!(back.recent, s.recent);
    assert_eq!(back.wf_filter, None, "a NaN (null) value drops the WF row");
    let fsk = back.fsk_filter.expect("the FSK group is kept");
    assert_eq!(fsk.value, None, "a NaN value follows Br");
    assert!(fsk.rrc && fsk.alpha == 0.3);
    // Hand-edited: huge numbers load (clamped when a window opens), wrong types drop.
    for (wf, ok) in [
        (
            serde_json::json!({"filter": "lpf", "lpf_fc": 1e300, "lpf_cycles": 5,
                "rrc_br": -4.0, "rrc_alpha": 99.0}),
            true,
        ),
        (
            serde_json::json!({"filter": "lpf", "lpf_fc": 100.0, "lpf_cycles": -1,
                "rrc_br": 100.0, "rrc_alpha": 0.5}),
            false,
        ),
        (
            serde_json::json!({"filter": "lpf", "lpf_fc": "NaN", "lpf_cycles": 1,
                "rrc_br": 100.0, "rrc_alpha": 0.5}),
            false,
        ),
        (serde_json::json!(null), false),
    ] {
        let mut v = serde_json::to_value(&back).unwrap();
        v["wf_filter"] = wf.clone();
        std::fs::write(&f, v.to_string()).unwrap();
        let l = Settings::load_from(&f);
        assert_eq!(l.wf_filter.is_some(), ok, "{wf}");
        assert!(!l.new_windows_maximized, "{wf}");
        assert_eq!(l.fsk_filter, back.fsk_filter, "{wf}");
    }
    // An older settings file without the new fields.
    std::fs::write(&f, r#"{"new_windows_maximized": false, "theme": "light"}"#).unwrap();
    let l = Settings::load_from(&f);
    assert_eq!((l.wf_filter, l.fsk_filter), (None, None));
    assert!(l.recent.is_empty() && !l.new_windows_maximized);
    let _ = std::fs::remove_dir_all(&d);
}

/// A remembered row far above the Fd/2 of a 1 kHz file (from the settings at start): the WF
/// opens clamped, and the settings keep the remembered row (the clamp is not a use).
#[test]
fn huge_remembered_row_on_a_low_rate_file() {
    let d = dir("lowrate");
    let p = wav_sr(&d, "slow.wav", 1000.0);
    let mut a = app();
    let m = WfFilterMemory {
        filter: WfFilter::Rrc,
        lpf_fc: 1e9,
        lpf_cycles: 2,
        rrc_br: 1e9,
        rrc_alpha: 0.3,
    };
    a.settings.wf_filter = Some(m);
    a.apply_remembered_filters();
    let doc = open(&mut a, &p);
    a.show_wave(doc, false);
    frames(&mut a, 4);
    let w = a.views[&doc].wave.as_ref().expect("WF window");
    let got = w.filter_memory();
    assert_eq!(got.filter, WfFilter::Rrc);
    assert_eq!((got.lpf_fc, got.rrc_br), (490.0, 500.0));
    assert_eq!(
        a.settings.wf_filter,
        Some(m),
        "not replaced by the clamped row"
    );
    assert!(a.errors.is_empty(), "{:?}", a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// A session file that does not parse is not added (only a successful Open Session counts).
#[test]
fn broken_session_is_not_added() {
    let d = dir("broken-session");
    let s = d.join("broken.sasession");
    std::fs::write(&s, b"not a session").unwrap();
    let mut a = app();
    a.open_session(s.clone());
    pump(&mut a, "session check", |_| true);
    assert!(!a.errors.is_empty(), "the broken session is reported");
    assert!(a.settings.recent.is_empty(), "{:?}", a.settings.recent);
    assert!(a.session_path.is_none());
    let _ = std::fs::remove_dir_all(&d);
}
