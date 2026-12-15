//! U-31 (GitHub #30) through the whole app: File ▸ Open Recent. Every successful open adds
//! the file at the top (deduplicated by canonical path, at most ten); a session restore or a
//! Reopen does not; an entry opens again; a missing file asks to be removed; `Clear list`;
//! sessions go through Open Session; the list is in the settings.

use super::*;
use crate::recent::{MAX_RECENT, RecentAction};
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
            t0.elapsed() < Duration::from_secs(30),
            "{what}: timed out; errors {:?}",
            a.errors
        );
        std::thread::sleep(Duration::from_millis(3));
    }
}

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u31-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    crate::recent::plain(std::fs::canonicalize(&d).unwrap())
}

fn wav(d: &Path, name: &str) -> PathBuf {
    let p = d.join(name);
    let x: Vec<f32> = (0..4000).map(|i| (i as f32 * 0.1).sin() * 0.3).collect();
    sa_io::write_wav_file(&p, &x.into(), 8000.0, sa_io::WavSampleFormat::Pcm16).unwrap();
    p
}

/// Open by the header, as a drop or the explorer's Ok does.
fn open(a: &mut SaApp, p: &Path) {
    let n = a.graph.len();
    a.open_wav(p.to_path_buf());
    pump(a, "open", |a| a.graph.len() == n + 1);
}

#[test]
fn opens_go_to_the_top_once_and_entries_reopen() {
    let d = dir("order");
    let (x, y) = (wav(&d, "x.wav"), wav(&d, "y.wav"));
    let mut a = app();
    assert!(a.settings.recent.is_empty());
    open(&mut a, &x);
    open(&mut a, &y);
    assert_eq!(a.settings.recent.paths(), &[y.clone(), x.clone()]);
    // The same file through another path is one entry, moved to the top.
    let other = d.join("..").join(d.file_name().unwrap()).join("x.wav");
    open(&mut a, &other);
    assert_eq!(a.settings.recent.paths(), &[x.clone(), y.clone()]);
    // Open Recent ▸ y: opened again (a new document), now at the top.
    let n = a.graph.len();
    a.recent_action(RecentAction::Open(y.clone()));
    pump(&mut a, "reopen", |a| a.graph.len() == n + 1);
    assert_eq!(a.settings.recent.paths(), &[y.clone(), x.clone()]);
    assert_eq!(
        a.graph.get(*a.graph.ids().last().unwrap()).unwrap().title,
        "y.wav"
    );
    // Redo / Reopen of a closed document does not count (reuse id): only user opens.
    // At most ten entries.
    for i in 0..12 {
        let f = wav(&d, &format!("f{i}.wav"));
        open(&mut a, &f);
    }
    assert_eq!(a.settings.recent.paths().len(), MAX_RECENT);
    assert_eq!(a.settings.recent.paths()[0], d.join("f11.wav"));
    // Clear list.
    a.recent_action(RecentAction::Clear);
    assert!(a.settings.recent.is_empty());
    assert!(a.errors.is_empty(), "{:?}", a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn missing_entry_asks_to_remove_it() {
    let d = dir("missing");
    let (x, y) = (wav(&d, "x.wav"), wav(&d, "y.wav"));
    let mut a = app();
    open(&mut a, &x);
    open(&mut a, &y);
    std::fs::remove_file(&x).unwrap();
    let n = a.graph.len();
    a.recent_action(RecentAction::Open(x.clone()));
    assert_eq!(a.recent_missing.as_deref(), Some(x.as_path()));
    assert!(a.jobs.is_empty(), "nothing is opened");
    assert_eq!(a.graph.len(), n);
    // Keep: the entry stays.
    a.resolve_recent_missing(false);
    assert!(a.recent_missing.is_none());
    assert_eq!(a.settings.recent.paths().len(), 2);
    // Remove from list.
    a.recent_action(RecentAction::Open(x.clone()));
    a.resolve_recent_missing(true);
    assert_eq!(a.settings.recent.paths(), std::slice::from_ref(&y));
    let _ = std::fs::remove_dir_all(&d);
}

/// A session entry goes through Open Session: at once when nothing is open, else the
/// "close the current windows?" question first.
#[test]
fn session_entry_opens_as_a_session() {
    let d = dir("session");
    let s = d.join("work.sasession");
    std::fs::write(&s, b"{}").unwrap();
    let mut a = app();
    a.settings.recent.add(&s);
    a.recent_action(RecentAction::Open(s.clone()));
    assert!(
        a.jobs
            .iter()
            .any(|j| j.label.starts_with("Reading session")),
        "Open Session runs"
    );
    pump(&mut a, "session check", |_| true);
    // With a document open: the question first.
    a.errors.clear();
    let x = wav(&d, "x.wav");
    open(&mut a, &x);
    a.recent_action(RecentAction::Open(s.clone()));
    assert_eq!(a.confirm_open.as_deref(), Some(s.as_path()));
    let _ = std::fs::remove_dir_all(&d);
}

/// The list is kept in settings.json (and read back without duplicates, at most ten).
#[test]
fn list_round_trips_through_the_settings_file() {
    let d = dir("settings");
    let f = d.join("settings.json");
    let files: Vec<PathBuf> = (0..3).map(|i| wav(&d, &format!("r{i}.wav"))).collect();
    let mut s = crate::settings::Settings::default();
    for p in &files {
        s.recent.add(p);
    }
    s.save_to(&f).unwrap();
    let back = crate::settings::Settings::load_from(&f);
    assert_eq!(back, s);
    assert_eq!(back.recent.paths()[0], files[2]);
    // A hand-edited file with duplicates and too many entries.
    let mut v = serde_json::to_value(&s).unwrap();
    let many: Vec<String> = (0..15)
        .map(|i| format!("/nowhere/f{}.wav", i % 12))
        .collect();
    v["recent"] = serde_json::json!(many);
    std::fs::write(&f, v.to_string()).unwrap();
    let back = crate::settings::Settings::load_from(&f);
    assert_eq!(back.recent.paths().len(), MAX_RECENT);
    assert_eq!(back.recent.paths()[0], PathBuf::from("/nowhere/f0.wav"));
    // An older settings file without the list loads with an empty one.
    std::fs::write(&f, r#"{"file_colors": false}"#).unwrap();
    assert!(crate::settings::Settings::load_from(&f).recent.is_empty());
    let _ = std::fs::remove_dir_all(&d);
}
