//! File ▸ Open Recent (U-31, GitHub #30): the last files opened, most recent first, at most
//! [`MAX_RECENT`], remembered in `settings.json`. Every successful open of a file (Open
//! file…, a drop, the command line, Open Recent itself) and of a session (Open Session…)
//! moves it to the top; entries are compared by their canonical path, so the same file
//! reached through another path (a symlink, `..`) appears once. The menu shows short names
//! (the file name; the parent folder is added when two entries have the same name) with the
//! full path as the tooltip, and `Clear list`. The same list drops down from the `Recent ▾`
//! button of the Open file explorer.

use std::path::{Path, PathBuf};

use eframe::egui;
use serde::{Deserialize, Serialize};

/// Entries kept.
pub const MAX_RECENT: usize = 10;

/// The recent-files list, most recent first.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RecentFiles(Vec<PathBuf>);

/// What the user picked in an Open Recent menu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecentAction {
    /// Open this entry.
    Open(PathBuf),
    /// `Clear list`.
    Clear,
}

/// The form a newly opened `p` is stored in: canonical when the file exists, else absolute.
/// Only the new path is resolved (stored entries are in this form already), so a dead
/// network mount in the list does not block the UI.
fn key(p: &Path) -> PathBuf {
    std::fs::canonicalize(p)
        .or_else(|_| std::path::absolute(p))
        .map(plain)
        .unwrap_or_else(|_| p.to_path_buf())
}

/// Windows' `canonicalize` gives verbatim paths (`\\?\C:\…`, `\\?\UNC\srv\…`): the usual
/// form is kept instead, for the menu, the document's source path and sessions.
pub(crate) fn plain(p: PathBuf) -> PathBuf {
    #[cfg(windows)]
    if let Some(s) = p.to_str().and_then(strip_verbatim) {
        return PathBuf::from(s);
    }
    p
}

/// `\\?\C:\dir` → `C:\dir`, `\\?\UNC\srv\share` → `\\srv\share`; `None` for other
/// paths (also verbatim forms without a drive letter, which have no plain spelling).
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn strip_verbatim(s: &str) -> Option<String> {
    let rest = s.strip_prefix(r"\\?\")?;
    if let Some(unc) = rest.strip_prefix(r"UNC\") {
        return Some(format!(r"\\{unc}"));
    }
    let b = rest.as_bytes();
    (b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':').then(|| rest.to_string())
}

impl RecentFiles {
    /// A list of stored `paths` (most recent first): empty paths and repeated entries are
    /// dropped, at most [`MAX_RECENT`] are kept. The paths are taken as they are (no file
    /// system access: a missing entry is dealt with when it is opened).
    pub fn from_paths(paths: impl IntoIterator<Item = PathBuf>) -> RecentFiles {
        let mut v: Vec<PathBuf> = Vec::new();
        for p in paths {
            if !p.as_os_str().is_empty() && !v.contains(&p) {
                v.push(p);
            }
        }
        v.truncate(MAX_RECENT);
        RecentFiles(v)
    }

    /// The entries, most recent first.
    #[cfg(test)]
    pub fn paths(&self) -> &[PathBuf] {
        &self.0
    }

    /// No entries.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// `path` was opened: it moves to the top (stored in its canonical form), an older entry
    /// for the same file is dropped, and the list keeps at most [`MAX_RECENT`] entries.
    /// Returns whether the list changed.
    pub fn add(&mut self, path: &Path) -> bool {
        let k = key(path);
        let before = self.0.clone();
        self.0.retain(|p| *p != k);
        self.0.insert(0, k);
        self.0.truncate(MAX_RECENT);
        self.0 != before
    }

    /// Drop the entry `path` (a missing file, as stored in the list). Returns whether it
    /// was there.
    pub fn remove(&mut self, path: &Path) -> bool {
        let n = self.0.len();
        self.0.retain(|p| p != path);
        self.0.len() != n
    }

    /// `Clear list`.
    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// A list read from a settings file: duplicates, empty paths and entries over the cap are
    /// dropped (the file may have been edited by hand); nothing is looked up on disk.
    pub fn sanitized(&self) -> RecentFiles {
        RecentFiles::from_paths(self.0.iter().cloned())
    }

    /// Short display names of the entries, in order: the file name; entries with the same
    /// file name get their parent folder (`name — folder`), and the full path when that is
    /// the same too.
    pub fn labels(&self) -> Vec<String> {
        let name = |p: &Path| {
            p.file_name()
                .map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into())
        };
        let parent = |p: &Path| {
            p.parent()
                .and_then(Path::file_name)
                .map(|n| n.to_string_lossy().into_owned())
        };
        self.0
            .iter()
            .map(|p| {
                let n = name(p);
                let same: Vec<&PathBuf> = self.0.iter().filter(|q| name(q) == n).collect();
                if same.len() < 2 {
                    return n;
                }
                let par = parent(p);
                let same_parent = same.iter().filter(|q| parent(q) == par).count();
                match par {
                    Some(f) if same_parent < 2 => format!("{n} — {f}"),
                    _ => p.display().to_string(),
                }
            })
            .collect()
    }

    /// The items of an Open Recent menu: the entries (short name, full path as tooltip) and
    /// `Clear list`; "No recent files" when empty.
    pub fn menu_items(&self, ui: &mut egui::Ui) -> Option<RecentAction> {
        let mut action = None;
        if self.is_empty() {
            ui.add_enabled(false, egui::Button::new("No recent files"));
        }
        for (p, label) in self.0.iter().zip(self.labels()) {
            if ui
                .button(label)
                .on_hover_text(p.display().to_string())
                .clicked()
            {
                action = Some(RecentAction::Open(p.clone()));
                ui.close();
            }
        }
        ui.separator();
        if ui
            .add_enabled(!self.is_empty(), egui::Button::new("Clear list"))
            .on_hover_text("Forget the recent files")
            .clicked()
        {
            action = Some(RecentAction::Clear);
            ui.close();
        }
        action
    }
}

/// `path` is a session file (opened with Open Session, not as a signal).
pub fn is_session(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(sa_session::EXTENSION))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("sa-recent-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn touch(p: &Path) -> PathBuf {
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(p, b"x").unwrap();
        plain(std::fs::canonicalize(p).unwrap())
    }

    #[test]
    fn most_recent_first_dedupe_and_cap() {
        let d = tmp("order");
        let files: Vec<PathBuf> = (0..12)
            .map(|i| touch(&d.join(format!("f{i}.wav"))))
            .collect();
        let mut r = RecentFiles::default();
        assert!(r.add(&files[0]));
        assert!(r.add(&files[1]));
        assert_eq!(
            r.paths(),
            &files[..2].iter().rev().cloned().collect::<Vec<_>>()[..]
        );
        // Opening an entry again moves it to the top, once.
        assert!(r.add(&files[0]));
        assert_eq!(r.paths(), &[files[0].clone(), files[1].clone()]);
        assert!(!r.add(&files[0]), "already on top: no change");
        // The same file through another path (`dir/../dir/f1.wav`) is the same entry.
        let other = d.join("..").join(d.file_name().unwrap()).join("f1.wav");
        r.add(&other);
        assert_eq!(r.paths(), &[files[1].clone(), files[0].clone()]);
        // At most ten entries; the oldest go.
        for f in &files {
            r.add(f);
        }
        assert_eq!(r.paths().len(), MAX_RECENT);
        assert_eq!(r.paths()[0], files[11]);
        assert_eq!(r.paths()[9], files[2]);
        assert!(!r.paths().contains(&files[0]) && !r.paths().contains(&files[1]));
        // Remove and clear.
        assert!(r.remove(&files[5]));
        assert!(!r.remove(&files[5]));
        assert_eq!(r.paths().len(), MAX_RECENT - 1);
        r.clear();
        assert!(r.is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A missing file is kept by its absolute path (it may come back) and can be removed.
    #[test]
    fn missing_file_entry() {
        let d = tmp("missing");
        let f = touch(&d.join("gone.wav"));
        let mut r = RecentFiles::default();
        r.add(&f);
        std::fs::remove_file(&f).unwrap();
        assert!(!r.paths()[0].exists());
        // Adding the same (now missing) path again does not duplicate it.
        r.add(&f);
        assert_eq!(r.paths().len(), 1);
        assert!(r.remove(&f));
        assert!(r.is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn labels_disambiguate_equal_names() {
        let r = RecentFiles(vec![
            PathBuf::from("/a/one/rec.wav"),
            PathBuf::from("/a/two/rec.wav"),
            PathBuf::from("/a/x.wav"),
            PathBuf::from("/b/one/rec.wav"),
        ]);
        assert_eq!(
            r.labels(),
            vec![
                "/a/one/rec.wav".to_string(),
                "rec.wav — two".into(),
                "x.wav".into(),
                "/b/one/rec.wav".into(),
            ]
        );
        assert!(is_session(Path::new("/s/w.sasession")));
        assert!(is_session(Path::new("/s/w.SASESSION")));
        assert!(!is_session(Path::new("/s/w.wav")));
    }

    #[test]
    fn verbatim_windows_paths_get_their_usual_form() {
        assert_eq!(
            strip_verbatim(r"\\?\C:\rec\a.wav").as_deref(),
            Some(r"C:\rec\a.wav")
        );
        assert_eq!(
            strip_verbatim(r"\\?\UNC\srv\share\a.wav").as_deref(),
            Some(r"\\srv\share\a.wav")
        );
        assert_eq!(strip_verbatim(r"\\?\Volume{x}\a.wav"), None);
        assert_eq!(strip_verbatim(r"C:\rec\a.wav"), None);
        assert_eq!(strip_verbatim("/home/a.wav"), None);
        // Elsewhere `plain` leaves paths alone.
        #[cfg(not(windows))]
        assert_eq!(
            plain(PathBuf::from(r"\\?\C:\a.wav")),
            PathBuf::from(r"\\?\C:\a.wav")
        );
    }

    /// Loading a list does not touch the disk: entries that do not exist (a dead mount)
    /// stay as stored, in order.
    #[test]
    fn loading_keeps_entries_as_stored() {
        let v = vec![
            PathBuf::from("/nowhere/mount/b.wav"),
            PathBuf::from("relative/a.wav"),
        ];
        assert_eq!(RecentFiles(v.clone()).sanitized().paths(), &v[..]);
    }

    #[test]
    fn sanitized_drops_duplicates_empties_and_extra_entries() {
        let mut v: Vec<PathBuf> = (0..14)
            .map(|i| PathBuf::from(format!("/nowhere/f{i}")))
            .collect();
        v.insert(1, PathBuf::from("/nowhere/f0"));
        v.insert(2, PathBuf::new());
        let r = RecentFiles(v).sanitized();
        assert_eq!(r.paths().len(), MAX_RECENT);
        assert_eq!(r.paths()[0], PathBuf::from("/nowhere/f0"));
        assert_eq!(r.paths()[1], PathBuf::from("/nowhere/f1"));
    }
}
