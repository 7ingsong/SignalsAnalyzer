//! U-37 (GitHub #41): the volumes of the computer for the Open file explorer — the
//! `Drives ▾` menu and the `This PC` level that ⬆ reaches from a root.
//!
//! * Windows: the drive letters of `GetLogicalDrives` (missing letters are never touched).
//!   Each is probed on its own thread with a time limit ([`probe_parallel`]), with the
//!   thread's critical-error boxes off (no "There is no disk in the drive" dialog): only a
//!   letter whose root is gone (`ERROR_PATH_NOT_FOUND`, `ERROR_INVALID_DRIVE`) is dropped;
//!   one that does not answer in time (a dead network share, a slow floppy), a disconnected
//!   network drive and an empty card reader / optical drive are listed, as in Explorer. A
//!   letter whose probe of an earlier listing still runs is listed without a new probe.
//! * macOS: `/` (named after the `/Volumes` link to it, e.g. `Macintosh HD`) and the folders
//!   of `/Volumes` (external disks, pen drives, disk images, network shares).
//! * Linux: `/` and the folders of `/media/$USER`, `/run/media/$USER` and `/mnt`.
//! * Everywhere: the home folder last.
//!
//! Only directory listings of the mount folders and links are read on Unix (the mounted
//! volumes themselves are not touched), so an ejected or dead volume cannot block. The
//! explorer still calls [`list_volumes`] from a background job.

use std::path::{Path, PathBuf};
use std::time::Duration;

/// What a volume is (the Type/Ext column).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VolumeKind {
    /// The system root (`/`) or a Windows drive letter.
    Drive,
    /// A mounted volume (`/Volumes/…`, `/media/$USER/…`, `/mnt/…`).
    Volume,
    /// The home folder.
    Home,
}

impl VolumeKind {
    /// The Type/Ext column text.
    pub fn label(self) -> &'static str {
        match self {
            VolumeKind::Drive => "Drive",
            VolumeKind::Volume => "Volume",
            VolumeKind::Home => "Home folder",
        }
    }
}

/// A volume (or the home folder) the explorer can go to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Volume {
    /// Shown name (`C:`, `Macintosh HD`, `USB-STICK`, `Home`).
    pub name: String,
    /// Its root folder.
    pub path: PathBuf,
    pub kind: VolumeKind,
}

/// How long the Windows drive probes are waited for before the unanswered letters are listed.
#[cfg_attr(not(windows), allow(dead_code))]
const PROBE_WAIT: Duration = Duration::from_millis(400);

/// The volumes of this computer, then the home folder (no duplicates).
pub fn list_volumes() -> Vec<Volume> {
    let mut out = platform_volumes();
    if let Some(h) = home_dir() {
        out.push(Volume {
            name: "Home".into(),
            path: h,
            kind: VolumeKind::Home,
        });
    }
    dedup(out)
}

/// The home folder (`HOME`, on Windows `USERPROFILE`).
pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
}

/// Drop later entries with a path already listed.
fn dedup(v: Vec<Volume>) -> Vec<Volume> {
    let mut seen = std::collections::HashSet::new();
    v.into_iter()
        .filter(|x| seen.insert(x.path.clone()))
        .collect()
}

/// Windows calls (the only unsafe code of the explorer).
#[cfg(windows)]
#[allow(unsafe_code)]
mod win {
    use windows_sys::Win32::Storage::FileSystem::GetLogicalDrives;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        SEM_FAILCRITICALERRORS, SEM_NOOPENFILEERRORBOX, SetThreadErrorMode,
    };

    /// Bit `n` set: drive letter `A + n` exists (0 on failure).
    pub fn logical_drives() -> u32 {
        // SAFETY: no arguments and no pointers; it only returns a bitmask.
        unsafe { GetLogicalDrives() }
    }

    /// No critical-error / file-open message boxes for this thread (an empty floppy, optical
    /// drive or card reader then fails quietly instead of asking the user).
    pub fn quiet_errors() {
        let mut old = 0u32;
        // SAFETY: `old` is a valid, writable u32 for the call; the mode affects only the
        // calling thread (a probe thread of our own).
        unsafe {
            SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, &mut old);
        }
    }
}

/// Letters whose probe still runs (a dead network share): listed without a new probe.
#[cfg(windows)]
static PENDING: std::sync::LazyLock<Pending> = std::sync::LazyLock::new(Pending::default);

#[cfg(windows)]
fn platform_volumes() -> Vec<Volume> {
    let mask = win::logical_drives();
    let letters: Vec<PathBuf> = (0u8..26)
        .filter(|i| mask & (1 << i) != 0)
        .map(|i| PathBuf::from(format!("{}:\\", char::from(b'A' + i))))
        .collect();
    probe_parallel(letters, windows_drive_exists, PROBE_WAIT, &PENDING)
        .into_iter()
        .map(|p| Volume {
            name: p.to_string_lossy().trim_end_matches('\\').to_string(),
            path: p,
            kind: VolumeKind::Drive,
        })
        .collect()
}

/// A drive letter is listed unless its root is gone (`ERROR_PATH_NOT_FOUND` = 3,
/// `ERROR_INVALID_DRIVE` = 15): "not ready", access denied, a disconnected network drive
/// stay. Without message boxes.
#[cfg(windows)]
fn windows_drive_exists(p: &Path) -> bool {
    win::quiet_errors();
    match std::fs::metadata(p) {
        Ok(_) => true,
        Err(e) => !matches!(e.raw_os_error(), Some(3) | Some(15)),
    }
}

#[cfg(target_os = "macos")]
fn platform_volumes() -> Vec<Volume> {
    let vols = Path::new("/Volumes");
    // The link to `/` in /Volumes carries the system volume's name.
    let root_name = std::fs::read_dir(vols)
        .into_iter()
        .flatten()
        .flatten()
        // Links only (from the listing's d_type): a mount point is never touched, so a dead
        // network share cannot hang here.
        .filter(|e| e.file_type().is_ok_and(|t| t.is_symlink()))
        .find(|e| std::fs::read_link(e.path()).is_ok_and(|t| t == Path::new("/")))
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .unwrap_or_else(|| "/".into());
    let mut out = vec![Volume {
        name: root_name,
        path: PathBuf::from("/"),
        kind: VolumeKind::Drive,
    }];
    out.extend(mounted_dirs(vols));
    out
}

#[cfg(all(unix, not(target_os = "macos")))]
fn platform_volumes() -> Vec<Volume> {
    let mut out = vec![Volume {
        name: "/".into(),
        path: PathBuf::from("/"),
        kind: VolumeKind::Drive,
    }];
    if let Some(user) = std::env::var_os("USER").filter(|u| !u.is_empty()) {
        out.extend(mounted_dirs(&Path::new("/media").join(&user)));
        out.extend(mounted_dirs(&Path::new("/run/media").join(&user)));
    }
    out.extend(mounted_dirs(Path::new("/mnt")));
    out
}

#[cfg(not(any(windows, unix)))]
fn platform_volumes() -> Vec<Volume> {
    Vec::new()
}

/// The folders in `parent` (mount points), by name: not hidden, not links (the `/Volumes`
/// link to `/`), read from the directory listing only — the mounted volumes are not touched.
#[cfg_attr(windows, allow(dead_code))]
pub fn mounted_dirs(parent: &Path) -> Vec<Volume> {
    let Ok(rd) = std::fs::read_dir(parent) else {
        return Vec::new();
    };
    let mut out: Vec<Volume> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            (!name.starts_with('.')).then(|| Volume {
                name,
                path: e.path(),
                kind: VolumeKind::Volume,
            })
        })
        .collect();
    out.sort_by_key(|v| v.name.to_lowercase());
    out
}

/// Candidates whose probe thread still runs ([`probe_parallel`]).
#[derive(Debug, Default)]
pub struct Pending(std::sync::Mutex<std::collections::HashSet<PathBuf>>);

impl Pending {
    fn lock(&self) -> std::sync::MutexGuard<'_, std::collections::HashSet<PathBuf>> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// `p` is being probed (tests).
    #[cfg(test)]
    pub fn contains(&self, p: &Path) -> bool {
        self.lock().contains(p)
    }
}

/// Probe each candidate on its own thread; keep those that answer `true` and those that do
/// not answer within `wait` (the threads of the late ones finish on their own). A candidate
/// whose probe from an earlier call still runs (in `pending`) is kept without a new probe, so
/// a dead network share never collects threads.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn probe_parallel<F>(
    cands: Vec<PathBuf>,
    probe: F,
    wait: Duration,
    pending: &'static Pending,
) -> Vec<PathBuf>
where
    F: Fn(&Path) -> bool + Send + Sync + 'static,
{
    let probe = std::sync::Arc::new(probe);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut answer = vec![None; cands.len()];
    for (i, c) in cands.iter().enumerate() {
        if !pending.lock().insert(c.clone()) {
            answer[i] = Some(true);
            continue;
        }
        let (tx, probe, c) = (tx.clone(), probe.clone(), c.clone());
        std::thread::spawn(move || {
            let ok = probe(&c);
            pending.lock().remove(&c);
            let _ = tx.send((i, ok));
        });
    }
    drop(tx);
    let end = std::time::Instant::now() + wait;
    while let Some(left) = end.checked_duration_since(std::time::Instant::now()) {
        match rx.recv_timeout(left) {
            Ok((i, ok)) => answer[i] = Some(ok),
            // All answered, or the time is up.
            Err(_) => break,
        }
    }
    cands
        .into_iter()
        .zip(answer)
        .filter(|(_, a)| a.unwrap_or(true))
        .map(|(c, _)| c)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn mounted_dirs_lists_folders_only_by_name() {
        let d = std::env::temp_dir().join(format!("sa-u37-mounts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        for n in ["usb", "Backup SSD", ".hidden"] {
            std::fs::create_dir_all(d.join(n)).unwrap();
        }
        std::fs::write(d.join("file.txt"), b"x").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("/", d.join("Macintosh HD")).unwrap();
        let v = mounted_dirs(&d);
        let names: Vec<&str> = v.iter().map(|x| x.name.as_str()).collect();
        assert_eq!(names, ["Backup SSD", "usb"]);
        assert!(v.iter().all(|x| x.kind == VolumeKind::Volume));
        assert_eq!(v[1].path, d.join("usb"));
        assert!(mounted_dirs(&d.join("missing")).is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn probes_keep_present_and_late_drop_missing() {
        static PENDING: std::sync::LazyLock<Pending> = std::sync::LazyLock::new(Pending::default);
        let c: Vec<PathBuf> = ["A", "B", "C", "D"].iter().map(PathBuf::from).collect();
        let t0 = Instant::now();
        let got = probe_parallel(
            c.clone(),
            |p| match p.to_str().unwrap() {
                "A" => false,
                "B" => true,
                // A dead network share: never answers in time.
                "C" => {
                    std::thread::sleep(Duration::from_secs(3));
                    false
                }
                _ => true,
            },
            Duration::from_millis(200),
            &PENDING,
        );
        assert!(t0.elapsed() < Duration::from_secs(2), "not waited out");
        let want: Vec<PathBuf> = ["B", "C", "D"].iter().map(PathBuf::from).collect();
        assert_eq!(got, want);
        // C is still being probed: listed again without a new probe (the probe would say no).
        assert!(PENDING.contains(Path::new("C")));
        assert!(!PENDING.contains(Path::new("A")));
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let n = calls.clone();
        let got = probe_parallel(
            c,
            move |_| {
                n.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                false
            },
            Duration::from_secs(5),
            &PENDING,
        );
        assert_eq!(got, vec![PathBuf::from("C")]);
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            3,
            "C not probed"
        );
        // All answered at once: no wait for the limit.
        let t0 = Instant::now();
        let got = probe_parallel(
            vec![PathBuf::from("X")],
            |_| false,
            Duration::from_secs(5),
            &PENDING,
        );
        assert!(got.is_empty() && t0.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn volumes_start_with_the_root_and_end_with_home() {
        let v = list_volumes();
        assert!(!v.is_empty());
        #[cfg(unix)]
        {
            assert_eq!(v[0].path, PathBuf::from("/"));
            assert_eq!(v[0].kind, VolumeKind::Drive);
        }
        if let Some(h) = home_dir() {
            let last = v.last().unwrap();
            // The home folder unless it is itself a listed volume.
            assert!(last.path == h || v.iter().any(|x| x.path == h));
        }
        let paths: std::collections::HashSet<_> = v.iter().map(|x| x.path.clone()).collect();
        assert_eq!(paths.len(), v.len(), "no duplicates");
    }
}
