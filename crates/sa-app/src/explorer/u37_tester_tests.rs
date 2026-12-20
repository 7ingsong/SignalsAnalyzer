//! Tester, U-37 (GitHub #41): the Open file explorer's `Drives ▾` menu and `This PC` level.
//!
//! * ⬆ from a deep folder walks up to the root and then to This PC (the root highlighted);
//!   ⬅ Back walks the same way down again, This PC included.
//! * The path field: `This PC` in any letter case and with blanks around opens the level; a
//!   near miss (`This  PC`, `ThisPC`) puts the folder back; a real folder typed at This PC
//!   leaves it. An Enter in the path field that leads to This PC does not also open the
//!   highlighted volume (the listing is not there yet); the next Enter does.
//! * The `Drives ▾` menu, clicked item by item: the volumes in the order of
//!   [`volumes::list_volumes`] (root first, home last, no duplicates), then `This PC`; each
//!   navigates there; `Recent ▾` is still there next to it.
//! * The `This PC` rows: one folder row per volume, kinds labelled, kept by the `Signals`
//!   filter, found by the search.
//! * `mounted_dirs` over a `/Volumes`-like folder: a link to `/`, a dead link, a link to a
//!   folder, files, hidden folders, an unreadable folder, case-insensitive order.
//! * `probe_parallel` with fake probes: parallel (not serial), order kept, an empty list, a
//!   zero wait, the pending set across calls and its release.

use super::volumes::{self, Pending, Volume, VolumeKind, probe_parallel};
use super::*;
use crate::ui_kit::harness::Harness;
use eframe::egui::{Pos2, pos2};

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u37t-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap()
}

fn draw(h: &mut Harness, ex: &mut Explorer, ev: Vec<egui::Event>) -> Option<ExplorerAction> {
    let mut act = None;
    h.frame(ev, &mut |ui| {
        if let Some(a) = ex.ui(ui.ctx()) {
            act = Some(a);
        }
    });
    act
}

fn settle(h: &mut Harness, ex: &mut Explorer) {
    let t0 = Instant::now();
    loop {
        draw(h, ex, Vec::new());
        if !ex.busy() {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(20), "listing");
        std::thread::sleep(Duration::from_millis(5));
    }
    draw(h, ex, Vec::new());
}

fn click(h: &mut Harness, ex: &mut Explorer, p: Pos2) -> Option<ExplorerAction> {
    let mut act = None;
    h.click(p, egui::PointerButton::Primary, &mut |ui| {
        if let Some(a) = ex.ui(ui.ctx()) {
            act = Some(a);
        }
    });
    act
}

fn key(h: &mut Harness, ex: &mut Explorer, k: egui::Key) -> Option<ExplorerAction> {
    let mut act = None;
    h.key(k, &mut |ui| {
        if let Some(a) = ex.ui(ui.ctx()) {
            act = Some(a);
        }
    });
    act
}

fn anchor(h: &Harness, name: &str) -> egui::Rect {
    crate::tour::find_anchor(&h.ctx, name, None).unwrap_or_else(|| panic!("{name}"))
}

/// The ⬅ button: one button (the ⬆'s width) and the item spacing left of ⬆.
fn back_pos(h: &Harness) -> Pos2 {
    let up = anchor(h, "explorer:up");
    let gap = h.ctx.style_of(egui::Theme::Dark).spacing.item_spacing.x;
    pos2(up.center().x - up.width() - gap, up.center().y)
}

/// A point inside the path field (right of `Recent ▾`).
fn path_field_pos(h: &Harness) -> Pos2 {
    let r = anchor(h, "explorer:recent");
    pos2(r.right() + 60.0, r.center().y)
}

fn new_explorer(start: &Path) -> (Harness, Explorer) {
    let mut ex = Explorer::new(false);
    let mut h = Harness::new();
    crate::tour::set_active(&h.ctx, true);
    ex.show();
    ex.go(start.to_path_buf());
    ex.back.clear();
    settle(&mut h, &mut ex);
    (h, ex)
}

/// Type `text` into the path field (replacing it) and press Enter there.
fn enter_path(h: &mut Harness, ex: &mut Explorer, text: &str) -> Option<ExplorerAction> {
    let p = path_field_pos(h);
    click(h, ex, p);
    ex.path_text = text.to_string();
    draw(h, ex, Vec::new());
    key(h, ex, egui::Key::Enter)
}

#[test]
fn u37t_up_to_this_pc_and_back_down() {
    let d = tmp("deep");
    let deep = d.join("a").join("b");
    std::fs::create_dir_all(&deep).unwrap();
    let (mut h, mut ex) = new_explorer(&deep);
    let chain: Vec<PathBuf> = deep.ancestors().map(Path::to_path_buf).collect();
    // ⬆ through every parent to the root, then This PC.
    for want in chain.iter().skip(1) {
        let p = anchor(&h, "explorer:up").center();
        click(&mut h, &mut ex, p);
        settle(&mut h, &mut ex);
        assert_eq!(ex.dir(), want.as_path());
        assert_eq!(ex.path_text, want.display().to_string());
    }
    let root = chain.last().unwrap().clone();
    let p = anchor(&h, "explorer:up").center();
    click(&mut h, &mut ex, p);
    settle(&mut h, &mut ex);
    assert!(ex.at_this_pc());
    assert_eq!(ex.path_text, THIS_PC);
    // The root in the volumes' plain form (on Windows the canonical temp folder is a
    // verbatim `\\?\C:\…` path; This PC lists `C:\`).
    let root_row = crate::recent::plain(root.clone());
    assert_eq!(
        ex.pc_selected.as_ref(),
        Some(&root_row),
        "the root highlighted"
    );
    assert!(
        ex.entries.iter().any(|e| e.path == root_row),
        "{root_row:?} among {:?}",
        ex.entries.iter().map(|e| &e.path).collect::<Vec<_>>()
    );
    // ⬅ Back: the root, then each folder down to where we started.
    let mut down: Vec<PathBuf> = chain.clone();
    down.reverse();
    for want in &down {
        let p = back_pos(&h);
        click(&mut h, &mut ex, p);
        settle(&mut h, &mut ex);
        assert_eq!(ex.dir(), want.as_path(), "Back");
        assert!(!ex.entries.is_empty() || want == &deep, "{want:?} listed");
    }
    assert!(ex.back.is_empty());
    // Back to This PC after a detour through the menu's level: Back from a volume returns
    // to This PC and lists the volumes again.
    ex.go(PathBuf::new());
    settle(&mut h, &mut ex);
    ex.go(root.clone());
    settle(&mut h, &mut ex);
    let p = back_pos(&h);
    click(&mut h, &mut ex, p);
    settle(&mut h, &mut ex);
    assert!(ex.at_this_pc() && ex.path_text == THIS_PC);
    let want: Vec<PathBuf> = volumes::list_volumes()
        .into_iter()
        .map(|v| v.path)
        .collect();
    let got: Vec<PathBuf> = ex.entries.iter().map(|e| e.path.clone()).collect();
    assert_eq!(got, want);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn u37t_path_field_this_pc_variants_and_enter_timing() {
    let d = tmp("field");
    let (mut h, mut ex) = new_explorer(&d);
    for text in ["This PC", "this pc", "THIS PC", "  This PC  ", "tHiS pC"] {
        ex.go(d.clone());
        settle(&mut h, &mut ex);
        let act = enter_path(&mut h, &mut ex, text);
        assert!(act.is_none(), "{text:?}: no file opened");
        settle(&mut h, &mut ex);
        assert!(ex.at_this_pc(), "{text:?} opens This PC");
        assert_eq!(ex.path_text, THIS_PC, "{text:?}: the field reads This PC");
        assert!(!ex.entries.is_empty(), "{text:?}: volumes listed");
    }
    // Near misses: the folder comes back in the field, nothing changes.
    ex.go(d.clone());
    settle(&mut h, &mut ex);
    for text in ["This  PC", "ThisPC", "This PC/", "This PC x"] {
        let act = enter_path(&mut h, &mut ex, text);
        settle(&mut h, &mut ex);
        assert!(act.is_none());
        assert_eq!(ex.dir(), d.as_path(), "{text:?}: stays");
        assert_eq!(
            ex.path_text,
            d.display().to_string(),
            "{text:?}: field reset"
        );
    }
    // A real folder typed at This PC leaves it.
    ex.go(PathBuf::new());
    settle(&mut h, &mut ex);
    enter_path(&mut h, &mut ex, &d.display().to_string());
    settle(&mut h, &mut ex);
    assert_eq!(ex.dir(), d.as_path());
    // Enter timing: This PC with a volume highlighted, reached by an Enter in the path field;
    // that Enter does not open the volume, the next one (field not focused) does.
    let first = volumes::list_volumes()[0].path.clone();
    ex.pc_selected = Some(first.clone());
    let act = enter_path(&mut h, &mut ex, THIS_PC);
    assert!(act.is_none());
    settle(&mut h, &mut ex);
    assert!(
        ex.at_this_pc(),
        "the path field's Enter only opened This PC"
    );
    assert_eq!(ex.pc_selected.as_ref(), Some(&first));
    click(&mut h, &mut ex, Harness::nowhere());
    key(&mut h, &mut ex, egui::Key::Enter);
    settle(&mut h, &mut ex);
    assert_eq!(ex.dir(), first.as_path(), "the next Enter opens it");
    // At This PC without a highlighted row Enter does nothing; ↓ highlights the first.
    ex.go(PathBuf::new());
    ex.pc_selected = None;
    settle(&mut h, &mut ex);
    key(&mut h, &mut ex, egui::Key::Enter);
    settle(&mut h, &mut ex);
    assert!(ex.at_this_pc());
    key(&mut h, &mut ex, egui::Key::ArrowDown);
    assert_eq!(ex.pc_selected.as_ref(), Some(&first));
    key(&mut h, &mut ex, egui::Key::ArrowUp);
    assert_eq!(ex.pc_selected.as_ref(), Some(&first), "stays on the first");
    let _ = std::fs::remove_dir_all(&d);
}

/// Selected file `a.wav` in `d`, then `target` typed in the path field + Enter: the action
/// returned and the explorer.
fn enter_path_with_a_selected_file(
    name: &str,
    target: Option<&str>,
) -> (Option<ExplorerAction>, PathBuf, Explorer) {
    let d = tmp(name);
    let other = d.join("other");
    std::fs::create_dir_all(&other).unwrap();
    let f = d.join("a.wav");
    let x: Vec<f32> = (0..800).map(|i| (i as f32 * 0.1).sin()).collect();
    sa_io::write_wav_file(&f, &x.into(), 8000.0, sa_io::WavSampleFormat::Pcm16).unwrap();
    let (mut h, mut ex) = new_explorer(&d);
    ex.select(f.clone());
    settle(&mut h, &mut ex);
    let t = target.map_or_else(|| other.display().to_string(), str::to_string);
    let act = enter_path(&mut h, &mut ex, &t);
    settle(&mut h, &mut ex);
    (act, d, ex)
}

/// U-37: an Enter in the path field that goes to `This PC` does not also open the file
/// selected in the folder shown before.
#[test]
fn u37t_path_field_this_pc_does_not_open_the_selected_file() {
    let (act, d, ex) = enter_path_with_a_selected_file("sel-pc", Some(THIS_PC));
    assert_eq!(
        act, None,
        "Enter in the path field (This PC) opened the selected file"
    );
    assert!(ex.open && ex.at_this_pc());
    let _ = std::fs::remove_dir_all(&d);
}

/// Pre-existing (also on main before U-37): an Enter in the path field that goes to another
/// folder also opens the file selected in the folder shown before (the list's Enter = Ok runs
/// in the same frame, the field having just given up the focus).
#[test]
fn path_field_folder_enter_does_not_open_the_selected_file() {
    let (act, d, ex) = enter_path_with_a_selected_file("sel-dir", None);
    assert_eq!(
        act, None,
        "Enter in the path field (a folder) opened the selected file"
    );
    assert!(ex.open);
    assert_eq!(ex.dir(), d.join("other").as_path());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn u37t_drives_menu_lists_volumes_then_this_pc_and_navigates() {
    let d = tmp("menu");
    let (mut h, mut ex) = new_explorer(&d);
    let vols = volumes::list_volumes();
    assert!(!vols.is_empty());
    // Root first (Unix), home last unless it is a volume itself, no duplicates.
    #[cfg(unix)]
    assert_eq!(vols[0].path, PathBuf::from("/"));
    let paths: std::collections::HashSet<_> = vols.iter().map(|v| v.path.clone()).collect();
    assert_eq!(paths.len(), vols.len(), "no duplicates");
    if let Some(home) = volumes::home_dir() {
        let i = vols
            .iter()
            .position(|v| v.path == home)
            .expect("home listed");
        assert!(
            i == vols.len() - 1 || vols[i].kind != VolumeKind::Home,
            "home last"
        );
        assert_eq!(
            vols.iter().filter(|v| v.kind == VolumeKind::Home).count(),
            usize::from(vols[i].kind == VolumeKind::Home)
        );
    }
    assert!(
        vols.iter()
            .filter(|v| v.kind == VolumeKind::Volume)
            .all(|v| v.path.is_absolute())
    );
    // Click down the opened menu, one row height at a time: every item that navigates, in
    // order, without repeats.
    let drives = anchor(&h, "explorer:drives");
    let row = h.ctx.style_of(egui::Theme::Dark).spacing.interact_size.y;
    let mut seen: Vec<PathBuf> = Vec::new();
    let mut y = drives.bottom() + 2.0;
    let end = drives.bottom() + (vols.len() as f32 + 3.0) * (row + 8.0) + 40.0;
    while y < end {
        ex.go(d.clone());
        settle(&mut h, &mut ex);
        click(&mut h, &mut ex, drives.center());
        settle(&mut h, &mut ex);
        click(&mut h, &mut ex, pos2(drives.left() + 30.0, y));
        settle(&mut h, &mut ex);
        if ex.dir() != d.as_path() && seen.last().map(PathBuf::as_path) != Some(ex.dir()) {
            seen.push(ex.dir().to_path_buf());
        }
        y += 3.0;
    }
    let mut want: Vec<PathBuf> = vols.iter().map(|v| v.path.clone()).collect();
    want.push(PathBuf::new());
    assert_eq!(seen, want, "the menu's items in order, then This PC");
    // Recent ▾ is still in the row.
    assert!(crate::tour::find_anchor(&h.ctx, "explorer:recent", None).is_some());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn u37t_this_pc_rows_filter_and_search() {
    let v = vec![
        Volume {
            name: "/".into(),
            path: PathBuf::from("/"),
            kind: VolumeKind::Drive,
        },
        Volume {
            name: "Backup SSD".into(),
            path: PathBuf::from("/Volumes/Backup SSD"),
            kind: VolumeKind::Volume,
        },
        Volume {
            name: "Home".into(),
            path: PathBuf::from("/Users/x"),
            kind: VolumeKind::Home,
        },
    ];
    let e = volume_entries(&v);
    assert_eq!(e.len(), 3);
    assert!(e.iter().all(|x| x.is_dir && !x.signal && x.size == 0));
    let kinds: Vec<&str> = e.iter().map(|x| x.kind.as_str()).collect();
    assert_eq!(kinds, ["Drive", "Volume", "Home folder"]);
    assert_eq!(
        filter_indices(&e, "", true),
        [0, 1, 2],
        "Signals filter keeps them"
    );
    assert_eq!(filter_indices(&e, "ssd", true), [1], "search by name");
    assert_eq!(filter_indices(&e, "  BACKUP ", false), [1]);
    assert!(volume_entries(&[]).is_empty());
    assert_eq!(dir_text(Path::new("")), THIS_PC);
    assert_eq!(dir_text(Path::new("/")), "/");
}

#[cfg(unix)]
#[test]
fn u37t_mounted_dirs_over_a_volumes_like_folder() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let d = tmp("vols");
    let target = tmp("vols-target");
    for n in [
        "usb",
        "Backup SSD",
        "alpha",
        "Zeta",
        "Ünïcode Disk",
        ".Trashes",
        ".fseventsd",
    ] {
        std::fs::create_dir_all(d.join(n)).unwrap();
    }
    std::fs::write(d.join("notes.txt"), b"x").unwrap();
    std::fs::write(d.join(".DS_Store"), b"x").unwrap();
    symlink("/", d.join("Macintosh HD")).unwrap();
    symlink(d.join("nowhere"), d.join("Dead Link")).unwrap();
    symlink(&target, d.join("Linked Folder")).unwrap();
    let locked = d.join("Locked");
    std::fs::create_dir_all(&locked).unwrap();
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
    use super::volumes::mounted_dirs;
    let v = mounted_dirs(&d);
    let names: Vec<&str> = v.iter().map(|x| x.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "alpha",
            "Backup SSD",
            "Locked",
            "usb",
            "Zeta",
            "Ünïcode Disk"
        ],
        "folders only, by name, case-insensitive; links, files, hidden left out"
    );
    assert!(v.iter().all(|x| x.kind == VolumeKind::Volume));
    assert!(v.iter().all(|x| x.path == d.join(&x.name)));
    // The parent itself a link to the folder: read through it. A file or nothing: empty.
    let via = tmp("vols-link").join("via");
    symlink(&d, &via).unwrap();
    assert_eq!(mounted_dirs(&via).len(), v.len());
    assert!(mounted_dirs(&d.join("notes.txt")).is_empty());
    assert!(mounted_dirs(&d.join("Dead Link")).is_empty());
    assert!(mounted_dirs(Path::new("")).is_empty());
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
    let _ = std::fs::remove_dir_all(&d);
    let _ = std::fs::remove_dir_all(&target);
    let _ = std::fs::remove_dir_all(via.parent().unwrap());
}

#[test]
fn u37t_probe_parallel_with_fake_probes() {
    static PENDING: std::sync::LazyLock<Pending> = std::sync::LazyLock::new(Pending::default);
    let cands = |n: usize, tag: &str| -> Vec<PathBuf> {
        (0..n).map(|i| PathBuf::from(format!("{tag}{i}"))).collect()
    };
    // Empty: nothing, at once.
    let t0 = Instant::now();
    assert!(probe_parallel(Vec::new(), |_| true, Duration::from_secs(5), &PENDING).is_empty());
    assert!(t0.elapsed() < Duration::from_millis(500));
    // 20 probes of 150 ms each within a 2 s wait: run in parallel (serial would be 3 s), all
    // answered; the answers come back in reverse order and the order of the list stays.
    let c = cands(20, "par");
    let t0 = Instant::now();
    let got = probe_parallel(
        c.clone(),
        |p| {
            let i: u64 = p.to_str().unwrap()[3..].parse().unwrap();
            std::thread::sleep(Duration::from_millis(150 + (20 - i) * 5));
            !i.is_multiple_of(3)
        },
        Duration::from_secs(2),
        &PENDING,
    );
    assert!(
        t0.elapsed() < Duration::from_millis(1500),
        "{:?}",
        t0.elapsed()
    );
    let want: Vec<PathBuf> = c
        .iter()
        .enumerate()
        .filter(|(i, _)| !i.is_multiple_of(3))
        .map(|(_, p)| p.clone())
        .collect();
    assert_eq!(got, want);
    assert!(c.iter().all(|p| !PENDING.contains(p)), "all released");
    // A zero wait: everything listed (nobody answered yet), nothing waited for.
    let c = cands(3, "zero");
    let t0 = Instant::now();
    let got = probe_parallel(
        c.clone(),
        |_| {
            std::thread::sleep(Duration::from_millis(300));
            false
        },
        Duration::ZERO,
        &PENDING,
    );
    assert_eq!(got, c);
    assert!(t0.elapsed() < Duration::from_millis(250));
    // While those probes still run they are pending: a second call lists them without
    // probing; once they finish they are released and probed again (and dropped).
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let n = calls.clone();
    let got = probe_parallel(
        c.clone(),
        move |_| {
            n.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            false
        },
        Duration::from_millis(100),
        &PENDING,
    );
    assert_eq!(got, c);
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    let t0 = Instant::now();
    while c.iter().any(|p| PENDING.contains(p)) {
        assert!(t0.elapsed() < Duration::from_secs(5), "released");
        std::thread::sleep(Duration::from_millis(10));
    }
    let n = calls.clone();
    let got = probe_parallel(
        c.clone(),
        move |_| {
            n.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            false
        },
        Duration::from_secs(2),
        &PENDING,
    );
    assert!(got.is_empty());
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 3);
    // A slow probe answering just inside the wait is taken (dropped if it says no).
    let got = probe_parallel(
        vec![PathBuf::from("late-no"), PathBuf::from("late-yes")],
        |p| {
            std::thread::sleep(Duration::from_millis(100));
            p.ends_with("late-yes")
        },
        Duration::from_millis(400),
        &PENDING,
    );
    assert_eq!(got, vec![PathBuf::from("late-yes")]);
}
