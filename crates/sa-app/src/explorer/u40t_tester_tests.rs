//! Tester, U-40 (GitHub #48): the Open file explorer's list sorted by a column.
//!
//! * Golden orders on a real folder (set modified times and sizes; folders; a FIFO and a
//!   dangling link, which have no size / no time) for every column in both directions, with
//!   the `wav & data` and `All files` filters, and on in-memory rows (Unicode names, sizes up to
//!   `u64::MAX`, equal names in different case); the order is total (antisymmetric and
//!   transitive) over mixed rows.
//! * Header clicks with real pointer events: the first direction of each column, the toggle,
//!   switching columns, the arrow painted only on the active title, no arrow and no effect at
//!   `This PC`.
//! * A long folder: after every click the selected file is painted (scrolled into view in the
//!   same frame) at its index in the new order; the arrows walk the shown order and keep the
//!   selection painted; Enter opens the selected file in that order.
//! * Search and filter on the sorted rows; the fast search picks the first match in the shown
//!   order (the newest under Date ▼, the oldest under Date ▲).
//! * Update: a new file lands in its place under Date ▼; changing folder (and ⬆) keeps the
//!   order; an empty folder and a folder of only subfolders.

use super::*;
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect};

/// A headless context that keeps the painted texts of the last frame.
struct H {
    ctx: egui::Context,
    time: f64,
    texts: Vec<(String, Rect)>,
}

fn collect(shapes: &[egui::epaint::ClippedShape]) -> Vec<(String, Rect)> {
    fn walk(s: &egui::Shape, out: &mut Vec<(String, Rect)>) {
        match s {
            egui::Shape::Text(t) => out.push((
                t.galley.text().to_string(),
                t.galley.rect.translate(t.pos.to_vec2()),
            )),
            egui::Shape::Vec(v) => v.iter().for_each(|x| walk(x, out)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    for c in shapes {
        walk(&c.shape, &mut out);
    }
    out
}

impl H {
    fn new() -> H {
        let ctx = egui::Context::default();
        crate::tour::set_active(&ctx, true);
        H {
            ctx,
            time: 0.0,
            texts: Vec::new(),
        }
    }

    fn frame(&mut self, ex: &mut Explorer, events: Vec<Event>) -> Option<ExplorerAction> {
        self.time += 0.05;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1600.0, 1000.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut act = None;
        let out = self.ctx.run_ui(input, |ui| {
            if let Some(a) = ex.ui(ui.ctx()) {
                act = Some(a);
            }
        });
        self.texts = collect(&out.shapes);
        out.drop_without_applying_deltas();
        act
    }

    fn settle(&mut self, ex: &mut Explorer) {
        let t0 = Instant::now();
        loop {
            self.frame(ex, Vec::new());
            if !ex.busy() {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(30), "listing");
            std::thread::sleep(Duration::from_millis(5));
        }
        self.frame(ex, Vec::new());
    }

    fn click_at(&mut self, ex: &mut Explorer, pos: Pos2) -> Option<ExplorerAction> {
        let mut act = self.frame(ex, vec![Event::PointerMoved(pos)]);
        for pressed in [true, false] {
            let a = self.frame(
                ex,
                vec![Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }],
            );
            act = act.or(a);
        }
        // Move away so the next click on the same header is not a double click.
        self.time += 1.0;
        act
    }

    fn header(&mut self, ex: &mut Explorer, key: SortKey) {
        let r = crate::tour::find_anchor(&self.ctx, header_anchor(key), None)
            .unwrap_or_else(|| panic!("header {key:?}"));
        self.click_at(ex, r.center());
    }

    fn key(&mut self, ex: &mut Explorer, key: egui::Key) -> Option<ExplorerAction> {
        let mut act = None;
        for pressed in [true, false] {
            let a = self.frame(
                ex,
                vec![Event::Key {
                    key,
                    physical_key: None,
                    pressed,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                }],
            );
            act = act.or(a);
        }
        act
    }

    /// The painted header titles, left to right.
    fn titles(&self) -> Vec<String> {
        let mut v: Vec<&(String, Rect)> = self
            .texts
            .iter()
            .filter(|(t, _)| {
                ["Name", "Type/Ext", "Size", "Date"]
                    .iter()
                    .any(|h| t == h || t.starts_with(&format!("{h} ")))
            })
            .collect();
        v.sort_by(|a, b| a.1.left().total_cmp(&b.1.left()));
        v.into_iter().map(|(t, _)| t.clone()).collect()
    }
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u40t-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap()
}

fn set_age(p: &Path, now: SystemTime, age: u64) {
    let f = std::fs::File::options()
        .write(true)
        .open(p)
        .unwrap_or_else(|_| std::fs::File::open(p).unwrap());
    f.set_modified(now - Duration::from_secs(age)).unwrap();
}

fn put(p: &Path, bytes: usize, now: SystemTime, age: u64) {
    std::fs::write(p, vec![0u8; bytes]).unwrap();
    set_age(p, now, age);
}

/// A 16-bit WAV of `n` samples (44 + 2 n bytes).
fn wav(p: &Path, n: usize, now: SystemTime, age: u64) {
    sa_io::write_wav_file(
        p,
        &sa_gen::tone(8000.0, n, 100.0, 0.5, 0.0),
        8000.0,
        sa_io::WavSampleFormat::Pcm16,
    )
    .unwrap();
    set_age(p, now, age);
}

fn open_at(h: &mut H, dir: &Path) -> Explorer {
    let mut ex = Explorer::new(false);
    ex.show();
    ex.go(dir.to_path_buf());
    h.settle(&mut ex);
    ex
}

fn ls(key: SortKey, descending: bool) -> ListSort {
    ListSort { key, descending }
}

fn row(name: &str, is_dir: bool, size: u64, mtime: Option<u64>, kind: &str) -> Entry {
    Entry {
        name: name.into(),
        lower: name.to_lowercase(),
        sort_key: name_sort_key(name),
        path: PathBuf::from("/x").join(name),
        is_dir,
        size,
        modified: mtime.map(|s| SystemTime::UNIX_EPOCH + Duration::from_secs(s)),
        kind: kind.into(),
        signal: !is_dir,
        special: false,
    }
}

fn sorted(v: &[Entry], s: ListSort) -> Vec<&str> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    sort_indices(v, &mut idx, s);
    idx.iter().map(|&i| v[i].name.as_str()).collect()
}

const ALL_SORTS: [ListSort; 8] = [
    ListSort {
        key: SortKey::Name,
        descending: false,
    },
    ListSort {
        key: SortKey::Name,
        descending: true,
    },
    ListSort {
        key: SortKey::Type,
        descending: false,
    },
    ListSort {
        key: SortKey::Type,
        descending: true,
    },
    ListSort {
        key: SortKey::Size,
        descending: false,
    },
    ListSort {
        key: SortKey::Size,
        descending: true,
    },
    ListSort {
        key: SortKey::Date,
        descending: false,
    },
    ListSort {
        key: SortKey::Date,
        descending: true,
    },
];

/// Golden orders on a real folder: three folders with set times, signal files of known sizes
/// and times (a size tie and a time tie), a text file, a FIFO (size 0, a time) and a dangling
/// link (no size, no time: listed as Special) — every column in both directions, with
/// `All files` and with `wav & data`.
#[cfg(unix)]
#[test]
fn u40t_golden_orders_on_a_real_folder() {
    let d = tmp("golden");
    let st = std::process::Command::new("mkfifo")
        .arg(d.join("fifo.wav"))
        .status()
        .unwrap();
    assert!(st.success(), "mkfifo");
    std::os::unix::fs::symlink("/nonexistent/sa-u40t", d.join("zz_dead")).unwrap();
    let now = SystemTime::now() + Duration::from_secs(5);
    wav(&d.join("A_rec.WAV"), 3000, now, 100); // 6044 B
    wav(&d.join("b_rec.wav"), 1000, now, 500); // 2044 B
    put(&d.join("c.cu8"), 50_000, now, 300);
    put(&d.join("d.cf32"), 8000, now, 400);
    put(&d.join("e.cs8"), 8000, now, 400);
    put(&d.join("notes.txt"), 10, now, 200);
    for (name, age) in [("Alpha", 1000), ("beta", 10), ("gamma", 50)] {
        let p = d.join(name);
        std::fs::create_dir(&p).unwrap();
        set_age(&p, now, age);
    }
    let mut h = H::new();
    let mut ex = open_at(&mut h, &d);
    ex.signals_only = false;
    let kind = |ex: &Explorer, n: &str| {
        ex.entries
            .iter()
            .find(|e| e.name == n)
            .unwrap()
            .kind
            .clone()
    };
    for (n, k) in [
        ("A_rec.WAV", "wav"),
        ("c.cu8", "u8 I/Q"),
        ("d.cf32", "f32 I/Q"),
        ("e.cs8", "i8 I/Q"),
        ("notes.txt", "txt"),
        ("fifo.wav", SPECIAL_KIND),
        ("zz_dead", SPECIAL_KIND),
        ("beta", "Folder"),
    ] {
        assert_eq!(kind(&ex, n), k, "{n}");
    }
    let dead = ex.entries.iter().find(|e| e.name == "zz_dead").unwrap();
    assert!(dead.modified.is_none() && dead.size == 0, "{dead:?}");
    let golden: [(ListSort, [&str; 3], [&str; 8]); 8] = [
        (
            ls(SortKey::Name, false),
            ["Alpha", "beta", "gamma"],
            [
                "A_rec.WAV",
                "b_rec.wav",
                "c.cu8",
                "d.cf32",
                "e.cs8",
                "fifo.wav",
                "notes.txt",
                "zz_dead",
            ],
        ),
        (
            ls(SortKey::Name, true),
            ["gamma", "beta", "Alpha"],
            [
                "zz_dead",
                "notes.txt",
                "fifo.wav",
                "e.cs8",
                "d.cf32",
                "c.cu8",
                "b_rec.wav",
                "A_rec.WAV",
            ],
        ),
        (
            // f32 I/Q < i8 I/Q < Special < txt < u8 I/Q < wav.
            ls(SortKey::Type, false),
            ["Alpha", "beta", "gamma"],
            [
                "d.cf32",
                "e.cs8",
                "fifo.wav",
                "zz_dead",
                "notes.txt",
                "c.cu8",
                "A_rec.WAV",
                "b_rec.wav",
            ],
        ),
        (
            ls(SortKey::Type, true),
            ["Alpha", "beta", "gamma"],
            [
                "A_rec.WAV",
                "b_rec.wav",
                "c.cu8",
                "notes.txt",
                "fifo.wav",
                "zz_dead",
                "e.cs8",
                "d.cf32",
            ],
        ),
        (
            ls(SortKey::Size, false),
            ["Alpha", "beta", "gamma"],
            [
                "fifo.wav",
                "zz_dead",
                "notes.txt",
                "b_rec.wav",
                "A_rec.WAV",
                "d.cf32",
                "e.cs8",
                "c.cu8",
            ],
        ),
        (
            ls(SortKey::Size, true),
            ["Alpha", "beta", "gamma"],
            [
                "c.cu8",
                "d.cf32",
                "e.cs8",
                "A_rec.WAV",
                "b_rec.wav",
                "notes.txt",
                "fifo.wav",
                "zz_dead",
            ],
        ),
        (
            ls(SortKey::Date, false),
            ["Alpha", "gamma", "beta"],
            [
                "b_rec.wav",
                "d.cf32",
                "e.cs8",
                "c.cu8",
                "notes.txt",
                "A_rec.WAV",
                "fifo.wav",
                "zz_dead",
            ],
        ),
        (
            ls(SortKey::Date, true),
            ["beta", "gamma", "Alpha"],
            [
                "fifo.wav",
                "A_rec.WAV",
                "notes.txt",
                "c.cu8",
                "d.cf32",
                "e.cs8",
                "b_rec.wav",
                "zz_dead",
            ],
        ),
    ];
    for (s, dirs, files) in golden {
        ex.sort = s;
        ex.signals_only = false;
        let want: Vec<&str> = dirs.iter().chain(files.iter()).copied().collect();
        assert_eq!(ex.shown_names(), want, "{s:?} All files");
        // wav & data: the folders and the signal files, in the same order.
        ex.signals_only = true;
        let sig: Vec<&str> = want
            .iter()
            .copied()
            .filter(|n| !["notes.txt", "fifo.wav", "zz_dead"].contains(n))
            .collect();
        assert_eq!(ex.shown_names(), sig, "{s:?} wav & data");
        // The same through the window: the order is what is drawn.
        h.frame(&mut ex, Vec::new());
    }
    std::fs::remove_dir_all(&d).unwrap();
}

/// In-memory rows: Unicode names (case and accent folded: `äpfel` / `Ärger` / `été` with
/// their base letters, before `Zebra` — the U-40 follow-up collation; before it they sorted
/// after `Zebra` by code point; other scripts after Latin), equal names in different
/// case (a total order: upper case first), sizes up to `u64::MAX`, no time last both ways,
/// folders with sizes still by name under Size.
#[test]
fn u40t_unicode_huge_sizes_and_case_ties() {
    let v = vec![
        row("Zebra.wav", false, u64::MAX, Some(5), "wav"),
        row(
            "äpfel.wav",
            false,
            u64::MAX - 1,
            Some(u64::from(u32::MAX)),
            "wav",
        ),
        row("Ärger.wav", false, 1 << 40, None, "wav"),
        row("été.wav", false, 0, Some(0), "wav"),
        row("日本.wav", false, 1 << 62, Some(7), "wav"),
        row("émoji_📡.wav", false, 3, Some(7), "wav"),
        row("a.wav", false, 10, Some(9), "wav"),
        row("A.wav", false, 10, Some(9), "wav"),
        row("Ωmega", true, u64::MAX, None, "Folder"),
        row("ωmega2", true, 0, Some(1), "Folder"),
    ];
    use SortKey::*;
    assert_eq!(
        sorted(&v, ls(Name, false)),
        [
            "Ωmega",
            "ωmega2",
            "A.wav",
            "a.wav",
            "äpfel.wav",
            "Ärger.wav",
            "émoji_📡.wav",
            "été.wav",
            "Zebra.wav",
            "日本.wav"
        ]
    );
    assert_eq!(
        sorted(&v, ls(Size, true)),
        [
            "Ωmega",
            "ωmega2",
            "Zebra.wav",
            "äpfel.wav",
            "日本.wav",
            "Ärger.wav",
            "A.wav",
            "a.wav",
            "émoji_📡.wav",
            "été.wav"
        ]
    );
    assert_eq!(
        sorted(&v, ls(Size, false)),
        [
            "Ωmega",
            "ωmega2",
            "été.wav",
            "émoji_📡.wav",
            "A.wav",
            "a.wav",
            "Ärger.wav",
            "日本.wav",
            "äpfel.wav",
            "Zebra.wav"
        ]
    );
    // Date: the 7 tie by name, `Ärger` (no time) last in both directions; the folder
    // without a time after the one with.
    assert_eq!(
        sorted(&v, ls(Date, true)),
        [
            "ωmega2",
            "Ωmega",
            "äpfel.wav",
            "A.wav",
            "a.wav",
            "émoji_📡.wav",
            "日本.wav",
            "Zebra.wav",
            "été.wav",
            "Ärger.wav"
        ]
    );
    assert_eq!(
        sorted(&v, ls(Date, false)),
        [
            "ωmega2",
            "Ωmega",
            "été.wav",
            "Zebra.wav",
            "émoji_📡.wav",
            "日本.wav",
            "A.wav",
            "a.wav",
            "äpfel.wav",
            "Ärger.wav"
        ]
    );
}

/// The order is total over mixed rows (folders, files with and without times, size / time /
/// type / name ties, case-only differences): `cmp(a, b) == cmp(b, a).reverse()`, transitive,
/// `Equal` only for a row with itself, and sorting a shuffled copy gives the same order.
#[test]
fn u40t_order_is_total_for_every_sort() {
    let names = ["a", "A", "b", "B", "ä", "z", "日", "a1", "a10", "a2"];
    let kinds = ["wav", "WAV", "u8 I/Q", "Folder", "txt"];
    let mut v = Vec::new();
    let mut seed = 0x2545_f491u64;
    let mut rnd = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for (i, n) in names.iter().enumerate() {
        for k in 0..3 {
            let is_dir = rnd(4) == 0;
            let t = match rnd(3) {
                0 => None,
                _ => Some(rnd(4)),
            };
            let mut e = row(
                &format!("{n}{}", ["", ".x", ".Y"][k]),
                is_dir,
                [0, 1, u64::MAX][rnd(3) as usize],
                t,
                kinds[rnd(kinds.len() as u64) as usize],
            );
            e.path = PathBuf::from(format!("/x/{i}/{k}"));
            v.push(e);
        }
    }
    for s in ALL_SORTS {
        for a in &v {
            for b in &v {
                let ab = compare_entries(a, b, s);
                assert_eq!(ab, compare_entries(b, a, s).reverse(), "{s:?} {a:?} {b:?}");
                if !std::ptr::eq(a, b) {
                    assert_ne!(ab, std::cmp::Ordering::Equal, "{s:?} {a:?} {b:?}");
                }
                for c in &v {
                    if ab.is_le() && compare_entries(b, c, s).is_le() {
                        assert!(compare_entries(a, c, s).is_le(), "{s:?} not transitive");
                    }
                }
            }
        }
        let want = sorted(&v, s);
        let mut rev = v.clone();
        rev.reverse();
        assert_eq!(sorted(&rev, s), want, "{s:?} depends on the input order");
        // Folders above files whatever the column.
        let mut idx: Vec<usize> = (0..v.len()).collect();
        sort_indices(&v, &mut idx, s);
        let first_file = idx.iter().position(|&i| !v[i].is_dir).unwrap();
        assert!(idx[first_file..].iter().all(|&i| !v[i].is_dir), "{s:?}");
    }
}

/// Header clicks with real events: Name ▲ at start; Date starts ▼ and toggles; Size starts
/// ▼ also after Date ▲; Type and Name start ▲ also after a descending column; the arrow is
/// painted on the active title only. At `This PC` no arrow is painted and a click changes
/// nothing; back in a folder the order is there again.
#[test]
fn u40t_header_click_sequences_and_arrows() {
    let d = tmp("clicks");
    let now = SystemTime::now();
    wav(&d.join("a.wav"), 100, now, 10);
    let mut h = H::new();
    let mut ex = open_at(&mut h, &d);
    assert_eq!(ex.sort, ListSort::default());
    assert_eq!(h.titles(), ["Name ▲", "Type/Ext", "Size", "Date"]);
    use SortKey::*;
    let steps: [(SortKey, ListSort, [&str; 4]); 10] = [
        (Date, ls(Date, true), ["Name", "Type/Ext", "Size", "Date ▼"]),
        (
            Date,
            ls(Date, false),
            ["Name", "Type/Ext", "Size", "Date ▲"],
        ),
        (Date, ls(Date, true), ["Name", "Type/Ext", "Size", "Date ▼"]),
        (
            Date,
            ls(Date, false),
            ["Name", "Type/Ext", "Size", "Date ▲"],
        ),
        (Size, ls(Size, true), ["Name", "Type/Ext", "Size ▼", "Date"]),
        (
            Size,
            ls(Size, false),
            ["Name", "Type/Ext", "Size ▲", "Date"],
        ),
        (
            Type,
            ls(Type, false),
            ["Name", "Type/Ext ▲", "Size", "Date"],
        ),
        (Type, ls(Type, true), ["Name", "Type/Ext ▼", "Size", "Date"]),
        (
            Name,
            ls(Name, false),
            ["Name ▲", "Type/Ext", "Size", "Date"],
        ),
        (Name, ls(Name, true), ["Name ▼", "Type/Ext", "Size", "Date"]),
    ];
    for (k, want, titles) in steps {
        h.header(&mut ex, k);
        assert_eq!(ex.sort, want, "click on {k:?}");
        h.frame(&mut ex, Vec::new());
        assert_eq!(h.titles(), titles, "after {k:?}");
    }
    // Name ▼ then Date: Date's own first direction.
    h.header(&mut ex, Date);
    assert_eq!(ex.sort, ls(Date, true));
    // This PC: no arrow, clicks do nothing.
    ex.go(PathBuf::new());
    h.settle(&mut ex);
    assert!(ex.at_this_pc());
    assert_eq!(h.titles(), ["Name", "Type/Ext", "Size", "Date"]);
    for k in [Name, Size, Date, Type] {
        h.header(&mut ex, k);
        assert_eq!(ex.sort, ls(Date, true), "a click on {k:?} at This PC");
    }
    ex.go(d.clone());
    h.settle(&mut ex);
    assert_eq!(h.titles(), ["Name", "Type/Ext", "Size", "Date ▼"]);
    std::fs::remove_dir_all(&d).unwrap();
}

/// A long folder (300 files; size and time permutations unrelated to the name): after each
/// header click the selected file is at its index in the new order and painted in the same
/// frame and the next; the arrows walk the shown order with the selection painted.
#[test]
fn u40t_long_folder_selection_follows_and_stays_visible() {
    let d = tmp("long");
    let now = SystemTime::now();
    let n = 300u64;
    let size = |k: u64| ((k * 37) % n + 1) * 4;
    let age = |k: u64| (k * 113) % n + 1;
    for k in 0..n {
        put(
            &d.join(format!("f{k:03}.cu8")),
            size(k) as usize,
            now,
            age(k),
        );
    }
    let mut h = H::new();
    let mut ex = open_at(&mut h, &d);
    let sel = 123u64;
    ex.select(d.join(format!("f{sel:03}.cu8")));
    ex.scroll_to_selected = true;
    h.frame(&mut ex, Vec::new());
    // Ground truth: the index of file k under each order.
    let index = |s: ListSort, k: u64| -> usize {
        let mut ks: Vec<u64> = (0..n).collect();
        ks.sort_by(|&a, &b| {
            let o = match s.key {
                SortKey::Name | SortKey::Type => a.cmp(&b),
                SortKey::Size => size(a).cmp(&size(b)),
                // Larger age = older.
                SortKey::Date => age(b).cmp(&age(a)),
            };
            let o = if s.descending && s.key != SortKey::Type {
                o.reverse()
            } else {
                o
            };
            o.then(a.cmp(&b))
        });
        ks.iter().position(|&x| x == k).unwrap()
    };
    let name = format!("f{sel:03}.cu8");
    let check = |ex: &mut Explorer, what: &str| {
        let names = ex.shown_names();
        let i = names.iter().position(|x| *x == name).unwrap();
        assert_eq!(index(ex.sort, sel), i, "{what}: index of {name}");
        assert!(
            ex.painted_rows.contains(&i),
            "{what}: row {i} not painted ({:?})",
            ex.painted_rows
        );
        assert!(ex.painted_rows.len() < 100, "the list scrolls");
    };
    check(&mut ex, "start");
    use SortKey::*;
    for k in [Date, Date, Size, Size, Type, Type, Name, Date, Name, Name] {
        h.header(&mut ex, k);
        let what = format!("{:?} (same frame)", ex.sort);
        check(&mut ex, &what);
        h.frame(&mut ex, Vec::new());
        let what = format!("{:?} (next frame)", ex.sort);
        check(&mut ex, &what);
        assert_eq!(ex.selected, Some(d.join(&name)), "selection kept");
    }
    // Under Size ▼ the arrows follow the shown order, the selection painted each step.
    h.header(&mut ex, Size);
    assert_eq!(ex.sort, ls(Size, true));
    for step in 0..40 {
        let names = ex.shown_names();
        let i = names
            .iter()
            .position(|x| Some(d.join(x)) == ex.selected)
            .unwrap();
        h.key(&mut ex, egui::Key::ArrowDown);
        let want = &names[(i + 1).min(names.len() - 1)];
        assert_eq!(ex.selected, Some(d.join(want)), "step {step}");
        h.frame(&mut ex, Vec::new());
        let j = ex.shown_names().iter().position(|x| x == want).unwrap();
        assert!(ex.painted_rows.contains(&j), "step {step}: row {j} painted");
    }
    // To the top with ArrowUp: it stops at the first row (the largest file).
    for _ in 0..n {
        h.key(&mut ex, egui::Key::ArrowUp);
    }
    let first = ex.shown_names()[0].clone();
    assert_eq!(ex.selected, Some(d.join(&first)));
    let biggest = (0..n)
        .max_by_key(|&k| (size(k), std::cmp::Reverse(k)))
        .unwrap();
    assert_eq!(first, format!("f{biggest:03}.cu8"));
    h.frame(&mut ex, Vec::new());
    assert!(ex.painted_rows.contains(&0));
    std::fs::remove_dir_all(&d).unwrap();
}

/// Enter opens the selected file in the shown order: under Date ▼ ArrowDown with nothing
/// selected takes the newest file, ArrowDown the next newest, Enter opens it.
#[test]
fn u40t_arrows_and_enter_under_date_desc() {
    let d = tmp("enter");
    let now = SystemTime::now();
    // Name order a, b, c, d; newest first: c, a, d, b.
    for (nm, age) in [("a.wav", 20), ("b.wav", 40), ("c.wav", 10), ("d.wav", 30)] {
        wav(&d.join(nm), 200, now, age);
    }
    std::fs::create_dir(d.join("sub")).unwrap();
    let mut h = H::new();
    let mut ex = open_at(&mut h, &d);
    assert_eq!(ex.selected, None);
    h.header(&mut ex, SortKey::Date);
    assert_eq!(
        ex.shown_names(),
        ["sub", "c.wav", "a.wav", "d.wav", "b.wav"]
    );
    assert_eq!(ex.selected, None, "a header click selects nothing");
    h.key(&mut ex, egui::Key::ArrowDown);
    assert_eq!(ex.selected, Some(d.join("c.wav")), "the newest file");
    h.key(&mut ex, egui::Key::ArrowDown);
    assert_eq!(ex.selected, Some(d.join("a.wav")));
    h.key(&mut ex, egui::Key::ArrowDown);
    h.key(&mut ex, egui::Key::ArrowDown);
    h.key(&mut ex, egui::Key::ArrowDown);
    assert_eq!(ex.selected, Some(d.join("b.wav")), "stops at the oldest");
    h.key(&mut ex, egui::Key::ArrowUp);
    assert_eq!(ex.selected, Some(d.join("d.wav")));
    // Flip to Date ▲: the selection stays on d, ArrowDown now goes to the next newer (a).
    h.header(&mut ex, SortKey::Date);
    assert_eq!(
        ex.shown_names(),
        ["sub", "b.wav", "d.wav", "a.wav", "c.wav"]
    );
    assert_eq!(ex.selected, Some(d.join("d.wav")));
    h.key(&mut ex, egui::Key::ArrowDown);
    assert_eq!(ex.selected, Some(d.join("a.wav")));
    let act = h.key(&mut ex, egui::Key::Enter);
    assert_eq!(act, Some(ExplorerAction::OpenHeader(d.join("a.wav"))));
    assert!(!ex.open, "Enter closes the window");
    // Opened again, the order is the same.
    ex.show();
    h.settle(&mut ex);
    assert_eq!(ex.sort, ls(SortKey::Date, false));
    std::fs::remove_dir_all(&d).unwrap();
}

/// The fast search selects the first match in the shown order: the newest under Date ▼, the
/// oldest under Date ▲, the largest under Size ▼, the last name under Name ▼; a selection
/// that matches is kept through header clicks; the search and the filter work on the sorted
/// rows.
#[test]
fn u40t_search_and_filter_on_the_sorted_rows() {
    let d = tmp("search");
    let now = SystemTime::now();
    // rec_* signal files: newest rec_b, oldest rec_c, largest rec_a.
    wav(&d.join("rec_a.wav"), 4000, now, 200);
    wav(&d.join("rec_b.wav"), 1000, now, 50);
    wav(&d.join("rec_c.wav"), 2000, now, 300);
    wav(&d.join("other.wav"), 500, now, 10);
    put(&d.join("rec_notes.txt"), 100_000, now, 5);
    std::fs::create_dir(d.join("rec_dir")).unwrap();
    let mut h = H::new();
    let mut ex = open_at(&mut h, &d);
    let find = |h: &mut H, ex: &mut Explorer, s: ListSort| {
        ex.sort = s;
        ex.selected = None;
        ex.search = "REC".into();
        h.frame(ex, Vec::new());
        ex.selected.clone()
    };
    use SortKey::*;
    assert_eq!(
        find(&mut h, &mut ex, ls(Date, true)),
        Some(d.join("rec_b.wav")),
        "Date ▼: newest match"
    );
    assert_eq!(
        ex.shown_names(),
        ["rec_dir", "rec_b.wav", "rec_a.wav", "rec_c.wav"],
        "wav & data hides rec_notes.txt"
    );
    assert_eq!(
        find(&mut h, &mut ex, ls(Date, false)),
        Some(d.join("rec_c.wav"))
    );
    assert_eq!(
        find(&mut h, &mut ex, ls(Size, true)),
        Some(d.join("rec_a.wav"))
    );
    assert_eq!(
        find(&mut h, &mut ex, ls(Name, true)),
        Some(d.join("rec_c.wav"))
    );
    // All files: the large text file is the first match under Size ▼ (a file, selectable).
    ex.signals_only = false;
    assert_eq!(
        find(&mut h, &mut ex, ls(Size, true)),
        Some(d.join("rec_notes.txt"))
    );
    assert_eq!(
        ex.shown_names(),
        [
            "rec_dir",
            "rec_notes.txt",
            "rec_a.wav",
            "rec_c.wav",
            "rec_b.wav"
        ]
    );
    // A matching selection is kept through clicks (not moved to the first match).
    ex.signals_only = true;
    ex.select(d.join("rec_a.wav"));
    for k in [Date, Date, Name, Size, Type] {
        h.header(&mut ex, k);
        assert_eq!(ex.selected, Some(d.join("rec_a.wav")), "{k:?}");
    }
    // A selection the search hides: the first match in the shown order replaces it.
    ex.sort = ls(Date, true);
    ex.search.clear();
    h.frame(&mut ex, Vec::new());
    ex.select(d.join("other.wav"));
    ex.search = "rec".into();
    h.frame(&mut ex, Vec::new());
    assert_eq!(ex.selected, Some(d.join("rec_b.wav")));
    // Clearing the search keeps that file and the order.
    ex.search.clear();
    h.frame(&mut ex, Vec::new());
    assert_eq!(ex.selected, Some(d.join("rec_b.wav")));
    assert_eq!(
        ex.shown_names(),
        [
            "rec_dir",
            "other.wav",
            "rec_b.wav",
            "rec_a.wav",
            "rec_c.wav"
        ]
    );
    // A search with no match: no rows, the clicks still work.
    ex.search = "nothing-like-this".into();
    h.header(&mut ex, SortKey::Size);
    assert!(ex.shown_names().is_empty());
    assert_eq!(ex.sort, ls(Size, true));
    std::fs::remove_dir_all(&d).unwrap();
}

/// Update: under Date ▼ a new file is listed first (an old one last), the selection kept;
/// changing folder (in and ⬆ out) keeps the order.
#[test]
fn u40t_refresh_and_changing_folder_keep_the_order() {
    let d = tmp("refresh");
    let now = SystemTime::now();
    wav(&d.join("m1.wav"), 100, now, 100);
    wav(&d.join("m2.wav"), 100, now, 200);
    let sub = d.join("sub");
    std::fs::create_dir(&sub).unwrap();
    wav(&sub.join("s_old.wav"), 100, now, 900);
    wav(&sub.join("s_new.wav"), 100, now, 1);
    wav(&sub.join("s_mid.wav"), 100, now, 500);
    let mut h = H::new();
    let mut ex = open_at(&mut h, &d);
    h.header(&mut ex, SortKey::Date);
    ex.select(d.join("m2.wav"));
    assert_eq!(ex.shown_names(), ["sub", "m1.wav", "m2.wav"]);
    // A new recording appears: first after Update; an old one: last.
    wav(&d.join("a_new.wav"), 100, SystemTime::now(), 0);
    wav(&d.join("z_old.wav"), 100, now, 100_000);
    ex.refresh();
    h.settle(&mut ex);
    assert_eq!(
        ex.shown_names(),
        ["sub", "a_new.wav", "m1.wav", "m2.wav", "z_old.wav"]
    );
    assert_eq!(ex.selected, Some(d.join("m2.wav")), "selection kept");
    // Into the sub folder: still Date ▼.
    ex.go(sub.clone());
    h.settle(&mut ex);
    assert_eq!(ex.sort, ls(SortKey::Date, true));
    assert_eq!(ex.shown_names(), ["s_new.wav", "s_mid.wav", "s_old.wav"]);
    assert_eq!(h.titles(), ["Name", "Type/Ext", "Size", "Date ▼"]);
    h.key(&mut ex, egui::Key::ArrowDown);
    assert_eq!(ex.selected, Some(sub.join("s_new.wav")));
    // ⬆ back: the order is kept.
    ex.go_up();
    h.settle(&mut ex);
    assert_eq!(ex.dir(), d.as_path());
    assert_eq!(ex.sort, ls(SortKey::Date, true));
    assert_eq!(ex.shown_names()[1], "a_new.wav");
    std::fs::remove_dir_all(&d).unwrap();
}

/// An empty folder and a folder of only subfolders: every click works, the arrows select
/// nothing, Enter opens nothing; the subfolders are ordered by the column (by time under
/// Date, by name under Size whatever the direction).
#[test]
fn u40t_empty_folder_and_only_subfolders() {
    let d = tmp("empty");
    let mut h = H::new();
    let mut ex = open_at(&mut h, &d);
    use SortKey::*;
    for k in [Date, Date, Size, Size, Type, Type, Name, Name] {
        h.header(&mut ex, k);
        assert!(ex.shown_names().is_empty());
        assert_eq!(h.key(&mut ex, egui::Key::ArrowDown), None);
        assert_eq!(h.key(&mut ex, egui::Key::Enter), None);
        assert_eq!(ex.selected, None);
        assert!(ex.open);
    }
    let now = SystemTime::now();
    for (nm, age) in [("b", 30), ("A", 10), ("c", 20)] {
        let p = d.join(nm);
        std::fs::create_dir(&p).unwrap();
        #[cfg(unix)]
        set_age(&p, now, age);
        #[cfg(not(unix))]
        let _ = (now, age);
    }
    ex.refresh();
    h.settle(&mut ex);
    for (s, want) in [
        (ls(Name, false), ["A", "b", "c"]),
        (ls(Name, true), ["c", "b", "A"]),
        (ls(Size, true), ["A", "b", "c"]),
        (ls(Size, false), ["A", "b", "c"]),
        (ls(Type, true), ["A", "b", "c"]),
    ] {
        ex.sort = s;
        assert_eq!(ex.shown_names(), want, "{s:?}");
    }
    #[cfg(unix)]
    for (s, want) in [
        (ls(Date, true), ["A", "c", "b"]),
        (ls(Date, false), ["b", "c", "A"]),
    ] {
        ex.sort = s;
        assert_eq!(ex.shown_names(), want, "{s:?}");
    }
    ex.sort = ls(Date, true);
    assert_eq!(h.key(&mut ex, egui::Key::ArrowDown), None);
    assert_eq!(ex.selected, None, "folders are not selected by the arrows");
    assert_eq!(h.key(&mut ex, egui::Key::Enter), None);
    assert!(ex.open);
    std::fs::remove_dir_all(&d).unwrap();
}

/// Typing in the real search field: under Date ▼ the typed text selects the newest match;
/// a header click then takes the keyboard from the field, so the arrows walk the new order.
#[test]
fn u40t_typed_search_then_header_click_then_arrows() {
    let d = tmp("typed");
    let now = SystemTime::now();
    // Name order rec_a, rec_b, rec_c; newest first rec_c, rec_a, rec_b.
    wav(&d.join("rec_a.wav"), 100, now, 20);
    wav(&d.join("rec_b.wav"), 100, now, 30);
    wav(&d.join("rec_c.wav"), 100, now, 10);
    wav(&d.join("zzz_newest.wav"), 100, now, 1);
    let mut h = H::new();
    let mut ex = open_at(&mut h, &d);
    h.header(&mut ex, SortKey::Date);
    let field = h
        .texts
        .iter()
        .find(|(t, _)| t == "part of the file name")
        .expect("search hint")
        .1;
    h.click_at(&mut ex, field.center());
    assert!(
        h.ctx.egui_wants_keyboard_input(),
        "the search field has the keyboard"
    );
    h.frame(&mut ex, vec![Event::Text("rec".into())]);
    h.frame(&mut ex, Vec::new());
    assert_eq!(ex.search, "rec");
    assert_eq!(ex.selected, Some(d.join("rec_c.wav")), "the newest match");
    assert_eq!(ex.shown_names(), ["rec_c.wav", "rec_a.wav", "rec_b.wav"]);
    // Date ▲ by a click: the selection stays, the arrows move in the new order.
    h.header(&mut ex, SortKey::Date);
    assert_eq!(ex.shown_names(), ["rec_b.wav", "rec_a.wav", "rec_c.wav"]);
    assert_eq!(ex.selected, Some(d.join("rec_c.wav")));
    assert!(
        !h.ctx.egui_wants_keyboard_input(),
        "the header click takes the keyboard from the search field"
    );
    h.key(&mut ex, egui::Key::ArrowUp);
    assert_eq!(ex.selected, Some(d.join("rec_a.wav")));
    h.key(&mut ex, egui::Key::ArrowUp);
    assert_eq!(ex.selected, Some(d.join("rec_b.wav")));
    std::fs::remove_dir_all(&d).unwrap();
}

/// U-40 follow-up: Home / End / PageUp / PageDown in a long folder (two subfolders above 300
/// files). Home is the first file (folders are not selectable), End the last; a page is the
/// rows the list shows in full, clamped at both ends; the selection is painted after each
/// key. With the search field focused the keys do nothing.
#[test]
fn u40_home_end_page_keys() {
    let d = tmp("pagekeys");
    let now = SystemTime::now();
    std::fs::create_dir(d.join("sub_a")).unwrap();
    std::fs::create_dir(d.join("sub_b")).unwrap();
    let n = 300usize;
    for k in 0..n {
        put(&d.join(format!("f{k:03}.cu8")), 8, now, 1);
    }
    let mut h = H::new();
    let mut ex = open_at(&mut h, &d);
    let names = ex.shown_names();
    assert_eq!(names.len(), n + 2);
    assert_eq!(names[..2], ["sub_a", "sub_b"]);
    let file = |k: usize| Some(d.join(format!("f{k:03}.cu8")));
    let shown = |ex: &mut Explorer| {
        let s = ex.selected.clone().unwrap();
        ex.shown_names()
            .iter()
            .position(|x| d.join(x) == s)
            .unwrap()
    };
    let painted = |h: &mut H, ex: &mut Explorer, what: &str| {
        h.frame(ex, Vec::new());
        let i = shown(ex);
        assert!(
            ex.painted_rows.contains(&i),
            "{what}: row {i} not painted ({:?})",
            ex.painted_rows
        );
    };
    h.key(&mut ex, egui::Key::End);
    assert_eq!(ex.selected, file(n - 1), "End");
    painted(&mut h, &mut ex, "End");
    h.key(&mut ex, egui::Key::Home);
    assert_eq!(ex.selected, file(0), "Home: the first file");
    painted(&mut h, &mut ex, "Home");
    // A page: what the list shows in full (the painted rows include the partly shown ones).
    h.key(&mut ex, egui::Key::PageDown);
    let page = shown(&mut ex) - 2;
    assert!(
        page >= 5 && page <= ex.painted_rows.len(),
        "page {page}, painted {:?}",
        ex.painted_rows
    );
    painted(&mut h, &mut ex, "PageDown");
    h.key(&mut ex, egui::Key::PageDown);
    assert_eq!(ex.selected, file(2 * page), "two pages down");
    painted(&mut h, &mut ex, "PageDown 2");
    h.key(&mut ex, egui::Key::PageUp);
    assert_eq!(ex.selected, file(page), "one page up");
    painted(&mut h, &mut ex, "PageUp");
    for _ in 0..3 {
        h.key(&mut ex, egui::Key::PageUp);
    }
    assert_eq!(ex.selected, file(0), "PageUp stops at the first file");
    for _ in 0..(n / page + 2) {
        h.key(&mut ex, egui::Key::PageDown);
    }
    assert_eq!(ex.selected, file(n - 1), "PageDown stops at the last file");
    painted(&mut h, &mut ex, "PageDown to the end");
    // The keys follow the shown order: under Name ▼ Home is f299.
    h.header(&mut ex, SortKey::Name);
    assert!(ex.sort.descending);
    h.key(&mut ex, egui::Key::Home);
    assert_eq!(ex.selected, file(n - 1), "Home under Name ▼");
    h.key(&mut ex, egui::Key::End);
    assert_eq!(ex.selected, file(0), "End under Name ▼");
    painted(&mut h, &mut ex, "End under Name ▼");
    // The search field has the keyboard: Home / End / PageUp / PageDown are its own.
    let field = h
        .texts
        .iter()
        .find(|(t, _)| t == "part of the file name")
        .expect("search hint")
        .1;
    h.click_at(&mut ex, field.center());
    assert!(h.ctx.egui_wants_keyboard_input());
    for k in [
        egui::Key::Home,
        egui::Key::PageDown,
        egui::Key::PageUp,
        egui::Key::End,
    ] {
        h.key(&mut ex, k);
        assert_eq!(ex.selected, file(0), "{k:?} in the search field");
    }
    std::fs::remove_dir_all(&d).unwrap();
}
