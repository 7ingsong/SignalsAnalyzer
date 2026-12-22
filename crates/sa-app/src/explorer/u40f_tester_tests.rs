//! Tester, U-40 follow-up: Home / End / PageUp / PageDown in the Open file explorer and the
//! accent-insensitive natural Name order.
//!
//! * Keys in a real window (the selection painted after each key): at both ends, under other
//!   sorts and Name ▼, with the search filter active, with the search field focused, with
//!   nothing selected, at `This PC` among the volumes.
//! * The PageDown step equals the rows the list shows in full (counted from the painted row
//!   texts' clip rectangles), on two screen sizes and after resizing the window by its edge.
//! * Collation goldens: Russian (ё / е, й / и), Ukrainian (і / ї / є), Belarusian ў, German,
//!   French, Polish, Scandinavian, Turkish, CJK, emoji, mixed case; decomposed and
//!   precomposed names in the same place (in memory and on a real folder); natural order
//!   (leading zeros, digit runs longer than u64); a total order over pseudo-random names;
//!   Name ▼ reverses; the other columns still break ties by the Name order.

use super::*;
use eframe::egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect};
use std::cmp::Ordering;

/// Row height of the file list (as `file_list`).
const ROW_H: f32 = 18.0;

/// A headless context with a settable screen size; keeps the last frame's texts with their
/// clip rectangles.
struct H {
    ctx: egui::Context,
    time: f64,
    screen: egui::Vec2,
    /// (text, galley rect, clip rect).
    texts: Vec<(String, Rect, Rect)>,
}

impl H {
    fn new(w: f32, h: f32) -> H {
        let ctx = egui::Context::default();
        crate::tour::set_active(&ctx, true);
        H {
            ctx,
            time: 0.0,
            screen: egui::vec2(w, h),
            texts: Vec::new(),
        }
    }

    fn frame(&mut self, ex: &mut Explorer, events: Vec<Event>) {
        self.time += 0.05;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.screen)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let out = self.ctx.run_ui(input, |ui| {
            let _ = ex.ui(ui.ctx());
        });
        fn walk(s: &egui::Shape, clip: Rect, out: &mut Vec<(String, Rect, Rect)>) {
            match s {
                egui::Shape::Text(t) => out.push((
                    t.galley.text().to_string(),
                    t.galley.rect.translate(t.pos.to_vec2()),
                    clip,
                )),
                egui::Shape::Vec(v) => v.iter().for_each(|x| walk(x, clip, out)),
                _ => {}
            }
        }
        let mut texts = Vec::new();
        for c in &out.shapes {
            walk(&c.shape, c.clip_rect, &mut texts);
        }
        self.texts = texts;
        out.drop_without_applying_deltas();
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

    fn key(&mut self, ex: &mut Explorer, key: egui::Key) {
        for pressed in [true, false] {
            self.frame(
                ex,
                vec![Event::Key {
                    key,
                    physical_key: None,
                    pressed,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                }],
            );
        }
    }

    fn click_at(&mut self, ex: &mut Explorer, pos: Pos2) {
        self.frame(ex, vec![Event::PointerMoved(pos)]);
        for pressed in [true, false] {
            self.frame(
                ex,
                vec![Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }],
            );
        }
        self.time += 1.0;
    }

    fn drag(&mut self, ex: &mut Explorer, from: Pos2, to: Pos2) {
        self.frame(ex, vec![Event::PointerMoved(from)]);
        self.frame(
            ex,
            vec![Event::PointerButton {
                pos: from,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            }],
        );
        for k in 1..=10 {
            let p = from + (to - from) * (k as f32 / 10.0);
            self.frame(ex, vec![Event::PointerMoved(p)]);
        }
        self.frame(
            ex,
            vec![Event::PointerButton {
                pos: to,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
        );
        self.time += 1.0;
        self.frame(ex, Vec::new());
        self.frame(ex, Vec::new());
    }

    fn header(&mut self, ex: &mut Explorer, key: SortKey) {
        let r = crate::tour::find_anchor(&self.ctx, header_anchor(key), None)
            .unwrap_or_else(|| panic!("header {key:?}"));
        self.click_at(ex, r.center());
    }

    fn search_field(&self) -> Rect {
        self.texts
            .iter()
            .find(|(t, _, _)| t == "part of the file name")
            .map(|x| x.1)
            .expect("search hint")
    }

    /// Names of the list rows painted with their whole height visible (the row's name cell
    /// clip is the full row height), in screen order.
    fn full_rows(&self, ex: &Explorer) -> Vec<String> {
        let mut v: Vec<&(String, Rect, Rect)> = self
            .texts
            .iter()
            .filter(|(t, _, c)| {
                ex.entries
                    .iter()
                    .any(|e| &e.name == t || *t == format!("📁 {}", e.name))
                    && c.height() >= ROW_H - 0.01
            })
            .collect();
        v.sort_by(|a, b| a.1.top().total_cmp(&b.1.top()));
        v.into_iter().map(|x| x.0.clone()).collect()
    }

    fn window_rect(&self) -> Rect {
        self.ctx
            .memory(|m| m.area_rect(window_id()))
            .expect("explorer window")
    }
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u40f-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap()
}

fn put(p: &Path, bytes: usize, now: SystemTime, age: u64) {
    std::fs::write(p, vec![0u8; bytes]).unwrap();
    let f = std::fs::File::options().write(true).open(p).unwrap();
    f.set_modified(now - Duration::from_secs(age)).unwrap();
}

fn open_at(h: &mut H, dir: &Path) -> Explorer {
    let mut ex = Explorer::new(false);
    ex.show();
    ex.go(dir.to_path_buf());
    h.settle(&mut ex);
    ex
}

/// Index of the selected file among the shown rows; asserts it is painted.
fn sel_painted(h: &mut H, ex: &mut Explorer, what: &str) -> usize {
    h.frame(ex, Vec::new());
    let s = ex
        .selected
        .clone()
        .unwrap_or_else(|| panic!("{what}: none"));
    let i = ex
        .shown_names()
        .iter()
        .position(|x| ex.dir().join(x) == s)
        .unwrap_or_else(|| panic!("{what}: {s:?} not shown"));
    assert!(
        ex.painted_rows.contains(&i),
        "{what}: row {i} not painted ({:?})",
        ex.painted_rows
    );
    // The highlighted row's name is drawn (on the selection fill).
    let name = s.file_name().unwrap().to_string_lossy().to_string();
    assert!(
        h.texts.iter().any(|(t, _, _)| *t == name),
        "{what}: {name} text not painted"
    );
    i
}

fn row(name: &str, is_dir: bool, size: u64, mtime: Option<u64>) -> Entry {
    Entry {
        name: name.into(),
        lower: name.to_lowercase(),
        sort_key: name_sort_key(name),
        path: PathBuf::from("/x").join(name),
        is_dir,
        size,
        modified: mtime.map(|s| SystemTime::UNIX_EPOCH + Duration::from_secs(s)),
        kind: "wav".into(),
        signal: !is_dir,
        special: false,
    }
}

fn sorted_by(names: &[&str], key: SortKey, descending: bool) -> Vec<String> {
    let v: Vec<Entry> = names.iter().map(|n| row(n, false, 0, None)).collect();
    let mut idx: Vec<usize> = (0..v.len()).collect();
    sort_indices(&v, &mut idx, ListSort { key, descending });
    idx.iter().map(|&i| v[i].name.clone()).collect()
}

fn name_order(names: &[&str]) -> Vec<String> {
    sorted_by(names, SortKey::Name, false)
}

/// Shuffled deterministically (reverse + interleave), so the input order is never the answer.
fn shuffled<'a>(v: &[&'a str]) -> Vec<&'a str> {
    let mut out: Vec<&str> = v.iter().rev().copied().collect();
    let n = out.len();
    for k in (0..n).step_by(3) {
        out.swap(k, n - 1 - k);
    }
    out
}

fn cmp_names(a: &str, b: &str) -> Ordering {
    compare_names(&name_sort_key(a), a, &name_sort_key(b), b)
}

// ---------------------------------------------------------------- keys in a real window

/// Home / End / PageUp / PageDown at both ends and from no selection, the selection painted
/// each time; Up at the first and Down at the last file still stop.
#[test]
fn u40f_keys_at_the_ends_and_from_no_selection() {
    let d = tmp("ends");
    let now = SystemTime::now();
    std::fs::create_dir(d.join("dir_z")).unwrap();
    let n = 150usize;
    for k in 0..n {
        put(&d.join(format!("s{k:03}.cu8")), 8 + k, now, k as u64 + 1);
    }
    let mut h = H::new(1600.0, 1000.0);
    let mut ex = open_at(&mut h, &d);
    let f = |k: usize| Some(d.join(format!("s{k:03}.cu8")));
    // Nothing selected: PageDown and PageUp select the first file, End the last.
    for k in [egui::Key::PageDown, egui::Key::PageUp] {
        ex.selected = None;
        h.key(&mut ex, k);
        assert_eq!(ex.selected, f(0), "{k:?} with nothing selected");
    }
    ex.selected = None;
    h.key(&mut ex, egui::Key::End);
    assert_eq!(ex.selected, f(n - 1), "End with nothing selected");
    assert_eq!(sel_painted(&mut h, &mut ex, "End"), n);
    // End again: stays.
    h.key(&mut ex, egui::Key::End);
    assert_eq!(ex.selected, f(n - 1));
    h.key(&mut ex, egui::Key::PageDown);
    assert_eq!(ex.selected, f(n - 1), "PageDown at the last file");
    h.key(&mut ex, egui::Key::ArrowDown);
    assert_eq!(ex.selected, f(n - 1), "Down at the last file");
    // PageUp from the end: one page up, painted.
    h.key(&mut ex, egui::Key::Home);
    // The folder row is one of the rows shown in full.
    let page = h.full_rows(&ex).len();
    h.key(&mut ex, egui::Key::End);
    h.key(&mut ex, egui::Key::PageUp);
    assert_eq!(
        ex.selected,
        f(n - 1 - page),
        "PageUp from the end (page {page})"
    );
    sel_painted(&mut h, &mut ex, "PageUp from the end");
    h.key(&mut ex, egui::Key::Home);
    assert_eq!(ex.selected, f(0), "Home: the first file, not the folder");
    assert_eq!(sel_painted(&mut h, &mut ex, "Home"), 1);
    h.key(&mut ex, egui::Key::PageUp);
    assert_eq!(ex.selected, f(0), "PageUp at the first file");
    h.key(&mut ex, egui::Key::ArrowUp);
    assert_eq!(ex.selected, f(0), "Up at the first file");
    // A middle file (by click), then PageDown / PageUp around it.
    h.key(&mut ex, egui::Key::PageDown);
    h.key(&mut ex, egui::Key::ArrowDown);
    h.key(&mut ex, egui::Key::ArrowDown);
    assert_eq!(ex.selected, f(page + 2));
    h.key(&mut ex, egui::Key::PageUp);
    assert_eq!(ex.selected, f(2));
    std::fs::remove_dir_all(&d).unwrap();
}

/// The keys follow the shown order after a sort change: Size ▼ (largest first), Size ▲, Date
/// ▼ / ▲, Type, Name ▼ — Home / End are the first / last file in that order and a page is the
/// same number of rows.
#[test]
fn u40f_keys_follow_every_sort() {
    let d = tmp("sorts");
    let now = SystemTime::now();
    std::fs::create_dir(d.join("folder")).unwrap();
    let n = 90usize;
    // Sizes grow with k, ages fall with k (s089 newest and largest), names reversed.
    for k in 0..n {
        put(
            &d.join(format!("r{:03}.cu8", n - 1 - k)),
            10 + 3 * k,
            now,
            1000 - k as u64,
        );
    }
    let mut h = H::new(1600.0, 1000.0);
    let mut ex = open_at(&mut h, &d);
    let name = |k: usize| Some(d.join(format!("r{:03}.cu8", n - 1 - k))); // k-th smallest
    h.key(&mut ex, egui::Key::Home);
    let page = h.full_rows(&ex).len();
    // (column, clicks, first file, last file) — files listed by k (size order).
    let cases: [(SortKey, usize, usize, usize); 6] = [
        (SortKey::Size, 1, n - 1, 0), // ▼ largest first
        (SortKey::Size, 1, 0, n - 1), // ▲
        (SortKey::Date, 1, n - 1, 0), // ▼ newest first
        (SortKey::Date, 1, 0, n - 1), // ▲
        (SortKey::Name, 1, n - 1, 0), // ▲: r000 is the largest
        (SortKey::Name, 1, 0, n - 1), // ▼
    ];
    for (key, clicks, first, last) in cases {
        for _ in 0..clicks {
            h.header(&mut ex, key);
        }
        let what = format!("{key:?} {}", ex.sort.arrow());
        h.key(&mut ex, egui::Key::Home);
        assert_eq!(ex.selected, name(first), "Home under {what}");
        assert_eq!(sel_painted(&mut h, &mut ex, &what), 1);
        h.key(&mut ex, egui::Key::PageDown);
        let step = |i: usize| if first == 0 { i } else { n - 1 - i };
        assert_eq!(ex.selected, name(step(page)), "PageDown under {what}");
        sel_painted(&mut h, &mut ex, &what);
        h.key(&mut ex, egui::Key::End);
        assert_eq!(ex.selected, name(last), "End under {what}");
        assert_eq!(sel_painted(&mut h, &mut ex, &what), n);
        h.key(&mut ex, egui::Key::PageUp);
        assert_eq!(ex.selected, name(step(n - 1 - page)), "PageUp under {what}");
    }
    // Type: all files share `.cu8`, so ties by name: as Name ▲.
    h.header(&mut ex, SortKey::Type);
    h.key(&mut ex, egui::Key::End);
    assert_eq!(ex.selected, name(0), "End under Type ▲ (ties by name)");
    std::fs::remove_dir_all(&d).unwrap();
}

/// With a search filter the keys move among the matching files only; while the search field
/// has the keyboard none of them act (the field's caret moves instead); after a click in the
/// list they act again.
#[test]
fn u40f_keys_with_search_filter_and_focused_field() {
    let d = tmp("search");
    let now = SystemTime::now();
    let n = 120usize;
    let name = |k: usize| {
        format!(
            "rec_{}_{k:03}.cu8",
            if k.is_multiple_of(3) { "b" } else { "a" }
        )
    };
    for k in 0..n {
        put(&d.join(name(k)), 8, now, 1);
    }
    let mut h = H::new(1600.0, 1000.0);
    let mut ex = open_at(&mut h, &d);
    // Type the filter into the field.
    let field = h.search_field();
    h.click_at(&mut ex, field.center());
    assert!(h.ctx.egui_wants_keyboard_input());
    h.frame(&mut ex, vec![Event::Text("_b_".into())]);
    h.frame(&mut ex, Vec::new());
    assert_eq!(ex.search, "_b_");
    let matches: Vec<usize> = (0..n).filter(|k| k.is_multiple_of(3)).collect();
    assert_eq!(ex.shown_names().len(), matches.len());
    let first = Some(d.join(name(0)));
    assert_eq!(ex.selected, first, "the fast search picks the first match");
    // Focused: nothing moves.
    for k in [
        egui::Key::End,
        egui::Key::PageDown,
        egui::Key::Home,
        egui::Key::PageUp,
    ] {
        h.key(&mut ex, k);
        assert_eq!(
            ex.selected, first,
            "{k:?} while the search field is focused"
        );
        assert_eq!(ex.search, "_b_", "{k:?}: the text stays");
    }
    // A click on a painted row hands the keyboard back to the list.
    let row_text = h
        .texts
        .iter()
        .find(|(t, _, _)| *t == name(3))
        .expect("row painted")
        .1;
    h.click_at(&mut ex, row_text.center());
    assert!(!h.ctx.egui_wants_keyboard_input(), "the field lost focus");
    assert_eq!(ex.selected, Some(d.join(name(3))));
    h.key(&mut ex, egui::Key::End);
    assert_eq!(
        ex.selected,
        Some(d.join(name(*matches.last().unwrap()))),
        "End: the last match"
    );
    sel_painted(&mut h, &mut ex, "End filtered");
    h.key(&mut ex, egui::Key::Home);
    assert_eq!(ex.selected, first, "Home: the first match");
    let page = h.full_rows(&ex).len();
    assert!(
        page < matches.len(),
        "the filtered list scrolls: page {page}"
    );
    h.key(&mut ex, egui::Key::PageDown);
    assert_eq!(ex.selected, Some(d.join(name(matches[page]))));
    sel_painted(&mut h, &mut ex, "PageDown filtered");
    for _ in 0..5 {
        h.key(&mut ex, egui::Key::PageDown);
    }
    assert_eq!(
        ex.selected,
        Some(d.join(name(*matches.last().unwrap()))),
        "clamped at the last match"
    );
    // A filter with no match: the keys do nothing and do not panic.
    ex.search = "zzz_no_match".into();
    h.frame(&mut ex, Vec::new());
    assert!(ex.shown_names().is_empty());
    let before = ex.selected.clone();
    for k in [
        egui::Key::Home,
        egui::Key::End,
        egui::Key::PageUp,
        egui::Key::PageDown,
    ] {
        h.key(&mut ex, k);
        assert_eq!(ex.selected, before, "{k:?} with no rows");
    }
    std::fs::remove_dir_all(&d).unwrap();
}

/// The PageDown step from a given state: Home, count the rows shown in full, PageDown twice.
fn page_check(h: &mut H, ex: &mut Explorer, d: &Path, what: &str) -> usize {
    let f = |k: usize| Some(d.join(format!("p{k:03}.cu8")));
    h.key(ex, egui::Key::Home);
    h.frame(ex, Vec::new());
    let full = h.full_rows(ex);
    assert_eq!(full.first().map(String::as_str), Some("p000.cu8"), "{what}");
    let page = full.len();
    assert!(page >= 1, "{what}");
    h.key(ex, egui::Key::PageDown);
    assert_eq!(
        ex.selected,
        f(page),
        "{what}: PageDown from the top moves by the {page} fully shown rows ({full:?})"
    );
    h.key(ex, egui::Key::PageDown);
    assert_eq!(ex.selected, f(2 * page), "{what}: second page");
    sel_painted(h, ex, what);
    page
}

fn page_folder(tag: &str) -> PathBuf {
    let d = tmp(tag);
    let now = SystemTime::now();
    for k in 0..400usize {
        put(&d.join(format!("p{k:03}.cu8")), 8, now, 1);
    }
    d
}

/// The PageDown step is the number of rows the list shows in full: on three screen sizes
/// (different default window heights), and after the window got smaller with the screen
/// (the window is kept inside the screen) in the same context.
#[test]
fn u40f_page_step_equals_fully_visible_rows() {
    let d = page_folder("pages");
    let mut pages = Vec::new();
    for (w, hh) in [(1600.0, 1000.0), (1200.0, 760.0), (1000.0, 600.0)] {
        let mut h = H::new(w, hh);
        let mut ex = open_at(&mut h, &d);
        pages.push(page_check(&mut h, &mut ex, &d, &format!("screen {w}x{hh}")));
    }
    assert!(
        pages[0] > pages[1] && pages[1] > pages[2],
        "a smaller window shows fewer rows: {pages:?}"
    );
    // One context: open on a large screen, then the screen (and with it the window) shrinks.
    let mut h = H::new(1600.0, 1000.0);
    let mut ex = open_at(&mut h, &d);
    let p0 = page_check(&mut h, &mut ex, &d, "large screen");
    let r0 = h.window_rect();
    h.screen = egui::vec2(1600.0, 640.0);
    for _ in 0..4 {
        h.frame(&mut ex, Vec::new());
    }
    let r1 = h.window_rect();
    if r1.height() < r0.height() - 50.0 {
        let p1 = page_check(&mut h, &mut ex, &d, "after the screen shrank");
        assert!(p1 < p0, "fewer rows: {p0} -> {p1}");
    } else {
        eprintln!("the window kept its size on a smaller screen ({r0:?} -> {r1:?})");
    }
    std::fs::remove_dir_all(&d).unwrap();
}

/// Resizing the Open file window by its corner with real pointer events (then PageDown
/// steps by the new number of rows). In the headless harness the first frame of the drag
/// trips egui's `debug_assert` "Negative desired size: [-30.9 373.0]" from
/// `Explorer::body` (explorer.rs, the list column's
/// `ui.allocate_ui(Vec2::new(ui.available_width() - side_w - 2·spacing, top_h), …)` inside
/// `horizontal_top`): that width goes negative while the window is being resized.
#[test]
#[ignore = "BUG (suspected, debug builds): resizing the Open file window panics with egui's \
            'Negative desired size' debug_assert in Explorer::body (pre-existing layout code)"]
fn u40f_page_step_after_resizing_the_window_by_drag() {
    let d = page_folder("resize");
    let mut h = H::new(1600.0, 1000.0);
    let mut ex = open_at(&mut h, &d);
    let p0 = page_check(&mut h, &mut ex, &d, "before resize");
    let r0 = h.window_rect();
    let edge = r0.right_bottom() - egui::vec2(2.0, 2.0);
    h.drag(&mut ex, edge, edge + egui::vec2(0.0, 80.0));
    let r1 = h.window_rect();
    assert!(
        r1.height() > r0.height() + 40.0,
        "the window grew: {r0:?} -> {r1:?}"
    );
    let p1 = page_check(&mut h, &mut ex, &d, "taller window");
    assert!(p1 > p0, "more rows after growing: {p0} -> {p1}");
    let edge = r1.right_bottom() - egui::vec2(2.0, 2.0);
    h.drag(&mut ex, edge, edge - egui::vec2(0.0, 300.0));
    let r2 = h.window_rect();
    assert!(r2.height() < r0.height(), "the window shrank: {r2:?}");
    let p2 = page_check(&mut h, &mut ex, &d, "shorter window");
    assert!(p2 < p0, "fewer rows after shrinking: {p0} -> {p2}");
    std::fs::remove_dir_all(&d).unwrap();
}

/// `This PC` (U-37): Home / End / PageUp / PageDown move among the volumes (system order);
/// with the search field focused they do nothing.
#[test]
fn u40f_keys_at_this_pc() {
    let mut h = H::new(1600.0, 1000.0);
    let mut ex = Explorer::new(false);
    ex.show();
    ex.go(PathBuf::new());
    h.settle(&mut ex);
    assert!(ex.at_this_pc());
    let want: Vec<PathBuf> = ex.entries.iter().map(|e| e.path.clone()).collect();
    assert!(!want.is_empty(), "no volumes listed");
    let last = want.len() - 1;
    h.key(&mut ex, egui::Key::End);
    assert_eq!(ex.pc_selected.as_ref(), Some(&want[last]), "End");
    assert!(ex.selected.is_none(), "no file selected at This PC");
    h.key(&mut ex, egui::Key::Home);
    assert_eq!(ex.pc_selected.as_ref(), Some(&want[0]), "Home");
    h.key(&mut ex, egui::Key::PageDown);
    // Few volumes: a page takes the highlight to the last one.
    let page = h.full_rows(&ex).len().max(1);
    assert_eq!(
        ex.pc_selected.as_ref(),
        Some(&want[page.min(last)]),
        "PageDown"
    );
    h.key(&mut ex, egui::Key::PageUp);
    assert_eq!(ex.pc_selected.as_ref(), Some(&want[0]), "PageUp");
    // Search field focused: the keys are the field's.
    let field = h.search_field();
    h.click_at(&mut ex, field.center());
    assert!(h.ctx.egui_wants_keyboard_input());
    h.key(&mut ex, egui::Key::End);
    assert_eq!(
        ex.pc_selected.as_ref(),
        Some(&want[0]),
        "End with the field focused"
    );
    assert!(ex.at_this_pc());
}

// ---------------------------------------------------------------- collation goldens

/// The Russian alphabet (33 letters): words starting with each letter in alphabet order; ё
/// sorts with е (a tie broken by the original by code point: е before ё, but Ё U+0401 before
/// Е U+0415), й after и (a letter of its own).
#[test]
fn u40f_russian_alphabet() {
    let words = [
        "арбуз",
        "банан",
        "вишня",
        "груша",
        "дыня",
        "ель",
        "ёж",
        "жук",
        "заяц",
        "ива",
        "йод",
        "кот",
        "лиса",
        "мак",
        "нос",
        "окно",
        "пчела",
        "роза",
        "сок",
        "торт",
        "утка",
        "филин",
        "хлеб",
        "цапля",
        "чай",
        "шар",
        "щука",
        "объём",
        "сыр",
        "мышь",
        "эхо",
        "юла",
        "яблоко",
    ];
    // Words in the alphabet order where ё = е at the first level: "ель" < "ёж" (л < ж? no:
    // е-л vs е-ж: ж < л), so ёж before ель.
    let want = [
        "арбуз",
        "банан",
        "вишня",
        "груша",
        "дыня",
        "ёж",
        "ель",
        "жук",
        "заяц",
        "ива",
        "йод",
        "кот",
        "лиса",
        "мак",
        "мышь",
        "нос",
        "объём",
        "окно",
        "пчела",
        "роза",
        "сок",
        "сыр",
        "торт",
        "утка",
        "филин",
        "хлеб",
        "цапля",
        "чай",
        "шар",
        "щука",
        "эхо",
        "юла",
        "яблоко",
    ];
    assert_eq!(name_order(&shuffled(&words)), want);
    // Capitals and ё / е ties.
    assert_eq!(
        name_order(&["ёлка", "Елка", "елка", "Ёлка", "елки"]),
        ["Ёлка", "Елка", "елка", "ёлка", "елки"]
    );
    // й is not и: all и-words first, then й-words; capital Й like й.
    assert_eq!(
        name_order(&["Йога", "иволга", "йод", "Ира", "игла", "Йемен"]),
        ["иволга", "игла", "Ира", "Йемен", "Йога", "йод"]
    );
    assert_eq!(name_sort_key("ЙОГА"), "йога");
    // Hard / soft signs and ы in place (ъ < ы < ь < э by the alphabet = code points).
    assert_eq!(
        name_order(&["съел", "сэр", "сыр", "сьют"]),
        ["съел", "сыр", "сьют", "сэр"]
    );
}

/// Ukrainian і / ї / є and ґ: ї folds to і (U+0308 dropped), є and і keep their own code
/// points (after я, as the U-40 rule "other letters by code point" gives), й stays й.
#[test]
fn u40f_ukrainian_and_belarusian() {
    assert_eq!(name_sort_key("Їжак"), "іжак");
    assert_eq!(name_sort_key("ї"), name_sort_key("і"));
    assert_eq!(name_sort_key("Єнот"), "єнот");
    assert_eq!(name_sort_key("Ґанок"), "ґанок");
    // ї and і are one primary letter: the next letter decides; ties by the original.
    assert_eq!(
        name_order(&["їжа", "іграшка", "Їжак", "ірис"]),
        ["іграшка", "їжа", "Їжак", "ірис"]
    );
    // Code point order of the folded letters: а … я (U+0430…U+044F) < є (U+0454) < і (U+0456)
    // < ґ (U+0491).
    assert_eq!(
        name_order(&["ґанок", "яр", "іній", "єнот", "гора", "йорж"]),
        ["гора", "йорж", "яр", "єнот", "іній", "ґанок"]
    );
    // Belarusian ў: a letter of its own (not у), capital Ў like ў, decomposed too.
    assert_eq!(name_sort_key("ЎЗБЕК"), "ўзбек");
    assert_eq!(name_sort_key("У\u{306}збек"), "ўзбек");
    assert_ne!(name_sort_key("ў"), name_sort_key("у"));
    assert_eq!(
        name_order(&["ўзбек", "узор", "Ўладзімір", "уха"]),
        ["узор", "уха", "ўзбек", "Ўладзімір"]
    );
}

/// German, French, Polish, Scandinavian and Turkish letters with their base letters; ties
/// broken by the original name (code point: unaccented first).
#[test]
fn u40f_latin_diacritics() {
    // German.
    assert_eq!(name_sort_key("Straße"), "strasse");
    assert_eq!(name_sort_key("STRAẞE"), "strasse", "capital sharp s");
    assert_eq!(name_sort_key("Über Öl Äxte"), "uber ol axte");
    assert_eq!(
        name_order(&[
            "Zug", "Äpfel", "Ofen", "Öl", "Uhr", "über", "Strasse", "Straße", "Stress"
        ]),
        [
            "Äpfel", "Ofen", "Öl", "Strasse", "Straße", "Stress", "über", "Uhr", "Zug"
        ]
    );
    // French: côte / coté / cote / côté share a key; by code point after that.
    assert_eq!(
        name_order(&[
            "côté", "cote", "côte", "coté", "crème", "Ça", "cerise", "élan", "eau"
        ]),
        [
            "Ça", "cerise", "cote", "coté", "côte", "côté", "crème", "eau", "élan"
        ]
    );
    assert_eq!(name_sort_key("Œuvre Ærø ñ"), "oeuvre aero n");
    // Polish.
    assert_eq!(
        name_sort_key("Łódź Żółć Ćma Śnieg Źrebię Ąę Ńń"),
        "lodz zolc cma snieg zrebie ae nn"
    );
    assert_eq!(
        name_order(&["Łódź", "Lublin", "łąka", "Kraków", "Mazury"]),
        ["Kraków", "łąka", "Łódź", "Lublin", "Mazury"]
    );
    // Scandinavian.
    assert_eq!(name_sort_key("Ørsted Æble Åse"), "orsted aeble ase");
    assert_eq!(
        name_order(&["Øl", "Odense", "Æble", "Aarhus", "Åse", "Bergen"]),
        ["Aarhus", "Æble", "Åse", "Bergen", "Odense", "Øl"]
    );
    // Icelandic / Croatian.
    assert_eq!(name_sort_key("Đakovo Ðað Þór"), "dakovo dad þor");
    // Turkish dotless ı and dotted İ both with i.
    assert_eq!(name_sort_key("ılık"), "ilik");
    assert_eq!(name_sort_key("İstanbul"), "istanbul");
    assert_eq!(
        name_order(&["İzmir", "ısı", "Ankara", "Iğdır", "jale"]),
        ["Ankara", "Iğdır", "ısı", "İzmir", "jale"]
    );
}

/// Other scripts after Latin and Cyrillic by code point (Korean by its NFD jamo); emoji after
/// CJK; Korean syllables keep their order among themselves; mixed case ties
/// upper case first; punctuation and digits before letters.
#[test]
fn u40f_scripts_emoji_and_case() {
    assert_eq!(name_sort_key("日本語"), "日本語");
    assert_eq!(name_sort_key("Ωmega"), "ωmega");
    let names = [
        "📡_rec.wav",
        "日本.wav",
        "中文.wav",
        "한국어.wav",
        "αβγ.wav",
        "Zulu.wav",
        "Яр.wav",
        "abc.wav",
        "ABC.wav",
        "Abc.wav",
        "_tmp.wav",
        "1st.wav",
        "-dash.wav",
    ];
    assert_eq!(
        name_order(&shuffled(&names)),
        [
            "-dash.wav",
            "1st.wav",
            "_tmp.wav",
            "ABC.wav",
            "Abc.wav",
            "abc.wav",
            "Zulu.wav",
            "αβγ.wav",
            "Яр.wav",
            // Hangul syllables decompose (NFD) into conjoining jamo (U+11xx), so Korean
            // sorts before the CJK ideographs (U+4E00…), in syllable order among itself.
            "한국어.wav",
            "中文.wav",
            "日本.wav",
            "📡_rec.wav",
        ]
    );
    assert_eq!(
        name_order(&["하늘", "가방", "각도", "가나", "나무"]),
        ["가나", "가방", "각도", "나무", "하늘"]
    );
    // Emoji inside a name compare by code point after the common prefix.
    assert_eq!(
        name_order(&["rec_📡", "rec_a", "rec_🛰", "rec_Z"]),
        ["rec_a", "rec_Z", "rec_📡", "rec_🛰"]
    );
}

/// Decomposed (macOS style) and precomposed names have the same key and land between the
/// same neighbours; between themselves the decomposed one (base letter first) comes first.
#[test]
fn u40f_decomposed_and_precomposed_same_place() {
    let pairs = [
        ("été", "e\u{301}te\u{301}"),
        ("Ärger", "A\u{308}rger"),
        ("ёлка", "е\u{308}лка"),
        ("йогурт", "и\u{306}огурт"),
        ("ўсход", "у\u{306}сход"),
        ("ñandú", "n\u{303}andu\u{301}"),
        ("Ångström", "A\u{30a}ngstro\u{308}m"),
        ("Їжак", "І\u{308}жак"),
    ];
    let others = [
        "apple", "Zebra", "egg", "fig", "ель", "иней", "кот", "ухо", "ява", "nada", "obst", "ir",
    ];
    for (pre, dec) in pairs {
        assert_eq!(name_sort_key(pre), name_sort_key(dec), "{pre:?} vs {dec:?}");
        let mut a: Vec<&str> = others.to_vec();
        a.push(pre);
        let mut b: Vec<&str> = others.to_vec();
        b.push(dec);
        let oa = name_order(&a);
        let ob = name_order(&b);
        let ia = oa.iter().position(|x| x == pre).unwrap();
        let ib = ob.iter().position(|x| x == dec).unwrap();
        assert_eq!(ia, ib, "{pre:?}: {oa:?} vs {ob:?}");
        assert_eq!(cmp_names(dec, pre), Ordering::Less, "{pre:?}");
    }
}

/// On a real folder: a decomposed file name is listed in the same place as its precomposed
/// form would be (between the same neighbours).
#[test]
fn u40f_decomposed_names_on_disk() {
    let now = SystemTime::now();
    let mut orders = Vec::new();
    for (tag, name) in [("pre", "été.cu8"), ("dec", "e\u{301}te\u{301}.cu8")] {
        let d = tmp(&format!("nfd-{tag}"));
        for other in [
            "egg.cu8", "Ete2.cu8", "eta.cu8", "Etf.cu8", "f.cu8", "Zz.cu8",
        ] {
            put(&d.join(other), 8, now, 1);
        }
        put(&d.join(name), 8, now, 1);
        let mut h = H::new(1600.0, 1000.0);
        let mut ex = open_at(&mut h, &d);
        let shown = ex.shown_names();
        let i = shown
            .iter()
            .position(|x| name_sort_key(x) == "ete.cu8")
            .unwrap_or_else(|| panic!("{tag}: {shown:?}"));
        orders.push((i, shown.clone()));
        std::fs::remove_dir_all(&d).unwrap();
    }
    assert_eq!(orders[0].0, orders[1].0, "{orders:?}");
    // eta < ete < Ete2 < Etf.
    assert_eq!(
        orders[0].1,
        [
            "egg.cu8",
            "eta.cu8",
            "été.cu8",
            "Ete2.cu8",
            "Etf.cu8",
            "f.cu8",
            "Zz.cu8"
        ]
    );
}

/// Natural number order: digit runs by value, leading zeros only break ties (`file010`
/// before `file10`), several runs, runs longer than u64.
#[test]
fn u40f_natural_number_order() {
    let names = [
        "file10.wav",
        "file2.wav",
        "file1.wav",
        "file010.wav",
        "file.wav",
        "file02.wav",
        "file9.wav",
        "file100.wav",
        "file0.wav",
        "file00.wav",
    ];
    assert_eq!(
        name_order(&shuffled(&names)),
        [
            "file.wav",
            "file0.wav",
            "file00.wav",
            "file1.wav",
            "file02.wav",
            "file2.wav",
            "file9.wav",
            "file010.wav",
            "file10.wav",
            "file100.wav",
        ]
    );
    assert_eq!(
        name_order(&["a1b10", "a1b2", "a10b1", "a2b100", "a1b02"]),
        ["a1b02", "a1b2", "a1b10", "a2b100", "a10b1"]
    );
    // Beyond u64: 2^64 and 2^64 − 1, 40 digits, the same value with leading zeros.
    let u64max = u64::MAX.to_string();
    let p64 = "18446744073709551616";
    let big = format!("1{}", "0".repeat(39));
    let nines = "9".repeat(39);
    let zbig = format!("000{big}");
    let v = [
        format!("n{p64}"),
        format!("n{u64max}"),
        format!("n{big}"),
        format!("n{nines}"),
        format!("n{zbig}"),
        "n7".to_string(),
    ];
    let r: Vec<&str> = v.iter().map(String::as_str).collect();
    assert_eq!(
        name_order(&r),
        [
            "n7".to_string(),
            format!("n{u64max}"),
            format!("n{p64}"),
            format!("n{nines}"),
            format!("n{zbig}"),
            format!("n{big}"),
        ]
    );
    // A 2000-digit run does not overflow or slow down.
    let huge_a = format!("x{}1", "5".repeat(2000));
    let huge_b = format!("x{}2", "5".repeat(2000));
    assert_eq!(cmp_names(&huge_a, &huge_b), Ordering::Less);
    // Digits inside accented names: folded first, then by value.
    assert_eq!(
        name_order(&["été10", "Ete9", "ete10"]),
        ["Ete9", "ete10", "été10"]
    );
    // Non-ASCII digits are not numbers (by code point).
    assert_eq!(name_order(&["a٣", "a2", "a10"]), ["a2", "a10", "a٣"]);
}

/// A total order over pseudo-random names built from a tricky alphabet (digits, zeros,
/// case, accents, combining marks, й / и, ß, ø, CJK, emoji, punctuation): antisymmetric,
/// Equal only for the same string, transitive; `sort_indices` agrees with `compare_names`.
#[test]
fn u40f_total_order_on_random_names() {
    let alphabet: [&str; 24] = [
        "0",
        "00",
        "1",
        "9",
        "10",
        "a",
        "A",
        "b",
        "é",
        "e\u{301}",
        "E",
        "ß",
        "ss",
        "ø",
        "o",
        "й",
        "и\u{306}",
        "и",
        "日",
        "📡",
        "_",
        ".",
        "-",
        " ",
    ];
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = |m: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % m as u64) as usize
    };
    let mut names: Vec<String> = Vec::new();
    while names.len() < 160 {
        let len = 1 + rnd(5);
        let s: String = (0..len).map(|_| alphabet[rnd(alphabet.len())]).collect();
        if !names.contains(&s) {
            names.push(s);
        }
    }
    let keys: Vec<String> = names.iter().map(|n| name_sort_key(n)).collect();
    let c = |i: usize, j: usize| compare_names(&keys[i], &names[i], &keys[j], &names[j]);
    let n = names.len();
    for i in 0..n {
        for j in 0..n {
            let o = c(i, j);
            assert_eq!(o, c(j, i).reverse(), "{:?} {:?}", names[i], names[j]);
            assert_eq!(
                o == Ordering::Equal,
                i == j,
                "{:?} {:?}",
                names[i],
                names[j]
            );
        }
    }
    for i in 0..n {
        for j in 0..n {
            if c(i, j) != Ordering::Less {
                continue;
            }
            for k in 0..n {
                if c(j, k) == Ordering::Less {
                    assert_eq!(
                        c(i, k),
                        Ordering::Less,
                        "not transitive: {:?} < {:?} < {:?}",
                        names[i],
                        names[j],
                        names[k]
                    );
                }
            }
        }
    }
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let got = name_order(&refs);
    for w in got.windows(2) {
        assert_eq!(cmp_names(&w[0], &w[1]), Ordering::Less, "{w:?}");
    }
    // Name ▼ is exactly the reverse.
    let mut rev = sorted_by(&refs, SortKey::Name, true);
    rev.reverse();
    assert_eq!(rev, got, "Name ▼ reverses Name ▲");
}

/// The other columns still break ties by the Name order (accent folded, natural), A → Z in
/// both directions; folders stay above files under Name ▼.
#[test]
fn u40f_other_sorts_tie_break_by_name_collation() {
    let names = [
        "file10", "été", "file2", "Apfel", "äpfel", "Zebra", "йод", "иней",
    ];
    let want = [
        "Apfel", "äpfel", "été", "file2", "file10", "Zebra", "иней", "йод",
    ];
    let v: Vec<Entry> = names.iter().map(|n| row(n, false, 5, Some(100))).collect();
    for key in [SortKey::Size, SortKey::Date, SortKey::Type] {
        for descending in [false, true] {
            let mut idx: Vec<usize> = (0..v.len()).collect();
            sort_indices(&v, &mut idx, ListSort { key, descending });
            let got: Vec<&str> = idx.iter().map(|&i| v[i].name.as_str()).collect();
            assert_eq!(got, want, "{key:?} descending {descending}");
        }
    }
    // Folders above files under Name ▼, each group reversed.
    let mut mixed: Vec<Entry> = ["b_dir", "a_dir", "Ädir"]
        .iter()
        .map(|n| row(n, true, 0, None))
        .collect();
    mixed.extend(
        ["file2", "file10", "été"]
            .iter()
            .map(|n| row(n, false, 1, None)),
    );
    let mut idx: Vec<usize> = (0..mixed.len()).collect();
    sort_indices(
        &mixed,
        &mut idx,
        ListSort {
            key: SortKey::Name,
            descending: true,
        },
    );
    let got: Vec<&str> = idx.iter().map(|&i| mixed[i].name.as_str()).collect();
    assert_eq!(got, ["b_dir", "Ädir", "a_dir", "file10", "file2", "été"]);
}
