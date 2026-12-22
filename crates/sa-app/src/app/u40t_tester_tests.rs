//! Tester, U-40 (GitHub #48), on the whole application:
//!
//! * Real clicks on the explorer's column titles (found by their painted text) change the
//!   order and the app's settings follow at once (`explorer_sort`); the arrow moves with them.
//! * Tests do not persist the settings: the clicks leave the user's settings.json untouched.
//! * Start-up: every valid order from settings.json is the explorer's; missing, broken,
//!   wrongly typed, wrongly cased or partial values give Name ▲ (a partial object keeps the
//!   field given), unknown fields are ignored; the saved JSON uses the documented form.
//! * The order survives closing and reopening the explorer in the same run.

use super::*;
use crate::explorer::{ListSort, SortKey};
use egui::{Event, Modifiers, PointerButton, Pos2, Rect};
use std::time::{Duration, Instant, SystemTime};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);

struct Run {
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

impl Run {
    fn frame(&mut self, a: &mut SaApp, events: Vec<Event>) {
        self.time += 0.05;
        let ctx = a.ctx.clone();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SCREEN)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let out = ctx.run_ui(input, |ui| eframe::App::ui(a, ui, &mut f));
        self.texts = collect(&out.shapes);
        out.drop_without_applying_deltas();
    }

    fn settle(&mut self, a: &mut SaApp) {
        let t0 = Instant::now();
        loop {
            self.frame(a, Vec::new());
            if !a.explorer.busy() {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(30), "listing");
            std::thread::sleep(Duration::from_millis(5));
        }
        self.frame(a, Vec::new());
    }

    /// The painted title of a column (`Date`, `Date ▲`, `Date ▼`): exactly one.
    fn title(&self, t: &str) -> (String, Rect) {
        let hits: Vec<&(String, Rect)> = self
            .texts
            .iter()
            .filter(|(s, _)| s == t || *s == format!("{t} ▲") || *s == format!("{t} ▼"))
            .collect();
        assert_eq!(hits.len(), 1, "title {t}: {hits:?}");
        hits[0].clone()
    }

    fn click_title(&mut self, a: &mut SaApp, t: &str) {
        let pos = self.title(t).1.center();
        self.frame(a, vec![Event::PointerMoved(pos)]);
        for pressed in [true, false] {
            self.frame(
                a,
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
}

fn tmp(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u40t-app-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap()
}

fn wav(p: &std::path::Path, age: u64) {
    sa_io::write_wav_file(
        p,
        &sa_gen::tone(8000.0, 200, 100.0, 0.5, 0.0),
        8000.0,
        sa_io::WavSampleFormat::Pcm16,
    )
    .unwrap();
    let f = std::fs::File::options().write(true).open(p).unwrap();
    f.set_modified(SystemTime::now() - Duration::from_secs(age))
        .unwrap();
}

fn ls(key: SortKey, descending: bool) -> ListSort {
    ListSort { key, descending }
}

/// The user's settings.json (and a leftover temporary file of this process), as bytes.
fn settings_on_disk() -> (Option<Vec<u8>>, bool) {
    let Some(d) = crate::settings::config_dir() else {
        return (None, false);
    };
    let f = d.join("settings.json");
    let tmp = f.with_extension(format!("json.tmp{}", std::process::id()));
    (std::fs::read(&f).ok(), tmp.exists())
}

/// Clicks on the painted titles in the running app: the order and the settings follow each
/// click, the arrow moves; the user's settings.json is not written by a test run
/// (`persist_settings` off); closing and reopening the explorer keeps the order.
#[test]
fn u40t_clicks_in_the_app_update_settings_without_writing_the_file() {
    let d = tmp("clicks");
    for (n, age) in [("old.wav", 300), ("new.wav", 10), ("mid.wav", 100)] {
        wav(&d.join(n), age);
    }
    let before = settings_on_disk();
    let mut a = SaApp::with_context(egui::Context::default(), None, Default::default());
    assert!(!a.persist_settings, "tests never persist");
    assert_eq!(a.settings.explorer_sort, ListSort::default());
    a.explorer.show_file(&d.join("mid.wav"), None);
    let mut r = Run {
        time: 0.0,
        texts: Vec::new(),
    };
    r.settle(&mut a);
    assert_eq!(r.title("Name").0, "Name ▲");
    assert_eq!(r.title("Date").0, "Date");
    use SortKey::*;
    for (t, want, painted) in [
        ("Date", ls(Date, true), "Date ▼"),
        ("Date", ls(Date, false), "Date ▲"),
        ("Size", ls(Size, true), "Size ▼"),
        ("Type/Ext", ls(Type, false), "Type/Ext ▲"),
        ("Name", ls(Name, false), "Name ▲"),
        ("Name", ls(Name, true), "Name ▼"),
        ("Date", ls(Date, true), "Date ▼"),
    ] {
        r.click_title(&mut a, t);
        assert_eq!(a.explorer.sort, want, "click on {t}");
        assert_eq!(a.settings.explorer_sort, want, "settings after {t}");
        r.frame(&mut a, Vec::new());
        assert_eq!(r.title(t).0, painted);
    }
    assert!(a.explorer.open);
    assert_eq!(
        settings_on_disk(),
        before,
        "a test run leaves settings.json alone"
    );
    // Closed (without saving the folder: the test explorer would write last_dir.txt) and
    // opened again: the same order.
    a.explorer.open = false;
    r.frame(&mut a, Vec::new());
    a.explorer.show_file(&d.join("new.wav"), None);
    r.settle(&mut a);
    assert_eq!(a.explorer.sort, ls(Date, true));
    assert_eq!(r.title("Date").0, "Date ▼");
    assert_eq!(a.settings.explorer_sort, ls(Date, true));
    let _ = std::fs::remove_dir_all(&d);
}

/// Start-up from a settings.json: every valid order is taken; broken values give Name ▲ and
/// keep the other options; a partial object keeps the field given; unknown fields are
/// ignored.
#[test]
fn u40t_start_up_orders_from_settings_json() {
    let dir = tmp("start");
    let f = dir.join("settings.json");
    let dflt = ListSort::default();
    use SortKey::*;
    let cases: Vec<(String, ListSort)> = vec![
        // Valid, all eight.
        (
            r#"{"explorer_sort": {"key": "name", "descending": false}}"#.into(),
            ls(Name, false),
        ),
        (
            r#"{"explorer_sort": {"key": "name", "descending": true}}"#.into(),
            ls(Name, true),
        ),
        (
            r#"{"explorer_sort": {"key": "type", "descending": false}}"#.into(),
            ls(Type, false),
        ),
        (
            r#"{"explorer_sort": {"key": "type", "descending": true}}"#.into(),
            ls(Type, true),
        ),
        (
            r#"{"explorer_sort": {"key": "size", "descending": false}}"#.into(),
            ls(Size, false),
        ),
        (
            r#"{"explorer_sort": {"key": "size", "descending": true}}"#.into(),
            ls(Size, true),
        ),
        (
            r#"{"explorer_sort": {"key": "date", "descending": false}}"#.into(),
            ls(Date, false),
        ),
        (
            r#"{"explorer_sort": {"key": "date", "descending": true}}"#.into(),
            ls(Date, true),
        ),
        // Unknown fields (inside and outside) are ignored.
        (
            r#"{"future": 1, "explorer_sort": {"key": "date", "descending": true, "x": [1]}}"#
                .into(),
            ls(Date, true),
        ),
        // Partial: the field given is kept.
        (
            r#"{"explorer_sort": {"descending": true}}"#.into(),
            ls(Name, true),
        ),
        (
            r#"{"explorer_sort": {"key": "date"}}"#.into(),
            ls(Date, false),
        ),
        (r#"{"explorer_sort": {}}"#.into(), dflt),
        // Older file, broken values: Name ▲.
        ("{}".into(), dflt),
        (r#"{"explorer_sort": null}"#.into(), dflt),
        (r#"{"explorer_sort": []}"#.into(), dflt),
        (r#"{"explorer_sort": 3}"#.into(), dflt),
        (r#"{"explorer_sort": "date"}"#.into(), dflt),
        (
            r#"{"explorer_sort": {"key": "Date", "descending": true}}"#.into(),
            dflt,
        ),
        (
            r#"{"explorer_sort": {"key": "DATE", "descending": true}}"#.into(),
            dflt,
        ),
        (
            r#"{"explorer_sort": {"key": "modified", "descending": true}}"#.into(),
            dflt,
        ),
        (
            r#"{"explorer_sort": {"key": 3, "descending": true}}"#.into(),
            dflt,
        ),
        (
            r#"{"explorer_sort": {"key": "date", "descending": 1}}"#.into(),
            dflt,
        ),
        (
            r#"{"explorer_sort": {"key": "date", "descending": null}}"#.into(),
            dflt,
        ),
        (
            r#"{"explorer_sort": {"key": null, "descending": true}}"#.into(),
            dflt,
        ),
    ];
    for (text, want) in cases {
        // The other options are kept whatever the order's value.
        let full = text.replacen('{', r#"{"show_scales": false, "#, 1);
        let full = full.replace(", }", "}");
        std::fs::write(&f, &full).unwrap();
        let s = crate::settings::Settings::load_from(&f);
        assert_eq!(s.explorer_sort, want, "{full}");
        assert!(!s.show_scales, "{full}: the other options kept");
        super::TEST_START_SETTINGS.with(|t| *t.borrow_mut() = Some(s));
        let a = SaApp::with_context(egui::Context::default(), None, Default::default());
        assert_eq!(a.explorer.sort, want, "{full}: the explorer at start");
        assert_eq!(a.settings.explorer_sort, want, "{full}");
    }
    // A whole file that is not JSON, a missing file: the defaults.
    std::fs::write(&f, "explorer_sort = date").unwrap();
    assert_eq!(crate::settings::Settings::load_from(&f).explorer_sort, dflt);
    assert_eq!(
        crate::settings::Settings::load_from(&dir.join("missing.json")).explorer_sort,
        dflt
    );
    // The saved form is the documented one.
    let s = crate::settings::Settings {
        explorer_sort: ls(Date, true),
        ..Default::default()
    };
    s.save_to(&f).unwrap();
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
    assert_eq!(
        v["explorer_sort"],
        serde_json::json!({"key": "date", "descending": true})
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A start with Date ▼ from the settings shows the list newest first at once and a click
/// from there flips it (the first click is not Date's "first direction" again).
#[test]
fn u40t_start_with_date_desc_then_click() {
    let d = tmp("startdate");
    for (n, age) in [("a.wav", 300), ("b.wav", 10), ("c.wav", 100)] {
        wav(&d.join(n), age);
    }
    let s = crate::settings::Settings {
        explorer_sort: ls(SortKey::Date, true),
        ..Default::default()
    };
    super::TEST_START_SETTINGS.with(|t| *t.borrow_mut() = Some(s));
    let mut a = SaApp::with_context(egui::Context::default(), None, Default::default());
    a.explorer.show_file(&d.join("a.wav"), None);
    let mut r = Run {
        time: 0.0,
        texts: Vec::new(),
    };
    r.settle(&mut a);
    assert_eq!(r.title("Date").0, "Date ▼");
    // The rows are painted newest first: b above c above a.
    let y = |r: &Run, n: &str| {
        // The row (left-most of the texts equal to the name; the info box may repeat it).
        r.texts
            .iter()
            .filter(|(t, _)| t == n)
            .min_by(|p, q| p.1.left().total_cmp(&q.1.left()))
            .unwrap_or_else(|| panic!("{n} painted"))
            .1
            .top()
    };
    assert!(y(&r, "b.wav") < y(&r, "c.wav") && y(&r, "c.wav") < y(&r, "a.wav"));
    r.click_title(&mut a, "Date");
    assert_eq!(a.explorer.sort, ls(SortKey::Date, false));
    assert_eq!(a.settings.explorer_sort, ls(SortKey::Date, false));
    r.frame(&mut a, Vec::new());
    assert!(y(&r, "a.wav") < y(&r, "c.wav") && y(&r, "c.wav") < y(&r, "b.wav"));
    let _ = std::fs::remove_dir_all(&d);
}
