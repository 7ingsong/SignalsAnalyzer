//! U-40 (GitHub #48): the order of the Open file list comes from `settings.json` at start and
//! a header click is written back to the settings.

use super::*;
use crate::explorer::{ListSort, SortKey};

fn frame(a: &mut SaApp) {
    let ctx = a.ctx.clone();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1400.0, 900.0),
        )),
        ..Default::default()
    };
    let mut f = eframe::Frame::_new_kittest();
    let out = ctx.run_ui(input, |ui| eframe::App::ui(a, ui, &mut f));
    out.drop_without_applying_deltas();
}

/// A settings.json with Date ▼ gives an explorer sorted by Date ▼ at start.
#[test]
fn explorer_order_is_loaded_at_start() {
    let dir = std::env::temp_dir().join(format!("sa-u40-start-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("settings.json");
    std::fs::write(
        &f,
        r#"{"explorer_sort": {"key": "date", "descending": true}}"#,
    )
    .unwrap();
    let loaded = crate::settings::Settings::load_from(&f);
    let want = ListSort {
        key: SortKey::Date,
        descending: true,
    };
    assert_eq!(loaded.explorer_sort, want);
    super::TEST_START_SETTINGS.with(|t| *t.borrow_mut() = Some(loaded));
    let mut a = SaApp::with_context(egui::Context::default(), None, Default::default());
    assert_eq!(a.explorer.sort, want);
    assert_eq!(a.settings.explorer_sort, want);
    frame(&mut a);
    assert_eq!(a.explorer.sort, want, "not reset by the first frame");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn explorer_order_follows_the_settings() {
    let mut a = SaApp::with_context(egui::Context::default(), None, Default::default());
    assert_eq!(a.explorer.sort, ListSort::default());
    assert_eq!(a.settings.explorer_sort, ListSort::default());
    let date = ListSort::default().clicked(SortKey::Date);
    a.explorer.sort = date;
    frame(&mut a);
    assert_eq!(a.settings.explorer_sort, date, "the click is remembered");
    frame(&mut a);
    assert_eq!(a.explorer.sort, date);
}
