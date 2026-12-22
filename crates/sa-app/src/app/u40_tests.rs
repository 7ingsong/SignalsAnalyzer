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
