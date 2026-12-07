//! Colours of the toolbar buttons with and without Options ▸ Bright icons (U-12). No other
//! module of the program is used, so `mdi.rs` (also compiled into integration tests by
//! path) can draw its title-bar buttons with it; `ui_kit` re-exports it.

use eframe::egui::{self, Color32, Stroke};

fn bright_icons_id() -> egui::Id {
    egui::Id::unique("sa_bright_icons")
}

/// Options ▸ Bright icons (U-12): every toolbar button of every window (`ui_kit::tool`,
/// `sa_icons::icon_button`, the title-bar buttons of `mdi`) reads this flag, so one call
/// switches them all.
pub fn set_bright_icons(ctx: &egui::Context, on: bool) {
    ctx.data_mut(|d| d.insert_temp(bright_icons_id(), on));
}

/// Whether Options ▸ Bright icons is on (U-12).
pub fn bright_icons(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp(bright_icons_id())).unwrap_or(false)
}

/// Move `c` toward white by `t` (0…1), keeping alpha.
fn lighten(c: Color32, t: f32) -> Color32 {
    let f = |v: u8| (v as f32 + (255.0 - v as f32) * t).round() as u8;
    Color32::from_rgba_unmultiplied(f(c.r()), f(c.g()), f(c.b()), c.a())
}

/// Push `c` away from its grey by `k` (> 1: more vivid), keeping alpha.
fn saturate(c: Color32, k: f32) -> Color32 {
    let m = (c.r() as f32 + c.g() as f32 + c.b() as f32) / 3.0;
    let f = |v: u8| (m + (v as f32 - m) * k).round().clamp(0.0, 255.0) as u8;
    Color32::from_rgba_unmultiplied(f(c.r()), f(c.g()), f(c.b()), c.a())
}

/// Background of a toolbar button (U-12). Normal: the theme's button background (the
/// hovered colour when `hovered`). Bright icons: a clearly lighter face in the dark theme
/// and white in the light one, so the bar stands out from the window.
pub fn button_fill(visuals: &egui::Visuals, hovered: bool, bright: bool) -> Color32 {
    let base = if hovered {
        visuals.widgets.hovered.bg_fill
    } else {
        visuals.widgets.inactive.weak_bg_fill
    };
    match (bright, visuals.dark_mode) {
        (false, _) => base,
        (true, true) => lighten(base, if hovered { 0.3 } else { 0.22 }),
        (true, false) => {
            if hovered {
                lighten(base, 0.5)
            } else {
                Color32::WHITE
            }
        }
    }
}

/// Outline of a toolbar button with Bright icons (U-12), so the lighter face stands out from
/// the panel (in the light theme the face is white on an almost white panel); none without.
pub fn button_outline(visuals: &egui::Visuals, bright: bool) -> Stroke {
    match (bright, visuals.dark_mode) {
        (false, _) => Stroke::NONE,
        (true, true) => Stroke::new(1.0, Color32::from_gray(135)),
        (true, false) => Stroke::new(1.0, Color32::from_gray(160)),
    }
}

/// Colour of an icon's drawing (U-12): `c` is the colour the icon is designed with. Grey
/// when disabled (in the dark theme darker than the normal face and lighter than the bright
/// one, in the light theme lighter than the enabled colours). Bright icons keep each icon's
/// own colours and never grey them: more vivid and a little lighter in the dark theme, more
/// vivid in the light theme.
pub fn icon_ink(c: Color32, dark: bool, enabled: bool, bright: bool) -> Color32 {
    if !enabled {
        // Clearly apart from the face (the bright dark face is about grey 95) and from the
        // enabled neutral grey (about 190).
        return match (dark, bright) {
            (true, false) => Color32::from_gray(95),
            (true, true) => Color32::from_gray(128),
            (false, _) => Color32::from_gray(170),
        };
    }
    match (bright, dark) {
        (false, _) => c,
        (true, true) => lighten(saturate(c, 1.3), 0.18),
        (true, false) => saturate(c, 1.35),
    }
}

/// Stroke width of an icon's drawing (U-12): a little bolder with Bright icons.
pub fn icon_width(w: f32, bright: bool) -> f32 {
    if bright { w * 1.25 } else { w }
}
