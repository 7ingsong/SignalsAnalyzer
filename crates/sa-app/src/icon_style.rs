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

/// `c` mixed with `to` by `t` (0…1) in its unmultiplied channels, keeping alpha.
fn mix(c: Color32, to: u8, t: f32) -> Color32 {
    let [r, g, b, a] = c.to_srgba_unmultiplied();
    let f = |v: u8| (v as f32 + (to as f32 - v as f32) * t).round() as u8;
    Color32::from_rgba_unmultiplied(f(r), f(g), f(b), a)
}

/// Push `c` away from its grey by `k` (> 1: more vivid), keeping alpha (unmultiplied
/// channels, so a translucent colour is treated like the opaque one).
fn saturate(c: Color32, k: f32) -> Color32 {
    let [r, g, b, a] = c.to_srgba_unmultiplied();
    let m = (r as f32 + g as f32 + b as f32) / 3.0;
    let f = |v: u8| (m + (v as f32 - m) * k).round().clamp(0.0, 255.0) as u8;
    Color32::from_rgba_unmultiplied(f(r), f(g), f(b), a)
}

/// `c` (any alpha) composited over the opaque `bg`.
fn over(c: Color32, bg: Color32) -> Color32 {
    let [r, g, b, a] = c.to_srgba_unmultiplied();
    let t = a as f32 / 255.0;
    let m = |x: u8, y: u8| (x as f32 * t + y as f32 * (1.0 - t)).round() as u8;
    Color32::from_rgb(m(r, bg.r()), m(g, bg.g()), m(b, bg.b()))
}

fn luma(c: Color32) -> f32 {
    0.299 * c.r() as f32 + 0.587 * c.g() as f32 + 0.114 * c.b() as f32
}

/// WCAG 2 relative luminance of an opaque colour.
fn rel_lum(c: Color32) -> f32 {
    let lin = |v: u8| {
        let c = v as f32 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b())
}

/// WCAG 2 contrast ratio of two opaque colours.
fn contrast(a: Color32, b: Color32) -> f32 {
    let (a, b) = (rel_lum(a), rel_lum(b));
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

/// Background of a toolbar button (U-12). Normal: the theme's button background (the
/// hovered colour when `hovered`). Bright icons: in the dark theme only slightly lighter
/// (grey 58, hovered 76), so the brighter drawing keeps its contrast; in the light theme
/// white (hovered: half-way to white). [`button_outline`] sets the face off the panel.
pub fn button_fill(visuals: &egui::Visuals, hovered: bool, bright: bool) -> Color32 {
    let base = if hovered {
        visuals.widgets.hovered.bg_fill
    } else {
        visuals.widgets.inactive.weak_bg_fill
    };
    match (bright, visuals.dark_mode) {
        (false, _) => base,
        (true, true) => Color32::from_gray(if hovered { 76 } else { 58 }),
        (true, false) => {
            if hovered {
                mix(base, 255, 0.5)
            } else {
                Color32::WHITE
            }
        }
    }
}

/// Outline of a toolbar button with Bright icons (U-12), so the face stands out from the
/// panel; none without.
pub fn button_outline(visuals: &egui::Visuals, bright: bool) -> Stroke {
    match (bright, visuals.dark_mode) {
        (false, _) => Stroke::NONE,
        (true, true) => Stroke::new(1.0, Color32::from_gray(135)),
        (true, false) => Stroke::new(1.0, Color32::from_gray(160)),
    }
}

/// The two faces (normal, hovered) a toolbar icon is drawn on, for the default visuals.
fn faces(dark: bool, bright: bool) -> [Color32; 2] {
    static FACES: std::sync::OnceLock<[[Color32; 2]; 4]> = std::sync::OnceLock::new();
    let all = FACES.get_or_init(|| {
        let f = |dark: bool, bright: bool| {
            let v = if dark {
                egui::Visuals::dark()
            } else {
                egui::Visuals::light()
            };
            [
                button_fill(&v, false, bright),
                button_fill(&v, true, bright),
            ]
        };
        [
            f(false, false),
            f(false, true),
            f(true, false),
            f(true, true),
        ]
    });
    all[usize::from(dark) * 2 + usize::from(bright)]
}

/// Least luma difference of an enabled icon colour from its face (normal and hovered).
pub const MIN_INK_LUMA: f32 = 32.0;
/// Least WCAG contrast of an enabled icon colour on its face with Bright icons (WCAG 2.1
/// SC 1.4.11 asks 3:1 for graphics; a little margin for rounding).
pub const MIN_INK_CONTRAST: f32 = 3.15;

/// Whether `ink` stands out from both faces of the mode.
fn stands_out(ink: Color32, faces: &[Color32; 2], bright: bool) -> bool {
    faces.iter().all(|&f| {
        let fg = over(ink, f);
        (luma(fg) - luma(f)).abs() >= MIN_INK_LUMA
            && (!bright || contrast(fg, f) >= MIN_INK_CONTRAST)
    })
}

/// Colour of an icon's drawing (U-12): `c` is the colour the icon is designed with.
///
/// Disabled: grey (in the dark theme darker than the normal face and lighter than the
/// bright one, in the light theme lighter than the enabled colours).
///
/// Enabled: the icon's own colour, made more vivid with Bright icons, then moved toward
/// white (dark theme) or black (light theme) only as far as needed to stand out from the
/// button face, normal and hovered: at least [`MIN_INK_LUMA`] luma apart, and with Bright
/// icons at least [`MIN_INK_CONTRAST`]:1. A translucent colour gets the channels of the
/// opaque one; only its alpha is raised as far as needed for it to stand out as drawn
/// (composited on the face). Colours never turn grey.
pub fn icon_ink(c: Color32, dark: bool, enabled: bool, bright: bool) -> Color32 {
    if !enabled {
        // Clearly apart from the faces (grey 50–76 in the dark theme) and from the enabled
        // neutral grey (about 190).
        return match (dark, bright) {
            (true, false) => Color32::from_gray(95),
            (true, true) => Color32::from_gray(128),
            (false, _) => Color32::from_gray(170),
        };
    }
    let base = match (bright, dark) {
        (false, _) => c,
        (true, true) => saturate(c, 1.3),
        (true, false) => saturate(c, 1.35),
    };
    let faces = faces(dark, bright);
    let to = if dark { 255 } else { 0 };
    let [r, g, b, a] = base.to_srgba_unmultiplied();
    let opaque = Color32::from_rgb(r, g, b);
    let ink = (0..=40)
        .map(|k| mix(opaque, to, k as f32 / 40.0))
        .find(|&x| stands_out(x, &faces, bright))
        .unwrap_or_else(|| mix(opaque, to, 1.0));
    let [r, g, b, _] = ink.to_srgba_unmultiplied();
    (a..=255)
        .step_by(4)
        .chain(std::iter::once(255))
        .map(|a| Color32::from_rgba_unmultiplied(r, g, b, a))
        .find(|&x| stands_out(x, &faces, bright))
        .unwrap_or(ink)
}

/// Stroke width of an icon's drawing (U-12): a little bolder with Bright icons.
pub fn icon_width(w: f32, bright: bool) -> f32 {
    if bright { w * 1.25 } else { w }
}
