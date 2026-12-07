//! U-12: Options ▸ Theme and Bright icons on the whole application in a headless egui
//! context.

use super::*;

const SCREEN: egui::Vec2 = egui::vec2(1200.0, 800.0);

fn app_with(opts: StartupOptions) -> SaApp {
    SaApp::with_context(egui::Context::default(), None, opts)
}

/// One full frame of the app (no GPU).
fn frame(a: &mut SaApp) {
    let ctx = a.ctx.clone();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, SCREEN)),
        ..Default::default()
    };
    let mut f = eframe::Frame::_new_kittest();
    let out = ctx.run_ui(input, |ui| eframe::App::ui(a, ui, &mut f));
    out.drop_without_applying_deltas();
}

fn preference(a: &SaApp) -> egui::ThemePreference {
    a.ctx.options(|o| o.theme_preference)
}

#[test]
fn theme_menu_switches_the_context_at_once() {
    let mut a = app_with(Default::default());
    assert_eq!(preference(&a), egui::ThemePreference::System, "default");
    assert!(!crate::ui_kit::bright_icons(&a.ctx), "default off");
    frame(&mut a);
    let ctx = a.ctx.clone();
    for (choice, theme) in [
        (ThemeChoice::Light, egui::Theme::Light),
        (ThemeChoice::Dark, egui::Theme::Dark),
        (ThemeChoice::Light, egui::Theme::Light),
    ] {
        a.choose_theme(&ctx, choice);
        assert_eq!(a.settings.theme, choice, "remembered");
        assert_eq!(preference(&a), choice.preference());
        frame(&mut a);
        assert_eq!(a.ctx.theme(), theme);
        assert_eq!(
            a.ctx.global_style().visuals.dark_mode,
            theme == egui::Theme::Dark,
            "{choice:?}: the visuals follow"
        );
    }
    a.choose_theme(&ctx, ThemeChoice::System);
    assert_eq!(preference(&a), egui::ThemePreference::System);
    assert_eq!(a.settings.theme, ThemeChoice::System);
    frame(&mut a);
}

#[test]
fn theme_flag_overrides_without_being_remembered() {
    let mut a = app_with(StartupOptions {
        theme: Some(egui::Theme::Light),
        ..Default::default()
    });
    assert_eq!(
        preference(&a),
        egui::ThemePreference::Light,
        "--theme applied"
    );
    assert_eq!(
        a.settings.theme,
        ThemeChoice::System,
        "--theme is not written to the remembered options"
    );
    frame(&mut a);
    assert_eq!(a.ctx.theme(), egui::Theme::Light);
    // A choice in the menu replaces the override and is remembered.
    let ctx = a.ctx.clone();
    a.choose_theme(&ctx, ThemeChoice::Dark);
    assert_eq!(preference(&a), egui::ThemePreference::Dark);
    assert_eq!(a.settings.theme, ThemeChoice::Dark);
    // --bright-icons likewise.
    let a = app_with(StartupOptions {
        bright_icons: true,
        ..Default::default()
    });
    assert!(crate::ui_kit::bright_icons(&a.ctx));
    assert!(!a.settings.bright_icons, "not remembered");
}

#[test]
fn bright_icons_switch_every_toolbar() {
    let mut a = app_with(Default::default());
    let ctx = a.ctx.clone();
    a.choose_bright_icons(&ctx, true);
    assert!(crate::ui_kit::bright_icons(&ctx));
    assert!(a.settings.bright_icons, "remembered");
    frame(&mut a);
    a.choose_bright_icons(&ctx, false);
    assert!(!crate::ui_kit::bright_icons(&ctx));
    assert!(!a.settings.bright_icons);
}

/// The Options menu with the Theme submenu and the Bright icons check box renders in both
/// themes (the radio of the current choice is computed from the context).
#[test]
fn options_menu_renders() {
    let mut a = app_with(Default::default());
    for choice in [ThemeChoice::Light, ThemeChoice::Dark] {
        let ctx = a.ctx.clone();
        a.choose_theme(&ctx, choice);
        let out = ctx.run_ui(Default::default(), |ui| a.window_options(ui));
        assert!(!out.shapes.is_empty());
        out.drop_without_applying_deltas();
    }
}
