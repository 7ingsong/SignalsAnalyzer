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

/// One frame with `events`; returns the AccessKit tree update.
fn frame_ev(a: &mut SaApp, events: Vec<egui::Event>) -> egui::accesskit::TreeUpdate {
    let ctx = a.ctx.clone();
    ctx.enable_accesskit();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, SCREEN)),
        events,
        ..Default::default()
    };
    let mut f = eframe::Frame::_new_kittest();
    let mut out = ctx.run_ui(input, |ui| eframe::App::ui(a, ui, &mut f));
    let upd = out
        .platform_output
        .accesskit_update
        .take()
        .expect("accesskit update");
    out.drop_without_applying_deltas();
    upd
}

/// Centre of the widget labelled `label` (any role) in `upd`.
fn find(upd: &egui::accesskit::TreeUpdate, label: &str) -> Option<egui::Pos2> {
    upd.nodes.iter().find_map(|(_, n)| {
        (n.label() == Some(label)).then(|| {
            let b = n.bounds()?;
            Some(egui::pos2(
                ((b.x0 + b.x1) / 2.0) as f32,
                ((b.y0 + b.y1) / 2.0) as f32,
            ))
        })?
    })
}

/// Move to `p` and click there; returns the tree of the settled frame after it.
fn click_at(a: &mut SaApp, p: egui::Pos2) -> egui::accesskit::TreeUpdate {
    let btn = |pressed| egui::Event::PointerButton {
        pos: p,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: Default::default(),
    };
    frame_ev(a, vec![egui::Event::PointerMoved(p)]);
    frame_ev(a, vec![btn(true)]);
    frame_ev(a, vec![btn(false)]);
    frame_ev(a, vec![]);
    frame_ev(a, vec![])
}

/// Click the widget labelled `label` in `upd`, failing with the labels seen.
fn click(
    a: &mut SaApp,
    upd: &egui::accesskit::TreeUpdate,
    label: &str,
) -> egui::accesskit::TreeUpdate {
    let p = find(upd, label).unwrap_or_else(|| {
        let seen: Vec<_> = upd.nodes.iter().filter_map(|(_, n)| n.label()).collect();
        panic!("no widget {label:?}: {seen:?}")
    });
    click_at(a, p)
}

/// Through the UI: Options ▸ Theme ▸ Dark switches the context and is remembered;
/// Options ▸ Theme ▸ Light likewise; Options ▸ Bright icons switches the toolbars.
#[test]
fn options_menu_theme_by_clicks() {
    let mut a = app_with(Default::default());
    frame_ev(&mut a, vec![]);
    let upd = frame_ev(&mut a, vec![]);
    for (label, choice, theme) in [
        ("Dark", ThemeChoice::Dark, egui::Theme::Dark),
        ("Light", ThemeChoice::Light, egui::Theme::Light),
    ] {
        let upd = click(&mut a, &upd, "Options");
        let upd = click(&mut a, &upd, "Theme");
        click(&mut a, &upd, label);
        assert_eq!(a.settings.theme, choice, "{label}: remembered");
        assert_eq!(preference(&a), choice.preference(), "{label}");
        assert_eq!(a.ctx.theme(), theme, "{label}");
        frame_ev(&mut a, vec![]);
        assert_eq!(
            a.ctx.global_style().visuals.dark_mode,
            theme == egui::Theme::Dark
        );
    }
    let upd = frame_ev(&mut a, vec![]);
    let upd = click(&mut a, &upd, "Options");
    click(&mut a, &upd, "Bright icons");
    assert!(crate::ui_kit::bright_icons(&a.ctx));
    assert!(a.settings.bright_icons, "remembered");
}
