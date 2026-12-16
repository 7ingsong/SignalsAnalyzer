//! Help ▸ Show tooltips (U-36, GitHub #37): one switch for every hover tooltip of the program.
//!
//! egui 0.37 has no "tooltips off" flag, but every `on_hover_text` / `on_hover_ui` /
//! `on_disabled_hover_text` (and the tooltip of an elided label) goes through
//! `Tooltip::should_show_tooltip`, which waits `style.interaction.tooltip_delay` seconds of a
//! resting pointer before the first tooltip (and skips the wait within
//! `tooltip_grace_time` of the last one). An infinite delay with no grace time therefore
//! hides them all, in every window, menu and toolbar, through one context-wide style change
//! (`Context::all_styles_mut`, so it survives a theme switch). The window image export
//! (`export.rs`) uses the same trick for a few frames and restores the delay it found.
//!
//! Not affected: hover read-outs drawn by the plots themselves (cursor time / frequency,
//! marker values), the guided tour's callouts, context menus, combo boxes and menus: none of
//! them is an egui tooltip.

use eframe::egui;

fn show_tooltips_id() -> egui::Id {
    egui::Id::unique("sa_show_tooltips")
}

/// Switch every hover tooltip on or off (U-36). Off: an infinite tooltip delay and no grace
/// time; on: egui's default delay and grace time.
pub fn set_show_tooltips(ctx: &egui::Context, on: bool) {
    ctx.data_mut(|d| d.insert_temp(show_tooltips_id(), on));
    let def = egui::style::Interaction::default();
    ctx.all_styles_mut(|s| {
        if on {
            s.interaction.tooltip_delay = def.tooltip_delay;
            s.interaction.tooltip_grace_time = def.tooltip_grace_time;
        } else {
            s.interaction.tooltip_delay = f32::INFINITY;
            s.interaction.tooltip_grace_time = 0.0;
        }
    });
}

/// Whether Help ▸ Show tooltips is on (off until set: the default since GitHub #37).
pub fn show_tooltips(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp(show_tooltips_id()))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Pos2, Rect, Vec2};

    const TIP: &str = "U-36 tooltip text";

    /// One frame at `time` with a button carrying a tooltip; true when the tooltip is shown.
    fn frame(ctx: &egui::Context, time: f64, events: Vec<Event>) -> (bool, Rect) {
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 300.0))),
            time: Some(time),
            events,
            ..Default::default()
        };
        let mut rect = Rect::NOTHING;
        let out = ctx.run_ui(input, |ui| {
            rect = ui.button("Hover me").on_hover_text(TIP).rect;
        });
        let shown = out.shapes.iter().any(|s| {
            let mut found = false;
            visit_text(&s.shape, &mut |t| found |= t.contains(TIP));
            found
        });
        out.drop_without_applying_deltas();
        (shown, rect)
    }

    fn visit_text(shape: &egui::Shape, f: &mut impl FnMut(&str)) {
        match shape {
            egui::Shape::Text(t) => f(t.galley.text()),
            egui::Shape::Vec(v) => v.iter().for_each(|s| visit_text(s, f)),
            _ => {}
        }
    }

    /// From `t0` (s), hover the button and rest there for 3 s (six times egui's delay); true when its
    /// tooltip appeared in any frame.
    fn hover_long(ctx: &egui::Context, t0: f64) -> bool {
        let (_, rect) = frame(ctx, t0, Vec::new());
        let mut t = t0 + 0.1;
        // Away first, then onto the button: a fresh hover.
        frame(ctx, t, vec![Event::PointerMoved(Pos2::new(390.0, 290.0))]);
        t += 0.1;
        let mut shown = frame(ctx, t, vec![Event::PointerMoved(rect.center())]).0;
        while t < t0 + 3.0 {
            t += 0.05;
            shown |= frame(ctx, t, Vec::new()).0;
        }
        shown
    }

    /// Off (the default): no tooltip however long the pointer rests on the widget.
    #[test]
    fn off_hides_the_tooltip() {
        let ctx = egui::Context::default();
        assert!(!show_tooltips(&ctx), "off by default");
        set_show_tooltips(&ctx, false);
        assert!(!hover_long(&ctx, 0.0), "the tooltip must stay hidden");
    }

    /// On: the tooltip appears after the usual delay, as without the option.
    #[test]
    fn on_shows_the_tooltip_as_before() {
        let plain = egui::Context::default();
        assert!(hover_long(&plain, 0.0), "egui shows the tooltip by default");
        let ctx = egui::Context::default();
        set_show_tooltips(&ctx, false);
        set_show_tooltips(&ctx, true);
        assert!(show_tooltips(&ctx));
        assert!(hover_long(&ctx, 0.0), "the tooltip must show again");
        assert_eq!(
            ctx.global_style().interaction,
            plain.global_style().interaction,
            "on restores egui's own timing"
        );
    }

    /// The switch holds across a theme change (both themes' styles are set).
    #[test]
    fn off_survives_a_theme_switch() {
        let ctx = egui::Context::default();
        set_show_tooltips(&ctx, false);
        ctx.set_theme(egui::Theme::Light);
        assert!(!hover_long(&ctx, 0.0));
        ctx.set_theme(egui::Theme::Dark);
        assert!(!hover_long(&ctx, 10.0));
        set_show_tooltips(&ctx, true);
        assert!(hover_long(&ctx, 20.0), "the test can see a tooltip");
    }
}
