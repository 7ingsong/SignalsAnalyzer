//! Help ▸ Show tooltips (U-36, GitHub #37): one switch for every hover tooltip of the program.
//!
//! egui 0.37 has no "tooltips off" flag, but every `on_hover_text` / `on_hover_ui` /
//! `on_disabled_hover_text` (and the tooltip of an elided label) goes through
//! `Tooltip::should_show_tooltip`, which waits `style.interaction.tooltip_delay` seconds of a
//! resting pointer before the first tooltip (and skips the wait within
//! `tooltip_grace_time` of the last one). An infinite delay with no grace time therefore
//! hides them all, in every window, menu and toolbar, through one context-wide style change
//! (`Context::all_styles_mut`, so it survives a theme switch). The window image export
//! (`export.rs`) uses the same trick for a few frames and then re-applies this switch.
//!
//! Known upstream quirk (egui 0.37, not worked around): `should_show_tooltip` computes the
//! remaining wait as `tooltip_delay - min(time since the last scroll, move, click)`. With a
//! press and no pointer move ever before it (no `PointerMoved` event at all, which a real
//! pointer always sends first) those times can all be infinite, `∞ − ∞` is NaN, the
//! `0 < NaN` test fails and the tooltip shows. It cannot happen with a mouse or trackpad.
//!
//! Hover **read-outs** (data values under the pointer, or figures that are shown nowhere
//! else) are not tooltips and stay on: they use [`readout_at_pointer`] (at once, next to the
//! pointer) and [`details_on_hover`] (after egui's usual delay, under the widget), which
//! bypass `should_show_tooltip`. Read-outs painted by the plots themselves (cursor time /
//! frequency, marker values), the guided tour's callouts, context menus, combo boxes and
//! menus are not egui tooltips and are not affected either.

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

/// Whether a read-out of `resp` may show now: the pointer is on the widget, nothing is
/// being dragged, no popup (menu, combo, context menu) is open, and the pointer has rested
/// `delay` seconds (skipped while the read-out is already open, so it does not blink when
/// the pointer moves within the widget).
fn readout_allowed(resp: &egui::Response, delay: f32) -> bool {
    let ctx = &resp.ctx;
    if !resp.hovered() || egui::Popup::is_any_open(ctx) {
        return false;
    }
    if ctx.input(|i| i.pointer.is_decidedly_dragging()) {
        return false;
    }
    if delay > 0.0 && !resp.is_tooltip_open() {
        let still = ctx.input(|i| i.pointer.time_since_last_movement());
        if still < delay {
            ctx.request_repaint_after_secs(delay - still);
            return false;
        }
    }
    true
}

/// A data read-out next to the pointer while `resp` is hovered, shown at once whatever
/// Help ▸ Show tooltips says (U-36): the value under the cursor, as `on_hover_text_at_pointer`
/// would show it with tooltips on, but without its delay.
pub fn readout_at_pointer(resp: &egui::Response, text: impl Into<egui::WidgetText>) {
    if !readout_allowed(resp, 0.0) {
        return;
    }
    let text = text.into();
    egui::Tooltip::for_widget(resp)
        .at_pointer()
        .gap(12.0)
        .show(|ui| {
            // As egui's own tooltips: no auto-size shrinking with dynamic content.
            ui.set_max_width(ui.spacing().tooltip_width);
            ui.add(egui::Label::new(text));
        });
}

/// Figures shown only on hover (a status bar's details), under `resp` after egui's usual
/// tooltip delay, whatever Help ▸ Show tooltips says (U-36).
pub fn details_on_hover(resp: &egui::Response, add_contents: impl FnOnce(&mut egui::Ui)) {
    if !readout_allowed(resp, egui::style::Interaction::default().tooltip_delay) {
        return;
    }
    egui::Tooltip::for_widget(resp).show(add_contents);
}

/// [`details_on_hover`] with a text.
pub fn details_text_on_hover(resp: &egui::Response, text: impl Into<egui::WidgetText>) {
    let text = text.into();
    details_on_hover(resp, |ui| {
        ui.set_max_width(ui.spacing().tooltip_width);
        ui.add(egui::Label::new(text));
    });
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

    /// One frame of a label with a read-out and one with details; which of the two texts
    /// are shown.
    fn readout_frame(ctx: &egui::Context, time: f64, events: Vec<Event>) -> (bool, bool, Rect) {
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 300.0))),
            time: Some(time),
            events,
            ..Default::default()
        };
        let mut rect = Rect::NOTHING;
        let out = ctx.run_ui(input, |ui| {
            let r = ui.add(egui::Label::new("Plot").sense(egui::Sense::hover()));
            readout_at_pointer(&r, "READOUT 1.5 Hz");
            details_text_on_hover(&r, "DETAILS MER 20 dB");
            rect = r.rect;
        });
        let mut texts = Vec::new();
        for s in &out.shapes {
            visit_text(&s.shape, &mut |t| texts.push(t.to_string()));
        }
        out.drop_without_applying_deltas();
        let has = |w: &str| texts.iter().any(|t| t.contains(w));
        (has("READOUT"), has("DETAILS"), rect)
    }

    /// With the option off, a read-out shows at once and details after egui's usual delay;
    /// moving away hides both.
    #[test]
    fn readouts_and_details_ignore_the_switch() {
        let ctx = egui::Context::default();
        set_show_tooltips(&ctx, false);
        let (_, _, rect) = readout_frame(&ctx, 0.0, Vec::new());
        readout_frame(&ctx, 0.05, vec![Event::PointerMoved(rect.center())]);
        let (ro, de, _) = readout_frame(&ctx, 0.08, Vec::new());
        assert!(ro, "the read-out shows at once");
        assert!(!de, "details wait for the pointer to rest");
        let mut t = 0.08;
        let mut details = false;
        while t < 1.0 {
            t += 0.05;
            let (ro, de, _) = readout_frame(&ctx, t, Vec::new());
            assert!(ro);
            details |= de;
        }
        assert!(details, "details after the delay");
        readout_frame(
            &ctx,
            t + 0.05,
            vec![Event::PointerMoved(Pos2::new(390.0, 290.0))],
        );
        let (ro, de, _) = readout_frame(&ctx, t + 0.1, Vec::new());
        assert!(!ro && !de, "off the widget: nothing");
    }
}
