//! U-36 (GitHub #37): Help ▸ Show tooltips in the app.
//!
//! * the app starts with tooltips off (the default) and the item unticked;
//! * a real click on the item ticks it, switches the tooltips on and records it in the
//!   settings; a second click switches them off again;
//! * with the option off, resting the pointer on a widget with a tooltip (the item itself, in
//!   the open Help menu) for seconds shows no tooltip; with it on the tooltip appears.

use super::*;
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, pos2};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);
/// The start of the item's own tooltip.
const TIP: &str = "Hover tooltips on the menus";

struct Run {
    a: SaApp,
    time: f64,
    upd: Option<egui::accesskit::TreeUpdate>,
    texts: Vec<String>,
}

fn walk(s: &egui::Shape, out: &mut Vec<String>) {
    match s {
        egui::Shape::Text(t) => out.push(t.galley.text().to_string()),
        egui::Shape::Vec(v) => v.iter().for_each(|s| walk(s, out)),
        _ => {}
    }
}

impl Run {
    fn new() -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, Default::default()),
            time: 0.0,
            upd: None,
            texts: Vec::new(),
        }
    }

    fn frame_dt(&mut self, dt: f64, events: Vec<Event>) {
        self.time += dt;
        let ctx = self.a.ctx.clone();
        ctx.enable_accesskit();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SCREEN)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let mut out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
        self.upd = out.platform_output.accesskit_update.take();
        self.texts.clear();
        for c in &out.shapes {
            walk(&c.shape, &mut self.texts);
        }
        out.drop_without_applying_deltas();
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.frame_dt(0.03, events);
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn click(&mut self, p: Pos2) {
        self.time += 1.0;
        let ev = |pressed| Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(vec![ev(true)]);
        self.frame(vec![ev(false)]);
        self.frames(2);
    }

    /// The first widget labelled `label`: its centre and toggle state.
    fn find(&self, label: &str) -> Option<(Pos2, Option<bool>)> {
        self.upd.as_ref()?.nodes.iter().find_map(|(_, n)| {
            if n.label() != Some(label) {
                return None;
            }
            let b = n.bounds()?;
            let on = n.toggled().map(|t| t == egui::accesskit::Toggled::True);
            Some((
                pos2(((b.x0 + b.x1) / 2.0) as f32, ((b.y0 + b.y1) / 2.0) as f32),
                on,
            ))
        })
    }

    fn click_label(&mut self, label: &str) {
        let (p, _) = self
            .find(label)
            .unwrap_or_else(|| panic!("no widget {label:?}"));
        self.click(p);
    }

    /// Open the Help menu; the Show tooltips item's centre and tick.
    fn open_help(&mut self) -> (Pos2, Option<bool>) {
        self.frames(1);
        if self.find("Show tooltips").is_none() {
            self.click_label("Help");
        }
        self.find("Show tooltips").expect("Help ▸ Show tooltips")
    }

    /// Rest the pointer on the Show tooltips item for 3 s (after moving onto it); true when
    /// its tooltip appeared in any frame.
    fn hover_item(&mut self) -> bool {
        let (p, _) = self.open_help();
        self.frame(vec![Event::PointerMoved(p + egui::vec2(-20.0, 0.0))]);
        self.frame(vec![Event::PointerMoved(p)]);
        let mut seen = false;
        for _ in 0..60 {
            self.frame_dt(0.05, Vec::new());
            seen |= self.texts.iter().any(|t| t.contains(TIP));
        }
        assert!(self.find("Show tooltips").is_some(), "the menu stayed open");
        seen
    }
}

/// Off by default; a click ticks the item, switches the tooltips on and records it; a
/// second click switches them off.
#[test]
fn u36_item_toggles_and_records_the_option() {
    let mut r = Run::new();
    assert!(!crate::tooltips::show_tooltips(&r.a.ctx), "off at start");
    assert!(!r.a.settings.show_tooltips);
    assert!(
        r.a.ctx
            .global_style()
            .interaction
            .tooltip_delay
            .is_infinite(),
        "off means an infinite tooltip delay"
    );
    let (p, on) = r.open_help();
    assert_eq!(on, Some(false), "the item is unticked");
    r.click(p);
    assert!(crate::tooltips::show_tooltips(&r.a.ctx));
    assert!(r.a.settings.show_tooltips, "recorded in the settings");
    assert_eq!(
        r.a.ctx.global_style().interaction.tooltip_delay,
        egui::style::Interaction::default().tooltip_delay
    );
    let (p, on) = r.open_help();
    assert_eq!(on, Some(true), "the item is ticked");
    r.click(p);
    assert!(!crate::tooltips::show_tooltips(&r.a.ctx));
    assert!(!r.a.settings.show_tooltips);
}

/// Off: resting on a widget with a tooltip shows nothing; on: the tooltip appears.
#[test]
fn u36_hover_shows_the_tooltip_only_when_on() {
    let mut r = Run::new();
    assert!(!r.hover_item(), "no tooltip with the option off");
    let mut r = Run::new();
    let ctx = r.a.ctx.clone();
    r.a.choose_show_tooltips(&ctx, true);
    assert!(r.hover_item(), "the tooltip appears with the option on");
}
