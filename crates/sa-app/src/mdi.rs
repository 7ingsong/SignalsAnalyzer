//! Inner (MDI) windows with a title bar of our own: collapse triangle, title, Maximize /
//! Restore and Close buttons; double-click on the title bar toggles Maximize (G-3). A maximized
//! window fills the content area of the main window, follows its size and is brought to the
//! front; Restore returns the previous rectangle. Window ▸ Tile / Cascade arrange the document
//! windows.
//!
//! The windows shown in a frame are registered ([`Mdi::windows`]: id, title, content area) for
//! the keyboard commands (X-2: Close window, Next / Previous window) and the image export
//! (E-4); the title bar has a popup menu with `Help on this window` (X-1), `Export image...`
//! and `Close`.
//!
//! Positions are applied through `egui::Window::fixed_rect` for one frame (egui then keeps the
//! rectangle — position and `Resize` state — in its own memory), or every frame while
//! maximized. The tests drive a real headless `egui::Context` with pointer events.

use std::collections::{HashMap, HashSet};

use eframe::egui::{self, Id, Rect, RichText, Sense, Stroke, Vec2, pos2, vec2};

/// Frames a placement (restore, tile, cascade) is applied with `fixed_rect`: the second frame
/// overrides a position egui may still take from a press that started on the window.
const PLACE_FRAMES: u8 = 2;

/// Placement state of the inner windows.
#[derive(Debug, Default)]
pub struct Mdi {
    /// Maximized windows and the rectangle to restore.
    maximized: HashMap<Id, Rect>,
    /// Collapsed windows (title bar only) and the size to restore.
    collapsed: HashMap<Id, Vec2>,
    /// Rectangles to apply in the next frame (restore, tile, cascade).
    place: HashMap<Id, (Rect, u8)>,
    /// Sizes to apply in the next frame, keeping the position (expand after collapse).
    resize: HashMap<Id, Vec2>,
    /// Windows to bring to the front in the next frame.
    raise: HashSet<Id>,
    /// Rectangle of every window in the last frame (not maximized / collapsed).
    last: HashMap<Id, Rect>,
    /// New windows open maximized (UI-1, user request; the restore rectangle is the window's
    /// default, cascaded rectangle). Off by default. Fixed-size windows never are.
    pub open_maximized: bool,
    /// Windows shown at least once (a window is "new" until then).
    seen: HashSet<Id>,
    /// Fixed-size windows (SA's PhasePlane): not resizable, not maximizable.
    fixed: HashMap<Id, Vec2>,
    /// Windows shown in this frame and in the last complete frame (in drawing-call order).
    shown: Vec<WinInfo>,
    prev: Vec<WinInfo>,
    /// Windows to close in the next frame (⌘W).
    close_req: HashSet<Id>,
    /// "Export image..." chosen in a title-bar popup menu.
    export_req: Option<Id>,
    /// "Help on this window" chosen in a title-bar popup menu (X-1).
    help_req: Option<Id>,
    /// Title bar of every window in the last frame (tests click on it).
    #[cfg(test)]
    bars: HashMap<Id, Rect>,
}

/// An inner window shown in a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct WinInfo {
    pub id: Id,
    pub title: String,
    /// Content area (below the title bar), points.
    pub content: Rect,
}

impl Mdi {
    /// Give a window a fixed size: it cannot be resized or maximized (tile / cascade only
    /// move it).
    pub fn set_fixed_size(&mut self, id: Id, size: Vec2) {
        self.fixed.insert(id, size);
        self.maximized.remove(&id);
    }

    /// `true` if the window is maximized.
    pub fn is_maximized(&self, id: Id) -> bool {
        self.maximized.contains_key(&id)
    }

    /// `true` if the window is collapsed to its title bar.
    pub fn is_collapsed(&self, id: Id) -> bool {
        self.collapsed.contains_key(&id)
    }

    /// Maximize (remembering the current rectangle, expanding a collapsed window and raising
    /// it) or restore a window.
    pub fn toggle(&mut self, id: Id) {
        if self.fixed.contains_key(&id) {
            // A fixed-size window is never maximized (Restore still works).
            if let Some(r) = self.maximized.remove(&id) {
                self.place.insert(id, (r, PLACE_FRAMES));
            }
            return;
        }
        if let Some(r) = self.maximized.remove(&id) {
            self.place.insert(id, (r, PLACE_FRAMES));
        } else {
            let r = self
                .last
                .get(&id)
                .copied()
                .unwrap_or(Rect::from_min_size(pos2(40.0, 40.0), vec2(800.0, 500.0)));
            let r = match self.collapsed.remove(&id) {
                Some(size) => Rect::from_min_size(r.min, size),
                None => r,
            };
            self.maximized.insert(id, r);
            self.raise.insert(id);
        }
    }

    /// Collapse a window to its title bar, or expand it again (keeping its position).
    pub fn toggle_collapse(&mut self, id: Id) {
        if let Some(size) = self.collapsed.remove(&id) {
            self.resize.insert(id, size);
            return;
        }
        if let Some(r) = self.maximized.remove(&id) {
            // A maximized window is restored first, then collapsed.
            self.last.insert(id, r);
            self.place.insert(
                id,
                (
                    Rect::from_min_size(r.min, vec2(r.width(), 1.0)),
                    PLACE_FRAMES,
                ),
            );
            self.collapsed.insert(id, r.size());
            return;
        }
        let size = self.last.get(&id).map_or(vec2(800.0, 500.0), |r| r.size());
        self.collapsed.insert(id, size);
    }

    /// Forget a closed window.
    pub fn forget(&mut self, id: Id) {
        self.maximized.remove(&id);
        self.collapsed.remove(&id);
        self.place.remove(&id);
        self.resize.remove(&id);
        self.raise.remove(&id);
        self.last.remove(&id);
        self.seen.remove(&id);
        self.fixed.remove(&id);
    }

    /// Start a frame: the windows registered so far become [`Mdi::windows`].
    pub fn begin_frame(&mut self) {
        self.prev = std::mem::take(&mut self.shown);
    }

    /// Windows shown in the last complete frame.
    pub fn windows(&self) -> &[WinInfo] {
        &self.prev
    }

    /// Register a window shown without [`Mdi::show`] (e.g. a result window).
    pub fn note(&mut self, id: Id, title: &str, content: Rect) {
        self.shown.push(WinInfo {
            id,
            title: title.to_string(),
            content,
        });
    }

    /// The topmost visible inner window, if it is a registered one. `None` when an
    /// unregistered window (a dialog, the explorer, the Signal Generator) is on top: the
    /// window commands then do nothing rather than act on a window behind it.
    pub fn top(&self, ctx: &egui::Context) -> Option<Id> {
        let top = ctx.memory(|m| {
            let areas = m.areas();
            m.layer_ids()
                .filter(|l| {
                    l.order == egui::Order::Middle
                        && areas.is_visible(l)
                        && areas.parent_layer(*l).is_none()
                })
                .last()
        })?;
        self.prev.iter().any(|w| w.id == top.id).then_some(top.id)
    }

    /// The window after (`forward`) or before the topmost one, in registration order.
    pub fn cycle(&self, ctx: &egui::Context, forward: bool) -> Option<Id> {
        let n = self.prev.len();
        if n == 0 {
            return None;
        }
        let cur = self
            .top(ctx)
            .and_then(|t| self.prev.iter().position(|w| w.id == t));
        let k = match (cur, forward) {
            (None, _) => 0,
            (Some(i), true) => (i + 1) % n,
            (Some(i), false) => (i + n - 1) % n,
        };
        Some(self.prev[k].id)
    }

    /// Close a window in the next frame ([`Mdi::show`] clears its `open`; other windows call
    /// [`Mdi::take_close`]).
    pub fn request_close(&mut self, id: Id) {
        self.close_req.insert(id);
    }

    /// `true` once if closing `id` was requested.
    pub fn take_close(&mut self, id: Id) -> bool {
        self.close_req.remove(&id)
    }

    /// The window whose title-bar popup asked for "Export image...".
    pub fn take_export(&mut self) -> Option<Id> {
        self.export_req.take()
    }

    /// The window whose title-bar popup asked for "Help on this window" (X-1).
    pub fn take_help(&mut self) -> Option<Id> {
        self.help_req.take()
    }

    /// Ask for the help of window `id` (as its title-bar popup item does).
    #[cfg(test)]
    pub fn request_help(&mut self, id: Id) {
        self.help_req = Some(id);
    }

    /// Placement of a window for a session (E-5), relative to `area.min`: its normal
    /// rectangle and whether it is maximized / collapsed. `None` for a window not shown yet.
    pub fn placement(&self, id: Id, area: Rect) -> Option<sa_session::Placement> {
        let maximized = self.maximized.get(&id).copied();
        let r = maximized.or_else(|| self.last.get(&id).copied())?;
        let size = match self.collapsed.get(&id) {
            Some(s) => *s,
            None => r.size(),
        };
        Some(sa_session::Placement {
            rect: [r.min.x - area.min.x, r.min.y - area.min.y, size.x, size.y],
            maximized: maximized.is_some(),
            collapsed: self.collapsed.contains_key(&id),
        })
    }

    /// Place a window as saved ([`Mdi::placement`]) in the next frames; the rectangle is
    /// moved inside `area` if the main window is smaller now. Counts as shown (the "open
    /// maximized" rule of new windows does not apply).
    pub fn restore_placement(&mut self, id: Id, p: &sa_session::Placement, area: Rect) {
        let [x, y, w, h] = p.rect;
        if ![x, y, w, h].iter().all(|v| v.is_finite()) || w <= 0.0 || h <= 0.0 {
            return;
        }
        let size = vec2(w.min(area.width().max(1.0)), h.min(area.height().max(1.0)));
        let min = pos2(
            (area.min.x + x).clamp(area.min.x, (area.max.x - size.x).max(area.min.x)),
            (area.min.y + y).clamp(area.min.y, (area.max.y - size.y).max(area.min.y)),
        );
        let r = Rect::from_min_size(min, size);
        self.seen.insert(id);
        self.collapsed.remove(&id);
        self.last.insert(id, r);
        if p.maximized && !self.fixed.contains_key(&id) {
            self.maximized.insert(id, r);
            self.place.remove(&id);
        } else {
            self.maximized.remove(&id);
            self.place.insert(id, (r, PLACE_FRAMES));
            if p.collapsed {
                self.collapsed.insert(id, size);
            }
        }
    }

    /// Placement state where new windows open maximized (UI-1).
    pub fn new_maximized() -> Self {
        Mdi {
            open_maximized: true,
            ..Mdi::default()
        }
    }

    /// Forget every window (Windows › CloseAllWindows), keeping the settings.
    pub fn reset(&mut self) {
        *self = Mdi {
            open_maximized: self.open_maximized,
            ..Mdi::default()
        };
    }

    /// Arrange `ids` in a grid over `area` (restores maximized / collapsed ones).
    pub fn tile(&mut self, ids: &[Id], area: Rect) {
        for (id, r) in ids.iter().zip(tile_rects(ids.len(), area)) {
            self.maximized.remove(id);
            self.collapsed.remove(id);
            self.place.insert(*id, (r, PLACE_FRAMES));
        }
    }

    /// Cascade `ids` over `area` (restores maximized / collapsed ones); the last is on top.
    pub fn cascade(&mut self, ids: &[Id], area: Rect) {
        for (id, r) in ids.iter().zip(cascade_rects(ids.len(), area)) {
            self.maximized.remove(id);
            self.collapsed.remove(id);
            self.place.insert(*id, (r, PLACE_FRAMES));
            self.raise.insert(*id);
        }
    }

    /// Show an inner window. `force_max`: the content asks for the whole area (WF full
    /// screen). Returns the egui response and the closure's result (`None` while collapsed);
    /// `open` is cleared by the Close button.
    #[allow(clippy::too_many_arguments)]
    pub fn show<R>(
        &mut self,
        ctx: &egui::Context,
        id: Id,
        title: RichText,
        open: &mut bool,
        default_rect: Rect,
        min_size: [f32; 2],
        area: Rect,
        force_max: bool,
        add: impl FnOnce(&mut egui::Ui) -> R,
    ) -> Option<egui::InnerResponse<Option<R>>> {
        if self.close_req.remove(&id) && *open {
            *open = false;
            self.forget(id);
        }
        if !*open {
            return None;
        }
        if self.seen.insert(id)
            && self.open_maximized
            && !force_max
            && !self.fixed.contains_key(&id)
        {
            self.maximized.entry(id).or_insert(default_rect);
            self.raise.insert(id);
        }
        if self.raise.remove(&id) {
            ctx.move_to_top(egui::LayerId::new(egui::Order::Middle, id));
        }
        let fixed = self.fixed.get(&id).copied();
        let maximized = fixed.is_none() && (self.is_maximized(id) || force_max);
        let collapsed = !maximized && self.is_collapsed(id);
        let mut w = egui::Window::new(title.text().to_string())
            .id(id)
            .title_bar(false)
            .default_rect(default_rect)
            .min_size(min_size)
            .resizable(!maximized && !collapsed && fixed.is_none());
        if let Some(size) = fixed
            && !collapsed
        {
            w = w.fixed_size(size);
        }
        if maximized {
            w = w.fixed_rect(area.shrink(1.0));
        } else if let Some((r, n)) = self.place.get_mut(&id) {
            w = match fixed {
                Some(_) => w.current_pos(r.min),
                None => w.fixed_rect(*r),
            };
            *n -= 1;
            if *n == 0 {
                self.place.remove(&id);
            }
        } else if collapsed {
            // Title bar only: as wide as before, as high as the content.
            let width = self.last.get(&id).map_or(min_size[0], |r| r.width());
            w = w.fixed_size(vec2(width, 1.0));
        } else if let Some(size) = self.resize.remove(&id) {
            w = w.fixed_size(size);
        }
        let mut toggle = false;
        let mut collapse = false;
        let mut close = false;
        let mut export = false;
        let mut help = false;
        let mut content = Rect::NOTHING;
        let mut bar_rect = Rect::NOTHING;
        let resp = w.show(ctx, |ui| {
            // The double-click target is registered first, so the title-bar buttons (added
            // later, on top of it) win egui's hit test.
            let row_h = ui.spacing().interact_size.y;
            let bar = Rect::from_min_size(ui.cursor().min, vec2(ui.available_width(), row_h));
            bar_rect = bar;
            let hdr = ui.interact(bar, id.with("mdi_title"), Sense::click());
            if hdr.double_clicked() && !force_max && fixed.is_none() {
                toggle = true;
            }
            hdr.context_menu(|ui| {
                if ui
                    .button("Help on this window")
                    .on_hover_text("The User Guide at the section about this window (F1)")
                    .clicked()
                {
                    help = true;
                    ui.close();
                }
                if ui
                    .button("Export image...")
                    .on_hover_text("Save the content of this window as PNG or PDF")
                    .clicked()
                {
                    export = true;
                    ui.close();
                }
                if ui.button("Close").clicked() {
                    close = true;
                    ui.close();
                }
            });
            ui.horizontal(|ui| {
                ui.set_min_height(row_h);
                if !force_max {
                    let (icon, tip) = if collapsed {
                        (Icon::Collapsed, "Expand")
                    } else {
                        (Icon::Expanded, "Collapse to the title bar")
                    };
                    if icon_button(ui, icon, id.with("mdi_collapse"))
                        .on_hover_text(tip)
                        .clicked()
                    {
                        collapse = true;
                    }
                }
                ui.add(
                    egui::Label::new(title.clone().strong())
                        .truncate()
                        .selectable(false),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if icon_button(ui, Icon::Close, id.with("mdi_close"))
                        .on_hover_text("Close")
                        .clicked()
                    {
                        close = true;
                    }
                    let (icon, tip) = if maximized {
                        (Icon::Restore, "Restore (or double-click the title bar)")
                    } else {
                        (Icon::Maximize, "Maximize (or double-click the title bar)")
                    };
                    if !force_max
                        && fixed.is_none()
                        && icon_button(ui, icon, id.with("mdi_max"))
                            .on_hover_text(tip)
                            .clicked()
                    {
                        toggle = true;
                    }
                });
            });
            if collapsed {
                content = bar;
                return None;
            }
            ui.separator();
            let top = ui.cursor().min.y;
            if maximized {
                // Fill the whole area even when the content is small (otherwise the window
                // shrinks to the content height).
                ui.set_min_size(ui.available_size());
            }
            let r = add(ui);
            let all = ui.max_rect().union(ui.min_rect());
            content = Rect::from_min_max(pos2(all.left(), top), all.max);
            Some(r)
        });
        #[cfg(test)]
        self.bars.insert(id, bar_rect);
        let _ = bar_rect;
        let resp = resp.map(|r| egui::InnerResponse {
            inner: r.inner.flatten(),
            response: r.response,
        });
        if let Some(r) = &resp
            && !maximized
            && !collapsed
        {
            self.last.insert(id, r.response.rect);
        }
        if resp.is_some() {
            self.note(id, title.text(), content);
        }
        if export {
            self.export_req = Some(id);
        }
        if help {
            self.help_req = Some(id);
        }
        if toggle {
            self.toggle(id);
        }
        if collapse {
            self.toggle_collapse(id);
        }
        if close {
            *open = false;
            self.forget(id);
        }
        resp
    }
}

/// Grid of `n` rectangles over `area`: `cols = ceil(sqrt(n))`, 4 points of gap.
pub fn tile_rects(n: usize, area: Rect) -> Vec<Rect> {
    if n == 0 {
        return Vec::new();
    }
    let cols = (n as f64).sqrt().ceil() as usize;
    let rows = n.div_ceil(cols);
    let w = area.width() / cols as f32;
    let h = area.height() / rows as f32;
    (0..n)
        .map(|k| {
            let (c, r) = (k % cols, k / cols);
            Rect::from_min_size(area.min + vec2(c as f32 * w, r as f32 * h), vec2(w, h)).shrink(2.0)
        })
        .collect()
}

/// `n` rectangles of 75 % of `area`, offset by up to 28 points each (wrapping after 8), all
/// inside `area`.
pub fn cascade_rects(n: usize, area: Rect) -> Vec<Rect> {
    let size = area.size() * 0.75;
    let room = (area.size() - size).min_elem() - 12.0;
    let step = (room / 7.0).clamp(0.0, 28.0);
    (0..n)
        .map(|k| {
            let off = step * (k % 8) as f32;
            Rect::from_min_size(area.min + vec2(6.0 + off, 6.0 + off), size)
        })
        .collect()
}

#[derive(Debug, Clone, Copy)]
enum Icon {
    Maximize,
    Restore,
    Close,
    Expanded,
    Collapsed,
}

/// Size of a title-bar button.
const ICON_SIZE: Vec2 = vec2(18.0, 16.0);

/// A small title-bar button with a painted icon (no font glyph needed).
fn icon_button(ui: &mut egui::Ui, icon: Icon, id: Id) -> egui::Response {
    let (rect, _) = ui.allocate_exact_size(ICON_SIZE, Sense::hover());
    let resp = ui.interact(rect, id, Sense::click());
    let vis = ui.style().interact(&resp);
    if resp.hovered() {
        ui.painter().rect_filled(rect, 2.0, vis.bg_fill);
    }
    let c = rect.center();
    let stroke = Stroke::new(1.2, vis.fg_stroke.color);
    let p = ui.painter();
    match icon {
        Icon::Maximize => {
            p.rect_stroke(
                Rect::from_center_size(c, vec2(9.0, 8.0)),
                0.0,
                stroke,
                egui::StrokeKind::Middle,
            );
        }
        Icon::Restore => {
            p.rect_stroke(
                Rect::from_center_size(c + vec2(1.5, -1.5), vec2(7.0, 6.0)),
                0.0,
                stroke,
                egui::StrokeKind::Middle,
            );
            let front = Rect::from_center_size(c + vec2(-1.5, 1.5), vec2(7.0, 6.0));
            p.rect_filled(front, 0.0, ui.visuals().window_fill);
            p.rect_stroke(front, 0.0, stroke, egui::StrokeKind::Middle);
        }
        Icon::Close => {
            let d = 4.0;
            p.line_segment([c + vec2(-d, -d), c + vec2(d, d)], stroke);
            p.line_segment([c + vec2(-d, d), c + vec2(d, -d)], stroke);
        }
        Icon::Expanded | Icon::Collapsed => {
            let pts = if matches!(icon, Icon::Expanded) {
                vec![
                    c + vec2(-4.0, -2.0),
                    c + vec2(4.0, -2.0),
                    c + vec2(0.0, 3.0),
                ]
            } else {
                vec![
                    c + vec2(-2.0, -4.0),
                    c + vec2(-2.0, 4.0),
                    c + vec2(3.0, 0.0),
                ]
            };
            p.add(egui::Shape::convex_polygon(
                pts,
                vis.fg_stroke.color,
                Stroke::NONE,
            ));
        }
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{Event, Modifiers, PointerButton, RawInput};

    fn area() -> Rect {
        Rect::from_min_size(pos2(0.0, 20.0), vec2(1200.0, 800.0))
    }

    #[test]
    fn maximize_and_restore_the_previous_rect() {
        let mut m = Mdi::default();
        let id = Id::unique("w");
        let r = Rect::from_min_size(pos2(50.0, 60.0), vec2(300.0, 200.0));
        m.last.insert(id, r);
        m.toggle(id);
        assert!(m.is_maximized(id));
        assert!(m.raise.contains(&id));
        m.toggle(id);
        assert!(!m.is_maximized(id));
        assert_eq!(m.place.get(&id).map(|p| p.0), Some(r));
        m.toggle_collapse(id);
        assert!(m.is_collapsed(id));
        m.toggle_collapse(id);
        assert_eq!(m.resize.get(&id), Some(&r.size()));
        m.forget(id);
        assert!(m.place.is_empty() && m.last.is_empty() && m.resize.is_empty());
    }

    /// ⌘W / Export image act on the topmost visible window only if it is registered: an
    /// unregistered window on top (a dialog) makes them do nothing; a closed request clears
    /// `open` of the registered window.
    #[test]
    fn top_window_ignores_hidden_and_respects_unregistered() {
        let ctx = egui::Context::default();
        let mut m = Mdi::default();
        let (a, b) = (Id::unique("top-a"), Id::unique("top-b"));
        let dialog = Id::unique("top-dialog");
        let (mut open_a, mut open_b) = (true, true);
        let frame = |m: &mut Mdi, open_a: &mut bool, open_b: &mut bool, dlg: bool| {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(1000.0, 700.0))),
                ..Default::default()
            };
            let out = ctx.run_ui(input, |ui| {
                m.begin_frame();
                let area = Rect::from_min_size(pos2(0.0, 20.0), vec2(1000.0, 660.0));
                for (id, open, x) in [(a, &mut *open_a, 50.0), (b, &mut *open_b, 300.0)] {
                    m.show(
                        ui.ctx(),
                        id,
                        RichText::new("w"),
                        open,
                        Rect::from_min_size(pos2(x, 60.0), vec2(300.0, 200.0)),
                        [100.0, 80.0],
                        area,
                        false,
                        |ui| {
                            ui.label("x");
                        },
                    );
                }
                if dlg {
                    egui::Window::new("Dialog").id(dialog).show(ui.ctx(), |ui| {
                        ui.label("dialog");
                    });
                }
            });
            out.drop_without_applying_deltas();
        };
        for _ in 0..3 {
            frame(&mut m, &mut open_a, &mut open_b, false);
        }
        assert_eq!(m.top(&ctx), Some(b), "the last window shown is on top");
        ctx.move_to_top(egui::LayerId::new(egui::Order::Middle, a));
        frame(&mut m, &mut open_a, &mut open_b, false);
        assert_eq!(m.top(&ctx), Some(a));
        // An unregistered dialog on top: no target.
        for _ in 0..2 {
            frame(&mut m, &mut open_a, &mut open_b, true);
        }
        assert_eq!(m.top(&ctx), None);
        // The dialog closed (no longer shown): `a` is the target again.
        for _ in 0..3 {
            frame(&mut m, &mut open_a, &mut open_b, false);
        }
        assert_eq!(m.top(&ctx), Some(a));
        m.request_close(a);
        frame(&mut m, &mut open_a, &mut open_b, false);
        assert!(!open_a && open_b);
        frame(&mut m, &mut open_a, &mut open_b, false);
        assert_eq!(m.top(&ctx), Some(b));
    }

    #[test]
    fn tile_and_cascade_geometry() {
        assert!(tile_rects(0, area()).is_empty());
        let r = tile_rects(1, area());
        assert_eq!(r.len(), 1);
        assert!(area().contains_rect(r[0]) && r[0].width() > 1190.0);
        let r = tile_rects(3, area());
        // 2 × 2 grid, inside the area, no overlaps.
        assert_eq!(r.len(), 3);
        for (i, a) in r.iter().enumerate() {
            assert!(area().contains_rect(*a));
            for b in &r[i + 1..] {
                assert!(!a.intersects(*b), "{a:?} {b:?}");
            }
        }
        let c = cascade_rects(10, area());
        let d = c[1].min - c[0].min;
        assert!(d.x == d.y && d.x > 20.0 && d.x <= 28.0, "{d:?}");
        assert_eq!(c[8].min, c[0].min);
        assert!(c.iter().all(|r| area().contains_rect(*r)));
        // Tiling restores maximized windows.
        let mut m = Mdi::default();
        let ids = [Id::unique(1), Id::unique(2)];
        m.toggle(ids[0]);
        m.tile(&ids, area());
        assert!(!m.is_maximized(ids[0]));
        assert_eq!(m.place.len(), 2);
    }

    /// A headless egui context with one MDI window whose content fills the available space
    /// (like the sonogram) or is a single label (`small`), driven by synthetic pointer events.
    struct Harness {
        ctx: egui::Context,
        mdi: Mdi,
        open: bool,
        time: f64,
        id: Id,
        rect: Option<Rect>,
        small: bool,
    }

    const SCREEN: Rect = Rect {
        min: pos2(0.0, 0.0),
        max: pos2(1280.0, 800.0),
    };
    const AREA: Rect = Rect {
        min: pos2(0.0, 30.0),
        max: pos2(1280.0, 780.0),
    };
    const DEFAULT: Rect = Rect {
        min: pos2(100.0, 100.0),
        max: pos2(700.0, 500.0),
    };

    impl Harness {
        fn new() -> Self {
            Self::new_with(|_| {})
        }

        fn new_with(setup: impl FnOnce(&mut Mdi)) -> Self {
            let mut mdi = Mdi::default();
            setup(&mut mdi);
            let mut h = Harness {
                ctx: egui::Context::default(),
                mdi,
                open: true,
                time: 0.0,
                id: Id::unique("mdi-test"),
                rect: None,
                small: false,
            };
            for _ in 0..5 {
                h.frame(Vec::new());
            }
            h
        }

        fn frame(&mut self, events: Vec<Event>) {
            self.time += 0.02;
            let input = RawInput {
                screen_rect: Some(SCREEN),
                time: Some(self.time),
                events,
                ..Default::default()
            };
            let (mdi, open, id, small) = (&mut self.mdi, &mut self.open, self.id, self.small);
            let mut rect = None;
            let ctx = self.ctx.clone();
            let out = ctx.run_ui(input, |ui| {
                let r = mdi.show(
                    ui.ctx(),
                    id,
                    RichText::new("Test window"),
                    open,
                    DEFAULT,
                    [200.0, 150.0],
                    AREA,
                    false,
                    |ui| {
                        if small {
                            ui.label("small");
                        } else {
                            let s = ui.available_size();
                            ui.allocate_exact_size(s, Sense::hover());
                        }
                    },
                );
                rect = r.map(|r| r.response.rect);
            });
            out.drop_without_applying_deltas();
            self.rect = rect;
        }

        fn press(&mut self, pos: egui::Pos2, pressed: bool) {
            self.frame(vec![Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }

        fn click(&mut self, pos: egui::Pos2) {
            self.frame(vec![Event::PointerMoved(pos)]);
            self.press(pos, true);
            self.press(pos, false);
        }

        fn settle(&mut self) {
            for _ in 0..3 {
                self.frame(vec![Event::PointerMoved(pos2(5.0, 795.0))]);
            }
        }

        fn bar(&self) -> Rect {
            self.mdi.bars[&self.id]
        }

        fn close_btn(&self) -> egui::Pos2 {
            let b = self.bar();
            pos2(b.right() - ICON_SIZE.x / 2.0, b.center().y)
        }

        fn max_btn(&self) -> egui::Pos2 {
            let b = self.bar();
            let gap = self.ctx.global_style().spacing.item_spacing.x;
            pos2(b.right() - ICON_SIZE.x * 1.5 - gap, b.center().y)
        }

        fn collapse_btn(&self) -> egui::Pos2 {
            let b = self.bar();
            pos2(b.left() + ICON_SIZE.x / 2.0, b.center().y)
        }

        fn title(&self) -> egui::Pos2 {
            pos2(self.bar().center().x, self.bar().center().y)
        }
    }

    fn close(a: Rect, b: Rect) -> bool {
        (a.min - b.min).length() < 2.0 && (a.size() - b.size()).length() < 2.0
    }

    #[test]
    fn title_bar_buttons_click() {
        let mut h = Harness::new();
        let r0 = h.rect.unwrap();
        assert!(close(r0, DEFAULT), "{r0:?}");
        // Maximize button → fills the area.
        let p = h.max_btn();
        h.click(p);
        h.settle();
        assert!(h.mdi.is_maximized(h.id));
        let r = h.rect.unwrap();
        assert!(close(r, AREA.shrink(1.0)), "{r:?}");
        // Restore button → the previous rectangle, size included, and it stays.
        let p = h.max_btn();
        h.click(p);
        h.settle();
        assert!(!h.mdi.is_maximized(h.id));
        assert!(close(h.rect.unwrap(), r0), "{:?} vs {r0:?}", h.rect);
        h.settle();
        assert!(close(h.rect.unwrap(), r0), "{:?} vs {r0:?}", h.rect);
        // Double-click on the title bar toggles too.
        let p = h.title();
        h.time += 1.0; // not a triple click with the previous ones
        h.click(p);
        h.click(p);
        h.settle();
        assert!(h.mdi.is_maximized(h.id));
        let p = h.title();
        h.time += 1.0; // not a triple click with the previous ones
        h.click(p);
        h.click(p);
        h.settle();
        assert!(close(h.rect.unwrap(), r0), "{:?}", h.rect);
        // Collapse → title bar only; expand → the previous size.
        let p = h.collapse_btn();
        h.click(p);
        h.settle();
        assert!(h.mdi.is_collapsed(h.id));
        let rc = h.rect.unwrap();
        assert!(
            rc.height() < 60.0 && (rc.min - r0.min).length() < 2.0,
            "{rc:?}"
        );
        let p = h.collapse_btn();
        h.click(p);
        h.settle();
        assert!(close(h.rect.unwrap(), r0), "{:?}", h.rect);
        // Close.
        let p = h.close_btn();
        h.click(p);
        h.settle();
        assert!(!h.open);
        assert!(h.rect.is_none());
    }

    /// UI-1: with `open_maximized` a new window opens maximized; Restore returns its default
    /// rectangle; a reset forgets it, so it opens maximized again.
    /// E-5: a saved placement (relative to the area) comes back on a new window — normal
    /// rectangle, or maximized with its restore rectangle — even where new windows open
    /// maximized; a rectangle outside a smaller area is moved inside.
    #[test]
    fn placement_round_trip() {
        let id = Id::unique("mdi-test");
        let saved = sa_session::Placement {
            rect: [140.0, 90.0, 500.0, 300.0],
            maximized: false,
            collapsed: false,
        };
        let mut h = Harness::new_with(|m| {
            m.open_maximized = true;
            m.restore_placement(id, &saved, AREA);
        });
        h.settle();
        let r = h.rect.unwrap();
        let want = Rect::from_min_size(AREA.min + vec2(140.0, 90.0), vec2(500.0, 300.0));
        assert!(close(r, want), "{r:?}");
        let p = h.mdi.placement(id, AREA).unwrap();
        assert!(!p.maximized);
        assert!(
            (p.rect[0] - 140.0).abs() < 2.0 && (p.rect[2] - 500.0).abs() < 2.0,
            "{p:?}"
        );
        // Maximized: fills the area, Restore returns the saved rectangle.
        let max = sa_session::Placement {
            maximized: true,
            ..saved
        };
        let mut h = Harness::new_with(|m| m.restore_placement(id, &max, AREA));
        assert!(h.mdi.is_maximized(id));
        assert!(h.mdi.placement(id, AREA).unwrap().maximized);
        h.mdi.toggle(id);
        h.settle();
        assert!(close(h.rect.unwrap(), want), "{:?}", h.rect);
        // Off-screen rectangle → clamped into the area; broken values ignored.
        let mut m = Mdi::default();
        let far = sa_session::Placement {
            rect: [5000.0, 5000.0, 300.0, 200.0],
            ..saved
        };
        m.restore_placement(id, &far, AREA);
        let r = m.place[&id].0;
        assert!(AREA.contains_rect(r), "{r:?}");
        let mut m = Mdi::default();
        let bad = sa_session::Placement {
            rect: [f32::NAN, 0.0, 10.0, 10.0],
            ..saved
        };
        m.restore_placement(id, &bad, AREA);
        assert!(m.place.is_empty());
    }

    #[test]
    fn new_windows_open_maximized() {
        let mut h = Harness::new_with(|m| m.open_maximized = true);
        assert!(h.mdi.is_maximized(h.id));
        let r = h.rect.unwrap();
        assert!(close(r, AREA.shrink(1.0)), "{r:?}");
        h.mdi.toggle(h.id);
        h.settle();
        assert!(close(h.rect.unwrap(), DEFAULT), "{:?}", h.rect);
        // Stays restored (not "new" any more).
        h.settle();
        assert!(!h.mdi.is_maximized(h.id));
        h.mdi.reset();
        assert!(h.mdi.open_maximized);
        h.settle();
        assert!(h.mdi.is_maximized(h.id));
    }

    /// Merge of UI-1 and UI-2: a fixed-size window (PhasePlane) is never maximized, not even
    /// when new windows open maximized; Maximize / double-click do nothing on it.
    #[test]
    fn fixed_size_windows_never_open_maximized() {
        let id = Id::unique("mdi-test");
        let mut h = Harness::new_with(|m| {
            m.open_maximized = true;
            m.set_fixed_size(id, vec2(400.0, 300.0));
        });
        assert!(!h.mdi.is_maximized(h.id));
        let r = h.rect.unwrap();
        assert!(r.width() < 500.0 && r.height() < 400.0, "{r:?}");
        h.mdi.toggle(h.id);
        h.settle();
        assert!(!h.mdi.is_maximized(h.id));
        let p = h.title();
        h.time += 1.0;
        h.click(p);
        h.click(p);
        h.settle();
        assert!(!h.mdi.is_maximized(h.id));
        assert!(close(h.rect.unwrap(), r), "{:?} vs {r:?}", h.rect);
        // Other windows still open maximized.
        let mut h = Harness::new_with(|m| m.open_maximized = true);
        assert!(h.mdi.is_maximized(h.id));
        h.settle();
    }

    #[test]
    fn maximized_small_content_fills_the_area() {
        let mut h = Harness::new();
        h.small = true;
        h.settle();
        h.mdi.toggle(h.id);
        h.settle();
        let r = h.rect.unwrap();
        assert!(close(r, AREA.shrink(1.0)), "{r:?}");
    }

    #[test]
    fn tile_cascade_resize_and_title_drag_moves() {
        let mut h = Harness::new();
        let r0 = h.rect.unwrap();
        // Tile one window: it takes the whole area (size actually changes).
        h.mdi.tile(&[h.id], AREA);
        h.settle();
        let t = tile_rects(1, AREA)[0];
        assert!(close(h.rect.unwrap(), t), "{:?} vs {t:?}", h.rect);
        // Cascade: 75 % of the area.
        h.mdi.cascade(&[h.id], AREA);
        h.settle();
        let c = cascade_rects(1, AREA)[0];
        assert!(close(h.rect.unwrap(), c), "{:?} vs {c:?}", h.rect);
        assert!(h.rect.unwrap().width() < r0.width().max(t.width()));
        // Dragging the title bar moves the window (the double-click target takes clicks only).
        let p = h.title();
        let before = h.rect.unwrap();
        h.frame(vec![Event::PointerMoved(p)]);
        h.press(p, true);
        for k in 1..=10 {
            h.frame(vec![Event::PointerMoved(
                p + vec2(4.0 * k as f32, 3.0 * k as f32),
            )]);
        }
        h.press(p + vec2(40.0, 30.0), false);
        h.settle();
        let after = h.rect.unwrap();
        assert!(
            (after.min - before.min - vec2(40.0, 30.0)).length() < 3.0,
            "{before:?} → {after:?}"
        );
        assert!(h.open && !h.mdi.is_maximized(h.id));
    }
}
