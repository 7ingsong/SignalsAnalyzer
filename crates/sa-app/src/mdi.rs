//! Inner (MDI) windows with a title bar of our own: collapse triangle, title, Pop out,
//! Maximize / Restore and Close buttons; double-click on the title bar toggles Maximize (G-3).
//! A maximized window fills the content area of the main window, follows its size and is
//! brought to the front; Restore returns the previous rectangle.
//!
//! SA's cascading window system (G-10, GitHub issue #5): Windows ▸ Cascade / Tile / Tile
//! horizontally / Tile vertically / Arrange icons / Minimize all / Restore all arrange the
//! docked windows ([`cascade_rects`], [`tile_rects`], [`tile_strips`], [`icon_rects`]); the
//! Windows menu lists the open windows. "Minimize" is the collapse to the title bar; minimized
//! windows are lined up along the bottom of the area like SA's MDI icons and go back to where
//! they were when restored.
//!
//! Floating windows (G-10): the Pop out button of the title bar moves a window into its own OS
//! window (an egui immediate viewport on the same wgpu device, so the sonogram's GPU paint
//! callbacks work there too). Its title bar has **Dock**, which puts it back into the MDI area
//! at its previous rectangle, and Close; closing the OS window closes the window like the
//! Close button (document windows can be reopened with Undo / History). Where the platform has
//! no native viewports ([`Mdi::multi_viewport`] off: `egui::Context::embed_viewports`, and
//! screenshot mode) floating windows are shown docked; their floating state is kept.
//!
//! Colours per source file (G-10): [`Mdi::set_tint`] colours a window's frame ([`FRAME_W`]
//! points wide, U-6) and title bar;
//! the application gives every window of a document chain the colour of its root document
//! ([`FileColors`], [`FILE_PALETTE`]).
//!
//! The windows shown in a frame are registered ([`Mdi::windows`]: id, title, content area) for
//! the keyboard commands (X-2: Close window, Next / Previous window) and the image export
//! (E-4); the title bar has a popup menu with `Help on this window` (X-1), `Export image...`,
//! `Pop out` / `Dock` and `Close`.
//!
//! Positions are applied through `egui::Window::fixed_rect` for one frame (egui then keeps the
//! rectangle — position and `Resize` state — in its own memory), or every frame while
//! maximized. The tests drive a real headless `egui::Context` with pointer events.

use std::collections::{HashMap, HashSet};

use eframe::egui::{
    self, Color32, Id, Pos2, Rect, RichText, Sense, Stroke, Vec2, ViewportId, pos2, vec2,
};

/// Frames a placement (restore, tile, cascade) is applied with `fixed_rect`: the second frame
/// overrides a position egui may still take from a press that started on the window.
const PLACE_FRAMES: u8 = 2;

/// Width of a minimized window lined up by Arrange icons, points.
pub const ICON_W: f32 = 220.0;
/// Height reserved per row of minimized windows: the real height of a minimized window (a
/// 32-point title bar and the [`FRAME_W`] frame above and below), points.
pub const ICON_H: f32 = 32.0 + 2.0 * FRAME_W;
/// Gap between arranged windows, points.
const GAP: f32 = 4.0;
/// Width of an inner window's frame, points (U-6; coloured per file, G-10).
pub const FRAME_W: f32 = 4.0;

/// Colour-blind-friendly palette of the source files (Okabe & Ito 2008: orange, sky blue,
/// bluish green, yellow, blue, vermillion, reddish purple), G-10.
pub const FILE_PALETTE: [Color32; 7] = [
    Color32::from_rgb(230, 159, 0),
    Color32::from_rgb(86, 180, 233),
    Color32::from_rgb(0, 158, 115),
    Color32::from_rgb(240, 228, 66),
    Color32::from_rgb(0, 114, 178),
    Color32::from_rgb(213, 94, 0),
    Color32::from_rgb(204, 121, 167),
];

/// Colour of palette entry `index` (wraps around).
pub fn file_color(index: u8) -> Color32 {
    FILE_PALETTE[usize::from(index) % FILE_PALETTE.len()]
}

/// Palette entries of the root documents (the opened files), G-10. An entry, once given, is
/// kept for the lifetime of the session (closing and reopening a window, Undo, a saved
/// session); a new file gets the entry used least by the other open files (the lowest on a
/// tie), so up to [`FILE_PALETTE`]`.len()` open files have distinct colours.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FileColors {
    assigned: HashMap<u64, u8>,
}

impl FileColors {
    /// Entry of root document `root`, if it has one.
    pub fn get(&self, root: u64) -> Option<u8> {
        self.assigned.get(&root).copied()
    }

    /// Give `root` an entry (saved sessions); out-of-range entries wrap.
    pub fn set(&mut self, root: u64, index: u8) {
        self.assigned.insert(root, index % FILE_PALETTE.len() as u8);
    }

    /// Entry of `root`; a new root gets the entry least used by `others` (the other open
    /// roots).
    pub fn assign(&mut self, root: u64, others: impl IntoIterator<Item = u64>) -> u8 {
        if let Some(c) = self.get(root) {
            return c;
        }
        let mut uses = [0usize; FILE_PALETTE.len()];
        for o in others {
            if o != root
                && let Some(c) = self.get(o)
            {
                uses[usize::from(c)] += 1;
            }
        }
        let min = uses.iter().copied().min().unwrap_or(0);
        let c = uses.iter().position(|u| *u == min).unwrap_or(0) as u8;
        self.assigned.insert(root, c);
        c
    }

    /// Forget every entry (Windows ▸ CloseAllWindows).
    pub fn clear(&mut self) {
        self.assigned.clear();
    }
}

/// A window in its own OS window.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Floating {
    /// Where the OS window opens: outer position (screen points; `None`: where the OS puts it).
    pos: Option<Pos2>,
    /// Inner size it opens with.
    size: Vec2,
    /// The OS window's last outer position and inner size, as the platform reports them.
    now: Option<Rect>,
    /// `pos` comes from a saved session (checked against the monitors before it is used).
    restored: bool,
}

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
    /// Z-order requests, applied by [`Mdi::apply_z_order`] (see [`ZOrder`]).
    z: ZOrder,
    /// Rectangle of every window in the last frame (not maximized / collapsed).
    last: HashMap<Id, Rect>,
    /// New windows open maximized (UI-1, user request; the restore rectangle is the window's
    /// default, cascaded rectangle). Options ▸ New windows; fixed-size windows never are.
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
    /// Colour of the frame and title bar (G-10).
    tint: HashMap<Id, Color32>,
    /// Windows popped out into their own OS window (G-10).
    floating: HashMap<Id, Floating>,
    /// Native OS windows are available (set by the application every frame): Pop out is
    /// offered and floating windows are shown floating.
    pub multi_viewport: bool,
    /// The floating window whose OS window has the keyboard focus.
    focused_float: Option<Id>,
    /// The floating window focused last; kept when the main window takes the focus (to open
    /// the Windows menu), cleared by a click into a docked window (Pop out / Dock window).
    last_float: Option<Id>,
    /// The main window has a modal dialog or a tour owns the keyboard (set by the application
    /// every frame): floating windows ignore shortcuts and their content is disabled.
    pub float_blocked: bool,
    /// The MDI area of the last frame (docking keeps a window inside it).
    area: Option<Rect>,
    /// Minimum size of every window shown (tiling keeps cells at least this large).
    min_sizes: HashMap<Id, Vec2>,
    /// Runs on the input of every floating window (its keyboard input is its own): the
    /// application's shortcut dispatch (X-2).
    pub float_input: Option<fn(&egui::Context)>,
    /// Title-bar width of minimized windows lined up by Arrange icons.
    bar_width: HashMap<Id, f32>,
    /// Where minimized windows lined up by Arrange icons go back to when restored.
    icon_from: HashMap<Id, Rect>,
    /// Title bar of every window in the last frame (tests click on it).
    #[cfg(test)]
    bars: HashMap<Id, Rect>,
}

/// An inner window shown in a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct WinInfo {
    pub id: Id,
    pub title: String,
    /// Content area (below the title bar), points; of the main window unless `floating`.
    pub content: Rect,
    /// Shown by [`Mdi::show`] (the arrangement commands move it), not only registered.
    pub managed: bool,
    /// In its own OS window.
    pub floating: bool,
}

/// What the title bar of a window asked for in a frame.
#[derive(Debug, Default)]
struct BarClicks {
    toggle: bool,
    collapse: bool,
    close: bool,
    export: bool,
    help: bool,
    pop_out: bool,
    dock: bool,
}

/// The OS window (viewport) of floating window `id`.
pub fn float_viewport(id: Id) -> ViewportId {
    ViewportId::from_hash_of(("mdi_float", id))
}

impl Mdi {
    /// Give a window a fixed size: it cannot be resized or maximized (tile / cascade only
    /// move it).
    pub fn set_fixed_size(&mut self, id: Id, size: Vec2) {
        self.fixed.insert(id, size);
        self.maximized.remove(&id);
    }

    /// Colour the frame and title bar of a window (G-10); `None`: the theme's.
    pub fn set_tint(&mut self, id: Id, color: Option<Color32>) {
        match color {
            Some(c) => self.tint.insert(id, c),
            None => self.tint.remove(&id),
        };
    }

    /// The colour of a window's frame, if it has one.
    pub fn tint(&self, id: Id) -> Option<Color32> {
        self.tint.get(&id).copied()
    }

    /// `true` if the window is maximized.
    pub fn is_maximized(&self, id: Id) -> bool {
        self.maximized.contains_key(&id)
    }

    /// `true` if the window is collapsed to its title bar.
    pub fn is_collapsed(&self, id: Id) -> bool {
        self.collapsed.contains_key(&id)
    }

    /// `true` if the window is shown in its own OS window now.
    fn floats_now(&self, id: Id) -> bool {
        self.multi_viewport && self.floating.contains_key(&id)
    }

    /// Move a window into its own OS window of the same size, over where it is in the main
    /// window (`ctx`: the main window's context). Collapsed windows are expanded; a
    /// maximized one opens at its restore size and comes back maximized when docked.
    pub fn pop_out(&mut self, ctx: &egui::Context, id: Id) {
        // Only windows shown by [`Mdi::show`] can float (not dialogs or result windows).
        let managed = self
            .prev
            .iter()
            .chain(&self.shown)
            .any(|w| w.id == id && w.managed);
        if self.floating.contains_key(&id) || !managed {
            return;
        }
        let r = self
            .maximized
            .get(&id)
            .or_else(|| self.last.get(&id))
            .copied()
            .unwrap_or(Rect::from_min_size(pos2(40.0, 40.0), vec2(800.0, 500.0)));
        let size = match self.collapsed.remove(&id) {
            Some(s) => {
                self.bar_width.remove(&id);
                let r = self
                    .icon_from
                    .remove(&id)
                    .unwrap_or(Rect::from_min_size(r.min, s));
                self.last.insert(id, r);
                r.size()
            }
            None => r.size(),
        };
        let size = self.fixed.get(&id).copied().unwrap_or(size);
        let origin = ctx.input(|i| i.viewport().inner_rect.map(|v| v.min));
        self.floating.insert(
            id,
            Floating {
                pos: origin.map(|o| o + r.min.to_vec2()),
                size,
                now: None,
                restored: false,
            },
        );
        self.place.remove(&id);
    }

    /// Put a floating window back into the MDI area at its previous rectangle, on top.
    pub fn dock(&mut self, id: Id) {
        if self.floating.remove(&id).is_none() {
            return;
        }
        if self.focused_float == Some(id) {
            self.focused_float = None;
        }
        if self.last_float == Some(id) {
            self.last_float = None;
        }
        if !self.maximized.contains_key(&id)
            && let Some(r) = self.last.get(&id).copied()
        {
            // Back inside the area, also if the main window got smaller meanwhile.
            let r = match self.area {
                Some(a) if a.is_positive() => clamp_into(r, a),
                _ => r,
            };
            self.last.insert(id, r);
            self.place.insert(id, (r, PLACE_FRAMES));
        }
        self.z.push(ZPri::Explicit, id);
    }

    /// Windows ▸ Dock all floating windows.
    pub fn dock_all(&mut self) {
        let ids: Vec<Id> = self.floating.keys().copied().collect();
        for id in ids {
            self.dock(id);
        }
    }

    /// Any window floating (or meant to, where native windows are available).
    pub fn any_floating(&self) -> bool {
        !self.floating.is_empty()
    }

    /// The target of Windows ▸ Pop out / Dock window: the floating window used last (the
    /// menu takes the focus from it), else the topmost window.
    pub fn float_target(&self, ctx: &egui::Context) -> Option<Id> {
        self.last_float
            .filter(|f| self.floating.contains_key(f))
            .or_else(|| self.top(ctx))
    }

    /// Windows ▸ Maximize / Restore: a floating window's OS window is maximized / restored.
    pub fn toggle_max(&mut self, ctx: &egui::Context, id: Id) {
        if self.floats_now(id) {
            let vid = float_viewport(id);
            let max = ctx.input(|i| i.raw.viewports.get(&vid).and_then(|v| v.maximized));
            ctx.send_viewport_cmd_to(vid, egui::ViewportCommand::Maximized(max != Some(true)));
        } else {
            self.toggle(id);
        }
    }

    /// Pop out a docked window or dock a floating one.
    pub fn toggle_float(&mut self, ctx: &egui::Context, id: Id) {
        if self.floating.contains_key(&id) {
            self.dock(id);
        } else if self.multi_viewport {
            self.pop_out(ctx, id);
        }
    }

    /// Bring a window to the front (Windows menu list, Next / Previous window): a floating
    /// one gets the focus of its OS window, a minimized one is restored.
    pub fn activate(&mut self, ctx: &egui::Context, id: Id) {
        if self.floats_now(id) {
            ctx.send_viewport_cmd_to(float_viewport(id), egui::ViewportCommand::Focus);
            return;
        }
        if self.collapsed.contains_key(&id) {
            self.toggle_collapse(id);
        }
        self.z.push(ZPri::Explicit, id);
        ctx.request_repaint();
    }

    /// The floating window with the keyboard focus.
    pub fn focused_float(&self) -> Option<Id> {
        self.focused_float
            .filter(|f| self.floats_now(*f) && self.prev.iter().any(|w| w.id == *f))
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
                Some(size) => {
                    self.bar_width.remove(&id);
                    self.icon_from
                        .remove(&id)
                        .unwrap_or(Rect::from_min_size(r.min, size))
                }
                None => r,
            };
            self.maximized.insert(id, r);
            self.z.push(ZPri::Explicit, id);
        }
    }

    /// Collapse a window to its title bar, or expand it again (keeping its position; a window
    /// lined up by Arrange icons goes back to where it was).
    pub fn toggle_collapse(&mut self, id: Id) {
        if let Some(size) = self.collapsed.remove(&id) {
            self.bar_width.remove(&id);
            match self.icon_from.remove(&id) {
                Some(r) => {
                    self.place.insert(id, (r, PLACE_FRAMES));
                }
                None => {
                    self.resize.insert(id, size);
                }
            }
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
        self.z.forget(id);
        self.last.remove(&id);
        self.seen.remove(&id);
        self.fixed.remove(&id);
        self.tint.remove(&id);
        self.floating.remove(&id);
        self.bar_width.remove(&id);
        self.icon_from.remove(&id);
        if self.focused_float == Some(id) {
            self.focused_float = None;
        }
        if self.last_float == Some(id) {
            self.last_float = None;
        }
        self.min_sizes.remove(&id);
    }

    /// Start a frame: the windows registered so far become [`Mdi::windows`].
    pub fn begin_frame(&mut self) {
        self.prev = std::mem::take(&mut self.shown);
    }

    /// The focused document's window `id` comes to the front (above the windows opened in
    /// the same frame that do not belong to it), see [`ZOrder`].
    pub fn request_focus(&mut self, id: Id) {
        self.z.focus = Some(id);
    }

    /// Bring `id` to the front (above the focused document, see [`ZOrder`]).
    pub fn request_raise(&mut self, id: Id) {
        self.z.push(ZPri::Explicit, id);
    }

    /// `doc` is the document window `id` belongs to (a module, the WF, a result): opened in
    /// the frame `doc` gets the focus, `id` ends above it.
    pub fn set_owner(&mut self, id: Id, doc: Option<Id>) {
        match doc {
            Some(d) if d != id => {
                self.z.owner.insert(id, d);
            }
            _ => {
                self.z.owner.remove(&id);
            }
        }
    }

    /// The document window `id` belongs to ([`Mdi::set_owner`]).
    pub fn owner(&self, id: Id) -> Option<Id> {
        self.z.owner.get(&id).copied()
    }

    /// `true` if `id` waits to be brought to the front (tests).
    #[cfg(test)]
    pub fn raise_requested(&self, id: Id) -> bool {
        self.z.requests.iter().any(|(_, r)| *r == id) || self.z.plan.iter().any(|(r, _)| *r == id)
    }

    /// Apply the z-order requests of the last frame; call once per frame right after
    /// [`Mdi::begin_frame`], before any window is shown (see [`ZOrder`]).
    pub fn apply_z_order(&mut self, ctx: &egui::Context) {
        let floating: HashSet<Id> = self
            .floating
            .keys()
            .copied()
            .filter(|id| self.floats_now(*id))
            .collect();
        // Only the windows shown by `Mdi::show` (not the ones merely `note`d: results,
        // Signal info, the guide…) are kept on top by the stacking.
        let windows: HashSet<Id> = self
            .prev
            .iter()
            .filter(|w| w.managed)
            .map(|w| w.id)
            .collect();
        self.z.apply(ctx, &floating, &windows);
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
            managed: false,
            floating: false,
        });
    }

    /// The topmost visible inner window, if it is a registered one: the floating window with
    /// the keyboard focus, else the topmost window of the main window. `None` when an
    /// unregistered window (a dialog, the explorer, the Signal Generator) is on top: the
    /// window commands then do nothing rather than act on a window behind it.
    pub fn top(&self, ctx: &egui::Context) -> Option<Id> {
        if let Some(f) = self.focused_float() {
            return Some(f);
        }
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
        let closed = self.close_req.remove(&id);
        if closed {
            self.forget(id);
        }
        closed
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
    /// rectangle, whether it is maximized / collapsed, and its OS window when floating
    /// (G-10). `None` for a window not shown yet.
    pub fn placement(&self, id: Id, area: Rect) -> Option<sa_session::Placement> {
        let maximized = self.maximized.get(&id).copied();
        let r = maximized
            .or_else(|| self.icon_from.get(&id).copied())
            .or_else(|| self.last.get(&id).copied())?;
        let size = match self.collapsed.get(&id) {
            Some(s) => *s,
            None => r.size(),
        };
        let floating = self.floating.get(&id).map(|f| {
            let r = f.now.unwrap_or_else(|| {
                Rect::from_min_size(f.pos.unwrap_or(pos2(r.min.x, r.min.y)), f.size)
            });
            [r.min.x, r.min.y, r.width(), r.height()]
        });
        Some(sa_session::Placement {
            rect: [r.min.x - area.min.x, r.min.y - area.min.y, size.x, size.y],
            maximized: maximized.is_some(),
            collapsed: self.collapsed.contains_key(&id),
            floating,
        })
    }

    /// Place a window as saved ([`Mdi::placement`]) in the next frames; the rectangle is
    /// moved inside `area` if the main window is smaller now. Counts as shown (the "open
    /// maximized" rule of new windows does not apply). A floating window opens its OS window
    /// where it was saved.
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
        self.bar_width.remove(&id);
        self.icon_from.remove(&id);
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
        match p.floating {
            Some([fx, fy, fw, fh])
                if [fx, fy, fw, fh].iter().all(|v| v.is_finite()) && fw >= 1.0 && fh >= 1.0 =>
            {
                self.collapsed.remove(&id);
                self.floating.insert(
                    id,
                    Floating {
                        pos: Some(pos2(fx, fy)),
                        size: vec2(fw, fh),
                        now: None,
                        restored: true,
                    },
                );
            }
            _ => {
                self.floating.remove(&id);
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
            multi_viewport: self.multi_viewport,
            float_input: self.float_input,
            float_blocked: self.float_blocked,
            ..Mdi::default()
        };
    }

    /// The windows the arrangement commands move: shown by [`Mdi::show`] in the last frame,
    /// docked, back to front (the topmost last).
    pub fn arrangeable(&self, ctx: &egui::Context) -> Vec<Id> {
        let order: Vec<Id> = ctx.memory(|m| {
            m.layer_ids()
                .filter(|l| l.order == egui::Order::Middle)
                .map(|l| l.id)
                .collect()
        });
        let mut ids: Vec<Id> = self
            .prev
            .iter()
            .filter(|w| w.managed && !w.floating)
            .map(|w| w.id)
            .collect();
        ids.sort_by_key(|id| order.iter().position(|o| o == id).unwrap_or(usize::MAX));
        ids
    }

    /// Back to a normal window: not maximized, not minimized.
    fn normalize(&mut self, id: Id) {
        self.maximized.remove(&id);
        self.collapsed.remove(&id);
        self.bar_width.remove(&id);
        self.icon_from.remove(&id);
    }

    /// Place `ids` at `rects` (restoring maximized / minimized ones).
    fn arrange(&mut self, ids: &[Id], rects: Vec<Rect>) {
        for (id, r) in ids.iter().zip(rects) {
            self.normalize(*id);
            self.place.insert(*id, (r, PLACE_FRAMES));
            // In order: the last one on top.
            self.z.push(ZPri::Explicit, *id);
        }
    }

    /// Arrange `ids` in a grid over `area` (restores maximized / collapsed ones).
    pub fn tile(&mut self, ids: &[Id], area: Rect) {
        let min = self.largest_min(ids);
        self.arrange(ids, tile_rects_min(ids.len(), area, min));
    }

    /// The largest minimum size of `ids` (tiled cells are at least this large).
    fn largest_min(&self, ids: &[Id]) -> Vec2 {
        ids.iter()
            .filter_map(|id| self.fixed.get(id).or(self.min_sizes.get(id)))
            .fold(Vec2::ZERO, |a, b| a.max(*b))
    }

    /// Windows ▸ Tile horizontally (`horizontal`: wide windows one above the other) or Tile
    /// vertically (tall windows side by side), see [`tile_strips`].
    pub fn tile_strips(&mut self, ids: &[Id], area: Rect, horizontal: bool) {
        let min = self.largest_min(ids);
        self.arrange(ids, tile_strips(ids.len(), area, horizontal, min));
    }

    /// Cascade `ids` over `area` (restores maximized / collapsed ones); the last is on top.
    pub fn cascade(&mut self, ids: &[Id], area: Rect) {
        self.arrange(ids, cascade_rects(ids.len(), area));
    }

    /// Windows ▸ Minimize all: collapse `ids` to their title bars and line them up along the
    /// bottom of `area` (Arrange icons).
    pub fn minimize_all(&mut self, ids: &[Id], area: Rect) {
        for id in ids {
            if self.collapsed.contains_key(id) {
                continue;
            }
            let r = match self.maximized.remove(id) {
                Some(r) => r,
                None => match self.last.get(id) {
                    Some(r) => *r,
                    None => continue,
                },
            };
            self.last.insert(*id, r);
            self.collapsed.insert(*id, r.size());
        }
        self.arrange_icons(ids, area);
    }

    /// Windows ▸ Arrange icons: line the minimized windows of `ids` up along the bottom of
    /// `area`, left to right, rows upwards ([`icon_rects`]).
    pub fn arrange_icons(&mut self, ids: &[Id], area: Rect) {
        let icons: Vec<Id> = ids
            .iter()
            .copied()
            .filter(|id| self.collapsed.contains_key(id))
            .collect();
        for (id, r) in icons.iter().zip(icon_rects(icons.len(), area)) {
            if !self.icon_from.contains_key(id) {
                let size = self.collapsed[id];
                let min = self.last.get(id).map_or(r.min, |l| l.min);
                self.icon_from.insert(*id, Rect::from_min_size(min, size));
            }
            self.place.insert(*id, (r, PLACE_FRAMES));
            self.bar_width.insert(*id, r.width());
        }
    }

    /// Windows ▸ Restore all: every minimized or maximized window of `ids` back to its normal
    /// rectangle.
    pub fn restore_all(&mut self, ids: &[Id]) {
        for id in ids {
            if self.collapsed.contains_key(id) {
                self.toggle_collapse(*id);
            }
            if let Some(r) = self.maximized.remove(id)
                && !self.fixed.contains_key(id)
            {
                self.place.insert(*id, (r, PLACE_FRAMES));
            }
        }
    }

    /// Show an inner window. `force_max`: the content asks for the whole area (WF full
    /// screen). Returns the egui response and the closure's result (`None` while collapsed);
    /// `open` is cleared by the Close button. A floating window is shown in its own OS
    /// window (the response's layer is then a unique one of no main-window layer).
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
        let float = self.floats_now(id);
        self.area = Some(area);
        self.min_sizes.insert(id, vec2(min_size[0], min_size[1]));
        let new = self.seen.insert(id);
        if new && self.open_maximized && !force_max && !float && !self.fixed.contains_key(&id) {
            self.maximized.entry(id).or_insert(default_rect);
        }
        if new && !float {
            self.z.push(ZPri::New, id);
        }
        if float {
            self.last.entry(id).or_insert(default_rect);
            return self.show_floating(ctx, id, title, open, min_size, add);
        }
        let fixed = self.fixed.get(&id).copied();
        let maximized = fixed.is_none() && (self.is_maximized(id) || force_max);
        let collapsed = !maximized && self.is_collapsed(id);
        let tint = self.tint.get(&id).copied();
        let mut w = egui::Window::new(title.text().to_string())
            .id(id)
            .title_bar(false)
            .default_rect(default_rect)
            .min_size(min_size)
            .resizable(!maximized && !collapsed && fixed.is_none());
        // A 4-point frame (U-6): the file's colour, else the theme's window stroke colour.
        {
            let style = ctx.global_style();
            let c = tint.unwrap_or(style.visuals.window_stroke.color);
            w = w.frame(egui::Frame::window(&style).stroke(Stroke::new(FRAME_W, c)));
        }
        if let Some(size) = fixed
            && !collapsed
        {
            w = w.fixed_size(size);
        }
        if maximized {
            w = w.fixed_rect(area.shrink(1.0));
        } else if let Some((r, n)) = self.place.get_mut(&id) {
            w = match fixed {
                Some(_) if !collapsed => w.current_pos(r.min),
                _ => w.fixed_rect(*r),
            };
            *n -= 1;
            if *n == 0 {
                self.place.remove(&id);
            }
        } else if collapsed {
            // Title bar only: as wide as before (or as Arrange icons made it), as high as the
            // content.
            let width = self
                .bar_width
                .get(&id)
                .copied()
                .or_else(|| self.last.get(&id).map(|r| r.width()))
                .unwrap_or(min_size[0]);
            w = w.fixed_size(vec2(width, 1.0));
        } else if let Some(size) = self.resize.remove(&id) {
            w = w.fixed_size(size);
        }
        let can_pop = self.multi_viewport && !force_max;
        let mut clicks = BarClicks::default();
        let mut content = Rect::NOTHING;
        let mut bar_rect = Rect::NOTHING;
        let resp = w.show(ctx, |ui| {
            // The double-click target is registered first, so the title-bar buttons (added
            // later, on top of it) win egui's hit test.
            let row_h = ui.spacing().interact_size.y;
            let bar = Rect::from_min_size(ui.cursor().min, vec2(ui.available_width(), row_h));
            bar_rect = bar;
            paint_tint(ui, bar, tint);
            let hdr = ui.interact(bar, id.with("mdi_title"), Sense::click());
            if hdr.double_clicked() && !force_max && fixed.is_none() {
                clicks.toggle = true;
            }
            hdr.context_menu(|ui| title_menu(ui, &mut clicks, can_pop.then_some(false)));
            ui.horizontal(|ui| {
                ui.set_min_height(row_h);
                if !force_max {
                    let (icon, tip) = if collapsed {
                        (Icon::Collapsed, "Expand")
                    } else {
                        (Icon::Expanded, "Collapse to the title bar (minimize)")
                    };
                    if icon_button(ui, icon, id.with("mdi_collapse"))
                        .on_hover_text(tip)
                        .clicked()
                    {
                        clicks.collapse = true;
                    }
                }
                // The title leaves room for the buttons on the right (narrow, minimized bars).
                let buttons = 1 + usize::from(!force_max && fixed.is_none()) + usize::from(can_pop);
                title_label(ui, &title, buttons as f32 * (ICON_SIZE.x + 4.0));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if icon_button(ui, Icon::Close, id.with("mdi_close"))
                        .on_hover_text("Close")
                        .clicked()
                    {
                        clicks.close = true;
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
                        clicks.toggle = true;
                    }
                    if can_pop
                        && icon_button(ui, Icon::PopOut, id.with("mdi_pop"))
                            .on_hover_text(
                                "Pop out: move this window into its own window (another \
                                 monitor…); its Dock button puts it back",
                            )
                            .clicked()
                    {
                        clicks.pop_out = true;
                    }
                });
            });
            if collapsed {
                content = bar;
                return None;
            }
            ui.separator();
            let top = ui.cursor().min.y;
            // The content gets exactly the window's width (a toolbar wider than that is
            // clipped or wraps; it does not widen the window over its tiled neighbour) and at
            // least its height: it fills the whole window even when it is small, as a fixed
            // rectangle (maximized, placed by an arrangement or a restore) would otherwise
            // shrink to the content and lose a few points at every Restore.
            let avail = ui.available_rect_before_wrap();
            let mut body =
                ui.new_child(egui::UiBuilder::new().max_rect(avail).layout(*ui.layout()));
            let clip = ui.clip_rect();
            body.set_clip_rect(Rect::from_x_y_ranges(
                avail.x_range().intersection(clip.x_range()),
                clip.y_range(),
            ));
            let r = add(&mut body);
            let used = Rect::from_min_size(
                avail.min,
                vec2(avail.width(), avail.height().max(body.min_rect().height())),
            );
            ui.allocate_rect(used, Sense::hover());
            content = Rect::from_min_max(pos2(used.left(), top), used.max);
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
        // A click into a docked window: Pop out / Dock window acts on the windows here again.
        // (Only on the window itself: not on a menu or popup over it.)
        if resp.is_some()
            && ctx.input(|i| i.pointer.any_pressed())
            && ctx.pointer_interact_pos().and_then(|p| ctx.layer_id_at(p))
                == Some(egui::LayerId::new(egui::Order::Middle, id))
        {
            self.last_float = None;
        }
        if resp.is_some() {
            self.shown.push(WinInfo {
                id,
                title: title.text().to_string(),
                content,
                managed: true,
                floating: false,
            });
        }
        self.apply_clicks(ctx, id, open, clicks);
        resp
    }

    /// What the title bar asked for.
    fn apply_clicks(&mut self, ctx: &egui::Context, id: Id, open: &mut bool, c: BarClicks) {
        if c.export {
            self.export_req = Some(id);
        }
        if c.help {
            self.help_req = Some(id);
        }
        if c.toggle {
            self.toggle(id);
        }
        if c.collapse {
            self.toggle_collapse(id);
        }
        if c.pop_out {
            self.pop_out(ctx, id);
        }
        if c.dock {
            self.dock(id);
        }
        if c.close {
            *open = false;
            self.forget(id);
        }
    }

    /// A floating window: its own OS window with a title bar (colour, title, Dock, Close) and
    /// the content below. Shortcuts pressed there are collected for the application.
    fn show_floating<R>(
        &mut self,
        ctx: &egui::Context,
        id: Id,
        title: RichText,
        open: &mut bool,
        min_size: [f32; 2],
        add: impl FnOnce(&mut egui::Ui) -> R,
    ) -> Option<egui::InnerResponse<Option<R>>> {
        let f = *self.floating.get(&id)?;
        // A position from a session is kept within reach of the main window's monitor (the
        // monitor it was on may be gone); a fresh pop-out opens where it was.
        let main = ctx.input(|i| i.viewport().outer_rect.zip(i.viewport().monitor_size));
        let f = match main {
            Some((outer, m)) if f.restored && f.now.is_none() => Floating {
                pos: f.pos.map(|p| clamp_to_monitor(p, f.size, outer, m)),
                ..f
            },
            _ => f,
        };
        let fixed = self.fixed.get(&id).copied();
        let blocked = self.float_blocked;
        let mut b = egui::ViewportBuilder::default()
            .with_title(format!("{} - Signals Analyzer", title.text()))
            .with_inner_size(fixed.map_or(f.size, |s| s + vec2(0.0, 32.0)))
            .with_min_inner_size(vec2(min_size[0].min(320.0), min_size[1].min(200.0)))
            .with_resizable(fixed.is_none());
        if let Some(p) = f.pos {
            b = b.with_position(p);
        }
        let tint = self.tint.get(&id).copied();
        let mut add = Some(add);
        let mut clicks = BarClicks::default();
        let mut focused = false;
        let mut now = None;
        let float_input = self.float_input;
        let mut content = Rect::NOTHING;
        let resp = ctx.show_viewport_immediate(float_viewport(id), b, |ui, _class| {
            let vctx = ui.ctx().clone();
            vctx.input(|i| {
                let v = i.viewport();
                clicks.close |= v.close_requested();
                focused = v.focused == Some(true);
                now = v
                    .outer_rect
                    .zip(v.inner_rect)
                    .map(|(o, i)| Rect::from_min_size(o.min, i.size()));
            });
            if let Some(f) = float_input
                && !blocked
            {
                f(&vctx);
            }
            egui::Panel::top(id.with("float_bar")).show(ui, |ui| {
                let row_h = ui.spacing().interact_size.y;
                let bar = Rect::from_min_size(ui.cursor().min, vec2(ui.available_width(), row_h));
                paint_tint(ui, bar, tint);
                let hdr = ui.interact(bar, id.with("float_title"), Sense::click());
                hdr.context_menu(|ui| title_menu(ui, &mut clicks, Some(true)));
                ui.horizontal(|ui| {
                    ui.set_min_height(row_h);
                    title_label(ui, &title, ICON_SIZE.x + 60.0);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if icon_button(ui, Icon::Close, id.with("float_close"))
                            .on_hover_text("Close")
                            .clicked()
                        {
                            clicks.close = true;
                        }
                        if ui
                            .add(egui::Button::new("Dock").small())
                            .on_hover_text("Put this window back into the main window")
                            .clicked()
                        {
                            clicks.dock = true;
                        }
                    });
                });
            });
            egui::CentralPanel::default().show(ui, |ui| {
                // A dialog of the main window owns the input.
                if blocked {
                    ui.disable();
                }
                let top = ui.cursor().min.y;
                let r = add.take().map(|a| a(ui));
                let all = ui.max_rect();
                content = Rect::from_min_max(pos2(all.left(), top), all.max);
                r
            })
        });
        if focused {
            self.focused_float = Some(id);
            self.last_float = Some(id);
        } else if self.focused_float == Some(id) {
            self.focused_float = None;
        }
        if let Some(e) = self.floating.get_mut(&id)
            && let Some(r) = now
        {
            e.now = Some(r);
        }
        self.shown.push(WinInfo {
            id,
            title: title.text().to_string(),
            content,
            managed: true,
            floating: true,
        });
        self.apply_clicks(ctx, id, open, clicks);
        let mut response = resp.response;
        // No layer of the main window: the status bar / active-window logic must not take it
        // for a docked window.
        response.layer_id = egui::LayerId::new(egui::Order::Middle, id.with("floating"));
        Some(egui::InnerResponse {
            inner: resp.inner,
            response,
        })
    }
}

/// The title, truncated so that `reserve` points stay free on its right.
fn title_label(ui: &mut egui::Ui, title: &RichText, reserve: f32) {
    let w = (ui.available_width() - reserve).max(10.0);
    ui.scope(|ui| {
        ui.set_max_width(w);
        ui.add(
            egui::Label::new(title.clone().strong())
                .truncate()
                .selectable(false),
        );
    });
}

/// The title bar's colour (G-10): a translucent fill and a solid stripe on the left.
fn paint_tint(ui: &egui::Ui, bar: Rect, tint: Option<Color32>) {
    let Some(c) = tint else {
        return;
    };
    let alpha = if ui.visuals().dark_mode { 0.45 } else { 0.35 };
    let r = bar.expand2(vec2(3.0, 2.0));
    ui.painter().rect_filled(r, 2.0, c.gamma_multiply(alpha));
    ui.painter()
        .rect_filled(Rect::from_min_size(r.min, vec2(4.0, r.height())), 0.0, c);
}

/// The title bar's popup menu; `float`: `Some(false)` offers Pop out, `Some(true)` Dock.
fn title_menu(ui: &mut egui::Ui, c: &mut BarClicks, float: Option<bool>) {
    if ui
        .button("Help on this window")
        .on_hover_text("The User Guide at the section about this window (F1)")
        .clicked()
    {
        c.help = true;
        ui.close();
    }
    if ui
        .button("Export image...")
        .on_hover_text("Save the content of this window as PNG or PDF")
        .clicked()
    {
        c.export = true;
        ui.close();
    }
    if let Some(floating) = float {
        let (label, tip) = if floating {
            ("Dock", "Put this window back into the main window")
        } else {
            ("Pop out", "Move this window into its own window")
        };
        if ui.button(label).on_hover_text(tip).clicked() {
            if floating {
                c.dock = true;
            } else {
                c.pop_out = true;
            }
            ui.close();
        }
    }
    if ui.button("Close").clicked() {
        c.close = true;
        ui.close();
    }
}

/// Grid of `n` rectangles over `area`: `cols = ceil(sqrt(n))`, 4 points of gap.
#[cfg_attr(not(test), allow(dead_code))]
pub fn tile_rects(n: usize, area: Rect) -> Vec<Rect> {
    tile_rects_min(n, area, Vec2::ZERO)
}

/// [`tile_rects`] with cells at least `min` large: with many windows the grid gets fewer
/// columns / rows and the windows beyond it are stacked on its cells, offset like a cascade.
pub fn tile_rects_min(n: usize, area: Rect, min: Vec2) -> Vec<Rect> {
    if n == 0 {
        return Vec::new();
    }
    let cols = (n as f64).sqrt().ceil() as usize;
    grid(n, area, cols, n.div_ceil(cols), false, min)
}

/// Windows ▸ Tile horizontally / vertically: `horizontal` — wide windows one above the other
/// (up to 3 rows per column, then more columns, filled top to bottom); else tall windows side
/// by side (up to 3 columns per row, then more rows, filled left to right). 4 points of gap.
/// Cells are at least `min` large, as in [`tile_rects_min`].
pub fn tile_strips(n: usize, area: Rect, horizontal: bool, min: Vec2) -> Vec<Rect> {
    if n == 0 {
        return Vec::new();
    }
    let major = n.div_ceil(3);
    let minor = n.div_ceil(major);
    if horizontal {
        grid(n, area, major, minor, true, min)
    } else {
        grid(n, area, minor, major, false, min)
    }
}

/// Offset of the windows stacked on a full grid's cells, points.
const STACK_STEP: f32 = 24.0;
/// The smallest offset of stacked windows (cells smaller than `min` rather than less).
const MIN_STACK_STEP: f32 = 12.0;

/// `n` cells of a `cols × rows` grid over `area`, row by row (`by_column`: column by column),
/// shrunk by half the gap. Columns / rows are dropped until a cell is at least `min` (plus
/// the gap) large; windows beyond the cells are stacked on them, offset by [`STACK_STEP`]
/// (less when the cell is too small for it): the cells are made that much smaller, so every
/// stacked title bar stays visible and inside `area`. Never a negative size.
fn grid(n: usize, area: Rect, cols: usize, rows: usize, by_column: bool, min: Vec2) -> Vec<Rect> {
    let fit = |len: f32, m: f32, k: usize| {
        if m <= 0.0 {
            k
        } else {
            k.min(((len / (m + GAP)).floor() as usize).max(1))
        }
    };
    let (cols, rows) = (
        fit(area.width(), min.x, cols),
        fit(area.height(), min.y, rows),
    );
    let cells = cols * rows;
    let (aw, ah) = (area.width().max(0.0), area.height().max(0.0));
    let w = aw / cols as f32;
    let h = ah / rows as f32;
    // Half the gap around each cell, never more than half the cell.
    let gap = vec2((GAP / 2.0).min(w / 2.0), (GAP / 2.0).min(h / 2.0));
    let (inner_w, inner_h) = (w - 2.0 * gap.x, h - 2.0 * gap.y);
    // Stacked layers: offset by up to STACK_STEP within the room the cells have beyond
    // `min`, by at least MIN_STACK_STEP (a visible strip of each title bar); when the room
    // does not hold every layer the offsets wrap (like Cascade). Without that much room the
    // cells are made smaller than `min` (at most by half) so the title bars stay visible.
    let layers = (n - 1) / cells;
    let spare = (inner_w - min.x).min(inner_h - min.y).max(0.0);
    let (step, period) = if layers == 0 {
        (0.0, 1)
    } else if spare >= MIN_STACK_STEP {
        let period = layers.min((spare / MIN_STACK_STEP).floor() as usize);
        ((spare / period as f32).min(STACK_STEP), period + 1)
    } else {
        let k = layers as f32;
        let step = MIN_STACK_STEP.min(inner_w.min(inner_h).max(0.0) * 0.5 / k);
        (step, layers + 1)
    };
    let shift = step * (period - 1) as f32;
    let size = vec2(inner_w - shift, inner_h - shift);
    (0..n)
        .map(|k| {
            let (layer, k) = (k / cells, k % cells);
            let (c, r) = if by_column {
                (k / rows, k % rows)
            } else {
                (k % cols, k / cols)
            };
            let min = area.min + vec2(c as f32 * w, r as f32 * h) + gap;
            Rect::from_min_size(min + Vec2::splat(step * (layer % period) as f32), size)
        })
        .collect()
}

/// `r` moved (and shrunk if needed) to lie inside `area`.
pub fn clamp_into(r: Rect, area: Rect) -> Rect {
    let size = r.size().min(area.size());
    let min = pos2(
        r.min
            .x
            .clamp(area.min.x, (area.max.x - size.x).max(area.min.x)),
        r.min
            .y
            .clamp(area.min.y, (area.max.y - size.y).max(area.min.y)),
    );
    Rect::from_min_size(min, size)
}

/// A saved OS-window position kept within reach of the main window `main` (outer rectangle,
/// screen points) on a monitor of size `monitor`: at least 100 points of the window and its
/// title bar stay within one monitor size of the main window in every direction (the main
/// monitor and its neighbours: left, right, above, below), wherever that monitor is.
pub fn clamp_to_monitor(p: Pos2, size: Vec2, main: Rect, monitor: Vec2) -> Pos2 {
    let reach = Rect::from_min_max(main.min - monitor, main.max + monitor);
    let keep = 100.0_f32.min(size.x);
    pos2(
        p.x.clamp(reach.min.x - size.x + keep, reach.max.x - keep),
        p.y.clamp(reach.min.y, (reach.max.y - 40.0).max(reach.min.y)),
    )
}

/// `n` rectangles of 75 % of `area`, offset by up to 28 points each (wrapping after 8), all
/// inside `area`.
pub fn cascade_rects(n: usize, area: Rect) -> Vec<Rect> {
    (0..n).map(|k| cascade_rect(k, area)).collect()
}

/// Rectangle `k` of [`cascade_rects`] (new windows in Cascaded mode).
pub fn cascade_rect(k: usize, area: Rect) -> Rect {
    let size = area.size() * 0.75;
    let room = (area.size() - size).min_elem() - 12.0;
    let step = (room / 7.0).clamp(0.0, 28.0);
    let off = step * (k % 8) as f32;
    // (Inside `area` also when it is too small for the 6-point margin.)
    clamp_into(
        Rect::from_min_size(area.min + vec2(6.0 + off, 6.0 + off), size.max(Vec2::ZERO)),
        area,
    )
}

/// Title bars of `n` minimized windows along the bottom of `area` ([`ICON_W`] wide, left to
/// right, rows upwards); the height is a placeholder (the window is as high as its bar).
pub fn icon_rects(n: usize, area: Rect) -> Vec<Rect> {
    let aw = area.width().max(0.0);
    let per_row = (((aw - GAP) / (ICON_W + GAP)).floor() as usize).max(1);
    // In an area narrower than one bar and its gaps the bar is narrowed to fit.
    let inset = GAP.min(aw / 2.0);
    let width = ICON_W.min(aw - 2.0 * inset);
    (0..n)
        .map(|k| {
            let (c, r) = (k % per_row, k / per_row);
            Rect::from_min_size(
                pos2(
                    area.min.x + inset + c as f32 * (ICON_W + GAP),
                    (area.max.y - (r + 1) as f32 * (ICON_H + GAP)).max(area.min.y),
                ),
                vec2(width, 1.0),
            )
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
    /// A box with an arrow out of its top-right corner.
    PopOut,
}

/// Size of a title-bar button.
const ICON_SIZE: Vec2 = vec2(18.0, 16.0);

/// A small title-bar button with a painted icon (no font glyph needed).
fn icon_button(ui: &mut egui::Ui, icon: Icon, id: Id) -> egui::Response {
    let (rect, _) = ui.allocate_exact_size(ICON_SIZE, Sense::hover());
    let resp = ui.interact(rect, id, Sense::click());
    let vis = ui.style().interact(&resp);
    // Options ▸ Bright icons (U-12): a lighter face and brighter, bolder drawing.
    let bright = crate::icon_style::bright_icons(ui.ctx());
    if bright || resp.hovered() {
        let fill = crate::icon_style::button_fill(ui.visuals(), resp.hovered(), bright);
        ui.painter().rect_filled(rect, 2.0, fill);
    }
    let ink =
        crate::icon_style::icon_ink(vis.fg_stroke.color, ui.visuals().dark_mode, true, bright);
    let c = rect.center();
    let stroke = Stroke::new(crate::icon_style::icon_width(1.2, bright), ink);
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
        Icon::PopOut => {
            let b = Rect::from_center_size(c + vec2(-1.0, 1.0), vec2(8.0, 8.0));
            p.line_segment([b.right_top() + vec2(-3.0, 0.0), b.left_top()], stroke);
            p.line_segment([b.left_top(), b.left_bottom()], stroke);
            p.line_segment([b.left_bottom(), b.right_bottom()], stroke);
            p.line_segment(
                [b.right_bottom(), b.right_bottom() + vec2(0.0, -3.0)],
                stroke,
            );
            let tip = c + vec2(4.0, -4.0);
            p.line_segment([c + vec2(-0.5, 0.5), tip], stroke);
            p.line_segment([tip, tip + vec2(-3.5, 0.0)], stroke);
            p.line_segment([tip, tip + vec2(0.0, 3.5)], stroke);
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
            p.add(egui::Shape::convex_polygon(pts, ink, Stroke::NONE));
        }
    }
    resp
}

/// Priority of a z-order request within one frame (later = higher).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ZPri {
    /// A window shown for the first time (its document is not the focused one).
    New,
    /// The focused document.
    Focus,
    /// A window shown for the first time that belongs to the focused document (a module, its
    /// WF, a result): above its document.
    Child,
    /// An explicit raise (Windows menu, WF / `<==`, maximize, dock, an arrangement in order).
    Explicit,
}

/// The stacking of the inner windows: every raise request of a frame (focus, new windows,
/// explicit raises, arrangements) goes into one ordered list that is applied at the start of
/// the next frame, so the last entry ends on top whatever the order the windows are drawn in.
///
/// **egui 0.37 semantics** (`memory/mod.rs`, `Areas`): `order` lists the layers back to
/// front. `move_to_top(l)` appends `l` to `order` only if it is not there yet and marks it in
/// `wants_to_be_on_top`; an `Area` does the same itself when it is pressed or was not visible
/// last frame. At the end of the pass `order` is *stably* sorted by `(Order, wants_on_top)`:
/// all layers raised in a frame move above the others but **keep their relative order of the
/// last frame** (layers new in `order` come after, in the order they were appended). So
/// several `move_to_top` calls in one frame do not make "the last call wins"; only a set of
/// layers whose current relative order already matches the wanted one can be raised in one
/// frame.
///
/// Hence [`ZOrder::apply`]: the wanted order (bottom → top) is a *plan*; each frame the
/// longest tail of the plan that is already in the right relative order is raised (one
/// frame when nothing has to be swapped, one more frame per inversion run otherwise) until
/// the whole plan has been raised in order. A press of the user on a window drops the plan
/// and the requests of the previous frame: the clicked window (raised by egui itself) wins.
/// While nothing is requested, the window last brought to the front stays there: egui raises
/// a window by itself when it is shown again after a frame without it, which must not cover
/// it. Hence a managed window shown again after being hidden must [`Mdi::request_raise`] if it
/// is meant to come to the front.
#[derive(Debug, Default)]
struct ZOrder {
    /// Requests of the current frame, in request order.
    requests: Vec<(ZPri, Id)>,
    /// The focused document window of the current frame.
    focus: Option<Id>,
    /// The document window each window belongs to.
    owner: HashMap<Id, Id>,
    /// The wanted order still being applied (bottom → top), with the frames an entry has not
    /// been visible.
    plan: Vec<(Id, u8)>,
    /// The window last brought to the front (by a plan or a click): kept on top while
    /// nothing else is requested.
    top: Option<Id>,
    /// Every layer seen visible so far (a layer not in it is shown for the first time).
    seen_layers: HashSet<Id>,
}

/// Frames a planned window may stay invisible (opened, drawn a frame later) before it is
/// dropped from the plan.
const Z_WAIT: u8 = 3;

impl ZOrder {
    fn push(&mut self, pri: ZPri, id: Id) {
        self.requests.push((pri, id));
    }

    fn forget(&mut self, id: Id) {
        self.requests.retain(|(_, r)| *r != id);
        self.plan.retain(|(r, _)| *r != id);
        self.owner.remove(&id);
        self.seen_layers.remove(&id);
        if self.top == Some(id) {
            self.top = None;
        }
        if self.focus == Some(id) {
            self.focus = None;
        }
    }

    /// The wanted order (bottom → top) of this frame's requests: windows new this frame that
    /// do not belong to the focused document, the focused document, its new windows, the
    /// explicit raises; within a priority the request order. A window requested twice keeps
    /// its highest priority.
    fn frame_order(&mut self) -> Vec<Id> {
        let focus = self.focus.take();
        let mut reqs = std::mem::take(&mut self.requests);
        if let Some(f) = focus {
            reqs.push((ZPri::Focus, f));
        }
        let mut best: Vec<(ZPri, usize, Id)> = Vec::new();
        for (k, (pri, id)) in reqs.into_iter().enumerate() {
            let pri = match pri {
                ZPri::New if focus.is_some() && self.owned_by(id, focus) => ZPri::Child,
                p => p,
            };
            match best.iter_mut().find(|(_, _, r)| *r == id) {
                Some(b) if pri > b.0 => *b = (pri, k, id),
                Some(_) => {}
                None => best.push((pri, k, id)),
            }
        }
        best.sort_by_key(|(p, k, _)| (*p, *k));
        best.into_iter().map(|(_, _, id)| id).collect()
    }

    /// `id` belongs (directly or through results) to the document window `doc`.
    fn owned_by(&self, id: Id, doc: Option<Id>) -> bool {
        let mut cur = id;
        for _ in 0..64 {
            match self.owner.get(&cur) {
                Some(o) if Some(*o) == doc => return true,
                Some(o) => cur = *o,
                None => return false,
            }
        }
        false
    }

    /// Turn the last frame's requests into the plan and raise its next part (see the type).
    /// `windows` = the managed inner windows ([`Mdi::show`]) shown last frame.
    fn apply(&mut self, ctx: &egui::Context, floating: &HashSet<Id>, windows: &HashSet<Id>) {
        let new = self.frame_order();
        let layer = |id: Id| egui::LayerId::new(egui::Order::Middle, id);
        let pressed = ctx
            .input(|i| i.pointer.any_pressed())
            .then(|| ctx.input(|i| i.pointer.interact_pos()))
            .flatten()
            .and_then(|p| ctx.layer_id_at(p))
            .filter(|l| l.order == egui::Order::Middle);
        if let Some(l) = pressed {
            // The user's click wins over every pending raise (egui raises the clicked layer
            // itself this frame); it stays on top until the next request.
            self.plan.clear();
            self.top = windows.contains(&l.id).then_some(l.id);
            return;
        }
        if !new.is_empty() {
            self.plan.retain(|(id, _)| !new.contains(id));
            self.plan.extend(new.into_iter().map(|id| (id, 0)));
        }
        let (order, visible): (Vec<egui::LayerId>, HashSet<Id>) = ctx.memory(|m| {
            let areas = m.areas();
            let order: Vec<egui::LayerId> = m.layer_ids().collect();
            let visible = order
                .iter()
                .filter(|l| {
                    // Only the window layer: popups, tooltips and menus would otherwise make
                    // `seen_layers` grow without bound.
                    l.order == egui::Order::Middle
                        && areas.visible_last_frame(l)
                        && areas.parent_layer(**l).is_none()
                })
                .map(|l| l.id)
                .collect();
            (order, visible)
        });
        // Windows shown for the first time since the last frame (egui raised them itself).
        let first_shown: HashSet<Id> = visible
            .iter()
            .filter(|id| !self.seen_layers.contains(id))
            .copied()
            .collect();
        self.seen_layers.extend(first_shown.iter().copied());
        if self.plan.is_empty() {
            // Nothing requested: keep the last wanted top window on top. egui raises a
            // window by itself when it shows again after a frame without it (a resize pass
            // of an arrangement, a restore), which must not cover the window the user
            // clicked or the app raised. Only against a *managed* window shown before: an
            // unmanaged one on top (a dialog, a measurement result, Signal info, the guide)
            // or a window shown for the first time is the legitimate new top.
            let Some(t) = self.top.filter(|t| visible.contains(t)) else {
                self.top = None;
                return;
            };
            let top_now = order
                .iter()
                .rev()
                .find(|l| l.order == egui::Order::Middle && visible.contains(&l.id));
            let Some(cur) = top_now.map(|l| l.id).filter(|c| *c != t) else {
                return;
            };
            if !windows.contains(&cur) || floating.contains(&t) {
                self.top = None;
            } else if first_shown.contains(&cur) {
                self.top = Some(cur);
            } else {
                ctx.move_to_top(layer(t));
                ctx.request_repaint();
            }
            return;
        }
        // Planned windows not drawn yet wait a few frames; floating ones are not stacked here.
        self.plan.retain_mut(|(id, age)| {
            if floating.contains(id) {
                return false;
            }
            if visible.contains(id) {
                *age = 0;
                true
            } else {
                *age += 1;
                *age <= Z_WAIT
            }
        });
        let present: Vec<Id> = self
            .plan
            .iter()
            .map(|(id, _)| *id)
            .filter(|id| visible.contains(id))
            .collect();
        if present.is_empty() {
            if !self.plan.is_empty() {
                ctx.request_repaint();
            }
            return;
        }
        let pos = |id: Id| {
            order
                .iter()
                .position(|l| *l == layer(id))
                .unwrap_or(usize::MAX)
        };
        // The longest tail already in the wanted relative order.
        let mut start = present.len() - 1;
        while start > 0 && pos(present[start - 1]) < pos(present[start]) {
            start -= 1;
        }
        for id in &present[start..] {
            ctx.move_to_top(layer(*id));
        }
        self.top = present.last().copied();
        if start == 0 {
            // Everything present is raised in order: done (windows not drawn yet stay).
            self.plan.retain(|(id, _)| !visible.contains(id));
        }
        ctx.request_repaint();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{Event, Modifiers, PointerButton, RawInput};

    fn area() -> Rect {
        Rect::from_min_size(pos2(0.0, 20.0), vec2(1200.0, 800.0))
    }

    /// An unmanaged window raised by `move_to_top` every frame (screenshot mode's
    /// `info_on_top`) over a managed maximized one: no fight, so the stacking settles and
    /// requests no repaint; the unmanaged window stays on top.
    #[test]
    fn unmanaged_window_on_top_settles() {
        let ctx = egui::Context::default();
        let mut mdi = Mdi::new_maximized();
        let (doc, info) = (Id::unique("z-doc"), Id::unique("z-info"));
        let mut open = true;
        let mut repaints = Vec::new();
        for frame in 0..40 {
            let input = RawInput {
                screen_rect: Some(SCREEN),
                time: Some(frame as f64 * 0.02),
                ..Default::default()
            };
            let out = ctx.run_ui(input, |ui| {
                let ctx = ui.ctx().clone();
                mdi.begin_frame();
                mdi.apply_z_order(&ctx);
                mdi.show(
                    &ctx,
                    doc,
                    RichText::new("Doc"),
                    &mut open,
                    DEFAULT,
                    [200.0, 150.0],
                    AREA,
                    false,
                    |ui| {
                        let s = ui.available_size();
                        ui.allocate_exact_size(s, Sense::hover());
                    },
                );
                if frame >= 5 {
                    let r = egui::Window::new("Info")
                        .id(info)
                        .default_pos(pos2(300.0, 200.0))
                        .show(&ctx, |ui| ui.label("info"));
                    if let Some(r) = r {
                        mdi.note(info, "Info", r.response.rect);
                    }
                    ctx.move_to_top(egui::LayerId::new(egui::Order::Middle, info));
                }
            });
            let delay = out
                .viewport_output
                .get(&egui::ViewportId::ROOT)
                .map_or(std::time::Duration::MAX, |v| v.repaint_delay);
            repaints.push(delay.is_zero());
            out.drop_without_applying_deltas();
        }
        // Steady state (after egui's window fade-in animations): no repaint in the last
        // frames, the info window on top.
        assert!(
            repaints[30..].iter().all(|r| !r),
            "repaint requested every frame: {repaints:?}"
        );
        mdi.begin_frame();
        assert_eq!(mdi.top(&ctx), Some(info));
    }

    /// One z-order step: new windows of other documents, the focused document, its new
    /// windows, the explicit raises (last = top); a window requested twice keeps its highest
    /// priority; ownership follows results back to the focused document.
    #[test]
    fn z_order_of_a_frame() {
        let w = |s: &str| Id::unique(("z", s));
        let mut z = ZOrder::default();
        z.owner.insert(w("spectrum"), w("doc_a"));
        z.owner.insert(w("result"), w("doc_a"));
        z.owner.insert(w("wf_of_result"), w("result"));
        z.push(ZPri::Explicit, w("wf_b"));
        z.push(ZPri::New, w("spectrum"));
        z.push(ZPri::New, w("doc_b"));
        z.push(ZPri::New, w("wf_of_result"));
        z.push(ZPri::New, w("doc_a"));
        z.focus = Some(w("doc_a"));
        assert_eq!(
            z.frame_order(),
            vec![
                w("doc_b"),
                w("doc_a"),
                w("spectrum"),
                w("wf_of_result"),
                w("wf_b")
            ]
        );
        // Without a focus the new windows keep their order.
        z.push(ZPri::New, w("x"));
        z.push(ZPri::New, w("y"));
        assert_eq!(z.frame_order(), vec![w("x"), w("y")]);
        assert!(z.requests.is_empty() && z.focus.is_none());
    }

    #[test]
    fn maximize_and_restore_the_previous_rect() {
        let mut m = Mdi::default();
        let id = Id::unique("w");
        let r = Rect::from_min_size(pos2(50.0, 60.0), vec2(300.0, 200.0));
        m.last.insert(id, r);
        m.toggle(id);
        assert!(m.is_maximized(id));
        assert!(m.raise_requested(id));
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
                mdi.begin_frame();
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
            floating: None,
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

    fn no_overlaps_inside(r: &[Rect], area: Rect) {
        for (i, a) in r.iter().enumerate() {
            assert!(area.contains_rect(*a), "{a:?} outside {area:?}");
            for b in &r[i + 1..] {
                assert!(!a.intersects(*b), "{a:?} {b:?}");
            }
        }
    }

    /// G-10: Tile horizontally — wide windows one above the other (3 per column, then more
    /// columns, top to bottom); Tile vertically — tall windows side by side.
    #[test]
    fn tile_strips_geometry() {
        assert!(tile_strips(0, area(), true, Vec2::ZERO).is_empty());
        let h = tile_strips(3, area(), true, Vec2::ZERO);
        no_overlaps_inside(&h, area());
        assert!(h.iter().all(|r| r.width() > 1190.0));
        assert!(h[0].top() < h[1].top() && h[1].top() < h[2].top());
        assert!((h[0].height() - 800.0 / 3.0).abs() < 5.0);
        let v = tile_strips(3, area(), false, Vec2::ZERO);
        no_overlaps_inside(&v, area());
        assert!(v.iter().all(|r| r.height() > 790.0));
        assert!(v[0].left() < v[1].left() && v[1].left() < v[2].left());
        // 5 windows: 2 columns of up to 3 rows, filled top to bottom; and the transpose.
        let h = tile_strips(5, area(), true, Vec2::ZERO);
        no_overlaps_inside(&h, area());
        assert_eq!(h[0].left(), h[2].left());
        assert!(h[3].left() > h[2].right() && h[3].top() == h[0].top());
        let v = tile_strips(5, area(), false, Vec2::ZERO);
        no_overlaps_inside(&v, area());
        assert_eq!(v[0].top(), v[2].top());
        assert!(v[3].top() > v[2].bottom() && v[3].left() == v[0].left());
        // Many windows still fit.
        for n in [1, 2, 7, 12, 20] {
            no_overlaps_inside(&tile_strips(n, area(), true, Vec2::ZERO), area());
            no_overlaps_inside(&tile_strips(n, area(), false, Vec2::ZERO), area());
            no_overlaps_inside(&tile_rects(n, area()), area());
        }
        // The cascade offsets each title bar.
        let c = cascade_rects(5, area());
        assert!(c.windows(2).all(|p| p[1].min.y > p[0].min.y + 20.0));
        assert_eq!(cascade_rect(3, area()), c[3]);
    }

    #[test]
    fn icons_line_up_along_the_bottom() {
        let r = icon_rects(7, area());
        // (1200 − 4) / 224 → 5 per row, then a row above.
        assert_eq!(r[0].left(), area().left() + GAP);
        assert!((r[0].top() - (area().bottom() - ICON_H - GAP)).abs() < 0.01);
        assert!(r[..5].iter().all(|x| x.top() == r[0].top()));
        assert!(r[5].top() < r[0].top() && r[5].left() == r[0].left());
        assert!(
            r.iter()
                .all(|x| x.width() == ICON_W && area().contains(x.min))
        );
        for (i, a) in r.iter().enumerate() {
            for b in &r[i + 1..] {
                let (a, b) = (
                    a.with_max_y(a.top() + ICON_H),
                    b.with_max_y(b.top() + ICON_H),
                );
                assert!(!a.intersects(b), "{a:?} {b:?}");
            }
        }
        // A narrow area: one per row, never above the area.
        let narrow = Rect::from_min_size(pos2(0.0, 0.0), vec2(100.0, 50.0));
        let r = icon_rects(4, narrow);
        assert!(r.iter().all(|x| x.top() >= 0.0 && x.width() <= 100.0));
    }

    /// Minimize all collapses the windows (a maximized one too) and lines them up along the
    /// bottom; Restore all brings each back to its rectangle; expanding one by its triangle
    /// does the same for that one.
    #[test]
    fn minimize_all_and_restore_all() {
        let mut m = Mdi::default();
        let ids = [
            Id::unique("min-a"),
            Id::unique("min-b"),
            Id::unique("min-c"),
        ];
        let rects = [
            Rect::from_min_size(pos2(30.0, 60.0), vec2(500.0, 300.0)),
            Rect::from_min_size(pos2(200.0, 120.0), vec2(600.0, 400.0)),
            Rect::from_min_size(pos2(80.0, 90.0), vec2(400.0, 300.0)),
        ];
        for (id, r) in ids.iter().zip(rects) {
            m.last.insert(*id, r);
        }
        m.toggle(ids[1]);
        assert!(m.is_maximized(ids[1]));
        m.minimize_all(&ids, area());
        let icons = icon_rects(3, area());
        for (k, id) in ids.iter().enumerate() {
            assert!(m.is_collapsed(*id) && !m.is_maximized(*id));
            assert_eq!(m.place[id].0, icons[k]);
            assert_eq!(m.bar_width[id], ICON_W);
        }
        // The saved placement is the normal rectangle, collapsed.
        let p = m.placement(ids[0], area()).unwrap();
        assert!(
            p.collapsed && p.rect[0] == 30.0 && p.rect[2] == 500.0,
            "{p:?}"
        );
        m.place.clear();
        m.toggle_collapse(ids[2]);
        assert_eq!(m.place[&ids[2]].0, rects[2]);
        assert!(!m.bar_width.contains_key(&ids[2]));
        m.restore_all(&ids);
        for (id, r) in ids.iter().zip(rects) {
            assert!(!m.is_collapsed(*id) && !m.is_maximized(*id));
            assert_eq!(m.place[id].0, r, "{id:?}");
        }
        assert!(m.icon_from.is_empty() && m.bar_width.is_empty());
        // Restore all also restores maximized windows; Cascade restores minimized ones.
        m.toggle(ids[0]);
        m.restore_all(&ids);
        assert!(!m.is_maximized(ids[0]));
        m.minimize_all(&ids, area());
        m.cascade(&ids, area());
        assert!(ids.iter().all(|id| !m.is_collapsed(*id)));
        assert!(m.icon_from.is_empty() && m.bar_width.is_empty());
    }

    /// Minimize all and Restore all on a real window: the bar goes to the bottom of the area,
    /// narrow, and comes back with its size.
    #[test]
    fn minimize_all_moves_real_windows() {
        let mut h = Harness::new();
        let r0 = h.rect.unwrap();
        h.mdi.minimize_all(&[h.id], AREA);
        h.settle();
        let r = h.rect.unwrap();
        assert!(h.mdi.is_collapsed(h.id));
        assert!((r.width() - ICON_W).abs() < 2.0, "{r:?}");
        assert!(
            r.height() <= ICON_H && r.bottom() <= AREA.bottom() + 1.0,
            "{r:?}"
        );
        assert!(r.top() > AREA.bottom() - ICON_H - 2.0 * GAP - 1.0, "{r:?}");
        h.mdi.restore_all(&[h.id]);
        h.settle();
        assert!(close(h.rect.unwrap(), r0), "{:?} vs {r0:?}", h.rect);
    }

    /// G-10: colours of the files. A root keeps its entry; a new root takes the entry used
    /// least by the other open roots (the lowest on a tie).
    #[test]
    fn file_colors_are_stable_and_distinct() {
        let mut c = FileColors::default();
        let a = c.assign(10, []);
        let b = c.assign(11, [10]);
        let d = c.assign(12, [10, 11]);
        assert_eq!((a, b, d), (0, 1, 2));
        // Asking again (any others) never changes an entry.
        assert_eq!(c.assign(10, [11, 12]), 0);
        assert_eq!(c.assign(11, []), 1);
        // File 11 closed: a new file gets its entry (least used among 10 and 12).
        assert_eq!(c.assign(13, [10, 12]), 1);
        // Seven distinct, then the least used again.
        let mut c = FileColors::default();
        let roots: Vec<u64> = (0..9).collect();
        let got: Vec<u8> = roots
            .iter()
            .map(|r| c.assign(*r, roots.iter().copied()))
            .collect();
        assert_eq!(&got[..7], &[0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(&got[7..], &[0, 1]);
        // Saved entries (sessions) are kept and wrap.
        c.set(100, 9);
        assert_eq!(c.get(100), Some(2));
        assert_eq!(c.assign(100, []), 2);
        c.clear();
        assert_eq!(c.get(0), None);
        for (i, a) in FILE_PALETTE.iter().enumerate() {
            assert!(FILE_PALETTE[i + 1..].iter().all(|b| b != a));
        }
        assert_eq!(file_color(7), FILE_PALETTE[0]);
    }

    /// E-5 / G-10: the floating state and the OS window's rectangle survive a session (JSON
    /// round trip of the placement); broken values float nowhere; older sessions (no field)
    /// load docked.
    #[test]
    fn floating_placement_round_trip() {
        let id = Id::unique("float-rt");
        let p = sa_session::Placement {
            rect: [40.0, 30.0, 500.0, 300.0],
            maximized: false,
            collapsed: false,
            floating: Some([1500.0, 200.0, 640.0, 480.0]),
        };
        let json = serde_json::to_string(&p).unwrap();
        let back: sa_session::Placement = serde_json::from_str(&json).unwrap();
        assert_eq!(back, p);
        let mut m = Mdi::default();
        m.restore_placement(id, &back, AREA);
        assert!(m.floating.contains_key(&id) && m.floating[&id].restored);
        let saved = m.placement(id, AREA).unwrap();
        assert_eq!(saved.floating, p.floating);
        assert_eq!(saved.rect, p.rect);
        // A docked window: no floating field written; an old session reads docked.
        let docked = sa_session::Placement {
            floating: None,
            ..p
        };
        let json = serde_json::to_string(&docked).unwrap();
        assert!(!json.contains("floating"), "{json}");
        let old: sa_session::Placement =
            serde_json::from_str(r#"{"rect":[1,2,300,200],"maximized":true}"#).unwrap();
        assert_eq!(old.floating, None);
        m.restore_placement(id, &old, AREA);
        assert!(!m.floating.contains_key(&id));
        let bad = sa_session::Placement {
            floating: Some([f32::NAN, 0.0, 10.0, 10.0]),
            ..p
        };
        m.restore_placement(id, &bad, AREA);
        assert!(!m.floating.contains_key(&id));
    }

    /// G-10: Pop out → the window is shown floating (here in egui's embedded viewport of a
    /// headless context) and registered as floating; Dock → back at its rectangle in the MDI
    /// area. Without native viewports a floating window is shown docked and keeps its state.
    #[test]
    fn pop_out_and_dock() {
        let mut h = Harness::new_with(|m| m.multi_viewport = true);
        let r0 = h.rect.unwrap();
        // Pop out from the title-bar button (third from the right).
        let b = h.bar();
        let gap = h.ctx.global_style().spacing.item_spacing.x;
        let pop = pos2(b.right() - ICON_SIZE.x * 2.5 - 2.0 * gap, b.center().y);
        h.click(pop);
        h.settle();
        assert!(h.mdi.floating.contains_key(&h.id));
        // A fresh pop-out opens where it is (no monitor clamp, unlike a restored one).
        assert!(!h.mdi.floating[&h.id].restored);
        let w = h.mdi.windows().iter().find(|w| w.id == h.id).unwrap();
        assert!(w.floating && w.managed);
        assert!(h.mdi.arrangeable(&h.ctx).is_empty());
        let p = h.mdi.placement(h.id, AREA).unwrap();
        let f = p.floating.expect("floating in the placement");
        assert_eq!([f[2], f[3]], [r0.width(), r0.height()]);
        // Without native viewports: docked, still floating in the state (and the session).
        h.mdi.multi_viewport = false;
        h.settle();
        assert!(close(h.rect.unwrap(), r0), "{:?}", h.rect);
        assert!(!h.mdi.windows()[0].floating);
        assert!(h.mdi.placement(h.id, AREA).unwrap().floating.is_some());
        h.mdi.multi_viewport = true;
        h.settle();
        assert!(h.mdi.windows()[0].floating);
        // Dock: back where it was.
        h.mdi.dock(h.id);
        h.settle();
        assert!(!h.mdi.floating.contains_key(&h.id));
        assert!(close(h.rect.unwrap(), r0), "{:?} vs {r0:?}", h.rect);
        assert_eq!(h.mdi.arrangeable(&h.ctx), vec![h.id]);
        // toggle_float does both; only shown windows can float.
        let ctx = h.ctx.clone();
        h.mdi.toggle_float(&ctx, h.id);
        assert!(h.mdi.floating.contains_key(&h.id));
        h.mdi.toggle_float(&ctx, h.id);
        assert!(!h.mdi.floating.contains_key(&h.id));
        let other = Id::unique("never-shown");
        h.mdi.pop_out(&ctx, other);
        assert!(!h.mdi.floating.contains_key(&other));
        // The pop-out button is not offered without native viewports.
        h.mdi.multi_viewport = false;
        h.settle();
        let b = h.bar();
        let pop = pos2(b.right() - ICON_SIZE.x * 2.5 - 2.0 * gap, b.center().y);
        h.click(pop);
        h.settle();
        assert!(!h.mdi.floating.contains_key(&h.id));
    }

    /// A coloured window keeps its geometry and reports its colour; forget drops it.
    #[test]
    fn tint_is_kept_per_window() {
        let id = Id::unique("mdi-test");
        let mut h = Harness::new_with(|m| m.set_tint(id, Some(FILE_PALETTE[1])));
        assert_eq!(h.mdi.tint(h.id), Some(FILE_PALETTE[1]));
        let r = h.rect.unwrap();
        assert!((r.size() - DEFAULT.size()).length() < 4.0, "{r:?}");
        h.settle();
        h.mdi.set_tint(h.id, None);
        assert_eq!(h.mdi.tint(h.id), None);
        h.mdi.set_tint(h.id, Some(FILE_PALETTE[2]));
        h.mdi.forget(h.id);
        assert_eq!(h.mdi.tint(h.id), None);
        // A window closed by ⌘W (take_close) drops its colour too.
        h.mdi.set_tint(h.id, Some(FILE_PALETTE[2]));
        h.mdi.request_close(h.id);
        assert!(h.mdi.take_close(h.id));
        assert_eq!(h.mdi.tint(h.id), None);
    }

    /// Tiling many windows keeps every cell at least the windows' minimum size: fewer columns
    /// / rows, the rest stacked on the cells (offset), all inside the area.
    #[test]
    fn tiles_respect_the_minimum_size() {
        let min = vec2(480.0, 320.0);
        for n in [1, 4, 9, 16, 30] {
            let r = tile_rects_min(n, area(), min);
            assert_eq!(r.len(), n);
            for x in &r {
                assert!(area().contains_rect(*x), "{x:?}");
                assert!(
                    x.width() >= min.x - 0.01 && x.height() >= min.y - 0.01,
                    "{n}: {x:?}"
                );
            }
            for horizontal in [true, false] {
                let r = tile_strips(n, area(), horizontal, min);
                assert!(r.iter().all(|x| area().contains_rect(*x)
                    && x.width() >= min.x - 0.01
                    && x.height() >= min.y - 0.01));
            }
        }
        // 1200 × 800 with 480 × 320 cells: a 2 × 2 grid; window 5 is stacked on cell 1.
        let r = tile_rects_min(5, area(), min);
        assert_eq!(r[4].min, r[0].min + Vec2::splat(STACK_STEP));
        // Without a minimum the grid is as before.
        assert_eq!(tile_rects_min(9, area(), Vec2::ZERO), tile_rects(9, area()));
    }

    #[test]
    fn clamping() {
        let a = area();
        let r = clamp_into(
            Rect::from_min_size(pos2(1100.0, 700.0), vec2(300.0, 200.0)),
            a,
        );
        assert!(
            a.contains_rect(r) && r.size() == vec2(300.0, 200.0),
            "{r:?}"
        );
        let big = clamp_into(
            Rect::from_min_size(pos2(-50.0, -50.0), vec2(5000.0, 90.0)),
            a,
        );
        assert_eq!(big, Rect::from_min_size(a.min, vec2(a.width(), 90.0)));
        let m = vec2(1512.0, 982.0);
        let size = vec2(800.0, 500.0);
        // The main window on a monitor that is not at the origin (above-left of the primary).
        let main = Rect::from_min_size(pos2(-1400.0, -900.0), vec2(1200.0, 800.0));
        // On its monitor or a neighbour (left, right, above, below): kept.
        for p in [
            pos2(-1300.0, -850.0),
            pos2(100.0, 100.0),
            pos2(-2800.0, -800.0),
            pos2(-1300.0, -1800.0),
        ] {
            assert_eq!(clamp_to_monitor(p, size, main, m), p);
        }
        // Far away (a monitor that is gone): brought back within reach.
        let p = clamp_to_monitor(pos2(9000.0, 9000.0), size, main, m);
        assert!(
            p.x <= main.max.x + m.x - 100.0 && p.y <= main.max.y + m.y - 40.0,
            "{p:?}"
        );
        let p = clamp_to_monitor(pos2(-9000.0, -9000.0), size, main, m);
        assert!(
            p.x + size.x >= main.min.x - m.x + 100.0 - 0.01 && p.y >= main.min.y - m.y,
            "{p:?}"
        );
    }

    /// Pop out / Dock window from the menu: the floating window used last is the target even
    /// after the main window took the focus; Dock all docks every floating window, inside the
    /// area even if it shrank.
    #[test]
    fn float_target_and_dock_all() {
        let mut h = Harness::new_with(|m| m.multi_viewport = true);
        let ctx = h.ctx.clone();
        h.mdi.pop_out(&ctx, h.id);
        h.settle();
        assert!(h.mdi.any_floating());
        // Its OS window had the focus once; the main window has it now.
        h.mdi.last_float = Some(h.id);
        h.mdi.focused_float = None;
        assert_eq!(h.mdi.float_target(&ctx), Some(h.id));
        h.mdi.toggle_float(&ctx, h.id);
        assert!(!h.mdi.any_floating());
        assert_eq!(h.mdi.last_float, None);
        h.settle();
        // Not floating any more: the target is the topmost docked window.
        assert_eq!(h.mdi.float_target(&ctx), Some(h.id));
        // Dock all, with a smaller area than the window's rectangle.
        h.mdi.pop_out(&ctx, h.id);
        h.settle();
        let small = Rect::from_min_size(pos2(0.0, 30.0), vec2(400.0, 300.0));
        h.mdi.area = Some(small);
        h.mdi.last.insert(
            h.id,
            Rect::from_min_size(pos2(300.0, 200.0), vec2(600.0, 400.0)),
        );
        h.mdi.dock_all();
        assert!(!h.mdi.any_floating());
        let r = h.mdi.place[&h.id].0;
        assert!(small.contains_rect(r), "{r:?}");
        // A click into a docked window clears the floating target.
        h.mdi.last_float = Some(Id::unique("gone"));
        h.settle();
        let p = h.title();
        h.click(p);
        assert_eq!(h.mdi.last_float, None);
    }
}
