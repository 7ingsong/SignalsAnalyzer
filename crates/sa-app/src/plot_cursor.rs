//! One mouse-cursor rule for every plot window (U-14).
//!
//! Each window keeps its own hit-testing (marker pick distances, clickable items) and maps
//! the result to a [`PlotHit`] (what is under the pointer) and a [`PlotDrag`] (what a drag in
//! progress moves); [`cursor_for`] turns them into the cursor:
//!
//! | situation | cursor |
//! |---|---|
//! | plot area where a click / drag sets markers or a selection | `Crosshair` |
//! | on a V marker's triangle, or near it on a scale (a line inside the plot is `Crosshair`: markers move only by their triangles, U-13) | `ResizeHorizontal` |
//! | on an H marker's / level line's triangle, or near it on a scale | `ResizeVertical` |
//! | on a scale between two markers (a drag moves both) | `Grab` |
//! | a movable item (sonogram floating label) | `Grab` |
//! | dragging a pair or an item, or panning | `Grabbing` |
//! | dragging one V / H marker, or the free end of a new pair (WF, Spectrum, Waveform strip, a scale) | `ResizeHorizontal` / `ResizeVertical` |
//! | dragging out a new rectangle / line (sonogram V × H rectangle, VMW slant line) | `Crosshair` |
//! | a fixed / locked (red) marker that cannot be dragged, also its edge mark off screen | `NotAllowed` |
//! | a clickable item (OFDM channel, matrix cell, a peak to pick) | `PointingHand` |
//! | an egui_plot plot where a click does nothing | `Default` (over egui_plot's crosshair) |
//! | anything else | not set (egui's default) |
//!
//! A window passes a hit only while its plot is hovered (`Response::hover_pos`, which
//! respects the layers, so a window underneath never sets the cursor) and a drag only while
//! its own response is being dragged; [`apply`] then sets the icon for this frame.
//!
//! egui_plot plots (spectrum, AOF, FSK trace, OFDM review, eyes) already show `Crosshair` on
//! hover and `Grabbing` while panning; windows call [`apply`] after `Plot::show` so their
//! marker cursors win.

use eframe::egui::{self, CursorIcon};

/// What is under the pointer in a plot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlotHit {
    /// The plot area where a click / drag sets markers or a selection.
    Select,
    /// Within the pick distance of a V (time / frequency-x) marker line or on its triangle.
    VMarker,
    /// Within the pick distance of an H marker or a level line.
    HMarker,
    /// On a scale between two markers: a drag moves both.
    Pair,
    /// A movable item (a floating label).
    Movable,
    /// A fixed / locked marker that cannot be dragged.
    Locked,
    /// A clickable item (channel bar, matrix cell, a peak to pick).
    Clickable,
    /// Over the plot, but nothing interactive there: the cursor is left alone.
    Inert,
    /// Over an egui_plot plot where a click does nothing: the default arrow, replacing
    /// egui_plot's own hover crosshair.
    Plain,
}

/// What a drag in progress moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlotDrag {
    /// One V marker.
    VMarker,
    /// One H marker / level line.
    HMarker,
    /// Both markers of a pair, or a movable item.
    Pair,
    /// Panning the view.
    Pan,
    /// Dragging out a new selection (rectangle, new pair, a slant line).
    Select,
}

/// The cursor for `hit` (pointer over the plot, `None` elsewhere) and `drag` (a drag in
/// progress in this plot). A drag wins over the hover state. `None`: leave the cursor alone.
pub fn cursor_for(hit: Option<PlotHit>, drag: Option<PlotDrag>) -> Option<CursorIcon> {
    if let Some(d) = drag {
        return Some(match d {
            PlotDrag::VMarker => CursorIcon::ResizeHorizontal,
            PlotDrag::HMarker => CursorIcon::ResizeVertical,
            PlotDrag::Pair | PlotDrag::Pan => CursorIcon::Grabbing,
            PlotDrag::Select => CursorIcon::Crosshair,
        });
    }
    match hit? {
        PlotHit::Select => Some(CursorIcon::Crosshair),
        PlotHit::VMarker => Some(CursorIcon::ResizeHorizontal),
        PlotHit::HMarker => Some(CursorIcon::ResizeVertical),
        PlotHit::Pair | PlotHit::Movable => Some(CursorIcon::Grab),
        PlotHit::Locked => Some(CursorIcon::NotAllowed),
        PlotHit::Clickable => Some(CursorIcon::PointingHand),
        PlotHit::Inert => None,
        PlotHit::Plain => Some(CursorIcon::Default),
    }
}

/// Set the cursor of this frame by [`cursor_for`].
pub fn apply(ctx: &egui::Context, hit: Option<PlotHit>, drag: Option<PlotDrag>) {
    if let Some(c) = cursor_for(hit, drag) {
        ctx.set_cursor_icon(c);
    }
}

/// Index of the position in `lines` nearest to `at`, if it is within `pick` points.
pub fn nearest(at: f32, lines: impl IntoIterator<Item = f32>, pick: f32) -> Option<usize> {
    lines
        .into_iter()
        .enumerate()
        .map(|(i, p)| (i, (p - at).abs()))
        .filter(|(_, d)| *d <= pick)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hover_cursors() {
        let c = |h| cursor_for(Some(h), None);
        assert_eq!(c(PlotHit::Select), Some(CursorIcon::Crosshair));
        assert_eq!(c(PlotHit::VMarker), Some(CursorIcon::ResizeHorizontal));
        assert_eq!(c(PlotHit::HMarker), Some(CursorIcon::ResizeVertical));
        assert_eq!(c(PlotHit::Pair), Some(CursorIcon::Grab));
        assert_eq!(c(PlotHit::Locked), Some(CursorIcon::NotAllowed));
        assert_eq!(c(PlotHit::Clickable), Some(CursorIcon::PointingHand));
        assert_eq!(c(PlotHit::Movable), Some(CursorIcon::Grab));
        assert_eq!(c(PlotHit::Inert), None);
        assert_eq!(c(PlotHit::Plain), Some(CursorIcon::Default));
    }

    #[test]
    fn outside_the_plot_nothing_is_set() {
        assert_eq!(cursor_for(None, None), None);
    }

    #[test]
    fn drag_cursors_win_over_the_hover() {
        for hit in [
            None,
            Some(PlotHit::Select),
            Some(PlotHit::Locked),
            Some(PlotHit::Clickable),
            Some(PlotHit::Inert),
        ] {
            let c = |d| cursor_for(hit, Some(d));
            assert_eq!(c(PlotDrag::VMarker), Some(CursorIcon::ResizeHorizontal));
            assert_eq!(c(PlotDrag::HMarker), Some(CursorIcon::ResizeVertical));
            assert_eq!(c(PlotDrag::Pair), Some(CursorIcon::Grabbing));
            assert_eq!(c(PlotDrag::Pan), Some(CursorIcon::Grabbing));
            assert_eq!(c(PlotDrag::Select), Some(CursorIcon::Crosshair));
        }
    }

    #[test]
    fn apply_sets_the_frame_cursor() {
        let ctx = egui::Context::default();
        let run = |hit| {
            let out = ctx.run_ui(egui::RawInput::default(), |ui| apply(ui.ctx(), hit, None));
            let c = out.platform_output.cursor_icon;
            out.drop_without_applying_deltas();
            c
        };
        assert_eq!(run(Some(PlotHit::Locked)), CursorIcon::NotAllowed);
        assert_eq!(run(Some(PlotHit::Inert)), CursorIcon::Default);
    }

    #[test]
    fn nearest_line_within_the_pick_distance() {
        assert_eq!(nearest(10.0, [0.0, 12.0, 9.0], 5.0), Some(2));
        assert_eq!(nearest(10.0, [0.0, 16.0], 5.0), None);
        assert_eq!(nearest(10.0, [15.0], 5.0), Some(0), "edge inclusive");
        assert_eq!(nearest(10.0, std::iter::empty(), 5.0), None);
    }
}
