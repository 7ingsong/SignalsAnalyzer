//! Tester's tests of U-14 (one mouse-cursor rule in every plot window) on the whole
//! application in a headless egui context: the cursor egui reports at real positions of the
//! sonogram's scales and edge marks, its Waveform strip and colour strip, the WF window, the
//! PhasePlane spectrum, and none of them under a modal dialog.

use super::*;
use crate::loader::LoadSource;
use crate::sonogram_view::SonoState;
use egui::{CursorIcon, Event, Modifiers, PointerButton, Pos2, pos2};
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);
const SR: f64 = 8000.0;

struct Run {
    a: SaApp,
    time: f64,
    cursor: CursorIcon,
}

impl Run {
    fn new() -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, Default::default()),
            time: 0.0,
            cursor: CursorIcon::Default,
        }
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let ctx = self.a.ctx.clone();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, SCREEN)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
        self.cursor = out.platform_output.cursor_icon;
        out.drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn press(&mut self, p: Pos2, button: PointerButton, pressed: bool) {
        self.frame(vec![Event::PointerButton {
            pos: p,
            button,
            pressed,
            modifiers: Modifiers::NONE,
        }]);
    }

    fn hover(&mut self, p: Pos2) -> CursorIcon {
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(Vec::new());
        self.cursor
    }

    fn right_click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.press(p, PointerButton::Secondary, true);
        self.press(p, PointerButton::Secondary, false);
        self.frames(2);
    }

    /// Drag with `button`; the cursors while moving.
    fn drag_with(&mut self, button: PointerButton, p0: Pos2, p1: Pos2) -> Vec<CursorIcon> {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p0)]);
        self.press(p0, button, true);
        let mut during = Vec::new();
        for k in 1..=8 {
            self.frame(vec![Event::PointerMoved(p0 + (p1 - p0) * (k as f32 / 8.0))]);
            during.push(self.cursor);
        }
        self.press(p1, button, false);
        self.frames(2);
        during
    }

    fn pump(&mut self, what: &str, done: impl Fn(&SaApp) -> bool) {
        let t0 = Instant::now();
        loop {
            self.a.poll_jobs();
            if done(&self.a) && self.a.jobs.is_empty() {
                return;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(90),
                "{what}: timed out; errors {:?}",
                self.a.errors
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn open(&mut self, path: &Path) -> DocId {
        let n = self.a.graph.len();
        self.a
            .start_load(path.to_path_buf(), LoadSource::Wav(ChannelSelection::LEFT));
        self.pump("open", |a| a.graph.len() == n + 1);
        *self.a.graph.ids().last().unwrap()
    }

    fn set_sel(&mut self, id: DocId, s: Selection) {
        self.a.graph.get_mut(id).unwrap().selection = s;
        self.frames(2);
    }

    fn sono_state(&mut self, id: DocId, st: SonoState) {
        self.a.views.get_mut(&id).unwrap().sono.restore_session(&st);
        self.frames(3);
    }

    fn plot(&self, id: DocId) -> egui::Rect {
        self.a.views[&id].sono.last_plot()
    }

    fn range(&self, id: DocId) -> [f64; 4] {
        self.a.views[&id].sono.session_state().range.unwrap()
    }

    fn x_of(&self, id: DocId, s: usize) -> f32 {
        let plot = self.plot(id);
        let [t0, t1, ..] = self.range(id);
        plot.left() + ((s as f64 / SR - t0) / (t1 - t0)) as f32 * plot.width()
    }

    fn raise(&mut self, id: egui::Id) {
        let ctx = self.a.ctx.clone();
        self.a.mdi.activate(&ctx, id);
        self.frames(3);
    }

    fn content(&self, id: egui::Id) -> egui::Rect {
        self.a
            .mdi
            .windows()
            .iter()
            .find(|w| w.id == id)
            .map(|w| w.content)
            .unwrap_or_else(|| panic!("window {id:?} not shown"))
    }
}

fn wav(tag: &str, len: usize) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u14t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1200.0,
        len,
        amp: 0.3,
        complex: false,
        seed: 9,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 30.0, 10);
    let path = d.join("a.wav");
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

const CURSOR_GRAB: egui::CursorIcon = egui::CursorIcon::Grab;
const CURSOR_RESIZE: egui::CursorIcon = egui::CursorIcon::ResizeHorizontal;

/// The WF window's top band (▼ triangles) and its two V markers, found by the cursor: the
/// band is where Grab shows between the markers (at `between`, a fraction of the content's
/// width that lies between them), the markers where ResizeHorizontal shows in the band.
/// Returns `(band y, x of the first, x of the second)`.
fn wf_band_markers(r: &mut Run, content: egui::Rect, between: f32) -> (f32, f32, f32) {
    let xm = content.left() + between * content.width();
    let mut band = None;
    let mut y = content.top() + 1.0;
    while y < content.center().y {
        if r.hover(pos2(xm, y)) == CURSOR_GRAB {
            band = Some(y + 2.0);
            break;
        }
        y += 2.0;
    }
    let band = band.expect("a Grab band at the top of the WF plot");
    // Runs of ResizeHorizontal (a ▼'s pick zone, U-34: about ±14 pt): their centres.
    let mut runs: Vec<(f32, f32)> = Vec::new();
    let mut x = content.left() + 2.0;
    while x < content.right() - 2.0 {
        if r.hover(pos2(x, band)) == CURSOR_RESIZE {
            match runs.last_mut() {
                Some(run) if x - run.1 <= 3.5 => run.1 = x,
                _ => runs.push((x, x)),
            }
        }
        x += 3.0;
    }
    let xs: Vec<f32> = runs.iter().map(|(a, b)| 0.5 * (a + b)).collect();
    assert_eq!(xs.len(), 2, "two triangles found: {xs:?}");
    (band, xs[0], xs[1])
}

fn cleanup(path: &Path) {
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// Sonogram time scale (under the plot): Grab between the markers, resize on one, crosshair
/// never; with a fixed marker NotAllowed on it and resize elsewhere (the other one follows);
/// the fixed marker's red edge mark off screen is NotAllowed too; a middle-drag pan grabs.
#[test]
fn sonogram_time_scale_fixed_edge_and_pan_cursors() {
    let path = wav("scale", 80_000);
    let mut r = Run::new();
    let id = r.open(&path);
    r.frames(3);
    r.sono_state(
        id,
        SonoState {
            range: Some([2.0, 4.0, 0.0, 4000.0]),
            ..Default::default()
        },
    );
    r.set_sel(id, Selection::default().with_time(20_000, 24_000));
    let plot = r.plot(id);
    let ys = plot.bottom() + 8.0;
    let (xa, xb) = (r.x_of(id, 20_000), r.x_of(id, 24_000));
    assert_eq!(
        r.hover(pos2((xa + xb) / 2.0, ys)),
        CursorIcon::Grab,
        "between"
    );
    assert_eq!(
        r.hover(pos2(xa, ys)),
        CursorIcon::ResizeHorizontal,
        "on one"
    );
    assert_eq!(
        r.hover(pos2(plot.right() - 30.0, ys)),
        CursorIcon::ResizeHorizontal,
        "elsewhere: a new pair's free end"
    );
    // Fix the start marker on the time scale (right click there).
    r.right_click(pos2(xa, ys));
    assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(20_000));
    assert_eq!(
        r.hover(pos2(xa, ys)),
        CursorIcon::NotAllowed,
        "fixed on scale"
    );
    assert_eq!(
        r.hover(pos2((xa + xb) / 2.0, ys)),
        CursorIcon::ResizeHorizontal,
        "with a fixed marker the scale moves the other"
    );
    assert_eq!(
        r.hover(pos2(xa, plot.top() + 4.0)),
        CursorIcon::NotAllowed,
        "fixed marker's triangle in the top band"
    );
    // Pan so that the fixed marker leaves the screen: its edge mark is NotAllowed.
    let c = plot.center();
    let during = r.drag_with(PointerButton::Middle, c, c - egui::vec2(500.0, 0.0));
    assert!(
        during[1..].iter().all(|c| *c == CursorIcon::Grabbing),
        "middle-drag pan grabs: {during:?}"
    );
    let [t0, ..] = r.range(id);
    assert!(t0 > 20_000.0 / SR, "fixed marker off screen: {t0}");
    // The red edge mark is drawn in the top band (where the triangles are).
    let edge = pos2(
        plot.left() + crate::sonogram_view::fixed_edge_inset(),
        plot.top() + 4.0,
    );
    assert_eq!(r.hover(edge), CursorIcon::NotAllowed, "red edge mark");
    cleanup(&path);
}

/// Sonogram's Waveform strip (no triangles): crosshair on a marker line, between and elsewhere (a drag sets
/// a new pair there), also on the fixed line; resize while dragging one.
#[test]
fn waveform_strip_cursors() {
    let path = wav("strip", 16_000);
    let mut r = Run::new();
    let id = r.open(&path);
    r.frames(3);
    r.sono_state(
        id,
        SonoState {
            range: Some([0.0, 2.0, 0.0, 4000.0]),
            show_waveform: true,
            ..Default::default()
        },
    );
    r.set_sel(id, Selection::default().with_time(4000, 8000));
    let strip = r.a.views[&id].sono.last_wave_strip();
    assert!(strip.height() > 10.0, "strip shown: {strip:?}");
    let y = strip.center().y + 4.0;
    let (xa, xb) = (r.x_of(id, 4000), r.x_of(id, 8000));
    // The strip has no triangles: a press on a marker line sets a new pair (U-13).
    assert_eq!(r.hover(pos2(xa, y)), CursorIcon::Crosshair, "marker line");
    assert_eq!(
        r.hover(pos2((xa + xb) / 2.0, y)),
        CursorIcon::Crosshair,
        "between"
    );
    let during = r.drag_with(PointerButton::Primary, pos2(xb, y), pos2(xb + 40.0, y));
    assert!(
        during[1..]
            .iter()
            .all(|c| *c == CursorIcon::ResizeHorizontal),
        "dragging one marker: {during:?}"
    );
    // The press on the end line started a new pair there (the old start is gone).
    let (s, e) = r.a.graph.get(id).unwrap().selection.time.unwrap();
    assert!(
        s.abs_diff(8000) < 40 && e > 8000,
        "new pair at xb: {s}..{e}"
    );
    let xs = r.x_of(id, s);
    r.right_click(pos2(xs, y));
    assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(s));
    assert_eq!(r.hover(pos2(xs, y)), CursorIcon::Crosshair, "fixed line");
    // The sonogram's top-band triangle of the fixed marker is NotAllowed.
    let plot = r.plot(id);
    assert_eq!(
        r.hover(pos2(xs, plot.top() + 4.0)),
        CursorIcon::NotAllowed,
        "fixed triangle"
    );
    cleanup(&path);
}

/// The colour strip right of the sonogram: a level line or its axis is ResizeVertical,
/// between the lines Grab — never the plot's crosshair.
#[test]
fn colour_strip_cursor() {
    let path = wav("colour", 16_000);
    let mut r = Run::new();
    let id = r.open(&path);
    r.frames(4);
    let plot = r.plot(id);
    let x = plot.right() + crate::color_strip::STRIP_GAP + 8.0;
    let mut seen = Vec::new();
    let mut y = plot.top() + 2.0;
    while y < plot.bottom() - 2.0 {
        seen.push(r.hover(pos2(x, y)));
        y += 6.0;
    }
    // The strip's head (above its level axis) sets no cursor; the axis sets resize / grab.
    assert!(
        seen.iter().all(|c| matches!(
            c,
            CursorIcon::ResizeVertical | CursorIcon::Grab | CursorIcon::Default
        )),
        "{seen:?}"
    );
    assert!(seen.contains(&CursorIcon::Grab), "{seen:?}");
    assert!(seen.contains(&CursorIcon::ResizeVertical), "{seen:?}");
    cleanup(&path);
}

/// WF window at real positions (found by scanning): crosshair in the plot, resize on a V
/// marker, NotAllowed on the locked one, resize on the other; resize while dragging it.
#[test]
fn wf_window_cursors_at_real_positions() {
    let path = wav("wf", 16_000);
    let mut r = Run::new();
    let id = r.open(&path);
    r.frames(3);
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(4);
    r.set_sel(id, Selection::default().with_time(4000, 8000));
    r.raise(wave_window_id(id));
    let content = r.content(wave_window_id(id));
    // Markers at 25 % and 50 % of the whole signal: 37 % of the width lies between them.
    let (band, xa, xb) = wf_band_markers(&mut r, content, 0.375);
    let y = content.center().y;
    assert_eq!(
        r.hover(pos2(xa, band)),
        CursorIcon::ResizeHorizontal,
        "triangle"
    );
    let mid = (xa + xb) / 2.0;
    assert_eq!(r.hover(pos2(mid, y)), CursorIcon::Crosshair, "plot");
    r.right_click(pos2(xa, band));
    assert!(
        r.a.views[&id].wave.as_ref().unwrap().locked_marker() == Some(4000),
        "locked the start marker"
    );
    assert_eq!(r.hover(pos2(xa, band)), CursorIcon::NotAllowed, "locked");
    assert_eq!(
        r.hover(pos2(xb, band)),
        CursorIcon::ResizeHorizontal,
        "the other"
    );
    let during = r.drag_with(PointerButton::Primary, pos2(mid, y), pos2(mid + 40.0, y));
    // Since U-28 a press in the plot of every WF is the V x H rectangle (as the sonogram's):
    // the selection cursor while its V side moves the other marker.
    assert!(
        during[1..].iter().all(|c| *c == CursorIcon::Crosshair),
        "a drag with a locked marker moves the other: {during:?}"
    );
    let (s, _) = r.a.graph.get(id).unwrap().selection.time.unwrap();
    assert_eq!(s, 4000, "the locked marker stayed");
    cleanup(&path);
}

/// PhasePlane's signal spectrum: PointingHand (a click picks the carrier peak) somewhere over
/// its panel.
#[test]
fn phaseplane_spectrum_pointing_hand() {
    let path = wav("pp", 16_000);
    let mut r = Run::new();
    let id = r.open(&path);
    r.frames(3);
    r.set_sel(
        id,
        Selection::default()
            .with_time(0, 16_000)
            .with_freq(1000.0, 2600.0),
    );
    r.a.handle_action(id, ViewAction::PhasePlane);
    r.frames(4);
    r.pump("pp", |a| a.phaseplanes.iter().all(|p| p.is_settled()));
    r.frames(6);
    let w = egui::Id::unique(("phaseplane", r.a.phaseplanes[0].id));
    r.raise(w);
    let content = r.content(w);
    let mut found = false;
    let mut y = content.top() + 4.0;
    'scan: while y < content.bottom() {
        let mut x = content.left() + 4.0;
        while x < content.right() {
            if r.hover(pos2(x, y)) == CursorIcon::PointingHand {
                found = true;
                break 'scan;
            }
            x += 40.0;
        }
        y += 20.0;
    }
    assert!(found, "PointingHand over the carrier spectrum");
    cleanup(&path);
}

/// Under a modal dialog (About) no plot window sets its cursor: hovering the sonogram plot,
/// its fixed marker and its scale gives none of the plot cursors.
#[test]
fn no_plot_cursor_under_a_modal() {
    let path = wav("modal", 16_000);
    let mut r = Run::new();
    let id = r.open(&path);
    r.frames(3);
    r.sono_state(
        id,
        SonoState {
            range: Some([0.0, 2.0, 0.0, 4000.0]),
            ..Default::default()
        },
    );
    r.set_sel(id, Selection::default().with_time(4000, 8000));
    let plot = r.plot(id);
    let xa = r.x_of(id, 4000);
    // Without the modal: the plot's cursors.
    assert_eq!(
        r.hover(plot.left_center() + egui::vec2(20.0, 0.0)),
        CursorIcon::Crosshair
    );
    assert_eq!(r.hover(pos2(xa, plot.center().y)), CursorIcon::Crosshair);
    assert_eq!(
        r.hover(pos2(xa, plot.top() + 4.0)),
        CursorIcon::ResizeHorizontal
    );
    let ctx = r.a.ctx.clone();
    r.a.run_command(&ctx, Command::About);
    r.frames(3);
    for p in [
        plot.left_center() + egui::vec2(20.0, 0.0),
        pos2(xa, plot.center().y),
        pos2(xa, plot.top() + 4.0),
        pos2((xa + r.x_of(id, 8000)) / 2.0, plot.bottom() + 8.0),
    ] {
        let c = r.hover(p);
        assert!(
            !matches!(
                c,
                CursorIcon::Crosshair
                    | CursorIcon::ResizeHorizontal
                    | CursorIcon::ResizeVertical
                    | CursorIcon::Grab
                    | CursorIcon::NotAllowed
            ),
            "a plot cursor under the modal at {p:?}: {c:?}"
        );
    }
    cleanup(&path);
}
