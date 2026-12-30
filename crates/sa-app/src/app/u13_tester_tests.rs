//! Tester's workflow / edge-case tests of U-13 (V markers stay on screen when scrolling, the
//! fixed red marker, the top / right edge bands) on the whole application in a headless egui
//! context with synthetic pointer events.

use super::*;
use crate::loader::LoadSource;
use crate::sonogram_view::SonoState;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2};
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);
const SR: f64 = 8000.0;

struct Run {
    a: SaApp,
    time: f64,
    /// Modifiers held in every frame (sent as ModifiersChanged).
    mods: Modifiers,
    /// Cursor requested by the last frame.
    cursor: egui::CursorIcon,
}

impl Run {
    fn new() -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, Default::default()),
            time: 0.0,
            mods: Modifiers::NONE,
            cursor: egui::CursorIcon::Default,
        }
    }

    fn frame(&mut self, mut events: Vec<Event>) {
        self.time += 0.03;
        if self.mods != Modifiers::NONE {
            events.insert(0, Event::ModifiersChanged(self.mods));
        }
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
        let modifiers = self.mods;
        self.frame(vec![Event::PointerButton {
            pos: p,
            button,
            pressed,
            modifiers,
        }]);
    }

    fn right_click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.press(p, PointerButton::Secondary, true);
        self.press(p, PointerButton::Secondary, false);
        self.frames(2);
    }

    /// Drag with `button` from `p0` to `p1` in steps; returns the cursors during the drag.
    /// A pause follows (one Undo step per drag).
    fn drag_with(&mut self, button: PointerButton, p0: Pos2, p1: Pos2) -> Vec<egui::CursorIcon> {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p0)]);
        self.press(p0, button, true);
        let mut during = Vec::new();
        for k in 1..=10 {
            let p = p0 + (p1 - p0) * (k as f32 / 10.0);
            self.frame(vec![Event::PointerMoved(p)]);
            during.push(self.cursor);
        }
        self.press(p1, button, false);
        self.frames(3);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
        during
    }

    fn drag(&mut self, p0: Pos2, p1: Pos2) {
        self.drag_with(PointerButton::Primary, p0, p1);
    }

    /// A wheel / trackpad gesture at `p` (scroll pans, Cmd zooms), run to its end.
    fn wheel(&mut self, p: Pos2, delta: egui::Vec2, modifiers: Modifiers) {
        self.frame(vec![Event::ModifiersChanged(modifiers)]);
        self.frame(vec![
            Event::PointerMoved(p),
            Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta,
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers,
            },
        ]);
        self.frames(30);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
    }

    /// The cursor with the pointer resting at `p`.
    fn hover(&mut self, p: Pos2) -> egui::CursorIcon {
        self.frame(vec![Event::PointerMoved(p)]);
        self.frame(Vec::new());
        self.cursor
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

    fn sel(&self, id: DocId) -> Selection {
        self.a.graph.get(id).unwrap().selection
    }

    fn set_sel(&mut self, id: DocId, s: Selection) {
        self.a.graph.get_mut(id).unwrap().selection = s;
    }

    fn range(&self, id: DocId) -> [f64; 4] {
        self.a.views[&id].sono.session_state().range.unwrap()
    }

    fn plot(&self, id: DocId) -> egui::Rect {
        self.a.views[&id].sono.last_plot()
    }

    fn set_range(&mut self, id: DocId, range: [f64; 4]) {
        self.a
            .views
            .get_mut(&id)
            .unwrap()
            .sono
            .restore_session(&SonoState {
                range: Some(range),
                ..Default::default()
            });
        self.frames(2);
    }

    /// Screen x of sample `s` in the sonogram of `id`.
    fn x_of(&self, id: DocId, s: usize) -> f32 {
        let plot = self.plot(id);
        let [t0, t1, ..] = self.range(id);
        plot.left() + ((s as f64 / SR - t0) / (t1 - t0)) as f32 * plot.width()
    }

    /// Markers set and committed (no pending Undo edit).
    fn settle_sel(&mut self, id: DocId, s: Selection) {
        self.set_sel(id, s);
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
    }

    fn set_on_screen(&mut self, on: bool) {
        let ctx = self.a.ctx.clone();
        self.a.choose_markers_on_screen(&ctx, on);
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

    fn undo(&mut self) {
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, Command::Undo);
        self.frames(2);
    }

    fn redo(&mut self) {
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, Command::Redo);
        self.frames(2);
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u13t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A QPSK recording from sa-gen: 8 kHz, `len` samples.
fn wav(d: &Path, name: &str, seed: u64, len: usize) -> PathBuf {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1200.0,
        len,
        amp: 0.3,
        complex: false,
        seed,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 30.0, seed + 1);
    let path = d.join(name);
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

/// Up (towards the start) and down (towards the end) wheel deltas.
const PAN_TO_START: egui::Vec2 = egui::vec2(0.0, 200.0);
const PAN_TO_END: egui::Vec2 = egui::vec2(0.0, -200.0);

/// U-13 edge: a pan with no V markers leaves the selection alone (H only stays, nothing
/// appears); a degenerate pair (both markers on one sample, a "single" marker) rides as one.
#[test]
fn pan_without_markers_and_with_a_single_marker() {
    let d = tmp("none");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 11, 80_000));
    r.frames(3);
    r.set_range(id, [2.0, 4.0, 0.0, 4000.0]);
    let only_h = Selection::default().with_freq(500.0, 900.0);
    r.settle_sel(id, only_h);
    let depth = r.a.history.depth();
    let c = r.plot(id).center();
    r.wheel(c, PAN_TO_END, Modifiers::NONE);
    assert!(r.range(id)[0] > 2.1, "panned: {:?}", r.range(id));
    assert_eq!(r.sel(id), only_h, "no V markers: nothing moves or appears");
    assert_eq!(r.a.history.depth(), depth);
    // A single marker (start == end) moves with the screen and stays single.
    r.set_range(id, [2.0, 4.0, 0.0, 4000.0]);
    r.settle_sel(id, Selection::default().with_time(24_000, 24_000));
    let depth = r.a.history.depth();
    r.wheel(c, PAN_TO_END, Modifiers::NONE);
    let [t0, ..] = r.range(id);
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(s, e, "still one marker");
    let moved = (t0 - 2.0) * SR;
    assert!(
        (s as f64 - 24_000.0 - moved).abs() <= 2.0,
        "single marker moved by the pan: {s} vs {moved}"
    );
    assert_eq!(r.a.history.depth(), depth, "no Undo step");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 at the record's start and end with overscroll (the view goes past the ends, black):
/// the pair stops at sample 0 / len keeping dT and never leaves the record; panning back moves
/// it with the screen again.
#[test]
fn overscroll_at_both_ends_keeps_dt() {
    let d = tmp("overscroll");
    let mut r = Run::new();
    let len = 16_000;
    let id = r.open(&wav(&d, "a.wav", 12, len));
    r.frames(3);
    // Start: markers 400..1200 in a view 0.1 .. 0.6 s.
    r.set_range(id, [0.1, 0.6, 0.0, 4000.0]);
    r.settle_sel(id, Selection::default().with_time(400, 1200));
    let c = r.plot(id).center();
    for _ in 0..4 {
        r.wheel(c, PAN_TO_START, Modifiers::NONE);
    }
    assert!(r.range(id)[0] < 0.0, "overscrolled: {:?}", r.range(id));
    assert_eq!(
        r.sel(id).time,
        Some((0, 800)),
        "stopped at the start, dT kept"
    );
    // Back towards the end: the pair moves with the screen again (from 0), dT kept.
    let t_before = r.range(id)[0];
    r.wheel(c, PAN_TO_END, Modifiers::NONE);
    let moved = (r.range(id)[0] - t_before) * SR;
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(e - s, 800);
    assert!(
        (s as f64 - moved).abs() <= 2.0,
        "follows from the start: {s} vs {moved}"
    );
    // End: markers len-1200 .. len-400, view near the end, wheel far past it.
    r.set_range(id, [1.4, 1.9, 0.0, 4000.0]);
    r.settle_sel(id, Selection::default().with_time(len - 1200, len - 400));
    for _ in 0..4 {
        r.wheel(c, PAN_TO_END, Modifiers::NONE);
    }
    assert!(
        r.range(id)[1] > len as f64 / SR,
        "overscrolled: {:?}",
        r.range(id)
    );
    assert_eq!(
        r.sel(id).time,
        Some((len - 800, len)),
        "stopped at the end, dT kept"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 at a high zoom: many tiny pans (each a fraction of a sample) add up without drift —
/// the markers' total move matches the view's total move within half a sample, dT exact.
#[test]
fn many_tiny_pans_at_high_zoom_do_not_drift() {
    let d = tmp("drift");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 13, 80_000));
    r.frames(3);
    // 64 samples over the plot width: a few points per sample.
    r.set_range(id, [5.0, 5.0 + 64.0 / SR, 0.0, 4000.0]);
    let [t0_start, t1_start, ..] = r.range(id);
    let pt_per_sample = f64::from(r.plot(id).width()) / ((t1_start - t0_start) * SR);
    assert!(pt_per_sample > 4.0, "high zoom: {pt_per_sample} pt/sample");
    r.settle_sel(id, Selection::default().with_time(40_010, 40_030));
    let c = r.plot(id).center();
    let mut worst = 0.0f64;
    for k in 0..40 {
        // A fraction of a sample per gesture (6 pt ≈ 0.3 sample), mostly to the end, some
        // back; after every gesture the markers are within half a sample of the view.
        let dy = if k % 5 == 4 { 4.0 } else { -6.0 };
        r.wheel(c, egui::vec2(0.0, dy), Modifiers::NONE);
        let view = (r.range(id)[0] - t0_start) * SR;
        let marker = r.sel(id).time.unwrap().0 as f64 - 40_010.0;
        worst = worst.max((marker - view).abs());
    }
    assert!(
        worst <= 0.5 + 1e-6,
        "worst marker-vs-view error {worst} samples"
    );
    let [t0, ..] = r.range(id);
    let view_moved = (t0 - t0_start) * SR;
    assert!(view_moved > 3.0, "the view moved: {view_moved} samples");
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(e - s, 20, "dT exact");
    let marker_moved = s as f64 - 40_010.0;
    assert!(
        (marker_moved - view_moved).abs() <= 0.5 + 1e-9,
        "no drift: markers {marker_moved} vs view {view_moved} samples"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13: with a fixed marker a scroll-bar jump keeps the fixed marker's time while the other
/// one rides by the jump (and may cross it: the pair stays ordered, the fixed one stays
/// fixed).
#[test]
fn fixed_marker_and_a_scroll_bar_jump() {
    let d = tmp("fixbar");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 14, 80_000)); // 10 s
    r.frames(3);
    r.set_range(id, [6.0, 8.0, 0.0, 4000.0]);
    r.settle_sel(id, Selection::default().with_time(52_000, 56_000));
    let plot = r.plot(id);
    r.right_click(pos2(r.x_of(id, 52_000), plot.center().y));
    assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(52_000));
    let depth = r.a.history.depth();
    // The scroll bar's track near its left end: the view jumps towards the start.
    let bar = pos2(plot.left() + 3.0, plot.bottom() + 18.0 + 8.0);
    r.frame(vec![Event::PointerMoved(bar)]);
    r.press(bar, PointerButton::Primary, true);
    r.press(bar, PointerButton::Primary, false);
    r.frames(3);
    let [t0, ..] = r.range(id);
    assert!(t0 < 5.0, "jumped: {t0}");
    let moved = ((t0 - 6.0) * SR).round() as i64;
    let other = (56_000 + moved).max(0) as usize;
    let (s, e) = r.sel(id).time.unwrap();
    assert!(
        s == 52_000 || e == 52_000,
        "fixed marker kept its time: {s}..{e}"
    );
    let rode = if s == 52_000 { e } else { s };
    assert!(
        rode.abs_diff(other) <= 2,
        "the other rode the jump: {rode} vs {other}"
    );
    assert_eq!(
        r.a.views[&id].sono.fixed_marker(),
        Some(52_000),
        "still fixed after crossing"
    );
    assert_eq!(r.a.history.depth(), depth, "no Undo step");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 app level: the sonogram fixes one marker and its WF window locks the other: a pan in
/// either window moves nothing (and leaves both fixed).
#[test]
fn both_windows_fixed_nothing_moves() {
    let d = tmp("bothfix");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 15, 80_000));
    r.frames(3);
    r.set_range(id, [2.0, 4.0, 0.0, 4000.0]);
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(4);
    r.settle_sel(id, Selection::default().with_time(20_000, 24_000));
    r.raise(doc_window_id(id));
    let plot = r.plot(id);
    r.right_click(pos2(r.x_of(id, 20_000), plot.center().y));
    assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(20_000));
    r.a.views
        .get_mut(&id)
        .unwrap()
        .wave
        .as_mut()
        .unwrap()
        .set_locked(Some(24_000));
    r.frames(2);
    let want = Some((20_000, 24_000));
    let c = r.plot(id).center();
    r.wheel(c, PAN_TO_END, Modifiers::NONE);
    assert!(r.range(id)[0] > 2.1, "sonogram panned");
    assert_eq!(r.sel(id).time, want, "sonogram pan: nothing moves");
    // The WF window: zoom it in, then pan it.
    r.a.views
        .get_mut(&id)
        .unwrap()
        .wave
        .as_mut()
        .unwrap()
        .set_time_span((2.0, 4.0));
    r.raise(wave_window_id(id));
    let wc = r.content(wave_window_id(id)).center();
    let span0 = r.a.views[&id].wave.as_ref().unwrap().time_span();
    r.wheel(wc, PAN_TO_END, Modifiers::NONE);
    let span1 = r.a.views[&id].wave.as_ref().unwrap().time_span();
    assert_ne!(span0, span1, "WF panned: {span0:?} -> {span1:?}");
    assert_eq!(r.sel(id).time, want, "WF pan: nothing moves");
    assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(20_000));
    assert_eq!(
        r.a.views[&id].wave.as_ref().unwrap().locked_marker(),
        Some(24_000)
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 with a session: save → restore. The WF window's lock is restored (the sonogram's
/// fixed marker is a transient state: none after a restore, both ride a pan); the restored
/// lock still keeps its time during a sonogram pan and can be freed with a right click.
#[test]
fn session_restore_then_unfix() {
    let d = tmp("session");
    let mut r = Run::new();
    let path = wav(&d, "a.wav", 16, 80_000);
    let id = r.open(&path);
    r.frames(3);
    r.set_range(id, [2.0, 4.0, 0.0, 4000.0]);
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(4);
    r.settle_sel(id, Selection::default().with_time(20_000, 24_000));
    r.a.views
        .get_mut(&id)
        .unwrap()
        .wave
        .as_mut()
        .unwrap()
        .set_locked(Some(20_000));
    r.frames(2);
    let snap = r.a.session_snapshot();
    let choices = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    r.a.restore_session(snap, choices);
    r.pump("restore", |a| {
        a.graph.len() == 1 && a.views.values().all(|v| v.wave.is_some())
    });
    r.frames(6);
    let id = *r.a.graph.ids().last().unwrap();
    assert_eq!(r.sel(id).time, Some((20_000, 24_000)), "markers restored");
    assert!(r.a.views[&id].wave_open, "WF window restored");
    assert_eq!(
        r.a.views[&id].wave.as_ref().unwrap().locked_marker(),
        Some(20_000),
        "WF lock restored"
    );
    assert_eq!(r.a.views[&id].sono.fixed_marker(), None);
    // A sonogram pan: the restored lock keeps its time, the other rides.
    r.raise(doc_window_id(id));
    let [t_before, ..] = r.range(id);
    let c = r.plot(id).center();
    r.wheel(c, PAN_TO_END, Modifiers::NONE);
    let moved = (r.range(id)[0] - t_before) * SR;
    assert!(moved > 100.0, "panned: {moved}");
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(s, 20_000, "restored lock keeps its time");
    assert!(
        (e as f64 - 24_000.0 - moved).abs() <= 2.0,
        "the other rides: {e} vs {moved}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13: toggling Options ▸ Markers stay on screen mid-session takes effect at once: on →
/// ride, off → keep times, on again → ride from where they are; the setting is stored.
#[test]
fn toggle_the_setting_mid_session() {
    let d = tmp("toggle");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 17, 80_000));
    r.frames(3);
    r.set_range(id, [2.0, 4.0, 0.0, 4000.0]);
    r.settle_sel(id, Selection::default().with_time(20_000, 24_000));
    let c = r.plot(id).center();
    let pan = |r: &mut Run| {
        let t = r.range(id)[0];
        r.wheel(c, PAN_TO_END, Modifiers::NONE);
        (r.range(id)[0] - t) * SR
    };
    let m1 = pan(&mut r);
    let a = r.sel(id).time.unwrap();
    assert!((a.0 as f64 - 20_000.0 - m1).abs() <= 2.0, "on: rides");
    r.set_on_screen(false);
    assert!(!r.a.settings.markers_on_screen, "stored off");
    let m2 = pan(&mut r);
    assert!(m2 > 100.0);
    assert_eq!(r.sel(id).time.unwrap(), a, "off: keep their times");
    r.set_on_screen(true);
    assert!(r.a.settings.markers_on_screen, "stored on");
    let m3 = pan(&mut r);
    let b = r.sel(id).time.unwrap();
    assert!(
        (b.0 as f64 - a.0 as f64 - m3).abs() <= 2.0,
        "on again: rides from where they were: {b:?} {a:?} {m3}"
    );
    assert_eq!(b.1 - b.0, 4000);
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 + Undo: drag A (a step), pan (no step), drag B (a step). Undo → after the pan, before
/// B; Undo → before A; Redo twice → after B. Pans add no steps in between.
#[test]
fn undo_redo_after_pans_and_drags() {
    let d = tmp("undo");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 18, 80_000));
    r.frames(3);
    r.set_range(id, [2.0, 4.0, 0.0, 4000.0]);
    let orig = Selection::default().with_time(20_000, 24_000);
    r.settle_sel(id, orig);
    let (u0, _) = r.a.history.depth();
    // Markers are grabbed by their ▼ triangles in the top band.
    let y = r.plot(id).top() + 4.0;
    // Drag A: the end marker right.
    let xe = r.x_of(id, 24_000);
    r.drag(pos2(xe, y), pos2(xe + 60.0, y));
    let after_a = r.sel(id);
    assert_ne!(after_a, orig);
    assert_eq!(r.a.history.depth().0, u0 + 1, "drag A is a step");
    // Pan: no step.
    let c = r.plot(id).center();
    r.wheel(c, PAN_TO_END, Modifiers::NONE);
    let after_pan = r.sel(id);
    assert_ne!(after_pan, after_a, "the pan moved the markers");
    assert_eq!(r.a.history.depth().0, u0 + 1, "the pan is no step");
    // Drag B: the start marker left.
    let (s, _) = after_pan.time.unwrap();
    let xs = r.x_of(id, s);
    r.drag(pos2(xs, y), pos2(xs - 60.0, y));
    let after_b = r.sel(id);
    assert_ne!(after_b, after_pan);
    assert_eq!(r.a.history.depth().0, u0 + 2, "drag B is a step");
    r.undo();
    assert_eq!(r.sel(id), after_pan, "Undo B: the markers after the pan");
    r.undo();
    assert_eq!(r.sel(id), orig, "Undo A: the original markers");
    r.redo();
    r.redo();
    assert_eq!(r.sel(id), after_b, "Redo both");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 in the Harmonics window: its (q) sonogram's V markers ride a pan (dT kept) and a zoom
/// does not move them.
#[test]
fn harmonics_window_pan_moves_its_markers() {
    let d = tmp("harm");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 19, 80_000));
    r.frames(3);
    r.set_sel(
        id,
        Selection::default()
            .with_time(0, 80_000)
            .with_freq(1000.0, 2600.0),
    );
    r.a.handle_action(id, ViewAction::Harmonics);
    r.frames(4);
    r.pump("harmonics", |x| {
        x.harmonics.iter().all(|h| h.q.is_some() && !h.computing)
    });
    r.frames(6);
    let h_id = egui::Id::unique(("harmonics", r.a.harmonics[0].id));
    r.raise(h_id);
    let sr_q = r.a.harmonics[0].q.as_ref().unwrap().signal.info.sample_rate;
    let len_q = r.a.harmonics[0].q.as_ref().unwrap().signal.samples.len();
    let content = r.content(h_id);
    let p = pos2(content.center().x, content.top() + content.height() * 0.4);
    let range = |r: &Run| {
        r.a.harmonics[0]
            .session_state()
            .sono
            .and_then(|s| s.range)
            .expect("harmonics range")
    };
    let dur = len_q as f64 / sr_q;
    // Zoom in (Cmd + wheel) so that there is room to pan (a short (q) signal opens at SA's
    // scale, many times its duration).
    for _ in 0..20 {
        let [z0, z1, ..] = range(&r);
        if z1 - z0 < 0.4 * dur {
            break;
        }
        r.wheel(p, egui::vec2(0.0, 100.0), Modifiers::COMMAND);
    }
    let [z0, z1, ..] = range(&r);
    assert!(z1 - z0 < 0.8 * dur, "zoomed: {z0} {z1} of {dur}");
    // Markers in the middle of the view.
    let a = ((z0 + 0.4 * (z1 - z0)) * sr_q) as usize;
    let b = ((z0 + 0.6 * (z1 - z0)) * sr_q) as usize;
    let qs = Selection::default().with_time(a, b);
    r.a.harmonics[0].qsel = qs;
    r.frames(2);
    let depth = r.a.history.depth();
    // Zoom: no move.
    r.wheel(p, egui::vec2(0.0, 30.0), Modifiers::COMMAND);
    assert_eq!(r.a.harmonics[0].qsel, qs, "zoom does not move the markers");
    let [t0, ..] = range(&r);
    r.wheel(p, PAN_TO_END, Modifiers::NONE);
    let [t1, ..] = range(&r);
    let moved = (t1 - t0) * sr_q;
    assert!(moved > 2.0, "panned: {moved} samples");
    let (s, e) = r.a.harmonics[0].qsel.time.unwrap();
    assert_eq!(e - s, b - a, "dT kept");
    assert!(
        (s as f64 - a as f64 - moved).abs() <= 2.0,
        "rode the pan: {s} vs {a} + {moved}"
    );
    assert_eq!(r.a.history.depth(), depth, "no Undo step");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 / U-14 known issue: the cursor over the fixed (red) V line shows NotAllowed also with
/// Shift held, but a Shift + left drag that starts on it moves the fixed marker (the anchor
/// filter in `sonogram_view.rs` requires `!shift`, `markers::begin` grabs the line). Whatever
/// a press on the line does, the fixed marker must keep its time.
#[test]
fn shift_drag_on_the_fixed_line_keeps_it() {
    let d = tmp("shiftfix");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 20, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    r.settle_sel(id, Selection::default().with_time(4000, 8000));
    let plot = r.plot(id);
    let y = plot.center().y;
    let xf = r.x_of(id, 4000);
    r.right_click(pos2(xf, y));
    assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(4000));
    r.mods = Modifiers::SHIFT;
    r.drag(pos2(xf, y), pos2(xf - 80.0, y));
    r.mods = Modifiers::NONE;
    r.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
    r.frames(2);
    let (s, e) = r.sel(id).time.unwrap();
    assert!(
        s == 4000 || e == 4000,
        "the fixed marker must keep its time: {s}..{e}"
    );
    assert_eq!(
        r.a.views[&id].sono.fixed_marker(),
        Some(4000),
        "still fixed"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 / U-14: a right-drag (new H pair) that starts on the fixed V line: the cursor there is
/// NotAllowed, so the fixed marker must keep its time.
#[test]
fn right_drag_on_the_fixed_line_keeps_it() {
    let d = tmp("rdragfix");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 21, 16_000));
    r.frames(3);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    r.settle_sel(id, Selection::default().with_time(4000, 8000));
    let plot = r.plot(id);
    let y = plot.center().y;
    let xf = r.x_of(id, 4000);
    r.right_click(pos2(xf, y));
    assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(4000));
    r.drag_with(
        PointerButton::Secondary,
        pos2(xf, y),
        pos2(xf - 80.0, y - 60.0),
    );
    let (s, e) = r.sel(id).time.unwrap();
    assert!(
        s == 4000 || e == 4000,
        "the fixed marker must keep its time: {s}..{e}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 / U-5 in the WF window: the top band of the ▼ triangles between them moves both
/// markers (dT kept); on a triangle only that marker; outside them a new pair.
#[test]
fn wf_top_band_grabs() {
    let d = tmp("wfband");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 22, 16_000));
    r.frames(3);
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(4);
    r.settle_sel(id, Selection::default().with_time(4000, 8000));
    r.raise(wave_window_id(id));
    r.frames(2);
    let content = r.content(wave_window_id(id));
    // Markers at 25 % and 50 % of the whole signal: 37 % of the width lies between them.
    let (top, xa, xb) = wf_band_markers(&mut r, content, 0.375);
    let xm = (xa + xb) / 2.0;
    assert_eq!(r.hover(pos2(xm, top)), egui::CursorIcon::Grab);
    let during = r.drag_with(PointerButton::Primary, pos2(xm, top), pos2(xm + 60.0, top));
    assert!(
        during[1..].iter().all(|c| *c == egui::CursorIcon::Grabbing),
        "{during:?}"
    );
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(e - s, 4000, "both moved, dT kept");
    assert!(s > 4000, "moved right: {s}");
    // Outside the markers in the band: a new pair from the press point.
    let xo = content.left() + 0.1 * content.width();
    r.drag(pos2(xo, top), pos2(xo + 30.0, top));
    let (s2, e2) = r.sel(id).time.unwrap();
    assert!(e2 < s, "a new pair left of the old one: {s2}..{e2}");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 / U-8: a middle-drag pan in the sonogram's Waveform strip moves the shared markers
/// once (the strip shares the sonogram's time axis).
#[test]
fn waveform_strip_pan_moves_markers_once() {
    let d = tmp("strip");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 23, 80_000));
    r.frames(3);
    r.a.views
        .get_mut(&id)
        .unwrap()
        .sono
        .restore_session(&SonoState {
            range: Some([2.0, 4.0, 0.0, 4000.0]),
            show_waveform: true,
            ..Default::default()
        });
    r.frames(3);
    r.settle_sel(id, Selection::default().with_time(20_000, 24_000));
    let strip = r.a.views[&id].sono.last_wave_strip();
    assert!(strip.height() > 10.0, "strip shown: {strip:?}");
    let p = strip.center() + egui::vec2(-50.0, 0.0);
    let [t0, ..] = r.range(id);
    r.drag_with(PointerButton::Middle, p, p - egui::vec2(150.0, 0.0));
    let [t1, ..] = r.range(id);
    let moved = (t1 - t0) * SR;
    assert!(moved > 100.0, "panned: {moved}");
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(e - s, 4000);
    assert!(
        (s as f64 - 20_000.0 - moved).abs() <= 2.0,
        "moved once: {s} vs {moved}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 + session: a WF lock restored from a session, off screen, freed with a right click on
/// its red edge mark returns to the screen (as a lock made in this session does).
#[test]
fn restored_wf_lock_freed_off_screen_returns() {
    let d = tmp("wfrestore");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 24, 80_000));
    r.frames(3);
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(4);
    r.settle_sel(id, Selection::default().with_time(20_000, 32_000));
    r.a.views
        .get_mut(&id)
        .unwrap()
        .wave
        .as_mut()
        .unwrap()
        .set_locked(Some(20_000));
    r.frames(2);
    let snap = r.a.session_snapshot();
    let choices = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    r.a.restore_session(snap, choices);
    r.pump("restore", |a| {
        a.graph.len() == 1 && a.views.values().all(|v| v.wave.is_some())
    });
    r.frames(6);
    let id = *r.a.graph.ids().last().unwrap();
    assert_eq!(
        r.a.views[&id].wave.as_ref().unwrap().locked_marker(),
        Some(20_000)
    );
    // The WF view 3 .. 5 s: the locked marker (2.5 s) is off screen on the left.
    r.a.views
        .get_mut(&id)
        .unwrap()
        .wave
        .as_mut()
        .unwrap()
        .set_time_span((3.0, 5.0));
    r.raise(wave_window_id(id));
    r.frames(2);
    let content = r.content(wave_window_id(id));
    // The red edge mark is drawn in the band of the ▼ triangles at the top of the plot
    // (U-13: markers are grabbed there); search the upper half near the left edge.
    let mut edge = None;
    let mut y = content.top() + 1.0;
    'search: while y < content.center().y {
        let mut x = content.left() + 1.0;
        // Past the WF's Y scale (U-21), shown by default.
        while x < content.left() + crate::scales::AXIS_W + 40.0 {
            if r.hover(pos2(x, y)) == egui::CursorIcon::NotAllowed {
                edge = Some(pos2(x + 1.0, y));
                break 'search;
            }
            x += 1.0;
        }
        y += 2.0;
    }
    let edge = edge.expect("the red edge mark of the locked marker");
    r.right_click(edge);
    assert_eq!(r.a.views[&id].wave.as_ref().unwrap().locked_marker(), None);
    let (s, e) = r.sel(id).time.unwrap();
    assert!(
        s as f64 >= 3.0 * SR - 1.0,
        "the freed marker returned to the screen: {s}..{e}"
    );
    let _ = std::fs::remove_dir_all(&d);
}
