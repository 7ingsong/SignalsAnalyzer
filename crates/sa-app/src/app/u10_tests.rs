//! Workflow tests of the plot interaction (GitHub issue #6: U-2, U-4, U-5) on the whole
//! application in a headless egui context with synthetic pointer events.

use super::*;
use crate::loader::LoadSource;
use crate::sonogram_view::SonoState;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2};
use sa_analysis::{OpKind, Operation};
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);

/// A headless app with its own clock (double-clicks need time).
struct Run {
    a: SaApp,
    time: f64,
}

impl Run {
    fn new() -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, Default::default()),
            time: 0.0,
        }
    }

    /// One full frame of the app with `events` (no GPU).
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
        out.drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn button(&mut self, p: Pos2, pressed: bool) {
        self.frame(vec![Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        }]);
    }

    fn double_click(&mut self, p: Pos2) {
        // Far from earlier clicks (no triple click).
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for _ in 0..2 {
            self.button(p, true);
            self.button(p, false);
        }
        self.frames(3);
    }

    /// Left-drag from `p0` to `p1` in steps, then a pause (edits closer than
    /// `history::COALESCE_SECS` are one undo step).
    fn drag(&mut self, p0: Pos2, p1: Pos2) {
        self.frame(vec![Event::PointerMoved(p0)]);
        self.button(p0, true);
        for k in 1..=10 {
            let p = p0 + (p1 - p0) * (k as f32 / 10.0);
            self.frame(vec![Event::PointerMoved(p)]);
        }
        self.button(p1, false);
        self.frames(3);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
    }

    /// Run the job loop until `done` (60 s limit).
    fn pump(&mut self, what: &str, done: impl Fn(&SaApp) -> bool) {
        let t0 = Instant::now();
        loop {
            self.a.poll_jobs();
            if done(&self.a) && self.a.jobs.is_empty() {
                return;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(60),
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

    fn run_op(&mut self, parent: DocId, op: Operation) -> DocId {
        let n = self.a.graph.len();
        self.a.start_op(parent, op, OpenAs::Sonogram);
        self.pump("op", |a| a.graph.len() == n + 1);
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
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u10t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A QPSK recording from sa-gen: 8 kHz, `len` samples.
fn wav(d: &Path, name: &str, seed: u64, len: usize) -> PathBuf {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: 8000.0,
        carrier: 1800.0,
        baud: 1200.0,
        len,
        amp: 0.3,
        complex: false,
        seed,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 30.0, seed + 1);
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, &x, 8000.0, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

/// U-2 / M-1: a double-click in a sonogram plot clears the markers of **that** window only
/// (another document and a Spectrum window keep theirs); a second double-click in the same
/// window brings them back; a clear is one Undo step.
#[test]
fn double_click_in_a_plot_toggles_that_window() {
    let d = tmp("dbl");
    let mut r = Run::new();
    let a = r.open(&wav(&d, "a.wav", 1, 8000));
    let b = r.open(&wav(&d, "b.wav", 2, 8000));
    let sa = Selection::default()
        .with_time(1000, 3000)
        .with_freq(1000.0, 2500.0);
    let sb = Selection::default()
        .with_time(500, 900)
        .with_freq(300.0, 700.0);
    r.set_sel(a, sa);
    r.set_sel(b, sb);
    r.frames(4);
    // Both windows open maximized at the same place; b (opened last, focused) is on top.
    let ctx = r.a.ctx.clone();
    assert_eq!(r.a.mdi.top(&ctx), Some(doc_window_id(b)));
    let p = r.plot(b).center();
    assert!(p.x.is_finite(), "no plot of b");
    r.double_click(p);
    let (hit, s_hit, other, s_other) = (b, sb, a, sa);
    assert_eq!(
        r.sel(hit),
        Selection::default(),
        "the window on top cleared"
    );
    assert_eq!(r.sel(other), s_other, "the other window untouched");
    // A second double-click in the same window brings its markers back.
    r.double_click(p);
    assert_eq!(r.sel(hit), s_hit);
    assert_eq!(r.sel(other), s_other);
    // Cleared again; one Undo brings them back.
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.double_click(p);
    assert_eq!(r.sel(hit), Selection::default());
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(2);
    let ctx = r.a.ctx.clone();
    r.a.run_command(&ctx, Command::Undo);
    r.frames(2);
    assert_eq!((r.sel(a), r.sel(b)), (sa, sb));
    // A Spectrum window (on top now): a double-click toggles its Fl/Fu only.
    r.a.open_spectrum(a);
    r.a.spectra
        .last_mut()
        .unwrap()
        .set_markers(Some((1500.0, 2000.0)));
    r.frames(2);
    r.pump("spectrum", |a| {
        a.spectra.last().is_some_and(|s| !s.computing)
    });
    r.frames(4);
    let q = r.a.spectra.last().unwrap().last_plot().center();
    assert!(q.x.is_finite(), "no Spectrum plot");
    r.double_click(q);
    assert_eq!(r.a.spectra.last().unwrap().markers(), None);
    assert_eq!((r.sel(a), r.sel(b)), (sa, sb), "documents untouched");
    r.double_click(q);
    assert_eq!(
        r.a.spectra.last().unwrap().markers(),
        Some((1500.0, 2000.0))
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// U-5 / U-10: on the time scale a drag between the V markers moves both (width kept), on a
/// marker moves only it, elsewhere makes a new pair; a double-click on the scale gives the
/// full view. Undo restores the markers.
#[test]
fn drag_on_the_time_scale() {
    let d = tmp("scale");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 3, 16_000));
    r.frames(4);
    // The whole record in view (2 s).
    r.a.views
        .get_mut(&id)
        .unwrap()
        .sono
        .restore_session(&SonoState {
            range: Some([0.0, 2.0, 0.0, 4000.0]),
            ..Default::default()
        });
    let orig = Selection::default()
        .with_time(4000, 8000)
        .with_freq(500.0, 900.0);
    r.set_sel(id, orig);
    r.frames(3);
    let plot = r.plot(id);
    let [t0, t1, ..] = r.range(id);
    let x_of =
        |s: usize| plot.left() + ((s as f64 / 8000.0 - t0) / (t1 - t0)) as f32 * plot.width();
    let y = plot.bottom() + 9.0;
    // Between: both move by the same amount.
    r.drag(pos2(x_of(6000), y), pos2(x_of(6000) + 100.0, y));
    let (s, e) = r.sel(id).time.unwrap();
    assert_eq!(e - s, 4000, "width kept");
    assert!(s > 4000 + 1000, "moved right: {s}");
    assert_eq!(r.sel(id).freq, orig.freq);
    // On the right marker: only it moves.
    let before = r.sel(id).time.unwrap();
    r.drag(pos2(x_of(before.1), y), pos2(x_of(before.1) + 60.0, y));
    let after = r.sel(id).time.unwrap();
    assert_eq!(after.0, before.0);
    assert!(after.1 > before.1);
    // Elsewhere (left of both): a new pair.
    r.drag(pos2(x_of(400), y), pos2(x_of(400) + 50.0, y));
    let (s, e) = r.sel(id).time.unwrap();
    assert!(s < 1000 && e < 3000 && e > s, "{s}..{e}");
    // Undo brings back the previous markers (each drag is one step).
    let ctx = r.a.ctx.clone();
    r.a.run_command(&ctx, Command::Undo);
    r.frames(2);
    assert_eq!(r.sel(id).time, Some(after));
    // Zoomed in, a double-click on the time scale shows the whole record and band.
    r.a.views
        .get_mut(&id)
        .unwrap()
        .sono
        .restore_session(&SonoState {
            range: Some([0.5, 0.7, 1000.0, 2000.0]),
            ..Default::default()
        });
    r.frames(2);
    r.double_click(pos2(plot.center().x, y));
    let [t0, t1, f0, f1] = r.range(id);
    assert!(
        t0 <= 0.0 && t1 >= 2.0 && f0 == 0.0 && f1 == 4000.0,
        "{t0} {t1} {f0} {f1}"
    );
    // The markers are not touched by a double-click on a scale.
    assert_eq!(r.sel(id).time, Some(after));
    let _ = std::fs::remove_dir_all(&d);
}

/// U-4: a derived window opens with the source's time span (same duration) and its band when
/// the operation keeps the frequencies; a shift keeps only the time span.
#[test]
fn derived_windows_keep_the_view() {
    let d = tmp("inherit");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 4, 16_000));
    r.frames(3);
    r.a.views
        .get_mut(&id)
        .unwrap()
        .sono
        .restore_session(&SonoState {
            range: Some([0.4, 0.9, 1000.0, 2600.0]),
            ..Default::default()
        });
    r.set_sel(id, Selection::default().with_freq(1200.0, 2400.0));
    r.frames(2);
    let filt = r.run_op(id, Operation::new(OpKind::Filter));
    r.frames(3);
    let [t0, t1, f0, f1] = r.range(filt);
    assert!(
        (t0 - 0.4).abs() < 1e-9 && (t1 - 0.9).abs() < 1e-9,
        "{t0} {t1}"
    );
    assert!(
        (f0 - 1000.0).abs() < 1e-6 && (f1 - 2600.0).abs() < 1e-6,
        "{f0} {f1}"
    );
    // Shift the band down: the frequencies move, the time span stays.
    let down = r.run_op(id, Operation::new(OpKind::ShiftDown));
    r.frames(3);
    let [t0, t1, f0, f1] = r.range(down);
    assert!(
        (t0 - 0.4).abs() < 1e-9 && (t1 - 0.9).abs() < 1e-9,
        "{t0} {t1}"
    );
    assert!(
        f0.abs() < 1e-9 && f1 > 2600.0,
        "frequency zoom not carried: {f0} {f1}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// U-10 / U-3 / U-5 through `nav_plot` on a real Spectrum window: pinch zooms X, scrolling
/// pans and stays inside the spectrum, a double-click on the frequency scale gives the full
/// view, and a drag on the scale (not the plot) makes / moves the Fl/Fu pair.
#[test]
fn spectrum_plot_navigation() {
    let d = tmp("spnav");
    let mut r = Run::new();
    let a = r.open(&wav(&d, "a.wav", 5, 16_000));
    // The document's window first (its focus would win over a Spectrum opened in the same
    // frame).
    r.frames(3);
    r.a.open_spectrum(a);
    r.frames(2);
    r.pump("spectrum", |a| {
        a.spectra
            .last()
            .is_some_and(|s| !s.computing && s.full_x().is_some())
    });
    r.frames(4);
    let sp = |r: &Run| {
        let s = r.a.spectra.last().unwrap();
        (s.full_x(), s.last_plot(), s.view_x())
    };
    let (full, plot, _) = sp(&r);
    let (full, width) = (full.unwrap(), full.unwrap().1 - full.unwrap().0);
    let near = |x: (f64, f64), y: (f64, f64)| {
        (x.0 - y.0).abs() < width * 1e-3 && (x.1 - y.1).abs() < width * 1e-3
    };
    assert!(plot.width() > 50.0, "{plot:?}");
    assert!(near(sp(&r).2, full), "starts full: {:?}", sp(&r).2);
    // Pinch in at the centre.
    r.frame(vec![Event::PointerMoved(plot.center())]);
    r.frame(vec![Event::Zoom(4.0)]);
    r.frames(3);
    let (_, _, v) = sp(&r);
    assert!(v.1 - v.0 < 0.5 * width, "zoomed in: {v:?}");
    let span = v.1 - v.0;
    // Scroll a long way both ways: the span stays, the view stays inside the spectrum.
    for dir in [-1.0f32, 1.0] {
        for _ in 0..20 {
            r.frame(vec![Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: egui::vec2(0.0, dir * 400.0),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: Modifiers::NONE,
            }]);
        }
        r.frames(20);
        let (_, _, v) = sp(&r);
        assert!((v.1 - v.0 - span).abs() < span * 1e-3, "span kept: {v:?}");
        assert!(
            v.0 >= full.0 - width * 1e-3 && v.1 <= full.1 + width * 1e-3,
            "inside: {v:?} {full:?}"
        );
        assert!(
            (v.0 - full.0).abs() < width * 1e-3 || (v.1 - full.1).abs() < width * 1e-3,
            "at an end: {v:?}"
        );
    }
    // A double-click on the frequency scale: the full view.
    let y = plot.bottom() + 8.0;
    r.double_click(pos2(plot.center().x, y));
    assert!(near(sp(&r).2, full), "full view: {:?}", sp(&r).2);
    // A drag on the scale makes a pair (the scale, not the plot, takes the press).
    let f_of = |x: f32| full.0 + f64::from((x - plot.left()) / plot.width()) * width;
    let (x0, x1) = (
        plot.left() + 0.3 * plot.width(),
        plot.left() + 0.5 * plot.width(),
    );
    r.drag(pos2(x0, y), pos2(x1, y));
    let (lo, hi) = r.a.spectra.last().unwrap().markers().expect("Fl/Fu");
    assert!(
        (lo - f_of(x0)).abs() < width * 0.02 && (hi - f_of(x1)).abs() < width * 0.02,
        "{lo} {hi}"
    );
    // Between the markers: both move, the width stays.
    let xm = (x0 + x1) / 2.0;
    r.drag(pos2(xm, y), pos2(xm + 0.1 * plot.width(), y));
    let (lo2, hi2) = r.a.spectra.last().unwrap().markers().unwrap();
    assert!(((hi2 - lo2) - (hi - lo)).abs() < width * 1e-6, "width kept");
    assert!(lo2 > lo + width * 0.05, "moved: {lo} → {lo2}");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-4: no inheritance on Redo (the result comes back under its own id, with its own view,
/// not the source's current one); a real resample keeps the source's time span.
#[test]
fn inheritance_only_for_new_results() {
    let d = tmp("redo");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 6, 16_000));
    r.frames(3);
    let zoom = |r: &mut Run, id: DocId, range: [f64; 4]| {
        r.a.views
            .get_mut(&id)
            .unwrap()
            .sono
            .restore_session(&SonoState {
                range: Some(range),
                ..Default::default()
            });
        r.frames(2);
    };
    zoom(&mut r, id, [0.4, 0.9, 0.0, 4000.0]);
    // A real resample to 11025 Hz (another sample rate, the same seconds).
    let mut op = Operation::new(OpKind::Resample);
    op.params.sr = Some(11_025.0);
    let rs = r.run_op(id, op);
    r.frames(3);
    let [t0, t1, ..] = r.range(rs);
    assert!(
        (t0 - 0.4).abs() < 1e-3 && (t1 - 0.9).abs() < 1e-3,
        "resampled: {t0} {t1}"
    );
    // Another view on the source, then Undo / Redo of the resample.
    zoom(&mut r, id, [1.0, 1.3, 0.0, 4000.0]);
    let ctx = r.a.ctx.clone();
    r.a.run_command(&ctx, Command::Undo);
    r.frames(2);
    assert!(!r.a.graph.contains(rs));
    r.a.run_command(&ctx, Command::Redo);
    r.pump("redo", |a| a.graph.contains(rs));
    r.frames(3);
    let [t0, t1, ..] = r.range(rs);
    assert!(
        (t0 - 1.0).abs() > 1e-3 || (t1 - 1.3).abs() > 1e-3,
        "Redo must not take over the source's view: {t0} {t1}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Stacking: two documents loaded before the first frame, the focused one (the last opened,
/// then an explicit focus on the other) ends on top, although every new window asks to be
/// raised in the same frame (egui keeps the relative order of the layers raised together).
#[test]
fn focused_document_ends_on_top() {
    let d = tmp("top");
    let mut r = Run::new();
    let a = r.open(&wav(&d, "a.wav", 7, 8000));
    let b = r.open(&wav(&d, "b.wav", 8, 8000));
    r.frames(4);
    let ctx = r.a.ctx.clone();
    assert_eq!(r.a.mdi.top(&ctx), Some(doc_window_id(b)));
    r.a.focus = Some(a);
    r.frames(3);
    assert_eq!(r.a.mdi.top(&ctx), Some(doc_window_id(a)));
    // Focus and an explicit raise (WF, `<==`) in the same frame: the explicit raise ends on
    // top, the focused document right under it (one z-order step, `mdi::ZOrder`).
    r.a.focus = Some(b);
    r.a.raise.push(doc_window_id(a));
    r.frames(3);
    assert_eq!(r.a.mdi.top(&ctx), Some(doc_window_id(a)));
    // The focus alone again.
    r.a.focus = Some(b);
    r.frames(3);
    assert_eq!(r.a.mdi.top(&ctx), Some(doc_window_id(b)));
    let _ = std::fs::remove_dir_all(&d);
}

/// Unmanaged windows (registered with `Mdi::note`, raised by egui itself when they open) end
/// on top of a maximized document and stay there: Signal info, a measurement result, the
/// User Guide. The stacking must not push the document back over them.
#[test]
fn unmanaged_windows_open_on_top() {
    let d = tmp("unmanaged");
    let mut r = Run::new();
    let a = r.open(&wav(&d, "a.wav", 9, 16_000));
    r.frames(4);
    let ctx = r.a.ctx.clone();
    assert_eq!(r.a.mdi.top(&ctx), Some(doc_window_id(a)));
    // Signal info.
    r.a.show_signal_info = true;
    r.frames(3);
    let info = Id::unique("signal_info_window");
    assert_eq!(r.a.mdi.top(&ctx), Some(info), "Signal info on top");
    r.frames(5);
    assert_eq!(r.a.mdi.top(&ctx), Some(info), "Signal info stays on top");
    r.a.show_signal_info = false;
    // The document again (a click on it), then a measurement result.
    r.a.focus = Some(a);
    r.frames(3);
    assert_eq!(r.a.mdi.top(&ctx), Some(doc_window_id(a)));
    let sig = r.a.graph.get(a).unwrap().signal.clone();
    let m = sa_analysis::measure::measure_freq(
        &sig,
        &Selection::default().with_time(1000, 9000),
        &sa_dsp::no_progress,
    )
    .unwrap();
    r.a.add_result(a, crate::results::ResultKind::Freq(m));
    let res = Id::unique(("result", r.a.results.last().unwrap().id));
    r.frames(3);
    assert_eq!(r.a.mdi.top(&ctx), Some(res), "measurement result on top");
    r.frames(5);
    assert_eq!(
        r.a.mdi.top(&ctx),
        Some(res),
        "measurement result stays on top"
    );
    r.a.results.clear();
    // The User Guide.
    r.a.focus = Some(a);
    r.frames(3);
    assert_eq!(r.a.mdi.top(&ctx), Some(doc_window_id(a)));
    r.a.run_command(&ctx, Command::UserGuide);
    r.frames(3);
    let guide = crate::help::window_id();
    assert_eq!(r.a.mdi.top(&ctx), Some(guide), "User Guide on top");
    r.frames(5);
    assert_eq!(r.a.mdi.top(&ctx), Some(guide), "User Guide stays on top");
    let _ = std::fs::remove_dir_all(&d);
}
