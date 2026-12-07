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

/// U-2: a double-click in a sonogram plot clears the markers of every window (two documents
/// and a Spectrum window); the next one brings them back; Undo also restores markers.
#[test]
fn double_click_in_a_plot_clears_every_window() {
    let d = tmp("dbl");
    let mut r = Run::new();
    let a = r.open(&wav(&d, "a.wav", 1, 8000));
    let b = r.open(&wav(&d, "b.wav", 2, 8000));
    let sa = Selection::default()
        .with_time(1000, 3000)
        .with_freq(1000.0, 2500.0);
    let sb = Selection::default().with_time(500, 900);
    r.set_sel(a, sa);
    r.set_sel(b, sb);
    r.a.open_spectrum(a);
    r.a.spectra
        .last_mut()
        .unwrap()
        .set_markers(Some((1500.0, 2000.0)));
    r.frames(4);
    // The topmost window is the last opened one (b).
    let p = r.plot(b).center();
    assert!(p.x.is_finite(), "no plot of b");
    r.double_click(p);
    assert_eq!(r.sel(a), Selection::default());
    assert_eq!(r.sel(b), Selection::default());
    assert_eq!(r.a.spectra.last().unwrap().markers(), None);
    // No window has markers: the next double-click brings them back.
    r.double_click(p);
    assert_eq!(r.sel(a), sa);
    assert_eq!(r.sel(b), sb);
    assert_eq!(
        r.a.spectra.last().unwrap().markers(),
        Some((1500.0, 2000.0))
    );
    // Cleared again; Undo brings back the markers of a document (an undo step per window).
    r.double_click(p);
    assert_eq!(r.sel(b), Selection::default());
    r.frames(2);
    let ctx = r.a.ctx.clone();
    r.a.run_command(&ctx, Command::Undo);
    r.a.run_command(&ctx, Command::Undo);
    r.frames(2);
    assert_eq!((r.sel(a), r.sel(b)), (sa, sb));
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
