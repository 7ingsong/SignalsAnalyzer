//! Workflow tests of the Waveform strip under the sonogram (U-8, GitHub issue #6) on the whole
//! application in a headless egui context with synthetic pointer events (the harness of
//! `u10_tests`).

use super::*;
use crate::loader::LoadSource;
use crate::sonogram_view::SonoState;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2};
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);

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

    fn click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.button(p, true);
        self.button(p, false);
        self.frames(3);
    }

    fn double_click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for _ in 0..2 {
            self.button(p, true);
            self.button(p, false);
        }
        self.frames(3);
    }

    /// Left-drag from `p0` to `p1`, then a pause longer than the Undo coalescing.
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

    fn sel(&self, id: DocId) -> Selection {
        self.a.graph.get(id).unwrap().selection
    }

    fn set_sel(&mut self, id: DocId, s: Selection) {
        self.a.graph.get_mut(id).unwrap().selection = s;
    }

    fn sono(&self, id: DocId) -> &crate::sonogram_view::SonogramView {
        &self.a.views[&id].sono
    }

    fn sono_mut(&mut self, id: DocId) -> &mut crate::sonogram_view::SonogramView {
        &mut self.a.views.get_mut(&id).unwrap().sono
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u8-{tag}-{}", std::process::id()));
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

/// Open a 2 s record showing the whole of it; returns the document.
fn open_whole(r: &mut Run, d: &Path, seed: u64) -> DocId {
    let id = r.open(&wav(d, "a.wav", seed, 16_000));
    r.frames(3);
    r.sono_mut(id).restore_session(&SonoState {
        range: Some([0.0, 2.0, 0.0, 4000.0]),
        ..Default::default()
    });
    r.frames(3);
    id
}

/// U-8: the Waveform check box (off by default) shows the strip under the sonogram, on the
/// plot's X range, and the plot gives it the room; unticked, the strip is gone again.
#[test]
fn check_box_shows_the_strip() {
    let d = tmp("box");
    let mut r = Run::new();
    let id = open_whole(&mut r, &d, 1);
    assert!(!r.sono(id).show_waveform, "off by default");
    assert_eq!(r.sono(id).last_wave_strip(), egui::Rect::NOTHING);
    let plot0 = r.sono(id).last_plot();
    let cb = r.sono(id).last_wave_box();
    assert!(cb.is_positive(), "the check box is drawn: {cb:?}");
    r.click(cb.center());
    assert!(r.sono(id).show_waveform, "ticked");
    r.frames(3);
    let plot = r.sono(id).last_plot();
    let strip = r.sono(id).last_wave_strip();
    assert!(strip.is_positive(), "strip shown: {strip:?}");
    assert_eq!((strip.left(), strip.right()), (plot.left(), plot.right()));
    assert!(
        strip.top() >= plot.bottom(),
        "under the plot and its time scale"
    );
    assert!(
        (80.0..=120.0).contains(&strip.height()),
        "height {}",
        strip.height()
    );
    assert!(
        plot.height() < plot0.height() - 60.0,
        "the plot made room: {} → {}",
        plot0.height(),
        plot.height()
    );
    // Unticked: the plot takes the room back.
    let cb = r.sono(id).last_wave_box();
    r.click(cb.center());
    assert!(!r.sono(id).show_waveform);
    r.frames(3);
    assert!((r.sono(id).last_plot().height() - plot0.height()).abs() < 1.0);
    let _ = std::fs::remove_dir_all(&d);
}

/// U-8: a drag in the strip sets the V markers the sonogram uses (the document's selection;
/// a drag on the sonogram's time scale between them then moves both), a drag on a marker in
/// the strip moves only it, each drag is one Undo step; a double-click in the strip turns
/// the window's markers off and back on.
#[test]
fn drag_in_the_strip_sets_shared_v_markers() {
    let d = tmp("drag");
    let mut r = Run::new();
    let id = open_whole(&mut r, &d, 2);
    r.set_sel(id, Selection::default().with_freq(500.0, 900.0));
    r.sono_mut(id).show_waveform = true;
    r.frames(4);
    let strip = r.sono(id).last_wave_strip();
    let plot = r.sono(id).last_plot();
    let x_of = |s: usize| strip.left() + (s as f64 / 16_000.0) as f32 * strip.width();
    let y = strip.center().y;
    r.drag(pos2(x_of(4000), y), pos2(x_of(8000), y));
    let (s, e) = r.sel(id).time.expect("V markers set in the strip");
    let tol = 16_000 / strip.width() as usize + 2;
    assert!(
        s.abs_diff(4000) <= tol && e.abs_diff(8000) <= tol,
        "{s}..{e} (±{tol})"
    );
    assert_eq!(r.sel(id).freq, Some((500.0, 900.0)), "H markers kept");
    let first = (s, e);
    // The sonogram reads them: dragging between them on its time scale moves both.
    let ty = plot.bottom() + 9.0;
    r.drag(pos2(x_of(6000), ty), pos2(x_of(6000) + 80.0, ty));
    let (s2, e2) = r.sel(id).time.unwrap();
    assert_eq!(e2 - s2, e - s, "width kept");
    assert!(s2 > s + 500, "moved right: {s2}");
    // A drag on the right marker's ▼ triangle (top band of the sonogram) moves only it; the
    // strip has no triangles (U-13, checked at the end).
    let ty = plot.top() + 4.0;
    r.drag(pos2(x_of(e2), ty), pos2(x_of(e2) + 60.0, ty));
    let (s3, e3) = r.sel(id).time.unwrap();
    assert_eq!(s3, s2, "left marker stays");
    assert!(e3 > e2 + 300, "{e2} → {e3}");
    // One Undo per drag.
    let ctx = r.a.ctx.clone();
    r.a.run_command(&ctx, Command::Undo);
    r.frames(2);
    assert_eq!(r.sel(id).time, Some((s2, e2)));
    r.a.run_command(&ctx, Command::Undo);
    r.frames(2);
    assert_eq!(r.sel(id).time, Some(first));
    // Double-click in the strip: markers off, again: back on.
    r.double_click(pos2(strip.center().x, y));
    assert_eq!(r.sel(id), Selection::default());
    r.double_click(pos2(strip.center().x, y));
    assert_eq!(r.sel(id).time, Some(first));
    assert_eq!(r.sel(id).freq, Some((500.0, 900.0)));
    // U-13: in the strip a drag starting on a marker line sets a new pair from there.
    let b = first.1;
    r.drag(pos2(x_of(b), y), pos2(x_of(b) + 60.0, y));
    let (s4, e4) = r.sel(id).time.unwrap();
    assert!(s4.abs_diff(b) <= tol, "new pair starts at the press: {s4}");
    assert!(e4 > b + 300, "{e4}");
    let _ = std::fs::remove_dir_all(&d);
}

/// U-8 / U-10: the wheel over the strip pans and zooms the sonogram's time span.
#[test]
fn wheel_in_the_strip_moves_the_sonogram() {
    let d = tmp("wheel");
    let mut r = Run::new();
    let id = r.open(&wav(&d, "a.wav", 3, 16_000));
    r.frames(3);
    r.sono_mut(id).restore_session(&SonoState {
        range: Some([0.5, 1.0, 0.0, 4000.0]),
        show_waveform: true,
        ..Default::default()
    });
    r.frames(3);
    let strip = r.sono(id).last_wave_strip();
    r.frame(vec![Event::PointerMoved(strip.center())]);
    r.frame(vec![Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: egui::vec2(0.0, -200.0),
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Unknown,
        modifiers: Modifiers::NONE,
    }]);
    r.frames(20);
    let [t0, t1, ..] = r.sono(id).session_state().range.unwrap();
    assert!(t0 > 0.5 + 1e-3, "panned right: {t0}");
    assert!((t1 - t0 - 0.5).abs() < 1e-6, "span kept: {}", t1 - t0);
    r.frame(vec![Event::Zoom(2.0)]);
    r.frames(3);
    let [a, b, ..] = r.sono(id).session_state().range.unwrap();
    assert!(b - a < 0.3, "zoomed in: {}", b - a);
    let _ = std::fs::remove_dir_all(&d);
}

/// U-8: a session keeps the check box, the strip's height and the I/Q trace choice.
#[test]
fn session_round_trip_of_the_strip() {
    let d = tmp("session");
    let mut r = Run::new();
    let id = open_whole(&mut r, &d, 4);
    {
        let s = r.sono_mut(id);
        s.show_waveform = true;
        s.restore_session(&SonoState {
            show_waveform: true,
            waveform_h: Some(150.0),
            waveform_iq: Some(crate::sonogram_view::IqTrace::IandQ),
            ..Default::default()
        });
    }
    r.frames(3);
    assert!((r.sono(id).last_wave_strip().height() - 150.0).abs() < 0.5);
    let file = d.join("s.sasession");
    r.a.save_session(file.clone());
    r.pump("save", |_| file.exists());
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);

    let mut b = Run::new();
    b.a.open_session(file.clone());
    b.pump("restore", |a| a.graph.len() == 1);
    assert!(b.a.errors.is_empty(), "{:?}", b.a.errors);
    let id2 = *b.a.graph.ids().last().unwrap();
    let st = b.sono(id2).session_state();
    assert!(st.show_waveform, "check box restored");
    assert_eq!(st.waveform_h, Some(150.0));
    assert_eq!(st.waveform_iq, Some(crate::sonogram_view::IqTrace::IandQ));
    b.frames(3);
    assert!((b.sono(id2).last_wave_strip().height() - 150.0).abs() < 0.5);
    // Off is restored as off.
    b.sono_mut(id2).show_waveform = false;
    let file2 = d.join("s2.sasession");
    b.a.save_session(file2.clone());
    b.pump("save 2", |_| file2.exists());
    let mut c = Run::new();
    c.a.open_session(file2.clone());
    c.pump("restore 2", |a| a.graph.len() == 1);
    let id3 = *c.a.graph.ids().last().unwrap();
    assert!(!c.sono(id3).show_waveform);
    let _ = std::fs::remove_dir_all(&d);
}

/// U-1 (user request): the lower toolbar's Remove DC offset button runs the operation on the
/// window's document; the result opens as a new document with the mean removed.
#[test]
fn remove_dc_button_creates_the_result() {
    let d = tmp("dc");
    let mut r = Run::new();
    let id = open_whole(&mut r, &d, 5);
    let b = r.sono(id).last_dc_button();
    assert!(b.is_positive(), "the button is drawn: {b:?}");
    r.click(b.center());
    r.pump("remove dc", |a| a.graph.len() == 2);
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let res = *r.a.graph.ids().last().unwrap();
    let n = r.a.graph.get(res).unwrap();
    assert_eq!(n.op.name, "remove_dc");
    assert_eq!(n.parent, Some(id));
    let x = n.signal.samples.as_real().unwrap();
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / x.len() as f64;
    assert!(mean.abs() < 1e-6, "mean {mean}");
    let _ = std::fs::remove_dir_all(&d);
}
