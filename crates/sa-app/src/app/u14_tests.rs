//! U-14 on the whole application (headless): the mouse cursor over a real Spectrum window's
//! plot and frequency scale (U-5 scale drags) follows the shared rule of `plot_cursor`.

use super::*;
use crate::loader::LoadSource;
use crate::sonogram_view::SonoState;
use egui::{CursorIcon, Event, Modifiers, PointerButton, Pos2, pos2};
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);

struct Run {
    a: SaApp,
    time: f64,
    /// Cursor requested by the last frame.
    cursor: CursorIcon,
}

impl Run {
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

    fn button(&mut self, p: Pos2, pressed: bool) {
        self.frame(vec![Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        }]);
    }

    /// The cursor with the pointer resting at `p`.
    fn hover(&mut self, p: Pos2) -> CursorIcon {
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
                t0.elapsed() < Duration::from_secs(60),
                "{what}: timed out; errors {:?}",
                self.a.errors
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

fn wav(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u14-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: 8000.0,
        carrier: 1800.0,
        baud: 1200.0,
        len: 16_000,
        amp: 0.3,
        complex: false,
        seed: 5,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 30.0, 6);
    let path = d.join("a.wav");
    sa_io::write_wav_file_meta(&path, &x, 8000.0, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

/// Spectrum: crosshair in the plot, resize on Fl/Fu (plot and scale), grab between them on
/// the scale and grabbing while that drag moves both.
#[test]
fn spectrum_cursor_in_the_plot_and_on_the_scale() {
    let path = wav("sp");
    let mut r = Run {
        a: SaApp::with_context(egui::Context::default(), None, Default::default()),
        time: 0.0,
        cursor: CursorIcon::Default,
    };
    let n = r.a.graph.len();
    r.a.start_load(path.clone(), LoadSource::Wav(ChannelSelection::LEFT));
    r.pump("open", |a| a.graph.len() == n + 1);
    let doc = *r.a.graph.ids().last().unwrap();
    r.frames(3);
    r.a.open_spectrum(doc);
    r.frames(2);
    r.pump("spectrum", |a| {
        a.spectra
            .last()
            .is_some_and(|s| !s.computing && s.full_x().is_some())
    });
    r.frames(4);
    let plot = r.a.spectra.last().unwrap().last_plot();
    assert!(plot.width() > 50.0, "{plot:?}");
    let y = plot.bottom() + 8.0;
    let (x0, x1) = (
        plot.left() + 0.3 * plot.width(),
        plot.left() + 0.5 * plot.width(),
    );
    assert_eq!(r.hover(plot.center()), CursorIcon::Crosshair, "plot");
    assert_eq!(r.hover(pos2(x0, y)), CursorIcon::ResizeHorizontal, "scale");
    // A pair from a drag on the scale.
    r.frame(vec![Event::PointerMoved(pos2(x0, y))]);
    r.button(pos2(x0, y), true);
    let mut during = Vec::new();
    for k in 1..=6 {
        r.frame(vec![Event::PointerMoved(pos2(
            x0 + (x1 - x0) * k as f32 / 6.0,
            y,
        ))]);
        during.push(r.cursor);
    }
    r.button(pos2(x1, y), false);
    r.frames(2);
    assert!(r.a.spectra.last().unwrap().markers().is_some());
    assert!(
        during[1..]
            .iter()
            .all(|c| *c == CursorIcon::ResizeHorizontal),
        "{during:?}"
    );
    let xm = (x0 + x1) / 2.0;
    assert_eq!(
        r.hover(pos2(xm, y)),
        CursorIcon::Grab,
        "between on the scale"
    );
    assert_eq!(
        r.hover(pos2(x1, y)),
        CursorIcon::ResizeHorizontal,
        "Fu on the scale"
    );
    // U-13: Fl / Fu are moved on the scale only; over a line in the plot a drag sets a
    // new pair.
    assert_eq!(
        r.hover(pos2(x1 + 2.0, plot.center().y)),
        CursorIcon::Crosshair,
        "Fu in the plot"
    );
    assert_eq!(
        r.hover(pos2(xm, plot.center().y)),
        CursorIcon::Crosshair,
        "between in the plot: a new pair"
    );
    // Dragging between the markers on the scale moves both: grabbing.
    r.frame(vec![Event::PointerMoved(pos2(xm, y))]);
    r.button(pos2(xm, y), true);
    let mut during = Vec::new();
    for k in 1..=5 {
        r.frame(vec![Event::PointerMoved(pos2(xm + 8.0 * k as f32, y))]);
        during.push(r.cursor);
    }
    r.button(pos2(xm + 40.0, y), false);
    assert!(
        during[1..].iter().all(|c| *c == CursorIcon::Grabbing),
        "{during:?}"
    );
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// Sonogram (U-5 / U-13 bands): grab in the top band between the V markers and grabbing while
/// moving both; NotAllowed on the fixed (red) marker; crosshair in the plot; ResizeVertical
/// on an H marker.
#[test]
fn sonogram_top_band_and_fixed_marker_cursor() {
    let path = wav("sono");
    let mut r = Run {
        a: SaApp::with_context(egui::Context::default(), None, Default::default()),
        time: 0.0,
        cursor: CursorIcon::Default,
    };
    let n = r.a.graph.len();
    r.a.start_load(path.clone(), LoadSource::Wav(ChannelSelection::LEFT));
    r.pump("open", |a| a.graph.len() == n + 1);
    let id = *r.a.graph.ids().last().unwrap();
    r.frames(3);
    r.a.views
        .get_mut(&id)
        .unwrap()
        .sono
        .restore_session(&SonoState {
            range: Some([0.0, 2.0, 0.0, 4000.0]),
            ..Default::default()
        });
    r.a.graph.get_mut(id).unwrap().selection = Selection::default()
        .with_time(4000, 8000)
        .with_freq(1000.0, 2000.0);
    r.frames(3);
    let plot = r.a.views[&id].sono.last_plot();
    let x_of = |s: usize| plot.left() + (s as f64 / 8000.0 / 2.0) as f32 * plot.width();
    let y_of = |f: f64| plot.bottom() - (f / 4000.0) as f32 * plot.height();
    let top = plot.top() + 4.0;
    assert_eq!(r.hover(pos2(x_of(6000), top)), CursorIcon::Grab, "top band");
    assert_eq!(
        r.hover(pos2(x_of(6000), y_of(500.0))),
        CursorIcon::Crosshair,
        "plot"
    );
    // U-13: a marker line in the plot is not a grab (crosshair); its triangle is.
    assert_eq!(
        r.hover(pos2(x_of(6000), y_of(2000.0))),
        CursorIcon::Crosshair,
        "H line in the plot"
    );
    assert_eq!(
        r.hover(pos2(x_of(8000), y_of(500.0))),
        CursorIcon::Crosshair,
        "V line in the plot"
    );
    assert_eq!(
        r.hover(pos2(plot.left() + 4.0, y_of(2000.0))),
        CursorIcon::ResizeVertical,
        "H triangle"
    );
    assert_eq!(
        r.hover(pos2(x_of(8000), top)),
        CursorIcon::ResizeHorizontal,
        "V triangle"
    );
    assert_eq!(
        r.hover(pos2(plot.right() - 4.0, y_of(1500.0))),
        CursorIcon::Grab,
        "right band between the H markers"
    );
    // A band outside its triangles and outside its pair is the plain plot (crosshair).
    assert_eq!(
        r.hover(pos2(x_of(12_000), top)),
        CursorIcon::Crosshair,
        "top band outside the V triangles"
    );
    assert_eq!(
        r.hover(pos2(plot.left() + 4.0, y_of(3000.0))),
        CursorIcon::Crosshair,
        "left band outside the H triangles"
    );
    assert_eq!(
        r.hover(pos2(plot.right() - 4.0, y_of(500.0))),
        CursorIcon::Crosshair,
        "right band outside the H triangles"
    );
    assert_eq!(
        r.hover(pos2(plot.right() - 4.0, y_of(2000.0))),
        CursorIcon::ResizeVertical,
        "H triangle in the right band"
    );
    // Drag in the top band: grabbing, both move.
    let p0 = pos2(x_of(6000), top);
    r.frame(vec![Event::PointerMoved(p0)]);
    r.button(p0, true);
    let mut during = Vec::new();
    for k in 1..=5 {
        r.frame(vec![Event::PointerMoved(
            p0 + egui::vec2(12.0 * k as f32, 0.0),
        )]);
        during.push(r.cursor);
    }
    r.button(p0 + egui::vec2(60.0, 0.0), false);
    r.frames(2);
    assert!(
        during[1..].iter().all(|c| *c == CursorIcon::Grabbing),
        "{during:?}"
    );
    let (s, e) = r.a.graph.get(id).unwrap().selection.time.unwrap();
    assert_eq!(e - s, 4000, "both moved");
    // Fix the left marker (right click on it): NotAllowed there, resize on the other.
    let xs = x_of(s);
    r.time += 1.0;
    r.frame(vec![Event::PointerMoved(pos2(xs, y_of(500.0)))]);
    for pressed in [true, false] {
        r.frame(vec![Event::PointerButton {
            pos: pos2(xs, y_of(500.0)),
            button: PointerButton::Secondary,
            pressed,
            modifiers: Modifiers::NONE,
        }]);
    }
    r.frames(2);
    assert_eq!(r.a.views[&id].sono.fixed_marker(), Some(s));
    assert_eq!(
        r.hover(pos2(xs + 1.0, top)),
        CursorIcon::NotAllowed,
        "fixed marker's triangle"
    );
    assert_eq!(
        r.hover(pos2(xs + 1.0, y_of(500.0))),
        CursorIcon::Crosshair,
        "fixed marker's line in the plot"
    );
    assert_eq!(
        r.hover(pos2(x_of(e), top)),
        CursorIcon::ResizeHorizontal,
        "the other marker's triangle"
    );
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
