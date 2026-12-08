//! Tester's golden / workflow / edge-case tests of U-17 (GitHub issue #8): the Spectrum icon of
//! the sonogram's lower toolbar and the Spectrum window's Fl/Fu, Zoom to H and peak list
//! following the source's H markers (one way), on the whole application in a headless egui
//! context with synthetic pointer events.

use super::*;
use crate::loader::LoadSource;
use crate::sonogram_view::SonoState;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2};
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);
const SR: f64 = 8000.0;
const N: usize = 16_000;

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

    fn button(&mut self, p: Pos2, button: PointerButton, pressed: bool) {
        self.frame(vec![Event::PointerButton {
            pos: p,
            button,
            pressed,
            modifiers: Modifiers::NONE,
        }]);
    }

    fn click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.button(p, PointerButton::Primary, true);
        self.button(p, PointerButton::Primary, false);
        self.frames(3);
    }

    /// Left-drag from `p0` to `p1` in 10 steps; `mid` runs after every step (the H markers
    /// are moving). One Undo step per drag (a pause follows).
    fn drag_watch(&mut self, p0: Pos2, p1: Pos2, mut mid: impl FnMut(&mut Run)) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p0)]);
        self.button(p0, PointerButton::Primary, true);
        for k in 1..=10 {
            let p = p0 + (p1 - p0) * (k as f32 / 10.0);
            self.frame(vec![Event::PointerMoved(p)]);
            mid(self);
        }
        self.button(p1, PointerButton::Primary, false);
        self.frames(3);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
    }

    fn drag(&mut self, p0: Pos2, p1: Pos2) {
        self.drag_watch(p0, p1, |_| {});
    }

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

    /// Frames and job polls until every Spectrum window is settled (re-picks included).
    fn settle(&mut self) {
        for _ in 0..400 {
            self.frames(1);
            self.a.poll_jobs();
            if self.a.jobs.is_empty() && self.a.spectra.iter().all(|s| s.is_settled()) {
                self.frames(2);
                self.a.poll_jobs();
                if self.a.jobs.is_empty() && self.a.spectra.iter().all(|s| s.is_settled()) {
                    return;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("spectra did not settle; errors {:?}", self.a.errors);
    }

    fn open_with(&mut self, path: &Path, ch: ChannelSelection) -> DocId {
        let n = self.a.graph.len();
        self.a.start_load(path.to_path_buf(), LoadSource::Wav(ch));
        self.pump("open", |a| a.graph.len() == n + 1);
        let id = *self.a.graph.ids().last().unwrap();
        self.frames(3);
        id
    }

    fn sel(&self, id: DocId) -> Selection {
        self.a.graph.get(id).unwrap().selection
    }

    /// Markers set and committed (one Undo step, no pending edit).
    fn settle_sel(&mut self, id: DocId, s: Selection) {
        self.a.graph.get_mut(id).unwrap().selection = s;
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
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
        self.frames(3);
    }

    fn range(&self, id: DocId) -> [f64; 4] {
        self.a.views[&id].sono.session_state().range.unwrap()
    }

    fn plot(&self, id: DocId) -> egui::Rect {
        self.a.views[&id].sono.last_plot()
    }

    fn y_of(&self, id: DocId, f: f64) -> f32 {
        let plot = self.plot(id);
        let [_, _, lo, hi] = self.range(id);
        plot.top() + ((hi - f) / (hi - lo)) as f32 * plot.height()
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

    fn raise_doc(&mut self, id: DocId) {
        self.raise(doc_window_id(id));
    }

    fn raise_spectrum(&mut self, k: usize) {
        let w = self.a.spectra[k].id;
        self.raise(egui::Id::unique(("spectrum", w)));
    }

    fn spectrum_of(&self, doc: DocId) -> Vec<&SpectrumWin> {
        self.a.spectra.iter().filter(|s| s.doc == doc).collect()
    }

    /// Open a Spectrum window of `id` (as Tools ▸ Spectrum) and wait for its result.
    fn open_spectrum(&mut self, id: DocId) -> usize {
        self.a.handle_action(id, ViewAction::Spectrum);
        self.frames(2);
        self.settle();
        self.a.spectra.len() - 1
    }

    fn undo(&mut self) {
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, Command::Undo);
        self.frames(3);
    }

    fn redo(&mut self) {
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, Command::Redo);
        self.frames(3);
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u17t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Real WAV: tones at 1000 Hz and 1500 Hz (equal amplitude) plus white noise at `snr` dB.
fn two_tones(d: &Path, name: &str, snr: f64, seed: u64) -> PathBuf {
    let x = sa_gen::multitone(SR, N, &[(1000.0, 0.3, 0.0), (1500.0, 0.3, 0.7)]);
    let x = sa_gen::add_awgn(&x, snr, seed);
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

/// Stereo I/Q WAV: complex tones at −1000 Hz and +1500 Hz plus noise.
fn iq_tones(d: &Path) -> PathBuf {
    let a = sa_gen::complex_tone(SR, N, -1000.0, 0.3);
    let b = sa_gen::complex_tone(SR, N, 1500.0, 0.3);
    let (a, b) = (a.as_complex().unwrap(), b.as_complex().unwrap());
    let x: sa_core::Samples = a
        .iter()
        .zip(b.iter())
        .map(|(p, q)| p + q)
        .collect::<Vec<_>>()
        .into();
    let x = sa_gen::add_awgn(&x, 30.0, 11);
    let path = d.join("iq.wav");
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

fn open_real(r: &mut Run, d: &Path, name: &str, seed: u64) -> DocId {
    let id = r.open_with(&two_tones(d, name, 30.0, seed), ChannelSelection::LEFT);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    id
}

fn has_peak(sp: &SpectrumWin, f: f64, tol: f64) -> bool {
    sp.peaks().iter().any(|p| (p.freq - f).abs() <= tol)
}

fn df(sp: &SpectrumWin) -> f64 {
    sp.result().expect("a spectrum result").df
}

/// Golden (U-17 b): two tones at 1000 / 1500 Hz at several SNRs. With H over both, both are
/// listed; H moved to cover only 1500 Hz: the re-picked list has 1500 Hz (within one bin) and
/// nothing near 1000 Hz, without a new FFT; H moved to cover only 1000 Hz: the reverse.
#[test]
fn golden_peaks_follow_h_band() {
    let d = tmp("golden");
    for (k, snr) in [40.0, 20.0, 10.0].into_iter().enumerate() {
        let mut r = Run::new();
        let id = r.open_with(
            &two_tones(&d, &format!("t{k}.wav"), snr, 100 + k as u64),
            ChannelSelection::LEFT,
        );
        r.settle_sel(id, Selection::default().with_freq(600.0, 1900.0));
        let w = r.open_spectrum(id);
        let sp = &r.a.spectra[w];
        let bin = df(sp);
        assert!(bin > 0.0 && bin < 20.0, "bin {bin}");
        assert!(has_peak(sp, 1000.0, bin), "snr {snr}: 1000 Hz listed");
        assert!(has_peak(sp, 1500.0, bin), "snr {snr}: 1500 Hz listed");
        let request = sp.request;

        r.settle_sel(id, r.sel(id).with_freq(1300.0, 1700.0));
        r.settle();
        let sp = &r.a.spectra[w];
        assert_eq!(sp.request, request, "snr {snr}: no new FFT");
        assert_eq!(sp.peaks_band(), Some((1300.0, 1700.0)));
        assert_eq!(sp.markers(), Some((1300.0, 1700.0)));
        let best = sp
            .peaks()
            .iter()
            .map(|p| (p.freq - 1500.0).abs())
            .fold(f64::INFINITY, f64::min);
        eprintln!("U-17 golden snr {snr} dB: bin {bin:.4} Hz, |peak-1500| = {best:.4} Hz");
        assert!(best <= bin, "snr {snr}: 1500 Hz within a bin: {best}");
        assert!(
            !has_peak(sp, 1000.0, 50.0),
            "snr {snr}: 1000 Hz must not be listed: {:?}",
            sp.peaks().iter().map(|p| p.freq).collect::<Vec<_>>()
        );
        for p in sp.peaks() {
            assert!((1300.0..=1700.0).contains(&p.freq), "outside: {}", p.freq);
        }

        r.settle_sel(id, r.sel(id).with_freq(900.0, 1100.0));
        r.settle();
        let sp = &r.a.spectra[w];
        assert_eq!(sp.request, request, "snr {snr}: still no new FFT");
        let best = sp
            .peaks()
            .iter()
            .map(|p| (p.freq - 1000.0).abs())
            .fold(f64::INFINITY, f64::min);
        eprintln!("U-17 golden snr {snr} dB: |peak-1000| = {best:.4} Hz");
        assert!(best <= bin, "snr {snr}: 1000 Hz within a bin: {best}");
        assert!(!has_peak(sp, 1500.0, 50.0), "snr {snr}: 1500 Hz not listed");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Golden on an I/Q document (two-sided axis): tones at −1000 and +1500 Hz. Fl/Fu take a
/// negative H pair unchanged, the peaks follow it.
#[test]
fn iq_negative_h_band() {
    let d = tmp("iq");
    let mut r = Run::new();
    let id = r.open_with(&iq_tones(&d), ChannelSelection::IQ);
    assert!(
        r.a.graph
            .get(id)
            .unwrap()
            .signal
            .samples
            .as_complex()
            .is_some()
    );
    r.settle_sel(id, Selection::default().with_freq(-1300.0, -700.0));
    let w = r.open_spectrum(id);
    let sp = &r.a.spectra[w];
    let (f0, f1) = sp.full_x().unwrap();
    assert!(f0 < -3000.0 && f1 > 3000.0, "two-sided: {f0} {f1}");
    assert_eq!(sp.markers(), Some((-1300.0, -700.0)), "Fl/Fu = negative H");
    let bin = df(sp);
    assert!(has_peak(sp, -1000.0, bin), "−1000 Hz listed");
    assert!(!has_peak(sp, 1500.0, 50.0));
    let request = sp.request;
    // Across 0 Hz to the positive tone.
    r.settle_sel(id, r.sel(id).with_freq(1200.0, 1800.0));
    r.settle();
    let sp = &r.a.spectra[w];
    assert_eq!(sp.markers(), Some((1200.0, 1800.0)));
    assert_eq!(sp.request, request);
    assert!(has_peak(sp, 1500.0, bin), "+1500 Hz listed");
    assert!(!has_peak(sp, -1000.0, 50.0), "−1000 Hz not listed");
    // A band spanning 0 Hz with both ends negative/positive.
    r.settle_sel(id, r.sel(id).with_freq(-1100.0, 1600.0));
    r.settle();
    let sp = &r.a.spectra[w];
    assert_eq!(sp.markers(), Some((-1100.0, 1600.0)));
    assert!(has_peak(sp, -1000.0, bin) && has_peak(sp, 1500.0, bin));
    let _ = std::fs::remove_dir_all(&d);
}

/// The lower toolbar's Spectrum icon opens the same window as Tools ▸ Spectrum (same
/// document, V range and H band → Fl/Fu, same title), and a spectrum opened without V markers
/// covers the whole signal.
#[test]
fn icon_matches_tools_menu() {
    let d = tmp("icon");
    let mut r = Run::new();
    let id = open_real(&mut r, &d, "a.wav", 1);
    let s = Selection::default()
        .with_time(2000, 12_000)
        .with_freq(1100.0, 1700.0);
    r.settle_sel(id, s);
    r.raise_doc(id);
    let b = r.a.views[&id].sono.last_spectrum_button();
    assert!(b.is_positive(), "icon drawn: {b:?}");
    let dc = r.a.views[&id].sono.last_dc_button();
    assert!(
        (b.center().y - dc.center().y).abs() < 40.0,
        "icon in the lower toolbar row: {b:?} vs DC {dc:?}"
    );
    r.click(b.center());
    assert_eq!(r.a.spectra.len(), 1, "icon opened a Spectrum window");
    r.a.handle_action(id, ViewAction::Spectrum);
    r.frames(2);
    assert_eq!(r.a.spectra.len(), 2);
    let (x, y) = (&r.a.spectra[0], &r.a.spectra[1]);
    assert_eq!(x.doc, y.doc);
    assert_eq!(x.title, y.title);
    assert_eq!(x.markers(), Some((1100.0, 1700.0)));
    assert_eq!(x.markers(), y.markers());
    assert_eq!(x.h_band(), y.h_band());
    r.settle();
    let (x, y) = (&r.a.spectra[0], &r.a.spectra[1]);
    assert_eq!(x.full_x(), y.full_x(), "same spectrum");
    // The doc's markers untouched by opening.
    assert_eq!(r.sel(id), s);
    let _ = std::fs::remove_dir_all(&d);
}

/// H changes made with the mouse in the sonogram: the ▶ triangle of the upper H marker, a
/// drag on the frequency scale (both markers), a new selection rectangle; each moves Fl/Fu
/// (also when Fl/Fu were moved locally before), Undo / Redo of these drags too.
#[test]
fn mouse_h_changes_move_fl_fu() {
    let d = tmp("mouse");
    let mut r = Run::new();
    let id = open_real(&mut r, &d, "a.wav", 2);
    let orig = Selection::default()
        .with_time(4000, 8000)
        .with_freq(1000.0, 2000.0);
    r.settle_sel(id, orig);
    let w = r.open_spectrum(id);
    assert_eq!(r.a.spectra[w].markers(), Some((1000.0, 2000.0)));
    r.raise_doc(id);
    let plot = r.plot(id);

    // ▶ triangle of the upper H marker (left band): only it moves; Fl/Fu follow, also
    // while dragging.
    r.a.spectra[w].set_markers(Some((1200.0, 1300.0)));
    let xl = plot.left() + 4.0;
    let y = r.y_of(id, 2000.0);
    let mut during = Vec::new();
    let mut repicks_while_moving = 0;
    r.drag_watch(pos2(xl, y), pos2(xl, y - 60.0), |r| {
        during.push((r.sel(id).freq, r.a.spectra[w].markers()));
        repicks_while_moving +=
            r.a.jobs
                .iter()
                .filter(|j| j.label == "Spectrum peaks")
                .count();
    });
    assert_eq!(
        repicks_while_moving, 0,
        "no peak re-pick while the H markers move"
    );
    let h1 = r.sel(id).freq.unwrap();
    assert_eq!(h1.0, 1000.0, "lower H untouched");
    assert!(h1.1 > 2100.0, "upper H moved: {h1:?}");
    assert_eq!(r.a.spectra[w].markers(), Some(h1), "Fl/Fu = H after ▶ drag");
    // While dragging Fl/Fu lag by at most one frame.
    let lagged = during
        .windows(2)
        .filter(|p| p[1].1 != p[1].0 && p[1].1 != p[0].0)
        .count();
    assert_eq!(lagged, 0, "Fl/Fu follow the drag: {during:?}");

    // Frequency scale between the H markers: both move (width kept).
    r.a.spectra[w].set_markers(Some((1200.0, 1300.0)));
    let xs = plot.left() - 20.0;
    let ym = r.y_of(id, (h1.0 + h1.1) / 2.0);
    r.drag(pos2(xs, ym), pos2(xs, ym - 40.0));
    let h2 = r.sel(id).freq.unwrap();
    assert!(h2.0 > h1.0 + 10.0, "scale drag moved H: {h1:?} -> {h2:?}");
    assert!(((h2.1 - h2.0) - (h1.1 - h1.0)).abs() < 1e-6);
    assert_eq!(
        r.a.spectra[w].markers(),
        Some(h2),
        "Fl/Fu = H after scale drag"
    );

    // A new selection rectangle in the plot.
    let p0 = pos2(r.x_of(id, 3000), r.y_of(id, 3000.0));
    let p1 = pos2(r.x_of(id, 9000), r.y_of(id, 2500.0));
    r.drag(p0, p1);
    let h3 = r.sel(id).freq.unwrap();
    assert!(
        (h3.0 - 2500.0).abs() < 40.0 && (h3.1 - 3000.0).abs() < 40.0,
        "new rectangle: {h3:?}"
    );
    assert_eq!(r.a.spectra[w].markers(), Some(h3), "Fl/Fu = new rectangle");

    // Undo / Redo of the mouse drags.
    r.undo();
    assert_eq!(r.sel(id).freq, Some(h2));
    assert_eq!(r.a.spectra[w].markers(), Some(h2), "Undo");
    r.undo();
    assert_eq!(r.sel(id).freq, Some(h1));
    assert_eq!(r.a.spectra[w].markers(), Some(h1), "Undo 2");
    r.redo();
    assert_eq!(r.a.spectra[w].markers(), Some(h2), "Redo");
    // After all that the peaks follow the latest H.
    r.settle();
    assert_eq!(r.a.spectra[w].peaks_band(), Some(h2));
    assert_eq!(r.a.spectra[w].h_band(), Some(h2));
    let _ = std::fs::remove_dir_all(&d);
}

/// One way: Fl/Fu set by a mouse drag in the Spectrum plot (and by its frequency scale)
/// never move the H markers and make no Undo step; they stay until the next H change.
#[test]
fn spectrum_drag_never_moves_h() {
    let d = tmp("oneway");
    let mut r = Run::new();
    let id = open_real(&mut r, &d, "a.wav", 3);
    let s = Selection::default().with_freq(800.0, 1800.0);
    r.settle_sel(id, s);
    let w = r.open_spectrum(id);
    r.raise_spectrum(w);
    r.frames(3);
    let depth = r.a.history.depth();
    let plot = r.a.spectra[w].last_plot();
    let v = r.a.spectra[w].view_x();
    let x_of = |f: f64| plot.left() + ((f - v.0) / (v.1 - v.0)) as f32 * plot.width();
    // A new Fl/Fu pair by a left-drag in the plot.
    r.drag(
        pos2(x_of(1100.0), plot.center().y),
        pos2(x_of(1300.0), plot.center().y),
    );
    let m = r.a.spectra[w].markers().unwrap();
    assert!(
        (m.0 - 1100.0).abs() < 30.0 && (m.1 - 1300.0).abs() < 30.0,
        "Fl/Fu by drag: {m:?}"
    );
    assert_eq!(r.sel(id), s, "H untouched by a Spectrum drag");
    assert_eq!(r.a.history.depth(), depth, "no Undo step");
    // Many frames later still kept.
    r.frames(10);
    r.settle();
    assert_eq!(r.a.spectra[w].markers(), Some(m));
    assert_eq!(r.sel(id), s);
    // The peak list stays on the H band (Fl/Fu are not the H band).
    assert_eq!(r.a.spectra[w].peaks_band(), Some((800.0, 1800.0)));
    // A scale drag between Fl/Fu in the Spectrum.
    let y = plot.bottom() + 8.0;
    let xm = x_of((m.0 + m.1) / 2.0);
    r.drag(pos2(xm, y), pos2(xm + 40.0, y));
    let m2 = r.a.spectra[w].markers().unwrap();
    assert!(m2.0 > m.0 + 1.0, "scale drag: {m:?} -> {m2:?}");
    assert_eq!(r.sel(id), s, "H untouched by the Spectrum scale drag");
    // The next H change wins.
    r.settle_sel(id, s.with_freq(900.0, 1900.0));
    assert_eq!(r.a.spectra[w].markers(), Some((900.0, 1900.0)));
    let _ = std::fs::remove_dir_all(&d);
}

/// A Fl/Fu pair hidden by a real double-click in the Spectrum plot stays hidden while H
/// changes, takes the new values, and comes back with them at the next double-click.
#[test]
fn spectrum_double_click_hidden_pair_updates() {
    let d = tmp("hide");
    let mut r = Run::new();
    let id = open_real(&mut r, &d, "a.wav", 4);
    r.settle_sel(id, Selection::default().with_freq(800.0, 1800.0));
    let w = r.open_spectrum(id);
    r.raise_spectrum(w);
    let plot = r.a.spectra[w].last_plot();
    let p = plot.center();
    let dbl = |r: &mut Run| {
        r.time += 1.0;
        r.frame(vec![Event::PointerMoved(p)]);
        for _ in 0..2 {
            r.button(p, PointerButton::Primary, true);
            r.button(p, PointerButton::Primary, false);
        }
        r.frames(3);
        r.time += 2.0;
        r.frames(1);
    };
    dbl(&mut r);
    assert_eq!(r.a.spectra[w].markers(), None, "hidden by double-click");
    assert_eq!(r.a.spectra[w].hidden_markers(), Some((800.0, 1800.0)));
    r.settle_sel(id, r.sel(id).with_freq(1300.0, 1700.0));
    assert_eq!(r.a.spectra[w].markers(), None, "still hidden");
    assert_eq!(r.a.spectra[w].hidden_markers(), Some((1300.0, 1700.0)));
    r.settle();
    // Peaks and Zoom to H follow even while hidden.
    assert_eq!(r.a.spectra[w].peaks_band(), Some((1300.0, 1700.0)));
    assert!(has_peak(&r.a.spectra[w], 1500.0, df(&r.a.spectra[w])));
    assert_eq!(r.sel(id).freq, Some((1300.0, 1700.0)), "H not touched");
    r.raise_spectrum(w);
    dbl(&mut r);
    assert_eq!(
        r.a.spectra[w].markers(),
        Some((1300.0, 1700.0)),
        "shown with the new values"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// U-13 pan-follow in the Spectrum still works with U-17 (Fl/Fu ride a wheel pan, H stays);
/// the jump that brings a new H pair outside the view into view is not taken for a pan: Fl/Fu
/// equal H exactly afterwards (also with the padded pair beyond the end of the spectrum and
/// with a jump of exactly the current view span).
#[test]
fn pan_follow_and_jump_do_not_mix() {
    let d = tmp("pan");
    let mut r = Run::new();
    let id = open_real(&mut r, &d, "a.wav", 5);
    let s = Selection::default().with_freq(1200.0, 1400.0);
    r.settle_sel(id, s);
    let w = r.open_spectrum(id);
    r.raise_spectrum(w);
    let v = r.a.spectra[w].view_x();
    assert!(v.0 > 1000.0 && v.1 < 1600.0, "zoomed to H: {v:?}");
    let c = r.a.spectra[w].last_plot().center();
    // Wheel pan: Fl/Fu ride, H stays.
    r.wheel(c, egui::vec2(0.0, -40.0), Modifiers::NONE);
    let v1 = r.a.spectra[w].view_x();
    let d_f = v1.0 - v.0;
    assert!(d_f.abs() > 1.0, "panned: {v:?} -> {v1:?}");
    let m = r.a.spectra[w].markers().unwrap();
    assert!(
        (m.0 - 1200.0 - d_f).abs() < 1e-6 && (m.1 - 1400.0 - d_f).abs() < 1e-6,
        "Fl/Fu rode the pan: {m:?} by {d_f}"
    );
    assert_eq!(r.sel(id), s, "pan never moves H");
    // Frames later: no H change, so the pan-moved Fl/Fu are kept.
    r.frames(5);
    assert_eq!(r.a.spectra[w].markers(), Some(m));

    // Jump: H far outside the view.
    let span = v1.1 - v1.0;
    r.settle_sel(id, s.with_freq(3000.0, 3100.0));
    r.frames(3);
    let vj = r.a.spectra[w].view_x();
    assert!(vj.0 <= 3000.0 && vj.1 >= 3100.0, "jumped: {vj:?}");
    assert_eq!(
        r.a.spectra[w].markers(),
        Some((3000.0, 3100.0)),
        "no pan shift"
    );
    // A jump of exactly the current view span (a pure translation of the view).
    let span_now = vj.1 - vj.0;
    let w_pair = span_now / 1.1;
    let lo = 500.0;
    r.settle_sel(id, s.with_freq(lo, lo + w_pair));
    r.frames(3);
    let vk = r.a.spectra[w].view_x();
    assert!(vk.1 < 3000.0, "jumped back: {vk:?}");
    assert_eq!(
        r.a.spectra[w].markers(),
        Some((lo, lo + w_pair)),
        "a same-span jump is not a pan (span {span}, {vk:?})"
    );
    // A pair at the very top: the padded jump goes beyond the spectrum's end.
    let (_, f1) = r.a.spectra[w].full_x().unwrap();
    r.settle_sel(id, s.with_freq(f1 - 60.0, f1));
    r.frames(5);
    let vt = r.a.spectra[w].view_x();
    assert!(vt.1 >= f1 - 1e-6 && vt.0 <= f1 - 60.0, "top jump: {vt:?}");
    assert_eq!(
        r.a.spectra[w].markers(),
        Some((f1 - 60.0, f1)),
        "no pan shift after a clamped jump"
    );
    r.settle();
    assert_eq!(r.a.spectra[w].markers(), Some((f1 - 60.0, f1)));
    // After the jumps a real pan still moves Fl/Fu.
    r.raise_spectrum(w);
    let c = r.a.spectra[w].last_plot().center();
    let v0 = r.a.spectra[w].view_x();
    let m0 = r.a.spectra[w].markers().unwrap();
    r.wheel(c, egui::vec2(0.0, 40.0), Modifiers::NONE);
    let v1 = r.a.spectra[w].view_x();
    let d_f = v1.0 - v0.0;
    assert!(d_f < -1.0, "panned down: {v0:?} -> {v1:?}");
    let m1 = r.a.spectra[w].markers().unwrap();
    assert!(
        (m1.0 - m0.0 - d_f).abs() < 1e-6 && (m1.1 - m0.1 - d_f).abs() < 1e-6,
        "pan-follow after the jumps: {m0:?} -> {m1:?} by {d_f}"
    );
    assert_eq!(
        r.sel(id).freq,
        Some((f1 - 60.0, f1)),
        "H untouched by the pan"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// H moved while the first spectrum is still being computed: the result is zoomed to the
/// latest H band, Fl/Fu are the latest H, the peaks are re-picked in it.
#[test]
fn h_change_before_the_first_result() {
    let d = tmp("early");
    let mut r = Run::new();
    let id = open_real(&mut r, &d, "a.wav", 14);
    r.settle_sel(id, Selection::default().with_freq(600.0, 1900.0));
    r.a.handle_action(id, ViewAction::Spectrum);
    r.frames(1);
    assert!(!r.a.spectra[0].is_settled(), "computing");
    r.a.graph.get_mut(id).unwrap().selection = r.sel(id).with_freq(1400.0, 1600.0);
    r.frames(1);
    r.settle();
    let sp = &r.a.spectra[0];
    assert_eq!(sp.markers(), Some((1400.0, 1600.0)));
    assert_eq!(sp.h_band(), Some((1400.0, 1600.0)));
    assert_eq!(sp.peaks_band(), Some((1400.0, 1600.0)));
    let v = sp.view_x();
    assert!(
        v.0 >= 1300.0 && v.1 <= 1700.0 && v.0 <= 1400.0 && v.1 >= 1600.0,
        "first zoom on the latest H: {v:?}"
    );
    assert!(has_peak(sp, 1500.0, df(sp)) && !has_peak(sp, 1000.0, 50.0));
    let _ = std::fs::remove_dir_all(&d);
}

/// Several files and two spectra of one document: each Spectrum follows only its own
/// document's H; two spectra of one document both follow, a local move in one leaves the
/// other alone.
#[test]
fn several_documents_and_two_spectra() {
    let d = tmp("multi");
    let mut r = Run::new();
    let a = open_real(&mut r, &d, "a.wav", 6);
    let b = open_real(&mut r, &d, "b.wav", 7);
    r.settle_sel(a, Selection::default().with_freq(900.0, 1100.0));
    r.settle_sel(b, Selection::default().with_freq(1400.0, 1600.0));
    let wa = r.open_spectrum(a);
    let wb = r.open_spectrum(b);
    let wa2 = r.open_spectrum(a);
    assert_eq!(r.a.spectra[wa].markers(), Some((900.0, 1100.0)));
    assert_eq!(r.a.spectra[wb].markers(), Some((1400.0, 1600.0)));
    assert_eq!(r.a.spectra[wa2].markers(), Some((900.0, 1100.0)));
    r.settle_sel(a, r.sel(a).with_freq(950.0, 1050.0));
    assert_eq!(r.a.spectra[wa].markers(), Some((950.0, 1050.0)));
    assert_eq!(r.a.spectra[wa2].markers(), Some((950.0, 1050.0)));
    assert_eq!(
        r.a.spectra[wb].markers(),
        Some((1400.0, 1600.0)),
        "b untouched"
    );
    assert_eq!(r.sel(b).freq, Some((1400.0, 1600.0)));
    r.settle_sel(b, r.sel(b).with_freq(1450.0, 1550.0));
    assert_eq!(r.a.spectra[wb].markers(), Some((1450.0, 1550.0)));
    assert_eq!(
        r.a.spectra[wa].markers(),
        Some((950.0, 1050.0)),
        "a untouched"
    );
    // A local move in one spectrum of a: the other keeps H.
    r.a.spectra[wa].set_markers(Some((970.0, 980.0)));
    r.frames(3);
    assert_eq!(r.a.spectra[wa2].markers(), Some((950.0, 1050.0)));
    assert_eq!(r.sel(a).freq, Some((950.0, 1050.0)));
    r.settle();
    assert_eq!(r.a.spectra[wa].peaks_band(), Some((950.0, 1050.0)));
    assert_eq!(r.a.spectra[wa2].peaks_band(), Some((950.0, 1050.0)));
    assert_eq!(r.a.spectra[wb].peaks_band(), Some((1450.0, 1550.0)));
    assert!(has_peak(&r.a.spectra[wb], 1500.0, df(&r.a.spectra[wb])));
    assert!(!has_peak(&r.a.spectra[wb], 1000.0, 50.0));
    let _ = std::fs::remove_dir_all(&d);
}

/// A derived document (Filter of the source): its Spectrum follows the derived document's
/// own H markers; the source's own Spectrum follows the source.
#[test]
fn derived_document_follows_its_own_h() {
    let d = tmp("derived");
    let mut r = Run::new();
    let root = open_real(&mut r, &d, "a.wav", 8);
    r.settle_sel(root, Selection::default().with_freq(700.0, 1800.0));
    let n = r.a.graph.len();
    r.a.start_op(root, Operation::new(OpKind::Filter), OpenAs::Sonogram);
    r.pump("filter", |a| a.graph.len() == n + 1);
    let child = *r.a.graph.ids().last().unwrap();
    r.frames(3);
    r.settle_sel(child, Selection::default().with_freq(1400.0, 1600.0));
    let wc = r.open_spectrum(child);
    let wr = r.open_spectrum(root);
    assert_eq!(r.a.spectra[wc].doc, child);
    assert_eq!(r.a.spectra[wc].markers(), Some((1400.0, 1600.0)));
    assert_eq!(r.a.spectra[wr].markers(), Some((700.0, 1800.0)));
    r.settle_sel(child, r.sel(child).with_freq(1450.0, 1550.0));
    assert_eq!(r.a.spectra[wc].markers(), Some((1450.0, 1550.0)));
    assert_eq!(r.a.spectra[wr].markers(), Some((700.0, 1800.0)));
    r.settle_sel(root, r.sel(root).with_freq(800.0, 1200.0));
    assert_eq!(r.a.spectra[wr].markers(), Some((800.0, 1200.0)));
    assert_eq!(
        r.a.spectra[wc].markers(),
        r.sel(child).freq,
        "child spectrum = child's H"
    );
    r.settle();
    let c = &r.a.spectra[wc];
    assert!(
        has_peak(c, 1500.0, df(c)),
        "filtered 1500 Hz in the child band"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Closing the source document while its Spectrum is open — while a re-pick job is in
/// flight, and while a full spectrum job runs — never panics; the Spectrum goes with it; Undo
/// of the close brings the document back without a panic and a restored Spectrum (if any)
/// keeps its saved Fl/Fu until H changes.
#[test]
fn close_source_with_spectrum_open() {
    let d = tmp("close");
    let mut r = Run::new();
    let a = open_real(&mut r, &d, "a.wav", 9);
    let b = open_real(&mut r, &d, "b.wav", 10);
    r.settle_sel(a, Selection::default().with_freq(900.0, 1600.0));
    r.settle_sel(b, Selection::default().with_freq(900.0, 1600.0));
    let _ = r.open_spectrum(a);
    let _ = r.open_spectrum(b);
    r.a.spectra[0].set_markers(Some((1000.0, 1010.0)));
    // H moves (a re-pick will start), then the source closes at once.
    r.a.graph.get_mut(a).unwrap().selection = r.sel(a).with_freq(1400.0, 1600.0);
    r.frames(1);
    r.frames(1);
    r.a.close_docs(&[a], Some("close a".into()));
    r.frames(3);
    r.pump("jobs", |_| true);
    r.frames(3);
    assert!(
        r.spectrum_of(a).is_empty(),
        "the Spectrum went with its document"
    );
    assert_eq!(r.spectrum_of(b).len(), 1, "the other stays");
    // b keeps following.
    r.settle_sel(b, r.sel(b).with_freq(1450.0, 1550.0));
    assert_eq!(r.spectrum_of(b)[0].markers(), Some((1450.0, 1550.0)));
    // Undo b's H change (b's Spectrum follows back), then the close.
    r.undo();
    assert_eq!(r.spectrum_of(b)[0].markers(), Some((900.0, 1600.0)));
    r.undo();
    r.pump("reopen", |a| a.graph.len() == 2);
    r.frames(4);
    let a2 = *r.a.graph.ids().iter().find(|&&i| i != b).expect("a back");
    r.settle();
    if let Some(sp) = r.spectrum_of(a2).first() {
        let h = r.sel(a2).freq;
        let m = sp.markers();
        eprintln!("U-17 close/undo: restored spectrum markers {m:?}, H {h:?}");
        r.settle_sel(a2, r.sel(a2).with_freq(1100.0, 1300.0));
        assert_eq!(r.spectrum_of(a2)[0].markers(), Some((1100.0, 1300.0)));
    } else {
        eprintln!("U-17 close/undo: no Spectrum window restored");
    }
    // Close b while its full spectrum job is running (a parameter change recomputes).
    r.a.handle_action(b, ViewAction::Spectrum);
    r.frames(1);
    r.a.close_docs(&[b], Some("close b".into()));
    r.frames(3);
    r.pump("jobs", |_| true);
    r.frames(3);
    assert!(r.spectrum_of(b).is_empty());
    let _ = std::fs::remove_dir_all(&d);
}

/// Sessions: Fl/Fu moved locally and the latest H band are saved; after the restore Fl/Fu
/// stay (also over many frames and after the result arrives) until H changes; Zoom to H and
/// the peak band are the latest H band.
#[test]
fn session_keeps_fl_fu_until_h_changes() {
    let d = tmp("session");
    let mut r = Run::new();
    let id = open_real(&mut r, &d, "a.wav", 12);
    r.settle_sel(id, Selection::default().with_freq(800.0, 1800.0));
    let w = r.open_spectrum(id);
    r.settle_sel(id, r.sel(id).with_freq(1300.0, 1700.0));
    r.settle();
    r.a.spectra[w].set_markers(Some((1490.0, 1510.0)));
    r.frames(2);
    let snap = r.a.session_snapshot();
    let choices = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    let mut q = Run::new();
    q.a.restore_session(snap, choices);
    q.pump("restore", |a| a.graph.len() == 1 && a.spectra.len() == 1);
    q.frames(4);
    q.settle();
    q.frames(10);
    let id2 = *q.a.graph.ids().last().unwrap();
    assert_eq!(q.sel(id2).freq, Some((1300.0, 1700.0)), "H restored");
    let sp = &q.a.spectra[0];
    assert_eq!(sp.markers(), Some((1490.0, 1510.0)), "restored Fl/Fu kept");
    assert_eq!(
        sp.h_band(),
        Some((1300.0, 1700.0)),
        "latest H band restored"
    );
    assert_eq!(sp.peaks_band(), Some((1300.0, 1700.0)));
    assert!(has_peak(sp, 1500.0, df(sp)));
    assert!(!has_peak(sp, 1000.0, 50.0));
    // H unchanged by a no-op write: still kept.
    let s = q.sel(id2);
    q.settle_sel(id2, s);
    assert_eq!(q.a.spectra[0].markers(), Some((1490.0, 1510.0)));
    // An H change after the restore: followed.
    q.settle_sel(id2, s.with_freq(900.0, 1100.0));
    assert_eq!(q.a.spectra[0].markers(), Some((900.0, 1100.0)));
    q.settle();
    assert_eq!(q.a.spectra[0].peaks_band(), Some((900.0, 1100.0)));
    let _ = std::fs::remove_dir_all(&d);
}

/// Edge cases: H off then a spectrum opened (no Fl/Fu, Zoom to H off), the peaks stay
/// whole-spectrum until the first H; a degenerate H pair (lo == hi); H reversed by a ▶ drag
/// across the other marker; the source file never modified.
#[test]
fn edge_cases() {
    let d = tmp("edge");
    let mut r = Run::new();
    let path = two_tones(&d, "a.wav", 30.0, 13);
    let before = std::fs::read(&path).unwrap();
    let id = r.open_with(&path, ChannelSelection::LEFT);
    r.set_range(id, [0.0, 2.0, 0.0, 4000.0]);
    r.settle_sel(id, Selection::default());
    let w = r.open_spectrum(id);
    assert_eq!(r.a.spectra[w].markers(), None);
    assert_eq!(r.a.spectra[w].h_band(), None);
    assert_eq!(r.a.spectra[w].peaks_band(), None, "whole-spectrum peaks");
    let sp = &r.a.spectra[w];
    assert!(has_peak(sp, 1000.0, df(sp)) && has_peak(sp, 1500.0, df(sp)));
    // Degenerate pair.
    r.settle_sel(id, Selection::default().with_freq(1500.0, 1500.0));
    r.settle();
    let sp = &r.a.spectra[w];
    eprintln!(
        "U-17 edge: degenerate H → markers {:?}, peaks {:?}",
        sp.markers(),
        sp.peaks().iter().map(|p| p.freq).collect::<Vec<_>>()
    );
    // ▶ drag of the lower H marker above the upper one.
    r.settle_sel(id, Selection::default().with_freq(1000.0, 1200.0));
    r.raise_doc(id);
    let xl = r.plot(id).left() + 4.0;
    let y = r.y_of(id, 1000.0);
    r.drag(pos2(xl, y), pos2(xl, r.y_of(id, 1600.0)));
    let h = r.sel(id).freq.unwrap();
    let m = r.a.spectra[w].markers().unwrap();
    assert!(m.0 <= m.1, "ordered Fl/Fu: {m:?}");
    assert_eq!(m, (h.0.min(h.1), h.0.max(h.1)), "Fl/Fu = H after crossing");
    r.settle();
    assert_eq!(std::fs::read(&path).unwrap(), before, "source unchanged");
    let _ = std::fs::remove_dir_all(&d);
}
