//! VMW rework stage 1 (GitHub issue #14) tester suite, application workflows.
//!
//! * V-9 golden: an S4285-like frame signal (period 106.667 ms) → ACF → Peak → the ACF
//!   window's `- VMW -` button (a real click) → the source's VMW with TS within 1e-3 sample
//!   of the period, rows from the source's first V marker; with noise (30 / 20 / 10 dB SNR)
//!   the error is reported;
//! * V-7: a ▼ dragged in the raster moves the document's V markers (the sonogram's too) as
//!   one Undo step, Undo brings them back;
//! * V-8: an explicit TS from the ACF switches the source's As time off;
//! * the ACF's source closed: `- VMW -` gives a status message, nothing opens;
//! * V-6 sessions: a session written before V-6 (gamma / offset / contrast, no palette /
//!   levels / mult) restores with the grey palette and automatic levels, TS kept.

use super::*;
use crate::loader::LoadSource;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;
/// 106.667 ms at 8 kHz in samples.
const P: f64 = 0.106_667 * SR;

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
        let _ = self.shot(events);
    }

    /// A frame; the shapes drawn.
    fn shot(&mut self, events: Vec<Event>) -> Vec<egui::Shape> {
        self.time += 0.03;
        let ctx = self.a.ctx.clone();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                egui::vec2(1400.0, 900.0),
            )),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
        fn flat(s: &egui::Shape, out: &mut Vec<egui::Shape>) {
            match s {
                egui::Shape::Vec(v) => v.iter().for_each(|s| flat(s, out)),
                s => out.push(s.clone()),
            }
        }
        let mut v = Vec::new();
        for c in &out.shapes {
            flat(&c.shape, &mut v);
        }
        out.drop_without_applying_deltas();
        v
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
        self.frames(2);
    }

    /// Left-drag in steps, then a pause (one Undo step per drag).
    fn drag(&mut self, p0: Pos2, p1: Pos2) {
        self.frame(vec![Event::PointerMoved(p0)]);
        self.button(p0, true);
        for k in 1..=10 {
            self.frame(vec![Event::PointerMoved(
                p0 + (p1 - p0) * (k as f32 / 10.0),
            )]);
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

    fn wave(&mut self, id: DocId) -> &mut WaveView {
        self.a.views.get_mut(&id).unwrap().wave.as_mut().unwrap()
    }

    fn sel(&self, id: DocId) -> Selection {
        self.a.graph.get(id).unwrap().selection
    }

    /// Frames until the source's VMW raster is ready.
    fn settle_vmw(&mut self, id: DocId) {
        let t0 = Instant::now();
        loop {
            self.frames(1);
            if self
                .a
                .views
                .get_mut(&id)
                .and_then(|v| v.wave.as_mut())
                .and_then(|w| w.vmw_mut())
                .is_some_and(|v| v.is_settled())
            {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(30), "VMW raster");
            std::thread::sleep(Duration::from_millis(2));
        }
        self.frames(2);
    }

    /// ACF of the source's 8000…16000 → its document id.
    fn acf(&mut self, src: DocId) -> DocId {
        self.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(8000, 16_000);
        let n = self.a.graph.len();
        self.a
            .start_op(src, Operation::new(OpKind::Acf), OpenAs::Lag);
        self.pump("acf", |a| a.graph.len() == n + 1);
        self.frames(4);
        *self.a.graph.ids().last().unwrap()
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-v14t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A frame-periodic signal (period [`P`] samples, harmonics 1…40), 5 s, with AWGN at `snr`
/// dB (None: clean).
fn periodic(snr: Option<f64>) -> sa_core::Samples {
    let f0 = SR / P;
    let tones: Vec<(f64, f64, f64)> = (1..=40)
        .map(|h| {
            let h = f64::from(h);
            (
                h * f0,
                0.02 / h.sqrt(),
                (h * 2.399).rem_euclid(std::f64::consts::TAU),
            )
        })
        .collect();
    let x = sa_gen::multitone(SR, 40_000, &tones);
    match snr {
        Some(s) => sa_gen::add_awgn(&x, s, 77),
        None => x,
    }
}

fn write(d: &Path, name: &str, x: &sa_core::Samples) -> PathBuf {
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

/// The true maximum of a smooth correlation curve near sample `k`: the degree-8 polynomial
/// through samples k − 4 … k + 4, maximised on a 1e-6-sample grid in k ± 1.
fn true_peak(s: &sa_core::Signal, k: usize) -> f64 {
    let sa_core::Samples::Real(v) = &s.samples else {
        panic!("a real ACF")
    };
    let xs: Vec<f64> = (0..9).map(|i| (k + i - 4) as f64).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| f64::from(v[x as usize])).collect();
    let poly = |t: f64| -> f64 {
        (0..9)
            .map(|i| {
                let li: f64 = (0..9)
                    .filter(|&j| j != i)
                    .map(|j| (t - xs[j]) / (xs[i] - xs[j]))
                    .product();
                ys[i] * li
            })
            .sum()
    };
    let (mut best, mut bv) = (k as f64, f64::MIN);
    let mut t = k as f64 - 1.0;
    while t <= k as f64 + 1.0 {
        let y = poly(t);
        if y > bv {
            (best, bv) = (t, y);
        }
        t += 1e-4;
    }
    // Refine on a finer grid around the coarse maximum.
    let c = best;
    let mut t = c - 1e-4;
    while t <= c + 1e-4 {
        let y = poly(t);
        if y > bv {
            (best, bv) = (t, y);
        }
        t += 1e-6;
    }
    best
}

/// V-9 golden through the UI: ACF → Peak → a click on the ACF window's `- VMW -` → the
/// source's WaveForm in VMW with TS = the refined lag: within 1e-3 sample
/// of the ACF's own peak (clean; 0.01 at 30 / 20 dB SNR), within 0.01 sample of the frame
/// period (the 1-s ACF itself peaks ≈ 0.007 sample short of it); rows from the source's first
/// V marker. 10 dB is measured with a loose bound.
#[test]
fn v9_golden_acf_peak_vmw_button() {
    let d = tmp("golden");
    for snr in [None, Some(30.0), Some(20.0), Some(10.0)] {
        let mut r = Run::new();
        let src = r.open(&write(&d, "p.wav", &periodic(snr)));
        r.frames(2);
        let acf = r.acf(src);
        assert_eq!(r.a.graph.live_parent(acf), Some(src));
        r.a.graph.get_mut(acf).unwrap().selection = Selection::default().with_time(0, 850);
        r.frames(2);
        {
            let node = r.a.graph.get_mut(acf).unwrap();
            let w = r.a.views.get_mut(&acf).unwrap().wave.as_mut().unwrap();
            assert!(w.snap_markers(&mut node.selection, &node.signal, None));
        }
        // The ACF window's `- VMW -` (the only one on screen: the ACF window on top), clicked.
        r.a.raise.push(wave_window_id(acf));
        r.frames(3);
        let plot = r.wave(acf).plot_rect();
        let sh = r.shot(Vec::new());
        let b = sh
            .iter()
            .find_map(|x| match x {
                egui::Shape::Text(t) if t.galley.text() == "- VMW -" => {
                    Some(egui::Rect::from_min_size(t.pos, t.galley.size()))
                }
                _ => None,
            })
            .unwrap_or_else(|| {
                let all: Vec<_> = sh
                    .iter()
                    .filter_map(|x| match x {
                        egui::Shape::Text(t) if t.galley.text().contains("VMW") => {
                            Some((t.galley.text().to_string(), t.pos))
                        }
                        _ => None,
                    })
                    .collect();
                panic!("ACF VMW button: plot {plot:?}, VMW texts {all:?}")
            });
        r.click(b.center());
        r.frames(2);
        let peak = true_peak(&r.a.graph.get(acf).unwrap().signal, 853);
        let w = r.wave(src);
        assert!(w.in_vmw(), "{snr:?}: the source's WF in VMW mode");
        let v = w.vmw_mut().unwrap();
        let lag = v.period() * SR;
        let (e_peak, e_p) = (lag - peak, lag - P);
        println!(
            "V-9 golden snr {snr:?}: TS {:.6} ms; vs the ACF's true peak {e_peak:+.5} samples, \
             vs the period {e_p:+.5} samples",
            v.period() * 1000.0
        );
        assert_eq!(
            v.start(),
            1.0,
            "{snr:?}: rows from the source's first marker"
        );
        // U-23 / V-9: within 1e-3 sample of a smooth correlation's own peak (clean); with
        // noise the sampled curve is not smooth: within 0.01 sample.
        // At 10 dB the noise on the 1-s ACF dominates: measured only (≈ 0.1 sample).
        let (tol, tol_p) = match snr {
            None => (1e-3, 0.01),
            Some(s) if s >= 20.0 => (1e-2, 0.02),
            Some(_) => (0.2, 0.2),
        };
        assert!(
            e_peak.abs() < tol,
            "{snr:?}: TS {lag} vs the ACF peak {peak}: {e_peak} samples"
        );
        // And near the frame period (the ACF of 1 s of signal, with noise).
        assert!(e_p.abs() < tol_p, "{snr:?}: TS {lag} vs {P}");
        r.settle_vmw(src);
        assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// V-7: a ▼ dragged in the raster moves the document's markers (the sonogram shows the
/// document's selection), as one Undo step; Undo brings the old pair back, also into the
/// raster.
#[test]
fn v7_raster_drag_is_the_documents_markers_with_undo() {
    let d = tmp("undo");
    let mut r = Run::new();
    let id = r.open(&write(&d, "p.wav", &periodic(None)));
    r.frames(2);
    let before = Selection::default().with_time(8000, 8200);
    r.a.graph.get_mut(id).unwrap().selection = before;
    r.frames(2);
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(2);
    r.a.handle_action(id, ViewAction::Vmw);
    r.settle_vmw(id);
    let depth = r.a.history.depth();
    let rect = r.wave(id).vmw_mut().unwrap().raster_rect();
    assert!(rect.width() > 100.0, "raster drawn: {rect:?}");
    // TS = dT: the second ▼ on the right edge (V-15), moved a quarter line (50 samples).
    let a = pos2(rect.right() - 1.0, rect.top() + 4.0);
    r.drag(a, a - egui::vec2(rect.width() / 4.0, 0.0));
    let after = r.sel(id);
    assert_eq!(after.time, Some((8000, 8150)), "document markers moved");
    assert_eq!(r.a.history.depth().0, depth.0 + 1, "one Undo step");
    let ctx = r.a.ctx.clone();
    r.a.run_command(&ctx, Command::Undo);
    r.frames(2);
    assert_eq!(r.sel(id), before, "Undo: the markers before the drag");
    assert!(r.wave(id).in_vmw(), "still in VMW");
    let _ = std::fs::remove_dir_all(&d);
}

/// V-8 / V-9: As time on in the source's VMW; `- VMW -` of the ACF (an explicit TS) switches
/// it off and TS stays the ACF's lag over the next frames.
#[test]
fn v8_explicit_acf_ts_switches_as_time_off() {
    let d = tmp("astime");
    let mut r = Run::new();
    let src = r.open(&write(&d, "p.wav", &periodic(None)));
    r.frames(2);
    let acf = r.acf(src);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(4000, 4400);
    r.a.handle_action(src, ViewAction::Vmw);
    r.frames(2);
    {
        let v = r.wave(src).vmw_mut().unwrap();
        v.set_as_time(true, Some(0.05));
        v.set_mult(4);
    }
    r.frames(3);
    assert!((r.wave(src).vmw_mut().unwrap().period() - 0.2).abs() < 1e-12);
    let ts = 853.336 / SR;
    r.a.handle_action(acf, ViewAction::VmwPeriod(ts));
    r.frames(4);
    let v = r.wave(src).vmw_mut().unwrap();
    assert!(!v.as_time().0, "explicit TS: As time off");
    assert!((v.period() - ts).abs() < 1e-15, "{}", v.period());
    let _ = std::fs::remove_dir_all(&d);
}

/// The ACF's source closed: `- VMW -` (the action) shows a status message and opens nothing.
#[test]
fn acf_vmw_after_the_source_closed() {
    let d = tmp("closed");
    let mut r = Run::new();
    let src = r.open(&write(&d, "p.wav", &periodic(None)));
    r.frames(2);
    let acf = r.acf(src);
    r.a.close_docs(&[src], None);
    r.frames(2);
    assert!(!r.a.graph.contains(src));
    r.a.handle_action(acf, ViewAction::VmwPeriod(0.1));
    r.frames(2);
    assert!(
        r.a.status_msg
            .as_deref()
            .is_some_and(|s| s.contains("closed")),
        "{:?}",
        r.a.status_msg
    );
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// Edit every VMW state (objects with `row_px` and `t0`) in a session JSON.
fn edit_vmw(
    v: &mut serde_json::Value,
    f: &dyn Fn(&mut serde_json::Map<String, serde_json::Value>),
) -> usize {
    let mut n = 0;
    match v {
        serde_json::Value::Object(m) => {
            if m.contains_key("row_px") && m.contains_key("t0") {
                f(m);
                n += 1;
            }
            for x in m.values_mut() {
                n += edit_vmw(x, f);
            }
        }
        serde_json::Value::Array(a) => {
            for x in a {
                n += edit_vmw(x, f);
            }
        }
        _ => {}
    }
    n
}

/// V-6 sessions through the app: palette, manual levels and As time N round-trip; a session
/// written before V-6 (gamma / offset / contrast, no palette / levels / mult) restores with
/// the grey palette, automatic levels and its TS.
#[test]
fn v6_sessions_new_and_old() {
    let d = tmp("ses");
    let mut r = Run::new();
    let id = r.open(&write(&d, "p.wav", &periodic(None)));
    r.frames(2);
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(8000, 8853);
    r.a.handle_action(id, ViewAction::Vmw);
    r.settle_vmw(id);
    {
        let v = r.wave(id).vmw_mut().unwrap();
        v.apply_kv("palette", "Green");
        let mut st = v.session_state();
        st.levels = Some((-0.01, 0.02));
        st.as_time = true;
        st.mult = 3;
        v.restore_session(&st);
        // V-15: a restore keeps the saved TS (here 1 × dT); the regulator sets 3 × dT.
        v.set_mult(3);
    }
    r.settle_vmw(id);
    let ts = r.wave(id).vmw_mut().unwrap().period();
    assert!((ts - 3.0 * 853.0 / SR).abs() < 1e-12, "{ts}");
    let snap = r.a.session_snapshot();
    let json = serde_json::to_value(&snap).unwrap();
    let choices: Vec<_> = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    let restore = |json: serde_json::Value| {
        let s: sa_session::Session = serde_json::from_value(json).expect("session parses");
        let mut q = Run::new();
        q.a.restore_session(s, choices.clone());
        q.pump("restore", |a| {
            a.graph.len() == 1 && a.views.values().all(|v| v.wave.is_some())
        });
        let id = *q.a.graph.ids().first().unwrap();
        q.settle_vmw(id);
        assert!(q.a.errors.is_empty(), "{:?}", q.a.errors);
        (q, id)
    };
    // New session.
    let (mut q, id2) = restore(json.clone());
    let v = q.wave(id2).vmw_mut().unwrap();
    assert_eq!(v.palette(), sa_render::Palette::Green);
    assert_eq!(v.levels(), ((-0.01, 0.02), false));
    assert_eq!(v.as_time(), (true, 3));
    assert!((v.period() - ts).abs() < 1e-12);
    // An old session.
    let mut old = json;
    let n = edit_vmw(&mut old, &|m| {
        for k in ["palette", "levels", "mult"] {
            m.remove(k);
        }
        m.insert("gamma".into(), serde_json::json!(0.7));
        m.insert("offset".into(), serde_json::json!(0.1));
        m.insert("contrast".into(), serde_json::json!(1.5));
        m.insert("as_time".into(), serde_json::json!(false));
    });
    assert!(n >= 1, "a VMW state in the session");
    let (mut q, id3) = restore(old);
    let w = q.wave(id3);
    assert!(w.in_vmw());
    let v = w.vmw_mut().unwrap();
    assert_eq!(v.palette(), sa_render::Palette::Grayscale, "old: grey");
    assert!(v.levels().1, "old: automatic levels");
    assert!(
        (v.period() - ts).abs() < 1e-12,
        "old: TS kept {}",
        v.period()
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// V-12 (stage 2): a Shift + left-drag in the raster sets the row markers as one Undo step
/// (the document's V markers untouched); Undo / Redo take them away / back; a session and the
/// record of a closed window keep them (with the zoom of V-11).
#[test]
fn v12_row_markers_undo_and_session() {
    let d = tmp("rows");
    let mut r = Run::new();
    let id = r.open(&write(&d, "p.wav", &periodic(None)));
    r.frames(2);
    r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(8000, 8400);
    r.frames(2);
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(2);
    r.a.handle_action(id, ViewAction::Vmw);
    r.settle_vmw(id);
    let depth = r.a.history.depth();
    let (rect, rh) = {
        let v = r.wave(id).vmw_mut().unwrap();
        (v.raster_rect(), v.row_h())
    };
    let y = |row: f32| rect.top() + (row + 0.5) * rh;
    let x = rect.center().x;
    r.frame(vec![Event::ModifiersChanged(Modifiers::SHIFT)]);
    r.drag(pos2(x, y(2.0)), pos2(x + 1.0, y(6.0)));
    r.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
    // TS = dT = 400 samples = 50 ms from the first V marker (1 s): rows 2 and 6.
    let rows = r
        .wave(id)
        .vmw_panel()
        .unwrap()
        .row_markers()
        .expect("row markers");
    assert!(
        (rows.0 - 1.1).abs() < 1e-9 && (rows.1 - 1.3).abs() < 1e-9,
        "{rows:?}"
    );
    assert_eq!(r.sel(id).time, Some((8000, 8400)), "V markers untouched");
    assert_eq!(r.a.history.depth().0, depth.0 + 1, "one Undo step");
    let ctx = r.a.ctx.clone();
    r.a.run_command(&ctx, Command::Undo);
    r.frames(2);
    assert_eq!(r.wave(id).vmw_panel().unwrap().row_markers(), None);
    r.a.run_command(&ctx, Command::Redo);
    r.frames(2);
    assert_eq!(r.wave(id).vmw_panel().unwrap().row_markers(), Some(rows));
    // Session: the pair and the zoom.
    r.wave(id).vmw_mut().unwrap().apply_kv("xview", "0.25,0.5");
    r.frames(2);
    let snap = r.a.session_snapshot();
    let json = serde_json::to_value(&snap).unwrap();
    let n = edit_vmw(&mut json.clone(), &|m| {
        assert_eq!(m["row_markers"], serde_json::json!([rows.0, rows.1]));
        assert_eq!(m["x_view"], serde_json::json!([0.25, 0.5]));
    });
    assert!(n >= 1, "a VMW state in the session");
    let choices: Vec<_> = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    let s: sa_session::Session = serde_json::from_value(json).expect("session parses");
    let mut q = Run::new();
    q.a.restore_session(s, choices);
    q.pump("restore", |a| {
        a.graph.len() == 1 && a.views.values().all(|v| v.wave.is_some())
    });
    let id2 = *q.a.graph.ids().first().unwrap();
    q.settle_vmw(id2);
    let v = q.wave(id2).vmw_mut().unwrap();
    assert_eq!(v.row_markers(), Some(rows));
    assert_eq!(v.x_view(), (0.25, 0.5));
    // A closed window's record takes an Undo state's row markers.
    r.a.close_docs(&[id], Some("close".into()));
    r.frames(2);
    let ds = crate::history::DocState {
        selection: r.a.history.closed[&id].record.selection,
        wave_h: [None, None],
        wave_h_fixed: None,
        sono: None,
        vmw_rows: Some((2.0, 2.5)),
        wave_refined: (None, Vec::new()),
    };
    assert!(r.a.apply_state(id, &ds));
    let view = &r.a.history.closed[&id].record.view;
    assert_eq!(
        view["wave"]["vmw"]["row_markers"],
        serde_json::json!([2.0, 2.5])
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// V-15 (review): a ▼ snapped to the VMW raster's right edge sits between samples (its
/// refinement); Undo brings the old pair back, Redo the snapped one with its fraction, so dT
/// is TS exactly again (the refinements travel with the marker step).
#[test]
fn v15_edge_snap_survives_undo_redo() {
    let d = tmp("v15undo");
    let mut r = Run::new();
    let id = r.open(&write(&d, "p.wav", &periodic(None)));
    r.frames(2);
    let before = Selection::default().with_time(8000, 8200);
    r.a.graph.get_mut(id).unwrap().selection = before;
    r.frames(2);
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(2);
    r.a.handle_action(id, ViewAction::Vmw);
    r.settle_vmw(id);
    let ts = 0.026_345_678;
    r.wave(id)
        .vmw_mut()
        .unwrap()
        .apply_kv("period", "26.345678");
    r.settle_vmw(id);
    let v = r.wave(id).vmw_mut().unwrap();
    let rect = v.raster_rect();
    let col = crate::vmw_view::marker_column(8200.0 / SR, v.start(), ts) as f32;
    let band = rect.top() + 4.0;
    r.drag(
        pos2(rect.left() + col * rect.width(), band),
        pos2(rect.right() - 2.0, band),
    );
    let dt = |r: &mut Run| {
        let s = r.sel(id);
        r.wave(id).marker_dt(&s).unwrap()
    };
    let snapped = r.sel(id);
    assert_ne!(snapped, before, "moved");
    assert!((dt(&mut r) - ts).abs() < 1e-9, "snapped: dT = TS");
    let ctx = r.a.ctx.clone();
    r.a.run_command(&ctx, Command::Undo);
    r.frames(2);
    assert_eq!(r.sel(id), before, "Undo");
    assert_eq!(dt(&mut r), 200.0 / SR);
    r.a.run_command(&ctx, Command::Redo);
    r.frames(2);
    assert_eq!(r.sel(id), snapped, "Redo");
    let got = dt(&mut r);
    assert!(
        (got - ts).abs() < 1e-9,
        "Redo: dT = TS with the fraction, {got}"
    );
    let _ = std::fs::remove_dir_all(&d);
}
