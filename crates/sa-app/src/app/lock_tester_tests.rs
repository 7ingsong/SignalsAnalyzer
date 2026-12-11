//! Tester suite of the marker-lock fixes (U-2, U-13, U-25, D-20) on the whole application:
//!
//! * sonogram: hide in the plot / show in the Waveform strip (and back), cycles with a fix /
//!   free while shown, a fix then a drag of the other marker then a hide / show, a session
//!   saved while hidden, hand-edited `fixed_v` (not a marker, past the end, NaN fraction);
//! * a WF window and the sonogram of the same document: a hide in one window drops the lock
//!   of the other (known limitation; pinned, not a failure);
//! * phase-detector WF: Undo / Redo chains mixing V, H, a fix, real double-click hide and
//!   show; a free after a step and Undo of an unrelated step; a fix after a step and Undo +
//!   Redo of that step; a closed document and Undo of the close; a session snapshot taken
//!   while hidden.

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

    /// Let a pending change be recorded, then close its Undo step (the next change is a
    /// step of its own).
    fn commit(&mut self) {
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
    }

    fn button(&mut self, p: Pos2, button: PointerButton, pressed: bool) {
        self.frame(vec![Event::PointerButton {
            pos: p,
            button,
            pressed,
            modifiers: Modifiers::NONE,
        }]);
    }

    fn right_click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.button(p, PointerButton::Secondary, true);
        self.button(p, PointerButton::Secondary, false);
        self.frames(2);
    }

    fn double_click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for _ in 0..2 {
            self.button(p, PointerButton::Primary, true);
            self.button(p, PointerButton::Primary, false);
        }
        self.frames(3);
        self.commit();
    }

    fn drag(&mut self, p0: Pos2, p1: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p0)]);
        self.button(p0, PointerButton::Primary, true);
        for k in 1..=10 {
            let p = p0 + (p1 - p0) * (k as f32 / 10.0);
            self.frame(vec![Event::PointerMoved(p)]);
        }
        self.button(p1, PointerButton::Primary, false);
        self.frames(3);
        self.commit();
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

    fn settle_sel(&mut self, id: DocId, s: Selection) {
        self.a.graph.get_mut(id).unwrap().selection = s;
        self.frames(2);
        self.commit();
    }

    fn sono(&self, id: DocId) -> &crate::sonogram_view::SonogramView {
        &self.a.views[&id].sono
    }

    fn fixed(&self, id: DocId) -> Option<usize> {
        self.sono(id).fixed_marker()
    }

    fn range(&self, id: DocId) -> [f64; 4] {
        self.sono(id).session_state().range.unwrap()
    }

    fn plot(&self, id: DocId) -> egui::Rect {
        self.sono(id).last_plot()
    }

    fn restore_sono(&mut self, id: DocId, st: &SonoState) {
        self.a.views.get_mut(&id).unwrap().sono.restore_session(st);
        self.frames(3);
    }

    fn x_of(&self, id: DocId, s: usize) -> f32 {
        let plot = self.plot(id);
        let [t0, t1, ..] = self.range(id);
        plot.left() + ((s as f64 / SR - t0) / (t1 - t0)) as f32 * plot.width()
    }

    fn wave(&mut self, id: DocId) -> &mut WaveView {
        self.a.views.get_mut(&id).unwrap().wave.as_mut().unwrap()
    }

    fn settle_wave(&mut self, id: DocId) {
        let t0 = Instant::now();
        loop {
            self.frames(1);
            if self.wave(id).is_settled() {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "WF overview");
            std::thread::sleep(Duration::from_millis(5));
        }
        self.frames(4);
    }

    fn command(&mut self, c: Command) {
        self.commit();
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, c);
        self.frames(2);
    }

    fn snapshot_restore(&mut self, n: usize) -> Run {
        let snap = self.a.session_snapshot();
        let choices = snap
            .sources
            .iter()
            .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
            .collect();
        let mut s = Run::new();
        s.a.restore_session(snap, choices);
        s.pump("restore", |a| a.graph.len() == n);
        s.frames(4);
        s
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-lockt-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A QPSK recording, 8 kHz, `len` samples.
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

/// A sonogram document of 10 s showing 2…4 s with the Waveform strip, V at 20 000…24 000.
fn sono_doc(r: &mut Run, d: &Path, seed: u64) -> DocId {
    let id = r.open(&wav(d, "a.wav", seed, 80_000));
    r.frames(3);
    r.restore_sono(
        id,
        &SonoState {
            range: Some([2.0, 4.0, 0.0, 4000.0]),
            show_waveform: true,
            ..Default::default()
        },
    );
    r.settle_sel(id, Selection::default().with_time(20_000, 24_000));
    id
}

/// Right click on the V marker line at sample `s` in the sonogram plot (fix / free).
fn sono_fix(r: &mut Run, id: DocId, s: usize) {
    let y = r.plot(id).center().y;
    let x = r.x_of(id, s) + 1.0;
    r.right_click(pos2(x, y));
}

/// A point in the sonogram plot clear of the markers.
fn sono_empty(r: &Run, id: DocId) -> Pos2 {
    let p = r.plot(id);
    pos2(p.left() + p.width() * 0.85, p.top() + 30.0)
}

/// A point in the Waveform strip clear of the markers.
fn strip_empty(r: &Run, id: DocId) -> Pos2 {
    let s = r.sono(id).last_wave_strip();
    pos2(s.left() + s.width() * 0.85, s.center().y)
}

/// Hide in the plot, show in the Waveform strip, and the other way round: both double-clicks
/// share one stash, the fixed marker comes back. A free while shown is not undone by the
/// next cycle; a fix of the other marker is what comes back next.
#[test]
fn sono_plot_and_strip_share_the_hidden_fix() {
    let d = tmp("strip");
    let mut r = Run::new();
    let id = sono_doc(&mut r, &d, 41);
    let sel = r.sel(id);
    let strip = r.sono(id).last_wave_strip();
    assert!(strip.height() > 10.0, "strip shown: {strip:?}");
    sono_fix(&mut r, id, 24_000);
    assert_eq!(r.fixed(id), Some(24_000));

    let (pp, sp) = (sono_empty(&r, id), strip_empty(&r, id));
    r.double_click(pp);
    assert_eq!(r.sel(id), Selection::default(), "hidden in the plot");
    assert_eq!(r.fixed(id), None);
    r.double_click(sp);
    assert_eq!(r.sel(id), sel, "shown in the strip");
    assert_eq!(r.fixed(id), Some(24_000), "plot → strip: fixed again");
    r.double_click(sp);
    assert_eq!(r.sel(id), Selection::default(), "hidden in the strip");
    r.double_click(pp);
    assert_eq!(r.fixed(id), Some(24_000), "strip → plot: fixed again");

    // Free while shown: the next cycle brings back nothing fixed.
    sono_fix(&mut r, id, 24_000);
    assert_eq!(r.fixed(id), None, "freed");
    r.double_click(pp);
    r.double_click(pp);
    assert_eq!(r.sel(id), sel);
    assert_eq!(r.fixed(id), None, "no stale fix after a free");
    // Fix the other one: it is the one that comes back, over several cycles.
    sono_fix(&mut r, id, 20_000);
    assert_eq!(r.fixed(id), Some(20_000));
    for k in 0..3 {
        r.double_click(if k % 2 == 0 { pp } else { sp });
        assert_eq!(r.fixed(id), None, "{k}: hidden");
        r.double_click(if k % 2 == 0 { sp } else { pp });
        assert_eq!(r.sel(id), sel, "{k}");
        assert_eq!(r.fixed(id), Some(20_000), "{k}: the other one fixed");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// A fix, then a drag of the other V marker by its ▼ triangle (the fixed one stays), then a
/// hide / show: the fixed one is fixed, the other keeps its new place; a wheel pan after the
/// show moves only the free one.
#[test]
fn sono_fix_drag_other_hide_show_pan() {
    let d = tmp("dragother");
    let mut r = Run::new();
    let id = sono_doc(&mut r, &d, 42);
    sono_fix(&mut r, id, 24_000);
    let top = r.plot(id).top() + 4.0;
    let (x0, x1) = (r.x_of(id, 20_000), r.x_of(id, 18_000));
    r.drag(pos2(x0, top), pos2(x1, top));
    let (a, b) = r.sel(id).time.unwrap();
    assert_eq!(b, 24_000, "the fixed marker stayed");
    assert!(a.abs_diff(18_000) <= 30, "the other moved: {a}");
    assert_eq!(r.fixed(id), Some(24_000));
    let sel = r.sel(id);
    let p = sono_empty(&r, id);
    r.double_click(p);
    r.double_click(p);
    assert_eq!(r.sel(id), sel, "shown at the new places");
    assert_eq!(r.fixed(id), Some(24_000), "fixed again");
    // A pan: the fixed one keeps its time, the other rides (dT changes).
    let [t0, ..] = r.range(id);
    let c = r.plot(id).center();
    r.frame(vec![
        Event::PointerMoved(c),
        Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: egui::vec2(0.0, -200.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: Modifiers::NONE,
        },
    ]);
    r.frames(30);
    r.commit();
    let [t1, ..] = r.range(id);
    let moved = (t1 - t0) * SR;
    assert!(moved > 100.0, "panned: {moved}");
    let (a2, b2) = r.sel(id).time.unwrap();
    assert_eq!(b2, 24_000, "the fixed marker kept its time on the pan");
    assert!(
        (a2 as f64 - sel.time.unwrap().0 as f64 - moved).abs() <= 2.0,
        "the free one rode: {a2} vs {moved}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// A session saved while the sonogram's markers are hidden holds no fixed marker (and no
/// markers): restored, nothing is fixed. Pins the current behaviour (the hidden markers are
/// not part of a session).
#[test]
fn sono_session_saved_while_hidden() {
    let d = tmp("sesshidden");
    let mut r = Run::new();
    let id = sono_doc(&mut r, &d, 43);
    sono_fix(&mut r, id, 20_000);
    let p = sono_empty(&r, id);
    r.double_click(p);
    assert_eq!(r.sono(id).session_state().fixed_v, None, "nothing fixed");
    let mut s = r.snapshot_restore(1);
    let id2 = *s.a.graph.ids().last().unwrap();
    s.frames(3);
    assert_eq!(s.sel(id2).time, None, "no markers in the session");
    assert_eq!(s.fixed(id2), None);
    // The saving app still shows its markers back fixed.
    r.double_click(p);
    assert_eq!(r.fixed(id), Some(20_000));
    let _ = std::fs::remove_dir_all(&d);
}

/// Hand-edited `fixed_v`: on a marker → fixed; not a marker → dropped in the next frame;
/// past the end of the record, a NaN / infinite fraction → dropped at once.
#[test]
fn sono_hand_edited_fixed_v() {
    let d = tmp("handfix");
    let mut r = Run::new();
    let id = sono_doc(&mut r, &d, 44);
    let base = r.sono(id).session_state();
    let with = |f: Option<(usize, f64)>| SonoState {
        fixed_v: f,
        ..base.clone()
    };
    r.restore_sono(id, &with(Some((24_000, 0.5))));
    assert_eq!(r.fixed(id), Some(24_000), "on a marker");
    r.restore_sono(id, &with(Some((22_000, 0.5))));
    assert_eq!(r.fixed(id), None, "not a marker: dropped");
    assert_eq!(r.sel(id).time, Some((20_000, 24_000)), "markers untouched");
    for bad in [
        Some((80_001, 0.5)),
        Some((usize::MAX, 0.5)),
        Some((24_000, f64::NAN)),
        Some((24_000, f64::INFINITY)),
    ] {
        r.restore_sono(id, &with(Some((24_000, 0.5))));
        r.restore_sono(id, &with(bad));
        assert_eq!(r.fixed(id), None, "{bad:?}");
    }
    // JSON: a string fraction does not parse; `null` loads unfixed.
    let mut v = serde_json::to_value(with(Some((24_000, 0.5)))).unwrap();
    v["fixed_v"] = serde_json::json!([24_000, "NaN"]);
    assert!(serde_json::from_value::<SonoState>(v.clone()).is_err());
    v["fixed_v"] = serde_json::Value::Null;
    let st: SonoState = serde_json::from_value(v).unwrap();
    assert_eq!(st.fixed_v, None);
    // An out-of-range fraction on a marker is accepted (only where it returns when freed
    // off screen).
    r.restore_sono(id, &with(Some((20_000, 7.0))));
    assert_eq!(r.fixed(id), Some(20_000), "fraction 7.0 accepted");
    let _ = std::fs::remove_dir_all(&d);
}

/// A WF window and the sonogram of the same document share the V markers. A hide in one
/// window drops the lock of the other: after the show only the window that hid the markers
/// has its lock back. KNOWN LIMITATION — pinned here, reported, not a requirement.
#[test]
fn wf_and_sono_of_one_document_known_limitation() {
    let d = tmp("cross");
    let mut r = Run::new();
    let id = sono_doc(&mut r, &d, 45);
    r.a.handle_action(id, ViewAction::OpenWave);
    r.frames(4);
    r.settle_wave(id);
    let sel = r.sel(id);
    // The sonogram fixes 24 000, the WF locks 20 000.
    let st = SonoState {
        fixed_v: Some((24_000, 0.9)),
        ..r.sono(id).session_state()
    };
    r.restore_sono(id, &st);
    r.wave(id).set_locked(Some(20_000));
    r.frames(2);
    assert_eq!(r.fixed(id), Some(24_000));
    assert_eq!(r.wave(id).locked_marker(), Some(20_000));

    // Hide / show in the WF window.
    let wr = r.wave(id).plot_rect();
    let wp = pos2(wr.left() + wr.width() * 0.97, wr.center().y + 20.0);
    r.double_click(wp);
    assert_eq!(r.sel(id).time, None, "hidden from the WF");
    r.double_click(wp);
    assert_eq!(r.sel(id).time, sel.time, "shown from the WF");
    assert_eq!(
        r.wave(id).locked_marker(),
        Some(20_000),
        "the WF's own lock back"
    );
    // Limitation: the sonogram's fixed marker is gone.
    assert_eq!(r.fixed(id), None, "LIMITATION: sonogram fix lost");

    // The other way: hide / show in the sonogram (a point clear of the WF window).
    let st = SonoState {
        fixed_v: Some((24_000, 0.9)),
        ..r.sono(id).session_state()
    };
    r.restore_sono(id, &st);
    assert_eq!(r.fixed(id), Some(24_000));
    // The WF window covers the sonogram: raise the document's window first.
    r.a.raise.push(doc_window_id(id));
    r.frames(3);
    let sp = sono_empty(&r, id);
    r.double_click(sp);
    assert_eq!(r.sel(id).time, None, "hidden from the sonogram");
    r.double_click(sp);
    assert_eq!(r.sel(id).time, sel.time, "shown from the sonogram");
    assert_eq!(r.fixed(id), Some(24_000), "the sonogram's own fix back");
    assert_eq!(
        r.wave(id).locked_marker(),
        None,
        "LIMITATION: the WF lock lost"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// FSK-2 → phase detector, opened as a WF window (Hz scale).
fn pd_window(r: &mut Run, d: &Path) -> (DocId, DocId) {
    let p = sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1500.0,
        shift: 400.0,
        levels: 2,
        baud: 50.0,
        len: 16_000,
        amp: 0.5,
        complex: false,
        seed: 5,
    };
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), 25.0, 6);
    let path = d.join("fsk.wav");
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    let src = r.open(&path);
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(0, 16_000)
        .with_freq(1000.0, 2000.0);
    let n = r.a.graph.len();
    r.a.start_op(src, Operation::new(OpKind::PhaseDetector), OpenAs::Wave);
    r.pump("phase detector", |a| a.graph.len() == n + 1);
    let pd = *r.a.graph.ids().last().unwrap();
    r.frames(3);
    r.settle_wave(pd);
    (src, pd)
}

/// A point in the WF plot clear of the markers.
fn wf_empty(r: &mut Run, pd: DocId) -> Pos2 {
    let rect = r.wave(pd).plot_rect();
    pos2(
        rect.left() + rect.width() * 0.93,
        rect.top() + rect.height() * 0.5,
    )
}

const M: [Option<f64>; 2] = [Some(1300.0), Some(1700.0)];

/// Undo / Redo chain mixing V, H, a fix and real double-click hide / show in the
/// phase-detector WF window.
#[test]
fn pd_undo_redo_chain_with_hide_show() {
    let d = tmp("chain");
    let mut r = Run::new();
    let (_, pd) = pd_window(&mut r, &d);
    r.wave(pd).set_h_markers(M); // step 1: H
    r.commit();
    r.settle_sel(pd, Selection::default().with_time(1000, 5000)); // step 2: V
    r.wave(pd).set_h_fixed(Some(1700.0));
    r.wave(pd).set_locked(Some(1000));
    r.frames(2);
    r.commit();
    let p = wf_empty(&mut r, pd);
    r.double_click(p); // step 3: hide
    assert_eq!(r.sel(pd).time, None, "hidden");
    assert_eq!(r.wave(pd).h_markers(), [None, None]);
    r.double_click(p); // step 4: show
    assert_eq!(r.sel(pd).time, Some((1000, 5000)));
    assert_eq!(r.wave(pd).h_markers(), M);
    assert_eq!(r.wave(pd).h_fixed(), Some(1700.0), "show: H fixed");
    assert_eq!(r.wave(pd).locked_marker(), Some(1000), "show: V locked");

    r.command(Command::Undo); // undo the show
    assert_eq!(r.sel(pd).time, None, "Undo of the show: hidden");
    assert_eq!(r.wave(pd).h_markers(), [None, None]);
    assert_eq!(r.wave(pd).h_fixed(), None);
    r.command(Command::Undo); // undo the hide
    assert_eq!(r.sel(pd).time, Some((1000, 5000)), "Undo of the hide");
    assert_eq!(r.wave(pd).h_markers(), M);
    assert_eq!(
        r.wave(pd).h_fixed(),
        Some(1700.0),
        "markers brought back by Undo come back fixed"
    );
    r.command(Command::Redo); // hide again
    assert_eq!(r.wave(pd).h_markers(), [None, None]);
    r.command(Command::Redo); // show again
    assert_eq!(r.wave(pd).h_markers(), M);
    assert_eq!(
        r.wave(pd).h_fixed(),
        Some(1700.0),
        "Redo of the show: fixed"
    );
    r.command(Command::Undo);
    r.command(Command::Undo);
    r.command(Command::Undo); // undo the V step
    assert_ne!(r.sel(pd).time, Some((1000, 5000)), "V step undone");
    assert_eq!(r.wave(pd).h_markers(), M);
    assert_eq!(r.wave(pd).h_fixed(), Some(1700.0), "V Undo keeps the H fix");
    r.command(Command::Redo);
    assert_eq!(r.sel(pd).time, Some((1000, 5000)));
    assert_eq!(r.wave(pd).h_fixed(), Some(1700.0), "V Redo keeps the H fix");
    // And the double-click still works after the Undo chain (stashes consistent).
    r.double_click(p);
    assert_eq!(r.wave(pd).h_markers(), [None, None], "hidden again");
    r.double_click(p);
    assert_eq!(r.wave(pd).h_markers(), M);
    assert_eq!(r.wave(pd).h_fixed(), Some(1700.0), "fixed after the chain");
    let _ = std::fs::remove_dir_all(&d);
}

/// Observed behaviour of the V lock through an Undo of a hide: DocState holds no V lock, so
/// the V markers brought back by Undo come back unlocked (the H fix does come back). Pinned
/// and reported.
#[test]
fn pd_undo_of_a_hide_and_the_v_lock() {
    let d = tmp("vlock");
    let mut r = Run::new();
    let (_, pd) = pd_window(&mut r, &d);
    r.wave(pd).set_h_markers(M);
    r.commit();
    r.settle_sel(pd, Selection::default().with_time(1000, 5000));
    r.wave(pd).set_h_fixed(Some(1300.0));
    r.wave(pd).set_locked(Some(5000));
    r.frames(2);
    r.commit();
    let p = wf_empty(&mut r, pd);
    r.double_click(p);
    r.command(Command::Undo);
    assert_eq!(r.sel(pd).time, Some((1000, 5000)));
    assert_eq!(r.wave(pd).h_fixed(), Some(1300.0), "H fix back by Undo");
    let v_lock_after_undo = r.wave(pd).locked_marker();
    // Pin: the V lock does not come back by Undo.
    assert_eq!(
        v_lock_after_undo, None,
        "observed: V lock not restored by Undo"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// A fix made right after an H step: Undo of that step turns the markers off, Redo brings
/// them back. Observed: unfixed (the step's `after` predates the fix). A free made after a
/// step and Undo of an unrelated (V) step: observed — the marker is fixed again. Both pinned
/// and reported.
#[test]
fn pd_fix_vs_undo_redo_of_its_own_step() {
    let d = tmp("ownstep");
    let mut r = Run::new();
    let (_, pd) = pd_window(&mut r, &d);
    r.wave(pd).set_h_markers(M);
    r.commit();
    r.wave(pd).set_h_fixed(Some(1700.0));
    r.frames(2);
    r.commit();
    r.command(Command::Undo);
    assert_eq!(r.wave(pd).h_markers(), [None, None], "Undo of the H step");
    r.command(Command::Redo);
    assert_eq!(r.wave(pd).h_markers(), M, "Redo");
    let after_redo = r.wave(pd).h_fixed();

    // Free after a V step, then Undo of that V step.
    r.wave(pd).set_h_fixed(Some(1700.0));
    r.frames(2);
    r.commit();
    r.settle_sel(pd, Selection::default().with_time(2000, 6000));
    r.wave(pd).set_h_fixed(None);
    r.frames(2);
    r.commit();
    r.command(Command::Undo);
    assert_ne!(r.sel(pd).time, Some((2000, 6000)), "V step undone");
    let after_free_undo = r.wave(pd).h_fixed();
    eprintln!(
        "OBSERVED: Redo of own step → {after_redo:?}; free then Undo of V → {after_free_undo:?}"
    );
    assert_eq!(
        after_redo, None,
        "observed: Redo of its own step brings it back unfixed"
    );
    assert_eq!(
        after_free_undo,
        Some(1700.0),
        "observed: Undo of an unrelated V step fixes a freed marker again"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// A closed WF document: its fixed H marker and V lock are in the closed record; Undo of the
/// close reopens it fixed / locked.
#[test]
fn pd_close_and_undo_keeps_fix_and_lock() {
    let d = tmp("close");
    let mut r = Run::new();
    let (_, pd) = pd_window(&mut r, &d);
    r.wave(pd).set_h_markers(M);
    r.commit();
    r.settle_sel(pd, Selection::default().with_time(1000, 5000));
    r.wave(pd).set_h_fixed(Some(1300.0));
    r.wave(pd).set_locked(Some(5000));
    r.frames(2);
    r.commit();
    r.a.close_docs(&[pd], Some("close pd".into()));
    r.frames(2);
    assert!(!r.a.graph.contains(pd));
    let view = &r.a.history.closed[&pd].record.view;
    assert_eq!(view["wave"]["hist_fixed"], serde_json::json!(1300.0));
    assert_eq!(view["wave"]["locked"], serde_json::json!(5000));
    r.command(Command::Undo);
    r.pump("reopen", |a| a.graph.contains(pd) && !a.history.busy());
    r.frames(3);
    r.settle_wave(pd);
    assert_eq!(r.wave(pd).h_markers(), M);
    assert_eq!(r.wave(pd).h_fixed(), Some(1300.0), "reopened fixed");
    assert_eq!(r.wave(pd).locked_marker(), Some(5000), "reopened locked");
    // Redo of the close, Undo again: still fixed.
    r.command(Command::Redo);
    r.pump("close", |a| !a.graph.contains(pd) && !a.history.busy());
    r.command(Command::Undo);
    r.pump("reopen 2", |a| a.graph.contains(pd) && !a.history.busy());
    r.frames(3);
    r.settle_wave(pd);
    assert_eq!(r.wave(pd).h_fixed(), Some(1300.0), "second reopen");
    assert_eq!(
        r.wave(pd).locked_marker(),
        Some(5000),
        "second reopen: locked"
    );
    // Hide / show still work on the reopened window.
    let p = wf_empty(&mut r, pd);
    r.double_click(p);
    assert_eq!(r.wave(pd).h_markers(), [None, None]);
    r.double_click(p);
    assert_eq!(
        r.wave(pd).h_fixed(),
        Some(1300.0),
        "hide / show after reopen"
    );
    assert_eq!(r.wave(pd).locked_marker(), Some(5000));
    let _ = std::fs::remove_dir_all(&d);
}

/// A session snapshot taken while the phase-detector WF's markers are hidden: restored,
/// nothing is fixed or locked, no markers. The saving app shows them back fixed.
#[test]
fn pd_session_while_hidden() {
    let d = tmp("pdsess");
    let mut r = Run::new();
    let (_, pd) = pd_window(&mut r, &d);
    r.wave(pd).set_h_markers(M);
    r.commit();
    r.settle_sel(pd, Selection::default().with_time(1000, 5000));
    r.wave(pd).set_h_fixed(Some(1700.0));
    r.wave(pd).set_locked(Some(1000));
    r.frames(2);
    r.commit();
    let p = wf_empty(&mut r, pd);
    r.double_click(p);
    let mut s = r.snapshot_restore(2);
    s.pump("wf", |a| a.views.values().any(|v| v.wave.is_some()));
    s.frames(3);
    let pd2 = *s.a.graph.ids().last().unwrap();
    assert_eq!(s.wave(pd2).h_markers(), [None, None]);
    assert_eq!(s.wave(pd2).h_fixed(), None);
    assert_eq!(s.wave(pd2).locked_marker(), None);
    // Saved again shown: the reload has it fixed.
    r.double_click(p);
    assert_eq!(r.wave(pd).h_fixed(), Some(1700.0));
    let mut s = r.snapshot_restore(2);
    s.pump("wf", |a| a.views.values().any(|v| v.wave.is_some()));
    s.frames(3);
    let pd2 = *s.a.graph.ids().last().unwrap();
    assert_eq!(s.wave(pd2).h_markers(), M);
    assert_eq!(s.wave(pd2).h_fixed(), Some(1700.0));
    let _ = std::fs::remove_dir_all(&d);
}
