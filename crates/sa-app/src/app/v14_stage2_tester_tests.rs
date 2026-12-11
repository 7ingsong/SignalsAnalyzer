//! VMW stage 2 (#14) tester suite, application workflow (V-10 … V-13 through `SaApp`):
//! FSK-2 → Phase detector → its WF window → VMW → the read-out in Hz → Shift + drag row
//! markers (one Undo step) → TS changed (the markers keep their times) → zoom → Save Session →
//! Open Session (the pair, TS and zoom back, no Undo step made by the load) → Undo / Redo →
//! the window closed and reopened by Undo (the pair comes back with it).

use super::*;
use crate::loader::LoadSource;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2};
use std::time::{Duration, Instant};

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
        out.drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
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

    fn wave(&mut self, id: DocId) -> &mut WaveView {
        self.a.views.get_mut(&id).unwrap().wave.as_mut().unwrap()
    }

    fn vmw(&mut self, id: DocId) -> &mut crate::vmw_view::VmwPanel {
        self.wave(id).vmw_mut().expect("a VMW panel")
    }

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
            assert!(t0.elapsed() < Duration::from_secs(60), "VMW raster");
            std::thread::sleep(Duration::from_millis(2));
        }
        self.frames(3);
    }

    /// A left-drag holding `mods`, then a pause (its own Undo step).
    fn drag(&mut self, p0: Pos2, p1: Pos2, mods: Modifiers) {
        let btn = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: mods,
        };
        self.frame(vec![Event::ModifiersChanged(mods)]);
        self.frame(vec![Event::PointerMoved(p0)]);
        self.frame(vec![btn(p0, true)]);
        for k in 1..=6 {
            self.frame(vec![Event::PointerMoved(p0 + (p1 - p0) * (k as f32 / 6.0))]);
        }
        self.frame(vec![btn(p1, false)]);
        self.frame(vec![Event::ModifiersChanged(Modifiers::NONE)]);
        self.frames(2);
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(2);
    }

    fn command(&mut self, c: Command) {
        self.time += 2.0 * crate::history::COALESCE_SECS;
        self.frames(1);
        let ctx = self.a.ctx.clone();
        self.a.run_command(&ctx, c);
        self.frames(3);
    }

    fn rows(&mut self, id: DocId) -> Option<(f64, f64)> {
        self.a
            .views
            .get(&id)
            .and_then(|v| v.wave.as_ref())
            .and_then(|w| w.vmw_panel())
            .and_then(|v| v.row_markers())
    }
}

/// The number in a read-out text `… value <number> Hz`.
fn readout_number(text: &str) -> f64 {
    let v = text.split("value ").nth(1).expect(text);
    v.trim_end_matches(" Hz").trim().parse().expect(text)
}

#[test]
fn workflow_pd_wf_vmw_row_markers_session_undo() {
    let d = std::env::temp_dir().join(format!("sa-v14s2t-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    // FSK-2 1300 / 1700 Hz at 50 Bd, 10 s, 30 dB SNR.
    let p = sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1500.0,
        shift: 400.0,
        levels: 2,
        baud: 50.0,
        len: 80_000,
        amp: 0.5,
        complex: false,
        seed: 11,
    };
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), 30.0, 4);
    let path = d.join("fsk.wav");
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    let mut r = Run::new();
    r.a.start_load(path.clone(), LoadSource::Wav(ChannelSelection::LEFT));
    r.pump("open", |a| a.graph.len() == 1);
    let src = r.a.graph.ids()[0];
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(0, 80_000)
        .with_freq(1000.0, 2000.0);
    r.a.start_op(src, Operation::new(OpKind::PhaseDetector), OpenAs::Wave);
    r.pump("phase detector", |a| a.graph.len() == 2);
    let pd = *r.a.graph.ids().last().unwrap();
    r.frames(4);
    assert!(r.wave(pd).hz_scale, "Hz scale after the phase detector");
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(2);
    r.a.handle_action(pd, ViewAction::Vmw);
    r.settle_vmw(pd);
    // V-13: the read-out over the raster is in Hz and its number is the pixel's value.
    let rect = r.vmw(pd).raster_rect();
    let rh = r.vmw(pd).row_h();
    let y = |row: f32| rect.top() + (row + 0.5) * rh;
    let mut hz_seen = Vec::new();
    for k in 0..6 {
        let at = pos2(
            rect.left() + rect.width() * (0.1 + 0.15 * k as f32),
            y(4.0 + k as f32),
        );
        r.frame(vec![Event::PointerMoved(at)]);
        let v = r.vmw(pd);
        let ro = v.readout().expect("hovered");
        let text = v.readout_text(&ro);
        assert!(text.ends_with(" Hz"), "{text}");
        let val = f64::from(ro.value.expect("a value"));
        let shown = readout_number(&text);
        assert!(
            (shown - val).abs() <= 0.5 + val.abs() * 1e-3,
            "{text} vs {val}"
        );
        hz_seen.push(val);
    }
    println!("VMW read-out of the PD output: {hz_seen:.1?} Hz");
    assert!(
        hz_seen.iter().all(|v| (1100.0..1900.0).contains(v)),
        "PD values near the tones: {hz_seen:?}"
    );
    // V-12: Shift + drag rows 3 → 11: one Undo step, the WF's V markers untouched.
    let ts = r.vmw(pd).period();
    let start = r.vmw(pd).start();
    let sel = r.a.graph.get(pd).unwrap().selection;
    let depth = r.a.history.depth().0;
    let cx = rect.center().x;
    r.drag(pos2(cx, y(3.0)), pos2(cx + 2.0, y(11.0)), Modifiers::SHIFT);
    let pair = r.rows(pd).expect("row markers");
    assert!(
        (pair.0 - (start + 3.0 * ts)).abs() < 1e-9 && (pair.1 - (start + 11.0 * ts)).abs() < 1e-9,
        "{pair:?} (start {start}, TS {ts})"
    );
    assert_eq!(
        r.a.graph.get(pd).unwrap().selection,
        sel,
        "V markers untouched"
    );
    assert_eq!(r.a.history.depth().0, depth + 1, "one Undo step");
    // A new TS, zoom and Peak: none of them is an Undo step; the pair keeps its times.
    {
        let v = r.vmw(pd);
        v.apply_kv("period", "73");
        v.apply_kv("xview", "0.2,0.5");
        v.apply_kv("yzoom", "5");
        v.apply_kv("combine", "peak");
    }
    r.settle_vmw(pd);
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(3);
    assert_eq!(r.rows(pd), Some(pair));
    assert_eq!(
        r.a.history.depth().0,
        depth + 1,
        "TS / zoom are no Undo steps"
    );
    let info = r.vmw(pd).info_text(None);
    let d_rows = (pair.1 - pair.0) / 0.073;
    assert!(
        info.iter()
            .any(|l| l == &format!("dH = {d_rows:.2} rows = {:.6} s", pair.1 - pair.0)),
        "{info:?}"
    );
    // Save Session → Open Session in a fresh app.
    let snap = r.a.session_snapshot();
    let json = serde_json::to_string(&snap).unwrap();
    let s: sa_session::Session = serde_json::from_str(&json).expect("session parses");
    let choices: Vec<_> = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    let mut q = Run::new();
    q.a.restore_session(s, choices);
    q.pump("restore", |a| {
        a.graph.len() == 2
            && a.views
                .values()
                .all(|v| v.wave.is_some() || v.body != OpenAs::Wave)
    });
    let pd2 = *q.a.graph.ids().last().unwrap();
    q.settle_vmw(pd2);
    q.time += 2.0 * crate::history::COALESCE_SECS;
    q.frames(4);
    {
        let v = q.vmw(pd2);
        assert_eq!(v.row_markers(), Some(pair));
        assert!((v.period() - 0.073).abs() < 1e-12, "TS {}", v.period());
        let (x0, xs) = v.x_view();
        assert!(
            (x0 - 0.2).abs() < 1e-12 && (xs - 0.5).abs() < 1e-12,
            "{x0} {xs}"
        );
        assert_eq!(v.row_h(), 5.0);
    }
    assert_eq!(
        q.a.history.depth().0,
        0,
        "loading a session made an Undo step"
    );
    // The restored window reads Hz too.
    let rect2 = q.vmw(pd2).raster_rect();
    q.frame(vec![Event::PointerMoved(rect2.center())]);
    let v = q.vmw(pd2);
    let ro = v.readout().expect("hovered");
    assert!(v.readout_text(&ro).ends_with(" Hz"));
    // Undo / Redo in the first app (TS 73 ms now: the pair is still at its times).
    r.command(Command::Undo);
    assert_eq!(r.rows(pd), None, "Undo takes the pair away");
    r.command(Command::Redo);
    assert_eq!(r.rows(pd), Some(pair), "Redo brings it back");
    // The window closed, then reopened by Undo: the pair comes back with it; one more Undo
    // takes it away, Redo brings it back.
    r.a.close_docs(&[pd], Some("close".into()));
    r.frames(3);
    assert!(!r.a.views.contains_key(&pd));
    r.command(Command::Undo);
    r.pump("reopen", |a| {
        a.views.get(&pd).is_some_and(|v| v.wave.is_some())
    });
    r.frames(4);
    assert_eq!(r.rows(pd), Some(pair), "reopened with its row markers");
    let depth = r.a.history.depth();
    r.time += 2.0 * crate::history::COALESCE_SECS;
    r.frames(4);
    assert_eq!(r.a.history.depth(), depth, "the reopen made no Undo step");
    r.command(Command::Undo);
    assert_eq!(r.rows(pd), None, "the step before the close");
    r.command(Command::Redo);
    assert_eq!(r.rows(pd), Some(pair));
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}
