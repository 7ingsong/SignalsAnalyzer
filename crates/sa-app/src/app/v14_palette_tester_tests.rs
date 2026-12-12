//! V-14 tester suite, application workflows (`SaApp`):
//!
//! * the VMW's default palette by source: FSK-2 → Phase detector WF (Hz) → SA violet; the
//!   recording's own WF and an Envelope (amplitude) WF → SA red; `- VMW -` of an ACF window
//!   opens the source's VMW with the source's default (ACF of the PD output → SA violet, ACF
//!   of the recording → SA red);
//! * the sonogram: default palette unchanged (SA); its colour-strip menu (right click) lists
//!   the 7 palettes; SA red / SA violet chosen there are the sonogram's only — the VMW defaults
//!   stay, and are still marked as defaults;
//! * Save Session → Open Session: a palette picked in the VMW strip menu (a real click) and a
//!   default, with the sonogram's palette; the same session with `palette_default` removed
//!   and the old default SA (a pre-V-14 session) restores SA's defaults.

use super::*;
use crate::loader::LoadSource;
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, Shape, pos2};
use sa_render::Palette;
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

struct Run {
    a: SaApp,
    time: f64,
}

fn flat(s: &Shape, out: &mut Vec<Shape>) {
    match s {
        Shape::Vec(v) => v.iter().for_each(|s| flat(s, out)),
        s => out.push(s.clone()),
    }
}

fn find_text(sh: &[Shape], want: &str) -> Option<Rect> {
    sh.iter().find_map(|s| match s {
        Shape::Text(t) if t.galley.text() == want => {
            Some(Rect::from_min_size(t.pos, t.galley.size()))
        }
        _ => None,
    })
}

impl Run {
    fn new() -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, Default::default()),
            time: 0.0,
        }
    }

    fn shot(&mut self, events: Vec<Event>) -> Vec<Shape> {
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
        let mut v = Vec::new();
        for c in &out.shapes {
            flat(&c.shape, &mut v);
        }
        out.drop_without_applying_deltas();
        v
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            let _ = self.shot(Vec::new());
        }
    }

    fn click(&mut self, at: Pos2, b: PointerButton) {
        self.time += 1.0;
        let ev = |pressed| Event::PointerButton {
            pos: at,
            button: b,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let _ = self.shot(vec![Event::PointerMoved(at)]);
        let _ = self.shot(vec![ev(true)]);
        let _ = self.shot(vec![ev(false)]);
    }

    /// Right click at `strip`, check the menu lists every palette, click `name`.
    fn strip_menu_pick(&mut self, strip: Pos2, name: &str) {
        self.click(strip, PointerButton::Secondary);
        let sh = self.shot(Vec::new());
        for p in Palette::ALL {
            assert!(
                find_text(&sh, p.name()).is_some(),
                "palette {} in the menu",
                p.name()
            );
        }
        let at = find_text(&sh, name).unwrap_or_else(|| panic!("{name} in the menu"));
        self.click(at.center(), PointerButton::Primary);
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

    /// Run `kind` on `src` (its V markers / band as set) → the new document.
    fn op(&mut self, src: DocId, kind: OpKind, open: OpenAs) -> DocId {
        let n = self.a.graph.len();
        self.a.start_op(src, Operation::new(kind), open);
        self.pump("op", |a| a.graph.len() == n + 1);
        self.frames(4);
        *self.a.graph.ids().last().unwrap()
    }

    /// The VMW of `id` (the `- VMW -` action) with the V markers at 0.1 s … 0.12 s.
    fn open_vmw(&mut self, id: DocId) {
        self.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(800, 960);
        self.a.handle_action(id, ViewAction::Vmw);
        self.settle_vmw(id);
        assert!(self.wave(id).in_vmw());
    }

    fn saved(&mut self, id: DocId) -> (Option<Palette>, Option<bool>) {
        let st = self.vmw(id).session_state();
        (st.palette, st.palette_default)
    }

    /// The middle of the VMW colour strip of `id`.
    fn vmw_strip(&mut self, id: DocId) -> Pos2 {
        let rr = self.vmw(id).raster_rect();
        let left = rr.right() + crate::ui_kit::BAR + crate::color_strip::STRIP_GAP;
        pos2(left + crate::color_strip::STRIP_W / 2.0, rr.center().y)
    }

    /// The middle of the sonogram colour strip of `id`.
    fn sono_strip(&self, id: DocId) -> Pos2 {
        let plot = self.a.views[&id].sono.last_plot();
        pos2(
            plot.right() + crate::color_strip::STRIP_GAP + crate::color_strip::STRIP_W / 2.0,
            plot.center().y,
        )
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-v14pal-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// FSK-2 1300 / 1700 Hz at 50 Bd, 5 s, 30 dB SNR, as a float WAV; the app with it open.
fn fsk_app(d: &Path) -> (Run, DocId) {
    let p = sa_gen::FskParams {
        sample_rate: SR,
        carrier: 1500.0,
        shift: 400.0,
        levels: 2,
        baud: 50.0,
        len: 40_000,
        amp: 0.5,
        complex: false,
        seed: 3,
    };
    let x = sa_gen::add_awgn(&sa_gen::fsk(&p), 30.0, 9);
    let path = d.join("fsk.wav");
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    let mut r = Run::new();
    r.a.start_load(path, LoadSource::Wav(ChannelSelection::LEFT));
    r.pump("open", |a| a.graph.len() == 1);
    let src = r.a.graph.ids()[0];
    r.frames(3);
    (r, src)
}

/// The phase detector of the whole recording, 1000…2000 Hz.
fn pd_of(r: &mut Run, src: DocId) -> DocId {
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(0, 40_000)
        .with_freq(1000.0, 2000.0);
    let pd = r.op(src, OpKind::PhaseDetector, OpenAs::Wave);
    assert!(r.wave(pd).hz_scale, "Hz scale after the phase detector");
    pd
}

/// VMW opened from the PD WF → SA violet; from the recording's WF and from an Envelope
/// (amplitude) WF → SA red; all marked as defaults.
#[test]
fn default_by_source_pd_amplitude_envelope() {
    let d = tmp("src");
    let (mut r, src) = fsk_app(&d);
    let pd = pd_of(&mut r, src);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(0, 40_000);
    let env = r.op(src, OpKind::Envelope, OpenAs::Wave);
    assert!(!r.wave(env).hz_scale, "the envelope is not in Hz");
    for (id, want, what) in [
        (pd, Palette::SaVmwPhase, "phase detector"),
        (src, Palette::SaVmwRed, "recording"),
        (env, Palette::SaVmwRed, "envelope"),
    ] {
        r.open_vmw(id);
        assert_eq!(r.vmw(id).palette(), want, "{what}");
        assert_eq!(r.saved(id), (Some(want), Some(true)), "{what}");
    }
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// `- VMW -` of an ACF window opens the source's VMW in the source's default: SA violet for
/// the ACF of the PD output, SA red for the ACF of the recording.
#[test]
fn default_when_opened_from_the_acf() {
    let d = tmp("acf");
    let (mut r, src) = fsk_app(&d);
    let pd = pd_of(&mut r, src);
    for (id, want, what) in [
        (pd, Palette::SaVmwPhase, "ACF of the PD output"),
        (src, Palette::SaVmwRed, "ACF of the recording"),
    ] {
        r.a.graph.get_mut(id).unwrap().selection = Selection::default().with_time(8000, 16_000);
        let acf = r.op(id, OpKind::Acf, OpenAs::Lag);
        assert_eq!(r.a.graph.live_parent(acf), Some(id), "{what}");
        r.a.handle_action(acf, ViewAction::VmwPeriod(0.02));
        r.settle_vmw(id);
        assert!(r.wave(id).in_vmw(), "{what}: the source in VMW");
        assert!(
            (r.vmw(id).period() - 0.02).abs() < 1e-12,
            "{what}: TS from the ACF"
        );
        assert_eq!(r.vmw(id).palette(), want, "{what}");
        assert_eq!(r.saved(id), (Some(want), Some(true)), "{what}");
    }
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// The sonogram keeps SA as its default; its strip menu lists the 7 palettes; SA red / SA
/// violet picked there change the sonogram only — the VMW of the same document and of the PD
/// output keep their defaults (and stay marked as defaults).
#[test]
fn sonogram_menu_does_not_touch_the_vmw_default() {
    let d = tmp("sono");
    let (mut r, src) = fsk_app(&d);
    assert_eq!(
        r.a.views[&src].body,
        OpenAs::Sonogram,
        "a recording opens as sonogram"
    );
    assert_eq!(
        r.a.views[&src].sono.palette,
        Palette::Sa,
        "sonogram default"
    );
    let at = r.sono_strip(src);
    r.strip_menu_pick(at, "SA red");
    assert_eq!(r.a.views[&src].sono.palette, Palette::SaVmwRed);
    let pd = pd_of(&mut r, src);
    r.open_vmw(src);
    r.open_vmw(pd);
    assert_eq!(r.saved(src), (Some(Palette::SaVmwRed), Some(true)));
    assert_eq!(r.saved(pd), (Some(Palette::SaVmwPhase), Some(true)));
    // SA violet in the sonogram (its window raised above the WF windows): the recording's
    // VMW stays SA red, still a default.
    r.a.raise.push(doc_window_id(src));
    r.frames(3);
    let at = r.sono_strip(src);
    r.strip_menu_pick(at, "SA violet");
    assert_eq!(r.a.views[&src].sono.palette, Palette::SaVmwPhase);
    r.frames(3);
    assert_eq!(r.saved(src), (Some(Palette::SaVmwRed), Some(true)));
    assert_eq!(r.saved(pd), (Some(Palette::SaVmwPhase), Some(true)));
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
    let _ = std::fs::remove_dir_all(&d);
}

/// Save Session → Open Session with a VMW palette picked in the strip menu (real clicks) on
/// the recording (Inferno) and the PD's default; the sonogram's SA violet comes back too.
/// The same session made "pre-V-14" (no `palette_default`, palette SA) restores the defaults.
#[test]
fn sessions_through_the_app() {
    let d = tmp("ses");
    let (mut r, src) = fsk_app(&d);
    let at = r.sono_strip(src);
    r.strip_menu_pick(at, "SA violet");
    let pd = pd_of(&mut r, src);
    r.open_vmw(src);
    r.open_vmw(pd);
    let at = r.vmw_strip(src);
    r.strip_menu_pick(at, "Inferno");
    assert_eq!(r.saved(src), (Some(Palette::Inferno), Some(false)));
    assert_eq!(r.saved(pd), (Some(Palette::SaVmwPhase), Some(true)));
    let snap = r.a.session_snapshot();
    let json = serde_json::to_value(&snap).unwrap();
    let choices: Vec<_> = snap
        .sources
        .iter()
        .map(|s| sa_session::SourceChoice::Use(s.path.clone()))
        .collect();
    let restore = |json: serde_json::Value| -> (Run, DocId, DocId) {
        let s: sa_session::Session = serde_json::from_value(json).expect("session parses");
        let mut q = Run::new();
        q.a.restore_session(s, choices.clone());
        q.pump("restore", |a| {
            a.graph.len() == 2
                && a.views
                    .values()
                    .all(|v| v.wave.as_ref().is_some_and(|w| w.in_vmw()))
        });
        let ids = q.a.graph.ids();
        let (a, b) = (ids[0], ids[1]);
        q.settle_vmw(a);
        q.settle_vmw(b);
        assert!(q.a.errors.is_empty(), "{:?}", q.a.errors);
        (q, a, b)
    };
    let (mut q, s2, p2) = restore(json.clone());
    assert!(q.wave(p2).hz_scale && !q.wave(s2).hz_scale);
    assert_eq!(q.saved(s2), (Some(Palette::Inferno), Some(false)));
    assert_eq!(q.saved(p2), (Some(Palette::SaVmwPhase), Some(true)));
    assert_eq!(q.a.views[&s2].sono.palette, Palette::SaVmwPhase, "sonogram");
    // Pre-V-14: no `palette_default`, the old default SA everywhere → SA's VMW defaults.
    let mut old = json;
    let n = edit_vmw(&mut old, &|m| {
        m.remove("palette_default");
        m.insert("palette".into(), serde_json::json!("Sa"));
    });
    assert_eq!(n, 2, "two VMW states");
    let (mut q, s3, p3) = restore(old.clone());
    assert_eq!(q.saved(s3), (Some(Palette::SaVmwRed), Some(true)));
    assert_eq!(q.saved(p3), (Some(Palette::SaVmwPhase), Some(true)));
    // Pre-V-14 with a non-SA palette: kept, a choice.
    let mut old2 = old;
    edit_vmw(&mut old2, &|m| {
        m.insert("palette".into(), serde_json::json!("Green"));
    });
    let (mut q, s4, p4) = restore(old2);
    assert_eq!(q.saved(s4), (Some(Palette::Green), Some(false)));
    assert_eq!(q.saved(p4), (Some(Palette::Green), Some(false)));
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
