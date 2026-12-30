//! U-19: a window made by an operation opens with the sonogram display settings of the window
//! it came from (SizeFFT, Shear, WinF, Image / Top / ALC, palette, HRes…), clamped to what is
//! valid for the result; the Harmonics (X^N) window too. Redo and sessions keep the window's
//! own saved settings; ACF / CCF (Lag) results keep their own view.

use super::*;
use crate::loader::LoadSource;
use crate::sonogram_view::SonoSettings;
use sa_analysis::{OpKind, Operation};
use sa_dsp::WindowKind;
use sa_render::{LevelMap, Palette};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;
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

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.time += 0.03;
            let ctx = self.a.ctx.clone();
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, SCREEN)),
                time: Some(self.time),
                ..Default::default()
            };
            let mut f = eframe::Frame::_new_kittest();
            let out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
            out.drop_without_applying_deltas();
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

    fn settings(&self, id: DocId) -> SonoSettings {
        self.a.views[&id].sono.settings()
    }

    fn set(&mut self, id: DocId, s: &SonoSettings) {
        self.a.views.get_mut(&id).unwrap().sono.set_settings(s);
    }

    fn range(&self, id: DocId) -> [f64; 4] {
        self.a.views[&id].sono.session_state().range.unwrap()
    }

    fn plot_w(&self, id: DocId) -> f64 {
        f64::from(self.a.views[&id].sono.last_plot().width())
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u19-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A QPSK recording from sa-gen at 8 kHz, `len` samples.
fn wav(d: &Path, name: &str, len: usize) -> PathBuf {
    let p = sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1800.0,
        baud: 1200.0,
        len,
        amp: 0.3,
        complex: false,
        seed: 19,
    };
    let x = sa_gen::add_awgn(&sa_gen::shaped(&p), 30.0, 20);
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

/// The forum case: Shear Size/16, SizeFFT 2048, Blackman-Harris… and a fixed Top / Image,
/// ALC off, another palette, HRes on, blocky drawing.
fn custom() -> SonoSettings {
    SonoSettings {
        fft_size: 2048,
        hop: 128,
        hop_ratio: Some(16),
        window: WindowKind::Kaiser { beta: 4.5 },
        beta: 4.5,
        map: LevelMap {
            top_db: 72.5,
            range_db: 40.0,
            alc: false,
        },
        palette: Palette::Inferno,
        auto_level: false,
        edge_hz: None,
        hres: true,
        level_scale: crate::sonogram_view::LEVEL_SCALE_SA,
        range_auto: false,
        interp: false,
        avg: 1,
    }
}

/// Copy fragment between the V markers: the new window has the source's settings (also the
/// fixed Top: a Copy keeps the levels), and SA's time scale with the inherited Shear (one FFT column per point: the burst at the same
/// stretch as in the source); a further operation on the copy keeps them again.
#[test]
fn copy_fragment_keeps_display_settings() {
    let d = tmp("copy");
    let mut r = Run::new();
    let src = r.open(&wav(&d, "a.wav", 80_000));
    r.frames(3);
    r.set(src, &custom());
    r.frames(3);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(20_000, 36_000);
    let copy = r.run_op(src, Operation::new(OpKind::Copy));
    r.frames(4);
    assert_eq!(r.settings(copy), custom(), "Copy fragment");
    // SA's scale with Shear 128 at 8 kHz: 16 ms per point (the 2 s copy is wider than the
    // window, shown from its start).
    let [t0, t1, ..] = r.range(copy);
    let want = r.plot_w(copy) * 128.0 / SR;
    assert!(t0.abs() < 1e-9, "t0 {t0}");
    assert!(
        ((t1 - t0) - want).abs() < 1e-6 * want,
        "{} vs {want}",
        t1 - t0
    );
    // The next operation on the copy (a shift) keeps them too.
    let mut op = Operation::new(OpKind::Shift);
    op.params.hz = Some(100.0);
    let shifted = r.run_op(copy, op);
    r.frames(3);
    assert_eq!(r.settings(shifted), custom(), "Shift of the copy");
    let _ = std::fs::remove_dir_all(&d);
}

/// A burst much shorter than the source's SizeFFT: SizeFFT at most a quarter of its length
/// (several columns), the hop in samples kept (an explicit Shear now), the rest kept; it
/// opens at SA's scale with that hop.
#[test]
fn short_copy_clamps_size_fft_and_keeps_the_stretch() {
    let d = tmp("clamp");
    let mut r = Run::new();
    let src = r.open(&wav(&d, "a.wav", 80_000));
    r.frames(3);
    let big = SonoSettings {
        fft_size: 16384,
        hop: 1024,
        ..custom()
    };
    r.set(src, &big);
    r.frames(2);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(10_000, 13_000);
    let copy = r.run_op(src, Operation::new(OpKind::Copy));
    r.frames(3);
    let s = r.settings(copy);
    assert_eq!((s.fft_size, s.hop, s.hop_ratio), (512, 1024, None));
    assert_eq!(
        SonoSettings {
            fft_size: big.fft_size,
            hop: big.hop,
            hop_ratio: big.hop_ratio,
            ..s
        },
        big
    );
    let [t0, t1, ..] = r.range(copy);
    let want = r.plot_w(copy) * 1024.0 / SR;
    assert!(
        ((t1 - t0) - want).abs() < 1e-6 * want,
        "{} vs {want}",
        t1 - t0
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Resample to 16 kHz: SizeFFT and Shear taken over in samples as in the source (2048,
/// Size/16 — so half the seconds per column), and the U-4 time span still taken
/// over (the same seconds).
#[test]
fn resample_keeps_size_fft_and_shear_in_samples() {
    let d = tmp("resample");
    let mut r = Run::new();
    let src = r.open(&wav(&d, "a.wav", 16_000));
    r.frames(3);
    r.set(src, &custom());
    r.a.views
        .get_mut(&src)
        .unwrap()
        .sono
        .restore_session(&crate::sonogram_view::SonoState {
            range: Some([0.4, 1.4, 0.0, 4000.0]),
            ..Default::default()
        });
    r.frames(2);
    let mut op = Operation::new(OpKind::Resample);
    op.params.sr = Some(16_000.0);
    let rs = r.run_op(src, op);
    r.frames(3);
    let s = r.settings(rs);
    assert_eq!((s.fft_size, s.hop, s.hop_ratio), (2048, 128, Some(16)));
    assert_eq!(
        s,
        custom(),
        "the rest, also the fixed Top (Resample keeps the levels)"
    );
    let [t0, t1, ..] = r.range(rs);
    assert!(
        (t0 - 0.4).abs() < 1e-3 && (t1 - 1.4).abs() < 1e-3,
        "{t0} {t1}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// The fixed Top only for operations that keep the levels: a Copy keeps it, the derivative
/// (and any detector) opens with the automatic level but keeps Image, ALC, palette, HRes,
/// WinF.
#[test]
fn fixed_top_only_for_level_preserving_operations() {
    let d = tmp("top");
    let mut r = Run::new();
    let src = r.open(&wav(&d, "a.wav", 16_000));
    r.frames(3);
    r.set(src, &custom());
    r.a.graph.get_mut(src).unwrap().selection = Selection::default().with_time(2000, 12_000);
    r.frames(2);
    let copy = r.run_op(src, Operation::new(OpKind::Copy));
    r.frames(2);
    let c = r.settings(copy);
    assert!(!c.auto_level && c.map.top_db == 72.5, "Copy: {c:?}");
    for kind in [OpKind::Derivative, OpKind::Envelope] {
        let res = r.run_op(src, Operation::new(kind));
        r.frames(2);
        let s = r.settings(res);
        assert!(s.auto_level, "{kind:?}: automatic level");
        let mut want = custom();
        want.auto_level = true;
        want.map.top_db = 0.0;
        assert_eq!(
            SonoSettings {
                fft_size: want.fft_size,
                hop: want.hop,
                hop_ratio: want.hop_ratio,
                ..s
            },
            want,
            "{kind:?}: the rest kept"
        );
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// The Harmonics (X^N) window: its (q) sonogram (another sample rate, sr_w) opens with the
/// document window's settings, SizeFFT / Shear in samples as in the source (Size/16 stays
/// Size/16), the automatic level (X^N changes
/// the levels). An N change after the user's own edit of the (q) window keeps the edit.
#[test]
fn harmonics_window_keeps_display_settings() {
    let d = tmp("harm");
    let mut r = Run::new();
    let src = r.open(&wav(&d, "a.wav", 16_000));
    r.frames(3);
    r.set(src, &custom());
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(2000, 12_000)
        .with_freq(1000.0, 2600.0);
    r.a.handle_action(src, ViewAction::Harmonics);
    r.frames(4);
    r.pump("X^N", |x| {
        x.harmonics.iter().all(|h| h.q.is_some() && !h.computing)
    });
    r.frames(4);
    let h = r.a.harmonics.last().unwrap();
    let q = &h.q.as_ref().unwrap().signal.info;
    assert!((q.sample_rate - SR).abs() > 1.0, "sr_w {}", q.sample_rate);
    let st = h.session_state().sono.and_then(|s| s.settings).unwrap();
    // In samples as in the source (Size/16 of 2048: hop 128), SizeFFT fitted to the (q)
    // length.
    assert_eq!(st.hop, 128, "Shear in samples (len {})", q.len);
    assert_eq!(
        (st.fft_size, st.hop, st.hop_ratio),
        crate::sonogram_view::clamp_stft(2048, 128, Some(16), q.len)
    );
    let mut want = custom();
    want.auto_level = true;
    want.map.top_db = 0.0;
    assert_eq!(
        SonoSettings {
            fft_size: want.fft_size,
            hop: want.hop,
            hop_ratio: want.hop_ratio,
            ..st
        },
        want
    );
    // The user's own edit of the (q) window, then N = 3: the edit stays.
    let own = SonoSettings {
        fft_size: 256,
        hop: 64,
        hop_ratio: Some(4),
        palette: Palette::Green,
        ..st
    };
    let h = r.a.harmonics.last_mut().unwrap();
    h.sono_mut().unwrap().set_settings(&own);
    h.set_bar(None, Some(3));
    h.dirty = true;
    r.frames(4);
    r.pump("X^3", |x| {
        x.harmonics
            .iter()
            .all(|h| h.q.is_some() && !h.computing && !h.dirty)
    });
    r.frames(4);
    let h = r.a.harmonics.last().unwrap();
    assert_eq!(h.params().0, 3);
    let st = h.session_state().sono.and_then(|s| s.settings).unwrap();
    assert_eq!(st, own, "the (q) window's own edit after an N change");
    let _ = std::fs::remove_dir_all(&d);
}

/// The user's case: X^2 of a long recording at SizeFFT 1024, Shear Size/8 → the (q) window
/// (another sample rate) at SizeFFT 1024, Shear Size/8 — in samples, not converted to an odd
/// Shear like 153 or 49 to keep the seconds.
#[test]
fn harmonics_keeps_size_over_k_in_samples() {
    let d = tmp("harm8");
    let mut r = Run::new();
    let src = r.open(&wav(&d, "a.wav", 160_000));
    r.frames(3);
    let src_set = SonoSettings {
        fft_size: 1024,
        hop: 128,
        hop_ratio: Some(8),
        ..custom()
    };
    r.set(src, &src_set);
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(1000, 159_000)
        .with_freq(1000.0, 2600.0);
    r.a.handle_action(src, ViewAction::Harmonics);
    r.frames(4);
    r.pump("X^N", |x| {
        x.harmonics.iter().all(|h| h.q.is_some() && !h.computing)
    });
    r.frames(4);
    let h = r.a.harmonics.last().unwrap();
    let q = &h.q.as_ref().unwrap().signal.info;
    assert!((q.sample_rate - SR).abs() > 1.0, "sr_w {}", q.sample_rate);
    assert!(q.len >= 4096, "(q) long enough for SizeFFT 1024: {}", q.len);
    let st = h.session_state().sono.and_then(|s| s.settings).unwrap();
    assert_eq!(
        (st.fft_size, st.hop, st.hop_ratio),
        (1024, 128, Some(8)),
        "(q) at {} Hz",
        q.sample_rate
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Results made from module windows of the document: a WF-window LPF (opens as WF) and a
/// Harmonics window opened from PhasePlane take the document's sonogram window settings.
#[test]
fn module_window_results_take_the_document_settings() {
    let d = tmp("module");
    let mut r = Run::new();
    let src = r.open(&wav(&d, "a.wav", 16_000));
    r.frames(3);
    r.set(src, &custom());
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(2000, 12_000)
        .with_freq(1000.0, 2600.0);
    r.frames(2);
    // WF window ▸ LPF.
    let n = r.a.graph.len();
    let mut op = Operation::new(OpKind::Lowpass);
    op.params.cutoff_hz = Some(2500.0);
    r.a.handle_action(src, ViewAction::OpWave(op));
    r.pump("LPF", |a| a.graph.len() == n + 1);
    let lpf = *r.a.graph.ids().last().unwrap();
    r.frames(3);
    assert_eq!(r.a.views[&lpf].body, OpenAs::Wave);
    assert_eq!(r.settings(lpf), custom(), "WF LPF result");
    // PhasePlane ▸ Harmonics.
    r.a.handle_action(src, ViewAction::PhasePlane);
    r.frames(2);
    let pp = r.a.phaseplanes.last().unwrap().id;
    r.a.handle_pp(pp, PpAction::Harmonics);
    r.frames(4);
    r.pump("X^N", |x| {
        !x.harmonics.is_empty() && x.harmonics.iter().all(|h| h.q.is_some() && !h.computing)
    });
    r.frames(3);
    let h = r.a.harmonics.last().unwrap();
    let st = h.session_state().sono.and_then(|s| s.settings).unwrap();
    assert_eq!(
        (st.window, st.palette, st.hres, st.interp, st.map.range_db),
        (
            WindowKind::Kaiser { beta: 4.5 },
            Palette::Inferno,
            true,
            false,
            40.0
        ),
        "Harmonics from PhasePlane"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Redo brings the result back with its own settings (those it had when undone), not the
/// source's current ones; an ACF result (a sonogram document since U-30) takes the source's.
#[test]
fn redo_and_lag_keep_their_own_settings() {
    let d = tmp("redo");
    let mut r = Run::new();
    let src = r.open(&wav(&d, "a.wav", 16_000));
    r.frames(3);
    r.set(src, &custom());
    r.frames(2);
    let mut op = Operation::new(OpKind::Shift);
    op.params.hz = Some(50.0);
    let res = r.run_op(src, op);
    r.frames(3);
    assert_eq!(r.settings(res), custom());
    // The result's own edit, then Undo / Redo of the operation with another source setting.
    let own = SonoSettings {
        palette: Palette::Green,
        ..custom()
    };
    r.set(res, &own);
    r.frames(2);
    let ctx = r.a.ctx.clone();
    r.a.run_command(&ctx, Command::Undo);
    r.frames(2);
    // Undo may first revert the settings edit of the result: undo until it is gone.
    while r.a.graph.contains(res) {
        r.a.run_command(&ctx, Command::Undo);
        r.frames(2);
    }
    // Another SizeFFT in the source, committed without an Undo step (a new step would clear
    // the Redo stack).
    r.set(
        src,
        &SonoSettings {
            fft_size: 512,
            hop: 512,
            hop_ratio: Some(1),
            ..custom()
        },
    );
    let st = r.a.doc_state(src).unwrap();
    r.a.history.set_committed(src, st);
    r.frames(2);
    assert!(r.a.history.redo_label().is_some(), "Redo still available");
    r.a.run_command(&ctx, Command::Redo);
    r.pump("redo", |a| a.graph.contains(res));
    r.frames(3);
    let back = r.settings(res);
    assert_eq!(
        back.fft_size, 2048,
        "Redo must not take over the source's SizeFFT"
    );
    // ACF: a sonogram document since U-30, with the source's sonogram settings (U-19).
    let acf = r.run_op(src, Operation::new(OpKind::Acf));
    r.frames(3);
    assert_eq!(r.a.views[&acf].body, OpenAs::Sonogram);
    assert_eq!(r.settings(acf).fft_size, r.settings(src).fft_size, "ACF");
    let _ = std::fs::remove_dir_all(&d);
}

/// A session restores a derived window's (and a Harmonics window's) own saved settings, not
/// its parent's.
#[test]
fn session_keeps_the_saved_settings() {
    let d = tmp("sess");
    let mut r = Run::new();
    let src = r.open(&wav(&d, "a.wav", 16_000));
    r.frames(3);
    r.set(src, &custom());
    r.a.graph.get_mut(src).unwrap().selection = Selection::default()
        .with_time(2000, 12_000)
        .with_freq(1000.0, 2600.0);
    let res = r.run_op(src, Operation::new(OpKind::Derivative));
    r.frames(2);
    // The result's own settings differ from its parent's.
    let own = SonoSettings {
        fft_size: 256,
        hop: 256,
        hop_ratio: Some(1),
        palette: Palette::Viridis,
        ..custom()
    };
    r.set(res, &own);
    r.a.handle_action(src, ViewAction::Harmonics);
    r.frames(4);
    r.pump("X^N", |x| {
        x.harmonics.iter().all(|h| h.q.is_some() && !h.computing)
    });
    r.frames(4);
    let h_own = SonoSettings {
        fft_size: 512,
        hop: 512,
        hop_ratio: Some(1),
        palette: Palette::Green,
        ..custom()
    };
    let mut hs = r.a.harmonics.last().unwrap().session_state();
    // The (q) window opened with the automatic level (X^N): the fixed Top typed in too.
    hs.sono.as_mut().unwrap().settings = Some(h_own);
    hs.sono.as_mut().unwrap().top_db = Some(h_own.map.top_db);
    r.a.harmonics.last_mut().unwrap().restore_session(&hs);
    r.frames(2);
    r.pump("X^N again", |x| {
        x.harmonics
            .iter()
            .all(|h| h.q.is_some() && !h.computing && !h.dirty)
    });
    r.frames(2);
    let file = d.join("s.sasession");
    r.a.save_session(file.clone());
    r.pump("save", |_| file.exists());
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);

    let mut s = Run::new();
    s.a.open_session(file);
    s.pump("restore", |x| x.graph.len() == 2);
    s.frames(6);
    s.pump("X^N restored", |x| {
        !x.harmonics.is_empty() && x.harmonics.iter().all(|h| h.q.is_some() && !h.computing)
    });
    s.frames(4);
    assert!(s.a.errors.is_empty(), "{:?}", s.a.errors);
    let ids = s.a.graph.ids();
    let (p, c) = (ids[0], ids[1]);
    assert_eq!(s.settings(p), custom(), "parent");
    assert_eq!(
        s.settings(c),
        own,
        "the derived window keeps its own settings"
    );
    let h = s.a.harmonics.last().unwrap();
    let st = h.session_state().sono.and_then(|s| s.settings).unwrap();
    assert_eq!(st, h_own, "Harmonics keeps its own settings");
    let _ = std::fs::remove_dir_all(&d);
}
