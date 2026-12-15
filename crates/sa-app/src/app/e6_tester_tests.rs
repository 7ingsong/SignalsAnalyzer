//! Tester, E-6 "Save as real" through the app, in the cases the developer's tests do not
//! chain:
//!
//! 1. the whole workflow: a real PSK signal ISD-corrected in PhasePlane → SaveAs (the derived
//!    I/Q document) → Save As with the Real defaults → reopened → PhasePlane with the file's
//!    own hints: MER within 1 dB of the I/Q document's, the WAV header's rate equal to the
//!    metadata's `sr_out`;
//! 2. the dialog's "Real" settings on edge documents (very short, DC only, a band as wide as
//!    the rate): defaults made without a panic, the warnings, Save enabled only for valid
//!    settings;
//! 3. the save job cancelled during the conversion: no file left.
//!
//! The native file dialog of `start_save` cannot run headless; the save is started here as
//! `start_save` does after it (the document's metadata with its level band, `save_real`).

use super::*;
use crate::loader::LoadSource;
use crate::phaseplane_view::PhasePlaneWin;
use sa_analysis::real_save::{self, RealSaveParams, RealScale, ShiftOrigin};
use sa_core::{Complex32, OpRecord, Signal, SignalParams};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;
const BAUD: f64 = 1000.0;
const FC: f64 = 1800.0;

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
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1400.0, 900.0),
                )),
                time: Some(self.time),
                ..Default::default()
            };
            let mut f = eframe::Frame::_new_kittest();
            let out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
            out.drop_without_applying_deltas();
        }
    }

    fn settle(&mut self, what: &str, done: impl Fn(&SaApp) -> bool) {
        let t0 = Instant::now();
        loop {
            self.frames(1);
            self.a.poll_jobs();
            if done(&self.a) && self.a.jobs.is_empty() {
                return;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(120),
                "{what}: timed out; errors {:?}",
                self.a.errors
            );
            std::thread::sleep(Duration::from_millis(3));
        }
    }

    fn open(&mut self, path: &Path) -> DocId {
        let n = self.a.graph.len();
        self.a
            .start_load(path.to_path_buf(), LoadSource::Wav(ChannelSelection::LEFT));
        let t0 = Instant::now();
        while self.a.graph.len() != n + 1 || !self.a.jobs.is_empty() {
            self.a.poll_jobs();
            assert!(t0.elapsed() < Duration::from_secs(20), "open timed out");
            std::thread::sleep(Duration::from_millis(3));
        }
        *self.a.graph.ids().last().unwrap()
    }

    fn pp(&self) -> &PhasePlaneWin {
        self.a.phaseplanes.last().unwrap()
    }

    fn pp_mut(&mut self) -> &mut PhasePlaneWin {
        self.a.phaseplanes.last_mut().unwrap()
    }

    /// Open a PhasePlane on `doc` with the parameters the app gives it (intrinsic values,
    /// demodulation hints; only n-Ary set, which the ISD output's document does not carry)
    /// and wait for its demodulation (Life, whole record).
    fn demod_as_opened(&mut self, doc: DocId, what: &str) -> f64 {
        self.a.handle_action(doc, ViewAction::PhasePlane);
        self.frames(1);
        {
            let w = self.pp_mut();
            w.params.n_ary = 4;
            w.life = true;
            w.speed = 1.0e6;
            w.dirty = true;
        }
        self.settle(what, |a| {
            let w = a.phaseplanes.last().unwrap();
            (w.result.is_some() || w.error.is_some()) && !w.computing && !w.dirty
        });
        let w = self.pp();
        assert!(w.error.is_none(), "{what}: {:?}", w.error);
        eprintln!(
            "{what}: carrier {} br {} n {} kind {:?} rrc {:?} clock {} mer {:.2}",
            w.params.carrier,
            w.params.br,
            w.params.n_ary,
            w.params.kind,
            w.params.rrc,
            w.params.clock_recovery,
            w.result.as_ref().unwrap().stats.mer_db
        );
        w.result.as_ref().unwrap().stats.mer_db
    }
}

fn tmp_dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-e6-app-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Real QPSK, RRC 0.35, 1000 Bd at 1800 Hz, 8 kHz, 6 s, 30 dB, mild two-path channel.
fn qpsk_wav() -> PathBuf {
    let path = tmp_dir().join("qpsk_mp.wav");
    if path.exists() {
        return path;
    }
    let x = sa_gen::shaped_with(
        &sa_gen::ShapedParams {
            constellation: sa_gen::Constellation::Qpsk,
            pulse: sa_gen::Pulse::rrc(0.35),
            sample_rate: SR,
            carrier: FC,
            baud: BAUD,
            len: (6.0 * SR) as usize,
            amp: 0.3,
            complex: false,
            seed: 71,
        },
        &sa_gen::ShapedExtra {
            channel: vec![(0.0, (1.0, 0.0)), (1.0, (0.3, 0.15))],
            ..sa_gen::ShapedExtra::default()
        },
    );
    let x = sa_gen::add_awgn(&x, 30.0, 72);
    let tmp = path.with_extension(format!("{:?}.wav", std::thread::current().id()));
    sa_io::write_wav_file_meta(&tmp, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
    let _ = std::fs::rename(&tmp, &path);
    path
}

/// The document's metadata as `start_save` builds it.
fn doc_meta_json(a: &SaApp, id: DocId) -> String {
    let node = a.graph.get(id).unwrap();
    let mut meta = sa_analysis::ops::doc_meta(&node.op, &node.params);
    meta.level_band = a.level_band_of(id);
    meta.to_json()
}

/// Save document `id` as real with `p` to `path` in `format` (what `start_save` runs).
fn save_real_job(
    a: &SaApp,
    id: DocId,
    path: &Path,
    format: SaveFormat,
    p: RealSaveParams,
) -> Option<sa_jobs::JobOutcome<JobValue>> {
    let node = a.graph.get(id).unwrap();
    let (samples, sr) = (node.signal.samples.clone(), node.signal.info.sample_rate);
    let meta = Some(doc_meta_json(a, id));
    let path = path.to_path_buf();
    sa_jobs::spawn("save real", move |ctx| {
        loader::save_real(path, samples, sr, format, meta, p, ctx)
    })
    .join()
}

/// The Save As dialog of `id` with Real chosen, after one frame (the defaults made).
fn real_dialog(
    r: &mut Run,
    id: DocId,
    format: SaveFormat,
) -> (RealSaveParams, real_save::RealDefaults) {
    r.a.save_dialog = r.a.save_dialog_for(id, format);
    {
        let d = r.a.save_dialog.as_mut().expect("dialog");
        let real = d.real.as_mut().expect("an I/Q document offers Real");
        assert!(!real.on, "I/Q is the default output");
        real.on = true;
    }
    r.frames(1);
    let d = r.a.save_dialog.as_ref().expect("dialog still open");
    let s = d
        .real
        .as_ref()
        .unwrap()
        .settings
        .as_ref()
        .expect("settings made");
    (s.params(), s.defaults)
}

/// E-6 item 1: ISD-corrected real QPSK → SaveAs → Save As Real (defaults) → reopen →
/// PhasePlane with the file's hints: MER within 1 dB of the I/Q document's.
#[test]
fn workflow_isd_saveas_real_reopen_demod() {
    let mut r = Run::new();
    let src = r.open(&qpsk_wav());
    r.a.handle_action(src, ViewAction::PhasePlane);
    r.frames(1);
    {
        let w = r.pp_mut();
        (w.params.carrier, w.params.br, w.params.n_ary) = (FC, BAUD, 4);
        w.life = true;
        w.speed = 1.0e6;
        w.dirty = true;
    }
    r.settle("first demodulation", |a| {
        let w = a.phaseplanes.last().unwrap();
        (w.result.is_some() || w.error.is_some()) && !w.computing
    });
    let mut acts = Vec::new();
    r.pp_mut().press_auto(1, &mut acts);
    let win = r.pp().id;
    for a in acts {
        r.a.handle_pp(win, a);
    }
    r.settle("Auto", |a| {
        let w = a.phaseplanes.last().unwrap();
        !w.isd.busy && w.corr_on().is_some() && !w.computing && w.shows_corrected()
    });
    let isd_carrier = r.pp().isd.session.as_ref().unwrap().params().carrier;
    let n = r.a.graph.len();
    r.a.handle_pp(win, PpAction::IsdSave);
    r.settle("SaveAs", |a| a.graph.len() == n + 1);
    let iq = *r.a.graph.ids().last().unwrap();
    assert_eq!(
        r.a.graph.get(iq).unwrap().signal.info.kind,
        SignalKind::Complex
    );
    let iq_sr = r.a.graph.get(iq).unwrap().signal.info.sample_rate;
    let mer_iq = r.demod_as_opened(iq, "I/Q document demodulation");
    assert!(mer_iq > 20.0, "I/Q MER {mer_iq:.2}");

    // Save As › Real with its defaults: the shift is the corrector's carrier (real input).
    let (p, def) = real_dialog(&mut r, iq, SaveFormat::WavF32);
    assert_eq!(def.origin, ShiftOrigin::SourceCarrier, "{def:?}");
    assert!(
        (p.shift_hz - isd_carrier).abs() < 1e-9,
        "shift {} vs ISD carrier {isd_carrier}",
        p.shift_hz
    );
    assert_eq!(p.scale, RealScale::Peak(real_save::DEFAULT_PEAK_DBFS));
    assert!(
        real_save::warnings(def.band, &p).is_empty(),
        "{:?}",
        real_save::warnings(def.band, &p)
    );
    let path = tmp_dir().join("wf_real.wav");
    let _ = std::fs::remove_file(&path);
    let out = save_real_job(&r.a, iq, &path, SaveFormat::WavF32, p);
    assert!(
        matches!(
            out,
            Some(sa_jobs::JobOutcome::Done(Ok(JobResult::Saved(_))))
        ),
        "save failed: {:?}",
        out.map(|o| matches!(o, sa_jobs::JobOutcome::Done(_)))
    );

    // The WAV header's rate equals the metadata's sr_out (and the dialog's rate).
    let header_sr = f64::from(sa_io::WavFile::open(&path).unwrap().format().sample_rate);
    let real = r.open(&path);
    let node = r.a.graph.get(real).unwrap();
    assert_eq!(node.signal.info.kind, SignalKind::Real);
    let m = sa_core::DocMeta::parse(&node.op.params["meta"].to_string()).expect("metadata");
    assert!(!m.is_iq());
    assert_eq!(m.op.name, real_save::SAVE_REAL_OP);
    let sr_out = m.op.params["sr_out"].as_f64().unwrap();
    assert_eq!(
        header_sr, sr_out,
        "WAV header {header_sr} Hz vs metadata sr_out {sr_out} Hz (document {iq_sr} Hz)"
    );
    assert_eq!(sr_out, p.sample_rate);
    assert_eq!(node.signal.info.sample_rate, sr_out);
    let carrier = node.params.carrier.expect("carrier kept").value;
    let res =
        r.a.graph
            .get(iq)
            .unwrap()
            .params
            .carrier
            .map_or(0.0, |c| c.value);
    assert!(
        (carrier - (res + p.shift_hz)).abs() < 1e-6,
        "carrier {carrier} vs residual {res} + shift {}",
        p.shift_hz
    );

    // PhasePlane with what the reopened file carries (no parameters set by hand).
    let mer_real = r.demod_as_opened(real, "real file demodulation");
    let w = r.pp();
    assert!(!w.params.clock_recovery, "hint: clock recovery off");
    assert!(w.params.rrc.is_none(), "hint: RRC off");
    assert!(
        (w.params.carrier - carrier).abs() < 1e-6,
        "{}",
        w.params.carrier
    );
    assert_eq!(w.params.n_ary, 4);
    eprintln!("E-6 workflow: I/Q MER {mer_iq:.2} dB, real MER {mer_real:.2} dB, sr {sr_out}");
    assert!(
        (mer_real - mer_iq).abs() <= 1.0,
        "real {mer_real:.2} dB vs I/Q {mer_iq:.2} dB"
    );
    assert!(r.a.errors.is_empty(), "{:?}", r.a.errors);
}

fn insert_iq(a: &mut SaApp, x: Vec<Complex32>, sr: f64, title: &str) -> DocId {
    let s = Signal::new(x.into(), sr, title);
    let op = OpRecord::new("open_file", serde_json::json!({}));
    a.graph.insert(None, op, s, SignalParams::default(), title)
}

/// The dialog's settings function on its own: Save enabled (`true`) only for valid settings.
fn settings_ok(set: &mut RealSettings, doc_sr: f64, format: SaveFormat) -> bool {
    let ctx = egui::Context::default();
    let mut ok = None;
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(800.0, 600.0),
        )),
        ..Default::default()
    };
    let out = ctx.run_ui(input, |ui| {
        ok = Some(SaApp::real_save_settings(ui, set, doc_sr, format));
    });
    out.drop_without_applying_deltas();
    ok.unwrap()
}

fn settings_from(d: real_save::RealDefaults) -> RealSettings {
    RealSettings {
        params: d.params,
        keep: false,
        peak_db: real_save::DEFAULT_PEAK_DBFS,
        defaults: d,
    }
}

/// The samples of a mono WAV file.
fn read_mono(path: &Path) -> Vec<f32> {
    let w = sa_io::WavFile::open(path).unwrap();
    assert_eq!(w.format().channels, 1, "mono");
    let n = w.format().frames;
    w.read_channel_range(0, 0, n).unwrap()
}

fn ctone(n: usize, f: f64, sr: f64, a: f32) -> Vec<Complex32> {
    (0..n)
        .map(|k| {
            let ph = std::f64::consts::TAU * (k as f64 * f / sr).fract();
            Complex32::new(a * ph.cos() as f32, a * ph.sin() as f32)
        })
        .collect()
}

/// E-6 item 2: a very short document (40 samples) and a DC-only one: the dialog makes its
/// defaults without a panic, Save is enabled, and the save writes a real file of the
/// expected length that reopens as real.
#[test]
fn dialog_and_save_on_short_and_dc_documents() {
    let mut r = Run::new();
    let dir = tmp_dir();
    // Very short: no occupied band can be measured (< 64 samples).
    let short = insert_iq(&mut r.a, ctone(40, 500.0, 8000.0, 0.4), 8000.0, "short");
    let (p, def) = real_dialog(&mut r, short, SaveFormat::WavF32);
    assert_eq!(def.band, None);
    assert_eq!(def.origin, ShiftOrigin::QuarterRate);
    assert_eq!(p.sample_rate, 8000.0);
    assert_eq!(p.shift_hz, 2000.0);
    assert!(settings_ok(
        &mut settings_from(def),
        8000.0,
        SaveFormat::WavF32
    ));
    let path = dir.join("short.wav");
    let _ = std::fs::remove_file(&path);
    let out = save_real_job(&r.a, short, &path, SaveFormat::WavF32, p);
    assert!(
        matches!(out, Some(sa_jobs::JobOutcome::Done(Ok(_)))),
        "short save"
    );
    let y = read_mono(&path);
    assert!(
        (y.len() as i64 - 40).abs() <= 2,
        "40 samples in, {} out",
        y.len()
    );
    assert!(y.iter().all(|v| v.is_finite()));

    // DC only: the band is at 0 Hz, the default puts it at 8000/4 = 2000 Hz; the file holds
    // a 2000 Hz tone at −1 dBFS.
    let dc = insert_iq(
        &mut r.a,
        vec![Complex32::new(0.3, -0.2); 16000],
        8000.0,
        "dc",
    );
    let (p, def) = real_dialog(&mut r, dc, SaveFormat::WavPcm16);
    assert_eq!(def.origin, ShiftOrigin::QuarterRate);
    let (lo, hi) = def.band.expect("band of a DC signal");
    assert!(
        lo.abs() <= 8000.0 / 4096.0 * 2.0 && hi.abs() <= 8000.0 / 4096.0 * 2.0,
        "{lo}…{hi}"
    );
    assert_eq!(p.shift_hz, 2000.0);
    assert!(real_save::warnings(def.band, &p).is_empty());
    let path = dir.join("dc.wav");
    let _ = std::fs::remove_file(&path);
    let out = save_real_job(&r.a, dc, &path, SaveFormat::WavPcm16, p);
    assert!(
        matches!(out, Some(sa_jobs::JobOutcome::Done(Ok(_)))),
        "dc save"
    );
    let y = read_mono(&path);
    // The file's peak at −1 dBFS (16-bit quantization aside); the steady part a little lower
    // (the abrupt start and end of the DC ring in the resampler).
    let peak = y.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(
        (20.0 * f64::from(peak).log10() + 1.0).abs() < 0.01,
        "file peak {peak}"
    );
    let mid = &y[y.len() / 4..3 * y.len() / 4];
    let mpk = mid.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    eprintln!("DC → Fs/4: file peak {peak}, steady peak {mpk}");
    assert!(
        mpk <= peak && 20.0 * f64::from(mpk / peak).log10() > -1.5,
        "steady {mpk}"
    );
    // At 2000 Hz = Fs/4 the samples go a, b, −a, −b: check the period of 4.
    for k in 0..mid.len() - 4 {
        assert!((mid[k] + mid[k + 2]).abs() < 2e-3, "not a Fs/4 tone at {k}");
    }
}

/// E-6 item 2: a band as wide as the rate (complex white noise): the default rate is raised
/// (16 kHz) and nothing folds; at the document's own 8 kHz the dialog warns, and Save stays
/// enabled (a warning, not an error). Invalid settings never leave Save enabled.
#[test]
fn whole_band_document_warns_and_invalid_settings_disable_save() {
    let mut r = Run::new();
    let n = 32_000;
    let noise = sa_gen::white_noise(n, 0.2, true, 9);
    let x = noise.as_complex().unwrap().to_vec();
    let id = insert_iq(&mut r.a, x, 8000.0, "wide");
    let (p, def) = real_dialog(&mut r, id, SaveFormat::WavF32);
    let (lo, hi) = def.band.unwrap();
    assert!(hi - lo > 7000.0, "band {lo}…{hi}");
    assert_eq!(
        p.sample_rate, 16000.0,
        "raised to a common rate that holds it"
    );
    assert!(real_save::warnings(def.band, &p).is_empty(), "{p:?}");
    let mut set = settings_from(def);
    assert!(settings_ok(&mut set, 8000.0, SaveFormat::WavF32));
    // At the document's own rate: warned (it cannot fit), Save still enabled.
    set.params.sample_rate = 8000.0;
    let w = real_save::warnings(def.band, &set.params());
    assert!(!w.is_empty(), "a band of {:.0} Hz at 8 kHz", hi - lo);
    assert!(settings_ok(&mut set, 8000.0, SaveFormat::WavF32));
    // Invalid values: Save disabled, or the widget brought them back to a valid value.
    for (sr, shift, peak) in [
        (0.5, 0.0, -1.0),
        (f64::NAN, 0.0, -1.0),
        (8000.0, f64::NAN, -1.0),
        (8000.0, f64::INFINITY, -1.0),
        (8000.0, 0.0, -80.0),
        (8000.0, 0.0, 3.0),
    ] {
        let mut set = settings_from(def);
        set.params.sample_rate = sr;
        set.params.shift_hz = shift;
        set.peak_db = peak;
        let ok = settings_ok(&mut set, 8000.0, SaveFormat::WavF32);
        let valid = real_save::check(&set.params()).is_ok();
        assert_eq!(
            ok,
            valid,
            "sr {sr} shift {shift} peak {peak}: Save enabled {ok}, settings now {:?}",
            set.params()
        );
        if ok {
            eprintln!(
                "({sr}, {shift}, {peak}) clamped by the widget to {:?}",
                set.params()
            );
        }
    }
}

/// E-6 item 2: the save job cancelled during the conversion: the job ends Cancelled and no
/// file (nor a SigMF / RAW sidecar) is left.
#[test]
fn cancelled_save_leaves_no_file() {
    let dir = tmp_dir();
    // 60 s of I/Q at 48 kHz → 44.1 kHz: long enough to be stopped mid-way.
    let x: sa_core::Samples = ctone(48_000 * 60, 1234.0, 48_000.0, 0.3).into();
    let p = RealSaveParams {
        shift_hz: 5000.0,
        sample_rate: 44_100.0,
        scale: RealScale::Peak(-1.0),
    };
    for (name, fmt) in [
        ("cancel.wav", SaveFormat::WavF32),
        ("cancel.raw", SaveFormat::RawF32),
        ("cancel.sigmf-meta", SaveFormat::Sigmf),
    ] {
        let path = dir.join(name);
        let _ = std::fs::remove_file(&path);
        let (p2, x2) = (path.clone(), x.clone());
        let started = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let s2 = started.clone();
        let h = sa_jobs::spawn("save real", move |ctx| {
            s2.store(true, std::sync::atomic::Ordering::SeqCst);
            loader::save_real(p2, x2, 48_000.0, fmt, None, p, ctx)
        });
        while !started.load(std::sync::atomic::Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(30));
        h.cancel();
        let out = h.join();
        assert!(
            matches!(out, Some(sa_jobs::JobOutcome::Cancelled)),
            "{name}: not cancelled ({})",
            match out {
                Some(sa_jobs::JobOutcome::Done(_)) => "done",
                Some(sa_jobs::JobOutcome::Panicked(_)) => "panicked",
                _ => "other",
            }
        );
        let stem = path.with_extension("");
        for f in [
            path.clone(),
            path.with_extension("raw.json"),
            stem.with_extension("sigmf-data"),
            stem.with_extension("sigmf-meta"),
        ] {
            assert!(!f.exists(), "{name}: {} left behind", f.display());
        }
    }
}
