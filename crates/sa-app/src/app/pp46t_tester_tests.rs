//! Tester, P-46…P-48 (P-35 stage 1) through the whole app: the screenshot-mode keys
//! `--demod eq=… eq_taps=… eq_mu=…` on a PhasePlane window of an I/Q document (values in and
//! out of range), the demodulation job running with them, and a saved session whose
//! equalizer values were damaged by hand (sanitized when in range of the JSON type; a wrong
//! type restores the window with its defaults, without an error or a panic).

use super::*;
use crate::loader::LoadSource;
use sa_analysis::phaseplane::{EqMode, EqParams, equalizer::EQ_MU_DEFAULT};
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

fn app() -> SaApp {
    SaApp::with_context(egui::Context::default(), None, Default::default())
}

fn pump(a: &mut SaApp, what: &str, done: impl Fn(&SaApp) -> bool) {
    let t0 = Instant::now();
    loop {
        a.poll_jobs();
        if done(a) && a.jobs.is_empty() {
            return;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(60),
            "{what}: timed out; errors {:?}",
            a.errors
        );
        std::thread::sleep(Duration::from_millis(3));
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-pp46t-app-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// QPSK I/Q 1000 Bd at 1500 Hz through `[1, 0.55∠−2.0, 0.25∠0.8]`, 25 dB, 8 s, stereo float.
fn iq_wav(d: &Path) -> PathBuf {
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Qpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: SR,
        carrier: 1500.0,
        baud: 1000.0,
        len: 64_000,
        amp: 0.3,
        complex: true,
        seed: 81,
    });
    let v = x.as_complex().unwrap();
    let ch = [
        (0usize, sa_core::Complex32::from_polar(1.0, 0.0)),
        (8, sa_core::Complex32::from_polar(0.55, -2.0)),
        (16, sa_core::Complex32::from_polar(0.25, 0.8)),
    ];
    let mut y = vec![sa_core::Complex32::new(0.0, 0.0); v.len()];
    for (k, g) in ch {
        for n in k..v.len() {
            y[n] += g * v[n - k];
        }
    }
    let path = d.join("mp_iq.wav");
    sa_io::write_wav_file(
        &path,
        &sa_gen::add_awgn(&sa_core::Samples::Complex(y.into()), 25.0, 82),
        SR,
        sa_io::WavSampleFormat::Float32,
    )
    .unwrap();
    path
}

fn open_iq(a: &mut SaApp, path: &Path) -> DocId {
    let n = a.graph.len();
    a.start_load(path.to_path_buf(), LoadSource::Wav(ChannelSelection::IQ));
    let t0 = Instant::now();
    while a.graph.len() != n + 1 || !a.jobs.is_empty() {
        a.poll_jobs();
        assert!(t0.elapsed() < Duration::from_secs(20), "open timed out");
        std::thread::sleep(Duration::from_millis(3));
    }
    *a.graph.ids().last().unwrap()
}

fn kv(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

/// Screenshot mode: `eq=1 eq_taps=N eq_mu=X` set the window's equalizer (even tap counts to
/// the next odd one, clamped to 3…63; μ above 1 to 1; nonsense, zero or negative values
/// ignored), `eq=0` / `eq=off` switch it off; the demodulation job then runs with them.
#[test]
fn screenshot_keys_set_the_equalizer() {
    let d = tmp("keys");
    let mut a = app();
    let doc = open_iq(&mut a, &iq_wav(&d));
    a.handle_action(doc, ViewAction::PhasePlane);
    assert_eq!(a.phaseplanes.len(), 1);
    let apply = |a: &mut SaApp, pairs: &[(&str, &str)]| -> EqParams {
        a.startup_demod = kv(pairs);
        a.apply_startup_demod();
        a.phaseplanes[0].params.eq
    };
    let base = [("fc", "1500"), ("br", "1000"), ("n", "4")];
    let mut p = base.to_vec();
    p.extend([("eq", "1"), ("eq_taps", "21"), ("eq_mu", "0.05")]);
    assert_eq!(
        apply(&mut a, &p),
        EqParams {
            enabled: true,
            taps: 21,
            mu: 0.05,
            ..EqParams::default()
        }
    );
    for (pairs, want) in [
        (&[("eq_taps", "12")][..], (true, 13, 0.05)),
        (&[("eq_taps", "1000")][..], (true, 63, 0.05)),
        (&[("eq_taps", "1e12")][..], (true, 63, 0.05)),
        (&[("eq_taps", "1")][..], (true, 3, 0.05)),
        (&[("eq_taps", "-5")][..], (true, 3, 0.05)),
        (&[("eq_taps", "x")][..], (true, 3, 0.05)),
        (&[("eq_taps", "11"), ("eq_mu", "5")][..], (true, 11, 1.0)),
        (&[("eq_mu", "0")][..], (true, 11, 1.0)),
        (&[("eq_mu", "-0.1")][..], (true, 11, 1.0)),
        (&[("eq_mu", "nan")][..], (true, 11, 1.0)),
        (&[("eq_mu", "inf")][..], (true, 11, 1.0)),
        (&[("eq_mu", "0.02")][..], (true, 11, 0.02)),
        (&[("eq", "0")][..], (false, 11, 0.02)),
        (&[("eq", "on")][..], (true, 11, 0.02)),
        (&[("eq", "off")][..], (false, 11, 0.02)),
        (&[("eq", "1")][..], (true, 11, 0.02)),
        (&[("eq", "false")][..], (false, 11, 0.02)),
        (&[("eq", "1")][..], (true, 11, 0.02)),
        (&[("eq", "no")][..], (false, 11, 0.02)),
        (&[("eq", "true")][..], (true, 11, 0.02)),
        (&[("eq", "FALSE")][..], (false, 11, 0.02)),
    ] {
        let got = apply(&mut a, pairs);
        assert_eq!((got.enabled, got.taps, got.mu), want, "{pairs:?}");
        assert!(got.check().is_ok(), "{pairs:?}");
    }
    // The job runs with them.
    let mut p = base.to_vec();
    p.extend([("eq", "1"), ("eq_taps", "15"), ("eq_mu", "0.03")]);
    apply(&mut a, &p);
    a.phaseplanes[0].life = false;
    let t0 = Instant::now();
    loop {
        let ctx = a.ctx.clone();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1400.0, 900.0),
            )),
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let out = ctx.run_ui(input, |ui| eframe::App::ui(&mut a, ui, &mut f));
        out.drop_without_applying_deltas();
        a.poll_jobs();
        let w = &a.phaseplanes[0];
        if w.result.is_some() && !w.computing && !w.dirty && a.jobs.is_empty() {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(60), "{:?}", a.errors);
        std::thread::sleep(Duration::from_millis(3));
    }
    let r = a.phaseplanes[0].result.clone().unwrap();
    let e = r.eq.as_ref().expect("equalized result");
    assert_eq!(e.taps.len(), 15);
    assert_eq!(e.params.mu, 0.03);
    assert_eq!(e.mode, EqMode::Lms);
    assert!(r.stats.carrier_locked, "{:?}", r.stats);
    assert!(e.gain_db() > 10.0, "{}", e.gain_db());
    let _ = std::fs::remove_dir_all(&d);
}

/// Replace every object of `v` with `taps`, `enabled` and `mu` keys (the equalizer's
/// settings) by `new`; the number replaced.
fn replace_eq(v: &mut serde_json::Value, new: &serde_json::Value) -> usize {
    match v {
        serde_json::Value::Object(m) => {
            if m.contains_key("taps") && m.contains_key("enabled") && m.contains_key("mu") {
                *v = new.clone();
                return 1;
            }
            m.values_mut().map(|x| replace_eq(x, new)).sum()
        }
        serde_json::Value::Array(a) => a.iter_mut().map(|x| replace_eq(x, new)).sum(),
        _ => 0,
    }
}

/// Save a session with the equalizer on, damage its values in the file, open it in a new app.
fn restore_with(d: &Path, wav: &Path, tag: &str, eq: serde_json::Value) -> SaApp {
    let mut a = app();
    let doc = open_iq(&mut a, wav);
    a.handle_action(doc, ViewAction::PhasePlane);
    {
        let w = a.phaseplanes.last_mut().unwrap();
        w.params.carrier = 1500.0;
        w.params.br = 1000.0;
        w.params.eq = EqParams {
            enabled: true,
            taps: 21,
            mu: 0.05,
            ..EqParams::default()
        };
    }
    let file = d.join(format!("{tag}.sasession"));
    a.save_session(file.clone());
    pump(&mut a, "save", |_| file.exists());
    assert!(a.errors.is_empty(), "{:?}", a.errors);
    let mut v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert_eq!(replace_eq(&mut v, &eq), 1, "one equalizer in the session");
    std::fs::write(&file, serde_json::to_string_pretty(&v).unwrap()).unwrap();
    let mut b = app();
    b.open_session(file);
    pump(&mut b, "restore", |b| !b.phaseplanes.is_empty());
    b
}

#[test]
fn damaged_session_values() {
    use serde_json::json;
    let d = tmp("session");
    let wav = iq_wav(&d);
    for (i, (eq, want)) in [
        (
            json!({"enabled": true, "taps": 12, "mu": 0.0}),
            Some((true, 13, EQ_MU_DEFAULT)),
        ),
        (
            json!({"enabled": true, "taps": 100, "mu": 7.5}),
            Some((true, 63, 1.0)),
        ),
        (
            json!({"enabled": true, "taps": 0, "mu": -3.0}),
            Some((true, 3, EQ_MU_DEFAULT)),
        ),
        (json!({"enabled": true}), Some((true, 11, EQ_MU_DEFAULT))),
        // Wrong types: the equalizer setting alone falls back to its defaults.
        (json!({"enabled": true, "taps": "x", "mu": 0.05}), None),
        (json!({"enabled": true, "taps": 21, "mu": null}), None),
        (json!({"enabled": "yes", "taps": 21, "mu": 0.05}), None),
        (json!(null), None),
        (json!([1, 2]), None),
    ]
    .into_iter()
    .enumerate()
    {
        let b = restore_with(&d, &wav, &format!("s{i}"), eq.clone());
        assert!(b.errors.is_empty(), "{eq}: {:?}", b.errors);
        assert_eq!(b.phaseplanes.len(), 1, "{eq}");
        let w = &b.phaseplanes[0];
        match want {
            Some(want) => {
                assert_eq!(
                    (w.params.eq.enabled, w.params.eq.taps, w.params.eq.mu),
                    want,
                    "{eq}"
                );
                // The rest of the window state came back too.
                assert_eq!(w.params.carrier, 1500.0, "{eq}");
            }
            None => {
                // Since 580000c the damaged setting alone takes its defaults; the rest of
                // the window state is kept.
                assert_eq!(w.params.eq, EqParams::default(), "{eq}");
                assert_eq!(w.params.carrier, 1500.0, "{eq}: window state lost");
                assert_eq!(w.params.br, 1000.0, "{eq}: window state lost");
            }
        }
        assert!(w.params.eq.check().is_ok());
    }
    let _ = std::fs::remove_dir_all(&d);
}
