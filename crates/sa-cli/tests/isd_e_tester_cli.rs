//! Tester, task E (P-55, P-33): the corrected document of `sa op isd-correct` and the CLI parity
//! of the corrector.
//!
//! - Its sample rate is 8 × the Br the clock loop measured (the generated Br within 0.01 %),
//!   and the document's Br is that rate / 8.
//! - The operation stored in its metadata replays bit-exactly through `sa op` (the tracking
//!   step included); without `track` (an operation stored before the tracking) it replays as
//!   `track=0`.
//! - `sa demod --isd …` and `sa op isd-correct …` + `sa demod` of the output give the same MER
//!   for the same parameters (PSK-8 and BPSK through multipath).
//! - `track` is refused alike by both commands outside 0…0.5.

use std::path::{Path, PathBuf};
use std::process::Command;

const BR: f64 = 1200.0;

fn sa(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn ok(args: &[&str]) -> (String, String) {
    let o = sa(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    (
        String::from_utf8(o.stdout).unwrap(),
        String::from_utf8(o.stderr).unwrap(),
    )
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-isd-e-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> String {
    p.to_str().unwrap().to_string()
}

/// `kind` (psk8, bpsk …) RRC 1200 Bd at 1800 Hz, 8 s, 25 dB, through the multipath channel.
fn make_sig(d: &Path, kind: &str, snr: &str) -> String {
    let f = s(&d.join(format!("{kind}.wav")));
    ok(&[
        "gen",
        kind,
        "--pulse",
        "rrc",
        "--freq",
        "1800",
        "--baud",
        "1200",
        "--dur",
        "8",
        "--amp",
        "0.3",
        "--snr",
        snr,
        "--multipath",
        "--format",
        "f32",
        "-o",
        &f,
    ]);
    f
}

fn meta(path: &str) -> sa_core::DocMeta {
    let w = sa_io::WavFile::open(path).unwrap();
    let m = w.format().sa_meta.clone().expect("the saOP metadata");
    sa_core::DocMeta::parse(&m).expect("parsable metadata")
}

fn mer_json(out: &str) -> f64 {
    let v: serde_json::Value = serde_json::from_str(out).unwrap();
    v["stats"]["mer_db"].as_f64().unwrap()
}

/// The `sa op` arguments of an operation record's parameters (the keys `OpParams` takes; the
/// figures the run added — time, isd, MER, taps_out … — are left out).
fn replay_args(rec: &serde_json::Value, drop: &[&str]) -> Vec<String> {
    let keys = [
        "carrier",
        "br",
        "am",
        "xn",
        "improved",
        "track",
        "degree",
        "taps",
        "blocks",
        "steps",
        "n_ary",
        "constellation",
        "rrc",
    ];
    let mut out = Vec::new();
    for k in keys {
        if drop.contains(&k) {
            continue;
        }
        let Some(v) = rec.get(k) else { continue };
        let t = match v {
            serde_json::Value::Bool(b) => (if *b { "1" } else { "0" }).to_string(),
            serde_json::Value::Number(n) => n.to_string(),
            serde_json::Value::String(x) => x.to_ascii_lowercase(),
            other => panic!("{k}: {other}"),
        };
        out.push(format!("{k}={t}"));
    }
    out
}

/// Task E item 7: the corrected document's rate is 8 × the measured Br, and its stored
/// operation replays the same samples through `sa op`.
#[test]
fn op_output_rate_and_metadata_replay() {
    let d = dir("replay");
    let src = make_sig(&d, "psk8", "25");
    let before = std::fs::read(&src).unwrap();
    let eq = s(&d.join("eq.wav"));
    ok(&[
        "op",
        "isd-correct",
        &src,
        "-o",
        &eq,
        "mode=am",
        "br=1200",
        "carrier=1800",
        "n_ary=8",
        "steps=6",
    ]);
    let m = meta(&eq);
    let w = sa_io::WavFile::open(&eq).unwrap();
    let rate = f64::from(w.format().sample_rate);
    let rec = &m.op.params;
    // Rate: 8 × the measured Br; the document's Br is rate / 8 (the generated Br within 0.01 %).
    let br = m.params.baud_rate.expect("Br").value;
    assert!(
        (rate - 8.0 * br).abs() <= 1.0,
        "rate {rate} vs 8 × Br {br} (WAV rates are whole Hz)"
    );
    assert!((br / BR - 1.0).abs() < 1e-4, "Br {br}");
    assert_eq!(rec["track"].as_f64(), Some(sa_analysis::isd::TRACK_MU));
    assert_eq!(
        rec["isd"]["track"].as_f64(),
        Some(sa_analysis::isd::TRACK_MU)
    );
    // Replay from the metadata: the same file.
    let args = replay_args(rec, &[]);
    assert!(args.iter().any(|a| a.starts_with("track=")), "{args:?}");
    let eq2 = s(&d.join("eq2.wav"));
    let mut a: Vec<&str> = vec!["op", "isd-correct", &src, "-o", &eq2];
    a.extend(args.iter().map(String::as_str));
    ok(&a);
    let (x1, x2) = (std::fs::read(&eq).unwrap(), std::fs::read(&eq2).unwrap());
    assert!(
        x1 == x2,
        "the replay from the stored operation differs ({} vs {} bytes)",
        x1.len(),
        x2.len()
    );
    // An operation stored before the tracking (no `track`) replays with the trained taps:
    // the stored record without `track` gives the output of `track=0`, not of the default.
    let mut old = sa_analysis::Operation::parse(
        "isd-correct",
        &replay_args(rec, &["track"])
            .iter()
            .map(|a| {
                let (k, v) = a.split_once('=').unwrap();
                (k.to_string(), v.to_string())
            })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    old.params.track = None;
    let stored: sa_analysis::Operation =
        serde_json::from_value(serde_json::to_value(old).unwrap()).unwrap();
    assert_eq!(stored.params.track, None);
    let sig = sa_io::WavFile::open(&src)
        .unwrap()
        .read_signal(sa_io::ChannelSelection::LEFT)
        .unwrap();
    let parent = sa_core::SignalParams::default();
    let d_old = stored
        .apply(
            &sig,
            &sa_core::Selection::default(),
            &parent,
            &sa_dsp::no_progress,
        )
        .unwrap();
    let mut zero = stored;
    zero.params.track = Some(0.0);
    let d_zero = zero
        .apply(
            &sig,
            &sa_core::Selection::default(),
            &parent,
            &sa_dsp::no_progress,
        )
        .unwrap();
    let c = |x: &sa_core::Samples| x.as_complex().unwrap().to_vec();
    assert_eq!(c(&d_old.signal.samples), c(&d_zero.signal.samples));
    let tracked = c(&sa_io::WavFile::open(&eq)
        .unwrap()
        .read(sa_io::ChannelSelection::IQ)
        .unwrap());
    let fixed = c(&d_old.signal.samples);
    let n = tracked.len().min(fixed.len());
    let diff = (0..n)
        .filter(|&k| (tracked[k] - fixed[k]).norm() > 1e-3)
        .count();
    assert!(diff > n / 10, "track 0 and 0.05 give the same output");
    // The source is never modified.
    assert_eq!(std::fs::read(&src).unwrap(), before);
    let _ = std::fs::remove_dir_all(&d);
}

/// MER of `sa demod` of an ISD output (re-timed: RRC and clock recovery off, its residual
/// carrier and Br from its metadata).
fn demod_output(eq: &str, n_ary: &str) -> f64 {
    let m = meta(eq);
    let br = m.params.baud_rate.unwrap().value.to_string();
    let fc = m.params.carrier.unwrap().value.to_string();
    let (out, _) = ok(&[
        "demod",
        "psk",
        eq,
        "--iq",
        "--fc",
        &fc,
        "--br",
        &br,
        "--n-ary",
        n_ary,
        "--rrc",
        "off",
        "--no-clock",
        "--json",
    ]);
    mer_json(&out)
}

/// Task E item 8: `sa demod --isd` and `sa op isd-correct` (then `sa demod` of its output) give
/// the same MER for the same parameters (AM, 21 taps, 10 blocks, N steps, the default tracking),
/// on PSK-8 and BPSK through multipath. Tolerance 0.5 dB: the op runs `auto(steps)` (it may
/// stop after three steps without improvement and keeps the best taps) where `--isd` runs N
/// single steps, as the app's Auto presses.
#[test]
fn demod_isd_and_op_isd_correct_agree() {
    let d = dir("parity");
    let mut rows = Vec::new();
    for (kind, n) in [("psk8", "8"), ("bpsk", "2")] {
        let src = make_sig(&d, kind, "25");
        let base = [
            "demod", "psk", &src, "--fc", "1800", "--br", "1200", "--n-ary", n, "--json",
        ];
        let (plain, _) = ok(&base);
        let m0 = mer_json(&plain);
        for steps in ["3", "6"] {
            let mut a = base.to_vec();
            let st = format!("steps={steps}");
            a.extend([
                "--isd",
                "mode=am",
                "--isd",
                "taps=21",
                "--isd",
                "blocks=10",
                "--isd",
                &st,
            ]);
            let (out, err) = ok(&a);
            let m_demod = mer_json(&out);
            let eq = s(&d.join(format!("{kind}-{steps}.wav")));
            let na = format!("n_ary={n}");
            ok(&[
                "op",
                "isd-correct",
                &src,
                "-o",
                &eq,
                "mode=am",
                "taps=21",
                "blocks=10",
                &st,
                "br=1200",
                "carrier=1800",
                &na,
            ]);
            let m_op = demod_output(&eq, n);
            let stored = meta(&eq).op.params["mer_after_db"].as_f64().unwrap();
            let last_step = err
                .lines()
                .rev()
                .find(|l| l.starts_with("ISD step"))
                .unwrap_or("")
                .to_string();
            rows.push(format!(
                "{kind} steps {steps}: plain {m0:.2} | demod --isd {m_demod:.2} | op → demod \
                 {m_op:.2} (stored after {stored:.2}) | {last_step}"
            ));
        }
    }
    let table = rows.join("\n");
    eprintln!("{table}");
    for r in &rows {
        let num = |tag: &str| -> f64 {
            let i = r.find(tag).unwrap() + tag.len();
            r[i..].split_whitespace().next().unwrap().parse().unwrap()
        };
        let (a, b, p) = (num("demod --isd "), num("op → demod "), num("plain "));
        assert!((a - b).abs() <= 0.5, "parity: {r}\n{table}");
        assert!(a > p + 3.0, "the corrector helps: {r}\n{table}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// `track` out of range: `sa op` refuses it (0 … 0.5, P-55); `sa demod --isd track=…` should
/// refuse the same values (the CLI help says 0 … 0.5 for both).
#[test]
fn track_range_is_checked_alike() {
    let d = dir("track");
    let src = make_sig(&d, "bpsk", "25");
    let eq = s(&d.join("eq.wav"));
    for t in ["0.6", "5", "-0.1", "nan", "abc"] {
        let tr = format!("track={t}");
        let o = sa(&[
            "op",
            "isd-correct",
            &src,
            "-o",
            &eq,
            "br=1200",
            "carrier=1800",
            "n_ary=2",
            &tr,
        ]);
        assert!(!o.status.success(), "sa op accepted {tr}");
        let o = sa(&[
            "demod", "psk", &src, "--fc", "1800", "--br", "1200", "--n-ary", "2", "--isd",
            "steps=1", "--isd", &tr,
        ]);
        assert!(
            !o.status.success(),
            "sa demod --isd accepted {tr} (sa op refuses it): {}",
            String::from_utf8_lossy(&o.stderr)
        );
    }
    let _ = std::fs::remove_dir_all(&d);
}
