//! U-12 (Options ▸ Theme and Bright icons) in screenshot mode: every window type in
//! `--theme light`, `light --bright-icons`, `dark` and `dark --bright-icons`. Needs a display
//! / GPU, so `#[ignore]`d: run with
//! `cargo test -p sa-app --release --test u12_theme_screenshots -- --ignored --nocapture`.
//! Set `SA_TEST_PNG_DIR` to keep the PNGs for visual inspection.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn out_dir() -> PathBuf {
    let d = match std::env::var("SA_TEST_PNG_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => std::env::temp_dir().join(format!("sa-u12-shot-{}", std::process::id())),
    };
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Run the app with a hard wall-clock limit; returns (exit code, stderr, elapsed).
fn run_app(args: &[String], limit: Duration) -> (Option<i32>, String, Duration) {
    let t = Instant::now();
    let mut child = Command::new(env!("CARGO_BIN_EXE_signals-analyzer"))
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn signals-analyzer");
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            let mut err = String::new();
            use std::io::Read;
            child
                .stderr
                .take()
                .unwrap()
                .read_to_string(&mut err)
                .unwrap();
            return (status.code(), err, t.elapsed());
        }
        if t.elapsed() > limit {
            let _ = child.kill();
            return (None, format!("killed after {limit:?}"), t.elapsed());
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn write(path: &Path, spec: &[&str]) {
    let spec = sa_gen::GenSpec::parse_args(spec).expect("sa gen args");
    let g = sa_gen::generate(&spec, &sa_gen::no_progress).expect("generate");
    sa_io::write_wav_file_meta(
        path,
        &g.samples,
        g.sample_rate,
        sa_io::WavSampleFormat::Float32,
        None,
    )
    .unwrap();
}

/// Every window type × {light, light bright, dark, dark bright}: every run exits 0 and
/// writes a PNG; the PNGs are kept for looking at them.
#[test]
#[ignore = "needs a display/GPU; run with --ignored"]
fn every_window_in_every_theme() {
    let inp = std::env::temp_dir().join(format!("sa-u12-in-{}", std::process::id()));
    std::fs::create_dir_all(&inp).unwrap();
    let psk = inp.join("qpsk.wav");
    let fsk = inp.join("fsk.wav");
    let ofdm = inp.join("ofdm.wav");
    write(
        &psk,
        &[
            "psk", "--order", "4", "--baud", "600", "--freq", "1800", "--dur", "8", "--snr", "25",
        ],
    );
    write(
        &fsk,
        &[
            "fsk", "--baud", "100", "--shift", "500", "--freq", "1500", "--dur", "6", "--snr", "25",
        ],
    );
    write(&ofdm, &["ofdm", "--dur", "4"]);
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let with = |file: &Path, extra: &[&str], sel: bool| {
        let mut v = s(extra);
        if sel {
            v.extend(s(&["--select-time", "1:5", "--select-freq", "1000:2300"]));
        }
        v.push(file.to_str().unwrap().to_string());
        v
    };
    let windows: Vec<(&str, Vec<String>)> = vec![
        ("sonogram", with(&psk, &[], true)),
        ("wf", with(&psk, &["--open", "wf"], true)),
        ("spectrum", with(&psk, &["--open", "spectrum"], true)),
        (
            "phaseplane",
            with(
                &psk,
                &["--open", "phaseplane", "--demod", "display=eye"],
                true,
            ),
        ),
        ("harmonics", with(&psk, &["--open", "harmonics"], true)),
        ("aof", with(&fsk, &["--open", "aof"], true)),
        ("fsk", with(&fsk, &["--open", "fsk2"], true)),
        (
            "ofdm",
            with(&ofdm, &["--open", "ofdm", "--demod", "auto=findct"], false),
        ),
        ("explorer", with(&psk, &["--show", "open"], false)),
        ("history", with(&psk, &["--show", "history"], true)),
        ("info", with(&psk, &["--show", "info"], true)),
    ];
    let out = out_dir();
    let mut fails = Vec::new();
    for (theme, bright) in [
        ("light", false),
        ("light", true),
        ("dark", false),
        ("dark", true),
    ] {
        for (name, args) in &windows {
            let tag = format!("{name}-{theme}{}", if bright { "-bright" } else { "" });
            let png = out.join(format!("{tag}.png"));
            let _ = std::fs::remove_file(&png);
            let mut a = s(&[
                "--screenshot",
                png.to_str().unwrap(),
                "--size",
                "1300x850",
                "--timeout",
                "30",
                "--theme",
                theme,
            ]);
            if bright {
                a.push("--bright-icons".into());
            }
            a.extend(args.iter().cloned());
            let (code, err, el) = run_app(&a, Duration::from_secs(90));
            eprintln!("{tag}: exit {code:?} in {el:.1?}");
            if code != Some(0) || err.contains("panicked") {
                fails.push(format!("{tag}: exit {code:?}: {}", err.trim()));
                continue;
            }
            match std::fs::metadata(&png) {
                Ok(m) if m.len() > 10_000 => {}
                other => fails.push(format!("{tag}: PNG {other:?}")),
            }
        }
    }
    let _ = std::fs::remove_dir_all(&inp);
    eprintln!("PNGs in {}", out.display());
    assert!(fails.is_empty(), "{fails:#?}");
}
