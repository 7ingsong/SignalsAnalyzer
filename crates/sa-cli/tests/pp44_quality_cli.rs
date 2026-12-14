//! GitHub #25 stage 2 (P-44): `sa pp-quality` — the PhasePlane quality curve from the CLI: a
//! BPSK record whose second half is noisy reads worse there and the best segment is the
//! clean half.

use std::process::Command;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn ok(args: &[&str]) -> String {
    let o = run(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

#[test]
fn pp_quality_finds_the_clean_half() {
    let d = std::env::temp_dir().join(format!("sa-pp44-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let sr = 8000.0;
    let len = 96_000; // 12 s at 1000 Bd
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: sa_gen::Constellation::Bpsk,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: 1800.0,
        baud: 1000.0,
        len,
        amp: 0.3,
        complex: false,
        seed: 5,
    });
    let a = sa_gen::add_awgn(&x, 25.0, 1);
    let b = sa_gen::add_awgn(&x, 3.0, 2);
    let (a, b) = (a.as_real().unwrap(), b.as_real().unwrap());
    let v: Vec<f32> = (0..len)
        .map(|i| if i < len / 2 { a[i] } else { b[i] })
        .collect();
    let f = d.join("halves.wav");
    sa_io::write_wav_file(
        &f,
        &sa_core::Samples::Real(v.into()),
        sr,
        sa_io::WavSampleFormat::Float32,
    )
    .unwrap();
    let f = f.to_str().unwrap();
    let base = [
        "pp-quality",
        f,
        "--fc",
        "1803",
        "--br",
        "1000",
        "--n-ary",
        "2",
    ];

    // Text: a header, time,metric rows, the best segment.
    let t = ok(&base);
    let rows: Vec<(f64, f64)> = t
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("time_s"))
        .map(|l| {
            let c: Vec<&str> = l.split(',').collect();
            (c[0].parse().unwrap(), c[2].parse().unwrap())
        })
        .collect();
    assert!(rows.len() >= 30, "{t}");
    assert!(
        t.contains("time_s,end_s,snr_db,carrier_locked,floor"),
        "{t}"
    );
    let mean = |lo: f64, hi: f64| {
        let v: Vec<f64> = rows
            .iter()
            .filter(|(s, _)| *s >= lo && *s < hi)
            .map(|r| r.1)
            .collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    let (good, bad) = (mean(0.0, 5.5), mean(6.5, 12.0));
    assert!(good > bad + 8.0, "{good} {bad}\n{t}");
    assert!(t.contains("# best segment: 0.0000…"), "{t}");

    // JSON: the best segment is the clean half (within one block).
    let mut args = base.to_vec();
    args.push("--json");
    let j: serde_json::Value = serde_json::from_str(&ok(&args)).unwrap();
    let blocks = j["blocks"].as_array().unwrap();
    let blk = 12.0 / blocks.len() as f64;
    let (s, e) = (
        j["best"]["start_s"].as_f64().unwrap(),
        j["best"]["end_s"].as_f64().unwrap(),
    );
    assert!(s <= blk && (e - 6.0).abs() <= blk, "{s} {e}");
    assert_eq!(j["range_s"][1].as_f64().unwrap(), 12.0);

    // --t and --block-symbols.
    let mut args = base.to_vec();
    args.extend(["--t", "2:8", "--block-symbols", "500", "--json"]);
    let j: serde_json::Value = serde_json::from_str(&ok(&args)).unwrap();
    assert_eq!(j["blocks"].as_array().unwrap().len(), 12);
    assert_eq!(j["block_symbols"].as_u64(), Some(500));
    assert_eq!(j["range_s"][0].as_f64().unwrap(), 2.0);

    // Errors: a bad QAM order, a fragment too short.
    assert!(!run(&[&base[..], &["--qam", "8"]].concat()).status.success());
    assert!(
        !run(&[&base[..], &["--t", "0:0.01"]].concat())
            .status
            .success()
    );
    // An interval past the end of the 12 s record is an error, for `sa demod` too (it used
    // to analyse the whole record silently).
    for cmd in [&["pp-quality"][..], &["demod", "psk"]] {
        let mut args = cmd.to_vec();
        args.extend(&base[1..]);
        args.extend(["--t", "20:30"]);
        let o = run(&args);
        assert!(!o.status.success(), "{cmd:?}");
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(e.contains("holds no sample of the record"), "{cmd:?}: {e}");
    }
    let _ = std::fs::remove_dir_all(&d);
}
