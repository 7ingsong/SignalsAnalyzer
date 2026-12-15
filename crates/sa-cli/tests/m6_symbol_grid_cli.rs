//! GitHub #34 (O-30): the FFT spectrum of a symbol whose tones lie off the channel grid (an
//! HF modem's odd-tone end section on another frequency grid than its data symbols) is shown
//! on the symbol's own grid, through `sa ofdm channels --symbol K`.
//!
//! The real-record check needs the recording of the issue: set `SA_TEST_HFDVL` to its path
//! and run with `--ignored`.

use std::process::Command;

fn sa(args: &[&str]) -> String {
    let o = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa");
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

fn real(s: sa_core::Samples) -> Vec<f32> {
    match s {
        sa_core::Samples::Real(v) => v.to_vec(),
        sa_core::Samples::Complex(_) => unreachable!("real output"),
    }
}

/// Odd-bin over even-bin power (dB) of the `symbol_spectrum` of a `--json` result, over the
/// bins `lo..=hi`.
fn odd_even_db(v: &serde_json::Value, lo: i64, hi: i64) -> f64 {
    let s = &v["symbol_spectrum"];
    let bins = s["bins"].as_array().unwrap();
    let db = s["db"].as_array().unwrap();
    let (mut odd, mut even) = (0.0, 0.0);
    for (b, d) in bins.iter().zip(db) {
        let b = b.as_i64().unwrap();
        if !(lo..=hi).contains(&b) {
            continue;
        }
        let p = 10f64.powf(d.as_f64().unwrap() / 10.0);
        if b.rem_euclid(2) == 1 {
            odd += p;
        } else {
            even += p;
        }
    }
    10.0 * (odd / even).log10()
}

/// 60 data symbols at +17.25 Hz, then 30 odd-bin-only symbols at +0.89 Hz starting 51
/// samples early (the grids and about the timing of the record of the issue), 25 dB SNR.
#[test]
fn symbol_off_the_channel_grid_cli() {
    let dir = std::env::temp_dir().join(format!("sa-m6-symgrid-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut d = sa_gen::OfdmParams::hf_modem_like(9600.0);
    d.burst = None;
    d.symbols = 60;
    d.offset_hz = 17.25;
    d.amp = 0.2;
    let mut t = d.clone();
    t.symbols = 30;
    t.offset_hz = 0.89;
    t.seed = 77;
    t.burst = sa_gen::OfdmParams::hf_modem_like(9600.0).burst;
    let b = t.burst.as_mut().unwrap();
    (b.tone_symbols, b.bpsk_symbols, b.even_symbols) = (0, 0, 0);
    (b.odd_symbols, b.tail_odd_symbols) = (30, 0);
    let mut x = real(sa_gen::ofdm(&d));
    x.truncate(x.len() - 51);
    x.extend(real(sa_gen::ofdm(&t)));
    let x = sa_gen::add_awgn(&sa_core::Samples::Real(x.into()), 25.0, 3);
    let f = dir.join("two_grids.wav");
    sa_io::write_wav_file(&f, &x, 9600.0, sa_io::WavSampleFormat::Float32).unwrap();
    let fs = f.to_str().unwrap();
    let base = [
        "ofdm",
        "channels",
        fs,
        "--lu",
        "256",
        "--lg",
        "64",
        "--ls",
        "320",
        "--timing",
        "64",
        "--offset",
        "17.25",
        "--backoff",
        "16",
    ];
    let run = |extra: &[&str]| sa(&[&base[..], extra].concat());

    // A data symbol: the channel grid.
    let o = run(&["--symbol", "30"]);
    assert!(
        o.contains("Spectrum of symbol 30: on the channel grid (shift +17.2500 Hz)"),
        "{o}"
    );
    // A symbol of the end section: its own grid, its odd tones clean.
    let o = run(&["--symbol", "75"]);
    assert!(
        o.contains("Spectrum of symbol 75: on its own grid, shift +0."),
        "{o}"
    );
    assert!(o.contains("Hz off the channels"), "{o}");
    let v: serde_json::Value = serde_json::from_str(&run(&["--symbol", "75", "--json"])).unwrap();
    let g = &v["symbol_spectrum"]["own_grid"];
    let off = g["offset_hz"].as_f64().unwrap();
    assert!((off - 0.89).abs() < 0.5, "{g}");
    assert!((g["delta_hz"].as_f64().unwrap() + 16.36).abs() < 0.5, "{g}");
    assert!(
        (g["timing_shift"].as_f64().unwrap() + 51.0).abs() <= 8.0,
        "{g}"
    );
    assert!((v["symbol_spectrum"]["offset_hz"].as_f64().unwrap() - off).abs() < 1e-9);
    let c = odd_even_db(&v, 9, 81);
    assert!(c > 20.0, "odd/even {c:.1} dB");
    // The data symbol's JSON: no own grid, the analysis shift.
    let v: serde_json::Value = serde_json::from_str(&run(&["--symbol", "30", "--json"])).unwrap();
    assert!(v["symbol_spectrum"]["own_grid"].is_null(), "{v}");
    assert_eq!(v["symbol_spectrum"]["offset_hz"].as_f64(), Some(17.25));
    std::fs::remove_dir_all(&dir).ok();
}

/// The record of the issue (GitHub #34): its data symbols sit +17.2 Hz off the 37.5 Hz grid
/// of the 9600 Hz record, its end section (37 odd tones, from ≈ 24.1 s) +0.9 Hz. With the
/// tester's parameters (LU 256, LG 64, LS 319.998, backoff 16, virtual shift 17.2533 Hz) the
/// end section's symbols were smeared over every bin; SA shows its ≈ 40 tones. The end
/// section is also timed ≈ 46 samples earlier than the data symbols.
#[test]
#[ignore = "needs the HFDVL recording: SA_TEST_HFDVL=<path>"]
fn hfdvl_record_end_section() {
    let Ok(path) = std::env::var("SA_TEST_HFDVL") else {
        eprintln!("SA_TEST_HFDVL not set: skipped");
        return;
    };
    // The timing from ADP over the data symbols of the same fragment start.
    let v: serde_json::Value = serde_json::from_str(&sa(&[
        "ofdm",
        "adp",
        &path,
        "--t",
        "14.5:24.0",
        "--lu",
        "256",
        "--lg",
        "64",
        "--json",
    ]))
    .unwrap();
    let timing = v["timing"].as_f64().unwrap().to_string();
    let spectrum = |k: usize| -> serde_json::Value {
        let k = k.to_string();
        serde_json::from_str(&sa(&[
            "ofdm",
            "channels",
            &path,
            "--t",
            "14.5:25.2",
            "--lu",
            "256",
            "--lg",
            "64",
            "--ls",
            "319.998",
            "--timing",
            &timing,
            "--offset",
            "17.2533",
            "--backoff",
            "16",
            "--symbol",
            &k,
            "--json",
        ]))
        .unwrap()
    };
    // Data symbols: the channel grid. 150…186 held five chance switches of the first version
    // (152, 157, 182, 183, 184: weak CP peaks at the edge of the search), the last data
    // symbols 280…288 lead into the end section; 69, 136…138 and 161…162 have chance CP
    // peaks ≈ 50 samples early (coherence ≈ 0.55 with a neighbour) that the coherent pair
    // search of the second version took.
    for k in [0, 50, 69, 270]
        .into_iter()
        .chain(135..=140)
        .chain(150..=186)
        .chain(280..=288)
    {
        let v = spectrum(k);
        assert!(
            v["symbol_spectrum"]["own_grid"].is_null(),
            "{k}: {}",
            v["symbol_spectrum"]["own_grid"]
        );
    }
    // End section (from ≈ 24.13 s, symbol 289, to the end of the fragment, 319): its own grid
    // near +0.9 Hz and timing, the odd tones ≥ 12 dB over the even bins (about +2 dB on the
    // channel grid, 6…10 dB on its grid at the data timing; 14.5…16 dB measured).
    for k in [290, 295, 305, 318, 319] {
        let v = spectrum(k);
        let g = &v["symbol_spectrum"]["own_grid"];
        let off = g["offset_hz"]
            .as_f64()
            .unwrap_or_else(|| panic!("{k}: no own grid"));
        assert!((off - 0.9).abs() < 1.0, "{k}: {g}");
        let c = odd_even_db(&v, 9, 81);
        assert!(c > 12.0, "{k}: odd/even {c:.1} dB");
        let ts = g["timing_shift"].as_f64().unwrap();
        assert!((ts + 46.0).abs() <= 8.0, "{k}: {g}");
    }
}
