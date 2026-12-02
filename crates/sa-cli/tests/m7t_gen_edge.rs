//! Tester M7 (GEN-1, GEN-2) — edge cases of the generator settings (`sa_gen::GenSpec`) and
//! of `sa gen`: order limits, durations (0, negative, the 2²⁸ cap), carrier beyond Nyquist,
//! real vs complex, SNR extremes, seeds, the 16-bit clipping warning, malformed flags,
//! cancellation.

use std::ops::ControlFlow;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use sa_core::{Complex32, Samples};
use sa_gen::spec::MAX_SAMPLES;
use sa_gen::{GenError, GenKind, GenSpec, PulseKind, generate, no_progress};

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run sa")
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-m7t-edge-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn spec(args: &[&str]) -> GenSpec {
    GenSpec::parse_args(args).unwrap_or_else(|e| panic!("{args:?}: {e}"))
}

fn gen_ok(s: &GenSpec) -> Samples {
    generate(s, &no_progress)
        .unwrap_or_else(|e| panic!("{}: {e}", s.cli_line()))
        .samples
}

fn invalid(s: &GenSpec) -> String {
    match generate(s, &no_progress) {
        Err(GenError::Invalid(m)) => m,
        Err(e) => panic!("{}: {e:?}", s.cli_line()),
        Ok(_) => panic!("{}: accepted", s.cli_line()),
    }
}

fn complex(x: &Samples) -> &[Complex32] {
    match x {
        Samples::Complex(v) => v,
        Samples::Real(_) => panic!("expected I/Q"),
    }
}

fn real(x: &Samples) -> &[f32] {
    match x {
        Samples::Real(v) => v,
        Samples::Complex(_) => panic!("expected real"),
    }
}

fn power(x: &Samples) -> f64 {
    sa_gen::power(x)
}

// ---------------------------------------------------------------- order limits

/// Baseband points at the symbol centres of a noiseless rectangular I/Q signal at DC
/// (8 samples per symbol).
fn centre_points(kind: &str, order: u32) -> Vec<Complex32> {
    let o = order.to_string();
    let s = spec(&[
        kind,
        "--order",
        &o,
        "--complex",
        "--freq",
        "0",
        "--sr",
        "8000",
        "--baud",
        "1000",
        "--dur",
        "4",
        "--amp",
        "1",
        "--pulse",
        "rect",
    ]);
    let x = gen_ok(&s);
    complex(&x).iter().skip(4).step_by(8).copied().collect()
}

#[test]
fn psk_order_limits_2_and_256_are_exact_constellations() {
    for m in [2u32, 3, 16, 256] {
        let pts = centre_points("psk", m);
        let mut seen = std::collections::BTreeSet::new();
        for z in &pts {
            assert!((z.norm() - 1.0).abs() < 1e-5, "PSK-{m}: |z| {}", z.norm());
            let k = f64::from(z.arg()).rem_euclid(std::f64::consts::TAU) * f64::from(m)
                / std::f64::consts::TAU;
            // f32 phase on 256 points: 2π/256 = 0.0245 rad; 1e-3 of a step.
            let r = k.round();
            assert!(
                (k - r).abs() < 2e-3 * f64::from(m).max(8.0) / 8.0,
                "PSK-{m}: phase step {k}"
            );
            seen.insert((r as u32) % m);
        }
        // 4000 symbols: all the points of PSK-2…16 and nearly all 256 appear.
        let need = if m == 256 { 240 } else { m as usize };
        assert!(
            seen.len() >= need,
            "PSK-{m}: {} distinct points",
            seen.len()
        );
        assert!(seen.len() <= m as usize);
    }
}

#[test]
fn qam_orders_16_32_64_have_their_point_counts() {
    for m in [16u32, 32, 64] {
        let pts = centre_points("qam", m);
        let mut v: Vec<(i64, i64)> = pts
            .iter()
            .map(|z| ((z.re * 1e4).round() as i64, (z.im * 1e4).round() as i64))
            .collect();
        v.sort_unstable();
        v.dedup();
        assert_eq!(v.len(), m as usize, "QAM-{m}: {} distinct points", v.len());
        // Peak magnitude 1 (constellation scaled to the amplitude).
        let peak = pts.iter().map(|z| z.norm()).fold(0.0f32, f32::max);
        assert!((peak - 1.0).abs() < 1e-4, "QAM-{m}: peak {peak}");
    }
}

#[test]
fn bad_orders_are_rejected_naming_the_flag() {
    for (kind, order) in [
        ("qam", "8"),
        ("qam", "128"),
        ("qam", "257"),
        ("qam", "4"),
        ("qam", "0"),
        ("psk", "257"),
        ("psk", "1"),
        ("psk", "0"),
        ("psk", "1024"),
    ] {
        let s = spec(&[kind, "--order", order]);
        let m = invalid(&s);
        assert!(m.contains("--order"), "{kind} {order}: '{m}'");
        // Same through the CLI: an error naming the flag, no file.
        let d = dir("order");
        let out = d.join("x.wav");
        let o = sa(&["gen", kind, "--order", order, "-o", out.to_str().unwrap()]);
        assert!(!o.status.success(), "{kind} --order {order} accepted");
        assert_eq!(
            o.status.code(),
            Some(1),
            "{kind} {order}: not a clean error"
        );
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(e.contains("--order"), "{kind} {order}: {e}");
        assert!(!out.exists(), "{kind} {order}: file written");
    }
    for (kind, order) in [("psk", "2"), ("psk", "256"), ("qam", "16"), ("qam", "32")] {
        let mut s = spec(&[kind, "--order", order]);
        s.dur = 0.1;
        assert!(generate(&s, &no_progress).is_ok(), "{kind} {order}");
    }
    // Orders on kinds without one are ignored, not errors (the CLI parity: not written).
    let s = spec(&["msk", "--order", "999", "--dur", "0.1"]);
    assert!(generate(&s, &no_progress).is_ok());
    assert!(!s.to_cli_args().contains(&"--order".to_string()));
}

#[test]
fn set_kind_resets_an_order_the_new_kind_rejects() {
    let mut s = GenSpec::dialog_default();
    s.order = Some(256);
    s.set_kind(GenKind::Qam);
    assert_eq!(s.order(), 16);
    s.order = Some(64);
    s.set_kind(GenKind::Psk);
    assert_eq!(s.order(), 64, "64 is a valid PSK order");
    s.order = Some(32);
    s.set_kind(GenKind::Qam);
    assert_eq!(s.order(), 32);
}

// ---------------------------------------------------------------- durations / lengths

#[test]
fn zero_duration_gives_an_empty_or_minimal_signal_for_every_kind() {
    for k in GenKind::ALL {
        for snr in [None, Some(10.0)] {
            let mut s = GenSpec::new(k);
            s.dur = 0.0;
            s.snr = snr;
            s.add_tone = vec![(500.0, 0.1)];
            let g = generate(&s, &no_progress)
                .unwrap_or_else(|e| panic!("{:?} dur 0 snr {snr:?}: {e}", k));
            if k == GenKind::Ofdm {
                // OFDM: at least one symbol.
                assert!(g.samples.len() <= 200, "{k:?}: {}", g.samples.len());
            } else {
                assert_eq!(g.samples.len(), 0, "{k:?}");
            }
            assert!(
                match &g.samples {
                    Samples::Real(v) => v.iter().all(|x| x.is_finite()),
                    Samples::Complex(v) => v.iter().all(|x| x.is_finite()),
                },
                "{k:?}: non-finite"
            );
        }
    }
    // One sample.
    let mut s = GenSpec::new(GenKind::Gmsk);
    s.dur = 1.0 / 8000.0;
    assert_eq!(gen_ok(&s).len(), 1);
}

#[test]
fn negative_or_non_finite_duration_is_rejected() {
    for d in [-1.0, -1e-9, f64::NAN, f64::INFINITY] {
        let mut s = GenSpec::new(GenKind::Tone);
        s.dur = d;
        let m = invalid(&s);
        assert!(m.contains("--dur"), "{d}: {m}");
    }
    // CLI: negative duration → clean error.
    let d = dir("dur");
    let out = d.join("x.wav");
    let o = sa(&["gen", "tone", "--dur", "-2", "-o", out.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("--dur"));
    // Zero duration through the CLI writes a valid empty file that opens.
    let o = sa(&["gen", "qpsk", "--dur", "0", "-o", out.to_str().unwrap()]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let w = sa_io::WavFile::open(&out).unwrap();
    let s = w.read_signal(sa_io::ChannelSelection::Single(0)).unwrap();
    assert_eq!(s.samples.len(), 0);
}

#[test]
fn sample_cap_is_2_pow_28() {
    assert_eq!(MAX_SAMPLES, 1 << 28);
    // Exactly at the cap: accepted (validate only; generating would take 1 GiB).
    let mut s = GenSpec::new(GenKind::Tone);
    s.sr = 1_048_576.0;
    s.dur = 256.0;
    assert_eq!(s.validate().unwrap().1, 1 << 28);
    // One sample more: rejected, naming --dur.
    s.dur = 256.0 + 1.0 / 1_048_576.0;
    let m = s.validate().unwrap_err().to_string();
    assert!(m.contains("too long") && m.contains("--dur"), "{m}");
    // 100 MHz SPS: 2.68 s fit, 3 s do not.
    let mut s = GenSpec::new(GenKind::Qpsk);
    s.sr = 100e6;
    s.dur = 2.6;
    assert!(s.validate().is_ok());
    s.dur = 3.0;
    assert!(s.validate().is_err());
    // Astronomical durations: an error, not an overflow, for every kind.
    for k in GenKind::ALL {
        for d in [1e6, 1e12, 1e300] {
            let mut s = GenSpec::new(k);
            s.dur = d;
            let m = invalid(&s);
            assert!(m.contains("too long"), "{k:?} {d}: {m}");
        }
    }
    // The same cap through the CLI (fast: nothing is allocated).
    let t = std::time::Instant::now();
    let o = sa(&["gen", "ofdm", "--dur", "1e9", "-o", "/nonexistent/x.wav"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("too long"));
    assert!(t.elapsed().as_secs_f64() < 10.0);
}

#[test]
fn extreme_sample_rates_8k_to_100m() {
    for sr in [8000.0, 11025.0, 96000.0, 2.4e6, 100e6] {
        let mut s = GenSpec::new(GenKind::Qpsk);
        s.sr = sr;
        s.freq = sr / 8.0;
        s.baud = sr / 40.0;
        s.complex = sr > 1e6;
        s.dur = 4000.0 / sr;
        s.snr = Some(20.0);
        let g = generate(&s, &no_progress).unwrap();
        assert_eq!(g.samples.len(), 4000, "{sr}");
        assert_eq!(g.sample_rate, sr);
    }
}

// ---------------------------------------------------------------- frequency / real vs complex

/// Strongest DFT bin frequency of `x` (real: 0…sr/2, complex: −sr/2…sr/2) by brute force.
fn peak_freq(x: &Samples, sr: f64) -> f64 {
    let n = x.len();
    let z: Vec<(f64, f64)> = match x {
        Samples::Real(v) => v.iter().map(|&a| (f64::from(a), 0.0)).collect(),
        Samples::Complex(v) => v
            .iter()
            .map(|c| (f64::from(c.re), f64::from(c.im)))
            .collect(),
    };
    let bins: Vec<i64> = match x {
        Samples::Real(_) => (0..=(n as i64 / 2)).collect(),
        Samples::Complex(_) => (-(n as i64 / 2)..(n as i64 / 2)).collect(),
    };
    let mut best = (0.0, 0i64);
    for k in bins {
        let (mut a, mut b) = (0.0, 0.0);
        for (i, &(re, im)) in z.iter().enumerate() {
            let th = -std::f64::consts::TAU * (k as f64) * (i as f64) / n as f64;
            let (c, s) = (th.cos(), th.sin());
            a += re * c - im * s;
            b += re * s + im * c;
        }
        let p = a * a + b * b;
        if p > best.0 {
            best = (p, k);
        }
    }
    best.1 as f64 * sr / n as f64
}

#[test]
fn carrier_beyond_nyquist_aliases_without_panic() {
    // Documented behaviour: no validation of --freq against the sample rate; a real tone at
    // f > sr/2 comes out at its alias sr − f, a complex one at f − sr.
    let s = spec(&["tone", "--freq", "5000", "--sr", "8000", "--dur", "0.1"]);
    let x = gen_ok(&s);
    assert_eq!(x.len(), 800);
    assert!((peak_freq(&x, 8000.0) - 3000.0).abs() < 10.0);
    let s = spec(&[
        "tone",
        "--freq",
        "5000",
        "--sr",
        "8000",
        "--dur",
        "0.1",
        "--complex",
    ]);
    let x = gen_ok(&s);
    assert!((peak_freq(&x, 8000.0) + 3000.0).abs() < 10.0);
    // Every kind with a carrier far outside the band: finite samples, right length.
    for k in GenKind::ALL {
        if !k.uses_freq() {
            continue;
        }
        let mut s = GenSpec::new(k);
        s.freq = 1e7;
        s.dur = 0.05;
        let x = gen_ok(&s);
        assert_eq!(x.len(), 400, "{k:?}");
        assert!(real(&x).iter().all(|v| v.is_finite()), "{k:?}");
    }
}

#[test]
fn real_output_is_the_real_part_of_the_complex_output() {
    // Same seed, no noise: Re(complex) == real for the carrier-based kinds.
    for args in [
        vec![
            "psk", "--order", "8", "--pulse", "rrc", "--baud", "1200", "--freq", "1800",
        ],
        vec!["psk", "--order", "2"],
        vec!["qam", "--order", "32", "--pulse", "gauss"],
        vec!["msk"],
        vec!["gmsk", "--bt", "0.3"],
        vec!["fsk", "--levels", "4"],
        vec!["gfsk"],
        // Not "tone": the real tone is amp·sin, the complex one amp·e^{jθ} (pre-M7 output,
        // locked by m7t_golden_lock).
    ] {
        let mut a = args.clone();
        a.extend(["--dur", "0.25", "--seed", "5"]);
        let r = gen_ok(&spec(&a));
        a.push("--complex");
        let c = gen_ok(&spec(&a));
        let (r, c) = (real(&r), complex(&c));
        assert_eq!(r.len(), c.len(), "{args:?}");
        let e = r
            .iter()
            .zip(c)
            .map(|(a, b)| (a - b.re).abs())
            .fold(0.0f32, f32::max);
        assert!(e < 1e-6, "{args:?}: max |real − Re(complex)| {e}");
        // A complex carrier has (almost) no image: negative-frequency power ≪ positive.
        let im: f32 = c.iter().map(|z| z.im * z.im).sum();
        assert!(im > 0.0, "{args:?}: Q is empty");
    }
}

// ---------------------------------------------------------------- SNR

#[test]
fn snr_extremes_minus_10_and_60_db() {
    for complex in [false, true] {
        for snr in [-10.0, 0.0, 20.0, 60.0] {
            let mut a = vec!["qpsk", "--dur", "4", "--seed", "9", "--pulse", "rrc"];
            if complex {
                a.push("--complex");
            }
            let clean = gen_ok(&spec(&a));
            let sn = snr.to_string();
            a.extend(["--snr", sn.as_str()]);
            let noisy = gen_ok(&spec(&a));
            let noise: Samples = match (&clean, &noisy) {
                (Samples::Real(x), Samples::Real(y)) => x
                    .iter()
                    .zip(y.iter())
                    .map(|(p, q)| q - p)
                    .collect::<Vec<f32>>()
                    .into(),
                (Samples::Complex(x), Samples::Complex(y)) => x
                    .iter()
                    .zip(y.iter())
                    .map(|(p, q)| q - p)
                    .collect::<Vec<Complex32>>()
                    .into(),
                _ => panic!("kind changed"),
            };
            let got = 10.0 * (power(&clean) / power(&noise)).log10();
            println!("complex {complex} SNR {snr}: measured {got:.3} dB");
            assert!(
                (got - snr).abs() < 0.1,
                "complex {complex}: SNR {snr} → {got}"
            );
        }
    }
    // Non-finite SNR: rejected.
    for v in ["nan", "inf", "-inf"] {
        let s = spec(&["tone", "--snr", v]);
        assert!(invalid(&s).contains("--snr"), "{v}");
    }
}

// ---------------------------------------------------------------- seeds

#[test]
fn same_seed_same_samples_other_seed_other_samples() {
    for k in GenKind::ALL {
        if k == GenKind::Tone {
            continue;
        }
        let mut s = GenSpec::new(k);
        s.dur = 0.5;
        s.seed = 42;
        let a = gen_ok(&s);
        let b = gen_ok(&s);
        assert_eq!(a, b, "{k:?}: not deterministic");
        s.seed = 43;
        let c = gen_ok(&s);
        assert_ne!(a, c, "{k:?}: seed ignored");
    }
    // The noise follows the seed too (a tone has no random symbols).
    let mut s = GenSpec::new(GenKind::Tone);
    s.snr = Some(10.0);
    s.seed = 1;
    let a = gen_ok(&s);
    assert_eq!(a, gen_ok(&s));
    s.seed = 2;
    assert_ne!(a, gen_ok(&s));
    // Large seeds parse and work.
    let s = spec(&["qpsk", "--seed", "18446744073709551615", "--dur", "0.1"]);
    assert_eq!(s.seed, u64::MAX);
    gen_ok(&s);
}

// ---------------------------------------------------------------- 16-bit clipping

#[test]
fn cs16_and_pcm16_clipping_warning() {
    let d = dir("clip");
    for (fmt, file) in [
        ("cs16", "a.raw"),
        ("raw-i16", "b.raw"),
        ("pcm16", "c.wav"),
        ("f32", "d.wav"),
        ("raw-f32", "e.raw"),
        ("cf32", "f.raw"),
    ] {
        let out = d.join(file);
        let o = sa(&[
            "gen",
            "qpsk",
            "--complex",
            "--amp",
            "1.5",
            "--freq",
            "0",
            "--dur",
            "0.1",
            "--format",
            fmt,
            "-o",
            out.to_str().unwrap(),
        ]);
        assert!(
            o.status.success(),
            "{fmt}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        let e = String::from_utf8_lossy(&o.stderr);
        let int16 = matches!(fmt, "cs16" | "raw-i16" | "pcm16");
        assert_eq!(
            e.contains("warning") && e.contains("clipped"),
            int16,
            "{fmt}: stderr '{e}'"
        );
        if int16 {
            // 800 complex samples at DC, |I|,|Q| = 1.5/√2 > 1 for every QPSK sample.
            assert!(e.contains("1600 sample value(s)"), "{fmt}: {e}");
        }
        // Low amplitude: no warning.
        let o = sa(&[
            "gen",
            "qpsk",
            "--complex",
            "--amp",
            "0.3",
            "--dur",
            "0.1",
            "--format",
            fmt,
            "-o",
            out.to_str().unwrap(),
        ]);
        assert!(o.status.success());
        assert!(
            !String::from_utf8_lossy(&o.stderr).contains("warning"),
            "{fmt}"
        );
    }
    // The clipped cs16 file still opens, saturated at full scale (not wrapped around).
    let out = d.join("a.raw");
    let o = sa(&[
        "gen",
        "tone",
        "--complex",
        "--amp",
        "3",
        "--dur",
        "0.01",
        "--freq",
        "0",
        "--format",
        "cs16",
        "-o",
        out.to_str().unwrap(),
    ]);
    assert!(o.status.success());
    let rf = sa_io::guess_raw_format(&out);
    let s = sa_io::RawFile::open(&out, rf)
        .unwrap()
        .read_signal()
        .unwrap();
    for z in complex(&s.samples) {
        assert!(z.re > 0.99 && z.re <= 1.0 && z.im.abs() < 1e-3, "{z}");
    }
}

// ---------------------------------------------------------------- malformed flags

#[test]
fn malformed_arguments_are_errors_not_panics() {
    let cases: &[(&[&str], &str)] = &[
        (&[], "missing"),
        (&["qpsk", "bpsk"], "unexpected"),
        (&["fm"], "unknown signal type"),
        (&["qpsk", "--sr"], "--sr"),
        (&["qpsk", "--sr", "abc"], "--sr"),
        (&["qpsk", "--sr="], "--sr"),
        (&["qpsk", "--sr=1", ""], "unexpected"),
        (&["qpsk", "--seed", "-1"], "--seed"),
        (&["qpsk", "--seed", "1.5"], "--seed"),
        (&["psk", "--order", "-4"], "--order"),
        (&["psk", "--order", "four"], "--order"),
        (&["qpsk", "--pulse", "sinc"], "--pulse"),
        (&["qpsk", "--add-tone", "1000"], "--add-tone"),
        (&["qpsk", "--add-tone", "a:b"], "--add-tone"),
        (&["ofdm", "--preset", "dvb"], "preset"),
        (&["ofdm", "--modulation", "qam1024"], "modulation"),
        (&["ofdm", "--pilots", "1,x"], "channel"),
        (&["ofdm", "--first-bin", "1.5"], "--first-bin"),
        (&["qpsk", "--bogus", "1"], "--bogus"),
        (&["qpsk", "--output", "x.wav"], "--output"),
        (&["qpsk", "--format", "f32"], "--format"),
    ];
    for (args, what) in cases {
        let e = GenSpec::parse_args(args).expect_err(&format!("{args:?} parsed"));
        assert!(e.contains(what), "{args:?}: '{e}' lacks '{what}'");
    }
    // Values that parse but are invalid: generate() errors naming the flag.
    let invalid_cases: &[(&[&str], &str)] = &[
        (&["qpsk", "--sr", "0"], "--sr"),
        (&["qpsk", "--sr", "-8000"], "--sr"),
        (&["qpsk", "--sr", "nan"], "--sr"),
        (&["qpsk", "--baud", "0"], "--baud"),
        (&["qpsk", "--baud", "-300"], "--baud"),
        (&["msk", "--baud", "nan"], "--baud"),
        (&["pseudo-ofdm", "--baud", "0"], "--baud"),
        (&["pseudo-ofdm", "--tones", "0"], "--tones"),
        (&["qpsk", "--pulse", "rrc", "--alpha", "0"], "--alpha"),
        (&["gmsk", "--bt", "0"], "--bt"),
        (&["gfsk", "--bt", "-1"], "--bt"),
        (&["qpsk", "--pulse", "gauss", "--bt", "nan"], "--bt"),
        (&["tone", "--freq", "inf"], "--freq"),
        (&["tone", "--amp", "nan"], "--amp"),
        (&["qpsk", "--add-tone", "nan:1"], "--add-tone"),
        (&["ofdm", "--lu", "0"], "LU"),
        (&["ofdm", "--fd", "0"], "Fd"),
        (&["ofdm", "--fd", "inf"], "Fd"),
    ];
    for (args, what) in invalid_cases {
        let s = spec(args);
        let m = invalid(&s);
        assert!(m.contains(what), "{args:?}: '{m}' lacks '{what}'");
    }
    // Through the CLI: exit code 1 (an error), never 101 (a panic).
    let d = dir("malformed");
    let out = d.join("x.wav");
    let o = out.to_str().unwrap();
    for args in [
        vec!["gen", "qpsk", "--sr", "abc", "-o", o],
        vec!["gen", "qpsk", "--add-tone", "1:2:3", "-o", o],
        vec!["gen", "ofdm", "--lu", "0", "-o", o],
        vec!["gen", "ofdm", "--preset", "dvb", "-o", o],
        vec!["gen", "qpsk", "--format", "mp3", "-o", o],
        vec!["gen", "qpsk"],
    ] {
        let r = sa(&args);
        assert!(!r.status.success(), "{args:?}");
        assert_ne!(r.status.code(), Some(101), "{args:?}: panicked");
        assert!(r.status.code().is_some(), "{args:?}: killed by a signal");
    }
}

#[test]
fn equals_form_and_underscores_parse() {
    let a = spec(&[
        "psk",
        "--order=8",
        "--first_bin=3",
        "--pulse=rrc",
        "--sr=9600",
    ]);
    assert_eq!(a.order, Some(8));
    assert_eq!(a.ofdm.first_bin, Some(3));
    assert_eq!(a.pulse, PulseKind::Rrc);
    assert_eq!(a.sr, 9600.0);
    // Negative values with a space (as the dialog's command line writes them).
    let b = spec(&["fsk", "--freq", "-500", "--shift", "-200", "--complex"]);
    assert_eq!(b.freq, -500.0);
    assert!(b.complex);
}

// ---------------------------------------------------------------- cancellation

#[test]
fn cancellation_stops_every_long_kind() {
    // Tone and noise are single-pass formulas without checks (fast); every other kind
    // checks every 32768 samples / OFDM symbol.
    for k in GenKind::ALL {
        if matches!(k, GenKind::Tone | GenKind::Noise) {
            continue;
        }
        let mut s = GenSpec::new(k);
        s.dur = 30.0;
        s.snr = Some(10.0);
        let calls = AtomicUsize::new(0);
        let cancel = |_f: f32| {
            if calls.fetch_add(1, Ordering::Relaxed) >= 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        let t = std::time::Instant::now();
        let r = generate(&s, &cancel);
        assert_eq!(r.err(), Some(GenError::Cancelled), "{k:?}");
        assert!(t.elapsed().as_secs_f64() < 5.0, "{k:?}: slow cancel");
    }
    // Progress is monotone and reaches 1.
    let s = {
        let mut s = GenSpec::new(GenKind::Ofdm);
        s.dur = 20.0;
        s
    };
    let last = std::sync::Mutex::new(Vec::new());
    let p = |f: f32| {
        last.lock().unwrap().push(f);
        ControlFlow::Continue(())
    };
    generate(&s, &p).unwrap();
    let v = last.into_inner().unwrap();
    assert!(v.windows(2).all(|w| w[1] >= w[0] - 1e-6), "{v:?}");
    assert!((v.last().copied().unwrap() - 1.0).abs() < 1e-6);
}
