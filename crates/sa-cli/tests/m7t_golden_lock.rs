//! Tester M7 (GEN-1) — regression lock of the generator kinds that existed before M7.
//!
//! The reference samples were produced by the pre-M7 `sa gen` (commit 45bfa12, built from a
//! temporary worktree, `--format f32`) for every case below, and compared bit-exact with
//! `sa_gen::generate(GenSpec::parse_args(case))`. The hashes (FNV-1a 64 over the f32 bit
//! patterns, I and Q interleaved for complex output) and lengths stored here pin those
//! samples, so any later change of the old kinds' output is caught.
//!
//! To re-run the cross-check against WAVs written by an old binary, set
//! `SA_M7_OLD_WAV_DIR=<dir>` with `<dir>/<index>.wav` written by
//! `sa gen <case> --format f32 -o <index>.wav` (case `--pilots=` → `--pilots ""`).

use std::path::PathBuf;

use sa_core::Samples;
use sa_gen::{GenSpec, generate, no_progress};
use sa_io::{ChannelSelection, WavFile};

/// `(sa gen arguments, complex, samples, FNV-1a hash)`.
const CASES: &[(&str, bool, usize, u64)] = &[
    ("bpsk --seed 3 --dur 0.5", false, 4000, 0xf0759116482d9893),
    (
        "bpsk --seed 4 --dur 0.5 --complex --freq -700 --snr 10",
        true,
        4000,
        0x77f708b5853b3079,
    ),
    (
        "bpsk --seed 5 --dur 0.5 --pulse rrc --alpha 0.35 --freq 1800 --baud 1200",
        false,
        4000,
        0xde247b4c29d5dd91,
    ),
    ("qpsk --seed 6 --dur 0.5", false, 4000, 0x6052b14189ba5b43),
    (
        "qpsk --seed 7 --dur 0.5 --pulse gauss --bt 0.5 --complex --freq 250.5",
        true,
        4000,
        0x65ce3d0ba9d6f1e0,
    ),
    (
        "qpsk --seed 8 --dur 0.5 --oqpsk --pulse rrc --baud 1200 --freq 1800",
        false,
        4000,
        0x9a9305c9bfa84631,
    ),
    (
        "qpsk --seed 9 --dur 0.5 --multipath --pulse rrc --alpha 0.2 --baud 1200 --freq 1800 --snr 25",
        false,
        4000,
        0xb929a6121bf51dc6,
    ),
    (
        "qpsk --seed 10 --dur 0.5 --doppler 3 --baud 1200 --freq 1800",
        false,
        4000,
        0xc3b18fc88c869a0d,
    ),
    ("psk8 --seed 11 --dur 0.5", false, 4000, 0x3a16eebda61ca573),
    (
        "psk8 --seed 12 --dur 0.5 --pulse rrc --complex --freq -300 --baud 2400 --snr 15 --sr 9600",
        true,
        4800,
        0x54907c89c7be9b05,
    ),
    ("qam16 --seed 13 --dur 0.5", false, 4000, 0x20964122e6b7c29c),
    (
        "qam16 --seed 14 --dur 0.5 --pulse rrc --alpha 0.2 --snr 20 --baud 1200 --freq 1800",
        false,
        4000,
        0x84dcc1fc21e1395d,
    ),
    (
        "pi4-dqpsk --seed 15 --dur 0.5 --pulse rrc --baud 1200 --freq 1800",
        false,
        4000,
        0x0c58af24554c407c,
    ),
    ("msk --seed 16 --dur 0.5", false, 4000, 0xa238895d76ed098a),
    (
        "msk --seed 17 --dur 0.5 --complex --freq 100 --baud 1000",
        true,
        4000,
        0x16cbf8807686d9ff,
    ),
    (
        "gmsk --seed 18 --dur 0.5 --bt 0.3",
        false,
        4000,
        0xbe60209e048b3e19,
    ),
    (
        "gmsk --seed 19 --dur 0.25 --bt 0.3 --complex --sr 48000 --baud 12000 --freq 0 --snr 20",
        true,
        12000,
        0xd3fe3b46eb05509c,
    ),
    (
        "gmsk --seed 20 --dur 0.5 --bt 0.5 --baud 1200 --freq 1800 --snr 12",
        false,
        4000,
        0x42ffff311f418f66,
    ),
    ("fsk --seed 21 --dur 0.5", false, 4000, 0xded62d84dfd7f64e),
    (
        "fsk --seed 22 --dur 1 --levels 8 --shift 125 --baud 62.5 --freq 1500 --snr 25",
        false,
        8000,
        0x1960fa3b5bf4fe97,
    ),
    (
        "fsk --seed 23 --dur 0.5 --complex --freq -400 --shift 850 --baud 100 --snr 5",
        true,
        4000,
        0x922ae26423987f2b,
    ),
    (
        "gfsk --seed 24 --dur 0.5 --h 0.7 --bt 0.4 --baud 1200 --freq 1800",
        false,
        4000,
        0x842d7fcc43b07951,
    ),
    (
        "c4fm --seed 25 --dur 0.25 --sr 48000 --freq 6000",
        false,
        12000,
        0x945468aa74bbdbea,
    ),
    ("ofdm --seed 26 --dur 1", false, 7920, 0x20e96774096ae37f),
    (
        "ofdm --seed 27 --dur 1 --preset test2 --complex --snr 15",
        true,
        7920,
        0x0527948b15d9c1e1,
    ),
    (
        "ofdm --seed 28 --dur 1 --preset test2 --at-fd",
        false,
        6336,
        0x9894c15344abf010,
    ),
    (
        "ofdm --seed 29 --dur 1 --preset windrm",
        false,
        7894,
        0xeba649952770eda4,
    ),
    (
        "ofdm --seed 30 --dur 1 --preset mil39 --offset -12.25 --pilots=",
        false,
        7944,
        0x73b68617cc1be89b,
    ),
    (
        "ofdm --seed 31 --dur 1 --preset cis12 --complex",
        true,
        8000,
        0x7968290afe71fc5e,
    ),
    (
        "ofdm --seed 32 --dur 1 --preset drm --channels 40",
        false,
        7893,
        0x4323d1ec459c4702,
    ),
    (
        "pseudo-ofdm --seed 33 --dur 0.5 --tones 16 --shift 50 --baud 10 --freq 600",
        false,
        4000,
        0xea7a15721124e5f1,
    ),
    (
        "tone --seed 34 --dur 0.25 --freq 1234.5",
        false,
        2000,
        0x49e3561adc3c686c,
    ),
    (
        "tone --seed 35 --dur 0.25 --complex --freq -2000 --snr 30",
        true,
        2000,
        0x6148cab2df48dc56,
    ),
    (
        "noise --seed 36 --dur 0.25 --amp 0.1",
        false,
        2000,
        0x9d953e564fdf8dd8,
    ),
    (
        "noise --seed 37 --dur 0.25 --complex",
        true,
        2000,
        0xf313e15a013b84bd,
    ),
    (
        "qpsk --seed 38 --dur 0.5 --add-tone 1500:0.1 --add-tone 2500.5:0.05 --snr 20",
        false,
        4000,
        0xa15f72a674673e24,
    ),
];

fn fnv1a(s: &Samples) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |x: f32| {
        for b in x.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    match s {
        Samples::Real(v) => v.iter().copied().for_each(&mut eat),
        Samples::Complex(v) => v.iter().for_each(|c| {
            eat(c.re);
            eat(c.im);
        }),
    }
    h
}

fn gen_case(args: &str) -> sa_gen::Generated {
    let a: Vec<&str> = args.split_whitespace().collect();
    let spec = GenSpec::parse_args(&a).unwrap_or_else(|e| panic!("{args}: {e}"));
    generate(&spec, &no_progress).unwrap_or_else(|e| panic!("{args}: {e}"))
}

#[test]
fn pre_m7_kinds_are_bit_identical_to_the_locked_hashes() {
    let mut bad = Vec::new();
    for (i, &(args, complex, len, hash)) in CASES.iter().enumerate() {
        let g = gen_case(args);
        assert_eq!(
            matches!(g.samples, Samples::Complex(_)),
            complex,
            "{i}: {args}"
        );
        let (n, h) = (g.samples.len(), fnv1a(&g.samples));
        if n != len || h != hash {
            bad.push(format!(
                "{i}: {args}: len {n} hash {h:#018x} (locked {len}, {hash:#018x})"
            ));
        }
    }
    assert!(bad.is_empty(), "changed output:\n{}", bad.join("\n"));
}

/// Cross-check with WAVs written by the pre-M7 binary (only when `SA_M7_OLD_WAV_DIR` is set).
#[test]
fn pre_m7_wavs_match_sample_for_sample() {
    let Some(dir) = std::env::var_os("SA_M7_OLD_WAV_DIR").map(PathBuf::from) else {
        eprintln!("SA_M7_OLD_WAV_DIR not set: cross-check with the old binary skipped");
        return;
    };
    let mut bad = Vec::new();
    for (i, &(args, complex, _, _)) in CASES.iter().enumerate() {
        let w = WavFile::open(dir.join(format!("{i}.wav"))).unwrap();
        let sel = if complex {
            ChannelSelection::IQ
        } else {
            ChannelSelection::Single(0)
        };
        let old = w.read_signal(sel).unwrap();
        let g = gen_case(args);
        let same_sr = old.info.sample_rate == g.sample_rate;
        let same = old.samples == g.samples;
        println!(
            "    (\"{args}\", {complex}, {}, {:#018x}), // old {:#018x} sr {} {}",
            g.samples.len(),
            fnv1a(&g.samples),
            fnv1a(&old.samples),
            old.info.sample_rate,
            if same && same_sr { "OK" } else { "DIFF" }
        );
        if !(same && same_sr) {
            bad.push(format!(
                "{i}: {args}: old len {} sr {}, new len {} sr {}",
                old.samples.len(),
                old.info.sample_rate,
                g.samples.len(),
                g.sample_rate
            ));
        }
    }
    assert!(bad.is_empty(), "differs from pre-M7:\n{}", bad.join("\n"));
}
