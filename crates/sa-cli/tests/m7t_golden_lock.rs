//! Tester M7 (GEN-1) — regression lock of the generator kinds that existed before M7.
//!
//! The reference samples were produced by the pre-M7 `sa gen` (commit 45bfa12, built from a
//! temporary worktree, `--format f32`) for every case below, and compared bit-exact with
//! `sa_gen::generate(GenSpec::parse_args(case))`. The hashes (FNV-1a 64 over the f32 bit
//! patterns, I and Q interleaved for complex output) and lengths stored here pin those
//! samples, so any later change of the old kinds' output is caught.
//!
//! ## Portability
//!
//! The hashes were recorded on macOS/aarch64. The generators call the platform libm
//! (`sin`/`cos`/`exp`/`ln`) and rustfft, whose SIMD paths differ by target (NEON vs AVX/SSE);
//! both may legitimately round differently in the last bit, so the f32 output of the same code
//! is not bit-identical across targets (CI showed psk8/qam16/OFDM cases differing on x86_64
//! Linux and Windows with identical lengths). Therefore:
//!
//! * the bit-exact hash is checked only on `macos`+`aarch64`, where it was recorded;
//! * on every target, a tolerant fingerprint is checked: the length plus `Σx`, `Σx²` and a
//!   ±1 pseudo-random projection `Σrᵢxᵢ` (computed in f64 over all values, I and Q
//!   interleaved). The tolerance assumes a per-value deviation of at most
//!   [`EPS`] = 1e-5 (≈ 170 f32 ULPs at amplitude 1, vs the observed cross-target deviations
//!   documented at [`EPS`]); a real change of the output (other seed, formula, pulse, length)
//!   moves the projection by ~`√n·rms`, orders of magnitude above that bound.
//!
//! Re-record with `SA_M7_PRINT_FP=1 cargo test -p sa-cli --test m7t_golden_lock -- --nocapture`.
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

/// Per-value deviation allowed by the tolerant fingerprint (absolute; peak amplitudes of these
/// cases are 0.5..1.9). Measured against the macOS/aarch64 reference (`sa gen --format f32`,
/// sample-by-sample): Linux glibc on aarch64 and on x86_64 give identical results, differing
/// only in cases 23, 25 and 28 (OFDM), in 36/7920, 36/6336 and 150/16000 values, all of them
/// near-zero values (|Δx| <= 2.8e-15). Windows (MSVC CRT libm) additionally differs in cases
/// 8, 10 (psk8, qam16) and 26 (OFDM); last-bit libm differences there are <= ~2.4e-7 (1 f32
/// ULP at 1.9). EPS leaves a margin of > 40x over that.
const EPS: f64 = 1e-5;

/// Tolerant fingerprint: `(Σx, Σx², Σrᵢxᵢ)` over all values (I, Q interleaved), in f64.
fn stats(s: &Samples) -> (f64, f64, f64) {
    let vals: Vec<f64> = match s {
        Samples::Real(v) => v.iter().map(|&x| f64::from(x)).collect(),
        Samples::Complex(v) => v
            .iter()
            .flat_map(|c| [f64::from(c.re), f64::from(c.im)])
            .collect(),
    };
    let mut r: u64 = 0x9E37_79B9_7F4A_7C15;
    let (mut sum, mut sq, mut proj) = (0.0f64, 0.0f64, 0.0f64);
    for x in vals {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        sum += x;
        sq += x * x;
        proj += if r & 1 == 0 { x } else { -x };
    }
    (sum, sq, proj)
}

/// `(Σx, Σx², Σrᵢxᵢ)` per case, same order as [`CASES`], recorded on macOS/aarch64.
#[rustfmt::skip]
const STATS: &[(f64, f64, f64)] = &[
    (-5.828427076339715e0, 4.9999999144288176e2, -1.814213538169861e1), // 0
    (1.690102722356096e1, 1.0956744179139632e3, -5.322521559661254e0), // 1
    (-4.6506398887140576e-1, 4.998420098673941e2, 1.5403121017210651e1), // 2
    (3.328427076339728e0, 4.977499914428816e2, -1.408578646183014e1), // 3
    (1.2108848842531632e1, 7.095139477304419e2, -2.4028327497242643e1), // 4
    (-9.915274806553498e-2, 4.9980550539542827e2, 2.5761350051674526e1), // 5
    (-1.501721978886053e0, 5.943116678872136e2, 1.8586279389215633e1), // 6
    (4.345379293252336e0, 4.995614415504735e2, 3.0719694491501286e1), // 7
    (5.828427076339722e0, 4.9924999143432456e2, 3.7455843687057495e1), // 8
    (-3.1523681764490902e1, 1.2215086168419775e3, 4.5160228265449405e1), // 9
    (-3.33333313465119e-1, 2.726111114817681e2, -6.666670441627497e-1), // 10
    (2.299562199274078e0, 2.7822659307491557e2, -7.230163754429668e-1), // 11
    (1.2684620275831548e-1, 5.000356781504489e2, 4.039733967270877e0), // 12
    (8.959508314728637e-2, 5.0003949807722876e2, 3.944886438548565e0), // 13
    (-9.48947461694479e1, 9.999999882183151e2, 6.42445944994688e0), // 14
    (3.3987644660089567e-1, 4.9996001161921134e2, 1.742277874594356e1), // 15
    (2.929276064800797e1, 3.027226942651926e3, 4.183846115809865e1), // 16
    (-3.4555988085921854e0, 5.330288128873814e2, -2.694390704855323e1), // 17
    (8.852740451693459e-1, 5.0001435854677044e2, -1.6515772163867947e1), // 18
    (4.036760220187716e0, 1.0030204069183313e3, -2.7301088802225422e1), // 19
    (3.1119867280940525e2, 1.3084556451462563e3, -4.174685367732309e1), // 20
    (-1.4147806496475823e-1, 4.999914957176842e2, -8.003497524216073e0), // 21
    (-8.011538896716957e-1, 1.5001137285614877e3, -2.8033799877484853e0), // 22
    (-4.351311423808528e0, 1.950967605650789e3, 1.0225187137454485e2), // 23
    (2.1181517074874137e0, 2.054651820277538e3, 4.469283864920726e0), // 24
    (-3.57723186705333e0, 1.5836011238609535e3, -3.1525900754571914e1), // 25
    (2.1112424706007005e0, 1.9782994002676865e3, -2.1311407001740008e1), // 26
    (-9.493190549168503e0, 2.0061715074179206e3, 1.7105690553347813e1), // 27
    (-5.9020959528876045e0, 1.9961734181227027e3, -3.2871275920209193e0), // 28
    (9.761344243888743e0, 1.9976436975188453e3, -1.481583301385399e1), // 29
    (-5.275607891963752e-2, 1.00000000903233e3, -8.861029336246429e1), // 30
    (9.870448026340455e-1, 2.4989462904951344e2, 1.9491377610713243e1), // 31
    (-1.4536504139960016e-1, 5.0100712396895204e2, 2.517099477256943e1), // 32
    (1.265718682858278e0, 2.07049811148125e1, 7.335424618067918e0), // 33
    (-2.2676819495653035e1, 4.77846139078956e2, -2.0680961117119296e1), // 34
    (1.845860035181977e1, 5.285279639527762e2, 1.887145122815855e1), // 35
];

/// `true` if `s` is within the tolerance of the locked `(Σx, Σx², Σrx)`. Bounds implied by
/// |Δx| <= EPS per value over m values: |ΔΣx|, |ΔΣrx| <= m·EPS and
/// |ΔΣx²| <= 2·EPS·Σ|x| + m·EPS² <= 2·EPS·√(m·Σx²) + m·EPS².
fn matches_stats(s: &Samples, (s0, s2, sp): (f64, f64, f64)) -> bool {
    let (sum, sq, proj) = stats(s);
    let m = (if matches!(s, Samples::Complex(_)) {
        2 * s.len()
    } else {
        s.len()
    }) as f64;
    let lin = m * EPS;
    let quad = 2.0 * EPS * (m * s2).sqrt() + m * EPS * EPS;
    (sum - s0).abs() <= lin && (proj - sp).abs() <= lin && (sq - s2).abs() <= quad
}

fn gen_case(args: &str) -> sa_gen::Generated {
    let a: Vec<&str> = args.split_whitespace().collect();
    let spec = GenSpec::parse_args(&a).unwrap_or_else(|e| panic!("{args}: {e}"));
    generate(&spec, &no_progress).unwrap_or_else(|e| panic!("{args}: {e}"))
}

#[test]
fn pre_m7_kinds_are_bit_identical_to_the_locked_hashes() {
    // Bit-exact only where the hashes were recorded (see "Portability" above).
    let exact = cfg!(all(target_os = "macos", target_arch = "aarch64"));
    let print = std::env::var_os("SA_M7_PRINT_FP").is_some();
    assert_eq!(STATS.len(), CASES.len());
    let mut bad = Vec::new();
    for (i, (&(args, complex, len, hash), &(s0, s2, sp))) in CASES.iter().zip(STATS).enumerate() {
        let g = gen_case(args);
        assert_eq!(
            matches!(g.samples, Samples::Complex(_)),
            complex,
            "{i}: {args}"
        );
        let (n, h) = (g.samples.len(), fnv1a(&g.samples));
        let (sum, sq, proj) = stats(&g.samples);
        if print {
            println!("    ({sum:e}, {sq:e}, {proj:e}), // {i}");
        }
        if n != len || (exact && h != hash) {
            bad.push(format!(
                "{i}: {args}: len {n} hash {h:#018x} (locked {len}, {hash:#018x})"
            ));
        }
        if !matches_stats(&g.samples, STATS[i]) {
            bad.push(format!(
                "{i}: {args}: stats ({sum:e}, {sq:e}, {proj:e}) vs locked ({s0:e}, {s2:e}, {sp:e})"
            ));
        }
    }
    assert!(bad.is_empty(), "changed output:\n{}", bad.join("\n"));
}

/// The tolerant fingerprint is far from vacuous: for every case, a 0.1 % gain change or a
/// one-sample delay of the output is rejected.
#[test]
fn tolerant_fingerprint_detects_small_changes() {
    let mut missed = Vec::new();
    for (i, &(args, ..)) in CASES.iter().enumerate() {
        let g = gen_case(args);
        let (gain, delay): (Samples, Samples) = match &g.samples {
            Samples::Real(v) => (
                v.iter().map(|x| x * 1.001).collect::<Vec<_>>().into(),
                std::iter::once(0.0)
                    .chain(v[..v.len() - 1].iter().copied())
                    .collect::<Vec<_>>()
                    .into(),
            ),
            Samples::Complex(v) => (
                v.iter().map(|x| x * 1.001).collect::<Vec<_>>().into(),
                std::iter::once(Default::default())
                    .chain(v[..v.len() - 1].iter().copied())
                    .collect::<Vec<_>>()
                    .into(),
            ),
        };
        for (what, s) in [("gain", &gain), ("delay", &delay)] {
            if matches_stats(s, STATS[i]) {
                missed.push(format!("{i}: {args}: {what}"));
            }
        }
    }
    assert!(missed.is_empty(), "not detected:\n{}", missed.join("\n"));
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
