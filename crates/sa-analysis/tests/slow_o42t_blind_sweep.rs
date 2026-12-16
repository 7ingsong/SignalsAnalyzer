//! Tester, slow sweep (release, `scripts/test.sh slow`, CI group "rest"): O-42 blind Auto
//! over many generated test2-like records (Fd 6400 Hz, LU 80 / LG 16, 30 channels, 666
//! symbols) with a known truth — QPSK / 16-QAM, model A / B, residual offsets within
//! ±0.05 Hz, LS errors within ±0.008 samples per symbol (inside the blind bound 0.01),
//! 25…35 dB — and real noise records analysed on small layouts (false accepts < 0.5 %).
//! About 160 + 240 records.

use std::f64::consts::TAU;

use rayon::prelude::*;
use sa_analysis::ofdm::channels::FormationModel;
use sa_analysis::ofdm::{ChannelAnalysis, ChannelParams, analyze_channels};
use sa_core::{Complex32, Samples};
use sa_dsp::fir::C64;
use sa_gen::{OfdmModulation, OfdmParams, Rng, add_awgn};

fn analytic(s: &Samples, sr: f64) -> Vec<Complex32> {
    sa_dsp::detect::analytic(s, sr, None, None, &sa_dsp::no_progress).unwrap()
}

struct Case {
    m: OfdmModulation,
    model_b: bool,
    seed: u64,
    err: f64,
    ls_err: f64,
    snr: f64,
}

/// Returns a failure description, or None.
fn run(c: &Case) -> Option<String> {
    let mut p = OfdmParams::test2().with_duration(10.0);
    p.modulation = c.m;
    p.seed = c.seed;
    p.offset_hz = 1.3;
    let mut d = sa_gen::ofdm_data(&p);
    if c.model_b {
        for (k, row) in d.iter_mut().enumerate() {
            for (ch, v) in row.iter_mut().enumerate() {
                let b = (p.first_bin + ch as i64) as f64;
                *v *= C64::from_polar(1.0, (TAU * p.k() * b * k as f64).rem_euclid(TAU));
            }
        }
    }
    let x = add_awgn(&sa_gen::ofdm_with_data(&p, &d), c.snr, c.seed + 1);
    let z = analytic(&x, p.sample_rate);
    let mut q = ChannelParams::new(p.lu, p.lg, 96.0 + c.ls_err, 16.0);
    q.backoff = 8.0;
    q.offset_hz = p.offset_hz + c.err;
    q.symbol_rotation = Some(0.0);
    let a = analyze_channels(&z, p.sample_rate, true, &q, &sa_dsp::no_progress).unwrap();
    let what = format!(
        "{:?} B {} seed {} err {:+.4} ls {:+.4} {} dB",
        c.m, c.model_b, c.seed, c.err, c.ls_err, c.snr
    );
    let want = if c.model_b {
        FormationModel::B
    } else {
        FormationModel::A
    };
    if a.formation != want {
        return Some(format!("{what}: formation {:?}", a.formation));
    }
    let Some(bs) = a.blind_correct() else {
        return Some(format!("{what}: refused"));
    };
    let mut q2 = a.params;
    (q2.offset_hz, q2.ls, q2.rotation) = (bs.sync.offset_hz, bs.sync.ls, bs.sync.rotation);
    let b: ChannelAnalysis =
        analyze_channels(&z, p.sample_rate, true, &q2, &sa_dsp::no_progress).unwrap();
    let evm = b.evm_report(None).map_or(0.0, |r| r.static_db);
    let evm_max = if c.snr >= 30.0 { -28.0 } else { -22.0 };
    let off_max = if c.snr >= 30.0 { 2e-3 } else { 3e-3 };
    let off = bs.sync.offset_hz - p.offset_hz;
    // Model B's continuous carriers carry no timing drift in their phases (the known turn
    // 2π·K·b per symbol is computed from the LS in use and absorbs it): LS stays as given.
    let ls = if c.model_b {
        bs.sync.ls - a.params.ls
    } else {
        bs.sync.ls - 96.0
    };
    if off.abs() > off_max || ls.abs() > 1e-3 || evm > evm_max {
        return Some(format!(
            "{what}: offset {off:+.2e} Hz, LS {ls:+.2e}, EVM {evm:.1} dB"
        ));
    }
    None
}

/// QPSK / 16-QAM × model A / B × 40 seeds: every record corrected to the targets (residual
/// 2·10⁻³ Hz at ≥ 30 dB, 3·10⁻³ at 25 dB; LS 10⁻³ (model A; model B: unchanged); EVM
/// ≤ −28 dB at ≥ 30 dB SNR, ≤ −22 dB at 25 dB).
#[test]
fn sweep_blind_auto_targets() {
    let mut cases = Vec::new();
    for m in [OfdmModulation::Qpsk, OfdmModulation::Qam16] {
        for model_b in [false, true] {
            for seed in 0..40u64 {
                let mut r = Rng::new(seed * 7 + 3);
                cases.push(Case {
                    m,
                    model_b,
                    seed: 500 + seed,
                    err: (r.uniform() - 0.5) * 0.1,
                    ls_err: (r.uniform() - 0.5) * 0.016,
                    snr: [25.0, 30.0, 35.0][seed as usize % 3],
                });
            }
        }
    }
    let bad: Vec<String> = cases.par_iter().filter_map(run).collect();
    eprintln!("{} of {} records off target", bad.len(), cases.len());
    assert!(bad.is_empty(), "{bad:#?}");
}

/// Real noise records (white Gaussian, no OFDM) through the channel FFT on the test2 grid
/// (bins 5…34 given, 666 symbols), then cut to small layouts — 3…10 channels × 32…200
/// symbols (on small layouts alone the occupancy finds no channel, so nothing would reach the
/// guard) — and the whole 30 × 666 layout: blind Auto accepts < 0.5 % of the small layouts
/// and none of the whole ones.
#[test]
fn sweep_noise_false_accepts() {
    let layouts = [(3usize, 32usize), (4, 200), (8, 64), (10, 100)];
    let seeds: Vec<u64> = (0..60u64).map(|s| 9000 + s).collect();
    let out: Vec<(usize, usize)> = seeds
        .par_iter()
        .map(|&seed| {
            let n = 668 * 96;
            let mut rng = Rng::new(seed);
            let x: Vec<f32> = (0..n).map(|_| (0.2 * rng.gaussian()) as f32).collect();
            let z = analytic(&Samples::Real(x.into()), 6400.0);
            let mut q = ChannelParams::new(80, 16, 96.0, 16.0);
            q.bins = Some((5, 34));
            q.symbol_rotation = Some(0.0);
            let a = analyze_channels(&z, 6400.0, true, &q, &sa_dsp::no_progress).unwrap();
            assert_eq!(a.channel_bins.len(), 30, "seed {seed}");
            let whole = usize::from(a.blind_correct().is_some());
            let mut small = 0;
            for (i, &(nb, ns)) in layouts.iter().enumerate() {
                // A different stretch of the record and of the bins for every layout.
                let (k0, b0) = (i * 150, i * 5);
                let mut c = a.clone();
                c.channel_bins = a.channel_bins[b0..b0 + nb].to_vec();
                c.pilots.clear();
                c.modulation.clear();
                c.dc_carrier = None;
                c.service = None;
                c.scattered = None;
                c.track = None;
                c.nsym = ns;
                c.values = a.values[k0 * a.nbins..(k0 + ns) * a.nbins].to_vec();
                c.symbol_starts = a.symbol_starts[k0..k0 + ns].to_vec();
                small += usize::from(c.blind_correct().is_some());
            }
            (whole, small)
        })
        .collect();
    let whole: usize = out.iter().map(|o| o.0).sum();
    let small: usize = out.iter().map(|o| o.1).sum();
    let total = seeds.len() * layouts.len();
    eprintln!(
        "noise: {whole} of {} whole records, {small} of {total} small layouts accepted",
        seeds.len()
    );
    assert_eq!(whole, 0);
    assert!(small * 200 <= total, "{small} of {total}");
}
