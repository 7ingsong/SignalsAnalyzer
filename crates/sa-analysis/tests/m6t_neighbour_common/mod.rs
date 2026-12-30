//! Shared helpers of the O-30 / O-31 neighbour-band checks (`m6t_cpless_blocks_neighbour.rs`
//! with a few seeds, `slow_o30_neighbour_sweep.rs` with 10): the HF-modem-like block (73
//! channels, bins 9…81 of the 37.5 Hz grid), its outer 4 channels on each side optionally
//! rolled off (a receiver filter), with band noise (no CP of this signal) beside it — above
//! (bins 82…94), below (2…8), on both sides, after a gap or 3 bins wide; flat or with ramped
//! edges (its outer bins −6 / −3 dB) — at `rel` dB per bin re the channels, and the checks of
//! the channel count of ADP and of the channel analysis from it:
//!
//! 1. no channel of the block is ever lost, whatever the neighbour's level, shape or side;
//! 2. a band clearly under the block's level is out (exactly the block);
//! 3. a flat band is out wholly or in wholly (no partial band).
#![allow(dead_code)]

use rustfft::FftPlanner;
use rustfft::num_complex::Complex64;
use sa_analysis::ofdm::{self, ChannelParams, OfdmAdpParams};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmParams, add_awgn};

/// The block's bins.
pub const BLOCK: (i64, i64) = (9, 81);
/// The neighbour bands: above and below the block.
pub const ABOVE: (i64, i64) = (82, 94);
pub const BELOW: (i64, i64) = (2, 8);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Side {
    Above,
    Below,
    Both,
    /// 13 bins above after `g` empty bins (85…97 for g = 3).
    GapAbove(i64),
    /// Below after `g` empty bins (bins 2…8 − g).
    GapBelow(i64),
    /// 3 bins next to the block: 82…84.
    NarrowAbove,
    /// 3 bins next to the block: 6…8.
    NarrowBelow,
}

impl Side {
    pub fn bands(self) -> Vec<(i64, i64)> {
        match self {
            Side::Above => vec![ABOVE],
            Side::Below => vec![BELOW],
            Side::Both => vec![ABOVE, BELOW],
            Side::GapAbove(g) => vec![(ABOVE.0 + g, ABOVE.1 + g)],
            Side::GapBelow(g) => vec![(BELOW.0, BELOW.1 - g)],
            Side::NarrowAbove => vec![(82, 84)],
            Side::NarrowBelow => vec![(6, 8)],
        }
    }
}

/// Above, below and both sides.
pub const SIDES: [Side; 3] = [Side::Above, Side::Below, Side::Both];

/// One record: the neighbour's side, level (dB per bin re the channels), the block's roll-off
/// (dB at its outermost channel, linear over its outer 4 channels on each side), whether the
/// neighbour's edges are ramped (its outer bins −6 / −3 dB), SNR (dB) and seed.
#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub side: Side,
    pub rel: f64,
    pub rolloff: f64,
    pub ramp: bool,
    pub snr: f64,
    pub seed: u64,
}

fn real(s: Samples) -> Vec<f32> {
    match s {
        Samples::Real(v) => v.to_vec(),
        Samples::Complex(_) => unreachable!("real expected"),
    }
}

/// Flat real band noise over `[lo_hz, hi_hz]`, unit RMS.
fn band_noise(n: usize, sr: f64, lo_hz: f64, hi_hz: f64, seed: u64) -> Vec<f64> {
    let w = real(sa_gen::white_noise(n, 1.0, false, seed));
    let mut spec: Vec<Complex64> = w
        .iter()
        .map(|v| Complex64::new(f64::from(*v), 0.0))
        .collect();
    let mut planner = FftPlanner::<f64>::new();
    planner.plan_fft_forward(n).process(&mut spec);
    for (i, v) in spec.iter_mut().enumerate() {
        let f = i.min(n - i) as f64 * sr / n as f64;
        if !(lo_hz..=hi_hz).contains(&f) {
            *v = Complex64::new(0.0, 0.0);
        }
    }
    planner.plan_fft_inverse(n).process(&mut spec);
    let b: Vec<f64> = spec.iter().map(|v| v.re).collect();
    let r = (b.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
    b.into_iter().map(|v| v / r).collect()
}

/// `x` through the gain `g(f / shift)` dB (zero phase).
fn shape(x: &[f64], sr: f64, shift: f64, g: &dyn Fn(f64) -> f64) -> Vec<f64> {
    let n = x.len();
    let mut spec: Vec<Complex64> = x.iter().map(|v| Complex64::new(*v, 0.0)).collect();
    let mut planner = FftPlanner::<f64>::new();
    planner.plan_fft_forward(n).process(&mut spec);
    for (i, v) in spec.iter_mut().enumerate() {
        let f = i.min(n - i) as f64 * sr / n as f64;
        *v *= 10f64.powf(g(f / shift) / 20.0);
    }
    planner.plan_fft_inverse(n).process(&mut spec);
    spec.iter().map(|v| v.re / n as f64).collect()
}

/// 10 s of the HF-modem-like block (no burst) as `c` says, then white noise at `c.snr` dB.
pub fn record(c: &Case) -> (OfdmParams, Signal) {
    let mut p = OfdmParams::hf_modem_like(9600.0).with_duration(10.0);
    p.burst = None;
    p.seed = c.seed;
    let x = real(sa_gen::ofdm(&p));
    let n = x.len();
    let px = x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / n as f64;
    let sh = p.shift();
    let mut y: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
    if c.rolloff != 0.0 {
        let r = c.rolloff;
        y = shape(&y, p.sample_rate, sh, &|b: f64| {
            if b > 77.5 {
                -r * (b - 77.5).min(4.0) / 4.0
            } else if b < 12.5 {
                -r * (12.5 - b).min(4.0) / 4.0
            } else {
                0.0
            }
        });
    }
    for (k, (lo, hi)) in c.side.bands().into_iter().enumerate() {
        let mut b = band_noise(
            n,
            p.sample_rate,
            (lo as f64 - 0.5) * sh,
            (hi as f64 + 0.5) * sh,
            c.seed * 10 + k as u64,
        );
        if c.ramp {
            let (l, h) = (lo as f64, hi as f64);
            b = shape(&b, p.sample_rate, sh, &|f: f64| {
                let d = (f - l).min(h - f) + 0.5;
                if d < 0.0 {
                    0.0
                } else if d < 1.0 {
                    -6.0
                } else if d < 2.0 {
                    -3.0
                } else {
                    0.0
                }
            });
        }
        let g = (px / 73.0 * (hi - lo + 1) as f64 * 10f64.powf(c.rel / 10.0)).sqrt();
        for (a, v) in y.iter_mut().zip(&b) {
            *a += g * v;
        }
    }
    let y: Vec<f32> = y.into_iter().map(|v| v as f32).collect();
    let s = add_awgn(&Samples::Real(y.into()), c.snr, c.seed + 100);
    (p, Signal::new(s, 9600.0, "neighbour"))
}

/// ADP's (channels, first bin, last bin) and the channel analysis' bins from it.
pub fn spans(p: &OfdmParams, s: &Signal) -> ((usize, i64, i64), Vec<i64>) {
    let pr = ofdm::prepare(s, &Selection::default(), &no_progress).unwrap();
    let mut a = OfdmAdpParams::new(p.lu, p.lg);
    a.ls = Some(p.ls() as f64);
    a.band = pr.band;
    let r = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &a, &no_progress).unwrap();
    let c = ChannelParams::from_adp(&r, pr.band);
    let an = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &c, &no_progress).unwrap();
    (
        (r.channels, r.first_bin, r.last_bin),
        an.channel_bins.clone(),
    )
}

/// Which neighbour bands are counted, when the bins hold every channel of the block, nothing
/// else outside the bands and each band wholly or not at all: `Some(mask)` (bit k: band k of
/// `side.bands()`); `None` otherwise.
pub fn whole_bands_of_bins(side: Side, bins: &[i64]) -> Option<u32> {
    let bands = side.bands();
    let mut want: Vec<i64> = (BLOCK.0..=BLOCK.1).collect();
    let mut mask = 0;
    for (k, &(lo, hi)) in bands.iter().enumerate() {
        let n = bins.iter().filter(|&&b| (lo..=hi).contains(&b)).count() as i64;
        if n == hi - lo + 1 {
            mask |= 1 << k;
            want.extend(lo..=hi);
        } else if n != 0 {
            return None;
        }
    }
    want.sort_unstable();
    (want == bins).then_some(mask)
}

/// What one run gave.
#[derive(Debug)]
pub struct Outcome {
    /// Block channels missing from the channel analysis.
    pub lost: Vec<i64>,
    /// ADP's span misses a block channel (first bin above 9, last under 81, or fewer than 73).
    pub adp_lost: bool,
    /// Exactly the block in ADP and in the channel analysis.
    pub exact: bool,
    /// The channel analysis holds each band wholly or not at all (and nothing else).
    pub whole: bool,
    pub desc: String,
}

pub fn run(c: &Case) -> Outcome {
    let (p, s) = record(c);
    let ((n, lo, hi), ch) = spans(&p, &s);
    let lost: Vec<i64> = (BLOCK.0..=BLOCK.1).filter(|b| !ch.contains(b)).collect();
    let exact =
        (n, lo, hi) == (73, BLOCK.0, BLOCK.1) && ch == (BLOCK.0..=BLOCK.1).collect::<Vec<_>>();
    let desc = format!(
        "{:?} {:+} dB{}, roll-off {} dB, SNR {}, seed {}: adp ({n}, {lo}, {hi}), channels {} \
         ({:?}…{:?}), lost {lost:?}",
        c.side,
        c.rel,
        if c.ramp { " ramped" } else { "" },
        c.rolloff,
        c.snr,
        c.seed,
        ch.len(),
        ch.first(),
        ch.last()
    );
    Outcome {
        adp_lost: lo > BLOCK.0 || hi < BLOCK.1 || n < 73,
        exact,
        whole: whole_bands_of_bins(c.side, &ch).is_some(),
        lost,
        desc,
    }
}

/// What a set of runs must show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Expect {
    /// No channel of the block lost (a neighbour bin may be counted).
    Keep,
    /// No channel lost, each band wholly in or wholly out.
    Whole,
    /// Exactly the block (the band out).
    Out,
}

/// Runs every combination; returns the failures.
#[allow(clippy::too_many_arguments)]
pub fn sweep(
    sides: &[Side],
    rels: &[f64],
    rolloffs: &[f64],
    ramps: &[bool],
    snrs: &[f64],
    seeds: &[u64],
    expect: Expect,
) -> Vec<String> {
    let mut fails = Vec::new();
    for &side in sides {
        for &rel in rels {
            for &rolloff in rolloffs {
                for &ramp in ramps {
                    for &snr in snrs {
                        for &seed in seeds {
                            let c = Case {
                                side,
                                rel,
                                rolloff,
                                ramp,
                                snr,
                                seed,
                            };
                            let o = run(&c);
                            eprintln!("{}", o.desc);
                            if !o.lost.is_empty() || o.adp_lost {
                                fails.push(format!("channel lost: {}", o.desc));
                            } else if expect == Expect::Whole && !o.whole {
                                fails.push(format!("partial band: {}", o.desc));
                            } else if expect == Expect::Out && !o.exact {
                                fails.push(format!("band counted: {}", o.desc));
                            }
                        }
                    }
                }
            }
        }
    }
    fails
}
