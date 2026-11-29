//! Shared helpers of the M4 tester suites (`m4t_*.rs`): signal synthesis with known symbols
//! and Es/N0, BER/slip measurement against the source (rotation and alignment resolved per
//! block), and theoretical BER curves.
#![allow(dead_code)]

use sa_analysis::phaseplane::{
    self, Constellation as PpConst, ConstellationKind, DemodParams, DemodResult, bits,
};
use sa_core::{Complex32, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{Constellation, Pulse, Rng, ShapedExtra, ShapedParams};

/// A modulation under test: demodulator constellation family and n-Ary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Modu {
    pub kind: ConstellationKind,
    pub n: u32,
}

impl Modu {
    pub const BPSK: Modu = Modu {
        kind: ConstellationKind::Psk,
        n: 2,
    };
    pub const QPSK: Modu = Modu {
        kind: ConstellationKind::Psk,
        n: 4,
    };
    pub const PSK8: Modu = Modu {
        kind: ConstellationKind::Psk,
        n: 8,
    };
    pub const PSK16: Modu = Modu {
        kind: ConstellationKind::Psk,
        n: 16,
    };
    pub const QAM16: Modu = Modu {
        kind: ConstellationKind::Qam16,
        n: 16,
    };
    pub const QAM64: Modu = Modu {
        kind: ConstellationKind::Qam64,
        n: 64,
    };

    pub fn psk(n: u32) -> Modu {
        Modu {
            kind: ConstellationKind::Psk,
            n,
        }
    }

    pub fn constellation(self) -> PpConst {
        PpConst::new(self.kind, self.n)
    }

    pub fn name(self) -> String {
        self.constellation().describe()
    }

    pub fn bits(self) -> u32 {
        self.constellation().bits_per_symbol()
    }

    /// Demodulator parameters for this modulation.
    pub fn dp(self, carrier: f64, br: f64) -> DemodParams {
        DemodParams {
            carrier,
            br,
            n_ary: self.n,
            kind: self.kind,
            ..DemodParams::default()
        }
    }
}

/// Description of a synthetic test signal.
#[derive(Debug, Clone)]
pub struct Spec {
    pub modu: Modu,
    pub sr: f64,
    pub fc: f64,
    pub br: f64,
    pub alpha: Option<f64>,
    pub nsym: usize,
    pub complex: bool,
    /// Es/N0 in dB (None: noiseless).
    pub esn0: Option<f64>,
    pub seed: u64,
    pub extra: ShapedExtra,
}

impl Spec {
    pub fn new(modu: Modu, esn0: Option<f64>, seed: u64) -> Spec {
        Spec {
            modu,
            sr: 8000.0,
            fc: 1800.0,
            br: 1200.0,
            alpha: Some(0.35),
            nsym: 20_000,
            complex: false,
            esn0,
            seed,
            extra: ShapedExtra::default(),
        }
    }

    fn shaped(&self) -> ShapedParams {
        ShapedParams {
            constellation: Constellation::Qpsk,
            pulse: match self.alpha {
                Some(a) => Pulse::rrc(a),
                None => Pulse::Rect,
            },
            sample_rate: self.sr,
            carrier: self.fc,
            baud: self.br,
            len: (self.nsym as f64 * self.sr / self.br).round() as usize,
            amp: 0.3,
            complex: self.complex,
            seed: self.seed,
        }
    }

    /// Full-band SNR (sa-gen definition) that gives Es/N0 `esn0`.
    pub fn snr_for(&self, esn0: f64) -> f64 {
        let k = if self.complex { 1.0 } else { 2.0 };
        esn0 - 10.0 * (self.sr / (k * self.br)).log10()
    }

    /// The signal and the sent constellation indices (demodulator constellation numbering).
    pub fn build(&self) -> (Signal, Vec<u32>) {
        let p = self.shaped();
        let n = sa_gen::shaped_symbol_count(&p);
        let c = self.modu.constellation();
        let idx = random_indices(n, c.order(), self.seed ^ 0x5eed);
        let mut extra = self.extra.clone();
        if extra.symbols.is_none() {
            extra.symbols = Some(points_of(&c, &idx));
        }
        let clean = sa_gen::shaped_with(&p, &extra);
        let x = match self.esn0 {
            Some(e) => sa_gen::add_awgn(&clean, self.snr_for(e), self.seed + 1000),
            None => clean,
        };
        (Signal::new(x, self.sr, "m4t"), idx)
    }
}

pub fn random_indices(n: usize, order: u32, seed: u64) -> Vec<u32> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| (rng.next_u64() % u64::from(order)) as u32)
        .collect()
}

pub fn points_of(c: &PpConst, idx: &[u32]) -> Vec<(f64, f64)> {
    idx.iter()
        .map(|&i| {
            let p = c.point(i);
            (f64::from(p.re), f64::from(p.im))
        })
        .collect()
}

pub fn demod(s: &Signal, dp: &DemodParams) -> DemodResult {
    phaseplane::demodulate(s, &Selection::default(), dp, &no_progress).unwrap()
}

/// Rotate point `idx` of `c` by `r` steps of `2π/symmetry` and decide.
fn rotated(c: &PpConst, idx: u32, r: u32) -> u32 {
    let a = std::f64::consts::TAU * f64::from(r) / f64::from(c.symmetry());
    let z = c.point(idx) * Complex32::from_polar(1.0, a as f32);
    c.decide(z)
}

/// BER measurement against the source.
#[derive(Debug, Clone, Copy, Default)]
pub struct Ber {
    pub bits: usize,
    pub errors: usize,
    pub sym_errors: usize,
    pub symbols: usize,
    /// Changes of (alignment, rotation) between blocks: cycle slips + clock slips.
    pub slips: usize,
    /// Changes of the alignment only (clock slips).
    pub clock_slips: usize,
    /// Alignment of the first block (demod symbol k = source symbol k + offset).
    pub offset: i64,
}

impl Ber {
    pub fn ber(&self) -> f64 {
        if self.bits == 0 {
            f64::NAN
        } else {
            self.errors as f64 / self.bits as f64
        }
    }
    pub fn ser(&self) -> f64 {
        self.sym_errors as f64 / self.symbols.max(1) as f64
    }
}

/// Absolute (coherent) BER with the PLL ambiguity and the alignment resolved per block of
/// `block` symbols, from demodulated symbol `skip` on.
pub fn measure_ber(r: &DemodResult, src: &[u32], skip: usize, block: usize) -> Ber {
    measure_ber_at(r, src, skip, block, 2)
}

/// [`measure_ber`] with the first alignment searched in `centre ± 8`.
pub fn measure_ber_at(r: &DemodResult, src: &[u32], skip: usize, block: usize, centre: i64) -> Ber {
    let c = &r.constellation;
    let d = r.indices();
    let sym = c.symmetry();
    let nb = c.bits_per_symbol();
    let mut out = Ber::default();
    let mut prev: Option<(i64, u32)> = None;
    let mut k0 = skip;
    while k0 + block <= d.len() {
        let k1 = k0 + block;
        let offs: Vec<i64> = match prev {
            None => (centre - 8..centre + 8).collect(),
            Some((o, _)) => (o - 3..=o + 3).collect(),
        };
        let mut best: Option<(usize, i64, u32)> = None;
        for &o in &offs {
            if k0 as i64 + o < 0 || (k1 as i64 + o) as usize > src.len() {
                continue;
            }
            for rot in 0..sym {
                let e = (k0..k1)
                    .filter(|&k| rotated(c, src[(k as i64 + o) as usize], rot) != d[k])
                    .count();
                if best.is_none_or(|b| e < b.0) {
                    best = Some((e, o, rot));
                }
            }
        }
        let Some((se, o, rot)) = best else { break };
        if let Some((po, pr)) = prev {
            if po != o || pr != rot {
                out.slips += 1;
            }
            if po != o {
                out.clock_slips += 1;
            }
        } else {
            out.offset = o;
        }
        prev = Some((o, rot));
        out.sym_errors += se;
        out.symbols += block;
        for k in k0..k1 {
            let want = c.label(rotated(c, src[(k as i64 + o) as usize], rot));
            let got = c.label(d[k]);
            out.errors += (want ^ got).count_ones() as usize;
        }
        out.bits += block * nb as usize;
        k0 = k1;
    }
    out
}

/// Differential bit errors (PSK) against the source over the aligned range.
pub fn differential_bit_errors(
    r: &DemodResult,
    src: &[u32],
    offset: i64,
    skip: usize,
) -> (usize, usize) {
    let c = &r.constellation;
    let d = r.indices();
    let k1 = d.len().min((src.len() as i64 - offset) as usize);
    let got: Vec<u32> = d[skip..k1].to_vec();
    let want: Vec<u32> = (skip..k1)
        .map(|k| src[(k as i64 + offset) as usize])
        .collect();
    let a = bits::symbol_bits(&got, c, true);
    let b = bits::symbol_bits(&want, c, true);
    let e = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    (e, a.len())
}

/// Gaussian tail Q(x).
pub fn q(x: f64) -> f64 {
    0.5 * erfc(x / std::f64::consts::SQRT_2)
}

/// erfc with good relative accuracy in the tail (Numerical Recipes erfcc, rel. err < 1.2e-7).
pub fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t
        * (-z * z - 1.26551223
            + t * (1.00002368
                + t * (0.37409196
                    + t * (0.09678418
                        + t * (-0.18628806
                            + t * (0.27886807
                                + t * (-1.13520398
                                    + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
            .exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

/// Theoretical Gray-coded BER at Es/N0 (dB) for coherent detection.
pub fn ber_theory(m: Modu, esn0_db: f64) -> f64 {
    let es = 10f64.powf(esn0_db / 10.0);
    let k = f64::from(m.bits());
    match (m.kind, m.n) {
        (ConstellationKind::Psk, 2) => q((2.0 * es).sqrt()),
        (ConstellationKind::Psk, 4) => q(es.sqrt()),
        (ConstellationKind::Psk, n) => {
            2.0 / k * q((2.0 * es).sqrt() * (std::f64::consts::PI / f64::from(n)).sin())
        }
        (_, n) => {
            let mm = f64::from(n);
            4.0 / k * (1.0 - 1.0 / mm.sqrt()) * q((3.0 * es / (mm - 1.0)).sqrt())
        }
    }
}

/// Es/N0 (dB) at which the theoretical BER equals `target` (bisection).
pub fn esn0_for(m: Modu, target: f64) -> f64 {
    let (mut lo, mut hi) = (-5.0, 40.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if ber_theory(m, mid) > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Es/N0 (dB) where a measured curve `(esn0, ber)` crosses `target` (log-linear interpolation).
pub fn crossing(curve: &[(f64, f64)], target: f64) -> Option<f64> {
    for w in curve.windows(2) {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        if y0 >= target && y1 <= target && y0 > 0.0 {
            let (l0, l1, lt) = (y0.log10(), y1.max(1e-12).log10(), target.log10());
            if (l0 - l1).abs() < 1e-12 {
                return Some(x0);
            }
            return Some(x0 + (x1 - x0) * (l0 - lt) / (l0 - l1));
        }
    }
    None
}

/// Wall-clock seconds of `f`.
pub fn timed<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let t = std::time::Instant::now();
    let v = f();
    (v, t.elapsed().as_secs_f64())
}
