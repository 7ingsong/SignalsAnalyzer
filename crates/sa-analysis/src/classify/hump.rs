//! K-4: the carrier of a linear modulation's hump from features a channel cannot move: the
//! edges of a band-limited pulse spectrum (where it falls steeply) and the nulls of a rect
//! pulse's sinc². Used to tell a π/4-DQPSK from a QPSK whose band a channel tilted.
//!
//! Why: a π/4-DQPSK at Fc is, at its symbol instants, a QPSK at Fc + Br/8 (its phase turns
//! by π/4 per symbol on top of a QPSK sequence). X⁴ puts a line at `4·(Fc ± Br/8)` either way,
//! and every symbol-rate statistic (`arg Σ (z_k·z̄_{k−1})⁴` included) agrees between the two
//! hypotheses once the carrier is chosen. They differ only in where the pulse spectrum is
//! centred: on Fc or on the line. A tilted channel (an echo one sample late) moves the centre
//! estimates (centroid, clock feature) by up to Br/8, but not the steep edges of an RRC
//! spectrum or the nulls of a rect one.

use sa_dsp::spectrum::PowerSpectrum;
use serde::Serialize;

/// Edge test: the edges at a quarter of the hump's dynamic range above the floor must fall by
/// at least this many dynamic ranges per Br (RRC π/4-DQPSK 0–35 dB: 2.7–4.1; the sloping
/// shoulders of a tilted rect QPSK 0.3–1.6, a rect pulse 0.7–2.2).
pub const EDGE_STEEP: f64 = 2.5;
/// Null test: both nulls at least this deep (dB) under the median of their search window.
pub const NULL_DEPTH_DB: f64 = 5.0;
/// The hump must stand at least this far (dB) above the floor.
const MIN_DYN_DB: f64 = 5.0;
/// [`Hump::firm`]: the edge midpoints at a quarter and at half of the height agree within
/// this (× Br). An echo about a symbol long puts ripple and notches ~Br/2 apart on a rect
/// hump, which moves the edges at one level by 0.09–0.13·Br but not at both alike.
pub const FIRM_BR: f64 = 0.01;

/// How [`Hump::carrier`] was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum HumpMethod {
    /// The steep edges of a band-limited (RRC-like) spectrum.
    Edges,
    /// The sinc nulls of a rect pulse (an echo's notches can fake them).
    Nulls,
}

impl HumpMethod {
    /// `steep edges` / `sinc nulls`.
    pub fn name(self) -> &'static str {
        match self {
            HumpMethod::Edges => "steep edges",
            HumpMethod::Nulls => "sinc nulls",
        }
    }
}

/// The hump's carrier from features a channel does not move ([`hump_carrier`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Hump {
    /// Carrier, Hz.
    pub carrier: f64,
    /// How it was found.
    pub method: HumpMethod,
    /// Edges, and the midpoints at a quarter and at half of the height agree within
    /// [`FIRM_BR`]: no echo ripple moved them.
    pub firm: bool,
}

/// A level `db` (dB per bin) at `f0 + k·df`, `None` outside.
struct Spec<'a> {
    f0: f64,
    df: f64,
    db: &'a [f64],
}

impl Spec<'_> {
    fn range(&self) -> (f64, f64) {
        (
            self.f0,
            self.f0 + (self.db.len().saturating_sub(1)) as f64 * self.df,
        )
    }

    fn at(&self, f: f64) -> Option<f64> {
        let x = (f - self.f0) / self.df;
        if x.is_nan() || x < 0.0 || x > (self.db.len() - 1) as f64 {
            return None;
        }
        let i = (x.floor() as usize).min(self.db.len().saturating_sub(2));
        let t = x - i as f64;
        Some(self.db[i] * (1.0 - t) + self.db[(i + 1).min(self.db.len() - 1)] * t)
    }
}

/// The carrier of the hump around X^N's line `line` (Br `br`) from its steep edges or its
/// sinc nulls; `None` if neither is clear (the hump's centre is then unknown). `db` is the
/// averaged spectrum (dB per bin at `f0 + k·df`), `floor_db` its noise floor, `lo..hi` the
/// usable frequencies (away from 0 Hz and sr/2 for a real signal).
pub fn hump_carrier(
    f0: f64,
    df: f64,
    db: &[f64],
    floor_db: f64,
    (lo, hi): (f64, f64),
    line: f64,
    br: f64,
) -> Option<Hump> {
    if db.len() < 8 || !(df > 0.0 && br > 0.0 && line.is_finite() && floor_db.is_finite()) {
        return None;
    }
    // Smooth over Br/32 (linear power) so that single bins do not decide.
    let k = ((br / 32.0 / df).round() as usize).max(1);
    let lin: Vec<f64> = db.iter().map(|d| 10f64.powf(d / 10.0)).collect();
    let mut acc = vec![0.0; lin.len() + 1];
    for (i, v) in lin.iter().enumerate() {
        acc[i + 1] = acc[i] + v;
    }
    let sm: Vec<f64> = (0..lin.len())
        .map(|i| {
            let a = i.saturating_sub(k / 2);
            let b = (i + k / 2 + 1).min(lin.len());
            10.0 * ((acc[b] - acc[a]) / (b - a) as f64).max(1e-30).log10()
        })
        .collect();
    let s = Spec { f0, df, db: &sm };
    let (r0, r1) = s.range();
    let (lo, hi) = (lo.max(r0), hi.min(r1));
    let step = br / 256.0;
    let grid = |a: f64, b: f64| {
        let n = ((b - a) / step).ceil().max(1.0) as usize;
        (0..=n).map(move |i| a + (b - a) * i as f64 / n as f64)
    };
    let peak = grid((line - br).max(lo), (line + br).min(hi))
        .filter_map(|f| s.at(f))
        .fold(f64::NEG_INFINITY, f64::max);
    let dynr = peak - floor_db;
    if dynr.is_nan() || dynr < MIN_DYN_DB {
        return None;
    }
    if let Some(c) = edges(&s, (lo, hi), line, br, floor_db, dynr, 0.25, true) {
        let half = edges(&s, (lo, hi), line, br, floor_db, dynr, 0.5, false);
        return Some(Hump {
            carrier: c,
            method: HumpMethod::Edges,
            firm: half.is_some_and(|h| (h - c).abs() <= FIRM_BR * br),
        });
    }
    nulls(&s, (lo, hi), line, br).map(|c| Hump {
        carrier: c,
        method: HumpMethod::Nulls,
        firm: false,
    })
}

/// Midpoint of the edges at `frac` of the dynamic range above the floor; with `steep`, only
/// if both fall by at least [`EDGE_STEEP`] dynamic ranges per Br.
#[allow(clippy::too_many_arguments)]
fn edges(
    s: &Spec<'_>,
    (lo, hi): (f64, f64),
    line: f64,
    br: f64,
    floor: f64,
    dynr: f64,
    frac: f64,
    steep: bool,
) -> Option<f64> {
    let lev = floor + frac * dynr;
    let mut e = [0.0; 2];
    for (j, side) in [-1.0, 1.0].into_iter().enumerate() {
        let n = 333;
        let mut prev = (line, s.at(line)?);
        let mut cross = None;
        for i in 1..=n {
            let f = line + side * 1.3 * br * i as f64 / n as f64;
            if f < lo || f > hi {
                return None;
            }
            let v = s.at(f)?;
            if v < lev {
                let t = (prev.1 - lev) / (prev.1 - v).max(1e-12);
                cross = Some(prev.0 + (f - prev.0) * t);
                break;
            }
            prev = (f, v);
        }
        let c = cross?;
        if steep {
            let a = s.at(c - side * 0.1 * br)?;
            let b = s.at(c + side * 0.1 * br)?;
            if (a - b) / 0.2 / dynr < EDGE_STEEP {
                return None;
            }
        }
        e[j] = c;
    }
    Some(0.5 * (e[0] + e[1]))
}

/// Midpoint of the deepest points 0.7–1.3 Br on each side of the line, if both are nulls
/// (inside the window and [`NULL_DEPTH_DB`] under its median).
fn nulls(s: &Spec<'_>, (lo, hi): (f64, f64), line: f64, br: f64) -> Option<f64> {
    let mut m = [0.0; 2];
    for (j, side) in [-1.0, 1.0].into_iter().enumerate() {
        let pts: Vec<(f64, f64)> = (0..=120)
            .map(|i| line + side * br * (0.7 + 0.6 * i as f64 / 120.0))
            .filter(|f| *f >= lo && *f <= hi)
            .filter_map(|f| s.at(f).map(|v| (f, v)))
            .collect();
        if pts.len() < 40 {
            return None;
        }
        let (i, &(f, v)) = pts
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.1.total_cmp(&b.1.1))?;
        if i == 0 || i == pts.len() - 1 {
            return None;
        }
        let mut lv: Vec<f64> = pts.iter().map(|p| p.1).collect();
        lv.sort_by(f64::total_cmp);
        if lv[lv.len() / 2] - v < NULL_DEPTH_DB {
            return None;
        }
        m[j] = f;
    }
    Some(0.5 * (m[0] + m[1]))
}

/// [`hump_carrier`] on the classifier's averaged spectrum.
pub(crate) fn of_spectrum(ps: &PowerSpectrum, floor_db: f64, line: f64, br: f64) -> Option<Hump> {
    let db: Vec<f64> = ps.db.iter().map(|&d| f64::from(d)).collect();
    let guard = ps.edge_guard_hz();
    let last = ps.f0 + (db.len().saturating_sub(1)) as f64 * ps.df;
    let usable = match ps.kind {
        sa_core::SignalKind::Real => (guard, ps.sample_rate / 2.0 - guard),
        sa_core::SignalKind::Complex => (ps.f0, last),
    };
    hump_carrier(ps.f0, ps.df, &db, floor_db, usable, line, br)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DF: f64 = 5.0;
    const N: usize = 1600; // 0–8000 Hz

    /// A raised-cosine hump (Br, roll-off `a`) at `fc`, `tilt` dB per Br, over a floor at 0 dB.
    fn rc(fc: f64, br: f64, a: f64, peak: f64, tilt: f64) -> Vec<f64> {
        (0..N)
            .map(|k| {
                let f = k as f64 * DF;
                let u = (f - fc).abs() / br;
                let (p0, p1) = (0.5 * (1.0 - a), 0.5 * (1.0 + a));
                let g = if u <= p0 {
                    1.0
                } else if u >= p1 {
                    0.0
                } else {
                    0.5 * (1.0 + (std::f64::consts::PI * (u - p0) / a).cos())
                };
                let sig = 10f64.powf((peak + tilt * (f - fc) / br) / 10.0) * g;
                10.0 * (1.0 + sig).log10()
            })
            .collect()
    }

    /// A rect pulse's sinc² hump at `fc` with a tilt.
    fn sinc2(fc: f64, br: f64, peak: f64, tilt: f64) -> Vec<f64> {
        (0..N)
            .map(|k| {
                let f = k as f64 * DF;
                let x = std::f64::consts::PI * (f - fc) / br;
                let s = if x.abs() < 1e-9 {
                    1.0
                } else {
                    (x.sin() / x).powi(2)
                };
                let sig = 10f64.powf((peak + tilt * (f - fc) / br) / 10.0) * s;
                10.0 * (1.0 + sig).log10()
            })
            .collect()
    }

    /// Band-limited hump: the carrier from its edges, also with a strong tilt (8–12 dB per Br,
    /// as a 1-sample echo) and with the line Br/8 off. A tilt moves the quarter-level edges
    /// by about 0.0023·Br per dB/Br (12 dB/Br: 0.028·Br, inside the π/4 check's 0.035·Br; a
    /// QPSK would need ~40 dB/Br to look Br/8 off).
    #[test]
    fn steep_edges_give_the_carrier_through_a_tilt() {
        for (tilt, line) in [(0.0, 3000.0), (8.0, 3150.0), (-8.0, 2850.0), (12.0, 3150.0)] {
            let db = rc(3000.0, 1200.0, 0.35, 25.0, tilt);
            let h = hump_carrier(0.0, DF, &db, 0.0, (50.0, 7950.0), line, 1200.0);
            let tol = (0.005 + 0.0025 * f64::abs(tilt)) * 1200.0;
            assert!(
                h.is_some_and(
                    |h| (h.carrier - 3000.0).abs() <= tol && h.method == HumpMethod::Edges
                ),
                "tilt {tilt} line {line}: {h:?}"
            );
            // Untilted: the two levels agree.
            if tilt == 0.0 {
                assert!(h.is_some_and(|h| h.firm), "{h:?}");
            }
        }
    }

    /// Rect pulse: the sinc nulls give the carrier; a tilt does not move them.
    #[test]
    fn sinc_nulls_give_the_carrier() {
        for tilt in [0.0, 6.0, -6.0] {
            let db = sinc2(3000.0, 1200.0, 30.0, tilt);
            let h = hump_carrier(0.0, DF, &db, 0.0, (50.0, 7950.0), 3150.0, 1200.0);
            assert!(
                h.is_some_and(|h| (h.carrier - 3000.0).abs() <= 0.01 * 1200.0),
                "tilt {tilt}: {h:?}"
            );
        }
    }

    /// A sloping hump without steep edges or deep nulls (a rect pulse whose nulls the noise
    /// fills, tilted): no answer rather than a centre the tilt moved.
    #[test]
    fn shallow_tilted_hump_is_inconclusive() {
        let db = sinc2(3000.0, 1200.0, 6.0, 4.0);
        assert_eq!(
            hump_carrier(0.0, DF, &db, 0.0, (50.0, 7950.0), 3150.0, 1200.0),
            None
        );
        // No hump at all.
        let flat = vec![0.0; N];
        assert_eq!(
            hump_carrier(0.0, DF, &flat, 0.0, (50.0, 7950.0), 3000.0, 1200.0),
            None
        );
    }
}
