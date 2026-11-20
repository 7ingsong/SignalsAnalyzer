//! Decimated min/max waveform overview.

use sa_core::Samples;

/// Min/max envelope of one component.
#[derive(Debug, Clone, PartialEq)]
pub struct Trace {
    /// Legend name (`"Signal"`, `"I"`, `"Q"`).
    pub name: &'static str,
    /// Minimum per bucket.
    pub mins: Vec<f64>,
    /// Maximum per bucket.
    pub maxs: Vec<f64>,
}

/// Waveform overview: bucket centre times and one trace per component.
#[derive(Debug, Clone, PartialEq)]
pub struct Overview {
    /// Bucket centre times in seconds.
    pub xs: Vec<f64>,
    /// One trace for real signals, two (I, Q) for complex.
    pub traces: Vec<Trace>,
}

/// Default number of buckets.
pub const DEFAULT_BUCKETS: usize = 2000;

fn envelope(len: usize, buckets: usize, get: impl Fn(usize) -> f32) -> (Vec<f64>, Vec<f64>) {
    let mut mins = Vec::with_capacity(buckets);
    let mut maxs = Vec::with_capacity(buckets);
    for b in 0..buckets {
        let (s, e) = (
            b * len / buckets,
            ((b + 1) * len / buckets).max(b * len / buckets + 1),
        );
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for i in s..e.min(len) {
            let v = get(i);
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        if lo > hi {
            (lo, hi) = (0.0, 0.0);
        }
        mins.push(f64::from(lo));
        maxs.push(f64::from(hi));
    }
    (mins, maxs)
}

/// Compute an overview with at most `buckets` buckets (fewer for short signals).
pub fn compute(samples: &Samples, sample_rate: f64, buckets: usize) -> Overview {
    let len = samples.len();
    let buckets = buckets.min(len).max(1);
    let sr = if sample_rate > 0.0 { sample_rate } else { 1.0 };
    let xs = (0..buckets)
        .map(|b| ((b as f64 + 0.5) * len as f64 / buckets as f64) / sr)
        .collect();
    let traces = match samples {
        Samples::Real(s) => {
            let (mins, maxs) = envelope(len, buckets, |i| s[i]);
            vec![Trace {
                name: "Signal",
                mins,
                maxs,
            }]
        }
        Samples::Complex(s) => {
            let (imin, imax) = envelope(len, buckets, |i| s[i].re);
            let (qmin, qmax) = envelope(len, buckets, |i| s[i].im);
            vec![
                Trace {
                    name: "I",
                    mins: imin,
                    maxs: imax,
                },
                Trace {
                    name: "Q",
                    mins: qmin,
                    maxs: qmax,
                },
            ]
        }
    };
    Overview { xs, traces }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sa_core::Complex32;

    #[test]
    fn real_envelope() {
        let s: Samples = vec![0.0f32, 1.0, -1.0, 0.5, 0.25, -0.25, f32::NAN, 0.0].into();
        let o = compute(&s, 8.0, 4);
        assert_eq!(o.xs, vec![0.125, 0.375, 0.625, 0.875]);
        assert_eq!(o.traces[0].mins, vec![0.0, -1.0, -0.25, 0.0]);
        assert_eq!(o.traces[0].maxs, vec![1.0, 0.5, 0.25, 0.0]);
    }

    #[test]
    fn short_and_empty() {
        let s: Samples = vec![0.5f32; 3].into();
        assert_eq!(compute(&s, 1.0, 2000).xs.len(), 3);
        let e: Samples = Vec::<f32>::new().into();
        let o = compute(&e, 1.0, 2000);
        assert_eq!(o.xs.len(), 1);
        assert_eq!(o.traces[0].mins, vec![0.0]);
    }

    #[test]
    fn complex_has_i_and_q() {
        let s: Samples = vec![Complex32::new(1.0, -1.0), Complex32::new(-0.5, 0.5)].into();
        let o = compute(&s, 1.0, 1);
        assert_eq!(o.traces.len(), 2);
        assert_eq!((o.traces[0].mins[0], o.traces[0].maxs[0]), (-0.5, 1.0));
        assert_eq!((o.traces[1].mins[0], o.traces[1].maxs[0]), (-1.0, 0.5));
    }
}
