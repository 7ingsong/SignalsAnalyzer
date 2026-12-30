//! Review of fix5 (dual-fit K snap): with H band edges inside the channel span (1–3 edge
//! channels cut on each side) the snap must not prove a wrong K where a competitor fraction is
//! close, and the offset uncertainty U (k = 2) must cover the error:
//! * TANDEM at Fd 7875 Hz recorded at 8000 Hz: K 59/256 (LU/LS 256/315) next to 13/16;
//! * MIL-39 at 8000 Hz: K 17/64 next to 21/79;
//! * K 33/128 at SR = 200·Br: an integer LS 200 and an integer-looking LU 159.006.
//!
//! 10 and 20 dB, 8 seeds each. Every error ≤ 2U and at least 85 % ≤ U.

use sa_analysis::ofdm::{self, OfdmAdpParams};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmModulation, OfdmParams, add_awgn};

fn wrap(x: f64, p: f64) -> f64 {
    let r = x.rem_euclid(p);
    if r > p / 2.0 { r - p } else { r }
}

/// A named preset.
type Preset = (&'static str, fn() -> OfdmParams);

fn tandem_7875() -> OfdmParams {
    let mut p = OfdmParams::test2();
    p.fd = 7875.0;
    p.lu = 256;
    p.lg = 59;
    p.channels = 40;
    p.first_bin = 20;
    p.modulation = OfdmModulation::Qpsk;
    p.sample_rate = 8000.0;
    p
}

fn k33_at_200br() -> OfdmParams {
    let mut p = OfdmParams::mil39(8000.0);
    p.fd = 7000.0;
    p.lu = 128;
    p.lg = 33;
    p.sample_rate = 200.0 * p.br();
    p
}

#[test]
fn no_wrong_k_proven_and_u_covers_with_cut_edge_channels() {
    let presets: [Preset; 3] = [
        ("TANDEM 7875@8000", tandem_7875),
        ("MIL-39 @8000", || OfdmParams::mil39(8000.0)),
        ("K 33/128 @200·Br", k33_at_200br),
    ];
    let mut fails = Vec::new();
    let (mut runs, mut covered) = (0usize, 0usize);
    for (name, mk) in presets {
        for snr in [10.0, 20.0] {
            for seed in 0..8u64 {
                let mut p = mk().with_duration(20.0);
                p.seed = 300 + seed;
                p.offset_hz = (0.31 - 0.083 * seed as f64) * p.shift();
                let sr = p.sample_rate;
                let x = add_awgn(&sa_gen::ofdm(&p), snr, 400 + seed);
                let s = Signal::new(x, sr, name);
                // H band edges inside the channel span: 1–3 channels cut on each side.
                let (m_lo, m_hi) = (1 + seed % 3, 1 + (seed / 3) % 3);
                let f = |c: f64| c * p.shift() + p.offset_hz;
                let first = p.first_bin as f64;
                let last = first + p.channels as f64 - 1.0;
                let lo = f(first + m_lo as f64 - 0.5);
                let hi = f(last - m_hi as f64 + 0.5);
                let sel = Selection::default().with_freq(lo, hi);
                let pr = ofdm::prepare(&s, &sel, &no_progress).unwrap();
                let r = sr / p.fd;
                let (lu_t, ls_t) = (p.lu as f64 * r, p.ls() as f64 * r);
                let mut q =
                    OfdmAdpParams::new(lu_t.round() as usize, (ls_t - lu_t).round() as usize);
                q.ls = Some(ls_t.round());
                q.band = pr.band;
                let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &q, &no_progress).unwrap();
                let tag = format!("{name} {snr} dB s{seed} cut {m_lo}/{m_hi}");
                let want = ofdm::reduce(p.lg as u64, p.lu as u64);
                if a.k_frac_proven && a.k_frac != Some(want) {
                    fails.push(format!("{tag}: wrong K proven {:?}", a.k_frac));
                }
                let e = wrap(a.offset_hz - p.offset_hz, p.shift()).abs();
                let u = a.offset_unc_hz;
                runs += 1;
                if e <= u {
                    covered += 1;
                }
                if e.is_nan() || e > 2.0 * u || u.is_nan() {
                    fails.push(format!(
                        "{tag}: offset err {e:.4} > 2·U ({u:.4}, {}, K {:?} proven {})",
                        a.offset_method, a.k_frac, a.k_frac_proven
                    ));
                }
                eprintln!(
                    "{tag}: K {:?} ({}) err {e:.4} U {u:.4} {}",
                    a.k_frac, a.k_frac_proven, a.offset_method
                );
            }
        }
    }
    let cover = covered as f64 / runs as f64;
    assert!(fails.is_empty(), "{}", fails.join("\n"));
    assert!(cover >= 0.85, "U covered {covered}/{runs}");
}
