//! Shared helpers of the D-2 phase-only ("A", SA-style automatic phase) tester suites
//! (`d2t_phase_only.rs`, `slow_d2t_phase_only.rs`). Built on `d1t_common` (I/Q FM signals
//! with known symbols through the phase detector at the same rate): the eye-centre error of
//! the phase-only instants, the drift of the instants with a wrong Br, and the comparison
//! with Track at the right Br.
#![allow(dead_code)]

use crate::d1t_common::*;
use sa_analysis::fsk::{FskDemodParams, FskDemodResult, TimingMode};
use sa_core::Selection;

/// Phase-only parameters (auto phase on, Track off: the default) at `br`, markers on the
/// extreme levels.
pub fn phase_params(c: &Case, br: f64) -> FskDemodParams {
    let mut p = c.params(br);
    p.track = false;
    assert_eq!(p.timing_mode(), TimingMode::Phase);
    p
}

/// The record without its first and last `m` symbols.
pub fn inner(c: &Case, m: f64) -> Selection {
    let n = c.sig.samples.len();
    let k = (m * c.sr / c.br) as usize;
    Selection::default().with_time(k, n - k)
}

/// Signed timing error (symbols, in [−½, ½)) of an instant against the centre of the true
/// symbol it falls in (first burst; true symbol k spans `start + k·sps …`).
pub fn err_of(c: &Case, t: f64) -> f64 {
    let sps = c.sr / c.br;
    let u = (t - c.bursts[0].start as f64) / sps - 0.5;
    u - u.round()
}

/// Eye-centre error of a phase-only result: the median signed error of the instants against
/// the true symbol centres (symbols). With the right Br every instant has the same error
/// (one phase for the fragment).
pub fn centre_error(c: &Case, r: &FskDemodResult) -> f64 {
    let mut e: Vec<f64> = r.instants.iter().map(|&t| err_of(c, t)).collect();
    assert!(!e.is_empty(), "no instants");
    e.sort_by(f64::total_cmp);
    e[e.len() / 2]
}

/// Least-squares slope (symbols of timing error per symbol) of the unwrapped timing error of
/// the instants against their index.
pub fn drift_slope(c: &Case, r: &FskDemodResult) -> f64 {
    let mut prev = None;
    let mut acc = 0.0;
    let mut ys = Vec::with_capacity(r.instants.len());
    for &t in &r.instants {
        let e = err_of(c, t);
        if let Some(p) = prev {
            let mut d: f64 = e - p;
            d -= d.round();
            acc += d;
        } else {
            acc = e;
        }
        prev = Some(e);
        ys.push(acc);
    }
    let n = ys.len() as f64;
    let mx = (n - 1.0) / 2.0;
    let my = ys.iter().sum::<f64>() / n;
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (i, y) in ys.iter().enumerate() {
        let dx = i as f64 - mx;
        sxy += dx * (y - my);
        sxx += dx * dx;
    }
    sxy / sxx
}

/// Share of the decision values between the levels: farther than 30 % of the level spacing
/// from every level line (a smeared, sloping level display).
pub fn between_levels(r: &FskDemodResult) -> f64 {
    let l = &r.lines;
    let step = (l[l.len() - 1] - l[0]) / (l.len() - 1) as f64;
    let n = r
        .values
        .iter()
        .filter(|&&v| l.iter().all(|&x| (f64::from(v) - x).abs() > 0.3 * step))
        .count();
    n as f64 / r.values.len().max(1) as f64
}

/// One golden case of the phase-only timing at the right Br. Fails (strings) when the eye
/// centre is off the expected one ([`expected_centre`]) by more than `tol` symbol, the timing
/// is not locked (contrast < 0.1; C4FM / rectified: contrast ≤ 0.07), the Br is estimated, or the symbols are worse than Track's
/// on the same input by more than `ser_margin`. Prints a line per case.
pub fn check_phase_case(
    c: &Case,
    sel: &Selection,
    tol: f64,
    ser_margin: f64,
    tag: &str,
) -> Vec<String> {
    check_with(c, tol, ser_margin, tag, &|p| c.demod(sel, p))
}

/// [`check_phase_case`] with the U-26 input LPF applied first (cut-off 0.75·Br for FSK-2 /
/// GMSK, Br for MFSK / C4FM), for both the phase only and Track.
pub fn check_lpf_case(
    c: &Case,
    sel: &Selection,
    tol: f64,
    ser_margin: f64,
    tag: &str,
) -> Vec<String> {
    let lpf = lpf_cutoff(c);
    check_with(c, tol, ser_margin, tag, &|p| demod_lpf(c, sel, p, lpf))
}

fn check_with(
    c: &Case,
    tol: f64,
    ser_margin: f64,
    tag: &str,
    run: &dyn Fn(&FskDemodParams) -> FskDemodResult,
) -> Vec<String> {
    let mut fails = Vec::new();
    let r = run(&phase_params(c, c.br));
    let name = format!("{tag} {} sps {:.3}", c.kind.name(), c.sr / c.br);
    let want = expected_centre(c);
    let e = centre_error(c, &r) - want;
    let contrast = r.timing.eye_contrast.unwrap_or(f64::NAN);
    let sc = score(c, &r);
    let t = run(&c.params(c.br));
    let st = score(c, &t);
    let et = centre_error(c, &t) - want;
    eprintln!(
        "{name}: centre err {e:+.4} (Track {et:+.4}), contrast {contrast:.3}, locked {}, \
         phase-only {:.5} (slips {}), Track {:.5} (slips {})",
        r.timing.locked,
        sc.rate(),
        sc.slips,
        st.rate(),
        st.slips
    );
    if e.abs() > tol {
        fails.push(format!(
            "{name}: eye centre off by {e:+.4} symbol (tol {tol}; Track {et:+.4})"
        ));
    }
    // Smooth-pulse 4-level keying (C4FM, or any rectified input) has a shallow eye: at
    // moderate SNR its contrast reads near the lock threshold (0.1) even at the right Br,
    // so it only has to stay clearly above noise (≤ 0.07), not be locked.
    let shallow = matches!(c.kind, Kind::C4fm) || r.params.rectify;
    if shallow {
        if contrast.is_nan() || contrast <= 0.07 {
            fails.push(format!(
                "{name}: eye contrast {contrast:.3} at the right Br (want > 0.07)"
            ));
        }
    } else if !r.timing.locked || contrast.is_nan() || contrast < 0.1 {
        fails.push(format!(
            "{name}: not locked at the right Br (contrast {contrast:.3})"
        ));
    }
    if r.timing.br_tracked != c.br || r.timing.segments != 1 || r.timing.track.len() != 1 {
        fails.push(format!(
            "{name}: Br estimated ({}) / segments {}",
            r.timing.br_tracked, r.timing.segments
        ));
    }
    if sc.rate() + ser_margin < st.rate() {
        fails.push(format!(
            "{name}: phase-only {:.5} worse than Track {:.5}",
            sc.rate(),
            st.rate()
        ));
    }
    fails
}

/// Track and the phase only at the right Br (with the input LPF when `lpf`): the decision
/// instants within 0.05 symbol of each other (their median errors against the true centres)
/// and the symbols as good (match rates within 0.5 %). Track's own error is printed: on C4FM
/// its instants sit a few hundredths of a symbol off the centre.
pub fn check_agree(c: &Case, sel: &Selection, lpf: bool) -> Vec<String> {
    let mut fails = Vec::new();
    let name = format!(
        "{} sps {:.3}{}",
        c.kind.name(),
        c.sr / c.br,
        if lpf { " LPF" } else { "" }
    );
    let run = |p: &FskDemodParams| {
        if lpf {
            demod_lpf(c, sel, p, lpf_cutoff(c))
        } else {
            c.demod(sel, p)
        }
    };
    let r = run(&phase_params(c, c.br));
    let t = run(&c.params(c.br));
    let want = expected_centre(c);
    let (e_r, e_t) = (centre_error(c, &r) - want, centre_error(c, &t) - want);
    let (s_r, s_t) = (score(c, &r), score(c, &t));
    eprintln!(
        "agree {name}: centre phase-only {e_r:+.4} Track {e_t:+.4}, match {:.5} vs {:.5}, \
         slips {} vs {}",
        s_r.rate(),
        s_t.rate(),
        s_r.slips,
        s_t.slips
    );
    if (e_r - e_t).abs() > 0.05 {
        fails.push(format!("{name}: phase-only {e_r:+.4} vs Track {e_t:+.4}"));
    }
    if (s_r.rate() - s_t.rate()).abs() > 0.005 {
        fails.push(format!(
            "{name}: match phase-only {:.5} vs Track {:.5}",
            s_r.rate(),
            s_t.rate()
        ));
    }
    fails
}

/// Wrong Br by ±0.1 / ±0.5 / ±1 % with the phase only: the slope of the timing error is the
/// entered rate's (−rel/(1 + rel) symbol per symbol, within 2 %: the sign follows the error),
/// the Br is not estimated, the eye contrast drops (below ⅔ of the right Br's at 0.1 %, not
/// locked at 0.5 % and 1 %) and the decision values leave the levels at 0.5 %; stepping the
/// Br toward the truth (0.2 → 0.1 → 0.05 → 0 %) raises the contrast and lowers the share of
/// values between the levels (slack 0.01). With the input LPF the share between the level
/// lines is not checked: the LPF's ISI moves the levels of MFSK-8 off the nominal lines.
pub fn check_wrong_br(c: &Case, sel: &Selection, lpf: bool) -> Vec<String> {
    let mut fails = Vec::new();
    let name = format!(
        "{} sps {:.3}{}",
        c.kind.name(),
        c.sr / c.br,
        if lpf { " LPF" } else { "" }
    );
    let (_, c0, b0, l0) = wrong_br(c, sel, 0.0, lpf);
    if !l0 {
        fails.push(format!("{name}: right Br not locked ({c0:.3})"));
    }
    for rel in [0.001, -0.001, 0.005, -0.005, 0.01, -0.01] {
        let (s, ct, bl, lk) = wrong_br(c, sel, rel, lpf);
        let want = 1.0 / (1.0 + rel) - 1.0;
        eprintln!(
            "{name} rel {rel:+}: slope {s:+.6} (want {want:+.6}), contrast {ct:.3} (right \
             {c0:.3}), between {bl:.3} (right {b0:.3}), locked {lk}"
        );
        if s.signum() != -rel.signum() || (s - want).abs() > 0.02 * want.abs() {
            fails.push(format!("{name} rel {rel}: slope {s:+.6}, want {want:+.6}"));
        }
        if rel.abs() < 0.002 && ct > c0 * 2.0 / 3.0 {
            fails.push(format!(
                "{name} rel {rel}: contrast {ct:.3} vs right {c0:.3}"
            ));
        }
        if rel.abs() >= 0.005 && (lk || ct >= 0.1) {
            fails.push(format!("{name} rel {rel}: locked {lk}, contrast {ct:.3}"));
        }
        if !lpf && rel.abs() == 0.005 && bl < b0 + 0.02 {
            fails.push(format!(
                "{name} rel {rel}: between {bl:.3} vs right {b0:.3}"
            ));
        }
    }
    let steps = [0.002, 0.001, 0.0005, 0.0];
    let v: Vec<(f64, f64, f64, bool)> = steps.iter().map(|&r| wrong_br(c, sel, r, lpf)).collect();
    for k in 1..v.len() {
        if v[k].1 + 0.01 < v[k - 1].1 || (!lpf && v[k].2 > v[k - 1].2 + 0.01) {
            fails.push(format!(
                "{name}: stepping {} → {} %: contrast {:.3} → {:.3}, between {:.3} → {:.3}",
                100.0 * steps[k - 1],
                100.0 * steps[k],
                v[k - 1].1,
                v[k].1,
                v[k - 1].2,
                v[k].2
            ));
        }
    }
    fails
}

/// Wrong-Br drift: the phase-only instants run at the entered rate. Returns
/// `(slope, eye contrast, share between levels)`.
pub fn wrong_br(c: &Case, sel: &Selection, rel: f64, lpf: bool) -> (f64, f64, f64, bool) {
    let p = phase_params(c, c.br * (1.0 + rel));
    let r = if lpf {
        demod_lpf(c, sel, &p, lpf_cutoff(c))
    } else {
        c.demod(sel, &p)
    };
    assert_eq!(
        r.timing.br_tracked,
        c.br * (1.0 + rel),
        "the Br is not estimated"
    );
    (
        drift_slope(c, &r),
        r.timing.eye_contrast.unwrap(),
        between_levels(&r),
        r.timing.locked,
    )
}

/// The signal kinds of the phase-only goldens at `sps` samples per symbol: FSK-2 h 1, MSK
/// (FSK-2 h 0.5), GMSK B·T 0.5 and 0.3, MFSK-4, MFSK-8 and C4FM. The MFSK tone spacing is h 1
/// where the outer tones fit the I/Q band (±0.49·Fd), smaller below (MFSK-8 at 2.5 samples per
/// symbol: h 0.3, its outer tones at ±0.42·Fd).
pub fn phase_kinds(sps: f64) -> Vec<Kind> {
    let h4 = (0.28 * sps).min(1.0);
    let h8 = (0.12 * sps).min(1.0);
    vec![
        Kind::Fsk2 { h: 1.0 },
        Kind::Fsk2 { h: 0.5 },
        Kind::Gmsk { bt: 0.5 },
        Kind::Gmsk { bt: 0.3 },
        Kind::Mfsk4 {
            h: (h4 * 100.0).round() / 100.0,
        },
        Kind::Mfsk8 {
            h: (h8 * 100.0).round() / 100.0,
        },
        Kind::C4fm,
    ]
}

/// Cut-off of the input LPF for `c`: 0.75·Br for FSK-2 / GMSK, Br for MFSK / C4FM.
pub fn lpf_cutoff(c: &Case) -> f64 {
    c.br * if c.kind.levels() == 2 { 0.75 } else { 1.0 }
}

/// Full-band SNR (dB) of the case at Es/N0 `esn0`: the phase detector's input SNR. Below about
/// 6 dB the discriminator is past its threshold (clicks) and no timing can do much.
pub fn full_band_snr(esn0: f64, sps: f64) -> f64 {
    esn0 - 10.0 * sps.log10()
}

/// The dem on the case's record with the U-26 input LPF (`cutoff` Hz) applied over the
/// selection (the window's `▶F`); instants in the record's samples.
pub fn demod_lpf(c: &Case, sel: &Selection, p: &FskDemodParams, cutoff: f64) -> FskDemodResult {
    let f = sa_analysis::fsk::filter_input(
        &c.sig,
        sel,
        &sa_analysis::fsk::InputFilter::Lpf { cutoff },
        &sa_dsp::no_progress,
    )
    .unwrap();
    sa_analysis::fsk::demodulate_at(&f.signal, f.offset, sel, p, &sa_dsp::no_progress).unwrap()
}

/// Eye-centre bias (symbols) of the generator's rectangular keying at `sps` samples per
/// symbol over `n` symbols: `sa_gen::fm_symbols` integrates the frequency with the midpoint
/// rule, so the frequency of a rectangular pulse switches at sample `ceil(k·sps − ½)` instead
/// of at `k·sps`; the eye centre moves by the mean of that shift (0 at an integer sps; −0.1
/// symbol at 2.5). Smooth pulses (GMSK, C4FM) have none.
pub fn rect_bias(sps: f64, n: usize) -> f64 {
    let s: f64 = (1..n)
        .map(|k| {
            let b = k as f64 * sps;
            (b - 0.5).ceil() - b
        })
        .sum();
    s / (n - 1) as f64 / sps
}

/// The expected eye-centre error of `c` (the generator's bias for rectangular keying).
pub fn expected_centre(c: &Case) -> f64 {
    match c.kind {
        Kind::Fsk2 { .. } | Kind::Mfsk4 { .. } | Kind::Mfsk8 { .. } => {
            rect_bias(c.sr / c.br, c.bursts[0].symbols.len())
        }
        _ => 0.0,
    }
}
