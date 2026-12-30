//! Tester D-2 (SA's `A`: the automatic phase takes the Br in the box as correct and finds only
//! the best sampling instant; `Track` is the former Br tracking), D-1, D-3.
//!
//! Ground truth: I/Q FM signals with known symbols (`d1t_common`) through the phase detector
//! at the same rate; the true symbol k spans `k·sps … (k + 1)·sps`. The rectangular keying of
//! the generator switches on the sample grid (midpoint rule), which moves its eye centre by a
//! known amount at a non-integer sps ([`d2t_common::rect_bias`], −0.1 symbol at 2.5); the
//! expected centre includes it.
//!
//! * Golden (reduced here; the full matrix — more sps, Es/N0, seeds — is in
//!   `slow_d2t_phase_only.rs`): FSK-2 h 1, MSK, GMSK B·T 0.5 / 0.3, MFSK-4, MFSK-8, C4FM at
//!   2, 2.5, 4 and 20 samples per symbol, clean: eye centre within 0.01 symbol (the module's
//!   accuracy target), locked, the Br not estimated, symbols no worse than Track's; at 8
//!   samples per symbol, Es/N0 14 dB, with the input LPF (`▶F`): within 0.05 symbol.
//! * MFSK-8 at 2…3 samples per symbol (reviewer's suspicion of a weak eye contrast there):
//!   locked, centred, as good as Track.
//! * Wrong Br by ±0.1 / ±0.5 / ±1 %: the instants drift at the entered rate (slope of the
//!   timing error −rel/(1 + rel) symbol per symbol: its sign follows the error), the eye
//!   contrast drops (not locked from 0.5 %), the decision values leave the levels; stepping the
//!   Br toward the truth raises the contrast and straightens the levels.
//! * Track and the phase only agree at the right Br (phase, symbols).
//! * Edges: selections of a few symbols, at the record start / end, the selection start
//!   anywhere (absolute instants unchanged), DC / silence / noise only (not locked), NaN
//!   samples, Br at 0.6·Fd, cancellation inside the phase search.
//! * Unfiltered noisy discriminator output (no input LPF): the eye centre and the symbols
//!   against Track on the same input.

mod d1t_common;
mod d2t_common;

use d1t_common::*;
use d2t_common::*;
use sa_analysis::OpError;
use sa_analysis::fsk::{self, FskDemodParams, TimingMode};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;

const SR: f64 = 9600.0;

fn report(fails: Vec<String>) {
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

#[test]
fn golden_phase_only_clean_reduced() {
    let mut fails = Vec::new();
    for (i, &sps) in [2.0, 2.5, 4.0, 20.0].iter().enumerate() {
        for kind in phase_kinds(sps) {
            let c = make(kind, SR, sps, 1200, 31 + i as u64, None);
            fails.extend(check_phase_case(&c, &inner(&c, 10.0), 0.01, 0.0, "clean"));
        }
    }
    report(fails);
}

#[test]
fn golden_phase_only_noisy_lpf_reduced() {
    let mut fails = Vec::new();
    let sps = 8.0;
    for kind in phase_kinds(sps) {
        let c = make(kind, SR, sps, 1500, 41, Some(14.0));
        fails.extend(check_lpf_case(
            &c,
            &inner(&c, 10.0),
            0.05,
            0.003,
            "Es/N0 14 LPF",
        ));
    }
    report(fails);
}

#[test]
fn low_sps_mfsk8_is_locked_and_centred() {
    let mut fails = Vec::new();
    for (i, &sps) in [2.0, 2.2, 2.5, 2.8, 3.0].iter().enumerate() {
        let h = (0.12 * sps * 100.0f64).round() / 100.0;
        for esn0 in [None, Some(24.0)] {
            let c = make(Kind::Mfsk8 { h }, SR, sps, 1500, 51 + i as u64, esn0);
            let tol = if esn0.is_none() { 0.01 } else { 0.03 };
            fails.extend(check_phase_case(
                &c,
                &inner(&c, 10.0),
                tol,
                0.003,
                &format!("{esn0:?}"),
            ));
        }
    }
    report(fails);
}

#[test]
fn wrong_br_drifts_with_the_error_and_the_contrast_drops() {
    let mut fails = Vec::new();
    let cases = [
        (Kind::Fsk2 { h: 1.0 }, 8.0),
        (Kind::Gmsk { bt: 0.5 }, 8.0),
        (Kind::C4fm, 8.0),
        (Kind::Mfsk8 { h: 0.3 }, 2.5),
        (Kind::Fsk2 { h: 0.5 }, 2.5),
    ];
    for (j, &(kind, sps)) in cases.iter().enumerate() {
        // 600 symbols: 0.6 / 3 / 6 symbols of drift at 0.1 / 0.5 / 1 %.
        let c = make(kind, SR, sps, 600, 61 + j as u64, Some(30.0));
        fails.extend(check_wrong_br(&c, &inner(&c, 5.0), sps >= 4.0));
    }
    report(fails);
}

#[test]
fn track_and_phase_only_agree_at_the_right_br() {
    let mut fails = Vec::new();
    for (i, &sps) in [2.6, 6.3].iter().enumerate() {
        for kind in phase_kinds(sps) {
            let c = make(kind, SR, sps, 1500, 71 + i as u64, Some(30.0));
            fails.extend(check_agree(&c, &inner(&c, 10.0), sps >= 4.0));
        }
    }
    report(fails);
}

/// Fragments of 1…6 symbols (and a little more than the search's margin): no panic; a
/// result has its instants inside the selection and reports the entered Br; an error is
/// a message, not a panic.
#[test]
fn very_short_fragments() {
    for sps in [2.0, 2.5, 8.0, 40.0] {
        let c = make(Kind::Fsk2 { h: 1.0 }, SR, sps, 200, 81, None);
        for n_sym in [0.0, 0.5, 1.0, 2.0, 2.6, 3.0, 4.0, 6.0] {
            let a = (50.0 * sps) as usize;
            let b = a + (n_sym * sps) as usize;
            let sel = Selection::default().with_time(a, b);
            match fsk::demodulate(&c.sig, &sel, &phase_params(&c, c.br), &no_progress) {
                Ok(r) if a == b => {
                    // An empty selection is no selection: the whole record.
                    assert_eq!(r.range, (0, c.sig.samples.len()));
                }
                Ok(r) => {
                    assert!(
                        r.instants.iter().all(|&t| t >= a as f64 && t <= b as f64),
                        "sps {sps}, {n_sym} symbols: an instant outside {a}..{b}: {:?}",
                        r.instants
                    );
                    assert_eq!(r.timing.br_tracked, c.br);
                    assert!(r.timing.phase.is_finite() && (0.0..1.0).contains(&r.timing.phase));
                    let ec = r.timing.eye_contrast.expect("contrast");
                    assert!((0.0..=1.0).contains(&ec), "{ec}");
                }
                Err(e) => eprintln!("sps {sps}, {n_sym} symbols: {e}"),
            }
        }
    }
}

/// Selections touching the record start and end: the eye is centred as in the middle.
#[test]
fn selections_at_the_record_start_and_end() {
    let mut fails = Vec::new();
    for sps in [2.5, 8.0] {
        for kind in [Kind::Gmsk { bt: 0.5 }, Kind::Mfsk4 { h: 0.7 }] {
            let c = make(kind, SR, sps, 1200, 91, None);
            let n = c.sig.samples.len();
            let want = expected_centre(&c);
            for (a, b) in [(0, n / 2), (n / 2, n), (0, n)] {
                let sel = Selection::default().with_time(a, b);
                let r = c.demod(&sel, &phase_params(&c, c.br));
                let e = centre_error(&c, &r) - want;
                if e.abs() > 0.01 || !r.timing.locked {
                    fails.push(format!(
                        "{} sps {sps} {a}..{b}: centre {e:+.4}, locked {}",
                        kind.name(),
                        r.timing.locked
                    ));
                }
                if r.instants
                    .iter()
                    .any(|&t| t < a as f64 || t > (b - 1) as f64)
                {
                    fails.push(format!(
                        "{} sps {sps} {a}..{b}: instant outside",
                        kind.name()
                    ));
                }
            }
        }
    }
    report(fails);
}

/// One phase for the record: wherever the selection starts (any sample, any fraction of a
/// symbol), the instants fall on the same absolute positions (within 0.01 symbol).
#[test]
fn instants_do_not_depend_on_the_selection_start() {
    let mut fails = Vec::new();
    for sps in [2.3, 7.7] {
        let c = make(Kind::Gmsk { bt: 0.5 }, SR, sps, 1500, 93, Some(30.0));
        let n = c.sig.samples.len();
        let r0 = c.demod(&inner(&c, 10.0), &phase_params(&c, c.br));
        let ref_e = centre_error(&c, &r0);
        for k in 0..7 {
            let a = (11.0 * sps) as usize + 3 * k;
            let sel = Selection::default().with_time(a, n - 5 * k - 30);
            let r = c.demod(&sel, &phase_params(&c, c.br));
            let e = centre_error(&c, &r);
            if (e - ref_e).abs() > 0.01 {
                fails.push(format!(
                    "sps {sps} start {a}: centre {e:+.4} vs {ref_e:+.4}"
                ));
            }
        }
    }
    report(fails);
}

/// DC-only, silent and noise-only records (white noise, and the phase detector's output of
/// complex white noise over ±0.49·Fd — an empty channel): no panic; the phase-only timing is
/// not locked (nothing to sync on: the window says "check Br (or few transitions in the
/// fragment)"), at 40…960 samples per symbol and 2 / 4 / 8 levels.
#[test]
fn dc_silence_and_noise_are_not_locked() {
    let n = 96_000;
    let sr = 48_000.0;
    let real = |s: sa_core::Samples| match s {
        sa_core::Samples::Real(v) => v.to_vec(),
        _ => unreachable!(),
    };
    let white = real(sa_gen::white_noise(n, 300.0, false, 5));
    let empty_channel = {
        let z = sa_gen::white_noise(n, 0.5, true, 6);
        let b = 0.49 * sr;
        sa_dsp::discriminator::phase_detector(&z, sr, Some((-b, b)), None, true, &no_progress)
            .unwrap()
    };
    let mut fails = Vec::new();
    for (name, x) in [
        ("DC", vec![120.0f32; n]),
        ("silence", vec![0.0f32; n]),
        ("white noise", white),
        ("phase detector on noise", empty_channel),
    ] {
        let mut v = x.clone();
        v.sort_by(f32::total_cmp);
        let (lo, hi) = (f64::from(v[n / 50]), f64::from(v[n * 49 / 50]));
        let (lo, hi) = if hi > lo { (lo, hi) } else { (-400.0, 400.0) };
        let s = Signal::new(x.into(), sr, name);
        for (levels, br) in [(2u32, 1200.0), (4, 600.0), (8, 50.0), (2, 300.0)] {
            let p = FskDemodParams::new(br, levels, lo, hi);
            assert_eq!(p.timing_mode(), TimingMode::Phase);
            match fsk::demodulate(&s, &Selection::default(), &p, &no_progress) {
                Ok(r) => {
                    let ec = r.timing.eye_contrast.unwrap();
                    eprintln!(
                        "{name} levels {levels} Br {br}: locked {} contrast {ec:.3}",
                        r.timing.locked
                    );
                    if r.timing.locked || ec >= 0.1 {
                        fails.push(format!(
                            "{name} levels {levels} Br {br} ({} samples per symbol): locked \
                             {}, contrast {ec:.3}",
                            sr / br,
                            r.timing.locked
                        ));
                    }
                }
                Err(e) => eprintln!("{name} levels {levels}: {e}"),
            }
        }
    }
    report(fails);
}

/// NaN samples (a corrupt stretch) inside the fragment: no panic, finite phase.
#[test]
fn nan_samples_do_not_panic() {
    let c = make(Kind::Fsk2 { h: 1.0 }, SR, 8.0, 800, 95, None);
    let mut x = c.sig.samples.as_real().unwrap().to_vec();
    for v in x.iter_mut().skip(1000).take(64) {
        *v = f32::NAN;
    }
    x[3000] = f32::INFINITY;
    let s = Signal::new(x.into(), SR, "nan");
    let r = fsk::demodulate(
        &s,
        &Selection::default(),
        &phase_params(&c, c.br),
        &no_progress,
    )
    .unwrap();
    assert!(r.timing.phase.is_finite());
    let e = centre_error(&c, &r);
    assert!(e.abs() < 0.05, "centre {e}");
}

/// D-1: the phase only at Br = 0.6·Fd exactly (1.67 samples per symbol) demodulates; a hair
/// above is refused with "resample up first".
#[test]
fn br_at_the_limit_with_the_phase_only() {
    let sps = 1.0 / 0.6;
    let c = make(Kind::Gmsk { bt: 0.5 }, SR, sps, 2000, 97, None);
    let sel = inner(&c, 10.0);
    let r = c.demod(&sel, &phase_params(&c, 0.6 * SR));
    assert_eq!(r.timing.br_tracked, 0.6 * SR);
    assert!(r.timing.eye_contrast.is_some());
    let e = centre_error(&c, &r);
    eprintln!(
        "Br 0.6·Fd: centre {e:+.4}, contrast {:.3}, match {:.4}",
        r.timing.eye_contrast.unwrap(),
        score(&c, &r).rate()
    );
    let err = fsk::demodulate(
        &c.sig,
        &sel,
        &phase_params(&c, 0.6 * SR * (1.0 + 1e-9)),
        &no_progress,
    )
    .unwrap_err();
    assert!(err.to_string().contains("resample up first"), "{err}");
}

/// Cancellation inside the phase search (the demodulator's timing stage 0.1…0.5): the job
/// ends with `Cancelled`, at low and high samples per symbol.
#[test]
fn cancel_inside_the_phase_search() {
    for sps in [2.2, 20.0] {
        let c = make(Kind::Fsk2 { h: 1.0 }, SR, sps, 1500, 99, None);
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let stop = |f: f32| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if f > 0.2 {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        };
        let r = fsk::demodulate(&c.sig, &inner(&c, 5.0), &phase_params(&c, c.br), &stop);
        assert!(matches!(r, Err(OpError::Cancelled)), "sps {sps}: {r:?}");
        assert!(calls.load(std::sync::atomic::Ordering::Relaxed) >= 2);
    }
}

/// On the discriminator output without the input LPF (as the phase detector writes it; the
/// window opens on it), with moderate noise, the phase-only instant must still be on the
/// eye's centre (0.05 symbol), locked, and decide as well as Track on the same input. Track is
/// within 0.03 symbol of the centre in every case. Cases: FSK-2 h 0.5 (MSK keying) at 12
/// samples per symbol, Es/N0 26 dB (full-band SNR 15 dB) and at 20, Es/N0 30 dB (17 dB);
/// GMSK B·T 0.5 at 20, Es/N0 30 dB; FSK-2 h 1 at 40, Es/N0 23 dB (7 dB).
#[test]
fn unfiltered_noisy_discriminator_output_keeps_the_eye_centre() {
    let mut fails = Vec::new();
    for (kind, sps, esn0) in [
        (Kind::Fsk2 { h: 0.5 }, 12.0, 26.0),
        (Kind::Fsk2 { h: 0.5 }, 20.0, 30.0),
        (Kind::Gmsk { bt: 0.5 }, 20.0, 30.0),
        (Kind::Fsk2 { h: 1.0 }, 40.0, 23.0),
    ] {
        let c = make(kind, SR, sps, 2000, 7, Some(esn0));
        fails.extend(check_phase_case(
            &c,
            &inner(&c, 10.0),
            0.05,
            0.003,
            &format!("raw Es/N0 {esn0}"),
        ));
    }
    report(fails);
}
