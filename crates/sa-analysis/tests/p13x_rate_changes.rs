//! P-13 tester (P-11, P-12): the tracked `BR` on records whose symbol rate really changes,
//! at other rates and constellations, per NonStop pass and on a `Run segment`, and the
//! time mapping / ISD corrector that keep the whole run's mean (`final_br`).
//!
//! The reduced (debug) cases of `slow_p13x_rate_changes.rs` (step at 20 s, the full
//! speed / equalizer / sign / SNR matrix, a 60 s drift). Shared code in `p13x_common`.
//!
//! The lag P-13 documents: during the acquisition (16 design integral time constants after
//! the restart: Slow 12 000, Medium 3 000, Fast 1 200, Hard 600 symbols) the shown BR is the
//! loop's integrator; then the running mean of the strobe period with a time constant
//! `clamp(0.5·n, τ₀, cap)` (cap Slow 65 536, Medium 32 768, Fast 16 384, Hard 8 192
//! symbols). A rate step `n₀` symbols after the acquisition reaches 90 % at `n ≈ 3.16·n₀`
//! while the window still grows, then within `ln 10 · cap` once it is at its cap
//! ([`p13x_common::model_track`]); a drift of `d` (relative per second) is shown late by at
//! most `d · cap` Bd (`d·Br` Bd/s times `cap/Br` s), whatever the Br.

mod p13x_common;

use p13x_common::m4t::{Modu, measure_ber};
use p13x_common::*;
use sa_analysis::phaseplane::{PllSpeed, TRACK_EVERY};
use sa_core::Selection;

const BR: f64 = 2400.0;

/// A +0.02 % rate step 8 s into a 28 s 8-PSK record (2400 → 2400.48 Bd, Es/N0 20 dB) at
/// every speed without the equalizer, and Slow / Medium with it: the shown BR reaches 90 %
/// of the step within the documented lag ([`LAG_FACTOR`] × the model), ends at the model's
/// value, and the demodulation goes on through the step (no slip, BER ≤ 1e-3).
#[test]
fn rate_step_mid_record() {
    let rel = 2e-4;
    let step_t = 8.0;
    let spec = Spec {
        rate: RateLaw::Step { at: step_t, rel },
        ..Spec::new(Modu::PSK8, BR, 20.0, 28.0, 11)
    };
    let rec = spec.build();
    let mut fails = Vec::new();
    let runs = PllSpeed::ALL
        .into_iter()
        .map(|p| (p, false))
        .chain([(PllSpeed::Slow, true), (PllSpeed::Medium, true)]);
    for (pll, eq) in runs {
        let mut p = spec.params(pll, BR);
        p.eq.enabled = eq;
        let r = demod(&rec.signal, &p);
        let tag = format!("+0.02 % {} eq {eq}", pll.name());
        fails.extend(check_step(&tag, &rec, &r, pll, (step_t, rel), 1e-3, 0));
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Slow without the equalizer narrows its clock loop's integral gain after the
/// acquisition (P-13: integral time constant growing as 0.5·n up to 65 536 symbols). A
/// +0.05 % rate step 20 s into a 60 s 8-PSK record (Es/N0 20 dB, 2400 → 2401.2 Bd) must
/// still be followed: no strobe lost, MER within 0.5 dB of Slow with the equalizer (whose
/// loop keeps the design gain, as 0.14.0), the shown BR at the model's value. Medium for
/// comparison.
///
/// BUG (found by this test): Slow without the equalizer loses strobes after the step (the
/// narrowed integrator cannot take the new rate; the proportional path alone cannot hold a
/// 5e-4 period offset): `sa demod psk --pll slow` on this record type, 0.14.0 vs this
/// branch, MER 19.5 → 9.7 dB, 29 symbols lost, shown BR 2400.49 for 2401.2 Bd.
#[test]
fn slow_without_eq_follows_a_later_rate_step() {
    let rel = 5e-4;
    let step_t = 20.0;
    let spec = Spec {
        rate: RateLaw::Step { at: step_t, rel },
        ..Spec::new(Modu::PSK8, BR, 20.0, 60.0, 13)
    };
    let rec = spec.build();
    let mut fails = Vec::new();
    let mut mer = Vec::new();
    for (pll, eq) in [
        (PllSpeed::Slow, true),
        (PllSpeed::Slow, false),
        (PllSpeed::Medium, false),
    ] {
        let mut p = spec.params(pll, BR);
        p.eq.enabled = eq;
        let r = demod(&rec.signal, &p);
        let tag = format!("+0.05 % at 20 s {} eq {eq}", pll.name());
        fails.extend(check_step(&tag, &rec, &r, pll, (step_t, rel), 1e-3, 0));
        mer.push(r.stats.mer_db);
    }
    if mer[1] < mer[0] - 0.5 {
        fails.push(format!(
            "Slow without the equalizer: MER {:.2} dB, with it {:.2} dB",
            mer[1], mer[0]
        ));
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// A slow rate drift of 1e-5 per second (Doppler-like; 0.024 Bd/s at 2400 Bd), 30 s of
/// QPSK at Es/N0 20 dB: from the acquisition + 2 s on the shown BR is within 0.05 Bd of the
/// model and within `1e-5 · cap + 0.05` Bd of the true rate (Slow 0.71, Medium 0.38, Fast
/// 0.21, Hard 0.13 Bd), and lags it (never ahead by more than 0.05 Bd).
#[test]
fn slow_drift_is_followed() {
    let d = 1e-5;
    let spec = Spec {
        rate: RateLaw::Drift { per_s: d },
        ..Spec::new(Modu::QPSK, BR, 20.0, 30.0, 12)
    };
    let rec = spec.build();
    let mut fails = Vec::new();
    for pll in PllSpeed::ALL {
        let r = demod(&rec.signal, &spec.params(pll, BR));
        let n = r.symbols.len();
        let model = model_track(pll, BR, |k| rec.rate_at(k), n);
        let from = acq(pll) as usize + (2.0 * BR) as usize;
        let to_model = dev_in(&r, from, n, |k| model[k.min(n - 1)]);
        let to_truth = dev_in(&r, from, n, |k| rec.rate_at(k));
        let ahead = running(&r)
            .iter()
            .filter(|t| t.symbol >= from)
            .map(|t| t.br - rec.rate_at(t.symbol))
            .fold(f64::NEG_INFINITY, f64::max);
        let bound = d * pll.clock_track_tau() + 0.05;
        let ber = measure_ber(&r, &rec.idx, 2000, 1000);
        println!(
            "{}: |shown - model| {to_model:.4}, |shown - truth| {to_truth:.4} (bound {bound:.3}), \
             ahead {ahead:.4}, BER {:.2e}, slips {}",
            pll.name(),
            ber.ber(),
            ber.slips
        );
        if to_model > 0.05 || to_truth > bound || ahead > 0.05 || ber.slips > 0 {
            fails.push(format!(
                "{}: model {to_model:.4}, truth {to_truth:.4} > {bound:.3}, ahead {ahead:.4}, \
                 slips {}",
                pll.name(),
                ber.slips
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// One constant-rate case: the true Br 0.05 % under the entered one.
struct RateCase {
    tag: &'static str,
    spec: Spec,
    plls: &'static [PllSpeed],
}

/// Checks a constant-rate demodulation: the final shown BR within `1e-5·Br + 1e-3` Bd of
/// the truth (0.024 Bd at 2400 Bd, the requirement's 0.02 Bd), the shown BR within
/// `5e-5·Br + 1e-3` of it from 2 acquisitions on, the clock locked.
fn check_const(
    tag: &str,
    rec: &Rec,
    r: &sa_analysis::phaseplane::DemodResult,
    pll: PllSpeed,
) -> Vec<String> {
    let truth = rec.rate_at(rec.times.len() / 2);
    let f = r.tracked_final().br;
    let n = r.symbols.len();
    // From the point where the window is 4096 symbols long (8192 after the acquisition), or
    // half way from the acquisition to the end of a shorter record.
    let a = acq(pll) as usize;
    let from = (a + 8192).min((a + n) / 2);
    let dev = dev_in(r, from, n, |_| truth);
    let (lf, ld) = (1e-5 * truth + 1e-3, 5e-5 * truth + 1e-3);
    println!(
        "{tag} {}: final {f:.5} (truth {truth:.5}, |d| {:.5} ≤ {lf:.4}), dev from {from} {dev:.5} \
         ≤ {ld:.4}, MER {:.2}, clock {}, {} symbols",
        pll.name(),
        (f - truth).abs(),
        r.stats.mer_db,
        r.stats.clock_locked,
        n
    );
    let mut fails = Vec::new();
    // n-Ary 1 (carrier PLL off): the clock lamp reads NOT locked (−0.3 dB) also in 0.14.0;
    // the clock itself is checked through the tracked BR.
    let lamp = r.stats.clock_locked || r.params.n_ary == 1;
    if (f - truth).abs() > lf || dev > ld || !lamp || a >= n {
        fails.push(format!(
            "{tag} {}: final {f:.5} vs {truth:.5}, dev {dev:.5}, clock {}, {n} symbols",
            pll.name(),
            r.stats.clock_locked
        ));
    }
    fails
}

/// 50 Bd (I/Q at 400 Hz, 140 s), 300 Bd (real at 8 kHz, 60 s) and 9600 Bd (I/Q at 48 kHz,
/// 12 s) QPSK, true Br 0.05 % under the entered: tracked to the truth after the
/// acquisition at the speeds whose acquisition the record outlasts (50 Bd: Medium's
/// 3000-symbol acquisition is 60 s; Slow's 12 000 symbols would be 4 min).
#[test]
fn other_rates_are_tracked() {
    let cases = [
        RateCase {
            tag: "50 Bd",
            spec: Spec {
                sr: 400.0,
                fc: 60.0,
                ..Spec::new(Modu::QPSK, 50.0 / 1.0005, 20.0, 140.0, 21)
            },
            plls: &[PllSpeed::Medium, PllSpeed::Fast, PllSpeed::Hard],
        },
        RateCase {
            tag: "300 Bd real",
            spec: Spec {
                fc: 1000.0,
                complex: false,
                ..Spec::new(Modu::QPSK, 300.0 / 1.0005, 20.0, 60.0, 22)
            },
            plls: &[PllSpeed::Medium, PllSpeed::Fast, PllSpeed::Hard],
        },
        RateCase {
            tag: "9600 Bd",
            spec: Spec {
                sr: 48_000.0,
                fc: 6000.0,
                ..Spec::new(Modu::QPSK, 9600.0 / 1.0005, 20.0, 12.0, 23)
            },
            plls: &PllSpeed::ALL,
        },
    ];
    let mut fails = Vec::new();
    for c in &cases {
        let rec = c.spec.build();
        let entered = c.spec.br * 1.0005;
        for &pll in c.plls {
            let r = demod(&rec.signal, &c.spec.params(pll, entered));
            fails.extend(check_const(c.tag, &rec, &r, pll));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// BPSK, QPSK, 8-PSK, QAM-16, n-Ary 1 (clock only, on QPSK) and OQPSK at 2400 Bd, 24 s, the
/// true Br 0.05 % under the entered: tracked to the truth at Slow, Medium and Hard; the bits
/// of the coherent ones without a slip.
#[test]
fn orders_are_tracked() {
    let mut fails = Vec::new();
    let truth = BR / 1.0005;
    let cases: [(&str, Modu, bool, u32, f64); 6] = [
        ("BPSK", Modu::BPSK, false, 2, 14.0),
        ("QPSK", Modu::QPSK, false, 4, 16.0),
        ("8-PSK", Modu::PSK8, false, 8, 20.0),
        ("QAM-16", Modu::QAM16, false, 16, 22.0),
        ("n-Ary 1", Modu::QPSK, false, 1, 16.0),
        ("OQPSK", Modu::QPSK, true, 4, 16.0),
    ];
    for (i, (tag, modu, oqpsk, n_ary, esn0)) in cases.into_iter().enumerate() {
        let spec = Spec {
            oqpsk,
            ..Spec::new(modu, truth, esn0, 24.0, 30 + i as u64)
        };
        let rec = spec.build();
        for pll in [PllSpeed::Slow, PllSpeed::Medium, PllSpeed::Hard] {
            let mut p = spec.params(pll, BR);
            p.n_ary = if modu == Modu::QAM16 { 16 } else { n_ary };
            let r = demod(&rec.signal, &p);
            fails.extend(check_const(tag, &rec, &r, pll));
            if n_ary > 1 && !oqpsk {
                let ber = measure_ber(&r, &rec.idx, 2000, 1000);
                if ber.slips > 0 || ber.ber() > 1e-2 {
                    fails.push(format!(
                        "{tag} {}: BER {:.2e}, slips {}",
                        pll.name(),
                        ber.ber(),
                        ber.slips
                    ));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// NonStop, 2 passes over a 10 s 8-PSK record entered 0.1 % off the truth, at Medium and
/// Fast. With AutoReset (`non_stop`) the clock restarts per pass: the second pass starts
/// from the entered BR again (the tracked BR steps back at the pass start), pulls in, and
/// its running mean is of the second pass only (within 0.02 Bd of the truth at its end);
/// without AutoReset the loops carry over and the shown BR stays at the truth across the
/// pass start.
#[test]
fn nonstop_autoreset_restarts_the_window_per_pass() {
    let spec = Spec::new(Modu::PSK8, BR, 20.0, 10.0, 41);
    let rec = spec.build();
    let entered = BR * 1.001;
    let mut fails = Vec::new();
    for pll in [PllSpeed::Medium, PllSpeed::Fast] {
        for reset in [true, false] {
            let mut p = spec.params(pll, entered);
            p.passes = 2;
            p.non_stop = reset;
            p.max_symbols = 1 << 20;
            let r = demod(&rec.signal, &p);
            let tag = format!("{} AutoReset {reset}", pll.name());
            let Some(&p1) = r.pass_starts.get(1) else {
                fails.push(format!("{tag}: one pass {:?}", r.pass_starts));
                continue;
            };
            // Shown BR in the first 64…256 symbols of pass 2.
            let early = running(&r)
                .iter()
                .filter(|t| t.symbol > p1 && t.symbol <= p1 + 4 * TRACK_EVERY)
                .map(|t| (t.br - BR).abs())
                .fold(0.0, f64::max);
            // End of pass 1 and end of pass 2.
            let end1 = dev_in(&r, p1 - 4 * TRACK_EVERY, p1, |_| BR);
            let fin = (r.tracked_final().br - BR).abs();
            println!(
                "{tag}: passes {:?}, |BR - truth| end of pass 1 {end1:.4}, early pass 2 \
                 {early:.4}, final {fin:.4}",
                r.pass_starts
            );
            if end1 > 0.05 || fin > 0.02 {
                fails.push(format!("{tag}: end of pass 1 {end1:.4}, final {fin:.4}"));
            }
            if reset && early < 1.0 {
                fails.push(format!(
                    "{tag}: pass 2 starts at {early:.4} Bd from the truth (no restart?)"
                ));
            }
            if !reset && early > 0.05 {
                fails.push(format!(
                    "{tag}: pass 2 jumps by {early:.4} without AutoReset"
                ));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// `Run segment` on a record whose rate steps by +0.05 % at 12 s (8-PSK, 24 s, Medium and
/// Fast, entered 2400 Bd): a segment before the step shows 2400, one after it shows
/// 2401.2 Bd (within 0.02 Bd), each its own segment's rate; a segment straddling the step
/// ends between the two.
#[test]
fn run_segment_shows_the_segments_rate() {
    let rel = 5e-4;
    let spec = Spec {
        rate: RateLaw::Step { at: 12.0, rel },
        ..Spec::new(Modu::PSK8, BR, 20.0, 24.0, 42)
    };
    let rec = spec.build();
    let sr = spec.sr;
    let seg = |a: f64, b: f64| Selection::default().with_time((a * sr) as usize, (b * sr) as usize);
    let (b0, b1) = (BR, BR * (1.0 + rel));
    let mut fails = Vec::new();
    for pll in [PllSpeed::Medium, PllSpeed::Fast] {
        let p = spec.params(pll, BR);
        for (a, b, want) in [
            (0.5, 11.5, Some(b0)),
            (12.5, 23.5, Some(b1)),
            (6.0, 18.0, None),
        ] {
            let r = demod_sel(&rec.signal, &seg(a, b), &p);
            let f = r.tracked_final().br;
            let tag = format!("{} segment {a}..{b} s", pll.name());
            println!(
                "{tag}: shown BR {f:.4}, final_br {:.4}, range {:?}, MER {:.2}",
                r.stats.final_br, r.range, r.stats.mer_db
            );
            let ok = match want {
                Some(w) => (f - w).abs() <= 0.02,
                None => f > b0 + 0.05 && f < b1 + 0.02,
            };
            if !ok || r.range != ((a * sr) as usize, (b * sr) as usize) {
                fails.push(format!("{tag}: {f:.4} want {want:?}, range {:?}", r.range));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The time mapping and the ISD corrector keep the whole run's mean strobe rate
/// (`final_br`), entered 0.1 % off the truth at Slow (pull-in 12 000 symbols, so the
/// shown BR and `final_br` differ by about 0.013 Bd): a stored-symbol limit (truncated
/// result) maps symbols with `sr / final_br` and every stored symbol's record sample
/// (`sample_of`) after the pull-in is within 2 symbols of the sent one (measured 0.2); a
/// full pass maps by its exact range, uniformly: the ~5 extra strobes of the pull-in
/// (0.1 % fast for 12 000 symbols) spread over the pass, within 5 symbols (measured 3.7,
/// as in 0.14.0); Mark segment's span
/// (`segment_of`) over 1000 symbols is 1000 sent symbols long within 2; the ISD corrector's
/// output rate is 8 × the true Br within 20 ppm and lasts as long as the fragment.
#[test]
fn time_mapping_and_isd_use_final_br() {
    let spec = Spec::new(Modu::QPSK, BR, 20.0, 20.0, 43);
    let rec = spec.build();
    let sr = spec.sr;
    let entered = BR * 1.001;
    let mut fails = Vec::new();
    for max in [usize::MAX, 30_000] {
        let mut p = spec.params(PllSpeed::Slow, entered);
        p.max_symbols = max;
        let r = demod(&rec.signal, &p);
        let tag = if r.truncated {
            "truncated"
        } else {
            "full pass"
        };
        let st = r.stats;
        let sps = r.samples_per_symbol(sr);
        println!(
            "{tag}: final_br {:.4}, tracked_br {:.4}, sps {sps:.6} (sr/final_br {:.6}, sr/tracked \
             {:.6}), {} symbols",
            st.final_br,
            st.tracked_br,
            sr / st.final_br,
            sr / st.tracked_br,
            r.symbols.len()
        );
        if r.truncated && (sps - sr / st.final_br).abs() > 1e-9 {
            fails.push(format!("{tag}: sps {sps} is not sr / final_br"));
        }
        if (st.final_br - st.tracked_br).abs() < 0.005 {
            fails.push(format!(
                "{tag}: final_br {:.4} ≈ tracked_br {:.4}: the case does not tell them apart",
                st.final_br, st.tracked_br
            ));
        }
        // Symbol k's record sample against the sent symbol nearest to it (allowing the
        // demodulator's constant offset of the first symbol).
        let n = r.symbols.len();
        let sent = |k: usize| rec.times[k.min(rec.times.len() - 1)] * sr;
        // From the end of Slow's pull-in (12 000 symbols + 2000) on: during the pull-in the
        // strobes run 0.1 % fast and fall behind a uniform map by up to ~6 symbols.
        let k0 = 14_000;
        let off0 = r.sample_of(k0, sr) as f64 - sent(k0);
        let mut worst: f64 = 0.0;
        for k in (k0..n).step_by(997) {
            worst = worst.max((r.sample_of(k, sr) as f64 - off0 - sent(k)).abs());
        }
        let per = sr / BR;
        let (s, e) = r.segment_of((n / 2, n / 2 + 1000), sr);
        let span = (e - s) as f64 / per;
        println!(
            "{tag}: sample_of worst {:.2} symbols, Mark segment of 1000 symbols = {span:.2}",
            worst / per
        );
        let lim = if r.truncated { 2.0 } else { 5.0 };
        if worst > lim * per || (span - 1000.0).abs() > 2.0 {
            fails.push(format!(
                "{tag}: sample_of off by {:.2} symbols, span {span:.2}",
                worst / per
            ));
        }
    }
    // ISD corrector: its output rate is 8 × the clock's final_br (Medium, entered Br).
    let ip = sa_analysis::isd::IsdParams {
        carrier: spec.fc,
        br: entered,
        am: true,
        degree: 4,
        blocks: 3,
        training: 4000,
        ..sa_analysis::isd::IsdParams::default()
    };
    let ses = sa_analysis::isd::IsdSession::new(
        &rec.signal,
        &Selection::default(),
        &ip,
        &sa_dsp::no_progress,
    )
    .expect("ISD session");
    let (y, rate, _) = ses.output(&sa_dsp::no_progress).expect("ISD output");
    let secs = y.len() as f64 / rate;
    let ppm = (rate / 8.0 / BR - 1.0) * 1e6;
    let frag = rec.signal.samples.len() as f64 / sr;
    println!(
        "ISD: output rate {rate:.3} ({ppm:+.1} ppm from 8 × truth), {secs:.4} s for {frag:.4} s"
    );
    if ppm.abs() > 20.0 || (secs - frag).abs() > 0.01 {
        fails.push(format!(
            "ISD: rate {rate:.3} ({ppm:+.1} ppm), {secs:.4} s for {frag:.4} s"
        ));
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
