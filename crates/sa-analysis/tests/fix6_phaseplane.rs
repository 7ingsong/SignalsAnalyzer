//! fix6 (user report on a real recording): with the V fragment starting in the noise before a
//! burst, the AFC found no significant X^M line on its first 512 symbols and its fallback
//! accepted a noise peak, throwing the carrier hundreds of Hz away (24003.6 → 24733 Hz) in
//! every PLL mode. PSK-4 with the entered carrier 100…800 Hz off: every PLL speed either locks
//! on the true carrier or reports "not locked" without wandering away.

use sa_analysis::phaseplane::{self, DemodParams, PllSpeed};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{Constellation, Pulse, ShapedParams};

/// QPSK burst (RRC 0.35) at `fc` after `lead` seconds of silence, white noise over the whole
/// record at `snr` dB (full band, relative to the burst's power).
fn burst(sr: f64, br: f64, fc: f64, lead: f64, len_s: f64, snr: f64, seed: u64) -> Signal {
    let p = ShapedParams {
        constellation: Constellation::Qpsk,
        pulse: Pulse::rrc(0.35),
        sample_rate: sr,
        carrier: fc,
        baud: br,
        len: (len_s * sr) as usize,
        amp: 0.3,
        complex: false,
        seed,
    };
    let s = sa_gen::shaped(&p);
    let Samples::Real(r) = &s else {
        unreachable!("real signal")
    };
    let p_sig = r.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / r.len() as f64;
    let n_lead = (lead * sr) as usize;
    let mut v = vec![0.0f32; n_lead];
    v.extend_from_slice(r);
    let noise = sa_gen::white_noise(
        v.len(),
        (p_sig / 10f64.powf(snr / 10.0)).sqrt(),
        false,
        seed + 1,
    );
    let Samples::Real(nz) = &noise else {
        unreachable!("real noise")
    };
    for (a, b) in v.iter_mut().zip(nz.iter()) {
        *a += *b;
    }
    Signal::new(Samples::Real(v.into()), sr, "burst")
}

fn demod(s: &Signal, fc: f64, br: f64, pll: PllSpeed) -> phaseplane::DemodResult {
    let dp = DemodParams {
        carrier: fc,
        br,
        n_ary: 4,
        pll,
        ..DemodParams::default()
    };
    phaseplane::demodulate(s, &Selection::default(), &dp, &no_progress).unwrap()
}

/// The user's geometry: 96 kHz, Br 12000, ≈ 24 kHz, 15 ms of noise before the burst (180
/// symbols of the AFC's first 512). Offsets 100…800 Hz (≤ 7 % of Br, inside the AFC range):
/// every PLL speed locks on the true carrier.
#[test]
fn psk4_offsets_lock_in_every_pll_mode_with_noise_before_the_burst() {
    let (sr, br, entered) = (96_000.0, 12_000.0, 24_000.0);
    for (i, off) in [100.0, 300.0, 550.0, 800.0, -450.0].into_iter().enumerate() {
        let s = burst(sr, br, entered + off, 0.015, 0.6, 15.0, 40 + i as u64);
        // Hard (#27, 4× Fast) is wider than these tolerances (final-carrier noise).
        for pll in [PllSpeed::Slow, PllSpeed::Medium, PllSpeed::Fast] {
            let r = demod(&s, entered, br, pll);
            let st = r.stats;
            let fin = r.tracked_final().carrier_hz;
            println!(
                "off {off:+} {pll:?}: locked {} MER {:.1} dB, AFC {:?}, final {:.2} Hz",
                st.carrier_locked, st.mer_db, st.afc_offset_hz, fin
            );
            assert!(st.carrier_locked, "off {off} {pll:?}: not locked");
            // The final estimate's noise grows with the loop bandwidth (Fast: B_n ≈ 480 Hz).
            assert!(
                (fin - (entered + off)).abs() < 5e-4 * br,
                "off {off} {pll:?}: final carrier {fin}"
            );
        }
    }
}

/// Offsets beyond the AFC range (±10 % of Br; here up to 800 Hz at Br 2400 = 33 %): no PLL
/// speed may run the carrier away; the tracked carrier stays between the entered and the true
/// one (± Br/20). A lock is on the true carrier or on one of its Br/4 aliases — the inherent
/// ambiguity of QPSK: an offset of k·Br/4 turns the constellation by k·90° per symbol, which
/// the decisions cannot see (the AFC can take the X^4 comb member 4·Fc ± Br).
#[test]
fn psk4_offsets_out_of_range_report_not_locked_without_wandering() {
    let (sr, br, entered) = (9_600.0, 2_400.0, 2_400.0);
    for (i, off) in [100.0, 300.0, 550.0, 800.0].into_iter().enumerate() {
        let truth = entered + off;
        let s = burst(sr, br, truth, 0.05, 3.0, 15.0, 60 + i as u64);
        // Hard (#27, 4× Fast) is wider than these tolerances (final-carrier noise).
        for pll in [PllSpeed::Slow, PllSpeed::Medium, PllSpeed::Fast] {
            let r = demod(&s, entered, br, pll);
            let st = r.stats;
            let fin = r.tracked_final().carrier_hz;
            println!(
                "off {off:+} {pll:?}: locked {} MER {:.1} dB, AFC {:?}, final {:.2} Hz",
                st.carrier_locked, st.mer_db, st.afc_offset_hz, fin
            );
            if st.carrier_locked {
                let k = ((fin - truth) / (br / 4.0)).round();
                assert!(
                    (fin - truth - k * br / 4.0).abs() < 2.0,
                    "off {off} {pll:?}: locked at {fin}"
                );
            }
            let (lo, hi) = (entered.min(truth), entered.max(truth));
            assert!(
                fin > lo - br / 20.0 && fin < hi + br / 20.0,
                "off {off} {pll:?}: carrier wandered to {fin}"
            );
            // The tracked record never leaves that band either.
            for t in &r.track {
                assert!(
                    (t.carrier_hz - truth).abs() < 2.0
                        || (t.carrier_hz > entered.min(truth) - br / 20.0
                            && t.carrier_hz < entered.max(truth) + br / 20.0),
                    "off {off} {pll:?}: tracked carrier {} at symbol {}",
                    t.carrier_hz,
                    t.symbol
                );
            }
        }
    }
}

/// The AFC fallback only accepts a peak well above the noise maximum: pure noise leaves the
/// entered carrier alone in every PLL mode (the old 5 % threshold took a noise peak).
#[test]
fn afc_ignores_noise_peaks() {
    // 96 kHz / 12000 Bd (the user's geometry) and 48 kHz / 2400 Bd, whose AFC block (512
    // symbols at 10 samples/symbol = 5120) is not a power of two: the review of the first
    // version found the zero-padded periodogram's false alarms 13–300× too frequent there.
    for (sr, br, fc) in [(96_000.0, 12_000.0, 24_000.0), (48_000.0, 2_400.0, 1_800.0)] {
        let n = (2600.0 * sr / br) as usize;
        for seed in 0..12 {
            let s = Signal::new(sa_gen::white_noise(n, 0.01, false, 7 + seed), sr, "noise");
            for pll in PllSpeed::ALL {
                let r = demod(&s, fc, br, pll);
                assert!(!r.stats.carrier_locked, "{sr}/{br} seed {seed} {pll:?}");
                assert!(
                    r.stats.afc_offset_hz.is_none_or(|d| d.abs() < 0.01 * br),
                    "{sr}/{br} seed {seed} {pll:?}: AFC {:?}",
                    r.stats.afc_offset_hz
                );
            }
        }
    }
}

/// The fallback test's false-alarm rate on complex white noise is ≈ 1e-4 per block, also
/// for lengths that are not a power of two (no zero padding: independent bins).
#[test]
fn peak_test_false_alarm_rate() {
    let trials = 3000u64;
    for n in [4096usize, 5120, 4200] {
        let lim = 200.0 / n as f64;
        let hits = (0..trials)
            .filter(|&s| {
                let Samples::Complex(z) =
                    sa_gen::white_noise(n, 1.0, true, 5_000 + s * 17 + n as u64)
                else {
                    unreachable!("complex noise")
                };
                phaseplane::peak_significant(&z, 1.0, lim)
            })
            .count();
        // Expected ≈ 0.3–0.6 of 3000; 4 would mean a rate ≥ 1.3e-3 (the padded version: 4–90).
        assert!(hits <= 3, "n {n}: {hits}/{trials} false alarms");
    }
}
