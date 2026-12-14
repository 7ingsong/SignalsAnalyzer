//! Tester (slow, release): HF-modem-like OFDM bursts (`OfdmParams::hf_modem_like`: Δf 37.5 Hz,
//! LU 256 / LG 64, K = 1/4 at 9600 Hz, 73 QPSK channels, a fixed pilot on bin 81, scattered
//! pilots with a cycle of 3) over offsets 0, ±1, ±20, 38.5, 76 Hz (m = 0, ±1, +2) × SNR
//! 10/15/20/30 dB through two paths. O-10, O-11, O-30, O-34, O-36: channel count ±1, pilots,
//! QPSK, the offset inside its uncertainty (k = 2), no disagreement warning (the pilot is
//! steady). All failures are collected and reported together.

use sa_analysis::ofdm::channels::ChannelMod;
use sa_analysis::ofdm::{self, CtParams, OfdmAdpParams, OfdmReliability};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmParams, add_awgn};

const SHIFT: f64 = 37.5;

fn one(off: f64, snr: f64, seed: u64) -> Result<(f64, f64, String), String> {
    let mut p = OfdmParams::hf_modem_like(9600.0).with_duration(20.0);
    p.echoes = vec![(1.5e-3, 0.35, 0.35)];
    p.offset_hz = off;
    p.seed = seed;
    p.amp = 0.2;
    let x = add_awgn(&sa_gen::ofdm(&p), snr, seed + 1000);
    let s = Signal::new(x, 9600.0, "burst");
    let pr = ofdm::prepare(&s, &Selection::default(), &no_progress).map_err(|e| e.to_string())?;
    let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress)
        .map_err(|e| e.to_string())?;
    let ct = *r.candidates.first().ok_or("no CT")?;
    let mut ap = OfdmAdpParams::new(ct.lu, ct.lg);
    ap.ls = Some(ct.ls_frac);
    let adp =
        ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress).map_err(|e| e.to_string())?;
    let cp = ofdm::ChannelParams::from_adp(&adp, pr.band);
    let ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &no_progress)
        .map_err(|e| e.to_string())?;
    let mut bad = Vec::new();
    if (ct.lu, ct.lg) != (256, 64) || (adp.lu, adp.lg) != (256, 64) {
        bad.push(format!("LU/LG {}/{}", adp.lu, adp.lg));
    }
    let br_err = (adp.br - 30.0) / 30.0;
    if br_err.abs() > 1e-5 {
        bad.push(format!("Br err {br_err:.2e}"));
    }
    if adp.reliability != OfdmReliability::Reliable {
        bad.push(format!("{:?}", adp.reliability));
    }
    let m = ((off - adp.offset_hz) / SHIFT).round() as i64;
    let err = off - adp.offset_hz - m as f64 * SHIFT;
    if err.abs() > adp.offset_unc_hz || err.abs() > 0.05 {
        bad.push(format!(
            "offset {:+.4} ± {:.4} ({}) err {err:+.4}",
            adp.offset_hz, adp.offset_unc_hz, adp.offset_method
        ));
    }
    let n = ch.channel_bins.len() as i64;
    if (n - 73).abs() > 1 || (ch.occupancy.first_bin - 9 - m).abs() > 1 {
        bad.push(format!(
            "{n} channels {}…{} (m {m})",
            ch.occupancy.first_bin, ch.occupancy.last_bin
        ));
    }
    let fixed: Vec<i64> = ch.pilots.iter().map(|p| p.bin).collect();
    if fixed != vec![81 + m] {
        bad.push(format!("fixed pilots {fixed:?} (want {})", 81 + m));
    }
    match &ch.scattered {
        Some(s) if s.cycle == 3 && s.carriers.len() >= 30 => {
            if !s.carriers.iter().all(|c| (c.0 - m).rem_euclid(2) == 1) {
                bad.push("scattered carriers off the grid".into());
            }
        }
        other => bad.push(format!(
            "scattered {:?}",
            other.as_ref().map(|s| (s.cycle, s.carriers.len()))
        )),
    }
    if ch.dominant_modulation() != Some(ChannelMod::Qpsk) {
        bad.push(format!("modulation {:?}", ch.dominant_modulation()));
    }
    if adp.warnings.iter().any(|w| w.contains("differ by")) {
        bad.push(format!("unwarranted warning {:?}", adp.warnings));
    }
    let line = format!(
        "off {off:+6.1} snr {snr:4.1}: {:+.4} ± {:.4} ({}) err {err:+.4}, ch {n}, Br {br_err:.1e}",
        adp.offset_hz, adp.offset_unc_hz, adp.offset_method
    );
    if bad.is_empty() {
        Ok((err.abs(), adp.offset_unc_hz, line))
    } else {
        Err(format!("{line}: {}", bad.join("; ")))
    }
}

#[test]
fn hf_modem_offset_snr_sweep() {
    let mut fails = Vec::new();
    let mut worst: f64 = 0.0;
    let mut n = 0;
    for (i, off) in [0.0, 1.0, -1.0, 20.0, -20.0, 38.5, 76.0]
        .into_iter()
        .enumerate()
    {
        for (j, snr) in [10.0, 15.0, 20.0, 30.0].into_iter().enumerate() {
            let seed = 10 * i as u64 + j as u64 + 1;
            n += 1;
            match one(off, snr, seed) {
                Ok((e, _u, line)) => {
                    worst = worst.max(e);
                    eprintln!("ok   {line}");
                }
                Err(e) => {
                    eprintln!("FAIL {e}");
                    fails.push(e);
                }
            }
        }
    }
    eprintln!(
        "{} of {n} passed; worst offset error {worst:.4} Hz",
        n - fails.len()
    );
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}
