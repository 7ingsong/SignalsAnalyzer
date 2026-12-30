//! O-43: the scattered pilots' lattice (spacing, shift per symbol, cycle, level), the pooled
//! lattice search of a noisy record, and the pilot channel estimate in the Equalised
//! constellation and its EVM — on the HF-modem-like OFDM (73 QPSK carriers on bins 9…81, a
//! fixed pilot on bin 81, scattered pilots on the other odd bins taking turns in three sets).

#[path = "m6_scattered_common/mod.rs"]
mod common;

use common::*;
use sa_analysis::ofdm::channels::PilotLattice;
use sa_dsp::fir::C64;

/// The pattern of the generator: odd bins, every 6 bins in a symbol, +2 bins per symbol.
const HF_LATTICE: PilotLattice = PilotLattice {
    carrier_step: 2,
    spacing: 6,
    shift: 2,
    first_bin: 9,
};

/// A clean record: the per-carrier test finds the pilots; the lattice and the level are
/// reported, the pilot values are left out of the data.
#[test]
fn hf_pattern_reported() {
    let ch = analyse(&hf(400, 1, 1.0), 25.0, 1, None);
    let s = ch.scattered.as_ref().expect("scattered pilots");
    assert!(!s.pooled, "{s:?}");
    assert_eq!(s.cycle, 3);
    assert_eq!(s.lattice, Some(HF_LATTICE), "{s:?}");
    assert!(s.boost_db.abs() < 0.5, "{s:?}");
    assert_eq!(
        ch.pilots.iter().map(|p| p.bin).collect::<Vec<_>>(),
        vec![81]
    );
    let d = s.describe();
    assert!(
        d.contains("every 6 bins, shift +2 bins per symbol, cycle 3"),
        "{d}"
    );
    // The Equalised constellation of a pilot carrier holds its data values only.
    let pts = ch.equalised_constellation(11, 1, 0, None);
    let pilots = (0..ch.nsym).filter(|&k| s.is_pilot(11, k)).count();
    assert_eq!(pts.len(), ch.nsym - pilots);
    assert_eq!(ch.equalised_symbols(11).len(), ch.nsym);
    // Boosted pilots: the level is measured.
    let ch = analyse(&hf(400, 2, 2.0), 25.0, 2, None);
    let s = ch.scattered.as_ref().expect("scattered pilots");
    assert!((s.boost_db - 6.02).abs() < 0.5, "{s:?}");
    assert_eq!(s.lattice, Some(HF_LATTICE), "{s:?}");
}

/// Pilot carriers whose data symbols are partly coherent (a constant added to their data,
/// as the pilot carriers of the HF record of GitHub #34): the per-carrier test rejects every
/// carrier (other phases ≥ 0.5), the pooled lattice search finds the pattern; the same data
/// bias without scattered pilots gives nothing.
#[test]
fn pooled_search_with_coherent_data_on_pilot_carriers() {
    const BIAS: f64 = 1.3;
    for seed in [3, 4] {
        let ch = analyse_biased(&hf(600, seed, 1.0), 15.0, seed, None, BIAS);
        let s = ch
            .scattered
            .as_ref()
            .unwrap_or_else(|| panic!("seed {seed}: no scattered pilots"));
        assert!(s.pooled, "seed {seed}: {s:?}");
        assert_eq!(s.cycle, 3, "seed {seed}");
        assert_eq!(s.lattice, Some(HF_LATTICE), "seed {seed}: {s:?}");
        assert!(s.carriers.len() >= 34, "seed {seed}: {s:?}");
        assert!(
            s.carriers.iter().all(|c| c.0 % 2 == 1 && c.0 < 81),
            "seed {seed}: {s:?}"
        );
        assert_eq!(
            ch.pilots.iter().map(|p| p.bin).collect::<Vec<_>>(),
            vec![81]
        );
        let mut none = hf(600, seed, 1.0);
        none.scattered.clear();
        let ch = analyse_biased(&none, 15.0, seed, None, BIAS);
        assert!(ch.scattered.is_none(), "seed {seed}: {:?}", ch.scattered);
    }
}

/// A noisy record whose per-carrier test misses some pilot carriers: the lattice completes
/// the set between the first and the last carrier found.
#[test]
fn lattice_completes_a_noisy_carrier_set() {
    let ch = analyse(&hf(600, 3, 1.0), 1.0, 3, None);
    let s = ch.scattered.as_ref().expect("scattered pilots");
    assert_eq!(s.lattice, Some(HF_LATTICE), "{s:?}");
    let lo = s.carriers.iter().map(|c| c.0).min().unwrap();
    let hi = s.carriers.iter().map(|c| c.0).max().unwrap();
    assert_eq!(s.carriers.len() as i64, (hi - lo) / 2 + 1, "{s:?}");
    for &(b, ph) in &s.carriers {
        assert_eq!(ph as i64, ((b - 9) / 2) % 3, "bin {b}");
    }
}

/// Two-path fading with a differential Doppler of 0.6 Hz (the carriers fade in turn, every
/// 1.7 s, by up to 9 dB): the pilot channel estimate improves the equalised EVM by ≥ 6 dB
/// over the decision-directed gain alone (measured −20.7 against −12.4 dB). Without scattered pilots the EVM is the one without
/// the estimate.
#[test]
fn pilot_channel_improves_equalised_evm_under_fading() {
    let fading = Fading {
        echo: 0.65,
        delay_s: 2.0e-3,
        doppler_hz: 0.6,
    };
    let ch = analyse(&hf(600, 5, 1.0), 25.0, 5, Some(fading));
    assert!(ch.scattered.is_some());
    let with = ch.evm_report_with(None, true).unwrap();
    let without = ch.evm_report_with(None, false).unwrap();
    assert!(
        with.equalised_db <= without.equalised_db - 6.0 && with.equalised_db <= -18.0,
        "with {with:?} without {without:?}"
    );
    let pc = ch.pilot_channel().unwrap();
    assert!(pc.half <= 6, "half {}", pc.half);
    // No scattered pilots: nothing changes.
    let mut none = hf(600, 5, 1.0);
    none.scattered.clear();
    let ch = analyse(&none, 25.0, 5, Some(fading));
    assert!(ch.scattered.is_none() && ch.pilot_channel().is_none());
    let a = ch.evm_report_with(None, true).unwrap();
    let b = ch.evm_report_with(None, false).unwrap();
    assert_eq!(a, b);
}

/// EVM (dB) of bin `b`'s equalised data values against the transmitted symbols `data`
/// (channel `b − 9`), after one complex gain over the record.
fn true_evm(ch: &sa_analysis::ofdm::ChannelAnalysis, data: &[Vec<C64>], b: i64, pc: bool) -> f64 {
    let q = ch.equalised_channel_with(b, pc).unwrap();
    let c = (b - 9) as usize;
    let ks: Vec<usize> = (0..q.points.len().min(data.len()))
        .filter(|&k| q.used[k])
        .collect();
    let num: C64 = ks.iter().map(|&k| q.points[k] * data[k][c].conj()).sum();
    let den: f64 = ks.iter().map(|&k| data[k][c].norm_sqr()).sum();
    let g = num / den;
    let e: f64 = ks
        .iter()
        .map(|&k| (q.points[k] - g * data[k][c]).norm_sqr())
        .sum();
    10.0 * (e / (g.norm_sqr() * den)).log10()
}

/// Without fading the estimate costs nothing: the equalised EVM against the transmitted
/// symbols stays within 0.5 dB of the one without it (pooled over the data channels).
#[test]
fn pilot_channel_neutral_without_fading() {
    let p = hf(400, 6, 1.0);
    let ch = analyse(&p, 20.0, 6, None);
    let data = sa_gen::ofdm_data(&p);
    let bins: Vec<i64> = (9..81).collect();
    let mean = |pc: bool| {
        let v: f64 = bins
            .iter()
            .map(|&b| 10f64.powf(true_evm(&ch, &data, b, pc) / 10.0))
            .sum();
        10.0 * (v / bins.len() as f64).log10()
    };
    let (with, without) = (mean(true), mean(false));
    eprintln!("true EVM with {with:.2} without {without:.2} dB");
    assert!(with <= without + 0.5, "with {with:.2} without {without:.2}");
    // Under fading the improvement holds against the transmitted symbols too.
    let fading = Fading {
        echo: 0.65,
        delay_s: 2.0e-3,
        doppler_hz: 0.6,
    };
    let p = hf(600, 5, 1.0);
    let ch = analyse(&p, 25.0, 5, Some(fading));
    let data = sa_gen::ofdm_data(&p);
    let w: f64 = bins
        .iter()
        .map(|&b| true_evm(&ch, &data, b, true))
        .sum::<f64>()
        / 72.0;
    let wo: f64 = bins
        .iter()
        .map(|&b| true_evm(&ch, &data, b, false))
        .sum::<f64>()
        / 72.0;
    eprintln!("fading: true EVM with {w:.2} without {wo:.2} dB");
    assert!(w <= wo - 6.0, "with {w:.2} without {wo:.2}");
}
