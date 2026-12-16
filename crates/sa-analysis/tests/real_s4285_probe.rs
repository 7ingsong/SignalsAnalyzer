//! P-57 / P-58 on a real STANAG 4285 record (8-PSK, 2400 Bd, Fc ≈ 1817 Hz, 8 kHz, HF
//! multipath): the built-in probe is found in every frame and the trained equalizer beats
//! the blind one (measured on 20–35 s, 100–115 s and 200–215 s: 139…140 hits of ≈ 140.6
//! frames, MER 3.5 → 4.4, 8.6 → 9.9 and 12.8 → 13.9 dB).
//!
//! Env-gated, the record stays outside the repository:
//! `SA_TEST_S4285=<path> cargo test --release -p sa-analysis --test real_s4285_probe -- --ignored`.

use sa_analysis::phaseplane::{
    self, ConstellationKind, DemodParams, EqParams, EqTraining, PllSpeed,
};
use sa_core::{Samples, Selection, Signal};

/// 16-bit PCM WAV (mono) → real signal.
fn load(path: &str) -> Signal {
    let b = std::fs::read(path).expect("SA_TEST_S4285: cannot read the record");
    let mut i = 12;
    let mut sr = 8000u32;
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let n = u32::from_le_bytes(b[i + 4..i + 8].try_into().unwrap()) as usize;
        if id == b"fmt " {
            sr = u32::from_le_bytes(b[i + 12..i + 16].try_into().unwrap());
        } else if id == b"data" {
            let d = &b[i + 8..(i + 8 + n).min(b.len())];
            let x: Vec<f32> = d
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from(i16::from_le_bytes(*c)) / 32768.0)
                .collect();
            return Signal::new(Samples::Real(x.into()), f64::from(sr), "record");
        }
        i += 8 + n + (n & 1);
    }
    panic!("no data chunk");
}

#[test]
#[ignore = "needs SA_TEST_S4285 (a real STANAG 4285 record)"]
fn real_s4285_probe_training() {
    let Ok(path) = std::env::var("SA_TEST_S4285") else {
        eprintln!("SA_TEST_S4285 not set: skipped");
        return;
    };
    let sig = load(&path);
    let sr = sig.info.sample_rate;
    for (t0, t1) in [(20.0, 35.0), (100.0, 115.0), (200.0, 215.0)] {
        let sel = Selection {
            time: Some(((t0 * sr) as usize, (t1 * sr) as usize)),
            ..Selection::default()
        };
        let p = |training| DemodParams {
            carrier: 1817.3,
            br: 2399.945,
            n_ary: 8,
            kind: ConstellationKind::Psk,
            rrc: Some(0.35),
            pll: PllSpeed::Medium,
            trajectory_symbols: 0,
            eq: EqParams {
                enabled: true,
                training,
                ..EqParams::default()
            },
            ..DemodParams::default()
        };
        let d = |t| phaseplane::demodulate(&sig, &sel, &p(t), &sa_dsp::no_progress).unwrap();
        let (blind, tr) = (d(EqTraining::None), d(EqTraining::S4285));
        let pr = tr.eq.as_ref().unwrap().probe.clone().unwrap();
        eprintln!(
            "{t0}–{t1} s: blind MER {:.2} dB, probe {:.2} dB, {}",
            blind.stats.mer_db,
            tr.stats.mer_db,
            pr.summary()
        );
        let frames = ((t1 - t0) * 2400.0 / 256.0) as usize;
        assert!(pr.hits + 3 >= frames && pr.trained == pr.hits, "{pr:?}");
        assert!(pr.hit_list.iter().all(|h| !h.conj));
        assert!(tr.stats.mer_db > blind.stats.mer_db + 0.5);
    }
}
