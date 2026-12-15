//! P-55 / P-33 on a real STANAG 4285 record (8-PSK, 2400 Bd, Fc ≈ 1817 Hz, 8 kHz, HF
//! multipath): the tester's comparison with SA 6.2.6.7, where `Corr-ON` gave a dense-centre
//! blob instead of the 8-PSK ring (MER 8.4 dB against 9.3 dB `Corr-OFF` on 200–210 s).
//!
//! Env-gated, the record stays outside the repository:
//! `SA_TEST_S4285=<path> cargo test --release -p sa-analysis --test real_s4285_isd -- --ignored`.

use sa_analysis::isd::{IsdParams, IsdSession, OUTPUT_SPS, window_training};
use sa_analysis::phaseplane::{self, ConstellationKind, DemodParams, PllSpeed};
use sa_core::{Samples, Selection, Signal};

const FC: f64 = 1817.3;
const BR: f64 = 2399.945;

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

/// Corr-OFF and Corr-ON MER (dB) of the run `t0..t1` s with the taps trained, as the app
/// does, on the upper graph's window at `t0` (30 blocks; the window's selection is the whole
/// record) after three Auto presses in X^8 mode; and the corrected signal's sample rate.
fn off_on(sig: &Signal, t0: f64, t1: f64) -> (f64, f64, f64) {
    let sr = sig.info.sample_rate;
    let run = ((t0 * sr) as usize, (t1 * sr) as usize);
    let dp = DemodParams {
        carrier: FC,
        br: BR,
        n_ary: 8,
        kind: ConstellationKind::Psk,
        rrc: Some(0.35),
        pll: PllSpeed::Medium,
        trajectory_symbols: 0,
        ..DemodParams::default()
    };
    let sel = Selection {
        time: Some(run),
        ..Selection::default()
    };
    let off = phaseplane::demodulate(sig, &sel, &dp, &sa_dsp::no_progress)
        .unwrap()
        .stats
        .mer_db;
    let ip = IsdParams {
        carrier: FC,
        br: BR,
        am: false,
        xn: true,
        degree: 8,
        blocks: 30,
        n_ary: 8,
        rrc: dp.rrc,
        start: Some(run.0),
        training: window_training(30 * 512, sr, BR),
        ..IsdParams::default()
    };
    let mut ses = IsdSession::new(sig, &Selection::default(), &ip, &sa_dsp::no_progress).unwrap();
    for _ in 0..3 {
        ses.step();
    }
    let on = ses
        .demodulate_corrected_in(&dp, run, &sa_dsp::no_progress, &mut |_| {})
        .unwrap()
        .stats
        .mer_db;
    let rate = ses
        .corrected_in(run, &sa_dsp::no_progress)
        .unwrap()
        .0
        .info
        .sample_rate;
    println!("{t0}–{t1} s: Corr-OFF {off:.2} dB, Corr-ON {on:.2} dB, rate {rate:.3} Hz");
    (off, on, rate)
}

/// Corr-ON is never worse than Corr-OFF: on the 2 s window and on 10 s around it at least 3 dB
/// better, on poor stretches not worse; the corrected signal's rate is 8 × the record's Br.
#[test]
#[ignore]
fn corr_on_is_never_worse_than_corr_off() {
    let Ok(path) = std::env::var("SA_TEST_S4285") else {
        eprintln!("SA_TEST_S4285 not set: skipped");
        return;
    };
    let sig = load(&path);
    let mut bad = Vec::new();
    for (t0, t1, gain) in [
        (205.0, 207.0, 3.0),
        (200.0, 210.0, 3.0),
        (300.0, 310.0, 0.0),
        (2000.0, 2030.0, 0.0),
    ] {
        let (off, on, rate) = off_on(&sig, t0, t1);
        if on.is_nan() || on < off + gain {
            bad.push(format!(
                "{t0}–{t1} s: Corr-ON {on:.2} < Corr-OFF {off:.2} + {gain}"
            ));
        }
        // P-33: 8 × the measured symbol rate (2399.95…2400.0 Bd), not 8 × an entered BR.
        let br = rate / OUTPUT_SPS;
        if (br - 2399.97).abs() > 0.1 {
            bad.push(format!("{t0}–{t1} s: output Br {br:.3}"));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
