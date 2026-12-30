//! M5: phase detector and MFSK demodulator speed at 48 kHz, release only (`scripts/test.sh
//! slow`; moved from `m5_fsk.rs`, where it returned early in debug builds).

use sa_analysis::fsk::{self, FskDemodParams};
use sa_analysis::{OpKind, Operation};
use sa_core::{Selection, Signal, SignalParams};
use sa_dsp::no_progress;
use sa_gen::FskParams;

fn phase_detect(sig: &Signal, band: (f64, f64), br: Option<f64>) -> Signal {
    let mut parent = SignalParams::default();
    parent.set_baud_rate(br, sa_core::ParamSource::Manual);
    let op = Operation::new(OpKind::PhaseDetector);
    let sel = Selection::default().with_freq(band.0, band.1);
    let d = op.apply(sig, &sel, &parent, &no_progress).unwrap();
    assert!(d.params.hz_scale);
    d.signal
}

fn fsk_p(levels: u32, shift: f64, baud: f64, sr: f64, fc: f64, secs: f64, seed: u64) -> FskParams {
    FskParams {
        sample_rate: sr,
        carrier: fc,
        shift,
        levels,
        baud,
        len: (secs * sr) as usize,
        amp: 0.5,
        complex: false,
        seed,
    }
}

fn demod_run(f: &Signal, br: f64, m: u32, lo: f64, hi: f64) -> fsk::FskDemodResult {
    let dp = FskDemodParams::new(br, m, lo, hi);
    fsk::demodulate(f, &Selection::default(), &dp, &no_progress).unwrap()
}

#[test]
fn perf_phase_detector_and_mfsk_demod_48k() {
    if cfg!(debug_assertions) {
        return;
    }
    let sr = 48_000.0;
    let secs = 60.0;
    let p = fsk_p(8, 400.0, 400.0, sr, 6000.0, secs, 1);
    let s = sa_gen::add_awgn(&sa_gen::fsk(&p), 20.0, 1);
    let sig = Signal::new(s, sr, "perf");
    let t0 = std::time::Instant::now();
    let f = phase_detect(&sig, (4000.0, 8000.0), Some(400.0));
    let t1 = t0.elapsed().as_secs_f64();
    let res = demod_run(&f, 400.0, 8, 4600.0, 7400.0);
    let t2 = t0.elapsed().as_secs_f64();
    println!(
        "60 s @ 48 kHz: phase detector {t1:.3} s, + MFSK-8 demod {:.3} s → {:.0}× real time ({} symbols)",
        t2 - t1,
        secs / t2,
        res.symbols.len()
    );
    assert!(secs / t2 >= 10.0);
}
