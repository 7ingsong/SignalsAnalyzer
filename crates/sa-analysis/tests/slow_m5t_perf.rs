//! Tester M5 — performance on 10 min @ 48 kHz (release only): phase detector, Count freqs,
//! MFSK demodulator, AOF, FSK shape; real-time factors.

mod m5t_common;

use m5t_common::*;
use sa_analysis::fsk::{self, aof, histogram};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;

#[test]
fn perf_10_min_48k() {
    if cfg!(debug_assertions) {
        println!("skipped in debug builds");
        return;
    }
    let sr = 48_000.0;
    let secs = 600.0;
    let br = 400.0;
    let p = fsk_p(8, 400.0, br, sr, 6000.0, secs, 1);
    let t0 = std::time::Instant::now();
    let x = awgn_esn0(&sa_gen::fsk(&p), sr, br, 25.0, 1);
    println!("generate 10 min: {:.1} s", t0.elapsed().as_secs_f64());
    let sig = Signal::new(x, sr, "perf");
    let band = (6000.0 - 1400.0 - 800.0, 6000.0 + 1400.0 + 800.0);
    // Warm-up on a short piece (FFT plans, rayon pool).
    let short = Signal::new(
        sa_gen::fsk(&fsk_p(8, 400.0, br, sr, 6000.0, 2.0, 2)),
        sr,
        "w",
    );
    let _ = pd(&short, band, Some(br));
    let t0 = std::time::Instant::now();
    let f = pd(&sig, band, Some(br));
    let t_pd = t0.elapsed().as_secs_f64();
    let t0 = std::time::Instant::now();
    let (a, b) = (sa_gen::fsk_tone(&p, 0), sa_gen::fsk_tone(&p, 7));
    let cf = histogram::count_freqs_values(real(&f), a, b).unwrap();
    let t_cf = t0.elapsed().as_secs_f64();
    let t0 = std::time::Instant::now();
    let r = demod(&f, br, 8, cf.markers.0, cf.markers.1);
    let t_dm = t0.elapsed().as_secs_f64();
    let (e, n) = ser(&r, &sa_gen::fsk_symbols(&p), sr / br);
    let t0 = std::time::Instant::now();
    let ap = aof::default_params(sr, Some(br));
    let sel = Selection::default().with_freq(band.0, band.1);
    let ar = aof::aof(&sig, &sel, &ap, &no_progress);
    let t_aof = t0.elapsed().as_secs_f64();
    let t0 = std::time::Instant::now();
    let xf = real(&f);
    let sh = fsk::fsk_shape(xf, (0, xf.len()), sr, 400.0, None);
    let t_sh = t0.elapsed().as_secs_f64();
    println!("10 min @ 48 kHz (28.8 M samples), MFSK-8 400 Bd:");
    println!(
        "  phase detector (+ LPF): {t_pd:.2} s → {:.0}× real time",
        secs / t_pd
    );
    println!(
        "  Count freqs:            {t_cf:.2} s (grid {}, Δf {:.3})",
        cf.grid.n, cf.grid.step
    );
    println!(
        "  MFSK demod:             {t_dm:.2} s → {:.0}× real time ({} symbols, SER {e:.1e} of {n})",
        secs / t_dm,
        r.symbols.len()
    );
    println!(
        "  PD + demod:             {:.0}× real time",
        secs / (t_pd + t_dm)
    );
    println!(
        "  AOF (L {}, S {}):         {t_aof:.2} s → {:?}",
        ap.block,
        ap.step,
        ar.as_ref()
            .map(|r| r.points.len())
            .map_err(|e| e.to_string())
    );
    println!(
        "  FSK shape (h/BT):       {t_sh:.3} s ({:?})",
        sh.map(|s| s.label)
    );
    assert!(secs / (t_pd + t_dm) >= 10.0);
    assert_eq!(e, 0.0);
}
