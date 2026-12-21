//! D-30a: false candidates of the default period search over 100 period-free streams per
//! kind (random, 2× / 3× / 4× / 8× repeated, Markov, biased, 1.3 samples per symbol), release build.

mod d30_common;

#[test]
fn period_calibration_sweep() {
    let mut fails = Vec::new();
    for kind in d30_common::KINDS {
        let f = d30_common::false_candidates(kind, 1000, 100);
        println!("{kind}: {}/100 streams with a candidate {f:?}", f.len());
        // Measured: 0 for iid / rep2 / Markov / biased / fractional, rep3 2, rep4 1, rep8 7.
        // 8 samples per bit is a sampled waveform rather than decided bits (the viewer's
        // input); its residual false candidates reach z ≈ 5.4.
        let limit = if kind == "rep8" { 10 } else { 3 };
        if f.len() > limit {
            fails.push((kind, f.len()));
        }
    }
    assert!(fails.is_empty(), "{fails:?}");
}
