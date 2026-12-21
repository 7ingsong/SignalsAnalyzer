//! D-30a: false candidates of the default period search over 100 period-free streams per
//! kind (random, 2× / 3× / 4× / 8× / 12× repeated, Markov, biased, 1.3 / 5.5 samples per symbol), release build.

mod d30_common;

#[test]
fn period_calibration_sweep() {
    let mut fails = Vec::new();
    for kind in d30_common::KINDS {
        let f = d30_common::false_candidates(kind, 1000, 100);
        println!("{kind}: {}/100 streams with a candidate {f:?}", f.len());
        // Measured: 0 for iid / rep2 / rep12 / Markov / biased / 1.3 sps, rep3 2, rep4 1,
        // rep8 7, 5.5 sps 6. Several samples per bit are a sampled waveform rather than
        // decided bits (the viewer's input; USER_GUIDE says so); their residual false
        // candidates reach z ≈ 5.4.
        let limit = if kind == "rep8" || kind == "frac5.5" {
            10
        } else {
            3
        };
        if f.len() > limit {
            fails.push((kind, f.len()));
        }
    }
    assert!(fails.is_empty(), "{fails:?}");
}
