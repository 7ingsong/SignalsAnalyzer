//! D-30a: false candidates of the default period search over 100 period-free streams per
//! kind (random, 2× / 3× repeated, Markov, biased, 1.3 samples per symbol), release build.

mod d30_common;

#[test]
fn period_calibration_sweep() {
    let mut fails = Vec::new();
    for kind in d30_common::KINDS {
        let f = d30_common::false_candidates(kind, 1000, 100);
        println!("{kind}: {}/100 streams with a candidate {f:?}", f.len());
        // Measured: iid / Markov / biased / fractional ≤ 1, rep2 5, rep3 3.
        let limit = if kind.starts_with("rep") { 8 } else { 3 };
        if f.len() > limit {
            fails.push((kind, f.len()));
        }
    }
    assert!(fails.is_empty(), "{fails:?}");
}
