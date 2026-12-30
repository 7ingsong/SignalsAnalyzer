//! D-30a: the period search calibrates its significance on the data, so oversampled
//! (2× / 3× repeated bits, 1.3 samples per symbol) and correlated (Markov) streams without a
//! period give no candidate; a few streams per kind (the 100-stream sweep is in
//! `slow_d30_period_calibration.rs`).

mod d30_common;

#[test]
fn correlated_streams_no_period() {
    let mut fails = Vec::new();
    for kind in d30_common::KINDS {
        let f = d30_common::false_candidates(kind, 1000, 4);
        println!("{kind}: {f:?}");
        if !f.is_empty() {
            fails.push((kind, f));
        }
    }
    assert!(fails.is_empty(), "{fails:?}");
}
