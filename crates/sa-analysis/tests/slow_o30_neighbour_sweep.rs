//! O-30 / O-31 neighbour-band sweep (release, `scripts/test.sh slow`): the HF-modem-like
//! block (73 channels, bins 9…81) with band noise without its CP beside it, 10 seeds each,
//! at 20 and 10 dB SNR (≈ 1500 records):
//!
//! * flat bands above (bins 82…94), below (2…8), on both sides: −6 / −4 dB exactly the block;
//!   −1…+9 dB no channel of the block lost, each band wholly in or wholly out;
//! * the block's outer 4 channels rolled off by 0 / 2 / 3 dB on each side, bands on both sides
//!   flat or ramped (outer bins −6 / −3 dB) at 0 / +3.5 / +6 / +9 dB (+12 dB at 20 dB SNR):
//!   no channel lost (a ramp bin may be counted); −6 dB: exactly the block;
//! * +6 / +9 dB after a gap of 1…3 empty bins (above, below) and 3 bins wide: no channel lost
//!   (the band is counted with its leakage-lifted skirt bins).
//!
//! (+12 dB at 10 dB SNR is left out: there the clean level split fails and channels are lost
//! whatever this rule does, as before it.) `m6t_cpless_blocks_neighbour.rs` runs a few seeds.

mod m6t_neighbour_common;

use m6t_neighbour_common::{Expect, SIDES, Side, sweep};

#[test]
fn neighbour_sweep_ten_seeds() {
    let seeds: Vec<u64> = (1..=10).collect();
    let both = [20.0, 10.0];
    let mut fails = sweep(
        &SIDES,
        &[-6.0, -4.0],
        &[0.0],
        &[false],
        &both,
        &seeds,
        Expect::Out,
    );
    fails.extend(sweep(
        &SIDES,
        &[-1.0, 0.0, 1.0, 2.0, 3.5, 6.0, 9.0],
        &[0.0],
        &[false],
        &both,
        &seeds,
        Expect::Whole,
    ));
    let roll = [0.0, 2.0, 3.0];
    let sides = [Side::Both];
    fails.extend(sweep(
        &sides,
        &[0.0, 3.5, 6.0, 9.0],
        &roll,
        &[false, true],
        &both,
        &seeds,
        Expect::Keep,
    ));
    fails.extend(sweep(
        &sides,
        &[12.0],
        &roll,
        &[false, true],
        &[20.0],
        &seeds,
        Expect::Keep,
    ));
    fails.extend(sweep(
        &sides,
        &[-6.0],
        &roll,
        &[false, true],
        &both,
        &seeds,
        Expect::Out,
    ));
    let others = [
        Side::GapAbove(1),
        Side::GapAbove(2),
        Side::GapAbove(3),
        Side::GapBelow(1),
        Side::GapBelow(2),
        Side::GapBelow(3),
        Side::NarrowAbove,
        Side::NarrowBelow,
    ];
    fails.extend(sweep(
        &others,
        &[6.0, 9.0],
        &[0.0],
        &[false],
        &both,
        &seeds,
        Expect::Keep,
    ));
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}
