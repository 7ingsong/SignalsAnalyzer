//! P-13 sweep (release, `scripts/test.sh slow`): Slow without the equalizer on 8-PSK
//! (2400 Bd, 40 s) through the fading two-path channel of `ht_common` (echo 0.25 at 1 ms,
//! 0.5 Hz Doppler) over 11 seeds (1…3 of `p13_clock_track.rs`, 101…108) × Es/N0 12 / 16 /
//! 20 dB.
//!
//! P-13 changes only the shown BR (a running mean of the strobe period after the clock's
//! acquisition); the loops are those of 0.14.0 (7135963). A draft that narrowed Slow's clock
//! integral gain without the equalizer slipped for good on seed 102 at 20 dB (36 strobes
//! lost, BR running to 2398.55) and moved the BR by up to 1.5 Bd. Checked per run:
//!
//! - strobes lost (`40·Br` minus the demodulated symbols) within 2 of 0.14.0's, MER at least
//!   0.14.0's − 0.5 dB ([`OLD`], measured with this channel on 0.14.0's tree; equal now);
//! - the shown BR within [`DEV_MAX`] Bd of the truth from 10 s on (measured up to 0.395;
//!   0.14.0 showed the loop's integrator, 0.81…1.50 Bd).

mod ht_common;

use ht_common::{Case, Mod, build, demod, params};
use sa_analysis::phaseplane::PllSpeed;

const BR: f64 = 2400.0;

/// Largest distance of the shown BR from the truth from 10 s on, Bd.
const DEV_MAX: f64 = 0.45;

/// 0.14.0 (Slow, no equalizer): `(Es/N0, seed, MER dB, strobes lost)`.
const OLD: [(f64, u64, f64, i64); 33] = [
    (12.0, 1, 4.24, 1),
    (12.0, 2, 2.54, -9),
    (12.0, 3, 3.37, -1),
    (12.0, 101, 2.23, 1),
    (12.0, 102, 3.98, 4),
    (12.0, 103, 3.07, 0),
    (12.0, 104, 3.58, -3),
    (12.0, 105, 3.25, 3),
    (12.0, 106, 2.90, 3),
    (12.0, 107, 3.77, 2),
    (12.0, 108, 3.91, -2),
    (16.0, 1, 4.99, 2),
    (16.0, 2, 3.33, -5),
    (16.0, 3, 4.07, -1),
    (16.0, 101, 2.94, 3),
    (16.0, 102, 4.78, 5),
    (16.0, 103, 3.85, 0),
    (16.0, 104, 4.55, 4),
    (16.0, 105, 3.90, 5),
    (16.0, 106, 3.53, 3),
    (16.0, 107, 4.71, 2),
    (16.0, 108, 4.79, -1),
    (20.0, 1, 5.35, 2),
    (20.0, 2, 3.66, -5),
    (20.0, 3, 4.27, -1),
    (20.0, 101, 3.28, 3),
    (20.0, 102, 5.26, 5),
    (20.0, 103, 4.00, -2),
    (20.0, 104, 4.84, -2),
    (20.0, 105, 4.27, 5),
    (20.0, 106, 3.83, 7),
    (20.0, 107, 5.15, 2),
    (20.0, 108, 5.16, -2),
];

#[test]
fn slow_without_eq_over_fading_seeds() {
    let mut fails = Vec::new();
    println!("Es/N0 seed   MER (0.14.0)  lost (0.14.0)  |BR - truth| from 10 s, 20 s");
    for (esn0, seed, old_mer, old_lost) in OLD {
        let c = Case {
            echo: 0.25,
            fd: 0.5,
            ..Case::new(Mod::Psk8, BR, esn0, 40.0, seed)
        };
        let s = build(&c);
        let mut p = params(Mod::Psk8, PllSpeed::Slow, c.fc, BR);
        p.eq.enabled = false;
        let r = demod(&s, &p);
        let run = &r.track[..r.track.len() - 1];
        let dev = |from: usize| {
            run.iter()
                .filter(|t| t.symbol >= from)
                .map(|t| (t.br - BR).abs())
                .fold(0.0f64, f64::max)
        };
        let (d10, d20) = (dev((10.0 * BR) as usize), dev((20.0 * BR) as usize));
        let lost = (40.0 * BR) as i64 - r.symbols.len() as i64;
        let mer = r.stats.mer_db;
        println!(
            "{esn0:4} {seed:4}   {mer:5.2} ({old_mer:5.2})   {lost:3} ({old_lost:3})   \
             {d10:.3} {d20:.3}"
        );
        if (lost - old_lost).abs() > 2 || mer < old_mer - 0.5 || d10 > DEV_MAX {
            fails.push(format!(
                "{esn0} dB seed {seed}: MER {mer:.2} (0.14.0 {old_mer}), lost {lost} (0.14.0 \
                 {old_lost}), BR dev {d10:.3} / {d20:.3}"
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
