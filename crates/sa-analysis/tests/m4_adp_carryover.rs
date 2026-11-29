//! M3 review carry-over (B-2): the tone-grid confidence cap uses every significant line, and
//! the harmonic descent resolves a noiseless MFSK-16 comb to Br (also from harmonics above
//! `MAX_FAMILY_DIVISOR · Br`).

use sa_analysis::measure::{AdpParams, TONE_GRID_CONFIDENCE, adp};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;

/// Two unmodulated tones, the second with only 6 % of the power (below the 10 % removal
/// rule): their 300 Hz beat must not be reported as a confident Br.
#[test]
fn two_tones_beat_is_not_a_confident_br() {
    let sr = 8000.0;
    let x = sa_gen::multitone(sr, 80_000, &[(1500.0, 0.3, 0.0), (1800.0, 0.075, 0.4)]);
    let x = sa_gen::add_awgn(&x, 30.0, 3);
    let s = Signal::new(x, sr, "tones");
    let sel = Selection::default().with_freq(1000.0, 2600.0);
    let r = adp(&s, &sel, &AdpParams::default(), &no_progress).unwrap();
    assert!(
        r.best.is_none() || r.confidence <= TONE_GRID_CONFIDENCE,
        "{r:?}"
    );
}

/// Noiseless MFSK-16, shift = Br = 15.625 Bd, 20 s, H 1600–2000 Hz: the cases that used to
/// stop at 2·Br or 3·Br (conf 0.50).
#[test]
fn noiseless_mfsk16_slow_resolves_to_br() {
    let sr = 8000.0;
    for (carrier, seed) in [(1800.0, 1), (1800.0, 6), (1790.0, 5), (1800.0, 5)] {
        let x = sa_gen::fsk(&sa_gen::FskParams {
            sample_rate: sr,
            carrier,
            shift: 15.625,
            levels: 16,
            baud: 15.625,
            len: (20.0 * sr) as usize,
            amp: 0.3,
            complex: false,
            seed,
        });
        let s = Signal::new(x, sr, "mfsk16");
        let sel = Selection::default().with_freq(1600.0, 2000.0);
        let r = adp(&s, &sel, &AdpParams::default(), &no_progress).unwrap();
        let b = r.best.expect("a candidate");
        assert!(
            ((b.br - 15.625) / 15.625).abs() < 1e-4,
            "fc {carrier} seed {seed}: {r:?}"
        );
        assert!(r.confidence >= 0.5, "fc {carrier} seed {seed}: {r:?}");
    }
}
