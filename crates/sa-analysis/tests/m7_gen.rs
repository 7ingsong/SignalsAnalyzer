//! M7 GEN-1 golden tests: signals made by the Signal Generator settings (`sa_gen::GenSpec`,
//! the dialog / `sa gen`) are measured back by our own analysis — ADP Br, the X^N carrier,
//! Measurement of Freq, AOF tones, Find CT / OFDM ADP — within the requirement tolerances.

use sa_analysis::fsk::aof;
use sa_analysis::involution::{self, HarmonicsParams};
use sa_analysis::measure::{self, AdpParams};
use sa_analysis::ofdm::{self, CtParams, OfdmAdpParams};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{GenKind, GenSpec, OfdmModulation, PulseKind, generate};

fn signal(s: &GenSpec) -> Signal {
    let g = generate(s, &sa_gen::no_progress).unwrap();
    Signal::new(g.samples, g.sample_rate, s.title())
}

fn linear(kind: GenKind, order: u32, complex: bool, freq: f64) -> GenSpec {
    let mut s = GenSpec::dialog_default();
    s.kind = kind;
    s.order = Some(order);
    s.complex = complex;
    s.freq = freq;
    s.baud = 1200.0;
    s.dur = 8.0;
    s.snr = Some(30.0);
    s
}

/// Br by ADP within 0.01 % (B-5) on the band `lo…hi`.
fn assert_adp(sig: &Signal, band: (f64, f64), br: f64, what: &str) {
    let sel = Selection::default().with_freq(band.0, band.1);
    let r = measure::adp(sig, &sel, &AdpParams::default(), &no_progress).unwrap();
    let got = r.best.as_ref().map(|c| c.br).unwrap_or(f64::NAN);
    assert!(
        (got - br).abs() / br < 1e-4,
        "{what}: ADP Br {got} vs {br} ({:?})",
        r.best
    );
}

/// Carrier by the X^N line within 0.05 Hz.
fn assert_xn_carrier(sig: &Signal, band: (f64, f64), n: u32, fc: f64, what: &str) {
    let sel = Selection::default().with_freq(band.0, band.1);
    let p = HarmonicsParams {
        n,
        ..HarmonicsParams::default()
    };
    let r = involution::harmonics(sig, &sel, &p, &no_progress).unwrap();
    let l = r.line.unwrap_or_else(|| panic!("{what}: no X^{n} line"));
    assert!(
        (l.carrier - fc).abs() < 0.05,
        "{what}: X^{n} carrier {} vs {fc}",
        l.carrier
    );
}

#[test]
fn psk_n_br_and_carrier() {
    for (order, complex, fc) in [
        (2, false, 1800.0),
        (4, false, 1800.0),
        (8, true, 250.5),
        (4, true, -700.25),
    ] {
        let s = linear(GenKind::Psk, order, complex, fc);
        let sig = signal(&s);
        // The occupied band (1 + α)·Br/2 of RRC 0.35.
        let half = 0.5 * 1.35 * s.baud;
        let band = (fc - half, fc + half);
        let what = format!("{} {}", s.title(), if complex { "I/Q" } else { "real" });
        assert_adp(&sig, band, s.baud, &what);
        assert_xn_carrier(&sig, band, order, fc, &what);
    }
}

#[test]
fn psk16_and_qam_carrier_and_br() {
    // PSK-16 (new order): X^16 line at 30 dB SNR.
    let mut s = linear(GenKind::Psk, 16, true, 300.0);
    s.snr = Some(40.0);
    let sig = signal(&s);
    let band = (300.0 - 850.0, 300.0 + 850.0);
    assert_adp(&sig, band, 1200.0, "PSK-16");
    assert_xn_carrier(&sig, band, 16, 300.0, "PSK-16");
    // QAM-16/32/64: X^4 line, ADP Br.
    for order in [16, 32, 64] {
        let s = linear(GenKind::Qam, order, false, 2000.0);
        let sig = signal(&s);
        let band = (2000.0 - 850.0, 2000.0 + 850.0);
        let what = s.title();
        assert_adp(&sig, band, 1200.0, &what);
        assert_xn_carrier(&sig, band, 4, 2000.0, &what);
    }
}

#[test]
fn msk_gmsk_gfsk_br() {
    for kind in [GenKind::Msk, GenKind::Gmsk, GenKind::Gfsk] {
        let mut s = GenSpec::dialog_default();
        s.kind = kind;
        s.freq = 1900.0;
        s.baud = 1000.0;
        s.dur = 8.0;
        s.snr = Some(30.0);
        let sig = signal(&s);
        assert_adp(&sig, (900.0, 2900.0), 1000.0, &s.title());
    }
}

#[test]
fn mfsk_tones_by_aof_and_br_by_adp() {
    for (levels, shift, br) in [(2u32, 850.0, 100.0), (8, 125.0, 62.5), (16, 62.5, 31.25)] {
        let mut s = GenSpec::dialog_default();
        s.kind = GenKind::Fsk;
        s.freq = 1500.0;
        s.levels = levels;
        s.shift = shift;
        s.baud = br;
        s.dur = 12.0;
        s.snr = Some(25.0);
        let sig = signal(&s);
        let span = f64::from(levels - 1) * shift / 2.0;
        let (lo, hi) = (1500.0 - span - shift, 1500.0 + span + shift);
        let n = sig.info.len;
        let sel = Selection::default()
            .with_freq(lo, hi)
            .with_time(n / 20, n - n / 20);
        let r = aof::aof(
            &sig,
            &sel,
            &aof::default_params(s.sr, Some(br)),
            &no_progress,
        )
        .unwrap();
        let what = s.title();
        assert_eq!(
            r.tones.tones.len(),
            levels as usize,
            "{what}: {:?}",
            r.tones
        );
        let sp = r.tones.spacing.unwrap();
        assert!((sp - shift).abs() < 0.01 * shift, "{what}: spacing {sp}");
        for (k, f) in r.tones.tones.iter().enumerate() {
            let want = 1500.0 - span + k as f64 * shift;
            assert!(
                (f - want).abs() < 0.02 * shift,
                "{what}: tone {k} {f} vs {want}"
            );
        }
        if levels == 2 {
            assert_adp(&sig, (lo, hi), br, &what);
        }
    }
}

#[test]
fn tone_frequency_and_added_tones() {
    let mut s = GenSpec::dialog_default();
    s.kind = GenKind::Tone;
    s.freq = 1234.567;
    s.dur = 4.0;
    s.snr = Some(20.0);
    let sig = signal(&s);
    let m = measure::measure_freq(&sig, &Selection::default(), &no_progress).unwrap();
    assert!((m.line.freq - 1234.567).abs() < 0.01, "{:?}", m.line);
    // A tone added on top of PSK is measurable in its band.
    let mut s = linear(GenKind::Psk, 2, false, 1800.0);
    s.pulse = PulseKind::Rrc;
    s.add_tone = vec![(3500.25, 0.2)];
    let sig = signal(&s);
    let sel = Selection::default().with_freq(3300.0, 3700.0);
    let m = measure::measure_freq(&sig, &sel, &no_progress).unwrap();
    assert!((m.line.freq - 3500.25).abs() < 0.01, "{:?}", m.line);
}

#[test]
fn ofdm_custom_ct_and_br() {
    // Custom OFDM: 24 QPSK channels, LU 64 / LG 16 at Fd = 6400 (spacing 100 Hz, Br 80 Bd),
    // 2 pilots, recorded at 8000 Hz with a 7.5 Hz offset.
    let mut s = GenSpec::dialog_default();
    s.kind = GenKind::Ofdm;
    s.sr = 8000.0;
    s.dur = 10.0;
    s.snr = Some(30.0);
    s.amp = 0.3;
    s.ofdm.channels = Some(24);
    s.ofdm.lu = Some(64);
    s.ofdm.lg = Some(16);
    s.ofdm.fd = Some(6400.0);
    s.ofdm.first_bin = Some(6);
    s.ofdm.modulation = Some(OfdmModulation::Qpsk);
    s.ofdm.pilots = Some(vec![3, 20]);
    s.ofdm.pilot_boost = Some(1.4);
    s.ofdm.sync_every = Some(0);
    s.ofdm.offset = 7.5;
    let p = s.ofdm_params().unwrap();
    assert!((p.shift() - 100.0).abs() < 1e-12 && (p.br() - 80.0).abs() < 1e-12);
    let sig = signal(&s);
    let pr = ofdm::prepare(&sig, &Selection::default(), &no_progress).unwrap();
    let ct = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &no_progress).unwrap();
    let c = ct.candidates[0];
    // At 8000 Hz: LU = 64·8000/6400 = 80, LG = 20, LS = 100.
    assert!(
        (79..=81).contains(&c.lu) && (99..=101).contains(&c.ls),
        "{c:?}"
    );
    assert!((c.k - 0.25).abs() < 0.02, "{c:?}");
    let mut ap = OfdmAdpParams::new(c.lu, c.lg);
    ap.ls = Some(c.ls as f64);
    ap.band = pr.band;
    let a = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &ap, &no_progress).unwrap();
    assert!((a.br - 80.0).abs() / 80.0 < 1e-5, "Br {}", a.br);
    assert!((a.shift - 100.0).abs() < 0.05, "Shift {}", a.shift);
}
