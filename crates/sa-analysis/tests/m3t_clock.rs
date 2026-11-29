//! Tester M3: clock lines of the T-6 envelope and T-7 MFSK clock detectors (B-1), measured
//! with Measurement of Freq (C-3). SNR = in-band SNR (noise power inside the H band).

use sa_analysis::{OpKind, Operation};
use sa_core::{Samples, Selection, Signal, SignalParams};
use sa_dsp::{measure as dm, no_progress};

fn noisy(x: &Samples, sr: f64, band: (f64, f64), snr_db: f64, seed: u64) -> Samples {
    let full = match x {
        Samples::Real(_) => sr / 2.0,
        Samples::Complex(_) => sr,
    };
    sa_gen::add_awgn(x, snr_db - 10.0 * (full / (band.1 - band.0)).log10(), seed)
}

/// Line at `br` in the output of `op` on the H band: (freq, snr_db).
fn clock_line(op: OpKind, s: &Signal, band: (f64, f64), br: f64) -> (f64, f64) {
    let d = Operation::new(op)
        .apply(
            s,
            &Selection::default().with_freq(band.0, band.1),
            &SignalParams::default(),
            &no_progress,
        )
        .unwrap();
    let n = d.signal.info.len;
    let m = dm::line(
        &d.signal.samples,
        (0, n),
        s.info.sample_rate,
        (br * 0.98, br * 1.02),
        &no_progress,
    )
    .unwrap()
    .unwrap();
    (m.freq, m.snr_db)
}

fn linear(c: sa_gen::Constellation, br: f64, alpha: f64, snr: f64) -> (Signal, (f64, f64)) {
    let sr = 9600.0;
    let fc = 1800.0;
    let x = sa_gen::shaped(&sa_gen::ShapedParams {
        constellation: c,
        pulse: sa_gen::Pulse::rrc(alpha),
        sample_rate: sr,
        carrier: fc,
        baud: br,
        len: (4000.0 / br * sr) as usize,
        amp: 0.3,
        complex: false,
        seed: 3,
    });
    let h = 0.5 * (1.0 + alpha) * br * 1.05;
    let band = (fc - h, fc + h);
    (Signal::new(noisy(&x, sr, band, snr, 4), sr, "lin"), band)
}

fn mfsk(m: u32, br: f64, snr: f64) -> (Signal, (f64, f64)) {
    let sr = 8000.0;
    let fc = 2000.0;
    let x = sa_gen::fsk(&sa_gen::FskParams {
        sample_rate: sr,
        carrier: fc,
        shift: br,
        levels: m,
        baud: br,
        len: (4000.0 / br * sr) as usize,
        amp: 0.3,
        complex: false,
        seed: 5,
    });
    let h = 0.5 * f64::from(m - 1) * br + 0.75 * br;
    let band = (fc - h, fc + h);
    (Signal::new(noisy(&x, sr, band, snr, 6), sr, "mfsk"), band)
}

fn gmsk(bt: f64, br: f64, snr: f64, nsym: f64) -> (Signal, (f64, f64)) {
    let sr = 8000.0;
    let fc = 2000.0;
    let x = sa_gen::msk(&sa_gen::MskParams {
        sample_rate: sr,
        carrier: fc,
        baud: br,
        len: (nsym / br * sr) as usize,
        amp: 0.3,
        bt: Some(bt),
        complex: false,
        seed: 7,
    });
    let band = (fc - 0.75 * br, fc + 0.75 * br);
    (Signal::new(noisy(&x, sr, band, snr, 8), sr, "gmsk"), band)
}

#[test]
fn t6_envelope_line_at_br_for_qpsk_and_qam16() {
    use sa_gen::Constellation as C;
    for (name, c, br) in [("QPSK", C::Qpsk, 1200.0), ("QAM-16", C::Qam16, 2400.0)] {
        for snr in [10.0, 20.0] {
            let (s, band) = linear(c, br, 0.35, snr);
            let (f, snr_line) = clock_line(OpKind::Envelope, &s, band, br);
            let e = (f - br) / br;
            println!(
                "T-6 {name} RRC0.35 Br {br} SNR {snr} dB: line {f:.5} ({e:+.1e}), line SNR {snr_line:.1} dB"
            );
            assert!(e.abs() < 1e-4, "{name} {snr}: {f}");
            assert!(snr_line > 15.0, "{name} {snr}: {snr_line}");
        }
    }
}

#[test]
fn t7_mfsk_clock_line_for_mfsk_4_8_16_and_gmsk() {
    for m in [4, 8, 16] {
        let br = 100.0;
        let (s, band) = mfsk(m, br, 15.0);
        let (f, snr7) = clock_line(OpKind::MfskClock, &s, band, br);
        let (_, snr6) = clock_line(OpKind::Envelope, &s, band, br);
        println!(
            "MFSK-{m} Br {br} SNR 15 dB: T-7 line {f:.5} SNR {snr7:.1} dB; T-6 line SNR {snr6:.1} dB"
        );
        assert!(((f - br) / br).abs() < 1e-4, "MFSK-{m}: {f}");
        assert!(snr7 > 15.0, "MFSK-{m}: {snr7}");
        // Documented: constant-envelope MFSK shows no strong T-6 line.
        assert!(snr6 < snr7 - 10.0, "MFSK-{m}: T-6 {snr6} vs T-7 {snr7}");
    }
    for (bt, snr) in [(0.3, 20.0), (0.25, 20.0), (0.25, 10.0)] {
        let br = 1200.0;
        let (s, band) = gmsk(bt, br, snr, 12_000.0);
        let (f, snr7) = clock_line(OpKind::MfskClock, &s, band, br);
        println!("GMSK BT{bt} Br {br} SNR {snr} dB, 12000 sym: T-7 line {f:.5} SNR {snr7:.1} dB");
        assert!(((f - br) / br).abs() < 1e-4, "GMSK {bt} {snr}: {f}");
        assert!(snr7 > 10.0, "GMSK {bt} {snr}: {snr7}");
    }
}
