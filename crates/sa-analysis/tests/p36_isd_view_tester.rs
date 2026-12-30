//! Tester: P-36…P-39 (GitHub #25) — the live upper graph of PhasePlane
//! (`sa_analysis::isd_view`), golden and edge cases on sa-gen signals.
//!
//! * P-38 golden: the AM line at Br for BPSK / QPSK RRC at several rates and sample rates
//!   (8000, 11025, 48000), within one bin; a click near it gives BR within one bin.
//! * P-39 golden: the X^N line for N = 2 / 4 / 8 on BPSK / QPSK / 8-PSK (and M | N), carrier
//!   within df / N, real and I/Q input (negative I/Q carriers); the re-computed line lies
//!   within one bin of N·Carrier.
//! * P-39 aliasing at the documented limit: a carrier offset just inside Fs/(2N) is found, one
//!   just outside wraps to `fc − Fs/N`.
//! * P-36 / P-37 edges: Blocks 1 and 200, records shorter than 512, all-zero, NaN / Inf runs,
//!   a V range of a few samples, H markers limiting the band, the window stepping to the end.
//!
//! Run with `--nocapture` to see the measured errors.

use sa_analysis::isd_view::{
    self, AM_MIN_BINS, BLOCK_LEN, IsdViewParams, IsdViewSpectrum, MAX_BLOCKS, MIN_WINDOW, ViewMode,
};
use sa_core::{Complex32, Samples, Selection, Signal};
use sa_gen::Constellation;

#[allow(clippy::too_many_arguments)]
fn make(
    c: Constellation,
    sr: f64,
    carrier: f64,
    baud: f64,
    len: usize,
    complex: bool,
    snr: f64,
    seed: u64,
) -> Signal {
    let p = sa_gen::ShapedParams {
        constellation: c,
        pulse: sa_gen::Pulse::rrc(0.35),
        sample_rate: sr,
        carrier,
        baud,
        len,
        amp: 0.3,
        complex,
        seed,
    };
    Signal::new(
        sa_gen::add_awgn(&sa_gen::shaped(&p), snr, seed + 100),
        sr,
        "t",
    )
}

fn run(s: &Signal, sel: &Selection, p: IsdViewParams) -> IsdViewSpectrum {
    isd_view::compute(s, sel, &p, &sa_dsp::no_progress).expect("compute")
}

fn am(blocks: usize, start: usize) -> IsdViewParams {
    IsdViewParams {
        mode: ViewMode::Am,
        blocks,
        start,
        carrier: 0.0,
    }
}

fn xn(n: u32, carrier: f64, blocks: usize, start: usize) -> IsdViewParams {
    IsdViewParams {
        mode: ViewMode::Xn(n),
        blocks,
        start,
        carrier,
    }
}

/// The strongest bin between display frequencies `lo` and `hi`, refined like a click.
fn strongest(v: &IsdViewSpectrum, lo: f64, hi: f64) -> f64 {
    let off = v.axis_offset();
    let s = &v.spec;
    let k = (0..s.db.len())
        .filter(|&k| (lo..=hi).contains(&(s.freq(k) + off)))
        .filter(|&k| s.db[k].is_finite())
        .max_by(|&a, &b| s.db[a].total_cmp(&s.db[b]))
        .expect("bins in the range");
    isd_view::snap_peak(s, s.freq(k), s.df).unwrap() + off
}

// ------------------------------------------------------------------ P-38 golden (AM)

/// AM line at Br for BPSK / QPSK RRC at several Br and sample rates: the strongest line
/// above DC is within one bin of Br, and a click 0.6 % off snaps to it within one bin.
#[test]
fn p38_am_line_at_br_golden() {
    let cases: &[(f64, f64, f64)] = &[
        // (sample rate, carrier, Br)
        (8000.0, 1800.0, 600.0),
        (8000.0, 1800.0, 1200.0),
        (8000.0, 2000.0, 2400.0),
        (11025.0, 2500.0, 1000.0),
        (11025.0, 2700.0, 2400.0),
        (11025.0, 2800.0, 3000.0),
        (48000.0, 12000.0, 2400.0),
        (48000.0, 12000.0, 9600.0),
        (48000.0, 14000.0, 16000.0),
    ];
    let mut worst = 0.0f64;
    for &(sr, fc, br) in cases {
        for c in [Constellation::Bpsk, Constellation::Qpsk] {
            for snr in [25.0, 12.0] {
                // Enough samples for the default 30 blocks.
                let s = make(c, sr, fc, br, 30 * BLOCK_LEN + 4000, false, snr, 5);
                let v = run(&s, &Selection::default(), am(30, 0));
                let df = v.spec.df;
                // The clock line is the strongest one between 0.5 Br and the top.
                let line = strongest(&v, 0.5 * br, sr / 2.0 - df);
                let err = (line - br).abs();
                worst = worst.max(err / df);
                eprintln!(
                    "AM {c:?} sr {sr} Br {br} snr {snr}: line {line:.3} err {err:.3} Hz (df {df:.3})"
                );
                assert!(
                    err <= df,
                    "{c:?} sr {sr} Br {br} snr {snr}: line {line} df {df}"
                );
                // A click 0.6 % above the line, tolerance 1 % of Br (at least 10 bins).
                let got = v
                    .pick(br * 1.006, (0.01 * br).max(10.0 * df))
                    .expect("a BR");
                assert!(
                    (got - br).abs() <= df,
                    "{c:?} sr {sr} Br {br} snr {snr}: click gave {got} (df {df})"
                );
            }
        }
    }
    eprintln!("AM worst error {worst:.3} bins");
}

/// AM on I/Q input (complex baseband, negative carrier): the envelope does not depend on the
/// carrier, the line is at Br within one bin.
#[test]
fn p38_am_line_on_iq_input() {
    for (sr, fc, br) in [(8000.0, -700.0, 1200.0), (48000.0, -5000.0, 9600.0)] {
        let s = make(Constellation::Bpsk, sr, fc, br, 20_000, true, 20.0, 6);
        let v = run(&s, &Selection::default(), am(30, 0));
        let line = strongest(&v, 0.5 * br, sr / 2.0 - v.spec.df);
        eprintln!(
            "AM I/Q sr {sr} fc {fc} Br {br}: line {line:.3} (df {:.3})",
            v.spec.df
        );
        assert!((line - br).abs() <= v.spec.df, "line {line}");
        // AM spectrum is 0…Fs/2 also for I/Q input.
        assert!(v.spec.f0 >= 0.0, "f0 {}", v.spec.f0);
    }
}

/// AM: no BR from the DC bins (below AM_MIN_BINS), but a click at 3 bins or more is taken.
#[test]
fn p38_am_rejects_dc_leakage() {
    let s = make(
        Constellation::Bpsk,
        8000.0,
        1800.0,
        1200.0,
        20_000,
        false,
        25.0,
        7,
    );
    let v = run(&s, &Selection::default(), am(30, 0));
    let df = v.spec.df;
    for f in [0.0, 0.5 * df, df, 2.0 * df] {
        // Tolerance of one bin: the snapped line stays under 3 bins.
        let got = v.pick(f, df);
        assert!(
            got.is_none_or(|x| x >= AM_MIN_BINS * df),
            "click {f}: {got:?}"
        );
    }
    // The GitHub #25 repro: 1 px from the left edge at the default zoom (600 px over
    // 0…4000 Hz, ±5 px snap ≈ ±33 Hz): the strongest bin there is noise, no line.
    let px = 4000.0 / 600.0;
    for f in [px, 2.0 * px, 5.0 * px] {
        assert_eq!(v.pick(f, 5.0 * px), None, "click {f}");
    }
    assert_eq!(v.pick(0.0, 0.0), None);
    assert_eq!(v.pick(-100.0, 5.0), None, "a click left of the axis");
    assert!(v.pick(f64::INFINITY, 5.0).is_none());
}

// ----------------------------------------------------------------- P-39 golden (X^N)

/// X^N: N = 2 / 4 / 8 on BPSK / QPSK / 8-PSK (and M | N), real and I/Q input (negative
/// I/Q carriers), sample rates 8000 / 11025 / 48000: the click on the line gives the carrier
/// within df / N, and the graph re-computed at that carrier has its line within one bin of
/// N·Carrier.
#[test]
fn p39_xn_carrier_golden() {
    struct Case {
        c: Constellation,
        n: u32,
        sr: f64,
        fc: f64,
        br: f64,
        complex: bool,
    }
    let k = |c, n, sr, fc, br, complex| Case {
        c,
        n,
        sr,
        fc,
        br,
        complex,
    };
    use Constellation::{Bpsk, Psk8, Qpsk};
    let cases = [
        k(Bpsk, 2, 8000.0, 1830.0, 1200.0, false),
        k(Bpsk, 4, 8000.0, 1830.0, 1200.0, false),
        k(Qpsk, 4, 8000.0, 1790.0, 1200.0, false),
        k(Qpsk, 8, 8000.0, 1790.0, 600.0, false),
        k(Psk8, 8, 8000.0, 1805.0, 600.0, false),
        k(Bpsk, 2, 8000.0, -1230.0, 1200.0, true),
        k(Qpsk, 4, 8000.0, -310.0, 1200.0, true),
        k(Psk8, 8, 8000.0, -455.0, 600.0, true),
        k(Bpsk, 2, 11025.0, 2511.0, 2400.0, false),
        k(Qpsk, 4, 11025.0, 2511.0, 1000.0, false),
        k(Psk8, 8, 11025.0, -1001.0, 800.0, true),
        k(Bpsk, 2, 48000.0, 11_997.0, 9600.0, false),
        k(Qpsk, 4, 48000.0, -7_003.0, 4800.0, true),
        k(Psk8, 8, 48000.0, 12_345.0, 2400.0, false),
    ];
    let mut worst = 0.0f64;
    for c in &cases {
        for snr in [25.0, 15.0] {
            let s = make(c.c, c.sr, c.fc, c.br, 40_000, c.complex, snr, 21);
            let nf = f64::from(c.n);
            // Carrier guess 0.6·Fs/(2N)·0.3 off: well inside the alias-free range.
            let guess = c.fc - 0.3 * c.sr / (2.0 * nf);
            let v = run(&s, &Selection::default(), xn(c.n, guess, 30, 4000));
            let df = v.spec.df;
            let line = strongest(&v, nf * guess - c.sr / 2.0, nf * guess + c.sr / 2.0);
            assert!(
                (line - nf * c.fc).abs() <= df,
                "{:?} N={} sr {} fc {} iq {} snr {snr}: line {line} (want {}, df {df})",
                c.c,
                c.n,
                c.sr,
                c.fc,
                c.complex,
                nf * c.fc
            );
            // The click a few Hz right of the line.
            let carrier = v.pick(line + 3.0 * df, 8.0 * df).expect("a carrier");
            let err = (carrier - c.fc).abs();
            worst = worst.max(err / (df / nf));
            eprintln!(
                "X^{} {:?} sr {} fc {} iq {} snr {snr}: carrier {carrier:.4} err {err:.4} Hz (df/N {:.4})",
                c.n,
                c.c,
                c.sr,
                c.fc,
                c.complex,
                df / nf
            );
            assert!(
                err <= df / nf,
                "{:?} N={} sr {} fc {} iq {} snr {snr}: carrier {carrier} (df/N {})",
                c.c,
                c.n,
                c.sr,
                c.fc,
                c.complex,
                df / nf
            );
            // Re-computed at the new carrier: the line is under the centre.
            let v2 = run(&s, &Selection::default(), xn(c.n, carrier, 30, 4000));
            assert_eq!(v2.axis_offset(), nf * carrier);
            let centre = nf * carrier;
            let line2 = strongest(&v2, centre - c.sr / 2.0, centre + c.sr / 2.0);
            assert!(
                (line2 - centre).abs() <= v2.spec.df,
                "{:?} N={}: line {line2} not at the centre {centre}",
                c.c,
                c.n
            );
        }
    }
    eprintln!("X^N worst carrier error {worst:.3} × df/N");
}

/// P-39 aliasing at the documented limit: with the Carrier field `d` off the true carrier,
/// the line sits `N·d` from the centre. Just inside Fs/(2N) it is found at N·Fc; just
/// outside it wraps by Fs, so the click gives `Fc ∓ Fs/N`.
#[test]
fn p39_aliasing_at_fs_over_2n() {
    for (c, n, complex, fc) in [
        (Constellation::Bpsk, 2u32, false, 2000.0),
        (Constellation::Qpsk, 4, false, 2000.0),
        (Constellation::Qpsk, 4, true, -500.0),
        (Constellation::Bpsk, 2, true, 300.0),
    ] {
        let sr = 8000.0;
        let s = make(c, sr, fc, 300.0, 40_000, complex, 25.0, 31);
        let nf = f64::from(n);
        let limit = sr / (2.0 * nf);
        for sign in [1.0, -1.0] {
            // Inside: the guess is 0.93 of the limit off.
            let guess = fc - sign * 0.93 * limit;
            let v = run(&s, &Selection::default(), xn(n, guess, 40, 0));
            let df = v.spec.df;
            let line = strongest(&v, nf * guess - sr / 2.0, nf * guess + sr / 2.0);
            let got = v.value_at_peak(line);
            eprintln!(
                "alias {c:?} N={n} iq {complex} fc {fc} off {:+.0}: carrier {got:.3}",
                sign * 0.93 * limit
            );
            assert!(
                (got - fc).abs() <= df / nf,
                "{c:?} N={n} iq {complex}: inside, carrier {got} (fc {fc})"
            );
            // Outside: 1.07 of the limit off, the line wraps around.
            let guess = fc - sign * 1.07 * limit;
            let v = run(&s, &Selection::default(), xn(n, guess, 40, 0));
            let line = strongest(&v, nf * guess - sr / 2.0, nf * guess + sr / 2.0);
            let got = v.value_at_peak(line);
            let wrapped = fc - sign * sr / nf;
            eprintln!(
                "alias {c:?} N={n} iq {complex} fc {fc} off {:+.0}: carrier {got:.3} (wrapped {wrapped})",
                sign * 1.07 * limit
            );
            assert!(
                (got - wrapped).abs() <= df / nf,
                "{c:?} N={n} iq {complex}: outside, carrier {got}, expected the alias {wrapped}"
            );
        }
    }
}

/// A 1 MS/s I/Q record (extreme SR): the X^4 line of QPSK 100 kBd at −150 kHz.
#[test]
fn p39_high_sample_rate_iq() {
    let sr = 1.0e6;
    let s = make(
        Constellation::Qpsk,
        sr,
        -150_000.0,
        100_000.0,
        40_000,
        true,
        20.0,
        41,
    );
    let v = run(&s, &Selection::default(), xn(4, -149_000.0, 30, 0));
    let line = strongest(&v, -4.0 * 149_000.0 - sr / 2.0, -4.0 * 149_000.0 + sr / 2.0);
    let c = v.value_at_peak(line);
    eprintln!("1 MS/s: carrier {c:.3} (df/4 {:.3})", v.spec.df / 4.0);
    assert!((c + 150_000.0).abs() <= v.spec.df / 4.0, "carrier {c}");
    let v = run(&s, &Selection::default(), am(30, 0));
    let line = strongest(&v, 50_000.0, sr / 2.0 - v.spec.df);
    assert!((line - 100_000.0).abs() <= v.spec.df, "AM line {line}");
}

// --------------------------------------------------------------- P-36 / P-37 window

/// The df of the graph and the window length for Blocks 1, 30 and 200 (P-36: clamp 1…200).
#[test]
fn p36_blocks_limits_and_resolution() {
    let s = make(
        Constellation::Qpsk,
        8000.0,
        1800.0,
        1200.0,
        120_000,
        false,
        20.0,
        51,
    );
    for (blocks, len) in [
        (0usize, 512usize),
        (1, 512),
        (30, 15_360),
        (200, 102_400),
        (201, 102_400),
        (usize::MAX, 102_400),
    ] {
        for mode in [ViewMode::Am, ViewMode::Xn(4)] {
            let v = run(
                &s,
                &Selection::default(),
                IsdViewParams {
                    mode,
                    blocks,
                    start: 0,
                    carrier: 1800.0,
                },
            );
            assert_eq!(v.window, (0, len), "blocks {blocks} {mode:?}");
            assert!(v.spec.db.iter().all(|d| d.is_finite()));
            assert!(v.spec.df > 0.0 && v.spec.df.is_finite());
            // The bins get finer with more blocks.
            if blocks == 200 {
                assert!(v.spec.df < 0.5, "df {}", v.spec.df);
            }
        }
    }
    assert_eq!(MAX_BLOCKS, 200);
}

/// P-37: stepping the start through the record by a tenth of the window, to past its end:
/// the window never leaves the range, ends at the record end, and moves monotonically.
#[test]
fn p37_window_steps_to_the_end_of_the_record() {
    let len = 50_000usize;
    let s = make(
        Constellation::Bpsk,
        8000.0,
        1800.0,
        1200.0,
        len,
        false,
        20.0,
        61,
    );
    for sel in [
        Selection::default(),
        Selection::default().with_time(7_000, 33_333),
    ] {
        let range = isd_view::range_of(&sel, len);
        let mut prev = range.0;
        let mut start = 0usize;
        let mut last = None;
        while start < len + 5_000 {
            let v = run(&s, &sel, am(20, start));
            assert_eq!(v.range, range);
            assert!(
                v.window.0 >= range.0 && v.window.1 <= range.1,
                "{:?}",
                v.window
            );
            assert_eq!(
                v.window.1 - v.window.0,
                (20 * BLOCK_LEN).min(range.1 - range.0)
            );
            assert!(v.window.0 >= prev, "window went back: {:?}", v.window);
            prev = v.window.0;
            last = Some(v.window);
            start += 1024;
        }
        assert_eq!(
            last.unwrap().1,
            range.1,
            "the last window ends at the range end"
        );
    }
}

/// P-37 acceptance: a record whose two halves have different carriers (I/Q, negative and
/// positive): the X^4 line moves to the second carrier in the second half.
#[test]
fn p37_two_halves_iq() {
    let a = make(
        Constellation::Qpsk,
        8000.0,
        -900.0,
        1200.0,
        30_000,
        true,
        25.0,
        71,
    );
    let b = make(
        Constellation::Qpsk,
        8000.0,
        400.0,
        1200.0,
        30_000,
        true,
        25.0,
        72,
    );
    let mut v = a.samples.as_complex().unwrap().to_vec();
    v.extend_from_slice(b.samples.as_complex().unwrap());
    let s = Signal::new(Samples::Complex(v.into()), 8000.0, "t");
    // The field sits between them: both within Fs/(2N) = 1000 Hz.
    let at = |start| {
        let v = run(&s, &Selection::default(), xn(4, -250.0, 20, start));
        v.value_at_peak(strongest(&v, -1000.0 - 4000.0, -1000.0 + 4000.0))
    };
    let (c1, c2) = (at(0), at(45_000));
    eprintln!("two halves: {c1:.3} / {c2:.3}");
    assert!((c1 + 900.0).abs() < 0.5, "first {c1}");
    assert!((c2 - 400.0).abs() < 0.5, "second {c2}");
}

// ------------------------------------------------------------------------ edges

/// Records shorter than one block are analysed whole; at MIN_WINDOW it still works, below it
/// is refused with an error (no panic).
#[test]
fn p36_short_records() {
    let base = make(
        Constellation::Bpsk,
        8000.0,
        1800.0,
        1200.0,
        600,
        false,
        20.0,
        81,
    );
    let x = base.samples.as_real().unwrap();
    for len in [511usize, 300, 129, 100, MIN_WINDOW] {
        let s = Signal::new(Samples::Real(x[..len].to_vec().into()), 8000.0, "t");
        for mode in [ViewMode::Am, ViewMode::Xn(2)] {
            let v = run(
                &s,
                &Selection::default(),
                IsdViewParams {
                    mode,
                    blocks: 30,
                    start: 123,
                    carrier: 1800.0,
                },
            );
            assert_eq!(v.window, (0, len), "len {len}");
            assert!(
                v.spec.db.iter().all(|d| d.is_finite()),
                "len {len} {mode:?}"
            );
            let _ = v.pick(1200.0, 50.0);
        }
    }
    for len in [MIN_WINDOW - 1, 10, 1, 0] {
        let s = Signal::new(Samples::Real(x[..len].to_vec().into()), 8000.0, "t");
        assert!(
            isd_view::compute(&s, &Selection::default(), &am(30, 0), &sa_dsp::no_progress).is_err(),
            "len {len}"
        );
    }
    // Empty I/Q record.
    let s = Signal::new(Samples::Complex(Vec::new().into()), 8000.0, "t");
    assert!(
        isd_view::compute(
            &s,
            &Selection::default(),
            &xn(4, 0.0, 30, 0),
            &sa_dsp::no_progress
        )
        .is_err()
    );
}

/// A V range of a few samples is refused; one of 100 samples is analysed whole.
#[test]
fn p36_tiny_v_range() {
    let s = make(
        Constellation::Bpsk,
        8000.0,
        1800.0,
        1200.0,
        20_000,
        false,
        20.0,
        82,
    );
    let sel = Selection::default().with_time(10_000, 10_005);
    for p in [am(30, 0), xn(2, 1800.0, 30, 0)] {
        let r = isd_view::compute(&s, &sel, &p, &sa_dsp::no_progress);
        assert!(r.is_err(), "{p:?}: {r:?}");
    }
    let sel = Selection::default().with_time(10_000, 10_100);
    let v = run(&s, &sel, xn(2, 1800.0, 30, 0));
    assert_eq!((v.range, v.window), ((10_000, 10_100), (10_000, 10_100)));
    // A V range beyond the record falls back to the whole record.
    let sel = Selection::default().with_time(30_000, 40_000);
    let v = run(&s, &sel, am(1, 0));
    assert_eq!(v.range, (0, 20_000));
}

/// An all-zero record: finite spectrum in both modes (no NaN from 0/0 in x^N normalization);
/// a flat spectrum has no line: a click gives nothing, and there is no strongest line.
#[test]
fn p36_all_zero_record() {
    for complex in [false, true] {
        let s = if complex {
            Signal::new(
                Samples::Complex(vec![Complex32::new(0.0, 0.0); 20_000].into()),
                8000.0,
                "t",
            )
        } else {
            Signal::new(Samples::Real(vec![0.0f32; 20_000].into()), 8000.0, "t")
        };
        for p in [am(30, 0), xn(4, 1000.0, 30, 0), xn(8, -1000.0, 1, 0)] {
            let v = run(&s, &Selection::default(), p);
            assert!(
                v.spec.db.iter().all(|d| d.is_finite()),
                "{p:?} iq {complex}"
            );
            for f in [0.0, 500.0, 1200.0, 4000.0, -3000.0] {
                let off = v.axis_offset();
                assert_eq!(v.pick(f + off, 20.0), None, "{p:?} iq {complex} click {f}");
            }
            assert_eq!(v.strongest(), None, "{p:?} iq {complex}");
        }
    }
}

/// NaN / ±Inf runs (dropouts) count as 0: the spectrum is finite and the lines still found.
#[test]
fn p36_nan_and_inf_runs() {
    let s = make(
        Constellation::Qpsk,
        8000.0,
        1790.0,
        1200.0,
        40_000,
        false,
        25.0,
        91,
    );
    let mut x = s.samples.as_real().unwrap().to_vec();
    for v in &mut x[3_000..3_400] {
        *v = f32::NAN;
    }
    for v in &mut x[9_000..9_050] {
        *v = f32::INFINITY;
    }
    x[12_000] = f32::NEG_INFINITY;
    let s = Signal::new(Samples::Real(x.into()), 8000.0, "t");
    let v = run(&s, &Selection::default(), xn(4, 1770.0, 30, 0));
    assert!(v.spec.db.iter().all(|d| d.is_finite()));
    let c = v.value_at_peak(strongest(&v, 4.0 * 1770.0 - 4000.0, 4.0 * 1770.0 + 4000.0));
    assert!((c - 1790.0).abs() <= v.spec.df / 4.0, "carrier {c}");
    let v = run(&s, &Selection::default(), am(30, 0));
    assert!(v.spec.db.iter().all(|d| d.is_finite()));
    let br = strongest(&v, 600.0, 3900.0);
    assert!((br - 1200.0).abs() <= v.spec.df, "BR {br}");
    // I/Q with NaN in one component only.
    let s = make(
        Constellation::Bpsk,
        8000.0,
        -600.0,
        1200.0,
        30_000,
        true,
        25.0,
        92,
    );
    let mut z = s.samples.as_complex().unwrap().to_vec();
    for v in &mut z[1_000..1_300] {
        v.im = f32::NAN;
    }
    let s = Signal::new(Samples::Complex(z.into()), 8000.0, "t");
    let v = run(&s, &Selection::default(), xn(2, -580.0, 30, 0));
    assert!(v.spec.db.iter().all(|d| d.is_finite()));
    let c = v.value_at_peak(strongest(&v, -1160.0 - 4000.0, -1160.0 + 4000.0));
    assert!((c + 600.0).abs() <= v.spec.df / 2.0, "I/Q carrier {c}");
}

/// H markers limit the band: two BPSK signals (1000 Hz and 2700 Hz, real); the band around
/// each one gives its own carrier, and a band elsewhere leaves no line at either.
#[test]
fn p36_h_band_limits_the_graph() {
    let a = make(
        Constellation::Bpsk,
        8000.0,
        1000.0,
        300.0,
        40_000,
        false,
        30.0,
        101,
    );
    let b = make(
        Constellation::Bpsk,
        8000.0,
        2700.0,
        300.0,
        40_000,
        false,
        30.0,
        102,
    );
    let x: Vec<f32> = a
        .samples
        .as_real()
        .unwrap()
        .iter()
        .zip(b.samples.as_real().unwrap())
        .map(|(p, q)| p + q)
        .collect();
    let s = Signal::new(Samples::Real(x.into()), 8000.0, "t");
    let pick = |band: (f64, f64), guess: f64| {
        let sel = Selection::default().with_freq(band.0, band.1);
        let v = run(&s, &sel, xn(2, guess, 30, 0));
        let line = strongest(&v, 2.0 * guess - 1500.0, 2.0 * guess + 1500.0);
        (v.value_at_peak(line), v)
    };
    let (c, v) = pick((700.0, 1300.0), 1100.0);
    assert!((c - 1000.0).abs() <= v.spec.df / 2.0, "low band {c}");
    let (c, v) = pick((2400.0, 3000.0), 2600.0);
    assert!((c - 2700.0).abs() <= v.spec.df / 2.0, "high band {c}");
    // The low-band graph has nothing at the other signal's line (5400 Hz).
    let sel = Selection::default().with_freq(700.0, 1300.0);
    let v = run(&s, &sel, xn(2, 1000.0, 30, 0));
    let at = |f: f64| v.spec.level_at(f - v.axis_offset()).unwrap();
    assert!(at(2000.0) > at(5400.0) + 20.0, "band leak");
    // An empty band (between the signals): no strong line at either carrier.
    let sel = Selection::default().with_freq(1600.0, 2100.0);
    let empty = run(&s, &sel, xn(2, 1000.0, 30, 0));
    let full = run(&s, &Selection::default(), xn(2, 1000.0, 30, 0));
    let l = |v: &IsdViewSpectrum| v.spec.level_at(0.0).unwrap();
    assert!(l(&full) > l(&empty) + 20.0, "{} vs {}", l(&full), l(&empty));
    // I/Q: a band given across the negative frequencies.
    let iq = make(
        Constellation::Qpsk,
        8000.0,
        -1500.0,
        600.0,
        40_000,
        true,
        30.0,
        103,
    );
    let sel = Selection::default().with_freq(-2000.0, -1000.0);
    let v = run(&iq, &sel, xn(4, -1480.0, 30, 0));
    let c = v.value_at_peak(strongest(&v, -5920.0 - 4000.0, -5920.0 + 4000.0));
    assert!((c + 1500.0).abs() <= v.spec.df / 4.0, "I/Q band {c}");
}

/// Cancellation mid-job: a Break after the first progress report.
#[test]
fn p36_cancel_mid_job() {
    let s = make(
        Constellation::Bpsk,
        8000.0,
        1800.0,
        1200.0,
        120_000,
        false,
        20.0,
        111,
    );
    let calls = std::sync::atomic::AtomicU32::new(0);
    let stop = |_: f32| {
        if calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) >= 2 {
            std::ops::ControlFlow::Break(())
        } else {
            std::ops::ControlFlow::Continue(())
        }
    };
    let r = isd_view::compute(&s, &Selection::default(), &am(200, 0), &stop);
    assert_eq!(r, Err(sa_analysis::ops::OpError::Cancelled));
}
