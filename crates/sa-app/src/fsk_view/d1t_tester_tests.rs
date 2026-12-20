//! Tester D-1 / D-2 in the FSK dem window (headless `FskWin::ui`): a phase-detector output of
//! an I/Q record at about 2 samples per symbol (Br just above Fd/2) is demodulated (the limit
//! is 0.6·Fd); exactly 0.6·Fd runs, 0.6·Fd + ε shows "Br … Bd is above 0.6 × the sample rate:
//! resample up first" in the window with no result; a demodulation stopped during its (upsampled)
//! timing leaves no result of the stopped run — neither on the first run nor after a Br edit;
//! the RRC input filter at a Br near 0.6·Fd runs and the dem decides on its output.

use super::*;
use crate::ui_kit::harness::Harness;
use std::time::{Duration, Instant};

const SR: f64 = 9600.0;

/// CP-FSK-2 h 1 (tones ±Br/2), I/Q, `n_sym` random symbols at `sps` samples per symbol,
/// through the phase detector at the same rate (op registry, no LPF). Returns the output, its
/// parameters, the true Br and the symbols.
fn pd_2sps(sps: f64, n_sym: usize, seed: u64) -> (Signal, SignalParams, f64, Vec<u32>) {
    let br = SR / sps;
    let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let symbols: Vec<u32> = (0..n_sym)
        .map(|_| {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            (st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 63) as u32
        })
        .collect();
    let dev: Vec<f64> = symbols
        .iter()
        .map(|&s| if s == 1 { br / 2.0 } else { -br / 2.0 })
        .collect();
    let x = sa_gen::fm_symbols(
        &sa_gen::FmParams {
            sample_rate: SR,
            carrier: 0.0,
            baud: br,
            len: (n_sym as f64 * sps) as usize,
            amp: 0.5,
            pulse: sa_gen::FreqPulse::Rect,
            complex: true,
        },
        &dev,
    );
    let sig = Signal::new(x, SR, "iq");
    let mut op = sa_analysis::ops::Operation::new(sa_analysis::ops::OpKind::PhaseDetector);
    op.params.lpf = Some(false);
    let b = 0.49 * SR;
    let d = op
        .apply(
            &sig,
            &Selection::default().with_freq(-b, b),
            &SignalParams::default(),
            &sa_dsp::no_progress,
        )
        .expect("phase detector");
    (d.signal, d.params, br, symbols)
}

fn win(sig: &Signal, params: &SignalParams, br: f64) -> FskWin {
    let mut w = FskWin::new(
        1,
        DocId(1),
        "pd",
        sig.clone(),
        Selection::default(),
        params,
        &Shared::default(),
        2,
        Some((-br / 2.0, br / 2.0)),
    );
    w.params.br = br;
    w
}

fn frame(h: &mut Harness, w: &mut FskWin) {
    let (sp, sel) = (SignalParams::default(), Selection::default());
    h.frame(Vec::new(), &mut |ui| {
        w.ui(ui, &sp, &sel);
    });
}

fn settle(h: &mut Harness, w: &mut FskWin) {
    let t0 = Instant::now();
    loop {
        frame(h, w);
        if w.is_settled() {
            return;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(120),
            "window did not settle"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Symbols right at their instants (symbol `floor(t/sps)`), against the number of instants.
fn match_rate(r: &FskDemodResult, br: f64, truth: &[u32]) -> f64 {
    let sps = SR / br;
    let ok = r
        .instants
        .iter()
        .zip(&r.symbols)
        .filter(|&(&t, &s)| truth.get((t / sps).floor() as usize) == Some(&s))
        .count();
    ok as f64 / r.instants.len().max(1) as f64
}

/// The window demodulates at 2.00001 and 1.7 samples per symbol (auto phase), tracks the true
/// Br, locked, decisions right; 0.6·Fd exactly runs, 0.6·Fd + ε shows the refusal with no
/// result (also through the screenshot-mode key `br`), and a valid Br afterwards clears it.
#[test]
fn window_br_limit_and_two_sps() {
    let mut h = Harness::new();
    for sps in [2.000_01, 1.7] {
        let (s, p, br, truth) = pd_2sps(sps, 3000, 7);
        let mut w = win(&s, &p, br * 1.0005);
        // The Br tracking (Track) finds the true Br.
        w.set_track(true);
        settle(&mut h, &mut w);
        assert!(w.error.is_none(), "sps {sps}: {:?}", w.error);
        let r = w.result.clone().expect("a result");
        let m = match_rate(&r, br, &truth);
        eprintln!(
            "window sps {sps}: tracked {:.4} (true {br:.4}), locked {}, {} symbols, match {m:.5}",
            r.timing.br_tracked,
            r.timing.locked,
            r.symbols.len()
        );
        assert!(r.timing.locked, "sps {sps}");
        assert!(((r.timing.br_tracked - br) / br).abs() < 1e-4, "sps {sps}");
        assert!(m >= 0.999, "sps {sps}: {m}");
    }
    let (s, p, _, _) = pd_2sps(1.7, 2000, 8);
    let mut w = win(&s, &p, 0.6 * SR);
    settle(&mut h, &mut w);
    assert!(w.error.is_none(), "0.6·Fd: {:?}", w.error);
    assert!(w.result.is_some(), "0.6·Fd: no result");
    // + ε (typed: the screenshot-mode key sets the Br as the field does and marks the window
    // for a new run): the message, the old result dropped (no stale levels / bits).
    w.apply_kv("br", "5760.01");
    settle(&mut h, &mut w);
    assert_eq!(
        w.error.as_deref(),
        Some("Br 5760.01 Bd is above 0.6 × the sample rate: resample up first")
    );
    assert!(w.result.is_none(), "a result is kept with an invalid Br");
    assert!(w.bits().is_none());
    // Valid again: the message goes.
    w.apply_kv("br", "5760");
    settle(&mut h, &mut w);
    assert!(w.error.is_none() && w.result.is_some());
    // Well above.
    w.apply_kv("br", "5800");
    settle(&mut h, &mut w);
    assert_eq!(
        w.error.as_deref(),
        Some("Br 5800 Bd is above 0.6 × the sample rate: resample up first")
    );
    assert!(w.result.is_none());
}

/// Wait until the running dem job reports progress inside the timing stage (0.1 … 0.5);
/// `false` if the job finished first.
fn wait_in_timing(w: &FskWin) -> bool {
    let t0 = Instant::now();
    loop {
        let Some(j) = &w.job else { return false };
        let f = j.progress();
        if f > 0.1 && f < 0.5 {
            return true;
        }
        if j.is_finished() || f >= 0.5 {
            return false;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(60),
            "the job never reached the timing"
        );
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// A demodulation stopped during its timing (≈ 2 samples per symbol: the upsampling) leaves no
/// result of the stopped run: on the first run the window has no result and no error; after a
/// Br edit during the timing the result shown is the new Br's.
#[test]
fn stop_during_two_sps_timing_leaves_no_stale_result() {
    let mut h = Harness::new();
    // Long enough for the timing to take a while in a debug build.
    let (s, p, br, _) = pd_2sps(2.000_01, 400_000, 9);
    let mut w = win(&s, &p, br);
    frame(&mut h, &mut w);
    assert!(w.job.is_some(), "the dem job did not start");
    if wait_in_timing(&w) {
        w.job.as_ref().unwrap().cancel();
        let t0 = Instant::now();
        while w.job.is_some() {
            w.poll();
            assert!(
                t0.elapsed() < Duration::from_secs(30),
                "the cancel was not honoured"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(w.result.is_none(), "a result of the stopped run");
        // The stopped run's outcome is the demodulator's "cancelled" (no other error).
        eprintln!("after the stop: error {:?}", w.error);
        assert!(
            w.error.is_none() || w.error.as_deref() == Some("cancelled"),
            "{:?}",
            w.error
        );
    } else {
        eprintln!("the job passed the timing before it could be stopped: cancel part skipped");
    }
    // A result for Br A, then a Br edit to B while B's timing runs, then back to A while A'
    // runs: the shown result is always the last Br's.
    w.apply_kv("br", &format!("{br}"));
    settle(&mut h, &mut w);
    let a = w.result.clone().expect("result");
    assert_eq!(a.params.br, br);
    let b_br = br * 1.0004;
    w.apply_kv("br", &format!("{b_br}"));
    frame(&mut h, &mut w);
    let in_timing = wait_in_timing(&w);
    let c_br = br * 0.9996;
    w.apply_kv("br", &format!("{c_br}"));
    frame(&mut h, &mut w);
    settle(&mut h, &mut w);
    let r = w.result.clone().expect("result");
    eprintln!(
        "Br edit during the timing (caught there: {in_timing}): shown Br {}",
        r.params.br
    );
    assert_eq!(r.params.br, c_br, "a stale result is shown");
    assert!(w.error.is_none(), "{:?}", w.error);
}

/// U-26: the RRC input filter in the window at a Br near 0.6·Fd (1.7 samples per symbol), α
/// 0.35 and 1.0, and the value clamped to 0.6·Fd: ▶F runs, the dem decides on the filtered
/// signal, the label names the filter.
#[test]
fn rrc_filter_near_the_limit_in_the_window() {
    let mut h = Harness::new();
    let (s, p, br, truth) = pd_2sps(1.7, 3000, 10);
    let mut w = win(&s, &p, br);
    settle(&mut h, &mut w);
    // A typed value far above the range is clamped to 0.6·Fd (the field's rule).
    w.filter_rrc = true;
    let clamped = w.clamp_filter_value(1e9);
    assert_eq!(clamped, 0.6 * SR);
    for (value, alpha) in [(br, 0.35), (br, 1.0), (0.6 * SR, 1.0), (clamped, 0.5)] {
        w.set_filter_controls(true, value, alpha);
        w.run_filter();
        settle(&mut h, &mut w);
        assert!(w.filter_message().is_none(), "{:?}", w.filter_message());
        let f = w.filtered().expect("filter applied");
        let InputFilter::Rrc { br: fb, .. } = f else {
            panic!("{f:?}")
        };
        assert!(fb <= 0.6 * SR, "the RRC Br {fb} is above 0.6·Fd");
        let r = w.result.clone().expect("a result on the filtered signal");
        let m = match_rate(&r, br, &truth);
        eprintln!(
            "window RRC {} (asked {value}, α {alpha}): locked {}, match {m:.5}",
            f.label(),
            r.timing.locked
        );
        // The filter's own loss (an RRC is no matched filter for a rectangular FSK detector
        // output; the analysis tests compare it with the same filter on the ×4 record).
        assert!(m >= 0.9, "{}: {m}", f.label());
        w.reset_filter();
        settle(&mut h, &mut w);
    }
    // Just above 0.6·Fd (not clamped, e.g. from a session of another rate): refused, nothing
    // applied.
    w.set_filter_controls(true, 0.6 * SR + 1.0, 0.5);
    w.run_filter();
    settle(&mut h, &mut w);
    let m = w.filter_message().expect("refused").to_string();
    eprintln!("RRC 0.6·Fd + 1: {m}");
    assert_eq!(m, "RRC Br must be 5 Hz … 0.6·Fd (5760.00 Hz)");
    assert!(w.filtered().is_none());
    assert!(w.result.is_some(), "the unfiltered result is kept");
}

/// The forum record (READ-ONLY, path in `SA_TEST_HFT_OQPSK`, `--ignored`) on the I/Q path at
/// 48 kHz (Copy, Filter, Phase detector as `hft_oqpsk_record_at_48k_two_samples_per_symbol`),
/// entered Br off by ±0.5 % and ±1 % (inside the ±2 % coarse search): tracked 24 000.256,
/// locked; and the decisions of a Br entered 10 Bd off equal those of the exact Br.
#[test]
#[ignore = "needs the HF OQPSK record: SA_TEST_HFT_OQPSK=<path>"]
fn hft_record_at_48k_br_off_by_one_percent() {
    use sa_analysis::ops::{OpKind, Operation};
    let Ok(path) = std::env::var("SA_TEST_HFT_OQPSK") else {
        eprintln!("SA_TEST_HFT_OQPSK not set: skipped");
        return;
    };
    let wav = sa_io::WavFile::open(&path).unwrap();
    let sr0 = 48_000.0;
    let (t0, t1) = (463.579f64, 479.724f64);
    let x = wav
        .read_range(
            sa_io::ChannelSelection::Iq { i: 0, q: 1 },
            (t0 * sr0).round() as u64,
            ((t1 - t0) * sr0).round() as u64,
        )
        .unwrap();
    let s = Signal::new(x, sr0, "rec");
    let none = SignalParams::default();
    let run = |op: Operation, s: &Signal, sel: &Selection| {
        op.apply(s, sel, &none, &sa_dsp::no_progress)
            .unwrap()
            .signal
    };
    let s = run(
        Operation::new(OpKind::Filter),
        &s,
        &Selection::default().with_freq(-13_847.02, 15_405.4),
    );
    let s = run(
        Operation::new(OpKind::PhaseDetector),
        &s,
        &Selection::default().with_freq(-14_905.93, 16_464.31),
    );
    let sr = s.info.sample_rate;
    let sel = Selection::default().with_time((0.58 * sr) as usize, (14.387 * sr) as usize);
    let dem = |br: f64| {
        let dp = FskDemodParams::new(br, 2, -4000.0, 4800.0);
        fsk::demodulate(&s, &sel, &dp, &sa_dsp::no_progress).unwrap()
    };
    let exact = dem(24_000.256);
    let mut fails = Vec::new();
    for br in [23_760.0, 23_880.0, 23_990.0, 24_010.0, 24_120.0, 24_240.0] {
        let r = dem(br);
        let same = r
            .symbols
            .iter()
            .zip(&exact.symbols)
            .filter(|(a, b)| a == b)
            .count() as f64
            / exact.symbols.len() as f64;
        eprintln!(
            "record 48 kHz: Br {br}: tracked {:.4}, line {:.1} dB, locked {}, {} symbols (exact Br: {}), same decisions {same:.5}",
            r.timing.br_tracked,
            r.timing.line_db,
            r.timing.locked,
            r.symbols.len(),
            exact.symbols.len()
        );
        if (r.timing.br_tracked - 24_000.256).abs() > 0.05 || !r.timing.locked || same < 0.999 {
            fails.push(format!(
                "Br {br}: tracked {:.4}, locked {}, same {same:.5}",
                r.timing.br_tracked, r.timing.locked
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// D-1: rectangular FSK-2 h 1 at 1.99 samples per symbol (aliased keying, mirror inside the
/// ±2 % search): the text panel says the Br and its mirror fit alike instead of "Clock line
/// weak"; at 1.8 samples per symbol (mirror outside the search) neither note.
#[test]
fn text_panel_names_the_mirror_ambiguity() {
    let mut h = Harness::new();
    let (s, p, br, _) = pd_2sps(1.99, 3000, 11);
    let mut w = win(&s, &p, br);
    // The mirror ambiguity is the Br tracking's (Track).
    w.set_track(true);
    settle(&mut h, &mut w);
    let r = w.result.clone().expect("a result");
    assert!(r.timing.mirror_ambiguous && !r.timing.locked);
    let hd = w.header();
    assert!(hd.contains(fsk::MIRROR_AMBIGUOUS_MSG), "{hd}");
    assert!(!hd.contains("Clock line weak"), "{hd}");
    let (s, p, br, _) = pd_2sps(1.8, 3000, 11);
    let mut w = win(&s, &p, br);
    // The mirror ambiguity is the Br tracking's (Track).
    w.set_track(true);
    settle(&mut h, &mut w);
    let r = w.result.clone().expect("a result");
    assert!(r.timing.locked && !r.timing.mirror_ambiguous);
    let hd = w.header();
    assert!(
        !hd.contains(fsk::MIRROR_AMBIGUOUS_MSG) && !hd.contains("Clock line weak"),
        "{hd}"
    );
}
