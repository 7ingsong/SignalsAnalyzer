use super::*;
use sa_gen::MultitoneGridParams;

fn spectrum(p: &[f32]) -> Vec<Complex32> {
    p.iter().map(|&v| Complex32::new(v.sqrt(), 0.0)).collect()
}

#[test]
fn score_is_about_one_on_noise_and_high_on_sparse_and_dense_grids() {
    let mut rng = sa_gen::Rng::new(3);
    let bins: Vec<usize> = (0..64).collect();
    // Exponential powers (white noise): mean score ≈ 1.
    let mut acc = 0.0;
    for _ in 0..200 {
        let p: Vec<f32> = (0..64)
            .map(|_| (-(1.0 - rng.uniform()).ln()) as f32)
            .collect();
        acc += score(&powers(&spectrum(&p), &bins));
    }
    let mean = acc / 200.0;
    assert!((mean - 1.0).abs() < 0.15, "noise score {mean}");
    // 8 equal tones on bins, nulls 40 dB down.
    let mut p = vec![1e-4f32; 64];
    for k in 0..8 {
        p[k * 8] = 1.0;
    }
    assert!(score(&powers(&spectrum(&p), &bins)) > 5.0);
    // Dense: 60 of 64 on — the 4 deep nulls (the null-depth term) lift the score well
    // above the same spectrum with the nulls filled (a straddling frame).
    let flat = score(&powers(&spectrum(&[1.0; 64]), &bins));
    let mut p = vec![1.0f32; 64];
    for k in [3, 17, 40, 55] {
        p[k] = 1e-5;
    }
    assert!(score(&powers(&spectrum(&p), &bins)) > flat + 1.0);
    // Silence.
    assert_eq!(score(&powers(&spectrum(&[0.0; 64]), &bins)), 0.0);
}

#[test]
fn score_of_non_finite_powers_is_zero() {
    let mut p = vec![1.0f32; 64];
    p[5] = f32::NAN;
    assert_eq!(score(&p), 0.0);
    p[5] = f32::INFINITY;
    assert_eq!(score(&p), 0.0);
    assert_eq!(
        count_non_finite(
            &Samples::from(vec![1.0, f32::NAN, f32::NEG_INFINITY]),
            (0, 3)
        ),
        2
    );
    assert_eq!(
        count_non_finite(&Samples::from(vec![1.0, f32::NAN]), (0, 1)),
        0
    );
}

#[test]
fn residue_fraction_finds_a_subgrid() {
    // Tones on every 3rd bin (offset 1): one residue class mod 3 holds everything.
    let f: Vec<(i64, f64)> = (-30..30)
        .map(|b: i64| (b, if b.rem_euclid(3) == 1 { 1.0 } else { 0.01 }))
        .collect();
    assert!(residue_fraction(std::slice::from_ref(&f), 3).0 > 0.95);
    assert!(residue_fraction(std::slice::from_ref(&f), 2).0 < 0.6);
    // Tones on every bin: ≈ 1/k.
    let g: Vec<(i64, f64)> = (-30..30).map(|b| (b, 1.0)).collect();
    assert!((residue_fraction(&[g], 4).0 - 0.25).abs() < 0.02);
    assert_eq!(residue_fraction(&[], 2), (0.0, 0));
}

#[test]
fn maximize_finds_a_cusp() {
    let f = |x: f64| 1.0 - (x - 0.3137).abs();
    let (x, v) = maximize(&f, -2.0, 2.0, 21);
    assert!(
        (x - 0.3137).abs() < 2e-4 && (v - 1.0).abs() < 2e-4,
        "{x} {v}"
    );
}

#[test]
fn maximize_stays_within_its_bounds() {
    // Increasing: the maximum is the upper bound, never beyond.
    let (x, _) = maximize(&|x| x, 1.0, 2.0, 9);
    assert!(x <= 2.0 && x > 2.0 - 1e-3, "{x}");
    let (x, _) = maximize(&|x| -x, 1.0, 2.0, 9);
    assert!((1.0..1.0 + 1e-3).contains(&x), "{x}");
}

#[test]
fn two_means_splits_two_levels() {
    let mut v = vec![-40.0f32; 900];
    v.extend(vec![0.0f32; 100]);
    let (lo, hi) = two_means(&v);
    assert!((lo + 40.0).abs() < 1e-6 && hi.abs() < 1e-6);
}

#[test]
fn band_bins_are_symmetric_around_zero() {
    let b = band_bins(16, 1600.0, 300.0);
    // Bins of 100 Hz: −3…3.
    assert_eq!(b, vec![0, 1, 2, 3, 13, 14, 15]);
}

#[test]
fn finds_the_example_grid() {
    let p = MultitoneGridParams::example(5.0);
    let x = sa_gen::add_awgn(&sa_gen::multitone_grid(&p), 25.0, 5);
    let r = multitone(
        &Signal::new(x, p.sample_rate, "t"),
        &Selection::default(),
        &MultitoneParams::default(),
        &sa_dsp::no_progress,
    )
    .unwrap();
    assert_eq!(r.verdict, Verdict::Grid, "{r:?}");
    assert!(r.confident);
    assert!((r.br / p.baud - 1.0).abs() < 1e-4, "{}", r.br);
    assert_eq!(r.positions, 66);
    assert!((6..=9).contains(&r.k_median));
    assert_eq!(r.tone_counts.len(), r.tone_freqs.len());
    assert_eq!(r.levels_db.len(), r.symbols * r.columns());
    assert!(r.verdict_text().contains("confident"));
    let t = matrix_table(&r, p.sample_rate, false);
    assert_eq!(t.rows.len(), r.symbols);
    let h = tone_histogram_table(&r);
    assert_eq!(h.rows.len(), r.columns());
}

#[test]
fn cancel_stops_the_analysis() {
    let p = MultitoneGridParams::example(2.0);
    let x = sa_gen::multitone_grid(&p);
    let r = multitone(
        &Signal::new(x, p.sample_rate, "t"),
        &Selection::default(),
        &MultitoneParams::default(),
        &|f| {
            if f > 0.2 {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        },
    );
    assert_eq!(r.unwrap_err(), OpError::Cancelled);
}

#[test]
fn bad_parameters_are_errors() {
    let p = MultitoneGridParams::example(1.0);
    let s = Signal::new(sa_gen::multitone_grid(&p), p.sample_rate, "t");
    let bad = MultitoneParams {
        t_min_s: 0.1,
        t_max_s: 0.05,
        ..MultitoneParams::default()
    };
    assert!(multitone(&s, &Selection::default(), &bad, &sa_dsp::no_progress).is_err());
    let br = MultitoneParams::default().with_br(20.0, 100.0);
    assert!((br.t_min_s - 0.01).abs() < 1e-12 && (br.t_max_s - 0.05).abs() < 1e-12);
}

/// The baseband: a real tone lands at `f − fc` at the fractional rate 2 × the band and its
/// negative-frequency image is filtered out.
#[test]
fn baseband_rate_frequency_and_image() {
    let sr = 48_000.0;
    let n = 48_000;
    let f = 1300.0;
    let x: Vec<f32> = (0..n)
        .map(|i| (TAU * f * i as f64 / sr).cos() as f32)
        .collect();
    let sig = Signal::new(Samples::Real(x.into()), sr, "t");
    let bb = baseband(&sig, (0, n), (1000.0, 1700.0), &sa_dsp::no_progress).unwrap();
    assert!((bb.fs - 1400.0).abs() < 1e-9 && (bb.dec - sr / 1400.0).abs() < 1e-9);
    assert!((bb.fc - 1350.0).abs() < 1e-9);
    assert_eq!(bb.z.len(), (n as f64 / bb.dec).floor() as usize);
    // Frequency of the baseband tone (phase increments, away from the edges): −50 Hz.
    let z = &bb.z[100..bb.z.len() - 100];
    let w: Complex32 = z.windows(2).map(|p| p[1] * p[0].conj()).sum();
    let fb = f64::from(w.arg()) / TAU * bb.fs;
    assert!((fb + 50.0).abs() < 0.01, "{fb}");
    // Constant amplitude ½: the image at −2650 Hz is gone.
    for v in z {
        assert!((v.norm() - 0.5).abs() < 0.01, "{}", v.norm());
    }
}

/// Phase-keyed carriers framed exactly keep their power: stability ≈ 1 aligned, lower half a
/// symbol off; noise ≈ ½.
#[test]
fn stability_of_phase_keyed_carriers_and_noise() {
    let l = 64usize;
    let mut rng = sa_gen::Rng::new(5);
    let n_sym = 40;
    let mut z = Vec::with_capacity(l * n_sym);
    for _ in 0..n_sym {
        let ph: Vec<f64> = (0..8)
            .map(|_| TAU / 4.0 * (rng.next_u64() % 4) as f64)
            .collect();
        for i in 0..l {
            let mut v = Complex32::new(0.0, 0.0);
            for (c, p) in ph.iter().enumerate() {
                let a = TAU * (c as f64 * 4.0 - 14.0) * i as f64 / l as f64 + p;
                v += Complex32::new(a.cos() as f32, a.sin() as f32);
            }
            z.push(v);
        }
    }
    let bb = Baseband {
        z,
        fs: 1000.0,
        dec: 1.0,
        fc: 0.0,
        half_bw: 250.0,
        start: 0,
        truncated: false,
    };
    let f = Fitter::new(&bb, l as f64);
    let js = f.symbols(32, l as f64);
    let oc = f.jc as f64 * l as f64;
    let r = stability(&f, l as f64, oc, 0.0, &js);
    let r_half = stability(&f, l as f64, oc + l as f64 / 2.0, 0.0, &js);
    assert!(r > 0.99 && r - r_half > 0.2, "{r} {r_half}");
    let noise = sa_gen::white_noise(l * n_sym, 1.0, true, 3);
    let bb = Baseband {
        z: noise.as_complex().unwrap().to_vec(),
        ..bb
    };
    let f = Fitter::new(&bb, l as f64);
    let r = stability(&f, l as f64, oc, 0.0, &js);
    assert!((r - 0.5).abs() < 0.08, "noise {r}");
}

#[test]
fn fewer_than_min_symbols_is_no_grid() {
    let mut r = MultitoneResult::empty(Verdict::NoGrid, (0.0, 1000.0), true, (0, 1000));
    r.positions = 10;
    r.contrast_db = 30.0;
    r.concentration = 5.0;
    r.boundary_gain = 5.0;
    r.symbols = MIN_SYMBOLS - 1;
    r.histogram = vec![0, 0, 0, MIN_SYMBOLS - 1];
    r.tone_counts = vec![3; 10];
    verdict(&mut r);
    assert_eq!(r.verdict, Verdict::NoGrid);
    assert!(!r.confident);
    assert!(
        r.warnings.iter().any(|w| w.contains("at least 8 needed")),
        "{:?}",
        r.warnings
    );
    r.symbols = 64;
    r.histogram = vec![0, 0, 0, 64];
    r.warnings.clear();
    verdict(&mut r);
    assert_eq!(r.verdict, Verdict::Grid);
}

#[test]
fn t_window_stays_in_bounds() {
    let near = |a: (f64, f64), b: (f64, f64)| {
        assert!(
            (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9,
            "{a:?} vs {b:?}"
        )
    };
    near(t_window(100.0, 0.3, (90.0, 110.0)), (99.7, 100.3));
    near(t_window(100.0, 0.3, (100.1, 110.0)), (100.1, 100.4));
    near(t_window(120.0, 0.3, (90.0, 110.0)), (109.7, 110.0));
}

/// T-25 / K-6: with the H band as a limit only ([`multitone_within`], the classifier's call)
/// the occupied band is found inside it: a clean smoothed keying whose sidelobes fill the
/// whole band stays a confident grid, where the whole band as H dilutes the boundary gain
/// (0.35 before the fix). A limit away from the tones keeps the band inside the limit.
#[test]
fn within_limits_the_automatic_band() {
    let a: Vec<&str> = "multitone --sr 8000 --freq 800 --baud 100 --tones 12 --active 3 \
                        --keying smooth --dur 4 --seed 4"
        .split_whitespace()
        .collect();
    let g = sa_gen::generate(
        &sa_gen::GenSpec::parse_args(&a).unwrap(),
        &sa_gen::no_progress,
    )
    .unwrap();
    let s = Signal::new(g.samples, g.sample_rate, "t");
    let wide = Selection::default().with_freq(0.0, 4000.0);
    let p = MultitoneParams::default();
    let h = multitone(&s, &wide, &p, &sa_dsp::no_progress).unwrap();
    assert_eq!(h.band, (0.0, 4000.0));
    assert!(!h.band_auto);
    let w = multitone_within(&s, &wide, &p, &sa_dsp::no_progress).unwrap();
    assert!(w.band_auto);
    assert!(w.band.0 >= 0.0 && w.band.1 <= 4000.0, "{:?}", w.band);
    assert!(w.band.1 - w.band.0 < 2500.0, "{:?}", w.band);
    assert_eq!(w.verdict, Verdict::Grid, "{w:?}");
    assert!(
        w.confident && w.confidence > h.confidence,
        "{} vs {}",
        w.confidence,
        h.confidence
    );
    assert!((w.br / 100.0 - 1.0).abs() < 1e-3, "{}", w.br);
    // Only the tones' sidelobes above 3 kHz: the band stays inside the limit.
    let off = Selection::default().with_freq(3000.0, 4000.0);
    let o = multitone_within(&s, &off, &p, &sa_dsp::no_progress).unwrap();
    assert!(o.band.0 >= 3000.0 && o.band.1 <= 4000.0, "{:?}", o.band);
}
