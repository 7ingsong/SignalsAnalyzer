//! Slow H-4 sweeps of the automatic n-Ary / carrier suggestion (`involution::auto_with`):
//! the Fc sweeps of `h4_xn_auto.rs` (on-grid and off-grid carriers) and the seeded random
//! sweep of the tester's `h4t_xn_auto.rs`. `scripts/test.sh fast` skips `slow_*` files;
//! `scripts/test.sh slow` (release) and CI run them. Helpers are duplicated from those files.

/// From `h4_xn_auto.rs`.
mod grid {
    use sa_analysis::involution::{self, AutoHarmonics, Confidence};
    use sa_core::{Selection, Signal};
    use sa_dsp::no_progress;

    fn make(args: &[&str]) -> Signal {
        let spec = sa_gen::GenSpec::parse_args(args).unwrap_or_else(|e| panic!("{args:?}: {e}"));
        let g = sa_gen::generate(&spec, &sa_gen::no_progress).unwrap();
        Signal::new(g.samples, g.sample_rate, "gen")
    }

    fn summary(a: &AutoHarmonics) -> String {
        format!(
            "n_ary {:?} carrier {:?} confidence {:?}; {}",
            a.n_ary,
            a.carrier,
            a.confidence,
            a.reasons().join(" | ")
        )
    }

    /// One case of the Fc sweeps: `sa gen` as the CLI makes it (6 s… here 4 s, 20 dB), the H band
    /// `band`, the Br given or not. Returns a description, whether the suggestion is right
    /// (`None`: no suggestion) and its confidence.
    struct Case {
        sr: u32,
        br: u32,
        pulse: &'static str,
        /// 2, 4, 8 (PSK) or 16 (QAM-16).
        m: u32,
        fc: u32,
        multipath: bool,
        given: bool,
        band: (f64, f64),
    }

    fn run_case(c: &Case) -> (String, Option<bool>, Option<Confidence>) {
        let (what, right, a) = run_auto(c);
        (what, right, a.confidence)
    }

    /// [`run_case`] with the whole result.
    fn run_auto(c: &Case) -> (String, Option<bool>, AutoHarmonics) {
        run_seeded(c, c.fc + c.m + c.br, 4.0)
    }

    /// [`run_auto`] with the generator's seed and duration (s) given.
    fn run_seeded(c: &Case, seed: u32, dur: f64) -> (String, Option<bool>, AutoHarmonics) {
        let (kind, order) = if c.m == 16 {
            ("qam", "16".to_string())
        } else {
            ("psk", c.m.to_string())
        };
        let v = [
            kind.to_string(),
            "--order".into(),
            order,
            "--pulse".into(),
            c.pulse.into(),
            "--sr".into(),
            c.sr.to_string(),
            "--freq".into(),
            c.fc.to_string(),
            "--baud".into(),
            c.br.to_string(),
            "--dur".into(),
            dur.to_string(),
            "--amp".into(),
            "0.3".into(),
            "--snr".into(),
            "20".into(),
            "--seed".into(),
            seed.to_string(),
        ];
        let mut args: Vec<&str> = v.iter().map(String::as_str).collect();
        if c.multipath {
            args.push("--multipath");
        }
        let s = make(&args);
        let sel = Selection::default().with_freq(c.band.0, c.band.1);
        let a = involution::auto_with(&s, &sel, c.given.then_some(f64::from(c.br)), &no_progress)
            .unwrap();
        let want = if c.m == 16 { 4 } else { c.m };
        let right = a
            .n_ary
            .map(|n| n == want && a.carrier.is_some_and(|f| (f - f64::from(c.fc)).abs() < 3.0));
        let what = format!(
            "sr {} Br {} {} M {} Fc {} multipath {} Br given {} band {:?}: {}",
            c.sr,
            c.br,
            c.pulse,
            c.m,
            c.fc,
            c.multipath,
            c.given,
            c.band,
            summary(&a)
        );
        (what, right, a)
    }

    /// Runs the cases in parallel; asserts no wrong High, at least `min_right` (fraction) right,
    /// at most 10 % wrong.
    fn check_sweep(cases: &[Case], min_right: f64) {
        use rayon::prelude::*;
        let out: Vec<_> = cases.par_iter().map(run_case).collect();
        let wrong_high: Vec<&String> = out
            .iter()
            .filter(|(_, r, c)| *r == Some(false) && *c == Some(Confidence::High))
            .map(|(w, _, _)| w)
            .collect();
        let right = out.iter().filter(|(_, r, _)| *r == Some(true)).count();
        let wrong = out.iter().filter(|(_, r, _)| *r == Some(false)).count();
        for (w, r, _) in &out {
            if *r != Some(true) {
                eprintln!("{w}");
            }
        }
        eprintln!("{} cases: {right} right, {wrong} wrong", out.len());
        assert!(wrong_high.is_empty(), "wrong and High: {wrong_high:#?}");
        assert!(
            right as f64 >= min_right * out.len() as f64,
            "{right} of {} right",
            out.len()
        );
        assert!(wrong * 10 <= out.len(), "{wrong} of {} wrong", out.len());
    }

    /// Fc sweep (the rules must not be fitted to 1800 Hz): rect / RRC PSK-2/4/8 at 1500–2100 Hz
    /// in steps of 150 Hz, with and without the generator's multipath channel, the Br given or
    /// not, at 11025 Hz (2400 Bd), 8000 Hz (1200 Bd) and 48000 Hz (2400 Bd), H band 300–3300 Hz.
    /// Every suggestion is the right n-Ary with the carrier within 3 Hz, or there is none; a
    /// wrong one is never High, and most are right. Many of these carriers are multiples of
    /// Br/N (their carrier lines lie at clock multiples) and 8000 Hz is a multiple of 400 Hz
    /// (every line of PSK-8 at a multiple of 150 Hz lies at a folded clock multiple).
    #[test]
    fn fc_sweep_is_right_or_silent_never_wrong_high() {
        let mut cases = Vec::new();
        for (sr, br) in [(11025u32, 2400u32), (8000, 1200), (48000, 2400)] {
            for pulse in ["rect", "rrc"] {
                for m in [2u32, 4, 8] {
                    for fc in (1500u32..=2100).step_by(150) {
                        for multipath in [false, true] {
                            cases.push(Case {
                                sr,
                                br,
                                pulse,
                                m,
                                fc,
                                multipath,
                                // The Br is given for every other carrier.
                                given: (fc / 150) % 2 == 0,
                                band: (300.0, 3300.0),
                            });
                        }
                    }
                }
            }
        }
        check_sweep(&cases, 0.7);
    }

    /// Off-grid Fc sweep (review of H-4): sample rates 9600 / 22050 Hz, Br 600 / 1800 Bd,
    /// carriers 1133 / 1717 / 2333 Hz (not multiples of anything), rect / RRC PSK-4, PSK-8 and
    /// QAM-16, with and without multipath, the H band Fc ± 0.9·Br, the Br given with multipath.
    #[test]
    fn off_grid_sweep_is_right_or_silent_never_wrong_high() {
        let mut cases = Vec::new();
        for sr in [9600u32, 22050] {
            for br in [600u32, 1800] {
                for pulse in ["rect", "rrc"] {
                    for m in [4u32, 8, 16] {
                        for fc in [1133u32, 1717, 2333] {
                            for multipath in [false, true] {
                                let (f, b) = (f64::from(fc), f64::from(br));
                                cases.push(Case {
                                    sr,
                                    br,
                                    pulse,
                                    m,
                                    fc,
                                    multipath,
                                    given: multipath,
                                    band: (
                                        (f - 0.9 * b).max(50.0),
                                        (f + 0.9 * b).min(f64::from(sr) / 2.0 - 50.0),
                                    ),
                                });
                            }
                        }
                    }
                }
            }
        }
        check_sweep(&cases, 0.7);
        // Review of H-4 (2b02260): rect QPSK at 1875 Hz, 1200 Bd through multipath with Br
        // given was "4 @ 1575, High": the sideline 4·Fc − Br led by 2.1 dB. The same channel
        // draw at three sample rates: never wrong and High.
        for sr in [8000u32, 16000, 24000] {
            let c = Case {
                sr,
                br: 1200,
                pulse: "rect",
                m: 4,
                fc: 1875,
                multipath: true,
                given: true,
                band: (795.0, 2955.0),
            };
            let (what, right, a) = run_seeded(&c, 1875 * 5 + 1200 * 3 + 11, 6.0);
            eprintln!("{what}");
            assert!(
                !(right == Some(false) && a.confidence == Some(Confidence::High)),
                "wrong and High: {what}"
            );
        }
    }
}

/// From `h4t_xn_auto.rs`.
mod random {
    use rayon::prelude::*;
    use sa_analysis::involution::{self, AutoHarmonics, Confidence};
    use sa_core::{Selection, Signal};
    use sa_dsp::no_progress;
    use sa_gen::{Constellation, Pulse, ShapedExtra, ShapedParams};

    fn summary(a: &AutoHarmonics) -> String {
        format!(
            "n_ary {:?} order {:?} carrier {:?} confidence {:?} qam {}; {}",
            a.n_ary,
            a.order,
            a.carrier,
            a.confidence,
            a.qam_hint,
            a.reasons().join(" | ")
        )
    }

    /// One shaped linear modulation.
    #[derive(Debug, Clone)]
    struct Spec {
        c: Constellation,
        rect: bool,
        sr: f64,
        fc: f64,
        br: f64,
        dur: f64,
        complex: bool,
        snr: Option<f64>,
        channel: Vec<(f64, (f64, f64))>,
        seed: u64,
    }

    impl Spec {
        fn new(c: Constellation, rect: bool, sr: f64, fc: f64, br: f64) -> Spec {
            Spec {
                c,
                rect,
                sr,
                fc,
                br,
                dur: 3.0,
                complex: false,
                snr: None,
                channel: Vec::new(),
                seed: 1,
            }
        }

        fn signal(&self) -> Signal {
            let p = ShapedParams {
                constellation: self.c,
                pulse: if self.rect {
                    Pulse::Rect
                } else {
                    Pulse::rrc(0.35)
                },
                sample_rate: self.sr,
                carrier: self.fc,
                baud: self.br,
                len: (self.sr * self.dur) as usize,
                amp: 0.3,
                complex: self.complex,
                seed: self.seed,
            };
            let x = sa_gen::shaped_with(
                &p,
                &ShapedExtra {
                    channel: self.channel.clone(),
                    ..ShapedExtra::default()
                },
            );
            let x = match self.snr {
                Some(snr) => sa_gen::add_awgn(&x, snr, self.seed.wrapping_add(77)),
                None => x,
            };
            Signal::new(x, self.sr, "h4t")
        }

        /// The H band Fc ± 0.9·Br (clipped to the record's band).
        fn band(&self) -> (f64, f64) {
            if self.complex {
                (self.fc - 0.9 * self.br, self.fc + 0.9 * self.br)
            } else {
                (
                    (self.fc - 0.9 * self.br).max(20.0),
                    (self.fc + 0.9 * self.br).min(self.sr / 2.0 - 20.0),
                )
            }
        }

        /// The n-Ary a right suggestion gives (QAM: 4).
        fn want(&self) -> u32 {
            match self.c.order() {
                m @ (2 | 4 | 8) => m,
                _ => 4,
            }
        }
    }

    fn run(s: &Signal, band: Option<(f64, f64)>, br: Option<f64>) -> AutoHarmonics {
        let sel = match band {
            Some((a, b)) => Selection::default().with_freq(a, b),
            None => Selection::default(),
        };
        involution::auto_with(s, &sel, br, &no_progress).unwrap()
    }

    /// `Some(true)` right n-Ary and carrier within `tol`, `Some(false)` wrong, `None` silent.
    fn verdict(a: &AutoHarmonics, want: u32, fc: f64, tol: f64) -> Option<bool> {
        a.n_ary
            .map(|n| n == want && a.carrier.is_some_and(|c| (c - fc).abs() < tol))
    }

    /// Every float of the result is finite (no NaN / inf leaks out).
    fn assert_finite(a: &AutoHarmonics, what: &str) {
        if let Some(c) = a.carrier {
            assert!(c.is_finite(), "{what}: carrier {c}");
        }
        for o in &a.orders {
            if let Some(l) = o.line {
                assert!(
                    l.freq_n.is_finite()
                        && l.carrier.is_finite()
                        && l.snr_db.is_finite()
                        && l.share.is_finite()
                        && l.uncertainty.is_finite(),
                    "{what}: X^{} line {l:?}",
                    o.n
                );
            }
            for c in &o.candidates {
                assert!(
                    c.freq_n.is_finite() && c.carrier.is_finite() && c.prominence_db.is_finite(),
                    "{what}: X^{} candidate {c:?}",
                    o.n
                );
            }
        }
        for r in &a.rejected {
            assert!(
                r.freq_n.is_finite() && r.carrier.is_finite(),
                "{what}: {r:?}"
            );
        }
        for t in &a.tones {
            assert!(t.freq.is_finite() && t.share.is_finite(), "{what}: {t:?}");
        }
        // The JSON of the CLI serializes the whole result: it must not fail on a non-finite value.
        serde_json::to_string(a).unwrap_or_else(|e| panic!("{what}: JSON {e}"));
    }

    /// SplitMix64: a seeded generator for the random sweep (deterministic across runs).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }

        fn range(&mut self, a: f64, b: f64) -> f64 {
            a + (b - a) * self.unit()
        }

        fn pick<T: Copy>(&mut self, v: &[T]) -> T {
            v[(self.next() % v.len() as u64) as usize]
        }
    }

    /// A random multipath channel: 2–3 paths, delays up to 2 symbols (fractional), gains up to
    /// 0.6 with a random phase; the direct path 1.
    fn random_channel(rng: &mut Rng) -> Vec<(f64, (f64, f64))> {
        let mut ch = vec![(0.0, (1.0, 0.0))];
        let paths = 1 + (rng.next() % 2) as usize;
        for _ in 0..paths {
            let d = rng.range(0.3, 2.0);
            let g = rng.range(0.1, 0.6);
            let ph = rng.range(0.0, std::f64::consts::TAU);
            ch.push((d, (g * ph.cos(), g * ph.sin())));
        }
        ch
    }

    /// Seeded random sweep: sample rate (8000 … 48000), Br (300 … 2400), Fc anywhere in the
    /// record's band (not on a grid), rect / RRC, BPSK / QPSK / PSK-8 / QAM-16, SNR 12 … 30 dB or
    /// clean, no / the generator's / a random multipath channel, the H band Fc ± 0.9·Br or the
    /// whole record, the Br given or not. A wrong suggestion is never High; the rates of right
    /// and wrong answers are reported and bounded.
    #[test]
    fn random_sweep_never_wrong_high() {
        const CASES: u64 = 100;
        let cases: Vec<(Spec, bool, bool, &'static str)> = (0..CASES)
            .map(|i| {
                let mut rng = Rng(0xA11CE ^ i.wrapping_mul(0x1234_5678_9ABC));
                let sr: f64 =
                    rng.pick(&[8000.0, 9600.0, 11025.0, 16000.0, 22050.0, 44100.0, 48000.0]);
                let br: f64 = rng.pick(&[300.0, 600.0, 1050.0, 1200.0, 1500.0, 1800.0, 2400.0]);
                let br = if br > 0.3 * sr { 600.0 } else { br };
                let c = rng.pick(&[
                    Constellation::Bpsk,
                    Constellation::Qpsk,
                    Constellation::Psk8,
                    Constellation::Qam16,
                ]);
                let rect = rng.next().is_multiple_of(2);
                let lo = 0.9 * br + 100.0;
                let hi = (sr / 2.0 - 0.9 * br - 100.0).min(lo + 6000.0);
                let fc = (rng.range(lo, hi) * 10.0).round() / 10.0;
                let mut s = Spec::new(c, rect, sr, fc, br);
                s.dur = 2.5;
                s.seed = 1000 + i;
                s.snr = match rng.next() % 4 {
                    0 => None,
                    _ => Some(rng.range(12.0, 30.0)),
                };
                let mp = match rng.next() % 3 {
                    0 => "none",
                    1 => {
                        s.channel = vec![
                            (0.0, (1.0, 0.0)),
                            (1.0, (0.4 * 0.7f64.cos(), 0.4 * 0.7f64.sin())),
                            (2.0, (-0.2, 0.0)),
                        ];
                        "gen"
                    }
                    _ => {
                        s.channel = random_channel(&mut rng);
                        "random"
                    }
                };
                let given = rng.next().is_multiple_of(2);
                let full_band = rng.next().is_multiple_of(5);
                (s, given, full_band, mp)
            })
            .collect();
        let out: Vec<(String, Option<bool>, Option<Confidence>)> = cases
            .par_iter()
            .map(|(s, given, full_band, mp)| {
                let a = run(
                    &s.signal(),
                    (!full_band).then(|| s.band()),
                    given.then_some(s.br),
                );
                assert_finite(&a, "sweep");
                let what = format!(
                    "M {} {} sr {} Br {} Fc {} snr {:?} mp {mp} {:?} given {given} full {full_band} \
                     seed {}: {}",
                    s.c.order(),
                    if s.rect { "rect" } else { "rrc" },
                    s.sr,
                    s.br,
                    s.fc,
                    s.snr.map(|x| (x * 10.0).round() / 10.0),
                    s.channel,
                    s.seed,
                    summary(&a)
                );
                (what, verdict(&a, s.want(), s.fc, 3.0), a.confidence)
            })
            .collect();
        let right = out.iter().filter(|o| o.1 == Some(true)).count();
        let wrong = out.iter().filter(|o| o.1 == Some(false)).count();
        let silent = out.len() - right - wrong;
        let high = out.iter().filter(|o| o.2 == Some(Confidence::High)).count();
        let right_high = out
            .iter()
            .filter(|o| o.1 == Some(true) && o.2 == Some(Confidence::High))
            .count();
        for (w, v, _) in &out {
            if *v != Some(true) {
                eprintln!("{w}");
            }
        }
        eprintln!(
            "random sweep: {} cases, {right} right, {wrong} wrong, {silent} silent; {high} High \
             ({right_high} right)",
            out.len()
        );
        let wrong_high: Vec<&String> = out
            .iter()
            .filter(|o| o.1 == Some(false) && o.2 == Some(Confidence::High))
            .map(|o| &o.0)
            .collect();
        assert!(wrong_high.is_empty(), "wrong and High: {wrong_high:#?}");
        let n = out.len() as f64;
        assert!(right as f64 >= 0.6 * n, "{right} of {n} right");
        assert!(wrong as f64 <= 0.12 * n, "{wrong} of {n} wrong");
        // High must mean something: a good part of the right answers is High.
        assert!(
            right_high as f64 >= 0.2 * right as f64,
            "{right_high} of {right} right High"
        );
    }
}
