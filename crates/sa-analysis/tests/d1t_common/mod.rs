//! Shared helpers of the D-1 / D-2 tester suites at ≈ 2 samples per symbol (`d1t_two_sps.rs`,
//! `slow_d1t_two_sps.rs`): I/Q FM signals (CP-FSK-2, MSK / GMSK, MFSK-4, C4FM) with known
//! symbols, at a given number of samples per symbol, through the phase detector at the same
//! sample rate (an I/Q record whose Br is about half its sample rate); optional gaps between
//! bursts; symbol match against the truth with slip counting.
#![allow(dead_code)]

use sa_analysis::fsk::{self, FskDemodParams, FskDemodResult};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{FmParams, FreqPulse};

/// Signal kind (deviations relative to Br).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    /// CP-FSK-2 with rectangular keying, modulation index `h` (tones ±h·Br/2); h 0.5 = MSK.
    Fsk2 { h: f64 },
    /// GMSK (h 0.5) with Gaussian B·T.
    Gmsk { bt: f64 },
    /// MFSK-4 with rectangular keying, tone spacing h·Br.
    Mfsk4 { h: f64 },
    /// MFSK-8 with rectangular keying, tone spacing h·Br.
    Mfsk8 { h: f64 },
    /// C4FM: raised-cosine frequency pulse α 0.2, levels ±600 / ±1800 Hz at 4800 Bd (scaled
    /// with Br: ±Br/8, ±3·Br/8).
    C4fm,
}

impl Kind {
    pub fn levels(self) -> u32 {
        match self {
            Kind::Fsk2 { .. } | Kind::Gmsk { .. } => 2,
            Kind::Mfsk4 { .. } | Kind::C4fm => 4,
            Kind::Mfsk8 { .. } => 8,
        }
    }

    /// Deviation of each level (ascending), × Br.
    pub fn devs(self) -> Vec<f64> {
        match self {
            Kind::Fsk2 { h } => vec![-h / 2.0, h / 2.0],
            Kind::Gmsk { .. } => vec![-0.25, 0.25],
            Kind::Mfsk4 { h } => (0..4).map(|k| (k as f64 - 1.5) * h).collect(),
            Kind::Mfsk8 { h } => (0..8).map(|k| (k as f64 - 3.5) * h).collect(),
            Kind::C4fm => vec![-0.375, -0.125, 0.125, 0.375],
        }
    }

    pub fn pulse(self) -> FreqPulse {
        match self {
            Kind::Fsk2 { .. } | Kind::Mfsk4 { .. } | Kind::Mfsk8 { .. } => FreqPulse::Rect,
            Kind::Gmsk { bt } => FreqPulse::Gaussian { bt },
            Kind::C4fm => FreqPulse::RaisedCosine { alpha: 0.2 },
        }
    }

    pub fn name(self) -> String {
        match self {
            Kind::Fsk2 { h } => format!("FSK-2 h{h}"),
            Kind::Gmsk { bt } => format!("GMSK BT{bt}"),
            Kind::Mfsk4 { h } => format!("MFSK-4 h{h}"),
            Kind::Mfsk8 { h } => format!("MFSK-8 h{h}"),
            Kind::C4fm => "C4FM".into(),
        }
    }
}

/// One burst of the record: its first sample (symbol 0 starts there) and its symbols.
#[derive(Debug, Clone)]
pub struct Burst {
    pub start: usize,
    pub len: usize,
    pub symbols: Vec<u32>,
}

/// A generated phase-detector output with its ground truth.
#[derive(Debug, Clone)]
pub struct Case {
    pub kind: Kind,
    pub sig: Signal,
    pub sr: f64,
    pub br: f64,
    pub bursts: Vec<Burst>,
}

impl Case {
    /// Markers on the extreme levels (Hz).
    pub fn markers(&self) -> (f64, f64) {
        let d = self.kind.devs();
        (d[0] * self.br, d[d.len() - 1] * self.br)
    }

    /// Parameters with the Br tracking on (`Track`, the timing these suites test).
    pub fn params(&self, br_entered: f64) -> FskDemodParams {
        let (lo, hi) = self.markers();
        let mut p = FskDemodParams::new(br_entered, self.kind.levels(), lo, hi);
        p.track = true;
        p
    }

    pub fn demod(&self, sel: &Selection, p: &FskDemodParams) -> FskDemodResult {
        fsk::demodulate(&self.sig, sel, p, &no_progress).unwrap()
    }
}

/// Small deterministic generator (xorshift64*).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

/// I/Q burst of `n_sym` random symbols of `kind` at `sr` / `br` (carrier 0), with the symbols.
fn iq_burst(kind: Kind, sr: f64, br: f64, n_sym: usize, rng: &mut Rng) -> (Vec<C32>, Vec<u32>) {
    let m = kind.levels() as u64;
    let devs = kind.devs();
    let symbols: Vec<u32> = (0..n_sym).map(|_| (rng.next() % m) as u32).collect();
    let dev: Vec<f64> = symbols.iter().map(|&s| devs[s as usize] * br).collect();
    let len = (n_sym as f64 * sr / br).floor() as usize;
    let x = sa_gen::fm_symbols(
        &FmParams {
            sample_rate: sr,
            carrier: 0.0,
            baud: br,
            len,
            amp: 0.5,
            pulse: kind.pulse(),
            complex: true,
        },
        &dev,
    );
    match x {
        Samples::Complex(v) => (v.to_vec(), symbols),
        Samples::Real(_) => unreachable!(),
    }
}

use sa_core::Complex32 as C32;

/// Phase detector over the whole complex band (±0.49·sr), declick on.
pub fn pd(x: Vec<C32>, sr: f64) -> Vec<f32> {
    let b = 0.49 * sr;
    sa_dsp::discriminator::phase_detector(
        &Samples::Complex(x.into()),
        sr,
        Some((-b, b)),
        None,
        true,
        &no_progress,
    )
    .unwrap()
}

/// Es/N0 (dB) → full-band SNR of a complex signal at `sr`.
fn snr_full(esn0_db: f64, sr: f64, br: f64) -> f64 {
    esn0_db - 10.0 * (sr / br).log10()
}

/// One continuous signal: `n_sym` symbols at `sps` samples per symbol (sr given), noise at
/// `esn0` dB (None = clean).
pub fn make(kind: Kind, sr: f64, sps: f64, n_sym: usize, seed: u64, esn0: Option<f64>) -> Case {
    let br = sr / sps;
    let mut rng = Rng::new(seed);
    let (mut x, symbols) = iq_burst(kind, sr, br, n_sym, &mut rng);
    let len = x.len();
    if let Some(e) = esn0 {
        x = add_noise(x, snr_full(e, sr, br), seed + 1000);
    }
    let y = pd(x, sr);
    Case {
        kind,
        sig: Signal::new(y.into(), sr, "pd"),
        sr,
        br,
        bursts: vec![Burst {
            start: 0,
            len,
            symbols,
        }],
    }
}

fn add_noise(x: Vec<C32>, snr_db: f64, seed: u64) -> Vec<C32> {
    match sa_gen::add_awgn(&Samples::Complex(x.into()), snr_db, seed) {
        Samples::Complex(v) => v.to_vec(),
        Samples::Real(_) => unreachable!(),
    }
}

/// Bursts of `burst_sym` symbols separated by about `gap_sym` symbols of noise only, each burst
/// with its own symbol phase (0, ½, 0.3 … symbol against the first, to the nearest whole-sample
/// start), noise at `esn0` dB on the bursts and in the gaps.
#[allow(clippy::too_many_arguments)]
pub fn make_bursts(
    kind: Kind,
    sr: f64,
    sps: f64,
    n_bursts: usize,
    burst_sym: usize,
    gap_sym: usize,
    seed: u64,
    esn0: f64,
) -> Case {
    let br = sr / sps;
    let mut rng = Rng::new(seed);
    let gap = (gap_sym as f64 * sps) as usize;
    let mut x: Vec<C32> = vec![C32::new(0.0, 0.0); gap + 37];
    let mut bursts = Vec::new();
    let mut start0 = None;
    for i in 0..n_bursts {
        let (b, symbols) = iq_burst(kind, sr, br, burst_sym, &mut rng);
        // Symbol phase of burst i against burst 0: 0, ½, 0.3, ½, 0.3 … symbol (the nearest
        // whole-sample start; at 2 samples per symbol only 0 or ½ exist).
        let nominal = x.len();
        let target = [0.0, 0.5, 0.3][i.min(1) + usize::from(i >= 2 && i % 2 == 0)];
        let start = match start0 {
            None => nominal,
            Some(s0) => (nominal..nominal + 2 * sps.ceil() as usize + 2)
                .min_by(|&p, &q| {
                    let d = |n: usize| {
                        let f = ((n - s0) as f64 / sps).fract();
                        (f - target).abs().min(1.0 - (f - target).abs())
                    };
                    d(p).total_cmp(&d(q))
                })
                .unwrap(),
        };
        start0.get_or_insert(start);
        x.resize(start, C32::new(0.0, 0.0));
        bursts.push(Burst {
            start,
            len: b.len(),
            symbols,
        });
        x.extend_from_slice(&b);
        x.extend(std::iter::repeat_n(C32::new(0.0, 0.0), gap));
    }
    // Noise at the bursts' Es/N0 (the bursts' amplitude 0.5: power 0.25).
    let rms = (0.25 / 10f64.powf(snr_full(esn0, sr, br) / 10.0)).sqrt();
    let n = sa_gen::white_noise(x.len(), rms, true, seed + 7);
    if let Samples::Complex(nv) = n {
        for (a, b) in x.iter_mut().zip(nv.iter()) {
            *a += *b;
        }
    }
    let y = pd(x, sr);
    Case {
        kind,
        sig: Signal::new(y.into(), sr, "pd-bursts"),
        sr,
        br,
        bursts,
    }
}

/// Result of [`score`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Score {
    /// Expected symbols (whole symbols inside the range and a burst, 2 skipped at each burst
    /// edge and at the range edges).
    pub expected: usize,
    /// Of those, decided once (one instant inside the symbol) and right.
    pub ok: usize,
    /// Expected symbols decided once but wrong.
    pub wrong: usize,
    /// Slips: expected symbols with no instant inside them, or with several.
    pub slips: usize,
    /// Instants of expected symbols farther than ¼ symbol from the centre (information: the
    /// timing at the fragment edges holds the phase of the first / last block).
    pub off_centre: usize,
}

impl Score {
    pub fn rate(&self) -> f64 {
        self.ok as f64 / self.expected.max(1) as f64
    }
}

/// Symbol match of `r` against the case's truth inside `r.range`: the instant `t` belongs to
/// symbol `floor((t − start)/sps)` of the burst it falls in.
pub fn score(c: &Case, r: &FskDemodResult) -> Score {
    let (a, b) = r.range;
    let sps = c.sr / c.br;
    let mut s = Score::default();
    for bu in &c.bursts {
        let n = bu.symbols.len();
        // hits[k]: (instants inside symbol k, last decision right, off centre).
        let mut hits = vec![(0usize, false, false); n];
        let in_expected = |k: usize| -> bool {
            let t0 = bu.start as f64 + k as f64 * sps;
            let t1 = t0 + sps;
            k >= 2
                && k + 2 < n
                && t1 <= (bu.start + bu.len) as f64
                && t0 >= a as f64 + 2.0 * sps
                && t1 <= b as f64 - 2.0 * sps
        };
        for (&t, &sym) in r.instants.iter().zip(&r.symbols) {
            let u = (t - bu.start as f64) / sps;
            if u < 0.0 || u >= n as f64 {
                continue;
            }
            let k = u.floor() as usize;
            hits[k].0 += 1;
            hits[k].1 = bu.symbols[k] == sym;
            hits[k].2 |= (u - k as f64 - 0.5).abs() >= 0.25;
        }
        for (k, &(cnt, right, off)) in hits.iter().enumerate() {
            if !in_expected(k) {
                continue;
            }
            s.expected += 1;
            if off {
                s.off_centre += 1;
            }
            match (cnt, right) {
                (1, true) => s.ok += 1,
                (1, false) => s.wrong += 1,
                _ => s.slips += 1,
            }
        }
    }
    s
}

/// Relative error of the tracked Br against the truth.
pub fn br_rel_err(c: &Case, r: &FskDemodResult) -> f64 {
    (r.timing.br_tracked - c.br) / c.br
}

/// The case's record resampled ×4 (band-limited, zero-phase), the truth's sample indices
/// scaled: the "resample up first" path, the reference for what the signal itself allows
/// (at < 2 samples per symbol a rectangular MFSK / C4FM I/Q signal is aliased already).
pub fn upsampled(c: &Case) -> Case {
    let x = c.sig.samples.as_real().unwrap();
    let r = sa_dsp::resample::Resampler::new(
        c.sr,
        4.0 * c.sr,
        &sa_dsp::resample::ResampleParams::default(),
    );
    let y = r.try_process_real(x, &no_progress).unwrap();
    Case {
        kind: c.kind,
        sig: Signal::new(y.into(), 4.0 * c.sr, "pd x4"),
        sr: 4.0 * c.sr,
        br: c.br,
        bursts: c
            .bursts
            .iter()
            .map(|b| Burst {
                start: 4 * b.start,
                len: 4 * b.len,
                symbols: b.symbols.clone(),
            })
            .collect(),
    }
}

/// `sel` in the ×4 record's samples.
pub fn sel_x4(sel: &Selection) -> Selection {
    match sel.time {
        Some((a, b)) => Selection::default().with_time(4 * a, 4 * b),
        None => *sel,
    }
}

/// Reference result: the ×4 record at the true Br, auto phase.
#[derive(Debug, Clone, Copy)]
pub struct Oracle {
    pub score: Score,
    pub locked: bool,
    pub line_db: f64,
    /// Relative error of the ×4 record's tracked Br.
    pub br_rel: f64,
}

pub fn oracle(c: &Case, sel: &Selection) -> Oracle {
    oracle_at(&upsampled(c), sel, c.br)
}

/// Oracle on an already upsampled case `u` with the Br entered as `br`.
pub fn oracle_at(u: &Case, sel: &Selection, br: f64) -> Oracle {
    let r = u.demod(&sel_x4(sel), &u.params(br));
    Oracle {
        score: score(u, &r),
        locked: r.timing.locked,
        line_db: r.timing.line_db,
        br_rel: br_rel_err(u, &r),
    }
}

/// The samples-per-symbol points of the matrix (both sides of Fd/2 and of the 3-sps switch).
pub const SPS: [f64; 7] = [1.7, 1.8, 1.99, 2.000_01, 2.5, 2.9, 3.0];

/// The signal kinds of the matrix.
pub fn kinds() -> Vec<Kind> {
    vec![
        Kind::Fsk2 { h: 0.5 },
        Kind::Fsk2 { h: 1.0 },
        Kind::Gmsk { bt: 0.5 },
        Kind::Gmsk { bt: 0.3 },
        Kind::Mfsk4 { h: 0.3 },
        Kind::C4fm,
    ]
}

/// Decision tolerance against the oracle: strict (0.1 %) except for multi-level kinds below 2
/// samples per symbol, where the dem's point samples at the record's own rate lose more than
/// the ×4 record (checked strictly in `multilevel_decisions_below_two_sps`).
pub fn decision_tol(c: &Case) -> f64 {
    if c.kind.levels() > 2 && c.sr / c.br < 2.0 {
        0.03
    } else {
        0.001
    }
}

/// Pass criteria of one demodulation against the truth and the oracle: tracked Br within
/// 0.01 % (or 2× the ×4 record's error, bursts), locked where the ×4 record is, rightly (below
/// 3 samples per symbol: the new path; not required for an aliased kind whose mirror Fd − Br
/// is inside the ±2 % search and drifts ≥ 0.1 symbol from the true rate over the fragment —
/// the honest flag there is "not locked"), never locked
/// with a Br off by more than 0.1 %, ≥ 99.9 % right (no worse than the oracle by `tol`), no
/// slips (unless the oracle has them).
pub fn judge_tol(
    id: &str,
    c: &Case,
    r: &FskDemodResult,
    o: &Oracle,
    auto: bool,
    tol: f64,
    fails: &mut Vec<String>,
) -> Score {
    let sc = score(c, r);
    let be = br_rel_err(c, r);
    eprintln!(
        "{id}: tracked {:.4} (true {:.4}, rel {be:+.2e}), line {:.1} dB, locked {}, seg {}, match {:.5} ({}/{}), wrong {}, slips {}, off-centre {} | oracle x4: match {:.5}, slips {}, locked {} ({:.1} dB), rel {:+.2e}",
        r.timing.br_tracked,
        c.br,
        r.timing.line_db,
        r.timing.locked,
        r.timing.segments,
        sc.rate(),
        sc.ok,
        sc.expected,
        sc.wrong,
        sc.slips,
        sc.off_centre,
        o.score.rate(),
        o.score.slips,
        o.locked,
        o.line_db,
        o.br_rel
    );
    if auto {
        let br_tol = 1e-4f64.max(2.0 * o.br_rel.abs());
        if be.abs() > br_tol {
            fails.push(format!(
                "{id}: tracked {} (true {}, mirror {}), rel {be:+.2e} > {br_tol:.1e}",
                r.timing.br_tracked,
                c.br,
                c.sr - c.br
            ));
        }
        // Near 2 samples per symbol the mirror Fd − Br fits the samples as well as the true
        // rate when the keying is aliased at the record's rate (rectangular FSK-2 / MFSK-4 and
        // C4FM: their phase-detector output reaches beyond Fd/2, so the samples do not
        // determine the waveform; the copy shows a clock line at the mirror as strong as the
        // true one, and the eyes of the two timings are alike however far they drift apart —
        // FSK-2 h 1 at 1.99 samples per symbol over 20 s, 965 symbols of drift: 0.649 / 0.651).
        // With the mirror inside the reach of the ±2 % search of the entered Br (+Br/256) the
        // dem then reports "not locked" (mirror ambiguous) — the ×4 record's lock there is not
        // evidence: it follows the entered Br and locks on the mirror as readily when that is
        // entered (965 slips). A band-limited pulse (GMSK) determines the waveform from the
        // samples: the eye and the clock lines tell the mirror apart, lock required.
        let br_in = r.params.br;
        let aliased = matches!(
            c.kind,
            Kind::Fsk2 { .. } | Kind::Mfsk4 { .. } | Kind::Mfsk8 { .. } | Kind::C4fm
        );
        let drift = (c.sr - 2.0 * c.br).abs() * (r.range.1 - r.range.0) as f64 / c.sr;
        let mirror_in_search = aliased
            && ((c.sr - c.br) - br_in).abs() <= (0.02 + 1.0 / 256.0) * br_in
            && drift >= 0.1;
        // Only where the ×4 record's lock is right (its Br within 0.01 %, no slips): a ×4
        // record locked on a wrong Br is no reference.
        let oracle_right = o.locked && o.br_rel.abs() <= 1e-4 && o.score.slips == 0;
        if c.sr / c.br < 3.0 && oracle_right && !r.timing.locked && !mirror_in_search {
            fails.push(format!(
                "{id}: not locked ({:.1} dB; the x4 record is, {:.1} dB)",
                r.timing.line_db, o.line_db
            ));
        }
        if r.timing.locked && be.abs() > 1e-3 {
            fails.push(format!(
                "{id}: FALSE LOCK: reported locked ({:.1} dB) with Br off by {be:+.2e}, {} slips",
                r.timing.line_db, sc.slips
            ));
        }
    }
    let need = 0.999f64.min(o.score.rate() - tol);
    if sc.rate() < need {
        fails.push(format!(
            "{id}: match {:.5} < {need:.5} ({}/{}, wrong {}, slips {}; oracle {:.5})",
            sc.rate(),
            sc.ok,
            sc.expected,
            sc.wrong,
            sc.slips,
            o.score.rate()
        ));
    }
    if sc.slips > o.score.slips {
        fails.push(format!(
            "{id}: {} slips (oracle {})",
            sc.slips, o.score.slips
        ));
    }
    sc
}

/// [`judge_tol`] with [`decision_tol`].
pub fn judge(
    id: &str,
    c: &Case,
    r: &FskDemodResult,
    o: &Oracle,
    auto: bool,
    fails: &mut Vec<String>,
) -> Score {
    judge_tol(id, c, r, o, auto, decision_tol(c), fails)
}

/// One line of the matrix: demodulate with each entered Br error (auto phase) and, at the true
/// Br, with the adopted phase (A off). Returns the failures (empty = pass); prints a row each.
pub fn check_case(c: &Case, sel: &Selection, errs: &[f64], tag: &str) -> Vec<String> {
    let mut fails = Vec::new();
    let sps = c.sr / c.br;
    let u = upsampled(c);
    let mut adopted = None;
    for &e in errs {
        let br = c.br * (1.0 + e);
        // The oracle gets the same entered Br.
        let o = oracle_at(&u, sel, br);
        let r = c.demod(sel, &c.params(br));
        let id = format!("{tag} {} sps {sps:.5} err {e:+.4}", c.kind.name());
        judge(&id, c, &r, &o, true, &mut fails);
        if e == 0.0 {
            adopted = Some((r.timing.phase, o));
        }
    }
    if let Some((ph, o)) = adopted {
        let mut p = c.params(c.br);
        p.auto_phase = false;
        p.phase = ph;
        let r = c.demod(sel, &p);
        let id = format!("{tag} {} sps {sps:.5} manual phase {ph:.4}", c.kind.name());
        judge(&id, c, &r, &o, false, &mut fails);
    }
    fails
}

/// A long fragment near 2 samples per symbol: `secs` seconds of `kind` at `sr` / `br`,
/// Es/N0 30 dB, through the phase detector, each Br of `entered` with auto phase. The true rate
/// and its mirror Fd − Br drift apart by `|Fd − 2·Br|` symbols per second.
///
/// * `require_lock`: the samples tell the mirror apart (a band-limited pulse, or a drift of
///   hundreds of symbols): locked, not mirror-ambiguous, tracked within 0.01 % of the truth
///   (and 0.01 Bd), ≥ 99.9 % right, no slips.
/// * otherwise (aliased keying, where the ×4 record itself tracks between the two or follows
///   the mirror when that is entered): never locked on a wrong rate — either the above, or not
///   locked, reported mirror-ambiguous and following the line nearest the entered Br (on the
///   true rate: no slips).
///
/// Returns the failures.
pub fn long_case(
    kind: Kind,
    sr: f64,
    br: f64,
    secs: f64,
    entered: &[f64],
    seed: u64,
    require_lock: bool,
) -> Vec<String> {
    let c = make(kind, sr, sr / br, (secs * br) as usize, seed, Some(30.0));
    let n = c.sig.samples.len();
    let m = (20.0 * sr / br) as usize;
    let sel = Selection::default().with_time(m, n - m);
    let mut fails = Vec::new();
    for &e in entered {
        let r = c.demod(&sel, &c.params(e));
        let sc = score(&c, &r);
        let id = format!("long {} {br} Bd at {sr} Hz, {secs} s, Br {e}", kind.name());
        eprintln!(
            "{id}: tracked {:.4}, line {:.1} dB, locked {}, mirror ambiguous {}, match {:.5} \
             ({}/{}), slips {}",
            r.timing.br_tracked,
            r.timing.line_db,
            r.timing.locked,
            r.timing.mirror_ambiguous,
            sc.rate(),
            sc.ok,
            sc.expected,
            sc.slips
        );
        let br_ok = (r.timing.br_tracked - br).abs() <= 0.01f64.min(1e-4 * br);
        if r.timing.locked && r.timing.mirror_ambiguous {
            fails.push(format!("{id}: locked and mirror ambiguous at once"));
        }
        if require_lock || r.timing.locked {
            if !r.timing.locked {
                fails.push(format!(
                    "{id}: not locked ({:.1} dB, mirror ambiguous {})",
                    r.timing.line_db, r.timing.mirror_ambiguous
                ));
            }
            if !br_ok {
                fails.push(format!(
                    "{id}: locked {} with tracked {} (true {br}, mirror {})",
                    r.timing.locked,
                    r.timing.br_tracked,
                    sr - br
                ));
            }
            if sc.rate() < 0.999 || sc.slips > 0 {
                fails.push(format!("{id}: match {:.5}, {} slips", sc.rate(), sc.slips));
            }
        } else if !r.timing.mirror_ambiguous {
            fails.push(format!(
                "{id}: not locked but not reported mirror-ambiguous ({:.1} dB)",
                r.timing.line_db
            ));
        } else {
            // Mirror ambiguous: the timing follows one of the two lines at a fixed rate — the
            // one nearest the entered Br (either, for a Br entered midway) — not a rate
            // between them, and without slips against that rate.
            let tol = 0.01f64.min(1e-4 * br);
            let mirror = sr - br;
            let on = |f: f64| (r.timing.br_tracked - f).abs() <= tol;
            let want: Vec<f64> = if ((e - br).abs() - (e - mirror).abs()).abs() <= tol {
                vec![br, mirror]
            } else if (e - br).abs() < (e - mirror).abs() {
                vec![br]
            } else {
                vec![mirror]
            };
            if !want.iter().any(|&f| on(f)) {
                fails.push(format!(
                    "{id}: mirror ambiguous but tracked {} (entered {e}, lines {br} / {mirror})",
                    r.timing.br_tracked
                ));
            }
            if on(br) && sc.slips > 0 {
                fails.push(format!(
                    "{id}: following the true rate with {} slips",
                    sc.slips
                ));
            }
        }
    }
    fails
}
