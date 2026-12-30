//! Probe-aided training of the adaptive equalizer (P-35 stage 2, P-57…P-60; not in the
//! original SA).
//!
//! Many HF modems send a **known training sequence** (probe) between their data blocks. With
//! a probe the equalizer need not converge blind: wherever the probe is found in the symbol
//! stream it trains in data-aided LMS on the known symbols, and decision-directed LMS (as
//! without training, [`super::equalizer`]) carries the taps over the data between probes.
//!
//! # Probe sources ([`EqTraining`])
//! * **STANAG 4285** (built in, PSK-8 only): the frame of 256 symbols at 2400 Bd is an
//!   80-symbol 2-PSK synchronization sequence, then four blocks of 32 data symbols with a
//!   16-symbol reference block (probe) after each of the first three. The sync sequence is
//!   the m-sequence of `x⁵ + x² + 1` (period 31, `b_n = b_{n−3} ⊕ b_{n−5}`, starting
//!   `0 1 0 1 1`; phase 0 for 0, 180° for 1). The 176 data and probe symbols are scrambled
//!   by the 9-stage generator `x⁹ + x⁴ + 1` (`b_n = b_{n−9} ⊕ b_{n−5}`, all ones at the start
//!   of every frame), three bits per symbol (`b₀ + 2b₁ + 4b₂`, × 45°, added to the symbol's
//!   phase); a probe symbol is 0 before scrambling, so the probes are the scrambling values
//!   at 32…47, 80…95 and 128…143 of the 176. Known per frame: 80 + 3 × 16 = 128 symbols over
//!   the first 224 ([`s4285_known`]). Checked on a real STANAG 4285 record: every one of the
//!   128 symbols matches the frame's repeated decisions (the record's spectrum is not
//!   inverted; the conjugate sequence is tried too, [`Probe::conj_too`]).
//! * **Learned** ([`ProbeSymbols::learn`], the app's `From selection…`, `sa demod
//!   --learn-probe`): the decided symbols of a clean selected stretch (32…256 symbols) become
//!   the probe, e.g. the 112-symbol BPSK probe of a QAM modem whose sequence is not
//!   published; symbols on which the selection's other occurrences in the result disagree
//!   (data caught in the selection) become unknown. A JSON file (`sa demod --probe FILE`)
//!   gives the same (`null` entries are unknown symbols, skipped; a file whose power is more
//!   than [`PROBE_POWER_TOL_DB`] off is scaled to unit power, [`ProbeSymbols::normalized`]).
//!
//! # Locating the probe
//! Every equalizer output is correlated against the probe: per run of known symbols (cut
//! into chunks of at most [`PROBE_CHUNK`]) `C_s = Σ z·p*` on the derotated outputs `z`, the
//! detection metric `ρ = Σ|C_s| / √(Σ|z|²·Σ|p|²)` (0…1, phase-blind within a chunk, so a
//! carrier loop that is still slipping does not hide it). A position is a **hit** when
//! `ρ` reaches the threshold ([`Probe::threshold`]: at least 0.5, set so that data alone
//! reaches it with a probability of at most [`PROBE_PFA`] per position — a bound, from the
//! Gamma tail of `Σ|C_s|²/n_s`, the χ² tail on real (BPSK) data; one chunk of 32 symbols
//! needs 0.85, the S4285 probe 0.53, a 128-symbol probe on BPSK 0.64),
//! the chunks that agree on their own (normalized `|C_s|` ≥ [`PROBE_CHUNK_AGREE`]) hold at
//! least [`PROBE_AGREE`] of the known symbols, and `ρ` stays the largest for half a probe
//! span more symbols (at least [`PROBE_GUARD`]: the STANAG 4285 sync sequence repeats after
//! 31 symbols, so ρ has a side peak of ≈ 0.55 a period before the true one); hits are at
//! least half a probe apart.
//!
//! # Training on a hit
//! The **phase ambiguity** of the decisions (the carrier loop locks onto any of the
//! constellation's `2π/symmetry` rotations) is resolved per chunk: `arg C_s` rounded to the
//! nearest rotation. The hit's rotation is the one with the largest `Σ|C_s|` among the
//! agreeing chunks, and only the agreeing chunks at that rotation are trained on (a carrier
//! slip inside the probe, or data caught in a learned probe, is left out). The references
//! `a_k = p_k·e^{jφ}` match the decisions of a correct lock, so the training never fights
//! the carrier loop. Each such known symbol is trained on again, from the equalizer input it
//! had (the delay line kept with it, rescaled when the input gain jumps to a new level), in
//! normalized data-aided LMS: `e = (y·e^{−jθ} − a)·e^{jθ}`, `w ← w − μ_t·e·x*/‖x‖²` with
//! `μ_t =` [`PROBE_MU`] (at least the entered μ, at most [`PROBE_MU_MAX`]), only where the
//! equalizer itself may adapt (warm-up, fade and outlier guards). [`PROBE_EPOCHS`] passes go
//! over the first trained hit after every (re)start of the equalizer, one fewer over each
//! next, at least one. Then the equalizer continues in decision-directed LMS
//! ([`super::Equalizer::force_lms`]); a training that diverges leaves it restarted in CMA.
//! The MER of the trained probe symbols before the training (the received outputs against
//! the references) is the probe's read-out; the figures are those of the last pass.
//!
//! **Accuracy target** (unit tests, sa-gen STANAG-4285-like 8-PSK, RRC 0.35, 2400 Bd at
//! 8 kHz through `h = [1, 0.5∠1.2, 0.3∠−2.5]`, 15…25 dB, 60 frames): the probe is found and
//! trained in at least 56 of the 59 whole frames and never in data without it, the MER over
//! symbols 1024…4096 is at least 1.5 dB above blind CMA → LMS, the block MER (256 symbols)
//! settles within 1 dB of its final value by block 8 (blind: 12 or later), and the final
//! MER is not more than 0.2 dB below blind's; at every 45° rotation of the signal the
//! decided known symbols are the probe turned by the reported rotation.

use std::collections::VecDeque;
use std::f64::consts::TAU;

use sa_core::Complex32;
use sa_dsp::fir::C64;
use serde::{Deserialize, Serialize};

use super::{Constellation, ConstellationKind, Equalizer};

/// Most symbols of a probe (span, known and unknown).
pub const PROBE_MAX: usize = 256;
/// Fewest known symbols of a probe (shorter ones are found in data too often).
pub const PROBE_MIN_KNOWN: usize = 32;
/// Chunk length of the detection metric (symbols).
pub const PROBE_CHUNK: usize = 32;
/// A candidate hit must stay the largest at least this many symbols (and half the span).
pub const PROBE_GUARD: usize = 8;
/// Lowest detection threshold of `ρ`.
pub const PROBE_THRESHOLD: f64 = 0.5;
/// Bound on the probability that data alone reaches the threshold, per position and
/// hypothesis ([`Probe::threshold`]).
pub const PROBE_PFA: f64 = 1e-10;
/// Training step size (normalized LMS) on the probe symbols (at least the entered μ, at
/// most [`PROBE_MU_MAX`]).
pub const PROBE_MU: f64 = 0.1;
/// Largest training step.
pub const PROBE_MU_MAX: f64 = 0.25;
/// A chunk agrees when its own normalized correlation `|C_s| / √(Σ|z|²·Σ|p|²)` reaches this.
pub const PROBE_CHUNK_AGREE: f64 = 0.5;
/// Share of the known symbols in agreeing chunks needed for a hit (a side peak of a
/// repeated part, e.g. the STANAG 4285 sync shifted by its period, has only that part).
pub const PROBE_AGREE: f64 = 0.75;
/// Passes over the first trained hit after a (re)start of the equalizer (one fewer on each
/// next, at least one).
pub const PROBE_EPOCHS: usize = 4;
/// A learned symbol is kept when the decisions agree with it in at least this share of the
/// probe's other occurrences in the result ([`ProbeSymbols::learn`]).
pub const LEARN_REPEAT: f64 = 0.5;
/// Symbols searched on each side of the selection for other occurrences of a learned probe.
pub const LEARN_SEARCH: usize = 50_000;
/// An occurrence of a learned selection is consistent when its decisions agree with at least
/// this share of the symbols kept; fewer than half consistent: not repeated.
pub const LEARN_CONSISTENT: f64 = 0.8;
/// Chunk length (about) in which a learned selection's other occurrences are matched.
pub const LEARN_CHUNK: usize = 32;
/// Bound on the probability that data alone makes a position an occurrence of a learned
/// selection ([`ProbeSymbols::learn`]).
pub const LEARN_PFA: f64 = 1e-12;
/// A file probe whose known symbols' mean power is further than this from 1 (dB) is
/// scaled to unit power ([`ProbeSymbols::normalized`]).
pub const PROBE_POWER_TOL_DB: f64 = 3.0;
/// Most hits kept in the report (thinned evenly beyond).
pub const PROBE_MAX_HITS: usize = 4096;

/// STANAG 4285 frame length (symbols).
pub const S4285_FRAME: usize = 256;
/// STANAG 4285 known-symbol span: sync 0…79, probes 112…127, 160…175, 208…223.
pub const S4285_SPAN: usize = 224;

/// The known symbols of a STANAG 4285 frame as `(offset, phase index × 45°)`: the
/// 80-symbol sync sequence and the three 16-symbol probes (see the module docs).
pub fn s4285_known() -> Vec<(usize, u8)> {
    let mut out = Vec::with_capacity(128);
    // Sync: x^5 + x^2 + 1, b_n = b_{n-3} ^ b_{n-5}, starting 0 1 0 1 1.
    let mut b: Vec<u8> = vec![0, 1, 0, 1, 1];
    while b.len() < 80 {
        let n = b.len();
        b.push(b[n - 3] ^ b[n - 5]);
    }
    out.extend(b.iter().enumerate().map(|(k, &v)| (k, 4 * v)));
    for (k, v) in s4285_scrambler().into_iter().enumerate() {
        if s4285_is_probe(k) {
            out.push((80 + k, v));
        }
    }
    out
}

/// The 176 scrambling values (phase index × 45°) of a STANAG 4285 frame: x^9 + x^4 + 1,
/// `b_n = b_{n−9} ⊕ b_{n−5}` from all ones, three bits per symbol, `b₀ + 2b₁ + 4b₂`.
pub fn s4285_scrambler() -> Vec<u8> {
    let mut b: Vec<u8> = vec![1; 9];
    while b.len() < 176 * 3 {
        let n = b.len();
        b.push(b[n - 9] ^ b[n - 5]);
    }
    (0..176)
        .map(|k| b[3 * k] | (b[3 * k + 1] << 1) | (b[3 * k + 2] << 2))
        .collect()
}

/// Symbol `k` (0…175) of the scrambled part of a STANAG 4285 frame is a probe symbol.
pub fn s4285_is_probe(k: usize) -> bool {
    k < 176 && (k % 48) >= 32
}

/// The symbols of a probe: up to [`PROBE_MAX`], unknown ones `None`. JSON: `{"symbols":
/// [[re, im], null, …]}` (an optional `"name"` is ignored), points on the demodulator's
/// unit-power constellation. Used in the parameters through its interned [`ProbeId`].
#[derive(Clone, PartialEq)]
pub struct ProbeSymbols {
    syms: Vec<Option<Complex32>>,
}

impl std::fmt::Debug for ProbeSymbols {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ProbeSymbols({} symbols, {} known)",
            self.len(),
            self.known()
        )
    }
}

/// The interned probes ([`ProbeSymbols::intern`]); never shrinks (a few hundred bytes per
/// distinct probe of the session).
static PROBES: std::sync::LazyLock<std::sync::Mutex<Vec<std::sync::Arc<ProbeSymbols>>>> =
    std::sync::LazyLock::new(Default::default);

/// A probe in the demodulator's parameters: a `Copy` handle of interned [`ProbeSymbols`]
/// (so [`super::DemodParams`] stays small and `Copy`); equal handles are equal symbols.
/// Serialized as its symbols (sessions, `--save-probe`), interned again on load. The handle
/// is process-local: its index means nothing in another run and must never be persisted.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProbeId(usize);

impl std::fmt::Debug for ProbeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ProbeId({}: {:?})", self.0, self.symbols())
    }
}

impl ProbeId {
    /// The symbols.
    pub fn symbols(&self) -> std::sync::Arc<ProbeSymbols> {
        let v = PROBES.lock().unwrap_or_else(|e| e.into_inner());
        // Only `intern` makes handles, and the table never shrinks.
        v[self.0].clone()
    }

    /// Number of known symbols.
    pub fn known(&self) -> usize {
        self.symbols().known()
    }
}

impl Serialize for ProbeId {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.symbols().serialize(s)
    }
}

impl<'de> Deserialize<'de> for ProbeId {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(ProbeSymbols::deserialize(d)?.intern())
    }
}

/// What [`ProbeSymbols::learn`] took.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Learned {
    /// The probe.
    pub probe: ProbeId,
    /// Its first stored symbol in the result.
    pub first: usize,
    /// Decision-directed MER of the soft symbols taken, dB.
    pub mer_db: f64,
    /// The MER is below the equalizer's CMA → LMS threshold: some decisions may be wrong.
    pub noisy: bool,
    /// Other occurrences of the selection found in the result (by the decisions).
    pub repeats: usize,
    /// Selected symbols dropped (made unknown) because they do not repeat there (data).
    pub dropped: usize,
}

impl ProbeSymbols {
    /// From symbols (`None` = unknown); errors if longer than [`PROBE_MAX`], with fewer
    /// than [`PROBE_MIN_KNOWN`] known or a non-finite one.
    pub fn new(syms: &[Option<Complex32>]) -> Result<ProbeSymbols, String> {
        if syms.len() > PROBE_MAX {
            return Err(format!(
                "a probe has at most {PROBE_MAX} symbols (got {})",
                syms.len()
            ));
        }
        if let Some(k) = syms
            .iter()
            .position(|v| v.is_some_and(|v| !(v.re.is_finite() && v.im.is_finite())))
        {
            return Err(format!("probe symbol {k} is not a finite number"));
        }
        let p = ProbeSymbols {
            syms: syms.to_vec(),
        };
        if p.known() < PROBE_MIN_KNOWN {
            return Err(format!(
                "a probe needs at least {PROBE_MIN_KNOWN} known symbols (got {})",
                p.known()
            ));
        }
        let power = p.power();
        if power.is_nan() || power <= 0.0 {
            return Err("the probe has no power".into());
        }
        Ok(p)
    }

    /// The handle of these symbols (the same handle for equal symbols).
    pub fn intern(self) -> ProbeId {
        let mut v = PROBES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = v.iter().position(|p| **p == self) {
            return ProbeId(i);
        }
        v.push(std::sync::Arc::new(self));
        ProbeId(v.len() - 1)
    }

    /// Span in symbols (known and unknown).
    pub fn len(&self) -> usize {
        self.syms.len()
    }

    /// `true` without symbols (never for a constructed probe).
    pub fn is_empty(&self) -> bool {
        self.syms.is_empty()
    }

    /// Number of known symbols.
    pub fn known(&self) -> usize {
        self.syms.iter().filter(|v| v.is_some()).count()
    }

    /// Symbol `k` (`None`: unknown or out of range).
    pub fn get(&self, k: usize) -> Option<Complex32> {
        self.syms.get(k).copied().flatten()
    }

    /// The symbols (`None` = unknown).
    pub fn to_vec(&self) -> Vec<Option<Complex32>> {
        self.syms.clone()
    }

    /// The known symbols scaled to unit mean power when their power is further than
    /// [`PROBE_POWER_TOL_DB`] from 1 (a probe file written on another scale would train the
    /// output to that level), with the power found in dB; `None`: kept as they are.
    pub fn normalized(self) -> (ProbeSymbols, Option<f64>) {
        let p = self.power();
        let db = 10.0 * p.log10();
        if !(db.is_finite() && db.abs() > PROBE_POWER_TOL_DB) {
            return (self, None);
        }
        // In f64: a tiny (subnormal) probe would overflow an f32 factor.
        let k = 1.0 / p.sqrt();
        let syms = self
            .syms
            .iter()
            .map(|v| {
                v.map(|v| {
                    Complex32::new((f64::from(v.re) * k) as f32, (f64::from(v.im) * k) as f32)
                })
            })
            .collect();
        (ProbeSymbols { syms }, Some(db))
    }

    /// Mean power of the known symbols (in f64: no underflow of tiny values).
    fn power(&self) -> f64 {
        let n = self.known().max(1) as f64;
        self.syms
            .iter()
            .flatten()
            .map(|v| f64::from(v.re).powi(2) + f64::from(v.im).powi(2))
            .sum::<f64>()
            / n
    }

    /// Learn a probe from a demodulation (the app's `From selection…`): the decided points of
    /// the stored symbols of the last pass whose record sample lies in `[s, e)`. The
    /// selection's other occurrences in the result vote per symbol: a symbol on which fewer
    /// than [`LEARN_REPEAT`] of them agree is data caught in the selection and becomes
    /// unknown. An occurrence (searched up to [`LEARN_SEARCH`] symbols on each side) is a
    /// position where, at one rotation of the constellation, chunks of the selection (about
    /// [`LEARN_CHUNK`] symbols) match the decisions in 60 % or more of their symbols beyond
    /// chance, holding at least [`PROBE_MIN_KNOWN`] symbols whose matches data alone would
    /// reach with a probability of at most [`LEARN_PFA`] (a Chernoff bound); so a selection
    /// of a whole frame (e.g. STANAG 4285's 224 symbols, about half data) keeps its sync and
    /// probes and drops the data. Without another occurrence all symbols are kept.
    pub fn learn(
        r: &super::DemodResult,
        (s, e): (usize, usize),
        sr: f64,
    ) -> Result<Learned, String> {
        let n = r.symbols.len();
        let last = r.pass_starts.last().copied().unwrap_or(0).min(n);
        let ks: Vec<usize> = (last..n)
            .filter(|&k| (s..e).contains(&r.sample_of(k, sr)))
            .collect();
        let Some(&first) = ks.first() else {
            return Err(
                "the selection holds no demodulated symbol: run the demodulation over it first"
                    .into(),
            );
        };
        if ks.len() > PROBE_MAX {
            return Err(format!(
                "the selection holds {} symbols: select at most {PROBE_MAX} (one probe)",
                ks.len()
            ));
        }
        let c = &r.constellation;
        if c.is_unmodulated() {
            return Err("n-Ary 1 makes no decisions".into());
        }
        let len = ks.len();
        if len < PROBE_MIN_KNOWN {
            return Err(format!(
                "a probe needs at least {PROBE_MIN_KNOWN} known symbols (got {len})"
            ));
        }
        let idx: Vec<u32> = r.symbols.iter().map(|s| u32::from(s.index)).collect();
        let sel: Vec<u32> = ks.iter().map(|&k| idx[k]).collect();
        let (repeats, keep) = repeated(c, &idx[last..n], first - last, &sel);
        let dropped = keep.iter().filter(|k| !**k).count();
        let pts: Vec<Option<Complex32>> = sel
            .iter()
            .zip(&keep)
            .map(|(&i, &k)| k.then(|| c.point(i)))
            .collect();
        let probe = ProbeSymbols::new(&pts).map_err(|e| {
            if dropped > 0 {
                format!(
                    "{e}: only {} of the {len} selected symbols repeat",
                    len - dropped
                )
            } else {
                e
            }
        })?;
        // The stored symbols carry the exact phase tune; the decisions were made before it.
        let tune = C64::from_polar(1.0, r.params.phase_offset_deg.to_radians()).conj();
        let (mut err, mut refp) = (0.0, 0.0);
        for (&k, &i) in ks.iter().zip(&sel) {
            let a = c.point(i);
            let z = r.symbols[k].z;
            let z = C64::new(f64::from(z.re), f64::from(z.im)) * tune;
            err += (z - C64::new(f64::from(a.re), f64::from(a.im))).norm_sqr();
            refp += f64::from(a.norm_sqr());
        }
        let mer_db = if err > 0.0 {
            10.0 * (refp / err).log10()
        } else {
            f64::INFINITY
        };
        let switch = Equalizer::new(3, 0.02, c).switch_db();
        Ok(Learned {
            probe: probe.intern(),
            first,
            mer_db,
            noisy: mer_db.is_nan() || mer_db < switch,
            repeats,
            dropped,
        })
    }
}

/// Other occurrences of the decided symbols `sel` (starting at `at` in `d`) in `d`, and per
/// symbol whether at least [`LEARN_REPEAT`] of them agree (all `true` without another
/// occurrence). See [`ProbeSymbols::learn`].
fn repeated(c: &Constellation, d: &[u32], at: usize, sel: &[u32]) -> (usize, Vec<bool>) {
    let len = sel.len();
    let sym = c.symmetry().max(1);
    // The selection turned by each rotation of the constellation.
    let turned: Vec<Vec<u32>> = (0..sym)
        .map(|r| {
            let t = Complex32::from_polar(1.0, (TAU * f64::from(r) / f64::from(sym)) as f32);
            sel.iter().map(|&i| c.decide(c.point(i) * t)).collect()
        })
        .collect();
    let chance = 1.0 / f64::from(c.order().max(2));
    let nc = (len / LEARN_CHUNK).max(1);
    let chunks: Vec<(usize, usize, usize)> = (0..nc)
        .map(|j| {
            let (a, b) = (j * len / nc, (j + 1) * len / nc);
            let need = ((chance + (1.0 - chance) * 0.6) * (b - a) as f64).ceil() as usize;
            (a, b, need)
        })
        .collect();
    let ln_pfa = LEARN_PFA.ln();
    // Best rotation at `o`: (matches over the whole selection, accepted, rotation). The
    // acceptance counts the matching chunks only; the ranking counts every match, so of a
    // true occurrence and a shifted copy whose accepted chunks tie (the STANAG 4285 sync
    // matches itself 31 symbols earlier) the one that also matches the rest (the probes)
    // wins.
    let score = |o: usize| {
        let w = &d[o..o + len];
        (0..sym as usize)
            .map(|r| {
                let t = &turned[r];
                let (mut n, mut m, mut all) = (0usize, 0usize, 0usize);
                for &(a, b, need) in &chunks {
                    let k = (a..b).filter(|&i| t[i] == w[i]).count();
                    all += k;
                    if k >= need {
                        n += b - a;
                        m += k;
                    }
                }
                let ok = n >= PROBE_MIN_KNOWN && ln_binomial_tail(n, m, chance) <= ln_pfa;
                (all, ok, r)
            })
            .max_by_key(|&(all, ok, _)| (ok, all))
            .unwrap_or((0, false, 0))
    };
    let lo = at.saturating_sub(LEARN_SEARCH);
    let hi = (at + len + LEARN_SEARCH).min(d.len());
    let overlaps = |q: usize| q + len > at && q < at + len;
    // Every accepted position, then the best ones at least a probe length apart: a chunk
    // may also match the selection's own symbols shifted (a repeated part such as the
    // STANAG 4285 sync, or a BPSK probe in a larger constellation matching itself in half
    // its symbols at any shift) less than a probe length from a true occurrence.
    let mut cand: Vec<(usize, usize, usize)> = (lo..(hi + 1).saturating_sub(len))
        .filter(|&q| !overlaps(q))
        .filter_map(|q| {
            let (m, ok, r) = score(q);
            ok.then_some((m, q, r))
        })
        .collect();
    cand.sort_by_key(|&(m, q, _)| (std::cmp::Reverse(m), q));
    let mut taken = std::collections::BTreeSet::new();
    let mut occ: Vec<(usize, usize)> = Vec::new();
    for (_, q, r) in cand {
        if taken
            .range(q.saturating_sub(len - 1)..q + len)
            .next()
            .is_none()
        {
            taken.insert(q);
            occ.push((q, r));
        }
    }
    if occ.is_empty() {
        return (0, vec![true; len]);
    }
    let keep: Vec<bool> = (0..len)
        .map(|i| {
            let agree = occ
                .iter()
                .filter(|&&(q, r)| turned[r][i] == d[q + i])
                .count();
            agree as f64 >= LEARN_REPEAT * occ.len() as f64
        })
        .collect();
    // Consistency: most occurrences must agree with most of the symbols kept; otherwise
    // the occurrences are misaligned copies and the vote is meaningless: not repeated.
    let kept = keep.iter().filter(|k| **k).count();
    let consistent = occ
        .iter()
        .filter(|&&(q, r)| {
            let agree = (0..len)
                .filter(|&i| keep[i] && turned[r][i] == d[q + i])
                .count();
            agree as f64 >= LEARN_CONSISTENT * kept as f64
        })
        .count();
    if (consistent as f64) < 0.5 * occ.len() as f64 {
        return (0, vec![true; len]);
    }
    (occ.len(), keep)
}

/// Chernoff bound on `ln P(X ≥ m)` for `X ~ Binomial(n, p)`: `−n·KL(m/n ‖ p)` (0 when `m`
/// is not above the mean).
fn ln_binomial_tail(n: usize, m: usize, p: f64) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let q = m as f64 / n as f64;
    if q <= p {
        return 0.0;
    }
    let a = q * (q / p).ln();
    let b = if q < 1.0 {
        (1.0 - q) * ((1.0 - q) / (1.0 - p)).ln()
    } else {
        0.0
    };
    -(n as f64) * (a + b)
}

#[derive(Serialize, Deserialize)]
struct ProbeJson {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    symbols: Vec<Option<[f32; 2]>>,
}

impl Serialize for ProbeSymbols {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        ProbeJson {
            name: None,
            symbols: self
                .to_vec()
                .iter()
                .map(|v| v.map(|c| [c.re, c.im]))
                .collect(),
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for ProbeSymbols {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let j = ProbeJson::deserialize(d)?;
        let v: Vec<Option<Complex32>> = j
            .symbols
            .iter()
            .map(|s| s.map(|[re, im]| Complex32::new(re, im)))
            .collect();
        ProbeSymbols::new(&v).map_err(serde::de::Error::custom)
    }
}

/// Training of the equalizer ([`super::EqParams::training`]).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EqTraining {
    /// Blind (CMA → decision-directed LMS), as stage 1.
    #[default]
    None,
    /// The built-in STANAG 4285 probe (PSK-8).
    S4285,
    /// A learned or loaded probe.
    Probe(ProbeId),
}

impl EqTraining {
    /// UI / CLI name.
    pub fn name(&self) -> String {
        match self {
            EqTraining::None => "None".into(),
            EqTraining::S4285 => "STANAG 4285".into(),
            EqTraining::Probe(p) => format!("Learned probe ({} symbols)", p.known()),
        }
    }

    /// Why the training cannot run with constellation `c` (`None`: it can, or no training).
    pub fn unavailable(&self, c: &Constellation) -> Option<&'static str> {
        match self {
            EqTraining::S4285 if !(c.kind() == ConstellationKind::Psk && c.order() == 8) => {
                Some("the STANAG 4285 probe needs PSK n-Ary 8")
            }
            _ => None,
        }
    }

    /// The runtime probe for constellation `c` (`None`: no training, or not available).
    pub(crate) fn probe(&self, c: &Constellation) -> Option<Probe> {
        if self.unavailable(c).is_some() {
            return None;
        }
        match self {
            EqTraining::None => None,
            EqTraining::S4285 => Some(Probe::new(
                "STANAG 4285",
                S4285_SPAN,
                s4285_known()
                    .into_iter()
                    .map(|(k, v)| (k, C64::from_polar(1.0, TAU * f64::from(v) / 8.0)))
                    .collect(),
                true,
                false,
            )),
            EqTraining::Probe(id) => {
                let p = id.symbols();
                Some(Probe::new(
                    "learned",
                    p.len(),
                    (0..p.len())
                        .filter_map(|k| {
                            p.get(k)
                                .map(|v| (k, C64::new(f64::from(v.re), f64::from(v.im))))
                        })
                        .collect(),
                    false,
                    is_real(c),
                ))
            }
        }
    }
}

/// A probe at run time: known symbols over a span, their detection chunks and threshold.
#[derive(Debug, Clone)]
pub(crate) struct Probe {
    pub name: &'static str,
    span: usize,
    known: Vec<(usize, C64)>,
    /// Ranges of `known` (contiguous runs cut at [`PROBE_CHUNK`]).
    chunks: Vec<(usize, usize)>,
    /// Also look for the conjugate sequence (a record with its spectrum inverted).
    pub conj_too: bool,
    threshold: f64,
}

impl Probe {
    /// `real`: the data are real (a BPSK constellation), see [`false_alarm_threshold`].
    fn new(
        name: &'static str,
        span: usize,
        known: Vec<(usize, C64)>,
        conj_too: bool,
        real: bool,
    ) -> Probe {
        let mut chunks = Vec::new();
        let mut a = 0;
        for i in 1..=known.len() {
            if i == known.len() || known[i].0 != known[i - 1].0 + 1 || i - a >= PROBE_CHUNK {
                chunks.push((a, i));
                a = i;
            }
        }
        let threshold = false_alarm_threshold(known.len(), chunks.len(), real);
        Probe {
            name,
            span,
            known,
            chunks,
            conj_too,
            threshold,
        }
    }

    /// Symbols a candidate must stay the largest: half the span, at least [`PROBE_GUARD`].
    pub fn guard(&self) -> usize {
        (self.span / 2).max(PROBE_GUARD)
    }

    /// The detection threshold of `ρ`.
    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Known symbols.
    pub fn known(&self) -> usize {
        self.known.len()
    }

    /// The correlation of the window whose symbol `k` is `z(k)` with the probe or its
    /// conjugate.
    fn correlate(&self, z: &dyn Fn(usize) -> C64, conj: bool) -> Corr {
        let mut r = Corr::default();
        let (mut ez, mut ep, mut agree, mut sum_abs) = (0.0, 0.0, 0, 0.0);
        for &(a, b) in &self.chunks {
            let (mut c, mut ez_s, mut ep_s) = (C64::new(0.0, 0.0), 0.0, 0.0);
            for &(k, p) in &self.known[a..b] {
                let p = if conj { p.conj() } else { p };
                let v = z(k);
                c += v * p.conj();
                ez_s += v.norm_sqr();
                ep_s += p.norm_sqr();
            }
            if c.norm() >= PROBE_CHUNK_AGREE * (ez_s * ep_s).sqrt() {
                agree += b - a;
            }
            ez += ez_s;
            ep += ep_s;
            sum_abs += c.norm();
        }
        let d = (ez * ep).sqrt();
        if d > 0.0 && d.is_finite() {
            r.rho = sum_abs / d;
        }
        r.agree = agree as f64 / self.known.len().max(1) as f64;
        r
    }
}

/// The constellation's points lie on one line through 0 (BPSK): its data are real.
fn is_real(c: &Constellation) -> bool {
    let p = c.points();
    let Some(&p0) = p.iter().find(|v| v.norm_sqr() > 0.0) else {
        return false;
    };
    p.iter()
        .all(|v| (v * p0.conj()).im.abs() <= 1e-4 * v.norm() * p0.norm())
}

/// The detection threshold of `ρ` for `n` known symbols in `k` chunks: by Cauchy–Schwarz
/// `ρ ≥ t` on data alone needs `Σ_s |C_s|²/n_s ≥ t²·n`, so `t = √(x/n)` with the tail of
/// that sum at `x` equal to [`PROBE_PFA`] bounds the false-alarm probability per position.
/// For circular data of unit power the sum is Gamma(k) (one chunk: `e^{−t²n}`; 32 symbols
/// 0.85; S4285, 128 in 6 chunks: 0.53; 112 in 4: 0.53). For real data (`real`, BPSK) each
/// term is χ²₁ and the sum χ²_k, a heavier tail (128 symbols in 4 chunks: 0.64 instead of
/// 0.5; it is conservative for a complex probe on real data). At least [`PROBE_THRESHOLD`].
fn false_alarm_threshold(n: usize, k: usize, real: bool) -> f64 {
    let k = k.max(1);
    let tail = |x: f64| {
        if real {
            chi2_tail(k, x)
        } else {
            let mut term = 1.0;
            let mut sum = 1.0;
            for i in 1..k {
                term *= x / i as f64;
                sum += term;
            }
            (-x).exp() * sum
        }
    };
    let (mut lo, mut hi) = (0.0f64, 1000.0f64);
    for _ in 0..100 {
        let m = 0.5 * (lo + hi);
        if tail(m) > PROBE_PFA {
            lo = m;
        } else {
            hi = m;
        }
    }
    (hi / n.max(1) as f64).sqrt().max(PROBE_THRESHOLD)
}

/// `P(χ²_k ≥ x)`: the regularized upper incomplete gamma `Q(k/2, x/2)`, by
/// `Q(a + 1, y) = Q(a, y) + yᵃe^{−y}/Γ(a + 1)` from `Q(1, y) = e^{−y}` or
/// `Q(1/2, y) = erfc(√y)`.
fn chi2_tail(k: usize, x: f64) -> f64 {
    let y = 0.5 * x.max(0.0);
    let (mut a, mut q, mut term) = if k.is_multiple_of(2) {
        // term = y^a e^{−y} / Γ(a + 1) at a = 1.
        (1.0, (-y).exp(), y * (-y).exp())
    } else {
        (
            0.5,
            erfc(y.sqrt()),
            y.sqrt() * (-y).exp() / (0.5 * std::f64::consts::PI.sqrt()),
        )
    };
    while a + 0.5 < 0.5 * k as f64 {
        q += term;
        a += 1.0;
        term *= y / a;
    }
    q.min(1.0)
}

/// Complementary error function (Numerical Recipes' Chebyshev fit, relative error below
/// 1.2·10⁻⁷).
fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t
        * (-z * z - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
            .exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

/// [`Probe::correlate`]: `ρ` and the share of the known symbols in chunks that agree on
/// their own.
#[derive(Debug, Clone, Copy, Default)]
struct Corr {
    rho: f64,
    agree: f64,
}

/// One probe occurrence found.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ProbeHit {
    /// Equalizer output (stored symbol) of the probe's first symbol.
    pub symbol: usize,
    /// Detection metric ρ (0…1).
    pub rho: f64,
    /// MER of the probe symbols before training on them, dB.
    pub mer_db: f64,
    /// Rotation of the decisions against the probe (the carrier loop's lock state), degrees.
    pub rotation_deg: f64,
    /// The conjugate sequence matched (spectrum inverted).
    pub conj: bool,
    /// The equalizer was trained on it (at least one chunk, without divergence).
    pub trained: bool,
    /// Known symbols trained on: those of the chunks that agree on their own at the hit's
    /// rotation (a chunk at another rotation — a carrier slip within the probe — or one that
    /// does not agree is left out).
    pub trained_symbols: usize,
}

/// What the probe training did ([`super::EqReport::probe`]).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ProbeReport {
    /// Probe name (`STANAG 4285`, `learned`).
    pub name: String,
    /// Known symbols of the probe.
    pub known: usize,
    /// Detection threshold of ρ.
    pub threshold: f64,
    /// Occurrences found in the last pass (the one shown; with NonStop the first pass is
    /// not counted).
    pub hits: usize,
    /// Occurrences trained on in the last pass.
    pub trained: usize,
    /// MER of the probe symbols before training on them (the trained chunks), over the
    /// hits of the statistics region (all hits of the last pass when none is there), dB
    /// (NaN without hits).
    pub mer_db: f64,
    /// The hits (at most [`PROBE_MAX_HITS`], thinned evenly).
    pub hit_list: Vec<ProbeHit>,
}

impl ProbeReport {
    /// The probe was found at least once (else the equalizer ran blind).
    pub fn found(&self) -> bool {
        self.hits > 0
    }

    /// One-line summary (UI, CLI).
    pub fn summary(&self) -> String {
        if self.found() {
            format!(
                "Probe {}: {} hits ({} trained), MER on the probe {:.1} dB",
                self.name, self.hits, self.trained, self.mer_db
            )
        } else {
            format!("Probe {} not found: blind equalizer (CMA → LMS)", self.name)
        }
    }
}

/// One equalizer output kept for the probe search.
#[derive(Debug, Clone)]
struct Entry {
    z: C64,
    x: Vec<C64>,
    rot: C64,
    ok: bool,
    n: usize,
}

/// A candidate hit.
#[derive(Debug, Clone, Copy)]
struct Cand {
    rho: f64,
    end: usize,
    conj: bool,
}

/// The probe search and training during a demodulation (see the module docs).
#[derive(Debug, Clone)]
pub(crate) struct ProbeTrainer {
    probe: Probe,
    step: f64,
    sym: f64,
    hist: VecDeque<Entry>,
    spare: Vec<Vec<C64>>,
    /// Outputs pushed in this pass (the newest has number `pushed − 1`).
    pushed: usize,
    /// Candidate: ρ, number of its window's last output, conj.
    cand: Option<Cand>,
    /// No new candidate ending before this output number.
    next_from: usize,
    hits: usize,
    trained: usize,
    /// Hits trained on since the equalizer's last (re)start (the acquisition passes,
    /// [`PROBE_EPOCHS`]) and that start ([`Equalizer::generation`]).
    acq: usize,
    acq_gen: u64,
    list: Vec<ProbeHit>,
    every: usize,
    /// MER accumulators (reference power, error power): statistics region, all.
    acc: [(f64, f64); 2],
    stats_from: usize,
}

impl ProbeTrainer {
    /// Trainer for `probe` on constellation `c`, entered step `mu`.
    pub fn new(probe: Probe, c: &Constellation, mu: f64) -> ProbeTrainer {
        ProbeTrainer {
            step: PROBE_MU.max(mu).min(PROBE_MU_MAX),
            sym: f64::from(c.symmetry().max(1)),
            hist: VecDeque::with_capacity(probe.span + probe.guard() + 1),
            probe,
            spare: Vec::new(),
            pushed: 0,
            cand: None,
            next_from: 0,
            hits: 0,
            trained: 0,
            acq: 0,
            acq_gen: 0,
            list: Vec::new(),
            every: 1,
            acc: [(0.0, 0.0); 2],
            stats_from: 0,
        }
    }

    /// Statistics from equalizer output `n` on.
    pub fn set_stats_from(&mut self, n: usize) {
        self.stats_from = n;
    }

    /// A new pass: the figures of the report start again (they are the last pass's).
    pub fn new_pass(&mut self) {
        self.hits = 0;
        self.trained = 0;
        self.list.clear();
        self.every = 1;
        self.acc = [(0.0, 0.0); 2];
    }

    /// The input gain changed at once by `k` (a new level, [`Equalizer::scale_line`]): the
    /// kept delay lines follow, so a hit trains on strobes at the gain of the taps.
    pub fn scale_lines(&mut self, k: f64) {
        for e in &mut self.hist {
            e.x.iter_mut().for_each(|v| *v *= k);
        }
    }

    /// A new pass or a reset: the kept outputs no longer follow on.
    pub fn clear(&mut self) {
        while let Some(e) = self.hist.pop_front() {
            self.spare.push(e.x);
        }
        self.pushed = 0;
        self.cand = None;
        self.next_from = 0;
    }

    /// One equalizer output `n`: derotated output `z`, the derotation `rot` it had, the
    /// delay line `x` that made it (`line`), `ok` when it may be trained on (a strobe of the
    /// record, no fade or impulse in the line). A hit trains `eq`.
    pub fn push(&mut self, eq: &mut Equalizer, z: C64, rot: C64, ok: bool, n: usize) {
        let mut x = self.spare.pop().unwrap_or_default();
        eq.line_x(&mut x);
        self.hist.push_back(Entry { z, x, rot, ok, n });
        let cap = self.probe.span + self.probe.guard();
        while self.hist.len() > cap {
            if let Some(e) = self.hist.pop_front() {
                self.spare.push(e.x);
            }
        }
        self.pushed += 1;
        let span = self.probe.span;
        let len = self.hist.len();
        let end = self.pushed - 1;
        if len >= span && end >= self.next_from {
            let start = len - span;
            if self.hist.range(start..).all(|e| e.ok) {
                let hist = &self.hist;
                let z = |k: usize| hist[start + k].z;
                let mut best = (self.probe.correlate(&z, false), false);
                if self.probe.conj_too {
                    let b = self.probe.correlate(&z, true);
                    if b.rho > best.0.rho {
                        best = (b, true);
                    }
                }
                let (r, conj) = best;
                if r.rho > self.probe.threshold
                    && r.agree >= PROBE_AGREE
                    && self.cand.is_none_or(|c| r.rho > c.rho)
                {
                    self.cand = Some(Cand {
                        rho: r.rho,
                        end,
                        conj,
                    });
                }
            }
        }
        if let Some(c) = self.cand
            && end >= c.end + self.probe.guard()
        {
            self.cand = None;
            self.next_from = c.end + span / 2 + 1;
            self.hit(eq, c);
        }
    }

    /// Train on the occurrence of candidate `c`. Each chunk's rotation is its own
    /// `arg C_s` rounded to `2π/symmetry`; the hit's rotation is the one with the largest
    /// `Σ|C_s|` among the chunks that agree on their own, and only those chunks at that
    /// rotation are trained on (a carrier slip inside the probe, or data caught in a learned
    /// probe, is left out).
    fn hit(&mut self, eq: &mut Equalizer, c: Cand) {
        let span = self.probe.span;
        let back = self.pushed - 1 - c.end;
        let Some(start) = self.hist.len().checked_sub(back + span) else {
            return;
        };
        let conj = c.conj;
        let q = TAU / self.sym;
        let sym = self.sym as usize;
        let pk = |p: C64| if conj { p.conj() } else { p };
        // Per chunk: (rotation index, |C_s|, agrees).
        let chunks: Vec<(usize, f64, bool)> = self
            .probe
            .chunks
            .iter()
            .map(|&(a, b)| {
                let (mut cs, mut ez, mut ep) = (C64::new(0.0, 0.0), 0.0, 0.0);
                for &(k, p) in &self.probe.known[a..b] {
                    let (v, p) = (self.hist[start + k].z, pk(p));
                    cs += v * p.conj();
                    ez += v.norm_sqr();
                    ep += p.norm_sqr();
                }
                let r = ((cs.arg() / q).round() as i64).rem_euclid(sym as i64) as usize;
                (
                    r,
                    cs.norm(),
                    cs.norm() >= PROBE_CHUNK_AGREE * (ez * ep).sqrt(),
                )
            })
            .collect();
        let mut weight = vec![0.0; sym];
        for &(r, m, ok) in &chunks {
            if ok {
                weight[r] += m;
            }
        }
        let rot = (0..sym)
            .max_by(|&a, &b| weight[a].total_cmp(&weight[b]))
            .unwrap_or(0);
        let turn = C64::from_polar(1.0, rot as f64 * q);
        let rotation_deg = (rot as f64 * q).to_degrees();
        let mut refs: Vec<(usize, C64)> = Vec::new();
        for (&(a, b), &(r, _, ok)) in self.probe.chunks.iter().zip(&chunks) {
            if ok && r == rot {
                refs.extend(
                    self.probe.known[a..b]
                        .iter()
                        .map(|&(k, p)| (start + k, pk(p) * turn)),
                );
            }
        }
        let (mut rp, mut ep) = (0.0, 0.0);
        for &(i, a) in &refs {
            rp += a.norm_sqr();
            ep += (self.hist[i].z - a).norm_sqr();
        }
        let mer_db = if refs.is_empty() {
            f64::NAN
        } else if ep > 0.0 {
            10.0 * (rp / ep).log10()
        } else {
            f64::INFINITY
        };
        let n = self.hist[start].n;
        let region = usize::from(n >= self.stats_from);
        self.acc[0].0 += rp * region as f64;
        self.acc[0].1 += ep * region as f64;
        self.acc[1].0 += rp;
        self.acc[1].1 += ep;
        // The acquisition passes start again after every restart of the equalizer.
        if eq.generation() != self.acq_gen {
            self.acq_gen = eq.generation();
            self.acq = 0;
        }
        let mut trained = false;
        if !refs.is_empty() {
            // Acquisition: the first trained hits go over the probe several times.
            let epochs = PROBE_EPOCHS.saturating_sub(self.acq).max(1);
            let mut diverged = false;
            'train: for _ in 0..epochs {
                for &(i, a) in &refs {
                    let e = &self.hist[i];
                    if eq.train(&e.x, e.rot, a, self.step) {
                        diverged = true;
                        break 'train;
                    }
                }
            }
            if diverged {
                // Restarted at the centre spike in CMA: the next hit acquires again.
                self.acq_gen = eq.generation();
                self.acq = 0;
            } else {
                eq.force_lms();
                self.acq += 1;
                self.trained += 1;
                trained = true;
            }
        }
        self.hits += 1;
        if self.hits.is_multiple_of(self.every) {
            self.list.push(ProbeHit {
                symbol: n,
                rho: c.rho,
                mer_db,
                rotation_deg,
                conj,
                trained,
                trained_symbols: if trained { refs.len() } else { 0 },
            });
            if self.list.len() > PROBE_MAX_HITS {
                self.every *= 2;
                let mut i = 0;
                self.list.retain(|_| {
                    i += 1;
                    i % 2 == 0
                });
            }
        }
    }

    /// The report of the run.
    pub fn report(&self) -> ProbeReport {
        let (r, e) = if self.acc[0].0 > 0.0 {
            self.acc[0]
        } else {
            self.acc[1]
        };
        ProbeReport {
            name: self.probe.name.into(),
            known: self.probe.known(),
            threshold: self.probe.threshold(),
            hits: self.hits,
            trained: self.trained,
            mer_db: if r <= 0.0 {
                f64::NAN
            } else if e > 0.0 {
                10.0 * (r / e).log10()
            } else {
                f64::INFINITY
            },
            hit_list: self.list.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn s4285_sequences() {
        let k = s4285_known();
        assert_eq!(k.len(), 128);
        // Sync: an m-sequence of period 31, 2-PSK.
        let sync: Vec<u8> = k[..80].iter().map(|&(_, v)| v).collect();
        assert!(sync.iter().all(|&v| v == 0 || v == 4));
        assert!((0..49).all(|i| sync[i] == sync[i + 31]));
        assert_eq!(
            sync.iter()
                .map(|v| char::from(b'0' + v))
                .collect::<String>(),
            "04044004444400044044404040000400404400444440004404440404000040040440044444000440"
        );
        // The three probes as found on a real record (frame-repeated decisions).
        let probe = |o: usize| {
            k.iter()
                .filter(|&&(i, _)| (o..o + 16).contains(&i))
                .map(|&(_, v)| char::from(b'0' + v))
                .collect::<String>()
        };
        assert_eq!(probe(112), "3455270134010014");
        assert_eq!(probe(160), "1135413003415031");
        assert_eq!(probe(208), "2500542715370074");
        assert_eq!(k.last().map(|&(i, _)| i), Some(S4285_SPAN - 1));
    }

    #[test]
    fn probe_symbols_limits_and_json() {
        let pts: Vec<Option<Complex32>> = (0..40)
            .map(|k| (k != 5).then(|| Complex32::new(if k % 3 == 0 { 1.0 } else { -1.0 }, 0.0)))
            .collect();
        let p = ProbeSymbols::new(&pts).unwrap();
        assert_eq!((p.len(), p.known()), (40, 39));
        assert_eq!(p.get(5), None);
        assert_eq!(p.get(6), Some(Complex32::new(1.0, 0.0)));
        let j = serde_json::to_string(&p).unwrap();
        assert!(j.contains("null"), "{j}");
        let q: ProbeSymbols = serde_json::from_str(&j).unwrap();
        assert_eq!(p, q);
        // A named file loads too.
        let named = format!("{{\"name\": \"x\", {}", &j[1..]);
        assert_eq!(serde_json::from_str::<ProbeSymbols>(&named).unwrap(), p);
        assert!(ProbeSymbols::new(&pts[..20]).is_err());
        assert!(ProbeSymbols::new(&vec![Some(Complex32::new(1.0, 0.0)); PROBE_MAX + 1]).is_err());
        let mut bad = pts.clone();
        bad[0] = Some(Complex32::new(f32::NAN, 0.0));
        assert!(ProbeSymbols::new(&bad).is_err());
        // Interned: equal symbols, equal handles; training round trip.
        let id = p.clone().intern();
        assert_eq!(id, q.intern());
        assert_eq!(*id.symbols(), p);
        let t = EqTraining::Probe(id);
        let j = serde_json::to_string(&t).unwrap();
        assert_eq!(serde_json::from_str::<EqTraining>(&j).unwrap(), t);
        assert_eq!(
            serde_json::to_string(&EqTraining::S4285).unwrap(),
            "\"s4285\""
        );
    }

    #[test]
    fn thresholds_follow_the_probe_length() {
        let c = Constellation::new(ConstellationKind::Psk, 8);
        let s = EqTraining::S4285.probe(&c).unwrap();
        assert_eq!(s.known(), 128);
        assert_eq!(s.chunks.len(), 6);
        // The Gamma(6) tail at 128 symbols: 0.533 (PFA 1e-10 per position).
        assert!((s.threshold() - 0.533).abs() < 0.005, "{}", s.threshold());
        let short = Probe::new(
            "t",
            32,
            (0..32).map(|k| (k, C64::new(1.0, 0.0))).collect(),
            false,
            false,
        );
        assert!(short.threshold() > 0.84, "{}", short.threshold());
        // Real data (BPSK): χ²_k tails, heavier than the circular Gamma(k).
        assert!((chi2_tail(1, 3.841_459) - 0.05).abs() < 1e-6);
        assert!((chi2_tail(2, 10.0) - (-5.0f64).exp()).abs() < 1e-12);
        assert!((chi2_tail(3, 7.814_728) - 0.05).abs() < 1e-6);
        assert!((chi2_tail(4, 9.487_729) - 0.05).abs() < 1e-6);
        let b = Constellation::new(ConstellationKind::Psk, 2);
        assert!(is_real(&b) && !is_real(&Constellation::new(ConstellationKind::Psk, 4)));
        let known: Vec<(usize, C64)> = (0..128).map(|k| (k, C64::new(1.0, 0.0))).collect();
        let real = Probe::new("t", 128, known.clone(), false, true);
        let circ = Probe::new("t", 128, known, false, false);
        assert!(
            (real.threshold() - 0.642).abs() < 0.005,
            "{}",
            real.threshold()
        );
        assert!(
            (circ.threshold() - PROBE_THRESHOLD).abs() < 0.02,
            "{}",
            circ.threshold()
        );
        // S4285 needs PSK-8.
        let q = Constellation::new(ConstellationKind::Psk, 4);
        assert!(EqTraining::S4285.probe(&q).is_none());
        assert!(EqTraining::S4285.unavailable(&q).is_some());
    }

    /// ρ of random 8-PSK data stays far below the threshold; the probe in it gives 1.
    #[test]
    fn detection_metric_on_data_and_probe() {
        let c = Constellation::new(ConstellationKind::Psk, 8);
        let p = EqTraining::S4285.probe(&c).unwrap();
        let mut x = 12345u64;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let data: Vec<C64> = (0..20_000)
            .map(|_| C64::from_polar(1.0, TAU * (rnd() % 8) as f64 / 8.0))
            .collect();
        let mut max: f64 = 0.0;
        for s in 0..data.len() - S4285_SPAN {
            for conj in [false, true] {
                max = max.max(p.correlate(&|k| data[s + k], conj).rho);
            }
        }
        assert!(max < 0.4, "ρ on data {max}");
        let mut frame = data[..S4285_SPAN].to_vec();
        for &(k, v) in &p.known {
            frame[k] = v * C64::from_polar(1.0, TAU * 3.0 / 8.0);
        }
        let r = p.correlate(&|k| frame[k], false);
        assert!((r.rho - 1.0).abs() < 1e-9);
        assert!((r.agree - 1.0).abs() < 1e-12);
        // The conjugate sequence: only the (real) sync agrees.
        let r = p.correlate(&|k| frame[k].conj(), false);
        assert!(r.agree < PROBE_AGREE, "{r:?}");
    }

    fn rnd(seed: u64) -> impl FnMut() -> u64 {
        let mut x = seed | 1;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        }
    }

    /// Feed the trainer `z` (derotation 1, an empty delay line) and return its hits.
    fn hits_of(probe: Probe, c: &Constellation, z: &[C64]) -> Vec<ProbeHit> {
        let mut eq = Equalizer::new(3, 0.02, c);
        let mut t = ProbeTrainer::new(probe, c, 0.02);
        for (n, &v) in z.iter().enumerate() {
            t.push(&mut eq, v, C64::new(1.0, 0.0), true, n);
        }
        t.report().hit_list
    }

    /// Review finding: a carrier slip inside the probe (the S4285 sync at 0°, the probes at
    /// +45°) trains only the sync's chunks at their rotation; two learned chunks 90° apart
    /// train only one of them, never at a rotation between.
    #[test]
    fn slip_inside_the_probe_trains_one_rotation() {
        let c = Constellation::new(ConstellationKind::Psk, 8);
        let mut r = rnd(5);
        let mut data = |n: usize| -> Vec<C64> {
            (0..n)
                .map(|_| C64::from_polar(1.0, TAU * (r() % 8) as f64 / 8.0))
                .collect()
        };
        let p = EqTraining::S4285.probe(&c).unwrap();
        let mut z = data(300);
        let mut frame = data(S4285_SPAN);
        for &(k, v) in &p.known {
            frame[k] = if k < 80 {
                v
            } else {
                v * C64::from_polar(1.0, TAU / 8.0)
            };
        }
        z.extend(frame);
        z.extend(data(300));
        let h = hits_of(p, &c, &z);
        assert_eq!(h.len(), 1, "{h:?}");
        assert_eq!((h[0].symbol, h[0].rotation_deg), (300, 0.0));
        assert!(h[0].trained && h[0].trained_symbols == 80, "{h:?}");
        // A learned probe of two chunks, the second turned by 90°.
        let pts = data(64);
        let syms: Vec<Option<Complex32>> = pts
            .iter()
            .map(|v| Some(Complex32::new(v.re as f32, v.im as f32)))
            .collect();
        let id = ProbeSymbols::new(&syms).unwrap().intern();
        let p = EqTraining::Probe(id).probe(&c).unwrap();
        let mut z = data(200);
        z.extend(pts.iter().enumerate().map(
            |(k, &v)| {
                if k < 32 { v } else { v * C64::new(0.0, 1.0) }
            },
        ));
        z.extend(data(200));
        let h = hits_of(p, &c, &z);
        assert_eq!(h.len(), 1, "{h:?}");
        assert!(
            h[0].rotation_deg == 0.0 || h[0].rotation_deg == 90.0,
            "{h:?}"
        );
        assert_eq!(h[0].trained_symbols, 32);
    }

    /// Review finding: a short probe (one chunk of 32) is not found in long random data
    /// (threshold 0.85: e^{−0.85²·32} ≈ 1e-10 per position).
    #[test]
    fn short_probe_threshold_on_random_data() {
        let c = Constellation::new(ConstellationKind::Psk, 8);
        let mut r = rnd(17);
        let pts: Vec<Option<Complex32>> = (0..32)
            .map(|_| {
                Some(Complex32::from_polar(
                    1.0,
                    (TAU * (r() % 8) as f64 / 8.0) as f32,
                ))
            })
            .collect();
        let id = ProbeSymbols::new(&pts).unwrap().intern();
        let p = EqTraining::Probe(id).probe(&c).unwrap();
        assert!((p.threshold() - 0.848).abs() < 0.01, "{}", p.threshold());
        let data: Vec<C64> = (0..1_000_000)
            .map(|_| C64::from_polar(1.0, TAU * (r() % 8) as f64 / 8.0))
            .collect();
        let max = (0..data.len() - 32)
            .map(|s| p.correlate(&|k| data[s + k], false).rho)
            .fold(0.0, f64::max);
        assert!(max < p.threshold() - 0.05, "{max}");
        assert!(hits_of(p, &c, &data[..200_000]).is_empty());
    }

    /// Review finding: a probe file on another scale is brought to unit power (with the
    /// power found); one within 3 dB (a QAM probe on inner points) is kept.
    #[test]
    fn file_probes_are_normalized() {
        let ten: Vec<Option<Complex32>> = (0..40)
            .map(|k| Some(Complex32::new(if k % 3 == 0 { 10.0 } else { -10.0 }, 0.0)))
            .collect();
        let (p, db) = ProbeSymbols::new(&ten).unwrap().normalized();
        assert!((db.unwrap() - 20.0).abs() < 1e-6);
        assert!((p.get(0).unwrap().re - 1.0).abs() < 1e-6);
        let inner: Vec<Option<Complex32>> = (0..40)
            .map(|_| Some(Complex32::new(0.514, 0.514)))
            .collect();
        let q = ProbeSymbols::new(&inner).unwrap();
        let (q2, db) = q.clone().normalized();
        assert!(db.is_none() && q2 == q);
        // A probe without power is refused, also when its values underflow f32 (1e-50) or
        // only their squares would (1e-25: kept, power taken in f64, scaled to unit).
        let zero = vec![Some(Complex32::new(0.0, 0.0)); 40];
        assert_eq!(
            ProbeSymbols::new(&zero).unwrap_err(),
            "the probe has no power"
        );
        let j = |v: &str| format!("{{\"symbols\": [{}]}}", vec![v; 40].join(", "));
        let e = serde_json::from_str::<ProbeSymbols>(&j("[1e-50, 0]")).unwrap_err();
        assert!(e.to_string().contains("the probe has no power"), "{e}");
        let tiny = serde_json::from_str::<ProbeSymbols>(&j("[1e-25, -1e-25]")).unwrap();
        let (t, db) = tiny.normalized();
        assert!((db.unwrap() + 497.0).abs() < 0.1, "{db:?}");
        assert!((t.get(0).unwrap().norm() - 1.0).abs() < 1e-5);
        let sub = serde_json::from_str::<ProbeSymbols>(&j("[1e-40, 0]")).unwrap();
        assert!((sub.normalized().0.get(0).unwrap().re - 1.0).abs() < 1e-3);
    }

    /// `repeated`: occurrences that each match a different half of the selection vote every
    /// symbol in (2 of 4) while each agrees with only half of them: not repeated. Whole
    /// copies: all kept; copies with the second half data: that half dropped.
    #[test]
    fn repeated_needs_consistent_occurrences() {
        let c = Constellation::new(ConstellationKind::Psk, 8);
        let mut r = rnd(23);
        let mut d: Vec<u32> = (0..2000).map(|_| (r() % 8) as u32).collect();
        let sel: Vec<u32> = d[100..164].to_vec();
        let put = |d: &mut Vec<u32>, at: usize, a: usize, b: usize| {
            d[at + a..at + b].copy_from_slice(&sel[a..b]);
        };
        let mut half = d.clone();
        for (at, (a, b)) in [
            (400, (0, 32)),
            (700, (0, 32)),
            (1000, (32, 64)),
            (1300, (32, 64)),
        ] {
            put(&mut half, at, a, b);
        }
        assert_eq!(repeated(&c, &half, 100, &sel), (0, vec![true; 64]));
        let mut whole = d.clone();
        for at in [400, 700, 1000, 1300] {
            put(&mut whole, at, 0, 64);
        }
        assert_eq!(repeated(&c, &whole, 100, &sel), (4, vec![true; 64]));
        for at in [400, 700, 1000, 1300] {
            put(&mut d, at, 0, 32);
        }
        let (n, keep) = repeated(&c, &d, 100, &sel);
        assert_eq!(n, 4);
        assert!(keep[..32].iter().all(|k| *k));
        // Data agree by chance (1/8) in 2 of 4 copies now and then.
        assert!(keep[32..].iter().filter(|k| **k).count() <= 5, "{keep:?}");
    }
}
