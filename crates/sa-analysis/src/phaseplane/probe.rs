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
//!   published. A JSON file (`sa demod --probe FILE`) gives the same (`null` entries are
//!   unknown symbols, skipped).
//!
//! # Locating the probe
//! Every equalizer output is correlated against the probe: per run of known symbols (cut
//! into chunks of at most [`PROBE_CHUNK`]) `C_s = Σ z·p*` on the derotated outputs `z`, the
//! detection metric `ρ = Σ|C_s| / √(Σ|z|²·Σ|p|²)` (0…1, phase-blind within a chunk, so a
//! carrier loop that is still slipping does not hide it). A position is a **hit** when
//! `ρ` reaches the threshold ([`Probe::threshold`]: 0.5, raised for short probes so that
//! data alone crosses it with a probability of about 10⁻¹⁰ per symbol) and stays the
//! largest for half a probe span more symbols (at least [`PROBE_GUARD`]: the STANAG 4285
//! sync sequence repeats after 31 symbols, so ρ has a side peak of ≈ 0.55 a period before
//! the true one); hits are at least half a probe apart.
//!
//! # Training on a hit
//! The **phase ambiguity** of the decisions (the carrier loop locks onto any of the
//! constellation's `2π/symmetry` rotations) is resolved by the coherent correlation's phase
//! `arg Σ_s C_s`, rounded to the nearest rotation; a hit whose chunks disagree in phase
//! (`|Σ C_s| < 0.7·Σ|C_s|`: the carrier loop is not locked) is counted but not trained on.
//! The references `a_k = p_k·e^{jφ}` then match the decisions of a correct lock, so the
//! training never fights the carrier loop. Each known symbol of the occurrence is trained
//! on again, from the equalizer input it had (the delay line kept with it), in normalized
//! data-aided LMS: `e = (y·e^{−jθ} − a)·e^{jθ}`, `w ← w − μ_t·e·x*/‖x‖²` with
//! `μ_t =` [`PROBE_MU`] (at least the entered μ; [`PROBE_EPOCHS`] passes over the first
//! trained hit, one fewer over each next, at least one); then the
//! equalizer continues in decision-directed LMS ([`super::Equalizer::force_lms`]). The MER
//! of the probe symbols before the training (the received outputs against the references) is
//! the probe's read-out.
//!
//! **Accuracy target** (unit tests, sa-gen STANAG-4285-like 8-PSK, RRC 0.35, 2400 Bd at
//! 8 kHz through `h = [1, 0.5∠1.2, 0.3∠−2.5]`, 15…25 dB): every frame's probe is found
//! (hits ≥ 95 % of the frames, none on data without a probe), the trained equalizer's MER
//! over the run is at least 1 dB above blind CMA → LMS and it reaches its final MER within
//! 2 frames of the first hit instead of thousands of symbols; at every 45° rotation of the
//! signal the reported rotation steps by 45°.

use std::collections::VecDeque;
use std::f64::consts::TAU;

use sa_core::Complex32;
use sa_dsp::fir::C64;
use serde::{Deserialize, Serialize};

use super::{Constellation, ConstellationKind, Equalizer, Symbol};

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
/// Training step size (normalized LMS) on the probe symbols.
pub const PROBE_MU: f64 = 0.1;
/// A chunk agrees when its own normalized correlation `|C_s| / √(Σ|z|²·Σ|p|²)` reaches this.
pub const PROBE_CHUNK_AGREE: f64 = 0.5;
/// Share of the known symbols in agreeing chunks needed for a hit (a side peak of a
/// repeated part, e.g. the STANAG 4285 sync shifted by its period, has only that part).
pub const PROBE_AGREE: f64 = 0.75;
/// Passes over the first trained hit (one fewer on each next, at least one).
pub const PROBE_EPOCHS: usize = 4;
/// Coherence `|Σ C_s| / Σ|C_s|` needed to train on a hit.
pub const PROBE_COHERENCE: f64 = 0.7;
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
/// Serialized as its symbols (sessions, `--save-probe`), interned again on load.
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

    /// Learn a probe from a demodulation (the app's `From selection…`): the decided points of
    /// the stored symbols of the last pass whose record sample lies in `[s, e)`.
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
        let syms: Vec<&Symbol> = ks.iter().map(|&k| &r.symbols[k]).collect();
        let pts: Vec<Option<Complex32>> = syms
            .iter()
            .map(|s| Some(c.point(u32::from(s.index))))
            .collect();
        let probe = ProbeSymbols::new(&pts)?.intern();
        // The stored symbols carry the exact phase tune; the decisions were made before it.
        let tune = C64::from_polar(1.0, r.params.phase_offset_deg.to_radians()).conj();
        let (mut err, mut refp) = (0.0, 0.0);
        for (s, a) in syms.iter().zip(&pts) {
            let a = a.unwrap_or_default();
            let z = C64::new(f64::from(s.z.re), f64::from(s.z.im)) * tune;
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
            probe,
            first,
            mer_db,
            noisy: mer_db.is_nan() || mer_db < switch,
        })
    }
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
    fn new(name: &'static str, span: usize, known: Vec<(usize, C64)>, conj_too: bool) -> Probe {
        let mut chunks = Vec::new();
        let mut a = 0;
        for i in 1..=known.len() {
            if i == known.len() || known[i].0 != known[i - 1].0 + 1 || i - a >= PROBE_CHUNK {
                chunks.push((a, i));
                a = i;
            }
        }
        let n = known.len().max(1) as f64;
        // ρ of data alone: mean ≈ 0.886·Σ√n_s / N, standard deviation ≈ 0.463/√N; the
        // threshold is 6.5 deviations over the mean (two hypotheses with conj_too).
        let mean = 0.886
            * chunks
                .iter()
                .map(|&(a, b)| ((b - a) as f64).sqrt())
                .sum::<f64>()
            / n;
        let sd = 0.463 / n.sqrt();
        Probe {
            name,
            span,
            known,
            chunks,
            conj_too,
            threshold: (mean + 6.5 * sd).max(PROBE_THRESHOLD),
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
        let (mut ez, mut ep, mut agree) = (0.0, 0.0, 0);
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
            r.sum_abs += c.norm();
            r.coh += c;
        }
        let d = (ez * ep).sqrt();
        if d > 0.0 && d.is_finite() {
            r.rho = r.sum_abs / d;
        }
        r.agree = agree as f64 / self.known.len().max(1) as f64;
        r
    }
}

/// [`Probe::correlate`]: `ρ`, the coherent sum `Σ C_s`, `Σ|C_s|` and the share of the known
/// symbols in chunks that agree on their own.
#[derive(Debug, Clone, Copy, Default)]
struct Corr {
    rho: f64,
    coh: C64,
    sum_abs: f64,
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
    /// The equalizer was trained on it (the chunks agreed in phase).
    pub trained: bool,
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
    /// Occurrences found (all passes).
    pub hits: usize,
    /// Occurrences trained on.
    pub trained: usize,
    /// MER of the probe symbols before training on them, over the hits of the statistics
    /// region (all hits when none is there), dB (NaN without hits).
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
    coh: C64,
    coherent: bool,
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
    /// Candidate: ρ, number of its window's last output, coherent sum, its coherence, conj.
    cand: Option<Cand>,
    /// No new candidate ending before this output number.
    next_from: usize,
    hits: usize,
    trained: usize,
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
            step: PROBE_MU.max(mu),
            sym: f64::from(c.symmetry().max(1)),
            hist: VecDeque::with_capacity(probe.span + probe.guard() + 1),
            probe,
            spare: Vec::new(),
            pushed: 0,
            cand: None,
            next_from: 0,
            hits: 0,
            trained: 0,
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
                if r.rho >= self.probe.threshold
                    && r.agree >= PROBE_AGREE
                    && self.cand.is_none_or(|c| r.rho > c.rho)
                {
                    self.cand = Some(Cand {
                        rho: r.rho,
                        end,
                        coh: r.coh,
                        coherent: r.coh.norm() >= PROBE_COHERENCE * r.sum_abs,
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

    /// Train on the occurrence of candidate `c`.
    fn hit(&mut self, eq: &mut Equalizer, c: Cand) {
        let span = self.probe.span;
        let back = self.pushed - 1 - c.end;
        let Some(start) = self.hist.len().checked_sub(back + span) else {
            return;
        };
        let conj = c.conj;
        let q = TAU / self.sym;
        let k = (c.coh.arg() / q).round();
        let turn = C64::from_polar(1.0, k * q);
        let rotation_deg = (k * q).to_degrees().rem_euclid(360.0);
        let coherent = c.coherent;
        let refs: Vec<(usize, C64)> = self
            .probe
            .known
            .iter()
            .map(|&(k, p)| (start + k, if conj { p.conj() } else { p } * turn))
            .collect();
        let (mut rp, mut ep) = (0.0, 0.0);
        for &(i, a) in &refs {
            rp += a.norm_sqr();
            ep += (self.hist[i].z - a).norm_sqr();
        }
        let mer_db = if ep > 0.0 {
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
        if coherent {
            // Acquisition: the first trained hits go over the probe several times.
            let epochs = PROBE_EPOCHS.saturating_sub(self.trained).max(1);
            'train: for _ in 0..epochs {
                for &(i, a) in &refs {
                    let e = &self.hist[i];
                    if eq.train(&e.x, e.rot, a, self.step) {
                        break 'train;
                    }
                }
            }
            eq.force_lms();
            self.trained += 1;
        }
        self.hits += 1;
        if self.hits.is_multiple_of(self.every) {
            self.list.push(ProbeHit {
                symbol: n,
                rho: c.rho,
                mer_db,
                rotation_deg,
                conj,
                trained: coherent,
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
        assert!((s.threshold() - PROBE_THRESHOLD).abs() < 1e-12);
        let short = Probe::new(
            "t",
            32,
            (0..32).map(|k| (k, C64::new(1.0, 0.0))).collect(),
            false,
        );
        assert!(short.threshold() > 0.65, "{}", short.threshold());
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
        assert!((r.coh.arg() - TAU * 3.0 / 8.0).abs() < 1e-9);
        // The conjugate sequence: only the (real) sync agrees.
        let r = p.correlate(&|k| frame[k].conj(), false);
        assert!(r.agree < PROBE_AGREE, "{r:?}");
    }
}
