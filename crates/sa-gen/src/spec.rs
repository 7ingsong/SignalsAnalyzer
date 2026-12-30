//! Generator settings shared by the app's Signal Generator dialog and `sa gen` (GEN-1, GEN-2).
//!
//! [`GenSpec`] is the one description of a test signal: the dialog edits it, the CLI builds it
//! from its flags, and both call [`generate`]. Every field maps to one `sa gen` flag
//! ([`GenSpec::to_cli_args`] writes them, [`GenSpec::parse_args`] reads them back), so a
//! signal made in the app can be reproduced exactly from the command line (CLI parity) and the
//! document records the command in its operation ([`GenSpec::op_params`]).
//!
//! Signal kinds (GEN-1): PSK-N and QAM-16/32/64 with rectangular, RRC (α) or Gaussian (B·T)
//! pulses (plus OQPSK, multipath, Doppler), π/4-DQPSK, MSK / GMSK (B·T), FSK / MFSK-N
//! (shift, levels), GFSK (h, B·T), C4FM, OFDM with a cyclic prefix (N channels, spacing
//! Fd/LU, Br = Fd/(LU+LG), pilots, service symbols, offset), pseudo-OFDM, the parallel
//! multitone (on/off tones on an orthogonal grid, T-25), tones and noise;
//! any of them with added tones and white Gaussian noise at an SNR.
//!
//! **SNR** is the full-band SNR of [`crate::add_awgn`] (signal power over the noise power in
//! `[0, sr/2]` for real, `[−sr/2, sr/2]` for complex output), not Es/N0.

use std::f64::consts::TAU;

use sa_core::{Complex32, Samples};
use serde::{Deserialize, Serialize};

use crate::ofdm::{multitone_grid_impl, ofdm_impl, pseudo_ofdm_impl};
use crate::progress::{Cancelled, Progress, Ticker};
use crate::{
    Constellation, FmParams, FreqPulse, FskParams, MskParams, MultitoneGridParams, OfdmModulation,
    OfdmParams, PseudoOfdmParams, Psk, PskParams, Pulse, Rng, ShapedExtra, ShapedParams,
    ToneKeying,
};

/// Largest number of output samples [`generate`] accepts (2²⁸ ≈ 268 M: 1 GiB real,
/// 2 GiB complex).
pub const MAX_SAMPLES: usize = 1 << 28;

/// Default RMS of a multitone grid (`sa gen multitone`, the dialog).
pub const MULTITONE_AMP: f64 = 0.1;
/// Largest sample rate / Fd accepted, Hz.
pub const MAX_RATE: f64 = 1e12;
/// Largest FSK `--levels`.
pub const MAX_LEVELS: u32 = 65536;
/// Largest pseudo-OFDM `--tones`.
pub const MAX_TONES: usize = 4096;
/// Largest OFDM LU / LG (samples at Fd).
pub const MAX_OFDM_LEN: usize = 1 << 20;
/// Largest number of OFDM symbol × channel values held while generating (1 GiB).
pub const MAX_OFDM_CELLS: usize = 1 << 26;

/// Signal kind (the positional argument of `sa gen`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GenKind {
    /// Sine tone at `freq`.
    Tone,
    /// White Gaussian noise with RMS `amp`.
    Noise,
    /// PSK-N (`order`, default 4) at carrier `freq`, symbol rate `baud`, pulse `pulse`.
    Psk,
    /// QAM-16/32/64 (`order`, default 16).
    Qam,
    /// BPSK (same as `psk --order 2`).
    Bpsk,
    /// QPSK (same as `psk --order 4`).
    Qpsk,
    /// 8-PSK (same as `psk --order 8`).
    Psk8,
    /// 16-QAM (same as `qam --order 16`).
    Qam16,
    /// π/4-DQPSK.
    Pi4Dqpsk,
    /// MSK.
    Msk,
    /// GMSK with B·T `bt`.
    Gmsk,
    /// Continuous-phase FSK/MFSK: `levels` tones spaced by `shift` Hz around `freq`.
    Fsk,
    /// APCO-25-like C4FM at `freq`: 4800 Bd, ±600/±1800 Hz, raised cosine α 0.2.
    C4fm,
    /// Binary GFSK: index `h`, Gaussian B·T `bt`.
    Gfsk,
    /// OFDM with a cyclic prefix ([`OfdmSpec`]).
    Ofdm,
    /// Pseudo-OFDM without CP (MT-63-like): `tones` tones spaced `shift` Hz from `freq`, DBPSK
    /// at `baud` with a half-sine envelope.
    PseudoOfdm,
    /// Parallel multitone (T-25): `tones` positions on the orthogonal grid `freq + c·baud`
    /// (spacing = Br), `active` of them on per symbol, `keying` rect / smooth, `offset`.
    Multitone,
}

impl GenKind {
    /// Every kind, CLI order.
    pub const ALL: [GenKind; 17] = [
        GenKind::Tone,
        GenKind::Noise,
        GenKind::Psk,
        GenKind::Qam,
        GenKind::Bpsk,
        GenKind::Qpsk,
        GenKind::Psk8,
        GenKind::Qam16,
        GenKind::Pi4Dqpsk,
        GenKind::Msk,
        GenKind::Gmsk,
        GenKind::Fsk,
        GenKind::C4fm,
        GenKind::Gfsk,
        GenKind::Ofdm,
        GenKind::PseudoOfdm,
        GenKind::Multitone,
    ];

    /// The kinds offered by the Signal Generator dialog (BPSK / QPSK / 8-PSK / 16-QAM are
    /// `psk` / `qam` with an order there).
    pub const DIALOG: [GenKind; 13] = [
        GenKind::Psk,
        GenKind::Pi4Dqpsk,
        GenKind::Qam,
        GenKind::Msk,
        GenKind::Gmsk,
        GenKind::Fsk,
        GenKind::Gfsk,
        GenKind::C4fm,
        GenKind::Ofdm,
        GenKind::PseudoOfdm,
        GenKind::Multitone,
        GenKind::Tone,
        GenKind::Noise,
    ];

    /// Default `--amp` (RMS): 0.5, a multitone grid 0.1 (several tones at once: the peaks
    /// of 9 tones at RMS 0.1 stay below full scale).
    pub fn default_amp(self) -> f64 {
        match self {
            GenKind::Multitone => MULTITONE_AMP,
            _ => 0.5,
        }
    }

    /// CLI name (`sa gen <name>`).
    pub fn name(self) -> &'static str {
        match self {
            GenKind::Tone => "tone",
            GenKind::Noise => "noise",
            GenKind::Psk => "psk",
            GenKind::Qam => "qam",
            GenKind::Bpsk => "bpsk",
            GenKind::Qpsk => "qpsk",
            GenKind::Psk8 => "psk8",
            GenKind::Qam16 => "qam16",
            GenKind::Pi4Dqpsk => "pi4-dqpsk",
            GenKind::Msk => "msk",
            GenKind::Gmsk => "gmsk",
            GenKind::Fsk => "fsk",
            GenKind::C4fm => "c4fm",
            GenKind::Gfsk => "gfsk",
            GenKind::Ofdm => "ofdm",
            GenKind::PseudoOfdm => "pseudo-ofdm",
            GenKind::Multitone => "multitone",
        }
    }

    /// UI label.
    pub fn label(self) -> &'static str {
        match self {
            GenKind::Tone => "Tone",
            GenKind::Noise => "Noise",
            GenKind::Psk => "PSK-N",
            GenKind::Qam => "QAM",
            GenKind::Bpsk => "BPSK",
            GenKind::Qpsk => "QPSK",
            GenKind::Psk8 => "8-PSK",
            GenKind::Qam16 => "QAM-16",
            GenKind::Pi4Dqpsk => "π/4-DQPSK",
            GenKind::Msk => "MSK",
            GenKind::Gmsk => "GMSK",
            GenKind::Fsk => "FSK / MFSK",
            GenKind::C4fm => "C4FM (APCO-25)",
            GenKind::Gfsk => "GFSK",
            GenKind::Ofdm => "OFDM",
            GenKind::PseudoOfdm => "Pseudo-OFDM (MT-63)",
            GenKind::Multitone => "Parallel multitone (on/off grid)",
        }
    }

    /// Parse a CLI name.
    pub fn parse(s: &str) -> Option<GenKind> {
        let s = s.trim().to_ascii_lowercase().replace('_', "-");
        GenKind::ALL.into_iter().find(|k| k.name() == s)
    }

    /// Linear modulation (PSK / QAM / π/4-DQPSK): uses the pulse shape and the OQPSK /
    /// multipath / Doppler options.
    pub fn is_linear(self) -> bool {
        matches!(
            self,
            GenKind::Psk
                | GenKind::Qam
                | GenKind::Bpsk
                | GenKind::Qpsk
                | GenKind::Psk8
                | GenKind::Qam16
                | GenKind::Pi4Dqpsk
        )
    }

    /// Has a constellation order (`--order`).
    pub fn has_order(self) -> bool {
        matches!(self, GenKind::Psk | GenKind::Qam)
    }

    /// Uses the symbol rate `baud`.
    pub fn uses_baud(self) -> bool {
        !matches!(
            self,
            GenKind::Tone | GenKind::Noise | GenKind::C4fm | GenKind::Ofdm
        )
    }

    /// Uses the carrier `freq` (pseudo-OFDM, multitone: the lowest tone).
    pub fn uses_freq(self) -> bool {
        !matches!(self, GenKind::Noise | GenKind::Ofdm)
    }
}

/// Symbol pulse of the linear modulations (`--pulse`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PulseKind {
    /// Rectangular pulses.
    #[default]
    Rect,
    /// Root-raised cosine (roll-off `alpha`).
    Rrc,
    /// Gaussian-filtered rectangle (`bt`).
    Gauss,
}

impl PulseKind {
    /// All pulses.
    pub const ALL: [PulseKind; 3] = [PulseKind::Rect, PulseKind::Rrc, PulseKind::Gauss];

    /// CLI name.
    pub fn name(self) -> &'static str {
        match self {
            PulseKind::Rect => "rect",
            PulseKind::Rrc => "rrc",
            PulseKind::Gauss => "gauss",
        }
    }

    /// UI label.
    pub fn label(self) -> &'static str {
        match self {
            PulseKind::Rect => "Rectangular",
            PulseKind::Rrc => "RRC",
            PulseKind::Gauss => "Gaussian",
        }
    }

    /// Parse a CLI name.
    pub fn parse(s: &str) -> Option<PulseKind> {
        let s = s.trim().to_ascii_lowercase();
        PulseKind::ALL.into_iter().find(|k| k.name() == s)
    }
}

/// OFDM preset (`--preset`): the synthetic equivalents of the REQUIREMENTS §14 signals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OfdmPreset {
    /// [`OfdmParams::windrm`].
    Windrm,
    /// [`OfdmParams::mil39`].
    Mil39,
    /// [`OfdmParams::cis12`].
    Cis12,
    /// [`OfdmParams::drm`].
    Drm,
    /// [`OfdmParams::test2`] at the output rate (also `custom`).
    #[default]
    Test2,
}

impl OfdmPreset {
    /// All presets.
    pub const ALL: [OfdmPreset; 5] = [
        OfdmPreset::Windrm,
        OfdmPreset::Mil39,
        OfdmPreset::Cis12,
        OfdmPreset::Drm,
        OfdmPreset::Test2,
    ];

    /// CLI name.
    pub fn name(self) -> &'static str {
        match self {
            OfdmPreset::Windrm => "windrm",
            OfdmPreset::Mil39 => "mil39",
            OfdmPreset::Cis12 => "cis12",
            OfdmPreset::Drm => "drm",
            OfdmPreset::Test2 => "test2",
        }
    }

    /// UI label.
    pub fn label(self) -> &'static str {
        match self {
            OfdmPreset::Windrm => "WinDRM",
            OfdmPreset::Mil39 => "MIL-188-110B-39",
            OfdmPreset::Cis12 => "CIS-12",
            OfdmPreset::Drm => "DRM (mode A)",
            OfdmPreset::Test2 => "test2 (OCG) / custom",
        }
    }

    /// Parse a CLI name (`-` / `_` ignored; `custom` = `test2`).
    pub fn parse(s: &str) -> Option<OfdmPreset> {
        Some(
            match s.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
                "windrm" => OfdmPreset::Windrm,
                "mil39" | "mil188110b39" => OfdmPreset::Mil39,
                "cis12" => OfdmPreset::Cis12,
                "drm" => OfdmPreset::Drm,
                "test2" | "custom" => OfdmPreset::Test2,
                _ => return None,
            },
        )
    }

    /// The preset's parameters for output rate `sr`.
    pub fn params(self, sr: f64) -> OfdmParams {
        match self {
            OfdmPreset::Windrm => OfdmParams::windrm(sr),
            OfdmPreset::Mil39 => OfdmParams::mil39(sr),
            OfdmPreset::Cis12 => OfdmParams::cis12(sr),
            OfdmPreset::Drm => OfdmParams::drm(sr),
            OfdmPreset::Test2 => {
                let mut p = OfdmParams::test2();
                p.sample_rate = sr;
                p
            }
        }
    }
}

/// OFDM settings of [`GenSpec`]: a preset and overrides (`None` keeps the preset's value).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OfdmSpec {
    /// `--preset`.
    pub preset: OfdmPreset,
    /// `--at-fd`: output at the formation rate Fd instead of `sr`.
    pub at_fd: bool,
    /// `--channels`.
    pub channels: Option<usize>,
    /// `--lu`: useful length LU at Fd.
    pub lu: Option<usize>,
    /// `--lg`: guard interval (cyclic prefix) LG at Fd.
    pub lg: Option<usize>,
    /// `--fd`: formation rate Fd, Hz (spacing = Fd/LU, Br = Fd/(LU+LG)).
    pub fd: Option<f64>,
    /// `--first-bin`: FFT bin of the first channel.
    pub first_bin: Option<i64>,
    /// `--modulation` of the data channels.
    pub modulation: Option<OfdmModulation>,
    /// `--pilots`: pilot channels (0-based); `Some(empty)` = none.
    pub pilots: Option<Vec<usize>>,
    /// `--pilot-boost`: pilot amplitude relative to the data channels.
    pub pilot_boost: Option<f64>,
    /// `--sync-every`: a service symbol every N symbols (0 = none).
    pub sync_every: Option<usize>,
    /// `--offset`: frequency offset of the whole signal, Hz.
    pub offset: f64,
    /// `--tones`: number of pseudo-OFDM tones / multitone grid positions N.
    pub tones: usize,
    /// `--active K` or `--active A:B`: multitone tones on per symbol (fixed K, or random in
    /// `A..=B`).
    #[serde(default = "default_active")]
    pub active: (usize, usize),
    /// `--keying`: multitone on/off keying.
    #[serde(default)]
    pub keying: ToneKeying,
}

fn default_active() -> (usize, usize) {
    (6, 9)
}

impl Default for OfdmSpec {
    fn default() -> Self {
        OfdmSpec {
            preset: OfdmPreset::Test2,
            at_fd: false,
            channels: None,
            lu: None,
            lg: None,
            fd: None,
            first_bin: None,
            modulation: None,
            pilots: None,
            pilot_boost: None,
            sync_every: None,
            offset: 0.0,
            tones: 64,
            active: default_active(),
            keying: ToneKeying::Rect,
        }
    }
}

impl OfdmSpec {
    /// Copy every value of the preset into the overrides (the dialog shows them all).
    pub fn fill_from_preset(&mut self, sr: f64) {
        let p = self.preset.params(sr);
        self.channels = Some(p.channels);
        self.lu = Some(p.lu);
        self.lg = Some(p.lg);
        self.fd = Some(p.fd);
        self.first_bin = Some(p.first_bin);
        self.modulation = Some(p.modulation);
        self.pilots = Some(p.pilots);
        self.pilot_boost = Some(p.pilot_boost);
        self.sync_every = Some(p.sync_every);
    }
}

/// Complete description of a test signal (see the module docs). Field names are the `sa gen`
/// flags.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenSpec {
    /// Signal kind.
    pub kind: GenKind,
    /// `--sr`: sample rate, Hz (OFDM with `at_fd`: ignored, the output is at Fd).
    pub sr: f64,
    /// `--dur`: duration, s.
    pub dur: f64,
    /// `--freq`: tone / carrier frequency, Hz (complex output: offset from DC, may be
    /// negative). Pseudo-OFDM: the lowest tone.
    pub freq: f64,
    /// `--baud`: symbol rate Br, Bd.
    pub baud: f64,
    /// `--amp`: amplitude (RMS for noise and OFDM).
    pub amp: f64,
    /// `--complex`: I/Q output instead of real.
    pub complex: bool,
    /// `--snr`: add white Gaussian noise at this full-band SNR, dB.
    pub snr: Option<f64>,
    /// `--seed`: random seed (symbols, noise).
    pub seed: u64,
    /// `--order`: N of `psk` (2…256, default 4) / `qam` (16, 32, 64; default 16).
    pub order: Option<u32>,
    /// `--pulse` of the linear modulations.
    pub pulse: PulseKind,
    /// `--alpha`: RRC roll-off.
    pub alpha: f64,
    /// `--bt`: Gaussian B·T (GMSK, GFSK, `--pulse gauss`).
    pub bt: f64,
    /// `--shift`: FSK tone spacing, pseudo-OFDM tone spacing, Hz (multitone: the spacing is
    /// `baud`).
    pub shift: f64,
    /// `--levels`: FSK number of tones M (≥ 2).
    pub levels: u32,
    /// `--h`: GFSK modulation index.
    pub h: f64,
    /// `--multipath`: linear modulations through the test channel [1, 0.4·e^{j0.7}, −0.2].
    pub multipath: bool,
    /// `--oqpsk`: Q delayed by half a symbol.
    pub oqpsk: bool,
    /// `--doppler`: linear carrier drift, Hz/s.
    pub doppler: f64,
    /// `--add-tone FREQ:AMP` (repeatable): tones added on top of the signal.
    pub add_tone: Vec<(f64, f64)>,
    /// OFDM / pseudo-OFDM settings.
    pub ofdm: OfdmSpec,
}

impl GenSpec {
    /// The `sa gen <kind>` defaults.
    pub fn new(kind: GenKind) -> GenSpec {
        GenSpec {
            kind,
            sr: 8000.0,
            dur: 1.0,
            freq: 1000.0,
            baud: 300.0,
            amp: kind.default_amp(),
            complex: false,
            snr: None,
            seed: 1,
            order: None,
            pulse: PulseKind::Rect,
            alpha: 0.35,
            bt: 0.3,
            shift: 200.0,
            levels: 2,
            h: 0.5,
            multipath: false,
            oqpsk: false,
            doppler: 0.0,
            add_tone: Vec::new(),
            ofdm: OfdmSpec::default(),
        }
    }

    /// Defaults of the Signal Generator dialog: QPSK 1200 Bd on 1800 Hz with RRC 0.35 at
    /// 8000 Hz, 10 s, 30 dB SNR (OFDM settings filled from the test2 preset).
    pub fn dialog_default() -> GenSpec {
        let mut s = GenSpec::new(GenKind::Psk);
        s.dur = 10.0;
        s.freq = 1800.0;
        s.baud = 1200.0;
        s.amp = 0.3;
        s.snr = Some(30.0);
        s.order = Some(4);
        s.pulse = PulseKind::Rrc;
        s.shift = 850.0;
        s.ofdm.fill_from_preset(s.sr);
        s
    }

    /// Change the kind, keeping the other settings; an order the new kind does not accept
    /// becomes its default (the dialog's modulation selector).
    pub fn set_kind(&mut self, kind: GenKind) {
        let old = self.kind;
        self.kind = kind;
        // Several tones at once: a lower RMS keeps a 16-bit file from clipping; back from
        // it, an amplitude left at that default returns to the new kind's.
        if self.amp == old.default_amp() && old.default_amp() < kind.default_amp() {
            self.amp = kind.default_amp();
        }
        self.amp = self.amp.min(kind.default_amp());
        let o = self.order();
        let valid = match kind {
            GenKind::Psk => (2..=256).contains(&o),
            GenKind::Qam => [16, 32, 64].contains(&o),
            _ => true,
        };
        if !valid {
            self.order = None;
        }
    }

    /// Constellation order of `psk` / `qam` (default 4 / 16).
    pub fn order(&self) -> u32 {
        match self.kind {
            GenKind::Qam => self.order.unwrap_or(16),
            _ => self.order.unwrap_or(4),
        }
    }

    /// OFDM parameters of `kind == Ofdm` (the preset with the overrides, `dur` seconds).
    pub fn ofdm_params(&self) -> Result<OfdmParams, GenError> {
        let o = &self.ofdm;
        let mut p = o.preset.params(self.sr);
        if let Some(v) = o.channels {
            p.channels = v;
        }
        if let Some(v) = o.lu {
            p.lu = v;
        }
        if let Some(v) = o.lg {
            p.lg = v;
        }
        if let Some(v) = o.fd {
            p.fd = v;
        }
        if let Some(v) = o.first_bin {
            p.first_bin = v;
        }
        if let Some(m) = o.modulation {
            p.modulation = m;
        }
        if let Some(v) = &o.pilots {
            p.pilots = v.clone();
        }
        if let Some(b) = o.pilot_boost {
            p.pilot_boost = b;
        }
        if let Some(n) = o.sync_every {
            p.sync_every = n;
        }
        let bad = |m: &str| Err(GenError::Invalid(m.to_string()));
        if p.lu == 0 || p.fd.is_nan() || p.fd <= 0.0 {
            return bad("LU and Fd must be positive");
        }
        if !p.fd.is_finite() || p.fd > MAX_RATE {
            return bad("Fd (--fd) must be finite, at most 1e12 Hz");
        }
        if p.lu > MAX_OFDM_LEN || p.lg > MAX_OFDM_LEN {
            return bad("LU (--lu) and LG (--lg) must be at most 1048576");
        }
        if p.channels == 0 || p.channels > p.lu {
            return bad("--channels must be 1…LU (one channel per FFT bin)");
        }
        let lu = p.lu as i64;
        if p.first_bin < -lu || p.first_bin + p.channels as i64 > lu {
            return bad("--first-bin: the channels must lie within −LU…LU bins");
        }
        if !(p.pilot_boost.is_finite() && o.offset.is_finite()) {
            return bad("--pilot-boost and --offset must be finite numbers");
        }
        p.offset_hz = o.offset;
        p.amp = self.amp;
        p.complex = self.complex;
        p.seed = self.seed;
        if o.at_fd {
            p.sample_rate = p.fd;
        }
        if !(p.sample_rate > 0.0 && p.sample_rate <= MAX_RATE) {
            return bad("--sr must be positive (at most 1e12 Hz)");
        }
        // At least one output sample per OFDM symbol.
        if p.ls() as f64 * p.sample_rate / p.fd < 1.0 {
            return bad(
                "Fd (--fd) must not exceed LS·SR: an OFDM symbol must last at least one sample",
            );
        }
        if !(self.dur.is_finite() && self.dur >= 0.0) {
            return bad("--dur must be non-negative");
        }
        let symbols = self.dur * p.br();
        if symbols * p.channels.max(1) as f64 > MAX_OFDM_CELLS as f64
            || symbols > MAX_SAMPLES as f64
        {
            return bad("too long: too many OFDM symbols × channels; shorten --dur");
        }
        Ok(p.with_duration(self.dur))
    }

    /// Check the settings; returns the output sample rate and length. Every error names the
    /// flag. Rejected: non-finite numbers (any field, used by the kind or not), symbol rates
    /// above the sample rate (`--baud ≤ --sr`: at most one symbol per sample), more than
    /// [`MAX_SAMPLES`] samples, more than [`MAX_TONES`] pseudo-OFDM tones and OFDM structures
    /// that cannot be generated (see [`GenSpec::ofdm_params`]). A band beyond Nyquist is
    /// accepted (it aliases, like a real record would); the dialog warns
    /// ([`GenSpec::alias_warning`]).
    pub fn validate(&self) -> Result<(f64, usize), GenError> {
        let bad = |m: &str| Err(GenError::Invalid(m.to_string()));
        let o = &self.ofdm;
        let floats = [
            ("--sr", Some(self.sr)),
            ("--dur", Some(self.dur)),
            ("--freq", Some(self.freq)),
            ("--baud", Some(self.baud)),
            ("--amp", Some(self.amp)),
            ("--snr", self.snr),
            ("--alpha", Some(self.alpha)),
            ("--bt", Some(self.bt)),
            ("--shift", Some(self.shift)),
            ("--h", Some(self.h)),
            ("--doppler", Some(self.doppler)),
            ("--fd (Fd)", o.fd),
            ("--pilot-boost", o.pilot_boost),
            ("--offset", Some(o.offset)),
        ];
        if let Some((flag, _)) = floats
            .iter()
            .find(|(_, v)| v.is_some_and(|v| !v.is_finite()))
        {
            return Err(GenError::Invalid(format!("{flag} must be a finite number")));
        }
        if self
            .add_tone
            .iter()
            .any(|(f, a)| !(f.is_finite() && a.is_finite()))
        {
            return bad("bad --add-tone (FREQ:AMP must be finite numbers)");
        }
        if !(self.sr > 0.0 && self.sr <= MAX_RATE) {
            return bad("--sr must be positive (at most 1e12 Hz)");
        }
        if self.dur < 0.0 {
            return bad("--dur must be non-negative");
        }
        if self.kind.uses_baud() {
            if self.baud <= 0.0 {
                return bad("--baud must be positive");
            }
            if self.baud > self.sr {
                return bad("--baud must not exceed --sr (at most one symbol per sample)");
            }
        }
        let (sr, n) = if self.kind == GenKind::Ofdm {
            let p = self.ofdm_params()?;
            (p.sample_rate, p.len())
        } else {
            let n = self.sr * self.dur;
            if n > MAX_SAMPLES as f64 {
                return Err(GenError::Invalid(format!(
                    "too long: {n:.0} samples (at most {MAX_SAMPLES}); shorten --dur"
                )));
            }
            (self.sr, n.round() as usize)
        };
        if n > MAX_SAMPLES {
            return Err(GenError::Invalid(format!(
                "too long: {n} samples (at most {MAX_SAMPLES}); shorten --dur"
            )));
        }
        match self.kind {
            GenKind::Psk if !(2..=256).contains(&self.order()) => {
                return bad("--order of psk must be 2…256");
            }
            GenKind::Qam if ![16, 32, 64].contains(&self.order()) => {
                return bad("--order of qam must be 16, 32 or 64");
            }
            GenKind::Fsk if self.levels > MAX_LEVELS => {
                return bad("--levels must be 2…65536");
            }
            GenKind::PseudoOfdm | GenKind::Multitone if o.tones == 0 || o.tones > MAX_TONES => {
                return bad("--tones must be 1…4096");
            }
            GenKind::Multitone if o.active.0 > o.active.1 || o.active.1 > o.tones => {
                return bad("--active must be K or A:B with A ≤ B ≤ --tones");
            }
            _ => {}
        }
        if self.kind.is_linear()
            && self.pulse == PulseKind::Rrc
            && !(self.alpha > 0.0 && self.alpha <= 1.0)
        {
            return bad("--alpha must be in (0, 1]");
        }
        let uses_bt = matches!(self.kind, GenKind::Gmsk | GenKind::Gfsk)
            || (self.kind.is_linear() && self.pulse == PulseKind::Gauss);
        if uses_bt && self.bt <= 0.0 {
            return bad("--bt must be positive");
        }
        Ok((sr, n))
    }

    /// Nyquist warning of the dialog: `Some(text)` when the occupied band (carrier ± half the
    /// approximate bandwidth; OFDM: the channels; real output: also below 0 Hz) leaves
    /// `0…sr/2` (real) or `−sr/2…sr/2` (complex), i.e. the signal aliases.
    pub fn alias_warning(&self) -> Option<String> {
        let (sr, _) = self.validate().ok()?;
        let br = self.baud;
        let (lo, hi) = match self.kind {
            GenKind::Noise => return None,
            GenKind::Tone => (self.freq, self.freq),
            GenKind::Ofdm => {
                let p = self.ofdm_params().ok()?;
                let half = p.shift() / 2.0;
                let a = p.channel_freq(0) + p.offset_hz;
                let b = p.channel_freq(p.channels.saturating_sub(1)) + p.offset_hz;
                (a.min(b) - half, a.max(b) + half)
            }
            GenKind::Multitone => (
                self.freq + self.ofdm.offset - br,
                self.freq + self.ofdm.offset + (self.ofdm.tones.saturating_sub(1)) as f64 * br + br,
            ),
            GenKind::PseudoOfdm => (
                self.freq - br,
                self.freq + (self.ofdm.tones.saturating_sub(1)) as f64 * self.shift + br,
            ),
            GenKind::Fsk => {
                let half = f64::from(self.levels.max(2) - 1) * self.shift.abs() / 2.0 + br;
                (self.freq - half, self.freq + half)
            }
            GenKind::C4fm => (self.freq - 3000.0, self.freq + 3000.0),
            GenKind::Msk | GenKind::Gmsk => (self.freq - 0.75 * br, self.freq + 0.75 * br),
            GenKind::Gfsk => {
                let half = (self.h / 2.0 + 0.5) * br;
                (self.freq - half, self.freq + half)
            }
            _ => {
                let half = match self.pulse {
                    PulseKind::Rrc => (1.0 + self.alpha) * br / 2.0,
                    _ => br,
                };
                (self.freq - half, self.freq + half)
            }
        };
        let (min, max) = if self.complex {
            (-sr / 2.0, sr / 2.0)
        } else {
            (0.0, sr / 2.0)
        };
        (lo < min || hi > max).then(|| {
            format!(
                "The signal ({lo:.0} … {hi:.0} Hz) exceeds the band {min:.0} … {max:.0} Hz at \
                 {} Hz {}: it will alias",
                fmt_rate(sr),
                if self.complex { "I/Q" } else { "real" }
            )
        })
    }

    /// Document title, e.g. `gen_PSK4_1200Bd`, `gen_OFDM30_66.67Bd`, `gen_MFSK8_100Bd_200Hz`.
    pub fn title(&self) -> String {
        let bd = format!("{}Bd", num(self.baud));
        let body = match self.kind {
            GenKind::Tone => format!("Tone_{}Hz", num(self.freq)),
            GenKind::Noise => "Noise".to_string(),
            GenKind::Psk => format!("PSK{}_{bd}", self.order()),
            GenKind::Qam => format!("QAM{}_{bd}", self.order()),
            GenKind::Bpsk => format!("PSK2_{bd}"),
            GenKind::Qpsk => format!("PSK4_{bd}"),
            GenKind::Psk8 => format!("PSK8_{bd}"),
            GenKind::Qam16 => format!("QAM16_{bd}"),
            GenKind::Pi4Dqpsk => format!("pi4DQPSK_{bd}"),
            GenKind::Msk => format!("MSK_{bd}"),
            GenKind::Gmsk => format!("GMSK_BT{}_{bd}", num(self.bt)),
            GenKind::Fsk if self.levels.max(2) == 2 => {
                format!("FSK2_{bd}_{}Hz", num(self.shift))
            }
            GenKind::Fsk => format!("MFSK{}_{bd}_{}Hz", self.levels, num(self.shift)),
            GenKind::C4fm => "C4FM_4800Bd".to_string(),
            GenKind::Gfsk => format!("GFSK_h{}_{bd}", num(self.h)),
            GenKind::Ofdm => match self.ofdm_params() {
                Ok(p) => format!("OFDM{}_{}Bd", p.channels, num(p.br())),
                Err(_) => "OFDM".to_string(),
            },
            GenKind::PseudoOfdm => format!("PseudoOFDM{}_{bd}", self.ofdm.tones),
            GenKind::Multitone => format!(
                "Multitone{}_K{}_{bd}",
                self.ofdm.tones,
                active_text(self.ofdm.active)
            ),
        };
        format!("gen_{body}")
    }

    /// The `sa gen` arguments (after `gen`, without `-o` / `--format`) that produce exactly
    /// this signal: the kind, the common flags and every flag the kind uses.
    pub fn to_cli_args(&self) -> Vec<String> {
        let mut a: Vec<String> = vec![self.kind.name().to_string()];
        let mut flag = |k: &str, v: String| {
            a.push(format!("--{k}"));
            a.push(v);
        };
        flag("sr", self.sr.to_string());
        flag("dur", self.dur.to_string());
        flag("amp", self.amp.to_string());
        flag("seed", self.seed.to_string());
        if let Some(s) = self.snr {
            flag("snr", s.to_string());
        }
        if self.kind.uses_freq() {
            flag("freq", self.freq.to_string());
        }
        if self.kind.uses_baud() {
            flag("baud", self.baud.to_string());
        }
        if self.kind.has_order() {
            flag("order", self.order().to_string());
        }
        if self.kind.is_linear() {
            flag("pulse", self.pulse.name().to_string());
            match self.pulse {
                PulseKind::Rect => {}
                PulseKind::Rrc => flag("alpha", self.alpha.to_string()),
                PulseKind::Gauss => flag("bt", self.bt.to_string()),
            }
            if self.doppler != 0.0 {
                flag("doppler", self.doppler.to_string());
            }
        }
        match self.kind {
            GenKind::Gmsk => flag("bt", self.bt.to_string()),
            GenKind::Gfsk => {
                flag("h", self.h.to_string());
                flag("bt", self.bt.to_string());
            }
            GenKind::Fsk => {
                flag("shift", self.shift.to_string());
                flag("levels", self.levels.to_string());
            }
            GenKind::PseudoOfdm => {
                flag("shift", self.shift.to_string());
                flag("tones", self.ofdm.tones.to_string());
            }
            GenKind::Multitone => {
                let o = &self.ofdm;
                flag("tones", o.tones.to_string());
                flag("active", active_text(o.active));
                flag("keying", o.keying.name().to_string());
                if o.offset != 0.0 {
                    flag("offset", o.offset.to_string());
                }
            }
            GenKind::Ofdm => {
                let o = &self.ofdm;
                flag("preset", o.preset.name().to_string());
                if let Some(v) = o.channels {
                    flag("channels", v.to_string());
                }
                if let Some(v) = o.lu {
                    flag("lu", v.to_string());
                }
                if let Some(v) = o.lg {
                    flag("lg", v.to_string());
                }
                if let Some(v) = o.fd {
                    flag("fd", v.to_string());
                }
                if let Some(v) = o.first_bin {
                    flag("first-bin", v.to_string());
                }
                if let Some(m) = o.modulation {
                    flag("modulation", m.name().to_string());
                }
                if let Some(v) = &o.pilots {
                    flag("pilots", join(v));
                }
                if let Some(v) = o.pilot_boost {
                    flag("pilot-boost", v.to_string());
                }
                if let Some(v) = o.sync_every {
                    flag("sync-every", v.to_string());
                }
                if o.offset != 0.0 {
                    flag("offset", o.offset.to_string());
                }
            }
            _ => {}
        }
        for &(f, amp) in &self.add_tone {
            flag("add-tone", format!("{f}:{amp}"));
        }
        if self.complex {
            a.push("--complex".into());
        }
        if self.kind.is_linear() {
            if self.oqpsk {
                a.push("--oqpsk".into());
            }
            if self.multipath {
                a.push("--multipath".into());
            }
        }
        if self.kind == GenKind::Ofdm && self.ofdm.at_fd {
            a.push("--at-fd".into());
        }
        a
    }

    /// The command line `sa gen …` (arguments quoted for a POSIX shell where needed).
    pub fn cli_line(&self) -> String {
        let mut s = String::from("sa gen");
        for a in self.to_cli_args() {
            s.push(' ');
            s.push_str(&shell_quote(&a));
        }
        s
    }

    /// Parse `sa gen` arguments (the kind and flags, `--flag value` or `--flag=value`; the
    /// output flags `-o` / `--output` / `--format` are not accepted). Inverse of
    /// [`GenSpec::to_cli_args`]; flags not given keep the [`GenSpec::new`] defaults.
    pub fn parse_args<S: AsRef<str>>(args: &[S]) -> Result<GenSpec, String> {
        let mut kind = None;
        let mut flags: Vec<(String, Option<String>)> = Vec::new();
        let mut it = args.iter().map(|s| s.as_ref().to_string()).peekable();
        const SWITCHES: [&str; 5] = ["complex", "multipath", "oqpsk", "at-fd", "at_fd"];
        while let Some(t) = it.next() {
            if let Some(f) = t.strip_prefix("--") {
                if let Some((k, v)) = f.split_once('=') {
                    flags.push((k.to_string(), Some(v.to_string())));
                } else if SWITCHES.contains(&f) {
                    flags.push((f.to_string(), None));
                } else {
                    let v = it.next().ok_or_else(|| format!("--{f} needs a value"))?;
                    flags.push((f.to_string(), Some(v)));
                }
            } else if kind.is_none() {
                kind = Some(GenKind::parse(&t).ok_or_else(|| {
                    format!(
                        "unknown signal type '{t}' ({})",
                        GenKind::ALL.map(GenKind::name).join(", ")
                    )
                })?);
            } else {
                return Err(format!("unexpected argument '{t}'"));
            }
        }
        let mut s = GenSpec::new(kind.ok_or("missing the signal type")?);
        for (k, v) in flags {
            let k = k.replace('_', "-");
            let sw = v.clone();
            let v = v.unwrap_or_default();
            let f = |v: &str| -> Result<f64, String> {
                v.trim()
                    .parse::<f64>()
                    .map_err(|_| format!("--{k}: bad number '{v}'"))
            };
            let u = |v: &str| -> Result<u64, String> {
                v.trim()
                    .parse::<u64>()
                    .map_err(|_| format!("--{k}: bad integer '{v}'"))
            };
            let u32v = |v: &str| -> Result<u32, String> {
                v.trim()
                    .parse::<u32>()
                    .map_err(|_| format!("--{k}: bad integer '{v}' (0…4294967295)"))
            };
            let usz = |v: &str| -> Result<usize, String> {
                v.trim()
                    .parse::<usize>()
                    .map_err(|_| format!("--{k}: bad integer '{v}'"))
            };
            // A switch: `--flag` or `--flag=true|false|1|0|yes|no`.
            let on = |v: &Option<String>| -> Result<bool, String> {
                match v.as_deref().map(|x| x.trim().to_ascii_lowercase()) {
                    None => Ok(true),
                    Some(x) => match x.as_str() {
                        "true" | "1" | "yes" | "on" => Ok(true),
                        "false" | "0" | "no" | "off" => Ok(false),
                        _ => Err(format!("--{k}: expected true or false, got '{x}'")),
                    },
                }
            };
            match k.as_str() {
                "sr" => s.sr = f(&v)?,
                "dur" => s.dur = f(&v)?,
                "freq" => s.freq = f(&v)?,
                "baud" => s.baud = f(&v)?,
                "amp" => s.amp = f(&v)?,
                "complex" => s.complex = on(&sw)?,
                "snr" => s.snr = Some(f(&v)?),
                "seed" => s.seed = u(&v)?,
                "order" => s.order = Some(u32v(&v)?),
                "pulse" => {
                    s.pulse = PulseKind::parse(&v)
                        .ok_or_else(|| format!("--pulse: unknown '{v}' (rect, rrc, gauss)"))?
                }
                "alpha" => s.alpha = f(&v)?,
                "bt" => s.bt = f(&v)?,
                "shift" => s.shift = f(&v)?,
                "levels" => s.levels = u32v(&v)?,
                "h" => s.h = f(&v)?,
                "multipath" => s.multipath = on(&sw)?,
                "oqpsk" => s.oqpsk = on(&sw)?,
                "doppler" => s.doppler = f(&v)?,
                "add-tone" => {
                    let (a, b) = v
                        .split_once(':')
                        .ok_or_else(|| format!("--add-tone: expected FREQ:AMP, got '{v}'"))?;
                    s.add_tone.push((f(a)?, f(b)?));
                }
                "preset" => {
                    s.ofdm.preset =
                        OfdmPreset::parse(&v).ok_or_else(|| format!("unknown OFDM preset '{v}'"))?
                }
                "at-fd" => s.ofdm.at_fd = on(&sw)?,
                "channels" => s.ofdm.channels = Some(usz(&v)?),
                "lu" => s.ofdm.lu = Some(usz(&v)?),
                "lg" => s.ofdm.lg = Some(usz(&v)?),
                "fd" => s.ofdm.fd = Some(f(&v)?),
                "first-bin" => {
                    s.ofdm.first_bin = Some(
                        v.trim()
                            .parse::<i64>()
                            .map_err(|_| format!("--first-bin: bad integer '{v}'"))?,
                    )
                }
                "modulation" => {
                    s.ofdm.modulation = Some(
                        OfdmModulation::parse(&v)
                            .ok_or_else(|| format!("unknown modulation '{v}'"))?,
                    )
                }
                "pilots" => s.ofdm.pilots = Some(parse_list(&v)?),
                "pilot-boost" => s.ofdm.pilot_boost = Some(f(&v)?),
                "sync-every" => s.ofdm.sync_every = Some(usz(&v)?),
                "offset" => s.ofdm.offset = f(&v)?,
                "tones" => s.ofdm.tones = usz(&v)?,
                "active" => {
                    s.ofdm.active = match v.split_once(':') {
                        Some((a, b)) => (usz(a)?, usz(b)?),
                        None => {
                            let k = usz(&v)?;
                            (k, k)
                        }
                    }
                }
                "keying" => {
                    s.ofdm.keying = ToneKeying::parse(&v)
                        .ok_or_else(|| format!("--keying: unknown '{v}' (rect, smooth)"))?
                }
                other => return Err(format!("unknown flag --{other}")),
            }
        }
        Ok(s)
    }

    /// The same signal with the settings the kind does not use reset to the defaults (what
    /// `sa gen` builds from [`GenSpec::to_cli_args`]): equal specs ⇔ equal command lines.
    pub fn canonical(&self) -> GenSpec {
        GenSpec::parse_args(&self.to_cli_args()).unwrap_or_else(|_| self.clone())
    }

    /// Parameters of the document's operation record (`op = "generate"`): the
    /// [canonical](GenSpec::canonical) settings and the equivalent command line — the same
    /// for a signal made in the dialog and by `sa gen`.
    pub fn op_params(&self) -> serde_json::Value {
        serde_json::json!({
            "spec": self.canonical(),
            "cli": self.cli_line(),
        })
    }
}

/// Name of the operation that records a generated signal.
pub const GENERATE_OP: &str = "generate";

/// Comma-separated list of channel numbers (empty → none).
pub fn parse_list(s: &str) -> Result<Vec<usize>, String> {
    s.split(',')
        .filter(|t| !t.trim().is_empty())
        .map(|t| {
            t.trim()
                .parse::<usize>()
                .map_err(|_| format!("bad channel number '{}'", t.trim()))
        })
        .collect()
}

/// `K` or `A:B` (the `--active` value).
fn active_text((a, b): (usize, usize)) -> String {
    if a == b {
        a.to_string()
    } else {
        format!("{a}:{b}")
    }
}

fn join(v: &[usize]) -> String {
    v.iter().map(usize::to_string).collect::<Vec<_>>().join(",")
}

/// A number for a title: integer, or at most 2 decimals without trailing zeros.
fn num(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e15 {
        format!("{x:.0}")
    } else {
        let s = format!("{x:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn fmt_rate(v: f64) -> String {
    num(v)
}

fn shell_quote(a: &str) -> String {
    let plain = !a.is_empty()
        && a.chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_.:,+=/".contains(c));
    if plain {
        a.to_string()
    } else {
        format!("'{}'", a.replace('\'', r"'\''"))
    }
}

/// A generated signal.
#[derive(Debug, Clone)]
pub struct Generated {
    /// The samples (real or complex as requested).
    pub samples: Samples,
    /// Their sample rate, Hz (OFDM `at_fd`: Fd).
    pub sample_rate: f64,
}

/// Error of [`generate`].
#[derive(Debug, Clone, PartialEq)]
pub enum GenError {
    /// Bad settings (user-facing message naming the CLI flag).
    Invalid(String),
    /// Cancelled through the progress callback.
    Cancelled,
}

impl std::fmt::Display for GenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GenError::Invalid(m) => f.write_str(m),
            GenError::Cancelled => f.write_str("cancelled"),
        }
    }
}

impl std::error::Error for GenError {}

impl From<Cancelled> for GenError {
    fn from(_: Cancelled) -> Self {
        GenError::Cancelled
    }
}

/// Generate the signal of `spec` (GEN-1). Deterministic: the same spec (seed included) gives
/// bit-identical samples. Reports progress (the signal 0–85 %, tones, noise) and stops at the
/// next check (every 32768 samples / OFDM symbol) when `progress` returns `Break`.
pub fn generate(spec: &GenSpec, progress: Progress<'_>) -> Result<Generated, GenError> {
    let (sr, n) = spec.validate()?;
    let a = spec;
    let t = Ticker::new(progress, n, 0.0, 0.85);
    let shaped_params = |constellation| ShapedParams {
        constellation,
        pulse: match a.pulse {
            PulseKind::Rect => Pulse::Rect,
            PulseKind::Rrc => Pulse::rrc(a.alpha),
            PulseKind::Gauss => Pulse::gaussian(a.bt),
        },
        sample_rate: a.sr,
        carrier: a.freq,
        baud: a.baud,
        len: n,
        amp: a.amp,
        complex: a.complex,
        seed: a.seed,
    };
    let extra = |symbols| ShapedExtra {
        symbols,
        q_offset: a.oqpsk,
        carrier_rate: a.doppler,
        channel: if a.multipath {
            vec![
                (0.0, (1.0, 0.0)),
                (1.0, (0.4 * 0.7f64.cos(), 0.4 * 0.7f64.sin())),
                (2.0, (-0.2, 0.0)),
            ]
        } else {
            Vec::new()
        },
    };
    // The rectangular BPSK / QPSK of the original generator (`psk`), when nothing else asks
    // for the shaped one.
    let plain = a.pulse == PulseKind::Rect && !a.multipath && !a.oqpsk && a.doppler == 0.0;
    let mut s = match a.kind {
        GenKind::Ofdm => ofdm_impl(&a.ofdm_params()?, &t)?,
        GenKind::PseudoOfdm => pseudo_ofdm_impl(
            &PseudoOfdmParams {
                sample_rate: a.sr,
                tones: a.ofdm.tones,
                spacing: a.shift,
                first_freq: a.freq,
                baud: a.baud,
                len: n,
                amp: a.amp,
                complex: a.complex,
                seed: a.seed,
            },
            &t,
        )?,
        GenKind::Multitone => multitone_grid_impl(
            &MultitoneGridParams {
                sample_rate: a.sr,
                tones: a.ofdm.tones,
                first_freq: a.freq,
                baud: a.baud,
                active: a.ofdm.active,
                keying: a.ofdm.keying,
                offset_hz: a.ofdm.offset,
                len: n,
                amp: a.amp,
                complex: a.complex,
                seed: a.seed,
            },
            &t,
        )?,
        GenKind::Tone if a.complex => crate::complex_tone_impl(a.sr, n, a.freq, a.amp, &t)?,
        GenKind::Tone => crate::multitone_impl(a.sr, n, &[(a.freq, a.amp, 0.0)], &t)?,
        GenKind::Noise => crate::white_noise_impl(n, a.amp, a.complex, a.seed, &t)?,
        GenKind::Bpsk | GenKind::Qpsk if plain => psk_rect(a, n, a.kind == GenKind::Bpsk, &t)?,
        GenKind::Psk if plain && matches!(a.order(), 2 | 4) => psk_rect(a, n, a.order() == 2, &t)?,
        GenKind::Bpsk | GenKind::Qpsk | GenKind::Psk8 | GenKind::Qam16 => {
            let c = match a.kind {
                GenKind::Bpsk => Constellation::Bpsk,
                GenKind::Qpsk => Constellation::Qpsk,
                GenKind::Psk8 => Constellation::Psk8,
                _ => Constellation::Qam16,
            };
            crate::shaped_with_impl(&shaped_params(c), &extra(None), &t)?
        }
        GenKind::Psk => {
            let m = a.order();
            let c = match m {
                2 => Some(Constellation::Bpsk),
                4 => Some(Constellation::Qpsk),
                8 => Some(Constellation::Psk8),
                _ => None,
            };
            match c {
                Some(c) => crate::shaped_with_impl(&shaped_params(c), &extra(None), &t)?,
                None => {
                    let p = shaped_params(Constellation::Psk8);
                    let syms = psk_n_points(m, crate::shaped_symbol_count(&p), a.seed);
                    crate::shaped_with_impl(&p, &extra(Some(syms)), &t)?
                }
            }
        }
        GenKind::Qam => {
            let c = match a.order() {
                32 => Constellation::Qam32,
                64 => Constellation::Qam64,
                _ => Constellation::Qam16,
            };
            crate::shaped_with_impl(&shaped_params(c), &extra(None), &t)?
        }
        GenKind::Pi4Dqpsk => {
            let p = shaped_params(Constellation::Psk8);
            let symbols = crate::pi4_dqpsk_points(crate::shaped_symbol_count(&p), a.seed).0;
            crate::shaped_with_impl(&p, &extra(Some(symbols)), &t)?
        }
        GenKind::Msk | GenKind::Gmsk => crate::msk_impl(
            &MskParams {
                sample_rate: a.sr,
                carrier: a.freq,
                baud: a.baud,
                len: n,
                amp: a.amp,
                bt: (a.kind == GenKind::Gmsk).then_some(a.bt),
                complex: a.complex,
                seed: a.seed,
            },
            &t,
        )?,
        GenKind::Fsk => crate::fsk_impl(
            &FskParams {
                sample_rate: a.sr,
                carrier: a.freq,
                shift: a.shift,
                levels: a.levels.max(2),
                baud: a.baud,
                len: n,
                amp: a.amp,
                complex: a.complex,
                seed: a.seed,
            },
            &t,
        )?,
        GenKind::C4fm => crate::c4fm_impl(a.sr, a.freq, n, a.amp, a.seed, a.complex, &t)?.0,
        GenKind::Gfsk => {
            let mut rng = Rng::new(a.seed);
            let nsym = (n as f64 * a.baud / a.sr).ceil() as usize + 8;
            let dev: Vec<f64> = (0..nsym)
                .map(|_| {
                    let d = a.h * a.baud / 2.0;
                    if rng.next_u64() & 1 == 1 { d } else { -d }
                })
                .collect();
            crate::fm_symbols_impl(
                &FmParams {
                    sample_rate: a.sr,
                    carrier: a.freq,
                    baud: a.baud,
                    len: n,
                    amp: a.amp,
                    pulse: FreqPulse::Gaussian { bt: a.bt },
                    complex: a.complex,
                },
                &dev,
                &t,
            )?
        }
    };
    let k_tones = a.add_tone.len().max(1) as f32;
    for (k, &(f, amp)) in a.add_tone.iter().enumerate() {
        let lo = 0.85 + 0.05 * k as f32 / k_tones;
        let tt = Ticker::new(progress, n, lo, lo + 0.05 / k_tones);
        let tn = if a.complex {
            crate::complex_tone_impl(sr, n, f, amp, &tt)?
        } else {
            crate::multitone_impl(sr, n, &[(f, amp, 0.0)], &tt)?
        };
        s = add_samples(&s, &tn);
    }
    if let Some(snr) = a.snr {
        let tt = Ticker::new(progress, n, 0.9, 1.0);
        s = crate::add_awgn_impl(&s, snr, a.seed.wrapping_add(0x5EED), &tt)?;
    }
    Ticker::new(progress, 1, 0.0, 1.0).report(1)?;
    Ok(Generated {
        samples: s,
        sample_rate: sr,
    })
}

/// The original rectangular BPSK / QPSK generator ([`crate::psk`]).
fn psk_rect(a: &GenSpec, n: usize, bpsk: bool, t: &Ticker<'_>) -> Result<Samples, Cancelled> {
    crate::psk_impl(
        &PskParams {
            modulation: if bpsk { Psk::Bpsk } else { Psk::Qpsk },
            sample_rate: a.sr,
            carrier: a.freq,
            baud: a.baud,
            len: n,
            amp: a.amp,
            complex: a.complex,
            seed: a.seed,
        },
        t,
    )
}

/// `count` random PSK-`m` points `e^{j2πk/m}` (`k = next_u64 mod m` of `Rng::new(seed)`, the
/// draw of [`crate::shaped_symbols`]).
pub fn psk_n_points(m: u32, count: usize, seed: u64) -> Vec<(f64, f64)> {
    let mut rng = Rng::new(seed);
    (0..count)
        .map(|_| {
            let k = (rng.next_u64() % u64::from(m.max(1))) as f64;
            let ph = TAU * k / f64::from(m.max(1));
            (ph.cos(), ph.sin())
        })
        .collect()
}

/// Element-wise sum of two signals of the same kind and length.
fn add_samples(a: &Samples, b: &Samples) -> Samples {
    match (a, b) {
        (Samples::Real(x), Samples::Real(y)) => x
            .iter()
            .zip(y.iter())
            .map(|(p, q)| p + q)
            .collect::<Vec<f32>>()
            .into(),
        (Samples::Complex(x), Samples::Complex(y)) => x
            .iter()
            .zip(y.iter())
            .map(|(p, q)| p + q)
            .collect::<Vec<Complex32>>()
            .into(),
        _ => a.clone(),
    }
}

#[cfg(test)]
mod tests {
    use std::ops::ControlFlow;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::no_progress;

    fn every_kind() -> Vec<GenSpec> {
        let mut v = Vec::new();
        for k in GenKind::ALL {
            let mut s = GenSpec::new(k);
            s.dur = 0.25;
            s.snr = Some(20.0);
            s.seed = 7;
            v.push(s);
        }
        // Non-default options.
        let mut s = GenSpec::new(GenKind::Psk);
        s.order = Some(16);
        s.pulse = PulseKind::Rrc;
        s.alpha = 0.2;
        s.complex = true;
        s.freq = -500.0;
        s.dur = 0.3;
        s.doppler = 3.0;
        s.add_tone = vec![(300.0, 0.1), (-1200.5, 0.05)];
        v.push(s);
        let mut s = GenSpec::new(GenKind::Qam);
        s.order = Some(64);
        s.pulse = PulseKind::Gauss;
        s.multipath = true;
        s.oqpsk = true;
        v.push(s);
        let mut s = GenSpec::new(GenKind::Fsk);
        s.levels = 8;
        s.shift = 125.5;
        s.baud = 50.0;
        v.push(s);
        let mut s = GenSpec::new(GenKind::Ofdm);
        s.ofdm.preset = OfdmPreset::Mil39;
        s.ofdm.fill_from_preset(8000.0);
        s.ofdm.pilots = Some(vec![]);
        s.ofdm.offset = -12.25;
        s.ofdm.at_fd = true;
        s.dur = 0.5;
        s.complex = true;
        v.push(s);
        v.push(GenSpec::dialog_default());
        v
    }

    #[test]
    fn cli_args_round_trip_and_reproduce_samples() {
        for s in every_kind() {
            let args = s.to_cli_args();
            let back = GenSpec::parse_args(&args).unwrap_or_else(|e| panic!("{args:?}: {e}"));
            assert_eq!(back.to_cli_args(), args, "{:?}", s.kind);
            let g1 = generate(&s, &no_progress).unwrap();
            let g2 = generate(&back, &no_progress).unwrap();
            assert_eq!(g1.samples, g2.samples, "{:?}", s.kind);
            assert_eq!(g1.sample_rate, g2.sample_rate);
            assert!(s.cli_line().starts_with("sa gen "));
        }
    }

    #[test]
    fn lengths_kinds_and_determinism() {
        for s in every_kind() {
            let (sr, n) = s.validate().unwrap();
            let g = generate(&s, &no_progress).unwrap();
            assert_eq!(g.samples.len(), n, "{:?}", s.kind);
            assert_eq!(g.sample_rate, sr);
            assert_eq!(matches!(g.samples, Samples::Complex(_)), s.complex);
            assert!(crate::power(&g.samples) > 0.0, "{:?}", s.kind);
            assert_eq!(generate(&s, &no_progress).unwrap().samples, g.samples);
            let mut other = s.clone();
            other.seed += 1;
            if s.kind != GenKind::Tone {
                assert_ne!(generate(&other, &no_progress).unwrap().samples, g.samples);
            }
        }
    }

    #[test]
    fn aliases_match_the_ordered_kinds() {
        let pairs = [
            (GenKind::Bpsk, GenKind::Psk, 2),
            (GenKind::Qpsk, GenKind::Psk, 4),
            (GenKind::Psk8, GenKind::Psk, 8),
            (GenKind::Qam16, GenKind::Qam, 16),
        ];
        for pulse in [PulseKind::Rect, PulseKind::Rrc] {
            for (old, new, m) in pairs {
                let mut a = GenSpec::new(old);
                a.pulse = pulse;
                let mut b = a.clone();
                b.kind = new;
                b.order = Some(m);
                assert_eq!(
                    generate(&a, &no_progress).unwrap().samples,
                    generate(&b, &no_progress).unwrap().samples,
                    "{old:?} vs {new:?} {m}"
                );
            }
        }
    }

    #[test]
    fn psk_n_has_n_phases() {
        let mut s = GenSpec::new(GenKind::Psk);
        s.order = Some(16);
        s.complex = true;
        s.freq = 0.0;
        s.baud = 100.0;
        let g = generate(&s, &no_progress).unwrap();
        let Samples::Complex(v) = g.samples else {
            panic!()
        };
        // Rectangular, no carrier: every sample is one of the 16 points.
        let mut seen = std::collections::HashSet::new();
        for z in v.iter().step_by(40) {
            let arg = f64::from(z.im).atan2(f64::from(z.re));
            let k = (arg / TAU * 16.0).round() as i64;
            let d = (arg - TAU * k as f64 / 16.0).abs();
            assert!(d < 1e-4, "{z} is not a PSK-16 point");
            seen.insert(k.rem_euclid(16));
        }
        assert_eq!(seen.len(), 16);
    }

    #[test]
    fn validation_messages_name_the_flags() {
        let check = |f: &dyn Fn(&mut GenSpec), what: &str| {
            let mut s = GenSpec::new(GenKind::Psk);
            f(&mut s);
            match s.validate() {
                Err(GenError::Invalid(m)) => assert!(m.contains(what), "{m}"),
                r => panic!("{what}: {r:?}"),
            }
        };
        check(&|s| s.sr = 0.0, "--sr");
        check(&|s| s.dur = -1.0, "--dur");
        check(&|s| s.baud = 0.0, "--baud");
        check(&|s| s.order = Some(1), "--order");
        check(&|s| s.dur = 1e9, "too long");
        check(
            &|s| {
                s.kind = GenKind::Qam;
                s.order = Some(8);
            },
            "--order",
        );
        check(
            &|s| {
                s.kind = GenKind::Ofdm;
                s.ofdm.lu = Some(0);
            },
            "LU",
        );
        assert!(GenSpec::parse_args(&["psk", "--bogus", "1"]).is_err());
        assert!(GenSpec::parse_args(&["nope"]).is_err());
        assert!(GenSpec::parse_args(&["--sr", "8000"]).is_err());
        assert!(GenSpec::parse_args(&["psk", "--sr"]).is_err());
    }

    #[test]
    fn bounds_and_non_finite_values_are_rejected() {
        let check = |args: &[&str], what: &str| {
            let s = GenSpec::parse_args(args).unwrap();
            match generate(&s, &no_progress) {
                Err(GenError::Invalid(m)) => assert!(m.contains(what), "{args:?}: {m}"),
                r => panic!("{args:?}: {:?}", r.map(|g| g.samples.len())),
            }
        };
        check(&["fsk", "--baud", "1e300"], "--baud");
        check(&["bpsk", "--baud", "8001"], "--baud");
        check(&["pseudo-ofdm", "--baud", "1e300"], "--baud");
        check(&["pseudo-ofdm", "--tones", "100000000"], "--tones");
        check(&["ofdm", "--fd", "1e300"], "Fd");
        check(&["ofdm", "--fd", "1e9"], "Fd");
        check(&["ofdm", "--channels", "100000000"], "--channels");
        check(&["ofdm", "--channels", "0"], "--channels");
        check(&["ofdm", "--lu", "10000000"], "LU");
        check(&["ofdm", "--first-bin", "70"], "--first-bin");
        check(&["fsk", "--levels", "70000"], "--levels");
        check(&["qpsk", "--pulse", "rrc", "--alpha", "1.5"], "--alpha");
        for (args, flag) in [
            (&["fsk", "--shift", "nan"][..], "--shift"),
            (&["fsk", "--shift", "inf"], "--shift"),
            (&["gfsk", "--h", "nan"], "--h"),
            (&["qpsk", "--doppler", "nan"], "--doppler"),
            (&["ofdm", "--offset", "nan"], "--offset"),
            (&["ofdm", "--pilot-boost", "inf"], "--pilot-boost"),
            (&["tone", "--snr", "nan"], "--snr"),
            // Unused by the kind, still rejected.
            (&["tone", "--alpha", "nan"], "--alpha"),
            (&["tone", "--bt", "-inf"], "--bt"),
            (&["tone", "--baud", "nan"], "--baud"),
            (&["tone", "--fd", "nan"], "--fd"),
        ] {
            check(args, flag);
        }
        // Allowed: a carrier above Nyquist (aliases), baud = sr, negative FSK shift.
        for args in [
            &["tone", "--freq", "6000"][..],
            &["bpsk", "--baud", "8000"],
            &["fsk", "--shift", "-200"],
        ] {
            let s = GenSpec::parse_args(args).unwrap();
            generate(&s, &no_progress).unwrap();
        }
    }

    #[test]
    fn parse_args_checks_integers_and_switch_values() {
        assert!(GenSpec::parse_args(&["psk", "--order", "4294967300"]).is_err());
        assert!(GenSpec::parse_args(&["fsk", "--levels", "4294967298"]).is_err());
        assert!(GenSpec::parse_args(&["fsk", "--levels", "-1"]).is_err());
        let s = GenSpec::parse_args(&["qpsk", "--complex=false", "--oqpsk=1"]).unwrap();
        assert!(!s.complex && s.oqpsk);
        let s = GenSpec::parse_args(&["qpsk", "--complex", "--multipath=no"]).unwrap();
        assert!(s.complex && !s.multipath);
        let s = GenSpec::parse_args(&["ofdm", "--at-fd=true"]).unwrap();
        assert!(s.ofdm.at_fd);
        assert!(GenSpec::parse_args(&["qpsk", "--complex=maybe"]).is_err());
    }

    #[test]
    fn tone_and_noise_cancel() {
        for k in [GenKind::Tone, GenKind::Noise] {
            let mut s = GenSpec::new(k);
            s.dur = 60.0;
            let n = AtomicUsize::new(0);
            let cancel = |_: f32| {
                if n.fetch_add(1, Ordering::Relaxed) >= 2 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            };
            assert_eq!(
                generate(&s, &cancel).unwrap_err(),
                GenError::Cancelled,
                "{k:?}"
            );
        }
        // Added tones and the noise stage too.
        let mut s = GenSpec::new(GenKind::Tone);
        s.dur = 60.0;
        s.add_tone = vec![(100.0, 0.1)];
        s.snr = Some(10.0);
        let cancel = |f: f32| {
            if f > 0.86 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        assert_eq!(generate(&s, &cancel).unwrap_err(), GenError::Cancelled);
    }

    #[test]
    fn alias_warning_on_band_beyond_nyquist() {
        let mut s = GenSpec::dialog_default(); // QPSK 1200 Bd RRC at 1800 / 8000 Hz
        assert_eq!(s.alias_warning(), None);
        s.freq = 3500.0;
        assert!(s.alias_warning().unwrap().contains("alias"));
        s.freq = 300.0; // real: the lower edge goes below 0 Hz
        assert!(s.alias_warning().is_some());
        s.complex = true; // I/Q: −4000…4000 Hz is fine
        assert_eq!(s.alias_warning(), None);
        s.freq = -3600.0;
        assert!(s.alias_warning().is_some());
        let mut o = GenSpec::new(GenKind::Ofdm);
        assert_eq!(o.alias_warning(), None); // test2: 400…2720 Hz at 6400
        o.sr = 4000.0;
        assert!(o.alias_warning().is_some());
    }

    #[test]
    fn set_kind_keeps_a_valid_order() {
        let mut s = GenSpec::dialog_default();
        s.set_kind(GenKind::Qam);
        assert_eq!(s.order(), 16);
        s.order = Some(64);
        s.set_kind(GenKind::Psk);
        assert_eq!(s.order(), 64);
        s.order = Some(300);
        s.set_kind(GenKind::Psk);
        assert_eq!(s.order(), 4);
        s.set_kind(GenKind::Fsk);
        assert!(s.validate().is_ok());
    }

    /// Several tones at once: `sa gen multitone` and the dialog default to RMS 0.1 (a
    /// 9-of-66 grid at 0.5 would clip a 16-bit file); an explicit `--amp` wins.
    #[test]
    fn multitone_default_amp_does_not_clip() {
        assert_eq!(GenSpec::new(GenKind::Multitone).amp, MULTITONE_AMP);
        assert_eq!(GenSpec::new(GenKind::Psk).amp, 0.5);
        let mut s = GenSpec::dialog_default();
        s.set_kind(GenKind::Multitone);
        assert_eq!(s.amp, MULTITONE_AMP);
        // Back to PSK: the multitone default is not kept (one way only before).
        s.set_kind(GenKind::Psk);
        assert_eq!(s.amp, GenKind::Psk.default_amp());
        s.set_kind(GenKind::Multitone);
        s.amp = 0.05;
        s.set_kind(GenKind::Multitone);
        assert_eq!(s.amp, 0.05);
        s.set_kind(GenKind::Fsk);
        assert_eq!(s.amp, 0.05, "a value set by hand stays");
        let mut s = GenSpec::new(GenKind::Multitone);
        s.dur = 2.0;
        s.ofdm.tones = 66;
        s.ofdm.active = (6, 9);
        s.sr = 11025.0;
        s.freq = 420.0;
        s.baud = 47.115;
        let x = generate(&s, &no_progress).unwrap().samples;
        let peak = x
            .as_real()
            .unwrap()
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(peak < 1.0, "peak {peak}");
        let back = GenSpec::parse_args(&["multitone".to_string()]).unwrap();
        assert_eq!(back.amp, MULTITONE_AMP);
    }

    #[test]
    fn titles() {
        let mut s = GenSpec::new(GenKind::Psk);
        s.baud = 1200.0;
        assert_eq!(s.title(), "gen_PSK4_1200Bd");
        s.kind = GenKind::Qam;
        s.order = Some(64);
        assert_eq!(s.title(), "gen_QAM64_1200Bd");
        let mut f = GenSpec::new(GenKind::Fsk);
        f.levels = 8;
        f.baud = 100.0;
        assert_eq!(f.title(), "gen_MFSK8_100Bd_200Hz");
        let o = GenSpec::new(GenKind::Ofdm);
        assert_eq!(o.title(), "gen_OFDM30_66.67Bd");
        assert_eq!(GenSpec::new(GenKind::Gmsk).title(), "gen_GMSK_BT0.3_300Bd");
    }

    #[test]
    fn progress_is_monotonic_and_cancels() {
        let mut s = GenSpec::new(GenKind::Psk);
        s.pulse = PulseKind::Rrc;
        s.dur = 30.0;
        s.snr = Some(10.0);
        let last = std::sync::Mutex::new(-1.0f32);
        let calls = AtomicUsize::new(0);
        let p = |f: f32| {
            let mut l = last.lock().unwrap();
            assert!(f >= *l, "{f} < {l}");
            *l = f;
            calls.fetch_add(1, Ordering::Relaxed);
            ControlFlow::Continue(())
        };
        generate(&s, &p).unwrap();
        assert!(calls.load(Ordering::Relaxed) > 5);
        assert_eq!(*last.lock().unwrap(), 1.0);
        for k in [GenKind::Psk, GenKind::Ofdm, GenKind::Fsk, GenKind::Gfsk] {
            let mut s = GenSpec::new(k);
            s.dur = 30.0;
            let n = AtomicUsize::new(0);
            let cancel = |_: f32| {
                if n.fetch_add(1, Ordering::Relaxed) >= 2 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            };
            assert_eq!(
                generate(&s, &cancel).unwrap_err(),
                GenError::Cancelled,
                "{k:?}"
            );
        }
    }

    #[test]
    fn op_params_hold_spec_and_command() {
        let s = GenSpec::dialog_default();
        let v = s.op_params();
        let back: GenSpec = serde_json::from_value(v["spec"].clone()).unwrap();
        assert_eq!(back, s.canonical());
        assert_eq!(back.to_cli_args(), s.to_cli_args());
        assert_eq!(v["cli"].as_str().unwrap(), s.cli_line());
    }
}
