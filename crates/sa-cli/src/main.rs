//! `sa` — headless command-line interface to Signals Analyzer operations.

mod batch_cmd;
mod classify_cmd;
mod fsk_cmd;
mod multitone_cmd;
mod ofdm_cmd;
mod pp_quality_cmd;
mod session_cmd;

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use sa_core::Samples;
use sa_io::{
    ChannelSelection, Endianness, RawFile, RawFormat, SampleType, WavFile, WavSampleFormat,
};

#[derive(Debug, Parser)]
#[command(name = "sa", version, about = "Signals Analyzer command-line tools")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Print format information, duration, sample rate and peak/RMS per channel.
    Info(InfoArgs),
    /// Quick preview of a whole file, as in the app's Open file explorer: the detected format
    /// (WAV header, or the guessed data format), a bounded strided read (multi-GB files read
    /// at most --budget-mb), the envelope peak, the strongest line and optionally the quick
    /// sonogram as a PNG. RAW options (--type, --raw-sr, --data-start, --prescale…) are SA's
    /// "Use options".
    Preview(PreviewArgs),
    /// Signal generator (GEN-1, the OCG equivalent): a test signal into a WAV or RAW file;
    /// the app's File ▸ Generate signal… dialog has the same settings.
    Gen(GenArgs),
    /// Render a sonogram PNG (same STFT and palettes as the app).
    Sonogram(SonogramArgs),
    /// Apply an operation (same as the app's toolbars) and save the result. Operations:
    /// filter, remove_band, remove_rect, shift_down, shift_down_inv, invert, iq_to_real,
    /// limiter, derivative, copy, resample, shift; envelope, mfsk_clock, acf, ccf,
    /// correct_br (--param measured=… --param nominal=…), lowpass / highpass
    /// (--param fc=… [--param cycles=…]), rrc (--param br=… [--param alpha=…]: the WF RRC
    /// filter, zero-phase), phase_detector, isd_correct, double_half_wave
    /// (alias dhw: full-wave rectifier of a real detector output, for the clock line).
    /// --t A:B applies to every operation (whole-record ones run on the fragment cut first);
    /// copy without --t copies the whole record; acf / ccf --peaks N print the peak list.
    Op(OpArgs),
    /// Measurements on the selection: Measurement of Freq (freq), ADP baud rate (adp), averaged
    /// spectrum with peak list (spectrum).
    Measure(MeasureArgs),
    /// Involution / Harmonics (H-1…H-3): spectrum of the selection raised to the power N, the
    /// carrier from its line N·Fc, the sidelines N·Fc ± Br; --auto suggests n-Ary.
    Harmonics(HarmonicsArgs),
    /// Demodulators: PhasePlane (P-10…P-24) PSK or QAM with carrier PLL, clock recovery and
    /// RRC; FSK-2 (D-1…D-4) and universal MFSK (D-10…D-14) on a discriminator output (phase
    /// detector) with auto phase sync. Writes the bit stream (E-3).
    Demod(Box<DemodArgs>),
    /// The live upper graph of PhasePlane (P-36…P-39): AM (spectrum of the envelope, line at
    /// Br) or X^N (spectrum of x^N mixed down by --carrier, line at N·Fc) over one window of
    /// Blocks × 512 samples from --start. Prints the strongest line (or the line snapped near
    /// --click) and the BR (AM) or carrier F / N (X^N) a click on it gives.
    IsdView(IsdViewArgs),
    /// PhasePlane quality curve (P-44): every block of the selection (default about 300
    /// blocks of at least 256 symbols) demodulated on its own with --fc / --br / --n-ary …
    /// (the window's settings; PLL fast by default, as the window), printed as
    /// time,S/N rows (the P-20 relative S/N, MER in dB), with the longest good segment.
    #[command(name = "pp-quality")]
    PpQuality(pp_quality_cmd::PpQualityArgs),
    /// AOF — approximation by one frequency (A-1…A-4): points, histogram tones and spacing,
    /// recommended block length.
    Aof(fsk_cmd::AofArgs),
    /// Count freqs (D-22): grid size N (4…400) of an MFSK discriminator output between two
    /// markers on the extreme channels (Δf when the file is in Hz).
    CountFreqs(fsk_cmd::CountFreqsArgs),
    /// GMSK / MSK / GFSK helper (D-31): modulation index h, shift and B·T from a
    /// phase-detector output and Br.
    FskParams(fsk_cmd::FskParamsArgs),
    /// Auto-classifier (K-1…K-4): one report on a selection — occupied band, Br, carrier or
    /// tones, n-Ary, OFDM N / Δf / symbol rate — and the most probable class with a ranked
    /// list of the others (confidence 0…1 and the evidence). Without --t / --f the most
    /// active stretch and the band of the strongest signal are chosen.
    Classify(classify_cmd::ClassifyArgs),
    /// Batch (not in SA): one read-only operation (`--op info` | `classify`) over many files and
    /// directories, one table / CSV / JSON row per file. A file that fails gets an error row and
    /// the batch goes on; the exit status is 1 if any failed.
    Batch(batch_cmd::BatchArgs),
    /// Multitone grid (T-25): symbol length T, Br, the orthogonal tone grid (spacing 1/T,
    /// offset, N), the on/off activation matrix, tones per symbol and the tone histogram of
    /// parallel on/off-keyed tones (OFDM without a cyclic prefix).
    Multitone(multitone_cmd::MultitoneArgs),
    /// Bit stream viewer (D-30): raster with suggested row widths, sync word search.
    #[command(subcommand)]
    Bits(fsk_cmd::BitsCmd),
    /// OFDM module (M6): find-ct, adp, k-list, calc, channels, pseudo.
    #[command(subcommand)]
    Ofdm(ofdm_cmd::OfdmCmd),
    /// Sessions (E-5): `info` lists the sources, documents and windows of a .sasession file;
    /// `replay` re-runs its operation chain and writes the derived signals.
    #[command(subcommand)]
    Session(session_cmd::SessionCmd),
}

#[derive(Debug, Args)]
struct HarmonicsArgs {
    /// Input file (WAV, or any file with --raw).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
    /// WAV channel to load (0 = L); ignored with --iq.
    #[arg(long, default_value_t = 0)]
    channel: u16,
    /// Power N.
    #[arg(long, default_value_t = 4)]
    n: u32,
    /// Try N = 2, 3, 4, 6, 8, 12, 16 and suggest n-Ary (smallest N with a clear line; without
    /// one, the symmetry of the orders whose strongest lines agree on one carrier, H-4).
    #[arg(long)]
    auto: bool,
    /// Known Br (Bd, e.g. from `sa measure adp`): spacing of the sidelines N·Fc ± Br listed
    /// for every line, and the cyclic frequency of the band centre. Default: the measured
    /// sidelines.
    #[arg(long)]
    br: Option<f64>,
    /// Amplitude normalization before powering: magnitude (z^N/|z|^(N−1)), phase, none.
    #[arg(long, default_value = "magnitude")]
    normalize: String,
    /// V markers: time interval A:B in seconds.
    #[arg(long = "t", value_name = "A:B", value_parser = parse_pair, allow_hyphen_values = true)]
    time: Option<(f64, f64)>,
    /// H markers: frequency band LO:HI in Hz.
    #[arg(long = "f", value_name = "LO:HI", value_parser = parse_pair, allow_hyphen_values = true)]
    freq: Option<(f64, f64)>,
    /// The app's Harmonics window `(q)`: raise the selection to the power N relative to this
    /// carrier (Hz); a line at f of the original appears at N·(f − carrier).
    #[arg(long, value_name = "HZ", allow_negative_numbers = true)]
    q_carrier: Option<f64>,
    /// With --q-carrier: Measurement of Freq of the line in this band of the (q) signal
    /// (LO:HI, Hz of the (q) window); prints the real carrier carrier + f/N.
    #[arg(long, value_name = "LO:HI", value_parser = parse_pair, allow_hyphen_values = true)]
    q_line: Option<(f64, f64)>,
    /// With --q-carrier: write the (q) signal (complex) as a stereo float WAV.
    #[arg(long, value_name = "WAV")]
    q_out: Option<PathBuf>,
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct IsdViewArgs {
    /// Input file (WAV, or any file with --raw).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
    /// WAV channel to load (0 = L); ignored with --iq.
    #[arg(long, default_value_t = 0)]
    channel: u16,
    /// Mode: am or xn.
    #[arg(long, default_value = "xn")]
    mode: String,
    /// N of the X^N mode.
    #[arg(long, default_value_t = 4)]
    n: u32,
    /// Blocks of 512 samples (1…200).
    #[arg(long, default_value_t = 30)]
    blocks: usize,
    /// Start of the window (s); clamped into the V range.
    #[arg(long, default_value_t = 0.0)]
    start: f64,
    /// Carrier (Hz) the record is mixed down by (X^N).
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    carrier: f64,
    /// Snap to the line near this display frequency (Hz) instead of the strongest one.
    #[arg(long, allow_negative_numbers = true)]
    click: Option<f64>,
    /// Snap tolerance of --click (Hz).
    #[arg(long, default_value_t = 20.0)]
    tol: f64,
    /// V markers: time interval A:B in seconds.
    #[arg(long = "t", value_name = "A:B", value_parser = parse_pair, allow_hyphen_values = true)]
    time: Option<(f64, f64)>,
    /// H markers: frequency band LO:HI in Hz.
    #[arg(long = "f", value_name = "LO:HI", value_parser = parse_pair, allow_hyphen_values = true)]
    freq: Option<(f64, f64)>,
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DemodKind {
    /// n-ary PSK (--n-ary).
    Psk,
    /// QAM (--qam 16|32|64).
    Qam,
    /// FSK-2 on a discriminator output (--lo/--hi on the two levels, --threshold).
    Fsk2,
    /// Universal MFSK (--levels, --lo/--hi on the extreme levels).
    Mfsk,
}

#[derive(Debug, Args)]
struct DemodArgs {
    /// PSK or QAM.
    #[arg(value_enum)]
    kind: DemodKind,
    /// Input file (WAV, or any file with --raw).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
    /// WAV channel to load (0 = L); ignored with --iq.
    #[arg(long, default_value_t = 0)]
    channel: u16,
    /// Carrier in Hz (PSK/QAM).
    #[arg(long, allow_negative_numbers = true)]
    fc: Option<f64>,
    /// Symbol rate in Bd (FSK/MFSK: default the file's Br).
    #[arg(long)]
    br: Option<f64>,
    #[command(flatten)]
    fsk: fsk_cmd::FskDemodOpts,
    /// n-Ary of PSK (1 = carrier PLL off).
    #[arg(long = "n-ary", default_value_t = 4)]
    n_ary: u32,
    /// QAM order: 16, 32 or 64.
    #[arg(long, default_value_t = 16)]
    qam: u32,
    /// Matched RRC roll-off α, or "off".
    #[arg(long, default_value = "0.35")]
    rrc: String,
    /// PLL speed: slow, medium, fast (SA's quick), hard. The app's PhasePlane opens with Fast (SA's Quick):
    /// give `--pll fast` to reproduce its result (the loops differ, e.g. the tracked carrier).
    #[arg(long, default_value = "medium")]
    pll: String,
    /// Switch the clock (symbol timing) recovery off.
    #[arg(long)]
    no_clock: bool,
    /// Manual clock phase (symbols) — the timing when --no-clock.
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    clock_phase: f64,
    /// Exact phase tune, degrees.
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    phase: f64,
    /// Offset mode (OQPSK): off, on, auto.
    #[arg(long, default_value = "off")]
    offset: String,
    /// Switch the coarse carrier acquisition (AFC) off.
    #[arg(long)]
    no_afc: bool,
    /// Carrier range, Hz (GitHub #27): neither the AFC nor the carrier PLL moves the carrier
    /// more than this from --fc. 0 = auto (0.9·Br/M, at least 0.1·Br, at most Br/4; QAM as M = 4).
    #[arg(long, value_name = "HZ", default_value_t = 0.0)]
    carrier_range: f64,
    /// V markers: time interval A:B in seconds.
    #[arg(long = "t", value_name = "A:B", value_parser = parse_pair, allow_hyphen_values = true)]
    time: Option<(f64, f64)>,
    /// H markers: frequency band LO:HI in Hz of the recording. PSK/QAM: the band is filtered
    /// first (Filter, T-3; with --t only the fragment); FSK-2/MFSK: the phase detector of
    /// the band runs first (with --br as its LPF) and --lo/--hi/--lines are then in Hz.
    #[arg(long = "f", value_name = "LO:HI", value_parser = parse_pair, allow_hyphen_values = true)]
    freq: Option<(f64, f64)>,
    /// Write the bit stream to this file.
    #[arg(long, value_name = "FILE")]
    bits: Option<PathBuf>,
    /// Bit stream format: bin (0/1 text), bytes (packed), hex (x-separated), symbols (code map).
    #[arg(long, default_value = "bin")]
    bits_format: String,
    /// Differential decoding (PSK): bits and code-map symbols from the phase steps.
    #[arg(long)]
    differential: bool,
    /// π/4-DQPSK: decide on 8 PSK points, dibits from the phase steps (implies differential).
    #[arg(long)]
    pi4_dqpsk: bool,
    /// Swap I and Q before the bit mapping (the other OQPSK lock state).
    #[arg(long)]
    swap_iq: bool,
    /// PSK/QAM: ISD corrector first, then demodulate the corrected signal (the PhasePlane's
    /// Auto ×N, then Start with Corr-ON). KEY=VALUE, repeatable: mode=am|xn|both (default
    /// xn), degree=N (4), steps=N single Auto steps (5), blocks=N (30), taps=N (21),
    /// improved=0|1 (1: the decision-directed stage; the app always uses it), training=N
    /// symbols (20000), start=SEC (the training span starts there, seconds from the start of
    /// the file, with --f of the filtered fragment; the app trains on its upper graph's
    /// window, P-55), track=MU (0.05: the corrected output follows a changing channel, PSK
    /// only; 0 = the trained taps); `auto` (or degree=auto): try the degrees 4, 8 and 12 with
    /// `steps` steps each and keep the best MER.
    #[arg(long = "isd", value_name = "KEY=VALUE")]
    isd: Vec<String>,
    /// PSK/QAM: adaptive equalizer (P-46, not in SA): a symbol-spaced FIR after the clock
    /// recovery, blind CMA then decision-directed LMS; prints the converged taps and the MER
    /// before / after it. Not with n-Ary 1 or OQPSK.
    #[arg(long)]
    eq: bool,
    /// Equalizer taps (odd, 3…63).
    #[arg(long = "eq-taps", value_name = "N", requires = "eq", allow_negative_numbers = true, default_value_t = sa_analysis::phaseplane::equalizer::EQ_TAPS_DEFAULT as i64)]
    eq_taps: i64,
    /// Equalizer step size μ (normalized LMS, (0, 1]); longer filters converge much more
    /// slowly, 11–21 taps suit most records.
    #[arg(long = "eq-mu", value_name = "X", requires = "eq", allow_negative_numbers = true, default_value_t = sa_analysis::phaseplane::equalizer::EQ_MU_DEFAULT)]
    eq_mu: f64,
    /// Train the equalizer on a known probe (P-57, not in SA): `s4285` (the built-in
    /// STANAG 4285 sync and probes, PSK-8) or a JSON file `{"symbols": [[re, im], null, …]}`
    /// (points of the unit-power constellation, `null` unknown; as written by
    /// --save-probe). Where the probe is found the equalizer trains on it, decision-directed
    /// between the probes; not found: blind, with a warning.
    #[arg(long, value_name = "s4285|FILE", requires = "eq")]
    probe: Option<String>,
    /// Learn the probe from the symbols of A:B seconds (one clean probe, 32…256 symbols) of a
    /// first demodulation, then demodulate again trained on it (P-59, the PhasePlane's
    /// Training ▸ From selection…).
    #[arg(long = "learn-probe", value_name = "A:B", value_parser = parse_pair, requires = "eq", conflicts_with = "probe", allow_hyphen_values = true)]
    learn_probe: Option<(f64, f64)>,
    /// Write the learned probe (--learn-probe) as JSON, for --probe FILE.
    #[arg(long = "save-probe", value_name = "FILE", requires = "learn_probe")]
    save_probe: Option<PathBuf>,
    /// Print the result as JSON. Br: "final … Br" (`stats.final_br`) is the mean strobe
    /// rate of the whole run (the time mapping and the ISD use it); "tracked: … BR"
    /// (`tracked.br`, `stats.tracked_br`) is the value the app's BR field shows after the
    /// run, the clock's running mean after its pull-in.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum MeasureKind {
    /// Precise frequency of the strongest line in the H band (C-3).
    Freq,
    /// Automatic definition of the symbol rate Br (B-2).
    Adp,
    /// Averaged power spectrum and its peaks (SP-1, SP-2).
    Spectrum,
}

#[derive(Debug, Args)]
struct MeasureArgs {
    /// What to measure.
    #[arg(value_enum)]
    what: MeasureKind,
    /// Input file (WAV, or any file with --raw).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
    /// WAV channel to load (0 = L); ignored with --iq.
    #[arg(long, default_value_t = 0)]
    channel: u16,
    /// V markers: time interval A:B in seconds.
    #[arg(long = "t", value_name = "A:B", value_parser = parse_pair, allow_hyphen_values = true)]
    time: Option<(f64, f64)>,
    /// H markers: frequency band LO:HI in Hz.
    #[arg(long = "f", value_name = "LO:HI", value_parser = parse_pair, allow_hyphen_values = true)]
    freq: Option<(f64, f64)>,
    /// Spectrum: segment (FFT) size, a power of two up to 1048576.
    #[arg(long, default_value_t = 16384)]
    fft: usize,
    /// Spectrum: zero-padding factor (power of two).
    #[arg(long, default_value_t = 1)]
    zero_pad: usize,
    /// Spectrum: window (kaiser, hann, hamming, blackman, blackman-harris, flattop, rect).
    #[arg(long, default_value = "blackman-harris")]
    win: String,
    /// Kaiser β.
    #[arg(long, default_value_t = 8.0)]
    beta: f64,
    /// Spectrum: overlap of the segments (0…0.95).
    #[arg(long, default_value_t = 0.5)]
    overlap: f64,
    /// Spectrum: averaging, mean or max (max-hold).
    #[arg(long, default_value = "mean")]
    avg: String,
    /// Spectrum: number of peaks to list (in the H band if given). DC (< 2 Hz, at least 4
    /// bins) and the Nyquist edge are skipped, a weaker peak counts only when the spectrum
    /// dips ≥ 3 dB between it and a stronger one (no sub-peaks of one line), and only peaks
    /// with a positive prominence are listed. The occupied bandwidth (−3 / −10 dB, 99 % power)
    /// of the band is printed too.
    #[arg(long, default_value_t = 10)]
    peaks: usize,
    /// Spectrum: rank the peaks by prominence (lines first, ≥ 6 dB) or by level.
    #[arg(long, default_value = "prominence")]
    rank: String,
    /// Spectrum: also write the spectrum as CSV (freq_hz,level_db).
    #[arg(long, value_name = "CSV")]
    csv: Option<PathBuf>,
    /// ADP: lowest / highest Br to consider, LO:HI Bd.
    #[arg(long, value_name = "LO:HI", value_parser = parse_pair)]
    br_range: Option<(f64, f64)>,
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
    /// Output: text, json, or csv (freq: one row; adp: the candidates; spectrum: the peaks).
    #[arg(long = "format", value_enum, default_value_t = TableFormat::Text)]
    out_format: TableFormat,
}

#[derive(Debug, Args)]
struct OpArgs {
    /// Operation name.
    name: String,
    /// Input file (WAV, or any file with --raw).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
    #[command(flatten)]
    seg: SegArgs,
    /// WAV channel to load (0 = L); ignored with --iq.
    #[arg(long, default_value_t = 0)]
    channel: u16,
    /// V markers: time interval A:B in seconds. Operations of the whole record (filter,
    /// shift, resample…) run on this fragment, cut first; copy without --t: the whole record.
    #[arg(long = "t", value_name = "A:B", value_parser = parse_pair, allow_hyphen_values = true)]
    time: Option<(f64, f64)>,
    /// H markers: frequency band LO:HI in Hz.
    #[arg(long = "f", value_name = "LO:HI", value_parser = parse_pair, allow_hyphen_values = true)]
    freq: Option<(f64, f64)>,
    /// Resample: target sample rate in Hz (fractional allowed).
    #[arg(long, allow_negative_numbers = true)]
    sr: Option<f64>,
    /// Shift spectrum: Δf in Hz (fractional, may be negative).
    #[arg(long, allow_negative_numbers = true)]
    hz: Option<f64>,
    /// Shift band down: guard between 0 Hz and the band, Hz.
    #[arg(long)]
    guard: Option<f64>,
    /// Band filters: transition (edge) width in Hz.
    #[arg(long)]
    transition: Option<f64>,
    /// Limiter: clip threshold (omit for the ideal limiter).
    #[arg(long)]
    threshold: Option<f64>,
    /// Further parameters as KEY=VALUE (atten, cutoff, fade, scale_by_sr, ...).
    #[arg(long = "param", value_name = "KEY=VALUE")]
    params: Vec<String>,
    /// Parameters as positional KEY=VALUE after the file (e.g. `mode=am degree=8 taps=21`
    /// for isd-correct; br=… carrier=… if not measured).
    #[arg(value_name = "KEY=VALUE")]
    kv: Vec<String>,
    /// Output format: wav-f32 (default, lossless), wav-pcm16, raw-f32, raw-i16, sigmf
    /// (I/Q → stereo WAV or interleaved RAW / cf32_le SigMF).
    #[arg(long, value_enum, default_value_t = SaveFormat::WavF32)]
    format: SaveFormat,
    /// Save an I/Q result as a real (mono) signal (E-6, Save As "Real"): moved up by
    /// --real-shift, resampled to --real-sr, scaled by --real-scale. A real result is written
    /// as it is.
    #[arg(long)]
    real: bool,
    /// --real: shift in Hz (a component at f is at f + shift). Default: the carrier of the
    /// source signal if known (ISD corrector output), else the occupied band centred at
    /// a quarter of the output rate.
    #[arg(long, requires = "real", allow_negative_numbers = true)]
    real_shift: Option<f64>,
    /// --real: output sample rate in Hz (fractional allowed). Default: the document's rate,
    /// raised to a common rate if the shifted band does not fit.
    #[arg(long, requires = "real", allow_negative_numbers = true)]
    real_sr: Option<f64>,
    /// --real: peak (normalize the peak to --real-peak dBFS) or keep (the level as it is;
    /// lowered to full scale for wav-pcm16 / raw-i16 if it would clip).
    #[arg(long, requires = "real", value_enum, default_value_t = RealScaleArg::Peak)]
    real_scale: RealScaleArg,
    /// --real with --real-scale peak: the peak level, dBFS (−60…0; default −1). An error
    /// with --real-scale keep.
    #[arg(long, requires = "real", allow_negative_numbers = true)]
    real_peak: Option<f64>,
    /// acf / ccf: also print the N strongest peaks — lag (samples, ms), refined lag
    /// (parabola through 3 samples), 1/lag and level — as the app's ACF peak panel. ACF:
    /// beyond the zero-lag lobe; CCF: lags from the fragment's start, its match with itself
    /// left out.
    #[arg(long, value_name = "N")]
    peaks: Option<usize>,
    /// Output file (`-o /dev/null` to only print the result, e.g. with --peaks).
    #[arg(short, long)]
    output: PathBuf,
}

/// Level of `sa op --real` output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum RealScaleArg {
    /// Normalize the peak to --real-peak dBFS.
    Peak,
    /// Keep the level.
    Keep,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SaveFormat {
    /// WAV, 32-bit float.
    WavF32,
    /// WAV, 16-bit PCM.
    WavPcm16,
    /// Headerless little-endian float32.
    RawF32,
    /// Headerless little-endian int16.
    RawI16,
    /// SigMF pair: .sigmf-meta + .sigmf-data (cf32_le / rf32_le).
    Sigmf,
}

/// Output of the commands that print a result table (E-4): `text` (default), `json` (same as
/// `--json`) or `csv` — the table the app's "Export CSV…" writes (header row, `.` decimal
/// point; see `sa_analysis::export`), printed to stdout. One scheme for every command:
/// `measure freq|adp|spectrum`, `aof` (`--table points|histogram|tones`), `count-freqs`,
/// `ofdm find-ct`, `ofdm channels`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub(crate) enum TableFormat {
    /// Human-readable text.
    #[default]
    Text,
    /// JSON (as --json).
    Json,
    /// CSV of the result table.
    Csv,
}

/// G-2: an output file (`--csv`, `--matrix`…) must not be the source file.
pub(crate) fn guard_output(out: &std::path::Path, src: &std::path::Path) -> Result<()> {
    if sa_io::same_file(out, src) {
        bail!(
            "refusing to overwrite the source file {} (sources are never modified)",
            src.display()
        );
    }
    Ok(())
}

/// Print a CSV table to `out`.
pub(crate) fn print_csv(out: &mut impl Write, t: &sa_analysis::export::Table) -> Result<()> {
    out.write_all(t.to_csv().as_bytes())?;
    Ok(())
}

fn parse_pair(s: &str) -> Result<(f64, f64), String> {
    let (a, b) = s
        .split_once(':')
        .ok_or_else(|| format!("expected A:B, got '{s}'"))?;
    let a: f64 = a.trim().parse().map_err(|_| format!("bad number '{a}'"))?;
    let b: f64 = b.trim().parse().map_err(|_| format!("bad number '{b}'"))?;
    if !(a.is_finite() && b.is_finite()) {
        return Err(format!("bad range '{s}'"));
    }
    Ok((a, b))
}

#[derive(Debug, Args)]
struct SonogramArgs {
    /// Input file (WAV, or any file with --raw).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
    #[command(flatten)]
    seg: SegArgs,
    /// WAV channel to load (0 = L); ignored with --iq.
    #[arg(long, default_value_t = 0)]
    channel: u16,
    /// SizeFFT (power of two, 16..65536).
    #[arg(long, default_value_t = 1024)]
    fft: usize,
    /// Shear (step between FFT blocks in samples). Default: automatic — about 1024 columns
    /// over the record (at most --max-width), between SizeFFT/8 and SizeFFT.
    #[arg(long)]
    hop: Option<usize>,
    /// Frequency range LO:HI in Hz: only these rows are drawn (a vertical zoom; the height
    /// is the bins of the band, max-pooled to --max-height).
    #[arg(long = "f", value_name = "LO:HI", value_parser = parse_pair, allow_hyphen_values = true)]
    freq: Option<(f64, f64)>,
    /// WinF: kaiser, hann, hamming, blackman, blackman-harris, flattop, triangular, rect.
    #[arg(long, default_value = "kaiser")]
    win: String,
    /// Kaiser β.
    #[arg(long, default_value_t = 8.0)]
    beta: f64,
    /// Image: dynamic range (Top − Bottom) in dB. Default: automatic with the SA scale (as the
    /// app's colour control: the noise floor 6 dB above Bottom, 30–120 dB), 50 dB with dBFS.
    #[arg(long)]
    image: Option<f32>,
    /// Level at the top of the palette, in dB of `--scale`. Default: the automatic level of
    /// the app's sonogram (Top = 99.5th percentile + 5 dB, at least median + 35 dB; on a quiet
    /// recording, median under SA's 3 dB, on the amplitude over SA's "+1": 99.5th percentile plus
    /// 1 dB, at least the floor + 35 dB, Bottom 6 dB under the floor), so weak
    /// recordings are not drawn black. Give a value to fix it. For a Filter result (Signals
    /// Analyzer metadata) the level comes from the kept band, as in the app.
    #[arg(long, allow_negative_numbers = true)]
    top: Option<f32>,
    /// Level scale: `sa` — SA's 20·log10(|X|/N + 1) on the 16-bit scale (0 dB = silence,
    /// ≈ 96 dB = 16-bit range), as the app; `dbfs` — 0 dBFS = full-scale tone; `psd` — power
    /// spectral density in dB/Hz (|X|²/(fs·Σw²), one-sided for real input, two-sided for
    /// I/Q): the noise floor does not move with --fft or --win (S-10).
    #[arg(long, default_value = "sa")]
    scale: String,
    /// Avg: Welch averaging of K = 1, 2, 4 or 8 FFT blocks per column (50 % overlap, centred
    /// on the column; a column spans (K+1)·SizeFFT/2 samples): less speckle, weak steady
    /// signals stand out, short bursts and keying smear (S-10).
    #[arg(long, default_value_t = 1, value_parser = parse_avg)]
    avg: usize,
    /// ALC: normalize every FFT block by its strongest component.
    #[arg(long)]
    alc: bool,
    /// HRes (SA 6.1.2.0): SA's sharpening (unsharp mask) along frequency — narrower traces,
    /// darker floor; each column is rescaled to its strongest signal (do not measure levels).
    #[arg(long)]
    hres: bool,
    /// Palette: sa, gray, viridis, inferno, green, sa-red, sa-violet, bipolar.
    #[arg(long, default_value = "sa")]
    palette: String,
    /// Maximum image width; FFT columns are max-pooled to fit.
    #[arg(long, default_value_t = 2048)]
    max_width: usize,
    /// Maximum image height; bins are max-pooled to fit.
    #[arg(long, default_value_t = 2048)]
    max_height: usize,
    /// Output PNG (`-o /dev/null`: only print the report).
    #[arg(short, long)]
    output: PathBuf,
}

#[derive(Debug, Args)]
struct InfoArgs {
    /// Input file (WAV, or any file with --raw).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
    #[command(flatten)]
    seg: SegArgs,
}

/// Read only a segment of the input (U-7): straight from its position in the file, the rest
/// is never read. Time 0 of the result is the segment's start.
#[derive(Debug, Clone, Copy, Default, Args)]
struct SegArgs {
    /// Start of the segment, seconds from the start of the file.
    #[arg(long, value_name = "SECONDS")]
    start: Option<f64>,
    /// Duration of the segment, seconds (default: to the end of the file).
    #[arg(long, value_name = "SECONDS")]
    duration: Option<f64>,
}

impl SegArgs {
    /// `true` if a segment is asked for.
    fn is_set(&self) -> bool {
        self.start.is_some() || self.duration.is_some()
    }

    /// The segment at `sample_rate` (`None`: the whole file).
    fn segment(&self, sample_rate: f64) -> Result<Option<sa_io::Segment>> {
        if !self.is_set() {
            return Ok(None);
        }
        let start = self.start.unwrap_or(0.0);
        if !(start.is_finite() && start >= 0.0) {
            bail!("--start must be 0 or more seconds, got {start}");
        }
        let len = match self.duration {
            Some(d) if !(d.is_finite() && d > 0.0) => {
                bail!("--duration must be a positive number of seconds, got {d}")
            }
            Some(d) => sa_io::Segment::from_secs(0.0, d, sample_rate).len.max(1),
            None => u64::MAX,
        };
        Ok(Some(sa_io::Segment::new(
            sa_io::Segment::from_secs(start, 0.0, sample_rate).start,
            len,
        )))
    }
}

#[derive(Debug, Args)]
struct PreviewArgs {
    /// Input file (WAV, or any file as data).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
    /// Preview columns.
    #[arg(long, default_value_t = 512)]
    columns: usize,
    /// Most bytes read, in MiB (files whose data fit are read completely).
    #[arg(long = "budget-mb", default_value_t = 16)]
    budget_mb: u64,
    /// FFT size of the quick sonogram.
    #[arg(long, default_value_t = 512)]
    fft: usize,
    /// Write the quick sonogram (automatic level) to this PNG.
    #[arg(short, long)]
    output: Option<PathBuf>,
}

#[derive(Debug, Clone, Args)]
struct RawArgs {
    /// Read the file as headerless samples ("Open As Data"). Implied by --type and by a raw
    /// extension (.cf32, .cs16, .cs8, .cu8, .raw, .iq, .bin…), a Save As sidecar or a file
    /// name with the sample type and the rate; other files without a RIFF header are "not a
    /// sound file" and need the format (--type, --raw-sr…). SDR file-name hints (`_48000SPS`,
    /// `_10845000HZ`, `_14485kHz`, gqrx) fill in the format and the sample rate unless given
    /// explicitly.
    #[arg(long)]
    raw: bool,
    /// RAW sample type: u8, i8, i16, i24, i32, f32, f64, or an SDR I/Q type cf32, cf64, cs16,
    /// cs8, cu8 (implies --iq).
    #[arg(long = "type", value_name = "TYPE", value_parser = parse_sample_type)]
    sample_type: Option<(SampleType, bool)>,
    /// RAW byte order (default: little, or the sidecar's).
    #[arg(long, value_enum)]
    endian: Option<Endian>,
    /// RAW samples are interleaved I/Q (WAV: load channels L/R as I/Q).
    #[arg(long, conflicts_with = "no_iq")]
    iq: bool,
    /// WAV: load one channel (--channel) even if the file says it holds I/Q (SA metadata as
    /// written by Save As / `sa gen --complex`, or an SDR recorder's `auxi` chunk).
    #[arg(long)]
    no_iq: bool,
    /// RAW sample rate in Hz (default: from the file name or the sidecar, else 8000).
    #[arg(long = "raw-sr", value_name = "HZ", allow_negative_numbers = true)]
    raw_sr: Option<f64>,
    /// SA's "Data start": bytes skipped at the start of the file (implies --raw; a WAV is
    /// then read as data with its header's format).
    #[arg(long = "data-start", value_name = "BYTES")]
    data_start: Option<u64>,
    /// SA's pre-scaler: gain applied while reading as data (implies --raw).
    #[arg(long, value_name = "X")]
    prescale: Option<f32>,
    /// Interleaved channels in a data file, 1–16 (implies --raw; with --iq each channel is an
    /// I/Q pair).
    #[arg(long = "raw-channels", value_name = "N")]
    raw_channels: Option<u16>,
    /// Channel to read from a multi-channel data file, 1-based (SA's `Ch - N`).
    #[arg(long = "raw-channel", value_name = "K")]
    raw_channel: Option<u16>,
    /// SigMF archive (.sigmf): recording to read, 1-based (default: the first).
    #[arg(long, value_name = "K", default_value_t = 1)]
    recording: usize,
    /// Aaronia `.aid`: also read the contiguous following part files (`…_part0001_…`,
    /// `…_part0002_…`) as one signal; parts that do not continue without a gap are never
    /// joined (the gap in µs is reported). `--raw-sr` replaces the rate derived from the
    /// header timer.
    #[arg(long)]
    join_parts: bool,
    /// Read only this segment (`--start` / `--duration` of the commands that have them).
    #[arg(skip)]
    seg: SegArgs,
}

impl RawArgs {
    /// These options reading only the segment `seg` (U-7).
    fn with_segment(&self, seg: &SegArgs) -> RawArgs {
        RawArgs {
            seg: *seg,
            ..self.clone()
        }
    }

    /// The segment to read at `sample_rate` (clamped to `frames`); an empty one (past the
    /// end) is an error.
    ///
    /// Without `--duration` the segment runs to the end of the file, but at most
    /// [`sa_io::DECODED_BUDGET_BYTES`] of decoded samples (as the app's default segment); a
    /// note on stderr says so.
    fn segment(&self, e: &sa_io::Extent) -> Result<Option<sa_io::Segment>> {
        let (sample_rate, frames) = (e.sample_rate, e.frames);
        let Some(seg) = self.seg.segment(sample_rate)? else {
            return Ok(None);
        };
        let mut c = seg.clamp(frames);
        if c.len == 0 {
            bail!(
                "the segment starts at {} s, after the end of the file ({} s)",
                seg.start_secs(sample_rate),
                frames as f64 / sample_rate
            );
        }
        let max = e.max_frames(sa_io::DECODED_BUDGET_BYTES);
        if self.seg.duration.is_none() && c.len > max {
            c.len = max;
            static NOTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !NOTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!(
                    "note: no --duration: reading {:.3} s from --start ({} MB of samples in \
                     memory at most); give --duration to read more",
                    c.duration_secs(sample_rate),
                    sa_io::DECODED_BUDGET_BYTES / 1_000_000
                );
            }
        }
        Ok(Some(c))
    }

    /// `true` if explicit data options force reading the file as headerless data.
    fn forced_raw(&self) -> bool {
        self.raw
            || self.sample_type.is_some()
            || self.data_start.is_some()
            || self.prescale.is_some()
            || self.raw_channels.is_some()
            || self.raw_channel.is_some()
    }

    /// `true` if any data option (SA's Use options) is given: the format of a file that is
    /// not a sound file is then the user's (F-12).
    fn any_data_option(&self) -> bool {
        self.forced_raw() || self.iq || self.raw_sr.is_some() || self.endian.is_some()
    }

    /// `true` if `file` is read as headerless data (a `.sigmf-data` with its metadata is
    /// SigMF unless data options are given): options that force data (`--raw`, `--type`,
    /// `--data-start`, `--prescale`, `--raw-channels`, `--raw-channel`); a file with a RIFF
    /// header that does not parse as WAV, with any data option (F-12: the user's format); a
    /// file without a RIFF header that has a raw extension, any data option, or a known
    /// format (sidecar, file name with the sample type and the rate). Other files are opened
    /// as WAV, which fails with the "not a sound file" / "damaged WAV header" error. A valid
    /// WAV is read by its header whatever its extension, never as data by `--iq`,
    /// `--raw-sr` or `--endian` alone.
    fn is_raw(&self, file: &std::path::Path) -> bool {
        if self.forced_raw() {
            return true;
        }
        if sa_io::sigmf::is_sigmf(file) {
            return false;
        }
        // A valid WAV is read by its header whatever its extension; a RIFF that does not
        // parse is data only with the user's options.
        if sa_io::has_riff_header(file) {
            return self.any_data_option() && WavFile::open(file).is_err();
        }
        if sa_io::looks_raw(file) {
            return true;
        }
        if !file.is_file() {
            return false;
        }
        self.any_data_option() || sa_io::FileProbe::probe(file).is_ok_and(|p| p.format_confirmed())
    }

    /// `true` if `file` is read as a SigMF recording (by its metadata).
    fn is_sigmf(&self, file: &std::path::Path) -> bool {
        !self.forced_raw() && sa_io::sigmf::is_sigmf(file)
    }

    /// `true` if `file` is an Aaronia `.aid` (by its block header) read natively.
    fn is_aid(&self, file: &std::path::Path) -> bool {
        !self.forced_raw() && sa_io::aid::is_aid(file)
    }

    /// 0-based index of the SigMF archive recording.
    fn recording_index(&self) -> Result<usize> {
        if self.recording == 0 {
            bail!("--recording is 1-based");
        }
        Ok(self.recording - 1)
    }
}

/// Open the Aaronia `.aid` recording `file` (`--join-parts`, `--raw-sr`).
fn open_aid(file: &std::path::Path, r: &RawArgs) -> Result<sa_io::AidFile> {
    let o = sa_io::aid::AidOptions {
        sample_rate: r.raw_sr,
        ..Default::default()
    };
    sa_io::AidFile::open_with(file, r.join_parts, &o)
        .with_context(|| format!("opening {}", file.display()))
}

/// Peak and RMS of I and Q of an `.aid` recording, read in blocks.
fn aid_stats(f: &sa_io::AidFile) -> Result<Vec<(f32, f32)>> {
    const BLOCK: u64 = 1 << 20;
    let (mut peak, mut sum) = ([0f32; 2], [0f64; 2]);
    let mut start = 0;
    while start < f.frames() {
        if let Samples::Complex(v) = f.read_range(start, BLOCK)? {
            for z in v.iter() {
                peak[0] = peak[0].max(z.re.abs());
                peak[1] = peak[1].max(z.im.abs());
                sum[0] += f64::from(z.re) * f64::from(z.re);
                sum[1] += f64::from(z.im) * f64::from(z.im);
            }
        }
        start += BLOCK;
    }
    let n = f.frames().max(1) as f64;
    Ok((0..2)
        .map(|i| (peak[i], (sum[i] / n).sqrt() as f32))
        .collect())
}

/// The `Label: value` lines of an `.aid` recording's metadata.
fn write_aid_rows(out: &mut impl Write, f: &sa_io::AidFile) -> Result<()> {
    for (k, v) in f.info().rows() {
        if k.is_empty() {
            writeln!(out, "  {v}")?;
        } else {
            writeln!(out, "{k}: {v}")?;
        }
    }
    Ok(())
}

/// Open the SigMF recording `file` (`--recording`).
fn open_sigmf(file: &std::path::Path, r: &RawArgs) -> Result<sa_io::sigmf::Recording> {
    sa_io::sigmf::Recording::open(file, r.recording_index()?)
        .with_context(|| format!("opening {}", file.display()))
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Endian {
    Little,
    Big,
}

fn parse_sample_type(s: &str) -> Result<(SampleType, bool), String> {
    sa_io::parse_raw_kind(s).ok_or_else(|| {
        format!("unknown sample type '{s}' (u8, i8, i16, u16, i24, i32, u32, f32, f64, cf32, cs16, cs8, cu8)")
    })
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum GenKind {
    /// Sine tone at --freq.
    Tone,
    /// White Gaussian noise with RMS --amp.
    Noise,
    /// PSK-N (--order N = 2…256, default 4) at carrier --freq and symbol rate --baud, pulse
    /// shape --pulse.
    Psk,
    /// QAM-16/32/64 (--order, default 16), pulse shape --pulse.
    Qam,
    /// BPSK at carrier --freq and symbol rate --baud.
    Bpsk,
    /// QPSK at carrier --freq and symbol rate --baud.
    Qpsk,
    /// 8-PSK (pulse shape --pulse).
    Psk8,
    /// 16-QAM (pulse shape --pulse).
    Qam16,
    /// π/4-DQPSK (pulse shape --pulse).
    Pi4Dqpsk,
    /// MSK at carrier --freq and bit rate --baud.
    Msk,
    /// GMSK with B·T --bt.
    Gmsk,
    /// Continuous-phase FSK/MFSK centred at --freq: --levels tones spaced by --shift Hz.
    Fsk,
    /// APCO-25-like C4FM at --freq: 4800 Bd, ±600/±1800 Hz, raised-cosine α 0.2.
    C4fm,
    /// Binary GFSK at --freq: index --h, Gaussian B·T --bt, --baud.
    Gfsk,
    /// OFDM with a cyclic prefix (--preset windrm|mil39|cis12|drm|test2 and overrides; output
    /// at --sr, or at the preset's Fd with --at-fd).
    Ofdm,
    /// Pseudo-OFDM without CP (MT-63-like): --tones tones spaced --shift Hz from --freq,
    /// DBPSK at --baud with a half-sine envelope.
    PseudoOfdm,
    /// Parallel multitone (T-25): --tones grid positions from --freq spaced --baud Hz (1/T),
    /// --active K or A:B tones on per symbol, --keying rect|smooth, --offset Hz.
    Multitone,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PulseKind {
    /// Rectangular pulses.
    Rect,
    /// Root-raised cosine (roll-off --alpha).
    Rrc,
    /// Gaussian-filtered rectangle (--bt).
    Gauss,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum OutFormat {
    /// WAV, 16-bit PCM.
    #[value(alias = "wav-pcm16")]
    Pcm16,
    /// WAV, 32-bit float.
    #[value(alias = "wav-f32")]
    F32,
    /// Headerless little-endian float32 (I/Q: interleaved, i.e. cf32) with a sidecar.
    #[value(alias = "cf32")]
    RawF32,
    /// Headerless little-endian int16 (I/Q: interleaved, i.e. cs16) with a sidecar.
    #[value(alias = "cs16")]
    RawI16,
    /// SigMF pair (.sigmf-meta + .sigmf-data, cf32_le / rf32_le).
    Sigmf,
}

#[derive(Debug, Args)]
struct GenArgs {
    /// Signal type.
    #[arg(value_enum)]
    kind: GenKind,
    /// Sample rate in Hz.
    #[arg(long, default_value_t = 8000.0, allow_negative_numbers = true)]
    sr: f64,
    /// Tone / carrier frequency in Hz (may be negative for complex output).
    #[arg(long, default_value_t = 1000.0, allow_negative_numbers = true)]
    freq: f64,
    /// Symbol rate in Bd (bpsk, qpsk).
    #[arg(long, default_value_t = 300.0, allow_negative_numbers = true)]
    baud: f64,
    /// Duration in seconds.
    #[arg(long, default_value_t = 1.0, allow_negative_numbers = true)]
    dur: f64,
    /// Add white Gaussian noise at this SNR in dB (signal power / noise power over the full
    /// band; may be negative).
    #[arg(long, allow_negative_numbers = true)]
    snr: Option<f64>,
    /// Amplitude (RMS for noise, OFDM and multitone). Default 0.5; multitone 0.1.
    #[arg(long, allow_negative_numbers = true)]
    amp: Option<f64>,
    /// Generate complex I/Q (written as stereo L = I, R = Q, or interleaved I/Q RAW).
    #[arg(long)]
    complex: bool,
    /// Constellation order of psk (2…256, default 4) and qam (16, 32, 64; default 16).
    #[arg(long)]
    order: Option<u32>,
    /// Add a real (or, with --complex, complex) tone FREQ:AMP on top of the signal; repeatable.
    #[arg(long = "add-tone", value_name = "FREQ:AMP", value_parser = parse_tone, allow_hyphen_values = true)]
    add_tone: Vec<(f64, f64)>,
    /// Pulse shape for psk/qam/bpsk/qpsk/psk8/qam16/pi4-dqpsk.
    #[arg(long, value_enum, default_value_t = PulseKind::Rect)]
    pulse: PulseKind,
    /// RRC roll-off α.
    #[arg(long, default_value_t = 0.35)]
    alpha: f64,
    /// Gaussian B·T (gmsk, --pulse gauss).
    #[arg(long, default_value_t = 0.3)]
    bt: f64,
    /// FSK tone spacing in Hz.
    #[arg(long, default_value_t = 200.0)]
    shift: f64,
    /// FSK number of tones.
    #[arg(long, default_value_t = 2)]
    levels: u32,
    /// GFSK modulation index h.
    #[arg(long, default_value_t = 0.5)]
    h: f64,
    /// PSK/QAM through the multipath test channel [1, 0.4·e^{j0.7}, −0.2] (symbol-spaced).
    #[arg(long)]
    multipath: bool,
    /// Offset QPSK: Q delayed by half a symbol.
    #[arg(long)]
    oqpsk: bool,
    /// Linear carrier drift in Hz/s (Doppler).
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    doppler: f64,
    /// Random seed (noise, symbols).
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[command(flatten)]
    ofdm: ofdm_cmd::OfdmGenArgs,
    /// Output format: pcm16 / f32 (WAV) or raw-f32 / raw-i16 (headerless, I/Q interleaved,
    /// with a .json sidecar). The generator settings are stored in the file (saOP chunk /
    /// sidecar) and shown when it is opened.
    #[arg(long, value_enum, default_value_t = OutFormat::Pcm16)]
    format: OutFormat,
    /// Output file (WAV or RAW, see --format).
    #[arg(short, long)]
    output: PathBuf,
}

fn parse_tone(s: &str) -> Result<(f64, f64), String> {
    let (f, a) = s
        .split_once(':')
        .ok_or_else(|| format!("expected FREQ:AMP, got '{s}'"))?;
    let f: f64 = f
        .trim()
        .parse()
        .map_err(|_| format!("bad frequency '{f}'"))?;
    let a: f64 = a
        .trim()
        .parse()
        .map_err(|_| format!("bad amplitude '{a}'"))?;
    if !(f.is_finite() && a.is_finite()) {
        return Err(format!("bad tone '{s}'"));
    }
    Ok((f, a))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut out = std::io::stdout().lock();
    run_command(cli.command, &mut out)
}

fn run_command(cmd: Command, out: &mut impl Write) -> Result<()> {
    match cmd {
        Command::Info(a) => info(&a, out),
        Command::Preview(a) => preview(&a, out),
        Command::Gen(a) => gen_signal(&a, out),
        Command::Sonogram(a) => sonogram(&a, out),
        Command::Op(a) => run_op(&a, out),
        Command::Measure(a) => run_measure(&a, out),
        Command::Harmonics(a) => run_harmonics(&a, out),
        Command::Demod(a) => run_demod(&a, out),
        Command::IsdView(a) => run_isd_view(&a, out),
        Command::PpQuality(a) => pp_quality_cmd::run(&a, out),
        Command::Aof(a) => fsk_cmd::run_aof(&a, out),
        Command::CountFreqs(a) => fsk_cmd::run_count_freqs(&a, out),
        Command::FskParams(a) => fsk_cmd::run_fsk_params(&a, out),
        Command::Classify(a) => classify_cmd::run(&a, out),
        Command::Batch(a) => batch_cmd::run(&a, out),
        Command::Multitone(a) => multitone_cmd::run(&a, out),
        Command::Bits(c) => fsk_cmd::run_bits(&c, out),
        Command::Ofdm(c) => ofdm_cmd::run(c, out),
        Command::Session(c) => session_cmd::run(&c, out),
    }
}

/// Selection from `--t` / `--f`.
fn cli_selection(
    sr: f64,
    time: Option<(f64, f64)>,
    freq: Option<(f64, f64)>,
) -> sa_core::Selection {
    let mut sel = sa_core::Selection::default();
    if let Some((t0, t1)) = time {
        let s = |t: f64| (t.max(0.0) * sr).round() as usize;
        sel = sel.with_time(s(t0), s(t1));
    }
    if let Some((lo, hi)) = freq {
        sel = sel.with_freq(lo, hi);
    }
    sel
}

/// [`cli_selection`] for the operations that take the whole record without a time range
/// (`sa demod`, `sa pp-quality`): a `--t` interval that holds no sample of the record
/// (past its end, or empty) is an error instead of silently analysing the whole record.
fn cli_selection_in(
    sig: &sa_core::Signal,
    time: Option<(f64, f64)>,
    freq: Option<(f64, f64)>,
) -> Result<sa_core::Selection> {
    let sr = sig.info.sample_rate;
    let sel = cli_selection(sr, time, freq);
    if let Some((t0, t1)) = time
        && sel.time_clamped(sig.samples.len()).is_none()
    {
        anyhow::bail!(
            "--t {t0}:{t1} holds no sample of the record (0 … {:.3} s)",
            sig.samples.len() as f64 / sr
        );
    }
    Ok(sel)
}

fn op_error(what: &str, e: sa_analysis::OpError) -> anyhow::Error {
    match e {
        sa_analysis::OpError::Cancelled => anyhow::anyhow!("cancelled"),
        sa_analysis::OpError::Invalid(m) => anyhow::anyhow!("{what}: {m}"),
    }
}

fn run_measure(a: &MeasureArgs, out: &mut impl Write) -> Result<()> {
    use sa_analysis::measure;
    if let Some(csv) = &a.csv {
        guard_output(csv, &a.file)?;
    }
    // The document (signal and SA metadata): ADP needs `hz_scale` of a phase-detector output.
    let doc = fsk_cmd::load_doc(&a.file, &a.raw, a.channel)?;
    let hz_scale = doc.params.hz_scale;
    let sig = doc.signal;
    let sr = sig.info.sample_rate;
    let sel = cli_selection(sr, a.time, a.freq);
    let (r0, r1) = measure::selection_range(&sig, &sel);
    let span = format!(
        "{:.6}–{:.6} s ({} samples)",
        r0 as f64 / sr,
        r1 as f64 / sr,
        r1 - r0
    );
    let json = a.json || a.out_format == TableFormat::Json;
    let csv = a.out_format == TableFormat::Csv;
    match a.what {
        MeasureKind::Freq => {
            let m = measure::measure_freq(&sig, &sel, &sa_dsp::no_progress)
                .map_err(|e| op_error("Measurement of Freq", e))?;
            if csv {
                return print_csv(out, &sa_analysis::export::freq_table(&m, sr));
            }
            if json {
                writeln!(out, "{}", serde_json::to_string_pretty(&m)?)?;
                return Ok(());
            }
            let l = &m.line;
            writeln!(
                out,
                "Measurement of Freq: {:.6} Hz ± {:.6} Hz",
                l.freq, l.uncertainty_hz
            )?;
            writeln!(
                out,
                "  amplitude {:.6} ({:.2} dBFS), SNR {:.1} dB in {:.4} Hz",
                l.amp,
                20.0 * l.amp.max(1e-300).log10(),
                l.snr_db,
                l.noise_bw_hz
            )?;
            writeln!(
                out,
                "  band {:.3}–{:.3} Hz, {span}; analysed {:.6} s ({} samples, decimation {}, {:?} window)",
                m.band.0, m.band.1, l.duration_s, l.samples_used, l.decimation, l.window
            )?;
            if !l.status.is_ok() {
                writeln!(out, "  WARNING: {}", l.status.warning())?;
            }
        }
        MeasureKind::Adp => {
            let p = measure::AdpParams {
                min_br: a.br_range.map(|r| r.0.min(r.1)),
                max_br: a.br_range.map(|r| r.0.max(r.1)),
                hz_scale,
            };
            let r = measure::adp(&sig, &sel, &p, &sa_dsp::no_progress)
                .map_err(|e| op_error("ADP", e))?;
            if csv {
                return print_csv(out, &sa_analysis::export::adp_table(&r));
            }
            if json {
                writeln!(out, "{}", serde_json::to_string_pretty(&r)?)?;
                return Ok(());
            }
            match r.best {
                Some(b) => writeln!(
                    out,
                    "ADP: Br = {:.6} Bd{}, confidence {:.2} ({}{})",
                    b.br,
                    b.uncertainty
                        .map(|u| format!(" ± {u:.6}"))
                        .unwrap_or_default(),
                    r.confidence,
                    b.detector.name(),
                    if b.both { ", both detectors" } else { "" }
                )?,
                None => writeln!(out, "ADP: no clock found (enter Br manually)")?,
            }
            if let Some(p) = r.periodicity {
                writeln!(
                    out,
                    "  strongest periodicity: {:.6} Hz (period {:.3} ms, {}{}): {}",
                    p.br,
                    1000.0 / p.br,
                    p.detector.name(),
                    if p.both { ", both detectors" } else { "" },
                    match p.kind {
                        measure::LineKind::Clock => "a clock line too weak to trust",
                        k => k.note(),
                    }
                )?;
            }
            if let Some(act) = &r.activity {
                writeln!(
                    out,
                    "  bursts: on {:.0} % of the time, typical burst {:.1} ms ({} on-runs, {:.0} dB on/off)",
                    100.0 * act.duty,
                    1000.0 * act.median_on_s,
                    act.runs,
                    act.contrast_db
                )?;
            }
            writeln!(out, "  band {:.3}–{:.3} Hz, {span}", r.band.0, r.band.1)?;
            if !r.candidates.is_empty() {
                writeln!(out, "Candidates:")?;
            }
            for (i, c) in r.candidates.iter().enumerate() {
                writeln!(
                    out,
                    "  {}. {:.6} Bd  score {:.1} dB  prominence {:.1} dB  SNR {}  {}{}",
                    i + 1,
                    c.br,
                    c.score_db,
                    c.prominence_db,
                    c.snr_db
                        .map(|s| format!("{s:.1} dB"))
                        .unwrap_or_else(|| "-".into()),
                    c.detector.name(),
                    if c.both { " (both)" } else { "" }
                )?;
                if c.kind != measure::LineKind::Clock {
                    writeln!(out, "     [{}] {}", c.kind.name(), c.kind.note())?;
                }
            }
        }
        MeasureKind::Spectrum => {
            let window = sa_dsp::WindowKind::parse(&a.win, a.beta)
                .with_context(|| format!("unknown window '{}'", a.win))?;
            let averaging = sa_dsp::spectrum::Averaging::parse(&a.avg)
                .with_context(|| format!("unknown averaging '{}' (mean, max)", a.avg))?;
            let p = sa_dsp::spectrum::WelchParams {
                fft_size: a.fft,
                zero_pad: a.zero_pad,
                window,
                overlap: a.overlap,
                averaging,
            };
            let s = measure::spectrum(&sig, &sel, &p, &sa_dsp::no_progress)
                .map_err(|e| op_error("Spectrum", e))?;
            let band = measure::selection_band(&sig, &sel).map_err(anyhow::Error::msg)?;
            let ranking = match a.rank.to_ascii_lowercase().as_str() {
                "prominence" | "prom" => sa_dsp::spectrum::PeakRanking::Prominence,
                "level" => sa_dsp::spectrum::PeakRanking::Level,
                r => bail!("unknown ranking '{r}' (prominence, level)"),
            };
            // No DC / Nyquist-edge junk, no sub-peaks of one line, no negative prominence.
            let peaks = s.clean_peaks(a.peaks, band, ranking);
            let occ = s.occupied_bandwidth(band);
            if csv {
                print_csv(out, &sa_analysis::export::spectrum_peaks_table(&peaks))?;
            } else if json {
                let v = serde_json::json!({
                    "fft_len": s.fft_len,
                    "seg_len": s.seg_len,
                    "segments": s.segments,
                    "df_hz": s.df,
                    "enbw_hz": s.enbw_hz,
                    "averaging": s.averaging.name(),
                    "ranking": ranking.name(),
                    "peaks": peaks.iter().map(|p| serde_json::json!({
                        "freq_hz": p.freq, "level_db": p.level_db, "prominence_db": p.prominence_db
                    })).collect::<Vec<_>>(),
                    "occupied_bandwidth": occ.map(|o| serde_json::json!({
                        "peak_hz": o.peak_hz,
                        "x3_db": {"lo": o.x3_db.0, "hi": o.x3_db.1, "bw": o.x3_db.1 - o.x3_db.0},
                        "x10_db": {"lo": o.x10_db.0, "hi": o.x10_db.1, "bw": o.x10_db.1 - o.x10_db.0},
                        "p99": {"lo": o.p99.0, "hi": o.p99.1, "bw": o.p99.1 - o.p99.0},
                    })),
                });
                writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
            } else {
                writeln!(
                    out,
                    "Spectrum ({}): {} segments of {} samples, FFT {}, {} window, {:.6} Hz/bin, \
                     ENBW {:.6} Hz; {span}",
                    s.averaging.name(),
                    s.segments,
                    s.seg_len,
                    s.fft_len,
                    window.name(),
                    s.df,
                    s.enbw_hz
                )?;
                if let Some(o) = occ {
                    let bw = |e: (f64, f64)| format!("{:.2} Hz ({:.2}–{:.2})", e.1 - e.0, e.0, e.1);
                    writeln!(
                        out,
                        "Occupied bandwidth: −3 dB {}, −10 dB {}, 99 % power {}",
                        bw(o.x3_db),
                        bw(o.x10_db),
                        bw(o.p99)
                    )?;
                }
                writeln!(out, "Peaks:")?;
                if peaks.is_empty() {
                    writeln!(
                        out,
                        "  none{}",
                        if ranking == sa_dsp::spectrum::PeakRanking::Prominence {
                            " (no line ≥ 6 dB above its surroundings; --rank level lists the \
                             strongest maxima)"
                        } else {
                            ""
                        }
                    )?;
                }
                for (i, p) in peaks.iter().enumerate() {
                    writeln!(
                        out,
                        "  {}. {:.4} Hz  {:.2} dB  (prominence {:.1} dB)",
                        i + 1,
                        p.freq,
                        p.level_db,
                        p.prominence_db
                    )?;
                }
            }
            if let Some(csv) = &a.csv {
                let mut w = std::io::BufWriter::new(
                    std::fs::File::create(csv)
                        .with_context(|| format!("writing {}", csv.display()))?,
                );
                writeln!(w, "freq_hz,level_db")?;
                for (k, v) in s.db.iter().enumerate() {
                    writeln!(w, "{},{}", s.freq(k), v)?;
                }
                w.flush()?;
            }
        }
    }
    Ok(())
}

fn run_isd_view(a: &IsdViewArgs, out: &mut impl Write) -> Result<()> {
    use sa_analysis::isd_view::{self, IsdViewParams, ViewMode};
    let sig = load_signal(&a.file, &a.raw, a.channel)?;
    let sr = sig.info.sample_rate;
    let sel = cli_selection(sr, a.time, a.freq);
    let mode = match a.mode.as_str() {
        "am" => ViewMode::Am,
        "xn" => ViewMode::Xn(a.n),
        m => bail!("bad --mode '{m}' (am, xn)"),
    };
    let p = IsdViewParams {
        mode,
        blocks: a.blocks,
        start: (a.start.max(0.0) * sr).round() as usize,
        carrier: a.carrier,
    };
    let v = isd_view::compute(&sig, &sel, &p, &sa_dsp::no_progress)
        .map_err(|e| op_error("PhasePlane graph", e))?;
    let off = v.axis_offset();
    // The window's rules: a click snaps to a line (no BR from DC leakage in AM); without
    // --click the strongest line. A bin that is no line (noise, a flat record) gives none.
    let line = match a.click {
        Some(f) => v.pick_line(f, a.tol).map(|(line, _)| line),
        None => v.strongest(),
    };
    let value = line.map(|f| v.value_at_peak(f));
    let what = if mode == ViewMode::Am {
        "br"
    } else {
        "carrier"
    };
    if a.json {
        let j = serde_json::json!({
            "mode": match mode { ViewMode::Am => "am".to_string(), ViewMode::Xn(n) => format!("x^{n}") },
            "window": [v.window.0, v.window.1],
            "window_s": [v.window.0 as f64 / sr, v.window.1 as f64 / sr],
            "range": [v.range.0, v.range.1],
            "df": v.spec.df,
            "centre": off,
            "line": line,
            what: value,
        });
        writeln!(out, "{}", serde_json::to_string_pretty(&j)?)?;
    } else {
        writeln!(
            out,
            "PhasePlane graph {}: window {}…{} ({:.3}…{:.3} s), bin {:.3} Hz",
            match mode {
                ViewMode::Am => "AM".to_string(),
                ViewMode::Xn(n) => format!("X^{n}, centre {off:.3} Hz"),
            },
            v.window.0,
            v.window.1,
            v.window.0 as f64 / sr,
            v.window.1 as f64 / sr,
            v.spec.df
        )?;
        match (line, value) {
            (Some(f), Some(x)) => writeln!(
                out,
                "  line at {f:.3} Hz → {} {x:.3}",
                if mode == ViewMode::Am {
                    "BR"
                } else {
                    "Carrier"
                }
            )?,
            _ => writeln!(out, "  no line")?,
        }
    }
    Ok(())
}

fn run_harmonics(a: &HarmonicsArgs, out: &mut impl Write) -> Result<()> {
    use sa_analysis::involution::{self, HarmonicsParams};
    let sig = load_signal(&a.file, &a.raw, a.channel)?;
    let sel = cli_selection(sig.info.sample_rate, a.time, a.freq);
    let normalize = sa_dsp::involution::Normalize::parse(&a.normalize)
        .with_context(|| format!("bad --normalize '{}' (magnitude, phase, none)", a.normalize))?;
    if let Some(fc) = a.q_carrier {
        let q = involution::involution_signal(&sig, &sel, a.n, fc, normalize, &sa_dsp::no_progress)
            .map_err(|e| op_error("Harmonics", e))?;
        if let Some(p) = &a.q_out {
            sa_io::write_wav_file(
                p,
                &q.signal.samples,
                q.signal.info.sample_rate,
                WavSampleFormat::Float32,
            )
            .with_context(|| format!("writing {}", p.display()))?;
        }
        let line = match a.q_line {
            Some((lo, hi)) => {
                let qsel = sa_core::Selection::default().with_freq(lo, hi);
                let m = sa_analysis::measure::measure_freq(&q.signal, &qsel, &sa_dsp::no_progress)
                    .map_err(|e| op_error("Measurement of Freq", e))?;
                Some((
                    m.line.freq,
                    q.carrier_of(m.line.freq),
                    m.line.uncertainty_hz / f64::from(q.n),
                ))
            }
            None => None,
        };
        if a.json {
            let v = serde_json::json!({
                "n": q.n, "carrier": q.carrier, "sr": q.signal.info.sample_rate,
                "range": q.range, "band": q.band,
                "line": line.map(|(f, c, u)| serde_json::json!({"freq_q": f, "carrier": c, "uncertainty": u})),
            });
            writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
        } else {
            writeln!(
                out,
                "(q) X^{} relative to {} Hz: {} samples at {:.3} Hz",
                q.n, q.carrier, q.signal.info.len, q.signal.info.sample_rate
            )?;
            if let Some((f, c, u)) = line {
                writeln!(out, "  line {f:.4} Hz of (q) → carrier {c:.6} ± {u:.6} Hz")?;
            }
        }
        return Ok(());
    }
    let print_line =
        |out: &mut dyn Write, n: u32, l: &Option<involution::HarmonicLine>| -> Result<()> {
            match l {
                Some(l) => writeln!(
                    out,
                    "  X^{n}: line {:.4} Hz → Fc {:.6} ± {:.6} Hz, SNR {:.1} dB, share {:.3}{}",
                    l.freq_n,
                    l.carrier,
                    l.uncertainty,
                    l.snr_db,
                    l.share,
                    if l.clear { "" } else { "  (no clear line)" }
                )?,
                None => writeln!(out, "  X^{n}: no line")?,
            }
            Ok(())
        };
    let br =
        a.br.filter(|b| b.is_finite() && *b >= sa_analysis::involution::MIN_BR);
    if a.br.is_some() && br.is_none() {
        bail!(
            "--br must be at least {} Bd",
            sa_analysis::involution::MIN_BR
        );
    }
    if a.auto {
        let r = involution::auto_with(&sig, &sel, br, &sa_dsp::no_progress)
            .map_err(|e| op_error("Harmonics", e))?;
        if a.json {
            let v = serde_json::json!({
                "n_ary": r.n_ary, "order": r.order, "carrier": r.carrier,
                "qam_hint": r.qam_hint,
                "qam_line": r.qam_line,
                "qam_evidence": r.qam_evidence,
                "qam_off_centre": r.qam_off_centre,
                "agreement": r.agreement,
                "msk_like": r.msk_like,
                "orders": r.orders,
                "br": r.result.as_ref().and_then(|x| x.br),
                "result_br": r.br,
                "sidelines_unconfirmed": r.sidelines_unconfirmed,
                "fsk_like": r.fsk_like,
                "plain_comb": r.plain_comb,
                "verdict": r.verdict(),
                "sidelines": r.result.as_ref().and_then(|x| x.sidelines),
                "advice": r.advice(),
                "confidence": r.confidence,
                "rejected": r.rejected,
                "tones": r.tones,
                "tone_only": r.tone_only,
                "reasons": r.reasons(),
            });
            writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
            return Ok(());
        }
        for o in &r.orders {
            let suggested = r.order == Some(o.n);
            let msk = r
                .msk_like
                .filter(|_| r.result.as_ref().is_some_and(|x| x.n == o.n));
            // The suggested order's line and pick are those of the suggestion (a comb member
            // other than the order's own strongest line may have been taken).
            let res = r
                .result
                .as_ref()
                .filter(|x| suggested && x.n == o.n && x.line.is_some());
            let line = res.map_or(&o.line, |x| &x.line);
            let cands = res.map_or(&o.candidates, |x| &x.candidates);
            match (msk, line) {
                // One line of the MSK pair is no carrier: print the pair.
                (Some(p), _) => writeln!(
                    out,
                    "  X^{}: line pair {:.4} / {:.4} Hz without a centre line (MSK/GMSK/OQPSK-like) \
                     → centre Fc {:.6} Hz",
                    o.n, p.lines.0, p.lines.1, p.carrier
                )?,
                // The order's strongest line, but not the suggestion.
                (None, Some(l)) if !suggested => writeln!(
                    out,
                    "  X^{}: line {:.4} Hz (÷{} = {:.6} Hz), SNR {:.1} dB, share {:.3}{}",
                    o.n,
                    l.freq_n,
                    o.n,
                    l.carrier,
                    l.snr_db,
                    l.share,
                    if l.clear {
                        "  (not taken)"
                    } else {
                        "  (no clear line)"
                    }
                )?,
                _ => print_line(out, o.n, line)?,
            }
            print_candidates(
                out,
                o.n,
                cands,
                o.centre.filter(|_| o.centre_clock),
                o.br_used,
                None,
                Some((&r, suggested)),
            )?;
        }
        match r.n_ary {
            Some(n) => writeln!(
                out,
                "Suggested n-Ary {n}{}, carrier {:.6} Hz",
                r.qam_note(),
                r.carrier.unwrap_or(f64::NAN)
            )?,
            None if r.msk_like.is_some() || r.fsk_like.is_some() => {
                writeln!(out, "{}", r.verdict())?
            }
            None => writeln!(
                out,
                "No clear line for N = 2…16 (not PSK/QAM, or select the band)"
            )?,
        }
        if let Some(c) = r.confidence {
            writeln!(out, "Confidence: {}", c.label())?;
        }
        for reason in r.reasons() {
            writeln!(out, "  {reason}")?;
        }
        if let Some(b) = r.br {
            writeln!(out, "{b}")?;
        }
        if let Some(d) = r.sidelines_unconfirmed {
            writeln!(
                out,
                "Sidelines {d:.3} Hz apart: no clock feature of the signal confirms this as Br \
                 (periodic data or a spur)"
            )?;
        }
        if let Some(adv) = r.advice() {
            writeln!(out, "{adv}")?;
        }
        writeln!(out, "Verdict: {}", r.verdict())?;
        return Ok(());
    }
    let p = HarmonicsParams {
        n: a.n.max(1),
        normalize,
        br,
        ..HarmonicsParams::default()
    };
    let r = involution::harmonics(&sig, &sel, &p, &sa_dsp::no_progress)
        .map_err(|e| op_error("Harmonics", e))?;
    if a.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&r)?)?;
        return Ok(());
    }
    writeln!(
        out,
        "Harmonics X^{}: band {:.3}–{:.3} Hz, {} samples, spectrum {:.4} Hz/bin",
        r.n,
        r.band.0,
        r.band.1,
        r.range.1 - r.range.0,
        r.spectrum.df
    )?;
    print_line(out, r.n, &r.line)?;
    // The line is the comb member nearest the band centre, not the strongest peak.
    if let Some(c) = r.candidates.first()
        && r.line.is_some()
        && !c.chosen
    {
        writeln!(
            out,
            "    (the comb line nearest the band centre; the strongest is {:.4} Hz → Fc {:.6} Hz)",
            c.freq_n, c.carrier
        )?;
    }
    if let (Some((lo, hi)), Some(d)) = (r.sidelines, r.br) {
        // Sidelines are a Br only when a clock feature confirms them (a comb of periodic
        // data has symmetric pairs at any multiple of its frame rate).
        if r.br_used.is_some_and(|b| (b - d).abs() <= 2e-3 * b.max(d)) {
            writeln!(out, "  sidelines {lo:.4} / {hi:.4} Hz → Br = {d:.6} Bd")?;
        } else {
            writeln!(
                out,
                "  sidelines {lo:.4} / {hi:.4} Hz, {d:.6} Hz apart (no clock feature confirms \
                 this as Br)"
            )?;
        }
    }
    if let Some(g) = br
        && !r.br_known
    {
        writeln!(
            out,
            "  Br {g:.3} given: not confirmed as the symbol clock (a clock feature at Br/2 too, or \
             none at Br){}",
            r.br_used
                .map(|b| format!(" (band centre from the measured {b:.3})"))
                .unwrap_or_default()
        )?;
    }
    print_candidates(
        out,
        r.n,
        &r.candidates,
        r.centre.filter(|_| r.centre_clock),
        r.br_used,
        br,
        None,
    )?;
    if r.several_lines {
        writeln!(out, "  Several lines: the strongest may not be the carrier")?;
        if !r.centre_clock {
            writeln!(
                out,
                "  Give --br (e.g. from `sa measure adp`) to find the line at the band centre"
            )?;
        }
    }
    if let Some(c) = r.candidates.iter().find(|c| c.at_centre && !c.chosen) {
        writeln!(
            out,
            "  The line at the band centre gives Fc {:.4} Hz (not the chosen line)",
            c.carrier
        )?;
    }
    Ok(())
}

/// The significant lines of one order N (Harmonics candidates).
///
/// `given`: the Br of `--br` (the sidelines are listed at it). `auto`: the `--auto` result and
/// whether this order is the suggested one: "suggested" then tags the suggestion only (an
/// order's own line is no choice), and rejected lines carry their rule.
fn print_candidates(
    out: &mut dyn Write,
    n: u32,
    cands: &[sa_analysis::involution::LineCandidate],
    centre: Option<f64>,
    br: Option<f64>,
    given: Option<f64>,
    auto: Option<(&sa_analysis::involution::AutoHarmonics, bool)>,
) -> Result<()> {
    if cands.is_empty() {
        return Ok(());
    }
    let mut head = format!("  X^{n} lines (strongest first");
    match (given, br) {
        (Some(g), Some(b)) if (g - b).abs() <= 1e-9 * g => {
            head.push_str(&format!("; sidelines N·Fc ± Br, Br {g:.3} given"));
        }
        (Some(g), _) => head.push_str(&format!(
            "; sidelines N·Fc ± Br, Br {g:.3} given (not confirmed as the symbol clock)"
        )),
        (None, Some(b)) => head.push_str(&format!("; sidelines N·Fc ± Br, Br {b:.3}")),
        (None, None) => {}
    }
    if let Some(c) = centre {
        head.push_str(&format!("; band centre {c:.1} Hz"));
    }
    writeln!(out, "{head}):")?;
    for (i, c) in cands.iter().enumerate() {
        let mut tags: Vec<String> = Vec::new();
        if i == 0 {
            tags.push("strongest".into());
        }
        match auto {
            Some((_, true)) if c.chosen => tags.push("suggested".into()),
            Some(_) => {}
            None if c.chosen => tags.push("chosen".into()),
            None => {}
        }
        if c.at_centre {
            tags.push("band centre".into());
        }
        if c.clear {
            tags.push("clear".into());
        }
        if let Some(reason) = auto.and_then(|(a, _)| a.rejection_of(n, c)) {
            tags.push(format!("rejected: {}", short_reason(reason)));
        }
        writeln!(
            out,
            "    {:>11.3} Hz → Fc {:>10.4} Hz  prominence {:5.1} dB, SNR {:5.1} dB{}{}",
            c.freq_n,
            c.carrier,
            c.prominence_db,
            c.snr_db,
            c.side_db
                .map(|(lo, hi)| format!(", sidelines −Br {lo:5.1} / +Br {hi:5.1} dB"))
                .unwrap_or_default(),
            if tags.is_empty() {
                String::new()
            } else {
                format!("  [{}]", tags.join(", "))
            }
        )?;
    }
    Ok(())
}

/// A short name of an H-4 rejection rule for the line tags of `harmonics --auto`.
fn short_reason(r: &sa_analysis::involution::RejectReason) -> &'static str {
    use sa_analysis::involution::RejectReason as R;
    match r {
        R::ClockLine { .. } => "clock line",
        R::Tone { .. } => "tone",
        R::OutsideBand { .. } => "outside the band",
        R::LineComb { .. } => "line comb",
        R::NoSidelines => "no sidelines",
        R::NotConfirmed { .. } => "not confirmed",
        R::DcArtefact => "DC artefact",
        R::WeakLine { .. } => "weak",
        R::NotMskPair { .. }
        | R::NotMskSpectrum { .. }
        | R::NotMskWidth { .. }
        | R::NotMskComb { .. } => "no MSK pair",
        R::FskTones { .. } => "FSK tones",
        R::CochannelCentre { .. } => "co-channel centre",
        R::NearClockLine { .. } => "clock comb",
    }
}

/// `--isd KEY=VALUE` of `sa demod`: the corrector's parameters (carrier, Br, constellation
/// and RRC from the demodulator) and the number of single Auto steps.
fn isd_args(
    kv: &[String],
    dp: &sa_analysis::phaseplane::DemodParams,
    sample_rate: f64,
) -> Result<(sa_analysis::isd::IsdParams, usize, bool)> {
    let mut p = sa_analysis::isd::IsdParams {
        carrier: dp.carrier,
        br: dp.br,
        kind: dp.kind,
        n_ary: dp.n_ary,
        rrc: dp.rrc,
        am: false,
        xn: true,
        blocks: 30,
        ..sa_analysis::isd::IsdParams::default()
    };
    let mut steps = 5usize;
    let mut auto = false;
    for item in kv {
        if item.trim().eq_ignore_ascii_case("auto") {
            auto = true;
            continue;
        }
        let (k, v) = item
            .split_once('=')
            .with_context(|| format!("--isd expects KEY=VALUE or auto, got '{item}'"))?;
        let num = || {
            v.trim()
                .parse::<usize>()
                .with_context(|| format!("bad --isd {k}='{v}'"))
        };
        match k.trim() {
            "mode" => {
                (p.am, p.xn) = match v.trim().to_ascii_lowercase().as_str() {
                    "am" => (true, false),
                    "xn" | "x^n" => (false, true),
                    "both" | "am+xn" => (true, true),
                    m => bail!("bad --isd mode '{m}' (am, xn, both)"),
                }
            }
            "degree" | "n" if v.trim().eq_ignore_ascii_case("auto") => auto = true,
            "degree" | "n" => p.degree = num()? as u32,
            "steps" => steps = num()?,
            "blocks" => p.blocks = num()?,
            "taps" => p.taps = num()?,
            "training" => p.training = num()?,
            "start" => {
                let t: f64 = v
                    .trim()
                    .parse()
                    .with_context(|| format!("bad --isd start='{v}' (seconds)"))?;
                if !(t.is_finite() && t >= 0.0) {
                    bail!("bad --isd start='{v}' (seconds from the start of the file)");
                }
                p.start = Some((t * sample_rate).round() as usize);
            }
            "improved" => p.improved = v.trim() != "0",
            "track" => {
                p.track = v
                    .trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|t| (0.0..=0.5).contains(t))
                    .with_context(|| {
                        format!("bad --isd track='{v}' (0 … 0.5; 0 = the trained taps)")
                    })?;
            }
            other => bail!(
                "unknown --isd key '{other}' (mode, degree, steps, blocks, taps, improved, \
                 training, start, track)"
            ),
        }
    }
    if auto && !p.xn {
        bail!("--isd auto tries the X^N degrees: use mode=xn or mode=both");
    }
    if p.xn
        && !auto
        && let Some(h) = sa_analysis::isd::xn_degree_hint(p.kind, p.n_ary, p.degree)
    {
        eprintln!("warning: {h}");
    }
    Ok((p, steps, auto))
}

fn run_demod(a: &DemodArgs, out: &mut impl Write) -> Result<()> {
    use sa_analysis::phaseplane::{
        self, BitFormat, ConstellationKind, DemodParams, OffsetMode, PllSpeed,
    };
    if matches!(a.kind, DemodKind::Fsk2 | DemodKind::Mfsk) {
        let mut o = a.fsk.clone();
        o.br = a.br;
        o.clock_phase = a.clock_phase;
        o.manual_phase |= a.no_clock;
        return fsk_cmd::run_fsk_demod(
            &a.file,
            &a.raw,
            a.channel,
            matches!(a.kind, DemodKind::Fsk2),
            &o,
            a.time,
            a.freq,
            a.bits.as_ref(),
            &a.bits_format,
            a.differential,
            a.json,
            out,
        );
    }
    let fc = a.fc.context("enter --fc (carrier)")?;
    let br = a.br.context("enter --br (symbol rate)")?;
    let mut sig = load_signal(&a.file, &a.raw, a.channel)?;
    let mut sel = cli_selection_in(&sig, a.time, None)?;
    // --f: Filter the band first (T-3, on the --t fragment only); the demodulator then runs
    // on the filtered fragment.
    if let Some(band) = a.freq {
        let (f, label) = band_fragment(&sig, a.time, band)?;
        eprintln!("{label} (--f): demodulating the filtered signal");
        sig = f;
        sel = sa_core::Selection::default();
    }
    let kind = match a.kind {
        DemodKind::Psk if a.pi4_dqpsk => ConstellationKind::Pi4Dqpsk,
        DemodKind::Psk => ConstellationKind::Psk,
        DemodKind::Qam => match a.qam {
            16 => ConstellationKind::Qam16,
            32 => ConstellationKind::Qam32,
            64 => ConstellationKind::Qam64,
            q => bail!("--qam must be 16, 32 or 64, got {q}"),
        },
        DemodKind::Fsk2 | DemodKind::Mfsk => unreachable!("handled above"),
    };
    let rrc = match a.rrc.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "0" => None,
        v => Some(
            v.parse::<f64>()
                .with_context(|| format!("bad --rrc '{v}'"))?,
        ),
    };
    let pll = PllSpeed::parse(&a.pll)
        .with_context(|| format!("bad --pll '{}' (slow, medium, fast, hard)", a.pll))?;
    let offset = match a.offset.to_ascii_lowercase().as_str() {
        "off" => OffsetMode::Off,
        "on" | "oqpsk" => OffsetMode::On,
        "auto" => OffsetMode::Auto,
        o => bail!("bad --offset '{o}' (off, on, auto)"),
    };
    let fmt = BitFormat::parse(&a.bits_format).with_context(|| {
        format!(
            "bad --bits-format '{}' (bin, bytes, hex, symbols)",
            a.bits_format
        )
    })?;
    let dp = DemodParams {
        carrier: fc,
        br,
        n_ary: a.n_ary,
        kind,
        rrc,
        pll,
        clock_recovery: !a.no_clock,
        timing_offset: a.clock_phase,
        phase_offset_deg: a.phase,
        offset,
        afc: !a.no_afc,
        carrier_range: a.carrier_range,
        trajectory_symbols: 0,
        eq: phaseplane::EqParams {
            enabled: a.eq,
            // Out of range (also negative): the range message of `check`.
            taps: u32::try_from(a.eq_taps).map_err(|_| {
                anyhow::anyhow!(
                    "--eq-taps: Equalizer Taps must be odd, {}…{} (got {})",
                    phaseplane::equalizer::EQ_TAPS_MIN,
                    phaseplane::equalizer::EQ_TAPS_MAX,
                    a.eq_taps
                )
            })?,
            mu: a.eq_mu,
            training: match a.probe.as_deref() {
                None => phaseplane::EqTraining::None,
                Some(p) if p.eq_ignore_ascii_case("s4285") => phaseplane::EqTraining::S4285,
                Some(f) => phaseplane::EqTraining::Probe(load_probe(Path::new(f))?),
            },
        },
        ..DemodParams::default()
    };
    // P-59: learn the probe from a first demodulation, then train on it.
    let mut learned = None;
    let dp = match a.learn_probe {
        Some((t0, t1)) => {
            if !a.isd.is_empty() {
                bail!("--learn-probe does not combine with --isd");
            }
            let r = phaseplane::demodulate(&sig, &sel, &dp, &sa_dsp::no_progress)
                .map_err(|e| op_error("Demodulation", e))?;
            // With --f the signal is the filtered fragment, which starts at --t's A.
            let off = if a.freq.is_some() {
                a.time.map_or(0.0, |t| t.0.min(t.1))
            } else {
                0.0
            };
            let sr = sig.info.sample_rate;
            let span = (
                ((t0.min(t1) - off) * sr).max(0.0).round() as usize,
                ((t0.max(t1) - off) * sr).max(0.0).round() as usize,
            );
            let l = phaseplane::ProbeSymbols::learn(&r, span, sr)
                .map_err(|e| anyhow::anyhow!("--learn-probe: {e}"))?;
            eprintln!(
                "Learned a probe of {} symbols from symbol {} (MER {:.2} dB; found {} more \
                 times in the result, {} symbols that do not repeat dropped){}",
                l.probe.known(),
                l.first,
                l.mer_db,
                l.repeats,
                l.dropped,
                if l.noisy {
                    ": below the equalizer's LMS threshold, some decisions may be wrong"
                } else {
                    ""
                }
            );
            if l.repeats == 0 {
                eprintln!(
                    "warning: --learn-probe: the selection is not repeated in the record: \
                     training only where it occurs"
                );
            }
            if let Some(path) = &a.save_probe {
                if sa_io::same_file(path, &a.file) {
                    bail!("refusing to overwrite the source file {}", a.file.display());
                }
                std::fs::write(path, serde_json::to_string_pretty(&l.probe)?)
                    .with_context(|| format!("writing {}", path.display()))?;
                eprintln!("Wrote the probe to {}", path.display());
            }
            learned = Some(l);
            DemodParams {
                eq: phaseplane::EqParams {
                    training: phaseplane::EqTraining::Probe(l.probe),
                    ..dp.eq
                },
                ..dp
            }
        }
        None => dp,
    };
    for w in dp.warnings(&sig) {
        eprintln!("warning: {w}");
    }
    let r = if a.isd.is_empty() {
        phaseplane::demodulate(&sig, &sel, &dp, &sa_dsp::no_progress)
            .map_err(|e| op_error("Demodulation", e))?
    } else {
        let (ip, steps, auto) = isd_args(&a.isd, &dp, sig.info.sample_rate)?;
        let mut ses = sa_analysis::isd::IsdSession::new(&sig, &sel, &ip, &sa_dsp::no_progress)
            .map_err(|e| op_error("ISD corrector", e))?;
        if auto {
            let r = sa_analysis::isd::auto_degree(
                &ses,
                &sa_analysis::isd::AUTO_DEGREES,
                steps,
                &sa_dsp::no_progress,
            )
            .map_err(|e| op_error("ISD corrector", e))?;
            let tried: Vec<String> = r
                .trials
                .iter()
                .map(|t| format!("X^{} {:.2} dB", t.degree, t.best_mer))
                .collect();
            eprintln!(
                "ISD auto ({steps} steps per degree, MER before {:.2} dB): {} → X^{}",
                ses.mer_before(),
                tried.join(", "),
                r.degree
            );
            ses = r.session;
        } else {
            for _ in 0..steps {
                ses.step();
                if let Some(l) = ses.status_line() {
                    eprintln!("{l}");
                }
            }
        }
        if ses.history().is_empty() {
            phaseplane::demodulate(&sig, &sel, &dp, &sa_dsp::no_progress)
                .map_err(|e| op_error("Demodulation", e))?
        } else {
            eprintln!("Corr-ON: demodulating the corrected signal");
            ses.demodulate_corrected(&dp, &sa_dsp::no_progress, &mut |_| {})
                .map_err(|e| op_error("Demodulation", e))?
        }
    };
    // P-60: a training probe never found (the run was blind).
    let mut warnings = dp.warnings(&sig);
    if let Some(p) = r.eq.as_ref().and_then(|e| e.probe.as_ref())
        && !p.found()
    {
        eprintln!("warning: {}", p.summary());
        warnings.push(p.summary());
    }
    let mut idx = r.indices();
    if a.swap_iq {
        idx = phaseplane::bits::swap_iq(&idx, &r.constellation);
    }
    let bits = phaseplane::bits::symbol_bits(&idx, &r.constellation, a.differential);
    if r.truncated {
        eprintln!(
            "warning: only the first {} of {} symbols are stored; the bit stream covers them \
             only (select a shorter fragment with --t)",
            r.symbols.len(),
            r.stats.symbols
        );
    }
    if let Some(path) = &a.bits {
        if sa_io::same_file(path, &a.file) {
            bail!("refusing to overwrite the source file {}", a.file.display());
        }
        let codes = phaseplane::bits::symbol_codes(&idx, &r.constellation, a.differential);
        let data = phaseplane::bits::format_for(&r.constellation, &bits, &codes, fmt);
        std::fs::write(path, data).with_context(|| format!("writing {}", path.display()))?;
    }
    let st = &r.stats;
    if a.json {
        let v = serde_json::json!({
            "constellation": r.constellation.describe(),
            "stats": st,
            "offset_detection": r.offset_detection,
            "offset": r.params.offset == OffsetMode::On,
            "range": r.range,
            "bits": bits.len(),
            "truncated": r.truncated,
            "warnings": warnings,
            "hint": if a.isd.is_empty() { phaseplane::isd_hint(&r, true) } else { None },
            "equalizer": r.eq.as_ref().map(eq_json),
            "learned_probe": learned.map(|l| serde_json::json!({
                "symbols": l.probe.known(),
                "first_symbol": l.first,
                "mer_db": l.mer_db,
                "noisy": l.noisy,
                "repeats": l.repeats,
                "dropped": l.dropped,
                "probe": l.probe,
            })),
            // SA's tracked Carrier / BR fields: entered → the values left after the run (the
            // BR the clock's running mean, as the app's field: `stats.tracked_br`; the whole
            // run's mean strobe rate is `stats.final_br`).
            "tracked": {
                "entered_carrier_hz": dp.carrier,
                "entered_br": dp.br,
                "carrier_hz": st.final_carrier_hz,
                "br": st.tracked_br,
                "carrier_delta_hz": st.final_carrier_hz - dp.carrier,
                "br_delta_ppm": (st.tracked_br / dp.br - 1.0) * 1e6,
            },
        });
        writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
        return Ok(());
    }
    if st.mer_floor {
        // The M2M4 floor is no measurement: say what it means.
        writeln!(
            out,
            "PhasePlane {}: {} symbols, no constellation found: no carrier lock and no signal \
             power above the noise in the decision-free estimate (decision-directed {:.2} dB is \
             biased without lock)",
            r.constellation.describe(),
            st.symbols,
            st.mer_dd_db
        )?;
        writeln!(
            out,
            "  check --fc, --br and the band (--f), or the signal is not {}",
            r.constellation.describe()
        )?;
    } else {
        writeln!(
            out,
            "PhasePlane {}: {} symbols, MER {:.2} dB (EVM {:.2} %), S/N {:.2} dB",
            r.constellation.describe(),
            st.symbols,
            st.mer_db,
            st.evm_pct,
            st.snr_db
        )?;
    }
    writeln!(
        out,
        "  carrier {} ({:.2}{}), clock {} ({:.1} dB), PLL {}",
        if st.carrier_locked {
            "locked"
        } else {
            "NOT locked"
        },
        st.carrier_lock,
        // QAM: the cluster test of the lock (P-25), with the reason when it failed.
        if r.constellation.kind().is_qam() && st.cluster.is_finite() {
            let min = phaseplane::cluster_lock_threshold(r.constellation.kind());
            if st.cluster < min {
                format!(
                    "; clusters {:.2} < {min:.2}: constellation not resolved",
                    st.cluster
                )
            } else {
                format!("; clusters {:.2}", st.cluster)
            }
        } else {
            String::new()
        },
        if st.clock_locked {
            "locked"
        } else {
            "NOT locked"
        },
        st.clock_lock_db,
        dp.pll.name()
    )?;
    // Br: the whole run's mean strobe rate (the time mapping, the ISD); the "tracked" line
    // below shows the app's BR field (the clock's running mean after its pull-in).
    writeln!(
        out,
        "  final Fc {:.4} Hz{}, Br {:.6} Bd",
        st.final_carrier_hz,
        st.afc_offset_hz
            .map(|f| format!(" (AFC {f:+.3} Hz)"))
            .unwrap_or_default(),
        st.final_br
    )?;
    if let Some(sh) = st.residual_carrier_share {
        writeln!(
            out,
            "  residual carrier removed ({:.1} % of the symbols' power): MER without it",
            100.0 * sh
        )?;
    }
    writeln!(
        out,
        "  tracked: Carrier {:.2} -> {:.2} Hz ({:+.2} Hz), BR {:.2} -> {:.2} Bd ({:+.0} ppm)",
        dp.carrier,
        st.final_carrier_hz,
        st.final_carrier_hz - dp.carrier,
        dp.br,
        st.tracked_br,
        (st.tracked_br / dp.br - 1.0) * 1e6
    )?;
    // The PhasePlane's hint: the clock is known here (--br is entered).
    if let Some(h) = phaseplane::isd_hint(&r, true)
        && a.isd.is_empty()
    {
        writeln!(out, "  {h}; e.g. --isd mode=xn --isd auto")?;
    }
    if let Some(e) = &r.eq {
        write_eq(e, out)?;
    }
    if let Some(d) = r.offset_detection {
        writeln!(
            out,
            "  offset mode: {} (confidence {:.2}; MER {:.1} dB without / {:.1} dB with offset)",
            if d.offset { "OQPSK" } else { "none" },
            d.confidence,
            d.mer_normal_db,
            d.mer_offset_db
        )?;
    }
    if let Some(path) = &a.bits {
        writeln!(
            out,
            "Wrote {} bits ({}) to {}",
            bits.len(),
            fmt.name(),
            path.display()
        )?;
    }
    Ok(())
}

/// A probe file of `--probe` (P-57): `{"symbols": [[re, im], null, …]}`.
fn load_probe(path: &Path) -> Result<sa_analysis::phaseplane::probe::ProbeId> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let p: sa_analysis::phaseplane::ProbeSymbols =
        serde_json::from_str(&text).with_context(|| {
            format!(
                "--probe {}: expected s4285 or a JSON probe {{\"symbols\": [[re, im], null, …]}}",
                path.display()
            )
        })?;
    // A probe on another scale would train the output to that level.
    let (p, scaled) = p.normalized();
    if let Some(db) = scaled {
        eprintln!(
            "warning: --probe {}: the symbols' mean power is {db:+.1} dB: scaled to the \
             unit-power constellation",
            path.display()
        );
    }
    Ok(p.intern())
}

/// The equalizer's figures (`sa demod --eq --json`): mode, MER before / after, the taps.
fn eq_json(e: &sa_analysis::phaseplane::EqReport) -> serde_json::Value {
    let d = e.taps.len() / 2;
    serde_json::json!({
        "taps_count": e.taps.len(),
        "mu": e.params.mu,
        "mode": e.mode.name(),
        "lms_from_symbol": e.lms_from,
        "resets": e.resets,
        "last_reset_symbol": e.last_reset,
        "mer_before_db": e.mer_before_db,
        "mer_after_db": e.mer_after_db,
        "mer_gain_db": e.gain_db(),
        "probe": e.probe.as_ref().map(|p| serde_json::json!({
            "name": p.name,
            "known": p.known,
            "threshold": p.threshold,
            "found": p.found(),
            "hits": p.hits,
            "trained": p.trained,
            "mer_db": p.mer_db,
            "first_hits": p.hit_list.iter().take(8).collect::<Vec<_>>(),
            "last_hit": p.hit_list.last(),
        })),
        "taps": e.taps.iter().enumerate().map(|(i, w)| serde_json::json!({
            "k": i as i64 - d as i64,
            "re": w.re,
            "im": w.im,
            "mag": w.norm(),
            "deg": w.im.atan2(w.re).to_degrees(),
        })).collect::<Vec<_>>(),
    })
}

/// The equalizer's figures and its converged taps (`sa demod --eq`).
fn write_eq(e: &sa_analysis::phaseplane::EqReport, out: &mut impl Write) -> Result<()> {
    writeln!(
        out,
        "  Equalizer {} taps, μ {}: {}{}, MER {:.2} -> {:.2} dB ({:+.2} dB){}",
        e.taps.len(),
        e.params.mu,
        e.mode.name(),
        e.lms_from
            .map(|n| format!(" (LMS from symbol {n})"))
            .unwrap_or_default(),
        e.mer_before_db,
        e.mer_after_db,
        e.gain_db(),
        if e.resets > 0 {
            format!(
                ", diverged and reset {} times (last at symbol {}): lower --eq-mu",
                e.resets,
                e.last_reset.unwrap_or(0)
            )
        } else {
            String::new()
        }
    )?;
    if let Some(p) = &e.probe {
        writeln!(out, "  {}", p.summary())?;
    }
    let d = e.taps.len() / 2;
    writeln!(out, "  taps (k: re im |w| deg):")?;
    for (i, w) in e.taps.iter().enumerate() {
        writeln!(
            out,
            "    {:+3}: {:+.4} {:+.4} {:.4} {:+7.1}",
            i as i64 - d as i64,
            w.re,
            w.im,
            w.norm(),
            w.im.atan2(w.re).to_degrees()
        )?;
    }
    Ok(())
}

fn run_op(a: &OpArgs, out: &mut impl Write) -> Result<()> {
    use sa_analysis::{OpError, Operation};
    let mut kv: Vec<(String, String)> = Vec::new();
    for (k, v) in [
        ("sr", a.sr),
        ("hz", a.hz),
        ("guard", a.guard),
        ("transition", a.transition),
        ("threshold", a.threshold),
    ] {
        if let Some(v) = v {
            kv.push((k.into(), v.to_string()));
        }
    }
    for p in a.params.iter().chain(&a.kv) {
        let (k, v) = p
            .split_once('=')
            .with_context(|| format!("expected KEY=VALUE, got '{p}'"))?;
        kv.push((k.into(), v.into()));
    }
    let op = Operation::parse(&a.name, &kv).map_err(anyhow::Error::msg)?;
    // P-56: X^N on a QAM at a degree with almost no line (the corrector still runs).
    if op.kind == sa_analysis::OpKind::IsdCorrect
        && op.params.xn == Some(true)
        && let Some(h) = sa_analysis::isd::xn_degree_hint(
            op.params.constellation.unwrap_or_default(),
            op.params.n_ary.unwrap_or(4),
            op.params
                .degree
                .unwrap_or(sa_analysis::isd::IsdParams::default().degree),
        )
    {
        eprintln!("warning: {h}");
    }
    if a.peaks.is_some() && !matches!(op.kind, sa_analysis::OpKind::Acf | sa_analysis::OpKind::Ccf)
    {
        bail!("--peaks is for the acf and ccf operations");
    }
    guard_save(&a.output, a.format, &a.file)?;
    // Parameters (Br, Hz scale…) of a file written by Signals Analyzer carry over (G-5).
    let doc = fsk_cmd::load_doc(&a.file, &a.raw.with_segment(&a.seg), a.channel)?;
    let mut sig = doc.signal;
    let mut params = doc.params;
    let sr = sig.info.sample_rate;
    let len = sig.info.len;
    let mut sel = cli_selection(sr, a.time, a.freq);
    let op_err = |e: OpError, kind: sa_analysis::OpKind| match e {
        OpError::Cancelled => anyhow::anyhow!("cancelled"),
        OpError::Invalid(m) => anyhow::anyhow!("{}: {m}", kind.name()),
    };
    // Copy without --t: the whole record (T-18).
    if op.kind == sa_analysis::OpKind::Copy && a.time.is_none() {
        sel = sel.with_time(0, len);
    }
    // --t on an operation that processes the whole record (Filter, Shift, Resample…): cut the
    // V fragment first, as the detectors do; time 0 of the result is A.
    let mut cut: Option<(usize, usize)> = None;
    // An empty or wholly outside --t is an error for every operation (the operations that
    // use the selection would otherwise fall back to the whole record).
    let given_t = match a.time {
        Some(_) => Some(
            sel.time_clamped(len)
                .context("the V interval (--t) is empty or outside the record")?,
        ),
        None => None,
    };
    if let Some(t) = given_t
        && !op.kind.uses_time()
    {
        if t != (0, len) {
            let c = Operation::new(sa_analysis::OpKind::Copy)
                .apply(
                    &sig,
                    &sa_core::Selection::default().with_time(t.0, t.1),
                    &params,
                    &sa_dsp::no_progress,
                )
                .map_err(|e| op_err(e, sa_analysis::OpKind::Copy))?;
            sig = c.signal;
            params = c.params;
            cut = Some(t);
        }
        sel.time = None;
    }
    let mut d = op
        .apply(&sig, &sel, &params, &sa_dsp::no_progress)
        .map_err(|e| op_err(e, op.kind))?;
    // P-14: an RRC wider than the I/Q band folds (accepted, but said).
    if op.kind == sa_analysis::OpKind::Rrc
        && let (Some(br), Some(alpha)) = (
            d.record.params["br"].as_f64(),
            d.record.params["rrc"].as_f64(),
        )
        && let Some(w) = sa_analysis::ops::rrc_fold_warning(sr, br, alpha)
    {
        eprintln!("warning: {w}");
    }
    if let Some((t0, t1)) = cut {
        if let Some(o) = d.record.params.as_object_mut() {
            o.insert("time".into(), serde_json::json!([t0, t1]));
        }
        d.label.push_str(&format!(
            ", {}–{} s",
            fmt_secs(t0 as f64 / sr),
            fmt_secs(t1 as f64 / sr)
        ));
    }
    let mut meta = sa_analysis::ops::doc_meta(&d.record, &d.params);
    // The level band follows the chain (e.g. a Copy of an up-sampled file).
    meta.level_band = sa_analysis::levels::level_band_inherited(&d.record, doc.level_band);
    if a.real {
        save_as_real(a, &mut d, &mut meta, doc.op.as_ref(), out)?;
    }
    let y = &d.signal;
    let meta = meta.to_json();
    save_signal(
        &a.output,
        &y.samples,
        y.info.sample_rate,
        a.format,
        Some(&meta),
    )?;
    writeln!(out, "{}", d.label)?;
    writeln!(
        out,
        "Wrote {} {} samples at {} Hz ({:.6} s) to {}",
        y.info.len,
        match y.info.kind {
            sa_core::SignalKind::Real => "real",
            sa_core::SignalKind::Complex => "I/Q",
        },
        y.info.sample_rate,
        y.info.duration_secs(),
        a.output.display()
    )?;
    let rate = y.info.sample_rate;
    if matches!(a.format, SaveFormat::WavF32 | SaveFormat::WavPcm16) && rate.fract() != 0.0 {
        writeln!(
            out,
            "Note: the WAV header stores {} Hz; the exact sample rate is {rate} Hz \
             (kept in the file's saSR chunk)",
            rate.round()
        )?;
    }
    writeln!(
        out,
        "Op: {}",
        serde_json::json!({"name": d.record.name, "params": d.record.params})
    )?;
    if let Some(n) = a.peaks {
        let r = y.samples.as_real().unwrap_or(&[]);
        if op.kind == sa_analysis::OpKind::Acf {
            print_lag_peaks(out, &sa_dsp::peak::lag_peaks(r, n), 0, rate, "ACF")?;
        } else {
            let at = sel.time_clamped(len).map_or(0, |t| t.0);
            print_lag_peaks(out, &sa_dsp::peak::ccf_peaks(r, at, n), at, rate, "CCF")?;
        }
    }
    Ok(())
}

/// `sa op --real` (E-6): an I/Q result `d` becomes real (shift, rate and scale from the
/// options, the defaults of the app's Save As "Real"), its metadata `meta` records the
/// conversion; warnings (aliasing) and the settings are printed. `file_op`: the operation the
/// input file was saved with (its source carrier gives the default shift). A real result is
/// left as it is.
fn save_as_real(
    a: &OpArgs,
    d: &mut sa_analysis::Derived,
    meta: &mut sa_core::DocMeta,
    file_op: Option<&sa_core::OpRecord>,
    out: &mut impl Write,
) -> Result<()> {
    use sa_analysis::real_save::{self, RealSaveParams, RealScale};
    let Some(x) = d.signal.samples.as_complex() else {
        writeln!(
            out,
            "Note: --real: the result is already real; written as it is"
        )?;
        return Ok(());
    };
    let sr = d.signal.info.sample_rate;
    let centre = real_save::source_centre_of_chain(std::iter::once(&d.record).chain(file_op));
    let band = real_save::occupied_band(x, sr);
    let def = real_save::defaults_for_band(band, sr, centre);
    let p = RealSaveParams {
        shift_hz: a.real_shift.unwrap_or(def.params.shift_hz),
        sample_rate: a.real_sr.unwrap_or(def.params.sample_rate),
        scale: match (a.real_scale, a.real_peak) {
            (RealScaleArg::Peak, p) => RealScale::Peak(p.unwrap_or(real_save::DEFAULT_PEAK_DBFS)),
            (RealScaleArg::Keep, None) => RealScale::Keep,
            (RealScaleArg::Keep, Some(_)) => {
                bail!("--real-peak sets the level of --real-scale peak; it does nothing with keep")
            }
        },
    };
    real_save::check(&p).map_err(anyhow::Error::msg)?;
    for w in real_save::warnings(band, &p) {
        writeln!(out, "Warning: {w}")?;
    }
    let integer = matches!(a.format, SaveFormat::WavPcm16 | SaveFormat::RawI16);
    let o = real_save::convert(x, sr, &p, integer, &sa_dsp::no_progress).map_err(|e| match e {
        sa_analysis::OpError::Cancelled => anyhow::anyhow!("cancelled"),
        sa_analysis::OpError::Invalid(m) => anyhow::anyhow!("{m}"),
    })?;
    writeln!(
        out,
        "Real: shift {} Hz, {} Hz, gain {:.2} dB, peak {:.2} dBFS",
        p.shift_hz, o.sample_rate, o.gain_db, o.peak_dbfs
    )?;
    *meta = real_save::real_meta(meta, &p, &o, sr);
    let mut signal = sa_core::Signal::new(
        o.samples.into(),
        o.sample_rate,
        d.signal.info.source.clone(),
    );
    signal.info.source_path = d.signal.info.source_path.clone();
    d.signal = signal;
    d.record = meta.op.clone();
    Ok(())
}

/// The --t fragment of `sig` (all of it without --t) filtered to `band` (T-3 Filter): the
/// signal and the operation label.
fn band_fragment(
    sig: &sa_core::Signal,
    time: Option<(f64, f64)>,
    band: (f64, f64),
) -> Result<(sa_core::Signal, String)> {
    use sa_analysis::{OpKind, Operation};
    let sr = sig.info.sample_rate;
    let len = sig.info.len;
    let params = sa_core::SignalParams::default();
    let t = match time {
        Some(_) => Some(
            cli_selection(sr, time, None)
                .time_clamped(len)
                .context("the V interval (--t) is empty or outside the record")?,
        ),
        None => None,
    };
    let mut span = String::new();
    let cut = match t {
        Some(t) if t != (0, len) => {
            span = format!(
                ", {}–{} s",
                fmt_secs(t.0 as f64 / sr),
                fmt_secs(t.1 as f64 / sr)
            );
            Some(
                Operation::new(OpKind::Copy)
                    .apply(
                        sig,
                        &sa_core::Selection::default().with_time(t.0, t.1),
                        &params,
                        &sa_dsp::no_progress,
                    )
                    .map_err(|e| op_error("Copy", e))?
                    .signal,
            )
        }
        _ => None,
    };
    let f = Operation::new(OpKind::Filter)
        .apply(
            cut.as_ref().unwrap_or(sig),
            &sa_core::Selection::default().with_freq(band.0, band.1),
            &params,
            &sa_dsp::no_progress,
        )
        .map_err(|e| op_error("Filter", e))?;
    Ok((f.signal, format!("{}{span}", f.label)))
}

/// Seconds with up to 3 decimals, trailing zeros trimmed (`"1.5"`, `"2"`).
fn fmt_secs(t: f64) -> String {
    let s = format!("{t:.3}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    s.to_string()
}

/// The peak list of an ACF / CCF (T-10, T-22) as the app's ACF peak panel: lag (sample and
/// ms), the refined lag (parabola through the 3 samples, U-23), 1/lag and the level. `at` is
/// the sample of lag 0 (CCF: the fragment's start; its own match is not listed).
fn print_lag_peaks(
    out: &mut impl Write,
    peaks: &[sa_dsp::peak::LagPeak],
    at: usize,
    sr: f64,
    what: &str,
) -> Result<()> {
    // ms decimals for a thousandth of a sample (as the app's refined lag), 4…9.
    let dec = ((-(1.0 / sr).log10()).ceil()).clamp(4.0, 9.0) as usize;
    if peaks.is_empty() {
        writeln!(out, "{what} peaks: none")?;
        return Ok(());
    }
    writeln!(out, "{what} peaks (lag, refined lag, 1/lag, level):")?;
    // CCF lags are signed (a match before or after the fragment).
    let signed = what == "CCF";
    for (i, p) in peaks.iter().enumerate() {
        let lag = p.lag as i64 - at as i64;
        let t = (p.lagf - at as f64) / sr;
        let (l, ms, rf) = if signed {
            (
                format!("{lag:+}"),
                format!("{:+.3}", lag as f64 / sr * 1e3),
                format!("{:+.dec$}", t * 1e3),
            )
        } else {
            (
                lag.to_string(),
                format!("{:.3}", lag as f64 / sr * 1e3),
                format!("{:.dec$}", t * 1e3),
            )
        };
        writeln!(
            out,
            "  {}. {l} samples ({ms} ms)  refined {rf} ms  1/lag {:.4} Hz  level {:.4}",
            i + 1,
            1.0 / t.abs(),
            p.value
        )?;
    }
    Ok(())
}

/// Save As (E-1): WAV (float32 / PCM16) or RAW (float32 / int16, little-endian);
/// complex signals as stereo WAV (L = I, R = Q) or interleaved I/Q RAW.
fn save_signal(
    path: &PathBuf,
    s: &Samples,
    sr: f64,
    f: SaveFormat,
    meta: Option<&str>,
) -> Result<()> {
    let ctx = || format!("writing {}", path.display());
    if is_discard(path) {
        return Ok(());
    }
    // Readers open the file as I/Q when its metadata says so.
    let meta = meta.map(|m| sa_core::DocMeta::with_iq(m, matches!(s, Samples::Complex(_))));
    let meta = meta.as_deref();
    match f {
        SaveFormat::WavF32 => {
            sa_io::write_wav_file_meta(path, s, sr, WavSampleFormat::Float32, meta)
                .with_context(ctx)
        }
        SaveFormat::WavPcm16 => {
            sa_io::write_wav_file_meta(path, s, sr, WavSampleFormat::Pcm16, meta).with_context(ctx)
        }
        SaveFormat::RawF32 | SaveFormat::RawI16 => {
            let t = if matches!(f, SaveFormat::RawF32) {
                SampleType::F32
            } else {
                SampleType::I16
            };
            // An hz_scale trace (Hz values) is refused in int16 before the file is created.
            sa_io::check_hz_scale_format(meta, t).with_context(ctx)?;
            let mut w = std::io::BufWriter::new(std::fs::File::create(path).with_context(ctx)?);
            sa_io::write_raw(&mut w, s, t, Endianness::Little).with_context(ctx)?;
            w.flush().with_context(ctx)?;
            // Sidecar with the exact SR and format, used by Open As Data.
            let fmt = RawFormat {
                sample_type: t,
                endianness: Endianness::Little,
                interleaved_iq: matches!(s, Samples::Complex(_)),
                sample_rate: sr,
                ..RawFormat::default()
            };
            sa_io::write_sidecar_meta(path, &fmt, meta).with_context(ctx)?;
            Ok(())
        }
        SaveFormat::Sigmf => {
            // The RF centre of the document (kept / moved by its operations, F-11).
            let frequency = meta
                .and_then(sa_core::DocMeta::parse)
                .and_then(|m| m.params.rf_centre);
            let opts = sa_io::sigmf::WriteOptions {
                frequency,
                sa_meta: meta,
                ..Default::default()
            };
            sa_io::sigmf::write_sigmf(path, s, sr, &opts).with_context(ctx)?;
            Ok(())
        }
    }
}

/// G-2 for Save As: none of the files written for `out` in `f` (both files of a SigMF pair)
/// may be one of the files of the source `src` (both files of a SigMF pair).
pub(crate) fn guard_save(
    out: &std::path::Path,
    f: SaveFormat,
    src: &std::path::Path,
) -> Result<()> {
    let targets = if matches!(f, SaveFormat::Sigmf) {
        let (m, d) = sa_io::sigmf::output_paths(out);
        vec![m, d]
    } else {
        vec![out.to_path_buf()]
    };
    for s in sa_io::sigmf::companion_paths(src) {
        for t in &targets {
            guard_output(t, &s)?;
        }
    }
    Ok(())
}

/// RAW format of `file`: a WAV from its header (an error for codecs that cannot be read as
/// data), else the sidecar or file-name hints; overridden by the explicit flags through SA's
/// Use options model (a stereo WAV stays two channels).
fn raw_format(file: &std::path::Path, r: &RawArgs) -> Result<RawFormat> {
    let (base, wav) =
        sa_io::forced_data_format(file).with_context(|| format!("opening {}", file.display()))?;
    let ov = sa_io::DataOverrides {
        sample_type: r.sample_type,
        iq: r.iq,
        endianness: r.endian.map(|e| match e {
            Endian::Little => Endianness::Little,
            Endian::Big => Endianness::Big,
        }),
        sample_rate: r.raw_sr,
        data_start: r.data_start,
        prescale: r.prescale,
        channels: r.raw_channels,
        channel: r.raw_channel,
    };
    let f = ov
        .apply(&base, wav)
        .with_context(|| format!("opening {}", file.display()))?;
    if r.raw_sr.is_none()
        && !wav
        && sa_io::read_sidecar(file).is_none()
        && sa_io::RawHints::from_path(file).sample_rate.is_none()
    {
        eprintln!(
            "note: {}: no sample rate given (--raw-sr) or found in the file name / sidecar; \
             using {} Hz",
            file.display(),
            f.sample_rate
        );
    }
    Ok(f)
}

/// The F-12 error of a file whose format is unknown (no WAV header and nothing known, or a
/// damaged WAV header): SA's "Please set/use options." with the CLI's option names.
fn not_sound_message(file: &std::path::Path, what: &str) -> String {
    format!(
        "opening {}: {what}: give the format with --type TYPE (u8, i16, f32, cf32, cs16…) and \
         --raw-sr HZ, and if needed --data-start BYTES, --raw-channels N, --endian (Use \
         options); --raw reads it with the defaults (i16, 8000 Hz)",
        file.display()
    )
}

/// Open a WAV file; a file without a RIFF/WAVE header ("not a sound file") or with a
/// damaged one gets an error that says which options give its format (F-12).
fn open_wav(file: &std::path::Path) -> Result<WavFile> {
    WavFile::open(file).map_err(|e| {
        let msg = if sa_io::not_wav_hint(file)
            || (file.is_file() && matches!(e, sa_io::Error::NotWav(_)))
        {
            not_sound_message(file, "not a sound file")
        } else if let Some(v) = sa_io::riff_variant(file) {
            not_sound_message(file, &format!("unsupported WAV variant ({v})"))
        } else if file.is_file() && matches!(e, sa_io::Error::InvalidWav(_)) {
            not_sound_message(file, "damaged WAV header")
        } else {
            format!("opening {}", file.display())
        };
        anyhow::Error::new(e).context(msg)
    })
}

/// A stereo WAV that holds I/Q by its own account: Signals Analyzer metadata says so, or an
/// SDR recorder's `auxi` chunk is there.
fn wav_is_iq(w: &WavFile) -> bool {
    let f = w.format();
    f.channels >= 2 && (meta_says_iq(f) || f.auxi_says_iq())
}

/// Signals Analyzer's own metadata (`saOP` chunk) marks the file as I/Q.
fn meta_says_iq(f: &sa_io::WavFormat) -> bool {
    f.sa_meta
        .as_deref()
        .and_then(sa_core::DocMeta::parse)
        .is_some_and(|m| m.is_iq())
}

/// Load a signal: RAW with --raw/--type, else WAV channel `channel` (or I/Q with --iq, or
/// when the file's metadata says I/Q, unless --no-iq).
fn load_signal(file: &PathBuf, r: &RawArgs, channel: u16) -> Result<sa_core::Signal> {
    let go = &mut |_| std::ops::ControlFlow::Continue(());
    if r.is_sigmf(file) {
        // SigMF: `channel` is the channel of a multi-channel recording (0-based).
        let rec = open_sigmf(file, r)?;
        return read_sigmf(&rec, r, channel, file);
    }
    if r.is_aid(file) {
        let f = open_aid(file, r)?;
        let e = f.extent();
        return Ok(f.read_segment_with_progress(r.segment(&e)?, go)?);
    }
    if r.is_raw(file) {
        let f = RawFile::open(file, raw_format(file, r)?)
            .with_context(|| format!("opening {}", file.display()))?;
        let e = f.extent();
        return Ok(f.read_segment_with_progress(r.segment(&e)?, go)?);
    }
    let w = open_wav(file)?;
    let sel = if r.iq || (!r.no_iq && wav_is_iq(&w)) {
        ChannelSelection::IQ
    } else {
        ChannelSelection::Single(channel)
    };
    let e = w.extent(sel);
    Ok(w.read_segment_with_progress(sel, r.segment(&e)?, go)?)
}

/// Read channel `channel` of a SigMF recording (only the segment of `r`, if any).
fn read_sigmf(
    rec: &sa_io::sigmf::Recording,
    r: &RawArgs,
    channel: u16,
    file: &std::path::Path,
) -> Result<sa_core::Signal> {
    let e = rec.extent();
    rec.read_segment_with_progress(channel, r.segment(&e)?, &mut |_| {
        std::ops::ControlFlow::Continue(())
    })
    .with_context(|| format!("reading {}", file.display()))
}

/// Max-pool groups of `factor` bins in every column (keeps narrow lines visible).
fn pool_bins(data: &[f32], bins: usize, factor: usize) -> (Vec<f32>, usize) {
    let out_bins = bins.div_ceil(factor);
    let cols = data.len() / bins.max(1);
    let mut out = Vec::with_capacity(cols * out_bins);
    for c in 0..cols {
        let col = &data[c * bins..(c + 1) * bins];
        out.extend(
            col.chunks(factor)
                .map(|g| g.iter().copied().fold(f32::NEG_INFINITY, f32::max)),
        );
    }
    (out, out_bins)
}

/// Columns the automatic Shear of `sa sonogram` aims at (at most `--max-width`).
const AUTO_COLUMNS: usize = 1024;

/// The automatic Shear (hop) of `sa sonogram` without `--hop`: about [`AUTO_COLUMNS`] columns
/// (at most `max_width`) over `len` samples, between SizeFFT/8 (no finer: the columns would
/// only repeat each other) and SizeFFT (no gaps; long records are then max-pooled to the
/// width).
fn auto_hop(len: usize, fft: usize, max_width: usize) -> usize {
    let target = AUTO_COLUMNS.min(max_width.max(1));
    len.div_ceil(target).clamp((fft / 8).max(1), fft.max(1))
}

/// `-o /dev/null` (`NUL` on Windows): compute and report, write nothing.
pub(crate) fn is_discard(p: &std::path::Path) -> bool {
    p == std::path::Path::new("/dev/null")
        || (cfg!(windows) && p.to_str().is_some_and(|s| s.eq_ignore_ascii_case("NUL")))
}

/// `--avg`: one of [`sa_dsp::AVG_CHOICES`].
fn parse_avg(s: &str) -> Result<usize, String> {
    let k: usize = s.parse().map_err(|e| format!("{e}"))?;
    if sa_dsp::AVG_CHOICES.contains(&k) {
        Ok(k)
    } else {
        Err(format!("Avg must be 1, 2, 4 or 8, got {k}"))
    }
}

fn sonogram(a: &SonogramArgs, out: &mut impl Write) -> Result<()> {
    let window = sa_dsp::WindowKind::parse(&a.win, a.beta)
        .with_context(|| format!("unknown window '{}'", a.win))?;
    let palette = sa_render::Palette::parse(&a.palette)
        .with_context(|| format!("unknown palette '{}'", a.palette))?;
    let (sa_scale, psd) = match a.scale.to_ascii_lowercase().as_str() {
        "sa" => (true, false),
        "dbfs" => (false, false),
        "psd" => (false, true),
        other => bail!("unknown scale '{other}' (sa, dbfs, psd)"),
    };
    let doc = fsk_cmd::load_doc(&a.file, &a.raw.with_segment(&a.seg), a.channel)?;
    let sig = doc.signal;
    let hop = a
        .hop
        .unwrap_or_else(|| auto_hop(sig.samples.len(), a.fft, a.max_width));
    let params = sa_dsp::StftParams {
        avg: a.avg,
        fft_size: a.fft,
        hop,
        window,
    };
    let stft = sa_dsp::Stft::new(params, sig.samples.kind())?;
    let cols = stft.n_columns(sig.samples.len());
    if cols == 0 {
        bail!("the signal is empty");
    }
    let (sr, n) = (sig.info.sample_rate, a.fft as f64);
    let complex = sig.samples.kind() == sa_core::SignalKind::Complex;
    // Frequency of (fractional) bin `b` of the full STFT column.
    let bin_freq = move |b: f64| {
        if complex {
            (b - n / 2.0) * sr / n
        } else {
            b * sr / n
        }
    };
    // --f: only the rows of the band (a vertical zoom).
    let all_bins = stft.n_bins();
    let (k0, k1) = match a.freq {
        Some((lo, hi)) => {
            let (lo, hi) = (lo.min(hi), lo.max(hi));
            let k0 = (0..all_bins).find(|&k| bin_freq(k as f64) >= lo);
            let k1 = (0..all_bins).rev().find(|&k| bin_freq(k as f64) <= hi);
            match (k0, k1) {
                (Some(k0), Some(k1)) if k1 >= k0 => (k0, k1 + 1),
                _ => bail!(
                    "--f {lo}:{hi}: no FFT bin in the band (the sonogram spans {:.3}…{:.3} Hz, \
                     {:.4} Hz/bin)",
                    bin_freq(0.0),
                    bin_freq((all_bins - 1) as f64),
                    sr / n
                ),
            }
        }
        None => (0, all_bins),
    };
    let pool = cols.div_ceil(a.max_width.max(1)).max(1);
    let factor = (k1 - k0).div_ceil(a.max_height.max(1)).max(1);
    let spec = stft.compute_all(&sig.samples, pool);
    // The column peaks (ALC) of the shown rows, then the rows (moved, not copied, when
    // neither cropped nor pooled).
    let kind = sig.samples.kind();
    let (full, full_bins, col_peaks) = if (k0, k1) == (0, all_bins) {
        (spec.data, spec.bins, spec.peaks)
    } else {
        let cropped: Vec<f32> = spec
            .data
            .chunks(spec.bins.max(1))
            .flat_map(|col| col[k0..k1].iter().copied())
            .collect();
        let peaks = cropped
            .chunks(k1 - k0)
            .map(|c| c.iter().copied().fold(sa_dsp::FLOOR_DB, f32::max))
            .collect();
        (cropped, k1 - k0, peaks)
    };
    // PSD (S-10): the dB/Hz value is the dBFS level plus a constant, applied through Top
    // below (as the app's picture; the DC / Nyquist rows of a real signal keep the dBFS
    // mirror correction, 3 dB under their one-sided density, only the readout corrects it).
    let psd_off = sa_dsp::level::psd_offset_db(&params, kind, sr) as f32;
    let (data, bins) = if factor > 1 {
        pool_bins(&full, full_bins, factor)
    } else {
        (full, full_bins)
    };
    let k = sa_dsp::level::sa_level_k(&params, kind) as f32;
    if let Some(t) = a.top
        && sa_scale
        && !a.alc
        && t < 0.0
    {
        eprintln!(
            "warning: --top {t} is below 0 dB, but on SA's scale (--scale sa) 0 dB is silence; \
             a dBFS value needs --scale dbfs"
        );
    }
    // Levels come from the plain picture (HRes distorts them), as in the app.
    let (top_db, range_db, auto) = match a.top {
        Some(t) => (t, a.image.unwrap_or(50.0), false),
        None if a.alc => (0.0, a.image.unwrap_or(50.0), false),
        None => {
            // A Filter / up-sampling result (or a child of one): the band saved with the
            // file (as the app, `levels::level_band_of_meta`).
            let band = doc.level_band;
            let freq_of =
                |k: usize| bin_freq((k0 + k * factor) as f64 + (factor as f64 - 1.0) / 2.0);
            if sa_scale {
                let keep: Vec<bool> = (0..bins)
                    .map(|i| band.is_none_or(|(lo, hi)| (lo..=hi).contains(&freq_of(i))))
                    .collect();
                let all = !keep.iter().any(|&x| x);
                let vals: Vec<f32> = data
                    .chunks(bins.max(1))
                    .flat_map(|col| {
                        col.iter()
                            .zip(&keep)
                            .filter(|(_, k)| all || **k)
                            .map(|(v, _)| *v)
                    })
                    .collect();
                let stride = vals.len().div_ceil(sa_analysis::levels::MAX_SAMPLES).max(1);
                let vals: Vec<f32> = vals
                    .into_iter()
                    .step_by(stride)
                    .filter(|v| v.is_finite())
                    .collect();
                match sa_analysis::levels::stats_sa(sa_analysis::levels::sa_values(vals, k)) {
                    Some(st) => {
                        let (top, range) = sa_analysis::levels::auto_levels(&st);
                        match a.image {
                            // A given range keeps the floor rule of the Image box.
                            Some(r) => (sa_analysis::levels::auto_top_sa(&st, r), r, true),
                            None => (top, range, true),
                        }
                    }
                    None => (80.0, a.image.unwrap_or(80.0), true),
                }
            } else if psd {
                // The plain rule on dB/Hz (no quiet-recording branch), as the app.
                let keep: Vec<bool> = (0..bins)
                    .map(|i| band.is_none_or(|(lo, hi)| (lo..=hi).contains(&freq_of(i))))
                    .collect();
                let all = !keep.iter().any(|&x| x);
                let vals: Vec<f32> = data
                    .chunks(bins.max(1))
                    .flat_map(|col| {
                        col.iter()
                            .zip(&keep)
                            .filter(|(_, k)| all || **k)
                            .map(|(v, _)| *v)
                    })
                    .collect();
                let stride = vals.len().div_ceil(sa_analysis::levels::MAX_SAMPLES).max(1);
                let vals: Vec<f32> = vals
                    .into_iter()
                    .step_by(stride)
                    .filter(|v| v.is_finite())
                    .collect();
                let psd_vals = sa_analysis::levels::psd_values(vals, psd_off);
                match sa_analysis::levels::stats_plain(psd_vals) {
                    Some(st) => match a.image {
                        Some(r) => (sa_analysis::levels::auto_top_db(&st, r), r, true),
                        None => {
                            let (top, range) = sa_analysis::levels::auto_levels_plain(&st);
                            (top, range, true)
                        }
                    },
                    None => (0.0, a.image.unwrap_or(50.0), true),
                }
            } else {
                let image = a.image.unwrap_or(50.0);
                (
                    sa_analysis::levels::auto_top_db_band(&data, bins, freq_of, band, image)
                        .unwrap_or(0.0),
                    image,
                    true,
                )
            }
        }
    };
    // HRes (SA's method) on the displayed columns: one image pixel per pooled bin.
    let (data, peaks) = if a.hres {
        let len = sa_dsp::hres::hres_kernel_bins(
            sa_dsp::hres::hres_kernel_px(bins as f64, bins as f64),
            1.0,
        );
        let mut d = data;
        let mut p = col_peaks;
        let mut scratch = Vec::new();
        for (col, pk) in d.chunks_mut(bins.max(1)).zip(p.iter_mut()) {
            for v in col.iter_mut() {
                *v = sa_dsp::level::sa_level(*v, k);
            }
            let n = col.len();
            sa_dsp::hres::hres_view_column(col, len, 0..n, &mut scratch);
            *pk = sa_dsp::FLOOR_DB;
            for v in col.iter_mut() {
                *v = sa_dsp::level::dbfs_from_sa_level(*v, k);
                *pk = pk.max(*v);
            }
        }
        (d, p)
    } else {
        (data, col_peaks)
    };
    // PSD: `top_db` is in dB/Hz; the picture's values are dBFS (level = dBFS + offset).
    let map = sa_render::LevelMap {
        top_db: if psd && !a.alc {
            top_db - psd_off
        } else {
            top_db
        },
        range_db,
        alc: a.alc,
    };
    let img = sa_render::render_columns_scaled(
        &data,
        &peaks,
        bins,
        &map,
        palette,
        if sa_scale { k } else { 0.0 },
    );
    if !is_discard(&a.output) {
        img.save_png(&a.output)
            .with_context(|| format!("writing {}", a.output.display()))?;
    }
    writeln!(
        out,
        "Wrote {}x{} sonogram ({} FFT columns, hop {hop}{}{}, {} per pixel; {} bins{}, {} per \
         pixel; {} Hz/bin) to {}",
        img.width,
        img.height,
        cols,
        if a.hop.is_none() { " auto" } else { "" },
        if a.avg > 1 {
            format!(
                ", Avg {} = {} samples = {:.1} ms",
                a.avg,
                params.column_span(),
                params.column_span() as f64 / sr * 1000.0
            )
        } else {
            String::new()
        },
        pool,
        k1 - k0,
        if (k0, k1) == (0, all_bins) {
            String::new()
        } else {
            format!(
                " of {all_bins}, {:.3}…{:.3} Hz",
                bin_freq(k0 as f64),
                bin_freq((k1 - 1) as f64)
            )
        },
        factor,
        sig.info.sample_rate / a.fft as f64,
        a.output.display()
    )?;
    if !a.alc {
        writeln!(
            out,
            "  Top {top_db:.1} {}{}, Image {range_db:.1} dB",
            if sa_scale {
                "dB (SA)"
            } else if psd {
                "dB/Hz"
            } else {
                "dBFS"
            },
            if auto { " (auto)" } else { "" },
        )?;
    }
    Ok(())
}

/// `sa preview`: the explorer's preview (probe → bounded strided read → envelope + quick
/// sonogram) without the UI.
fn preview(a: &PreviewArgs, out: &mut impl Write) -> Result<()> {
    // A SigMF archive: the recording of --recording.
    if a.raw.is_aid(&a.file) {
        return preview_aid(a, out);
    }
    let probe = if a.raw.is_sigmf(&a.file) {
        sa_io::FileProbe::probe_sigmf(&a.file, a.raw.recording_index()?)
    } else {
        sa_io::FileProbe::probe(&a.file)
    }
    .with_context(|| format!("opening {}", a.file.display()))?;
    writeln!(out, "File: {}", a.file.display())?;
    writeln!(out, "Detected: {}", probe.format_line())?;
    if let Some(n) = &probe.note {
        writeln!(out, "Note: {n}")?;
    }
    for l in probe.express_lines() {
        writeln!(out, "  {l}")?;
    }
    let use_options = a.raw.any_data_option();
    let fmt = if use_options {
        let f = raw_format(&a.file, &a.raw)?;
        writeln!(
            out,
            "Use options: {}, {} Hz",
            f.short_description(),
            f.sample_rate
        )?;
        f
    } else {
        probe
            .default_format()
            .context("this codec cannot be read as data (no preview)")?
    };
    let plan = sa_io::ReadPlan {
        columns: a.columns.max(1),
        min_frames: a.fft.max(8),
        budget_bytes: a.budget_mb.max(1) << 20,
    };
    let t0 = std::time::Instant::now();
    // Use options read the given file; a SigMF pair's own format its .sigmf-data.
    let data_path = if use_options {
        a.file.as_path()
    } else {
        probe.data_path()
    };
    let read = sa_io::read_strided(data_path, &fmt, &plan, &|| false)
        .with_context(|| format!("reading {}", a.file.display()))?;
    let pv = sa_analysis::preview::compute(
        &read.chunks,
        read.total_frames,
        read.whole,
        fmt.sample_rate,
        &sa_analysis::preview::PreviewParams {
            fft_size: a.fft.max(8),
            ..Default::default()
        },
        &|| false,
    )
    .map_err(|_| anyhow::anyhow!("cancelled"))?;
    writeln!(
        out,
        "Read: {} bytes in {} columns ({}), {} ms",
        read.bytes_read,
        pv.cols,
        if read.whole {
            "whole file"
        } else {
            "decimated"
        },
        t0.elapsed().as_millis()
    )?;
    writeln!(
        out,
        "Frames: {} ({:.3} s, {})",
        pv.total_frames,
        pv.duration_secs(),
        if pv.kind == sa_core::SignalKind::Complex {
            "complex I/Q"
        } else {
            "real"
        }
    )?;
    writeln!(out, "Envelope peak: {:.6} ({})", pv.peak, dbfs(pv.peak))?;
    if let Some((f, db)) = pv.strongest() {
        writeln!(out, "Strongest line: {f:.1} Hz, {db:.1} dB (SA dB)")?;
    }
    writeln!(
        out,
        "Level (SA dB): floor {:.1} dB, top {:.1} dB",
        pv.floor_db, pv.top_db
    )?;
    if let Some(o) = &a.output
        && pv.cols > 0
    {
        let img = sa_render::render_columns_scaled(
            &pv.sono,
            &pv.peaks,
            pv.bins,
            &sa_render::LevelMap {
                top_db: pv.top_db,
                range_db: pv.range_db,
                alc: false,
            },
            sa_render::Palette::Sa,
            pv.level_k,
        );
        img.save_png(o)
            .with_context(|| format!("writing {}", o.display()))?;
        writeln!(
            out,
            "Wrote {}x{} preview to {}",
            img.width,
            img.height,
            o.display()
        )?;
    }
    Ok(())
}

/// `sa preview` of an Aaronia `.aid`: the same bounded strided read and quick sonogram, from
/// the block layout.
fn preview_aid(a: &PreviewArgs, out: &mut impl Write) -> Result<()> {
    let probe = sa_io::FileProbe::probe(&a.file)
        .with_context(|| format!("opening {}", a.file.display()))?;
    writeln!(out, "File: {}", a.file.display())?;
    writeln!(out, "Detected: {}", probe.format_line())?;
    if let Some(n) = &probe.note {
        writeln!(out, "Note: {n}")?;
    }
    for l in probe.express_lines() {
        writeln!(out, "  {l}")?;
    }
    let f = open_aid(&a.file, &a.raw)?;
    let rate = f.sample_rate();
    // The probe above is the cheap one the Open file dialog uses; the full scan follows.
    writeln!(
        out,
        "Scanned: {} Hz, {}",
        rate,
        f.info()
            .rows()
            .iter()
            .find(|(k, _)| k == "Gaps")
            .map_or("", |(_, v)| v.as_str())
    )?;
    if a.raw.raw_sr.is_some() {
        writeln!(out, "Sample rate: {rate} Hz (--raw-sr)")?;
    }
    let plan = sa_io::ReadPlan {
        columns: a.columns.max(1),
        min_frames: a.fft.max(8),
        budget_bytes: a.budget_mb.max(1) << 20,
    };
    let t0 = std::time::Instant::now();
    let read = sa_io::aid::read_strided(&f, &plan, &|| false)
        .with_context(|| format!("reading {}", a.file.display()))?;
    let pv = sa_analysis::preview::compute(
        &read.chunks,
        read.total_frames,
        read.whole,
        rate,
        &sa_analysis::preview::PreviewParams {
            fft_size: a.fft.max(8),
            ..Default::default()
        },
        &|| false,
    )
    .map_err(|_| anyhow::anyhow!("cancelled"))?;
    writeln!(
        out,
        "Read: {} bytes in {} columns ({}), {} ms",
        read.bytes_read,
        pv.cols,
        if read.whole {
            "whole file"
        } else {
            "decimated"
        },
        t0.elapsed().as_millis()
    )?;
    writeln!(
        out,
        "Frames: {} ({:.3} s, complex I/Q)",
        pv.total_frames,
        pv.duration_secs()
    )?;
    writeln!(out, "Envelope peak: {:.6} ({})", pv.peak, dbfs(pv.peak))?;
    if let Some((f, db)) = pv.strongest() {
        writeln!(out, "Strongest line: {f:.1} Hz, {db:.1} dB (SA dB)")?;
    }
    writeln!(
        out,
        "Level (SA dB): floor {:.1} dB, top {:.1} dB",
        pv.floor_db, pv.top_db
    )?;
    if let Some(o) = &a.output
        && pv.cols > 0
    {
        let img = sa_render::render_columns_scaled(
            &pv.sono,
            &pv.peaks,
            pv.bins,
            &sa_render::LevelMap {
                top_db: pv.top_db,
                range_db: pv.range_db,
                alc: false,
            },
            sa_render::Palette::Sa,
            pv.level_k,
        );
        img.save_png(o)
            .with_context(|| format!("writing {}", o.display()))?;
        writeln!(
            out,
            "Wrote {}x{} preview to {}",
            img.width,
            img.height,
            o.display()
        )?;
    }
    Ok(())
}

fn dbfs(v: f32) -> String {
    if v > 0.0 {
        format!("{:.2} dBFS", 20.0 * f64::from(v).log10())
    } else {
        "-inf dBFS".into()
    }
}

fn print_stats(out: &mut impl Write, label: &str, s: &Samples) -> Result<()> {
    let st: Vec<(f32, f32)> = s
        .component_stats()
        .iter()
        .map(|c| (c.peak, c.rms))
        .collect();
    print_component_stats(out, label, &st)
}

/// Peak / RMS lines: one component (real) or two (I, Q).
fn print_component_stats(out: &mut impl Write, label: &str, st: &[(f32, f32)]) -> Result<()> {
    let labels: &[&str] = if st.len() == 2 { &[" I", " Q"] } else { &[""] };
    for (&(peak, rms), l) in st.iter().zip(labels) {
        writeln!(
            out,
            "  {label}{l}: peak {peak:.6} ({}), RMS {rms:.6} ({})",
            dbfs(peak),
            dbfs(rms)
        )?;
    }
    Ok(())
}

/// Peak and RMS of each component of channel `channel` of a SigMF recording, read in blocks
/// (a multi-GB recording is never decoded as a whole).
fn sigmf_channel_stats(rec: &sa_io::sigmf::Recording, channel: u16) -> Result<Vec<(f32, f32)>> {
    const BLOCK: u64 = 1 << 20;
    let comps = if rec.meta.datatype.complex { 2 } else { 1 };
    let (mut peak, mut sum) = (vec![0f32; comps], vec![0f64; comps]);
    // The capture segments (headers between them are not samples), or the whole data.
    let base = rec.format(channel);
    let formats: Vec<RawFormat> = if rec.segments.is_empty() {
        vec![base]
    } else {
        rec.segments
            .iter()
            .map(|&(s, l)| RawFormat {
                data_start: s,
                data_len: Some(l),
                ..base
            })
            .collect()
    };
    let mut total = 0u64;
    for fmt in formats {
        let f = RawFile::open(&rec.data_path, fmt)
            .with_context(|| format!("opening {}", rec.data_path.display()))?;
        let frames = f.frames();
        total += frames;
        let mut start = 0;
        while start < frames {
            match f.read_range(start, BLOCK)? {
                Samples::Real(v) => {
                    for &x in v.iter() {
                        peak[0] = peak[0].max(x.abs());
                        sum[0] += f64::from(x) * f64::from(x);
                    }
                }
                Samples::Complex(v) => {
                    for z in v.iter() {
                        peak[0] = peak[0].max(z.re.abs());
                        peak[1] = peak[1].max(z.im.abs());
                        sum[0] += f64::from(z.re) * f64::from(z.re);
                        sum[1] += f64::from(z.im) * f64::from(z.im);
                    }
                }
            }
            start += BLOCK;
        }
    }
    let n = total.max(1) as f64;
    Ok(peak
        .into_iter()
        .zip(sum)
        .map(|(p, s)| (p, (s / n).sqrt() as f32))
        .collect())
}

fn info(a: &InfoArgs, out: &mut impl Write) -> Result<()> {
    writeln!(out, "File: {}", a.file.display())?;
    if a.seg.is_set() {
        return info_segment(a, out);
    }
    if a.raw.is_sigmf(&a.file) {
        let rec = open_sigmf(&a.file, &a.raw)?;
        let m = &rec.meta;
        writeln!(out, "Format: SigMF {}", m.datatype)?;
        writeln!(
            out,
            "Kind: {}",
            if m.datatype.complex {
                "complex (I/Q)"
            } else {
                "real"
            }
        )?;
        writeln!(out, "Data file: {}", rec.data_path.display())?;
        writeln!(out, "Data size: {} bytes", rec.data_len)?;
        writeln!(out, "Duration: {:.6} s", rec.duration_secs())?;
        for (k, v) in rec.info_lines(usize::MAX) {
            if k.is_empty() {
                writeln!(out, "  {v}")?;
            } else {
                writeln!(out, "{k}: {v}")?;
            }
        }
        sigmf_annotation_checks(out, &rec)?;
        let ext = rec.extension_lines();
        if !ext.is_empty() {
            writeln!(out, "Metadata:")?;
            for (k, v) in ext {
                writeln!(out, "  {k} = {v}")?;
            }
        }
        writeln!(out, "Statistics:")?;
        for c in 0..m.num_channels {
            let st = sigmf_channel_stats(&rec, c)?;
            print_component_stats(out, &format!("channel {}", c + 1), &st)?;
        }
        return Ok(());
    }
    if a.raw.is_aid(&a.file) {
        let f = open_aid(&a.file, &a.raw)?;
        let i = f.info();
        writeln!(out, "Format: Aaronia .aid, 24 bit I/Q")?;
        writeln!(out, "Kind: complex (I/Q)")?;
        writeln!(out, "File size: {} bytes", i.file_len)?;
        for p in i.files.iter().filter(|_| i.files.len() > 1) {
            writeln!(out, "  part file: {}", p.display())?;
        }
        writeln!(out, "Sample rate: {} Hz", i.sample_rate)?;
        writeln!(out, "Samples: {}", i.frames)?;
        writeln!(out, "Duration: {:.6} s", i.duration_secs())?;
        write_aid_rows(out, &f)?;
        writeln!(out, "Statistics:")?;
        print_component_stats(out, "data", &aid_stats(&f)?)?;
        return Ok(());
    }
    if a.raw.is_raw(&a.file) {
        let fmt = raw_format(&a.file, &a.raw)?;
        if let Some(c) = sa_io::RawHints::from_path(&a.file).center_hz {
            writeln!(out, "Centre frequency (file name): {c} Hz")?;
        }
        let f =
            RawFile::open(&a.file, fmt).with_context(|| format!("opening {}", a.file.display()))?;
        let frames = f.frames();
        writeln!(out, "Format: {}", fmt.short_description())?;
        writeln!(
            out,
            "Kind: {}",
            if fmt.interleaved_iq {
                "complex (I/Q)"
            } else {
                "real"
            }
        )?;
        writeln!(out, "File size: {} bytes", f.file_len())?;
        writeln!(out, "Sample rate: {} Hz", fmt.sample_rate)?;
        writeln!(out, "Samples: {frames}")?;
        writeln!(out, "Duration: {:.6} s", frames as f64 / fmt.sample_rate)?;
        writeln!(out, "Statistics:")?;
        print_stats(out, "data", &f.read()?)?;
        return Ok(());
    }

    let w = open_wav(&a.file)?;
    let f = w.format();
    writeln!(out, "Format: {}", f.short_description())?;
    writeln!(
        out,
        "Codec: {} (format tag 0x{:04X})",
        f.codec, f.raw_format_tag
    )?;
    if f.extensible {
        writeln!(
            out,
            "Extensible: sub-format 0x{:04X}, valid bits {}, channel mask 0x{:X}",
            f.format_tag,
            f.valid_bits.unwrap_or(f.bits_per_sample),
            f.channel_mask.unwrap_or(0)
        )?;
    }
    writeln!(out, "Channels: {}", f.channels)?;
    // A WAV is loaded as real (one channel) unless the user picks "Load all samples as I/Q"
    // or its metadata says I/Q.
    let iq = wav_is_iq(&w);
    if iq && !a.raw.no_iq {
        writeln!(
            out,
            "Kind: complex (I/Q, L = I, R = Q; from the file's {})",
            if f.auxi_says_iq() && !meta_says_iq(f) {
                "auxi chunk"
            } else {
                "metadata"
            }
        )?;
    } else {
        writeln!(
            out,
            "Kind: real{}",
            if f.channels >= 2 {
                " (stereo: can be loaded as complex I/Q)"
            } else {
                ""
            }
        )?;
    }
    writeln!(out, "Bits per sample: {}", f.bits_per_sample)?;
    writeln!(out, "Sample rate: {} Hz", f.sample_rate)?;
    writeln!(out, "Frames: {}", f.frames)?;
    writeln!(out, "Duration: {:.6} s", f.duration_secs())?;
    writeln!(out, "Chunks: {}", f.chunks_summary())?;
    if let Some(d) = &f.ds64 {
        writeln!(
            out,
            "Container: RF64 (ds64 data size {} bytes{})",
            d.data_size,
            if f.sample_count_mismatch() {
                format!(
                    "; sampleCount {} ignored, {} frames from the data size",
                    d.sample_count, f.frames
                )
            } else {
                String::new()
            }
        )?;
    } else if f.rf64 {
        writeln!(out, "Container: RF64 (no usable ds64 chunk)")?;
    }
    if let Some(a) = &f.auxi {
        if let Some(c) = a.center_hz {
            writeln!(out, "Centre frequency (auxi): {}", sa_io::sigmf::hz_text(c))?;
        }
        if let Some(t) = &a.start_utc {
            writeln!(out, "Date/time (auxi): {t}")?;
        }
        if let Some(m) = &a.radio_model {
            writeln!(out, "Radio (auxi): {m}")?;
        }
        if let Some(r) = a.recorder() {
            writeln!(out, "Recorder (auxi): {r}")?;
        }
        if let Some(sr) = a.sample_rate
            && (sr - f64::from(f.sample_rate)).abs() > 0.5
        {
            writeln!(
                out,
                "Warning: auxi sample rate {sr} Hz differs from the fmt chunk; using {} Hz",
                f.sample_rate
            )?;
        }
    }
    if f.truncated {
        writeln!(out, "Warning: data chunk is truncated")?;
    }
    if f.sample_type.is_none() {
        writeln!(
            out,
            "Statistics: not available (codec cannot be decoded yet)"
        )?;
        return Ok(());
    }
    writeln!(out, "Statistics:")?;
    for c in 0..f.channels {
        let s = w.read(ChannelSelection::Single(c))?;
        let label = ChannelSelection::Single(c).describe();
        print_stats(out, &label, &s)?;
    }
    Ok(())
}

/// Most annotations of a SigMF file whose in-band power `sa info` measures.
const MAX_ANNOTATION_CHECKS: usize = 50;

/// `sa info` of a SigMF file: for each annotation (F-11) the band as drawn on the plots
/// (relative to the centre, width) and a plain sanity check: the mean power inside the band
/// against the mean power of the neighbouring bands of the same width, from an averaged
/// spectrum of the annotated time span of channel 1 (at most its first 2^20 samples). Only for
/// annotations with both frequency edges; at most [`MAX_ANNOTATION_CHECKS`].
fn sigmf_annotation_checks(out: &mut impl Write, rec: &sa_io::sigmf::Recording) -> Result<()> {
    let set = rec.annotation_set(None);
    if set.is_empty() && set.dropped == 0 {
        return Ok(());
    }
    let sr = rec.meta.sample_rate;
    writeln!(out, "Annotation bands (relative to the centre):")?;
    for a in set.items().iter().take(MAX_ANNOTATION_CHECKS) {
        let mut line = format!("  Annotation {}:", a.number);
        let (Some(lo), Some(hi)) = (a.f_lo, a.f_hi) else {
            line.push_str(" no frequency band (not checked)");
            writeln!(out, "{line}")?;
            continue;
        };
        line.push_str(&format!(
            " {lo} … {hi} Hz, width {} Hz, {:.6} … {:.6} s",
            hi - lo,
            a.t0,
            a.t1
        ));
        let start = (a.t0 * sr).round().max(0.0) as u64;
        let len = ((a.t1 - a.t0) * sr).round().max(0.0) as u64;
        let len = len.min(sa_analysis::annotations::CONTRAST_MAX_SAMPLES as u64);
        if len < 64 {
            line.push_str("; in-band power not measured (the span has fewer than 64 samples)");
            writeln!(out, "{line}")?;
            continue;
        }
        let read =
            rec.read_segment_with_progress(0, Some(sa_io::Segment::new(start, len)), &mut |_| {
                std::ops::ControlFlow::Continue(())
            });
        match read {
            Err(e) => line.push_str(&format!("; in-band power not measured (reading the samples failed: {e})")),
            Ok(s) => match sa_analysis::annotations::band_contrast(&s.samples, sr, (0, s.info.len), (lo, hi)) {
                Some(c) => line.push_str(&format!(
                    "; in-band {:+.1} dB vs outside ({:.1} dB in the band, {:.1} dB around it)",
                    c.contrast_db(),
                    c.inside_db,
                    c.outside_db
                )),
                None => line.push_str(
                    "; in-band power not measured (the band is outside the spectrum or covers all of it)",
                ),
            },
        }
        writeln!(out, "{line}")?;
    }
    if set.len() > MAX_ANNOTATION_CHECKS {
        writeln!(out, "  … {} more", set.len() - MAX_ANNOTATION_CHECKS)?;
    }
    if set.dropped > 0 {
        writeln!(
            out,
            "  {} annotation(s) start after the last sample or end before the first: not listed",
            set.dropped
        )?;
    }
    for n in &set.notes {
        writeln!(out, "  Note: {n}")?;
    }
    Ok(())
}

/// `sa info --start / --duration` (U-7): the format, where the segment is, and the
/// statistics of the segment only (read straight from its position in the file).
fn info_segment(a: &InfoArgs, out: &mut impl Write) -> Result<()> {
    let raw = a.raw.with_segment(&a.seg);
    let go = &mut |_| std::ops::ControlFlow::Continue(());
    // Format line, extent, and the channels to report (label, samples).
    type Parts = Vec<(String, Samples)>;
    let (format, e, parts): (String, sa_io::Extent, Parts) = if raw.is_sigmf(&a.file) {
        let rec = open_sigmf(&a.file, &raw)?;
        let mut parts = Vec::new();
        for c in 0..rec.meta.num_channels {
            let s = read_sigmf(&rec, &raw, c, &a.file)?;
            parts.push((format!("channel {}", c + 1), s.samples));
        }
        (format!("SigMF {}", rec.meta.datatype), rec.extent(), parts)
    } else if raw.is_aid(&a.file) {
        let f = open_aid(&a.file, &raw)?;
        let e = f.extent();
        let s = f.read_segment_with_progress(raw.segment(&e)?, go)?;
        (
            "Aaronia .aid, 24 bit I/Q".to_string(),
            e,
            vec![("data".into(), s.samples)],
        )
    } else if raw.is_raw(&a.file) {
        let fmt = raw_format(&a.file, &raw)?;
        let f =
            RawFile::open(&a.file, fmt).with_context(|| format!("opening {}", a.file.display()))?;
        let e = f.extent();
        let s = f.read_segment_with_progress(raw.segment(&e)?, go)?;
        (fmt.short_description(), e, vec![("data".into(), s.samples)])
    } else {
        let w = open_wav(&a.file)?;
        let f = w.format();
        if f.sample_type.is_none() {
            bail!("{}: the codec cannot be decoded", a.file.display());
        }
        let e = w.extent(ChannelSelection::LEFT);
        let seg = raw.segment(&e)?;
        let mut parts = Vec::new();
        for c in 0..f.channels {
            let sel = ChannelSelection::Single(c);
            let s = w.read_segment_with_progress(sel, seg, go)?;
            parts.push((sel.describe(), s.samples));
        }
        (f.short_description(), e, parts)
    };
    let sr = e.sample_rate;
    let seg = raw.segment(&e)?.context("no segment")?;
    writeln!(out, "Format: {format}")?;
    writeln!(out, "Sample rate: {sr} Hz")?;
    writeln!(
        out,
        "File: {} samples, {:.6} s ({})",
        e.frames,
        e.duration_secs(),
        sa_io::segment::hms(e.duration_secs())
    )?;
    writeln!(out, "Segment: {}", seg.label(sr))?;
    writeln!(
        out,
        "Segment samples: {} … {} ({} samples, {:.6} s; time 0 = {} s in the file)",
        seg.start,
        seg.end(),
        seg.len,
        seg.duration_secs(sr),
        seg.start_secs(sr)
    )?;
    writeln!(out, "Statistics (segment):")?;
    for (label, s) in &parts {
        print_stats(out, label, s)?;
    }
    Ok(())
}

/// Number of sample components (I and Q counted separately) that clip when quantized to
/// 16-bit PCM (same rounding as the writer).
fn pcm16_clip_count(s: &Samples) -> usize {
    let clips = |v: f32| {
        let q = (f64::from(v) * 32768.0).round();
        !(-32768.0..=32767.0).contains(&q)
    };
    match s {
        Samples::Real(v) => v.iter().filter(|&&x| clips(x)).count(),
        Samples::Complex(v) => v
            .iter()
            .map(|c| usize::from(clips(c.re)) + usize::from(clips(c.im)))
            .sum(),
    }
}

impl GenArgs {
    /// The generator settings of these flags (the same [`sa_gen::GenSpec`] the app's Signal
    /// Generator dialog edits, GEN-2 CLI parity).
    fn spec(&self) -> Result<sa_gen::GenSpec> {
        let kind = sa_gen::GenKind::parse(
            self.kind
                .to_possible_value()
                .expect("no skipped kinds")
                .get_name(),
        )
        .expect("every CLI kind is a generator kind");
        let mut s = sa_gen::GenSpec::new(kind);
        s.sr = self.sr;
        s.dur = self.dur;
        s.freq = self.freq;
        s.baud = self.baud;
        if let Some(a) = self.amp {
            s.amp = a;
        }
        s.complex = self.complex;
        s.snr = self.snr;
        s.seed = self.seed;
        s.order = self.order;
        s.pulse = match self.pulse {
            PulseKind::Rect => sa_gen::PulseKind::Rect,
            PulseKind::Rrc => sa_gen::PulseKind::Rrc,
            PulseKind::Gauss => sa_gen::PulseKind::Gauss,
        };
        s.alpha = self.alpha;
        s.bt = self.bt;
        s.shift = self.shift;
        s.levels = self.levels;
        s.h = self.h;
        s.multipath = self.multipath;
        s.oqpsk = self.oqpsk;
        s.doppler = self.doppler;
        s.add_tone = self.add_tone.clone();
        s.ofdm = self.ofdm.spec()?;
        Ok(s)
    }
}

fn gen_signal(a: &GenArgs, out: &mut impl Write) -> Result<()> {
    let spec = a.spec()?;
    let g = sa_gen::generate(&spec, &sa_gen::no_progress).map_err(|e| anyhow::anyhow!("{e}"))?;
    let (s, sr) = (g.samples, g.sample_rate);
    let fmt = match a.format {
        OutFormat::Pcm16 => SaveFormat::WavPcm16,
        OutFormat::F32 => SaveFormat::WavF32,
        OutFormat::RawF32 => SaveFormat::RawF32,
        OutFormat::RawI16 => SaveFormat::RawI16,
        OutFormat::Sigmf => SaveFormat::Sigmf,
    };
    if matches!(fmt, SaveFormat::WavPcm16 | SaveFormat::RawI16) {
        let clipped = pcm16_clip_count(&s);
        if clipped > 0 {
            eprintln!(
                "warning: {clipped} sample value(s) exceed the 16-bit PCM range and will be \
                 clipped; lower --amp, raise --snr or use --format f32"
            );
        }
    }
    // The settings go into the file (saOP chunk / sidecar), as the app's Save As does.
    let meta = sa_core::DocMeta {
        writer: format!("Signals Analyzer {}", env!("CARGO_PKG_VERSION")),
        op: sa_core::OpRecord::new(sa_gen::spec::GENERATE_OP, spec.op_params()),
        params: sa_core::SignalParams::default(),
        hints: sa_core::DemodHints::default(),
        iq: spec.complex,
        level_band: None,
    }
    .to_json();
    save_signal(&a.output, &s, sr, fmt, Some(&meta))?;
    writeln!(
        out,
        "Wrote {} samples ({:.3} s at {} Hz) to {}",
        s.len(),
        s.len() as f64 / sr,
        sr,
        a.output.display()
    )?;
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests_support {
    use super::*;

    /// Run the CLI with `args` and return its output.
    pub fn run(args: &[&str]) -> Result<String> {
        let cli = Cli::try_parse_from(std::iter::once("sa").chain(args.iter().copied()))?;
        let mut out = Vec::new();
        run_command(cli.command, &mut out)?;
        Ok(String::from_utf8(out)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(args: &[&str]) -> Result<String> {
        let cli = Cli::try_parse_from(std::iter::once("sa").chain(args.iter().copied()))?;
        let mut out = Vec::new();
        run_command(cli.command, &mut out)?;
        Ok(String::from_utf8(out)?)
    }

    /// U-7: without --duration a segment runs to the end of the file but decodes at most the
    /// 600 MB budget; an explicit --duration is not capped; past the end is an error.
    #[test]
    fn segment_without_duration_is_capped_at_the_budget() {
        let cli = Cli::try_parse_from(["sa", "info", "x.cs16", "--start", "10"]).unwrap();
        let Command::Info(a) = cli.command else {
            panic!("not info")
        };
        let raw = a.raw.with_segment(&a.seg);
        // 1 hour of 2 MS/s I/Q: 8 bytes per frame in memory.
        let e = sa_io::Extent {
            frames: 7_200_000_000,
            frame_bytes: 4,
            decoded_frame_bytes: 8,
            sample_rate: 2e6,
        };
        let seg = raw.segment(&e).unwrap().unwrap();
        assert_eq!(seg, sa_io::Segment::new(20_000_000, 75_000_000));
        // A short tail: to the end.
        let short = sa_io::Extent {
            frames: 30_000_000,
            ..e
        };
        let seg = raw.segment(&short).unwrap().unwrap();
        assert_eq!(seg, sa_io::Segment::new(20_000_000, 10_000_000));
        // An explicit duration is read as asked.
        let raw = a.raw.with_segment(&SegArgs {
            start: Some(10.0),
            duration: Some(100.0),
        });
        let seg = raw.segment(&e).unwrap().unwrap();
        assert_eq!(seg.len, 200_000_000);
        let past = a.raw.with_segment(&SegArgs {
            start: Some(1e6),
            duration: None,
        });
        assert!(past.segment(&e).is_err());
    }

    #[test]
    fn negative_ranges_with_a_space_parse() {
        for args in [
            ["ofdm", "find-ct", "x.wav", "--f", "-6000:6000"],
            ["ofdm", "adp", "x.wav", "--f", "-6000:6000"],
            ["ofdm", "channels", "x.wav", "--t", "-1:5"],
            ["measure", "freq", "x.wav", "--f", "-500:500"],
        ] {
            let cli = Cli::try_parse_from(std::iter::once("sa").chain(args.iter().copied()));
            assert!(cli.is_ok(), "{args:?}: {:?}", cli.err());
        }
    }

    #[test]
    fn preview_and_data_options() {
        let dir = std::env::temp_dir().join(format!("sa-cli-preview-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // 6-byte junk header, then cf32 frames of a tone at +SR/4.
        let p = dir.join("x_8000SPS.dat");
        let mut bytes = vec![0x55u8; 6];
        for k in 0..16_000 {
            let ph = std::f64::consts::FRAC_PI_2 * k as f64;
            bytes.extend_from_slice(&(0.25 * ph.cos() as f32).to_le_bytes());
            bytes.extend_from_slice(&(0.25 * ph.sin() as f32).to_le_bytes());
        }
        std::fs::write(&p, &bytes).unwrap();
        let ps = p.to_str().unwrap();
        let png = dir.join("p.png");
        let text = run(&[
            "preview",
            ps,
            "--type",
            "cf32",
            "--data-start",
            "6",
            "--prescale",
            "2",
            "-o",
            png.to_str().unwrap(),
        ])
        .unwrap();
        assert!(
            text.contains("Use options: RAW f32 LE I/Q @6 ×2, 8000 Hz"),
            "{text}"
        );
        assert!(
            text.contains("Frames: 16000 (2.000 s, complex I/Q)"),
            "{text}"
        );
        assert!(text.contains("whole file"), "{text}");
        assert!(text.contains("Envelope peak: 0.5"), "{text}");
        assert!(text.contains("Strongest line: 2000.0 Hz"), "{text}");
        assert!(png.exists());
        // Without the data start the frames are misaligned: no clean line at 2000 Hz.
        let text = run(&["preview", ps, "--type", "cf32"]).unwrap();
        assert!(!text.contains("Strongest line: 2000.0 Hz"), "{text}");
        // Same options in `info`.
        let text = run(&["info", ps, "--type", "cf32", "--data-start", "6"]).unwrap();
        assert!(text.contains("Samples: 16000"), "{text}");
        // Channel 2 of 2 (Q) as a real signal.
        let text = run(&[
            "info",
            ps,
            "--type",
            "f32",
            "--data-start",
            "6",
            "--raw-channels",
            "2",
            "--raw-channel",
            "2",
        ])
        .unwrap();
        assert!(text.contains("Kind: real"), "{text}");
        assert!(text.contains("ch 2/2"), "{text}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn type_on_stereo_wav_keeps_channels() {
        let dir = std::env::temp_dir().join(format!("sa-cli-stwav-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("st.wav");
        let v: Vec<sa_core::Complex32> = (0..8000)
            .map(|_| sa_core::Complex32::new(0.25, -0.5))
            .collect();
        sa_io::write_wav_file(
            &p,
            &Samples::Complex(v.into()),
            8000.0,
            WavSampleFormat::Pcm16,
        )
        .unwrap();
        let ps = p.to_str().unwrap();
        let text = run(&["info", ps, "--type", "i16"]).unwrap();
        assert!(text.contains("Duration: 1.000000 s"), "{text}");
        assert!(text.contains("ch 1/2"), "{text}");
        assert!(text.contains("peak 0.250000"), "{text}");
        let text = run(&["info", ps, "--raw-channel", "2"]).unwrap();
        assert!(text.contains("ch 2/2"), "{text}");
        assert!(text.contains("peak 0.500000"), "{text}");
        assert!(run(&["info", ps, "--raw-channel", "3"]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn clip_count() {
        let s: Samples = vec![0.5f32, 1.0, -1.0, 0.9999, -1.2].into();
        assert_eq!(pcm16_clip_count(&s), 2); // 1.0 → 32768 and -1.2
        let c: Samples = vec![sa_core::Complex32::new(1.5, -1.5)].into();
        assert_eq!(pcm16_clip_count(&c), 2);
    }

    #[test]
    fn raw_sdr_file_detected_from_the_name() {
        let dir = std::env::temp_dir().join(format!("sa-cli-raw-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // 1000 complex f32 samples, no header; format and rate only in the name.
        let p = dir.join("SDRuno_20251021_071515Z_14485kHz.wav_10845000HZ_48000SPS.cf32");
        let bytes: Vec<u8> = (0..2000)
            .flat_map(|k| ((k as f32 * 0.01).sin() * 0.25).to_le_bytes())
            .collect();
        std::fs::write(&p, bytes).unwrap();
        let ps = p.to_str().unwrap();
        let text = run(&["info", ps]).unwrap();
        assert!(text.contains("Format: RAW f32 LE I/Q"), "{text}");
        assert!(text.contains("Sample rate: 48000 Hz"), "{text}");
        assert!(text.contains("Samples: 1000"), "{text}");
        assert!(
            text.contains("Centre frequency (file name): 10845000 Hz"),
            "{text}"
        );
        // Explicit flags win over the hints.
        let text = run(&["info", ps, "--type", "cs16", "--raw-sr", "1000"]).unwrap();
        assert!(text.contains("RAW i16 LE I/Q"), "{text}");
        assert!(text.contains("Sample rate: 1000 Hz"), "{text}");
        assert!(text.contains("Samples: 2000"), "{text}");
        // Operations take the same path.
        let out = dir.join("c.wav");
        run(&[
            "op",
            "copy",
            ps,
            "--t",
            "0:0.01",
            "-o",
            out.to_str().unwrap(),
        ])
        .unwrap();
        let text = run(&["info", out.to_str().unwrap()]).unwrap();
        assert!(text.contains("Sample rate: 48000 Hz"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// F-11: SigMF in `info`, `preview`, `op` (read and `--format sigmf`), `gen`; the source
    /// pair is never overwritten; archives pick a recording with `--recording`.
    #[test]
    fn sigmf_commands() {
        let dir = std::env::temp_dir().join(format!("sa-cli-sigmf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let g = dir.join("g.sigmf-meta");
        let gs = g.to_str().unwrap();
        run(&[
            "gen", "psk", "--order", "2", "--baud", "1200", "--freq", "1800", "--sr", "9600",
            "--dur", "0.5", "--format", "sigmf", "-o", gs,
        ])
        .unwrap();
        assert!(dir.join("g.sigmf-data").is_file());
        let data = dir.join("g.sigmf-data");
        let text = run(&["info", data.to_str().unwrap()]).unwrap();
        assert!(text.contains("Format: SigMF rf32_le"), "{text}");
        assert!(text.contains("Sample rate: 9600 Hz"), "{text}");
        assert!(text.contains("Samples: 4800"), "{text}");
        assert!(text.contains("SigMF version: 1.2.0"), "{text}");
        assert!(text.contains("Recorder: Signals Analyzer"), "{text}");
        let text = run(&["preview", gs]).unwrap();
        assert!(text.contains("Detected: SigMF rf32_le, 9600 Hz"), "{text}");
        assert!(text.contains("Frames: 4800"), "{text}");
        // An operation reads it; the output may not be the source pair.
        let e = run(&[
            "op",
            "copy",
            gs,
            "--format",
            "sigmf",
            "-o",
            data.to_str().unwrap(),
        ])
        .unwrap_err()
        .to_string();
        assert!(e.contains("refusing to overwrite"), "{e}");
        let e = run(&["op", "copy", gs, "-o", data.to_str().unwrap()])
            .unwrap_err()
            .to_string();
        assert!(e.contains("refusing to overwrite"), "{e}");
        let out = dir.join("c");
        run(&[
            "op",
            "copy",
            gs,
            "--t",
            "0:0.25",
            "--format",
            "sigmf",
            "-o",
            out.to_str().unwrap(),
        ])
        .unwrap();
        let text = run(&["info", dir.join("c.sigmf-meta").to_str().unwrap()]).unwrap();
        assert!(text.contains("Samples: 2400"), "{text}");
        // Forced data options read the .sigmf-data as RAW.
        let text = run(&[
            "info",
            data.to_str().unwrap(),
            "--type",
            "f32",
            "--raw-sr",
            "9600",
        ])
        .unwrap();
        assert!(text.contains("Format: RAW f32"), "{text}");
        // Malformed metadata: a clear error.
        std::fs::write(&g, r#"{"global": {"core:sample_rate": 1}}"#).unwrap();
        let e = format!("{:#}", run(&["info", gs]).unwrap_err());
        assert!(e.contains("core:datatype is missing"), "{e}");
        assert!(run(&["info", gs, "--recording", "2"]).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gen_then_info() {
        let dir = std::env::temp_dir().join(format!("sa-cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("bpsk.wav");
        let ps = p.to_str().unwrap();
        run(&[
            "gen", "bpsk", "--sr", "8000", "--freq", "1800", "--baud", "300", "--dur", "0.5",
            "--snr", "20", "-o", ps,
        ])
        .unwrap();
        let text = run(&["info", ps]).unwrap();
        assert!(text.contains("Format: PCM 16-bit"), "{text}");
        assert!(text.contains("Frames: 4000"), "{text}");
        assert!(text.contains("Duration: 0.500000 s"), "{text}");
        assert!(text.contains("channel L: peak"), "{text}");

        let p = dir.join("iq.wav");
        let ps = p.to_str().unwrap();
        run(&[
            "gen",
            "tone",
            "--complex",
            "--format",
            "f32",
            "--freq",
            "-500",
            "-o",
            ps,
        ])
        .unwrap();
        let text = run(&["info", ps]).unwrap();
        assert!(text.contains("Channels: 2"), "{text}");
        // The generator's metadata marks it I/Q (M7: reopens as I/Q); --no-iq: real stereo.
        assert!(text.contains("Kind: complex (I/Q"), "{text}");
        let t2 = run(&["info", ps, "--no-iq"]).unwrap();
        assert!(t2.contains("Kind: real (stereo"), "{t2}");
        assert!(text.contains("IEEE float 32-bit"), "{text}");
        assert!(text.contains("channel R: peak"), "{text}");

        // The same file read as RAW f32 I/Q: header bytes become samples, but it must decode.
        let text = run(&["info", ps, "--type", "f32", "--iq", "--raw-sr", "8000"]).unwrap();
        assert!(text.contains("Format: RAW f32 LE I/Q"), "{text}");
        assert!(text.contains("Kind: complex (I/Q)"), "{text}");
        assert!(text.contains("data I: peak"), "{text}");

        assert!(run(&["info", dir.join("missing.wav").to_str().unwrap()]).is_err());
        assert!(run(&["gen", "tone", "--sr", "0", "-o", ps]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn gen_with_tones_then_sonogram() {
        let dir = std::env::temp_dir().join(format!("sa-cli-sono-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("qpsk_tone.wav");
        let ws = wav.to_str().unwrap();
        run(&[
            "gen",
            "qpsk",
            "--sr",
            "8000",
            "--freq",
            "1800",
            "--baud",
            "600",
            "--dur",
            "2",
            "--amp",
            "0.3",
            "--add-tone",
            "3000:0.2",
            "--snr",
            "30",
            "-o",
            ws,
        ])
        .unwrap();
        let png = dir.join("s.png");
        let ps = png.to_str().unwrap();
        let text = run(&[
            "sonogram",
            ws,
            "-o",
            ps,
            "--fft",
            "256",
            "--hop",
            "128",
            "--win",
            "hann",
            "--palette",
            "viridis",
            "--max-width",
            "50",
        ])
        .unwrap();
        // 1 + ceil((16000 − 256) / 128) = 124 columns → 3 per pixel → 42 px wide; 129 bins.
        assert!(
            text.contains("Wrote 42x129 sonogram (124 FFT columns, hop 128, 3 per pixel"),
            "{text}"
        );
        let bytes = std::fs::read(&png).unwrap();
        assert_eq!(&bytes[1..4], b"PNG");
        let text = run(&["sonogram", ws, "-o", ps, "--max-height", "64", "--alc"]).unwrap();
        assert!(text.contains("x57 sonogram"), "{text}"); // 513 bins / 9 per pixel
        assert!(run(&["sonogram", ws, "-o", ps, "--win", "nope"]).is_err());
        assert!(run(&["sonogram", ws, "-o", ps, "--fft", "1000"]).is_err());
        assert!(run(&["gen", "tone", "--add-tone", "abc", "-o", ws]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn op_command() {
        let dir = std::env::temp_dir().join(format!("sa-cli-op-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("in.wav");
        let ws = wav.to_str().unwrap();
        run(&[
            "gen",
            "tone",
            "--sr",
            "8000",
            "--freq",
            "1800",
            "--dur",
            "1",
            "--add-tone",
            "3000:0.2",
            "--format",
            "f32",
            "-o",
            ws,
        ])
        .unwrap();
        let before = std::fs::read(&wav).unwrap();
        let o = dir.join("f.wav");
        let os = o.to_str().unwrap();
        let text = run(&["op", "filter", ws, "--f", "1500:2100", "-o", os]).unwrap();
        assert!(text.contains("Filter 1500–2100 Hz"), "{text}");
        assert!(text.contains(r#""band":[1500.0,2100.0]"#), "{text}");
        let y = WavFile::open(&o)
            .unwrap()
            .read(ChannelSelection::LEFT)
            .unwrap();
        assert_eq!(y.len(), 8000);
        let t = sa_dsp::measure::tone(&y, 8000.0, 2900.0, 3100.0).unwrap();
        assert!(t.amp < 1e-4, "{}", t.amp);
        assert_eq!(std::fs::read(&wav).unwrap(), before, "source changed");

        let text = run(&["op", "resample", ws, "--sr", "8061.58", "-o", os]).unwrap();
        assert!(text.contains("at 8061.58 Hz"), "{text}");
        assert!(text.contains("header stores 8062 Hz"), "{text}");
        let raw = dir.join("c.raw");
        let rs = raw.to_str().unwrap();
        let text = run(&[
            "op", "copy", ws, "--t", "0.25:0.5", "--format", "raw-i16", "-o", rs,
        ])
        .unwrap();
        assert!(text.contains("Wrote 2000 real samples"), "{text}");
        assert_eq!(std::fs::metadata(&raw).unwrap().len(), 4000);
        assert_eq!(sa_io::read_sidecar(&raw).unwrap().sample_rate, 8000.0);
        let e = run(&["op", "limiter", ws, "-o", ws])
            .unwrap_err()
            .to_string();
        assert!(e.contains("refusing to overwrite"), "{e}");
        assert_eq!(std::fs::read(&wav).unwrap(), before, "source changed");
        let text = run(&["op", "shift", ws, "--hz", "-100.5", "-o", os]).unwrap();
        assert!(text.contains("Shift -100.5 Hz"), "{text}");
        let text = run(&["op", "limiter", ws, "--param", "threshold=0.1", "-o", os]).unwrap();
        assert!(text.contains("Limiter 0.1"), "{text}");
        // Errors: missing selection, unknown op / parameter, I/Q op on a real signal.
        let e = run(&["op", "filter", ws, "-o", os])
            .unwrap_err()
            .to_string();
        assert!(e.contains("H markers"), "{e}");
        assert!(run(&["op", "bogus", ws, "-o", os]).is_err());
        assert!(run(&["op", "shift", ws, "--param", "x=1", "-o", os]).is_err());
        assert!(run(&["op", "iq_to_real", ws, "-o", os]).is_err());
        // I/Q → Real on a stereo file loaded as I/Q: twice the SR, same amount of data.
        let iq = dir.join("iq.wav");
        let is = iq.to_str().unwrap();
        run(&[
            "gen",
            "tone",
            "--complex",
            "--sr",
            "1000",
            "--freq",
            "100",
            "--format",
            "f32",
            "-o",
            is,
        ])
        .unwrap();
        let text = run(&["op", "iq_to_real", is, "--iq", "-o", os]).unwrap();
        assert!(
            text.contains("Wrote 2000 real samples at 2000 Hz"),
            "{text}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn gen_shaped_and_cpm_kinds() {
        let dir = std::env::temp_dir().join(format!("sa-cli-gen2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.wav");
        let ps = p.to_str().unwrap();
        for args in [
            &["qpsk", "--pulse", "rrc", "--alpha", "0.25"][..],
            &["qam16"],
            &["psk8", "--pulse", "gauss"],
            &["msk"],
            &["gmsk", "--bt", "0.25"],
            &["fsk", "--levels", "8", "--shift", "100"],
        ] {
            let mut v = vec!["gen"];
            v.extend_from_slice(args);
            v.extend_from_slice(&["--baud", "250", "--dur", "0.25", "-o", ps]);
            let text = run(&v).unwrap();
            assert!(text.contains("Wrote 2000 samples"), "{args:?}: {text}");
        }
        assert!(run(&["gen", "msk", "--baud", "0", "-o", ps]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn bin_pooling() {
        let (d, b) = pool_bins(&[1.0, 5.0, 2.0, 0.0, 3.0, 4.0], 3, 2);
        assert_eq!((d, b), (vec![5.0, 2.0, 3.0, 4.0], 2));
    }
}
