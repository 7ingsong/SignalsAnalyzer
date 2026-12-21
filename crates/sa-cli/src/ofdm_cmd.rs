//! M6 OFDM commands: Find CT, ADP, List of K / calculator / Resample to Fd, channel analysis,
//! pseudo-OFDM; and the `sa gen ofdm` / `sa gen pseudo-ofdm` arguments.

use std::io::Write;
use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::{Args, Subcommand};
use sa_analysis::ofdm::channels::{
    MatrixKind, SyncSource, alias_bound, angle_clusters, pilot_sync_threshold,
};
use sa_analysis::ofdm::{self, CtParams, KListParams, OfdmAdpParams, Prepared, kcalc};
use sa_analysis::{OpKind, Operation};
use sa_core::{Selection, Signal};
use sa_gen::{OfdmModulation, OfdmPreset, OfdmSpec};

use crate::fsk_cmd::load_doc;
use crate::{
    RawArgs, SaveFormat, TableFormat, cli_selection, op_error, parse_pair, print_csv, save_signal,
};
use sa_analysis::export;

/// OFDM subcommands.
#[derive(Debug, Subcommand)]
pub enum OfdmCmd {
    /// Find CT (O-1…O-5): 2-D search of the correlation triangle; ranked candidates
    /// (Am, SR, LU, LG, LS, Br, Shift, K) and the stability of the best one.
    FindCt(FindCtArgs),
    /// ADP for OFDM (O-10, O-11): exact Br, fractional LU, frequency offset, channels. Needs
    /// LU / LG: --lu/--lg, the file's OFDM parameters (a file saved by `sa`/the app after
    /// ADP), or else Find CT runs first on the selection (optionally around --ls); a
    /// triangle with Am < 0.25 is an error, below 0.35 it is flagged weak.
    Adp(AdpArgs),
    /// List of K (O-20, O-21): SRnew = n·Br in [SR, 2·SR] with integer LU/LG, Magic K matches;
    /// optionally resample to the chosen Fd (O-23).
    KList(KListArgs),
    /// Shift/Br/K calculator (O-22): LU/LG pairs for even LU from N to 3N.
    Calc(CalcArgs),
    /// Channel analysis (O-30…O-36): channels, pilots, modulation per channel, model A/B/C,
    /// constellation of one channel.
    Channels(ChannelsArgs),
    /// Pseudo-OFDM without CP (O-35): tone spacing, Br, channel count.
    Pseudo(PseudoArgs),
}

/// Input file and V/H markers.
#[derive(Debug, Args)]
pub struct Input {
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
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
    /// Output: text, json, or csv (find-ct: the candidates; channels: one row per channel).
    #[arg(long = "format", value_enum, default_value_t = TableFormat::Text)]
    out_format: TableFormat,
}

impl Input {
    fn load(&self) -> Result<(Signal, Selection, Prepared)> {
        let (sig, sel, pr, _) = self.load_with_params()?;
        Ok((sig, sel, pr))
    }

    /// Also the OFDM structure stored with the file (`SignalParams.ofdm`), when it is valid
    /// at the file's sample rate.
    fn load_with_params(&self) -> Result<(Signal, Selection, Prepared, Option<sa_core::OfdmInfo>)> {
        let doc = load_doc(&self.file, &self.raw, self.channel)?;
        let sig = doc.signal;
        let info = doc.params.ofdm.filter(|o| o.valid_at(sig.info.sample_rate));
        let sel = cli_selection(sig.info.sample_rate, self.time, self.freq);
        let pr =
            ofdm::prepare(&sig, &sel, &sa_dsp::no_progress).map_err(|e| op_error("OFDM", e))?;
        Ok((sig, sel, pr, info))
    }
}

/// LU / LG from the arguments, else from the file's OFDM parameters.
fn lu_lg(
    lu: Option<usize>,
    lg: Option<usize>,
    info: Option<sa_core::OfdmInfo>,
) -> Result<(usize, usize)> {
    match (lu, lg, info) {
        (Some(u), Some(g), _) => Ok((u, g)),
        (u, g, Some(o)) => Ok((u.unwrap_or(o.lu as usize), g.unwrap_or(o.lg as usize))),
        _ => bail!("give --lu and --lg (the file carries no OFDM parameters for its rate)"),
    }
}

/// Below this Am the best Find CT triangle is not used when LU / LG are not given (an error).
const FIND_CT_MIN_AM: f64 = 0.25;

/// LU / LG (and the fractional LS of Find CT) for `ofdm adp` / `ofdm channels`: the
/// arguments, else the file's OFDM parameters, else Find CT on the selection (O-1…O-5, its
/// best candidate; with `--ls` in an LS range of ±1 sample around it). The note says where
/// they came from (`None`: given or from the file).
fn lu_lg_or_find_ct(
    lu: Option<usize>,
    lg: Option<usize>,
    ls: Option<f64>,
    info: Option<sa_core::OfdmInfo>,
    pr: &Prepared,
) -> Result<(usize, usize, Option<f64>, Option<String>)> {
    if let Ok((u, g)) = lu_lg(lu, lg, info) {
        return Ok((u, g, ls, None));
    }
    let mut p = CtParams::default();
    if let Some(l) = ls.filter(|l| l.is_finite() && *l > 2.0) {
        p.ls_range = Some((l.floor() as usize - 1, l.ceil() as usize + 1));
    }
    let r = ofdm::find_ct(&pr.z, pr.sr, &p, &sa_dsp::no_progress)
        .map_err(|e| op_error("Find CT", e))?;
    let Some(c) = r
        .candidates
        .iter()
        .find(|c| lu.is_none_or(|u| u == c.lu) && lg.is_none_or(|g| g == c.lg))
    else {
        bail!(
            "no LU / LG: give --lu and --lg (or --ls), or a file with OFDM parameters; Find CT \
             found no correlation triangle{} in the selection",
            if lu.is_some() || lg.is_some() {
                " matching the given value"
            } else {
                ""
            }
        );
    };
    // A triangle this weak is no OFDM guess to build on: say what was found and fail (D-32),
    // the user can still force it with --lu/--lg. Short CP-OFDM bursts (30–40 symbols) reach
    // only Am ≈ 0.3, non-OFDM signals stay below ≈ 0.2.
    if c.am < FIND_CT_MIN_AM {
        bail!(
            "no LU / LG given and Find CT found no OFDM structure: the best triangle LU {} LG {} \
             LS {} has Am {:.3} < {FIND_CT_MIN_AM} (not OFDM, or the band / interval is wrong); \
             give --lu and --lg to analyse it anyway",
            c.lu,
            c.lg,
            c.ls,
            c.am,
        );
    }
    let note = format!(
        "Find CT (no --lu/--lg given): LU {} LG {} LS {} (Am {:.3}){}",
        c.lu,
        c.lg,
        c.ls,
        c.am,
        if c.am < ofdm::adp::WEAK_AM {
            " — weak triangle, the structure may not be OFDM"
        } else {
            ""
        }
    );
    Ok((c.lu, c.lg, ls.or(Some(c.ls_frac)), Some(note)))
}

#[derive(Debug, Args)]
pub struct FindCtArgs {
    #[command(flatten)]
    input: Input,
    /// Lowest OFDM symbol rate MinBr, Bd.
    #[arg(long, default_value_t = 10.0)]
    min_br: f64,
    /// Highest OFDM symbol rate MaxBr, Bd.
    #[arg(long, default_value_t = 250.0)]
    max_br: f64,
    /// LS range in samples MIN:MAX (instead of MinBr/MaxBr).
    #[arg(long, value_name = "MIN:MAX", value_parser = parse_pair)]
    ls: Option<(f64, f64)>,
    /// Symbols summed (40 recommended).
    #[arg(long, default_value_t = 40)]
    symbols: usize,
    /// First sample of the summed symbols (into the V fragment).
    #[arg(long, default_value_t = 0)]
    start: usize,
    /// Candidates printed.
    #[arg(long, default_value_t = 10)]
    top: usize,
    /// Sort by K instead of Am.
    #[arg(long)]
    by_k: bool,
}

#[derive(Debug, Args)]
pub struct AdpArgs {
    #[command(flatten)]
    input: Input,
    /// Useful length LU, samples. Default: the file's OFDM parameters, else Find CT on the
    /// selection (its best candidate; printed).
    #[arg(long)]
    lu: Option<usize>,
    /// Guard interval LG, samples (default: as --lu).
    #[arg(long)]
    lg: Option<usize>,
    /// Symbol length LS (fractional allowed; default LU + LG, or Find CT's LS). Without
    /// --lu/--lg Find CT searches LS ± 1 sample around it.
    #[arg(long)]
    ls: Option<f64>,
    /// Symbols per block of the Br refinement (≥ 6).
    #[arg(long, default_value_t = 25)]
    block: usize,
    /// Refinement iterations.
    #[arg(long, default_value_t = 3)]
    iterations: usize,
    /// Write the signal shifted to the optimal frequency position (by −offset) to this file.
    #[arg(long, value_name = "FILE")]
    shift_out: Option<PathBuf>,
    /// Assume K = LG/LU exactly (e.g. a Magic K: 17/64) for the fine frequency stage; refused
    /// if it disagrees with the measured LU/LS.
    #[arg(long, value_name = "N/D", value_parser = parse_fraction)]
    assume_k: Option<(u64, u64)>,
}

/// `N/D` with positive integers.
fn parse_fraction(s: &str) -> std::result::Result<(u64, u64), String> {
    let (n, d) = s
        .split_once('/')
        .ok_or_else(|| format!("expected N/D, got '{s}'"))?;
    let n: u64 = n
        .trim()
        .parse()
        .map_err(|_| format!("bad numerator '{n}'"))?;
    let d: u64 = d
        .trim()
        .parse()
        .map_err(|_| format!("bad denominator '{d}'"))?;
    if n == 0 || d == 0 {
        return Err(format!("'{s}': N and D must be positive"));
    }
    Ok((n, d))
}

/// `± U` with a finite uncertainty, "± n/a" otherwise.
fn pm(u: f64, prec: usize) -> String {
    if u.is_finite() {
        format!("± {u:.prec$}")
    } else {
        "± n/a".to_string()
    }
}

#[derive(Debug, Args)]
pub struct KListArgs {
    #[command(flatten)]
    input: Input,
    /// Measured Br, Bd.
    #[arg(long)]
    br: f64,
    /// Measured Shift, Hz (default: from Find CT + ADP on the file).
    #[arg(long)]
    shift: Option<f64>,
    /// Approximate K instead of Shift.
    #[arg(long)]
    k: Option<f64>,
    /// Relative tolerance of LU.
    #[arg(long, default_value_t = 0.003)]
    tolerance: f64,
    /// Entries printed.
    #[arg(long, default_value_t = 20)]
    top: usize,
    /// Sort by K instead of the score.
    #[arg(long)]
    by_k: bool,
    /// Resample the record to the Fd of entry N (1 = best) and repeat Find CT + ADP (O-23);
    /// with -o the resampled record is saved.
    #[arg(long, value_name = "N")]
    resample: Option<usize>,
    /// Output file of --resample.
    #[arg(short, long)]
    output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct CalcArgs {
    /// Shift (subcarrier spacing), Hz.
    #[arg(long)]
    shift: f64,
    /// Br, Bd.
    #[arg(long)]
    br: Option<f64>,
    /// K (instead of Br).
    #[arg(long)]
    k: Option<f64>,
    /// Number of channels N (LU from N to 3N).
    #[arg(long, default_value_t = 16)]
    n: usize,
    /// Print as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
pub struct ChannelsArgs {
    #[command(flatten)]
    input: Input,
    /// Useful length LU, samples. Default: the file's OFDM parameters, else Find CT on the
    /// selection (its best candidate; printed).
    #[arg(long)]
    lu: Option<usize>,
    /// Guard interval LG, samples (default: as --lu).
    #[arg(long)]
    lg: Option<usize>,
    /// Symbol length LS (default: from ADP).
    #[arg(long)]
    ls: Option<f64>,
    /// Start of the useful part of a symbol, samples into the fragment (default: from ADP).
    #[arg(long)]
    timing: Option<f64>,
    /// Virtual frequency shift, Hz (default: the ADP offset). With --auto the correction
    /// starts from it.
    #[arg(long, allow_negative_numbers = true)]
    offset: Option<f64>,
    /// FFT window start before the useful part, samples (default LG/4).
    #[arg(long)]
    backoff: Option<f64>,
    /// Most symbols analysed.
    #[arg(long, default_value_t = 2000)]
    symbols: usize,
    /// Print the constellation of the channel in this (signed) FFT bin.
    #[arg(long, allow_negative_numbers = true)]
    bin: Option<i64>,
    /// Relative (differential) constellation.
    #[arg(long)]
    relative: bool,
    /// Every N-th symbol (O-32).
    #[arg(long, default_value_t = 1)]
    each: usize,
    /// Offset 0…N−1 of --each.
    #[arg(long, default_value_t = 0)]
    start_plus: usize,
    /// Correct the frequency from the pilots (or the service symbols) first (O-36), starting
    /// from the offset in use. The rotation gives the offset only modulo Br/N: the alias (and
    /// pilot model) nearest ADP's offset is taken when ADP ran (unless --timing, --offset and
    /// --ls are all given; see --reference), else nearest the given --offset; a result beyond
    /// 3× ADP's uncertainty (k = 2; at least 5 % of the spacing) from that reference is refused
    /// as an alias and reported. From a given --offset beyond that bound the channels are
    /// analysed again at ADP's offset first.
    #[arg(long)]
    auto: bool,
    /// Correct the frequency and LS blind, from the data channels' M-th power (O-42: for
    /// signals without pilots or service symbols; works on the data channels whatever pilots
    /// there are), starting from the offset in use, with the same bound as --auto. Covers a
    /// residual offset of about ±Br/(18·M) for QPSK / 16-QAM and ±Br/(28·M) for 64-QAM, less
    /// with a timing drift (66.7 Bd 16-QAM ≈ ±0.9 Hz; ADP's is far better); at an exact alias
    /// (Δ = Br/M, or Br/8 for QPSK) it locks off without refusing, so run Find CT / ADP first; LS is not corrected for a model-B signal
    /// (its known 2π·K·b turn absorbs a timing drift). With two-path propagation and a
    /// differential Doppler f_d it can lock f_d/M off (--auto with pilots does not). Reports
    /// the EVM of the absolute constellations before and after.
    #[arg(long, conflicts_with = "auto")]
    blind_auto: bool,
    /// Sync to pilot of this (signed) bin (O-33, the Channels tab's button): a pilot, carrier
    /// or other coherent bin syncs to itself, a data channel to the nearest fixed pilot (blind
    /// from its M-th power without pilots, O-42); the alias nearest the reference (as --auto)
    /// is taken and a result beyond the bound refused. A bin that is not coherent changes
    /// nothing.
    #[arg(long, value_name = "BIN", allow_negative_numbers = true, conflicts_with_all = ["auto", "blind_auto"])]
    sync: Option<i64>,
    /// Reference of --auto / --blind-auto / --sync: `adp` (default; ADP's offset when ADP ran,
    /// else the given --offset) or `offset` (the given --offset ± 5 % of the spacing, also when
    /// ADP ran: for an ADP offset on a wrong branch, give the right shift with --offset).
    #[arg(long, value_parser = ["adp", "offset"], requires = "offset")]
    reference: Option<String>,
    /// Equalised absolute constellation (O-42): --bin prints the values divided by a running
    /// per-channel gain (pilot / blind track, then decision-directed), the QAM grid
    /// axis-aligned; reports the EVM of the data channels, static and equalised.
    #[arg(long)]
    equalised: bool,
    /// Assume K = LG/LU exactly (N/D) for ADP's fine frequency stage (see `ofdm adp`).
    #[arg(long, value_name = "N/D", value_parser = parse_fraction)]
    assume_k: Option<(u64, u64)>,
    /// Write the amplitude matrix (channels × symbols, dB) as CSV.
    #[arg(long, value_name = "CSV")]
    matrix: Option<PathBuf>,
    /// Print the FFT spectrum of this symbol (0-based, as the Channels tab shows it, O-30):
    /// dB re its strongest bin over the analysed bins; a symbol whose tones lie off the channel
    /// grid (e.g. a modem's end section) is shown on its own grid, and that is reported.
    #[arg(long, value_name = "K")]
    symbol: Option<usize>,
}

#[derive(Debug, Args)]
pub struct PseudoArgs {
    #[command(flatten)]
    input: Input,
    /// Smallest tone spacing, Hz.
    #[arg(long, default_value_t = 5.0)]
    min_spacing: f64,
    /// Largest tone spacing, Hz.
    #[arg(long, default_value_t = 400.0)]
    max_spacing: f64,
    /// Br range of the envelope ADP, Bd.
    #[arg(long)]
    min_br: Option<f64>,
    /// See --min-br.
    #[arg(long)]
    max_br: Option<f64>,
}

/// Run an OFDM subcommand.
pub fn run(mut cmd: OfdmCmd, out: &mut impl Write) -> Result<()> {
    let input = match &mut cmd {
        OfdmCmd::FindCt(a) => Some(&mut a.input),
        OfdmCmd::Adp(a) => Some(&mut a.input),
        OfdmCmd::KList(a) => Some(&mut a.input),
        OfdmCmd::Calc(_) => None,
        OfdmCmd::Channels(a) => Some(&mut a.input),
        OfdmCmd::Pseudo(a) => Some(&mut a.input),
    };
    if let Some(i) = input {
        i.json |= i.out_format == TableFormat::Json;
    }
    let csv_ok = matches!(cmd, OfdmCmd::FindCt(_) | OfdmCmd::Channels(_));
    let csv = match &cmd {
        OfdmCmd::FindCt(a) => a.input.out_format == TableFormat::Csv,
        OfdmCmd::Adp(a) => a.input.out_format == TableFormat::Csv,
        OfdmCmd::KList(a) => a.input.out_format == TableFormat::Csv,
        OfdmCmd::Calc(_) => false,
        OfdmCmd::Channels(a) => a.input.out_format == TableFormat::Csv,
        OfdmCmd::Pseudo(a) => a.input.out_format == TableFormat::Csv,
    };
    if csv && !csv_ok {
        bail!("--format csv: only `ofdm find-ct` and `ofdm channels` print a CSV table");
    }
    let cmd = &cmd;
    match cmd {
        OfdmCmd::FindCt(a) => find_ct(a, out),
        OfdmCmd::Adp(a) => adp(a, out),
        OfdmCmd::KList(a) => k_list(a, out),
        OfdmCmd::Calc(a) => calc(a, out),
        OfdmCmd::Channels(a) => channels(a, out),
        OfdmCmd::Pseudo(a) => pseudo(a, out),
    }
}

fn ct_params(min_br: f64, max_br: f64, ls: Option<(f64, f64)>, symbols: usize) -> CtParams {
    CtParams {
        min_br,
        max_br,
        ls_range: ls.map(|(a, b)| (a.max(0.0) as usize, b.max(0.0) as usize)),
        symbols,
        ..Default::default()
    }
}

fn print_candidates(out: &mut impl Write, c: &[ofdm::CtCandidate]) -> Result<()> {
    writeln!(
        out,
        "  #   Am      SR          LU     LG     LS     Br            Shift        K"
    )?;
    for (i, c) in c.iter().enumerate() {
        writeln!(
            out,
            "{:>3}  {:.4}  {:<10}  {:<5}  {:<5}  {:<5}  {:<12.6}  {:<11.5}  {:.5} ({}){}",
            i + 1,
            c.am,
            c.sr,
            c.lu,
            c.lg,
            c.ls,
            c.br,
            c.shift,
            c.k,
            {
                let (n, d) = ofdm::reduce(c.lg as u64, c.lu as u64);
                format!("{n}/{d}")
            },
            kcalc::magic_name(c.lg, c.lu)
                .map(|m| format!("  ← {m}"))
                .unwrap_or_default()
        )?;
    }
    Ok(())
}

fn find_ct(a: &FindCtArgs, out: &mut impl Write) -> Result<()> {
    let (_, _, pr) = a.input.load()?;
    let mut p = ct_params(a.min_br, a.max_br, a.ls, a.symbols);
    p.start = a.start;
    let t = std::time::Instant::now();
    let mut r = ofdm::find_ct(&pr.z, pr.sr, &p, &sa_dsp::no_progress)
        .map_err(|e| op_error("Find CT", e))?;
    let elapsed = t.elapsed().as_secs_f64();
    if a.by_k {
        r.candidates.sort_by(|x, y| x.k.total_cmp(&y.k));
    }
    // O-5 stability of #1 with the exact (fractional) LS from ADP: at SR ≠ Fd the integer LS
    // drifts by its fraction every symbol, which would move the triangle.
    let stab = r.candidates.first().and_then(|c| {
        ofdm::adp::candidate_stability(
            &pr.z, pr.sr, pr.real, pr.band, c.lu, c.lg, c.ls_frac, a.start, a.symbols,
        )
    });
    let (stab, from_adp) = match stab {
        Some((s, f)) => (Some(s), f),
        None => (None, false),
    };
    let stab_ls = stab.as_ref().map(|s| s.ls);
    if a.input.out_format == TableFormat::Csv {
        let n = r.candidates.len().min(a.top);
        return print_csv(out, &export::ct_table(&r.candidates[..n]));
    }
    if a.input.json {
        let mut v = serde_json::to_value(&r)?;
        v["elapsed_s"] = serde_json::json!(elapsed);
        v["stability"] = serde_json::to_value(&stab)?;
        v["stability_ls"] = serde_json::json!(stab_ls);
        v["stability_ls_from_adp"] = serde_json::json!(from_adp);
        writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
        return Ok(());
    }
    writeln!(
        out,
        "Find CT: SR {} Hz, LS {}…{} samples, {} pairs ({}), {:.2} s",
        pr.sr,
        r.ls_range.0,
        r.ls_range.1,
        r.evaluated,
        if r.exhaustive {
            "exhaustive"
        } else {
            "periodogram-pruned"
        },
        elapsed
    )?;
    for w in &r.warnings {
        writeln!(out, "warning: {w}")?;
    }
    if r.candidates.is_empty() {
        writeln!(out, "No triangle found")?;
        return Ok(());
    }
    print_candidates(out, &r.candidates[..r.candidates.len().min(a.top)])?;
    if let Some(s) = stab {
        writeln!(
            out,
            "Stability of #1 (LS {:.4} {}): apex spread {:.2} samples, score {:.2} — {}",
            stab_ls.unwrap_or(0.0),
            if from_adp {
                "from ADP"
            } else {
                "from Find CT, ADP failed"
            },
            s.spread,
            s.score,
            if s.stable { "stable" } else { "UNSTABLE" }
        )?;
    }
    Ok(())
}

fn run_adp(pr: &Prepared, lu: usize, lg: usize, ls: Option<f64>) -> Result<ofdm::OfdmAdpResult> {
    run_adp_k(pr, lu, lg, ls, None)
}

fn run_adp_k(
    pr: &Prepared,
    lu: usize,
    lg: usize,
    ls: Option<f64>,
    assumed_k: Option<(u64, u64)>,
) -> Result<ofdm::OfdmAdpResult> {
    let mut p = OfdmAdpParams::new(lu, lg);
    p.ls = ls;
    p.band = pr.band;
    p.assumed_k = assumed_k;
    ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &p, &sa_dsp::no_progress).map_err(|e| op_error("ADP", e))
}

/// " (= a/b)" for a proven K fraction, " (≈ a/b)" for the nearest one, "" without a snap.
fn k_frac_text(r: &ofdm::OfdmAdpResult) -> String {
    match r.k_frac {
        Some((a, b)) if r.k_frac_proven => format!(" (= {a}/{b})"),
        Some((a, b)) => format!(" (≈ {a}/{b})"),
        None => String::new(),
    }
}

fn print_adp(out: &mut impl Write, r: &ofdm::OfdmAdpResult) -> Result<()> {
    // The reliability warning (if any) comes first, before the numbers it qualifies.
    let first =
        usize::from(r.reliability != ofdm::OfdmReliability::Reliable && !r.warnings.is_empty());
    if first == 1 {
        writeln!(out, "warning: {}", r.warnings[0])?;
    }
    writeln!(
        out,
        "Br {:.6} Bd ({}), LS {:.4}, LU {} (exact {:.4}), LG {}, Shift {:.5} Hz, K {:.5}{}",
        r.br,
        if !r.br_uncertainty.is_finite() {
            "± n/a".to_string()
        } else if r.br_uncertainty <= 1e-12 * r.br {
            "exact: LS snapped".to_string()
        } else {
            format!("± {:.2e}", r.br_uncertainty)
        },
        r.ls,
        r.lu,
        r.lu_frac,
        r.lg,
        r.shift,
        r.k,
        k_frac_text(r)
    )?;
    writeln!(
        out,
        "Channels {} (bins {}…{}, {:.2}…{:.2} Hz), offset {:+.4} Hz, Am {:.3}, triangle was {}",
        r.channels,
        r.first_bin,
        r.last_bin,
        r.band_hz.0,
        r.band_hz.1,
        r.offset_hz,
        r.am,
        if r.positive_before {
            "positive"
        } else {
            "negative"
        }
    )?;
    // Sign: the offset is where the channels are (signal − nominal grid); the shift that puts
    // them on the grid (SA's "Shift Frequency") is its negative.
    writeln!(
        out,
        "Offset {:+.4} Hz {} (k = 2, {}); coarse (CP, unconditional) {:+.4} Hz {}",
        r.offset_hz,
        pm(r.offset_unc_hz, 4),
        r.offset_method,
        r.offset_coarse_hz,
        pm(r.offset_coarse_unc_hz, 4)
    )?;
    writeln!(
        out,
        "Sign: the channels sit {:+.4} Hz from the nominal grid; the correcting shift (SA's \
         Shift Frequency) is {:+.4} Hz",
        r.offset_hz, -r.offset_hz
    )?;
    if let Some((n, d)) = r.assumed_k {
        writeln!(
            out,
            "Assumed K = {n}/{d}: the offset above rests on it{}",
            if r.rotation_assumed {
                " (and so does the rotation per symbol)"
            } else {
                ""
            }
        )?;
    }
    if let Some(msg) = &r.assumed_no_gain {
        writeln!(out, "Assumed K not used: {msg}")?;
    }
    if r.recheck_start > 0 {
        writeln!(
            out,
            "CT recheck on the symbols from {:.3} s into the selection (the first ones hold a \
             weaker triangle or none: a preamble, silence or a fading stretch)",
            r.recheck_start as f64 / r.sr
        )?;
    }
    let its: Vec<String> = r.iterations.iter().map(|b| format!("{b:.6}")).collect();
    writeln!(
        out,
        "Iterations: {} ({} blocks of {} symbols, {} symbols); timing {:.2}",
        its.join(" → "),
        r.blocks,
        r.block_symbols,
        r.symbols,
        r.timing
    )?;
    for w in r
        .warnings
        .iter()
        .skip(first)
        .filter(|w| r.assumed_no_gain.as_ref() != Some(*w))
    {
        writeln!(out, "warning: {w}")?;
    }
    Ok(())
}

fn adp(a: &AdpArgs, out: &mut impl Write) -> Result<()> {
    let (sig, _, pr, info) = a.input.load_with_params()?;
    let (lu, lg, ls, note) = lu_lg_or_find_ct(a.lu, a.lg, a.ls, info, &pr)?;
    if let Some(n) = &note {
        if a.input.json {
            eprintln!("{n}");
        } else {
            writeln!(out, "{n}")?;
        }
    }
    let mut p = OfdmAdpParams::new(lu, lg);
    p.ls = ls;
    p.block = a.block;
    p.iterations = a.iterations;
    p.band = pr.band;
    p.assumed_k = a.assume_k;
    let r = ofdm::ofdm_adp(&pr.z, pr.sr, pr.real, &p, &sa_dsp::no_progress)
        .map_err(|e| op_error("ADP", e))?;
    if a.input.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&r)?)?;
    } else {
        print_adp(out, &r)?;
    }
    if let Some(path) = &a.shift_out {
        let mut op = Operation::new(OpKind::Shift);
        op.params.hz = Some(-r.offset_hz);
        let d = op
            .apply(
                &sig,
                &Selection::default(),
                &Default::default(),
                &sa_dsp::no_progress,
            )
            .map_err(|e| op_error("shift", e))?;
        let meta = sa_analysis::ops::doc_meta(&d.record, &d.params).to_json();
        save_signal(
            path,
            &d.signal.samples,
            d.signal.info.sample_rate,
            SaveFormat::WavF32,
            Some(&meta),
        )?;
        if !a.input.json {
            writeln!(out, "Wrote {} ({})", path.display(), d.label)?;
        }
    }
    Ok(())
}

fn k_list(a: &KListArgs, out: &mut impl Write) -> Result<()> {
    let (sig, _, pr) = a.input.load()?;
    let shift = match (a.shift, a.k) {
        (Some(s), _) => Some(s),
        (None, Some(_)) => None,
        (None, None) => {
            // Measure Shift: Find CT + ADP.
            let r = ofdm::find_ct(&pr.z, pr.sr, &CtParams::default(), &sa_dsp::no_progress)
                .map_err(|e| op_error("Find CT", e))?;
            let Some(c) = r.candidates.first() else {
                bail!("no triangle found; give --shift or --k");
            };
            Some(run_adp(&pr, c.lu, c.lg, Some(c.ls_frac))?.shift)
        }
    };
    let mut l = ofdm::k_list(&KListParams {
        sr: pr.sr,
        br: a.br,
        shift,
        k: a.k,
        tolerance: a.tolerance,
    })
    .map_err(anyhow::Error::msg)?;
    if a.by_k {
        kcalc::sort_by_k(&mut l.entries);
    }
    let mut resampled = None;
    if let Some(n) = a.resample {
        let Some(e) = l.entries.get(n.saturating_sub(1)) else {
            bail!("--resample {n}: the list has {} entries", l.entries.len());
        };
        let fd = kcalc::fd_for(a.br, e.ls);
        let mut op = Operation::new(OpKind::Resample);
        op.params.sr = Some(fd);
        let d = op
            .apply(
                &sig,
                &Selection::default(),
                &Default::default(),
                &sa_dsp::no_progress,
            )
            .map_err(|e| op_error("resample", e))?;
        if let Some(path) = &a.output {
            let meta = sa_analysis::ops::doc_meta(&d.record, &d.params).to_json();
            save_signal(path, &d.signal.samples, fd, SaveFormat::WavF32, Some(&meta))?;
        }
        let sel = cli_selection(fd, a.input.time, a.input.freq);
        let pr2 = ofdm::prepare(&d.signal, &sel, &sa_dsp::no_progress)
            .map_err(|e| op_error("OFDM", e))?;
        let r2 = ofdm::find_ct(&pr2.z, fd, &CtParams::default(), &sa_dsp::no_progress)
            .map_err(|e| op_error("Find CT", e))?;
        let adp2 = match r2.candidates.first() {
            Some(c) => Some(run_adp(&pr2, c.lu, c.lg, Some(c.ls_frac))?),
            None => None,
        };
        resampled = Some((fd, e.clone(), r2, adp2));
    }
    if a.input.json {
        let mut v = serde_json::to_value(&l)?;
        v["entries"] = serde_json::to_value(&l.entries[..l.entries.len().min(a.top)])?;
        v["shift"] = serde_json::json!(shift);
        v["magic_k"] = serde_json::to_value(ofdm::MAGIC_K)?;
        if let Some((fd, e, r2, adp2)) = &resampled {
            v["resampled"] = serde_json::json!({
                "fd": fd,
                "entry": e,
                "find_ct": r2.candidates.first(),
                "adp": adp2,
                "br_change": adp2.as_ref().map(|r| kcalc::br_change(a.br, r.br)),
            });
        }
        writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
        return Ok(());
    }
    writeln!(
        out,
        "List of K: SR {} Hz, Br {} Bd, Shift {}: {} considered, {} odd LU removed, {} \
         implausible removed, {} left",
        pr.sr,
        a.br,
        shift.map_or("-".into(), |s| format!("{s:.5} Hz")),
        l.considered,
        l.removed_odd,
        l.removed_implausible,
        l.entries.len()
    )?;
    writeln!(
        out,
        "  #   SRnew (Fd)      LS     LU     LG     K              dev     Magic K"
    )?;
    for (i, e) in l.entries.iter().take(a.top).enumerate() {
        writeln!(
            out,
            "{:>3}  {:<14.6}  {:<5}  {:<5}  {:<5}  {:<7.5} {:>6}  {:<6.3}  {}",
            i + 1,
            e.sr_new,
            e.ls,
            e.lu,
            e.lg,
            e.k,
            format!("{}/{}", e.k_frac.0, e.k_frac.1),
            e.dev,
            e.magic.as_deref().unwrap_or("")
        )?;
    }
    if let Some((fd, e, r2, adp2)) = resampled {
        writeln!(
            out,
            "Resampled to Fd = LS·Br = {} · {} = {fd:.6} Hz (LU {}, LG {}):",
            e.ls, a.br, e.lu, e.lg
        )?;
        match r2.candidates.first() {
            Some(c) => writeln!(
                out,
                "  Find CT: LU {} LG {} LS {} (Am {:.3}){}",
                c.lu,
                c.lg,
                c.ls,
                c.am,
                if (c.lu, c.lg) == (e.lu, e.lg) {
                    " — matches"
                } else {
                    " — DIFFERS"
                }
            )?,
            None => writeln!(out, "  Find CT: no triangle")?,
        }
        if let Some(r) = adp2 {
            writeln!(
                out,
                "  ADP: Br {:.6} Bd, change {:.2e} ({:.5} %), channels {}, offset {:+.4} Hz",
                r.br,
                kcalc::br_change(a.br, r.br),
                kcalc::br_change(a.br, r.br) * 100.0,
                r.channels,
                r.offset_hz
            )?;
        }
    }
    Ok(())
}

fn calc(a: &CalcArgs, out: &mut impl Write) -> Result<()> {
    if a.br.is_none() && a.k.is_none() {
        bail!("give --br or --k");
    }
    let v = kcalc::lu_lg_pairs(a.shift, a.br, a.k, a.n);
    if a.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
        return Ok(());
    }
    writeln!(
        out,
        "  LU     LG          Fd             LS          K         "
    )?;
    for p in &v {
        writeln!(
            out,
            "  {:<5}  {:<10.4}  {:<13.5}  {:<10.4}  {:<8.5}  {}{}",
            p.lu,
            p.lg,
            p.fd,
            p.ls,
            p.k,
            if p.fractional {
                "fractional LG"
            } else {
                "integer"
            },
            p.magic
                .as_deref()
                .map(|m| format!("  ← {m}"))
                .unwrap_or_default()
        )?;
    }
    if v.iter().any(|p| p.extended) {
        writeln!(
            out,
            "(no integer LG for LU in N…3N: the range was extended to 4N)"
        )?;
    }
    Ok(())
}

/// Reference of `ofdm channels --auto` / `--blind-auto` / `--sync` (O-33 / O-36 / O-42):
/// ADP's offset and its bound (3× its k = 2 uncertainty, at least 5 % of the spacing) when ADP
/// ran, else — or with `--reference offset` — the given --offset ± 5 % of the spacing. The
/// correction takes the alias nearest it and is refused when the result lies beyond the bound.
/// Returns (reference, bound, ADP's).
fn auto_reference(
    given: Option<f64>,
    adp: Option<&ofdm::OfdmAdpResult>,
    shift: f64,
    use_offset: bool,
) -> Result<(f64, f64, bool)> {
    if use_offset {
        let Some(g) = given else {
            bail!("--reference offset needs --offset");
        };
        return Ok((g, alias_bound(0.0, shift), false));
    }
    Ok(match adp {
        Some(r) => (r.offset_hz, alias_bound(r.offset_unc_hz, shift), true),
        None => (given.unwrap_or(0.0), alias_bound(0.0, shift), false),
    })
}

fn channels(a: &ChannelsArgs, out: &mut impl Write) -> Result<()> {
    if let Some(path) = &a.matrix {
        crate::guard_output(path, &a.input.file)?;
    }
    let (_, _, pr, info) = a.input.load_with_params()?;
    let (lu, lg, ls_given, note) = lu_lg_or_find_ct(a.lu, a.lg, a.ls, info, &pr)?;
    if let Some(n) = &note
        && !a.input.json
        && a.input.out_format != TableFormat::Csv
    {
        writeln!(out, "{n}")?;
    } else if let Some(n) = &note {
        eprintln!("{n}");
    }
    let need_adp = a.timing.is_none() || a.offset.is_none() || a.ls.is_none();
    let adp = if need_adp {
        Some(run_adp_k(&pr, lu, lg, ls_given, a.assume_k)?)
    } else {
        None
    };
    let ls =
        a.ls.or(adp.as_ref().map(|r| r.ls))
            .unwrap_or((lu + lg) as f64);
    let timing = a
        .timing
        .or(adp.as_ref().map(|r| r.timing))
        .unwrap_or(lg as f64);
    let mut cp = ofdm::ChannelParams::new(lu, lg, ls, timing);
    cp.lu_frac = adp.as_ref().map(|r| r.lu_frac);
    cp.band = pr.band;
    cp.offset_hz = a
        .offset
        .or(adp.as_ref().map(|r| r.offset_hz))
        .unwrap_or(0.0);
    // The known rotation per symbol (ADP lattice) applies only to ADP's own offset.
    if a.offset.is_none() {
        cp.symbol_rotation = adp.as_ref().and_then(|r| r.symbol_rotation);
    }
    if let Some(b) = a.backoff {
        cp.backoff = b;
    }
    cp.max_symbols = a.symbols;
    let mut ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &sa_dsp::no_progress)
        .map_err(|e| op_error("channels", e))?;
    // O-36 --auto / O-42 --blind-auto / O-33 --sync: the correction starts from the offset in
    // use (the given --offset, else ADP's). The rotation it measures is known only modulo
    // Br/N: the alias nearest the reference is taken and a result beyond its bound refused
    // (`auto_reference`). From a given --offset off ADP's (beyond the bound) the channels, pilots
    // and pilot model may be wrong (and a fit on them may leave an LS error): --auto and
    // --blind-auto analyse again at ADP's offset first, as the Channels tab's Auto does.
    let (reference, bound, from_adp) = auto_reference(
        a.offset,
        adp.as_ref(),
        ch.shift,
        a.reference.as_deref() == Some("offset"),
    )?;
    let mut restarted_from = None;
    if (a.auto || a.blind_auto)
        && let Some(r) = adp.as_ref().filter(|_| from_adp)
        && (cp.offset_hz - reference).abs() > bound
    {
        let given = cp.offset_hz;
        if !a.input.json {
            writeln!(
                out,
                "{}: the offset {given:+.4} Hz is {:+.2} Hz off ADP's {reference:+.4} Hz: analysed \
                 again at ADP's offset",
                if a.auto { "auto" } else { "blind auto" },
                given - reference
            )?;
        }
        cp.offset_hz = r.offset_hz;
        cp.ls = r.ls;
        cp.symbol_rotation = r.symbol_rotation;
        cp.rotation = 0.0;
        ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &sa_dsp::no_progress)
            .map_err(|e| op_error("channels", e))?;
        restarted_from = Some(given);
    }
    let mut auto_report = serde_json::Value::Null;
    if a.auto {
        match ch.auto_correct_near(Some(reference)) {
            Some(s) => {
                let before = cp.offset_hz;
                let moved = s.offset_hz - before;
                let accept = (s.offset_hz - reference).abs() <= bound;
                if !a.input.json {
                    if let Some(w) = &s.warning {
                        writeln!(out, "warning: auto: {w}")?;
                    }
                    if accept {
                        writeln!(
                            out,
                            "auto: frequency correction {moved:+.4} Hz ({before:+.4} → {:+.4} \
                             Hz), LS {:.4}",
                            s.offset_hz, s.ls
                        )?;
                    } else {
                        writeln!(
                            out,
                            "warning: auto: correction {moved:+.4} Hz refused — the result \
                             {:+.4} Hz lies beyond ±{bound:.4} Hz of {} {reference:+.4} Hz (the \
                             pilot / service-symbol rotation is known only modulo Br/N, so this \
                             is likely an alias); kept {before:+.4} Hz",
                            s.offset_hz,
                            if from_adp {
                                format!(
                                    "ADP's offset ({} k = 2)",
                                    pm(adp.as_ref().map_or(f64::NAN, |r| r.offset_unc_hz), 4)
                                )
                            } else {
                                "the given --offset".to_string()
                            }
                        )?;
                    }
                }
                auto_report = serde_json::json!({
                    "applied": accept, "offset_before_hz": before,
                    "offset_suggested_hz": s.offset_hz, "bound_hz": bound,
                    "reference_hz": reference, "restarted_from_hz": restarted_from,
                    "ls": s.ls, "warning": s.warning,
                });
                if accept {
                    cp.offset_hz = s.offset_hz;
                    cp.ls = s.ls;
                    ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &sa_dsp::no_progress)
                        .map_err(|e| op_error("channels", e))?;
                }
            }
            None => {
                if !a.input.json {
                    writeln!(
                        out,
                        "auto: no pilots or service symbols to correct from; offset unchanged"
                    )?;
                }
                auto_report = serde_json::json!({
                    "applied": false, "reference_hz": reference, "bound_hz": bound,
                });
            }
        }
    }
    // O-42 --blind-auto: as --auto, from the data channels' M-th power.
    let mut blind_report = serde_json::Value::Null;
    if a.blind_auto {
        let evm_before = ch.evm_report(None);
        let mut bc = ch.blind_correct();
        // The blind pull-in (about ±Br/(18·M)) is far narrower than the alias bound: no lock
        // (or a result beyond the bound) from an offset beyond the pull-in of ADP's → analyse
        // again at ADP's offset and try once more (as the Channels tab's Auto (blind)); when
        // that fails too, the given offset and its analysis stay (nothing applied).
        let mut retried_at = None;
        if bc
            .as_ref()
            .is_none_or(|b| (b.sync.offset_hz - reference).abs() > bound)
            && let Some(r) = adp.as_ref().filter(|_| from_adp)
            && (cp.offset_hz - reference).abs() > ch.blind_pull_in_hz()
        {
            let given = cp.offset_hz;
            if !a.input.json {
                writeln!(
                    out,
                    "blind auto: no lock from the offset {given:+.4} Hz ({:+.2} Hz off ADP's \
                     {reference:+.4} Hz; the blind pull-in is narrower): analysed again at \
                     ADP's offset",
                    given - reference
                )?;
            }
            let mut q = cp;
            q.offset_hz = r.offset_hz;
            q.ls = r.ls;
            q.symbol_rotation = r.symbol_rotation;
            q.rotation = 0.0;
            let ch2 = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &q, &sa_dsp::no_progress)
                .map_err(|e| op_error("channels", e))?;
            let bc2 = ch2.blind_correct();
            retried_at = Some(r.offset_hz);
            if bc2
                .as_ref()
                .is_some_and(|b| (b.sync.offset_hz - reference).abs() <= bound)
            {
                cp = q;
                ch = ch2;
                bc = bc2;
                restarted_from = restarted_from.or(Some(given));
            } else if !a.input.json {
                writeln!(
                    out,
                    "blind auto: no lock at ADP's offset either: kept {given:+.4} Hz"
                )?;
            }
        }
        match bc {
            Some(bs) => {
                let s = &bs.sync;
                let before = cp.offset_hz;
                let moved = s.offset_hz - before;
                let accept = (s.offset_hz - reference).abs() <= bound;
                if accept {
                    cp.offset_hz = s.offset_hz;
                    cp.ls = s.ls;
                    cp.rotation = s.rotation;
                    ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &sa_dsp::no_progress)
                        .map_err(|e| op_error("channels", e))?;
                }
                let evm_after = ch.evm_report(None);
                if !a.input.json {
                    if let Some(w) = &s.warning {
                        writeln!(out, "warning: blind auto: {w}")?;
                    }
                    if accept {
                        writeln!(
                            out,
                            "blind auto (M = {}, {} channels, blocks of {} symbols, coherence \
                             {:.2}): frequency correction {moved:+.4} Hz ({before:+.4} → {:+.4} \
                             Hz), LS {:.4}",
                            bs.m, bs.channels, bs.block, bs.coherence, s.offset_hz, s.ls
                        )?;
                        if let (Some(e0), Some(e1)) = (&evm_before, &evm_after) {
                            writeln!(
                                out,
                                "EVM of the absolute constellations (whole record, {}): {:.1} dB \
                                 → {:.1} dB",
                                e1.reference.label(),
                                e0.static_db,
                                e1.static_db
                            )?;
                        }
                    } else {
                        writeln!(
                            out,
                            "warning: blind auto: correction {moved:+.4} Hz refused — the \
                             result {:+.4} Hz lies beyond ±{bound:.4} Hz of {reference:+.4} Hz \
                             (the M-th power's rotation is ambiguous beyond Br/(4M), so this is \
                             likely an alias); kept {before:+.4} Hz",
                            s.offset_hz
                        )?;
                    }
                }
                blind_report = serde_json::json!({
                    "applied": accept, "m": bs.m, "channels": bs.channels, "block": bs.block,
                    "coherence": bs.coherence, "offset_before_hz": before,
                    "offset_suggested_hz": s.offset_hz, "bound_hz": bound,
                    "reference_hz": reference, "restarted_from_hz": restarted_from,
                    "ls": s.ls,
                    "rotation": s.rotation, "warning": s.warning,
                    "evm_before_db": evm_before.as_ref().map(|e| e.static_db),
                    "evm_after_db": evm_after.as_ref().map(|e| e.static_db),
                });
                if let Some(x) = retried_at.filter(|_| !accept) {
                    blind_report["retried_at_hz"] = serde_json::json!(x);
                }
            }
            None => {
                if !a.input.json {
                    writeln!(
                        out,
                        "blind auto: the data channels' M-th power is not coherent: no \
                         identified PSK / QAM, too noisy, or the residual offset too large \
                         (about ±Br/(18·M) for QPSK / 16-QAM, ±Br/(28·M) for 64-QAM: run \
                         Find CT / ADP or correct the offset coarsely first); offset unchanged"
                    )?;
                }
                blind_report = serde_json::json!({
                    "applied": false, "reference_hz": reference, "bound_hz": bound,
                });
                if let Some(x) = retried_at {
                    blind_report["retried_at_hz"] = serde_json::json!(x);
                }
            }
        }
    }
    // A refused / impossible correction after a restart still says where it started.
    if let Some(g) = restarted_from {
        for r in [&mut auto_report, &mut blind_report] {
            if let Some(m) = r.as_object_mut() {
                m.insert("restarted_from_hz".into(), serde_json::json!(g));
            }
        }
    }
    // O-33 --sync BIN: Sync to pilot of one bin, guarded as --auto.
    let mut sync_report = serde_json::Value::Null;
    if let Some(b) = a.sync {
        let src = ch.sync_source(b);
        // A coherent tone off the channels (a preamble tone, a neighbour transmission) may lie
        // anywhere: its own rotation, not guarded.
        let off_grid = matches!(src, SyncSource::Tone(_));
        let (used, blind, r) = match src {
            SyncSource::Blind => (b, true, ch.blind_sync_channel(b).map(|s| s.sync)),
            SyncSource::NearestPilot { pilot } => {
                (pilot, false, ch.sync_to_pilot_near(pilot, Some(reference)))
            }
            SyncSource::Tone(x) => (x, false, ch.sync_to_tone(x)),
            SyncSource::Pilot(x) => (x, false, ch.sync_to_pilot_near(x, Some(reference))),
        };
        let before = cp.offset_hz;
        match r {
            Some(s) => {
                let beyond = (s.offset_hz - reference).abs() > bound;
                let accept = off_grid || !beyond;
                if off_grid && beyond && !a.input.json {
                    writeln!(
                        out,
                        "sync: bin {used} is {:+.2} Hz off the reference {reference:+.4} Hz: this \
                         tone is not on the channels' grid",
                        s.offset_hz - reference
                    )?;
                }
                let moved = s.offset_hz - before;
                if !a.input.json {
                    if used != b {
                        writeln!(
                            out,
                            "sync: bin {b} is a data channel: synced to the pilot in bin {used}"
                        )?;
                    }
                    if let Some(w) = &s.warning {
                        writeln!(out, "warning: sync: {w}")?;
                    }
                    if accept {
                        writeln!(
                            out,
                            "sync{}: frequency correction {moved:+.4} Hz ({before:+.4} → {:+.4} Hz)",
                            if blind { " (blind)" } else { "" },
                            s.offset_hz
                        )?;
                    } else {
                        writeln!(
                            out,
                            "warning: sync: correction {moved:+.4} Hz refused — the result {:+.4} \
                             Hz lies beyond ±{bound:.4} Hz of {reference:+.4} Hz (likely an \
                             alias); kept {before:+.4} Hz",
                            s.offset_hz
                        )?;
                    }
                }
                sync_report = serde_json::json!({
                    "bin": b, "synced_bin": used, "blind": blind, "applied": accept,
                    "off_grid": off_grid,
                    "offset_before_hz": before, "offset_suggested_hz": s.offset_hz,
                    "bound_hz": bound, "reference_hz": reference, "warning": s.warning,
                });
                if accept {
                    cp.offset_hz = s.offset_hz;
                    cp.rotation = s.rotation;
                    ch = ofdm::analyze_channels(&pr.z, pr.sr, pr.real, &cp, &sa_dsp::no_progress)
                        .map_err(|e| op_error("channels", e))?;
                }
            }
            None => {
                let c = ch.bin_coherence(used);
                if !a.input.json {
                    if blind {
                        writeln!(
                            out,
                            "sync (blind): the channel's M-th power is not coherent; offset \
                             unchanged"
                        )?;
                    } else if let Some(c) = c {
                        writeln!(
                            out,
                            "sync: bin {used} is not coherent (peak coherence {c:.2} < {:.2}): not \
                             a pilot or a tone; offset unchanged",
                            pilot_sync_threshold(ch.channel(used).len())
                        )?;
                    } else {
                        writeln!(
                            out,
                            "sync: bin {used} has no analysed values (outside the stored bins \
                             {}…{}); offset unchanged",
                            ch.bin_lo,
                            ch.bin_lo + ch.nbins as i64 - 1
                        )?;
                    }
                }
                sync_report = serde_json::json!({
                    "bin": b, "synced_bin": used, "blind": blind, "applied": false,
                    "coherence": c,
                });
            }
        }
    }
    let evm = a.equalised.then(|| ch.evm_report(None)).flatten();
    if let Some(path) = &a.matrix {
        let m = ch.matrix(MatrixKind::Amplitude);
        let mut s = String::new();
        for j in 0..ch.nbins {
            let row: Vec<String> = m[j * ch.nsym..(j + 1) * ch.nsym]
                .iter()
                .map(|v| format!("{v:.2}"))
                .collect();
            s.push_str(&format!("{},{}\n", ch.bin_lo + j as i64, row.join(",")));
        }
        std::fs::write(path, s)?;
    }
    let pts = a.bin.map(|b| {
        if a.equalised && !a.relative {
            ch.equalised_constellation(b, a.each, a.start_plus, None)
        } else {
            ch.constellation(b, a.relative, a.each, a.start_plus, None)
        }
    });
    let spec = a.symbol.map(|k| {
        let k = k.min(ch.nsym - 1);
        (k, ofdm::channels::symbol_spectrum_shown(&pr.z, &ch, k))
    });
    if a.input.out_format == TableFormat::Csv {
        return print_csv(out, &export::channels_table(&ch));
    }
    if a.input.json {
        let mut v = serde_json::to_value(&ch)?;
        if let Some(p) = &pts {
            v["constellation"] = serde_json::json!({
                "bin": a.bin,
                "relative": a.relative,
                "equalised": a.equalised && !a.relative,
                "clusters": angle_clusters(p),
                "points": p.iter().take(2000).map(|z| [z.re, z.im]).collect::<Vec<_>>(),
            });
        }
        if let Some((k, sp)) = &spec {
            let (bins, db) = spectrum_rows(&ch, sp);
            v["symbol_spectrum"] = serde_json::json!({
                "symbol": k,
                "own_grid": sp.own_grid,
                "offset_hz": sp.own_grid.map_or(cp.offset_hz, |g| g.offset_hz),
                "bins": bins,
                "db": db,
            });
        }
        v["dominant_modulation"] = serde_json::to_value(ch.dominant_modulation())?;
        v["pilot_track"] = serde_json::to_value(pilot_track_report(&ch, cp.offset_hz))?;
        if a.auto {
            v["auto"] = auto_report;
        }
        if a.blind_auto {
            v["blind_auto"] = blind_report;
        }
        if a.sync.is_some() {
            v["sync"] = sync_report;
        }
        if a.equalised {
            v["evm"] = serde_json::to_value(&evm)?;
            if let Some(pc) = ch.pilot_channel() {
                v["pilot_channel"] = serde_json::json!({ "half": pc.half, "loo_db": pc.loo_db });
            }
        }
        if let Some(h) = ch.dominant_modulation().and_then(|m| m.hint()) {
            v["hint"] = serde_json::json!(h);
        }
        if let Some(r) = &adp {
            v["reliable"] = serde_json::json!(r.reliable);
            v["reliability"] = serde_json::to_value(r.reliability)?;
            v["am"] = serde_json::json!(r.am);
        }
        writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
        return Ok(());
    }
    if let Some(m) = adp.as_ref().and_then(|r| r.reliability.message(r.am)) {
        writeln!(out, "warning: {m}")?;
    }
    writeln!(
        out,
        "Channels: {} (bins {}…{}, spacing {:.4} Hz), {} symbols, offset {:+.4} Hz",
        ch.channel_bins.len(),
        ch.occupancy.first_bin,
        ch.occupancy.last_bin,
        ch.shift,
        ch.nsym,
        cp.offset_hz
    )?;
    writeln!(
        out,
        "Level {:.1} dB, floor {:.1} dB",
        ch.occupancy.level_db, ch.occupancy.floor_db
    )?;
    writeln!(
        out,
        "Model {}; pilots: {}; dominant modulation {}",
        ch.formation.describe(),
        pilots_text(&ch),
        modulation_text(&ch)
    )?;
    if let Some(h) = ch.dominant_modulation().and_then(|m| m.hint()) {
        writeln!(out, "hint: {h}")?;
    }
    for p in &ch.pilots {
        writeln!(
            out,
            "Pilot bin {} ({:.2} Hz): coherence {:.3}, {:+.1} dB",
            p.bin,
            p.bin as f64 * ch.shift + cp.offset_hz,
            p.coherence,
            p.boost_db
        )?;
    }
    if let Some(b) = ch.dc_carrier {
        writeln!(
            out,
            "DC carrier bin {} ({:.2} Hz): residual carrier at the centre, not a pilot",
            b,
            b as f64 * ch.shift + cp.offset_hz
        )?;
    }
    if let Some(s) = &ch.scattered {
        let bins: Vec<i64> = s.carriers.iter().map(|c| c.0).collect();
        let sets: Vec<String> = s.set_sizes().iter().map(|n| n.to_string()).collect();
        writeln!(
            out,
            "Scattered pilots: cycle {} symbols, {} carriers (bins {}…{}), sets per phase {} \
             (Each = {}, Start+ = phase shows a set as single points), coherence {:.2}",
            s.cycle,
            bins.len(),
            bins.iter().min().copied().unwrap_or(0),
            bins.iter().max().copied().unwrap_or(0),
            sets.join("/"),
            s.cycle,
            s.coherence
        )?;
        writeln!(out, "Scattered pilot pattern: {}", s.describe())?;
    }
    if let Some(t) = pilot_track_report(&ch, cp.offset_hz) {
        writeln!(
            out,
            "Offset by the pilots: {:+.4} Hz (mean{}); over the record {:+.3}…{:+.3} Hz (blocks of \
             {} symbols), first block {:+.3} Hz, last {:+.3} Hz",
            t.mean_hz,
            if t.rotation_known {
                ""
            } else {
                ", set to the ADP offset: the grid rotation is not known"
            },
            t.min_hz,
            t.max_hz,
            t.block,
            t.first_hz,
            t.last_hz
        )?;
    }
    if let Some((n, s)) = ch.service {
        writeln!(out, "Service symbols: Each = {n}, Start+ = {s}")?;
    }
    writeln!(
        out,
        "  bin    Hz          level dB  modulation   A2    A4    A8    R4"
    )?;
    for m in &ch.modulation {
        writeln!(
            out,
            "  {:<5}  {:<10.2}  {:>+7.1}   {:<11}  {:.2}  {:.2}  {:.2}  {:.2}",
            m.bin,
            m.bin as f64 * ch.shift + cp.offset_hz,
            m.level_db,
            m.modulation.label(),
            m.abs_coh[1],
            m.abs_coh[2],
            m.abs_coh[3],
            m.rel_coh[2]
        )?;
    }
    if a.equalised {
        match &evm {
            Some(e) => writeln!(
                out,
                "EVM (whole record, {} data channels, {}): static {:.1} dB, equalised {:.1} dB",
                e.channels,
                e.reference.label(),
                e.static_db,
                e.equalised_db
            )?,
            None => writeln!(out, "EVM: no data channel with an identified constellation")?,
        }
        if let Some(pc) = ch.pilot_channel() {
            writeln!(
                out,
                "Equalised with the scattered pilots' channel estimate (O-43): pilot values \
                 averaged over ±{} symbols, leave-one-out error {:.1} dB",
                pc.half, pc.loo_db
            )?;
        }
    }
    if let (Some(b), Some(p)) = (a.bin, pts) {
        writeln!(
            out,
            "Constellation bin {b} ({}): {} points, {} clusters",
            if a.relative {
                "relative"
            } else if a.equalised {
                "absolute, equalised"
            } else {
                "absolute"
            },
            p.len(),
            angle_clusters(&p)
        )?;
    }
    if let Some((k, sp)) = &spec {
        match sp.own_grid {
            None => writeln!(
                out,
                "Spectrum of symbol {k}: on the channel grid (shift {:+.4} Hz)",
                cp.offset_hz
            )?,
            Some(g) => writeln!(
                out,
                "Spectrum of symbol {k}: on its own grid, shift {:+.4} Hz ({:+.2} Hz off the \
                 channels, CP coherence {:.2}, its CP {:+.1} samples from the analysis \
                 timing): its tones lie between the channel bins",
                g.offset_hz, g.delta_hz, g.coherence, g.timing_shift
            )?,
        }
        let off = sp.own_grid.map_or(cp.offset_hz, |g| g.offset_hz);
        writeln!(out, "  bin    Hz          dB")?;
        let (bins, db) = spectrum_rows(&ch, sp);
        for (b, d) in bins.iter().zip(db) {
            writeln!(
                out,
                "  {:<5}  {:<10.2}  {:>+6.1}",
                b,
                *b as f64 * ch.shift + off,
                d
            )?;
        }
    }
    Ok(())
}

/// The analysed bins of a shown symbol spectrum and their levels in dB re the strongest of
/// them (the Channels tab's bars).
fn spectrum_rows(
    ch: &ofdm::ChannelAnalysis,
    sp: &ofdm::channels::ShownSpectrum,
) -> (Vec<i64>, Vec<f32>) {
    let half = (ch.params.lu / 2) as i64;
    let bins: Vec<i64> = (ch.bin_lo..ch.bin_lo + ch.nbins as i64).collect();
    let raw: Vec<f32> = bins.iter().map(|&b| sp.db[(b + half) as usize]).collect();
    let top = raw.iter().copied().fold(f32::MIN, f32::max);
    (bins, raw.iter().map(|v| v - top).collect())
}

/// The pilot structure in words: continuous (fixed) pilots, scattered pilots, service symbols.
fn pilots_text(ch: &ofdm::ChannelAnalysis) -> String {
    let mut parts = Vec::new();
    if !ch.pilots.is_empty() {
        let b: Vec<String> = ch.pilots.iter().map(|p| p.bin.to_string()).collect();
        parts.push(format!("fixed on bin {}", b.join(", ")));
    }
    if let Some(s) = &ch.scattered {
        parts.push(format!(
            "scattered on {} carriers, cycle {} symbols",
            s.carriers.len(),
            s.cycle
        ));
    }
    if let Some((n, s)) = ch.service {
        parts.push(format!("service symbols (Each {n}, Start+ {s})"));
    }
    if parts.is_empty() {
        ch.model.describe().to_string()
    } else {
        parts.join("; ")
    }
}

/// The dominant modulation; "(coherent, against the pilots)" when most of its channels were
/// judged on the values with the pilot phase tracking removed (O-36).
fn modulation_text(ch: &ofdm::ChannelAnalysis) -> String {
    match ch.dominant_modulation() {
        Some(m) => {
            use ofdm::channels::ChannelMod::{Bpsk, Psk8, Qam, Qpsk};
            let of_m: Vec<_> = ch.modulation.iter().filter(|c| c.modulation == m).collect();
            let tracked = of_m.iter().filter(|c| c.tracked).count();
            let coherent = matches!(m, Bpsk | Qpsk | Psk8 | Qam);
            if coherent && !of_m.is_empty() && 2 * tracked > of_m.len() {
                let name = if m == Qpsk { "QPSK" } else { m.label() };
                format!("{name} (coherent, against the pilots)")
            } else {
                m.label().to_string()
            }
        }
        None => "?".to_string(),
    }
}

/// The pilot frequency track with the virtual shift `offset` added (absolute offsets). With
/// the grid rotation unknown (the values then hold an unknown m·K·Br) the track is anchored
/// at `offset`: its mean is `offset`, the blocks keep their differences from the mean.
fn pilot_track_report(
    ch: &ofdm::ChannelAnalysis,
    offset: f64,
) -> Option<ofdm::channels::PilotFrequencyTrack> {
    let mut t = ch.pilot_frequency_track()?;
    let add = if t.rotation_known {
        offset
    } else {
        offset - t.mean_hz
    };
    t.mean_hz += add;
    t.min_hz += add;
    t.max_hz += add;
    t.first_hz += add;
    t.last_hz += add;
    for b in &mut t.blocks {
        b.1 += add;
    }
    Some(t)
}

fn pseudo(a: &PseudoArgs, out: &mut impl Write) -> Result<()> {
    let doc = load_doc(&a.input.file, &a.input.raw, a.input.channel)?;
    let sig = doc.signal;
    let sel = cli_selection(sig.info.sample_rate, a.input.time, a.input.freq);
    let r = ofdm::pseudo_ofdm(
        &sig,
        &sel,
        &ofdm::pseudo::PseudoParams {
            min_spacing: a.min_spacing,
            max_spacing: a.max_spacing,
            min_br: a.min_br,
            max_br: a.max_br,
        },
        &sa_dsp::no_progress,
    )
    .map_err(|e| op_error("pseudo-OFDM", e))?;
    if a.input.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&r)?)?;
        return Ok(());
    }
    writeln!(
        out,
        "Spacing dF {:.4} Hz, Br {}, band {:.1}…{:.1} Hz (BW {:.1} Hz)",
        r.spacing_hz,
        r.br.map_or("-".into(), |b| format!("{b:.4} Bd")),
        r.band.0,
        r.band.1,
        r.bandwidth_hz
    )?;
    writeln!(
        out,
        "Channels: counted {} ({:.2}…{:.2} Hz); N = (BW − 2·Br)/dF + 1 = {}",
        r.channels_counted,
        r.tones_hz.0,
        r.tones_hz.1,
        match (r.channels_n, r.channels_formula) {
            (Some(n), Some(f)) => format!("{n} ({f:.2})"),
            (None, Some(f)) => format!("none ({f:.2} < 1)"),
            _ => "- (no Br)".into(),
        }
    )?;
    writeln!(
        out,
        "Quality: comb contrast {:.1} dB — {}",
        r.contrast_db,
        if r.plausible {
            "plausible pseudo-OFDM"
        } else {
            "WEAK / IMPLAUSIBLE"
        }
    )?;
    for w in &r.warnings {
        writeln!(out, "warning: {w}")?;
    }
    Ok(())
}

/// OFDM arguments of `sa gen ofdm` / `sa gen pseudo-ofdm`.
#[derive(Debug, Args)]
pub struct OfdmGenArgs {
    /// OFDM preset: windrm, mil39, cis12, drm, test2 (§14 synthetic equivalents) or custom.
    #[arg(long, default_value = "test2")]
    preset: String,
    /// Output at the preset's formation rate Fd instead of --sr.
    #[arg(long)]
    at_fd: bool,
    /// Channels (overrides the preset).
    #[arg(long)]
    channels: Option<usize>,
    /// Useful length LU at Fd.
    #[arg(long)]
    lu: Option<usize>,
    /// Guard interval LG at Fd.
    #[arg(long)]
    lg: Option<usize>,
    /// Formation rate Fd, Hz.
    #[arg(long)]
    fd: Option<f64>,
    /// FFT bin of the first channel.
    #[arg(long, allow_negative_numbers = true)]
    first_bin: Option<i64>,
    /// Channel modulation: bpsk, qpsk, psk8, qam16, dbpsk, dqpsk, pi4dqpsk.
    #[arg(long)]
    modulation: Option<String>,
    /// Pilot channels (0-based), comma separated ("" = none).
    #[arg(long)]
    pilots: Option<String>,
    /// Pilot amplitude relative to the data channels.
    #[arg(long)]
    pilot_boost: Option<f64>,
    /// A service symbol every N symbols (0 = none).
    #[arg(long)]
    sync_every: Option<usize>,
    /// Frequency offset of the whole signal, Hz.
    #[arg(long, allow_negative_numbers = true, default_value_t = 0.0)]
    offset: f64,
    /// Pseudo-OFDM: number of tones; multitone: number of grid positions N.
    #[arg(long, default_value_t = 64)]
    tones: usize,
    /// Multitone: tones on per symbol, K (fixed) or A:B (random in A…B).
    #[arg(long, default_value = "6:9")]
    active: String,
    /// Multitone: on/off keying, rect or smooth.
    #[arg(long, default_value = "rect")]
    keying: String,
}

/// `--active K` or `--active A:B`.
fn parse_active(s: &str) -> Result<(usize, usize)> {
    let n = |v: &str| {
        v.trim()
            .parse::<usize>()
            .map_err(|_| anyhow::anyhow!("--active: expected K or A:B, got '{s}'"))
    };
    Ok(match s.split_once(':') {
        Some((a, b)) => (n(a)?, n(b)?),
        None => {
            let k = n(s)?;
            (k, k)
        }
    })
}

impl OfdmGenArgs {
    /// The OFDM part of the generator settings ([`sa_gen::OfdmSpec`]).
    pub fn spec(&self) -> Result<OfdmSpec> {
        let preset = OfdmPreset::parse(&self.preset).ok_or_else(|| {
            anyhow::anyhow!(
                "unknown OFDM preset '{}' (windrm, mil39, cis12, drm, test2)",
                self.preset.to_ascii_lowercase().replace(['-', '_'], "")
            )
        })?;
        let modulation = match &self.modulation {
            Some(m) => Some(
                OfdmModulation::parse(m)
                    .ok_or_else(|| anyhow::anyhow!("unknown modulation '{m}'"))?,
            ),
            None => None,
        };
        let pilots = match &self.pilots {
            Some(s) => Some(sa_gen::spec::parse_list(s).map_err(anyhow::Error::msg)?),
            None => None,
        };
        Ok(OfdmSpec {
            preset,
            at_fd: self.at_fd,
            channels: self.channels,
            lu: self.lu,
            lg: self.lg,
            fd: self.fd,
            first_bin: self.first_bin,
            modulation,
            pilots,
            pilot_boost: self.pilot_boost,
            sync_every: self.sync_every,
            offset: self.offset,
            tones: self.tones,
            active: parse_active(&self.active)?,
            keying: sa_gen::ToneKeying::parse(&self.keying).ok_or_else(|| {
                anyhow::anyhow!("--keying: unknown '{}' (rect, smooth)", self.keying)
            })?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_fraction, pm};
    use crate::tests_support::run;

    #[test]
    fn plus_minus_and_fraction() {
        assert_eq!(pm(0.12345, 4), "± 0.1235");
        assert_eq!(pm(f64::NAN, 4), "± n/a");
        assert_eq!(parse_fraction("17/64"), Ok((17, 64)));
        assert!(parse_fraction("0/64").is_err());
        assert!(parse_fraction("17").is_err());
    }

    /// O-36 `channels --auto`: the bound on the correction (3× the offset's k = 2
    /// uncertainty, at least 5 % of the spacing).
    #[test]
    fn auto_correction_bound() {
        assert!((super::alias_bound(1.3275, 86.1328) - 4.3066).abs() < 1e-3);
        assert!((super::alias_bound(2.0, 86.1328) - 6.0).abs() < 1e-12);
        assert!((super::alias_bound(0.0, -50.0) - 2.5).abs() < 1e-12);
    }

    /// O-42: `channels --blind-auto --equalised` on a 16-QAM OFDM without pilots (test2
    /// geometry, SR ≠ Fd, a residual offset beyond ADP's given as --offset): the correction is
    /// applied and the EVM reported, before / after and equalised; `--auto` on the same file
    /// still has nothing to correct from.
    #[test]
    fn channels_blind_auto_and_equalised() {
        let dir = std::env::temp_dir().join(format!("sa_o42_cli_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let g = dir.join("q.wav");
        let gs = g.to_str().unwrap();
        #[rustfmt::skip]
        run(&[
            "gen", "ofdm", "--preset", "test2", "--modulation", "qam16", "--sr", "8000",
            "--dur", "10", "--amp", "0.3", "--offset", "3.3", "--snr", "35", "--format", "f32",
            "-o", gs,
        ])
        .unwrap();
        let o = run(&["ofdm", "adp", gs, "--lu", "100", "--lg", "20", "--json"]).unwrap();
        let v: serde_json::Value = serde_json::from_str(&o).unwrap();
        let off = v["offset_hz"].as_f64().unwrap() + 0.03;
        let off = format!("{off}");
        #[rustfmt::skip]
        let base = ["ofdm", "channels", gs, "--lu", "100", "--lg", "20", "--offset", &off];
        let mut args = base.to_vec();
        args.extend(["--blind-auto", "--equalised", "--bin", "20"]);
        let o = run(&args).unwrap();
        assert!(o.contains("blind auto (M = 4"), "{o}");
        assert!(o.contains("EVM of the absolute constellations"), "{o}");
        assert!(o.contains("equalised"), "{o}");
        assert!(o.contains("absolute, equalised"), "{o}");
        args.push("--json");
        let o = run(&args).unwrap();
        let v: serde_json::Value = serde_json::from_str(&o).unwrap();
        let b = &v["blind_auto"];
        assert_eq!(b["applied"], true, "{o}");
        let (e0, e1) = (
            b["evm_before_db"].as_f64().unwrap(),
            b["evm_after_db"].as_f64().unwrap(),
        );
        assert!(e1 <= -28.0 && e1 < e0 - 3.0, "{e0} → {e1}");
        assert!(v["evm"]["equalised_db"].as_f64().unwrap() <= -28.0, "{o}");
        assert_eq!(v["evm"]["reference"], "Qam16");
        assert_eq!(v["constellation"]["equalised"], true);
        let mut args = base.to_vec();
        args.push("--auto");
        let o = run(&args).unwrap();
        assert!(o.contains("auto: no pilots or service symbols"), "{o}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// O-42 manual check on a real data-only HF OFDM record (GitHub #35), env-gated, the
    /// record stays outside the repository: `SA_TEST_HFDVL=<path> cargo test -p sa-cli --bins
    /// real_record_blind_auto -- --ignored --nocapture` (the data part, 14.5…25.2 s). Prints
    /// the blind Auto and the EVM; only checks that it runs.
    #[test]
    #[ignore]
    fn real_record_blind_auto_and_equalised() {
        let Ok(path) = std::env::var("SA_TEST_HFDVL") else {
            eprintln!("SA_TEST_HFDVL not set");
            return;
        };
        #[rustfmt::skip]
        let o = run(&[
            "ofdm", "channels", &path, "--t", "14.5:25.2", "--blind-auto", "--equalised",
        ])
        .unwrap();
        eprintln!("{o}");
    }

    /// O-10: `ofdm adp` / `channels` on a plain WAV (no OFDM parameters) without --lu/--lg
    /// run Find CT first and use its best candidate; `channels --auto` reports what it did.
    /// O-35: `ofdm pseudo` on noise is flagged.
    #[test]
    fn adp_without_lu_lg_and_pseudo_quality() {
        let dir = std::env::temp_dir().join(format!("sa_m6_cli_nolu_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let g = dir.join("g.wav");
        run(&[
            "gen",
            "ofdm",
            "--preset",
            "test2",
            "--sr",
            "6400",
            "--dur",
            "8",
            "--amp",
            "0.3",
            "--offset",
            "5",
            "--format",
            "f32",
            "-o",
            g.to_str().unwrap(),
        ])
        .unwrap();
        // The same samples without any Signals Analyzer metadata.
        let x = sa_io::WavFile::open(&g)
            .unwrap()
            .read(sa_io::ChannelSelection::Single(0))
            .unwrap();
        let f = dir.join("plain.wav");
        sa_io::write_wav_file(&f, &x, 6400.0, sa_io::WavSampleFormat::Float32).unwrap();
        let fs = f.to_str().unwrap();
        let o = run(&["ofdm", "adp", fs]).unwrap();
        assert!(
            o.contains("Find CT (no --lu/--lg given): LU 80 LG 16"),
            "{o}"
        );
        assert!(o.contains("Br 66.66"), "{o}");
        let o = run(&["ofdm", "adp", fs, "--json"]).unwrap();
        let v: serde_json::Value = serde_json::from_str(&o).unwrap();
        assert!((v["offset_hz"].as_f64().unwrap() - 5.0).abs() < 0.2, "{o}");
        let o = run(&["ofdm", "channels", fs, "--auto"]).unwrap();
        assert!(o.contains("Find CT (no --lu/--lg given)"), "{o}");
        assert!(o.contains("auto:"), "{o}");
        let o = run(&["ofdm", "channels", fs, "--auto", "--json"]).unwrap();
        let v: serde_json::Value = serde_json::from_str(&o).unwrap();
        assert!(v["auto"].is_object(), "{o}");
        // Noise: no triangle worth a result, and pseudo-OFDM says it is implausible.
        let n = dir.join("noise.wav");
        sa_io::write_wav_file(
            &n,
            &sa_gen::white_noise(6400 * 6, 0.1, false, 3),
            6400.0,
            sa_io::WavSampleFormat::Float32,
        )
        .unwrap();
        let o = run(&["ofdm", "pseudo", n.to_str().unwrap(), "--f", "300:2800"]);
        // Noise: either a comb flagged weak, or no comb at all — never a plausible result.
        match o {
            Ok(o) => {
                assert!(o.contains("WEAK / IMPLAUSIBLE"), "{o}");
                assert!(o.contains("warning: weak comb"), "{o}");
            }
            Err(e) => assert!(e.to_string().contains("comb"), "{e:#}"),
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn gen_find_ct_adp_klist_channels() {
        let dir = std::env::temp_dir().join(format!("sa_m6_cli_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("t2.wav");
        let fs = f.to_str().unwrap();
        let o = run(&[
            "gen", "ofdm", "--preset", "test2", "--sr", "6400", "--dur", "8", "--amp", "0.3",
            "--offset", "5", "--format", "f32", "-o", fs,
        ])
        .unwrap();
        assert!(o.contains("Wrote"), "{o}");
        let o = run(&["ofdm", "find-ct", fs, "--json"]).unwrap();
        let v: serde_json::Value = serde_json::from_str(&o).unwrap();
        assert_eq!(v["candidates"][0]["lu"], 80);
        assert_eq!(v["candidates"][0]["lg"], 16);
        assert_eq!(v["stability"]["stable"], true);
        let o = run(&["ofdm", "find-ct", fs]).unwrap();
        assert!(o.contains("Stability of #1") && o.contains("1/5"), "{o}");
        let o = run(&["ofdm", "adp", fs, "--lu", "80", "--lg", "16", "--json"]).unwrap();
        let v: serde_json::Value = serde_json::from_str(&o).unwrap();
        assert_eq!(v["channels"], 30);
        assert!((v["br"].as_f64().unwrap() - 66.6667).abs() < 1e-3);
        assert!((v["offset_hz"].as_f64().unwrap() - 5.0).abs() < 0.2);
        let sh = dir.join("sh.wav");
        let o = run(&[
            "ofdm",
            "adp",
            fs,
            "--lu",
            "80",
            "--lg",
            "16",
            "--shift-out",
            sh.to_str().unwrap(),
        ])
        .unwrap();
        assert!(o.contains("Shift spectrum") || o.contains("Wrote"), "{o}");
        let o = run(&[
            "ofdm",
            "adp",
            sh.to_str().unwrap(),
            "--lu",
            "80",
            "--lg",
            "16",
            "--json",
        ])
        .unwrap();
        let v: serde_json::Value = serde_json::from_str(&o).unwrap();
        assert!(v["offset_hz"].as_f64().unwrap().abs() < 0.2, "{o}");
        let o = run(&[
            "ofdm",
            "channels",
            fs,
            "--lu",
            "80",
            "--lg",
            "16",
            "--bin",
            "10",
            "--relative",
            "--json",
        ])
        .unwrap();
        let v: serde_json::Value = serde_json::from_str(&o).unwrap();
        assert_eq!(v["constellation"]["clusters"], 4);
        assert_eq!(v["dominant_modulation"], "Pi4Dqpsk");
        let o = run(&["ofdm", "k-list", fs, "--br", "66.6666667", "--shift", "80"]).unwrap();
        assert!(o.contains("List of K"), "{o}");
        let o = run(&["ofdm", "calc", "--shift", "200", "--br", "120", "--n", "12"]).unwrap();
        assert!(o.contains("CIS-12"), "{o}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn windrm_resample_to_fd() {
        let dir = std::env::temp_dir().join(format!("sa_m6_cli_w_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("w.wav");
        let fs = f.to_str().unwrap();
        run(&[
            "gen", "ofdm", "--preset", "windrm", "--sr", "8000", "--dur", "15", "--format", "f32",
            "-o", fs,
        ])
        .unwrap();
        let o = run(&["ofdm", "find-ct", fs, "--json", "--top", "3"]).unwrap();
        let v: serde_json::Value = serde_json::from_str(&o).unwrap();
        let c = &v["candidates"][0];
        let (lu, lg, ls) = (
            c["lu"].to_string(),
            c["lg"].to_string(),
            c["ls"].to_string(),
        );
        let o = run(&[
            "ofdm", "adp", fs, "--lu", &lu, "--lg", &lg, "--ls", &ls, "--json",
        ])
        .unwrap();
        let v: serde_json::Value = serde_json::from_str(&o).unwrap();
        let br = v["br"].as_f64().unwrap();
        let shift = v["shift"].as_f64().unwrap();
        let out = dir.join("fd.wav");
        let o = run(&[
            "ofdm",
            "k-list",
            fs,
            "--br",
            &format!("{br}"),
            "--shift",
            &format!("{shift}"),
            "--resample",
            "1",
            "-o",
            out.to_str().unwrap(),
            "--json",
        ])
        .unwrap();
        let v: serde_json::Value = serde_json::from_str(&o).unwrap();
        assert!(
            v["entries"][0]["magic"]
                .as_str()
                .unwrap()
                .contains("WinDRM")
        );
        assert_eq!(v["resampled"]["find_ct"]["lu"], 172);
        assert_eq!(v["resampled"]["find_ct"]["lg"], 43);
        assert!(v["resampled"]["br_change"].as_f64().unwrap() < 5e-6);
        assert_eq!(v["resampled"]["adp"]["channels"], 51);
        assert!(out.exists());
        std::fs::remove_dir_all(&dir).ok();
    }
}
