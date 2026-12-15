//! `sa multitone` (T-25, GitHub #28 / #31): the multitone grid of a selection — symbol
//! length, orthogonal tone grid, activation matrix and statistics.

use std::io::Write;
use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::Args;
use sa_analysis::multitone::{self, MultitoneParams, MultitoneResult};

use crate::{RawArgs, SegArgs, cli_selection, guard_output, load_signal, op_error, parse_pair};

#[derive(Debug, Args)]
pub struct MultitoneArgs {
    /// Input file (WAV, or any file with --raw).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
    #[command(flatten)]
    seg: SegArgs,
    /// WAV channel to load (0 = L); ignored with --iq.
    #[arg(long, default_value_t = 0)]
    channel: u16,
    /// V markers: time interval A:B in seconds (default: the whole file).
    #[arg(long = "t", value_name = "A:B", value_parser = parse_pair, allow_hyphen_values = true)]
    time: Option<(f64, f64)>,
    /// H markers: frequency band LO:HI in Hz (default: the occupied band).
    #[arg(long = "f", value_name = "LO:HI", value_parser = parse_pair, allow_hyphen_values = true)]
    freq: Option<(f64, f64)>,
    /// Shortest symbol length searched, ms (default 2).
    #[arg(long = "t-min", value_name = "MS", conflicts_with_all = ["br_min", "br_max"])]
    t_min: Option<f64>,
    /// Longest symbol length searched, ms (default 200).
    #[arg(long = "t-max", value_name = "MS", conflicts_with_all = ["br_min", "br_max"])]
    t_max: Option<f64>,
    /// Lowest symbol rate searched, Bd (instead of --t-max).
    #[arg(long = "br-min", value_name = "BD")]
    br_min: Option<f64>,
    /// Highest symbol rate searched, Bd (instead of --t-min).
    #[arg(long = "br-max", value_name = "BD")]
    br_max: Option<f64>,
    /// Most symbols in the activation matrix.
    #[arg(long = "max-symbols", default_value_t = multitone::DEFAULT_MAX_SYMBOLS)]
    max_symbols: usize,
    /// Write the activation matrix as CSV (symbol, time, one column per grid position).
    #[arg(long, value_name = "FILE.csv")]
    matrix: Option<PathBuf>,
    /// With --matrix: write the levels (dB re the median on level) instead of on/off (1/0).
    #[arg(long, requires = "matrix")]
    levels: bool,
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
}

fn positive(v: Option<f64>, flag: &str) -> Result<Option<f64>> {
    match v {
        Some(x) if !(x.is_finite() && x > 0.0) => bail!("{flag} must be a positive number"),
        v => Ok(v),
    }
}

pub fn run(a: &MultitoneArgs, out: &mut impl Write) -> Result<()> {
    let mut p = MultitoneParams {
        max_symbols: a.max_symbols.max(1),
        ..MultitoneParams::default()
    };
    if let Some(v) = positive(a.t_min, "--t-min")? {
        p.t_min_s = v / 1e3;
    }
    if let Some(v) = positive(a.t_max, "--t-max")? {
        p.t_max_s = v / 1e3;
    }
    if let Some(v) = positive(a.br_max, "--br-max")? {
        p.t_min_s = 1.0 / v;
    }
    if let Some(v) = positive(a.br_min, "--br-min")? {
        p.t_max_s = 1.0 / v;
    }
    if p.t_max_s <= p.t_min_s {
        bail!("the symbol length range is empty (T min must be below T max)");
    }
    if let Some(m) = &a.matrix {
        guard_output(m, &a.file)?;
    }
    let raw = a.raw.with_segment(&a.seg);
    let sig = load_signal(&a.file, &raw, a.channel)?;
    let sr = sig.info.sample_rate;
    let sel = cli_selection(sr, a.time, a.freq);
    if a.time.is_some() && sel.time_clamped(sig.info.len).is_none() {
        bail!("the V interval (--t) is empty or outside the record");
    }
    let r = multitone::multitone(&sig, &sel, &p, &sa_dsp::no_progress)
        .map_err(|e| op_error("Multitone grid", e))?;
    if let Some(path) = &a.matrix {
        let t = multitone::matrix_table(&r, sr, a.levels);
        std::fs::write(path, t.to_csv())?;
    }
    if a.json {
        let mut v = serde_json::to_value(&r)?;
        v["verdict_text"] = r.verdict_text().into();
        v["sample_rate"] = sr.into();
        writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
        return Ok(());
    }
    print_text(out, &r, sr)
}

fn print_text(out: &mut impl Write, r: &MultitoneResult, sr: f64) -> Result<()> {
    writeln!(
        out,
        "Verdict: {} (confidence {:.2})",
        r.verdict_text(),
        r.confidence
    )?;
    writeln!(
        out,
        "Selection: {:.3}–{:.3} s, band {:.2}–{:.2} Hz{}",
        r.range.0 as f64 / sr,
        r.range.1 as f64 / sr,
        r.band.0,
        r.band.1,
        if r.band_auto { " (auto)" } else { "" }
    )?;
    for w in &r.warnings {
        writeln!(out, "  WARNING: {w}")?;
    }
    if r.br <= 0.0 {
        return Ok(());
    }
    writeln!(
        out,
        "T: {:.4} ms ({:.3} samples), Br {:.4} Bd",
        r.symbol_len_s * 1e3,
        r.symbol_len_samples,
        r.br
    )?;
    writeln!(
        out,
        "Grid: spacing {:.4} Hz, offset {:.3} Hz ({:.3} of the spacing); first symbol at {:.4} s",
        r.spacing_hz,
        r.grid_offset_hz,
        r.grid_offset_frac,
        r.first_symbol_sample / sr
    )?;
    if let Some((lo, hi)) = r.active_band {
        writeln!(
            out,
            "Tones: N {} grid positions in use, {:.2}–{:.2} Hz ({} positions in the span)",
            r.positions,
            lo,
            hi,
            r.columns()
        )?;
    } else {
        writeln!(out, "Tones: none on")?;
    }
    writeln!(
        out,
        "Symbols: {}; tones per symbol min {} / median {} / max {} / mean {:.2}{}",
        r.symbols,
        r.k_min,
        r.k_median,
        r.k_max,
        r.k_mean,
        r.k_constant
            .map(|k| format!(" — constant: {k}-of-{}", r.positions))
            .unwrap_or_else(|| " — variable".into())
    )?;
    writeln!(
        out,
        "Quality: contrast {:.1} dB, boundary gain {:.2}, concentration {:.2}, ambiguous cells {:.2} %, \
         cells off by the {} dB span {}",
        r.contrast_db,
        r.boundary_gain,
        r.concentration,
        100.0 * r.ambiguous_fraction,
        sa_analysis::multitone::ON_SPAN_DB,
        r.span_off_cells
    )?;
    writeln!(out, "Tones per symbol (histogram):")?;
    let top = r.histogram.iter().copied().max().unwrap_or(0).max(1);
    for (k, &n) in r.histogram.iter().enumerate() {
        if n > 0 {
            writeln!(out, "  {k:3}: {n:6}  {}", bar(n, top))?;
        }
    }
    writeln!(out, "Tone histogram (symbols each position is on):")?;
    let top = r.tone_counts.iter().copied().max().unwrap_or(0).max(1);
    let n = r.symbols.max(1) as f64;
    for (f, &c) in r.tone_freqs.iter().zip(&r.tone_counts) {
        writeln!(
            out,
            "  {f:10.2} Hz: {c:6} ({:5.1} %)  {}",
            100.0 * c as f64 / n,
            bar(c, top)
        )?;
    }
    Ok(())
}

fn bar(n: usize, top: usize) -> String {
    "#".repeat(((n as f64 / top as f64) * 40.0).round() as usize)
}
