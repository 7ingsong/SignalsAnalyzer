//! `sa classify` (K-3): the auto-classifier's report on a selection.

use std::io::Write;
use std::path::PathBuf;

use anyhow::Result;
use clap::Args;
use sa_analysis::classify::{self, ClassifyParams, ClassifyResult};

use crate::{RawArgs, SegArgs, cli_selection, load_signal, op_error, parse_pair};

#[derive(Debug, Args)]
pub struct ClassifyArgs {
    /// Input file (WAV, or any file with --raw).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
    #[command(flatten)]
    seg: SegArgs,
    /// WAV channel to load (0 = L); ignored with --iq.
    #[arg(long, default_value_t = 0)]
    channel: u16,
    /// V markers: time interval A:B in seconds. Default: the most active stretch of at most
    /// --max-segment seconds (silence and a steady-tone lead-in skipped).
    #[arg(long = "t", value_name = "A:B", value_parser = parse_pair, allow_hyphen_values = true)]
    time: Option<(f64, f64)>,
    /// H markers: frequency band LO:HI in Hz. Default: the occupied band of the strongest
    /// signal (averaged spectrum).
    #[arg(long = "f", value_name = "LO:HI", value_parser = parse_pair, allow_hyphen_values = true)]
    freq: Option<(f64, f64)>,
    /// Longest segment analysed, s (a longer --t is cut to its most active stretch).
    #[arg(long = "max-segment", value_name = "SECONDS", default_value_t = 30.0)]
    max_segment: f64,
    /// Print the full result as JSON (with the feature vector and the tools' summaries).
    #[arg(long)]
    json: bool,
}

pub fn run(a: &ClassifyArgs, out: &mut impl Write) -> Result<()> {
    if !(a.max_segment.is_finite() && a.max_segment > 0.0) {
        anyhow::bail!("--max-segment must be a positive number of seconds");
    }
    let raw = a.raw.with_segment(&a.seg);
    let sig = load_signal(&a.file, &raw, a.channel)?;
    let sel = cli_selection(sig.info.sample_rate, a.time, a.freq);
    let p = ClassifyParams {
        max_segment_s: a.max_segment,
    };
    let r = classify::classify(&sig, &sel, &p, &sa_dsp::no_progress)
        .map_err(|e| op_error("Classify", e))?;
    if a.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&r)?)?;
        return Ok(());
    }
    print_text(out, &r)
}

fn print_text(out: &mut impl Write, r: &ClassifyResult) -> Result<()> {
    write!(out, "{}", r.report())?;
    Ok(())
}
