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

fn hz(v: f64) -> String {
    format!("{v:.2} Hz")
}

fn print_text(out: &mut impl Write, r: &ClassifyResult) -> Result<()> {
    writeln!(out, "Class: {} ({:.2})", r.label, r.confidence)?;
    let s = &r.selection;
    writeln!(
        out,
        "Selection: {:.3}–{:.3} s{}, band {:.2}–{:.2} Hz{}",
        s.time_s.0,
        s.time_s.1,
        if s.segment_auto { " (auto)" } else { "" },
        s.band.0,
        s.band.1,
        if s.band_auto { " (auto)" } else { "" }
    )?;
    for n in &s.notes {
        writeln!(out, "  {n}")?;
    }
    for w in &r.warnings {
        writeln!(out, "  WARNING: {w}")?;
    }
    let f = &r.features;
    writeln!(out, "Parameters:")?;
    if let Some(o) = f.occupied {
        let bw = |e: (f64, f64)| format!("{:.2} Hz ({:.2}–{:.2})", e.1 - e.0, e.0, e.1);
        writeln!(
            out,
            "  occupied bandwidth: −3 dB {}, −10 dB {}, 99 % {}",
            bw(o.x3_db),
            bw(o.x10_db),
            bw(o.p99)
        )?;
    }
    writeln!(
        out,
        "  band edges (99 % of the power above the floor): {:.2}–{:.2} Hz; SNR {:.1} dB",
        f.active_band.0, f.active_band.1, f.snr_db
    )?;
    let p = &r.params;
    if let Some(b) = p.br {
        writeln!(
            out,
            "  Br: {b:.3} Bd{}{}",
            p.br_confidence
                .map(|c| format!(", confidence {c:.2}"))
                .unwrap_or_default(),
            p.br_source
                .as_deref()
                .map(|s| format!(" ({s})"))
                .unwrap_or_default()
        )?;
    }
    if let Some(c) = p.carrier {
        writeln!(out, "  carrier Fc: {}", hz(c))?;
    }
    if let Some(n) = p.tone_count {
        writeln!(
            out,
            "  tones: {n}{}{}",
            p.spacing_hz
                .map(|s| format!(", spacing {}", hz(s)))
                .unwrap_or_default(),
            p.shift_hz
                .map(|s| format!(", shift {}", hz(s)))
                .unwrap_or_default()
        )?;
    }
    if !p.tones.is_empty() {
        writeln!(
            out,
            "  tone frequencies: {}",
            p.tones
                .iter()
                .map(|t| format!("{t:.2}"))
                .collect::<Vec<_>>()
                .join(", ")
        )?;
    }
    if let Some(h) = p.h {
        writeln!(out, "  modulation index h: {h:.3}")?;
    }
    if let Some(n) = p.n_ary {
        writeln!(out, "  n-Ary: {n}")?;
    }
    if let Some(o) = p.ofdm {
        writeln!(
            out,
            "  OFDM: {}Δf {}, symbol rate {:.4} Bd, LU {} LG {} (K {:.4})",
            o.channels.map(|n| format!("N {n}, ")).unwrap_or_default(),
            hz(o.spacing_hz),
            o.symbol_rate,
            o.lu,
            o.lg,
            o.k
        )?;
    }
    if let Some(prf) = p.prf_hz {
        writeln!(out, "  PRF: {} (period {:.3} ms)", hz(prf), 1e3 / prf)?;
    }
    if let Some(cr) = p.chirp_rate_hz_s {
        writeln!(out, "  chirp rate: {cr:.0} Hz/s")?;
    }
    writeln!(out, "Ranked:")?;
    for (i, c) in r.ranked.iter().enumerate() {
        writeln!(out, "  {}. {} ({:.2})", i + 1, c.label, c.confidence)?;
        for e in &c.evidence {
            writeln!(out, "       - {e}")?;
        }
    }
    if !r.tools.skipped.is_empty() {
        writeln!(out, "Tools not run:")?;
        for s in &r.tools.skipped {
            writeln!(out, "  {s}")?;
        }
    }
    writeln!(
        out,
        "Timings: {}",
        r.timings
            .iter()
            .map(|t| format!("{} {:.0} ms", t.stage, t.ms))
            .collect::<Vec<_>>()
            .join(", ")
    )?;
    Ok(())
}
