//! `sa pp-quality` (P-44): the PhasePlane quality curve — the relative S/N of every block of
//! the selection, demodulated with the given settings — as `time,metric` rows.

use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Args;
use sa_analysis::phaseplane::{ConstellationKind, DemodParams, OffsetMode, PllSpeed};
use sa_analysis::pp_quality::{self, QualityParams};

use crate::{RawArgs, cli_selection_in, load_signal, op_error, parse_pair};

#[derive(Debug, Args)]
pub struct PpQualityArgs {
    /// Input file (WAV, or any file with --raw).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
    /// WAV channel to load (0 = L); ignored with --iq.
    #[arg(long, default_value_t = 0)]
    channel: u16,
    /// Carrier in Hz.
    #[arg(long, allow_negative_numbers = true)]
    fc: f64,
    /// Symbol rate in Bd.
    #[arg(long)]
    br: f64,
    /// n-Ary of PSK (1 = carrier PLL off).
    #[arg(long = "n-ary", default_value_t = 4)]
    n_ary: u32,
    /// QAM order 16, 32 or 64 instead of PSK.
    #[arg(long)]
    qam: Option<u32>,
    /// π/4-DQPSK instead of PSK.
    #[arg(long)]
    pi4_dqpsk: bool,
    /// Matched RRC roll-off α, or "off".
    #[arg(long, default_value = "0.35")]
    rrc: String,
    /// PLL speed: slow, medium, fast, hard (the PhasePlane window opens with fast, SA's Quick).
    #[arg(long, default_value = "fast")]
    pll: String,
    /// Switch the clock (symbol timing) recovery off.
    #[arg(long)]
    no_clock: bool,
    /// Manual clock phase (symbols).
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    clock_phase: f64,
    /// Offset mode (OQPSK): off, on, auto.
    #[arg(long, default_value = "off")]
    offset: String,
    /// Switch the coarse carrier acquisition (AFC) off.
    #[arg(long)]
    no_afc: bool,
    /// Symbols per block (0: automatic, about 300 blocks of at least 256 symbols).
    #[arg(long, default_value_t = 0)]
    block_symbols: usize,
    /// The good segment: blocks within this many dB of the typical level of the best part
    /// (`QualityCurve::best_run`).
    #[arg(long, default_value_t = 3.0)]
    drop_db: f64,
    /// V markers: time interval A:B in seconds (the curve covers it; default the whole file).
    #[arg(long = "t", value_name = "A:B", value_parser = parse_pair, allow_hyphen_values = true)]
    time: Option<(f64, f64)>,
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
}

pub fn run(a: &PpQualityArgs, out: &mut impl Write) -> Result<()> {
    let sig = load_signal(&a.file, &a.raw, a.channel)?;
    let sr = sig.info.sample_rate;
    let sel = cli_selection_in(&sig, a.time, None)?;
    let kind = match (a.qam, a.pi4_dqpsk) {
        (Some(_), true) => bail!("give either --qam or --pi4-dqpsk"),
        (Some(16), _) => ConstellationKind::Qam16,
        (Some(32), _) => ConstellationKind::Qam32,
        (Some(64), _) => ConstellationKind::Qam64,
        (Some(q), _) => bail!("--qam must be 16, 32 or 64, got {q}"),
        (None, true) => ConstellationKind::Pi4Dqpsk,
        (None, false) => ConstellationKind::Psk,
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
    let p = QualityParams {
        demod: DemodParams {
            carrier: a.fc,
            br: a.br,
            n_ary: a.n_ary,
            kind,
            rrc,
            pll,
            clock_recovery: !a.no_clock,
            timing_offset: a.clock_phase,
            offset,
            afc: !a.no_afc,
            ..DemodParams::default()
        },
        block_symbols: a.block_symbols,
    };
    let c = pp_quality::compute(&sig, &sel, &p, &sa_dsp::no_progress)
        .map_err(|e| op_error("PhasePlane quality", e))?;
    let best = c
        .best_run(a.drop_db)
        .and_then(|(i0, i1)| c.span(i0, i1).map(|s| (i0, i1, s)));
    let secs = |s: usize| s as f64 / sr;
    if a.json {
        let j = serde_json::json!({
            "range": [c.range.0, c.range.1],
            "range_s": [secs(c.range.0), secs(c.range.1)],
            "block_symbols": c.block_symbols,
            "baseline_db": c.baseline_db,
            "offset": format!("{:?}", c.params.demod.offset),
            "blocks": c.blocks.iter().map(|b| serde_json::json!({
                "start_s": secs(b.start),
                "end_s": secs(b.end),
                "snr_db": b.db,
                "carrier_locked": b.carrier_locked,
                "clock_locked": b.clock_locked,
                "floor": b.floor,
            })).collect::<Vec<_>>(),
            "best": best.map(|(i0, i1, (s, e))| serde_json::json!({
                "blocks": [i0, i1],
                "start_s": secs(s),
                "end_s": secs(e),
            })),
        });
        writeln!(out, "{}", serde_json::to_string_pretty(&j)?)?;
        return Ok(());
    }
    writeln!(
        out,
        "# PhasePlane quality: {} blocks of {} symbols, {:.3}…{:.3} s, relative S/N (MER) dB, \
         noise baseline {:.1} dB",
        c.blocks.len(),
        c.block_symbols,
        secs(c.range.0),
        secs(c.range.1),
        c.baseline_db
    )?;
    writeln!(out, "time_s,end_s,snr_db,carrier_locked,floor")?;
    for b in &c.blocks {
        writeln!(
            out,
            "{:.4},{:.4},{:.2},{},{}",
            secs(b.start),
            secs(b.end),
            b.db,
            u8::from(b.carrier_locked),
            u8::from(b.floor)
        )?;
    }
    match best {
        Some((i0, i1, (s, e))) => writeln!(
            out,
            "# best segment: {:.4}…{:.4} s (blocks {i0}…{i1}; within {} dB of the best part's level)",
            secs(s),
            secs(e),
            a.drop_db
        )?,
        None => writeln!(out, "# best segment: none (no constellation found)")?,
    }
    Ok(())
}
