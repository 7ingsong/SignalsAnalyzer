//! M5 commands: AOF, Count freqs, FSK-2 / MFSK demodulators, FSK shape (h, B·T), bit viewer.

use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand};
use sa_analysis::fsk::{self, BitMapping, FskDemodParams, aof, bitview, demod, histogram};
use sa_analysis::phaseplane::BitFormat;
use sa_core::{OpRecord, Signal, SignalParams};

use crate::{RawArgs, TableFormat, cli_selection, load_signal, op_error, parse_pair, print_csv};
use sa_analysis::export;

/// A loaded file with the Signals Analyzer metadata it carries (Save As / `sa op`).
pub struct Doc {
    pub signal: Signal,
    pub params: SignalParams,
    pub op: Option<OpRecord>,
    /// Level band of the file (saved, or of its operation; `sa_analysis::levels`).
    pub level_band: Option<(f64, f64)>,
}

/// Load a file and its metadata (`saOP` chunk / RAW sidecar).
pub fn load_doc(file: &PathBuf, raw: &RawArgs, channel: u16) -> Result<Doc> {
    let mut centre = None;
    let (signal, meta) = if raw.is_sigmf(file) {
        // One open: samples and metadata.
        let rec = crate::open_sigmf(file, raw)?;
        let s = crate::read_sigmf(&rec, raw, channel, file)?;
        centre = rec.meta.centre_frequency();
        (s, rec.meta.sa_meta)
    } else if raw.is_aid(file) {
        // The recording's RF centre (header word 13) follows the operations.
        let rec = crate::open_aid(file, raw)?;
        centre = rec.info().center_hz;
        let e = rec.extent();
        let s = rec.read_segment_with_progress(raw.segment(&e)?, &mut |_| {
            std::ops::ControlFlow::Continue(())
        })?;
        (s, None)
    } else {
        let s = load_signal(file, raw, channel)?;
        let meta = if raw.is_raw(file) {
            sa_io::read_sidecar_meta(file)
        } else {
            sa_io::WavFile::open(file)
                .ok()
                .and_then(|w| w.format().sa_meta.clone())
        };
        (s, meta)
    };
    let m = meta.as_deref().and_then(sa_core::DocMeta::parse);
    Ok(Doc {
        signal,
        params: {
            let mut p = m.as_ref().map(|m| m.params).unwrap_or_default();
            // The recording's RF centre (F-11) follows the operations.
            if centre.is_some() {
                p.rf_centre = centre;
            }
            p
        },
        level_band: m.as_ref().and_then(sa_analysis::levels::level_band_of_meta),
        op: m.map(|m| m.op),
    })
}

fn real_values(s: &Signal) -> Vec<f32> {
    match &s.samples {
        sa_core::Samples::Real(v) => v.to_vec(),
        sa_core::Samples::Complex(v) => v.iter().map(|c| c.re).collect(),
    }
}

#[derive(Debug, Args)]
pub struct AofArgs {
    /// Input file (WAV, or any file with --raw).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
    /// WAV channel to load (0 = L); ignored with --iq.
    #[arg(long, default_value_t = 0)]
    channel: u16,
    /// H markers: frequency band LO:HI in Hz (required).
    #[arg(long = "f", value_name = "LO:HI", value_parser = parse_pair, allow_hyphen_values = true)]
    freq: (f64, f64),
    /// V markers: time interval A:B in seconds.
    #[arg(long = "t", value_name = "A:B", value_parser = parse_pair, allow_hyphen_values = true)]
    time: Option<(f64, f64)>,
    /// Block length L in samples (default ⅓ symbol with --br, else 2 ms).
    #[arg(long)]
    block: Option<usize>,
    /// Step S in samples (default L/4).
    #[arg(long)]
    step: Option<usize>,
    /// Br (for the default block length).
    #[arg(long)]
    br: Option<f64>,
    /// Smallest block quality for the histogram (0…1), fixed. Default: adaptive — 0.8,
    /// relaxed to 0.7, 0.6, 0.5 while fewer than a quarter of the blocks reach it (the value
    /// used is printed).
    #[arg(long)]
    min_quality: Option<f64>,
    /// Print the histogram mode result (tones, spacing) — always computed; with --hist the
    /// histogram peaks are listed too.
    #[arg(long)]
    hist: bool,
    /// Write the points as CSV (t_s,f_hz,q,good) to this file.
    #[arg(long, value_name = "CSV")]
    csv: Option<PathBuf>,
    /// Print the result as JSON (without the points).
    #[arg(long)]
    json: bool,
    /// Output: text, json, or csv (the table chosen by --table).
    #[arg(long = "format", value_enum, default_value_t = TableFormat::Text)]
    out_format: TableFormat,
    /// Table printed by --format csv: points, histogram (bins with points) or tones.
    #[arg(long, value_enum, default_value_t = AofTable::Points)]
    table: AofTable,
}

/// Table of `sa aof --format csv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum AofTable {
    /// Every block: t_s, f_hz, q, good.
    Points,
    /// Histogram bins with points: f_lo_hz, f_hi_hz, f_hz, count.
    Histogram,
    /// Tones of the histogram mode: tone_hz, points, spacing_hz.
    Tones,
}

pub fn run_aof(a: &AofArgs, out: &mut impl Write) -> Result<()> {
    if let Some(path) = &a.csv {
        crate::guard_output(path, &a.file)?;
    }
    let d = load_doc(&a.file, &a.raw, a.channel)?;
    let sr = d.signal.info.sample_rate;
    let sel = cli_selection(sr, a.time, Some(a.freq));
    let br = a.br.or(d.params.baud_rate.map(|b| b.value));
    let p = aof_params(sr, br, a.block, a.step, a.min_quality)?;
    let r = aof::aof(&d.signal, &sel, &p, &sa_dsp::no_progress).map_err(|e| op_error("AOF", e))?;
    if let Some(path) = &a.csv {
        std::fs::write(path, export::aof_points_table(&r).to_csv())?;
    }
    if a.out_format == TableFormat::Csv {
        let t = match a.table {
            AofTable::Points => export::aof_points_table(&r),
            AofTable::Histogram => export::aof_histogram_table(&r),
            AofTable::Tones => export::aof_tones_table(&r),
        };
        return print_csv(out, &t);
    }
    if a.json || a.out_format == TableFormat::Json {
        let v = aof_json(&r, a.hist)?;
        writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
        return Ok(());
    }
    print_aof(out, &r, a.hist)
}

/// AOF parameters of the CLI: L / S (default ⅓ symbol with Br, else 2 ms; S = L/4) and the
/// quality threshold (`None`: adaptive from 0.8, D-32; a value: fixed).
fn aof_params(
    sr: f64,
    br: Option<f64>,
    block: Option<usize>,
    step: Option<usize>,
    min_quality: Option<f64>,
) -> Result<aof::AofParams> {
    let mut p = aof::default_params(sr, br);
    if let Some(l) = block {
        p.block = l;
        p.step = (l / 4).max(1);
    }
    if let Some(s) = step {
        p.step = s;
    }
    if let Some(q) = min_quality {
        if !(0.0..=1.0).contains(&q) {
            bail!("--min-quality must be within 0…1");
        }
        p.min_quality = q;
        p.auto_quality = false;
    }
    Ok(p)
}

/// The JSON of an AOF result (without the points).
fn aof_json(r: &aof::AofResult, hist: bool) -> Result<serde_json::Value> {
    Ok(serde_json::json!({
        "points": r.points.len(),
        "block": r.params.block,
        "step": r.params.step,
        "band": r.band,
        "min_quality": r.quality.used,
        "auto_quality": r.quality.auto,
        "quality": r.quality,
        "tones": r.tones,
        "peaks": if hist { serde_json::to_value(&r.peaks)? } else { serde_json::Value::Null },
        "min_element_s": r.min_element_s,
        "suggested_block": r.suggested_block,
    }))
}

/// The text report of an AOF result.
fn print_aof(out: &mut impl Write, r: &aof::AofResult, hist: bool) -> Result<()> {
    writeln!(
        out,
        "AOF: {} points (L {} samples = {:.3} ms, S {}), band {:.2}–{:.2} Hz",
        r.points.len(),
        r.params.block,
        1000.0 * r.params.block as f64 / r.sr,
        r.params.step,
        r.band.0,
        r.band.1
    )?;
    writeln!(out, "Quality: {}", r.quality.describe())?;
    let t = &r.tones;
    writeln!(
        out,
        "Histogram: {} frequencies, spacing {}",
        t.tones.len(),
        t.spacing.map_or("-".into(), |s| format!("{s:.3} Hz"))
    )?;
    if let Some(g) = &t.grid {
        writeln!(out, "  grid of {} lines (channels {:?})", g.n, g.channels)?;
    }
    for (f, c) in t.tones.iter().zip(&t.counts) {
        writeln!(out, "  {f:.3} Hz  ({c} points)")?;
    }
    if hist {
        for p in &r.peaks {
            writeln!(out, "  peak {:.3} Hz, mass {:.0}", p.pos, p.mass)?;
        }
    }
    if let (Some(me), Some(l)) = (r.min_element_s, r.suggested_block) {
        writeln!(
            out,
            "Minimum element {:.3} ms (≈ {:.2} Bd); recommended L ≈ {l} samples (⅓ element)",
            me * 1000.0,
            1.0 / me
        )?;
    }
    Ok(())
}

#[derive(Debug, Args)]
pub struct CountFreqsArgs {
    /// Input file: a discriminator output (phase detector) or any WF signal; with --from-aof
    /// the recording itself (real or I/Q).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
    /// WAV channel to load (0 = L).
    #[arg(long, default_value_t = 0)]
    channel: u16,
    /// Marker on the lowest channel (value units: Hz for a phase-detector output). Snapped
    /// to the nearest line within 25 % of the line spacing.
    #[arg(
        long,
        allow_negative_numbers = true,
        required_unless_present = "from_aof"
    )]
    lo: Option<f64>,
    /// Marker on the highest channel.
    #[arg(
        long,
        allow_negative_numbers = true,
        required_unless_present = "from_aof"
    )]
    hi: Option<f64>,
    /// V markers: time interval A:B in seconds.
    #[arg(long = "t", value_name = "A:B", value_parser = parse_pair, allow_hyphen_values = true)]
    time: Option<(f64, f64)>,
    /// Treat the values as Hz even without Signals Analyzer metadata.
    #[arg(long)]
    hz: bool,
    /// Markers from AOF (D-32): run AOF on the recording in the --f band, run the phase
    /// detector on the same band and fragment, and count the frequencies of its output
    /// between AOF's extreme tones (snapped to the lines). One report: AOF tones / spacing
    /// and the Count freqs grid.
    #[arg(long, conflicts_with_all = ["lo", "hi", "hz"], requires = "freq")]
    from_aof: bool,
    /// --from-aof: H band of the signal, LO:HI in Hz (AOF and the phase detector).
    #[arg(long = "f", value_name = "LO:HI", value_parser = parse_pair, allow_hyphen_values = true,
          requires = "from_aof")]
    freq: Option<(f64, f64)>,
    /// --from-aof: Br (AOF block ⅓ symbol, phase-detector LPF; default: the file's Br, else
    /// AOF's minimum element for the LPF).
    #[arg(long, requires = "from_aof")]
    br: Option<f64>,
    /// --from-aof: AOF block length L in samples.
    #[arg(long, requires = "from_aof")]
    block: Option<usize>,
    /// --from-aof: fixed AOF quality threshold (default: adaptive, as `sa aof`).
    #[arg(long, requires = "from_aof")]
    min_quality: Option<f64>,
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
    /// Output: text, json, or csv (the grid: one row per line, occupied, peak).
    #[arg(long = "format", value_enum, default_value_t = TableFormat::Text)]
    out_format: TableFormat,
}

/// The JSON of a Count freqs result: `ok`, the grid, the snapped markers and the markers
/// given, or the error.
fn count_freqs_json(
    r: &Result<histogram::CountFreqs, histogram::CountFreqsError>,
    hz: bool,
    given: (f64, f64),
) -> serde_json::Value {
    match r {
        Ok(c) => serde_json::json!({
            "ok": true, "grid": c.grid.n, "step": c.grid.step, "hz_scale": hz,
            "start": c.grid.start, "channels": c.grid.channels,
            "rms_residual_steps": c.grid.rms_residual, "markers": c.markers,
            "markers_given": given,
            "ambiguous": !c.alternatives.is_empty(), "alternatives": c.alternatives,
            "weak_midlines": c.weak_midlines,
            "split_fsk2_shift": c.split_fsk2_shift,
        }),
        Err(e) => serde_json::json!({
            "ok": false, "error": e.to_string(), "hz_scale": hz, "markers_given": given,
        }),
    }
}

/// The text report of a Count freqs result.
fn print_count_freqs(
    out: &mut impl Write,
    c: &histogram::CountFreqs,
    hz: bool,
    given: (f64, f64),
) -> Result<()> {
    let unit = if hz { " Hz" } else { "" };
    writeln!(out, "Count freqs: grid of {} frequencies", c.grid.n)?;
    if hz {
        writeln!(out, "  Δf {:.4}{unit}", c.grid.step)?;
    } else {
        writeln!(
            out,
            "  step {:.6} (unitless: the file has no Hz scale; use --hz for a \
             phase-detector output without metadata)",
            c.grid.step
        )?;
    }
    writeln!(
        out,
        "  first line {:.4}{unit}, {} channels occupied ({:.0} %), fit RMS {:.3} steps",
        c.grid.start,
        c.grid.channels.len(),
        100.0 * c.grid.channels.len() as f64 / c.grid.n as f64,
        c.grid.rms_residual
    )?;
    let (g0, g1) = (given.0.min(given.1), given.0.max(given.1));
    let moved = (c.markers.0 - g0).abs().max((c.markers.1 - g1).abs());
    if moved > 1e-9 * (g1 - g0).abs().max(1e-300) {
        writeln!(
            out,
            "  markers snapped to the lines: {:.4} / {:.4}{unit} (given {g0:.4} / {g1:.4})",
            c.markers.0, c.markers.1
        )?;
    }
    if let Some(shift) = c.split_fsk2_shift {
        writeln!(
            out,
            "  warning: looks like FSK-2 with split tones (shift {shift:.3}{unit})"
        )?;
    }
    if c.weak_midlines >= 2 {
        writeln!(
            out,
            "  warning: weak lines between channels ({}): N may be {}",
            c.weak_midlines,
            2 * c.grid.n - 1
        )?;
    }
    if !c.alternatives.is_empty() {
        writeln!(
            out,
            "  warning: ambiguous — grids of {:?} fit about as well (more lines or a \
             longer fragment needed)",
            c.alternatives
        )?;
    }
    Ok(())
}

/// The text report of a Count freqs result with only 2 levels (below SA's grid of 4): the
/// FSK-2 levels and the shift.
fn print_few_levels(
    out: &mut impl Write,
    c: &histogram::CountFreqs,
    hz: bool,
    given: (f64, f64),
) -> Result<()> {
    let unit = if hz { " Hz" } else { "" };
    let levels: Vec<String> = c.grid.lines().iter().map(|v| format!("{v:.4}")).collect();
    writeln!(
        out,
        "Count freqs: 2 levels only (no grid of {}…{}): FSK-2",
        histogram::MIN_GRID,
        histogram::MAX_GRID
    )?;
    writeln!(out, "  levels {}{unit}", levels.join(" / "))?;
    writeln!(out, "  shift {:.4}{unit}", c.grid.step)?;
    let (g0, g1) = (given.0.min(given.1), given.0.max(given.1));
    let moved = (c.markers.0 - g0).abs().max((c.markers.1 - g1).abs());
    if moved > 1e-9 * (g1 - g0).abs().max(1e-300) {
        writeln!(
            out,
            "  markers snapped to the lines: {:.4} / {:.4}{unit} (given {g0:.4} / {g1:.4})",
            c.markers.0, c.markers.1
        )?;
    }
    Ok(())
}

pub fn run_count_freqs(a: &CountFreqsArgs, out: &mut impl Write) -> Result<()> {
    let d = load_doc(&a.file, &a.raw, a.channel)?;
    if a.from_aof {
        return count_freqs_from_aof(a, d, out);
    }
    if d.signal.samples.kind() == sa_core::SignalKind::Complex {
        // Not the I component's histogram: Count freqs works on the phase detector's output.
        bail!("Count freqs: {}", fsk::demod::IQ_INPUT_MSG);
    }
    let (Some(lo), Some(hi)) = (a.lo, a.hi) else {
        bail!("give --lo and --hi (the markers on the extreme channels), or --from-aof");
    };
    let x = real_values(&d.signal);
    let sel = cli_selection(d.signal.info.sample_rate, a.time, None);
    let (s0, s1) = sel.time_clamped(x.len()).unwrap_or((0, x.len()));
    let hz = a.hz || d.params.hz_scale;
    let mut r = histogram::count_freqs_values(&x[s0..s1], lo, hi);
    // Two levels (FSK-2) are no grid of SA's 4…400, but the levels and the shift are still
    // the answer the user needs (D-32); 3 lines, or 2 neighbouring lines of more, stay an
    // error.
    let mut few = false;
    if matches!(r, Err(histogram::CountFreqsError::TooFew(_)))
        && let Some(c) = histogram::fsk2_levels(&x[s0..s1], lo, hi)
    {
        r = Ok(c);
        few = true;
    }
    if a.out_format == TableFormat::Csv {
        let c = r.map_err(|e| anyhow::anyhow!("Count freqs: {e}"))?;
        return print_csv(out, &export::count_freqs_table(&c.grid, &c.peaks, hz));
    }
    if a.json || a.out_format == TableFormat::Json {
        let mut v = count_freqs_json(&r, hz, (lo, hi));
        if let (true, Ok(c)) = (few, &r) {
            v["few_levels"] = serde_json::json!(c.grid.n);
            v["levels"] = serde_json::json!(c.grid.lines());
        }
        writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
        // A failure is a failure in every output mode (non-zero exit, D-32).
        return r
            .map(|_| ())
            .map_err(|e| anyhow::anyhow!("Count freqs: {e}"));
    }
    match r {
        Ok(c) if few => print_few_levels(out, &c, hz, (lo, hi)),
        Ok(c) => print_count_freqs(out, &c, hz, (lo, hi)),
        Err(e) => bail!("Count freqs: {e}"),
    }
}

/// `sa count-freqs --from-aof` (D-32): AOF → extreme tones → phase detector → Count freqs.
fn count_freqs_from_aof(a: &CountFreqsArgs, d: Doc, out: &mut impl Write) -> Result<()> {
    use sa_analysis::{OpKind, Operation};
    let json = a.json || a.out_format == TableFormat::Json;
    // A failure before Count freqs runs: in JSON mode `{ok: false, error, aof}` too (D-32).
    let fail = |out: &mut dyn Write, e: anyhow::Error, r: Option<&aof::AofResult>| -> Result<()> {
        if json {
            let v = serde_json::json!({
                "ok": false,
                "error": format!("{e:#}"),
                "aof": r.map(|r| aof_json(r, false)).transpose()?,
                "count_freqs": serde_json::Value::Null,
            });
            writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
        }
        Err(e)
    };
    if d.params.hz_scale {
        return fail(
            out,
            anyhow::anyhow!(
                "--from-aof runs AOF and the phase detector on the recording, and this file is \
                 already a phase-detector output: give the recording, or put --lo / --hi on \
                 the lines"
            ),
            None,
        );
    }
    let Some(band) = a.freq else {
        return fail(
            out,
            anyhow::anyhow!("--from-aof needs --f LO:HI (the H band of the signal)"),
            None,
        );
    };
    let sr = d.signal.info.sample_rate;
    let sel = cli_selection(sr, a.time, Some(band));
    let br = a.br.or(d.params.baud_rate.map(|b| b.value));
    let r = match aof_params(sr, br, a.block, None, a.min_quality).and_then(|p| {
        aof::aof(&d.signal, &sel, &p, &sa_dsp::no_progress).map_err(|e| op_error("AOF", e))
    }) {
        Ok(r) => r,
        Err(e) => return fail(out, e, None),
    };
    let t = &r.tones;
    let (Some(&lo), Some(&hi)) = (t.tones.first(), t.tones.last()) else {
        let e = anyhow::anyhow!("AOF found no tones in the band ({})", r.quality.describe());
        return fail(out, e, Some(&r));
    };
    if t.tones.len() < 2 {
        let e = anyhow::anyhow!(
            "AOF found one tone only ({lo:.3} Hz, {}): no grid to count",
            r.quality.describe()
        );
        return fail(out, e, Some(&r));
    }
    if t.tones.len() == 2 {
        // FSK-2: two tones are no grid (Count freqs would only fit noise bumps between them).
        let shift = hi - lo;
        if a.out_format == TableFormat::Csv {
            return print_csv(out, &export::aof_tones_table(&r));
        }
        if json {
            let v = serde_json::json!({
                "ok": true,
                "aof": aof_json(&r, false)?,
                "fsk2": {"tones": [lo, hi], "shift": shift},
                "count_freqs": serde_json::Value::Null,
            });
            writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
            return Ok(());
        }
        print_aof(out, &r, false)?;
        writeln!(out, "FSK-2, shift {shift:.3} Hz: no grid to count")?;
        return Ok(());
    }
    // The phase detector of the same band and fragment; its LPF from Br (given, or the
    // file's), else from AOF's minimum element, an upper bound of Br (the shortest element is
    // at least that long, so the LPF is never too low).
    let lpf_bound = match br {
        Some(_) => None,
        None => match min_element_br_bound(&d.signal, &sel, &r, a.min_quality) {
            Ok(b) => b,
            Err(e) => return fail(out, e, Some(&r)),
        },
    };
    let pd_br = br.or(lpf_bound.map(|(b, _)| b));
    let mut op = Operation::new(OpKind::PhaseDetector);
    op.params.br = pd_br;
    // n-Ary (LPF factor) only when the grid is the tones themselves.
    op.params.n_ary = t
        .grid
        .as_ref()
        .filter(|g| g.n == t.tones.len())
        .map(|g| g.n as u32);
    let pd = match op
        .apply(&d.signal, &sel, &d.params, &sa_dsp::no_progress)
        .map_err(|e| op_error("phase detector", e))
    {
        Ok(pd) => pd,
        Err(e) => return fail(out, e, Some(&r)),
    };
    let lpf = pd
        .record
        .params
        .get("lpf_hz")
        .and_then(serde_json::Value::as_f64);
    let x = real_values(&pd.signal);
    let c = histogram::count_freqs_values(&x, lo, hi);
    if a.out_format == TableFormat::Csv {
        let c = c.map_err(|e| anyhow::anyhow!("Count freqs: {e}"))?;
        return print_csv(out, &export::count_freqs_table(&c.grid, &c.peaks, true));
    }
    if json {
        let v = serde_json::json!({
            "ok": c.is_ok(),
            "aof": aof_json(&r, false)?,
            "phase_detector": {
                "band": band, "br": br, "lpf_br_upper_bound": lpf_bound.map(|x| x.0),
                "lpf_br_block": lpf_bound.map(|x| x.1), "lpf_hz": lpf,
            },
            "count_freqs": count_freqs_json(&c, true, (lo, hi)),
        });
        writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
        return c
            .map(|_| ())
            .map_err(|e| anyhow::anyhow!("Count freqs: {e}"));
    }
    print_aof(out, &r, false)?;
    writeln!(
        out,
        "Phase detector {:.2}–{:.2} Hz, {}",
        band.0.min(band.1),
        band.0.max(band.1),
        match (pd_br, lpf, lpf_bound) {
            (Some(b), Some(f), None) => format!("Br {b:.3} Bd → LPF {f:.1} Hz"),
            (Some(b), Some(f), Some((_, l))) =>
                format!("Br ≤ {b:.3} Bd (AOF minimum element, L {l} samples) → LPF {f:.1} Hz"),
            _ => "no LPF (Br unknown)".into(),
        }
    )?;
    writeln!(
        out,
        "Markers from AOF's extreme tones: {lo:.3} / {hi:.3} Hz"
    )?;
    match c {
        Ok(c) => print_count_freqs(out, &c, true, (lo, hi)),
        Err(e) => bail!("Count freqs: {e}"),
    }
}

/// `--from-aof` without Br: an upper bound of Br from AOF's minimum element (`1/min element`)
/// and the block length it was measured with. The element is never shorter than the block,
/// so when it is below 3 blocks it may be limited by the block: AOF runs once more with the
/// recommended block (⅓ of the element). That result is used only when it is not
/// block-limited itself (at least 3 of its blocks) — on noisy signals shorter blocks break the
/// runs and the "element" shrinks with the block, so the first, conservative bound stays.
fn min_element_br_bound(
    sig: &Signal,
    sel: &sa_core::Selection,
    r: &aof::AofResult,
    min_quality: Option<f64>,
) -> Result<Option<(f64, usize)>> {
    let sr = r.sr;
    let l = r.params.block;
    let Some(m) = r.min_element_s.filter(|m| *m > 0.0) else {
        return Ok(None);
    };
    let nl = ((m * sr / 3.0).round() as usize).max(4);
    if m * sr < 3.0 * l as f64 && nl < l {
        let p = aof_params(sr, None, Some(nl), None, min_quality)?;
        let r2 = aof::aof(sig, sel, &p, &sa_dsp::no_progress).map_err(|e| op_error("AOF", e))?;
        if let Some(m2) = r2.min_element_s.filter(|m2| *m2 * sr >= 3.0 * nl as f64) {
            return Ok(Some((1.0 / m2.min(m), nl)));
        }
    }
    Ok(Some((1.0 / m, l)))
}

#[derive(Debug, Args)]
pub struct FskParamsArgs {
    /// Phase-detector output (Hz).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
    /// WAV channel to load (0 = L).
    #[arg(long, default_value_t = 0)]
    channel: u16,
    /// Symbol rate in Bd (default: the file's Br).
    #[arg(long)]
    br: Option<f64>,
    /// V markers: time interval A:B in seconds.
    #[arg(long = "t", value_name = "A:B", value_parser = parse_pair, allow_hyphen_values = true)]
    time: Option<(f64, f64)>,
    /// The phase detector's LPF cut-off (default: from the file's metadata).
    #[arg(long)]
    lpf: Option<f64>,
    /// Treat the values as Hz even without Signals Analyzer metadata.
    #[arg(long)]
    hz: bool,
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
}

pub fn run_fsk_params(a: &FskParamsArgs, out: &mut impl Write) -> Result<()> {
    let d = load_doc(&a.file, &a.raw, a.channel)?;
    if !(a.hz || d.params.hz_scale) {
        bail!(
            "the file is not a phase-detector output in Hz (no Signals Analyzer metadata); run \
             `sa op phase-detector` first, or pass --hz"
        );
    }
    let br =
        a.br.or(d.params.baud_rate.map(|b| b.value))
            .context("enter --br (symbol rate)")?;
    let x = real_values(&d.signal);
    let sr = d.signal.info.sample_rate;
    let sel = cli_selection(sr, a.time, None);
    let range = sel.time_clamped(x.len()).unwrap_or((0, x.len()));
    let lpf = match a.lpf {
        Some(f) => Some((f, 1)),
        None => d.op.as_ref().and_then(fsk::recorded_lpf),
    };
    let r = fsk::fsk_shape(&x, range, sr, br, lpf).map_err(anyhow::Error::msg)?;
    if a.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&r)?)?;
        return Ok(());
    }
    writeln!(out, "{}", r.label)?;
    writeln!(
        out,
        "  h {:.4}, shift {:.3} Hz (= {:.3}·Br), deviation ±{:.3} Hz, centre {:.3} Hz",
        r.h,
        r.shift_hz,
        r.shift_hz / br,
        r.deviation_hz,
        r.centre_hz
    )?;
    writeln!(
        out,
        "  Gaussian fit B·T {:.3} (RMS {:.3} Hz) vs rectangular (RMS {:.3} Hz), {} symbols{}",
        r.bt_fit,
        r.gauss_rms_hz,
        r.rect_rms_hz,
        r.symbols,
        lpf.map_or(String::new(), |(f, _)| format!(", LPF {f} Hz modelled"))
    )?;
    writeln!(out, "  confidence {:.2}", r.confidence)?;
    Ok(())
}

/// FSK-2 / MFSK demodulation (`sa demod fsk2|mfsk`).
#[allow(clippy::too_many_arguments)]
pub fn run_fsk_demod(
    file: &PathBuf,
    raw: &RawArgs,
    channel: u16,
    fsk2: bool,
    o: &FskDemodOpts,
    time: Option<(f64, f64)>,
    band: Option<(f64, f64)>,
    bits_path: Option<&PathBuf>,
    bits_format: &str,
    differential: bool,
    json: bool,
    out: &mut impl Write,
) -> Result<()> {
    let mut d = load_doc(file, raw, channel)?;
    let sr = d.signal.info.sample_rate;
    let br =
        o.br.or(d.params.baud_rate.map(|b| b.value))
            .context("enter --br (symbol rate)")?;
    // --f: the phase detector of the recording's band first (its output in Hz; the --t
    // fragment is cut by the detector), then the demodulator on it.
    let mut time = time;
    if let Some(band) = band {
        use sa_analysis::{OpKind, Operation};
        if d.params.hz_scale {
            bail!(
                "--f is the band of the recording, and this file is already a phase-detector \
                 output: omit --f"
            );
        }
        let mut op = Operation::new(OpKind::PhaseDetector);
        op.params.br = Some(br);
        op.params.n_ary = Some(if fsk2 { 2 } else { o.levels });
        let pd = op
            .apply(
                &d.signal,
                &cli_selection(sr, time, Some(band)),
                &d.params,
                &sa_dsp::no_progress,
            )
            .map_err(|e| op_error("phase detector", e))?;
        eprintln!("{} (--f): demodulating the detector output", pd.label);
        d.signal = pd.signal;
        d.params = pd.params;
        time = None;
    }
    let sr = d.signal.info.sample_rate;
    let levels = if fsk2 { 2 } else { o.levels };
    let (lo, hi) = (
        o.lo.context("put --lo on the lowest level")?,
        o.hi.context("put --hi on the highest level")?,
    );
    let mut p = FskDemodParams::new(br, levels, lo, hi);
    p.threshold = o.threshold;
    p.auto_phase = !o.manual_phase;
    p.track = o.track && p.auto_phase;
    p.phase = o.clock_phase;
    let mode = p.timing_mode();
    let tracking = mode == demod::TimingMode::Track;
    p.fine = o.fine;
    if let Some(w) = o.integrate {
        p.integrate = w;
    }
    if o.rectify {
        // Markers / threshold are in the folded domain; the centre is given in the raw one.
        p.rectify = true;
        p.rect_centre = Some(o.rect_centre.context(
            "--rectify needs --rect-centre (the centre frequency, raw domain); --lo/--hi are \
             then the folded levels, e.g. 600 and 1800 for C4FM",
        )?);
    }
    if let Some(l) = &o.lines {
        let v: Result<Vec<f64>, _> = l.split(',').map(|t| t.trim().parse::<f64>()).collect();
        p.level_lines = Some(v.context("bad --lines (comma-separated values)")?);
    }
    let sel = cli_selection(sr, time, None);
    let filt = o
        .input_filter
        .as_deref()
        .map(parse_input_filter)
        .transpose()?;
    let filtered = match &filt {
        Some(f) => Some(
            fsk::filter_input(&d.signal, &sel, f, &sa_dsp::no_progress)
                .map_err(|e| op_error("Input filter", e))?,
        ),
        None => None,
    };
    let r = match &filtered {
        Some(f) => fsk::demodulate_at(&f.signal, f.offset, &sel, &p, &sa_dsp::no_progress),
        None => fsk::demodulate(&d.signal, &sel, &p, &sa_dsp::no_progress),
    }
    .map_err(|e| op_error("Demodulation", e))?;
    let map = BitMapping {
        gray: o.gray,
        invert: o.invert,
        differential,
        custom: match o.map.as_deref() {
            None => None,
            Some("apco25" | "apco") => {
                Some(demod::parse_map(demod::APCO25_MAP, levels).map_err(anyhow::Error::msg)?)
            }
            Some(m) => Some(demod::parse_map(m, levels).map_err(anyhow::Error::msg)?),
        },
    };
    let (codes, bits) = demod::map_symbols(&r.symbols, levels, &map);
    let fmt = BitFormat::parse(bits_format)
        .with_context(|| format!("bad --bits-format '{bits_format}' (bin, bytes, hex, symbols)"))?;
    if let Some(path) = bits_path {
        if sa_io::same_file(path, file) {
            bail!("refusing to overwrite the source file {}", file.display());
        }
        std::fs::write(path, demod::format_bits(&bits, &codes, levels, fmt))
            .with_context(|| format!("writing {}", path.display()))?;
    }
    let runs = demod::run_stats(&bits);
    if json {
        let v = serde_json::json!({
            "levels": levels,
            "input_filter": filt.map(|f| f.label()),
            "symbols": r.symbols.len(),
            "bits": bits.len(),
            "lines": r.lines,
            "threshold": r.threshold,
            "timing": {"mode": mode.name(), "phase": r.timing.phase,
                       "br_tracked": tracking.then_some(r.timing.br_tracked),
                       "line_db": r.timing.line_db, "locked": r.timing.locked,
                       "segments": r.timing.segments,
                       "mirror_ambiguous": r.timing.mirror_ambiguous,
                       "eye_contrast": r.timing.eye_contrast},
            "level_stats": r.level_stats,
            "ambiguous": r.ambiguous,
            "runs": runs,
            "first_codes": demod::format_bits(&bits, &codes[..codes.len().min(64)], levels, BitFormat::Symbols)
                .iter().map(|&c| c as char).collect::<String>(),
        });
        writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
        return Ok(());
    }
    writeln!(
        out,
        "{} demodulator: {} symbols at {} Bd, {} bits",
        if fsk2 {
            "FSK-2".to_string()
        } else {
            format!("MFSK-{levels}")
        },
        r.symbols.len(),
        br,
        bits.len()
    )?;
    if let Some(f) = &filt {
        writeln!(out, "  input filter: {}", f.label())?;
    }
    match mode {
        demod::TimingMode::Track => writeln!(
            out,
            "  timing: track phase {:.3} symbol, clock line {:.1} dB, tracked Br {:.4} Bd",
            r.timing.phase, r.timing.line_db, r.timing.br_tracked
        )?,
        demod::TimingMode::Phase => writeln!(
            out,
            "  timing: auto phase {:.3} symbol at Br {} Bd (not tracked), eye contrast {:.2}",
            r.timing.phase,
            br,
            r.timing.eye_contrast.unwrap_or(f64::NAN)
        )?,
        demod::TimingMode::Manual => writeln!(
            out,
            "  timing: manual phase {:.3} symbol at Br {} Bd",
            r.timing.phase, br
        )?,
    }
    writeln!(
        out,
        "  levels at the sync instants (line: mean ± std, count):"
    )?;
    for l in &r.level_stats {
        writeln!(
            out,
            "    {:>12.3}: {:>12.3} ± {:<8.3} {}",
            l.line, l.mean, l.std, l.count
        )?;
    }
    if mode == demod::TimingMode::Phase && !r.timing.locked {
        writeln!(
            out,
            "  warning: eye nearly closed at every phase (contrast {:.2}): check Br (or few \
             transitions in the fragment), or try --track",
            r.timing.eye_contrast.unwrap_or(0.0)
        )?;
        eprintln!(
            "warning: eye nearly closed at every phase: check Br (or few transitions in the fragment)"
        );
    }
    if tracking && !r.timing.locked {
        if r.timing.mirror_ambiguous {
            writeln!(
                out,
                "  warning: Br {:.4} and its mirror Fd - Br {:.4} fit alike (about 2 samples \
                 per symbol): following the entered Br; resample up first or enter the right \
                 Br without --track",
                r.timing.br_tracked,
                sr - r.timing.br_tracked
            )?;
            eprintln!("warning: Br and its mirror Fd - Br fit alike: following the entered Br");
        } else {
            writeln!(
                out,
                "  warning: clock line weak ({:.1} dB): check Br",
                r.timing.line_db
            )?;
            eprintln!("warning: clock line weak: check Br");
        }
    }
    if !p.rectify {
        let (b0, b1) = fsk::suggested_band(r.lines[0], r.lines[r.lines.len() - 1], br);
        writeln!(
            out,
            "  tip: phase detector H band {b0:.1}…{b1:.1} Hz (tones ± Br/2) gives the lowest \
             implementation loss"
        )?;
    }
    writeln!(out, "  ambiguous decisions: {:.2} %", 100.0 * r.ambiguous)?;
    writeln!(out, "  inversion check: {}", runs.summary())?;
    if let Some(path) = bits_path {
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

/// Options of `sa demod fsk2|mfsk`.
#[derive(Debug, Args, Clone)]
pub struct FskDemodOpts {
    /// Symbol rate (from `--br`, or the file's Br).
    #[arg(skip)]
    pub br: Option<f64>,
    /// MFSK: number of levels (2…256).
    #[arg(long, default_value_t = 4)]
    pub levels: u32,
    /// FSK/MFSK: marker on the lowest level (Hz for a phase-detector output).
    #[arg(long, allow_negative_numbers = true)]
    pub lo: Option<f64>,
    /// FSK/MFSK: marker on the highest level.
    #[arg(long, allow_negative_numbers = true)]
    pub hi: Option<f64>,
    /// FSK/MFSK: individual level lines, comma-separated (ascending, --levels values).
    #[arg(long)]
    pub lines: Option<String>,
    /// FSK-2: decision line (default midway between the markers).
    #[arg(long, allow_negative_numbers = true)]
    pub threshold: Option<f64>,
    /// FSK/MFSK: auto phase sync off (use --clock-phase / --fine).
    #[arg(long)]
    pub manual_phase: bool,
    /// FSK/MFSK: track the symbol rate — Br tracking, CLI only (the FSK dem window has none,
    /// as in SA): clock line, Br search ±2 %, bursts timed one by one. Default: SA's auto phase — only the best sampling instant at
    /// the given Br, which is taken as correct.
    #[arg(long, conflicts_with_all = ["manual_phase", "no_clock"])]
    pub track: bool,
    /// FSK/MFSK: fine phase of the decision instant, symbols (±0.5).
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    pub fine: f64,
    /// FSK/MFSK: double half-wave detector (decide on |x − centre|, D-4); --lo/--hi/--threshold
    /// are then folded levels and --rect-centre is required.
    #[arg(long)]
    pub rectify: bool,
    /// FSK/MFSK: centre of the double half-wave detector (raw domain, e.g. the carrier).
    #[arg(long, allow_negative_numbers = true)]
    pub rect_centre: Option<f64>,
    /// FSK/MFSK: integrate-and-dump window around the decision instant, symbols (0 = point
    /// sample).
    /// (Default: 0.5 for FSK-2, 0 for MFSK.)
    #[arg(long)]
    pub integrate: Option<f64>,
    /// FSK/MFSK: Gray code instead of natural binary.
    #[arg(long)]
    pub gray: bool,
    /// FSK/MFSK: invert the stream.
    #[arg(long)]
    pub invert: bool,
    /// FSK/MFSK: custom bits per level, e.g. `0:11,1:10,2:00,3:01` or `apco25`.
    #[arg(long)]
    pub map: Option<String>,
    /// FSK/MFSK: input filter of the dem (U-26, the window's `RRC` group + ▶F) on the
    /// fragment before the demodulation: `lpf=F` (zero-phase LPF, cut-off F Hz) or
    /// `rrc=BR[,ALPHA]` (zero-phase RRC matched filter for BR Bd, roll-off α, default 0.5).
    #[arg(long, value_name = "lpf=F|rrc=BR[,ALPHA]")]
    pub input_filter: Option<String>,
    /// Manual clock phase (symbols); set from the PSK option of the same name.
    #[arg(skip)]
    pub clock_phase: f64,
}

/// Parse `--input-filter`: `lpf=F` or `rrc=BR[,ALPHA]`.
pub fn parse_input_filter(s: &str) -> Result<fsk::InputFilter> {
    let (k, v) = s
        .split_once('=')
        .with_context(|| format!("bad --input-filter '{s}' (lpf=F or rrc=BR[,ALPHA])"))?;
    let num = |t: &str| -> Result<f64> {
        t.trim()
            .parse::<f64>()
            .with_context(|| format!("bad number '{t}' in --input-filter"))
    };
    Ok(match k.trim().to_ascii_lowercase().as_str() {
        "lpf" => fsk::InputFilter::Lpf { cutoff: num(v)? },
        "rrc" => {
            let (br, alpha) = match v.split_once(',') {
                Some((b, a)) => (num(b)?, num(a)?),
                None => (num(v)?, fsk::input_filter::DEFAULT_ALPHA),
            };
            fsk::InputFilter::Rrc { br, alpha }
        }
        _ => bail!("bad --input-filter '{s}' (lpf=F or rrc=BR[,ALPHA])"),
    })
}

#[derive(Debug, Subcommand)]
pub enum BitsCmd {
    /// Raster of the bit stream with suggested row widths (D-30).
    View(BitsArgs),
    /// Search a sync word (0/1 or 0x… HEX) with up to --errors differences.
    Search(BitsArgs),
    /// Asynchronous character decoder: ITA-2 (Baudot) or ASCII with start / stop bits
    /// (D-33).
    Decode(DecodeArgs),
}

#[derive(Debug, Args)]
pub struct DecodeArgs {
    /// Bit file: 0/1 text, HEX with x, or binary bytes (one bit per symbol).
    file: PathBuf,
    /// Code: ita2 (Baudot, 5 bits), ascii7, ascii8.
    #[arg(long, default_value = "ita2")]
    code: String,
    /// Stop bits: 1, 1.5 or 2.
    #[arg(long, default_value = "1.5")]
    stop: String,
    /// Parity (ASCII): none, even, odd, mark, space.
    #[arg(long, default_value = "none")]
    parity: String,
    /// Inverted polarity (start bit 1).
    #[arg(long)]
    invert: bool,
    /// Differential decoding of the stream first (as `bits view --differential`).
    #[arg(long)]
    differential: bool,
    /// Data bits MSB first (default LSB first).
    #[arg(long)]
    msb_first: bool,
    /// ITA-2 figures table: ita2 (international) or us (US-TTY).
    #[arg(long, default_value = "ita2")]
    figures: String,
    /// ITA-2: a space in FIGS returns to LTRS.
    #[arg(long)]
    unshift_on_space: bool,
    /// Detect code, stop bits, parity and polarity (ranked by framing errors); --msb-first,
    /// --figures and --unshift-on-space are kept.
    #[arg(long)]
    auto: bool,
    /// Input format: text (0/1), hex (x-separated), bytes (binary); default: guessed.
    #[arg(long)]
    format: Option<String>,
    /// Print the start bit index of every character (text mode).
    #[arg(long)]
    positions: bool,
    /// Print the result as JSON (text, statistics, characters, auto-detect ranking).
    #[arg(long)]
    json: bool,
}

/// Bits of a bit file (`--format` or guessed).
fn read_bit_file(
    file: &PathBuf,
    format: Option<&str>,
) -> Result<(Vec<u8>, bitview::BitFileFormat)> {
    let data = std::fs::read(file).with_context(|| format!("reading {}", file.display()))?;
    let fmt = match format {
        None => bitview::guess_format(&data),
        Some("text" | "bin" | "01") => bitview::BitFileFormat::Text,
        Some("hex") => bitview::BitFileFormat::Hex,
        Some("bytes" | "binary" | "raw") => bitview::BitFileFormat::Bytes,
        Some(f) => bail!("bad --format '{f}' (text, hex, bytes)"),
    };
    Ok((bitview::parse_bits(&data, fmt), fmt))
}

/// `sa bits decode` (D-33).
pub fn run_bits_decode(a: &DecodeArgs, out: &mut impl Write) -> Result<()> {
    use sa_analysis::fsk::async_decode::{
        self as ad, AsyncCode, AsyncParams, Figures, Parity, StopBits,
    };
    let (raw, fmt) = read_bit_file(&a.file, a.format.as_deref())?;
    let bits = bitview::transform(&raw, false, a.differential);
    let mut p = AsyncParams {
        code: AsyncCode::parse(&a.code)
            .with_context(|| format!("bad --code '{}' (ita2, ascii7, ascii8)", a.code))?,
        stop: StopBits::parse(&a.stop)
            .with_context(|| format!("bad --stop '{}' (1, 1.5, 2)", a.stop))?,
        parity: Parity::parse(&a.parity).with_context(|| {
            format!("bad --parity '{}' (none, even, odd, mark, space)", a.parity)
        })?,
        invert: a.invert,
        msb_first: a.msb_first,
        figures: match a.figures.to_ascii_lowercase().as_str() {
            "ita2" | "ita-2" => Figures::Ita2,
            "us" | "ustty" | "us-tty" => Figures::UsTty,
            f => bail!("bad --figures '{f}' (ita2, us)"),
        },
        unshift_on_space: a.unshift_on_space,
    };
    let none = &sa_dsp::progress::no_progress;
    let auto = if a.auto {
        let r = ad::auto_detect(&bits, &p, none).unwrap_or_else(|| unreachable!("not cancelled"));
        let best = r.best().with_context(|| {
            format!(
                "auto: no asynchronous character found in {} bits",
                bits.len()
            )
        })?;
        p = best.params;
        Some(r)
    } else {
        None
    };
    let d = ad::decode(&bits, &p);
    if a.json {
        let v = serde_json::json!({
            "bits": bits.len(),
            "format": format!("{fmt:?}"),
            "setup": p.label(),
            "params": p,
            "characters": d.chars.len(),
            "errors": d.errors(),
            "framing_errors": d.framing_errors,
            "parity_errors": d.parity_errors,
            "error_rate": d.error_rate(),
            "mean_stop": d.mean_stop,
            "text": d.text,
            "chars": d.chars.iter().map(|c| serde_json::json!({
                "start": c.start, "bits": c.bits, "value": c.value, "error": c.error,
                "text_start": c.text_start, "text_len": c.text_len,
            })).collect::<Vec<_>>(),
            "auto": auto.as_ref().map(|r| serde_json::json!({
                "bits_used": r.bits_used,
                "candidates": r.candidates.iter().take(10).map(|c| serde_json::json!({
                    "setup": c.params.label(), "params": c.params, "frames": c.frames,
                    "framing_errors": c.framing_errors, "framing_rate": c.framing_rate(),
                    "errors": c.errors, "error_rate": c.error_rate,
                })).collect::<Vec<_>>(),
            })),
        });
        writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
        return Ok(());
    }
    writeln!(out, "{} bits ({fmt:?})", bits.len())?;
    if let Some(r) = &auto {
        writeln!(out, "Auto (first {} bits):", r.bits_used)?;
        writeln!(
            out,
            "  setup                      chars  framing       %  errors       %"
        )?;
        for c in r.candidates.iter().take(5) {
            writeln!(
                out,
                "  {:<24} {:>7} {:>8} {:>7.1} {:>7} {:>7.1}",
                c.params.label(),
                c.frames,
                c.framing_errors,
                c.framing_rate(),
                c.errors,
                c.error_rate
            )?;
        }
    }
    writeln!(out, "{}", d.summary())?;
    writeln!(out, "---")?;
    if a.positions {
        let text: Vec<char> = d.text.chars().collect();
        for c in &d.chars {
            let t: String = text[c.text_start..c.text_start + c.text_len]
                .iter()
                .collect();
            writeln!(
                out,
                "{:>8}  {:0w$b}  {}{}",
                c.start,
                c.value,
                t.escape_debug(),
                match c.error {
                    Some(ad::CharError::Framing) => "  framing error",
                    Some(ad::CharError::Parity) => "  parity error",
                    None => "",
                },
                w = p.code.data_bits()
            )?;
        }
    } else {
        writeln!(out, "{}", d.text)?;
    }
    Ok(())
}

#[derive(Debug, Args)]
pub struct BitsArgs {
    /// Bit file: 0/1 text, HEX with x, or binary bytes.
    file: PathBuf,
    /// Bits per row (default: the best suggested period).
    #[arg(long)]
    width: Option<usize>,
    /// Rows to print (view).
    #[arg(long, default_value_t = 40)]
    rows: usize,
    /// Sync word (search; view highlights it with brackets).
    #[arg(long)]
    pattern: Option<String>,
    /// Allowed bit errors in the sync word.
    #[arg(long, default_value_t = 0)]
    errors: usize,
    /// Also find the inverted pattern.
    #[arg(long)]
    inverted: bool,
    /// Invert the stream first.
    #[arg(long)]
    invert: bool,
    /// Differential decoding first.
    #[arg(long)]
    differential: bool,
    /// Shortest period to search (Find period Min).
    #[arg(long, default_value_t = 2)]
    min_period: usize,
    /// Longest period to search (Find period Max; default: an eighth of the stream, at most
    /// 4096; at most 16384).
    #[arg(long)]
    max_period: Option<usize>,
    /// List only candidates with at least this % of the best one's significance.
    #[arg(long, default_value_t = bitview::DEFAULT_LEVEL)]
    level: f64,
    /// Number of period candidates to list.
    #[arg(long, default_value_t = 8)]
    candidates: usize,
    /// Code group (bits per character) of --show hex / text: 5, 7 or 8.
    #[arg(long, default_value_t = 8)]
    code: usize,
    /// Order: reverse the bits inside each code group (first bit = LSB).
    #[arg(long)]
    reverse: bool,
    /// Bit slip: start the rows this many bits into the stream.
    #[arg(long, default_value_t = 0)]
    offset: usize,
    /// View: bits (raster, default), hex, or text (one character per code group).
    #[arg(long, default_value = "bits")]
    show: String,
    /// Input format: text (0/1), hex (x-separated), bytes (binary); default: guessed.
    #[arg(long)]
    format: Option<String>,
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
}

pub fn run_bits(c: &BitsCmd, out: &mut impl Write) -> Result<()> {
    let (a, search) = match c {
        BitsCmd::View(a) => (a, false),
        BitsCmd::Search(a) => (a, true),
        BitsCmd::Decode(a) => return run_bits_decode(a, out),
    };
    let (raw, fmt) = read_bit_file(&a.file, a.format.as_deref())?;
    let bits = bitview::transform(&raw, a.invert, a.differential);
    let params = bitview::PeriodParams {
        min: a.min_period.max(2),
        max: a
            .max_period
            .unwrap_or_else(|| bitview::default_max_period(bits.len()))
            .min(bitview::MAX_PERIOD),
        level: a.level,
        n: a.candidates.max(1),
    };
    if params.max < params.min {
        bail!("--max-period must not be below --min-period");
    }
    if !bitview::CODE_GROUPS.contains(&a.code) {
        bail!("bad --code {} (5, 7 or 8)", a.code);
    }
    let show = a.show.to_ascii_lowercase();
    if !["bits", "hex", "text"].contains(&show.as_str()) {
        bail!("bad --show '{}' (bits, hex, text)", a.show);
    }
    let found = bitview::period_search(&bits, &params, &|_| std::ops::ControlFlow::Continue(()))
        .unwrap_or_else(|| unreachable!("not cancelled"));
    let periods = found.candidates.clone();
    let pattern = a
        .pattern
        .as_deref()
        .map(bitview::parse_pattern)
        .transpose()
        .map_err(anyhow::Error::msg)?;
    let matches = pattern
        .as_ref()
        .map(|p| bitview::search(&bits, p, a.errors, a.inverted))
        .unwrap_or_default();
    if search && pattern.is_none() {
        bail!("enter --pattern");
    }
    if a.json {
        let v = serde_json::json!({
            "bits": bits.len(), "format": format!("{fmt:?}"),
            "min_period": found.min, "max_period": found.max, "level": params.level,
            "periods": periods.iter().map(|p| serde_json::json!({
                "period": p.period, "score": p.score, "weak": p.weak(),
                "z": p.z, "relative": p.relative, "agreement": p.agreement,
                "multiple_of": p.multiple_of,
            })).collect::<Vec<_>>(),
            "matches": matches,
            "match_spacing": matches.windows(2).map(|w| w[1].pos - w[0].pos).collect::<Vec<_>>(),
        });
        writeln!(out, "{}", serde_json::to_string_pretty(&v)?)?;
        return Ok(());
    }
    writeln!(out, "{} bits ({fmt:?})", bits.len())?;
    writeln!(
        out,
        "Suggested row widths: {}",
        if periods.is_empty() {
            format!(
                "none (no significant repetition period in {}…{})",
                found.min, found.max
            )
        } else {
            periods
                .iter()
                .filter(|p| p.multiple_of.is_none())
                .map(|p| {
                    format!(
                        "{} ({:.2}{})",
                        p.period,
                        p.score,
                        if p.weak() { ", weak" } else { "" }
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        }
    )?;
    if !periods.is_empty() {
        writeln!(
            out,
            "Period candidates ({}…{}, level {:.0} %):",
            found.min, found.max, params.level
        )?;
        writeln!(out, "  period  of best  agreement       z  note")?;
        for p in &periods {
            let line = format!(
                "  {:>6}  {:>5.0} %  {:>7.2} %  {:>6.1}  {}",
                p.period,
                p.relative,
                p.agreement,
                p.z,
                p.multiple_of
                    .map_or(String::new(), |q| format!("×{} of {q}", p.period / q))
            );
            writeln!(out, "{}", line.trim_end())?;
        }
    }
    if search {
        writeln!(out, "{} matches:", matches.len())?;
        for m in matches.iter().take(200) {
            writeln!(
                out,
                "  bit {:>8}  errors {}{}",
                m.pos,
                m.errors,
                if m.inverted { "  (inverted)" } else { "" }
            )?;
        }
        return Ok(());
    }
    let w = a
        .width
        .or(periods.first().map(|p| p.period))
        .unwrap_or(64)
        .max(1);
    let plen = pattern.as_ref().map_or(0, |p| p.len());
    let mut hl = vec![false; bits.len()];
    for m in &matches {
        for h in hl.iter_mut().skip(m.pos).take(plen) {
            *h = true;
        }
    }
    let off = a.offset.min(bits.len());
    if show != "bits" {
        for (r, row) in bits[off..].chunks(w).take(a.rows).enumerate() {
            let s = if show == "hex" {
                bitview::hex_row(row, a.code, a.reverse)
            } else {
                bitview::text_row(row, a.code, a.reverse)
            };
            writeln!(out, "{:>8} {s}", off + r * w)?;
        }
        return Ok(());
    }
    // Stream positions in display order (Order applied), so the brackets of a sync word
    // follow the displayed neighbours.
    let rows: Vec<(usize, Vec<usize>)> = bits[off..]
        .chunks(w)
        .take(a.rows)
        .enumerate()
        .map(|(r, row)| {
            let start = off + r * w;
            let ks = (0..row.len())
                .map(|i| start + bitview::order_index(i, row.len(), a.code, a.reverse))
                .collect();
            (start, ks)
        })
        .collect();
    let disp: Vec<usize> = rows.iter().flat_map(|(_, ks)| ks.iter().copied()).collect();
    let mut j: usize = 0;
    for (start, ks) in &rows {
        let mut s = String::with_capacity(w * 2);
        for &k in ks {
            let prev = j.checked_sub(1).map(|p| disp[p]);
            let next = disp.get(j + 1).copied();
            if hl[k] && !prev.is_some_and(|p| hl[p]) {
                s.push('[');
            }
            s.push(if bits[k] == 1 { '1' } else { '0' });
            if hl[k] && !next.is_some_and(|n| hl[n]) {
                s.push(']');
            }
            j += 1;
        }
        writeln!(out, "{start:>8} {s}")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// U-26: `--input-filter lpf=F | rrc=BR[,ALPHA]`.
    #[test]
    fn input_filter_parsing() {
        assert_eq!(
            parse_input_filter("lpf=1200").unwrap(),
            fsk::InputFilter::Lpf { cutoff: 1200.0 }
        );
        assert_eq!(
            parse_input_filter("RRC=75").unwrap(),
            fsk::InputFilter::Rrc {
                br: 75.0,
                alpha: 0.5
            }
        );
        assert_eq!(
            parse_input_filter("rrc=75,0.35").unwrap(),
            fsk::InputFilter::Rrc {
                br: 75.0,
                alpha: 0.35
            }
        );
        for bad in ["lpf", "hpf=100", "rrc=x", "rrc=75,y"] {
            assert!(parse_input_filter(bad).is_err(), "{bad}");
        }
    }
}
