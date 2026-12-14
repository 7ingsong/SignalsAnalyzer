//! Result tables as CSV (E-4): one builder per table, shared by the app's "Export CSV…" and
//! `sa … --format csv`, so both write the same bytes.
//!
//! Format:
//! * RFC 4180 CSV with LF (`\n`) line ends (not CRLF), `,` separator, UTF-8 without a BOM;
//! * a header row of `snake_case` column names with the unit as a suffix (`freq_hz`,
//!   `level_db`);
//! * numbers with `.` as the decimal point (Rust's `Display`, never localised), in the
//!   shortest representation that reads back to the same `f64` (exact round trip);
//! * a value that is not available (`None`, NaN) is an empty field; ±infinity is written as
//!   `inf` / `-inf` (e.g. the SNR of a line with no measurable noise), which most CSV readers
//!   and Rust / Python / numpy parse as infinity;
//! * enumerations as stable names (`ok`, `no_clear_line`, …), not debug output;
//! * text fields are quoted only when they contain `,`, `"` or a line break.

use crate::fsk::aof::AofResult;
use crate::fsk::histogram::{GridFit, HistPeak};
use crate::measure::{AdpResult, FreqMeasurement};
use crate::ofdm::channels::{ChannelAnalysis, ChannelId, ChannelMod};
use crate::ofdm::{self, CtCandidate, kcalc};
use sa_dsp::spectrum::SpectralPeak;

/// A table: header and rows of text fields (each row as long as the header).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Table {
    /// Column names.
    pub header: Vec<String>,
    /// Rows.
    pub rows: Vec<Vec<String>>,
}

impl Table {
    /// Empty table with these columns.
    pub fn new(header: &[&str]) -> Table {
        Table {
            header: header.iter().map(|s| s.to_string()).collect(),
            rows: Vec::new(),
        }
    }

    /// Append a row (padded / truncated to the header length).
    pub fn push(&mut self, mut row: Vec<String>) {
        row.resize(self.header.len(), String::new());
        self.rows.push(row);
    }

    /// Index of a column.
    pub fn col(&self, name: &str) -> Option<usize> {
        self.header.iter().position(|h| h == name)
    }

    /// Field `name` of row `r`.
    pub fn get(&self, r: usize, name: &str) -> Option<&str> {
        let c = self.col(name)?;
        self.rows
            .get(r)
            .and_then(|row| row.get(c))
            .map(|s| s.as_str())
    }

    /// Field `name` of row `r` as a number (`None` if empty or not a number).
    pub fn num(&self, r: usize, name: &str) -> Option<f64> {
        self.get(r, name).and_then(|s| s.parse().ok())
    }

    /// The CSV text (header row first).
    pub fn to_csv(&self) -> String {
        let mut s = String::new();
        for row in std::iter::once(&self.header).chain(&self.rows) {
            for (i, f) in row.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                push_field(&mut s, f);
            }
            s.push('\n');
        }
        s
    }

    /// Parse CSV text written by [`Table::to_csv`] (any RFC 4180 CSV with a header row).
    pub fn from_csv(text: &str) -> Result<Table, String> {
        let mut records = parse_records(text)?.into_iter();
        let header = records.next().ok_or("empty CSV")?;
        let mut t = Table {
            header,
            rows: Vec::new(),
        };
        for (i, r) in records.enumerate() {
            if r.len() != t.header.len() {
                return Err(format!(
                    "row {}: {} fields, header has {}",
                    i + 1,
                    r.len(),
                    t.header.len()
                ));
            }
            t.rows.push(r);
        }
        Ok(t)
    }
}

fn push_field(s: &mut String, f: &str) {
    if f.contains([',', '"', '\n', '\r']) {
        s.push('"');
        s.push_str(&f.replace('"', "\"\""));
        s.push('"');
    } else {
        s.push_str(f);
    }
}

fn parse_records(text: &str) -> Result<Vec<Vec<String>>, String> {
    let mut out = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut in_quotes = false;
    let mut chars = text.chars().peekable();
    let mut any = false;
    while let Some(c) = chars.next() {
        any = true;
        if in_quotes {
            match c {
                '"' if chars.peek() == Some(&'"') => {
                    chars.next();
                    field.push('"');
                }
                '"' => in_quotes = false,
                _ => field.push(c),
            }
            continue;
        }
        match c {
            '"' if field.is_empty() && !quoted => {
                in_quotes = true;
                quoted = true;
            }
            ',' => {
                row.push(std::mem::take(&mut field));
                quoted = false;
            }
            '\r' if chars.peek() == Some(&'\n') => {}
            '\n' => {
                row.push(std::mem::take(&mut field));
                out.push(std::mem::take(&mut row));
                quoted = false;
                any = false;
            }
            _ => field.push(c),
        }
    }
    if in_quotes {
        return Err("unterminated quoted field".into());
    }
    if any {
        row.push(field);
        out.push(row);
    }
    Ok(out)
}

/// A number: shortest round-trip representation; empty for NaN, `inf` / `-inf` for ±∞.
pub fn num(v: f64) -> String {
    if v.is_nan() {
        String::new()
    } else {
        format!("{v}")
    }
}

/// An optional number (empty if `None`).
pub fn opt(v: Option<f64>) -> String {
    v.map(num).unwrap_or_default()
}

fn int(v: impl std::fmt::Display) -> String {
    v.to_string()
}

fn yes(b: bool) -> String {
    if b { "1" } else { "0" }.into()
}

/// Stable CSV name of a line status.
pub fn line_status(s: sa_dsp::measure::LineStatus) -> &'static str {
    use sa_dsp::measure::LineStatus as S;
    match s {
        S::Ok => "ok",
        S::NoClearLine => "no_clear_line",
        S::IllConditioned => "ill_conditioned",
        S::NoSignal => "no_signal",
    }
}

/// Measurement of Freq (C-3): one row. `sr` gives the fragment in seconds.
pub fn freq_table(m: &FreqMeasurement, sr: f64) -> Table {
    let mut t = Table::new(&[
        "freq_hz",
        "uncertainty_hz",
        "snr_db",
        "noise_bw_hz",
        "amplitude",
        "band_lo_hz",
        "band_hi_hz",
        "start_s",
        "end_s",
        "decimation",
        "status",
    ]);
    let l = &m.line;
    t.push(vec![
        num(l.freq),
        num(l.uncertainty_hz),
        num(l.snr_db),
        num(l.noise_bw_hz),
        num(l.amp),
        num(m.band.0),
        num(m.band.1),
        num(m.range.0 as f64 / sr),
        num(m.range.1 as f64 / sr),
        int(l.decimation),
        line_status(l.status).into(),
    ]);
    t
}

/// ADP (B-2): the candidates (clock lines by score, then the other periodicities); `best` = 1
/// on the chosen one; `kind` (last column, added in B-2) = what the line is taken for.
pub fn adp_table(r: &AdpResult) -> Table {
    let mut t = Table::new(&[
        "rank",
        "br_bd",
        "score_db",
        "prominence_db",
        "snr_db",
        "uncertainty_bd",
        "detector",
        "both_detectors",
        "best",
        "confidence",
        "kind",
    ]);
    for (i, c) in r.candidates.iter().enumerate() {
        let best = r
            .best
            .is_some_and(|b| b.br == c.br && b.detector == c.detector);
        t.push(vec![
            int(i + 1),
            num(c.br),
            num(c.score_db),
            num(c.prominence_db),
            opt(c.snr_db),
            opt(c.uncertainty),
            c.detector.name().into(),
            yes(c.both),
            yes(best),
            if best {
                num(r.confidence)
            } else {
                String::new()
            },
            c.kind.name().into(),
        ]);
    }
    t
}

/// OFDM Find CT candidates (O-3), in the given order (the window's sort).
pub fn ct_table(c: &[CtCandidate]) -> Table {
    let mut t = Table::new(&[
        "rank", "am", "sr_hz", "lu", "lg", "ls", "br_bd", "shift_hz", "k", "k_frac", "magic_k",
        "apex", "symbols",
    ]);
    for (i, c) in c.iter().enumerate() {
        let (n, d) = ofdm::reduce(c.lg as u64, c.lu as u64);
        t.push(vec![
            int(i + 1),
            num(c.am),
            num(c.sr),
            int(c.lu),
            int(c.lg),
            int(c.ls),
            num(c.br),
            num(c.shift),
            num(c.k),
            format!("{n}/{d}"),
            kcalc::magic_name(c.lg, c.lu).unwrap_or_default(),
            num(c.apex),
            int(c.symbols),
        ]);
    }
    t
}

/// OFDM channels table (O-34): one row per channel, as the window's modulation table.
pub fn channels_table(a: &ChannelAnalysis) -> Table {
    channel_rows(&a.modulation, a.shift, a.params.offset_hz)
}

/// [`channels_table`] of the channels `mods` with bin spacing `shift` and virtual shift
/// `offset_hz` (frequency of bin b = b·shift + offset).
pub fn channel_rows(mods: &[ChannelId], shift: f64, offset_hz: f64) -> Table {
    let mut t = Table::new(&[
        "bin",
        "freq_hz",
        "level_db",
        "snr_db",
        "modulation",
        "pilot",
        "a4",
        "r4",
        "dispersion",
        "kurtosis",
        "values",
    ]);
    for m in mods {
        t.push(vec![
            int(m.bin),
            num(m.bin as f64 * shift + offset_hz),
            num(m.level_db),
            num(m.snr_db),
            m.modulation.label().into(),
            yes(m.modulation == ChannelMod::Pilot),
            num(m.abs_coh[2]),
            num(m.rel_coh[2]),
            num(m.dispersion),
            num(m.kurtosis),
            int(m.values),
        ]);
    }
    t
}

/// AOF points (A-1): time, frequency and quality of every block.
pub fn aof_points_table(r: &AofResult) -> Table {
    let mut t = Table::new(&["t_s", "f_hz", "q", "good"]);
    for p in &r.points {
        t.push(vec![
            num(p.t),
            num(p.f),
            format!("{}", p.q),
            yes(f64::from(p.q) >= r.params.min_quality),
        ]);
    }
    t
}

/// AOF histogram (A-3): every bin with points (bin edges and count).
pub fn aof_histogram_table(r: &AofResult) -> Table {
    let h = &r.histogram;
    let bw = h.bin_width();
    let mut t = Table::new(&["f_lo_hz", "f_hi_hz", "f_hz", "count"]);
    for (k, &c) in h.counts.iter().enumerate() {
        if c > 0.0 {
            let lo = h.lo + k as f64 * bw;
            t.push(vec![num(lo), num(lo + bw), num(h.centre(k)), num(c)]);
        }
    }
    t
}

/// AOF tones (A-3): the tones of the histogram mode, with the spacing in every row.
pub fn aof_tones_table(r: &AofResult) -> Table {
    let mut t = Table::new(&["tone_hz", "points", "spacing_hz"]);
    for (f, c) in r.tones.tones.iter().zip(&r.tones.counts) {
        t.push(vec![num(*f), int(c), opt(r.tones.spacing)]);
    }
    t
}

/// Spectrum peaks (SP-2), in the listed order.
pub fn spectrum_peaks_table(p: &[SpectralPeak]) -> Table {
    let mut t = Table::new(&["rank", "freq_hz", "level_db", "prominence_db", "bin"]);
    for (i, p) in p.iter().enumerate() {
        t.push(vec![
            int(i + 1),
            num(p.freq),
            num(p.level_db),
            num(p.prominence_db),
            int(p.bin),
        ]);
    }
    t
}

/// Count freqs grid (D-22): one row per grid line; the histogram peak on it (within half a
/// step), if any. `unit` is the column suffix (`hz` on a Hz scale, else `value`).
pub fn count_freqs_table(g: &GridFit, peaks: &[HistPeak], hz: bool) -> Table {
    let (line, step, peak) = if hz {
        ("line_hz", "step_hz", "peak_hz")
    } else {
        ("line_value", "step_value", "peak_value")
    };
    let mut t = Table::new(&[
        "channel",
        line,
        "occupied",
        peak,
        "peak_prominence",
        "peak_mass",
        step,
        "grid_n",
    ]);
    for (k, l) in g.lines().into_iter().enumerate() {
        let p = peaks
            .iter()
            .filter(|p| (p.pos - l).abs() <= 0.5 * g.step.abs())
            .min_by(|a, b| (a.pos - l).abs().total_cmp(&(b.pos - l).abs()));
        t.push(vec![
            int(k),
            num(l),
            yes(g.channels.contains(&k)),
            opt(p.map(|p| p.pos)),
            opt(p.map(|p| p.prominence)),
            opt(p.map(|p| p.mass)),
            num(g.step),
            int(g.n),
        ]);
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::measure::{BrCandidate, Detector, LineKind};

    fn round_trip(t: &Table) -> Table {
        let csv = t.to_csv();
        assert!(csv.ends_with('\n'));
        assert!(csv.lines().next().unwrap().split(',').count() == t.header.len());
        let back = Table::from_csv(&csv).expect("parse");
        assert_eq!(&back, t, "CSV round trip\n{csv}");
        back
    }

    #[test]
    fn quoting_and_empty_fields_round_trip() {
        let mut t = Table::new(&["a", "b", "c"]);
        t.push(vec!["1.5".into(), "x, \"y\"\nz".into(), String::new()]);
        t.push(vec!["-0.25".into()]);
        let back = round_trip(&t);
        assert_eq!(back.rows[1], vec!["-0.25", "", ""]);
        assert_eq!(back.num(0, "a"), Some(1.5));
        assert_eq!(back.num(1, "c"), None);
        assert!(Table::from_csv("a,b\n\"x").is_err());
        assert!(Table::from_csv("a,b\n1\n").is_err());
        assert!(Table::from_csv("").is_err());
    }

    #[test]
    fn numbers_use_a_point_and_read_back_exactly() {
        for v in [
            0.1,
            1.0 / 3.0,
            2_400.000_000_1,
            -1e-300,
            123_456_789.123,
            f64::INFINITY,
        ] {
            let s = num(v);
            assert!(!s.contains(','), "{s}");
            assert_eq!(s.parse::<f64>().unwrap(), v);
        }
        assert_eq!(num(f64::NAN), "");
        assert_eq!(num(f64::NEG_INFINITY), "-inf");
        assert_eq!(opt(None), "");
    }

    fn cand(br: f64, det: Detector) -> BrCandidate {
        BrCandidate {
            br,
            score_db: 21.5,
            prominence_db: 18.25,
            snr_db: Some(30.125),
            uncertainty: None,
            detector: det,
            both: true,
            kind: LineKind::Clock,
        }
    }

    #[test]
    fn adp_table_round_trip() {
        let best = cand(2_400.000_123, Detector::Envelope);
        let frame = BrCandidate {
            kind: LineKind::BurstFrame,
            ..cand(2.25, Detector::Envelope)
        };
        let r = AdpResult {
            best: Some(best),
            confidence: 0.87,
            candidates: vec![best, cand(1200.5, Detector::MfskClock), frame],
            periodicity: None,
            activity: None,
            range: (0, 8000),
            band: (100.0, 3000.0),
            carriers_removed: Vec::new(),
        };
        let t = round_trip(&adp_table(&r));
        assert_eq!(t.rows.len(), 3);
        assert_eq!(t.get(0, "kind"), Some("clock"));
        assert_eq!(t.get(2, "kind"), Some("burst/frame period"));
        assert_eq!(t.header.last().map(String::as_str), Some("kind"));
        assert_eq!(t.num(0, "br_bd"), Some(2_400.000_123));
        assert_eq!(t.get(0, "best"), Some("1"));
        assert_eq!(t.num(0, "confidence"), Some(0.87));
        assert_eq!(t.get(1, "best"), Some("0"));
        assert_eq!(t.get(1, "detector"), Some("MFSK clock"));
        assert_eq!(t.get(0, "uncertainty_bd"), Some(""));
    }

    #[test]
    fn freq_table_of_a_measured_tone_round_trips() {
        // A real measurement on a synthetic tone (sa-gen) with a known frequency.
        let sr = 8000.0;
        let sig = sa_core::Signal::new(sa_gen::tone(sr, 8000, 1234.5, 0.5, 0.0), sr, "t");
        let m = crate::measure::measure_freq(
            &sig,
            &sa_core::Selection::default().with_freq(1000.0, 1500.0),
            &sa_dsp::no_progress,
        )
        .expect("measure");
        let t = round_trip(&freq_table(&m, sr));
        let f = t.num(0, "freq_hz").unwrap();
        assert!((f - 1234.5).abs() < 0.01, "{f}");
        assert_eq!(f, m.line.freq);
        assert_eq!(t.get(0, "status"), Some("ok"));
        assert_eq!(t.num(0, "end_s"), Some(m.range.1 as f64 / sr));
    }

    #[test]
    fn ct_table_round_trip() {
        let c = CtCandidate {
            am: 0.912,
            sr: 8000.0,
            lu: 64,
            lg: 16,
            ls: 80,
            br: 100.0,
            shift: 125.0,
            k: 0.25,
            apex: 17.5,
            phase: 0.3,
            positive: true,
            symbols: 40,
            ls_frac: 80.0,
        };
        let t = round_trip(&ct_table(&[c, CtCandidate { lg: 13, ..c }]));
        assert_eq!(t.get(0, "k_frac"), Some("1/4"));
        assert_eq!(t.get(1, "k_frac"), Some("13/64"));
        assert_eq!(t.num(0, "am"), Some(0.912));
        assert_eq!(t.num(1, "lu"), Some(64.0));
        assert_eq!(t.get(0, "rank"), Some("1"));
    }

    #[test]
    fn channel_table_round_trip() {
        let m = ChannelId {
            bin: -3,
            modulation: ChannelMod::Pi4Dqpsk,
            dispersion: 0.05,
            abs_coh: [0.1, 0.2, 0.3, 0.4],
            abs_omega: [0.0; 4],
            rel_coh: [0.5, 0.6, 0.97, 0.8],
            rel4_phase: 3.1,
            level_db: -1.25,
            snr_db: f64::NAN,
            kurtosis: 1.01,
            kurtosis_se: 0.01,
            values: 400,
            tracked: false,
        };
        let p = ChannelId {
            bin: 5,
            modulation: ChannelMod::Pilot,
            ..m
        };
        let t = round_trip(&channel_rows(&[m, p], 62.5, 1500.0));
        assert_eq!(t.num(0, "freq_hz"), Some(-3.0 * 62.5 + 1500.0));
        assert_eq!(t.get(0, "modulation"), Some("π/4-DQPSK"));
        assert_eq!(t.get(0, "snr_db"), Some(""));
        assert_eq!(t.num(0, "r4"), Some(0.97));
        assert_eq!(t.get(1, "pilot"), Some("1"));
    }

    #[test]
    fn aof_tables_round_trip() {
        // AOF of a synthetic 2-FSK with tones 1000 / 1400 Hz.
        let sr = 8000.0;
        let x = sa_gen::fsk(&sa_gen::FskParams {
            sample_rate: sr,
            carrier: 1200.0,
            shift: 400.0,
            levels: 2,
            baud: 100.0,
            len: 16_000,
            amp: 0.5,
            complex: false,
            seed: 7,
        });
        let sig = sa_core::Signal::new(x, sr, "fsk");
        let sel = sa_core::Selection::default().with_freq(800.0, 1600.0);
        let p = crate::fsk::aof::default_params(sr, Some(100.0));
        let r = crate::fsk::aof::aof(&sig, &sel, &p, &sa_dsp::no_progress).expect("aof");
        let pts = round_trip(&aof_points_table(&r));
        assert_eq!(pts.rows.len(), r.points.len());
        assert_eq!(pts.num(3, "t_s"), Some(r.points[3].t));
        assert_eq!(
            pts.get(3, "q").and_then(|s| s.parse::<f32>().ok()),
            Some(r.points[3].q)
        );
        let h = round_trip(&aof_histogram_table(&r));
        let total: f64 = (0..h.rows.len()).filter_map(|i| h.num(i, "count")).sum();
        assert!((total - r.histogram.counts.iter().sum::<f64>()).abs() < 1e-9);
        let tones = round_trip(&aof_tones_table(&r));
        assert_eq!(tones.rows.len(), r.tones.tones.len());
        assert!(tones.rows.len() >= 2, "{:?}", r.tones);
        let f0 = tones.num(0, "tone_hz").unwrap();
        assert!((f0 - 1000.0).abs() < 10.0, "{f0}");
    }

    #[test]
    fn spectrum_peaks_round_trip() {
        let p = [
            SpectralPeak {
                freq: 1_800.123_456,
                level_db: -3.5,
                prominence_db: 40.25,
                bin: 3687,
            },
            SpectralPeak {
                freq: 600.0,
                level_db: -60.0,
                prominence_db: 6.0,
                bin: 1229,
            },
        ];
        let t = round_trip(&spectrum_peaks_table(&p));
        assert_eq!(t.num(0, "freq_hz"), Some(1_800.123_456));
        assert_eq!(t.num(1, "bin"), Some(1229.0));
        assert_eq!(t.get(1, "rank"), Some("2"));
    }

    #[test]
    fn count_freqs_grid_round_trip() {
        // Dwells on 1000, 1100, 1300, 1400 Hz (channel 2 empty) with a little noise.
        let mut rng = 12345u64;
        let mut x = Vec::new();
        for k in 0..2000 {
            let l = [1000.0, 1100.0, 1300.0, 1400.0][k % 4];
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            x.push((l + 4.0 * ((rng >> 11) as f64 / (1u64 << 53) as f64 - 0.5)) as f32);
        }
        let c = crate::fsk::histogram::count_freqs_values(&x, 1000.0, 1400.0).expect("count");
        assert_eq!(c.grid.n, 5);
        let t = round_trip(&count_freqs_table(&c.grid, &c.peaks, true));
        assert_eq!(t.rows.len(), c.grid.n);
        assert_eq!(t.num(0, "grid_n"), Some(c.grid.n as f64));
        assert_eq!(t.num(1, "line_hz"), Some(c.grid.start + c.grid.step));
        let occupied = (0..t.rows.len())
            .filter(|&i| t.get(i, "occupied") == Some("1"))
            .count();
        assert_eq!(occupied, c.grid.channels.len());
        assert_eq!(occupied, 4);
        assert!(t.num(0, "peak_hz").is_some());
        assert_eq!(t.get(2, "occupied"), Some("0"));
        let u = count_freqs_table(&c.grid, &c.peaks, false);
        assert!(u.col("line_value").is_some() && u.col("line_hz").is_none());
    }
}
