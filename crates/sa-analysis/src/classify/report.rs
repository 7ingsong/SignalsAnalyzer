//! K-3 / K-5 text report of a [`ClassifyResult`]: `sa classify` prints it, the app's Classify
//! window copies it (one format for both).

use std::fmt::Write;

use super::ClassifyResult;

fn hz(v: f64) -> String {
    format!("{v:.2} Hz")
}

impl ClassifyResult {
    /// The text report: `Class: PSK-8 (0.82)`, the selection (and how it was chosen), the
    /// warnings, the parameters, the ranked classes with their evidence, the tools not run and
    /// the timings (one item per line, newline-terminated).
    pub fn report(&self) -> String {
        let mut out = String::new();
        // Writing to a String never fails.
        let _ = self.write_report(&mut out);
        out
    }

    fn write_report(&self, out: &mut String) -> std::fmt::Result {
        let r = self;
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
        writeln!(out, "Timings: {}", r.timings_line())?;
        Ok(())
    }

    /// The stage timings on one line: `selection 0 ms, features 2 ms, …, total 54 ms`.
    pub fn timings_line(&self) -> String {
        self.timings
            .iter()
            .map(|t| format!("{} {:.0} ms", t.stage, t.ms))
            .collect::<Vec<_>>()
            .join(", ")
    }
}
