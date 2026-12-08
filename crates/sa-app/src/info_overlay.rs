//! SA's "Info" overlay (UI-1, SA help 6.0.6.1 / 6.0.6.3) and the shared "last measurement"
//! values Br and Sc.
//!
//! The overlay is a semi-transparent text block in the upper-right corner of every sonogram
//! window: `Fu, Fc, Fl, dF` (H markers), `t1, t2, dT, S` (V markers), then `Br` (last
//! Measurement of Freq / ADP / any Br measurement in a working window; 33.33 by default) and
//! `Sc` (last Measurement of Freq in the Harmonics window; the window's Fc until measured).
//! Br and Sc are session-wide ([`Shared`]); modules take them as defaults when they open, and
//! Windows › CloseAllWindows resets them. The per-document `SignalParams` (G-5) are kept and
//! still propagate to derived documents; the overlay is only the SA-style display and editor.
//!
//! Every module window draws its Info block with [`panel`] (placement and background): the
//! sonogram / Harmonics windows put editable `label = value` rows into it, the WaveForm / VMW
//! windows plain text lines ([`paint_lines`]).

use eframe::egui::{self, Color32, Rect, Vec2, pos2};
use sa_core::format::format_mmss;
use sa_core::{ParamSource, Selection, SignalParams};

use crate::plot_util::{HZ_DEC, HZ_DEC_FINE, fmt_freq, fmt_freq_upto};

/// SA's Br before any measurement (help item193: "Br is equal 33.33 Hz by default").
pub const DEFAULT_BR: f64 = 33.33;

/// Session-wide last measurements (SA help 6.0.6.3). The whole API: read `br` / `sc`, write
/// with [`Shared::set_br`] / [`Shared::set_sc`], give them to a document whose module opens
/// with [`Shared::apply_to`], reset with `Shared::default()` (CloseAllWindows).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shared {
    /// Last measured Br (Hz / Bd).
    pub br: f64,
    /// `true` once Br was measured or entered in this session (else `br` is the default).
    pub br_set: bool,
    /// Last carrier measured in the Harmonics window (`None`: not measured yet).
    pub sc: Option<f64>,
}

impl Default for Shared {
    fn default() -> Self {
        Shared {
            br: DEFAULT_BR,
            br_set: false,
            sc: None,
        }
    }
}

impl Shared {
    /// A new Br measurement ("any other new measurement will re-write the previous one").
    pub fn set_br(&mut self, br: f64) {
        if br.is_finite() && br > 0.0 {
            self.br = br;
            self.br_set = true;
        }
    }

    /// A new carrier measurement of the Harmonics window.
    pub fn set_sc(&mut self, sc: f64) {
        if sc.is_finite() {
            self.sc = Some(sc);
        }
    }

    /// Write the session's values into the parameters of the document a module opens on
    /// (SA: "the remembered values are used as default settings"; G-5 then propagates them):
    /// a measured Br, and with `carrier` the Sc, with source [`ParamSource::Session`]. As in
    /// SA the global last measurement wins: it overwrites the document's Measured / ADP /
    /// Manual value too; nothing is written while the session has no measurement. A value
    /// intrinsic to the signal ([`ParamSource::Derived`], e.g. the ISD corrector's output) is
    /// never overwritten. Returns `true` if something changed.
    pub fn apply_to(&self, p: &mut SignalParams, carrier: bool) -> bool {
        let keep = |v: Option<sa_core::Param>, new: f64| {
            v.is_some_and(|v| {
                v.source.is_intrinsic() || (v.source == ParamSource::Session && v.value == new)
            })
        };
        let mut changed = false;
        if self.br_set && !keep(p.baud_rate, self.br) {
            p.set_baud_rate(Some(self.br), ParamSource::Session);
            changed = true;
        }
        if carrier
            && let Some(sc) = self.sc
            && !keep(p.carrier, sc)
        {
            p.set_carrier(Some(sc), ParamSource::Session);
            changed = true;
        }
        changed
    }

    /// Br a module copies when it opens on a document with parameters `p` (spec §3.3;
    /// WaveForm's LPF, PhasePlane's and FSK dem's BR, AOF's block): a Br intrinsic to the
    /// signal ([`ParamSource::Derived`]), else the session's last measured Br — any other Br
    /// of the document never overrides it (SA has only the global value). `None` while
    /// neither exists: the module uses [`DEFAULT_BR`] and waits for a real one.
    pub fn br_at_open(&self, p: &SignalParams) -> Option<f64> {
        intrinsic(p.baud_rate)
            .filter(|v| *v > 0.0)
            .or(self.br_set.then_some(self.br))
    }

    /// Carrier a module copies when it opens on a document with parameters `p` (PhasePlane's
    /// Carrier): a carrier intrinsic to the signal, else the session's Sc (last measurement in
    /// the Harmonics window); `None` while neither exists (the module falls back to the centre
    /// of the H markers).
    pub fn sc_at_open(&self, p: &SignalParams) -> Option<f64> {
        intrinsic(p.carrier).or(self.sc)
    }
}

/// The value of `p` if it is intrinsic to the signal ([`ParamSource::Derived`]) and finite.
fn intrinsic(p: Option<sa_core::Param>) -> Option<f64> {
    p.filter(|p| p.source.is_intrinsic() && p.value.is_finite())
        .map(|p| p.value)
}

/// Which line of the overlay a value is (Br and Sc are editable).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Line {
    /// Upper H marker.
    Fu,
    /// Centre between the H markers.
    Fc,
    /// Lower H marker.
    Fl,
    /// Band between the H markers.
    DF,
    /// Left V marker.
    T1,
    /// Right V marker.
    T2,
    /// Interval between the V markers.
    DT,
    /// 1 / dT.
    S,
    /// Last Br.
    Br,
    /// Last carrier from the Harmonics window.
    Sc,
    /// DC offset removed from this document (U-1); only shown when there is one.
    Dc,
}

impl Line {
    /// Label as in SA.
    pub fn label(self) -> &'static str {
        match self {
            Line::Fu => "Fu",
            Line::Fc => "Fc",
            Line::Fl => "Fl",
            Line::DF => "dF",
            Line::T1 => "t1",
            Line::T2 => "t2",
            Line::DT => "dT",
            Line::S => "S",
            Line::Br => "Br",
            Line::Sc => "Sc",
            Line::Dc => "DC",
        }
    }

    /// Hover hint.
    pub fn hint(self) -> &'static str {
        match self {
            Line::Fu => "Frequency of the upper H marker",
            Line::Fc => "Centre between the H markers",
            Line::Fl => "Frequency of the lower H marker",
            Line::DF => "Band between the H markers",
            Line::T1 => "Time of the left V marker",
            Line::T2 => "Time of the right V marker",
            Line::DT => "Interval between the V markers",
            Line::S => "Speed: 1 / dT",
            Line::Br => {
                "Br: the last Measurement of Freq / ADP / Br measurement of this session \
                 (33.33 by default). Opening PhasePlane, FSK dem or WaveForm takes it as the \
                 default BR / LPF. Click to edit."
            }
            Line::Sc => {
                "Sc: the last Measurement of Freq in the Harmonics (X^N) window (this window's \
                 Fc until then). Opening PhasePlane takes it as the Carrier. Click to edit."
            }
            Line::Dc => {
                "DC offset removed from this record (Remove DC offset, or Open file with \
                 \"Remove DC offset\"): the exact mean, of I and Q separately for I/Q, in the \
                 units of the samples (full scale = 1 for a recording, Hz for a frequency \
                 trace such as the phase detector's output)"
            }
        }
    }
}

/// A frequency / number as SA shows it: up to `dec` decimals, trailing zeros removed.
pub fn num(v: f64, dec: usize) -> String {
    if !v.is_finite() {
        return "-".into();
    }
    let s = format!("{v:.dec$}");
    let s = if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    };
    if s == "-0" { "0".into() } else { s }
}

/// One DC value: 4 decimals from 0.001 up, else 3 significant digits in exponent form.
fn dc_value(v: f64, sign: bool) -> String {
    let s = if v != 0.0 && v.abs() < 1e-3 {
        format!("{v:.2e}")
    } else {
        num(v, 4)
    };
    if sign && !s.starts_with('-') && s != "0" {
        format!("+{s}")
    } else {
        s
    }
}

/// Value of the `DC` line (U-1) in the units of the samples: `-0.0123` for a real record,
/// `I -0.01, Q +0.02` for I/Q.
pub fn dc_text(dc: &sa_dsp::dc::DcOffset) -> String {
    match dc.q {
        None => dc_value(dc.i, false),
        Some(q) => format!("I {}, Q {}", dc_value(dc.i, true), dc_value(q, true)),
    }
}

/// A marker time as SA shows `t1` / `t2`: `MM:SS.mmm`.
pub fn time_ms(t: f64) -> String {
    let s = format_mmss(t);
    // "MM:SS.mmm.uuu" → "MM:SS.mmm".
    match s.rfind('.') {
        Some(i) if s[..i].contains('.') => s[..i].to_string(),
        _ => s,
    }
}

/// The overlay lines for selection `sel` of a signal at `sr`. Without H markers the band
/// lines show the whole band `full` (SA: markers combined); without V markers the time lines
/// show `-`. `Sc` shows Fc until a carrier was measured.
pub fn lines(sel: &Selection, sr: f64, full: (f64, f64), shared: &Shared) -> Vec<(Line, String)> {
    let (lo, hi) = sel.freq.map(|(a, b)| (a.min(b), a.max(b))).unwrap_or(full);
    let fc = (lo + hi) / 2.0;
    let mut out = vec![
        (Line::Fu, fmt_freq(hi, HZ_DEC)),
        (Line::Fc, fmt_freq(fc, HZ_DEC)),
        (Line::Fl, fmt_freq(lo, HZ_DEC)),
        (Line::DF, fmt_freq(hi - lo, HZ_DEC)),
    ];
    match sel.time {
        Some((s, e)) if sr > 0.0 => {
            let (t0, t1) = (s.min(e) as f64 / sr, s.max(e) as f64 / sr);
            let dt = t1 - t0;
            out.push((Line::T1, time_ms(t0)));
            out.push((Line::T2, time_ms(t1)));
            out.push((Line::DT, format_mmss(dt)));
            out.push((
                Line::S,
                fmt_freq(if dt > 0.0 { 1.0 / dt } else { 0.0 }, HZ_DEC_FINE),
            ));
        }
        // V markers off: shown combined at the start, as SA shows combined markers
        // (t1 = t2, dT = 0, S = 0).
        _ => {
            out.push((Line::T1, time_ms(0.0)));
            out.push((Line::T2, time_ms(0.0)));
            out.push((Line::DT, format_mmss(0.0)));
            out.push((Line::S, fmt_freq(0.0, HZ_DEC_FINE)));
        }
    }
    // Br as SA shows it (33.33 by default), a measured Br with up to 3 decimals.
    out.push((Line::Br, fmt_freq_upto(shared.br, HZ_DEC_FINE)));
    out.push((Line::Sc, fmt_freq(shared.sc.unwrap_or(fc), HZ_DEC)));
    out
}

/// The overlay lines of the Harmonics window `(q)` (X^N of `n` relative to `carrier`): its
/// frequencies are "complex" `N·(f − carrier)` (SA help item95), so `Fu`, `Fc`, `Fl` also
/// show the frequency of the original they come from, `carrier + f/N` (`200 → 1800.00`),
/// and `dF` the original band `dF/N`. Without a measurement `Sc` is the real frequency of
/// `Fc` (with the H markers off: the carrier field), not the `(q)` centre 0 Hz.
pub fn harmonics_lines(
    sel: &Selection,
    sr: f64,
    full: (f64, f64),
    shared: &Shared,
    carrier: f64,
    n: u32,
) -> Vec<(Line, String)> {
    let real = |f: f64| sa_analysis::involution::carrier_of_line(carrier, n, f);
    let (lo, hi) = sel.freq.map(|(a, b)| (a.min(b), a.max(b))).unwrap_or(full);
    let nf = f64::from(n.max(1));
    lines(sel, sr, full, shared)
        .into_iter()
        .map(|(l, v)| {
            let v = match l {
                Line::Fu => format!("{v} → {}", fmt_freq(real(hi), HZ_DEC)),
                Line::Fc => format!("{v} → {}", fmt_freq(real((lo + hi) / 2.0), HZ_DEC)),
                Line::Fl => format!("{v} → {}", fmt_freq(real(lo), HZ_DEC)),
                Line::DF => format!("{v} → {}", fmt_freq((hi - lo) / nf, HZ_DEC)),
                Line::Sc => fmt_freq(shared.sc.unwrap_or(real((lo + hi) / 2.0)), HZ_DEC),
                _ => v,
            };
            (l, v)
        })
        .collect()
}

/// The exact value behind an editable line (Br, Sc) of [`lines`] / [`harmonics_lines`]
/// (`harm`: `(carrier, N)` of a Harmonics window), so the in-place editor opens with every
/// digit instead of the rounded display (U-16). `None` for the other lines.
pub fn edit_value(
    line: Line,
    sel: &Selection,
    full: (f64, f64),
    shared: &Shared,
    harm: Option<(f64, u32)>,
) -> Option<f64> {
    let (lo, hi) = sel.freq.map(|(a, b)| (a.min(b), a.max(b))).unwrap_or(full);
    let fc = (lo + hi) / 2.0;
    match line {
        Line::Br => Some(shared.br),
        Line::Sc => Some(shared.sc.unwrap_or(match harm {
            Some((carrier, n)) => sa_analysis::involution::carrier_of_line(carrier, n, fc),
            None => fc,
        })),
        _ => None,
    }
}

/// Background of the Info block.
const PANEL_BG: Color32 = Color32::from_black_alpha(110);

/// The Info block of `size` in the upper-right corner of `plot`, background painted; `None`
/// (nothing painted) when it does not fit.
pub fn panel(painter: &egui::Painter, plot: Rect, size: Vec2) -> Option<Rect> {
    let rect = Rect::from_min_size(pos2(plot.right() - size.x - 8.0, plot.top() + 6.0), size);
    if !plot.contains_rect(rect) {
        return None;
    }
    painter.rect_filled(rect, 3.0, PANEL_BG);
    Some(rect)
}

/// An Info block of plain text lines (WaveForm / VMW), monospace so the values line up.
pub fn paint_lines(painter: &egui::Painter, plot: Rect, lines: &[String]) {
    if lines.is_empty() {
        return;
    }
    let font = egui::FontId::monospace(12.0);
    let galleys: Vec<_> = lines
        .iter()
        .map(|l| painter.layout_no_wrap(l.clone(), font.clone(), Color32::WHITE))
        .collect();
    let w = galleys.iter().map(|g| g.size().x).fold(0.0, f32::max) + 12.0;
    let lh = galleys.first().map_or(14.0, |g| g.size().y);
    let h = lh * galleys.len() as f32 + 8.0;
    let Some(r) = panel(painter, plot, Vec2::new(w, h)) else {
        return;
    };
    for (k, g) in galleys.into_iter().enumerate() {
        painter.galley(
            pos2(r.left() + 6.0, r.top() + 4.0 + k as f32 * lh),
            g,
            Color32::WHITE,
        );
    }
}

/// Parse a typed value (`,` accepted as the decimal separator, as in SA's Russian locale).
pub fn parse_value(s: &str) -> Option<f64> {
    s.trim()
        .replace(',', ".")
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_line_text() {
        use sa_dsp::dc::DcOffset;
        assert_eq!(
            dc_text(&DcOffset {
                i: -0.0123,
                q: None
            }),
            "-0.0123"
        );
        assert_eq!(dc_text(&DcOffset { i: 0.25, q: None }), "0.25");
        assert_eq!(dc_text(&DcOffset { i: 0.0, q: None }), "0");
        assert_eq!(dc_text(&DcOffset { i: 3.2e-6, q: None }), "3.20e-6");
        assert_eq!(
            dc_text(&DcOffset {
                i: -0.01,
                q: Some(0.02)
            }),
            "I -0.01, Q +0.02"
        );
        assert_eq!(
            dc_text(&DcOffset {
                i: 0.0,
                q: Some(-4.5e-5)
            }),
            "I 0, Q -4.50e-5"
        );
    }

    #[test]
    fn number_and_time_format() {
        assert_eq!(num(1771.5, 2), "1771.5");
        assert_eq!(num(3086.0, 2), "3086");
        assert_eq!(num(33.333, 2), "33.33");
        assert_eq!(num(-1962.0, 2), "-1962");
        assert_eq!(num(-0.001, 2), "0");
        assert_eq!(num(f64::NAN, 2), "-");
        assert_eq!(time_ms(8.64), "00:08.640");
        assert_eq!(time_ms(57.664), "00:57.664");
    }

    /// U-16: the editor's value is the exact Br / Sc (also the Harmonics real Fc).
    #[test]
    fn edit_value_is_exact() {
        let sel = Selection::default().with_freq(80.0, 120.0);
        let mut sh = Shared::default();
        let full = (-1375.0, 1375.0);
        assert_eq!(
            edit_value(Line::Br, &sel, full, &sh, None),
            Some(DEFAULT_BR)
        );
        assert_eq!(edit_value(Line::Sc, &sel, full, &sh, None), Some(100.0));
        assert_eq!(
            edit_value(Line::Sc, &sel, full, &sh, Some((1750.0, 2))),
            Some(1800.0)
        );
        assert_eq!(edit_value(Line::Fc, &sel, full, &sh, None), None);
        sh.set_br(1_199.901_39);
        sh.set_sc(1_800.123_456);
        assert_eq!(
            edit_value(Line::Br, &sel, full, &sh, None),
            Some(1_199.901_39)
        );
        assert_eq!(
            edit_value(Line::Sc, &sel, full, &sh, Some((1750.0, 2))),
            Some(1_800.123_456)
        );
    }

    #[test]
    fn harmonics_overlay_shows_original_frequencies() {
        // X^2 relative to 1750 Hz; H markers around the line 2·(1800 − 1750) = 100 Hz.
        let sel = Selection::default().with_freq(80.0, 120.0);
        let sh = Shared::default();
        let l = harmonics_lines(&sel, 2750.0, (-1375.0, 1375.0), &sh, 1750.0, 2);
        let get = |k: Line| l.iter().find(|(a, _)| *a == k).unwrap().1.clone();
        assert_eq!(get(Line::Fc), "100.00 → 1800.00");
        assert_eq!(get(Line::Fu), "120.00 → 1810.00");
        assert_eq!(get(Line::Fl), "80.00 → 1790.00");
        assert_eq!(get(Line::DF), "40.00 → 20.00");
        // Sc before a measurement: the real frequency of Fc, not the (q) centre.
        assert_eq!(get(Line::Sc), "1800.00");
        let none = harmonics_lines(
            &Selection::default(),
            2750.0,
            (-1375.0, 1375.0),
            &sh,
            1750.0,
            2,
        );
        assert_eq!(
            none.iter().find(|(a, _)| *a == Line::Sc).unwrap().1,
            "1750.00"
        );
        let mut sh = sh;
        sh.set_sc(1801.5);
        let l = harmonics_lines(&sel, 2750.0, (-1375.0, 1375.0), &sh, 1750.0, 2);
        assert_eq!(l.iter().find(|(a, _)| *a == Line::Sc).unwrap().1, "1801.50");
    }

    #[test]
    fn overlay_lines_like_sa() {
        let sr = 8000.0;
        let sel = Selection::default()
            .with_freq(457.0, 3086.0)
            .with_time((8.64 * sr) as usize, (34.026 * sr) as usize);
        let sh = Shared::default();
        let l = lines(&sel, sr, (0.0, 4000.0), &sh);
        let get = |k: Line| l.iter().find(|(x, _)| *x == k).unwrap().1.clone();
        assert_eq!(l.len(), 10);
        assert_eq!(get(Line::Fu), "3086.00");
        assert_eq!(get(Line::Fc), "1771.50");
        assert_eq!(get(Line::Fl), "457.00");
        assert_eq!(get(Line::DF), "2629.00");
        assert_eq!(get(Line::T1), "00:08.640");
        assert_eq!(get(Line::T2), "00:34.026");
        assert_eq!(get(Line::DT), "00:25.386.000");
        assert_eq!(get(Line::S), "0.039");
        assert_eq!(get(Line::Br), "33.33");
        let mut measured = sh;
        measured.set_br(1199.90139);
        let br = |s: &Shared| {
            lines(&sel, sr, (0.0, 4000.0), s)
                .into_iter()
                .find(|(x, _)| *x == Line::Br)
                .unwrap()
                .1
        };
        assert_eq!(br(&measured), "1199.901");
        measured.set_br(2400.0);
        assert_eq!(br(&measured), "2400.00");
        // Sc = Fc until measured.
        assert_eq!(get(Line::Sc), "1771.50");
        // No markers: the whole band, no times.
        let l = lines(&Selection::default(), sr, (0.0, 4000.0), &sh);
        assert_eq!(l[0].1, "4000.00");
        assert_eq!(l[4].1, "00:00.000");
        assert_eq!(l[6].1, "00:00.000.000");
        assert_eq!(l[7].1, "0.000");
    }

    #[test]
    fn shared_values_last_measurement_wins() {
        let mut s = Shared::default();
        assert_eq!(s.br, DEFAULT_BR);
        let none = SignalParams::default();
        assert_eq!(s.br_at_open(&none), None);
        assert_eq!(s.sc_at_open(&none), None);
        s.set_br(2400.0);
        s.set_br(f64::NAN);
        s.set_br(-1.0);
        assert_eq!(s.br, 2400.0);
        assert_eq!(s.br_at_open(&none), Some(2400.0));
        assert_eq!(s.sc, None);
        s.set_sc(1800.5);
        s.set_sc(f64::INFINITY);
        assert_eq!(s.sc, Some(1800.5));
        assert_eq!(s.sc_at_open(&none), Some(1800.5));
        assert_eq!(parse_value(" 7777,77 "), Some(7777.77));
        assert_eq!(parse_value("x"), None);
        assert_eq!(parse_value("inf"), None);
        // apply_to: the session's measurement overwrites any value of the document (Measured
        // / ADP / Manual / an older Session one), with source Session (SA: global last
        // measurement wins).
        let mut other = SignalParams::default();
        assert!(s.apply_to(&mut other, true));
        assert_eq!(other.baud_rate.unwrap().value, 2400.0);
        assert_eq!(other.baud_rate.unwrap().source, ParamSource::Session);
        assert_eq!(other.carrier.unwrap().value, 1800.5);
        let mut own = SignalParams::default();
        own.set_baud_rate(Some(1200.0), ParamSource::Adp);
        own.set_carrier(Some(1000.0), ParamSource::Measured);
        assert!(s.apply_to(&mut own, true));
        assert_eq!(own.baud_rate.unwrap().value, 2400.0);
        assert_eq!(own.baud_rate.unwrap().source, ParamSource::Session);
        assert_eq!(own.carrier.unwrap().value, 1800.5);
        assert_eq!(own.carrier.unwrap().source, ParamSource::Session);
        // Without `carrier` only Br is written.
        let mut manual = SignalParams::default();
        manual.set_baud_rate(Some(50.0), ParamSource::Manual);
        manual.set_carrier(Some(1000.0), ParamSource::Adp);
        assert!(s.apply_to(&mut manual, false));
        assert_eq!(manual.baud_rate.unwrap().value, 2400.0);
        assert_eq!(manual.carrier.unwrap().value, 1000.0);
        // Already the session's values: no change; a newer measurement replaces them.
        assert!(!s.apply_to(&mut other, true));
        s.set_br(75.0);
        assert!(s.apply_to(&mut other, false));
        assert_eq!(other.baud_rate.unwrap().value, 75.0);
        // Not measured yet: nothing is written, the document keeps its values.
        assert!(!Shared::default().apply_to(&mut own, true));
        assert_eq!(own.baud_rate.unwrap().value, 2400.0);
        // CloseAllWindows resets the session values.
        s = Shared::default();
        assert!(!s.br_set && s.sc.is_none());
        assert_eq!(s.br_at_open(&none), None);
    }

    /// Values intrinsic to the signal (ISD corrector output) are never replaced by the
    /// session's Br / Sc, and modules take them.
    #[test]
    fn derived_values_are_not_overridden() {
        let mut s = Shared::default();
        s.set_br(1199.9);
        s.set_sc(1800.0);
        let mut isd = SignalParams::default();
        isd.set_baud_rate(Some(2400.0), ParamSource::Derived);
        isd.set_carrier(Some(0.02), ParamSource::Derived);
        let before = isd;
        assert!(!s.apply_to(&mut isd, true));
        assert_eq!(isd, before);
        assert_eq!(s.br_at_open(&isd), Some(2400.0));
        assert_eq!(s.sc_at_open(&isd), Some(0.02));
        // Only the carrier is intrinsic: Br from the session.
        let mut half = SignalParams::default();
        half.set_baud_rate(Some(1200.0), ParamSource::Adp);
        half.set_carrier(Some(0.02), ParamSource::Derived);
        assert_eq!(s.br_at_open(&half), Some(1199.9));
        assert_eq!(s.sc_at_open(&half), Some(0.02));
        assert!(s.apply_to(&mut half, true));
        assert_eq!(half.baud_rate.unwrap().value, 1199.9);
        assert_eq!(half.carrier.unwrap().value, 0.02);
        // Nothing measured: the intrinsic values still.
        assert_eq!(Shared::default().br_at_open(&isd), Some(2400.0));
    }
}
