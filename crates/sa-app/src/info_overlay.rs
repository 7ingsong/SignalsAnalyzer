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
    /// a measured Br, and with `carrier` the Sc, with source [`ParamSource::Session`]. A value
    /// of the document's own (Measured / ADP / Manual) is never overwritten; only an unset
    /// value or an older session value is. Returns `true` if something changed.
    pub fn apply_to(&self, p: &mut SignalParams, carrier: bool) -> bool {
        let replaceable = |v: Option<sa_core::Param>, new: f64| match v {
            None => true,
            Some(v) => v.source == ParamSource::Session && v.value != new,
        };
        let mut changed = false;
        if self.br_set && replaceable(p.baud_rate, self.br) {
            p.set_baud_rate(Some(self.br), ParamSource::Session);
            changed = true;
        }
        if carrier
            && let Some(sc) = self.sc
            && replaceable(p.carrier, sc)
        {
            p.set_carrier(Some(sc), ParamSource::Session);
            changed = true;
        }
        changed
    }

    /// Br a module copies when it opens (spec §3.3; WaveForm's LPF, PhasePlane's and FSK
    /// dem's BR): the document's own Br (Measured / ADP / Manual), else the session's last
    /// measured Br (the same precedence as [`Shared::apply_to`]). `None` when there is
    /// neither: the module shows [`DEFAULT_BR`] and waits for a real one.
    pub fn br_at_open(&self, p: &SignalParams) -> Option<f64> {
        let mut q = *p;
        self.apply_to(&mut q, false);
        q.baud_rate
            .map(|b| b.value)
            .filter(|v| v.is_finite() && *v > 0.0)
    }

    /// Carrier a module copies when it opens (PhasePlane's Carrier): the document's own, else
    /// the session's Sc (last measurement in the Harmonics window); `None` when there is
    /// neither.
    pub fn sc_at_open(&self, p: &SignalParams) -> Option<f64> {
        let mut q = *p;
        self.apply_to(&mut q, true);
        q.carrier.map(|c| c.value).filter(|v| v.is_finite())
    }

    /// Br for a module that opens: the session value once set, else the document's, else
    /// the default.
    pub fn br_for(&self, doc: Option<f64>) -> f64 {
        if self.br_set {
            self.br
        } else {
            doc.unwrap_or(self.br)
        }
    }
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
        (Line::Fu, num(hi, 2)),
        (Line::Fc, num(fc, 2)),
        (Line::Fl, num(lo, 2)),
        (Line::DF, num(hi - lo, 2)),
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
                if dt > 0.0 {
                    num(1.0 / dt, 2)
                } else {
                    "0".into()
                },
            ));
        }
        // V markers off: shown combined at the start, as SA shows combined markers
        // (t1 = t2, dT = 0, S = 0).
        _ => {
            out.push((Line::T1, time_ms(0.0)));
            out.push((Line::T2, time_ms(0.0)));
            out.push((Line::DT, format_mmss(0.0)));
            out.push((Line::S, "0".into()));
        }
    }
    out.push((Line::Br, num(shared.br, 2)));
    out.push((Line::Sc, num(shared.sc.unwrap_or(fc), 2)));
    out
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
        assert_eq!(get(Line::Fu), "3086");
        assert_eq!(get(Line::Fc), "1771.5");
        assert_eq!(get(Line::Fl), "457");
        assert_eq!(get(Line::DF), "2629");
        assert_eq!(get(Line::T1), "00:08.640");
        assert_eq!(get(Line::T2), "00:34.026");
        assert_eq!(get(Line::DT), "00:25.386.000");
        assert_eq!(get(Line::S), "0.04");
        assert_eq!(get(Line::Br), "33.33");
        // Sc = Fc until measured.
        assert_eq!(get(Line::Sc), "1771.5");
        // No markers: the whole band, no times.
        let l = lines(&Selection::default(), sr, (0.0, 4000.0), &sh);
        assert_eq!(l[0].1, "4000");
        assert_eq!(l[4].1, "00:00.000");
        assert_eq!(l[6].1, "00:00.000.000");
        assert_eq!(l[7].1, "0");
    }

    #[test]
    fn shared_values_last_measurement_wins() {
        let mut s = Shared::default();
        assert_eq!(s.br, DEFAULT_BR);
        assert_eq!(s.br_for(Some(1200.0)), 1200.0);
        assert_eq!(s.br_for(None), DEFAULT_BR);
        s.set_br(2400.0);
        assert_eq!(s.br_for(Some(1200.0)), 2400.0);
        s.set_br(f64::NAN);
        s.set_br(-1.0);
        assert_eq!(s.br, 2400.0);
        assert_eq!(s.sc, None);
        s.set_sc(1800.5);
        s.set_sc(f64::INFINITY);
        assert_eq!(s.sc, Some(1800.5));
        assert_eq!(parse_value(" 7777,77 "), Some(7777.77));
        assert_eq!(parse_value("x"), None);
        assert_eq!(parse_value("inf"), None);
        // apply_to: unset → Session; the document's own values stay; older Session values are
        // replaced. A module opened on another document gets the values, the measured
        // document is not touched by it.
        let mut measured_on = SignalParams::default();
        measured_on.set_baud_rate(Some(1200.0), ParamSource::Measured);
        let mut other = SignalParams::default();
        assert!(s.apply_to(&mut other, true));
        assert_eq!(other.baud_rate.unwrap().value, 2400.0);
        assert_eq!(other.baud_rate.unwrap().source, ParamSource::Session);
        assert_eq!(other.carrier.unwrap().value, 1800.5);
        // Only the unset carrier changes; the measured Br stays.
        assert!(s.apply_to(&mut measured_on, true));
        assert_eq!(measured_on.baud_rate.unwrap().value, 1200.0);
        assert_eq!(measured_on.carrier.unwrap().source, ParamSource::Session);
        let mut manual = SignalParams::default();
        manual.set_baud_rate(Some(50.0), ParamSource::Manual);
        manual.set_carrier(Some(1000.0), ParamSource::Adp);
        assert!(!s.apply_to(&mut manual, true));
        assert_eq!(manual.baud_rate.unwrap().value, 50.0);
        assert_eq!(manual.carrier.unwrap().value, 1000.0);
        s.set_br(75.0);
        assert!(s.apply_to(&mut other, false));
        assert_eq!(other.baud_rate.unwrap().value, 75.0);
        assert!(!s.apply_to(&mut other, true));
        // Not measured yet: nothing is written.
        assert!(!Shared::default().apply_to(&mut SignalParams::default(), true));
        // br_at_open / sc_at_open: the document's own value, else the session's, else None.
        let none = SignalParams::default();
        assert_eq!(Shared::default().br_at_open(&none), None);
        assert_eq!(Shared::default().sc_at_open(&none), None);
        assert_eq!(s.br_at_open(&none), Some(75.0));
        assert_eq!(s.sc_at_open(&none), Some(1800.5));
        assert_eq!(s.br_at_open(&manual), Some(50.0));
        assert_eq!(s.sc_at_open(&manual), Some(1000.0));
        // CloseAllWindows resets the session values.
        s = Shared::default();
        assert!(!s.br_set && s.sc.is_none());
    }
}
