//! The PhasePlane's adaptive equalizer (P-35 stage 1, P-46…P-48; not in the original SA,
//! [`sa_analysis::phaseplane::equalizer`]).
//!
//! * **Controls** (P-46, under `RRC filter` in the parameter group): the `Equalizer` box,
//!   `Taps` (odd, 3…63; a drag steps over the even values) and `μ` (step size). Changing
//!   them re-demodulates like any parameter; sessions keep them (older sessions: off).
//!   Not available with n-Ary 1 or OQPSK (the box says why).
//! * **Read-out and tap plot** (P-47, under the progress bar while the shown result was
//!   equalized): the mode at the shown position (CMA / LMS) with its running MER, the MER
//!   of the whole run before → after the equalizer, the divergence resets; the plot draws
//!   the tap magnitudes as bars (centre tap yellow, scaled to the largest) and their phases
//!   as cyan dots (±180° over the height), from the snapshot at the playback position, so
//!   it moves with a `Start` run (Speed, Pause / Resume, P-40…P-41).
//! * The quality strip (P-44) rates the record without the equalizer (always; see
//!   [`sa_analysis::pp_quality`]): its curve is not made stale by these controls.

use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use sa_analysis::phaseplane::equalizer::{EQ_MU_MAX, EQ_TAPS_MAX, EQ_TAPS_MIN};
use sa_analysis::phaseplane::{DemodResult, EqParams, EqReport, EqSnapshot};

use super::{CYAN, GREEN, PhasePlaneWin, YELLOW};

/// Size of the tap plot.
pub const TAP_PLOT: Vec2 = Vec2::new(240.0, 40.0);

/// One-line summary of what the equalizer did (output window, status tooltip, CLI-like).
pub fn eq_summary(e: &EqReport) -> String {
    let mut t = format!(
        "Equalizer {} taps: {}, MER {:.1} -> {:.1} dB ({:+.1} dB)",
        e.taps.len(),
        e.mode.name(),
        e.mer_before_db,
        e.mer_after_db,
        e.gain_db()
    );
    if e.resets > 0 {
        t.push_str(&format!(", diverged: reset {} times (lower μ)", e.resets));
    }
    t
}

/// `n` odd within the tap range; an even value from a drag steps on in its direction.
pub fn step_odd(old: u32, new: u32) -> u32 {
    let n = if new.is_multiple_of(2) {
        if new < old {
            new.saturating_sub(1)
        } else {
            new + 1
        }
    } else {
        new
    };
    EqParams::odd_taps(n)
}

impl PhasePlaneWin {
    /// The tap snapshot at the shown position (the playback position during a run, the end
    /// otherwise).
    pub fn eq_shown(&self) -> Option<&EqSnapshot> {
        let r = self.result.as_ref()?;
        let n = self.shown_range(r.symbols.len()).1;
        r.eq.as_ref()?.at(n)
    }

    /// `Equalizer`, `Taps`, `μ` (P-46).
    pub(super) fn eq_controls(&mut self, ui: &mut egui::Ui) {
        let why = {
            let mut p = self.params;
            p.eq.enabled = true;
            p.eq_unavailable()
        };
        let resp = ui
            .checkbox(&mut self.params.eq.enabled, "Equalizer")
            .on_hover_text(
                "Adaptive equalizer (not in SA): a symbol-spaced FIR after the clock recovery, \
                 blind CMA from the centre tap, then decision-directed LMS once the MER shows \
                 the decisions are reliable; the carrier PLL works on its output. Undoes the \
                 intersymbol distortion of multipath (P-46)",
            );
        self.eq_rect = resp.rect;
        if let Some(why) = why {
            resp.on_hover_text(format!("Not used now: {why}"));
        }
        let on = self.params.eq.enabled;
        ui.horizontal(|ui| {
            ui.spacing_mut().interact_size.x = 36.0;
            let old = self.params.eq.taps;
            let mut taps = old;
            let r = ui
                .add_enabled(
                    on,
                    egui::DragValue::new(&mut taps)
                        .range(EQ_TAPS_MIN..=EQ_TAPS_MAX)
                        .speed(0.2),
                )
                .on_hover_text(
                    "Taps of the equalizer (odd, 3…63; the centre tap is the reference)",
                );
            if r.changed() {
                self.params.eq.taps = step_odd(old, taps);
            }
            ui.label("Taps");
            let mut mu = self.params.eq.mu;
            if ui
                .add_enabled(
                    on,
                    egui::DragValue::new(&mut mu)
                        .range(1e-4..=EQ_MU_MAX)
                        .speed(0.001)
                        .max_decimals(4),
                )
                .on_hover_text(
                    "Step size μ (normalized LMS): larger is faster but noisier; longer filters \
                     converge much more slowly, 11–21 taps suit most records; \
                     too large a μ diverges (the taps are reset and the count is shown)",
                )
                .changed()
                && mu.is_finite()
            {
                self.params.eq.mu = mu.clamp(1e-4, EQ_MU_MAX);
            }
            ui.label("μ");
        });
    }

    /// The read-out and the tap plot (P-47), when the shown result was equalized.
    pub(super) fn eq_panel(&mut self, ui: &mut egui::Ui) {
        let Some(r) = self.result.clone() else {
            return;
        };
        let Some(e) = r.eq.as_ref() else {
            return;
        };
        let snap = self.eq_shown().cloned();
        let mode = snap.as_ref().map_or(e.mode, |s| s.mode);
        let running = snap.as_ref().map_or(f64::NAN, |s| s.mer_db);
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("EQ {}", mode.name())).strong().color(
                if mode == sa_analysis::phaseplane::EqMode::Lms {
                    GREEN
                } else {
                    YELLOW
                },
            ))
            .on_hover_text(
                "Mode at the shown position: CMA (blind) until the decision-directed MER shows \
                 reliable decisions, then LMS",
            );
            let mut t = format!(
                "MER {:.1} → {:.1} dB ({:+.1})",
                e.mer_before_db,
                e.mer_after_db,
                e.gain_db()
            );
            if e.resets > 0 {
                t.push_str(&format!("  resets {}", e.resets));
            }
            ui.label(RichText::new(t).size(11.0)).on_hover_text(format!(
                "MER of the whole run before → after the equalizer (best gain fit on the \
                 decisions, per {} symbols); running MER at the shown position {:.1} dB{}",
                sa_analysis::phaseplane::equalizer::EQ_FIT_BLOCK,
                running,
                e.lms_from
                    .map(|n| format!("; LMS from symbol {n}"))
                    .unwrap_or_default()
            ));
        });
        let taps = snap.map_or_else(|| e.taps.clone(), |s| s.taps);
        let (rect, resp) = ui.allocate_exact_size(TAP_PLOT, Sense::hover());
        draw_taps(ui, rect, &taps);
        if let Some(p) = resp.hover_pos()
            && !taps.is_empty()
        {
            let i = tap_at(rect, taps.len(), p);
            let w = taps[i];
            // A read-out, not a tooltip: shown with Help ▸ Show tooltips off too (U-36).
            crate::tooltips::readout_at_pointer(
                &resp,
                format!(
                    "tap {:+}: |w| {:.3}, {:+.1}°",
                    i as i64 - (taps.len() / 2) as i64,
                    w.norm(),
                    w.im.atan2(w.re).to_degrees()
                ),
            );
        }
    }
}

/// Index of the tap under `p`.
fn tap_at(rect: Rect, n: usize, p: Pos2) -> usize {
    let f = ((p.x - rect.left()) / rect.width()).clamp(0.0, 0.999);
    ((f * n as f32) as usize).min(n.saturating_sub(1))
}

/// Bars of the tap magnitudes (scaled to the largest), dots of their phases.
fn draw_taps(ui: &egui::Ui, rect: Rect, taps: &[sa_core::Complex32]) {
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 0.0, Color32::BLACK);
    let mid = rect.center().y;
    p.line_segment(
        [Pos2::new(rect.left(), mid), Pos2::new(rect.right(), mid)],
        Stroke::new(1.0, Color32::from_gray(40)),
    );
    let n = taps.len();
    if n == 0 {
        return;
    }
    let max = taps.iter().map(|w| w.norm()).fold(0.0f32, f32::max);
    let max = if max.is_finite() && max > 0.0 {
        max
    } else {
        1.0
    };
    let bw = rect.width() / n as f32;
    let h = rect.height() - 2.0;
    for (i, w) in taps.iter().enumerate() {
        let x0 = rect.left() + i as f32 * bw;
        let m = (w.norm() / max).clamp(0.0, 1.0);
        let col = if i == n / 2 {
            YELLOW
        } else {
            Color32::from_rgb(60, 200, 90)
        };
        p.rect_filled(
            Rect::from_min_max(
                Pos2::new(x0 + 0.15 * bw, rect.bottom() - 1.0 - m * h),
                Pos2::new(x0 + 0.85 * bw, rect.bottom() - 1.0),
            ),
            0.0,
            col,
        );
        if m > 0.02 {
            let ph = w.im.atan2(w.re) / std::f32::consts::PI;
            p.circle_filled(Pos2::new(x0 + 0.5 * bw, mid - ph * (h / 2.0)), 1.6, CYAN);
        }
    }
}

/// The output window's line of the equalizer (P-47).
pub fn eq_output_line(r: &DemodResult) -> Option<String> {
    r.eq.as_ref().map(eq_summary)
}
