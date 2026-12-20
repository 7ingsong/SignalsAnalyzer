//! Busy indicator (U-38, GitHub #38; not in SA): a large floating panel while long background
//! jobs run, and a notice (with a short sound) when a long job finishes.
//!
//! The model ([`BusyTracker`]) follows the main window's jobs (the status bar's list) by
//! their [`sa_jobs::JobHandle::id`] on an injected clock ([`Clock`], seconds), so the
//! appearance delay, the ETA and the finish notice are deterministic in tests and in
//! screenshot mode. The panel ([`overlay`]) is a non-modal egui window: movable, collapsible
//! (the state is remembered in the settings), never blocking the document windows.
//!
//! - A job appears after [`APPEAR_AFTER`] seconds (short jobs never flicker the panel).
//! - ETA: the remaining time at the average rate since the job was first seen (or since its
//!   progress last went back), shown only after [`ETA_MIN_ELAPSED`] seconds and
//!   [`ETA_MIN_PROGRESS`] of progress, smoothed on the predicted finish time with a time
//!   constant of [`ETA_TAU`] seconds; "—" otherwise. For a constant rate it is exact.
//! - A job that ran at least [`NOTIFY_AFTER`] seconds leaves a "Done: … in 1 m 23 s" notice
//!   (or "Failed", or "Cancelled" when the user pressed Stop; jobs the program cancels itself
//!   leave none) that stays until it is clicked. With the sound option, a done or failed one
//!   also plays the chime and asks the OS for the user's attention.
//! - The panel never asks for repaints itself (no egui spinner, which repaints at vsync): the
//!   app's 50 ms repaint while jobs run animates it.

use std::time::Instant;

use eframe::egui::{self, Color32, RichText};
use serde::{Deserialize, Serialize};

/// A job is shown only once it has run this long, seconds.
pub const APPEAR_AFTER: f64 = 1.0;
/// A job that ran at least this long leaves a finish notice (and the chime), seconds.
pub const NOTIFY_AFTER: f64 = 10.0;
/// The ETA is shown only after this much time since its anchor, seconds.
pub const ETA_MIN_ELAPSED: f64 = 3.0;
/// … and this much progress since its anchor (fraction).
pub const ETA_MIN_PROGRESS: f32 = 0.02;
/// Time constant of the ETA smoothing, seconds.
pub const ETA_TAU: f64 = 3.0;
/// At most this many finish notices are kept (the oldest is dropped).
pub const MAX_NOTICES: usize = 5;
/// Jobs listed under the main one before "and N more".
const MAX_EXTRA_ROWS: usize = 3;
/// Width of the expanded panel, points (less in a narrow window).
const PANEL_W: f32 = 460.0;
/// Width of the collapsed panel, points.
const COLLAPSED_W: f32 = 340.0;

/// Panel width for a central area `area_w` points wide: the nominal width, at most the area
/// less 40 points (never under 120).
pub fn panel_width(collapsed: bool, area_w: f32) -> f32 {
    let w = if collapsed { COLLAPSED_W } else { PANEL_W };
    w.min(area_w - 40.0).max(120.0)
}

/// Options ▸ Busy indicator / Sound when a long job finishes (U-38), and whether the panel
/// is collapsed; `busy` in settings.json. Each field that is missing or not a boolean takes
/// its default (indicator and sound off, expanded) without touching the others.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct BusyOptions {
    /// The floating panel and the finish notices.
    pub indicator: bool,
    /// The chime when a long job finishes.
    pub sound: bool,
    /// The panel is collapsed to one line.
    pub collapsed: bool,
}

impl<'de> Deserialize<'de> for BusyOptions {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v = serde_json::Value::deserialize(d)?;
        let def = BusyOptions::default();
        let get = |k: &str, dflt: bool| v.get(k).and_then(|x| x.as_bool()).unwrap_or(dflt);
        Ok(BusyOptions {
            indicator: get("indicator", def.indicator),
            sound: get("sound", def.sound),
            collapsed: get("collapsed", def.collapsed),
        })
    }
}

/// The time source of the tracker, seconds.
#[derive(Debug, Clone, Copy)]
pub enum Clock {
    /// Wall clock since this instant.
    Real(Instant),
    /// A fixed time (tests, screenshot mode); tests move it by hand.
    Fixed(f64),
}

impl Clock {
    /// The current time, seconds.
    pub fn now(&self) -> f64 {
        match self {
            Clock::Real(t0) => t0.elapsed().as_secs_f64(),
            Clock::Fixed(t) => *t,
        }
    }
}

/// Remaining-time estimate of one job (see the module docs).
#[derive(Debug, Clone, Default)]
pub struct Eta {
    /// Time and progress the rate is measured from.
    anchor: Option<(f64, f32)>,
    last_p: f32,
    last_t: f64,
    /// Smoothed predicted finish time.
    finish: Option<f64>,
}

impl Eta {
    /// Feed the progress `p` (0…1) seen at `now`.
    pub fn update(&mut self, now: f64, p: f32) {
        let p = if p.is_finite() {
            p.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let Some((t0, p0)) = self.anchor else {
            self.reset(now, p);
            return;
        };
        if p < self.last_p {
            // Progress went back (a new stage): measure again from here.
            self.reset(now, p);
            return;
        }
        let dt = (now - self.last_t).max(0.0);
        self.last_p = p;
        self.last_t = now;
        if now - t0 < ETA_MIN_ELAPSED || p - p0 < ETA_MIN_PROGRESS {
            return;
        }
        let raw = now + f64::from(1.0 - p) * (now - t0) / f64::from(p - p0);
        self.finish = Some(match self.finish {
            None => raw,
            Some(f) => f + (1.0 - (-dt / ETA_TAU).exp()) * (raw - f),
        });
    }

    fn reset(&mut self, now: f64, p: f32) {
        *self = Eta {
            anchor: Some((now, p)),
            last_p: p,
            last_t: now,
            finish: None,
        };
    }

    /// Seconds left at `now`, if known.
    pub fn remaining(&self, now: f64) -> Option<f64> {
        self.finish.map(|f| (f - now).max(0.0))
    }
}

/// How a job ended.
#[derive(Debug, Clone, PartialEq)]
pub enum Finish {
    /// Finished with a result.
    Done,
    /// Ended with an error (message).
    Failed(String),
    /// Stopped (Stop, or superseded).
    Cancelled,
}

impl Finish {
    /// The chime and the attention request go with done and failed jobs; a cancelled job was
    /// stopped by someone at the keyboard.
    pub fn alerts(&self) -> bool {
        !matches!(self, Finish::Cancelled)
    }
}

/// A finish notice of a long job.
#[derive(Debug, Clone, PartialEq)]
pub struct Notice {
    /// Notice number (for dismissing).
    pub id: u64,
    /// Job name.
    pub label: String,
    /// How long the job ran, seconds.
    pub elapsed: f64,
    /// How it ended.
    pub finish: Finish,
}

impl Notice {
    /// "Done: <job> in 1 m 23 s" (or Failed / Cancelled).
    pub fn text(&self) -> String {
        let d = fmt_duration(self.elapsed);
        match &self.finish {
            Finish::Done => format!("Done: {} in {d}", self.label),
            Finish::Failed(m) => format!("Failed: {} after {d}: {m}", self.label),
            Finish::Cancelled => format!("Cancelled: {} after {d}", self.label),
        }
    }
}

#[derive(Debug, Clone)]
struct Tracked {
    id: u64,
    label: String,
    started: f64,
    progress: f32,
    eta: Eta,
    /// Screenshot-mode sample (not a real job; kept by [`BusyTracker::update`]).
    demo: bool,
}

/// One shown job line.
#[derive(Debug, Clone, PartialEq)]
pub struct JobLine {
    /// Job id (for Stop).
    pub id: u64,
    /// Job name.
    pub label: String,
    /// Progress 0…1.
    pub progress: f32,
    /// Running time, seconds.
    pub elapsed: f64,
    /// Remaining time, seconds, if known.
    pub eta: Option<f64>,
}

/// The jobs followed by the busy indicator and the finish notices.
#[derive(Debug, Clone, Default)]
pub struct BusyTracker {
    jobs: Vec<Tracked>,
    notices: Vec<Notice>,
    next_notice: u64,
}

impl BusyTracker {
    /// The running jobs at `now` (`(id, name, progress)`): new ones start their clock, the
    /// others update their progress and ETA, jobs no longer listed are forgotten.
    pub fn update<'a>(&mut self, now: f64, jobs: impl IntoIterator<Item = (u64, &'a str, f32)>) {
        let mut seen = Vec::new();
        for (id, label, p) in jobs {
            seen.push(id);
            match self.jobs.iter_mut().find(|j| j.id == id) {
                Some(j) => {
                    j.progress = p;
                    j.eta.update(now, p);
                    if j.label != label {
                        j.label = label.to_string();
                    }
                }
                None => {
                    let mut eta = Eta::default();
                    eta.update(now, p);
                    self.jobs.push(Tracked {
                        id,
                        label: label.to_string(),
                        started: now,
                        progress: p,
                        eta,
                        demo: false,
                    });
                }
            }
        }
        self.jobs.retain(|j| j.demo || seen.contains(&j.id));
    }

    /// Job `id` ended at `now`. Returns the notice when it ran at least [`NOTIFY_AFTER`]
    /// seconds (unknown or short jobs leave none).
    pub fn finish(&mut self, id: u64, finish: Finish, now: f64) -> Option<&Notice> {
        let k = self.jobs.iter().position(|j| j.id == id)?;
        let j = self.jobs.remove(k);
        let elapsed = (now - j.started).max(0.0);
        if elapsed < NOTIFY_AFTER {
            return None;
        }
        self.next_notice += 1;
        self.notices.push(Notice {
            id: self.next_notice,
            label: j.label,
            elapsed,
            finish,
        });
        if self.notices.len() > MAX_NOTICES {
            self.notices.remove(0);
        }
        self.notices.last()
    }

    /// The jobs shown at `now` (running at least [`APPEAR_AFTER`] seconds), oldest first.
    pub fn visible(&self, now: f64) -> Vec<JobLine> {
        self.jobs
            .iter()
            .filter(|j| now - j.started >= APPEAR_AFTER)
            .map(|j| JobLine {
                id: j.id,
                label: j.label.clone(),
                progress: j.progress,
                elapsed: now - j.started,
                eta: j.eta.remaining(now),
            })
            .collect()
    }

    /// The finish notices, oldest first.
    pub fn notices(&self) -> &[Notice] {
        &self.notices
    }

    /// Remove notice `id`.
    pub fn dismiss(&mut self, id: u64) {
        self.notices.retain(|n| n.id != id);
    }

    /// Screenshot mode (`--show busy`): a long I/Q → Real at 47 % with its ETA, a second job
    /// and a finish notice, on a fixed clock at `now` (≥ 83 s).
    pub fn demo(&mut self, now: f64) {
        let t0 = now - 83.0;
        let mut eta = Eta::default();
        for k in 0..=83 {
            eta.update(t0 + f64::from(k), 0.47 * k as f32 / 83.0);
        }
        self.jobs.push(Tracked {
            id: u64::MAX,
            label: "I/Q → Real (starlink_iq-centro.wav, I/Q)".into(),
            started: t0,
            progress: 0.47,
            eta,
            demo: true,
        });
        self.jobs.push(Tracked {
            id: u64::MAX - 1,
            label: "Spectrum (starlink_iq-centro.wav)".into(),
            started: now - 4.0,
            progress: 0.2,
            eta: Eta::default(),
            demo: true,
        });
        self.next_notice += 1;
        self.notices.push(Notice {
            id: self.next_notice,
            label: "Phase detector (s4285.wav)".into(),
            elapsed: 125.0,
            finish: Finish::Done,
        });
    }
}

/// "12 s", "1 m 23 s", "1 h 02 m".
pub fn fmt_duration(secs: f64) -> String {
    let s = if secs.is_finite() {
        secs.max(0.0).round() as u64
    } else {
        0
    };
    if s < 60 {
        format!("{s} s")
    } else if s < 3600 {
        format!("{} m {:02} s", s / 60, s % 60)
    } else {
        format!("{} h {:02} m", s / 3600, (s % 3600) / 60)
    }
}

/// What the user did in the panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BusyAction {
    /// Stop job `id`.
    Stop(u64),
    /// Dismiss notice `id`.
    Dismiss(u64),
    /// Collapse (`true`) or expand the panel.
    Collapse(bool),
}

/// Id of the panel's window.
pub fn overlay_id() -> egui::Id {
    egui::Id::unique("sa_busy_overlay")
}

fn eta_text(eta: Option<f64>) -> String {
    eta.map(fmt_duration).unwrap_or_else(|| "—".into())
}

fn notice_colors(f: &Finish, dark: bool) -> (Color32, &'static str) {
    let (light, dark_c, mark) = match f {
        Finish::Done => (
            Color32::from_rgb(0xd7, 0xf0, 0xd9),
            Color32::from_rgb(0x1f, 0x4d, 0x24),
            "✔",
        ),
        Finish::Failed(_) => (
            Color32::from_rgb(0xf8, 0xd7, 0xd7),
            Color32::from_rgb(0x5c, 0x1e, 0x1e),
            "⚠",
        ),
        Finish::Cancelled => (
            Color32::from_rgb(0xf6, 0xea, 0xc8),
            Color32::from_rgb(0x55, 0x45, 0x18),
            "⚠",
        ),
    };
    (if dark { dark_c } else { light }, mark)
}

/// The busy panel at `now` over `area` (the central area, for its default place: centred at
/// the top). Shown while a job is visible or a notice is kept; returns the user's actions.
/// Not `interactive` (a modal dialog is open): drawn, but clicks go through it.
pub fn overlay(
    ctx: &egui::Context,
    area: egui::Rect,
    tracker: &BusyTracker,
    now: f64,
    collapsed: bool,
    interactive: bool,
) -> Vec<BusyAction> {
    let jobs = tracker.visible(now);
    let notices = tracker.notices();
    let mut actions = Vec::new();
    if jobs.is_empty() && notices.is_empty() {
        return actions;
    }
    let style = ctx.global_style();
    let dark = style.visuals.dark_mode;
    let accent = style.visuals.selection.bg_fill;
    let frame = egui::Frame::window(&style)
        .stroke(egui::Stroke::new(2.0, accent))
        .inner_margin(egui::Margin::same(12));
    let w = panel_width(collapsed, area.width());
    egui::Window::new("Busy")
        .id(overlay_id())
        .title_bar(false)
        .resizable(false)
        .collapsible(false)
        .order(egui::Order::Foreground)
        .frame(frame)
        .default_pos(egui::pos2(area.center().x - w / 2.0, area.top() + 8.0))
        .interactable(interactive)
        .constrain_to(area)
        .show(ctx, |ui| {
            ui.set_width(w);
            if !interactive {
                ui.disable();
            }
            if collapsed {
                collapsed_body(ui, &jobs, notices, &mut actions, dark);
            } else {
                expanded_body(ui, &jobs, notices, &mut actions, dark);
            }
        });
    actions
}

fn collapsed_body(
    ui: &mut egui::Ui,
    jobs: &[JobLine],
    notices: &[Notice],
    actions: &mut Vec<BusyAction>,
    dark: bool,
) {
    if let Some(j) = jobs.first() {
        ui.horizontal(|ui| {
            busy_mark(ui, 18.0);
            ui.label(
                RichText::new(format!(
                    "{:.0} %  ETA {}",
                    j.progress * 100.0,
                    eta_text(j.eta)
                ))
                .size(18.0)
                .strong(),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .button(RichText::new("▾").size(18.0))
                    .on_hover_text("Show details")
                    .clicked()
                {
                    actions.push(BusyAction::Collapse(false));
                }
                if ui.button("Stop").clicked() {
                    actions.push(BusyAction::Stop(j.id));
                }
                let more = if jobs.len() > 1 {
                    format!(" (+{})", jobs.len() - 1)
                } else {
                    String::new()
                };
                ui.add(egui::Label::new(format!("{}{more}", j.label)).truncate());
            });
        });
        ui.add(
            egui::ProgressBar::new(j.progress)
                .desired_height(10.0)
                .desired_width(ui.available_width()),
        );
    } else {
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .button(RichText::new("▾").size(18.0))
                    .on_hover_text("Show details")
                    .clicked()
                {
                    actions.push(BusyAction::Collapse(false));
                }
            });
        });
    }
    for n in notices {
        notice_row(ui, n, actions, dark, 15.0);
    }
}

fn expanded_body(
    ui: &mut egui::Ui,
    jobs: &[JobLine],
    notices: &[Notice],
    actions: &mut Vec<BusyAction>,
    dark: bool,
) {
    ui.horizontal(|ui| {
        if jobs.is_empty() {
            ui.label(RichText::new("Finished").size(20.0).strong());
        } else {
            busy_mark(ui, 22.0);
            ui.label(RichText::new("Working…").size(20.0).strong());
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .button(RichText::new("▴").size(18.0))
                .on_hover_text("Collapse to one line")
                .clicked()
            {
                actions.push(BusyAction::Collapse(true));
            }
        });
    });
    if let Some(j) = jobs.first() {
        ui.add_space(4.0);
        ui.add(egui::Label::new(RichText::new(&j.label).size(22.0).strong()).truncate());
        ui.add(
            egui::ProgressBar::new(j.progress)
                .desired_height(30.0)
                .desired_width(ui.available_width())
                .text(RichText::new(format!("{:.0} %", j.progress * 100.0)).size(20.0)),
        );
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("Elapsed {}", fmt_duration(j.elapsed))).size(18.0));
            ui.add_space(16.0);
            ui.label(RichText::new(format!("ETA {}", eta_text(j.eta))).size(18.0));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let stop = egui::Button::new(RichText::new("Stop").size(18.0))
                    .min_size(egui::vec2(90.0, 30.0));
                if ui.add(stop).clicked() {
                    actions.push(BusyAction::Stop(j.id));
                }
            });
        });
        for o in jobs.iter().skip(1).take(MAX_EXTRA_ROWS) {
            ui.separator();
            ui.horizontal(|ui| {
                ui.add(
                    egui::ProgressBar::new(o.progress)
                        .desired_width(110.0)
                        .show_percentage(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Stop").clicked() {
                        actions.push(BusyAction::Stop(o.id));
                    }
                    ui.label(format!("ETA {}", eta_text(o.eta)));
                    ui.add(egui::Label::new(RichText::new(&o.label).size(15.0)).truncate());
                });
            });
        }
        let more = jobs.len().saturating_sub(1 + MAX_EXTRA_ROWS);
        if more > 0 {
            ui.label(RichText::new(format!("and {more} more")).size(15.0).weak());
        }
    }
    if !notices.is_empty() {
        ui.add_space(6.0);
    }
    for n in notices {
        notice_row(ui, n, actions, dark, 18.0);
    }
}

/// A turning arc drawn from the input time. Unlike `egui::Spinner` it requests no repaint:
/// it moves with the app's repaints while jobs run (every 50 ms).
fn busy_mark(ui: &mut egui::Ui, size: f32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::hover());
    let t = ui.input(|i| i.time);
    let color = ui.visuals().strong_text_color();
    let c = rect.center();
    let r = size * 0.4;
    let start = (t * 4.0) as f32;
    let pts: Vec<egui::Pos2> = (0..=24)
        .map(|k| {
            let a = start + k as f32 / 24.0 * std::f32::consts::PI * 1.5;
            c + r * egui::vec2(a.cos(), a.sin())
        })
        .collect();
    ui.painter()
        .add(egui::Shape::line(pts, egui::Stroke::new(2.5, color)));
}

/// One finish notice: its text or × dismisses it (the full text on hover, also with the
/// tooltips off: a long error is cut).
fn notice_row(ui: &mut egui::Ui, n: &Notice, actions: &mut Vec<BusyAction>, dark: bool, size: f32) {
    let (fill, mark) = notice_colors(&n.finish, dark);
    egui::Frame::new()
        .fill(fill)
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("×").on_hover_text("Dismiss").clicked() {
                        actions.push(BusyAction::Dismiss(n.id));
                    }
                    let text = format!("{mark} {}", n.text());
                    let r = ui.add(
                        egui::Label::new(RichText::new(&text).size(size).strong())
                            .truncate()
                            .sense(egui::Sense::click()),
                    );
                    crate::tooltips::details_on_hover(&r, |ui| {
                        ui.label(&text);
                    });
                    if r.clicked() {
                        actions.push(BusyAction::Dismiss(n.id));
                    }
                });
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duration_format() {
        assert_eq!(fmt_duration(0.0), "0 s");
        assert_eq!(fmt_duration(12.4), "12 s");
        assert_eq!(fmt_duration(83.0), "1 m 23 s");
        assert_eq!(fmt_duration(3600.0 + 125.0), "1 h 02 m");
        assert_eq!(fmt_duration(f64::NAN), "0 s");
        assert_eq!(fmt_duration(-5.0), "0 s");
    }

    /// Constant rate: no ETA before 3 s / 2 %, then the exact remaining time.
    #[test]
    fn eta_constant_rate_is_exact_after_the_delay() {
        let mut e = Eta::default();
        // 1 % per second: 100 s in all.
        for k in 0..=2 {
            e.update(f64::from(k), k as f32 * 0.01);
            assert_eq!(e.remaining(f64::from(k)), None, "t={k}");
        }
        for k in 3..=40 {
            let t = f64::from(k);
            e.update(t, k as f32 * 0.01);
            let r = e.remaining(t).expect("known after 3 s and 3 %");
            assert!((r - (100.0 - t)).abs() < 0.05, "t={t}: {r}");
        }
    }

    /// Too little progress: "—" even after a long time.
    #[test]
    fn eta_needs_enough_progress() {
        let mut e = Eta::default();
        for k in 0..60 {
            e.update(f64::from(k), 0.0001 * k as f32);
        }
        assert_eq!(e.remaining(60.0), None);
    }

    /// The smoothing damps a jump of the rate instead of following it at once.
    #[test]
    fn eta_is_smoothed() {
        let mut e = Eta::default();
        for k in 0..=20 {
            e.update(f64::from(k), 0.01 * k as f32);
        }
        let before = e.remaining(20.0).unwrap();
        assert!((before - 80.0).abs() < 0.1, "{before}");
        // A burst: 20 % more in one 0.1 s frame. Raw ETA ≈ 30 s; smoothed stays far above.
        e.update(20.1, 0.4);
        let after = e.remaining(20.1).unwrap();
        assert!(after > 70.0 && after < before, "{after}");
    }

    /// Progress going back (a new stage) hides the ETA until it is measured again.
    #[test]
    fn eta_resets_when_progress_goes_back() {
        let mut e = Eta::default();
        for k in 0..=10 {
            e.update(f64::from(k), 0.05 * k as f32);
        }
        assert!(e.remaining(10.0).is_some());
        e.update(10.5, 0.1);
        assert_eq!(e.remaining(10.5), None);
        // 2 % per second from the new anchor: 84 % left, 42 s, at t = 13.5.
        for k in 1..=6 {
            let t = 10.5 + 0.5 * f64::from(k);
            e.update(t, 0.1 + 0.01 * k as f32);
        }
        let r = e.remaining(13.5).unwrap();
        assert!((r - 42.0).abs() < 0.1, "{r}");
        // Non-finite or out-of-range progress is clamped.
        e.update(14.0, f32::NAN);
        assert_eq!(e.remaining(14.0), None);
    }

    /// A job is shown after 1 s only, and forgotten when no longer running.
    #[test]
    fn appearance_delay() {
        let mut t = BusyTracker::default();
        t.update(10.0, [(7, "I/Q → Real", 0.0)]);
        assert!(t.visible(10.0).is_empty());
        t.update(10.9, [(7, "I/Q → Real", 0.1)]);
        assert!(t.visible(10.9).is_empty());
        t.update(11.0, [(7, "I/Q → Real", 0.2)]);
        let v = t.visible(11.0);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].label, "I/Q → Real");
        assert!((v[0].elapsed - 1.0).abs() < 1e-9);
        assert!((v[0].progress - 0.2).abs() < 1e-6);
        // A second job started later is listed after the first, once it is 1 s old.
        t.update(11.5, [(7, "I/Q → Real", 0.3), (9, "ACF", 0.0)]);
        assert_eq!(t.visible(11.5).len(), 1);
        t.update(12.6, [(7, "I/Q → Real", 0.4), (9, "ACF", 0.5)]);
        let ids: Vec<u64> = t.visible(12.6).iter().map(|l| l.id).collect();
        assert_eq!(ids, [7, 9]);
        // Gone from the list without `finish`: forgotten, no notice.
        t.update(13.0, [(9, "ACF", 0.6)]);
        assert_eq!(t.visible(13.0).len(), 1);
        assert!(t.notices().is_empty());
    }

    /// Only jobs that ran ≥ 10 s leave a notice; the notice text names the outcome.
    #[test]
    fn finish_notice_threshold_and_text() {
        let mut t = BusyTracker::default();
        t.update(0.0, [(1, "Short", 0.0), (2, "Long", 0.0), (3, "Bad", 0.0)]);
        assert!(t.finish(1, Finish::Done, 9.99).is_none());
        let n = t.finish(2, Finish::Done, 83.0).cloned().unwrap();
        assert_eq!(n.text(), "Done: Long in 1 m 23 s");
        assert!(n.finish.alerts());
        let n = t
            .finish(3, Finish::Failed("out of memory".into()), 10.0)
            .cloned()
            .unwrap();
        assert_eq!(n.text(), "Failed: Bad after 10 s: out of memory");
        assert!(n.finish.alerts());
        assert!(t.finish(42, Finish::Done, 100.0).is_none(), "unknown job");
        assert_eq!(t.notices().len(), 2);
        t.update(100.0, [(4, "Stopped", 0.0)]);
        let n = t.finish(4, Finish::Cancelled, 130.0).cloned().unwrap();
        assert_eq!(n.text(), "Cancelled: Stopped after 30 s");
        assert!(!n.finish.alerts());
        // Dismissing one keeps the others; at most MAX_NOTICES are kept.
        let first = t.notices()[0].id;
        t.dismiss(first);
        assert_eq!(t.notices().len(), 2);
        for k in 0..10 {
            t.update(200.0, [(100 + k, "X", 0.0)]);
            t.finish(100 + k, Finish::Done, 300.0);
        }
        assert_eq!(t.notices().len(), MAX_NOTICES);
        assert!(t.visible(300.0).is_empty());
    }

    #[test]
    fn options_parse_leniently() {
        let p = |s: &str| serde_json::from_str::<BusyOptions>(s).unwrap();
        assert_eq!(p("{}"), BusyOptions::default());
        let d = BusyOptions::default();
        assert!(!d.indicator && !d.sound && !d.collapsed, "off by default");
        assert_eq!(
            p(r#"{"indicator": true, "sound": "loud", "collapsed": true}"#),
            BusyOptions {
                indicator: true,
                sound: false,
                collapsed: true
            }
        );
        assert_eq!(p("12"), BusyOptions::default());
    }

    #[test]
    fn panel_width_fits_narrow_windows() {
        assert_eq!(panel_width(false, 1280.0), PANEL_W);
        assert_eq!(panel_width(true, 1280.0), COLLAPSED_W);
        assert_eq!(panel_width(false, 400.0), 360.0);
        assert_eq!(panel_width(true, 300.0), 260.0);
        assert_eq!(panel_width(false, 50.0), 120.0);
    }

    #[test]
    fn demo_is_deterministic() {
        let mut t = BusyTracker::default();
        t.demo(100.0);
        let v = t.visible(100.0);
        assert_eq!(v.len(), 2);
        assert!((v[0].elapsed - 83.0).abs() < 1e-9);
        // 0.53 left at 0.47 / 83 s.
        let eta = v[0].eta.unwrap();
        assert!((eta - 0.53 * 83.0 / 0.47).abs() < 0.5, "{eta}");
        // Demo jobs survive an update without them.
        t.update(100.0, std::iter::empty());
        assert_eq!(t.visible(100.0).len(), 2);
        assert_eq!(t.notices().len(), 1);
    }

    /// Not interactive (a modal dialog is open): a click on the panel's Stop does nothing.
    #[test]
    fn non_interactive_panel_ignores_clicks() {
        use egui::accesskit;
        let area = egui::Rect::from_min_size(egui::pos2(0.0, 30.0), egui::vec2(1280.0, 700.0));
        let mut t = BusyTracker::default();
        t.demo(100.0);
        for interactive in [true, false] {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            let mut stop_at = None;
            let mut got = Vec::new();
            for k in 0..12 {
                let events = match (k, stop_at) {
                    (9, Some(p)) => vec![egui::Event::PointerMoved(p)],
                    (10 | 11, Some(p)) => vec![egui::Event::PointerButton {
                        pos: p,
                        button: egui::PointerButton::Primary,
                        pressed: k == 10,
                        modifiers: Default::default(),
                    }],
                    _ => vec![],
                };
                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1280.0, 800.0),
                    )),
                    time: Some(1.0 + 0.05 * f64::from(k)),
                    events,
                    ..Default::default()
                };
                let mut out = ctx.run_ui(input, |ui| {
                    got.extend(overlay(ui.ctx(), area, &t, 100.0, false, interactive));
                });
                if let Some(upd) = out.platform_output.accesskit_update.take() {
                    for (_, n) in &upd.nodes {
                        if n.role() == accesskit::Role::Button
                            && n.label() == Some("Stop")
                            && let Some(b) = n.bounds()
                            && stop_at.is_none()
                        {
                            stop_at = Some(egui::pos2(
                                ((b.x0 + b.x1) / 2.0) as f32,
                                ((b.y0 + b.y1) / 2.0) as f32,
                            ));
                        }
                    }
                }
                out.drop_without_applying_deltas();
            }
            assert!(stop_at.is_some());
            assert_eq!(
                got.iter().any(|a| matches!(a, BusyAction::Stop(_))),
                interactive,
                "interactive {interactive}: {got:?}"
            );
        }
    }
}
