//! Help ▸ Tours (X-1) on the application state: the tasks of [`crate::tour`] are checked
//! here every frame, "Do it for me" performs them through the same paths as the buttons
//! (lower-toolbar functions, popup-menu actions, module windows, their fields and Start), and
//! the callout is drawn next to the control of the step.
//!
//! The context help (F1 / ?, "Help on this window") is here too: [`SaApp::help_topic_of`]
//! maps every window to its section of the user guide.

use eframe::egui::{self, Id, LayerId, Order};
use sa_analysis::{OpKind, Operation};
use sa_core::{DocId, Selection};

use super::{OpenAs, SaApp, doc_window_id, wave_window_id};
use crate::commands::Command;
use crate::help::Topic;
use crate::sonogram_view::ViewAction;
use crate::tour::{self, Anchor, CalloutView, D, Nav, Task, TourId, TourState, Win};

/// Frames after "Do it for me" before the callout says that it is still waiting.
const STALL_FRAMES: u32 = 600;
/// Idle frames after "Do it for me" without the step being done before the button is free
/// again.
const IDLE_FRAMES: u32 = 40;

impl SaApp {
    /// Start a tour (a running one ends; its windows stay).
    pub(super) fn start_tour(&mut self, id: TourId) {
        // A new name in this process's folder: a file an earlier run still has open is never
        // written over (G-2).
        self.tour = Some(TourState::start(id, tour::claim_path(id)));
    }

    /// The tour callout has the keyboard: the pointer is over it or one of its buttons has the
    /// focus (Space and the other shortcuts then do not reach the application).
    pub(super) fn tour_owns_keyboard(&self, ctx: &egui::Context) -> bool {
        self.tour.as_ref().is_some_and(|t| {
            t.callout_focus
                || t.callout
                    .zip(ctx.pointer_hover_pos())
                    .is_some_and(|(r, p)| r.contains(p))
        })
    }

    /// The tour's frame: preparation, the documents of the tour, the task of the current step,
    /// fast-forward (`run_to`), the callout and its buttons, Esc.
    pub(super) fn tour_frame(&mut self, ctx: &egui::Context) {
        let Some(mut t) = self.tour.take() else {
            return;
        };
        if let Some(r) = t.poll_prepare() {
            match r {
                Ok(p) => t.path = Some(p),
                Err(e) => {
                    self.errors.push(format!("Tour {}: {e}", t.id.title()));
                    return;
                }
            }
        }
        if t.id.auto_open()
            && !t.opened
            && let Some(p) = t.path.clone()
        {
            t.opened = true;
            t.open_failed = false;
            t.errors_at = self.errors.len();
            self.open_wav(p);
        }
        self.track_tour_source(&mut t);
        // Opening failed (an error, nothing loading): "Do it for me" opens it again.
        if t.id.auto_open()
            && t.opened
            && !t.open_failed
            && t.doc("src").is_none()
            && self.errors.len() > t.errors_at
            && self.jobs.is_empty()
        {
            t.open_failed = true;
            t.error =
                Some("Could not open the tour's recording: press Do it for me to try again".into());
        }
        if t.baseline().is_none() {
            let b = tour::Baseline {
                doc: self.graph.ids().iter().map(|d| d.0).max().unwrap_or(0),
                win: self.next_win,
                harm_measures: self.harm_measures,
            };
            if let Some(slot) = t.baselines.get_mut(t.step) {
                *slot = Some(b);
            }
        }
        let task = t.current().task;
        // Ready once the signal is written (and, for the tours that open it, open).
        t.loading = t.preparing() || (t.id.auto_open() && t.doc("src").is_none());
        t.done = !t.loading && self.task_done(&mut t, task);
        if t.doing && !t.done {
            t.doing_frames += 1;
            // A failed job (a new error message) or a result that does not pass the check: the
            // button is free again.
            if self.errors.len() > t.errors_at {
                t.doing = false;
                t.error = self.errors.last().cloned();
                t.run_to = None;
            }
            t.idle_frames = if self.tour_idle() {
                t.idle_frames + 1
            } else {
                0
            };
            if t.doing && t.idle_frames > IDLE_FRAMES {
                t.doing = false;
                t.error = Some(
                    "The result does not complete the step yet: check the window, adjust and try \
                     again"
                        .into(),
                );
                t.run_to = None;
            }
        }
        // Repaint while something runs on its own (the preparation job is not an app job).
        if t.busy() || t.doing {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
        // Fast-forward: "Do it for me" on every step before `run_to`.
        if let Some(to) = t.run_to {
            if t.step >= to || t.error.is_some() {
                t.run_to = None;
            } else if t.done {
                let next = t.step + 1;
                t.go(next);
            } else if !t.doing && !t.loading {
                self.tour_do(&mut t, task);
            }
        }
        let mut nav = None;
        // Esc ends the tour unless something else had the keyboard in the last frame (egui has
        // already cleared the focus / closed the popup, and the explorer closed itself, by now).
        let blocked = t.esc_blocked || self.esc_owner(ctx, t.callout_focus);
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) && !blocked {
            nav = Some(Nav::Exit);
        }
        if self.screenshot.is_none() || t.run_to.is_none() {
            let step = t.current();
            let target = self.anchor_rect(ctx, &t, step.anchor);
            let status = if t.preparing() {
                Some(Err("Preparing the tour's signal...".to_string()))
            } else if t.loading {
                Some(Err("Opening the tour's recording...".to_string()))
            } else {
                match (step.task, t.done) {
                    (Task::Read, _) => None,
                    (_, true) => Some(Ok("Done".to_string())),
                    (_, false) if t.doing && t.doing_frames > STALL_FRAMES => Some(Err(
                        "Still waiting for the result (the status bar shows the running jobs)"
                            .into(),
                    )),
                    (_, false) if t.doing => Some(Err("Working...".to_string())),
                    (_, false) => {
                        Some(Err("Do it in the window, or press Do it for me".to_string()))
                    }
                }
            };
            let steps = t.id.steps().len();
            let text = tour::expand(ctx, step.text);
            let view = CalloutView {
                tour: t.id.title(),
                step: t.step,
                steps,
                title: step.title,
                text: &text,
                status,
                error: t.error.as_deref(),
                can_do: step.task != Task::Read || t.open_failed,
                doing: (t.doing || t.loading) && !t.open_failed,
                can_next: !t.loading && (t.done || step.task == Task::Read),
                last: t.is_last(),
                target,
            };
            let last = t.callout.map_or(egui::vec2(380.0, 200.0), |r| r.size());
            let (n, rect, focus) = tour::callout(ctx, &view, last);
            t.callout = Some(rect);
            t.callout_focus = focus;
            nav = nav.or(n);
        }
        match nav {
            Some(Nav::Exit) => return,
            Some(Nav::Next) if t.is_last() => return,
            Some(Nav::Next | Nav::Skip) => {
                let next = t.step + 1;
                t.go(next);
            }
            Some(Nav::Back) => {
                let prev = t.step.saturating_sub(1);
                t.go(prev);
            }
            Some(Nav::DoIt) if t.open_failed => {
                t.opened = false;
                t.open_failed = false;
                t.error = None;
            }
            Some(Nav::DoIt) => self.tour_do(&mut t, task),
            None => {}
        }
        t.esc_blocked = self.esc_owner(ctx, t.callout_focus);
        self.tour = Some(t);
    }

    /// Something other than the tour owns Esc now: a popup, a modal, a focused widget, the
    /// explorer, the generator or a modal-like dialog (a focused callout button does not
    /// count: `callout_focus`).
    fn esc_owner(&self, ctx: &egui::Context, callout_focus: bool) -> bool {
        egui::Popup::is_any_open(ctx)
            || ctx.memory(|m| m.top_modal_layer().is_some())
            || (ctx.memory(|m| m.focused().is_some()) && !callout_focus)
            || self.explorer.open
            || self.generator.open
            || self.show_mouse_help
            || self.show_about
            || self.save_dialog.is_some()
            || self.correct_br.is_some()
            || !self.errors.is_empty()
    }

    /// No job runs and the module windows have nothing pending ("Do it for me" waits for
    /// this before it gives up on a result that does not complete the step).
    fn tour_idle(&mut self) -> bool {
        self.jobs.is_empty()
            && self
                .phaseplanes
                .iter()
                .all(|w| !w.computing && !w.dirty && !w.isd.busy)
            && self
                .harmonics
                .iter()
                .all(|h| !h.computing && !h.dirty && !h.measuring)
            && self.ofdms.iter_mut().all(|w| w.is_settled())
            && self.fsks.iter_mut().all(|w| w.is_settled())
            && self
                .views
                .values_mut()
                .all(|v| v.wave.as_mut().is_none_or(|w| w.is_settled()))
    }

    /// The generated file's document is the tour's `src` (opened by the tour or the user).
    /// Its sonogram shows the whole record (not SA's 1 column per pixel), so the steps' times
    /// (e.g. "drag from 2 s to 6 s") are wide enough to drag.
    fn track_tour_source(&mut self, t: &mut TourState) {
        if t.doc("src").is_some_and(|d| self.graph.contains(d)) {
            return;
        }
        let Some(path) = &t.path else {
            return;
        };
        if let Some(id) = self
            .graph
            .iter()
            .find(|n| {
                n.parent.is_none()
                    && n.signal
                        .info
                        .source_path
                        .as_deref()
                        .is_some_and(|p| sa_io::same_file(p, path))
            })
            .map(|n| n.id)
        {
            t.set_doc("src", id);
            if let Some(v) = self.views.get_mut(&id) {
                v.sono.show_whole_record();
            }
        }
    }

    /// Live document of role `d`.
    fn tour_doc(&self, t: &TourState, d: D) -> Option<DocId> {
        t.doc(d).filter(|id| self.graph.contains(*id))
    }

    /// The newest child of `parent` made by operation `op` (and at sample rate `sr`).
    fn child_by_op(&self, parent: DocId, op: &str, sr: Option<f64>) -> Option<DocId> {
        self.graph
            .iter()
            .filter(|n| n.parent == Some(parent) && n.op.name == op)
            .filter(|n| sr.is_none_or(|sr| (n.signal.info.sample_rate - sr).abs() < 1e-6 * sr))
            .map(|n| n.id)
            .max_by_key(|id| id.0)
    }

    /// Whether `task` is done in the current state (records the documents a step made).
    fn task_done(&mut self, t: &mut TourState, task: Task) -> bool {
        let sel = |a: &SaApp, d: D| {
            a.tour_doc(t, d)
                .and_then(|id| a.graph.get(id))
                .map(|n| (n.selection, n.signal.info.sample_rate))
        };
        let v_ok = |s: Option<(Selection, f64)>, min: f64| {
            s.and_then(|(s, sr)| s.time.map(|(a, b)| (b - a) as f64 / sr >= min))
                .unwrap_or(false)
        };
        let h_ok = |s: Option<(Selection, f64)>, must: (f64, f64), max: f64| {
            s.and_then(|(s, _)| s.freq)
                .is_some_and(|(lo, hi)| lo <= must.0 && hi >= must.1 && hi - lo <= max)
        };
        let doc = |d: D| self.tour_doc(t, d);
        let base = t.baseline().unwrap_or_default();
        match task {
            Task::Read => true,
            Task::OpenFile => doc("src").is_some(),
            Task::VMarkers { doc: d, min, .. } => v_ok(sel(self, d), min),
            Task::HMarkers {
                doc: d, must, max, ..
            } => h_ok(sel(self, d), must, max),
            Task::Select {
                doc: d,
                min,
                must,
                max,
                ..
            } => v_ok(sel(self, d), min) && h_ok(sel(self, d), must, max),
            Task::InfoOn { doc: d } => doc(d)
                .and_then(|id| self.views.get(&id))
                .is_some_and(|v| v.sono.info_on),
            // Open now: a WF closed again (its view kept) does not count.
            Task::OpenWave { doc: d } => doc(d)
                .and_then(|id| self.views.get(&id))
                .is_some_and(|v| v.wave.is_some() && (v.body != OpenAs::Sonogram || v.wave_open)),
            Task::ZoomIn { doc: d } => doc(d).and_then(|id| self.views.get(&id)).is_some_and(|v| {
                let (lo, hi) = v.sono.view.freq_changed();
                lo || hi || v.sono.view.span_t() < 0.9 * v.sono.view.duration()
            }),
            Task::Tool { doc: d, op, out } => {
                let Some(c) = doc(d)
                    .and_then(|id| self.child_by_op(id, op.name(), None))
                    .filter(|c| c.0 > base.doc)
                else {
                    return false;
                };
                t.set_doc(out, c);
                true
            }
            Task::Resample { doc: d, sr, out } => {
                let Some(c) = doc(d)
                    .and_then(|id| self.child_by_op(id, "resample", Some(sr)))
                    .filter(|c| c.0 > base.doc)
                else {
                    return false;
                };
                t.set_doc(out, c);
                true
            }
            // An ADP of this step on the document (its result window), and the session's Br.
            Task::Adp {
                doc: d, br, tol, ..
            } => {
                doc(d).is_some_and(|id| {
                    self.results.iter().any(|r| {
                        r.id > base.win
                            && r.doc == id
                            && matches!(r.kind, crate::results::ResultKind::Adp(_))
                    })
                }) && self.shared.br_set
                    && (self.shared.br - br).abs() <= tol * br
            }
            Task::Harmonics { doc: d } => {
                doc(d).is_some_and(|id| self.harmonics.iter().any(|h| h.doc == id))
            }
            Task::HarmN { doc: d, n } => doc(d).is_some_and(|id| {
                self.harmonics.iter().any(|h| {
                    h.doc == id
                        && !h.computing
                        && !h.dirty
                        && h.q.as_ref().is_some_and(|q| q.n == n)
                })
            }),
            // A Measurement of Freq of the (q) window finished in this step (the same value as
            // an earlier run counts too), and Sc is near the carrier.
            Task::HarmMeasure { carrier, tol, .. } => {
                self.harm_measures > base.harm_measures
                    && self.shared.sc.is_some_and(|sc| (sc - carrier).abs() <= tol)
            }
            Task::PhasePlane { doc: d } => {
                doc(d).is_some_and(|id| self.phaseplanes.iter().any(|w| w.doc == id))
            }
            Task::PpStart { doc: d, kind } => {
                let kind = sa_analysis::phaseplane::ConstellationKind::parse(kind);
                doc(d).is_some_and(|id| {
                    self.phaseplanes.iter().any(|w| {
                        w.doc == id
                            && Some(w.params.kind) == kind
                            && !w.computing
                            && !w.dirty
                            && w.result.is_some()
                            && w.result_is_current()
                    })
                })
            }
            Task::Isd { doc: d, .. } => doc(d).is_some_and(|id| {
                self.phaseplanes
                    .iter()
                    .any(|w| w.doc == id && w.corr_on().is_some() && !w.isd.busy)
            }),
            Task::PpCorrected { doc: d, mer } => doc(d).is_some_and(|id| {
                self.phaseplanes.iter().any(|w| {
                    w.doc == id
                        && w.corr_on().is_some()
                        && !w.computing
                        && !w.dirty
                        && w.result_is_current()
                        && w.result
                            .as_ref()
                            .is_some_and(|r| r.stats.carrier_locked && r.stats.mer_db >= mer)
                })
            }),
            Task::CountFreqs { doc: d, n } => {
                let Some(id) = doc(d) else {
                    return false;
                };
                let found = self
                    .views
                    .get(&id)
                    .and_then(|v| v.wave.as_ref())
                    .and_then(|w| w.hist_grid())
                    == Some(n);
                // "Do it for me" also presses Set n-Ary once the grid is found.
                if found
                    && t.doing
                    && let Some(node) = self.graph.get_mut(id)
                    && node.params.n_ary != Some(n as u32)
                {
                    node.params.n_ary = Some(n as u32);
                }
                found
            }
            Task::FskDem { doc: d, levels } => {
                let Some(id) = doc(d) else {
                    return false;
                };
                self.fsks.iter_mut().any(|w| {
                    w.doc == id
                        && w.params.levels == levels
                        && w.is_settled()
                        && w.bits_for_viewer().is_some_and(|b| !b.is_empty())
                })
            }
            Task::Ofdm { doc: d } => {
                doc(d).is_some_and(|id| self.ofdms.iter().any(|w| w.doc == id))
            }
            Task::FindCt { doc: d } => {
                doc(d).is_some_and(|id| self.ofdms.iter().any(|w| w.doc == id && w.cand.is_some()))
            }
            Task::OfdmAdp { doc: d } => doc(d).is_some_and(|id| {
                self.ofdms
                    .iter()
                    .any(|w| w.doc == id && w.adp.is_some() && w.cand.is_some())
            }),
            Task::ListOfK { doc: d } => {
                doc(d).is_some_and(|id| self.ofdms.iter().any(|w| w.doc == id && w.has_k_list()))
            }
            Task::Channels { doc: d } => {
                doc(d).is_some_and(|id| self.ofdms.iter().any(|w| w.doc == id && w.has_channels()))
            }
        }
    }

    /// "Do it for me": perform `task` (a failure is shown in the callout).
    fn tour_do(&mut self, t: &mut TourState, task: Task) {
        t.error = None;
        t.errors_at = self.errors.len();
        t.idle_frames = 0;
        match self.tour_action(t, task) {
            Ok(()) => {
                t.doing = true;
                t.doing_frames = 0;
            }
            Err(e) => {
                t.error = Some(e);
                t.run_to = None;
            }
        }
    }

    fn tour_action(&mut self, t: &mut TourState, task: Task) -> Result<(), String> {
        let need = |a: &SaApp, d: D| {
            a.tour_doc(t, d).ok_or_else(|| {
                format!("The window '{d}' of an earlier step is missing: go Back and do that step")
            })
        };
        let set_sel =
            |a: &mut SaApp, id: DocId, time: Option<(f64, f64)>, freq: Option<(f64, f64)>| {
                if let Some(n) = a.graph.get_mut(id) {
                    let sr = n.signal.info.sample_rate;
                    let len = n.signal.info.len;
                    if let Some((t0, t1)) = time {
                        let s = |x: f64| ((x.max(0.0) * sr).round() as usize).min(len);
                        n.selection.time = Some((s(t0), s(t1)));
                    }
                    if let Some(f) = freq {
                        n.selection.freq = Some(f);
                    }
                }
                a.focus = Some(id);
            };
        match task {
            Task::Read => {}
            Task::OpenFile => {
                let p = t.path.clone().ok_or("The tour's signal is not ready yet")?;
                self.open_wav(p);
            }
            Task::VMarkers { doc, t: tt, .. } => {
                let id = need(self, doc)?;
                set_sel(self, id, Some(tt), None);
            }
            Task::HMarkers { doc, f, .. } => {
                let id = need(self, doc)?;
                set_sel(self, id, None, Some(f));
            }
            Task::Select { doc, t: tt, f, .. } => {
                let id = need(self, doc)?;
                set_sel(self, id, Some(tt), Some(f));
            }
            Task::InfoOn { doc } => {
                let id = need(self, doc)?;
                if let Some(v) = self.views.get_mut(&id) {
                    v.sono.info_on = true;
                }
            }
            Task::OpenWave { doc } => {
                let id = need(self, doc)?;
                self.handle_action(id, ViewAction::OpenWave);
            }
            Task::ZoomIn { doc } => {
                let id = need(self, doc)?;
                self.doc_command(id, Command::ZoomToMarkers)?;
            }
            Task::Tool { doc, op, .. } => {
                let id = need(self, doc)?;
                let cmd = match op {
                    OpKind::Copy => Some(Command::Copy),
                    OpKind::ShiftDown => Some(Command::ShiftDown),
                    OpKind::PhaseDetector => Some(Command::PhaseDetector),
                    OpKind::Filter => Some(Command::Filter),
                    _ => None,
                };
                match cmd {
                    Some(c) => self.doc_command(id, c)?,
                    None => {
                        let node = self.graph.get(id).ok_or("no window")?;
                        let o = Operation::new(op);
                        o.check(&node.signal, &node.selection)?;
                        self.focus = Some(id);
                        self.handle_action(id, ViewAction::Op(o));
                    }
                }
            }
            Task::Resample { doc, sr, .. } => {
                let id = need(self, doc)?;
                if let Some(v) = self.views.get_mut(&id) {
                    // Field 24, as typed.
                    let mut st = v.sono.session_state();
                    st.settings = None;
                    st.range = None;
                    st.rs_text = Some(crate::info_overlay::num(sr, 6));
                    v.sono.restore_session(&st);
                }
                self.doc_command(id, Command::Resample)?;
            }
            Task::Adp { doc, f, .. } => {
                let id = need(self, doc)?;
                if let Some(f) = f
                    && self
                        .graph
                        .get(id)
                        .is_some_and(|n| n.selection.freq.is_none())
                {
                    set_sel(self, id, None, Some(f));
                }
                self.focus = Some(id);
                self.handle_action(id, ViewAction::Adp);
            }
            Task::Harmonics { doc } => {
                let id = need(self, doc)?;
                self.doc_command(id, Command::Harmonics)?;
            }
            Task::HarmN { doc, n } => {
                let id = need(self, doc)?;
                let h = self
                    .harmonics
                    .iter_mut()
                    .rev()
                    .find(|h| h.doc == id)
                    .ok_or("Open the Harmonics window first (the previous step)")?;
                // N field + Stⁿ.
                let mut st = h.session_state();
                st.n = n;
                h.restore_session(&st);
            }
            Task::HarmMeasure { doc, carrier, .. } => {
                let id = need(self, doc)?;
                let h = self
                    .harmonics
                    .iter_mut()
                    .rev()
                    .find(|h| h.doc == id)
                    .ok_or("Open the Harmonics window first")?;
                let q = h.q.clone().ok_or("Press Stⁿ first (the previous step)")?;
                if h.computing || h.measuring {
                    return Err("The Harmonics window is busy: try again in a moment".into());
                }
                // The carrier line in the (q) domain: N·(fc − the window's carrier).
                let f = f64::from(q.n) * (carrier - q.carrier);
                let len = q.signal.info.len;
                let qsel = Selection::default()
                    .with_time(0, len)
                    .with_freq(f - 60.0, f + 60.0);
                h.qsel = qsel;
                h.measuring = true;
                let win = h.id;
                self.handle_harm(win, crate::harmonics_view::HarmonicsAction::Measure(qsel));
            }
            Task::PhasePlane { doc } => {
                let id = need(self, doc)?;
                self.doc_command(id, Command::PhasePlane)?;
            }
            Task::PpStart { doc, kind } => {
                let id = need(self, doc)?;
                let w = self.pp_of(id)?;
                if let Some(k) = sa_analysis::phaseplane::ConstellationKind::parse(kind) {
                    w.params.kind = k;
                }
                w.params.pll = sa_analysis::phaseplane::PllSpeed::Medium;
                w.press_start();
            }
            Task::Isd { doc, degree } => {
                let id = need(self, doc)?;
                let w = self.pp_of(id)?;
                if w.isd.busy {
                    return Err("The corrector is running".into());
                }
                w.isd.show = true;
                (w.isd.params.am, w.isd.params.xn) = (false, true);
                w.isd.params.degree = degree;
                let mut p = w.isd.params;
                p.carrier = w.params.carrier;
                p.br = w.params.br;
                p.kind = w.params.kind;
                p.n_ary = w.params.n_ary;
                p.rrc = w.params.rrc;
                let win = w.id;
                // More ▾ ▸ Run to convergence on a new session.
                self.start_isd(win, crate::loader::IsdTask::NewAuto(p, 40));
            }
            Task::PpCorrected { doc, .. } => {
                let id = need(self, doc)?;
                let w = self.pp_of(id)?;
                if w.corr_on().is_none() {
                    return Err("Run the ISD corrector first (the previous step)".into());
                }
                w.press_start();
            }
            Task::CountFreqs { doc, .. } => {
                let id = need(self, doc)?;
                // On the WF the user sees: (re)open it if it was closed.
                self.show_wave(id, false);
                let (Some(node), Some(v)) = (self.graph.get(id), self.views.get_mut(&id)) else {
                    return Err("no window".into());
                };
                let w = v.wave.as_mut().ok_or("The WF window is not open")?;
                let (lo, hi) = extreme_levels(&node.signal, &node.selection)
                    .ok_or("No clear levels in the WF signal")?;
                w.startup_hist(&node.signal, &node.selection, lo, hi);
            }
            Task::FskDem { doc, levels } => {
                let id = need(self, doc)?;
                self.show_wave(id, false);
                let markers = self
                    .views
                    .get(&id)
                    .and_then(|v| v.wave.as_ref())
                    .and_then(|w| w.hist_markers());
                self.focus = Some(id);
                self.handle_action(id, ViewAction::FskDemod { levels, markers });
            }
            Task::Ofdm { doc } => {
                let id = need(self, doc)?;
                self.doc_command(id, Command::Ofdm)?;
            }
            Task::FindCt { doc } => {
                let w = self.ofdm_of(need(self, doc)?)?;
                w.tab = crate::ofdm_view::Tab::FindCt;
                w.set_auto(crate::ofdm_view::Auto::FindCt);
            }
            Task::OfdmAdp { doc } => {
                let w = self.ofdm_of(need(self, doc)?)?;
                if w.cand.is_none() {
                    return Err("Run Find CT first".into());
                }
                w.press_adp();
            }
            Task::ListOfK { doc } => {
                let w = self.ofdm_of(need(self, doc)?)?;
                w.press_list_of_k();
            }
            Task::Channels { doc } => {
                let w = self.ofdm_of(need(self, doc)?)?;
                if w.cand.is_none() {
                    return Err("Run Find CT first".into());
                }
                w.press_channels();
            }
        }
        Ok(())
    }

    /// Run a menu command / toolbar function on document `id` (made the active window).
    fn doc_command(&mut self, id: DocId, cmd: Command) -> Result<(), String> {
        let (Some(node), Some(v)) = (self.graph.get(id), self.views.get_mut(&id)) else {
            return Err("no window".into());
        };
        if v.body != OpenAs::Sonogram {
            return Err("the window shows no sonogram".into());
        }
        if let Some(Err(why)) = v.sono.command_check(cmd, &node.signal, &node.selection) {
            return Err(format!("{}: {why}", crate::commands::info(cmd).label));
        }
        let a = v.sono.run_command(cmd, &node.signal, &node.selection);
        self.active = Some(id);
        self.focus = Some(id);
        if let Some(a) = a {
            self.handle_action(id, a);
        }
        Ok(())
    }

    fn pp_of(&mut self, doc: DocId) -> Result<&mut crate::phaseplane_view::PhasePlaneWin, String> {
        self.phaseplanes
            .iter_mut()
            .rev()
            .find(|w| w.doc == doc)
            .ok_or_else(|| "Open PhasePlane first (14)".to_string())
    }

    fn ofdm_of(&mut self, doc: DocId) -> Result<&mut crate::ofdm_view::OfdmWin, String> {
        self.ofdms
            .iter_mut()
            .rev()
            .find(|w| w.doc == doc)
            .ok_or_else(|| "Open the OFDM window first".to_string())
    }

    /// Screen rectangle of a step's anchor.
    fn anchor_rect(&self, ctx: &egui::Context, t: &TourState, a: Anchor) -> Option<egui::Rect> {
        match a {
            Anchor::Menu(m) => self
                .menu_ids
                .get(m)
                .and_then(|id| ctx.read_response(*id))
                .map(|r| r.rect),
            Anchor::Win(w) => self
                .tour_window(t, w)
                .and_then(|id| self.window_rect(ctx, id)),
            Anchor::Control(w, name) => {
                let wid = self.tour_window(t, w);
                wid.and_then(|id| {
                    tour::find_anchor(ctx, name, Some(LayerId::new(Order::Middle, id)))
                })
                .or_else(|| wid.and_then(|id| self.window_rect(ctx, id)))
            }
        }
    }

    /// The window rectangle (title bar included) of window `id`, if shown.
    fn window_rect(&self, ctx: &egui::Context, id: Id) -> Option<egui::Rect> {
        let shown = self.mdi.windows().iter().find(|w| w.id == id)?;
        let layer = LayerId::new(Order::Middle, id);
        Some(
            ctx.memory(|m| m.area_rect(layer.id))
                .unwrap_or(shown.content),
        )
    }

    /// Window id of a tour window.
    fn tour_window(&self, t: &TourState, w: Win) -> Option<Id> {
        let doc = |d: D| self.tour_doc(t, d);
        Some(match w {
            Win::Doc(d) => doc_window_id(doc(d)?),
            // A WF opened from the sonogram is its own window; a WF body is the doc window.
            Win::Wave(d) => {
                let id = doc(d)?;
                match self.views.get(&id) {
                    Some(v) if v.body == OpenAs::Sonogram => wave_window_id(id),
                    _ => doc_window_id(id),
                }
            }
            Win::PhasePlane(d) => {
                let id = doc(d)?;
                let w = self.phaseplanes.iter().rev().find(|w| w.doc == id)?;
                Id::unique(("phaseplane", w.id))
            }
            Win::Harmonics(d) => {
                let id = doc(d)?;
                let h = self.harmonics.iter().rev().find(|h| h.doc == id)?;
                Id::unique(("harmonics", h.id))
            }
            Win::Fsk(d) => {
                let id = doc(d)?;
                let w = self.fsks.iter().rev().find(|w| w.doc == id)?;
                Id::unique(("fsk", w.id))
            }
            Win::Ofdm(d) => {
                let id = doc(d)?;
                let w = self.ofdms.iter().rev().find(|w| w.doc == id)?;
                Id::unique(("ofdm", w.id))
            }
        })
    }

    // ------------------------------------------------------------------ context help

    /// The user-guide topic of window `id` (`None`: not a window of this program).
    pub(super) fn help_topic_of(&self, id: Id) -> Option<Topic> {
        for (&d, v) in &self.views {
            if id == doc_window_id(d) {
                return Some(match v.body {
                    OpenAs::Sonogram => Topic::Sonogram,
                    _ if v.wave.as_ref().is_some_and(|w| w.in_vmw()) => Topic::Vmw,
                    _ => Topic::WaveForm,
                });
            }
            if id == wave_window_id(d) {
                return Some(if v.wave.as_ref().is_some_and(|w| w.in_vmw()) {
                    Topic::Vmw
                } else {
                    Topic::WaveForm
                });
            }
        }
        let is = |kind: &str, w: u64| id == Id::unique((kind, w));
        if self.phaseplanes.iter().any(|w| is("phaseplane", w.id)) {
            return Some(Topic::PhasePlane);
        }
        if self.harmonics.iter().any(|w| is("harmonics", w.id)) {
            return Some(Topic::Harmonics);
        }
        if self.aofs.iter().any(|w| is("aof", w.id)) {
            return Some(Topic::Aof);
        }
        if self.fsks.iter().any(|w| is("fsk", w.id)) {
            return Some(Topic::Fsk);
        }
        if self.bitwins.iter().any(|w| is("bits", w.id)) {
            return Some(Topic::BitViewer);
        }
        if self.ofdms.iter().any(|w| is("ofdm", w.id)) {
            return Some(Topic::Ofdm);
        }
        if self.multitones.iter().any(|w| is("multitone", w.id)) {
            return Some(Topic::Multitone);
        }
        if self.spectra.iter().any(|w| is("spectrum", w.id)) {
            return Some(Topic::Spectrum);
        }
        if self.results.iter().any(|w| is("result", w.id)) {
            return Some(Topic::Measurement);
        }
        Some(match id {
            _ if id == crate::explorer::window_id() => Topic::OpenFile,
            _ if id == crate::gen_dialog::window_id() => Topic::Generator,
            _ if id == Id::unique("keyboard_shortcuts") => Topic::Shortcuts,
            _ if id == Id::unique("signal_info_window") => Topic::Sonogram,
            _ if id == crate::help::window_id() => Topic::Contents,
            _ => return None,
        })
    }

    /// F1 / ?: the help at the topic of the topmost window (the active signal window's when
    /// none of ours is on top; the start of the guide without windows).
    pub(super) fn context_help(&mut self, ctx: &egui::Context) {
        let top = ctx.memory(|m| {
            let areas = m.areas();
            m.layer_ids()
                .filter(|l| {
                    l.order == Order::Middle
                        && areas.is_visible(l)
                        && areas.parent_layer(*l).is_none()
                })
                .filter(|l| l.id != crate::help::window_id())
                .last()
        });
        let topic = top
            .and_then(|l| self.help_topic_of(l.id))
            .or_else(|| self.active.map(|_| Topic::Sonogram))
            .unwrap_or(Topic::Contents);
        self.help.open_topic(topic);
    }

    /// The help window, the title-bar "Help on this window" requests, and the same item in
    /// the title-bar popup of the dialogs with a standard title bar (explorer, generator,
    /// result windows).
    pub(super) fn help_frame(&mut self, ctx: &egui::Context) {
        if let Some(id) = self.mdi.take_help() {
            let t = self.help_topic_of(id).unwrap_or(Topic::Contents);
            self.help.open_topic(t);
        }
        let mut dialogs = vec![crate::explorer::window_id(), crate::gen_dialog::window_id()];
        dialogs.extend(self.results.iter().map(|r| Id::unique(("result", r.id))));
        for id in dialogs {
            if title_help_menu(ctx, id)
                && let Some(t) = self.help_topic_of(id)
            {
                self.help.open_topic(t);
            }
        }
        let hid = crate::help::window_id();
        if self.mdi.take_close(hid) {
            self.help.open = false;
        }
        if let Some(r) = self.help.ui(ctx) {
            self.mdi.note(hid, "User Guide", r);
        }
    }
}

/// The popup of the title bar of a window with egui's own title bar: "Help on this window".
/// `true` when chosen.
fn title_help_menu(ctx: &egui::Context, window: Id) -> bool {
    let Some(r) = ctx.read_response(window.with("__title_click")) else {
        return false;
    };
    let mut chosen = false;
    r.context_menu(|ui| {
        if ui
            .button("Help on this window")
            .on_hover_text("The User Guide at the section about this window (F1)")
            .clicked()
        {
            chosen = true;
            ui.close();
        }
    });
    chosen
}

/// The lowest and the highest level of a detector output (WaveForm in Hz) in the V fragment:
/// the outer peaks of its value histogram (where SA's user drags the Sum markers).
fn extreme_levels(signal: &sa_core::Signal, sel: &Selection) -> Option<(f64, f64)> {
    use sa_analysis::fsk::histogram as h;
    let sa_core::Samples::Real(x) = &signal.samples else {
        return None;
    };
    let (a, b) = sel.time_clamped(x.len()).unwrap_or((0, x.len()));
    let x = &x[a..b];
    let range = h::finite_range(x)?;
    let hist = h::value_histogram(x, Some(range), 2048);
    let peaks = h::find_peaks(&hist, range, 2.0, 0.15);
    let (lo, hi) = (peaks.first()?.pos, peaks.last()?.pos);
    (hi > lo).then_some((lo, hi))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn app() -> SaApp {
        SaApp::with_context(egui::Context::default(), None, Default::default())
    }

    /// One full frame of the app in a headless context (no GPU) with `events`.
    fn frame(a: &mut SaApp, events: Vec<egui::Event>) {
        let ctx = a.ctx.clone();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1400.0, 900.0),
            )),
            events,
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let out = ctx.run_ui(input, |ui| eframe::App::ui(a, ui, &mut f));
        out.drop_without_applying_deltas();
    }

    /// Run every tour from start to end with "Do it for me" on each step (fast-forward), as
    /// the screenshot mode does. Returns the app at the last step.
    fn run_tour(id: TourId) -> SaApp {
        let mut a = app();
        run_tour_in(&mut a, id);
        a
    }

    /// [`run_tour`] in an existing app.
    fn run_tour_in(a: &mut SaApp, id: TourId) {
        a.start_tour(id);
        let n = id.steps().len();
        a.tour.as_mut().unwrap().run_to = Some(n - 1);
        let t0 = Instant::now();
        loop {
            frame(a, Vec::new());
            let t = a
                .tour
                .as_ref()
                .unwrap_or_else(|| panic!("{id:?}: the tour ended; errors {:?}", a.errors));
            assert!(
                t.error.is_none(),
                "{id:?} step {} '{}': {:?}",
                t.step + 1,
                t.current().title,
                t.error
            );
            assert!(
                a.errors.is_empty(),
                "{id:?} step {}: {:?}",
                t.step + 1,
                a.errors
            );
            if t.step == n - 1 && t.run_to.is_none() {
                break;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(240),
                "{id:?}: stuck at step {} '{}' (doing {}, done {})",
                t.step + 1,
                t.current().title,
                t.doing,
                t.done
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        // Let the jobs of the last steps finish (playback, tiles).
        for _ in 0..20 {
            frame(a, Vec::new());
        }
    }

    /// A second PSK tour in the same session completes too (the same signal gives the same
    /// Sc: the step waits for a new measurement, not a new value).
    #[test]
    fn tour_psk_twice_in_one_session() {
        let mut a = app();
        run_tour_in(&mut a, TourId::Psk);
        let first = a.shared.sc;
        let src1 = src(&a);
        run_tour_in(&mut a, TourId::Psk);
        let src2 = src(&a);
        assert_ne!(src1, src2, "the second tour has its own file and window");
        assert_eq!(a.shared.sc, first, "the same Sc again");
        let w = a
            .phaseplanes
            .iter()
            .find(|w| w.doc == src2)
            .expect("PhasePlane");
        assert!(w.corr_on().is_some());
    }

    /// Press and release `k` (with the pointer at `at`).
    fn key(a: &mut SaApp, k: egui::Key, modifiers: egui::Modifiers, at: Option<egui::Pos2>) {
        let ev = |pressed| egui::Event::Key {
            key: k,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers,
        };
        let mv: Vec<egui::Event> = at.map(egui::Event::PointerMoved).into_iter().collect();
        frame(a, mv.iter().cloned().chain([ev(true)]).collect());
        frame(a, mv.into_iter().chain([ev(false)]).collect());
    }

    /// Click the callout button registered as anchor `name`.
    fn click(a: &mut SaApp, name: &str) {
        let r = tour::find_anchor(&a.ctx, name, None).unwrap_or_else(|| panic!("no {name}"));
        let p = r.center();
        let btn = |pressed| egui::Event::PointerButton {
            pos: p,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        frame(a, vec![egui::Event::PointerMoved(p)]);
        frame(a, vec![btn(true)]);
        frame(a, vec![btn(false)]);
        frame(a, Vec::new());
    }

    fn src(a: &SaApp) -> DocId {
        a.tour.as_ref().unwrap().doc("src").expect("src")
    }

    #[test]
    fn tour_first_steps_runs_to_the_end() {
        let a = run_tour(TourId::FirstSteps);
        let id = src(&a);
        let n = a.graph.get(id).unwrap();
        let sr = n.signal.info.sample_rate;
        let (t0, t1) = n.selection.time.unwrap();
        assert!(((t1 - t0) as f64 / sr - 4.0).abs() < 0.01);
        assert_eq!(n.selection.freq, Some((1000.0, 2600.0)));
        let v = &a.views[&id];
        assert!(v.sono.info_on);
        assert!(v.sono.view.span_t() < 5.0, "zoomed to the V markers");
        assert!(
            n.signal.info.source_path.is_some(),
            "opened from the generated file"
        );
    }

    #[test]
    fn tour_psk_ends_locked_with_good_mer() {
        let a = run_tour(TourId::Psk);
        let id = src(&a);
        assert!((a.shared.br - 1200.0).abs() < 1.0, "Br {}", a.shared.br);
        assert!(
            (a.shared.sc.unwrap() - 1800.0).abs() < 1.0,
            "Sc {:?}",
            a.shared.sc
        );
        assert!(
            a.graph
                .iter()
                .any(|n| n.parent == Some(id) && n.op.name == "envelope")
        );
        let w = a
            .phaseplanes
            .iter()
            .find(|w| w.doc == id)
            .expect("PhasePlane");
        assert!(w.corr_on().is_some(), "Corr-ON");
        let r = w.result.as_ref().expect("result");
        assert!(
            r.stats.carrier_locked && r.stats.clock_locked,
            "{:?}",
            r.stats
        );
        assert!(r.stats.mer_db > 20.0, "MER {}", r.stats.mer_db);
        assert_eq!(
            w.params.kind,
            sa_analysis::phaseplane::ConstellationKind::Qam16
        );
    }

    #[test]
    fn tour_fsk_ends_with_mfsk4_bits() {
        let a = run_tour(TourId::Fsk);
        let t = a.tour.as_ref().unwrap();
        let rs = t.doc("rs").unwrap();
        assert!((a.graph.get(rs).unwrap().signal.info.sample_rate - 3000.0).abs() < 1e-9);
        let pd = t.doc("pd").unwrap();
        let node = a.graph.get(pd).unwrap();
        assert_eq!(node.op.name, "phase_detector");
        assert_eq!(node.params.n_ary, Some(4), "Set n-Ary");
        assert_eq!(
            a.views[&pd].wave.as_ref().unwrap().hist_grid(),
            Some(4),
            "Count freqs"
        );
        assert!((a.shared.br - 100.0).abs() < 1.0);
        let mut a = a;
        let w = a.fsks.iter_mut().find(|w| w.doc == pd).expect("MFSK dem");
        assert_eq!(w.params.levels, 4);
        let bits = w.bits_for_viewer().unwrap();
        // 6 s at 100 Bd, 2 bits per symbol, both values present.
        assert!(bits.len() > 1000, "{}", bits.len());
        let ones = bits.iter().filter(|b| **b == 1).count();
        assert!(ones > bits.len() / 4 && ones < bits.len() * 3 / 4);

        // U-30: the "Its WaveForm" step counts only while the WF is open; Count freqs / FSK
        // dem "Do it" reopen the closed WF instead of working on a hidden one.
        let mut t = a.tour.take().unwrap();
        assert!(a.task_done(&mut t, Task::OpenWave { doc: "pd" }));
        a.views.get_mut(&pd).unwrap().wave_open = false;
        assert!(
            !a.task_done(&mut t, Task::OpenWave { doc: "pd" }),
            "a closed WF is not done"
        );
        a.tour_action(&mut t, Task::CountFreqs { doc: "pd", n: 4 })
            .unwrap();
        assert!(a.views[&pd].wave_open, "Count freqs reopens the WF");
        assert!(a.task_done(&mut t, Task::OpenWave { doc: "pd" }));
        a.views.get_mut(&pd).unwrap().wave_open = false;
        a.tour_action(
            &mut t,
            Task::FskDem {
                doc: "pd",
                levels: 4,
            },
        )
        .unwrap();
        assert!(a.views[&pd].wave_open, "FSK dem reopens the WF");
    }

    #[test]
    fn tour_ofdm_finds_lu_80_lg_16() {
        let a = run_tour(TourId::Ofdm);
        let id = src(&a);
        let w = a.ofdms.iter().find(|w| w.doc == id).expect("OFDM window");
        let c = w.cand.unwrap();
        assert_eq!((c.lu, c.lg), (80, 16));
        let adp = w.adp.as_ref().unwrap();
        assert_eq!((adp.lu, adp.lg), (80, 16));
        assert!((adp.br - 6400.0 / 96.0).abs() < 0.01, "Br {}", adp.br);
        assert!(w.has_k_list() && w.has_channels());
    }

    /// The callout's buttons: Back / Skip move, Exit ends, Esc ends; the shortcuts do not fire
    /// while the pointer is over the callout.
    #[test]
    fn callout_navigation_and_keyboard() {
        let mut a = app();
        a.start_tour(TourId::FirstSteps);
        let t0 = Instant::now();
        while a.tour.as_ref().unwrap().preparing() {
            frame(&mut a, Vec::new());
            assert!(t0.elapsed() < Duration::from_secs(30));
        }
        frame(&mut a, Vec::new());
        let t = a.tour.as_ref().unwrap();
        assert!(t.callout.is_some(), "the callout is shown");
        assert!(!t.done, "the file is not open yet");
        // Skip, Skip, Back with the mouse.
        for (nav, want) in [("tour:Skip", 1), ("tour:Skip", 2), ("tour:Back", 1)] {
            click(&mut a, nav);
            assert_eq!(a.tour.as_ref().unwrap().step, want, "{nav}");
        }
        // Next: enabled on a Read step, disabled until a task is done.
        click(&mut a, "tour:Next");
        assert_eq!(a.tour.as_ref().unwrap().step, 2, "Read step: Next enabled");
        click(&mut a, "tour:Next");
        assert_eq!(
            a.tour.as_ref().unwrap().step,
            2,
            "no V markers yet: Next disabled"
        );
        // Pointer over the callout: ⌘O does not open the explorer.
        let c = a.tour.as_ref().unwrap().callout.unwrap();
        frame(&mut a, vec![egui::Event::PointerMoved(c.center())]);
        key(
            &mut a,
            egui::Key::O,
            egui::Modifiers::COMMAND,
            Some(c.center()),
        );
        assert!(!a.explorer.open, "shortcut blocked over the callout");
        // Elsewhere it works.
        let away = egui::pos2(5.0, 880.0);
        frame(&mut a, vec![egui::Event::PointerMoved(away)]);
        key(&mut a, egui::Key::O, egui::Modifiers::COMMAND, Some(away));
        assert!(a.explorer.open);
        a.explorer.open = false;
        frame(&mut a, Vec::new());
        // Esc ends the tour.
        key(&mut a, egui::Key::Escape, egui::Modifiers::NONE, None);
        assert!(a.tour.is_none());
    }

    /// Esc that cancels a field edit, closes a popup or the explorer does not end the tour;
    /// then Esc does.
    #[test]
    fn esc_of_fields_popups_and_the_explorer_keeps_the_tour() {
        let mut a = app();
        a.start_tour(TourId::FirstSteps);
        let t0 = Instant::now();
        while a.tour.as_ref().unwrap().loading {
            frame(&mut a, Vec::new());
            assert!(t0.elapsed() < Duration::from_secs(30));
        }
        let esc = |a: &mut SaApp| key(a, egui::Key::Escape, egui::Modifiers::NONE, None);
        // A text field being edited (the User Guide's search).
        a.help.open_at("aof");
        frame(&mut a, Vec::new());
        a.ctx
            .memory_mut(|m| m.request_focus(crate::help::search_id()));
        frame(&mut a, Vec::new());
        frame(&mut a, Vec::new());
        assert!(a.ctx.text_edit_focused());
        esc(&mut a);
        assert!(a.tour.is_some(), "Esc in a text field");
        a.help.open = false;
        frame(&mut a, Vec::new());
        // An open popup (the File menu).
        a.startup_menu = Some(crate::commands::Menu::File);
        frame(&mut a, Vec::new());
        frame(&mut a, Vec::new());
        assert!(egui::Popup::is_any_open(&a.ctx));
        a.startup_menu = None;
        esc(&mut a);
        assert!(a.tour.is_some(), "Esc in a popup");
        frame(&mut a, Vec::new());
        // The explorer: Esc closes it, the tour goes on.
        a.explorer.show();
        frame(&mut a, Vec::new());
        esc(&mut a);
        assert!(!a.explorer.open, "Esc closes the explorer");
        assert!(a.tour.is_some(), "and not the tour");
        frame(&mut a, Vec::new());
        esc(&mut a);
        assert!(a.tour.is_none(), "now Esc ends the tour");
    }

    /// "Do it for me" whose result never completes the step frees the button again once the
    /// app is idle; a new error message does it at once.
    #[test]
    fn do_it_is_free_again_after_a_failure() {
        let mut a = app();
        a.start_tour(TourId::FirstSteps);
        let t0 = Instant::now();
        while a.tour.as_ref().unwrap().loading {
            frame(&mut a, Vec::new());
            assert!(t0.elapsed() < Duration::from_secs(30));
        }
        // Waiting for a file that never opens (nothing was asked to open it).
        a.tour.as_mut().unwrap().doing = true;
        for _ in 0..(IDLE_FRAMES + 5) {
            frame(&mut a, Vec::new());
        }
        let t = a.tour.as_ref().unwrap();
        assert!(!t.doing && t.error.is_some(), "{t:?}");
        // A failed job: its message frees the button and shows in the callout.
        let t = a.tour.as_mut().unwrap();
        t.doing = true;
        t.error = None;
        t.errors_at = a.errors.len();
        a.errors.push("Open: no such file".into());
        frame(&mut a, Vec::new());
        let t = a.tour.as_ref().unwrap();
        assert!(!t.doing);
        assert_eq!(t.error.as_deref(), Some("Open: no such file"));
    }

    /// F1 opens the guide at the section of the topmost window, for every window kind; the
    /// title-bar item "Help on this window" goes the same way.
    #[test]
    fn f1_maps_every_window_kind_to_its_section() {
        let mut a = app();
        // A generated QPSK document with V × H markers.
        let spec = sa_gen::GenSpec::parse_args(&[
            "qpsk", "--freq", "1800", "--baud", "1200", "--dur", "3", "--snr", "30",
        ])
        .unwrap();
        a.start_generate(spec, crate::loader::GenTarget::Open);
        let t0 = Instant::now();
        while a.graph.is_empty() || !a.jobs.is_empty() {
            frame(&mut a, Vec::new());
            assert!(t0.elapsed() < Duration::from_secs(30));
        }
        let id = *a.graph.ids().last().unwrap();
        a.graph.get_mut(id).unwrap().selection = Selection::default()
            .with_time(1000, 20000)
            .with_freq(1200.0, 2400.0);
        let doc_slug = Topic::Sonogram.slug();
        let check = |a: &mut SaApp, win: Id, want: Topic| {
            assert_eq!(a.help_topic_of(win), Some(want), "{want:?}");
            a.help.open = false;
            a.raise.push(win);
            frame(a, Vec::new());
            frame(a, Vec::new());
            let f1 = egui::Event::Key {
                key: egui::Key::F1,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            };
            frame(a, vec![f1]);
            assert!(a.help.open, "{want:?}");
            assert_eq!(a.help.current_slug(), want.slug(), "F1 on {want:?}");
            let up = egui::Event::Key {
                key: egui::Key::F1,
                physical_key: None,
                pressed: false,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            };
            frame(a, vec![up]);
        };
        frame(&mut a, Vec::new());
        check(&mut a, doc_window_id(id), Topic::Sonogram);
        assert_eq!(doc_slug, "the-sonogram-window");
        a.handle_action(id, ViewAction::OpenWave);
        frame(&mut a, Vec::new());
        check(&mut a, wave_window_id(id), Topic::WaveForm);
        for (action, kind, topic) in [
            (ViewAction::PhasePlane, "phaseplane", Topic::PhasePlane),
            (ViewAction::Harmonics, "harmonics", Topic::Harmonics),
            (ViewAction::Aof, "aof", Topic::Aof),
            (
                ViewAction::FskDemod {
                    levels: 2,
                    markers: None,
                },
                "fsk",
                Topic::Fsk,
            ),
            (ViewAction::Ofdm, "ofdm", Topic::Ofdm),
            (ViewAction::Multitone, "multitone", Topic::Multitone),
            (ViewAction::Spectrum, "spectrum", Topic::Spectrum),
        ] {
            a.handle_action(id, action);
            let w = a.next_win;
            frame(&mut a, Vec::new());
            check(&mut a, Id::unique((kind, w)), topic);
        }
        // The bit viewer and a result window (Measurement of Freq).
        let w = a.win_id();
        a.bitwins.push(crate::bits_view::BitWin::new(
            w,
            "bits",
            vec![0, 1, 1, 0, 1, 0, 0, 1],
        ));
        frame(&mut a, Vec::new());
        check(&mut a, Id::unique(("bits", w)), Topic::BitViewer);
        a.handle_action(id, ViewAction::MeasureFreq);
        let t0 = Instant::now();
        while a.results.is_empty() {
            frame(&mut a, Vec::new());
            assert!(t0.elapsed() < Duration::from_secs(30), "{:?}", a.errors);
        }
        frame(&mut a, Vec::new());
        let r = a.results[0].id;
        check(&mut a, Id::unique(("result", r)), Topic::Measurement);
        // The Markers and mouse / About modals take F1 themselves.
        for (open, topic) in [
            (Command::MarkersHelp, Topic::Markers),
            (Command::About, Topic::About),
        ] {
            a.help.open = false;
            let ctx = a.ctx.clone();
            a.run_command(&ctx, open);
            frame(&mut a, Vec::new());
            key(&mut a, egui::Key::F1, egui::Modifiers::NONE, None);
            assert!(a.help.open, "{topic:?}");
            assert_eq!(a.help.current_slug(), topic.slug());
            assert!(!a.show_mouse_help && !a.show_about, "the modal closed");
        }
        // The explorer and the generator (egui title bars).
        a.explorer.show();
        frame(&mut a, Vec::new());
        check(&mut a, crate::explorer::window_id(), Topic::OpenFile);
        a.explorer.open = false;
        a.generator.open = true;
        frame(&mut a, Vec::new());
        check(&mut a, crate::gen_dialog::window_id(), Topic::Generator);
        a.generator.open = false;
        // "Help on this window" of an MDI title bar.
        a.mdi.request_help(doc_window_id(id));
        a.help.open = false;
        frame(&mut a, Vec::new());
        assert_eq!(a.help.current_slug(), Topic::Sonogram.slug());
    }
}
