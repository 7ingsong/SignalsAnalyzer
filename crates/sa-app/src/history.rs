//! Undo / Redo and the operation history (X-3). Pure state, no UI.
//!
//! SA itself has no undo; here it follows SA's model "each operation creates a new window":
//!
//! * **Created** (an operation, Open file, Generate, Demo, History ▸ Reopen made documents):
//!   Undo closes the new windows; Redo brings them back under the same ids — from a kept copy
//!   of the samples when that is still in memory, else by replaying the operation from the
//!   parent (or source).
//! * **Closed** (the user closed one window, or a branch): Undo reopens, Redo closes again.
//! * **Edit** of a window by the user: V/H markers (also the H markers of a phase-detector
//!   WF window, U-25, and the VMW raster's row markers, V-12) and the sonogram toolbar settings
//!   (SizeFFT, Shear, WinF, Image…). A change is committed when no mouse button is down, so a
//!   marker drag is one step; further changes of the same kind on the same window within
//!   [`COALESCE_SECS`] merge into that step (typing, scrolling a combo) — never across an Undo
//!   or Redo. The document's parameters (Br, carrier, n-Ary…) are not edits: they are
//!   measurement results written by the program (and shared with the session's Br / Sc), so
//!   Undo never rewinds them — except when the user writes several of them at once:
//! * **Params**: Classify's "Apply to document" (K-5) wrote Br / carrier / n-Ary / shift; Undo
//!   puts back only the fields it changed, Redo writes them again ([`ParamsChange`]). A field
//!   another tool wrote since (ADP's "Set as Br", Find CT…) is left as it is, with a note in
//!   the status bar. The session's Br / Sc stay: they are the last measurement.
//!
//! Reopening is a background job: the step waits in [`History::pending`] and moves to the
//! other stack only when the documents are back ([`History::finish`]); if none came back it
//! returns to where it was. Undo / Redo are refused while a step is pending.
//!
//! Closed documents stay in the history (the History panel shows them; "Reopen" replays
//! them). Memory is bounded: at most [`MAX_ENTRIES`] undo steps, and kept copies of closed
//! documents' samples up to a byte budget (oldest dropped first; those are replayed instead).

use std::collections::{BTreeMap, HashMap, VecDeque};

use sa_core::{DocId, Param, Selection, Signal, SignalParams};
use sa_session::{NodeRecord, Recipe, SourceRecord, WindowRecord};

use crate::sonogram_view::SonoSettings;

/// Most undo steps kept.
pub const MAX_ENTRIES: usize = 200;
/// Edits of the same kind on the same window this close in time are one step (s).
pub const COALESCE_SECS: f64 = 1.0;
/// Largest single document kept in memory for Undo / Reopen (bytes); bigger ones are replayed.
pub const KEEP_MAX_BYTES: u64 = 256 << 20;

/// What Undo tracks of a document window.
#[derive(Debug, Clone, PartialEq)]
pub struct DocState {
    /// V/H markers.
    pub selection: Selection,
    /// The WF window's own H markers (Sum / phase-detector output, U-25); `[None, None]`
    /// without a WF window.
    pub wave_h: [Option<f64>; 2],
    /// Value of the WF window's fixed (red) H marker (D-20, U-25). Fixing / freeing a marker
    /// is not an Undo step of its own; a step that changes the markers keeps it.
    pub wave_h_fixed: Option<f64>,
    /// Sonogram toolbar settings (`None` for a window without a sonogram).
    pub sono: Option<SonoSettings>,
    /// The VMW raster's row markers (V-12), absolute times (s); `None` without them.
    pub vmw_rows: Option<(f64, f64)>,
    /// Sub-sample refinements of the WF window's V markers `(sample, offset)` (U-23 Peak,
    /// V-15 VMW edge snap): carried with the markers so that Undo / Redo of a snap give the
    /// exact dT back, with the key of the correlation curve they were measured on (a step
    /// restored after the curve changed drops them). Not an edit of its own (like the fixed
    /// H marker).
    pub wave_refined: (Option<usize>, Vec<(usize, f64)>),
}

/// Kind of an edit (coalescing groups only edits of one kind).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditKind {
    Markers,
    Settings,
    Several,
}

impl EditKind {
    fn of(a: &DocState, b: &DocState) -> Option<EditKind> {
        let k = [
            (
                a.selection != b.selection || a.wave_h != b.wave_h || a.vmw_rows != b.vmw_rows,
                EditKind::Markers,
            ),
            (a.sono != b.sono, EditKind::Settings),
        ];
        let mut changed = k.iter().filter(|(c, _)| *c).map(|(_, k)| *k);
        let first = changed.next()?;
        Some(if changed.next().is_some() {
            EditKind::Several
        } else {
            first
        })
    }

    fn label(self) -> &'static str {
        match self {
            EditKind::Markers => "markers",
            EditKind::Settings => "sonogram settings",
            EditKind::Several => "window state",
        }
    }
}

/// One undo step.
#[derive(Debug, Clone, PartialEq)]
pub enum UndoEntry {
    /// Documents were created (or reopened from the history).
    Created { docs: Vec<DocId>, label: String },
    /// Documents were closed (one window, or a branch).
    Closed { docs: Vec<DocId>, label: String },
    /// An edit of a document window.
    Edit {
        doc: DocId,
        kind: EditKind,
        before: Box<DocState>,
        after: Box<DocState>,
        label: String,
        /// Time of the last change merged into this step (s).
        at: f64,
    },
    /// The document's parameters were written at the user's request (K-5): only the fields
    /// that changed, each with its value before and after.
    Params {
        doc: DocId,
        change: Box<ParamsChange>,
        label: String,
    },
}

/// The fields of [`SignalParams`] one "Apply to document" (K-5) changed: `(before, after)`
/// per field, `None` for a field it left alone.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ParamsChange {
    pub baud_rate: Option<(Option<Param>, Option<Param>)>,
    pub carrier: Option<(Option<Param>, Option<Param>)>,
    pub n_ary: Option<(Option<u32>, Option<u32>)>,
    pub shift: Option<(Option<Param>, Option<Param>)>,
}

impl ParamsChange {
    /// The fields Apply writes that differ between `before` and `after`.
    pub fn between(before: &SignalParams, after: &SignalParams) -> Self {
        fn d<T: PartialEq + Copy>(b: T, a: T) -> Option<(T, T)> {
            (b != a).then_some((b, a))
        }
        Self {
            baud_rate: d(before.baud_rate, after.baud_rate),
            carrier: d(before.carrier, after.carrier),
            n_ary: d(before.n_ary, after.n_ary),
            shift: d(before.shift, after.shift),
        }
    }

    /// Undo (`undo`) or redo the change on `p`. A field moves only if it still holds the value
    /// this step left there (undo: `after`, redo: `before`); the names of the fields left
    /// alone (written since by another tool) are returned.
    pub fn restore(&self, p: &mut SignalParams, undo: bool) -> Vec<&'static str> {
        fn step<T: PartialEq + Copy>(
            field: &mut T,
            change: Option<(T, T)>,
            undo: bool,
            name: &'static str,
            kept: &mut Vec<&'static str>,
        ) {
            if let Some((before, after)) = change {
                let (from, to) = if undo {
                    (after, before)
                } else {
                    (before, after)
                };
                if *field == from {
                    *field = to;
                } else {
                    kept.push(name);
                }
            }
        }
        let mut kept = Vec::new();
        step(&mut p.baud_rate, self.baud_rate, undo, "Br", &mut kept);
        step(&mut p.carrier, self.carrier, undo, "carrier", &mut kept);
        step(&mut p.n_ary, self.n_ary, undo, "n-Ary", &mut kept);
        step(&mut p.shift, self.shift, undo, "shift", &mut kept);
        kept
    }
}

/// What a pending step does once its documents are back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepDir {
    /// Undo of a `Closed`: goes to Redo.
    Undo,
    /// Redo of a `Created`: goes back to Undo.
    Redo,
    /// A new `Created` (History ▸ Reopen): pushed as a new step.
    New,
}

/// A step waiting for its documents to be recomputed.
#[derive(Debug, Clone)]
pub struct PendingStep {
    pub token: u64,
    /// [`History`]'s step generation when the step was parked.
    pub generation: u64,
    pub entry: UndoEntry,
    pub dir: StepDir,
}

impl UndoEntry {
    /// The documents the step opens or closes (none for an edit).
    pub fn docs(&self) -> &[DocId] {
        match self {
            UndoEntry::Created { docs, .. } | UndoEntry::Closed { docs, .. } => docs,
            UndoEntry::Edit { .. } | UndoEntry::Params { .. } => &[],
        }
    }

    fn with_docs(&self, keep: &[DocId]) -> UndoEntry {
        let mut e = self.clone();
        if let UndoEntry::Created { docs, .. } | UndoEntry::Closed { docs, .. } = &mut e {
            docs.retain(|d| keep.contains(d));
        }
        e
    }

    /// Menu text, e.g. `"Undo close a.wav"`.
    pub fn label(&self) -> &str {
        match self {
            UndoEntry::Created { label, .. }
            | UndoEntry::Closed { label, .. }
            | UndoEntry::Edit { label, .. }
            | UndoEntry::Params { label, .. } => label,
        }
    }
}

/// A closed document kept in the history.
#[derive(Debug, Clone)]
pub struct ClosedDoc {
    /// Its record (title, op, recipe, params, markers, window view state).
    pub record: NodeRecord,
    /// Module windows that were open on it.
    pub windows: Vec<WindowRecord>,
    /// Info lines of its window.
    pub details: Vec<(String, String)>,
    /// Kept copy of its samples (shared, not copied), if cheap enough.
    pub kept: Option<Signal>,
    /// Close order (the oldest kept copies are dropped first).
    pub seq: u64,
}

/// Bytes of a signal's samples.
pub fn signal_bytes(s: &Signal) -> u64 {
    let per = match s.samples {
        sa_core::Samples::Real(_) => 4,
        sa_core::Samples::Complex(_) => 8,
    };
    s.samples.len() as u64 * per
}

/// Undo / Redo stacks, closed documents and the recipes of every document.
#[derive(Debug)]
pub struct History {
    undo: VecDeque<UndoEntry>,
    redo: Vec<UndoEntry>,
    /// Closed documents (history nodes that can be reopened).
    pub closed: BTreeMap<DocId, ClosedDoc>,
    /// How to recompute each document (live and closed).
    pub recipes: HashMap<DocId, Recipe>,
    /// Source files referenced by `Recipe::Open`.
    pub sources: Vec<SourceRecord>,
    /// Sources skipped when the session was opened (not read again).
    pub skipped: std::collections::HashSet<usize>,
    /// Last committed state of every live document window.
    committed: HashMap<DocId, DocState>,
    /// Bound of the undo stack.
    pub max_entries: usize,
    /// Byte budget of the kept copies.
    pub keep_budget: u64,
    seq: u64,
    /// Steps waiting for a reopen job.
    pub pending: Vec<PendingStep>,
    next_token: u64,
    /// Incremented by every new step ([`History::push`]).
    generation: u64,
    /// The last undo step must not absorb further edits (an Undo / Redo happened since).
    sealed: bool,
}

impl Default for History {
    fn default() -> Self {
        History {
            undo: VecDeque::new(),
            redo: Vec::new(),
            closed: BTreeMap::new(),
            recipes: HashMap::new(),
            sources: Vec::new(),
            skipped: Default::default(),
            committed: HashMap::new(),
            max_entries: MAX_ENTRIES,
            keep_budget: (sa_analysis::ops::memory_budget() / 8).min(1 << 30),
            seq: 0,
            pending: Vec::new(),
            next_token: 0,
            generation: 0,
            sealed: false,
        }
    }
}

impl History {
    /// Index of a source (added if new).
    pub fn source_index(
        &mut self,
        path: &std::path::Path,
        open: &sa_session::OpenSpec,
        segment: Option<sa_io::Segment>,
    ) -> usize {
        if let Some(i) = self.sources.iter().position(|s| s.is(path, open, segment)) {
            return i;
        }
        self.sources.push(SourceRecord {
            path: path.to_path_buf(),
            open: open.clone(),
            fingerprint: None,
            segment,
        });
        self.sources.len() - 1
    }

    /// Record a new step: clears Redo, merges an edit into the previous one of the same kind
    /// on the same window within [`COALESCE_SECS`], keeps at most `max_entries` steps.
    pub fn push(&mut self, e: UndoEntry) {
        self.redo.clear();
        self.generation += 1;
        if let UndoEntry::Edit {
            doc,
            kind,
            after,
            at,
            ..
        } = &e
            && let Some(UndoEntry::Edit {
                doc: d0,
                kind: k0,
                before: b0,
                after: a0,
                at: t0,
                ..
            }) = self.undo.back_mut()
            && !self.sealed
            && d0 == doc
            && k0 == kind
            && at - *t0 <= COALESCE_SECS
        {
            *a0 = after.clone();
            *t0 = *at;
            // The fixed H marker and the markers' refinements alone are not edits (no step of
            // their own): left out of the comparison.
            let same = a0.selection == b0.selection
                && a0.wave_h == b0.wave_h
                && a0.vmw_rows == b0.vmw_rows
                && a0.sono == b0.sono;
            if same {
                // Back where it started: nothing to undo.
                self.undo.pop_back();
            }
            return;
        }
        self.undo.push_back(e);
        self.sealed = false;
        while self.undo.len() > self.max_entries {
            self.undo.pop_front();
        }
    }

    /// Compare the current state of a live window with the committed one; a difference is a
    /// new (or merged) Edit step. The first state seen of a window is only committed.
    /// Returns `true` if a step was recorded.
    pub fn track(&mut self, doc: DocId, now_state: DocState, title: &str, now: f64) -> bool {
        let Some(old) = self.committed.get(&doc) else {
            self.committed.insert(doc, now_state);
            return false;
        };
        let Some(kind) = EditKind::of(old, &now_state) else {
            // Only the fixed H marker changed: no step, but the next step's `before` has it,
            // and so does the `after` of the step that led here (its Redo brings it back).
            // The same for the markers' refinements (V-15).
            if old.wave_h_fixed != now_state.wave_h_fixed
                || old.wave_refined != now_state.wave_refined
            {
                if let Some(UndoEntry::Edit { doc: d, after, .. }) = self.undo.back_mut()
                    && *d == doc
                    && **after == *old
                {
                    after.wave_h_fixed = now_state.wave_h_fixed;
                    after.wave_refined = now_state.wave_refined.clone();
                }
                self.committed.insert(doc, now_state);
            }
            return false;
        };
        let before = old.clone();
        self.committed.insert(doc, now_state.clone());
        self.push(UndoEntry::Edit {
            doc,
            kind,
            before: Box::new(before),
            after: Box::new(now_state),
            label: format!("{} of {title}", kind.label()),
            at: now,
        });
        true
    }

    /// Set the committed state (after Undo / Redo / restore wrote it: not an edit).
    pub fn set_committed(&mut self, doc: DocId, s: DocState) {
        self.committed.insert(doc, s);
    }

    /// The markers of `doc` moved from `before` to `after` because a window panned (U-13,
    /// Markers stay on screen when scrolling): view navigation, not an edit. When the
    /// committed state had `before`, it takes `after`, so no Undo step comes of it; else an
    /// edit is in progress and its step includes the move.
    pub fn follow_view(&mut self, doc: DocId, before: Selection, after: Selection) {
        if let Some(c) = self.committed.get_mut(&doc)
            && c.selection == before
        {
            c.selection = after;
        }
    }

    /// Forget the committed state of a closed window.
    pub fn forget_committed(&mut self, doc: DocId) {
        self.committed.remove(&doc);
    }

    /// Take the step to undo.
    pub fn pop_undo(&mut self) -> Option<UndoEntry> {
        self.sealed = true;
        self.undo.pop_back()
    }

    /// Take the step to redo.
    pub fn pop_redo(&mut self) -> Option<UndoEntry> {
        self.sealed = true;
        self.redo.pop()
    }

    /// `true` while a step waits for a reopen job (Undo / Redo are refused).
    pub fn busy(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Park a step until its documents are recomputed; returns the token of the job.
    pub fn begin(&mut self, entry: UndoEntry, dir: StepDir) -> u64 {
        self.next_token += 1;
        self.pending.push(PendingStep {
            token: self.next_token,
            generation: self.generation,
            entry,
            dir,
        });
        self.next_token
    }

    /// The reopen job `token` ended with `reopened` documents back: the step moves on with
    /// those (Undo → Redo stack, Redo → Undo stack, New → a new step); if none came back it
    /// returns to the stack it was taken from (a new step is dropped).
    pub fn finish(&mut self, token: u64, reopened: &[DocId]) {
        let Some(i) = self.pending.iter().position(|p| p.token == token) else {
            return;
        };
        let p = self.pending.remove(i);
        self.sealed = true;
        // A new step was recorded while the job ran: an undone / redone step can no longer go
        // back in order (Redo was cleared by it, and Undo has newer steps on top): dropped. A
        // History ▸ Reopen is itself a new step and is recorded when it completes.
        if p.dir != StepDir::New && p.generation != self.generation {
            return;
        }
        let none_back = !p.entry.docs().iter().any(|d| reopened.contains(d));
        let back = p.entry.with_docs(reopened);
        match (p.dir, none_back) {
            (StepDir::Undo, false) => self.push_redo(back),
            (StepDir::Undo, true) => self.push_undone(p.entry),
            (StepDir::Redo, false) => self.push_undone(back),
            (StepDir::Redo, true) => self.push_redo(p.entry),
            (StepDir::New, false) => self.push(back),
            (StepDir::New, true) => {}
        }
    }

    /// Roll back every pending step (its job ended without a result).
    pub fn abort_pending(&mut self) {
        for t in self.pending.iter().map(|p| p.token).collect::<Vec<_>>() {
            self.finish(t, &[]);
        }
    }

    /// An undone step becomes redoable.
    pub fn push_redo(&mut self, e: UndoEntry) {
        self.redo.push(e);
    }

    /// A redone step goes back on the undo stack (Redo is not cleared).
    pub fn push_undone(&mut self, e: UndoEntry) {
        self.undo.push_back(e);
        while self.undo.len() > self.max_entries {
            self.undo.pop_front();
        }
    }

    /// Text of the step Undo would undo.
    pub fn undo_label(&self) -> Option<&str> {
        self.undo.back().map(|e| e.label())
    }

    /// Text of the step Redo would redo.
    pub fn redo_label(&self) -> Option<&str> {
        self.redo.last().map(|e| e.label())
    }

    /// Number of undo / redo steps.
    #[cfg(test)]
    pub fn depth(&self) -> (usize, usize) {
        (self.undo.len(), self.redo.len())
    }

    /// Keep a closed document; its samples are kept if small enough, and the oldest kept
    /// copies are dropped while over the budget.
    pub fn add_closed(&mut self, id: DocId, mut c: ClosedDoc) {
        self.seq += 1;
        c.seq = self.seq;
        if c.kept
            .as_ref()
            .is_some_and(|s| signal_bytes(s) > KEEP_MAX_BYTES)
        {
            c.kept = None;
        }
        self.closed.insert(id, c);
        self.trim_kept();
    }

    /// Bytes of all kept copies.
    pub fn kept_bytes(&self) -> u64 {
        self.closed
            .values()
            .filter_map(|c| c.kept.as_ref())
            .map(signal_bytes)
            .sum()
    }

    fn trim_kept(&mut self) {
        while self.kept_bytes() > self.keep_budget {
            // Oldest first; a document that cannot be replayed goes last.
            let victim = self
                .closed
                .iter()
                .filter(|(_, c)| c.kept.is_some())
                .min_by_key(|(id, c)| {
                    let replayable = !matches!(
                        self.recipes.get(id),
                        None | Some(Recipe::Unavailable { .. })
                    );
                    (replayable as u8 ^ 1, c.seq)
                })
                .map(|(id, _)| *id);
            match victim {
                Some(id) => {
                    if let Some(c) = self.closed.get_mut(&id) {
                        c.kept = None;
                    }
                }
                None => break,
            }
        }
    }

    /// Forget everything (CloseAllWindows, a new session).
    pub fn clear(&mut self) {
        let (max, budget) = (self.max_entries, self.keep_budget);
        *self = History::default();
        self.max_entries = max;
        self.keep_budget = budget;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn st(t: usize) -> DocState {
        DocState {
            selection: Selection::default().with_time(0, t),
            wave_h: [None, None],
            wave_h_fixed: None,
            sono: None,
            vmw_rows: None,
            wave_refined: (None, Vec::new()),
        }
    }

    /// HRes is part of the sonogram settings: Undo / Redo and the session file keep it, and
    /// sessions saved before it existed load with HRes off.
    #[test]
    fn hres_round_trips_and_defaults_off() {
        let mut on = settings(1024);
        on.hres = true;
        let j = serde_json::to_value(on).unwrap();
        assert_eq!(
            serde_json::from_value::<SonoSettings>(j.clone()).unwrap(),
            on
        );
        let mut old = j;
        old.as_object_mut().unwrap().remove("hres");
        let back: SonoSettings = serde_json::from_value(old).unwrap();
        assert!(!back.hres);
        assert_ne!(
            settings(1024),
            on,
            "an HRes toggle is a settings change (Undo)"
        );
    }

    fn settings(fft: usize) -> SonoSettings {
        SonoSettings {
            fft_size: fft,
            hop: fft,
            hop_ratio: Some(1),
            window: sa_dsp::WindowKind::Hann,
            beta: 8.0,
            map: sa_render::LevelMap::default(),
            palette: sa_render::Palette::default(),
            auto_level: true,
            edge_hz: None,
            hres: false,
            level_scale: crate::sonogram_view::LEVEL_SCALE_SA,
            range_auto: true,
            interp: true,
            avg: 1,
        }
    }

    fn closed(n: usize) -> ClosedDoc {
        ClosedDoc {
            record: NodeRecord {
                id: 0,
                parent: None,
                title: "x".into(),
                op: sa_core::OpRecord::new("x", json!({})),
                recipe: Recipe::Demo { name: "d".into() },
                params: sa_core::SignalParams::default(),
                selection: Selection::default(),
                open: false,
                view: serde_json::Value::Null,
            },
            windows: Vec::new(),
            details: Vec::new(),
            kept: Some(Signal::new(vec![0.0f32; n].into(), 8000.0, "x")),
            seq: 0,
        }
    }

    /// A drag is committed once (the app only tracks with no button down); later changes of
    /// the same kind within 1 s merge; another kind, another window or a pause start a new
    /// step; returning to the start removes the step.
    #[test]
    fn coalescing() {
        let mut h = History::default();
        let d = DocId(1);
        assert!(
            !h.track(d, st(10), "a", 0.0),
            "first state is only committed"
        );
        assert!(h.track(d, st(20), "a", 1.0));
        assert!(h.track(d, st(30), "a", 1.5));
        assert_eq!(h.depth(), (1, 0));
        match h.undo.back().unwrap() {
            UndoEntry::Edit { before, after, .. } => {
                assert_eq!((&**before, &**after), (&st(10), &st(30)));
            }
            e => panic!("{e:?}"),
        }
        // Pause → new step.
        h.track(d, st(40), "a", 3.0);
        assert_eq!(h.depth(), (2, 0));
        // Other kind (sonogram settings) → new step even within 1 s.
        let mut p = st(40);
        p.sono = Some(settings(2048));
        h.track(d, p.clone(), "a", 3.2);
        assert_eq!(h.depth(), (3, 0));
        assert!(
            h.undo_label()
                .unwrap()
                .starts_with("sonogram settings of a")
        );
        // Other window → new step.
        h.track(DocId(2), st(1), "b", 3.3);
        h.track(DocId(2), st(2), "b", 3.4);
        assert_eq!(h.depth(), (4, 0));
        // Back to the start within the window: the step disappears.
        h.track(DocId(2), st(1), "b", 3.5);
        assert_eq!(h.depth(), (3, 0));
        // No change → nothing.
        assert!(!h.track(d, p, "a", 9.0));
    }

    /// A coalesced marker step whose V markers come back to the start but whose VMW row
    /// markers changed is kept (V-12); one whose only other change is the refinements is
    /// dropped (not an edit of its own, V-15).
    #[test]
    fn coalescing_back_to_start_keeps_row_marker_changes() {
        let mut h = History::default();
        let d = DocId(1);
        h.track(d, st(10), "a", 0.0);
        let mut moved = st(20);
        moved.vmw_rows = Some((1.0, 2.0));
        assert!(h.track(d, moved, "a", 1.0));
        let mut back = st(10);
        back.vmw_rows = Some((1.0, 2.0));
        h.track(d, back, "a", 1.2);
        assert_eq!(h.depth(), (1, 0), "row markers changed: the step stays");
        // Refinements only: back to the start drops the step.
        let mut h = History::default();
        h.track(d, st(10), "a", 0.0);
        assert!(h.track(d, st(20), "a", 1.0));
        let mut back = st(10);
        back.wave_refined = (Some(0), vec![(10, 0.25)]);
        h.track(d, back, "a", 1.2);
        assert_eq!(h.depth(), (0, 0), "refinements are no edit of their own");
    }

    #[test]
    fn new_step_clears_redo_and_stack_is_bounded() {
        let mut h = History {
            max_entries: 5,
            ..History::default()
        };
        for i in 0..8 {
            h.push(UndoEntry::Created {
                docs: vec![DocId(i)],
                label: format!("c{i}"),
            });
        }
        assert_eq!(h.depth(), (5, 0));
        let e = h.pop_undo().unwrap();
        assert_eq!(e.label(), "c7");
        h.push_redo(e);
        assert_eq!(h.redo_label(), Some("c7"));
        let r = h.pop_redo().unwrap();
        h.push_undone(r);
        assert_eq!(h.depth(), (5, 0));
        h.push_redo(h.undo.back().unwrap().clone());
        h.push(UndoEntry::Closed {
            docs: vec![DocId(3)],
            label: "x".into(),
        });
        assert_eq!(h.depth().1, 0, "a new step clears Redo");
    }

    /// Review 1: an edit after an Undo never merges into the step below it.
    #[test]
    fn no_coalescing_across_undo() {
        let mut h = History::default();
        let d = DocId(1);
        h.track(d, st(10), "a", 0.0);
        h.track(d, st(20), "a", 5.0); // step A: 10 → 20
        h.track(d, st(30), "a", 7.0); // step B: 20 → 30
        let b = h.pop_undo().unwrap();
        h.push_redo(b);
        h.set_committed(d, st(20));
        // Within 1 s of step A's time stamp, same kind: still a new step.
        h.track(d, st(25), "a", 7.2);
        assert_eq!(h.depth(), (2, 0));
        match h.pop_undo().unwrap() {
            UndoEntry::Edit { before, after, .. } => {
                assert_eq!((&*before, &*after), (&st(20), &st(25)));
            }
            e => panic!("{e:?}"),
        }
    }

    /// Review 1: a step waiting for a reopen moves only when the job reports; with nothing
    /// back it returns to its stack; partial results keep only the documents that came back.
    #[test]
    fn pending_steps_move_on_finish_only() {
        let mut h = History::default();
        let closed = UndoEntry::Closed {
            docs: vec![DocId(1), DocId(2)],
            label: "close".into(),
        };
        h.push(closed.clone());
        let e = h.pop_undo().unwrap();
        let t = h.begin(e, StepDir::Undo);
        assert!(h.busy());
        assert_eq!(h.depth(), (0, 0), "on no stack while the job runs");
        h.finish(t, &[]);
        assert!(!h.busy());
        assert_eq!(h.depth(), (1, 0), "failed: back on Undo");
        let e = h.pop_undo().unwrap();
        let t = h.begin(e, StepDir::Undo);
        h.finish(t, &[DocId(2)]);
        assert_eq!(h.depth(), (0, 1));
        assert_eq!(h.redo.last().unwrap().docs(), &[DocId(2)]);
        // Redo of a Created that fails goes back to Redo; New that fails is dropped.
        let e = UndoEntry::Created {
            docs: vec![DocId(3)],
            label: "c".into(),
        };
        let t = h.begin(e.clone(), StepDir::Redo);
        h.finish(t, &[]);
        assert_eq!(h.depth(), (0, 2));
        let t = h.begin(e.clone(), StepDir::New);
        let t2 = h.begin(e, StepDir::New);
        h.finish(t, &[DocId(3)]);
        assert_eq!(h.depth(), (1, 0), "a new step clears Redo");
        h.abort_pending();
        assert!(!h.busy());
        assert_eq!(h.depth(), (1, 0));
        h.finish(t2, &[DocId(3)]); // unknown token: ignored
        assert_eq!(h.depth(), (1, 0));
    }

    /// Follow-up 2: a step parked for a reopen is dropped (not put behind newer steps) when a
    /// new step was recorded meanwhile.
    #[test]
    fn pending_step_dropped_after_a_newer_step() {
        let mut h = History::default();
        h.push(UndoEntry::Closed {
            docs: vec![DocId(1)],
            label: "close".into(),
        });
        let e = h.pop_undo().unwrap();
        let t = h.begin(e.clone(), StepDir::Undo);
        h.push(UndoEntry::Created {
            docs: vec![DocId(5)],
            label: "op".into(),
        });
        h.finish(t, &[DocId(1)]);
        assert_eq!(h.depth(), (1, 0), "not on Redo after a new step");
        let t = h.begin(e, StepDir::Undo);
        h.push(UndoEntry::Created {
            docs: vec![DocId(6)],
            label: "op2".into(),
        });
        h.finish(t, &[]);
        assert_eq!(
            h.depth(),
            (2, 0),
            "a failed undo does not go back under the newer step"
        );
        assert_eq!(h.undo_label(), Some("op2"));
    }

    /// Kept copies stay within the budget, oldest dropped first; a document that cannot be
    /// replayed keeps its copy longest; too large ones are never kept.
    #[test]
    fn kept_copies_budget() {
        let mut h = History {
            keep_budget: 4 * 1000 * 2,
            ..History::default()
        };
        h.recipes.insert(
            DocId(1),
            Recipe::Unavailable {
                reason: "isd".into(),
            },
        );
        h.recipes
            .insert(DocId(2), Recipe::Demo { name: "d".into() });
        h.recipes
            .insert(DocId(3), Recipe::Demo { name: "d".into() });
        h.add_closed(DocId(1), closed(1000));
        h.add_closed(DocId(2), closed(1000));
        assert_eq!(h.kept_bytes(), 8000);
        h.add_closed(DocId(3), closed(1000));
        assert!(h.closed[&DocId(1)].kept.is_some(), "unreplayable kept");
        assert!(
            h.closed[&DocId(2)].kept.is_none(),
            "oldest replayable dropped"
        );
        assert!(h.closed[&DocId(3)].kept.is_some());
        assert!(h.kept_bytes() <= h.keep_budget);
        let mut h = History::default();
        let mut big = closed(1);
        big.kept = Some(Signal::new(
            vec![0.0f32; (KEEP_MAX_BYTES / 4 + 1) as usize].into(),
            8000.0,
            "big",
        ));
        h.add_closed(DocId(9), big);
        assert!(h.closed[&DocId(9)].kept.is_none());
    }

    #[test]
    fn sources_are_deduplicated() {
        let mut h = History::default();
        let w = sa_session::OpenSpec::wav(sa_io::ChannelSelection::LEFT);
        let iq = sa_session::OpenSpec::wav(sa_io::ChannelSelection::IQ);
        let a = h.source_index(std::path::Path::new("/a.wav"), &w, None);
        assert_eq!(h.source_index(std::path::Path::new("/a.wav"), &w, None), a);
        assert_ne!(h.source_index(std::path::Path::new("/a.wav"), &iq, None), a);
        // Another segment of the same file is another source (U-7).
        let seg = Some(sa_io::Segment::new(100, 50));
        let s = h.source_index(std::path::Path::new("/a.wav"), &w, seg);
        assert_ne!(s, a);
        assert_eq!(h.source_index(std::path::Path::new("/a.wav"), &w, seg), s);
        assert_eq!(h.sources[s].segment, seg);
        assert_eq!(h.sources.len(), 3);
        h.clear();
        assert!(h.sources.is_empty() && h.closed.is_empty());
    }
}

#[cfg(test)]
mod v15_tester_tests;
