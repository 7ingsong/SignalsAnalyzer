//! Undo / Redo and the operation history (X-3). Pure state, no UI.
//!
//! SA itself has no undo; here it follows SA's model "each operation creates a new window":
//!
//! * **Created** (an operation, Open file, Generate, Demo made a document): Undo closes the
//!   new window; Redo brings it back under the same id — from a kept copy of its samples when
//!   that is still in memory, else by replaying its operation from its parent (or source).
//! * **Closed** (the user closed one window, or a branch): Undo reopens, Redo closes again.
//! * **Edit** of the active window: V/H markers, the document's parameters (Br, carrier,
//!   n-Ary…) and the sonogram toolbar settings (SizeFFT, Shear, WinF, Image…). A change is
//!   committed when no mouse button is down, so a marker drag is one step; further changes of
//!   the same kind on the same window within [`COALESCE_SECS`] merge into that step (typing,
//!   scrolling a combo).
//!
//! Closed documents stay in the history (the History panel shows them; "Reopen" replays
//! them). Memory is bounded: at most [`MAX_ENTRIES`] undo steps, and kept copies of closed
//! documents' samples up to a byte budget (oldest dropped first; those are replayed instead).

use std::collections::{BTreeMap, HashMap, VecDeque};

use sa_core::{DocId, Selection, Signal, SignalParams};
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
    /// Br, carrier, n-Ary… (G-5).
    pub params: SignalParams,
    /// Sonogram toolbar settings (`None` for a window without a sonogram).
    pub sono: Option<SonoSettings>,
}

/// Kind of an edit (coalescing groups only edits of one kind).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditKind {
    Markers,
    Params,
    Settings,
    Several,
}

impl EditKind {
    fn of(a: &DocState, b: &DocState) -> Option<EditKind> {
        let k = [
            (a.selection != b.selection, EditKind::Markers),
            (a.params != b.params, EditKind::Params),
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
            EditKind::Params => "parameters",
            EditKind::Settings => "sonogram settings",
            EditKind::Several => "window state",
        }
    }
}

/// One undo step.
#[derive(Debug, Clone, PartialEq)]
pub enum UndoEntry {
    /// A document was created.
    Created { doc: DocId, label: String },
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
}

impl UndoEntry {
    /// Menu text, e.g. `"Undo close a.wav"`.
    pub fn label(&self) -> &str {
        match self {
            UndoEntry::Created { label, .. }
            | UndoEntry::Closed { label, .. }
            | UndoEntry::Edit { label, .. } => label,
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
        }
    }
}

impl History {
    /// Index of a source (added if new).
    pub fn source_index(&mut self, path: &std::path::Path, open: &sa_session::OpenSpec) -> usize {
        if let Some(i) = self
            .sources
            .iter()
            .position(|s| s.path == path && &s.open == open)
        {
            return i;
        }
        self.sources.push(SourceRecord {
            path: path.to_path_buf(),
            open: open.clone(),
            fingerprint: None,
        });
        self.sources.len() - 1
    }

    /// Record a new step: clears Redo, merges an edit into the previous one of the same kind
    /// on the same window within [`COALESCE_SECS`], keeps at most `max_entries` steps.
    pub fn push(&mut self, e: UndoEntry) {
        self.redo.clear();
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
            && d0 == doc
            && k0 == kind
            && at - *t0 <= COALESCE_SECS
        {
            *a0 = after.clone();
            *t0 = *at;
            if a0 == b0 {
                // Back where it started: nothing to undo.
                self.undo.pop_back();
            }
            return;
        }
        self.undo.push_back(e);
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

    /// Forget the committed state of a closed window.
    pub fn forget_committed(&mut self, doc: DocId) {
        self.committed.remove(&doc);
    }

    /// Take the step to undo.
    pub fn pop_undo(&mut self) -> Option<UndoEntry> {
        self.undo.pop_back()
    }

    /// Take the step to redo.
    pub fn pop_redo(&mut self) -> Option<UndoEntry> {
        self.redo.pop()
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
            params: SignalParams::default(),
            sono: None,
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
                params: SignalParams::default(),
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
        // Other kind (parameters) → new step even within 1 s.
        let mut p = st(40);
        p.params.n_ary = Some(4);
        h.track(d, p.clone(), "a", 3.2);
        assert_eq!(h.depth(), (3, 0));
        assert!(h.undo_label().unwrap().starts_with("parameters of a"));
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

    #[test]
    fn new_step_clears_redo_and_stack_is_bounded() {
        let mut h = History {
            max_entries: 5,
            ..History::default()
        };
        for i in 0..8 {
            h.push(UndoEntry::Created {
                doc: DocId(i),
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
        let a = h.source_index(std::path::Path::new("/a.wav"), &w);
        assert_eq!(h.source_index(std::path::Path::new("/a.wav"), &w), a);
        assert_ne!(h.source_index(std::path::Path::new("/a.wav"), &iq), a);
        assert_eq!(h.sources.len(), 2);
        h.clear();
        assert!(h.sources.is_empty() && h.closed.is_empty());
    }
}
