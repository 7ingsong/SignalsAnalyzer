//! Document graph (G-3, X-3): every window is a node with a parent and an operation record.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{Selection, Signal, SignalParams};

/// Identifier of a document node; unique within a [`DocGraph`] and never reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DocId(pub u64);

impl std::fmt::Display for DocId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "#{}", self.0)
    }
}

/// Document metadata persisted with Save As (the `saOP` WAV chunk / RAW sidecar `"meta"`),
/// restored when the file is opened again: the operation that produced the signal, its
/// signal parameters (with their sources) and demodulation hints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocMeta {
    /// Program that wrote the file.
    pub writer: String,
    /// Operation that produced the document.
    pub op: OpRecord,
    /// Br / carrier / n-Ary with their sources.
    pub params: crate::SignalParams,
    /// Demodulation hints, e.g. for ISD output: the signal is re-timed (clock recovery off),
    /// already matched-filtered (RRC off), and its constellation.
    #[serde(default)]
    pub hints: DemodHints,
    /// The samples are complex I/Q (a stereo WAV holds L = I, R = Q): readers open it as I/Q
    /// by default. Set by the writers from the samples (see [`DocMeta::with_iq`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub iq: bool,
    /// Band (Hz) whose statistics set the automatic sonogram level of this document, carried
    /// along the chain of operations (an up-sampled record and its Copy: the original band,
    /// `sa_analysis::levels`). Absent in older files (then derived from `op`). Read
    /// leniently: a malformed or non-finite value is ignored (`None`) instead of making the
    /// whole metadata unreadable; a non-finite band is never written.
    #[serde(
        default,
        skip_serializing_if = "no_band",
        deserialize_with = "lenient_band"
    )]
    pub level_band: Option<(f64, f64)>,
}

/// A band that is not written: none, or not finite / empty.
fn no_band(b: &Option<(f64, f64)>) -> bool {
    !b.is_some_and(|(lo, hi)| lo.is_finite() && hi.is_finite() && hi > lo)
}

/// [`DocMeta::level_band`] from any JSON value: `[lo, hi]` finite with `hi > lo`, else `None`.
fn lenient_band<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<(f64, f64)>, D::Error> {
    let v = Option::<serde_json::Value>::deserialize(d)?;
    Ok(v.and_then(|v| {
        let a = v.as_array()?;
        let (lo, hi) = (a.first()?.as_f64()?, a.get(1)?.as_f64()?);
        (a.len() == 2 && lo.is_finite() && hi.is_finite() && hi > lo).then_some((lo, hi))
    }))
}

/// Demodulation hints of [`DocMeta`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DemodHints {
    /// The symbol clock is already recovered (strobes at `(k + ½)/Br`).
    pub clock_off: bool,
    /// The signal is already matched-filtered.
    pub rrc_off: bool,
    /// Constellation family name (`"qam16"`, `"psk"`, …), if known.
    pub constellation: Option<String>,
}

impl DocMeta {
    /// Parse the JSON text of a `saOP` chunk / sidecar `"meta"`.
    pub fn parse(text: &str) -> Option<DocMeta> {
        serde_json::from_str(text).ok()
    }

    /// JSON text.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// `true` if the file holds complex I/Q samples: [`DocMeta::iq`], or (files written before
    /// that field) a generated signal (`op = generate`) with `spec.complex`.
    pub fn is_iq(&self) -> bool {
        self.iq
            || (self.op.name == "generate"
                && self.op.params["spec"]["complex"].as_bool() == Some(true))
    }

    /// The metadata text `meta` with [`DocMeta::iq`] set to `iq` (writers call this with the
    /// kind of the samples they write); text that is not a `DocMeta` is returned unchanged.
    pub fn with_iq(meta: &str, iq: bool) -> String {
        match DocMeta::parse(meta) {
            Some(mut m) => {
                m.iq = iq;
                m.to_json()
            }
            None => meta.to_string(),
        }
    }
}

#[cfg(test)]
mod meta_tests {
    use super::*;

    #[test]
    fn iq_flag_and_generated_fallback() {
        let m = DocMeta {
            writer: "w".into(),
            op: OpRecord::new("copy", serde_json::json!({})),
            params: crate::SignalParams::default(),
            hints: DemodHints::default(),
            iq: false,
            level_band: None,
        };
        assert!(!m.is_iq());
        assert!(!m.to_json().contains("level_band"));
        // `iq: false` is not written (older readers see the same text as before).
        assert!(!m.to_json().contains("\"iq\""));
        let t = DocMeta::with_iq(&m.to_json(), true);
        assert!(DocMeta::parse(&t).unwrap().is_iq());
        assert_eq!(DocMeta::with_iq("not json", true), "not json");
        // Files from before the field: a generated complex signal.
        let g = DocMeta {
            op: OpRecord::new("generate", serde_json::json!({"spec": {"complex": true}})),
            ..m
        };
        assert!(g.is_iq());
    }

    #[test]
    fn doc_meta_round_trip() {
        let mut params = crate::SignalParams::default();
        params.set_baud_rate(Some(1200.0), crate::ParamSource::Adp);
        params.set_carrier(Some(0.25), crate::ParamSource::Measured);
        params.n_ary = Some(16);
        let m = DocMeta {
            writer: "Signals Analyzer".into(),
            op: OpRecord::new("isd_correct", serde_json::json!({"taps": 21})),
            params,
            hints: DemodHints {
                clock_off: true,
                rrc_off: true,
                constellation: Some("qam16".into()),
            },
            iq: true,
            level_band: Some((-4000.0, 4000.0)),
        };
        assert_eq!(DocMeta::parse(&m.to_json()), Some(m.clone()));
        assert_eq!(DocMeta::parse("{}"), None);
        // A bad level band neither breaks the metadata nor is written.
        let mut v: serde_json::Value = serde_json::from_str(&m.to_json()).unwrap();
        for bad in [
            serde_json::json!([null, 1.0]),
            serde_json::json!("x"),
            serde_json::json!([5.0, 1.0]),
        ] {
            v["level_band"] = bad;
            let back = DocMeta::parse(&v.to_string()).expect("metadata still readable");
            assert_eq!(back.level_band, None);
            assert_eq!(back.params, m.params);
        }
        let nan = DocMeta {
            level_band: Some((f64::NAN, 1.0)),
            ..m
        };
        assert!(!nan.to_json().contains("level_band"));
    }
}

/// Record of the operation that produced a node (`op + params`), for history and replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpRecord {
    /// Operation name, e.g. `"open_file"`, `"filter"`, `"shift"`.
    pub name: String,
    /// Operation parameters.
    pub params: serde_json::Value,
}

impl OpRecord {
    /// Construct an operation record.
    pub fn new(name: impl Into<String>, params: serde_json::Value) -> Self {
        OpRecord {
            name: name.into(),
            params,
        }
    }
}

/// A document: one signal window.
#[derive(Debug, Clone)]
pub struct DocNode {
    /// Node id.
    pub id: DocId,
    /// Node this one was derived from; `None` for files opened from disk or generated signals.
    ///
    /// This is a historical reference (provenance, X-3): it is kept when the parent window is
    /// closed, so it may name a node that is no longer in the graph. Use
    /// [`DocGraph::live_parent`] to get only a parent that still exists.
    pub parent: Option<DocId>,
    /// Operation that produced this node.
    pub op: OpRecord,
    /// The signal.
    pub signal: Signal,
    /// Shared parameters (G-5).
    pub params: SignalParams,
    /// V/H-marker selection of this window (G-4, M-1); empty for a new node.
    pub selection: Selection,
    /// Window title.
    pub title: String,
}

/// The set of open documents and their derivation relationships.
#[derive(Debug, Default)]
pub struct DocGraph {
    nodes: BTreeMap<DocId, DocNode>,
    next_id: u64,
}

impl DocGraph {
    /// Empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a new node and return its id.
    ///
    /// Parameters are not inherited from the parent automatically; the caller decides what to
    /// propagate (usually a copy of the parent's `params`).
    pub fn insert(
        &mut self,
        parent: Option<DocId>,
        op: OpRecord,
        signal: Signal,
        params: SignalParams,
        title: impl Into<String>,
    ) -> DocId {
        let id = DocId(self.next_id);
        self.next_id += 1;
        self.nodes.insert(
            id,
            DocNode {
                id,
                parent,
                op,
                signal,
                params,
                selection: Selection::default(),
                title: title.into(),
            },
        );
        id
    }

    /// Allocate a fresh id without inserting a node (X-3, E-5): a closed node of the history
    /// or of a restored session gets an id of its own, so that a later
    /// [`DocGraph::insert_with_id`] (Redo, Reopen) brings it back under the same id and its
    /// children's `parent` links stay valid.
    pub fn reserve_id(&mut self) -> DocId {
        let id = DocId(self.next_id);
        self.next_id += 1;
        id
    }

    /// Insert a node under an id that was allocated before ([`DocGraph::insert`] /
    /// [`DocGraph::reserve_id`]) and is not in the graph now: Undo of a close, Redo of an
    /// operation, Reopen from the history. Returns `false` (nothing inserted) for an id that is
    /// in use or was never allocated, so ids stay unique and are never invented.
    pub fn insert_with_id(
        &mut self,
        id: DocId,
        parent: Option<DocId>,
        op: OpRecord,
        signal: Signal,
        params: SignalParams,
        title: impl Into<String>,
    ) -> bool {
        if id.0 >= self.next_id || self.nodes.contains_key(&id) {
            return false;
        }
        self.nodes.insert(
            id,
            DocNode {
                id,
                parent,
                op,
                signal,
                params,
                selection: Selection::default(),
                title: title.into(),
            },
        );
        true
    }

    /// `true` if `id` is in the graph.
    pub fn contains(&self, id: DocId) -> bool {
        self.nodes.contains_key(&id)
    }

    /// Node by id.
    pub fn get(&self, id: DocId) -> Option<&DocNode> {
        self.nodes.get(&id)
    }

    /// Mutable node by id.
    pub fn get_mut(&mut self, id: DocId) -> Option<&mut DocNode> {
        self.nodes.get_mut(&id)
    }

    /// Direct children of `id`, in creation order. Works for a removed `id` too (its former
    /// children keep their parent reference).
    pub fn children(&self, id: DocId) -> Vec<DocId> {
        self.nodes
            .values()
            .filter(|n| n.parent == Some(id))
            .map(|n| n.id)
            .collect()
    }

    /// Remove a single node (closing one window).
    ///
    /// Derived windows stay open and keep their `parent` id as a historical reference; they
    /// become roots for [`DocGraph::roots`] / [`DocGraph::live_parent`].
    pub fn remove(&mut self, id: DocId) -> Option<DocNode> {
        self.nodes.remove(&id)
    }

    /// The parent of `id` if it is still in the graph.
    pub fn live_parent(&self, id: DocId) -> Option<DocId> {
        self.get(id)?.parent.filter(|p| self.nodes.contains_key(p))
    }

    /// Nodes without a live parent (opened files, generated signals, and nodes whose parent
    /// was closed), in creation order.
    pub fn roots(&self) -> Vec<DocId> {
        self.nodes
            .values()
            .filter(|n| n.parent.is_none_or(|p| !self.nodes.contains_key(&p)))
            .map(|n| n.id)
            .collect()
    }

    /// Remove all nodes ("Close all windows"). Ids are not reused afterwards.
    pub fn clear(&mut self) {
        self.nodes.clear();
    }

    /// All node ids in creation order.
    pub fn ids(&self) -> Vec<DocId> {
        self.nodes.keys().copied().collect()
    }

    /// Iterate over nodes in creation order.
    pub fn iter(&self) -> impl Iterator<Item = &DocNode> {
        self.nodes.values()
    }

    /// Number of nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// `true` if there are no nodes.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Signal;
    use serde_json::json;

    fn sig() -> Signal {
        Signal::new(vec![0.0f32; 4].into(), 8000.0, "test")
    }

    #[test]
    fn insert_get_children_remove() {
        let mut g = DocGraph::new();
        let root = g.insert(
            None,
            OpRecord::new("open_file", json!({"path": "a.wav"})),
            sig(),
            SignalParams::default(),
            "a.wav",
        );
        let c1 = g.insert(
            Some(root),
            OpRecord::new("shift", json!({"hz": 100.0})),
            sig(),
            SignalParams::default(),
            "shift",
        );
        let c2 = g.insert(
            Some(root),
            OpRecord::new("filter", json!({})),
            sig(),
            SignalParams::default(),
            "filter",
        );
        assert_ne!(root, c1);
        assert_eq!(g.len(), 3);
        assert_eq!(g.children(root), vec![c1, c2]);
        assert_eq!(g.get(c1).unwrap().op.name, "shift");
        assert!(g.children(c1).is_empty());
        assert_eq!(g.roots(), vec![root]);
        assert_eq!(g.live_parent(c1), Some(root));

        let removed = g.remove(root).unwrap();
        assert_eq!(removed.title, "a.wav");
        assert!(g.get(root).is_none());
        // Provenance is kept, but the orphans now count as roots.
        assert_eq!(g.get(c1).unwrap().parent, Some(root));
        assert_eq!(g.live_parent(c1), None);
        assert_eq!(g.roots(), vec![c1, c2]);
        assert!(g.remove(root).is_none());

        g.clear();
        assert!(g.is_empty());
        let new = g.insert(
            None,
            OpRecord::new("x", json!(null)),
            sig(),
            SignalParams::default(),
            "x",
        );
        assert!(new > c2, "ids are never reused");
    }

    #[test]
    fn reserve_and_reinsert_keep_ids_unique() {
        let mut g = DocGraph::new();
        let op = || OpRecord::new("x", json!(null));
        let a = g.insert(None, op(), sig(), SignalParams::default(), "a");
        let r = g.reserve_id();
        assert!(r > a);
        assert!(!g.contains(r));
        // A reserved id can be filled once; a used or never-allocated id cannot.
        assert!(g.insert_with_id(r, Some(a), op(), sig(), SignalParams::default(), "r"));
        assert!(!g.insert_with_id(r, None, op(), sig(), SignalParams::default(), "again"));
        assert!(!g.insert_with_id(DocId(999), None, op(), sig(), SignalParams::default(), "?"));
        assert_eq!(g.get(r).unwrap().parent, Some(a));
        // Close and bring back under the same id (Undo of a close).
        let node = g.remove(a).unwrap();
        assert!(g.insert_with_id(a, None, node.op, node.signal, node.params, node.title));
        assert_eq!(g.live_parent(r), Some(a));
        let b = g.insert(None, op(), sig(), SignalParams::default(), "b");
        assert!(b > r, "fresh ids stay above reserved ones");
    }

    #[test]
    fn op_record_serde() {
        let op = OpRecord::new("resample", json!({"sr": 9600.0, "mode": "farrow"}));
        let s = serde_json::to_string(&op).unwrap();
        let back: OpRecord = serde_json::from_str(&s).unwrap();
        assert_eq!(op, back);
    }
}
