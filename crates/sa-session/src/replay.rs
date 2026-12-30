//! Replay of the operation graph (E-5, X-3): recompute documents from their sources by
//! running each [`Recipe`] in dependency order. The same code serves Open Session…, Redo /
//! Reopen in the application and `sa session replay`.
//!
//! Replaying an operation runs exactly the computation that made the document (same input
//! samples, the parent's selection and parameters recorded at that time, same operation
//! parameters), so the result is sample-identical to the original.

use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use sa_analysis::OpError;
use sa_core::Signal;
use sa_dsp::Progress;
pub use sa_dsp::progress::Cancelled;
use sa_io::{Extent, Segment};

use crate::{NodeRecord, OpenHow, OpenSpec, Recipe, SourceRecord};

/// What to read for a source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceChoice {
    /// Read the file at this path (the saved one, a located one, or "Open anyway").
    Use(PathBuf),
    /// Do not read it: documents made from it are not restored.
    Skip,
}

/// A recomputed document.
#[derive(Debug, Clone)]
pub struct ReplayedNode {
    /// Id as in the [`NodeRecord`].
    pub id: u64,
    /// Its samples.
    pub signal: Signal,
}

/// Result of [`replay`].
#[derive(Debug, Default)]
pub struct ReplayOutput {
    /// The wanted documents that could be recomputed, parents before children.
    pub nodes: Vec<ReplayedNode>,
    /// Documents that could not (wanted ones and the ancestors that stopped them), with the
    /// reason.
    pub failed: Vec<(u64, String)>,
}

enum StepError {
    Cancelled,
    Failed(String),
}

/// Read a source file as it was opened.
pub fn open_source(path: &Path, spec: &OpenSpec, progress: Progress<'_>) -> Result<Signal, String> {
    open_source_segment(path, spec, None, progress)
}

/// Read a source file as it was opened, only the frames of `segment` if given (U-7; clamped
/// to the file), straight from their position in the file.
pub fn open_source_segment(
    path: &Path,
    spec: &OpenSpec,
    segment: Option<Segment>,
    progress: Progress<'_>,
) -> Result<Signal, String> {
    match open_source_inner(path, spec, segment, progress) {
        Ok(s) => Ok(s),
        Err(StepError::Cancelled) => Err("cancelled".into()),
        Err(StepError::Failed(m)) => Err(m),
    }
}

/// The sample data of a source as `spec` reads it: frames, frame size, rate (U-7). Reads the
/// header / metadata only.
pub fn source_extent(path: &Path, spec: &OpenSpec) -> Result<Extent, String> {
    let r = match spec.how()? {
        OpenHow::Wav(sel) => sa_io::WavFile::open(path).map(|w| w.extent(sel)),
        OpenHow::Raw(fmt) => sa_io::RawFile::open(path, fmt).map(|r| r.extent()),
        OpenHow::Sigmf { recording, .. } => {
            sa_io::sigmf::Recording::open(path, recording).map(|r| r.extent())
        }
        OpenHow::Aid {
            join_parts,
            sample_rate,
        } => sa_io::aid::AidFile::open_with(path, join_parts, &aid_options(sample_rate))
            .map(|a| a.extent()),
    };
    r.map_err(|e| format!("{}: {e}", path.display()))
}

fn aid_options(sample_rate: Option<f64>) -> sa_io::aid::AidOptions {
    sa_io::aid::AidOptions {
        sample_rate,
        ..Default::default()
    }
}

fn open_source_inner(
    path: &Path,
    spec: &OpenSpec,
    segment: Option<Segment>,
    progress: Progress<'_>,
) -> Result<Signal, StepError> {
    let how = spec.how().map_err(StepError::Failed)?;
    let mut p = |f: f32| progress(f);
    let r = match how {
        OpenHow::Wav(sel) => sa_io::WavFile::open(path)
            .and_then(|w| w.read_segment_with_progress(sel, segment, &mut p)),
        OpenHow::Raw(fmt) => sa_io::RawFile::open(path, fmt)
            .and_then(|r| r.read_segment_with_progress(segment, &mut p)),
        OpenHow::Sigmf { recording, channel } => sa_io::sigmf::Recording::open(path, recording)
            .and_then(|r| r.read_segment_with_progress(channel, segment, &mut p)),
        OpenHow::Aid {
            join_parts,
            sample_rate,
        } => sa_io::aid::AidFile::open_cancellable(
            path,
            join_parts,
            &aid_options(sample_rate),
            // The header scan polls the progress callback for a stop request.
            &|| progress(0.0).is_break(),
        )
        .and_then(|a| a.read_segment_with_progress(segment, &mut p)),
    };
    let r = r.map_err(|e| match e {
        sa_io::Error::Cancelled => StepError::Cancelled,
        e => StepError::Failed(format!("{}: {e}", path.display())),
    })?;
    if segment.is_some_and(|s| s.len > 0) && r.samples.is_empty() {
        return Err(StepError::Failed(format!(
            "{}: the segment is past the end of the file",
            path.display()
        )));
    }
    Ok(r)
}

/// Recompute the documents `wanted` (ids of `nodes`) and every ancestor they need.
///
/// * `sources` / `choices`: the session's sources and what to read for each (a missing entry
///   reads the saved path).
/// * `available`: signals already in memory (live documents, kept copies): they are used as
///   they are and not recomputed; their ancestors are not needed.
///
/// Ancestors that are not wanted are dropped as soon as their last needed child is done, so
/// the memory peak is the wanted documents plus one chain. Progress is reported over the
/// documents to compute; `Err(Cancelled)` when the callback asks to stop.
pub fn replay(
    nodes: &[NodeRecord],
    sources: &[SourceRecord],
    choices: &[SourceChoice],
    available: &HashMap<u64, Signal>,
    wanted: &[u64],
    progress: Progress<'_>,
) -> Result<ReplayOutput, Cancelled> {
    let mut out = ReplayOutput::default();
    out.failed = replay_each(
        nodes,
        sources,
        choices,
        available,
        wanted,
        progress,
        &mut |n| {
            out.nodes.push(n);
            true
        },
    )?;
    // Parents first, as in the graph.
    let by_id: HashMap<u64, &NodeRecord> = nodes.iter().map(|n| (n.id, n)).collect();
    let pos: HashMap<u64, usize> = nodes.iter().enumerate().map(|(i, n)| (n.id, i)).collect();
    // A broken file with a parent cycle keeps the graph order.
    let depth = crate::depths(by_id.values().map(|n| (n.id, n.parent))).unwrap_or_default();
    out.nodes.sort_by_key(|n| {
        (
            depth.get(&n.id).copied().unwrap_or(0),
            pos.get(&n.id).copied(),
        )
    });
    Ok(out)
}

/// [`replay`] that hands every wanted document to `sink` as soon as it is computed (parents
/// before children) and keeps a signal only while a later document still needs it: the
/// memory peak is one dependency chain, whatever the number of documents (`sa session replay`
/// writes each file at once). `sink` returning `false` stops the replay (`Err(Cancelled)`).
/// Returns the documents that could not be computed, with the reason.
pub fn replay_each(
    nodes: &[NodeRecord],
    sources: &[SourceRecord],
    choices: &[SourceChoice],
    available: &HashMap<u64, Signal>,
    wanted: &[u64],
    progress: Progress<'_>,
    sink: &mut dyn FnMut(ReplayedNode) -> bool,
) -> Result<Vec<(u64, String)>, Cancelled> {
    let by_id: HashMap<u64, &NodeRecord> = nodes.iter().map(|n| (n.id, n)).collect();
    // Dependency order (parents first) of everything needed.
    let mut order: Vec<u64> = Vec::new();
    let mut seen: HashSet<u64> = HashSet::new();
    for &w in wanted {
        let mut chain = Vec::new();
        let mut cur = Some(w);
        while let Some(id) = cur {
            if !seen.insert(id) {
                break;
            }
            chain.push(id);
            cur = match by_id.get(&id) {
                Some(n) if !available.contains_key(&id) && n.recipe.needs_parent() => n.parent,
                _ => None,
            };
        }
        order.extend(chain.into_iter().rev());
    }
    // Each chain is appended parents-first and stops at a node placed before, so parents
    // already come first; `topo_fix` only guards against a broken file (a parent cycle).
    order = topo_fix(&order, &by_id, available);
    let wanted_set: HashSet<u64> = wanted.iter().copied().collect();
    let mut pending_children: HashMap<u64, usize> = HashMap::new();
    for id in &order {
        if let Some(n) = by_id.get(id)
            && !available.contains_key(id)
            && n.recipe.needs_parent()
            && let Some(p) = n.parent
        {
            *pending_children.entry(p).or_default() += 1;
        }
    }
    let steps = order
        .iter()
        .filter(|id| !available.contains_key(id))
        .count()
        .max(1);
    let mut done = 0usize;
    let mut signals: HashMap<u64, Signal> = HashMap::new();
    let mut failed: HashMap<u64, String> = HashMap::new();
    for id in order {
        let r = if let Some(s) = available.get(&id) {
            Ok(s.clone())
        } else {
            let base = done as f32 / steps as f32;
            let span = 1.0 / steps as f32;
            let sub = move |f: f32| progress(base + span * f.clamp(0.0, 1.0));
            let r = match by_id.get(&id) {
                None => Err(StepError::Failed(format!(
                    "document {id} is not in the session"
                ))),
                Some(n) => step(n, sources, choices, &signals, &failed, &sub),
            };
            done += 1;
            r
        };
        match r {
            Ok(s) => {
                if wanted_set.contains(&id)
                    && !sink(ReplayedNode {
                        id,
                        signal: s.clone(),
                    })
                {
                    return Err(Cancelled);
                }
                // Kept only while a later document is computed from it.
                if pending_children.get(&id).is_some_and(|c| *c > 0) {
                    signals.insert(id, s);
                }
            }
            Err(StepError::Cancelled) => return Err(Cancelled),
            Err(StepError::Failed(m)) => {
                failed.insert(id, m);
            }
        }
        // Release a parent nobody needs any more.
        if !available.contains_key(&id)
            && let Some(n) = by_id.get(&id)
            && n.recipe.needs_parent()
            && let Some(p) = n.parent
            && let Some(c) = pending_children.get_mut(&p)
        {
            *c -= 1;
            if *c == 0 {
                signals.remove(&p);
            }
        }
        if progress(done as f32 / steps as f32).is_break() {
            return Err(Cancelled);
        }
    }
    let mut f: Vec<(u64, String)> = failed.into_iter().collect();
    f.sort_by_key(|(id, _)| *id);
    Ok(f)
}

/// Reorder so that every node comes after the parent it is computed from.
fn topo_fix(
    order: &[u64],
    by_id: &HashMap<u64, &NodeRecord>,
    available: &HashMap<u64, Signal>,
) -> Vec<u64> {
    let set: HashSet<u64> = order.iter().copied().collect();
    let mut placed: HashSet<u64> = HashSet::new();
    let mut out = Vec::with_capacity(order.len());
    let mut rest: Vec<u64> = order.to_vec();
    while !rest.is_empty() {
        let before = rest.len();
        rest.retain(|id| {
            let dep = by_id
                .get(id)
                .filter(|n| !available.contains_key(id) && n.recipe.needs_parent())
                .and_then(|n| n.parent)
                .filter(|p| set.contains(p));
            if dep.is_none_or(|p| placed.contains(&p)) {
                placed.insert(*id);
                out.push(*id);
                false
            } else {
                true
            }
        });
        if rest.len() == before {
            // A cycle (broken file): keep the rest in the given order; they fail later.
            out.append(&mut rest);
        }
    }
    out
}

fn step(
    n: &NodeRecord,
    sources: &[SourceRecord],
    choices: &[SourceChoice],
    signals: &HashMap<u64, Signal>,
    failed: &HashMap<u64, String>,
    progress: Progress<'_>,
) -> Result<Signal, StepError> {
    match &n.recipe {
        Recipe::Open { source, remove_dc } => {
            let rec = sources
                .get(*source)
                .ok_or_else(|| StepError::Failed(format!("no source {source}")))?;
            let path = match choices.get(*source) {
                Some(SourceChoice::Skip) => {
                    return Err(StepError::Failed(format!(
                        "source skipped: {}",
                        rec.path.display()
                    )));
                }
                Some(SourceChoice::Use(p)) => p.clone(),
                None => rec.path.clone(),
            };
            // The source's segment first (U-7), then the DC removal of it (U-1).
            if !*remove_dc {
                return open_source_inner(&path, &rec.open, rec.segment, progress);
            }
            // Reading ~90 % of the work, the two DC passes the rest.
            let mut sig = open_source_inner(
                &path,
                &rec.open,
                rec.segment,
                &sa_dsp::progress::stage(progress, 0.0, 0.9),
            )?;
            sig.samples =
                sa_dsp::dc::remove_dc(&sig.samples, &sa_dsp::progress::stage(progress, 0.9, 1.0))
                    .map_err(|_| StepError::Cancelled)?
                    .0;
            Ok(sig)
        }
        Recipe::Op {
            operation,
            selection,
            params,
        } => {
            let Some(p) = n.parent else {
                return Err(StepError::Failed("operation without a parent".into()));
            };
            let Some(parent) = signals.get(&p) else {
                return Err(StepError::Failed(match failed.get(&p) {
                    Some(m) => format!("parent {p} not available ({m})"),
                    None => format!("parent {p} not available"),
                }));
            };
            match operation.apply(parent, selection, params, progress) {
                Ok(d) => Ok(d.signal),
                Err(OpError::Cancelled) => Err(StepError::Cancelled),
                Err(OpError::Invalid(m)) => Err(StepError::Failed(format!(
                    "{}: {m}",
                    operation.kind.label()
                ))),
            }
        }
        Recipe::Generate { spec } => match sa_gen::generate(spec, progress) {
            Ok(g) => Ok(Signal::new(g.samples, g.sample_rate, spec.title())),
            Err(sa_gen::GenError::Cancelled) => Err(StepError::Cancelled),
            Err(e) => Err(StepError::Failed(format!("Generate signal: {e}"))),
        },
        Recipe::Demo { name } => {
            let k = sa_gen::demo::DemoKind::from_label(name)
                .ok_or_else(|| StepError::Failed(format!("unknown demo '{name}'")))?;
            if progress(0.5) == ControlFlow::Break(()) {
                return Err(StepError::Cancelled);
            }
            Ok(Signal::new(
                k.samples(),
                sa_gen::demo::DEMO_SR,
                format!("Demo: {}", k.label()),
            ))
        }
        Recipe::Unavailable { reason } => Err(StepError::Failed(reason.clone())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fingerprint, OpenSpec, SourceRecord};
    use sa_analysis::{OpKind, Operation};
    use sa_core::{OpRecord, Selection, SignalParams};
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn node(id: u64, parent: Option<u64>, recipe: Recipe) -> NodeRecord {
        NodeRecord {
            id,
            parent,
            title: format!("n{id}"),
            op: OpRecord::new("x", json!({})),
            recipe,
            params: SignalParams::default(),
            selection: Selection::default(),
            open: true,
            view: serde_json::Value::Null,
        }
    }

    fn op(kind: OpKind, f: impl FnOnce(&mut Operation)) -> Recipe {
        let mut o = Operation::new(kind);
        f(&mut o);
        Recipe::Op {
            operation: o,
            selection: Selection::default().with_freq(500.0, 1500.0),
            params: SignalParams::default(),
        }
    }

    fn write_wav(dir: &Path) -> PathBuf {
        let x = sa_gen::add_awgn(
            &sa_gen::multitone(8000.0, 8000, &[(1000.0, 0.3, 0.0), (2500.0, 0.2, 0.0)]),
            30.0,
            9,
        );
        let p = dir.join("src.wav");
        sa_io::write_wav_file_meta(&p, &x, 8000.0, sa_io::WavSampleFormat::Float32, None).unwrap();
        p
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("sa-session-replay-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A SigMF source is re-read by its metadata (F-11, E-5).
    #[test]
    fn sigmf_source_replays() {
        let dir = tmpdir("sigmf");
        let x = sa_gen::multitone(8000.0, 4000, &[(1000.0, 0.3, 0.0)]);
        let meta = sa_io::sigmf::write_sigmf(
            &dir.join("rec"),
            &x,
            8000.0,
            &sa_io::sigmf::WriteOptions::default(),
        )
        .unwrap();
        let spec = OpenSpec::Sigmf {
            recording: 0,
            channel: 0,
        };
        let s = open_source(&meta, &spec, &|_| ControlFlow::Continue(())).unwrap();
        assert_eq!(s.samples, x);
        assert_eq!(s.info.sample_rate, 8000.0);
        assert_eq!(s.info.source_format.as_deref(), Some("SigMF rf32_le"));
        let bad = OpenSpec::Sigmf {
            recording: 0,
            channel: 1,
        };
        assert!(open_source(&meta, &bad, &|_| ControlFlow::Continue(())).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// F-12: a file that is not a sound file, opened with the user's Use options, reopens
    /// from the session with those options, without asking again.
    #[test]
    fn not_a_sound_file_reopens_with_saved_options() {
        let dir = tmpdir("f12");
        let p = dir.join("dump.txt");
        std::fs::write(&p, b"0123456789abcdef").unwrap();
        assert!(!sa_io::FileProbe::probe(&p).unwrap().format_confirmed());
        let fmt = sa_io::RawFormat {
            sample_type: sa_io::SampleType::U8,
            sample_rate: 11_025.0,
            data_start: 4,
            ..Default::default()
        };
        let s = open_source(&p, &OpenSpec::raw(&fmt), &|_| ControlFlow::Continue(())).unwrap();
        assert_eq!(s.samples.len(), 12);
        assert_eq!(s.info.sample_rate, 11_025.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// U-1: an open recipe with `remove_dc` reads the file and removes its exact mean, like
    /// the Remove DC offset operation on the plain open; the JSON keeps old files valid.
    #[test]
    fn open_with_remove_dc() {
        let dir = tmpdir("dc");
        let x: sa_core::Samples = sa_gen::tone(8000.0, 8000, 1000.0, 0.3, 0.0)
            .as_real()
            .unwrap()
            .iter()
            .map(|v| v + 0.05)
            .collect::<Vec<f32>>()
            .into();
        let path = dir.join("dc.wav");
        sa_io::write_wav_file_meta(&path, &x, 8000.0, sa_io::WavSampleFormat::Float32, None)
            .unwrap();
        let src = vec![SourceRecord {
            path,
            open: OpenSpec::wav(sa_io::ChannelSelection::LEFT),
            fingerprint: None,
            segment: None,
        }];
        let nodes = vec![
            node(
                0,
                None,
                Recipe::Open {
                    source: 0,
                    remove_dc: false,
                },
            ),
            node(1, Some(0), op(OpKind::RemoveDc, |_| {})),
            node(
                2,
                None,
                Recipe::Open {
                    source: 0,
                    remove_dc: true,
                },
            ),
        ];
        let out = replay(&nodes, &src, &[], &HashMap::new(), &[0, 1, 2], &|_| {
            ControlFlow::Continue(())
        })
        .unwrap();
        assert!(out.failed.is_empty(), "{:?}", out.failed);
        let get = |id: u64| &out.nodes.iter().find(|n| n.id == id).unwrap().signal;
        assert_eq!(get(0).samples, x);
        assert_eq!(get(2).samples, get(1).samples);
        assert_eq!(
            get(2).samples,
            sa_dsp::dc::remove_dc(&x, &sa_dsp::no_progress).unwrap().0,
            "exact mean removed"
        );
        // Serialized only when set; a recipe without the key reads as `false`.
        let plain = serde_json::to_string(&nodes[0].recipe).unwrap();
        assert!(!plain.contains("remove_dc"), "{plain}");
        let back: Recipe = serde_json::from_str(r#"{"kind": "open", "source": 3}"#).unwrap();
        assert_eq!(
            back,
            Recipe::Open {
                source: 3,
                remove_dc: false
            }
        );
        let on = serde_json::to_string(&nodes[2].recipe).unwrap();
        assert_eq!(
            serde_json::from_str::<Recipe>(&on).unwrap(),
            nodes[2].recipe
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Filter → Shift → Resample from a WAV: identical to running the operations directly;
    /// the closed middle node is computed but not returned.
    #[test]
    fn chain_is_sample_identical_to_direct_run() {
        let dir = tmpdir("chain");
        let path = write_wav(&dir);
        let src = vec![SourceRecord {
            path: path.clone(),
            open: OpenSpec::wav(sa_io::ChannelSelection::LEFT),
            fingerprint: None,
            segment: None,
        }];
        let filt = op(OpKind::Filter, |_| {});
        let shift = op(OpKind::Shift, |o| o.params.hz = Some(-250.5));
        let res = op(OpKind::Resample, |o| o.params.sr = Some(6000.0));
        let mut nodes = vec![
            node(
                0,
                None,
                Recipe::Open {
                    source: 0,
                    remove_dc: false,
                },
            ),
            node(1, Some(0), filt.clone()),
            node(2, Some(1), shift.clone()),
            node(5, Some(2), res.clone()),
        ];
        nodes[2].open = false;
        let calls = AtomicUsize::new(0);
        let prog = |f: f32| {
            assert!((0.0..=1.0 + 1e-6).contains(&f), "{f}");
            calls.fetch_add(1, Ordering::Relaxed);
            ControlFlow::Continue(())
        };
        let out = replay(&nodes, &src, &[], &HashMap::new(), &[0, 1, 5], &prog).unwrap();
        assert!(out.failed.is_empty(), "{:?}", out.failed);
        assert_eq!(
            out.nodes.iter().map(|n| n.id).collect::<Vec<_>>(),
            [0, 1, 5]
        );
        assert!(calls.load(Ordering::Relaxed) > 0);
        // Direct computation.
        let s0 = sa_io::WavFile::open(&path)
            .unwrap()
            .read_signal(sa_io::ChannelSelection::LEFT)
            .unwrap();
        let apply = |r: &Recipe, s: &Signal| match r {
            Recipe::Op {
                operation,
                selection,
                params,
            } => {
                operation
                    .apply(s, selection, params, &sa_dsp::no_progress)
                    .unwrap()
                    .signal
            }
            _ => unreachable!(),
        };
        let s1 = apply(&filt, &s0);
        let s2 = apply(&shift, &s1);
        let s5 = apply(&res, &s2);
        assert_eq!(out.nodes[0].signal, s0);
        assert_eq!(out.nodes[1].signal.samples, s1.samples);
        assert_eq!(out.nodes[2].signal.samples, s5.samples);
        assert_eq!(out.nodes[2].signal.info.sample_rate, 6000.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A skipped or missing source fails its documents and their descendants with a reason;
    /// other roots are unaffected. Available signals are used instead of recomputing.
    #[test]
    fn missing_sources_and_available_signals() {
        let dir = tmpdir("missing");
        let src = vec![
            SourceRecord {
                path: dir.join("gone.wav"),
                open: OpenSpec::wav(sa_io::ChannelSelection::LEFT),
                fingerprint: None,
                segment: None,
            },
            SourceRecord {
                path: dir.join("skipped.wav"),
                open: OpenSpec::wav(sa_io::ChannelSelection::LEFT),
                fingerprint: None,
                segment: None,
            },
        ];
        let nodes = vec![
            node(
                0,
                None,
                Recipe::Open {
                    source: 0,
                    remove_dc: false,
                },
            ),
            node(1, Some(0), op(OpKind::Filter, |_| {})),
            node(
                2,
                None,
                Recipe::Open {
                    source: 1,
                    remove_dc: false,
                },
            ),
            node(
                3,
                None,
                Recipe::Demo {
                    name: sa_gen::demo::DemoKind::Tones.label().into(),
                },
            ),
            node(4, Some(3), op(OpKind::Filter, |_| {})),
            node(
                6,
                None,
                Recipe::Unavailable {
                    reason: "ISD".into(),
                },
            ),
        ];
        let choices = vec![SourceChoice::Use(dir.join("gone.wav")), SourceChoice::Skip];
        let out = replay(
            &nodes,
            &src,
            &choices,
            &HashMap::new(),
            &[1, 2, 4, 6],
            &sa_dsp::no_progress,
        )
        .unwrap();
        assert_eq!(out.nodes.iter().map(|n| n.id).collect::<Vec<_>>(), [4]);
        let msg = |id| {
            out.failed
                .iter()
                .find(|(i, _)| *i == id)
                .map(|(_, m)| m.clone())
        };
        assert!(msg(0).unwrap().contains("gone.wav"), "{:?}", out.failed);
        assert!(msg(1).unwrap().contains("parent 0"), "{:?}", out.failed);
        assert!(msg(2).unwrap().contains("skipped"), "{:?}", out.failed);
        assert_eq!(msg(6).as_deref(), Some("ISD"));
        // With the parent available (a live document), the child is computed from it and the
        // missing source is not touched.
        let demo = Signal::new(
            sa_gen::demo::DemoKind::Tones.samples(),
            8000.0,
            "Demo: tones",
        );
        let avail: HashMap<u64, Signal> = [(0, demo)].into();
        let out = replay(&nodes, &src, &choices, &avail, &[1], &sa_dsp::no_progress).unwrap();
        assert!(out.failed.is_empty(), "{:?}", out.failed);
        assert_eq!(out.nodes[0].id, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `replay_each` hands each wanted document over as soon as it is computed, parents
    /// first, and a sink returning `false` stops it.
    #[test]
    fn streaming_order_and_stop() {
        let demo = Recipe::Demo {
            name: sa_gen::demo::DemoKind::Tones.label().into(),
        };
        let nodes = vec![
            node(0, None, demo),
            node(1, Some(0), op(OpKind::Filter, |_| {})),
            node(2, Some(1), op(OpKind::Shift, |o| o.params.hz = Some(10.0))),
            node(3, Some(0), op(OpKind::Shift, |o| o.params.hz = Some(-10.0))),
        ];
        let mut seen = Vec::new();
        let failed = replay_each(
            &nodes,
            &[],
            &[],
            &HashMap::new(),
            &[2, 3, 0],
            &sa_dsp::no_progress,
            &mut |n| {
                seen.push(n.id);
                true
            },
        )
        .unwrap();
        assert!(failed.is_empty());
        assert_eq!(seen.len(), 3);
        let at = |id| seen.iter().position(|x| *x == id).unwrap();
        assert!(at(0) < at(2) && at(0) < at(3), "{seen:?}");
        let mut n = 0;
        let r = replay_each(
            &nodes,
            &[],
            &[],
            &HashMap::new(),
            &[0, 1, 2],
            &sa_dsp::no_progress,
            &mut |_| {
                n += 1;
                false
            },
        );
        assert!(r.is_err());
        assert_eq!(n, 1);
    }

    #[test]
    fn cancellation_stops_the_replay() {
        let nodes = vec![node(
            0,
            None,
            Recipe::Demo {
                name: sa_gen::demo::DemoKind::Qpsk.label().into(),
            },
        )];
        let stop = |_| ControlFlow::Break(());
        assert!(replay(&nodes, &[], &[], &HashMap::new(), &[0], &stop).is_err());
    }

    /// U-7: a source opened as a segment replays the same segment; the session round trip
    /// keeps it; its fingerprint covers the segment's samples (a change inside the segment
    /// that the file's head / tail hashes miss is reported), and a segment past the end of a
    /// shorter file fails with a message.
    #[test]
    fn segment_source_round_trip_and_fingerprint() {
        let dir = tmpdir("segment");
        // 6 MiB of i16 I/Q: a change in the middle is outside the head / tail MiB.
        let frames: usize = 6 << 18;
        let x: Vec<f32> = (0..2 * frames)
            .map(|i| ((i * 7919) % 2000) as f32 / 1000.0 - 1.0)
            .collect();
        let p = dir.join("rec.cs16");
        let mut bytes = Vec::new();
        sa_io::write_raw(
            &mut bytes,
            &sa_core::Samples::Real(x.into()),
            sa_io::SampleType::I16,
            sa_io::Endianness::Little,
        )
        .unwrap();
        std::fs::write(&p, &bytes).unwrap();
        let fmt = sa_io::RawFormat {
            sample_type: sa_io::SampleType::I16,
            interleaved_iq: true,
            sample_rate: 1e6,
            ..sa_io::RawFormat::default()
        };
        let open = OpenSpec::raw(&fmt);
        let seg = Segment::new(frames as u64 / 2, 50_000);
        let go = |_| ControlFlow::Continue(());
        let full = open_source(&p, &open, &go).unwrap();
        let part = open_source_segment(&p, &open, Some(seg), &go).unwrap();
        let z = full.samples.as_complex().unwrap();
        assert_eq!(
            part.samples.as_complex().unwrap(),
            &z[seg.start as usize..seg.end() as usize]
        );
        assert_eq!(source_extent(&p, &open).unwrap().frames, frames as u64);

        let mut ses = crate::Session::new();
        ses.sources.push(SourceRecord {
            path: p.clone(),
            open: open.clone(),
            fingerprint: None,
            segment: Some(seg),
        });
        ses.nodes.push(node(
            0,
            None,
            Recipe::Open {
                source: 0,
                remove_dc: false,
            },
        ));
        assert!(ses.fingerprint_sources().is_empty());
        let fp = ses.sources[0].fingerprint.clone().unwrap();
        assert!(fp.segment.is_some());
        let text = ses.to_json();
        assert!(text.contains("\"segment\""), "{text}");
        let back = crate::Session::parse(&text).unwrap();
        assert_eq!(back, ses);
        assert_eq!(back.sources[0].segment, Some(seg));
        assert!(back.sources[0].describe().contains("segment"));
        let out = replay(&back.nodes, &back.sources, &[], &HashMap::new(), &[0], &go).unwrap();
        assert!(out.failed.is_empty(), "{:?}", out.failed);
        assert_eq!(out.nodes[0].signal.samples, part.samples);
        assert_eq!(back.check_sources(), vec![crate::SourceStatus::Ok]);
        // A source without a segment has no segment hash; same path, other segment: other hash.
        let whole = Fingerprint::of_source(&p, &open, None).unwrap();
        assert!(whole.segment.is_none());
        let other = Fingerprint::of_source(&p, &open, Some(Segment::new(0, 50_000))).unwrap();
        assert_ne!(other.segment, fp.segment);
        // A change inside the segment (middle of the file).
        let mid = (seg.start as usize + 100) * 4;
        bytes[mid] ^= 0x55;
        std::fs::write(&p, &bytes).unwrap();
        match back.check_sources().remove(0) {
            crate::SourceStatus::Changed(d) => {
                assert!(
                    d.contains(&"samples of the segment differ".to_string()),
                    "{d:?}"
                );
                assert!(
                    !d.iter().any(|m| m.contains("MiB") || m.contains("size")),
                    "{d:?}"
                );
            }
            s => panic!("{s:?}"),
        }
        // A shorter file: the segment is past its end.
        std::fs::write(&p, &bytes[..1000]).unwrap();
        let out = replay(&back.nodes, &back.sources, &[], &HashMap::new(), &[0], &go).unwrap();
        assert!(out.failed[0].1.contains("past the end"), "{:?}", out.failed);
        // An older session without the field reads as the whole file.
        let old = text.replace(&format!(",\n      \"segment\": {{\n        \"start\": {},\n        \"len\": 50000\n      }}", seg.start), "");
        assert_ne!(old, text);
        assert_eq!(
            crate::Session::parse(&old).unwrap().sources[0].segment,
            None
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An `.aid` source (F-9) replays by its spec: whole, a segment, the joined parts, and a
    /// rate override.
    #[test]
    fn aid_source_replays() {
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../sa-io/tests/data");
        let p0 = std::path::Path::new(data).join("aaronia_part0000.aid");
        let go = &|_: f32| std::ops::ControlFlow::Continue(());
        let spec = |join_parts, sample_rate| OpenSpec::Aid {
            join_parts,
            sample_rate,
        };
        let one = open_source(&p0, &spec(false, None), go).unwrap();
        assert_eq!((one.samples.len(), one.info.sample_rate), (24 * 1011, 10e6));
        let both = open_source(&p0, &spec(true, None), go).unwrap();
        assert_eq!(both.samples.len(), 48 * 1011);
        let seg = open_source_segment(
            &p0,
            &spec(true, Some(5e6)),
            Some(Segment::new(24_000, 500)),
            go,
        )
        .unwrap();
        assert_eq!((seg.samples.len(), seg.info.sample_rate), (500, 5e6));
        assert_eq!(
            seg.samples.as_complex().unwrap(),
            &both.samples.as_complex().unwrap()[24_000..24_500]
        );
        let e = source_extent(&p0, &spec(true, None)).unwrap();
        assert_eq!(e.frames, 48 * 1011);
    }
}
