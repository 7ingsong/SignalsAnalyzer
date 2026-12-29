//! F-11: SigMF annotations placed on a document's axes (`Recording::annotation_set`): absolute
//! RF edges → baseband Hz from the centre, sample indices → seconds, clipping, several
//! captures with their own centre, missing fields, segments, hostile metadata.

use std::path::{Path, PathBuf};

use sa_io::Segment;
use sa_io::sigmf::Recording;
use serde_json::{Value, json};

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-f11-ann-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A `cf32_le` recording of `frames` frames at `sr` with these captures and annotations.
fn open(d: &Path, sr: f64, frames: usize, captures: Value, anns: Value) -> Recording {
    let meta = json!({
        "global": {"core:datatype": "cf32_le", "core:sample_rate": sr, "core:version": "1.2.0"},
        "captures": captures,
        "annotations": anns,
    });
    std::fs::write(d.join("a.sigmf-meta"), meta.to_string()).unwrap();
    std::fs::write(d.join("a.sigmf-data"), vec![0u8; frames * 8]).unwrap();
    Recording::open(&d.join("a.sigmf-meta"), 0).unwrap()
}

const CAP: fn() -> Value = || json!([{"core:sample_start": 0, "core:frequency": 11086500.0}]);

#[test]
fn absolute_edges_become_hz_from_the_centre() {
    let d = tmp("abs");
    let r = open(
        &d,
        12800.0,
        38400,
        CAP(),
        json!([{"core:sample_start": 0, "core:sample_count": 38400,
                "core:freq_lower_edge": 11086750.0, "core:freq_upper_edge": 11089050.0,
                "core:label": "WEFAX", "core:comment": "c"}]),
    );
    let s = r.annotation_set(None);
    assert_eq!(s.len(), 1);
    let a = &s.items()[0];
    assert_eq!((a.f_lo, a.f_hi), (Some(250.0), Some(2550.0)));
    assert_eq!(a.centre, Some(11086500.0));
    assert_eq!((a.t0, a.t1), (0.0, 3.0));
    assert_eq!(
        (a.number, a.label.as_deref(), a.comment.as_deref()),
        (1, Some("WEFAX"), Some("c"))
    );
    assert_eq!(a.width_hz(), Some(2300.0));
    assert!(s.notes.is_empty() && s.dropped == 0);
}

#[test]
fn sample_to_time_clipping_and_missing_fields() {
    let d = tmp("time");
    // 1000 frames at 1000 Hz = 1 s.
    let r = open(
        &d,
        1000.0,
        1000,
        CAP(),
        json!([
            {"core:sample_start": 100, "core:sample_count": 200, "core:label": "a"},
            // No count: to the end of the data.
            {"core:sample_start": 500, "core:label": "b"},
            // Count past the end: clipped.
            {"core:sample_start": 900, "core:sample_count": 5000},
            // Wholly past the end: dropped.
            {"core:sample_start": 1000, "core:sample_count": 10},
            {"core:sample_start": 4000000000u64},
            // Zero length inside: kept as an instant.
            {"core:sample_start": 250, "core:sample_count": 0},
            // Huge count: saturates, clipped.
            {"core:sample_start": 10, "core:sample_count": u64::MAX},
        ]),
    );
    let s = r.annotation_set(None);
    let by = |n: usize| s.items().iter().find(|a| a.number == n).cloned();
    let nums: Vec<(usize, f64, f64)> = s.items().iter().map(|a| (a.number, a.t0, a.t1)).collect();
    assert_eq!(s.len(), 5, "{nums:?}");
    assert_eq!(s.dropped, 2);
    // Numbers are the 1-based positions in the file's annotations array (what the notes use).
    let (a, b, c, e, h) = (1, 2, 3, 6, 7);
    assert_eq!(by(a).map(|a| (a.t0, a.t1)), Some((0.1, 0.3)));
    assert_eq!(
        by(b).map(|a| (a.t0, a.t1)),
        Some((0.5, 1.0)),
        "no count: to the end"
    );
    assert_eq!(by(c).map(|a| (a.t0, a.t1)), Some((0.9, 1.0)), "clipped");
    assert_eq!(by(e).map(|a| (a.t0, a.t1)), Some((0.25, 0.25)));
    assert_eq!(by(h).map(|a| (a.t0, a.t1)), Some((0.01, 1.0)));
    // Without edges the band is open on both sides.
    let x = by(a).unwrap();
    assert_eq!((x.f_lo, x.f_hi), (None, None));
    assert!(
        s.items()
            .iter()
            .all(|a| a.t0 >= 0.0 && a.t1 <= 1.0 && a.t0 <= a.t1)
    );
}

#[test]
fn several_captures_use_their_own_centre() {
    let d = tmp("caps");
    let r = open(
        &d,
        1000.0,
        1000,
        json!([
            {"core:sample_start": 0, "core:frequency": 100e6},
            {"core:sample_start": 400, "core:frequency": 101e6},
            // No frequency of its own: the previous capture's carries on.
            {"core:sample_start": 800}
        ]),
        json!([
            {"core:sample_start": 10, "core:sample_count": 10,
             "core:freq_lower_edge": 100.0e6 + 100.0, "core:freq_upper_edge": 100.0e6 + 200.0},
            {"core:sample_start": 500, "core:sample_count": 10,
             "core:freq_lower_edge": 101.0e6 + 100.0, "core:freq_upper_edge": 101.0e6 + 200.0},
            {"core:sample_start": 900, "core:sample_count": 10,
             "core:freq_lower_edge": 101.0e6 - 50.0, "core:freq_upper_edge": 101.0e6 + 50.0},
        ]),
    );
    let s = r.annotation_set(None);
    let e: Vec<_> = s
        .items()
        .iter()
        .map(|a| (a.f_lo, a.f_hi, a.centre))
        .collect();
    assert_eq!(e[0], (Some(100.0), Some(200.0), Some(100e6)));
    assert_eq!(e[1], (Some(100.0), Some(200.0), Some(101e6)));
    assert_eq!(e[2], (Some(-50.0), Some(50.0), Some(101e6)));
    // An annotation before the first capture takes the first capture's centre.
    assert_eq!(r.centre_at(0), Some(100e6));
    assert_eq!(r.centre_at(399), Some(100e6));
    assert_eq!(r.centre_at(400), Some(101e6));
    assert_eq!(r.centre_at(u64::MAX), Some(101e6));
}

#[test]
fn edges_swapped_one_sided_and_without_centre() {
    let d = tmp("edges");
    let r = open(
        &d,
        1000.0,
        100,
        json!([{"core:sample_start": 0, "core:frequency": 1000.0}]),
        json!([
            {"core:sample_start": 0, "core:freq_lower_edge": 1300.0, "core:freq_upper_edge": 1100.0},
            {"core:sample_start": 1, "core:freq_lower_edge": 1100.0},
            {"core:sample_start": 2, "core:freq_upper_edge": 900.0},
        ]),
    );
    let s = r.annotation_set(None);
    let a = &s.items()[0];
    assert_eq!(
        (a.f_lo, a.f_hi, a.swapped),
        (Some(100.0), Some(300.0), true)
    );
    assert_eq!((s.items()[1].f_lo, s.items()[1].f_hi), (Some(100.0), None));
    assert_eq!((s.items()[2].f_lo, s.items()[2].f_hi), (None, Some(-100.0)));
    assert!(
        s.notes.iter().any(|n| n.contains("swapped")),
        "{:?}",
        s.notes
    );
    // No core:frequency anywhere: edges are baseband Hz, with a note.
    let r = open(
        &d,
        1000.0,
        100,
        json!([{"core:sample_start": 0}]),
        json!([{"core:sample_start": 0, "core:freq_lower_edge": 100.0, "core:freq_upper_edge": 200.0}]),
    );
    let s = r.annotation_set(None);
    assert_eq!(
        (s.items()[0].f_lo, s.items()[0].f_hi, s.items()[0].centre),
        (Some(100.0), Some(200.0), None)
    );
    assert!(
        s.notes.iter().any(|n| n.contains("no core:frequency")),
        "{:?}",
        s.notes
    );
    // No captures at all.
    let r = open(
        &d,
        1000.0,
        100,
        json!([]),
        json!([{"core:sample_start": 0}]),
    );
    assert_eq!(r.annotation_set(None).len(), 1);
}

#[test]
fn a_segment_shifts_and_clips_the_annotations() {
    let d = tmp("seg");
    let r = open(
        &d,
        1000.0,
        1000,
        CAP(),
        json!([
            {"core:sample_start": 0, "core:sample_count": 300, "core:label": "early"},
            {"core:sample_start": 400, "core:sample_count": 200, "core:label": "mid"},
            {"core:sample_start": 800, "core:sample_count": 100, "core:label": "late"},
        ]),
    );
    // Frames 350 … 850 (0.35 s … 0.85 s) become 0 … 0.5 s.
    let s = r.annotation_set(Some(Segment::new(350, 500)));
    let l: Vec<_> = s
        .items()
        .iter()
        .map(|a| {
            (
                a.label.clone().unwrap(),
                (a.t0 * 1e6).round() / 1e6,
                (a.t1 * 1e6).round() / 1e6,
            )
        })
        .collect();
    assert_eq!(
        l,
        vec![
            ("mid".to_string(), 0.05, 0.25),
            ("late".to_string(), 0.45, 0.5)
        ]
    );
    assert_eq!(s.dropped, 1);
    // An empty or out-of-range segment holds none.
    assert!(r.annotation_set(Some(Segment::new(5000, 10))).is_empty());
}

#[test]
fn labels_get_one_colour_each() {
    let d = tmp("col");
    let r = open(
        &d,
        1000.0,
        100,
        CAP(),
        json!([
            {"core:sample_start": 0, "core:label": "a"},
            {"core:sample_start": 1, "core:label": "b"},
            {"core:sample_start": 2, "core:label": "a"},
            {"core:sample_start": 3, "core:comment": "only a comment"},
            {"core:sample_start": 4},
        ]),
    );
    let c: Vec<u8> = r
        .annotation_set(None)
        .items()
        .iter()
        .map(|a| a.colour)
        .collect();
    assert_eq!(c, vec![0, 1, 0, 2, 3]);
    // More labels than palette entries wrap around.
    let many: Vec<Value> = (0..20)
        .map(|i| json!({"core:sample_start": i, "core:label": format!("l{i}")}))
        .collect();
    let r = open(&d, 1000.0, 100, CAP(), Value::Array(many));
    let s = r.annotation_set(None);
    assert!(
        s.items()
            .iter()
            .all(|a| (a.colour as usize) < sa_core::PALETTE_LEN)
    );
}

/// Hostile metadata: extreme positions, counts, edges and centres, 100 000 annotations. Never
/// a panic, every placed value finite and inside the document, quick.
#[test]
fn hostile_metadata_never_panics() {
    let d = tmp("evil");
    let inf = 1e308;
    let anns = json!([
        {"core:sample_start": u64::MAX, "core:sample_count": u64::MAX},
        {"core:sample_start": 0, "core:sample_count": u64::MAX, "core:freq_lower_edge": -inf, "core:freq_upper_edge": inf},
        {"core:sample_start": 5, "core:freq_lower_edge": inf, "core:freq_upper_edge": -inf},
        {"core:sample_start": 5, "core:freq_lower_edge": 4.9e-324, "core:freq_upper_edge": 4.9e-324},
        {"core:sample_start": 7, "core:sample_count": 0, "core:label": "x\u{0}\n\"ü"},
        {"core:sample_start": 9007199254740993u64, "core:sample_count": 1},
    ]);
    for centre in [json!(1e308), json!(-1e308), json!(0.0), json!(null)] {
        let r = open(
            &d,
            1e-300,
            10,
            json!([{"core:sample_start": 0, "core:frequency": centre}]),
            anns.clone(),
        );
        for w in [
            None,
            Some(Segment::new(0, 0)),
            Some(Segment::new(3, u64::MAX)),
            Some(Segment::new(u64::MAX, 1)),
        ] {
            let s = r.annotation_set(w);
            for a in s.items() {
                assert!(a.t0.is_finite() && a.t1.is_finite() && 0.0 <= a.t0 && a.t0 <= a.t1);
                assert!(a.f_lo.is_none_or(|f| !f.is_nan()) && a.f_hi.is_none_or(|f| !f.is_nan()));
            }
            // Queries on any span, derivations by any amount.
            let _ = s.overlapping(f64::NEG_INFINITY, f64::INFINITY).count();
            let _ = s.derive(1e300, 1.0, f64::MAX);
            let _ = s.derive(-1e300, f64::MAX, -f64::MAX);
        }
    }
    let many: Vec<Value> = (0..100_000u64)
        .map(|i| json!({"core:sample_start": (i * 7919) % 20, "core:sample_count": 1 + i % 5,
                        "core:freq_lower_edge": (i % 100) as f64, "core:freq_upper_edge": (i % 100) as f64 + 10.0,
                        "core:label": format!("l{}", i % 50)}))
        .collect();
    let r = open(&d, 1000.0, 20, CAP(), Value::Array(many));
    let t = std::time::Instant::now();
    let s = r.annotation_set(None);
    assert_eq!(s.len(), 100_000);
    assert!(t.elapsed().as_secs_f64() < 5.0, "{:?}", t.elapsed());
    assert!(s.overlapping(0.0, 0.001).count() > 0);
}

/// The Info text gives the band relative to the centre and its width.
#[test]
fn annotation_text_has_band_and_width() {
    let d = tmp("txt");
    let r = open(
        &d,
        12800.0,
        100,
        CAP(),
        json!([{"core:sample_start": 0, "core:sample_count": 100, "core:freq_lower_edge": 11086750.0,
                "core:freq_upper_edge": 11089050.0, "core:label": "WEFAX"}]),
    );
    let t = r.annotation_text(&r.meta.annotations[0]);
    assert!(
        t.contains("250 … 2550 Hz from the centre (width 2300 Hz)"),
        "{t}"
    );
}

/// Real (`r…`) recordings: edges are Hz from the capture's centre as for I/Q; a centre of 0
/// uses them as given; a non-zero centre adds a note.
#[test]
fn real_data_annotations() {
    let d = tmp("real");
    let write = |centre: Value| {
        let meta = json!({
            "global": {"core:datatype": "rf32_le", "core:sample_rate": 8000.0, "core:version": "1.2.0"},
            "captures": [{"core:sample_start": 0, "core:frequency": centre}],
            "annotations": [{"core:sample_start": 0, "core:sample_count": 100,
                             "core:freq_lower_edge": 1000.0, "core:freq_upper_edge": 2000.0}],
        });
        std::fs::write(d.join("r.sigmf-meta"), meta.to_string()).unwrap();
        std::fs::write(d.join("r.sigmf-data"), vec![0u8; 400]).unwrap();
        Recording::open(&d.join("r.sigmf-meta"), 0)
            .unwrap()
            .annotation_set(None)
    };
    let s = write(json!(0.0));
    assert_eq!(
        (s.items()[0].f_lo, s.items()[0].f_hi),
        (Some(1000.0), Some(2000.0))
    );
    assert!(s.notes.is_empty(), "{:?}", s.notes);
    let s = write(json!(500.0));
    assert_eq!(
        (s.items()[0].f_lo, s.items()[0].f_hi),
        (Some(500.0), Some(1500.0))
    );
    assert!(s.notes.iter().any(|n| n.contains("real")), "{:?}", s.notes);
}

/// A value beyond the u64 range is saturated with a note (the annotation then lies past the end
/// of the data and is dropped later), never silently.
#[test]
fn huge_positions_are_noted() {
    let d = tmp("huge");
    for (start, count) in [(json!(1e308), json!(5)), (json!(10), json!(1e308))] {
        let mut o = serde_json::Map::new();
        o.insert("core:sample_start".into(), start);
        o.insert("core:sample_count".into(), count);
        let r = open(&d, 1000.0, 1000, CAP(), json!([Value::Object(o)]));
        assert!(
            r.meta.notes.iter().any(|n| n.contains("saturated")),
            "{:?}",
            r.meta.notes
        );
    }
}

/// Annotation positions are repaired, not rejected: the span and the note of every rule.
#[test]
fn lenient_positions() {
    let d = tmp("lenient");
    let span = |anns: Value| {
        let r = open(&d, 1000.0, 1000, CAP(), anns);
        let v: Vec<(u64, Option<u64>)> = r
            .meta
            .annotations
            .iter()
            .map(|a| (a.sample_start, a.sample_count))
            .collect();
        (v, r.meta.notes.clone())
    };
    let one = |start: Value, count: Value| {
        let mut o = serde_json::Map::new();
        o.insert("core:sample_start".into(), start);
        if !count.is_null() {
            o.insert("core:sample_count".into(), count);
        }
        span(json!([Value::Object(o)]))
    };
    let has = |n: &[String], t: &str| {
        n.iter()
            .any(|x| x.starts_with("annotation 1: ") && x.contains(t))
    };
    // Fractional start: floored. Fractional count: rounded up to cover, at least 1.
    let (v, n) = one(json!(10.7), json!(5));
    assert_eq!(v, vec![(10, Some(6))], "{n:?}"); // 10.7 … 15.7 → 10 … 16
    assert!(has(&n, "rounded"), "{n:?}");
    let (v, n) = one(json!(10), json!(2.2));
    assert_eq!(v, vec![(10, Some(3))]);
    assert!(has(&n, "fractional"), "{n:?}");
    let (v, _) = one(json!(10), json!(0.25));
    assert_eq!(v, vec![(10, Some(1))], "positive count is at least 1");
    let (v, _) = one(json!(10), json!(0.0));
    assert_eq!(v, vec![(10, Some(0))], "zero stays zero");
    // Negative start: clamped to 0, the count shortened; wholly before 0: dropped.
    let (v, n) = one(json!(-10), json!(30));
    assert_eq!(v, vec![(0, Some(20))]);
    assert!(has(&n, "negative core:sample_start clamped to 0"), "{n:?}");
    let (v, n) = one(json!(-10), Value::Null);
    assert_eq!(v, vec![(0, None)], "no count: to the end");
    assert!(has(&n, "clamped"));
    let (v, n) = one(json!(-10), json!(10));
    assert!(v.is_empty() && has(&n, "dropped"), "{v:?} {n:?}");
    let (v, _) = one(json!(-1.5), json!(1));
    assert!(v.is_empty());
    // Negative or non-numeric count: missing (to the end).
    for bad in [
        json!(-5),
        json!(-1e308),
        json!("12"),
        json!(true),
        json!([1]),
        json!({}),
    ] {
        let (v, n) = one(json!(100), bad.clone());
        assert_eq!(v, vec![(100, None)], "{bad}");
        assert!(has(&n, "taken as missing"), "{bad}: {n:?}");
    }
    // Start not a number: dropped.
    for bad in [
        json!("NaN"),
        json!("-inf"),
        json!("5"),
        json!(true),
        json!([]),
        json!({"a": 1}),
    ] {
        let (v, n) = one(bad.clone(), Value::Null);
        assert!(v.is_empty(), "{bad}");
        assert!(has(&n, "not a number"), "{bad}: {n:?}");
    }
    // Hostile numbers: saturate, never fail.
    let (v, _) = one(json!(1e308), json!(1));
    assert_eq!(v, vec![(u64::MAX, Some(1))]);
    let (v, n) = one(json!(-1e308), Value::Null);
    assert_eq!(v, vec![(0, None)], "{n:?}");
    let (v, _) = one(json!(-1e308), json!(1.5e308));
    assert_eq!(v, vec![(0, Some(u64::MAX))]);
    let (v, _) = one(json!(-1e308), json!(1e308));
    assert!(v.is_empty(), "ends exactly at sample 0");
    let (v, _) = one(json!(u64::MAX), json!(u64::MAX));
    assert_eq!(v, vec![(u64::MAX, Some(u64::MAX))]);
    let (v, _) = one(json!(0), json!(1e308));
    assert_eq!(v, vec![(0, Some(u64::MAX))]);
    // Exact integers (also 1000.0) are untouched and make no note.
    let (v, n) = one(json!(1000.0), json!(5));
    assert_eq!(v, vec![(1000, Some(5))]);
    assert!(n.is_empty(), "{n:?}");
    // The repaired annotations place sensibly; one past the end is dropped by the set.
    let r = open(
        &d,
        1000.0,
        1000,
        CAP(),
        json!([{"core:sample_start": -100, "core:sample_count": 300},
               {"core:sample_start": 2000.5, "core:sample_count": 3.5},
               {"core:sample_start": 900.5, "core:sample_count": "x"}]),
    );
    let s = r.annotation_set(None);
    let t: Vec<_> = s.items().iter().map(|a| (a.t0, a.t1)).collect();
    assert_eq!(t, vec![(0.0, 0.2), (0.9, 1.0)]);
    assert_eq!(s.dropped, 1);
    // Many bad ones make a few notes, not a note each.
    let many: Vec<Value> = (0..5000)
        .map(|_| json!({"core:sample_start": -1, "core:sample_count": 5}))
        .collect();
    let (v, n) = span(Value::Array(many));
    assert_eq!(v.len(), 5000);
    assert!(
        n.len() <= 25 && n.iter().any(|x| x.contains("more")),
        "{}",
        n.len()
    );
    // Errors elsewhere stay errors: an annotation that is not an object, a bad edge.
    let meta = json!({"global": {"core:datatype": "cf32_le", "core:sample_rate": 1.0},
                      "captures": [], "annotations": [{"core:freq_lower_edge": "x"}]});
    std::fs::write(d.join("e.sigmf-meta"), meta.to_string()).unwrap();
    std::fs::write(d.join("e.sigmf-data"), [0u8; 8]).unwrap();
    assert!(Recording::open(&d.join("e.sigmf-meta"), 0).is_err());
}

/// The notes are in the Info lines of the recording.
#[test]
fn position_notes_are_in_the_info() {
    let d = tmp("infonote");
    let r = open(
        &d,
        1000.0,
        100,
        CAP(),
        json!([{"core:sample_start": 1}, {"core:sample_start": -4, "core:sample_count": 9}]),
    );
    let info = r.info_lines(10);
    assert!(
        info.iter()
            .any(|(k, v)| k == "Note"
                && v == "annotation 2: negative core:sample_start clamped to 0"),
        "{info:?}"
    );
}

/// An annotation with frequency edges only (no start, no count): the whole recording in time.
/// Also an explicit `null` start and count. No position note is made for it.
#[test]
fn frequency_only_annotation_spans_the_whole_file() {
    let d = tmp("freqonly");
    let r = open(
        &d,
        1000.0,
        500,
        CAP(),
        json!([{"core:freq_lower_edge": 11086600.0, "core:freq_upper_edge": 11086900.0,
                "core:label": "f-only"},
               {"core:sample_start": null, "core:sample_count": null,
                "core:freq_lower_edge": 11086400.0, "core:freq_upper_edge": 11086450.0}]),
    );
    assert_eq!(
        r.meta
            .annotations
            .iter()
            .map(|a| (a.sample_start, a.sample_count))
            .collect::<Vec<_>>(),
        vec![(0, None), (0, None)]
    );
    assert!(
        r.meta.notes.iter().all(|n| !n.starts_with("annotation ")),
        "{:?}",
        r.meta.notes
    );
    let s = r.annotation_set(None);
    assert_eq!((s.len(), s.dropped), (2, 0));
    for a in s.items() {
        assert_eq!((a.t0, a.t1), (0.0, 0.5), "{a:?}");
    }
    let f: Vec<_> = s.items().iter().map(|a| (a.f_lo, a.f_hi)).collect();
    assert!(f.contains(&(Some(100.0), Some(400.0))), "{f:?}");
    assert!(f.contains(&(Some(-100.0), Some(-50.0))), "{f:?}");
    // In a window of the file the span is the window.
    let w = r.annotation_set(Some(Segment::new(100, 200)));
    assert_eq!(w.len(), 2);
    assert!(w.items().iter().all(|a| (a.t0, a.t1) == (0.0, 0.2)));
}

/// A start inside the file with a count that runs past the end (also a repaired fractional
/// one and a saturated one): kept, clipped to the end of the data, not dropped.
#[test]
fn count_past_the_end_is_clipped_not_dropped() {
    let d = tmp("pastend");
    let r = open(
        &d,
        1000.0,
        1000,
        CAP(),
        json!([{"core:sample_start": 900, "core:sample_count": 500},
               {"core:sample_start": 999, "core:sample_count": 1e308},
               {"core:sample_start": 950.5, "core:sample_count": 100.2},
               {"core:sample_start": 999, "core:sample_count": 1},
               {"core:sample_start": 100, "core:sample_count": u64::MAX}]),
    );
    let s = r.annotation_set(None);
    assert_eq!(s.dropped, 0, "{:?}", s.items());
    let t: Vec<_> = s.items().iter().map(|a| (a.t0, a.t1)).collect();
    assert_eq!(t.len(), 5);
    for (t0, t1) in &t {
        assert!(*t1 <= 1.0 && t0 < t1, "{t:?}");
    }
    assert!(t.contains(&(0.9, 1.0)));
    assert!(t.contains(&(0.999, 1.0)));
    assert!(t.contains(&(0.95, 1.0)));
    assert!(t.contains(&(0.1, 1.0)));
    // The same through a window: clipped to its end, times from its start.
    let w = r.annotation_set(Some(Segment::new(950, 50)));
    assert_eq!(w.dropped, 0, "{:?}", w.items());
    let t: Vec<_> = w.items().iter().map(|a| (a.t0, a.t1)).collect();
    assert_eq!(t.len(), 5);
    assert!(
        t.iter()
            .all(|x| x.0 >= 0.0 && x.1 <= 0.05 + 1e-12 && x.0 < x.1),
        "{t:?}"
    );
    assert!(t.contains(&(0.0, 0.05)), "{t:?}");
    // A window ending at 100: an annotation that begins at or after its end is dropped.
    let w = r.annotation_set(Some(Segment::new(0, 100)));
    assert_eq!((w.len(), w.dropped), (0, 5), "{:?}", w.items());
}

/// Thousands of annotations with every kind of violation: opens, does not panic or take long,
/// the fix notes are capped (20 + one summary), the summary count is exact, and the set built
/// from them stays consistent.
#[test]
fn thousands_of_violations_are_capped_and_cheap() {
    let d = tmp("thousands");
    let n = 30_000usize;
    let kinds = 6;
    let anns: Vec<Value> = (0..n)
        .map(|i| match i % kinds {
            0 => json!({"core:sample_start": -5.5, "core:sample_count": 50}),
            1 => json!({"core:sample_start": 10.5, "core:sample_count": 2.5}),
            2 => json!({"core:sample_start": 7, "core:sample_count": -3}),
            3 => json!({"core:sample_start": "x", "core:sample_count": 3}),
            4 => json!({"core:sample_start": 1e308, "core:sample_count": 1e308}),
            _ => json!({"core:sample_start": 20, "core:sample_count": "bad"}),
        })
        .collect();
    let t0 = std::time::Instant::now();
    let r = open(&d, 1000.0, 1000, CAP(), Value::Array(anns));
    let s = r.annotation_set(None);
    let info = r.info_lines(10);
    let took = t0.elapsed();
    assert!(took.as_secs() < 20, "took {took:?}");
    // One in six (start not a number) is dropped at parse time.
    assert_eq!(r.meta.annotations.len(), n - n / kinds);
    let ann_notes: Vec<&String> = r
        .meta
        .notes
        .iter()
        .filter(|x| x.starts_with("annotation ") || x.starts_with("… and "))
        .collect();
    assert_eq!(ann_notes.len(), 21, "{ann_notes:?}");
    // Fixes per annotation: kind 0, 2, 3, 4, 5 one each, kind 1 two (start and span): the
    // summary counts fixes (not annotations), 20 listed, the rest counted.
    let more: usize = ann_notes
        .last()
        .unwrap()
        .trim_start_matches("… and ")
        .split(' ')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(more, n / kinds * 7 - 20, "{ann_notes:?}");
    // The first notes are in file order and name the 1-based position in the file.
    assert!(
        ann_notes[0].starts_with("annotation 1: "),
        "{}",
        ann_notes[0]
    );
    assert!(
        ann_notes[4].starts_with("annotation 4: "),
        "{}",
        ann_notes[4]
    );
    // Info carries the same, bounded.
    let in_info = info
        .iter()
        .filter(|(k, v)| k == "Note" && (v.starts_with("annotation ") || v.starts_with("… and ")))
        .count();
    assert_eq!(in_info, 21);
    // The set: the one starting at 1e308 (saturated) is dropped (past the end); the others are
    // in the file and inside the data.
    assert_eq!(s.dropped, n / kinds, "{}", s.dropped);
    assert_eq!(s.len(), n - 2 * (n / kinds));
    for a in s.items() {
        assert!(a.t0 >= 0.0 && a.t0 <= a.t1 && a.t1 <= 1.0, "{a:?}");
    }
}

/// The number of an annotation in the plot / `sa info` is its position in the file, the one
/// the fix notes name, also when earlier ones were dropped or the list is not sorted.
#[test]
fn note_numbers_match_the_annotation_numbers() {
    let d = tmp("numbers");
    let r = open(
        &d,
        1000.0,
        1000,
        CAP(),
        json!([{"core:sample_start": "bad"},
               {"core:sample_start": 500, "core:sample_count": 10, "core:label": "late"},
               {"core:sample_start": 5.5, "core:sample_count": 10, "core:label": "early"}]),
    );
    let note = r
        .meta
        .notes
        .iter()
        .find(|n| n.contains("fractional"))
        .expect("a fractional note")
        .clone();
    assert!(note.starts_with("annotation 3: "), "{note}");
    let s = r.annotation_set(None);
    let early = s
        .items()
        .iter()
        .find(|a| a.label.as_deref() == Some("early"))
        .unwrap();
    assert_eq!(
        early.number,
        3,
        "the note says annotation 3: {:?}",
        s.items()
    );
}
