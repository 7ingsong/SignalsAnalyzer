//! V-15 tester suite (history): the V markers' sub-sample refinements ride with the marker
//! steps (no step of their own), and coalescing compares the VMW row markers.

use super::*;

fn st(a: usize, b: usize) -> DocState {
    DocState {
        selection: Selection::default().with_time(a, b),
        wave_h: [None, None],
        wave_h_fixed: None,
        sono: None,
        vmw_rows: None,
        wave_refined: (Some(0), Vec::new()),
    }
}

fn with_ref(mut s: DocState, r: Vec<(usize, f64)>) -> DocState {
    s.wave_refined.1 = r;
    s
}

fn edit_states(e: &UndoEntry) -> (&DocState, &DocState) {
    match e {
        UndoEntry::Edit { before, after, .. } => (before, after),
        e => panic!("not an edit: {e:?}"),
    }
}

/// A VMW snap: the marker moves (a step) and its fraction is set on the same frame; Undo
/// gives the state without the fraction, Redo the one with it (the step's `after`).
#[test]
fn v15t_snap_step_holds_the_refinement() {
    let mut h = History::default();
    let d = DocId(3);
    h.track(d, st(800, 1000), "a", 0.0);
    let snapped = with_ref(st(800, 1062), vec![(1062, -0.27)]);
    assert!(h.track(d, snapped.clone(), "a", 1.0));
    let e = h.pop_undo().expect("a step");
    let (b, a) = edit_states(&e);
    assert_eq!(b.wave_refined.1, vec![]);
    assert_eq!(*a, snapped, "Redo restores the fraction");
}

/// The fraction set a frame after the marker moved (separate tracks): no extra step, the
/// last step's `after` takes it (Redo brings it back); a later fraction-only change of
/// another window does not touch this step.
#[test]
fn v15t_refinement_after_the_move_joins_the_step() {
    let mut h = History::default();
    let d = DocId(3);
    h.track(d, st(800, 1000), "a", 0.0);
    assert!(h.track(d, st(800, 1062), "a", 1.0));
    let snapped = with_ref(st(800, 1062), vec![(1062, -0.27)]);
    assert!(
        !h.track(d, snapped.clone(), "a", 1.05),
        "not a step of its own"
    );
    assert_eq!(h.depth(), (1, 0));
    // Another window's refinement change.
    let other = DocId(4);
    h.track(other, st(1, 2), "b", 1.1);
    h.track(other, with_ref(st(1, 2), vec![(2, 0.1)]), "b", 1.2);
    let e = h.pop_undo().unwrap();
    assert_eq!(*edit_states(&e).1, snapped);
}

/// A refinement-only change while the last step is of another state (`after` ≠ committed):
/// the step is left alone (no rewrite of history), only the committed state takes it.
#[test]
fn v15t_refinement_only_change_never_rewrites_an_older_step() {
    let mut h = History::default();
    let d = DocId(3);
    h.track(d, st(800, 1000), "a", 0.0);
    assert!(h.track(d, st(800, 1062), "a", 1.0));
    let e = h.pop_undo().unwrap();
    // Undo wrote `before` back.
    h.set_committed(d, st(800, 1000));
    h.push_redo(e);
    assert!(!h.track(d, with_ref(st(800, 1000), vec![(1000, 0.4)]), "a", 9.0));
    assert_eq!(h.depth(), (0, 1), "no step, Redo kept");
}

/// Coalescing (one drag in several tracks): the V markers back at the start but the row
/// markers moved: one step; back at the start with only a different fraction: no step.
#[test]
fn v15t_coalescing_compares_rows_not_refinements() {
    let d = DocId(1);
    let mut h = History::default();
    h.track(d, st(10, 50), "a", 0.0);
    assert!(h.track(d, st(10, 60), "a", 1.0));
    let mut back = with_ref(st(10, 50), vec![(50, 0.3)]);
    back.vmw_rows = Some((0.5, 1.5));
    h.track(d, back.clone(), "a", 1.1);
    assert_eq!(h.depth(), (1, 0));
    let e = h.pop_undo().unwrap();
    assert_eq!(*edit_states(&e).1, back);

    let mut h = History::default();
    h.track(d, st(10, 50), "a", 0.0);
    assert!(h.track(d, st(10, 60), "a", 1.0));
    h.track(d, with_ref(st(10, 50), vec![(50, 0.3)]), "a", 1.1);
    assert_eq!(h.depth(), (0, 0), "back at the start: nothing to undo");
    // Row markers alone (no V move) are a step too.
    let mut rows = with_ref(st(10, 50), vec![(50, 0.3)]);
    rows.vmw_rows = Some((0.5, 1.5));
    assert!(h.track(d, rows, "a", 5.0));
}

/// The curve key is part of the state: the same list under another key is a change (the
/// committed state follows it, no step).
#[test]
fn v15t_curve_key_change_is_tracked_without_a_step() {
    let d = DocId(1);
    let mut h = History::default();
    h.track(d, with_ref(st(10, 50), vec![(50, 0.3)]), "a", 0.0);
    assert!(h.track(d, st(10, 60), "a", 1.0));
    let mut s = st(10, 60);
    s.wave_refined = (Some(1), Vec::new());
    assert!(!h.track(d, s.clone(), "a", 1.1));
    let e = h.pop_undo().unwrap();
    let (b, a) = edit_states(&e);
    assert_eq!(b.wave_refined, (Some(0), vec![(50, 0.3)]));
    assert_eq!(a.wave_refined, (Some(1), Vec::new()));
}
