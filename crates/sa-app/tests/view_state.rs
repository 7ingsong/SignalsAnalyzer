//! View state of the sonogram window (S-5 Fmin/Fmax, S-7 navigation, S-8 zoom, T-1 zoom to
//! H band / back / reset): invariants under random operation sequences, history, and
//! non-finite inputs. `sa-app` is a binary crate, so the module is included by path.
#![allow(clippy::type_complexity)]

#[allow(dead_code, missing_debug_implementations)]
#[path = "../src/view_state.rs"]
mod view_state;

use sa_core::Selection;
use view_state::{Range, ViewState};

const OVERSCROLL: f64 = 0.25;

fn check_invariants(v: &ViewState, sr: f64, ctx: &str) {
    let r = v.r;
    let d = v.duration();
    let (flo, fhi) = v.full_freq();
    let eps = 1e-9 * d.max(1.0);
    for x in [r.t0, r.t1, r.f_lo, r.f_hi] {
        assert!(x.is_finite(), "{ctx}: non-finite range {r:?}");
    }
    let span = r.t1 - r.t0;
    assert!(span >= 16.0 / sr - eps, "{ctx}: span {span} below minimum");
    assert!(
        span <= 1.5 * d + eps,
        "{ctx}: span {span} above 1.5 × duration"
    );
    let over = OVERSCROLL * span.min(d);
    if span <= d + 2.0 * over {
        assert!(r.t0 >= -over - eps, "{ctx}: t0 {} past overscroll", r.t0);
        assert!(r.t1 <= d + over + eps, "{ctx}: t1 {} past overscroll", r.t1);
    }
    let fe = (fhi - flo) * 1e-9;
    assert!(
        r.f_lo >= flo - fe && r.f_hi <= fhi + fe,
        "{ctx}: f {r:?} outside {flo}..{fhi}"
    );
    assert!(
        r.f_hi - r.f_lo >= (fhi - flo) / 32768.0 - fe,
        "{ctx}: f span too small {r:?}"
    );
}

#[test]
fn random_operation_sequences_keep_invariants() {
    let mut s = 0x1234_5678_9abc_def1u64;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    for (dur, sr, full) in [
        (10.0, 8000.0, (0.0, 4000.0)),
        (600.0, 48_000.0, (0.0, 24_000.0)),
        (0.5, 100e6, (-50e6, 50e6)),
        (3.0 * 3600.0, 8000.0, (-4000.0, 4000.0)),
        (0.0001, 8000.0, (0.0, 4000.0)),
    ] {
        let mut v = ViewState::new(dur, sr, full);
        check_invariants(&v, sr, "new");
        for i in 0..5000 {
            let op = (rnd() * 9.0) as u32;
            let t = (rnd() * 1.6 - 0.3) * v.duration();
            let f = full.0 + rnd() * (full.1 - full.0);
            let factor = 10f64.powf(rnd() * 4.0 - 2.0);
            match op {
                0 => v.zoom_time(factor, t),
                1 => v.zoom_freq(factor, f),
                2 => v.pan_time((rnd() - 0.5) * 3.0 * v.span_t()),
                3 => v.set_t0(t),
                4 => v.set_freq(f, full.0 + rnd() * (full.1 - full.0)),
                5 => {
                    let a = (rnd() * dur * sr) as usize;
                    let b = (rnd() * dur * sr) as usize;
                    let sel = Selection::default()
                        .with_time(a, b)
                        .with_freq(f, f + rnd() * 1000.0);
                    v.zoom_to_selection(&sel, sr);
                }
                6 => v.back(),
                7 => v.reset(),
                _ => v.push_history(),
            }
            check_invariants(&v, sr, &format!("dur {dur} op {op} step {i}"));
        }
    }
}

#[test]
fn zoom_keeps_anchor_in_place() {
    let mut v = ViewState::new(100.0, 8000.0, (0.0, 4000.0));
    v.zoom_time(4.0, 50.0);
    for (factor, anchor) in [(2.0, 51.0), (1.5, 40.0), (0.8, 45.0), (3.0, 44.4)] {
        let a = (anchor - v.r.t0) / v.span_t();
        v.zoom_time(factor, anchor);
        let a2 = (anchor - v.r.t0) / v.span_t();
        assert!((a - a2).abs() < 1e-9, "anchor moved {a} → {a2}");
    }
    let mut v = ViewState::new(100.0, 8000.0, (0.0, 4000.0));
    v.zoom_freq(2.0, 1000.0);
    let a = (1700.0 - v.r.f_lo) / (v.r.f_hi - v.r.f_lo);
    v.zoom_freq(1.7, 1700.0);
    let a2 = (1700.0 - v.r.f_lo) / (v.r.f_hi - v.r.f_lo);
    assert!((a - a2).abs() < 1e-9);
    // Zooming in and out by the same factor returns to the same range (no clamping involved).
    let before = v.r;
    v.zoom_time(3.0, 37.0);
    v.zoom_time(1.0 / 3.0, 37.0);
    assert!((v.r.t0 - before.t0).abs() < 1e-9 && (v.r.t1 - before.t1).abs() < 1e-9);
}

#[test]
fn history_is_lifo_and_bounded() {
    let mut v = ViewState::new(100.0, 8000.0, (0.0, 4000.0));
    let mut expect: Vec<Range> = Vec::new();
    for k in 0..10 {
        expect.push(v.r);
        let sel = Selection::default().with_freq(100.0 + k as f64 * 10.0, 2000.0);
        assert!(v.zoom_to_selection(&sel, 8000.0));
    }
    while let Some(r) = expect.pop() {
        assert!(v.can_go_back());
        v.back();
        assert_eq!(v.r, r);
    }
    assert!(!v.can_go_back());
    let r = v.r;
    v.back(); // no-op on empty history
    assert_eq!(v.r, r);
    // Bounded at 64 entries.
    for k in 0..200 {
        v.set_freq(10.0 + k as f64, 3000.0);
    }
    let mut n = 0;
    while v.can_go_back() {
        v.back();
        n += 1;
    }
    assert_eq!(n, 64);
    // Duplicate pushes are collapsed.
    let mut v = ViewState::new(10.0, 8000.0, (0.0, 4000.0));
    v.push_history();
    v.push_history();
    v.reset();
    v.back();
    assert!(!v.can_go_back());
}

#[test]
fn zoom_to_selection_edge_cases() {
    let sr = 8000.0;
    let mut v = ViewState::new(10.0, sr, (0.0, 4000.0));
    // Zero-width markers do nothing.
    let sel = Selection::default()
        .with_time(100, 100)
        .with_freq(500.0, 500.0);
    assert!(!v.zoom_to_selection(&sel, sr));
    assert!(!v.can_go_back());
    // Markers outside the signal are clamped.
    let sel = Selection::default().with_freq(-1000.0, 9000.0);
    assert!(v.zoom_to_selection(&sel, sr));
    assert_eq!((v.r.f_lo, v.r.f_hi), (0.0, 4000.0));
    // V markers shorter than the minimum span are widened to it.
    let sel = Selection::default().with_time(8000, 8001);
    assert!(v.zoom_to_selection(&sel, sr));
    assert!((v.span_t() - 16.0 / sr).abs() < 1e-12);
    assert!(v.r.t0 <= 1.0 && v.r.t1 >= 1.0 + 1.0 / sr);
    // V markers touching the end of the file.
    let sel = Selection::default().with_time(70_000, 80_000);
    assert!(v.zoom_to_selection(&sel, sr));
    assert!((v.r.t1 - 10.0).abs() < 1e-12);
    // Invalid sample rate: time markers ignored.
    let mut v = ViewState::new(10.0, sr, (0.0, 4000.0));
    assert!(!v.zoom_to_selection(&Selection::default().with_time(0, 100), 0.0));
}

/// Conversions used by the widget: samples ↔ seconds ↔ screen fraction, Hz ↔ fraction.
#[test]
fn conversions_round_trip() {
    for sr in [8000.0, 44_100.0, 96_000.0, 2.4e6, 100e6] {
        for s in [0usize, 1, 12_345, 48_000_000] {
            let t = s as f64 / sr;
            assert_eq!((t * sr).round() as usize, s, "sr {sr} s {s}");
        }
        let mut v = ViewState::new(60.0, sr, (-sr / 2.0, sr / 2.0));
        v.zoom_time(7.0, 13.0);
        v.zoom_freq(5.0, sr / 7.0);
        for x in [0.0, 0.25, 0.5, 0.999] {
            let t = v.r.t0 + x * v.span_t();
            let back = (t - v.r.t0) / v.span_t();
            assert!((back - x).abs() < 1e-12);
            let f = v.r.f_lo + x * (v.r.f_hi - v.r.f_lo);
            assert!(((f - v.r.f_lo) / (v.r.f_hi - v.r.f_lo) - x).abs() < 1e-12);
        }
    }
}

/// Non-finite inputs (e.g. a degenerate pointer delta) must not poison the view.
#[test]
fn non_finite_inputs_are_ignored() {
    let sr = 8000.0;
    let ops: [(&str, fn(&mut ViewState)); 8] = [
        ("pan_time(NaN)", |v| v.pan_time(f64::NAN)),
        ("pan_time(inf)", |v| v.pan_time(f64::INFINITY)),
        ("set_t0(NaN)", |v| v.set_t0(f64::NAN)),
        ("set_t0(-inf)", |v| v.set_t0(f64::NEG_INFINITY)),
        ("zoom_time(2, NaN)", |v| v.zoom_time(2.0, f64::NAN)),
        ("zoom_freq(2, NaN)", |v| v.zoom_freq(2.0, f64::NAN)),
        ("zoom_time(inf, 1)", |v| v.zoom_time(f64::INFINITY, 1.0)),
        ("set_freq(NaN, 1)", |v| v.set_freq(f64::NAN, 1.0)),
    ];
    let mut bad = Vec::new();
    for (name, op) in ops {
        let res = std::panic::catch_unwind(|| {
            let mut v = ViewState::new(10.0, sr, (0.0, 4000.0));
            v.zoom_time(4.0, 5.0);
            op(&mut v);
            v.r
        });
        match res {
            Err(e) => {
                let msg = e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                bad.push(format!("{name} → PANIC: {msg}"));
            }
            Ok(r) if ![r.t0, r.t1, r.f_lo, r.f_hi].iter().all(|x| x.is_finite()) => {
                bad.push(format!("{name} → {r:?}"));
            }
            Ok(_) => {}
        }
    }
    assert!(bad.is_empty(), "view poisoned by: {bad:#?}");
}
