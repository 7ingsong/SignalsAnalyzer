//! Tester's golden tests of S-9 (Bipolar blue–red palette) in `sa-render`, measured with an
//! independent sRGB8 → CIELAB (D65) conversion (not the production code's):
//!
//! * the middle (entries 127 / 128) is the darkest, a near-neutral dark grey at L* 10 that is
//!   not the black background;
//! * both ends at L* 64, entries `i` and `255 − i` equally light;
//! * L* rises monotonically from the middle outward, linearly in the distance;
//! * hue 285° on the blue half, 35° on the red half (wherever there is chroma to have a hue);
//! * chroma is the target `130·u` unless the gamut clips it, and then the colour sits on the
//!   sRGB gamut boundary (a channel at 0 or 255);
//! * the LUT cache: the same `&'static` table on every call and from every thread, equal to
//!   `lut()` and to the GPU texture row;
//! * `bipolar_drag` over long frame sequences: Top / Bottom symmetric about the press centre
//!   after every frame, path-independent (only the press and the last position count), Both a
//!   plain shift; a release frame (no new movement) keeps the result.

use sa_render::colormap::{LUT_SIZE, LevelHandle, all_luts, bipolar_drag};
use sa_render::{BACKGROUND, Palette};

/// sRGB8 → CIELAB (D65): `(L*, a*, b*)`.
fn lab(c: [u8; 4]) -> (f64, f64, f64) {
    let lin = |v: u8| {
        let v = f64::from(v) / 255.0;
        if v <= 0.040_45 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let (r, g, b) = (lin(c[0]), lin(c[1]), lin(c[2]));
    let x = 0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175 * b;
    let z = 0.019_333_9 * r + 0.119_192 * g + 0.950_304_1 * b;
    let f = |t: f64| {
        const E: f64 = 216.0 / 24389.0;
        const K: f64 = 24389.0 / 27.0;
        if t > E {
            t.cbrt()
        } else {
            (K * t + 16.0) / 116.0
        }
    };
    let (fx, fy, fz) = (f(x / 0.950_47), f(y), f(z / 1.088_83));
    (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

fn chroma_hue(c: [u8; 4]) -> (f64, f64) {
    let (_, a, b) = lab(c);
    (a.hypot(b), b.atan2(a).to_degrees().rem_euclid(360.0))
}

fn hue_diff(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(360.0);
    d.min(360.0 - d)
}

/// The distance of entry `i` from the middle, `u ∈ [0, 1]`.
fn u_of(i: usize) -> f64 {
    (2.0 * i as f64 / (LUT_SIZE - 1) as f64 - 1.0).abs()
}

#[test]
fn middle_is_the_darkest_near_neutral_and_not_the_background() {
    let lut = Palette::Bipolar.lut_ref();
    let ls: Vec<f64> = lut.iter().map(|&c| lab(c).0).collect();
    let min = ls.iter().copied().fold(f64::INFINITY, f64::min);
    let argmin: Vec<usize> = (0..LUT_SIZE).filter(|&i| ls[i] <= min + 0.05).collect();
    assert!(
        argmin.iter().all(|&i| i == 127 || i == 128),
        "darkest entries {argmin:?} (L* {min:.2})"
    );
    for i in [127, 128] {
        let (l, ..) = lab(lut[i]);
        let (c, _) = chroma_hue(lut[i]);
        eprintln!("middle {i}: {:?} L* {l:.2} C* {c:.2}", lut[i]);
        assert!((l - 10.0).abs() < 0.6, "{i}: L* {l:.2}, want 10");
        assert!(c < 3.0, "{i}: near-neutral, C* {c:.2}");
        assert_ne!(lut[i], BACKGROUND, "{i}: not the no-data black");
    }
}

#[test]
fn ends_at_l64_and_symmetric_in_lightness() {
    let lut = Palette::Bipolar.lut_ref();
    let (l0, l255) = (lab(lut[0]).0, lab(lut[255]).0);
    eprintln!("ends: {:?} L* {l0:.2}, {:?} L* {l255:.2}", lut[0], lut[255]);
    assert!((l0 - 64.0).abs() < 0.6, "blue end L* {l0:.2}");
    assert!((l255 - 64.0).abs() < 0.6, "red end L* {l255:.2}");
    let mut worst = 0.0f64;
    for i in 0..128 {
        let d = (lab(lut[i]).0 - lab(lut[255 - i]).0).abs();
        worst = worst.max(d);
    }
    eprintln!("max |L*(i) − L*(255 − i)| = {worst:.3}");
    assert!(worst < 0.6, "symmetric lightness: worst {worst:.3}");
}

#[test]
fn lightness_monotonic_and_linear_from_the_middle_outward() {
    let lut = Palette::Bipolar.lut_ref();
    let l = |i: usize| lab(lut[i]).0;
    let mut worst_lin = 0.0f64;
    for i in 0..LUT_SIZE {
        let want = 10.0 + 54.0 * u_of(i);
        worst_lin = worst_lin.max((l(i) - want).abs());
    }
    // Outward on each side: strictly brighter, step by step (8-bit rounding allows tiny
    // dips; the nominal step is 54 / 127.5 ≈ 0.42 L*).
    let mut min_step = f64::INFINITY;
    for k in 0..127 {
        let blue = l(127 - k - 1) - l(127 - k);
        let red = l(128 + k + 1) - l(128 + k);
        min_step = min_step.min(blue).min(red);
    }
    eprintln!("max |L* − linear| = {worst_lin:.3}; smallest outward step {min_step:.3} L*");
    assert!(worst_lin < 0.6, "linear in the distance: {worst_lin:.3}");
    assert!(min_step > 0.0, "strictly monotonic outward: {min_step:.3}");
}

#[test]
fn hues_are_285_and_35_and_chroma_is_gamut_clipped() {
    let lut = Palette::Bipolar.lut_ref();
    let (mut worst_blue, mut worst_red) = (0.0f64, 0.0f64);
    let mut clipped = 0;
    for (i, &c) in lut.iter().enumerate() {
        let (ch, h) = chroma_hue(c);
        let u = u_of(i);
        // Hue: only meaningful with some chroma (8-bit rounding dominates near grey).
        if ch > 8.0 {
            if i < 128 {
                worst_blue = worst_blue.max(hue_diff(h, 285.0));
            } else {
                worst_red = worst_red.max(hue_diff(h, 35.0));
            }
        }
        // Chroma: the target 130·u, or less only when clipped at the gamut boundary.
        let target = 130.0 * u;
        assert!(
            ch < target + 2.0,
            "{i}: C* {ch:.2} above target {target:.2}"
        );
        if ch < target - 2.0 {
            clipped += 1;
            let on_edge = c[..3].iter().any(|&v| v <= 1 || v >= 254);
            assert!(
                on_edge,
                "{i}: {c:?} C* {ch:.2} < target {target:.2} but not on the gamut edge"
            );
        }
    }
    eprintln!(
        "hue error: blue {worst_blue:.2}°, red {worst_red:.2}°; {clipped} entries gamut-clipped"
    );
    assert!(worst_blue < 3.0, "blue hue off by {worst_blue:.2}°");
    assert!(worst_red < 3.0, "red hue off by {worst_red:.2}°");
    assert!(
        clipped > 100,
        "the gamut clips most of the range ({clipped})"
    );
    // The ends are clearly blue / red.
    assert!(lut[0][2] > lut[0][0] && lut[0][2] > lut[0][1]);
    assert!(lut[255][0] > lut[255][1] && lut[255][0] > lut[255][2]);
}

#[test]
fn every_entry_opaque_and_in_gamut() {
    // Stored as u8 every channel is inside [0, 255]; what can go wrong is the alpha or a
    // colour that does not round-trip through Lab (a NaN clamped to 0 would give black).
    for (i, &c) in Palette::Bipolar.lut_ref().iter().enumerate() {
        assert_eq!(c[3], 255, "{i}");
        let (l, a, b) = lab(c);
        assert!(l.is_finite() && a.is_finite() && b.is_finite(), "{i}");
        assert!(l >= 9.0, "{i}: no black entries ({c:?}, L* {l:.2})");
    }
}

#[test]
fn lut_cache_identical_across_calls_and_threads() {
    let main: Vec<usize> = Palette::ALL
        .iter()
        .map(|p| p.lut_ref() as *const _ as usize)
        .collect();
    for _ in 0..3 {
        for (k, p) in Palette::ALL.iter().enumerate() {
            assert_eq!(p.lut_ref() as *const _ as usize, main[k], "{p:?}");
            assert_eq!(p.lut(), *p.lut_ref(), "{p:?}");
        }
    }
    let others: Vec<Vec<usize>> = (0..4)
        .map(|_| {
            std::thread::spawn(|| {
                Palette::ALL
                    .iter()
                    .map(|p| p.lut_ref() as *const _ as usize)
                    .collect::<Vec<_>>()
            })
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|h| h.join().unwrap())
        .collect();
    for o in others {
        assert_eq!(o, main, "same tables from another thread");
    }
    // Distinct tables per palette, and the GPU texture rows are the cached tables.
    let all = all_luts();
    for p in Palette::ALL {
        let row = &all[p.index() * LUT_SIZE * 4..(p.index() + 1) * LUT_SIZE * 4];
        let flat: Vec<u8> = p.lut_ref().iter().flatten().copied().collect();
        assert_eq!(row, &flat[..], "{p:?}");
    }
    let mut set = main.clone();
    set.sort_unstable();
    set.dedup();
    assert_eq!(set.len(), Palette::ALL.len());
}

/// A small deterministic generator (no proptest in this crate).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Many frames per drag for Top, Bottom and Both: every frame symmetric about the press
/// centre (Top / Bottom) or a plain shift (Both); the last frame equals a one-step drag to
/// the same position (path independence); a release frame repeating the last `new` changes
/// nothing.
#[test]
fn drag_symmetry_over_many_frames() {
    let mut g = Lcg(0x5eed);
    for trial in 0..300 {
        // Press levels: signed (centred on 0 after Auto) or an arbitrary unsigned range.
        let (b0, t0) = if trial % 2 == 0 {
            let m = (0.01 + g.next() * 1000.0) as f32;
            (-m, m)
        } else {
            let lo = (g.next() * 2000.0 - 1000.0) as f32;
            (lo, lo + (0.01 + g.next() * 500.0) as f32)
        };
        let c = 0.5 * (f64::from(b0) + f64::from(t0));
        let span = f64::from(t0 - b0);
        for handle in [LevelHandle::Top, LevelHandle::Bottom, LevelHandle::Both] {
            let frames = 20 + (g.next() * 60.0) as usize;
            let mut last = (b0, t0);
            let mut last_new = (b0, t0);
            for _ in 0..frames {
                // A random walk of the pointer, crossing the centre now and then.
                let d = ((g.next() - 0.5) * 3.0 * span) as f32;
                let new = match handle {
                    LevelHandle::Top => (b0, t0 + d),
                    LevelHandle::Bottom => (b0 + d, t0),
                    LevelHandle::Both => (b0 + d, t0 + d),
                };
                let got = bipolar_drag((b0, t0), handle, new);
                match handle {
                    LevelHandle::Both => assert_eq!(got, new, "Both: a plain shift"),
                    _ => {
                        let mid = 0.5 * (f64::from(got.0) + f64::from(got.1));
                        let tol = 1e-5 * (c.abs() + span.max(1.0)) + 1e-6;
                        assert!(
                            (mid - c).abs() <= tol,
                            "{trial} {handle:?}: {got:?} centre {mid} vs press {c}"
                        );
                        // Never inverted (a strictly positive range in f32 is checked in
                        // `drag_past_centre_keeps_a_positive_f32_range`).
                        assert!(got.1 >= got.0, "{trial} {handle:?}: inverted {got:?}");
                        // The dragged line follows the pointer while it stays on its side.
                        match handle {
                            LevelHandle::Top if f64::from(new.1) > c + 1e-3 * span => {
                                assert!((got.1 - new.1).abs() <= 1e-3 * span as f32 + 1e-4)
                            }
                            LevelHandle::Bottom if f64::from(new.0) < c - 1e-3 * span => {
                                assert!((got.0 - new.0).abs() <= 1e-3 * span as f32 + 1e-4)
                            }
                            _ => {}
                        }
                    }
                }
                last = got;
                last_new = new;
            }
            // Release frame: the same position again, same result.
            assert_eq!(bipolar_drag((b0, t0), handle, last_new), last);
            // Path independence: one step to the final position gives the same.
            let one = bipolar_drag((b0, t0), handle, last_new);
            assert_eq!(one, last, "{trial} {handle:?}");
        }
    }
}

/// Edge values: NaN-free outputs at extreme magnitudes, a line dragged far past the centre
/// on a range centred on zero.
#[test]
fn drag_edges() {
    use LevelHandle::{Bottom, Top};
    // Huge magnitudes stay finite.
    for h in [Top, Bottom] {
        let r = bipolar_drag((-f32::MAX, f32::MAX), h, (-f32::MAX, f32::MAX));
        assert!(r.0.is_finite() && r.1.is_finite(), "{h:?}: {r:?}");
        let r = bipolar_drag((-1.0, 1.0), h, (-f32::MAX, f32::MAX));
        assert!(
            r.0.is_finite() && r.1.is_finite() && r.1 > r.0,
            "{h:?}: {r:?}"
        );
    }
    // Top dragged to far below the Bottom: a tiny range around the centre (zero).
    let r = bipolar_drag((-10.0, 10.0), Top, (-10.0, -50.0));
    assert!(
        r.1 > r.0 && (r.1 - r.0) < 1e-3 && (r.0 + r.1).abs() < 1e-6,
        "{r:?}"
    );
    let r = bipolar_drag((-10.0, 10.0), Bottom, (500.0, 10.0));
    assert!(
        r.1 > r.0 && (r.1 - r.0) < 1e-3 && (r.0 + r.1).abs() < 1e-6,
        "{r:?}"
    );
}

/// The doc of `bipolar_drag`: "A line dragged past the centre keeps a tiny positive range".
/// The minimum half-range is computed in f64 (`1e-6 × half the press range`, at least
/// `f64::MIN_POSITIVE`) and then cast to f32, where it vanishes when the centre is large
/// compared with it (an unsigned Hz raster: centre 1500 Hz, range 100 Hz) or when the press
/// range is zero (Bipolar Auto on a silent raster keeps (0, 0)): Bottom == Top.
#[test]
fn drag_past_centre_keeps_a_positive_f32_range() {
    use LevelHandle::{Bottom, Top};
    let cases = [
        ((1450.0f32, 1550.0f32), Top, (1450.0f32, 1000.0f32)),
        ((1450.0, 1550.0), Bottom, (2000.0, 1550.0)),
        ((0.0, 0.0), Top, (0.0, -5.0)),
        ((0.0, 0.0), Bottom, (5.0, 0.0)),
    ];
    let bad: Vec<String> = cases
        .iter()
        .map(|&(start, h, new)| (start, h, new, bipolar_drag(start, h, new)))
        .filter(|(.., r)| r.1 <= r.0)
        .map(|(s, h, n, r)| format!("{s:?} {h:?} → {n:?}: {r:?}"))
        .collect();
    assert!(bad.is_empty(), "zero-width level ranges: {bad:#?}");
}
