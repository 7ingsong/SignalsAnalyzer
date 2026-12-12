//! V-14 tester suite (sa-render): SA red / SA violet LUTs are smooth (no jumps between
//! adjacent entries), every palette has its own GPU LUT row (`index()` = position in `ALL`,
//! rows = `ALL.len()`), names are unique and parse back, and the CPU renderer maps the
//! bottom / top levels to the ends of the new LUTs.

use sa_render::colormap::{LUT_SIZE, all_luts};
use sa_render::{LevelMap, Palette, render_columns};

const GPU_RS: &str = include_str!("../src/gpu.rs");
const SHADER: &str = include_str!("../src/sonogram.wgsl");

fn lum(c: [u8; 4]) -> f64 {
    0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2])
}

/// Largest per-channel step and luminance step between adjacent LUT entries.
fn max_steps(p: Palette) -> (u8, f64) {
    let lut = p.lut();
    let mut ch = 0u8;
    let mut l = 0.0f64;
    for i in 1..LUT_SIZE {
        for k in 0..3 {
            ch = ch.max(lut[i][k].abs_diff(lut[i - 1][k]));
        }
        l = l.max((lum(lut[i]) - lum(lut[i - 1])).abs());
        assert_eq!(lut[i][3], 255, "{p:?}: opaque");
    }
    (ch, l)
}

/// SA red / SA violet: piecewise-linear maps, so adjacent entries differ by a few levels at
/// most (target ≤ 6 per channel, ≤ 3 in luminance); the other palettes' figures are printed
/// for comparison.
#[test]
fn lut_smoothness() {
    for p in Palette::ALL {
        let (ch, l) = max_steps(p);
        println!(
            "{:>10}: max channel step {ch}, max luminance step {l:.2}",
            p.name()
        );
    }
    for p in [Palette::SaVmwRed, Palette::SaVmwPhase] {
        let (ch, l) = max_steps(p);
        assert!(ch <= 6, "{p:?}: channel jump {ch}");
        assert!(l <= 3.0, "{p:?}: luminance jump {l}");
        // Total luminance rise spread over the LUT: no flat half with a jump elsewhere.
        let lut = p.lut();
        let rise = lum(lut[255]) - lum(lut[0]);
        for q in 1..4 {
            let i = q * 64;
            let part = lum(lut[i]) - lum(lut[0]);
            assert!(
                part > 0.05 * rise * q as f64 && part < rise,
                "{p:?}: luminance at {i} = {part:.1} of {rise:.1}"
            );
        }
    }
}

/// Each palette's row in the GPU LUT texture: `index()` is its position in `ALL`, indices are
/// 0 … ALL.len() − 1 (the texture has `ALL.len()` rows), `all_luts()` has that many rows and
/// row `index()` is the palette's LUT. Names are unique and parse back.
#[test]
fn gpu_lut_rows_and_names() {
    assert_eq!(Palette::ALL.len(), 7);
    let all = all_luts();
    assert_eq!(all.len(), Palette::ALL.len() * LUT_SIZE * 4);
    for (k, p) in Palette::ALL.into_iter().enumerate() {
        assert_eq!(p.index(), k, "{p:?}");
        let row: Vec<u8> = p.lut().into_iter().flatten().collect();
        assert_eq!(
            &all[k * LUT_SIZE * 4..(k + 1) * LUT_SIZE * 4],
            &row[..],
            "{p:?}"
        );
        assert_eq!(Palette::parse(p.name()), Some(p), "{}", p.name());
        assert_eq!(Palette::parse(&p.name().to_uppercase()), Some(p));
        for q in Palette::ALL {
            if q != p {
                assert_ne!(p.name(), q.name());
                assert_ne!(p.lut(), q.lut(), "{p:?} vs {q:?}");
            }
        }
    }
    // The texture is sized and filled from `ALL`; the shader reads the row from map.w.
    let gpu: String = GPU_RS.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(gpu.contains("let rows = Palette::ALL.len() as u32;"));
    assert!(gpu.contains("height: rows,"));
    assert!(gpu.contains("rows_per_image: Some(rows),"));
    assert!(gpu.contains("self.palette.index() as f32"));
    assert!(SHADER.contains("let row = i32(in.map.w);"));
    // No hard-coded palette count in the GPU code.
    for n in ["5u32", "height: 5", "Some(5)"] {
        assert!(!gpu.contains(n), "gpu.rs has `{n}`");
    }
    // CLI names.
    assert_eq!(Palette::parse("sa-red"), Some(Palette::SaVmwRed));
    assert_eq!(Palette::parse("sa-violet"), Some(Palette::SaVmwPhase));
    for bad in [
        "",
        "sa-",
        "red",
        "violet",
        "sa-purple",
        "sa red ",
        "SaVmwRed",
    ] {
        assert_eq!(Palette::parse(bad), None, "'{bad}'");
    }
}

/// The CPU renderer with the new palettes: a level at/above Top is the LUT's last entry, at
/// or below Top − Image the first.
#[test]
fn render_columns_uses_the_new_luts() {
    let map = LevelMap::default();
    for p in [Palette::SaVmwRed, Palette::SaVmwPhase] {
        let lut = p.lut();
        let data = [10.0f32, map.top_db, map.top_db - map.range_db, -300.0];
        let img = render_columns(&data, &[10.0], 4, &map, p);
        assert_eq!((img.width, img.height), (1, 4));
        let px: Vec<[u8; 4]> = img
            .pixels
            .chunks(4)
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect();
        // Rows are drawn high frequency first: bin 3 (−300 dB) … bin 0 (+10 dB).
        assert!(px.contains(&lut[255]), "{p:?}: top colour {px:?}");
        assert!(px.contains(&lut[0]), "{p:?}: bottom colour {px:?}");
        let mut png = Vec::new();
        img.write_png(&mut png).unwrap();
        assert_eq!(&png[1..4], b"PNG");
    }
}
