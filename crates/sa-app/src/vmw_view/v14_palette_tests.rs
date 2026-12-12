//! V-14: SA's VMW raster colours — "SA red" by default, "SA violet" for a phase-detector (Hz)
//! source; a palette chosen by the user overrides the default and survives a session.

use super::*;

const SR: f64 = 8000.0;

fn keyed(n: usize) -> Signal {
    let x: Vec<f32> = (0..n)
        .map(|k| if (k / 100) % 3 == 0 { 1.0 } else { -1.0 })
        .collect();
    Signal::new(x.into(), SR, "keyed")
}

#[test]
fn default_palette_follows_the_units() {
    assert_eq!(default_palette(false), Palette::SaVmwRed);
    assert_eq!(default_palette(true), Palette::SaVmwPhase);
    let s = keyed(16_000);
    let mut p = VmwPanel::new(1, &s, 0, Some(0.05), 0.0);
    assert_eq!(p.palette(), Palette::SaVmwRed, "amplitude / other: SA red");
    let lut = Palette::SaVmwRed.lut();
    let ((_, t), _) = p.levels();
    assert_eq!(
        p.colour_of(t),
        Color32::from_rgb(lut[255][0], lut[255][1], lut[255][2])
    );
    p.set_hz_units(true);
    assert_eq!(
        p.palette(),
        Palette::SaVmwPhase,
        "phase detector (Hz): SA violet"
    );
    p.set_hz_units(false);
    assert_eq!(p.palette(), Palette::SaVmwRed);
    let st = p.session_state();
    assert_eq!(st.palette_default, Some(true));
    // A chosen palette is kept when the units change.
    p.apply_kv("palette", "viridis");
    p.set_hz_units(true);
    assert_eq!(p.palette(), Palette::Viridis);
    assert_eq!(p.session_state().palette_default, Some(false));
    // Even when the choice equals a default.
    let mut q = VmwPanel::new(2, &s, 0, Some(0.05), 0.0);
    q.apply_kv("palette", "SA red");
    q.set_hz_units(true);
    assert_eq!(q.palette(), Palette::SaVmwRed);
    q.apply_kv("palette", "sa-violet");
    assert_eq!(q.palette(), Palette::SaVmwPhase);
}

#[test]
fn palette_session_round_trip() {
    let s = keyed(16_000);
    let json = |st: &VmwState| -> VmwState {
        serde_json::from_str(&serde_json::to_string(st).unwrap()).unwrap()
    };
    // Default saved on an amplitude source, restored on a Hz source: the Hz default.
    let a = VmwPanel::new(1, &s, 0, Some(0.05), 0.0);
    let st = json(&a.session_state());
    assert_eq!(
        (st.palette, st.palette_default),
        (Some(Palette::SaVmwRed), Some(true))
    );
    let mut b = VmwPanel::new(2, &s, 0, Some(0.05), 0.0);
    b.set_hz_units(true);
    b.restore_session(&st);
    assert_eq!(b.palette(), Palette::SaVmwPhase);
    // Restored before the units are known (as the wave window does): still follows them.
    let mut b2 = VmwPanel::new(2, &s, 0, Some(0.05), 0.0);
    b2.restore_session(&st);
    b2.set_hz_units(true);
    assert_eq!(b2.palette(), Palette::SaVmwPhase);
    // A chosen palette is kept, on any source.
    let mut c = VmwPanel::new(3, &s, 0, Some(0.05), 0.0);
    c.apply_kv("palette", "SA violet");
    let st = json(&c.session_state());
    assert_eq!(st.palette_default, Some(false));
    let mut d = VmwPanel::new(4, &s, 0, Some(0.05), 0.0);
    d.restore_session(&st);
    d.set_hz_units(false);
    assert_eq!(d.palette(), Palette::SaVmwPhase);
    // Sessions written before V-14 (no `palette_default`): the old default SA becomes SA's
    // VMW default; any other palette was chosen; before V-6 (no palette): grey.
    for (pal, hz, want) in [
        (Some(Palette::Sa), false, Palette::SaVmwRed),
        (Some(Palette::Sa), true, Palette::SaVmwPhase),
        (Some(Palette::Green), true, Palette::Green),
        (None, true, Palette::Grayscale),
    ] {
        let mut e = VmwPanel::new(5, &s, 0, Some(0.05), 0.0);
        e.restore_session(&VmwState {
            palette: pal,
            palette_default: None,
            ..e.session_state()
        });
        e.set_hz_units(hz);
        assert_eq!(e.palette(), want, "{pal:?} hz {hz}");
    }
    let old = r#"{"t0":0.1,"coarse":0.0,"fine":0.0,"angle_step":1.0,"step":2,"row_px":3,
        "start_s":0.0,"as_time":false,"palette":"Sa"}"#;
    let st: VmwState = serde_json::from_str(old).unwrap();
    assert_eq!(st.palette_default, None);
}
