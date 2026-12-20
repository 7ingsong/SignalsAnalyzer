//! Tester, U-32 (GitHub #29) at the FSK dem level: the remembered input filter group on a
//! low-rate input (value above the range, below the minimum), non-finite and out-of-range values,
//! a value that follows Br on a dem whose Br is above 0.6·Fd, a session written before U-26
//! (no filter fields) and a clamped window that must not lower the remembered value.

use super::*;

/// A tone after the phase detector, `sr` Hz, 1 s.
fn input(sr: f64) -> Signal {
    let x: Vec<f32> = (0..sr as usize)
        .map(|i| (i as f32 * 0.05).sin() * 0.4)
        .collect();
    Signal::new(x.into(), sr, "pd")
}

fn dem(sr: f64, br: f64) -> FskWin {
    let mut sh = Shared::default();
    sh.set_br(br);
    FskWin::new(
        9,
        DocId(1),
        "pd",
        input(sr),
        Selection::default(),
        &SignalParams::default(),
        &sh,
        2,
        Some((-0.3, 0.3)),
    )
}

/// The window's first frame takes the remembered group (as `ui` does first).
fn first_frame(ctx: &egui::Context, w: &mut FskWin) {
    w.take_remembered_filter(ctx);
}

/// Values beyond the input's range are clamped by mode: RRC Br 5 Hz … 0.6·Fd, LPF 1 Hz …
/// 0.49·Fd; α 0.05 … 1; non-finite, zero or negative values make the value follow Br.
#[test]
fn remembered_values_are_clamped_to_the_input() {
    let ctx = egui::Context::default();
    let sr = 2000.0;
    let lpf_hi = fsk::input_filter::lpf_max(sr);
    for (m, want) in [
        (
            FskFilterMemory {
                rrc: true,
                value: Some(5000.0),
                alpha: 9.0,
            },
            (true, true, 1200.0, 1.0),
        ),
        (
            FskFilterMemory {
                rrc: false,
                value: Some(5000.0),
                alpha: 0.3,
            },
            (false, true, lpf_hi, 0.3),
        ),
        (
            FskFilterMemory {
                rrc: true,
                value: Some(1.0),
                alpha: 0.0,
            },
            (true, true, fsk::input_filter::RRC_MIN_BR, 0.05),
        ),
        (
            FskFilterMemory {
                rrc: false,
                value: Some(0.01),
                alpha: -2.0,
            },
            (false, true, fsk::input_filter::LPF_MIN_HZ, 0.05),
        ),
        (
            FskFilterMemory {
                rrc: true,
                value: Some(f64::NAN),
                alpha: f64::NAN,
            },
            (true, false, 100.0, fsk::input_filter::DEFAULT_ALPHA),
        ),
        (
            FskFilterMemory {
                rrc: false,
                value: Some(f64::INFINITY),
                alpha: f64::INFINITY,
            },
            (false, false, 100.0, fsk::input_filter::DEFAULT_ALPHA),
        ),
        (
            FskFilterMemory {
                rrc: true,
                value: Some(-75.0),
                alpha: 0.4,
            },
            (true, false, 100.0, 0.4),
        ),
        (
            FskFilterMemory {
                rrc: true,
                value: Some(0.0),
                alpha: 0.4,
            },
            (true, false, 100.0, 0.4),
        ),
    ] {
        remember_fsk_filter(&ctx, Some(m));
        let mut w = dem(sr, 100.0);
        first_frame(&ctx, &mut w);
        assert_eq!(
            (
                w.filter_rrc,
                w.filter_value_set,
                w.filter_value,
                w.rrc_alpha
            ),
            want,
            "{m:?}"
        );
        assert!(
            w.filter_controls().check(sr).is_ok() || !w.filter_rrc,
            "{m:?}"
        );
    }
}

/// A value that follows Br on a dem whose Br is above the input's RRC limit 0.6·Fd (a 1200 Bd
/// Br set on a 1 kHz phase-detector output): the value is the clamped Br, and it still follows
/// Br.
#[test]
fn following_br_above_fd2_is_clamped() {
    let ctx = egui::Context::default();
    remember_fsk_filter(
        &ctx,
        Some(FskFilterMemory {
            rrc: true,
            value: None,
            alpha: 0.35,
        }),
    );
    let mut w = dem(1000.0, 1200.0);
    first_frame(&ctx, &mut w);
    assert!(w.filter_rrc && !w.filter_value_set);
    assert_eq!(w.filter_value, 600.0);
    assert_eq!(w.filter_memory().value, None, "still follows Br");
}

/// The window is taken over once: a later change of the remembered group (another dem) does
/// not change an open window.
#[test]
fn remembered_group_is_taken_once() {
    let ctx = egui::Context::default();
    let m = FskFilterMemory {
        rrc: true,
        value: Some(300.0),
        alpha: 0.3,
    };
    remember_fsk_filter(&ctx, Some(m));
    let mut w = dem(8000.0, 100.0);
    first_frame(&ctx, &mut w);
    assert_eq!(w.filter_memory(), m);
    remember_fsk_filter(
        &ctx,
        Some(FskFilterMemory {
            rrc: false,
            value: Some(40.0),
            alpha: 0.9,
        }),
    );
    first_frame(&ctx, &mut w);
    assert_eq!(w.filter_memory(), m, "an open window keeps its values");
}

/// A session from before U-26 (no filter fields): the session's (default) group, not the
/// remembered one; the dem's Br is followed.
#[test]
fn old_session_without_filter_fields() {
    let ctx = egui::Context::default();
    remember_fsk_filter(
        &ctx,
        Some(FskFilterMemory {
            rrc: true,
            value: Some(300.0),
            alpha: 0.3,
        }),
    );
    let w0 = dem(8000.0, 150.0);
    let mut v = serde_json::to_value(w0.session_state()).unwrap();
    let o = v.as_object_mut().unwrap();
    for k in ["filter_rrc", "filter_value", "filter_value_set", "filtered"] {
        assert!(o.remove(k).is_some(), "{k} in the session");
    }
    let st: FskState = serde_json::from_value(v).expect("an old FSK state loads");
    let mut w = dem(8000.0, 150.0);
    w.restore_session(&st);
    first_frame(&ctx, &mut w);
    assert!(!w.filter_rrc, "older sessions: LPF");
    assert!(!w.filter_value_set);
    assert_eq!(w.filter_value, w.params.br);
    assert_ne!(w.rrc_alpha, 0.3);
}

/// A window on a slow input shows the clamped value; drawing it (frames without a change by
/// hand) does not replace the remembered value, so the next fast dem gets it back.
#[test]
fn clamped_window_does_not_lower_the_remembered_value() {
    let ctx = egui::Context::default();
    let m = FskFilterMemory {
        rrc: true,
        value: Some(3000.0),
        alpha: 0.3,
    };
    remember_fsk_filter(&ctx, Some(m));
    let mut slow = dem(1000.0, 100.0);
    let (sp, sel) = (SignalParams::default(), Selection::default());
    for i in 0..4 {
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1000.0))),
            time: Some(i as f64 * 0.05),
            ..Default::default()
        };
        let out = ctx.run_ui(input, |ui| {
            let mut c = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(Rect::from_min_size(
                        Pos2::new(10.0, 10.0),
                        Vec2::new(700.0, 460.0),
                    ))
                    .layout(egui::Layout::top_down(egui::Align::Min)),
            );
            slow.ui(&mut c, &sp, &sel);
        });
        out.drop_without_applying_deltas();
    }
    assert_eq!(slow.filter_value, 600.0, "clamped to 0.6·Fd");
    assert_eq!(
        remembered_fsk_filter(&ctx),
        Some(m),
        "showing a clamped value is not a use"
    );
    let mut fast = dem(48_000.0, 100.0);
    first_frame(&ctx, &mut fast);
    assert_eq!(fast.filter_memory(), m);
}
