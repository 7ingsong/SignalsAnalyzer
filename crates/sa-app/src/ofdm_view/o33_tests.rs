//! O-33 / O-36 / O-31 (tester video, HF modem): Sync to pilot on a data channel syncs to the
//! pilot, Auto from a shift on an alias (the model-B lock 7.5 Hz off, 15 Hz off, a shift that
//! lost the pilot) comes back to the true offset, Reset to ADP shift, the warning of a shift
//! off the grid, and a long status line that must not widen the window. One OFDM window drawn
//! as the whole screen of a headless egui context, on the `sa gen` HF-modem-like OFDM (73
//! QPSK channels on bins 9…81, a fixed pilot on bin 81, scattered pilots, Br 30 Bd) at +0.8 Hz.

use super::*;
use egui::{Event, Modifiers, PointerButton};
use std::time::{Duration, Instant};

const TRUE_OFFSET: f64 = 0.8;

struct H {
    ctx: egui::Context,
    w: OfdmWin,
    time: f64,
    /// Accessibility nodes of the last frame (role, label, rect).
    nodes: Vec<(egui::Role, Option<String>, Rect)>,
}

impl H {
    fn wait(&mut self, what: &str) {
        let t0 = Instant::now();
        while !self.w.is_settled() {
            assert!(
                t0.elapsed() < Duration::from_secs(240),
                "{what}: the OFDM window did not settle (error {:?})",
                self.w.error
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1400.0, 900.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let w = &mut self.w;
        self.ctx.enable_accesskit();
        let out = self.ctx.run_ui(input, |ui| {
            let _ = w.ui(ui);
        });
        self.nodes = out
            .platform_output
            .accesskit_update
            .as_ref()
            .map(|u| {
                u.nodes
                    .iter()
                    .filter_map(|(_, n)| {
                        let b = n.bounds()?;
                        Some((
                            n.role(),
                            n.label().or(n.value()).map(str::to_string),
                            Rect::from_min_max(
                                Pos2::new(b.x0 as f32, b.y0 as f32),
                                Pos2::new(b.x1 as f32, b.y1 as f32),
                            ),
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default();
        out.drop_without_applying_deltas();
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    fn click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false] {
            self.frame(vec![Event::PointerButton {
                pos: p,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }
        self.frames(2);
    }

    /// Centre of the only node of `role` labelled `label`.
    fn node(&self, role: egui::Role, label: &str) -> Option<Pos2> {
        let v: Vec<_> = self
            .nodes
            .iter()
            .filter(|(r, l, _)| *r == role && l.as_deref() == Some(label))
            .collect();
        assert!(v.len() <= 1, "{label}: {v:?}");
        v.first().map(|n| n.2.center())
    }

    /// Click the button `label` and let the window settle.
    fn press(&mut self, label: &str) {
        self.frames(1);
        let p = self
            .node(egui::Role::Button, label)
            .unwrap_or_else(|| panic!("no button {label}"));
        self.click(p);
        self.wait(label);
        self.frames(2);
    }

    /// Analyse the channels again at virtual shift `offset` (LS and rotation kept).
    fn analyse_at(&mut self, offset: f64) {
        let mut q = self.w.chp.unwrap();
        q.offset_hz = offset;
        self.w.chp = Some(q);
        self.w.start_channels();
        self.wait("channels");
        self.frames(2);
    }

    fn offset(&self) -> f64 {
        self.w.ch.as_ref().unwrap().params.offset_hz
    }

    fn adp_offset(&self) -> f64 {
        self.w.adp.as_ref().unwrap().offset_hz
    }

    fn status(&self) -> String {
        self.w.status.clone().unwrap_or_default()
    }
}

/// The HF-modem-like OFDM (no preamble), 12 s at 9600 Hz, +0.8 Hz, 30 dB; the Auto chain up
/// to the channels done, on the Channels tab.
fn window() -> H {
    window_with_tone(None)
}

/// As [`window`], with a tone `(Hz, amplitude)` added before the noise.
fn window_with_tone(tone: Option<(f64, f64)>) -> H {
    let mut p = sa_gen::OfdmParams::hf_modem_like(9600.0).with_duration(12.0);
    p.burst = None;
    p.offset_hz = TRUE_OFFSET;
    p.amp = 0.2;
    p.seed = 3;
    let mut x = sa_gen::ofdm(&p);
    if let (Some((f, amp)), sa_core::Samples::Real(v)) = (tone, &mut x) {
        let v = Arc::make_mut(v);
        for (n, y) in v.iter_mut().enumerate() {
            *y += (amp * (std::f64::consts::TAU * f * n as f64 / 9600.0).cos()) as f32;
        }
    }
    let x = sa_gen::add_awgn(&x, 30.0, 9);
    let mut w = OfdmWin::new(
        1,
        DocId(1),
        "hf",
        Signal::new(x, 9600.0, "hf"),
        Selection::default(),
    );
    w.set_auto(Auto::Channels);
    let mut h = H {
        ctx: egui::Context::default(),
        w,
        time: 0.0,
        nodes: Vec::new(),
    };
    h.wait("auto chain");
    assert!(h.w.error.is_none(), "{:?}", h.w.error);
    h.w.tab = Tab::Channels;
    h.frames(3);
    let a = h.w.ch.clone().unwrap();
    assert_eq!((a.params.lu, a.params.lg), (256, 64));
    assert_eq!(a.channel_bins.len(), 73, "{:?}", a.channel_bins);
    assert_eq!(a.pilots.iter().map(|p| p.bin).collect::<Vec<_>>(), [81]);
    h
}

/// Sync to pilot on data channels (bin 40: data only; bin 33: a scattered pilot carrier,
/// coherent at Br/3) syncs to the pilot in bin 81: the shift goes to the true offset, not
/// 10…15 Hz away; a second Sync leaves a residual of about 0.
#[test]
fn sync_on_data_bins_uses_the_pilot() {
    let mut h = window();
    for b in [40, 33] {
        h.w.sel_bin = Some(b);
        h.press("Sync to pilot");
        let st = h.status();
        assert!(
            st.starts_with(&format!(
                "Synced to pilot bin 81 (bin {b} is a data channel)"
            )),
            "{st}"
        );
        assert!(
            (h.offset() - TRUE_OFFSET).abs() < 0.05,
            "bin {b}: {}",
            h.offset()
        );
    }
    h.w.sel_bin = Some(81);
    h.press("Sync to pilot");
    let a = h.w.ch.clone().unwrap();
    let again = a.sync_to_pilot_near(81, Some(h.adp_offset())).unwrap();
    assert!(again.residual_hz.abs() < 0.01, "{}", again.residual_hz);
}

/// A bin outside the channels that is not coherent (noise above the top channel) changes
/// nothing and says why.
#[test]
fn sync_on_an_incoherent_bin_changes_nothing() {
    let mut h = window();
    let a = h.w.ch.clone().unwrap();
    let b = a.bin_lo + a.nbins as i64 - 1;
    assert!(a.channel_bins.binary_search(&b).is_err(), "{b}");
    let before = h.w.chp;
    let generation = h.w.ch_gen;
    h.w.sel_bin = Some(b);
    h.press("Sync to pilot");
    let st = h.status();
    assert!(st.contains("is not coherent"), "{st}");
    assert_eq!(h.w.chp, before);
    assert_eq!(h.w.ch_gen, generation, "analysed again");
}

/// Auto from a shift on an alias: 7.5 Hz below (model B's stable lock), 15.43 Hz above (the
/// video's 16.23 Hz) and 22.89 Hz above (23.69 Hz: the pilot lost, 74 channels, Auto (blind))
/// comes back to the true offset; the warning of a shift off the grid shows meanwhile.
#[test]
fn auto_from_an_alias_returns_to_the_true_offset() {
    let mut h = window();
    for d in [-7.5, 15.43, 22.89] {
        h.analyse_at(TRUE_OFFSET + d);
        h.frames(1);
        let warn = h
            .nodes
            .iter()
            .find_map(|n| n.1.clone().filter(|l| l.contains("off ADP's")));
        let warn = warn.unwrap_or_else(|| panic!("no shift warning at {d:+}"));
        assert!(warn.contains("off ADP's"), "{warn}");
        let a = h.w.ch.clone().unwrap();
        let label = if auto_is_blind(&a) {
            "Auto (blind)"
        } else {
            "Auto"
        };
        eprintln!(
            "{d:+}: {} channels, {} pilots, {label}",
            a.channel_bins.len(),
            a.pilots.len()
        );
        h.press(label);
        // Once more, as a user would press it again: no drift.
        h.press("Auto");
        let a = h.w.ch.clone().unwrap();
        assert!(
            (h.offset() - TRUE_OFFSET).abs() < 0.1,
            "from {d:+}: {} ({})",
            h.offset(),
            h.status()
        );
        assert_eq!(a.channel_bins.len(), 73);
        assert_eq!(a.pilots.iter().map(|p| p.bin).collect::<Vec<_>>(), [81]);
        h.frames(1);
        let stayed: Vec<_> = h
            .nodes
            .iter()
            .filter(|n| n.1.as_deref().is_some_and(|l| l.contains("off ADP's")))
            .collect();
        assert!(stayed.is_empty(), "the warning stayed: {stayed:?}");
    }
}

/// Reset to ADP shift puts ADP's shift and LS back and analyses again; disabled at ADP's.
#[test]
fn reset_to_adp_shift() {
    let mut h = window();
    h.analyse_at(10.0);
    let generation = h.w.ch_gen;
    h.press("Reset to ADP shift");
    assert!(h.w.ch_gen > generation);
    let r = h.w.adp.clone().unwrap();
    let p = h.w.ch.as_ref().unwrap().params;
    assert_eq!((p.offset_hz, p.ls, p.rotation), (r.offset_hz, r.ls, 0.0));
    assert!(
        h.status().starts_with("Reset to ADP shift"),
        "{}",
        h.status()
    );
}

/// A guard refusal: a correction that would leave the shift beyond the bound of ADP's is not
/// applied (the shift stays) and the status says so.
#[test]
fn guard_refuses_an_alias() {
    let h = window();
    let a = h.w.ch.clone().unwrap();
    let rf = h.w.shift_ref(&a).expect("reference");
    let mut s = a.auto_correct().unwrap();
    s.offset_hz = rf.offset_hz + 7.5;
    s.residual_hz = 7.5;
    match guard_fix(s, "Auto".into(), Some(rf), &a) {
        Fix::Refused(m) => assert!(m.contains("refused") && m.contains("alias"), "{m}"),
        f => panic!("{f:?}"),
    }
}

/// A long status message is truncated to the row: the window keeps the screen width, so the
/// right column (the constellations) is not clipped (O-31); the full text is in the label.
#[test]
fn long_status_does_not_widen_the_window() {
    let mut h = window();
    let long = format!("Auto: {}", "a very long status message ".repeat(40));
    h.w.status = Some(long.clone());
    h.frames(3);
    let max_x = h.nodes.iter().map(|n| n.2.max.x).fold(0.0f32, f32::max);
    assert!(max_x <= 1401.0, "content reaches x = {max_x}");
    assert!(
        h.nodes.iter().any(|n| n
            .1
            .as_deref()
            .is_some_and(|l| l.starts_with("Auto: a very long"))),
        "status label missing"
    );
}

/// A weak coherent tone beside the channels, 5 Hz off their grid (bin 83 + 5 Hz: a neighbour
/// transmission), syncs to itself: applied, not refused as an alias, with a note.
#[test]
fn sync_on_an_off_grid_tone_is_applied() {
    let f = 83.0 * 37.5 + TRUE_OFFSET + 5.0;
    let mut h = window_with_tone(Some((f, 0.0015)));
    let a = h.w.ch.clone().unwrap();
    assert_eq!(
        a.sync_source(83),
        SyncSource::Tone(83),
        "{:?}",
        a.channel_bins
    );
    h.w.sel_bin = Some(83);
    h.press("Sync to pilot");
    let st = h.status();
    assert!(
        st.starts_with("Synced (bin 83, ") && st.contains("not on the channels' grid"),
        "{st}"
    );
    assert!(
        (h.offset() - (TRUE_OFFSET + 5.0)).abs() < 0.05,
        "{} ({st})",
        h.offset()
    );
}

/// ADP's offset on a wrong branch (7.5 Hz off, made so here): the warning names ADP as the
/// reference at the true shift; a typed true shift becomes the reference, Auto keeps it and
/// does not go back to ADP's; Reset to ADP shift makes ADP the reference again.
#[test]
fn typed_shift_is_the_reference_when_adp_is_off() {
    let mut h = window();
    let biased = h.adp_offset() + 7.5;
    h.w.adp.as_mut().unwrap().offset_hz = biased;
    h.analyse_at(TRUE_OFFSET);
    let warn = h
        .nodes
        .iter()
        .find_map(|n| n.1.clone().filter(|l| l.contains("off ADP's")))
        .expect("warning against the biased ADP");
    assert!(warn.contains("reference: ADP"), "{warn}");
    h.w.note_typed_shift(TRUE_OFFSET);
    h.frames(2);
    assert!(
        !h.nodes.iter().any(|n| n
            .1
            .as_deref()
            .is_some_and(|l| l.contains("Virtual shift +"))),
        "warning at the typed shift"
    );
    h.press("Auto");
    h.press("Auto");
    assert!(
        (h.offset() - TRUE_OFFSET).abs() < 0.05,
        "{} ({})",
        h.offset(),
        h.status()
    );
    // 2 Hz off the typed shift: beyond its bound (1.875 Hz), named in the warning.
    h.analyse_at(TRUE_OFFSET + 2.5);
    let warn = h
        .nodes
        .iter()
        .find_map(|n| n.1.clone().filter(|l| l.contains("off the typed shift")))
        .expect("warning against the typed shift");
    assert!(warn.contains("reference: typed"), "{warn}");
    h.press("Reset to ADP shift");
    assert!(h.w.typed_ref.is_none());
    assert_eq!(h.offset(), biased);
}

/// From a shift beyond the bound Auto analyses again at ADP's shift before correcting, so a
/// fit on the misdetected layout (15 Hz off: the pilot leaks into a second bin) leaves no LS
/// error.
#[test]
fn auto_beyond_the_bound_restarts_first() {
    let mut h = window();
    let adp_ls = h.w.adp.as_ref().unwrap().ls;
    h.analyse_at(TRUE_OFFSET - 15.0);
    h.frames(1);
    let p = h.node(egui::Role::Button, "Auto").expect("Auto");
    h.click(p);
    assert!(
        h.status().contains("analysing again from that shift"),
        "{}",
        h.status()
    );
    assert_eq!(h.w.chp.unwrap().offset_hz, h.adp_offset());
    h.wait("restart");
    h.frames(2);
    let q = h.w.ch.as_ref().unwrap().params;
    assert!((q.offset_hz - TRUE_OFFSET).abs() < 0.05, "{}", q.offset_hz);
    assert!((q.ls - adp_ls).abs() < 0.003, "LS {} vs ADP {adp_ls}", q.ls);
}

impl H {
    /// Rectangle of the Virtual shift DragValue: the spin button right of its label.
    fn shift_field(&self) -> Rect {
        let label = self
            .nodes
            .iter()
            .find(|n| n.0 == egui::Role::Label && n.1.as_deref() == Some("Virtual shift"))
            .expect("Virtual shift label")
            .2;
        self.nodes
            .iter()
            .filter(|n| {
                n.0 == egui::Role::SpinButton
                    && n.2.min.x >= label.max.x - 1.0
                    && (n.2.center().y - label.center().y).abs() < 6.0
            })
            .min_by(|a, b| a.2.min.x.total_cmp(&b.2.min.x))
            .unwrap_or_else(|| panic!("no shift field: {:?}", self.nodes))
            .2
    }

    fn key_event(&mut self, key: egui::Key, modifiers: Modifiers) {
        for pressed in [true, false] {
            self.frame(vec![Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers,
            }]);
        }
    }
}

/// Typing into the Virtual shift field through real egui events (click, select all, text,
/// Enter) makes the typed value the reference once committed, not while typing; a persistent
/// "Reference: typed" label shows it; the session keeps it (older sessions without it: none);
/// "Use ADP's" drops it.
#[test]
fn typed_shift_through_the_widget_and_session() {
    let mut h = window();
    let f = h.shift_field();
    h.click(f.center());
    assert!(
        h.ctx.memory(|m| m.focused()).is_some(),
        "the DragValue is in edit mode"
    );
    h.key_event(egui::Key::A, Modifiers::COMMAND);
    h.frame(vec![Event::Text("0.8".into())]);
    h.frames(1);
    assert_eq!(h.w.typed_ref, None, "taken while typing");
    h.key_event(egui::Key::Enter, Modifiers::NONE);
    h.frames(2);
    assert_eq!(h.w.chp.unwrap().offset_hz, 0.8);
    assert_eq!(h.w.typed_ref, Some(0.8));
    assert!(
        h.nodes
            .iter()
            .any(|n| n.1.as_deref() == Some("Reference: typed +0.80 Hz")),
        "no reference label"
    );
    // Session: kept, and restored.
    let st = h.w.session_state();
    let json = serde_json::to_value(&st).unwrap();
    assert_eq!(json["typed_ref"], 0.8);
    let mut old = json.clone();
    old.as_object_mut().unwrap().remove("typed_ref");
    let old: OfdmState = serde_json::from_value(old).unwrap();
    h.w.restore_session(&old);
    assert_eq!(h.w.typed_ref, None);
    h.w.restore_session(&st);
    assert_eq!(h.w.typed_ref, Some(0.8));
    h.frames(2);
    let p = h
        .node(egui::Role::Button, "Use ADP's")
        .expect("Use ADP's button");
    h.click(p);
    h.wait("reset");
    h.frames(2);
    assert_eq!(h.w.typed_ref, None);
    assert_eq!(h.offset(), h.adp_offset());
}

/// O-44 (GitHub #46): right-clicking either constellation box opens the point-style menu;
/// its choices (style, size, connecting line) change the drawing and are kept in the session
/// (older sessions: SA's density image).
#[test]
fn constellation_context_menu_sets_the_point_style() {
    let mut h = window();
    h.w.sel_bin = Some(40);
    h.frames(3);
    assert_eq!(h.w.const_style, ConstStyle::default());
    let right_click = |h: &mut H, p: Pos2| {
        h.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false] {
            h.frame(vec![Event::PointerButton {
                pos: p,
                button: PointerButton::Secondary,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }
        h.frames(2);
    };
    let menu_item = |h: &H, label: &str| {
        h.nodes
            .iter()
            .find(|n| n.1.as_deref() == Some(label))
            .map(|n| n.2.center())
            .unwrap_or_else(|| panic!("no menu item {label}"))
    };
    // Absolute box: Crosses.
    let abs = h.w.ch_rects.constellation;
    assert!(abs.is_positive(), "no Absolute box");
    right_click(&mut h, abs.center());
    let p = menu_item(&h, "Crosses");
    h.click(p);
    assert_eq!(h.w.const_style.style, PointStyle::Cross);
    // Relative box: 4 px, then the connecting line.
    let rel = h.w.ch_rects.constellation_rel;
    assert!(rel.is_positive(), "no Relative box");
    right_click(&mut h, rel.center());
    let p = menu_item(&h, "4 px");
    h.click(p);
    assert_eq!(h.w.const_style.size, 4);
    right_click(&mut h, rel.center());
    let p = menu_item(&h, "Connect consecutive points");
    h.click(p);
    assert!(h.w.const_style.connect);
    h.frames(2);
    // Session: kept and restored; an older session without it gets the default.
    let st = h.w.session_state();
    let json = serde_json::to_value(&st).unwrap();
    assert_eq!(json["const_style"]["style"], "Cross");
    let mut old = json.clone();
    old.as_object_mut().unwrap().remove("const_style");
    let old: OfdmState = serde_json::from_value(old).unwrap();
    h.w.restore_session(&old);
    assert_eq!(h.w.const_style, ConstStyle::default());
    h.w.restore_session(&st);
    assert_eq!(
        h.w.const_style,
        ConstStyle {
            style: PointStyle::Cross,
            size: 4,
            connect: true,
        }
    );
    // Every style draws without trouble.
    for (s, _) in PointStyle::ALL {
        h.w.const_style.style = s;
        h.frames(1);
    }
}

/// O-44: the points and the connecting line of a constellation box are clipped to the box,
/// also for values far outside its range (a relative value of a near-zero symbol).
#[test]
fn constellation_points_stay_inside_the_box() {
    let ctx = egui::Context::default();
    let rect = Rect::from_min_size(Pos2::new(100.0, 100.0), Vec2::splat(200.0));
    let pts = [
        Complex32::new(0.0, 0.0),
        Complex32::new(50.0, -40.0),
        Complex32::new(-30.0, 60.0),
        Complex32::new(0.5, 0.5),
    ];
    let style = ConstStyle {
        style: PointStyle::Cross,
        size: 5,
        connect: true,
    };
    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
        draw_points(ui.painter(), rect, 1.8, &pts, style);
    });
    out.textures_delta.clear();
    let mine: Vec<_> = out
        .shapes
        .iter()
        .filter(|c| {
            matches!(
                c.shape,
                egui::Shape::Path(_) | egui::Shape::LineSegment { .. }
            )
        })
        .collect();
    assert!(mine.len() > pts.len(), "line and crosses drawn");
    for c in mine {
        assert!(
            rect.contains_rect(c.clip_rect),
            "{:?} clipped to {:?}",
            c.shape,
            c.clip_rect
        );
    }
}

/// O-33 review: a restored typed reference survives only the restore's own preparation:
/// after it (or for a restore that prepares nothing) the next stale-ADP drop (a new fragment)
/// drops it as for a typed one.
#[test]
fn restored_typed_reference_survives_only_its_own_preparation() {
    let mut h = window();
    let mut st = h.w.session_state();
    st.typed_ref = Some(0.8);
    st.sel = Selection::default().with_time(0, 9600 * 10);
    // Only the preparation (an ADP result would replace the reference anyway).
    h.w.set_auto(Auto::None);
    h.w.restore_session(&st);
    assert!(h.w.typed_restored);
    h.wait("restore");
    h.frames(2);
    assert!(h.w.prep.is_some());
    assert_eq!(
        h.w.typed_ref,
        Some(0.8),
        "kept through the restore's preparation"
    );
    assert!(!h.w.typed_restored, "only that preparation");
    // The same selection: nothing to prepare, nothing to survive.
    h.w.restore_session(&st);
    assert!(h.w.prep_job.is_none());
    assert_eq!(h.w.typed_ref, Some(0.8));
    assert!(!h.w.typed_restored);
}
