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
    let mut p = sa_gen::OfdmParams::hf_modem_like(9600.0).with_duration(12.0);
    p.burst = None;
    p.offset_hz = TRUE_OFFSET;
    p.amp = 0.2;
    p.seed = 3;
    let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 30.0, 9);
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
