//! Tester's O-42 (GitHub #35) workflow on the OFDM window, as a user does it: open an OFDM
//! record without pilots, run the Auto chain to Channels, press Auto (blind), select a
//! channel, tick Equalised, step First / Last with the ◀ / ▶ buttons; the painted title and
//! EVM read-out of the absolute box follow (the library's `channel_evm` over First…Last in
//! the shown mode), and nothing is recomputed (`eq_cache_runs`). Then the session round trip
//! into the window (Equalised restored and painted; an old session without the field loads
//! it off). One OFDM window drawn as the whole screen of a headless egui context.

use super::*;
use egui::{Event, Modifiers, PointerButton};
use std::time::{Duration, Instant};

struct H {
    ctx: egui::Context,
    w: OfdmWin,
    time: f64,
    /// Accessibility nodes of the last frame (role, label, rect).
    nodes: Vec<(egui::Role, Option<String>, Rect)>,
    /// Painted texts of the last frame.
    texts: Vec<String>,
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
        fn walk(s: &egui::Shape, out: &mut Vec<String>) {
            match s {
                egui::Shape::Vec(v) => v.iter().for_each(|x| walk(x, out)),
                egui::Shape::Text(t) => out.push(t.galley.text().to_string()),
                _ => {}
            }
        }
        self.texts.clear();
        for c in &out.shapes {
            walk(&c.shape, &mut self.texts);
        }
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

    /// Centres of the nodes of `role` labelled `label`, left to right.
    fn nodes_of(&self, role: egui::Role, label: &str) -> Vec<Pos2> {
        let mut v: Vec<Pos2> = self
            .nodes
            .iter()
            .filter(|(r, l, _)| *r == role && l.as_deref() == Some(label))
            .map(|n| n.2.center())
            .collect();
        v.sort_by(|a, b| a.x.total_cmp(&b.x));
        v
    }

    /// The `which` buttons (◀ / ▶) on the row of the First / Last controls, left to right
    /// (First's, then Last's).
    fn first_last_buttons(&self, which: &str) -> Vec<Pos2> {
        let first = self
            .nodes
            .iter()
            .find(|(r, l, _)| *r == egui::Role::Label && l.as_deref() == Some("First"))
            .map(|n| n.2)
            .expect("First label");
        self.nodes_of(egui::Role::Button, which)
            .into_iter()
            .filter(|p| (p.y - first.center().y).abs() < first.height())
            .collect()
    }

    fn node(&self, role: egui::Role, label: &str) -> Option<Pos2> {
        let v = self.nodes_of(role, label);
        assert!(v.len() <= 1, "{label}: {v:?}");
        v.first().copied()
    }

    /// The painted title block of the absolute constellation box.
    fn abs_title(&self) -> String {
        self.texts
            .iter()
            .find(|t| t.starts_with("Absolute"))
            .cloned()
            .unwrap_or_else(|| panic!("no absolute box title in {:?}", self.texts))
    }

    /// First / Last of the window for the current result.
    fn range(&self) -> (usize, usize) {
        let n = self.w.ch.as_ref().unwrap().nsym;
        self.w.const_range(n)
    }
}

fn window(pilots: &[usize]) -> H {
    let mut p = sa_gen::OfdmParams::test2().with_duration(10.0);
    p.modulation = sa_gen::OfdmModulation::Qam16;
    p.offset_hz = 3.3;
    p.pilots = pilots.to_vec();
    let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 35.0, 7);
    let mut w = OfdmWin::new(
        1,
        DocId(1),
        "t",
        Signal::new(x, 6400.0, "q"),
        Selection::default(),
    );
    w.set_auto(Auto::Channels);
    let mut h = H {
        ctx: egui::Context::default(),
        w,
        time: 0.0,
        nodes: Vec::new(),
        texts: Vec::new(),
    };
    h.wait("auto chain");
    assert!(h.w.error.is_none(), "{:?}", h.w.error);
    h.w.tab = Tab::Channels;
    h.frames(3);
    h
}

/// The EVM suffix the window paints for `e`.
fn evm_text(e: f64) -> String {
    format!(", EVM {e:.1} dB")
}

/// The whole user workflow (see the module docs).
#[test]
fn blind_auto_equalised_first_last_workflow() {
    let mut h = window(&[]);
    // Auto (blind).
    let p = h
        .node(egui::Role::Button, "Auto (blind)")
        .expect("Auto (blind) button");
    let a0 = h.w.ch.clone().unwrap();
    let before = a0.evm_report(None).unwrap().static_db;
    let generation = h.w.ch_gen;
    h.click(p);
    h.wait("blind auto");
    h.frames(2);
    assert!(h.w.ch_gen > generation, "no new channel result");
    let status = h.w.status.clone().unwrap_or_default();
    assert!(status.starts_with("Auto (blind, M = 4)"), "{status}");
    let a = h.w.ch.clone().unwrap();
    let g1 = h.w.ch_gen;
    let after = a.evm_report(None).unwrap().static_db;
    eprintln!("workflow: static EVM {before:.1} → {after:.1} dB");
    assert!(after <= -28.0, "{after:.1}");
    // Still no pilots: the button still reads Auto (blind); a second press moves (almost)
    // nothing.
    assert!(h.node(egui::Role::Button, "Auto (blind)").is_some());
    let s2 = a.blind_correct().unwrap();
    assert!(s2.sync.residual_hz.abs() < 2e-3, "{:?}", s2.sync);
    // Select a channel, a range First…Last.
    let bin = a.channel_bins[11];
    h.w.sel_bin = Some(bin);
    h.w.const_first = Some(100);
    h.w.const_last = Some(400);
    h.frames(2);
    let t = h.abs_title();
    assert!(t.starts_with("Absolute\n"), "{t}");
    let st = a.channel_evm(bin, false, Some((100, 401))).unwrap();
    assert!(t.ends_with(&evm_text(st)), "{t} vs static {st:.1}");
    // Tick Equalised.
    let runs0 = a.eq_cache_runs();
    assert_eq!(runs0.0, 1, "blind track prepared in the channels job");
    let cb = h
        .node(egui::Role::CheckBox, "Equalised")
        .expect("Equalised check box");
    h.click(cb);
    assert!(h.w.equalised);
    h.frames(1);
    let t = h.abs_title();
    assert!(t.starts_with("Absolute (equalised)\n"), "{t}");
    let eq = a.channel_evm(bin, true, Some((100, 401))).unwrap();
    assert!(t.ends_with(&evm_text(eq)), "{t} vs equalised {eq:.1}");
    assert!(eq <= -25.0, "{eq:.1}");
    let runs1 = a.eq_cache_runs();
    assert_eq!(runs1, (1, runs0.1 + 1), "one running gain for the channel");
    // Step First ▶ ×3 and Last ◀ ×2 with the buttons: the read-out follows the range.
    for (which, idx, times) in [("▶", 0usize, 3usize), ("◀", 1, 2)] {
        for _ in 0..times {
            let b = h.first_last_buttons(which);
            assert_eq!(b.len(), 2, "{which}: {b:?}");
            let r0 = h.range();
            h.click(b[idx]);
            let r1 = h.range();
            assert_ne!(r0, r1, "{which} did not step");
            let (f, l) = r1;
            let t = h.abs_title();
            let want = a.channel_evm(bin, true, Some((f, l + 1))).unwrap();
            assert!(t.ends_with(&evm_text(want)), "{f}…{l}: {t} vs {want:.1}");
            assert!(
                t.contains(&format!("\n{} points", l - f + 1)),
                "{f}…{l}: {t}"
            );
        }
    }
    assert_eq!(h.range(), (103, 398));
    assert_eq!(
        h.w.ch.as_ref().unwrap().eq_cache_runs(),
        runs1,
        "recomputed"
    );
    // Equalised off: the static read-out of the same range, still nothing recomputed.
    h.click(cb);
    assert!(!h.w.equalised);
    h.frames(1);
    let t = h.abs_title();
    assert!(t.starts_with("Absolute\n"), "{t}");
    let st = a.channel_evm(bin, false, Some((103, 399))).unwrap();
    assert!(t.ends_with(&evm_text(st)), "{t} vs {st:.1}");
    assert_eq!(h.w.ch.as_ref().unwrap().eq_cache_runs(), runs1);
    assert_eq!(h.w.ch_gen, g1, "no new channel job");
    // Session: ticked, saved; unticked; restored → ticked and painted so.
    h.click(cb);
    let saved = serde_json::to_string(&h.w.session_state()).unwrap();
    h.click(cb);
    assert!(!h.w.equalised);
    let st: OfdmState = serde_json::from_str(&saved).unwrap();
    h.w.restore_session(&st);
    assert!(h.w.equalised);
    h.wait("restored");
    h.frames(2);
    assert_eq!(h.w.sel_bin, Some(bin));
    let t = h.abs_title();
    assert!(t.starts_with("Absolute (equalised)\n"), "{t}");
    let c = h.w.ch.clone().unwrap();
    let (f, l) = h.range();
    let want = c.channel_evm(bin, true, Some((f, l + 1))).unwrap();
    assert!(t.ends_with(&evm_text(want)), "{t} vs {want:.1}");
    // An old session (no "equalised" field) restores it off.
    let mut v: serde_json::Value = serde_json::from_str(&saved).unwrap();
    v.as_object_mut().unwrap().remove("equalised").unwrap();
    let old: OfdmState = serde_json::from_value(v).unwrap();
    h.w.restore_session(&old);
    assert!(!h.w.equalised);
}

/// With pilots the window offers Auto (not blind) and Sync to pilot of a pilot is the pilot
/// sync; the Equalised read-out rests on the pilot track and the pilot channel equalises on
/// one point (its EVM low).
#[test]
fn equalised_with_pilots_in_the_window() {
    let mut h = window(&[0, 10, 20, 29]);
    let a = h.w.ch.clone().unwrap();
    assert!(a.pilots.len() >= 2, "{:?}", a.pilots);
    assert!(h.node(egui::Role::Button, "Auto (blind)").is_none());
    let pb = a.pilots[0].bin;
    assert!(!sync_is_blind(&a, Some(pb)));
    h.w.sel_bin = Some(pb);
    h.w.const_first = Some(0);
    h.w.const_last = None;
    h.w.equalised = true;
    h.frames(2);
    let t = h.abs_title();
    let e = a.channel_evm(pb, true, Some((0, a.nsym))).unwrap();
    assert!(t.ends_with(&evm_text(e)), "{t} vs {e:.1}");
    assert!(e < -25.0, "pilot equalised EVM {e:.1}");
    assert_eq!(
        a.equalised_channel(pb).unwrap().reference,
        sa_analysis::ofdm::channels::EqReference::Pilot
    );
    // No blind track with a pilot track.
    assert_eq!(a.eq_cache_runs().0, 0, "{:?}", a.eq_cache_runs());
}
