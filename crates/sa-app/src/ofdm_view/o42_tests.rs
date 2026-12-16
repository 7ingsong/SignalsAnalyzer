//! O-42 (GitHub #35): Auto (blind) without pilots, Sync to pilot of a data channel without
//! pilots, the Equalised absolute constellation (toggle, points, EVM read-out, session,
//! screenshot key), and the pilot path unchanged. One OFDM window drawn as the whole screen of
//! a headless egui context, on `sa gen` OFDM signals.

use super::*;
use egui::{Event, Modifiers, PointerButton};
use std::time::{Duration, Instant};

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
}

/// test2 geometry with `modulation`, 10 s at 6400 Hz, 3.3 Hz off, 35 dB SNR, fixed pilots on
/// `pilots`; the Auto chain up to the channels done, on the Channels tab.
fn window(modulation: sa_gen::OfdmModulation, pilots: &[usize]) -> H {
    let mut p = sa_gen::OfdmParams::test2().with_duration(10.0);
    p.modulation = modulation;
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
    };
    h.wait("auto chain");
    assert!(h.w.error.is_none(), "{:?}", h.w.error);
    h.w.tab = Tab::Channels;
    h.frames(3);
    h
}

/// Without pilots the button reads Auto (blind); pressing it applies the blind correction
/// (offset, LS, rotation of `blind_correct`) and the absolute constellations get clean.
#[test]
fn auto_blind_button_corrects_a_qam_without_pilots() {
    let mut h = window(sa_gen::OfdmModulation::Qam16, &[]);
    let a = h.w.ch.clone().unwrap();
    assert!(a.pilots.is_empty() && a.service.is_none());
    assert!(h.node(egui::Role::Button, "Auto").is_none());
    let p = h
        .node(egui::Role::Button, "Auto (blind)")
        .expect("Auto (blind)");
    // The blind search ran once, in the channels job; the click only reads its result.
    assert_eq!(a.eq_cache_runs().0, 1);
    let want = a.blind_correct().expect("blind").sync;
    let before = a.evm_report(None).unwrap().static_db;
    let generation = h.w.ch_gen;
    h.click(p);
    assert_eq!(a.eq_cache_runs().0, 1, "the click ran a blind search");
    let status = h.w.status.clone().unwrap_or_default();
    assert!(status.starts_with("Auto (blind, M = 4)"), "{status}");
    let q = h.w.chp.unwrap();
    assert_eq!(
        (q.offset_hz, q.ls, q.rotation),
        (want.offset_hz, want.ls, want.rotation)
    );
    h.wait("blind auto run");
    h.frames(2);
    assert!(h.w.ch_gen > generation);
    let b = h.w.ch.clone().unwrap();
    let after = b.evm_report(None).unwrap().static_db;
    eprintln!("app Auto (blind): static EVM {before:.1} → {after:.1} dB");
    assert!(after <= -28.0, "{after:.1}");
    // Sync to pilot on a data channel without pilots: blind, from that channel.
    let sp = h.node(egui::Role::Button, "Sync to pilot").unwrap();
    h.w.sel_bin = Some(20);
    h.frames(1);
    h.click(sp);
    let status = h.w.status.clone().unwrap_or_default();
    assert!(status.starts_with("Synced (blind, M = 4)"), "{status}");
    h.wait("blind sync run");
}

/// With pilots the button stays Auto and uses the pilots (the result of `auto_correct`).
#[test]
fn auto_with_pilots_is_the_pilot_path() {
    let mut h = window(sa_gen::OfdmModulation::Qam16, &[0, 10, 20, 29]);
    let a = h.w.ch.clone().unwrap();
    assert!(a.pilots.len() >= 2, "{:?}", a.pilots);
    assert!(h.node(egui::Role::Button, "Auto (blind)").is_none());
    let p = h.node(egui::Role::Button, "Auto").expect("Auto");
    let want = a.auto_correct().unwrap();
    h.click(p);
    let status = h.w.status.clone().unwrap_or_default();
    assert!(status.starts_with("Auto: "), "{status}");
    let q = h.w.chp.unwrap();
    assert_eq!(
        (q.offset_hz, q.ls, q.rotation),
        (want.offset_hz, want.ls, want.rotation)
    );
    h.wait("pilot auto run");
}

/// The Equalised check box: the absolute box shows the equalised points of the channel over
/// First…Last, its title says so and the EVM read-out follows; the session and the screenshot
/// key carry it; the screenshot key autocorrect=1 runs the blind Auto without pilots.
#[test]
fn equalised_toggle_points_session_and_keys() {
    let mut h = window(sa_gen::OfdmModulation::Qam16, &[]);
    h.w.sel_bin = Some(15);
    h.w.const_first = Some(0);
    h.w.const_last = None;
    h.frames(2);
    assert!(!h.w.equalised);
    let plain = h.w.acc_pts.abs.clone();
    let cb = h
        .node(egui::Role::CheckBox, "Equalised")
        .expect("Equalised check box");
    h.click(cb);
    assert!(h.w.equalised);
    h.frames(2);
    let a = h.w.ch.clone().unwrap();
    let want = a.equalised_constellation(15, 1, 0, None);
    assert_eq!(h.w.acc_pts.abs, want);
    assert_ne!(h.w.acc_pts.abs, plain);
    // The EVM read-out: the channel over First…Last, equalised.
    let evm = a.channel_evm(15, true, Some((0, a.nsym))).unwrap();
    let (k, e) = h.w.evm_cache.unwrap();
    assert_eq!(k, (h.w.ch_gen, 15, 0, a.nsym - 1, true));
    assert_eq!(e, Some(evm));
    assert!(evm <= -20.0, "{evm:.1}");
    // The relative box keeps the plain values.
    let rel_plain = a.constellation(15, true, 1, 0, None);
    assert_eq!(h.w.acc_pts.rel.len(), rel_plain.len());
    // Session round trip; older sessions load with it off.
    let st = h.w.session_state();
    let json = serde_json::to_string(&st).unwrap();
    let back: OfdmState = serde_json::from_str(&json).unwrap();
    assert!(back.equalised);
    let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
    v.as_object_mut().unwrap().remove("equalised");
    let old: OfdmState = serde_json::from_value(v).unwrap();
    assert!(!old.equalised);
    h.w.restore_session(&old);
    assert!(!h.w.equalised);
    h.w.apply_kv("equalised", "1");
    assert!(h.w.equalised);
    h.w.apply_kv("equalised", "0");
    assert!(!h.w.equalised);
    // autocorrect=1 on the next result: the blind Auto.
    let want = a.blind_correct().unwrap().sync;
    h.w.apply_kv("autocorrect", "1");
    h.w.start_channels();
    h.wait("rerun");
    h.frames(1);
    let status = h.w.status.clone().unwrap_or_default();
    assert!(status.starts_with("Auto (blind, M = 4)"), "{status}");
    let q = h.w.chp.unwrap();
    assert!((q.offset_hz - want.offset_hz).abs() < 1e-9);
}

/// The blind track is computed once per channel result, in the channels job: stepping First /
/// Last or the selected channel (Equalised on or off) does not recompute it on the UI thread,
/// and every channel's running gain is computed once.
#[test]
fn stepping_first_last_does_not_recompute_the_blind_track() {
    let mut h = window(sa_gen::OfdmModulation::Qam16, &[]);
    let a = h.w.ch.clone().unwrap();
    assert!(a.track.is_none());
    assert_eq!(a.eq_cache_runs().0, 1, "prepared in the job");
    h.w.sel_bin = Some(15);
    h.w.const_last = None;
    for eq in [false, true] {
        h.w.equalised = eq;
        for first in 0..6 {
            h.w.const_first = Some(first * 7);
            h.frames(1);
        }
        h.w.sel_bin = Some(16);
        h.frames(1);
        h.w.sel_bin = Some(15);
        h.frames(1);
    }
    assert!(h.w.evm_cache.as_ref().is_some_and(|(_, e)| e.is_some()));
    let (track, gains) = h.w.ch.as_ref().unwrap().eq_cache_runs();
    assert_eq!(track, 1);
    assert_eq!(gains, 2, "one running gain per channel shown");
}

/// Sync to pilot of a channel identified as a pilot or a carrier, or of the DC carrier, is the
/// pilot sync even without detected pilots; a data channel's is blind.
#[test]
fn sync_of_pilot_like_channels_is_not_blind() {
    let h = window(sa_gen::OfdmModulation::Qam16, &[]);
    let a = h.w.ch.clone().unwrap();
    assert!(a.pilots.is_empty());
    let b = a.channel_bins[3];
    assert!(sync_is_blind(&a, Some(b)));
    let mut c = (*a).clone();
    c.dc_carrier = Some(b);
    assert!(!sync_is_blind(&c, Some(b)));
    for m in [ChannelMod::Pilot, ChannelMod::Carrier] {
        let mut c = (*a).clone();
        c.modulation
            .iter_mut()
            .find(|x| x.bin == b)
            .unwrap()
            .modulation = m;
        assert!(!sync_is_blind(&c, Some(b)), "{m:?}");
    }
    assert!(!sync_is_blind(&a, None));
}
