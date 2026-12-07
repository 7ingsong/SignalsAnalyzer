//! Tester's key-isolation tests of U-11 (OFDM ▸ Channels keys) on the whole application in a
//! headless egui context: the channel keys reach neither the sonogram under or over the OFDM
//! window, nor a focused text field, nor an open menu; on an `sa gen` OFDM signal (test2: 30
//! π/4-DQPSK channels, LU 80 / LG 16 at 6400 Hz).

use super::*;
use crate::loader::LoadSource;
use crate::ofdm_view::{Auto, ChProbe, Tab};
use egui::{Event, Key, Modifiers, PointerButton, Pos2};
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);

type Nodes = Vec<(egui::Role, Option<String>, Option<String>, egui::Rect)>;

struct Run {
    a: SaApp,
    time: f64,
    nodes: Nodes,
}

impl Run {
    fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let ctx = self.a.ctx.clone();
        ctx.enable_accesskit();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, SCREEN)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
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
                            n.label().map(str::to_string),
                            n.value().map(str::to_string),
                            egui::Rect::from_min_max(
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

    fn button(&mut self, p: Pos2, pressed: bool) {
        self.frame(vec![Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        }]);
    }

    fn click(&mut self, p: Pos2) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        self.button(p, true);
        self.button(p, false);
        self.frames(2);
    }

    /// `n` presses of `key` (key repeats after the first) with the pointer at `p`.
    fn keys(&mut self, p: Pos2, key: Key, n: usize) {
        let mut ev = vec![Event::PointerMoved(p)];
        for i in 0..n {
            ev.push(Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: i > 0,
                modifiers: Modifiers::NONE,
            });
        }
        self.frame(ev);
        self.frame(vec![Event::Key {
            key,
            physical_key: None,
            pressed: false,
            repeat: false,
            modifiers: Modifiers::NONE,
        }]);
        self.frames(1);
    }

    /// All four channel keys, a few presses each.
    fn all_keys(&mut self, p: Pos2) {
        for k in [
            Key::ArrowRight,
            Key::ArrowLeft,
            Key::End,
            Key::Home,
            Key::ArrowRight,
        ] {
            self.keys(p, k, 3);
        }
    }

    fn probe(&self) -> ChProbe {
        self.a
            .ofdms
            .last()
            .and_then(|w| w.ch_probe())
            .expect("channel analysis")
    }

    fn top(&self) -> Option<Id> {
        let ctx = self.a.ctx.clone();
        self.a.mdi.top(&ctx)
    }

    fn raise(&mut self, id: Id) {
        let ctx = self.a.ctx.clone();
        self.a.mdi.activate(&ctx, id);
        self.frames(4);
        assert_eq!(self.top(), Some(id), "raised");
    }

    /// The sonogram's observable state: visible range, markers, its settings.
    fn sono_state(&self, doc: DocId) -> (Option<[f64; 4]>, Selection, String) {
        let s = self.a.views[&doc].sono.session_state();
        (
            s.range,
            self.a.graph.get(doc).unwrap().selection,
            format!("{:?} {:?} {:?}", s.settings, s.top_db, s.rs_text),
        )
    }
}

/// test2 opened, its sonogram with markers, an OFDM window on the Channels tab analysed.
fn setup(tag: &str) -> (Run, DocId, PathBuf) {
    let d = std::env::temp_dir().join(format!("sa-u11x-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let p = sa_gen::OfdmParams::test2().with_duration(4.0);
    let path = d.join("ofdm.wav");
    sa_io::write_wav_file_meta(
        &path,
        &sa_gen::ofdm(&p),
        6400.0,
        sa_io::WavSampleFormat::Float32,
        None,
    )
    .unwrap();
    let mut r = Run {
        a: SaApp::with_context(egui::Context::default(), None, Default::default()),
        time: 0.0,
        nodes: Vec::new(),
    };
    let n = r.a.graph.len();
    r.a.start_load(path.clone(), LoadSource::Wav(ChannelSelection::LEFT));
    let t0 = Instant::now();
    while r.a.graph.len() != n + 1 || !r.a.jobs.is_empty() {
        r.a.poll_jobs();
        assert!(t0.elapsed() < Duration::from_secs(60), "open");
        std::thread::sleep(Duration::from_millis(5));
    }
    let doc = *r.a.graph.ids().last().unwrap();
    r.frames(3);
    // Markers on the sonogram (something the keys could move).
    r.a.graph.get_mut(doc).unwrap().selection = Selection::default()
        .with_time(6400, 12800)
        .with_freq(500.0, 2500.0);
    r.frames(2);
    r.a.handle_action(doc, ViewAction::Ofdm);
    r.frames(2);
    {
        let w = r.a.ofdms.last_mut().expect("OFDM window");
        w.tab = Tab::Channels;
        w.set_auto(Auto::Channels);
    }
    let t0 = Instant::now();
    loop {
        r.frames(1);
        let w = r.a.ofdms.last_mut().unwrap();
        if w.is_settled() && w.has_channels() {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(180), "channel analysis");
        std::thread::sleep(Duration::from_millis(5));
    }
    r.frames(4);
    (r, doc, d)
}

/// The OFDM window over the sonogram: with the pointer over the Channels tab the keys select
/// channels and the sonogram under it (range, markers, settings) does not change. The
/// sonogram raised over the OFDM window: the keys with the pointer over the sonogram change
/// neither the channel nor the sonogram.
#[test]
fn keys_do_not_reach_the_sonogram_under_or_over() {
    let (mut r, doc, d) = setup("sono");
    let ofdm = Id::unique(("ofdm", r.a.ofdms.last().unwrap().id));
    let sono = Id::unique(("doc", doc.0));
    assert_eq!(r.top(), Some(ofdm), "the OFDM window opened on top");
    let before = r.sono_state(doc);
    let docs = r.a.graph.len();
    let p = r.probe();
    let over = p.plot.center();
    let ctx = r.a.ctx.clone();
    assert_eq!(ctx.layer_id_at(over).map(|l| l.id), Some(ofdm));
    r.keys(over, Key::Home, 1);
    let first = p.bins[0];
    assert_eq!(r.probe().sel_bin, Some(first));
    r.keys(over, Key::ArrowRight, 4);
    assert_eq!(r.probe().sel_bin, Some(p.bins[4]));
    r.all_keys(over);
    assert_eq!(
        r.sono_state(doc),
        before,
        "the sonogram under the OFDM window"
    );
    assert_eq!(r.a.graph.len(), docs);
    // The sonogram on top.
    r.raise(sono);
    let sel = r.probe().sel_bin;
    let plot = r.a.views[&doc].sono.last_plot();
    assert!(plot.is_positive(), "sonogram plot");
    let at = plot.center();
    assert_eq!(ctx.layer_id_at(at).map(|l| l.id), Some(sono));
    let before = r.sono_state(doc);
    r.all_keys(at);
    assert_eq!(r.probe().sel_bin, sel, "the OFDM window under the sonogram");
    assert_eq!(
        r.sono_state(doc),
        before,
        "the sonogram does not use ←/→/Home/End"
    );
    // The pointer on the sonogram where the OFDM plot lies below it.
    r.all_keys(p.plot.center());
    assert_eq!(r.probe().sel_bin, sel);
    assert_eq!(r.sono_state(doc), before);
    let _ = std::fs::remove_dir_all(&d);
}

/// A text field with the keyboard focus gets the keys, the channel cursor does not: the LS
/// field of the Channels tab in edit mode (a click on a DragValue), with the pointer then over
/// the spectrum. Esc releases the focus and the keys select channels again.
#[test]
fn keys_do_not_reach_a_focused_text_field() {
    let (mut r, _doc, d) = setup("text");
    let p = r.probe();
    let over = p.plot.center();
    r.keys(over, Key::Home, 1);
    r.keys(over, Key::ArrowRight, 2);
    let sel = r.probe().sel_bin;
    assert_eq!(sel, Some(p.bins[2]));
    let ls_before = r.a.ofdms.last().unwrap().chp.unwrap().ls;
    // The LS field of the tab's parameter row (a DragValue showing the LS).
    let ls = r
        .nodes
        .iter()
        .find(|n| {
            n.0 == egui::Role::SpinButton
                && n.2
                    .as_deref()
                    .and_then(|v| v.parse::<f64>().ok())
                    .is_some_and(|v| (v - ls_before).abs() < 0.01)
        })
        .unwrap_or_else(|| panic!("no LS field: {:?}", r.nodes))
        .3;
    r.click(ls.center());
    let ctx = r.a.ctx.clone();
    let focused = ctx.memory(|m| m.focused());
    assert!(focused.is_some(), "the DragValue is in edit mode");
    let text_node = r
        .nodes
        .iter()
        .find(|n| n.0 == egui::Role::TextInput && n.3.intersects(ls))
        .cloned();
    r.all_keys(over);
    assert_eq!(
        r.probe().sel_bin,
        sel,
        "a focused text field takes the keys"
    );
    assert_eq!(ctx.memory(|m| m.focused()), focused, "still focused");
    if let (Some(t0), Some(t1)) = (
        text_node.and_then(|n| n.2),
        r.nodes
            .iter()
            .find(|n| n.0 == egui::Role::TextInput && n.3.intersects(ls))
            .and_then(|n| n.2.clone()),
    ) {
        assert_eq!(t0, t1, "the arrows move the text cursor, not the text");
    }
    let ls_after = r.a.ofdms.last().unwrap().chp.unwrap().ls;
    assert!(
        (ls_after - ls_before).abs() < 1e-12,
        "the keys in the field changed LS {ls_before} → {ls_after}"
    );
    // Esc: no focus, the keys select channels again.
    r.keys(over, Key::Escape, 1);
    r.frames(2);
    assert_eq!(ctx.memory(|m| m.focused()), None);
    r.keys(over, Key::End, 1);
    assert_eq!(r.probe().sel_bin, p.bins.last().copied());
    let _ = std::fs::remove_dir_all(&d);
}

/// A menu of the menu bar open: with the pointer on the menu the channel keys do nothing to
/// the channel; no key runs a menu command or closes the menu.
#[test]
fn keys_do_not_reach_an_open_menu() {
    let (mut r, _doc, d) = setup("menu");
    let p = r.probe();
    let over = p.plot.center();
    r.keys(over, Key::Home, 1);
    let sel = r.probe().sel_bin;
    let file = r
        .nodes
        .iter()
        .find(|n| n.1.as_deref() == Some("File") && n.3.top() < 40.0)
        .cloned()
        .unwrap_or_else(|| panic!("no File menu: {:?}", r.nodes));
    r.click(file.3.center());
    let ctx = r.a.ctx.clone();
    assert!(egui::Popup::is_any_open(&ctx), "the File menu is open");
    // An item of the menu under the pointer.
    let item = r
        .nodes
        .iter()
        .filter(|n| n.3.top() > file.3.bottom() && n.3.left() < file.3.right() + 300.0)
        .filter(|n| {
            ctx.layer_id_at(n.3.center())
                .is_some_and(|l| l.order != egui::Order::Middle)
        })
        .map(|n| n.3.center())
        .next()
        .expect("a menu item");
    let docs = r.a.graph.len();
    let windows = r.a.mdi.windows().len();
    r.all_keys(item);
    assert_eq!(
        r.probe().sel_bin,
        sel,
        "pointer on the menu: the channel stays"
    );
    assert!(egui::Popup::is_any_open(&ctx), "the menu stays open");
    assert_eq!(r.a.graph.len(), docs);
    assert_eq!(r.a.mdi.windows().len(), windows, "no menu command ran");
    // The pointer back over the Channels tab with the menu still open.
    r.keys(over, Key::End, 1);
    let after = r.probe().sel_bin;
    eprintln!(
        "menu open, pointer over the tab: End → {after:?} (menu open: {})",
        egui::Popup::is_any_open(&ctx)
    );
    assert_eq!(r.a.graph.len(), docs);
    assert_eq!(r.a.mdi.windows().len(), windows, "no menu command ran");
    let _ = std::fs::remove_dir_all(&d);
}

/// The guide (U-11) says Esc releases the focus of a field so that the channel keys work
/// again. Esc must cancel the edit: the LS (a fractional value shown with fewer decimals)
/// stays exactly as it was.
#[test]
fn escape_from_the_ls_field_keeps_the_ls() {
    let (mut r, _doc, d) = setup("esc");
    let ls_before = r.a.ofdms.last().unwrap().chp.unwrap().ls;
    let ls = r
        .nodes
        .iter()
        .find(|n| {
            n.0 == egui::Role::SpinButton
                && n.2
                    .as_deref()
                    .and_then(|v| v.parse::<f64>().ok())
                    .is_some_and(|v| (v - ls_before).abs() < 0.01)
        })
        .unwrap_or_else(|| panic!("no LS field: {:?}", r.nodes))
        .3;
    r.click(ls.center());
    let ctx = r.a.ctx.clone();
    assert!(
        ctx.memory(|m| m.focused()).is_some(),
        "the LS field is in edit mode"
    );
    let over = r.probe().plot.center();
    r.keys(over, Key::Escape, 1);
    r.frames(2);
    assert_eq!(ctx.memory(|m| m.focused()), None, "Esc releases the focus");
    let ls_after = r.a.ofdms.last().unwrap().chp.unwrap().ls;
    assert!(
        (ls_after - ls_before).abs() < 1e-12,
        "Esc changed LS {ls_before} → {ls_after} (the shown, rounded text was applied)"
    );
    let _ = std::fs::remove_dir_all(&d);
}
