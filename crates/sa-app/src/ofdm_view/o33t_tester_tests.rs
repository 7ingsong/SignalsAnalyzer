//! Tester's O-33 / O-36 / O-31 Channels-tab tests through real egui events (one OFDM window
//! as the whole screen of a headless egui context): the Sync to pilot, Auto / Auto (blind),
//! Reset to ADP shift and Use ADP's buttons, the Virtual shift field (only a committed edit
//! makes the typed reference), no ADP result (no guard, Reset disabled), a refused correction
//! that leaves the state untouched, a cancel during Auto's restart, the next ADP result
//! dropping a typed reference, and the status line within narrow windows. Signal: sa-gen's
//! HF-modem-like OFDM (73 QPSK channels on bins 9…81, fixed pilot on bin 81, scattered
//! pilots, Br 30 Bd) at +0.8 Hz, 30 dB, 12 s; and the same without pilots (blind).

use super::*;
use egui::{Event, Modifiers, PointerButton};
use std::time::{Duration, Instant};

pub(super) const TRUE_OFFSET: f64 = 0.8;

/// Accessibility node of the last frame.
#[derive(Debug, Clone)]
pub(super) struct Node {
    pub role: egui::Role,
    pub label: Option<String>,
    pub rect: Rect,
    pub disabled: bool,
}

pub(super) struct H {
    pub ctx: egui::Context,
    pub w: OfdmWin,
    pub time: f64,
    pub width: f32,
    pub nodes: Vec<Node>,
}

impl H {
    pub fn wait(&mut self, what: &str) {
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

    pub fn frame(&mut self, events: Vec<Event>) {
        self.time += 0.03;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(
                Pos2::ZERO,
                Vec2::new(self.width, 900.0),
            )),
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
                        Some(Node {
                            role: n.role(),
                            label: n.label().or(n.value()).map(str::to_string),
                            rect: Rect::from_min_max(
                                Pos2::new(b.x0 as f32, b.y0 as f32),
                                Pos2::new(b.x1 as f32, b.y1 as f32),
                            ),
                            disabled: n.is_disabled(),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        out.drop_without_applying_deltas();
    }

    pub fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame(Vec::new());
        }
    }

    pub fn pointer(&mut self, p: Pos2, button: PointerButton) {
        self.time += 1.0;
        self.frame(vec![Event::PointerMoved(p)]);
        for pressed in [true, false] {
            self.frame(vec![Event::PointerButton {
                pos: p,
                button,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }
        self.frames(2);
    }

    pub fn click(&mut self, p: Pos2) {
        self.pointer(p, PointerButton::Primary);
    }

    pub fn find(&self, role: egui::Role, label: &str) -> Option<Node> {
        let v: Vec<&Node> = self
            .nodes
            .iter()
            .filter(|n| n.role == role && n.label.as_deref() == Some(label))
            .collect();
        assert!(v.len() <= 1, "{label}: {v:?}");
        v.first().map(|n| (*n).clone())
    }

    pub fn has_text(&self, pick: impl Fn(&str) -> bool) -> Option<String> {
        self.nodes
            .iter()
            .filter_map(|n| n.label.clone())
            .find(|l| pick(l))
    }

    /// Click the button `label` (it must be enabled) and let the window settle.
    pub fn press(&mut self, label: &str) {
        self.frames(1);
        let n = self
            .find(egui::Role::Button, label)
            .unwrap_or_else(|| panic!("no button {label}"));
        assert!(!n.disabled, "{label} is disabled");
        self.click(n.rect.center());
        self.wait(label);
        self.frames(2);
    }

    pub fn analyse_at(&mut self, offset: f64) {
        let mut q = self.w.chp.unwrap();
        q.offset_hz = offset;
        self.w.chp = Some(q);
        self.w.start_channels();
        self.wait("channels");
        self.frames(2);
    }

    pub fn offset(&self) -> f64 {
        self.w.ch.as_ref().unwrap().params.offset_hz
    }

    pub fn status(&self) -> String {
        self.w.status.clone().unwrap_or_default()
    }

    /// The Auto button's label for the current analysis.
    pub fn auto_label(&self) -> &'static str {
        if auto_is_blind(self.w.ch.as_ref().unwrap()) {
            "Auto (blind)"
        } else {
            "Auto"
        }
    }

    /// Rectangle of the Virtual shift DragValue.
    pub fn shift_field(&self) -> Rect {
        let label = self
            .nodes
            .iter()
            .find(|n| n.role == egui::Role::Label && n.label.as_deref() == Some("Virtual shift"))
            .expect("Virtual shift label")
            .rect;
        self.nodes
            .iter()
            .filter(|n| {
                n.role == egui::Role::SpinButton
                    && n.rect.min.x >= label.max.x - 1.0
                    && (n.rect.center().y - label.center().y).abs() < 6.0
            })
            .min_by(|a, b| a.rect.min.x.total_cmp(&b.rect.min.x))
            .expect("no shift field")
            .rect
    }

    pub fn key(&mut self, key: egui::Key, modifiers: Modifiers) {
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

/// The record: HF-modem-like (`pilots`) or without pilots, +0.8 Hz, 30 dB, 12 s.
pub(super) fn signal(pilots: bool) -> Signal {
    let mut p = sa_gen::OfdmParams::hf_modem_like(9600.0).with_duration(12.0);
    p.burst = None;
    p.offset_hz = TRUE_OFFSET;
    p.amp = 0.2;
    p.seed = 3;
    if !pilots {
        p.pilots.clear();
        p.scattered.clear();
    }
    let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 30.0, 9);
    Signal::new(x, 9600.0, "hf")
}

/// A window on `signal(pilots)` with the Auto chain up to the channels done, on the Channels
/// tab, `width` px wide.
pub(super) fn window_w(pilots: bool, width: f32) -> H {
    let mut w = OfdmWin::new(1, DocId(1), "hf", signal(pilots), Selection::default());
    w.set_auto(Auto::Channels);
    let mut h = H {
        ctx: egui::Context::default(),
        w,
        time: 0.0,
        width,
        nodes: Vec::new(),
    };
    h.wait("auto chain");
    assert!(h.w.error.is_none(), "{:?}", h.w.error);
    h.w.tab = Tab::Channels;
    h.frames(3);
    let a = h.w.ch.clone().unwrap();
    assert_eq!(a.channel_bins.len(), 73, "{:?}", a.channel_bins);
    h
}

pub(super) fn window() -> H {
    window_w(true, 1400.0)
}

/// Auto by its button from shifts across the grid (the exact aliases −30 / −7.5 / +7.5 / +30
/// Hz, the video's 15.43 Hz, a start within the bound) ends at the truth with 73 channels
/// and the pilot; beyond the bound the status first says it analyses again.
#[test]
fn auto_button_from_the_grid() {
    let mut h = window();
    for d in [-30.0, -7.5, 1.25, 7.5, 15.43, 30.0] {
        h.analyse_at(TRUE_OFFSET + d);
        let rf = h.w.shift_ref(h.w.ch.as_ref().unwrap()).unwrap();
        let beyond = rf.off_by(TRUE_OFFSET + d).is_some();
        h.frames(1);
        let label = h.auto_label();
        let n = h.find(egui::Role::Button, label).expect("Auto button");
        h.click(n.rect.center());
        if beyond {
            assert!(
                h.status().contains("analysing again from that shift"),
                "{d:+}: {}",
                h.status()
            );
        }
        h.wait("auto");
        h.frames(2);
        let a = h.w.ch.clone().unwrap();
        eprintln!("from {d:+}: {:+.4} ({})", h.offset(), h.status());
        assert!(
            (h.offset() - TRUE_OFFSET).abs() < 0.05,
            "from {d:+}: {:+.4} ({})",
            h.offset(),
            h.status()
        );
        assert_eq!(a.channel_bins.len(), 73, "from {d:+}");
        assert_eq!(a.pilots.iter().map(|p| p.bin).collect::<Vec<_>>(), [81]);
        assert!(
            h.status().starts_with("Auto: "),
            "from {d:+}: {}",
            h.status()
        );
    }
}

/// Without pilots the button reads "Auto (blind)" and from 7.5 / 16.23 Hz off (beyond the
/// bound: a restart at ADP's shift first) it ends at the truth.
#[test]
fn auto_blind_button_restarts() {
    let mut h = window_w(false, 1400.0);
    for d in [-7.5, 15.43] {
        h.analyse_at(TRUE_OFFSET + d);
        assert_eq!(h.auto_label(), "Auto (blind)");
        h.press("Auto (blind)");
        assert!(
            (h.offset() - TRUE_OFFSET).abs() < 0.05,
            "from {d:+}: {:+.4} ({})",
            h.offset(),
            h.status()
        );
        assert!(h.status().starts_with("Auto (blind"), "{}", h.status());
    }
}

/// Sync to pilot by its button on several bins: data (plain, scattered carrier, the lowest
/// channel), the pilot, a noise bin (not coherent: nothing changes, no re-analysis), and a
/// margin bin outside the stored bins (the button is disabled).
#[test]
fn sync_button_on_every_kind_of_bin() {
    let mut h = window();
    for b in [9, 33, 40, 80] {
        h.analyse_at(TRUE_OFFSET + 1.2);
        h.w.sel_bin = Some(b);
        h.press("Sync to pilot");
        assert!(
            h.status().starts_with(&format!(
                "Synced to pilot bin 81 (bin {b} is a data channel)"
            )),
            "{}",
            h.status()
        );
        assert!(
            (h.offset() - TRUE_OFFSET).abs() < 0.05,
            "bin {b}: {}",
            h.offset()
        );
        assert_eq!(h.w.ch.as_ref().unwrap().channel_bins.len(), 73);
    }
    h.analyse_at(TRUE_OFFSET - 1.2);
    h.w.sel_bin = Some(81);
    h.press("Sync to pilot");
    assert!(h.status().starts_with("Synced: "), "{}", h.status());
    assert!((h.offset() - TRUE_OFFSET).abs() < 0.05);
    // Noise just above the channels.
    let a = h.w.ch.clone().unwrap();
    let top = a.bin_lo + a.nbins as i64 - 1;
    let (chp, generation) = (h.w.chp, h.w.ch_gen);
    h.w.sel_bin = Some(top);
    h.press("Sync to pilot");
    assert!(h.status().contains("is not coherent"), "{}", h.status());
    assert_eq!((h.w.chp, h.w.ch_gen), (chp, generation));
    // A margin bin: disabled, a click does nothing.
    h.w.sel_bin = Some(top + 1);
    h.frames(2);
    let n = h.find(egui::Role::Button, "Sync to pilot").unwrap();
    assert!(n.disabled, "Sync to pilot enabled on a margin bin");
    let st = h.status();
    h.click(n.rect.center());
    h.wait("nothing");
    assert_eq!((h.w.chp, h.w.ch_gen, h.status()), (chp, generation, st));
}

/// A refused correction leaves everything as it was: a typed reference half a symbol rate
/// off the truth, Sync on the pilot and Auto (from a shift within that reference's bound) are
/// refused — the parameters, the analysis generation and the typed reference stay.
#[test]
fn refused_corrections_leave_the_state_untouched() {
    let mut h = window();
    let r = TRUE_OFFSET + 15.0;
    h.analyse_at(r + 0.5);
    h.w.note_typed_shift(r);
    h.frames(2);
    assert!(h.has_text(|l| l == "Reference: typed +15.80 Hz").is_some());
    let (chp, generation) = (h.w.chp, h.w.ch_gen);
    h.w.sel_bin = Some(81);
    h.press("Sync to pilot");
    assert!(
        h.status().contains("refused") && h.status().contains("the typed shift"),
        "{}",
        h.status()
    );
    assert_eq!(
        (h.w.chp, h.w.ch_gen, h.w.typed_ref),
        (chp, generation, Some(r))
    );
    h.press("Auto");
    let st = h.status();
    eprintln!("auto: {st}");
    assert!(st.contains("refused"), "{st}");
    assert_eq!(
        (h.w.chp, h.w.ch_gen, h.w.typed_ref),
        (chp, generation, Some(r))
    );
}

/// Without an ADP result for the analysed LU / LG: no reference (no guard: Sync takes the
/// smallest residual, from a shift within ±Br/2 the truth), no shift warning even far off,
/// Reset to ADP shift disabled, no "Use ADP's".
#[test]
fn no_adp_result_no_guard_reset_disabled() {
    let mut h = window();
    h.w.adp_key = None;
    h.analyse_at(TRUE_OFFSET + 9.0);
    assert!(h.w.shift_ref(h.w.ch.as_ref().unwrap()).is_none());
    assert!(
        h.has_text(|l| l.contains("off ADP's")).is_none(),
        "warning without ADP"
    );
    let n = h
        .find(egui::Role::Button, "Reset to ADP shift")
        .expect("Reset button");
    assert!(n.disabled, "Reset enabled without an ADP result");
    let generation = h.w.ch_gen;
    h.click(n.rect.center());
    h.wait("nothing");
    assert_eq!(h.w.ch_gen, generation, "Reset ran without ADP");
    assert!(h.find(egui::Role::Button, "Use ADP's").is_none());
    // Sync on a data bin: the pilot's smallest residual (9 Hz is within ±Br/2 of the truth).
    h.w.sel_bin = Some(40);
    h.press("Sync to pilot");
    assert!(
        (h.offset() - TRUE_OFFSET).abs() < 0.1,
        "{} ({})",
        h.offset(),
        h.status()
    );
}

/// Reset to ADP shift is disabled at ADP's own shift and LS without a typed reference, and
/// enabled with a typed reference even at ADP's shift.
#[test]
fn reset_enabled_only_when_it_changes_something() {
    let mut h = window();
    let r = h.w.adp.clone().unwrap();
    let p = h.w.ch.as_ref().unwrap().params;
    assert_eq!((p.offset_hz, p.ls), (r.offset_hz, r.ls));
    h.frames(2);
    assert!(
        h.find(egui::Role::Button, "Reset to ADP shift")
            .unwrap()
            .disabled
    );
    h.w.note_typed_shift(TRUE_OFFSET);
    h.frames(2);
    assert!(
        !h.find(egui::Role::Button, "Reset to ADP shift")
            .unwrap()
            .disabled
    );
    h.press("Reset to ADP shift");
    assert_eq!(h.w.typed_ref, None);
    assert!(
        h.status().starts_with("Reset to ADP shift"),
        "{}",
        h.status()
    );
}

/// Typing in the Virtual shift field: no reference while typing (the value is applied as it
/// is typed, egui's DragValue); losing the focus (a click elsewhere) commits it — the
/// reference is then the field's value; a drag makes the reference only when it ends; the
/// typed reference shows the "Reference: typed" line until Use ADP's.
#[test]
fn virtual_shift_reference_only_on_a_committed_edit() {
    let mut h = window();
    let before = h.w.chp.unwrap().offset_hz;
    let f = h.shift_field();
    h.click(f.center());
    h.key(egui::Key::A, Modifiers::COMMAND);
    h.frame(vec![Event::Text("5.5".into())]);
    h.frames(2);
    assert_eq!(h.w.typed_ref, None, "taken while typing");
    // Focus loss: Tab to the next widget.
    h.key(egui::Key::Tab, Modifiers::NONE);
    h.frames(2);
    assert_eq!(h.w.chp.unwrap().offset_hz, 5.5);
    assert_eq!(h.w.typed_ref, Some(5.5), "focus loss did not commit");
    h.press("Use ADP's");
    assert_eq!(h.w.typed_ref, None);
    assert_eq!(h.w.chp.unwrap().offset_hz, before);
    // A drag: no reference while dragging, the value at its end afterwards.
    h.frames(2);
    let f = h.shift_field();
    let p0 = f.center();
    h.time += 1.0;
    h.frame(vec![Event::PointerMoved(p0)]);
    h.frame(vec![Event::PointerButton {
        pos: p0,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    }]);
    for k in 1..=10 {
        h.frame(vec![Event::PointerMoved(
            p0 + Vec2::new(6.0 * k as f32, 0.0),
        )]);
    }
    let dragged = h.w.chp.unwrap().offset_hz;
    assert!(dragged != before, "the drag did not change the shift");
    assert_eq!(h.w.typed_ref, None, "taken during the drag");
    h.frame(vec![Event::PointerButton {
        pos: p0 + Vec2::new(60.0, 0.0),
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    }]);
    h.frames(2);
    let end = h.w.chp.unwrap().offset_hz;
    assert_eq!(h.w.typed_ref, Some(end), "end of the drag");
    let line = format!("Reference: typed {end:+.2} Hz");
    assert!(h.has_text(|l| l == line).is_some(), "no {line}");
    h.press("Use ADP's");
    assert_eq!(h.w.typed_ref, None);
    assert!(h.has_text(|l| l.starts_with("Reference: typed")).is_none());
}

/// The next ADP result drops a typed reference (REQUIREMENTS O-33: "until the next ADP
/// result").
#[test]
fn next_adp_result_drops_the_typed_reference() {
    let mut h = window();
    h.w.note_typed_shift(TRUE_OFFSET + 0.4);
    h.w.start_adp();
    h.wait("adp");
    h.frames(2);
    assert_eq!(h.w.typed_ref, None);
}

/// Cancel during Auto's restart (the re-analysis at ADP's shift): the window settles with no
/// error, and the pending Auto does not fire on the user's next, unrelated analysis. It does:
/// `auto_correct_once` stays set when the channel job is cancelled (`poll`:
/// `Taken::Cancelled => self.auto = Auto::None` only), so the next Analyze applies Auto.
#[test]
fn cancel_during_the_restart() {
    let mut h = window();
    h.analyse_at(TRUE_OFFSET - 7.5);
    h.frames(1);
    let n = h.find(egui::Role::Button, "Auto").unwrap();
    h.click(n.rect.center());
    assert!(h.status().contains("analysing again"), "{}", h.status());
    let jobs = h.w.busy_jobs();
    let (id, label, _) = jobs
        .iter()
        .find(|j| j.1.starts_with("OFDM channels"))
        .cloned()
        .expect("restart job listed");
    eprintln!("cancelling {label}");
    assert!(h.w.cancel_job(id));
    h.wait("cancel");
    h.frames(2);
    assert!(h.w.error.is_none(), "{:?}", h.w.error);
    // The user's next analysis at a shift of their own (within the bound): no Auto.
    let own = TRUE_OFFSET + 1.0;
    h.analyse_at(own);
    assert_eq!(
        h.offset(),
        own,
        "a cancelled Auto fired on the next analysis ({})",
        h.status()
    );
}

/// The status line never widens the window (O-31): long messages without spaces, with line
/// breaks, and the off-grid warning, in 1400 / 900 / 640 px windows, reach no farther right
/// than the window with a short status (and the window itself at 1400 / 900 px); the
/// constellation boxes stay as they were.
#[test]
fn status_line_never_wider_than_the_window() {
    let widest = |h: &H| {
        h.nodes
            .iter()
            .max_by(|a, b| a.rect.max.x.total_cmp(&b.rect.max.x))
            .cloned()
            .unwrap()
    };
    for width in [1400.0f32, 900.0, 640.0] {
        let mut h = window_w(true, width);
        h.w.sel_bin = Some(40);
        h.w.status = Some("Auto: ok".into());
        h.frames(3);
        let base = widest(&h);
        let boxes = (h.w.ch_rects.constellation, h.w.ch_rects.constellation_rel);
        eprintln!("{width} px, short status: widest {:?}", base);
        if width >= 900.0 {
            assert!(base.rect.max.x <= width + 1.0, "{width} px: {base:?}");
        }
        let limit = base.rect.max.x.max(width) + 1.0;
        for msg in [
            format!("Auto: {}", "x".repeat(2000)),
            format!("Synced: {}", "long status line ".repeat(60)),
            "Line one\nLine two that is also long enough ".repeat(30),
        ] {
            h.w.status = Some(msg.clone());
            h.frames(3);
            let w = widest(&h);
            assert!(
                w.rect.max.x <= limit,
                "{width} px: {w:?} (short status: {limit})"
            );
            assert_eq!(
                (h.w.ch_rects.constellation, h.w.ch_rects.constellation_rel),
                boxes,
                "{width} px: the boxes moved / shrank with a long status"
            );
        }
        // The off-grid warning (a shift far off ADP's) is truncated too.
        h.analyse_at(TRUE_OFFSET + 22.0);
        h.w.status = Some("Auto: ".to_string() + &"y".repeat(500));
        h.frames(3);
        assert!(
            h.has_text(|l| l.contains("off ADP's")).is_some(),
            "{width}: no warning"
        );
        let w = widest(&h);
        assert!(w.rect.max.x <= limit, "{width} px with the warning: {w:?}");
    }
}

/// O-42 follow-up: a blind Auto that fails also after its retry at ADP's shift (0 dB: ADP
/// works, the data's 4th power is not above noise) goes back to the user's shift (analysed
/// again there) and says so; from within the blind pull-in of ADP's there is no retry.
#[test]
fn failed_blind_retry_goes_back_to_the_users_shift() {
    let mut p = sa_gen::OfdmParams::hf_modem_like(9600.0).with_duration(12.0);
    p.burst = None;
    p.offset_hz = TRUE_OFFSET;
    p.amp = 0.2;
    p.seed = 5;
    p.pilots.clear();
    p.scattered.clear();
    let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 0.0, 106);
    let mut w = OfdmWin::new(
        1,
        DocId(1),
        "hf0",
        Signal::new(x, 9600.0, "hf0"),
        Selection::default(),
    );
    w.set_auto(Auto::Channels);
    let mut h = H {
        ctx: egui::Context::default(),
        w,
        time: 0.0,
        width: 1400.0,
        nodes: Vec::new(),
    };
    h.wait("auto chain");
    assert!(h.w.error.is_none(), "{:?}", h.w.error);
    h.w.tab = Tab::Channels;
    h.frames(3);
    let adp = h.w.adp.as_ref().unwrap().offset_hz;
    let own = adp + 1.2;
    h.analyse_at(own);
    assert_eq!(h.auto_label(), "Auto (blind)");
    h.press("Auto (blind)");
    assert!(h.w.blind_retry_from.is_none());
    assert!(
        (h.offset() - own).abs() < 1e-9,
        "{:+.4} ({})",
        h.offset(),
        h.status()
    );
    assert!(
        h.status().contains("back to the virtual shift"),
        "{}",
        h.status()
    );
    // Within the pull-in: refused at once, no re-analysis at ADP's shift.
    let near = adp + 0.2;
    h.analyse_at(near);
    let ch_gen = h.w.ch_gen;
    h.press("Auto (blind)");
    assert_eq!(h.w.ch_gen, ch_gen, "no re-analysis");
    assert!((h.offset() - near).abs() < 1e-9);
    assert!(h.status().starts_with("Auto (blind)"), "{}", h.status());
    assert!(!h.status().contains("analysing again"), "{}", h.status());
}
