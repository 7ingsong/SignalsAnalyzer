//! Tester's tests of the U-34 follow-up (Options ▸ Cursor marks ▸ Normal / Large) in the FSK
//! demodulator's level display, both styles, on a golden MFSK-4 signal (sa_gen → phase
//! detector): the ▶ of the outer level lines painted as before 0.10.0 (6 × 10 plain) or
//! doubled and outlined (12 × 20); a press 10 pt above the top line in the marker strip
//! grabs that line only in Large (Normal: the old 7 pt), 3 pt in both, and a drag of it
//! moves only that line; the style switched in the middle of a ▶ drag.

use super::*;
use crate::marker_tri::{MarkSize, set_mark_size};
use sa_analysis::ops::{OpKind, Operation};
use std::time::{Duration, Instant};

const WIN: Rect = Rect {
    min: Pos2::new(10.0, 10.0),
    max: Pos2::new(710.0, 470.0),
};

fn flatten(s: &egui::Shape, out: &mut Vec<egui::Shape>) {
    match s {
        egui::Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
        s => out.push(s.clone()),
    }
}

/// MFSK-4, 600 Bd, 600 Hz spacing at 48 kHz around 6 kHz, 0.5 s, after the phase detector;
/// the FSK dem window on it with 4 levels.
fn mfsk4() -> FskWin {
    let sr = 48_000.0;
    let p = sa_gen::FskParams {
        sample_rate: sr,
        carrier: 6000.0,
        shift: 600.0,
        levels: 4,
        baud: 600.0,
        len: (0.5 * sr) as usize,
        amp: 0.5,
        complex: false,
        seed: 17,
    };
    let x = sa_gen::fsk(&p);
    let tones: Vec<f64> = (0..4).map(|s| sa_gen::fsk_tone(&p, s)).collect();
    let sig = Signal::new(x, sr, "mfsk4");
    let sel = Selection::default().with_freq(tones[0] - 600.0, tones[3] + 600.0);
    let d = Operation::new(OpKind::PhaseDetector)
        .apply(&sig, &sel, &SignalParams::default(), &sa_dsp::no_progress)
        .expect("phase detector");
    let mut w = FskWin::new(
        7,
        DocId(1),
        "mfsk4",
        d.signal,
        Selection::default(),
        &d.params,
        &Shared::default(),
        4,
        None,
    );
    w.params.br = 600.0;
    w
}

struct Rig {
    ctx: egui::Context,
    time: f64,
    shapes: Vec<egui::Shape>,
}

impl Rig {
    fn new() -> Rig {
        Rig {
            ctx: egui::Context::default(),
            time: 0.0,
            shapes: Vec::new(),
        }
    }

    fn frame(&mut self, w: &mut FskWin, events: Vec<egui::Event>) {
        self.time += 0.05;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1000.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let (sp, sel) = (SignalParams::default(), Selection::default());
        let out = self.ctx.run_ui(input, |ui| {
            let mut c = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(WIN)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
            );
            w.ui(&mut c, &sp, &sel);
        });
        let mut shapes = Vec::new();
        for c in &out.shapes {
            flatten(&c.shape, &mut shapes);
        }
        self.shapes = shapes;
        out.drop_without_applying_deltas();
    }

    fn settle(&mut self, w: &mut FskWin) {
        let t0 = Instant::now();
        loop {
            self.frame(w, Vec::new());
            if w.is_settled() {
                self.frame(w, Vec::new());
                if w.is_settled() {
                    return;
                }
            }
            assert!(
                t0.elapsed() < Duration::from_secs(60),
                "window did not settle"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn disp(&self, w: &FskWin) -> Rect {
        self.ctx
            .read_response(egui::Id::unique(("fsk_disp", w.id)))
            .expect("display drawn")
            .rect
    }

    fn button(p: Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton {
            pos: p,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        }
    }

    fn press(&mut self, w: &mut FskWin, p: Pos2) {
        self.frame(w, vec![egui::Event::PointerMoved(p)]);
        self.frame(w, vec![Self::button(p, true)]);
    }

    fn move_to(&mut self, w: &mut FskWin, p: Pos2) {
        self.frame(w, vec![egui::Event::PointerMoved(p)]);
    }

    fn release(&mut self, w: &mut FskWin, p: Pos2) {
        self.frame(w, vec![Self::button(p, false)]);
        self.settle(w);
    }

    fn tris_at(&self, pts: [Pos2; 3]) -> Vec<Color32> {
        self.shapes
            .iter()
            .filter_map(|s| match s {
                egui::Shape::Path(p)
                    if p.points.len() == 3
                        && p.points
                            .iter()
                            .zip(pts.iter())
                            .all(|(a, b)| (*a - *b).length() < 0.3) =>
                {
                    Some(p.fill)
                }
                _ => None,
            })
            .collect()
    }
}

/// The value mapping of the display (frozen during a drag).
fn view(w: &FskWin) -> (f64, f64) {
    w.lv_drag
        .as_ref()
        .map_or_else(|| w.value_range(), |d| d.view)
}

fn y_of(r: Rect, v: (f64, f64), x: f64) -> f32 {
    r.bottom() - ((x - v.0) / (v.1 - v.0)) as f32 * r.height()
}

fn px(r: Rect, v: (f64, f64)) -> f64 {
    (v.1 - v.0) / f64::from(r.height())
}

/// Both styles: the painted ▶ of both outer lines; presses 10 pt / 3 pt above the top line
/// at the left edge; a 30 pt drag from 10 pt above moves only the top line in Large.
#[test]
fn fsk_level_markers_both_styles() {
    for size in [MarkSize::Normal, MarkSize::Large] {
        set_mark_size(size);
        let mut w = mfsk4();
        let mut rig = Rig::new();
        rig.settle(&mut w);
        let rect = rig.disp(&w);
        let v = view(&w);
        let l0 = w.params.lines();
        let m = l0.len();
        assert_eq!(m, 4);
        let spacing = (l0[1] - l0[0]) / px(rect, v);
        assert!(spacing > 40.0, "sparse lines: {spacing} pt");
        let s = size.level();
        for (i, what) in [(0, "bottom"), (m - 1, "top")] {
            let base = Pos2::new(rect.left(), y_of(rect, v, l0[i]));
            assert_eq!(
                rig.tris_at(s.points(base, TriDir::Right)),
                vec![MARKER],
                "{size:?} {what} ▶"
            );
            let outlines = rig.tris_at(s.outer_points(base, TriDir::Right)).len();
            match size {
                MarkSize::Normal => assert_eq!(outlines, 1, "{what}: only the fill"),
                MarkSize::Large => assert_eq!(outlines, 1, "{what}: the outline"),
            }
            let other = match size {
                MarkSize::Normal => MarkSize::Large,
                MarkSize::Large => MarkSize::Normal,
            };
            assert!(
                rig.tris_at(other.level().points(base, TriDir::Right))
                    .is_empty(),
                "{size:?} {what}: no {other:?} ▶"
            );
        }
        let ytop = y_of(rect, v, l0[m - 1]);
        for (dy, want) in [(10.0, size == MarkSize::Large), (3.0, true)] {
            let p = Pos2::new(rect.left() + 1.0, ytop - dy);
            rig.press(&mut w, p);
            let grab = w.lv_drag.as_ref().map(|d| d.grab);
            assert_eq!(
                grab == Some(LvGrab::Line(m - 1)),
                want,
                "{size:?}: {dy} pt above the top line: {grab:?}"
            );
            rig.release(&mut w, p);
        }
        // A drag from 10 pt above the top line, 30 pt up.
        let l0 = w.params.lines();
        let v = view(&w);
        let ytop = y_of(rect, v, l0[m - 1]);
        let p = Pos2::new(rect.left() + 1.0, ytop - 10.0);
        rig.press(&mut w, p);
        for k in 1..=3 {
            rig.move_to(&mut w, p - Vec2::new(0.0, 10.0 * k as f32));
        }
        rig.release(&mut w, p - Vec2::new(0.0, 30.0));
        let l = w.params.lines();
        let only_top = l[0] == l0[0] && l[m - 1] > l0[m - 1] + 25.0 * px(rect, v);
        assert_eq!(
            only_top,
            size == MarkSize::Large,
            "{size:?}: drag from 10 pt above: {l0:?} → {l:?}"
        );
    }
    set_mark_size(MarkSize::Normal);
}

/// The style switched (Large → Normal) while the top ▶ grabbed 10 pt above its line is being
/// dragged: the drag goes on (only the top line moves, to the release), the ▶ under the
/// pointer is painted in Normal during the drag.
#[test]
fn fsk_switch_style_mid_drag() {
    set_mark_size(MarkSize::Large);
    let mut w = mfsk4();
    let mut rig = Rig::new();
    rig.settle(&mut w);
    let rect = rig.disp(&w);
    let v = view(&w);
    let l0 = w.params.lines();
    let m = l0.len();
    let p = Pos2::new(rect.left() + 1.0, y_of(rect, v, l0[m - 1]) - 10.0);
    rig.press(&mut w, p);
    assert_eq!(
        w.lv_drag.as_ref().map(|d| d.grab),
        Some(LvGrab::Line(m - 1))
    );
    rig.move_to(&mut w, p - Vec2::new(0.0, 10.0));
    set_mark_size(MarkSize::Normal);
    rig.move_to(&mut w, p - Vec2::new(0.0, 20.0));
    rig.move_to(&mut w, p - Vec2::new(0.0, 30.0));
    assert_eq!(
        w.lv_drag.as_ref().map(|d| d.grab),
        Some(LvGrab::Line(m - 1)),
        "the same drag after the switch"
    );
    let v = view(&w);
    let top_now = w.params.lines()[m - 1];
    let base = Pos2::new(rect.left(), y_of(rect, v, top_now));
    assert_eq!(
        rig.tris_at(MarkSize::Normal.level().points(base, TriDir::Right)),
        vec![MARKER],
        "dragged ▶ in Normal"
    );
    assert!(
        rig.tris_at(MarkSize::Large.level().points(base, TriDir::Right))
            .is_empty()
    );
    rig.release(&mut w, p - Vec2::new(0.0, 30.0));
    let l = w.params.lines();
    assert_eq!(l[0], l0[0], "bottom line kept");
    assert!(
        l[m - 1] > l0[m - 1] + 25.0 * px(rect, v),
        "top line moved up: {l0:?} → {l:?}"
    );
    set_mark_size(MarkSize::Normal);
}
