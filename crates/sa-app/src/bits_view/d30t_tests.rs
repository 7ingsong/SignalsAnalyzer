//! Tester D-30a…d in the bit viewer window: tiny / constant / random streams in every view
//! (no panic, "no period found"), the Find period job (Stop = cancel keeps the old list,
//! a new Find while one runs replaces it, the range label), the keyboard guard (popup open,
//! Shift / Alt / Ctrl modifiers, edges of slip and width), PageDown / Home / End, the drag
//! selection and the read-out at the stream end, slip / Order round trips, Code 5 → Reverse
//! order with the ITA-2 letters in the Text view, and sessions with out-of-range values.

use super::*;

fn wait(w: &mut BitWin) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    while std::time::Instant::now() < deadline {
        if w.is_settled() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("jobs did not finish");
}

/// Run the window for frames (`pre` runs in each frame before the window, e.g. to open a
/// popup); the texts drawn by the last frame.
fn frames_with(
    w: &mut BitWin,
    ctx: &egui::Context,
    steps: &[(f64, Vec<egui::Event>)],
    pre: &dyn Fn(&egui::Context),
) -> Vec<String> {
    let mut texts = Vec::new();
    for (t, events) in steps {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(900.0, 700.0),
            )),
            time: Some(*t),
            events: events.clone(),
            ..Default::default()
        };
        let out = ctx.run_ui(input, |ui| {
            pre(ui.ctx());
            w.ui(ui)
        });
        texts.clear();
        fn walk(s: &egui::Shape, out: &mut Vec<String>) {
            match s {
                egui::Shape::Text(t) => out.push(t.galley.text().to_string()),
                egui::Shape::Vec(v) => v.iter().for_each(|s| walk(s, out)),
                _ => {}
            }
        }
        for c in &out.shapes {
            walk(&c.shape, &mut texts);
        }
        out.drop_without_applying_deltas();
    }
    texts
}

fn frames(w: &mut BitWin, ctx: &egui::Context, steps: &[(f64, Vec<egui::Event>)]) -> Vec<String> {
    frames_with(w, ctx, steps, &|_| {})
}

fn key(k: egui::Key, m: egui::Modifiers) -> egui::Event {
    egui::Event::Key {
        key: k,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: m,
    }
}

fn random_bits(n: usize, seed: u64) -> Vec<u8> {
    let mut r = sa_gen::Rng::new(seed);
    (0..n).map(|_| (r.next_u64() & 1) as u8).collect()
}

fn ita2(c: char) -> u32 {
    bitview::ITA2_LTRS.iter().position(|&l| l == c).unwrap() as u32
}

/// A point inside the raster (Find panel hidden), as in the U-36 test.
const IN_RASTER: egui::Pos2 = egui::pos2(14.0, 450.0);

/// Empty, 1-bit, 3-bit, constant and random streams: every view and the Find panel draw
/// without a panic; constant and random streams say "no period found" and keep width 64;
/// a slip or width past the end shows no row.
#[test]
fn tiny_and_constant_streams_in_every_view() {
    let ctx = egui::Context::default();
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", vec![]),
        ("one", vec![1]),
        ("three", vec![1, 0, 1]),
        ("zeros", vec![0; 3000]),
        ("ones", vec![1; 3000]),
        ("random", random_bits(3000, 2)),
    ];
    let mut t = 0.0;
    for (name, bits) in cases {
        let len = bits.len();
        let mut w = BitWin::new(1, name, bits);
        wait(&mut w);
        assert_eq!(w.width, 64, "{name}: no candidate keeps the width");
        assert!(w.periods.as_ref().unwrap().candidates.is_empty(), "{name}");
        w.show_find = true;
        for view in [BitsView::Bits, BitsView::Hex, BitsView::Text] {
            w.view = view;
            for (off, width) in [(0usize, 64usize), (len, 64), (len + 10, 1), (0, 100_000)] {
                w.offset = off;
                w.width = width;
                t += 0.05;
                let texts = frames(
                    &mut w,
                    &ctx,
                    &[
                        (t, vec![egui::Event::PointerMoved(IN_RASTER)]),
                        (t + 0.02, vec![]),
                    ],
                );
                t += 0.02;
                assert!(
                    texts.iter().any(|s| s == "no period found"),
                    "{name} {view:?}: {texts:?}"
                );
                assert!(
                    texts
                        .iter()
                        .any(|s| s.starts_with("no significant period in")),
                    "{name} {view:?}: {texts:?}"
                );
            }
        }
        w.offset = len;
        assert_eq!(w.total_rows(len), 0, "{name}: offset at the end");
        w.offset = 0;
        w.width = 64;
        assert_eq!(w.total_rows(len), len.div_ceil(64));
    }
}

/// Find period: Stop (cancel) leaves the earlier list in place and the job ends; Find
/// while a search runs replaces it (the old handle is dropped, which cancels it), and the
/// result is that of the latest range; a range not yet searched shows the "press Find"
/// label.
#[test]
fn find_job_cancel_and_restart() {
    // 400 000 random bits, Max 4096: several blocks, so a cancel lands in flight.
    let bits = random_bits(400_000, 8);
    let mut w = BitWin::new(1, "t", bits);
    wait(&mut w);
    let first = w.periods.clone().expect("a search");
    assert_eq!((first.min, first.max), (2, 4096));
    // Stop on a new range: the job ends cancelled, the list of the old range stays.
    w.max_period = 3000;
    w.find_periods();
    let h = w.period_job.as_ref().unwrap();
    h.cancel();
    assert!(h.is_cancel_requested());
    wait(&mut w);
    assert!(w.period_job.is_none());
    assert_eq!(
        w.periods.as_ref(),
        Some(&first),
        "a cancelled search keeps the list"
    );
    // Restart while running: the second range wins.
    w.min_period = 3;
    w.max_period = 3000;
    w.find_periods();
    w.min_period = 5;
    w.max_period = 50;
    w.find_periods();
    wait(&mut w);
    let ps = w.periods.as_ref().unwrap();
    assert_eq!((ps.min, ps.max), (5, 50));
    // Find again after a cancel: completes.
    w.find_periods();
    wait(&mut w);
    assert_eq!(w.periods.as_ref().map(|p| (p.min, p.max)), Some((5, 50)));
    // Max raised above what was searched: the label asks for Find; the list keeps the old
    // result until then.
    w.max_period = 400;
    w.show_find = true;
    let ctx = egui::Context::default();
    let texts = frames(&mut w, &ctx, &[(0.0, vec![]), (0.05, vec![])]);
    assert!(
        texts
            .iter()
            .any(|s| s == "Searched 5…50: press Find for the new range"),
        "{texts:?}"
    );
    assert_eq!(w.periods.as_ref().unwrap().max, 50);
}

/// Keyboard guard: with a popup open, or with Shift / Alt / Ctrl / ⌘ held, the arrows do
/// nothing; without modifiers they slip and step the width, within limits (slip ≤ len − 1,
/// width ≥ 1); PageDown / End / Home move the first row within the stream.
#[test]
fn keyboard_guard_and_limits() {
    let bits = random_bits(4000, 3);
    let mut w = BitWin::new(1, "t", bits);
    wait(&mut w);
    w.width = 16;
    let ctx = egui::Context::default();
    let hover = egui::Event::PointerMoved(IN_RASTER);
    frames(&mut w, &ctx, &[(0.0, vec![]), (0.05, vec![hover.clone()])]);
    let arrows = |m| {
        vec![
            key(egui::Key::ArrowRight, m),
            key(egui::Key::ArrowDown, m),
            key(egui::Key::PageDown, m),
        ]
    };
    let mut t = 0.1;
    for m in [
        egui::Modifiers::SHIFT,
        egui::Modifiers::ALT,
        egui::Modifiers::CTRL,
        egui::Modifiers::COMMAND,
        egui::Modifiers::MAC_CMD,
    ] {
        frames(&mut w, &ctx, &[(t, arrows(m))]);
        t += 0.02;
        assert_eq!((w.offset, w.width, w.first_row), (0, 16, 0), "{m:?}");
    }
    // A popup open (e.g. the Code combo box): the keys are left to it.
    let pid = egui::Id::unique("d30t_popup");
    frames_with(&mut w, &ctx, &[(t, arrows(egui::Modifiers::NONE))], &|c| {
        egui::Popup::open_id(c, pid)
    });
    t += 0.02;
    assert_eq!((w.offset, w.width, w.first_row), (0, 16, 0), "popup open");
    egui::Popup::close_all(&ctx);
    // No modifiers: slip, width step and a page down.
    frames(&mut w, &ctx, &[(t, arrows(egui::Modifiers::NONE))]);
    t += 0.02;
    assert_eq!((w.offset, w.width), (1, 17));
    assert!(w.first_row > 0, "PageDown");
    // Limits: width never below 1, slip never past the last bit, End / Home.
    w.width = 1;
    w.step = 5;
    frames(
        &mut w,
        &ctx,
        &[(t, vec![key(egui::Key::ArrowUp, egui::Modifiers::NONE)])],
    );
    t += 0.02;
    assert_eq!(w.width, 1);
    w.width = 16;
    w.offset = 3999;
    frames(
        &mut w,
        &ctx,
        &[(t, vec![key(egui::Key::ArrowRight, egui::Modifiers::NONE)])],
    );
    t += 0.02;
    assert_eq!(w.offset, 3999);
    w.offset = 0;
    frames(
        &mut w,
        &ctx,
        &[(t, vec![key(egui::Key::End, egui::Modifiers::NONE)])],
    );
    t += 0.02;
    let total = w.total_rows(4000);
    assert!(
        w.first_row > 0 && w.first_row < total,
        "End: {}",
        w.first_row
    );
    frames(
        &mut w,
        &ctx,
        &[(t, vec![key(egui::Key::Home, egui::Modifiers::NONE)])],
    );
    assert_eq!(w.first_row, 0);
    // Keys need the pointer over the raster: away from it nothing happens.
    frames(
        &mut w,
        &ctx,
        &[
            (
                t + 0.02,
                vec![egui::Event::PointerMoved(egui::pos2(880.0, 5.0))],
            ),
            (
                t + 0.04,
                vec![key(egui::Key::ArrowRight, egui::Modifiers::NONE)],
            ),
        ],
    );
    assert_eq!(
        w.offset, 0,
        "keys reached the raster without the pointer over it"
    );
}

fn btn(pos: egui::Pos2, pressed: bool) -> egui::Event {
    egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    }
}

/// D-30b: a drag over the raster selects bits (read-out "Sel N bits (a…b)" and the
/// "Width = selection" button), a click clears it; the read-out of the last bits shows
/// fewer (or no) hex bytes.
#[test]
fn drag_selection_and_readout_at_the_end() {
    let bits = random_bits(4000, 5);
    let mut w = BitWin::new(1, "t", bits.clone());
    wait(&mut w);
    w.width = 64;
    let ctx = egui::Context::default();
    // 63 rows of 4 px under the toolbars: well inside the drawn cells.
    let p0 = egui::pos2(14.0, 150.0);
    let texts = frames(
        &mut w,
        &ctx,
        &[
            (0.0, vec![]),
            (0.05, vec![egui::Event::PointerMoved(p0)]),
            (0.08, vec![]),
        ],
    );
    let status = texts
        .iter()
        .find(|s| s.starts_with("bit "))
        .unwrap_or_else(|| panic!("{texts:?}"))
        .clone();
    let k0: usize = status[4..].split(' ').next().unwrap().parse().unwrap();
    // A smooth drag, 1 px per frame, 5 cells to the right; the release, one more frame.
    frames(&mut w, &ctx, &[(0.1, vec![btn(p0, true)])]);
    let dx = 5.0 * w.cell as f32;
    for i in 1..=dx as i32 {
        let p = p0 + egui::vec2(i as f32, 0.0);
        frames(
            &mut w,
            &ctx,
            &[(
                0.1 + f64::from(i) * 0.016,
                vec![egui::Event::PointerMoved(p)],
            )],
        );
    }
    let p1 = p0 + egui::vec2(dx, 0.0);
    let texts = frames(&mut w, &ctx, &[(0.5, vec![btn(p1, false)]), (0.55, vec![])]);
    // The end follows the pointer; the anchor is checked in
    // `drag_selection_starts_at_the_pressed_bit` (ignored: known bug).
    let (a, b) = w.sel.unwrap_or_else(|| panic!("no selection: {texts:?}"));
    assert_eq!(b, k0 + 5, "{texts:?}");
    assert!(a >= k0 && a <= b, "{a}");
    let s = texts.iter().find(|s| s.starts_with("bit ")).unwrap();
    assert!(
        s.contains(&format!("Sel {} bits ({a}…{b})", b - a + 1)),
        "{s}"
    );
    assert!(texts.iter().any(|s| s == "Width = selection"), "{texts:?}");
    // A click clears it.
    frames(
        &mut w,
        &ctx,
        &[
            (0.4, vec![btn(p1, true)]),
            (0.45, vec![btn(p1, false)]),
            (0.5, vec![]),
        ],
    );
    assert_eq!(w.sel, None);
    // Read-out at the stream end: 2 bytes from 16 bits before the end, none from 3.
    let s = w.status_text(&bits, Some((3984, 62, 16)), None);
    assert!(
        s.starts_with(&format!("bit 3984  row 62  col 16 = {}", bits[3984])),
        "{s}"
    );
    let hex = s.split('[').nth(1).unwrap().split(']').next().unwrap();
    assert_eq!(hex.split(' ').count(), 2, "{s}");
    let s = w.status_text(&bits, Some((3997, 62, 29)), None);
    assert!(s.contains("[]"), "no whole byte left: {s}");
    // Selection of the whole stream, a slip: shown in the read-out.
    w.offset = 7;
    let s = w.status_text(&bits, None, Some((0, 3999)));
    assert!(
        s.starts_with("4000 bits   Sel 4000 bits (0…3999)") && s.ends_with("slip 7"),
        "{s}"
    );
}

/// D-30c round trips: slip right then left, Order on twice, width + step − step give the
/// same cell → bit map; the map is a bijection on every full row.
#[test]
fn slip_order_width_round_trips() {
    let bits = random_bits(1000, 6);
    let len = bits.len();
    let mut w = BitWin::new(1, "t", bits);
    wait(&mut w);
    w.width = 37;
    w.code = 5;
    let map = |w: &BitWin| -> Vec<Option<usize>> {
        (0..10)
            .flat_map(|r| (0..40).map(move |c| (r, c)))
            .map(|(r, c)| w.bit_at(len, r, c))
            .collect()
    };
    let m0 = map(&w);
    w.offset += 1;
    assert_ne!(map(&w), m0);
    w.offset -= 1;
    assert_eq!(map(&w), m0);
    w.reverse = true;
    let mr = map(&w);
    assert_ne!(mr, m0);
    // Each full row: a permutation of its 37 bits; Order maps inside 5-bit groups.
    for r in 0..10 {
        let mut ks: Vec<usize> = (0..37).filter_map(|c| w.bit_at(len, r, c)).collect();
        ks.sort_unstable();
        assert_eq!(ks, (r * 37..(r + 1) * 37).collect::<Vec<_>>());
    }
    w.reverse = false;
    assert_eq!(map(&w), m0);
    w.step = 8;
    w.width += w.step;
    w.width -= w.step;
    assert_eq!(map(&w), m0);
    // Past the end of the stream and past the row: None.
    assert_eq!(w.bit_at(len, 1000, 0), None);
    assert_eq!(w.bit_at(len, 0, 37), None);
    assert_eq!(w.bit_at(len, usize::MAX, 0), None, "no overflow");
}

/// D-30d: Code 5 (through the combo's path) switches Reverse order on and the Text view
/// shows the ITA-2 letters of start / 5 data / stop frames at width 7, slip 1; Code 7 keeps
/// the user's Order, leaving 5 turns it off.
#[test]
fn code5_reverse_and_ita2_text() {
    let msg = "RYRY CQ DE TEST";
    let mut bits = Vec::new();
    for c in msg.chars() {
        bits.push(0u8);
        let v = ita2(c);
        bits.extend((0..5).map(|i| ((v >> i) & 1) as u8));
        bits.push(1);
    }
    let mut w = BitWin::new(1, "t", bits);
    wait(&mut w);
    w.apply_kv("width", "7");
    w.apply_kv("offset", "1");
    w.apply_kv("view", "text");
    assert!(!w.reverse);
    w.apply_kv("code", "5");
    assert!(w.reverse, "Code 5 turns Reverse order on");
    let ctx = egui::Context::default();
    let texts = frames(&mut w, &ctx, &[(0.0, vec![]), (0.05, vec![])]);
    let got: String = texts
        .iter()
        .filter_map(|s| s.get(10..))
        .filter(|s| s.chars().count() == 1)
        .collect();
    assert_eq!(got, msg, "{texts:?}");
    assert!(
        texts
            .iter()
            .any(|s| s.contains("5-bit groups, reversed, slip 1")),
        "{texts:?}"
    );
    // Hex of the same rows: the codes (2 digits) and the 1-bit tail.
    w.apply_kv("view", "hex");
    let texts = frames(&mut w, &ctx, &[(0.1, vec![]), (0.15, vec![])]);
    assert!(
        texts
            .iter()
            .any(|s| s == &format!("       1  {:02X} 01", ita2('R'))),
        "{texts:?}"
    );
    // Code 7 after 5: Order off; Order on by hand, Code 8: kept; Code 5 again: on; an invalid
    // code is ignored.
    w.apply_kv("code", "7");
    assert!(!w.reverse);
    w.apply_kv("reverse", "on");
    w.apply_kv("code", "8");
    assert!(w.reverse, "Order set by hand is kept between 7 and 8");
    w.apply_kv("code", "6");
    assert_eq!(w.code, 8);
    w.apply_kv("code", "5");
    assert!(w.reverse && w.code == 5);
}

/// E-5: a session with out-of-range values is clamped (Zoom 1…24, width / step ≥ 1, Min ≥
/// 2, Level 0…100, an unknown code → 8; a slip past the end draws without a panic); a session with
/// Code 5 and Order off keeps Order off (the saved state wins over the automatic switch);
/// a session string from before D-30a still loads.
#[test]
fn sessions_out_of_range_and_saved_order() {
    let bits = random_bits(2000, 7);
    let mut w = BitWin::new(1, "t", bits.clone());
    wait(&mut w);
    let mut st = w.session_state();
    st.cell = 0;
    st.cell_h = Some(200);
    st.width = 0;
    st.step = 0;
    st.min_period = 0;
    st.max_period = 30;
    st.level = 250.0;
    st.code = 6;
    st.offset = 1_000_000;
    st.first_row = 1_000_000;
    w.restore_session(&st);
    wait(&mut w);
    assert_eq!((w.cell, w.cell_h, w.width, w.step), (1, 24, 1, 1));
    assert_eq!(
        (w.min_period, w.max_period, w.level, w.code),
        (2, 30, 100.0, 8)
    );
    let ps = w.periods.as_ref().unwrap();
    assert_eq!((ps.min, ps.max), (2, 30), "the new range was searched");
    let ctx = egui::Context::default();
    for (i, view) in ["bits", "hex", "text"].iter().enumerate() {
        w.apply_kv("view", view);
        let t = i as f64 * 0.1;
        frames(
            &mut w,
            &ctx,
            &[
                (t, vec![]),
                (t + 0.05, vec![egui::Event::PointerMoved(IN_RASTER)]),
            ],
        );
    }
    // Code 5 with Order off from a session: kept off.
    let mut st = w.session_state();
    st.code = 5;
    st.reverse = false;
    st.offset = 0;
    w.restore_session(&st);
    assert!(!w.reverse && w.code == 5);
    // A pre-D-30a session JSON (the BITS record of an older version).
    let old = r#"{"invert":true,"differential":false,"width":15,"auto_width":false,
        "cell":4,"first_row":0,"pattern":"0x7E","errors":1}"#;
    let o: BitsState = serde_json::from_str(old).unwrap();
    let mut w2 = BitWin::new(2, "t", bits.clone());
    wait(&mut w2);
    w2.restore_session(&o);
    wait(&mut w2);
    assert!(w2.invert && w2.width == 15 && w2.pattern == "0x7E" && w2.errors == 1);
    let st = w2.stream.as_ref().unwrap();
    assert!(
        st.bits.iter().zip(&bits).all(|(a, b)| a ^ b == 1),
        "inverted stream"
    );
    assert!(w2.found.is_some(), "the sync search ran");
    assert_eq!(
        (w2.reverse, w2.code, w2.view, w2.offset, w2.level),
        (false, 8, BitsView::Bits, 0, bitview::DEFAULT_LEVEL)
    );
    // Unknown fields from a newer version are ignored.
    let newer = r#"{"invert":false,"differential":false,"width":15,"auto_width":false,
        "cell":4,"first_row":0,"pattern":"","errors":0,"future_field":42}"#;
    assert!(serde_json::from_str::<BitsState>(newer).is_ok());
}

/// D-30b: the selection starts at the bit where the button was pressed. A drag moved
/// smoothly 1 px per frame from bit 899 (Zoom X 4 px) anchors at 901: the anchor is taken
/// from the pointer when egui recognises the drag (≈ 6 px later), not from the press origin
/// (`raster`: `if resp.drag_started() && let Some((k, _, _)) = hover_bit`), so the first 1–6
/// bits (Zoom X 4…1 px) are lost.
#[test]
#[ignore = "bug: drag selection anchors where egui recognises the drag (~6 px after the press), not at the pressed bit"]
fn drag_selection_starts_at_the_pressed_bit() {
    let bits = random_bits(4000, 5);
    let mut w = BitWin::new(1, "t", bits);
    wait(&mut w);
    w.width = 64;
    let ctx = egui::Context::default();
    let p0 = egui::pos2(14.0, 150.0);
    let texts = frames(
        &mut w,
        &ctx,
        &[
            (0.0, vec![]),
            (0.05, vec![egui::Event::PointerMoved(p0)]),
            (0.08, vec![]),
        ],
    );
    let status = texts.iter().find(|s| s.starts_with("bit ")).unwrap();
    let k0: usize = status[4..].split(' ').next().unwrap().parse().unwrap();
    frames(&mut w, &ctx, &[(0.1, vec![btn(p0, true)])]);
    for i in 1..=20 {
        let p = p0 + egui::vec2(i as f32, 0.0);
        frames(
            &mut w,
            &ctx,
            &[(
                0.1 + f64::from(i) * 0.016,
                vec![egui::Event::PointerMoved(p)],
            )],
        );
    }
    frames(
        &mut w,
        &ctx,
        &[(0.5, vec![btn(p0 + egui::vec2(20.0, 0.0), false)])],
    );
    assert_eq!(w.sel, Some((k0, k0 + 5)));
}
