//! Tester D-33 in the bit viewer window, driven by clicks and keys in egui frames: the
//! Decoder… toggle, every setting re-decoding, Stop → "decoding stopped" / "out of date" →
//! Decode, the viewer's Invert / Differential feeding the decoder, Auto by click (found and
//! nothing found), a click in the text selecting the character's bits, the text cursor
//! moving the selection, the keyboard guard while the text has the focus, Copy / Save… of a
//! text longer than the panel shows, and sessions (restore decodes with the saved
//! settings; old and broken session values).

use super::*;
use sa_analysis::fsk::async_decode::{self as ad, Figures, Parity};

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

/// Texts drawn by a frame with their screen rectangles, and the platform output commands.
struct Drawn {
    texts: Vec<(String, egui::Rect, Arc<egui::Galley>, egui::Pos2)>,
    commands: Vec<egui::OutputCommand>,
}

impl Drawn {
    fn has(&self, s: &str) -> bool {
        self.texts.iter().any(|t| t.0 == s)
    }

    fn contains(&self, s: &str) -> bool {
        self.texts.iter().any(|t| t.0.contains(s))
    }

    /// Centre of the (last drawn) text equal to `s`.
    fn at(&self, s: &str) -> egui::Pos2 {
        self.texts
            .iter()
            .rev()
            .find(|t| t.0 == s)
            .unwrap_or_else(|| {
                panic!(
                    "no text {s:?} in {:?}",
                    self.texts.iter().map(|t| &t.0).collect::<Vec<_>>()
                )
            })
            .1
            .center()
    }
}

fn frame(w: &mut BitWin, ctx: &egui::Context, t: f64, events: Vec<egui::Event>) -> Drawn {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1100.0, 800.0),
        )),
        time: Some(t),
        events,
        ..Default::default()
    };
    let out = ctx.run_ui(input, |ui| w.ui(ui));
    let mut texts = Vec::new();
    fn walk(s: &egui::Shape, out: &mut Vec<(String, egui::Rect, Arc<egui::Galley>, egui::Pos2)>) {
        match s {
            egui::Shape::Text(t) => out.push((
                t.galley.text().to_string(),
                t.galley.rect.translate(t.pos.to_vec2()),
                t.galley.clone(),
                t.pos,
            )),
            egui::Shape::Vec(v) => v.iter().for_each(|s| walk(s, out)),
            _ => {}
        }
    }
    for c in &out.shapes {
        walk(&c.shape, &mut texts);
    }
    let commands = out.platform_output.commands.clone();
    out.drop_without_applying_deltas();
    Drawn { texts, commands }
}

/// A clock for the frames of one context.
struct Clock(f64);

impl Clock {
    fn next(&mut self) -> f64 {
        self.0 += 0.05;
        self.0
    }
}

fn click(w: &mut BitWin, ctx: &egui::Context, clk: &mut Clock, p: egui::Pos2) -> Drawn {
    let btn = |pressed| egui::Event::PointerButton {
        pos: p,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    frame(w, ctx, clk.next(), vec![egui::Event::PointerMoved(p)]);
    frame(w, ctx, clk.next(), vec![btn(true)]);
    frame(w, ctx, clk.next(), vec![btn(false)])
}

fn key(k: egui::Key) -> egui::Event {
    egui::Event::Key {
        key: k,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    }
}

const TEXT: &str = "ZCZC CQ CQ DE TEST 599 73\nRYRYRY 0123456789 (?)\nNNNN\n";

fn stream(p: &AsyncParams) -> Vec<u8> {
    ad::encode(&ad::ita2_encode(TEXT), p, &[0, 0, 2])
}

fn text_of(w: &BitWin) -> &str {
    &w.decoded.as_ref().expect("decoded").d.text
}

/// The Decoder… toolbar toggle opens the panel (which decodes), closes it (no decoding
/// started while closed, the last result kept), and opens it again (decodes the new
/// settings).
#[test]
fn d33t_decoder_toggle_by_click() {
    let ctx = egui::Context::default();
    let mut clk = Clock(0.0);
    let mut w = BitWin::new(1, "t", stream(&AsyncParams::default()));
    wait(&mut w);
    let d = frame(&mut w, &ctx, clk.next(), vec![]);
    assert!(!d.has("Decoder"), "panel hidden by default");
    let p = d.at("Decoder…");
    click(&mut w, &ctx, &mut clk, p);
    assert!(w.show_decode);
    wait(&mut w);
    assert_eq!(text_of(&w), TEXT);
    let d = frame(&mut w, &ctx, clk.next(), vec![]);
    assert!(d.has("Decoder"));
    let n = w.decoded.as_ref().unwrap().d.chars.len();
    assert!(
        d.has(&format!("{n} chars, 0 errors (0.0 %)")),
        "status line"
    );
    assert!(d.contains("RYRYRY 0123456789"), "decoded text drawn");
    // Close: a settings change does not decode while closed.
    let p = d.at("Decoder…");
    click(&mut w, &ctx, &mut clk, p);
    assert!(!w.show_decode);
    w.dec_params.stop = StopBits::Two;
    wait(&mut w);
    assert!(w.decode_job.is_none());
    assert_ne!(w.dec_key, Some((w.stream_gen, w.dec_params)));
    let d = frame(&mut w, &ctx, clk.next(), vec![]);
    assert!(!d.has("Decoder"));
    // Open again: the new settings are decoded.
    let p = d.at("Decoder…");
    click(&mut w, &ctx, &mut clk, p);
    wait(&mut w);
    assert_eq!(w.dec_key, Some((w.stream_gen, w.dec_params)));
    assert_eq!(w.decoded.as_ref().unwrap().d.params.stop, StopBits::Two);
}

/// Every decoder setting re-decodes: the shown decoding always carries the current
/// settings, and returning to the right setup gives the text again.
#[test]
fn d33t_every_setting_redecodes() {
    let mut w = BitWin::new(1, "t", stream(&AsyncParams::default()));
    w.apply_kv("decode", "on");
    wait(&mut w);
    let base = w.dec_params;
    let changes: [fn(&mut AsyncParams); 8] = [
        |p| p.code = AsyncCode::Ascii7,
        |p| {
            p.code = AsyncCode::Ascii8;
            p.parity = Parity::Odd;
        },
        |p| p.stop = StopBits::One,
        |p| p.stop = StopBits::Two,
        |p| p.invert = true,
        |p| p.msb_first = true,
        |p| p.figures = Figures::UsTty,
        |p| p.unshift_on_space = true,
    ];
    for (i, ch) in changes.iter().enumerate() {
        ch(&mut w.dec_params);
        wait(&mut w);
        let d = &w.decoded.as_ref().unwrap().d;
        assert_eq!(d.params, w.dec_params, "change {i}");
        assert_eq!(w.dec_key, Some((w.stream_gen, w.dec_params)), "change {i}");
        w.dec_params = base;
        wait(&mut w);
        assert_eq!(text_of(&w), TEXT, "back from change {i}");
    }
    // Figures and unshift change the text of this stream (digits after spaces).
    w.dec_params.unshift_on_space = true;
    wait(&mut w);
    assert_ne!(text_of(&w), TEXT);
    // 1 stop bit still frames a 1.5-stop stream (the decoder resynchronises on every
    // start bit).
    w.dec_params = AsyncParams {
        stop: StopBits::One,
        ..base
    };
    wait(&mut w);
    assert_eq!(text_of(&w), TEXT);
}

/// Stop by click: the running decoding is cancelled, the panel says "decoding stopped",
/// keeps the old text marked "out of date", and does not restart; Decode by click runs it.
#[test]
fn d33t_stop_and_decode_by_click() {
    let ctx = egui::Context::default();
    let mut clk = Clock(0.0);
    let mut w = BitWin::new(1, "t", stream(&AsyncParams::default()));
    w.apply_kv("decode", "on");
    wait(&mut w);
    // A decoding of new settings that runs until stopped (no timing dependence).
    w.dec_params.stop = StopBits::Two;
    let key = (w.stream_gen, w.dec_params);
    w.dec_job_key = Some(key);
    w.decode_job = Some(sa_jobs::spawn("test: decode until stopped", |ctx| {
        loop {
            ctx.check()?;
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }));
    let d = frame(&mut w, &ctx, clk.next(), vec![]);
    assert!(d.has("updating…"), "old text marked while the job runs");
    let p = d.at("Stop");
    click(&mut w, &ctx, &mut clk, p);
    wait(&mut w);
    assert_eq!(w.dec_stopped, Some(key));
    assert!(w.decode_job.is_none());
    let d = frame(&mut w, &ctx, clk.next(), vec![]);
    assert!(d.has("decoding stopped"));
    assert!(d.has("out of date"));
    assert!(d.has("Decode"));
    // Frames do not restart it.
    for _ in 0..3 {
        frame(&mut w, &ctx, clk.next(), vec![]);
    }
    assert!(w.decode_job.is_none());
    assert_eq!(text_of(&w), TEXT, "old text kept");
    let p = d.at("Decode");
    click(&mut w, &ctx, &mut clk, p);
    wait(&mut w);
    assert_eq!(w.dec_key, Some(key));
    assert_eq!(w.dec_stopped, None);
    let d = frame(&mut w, &ctx, clk.next(), vec![]);
    assert!(!d.has("decoding stopped") && !d.has("out of date") && !d.has("Decode"));
    // A stopped decoding without an earlier result: "not decoded".
    let mut w = BitWin::new(2, "t", stream(&AsyncParams::default()));
    wait(&mut w);
    w.show_decode = true;
    w.dec_stopped = Some((w.stream_gen, w.dec_params));
    let d = frame(&mut w, &ctx, clk.next(), vec![]);
    assert!(d.has("not decoded") && d.has("decoding stopped"));
    // A settings change runs a new decoding although one was stopped.
    w.dec_params.stop = StopBits::One;
    wait(&mut w);
    assert_eq!(text_of(&w), TEXT);
}

/// The viewer's Invert and Differential (toolbar clicks) feed the decoder: the decoding
/// follows the transformed stream.
#[test]
fn d33t_viewer_invert_and_differential_feed_the_decoder() {
    let ctx = egui::Context::default();
    let mut clk = Clock(0.0);
    // An inverted stream: the viewer's Invert makes it normal.
    let inv = AsyncParams {
        invert: true,
        ..AsyncParams::default()
    };
    let mut w = BitWin::new(1, "t", stream(&inv));
    w.apply_kv("decode", "on");
    wait(&mut w);
    assert_ne!(text_of(&w), TEXT);
    let gen0 = w.stream_gen;
    let d = frame(&mut w, &ctx, clk.next(), vec![]);
    let p = d.at("Invert");
    click(&mut w, &ctx, &mut clk, p);
    assert!(w.invert);
    wait(&mut w);
    assert!(w.stream_gen > gen0);
    assert_eq!(text_of(&w), TEXT);
    assert_eq!(w.dec_key, Some((w.stream_gen, w.dec_params)));
    // Back: the decoder's own Invert polarity gives the text on the raw stream.
    let p = frame(&mut w, &ctx, clk.next(), vec![]).at("Invert");
    click(&mut w, &ctx, &mut clk, p);
    wait(&mut w);
    assert_ne!(text_of(&w), TEXT);
    w.dec_params.invert = true;
    wait(&mut w);
    assert_eq!(text_of(&w), TEXT);
    // A differentially encoded stream: Differential.
    let bits = stream(&AsyncParams::default());
    let mut prev = 0u8;
    let diff: Vec<u8> = bits
        .iter()
        .map(|&b| {
            prev ^= b;
            prev
        })
        .collect();
    let mut w = BitWin::new(2, "t", diff);
    w.apply_kv("decode", "on");
    wait(&mut w);
    assert_ne!(text_of(&w), TEXT);
    let p = frame(&mut w, &ctx, clk.next(), vec![]).at("Differential");
    click(&mut w, &ctx, &mut clk, p);
    assert!(w.differential);
    wait(&mut w);
    assert_eq!(text_of(&w), TEXT);
}

/// Auto by click takes the setup found (the note names it); on a stream without
/// characters it says so and keeps the settings.
#[test]
fn d33t_auto_by_click() {
    let ctx = egui::Context::default();
    let mut clk = Clock(0.0);
    let sent = AsyncParams {
        code: AsyncCode::Ascii7,
        parity: Parity::Even,
        stop: StopBits::Two,
        invert: true,
        ..AsyncParams::default()
    };
    let txt = "Auto by click, 7E2 inverted.\r\n".repeat(12);
    let vals: Vec<u32> = txt.bytes().map(u32::from).collect();
    let mut w = BitWin::new(1, "t", ad::encode(&vals, &sent, &[]));
    w.apply_kv("decode", "on");
    wait(&mut w);
    let p = frame(&mut w, &ctx, clk.next(), vec![]).at("Auto");
    click(&mut w, &ctx, &mut clk, p);
    wait(&mut w);
    assert_eq!(
        w.dec_params.label(),
        "ASCII 7E2 inverted",
        "{:?}",
        w.auto_note
    );
    assert_eq!(text_of(&w), txt.replace("\r\n", "\n"));
    let d = frame(&mut w, &ctx, clk.next(), vec![]);
    assert!(d.contains("Auto: ASCII 7E2 inverted, 0.0 % errors"));
    // Nothing to find.
    let mut w = BitWin::new(2, "t", vec![1; 3000]);
    w.apply_kv("decode", "on");
    wait(&mut w);
    let before = w.dec_params;
    let p = frame(&mut w, &ctx, clk.next(), vec![]).at("Auto");
    click(&mut w, &ctx, &mut clk, p);
    wait(&mut w);
    assert_eq!(w.dec_params, before);
    let d = frame(&mut w, &ctx, clk.next(), vec![]);
    assert!(d.has("Auto: no asynchronous character found"));
    assert!(d.has("0 chars, 0 errors (0.0 %)"));
}

/// The galley of the decoded text in a frame (the longest text drawn that starts like it).
fn text_galley(d: &Drawn, text: &str) -> (Arc<egui::Galley>, egui::Pos2) {
    let head: String = text.chars().take(10).collect();
    let t = d
        .texts
        .iter()
        .filter(|t| t.0.starts_with(&head))
        .max_by_key(|t| t.0.len())
        .expect("decoded text drawn");
    (t.2.clone(), t.3)
}

/// A point over the raster (found by moving the pointer down until a bit is hovered).
fn raster_point(w: &mut BitWin, ctx: &egui::Context, clk: &mut Clock) -> egui::Pos2 {
    for y in (200..790).step_by(15) {
        let p = egui::pos2(20.0, y as f32);
        frame(w, ctx, clk.next(), vec![egui::Event::PointerMoved(p)]);
        if w.hover_bit.is_some() {
            return p;
        }
    }
    panic!("no raster found");
}

/// A click on a character of the text selects its bits (start … last stop sample) and the
/// highlight follows; then the text has the focus: with the pointer over the raster, arrow
/// keys move the text cursor (the selection follows the character after it) and do not
/// reach the raster; without the focus they move the raster.
#[test]
fn d33t_text_click_selects_bits_and_keyboard_guard() {
    let ctx = egui::Context::default();
    let mut clk = Clock(0.0);
    let mut w = BitWin::new(1, "t", stream(&AsyncParams::default()));
    w.apply_kv("decode", "on");
    wait(&mut w);
    w.width = 30;
    w.auto_width = false;
    let dec = w.decoded.as_ref().unwrap().d.clone();
    frame(&mut w, &ctx, clk.next(), vec![]);
    let raster = raster_point(&mut w, &ctx, &mut clk);
    let d = frame(&mut w, &ctx, clk.next(), vec![]);
    let (g, pos) = text_galley(&d, TEXT);
    // Character 5 of the text (the C of the first CQ), left part of its glyph.
    let ci = 5;
    let r = g.pos_from_cursor(egui::text::CCursor::new(ci));
    let p = pos + egui::vec2(r.min.x + 2.0, r.center().y);
    click(&mut w, &ctx, &mut clk, p);
    let fi = dec.char_at_text(ci).unwrap();
    assert_eq!(dec.chars[fi].value, 14, "C");
    let c = dec.chars[fi];
    assert_eq!(
        w.sel,
        Some((c.start, c.start + c.bits - 1)),
        "click on char {ci}"
    );
    assert_eq!(w.dec_hl, Some(fi));
    // The text has the focus: with the pointer over the raster, the arrows move the text
    // cursor, not the raster.
    frame(
        &mut w,
        &ctx,
        clk.next(),
        vec![egui::Event::PointerMoved(raster)],
    );
    assert!(w.hover_bit.is_some());
    let (off, width) = (w.offset, w.width);
    frame(
        &mut w,
        &ctx,
        clk.next(),
        vec![key(egui::Key::ArrowRight), key(egui::Key::ArrowDown)],
    );
    frame(&mut w, &ctx, clk.next(), vec![key(egui::Key::ArrowRight)]);
    assert_eq!((w.offset, w.width), (off, width), "keys reached the raster");
    let cur = w.dec_cursor.expect("text cursor");
    let fj = dec.char_at_text(cur).unwrap();
    assert_ne!(fj, fi, "the cursor moved to another character");
    let c = dec.chars[fj];
    assert_eq!(w.sel, Some((c.start, c.start + c.bits - 1)));
    // Without the focus the same keys move the raster.
    ctx.memory_mut(|m| m.surrender_focus(egui::Id::unique(("dec_edit", 1u64))));
    frame(
        &mut w,
        &ctx,
        clk.next(),
        vec![egui::Event::PointerMoved(raster)],
    );
    frame(&mut w, &ctx, clk.next(), vec![key(egui::Key::ArrowRight)]);
    assert_eq!(w.offset, off + 1, "raster keys without the text focus");
}

/// Copy and Save… take all the text, also when it is longer than the panel shows (the
/// panel says so).
#[test]
fn d33t_copy_and_save_long_text() {
    let ctx = egui::Context::default();
    let mut clk = Clock(0.0);
    let line = "RYRYRYRYRY THE QUICK BROWN FOX 0123456789\n";
    let long = line.repeat(ad_display_lines(line));
    let p = AsyncParams::default();
    let mut w = BitWin::new(1, "t", ad::encode(&ad::ita2_encode(&long), &p, &[]));
    w.apply_kv("decode", "on");
    wait(&mut w);
    assert_eq!(text_of(&w), long);
    let dec = w.decoded.clone().unwrap();
    assert!(dec.cut && dec.shown_chars == decoder::DISPLAY_MAX);
    let d = frame(&mut w, &ctx, clk.next(), vec![]);
    assert!(d.contains("showing the first 100000 characters"));
    let p = d.at("Copy");
    let d = click(&mut w, &ctx, &mut clk, p);
    let copied: Vec<&String> = d
        .commands
        .iter()
        .filter_map(|c| match c {
            egui::OutputCommand::CopyText(s) => Some(s),
            _ => None,
        })
        .collect();
    assert_eq!(copied.len(), 1, "one copy");
    assert_eq!(copied[0], &long);
    let p = frame(&mut w, &ctx, clk.next(), vec![]).at("Save…");
    click(&mut w, &ctx, &mut clk, p);
    assert_eq!(w.take_save_request().as_deref(), Some(long.as_str()));
    assert!(w.take_save_request().is_none(), "one request per click");
    // Copy / Save… are disabled without a decoding.
    let mut w = BitWin::new(2, "t", vec![1; 100]);
    wait(&mut w);
    w.show_decode = true;
    w.dec_stopped = Some((w.stream_gen, w.dec_params));
    let p = frame(&mut w, &ctx, clk.next(), vec![]).at("Save…");
    click(&mut w, &ctx, &mut clk, p);
    assert!(w.take_save_request().is_none());
}

/// Lines of `line` that make the text longer than the panel shows.
fn ad_display_lines(line: &str) -> usize {
    decoder::DISPLAY_MAX / line.chars().count() + 10
}

/// Sessions: a restored window decodes with the saved settings (panel open); an old
/// session without the decoder fields opens without the panel and with the defaults; a
/// session with a broken decoder value fails to parse (no panic).
#[test]
fn d33t_sessions() {
    let sent = AsyncParams {
        code: AsyncCode::Ascii8,
        parity: Parity::Mark,
        stop: StopBits::Two,
        invert: true,
        msb_first: true,
        ..AsyncParams::default()
    };
    let txt = "Session restore\n";
    let vals: Vec<u32> = txt.bytes().map(u32::from).collect();
    let bits = ad::encode(&vals, &sent, &[]);
    let mut w = BitWin::new(1, "t", bits.clone());
    w.apply_kv("decode", "on");
    w.dec_params = sent;
    wait(&mut w);
    assert_eq!(text_of(&w), txt);
    let json = serde_json::to_string(&w.session_state()).unwrap();
    let st: BitsState = serde_json::from_str(&json).unwrap();
    let mut w2 = BitWin::new(2, "t", bits.clone());
    w2.restore_session(&st);
    wait(&mut w2);
    assert!(w2.show_decode);
    assert_eq!(w2.dec_params, sent);
    assert_eq!(text_of(&w2), txt);
    // Panel closed in the session: settings restored, nothing decoded.
    let mut st_closed = st.clone();
    st_closed.show_decode = false;
    let mut w3 = BitWin::new(3, "t", bits.clone());
    w3.restore_session(&st_closed);
    wait(&mut w3);
    assert_eq!(w3.dec_params, sent);
    assert!(w3.decoded.is_none());
    // Old session (before D-33).
    let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
    let o = v.as_object_mut().unwrap();
    o.remove("show_decode");
    o.remove("decoder");
    let old: BitsState = serde_json::from_value(v.clone()).unwrap();
    let mut w4 = BitWin::new(4, "t", bits.clone());
    w4.restore_session(&old);
    wait(&mut w4);
    assert!(!w4.show_decode && w4.decoded.is_none());
    assert_eq!(w4.dec_params, AsyncParams::default());
    // Broken values: an error, not a panic.
    for bad in [
        r#"{"code":"Ebcdic"}"#,
        r#"{"stop":"Three"}"#,
        r#"{"parity":1}"#,
        r#"{"invert":"yes"}"#,
    ] {
        let mut v = v.clone();
        v["decoder"] = serde_json::from_str(bad).unwrap();
        assert!(
            serde_json::from_value::<BitsState>(v).is_err(),
            "{bad} accepted"
        );
    }
    // Screenshot-mode keys: unknown values leave the settings unchanged.
    let mut w5 = BitWin::new(5, "t", bits);
    let before = w5.dec_params;
    w5.apply_kv("decode_code", "ebcdic");
    w5.apply_kv("decode_stop", "3");
    assert_eq!(w5.dec_params, before);
    w5.apply_kv("decode_code", "ascii8");
    w5.apply_kv("decode_stop", "2");
    assert_eq!(
        (w5.dec_params.code, w5.dec_params.stop),
        (AsyncCode::Ascii8, StopBits::Two)
    );
    wait(&mut w5);
}
