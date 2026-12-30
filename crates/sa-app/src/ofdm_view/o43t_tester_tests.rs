//! Tester's O-43 (GitHub #34) checks of the OFDM window on a generated HF-modem-like record
//! with scattered pilots, run through the Auto chain to Channels as a user does: the
//! Channels tab shows the pattern line under the header (`Scattered pilots: every 6 bins,
//! shift +2 bins per symbol, cycle 3 symbols …`, the library's description); the Equalised
//! absolute box of a pilot carrier holds its data values only (pilot cells skipped: the
//! painted point count, the points themselves, the EVM read-out), a data carrier keeps
//! every symbol, and with Equalised off the pilot carrier's box shows every symbol. A
//! record without scattered pilots paints no pattern line. One OFDM window drawn as the
//! whole screen of a headless egui context.

use super::*;
use std::time::{Duration, Instant};

struct H {
    ctx: egui::Context,
    w: OfdmWin,
    time: f64,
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

    fn frame(&mut self) {
        self.time += 0.03;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1400.0, 900.0))),
            time: Some(self.time),
            ..Default::default()
        };
        let w = &mut self.w;
        let out = self.ctx.run_ui(input, |ui| {
            let _ = w.ui(ui);
        });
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
            self.frame();
        }
    }

    fn abs_title(&self) -> String {
        self.texts
            .iter()
            .find(|t| t.starts_with("Absolute"))
            .cloned()
            .unwrap_or_else(|| panic!("no absolute box title in {:?}", self.texts))
    }
}

/// The HF-modem-like record without its preamble (73 QPSK channels, bins 9…81, fixed pilot
/// on 81, scattered pilots on the odd bins: every 6 bins, +2 per symbol, cycle 3), 400
/// symbols, 25 dB; `scattered = false`: without the scattered pilots.
fn window(scattered: bool) -> H {
    let mut p = sa_gen::OfdmParams::hf_modem_like(9600.0);
    p.burst = None;
    p.symbols = 400;
    p.amp = 0.2;
    if !scattered {
        p.scattered.clear();
    }
    let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 25.0, 7);
    let w = OfdmWin::new(
        1,
        DocId(1),
        "t",
        Signal::new(x, 9600.0, "hf"),
        Selection::default(),
    );
    let mut h = H {
        ctx: egui::Context::default(),
        w,
        time: 0.0,
        texts: Vec::new(),
    };
    h.w.set_auto(Auto::Channels);
    h.wait("auto chain");
    assert!(h.w.error.is_none(), "{:?}", h.w.error);
    h.w.tab = Tab::Channels;
    h.frames(3);
    h
}

#[test]
fn channels_tab_pattern_and_equalised_box_skip_pilots() {
    let mut h = window(true);
    let a = h.w.ch.clone().unwrap();
    let s = a.scattered.clone().expect("scattered pilots found");
    let l = s.lattice.expect("lattice");
    assert_eq!(
        (s.cycle, l.carrier_step, l.spacing, l.shift),
        (3, 2, 6, 2),
        "{s:?}"
    );
    // The pattern line under the header.
    let want = format!("Scattered pilots: {}", s.describe());
    assert!(
        want.starts_with(
            "Scattered pilots: every 6 bins, shift +2 bins per symbol, cycle 3 symbols"
        ),
        "{want}"
    );
    assert!(h.texts.contains(&want), "{want:?} not in {:?}", h.texts);
    // A pilot carrier in the middle, all symbols, Equalised.
    let (b, _) = s.carriers[s.carriers.len() / 2];
    h.w.sel_bin = Some(b);
    h.w.const_first = Some(0);
    h.w.const_last = None;
    h.w.equalised = true;
    h.frames(3);
    let (f, last) = h.w.const_range(a.nsym);
    let pilots = (f..=last).filter(|&k| s.is_pilot(b, k)).count();
    let data = last - f + 1 - pilots;
    assert!(
        pilots >= (last - f + 1) / 3,
        "bin {b}: {pilots} pilot cells"
    );
    assert_eq!(h.w.acc_pts.abs.len(), data, "bin {b}: equalised points");
    let lib = a.equalised_constellation(b, 1, 0, Some((f, last + 1)));
    assert_eq!(h.w.acc_pts.abs, lib, "bin {b}: the library's data values");
    let t = h.abs_title();
    assert!(t.starts_with("Absolute (equalised)\n"), "{t}");
    assert!(t.contains(&format!("\n{data} points")), "{t}");
    let evm = a.channel_evm(b, true, Some((f, last + 1))).unwrap();
    assert!(
        t.ends_with(&format!(", EVM {evm:.1} dB")),
        "{t} vs {evm:.1}"
    );
    assert!(evm < -18.0, "bin {b}: equalised EVM {evm:.1}");
    // Equalised off: every symbol of the pilot carrier.
    h.w.equalised = false;
    h.frames(2);
    assert_eq!(h.w.acc_pts.abs.len(), last - f + 1, "plain box");
    assert!(h.abs_title().starts_with("Absolute\n"));
    // A data carrier (even bin): every symbol, Equalised.
    let d = b + 1;
    assert!(!s.carriers.iter().any(|c| c.0 == d));
    h.w.sel_bin = Some(d);
    h.w.equalised = true;
    h.frames(3);
    assert_eq!(h.w.acc_pts.abs.len(), last - f + 1, "data carrier {d}");
    // Each = 3 from Start+ = the pilot phase: only pilot symbols visited → no point.
    let ph = s.carriers[s.carriers.len() / 2].1;
    h.w.sel_bin = Some(b);
    h.w.each = 3;
    h.w.start_plus = ph;
    h.frames(3);
    assert!(
        h.w.acc_pts.abs.is_empty(),
        "{} points",
        h.w.acc_pts.abs.len()
    );
    assert!(h.abs_title().contains("\n0 points"), "{}", h.abs_title());
}

#[test]
fn channels_tab_without_scattered_pilots_has_no_pattern_line() {
    let h = window(false);
    let a = h.w.ch.clone().unwrap();
    assert!(a.scattered.is_none(), "{:?}", a.scattered);
    assert!(
        !h.texts.iter().any(|t| t.starts_with("Scattered pilots:")),
        "{:?}",
        h.texts
    );
}
