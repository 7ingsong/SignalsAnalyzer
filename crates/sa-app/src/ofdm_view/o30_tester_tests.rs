//! Tester's tests of O-30 / GitHub #34 in the Channels tab: stepping through the symbols of
//! a record whose end section lies on another frequency grid (and timing). The yellow
//! `own grid: …` note, the frequency in the red label of the selected bin and the spectrum
//! switch exactly at the section boundary, nothing changes on the data symbols, a new
//! analysis (another virtual shift / LG) recomputes, and the first / last symbol and a record
//! without a second section behave. One OFDM window drawn as the whole screen of a headless
//! egui context, on `sa gen` OFDM signals.

use super::*;
use egui::{Event, Key, Modifiers};
use sa_analysis::ofdm::channels::symbol_spectrum;
use sa_core::Samples;
use std::time::{Duration, Instant};

const SR: f64 = 9600.0;
const LU: usize = 256;
const LG: usize = 64;
const DATA: usize = 40;
const TAIL: usize = 20;
const EARLY: usize = 40;
const OFF_TAIL: f64 = 16.5;

fn make_ofdm(symbols: usize, offset: f64, seed: u64) -> Vec<f32> {
    let mut p = sa_gen::OfdmParams::test2();
    (p.fd, p.sample_rate) = (SR, SR);
    (p.lu, p.lg, p.channels, p.first_bin) = (LU, LG, 60, 10);
    p.modulation = sa_gen::OfdmModulation::Qpsk;
    (p.symbols, p.seed, p.amp, p.offset_hz) = (symbols, seed, 0.2, offset);
    match sa_gen::ofdm(&p) {
        Samples::Real(v) => v.to_vec(),
        Samples::Complex(_) => unreachable!(),
    }
}

/// 40 data symbols on the channel grid, then (when `tail`) 20 symbols 16.5 Hz (0.44 bin) off
/// it and 40 samples early, 20 dB.
fn record(tail: bool) -> Signal {
    let mut x = make_ofdm(DATA, 0.0, 1);
    if tail {
        x.truncate(x.len() - EARLY);
        x.extend(make_ofdm(TAIL, OFF_TAIL, 1001));
    }
    let x = sa_gen::add_awgn(&Samples::Real(x.into()), 20.0, 8);
    Signal::new(x, SR, "o30t")
}

struct H {
    ctx: egui::Context,
    w: OfdmWin,
    time: f64,
    texts: Vec<String>,
}

impl H {
    fn new(s: Signal) -> H {
        H::new_sel(s, Selection::default())
    }

    fn new_sel(s: Signal, sel: Selection) -> H {
        let w = OfdmWin::new(1, DocId(1), "o30t", s, sel);
        let mut h = H {
            ctx: egui::Context::default(),
            w,
            time: 0.0,
            texts: Vec::new(),
        };
        h.wait("prepare");
        h
    }

    fn wait(&mut self, what: &str) {
        let t0 = Instant::now();
        while !self.w.is_settled() {
            assert!(
                t0.elapsed() < Duration::from_secs(180),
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
            self.frame(Vec::new());
        }
    }

    /// Channel analysis with `p` (as Analyze after editing the parameters), the Channels tab.
    fn analyze(&mut self, p: ChannelParams) {
        self.w.chp = Some(p);
        self.w.start_channels();
        self.wait("channels");
        self.w.tab = Tab::Channels;
        self.frames(3);
    }

    fn key(&mut self, key: Key) {
        let p = self.w.ch_probe().unwrap().plot.center();
        for pressed in [true, false] {
            self.frame(vec![
                Event::PointerMoved(p),
                Event::Key {
                    key,
                    physical_key: None,
                    pressed,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                },
            ]);
        }
        self.frames(1);
    }

    fn note(&self) -> Option<String> {
        self.texts
            .iter()
            .find(|t| t.starts_with("own grid:"))
            .cloned()
    }

    fn label(&self) -> String {
        self.texts
            .iter()
            .find(|t| t.starts_with("channel bin ") || t.starts_with("bin "))
            .cloned()
            .unwrap_or_default()
    }

    fn a(&self) -> Arc<ChannelAnalysis> {
        self.w.ch.clone().unwrap()
    }

    /// The shown spectrum of the current symbol, as cached by the window.
    fn shown(&self) -> ShownSpectrum {
        let (key, s) = self.w.spec_cache.clone().expect("spectrum drawn");
        assert_eq!(
            key.1, self.w.cur_symbol,
            "the cache is the current symbol's"
        );
        s
    }

    /// The analysis library's shown spectrum of symbol `k` for the window's analysis.
    fn lib(&self, k: usize) -> ShownSpectrum {
        symbol_spectrum_shown(&self.w.prep.as_ref().unwrap().z, &self.a(), k)
    }
}

fn params(offset: f64, lg: usize, timing: f64) -> ChannelParams {
    let mut c = ChannelParams::new(LU, lg, (LU + LG) as f64, timing);
    c.offset_hz = offset;
    c
}

/// What the window shows on the current symbol.
#[derive(Debug, Clone, PartialEq)]
struct Seen {
    k: usize,
    note: Option<String>,
    label: String,
    own: Option<SymbolGrid>,
    db: Vec<f32>,
}

fn seen(h: &H) -> Seen {
    let s = h.shown();
    Seen {
        k: h.w.cur_symbol,
        note: h.note(),
        label: h.label(),
        own: s.own_grid,
        db: s.db,
    }
}

/// Checks one shown symbol against the library and the expected grid (`own`: on its own
/// grid at about `delta` Hz).
fn check(h: &H, v: &Seen, own: bool, delta: f64) {
    let a = h.a();
    let k = v.k;
    let lib = h.lib(k);
    assert_eq!(v.own, lib.own_grid, "{k}: window vs library");
    assert_eq!(v.db, lib.db, "{k}: window spectrum vs library");
    let b = h.w.sel_bin.unwrap();
    match (own, v.own) {
        (true, Some(g)) => {
            assert!((g.delta_hz - delta).abs() < 1.0, "{k}: {g:?}");
            assert_eq!(v.note.as_deref(), Some(own_grid_text(&g).as_str()), "{k}");
            let f = fmt_hz(b as f64 * a.shift + g.offset_hz, HZ_DEC);
            assert!(
                v.label.contains(&format!("({f})")),
                "{k}: {} vs {f}",
                v.label
            );
        }
        (false, None) => {
            assert_eq!(v.note, None, "{k}");
            assert_eq!(
                v.db,
                symbol_spectrum(&h.w.prep.as_ref().unwrap().z, &a, k),
                "{k}"
            );
            let f = fmt_hz(b as f64 * a.shift + a.params.offset_hz, HZ_DEC);
            assert!(
                v.label.contains(&format!("({f})")),
                "{k}: {} vs {f}",
                v.label
            );
        }
        _ => panic!(
            "{k}: expected own grid {own}, shown {:?} / note {:?}",
            v.own, v.note
        ),
    }
}

/// PgDn from the first to the last symbol and PgUp back: the note, the label's Hz and the
/// spectrum switch exactly at the boundary (symbol 40) both ways, each symbol shows the same
/// thing both times and over several frames (no flicker), the first and the last symbol of
/// the record included.
#[test]
fn stepping_across_the_data_to_tail_boundary() {
    let mut h = H::new(record(true));
    h.analyze(params(0.0, LG, LG as f64));
    let n = h.a().nsym;
    // The last symbol's FFT window no longer fits (the record is 40 samples short).
    assert_eq!(n, DATA + TAIL - 1, "symbols analysed");
    assert_eq!(h.w.cur_symbol, 0);
    let mut down = Vec::new();
    for k in 0..n {
        assert_eq!(h.w.cur_symbol, k);
        let v = seen(&h);
        check(&h, &v, k >= DATA, OFF_TAIL);
        // A few more frames on the same symbol: the same picture.
        h.frames(3);
        assert_eq!(seen(&h), v, "{k}: changed between frames");
        down.push(v);
        if k + 1 < n {
            h.key(Key::PageDown);
        }
    }
    // Clamped at the last symbol.
    h.key(Key::PageDown);
    assert_eq!(h.w.cur_symbol, n - 1);
    assert_eq!(seen(&h), down[n - 1]);
    for k in (0..n).rev() {
        assert_eq!(h.w.cur_symbol, k);
        assert_eq!(seen(&h), down[k], "{k}: differs stepping back");
        if k > 0 {
            h.key(Key::PageUp);
        }
    }
    h.key(Key::PageUp);
    assert_eq!(h.w.cur_symbol, 0);
    // Jumps (slider / session `symbol`): straight to the boundary and the last symbol.
    for k in [DATA - 1, DATA, n - 1, 0] {
        h.w.cur_symbol = k;
        h.frames(2);
        assert_eq!(seen(&h), down[k], "jump to {k}");
    }
}

/// A record without a second section: no symbol (first and last included) ever shows the
/// note, the label keeps the analysis shift.
#[test]
fn record_without_a_second_section() {
    let mut h = H::new(record(false));
    h.analyze(params(0.0, LG, LG as f64));
    let n = h.a().nsym;
    assert_eq!(n, DATA);
    for k in 0..n {
        let v = seen(&h);
        check(&h, &v, false, 0.0);
        if k + 1 < n {
            h.key(Key::PageDown);
        }
    }
    assert_eq!(h.w.cur_symbol, n - 1);
}

/// A new analysis recomputes the shown spectrum of the current symbol: the virtual shift of
/// the tail (and its timing) makes the data symbols the ones on another grid; another LG (32,
/// the CP only half used) still finds the tail; back to the data grid restores the first
/// picture.
#[test]
fn new_analysis_parameters_recompute() {
    let mut h = H::new(record(true));
    h.analyze(params(0.0, LG, LG as f64));
    h.w.cur_symbol = DATA + 5;
    h.frames(2);
    let first = seen(&h);
    check(&h, &first, true, OFF_TAIL);
    h.w.cur_symbol = 10;
    h.frames(2);
    let data_first = seen(&h);
    check(&h, &data_first, false, 0.0);

    // The virtual shift and timing of the tail section.
    let tail_timing = (LG + DATA * (LU + LG) - EARLY) as f64;
    h.analyze(params(OFF_TAIL, LG, tail_timing));
    let a = h.a();
    let first_tail = a
        .symbol_starts
        .iter()
        .position(|&u| u >= tail_timing - 1.0)
        .unwrap();
    assert_eq!(h.w.cur_symbol, 10, "the current symbol is kept");
    let v = seen(&h);
    check(&h, &v, true, -OFF_TAIL);
    assert!(
        v.own.unwrap().timing_shift > 30.0,
        "data symbols are later than the tail's timing: {:?}",
        v.own
    );
    h.w.cur_symbol = first_tail + 5;
    h.frames(2);
    let v = seen(&h);
    check(&h, &v, false, 0.0);

    // Another LG (Find CT's other candidate): the spectrum follows the new analysis.
    let mut p = params(0.0, 32, LG as f64);
    p.ls = (LU + LG) as f64;
    h.analyze(p);
    assert_eq!(h.a().params.lg, 32);
    for k in [10, DATA - 1, DATA, DATA + 5, h.a().nsym - 1] {
        h.w.cur_symbol = k;
        h.frames(2);
        let v = seen(&h);
        check(&h, &v, k >= DATA, OFF_TAIL);
    }

    // Back to the first parameters: the first picture again.
    h.analyze(params(0.0, LG, LG as f64));
    h.w.cur_symbol = DATA + 5;
    h.frames(2);
    assert_eq!(seen(&h), first);
    h.w.cur_symbol = 10;
    h.frames(2);
    assert_eq!(seen(&h), data_first);
}

/// Selecting another bin on an own-grid symbol (→ / ←): the label's frequency stays on that
/// grid for every bin, and on the channel grid after stepping back to a data symbol.
#[test]
fn label_frequency_follows_the_shown_grid_for_any_bin() {
    let mut h = H::new(record(true));
    h.analyze(params(0.0, LG, LG as f64));
    h.w.cur_symbol = DATA + 3;
    h.frames(2);
    for _ in 0..4 {
        h.key(Key::ArrowRight);
        let v = seen(&h);
        check(&h, &v, true, OFF_TAIL);
    }
    h.key(Key::PageUp);
    h.key(Key::PageUp);
    h.key(Key::PageUp);
    h.key(Key::PageUp);
    assert_eq!(h.w.cur_symbol, DATA - 1);
    let v = seen(&h);
    check(&h, &v, false, 0.0);
}

/// The record of GitHub #34 in the window (set `SA_TEST_HFDVL` to its path, run with
/// `--ignored`): with the issue's parameters on the fragment 14.5…25.2 s, PgDn through the
/// last data symbols into the end section: no note on 280…288, the note (shift ≈ +0.9 Hz)
/// from 290 on, the window's spectrum and grid the library's.
#[test]
#[ignore = "needs the HFDVL recording: SA_TEST_HFDVL=<path>"]
fn hfdvl_record_stepping_into_the_end_section() {
    let Ok(path) = std::env::var("SA_TEST_HFDVL") else {
        eprintln!("SA_TEST_HFDVL not set: skipped");
        return;
    };
    let s = sa_io::WavFile::open(&path)
        .unwrap()
        .read_signal(sa_io::ChannelSelection::Single(0))
        .unwrap();
    let sr = s.info.sample_rate;
    let at = |t: f64| (t * sr).round() as usize;
    // ADP's timing over the data symbols of the same fragment start.
    let pr = ofdm::prepare(
        &s,
        &Selection::default().with_time(at(14.5), at(24.0)),
        &sa_dsp::no_progress,
    )
    .unwrap();
    let r = ofdm::ofdm_adp(
        &pr.z,
        pr.sr,
        pr.real,
        &ofdm::OfdmAdpParams::new(256, 64),
        &sa_dsp::no_progress,
    )
    .unwrap();
    let mut h = H::new_sel(s, Selection::default().with_time(at(14.5), at(25.2)));
    let mut p = ChannelParams::new(256, 64, 319.998, r.timing);
    p.offset_hz = 17.2533;
    p.backoff = 16.0;
    h.analyze(p);
    let n = h.a().nsym;
    assert!(n > 300, "{n} symbols");
    h.w.cur_symbol = 280;
    h.frames(2);
    let mut log = Vec::new();
    for k in 280..=300.min(n - 1) {
        assert_eq!(h.w.cur_symbol, k);
        let v = seen(&h);
        let lib = h.lib(k);
        assert_eq!(v.own, lib.own_grid, "{k}");
        assert_eq!(v.db, lib.db, "{k}");
        assert_eq!(v.note.is_some(), v.own.is_some(), "{k}");
        log.push((k, v.own.map(|g| (g.offset_hz, g.timing_shift))));
        if k <= 288 {
            assert_eq!(v.own, None, "data symbol {k}");
        }
        if k >= 290 {
            let g = v.own.unwrap_or_else(|| panic!("end-section symbol {k}"));
            assert!((g.offset_hz - 0.9).abs() < 1.0, "{k}: {g:?}");
        }
        h.key(Key::PageDown);
    }
    eprintln!("{log:?}");
}

/// Tester's O-30 bar colours (ANgazu's HFDVL video): the bars as painted by the window, on a
/// real record (bins 9…81, the fixed pilot on bin 81) and an I/Q record (bins −15…14, bin 0
/// and negative bins, pilots on −12 and 5), on both level scales, with the selected bin on an
/// odd, an even, a negative, the 0 and a pilot bin: every bar is violet on odd bins and cyan
/// on even bins (the signed bin number), red when selected, yellow on a pilot; one bar per
/// visible bin.
mod bar_colours {
    use super::*;

    /// Vertical bar segments painted inside the spectrum plot: (x, colour, width).
    fn bars(h: &mut H) -> Vec<(f32, Color32, f32)> {
        h.time += 0.03;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1400.0, 900.0))),
            time: Some(h.time),
            ..Default::default()
        };
        let w = &mut h.w;
        let out = h.ctx.run_ui(input, |ui| {
            let _ = w.ui(ui);
        });
        let plot = h.w.ch_probe().expect("channels drawn").plot;
        fn walk(s: &egui::Shape, out: &mut Vec<(Pos2, Pos2, Color32, f32)>) {
            match s {
                egui::Shape::Vec(v) => v.iter().for_each(|x| walk(x, out)),
                egui::Shape::LineSegment { points, stroke } => {
                    out.push((points[0], points[1], stroke.color, stroke.width));
                }
                _ => {}
            }
        }
        let mut segs = Vec::new();
        for c in &out.shapes {
            walk(&c.shape, &mut segs);
        }
        out.drop_without_applying_deltas();
        let palette = [BAR_ODD, BAR_EVEN, RED, YELLOW];
        let mut v: Vec<(f32, Color32, f32)> = segs
            .into_iter()
            .filter(|(a, b, c, _)| {
                a.x == b.x
                    && (a.y - plot.bottom()).abs() < 0.5
                    && b.y < a.y
                    && plot.x_range().contains(a.x)
                    && palette.contains(c)
            })
            .map(|(a, _, c, w)| (a.x, c, w))
            .collect();
        // Bars share one stroke width (other red / yellow marks may not).
        let bw = v
            .iter()
            .find(|b| b.1 == BAR_ODD || b.1 == BAR_EVEN)
            .map(|b| b.2)
            .expect("no violet / cyan bar painted");
        v.retain(|b| (b.2 - bw).abs() < 1e-3);
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        v
    }

    fn open(sig: Signal) -> H {
        let mut h = H::new(sig);
        h.w.set_auto(Auto::Channels);
        h.wait("auto chain");
        assert!(h.w.error.is_none(), "{:?}", h.w.error);
        h.w.tab = Tab::Channels;
        h.frames(3);
        h
    }

    /// Checks every painted bar against the expected colour for `sel` on both scales.
    fn check_all(h: &mut H, tag: &str, sels: &[i64]) {
        let a = h.a();
        let pilots: Vec<i64> = a.pilots.iter().map(|p| p.bin).collect();
        for scale in [SpecScale::Linear, SpecScale::Db] {
            h.w.set_spec_scale(scale);
            for &sel in sels {
                h.w.sel_bin = Some(sel);
                h.frames(2);
                let v = bars(h);
                let reds: Vec<usize> = (0..v.len()).filter(|&i| v[i].1 == RED).collect();
                assert_eq!(
                    reds.len(),
                    1,
                    "{tag} {scale:?} sel {sel}: red bars {reds:?}"
                );
                let r = reds[0];
                let bins: Vec<i64> = (0..v.len() as i64).map(|i| sel + i - r as i64).collect();
                // Evenly spaced: one bar per bin.
                let dx = (v[v.len() - 1].0 - v[0].0) / (v.len() - 1) as f32;
                for (i, b) in v.iter().enumerate() {
                    assert!(
                        (b.0 - v[0].0 - i as f32 * dx).abs() < 0.05 * dx,
                        "{tag} {scale:?}: bar {i} not on the bin grid"
                    );
                }
                for (b, bar) in bins.iter().zip(&v) {
                    let want = if *b == sel {
                        RED
                    } else if pilots.contains(b) {
                        YELLOW
                    } else if b.rem_euclid(2) == 1 {
                        BAR_ODD
                    } else {
                        BAR_EVEN
                    };
                    assert_eq!(bar.1, want, "{tag} {scale:?} sel {sel}: bin {b}");
                }
                // The channel bins are all painted.
                for c in &a.channel_bins {
                    assert!(bins.contains(c), "{tag}: channel bin {c} not painted");
                }
                let odd = bins.iter().zip(&v).filter(|(_, x)| x.1 == BAR_ODD).count();
                let even = bins.iter().zip(&v).filter(|(_, x)| x.1 == BAR_EVEN).count();
                eprintln!(
                    "{tag} {scale:?} sel {sel}: bins {}…{}, {odd} violet, {even} cyan, \
                     pilots {pilots:?}",
                    bins[0],
                    bins[bins.len() - 1]
                );
            }
        }
    }

    #[test]
    fn real_record_bar_parity_both_scales() {
        let mut p = sa_gen::OfdmParams::hf_modem_like(SR).with_duration(4.0);
        p.burst = None;
        let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 25.0, 3);
        let mut h = open(Signal::new(x, SR, "hf"));
        let a = h.a();
        assert_eq!(
            (a.channel_bins.first(), a.channel_bins.last()),
            (Some(&9), Some(&81))
        );
        let pilots: Vec<i64> = a.pilots.iter().map(|p| p.bin).collect();
        assert!(pilots.contains(&81), "fixed pilot on bin 81: {pilots:?}");
        // Odd, even, the lowest channel, the pilot itself.
        check_all(&mut h, "real", &[40, 41, 9, 81]);
    }

    #[test]
    fn iq_record_bar_parity_across_zero() {
        let mut p = sa_gen::OfdmParams::test2().with_duration(4.0);
        p.complex = true;
        p.first_bin = -15;
        p.pilots = vec![3, 20];
        p.pilot_boost = 1.6;
        let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 25.0, 4);
        let mut h = open(Signal::new(x, p.sample_rate, "iq"));
        let a = h.a();
        assert_eq!(
            (a.channel_bins.first(), a.channel_bins.last()),
            (Some(&-15), Some(&14)),
            "{:?}",
            a.channel_bins
        );
        let pilots: Vec<i64> = a.pilots.iter().map(|p| p.bin).collect();
        eprintln!("I/Q pilots {pilots:?}");
        assert!(!pilots.is_empty(), "no pilot found");
        // Negative odd, negative even, 0, a positive odd, a pilot.
        check_all(&mut h, "iq", &[-7, -12, 0, 1, pilots[0]]);
    }
}

/// O-30: the parity colour over a wide signed range (large FFT sizes, I/Q records with
/// thousands of negative bins) and at the i64 extremes: odd violet, even cyan, never red or
/// yellow unless selected / a pilot.
#[test]
fn bar_colour_parity_wide_range() {
    for b in (-5000i64..=5000).chain([i64::MIN, i64::MIN + 1, i64::MAX - 1, i64::MAX]) {
        let want = if b % 2 != 0 { BAR_ODD } else { BAR_EVEN };
        assert_eq!(bin_bar_colour(b, None, false), want, "bin {b}");
        assert_eq!(
            bin_bar_colour(b, Some(b.wrapping_add(1)), false),
            want,
            "bin {b}"
        );
        assert_eq!(bin_bar_colour(b, Some(b), false), RED, "bin {b}");
        assert_eq!(bin_bar_colour(b, None, true), YELLOW, "bin {b}");
    }
}
