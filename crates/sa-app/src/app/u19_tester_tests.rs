//! Tester's tests of U-19 (a window made by an operation keeps the sonogram display settings
//! of the window it came from) on the whole application in a headless egui context:
//!
//! * KarapuZ's forum workflow: FSK bursts with gaps, Shear Size/16, V markers around one
//!   burst, Copy fragment → the burst is as wide on screen; X^2 of the copy and the chain
//!   Filter → Shift → Resample → Resample keep the seconds per column;
//! * real and I/Q sources at 8 kHz, 48 kHz and 2.4 MHz, very short copies (< 64 … 256
//!   samples), a copy longer than the source window's span;
//! * the fixed Top per operation (kept only by level-preserving ones), the automatic level
//!   kept; palette / HRes / WinF / ALC / Image always inherited;
//! * one Undo step per operation, Redo / Reopen / session round trip with the window's own
//!   settings;
//! * [`clamp_stft`] / [`SonogramView::inherit_display`] never give invalid STFT parameters.

use super::*;
use crate::loader::LoadSource;
use crate::sonogram_view::{DisplaySettings, SonoSettings, SonogramView, clamp_stft};
use sa_analysis::{OpKind, Operation};
use sa_core::Samples;
use sa_dsp::{MAX_FFT_SIZE, MIN_FFT_SIZE, StftParams, WindowKind};
use sa_render::{LevelMap, Palette};
use std::time::{Duration, Instant};

const SCREEN: egui::Vec2 = egui::vec2(1400.0, 900.0);

struct Run {
    a: SaApp,
    time: f64,
}

impl Run {
    fn new() -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, Default::default()),
            time: 0.0,
        }
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.time += 0.03;
            let ctx = self.a.ctx.clone();
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, SCREEN)),
                time: Some(self.time),
                ..Default::default()
            };
            let mut f = eframe::Frame::_new_kittest();
            let out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
            out.drop_without_applying_deltas();
        }
    }

    fn pump(&mut self, what: &str, done: impl Fn(&SaApp) -> bool) {
        let t0 = Instant::now();
        loop {
            self.a.poll_jobs();
            assert!(self.a.errors.is_empty(), "{what}: {:?}", self.a.errors);
            if done(&self.a) && self.a.jobs.is_empty() {
                return;
            }
            assert!(t0.elapsed() < Duration::from_secs(120), "{what}: timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn open(&mut self, path: &Path, ch: ChannelSelection) -> DocId {
        let n = self.a.graph.len();
        self.a.start_load(path.to_path_buf(), LoadSource::Wav(ch));
        self.pump("open", |a| a.graph.len() == n + 1);
        let id = *self.a.graph.ids().last().unwrap();
        self.frames(3);
        id
    }

    fn run_op(&mut self, parent: DocId, op: Operation) -> DocId {
        let n = self.a.graph.len();
        let what = format!("op {}", op.kind.name());
        self.a.start_op(parent, op, OpenAs::Sonogram);
        self.pump(&what, |a| a.graph.len() == n + 1);
        let id = *self.a.graph.ids().last().unwrap();
        self.frames(4);
        id
    }

    fn sel(&mut self, id: DocId, s: Selection) {
        self.a.graph.get_mut(id).unwrap().selection = s;
        // Tracked as the user's marker edit before the next operation starts.
        self.frames(2);
    }

    fn settings(&self, id: DocId) -> SonoSettings {
        self.a.views[&id].sono.settings()
    }

    fn set(&mut self, id: DocId, s: &SonoSettings) {
        self.a.views.get_mut(&id).unwrap().sono.set_settings(s);
        self.frames(3);
    }

    fn sr(&self, id: DocId) -> f64 {
        self.a.graph.get(id).unwrap().signal.info.sample_rate
    }

    fn len(&self, id: DocId) -> usize {
        self.a.graph.get(id).unwrap().signal.info.len
    }

    /// Visible seconds per pixel of the window's plot.
    fn spp(&self, id: DocId) -> f64 {
        let v = &self.a.views[&id].sono;
        let r = v.session_state().range.unwrap();
        let w = f64::from(v.last_plot().width());
        assert!(w > 10.0, "plot width {w}");
        (r[1] - r[0]) / w
    }

    /// Seconds per STFT column (the stretch).
    fn spc(&self, id: DocId) -> f64 {
        self.settings(id).hop as f64 / self.sr(id)
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u19t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// FSK-2 bursts of `burst` s every `period` s from `first` s, a weak noise floor in the gaps.
fn bursts(sr: f64, secs: f64, complex: bool, carrier: f64) -> Samples {
    let len = (sr * secs) as usize;
    let p = sa_gen::FskParams {
        sample_rate: sr,
        carrier,
        shift: carrier / 8.0,
        levels: 2,
        baud: carrier / 16.0,
        len,
        amp: 0.5,
        complex,
        seed: 7,
    };
    let x = sa_gen::fsk(&p);
    let on = |i: usize| {
        let t = i as f64 / sr;
        t >= FIRST && ((t - FIRST) % PERIOD) < BURST
    };
    let noise = sa_gen::white_noise(len, 0.002, complex, 3);
    match (x, noise) {
        (Samples::Real(x), Samples::Real(n)) => Samples::Real(
            x.iter()
                .zip(n.iter())
                .enumerate()
                .map(|(i, (&s, &n))| if on(i) { s + n } else { n })
                .collect::<Vec<f32>>()
                .into(),
        ),
        (Samples::Complex(x), Samples::Complex(n)) => Samples::Complex(
            x.iter()
                .zip(n.iter())
                .enumerate()
                .map(|(i, (&s, &n))| if on(i) { s + n } else { n })
                .collect::<Vec<_>>()
                .into(),
        ),
        _ => unreachable!(),
    }
}

const FIRST: f64 = 0.5;
const PERIOD: f64 = 1.0;
const BURST: f64 = 0.25;

fn write(d: &Path, name: &str, x: &Samples, sr: f64) -> PathBuf {
    let path = d.join(name);
    sa_io::write_wav_file_meta(&path, x, sr, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

/// Source settings: SizeFFT `fft`, Shear Size/16, Kaiser β 6, fixed Top 70 dB / Image 45 dB,
/// ALC on, Inferno, HRes on, blocky drawing.
fn custom(fft: usize) -> SonoSettings {
    SonoSettings {
        fft_size: fft,
        hop: fft / 16,
        hop_ratio: Some(16),
        window: WindowKind::Kaiser { beta: 6.0 },
        beta: 6.0,
        map: LevelMap {
            top_db: 70.0,
            range_db: 45.0,
            alc: true,
        },
        palette: Palette::Inferno,
        auto_level: false,
        edge_hz: None,
        hres: true,
        level_scale: crate::sonogram_view::LEVEL_SCALE_SA,
        range_auto: false,
        interp: false,
    }
}

/// The settings other than SizeFFT / Shear / Top / auto level (always inherited).
fn look(s: &SonoSettings) -> (WindowKind, u64, f32, bool, Palette, bool, bool, bool) {
    (
        s.window,
        s.beta.to_bits(),
        s.map.range_db,
        s.map.alc,
        s.palette,
        s.hres,
        s.range_auto,
        s.interp,
    )
}

/// KarapuZ's forum workflow (8 kHz real FSK bursts): Shear Size/16 in the source, V markers
/// around one burst, Copy fragment → the burst as wide on screen as in the source; X^2 of
/// the copy → the (q) window at the same seconds per column; Filter → Shift → Resample ×2
/// (16 kHz) → Resample (11.025 kHz) keep the stretch.
#[test]
fn karapuz_burst_copy_x2_and_chain_keep_the_stretch() {
    let d = tmp("karapuz");
    let sr = 8000.0;
    let mut r = Run::new();
    let src = r.open(
        &write(&d, "b.wav", &bursts(sr, 6.0, false, 1600.0), sr),
        ChannelSelection::LEFT,
    );
    // "From normal to 16": only the Shear changes (the default automatic level stays).
    let mut s = r.settings(src);
    s.hop_ratio = Some(16);
    s.hop = s.fft_size / 16;
    r.set(src, &s);
    let fft = s.fft_size;
    let spp_src = r.spp(src);
    let spc_src = r.spc(src);
    assert!(
        (spp_src - spc_src).abs() < 1e-9,
        "source at SA's time scale: {spp_src} s/px vs {spc_src} s/col"
    );
    let burst_px_src = BURST / spp_src;
    // V markers around the third burst (2.5 … 2.75 s), 50 ms margins.
    let a = ((FIRST + 2.0 * PERIOD - 0.05) * sr) as usize;
    let b = ((FIRST + 2.0 * PERIOD + BURST + 0.05) * sr) as usize;
    r.sel(src, Selection::default().with_time(a, b));
    let copy = r.run_op(src, Operation::new(OpKind::Copy));
    let cs = r.settings(copy);
    let burst_px_copy = BURST / r.spp(copy);
    println!(
        "U-19 KarapuZ: src fft {fft} hop {} spp {spp_src:.6} burst {burst_px_src:.2} px; \
         copy fft {} hop {} ratio {:?} len {} burst {burst_px_copy:.2} px",
        s.hop,
        cs.fft_size,
        cs.hop,
        cs.hop_ratio,
        r.len(copy)
    );
    assert!(
        (burst_px_copy - burst_px_src).abs() <= 1.0,
        "burst width {burst_px_copy} px vs {burst_px_src} px in the source"
    );
    assert_eq!(cs.hop, s.hop, "Shear in samples (same sample rate)");
    assert!(cs.auto_level, "an automatic-level source stays automatic");

    // X^2 of the copy (H band around the FSK tones).
    r.sel(
        copy,
        Selection::default()
            .with_time(200, r.len(copy) - 200)
            .with_freq(1300.0, 1900.0),
    );
    r.a.handle_action(copy, ViewAction::Harmonics);
    r.frames(3);
    r.pump("X^N", |x| {
        x.harmonics.iter().all(|h| h.q.is_some() && !h.computing)
    });
    r.frames(4);
    let h = r.a.harmonics.last_mut().unwrap();
    assert_eq!(h.params().0, 2, "X^2 by default");
    let sr_q = h.q.as_ref().unwrap().signal.info.sample_rate;
    let st = h.session_state().sono.and_then(|s| s.settings).unwrap();
    let range = h.session_state().sono.and_then(|s| s.range).unwrap();
    let plot_w = f64::from(h.sono_mut().unwrap().last_plot().width());
    let spc_q = st.hop as f64 / sr_q;
    let spp_q = (range[1] - range[0]) / plot_w;
    println!(
        "U-19 X^2: sr_q {sr_q} fft {} hop {} ratio {:?}: {spc_q:.6} s/col, {spp_q:.6} s/px \
         (copy {:.6})",
        st.fft_size,
        st.hop,
        st.hop_ratio,
        r.spc(copy)
    );
    assert!(
        (spc_q - r.spc(copy)).abs() <= 0.5 / sr_q,
        "(q) seconds per column {spc_q} vs {}",
        r.spc(copy)
    );
    assert!(
        (spp_q - spc_q).abs() <= 1e-6 * spc_q,
        "(q) window at SA's time scale: {spp_q} s/px vs {spc_q} s/col"
    );
    assert_eq!(
        look(&st),
        look(&cs),
        "(q): WinF / Image / ALC / palette / HRes"
    );
    assert!(st.auto_level);

    // The chain on the copy.
    r.sel(copy, Selection::default().with_freq(1300.0, 1900.0));
    let mut prev = copy;
    let mut ops = Vec::new();
    ops.push(Operation::new(OpKind::Filter));
    let mut op = Operation::new(OpKind::Shift);
    op.params.hz = Some(-300.0);
    ops.push(op);
    let mut op = Operation::new(OpKind::Resample);
    op.params.sr = Some(16_000.0);
    ops.push(op);
    let mut op = Operation::new(OpKind::Resample);
    op.params.sr = Some(11_025.0);
    ops.push(op);
    let mut bad = Vec::new();
    for op in ops {
        let name = op.kind.name().to_string();
        if name == "filter" {
            // Filter needs the H band of its source.
            r.sel(prev, Selection::default().with_freq(1300.0, 1900.0));
        }
        let next = r.run_op(prev, op);
        let ns = r.settings(next);
        let sr_n = r.sr(next);
        let (spc, spp) = (r.spc(next), r.spp(next));
        let px = BURST / spp;
        println!(
            "U-19 chain {name}: sr {sr_n} fft {} hop {} ratio {:?}: {spc:.6} s/col, \
             {spp:.6} s/px, burst {px:.2} px",
            ns.fft_size, ns.hop, ns.hop_ratio
        );
        if (spc - spc_src).abs() > 0.5 / sr_n {
            bad.push(format!("{name}: {spc} s/col vs {spc_src}"));
        }
        if (px - burst_px_src).abs() > 1.0 {
            bad.push(format!(
                "{name}: burst {px:.2} px vs {burst_px_src:.2} px in the source \
                 ({spp:.6} s/px vs {spp_src:.6})"
            ));
        }
        assert_eq!(look(&ns), look(&cs), "{name}");
        // Hz per bin about the same: SizeFFT scaled to the nearest power of two (log).
        let want = (fft as f64 * sr_n / sr).log2();
        let cap = ((r.len(next) / 4).max(1) as f64).log2().floor().max(6.0);
        assert!(
            (ns.fft_size as f64).log2() - want.min(cap) <= 0.5 + 1e-9
                && want.min(cap) - (ns.fft_size as f64).log2() <= 0.5 + 1e-9,
            "{name}: SizeFFT {} for {fft} at {sr_n} Hz",
            ns.fft_size
        );
        prev = next;
    }
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        bad.is_empty(),
        "the chain lost the stretch:\n{}",
        bad.join("\n")
    );
}

/// Real and I/Q sources at 8 kHz, 48 kHz and 2.4 MHz: a Copy fragment keeps every setting
/// and the seconds per pixel; a resample to another rate (×1/3, ×50 down for 2.4 MHz) keeps
/// the seconds per column within half a sample; I/Q → Real of the I/Q copy too.
#[test]
fn sample_rates_real_and_iq_keep_the_stretch() {
    let d = tmp("rates");
    let mut bad = Vec::new();
    for &(sr, secs, fft, rs) in &[
        (8000.0, 3.0, 1024usize, 2666.0),
        (48_000.0, 2.0, 4096, 16_000.0),
        (2_400_000.0, 0.8, 16384, 48_000.0),
    ] {
        for complex in [false, true] {
            let mut r = Run::new();
            let ch = if complex {
                ChannelSelection::IQ
            } else {
                ChannelSelection::LEFT
            };
            let carrier = if complex { sr / 10.0 } else { sr / 5.0 };
            let name = format!("s{sr}-{complex}.wav");
            let src = r.open(
                &write(&d, &name, &bursts(sr, secs, complex, carrier), sr),
                ch,
            );
            let want = custom(fft);
            r.set(src, &want);
            let tag = format!("{sr} Hz complex={complex}");
            let spp_src = r.spp(src);
            assert!((spp_src - r.spc(src)).abs() < 1e-12, "{tag}: source scale");
            // Long enough for the source's SizeFFT (≥ 4 × SizeFFT samples).
            let a = (0.2 * sr) as usize;
            let b = ((secs - 0.05f64).min(1.45) * sr) as usize;
            r.sel(src, Selection::default().with_time(a, b));
            let copy = r.run_op(src, Operation::new(OpKind::Copy));
            assert_eq!(r.settings(copy), want, "{tag}: Copy keeps everything");
            let spp = r.spp(copy);
            assert!(
                (spp - spp_src).abs() <= 1e-9 * spp_src,
                "{tag}: copy {spp} s/px vs {spp_src}"
            );
            let mut op = Operation::new(OpKind::Resample);
            op.params.sr = Some(rs);
            let res = r.run_op(copy, op);
            let s = r.settings(res);
            let spc = r.spc(res);
            println!(
                "U-19 {tag}: resample to {rs}: fft {} hop {} ratio {:?}: {spc:.8} s/col vs \
                 {:.8}; spp {:.8}",
                s.fft_size,
                s.hop,
                s.hop_ratio,
                r.spc(src),
                r.spp(res)
            );
            assert!(
                (spc - r.spc(src)).abs() <= 0.5 / rs,
                "{tag}: resample {spc} s/col"
            );
            // The same duration: U-4's time span of the copy, so the same seconds per pixel.
            if (r.spp(res) - spp_src).abs() > 0.5 / rs {
                bad.push(format!(
                    "{tag}: resample {:.8} s/px vs {spp_src:.8} (copy {:.3} s, its span {:.3} s)",
                    r.spp(res),
                    r.len(copy) as f64 / sr,
                    spp * f64::from(r.a.views[&copy].sono.last_plot().width())
                ));
            }
            assert!(!s.auto_level && s.map.top_db == 70.0, "{tag}: fixed Top");
            assert_eq!(look(&s), look(&want), "{tag}: resample look");
            assert!(
                StftParams {
                    fft_size: s.fft_size,
                    hop: s.hop,
                    window: s.window
                }
                .validate()
                .is_ok()
            );
            if complex {
                let real = r.run_op(copy, Operation::new(OpKind::IqToReal));
                let s = r.settings(real);
                let sr_r = r.sr(real);
                println!(
                    "U-19 {tag}: I/Q → Real sr {sr_r} fft {} hop {} ratio {:?}",
                    s.fft_size, s.hop, s.hop_ratio
                );
                assert!(
                    (r.spc(real) - r.spc(src)).abs() <= 0.5 / sr_r,
                    "{tag}: I/Q → Real {} s/col",
                    r.spc(real)
                );
                assert!(
                    !s.auto_level && s.map.top_db == 70.0,
                    "{tag}: I/Q → Real Top"
                );
                assert_eq!(look(&s), look(&want), "{tag}: I/Q → Real look");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&d);
    assert!(bad.is_empty(), "the stretch on screen:\n{}", bad.join("\n"));
}

/// Very short copies (< 64, 64, 65, 255, 256 samples, also one touching the end of the
/// file): no panic, a valid SizeFFT (≥ 64, ≤ max(64, pow2_floor(len/4))), the Shear (stretch)
/// kept as an explicit Shear, the rest kept, the window at SA's scale with that Shear.
#[test]
fn very_short_copies() {
    let d = tmp("short");
    let sr = 8000.0;
    let mut r = Run::new();
    let src = r.open(
        &write(&d, "b.wav", &bursts(sr, 3.0, false, 1600.0), sr),
        ChannelSelection::LEFT,
    );
    let want = custom(2048);
    r.set(src, &want);
    let total = r.len(src);
    for (start, len) in [
        (5000, 1),
        (5000, 20),
        (5000, 63),
        (5000, 64),
        (5000, 65),
        (5000, 255),
        (5000, 256),
        (total - 100, 100),
        (0, 70),
    ] {
        r.sel(src, Selection::default().with_time(start, start + len));
        let copy = r.run_op(src, Operation::new(OpKind::Copy));
        let n = r.len(copy);
        let s = r.settings(copy);
        let cap = if n / 4 == 0 {
            64
        } else {
            (1usize << (usize::BITS - 1 - (n / 4).leading_zeros())).max(64)
        };
        println!(
            "U-19 short copy of {len} at {start}: len {n}, fft {} hop {} ratio {:?}",
            s.fft_size, s.hop, s.hop_ratio
        );
        assert!(
            s.fft_size.is_power_of_two() && s.fft_size >= 64 && s.fft_size <= cap,
            "len {n}: SizeFFT {}",
            s.fft_size
        );
        assert_eq!(s.hop, 128, "len {n}: Shear kept in samples");
        if s.fft_size != 2048 {
            assert_eq!(s.hop_ratio, None, "len {n}: explicit Shear");
        }
        assert_eq!(look(&s), look(&want), "len {n}");
        assert!(!s.auto_level && s.map.top_db == 70.0, "len {n}: fixed Top");
        let spp = r.spp(copy);
        assert!(
            (spp - 128.0 / sr).abs() < 1e-9,
            "len {n}: {spp} s/px (SA's scale with Shear 128)"
        );
        // An operation on the short copy keeps going.
        let mut op = Operation::new(OpKind::Shift);
        op.params.hz = Some(10.0);
        let sh = r.run_op(copy, op);
        let s2 = r.settings(sh);
        assert_eq!(
            (s2.fft_size, s2.hop, s2.hop_ratio),
            (s.fft_size, s.hop, s.hop_ratio)
        );
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// A copy longer than the source window's span (the source zoomed in): opens at SA's time
/// scale with the inherited Shear from its start, the same seconds per pixel as the source.
#[test]
fn copy_longer_than_the_source_span() {
    let d = tmp("long");
    let sr = 8000.0;
    let mut r = Run::new();
    let src = r.open(
        &write(&d, "b.wav", &bursts(sr, 40.0, false, 1600.0), sr),
        ChannelSelection::LEFT,
    );
    let want = custom(1024); // Shear 64: 8 ms per pixel, ~10 s on screen.
    r.set(src, &want);
    let spp_src = r.spp(src);
    let span_src = spp_src * f64::from(r.a.views[&src].sono.last_plot().width());
    r.sel(
        src,
        Selection::default().with_time((2.0 * sr) as usize, (32.0 * sr) as usize),
    );
    let copy = r.run_op(src, Operation::new(OpKind::Copy));
    let dur = r.len(copy) as f64 / sr;
    assert!(dur > span_src, "copy {dur} s vs span {span_src} s");
    assert_eq!(r.settings(copy), want);
    let range = r.a.views[&copy].sono.session_state().range.unwrap();
    assert!(range[0].abs() < 1e-9, "from its start: {range:?}");
    assert!(
        (r.spp(copy) - spp_src).abs() <= 1e-9 * spp_src,
        "{} vs {spp_src}",
        r.spp(copy)
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Every operation (fixed Top source): the fixed Top exactly for the level-preserving ones
/// (op_keeps_levels), the automatic level for the others; WinF / Image / ALC / palette /
/// HRes / smooth drawing inherited in all cases; ACF / CCF keep their own defaults. An
/// automatic-level source gives automatic-level results for every operation.
#[test]
fn fixed_top_per_operation_and_look_always_inherited() {
    let d = tmp("ops");
    let sr = 8000.0;
    let real = write(&d, "r.wav", &bursts(sr, 2.0, false, 1600.0), sr);
    let iq = write(&d, "c.wav", &bursts(sr, 2.0, true, 800.0), sr);
    for auto_src in [false, true] {
        let mut r = Run::new();
        let src = r.open(&real, ChannelSelection::LEFT);
        let csrc = r.open(&iq, ChannelSelection::IQ);
        let defaults = r.settings(src);
        let mut want = custom(1024);
        if auto_src {
            want.auto_level = true;
            want.map.top_db = 0.0;
        }
        r.set(src, &want);
        r.set(csrc, &want);
        let sel = Selection::default()
            .with_time(2000, 12_000)
            .with_freq(1200.0, 2000.0);
        r.sel(src, sel);
        r.sel(
            csrc,
            Selection::default()
                .with_time(2000, 12_000)
                .with_freq(500.0, 1100.0),
        );
        let mut cases: Vec<(DocId, Operation)> = Vec::new();
        for kind in OpKind::every() {
            let mut op = Operation::new(kind);
            let on = match kind {
                OpKind::IqToReal => csrc,
                // Heavy blind equalizer: not part of this test.
                OpKind::IsdCorrect => continue,
                // CCF is an overlay of the WF window in the UI, not a new document.
                OpKind::Ccf => continue,
                _ => src,
            };
            match kind {
                OpKind::Resample => op.params.sr = Some(11_025.0),
                OpKind::Shift => op.params.hz = Some(100.0),
                OpKind::Lowpass | OpKind::Highpass => op.params.cutoff_hz = Some(1500.0),
                OpKind::CorrectBr => {
                    op.params.br_measured = Some(98.0);
                    op.params.br_nominal = Some(100.0);
                }
                _ => {}
            }
            cases.push((on, op));
        }
        for (on, op) in cases {
            let name = op.kind.name().to_string();
            let res = r.run_op(on, op);
            let s = r.settings(res);
            let tag = format!("{name} (auto source {auto_src})");
            if name == "acf" {
                assert_eq!(s, defaults, "{tag}: a Lag window keeps its own settings");
                continue;
            }
            let keeps = crate::view_state::op_keeps_levels(&name);
            println!(
                "U-19 {tag}: keeps levels {keeps}: auto {} top {} fft {} hop {}",
                s.auto_level, s.map.top_db, s.fft_size, s.hop
            );
            if keeps && !auto_src {
                assert!(
                    !s.auto_level && s.map.top_db == 70.0,
                    "{tag}: fixed Top kept"
                );
            } else {
                assert!(s.auto_level, "{tag}: automatic level");
            }
            assert_eq!(look(&s), look(&want), "{tag}: the look");
            assert!(
                (r.spc(res) - r.spc(on)).abs() <= 0.5 / r.sr(res),
                "{tag}: {} s/col vs {}",
                r.spc(res),
                r.spc(on)
            );
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// The level-preserving list covers exactly what REQUIREMENTS U-19 names (Copy, filters,
/// band keep / remove, shifts, resample, I/Q ↔ Real, Shift & resample, Correction of BR)
/// and none of the detectors / X^N / derivative / limiter.
#[test]
fn level_preserving_list_matches_the_requirement() {
    let keep = [
        OpKind::Copy,
        OpKind::Filter,
        OpKind::RemoveBand,
        OpKind::RemoveRect,
        OpKind::Lowpass,
        OpKind::Highpass,
        OpKind::RemoveDc,
        OpKind::Shift,
        OpKind::ShiftDown,
        OpKind::ShiftDownInverted,
        OpKind::Invert,
        OpKind::Resample,
        OpKind::ShiftResampleBand,
        OpKind::IqToReal,
        OpKind::CorrectBr,
    ];
    for k in OpKind::every() {
        assert_eq!(
            crate::view_state::op_keeps_levels(k.name()),
            keep.contains(&k),
            "{k:?}"
        );
    }
}

/// Undo of an operation is one step (inheriting the settings is not an edit of the result);
/// Redo brings back the result's own settings; Reopen from the history too; a session
/// round trip keeps a clamped explicit Shear.
#[test]
fn undo_redo_reopen_and_session_keep_own_settings() {
    let d = tmp("hist");
    let sr = 8000.0;
    let mut r = Run::new();
    let file = write(&d, "b.wav", &bursts(sr, 3.0, false, 1600.0), sr);
    let src = r.open(&file, ChannelSelection::LEFT);
    let want = custom(8192);
    r.set(src, &want);
    // A short burst: SizeFFT clamped (512), Shear 512 explicit.
    r.sel(src, Selection::default().with_time(4000, 6400));
    let copy = r.run_op(src, Operation::new(OpKind::Copy));
    r.frames(10);
    let own = r.settings(copy);
    let spp_own = r.spp(copy);
    assert!(
        (spp_own - 512.0 / sr).abs() < 1e-9,
        "copy at SA's scale: {spp_own}"
    );
    assert_eq!((own.fft_size, own.hop, own.hop_ratio), (512, 512, None));
    // One Undo removes the copy (no extra "settings" step of the new window).
    let ctx = r.a.ctx.clone();
    r.a.run_command(&ctx, Command::Undo);
    r.frames(2);
    assert!(
        !r.a.graph.contains(copy),
        "one Undo must remove the copy; label now {:?}",
        r.a.history.undo_label()
    );
    // The source changes (committed without an Undo step), then Redo.
    let other = SonoSettings {
        palette: Palette::Green,
        ..custom(256)
    };
    r.a.views.get_mut(&src).unwrap().sono.set_settings(&other);
    let st = r.a.doc_state(src).unwrap();
    r.a.history.set_committed(src, st);
    r.frames(2);
    r.a.run_command(&ctx, Command::Redo);
    r.pump("redo", |a| a.graph.contains(copy));
    r.frames(3);
    assert_eq!(r.settings(copy), own, "Redo: own settings");
    let mut bad = Vec::new();
    if (r.spp(copy) - spp_own).abs() > 1e-9 {
        bad.push(format!("Redo: {} s/px vs {spp_own}", r.spp(copy)));
    }
    // Close the copy, Reopen it from the history.
    r.a.close_docs(&[copy], Some("close copy".into()));
    r.frames(2);
    assert!(!r.a.graph.contains(copy));
    let entry = crate::history::UndoEntry::Created {
        docs: vec![copy],
        label: "reopen".into(),
    };
    r.a.reopen_step(vec![copy], entry, crate::history::StepDir::New);
    r.pump("reopen", |a| a.graph.contains(copy));
    r.frames(3);
    assert_eq!(r.settings(copy), own, "Reopen: own settings");
    if (r.spp(copy) - spp_own).abs() > 1e-9 {
        bad.push(format!("Reopen: {} s/px vs {spp_own}", r.spp(copy)));
    }
    // Session round trip.
    let sess = d.join("s.sasession");
    r.a.save_session(sess.clone());
    r.pump("save", |_| sess.exists());
    let mut s = Run::new();
    s.a.open_session(sess);
    s.pump("restore", |x| x.graph.len() == 2);
    s.frames(4);
    let ids = s.a.graph.ids();
    assert_eq!(s.settings(ids[0]), other, "session: source");
    assert_eq!(
        s.settings(ids[1]),
        own,
        "session: copy keeps its clamped settings"
    );
    if (s.spp(ids[1]) - spp_own).abs() > 1e-9 {
        bad.push(format!("session: {} s/px vs {spp_own}", s.spp(ids[1])));
    }
    let _ = std::fs::remove_dir_all(&d);
    assert!(bad.is_empty(), "the copy's stretch:\n{}", bad.join("\n"));
}

/// Property-style sweep of [`clamp_stft`]: SizeFFT 16…65536 (and odd / zero values), Size/k
/// k 0…128, explicit Shear, length 0…1e6, scale 0.01…100 plus NaN / ±∞ / 0 / negative —
/// always a valid STFT, SizeFFT ≥ 64 and ≤ max(64, pow2_floor(len/4)), the stretch kept
/// within half a sample, Size/k only when it still holds.
#[test]
fn clamp_stft_property_sweep() {
    let ffts: Vec<usize> = (4..=16)
        .map(|e| 1usize << e)
        .chain([0, 1, 3, 100, 3000, 1 << 20])
        .collect();
    let ks: Vec<Option<usize>> = [None, Some(0)]
        .into_iter()
        .chain((0..=7).map(|e| Some(1usize << e)))
        .chain([Some(3), Some(100), Some(128)])
        .collect();
    let hops = [0usize, 1, 7, 128, 1000, 65_536, 1 << 30];
    let lens = [
        0usize, 1, 3, 63, 64, 65, 255, 256, 257, 1000, 4096, 100_000, 1_000_000,
    ];
    let scales = [
        0.01,
        0.02,
        0.3,
        1.0 / 3.0,
        1.0,
        1.378_125,
        2.0,
        6.0,
        100.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -2.0,
    ];
    let mut n = 0usize;
    let mut worst = 0.0f64;
    for &fft in &ffts {
        for &k in &ks {
            for &hop in &hops {
                for &len in &lens {
                    for &scale in &scales {
                        let (f, h, kk) = clamp_stft(fft, hop, k, scale, len);
                        n += 1;
                        let ctx = format!("fft {fft} hop {hop} k {k:?} len {len} scale {scale}");
                        let p = StftParams {
                            fft_size: f,
                            hop: h,
                            window: WindowKind::Hann,
                        };
                        assert!(p.validate().is_ok(), "{ctx}: {f} {h}");
                        assert!((MIN_FFT_SIZE..=MAX_FFT_SIZE).contains(&f), "{ctx}");
                        assert!(f >= 64, "{ctx}: SizeFFT {f}");
                        let cap = if len / 4 == 0 {
                            0
                        } else {
                            1usize << (usize::BITS - 1 - (len / 4).leading_zeros())
                        };
                        assert!(f <= cap.max(64), "{ctx}: SizeFFT {f} cap {cap}");
                        assert!((1..=4 * MAX_FFT_SIZE).contains(&h), "{ctx}: hop {h}");
                        if let Some(k) = kk {
                            assert!(k > 0 && (f / k).max(1) == h, "{ctx}: Size/{k} vs {f}/{h}");
                        }
                        let sc = if scale.is_finite() && scale > 0.0 {
                            scale
                        } else {
                            1.0
                        };
                        let src_hop = match k.filter(|&k| k > 0) {
                            Some(k) => (fft / k).max(1),
                            None => hop.max(1),
                        };
                        let ideal = src_hop as f64 * sc;
                        if ideal >= 1.0 && ideal <= (4 * MAX_FFT_SIZE) as f64 {
                            let err = (h as f64 - ideal).abs();
                            worst = worst.max(err);
                            assert!(err <= 0.5 + 1e-9, "{ctx}: hop {h} vs {ideal}");
                        }
                        // SizeFFT: nearest power of two (log) unless the limits cut it.
                        let ideal_f = (fft.max(1) as f64 * sc).log2();
                        let lf = (f as f64).log2();
                        let hi = (cap.clamp(64, MAX_FFT_SIZE) as f64).log2();
                        let lim = ideal_f.clamp(6.0f64.min(hi), hi);
                        assert!((lf - lim).abs() <= 0.5 + 1e-9, "{ctx}: SizeFFT {f}");
                    }
                }
            }
        }
    }
    println!("U-19 clamp_stft sweep: {n} cases, worst stretch error {worst} samples");
}

/// [`SonogramView::inherit_display`] on views of 0 … 1000 samples, real and I/Q, with odd
/// source sample rates (0, NaN, ∞, 1 Hz, 100 MHz): no panic, valid parameters.
#[test]
fn inherit_display_never_panics() {
    let ctx = egui::Context::default();
    let mut id = 100u64;
    for &len in &[0usize, 1, 16, 63, 64, 65, 255, 256, 1000] {
        for complex in [false, true] {
            for &sr in &[8000.0, 2_400_000.0] {
                for &src_sr in &[0.0, f64::NAN, f64::INFINITY, 1.0, 8000.0, 1e8] {
                    for &(fft, hop, k) in &[
                        (65536usize, 4096usize, Some(16usize)),
                        (16, 1, Some(128)),
                        (2048, 1 << 30, None),
                        (3000, 0, None),
                    ] {
                        id += 1;
                        let x = if complex {
                            sa_gen::complex_tone(sr, len, sr / 8.0, 0.5)
                        } else {
                            sa_gen::tone(sr, len, sr / 8.0, 0.5, 0.0)
                        };
                        let sig = sa_core::Signal::new(x, sr, "t");
                        let mut v = SonogramView::new(id, sig.samples, sig.info, &ctx);
                        let dset = DisplaySettings {
                            fft_size: fft,
                            hop,
                            hop_ratio: k,
                            window: WindowKind::Kaiser { beta: 5.0 },
                            beta: 5.0,
                            map: LevelMap {
                                top_db: 60.0,
                                range_db: 30.0,
                                alc: false,
                            },
                            palette: Palette::Grayscale,
                            auto_level: false,
                            range_auto: false,
                            hres: true,
                            interp: false,
                            sample_rate: src_sr,
                        };
                        v.inherit_display(&dset, true);
                        let s = v.settings();
                        let c = format!("len {len} sr {sr} src {src_sr} fft {fft} hop {hop}");
                        assert!(
                            StftParams {
                                fft_size: s.fft_size,
                                hop: s.hop,
                                window: s.window
                            }
                            .validate()
                            .is_ok(),
                            "{c}: {s:?}"
                        );
                        assert_eq!(s.palette, Palette::Grayscale, "{c}");
                        assert!(s.hres && !s.auto_level && s.map.top_db == 60.0, "{c}");
                    }
                }
            }
        }
    }
}
