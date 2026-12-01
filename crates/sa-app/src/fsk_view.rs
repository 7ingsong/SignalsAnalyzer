//! FSK-2 (D-1…D-4) and universal MFSK (D-10…D-14) demodulator window.
//!
//! * Top: Br (bound to the document's Params bar; type a value and press Enter), levels,
//!   auto phase sync (default on), coarse phase slider and fine phase (D-2), double half-wave
//!   detector (D-4), equal spacing of the level lines.
//! * Signal plot: the discriminator output around the chosen position with the zero-beat
//!   lines (symbol boundaries, D-1), the decision instants, the level lines (red: the markers
//!   on the extreme levels, blue: the lines between them; all draggable, D-10) and, for FSK-2,
//!   the decision line (yellow, draggable, D-3).
//! * Eye diagram (two symbols around the instants, D-13) and the histogram of the values at
//!   the sync instants with per-level statistics (D-3: C4FM shows four levels).
//! * Bits: Gray / natural, Invert, Differential, custom map (APCO-25 preset), output format
//!   (0/1, bytes, HEX with `x`, code map), inversion check, Copy / Save / Bit viewer (D-12,
//!   D-14, D-30).

use eframe::egui::{self, Color32, RichText};
use egui_plot::{HLine, Line, Plot, PlotPoints, Points, VLine};
use sa_analysis::fsk::{self, BitMapping, FskDemodParams, FskDemodResult, demod};
use sa_analysis::phaseplane::BitFormat;
use sa_core::{DocId, Selection, Signal, SignalParams};
use sa_jobs::{JobHandle, JobOutcome};

const LEVEL: Color32 = Color32::from_rgb(90, 150, 255);
const EXTREME: Color32 = Color32::from_rgb(240, 70, 70);
const DECISION: Color32 = Color32::from_rgb(250, 210, 50);
const TRACE: Color32 = Color32::from_rgb(110, 220, 120);
/// Integrate-and-dump window set by the APCO-25 preset (C4FM SER 0.101 → 0.039 at 16 dB).
const APCO25_INTEGRATE: f64 = 0.5;

/// Actions for the app.
#[derive(Debug, Clone)]
pub enum FskAction {
    /// Set the document's Br.
    SetBr(f64),
    /// Open the bit viewer with these bits.
    BitViewer(Vec<u8>, String),
    /// Save data to a file chosen by the user (`ext` suggestion).
    Save(Vec<u8>, &'static str),
}

/// Mapping preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MapPreset {
    Natural,
    Gray,
    Apco25,
    Custom,
}

/// A demodulator window.
pub struct FskWin {
    pub id: u64,
    pub doc: DocId,
    doc_title: String,
    pub open: bool,
    sel: Selection,
    signal: Signal,
    pub params: FskDemodParams,
    fsk2: bool,
    preset: MapPreset,
    map_text: String,
    invert: bool,
    differential: bool,
    format: BitFormat,
    job: Option<JobHandle<Result<FskDemodResult, String>>>,
    result: Option<FskDemodResult>,
    error: Option<String>,
    dirty: bool,
    /// First symbol shown in the signal plot.
    pos: usize,
    /// Symbols shown.
    span: usize,
    drag: Option<i32>,
    br_text: String,
    status: Option<String>,
    /// Generation of `result` (bumped on every new result or when it is cleared).
    result_gen: u64,
    /// The user changed the integrate window (otherwise it follows the levels' default).
    integrate_set: bool,
    /// Bits of the current result and mapping (computed once per result / mapping change,
    /// never per frame).
    cache: Option<(BitsKey, std::sync::Arc<BitsCache>)>,
}

/// Key of the bit cache: result generation, mapping preset, custom map, invert,
/// differential, format, levels.
type BitsKey = (u64, u8, String, bool, bool, BitFormat, u32);

/// Mapped bits of a result, with their text and inversion check.
#[derive(Debug)]
pub(crate) struct BitsCache {
    pub codes: Vec<u32>,
    pub bits: Vec<u8>,
    pub runs: demod::RunStats,
    /// The first [`BITS_SHOWN`] characters in the chosen format.
    pub text: String,
}

/// Characters of the bit stream shown in the window.
pub const BITS_SHOWN: usize = 4000;

impl std::fmt::Debug for FskWin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FskWin")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl FskWin {
    /// New window on the V fragment `sel` of `signal`; `levels` 2 → FSK-2.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: u64,
        doc: DocId,
        title: &str,
        signal: Signal,
        sel: Selection,
        params: &SignalParams,
        levels: u32,
        markers: Option<(f64, f64)>,
    ) -> FskWin {
        let br = params.baud_rate.map_or(0.0, |b| b.value);
        let levels = levels.clamp(2, demod::MAX_LEVELS);
        // Default markers: the 2 % / 98 % quantiles of a decimated copy.
        let (lo, hi) = markers.unwrap_or_else(|| quantiles(&signal, &sel));
        let fsk2 = levels == 2;
        let p = FskDemodParams::new(br, levels, lo, hi);
        FskWin {
            id,
            doc,
            doc_title: title.to_string(),
            open: true,
            sel,
            signal,
            params: p,
            fsk2,
            preset: MapPreset::Natural,
            map_text: String::new(),
            invert: false,
            differential: false,
            format: BitFormat::Bits,
            job: None,
            result: None,
            error: None,
            dirty: true,
            pos: 0,
            span: 24,
            drag: None,
            br_text: if br > 0.0 {
                format!("{br}")
            } else {
                String::new()
            },
            status: None,
            result_gen: 0,
            integrate_set: false,
            cache: None,
        }
    }

    /// No job running.
    pub fn is_settled(&mut self) -> bool {
        self.poll();
        self.job.is_none() && !self.dirty
    }

    /// Window title (follows the number of levels).
    pub fn title(&self) -> String {
        if self.fsk2 {
            format!("FSK-2: {}", self.doc_title)
        } else {
            format!("MFSK-{}: {}", self.params.levels, self.doc_title)
        }
    }

    /// Screenshot mode settings.
    pub fn apply_kv(&mut self, k: &str, v: &str) {
        let num = v.parse::<f64>().ok();
        match k {
            "br" => {
                if let Some(b) = num {
                    self.params.br = b;
                    self.br_text = v.to_string();
                }
            }
            "lo" => self.params.lo = num.unwrap_or(self.params.lo),
            "hi" => self.params.hi = num.unwrap_or(self.params.hi),
            "levels" => {
                if let Some(n) = num {
                    self.params.levels = (n as u32).clamp(2, demod::MAX_LEVELS);
                    self.fsk2 = self.params.levels == 2;
                }
            }
            "threshold" => self.params.threshold = num,
            "rectify" => self.params.set_rectify(v != "0"),
            "rect_centre" => self.params.rect_centre = num,
            "map" if v == "apco25" => self.select_apco25(),
            "gray" => self.preset = MapPreset::Gray,
            "pos" => self.pos = num.map_or(0, |n| n as usize),
            "format" => {
                if let Some(f) = BitFormat::parse(v) {
                    self.format = f;
                }
            }
            _ => eprintln!("unknown FSK demodulator key '{k}'"),
        }
        self.dirty = true;
    }

    fn poll(&mut self) {
        if let Some(h) = &mut self.job
            && let Some(o) = h.take_result()
        {
            self.job = None;
            match o {
                JobOutcome::Done(Ok(r)) => self.set_result(r),
                JobOutcome::Done(Err(e)) => {
                    self.error = Some(e);
                    self.clear_result();
                }
                JobOutcome::Panicked(m) => {
                    self.error = Some(format!("internal error: {m}"));
                    self.clear_result();
                }
                JobOutcome::Cancelled => {}
            }
        }
    }

    /// Select the APCO-25 map preset: unless the user set the integrate window, it becomes
    /// [`APCO25_INTEGRATE`] (C4FM SER 0.101 → 0.039 at 16 dB).
    fn select_apco25(&mut self) {
        self.preset = MapPreset::Apco25;
        if !self.integrate_set && self.params.integrate != APCO25_INTEGRATE {
            self.params.integrate = APCO25_INTEGRATE;
            self.dirty = true;
        }
    }

    /// A new result (bit cache invalidated).
    pub(crate) fn set_result(&mut self, r: FskDemodResult) {
        self.result = Some(r);
        self.result_gen += 1;
        self.cache = None;
        self.error = None;
    }

    /// No result (failed run / invalid parameters): the bit cache goes too.
    pub(crate) fn clear_result(&mut self) {
        self.result = None;
        self.result_gen += 1;
        self.cache = None;
    }

    fn start(&mut self) {
        self.dirty = false;
        let (s, sel, p) = (self.signal.clone(), self.sel, self.params.clone());
        if let Err(e) = p.check(s.info.sample_rate) {
            self.error = Some(e);
            self.clear_result();
            self.job = None;
            return;
        }
        self.job = Some(sa_jobs::spawn("FSK demodulator", move |ctx| {
            let prog = crate::loader::job_progress(ctx, 1.0);
            Ok(fsk::demodulate(&s, &sel, &p, &prog).map_err(|e| e.to_string()))
        }));
    }

    /// Bit mapping for `m` levels.
    fn mapping(&self, m: u32) -> Result<BitMapping, String> {
        Ok(BitMapping {
            gray: self.preset == MapPreset::Gray,
            invert: self.invert,
            differential: self.differential,
            custom: match self.preset {
                MapPreset::Apco25 => Some(demod::parse_map(demod::APCO25_MAP, m)?),
                MapPreset::Custom => Some(demod::parse_map(&self.map_text, m)?),
                _ => None,
            },
        })
    }

    /// Bits for the bit viewer (screenshot mode).
    pub fn bits_for_viewer(&mut self) -> Option<Vec<u8>> {
        self.bits().map(|b| b.bits.clone())
    }

    /// Mapped bits of the current result and mapping, cached per (result generation,
    /// mapping, format).
    pub(crate) fn bits(&mut self) -> Option<std::sync::Arc<BitsCache>> {
        // The levels of the result (not the live parameters, which may already be edited
        // while the next run is pending); no result → no bits.
        let levels = self.result.as_ref()?.params.levels;
        let key: BitsKey = (
            self.result_gen,
            self.preset as u8,
            self.map_text.clone(),
            self.invert,
            self.differential,
            self.format,
            levels,
        );
        if let Some((k, c)) = &self.cache
            && *k == key
        {
            return Some(c.clone());
        }
        let map = self.mapping(levels).ok()?;
        let r = self.result.as_ref()?;
        let (codes, bits) = demod::map_symbols(&r.symbols, levels, &map);
        let runs = demod::run_stats(&bits);
        let v = demod::format_bits(
            &bits[..bits.len().min(BITS_SHOWN * 8)],
            &codes[..codes.len().min(BITS_SHOWN)],
            levels,
            self.format,
        );
        let text = String::from_utf8_lossy(&v[..v.len().min(BITS_SHOWN)]).into_owned();
        let c = std::sync::Arc::new(BitsCache {
            codes,
            bits,
            runs,
            text,
        });
        self.cache = Some((key, c.clone()));
        Some(c)
    }

    /// Draw the window.
    pub fn ui(&mut self, ui: &mut egui::Ui, doc_params: &SignalParams) -> Vec<FskAction> {
        self.poll();
        let mut actions = Vec::new();
        // Br follows the Params bar unless typed here.
        if let Some(b) = doc_params.baud_rate
            && (b.value - self.params.br).abs() > 1e-12
            && self.br_text.parse::<f64>().ok() != Some(b.value)
        {
            self.params.br = b.value;
            self.br_text = format!("{}", b.value);
            self.dirty = true;
        }
        let before = self.params.clone();
        ui.horizontal_wrapped(|ui| {
            ui.label("Br");
            let r = ui.add(egui::TextEdit::singleline(&mut self.br_text).desired_width(80.0));
            if r.lost_focus()
                && ui.input(|i| i.key_pressed(egui::Key::Enter))
                && let Ok(v) = self.br_text.trim().parse::<f64>()
                && v > 0.0
            {
                self.params.br = v;
                actions.push(FskAction::SetBr(v));
            }
            r.on_hover_text("Symbol rate; type and press Enter (D-1)");
            ui.label("Bd");
            ui.separator();
            if !self.fsk2 {
                ui.label("Levels");
                if ui
                    .add(egui::DragValue::new(&mut self.params.levels).range(2..=demod::MAX_LEVELS))
                    .on_hover_text("Number of levels 2…256 (D-10)")
                    .changed()
                    && !self.integrate_set
                {
                    self.params.integrate = demod::default_integrate(self.params.levels);
                }
            }
            ui.checkbox(&mut self.params.auto_phase, "Auto phase")
                .on_hover_text("Automatic phase synchronization from the symbol transitions (D-2)");
            ui.add_enabled_ui(!self.params.auto_phase, |ui| {
                ui.label("phase");
                ui.add(egui::Slider::new(&mut self.params.phase, 0.0..=1.0).step_by(0.005))
                    .on_hover_text("Coarse phasing: position of a symbol boundary (symbols)");
            });
            ui.label("fine");
            ui.add(
                egui::DragValue::new(&mut self.params.fine)
                    .range(-0.5..=0.5)
                    .speed(0.002)
                    .max_decimals(3),
            )
            .on_hover_text("Fine phase of the decision instant (symbols)");
            ui.label("integrate");
            if ui
                .add(
                    egui::DragValue::new(&mut self.params.integrate)
                        .range(0.0..=0.9)
                        .speed(0.01)
                        .max_decimals(2),
                )
                .on_hover_text(
                    "Integrate-and-dump window around the decision instant, symbols (0 = point \
                     sample). Default 0.5 for FSK-2, 0 for MFSK (close levels). For C4FM / \
                     raised-cosine 4-level FSK at low SNR try 0.5: SER 0.10 → 0.04 at 16 dB. \
                     The level display always shows point samples.",
                )
                .changed()
            {
                self.integrate_set = true;
            }
            let mut rect = self.params.rectify;
            if ui
                .checkbox(&mut rect, "Double half-wave")
                .on_hover_text(
                    "Double half-wave detector (D-4): decide on |x − c|, c frozen at the middle \
                     of the markers when switched on; the ±1/±3 levels of C4FM fold into \
                     inner/outer — set the markers on the folded levels",
                )
                .changed()
            {
                self.params.set_rectify(rect);
            }
            if self.params.rectify {
                let mut c = self.params.rect_centre();
                ui.label("c");
                if ui
                    .add(egui::DragValue::new(&mut c).speed(1.0).max_decimals(3))
                    .on_hover_text("Centre of the double half-wave detector (raw domain)")
                    .changed()
                {
                    self.params.rect_centre = Some(c);
                }
            }
            if !self.fsk2
                && ui
                    .button("Equal spacing")
                    .on_hover_text("Reset the inner level lines to equal spacing")
                    .clicked()
            {
                self.params.level_lines = None;
            }
        });
        if self.params != before {
            self.dirty = true;
        }
        // Keep custom lines consistent with the level count.
        if let Some(l) = &self.params.level_lines
            && l.len() != self.params.levels as usize
        {
            self.params.level_lines = None;
        }
        if self.dirty {
            self.start();
        }
        self.bit_controls(ui, &mut actions);
        if let Some(e) = &self.error {
            ui.label(RichText::new(e).color(Color32::from_rgb(255, 120, 90)));
        }
        if let Some(r) = &self.result {
            if r.params.auto_phase && !r.timing.locked {
                ui.label(
                    RichText::new(format!(
                        "Clock line weak ({:.1} dB): check Br",
                        r.timing.line_db
                    ))
                    .color(Color32::from_rgb(255, 160, 60)),
                );
            }
            if !r.params.rectify && r.lines.len() >= 2 {
                let (b0, b1) =
                    fsk::suggested_band(r.lines[0], r.lines[r.lines.len() - 1], r.params.br);
                ui.label(
                    RichText::new(format!(
                        "Tip: phase detector H band {b0:.1}…{b1:.1} Hz (tones ± Br/2) gives the \
                         lowest implementation loss"
                    ))
                    .weak()
                    .size(11.0),
                );
            }
        }
        let h = (ui.available_height() - 120.0).max(200.0);
        ui.horizontal(|ui| {
            let w = ui.available_width();
            ui.allocate_ui_with_layout(
                egui::vec2(w * 0.62, h),
                egui::Layout::top_down(egui::Align::Min),
                |ui| self.signal_plot(ui, h),
            );
            ui.vertical(|ui| {
                ui.set_width(w * 0.36);
                self.eye_plot(ui, h * 0.55);
                self.level_panel(ui, h * 0.45 - 8.0);
            });
        });
        self.bit_text(ui);
        actions
    }

    fn bit_controls(&mut self, ui: &mut egui::Ui, actions: &mut Vec<FskAction>) {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Bits").strong());
            egui::ComboBox::from_id_salt(("fsk_map", self.id))
                .selected_text(match self.preset {
                    MapPreset::Natural => "Natural",
                    MapPreset::Gray => "Gray",
                    MapPreset::Apco25 => "APCO-25",
                    MapPreset::Custom => "Custom map",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.preset, MapPreset::Natural, "Natural");
                    ui.selectable_value(&mut self.preset, MapPreset::Gray, "Gray");
                    if ui
                        .selectable_label(self.preset == MapPreset::Apco25, "APCO-25")
                        .on_hover_text(format!(
                            "C4FM dibits from the lowest level: {}. Also sets the integrate \
                             window to {APCO25_INTEGRATE} symbols (unless you changed it): \
                             C4FM SER 0.101 → 0.039 at 16 dB",
                            demod::APCO25_MAP
                        ))
                        .clicked()
                    {
                        self.select_apco25();
                    }
                    ui.selectable_value(&mut self.preset, MapPreset::Custom, "Custom map");
                });
            if self.preset == MapPreset::Custom {
                ui.add(
                    egui::TextEdit::singleline(&mut self.map_text)
                        .desired_width(160.0)
                        .hint_text("0:10,1:00,2:01,3:11"),
                )
                .on_hover_text("Bits per level (0 = lowest), e.g. 0→10, 1→00, 2→01, 3→11 (D-14)");
            }
            ui.checkbox(&mut self.invert, "Invert");
            ui.checkbox(&mut self.differential, "Differential");
            for f in BitFormat::ALL {
                ui.selectable_value(&mut self.format, f, f.label());
            }
            let bits = self.bits();
            let m_res = self
                .result
                .as_ref()
                .map_or(self.params.levels, |r| r.params.levels);
            if let Some(c) = &bits {
                let (codes, bits) = (&c.codes, &c.bits);
                if ui.button("Copy").clicked() {
                    let v = demod::format_bits(bits, codes, m_res, self.format);
                    ui.ctx().copy_text(String::from_utf8_lossy(&v).into_owned());
                    self.status = Some("Copied".into());
                }
                if ui.button("Save…").clicked() {
                    let v = demod::format_bits(bits, codes, m_res, self.format);
                    let ext = if self.format == BitFormat::Bytes {
                        "bin"
                    } else {
                        "txt"
                    };
                    actions.push(FskAction::Save(v, ext));
                }
                if ui
                    .button("Bit viewer")
                    .on_hover_text("Open the bits in the bit stream viewer (D-30)")
                    .clicked()
                {
                    actions.push(FskAction::BitViewer(bits.clone(), self.title()));
                }
            }
            if self.job.is_some() {
                ui.spinner();
            }
            if let Some(s) = &self.status {
                ui.label(RichText::new(s).weak());
            }
        });
        if let Err(e) = self.mapping(
            self.result
                .as_ref()
                .map_or(self.params.levels, |r| r.params.levels),
        ) {
            ui.label(RichText::new(e).color(Color32::from_rgb(255, 160, 80)));
        }
    }

    fn signal_plot(&mut self, ui: &mut egui::Ui, h: f32) {
        let Some(r) = self.result.as_ref() else {
            ui.label(RichText::new("demodulating…").weak());
            return;
        };
        let n = r.instants.len();
        ui.horizontal(|ui| {
            ui.label("Symbol");
            let mx = n.saturating_sub(1).max(1);
            ui.add(egui::Slider::new(&mut self.pos, 0..=mx));
            ui.label("span");
            ui.add(egui::DragValue::new(&mut self.span).range(4..=400));
        });
        let sr = r.sr;
        let sps = sr / r.params.br;
        let k0 = self.pos.min(n.saturating_sub(1));
        let k1 = (k0 + self.span).min(n);
        let (t0, t1) = if n > 0 {
            (r.instants[k0] - sps, r.instants[k1.max(1) - 1] + sps)
        } else {
            (0.0, 1.0)
        };
        let x: Vec<f32> = match &self.signal.samples {
            sa_core::Samples::Real(v) => {
                let a = t0.max(0.0) as usize;
                let b = (t1.max(0.0) as usize + 2).min(v.len());
                v[a.min(b)..b].to_vec()
            }
            sa_core::Samples::Complex(v) => {
                let a = t0.max(0.0) as usize;
                let b = (t1.max(0.0) as usize + 2).min(v.len());
                v[a.min(b)..b].iter().map(|c| c.re).collect()
            }
        };
        let base = t0.max(0.0).floor();
        let centre = r.params.rect_centre();
        let rect = r.params.rectify;
        let pts: PlotPoints<'_> = x
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let v = if rect {
                    (f64::from(v) - centre).abs()
                } else {
                    f64::from(v)
                };
                [(base + i as f64) / sps, v]
            })
            .collect();
        let lines = r.lines.clone();
        let thr = r.threshold;
        let drag = self.drag;
        let resp = Plot::new(("fsk_sig", self.id))
            .height(h - 30.0)
            .allow_drag(false)
            .allow_boxed_zoom(false)
            .x_axis_label("symbols (zero-beat lines at the boundaries)")
            .show(ui, |pu| {
                pu.line(Line::new("signal", pts).color(TRACE).width(1.0));
                // Zero-beat lines (symbol boundaries, D-1) and the instants.
                for &t in &r.instants[k0..k1] {
                    pu.vline(
                        VLine::new("", t / sps - 0.5)
                            .color(Color32::from_gray(70))
                            .width(1.0),
                    );
                }
                let inst: PlotPoints<'_> = r.instants[k0..k1]
                    .iter()
                    .zip(&r.values[k0..k1])
                    .map(|(&t, &v)| [t / sps, f64::from(v)])
                    .collect();
                pu.points(
                    Points::new("instants", inst)
                        .radius(3.5)
                        .color(Color32::from_rgb(230, 60, 200)),
                );
                let m = lines.len();
                for (i, &l) in lines.iter().enumerate() {
                    let extreme = i == 0 || i + 1 == m;
                    pu.hline(
                        HLine::new("", l)
                            .color(if extreme { EXTREME } else { LEVEL })
                            .width(if extreme { 1.8 } else { 1.0 }),
                    );
                }
                if let Some(t) = thr {
                    pu.hline(HLine::new("decision", t).color(DECISION).width(1.5));
                }
                let r = pu.response().clone();
                let ptr = pu.pointer_coordinate();
                let tr = *pu.transform();
                let mut out = (None, None);
                if r.drag_started()
                    && let Some(p) = ptr
                {
                    let py = tr.position_from_point_y(p.y);
                    let mut cand: Vec<(i32, f32)> = lines
                        .iter()
                        .enumerate()
                        .map(|(i, &l)| (i as i32, (tr.position_from_point_y(l) - py).abs()))
                        .collect();
                    if let Some(t) = thr {
                        cand.push((-1, (tr.position_from_point_y(t) - py).abs()));
                    }
                    out.0 = cand
                        .into_iter()
                        .filter(|c| c.1 <= 7.0)
                        .min_by(|a, b| a.1.total_cmp(&b.1))
                        .map(|c| c.0);
                }
                if r.dragged()
                    && let Some(p) = ptr
                {
                    out.1 = Some(p.y);
                }
                out
            });
        let (start, val) = resp.inner;
        if resp.response.drag_started() {
            self.drag = start;
        }
        if let (Some(i), Some(v)) = (self.drag.or(drag), val) {
            self.move_line(i, v);
        }
        if resp.response.drag_stopped() {
            self.drag = None;
        }
    }

    fn move_line(&mut self, i: i32, v: f64) {
        let m = self.params.levels as usize;
        if i < 0 {
            self.params.threshold = Some(v);
        } else if self.params.level_lines.is_none() && (i == 0 || i as usize == m - 1) {
            // Extreme marker: the equal-spaced lines follow.
            if i == 0 {
                self.params.lo = v;
            } else {
                self.params.hi = v;
            }
        } else {
            let mut l = self.params.lines();
            l[i as usize] = v;
            if i == 0 {
                self.params.lo = v;
            }
            if i as usize == m - 1 {
                self.params.hi = v;
            }
            self.params.level_lines = Some(l);
        }
        self.dirty = true;
    }

    fn eye_plot(&self, ui: &mut egui::Ui, h: f32) {
        let Some(r) = &self.result else { return };
        Plot::new(("fsk_eye", self.id))
            .height(h)
            .allow_drag(false)
            .allow_zoom(false)
            .allow_scroll(false)
            .x_axis_label("symbols (eye)")
            .show(ui, |pu| {
                let pps = demod::EYE_PPS as f64;
                for tr in r.eye.iter().take(200) {
                    let pts: PlotPoints<'_> = tr
                        .iter()
                        .enumerate()
                        .map(|(j, &v)| [j as f64 / pps - 1.0, f64::from(v)])
                        .collect();
                    pu.line(
                        Line::new("", pts)
                            .color(Color32::from_rgba_unmultiplied(110, 220, 120, 60))
                            .width(1.0),
                    );
                }
                pu.vline(VLine::new("", 0.0).color(Color32::WHITE).width(1.0));
                for &l in &r.lines {
                    pu.hline(HLine::new("", l).color(LEVEL.gamma_multiply(0.6)));
                }
            });
    }

    fn level_panel(&self, ui: &mut egui::Ui, h: f32) {
        let Some(r) = &self.result else { return };
        ui.label(RichText::new("Levels at the sync instants").strong());
        let hist = &r.sync_hist;
        let mx = hist.counts.iter().copied().fold(0.0, f64::max).max(1.0);
        Plot::new(("fsk_lv", self.id))
            .height((h - 70.0).max(60.0))
            .allow_drag(false)
            .allow_zoom(false)
            .allow_scroll(false)
            .show_axes([false, true])
            .show(ui, |pu| {
                let bw = hist.bin_width();
                let bars: Vec<egui_plot::Bar> = hist
                    .counts
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| **c > 0.0)
                    .map(|(k, &c)| egui_plot::Bar::new(hist.centre(k), c / mx).width(bw))
                    .collect();
                pu.bar_chart(
                    egui_plot::BarChart::new("levels", bars)
                        .horizontal()
                        .color(TRACE),
                );
                for &l in &r.lines {
                    pu.hline(HLine::new("", l).color(LEVEL.gamma_multiply(0.6)));
                }
            });
        let t = &r.timing;
        ui.label(
            RichText::new(format!(
                "{} symbols · {} phase {:.3} · clock line {:.1} dB · Br {:.4} Bd · ambiguous {:.2} %",
                r.symbols.len(),
                if r.params.auto_phase { "auto" } else { "manual" },
                if t.phase > 0.9995 { 0.0 } else { t.phase },
                t.line_db,
                t.br_tracked,
                100.0 * r.ambiguous
            ))
            .monospace()
            .size(11.0),
        );
    }

    fn bit_text(&mut self, ui: &mut egui::Ui) {
        let Some(c) = self.bits() else {
            return;
        };
        ui.label(
            RichText::new(format!("Inversion check: {}", c.runs.summary()))
                .size(11.0)
                .weak(),
        );
        let text = c.text.clone();
        egui::ScrollArea::vertical()
            .id_salt(("fsk_bits", self.id))
            .max_height(60.0)
            .show(ui, |ui| {
                ui.add(egui::Label::new(RichText::new(text).monospace().size(11.0)).wrap());
            });
    }
}

/// 2 % / 98 % quantiles of the V fragment (decimated to ≤ 200k values).
fn quantiles(signal: &Signal, sel: &Selection) -> (f64, f64) {
    let len = signal.info.len;
    let (a, b) = sel.time_clamped(len).unwrap_or((0, len));
    let step = ((b - a) / 200_000).max(1);
    let mut v: Vec<f32> = (a..b)
        .step_by(step)
        .map(|i| match &signal.samples {
            sa_core::Samples::Real(x) => x[i],
            sa_core::Samples::Complex(x) => x[i].re,
        })
        .filter(|v| v.is_finite())
        .collect();
    if v.is_empty() {
        return (-1.0, 1.0);
    }
    v.sort_by(f32::total_cmp);
    let q = |f: f64| f64::from(v[((v.len() - 1) as f64 * f) as usize]);
    let (lo, hi) = (q(0.02), q(0.98));
    if hi > lo {
        (lo, hi)
    } else {
        (lo - 1.0, lo + 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Like M4 N1: a new result and any mapping change replace the cached bits / text /
    /// inversion check; an unchanged state reuses the cache.
    #[test]
    fn bit_cache_follows_results_and_mapping() {
        let p = sa_gen::FskParams {
            sample_rate: 8000.0,
            carrier: 1500.0,
            shift: 200.0,
            levels: 2,
            baud: 100.0,
            len: 16_000,
            amp: 0.5,
            complex: false,
            seed: 3,
        };
        let mk = |seed: u64| {
            let mut q = p;
            q.seed = seed;
            let x = sa_gen::fsk(&q);
            let z = sa_dsp::discriminator::phase_detector(
                &x,
                8000.0,
                Some((1200.0, 1800.0)),
                None,
                true,
                &sa_dsp::no_progress,
            )
            .unwrap();
            Signal::new(z.into(), 8000.0, "f")
        };
        let s1 = mk(1);
        let dp = FskDemodParams::new(100.0, 2, 1400.0, 1600.0);
        let r1 = fsk::demodulate(&s1, &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
        let mut w = FskWin::new(
            1,
            DocId(1),
            "t",
            s1.clone(),
            Selection::default(),
            &SignalParams::default(),
            2,
            Some((1400.0, 1600.0)),
        );
        w.set_result(r1);
        let c1 = w.bits().unwrap();
        // Same state: the same cached object.
        assert!(std::sync::Arc::ptr_eq(&c1, &w.bits().unwrap()));
        // Invert: new bits, complementary.
        w.invert = true;
        let c2 = w.bits().unwrap();
        assert!(!std::sync::Arc::ptr_eq(&c1, &c2));
        assert!(c1.bits.iter().zip(&c2.bits).all(|(a, b)| a ^ b == 1));
        assert_eq!(c1.runs.ones, c2.runs.zeros);
        w.invert = false;
        // A new result with the same symbol count replaces the cache.
        let r2 = fsk::demodulate(&mk(2), &Selection::default(), &dp, &sa_dsp::no_progress).unwrap();
        w.set_result(r2);
        let c3 = w.bits().unwrap();
        assert_ne!(c1.text, c3.text);
        // Format change re-renders the text.
        w.format = BitFormat::Hex;
        assert!(w.bits().unwrap().text.contains('x'));
        // Levels edited while the next run is pending: the bits stay those of the result
        // (its own M), not re-mapped with the live M.
        let before = w.bits().unwrap().bits.clone();
        w.params.levels = 4;
        let during = w.bits().unwrap();
        assert_eq!(during.bits, before, "bits of the result, M = 2");
        assert_eq!(during.bits.len(), during.codes.len());
        // A failed run clears the result: no stale bits.
        w.clear_result();
        assert!(w.bits().is_none());
        assert!(w.bits_for_viewer().is_none());
    }

    /// M5 carry-over: the APCO-25 preset sets integrate 0.5 unless the user changed it.
    #[test]
    fn apco25_preset_sets_integrate() {
        let s = Signal::new(vec![0.0f32; 800].into(), 8000.0, "f");
        let mk = || {
            FskWin::new(
                1,
                DocId(1),
                "t",
                s.clone(),
                Selection::default(),
                &SignalParams::default(),
                4,
                Some((-1.0, 1.0)),
            )
        };
        let mut w = mk();
        assert_eq!(w.params.integrate, demod::default_integrate(4));
        w.select_apco25();
        assert_eq!(w.preset, MapPreset::Apco25);
        assert_eq!(w.params.integrate, APCO25_INTEGRATE);
        let mut w = mk();
        w.params.integrate = 0.2;
        w.integrate_set = true;
        w.select_apco25();
        assert_eq!(w.params.integrate, 0.2, "user value kept");
        let mut w = mk();
        w.apply_kv("map", "apco25");
        assert_eq!(w.params.integrate, APCO25_INTEGRATE);
    }
}
