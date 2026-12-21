//! File › Generate signal… — the Signal Generator dialog (GEN-1, GEN-2; SA's separate OCG
//! program).
//!
//! The dialog edits a [`sa_gen::GenSpec`] directly: every control is one `sa gen` flag, and the
//! equivalent command line is shown (and copyable) at the bottom, so the CLI reproduces the
//! signal bit for bit (CLI parity). "Open" makes a new document window without a file,
//! "Save As…" writes WAV or RAW I/Q with the settings in the file's metadata and opens it;
//! both run in a background job (`loader::run_generate`).

use eframe::egui::{self, Color32, RichText};
use sa_gen::{GenKind, GenSpec, OfdmModulation, OfdmPreset, PulseKind};

use crate::loader::SaveFormat;
use crate::ui_kit::{num_field, num_field_valid};

/// What the user asked for.
#[derive(Debug, Clone, PartialEq)]
pub enum GenAction {
    /// Generate and open as a new document.
    Open(GenSpec),
    /// Choose a file, generate, save in this format and open the file.
    SaveAs(GenSpec, SaveFormat),
}

/// Window id of the Signal Generator (context help, X-1).
pub fn window_id() -> egui::Id {
    egui::Id::unique("signal_generator")
}

/// State of the Signal Generator dialog (kept while the app runs, so the last settings are
/// shown again).
#[derive(Debug, Clone)]
pub struct GenDialog {
    /// Window visible.
    pub open: bool,
    /// The settings.
    pub spec: GenSpec,
    /// Save As format.
    pub format: SaveFormat,
    /// Text of the OFDM pilot list and of the added tones (parsed on edit).
    pilots_text: String,
    tones_text: String,
    /// Parse error of one of the texts.
    text_error: Option<String>,
}

impl Default for GenDialog {
    fn default() -> Self {
        GenDialog::new(GenSpec::dialog_default())
    }
}

/// PSK orders offered (any 2…256 is accepted by `sa gen --order`).
const PSK_ORDERS: [u32; 6] = [2, 4, 8, 16, 32, 64];
const QAM_ORDERS: [u32; 3] = [16, 32, 64];

impl GenDialog {
    /// A closed dialog with `spec`.
    pub fn new(spec: GenSpec) -> GenDialog {
        let mut d = GenDialog {
            open: false,
            spec,
            format: SaveFormat::WavF32,
            pilots_text: String::new(),
            tones_text: String::new(),
            text_error: None,
        };
        d.sync_texts();
        d
    }

    fn sync_texts(&mut self) {
        self.pilots_text = self
            .spec
            .ofdm
            .pilots
            .as_deref()
            .map(join_list)
            .unwrap_or_default();
        self.tones_text = self
            .spec
            .add_tone
            .iter()
            .map(|(f, a)| format!("{f}:{a}"))
            .collect::<Vec<_>>()
            .join(", ");
    }

    /// Show the dialog; returns the button the user pressed. `busy`: a generator job runs.
    pub fn show(&mut self, ctx: &egui::Context, busy: bool) -> Option<GenAction> {
        if !self.open {
            return None;
        }
        let mut open = true;
        let mut action = None;
        egui::Window::new("Signal Generator")
            .id(window_id())
            .open(&mut open)
            .resizable(false)
            .collapsible(false)
            .default_width(460.0)
            .show(ctx, |ui| action = self.body(ui, busy));
        if !open {
            self.open = false;
        }
        action
    }

    fn body(&mut self, ui: &mut egui::Ui, busy: bool) -> Option<GenAction> {
        let mut action = None;
        egui::Grid::new("gen_common")
            .num_columns(2)
            .spacing([12.0, 6.0])
            .show(ui, |ui| {
                ui.label("Signal");
                let mut kind = self.spec.kind;
                egui::ComboBox::from_id_salt("gen_kind")
                    .selected_text(kind.label())
                    .width(200.0)
                    .show_ui(ui, |ui| {
                        for k in GenKind::DIALOG {
                            ui.selectable_value(&mut kind, k, k.label());
                        }
                    });
                if kind != self.spec.kind {
                    self.spec.set_kind(kind);
                }
                ui.end_row();
                self.common_rows(ui);
            });
        ui.separator();
        egui::Grid::new(("gen_params", self.spec.kind.name()))
            .num_columns(2)
            .spacing([12.0, 6.0])
            .show(ui, |ui| self.kind_rows(ui));
        ui.separator();
        egui::Grid::new("gen_noise")
            .num_columns(2)
            .spacing([12.0, 6.0])
            .show(ui, |ui| self.noise_rows(ui));
        ui.separator();
        // Summary or the problem.
        let valid = match self.spec.validate() {
            Ok((sr, n)) => {
                ui.label(format!(
                    "{} — {n} samples, {:.3} s at {} Hz, {}",
                    self.spec.title(),
                    n as f64 / sr,
                    fmt_num(sr),
                    if self.spec.complex { "I/Q" } else { "real" }
                ));
                self.text_error.is_none()
            }
            Err(e) => {
                ui.label(RichText::new(e.to_string()).color(Color32::from_rgb(230, 180, 60)));
                false
            }
        };
        if let Some(e) = &self.text_error {
            ui.label(RichText::new(e).color(Color32::from_rgb(230, 180, 60)));
        }
        // A warning only: aliasing may be wanted (e.g. to test with an alias).
        if let Some(w) = self.spec.alias_warning() {
            ui.label(RichText::new(format!("Warning: {w}")).color(Color32::from_rgb(230, 180, 60)));
        }
        let cli = self.spec.cli_line();
        ui.horizontal(|ui| {
            ui.label(RichText::new("CLI").weak());
            if ui
                .small_button("Copy")
                .on_hover_text("Copy the equivalent `sa gen` command")
                .clicked()
            {
                ui.ctx()
                    .copy_text(format!("{cli} -o {}.wav", self.spec.title()));
            }
        });
        ui.add(
            egui::Label::new(RichText::new(&cli).monospace().size(11.0))
                .wrap()
                .selectable(true),
        );
        ui.separator();
        ui.horizontal(|ui| {
            ui.label("Save as");
            egui::ComboBox::from_id_salt("gen_format")
                .selected_text(self.format.label())
                .show_ui(ui, |ui| {
                    for f in SaveFormat::ALL {
                        ui.selectable_value(&mut self.format, f, f.label());
                    }
                });
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let can = valid && !busy;
            let tip = if busy {
                "A signal is being generated"
            } else {
                "Generate and open in a new window (no file)"
            };
            if ui
                .add_enabled(can, egui::Button::new("Open"))
                .on_hover_text(tip)
                .on_disabled_hover_text(tip)
                .clicked()
            {
                action = Some(GenAction::Open(self.spec.clone()));
            }
            let tip = "Generate, save (WAV or I/Q RAW with the settings in the file) and open";
            if ui
                .add_enabled(can, egui::Button::new("Save As..."))
                .on_hover_text(tip)
                .on_disabled_hover_text(tip)
                .clicked()
            {
                action = Some(GenAction::SaveAs(self.spec.clone(), self.format));
            }
            if ui.button("Defaults").clicked() {
                self.spec = GenSpec::dialog_default();
                self.sync_texts();
                self.text_error = None;
            }
            if ui.button("Close").clicked() {
                self.open = false;
            }
        });
        action
    }

    fn common_rows(&mut self, ui: &mut egui::Ui) {
        let s = &mut self.spec;
        ui.label("Sample rate, Hz");
        let at_fd = s.kind == GenKind::Ofdm && s.ofdm.at_fd;
        ui.add_enabled_ui(!at_fd, |ui| {
            num_field_valid(ui, "gen_sr", &mut s.sr, fmt_num, 110.0, false, |v| v > 0.0);
        });
        ui.end_row();
        ui.label("Duration, s");
        num_field_valid(ui, "gen_dur", &mut s.dur, fmt_num, 110.0, false, |v| {
            v >= 0.0
        });
        ui.end_row();
        ui.label("Output");
        ui.horizontal(|ui| {
            ui.radio_value(&mut s.complex, false, "Real");
            ui.radio_value(&mut s.complex, true, "Complex (I/Q)");
        });
        ui.end_row();
        ui.label(if matches!(s.kind, GenKind::Noise | GenKind::Ofdm) {
            "Amplitude (RMS)"
        } else {
            "Amplitude"
        });
        num_field_valid(ui, "gen_amp", &mut s.amp, fmt_num, 110.0, false, |v| {
            v >= 0.0
        });
        ui.end_row();
    }

    fn kind_rows(&mut self, ui: &mut egui::Ui) {
        let s = &mut self.spec;
        let k = s.kind;
        if k.uses_freq() {
            ui.label(if matches!(k, GenKind::PseudoOfdm | GenKind::Multitone) {
                "Lowest tone, Hz"
            } else {
                "Carrier, Hz"
            });
            num_field(ui, "gen_freq", &mut s.freq, fmt_num, 110.0, false);
            ui.end_row();
        }
        if k.uses_baud() {
            ui.label("Baud rate (Br), Bd");
            num_field_valid(ui, "gen_baud", &mut s.baud, fmt_num, 110.0, false, |v| {
                v > 0.0
            });
            ui.end_row();
        }
        if k.has_order() {
            ui.label("n-Ary (N)");
            let list: &[u32] = if k == GenKind::Qam {
                &QAM_ORDERS
            } else {
                &PSK_ORDERS
            };
            let mut o = s.order();
            egui::ComboBox::from_id_salt("gen_order")
                .selected_text(o.to_string())
                .show_ui(ui, |ui| {
                    for &v in list {
                        ui.selectable_value(&mut o, v, v.to_string());
                    }
                });
            s.order = Some(o);
            ui.end_row();
        }
        if k.is_linear() {
            ui.label("Pulse");
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("gen_pulse")
                    .selected_text(s.pulse.label())
                    .show_ui(ui, |ui| {
                        for p in PulseKind::ALL {
                            ui.selectable_value(&mut s.pulse, p, p.label());
                        }
                    });
                match s.pulse {
                    PulseKind::Rect => {}
                    PulseKind::Rrc => {
                        ui.label("α");
                        num_field_valid(ui, "gen_alpha", &mut s.alpha, fmt_num, 50.0, false, |v| {
                            v > 0.0 && v <= 1.0
                        });
                    }
                    PulseKind::Gauss => {
                        ui.label("B·T");
                        num_field_valid(ui, "gen_bt", &mut s.bt, fmt_num, 50.0, false, |v| v > 0.0);
                    }
                }
            });
            ui.end_row();
            ui.label("Impairments");
            ui.horizontal(|ui| {
                ui.checkbox(&mut s.oqpsk, "OQPSK")
                    .on_hover_text("Q delayed by half a symbol");
                ui.checkbox(&mut s.multipath, "Multipath")
                    .on_hover_text("Test channel [1, 0.4·e^{j0.7}, −0.2], symbol-spaced");
            });
            ui.end_row();
            ui.label("Doppler, Hz/s");
            num_field(ui, "gen_doppler", &mut s.doppler, fmt_num, 110.0, false);
            ui.end_row();
        }
        match k {
            GenKind::Gmsk => {
                ui.label("B·T");
                num_field_valid(ui, "gen_bt", &mut s.bt, fmt_num, 110.0, false, |v| v > 0.0);
                ui.end_row();
            }
            GenKind::Gfsk => {
                ui.label("Index h");
                num_field(ui, "gen_h", &mut s.h, fmt_num, 110.0, false);
                ui.end_row();
                ui.label("B·T");
                num_field_valid(ui, "gen_bt", &mut s.bt, fmt_num, 110.0, false, |v| v > 0.0);
                ui.end_row();
            }
            GenKind::Fsk => {
                ui.label("Shift (tone spacing), Hz");
                num_field(ui, "gen_shift", &mut s.shift, fmt_num, 110.0, false);
                ui.end_row();
                ui.label("Tones (MFSK-N)");
                ui.add(crate::ui_kit::NumDrag::new(&mut s.levels).range(2..=1024));
                ui.end_row();
            }
            GenKind::PseudoOfdm => {
                ui.label("Tones");
                ui.add(crate::ui_kit::NumDrag::new(&mut s.ofdm.tones).range(1..=4096));
                ui.end_row();
                ui.label("Tone spacing, Hz");
                num_field(ui, "gen_shift", &mut s.shift, fmt_num, 110.0, false);
                ui.end_row();
            }
            GenKind::Multitone => {
                ui.label("Grid positions (N)");
                ui.add(crate::ui_kit::NumDrag::new(&mut s.ofdm.tones).range(1..=4096))
                    .on_hover_text("Tones on the grid, spaced by Br (orthogonal: spacing 1/T)");
                ui.end_row();
                ui.label("Tones on per symbol");
                ui.horizontal(|ui| {
                    let n = s.ofdm.tones.max(1);
                    let (a, b) = &mut s.ofdm.active;
                    ui.add(crate::ui_kit::NumDrag::new(a).range(0..=n));
                    ui.label("…");
                    ui.add(crate::ui_kit::NumDrag::new(b).range(0..=n))
                        .on_hover_text("K fixed (both equal) or random in A…B per symbol");
                    if *a > *b {
                        *b = *a;
                    }
                });
                ui.end_row();
                ui.label("Keying");
                egui::ComboBox::from_id_salt("gen_keying")
                    .selected_text(s.ofdm.keying.label())
                    .show_ui(ui, |ui| {
                        for kk in sa_gen::ToneKeying::ALL {
                            ui.selectable_value(&mut s.ofdm.keying, kk, kk.label());
                        }
                    });
                ui.end_row();
                ui.label("Frequency offset, Hz");
                num_field(ui, "gen_offset", &mut s.ofdm.offset, fmt_num, 110.0, false);
                ui.end_row();
            }
            GenKind::C4fm => {
                ui.label("");
                ui.label(RichText::new("4800 Bd, ±600 / ±1800 Hz, raised cosine α 0.2").weak());
                ui.end_row();
            }
            GenKind::Ofdm => self.ofdm_rows(ui),
            _ => {}
        }
    }

    fn ofdm_rows(&mut self, ui: &mut egui::Ui) {
        let s = &mut self.spec;
        ui.label("Preset");
        let mut preset = s.ofdm.preset;
        egui::ComboBox::from_id_salt("gen_preset")
            .selected_text(preset.label())
            .width(200.0)
            .show_ui(ui, |ui| {
                for p in OfdmPreset::ALL {
                    ui.selectable_value(&mut preset, p, p.label());
                }
            });
        if preset != s.ofdm.preset {
            s.ofdm.preset = preset;
            s.ofdm.fill_from_preset(s.sr);
            self.sync_texts();
        }
        let s = &mut self.spec;
        // All values explicit (the preset only fills them).
        let base = s.ofdm.preset.params(s.sr);
        let o = &mut s.ofdm;
        ui.end_row();
        ui.label("Channels");
        let mut ch = o.channels.unwrap_or(base.channels);
        ui.add(crate::ui_kit::NumDrag::new(&mut ch).range(1..=4096));
        o.channels = Some(ch);
        ui.end_row();
        ui.label("LU / LG (CP), samples at Fd");
        let mut lu = o.lu.unwrap_or(base.lu);
        let mut lg = o.lg.unwrap_or(base.lg);
        ui.horizontal(|ui| {
            ui.add(crate::ui_kit::NumDrag::new(&mut lu).range(2..=65536));
            ui.label("/");
            ui.add(crate::ui_kit::NumDrag::new(&mut lg).range(0..=65536));
        });
        o.lu = Some(lu);
        o.lg = Some(lg);
        ui.end_row();
        ui.label("Fd (formation rate), Hz");
        let mut fd = o.fd.unwrap_or(base.fd);
        num_field_valid(ui, "gen_fd", &mut fd, fmt_num, 110.0, false, |v| v > 0.0);
        ui.end_row();
        // Spacing and Br are Fd/LU and Fd/LS: editing them changes Fd (`--fd`).
        ui.label("Spacing (Fd/LU), Hz");
        let mut spacing = fd / lu.max(1) as f64;
        if num_field_valid(
            ui,
            "gen_spacing",
            &mut spacing,
            fmt_num,
            110.0,
            false,
            |v| v > 0.0,
        )
        .0
        {
            fd = spacing * lu.max(1) as f64;
        }
        ui.end_row();
        ui.label("Br (Fd/(LU+LG)), Bd");
        let mut br = fd / (lu + lg).max(1) as f64;
        if num_field_valid(ui, "gen_obr", &mut br, fmt_num, 110.0, false, |v| v > 0.0).0 {
            fd = br * (lu + lg).max(1) as f64;
        }
        ui.end_row();
        o.fd = Some(fd);
        ui.label("First bin");
        let mut fb = o.first_bin.unwrap_or(base.first_bin);
        ui.add(crate::ui_kit::NumDrag::new(&mut fb).range(-65536..=65536));
        o.first_bin = Some(fb);
        ui.end_row();
        ui.label("Offset, Hz");
        num_field(ui, "gen_offset", &mut o.offset, fmt_num, 110.0, false);
        ui.end_row();
        ui.label("Modulation");
        let mut m = o.modulation.unwrap_or(base.modulation);
        egui::ComboBox::from_id_salt("gen_omod")
            .selected_text(m.label())
            .show_ui(ui, |ui| {
                for v in OfdmModulation::ALL {
                    ui.selectable_value(&mut m, v, v.label());
                }
            });
        o.modulation = Some(m);
        ui.end_row();
        ui.label("Pilot channels");
        if o.pilots.is_none() {
            o.pilots = Some(base.pilots.clone());
            self.pilots_text = join_list(&base.pilots);
        }
        let r = ui.add(
            egui::TextEdit::singleline(&mut self.pilots_text)
                .desired_width(160.0)
                .hint_text("e.g. 8,25,42"),
        );
        let o = &mut self.spec.ofdm;
        if r.changed() {
            match sa_gen::spec::parse_list(&self.pilots_text) {
                Ok(v) => {
                    o.pilots = Some(v);
                    self.text_error = None;
                }
                Err(e) => self.text_error = Some(format!("Pilot channels: {e}")),
            }
        }
        ui.end_row();
        ui.label("Pilot boost");
        let mut pb = o.pilot_boost.unwrap_or(base.pilot_boost);
        num_field(ui, "gen_pboost", &mut pb, fmt_num, 110.0, false);
        o.pilot_boost = Some(pb);
        ui.end_row();
        ui.label("Service symbol every");
        let mut se = o.sync_every.unwrap_or(base.sync_every);
        ui.add(crate::ui_kit::NumDrag::new(&mut se).range(0..=100_000))
            .on_hover_text("A known symbol every N symbols (0 = none)");
        o.sync_every = Some(se);
        ui.end_row();
        ui.label("Output rate");
        ui.checkbox(&mut o.at_fd, "At Fd (instead of the sample rate)");
        ui.end_row();
        if let Ok(p) = self.spec.ofdm_params() {
            let (lo, hi) = (
                p.channel_freq(0) + p.offset_hz,
                p.channel_freq(p.channels.saturating_sub(1)) + p.offset_hz,
            );
            ui.label("");
            ui.label(
                RichText::new(format!(
                    "K = {:.4}, band {} … {} Hz, {} symbols",
                    p.k(),
                    crate::plot_util::fmt_freq(lo, crate::plot_util::HZ_DEC),
                    crate::plot_util::fmt_freq(hi, crate::plot_util::HZ_DEC),
                    p.symbols
                ))
                .weak(),
            );
            ui.end_row();
        }
    }

    fn noise_rows(&mut self, ui: &mut egui::Ui) {
        let s = &mut self.spec;
        if s.kind != GenKind::Noise {
            ui.label("Noise");
            ui.horizontal(|ui| {
                let mut on = s.snr.is_some();
                ui.checkbox(&mut on, "SNR, dB")
                    .on_hover_text("Full-band SNR: signal power / noise power over the whole band");
                let mut v = s.snr.unwrap_or(30.0);
                ui.add_enabled_ui(on, |ui| {
                    num_field(ui, "gen_snr", &mut v, fmt_num, 60.0, false);
                });
                s.snr = on.then_some(v);
            });
            ui.end_row();
        }
        ui.label("Added tones");
        let r = ui
            .add(
                egui::TextEdit::singleline(&mut self.tones_text)
                    .desired_width(200.0)
                    .hint_text("FREQ:AMP, e.g. 1000:0.1, 2500:0.05"),
            )
            .on_hover_text("Tones added on top of the signal (`--add-tone FREQ:AMP`)");
        if r.changed() {
            match parse_tones(&self.tones_text) {
                Ok(v) => {
                    self.spec.add_tone = v;
                    self.text_error = None;
                }
                Err(e) => self.text_error = Some(format!("Added tones: {e}")),
            }
        }
        ui.end_row();
        ui.label("Seed");
        ui.add(crate::ui_kit::NumDrag::new(&mut self.spec.seed).range(0..=u64::MAX));
        ui.end_row();
    }
}

/// `FREQ:AMP, FREQ:AMP …` (comma, semicolon or space separated).
pub fn parse_tones(s: &str) -> Result<Vec<(f64, f64)>, String> {
    s.split([',', ';', ' '])
        .filter(|t| !t.trim().is_empty())
        .map(|t| {
            let (f, a) = t
                .trim()
                .split_once(':')
                .ok_or_else(|| format!("expected FREQ:AMP, got '{}'", t.trim()))?;
            let f: f64 = f
                .trim()
                .parse()
                .map_err(|_| format!("bad frequency '{f}'"))?;
            let a: f64 = a
                .trim()
                .parse()
                .map_err(|_| format!("bad amplitude '{a}'"))?;
            if f.is_finite() && a.is_finite() {
                Ok((f, a))
            } else {
                Err(format!("bad tone '{}'", t.trim()))
            }
        })
        .collect()
}

fn join_list(v: &[usize]) -> String {
    v.iter().map(usize::to_string).collect::<Vec<_>>().join(",")
}

/// A number as typed: shortest exact representation.
fn fmt_num(v: f64) -> String {
    v.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui_kit::harness::Harness;

    #[test]
    fn tones_text() {
        assert_eq!(
            parse_tones("1000:0.1, 2500:0.05").unwrap(),
            vec![(1000.0, 0.1), (2500.0, 0.05)]
        );
        assert_eq!(parse_tones("  ").unwrap(), vec![]);
        assert!(parse_tones("1000").is_err());
        assert!(parse_tones("x:1").is_err());
    }

    /// Every kind's controls render, and what they show is a valid spec whose command line
    /// gives the same samples (the parity with `sa gen` itself is tested in sa-cli).
    #[test]
    fn every_kind_renders_and_is_valid() {
        for k in GenKind::DIALOG {
            let mut d = GenDialog::default();
            d.spec.set_kind(k);
            d.spec.dur = 0.2;
            let mut h = Harness::new();
            let mut action = None;
            h.frame(vec![], &mut |ui| action = d.body(ui, false));
            assert!(action.is_none());
            d.spec.validate().unwrap_or_else(|e| panic!("{k:?}: {e}"));
            let back = GenSpec::parse_args(&d.spec.to_cli_args()).unwrap();
            assert_eq!(
                sa_gen::generate(&back, &sa_gen::no_progress)
                    .unwrap()
                    .samples,
                sa_gen::generate(&d.spec, &sa_gen::no_progress)
                    .unwrap()
                    .samples,
                "{k:?}"
            );
        }
    }

    /// The dialog's Open / Save As job gives exactly `sa_gen::generate` of the dialog's spec
    /// (the samples `sa gen` writes, see sa-cli `m7_gen_cli`), records `op = generate` with the
    /// command line, and Save As round-trips through the file with its metadata.
    #[test]
    fn open_and_save_jobs_match_the_generator() {
        use crate::loader::{GenTarget, JobResult, run_generate};
        let mut spec = GenSpec::dialog_default();
        spec.dur = 0.5;
        spec.complex = true;
        spec.freq = -300.0;
        let want = sa_gen::generate(&spec, &sa_gen::no_progress).unwrap();
        let run = |t: GenTarget| {
            let s = spec.clone();
            match sa_jobs::spawn("gen", move |ctx| run_generate(s, t, ctx)).join() {
                Some(sa_jobs::JobOutcome::Done(Ok(JobResult::Loaded(l)))) => l,
                _ => panic!("generate job failed"),
            }
        };
        let l = run(GenTarget::Open);
        assert_eq!(l.signal.samples, want.samples);
        assert_eq!(l.title, "gen_PSK4_1200Bd");
        assert_eq!(l.op.name, "generate");
        assert_eq!(l.op.params["cli"], spec.cli_line());
        assert!(l.signal.info.source_path.is_none());
        let dir = std::env::temp_dir().join(format!("sa-gen-dialog-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for format in [SaveFormat::WavF32, SaveFormat::RawF32] {
            let path = dir.join(format!("g.{}", format.extension()));
            let l = run(GenTarget::Save {
                path: path.clone(),
                format,
            });
            assert_eq!(l.signal.samples, want.samples, "{format:?}");
            assert_eq!(l.signal.info.sample_rate, want.sample_rate);
            let meta = l.op.params["meta"].clone();
            assert_eq!(meta["op"]["name"], "generate", "{format:?}: {meta}");
            assert_eq!(meta["op"]["params"]["cli"], spec.cli_line());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Cancelling the job stops the generator.
    #[test]
    fn generate_job_cancels() {
        use crate::loader::{GenTarget, run_generate};
        let mut spec = GenSpec::dialog_default();
        spec.dur = 600.0;
        let h = sa_jobs::spawn("gen", move |ctx| run_generate(spec, GenTarget::Open, ctx));
        h.cancel();
        assert!(matches!(h.join(), Some(sa_jobs::JobOutcome::Cancelled)));
    }

    /// The OFDM rows make every preset value explicit (all of them become CLI flags).
    #[test]
    fn ofdm_rows_fill_every_flag() {
        let mut d = GenDialog::default();
        d.spec.set_kind(GenKind::Ofdm);
        d.spec.ofdm = sa_gen::OfdmSpec::default();
        let mut h = Harness::new();
        h.frame(vec![], &mut |ui| {
            d.body(ui, false);
        });
        let o = &d.spec.ofdm;
        assert!(
            o.channels.is_some()
                && o.lu.is_some()
                && o.lg.is_some()
                && o.fd.is_some()
                && o.first_bin.is_some()
                && o.modulation.is_some()
                && o.pilots.is_some()
                && o.pilot_boost.is_some()
                && o.sync_every.is_some(),
            "{o:?}"
        );
        // Pilots not given take the preset's (WinDRM: 8, 25, 42).
        d.spec.ofdm = sa_gen::OfdmSpec {
            preset: OfdmPreset::Windrm,
            ..Default::default()
        };
        h.frame(vec![], &mut |ui| {
            d.body(ui, false);
        });
        assert_eq!(d.spec.ofdm.pilots, Some(vec![8, 25, 42]));
        assert_eq!(d.pilots_text, "8,25,42");
        let args = d.spec.to_cli_args();
        for f in [
            "--channels",
            "--lu",
            "--lg",
            "--fd",
            "--first-bin",
            "--modulation",
        ] {
            assert!(args.iter().any(|a| a == f), "{f} missing: {args:?}");
        }
    }
}
