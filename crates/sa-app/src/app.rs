//! Main application state and UI.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use eframe::egui::{self, Color32, Id, RichText};
use sa_analysis::Operation;
use sa_analysis::ops::TITLE_SEP;
use sa_core::{DocGraph, DocId, Selection, SignalKind};
use sa_io::{ChannelSelection, Endianness, RawFormat, SampleType, WavFormat};
use sa_jobs::{JobHandle, JobOutcome};

use crate::audio::{self, Player};
use crate::loader::{self, JobResult, JobValue, LoadSource, Loaded, OpInput, SaveFormat};
use crate::overview::Overview;
use crate::screenshot::{Screenshot, ScreenshotOptions};
use crate::sonogram_view::{SonogramView, StartupView, ViewAction};

/// Command-line options of the app.
#[derive(Debug, Default)]
pub struct StartupOptions {
    /// Files to open.
    pub files: Vec<PathBuf>,
    /// Screenshot mode.
    pub screenshot: Option<ScreenshotOptions>,
    /// Initial sonogram settings for every opened document.
    pub view: StartupView,
    /// Load stereo files from the command line as I/Q without asking.
    pub iq: bool,
    /// Apply this operation to the first opened document (screenshot mode).
    pub op: Option<Operation>,
}

/// A running background job with a label for the status bar.
struct PendingJob {
    label: String,
    handle: JobHandle<JobValue>,
    /// Playback preparation (cancelled by any other action).
    audio: bool,
}

/// Per-document view state (not part of the document model).
struct DocView {
    overview: Overview,
    details: Vec<(String, String)>,
    sono: SonogramView,
    open: bool,
    /// Index used to cascade new windows.
    order: usize,
}

/// State of the stereo / multi-channel question (F-4).
struct ChannelPrompt {
    path: PathBuf,
    format: WavFormat,
    channel: u16,
}

/// State of the Save As dialog (E-1, C-1).
struct SaveDialog {
    doc: DocId,
    format: SaveFormat,
}

/// State of the "Open As Data" dialog (F-3).
struct RawDialog {
    path: PathBuf,
    format: RawFormat,
}

/// The Signals Analyzer application.
pub struct SaApp {
    graph: DocGraph,
    views: HashMap<DocId, DocView>,
    active: Option<DocId>,
    jobs: Vec<PendingJob>,
    channel_prompt: Option<ChannelPrompt>,
    raw_dialog: Option<RawDialog>,
    errors: Vec<String>,
    show_about: bool,
    ctx: egui::Context,
    render_state: Option<egui_wgpu::RenderState>,
    /// Area available for document windows (central panel), from the last frame.
    doc_area: egui::Rect,
    opened: usize,
    screenshot: Option<Screenshot>,
    startup_view: StartupView,
    /// Stereo files are loaded as I/Q without asking (`--iq`).
    auto_iq: bool,
    save_dialog: Option<SaveDialog>,
    show_history: bool,
    /// Window to bring to the front in the next frame.
    focus: Option<DocId>,
    /// Playing document and its stream (T-2).
    player: Option<(DocId, Player)>,
    /// Operation to apply to the first opened document (screenshot mode).
    startup_op: Option<Operation>,
    /// Last informational message for the status bar (e.g. "Saved …").
    status_msg: Option<String>,
    /// Playback request counter: results of older requests are dropped.
    audio_gen: u64,
    /// Document and selection being played (or prepared); a selection change stops it.
    play_req: Option<(DocId, Selection)>,
}

impl SaApp {
    pub fn new(cc: &eframe::CreationContext<'_>, opts: StartupOptions) -> Self {
        let render_state = cc.wgpu_render_state.clone();
        if let Some(rs) = &render_state {
            sa_render::gpu::SonogramRenderer::install(rs);
        }
        let mut app = SaApp {
            graph: DocGraph::new(),
            views: HashMap::new(),
            active: None,
            jobs: Vec::new(),
            channel_prompt: None,
            raw_dialog: None,
            errors: Vec::new(),
            show_about: false,
            ctx: cc.egui_ctx.clone(),
            render_state,
            doc_area: cc.egui_ctx.content_rect(),
            opened: 0,
            screenshot: opts
                .screenshot
                .map(|o| Screenshot::new(o, opts.files.len() + usize::from(opts.op.is_some()))),
            startup_view: opts.view,
            auto_iq: opts.iq,
            save_dialog: None,
            show_history: false,
            focus: None,
            player: None,
            startup_op: opts.op,
            status_msg: None,
            audio_gen: 0,
            play_req: None,
        };
        // Files given on the command line are opened like dropped files.
        for p in opts.files {
            app.open_wav(p);
        }
        app
    }

    fn file_name(path: &Path) -> String {
        path.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string())
    }

    /// Start opening a WAV file: parse the header in the background first.
    fn open_wav(&mut self, path: PathBuf) {
        let label = format!("Reading header of {}", Self::file_name(&path));
        let handle = sa_jobs::spawn(label.clone(), move |ctx| loader::probe(path, ctx));
        self.jobs.push(PendingJob {
            label,
            handle,
            audio: false,
        });
    }

    fn start_load(&mut self, path: PathBuf, source: LoadSource) {
        let label = format!("Loading {}", Self::file_name(&path));
        let handle = sa_jobs::spawn(label.clone(), move |ctx| loader::load(path, source, ctx));
        self.jobs.push(PendingJob {
            label,
            handle,
            audio: false,
        });
    }

    fn add_document(&mut self, l: Loaded) {
        let Loaded {
            signal,
            overview,
            op,
            title,
            details,
            parent,
            params,
        } = l;
        let samples = signal.samples.clone();
        let info = signal.info.clone();
        let id = self.graph.insert(parent, op, signal, params, title);
        let mut sono = SonogramView::new(id.0, samples, info.clone(), &self.ctx);
        sono.apply_startup(&self.startup_view);
        if parent.is_none()
            && let Some(shot) = &self.screenshot
            && let Some(node) = self.graph.get_mut(id)
        {
            node.selection = shot.initial_selection(info.sample_rate);
        }
        self.views.insert(
            id,
            DocView {
                overview,
                details,
                sono,
                open: true,
                order: self.opened,
            },
        );
        self.opened += 1;
        self.active = Some(id);
        self.focus = Some(id);
        if parent.is_none()
            && let Some(op) = self.startup_op.take()
        {
            self.start_op(id, op);
        }
    }

    /// Run `op` on document `id` as a background job; the result opens in a new window.
    fn start_op(&mut self, id: DocId, op: Operation) {
        let Some(node) = self.graph.get(id) else {
            return;
        };
        if let Err(m) = op.check(&node.signal, &node.selection) {
            self.errors.push(format!("{}: {m}", op.kind.label()));
            return;
        }
        let input = OpInput {
            parent: id,
            parent_title: node.title.clone(),
            signal: node.signal.clone(),
            selection: node.selection,
            params: node.params,
        };
        let label = format!("{} ({})", op.kind.label(), short_title(&node.title));
        let handle = sa_jobs::spawn(label.clone(), move |ctx| loader::run_op(op, input, ctx));
        self.jobs.push(PendingJob {
            label,
            handle,
            audio: false,
        });
    }

    /// Stop playback and cancel a playback preparation in progress (T-2).
    fn stop_playback(&mut self) {
        self.player = None;
        self.play_req = None;
        self.audio_gen += 1;
        for j in self.jobs.iter().filter(|j| j.audio) {
            j.handle.cancel();
        }
    }

    /// Carry out a window's action. Any action stops playback first (T-2).
    fn handle_action(&mut self, id: DocId, action: ViewAction) {
        self.stop_playback();
        match action {
            ViewAction::Op(op) => self.start_op(id, op),
            ViewAction::SaveAs => {
                self.save_dialog = Some(SaveDialog {
                    doc: id,
                    format: SaveFormat::default(),
                })
            }
            ViewAction::Play => self.start_play(id),
            ViewAction::StopPlay => {}
        }
    }

    fn start_play(&mut self, id: DocId) {
        let Some(node) = self.graph.get(id) else {
            return;
        };
        let range = node
            .selection
            .time_clamped(node.signal.info.len)
            .unwrap_or((0, node.signal.info.len));
        let samples = node.signal.samples.clone();
        let sr = node.signal.info.sample_rate;
        let generation = self.audio_gen;
        self.play_req = Some((id, node.selection));
        let label = format!("Preparing playback ({})", short_title(&node.title));
        let handle = sa_jobs::spawn(label.clone(), move |ctx| {
            loader::prepare_audio(id, generation, samples, range, sr, ctx)
        });
        self.jobs.push(PendingJob {
            label,
            handle,
            audio: true,
        });
    }

    fn start_save(&mut self, doc: DocId, format: SaveFormat) {
        let Some(node) = self.graph.get(doc) else {
            return;
        };
        let name = format!(
            "{}.{}",
            sanitize(short_title(&node.title)),
            format.extension()
        );
        let Some(path) = rfd::FileDialog::new()
            .set_title("Save As")
            .set_file_name(name)
            .save_file()
        else {
            return;
        };
        // G-2: never overwrite an original recording (of this or any open window).
        let sources: Vec<std::path::PathBuf> = self
            .graph
            .iter()
            .filter_map(|n| n.signal.info.source_path.clone())
            .collect();
        if let Some(src) = sources.iter().find(|s| sa_io::same_file(&path, s)) {
            self.errors.push(format!(
                "Refusing to overwrite the source file {} — source files are never modified. \
                 Choose another name.",
                src.display()
            ));
            return;
        }
        let Some(node) = self.graph.get(doc) else {
            return;
        };
        let samples = node.signal.samples.clone();
        let sr = node.signal.info.sample_rate;
        let label = format!("Saving {}", Self::file_name(&path));
        let handle = sa_jobs::spawn(label.clone(), move |ctx| {
            loader::save(path, samples, sr, format, ctx)
        });
        self.jobs.push(PendingJob {
            label,
            handle,
            audio: false,
        });
    }

    fn poll_jobs(&mut self) {
        let mut finished = Vec::new();
        self.jobs.retain_mut(|j| {
            // Keep the job until its result has actually been taken: `is_finished` may become
            // true between a `take_result` returning `None` and a second check.
            if let Some(outcome) = j.handle.take_result() {
                finished.push((j.label.clone(), outcome));
                false
            } else {
                true
            }
        });
        for (label, outcome) in finished {
            match outcome {
                JobOutcome::Done(Ok(JobResult::Probed { path, format })) => {
                    if format.channels >= 2 && self.auto_iq {
                        self.start_load(path, LoadSource::Wav(ChannelSelection::IQ));
                    } else if format.channels == 1 || self.screenshot.is_some() {
                        // Screenshot mode never asks: channel L.
                        self.start_load(path, LoadSource::Wav(ChannelSelection::LEFT));
                    } else {
                        self.channel_prompt = Some(ChannelPrompt {
                            path,
                            format,
                            channel: 0,
                        });
                    }
                }
                JobOutcome::Done(Ok(JobResult::Loaded(l))) => self.add_document(*l),
                JobOutcome::Done(Ok(JobResult::Saved(p))) => {
                    self.status_msg = Some(format!("Saved {}", p.display()));
                }
                JobOutcome::Done(Ok(JobResult::Audio {
                    doc,
                    generation,
                    buf,
                    truncated,
                    device,
                })) => {
                    let current = generation == self.audio_gen
                        && self.play_req.is_some_and(|(d, _)| d == doc)
                        && self.graph.get(doc).is_some();
                    if current {
                        match Player::start(buf, &device) {
                            Ok(p) => self.player = Some((doc, p)),
                            Err(audio::StartError::RateChanged) => {
                                // The output device changed while preparing: prepare again.
                                self.stop_playback();
                                self.start_play(doc);
                            }
                            Err(audio::StartError::Audio(e)) => {
                                self.play_req = None;
                                self.errors.push(format!("Play: {e}"));
                            }
                        }
                        if truncated {
                            self.status_msg = Some(format!(
                                "Playing the first {} minutes of the selection",
                                audio::MAX_PLAY_SECS / 60.0
                            ));
                        }
                    }
                }
                JobOutcome::Done(Err(msg)) => self.errors.push(msg),
                JobOutcome::Cancelled => {}
                JobOutcome::Panicked(msg) => {
                    self.errors.push(format!("{label}: internal error: {msg}"))
                }
            }
        }
    }

    fn close_all(&mut self) {
        self.stop_playback();
        for id in self.graph.ids() {
            self.forget_gpu(id);
        }
        self.graph.clear();
        self.views.clear();
        self.active = None;
    }

    /// Release the GPU tiles of a closed document.
    fn forget_gpu(&self, id: DocId) {
        if let Some(rs) = &self.render_state {
            sa_render::gpu::SonogramRenderer::remove_model(rs, id.0);
        }
    }

    fn menu_bar(&mut self, ui: &mut egui::Ui) {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                if ui.button("Open…").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .set_title("Open")
                        .add_filter("WAV files", &["wav", "WAV"])
                        .add_filter("All files", &["*"])
                        .pick_file()
                    {
                        self.open_wav(p);
                    }
                }
                if ui.button("Open As Data…").clicked() {
                    if let Some(p) = rfd::FileDialog::new().set_title("Open As Data").pick_file() {
                        // Prefill from a sidecar written by Save As, if any (E-1).
                        let format = sa_io::read_sidecar(&p).unwrap_or_default();
                        self.raw_dialog = Some(RawDialog { path: p, format });
                    }
                }
                ui.separator();
                if ui
                    .add_enabled(self.active.is_some(), egui::Button::new("Save As…"))
                    .clicked()
                    && let Some(id) = self.active
                {
                    self.handle_action(id, ViewAction::SaveAs);
                }
                ui.separator();
                if ui
                    .add_enabled(
                        !self.graph.is_empty(),
                        egui::Button::new("Close All Windows"),
                    )
                    .clicked()
                {
                    self.close_all();
                }
                ui.separator();
                if ui.button("Quit").clicked() {
                    ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                }
            });
            ui.menu_button("Window", |ui| {
                ui.checkbox(&mut self.show_history, "History");
            });
            ui.menu_button("Help", |ui| {
                if ui.button("About").clicked() {
                    self.show_about = true;
                }
            });
        });
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if let Some(node) = self.active.and_then(|id| self.graph.get(id)) {
                let info = &node.signal.info;
                let path = info
                    .source_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "(not from a file)".into());
                ui.label(path);
                ui.separator();
                ui.label(format!("SR: {} Hz", info.sample_rate));
                ui.separator();
                ui.label(info.source_format.as_deref().unwrap_or("-"));
                ui.separator();
                ui.label(match info.kind {
                    SignalKind::Real => "REAL",
                    SignalKind::Complex => "I/Q",
                });
            } else {
                ui.label("No signal window");
            }
            if let Some(m) = &self.status_msg {
                ui.separator();
                ui.label(RichText::new(m).weak());
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let mut stop = false;
                if let Some((_, p)) = &self.player {
                    stop = ui.small_button("Stop").clicked();
                    ui.add(
                        egui::ProgressBar::new(p.progress())
                            .desired_width(120.0)
                            .text("Playing"),
                    );
                }
                if stop {
                    self.stop_playback();
                }
                for j in &self.jobs {
                    if ui.small_button("Stop").clicked() {
                        j.handle.cancel();
                    }
                    ui.add(
                        egui::ProgressBar::new(j.handle.progress())
                            .desired_width(160.0)
                            .show_percentage(),
                    );
                    ui.label(&j.label);
                }
            });
        });
    }

    fn doc_windows(&mut self, ctx: &egui::Context) {
        if let Some(id) = self.focus.take() {
            ctx.move_to_top(egui::LayerId::new(egui::Order::Middle, doc_window_id(id)));
            self.active = Some(id);
        }
        let top = ctx.top_layer_id();
        let mut new_active = None;
        let mut actions = Vec::new();
        let area = self.doc_area;
        let render_ok = self.render_state.is_some();
        let playing = self.play_req.map(|(d, _)| d);
        for id in self.graph.ids() {
            let (Some(node), Some(view)) = (self.graph.get_mut(id), self.views.get_mut(&id)) else {
                continue;
            };
            let info = node.signal.info.clone();
            let is_active = self.active == Some(id);
            let title = RichText::new(format!("{}  {}", node.title, id));
            let title = if is_active { title.strong() } else { title };
            // Cascade new windows over the central area.
            let off = 24.0 * (view.order % 8) as f32;
            let rect = egui::Rect::from_min_max(
                area.min + egui::vec2(6.0 + off, 6.0 + off),
                area.max - egui::vec2(6.0, 6.0),
            );
            // TODO(G-3, G-8): native OS windows via egui multi-viewport instead of internal
            // egui::Window.
            view.sono.playing = playing == Some(id);
            let resp = egui::Window::new(title)
                .id(doc_window_id(id))
                .open(&mut view.open)
                .default_rect(rect)
                .min_size([480.0, 320.0])
                .resizable(true)
                .collapsible(true)
                .show(ctx, |ui| {
                    egui::CollapsingHeader::new("Info")
                        .id_salt(("info", id.0))
                        .default_open(false)
                        .show(ui, |ui| {
                            info_grid(ui, id, &info, &view.details);
                        });
                    let a = view.sono.ui(
                        ui,
                        &mut node.selection,
                        &node.signal,
                        &view.overview,
                        render_ok,
                    );
                    actions.extend(a.into_iter().map(|a| (id, a)));
                });
            if let Some(r) = resp
                && Some(r.response.layer_id) == top
            {
                new_active = Some(id);
            }
        }
        if new_active.is_some() {
            self.active = new_active;
        }
        for (id, a) in actions {
            self.handle_action(id, a);
        }
        // Remove windows closed via their close button.
        let closed: Vec<DocId> = self
            .views
            .iter()
            .filter(|(_, v)| !v.open)
            .map(|(&id, _)| id)
            .collect();
        for id in closed {
            if self.play_req.is_some_and(|(d, _)| d == id) {
                self.stop_playback();
            }
            self.views.remove(&id);
            self.graph.remove(id);
            self.forget_gpu(id);
            if self.active == Some(id) {
                self.active = self.graph.ids().last().copied();
            }
        }
    }

    /// History panel (X-3 groundwork): the document graph, parent → children.
    fn history_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("History");
        ui.separator();
        egui::ScrollArea::vertical().show(ui, |ui| {
            if self.graph.is_empty() {
                ui.label(RichText::new("No windows").weak());
            }
            let mut clicked = None;
            for root in self.graph.roots() {
                self.history_node(ui, root, 0, &mut clicked);
            }
            if let Some(id) = clicked {
                self.focus = Some(id);
            }
        });
    }

    fn history_node(
        &self,
        ui: &mut egui::Ui,
        id: DocId,
        depth: usize,
        clicked: &mut Option<DocId>,
    ) {
        let Some(node) = self.graph.get(id) else {
            return;
        };
        let text = if depth == 0 {
            node.title.clone()
        } else {
            short_title(&node.title).to_string()
        };
        ui.horizontal(|ui| {
            ui.add_space(14.0 * depth as f32);
            if depth > 0 {
                ui.label(RichText::new("└").weak());
            }
            let r = ui
                .selectable_label(self.active == Some(id), format!("{text}  {id}"))
                .on_hover_text(format!(
                    "{}\nop: {}\nparams: {}",
                    node.title, node.op.name, node.op.params
                ));
            if r.clicked() {
                *clicked = Some(id);
            }
        });
        for child in self.graph.children(id) {
            if self.graph.live_parent(child) == Some(id) {
                self.history_node(ui, child, depth + 1, clicked);
            }
        }
    }

    fn save_modal(&mut self, ctx: &egui::Context) {
        let Some(d) = &mut self.save_dialog else {
            return;
        };
        let Some(node) = self.graph.get(d.doc) else {
            self.save_dialog = None;
            return;
        };
        let mut done: Option<bool> = None;
        egui::Modal::new(Id::unique("save_dialog")).show(ctx, |ui| {
            ui.set_width(380.0);
            ui.heading("Save As");
            ui.label(&node.title);
            ui.add_space(6.0);
            for f in SaveFormat::ALL {
                ui.radio_value(&mut d.format, f, f.label());
            }
            let info = &node.signal.info;
            if info.kind == SignalKind::Complex {
                ui.label(
                    RichText::new("I/Q: stereo WAV (L = I, R = Q) or interleaved I/Q RAW").weak(),
                );
            }
            if info.sample_rate.fract() != 0.0
                && matches!(d.format, SaveFormat::WavF32 | SaveFormat::WavPcm16)
            {
                ui.label(
                    RichText::new(format!(
                        "The WAV header stores an integer rate: {} Hz (exact: {} Hz)",
                        info.sample_rate.round(),
                        info.sample_rate
                    ))
                    .color(Color32::from_rgb(230, 180, 60)),
                );
            }
            ui.separator();
            ui.horizontal(|ui| {
                if ui.button("Save…").clicked() {
                    done = Some(true);
                }
                if ui.button("Cancel").clicked() {
                    done = Some(false);
                }
            });
        });
        if let Some(ok) = done {
            let d = self.save_dialog.take().expect("dialog is open");
            if ok {
                self.start_save(d.doc, d.format);
            }
        }
    }

    fn channel_modal(&mut self, ctx: &egui::Context) {
        let Some(p) = &mut self.channel_prompt else {
            return;
        };
        let mut choice: Option<Option<ChannelSelection>> = None;
        egui::Modal::new(Id::unique("channel_prompt")).show(ctx, |ui| {
            ui.set_width(360.0);
            let name = Self::file_name(&p.path);
            if p.format.channels == 2 {
                ui.heading("This file is stereo");
                ui.label(&name);
                ui.add_space(8.0);
                if ui.button("Load channel L").clicked() {
                    choice = Some(Some(ChannelSelection::LEFT));
                }
                if ui.button("Load channel R").clicked() {
                    choice = Some(Some(ChannelSelection::RIGHT));
                }
                if ui.button("Load all samples as I/Q").clicked() {
                    choice = Some(Some(ChannelSelection::IQ));
                }
            } else {
                ui.heading(format!("This file has {} channels", p.format.channels));
                ui.label(&name);
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.label("Channel:");
                    egui::ComboBox::from_id_salt("channel_pick")
                        .selected_text((p.channel + 1).to_string())
                        .show_ui(ui, |ui| {
                            for c in 0..p.format.channels {
                                ui.selectable_value(&mut p.channel, c, (c + 1).to_string());
                            }
                        });
                    if ui.button("Load channel").clicked() {
                        choice = Some(Some(ChannelSelection::Single(p.channel)));
                    }
                });
                if ui.button("Load channels 1/2 as I/Q").clicked() {
                    choice = Some(Some(ChannelSelection::IQ));
                }
            }
            ui.separator();
            if ui.button("Cancel").clicked() {
                choice = Some(None);
            }
        });
        if let Some(c) = choice {
            let p = self.channel_prompt.take().expect("prompt is open");
            if let Some(sel) = c {
                self.start_load(p.path, LoadSource::Wav(sel));
            }
        }
    }

    fn raw_modal(&mut self, ctx: &egui::Context) {
        let Some(d) = &mut self.raw_dialog else {
            return;
        };
        let mut done: Option<bool> = None;
        egui::Modal::new(Id::unique("raw_dialog")).show(ctx, |ui| {
            ui.set_width(380.0);
            ui.heading("Open As Data");
            ui.label(Self::file_name(&d.path));
            ui.add_space(8.0);
            egui::Grid::new("raw_grid").num_columns(2).show(ui, |ui| {
                ui.label("Sample type");
                egui::ComboBox::from_id_salt("raw_type")
                    .selected_text(sample_type_label(d.format.sample_type))
                    .show_ui(ui, |ui| {
                        for t in SampleType::ALL {
                            ui.selectable_value(&mut d.format.sample_type, t, sample_type_label(t));
                        }
                    });
                ui.end_row();
                ui.label("Byte order");
                ui.horizontal(|ui| {
                    ui.radio_value(
                        &mut d.format.endianness,
                        Endianness::Little,
                        "Little-endian",
                    );
                    ui.radio_value(&mut d.format.endianness, Endianness::Big, "Big-endian");
                });
                ui.end_row();
                ui.label("Samples");
                ui.checkbox(&mut d.format.interleaved_iq, "Interleaved I/Q");
                ui.end_row();
                ui.label("Sample rate, Hz");
                ui.add(
                    egui::DragValue::new(&mut d.format.sample_rate)
                        .range(1.0..=1.0e10)
                        .speed(100.0),
                );
                ui.end_row();
            });
            ui.separator();
            ui.horizontal(|ui| {
                if ui.button("Open").clicked() {
                    done = Some(true);
                }
                if ui.button("Cancel").clicked() {
                    done = Some(false);
                }
            });
        });
        if let Some(ok) = done {
            let d = self.raw_dialog.take().expect("dialog is open");
            if ok {
                self.start_load(d.path, LoadSource::Raw(d.format));
            }
        }
    }

    fn message_modals(&mut self, ctx: &egui::Context) {
        if let Some(msg) = self.errors.first() {
            let mut ok = false;
            egui::Modal::new(Id::unique("error")).show(ctx, |ui| {
                ui.set_max_width(480.0);
                ui.heading("Error");
                ui.label(msg);
                ui.add_space(8.0);
                ok = ui.button("OK").clicked();
            });
            if ok {
                self.errors.remove(0);
            }
        } else if self.show_about {
            let r = egui::Modal::new(Id::unique("about")).show(ctx, |ui| {
                ui.heading("Signals Analyzer");
                ui.label(format!("Version {}", env!("CARGO_PKG_VERSION")));
                ui.label("Offline analysis of recorded radio signals.");
                ui.label("A cross-platform re-implementation inspired by SA 6.2.6.7.");
                ui.label(format!("License: {}", env!("CARGO_PKG_LICENSE")));
                ui.add_space(8.0);
                ui.button("OK").clicked()
            });
            if r.inner || r.backdrop_response.clicked() {
                self.show_about = false;
            }
        }
    }

    fn handle_drops(&mut self, ui: &egui::Ui) {
        let dropped: Vec<PathBuf> = ui.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        for p in dropped {
            self.open_wav(p);
        }
    }
}

fn sample_type_label(t: SampleType) -> &'static str {
    match t {
        SampleType::U8 => "8-bit unsigned",
        SampleType::I8 => "8-bit signed",
        SampleType::I16 => "16-bit signed",
        SampleType::I24 => "24-bit signed",
        SampleType::I32 => "32-bit signed",
        SampleType::F32 => "32-bit float",
        SampleType::F64 => "64-bit float",
    }
}

/// Egui id of a document window.
fn doc_window_id(id: DocId) -> Id {
    Id::unique(("doc", id.0))
}

/// Last part of a derived title (`"a.wav ▸ Filter … ▸ Shift +10 Hz"` → `"Shift +10 Hz"`).
fn short_title(title: &str) -> &str {
    title.rsplit(TITLE_SEP).next().unwrap_or(title)
}

/// File-name-safe version of a title.
fn sanitize(s: &str) -> String {
    let t: String = s
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '.' | '-' | '_' | '+') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let t = t
        .trim_end_matches(".wav")
        .trim_end_matches(".WAV")
        .to_string();
    if t.is_empty() { "signal".into() } else { t }
}

fn info_grid(
    ui: &mut egui::Ui,
    id: DocId,
    info: &sa_core::SignalInfo,
    details: &[(String, String)],
) {
    egui::Grid::new(("grid", id.0))
        .num_columns(2)
        .striped(true)
        .show(ui, |ui| {
            let mut row = |k: &str, v: String| {
                ui.label(k);
                ui.label(v);
                ui.end_row();
            };
            row("Source", info.source.clone());
            if let Some(p) = &info.source_path {
                row("Path", p.display().to_string());
            }
            row(
                "Format",
                info.source_format.clone().unwrap_or_else(|| "-".into()),
            );
            row("Sample rate", format!("{} Hz", info.sample_rate));
            row("Samples", info.len.to_string());
            row("Duration", format!("{:.6} s", info.duration_secs()));
            row(
                "Type",
                match info.kind {
                    SignalKind::Real => "REAL".into(),
                    SignalKind::Complex => "I/Q (complex)".into(),
                },
            );
            for (k, v) in details {
                row(k, v.clone());
            }
        });
}

impl eframe::App for SaApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_jobs();
        self.handle_drops(ui);
        let ctx = ui.ctx().clone();

        egui::Panel::top("menu_bar").show(ui, |ui| self.menu_bar(ui));
        egui::Panel::bottom("status_bar").show(ui, |ui| self.status_bar(ui));
        if self.show_history {
            egui::Panel::left("history")
                .resizable(true)
                .default_size(260.0)
                .show(ui, |ui| self.history_panel(ui));
        }
        if self.player.as_ref().is_some_and(|(_, p)| p.is_finished()) {
            self.player = None;
            self.play_req = None;
        }
        // Moving the markers of the playing window stops playback (T-2).
        if let Some((d, sel)) = self.play_req
            && self.graph.get(d).map(|n| n.selection) != Some(sel)
        {
            self.stop_playback();
        }
        egui::CentralPanel::default().show(ui, |ui| {
            self.doc_area = ui.max_rect();
            if self.graph.is_empty() {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        RichText::new("File → Open… or drop WAV files here")
                            .size(18.0)
                            .weak(),
                    );
                });
            }
            if ui.input(|i| !i.raw.hovered_files.is_empty()) {
                ui.painter()
                    .rect_filled(ui.max_rect(), 0.0, Color32::from_black_alpha(140));
                ui.painter().text(
                    ui.max_rect().center(),
                    egui::Align2::CENTER_CENTER,
                    "Drop to open",
                    egui::FontId::proportional(28.0),
                    Color32::WHITE,
                );
            }
        });
        self.doc_windows(&ctx);
        self.channel_modal(&ctx);
        self.raw_modal(&ctx);
        self.save_modal(&ctx);
        self.message_modals(&ctx);

        let computing = self.views.values().any(|v| v.sono.is_computing());
        if !self.jobs.is_empty() || computing || self.player.is_some() {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
        if let Some(shot) = &mut self.screenshot {
            let settled =
                !self.views.is_empty() && self.views.values().all(|v| v.sono.is_settled());
            let loading = !self.jobs.is_empty() || self.graph.len() < shot.expected_docs();
            shot.update(&ctx, loading, settled, !self.errors.is_empty());
        }
    }
}
