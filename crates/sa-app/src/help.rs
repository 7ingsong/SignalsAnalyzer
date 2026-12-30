//! Built-in help (X-1): **Help ▸ User Guide…** renders `docs/USER_GUIDE.md`, embedded with
//! `include_str!` so the help can never drift from the repository's guide.
//!
//! SA's help was a separate PDF; here it is a window with the table of contents on the left
//! (every `##` / `###` heading), the chapter of the chosen section on the right and a search
//! field that filters the sections (all words must occur, case-insensitive) and highlights the
//! hits. Links between sections (`[text](#slug)`, GitHub's heading slugs) navigate, with a
//! **Back** button.
//!
//! Context help: **F1** (or **?**) and the title-bar popup item **Help on this window** of every
//! module window open the help at the section of that window ([`Topic::slug`]).
//!
//! The renderer is a small Markdown subset made for the guide (no new dependency): ATX
//! headings, paragraphs, `*` / `-` / numbered lists (nested by indentation), GitHub tables
//! (with `\|` escapes), fenced code blocks, inline `**bold**`, `*italic*`, `` `code` ``, links
//! and backslash escapes. Everything else is shown as text.

use std::sync::OnceLock;

use eframe::egui::{self, Color32, RichText};

/// The user guide, as in the repository.
pub const GUIDE_MD: &str = include_str!("../../../docs/USER_GUIDE.md");

/// Window id of the help window.
pub fn window_id() -> egui::Id {
    egui::Id::unique("help_user_guide")
}

/// Id of the search field.
pub fn search_id() -> egui::Id {
    egui::Id::unique("help_search")
}

/// A run of text with one style.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Span {
    pub text: String,
    pub bold: bool,
    pub italic: bool,
    pub code: bool,
    /// Link target (`#slug`, a URL or a file name).
    pub link: Option<String>,
}

/// One list item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    /// Nesting depth (0 = top level).
    pub depth: usize,
    /// Number of an ordered item.
    pub number: Option<u32>,
    pub spans: Vec<Span>,
}

/// A block of a section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Block {
    Para(Vec<Span>),
    List(Vec<Item>),
    Table {
        head: Vec<Vec<Span>>,
        rows: Vec<Vec<Vec<Span>>>,
    },
    Code(String),
    Quote(Vec<Span>),
    Rule,
}

/// A heading with the blocks up to the next heading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    /// Heading level (1–6); the text before the first heading is level 1 too.
    pub level: u8,
    pub title: String,
    /// GitHub-style anchor of the heading.
    pub slug: String,
    pub blocks: Vec<Block>,
    /// Lower-case plain text of the title and the blocks (search).
    pub text: String,
    /// Index of the chapter (the last level ≤ 2 section) this section belongs to.
    pub chapter: usize,
}

/// A parsed Markdown document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Doc {
    pub sections: Vec<Section>,
}

impl Doc {
    /// Index of the section with anchor `slug` (a leading `#` is ignored).
    pub fn find(&self, slug: &str) -> Option<usize> {
        let s = slug.trim_start_matches('#');
        self.sections.iter().position(|x| x.slug == s)
    }

    /// Sections of chapter `c` (the chapter's own section first).
    pub fn chapter(&self, c: usize) -> impl Iterator<Item = (usize, &Section)> {
        self.sections
            .iter()
            .enumerate()
            .filter(move |(_, s)| s.chapter == c)
    }

    /// Sections whose title or text contain every word of `query` (case-insensitive).
    pub fn search(&self, query: &str) -> Vec<usize> {
        let words = query_words(query);
        self.sections
            .iter()
            .enumerate()
            .filter(|(_, s)| !words.is_empty() && words.iter().all(|w| s.text.contains(w)))
            .map(|(i, _)| i)
            .collect()
    }

    /// Every link target of the document.
    #[cfg(test)]
    pub fn links(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut spans = |v: &[Span]| {
            out.extend(v.iter().filter_map(|s| s.link.clone()));
        };
        for s in &self.sections {
            for b in &s.blocks {
                match b {
                    Block::Para(v) | Block::Quote(v) => spans(v),
                    Block::List(items) => items.iter().for_each(|i| spans(&i.spans)),
                    Block::Table { head, rows } => {
                        head.iter().for_each(|c| spans(c));
                        rows.iter().flatten().for_each(|c| spans(c));
                    }
                    Block::Code(_) | Block::Rule => {}
                }
            }
        }
        out
    }
}

/// The parsed user guide (parsed once).
pub fn guide() -> &'static Doc {
    static DOC: OnceLock<Doc> = OnceLock::new();
    DOC.get_or_init(|| parse(GUIDE_MD))
}

/// Lower-case words of a search query.
fn query_words(q: &str) -> Vec<String> {
    q.split_whitespace().map(|w| w.to_lowercase()).collect()
}

/// GitHub's anchor of a heading: lower case, only letters, digits, `-`, `_` and spaces kept,
/// spaces become `-`.
pub fn slug(title: &str) -> String {
    title
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | ' '))
        .map(|c| if c == ' ' { '-' } else { c })
        .collect()
}

/// Parse a Markdown document into sections.
pub fn parse(md: &str) -> Doc {
    let mut sections: Vec<Section> = vec![Section {
        level: 1,
        title: String::new(),
        slug: String::new(),
        blocks: Vec::new(),
        text: String::new(),
        chapter: 0,
    }];
    let mut used: Vec<String> = Vec::new();
    let mut para: Vec<String> = Vec::new();
    let mut list: Vec<(usize, Option<u32>, String)> = Vec::new();
    let mut lines = md.lines().peekable();

    fn flush(
        sections: &mut [Section],
        para: &mut Vec<String>,
        list: &mut Vec<(usize, Option<u32>, String)>,
    ) {
        let sec = sections.last_mut().expect("a section");
        if !para.is_empty() {
            let text = para.join(" ");
            para.clear();
            match text.strip_prefix('>') {
                Some(q) => sec.blocks.push(Block::Quote(inline(q.trim()))),
                None => sec.blocks.push(Block::Para(inline(&text))),
            }
        }
        if !list.is_empty() {
            let items = list
                .drain(..)
                .map(|(depth, number, text)| Item {
                    depth,
                    number,
                    spans: inline(&text),
                })
                .collect();
            sec.blocks.push(Block::List(items));
        }
    }

    while let Some(line) = lines.next() {
        let trimmed = line.trim_start();
        // Fenced code block.
        if trimmed.starts_with("```") {
            flush(&mut sections, &mut para, &mut list);
            let mut code = Vec::new();
            for l in lines.by_ref() {
                if l.trim_start().starts_with("```") {
                    break;
                }
                code.push(l);
            }
            sections
                .last_mut()
                .expect("a section")
                .blocks
                .push(Block::Code(code.join("\n")));
            continue;
        }
        // Heading.
        let hashes = trimmed.chars().take_while(|c| *c == '#').count();
        if (1..=6).contains(&hashes) && trimmed[hashes..].starts_with(' ') && line == trimmed {
            flush(&mut sections, &mut para, &mut list);
            let title = plain(&inline(trimmed[hashes..].trim()));
            let mut s = slug(&title);
            let base = s.clone();
            let mut k = 1;
            while used.contains(&s) {
                s = format!("{base}-{k}");
                k += 1;
            }
            used.push(s.clone());
            let level = hashes as u8;
            let chapter = if level <= 2 {
                sections.len()
            } else {
                sections.last().map_or(0, |p| p.chapter)
            };
            sections.push(Section {
                level,
                title,
                slug: s,
                blocks: Vec::new(),
                text: String::new(),
                chapter,
            });
            continue;
        }
        // Table.
        if trimmed.starts_with('|') {
            flush(&mut sections, &mut para, &mut list);
            let mut rows = vec![cells(trimmed)];
            while let Some(l) = lines.peek() {
                if !l.trim_start().starts_with('|') {
                    break;
                }
                rows.push(cells(l.trim_start()));
                lines.next();
            }
            let is_sep = |r: &Vec<String>| {
                !r.is_empty()
                    && r.iter().all(|c| {
                        let c = c.trim();
                        !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':' | ' '))
                    })
            };
            let (head, body): (Vec<String>, Vec<Vec<String>>) =
                if rows.len() >= 2 && is_sep(&rows[1]) {
                    let mut it = rows.into_iter();
                    let head = it.next().unwrap_or_default();
                    (head, it.skip(1).collect())
                } else {
                    (Vec::new(), rows)
                };
            sections
                .last_mut()
                .expect("a section")
                .blocks
                .push(Block::Table {
                    head: head.iter().map(|c| inline(c)).collect(),
                    rows: body
                        .iter()
                        .map(|r| r.iter().map(|c| inline(c)).collect())
                        .collect(),
                });
            continue;
        }
        if trimmed.is_empty() {
            flush(&mut sections, &mut para, &mut list);
            continue;
        }
        if trimmed == "---" || trimmed == "***" {
            flush(&mut sections, &mut para, &mut list);
            sections
                .last_mut()
                .expect("a section")
                .blocks
                .push(Block::Rule);
            continue;
        }
        // List item.
        let indent = line.len() - trimmed.len();
        if let Some((number, rest)) = list_marker(trimmed) {
            if !para.is_empty() {
                flush(&mut sections, &mut para, &mut list);
            }
            list.push((indent / 2, number, rest.to_string()));
            continue;
        }
        // Continuation of a list item, or paragraph text.
        if let Some(last) = list.last_mut()
            && indent > 0
        {
            last.2.push(' ');
            last.2.push_str(trimmed);
            continue;
        }
        if !list.is_empty() {
            flush(&mut sections, &mut para, &mut list);
        }
        para.push(trimmed.to_string());
    }
    flush(&mut sections, &mut para, &mut list);
    // The first heading (# Title) takes over the text before it.
    if sections.len() > 1 && sections[0].blocks.is_empty() {
        sections.remove(0);
        for s in &mut sections {
            s.chapter = s.chapter.saturating_sub(1);
        }
    }
    for s in &mut sections {
        let mut t = s.title.to_lowercase();
        for b in &s.blocks {
            t.push('\n');
            t.push_str(&block_text(b).to_lowercase());
        }
        s.text = t;
    }
    Doc { sections }
}

/// `* `, `- `, `+ ` or `12. ` at the start of a (trimmed) line: the number of an ordered item
/// and the rest of the line.
fn list_marker(s: &str) -> Option<(Option<u32>, &str)> {
    for m in ["* ", "- ", "+ "] {
        if let Some(rest) = s.strip_prefix(m) {
            return Some((None, rest));
        }
    }
    let digits = s.chars().take_while(|c| c.is_ascii_digit()).count();
    if digits > 0 && digits < 4 && s[digits..].starts_with(". ") {
        let n = s[..digits].parse().ok()?;
        return Some((Some(n), &s[digits + 2..]));
    }
    None
}

/// Cells of a table row `| a | b |`; `\|` is a literal `|`.
fn cells(row: &str) -> Vec<String> {
    let row = row.trim();
    let row = row.strip_prefix('|').unwrap_or(row);
    let row = row
        .strip_suffix('|')
        .filter(|r| !r.ends_with('\\'))
        .unwrap_or(row);
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = row.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&'|') => {
                cur.push('|');
                chars.next();
            }
            '|' => out.push(std::mem::take(&mut cur).trim().to_string()),
            _ => cur.push(c),
        }
    }
    out.push(cur.trim().to_string());
    out
}

/// Inline Markdown → spans.
pub fn inline(s: &str) -> Vec<Span> {
    let mut out: Vec<Span> = Vec::new();
    let (mut bold, mut italic) = (false, false);
    let mut cur = String::new();
    let chars: Vec<char> = s.chars().collect();
    let push = |out: &mut Vec<Span>,
                cur: &mut String,
                bold: bool,
                italic: bool,
                code: bool,
                link: Option<String>| {
        if cur.is_empty() {
            return;
        }
        let text = std::mem::take(cur);
        // Merge with the previous span of the same style.
        if let Some(l) = out.last_mut()
            && l.bold == bold
            && l.italic == italic
            && l.code == code
            && l.link == link
            && !code
            && link.is_none()
        {
            l.text.push_str(&text);
            return;
        }
        out.push(Span {
            text,
            bold,
            italic,
            code,
            link,
        });
    };
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '\\' if i + 1 < chars.len() && chars[i + 1].is_ascii_punctuation() => {
                cur.push(chars[i + 1]);
                i += 2;
            }
            '`' => {
                if let Some(end) = chars[i + 1..].iter().position(|&x| x == '`') {
                    push(&mut out, &mut cur, bold, italic, false, None);
                    let mut code: String = chars[i + 1..i + 1 + end].iter().collect();
                    push(&mut out, &mut code, false, false, true, None);
                    i += end + 2;
                } else {
                    cur.push(c);
                    i += 1;
                }
            }
            '*' if i + 1 < chars.len() && chars[i + 1] == '*' => {
                push(&mut out, &mut cur, bold, italic, false, None);
                bold = !bold;
                i += 2;
            }
            '*' if italic || chars.get(i + 1).is_some_and(|n| !n.is_whitespace()) => {
                push(&mut out, &mut cur, bold, italic, false, None);
                italic = !italic;
                i += 1;
            }
            '[' => {
                // [text](target)
                let close = chars[i + 1..].iter().position(|&x| x == ']');
                let link = close.and_then(|cl| {
                    let after = i + 1 + cl + 1;
                    (chars.get(after) == Some(&'(')).then(|| {
                        chars[after + 1..]
                            .iter()
                            .position(|&x| x == ')')
                            .map(|e| (cl, after + 1, after + 1 + e))
                    })?
                });
                match link {
                    Some((cl, t0, t1)) => {
                        push(&mut out, &mut cur, bold, italic, false, None);
                        let text: String = chars[i + 1..i + 1 + cl].iter().collect();
                        let target: String = chars[t0..t1].iter().collect();
                        let mut t = plain(&inline(&text));
                        push(&mut out, &mut t, bold, italic, false, Some(target));
                        i = t1 + 1;
                    }
                    None => {
                        cur.push(c);
                        i += 1;
                    }
                }
            }
            _ => {
                cur.push(c);
                i += 1;
            }
        }
    }
    push(&mut out, &mut cur, bold, italic, false, None);
    out
}

/// Plain text of spans.
pub fn plain(spans: &[Span]) -> String {
    spans.iter().map(|s| s.text.as_str()).collect()
}

fn block_text(b: &Block) -> String {
    match b {
        Block::Para(v) | Block::Quote(v) => plain(v),
        Block::List(items) => items
            .iter()
            .map(|i| plain(&i.spans))
            .collect::<Vec<_>>()
            .join("\n"),
        Block::Table { head, rows } => {
            let row =
                |r: &Vec<Vec<Span>>| r.iter().map(|c| plain(c)).collect::<Vec<_>>().join(" | ");
            std::iter::once(row(head))
                .chain(rows.iter().map(row))
                .collect::<Vec<_>>()
                .join("\n")
        }
        Block::Code(c) => c.clone(),
        Block::Rule => String::new(),
    }
}

/// The kind of window context help is asked for (F1, "Help on this window").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Topic {
    Contents,
    Sonogram,
    WaveForm,
    Spectrum,
    Measurement,
    PhasePlane,
    Harmonics,
    Fsk,
    Aof,
    Vmw,
    BitViewer,
    Ofdm,
    /// Multitone grid (T-25).
    Multitone,
    OpenFile,
    Generator,
    Shortcuts,
    /// Help ▸ Markers and mouse.
    Markers,
    /// Help ▸ About: the start of the guide.
    About,
}

impl Topic {
    /// Every topic.
    #[cfg(test)]
    pub const ALL: [Topic; 18] = [
        Topic::Contents,
        Topic::Sonogram,
        Topic::WaveForm,
        Topic::Spectrum,
        Topic::Measurement,
        Topic::PhasePlane,
        Topic::Harmonics,
        Topic::Fsk,
        Topic::Aof,
        Topic::Vmw,
        Topic::BitViewer,
        Topic::Ofdm,
        Topic::Multitone,
        Topic::OpenFile,
        Topic::Generator,
        Topic::Shortcuts,
        Topic::Markers,
        Topic::About,
    ];

    /// Anchor of the guide section about this window.
    pub fn slug(self) -> &'static str {
        match self {
            Topic::Contents => "basic-rules",
            Topic::Sonogram => "the-sonogram-window",
            Topic::WaveForm => "waveform-window",
            Topic::Spectrum | Topic::Measurement => "measuring-br-and-the-carrier",
            Topic::PhasePlane => "phaseplane",
            Topic::Harmonics => "harmonics-xn",
            Topic::Fsk => "fsk-2--mfsk-demodulator",
            Topic::Aof => "aof",
            Topic::Vmw => "vmw",
            Topic::BitViewer => "bit-viewer",
            Topic::Ofdm => "ofdm-analysis",
            Topic::Multitone => "multitone-grid",
            Topic::OpenFile => "the-open-file-explorer",
            Topic::Generator => "signal-generator",
            Topic::Shortcuts => "keyboard-shortcuts",
            Topic::Markers => "mouse-and-trackpad",
            Topic::About => "signals-analyzer-user-guide",
        }
    }
}

/// State of the help window.
#[derive(Debug, Default)]
pub struct HelpWindow {
    pub open: bool,
    /// Section shown.
    pub current: usize,
    /// Search text.
    pub search: String,
    /// Scroll the content to this section in the next frames (the layout settles over a
    /// few frames after a chapter change).
    scroll_to: Option<(usize, u8)>,
    /// Sections visited before (Back).
    back: Vec<usize>,
}

impl HelpWindow {
    /// Open at the section with anchor `slug` (the start when unknown).
    pub fn open_at(&mut self, slug: &str) {
        let doc = guide();
        let i = doc.find(slug).unwrap_or(0);
        if self.open && i != self.current {
            self.back.push(self.current);
        }
        self.open = true;
        self.current = i;
        self.scroll_to = Some((i, 3));
    }

    /// Open at a window's topic.
    pub fn open_topic(&mut self, t: Topic) {
        self.open_at(t.slug());
    }

    /// Slug of the section shown.
    pub fn current_slug(&self) -> &'static str {
        guide()
            .sections
            .get(self.current)
            .map_or("", |s| s.slug.as_str())
    }

    /// Go to section `i` (a TOC click or a link), remembering the current one for Back.
    fn go(&mut self, i: usize) {
        if i != self.current {
            self.back.push(self.current);
        }
        self.current = i;
        self.scroll_to = Some((i, 3));
    }

    /// Show the window; returns its content rectangle (window registry: ⌘W, Export image).
    pub fn ui(&mut self, ctx: &egui::Context) -> Option<egui::Rect> {
        if !self.open {
            return None;
        }
        let doc = guide();
        let mut open = true;
        let mut content = None;
        let screen = ctx.content_rect();
        let size = egui::vec2(
            (screen.width() - 80.0).clamp(560.0, 1040.0),
            (screen.height() - 100.0).clamp(380.0, 760.0),
        );
        egui::Window::new("User Guide")
            .id(window_id())
            .open(&mut open)
            .default_size(size)
            .default_pos(screen.center() - size / 2.0)
            .resizable(true)
            .collapsible(false)
            .show(ctx, |ui| {
                content = Some(ui.max_rect());
                self.body(ui, doc);
            });
        self.open = open;
        content
    }

    fn body(&mut self, ui: &mut egui::Ui, doc: &Doc) {
        let mut nav: Option<usize> = None;
        egui::Panel::left("help_toc")
            .resizable(true)
            .default_size(250.0)
            .size_range(150.0..=480.0)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.search)
                            .id(search_id())
                            .hint_text("Search")
                            .desired_width(170.0),
                    );
                    if ui
                        .add_enabled(!self.search.is_empty(), egui::Button::new("Clear").small())
                        .on_hover_text("Clear the search")
                        .clicked()
                    {
                        self.search.clear();
                    }
                });
                let hits = doc.search(&self.search);
                let searching = !self.search.trim().is_empty();
                if searching {
                    ui.label(
                        RichText::new(match hits.len() {
                            0 => "No section matches".to_string(),
                            1 => "1 section".to_string(),
                            n => format!("{n} sections"),
                        })
                        .weak(),
                    );
                }
                ui.separator();
                egui::ScrollArea::vertical()
                    .id_salt("help_toc_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for (i, s) in doc.sections.iter().enumerate() {
                            if searching && !hits.contains(&i) {
                                continue;
                            }
                            let title = if s.title.is_empty() {
                                "Introduction"
                            } else {
                                &s.title
                            };
                            let indent = f32::from(s.level.saturating_sub(2)) * 14.0;
                            ui.horizontal(|ui| {
                                ui.add_space(indent);
                                let text = if s.level <= 2 {
                                    RichText::new(title).strong()
                                } else {
                                    RichText::new(title)
                                };
                                if ui.selectable_label(self.current == i, text).clicked() {
                                    nav = Some(i);
                                }
                            });
                        }
                    });
            });
        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(!self.back.is_empty(), egui::Button::new("◀ Back"))
                    .on_hover_text("The section shown before")
                    .clicked()
                    && let Some(b) = self.back.pop()
                {
                    self.current = b;
                    self.scroll_to = Some((b, 3));
                }
                let chapter = doc.sections.get(self.current).map_or(0, |s| s.chapter);
                if let Some(c) = doc.sections.get(chapter) {
                    ui.label(RichText::new(&c.title).weak());
                }
            });
            ui.separator();
            let words = query_words(&self.search);
            let chapter = doc.sections.get(self.current).map_or(0, |s| s.chapter);
            let target = self.scroll_to.map(|(i, _)| i);
            self.scroll_to = match self.scroll_to {
                Some((i, n)) if n > 1 => Some((i, n - 1)),
                _ => None,
            };
            egui::ScrollArea::vertical()
                .id_salt(("help_content", chapter))
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_max_width(ui.available_width().min(900.0));
                    for (i, s) in doc.chapter(chapter) {
                        let r = heading(ui, s);
                        if target == Some(i) {
                            r.scroll_to_me(Some(egui::Align::TOP));
                        }
                        for (k, b) in s.blocks.iter().enumerate() {
                            if let Some(n) = render_block(ui, b, (i, k), &words) {
                                nav = Some(n);
                            }
                        }
                    }
                    ui.add_space(24.0);
                });
        });
        if let Some(i) = nav {
            self.go(i);
        }
    }
}

fn heading(ui: &mut egui::Ui, s: &Section) -> egui::Response {
    if s.title.is_empty() {
        return ui.allocate_response(egui::Vec2::ZERO, egui::Sense::hover());
    }
    let size = match s.level {
        1 => 24.0,
        2 => 20.0,
        3 => 16.5,
        _ => 15.0,
    };
    ui.add_space(if s.level <= 2 { 10.0 } else { 6.0 });
    let r = ui.label(RichText::new(&s.title).size(size).strong());
    ui.add_space(2.0);
    r
}

/// Draw a block; returns the section a clicked link points to.
fn render_block(
    ui: &mut egui::Ui,
    b: &Block,
    salt: (usize, usize),
    words: &[String],
) -> Option<usize> {
    let mut nav = None;
    match b {
        Block::Para(spans) => {
            nav = spans_ui(ui, spans, words);
            ui.add_space(4.0);
        }
        Block::Quote(spans) => {
            egui::Frame::new()
                .inner_margin(egui::Margin::symmetric(8, 4))
                .stroke(egui::Stroke::new(1.0, ui.visuals().weak_text_color()))
                .show(ui, |ui| nav = spans_ui(ui, spans, words));
            ui.add_space(4.0);
        }
        Block::List(items) => {
            for it in items {
                ui.horizontal_wrapped(|ui| {
                    ui.add_space(8.0 + it.depth as f32 * 18.0);
                    let marker = match it.number {
                        Some(n) => format!("{n}. "),
                        None => "• ".to_string(),
                    };
                    ui.label(marker);
                    if let Some(n) = spans_inline(ui, &it.spans, words) {
                        nav = Some(n);
                    }
                });
            }
            ui.add_space(4.0);
        }
        Block::Table { head, rows } => {
            let ncols = head
                .len()
                .max(rows.iter().map(|r| r.len()).max().unwrap_or(0))
                .max(1);
            let w = ui.available_width();
            egui::Grid::new(("help_table", salt))
                .striped(true)
                .num_columns(ncols)
                .spacing([14.0, 4.0])
                .max_col_width((w / ncols as f32 * 1.6).max(120.0))
                .show(ui, |ui| {
                    if !head.is_empty() {
                        for c in head {
                            ui.label(RichText::new(plain(c)).strong());
                        }
                        ui.end_row();
                    }
                    for r in rows {
                        for c in r {
                            ui.horizontal_wrapped(|ui| {
                                if let Some(n) = spans_inline(ui, c, words) {
                                    nav = Some(n);
                                }
                            });
                        }
                        ui.end_row();
                    }
                });
            ui.add_space(6.0);
        }
        Block::Code(code) => {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.add(egui::Label::new(RichText::new(code).monospace()).selectable(true));
            });
            ui.add_space(4.0);
        }
        Block::Rule => {
            ui.separator();
        }
    }
    nav
}

fn spans_ui(ui: &mut egui::Ui, spans: &[Span], words: &[String]) -> Option<usize> {
    ui.horizontal_wrapped(|ui| spans_inline(ui, spans, words))
        .inner
}

/// Spans in the current (wrapping) layout; returns the section of a clicked `#link`.
fn spans_inline(ui: &mut egui::Ui, spans: &[Span], words: &[String]) -> Option<usize> {
    ui.spacing_mut().item_spacing.x = 0.0;
    let mut nav = None;
    let hl = Color32::from_rgba_unmultiplied(255, 210, 60, 90);
    for s in spans {
        for (seg, hit) in split_hits(&s.text, words) {
            let mut t = RichText::new(seg);
            if s.bold {
                t = t.strong();
            }
            if s.italic {
                t = t.italics();
            }
            if s.code {
                t = t.code();
            }
            if hit {
                t = t.background_color(hl);
            }
            match &s.link {
                Some(target) if target.starts_with('#') => {
                    if ui.link(t).on_hover_text("Go to this section").clicked() {
                        nav = guide().find(target);
                    }
                }
                Some(target) if target.starts_with("http") => {
                    let r = ui.link(t).on_hover_text(target);
                    if r.clicked() {
                        ui.ctx().open_url(egui::OpenUrl::new_tab(target));
                    }
                }
                Some(target) => {
                    ui.label(t.underline())
                        .on_hover_text(format!("docs/{target} in the repository"));
                }
                None => {
                    ui.label(t);
                }
            }
        }
    }
    nav
}

/// `text` split into runs that match one of the (lower-case) search `words` and runs that do
/// not.
pub fn split_hits(text: &str, words: &[String]) -> Vec<(String, bool)> {
    if words.is_empty() {
        return vec![(text.to_string(), false)];
    }
    let lower: Vec<char> = text
        .chars()
        .flat_map(|c| c.to_lowercase().take(1))
        .collect();
    let orig: Vec<char> = text.chars().collect();
    if lower.len() != orig.len() {
        return vec![(text.to_string(), false)];
    }
    let mut hit = vec![false; orig.len()];
    for w in words {
        let w: Vec<char> = w.chars().collect();
        if w.is_empty() || w.len() > lower.len() {
            continue;
        }
        for i in 0..=lower.len() - w.len() {
            if lower[i..i + w.len()] == w[..] {
                hit[i..i + w.len()].iter_mut().for_each(|h| *h = true);
            }
        }
    }
    let mut out: Vec<(String, bool)> = Vec::new();
    for (c, h) in orig.into_iter().zip(hit) {
        match out.last_mut() {
            Some((s, lh)) if *lh == h => s.push(c),
            _ => out.push((c.to_string(), h)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slugs_follow_github() {
        assert_eq!(slug("PSK/QAM analysis"), "pskqam-analysis");
        assert_eq!(
            slug("Saving, sessions and undo"),
            "saving-sessions-and-undo"
        );
        assert_eq!(slug("Harmonics (X^N)"), "harmonics-xn");
        assert_eq!(slug("FSK-2 / MFSK demodulator"), "fsk-2--mfsk-demodulator");
        assert_eq!(slug("WaveForm window"), "waveform-window");
    }

    #[test]
    fn inline_styles_links_and_escapes() {
        let v = inline("a **b** *c* `d\\|e` [f](#g) \\* h ⌘\\`");
        let texts: Vec<_> = v.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(
            texts,
            ["a ", "b", " ", "c", " ", "d\\|e", " ", "f", " * h ⌘`"]
        );
        assert!(v[1].bold && v[3].italic && v[5].code);
        assert_eq!(v[7].link.as_deref(), Some("#g"));
        // A lone asterisk before a space is text (`2 * 3`).
        assert_eq!(plain(&inline("2 * 3")), "2 * 3");
    }

    #[test]
    fn blocks() {
        let d = parse(
            "# T\n\nintro\n\n## A b\n\npara one\nline two\n\n* x\n  more\n  * y\n1. z\n\n\
             | h1 | h2 |\n|---|---|\n| `a\\|b` | c |\n\n```sh\ncode\n```\n\n### Sub\n\ntext\n\n## A b\n",
        );
        let titles: Vec<_> = d.sections.iter().map(|s| s.slug.as_str()).collect();
        assert_eq!(titles, ["t", "a-b", "sub", "a-b-1"]);
        let a = &d.sections[1];
        assert_eq!(a.blocks[0], Block::Para(inline("para one line two")));
        match &a.blocks[1] {
            Block::List(items) => {
                assert_eq!(items.len(), 3);
                assert_eq!(plain(&items[0].spans), "x more");
                assert_eq!((items[1].depth, items[2].number), (1, Some(1)));
            }
            b => panic!("{b:?}"),
        }
        match &a.blocks[2] {
            Block::Table { head, rows } => {
                assert_eq!(head.len(), 2);
                assert_eq!(rows[0][0][0].text, "a|b");
                assert!(rows[0][0][0].code);
            }
            b => panic!("{b:?}"),
        }
        assert_eq!(a.blocks[3], Block::Code("code".into()));
        assert_eq!(d.sections[2].chapter, 1, "### belongs to its ##");
        assert_eq!(d.sections[3].chapter, 3);
        assert_eq!(d.search("LINE two"), vec![1]);
        assert!(d.search("").is_empty());
    }

    #[test]
    fn guide_parses_and_links_resolve() {
        let d = guide();
        assert!(d.sections.len() > 30, "{}", d.sections.len());
        assert_eq!(d.sections[0].title, "Signals Analyzer user guide");
        // Every internal link (the Contents list too) points at a heading.
        let links = d.links();
        assert!(links.iter().filter(|l| l.starts_with('#')).count() >= 14);
        for l in links.iter().filter(|l| l.starts_with('#')) {
            assert!(d.find(l).is_some(), "dangling link {l}");
        }
        // Every heading is in the TOC with a unique slug.
        let mut slugs: Vec<_> = d.sections.iter().map(|s| &s.slug).collect();
        slugs.sort();
        slugs.dedup();
        assert_eq!(slugs.len(), d.sections.len());
        // The tables of the guide keep their columns.
        let lower = d.find("lower-toolbar").unwrap();
        assert!(
            d.sections[lower]
                .blocks
                .iter()
                .any(|b| matches!(b, Block::Table { head, .. } if head.len() == 4))
        );
    }

    #[test]
    fn every_topic_has_a_section() {
        let d = guide();
        for t in Topic::ALL {
            assert!(d.find(t.slug()).is_some(), "{t:?}: no section {}", t.slug());
        }
    }

    #[test]
    fn search_hits_are_split() {
        let w = vec!["br".to_string()];
        assert_eq!(
            split_hits("Set Br: BR", &w),
            vec![
                ("Set ".to_string(), false),
                ("Br".to_string(), true),
                (": ".to_string(), false),
                ("BR".to_string(), true)
            ]
        );
        assert_eq!(split_hits("x", &[]), vec![("x".to_string(), false)]);
        assert!(!guide().search("phaseplane isd").is_empty());
    }

    /// Runs frames of the help window in a headless context.
    fn frames(h: &mut HelpWindow, n: usize, events: Vec<egui::Event>) -> egui::Context {
        let ctx = egui::Context::default();
        for k in 0..n {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280.0, 800.0),
                )),
                events: if k == n - 1 {
                    events.clone()
                } else {
                    Vec::new()
                },
                ..Default::default()
            };
            let out = ctx.run_ui(input, |ui| {
                h.ui(ui.ctx());
            });
            out.drop_without_applying_deltas();
        }
        ctx
    }

    /// Every section renders (each chapter shown, scrolled to the section), also with a search
    /// highlighting text; every TOC entry is reachable by its slug.
    #[test]
    fn every_section_renders_and_is_reachable() {
        let d = guide();
        let mut h = HelpWindow::default();
        for (i, s) in d.sections.iter().enumerate() {
            h.open_at(&s.slug);
            assert_eq!(h.current, i, "{}", s.slug);
            assert_eq!(h.current_slug(), s.slug);
            frames(&mut h, 2, Vec::new());
            assert!(h.open);
        }
        h.search = "marker".into();
        h.open_at("the-sonogram-window");
        frames(&mut h, 2, Vec::new());
        // Back returns to the previous section.
        let before = h.current;
        h.go(d.find("aof").unwrap());
        assert_eq!(h.back.last(), Some(&before));
    }
}
