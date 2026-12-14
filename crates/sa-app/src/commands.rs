//! Central command table (X-2): every menu command with its label, menu, keyboard shortcut and
//! enabling rule. The menus, the global shortcut dispatch, the tooltips that show a shortcut
//! and Help ▸ Keyboard Shortcuts are all built from [`COMMANDS`], so they cannot disagree.
//!
//! Shortcuts use egui's `COMMAND` modifier: ⌘ on macOS, Ctrl on Linux / Windows. They are
//! matched exactly (⌘W does not fire on ⌥⌘W) and never while a text field (a `TextEdit`, or a
//! number field being typed into) has the keyboard focus; keys without a modifier (Space)
//! also not while any widget has the keyboard focus (Space would press it).
//!
//! SA's own keys stay where SA has them (help 6.2.x, see [`SA_KEYS`]): Enter commits a typed
//! Br, Space stops the demonstration (PhasePlane playback), ← / → move the OFDM channel
//! marker. They are handled by the windows themselves.
//!
//! Avoided on purpose: ⌘C / ⌘X / ⌘V (egui turns them into clipboard events), ⌘H and ⌘M
//! (macOS: Hide, Minimize), ⌘Tab, ⌘Space and ⌘, (system / Preferences).

use std::collections::HashMap;

use eframe::egui::{self, Event, Key, KeyboardShortcut, Modifiers};

/// A menu command.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Command {
    OpenFile,
    GenerateSignal,
    OpenSession,
    SaveSession,
    SaveAs,
    ExportImage,
    Exit,
    ZoomToMarkers,
    ZoomBack,
    ZoomReset,
    PlayStop,
    ToggleInfo,
    ToggleAlc,
    Filter,
    Copy,
    ShiftDown,
    Resample,
    /// Shift & resample to H band: the H band fills the result's frequency axis.
    ShiftResampleBand,
    /// U-1 Remove DC offset: subtract the exact mean of the record (I and Q separately).
    RemoveDc,
    PhaseDetector,
    PhasePlane,
    Harmonics,
    Ofdm,
    /// Tools ▸ Multitone grid (T-25).
    MultitoneGrid,
    Acf,
    CloseWindow,
    CloseAllWindows,
    NextWindow,
    PrevWindow,
    Tile,
    Cascade,
    /// Wide windows one above the other (G-10).
    TileHorizontally,
    /// Tall windows side by side (G-10).
    TileVertically,
    /// Line the minimized windows up along the bottom (G-10).
    ArrangeIcons,
    MinimizeAll,
    RestoreAll,
    Maximize,
    /// Pop the topmost window out into its own OS window, or dock it (G-10).
    FloatWindow,
    /// Put every floating window back into the main window (G-10).
    DockAll,
    KeyboardShortcuts,
    MarkersHelp,
    About,
    Undo,
    Redo,
    /// Help ▸ User Guide… (X-1).
    UserGuide,
    /// F1 / ?: the User Guide at the section of the topmost window (X-1).
    ContextHelp,
    /// Help ▸ Tours ▸ … (X-1).
    TourFirstSteps,
    TourPsk,
    TourFsk,
    TourOfdm,
}

/// Menu (or Tools submenu) of a command. SA's menu bar is File / Windows / Options / Help;
/// the commands this program adds sit in Tools ▸ Sonogram and Tools ▸ Lower toolbar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Menu {
    File,
    Windows,
    /// Items directly in Tools (above its submenus): Undo / Redo (X-3).
    Tools,
    /// Tools ▸ Sonogram: zoom (SA functions 1–3), Play / Stop, Info, ALC.
    Sonogram,
    /// Tools ▸ Lower toolbar: the functions of the sonogram's lower toolbar, with SA's numbers.
    LowerToolbar,
    Help,
    /// Help ▸ Tours: the interactive tours (X-1).
    Tours,
}

impl Menu {
    /// All menus and Tools submenus.
    pub const ALL: [Menu; 7] = [
        Menu::File,
        Menu::Windows,
        Menu::Tools,
        Menu::Sonogram,
        Menu::LowerToolbar,
        Menu::Help,
        Menu::Tours,
    ];

    /// Menu (or submenu) title.
    pub fn title(self) -> &'static str {
        match self {
            Menu::File => "File",
            Menu::Windows => "Windows",
            Menu::Tools => "Tools",
            Menu::Sonogram => "Sonogram",
            Menu::LowerToolbar => "Lower toolbar",
            Menu::Help => "Help",
            Menu::Tours => "Tours",
        }
    }

    /// The menu-bar menu this is a submenu of (`None`: a menu-bar menu itself).
    pub fn parent(self) -> Option<&'static str> {
        match self {
            Menu::Sonogram | Menu::LowerToolbar => Some("Tools"),
            Menu::Tours => Some("Help"),
            _ => None,
        }
    }

    /// Title with its parent ("Tools ▸ Sonogram").
    pub fn path(self) -> String {
        match self.parent() {
            Some(p) => format!("{p} ▸ {}", self.title()),
            None => self.title().to_string(),
        }
    }
}

/// What a command needs to be enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Needs {
    /// Always enabled.
    Nothing,
    /// An active signal window.
    Document,
    /// The active signal window shows a sonogram.
    Sonogram,
    /// A lower-toolbar function of the active sonogram (its own check: markers, signal kind).
    Tool,
    /// Something playing, or a sonogram to play.
    Play,
    /// An inner window (the topmost one is the target).
    Window,
    /// Two or more inner windows.
    Windows,
    /// Something to undo / redo (X-3).
    Undo,
    Redo,
    /// Something to save in a session (E-5).
    Session,
    /// A floating window (G-10).
    Floating,
}

/// One row of the command table.
#[derive(Debug, Clone, Copy)]
pub struct CommandInfo {
    pub cmd: Command,
    /// Menu label (SA's term where SA has one).
    pub label: &'static str,
    pub menu: Menu,
    /// A separator above this item.
    pub sep: bool,
    /// Shortcuts; the first is shown in the menus.
    pub keys: &'static [KeyboardShortcut],
    pub needs: Needs,
    /// Tooltip.
    pub tip: &'static str,
}

const fn k(modifiers: Modifiers, key: Key) -> KeyboardShortcut {
    KeyboardShortcut::new(modifiers, key)
}

const CMD: Modifiers = Modifiers::COMMAND;
const SHIFT_CMD: Modifiers = Modifiers {
    shift: true,
    ..Modifiers::COMMAND
};
const ALT_CMD: Modifiers = Modifiers {
    alt: true,
    ..Modifiers::COMMAND
};
const NONE: Modifiers = Modifiers::NONE;
const SHIFT: Modifiers = Modifiers::SHIFT;

/// The command table, in menu order.
pub const COMMANDS: &[CommandInfo] = &[
    CommandInfo {
        cmd: Command::OpenFile,
        label: "Open file...",
        menu: Menu::File,
        sep: false,
        keys: &[k(CMD, Key::O)],
        needs: Needs::Nothing,
        tip: "SA's explorer: WAV files and any file as data (Use options), with a quick preview",
    },
    CommandInfo {
        cmd: Command::GenerateSignal,
        label: "Generate signal...",
        menu: Menu::File,
        sep: false,
        keys: &[k(SHIFT_CMD, Key::N)],
        needs: Needs::Nothing,
        tip: "Signal Generator (SA's OCG): PSK, QAM, FSK/MFSK, MSK/GMSK, OFDM, noise",
    },
    CommandInfo {
        cmd: Command::OpenSession,
        label: "Open Session...",
        menu: Menu::File,
        sep: true,
        keys: &[k(ALT_CMD, Key::O)],
        needs: Needs::Nothing,
        tip: "Restore a saved session: the windows are recomputed from their source files by replaying the operations",
    },
    CommandInfo {
        cmd: Command::SaveSession,
        label: "Save Session...",
        menu: Menu::File,
        sep: false,
        keys: &[k(ALT_CMD, Key::S)],
        needs: Needs::Session,
        tip: "Save the windows, markers, parameters and the operation history (no samples: source paths with fingerprints)",
    },
    CommandInfo {
        cmd: Command::SaveAs,
        label: "Save as WaveFile...",
        menu: Menu::File,
        sep: true,
        keys: &[k(SHIFT_CMD, Key::S)],
        needs: Needs::Document,
        tip: "Save the active signal window to a new WAV (or RAW) file (E-1); the source file is never overwritten",
    },
    CommandInfo {
        cmd: Command::ExportImage,
        label: "Export image...",
        menu: Menu::File,
        sep: false,
        keys: &[k(SHIFT_CMD, Key::E)],
        needs: Needs::Window,
        tip: "Save the content of the topmost window as PNG or PDF (E-4); also in the popup menu of every window's title bar",
    },
    CommandInfo {
        cmd: Command::Exit,
        label: "Exit",
        menu: Menu::File,
        sep: true,
        keys: &[k(CMD, Key::Q)],
        needs: Needs::Nothing,
        tip: "Quit Signals Analyzer",
    },
    CommandInfo {
        cmd: Command::CloseAllWindows,
        label: "CloseAllWindows",
        menu: Menu::Windows,
        sep: false,
        keys: &[k(ALT_CMD, Key::W)],
        needs: Needs::Nothing,
        tip: "Close every window and reset the session, including Br and Sc",
    },
    CommandInfo {
        cmd: Command::CloseWindow,
        label: "Close window",
        menu: Menu::Windows,
        sep: true,
        keys: &[k(CMD, Key::W)],
        needs: Needs::Window,
        tip: "Close the topmost window",
    },
    CommandInfo {
        cmd: Command::NextWindow,
        label: "Next window",
        menu: Menu::Windows,
        sep: false,
        keys: &[
            k(CMD, Key::Backtick),
            k(SHIFT_CMD, Key::CloseBracket),
            k(SHIFT_CMD, Key::CloseCurlyBracket),
        ],
        needs: Needs::Windows,
        tip: "Bring the next window to the front",
    },
    CommandInfo {
        cmd: Command::PrevWindow,
        label: "Previous window",
        menu: Menu::Windows,
        sep: false,
        keys: &[
            k(SHIFT_CMD, Key::Backtick),
            k(SHIFT_CMD, Key::OpenBracket),
            k(SHIFT_CMD, Key::OpenCurlyBracket),
        ],
        needs: Needs::Windows,
        tip: "Bring the previous window to the front",
    },
    CommandInfo {
        cmd: Command::Cascade,
        label: "Cascade",
        menu: Menu::Windows,
        sep: true,
        keys: &[],
        needs: Needs::Window,
        tip: "Arrange the windows of the main window in a cascade (overlapping, each title visible)",
    },
    CommandInfo {
        cmd: Command::Tile,
        label: "Tile",
        menu: Menu::Windows,
        sep: false,
        keys: &[],
        needs: Needs::Window,
        tip: "Arrange the windows of the main window in a grid",
    },
    CommandInfo {
        cmd: Command::TileHorizontally,
        label: "Tile horizontally",
        menu: Menu::Windows,
        sep: false,
        keys: &[],
        needs: Needs::Window,
        tip: "Arrange the windows of the main window one above the other (wide windows)",
    },
    CommandInfo {
        cmd: Command::TileVertically,
        label: "Tile vertically",
        menu: Menu::Windows,
        sep: false,
        keys: &[],
        needs: Needs::Window,
        tip: "Arrange the windows of the main window side by side (tall windows)",
    },
    CommandInfo {
        cmd: Command::ArrangeIcons,
        label: "Arrange icons",
        menu: Menu::Windows,
        sep: false,
        keys: &[],
        needs: Needs::Window,
        tip: "Line the minimized windows up along the bottom of the main window",
    },
    CommandInfo {
        cmd: Command::MinimizeAll,
        label: "Minimize all",
        menu: Menu::Windows,
        sep: true,
        keys: &[],
        needs: Needs::Window,
        tip: "Collapse every window of the main window to its title bar, lined up along the bottom",
    },
    CommandInfo {
        cmd: Command::RestoreAll,
        label: "Restore all",
        menu: Menu::Windows,
        sep: false,
        keys: &[],
        needs: Needs::Window,
        tip: "Every minimized or maximized window back to its normal size and place",
    },
    CommandInfo {
        cmd: Command::Maximize,
        label: "Maximize / Restore active window",
        menu: Menu::Windows,
        sep: false,
        keys: &[k(SHIFT_CMD, Key::M)],
        needs: Needs::Document,
        tip: "Also: the button in the window title, or double-click on it",
    },
    CommandInfo {
        cmd: Command::FloatWindow,
        label: "Pop out / Dock window",
        menu: Menu::Windows,
        sep: false,
        keys: &[],
        needs: Needs::Window,
        tip: "Put the floating window used last back into the main window, else move the topmost window into its own window (another monitor…); also the buttons in the window titles",
    },
    CommandInfo {
        cmd: Command::DockAll,
        label: "Dock all floating windows",
        menu: Menu::Windows,
        sep: false,
        keys: &[],
        needs: Needs::Floating,
        tip: "Put every floating window back into the main window",
    },
    CommandInfo {
        cmd: Command::Undo,
        label: "Undo",
        menu: Menu::Tools,
        sep: false,
        keys: &[k(CMD, Key::Z)],
        needs: Needs::Undo,
        tip: "Undo the last operation (closes its window), window close (reopens it) or marker / sonogram-setting edit",
    },
    CommandInfo {
        cmd: Command::Redo,
        label: "Redo",
        menu: Menu::Tools,
        sep: false,
        keys: &[k(SHIFT_CMD, Key::Z)],
        needs: Needs::Redo,
        tip: "Redo the step undone last",
    },
    CommandInfo {
        cmd: Command::MultitoneGrid,
        label: "Multitone grid",
        menu: Menu::Tools,
        sep: true,
        keys: &[],
        // Any signal window: sonogram, WaveForm or VMW (#31).
        needs: Needs::Document,
        tip: "Parallel on/off tones on an orthogonal grid: T, Br, the grid, the activation matrix and the tone histograms of the V × H selection (no H: the occupied band)",
    },
    CommandInfo {
        cmd: Command::ZoomToMarkers,
        label: "1. Zoom to markers",
        menu: Menu::Sonogram,
        sep: false,
        keys: &[
            k(CMD, Key::Equals),
            k(CMD, Key::Plus),
            k(SHIFT_CMD, Key::Plus),
            k(SHIFT_CMD, Key::Equals),
        ],
        needs: Needs::Tool,
        tip: "1. Zoom to the band of the H markers (and the V interval, if set)",
    },
    CommandInfo {
        cmd: Command::ZoomBack,
        label: "2. Zoom: step back",
        menu: Menu::Sonogram,
        sep: false,
        keys: &[k(CMD, Key::Minus)],
        needs: Needs::Tool,
        tip: "2. Previous view",
    },
    CommandInfo {
        cmd: Command::ZoomReset,
        label: "3. Zoom: full reset",
        menu: Menu::Sonogram,
        sep: false,
        keys: &[k(CMD, Key::Num0)],
        needs: Needs::Sonogram,
        tip: "3. Whole record, whole band",
    },
    CommandInfo {
        cmd: Command::PlayStop,
        label: "6 / 7. Play / Stop",
        menu: Menu::Sonogram,
        sep: true,
        keys: &[k(NONE, Key::Space)],
        needs: Needs::Play,
        tip: "Stops a PhasePlane demonstration (SA: Space stops the demo), else plays the V fragment of the active window or stops the playback (6, 7)",
    },
    CommandInfo {
        cmd: Command::ToggleInfo,
        label: "Info",
        menu: Menu::Sonogram,
        sep: true,
        keys: &[k(CMD, Key::I)],
        needs: Needs::Sonogram,
        tip: "The Info check box: the Info overlay (Br, Sc, markers) of the active window",
    },
    CommandInfo {
        cmd: Command::ToggleAlc,
        label: "ALC",
        menu: Menu::Sonogram,
        sep: false,
        keys: &[k(CMD, Key::L)],
        needs: Needs::Sonogram,
        tip: "The ALC check box: automatic level control of the active sonogram",
    },
    CommandInfo {
        cmd: Command::Filter,
        label: "8. Filter (keep H band)",
        menu: Menu::LowerToolbar,
        sep: false,
        keys: &[k(CMD, Key::F)],
        needs: Needs::Tool,
        tip: "8. Keep the band between the H markers (result in a new window)",
    },
    CommandInfo {
        cmd: Command::Harmonics,
        label: "13. St^n: Harmonics",
        menu: Menu::LowerToolbar,
        sep: false,
        keys: &[k(SHIFT_CMD, Key::X)],
        needs: Needs::Tool,
        tip: "13. Harmonics module (involution X^N) of the V × H selection",
    },
    CommandInfo {
        cmd: Command::PhasePlane,
        label: "14. Ph: PhasePlane",
        menu: Menu::LowerToolbar,
        sep: false,
        keys: &[k(CMD, Key::P)],
        needs: Needs::Tool,
        tip: "14. Ph: PhasePlane on the V × H selection",
    },
    CommandInfo {
        cmd: Command::Acf,
        label: "15. ACF",
        menu: Menu::LowerToolbar,
        sep: false,
        keys: &[k(SHIFT_CMD, Key::A)],
        needs: Needs::Tool,
        tip: "15. ACF of the V fragment",
    },
    CommandInfo {
        cmd: Command::Ofdm,
        label: "OFDM",
        menu: Menu::LowerToolbar,
        sep: false,
        keys: &[k(SHIFT_CMD, Key::O)],
        needs: Needs::Tool,
        tip: "OFDM module on the V × H selection",
    },
    CommandInfo {
        cmd: Command::PhaseDetector,
        label: "17. Phase detector",
        menu: Menu::LowerToolbar,
        sep: false,
        keys: &[k(SHIFT_CMD, Key::P)],
        needs: Needs::Tool,
        tip: "17. Phase (frequency) detector of the H band; the result opens as a sonogram, \
              its WaveForm (popup ▸ Wave Form module) on a Hz scale",
    },
    CommandInfo {
        cmd: Command::ShiftDown,
        label: "20. Shift band down",
        menu: Menu::LowerToolbar,
        sep: false,
        keys: &[k(CMD, Key::D)],
        needs: Needs::Tool,
        tip: "20. Shift the H band down to 0 Hz",
    },
    CommandInfo {
        cmd: Command::Copy,
        label: "22. Copy V fragment",
        menu: Menu::LowerToolbar,
        sep: false,
        keys: &[k(SHIFT_CMD, Key::C)],
        needs: Needs::Tool,
        tip: "22. Copy the fragment between the V markers to a new window",
    },
    CommandInfo {
        cmd: Command::Resample,
        label: "23. R: Resample",
        menu: Menu::LowerToolbar,
        sep: false,
        keys: &[k(CMD, Key::R)],
        needs: Needs::Tool,
        tip: "23. Resample to the frequency in field 24",
    },
    CommandInfo {
        cmd: Command::ShiftResampleBand,
        label: "Shift & resample to H band",
        menu: Menu::LowerToolbar,
        sep: false,
        keys: &[k(SHIFT_CMD, Key::R)],
        needs: Needs::Tool,
        tip: "Shift the H band down and resample it to its width: the band between the H \
              markers fills the whole frequency axis of the result, the lower marker at the \
              bottom edge",
    },
    CommandInfo {
        cmd: Command::RemoveDc,
        label: "Remove DC offset",
        menu: Menu::LowerToolbar,
        sep: false,
        keys: &[k(SHIFT_CMD, Key::D)],
        needs: Needs::Tool,
        tip: "Subtract the exact mean of the whole record (I and Q separately for I/Q): only \
              0 Hz changes, no filter, no transient. The result opens in a new window; Info \
              shows the removed offset",
    },
    CommandInfo {
        cmd: Command::UserGuide,
        label: "User Guide...",
        menu: Menu::Help,
        sep: false,
        keys: &[],
        needs: Needs::Nothing,
        tip: "The user guide in a window: contents, search, links between the sections",
    },
    CommandInfo {
        cmd: Command::ContextHelp,
        label: "Help on this window",
        menu: Menu::Help,
        sep: false,
        keys: &[
            k(NONE, Key::F1),
            k(SHIFT, Key::Questionmark),
            k(NONE, Key::Questionmark),
        ],
        needs: Needs::Nothing,
        tip: "The User Guide at the section about the topmost window (also in the popup menu of \
              every window's title bar)",
    },
    CommandInfo {
        cmd: Command::KeyboardShortcuts,
        label: "Keyboard Shortcuts",
        menu: Menu::Help,
        sep: true,
        keys: &[k(CMD, Key::Slash)],
        needs: Needs::Nothing,
        tip: "All keyboard shortcuts",
    },
    CommandInfo {
        cmd: Command::MarkersHelp,
        label: "Markers and mouse",
        menu: Menu::Help,
        sep: false,
        keys: &[],
        needs: Needs::Nothing,
        tip: "How to use the markers and the mouse",
    },
    CommandInfo {
        cmd: Command::About,
        label: "About",
        menu: Menu::Help,
        sep: true,
        keys: &[],
        needs: Needs::Nothing,
        tip: "Version and license",
    },
    CommandInfo {
        cmd: Command::TourFirstSteps,
        label: "First steps",
        menu: Menu::Tours,
        sep: false,
        keys: &[],
        needs: Needs::Nothing,
        tip: "Open a generated recording, read the sonogram, set V/H markers, the Info overlay, \
              zoom",
    },
    CommandInfo {
        cmd: Command::TourPsk,
        label: "PSK/QAM analysis",
        menu: Menu::Tours,
        sep: false,
        keys: &[],
        needs: Needs::Nothing,
        tip: "Br by the envelope and ADP, X^N for the carrier, PhasePlane, the ISD corrector on a \
              multipath QAM-16",
    },
    CommandInfo {
        cmd: Command::TourFsk,
        label: "FSK/MFSK analysis",
        menu: Menu::Tours,
        sep: false,
        keys: &[],
        needs: Needs::Nothing,
        tip: "Copy, shift down, resample, ADP, phase detector, WF, Count freqs, MFSK dem",
    },
    CommandInfo {
        cmd: Command::TourOfdm,
        label: "OFDM with a cyclic prefix",
        menu: Menu::Tours,
        sep: false,
        keys: &[],
        needs: Needs::Nothing,
        tip: "Find CT, the triangle with the largest Am, ADP, List of K, Channels",
    },
];

/// SA's own keys, handled by the windows (shown in Help ▸ Keyboard Shortcuts).
pub const SA_KEYS: &[(&str, &str)] = &[
    (
        "Enter",
        "Commit a typed value: Br in the FSK dem, Br / Sc in the Info overlay, number fields",
    ),
    (
        "Space",
        "Stop the demonstration (PhasePlane playback); otherwise Play / Stop",
    ),
    (
        "← / →",
        "OFDM: move the green channel marker (pointer over the triangle panel)",
    ),
    ("Esc", "Cancel typing in a field; close a popup menu"),
];

/// Table row of `cmd`.
pub fn info(cmd: Command) -> &'static CommandInfo {
    COMMANDS
        .iter()
        .find(|c| c.cmd == cmd)
        .expect("every command is in the table")
}

/// Commands of `menu`, in menu order.
pub fn in_menu(menu: Menu) -> impl Iterator<Item = &'static CommandInfo> {
    COMMANDS.iter().filter(move |c| c.menu == menu)
}

/// The shortcut of `cmd` as shown on this platform (⌘⇧S on macOS, Ctrl+Shift+S elsewhere),
/// empty if none.
pub fn shortcut_text(ctx: &egui::Context, cmd: Command) -> String {
    info(cmd)
        .keys
        .first()
        .map(|s| ctx.format_shortcut(s))
        .unwrap_or_default()
}

/// All shortcuts of `cmd` ("⌘` or ⇧⌘]"), without the variants that only exist because some
/// keyboard layouts need Shift for the key (⇧⌘+, ⇧⌘}).
pub fn all_shortcuts_text(ctx: &egui::Context, cmd: Command) -> String {
    let layout_variant = |s: &KeyboardShortcut| {
        (s.modifiers.shift && matches!(s.logical_key, Key::Plus | Key::Equals))
            || matches!(
                s.logical_key,
                Key::OpenCurlyBracket | Key::CloseCurlyBracket
            )
    };
    let v: Vec<String> = info(cmd)
        .keys
        .iter()
        .filter(|s| !layout_variant(s))
        .map(|s| ctx.format_shortcut(s))
        .collect();
    v.join(" or ")
}

/// `text` with the shortcuts of `cmd` appended (for tooltips).
pub fn with_shortcut(ctx: &egui::Context, text: &str, cmd: Command) -> String {
    match all_shortcuts_text(ctx, cmd) {
        s if s.is_empty() => text.to_string(),
        s => format!("{text}\nShortcut: {s}"),
    }
}

/// State the enabling rules look at, collected once per frame.
#[derive(Debug, Default, Clone)]
pub struct CmdEnv {
    /// An active signal window.
    pub document: bool,
    /// The active signal window shows a sonogram.
    pub sonogram: bool,
    /// Inner windows shown in the last frame.
    pub windows: usize,
    /// Playback or a PhasePlane demonstration is running.
    pub playing: bool,
    /// Checks of the lower-toolbar functions of the active sonogram (`Needs::Tool`).
    pub tools: HashMap<Command, Result<(), String>>,
    /// What Undo / Redo would undo / redo (`None`: nothing, or busy reopening windows).
    pub undo: Option<String>,
    pub redo: Option<String>,
    /// There are windows (or closed ones) to save in a session.
    pub session: bool,
    /// A window floats in its own OS window (G-10).
    pub floating: bool,
}

impl CmdEnv {
    /// Menu label of `cmd`: "Undo <what>" / "Redo <what>" when known.
    pub fn label(&self, cmd: Command) -> String {
        let l = info(cmd).label;
        match (cmd, &self.undo, &self.redo) {
            (Command::Undo, Some(w), _) | (Command::Redo, _, Some(w)) => {
                // Long window titles: keep the menu narrow (one line).
                const MAX: usize = 32;
                let w = if w.chars().count() > MAX {
                    format!("{}…", w.chars().take(MAX).collect::<String>())
                } else {
                    w.clone()
                };
                format!("{l} {w}")
            }
            _ => l.to_string(),
        }
    }

    /// `Ok` if `cmd` can run now, else why not.
    pub fn check(&self, cmd: Command) -> Result<(), String> {
        let fail = |m: &str| Err(m.to_string());
        match info(cmd).needs {
            Needs::Nothing => Ok(()),
            Needs::Document if self.document => Ok(()),
            Needs::Document => fail("no signal window"),
            Needs::Sonogram if self.sonogram => Ok(()),
            Needs::Sonogram => fail("the active window shows no sonogram"),
            Needs::Play if self.playing || self.sonogram => Ok(()),
            Needs::Play => fail("nothing to play"),
            Needs::Window if self.windows > 0 => Ok(()),
            Needs::Window => fail("no window"),
            Needs::Windows if self.windows > 1 => Ok(()),
            Needs::Windows => fail("only one window"),
            Needs::Undo if self.undo.is_some() => Ok(()),
            Needs::Undo => fail("nothing to undo"),
            Needs::Redo if self.redo.is_some() => Ok(()),
            Needs::Redo => fail("nothing to redo"),
            Needs::Session if self.session => Ok(()),
            Needs::Session => fail("no windows"),
            Needs::Floating if self.floating => Ok(()),
            Needs::Floating => fail("no floating window"),
            Needs::Tool => match self.tools.get(&cmd) {
                Some(r) => r.clone(),
                None if self.sonogram => fail("not available"),
                None => fail("the active window shows no sonogram"),
            },
        }
    }
}

/// A menu item for `cmd`: label, shortcut, tooltip, disabled with the reason. `true` when
/// clicked (the menu is closed).
pub fn menu_item(ui: &mut egui::Ui, cmd: Command, env: &CmdEnv) -> bool {
    let c = info(cmd);
    let check = env.check(cmd);
    let r = ui
        .add_enabled(
            check.is_ok(),
            egui::Button::new(env.label(cmd)).shortcut_text(shortcut_text(ui.ctx(), cmd)),
        )
        .on_hover_text(with_shortcut(ui.ctx(), c.tip, cmd));
    let r = match &check {
        Err(why) => r.on_disabled_hover_text(format!("{}\n\nNot now: {why}", c.tip)),
        Ok(()) => r,
    };
    if r.clicked() {
        ui.close();
        true
    } else {
        false
    }
}

/// The commands whose shortcut was pressed this frame (the key events are consumed). Nothing
/// fires while a text field has the keyboard focus or a modal dialog is open; keys without a
/// modifier (Space) not while a widget has the focus or a popup (menu, combo box) is open.
pub fn dispatch(ctx: &egui::Context) -> Vec<Command> {
    // A modal dialog (Save As, Correction of BR, an error…) has the keyboard to itself.
    if ctx.memory(|m| m.top_modal_layer()).is_some() {
        return Vec::new();
    }
    let typing = ctx.text_edit_focused();
    // An open popup (menu, combo box list) owns Space / arrow keys like a focused widget.
    let focused = ctx.egui_wants_keyboard_input() || egui::Popup::is_any_open(ctx);
    ctx.input_mut(|i| take_commands(&mut i.events, typing, focused))
}

/// [`dispatch`] in a floating window (G-10, [`crate::mdi::Mdi::float_input`]): the commands
/// are kept in the context for [`take_floating`] (the window's input is only readable while
/// it is drawn).
pub fn dispatch_floating(ctx: &egui::Context) {
    let cmds = dispatch(ctx);
    if !cmds.is_empty() {
        ctx.data_mut(|d| {
            d.get_temp_mut_or_default::<Vec<Command>>(floating_id())
                .extend(cmds)
        });
    }
}

/// The commands pressed in floating windows since the last call.
pub fn take_floating(ctx: &egui::Context) -> Vec<Command> {
    ctx.data_mut(|d| d.remove_temp::<Vec<Command>>(floating_id()))
        .unwrap_or_default()
}

fn floating_id() -> egui::Id {
    egui::Id::unique("sa_floating_commands")
}

/// [`dispatch`] on a list of events: `typing` — a text field has the focus (nothing fires);
/// `focused` — some widget has the focus (keys without a modifier do not fire).
pub fn take_commands(events: &mut Vec<Event>, typing: bool, focused: bool) -> Vec<Command> {
    let mut out = Vec::new();
    if typing {
        return out;
    }
    events.retain(|e| {
        let Event::Key {
            key,
            pressed: true,
            repeat,
            modifiers,
            ..
        } = e
        else {
            return true;
        };
        let Some(c) = find(*key, *modifiers) else {
            return true;
        };
        // F1 (context help) cannot press a focused widget: it works with a focus too.
        if focused && c.1.modifiers.is_none() && c.1.logical_key != Key::F1 {
            return true;
        }
        if !repeat || repeatable(c.0) {
            out.push(c.0);
        }
        false
    });
    out
}

/// Held-down keys repeat only the zoom steps.
fn repeatable(cmd: Command) -> bool {
    matches!(cmd, Command::ZoomBack | Command::ZoomToMarkers)
}

/// The command with exactly this shortcut.
fn find(key: Key, modifiers: Modifiers) -> Option<(Command, KeyboardShortcut)> {
    COMMANDS.iter().find_map(|c| {
        c.keys
            .iter()
            .find(|s| s.logical_key == key && modifiers.matches_exact(s.modifiers))
            .map(|s| (c.cmd, *s))
    })
}

/// Help ▸ Keyboard Shortcuts.
/// Returns its content rectangle (the window registry, X-2 / E-4).
pub fn shortcuts_window(ctx: &egui::Context, id: egui::Id, open: &mut bool) -> Option<egui::Rect> {
    let mut content = None;
    egui::Window::new("Keyboard Shortcuts")
        .id(id)
        .open(open)
        .resizable(false)
        .collapsible(false)
        .default_pos(ctx.content_rect().center() - egui::vec2(260.0, 300.0))
        .show(ctx, |ui| {
            ui.label(
                egui::RichText::new(if ctx.os().is_mac() {
                    "Not while typing into a field."
                } else {
                    "Not while typing into a field. (⌘ on macOS = Ctrl here.)"
                })
                .weak(),
            );
            ui.columns(2, |cols| {
                for menu in &Menu::ALL {
                    if in_menu(*menu).all(|c| c.keys.is_empty()) {
                        continue;
                    }
                    let right = matches!(menu, Menu::LowerToolbar | Menu::Help);
                    let ui = &mut cols[usize::from(right)];
                    ui.label(egui::RichText::new(menu.path()).strong());
                    egui::Grid::new(("shortcuts", menu.title()))
                        .num_columns(2)
                        .striped(true)
                        .show(ui, |ui| {
                            for c in in_menu(*menu).filter(|c| !c.keys.is_empty()) {
                                ui.label(c.label).on_hover_text(c.tip);
                                ui.label(
                                    egui::RichText::new(all_shortcuts_text(ui.ctx(), c.cmd))
                                        .monospace(),
                                );
                                ui.end_row();
                            }
                        });
                    ui.add_space(6.0);
                }
                let ui = &mut cols[1];
                ui.label(egui::RichText::new("SA keys (in the windows)").strong());
                egui::Grid::new("shortcuts_sa")
                    .num_columns(2)
                    .striped(true)
                    .show(ui, |ui| {
                        for (key, what) in SA_KEYS {
                            ui.label(egui::RichText::new(*key).monospace());
                            ui.add(egui::Label::new(*what).wrap());
                            ui.end_row();
                        }
                    });
            });
            content = Some(ui.min_rect());
        });
    content
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Command; 50] = [
        Command::OpenFile,
        Command::GenerateSignal,
        Command::OpenSession,
        Command::SaveSession,
        Command::SaveAs,
        Command::ExportImage,
        Command::Exit,
        Command::ZoomToMarkers,
        Command::ZoomBack,
        Command::ZoomReset,
        Command::PlayStop,
        Command::ToggleInfo,
        Command::ToggleAlc,
        Command::Filter,
        Command::Copy,
        Command::ShiftDown,
        Command::Resample,
        Command::ShiftResampleBand,
        Command::RemoveDc,
        Command::PhaseDetector,
        Command::PhasePlane,
        Command::Harmonics,
        Command::Ofdm,
        Command::MultitoneGrid,
        Command::Acf,
        Command::CloseWindow,
        Command::CloseAllWindows,
        Command::NextWindow,
        Command::PrevWindow,
        Command::Tile,
        Command::Cascade,
        Command::TileHorizontally,
        Command::TileVertically,
        Command::ArrangeIcons,
        Command::MinimizeAll,
        Command::RestoreAll,
        Command::Maximize,
        Command::FloatWindow,
        Command::DockAll,
        Command::KeyboardShortcuts,
        Command::MarkersHelp,
        Command::About,
        Command::Undo,
        Command::Redo,
        Command::UserGuide,
        Command::ContextHelp,
        Command::TourFirstSteps,
        Command::TourPsk,
        Command::TourFsk,
        Command::TourOfdm,
    ];

    /// Keys held: ⌘, Ctrl, Shift, Alt and the key.
    type Chord = (bool, bool, bool, bool, Key);

    /// The keys a shortcut is pressed with on macOS and on Linux / Windows.
    fn physical(s: &KeyboardShortcut) -> [Chord; 2] {
        let m = s.modifiers;
        [
            (
                m.command || m.mac_cmd,
                m.ctrl,
                m.shift,
                m.alt,
                s.logical_key,
            ),
            (false, m.command || m.ctrl, m.shift, m.alt, s.logical_key),
        ]
    }

    #[test]
    fn every_command_is_in_a_menu_once_with_a_label() {
        for c in ALL {
            let rows: Vec<_> = COMMANDS.iter().filter(|r| r.cmd == c).collect();
            assert_eq!(rows.len(), 1, "{c:?}");
            assert!(!rows[0].label.trim().is_empty(), "{c:?} has no label");
            assert!(!rows[0].tip.trim().is_empty(), "{c:?} has no tooltip");
            assert!(Menu::ALL.contains(&rows[0].menu));
        }
        assert_eq!(COMMANDS.len(), ALL.len());
        // Every menu has items; labels are unique within a menu.
        for m in Menu::ALL {
            let labels: Vec<_> = in_menu(m).map(|c| c.label).collect();
            assert!(!labels.is_empty(), "{m:?}");
            let mut u = labels.clone();
            u.sort();
            u.dedup();
            assert_eq!(u.len(), labels.len(), "{m:?}");
        }
    }

    #[test]
    fn no_duplicate_or_reserved_shortcuts() {
        let mut seen: HashMap<[Chord; 2], Command> = HashMap::new();
        for c in COMMANDS {
            for s in c.keys {
                if let Some(o) = seen.insert(physical(s), c.cmd) {
                    panic!("{:?} and {o:?} share {s:?}", c.cmd);
                }
                // Exact matching: the shortcut finds its own command.
                assert_eq!(find(s.logical_key, s.modifiers).map(|f| f.0), Some(c.cmd));
            }
        }
        // Clipboard keys (egui sends Copy / Cut / Paste events), macOS Hide / Minimize.
        for key in [Key::C, Key::X, Key::V, Key::H, Key::M, Key::Comma, Key::Tab] {
            assert!(find(key, Modifiers::COMMAND).is_none(), "{key:?}");
        }
        assert!(find(Key::Space, Modifiers::COMMAND).is_none());
        // Undo / Redo / sessions (m7b) on the usual macOS keys.
        assert_eq!(find(Key::Z, CMD).map(|f| f.0), Some(Command::Undo));
        assert_eq!(find(Key::Z, SHIFT_CMD).map(|f| f.0), Some(Command::Redo));
        assert_eq!(
            find(Key::O, ALT_CMD).map(|f| f.0),
            Some(Command::OpenSession)
        );
        assert_eq!(
            find(Key::S, ALT_CMD).map(|f| f.0),
            Some(Command::SaveSession)
        );
        // ⌘W and ⌥⌘W are different commands; ⌘⇧W is none.
        assert_eq!(find(Key::W, CMD).map(|f| f.0), Some(Command::CloseWindow));
        assert_eq!(
            find(Key::W, ALT_CMD).map(|f| f.0),
            Some(Command::CloseAllWindows)
        );
        assert!(find(Key::W, SHIFT_CMD).is_none());
        // Context help (X-1): F1 and ? (with or without Shift, by keyboard layout).
        assert_eq!(find(Key::F1, NONE).map(|f| f.0), Some(Command::ContextHelp));
        assert_eq!(
            find(Key::Questionmark, SHIFT).map(|f| f.0),
            Some(Command::ContextHelp)
        );
        // The SA functions 1–3 and the module windows have shortcuts.
        for c in [
            Command::ZoomToMarkers,
            Command::ZoomBack,
            Command::ZoomReset,
            Command::PlayStop,
            Command::Filter,
            Command::Copy,
            Command::ShiftDown,
            Command::Resample,
            Command::PhaseDetector,
            Command::PhasePlane,
            Command::Harmonics,
            Command::Ofdm,
            Command::Acf,
            Command::NextWindow,
            Command::PrevWindow,
            Command::CloseWindow,
            Command::CloseAllWindows,
            Command::SaveAs,
            Command::GenerateSignal,
            Command::OpenFile,
        ] {
            assert!(!info(c).keys.is_empty(), "{c:?}");
        }
    }

    fn key(key: Key, modifiers: Modifiers) -> Event {
        Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        }
    }

    #[test]
    fn dispatch_consumes_only_matching_keys() {
        let mut ev = vec![
            key(Key::W, CMD),
            key(Key::W, ALT_CMD),
            key(Key::K, CMD),
            Event::Text("a".into()),
            key(Key::Space, NONE),
        ];
        let got = take_commands(&mut ev, false, false);
        assert_eq!(
            got,
            [
                Command::CloseWindow,
                Command::CloseAllWindows,
                Command::PlayStop
            ]
        );
        assert_eq!(ev.len(), 2, "unmatched events stay: {ev:?}");
        // A focused button: Space belongs to it, ⌘ shortcuts still work.
        let mut ev = vec![key(Key::Space, NONE), key(Key::F, CMD)];
        assert_eq!(take_commands(&mut ev, false, true), [Command::Filter]);
        assert_eq!(ev.len(), 1);
        // Typing into a field: nothing fires, nothing is consumed.
        let mut ev = vec![key(Key::Space, NONE), key(Key::W, CMD)];
        assert!(take_commands(&mut ev, true, true).is_empty());
        assert_eq!(ev.len(), 2);
        // Key repeat: only the zoom steps repeat.
        let rep = |k: Key| Event::Key {
            key: k,
            physical_key: None,
            pressed: true,
            repeat: true,
            modifiers: CMD,
        };
        let mut ev = vec![rep(Key::Minus), rep(Key::W)];
        assert_eq!(take_commands(&mut ev, false, false), [Command::ZoomBack]);
        assert!(ev.is_empty());
    }

    /// Runs a frame of a headless egui context with a text field; `focus` gives it the focus.
    fn frame(
        ctx: &egui::Context,
        text: &mut String,
        focus: bool,
        events: Vec<Event>,
    ) -> Vec<Command> {
        let mut got = Vec::new();
        let input = egui::RawInput {
            events,
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            ..Default::default()
        };
        let out = ctx.run_ui(input, |ui| {
            got = dispatch(ui.ctx());
            let r = ui.add(egui::TextEdit::singleline(text).id(egui::Id::unique("field")));
            if focus {
                r.request_focus();
            }
        });
        out.drop_without_applying_deltas();
        got
    }

    #[test]
    fn shortcuts_are_ignored_while_a_text_edit_has_focus() {
        let ctx = egui::Context::default();
        let mut text = String::new();
        // No focus: ⌘W and Space fire.
        frame(&ctx, &mut text, false, Vec::new());
        let got = frame(
            &ctx,
            &mut text,
            false,
            vec![key(Key::W, CMD), key(Key::Space, NONE)],
        );
        assert_eq!(got, [Command::CloseWindow, Command::PlayStop]);
        // Focus the field; then the same keys do nothing and reach the field.
        frame(&ctx, &mut text, true, Vec::new());
        frame(&ctx, &mut text, true, Vec::new());
        assert!(ctx.text_edit_focused());
        let got = frame(
            &ctx,
            &mut text,
            true,
            vec![
                key(Key::W, CMD),
                key(Key::Space, NONE),
                Event::Text(" ".into()),
            ],
        );
        assert!(got.is_empty(), "{got:?}");
        assert_eq!(text, " ", "the field got the space");
    }

    /// One headless frame: optionally a modal dialog / an open popup, then [`dispatch`].
    fn frame_with(
        ctx: &egui::Context,
        modal: bool,
        popup: bool,
        events: Vec<Event>,
    ) -> Vec<Command> {
        let mut got = Vec::new();
        let input = egui::RawInput {
            events,
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            ..Default::default()
        };
        let out = ctx.run_ui(input, |ui| {
            got = dispatch(ui.ctx());
            if modal {
                egui::Modal::new(egui::Id::unique("test_modal")).show(ui.ctx(), |ui| {
                    ui.label("modal");
                });
            }
            let b = ui.button("combo");
            if popup {
                egui::Popup::open_id(ui.ctx(), egui::Popup::default_response_id(&b));
            }
            egui::Popup::menu(&b).show(|ui| {
                ui.label("item");
            });
        });
        out.drop_without_applying_deltas();
        got
    }

    #[test]
    fn modal_and_popups_block_shortcuts() {
        let ctx = egui::Context::default();
        frame_with(&ctx, true, false, Vec::new());
        frame_with(&ctx, true, false, Vec::new());
        let got = frame_with(
            &ctx,
            true,
            false,
            vec![key(Key::W, CMD), key(Key::Space, NONE)],
        );
        assert!(got.is_empty(), "modal open: {got:?}");
        // Modal gone: shortcuts work again (the keys released first, else egui reports a
        // key repeat).
        let up = |k: Key, m: Modifiers| Event::Key {
            key: k,
            physical_key: None,
            pressed: false,
            repeat: false,
            modifiers: m,
        };
        frame_with(
            &ctx,
            false,
            false,
            vec![up(Key::W, CMD), up(Key::Space, NONE)],
        );
        frame_with(&ctx, false, false, Vec::new());
        let got = frame_with(&ctx, false, false, vec![key(Key::W, CMD)]);
        assert_eq!(got, [Command::CloseWindow]);
        // An open popup (menu / combo list): Space is not Play / Stop; ⌘ shortcuts still work.
        frame_with(&ctx, false, true, Vec::new());
        frame_with(&ctx, false, true, Vec::new());
        let got = frame_with(
            &ctx,
            false,
            true,
            vec![key(Key::Space, NONE), key(Key::F, CMD)],
        );
        assert_eq!(got, [Command::Filter]);
    }

    #[test]
    fn enabling_rules() {
        let mut env = CmdEnv::default();
        assert!(env.check(Command::OpenFile).is_ok());
        assert!(env.check(Command::CloseAllWindows).is_ok());
        assert!(env.check(Command::SaveAs).is_err());
        assert!(env.check(Command::Filter).is_err());
        assert!(env.check(Command::PlayStop).is_err());
        assert!(env.check(Command::CloseWindow).is_err());
        env.document = true;
        env.sonogram = true;
        env.windows = 1;
        env.tools
            .insert(Command::Filter, Err("set the H markers".into()));
        env.tools.insert(Command::Copy, Ok(()));
        assert_eq!(
            env.check(Command::Filter),
            Err("set the H markers".to_string())
        );
        assert!(env.check(Command::Copy).is_ok());
        assert!(env.check(Command::PlayStop).is_ok());
        assert!(env.check(Command::CloseWindow).is_ok());
        assert!(env.check(Command::NextWindow).is_err());
        env.windows = 2;
        assert!(env.check(Command::NextWindow).is_ok());
        assert!(env.check(Command::Undo).is_err() && env.check(Command::SaveSession).is_err());
        env.undo = Some("open ".to_string() + &"x".repeat(60));
        env.session = true;
        assert!(env.check(Command::Undo).is_ok() && env.check(Command::Redo).is_err());
        assert!(env.check(Command::SaveSession).is_ok());
        let l = env.label(Command::Undo);
        assert!(l.starts_with("Undo open x") && l.ends_with('…') && l.chars().count() < 45);
        assert_eq!(env.label(Command::Redo), "Redo");
    }

    #[test]
    fn shortcut_texts() {
        let ctx = egui::Context::default();
        // Fonts exist after the first frame.
        ctx.run_ui(egui::RawInput::default(), |_| {})
            .drop_without_applying_deltas();
        assert!(shortcut_text(&ctx, Command::Tile).is_empty());
        let s = shortcut_text(&ctx, Command::SaveAs);
        assert!(s.contains('S'), "{s}");
        let t = with_shortcut(&ctx, "Filter", Command::Filter);
        assert!(t.starts_with("Filter\nShortcut: "), "{t}");
    }
}
