//! Interactive tours (X-1): SA's Help ▸ Demo replayed clips that drove the interface; here
//! **Help ▸ Tours** runs guided tours on a synthetic signal that `sa-gen` writes when the tour
//! starts (no files needed). The tours follow the analysis workflows of REQUIREMENTS §13.
//!
//! A tour is a data-driven list of [`Step`]s. A step shows a callout next to the control it is
//! about ([`Anchor`]), highlights that control, explains what to do and why, and has a
//! [`Task`]: the app checks the task on its own state every frame (so the user can do it by
//! hand), or performs it on **Do it for me** (markers, toolbar functions, module windows,
//! fields, Start). **Next** / **Back** / **Skip** / **Exit**; Esc exits. Every tour leaves the
//! windows it opened, so the user can continue from there.
//!
//! This module holds the engine (state, the callout, the anchor registry); the tasks are
//! interpreted by `app/tours.rs`, which owns the application state.
//!
//! Anchors: widgets register their rectangle under a stable name with [`anchor`] (the toolbar
//! buttons do it in one place: `icon:<Icon>` for every SA icon button, `tool:<label>` for the
//! text tool buttons). A window anchor uses the window registry of the MDI.

use std::path::{Path, PathBuf};

use eframe::egui::{self, Color32, Id, LayerId, Order, Rect, RichText, Stroke, Vec2, pos2, vec2};

use sa_analysis::OpKind;

use crate::commands::Command;

/// A tour document, by role (`src` is the generated file).
pub type D = &'static str;

/// A window a step points at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Win {
    /// The window of a tour document.
    Doc(D),
    PhasePlane(D),
    Harmonics(D),
    Fsk(D),
    Ofdm(D),
    /// The WaveForm window of a tour document opened from its sonogram (U-30).
    Wave(D),
}

/// What a step points at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    /// A menu of the menu bar.
    Menu(&'static str),
    /// A whole window.
    Win(Win),
    /// A control registered with [`anchor`] inside a window (the window when it is not shown).
    Control(Win, &'static str),
}

/// What the user is asked to do in a step; checked on the app state, performed by "Do it for
/// me".
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Task {
    /// Explanation only.
    Read,
    /// Open the tour's generated file (File ▸ Open file…): it becomes `src`.
    OpenFile,
    /// V markers on `doc` covering at least `min` s; "Do it": `t` (s).
    VMarkers { doc: D, t: (f64, f64), min: f64 },
    /// H markers on `doc` around the band `must` (Hz) and not wider than `max` Hz; "Do it":
    /// `f`.
    HMarkers {
        doc: D,
        f: (f64, f64),
        must: (f64, f64),
        max: f64,
    },
    /// V and H markers on `doc` ([`Task::VMarkers`] and [`Task::HMarkers`]).
    Select {
        doc: D,
        t: (f64, f64),
        min: f64,
        f: (f64, f64),
        must: (f64, f64),
        max: f64,
    },
    /// The Info overlay of `doc` is on.
    InfoOn { doc: D },
    /// The WaveForm window of `doc` is open (popup ▸ Wave Form module, U-30).
    OpenWave { doc: D },
    /// `doc` is zoomed in (function 1, Zoom to markers).
    ZoomIn { doc: D },
    /// A lower-toolbar function of `doc` whose result (a new window, operation `op`) becomes
    /// `out`.
    Tool { doc: D, op: OpKind, out: D },
    /// Resample `doc` to `sr` (field 24 + function 23); the result becomes `out`.
    Resample { doc: D, sr: f64, out: D },
    /// ADP on `doc`: the session's Br within `tol` (relative) of `br`; "Do it" sets the H
    /// markers `f` first when there are none.
    Adp {
        doc: D,
        br: f64,
        tol: f64,
        f: Option<(f64, f64)>,
    },
    /// The Harmonics (X^N) window of `doc` is open.
    Harmonics { doc: D },
    /// Its (q) signal is computed with N = `n`.
    HarmN { doc: D, n: u32 },
    /// Measurement of Freq of the carrier line in the (q) window: Sc within `tol` Hz of
    /// `carrier`.
    HarmMeasure { doc: D, carrier: f64, tol: f64 },
    /// A PhasePlane window on `doc`.
    PhasePlane { doc: D },
    /// PhasePlane with modulation `kind` (PhasePlane's names) has demodulated with the current
    /// settings (Start).
    PpStart { doc: D, kind: &'static str },
    /// The ISD corrector of the PhasePlane window has run (Auto, criterion X^N with this
    /// degree).
    Isd { doc: D, degree: u32 },
    /// Start after the corrector: the corrected signal is demodulated, carrier locked and MER
    /// at least `mer` dB.
    PpCorrected { doc: D, mer: f64 },
    /// The WaveForm window of `doc` shows the Sum histogram and Count freqs found `n` lines;
    /// n-Ary is set.
    CountFreqs { doc: D, n: usize },
    /// An FSK / MFSK demodulator with `levels` on `doc` has bits.
    FskDem { doc: D, levels: u32 },
    /// The OFDM window of `doc` is open.
    Ofdm { doc: D },
    /// Find CT has found the triangles (a candidate is selected).
    FindCt { doc: D },
    /// OFDM ADP has run on the candidate.
    OfdmAdp { doc: D },
    /// Calculator K: List of K.
    ListOfK { doc: D },
    /// Channels: the channel analysis of the candidate.
    Channels { doc: D },
}

/// One step of a tour.
#[derive(Debug, Clone, Copy)]
pub struct Step {
    pub title: &'static str,
    pub text: &'static str,
    pub anchor: Anchor,
    pub task: Task,
}

/// The tours of Help ▸ Tours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TourId {
    FirstSteps,
    Psk,
    Fsk,
    Ofdm,
}

impl TourId {
    pub const ALL: [TourId; 4] = [TourId::FirstSteps, TourId::Psk, TourId::Fsk, TourId::Ofdm];

    /// Name on the command line (`--tour NAME`).
    pub fn name(self) -> &'static str {
        match self {
            TourId::FirstSteps => "first-steps",
            TourId::Psk => "psk",
            TourId::Fsk => "fsk",
            TourId::Ofdm => "ofdm",
        }
    }

    /// Parse a [`TourId::name`] (`first`, `qam`, `mfsk` also).
    pub fn parse(s: &str) -> Option<TourId> {
        Some(
            match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
                "first-steps" | "first" | "basics" => TourId::FirstSteps,
                "psk" | "qam" | "psk-qam" => TourId::Psk,
                "fsk" | "mfsk" | "fsk-mfsk" => TourId::Fsk,
                "ofdm" => TourId::Ofdm,
                _ => return None,
            },
        )
    }

    /// Title (menu and callout).
    pub fn title(self) -> &'static str {
        match self {
            TourId::FirstSteps => "First steps",
            TourId::Psk => "PSK/QAM analysis",
            TourId::Fsk => "FSK/MFSK analysis",
            TourId::Ofdm => "OFDM with a cyclic prefix",
        }
    }

    /// `sa gen` arguments of the tour's signal.
    pub fn signal(self) -> &'static str {
        match self {
            TourId::FirstSteps => {
                "qpsk --freq 1800 --baud 1200 --pulse rrc --alpha 0.35 --amp 0.3 --dur 10 --snr 25 --seed 11"
            }
            TourId::Psk => {
                "qam --order 16 --freq 1800 --baud 1200 --pulse rrc --alpha 0.35 --multipath --amp 0.3 --dur 10 --snr 30 --seed 12"
            }
            TourId::Fsk => {
                "fsk --levels 4 --shift 200 --baud 100 --freq 1800 --amp 0.3 --dur 8 --snr 25 --seed 13"
            }
            TourId::Ofdm => "ofdm --preset test2 --sr 6400 --dur 6 --snr 30 --seed 14",
        }
    }

    /// File name of the generated signal.
    pub fn file_name(self) -> String {
        format!("tour_{}.wav", self.name().replace('-', "_"))
    }

    /// The tour opens its file itself (the First steps tour asks the user to).
    pub fn auto_open(self) -> bool {
        self != TourId::FirstSteps
    }

    /// Menu command of the tour.
    pub fn command(self) -> Command {
        match self {
            TourId::FirstSteps => Command::TourFirstSteps,
            TourId::Psk => Command::TourPsk,
            TourId::Fsk => Command::TourFsk,
            TourId::Ofdm => Command::TourOfdm,
        }
    }

    /// The steps.
    pub fn steps(self) -> &'static [Step] {
        match self {
            TourId::FirstSteps => FIRST_STEPS,
            TourId::Psk => PSK,
            TourId::Fsk => FSK,
            TourId::Ofdm => OFDM,
        }
    }
}

const fn step(title: &'static str, text: &'static str, anchor: Anchor, task: Task) -> Step {
    Step {
        title,
        text,
        anchor,
        task,
    }
}

const SRC: Win = Win::Doc("src");

/// (a) First steps: open, read the sonogram, markers, Info, zoom.
const FIRST_STEPS: &[Step] = &[
    step(
        "Open the recording",
        "The tour has written a test recording, tour_first_steps.wav (a QPSK signal at 1800 Hz, \
         1200 Bd, 10 s), to the temporary folder. File ▸ Open file... ({OpenFile}) opens SA's \
         explorer: select the file and press Open. The source file is never modified; every \
         operation works on a copy and opens a new window.",
        Anchor::Menu("File"),
        Task::OpenFile,
    ),
    step(
        "Read the sonogram",
        "Time runs left to right, frequency bottom to top, brightness is the level. The signal \
         is the bright band around 1800 Hz, about 1600 Hz wide (QPSK with RRC 0.35). The upper \
         toolbar sets SizeFFT (frequency resolution), Shear (time step), Image (dynamic range) \
         and WinF (window); the image keeps its old content while it is recomputed.",
        Anchor::Win(SRC),
        Task::Read,
    ),
    step(
        "Set the V markers (time)",
        "Left-drag horizontally in the sonogram from about 2 s to 6 s. The two vertical V \
         markers select a time fragment, the input of Copy, ACF, ADP and the modules. Drag a \
         line to move it; a diagonal drag sets V and H at once.",
        Anchor::Win(SRC),
        Task::VMarkers {
            doc: "src",
            t: (2.0, 6.0),
            min: 1.0,
        },
    ),
    step(
        "Set the H markers (frequency)",
        "Shift + left-drag (or right-drag) across the signal band, from about 1000 Hz to \
         2600 Hz. The horizontal H markers select the band for Filter, Shift band down, the \
         detectors and the modules. With both pairs you have the V × H rectangle most \
         functions work on.",
        Anchor::Win(SRC),
        Task::HMarkers {
            doc: "src",
            f: (1000.0, 2600.0),
            must: (1500.0, 2100.0),
            max: 2500.0,
        },
    ),
    step(
        "Read the Info overlay",
        "Tick the Info check box ({ToggleInfo}; off by default): the semi-transparent block \
         in the upper-right corner shows Fu, Fc, Fl and dF of the H markers, t1, t2, dT and S of \
         the V markers, Br (the last clock measurement, 33.33 until you measure one) and Sc. \
         Fc should read about 1800 Hz. Options ▸ Info by default turns it on in every sonogram and in new \
         windows.",
        Anchor::Control(SRC, "sono:info"),
        Task::InfoOn { doc: "src" },
    ),
    step(
        "Zoom to the markers",
        "Press 1 (Zoom to markers, {ZoomToMarkers}) in the lower toolbar: the view zooms to the V × H \
         rectangle. 2 ({ZoomBack}) steps back, 3 ({ZoomReset}) shows the whole record. Wheel or two-finger \
         scroll pans, {cmd} + wheel or pinch zooms the time axis, {alt} + wheel the frequency axis.",
        Anchor::Control(SRC, "icon:ZoomIn"),
        Task::ZoomIn { doc: "src" },
    ),
    step(
        "Done",
        "You have a sonogram window with markers to continue from. Right-click in the \
         sonogram for the popup menu (Wave Form module, Measurement of Freq, Auto define \
         params). The tours PSK/QAM, FSK/MFSK and OFDM in Help ▸ Tours continue with the \
         analysis methods; Help ▸ User Guide (F1) explains every window.",
        Anchor::Win(SRC),
        Task::Read,
    ),
];

/// (b) PSK/QAM (REQUIREMENTS §13.2): Br by the envelope and ADP, X^N for the carrier and
/// n-Ary, PhasePlane, then the ISD corrector on a multipath QAM-16.
const PSK: &[Step] = &[
    step(
        "A QAM-16 recording",
        "The tour opened tour_psk.wav: QAM-16 at 1800 Hz, 1200 Bd, sent through a multipath \
         channel (an echo of 0.4 after one symbol and −0.2 after two). We follow SA's method: \
         carrier from the spectrum, clock rate by two methods, the modulation class with X^N, \
         then PhasePlane and the ISD corrector.",
        Anchor::Win(SRC),
        Task::Read,
    ),
    step(
        "Select the signal",
        "Set the V markers over the whole burst (0.5 s to 9.5 s) and the H markers around the \
         band (1000 Hz to 2600 Hz). The centre of the band (Fc in the Info overlay; tick Info to \
         show it) is the first carrier estimate.",
        Anchor::Win(SRC),
        Task::Select {
            doc: "src",
            t: (0.5, 9.5),
            min: 4.0,
            f: (1000.0, 2600.0),
            must: (1300.0, 2300.0),
            max: 2600.0,
        },
    ),
    step(
        "Clock line: the envelope",
        "Press 11 (quadrature amplitude detector, AmpDet). The envelope of a PSK/QAM signal has \
         a spectral line at the clock rate Br: here a bright line at 1200 Hz in the new window. \
         Constant-envelope FSK would show none (12, the modified detector, finds the MFSK \
         clock).",
        Anchor::Control(SRC, "icon:AmDet"),
        Task::Tool {
            doc: "src",
            op: OpKind::Envelope,
            out: "env",
        },
    ),
    step(
        "Clock rate: ADP",
        "Back in the source window (click it), right-click ▸ Auto define params (ADP). ADP uses \
         both clock detectors and checks their harmonics; the result window shows Br with its \
         confidence, and Br becomes the session's Br (Info overlay; tick Info to see it). \
         Two methods agree on 1200 Bd: the clock rate is confirmed.",
        Anchor::Win(SRC),
        Task::Adp {
            doc: "src",
            br: 1200.0,
            tol: 0.003,
            f: None,
        },
    ),
    step(
        "X^N: the Harmonics window",
        "Press 13 (St^n, {Harmonics}) on the source window. The Harmonics window raises the V × H \
         selection to the power N relative to the carrier field; its frequencies are \
         \"complex\": N·(f − carrier).",
        Anchor::Control(SRC, "icon:Xn"),
        Task::Harmonics { doc: "src" },
    ),
    step(
        "X^4: n-Ary and carrier",
        "Set N to 4 (the > button or the N field) and press Stⁿ. PSK-4 and QAM give a line at \
         4·Fc, and the side lines at ±Br; a weak line at N = 4 may mean QAM (or QPSK through multipath). When several lines \
         stand out, the carrier is the one at the centre of the signal's band, not simply the \
         strongest (SA article on QAM-16, item101).",
        Anchor::Control(Win::Harmonics("src"), "icon:Stn"),
        Task::HarmN { doc: "src", n: 4 },
    ),
    step(
        "Measure the carrier line",
        "In the Harmonics window, put V markers over the record and H markers tightly around \
         the centre line (near 0 Hz), right-click ▸ Measurement of Freq. The floating label \
         shows the real carrier (already divided by N); it becomes Sc, PhasePlane's carrier.",
        Anchor::Win(Win::Harmonics("src")),
        Task::HarmMeasure {
            doc: "src",
            carrier: 1800.0,
            tol: 1.0,
        },
    ),
    step(
        "PhasePlane",
        "Click the source window and press 14 (Ph, {PhasePlane}). PhasePlane opens with Carrier = Sc and \
         BR = Br from the measurements.",
        Anchor::Control(SRC, "icon:Ph"),
        Task::PhasePlane { doc: "src" },
    ),
    step(
        "Modulation and Start",
        "Choose the modulation QAM-16 (PLL Medium) and press Start. After the PLL locks the \
         constellation stops rotating, but the multipath channel smears the 16 points into overlapping \
         clouds: the MER is low and the carrier lamp may stay red.",
        Anchor::Control(Win::PhasePlane("src"), "pp:start"),
        Task::PpStart {
            doc: "src",
            kind: "qam16",
        },
    ),
    step(
        "ISD corrector",
        "In the ISD corrector (the upper half of the window) choose Mode X^N, N = 4, and press \
         Auto a few times: each press is one correction step (More ▾ ▸ Run to convergence does \
         them all). The blind equalizer shows its MER and cost per step; it keeps the best \
         taps, so it is never worse than the uncorrected signal.",
        Anchor::Control(Win::PhasePlane("src"), "pp:isd"),
        Task::Isd {
            doc: "src",
            degree: 4,
        },
    ),
    step(
        "Start on the corrected signal",
        "Press Start again: with the corrector on (Corr-ON), PhasePlane demodulates the \
         corrected signal. The 16 points are separate now, both lamps are green and the MER is \
         well above 20 dB.",
        Anchor::Control(Win::PhasePlane("src"), "pp:start"),
        Task::PpCorrected {
            doc: "src",
            mer: 20.0,
        },
    ),
    step(
        "Next steps",
        "Transitions mode shows whether extra points belong to the main constellation (in SA's \
         article they were the equalizer's training symbols). A corrector pass with degree 12 \
         refines QAM further. Save as new document stores the corrected I/Q (8 samples per \
         symbol) to compare with the original; the bit stream is in the Bits panel.",
        Anchor::Win(Win::PhasePlane("src")),
        Task::Read,
    ),
];

/// (c) FSK/MFSK (REQUIREMENTS §13.4).
const FSK: &[Step] = &[
    step(
        "An MFSK-4 recording",
        "The tour opened tour_fsk.wav: MFSK-4 at 100 Bd, tones 1500, 1700, 1900 and 2100 Hz. \
         The method: copy a fragment, move the band down, lower the sample rate, measure Br, \
         then the phase detector, the WaveForm and Count freqs, and the MFSK demodulator.",
        Anchor::Win(SRC),
        Task::Read,
    ),
    step(
        "V fragment",
        "Set the V markers over the transmission, from about 1 s to 7 s.",
        Anchor::Win(SRC),
        Task::VMarkers {
            doc: "src",
            t: (1.0, 7.0),
            min: 2.0,
        },
    ),
    step(
        "Copy the fragment",
        "Press 22 (Copy V fragment, {Copy}): the fragment opens in a new window, sample-exact. \
         Work on the copy; the original stays untouched for comparison.",
        Anchor::Control(SRC, "icon:Copy"),
        Task::Tool {
            doc: "src",
            op: OpKind::Copy,
            out: "copy",
        },
    ),
    step(
        "Band of the signal",
        "In the copy, set the H markers around the four tones with some margin: about 1350 Hz \
         to 2250 Hz.",
        Anchor::Win(Win::Doc("copy")),
        Task::HMarkers {
            doc: "copy",
            f: (1350.0, 2250.0),
            must: (1450.0, 2150.0),
            max: 1400.0,
        },
    ),
    step(
        "Shift the band down",
        "Press 20 (Shift band down, {ShiftDown}): the H band moves to just above 0 Hz, so a much lower \
         sample rate can hold it.",
        Anchor::Control(Win::Doc("copy"), "icon:ShiftDown"),
        Task::Tool {
            doc: "copy",
            op: OpKind::ShiftDown,
            out: "shift",
        },
    ),
    step(
        "Lower the sample rate",
        "Type 3000 in the value field (24) and press 23 (R: Resample, {Resample}). A sample rate of \
         about 2.5–4 times the bandwidth is enough for the analysis and makes every following \
         step faster.",
        Anchor::Control(Win::Doc("shift"), "icon:Resample"),
        Task::Resample {
            doc: "shift",
            sr: 3000.0,
            out: "rs",
        },
    ),
    step(
        "Clock rate: ADP",
        "In the resampled window select the band (H markers 0–1000 Hz) and run right-click ▸ \
         Auto define params. For FSK the modified amplitude detector finds the MFSK clock: \
         Br = 100 Bd becomes the session's Br.",
        Anchor::Win(Win::Doc("rs")),
        Task::Adp {
            doc: "rs",
            br: 100.0,
            tol: 0.01,
            f: Some((0.0, 1000.0)),
        },
    ),
    step(
        "Phase detector",
        "Press 17 (Phase detector, {PhaseDetector}) on the H band. The result is the instantaneous \
         frequency in Hz and opens as a sonogram, as every function; the measured Br switches on \
         its Gaussian low-pass, so the four levels are flat.",
        Anchor::Control(Win::Doc("rs"), "icon:PhaseDet"),
        Task::Tool {
            doc: "rs",
            op: OpKind::PhaseDetector,
            out: "pd",
        },
    ),
    step(
        "Its WaveForm",
        "Right-click the sonogram of the phase-detector output ▸ Wave Form module: the WaveForm \
         (WF) window shows the frequency in Hz (green trace, Hz scale).",
        Anchor::Win(Win::Doc("pd")),
        Task::OpenWave { doc: "pd" },
    ),
    step(
        "WF: Sum and Count freqs",
        "In the WF window press Sum: the histogram of the levels. Drag its two H markers onto \
         the lowest and the highest level, then right-click ▸ Count freqs. It finds the grid of \
         4 levels (Δf = 200 Hz); Set n-Ary stores it in the document.",
        Anchor::Control(Win::Wave("pd"), "tool:Sum"),
        Task::CountFreqs { doc: "pd", n: 4 },
    ),
    step(
        "MFSK demodulator",
        "Press FSK dem in the WF window: the MFSK-4 demodulator opens with the levels from Count \
         freqs and the histogram markers on the extreme levels; Auto phase sync finds the best \
         sampling instant at the Br (Track also tracks the Br). \
         The level display shows four clean levels and the bits are ready to copy or save.",
        Anchor::Control(Win::Wave("pd"), "tool:FSK dem"),
        Task::FskDem {
            doc: "pd",
            levels: 4,
        },
    ),
    step(
        "Next steps",
        "Check the mapping (Natural / Gray) and the inversion check, open the Bit viewer for \
         the frame structure, or try the AOF window (16) on the shifted signal for the exact \
         tone frequencies.",
        Anchor::Win(Win::Fsk("pd")),
        Task::Read,
    ),
];

/// (d) OFDM with a cyclic prefix (REQUIREMENTS §13.6).
const OFDM: &[Step] = &[
    step(
        "An OFDM recording",
        "The tour opened tour_ofdm.wav: 30 channels of π/4-DQPSK with a cyclic prefix at a \
         sample rate of 6400 Hz (the test2 signal of SA's OCG). The first step of the method, \
         lowering the sample rate and moving the signal down with 2–3 empty channels on each \
         side, is already done.",
        Anchor::Win(SRC),
        Task::Read,
    ),
    step(
        "V fragment without pauses",
        "Set the V markers over a fragment without pauses (0.5 s to 5.5 s) and the H markers \
         around the channels (about 300 Hz to 3000 Hz).",
        Anchor::Win(SRC),
        Task::Select {
            doc: "src",
            t: (0.5, 5.5),
            min: 2.0,
            f: (300.0, 3000.0),
            must: (700.0, 2600.0),
            max: 3200.0,
        },
    ),
    step(
        "The OFDM module",
        "Press OFDM ({Ofdm}) in the lower toolbar: the OFDM window opens on the V × H selection.",
        Anchor::Control(SRC, "icon:Ofdm"),
        Task::Ofdm { doc: "src" },
    ),
    step(
        "Find CT",
        "Press Find CT. The 2-D search over the symbol length LS and the useful length LU finds \
         the correlation triangles of the cyclic prefix; the table lists them with their \
         amplitude Am and K.",
        Anchor::Control(Win::Ofdm("src"), "ofdm:findct"),
        Task::FindCt { doc: "src" },
    ),
    step(
        "The triangle with the largest Am",
        "Choose the triangle with the largest Am (the first row when sorted by Am). The yellow \
         LU marker sits on its left (rising) slope: that is where the FFT window starts. A \
         clean, stable triangle means the LU / LG hypothesis is right.",
        Anchor::Win(Win::Ofdm("src")),
        Task::Read,
    ),
    step(
        "ADP",
        "Open the ADP tab and press ADP. It refines LS over blocks of symbols and returns the \
         exact Br, the number of channels, LU / LG, the Shift and the frequency offset; Set \
         Params stores them in the document.",
        Anchor::Control(Win::Ofdm("src"), "ofdm:adp"),
        Task::OfdmAdp { doc: "src" },
    ),
    step(
        "List of K",
        "Open Calculator K and press List of K: K = LG/LU (here 16/80 = 1/5) is checked \
         against the Magic K values of known systems. With a fractional sample rate, Resample \
         to Fd = LS·Br and repeat Find CT / ADP until LU / LG match and the Br error is below \
         0.0005 %.",
        Anchor::Control(Win::Ofdm("src"), "ofdm:klist"),
        Task::ListOfK { doc: "src" },
    ),
    step(
        "Channels",
        "Open the Channels tab (double-clicking a triangle does the same): the spectrum of the \
         symbol with the channel strip, and the constellation of the chosen channel. Each / \
         Start+ find the service symbols; adjust the virtual shift until the constellation stops \
         rotating, then read the model A / B / C and the modulation of the channels.",
        Anchor::Win(Win::Ofdm("src")),
        Task::Channels { doc: "src" },
    ),
    step(
        "Done",
        "LU 80 / LG 16 and Br ≈ 66.67 Bd: the signal is analysed. The OFDM window stays open, \
         with the channels × symbols matrix for the frame structure.",
        Anchor::Win(Win::Ofdm("src")),
        Task::Read,
    ),
];

// ------------------------------------------------------------------------------- anchors

/// Anchors registered in a frame.
#[derive(Debug, Clone, Default)]
struct Anchors {
    frame: u64,
    cur: Vec<(String, LayerId, Rect)>,
    prev: Vec<(String, LayerId, Rect)>,
}

fn anchors_id() -> Id {
    Id::unique("tour_anchors")
}

fn active_id() -> Id {
    Id::unique("tour_anchors_on")
}

/// Turn the anchor registry on or off (on while a tour runs; the app sets it every frame).
pub fn set_active(ctx: &egui::Context, on: bool) {
    if active(ctx) != on {
        ctx.data_mut(|d| d.insert_temp(active_id(), on));
        if !on {
            ctx.data_mut(|d| d.remove::<Anchors>(anchors_id()));
        }
    }
}

/// A tour runs: widgets register their anchors.
pub fn active(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(active_id()).unwrap_or(false))
}

/// Register the rectangle of a control under a stable `name` (a tour step can point at it).
/// Nothing happens while no tour runs.
pub fn anchor(ui: &egui::Ui, name: &str, rect: Rect) {
    register(ui.ctx(), ui.layer_id(), name, rect);
}

/// [`anchor`] for a widget's response; returns whether it was clicked.
pub fn anchored(r: egui::Response, name: &str) -> bool {
    register(&r.ctx, r.layer_id, name, r.rect);
    r.clicked()
}

fn register(ctx: &egui::Context, layer: LayerId, name: &str, rect: Rect) {
    if !active(ctx) {
        return;
    }
    let frame = ctx.cumulative_frame_nr();
    ctx.data_mut(|d| {
        let a = d.get_temp_mut_or_default::<Anchors>(anchors_id());
        if a.frame != frame {
            a.prev = std::mem::take(&mut a.cur);
            a.frame = frame;
        }
        a.cur.push((name.to_string(), layer, rect));
    });
}

/// The rectangle of anchor `name` registered last (in this frame, else in the one before), in
/// the window `layer` when given.
pub fn find_anchor(ctx: &egui::Context, name: &str, layer: Option<LayerId>) -> Option<Rect> {
    ctx.data(|d| {
        let a = d.get_temp::<Anchors>(anchors_id())?;
        let hit = |list: &[(String, LayerId, Rect)]| {
            list.iter()
                .rev()
                .find(|(n, l, _)| n == name && layer.is_none_or(|w| *l == w))
                .map(|(_, _, r)| *r)
        };
        hit(&a.cur).or_else(|| hit(&a.prev))
    })
}

// ------------------------------------------------------------------------------- state

/// What the callout's buttons ask for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nav {
    Next,
    Back,
    Skip,
    DoIt,
    Exit,
}

/// A running tour.
#[derive(Debug)]
pub struct TourState {
    pub id: TourId,
    /// Current step (index).
    pub step: usize,
    /// The generated file, once written.
    pub path: Option<PathBuf>,
    prep: Option<sa_jobs::JobHandle<Result<PathBuf, String>>>,
    /// Tour documents by role.
    pub docs: Vec<(D, sa_core::DocId)>,
    /// "Do it for me" was pressed on the current step and its result is awaited.
    pub doing: bool,
    /// The task of the current step is done (checked every frame).
    pub done: bool,
    /// Last problem ("Do it for me" could not run).
    pub error: Option<String>,
    /// Do every step until this index (screenshot mode `--tour-step`, tests).
    pub run_to: Option<usize>,
    /// The file was given to the app to open (auto-open tours).
    pub opened: bool,
    /// Callout rectangle of the last frame, and whether one of its widgets has the focus.
    pub callout: Option<Rect>,
    pub callout_focus: bool,
    /// Frames since "Do it for me" (a stalled action shows a hint).
    pub doing_frames: u32,
    /// The signal is being written or the tour's recording opened (set by the app).
    pub loading: bool,
    /// The app state when a step was first entered (by step): its checks only count what
    /// happened afterwards.
    pub baselines: Vec<Option<Baseline>>,
    /// Number of error messages when "Do it for me" was pressed (a new one = it failed).
    pub errors_at: usize,
    /// Frames the app has been idle (no job, windows settled) while `doing`.
    pub idle_frames: u32,
    /// Opening the tour's recording failed ("Do it for me" opens it again).
    pub open_failed: bool,
    /// Esc must not end the tour in this frame: in the last frame a popup, a modal, a focused
    /// widget, the explorer or the generator had it (egui has handled Esc before the tour
    /// sees it).
    pub esc_blocked: bool,
}

/// The app state at the start of a step.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Baseline {
    /// Largest document id then (results of the step have larger ones).
    pub doc: u64,
    /// Next window id then (windows of the step have larger ones).
    pub win: u64,
    /// Measurements of Freq finished in Harmonics windows then.
    pub harm_measures: u64,
}

impl TourState {
    /// Start `id`: the signal is generated and written to `path` in a background job.
    pub fn start(id: TourId, path: PathBuf) -> TourState {
        let prep = sa_jobs::spawn(format!("Tour: {}", id.title()), move |ctx| {
            Ok(write_signal(id, &path, ctx))
        });
        TourState {
            id,
            step: 0,
            path: None,
            prep: Some(prep),
            docs: Vec::new(),
            doing: false,
            done: false,
            error: None,
            run_to: None,
            opened: false,
            callout: None,
            callout_focus: false,
            doing_frames: 0,
            loading: true,
            baselines: vec![None; id.steps().len()],
            errors_at: 0,
            idle_frames: 0,
            open_failed: false,
            esc_blocked: false,
        }
    }

    /// Baseline of the current step.
    pub fn baseline(&self) -> Option<Baseline> {
        self.baselines.get(self.step).copied().flatten()
    }

    /// The current step.
    pub fn current(&self) -> &'static Step {
        let s = self.id.steps();
        &s[self.step.min(s.len() - 1)]
    }

    /// `true` on the last step.
    pub fn is_last(&self) -> bool {
        self.step + 1 >= self.id.steps().len()
    }

    /// The signal is still being written.
    pub fn preparing(&self) -> bool {
        self.prep.is_some()
    }

    /// Take the finished preparation (the file path, or why it failed).
    pub fn poll_prepare(&mut self) -> Option<Result<PathBuf, String>> {
        let o = self.prep.as_mut()?.take_result()?;
        self.prep = None;
        Some(match o {
            sa_jobs::JobOutcome::Done(r) => r,
            sa_jobs::JobOutcome::Cancelled => Err("cancelled".into()),
            sa_jobs::JobOutcome::Panicked(m) => Err(format!("internal error: {m}")),
        })
    }

    /// Document of role `d`.
    pub fn doc(&self, d: D) -> Option<sa_core::DocId> {
        self.docs.iter().find(|(r, _)| *r == d).map(|(_, id)| *id)
    }

    /// Set the document of role `d`.
    pub fn set_doc(&mut self, d: D, id: sa_core::DocId) {
        self.docs.retain(|(r, _)| *r != d);
        self.docs.push((d, id));
    }

    /// Something is still to happen without the user (screenshot mode waits for it).
    pub fn busy(&self) -> bool {
        self.preparing()
            || self.loading
            || self.run_to.is_some_and(|t| self.step < t)
            || (self.doing && !self.done)
    }

    /// Go to step `i` (clamped).
    pub fn go(&mut self, i: usize) {
        self.step = i.min(self.id.steps().len() - 1);
        self.doing = false;
        self.done = false;
        self.error = None;
        self.doing_frames = 0;
        self.idle_frames = 0;
    }
}

/// Folder of the tour signals: a folder of this process in the temporary folder (removed at
/// exit by [`cleanup`]).
pub fn tour_dir() -> PathBuf {
    std::env::temp_dir()
        .join("signals-analyzer-tours")
        .join(std::process::id().to_string())
}

/// Remove the tour signals of this process (at exit).
pub fn cleanup() {
    let _ = std::fs::remove_dir_all(tour_dir());
}

/// Remove what other processes left in the tours folder more than a day ago (a crash or a
/// test run skips [`cleanup`]).
fn prune_stale() {
    let Some(root) = tour_dir().parent().map(Path::to_path_buf) else {
        return;
    };
    let Ok(entries) = std::fs::read_dir(&root) else {
        return;
    };
    let day = std::time::Duration::from_secs(24 * 3600);
    for e in entries.flatten() {
        let old = e
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > day);
        if old && e.path() != tour_dir() {
            let p = e.path();
            let _ = if p.is_dir() {
                std::fs::remove_dir_all(&p)
            } else {
                std::fs::remove_file(&p)
            };
        }
    }
}

/// File names given to tours in this process: a name is never written twice (a file that
/// another window still reads is never replaced; parallel tours never share one).
fn claimed() -> &'static std::sync::Mutex<std::collections::HashSet<PathBuf>> {
    static C: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<PathBuf>>> =
        std::sync::OnceLock::new();
    C.get_or_init(Default::default)
}

/// The first free file name for tour `id` in [`tour_dir`] (`tour_psk.wav`, `tour_psk_2.wav`
/// …): not given to a tour of this process before and not an existing file.
pub fn claim_path(id: TourId) -> PathBuf {
    static PRUNED: std::sync::Once = std::sync::Once::new();
    PRUNED.call_once(prune_stale);
    let dir = tour_dir();
    let base = id.file_name();
    let mut c = claimed().lock().unwrap_or_else(|e| e.into_inner());
    let mut k = 1;
    loop {
        let name = if k == 1 {
            base.clone()
        } else {
            base.replace(".wav", &format!("_{k}.wav"))
        };
        let p = dir.join(name);
        if !c.contains(&p) && !p.exists() {
            c.insert(p.clone());
            return p;
        }
        k += 1;
    }
}

/// Generate the tour's signal and write it as a float WAV to `path` (through a temporary
/// file, so a half-written file is never opened).
fn write_signal(id: TourId, path: &Path, ctx: &sa_jobs::JobContext) -> Result<PathBuf, String> {
    let args: Vec<&str> = id.signal().split_whitespace().collect();
    let spec = sa_gen::GenSpec::parse_args(&args)?;
    let progress = crate::loader::job_progress(ctx, 0.9);
    let g = sa_gen::generate(&spec, &progress).map_err(|e| format!("Tour signal: {e}"))?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let tmp = path.with_extension("wav.part");
    if let Err(e) = sa_io::write_wav_file_meta(
        &tmp,
        &g.samples,
        g.sample_rate,
        sa_io::WavSampleFormat::Float32,
        None,
    ) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{}: {e}", tmp.display()));
    }
    // The name is new ([`claim_path`]); should the rename still fail (Windows: a file of that
    // name held open elsewhere), the next free name.
    let mut target = path.to_path_buf();
    for _ in 0..8 {
        match std::fs::rename(&tmp, &target) {
            Ok(()) => return Ok(target),
            Err(_) => target = claim_path(id),
        }
    }
    let _ = std::fs::remove_file(&tmp);
    Err(format!("{}: cannot write the tour signal", path.display()))
}

/// The step text with the shortcuts of this platform: `{Command}` (a [`Command`] variant
/// name) becomes its shortcut, `{cmd}` / `{alt}` the modifier (⌘ / ⌥ on macOS, Ctrl / Alt
/// elsewhere).
pub fn expand(ctx: &egui::Context, text: &str) -> String {
    let mac = ctx.os().is_mac();
    let mut s = text
        .replace("{cmd}", if mac { "⌘" } else { "Ctrl" })
        .replace("{alt}", if mac { "⌥" } else { "Alt" });
    for c in SHORTCUTS {
        let key = format!("{{{c:?}}}");
        if s.contains(&key) {
            s = s.replace(&key, &crate::commands::shortcut_text(ctx, c));
        }
    }
    s
}

/// The commands whose shortcuts the step texts name.
const SHORTCUTS: [Command; 12] = [
    Command::OpenFile,
    Command::ToggleInfo,
    Command::ZoomToMarkers,
    Command::ZoomBack,
    Command::ZoomReset,
    Command::Harmonics,
    Command::PhasePlane,
    Command::Copy,
    Command::ShiftDown,
    Command::Resample,
    Command::PhaseDetector,
    Command::Ofdm,
];

// ------------------------------------------------------------------------------- callout

/// What the callout shows.
#[derive(Debug, Clone)]
pub struct CalloutView<'a> {
    pub tour: &'a str,
    pub step: usize,
    pub steps: usize,
    pub title: &'a str,
    pub text: &'a str,
    /// Status line: `Ok` = done (green), `Err` = waiting / hint (weak).
    pub status: Option<Result<String, String>>,
    pub error: Option<&'a str>,
    /// The step has an action ("Do it for me").
    pub can_do: bool,
    /// The action is running.
    pub doing: bool,
    /// Next is enabled (the task is done, or nothing to do).
    pub can_next: bool,
    pub last: bool,
    /// Rectangle of the control / window the step is about.
    pub target: Option<Rect>,
}

/// Width of the callout.
const CALLOUT_W: f32 = 380.0;

/// Draw the callout (and the highlight of the target); returns the button pressed, the
/// callout's rectangle and whether one of its widgets has the keyboard focus.
pub fn callout(
    ctx: &egui::Context,
    v: &CalloutView<'_>,
    last_size: Vec2,
) -> (Option<Nav>, Rect, bool) {
    let screen = ctx.content_rect();
    let size = vec2(CALLOUT_W, last_size.y.max(120.0));
    let pos = place(screen, v.target, size);
    let accent = Color32::from_rgb(255, 196, 40);
    // Highlight and arrow (below the callout, above the windows).
    if let Some(t) = v.target {
        let p = ctx.layer_painter(LayerId::new(
            Order::Foreground,
            Id::unique("tour_highlight"),
        ));
        // The highlight pulses (20 fps) only while the window has the focus.
        let focused = ctx.input(|i| i.focused);
        let pulse = if focused {
            (ctx.input(|i| i.time) * 3.0).sin() as f32 * 0.5 + 0.5
        } else {
            1.0
        };
        let a = (140.0 + 115.0 * pulse) as u8;
        let c = Color32::from_rgba_unmultiplied(255, 196, 40, a);
        let r = t.expand(3.0).intersect(screen.shrink(1.0));
        p.rect_stroke(r, 4.0, Stroke::new(2.5, c), egui::StrokeKind::Outside);
        let callout_rect = Rect::from_min_size(pos, size);
        if !callout_rect.expand(8.0).intersects(r) {
            let from = closest_point(callout_rect, r.center());
            let to = closest_point(r, from);
            p.arrow(from, to - from, Stroke::new(2.0, c));
        }
        if focused {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
    }
    let mut nav = None;
    let mut focus = false;
    let resp = egui::Area::new(Id::unique("tour_callout"))
        .order(Order::Foreground)
        .fixed_pos(pos)
        .constrain(true)
        .show(ctx, |ui| {
            egui::Frame::popup(ui.style())
                .stroke(Stroke::new(1.5, accent))
                .inner_margin(egui::Margin::same(12))
                .show(ui, |ui| {
                    ui.set_width(CALLOUT_W - 26.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("Tour: {}", v.tour)).weak().small());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!("Step {} of {}", v.step + 1, v.steps))
                                    .weak()
                                    .small(),
                            );
                        });
                    });
                    ui.label(RichText::new(v.title).strong().size(16.0).color(accent));
                    ui.add_space(2.0);
                    ui.add(egui::Label::new(v.text).wrap());
                    if let Some(s) = &v.status {
                        ui.add_space(4.0);
                        match s {
                            Ok(t) => ui.label(
                                RichText::new(format!("✔ {t}"))
                                    .color(Color32::from_rgb(110, 220, 120)),
                            ),
                            Err(t) => ui.label(RichText::new(t).weak().italics()),
                        };
                    }
                    if let Some(e) = v.error {
                        ui.label(RichText::new(e).color(Color32::from_rgb(240, 110, 90)));
                    }
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        let mut btn =
                            |ui: &mut egui::Ui, on: bool, label: &str, tip: &str, n: Nav| {
                                let r = ui
                                    .add_enabled(on, egui::Button::new(label))
                                    .on_hover_text(tip);
                                anchor(ui, &format!("tour:{n:?}"), r.rect);
                                focus |= r.has_focus();
                                if r.clicked() {
                                    nav = Some(n);
                                }
                            };
                        btn(ui, v.step > 0, "◀ Back", "The previous step", Nav::Back);
                        let next = if v.last { "Finish" } else { "Next ▶" };
                        btn(
                            ui,
                            v.can_next,
                            next,
                            if v.last {
                                "End the tour; the windows stay open"
                            } else {
                                "The next step"
                            },
                            Nav::Next,
                        );
                        if v.can_do {
                            btn(
                                ui,
                                !v.doing && !v.can_next,
                                if v.doing {
                                    "Working..."
                                } else {
                                    "Do it for me"
                                },
                                "Perform this step: the same as doing it by hand",
                                Nav::DoIt,
                            );
                        }
                        if !v.last {
                            btn(ui, true, "Skip", "Go on without doing this step", Nav::Skip);
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            btn(ui, true, "Exit", "End the tour (Esc)", Nav::Exit);
                        });
                    });
                });
        });
    (nav, resp.response.rect, focus)
}

/// Position of the callout of `size` next to `target` (inside it near the lower-right corner
/// for a large target such as a window), inside `screen`.
pub fn place(screen: Rect, target: Option<Rect>, size: Vec2) -> egui::Pos2 {
    let clamp = |p: egui::Pos2| {
        pos2(
            p.x.clamp(
                screen.left() + 4.0,
                (screen.right() - size.x - 4.0).max(screen.left()),
            ),
            p.y.clamp(
                screen.top() + 24.0,
                (screen.bottom() - size.y - 4.0).max(screen.top()),
            ),
        )
    };
    let Some(t) = target else {
        return clamp(screen.center() - size / 2.0);
    };
    let gap = 18.0;
    let big = t.area() > screen.area() * 0.2 || t.width() > screen.width() * 0.6;
    if big {
        let t = t.intersect(screen);
        return clamp(t.right_bottom() - size - vec2(24.0, 40.0));
    }
    // Above or below first (a callout beside a toolbar button would cover its neighbours),
    // towards the middle of the screen; then right or left.
    let fits = |p: egui::Pos2| screen.contains_rect(Rect::from_min_size(p, size));
    let right = pos2(t.right() + gap, t.center().y - size.y / 2.0);
    let left = pos2(t.left() - gap - size.x, t.center().y - size.y / 2.0);
    let below = pos2(t.center().x - size.x / 2.0, t.bottom() + gap);
    let above = pos2(t.center().x - size.x / 2.0, t.top() - gap - size.y);
    let cands = if t.center().y > screen.center().y {
        [above, below, right, left]
    } else {
        [below, above, right, left]
    };
    // Above / below: moved sideways onto the screen if needed, as long as the target's row
    // stays free; right / left only where they fit as they are.
    let row = Rect::from_x_y_ranges(screen.x_range(), t.y_range()).expand(4.0);
    for (k, p) in cands.into_iter().enumerate() {
        if k < 2 {
            let c = clamp(p);
            if !Rect::from_min_size(c, size).intersects(row) {
                return c;
            }
        } else if fits(p) {
            return p;
        }
    }
    clamp(above)
}

fn closest_point(r: Rect, p: egui::Pos2) -> egui::Pos2 {
    pos2(
        p.x.clamp(r.left(), r.right()),
        p.y.clamp(r.top(), r.bottom()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tours_have_steps_signals_and_names() {
        for t in TourId::ALL {
            assert_eq!(TourId::parse(t.name()), Some(t));
            assert!(t.steps().len() >= 5, "{t:?}");
            assert_eq!(
                t.steps().last().unwrap().task,
                Task::Read,
                "{t:?} ends with a summary"
            );
            let args: Vec<&str> = t.signal().split_whitespace().collect();
            let spec = sa_gen::GenSpec::parse_args(&args).unwrap_or_else(|e| panic!("{t:?}: {e}"));
            assert!(spec.validate().is_ok(), "{t:?}");
            for s in t.steps() {
                assert!(
                    !s.title.is_empty() && s.text.len() > 40,
                    "{t:?}: {}",
                    s.title
                );
                assert!(s.text.is_ascii() || !s.text.contains('\t'));
            }
        }
        assert_eq!(TourId::parse("QAM"), Some(TourId::Psk));
        // Shortcuts come from the command table: no hardcoded modifier, every placeholder
        // known.
        let ctx = egui::Context::default();
        ctx.run_ui(egui::RawInput::default(), |_| {})
            .drop_without_applying_deltas();
        for t in TourId::ALL {
            for s in t.steps() {
                assert!(
                    !s.text.contains('⌘') && !s.text.contains('⌥'),
                    "{}",
                    s.title
                );
                let e = expand(&ctx, s.text);
                assert!(!e.contains('{') && !e.contains('}'), "{}: {e}", s.title);
            }
        }
        assert_eq!(TourId::parse("nope"), None);
    }

    #[test]
    fn callout_placement_stays_on_screen_and_beside_small_targets() {
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(1280.0, 800.0));
        let size = vec2(380.0, 200.0);
        for t in [
            Rect::from_min_size(pos2(10.0, 700.0), vec2(22.0, 20.0)),
            Rect::from_min_size(pos2(1250.0, 30.0), vec2(22.0, 20.0)),
            Rect::from_min_size(pos2(600.0, 390.0), vec2(22.0, 20.0)),
            Rect::from_min_size(pos2(0.0, 20.0), vec2(1280.0, 760.0)),
        ] {
            let p = place(screen, Some(t), size);
            let r = Rect::from_min_size(p, size);
            assert!(screen.contains_rect(r), "{t:?} → {r:?}");
            if t.width() < 100.0 {
                assert!(!r.intersects(t), "callout covers the control {t:?}");
            }
        }
        let p = place(screen, None, size);
        assert!((p.x + size.x / 2.0 - 640.0).abs() < 1.0);
    }

    #[test]
    fn anchors_are_found_by_name_and_window() {
        let ctx = egui::Context::default();
        set_active(&ctx, true);
        let mut found = None;
        for _ in 0..2 {
            let out = ctx.run_ui(egui::RawInput::default(), |ui| {
                let r = ui.button("x");
                anchor(ui, "test:x", r.rect);
                found = find_anchor(ui.ctx(), "test:x", None);
            });
            out.drop_without_applying_deltas();
        }
        assert!(found.is_some());
        assert!(find_anchor(&ctx, "test:x", Some(LayerId::debug())).is_none());
        assert!(find_anchor(&ctx, "nope", None).is_none());
        // Off without a tour: nothing is registered (and the old anchors are gone).
        set_active(&ctx, false);
        assert!(find_anchor(&ctx, "test:x", None).is_none());
        let out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let r = ui.button("x");
            anchor(ui, "test:x", r.rect);
        });
        out.drop_without_applying_deltas();
        assert!(find_anchor(&ctx, "test:x", None).is_none());
    }
}
