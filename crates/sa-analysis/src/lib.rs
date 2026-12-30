//! `sa-analysis` — the SA analysis modules, built on `sa-dsp`, with no UI dependencies.
//!
//! * [`sonogram`]: tiled LOD sonogram model with a background worker and LRU tile cache (M1).
//! * [`levels`]: automatic display level (reference / Top) of the visible sonogram tiles.
//! * [`ops`]: registry of the signal-preparation operations (M2: T-3..T-5, T-13..T-21) shared
//!   by the app and `sa-cli`; each produces a new document node with `op + params` (G-3).
//!   M3 adds the detectors (T-6, T-7), ACF/CCF (T-10, T-22), Correction of BR (C-4) and the
//!   WaveForm filters (W-3, W-4).
//! * [`measure`]: Measurement of Freq (C-3), averaged spectrum (SP-1/SP-2) and ADP (B-2) on
//!   a document's V/H selection.
//!
//! * [`involution`]: Harmonics X^N — carrier line N·Fc, sidelines ±Br, suggested n-Ary (H-1…H-3).
//! * [`phaseplane`]: PSK/QAM demodulator (PLL, Gardner clock recovery, RRC, AFC, OQPSK),
//!   constellation data and the bit stream (P-10…P-25, E-3).
//! * [`isd`]: ISD corrector — blind fractionally spaced equalizer (P-30…P-35).
//! * [`isd_view`]: the live AM / X^N graph of PhasePlane over a Blocks × 512 window (P-36…P-39).
//! * [`pp_quality`]: the PhasePlane quality curve — per-block relative S/N along the record
//!   (P-44).
//!
//! * [`fsk`]: FSK/MFSK analysis (M5) — AOF, level histograms and Count freqs, FSK-2 / MFSK
//!   demodulators, GMSK/GFSK shape (h, B·T), VMW raster, bit stream viewer; the phase
//!   detector (T-12) is an operation of [`ops`].
//!
//! * [`ofdm`]: OFDM analysis (M6) — Find CT (correlation triangle, results list, triangle map,
//!   stepping / stability), ADP for OFDM (exact Br, offset, channels), Calculator K (List of
//!   K, Magic K, Shift/Br/K calculator, Fd), channel analysis (spectrum, constellations,
//!   pilots, sync to pilot, modulation ID, model A/B/C, matrix), pseudo-OFDM (O-1…O-36).
//! * [`ofdm_survey`]: OFDM Survey — the spectrum of the Find CT window at a chosen point (O-8).
//!
//! * [`classify`]: the auto-classifier (K-1…K-4) — one report on a selection: occupied band,
//!   Br, carrier or tones, n-Ary, OFDM numerology and the ranked signal classes with confidence
//!   and evidence, built on ADP, X^N, AOF, Find CT and pseudo-OFDM.
//!
//! * [`multitone`]: Multitone grid (T-25) — symbol length, orthogonal tone grid, on/off
//!   activation matrix and statistics of parallel on/off-keyed tones (OFDM without CP).
//!
//! * [`export`]: result tables as CSV (E-4), shared by the app and `sa … --format csv`.
//! * [`real_save`]: "Save as real" of an I/Q document (E-6), shared by Save As and
//!   `sa op … --real`.
//!
//! * [`preview`]: quick whole-file preview (envelope, quick sonogram, automatic level) of the
//!   Open file explorer.
//!
//! This crate must never depend on UI crates; every module is callable from `sa-cli`.

pub mod annotations;
pub mod classify;
pub mod export;
pub mod fsk;
pub mod hres_view;
pub mod involution;
pub mod isd;
pub mod isd_view;
pub mod levels;
pub mod measure;
pub mod multitone;
pub mod ofdm;
pub mod ofdm_survey;
pub mod ops;
pub mod phaseplane;
pub mod pp_quality;
pub mod preview;
pub mod real_save;
pub mod sonogram;

pub use ops::{Derived, Needs, OpError, OpKind, OpParams, Operation};
pub use sonogram::{Layout, SonogramModel, Tile, TileKey, ViewTiles};
