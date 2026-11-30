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
//!
//! * [`fsk`]: FSK/MFSK analysis (M5) — AOF, level histograms and Count freqs, FSK-2 / MFSK
//!   demodulators, GMSK/GFSK shape (h, B·T), VMW raster, bit stream viewer; the phase
//!   detector (T-12) is an operation of [`ops`].
//!
//! Planned contents (milestone M6): OFDM analysis (Find CT, ADP, K calculator, channels and
//! constellations).
//!
//! This crate must never depend on UI crates; every module is callable from `sa-cli`.

pub mod fsk;
pub mod involution;
pub mod isd;
pub mod levels;
pub mod measure;
pub mod ops;
pub mod phaseplane;
pub mod sonogram;

pub use ops::{Derived, Needs, OpError, OpKind, OpParams, Operation};
pub use sonogram::{Layout, SonogramModel, Tile, TileKey, ViewTiles};
