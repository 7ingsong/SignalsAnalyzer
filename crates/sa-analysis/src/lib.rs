//! `sa-analysis` — the SA analysis modules, built on `sa-dsp`, with no UI dependencies.
//!
//! * [`sonogram`]: tiled LOD sonogram model with a background worker and LRU tile cache (M1).
//!
//! Planned contents (milestones M4–M6): Involution X^N, PhasePlane (PLL, RRC, modes) and the
//! ISD corrector, AOF, phase detector, FSK-2/MFSK, Count freqs, VMW, bit stream export, and
//! OFDM analysis (Find CT, ADP, K calculator, channels and constellations).
//!
//! This crate must never depend on UI crates; every module is callable from `sa-cli`.

pub mod sonogram;

pub use sonogram::{Layout, SonogramModel, Tile, TileKey, ViewTiles};
