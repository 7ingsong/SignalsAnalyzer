//! `sa-render` — rendering for Signals Analyzer views.
//!
//! * [`colormap`]: palettes, the dB → colour mapping (Image, ALC) and a CPU renderer, shared
//!   with the GPU shader so CLI PNGs match the screen. Always built.
//! * `gpu` (feature `gpu`): the wgpu sonogram renderer used through an `egui_wgpu` paint
//!   callback (tiled `R32Float` textures, LUT palettes, per-pixel max-pooling).
//! * [`image`]: crop, PNG and one-page PDF of window images (E-4).
//!
//! Planned (M4+): constellation density rendering, VMW raster.

pub mod colormap;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod image;

pub use colormap::{
    BACKGROUND, LevelMap, Palette, RgbaImage, display_resample, render_columns,
    render_columns_scaled,
};
pub use image::ImageFormat;
