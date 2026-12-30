//! dB → colour mapping shared by the GPU shader and the CPU renderer (S-3 Image, S-6 ALC,
//! S-8 palettes, S-9 Bipolar).
//!
//! The mapping is: `top = ALC ? column_peak : top_db`, `t = (dB − (top − range)) / range`
//! clamped to `[0, 1]`, LUT index `⌊t·255 + 0.5⌋`. The WGSL shader (`sonogram.wgsl`)
//! implements exactly the same formula on the same 256-entry LUTs, so `sa sonogram` PNGs
//! match the on-screen image.
//!
//! **SA scale** (GitHub issue #4, `sa_dsp::level`): with a scale factor `k > 0` the dBFS
//! values are first converted to SA's level `20·log10(|X|/N + 1)` (0 dB = silence), with ALC
//! to SA's ALC level relative to the column peak (Top = 0 dB); see [`LevelMap::level`].
//! Bottom (`top − range`) is the first palette colour, Top the last, linear in dB between.
//!
//! [`display_resample`] is the CPU reference of the shader's frequency / time resampling
//! (GitHub issue #1): maximum hold when compressing, clamped Catmull-Rom (bicubic) when
//! stretching.

use serde::{Deserialize, Serialize};

/// Number of LUT entries per palette.
pub const LUT_SIZE: usize = 256;

/// Colour of regions without data (before the start / after the end of the file, S-7): plain
/// black, as real SA 6.2.6.7 draws it; distinct from the SA palette's dark-blue bottom (the
/// black-bottomed palettes rely on the file-bound line).
pub const BACKGROUND: [u8; 4] = [0, 0, 0, 255];

/// Sonogram palette.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Palette {
    /// SA-like: dark blue → blue → cyan → yellow → red.
    #[default]
    Sa,
    /// Black → white.
    Grayscale,
    /// Matplotlib viridis (perceptually uniform).
    Viridis,
    /// Matplotlib inferno (perceptually uniform).
    Inferno,
    /// Black → green (phosphor screen).
    Green,
    /// SA's VMW raster map of an amplitude (or any non-frequency) source (V-14): black → dark
    /// red → red → orange → light orange, a "fire" map estimated from SA 6.2.6.7 screenshots.
    SaVmwRed,
    /// SA's VMW raster map of a phase-detector (Hz) source (V-14): near black → blue → violet
    /// → magenta → orange → yellow, estimated from SA 6.2.6.7 screenshots.
    SaVmwPhase,
    /// S-9 (GitHub issue #33): diverging blue – near black – red map for signed values (a
    /// phase-detector output, an FSK discriminator, a signed waveform in the VMW): blue
    /// below the middle of the colour range, red above, a neutral dark grey (L* = 10, not the
    /// black "no data" [`BACKGROUND`]) at the middle. Built in CIELAB: L* rises linearly with
    /// the distance from the middle on both sides (10 → 64, so equal steps either side have
    /// the same lightness) at a blue (h = 285°) and a red (h = 35°) hue, chroma growing with
    /// the distance and clipped to the sRGB gamut. Dark middle rather than white: on our
    /// dark rasters "no change / zero" then reads as background and the deviations stand out,
    /// as the noise floor does in every other palette. Only meaningful with the colour range
    /// centred on zero ([`bipolar_levels`]); on an unsigned source (amplitude, sonogram dB)
    /// it maps Bottom → light blue, the middle → dark, Top → light red.
    Bipolar,
}

impl Palette {
    /// All palettes, in LUT-row order.
    pub const ALL: [Palette; 8] = [
        Palette::Sa,
        Palette::Grayscale,
        Palette::Viridis,
        Palette::Inferno,
        Palette::Green,
        Palette::SaVmwRed,
        Palette::SaVmwPhase,
        Palette::Bipolar,
    ];

    /// Row of this palette in [`all_luts`].
    pub fn index(self) -> usize {
        match self {
            Palette::Sa => 0,
            Palette::Grayscale => 1,
            Palette::Viridis => 2,
            Palette::Inferno => 3,
            Palette::Green => 4,
            Palette::SaVmwRed => 5,
            Palette::SaVmwPhase => 6,
            Palette::Bipolar => 7,
        }
    }

    /// English UI name.
    pub fn name(self) -> &'static str {
        match self {
            Palette::Sa => "SA",
            Palette::Grayscale => "Grayscale",
            Palette::Viridis => "Viridis",
            Palette::Inferno => "Inferno",
            Palette::Green => "Green",
            Palette::SaVmwRed => "SA red",
            Palette::SaVmwPhase => "SA violet",
            Palette::Bipolar => "Bipolar (blue–red)",
        }
    }

    /// Parse a CLI name (`sa`, `gray`/`grayscale`, `viridis`, `inferno`, `green`, `sa-red`,
    /// `sa-violet`, `bipolar`; the UI names `SA red` / `SA violet` / `Bipolar (blue–red)` too).
    pub fn parse(s: &str) -> Option<Palette> {
        Some(match s.to_ascii_lowercase().as_str() {
            "sa-red" | "sa_red" | "sa red" | "sared" => Palette::SaVmwRed,
            "sa-violet" | "sa_violet" | "sa violet" | "saviolet" => Palette::SaVmwPhase,
            "sa" => Palette::Sa,
            "gray" | "grey" | "grayscale" | "greyscale" => Palette::Grayscale,
            "viridis" => Palette::Viridis,
            "inferno" => Palette::Inferno,
            "green" => Palette::Green,
            "bipolar" | "bipolar (blue–red)" | "bipolar (blue-red)" | "blue-red" | "blue–red" => {
                Palette::Bipolar
            }
            _ => return None,
        })
    }

    /// Colour at `t ∈ [0, 1]` (before quantization into the LUT).
    fn eval(self, t: f64) -> [f64; 3] {
        let t = t.clamp(0.0, 1.0);
        match self {
            Palette::Sa => piecewise(
                &[
                    (0.00, [0.0, 0.0, 40.0]),
                    (0.30, [0.0, 50.0, 190.0]),
                    (0.55, [0.0, 220.0, 255.0]),
                    (0.78, [255.0, 255.0, 0.0]),
                    (1.00, [255.0, 0.0, 0.0]),
                ],
                t,
            )
            .map(|c| c / 255.0),
            Palette::Grayscale => [t, t, t],
            // Black → green → pale green (a phosphor screen).
            Palette::Green => piecewise(
                &[
                    (0.00, [0.0, 0.0, 0.0]),
                    (0.70, [0.0, 200.0, 40.0]),
                    (1.00, [190.0, 255.0, 170.0]),
                ],
                t,
            )
            .map(|c| c / 255.0),
            // V-14: stops eyeballed from SA's VMW window; luminance rises monotonically.
            Palette::SaVmwRed => piecewise(
                &[
                    (0.00, [8.0, 0.0, 0.0]),
                    (0.25, [90.0, 8.0, 0.0]),
                    (0.50, [190.0, 30.0, 5.0]),
                    (0.72, [240.0, 85.0, 15.0]),
                    (0.88, [255.0, 150.0, 50.0]),
                    (1.00, [255.0, 215.0, 120.0]),
                ],
                t,
            )
            .map(|c| c / 255.0),
            Palette::SaVmwPhase => piecewise(
                &[
                    (0.00, [8.0, 4.0, 24.0]),
                    (0.20, [40.0, 40.0, 200.0]),
                    (0.40, [128.0, 48.0, 224.0]),
                    (0.60, [230.0, 64.0, 240.0]),
                    (0.80, [245.0, 130.0, 30.0]),
                    (1.00, [255.0, 205.0, 50.0]),
                ],
                t,
            )
            .map(|c| c / 255.0),
            Palette::Bipolar => bipolar(t),
            // Polynomial fits of the matplotlib colormaps (sRGB), by Matt Zucconi (CC0).
            Palette::Viridis => poly(
                &[
                    [
                        0.277_727_327_223_417_7,
                        0.005_407_344_544_966_578,
                        0.334_099_805_335_306_1,
                    ],
                    [
                        0.105_093_043_108_577_4,
                        1.404_613_529_898_575,
                        1.384_590_162_594_685,
                    ],
                    [
                        -0.330_861_828_725_556_3,
                        0.214_847_559_468_213,
                        0.095_095_163_028_236_59,
                    ],
                    [
                        -4.634_230_498_983_486,
                        -5.799_100_973_351_585,
                        -19.332_440_956_279_87,
                    ],
                    [
                        6.228_269_936_347_081,
                        14.179_933_366_805_09,
                        56.690_552_600_681_05,
                    ],
                    [
                        4.776_384_997_670_288,
                        -13.745_145_377_746_01,
                        -65.353_032_633_372_34,
                    ],
                    [
                        -5.435_455_855_934_631,
                        4.645_852_612_178_535,
                        26.312_435_249_583_2,
                    ],
                ],
                t,
            ),
            Palette::Inferno => poly(
                &[
                    [
                        0.000_218_940_369_119_226_5,
                        0.001_651_004_631_001_012,
                        -0.019_480_898_437_091_84,
                    ],
                    [
                        0.106_513_419_485_611_6,
                        0.563_956_436_788_409_1,
                        3.932_712_388_889_277,
                    ],
                    [
                        11.602_493_082_471_87,
                        -3.972_853_965_665_698,
                        -15.942_394_106_291_4,
                    ],
                    [
                        -41.703_996_131_394_59,
                        17.436_398_882_053_13,
                        44.354_145_198_728_13,
                    ],
                    [
                        77.162_935_699_427,
                        -33.402_358_942_100_92,
                        -81.807_309_257_389_93,
                    ],
                    [
                        -71.319_428_244_992_14,
                        32.626_064_263_977_23,
                        73.209_519_858_032_02,
                    ],
                    [
                        25.131_126_224_773_41,
                        -12.242_668_952_385_67,
                        -23.070_325_002_871_72,
                    ],
                ],
                t,
            ),
        }
    }

    /// The 256-entry RGBA8 LUT of this palette (a copy of the cached table, [`Palette::lut_ref`]).
    pub fn lut(self) -> [[u8; 4]; LUT_SIZE] {
        *self.lut_ref()
    }

    /// The cached 256-entry RGBA8 LUT of this palette: built once per palette on first use
    /// (Bipolar's gamut bisection costs about 10k CIELAB conversions), then shared — the colour
    /// strip and the marker outlines ask for it every frame.
    pub fn lut_ref(self) -> &'static [[u8; 4]; LUT_SIZE] {
        static LUTS: std::sync::LazyLock<Vec<[[u8; 4]; LUT_SIZE]>> =
            std::sync::LazyLock::new(|| Palette::ALL.iter().map(|p| p.build_lut()).collect());
        &LUTS[self.index()]
    }

    /// Build the LUT from [`Palette::eval`].
    fn build_lut(self) -> [[u8; 4]; LUT_SIZE] {
        let mut out = [[0u8; 4]; LUT_SIZE];
        for (i, o) in out.iter_mut().enumerate() {
            let c = self.eval(i as f64 / (LUT_SIZE - 1) as f64);
            let q = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            *o = [q(c[0]), q(c[1]), q(c[2]), 255];
        }
        out
    }
}

fn piecewise(stops: &[(f64, [f64; 3])], t: f64) -> [f64; 3] {
    for w in stops.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let a = if t1 > t0 { (t - t0) / (t1 - t0) } else { 0.0 };
            return [0, 1, 2].map(|i| c0[i] + a * (c1[i] - c0[i]));
        }
    }
    stops.last().map(|s| s.1).unwrap_or([0.0; 3])
}

/// L* of the middle of [`Palette::Bipolar`] (a dark grey, not the black background).
pub const BIPOLAR_L_MID: f64 = 10.0;
/// L* of both ends of [`Palette::Bipolar`].
pub const BIPOLAR_L_END: f64 = 64.0;
/// CIELAB hue (degrees) of the negative (blue) half of [`Palette::Bipolar`].
const BIPOLAR_HUE_BLUE: f64 = 285.0;
/// CIELAB hue (degrees) of the positive (red) half of [`Palette::Bipolar`].
const BIPOLAR_HUE_RED: f64 = 35.0;
/// Chroma per unit of distance from the middle, before the gamut clip.
const BIPOLAR_CHROMA: f64 = 130.0;

/// [`Palette::Bipolar`] at `t ∈ [0, 1]` (linear sRGB channels gamma-encoded, `[0, 1]`).
fn bipolar(t: f64) -> [f64; 3] {
    let u = (2.0 * t - 1.0).abs();
    let l = BIPOLAR_L_MID + (BIPOLAR_L_END - BIPOLAR_L_MID) * u;
    let h = if t < 0.5 {
        BIPOLAR_HUE_BLUE
    } else {
        BIPOLAR_HUE_RED
    }
    .to_radians();
    let at = |c: f64| lab_to_linear_srgb(l, c * h.cos(), c * h.sin());
    let inside = |c: [f64; 3]| c.iter().all(|v| (-1e-9..=1.0 + 1e-9).contains(v));
    // The largest chroma up to the target that stays in the sRGB gamut (same L*, same hue).
    let target = BIPOLAR_CHROMA * u;
    let chroma = if inside(at(target)) {
        target
    } else {
        let (mut lo, mut hi) = (0.0, target);
        for _ in 0..40 {
            let m = 0.5 * (lo + hi);
            if inside(at(m)) {
                lo = m;
            } else {
                hi = m;
            }
        }
        lo
    };
    at(chroma).map(|v| srgb_gamma(v.clamp(0.0, 1.0)))
}

/// CIELAB (D65) → linear sRGB.
fn lab_to_linear_srgb(l: f64, a: f64, b: f64) -> [f64; 3] {
    let finv = |t: f64| {
        const D: f64 = 6.0 / 29.0;
        if t > D {
            t * t * t
        } else {
            3.0 * D * D * (t - 4.0 / 29.0)
        }
    };
    let fy = (l + 16.0) / 116.0;
    let x = 0.950_47 * finv(fy + a / 500.0);
    let y = finv(fy);
    let z = 1.088_83 * finv(fy - b / 200.0);
    [
        3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z,
        -0.969_266 * x + 1.876_010_8 * y + 0.041_556 * z,
        0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z,
    ]
}

/// sRGB transfer function (linear `[0, 1]` → encoded `[0, 1]`).
fn srgb_gamma(v: f64) -> f64 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// CIE L* of an sRGB8 colour (tests and the colour checks of S-9).
pub fn srgb8_lightness(c: [u8; 4]) -> f64 {
    let lin = |v: u8| {
        let v = f64::from(v) / 255.0;
        if v <= 0.040_45 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let y = 0.212_672_9 * lin(c[0]) + 0.715_152_2 * lin(c[1]) + 0.072_175 * lin(c[2]);
    if y > 216.0 / 24389.0 {
        116.0 * y.cbrt() - 16.0
    } else {
        y * 24389.0 / 27.0
    }
}

/// The colour range `(bottom, top)` of [`Palette::Bipolar`] on a source whose typical values
/// (the 1 % / 99 % quantiles `q`) are `signed`, i.e. straddle zero: `±max(|bottom|, |top|)`, so
/// zero is the neutral middle and equal deviations either way get equally bright colours (S-9).
/// An unsigned source (an amplitude, absolute frequencies of a real record's phase detector,
/// sonogram dB) keeps `levels`: Bottom → blue, Top → red, their midpoint neutral. A degenerate
/// range (both zero) stays as it is.
pub fn bipolar_levels(levels: (f32, f32), signed: bool) -> (f32, f32) {
    let m = levels.0.abs().max(levels.1.abs());
    if signed && m > 0.0 && m.is_finite() {
        (-m, m)
    } else {
        levels
    }
}

/// Whether values with the 1 % / 99 % quantiles `q` are signed (S-9: straddle zero).
pub fn is_signed(q: (f32, f32)) -> bool {
    q.0.min(q.1) < 0.0 && q.0.max(q.1) > 0.0
}

/// The level line dragged on the colour strip ([`bipolar_drag`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LevelHandle {
    /// The Top line.
    Top,
    /// The Bottom line.
    Bottom,
    /// Both lines together (the band between them): a shift of the centre.
    Both,
}

/// A drag of the colour levels with [`Palette::Bipolar`] (S-9), as a pure function of the
/// levels at the press `start`, the dragged `handle` and the plain result `new` of the drag
/// (one line moved, or both shifted): the levels stay symmetric about the centre at the press
/// `c0` (zero after [`bipolar_levels`]) — Top: half-range `top − c0`, Bottom: `c0 − bottom`, the
/// other line mirrors it; Both: `new` unchanged (the centre moves). A line dragged past the
/// centre keeps a tiny positive range. Computing from the press (not the previous frame) keeps
/// every frame of a drag symmetric.
pub fn bipolar_drag(start: (f32, f32), handle: LevelHandle, new: (f32, f32)) -> (f32, f32) {
    let (ob, ot) = (f64::from(start.0), f64::from(start.1));
    let (nb, nt) = (f64::from(new.0), f64::from(new.1));
    let c = 0.5 * (ob + ot);
    let half = match handle {
        LevelHandle::Both => return new,
        LevelHandle::Top => nt - c,
        LevelHandle::Bottom => c - nb,
    };
    let half = half
        .max(0.5 * (ot - ob).abs() * 1e-6)
        .max(f64::MIN_POSITIVE);
    let lim = f64::from(f32::MAX);
    let (b, t) = (
        (c - half).clamp(-lim, lim) as f32,
        (c + half).clamp(-lim, lim) as f32,
    );
    if b < t {
        return (b, t);
    }
    // The tiny f64 half-range vanished in f32: keep one f32 step on each side of the centre.
    let c = c.clamp(-lim, lim) as f32;
    (c.next_down().max(-f32::MAX), c.next_up().min(f32::MAX))
}

fn poly(c: &[[f64; 3]; 7], t: f64) -> [f64; 3] {
    [0, 1, 2].map(|i| c.iter().rev().fold(0.0, |acc, k| acc * t + k[i]))
}

/// All palette LUTs, one row per palette in [`Palette::index`] order (`256 × 4` RGBA8 texels,
/// row-major) — the GPU LUT texture.
pub fn all_luts() -> Vec<u8> {
    Palette::ALL
        .iter()
        .flat_map(|p| p.lut().into_iter().flatten())
        .collect()
}

/// Display parameters: Image (dynamic range), top level and ALC.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LevelMap {
    /// Level (dB) mapped to the top of the palette when ALC is off (default 0 dBFS).
    pub top_db: f32,
    /// Dynamic range "Image" in dB (default 50, S-3): levels below `top − range` get the
    /// bottom colour.
    pub range_db: f32,
    /// ALC (S-6): normalize every column by its strongest component.
    pub alc: bool,
}

impl Default for LevelMap {
    fn default() -> Self {
        LevelMap {
            top_db: 0.0,
            range_db: 50.0,
            alc: false,
        }
    }
}

impl LevelMap {
    /// Normalized level `t ∈ [0, 1]` of a value `db` in a column whose peak is `peak_db`.
    #[inline]
    pub fn normalize(&self, db: f32, peak_db: f32) -> f32 {
        let top = if self.alc { peak_db } else { self.top_db };
        let range = self.range_db.max(0.1);
        ((db - (top - range)) / range).clamp(0.0, 1.0)
    }

    /// The level drawn for a value `db` (dBFS) in a column whose peak is `peak_db`, on the
    /// scale `k` (`sa_dsp::level::sa_level_k`; `k ≤ 0`: dBFS): SA's level
    /// (`sa_dsp::level::sa_level`), with ALC SA's ALC level relative to the peak
    /// (`sa_dsp::level::sa_level_alc`); dBFS: `db`, with ALC `db − peak_db`.
    #[inline]
    pub fn level(&self, db: f32, peak_db: f32, k: f32) -> f32 {
        match (k > 0.0, self.alc) {
            (true, true) => sa_dsp::level::sa_level_alc(db, peak_db),
            (true, false) => sa_dsp::level::sa_level(db, k),
            (false, true) => db - peak_db,
            (false, false) => db,
        }
    }

    /// Level at the top of the palette: `top_db`, with ALC 0 (relative to the column peak).
    #[inline]
    pub fn top(&self) -> f32 {
        if self.alc { 0.0 } else { self.top_db }
    }

    /// Level at the bottom of the palette (`top − range`).
    #[inline]
    pub fn bottom(&self) -> f32 {
        self.top() - self.range_db.max(0.1)
    }

    /// Normalized `t ∈ [0, 1]` of a displayed level ([`LevelMap::level`]).
    #[inline]
    pub fn normalize_level(&self, level: f32) -> f32 {
        let range = self.range_db.max(0.1);
        ((level - (self.top() - range)) / range).clamp(0.0, 1.0)
    }

    /// [`LevelMap::normalize`] on the scale `k` ([`LevelMap::level`]).
    #[inline]
    pub fn normalize_scaled(&self, db: f32, peak_db: f32, k: f32) -> f32 {
        self.normalize_level(self.level(db, peak_db, k))
    }

    /// LUT index for `t ∈ [0, 1]`.
    #[inline]
    pub fn lut_index(t: f32) -> usize {
        ((t.clamp(0.0, 1.0) * 255.0 + 0.5) as usize).min(LUT_SIZE - 1)
    }
}

/// An RGBA8 image.
#[derive(Debug, Clone, PartialEq)]
pub struct RgbaImage {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// `width × height × 4` bytes, row-major, top row first.
    pub pixels: Vec<u8>,
}

impl RgbaImage {
    /// Encode as an 8-bit RGBA PNG.
    pub fn write_png(&self, w: impl std::io::Write) -> Result<(), png::EncodingError> {
        let mut enc = png::Encoder::new(w, self.width as u32, self.height as u32);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut wr = enc.write_header()?;
        wr.write_image_data(&self.pixels)?;
        wr.finish()
    }

    /// Write a PNG file.
    pub fn save_png(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        let f = std::io::BufWriter::new(std::fs::File::create(path)?);
        self.write_png(f).map_err(std::io::Error::other)
    }
}

/// Render `cols × bins` column-major dB data (with per-column peaks) on the CPU: one pixel per
/// value, time left → right, frequency bottom → top (bin 0 at the bottom row). dBFS levels;
/// [`render_columns_scaled`] for SA's scale.
pub fn render_columns(
    data: &[f32],
    peaks: &[f32],
    bins: usize,
    map: &LevelMap,
    palette: Palette,
) -> RgbaImage {
    render_columns_scaled(data, peaks, bins, map, palette, 0.0)
}

/// [`render_columns`] on the level scale `scale_k` ([`LevelMap::level`]; `k ≤ 0`: dBFS, exactly
/// [`LevelMap::normalize`]).
pub fn render_columns_scaled(
    data: &[f32],
    peaks: &[f32],
    bins: usize,
    map: &LevelMap,
    palette: Palette,
    scale_k: f32,
) -> RgbaImage {
    let cols = peaks.len();
    assert_eq!(data.len(), cols * bins, "data size mismatch");
    let lut = palette.lut();
    let mut pixels = vec![0u8; cols * bins * 4];
    for c in 0..cols {
        let col = &data[c * bins..(c + 1) * bins];
        for (k, &db) in col.iter().enumerate() {
            let t = if scale_k > 0.0 {
                map.normalize_scaled(db, peaks[c], scale_k)
            } else {
                map.normalize(db, peaks[c])
            };
            let rgba = lut[LevelMap::lut_index(t)];
            let y = bins - 1 - k;
            let o = (y * cols + c) * 4;
            pixels[o..o + 4].copy_from_slice(&rgba);
        }
    }
    RgbaImage {
        width: cols,
        height: bins,
        pixels,
    }
}

/// Catmull-Rom weights of the taps −1, 0, 1, 2 at fraction `t` (as `cubic_weights` in the
/// shader).
pub fn cubic_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        0.5 * (-t3 + 2.0 * t2 - t),
        0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
        0.5 * (-3.0 * t3 + 4.0 * t2 + t),
        0.5 * (t3 - t2),
    ]
}

/// CPU reference of the shader's resampling of one axis: `values` (texel `i` covering
/// `[i, i+1)`) drawn on `n_out` pixels. Compressing (≥ 1 texel per pixel) or `interp` off:
/// the maximum of up to 8 samples under each pixel's footprint (maximum hold: a one-texel
/// line never disappears). Stretching with `interp`: Catmull-Rom through the 4 nearest
/// texels, clamped to the two middle ones (no overshoot).
pub fn display_resample(values: &[f32], n_out: usize, interp: bool) -> Vec<f32> {
    let n = values.len();
    if n == 0 || n_out == 0 {
        return Vec::new();
    }
    let foot = n as f32 / n_out as f32;
    let at = |i: f32| values[i.clamp(0.0, (n - 1) as f32) as usize];
    (0..n_out)
        .map(|p| {
            let u = (p as f32 + 0.5) * foot;
            if interp && foot < 1.0 {
                let x = u - 0.5;
                let i0 = x.floor();
                let w = cubic_weights(x - i0);
                let taps = [at(i0 - 1.0), at(i0), at(i0 + 1.0), at(i0 + 2.0)];
                let v: f32 = taps.iter().zip(w).map(|(a, b)| a * b).sum();
                v.clamp(taps[1].min(taps[2]), taps[1].max(taps[2]))
            } else {
                let m = foot.ceil().clamp(1.0, 8.0) as usize;
                (0..m)
                    .map(|j| at((u - 0.5 * foot + (j as f32 + 0.5) * foot / m as f32).floor()))
                    .fold(f32::NEG_INFINITY, f32::max)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_and_index() {
        let m = LevelMap::default();
        assert_eq!(m.normalize(0.0, -10.0), 1.0);
        assert_eq!(m.normalize(-50.0, -10.0), 0.0);
        assert_eq!(m.normalize(-25.0, -10.0), 0.5);
        assert_eq!(m.normalize(-80.0, 0.0), 0.0);
        assert_eq!(m.normalize(5.0, 0.0), 1.0);
        let alc = LevelMap { alc: true, ..m };
        assert_eq!(alc.normalize(-10.0, -10.0), 1.0);
        assert_eq!(alc.normalize(-35.0, -10.0), 0.5);
        assert_eq!(LevelMap::lut_index(0.0), 0);
        assert_eq!(LevelMap::lut_index(1.0), 255);
        assert_eq!(LevelMap::lut_index(0.5), 128);
        assert_eq!(LevelMap::lut_index(f32::NAN), 0);
    }

    #[test]
    fn luts() {
        let sa = Palette::Sa.lut();
        assert_eq!(sa[0], [0, 0, 40, 255]);
        assert_eq!(sa[255], [255, 0, 0, 255]);
        // Cyan in the middle range, yellow above it.
        let c = sa[(0.55 * 255.0f64).round() as usize];
        assert!(c[0] < 10 && c[1] > 200 && c[2] > 240, "{c:?}");
        let g = Palette::Grayscale.lut();
        assert_eq!((g[0], g[255]), ([0, 0, 0, 255], [255, 255, 255, 255]));
        // Viridis: dark purple → yellow; inferno: black → pale yellow.
        let v = Palette::Viridis.lut();
        assert!(v[0][2] > v[0][1] && v[255][0] > 230 && v[255][1] > 200);
        let i = Palette::Inferno.lut();
        assert!(i[0].iter().take(3).all(|&x| x < 10) && i[255][0] > 240);
        assert_eq!(all_luts().len(), Palette::ALL.len() * 256 * 4);
        let g = Palette::Green.lut();
        assert_eq!(g[0], [0, 0, 0, 255]);
        assert!(g[150][1] > 120 && g[150][0] < 40);
        assert_eq!(Palette::parse("green"), Some(Palette::Green));
        assert_ne!(BACKGROUND, sa[0]);
        assert_eq!(Palette::parse("Gray"), Some(Palette::Grayscale));
        assert_eq!(Palette::parse("x"), None);
        for (k, p) in Palette::ALL.iter().enumerate() {
            assert_eq!(p.index(), k);
        }
    }

    /// S-9: Bipolar is blue below the middle, red above, a dark neutral (not the background)
    /// at the middle; lightness is symmetric about the middle and rises monotonically away
    /// from it on each side, by equal steps (CIELAB L* linear in the distance).
    #[test]
    fn bipolar_lut() {
        let lut = Palette::Bipolar.lut();
        let l = |i: usize| srgb8_lightness(lut[i]);
        // Endpoints: light blue / light red at the end lightness.
        let (b, r) = (lut[0], lut[255]);
        assert!(b[2] > 240 && b[2] > b[0] + 100 && b[2] > b[1] + 60, "{b:?}");
        assert!(
            r[0] > 240 && r[0] > r[2] + 100 && r[0] > r[1] + 100,
            "{r:?}"
        );
        assert!((l(0) - BIPOLAR_L_END).abs() < 1.0, "{}", l(0));
        assert!((l(255) - BIPOLAR_L_END).abs() < 1.0, "{}", l(255));
        // Middle: near-neutral dark grey, not the black of "no data".
        for i in [127, 128] {
            let c = lut[i];
            assert!(l(i) < BIPOLAR_L_MID + 1.0, "{i}: {}", l(i));
            assert!(c.iter().take(3).all(|&v| (15..=40).contains(&v)), "{c:?}");
            assert_ne!(c, BACKGROUND);
        }
        // Blue half blue, red half red.
        for (i, c) in lut.iter().enumerate().take(120) {
            assert!(c[2] > c[0], "{i}: {c:?}");
        }
        for (i, c) in lut.iter().enumerate().skip(136) {
            assert!(c[0] > c[2], "{i}: {c:?}");
        }
        // Lightness: symmetric about the middle (entries i and 255 − i are equally far from
        // it), monotonic away from it, linear in the distance (within 8-bit rounding).
        for i in 0..128 {
            let (lb, lr) = (l(i), l(255 - i));
            assert!((lb - lr).abs() < 1.0, "{i}: {lb:.2} vs {lr:.2}");
            let u = (255 - 2 * i) as f64 / 255.0;
            let want = BIPOLAR_L_MID + (BIPOLAR_L_END - BIPOLAR_L_MID) * u;
            assert!((lb - want).abs() < 1.0, "{i}: L* {lb:.2}, want {want:.2}");
            if i > 0 {
                assert!(l(i) <= l(i - 1) + 0.3, "blue side brightens towards {i}");
                assert!(l(255 - i) <= l(256 - i) + 0.3, "red side at {}", 255 - i);
            }
        }
        assert_eq!(Palette::parse("bipolar"), Some(Palette::Bipolar));
        assert_eq!(Palette::parse("Bipolar (blue-red)"), Some(Palette::Bipolar));
        assert_eq!(
            Palette::parse(Palette::Bipolar.name()),
            Some(Palette::Bipolar)
        );
        // CPU renderer on a signed range: 0 lands at the neutral middle, ±m at the ends.
        let m = LevelMap {
            top_db: 5.0,
            range_db: 10.0,
            alc: false,
        };
        let img = render_columns(&[-5.0, 0.0, 5.0], &[5.0], 3, &m, Palette::Bipolar);
        let px = |y: usize| [0, 1, 2, 3].map(|k| img.pixels[y * 4 + k]);
        assert_eq!((px(2), px(1), px(0)), (lut[0], lut[128], lut[255]));
    }

    /// The LUTs are built once and cached: repeated calls return the same table, equal to a
    /// fresh build.
    #[test]
    fn luts_are_cached() {
        for p in Palette::ALL {
            assert!(std::ptr::eq(p.lut_ref(), p.lut_ref()), "{p:?}");
            assert_eq!(*p.lut_ref(), p.build_lut(), "{p:?}");
            assert_eq!(p.lut(), p.build_lut(), "{p:?}");
        }
    }

    /// S-9: the symmetric colour range of a signed source, the unsigned one unchanged, and the
    /// mirrored drag of one handle.
    #[test]
    fn bipolar_levels_and_drag() {
        assert!(is_signed((-3.0, 1.0)) && is_signed((2.0, -0.5)));
        assert!(!is_signed((0.0, 4.0)) && !is_signed((1415.0, 1585.0)));
        assert!(!is_signed((-4.0, -1.0)));
        assert_eq!(bipolar_levels((-30.0, 85.0), true), (-85.0, 85.0));
        assert_eq!(bipolar_levels((-90.0, 85.0), true), (-90.0, 90.0));
        assert_eq!(bipolar_levels((1415.0, 1585.0), false), (1415.0, 1585.0));
        assert_eq!(bipolar_levels((0.0, 0.0), true), (0.0, 0.0));
        // Top dragged up: Bottom mirrors it about zero; Bottom dragged: Top mirrors.
        use LevelHandle::{Both, Bottom, Top};
        assert_eq!(
            bipolar_drag((-10.0, 10.0), Top, (-10.0, 14.0)),
            (-14.0, 14.0)
        );
        assert_eq!(
            bipolar_drag((-10.0, 10.0), Bottom, (-6.0, 10.0)),
            (-6.0, 6.0)
        );
        // About the centre at the press on an unsigned range.
        assert_eq!(
            bipolar_drag((100.0, 200.0), Top, (100.0, 220.0)),
            (80.0, 220.0)
        );
        // A handle dragged past the centre keeps a tiny positive range.
        let (b, t) = bipolar_drag((-10.0, 10.0), Top, (-10.0, -3.0));
        assert!(t > b && t > 0.0 && t < 1e-3, "{b} {t}");
        // Both: a shift, unchanged.
        assert_eq!(
            bipolar_drag((-10.0, 10.0), Both, (-7.0, 13.0)),
            (-7.0, 13.0)
        );
        // Every frame of a drag is a function of the press only: Top +0.5 per frame from
        // (−10, 10) stays symmetric whatever the previous frame was.
        for k in 0..=12 {
            let t = 10.0 + 0.5 * k as f32;
            assert_eq!(
                bipolar_drag((-10.0, 10.0), Top, (-10.0, t)),
                (-t, t),
                "frame {k}"
            );
        }
    }

    #[test]
    fn cpu_render_orientation() {
        // 2 columns × 3 bins: column 0 has a peak at bin 2 (top row).
        let data = [-100.0, -100.0, 0.0, -100.0, 0.0, -100.0];
        let peaks = [0.0, 0.0];
        let img = render_columns(&data, &peaks, 3, &LevelMap::default(), Palette::Grayscale);
        assert_eq!((img.width, img.height), (2, 3));
        let px = |x: usize, y: usize| img.pixels[(y * 2 + x) * 4];
        assert_eq!(px(0, 0), 255); // bin 2 of column 0 at the top
        assert_eq!(px(0, 2), 0);
        assert_eq!(px(1, 1), 255);
        let mut png = Vec::new();
        img.write_png(&mut png).unwrap();
        assert_eq!(&png[1..4], b"PNG");
    }

    /// SA scale: silence is the bottom colour, Top the last; ALC is relative to the peak.
    #[test]
    fn sa_scale_mapping() {
        let k = 16384.0;
        let m = LevelMap {
            top_db: 80.0,
            range_db: 60.0,
            alc: false,
        };
        assert_eq!(m.normalize_scaled(-300.0, 0.0, k), 0.0);
        // 0 dBFS (rect window) = 84.3 dB > Top → 1; −30 dBFS ≈ 54.3 dB → (54.3 − 20)/60.
        assert_eq!(m.normalize_scaled(0.0, 0.0, k), 1.0);
        let t = m.normalize_scaled(-30.0, 0.0, k);
        assert!((t - (54.29 - 20.0) / 60.0).abs() < 1e-3, "{t}");
        let alc = LevelMap { alc: true, ..m };
        assert_eq!(alc.top(), 0.0);
        assert_eq!(alc.normalize_scaled(-10.0, -10.0, k), 1.0);
        assert!((alc.normalize_scaled(-40.0, -10.0, k) - 0.5).abs() < 0.01);
        // k ≤ 0: exactly the dBFS mapping.
        for db in [-90.0f32, -40.0, -3.0] {
            assert_eq!(m.normalize_scaled(db, -5.0, 0.0), m.normalize(db, -5.0));
            assert_eq!(alc.normalize_scaled(db, -5.0, 0.0), alc.normalize(db, -5.0));
        }
        let a = render_columns_scaled(&[-300.0, 0.0], &[0.0], 2, &m, Palette::Grayscale, k);
        assert_eq!((a.pixels[0], a.pixels[4]), (255, 0));
    }

    /// Issue #1: stretching is smooth (no blocks) without overshoot; compressing keeps the
    /// maximum (a one-bin line survives any compression).
    #[test]
    fn display_resample_stretch_and_compress() {
        // 4 texels stretched to 40 pixels.
        let v = [0.0f32, 10.0, 40.0, 10.0];
        let nearest = display_resample(&v, 40, false);
        let smooth = display_resample(&v, 40, true);
        // Nearest: blocks of 10 equal pixels.
        assert!(nearest[..10].iter().all(|&x| x == 0.0));
        let steps = |s: &[f32]| s.windows(2).filter(|w| w[0] != w[1]).count();
        assert_eq!(steps(&nearest), 3);
        assert!(steps(&smooth) > 20, "smooth: {smooth:?}");
        // Largest jump between neighbouring pixels: 30 dB nearest, a few dB bicubic.
        let jump = |s: &[f32]| {
            s.windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0, f32::max)
        };
        assert!(jump(&smooth) < 6.0, "{}", jump(&smooth));
        // Texel centres are exact (pixel 25 is at u = 2.55: near the centre of texel 2); no
        // value outside the data's range.
        assert!(smooth[25] > 39.0, "{}", smooth[25]);
        assert!(smooth.iter().all(|&x| (0.0..=40.0).contains(&x)));
        // Compressing 80 texels to 10 pixels (the LOD tiles keep the footprint ≤ 8 texels per
        // pixel): the one-texel line keeps its level.
        let mut w = vec![-90.0f32; 80];
        w[37] = -20.0;
        for interp in [false, true] {
            let c = display_resample(&w, 10, interp);
            assert_eq!(c[4], -20.0, "interp {interp}");
            assert!(c.iter().enumerate().all(|(i, &x)| i == 4 || x == -90.0));
        }
        // Mild compression (1.5 texels per pixel): max hold of the covered texels.
        let c = display_resample(&[1.0, 5.0, 2.0], 2, true);
        assert_eq!(c, vec![5.0, 5.0]);
        assert!(display_resample(&[], 5, true).is_empty());
        // Catmull-Rom weights sum to 1.
        for t in [0.0f32, 0.3, 0.5, 0.99] {
            assert!((cubic_weights(t).iter().sum::<f32>() - 1.0).abs() < 1e-6);
        }
    }
}
