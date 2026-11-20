//! dB → colour mapping shared by the GPU shader and the CPU renderer (S-3 Image, S-6 ALC,
//! S-8 palettes).
//!
//! The mapping is: `top = ALC ? column_peak : top_db`, `t = (dB − (top − range)) / range`
//! clamped to `[0, 1]`, LUT index `⌊t·255 + 0.5⌋`. The WGSL shader (`sonogram.wgsl`)
//! implements exactly the same formula on the same 256-entry LUTs, so `sa sonogram` PNGs
//! match the on-screen image.

use serde::{Deserialize, Serialize};

/// Number of LUT entries per palette.
pub const LUT_SIZE: usize = 256;

/// Colour of regions without data (before the start / after the end of the file, S-7):
/// a flat dark blue, distinct from the low end of every palette.
pub const BACKGROUND: [u8; 4] = [18, 26, 84, 255];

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
}

impl Palette {
    /// All palettes, in LUT-row order.
    pub const ALL: [Palette; 4] = [
        Palette::Sa,
        Palette::Grayscale,
        Palette::Viridis,
        Palette::Inferno,
    ];

    /// Row of this palette in [`all_luts`].
    pub fn index(self) -> usize {
        match self {
            Palette::Sa => 0,
            Palette::Grayscale => 1,
            Palette::Viridis => 2,
            Palette::Inferno => 3,
        }
    }

    /// English UI name.
    pub fn name(self) -> &'static str {
        match self {
            Palette::Sa => "SA",
            Palette::Grayscale => "Grayscale",
            Palette::Viridis => "Viridis",
            Palette::Inferno => "Inferno",
        }
    }

    /// Parse a CLI name (`sa`, `gray`/`grayscale`, `viridis`, `inferno`).
    pub fn parse(s: &str) -> Option<Palette> {
        Some(match s.to_ascii_lowercase().as_str() {
            "sa" => Palette::Sa,
            "gray" | "grey" | "grayscale" | "greyscale" => Palette::Grayscale,
            "viridis" => Palette::Viridis,
            "inferno" => Palette::Inferno,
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

    /// The 256-entry RGBA8 LUT of this palette.
    pub fn lut(self) -> [[u8; 4]; LUT_SIZE] {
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
/// value, time left → right, frequency bottom → top (bin 0 at the bottom row).
pub fn render_columns(
    data: &[f32],
    peaks: &[f32],
    bins: usize,
    map: &LevelMap,
    palette: Palette,
) -> RgbaImage {
    let cols = peaks.len();
    assert_eq!(data.len(), cols * bins, "data size mismatch");
    let lut = palette.lut();
    let mut pixels = vec![0u8; cols * bins * 4];
    for c in 0..cols {
        let col = &data[c * bins..(c + 1) * bins];
        for (k, &db) in col.iter().enumerate() {
            let rgba = lut[LevelMap::lut_index(map.normalize(db, peaks[c]))];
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
        assert_eq!(all_luts().len(), 4 * 256 * 4);
        assert_ne!(BACKGROUND, sa[0]);
        assert_eq!(Palette::parse("Gray"), Some(Palette::Grayscale));
        assert_eq!(Palette::parse("x"), None);
        for (k, p) in Palette::ALL.iter().enumerate() {
            assert_eq!(p.index(), k);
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
}
