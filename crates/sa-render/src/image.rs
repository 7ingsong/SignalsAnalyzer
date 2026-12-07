//! Image export of window contents (E-4): cropping a screenshot and writing PNG or a one-page
//! PDF.
//!
//! The PDF needs no extra dependency: the image is encoded as an RGB PNG with the `png`
//! crate and its IDAT stream (zlib data of PNG-filtered rows) is embedded as a `/FlateDecode`
//! image XObject with `/Predictor 15` — the PDF form of exactly that data (ISO 32000-1,
//! 7.4.4.4), so it is stored once, losslessly and compressed.

use std::io::Write;
use std::path::Path;

use crate::RgbaImage;

/// Output format of [`RgbaImage::save_as`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    /// 8-bit RGBA PNG.
    Png,
    /// One-page PDF with the image at `dpi`.
    Pdf,
}

impl ImageFormat {
    /// Format from a file extension (`pdf` → PDF, anything else PNG).
    pub fn from_path(path: &Path) -> ImageFormat {
        match path.extension().and_then(|e| e.to_str()) {
            Some(e) if e.eq_ignore_ascii_case("pdf") => ImageFormat::Pdf,
            _ => ImageFormat::Png,
        }
    }
}

impl RgbaImage {
    /// The part `x, y, w, h` (pixels) of the image, clipped to it (may be empty).
    pub fn crop(&self, x: usize, y: usize, w: usize, h: usize) -> RgbaImage {
        let x0 = x.min(self.width);
        let y0 = y.min(self.height);
        let x1 = x.saturating_add(w).min(self.width);
        let y1 = y.saturating_add(h).min(self.height);
        let (cw, ch) = (x1 - x0, y1 - y0);
        let mut pixels = Vec::with_capacity(cw * ch * 4);
        for row in y0..y1 {
            let o = (row * self.width + x0) * 4;
            pixels.extend_from_slice(&self.pixels[o..o + cw * 4]);
        }
        RgbaImage {
            width: cw,
            height: ch,
            pixels,
        }
    }

    /// `true` if every pixel is the same (e.g. a blank capture).
    pub fn is_uniform(&self) -> bool {
        self.pixels
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| p == &self.pixels[..4.min(self.pixels.len())])
    }

    /// Encode as a one-page PDF, the page as large as the image at `dpi` pixels per inch.
    pub fn write_pdf(&self, mut w: impl Write, dpi: f64) -> std::io::Result<()> {
        if self.width == 0 || self.height == 0 {
            return Err(std::io::Error::other("empty image"));
        }
        let idat = self.rgb_idat().map_err(std::io::Error::other)?;
        let scale = 72.0 / if dpi > 0.0 { dpi } else { 72.0 };
        let (pw, ph) = (self.width as f64 * scale, self.height as f64 * scale);
        let mut out: Vec<u8> = Vec::with_capacity(idat.len() + 1024);
        let mut offsets = Vec::new();
        out.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");
        let mut obj = |out: &mut Vec<u8>, body: &[u8]| {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
            out.extend_from_slice(body);
            out.extend_from_slice(b"\nendobj\n");
        };
        obj(&mut out, b"<< /Type /Catalog /Pages 2 0 R >>");
        obj(&mut out, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
        obj(
            &mut out,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.3} {ph:.3}] /Resources \
                 << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>"
            )
            .as_bytes(),
        );
        let mut img = format!(
            "<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB \
             /BitsPerComponent 8 /Filter /FlateDecode /DecodeParms << /Predictor 15 /Colors 3 \
             /BitsPerComponent 8 /Columns {w} >> /Length {n} >>\nstream\n",
            w = self.width,
            h = self.height,
            n = idat.len()
        )
        .into_bytes();
        img.extend_from_slice(&idat);
        img.extend_from_slice(b"\nendstream");
        obj(&mut out, &img);
        let content = format!("q {pw:.3} 0 0 {ph:.3} 0 0 cm /Im0 Do Q");
        obj(
            &mut out,
            format!(
                "<< /Length {} >>\nstream\n{content}\nendstream",
                content.len()
            )
            .as_bytes(),
        );
        let xref = out.len();
        out.extend_from_slice(format!("xref\n0 {}\n", offsets.len() + 1).as_bytes());
        out.extend_from_slice(b"0000000000 65535 f \n");
        for o in &offsets {
            out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                offsets.len() + 1
            )
            .as_bytes(),
        );
        w.write_all(&out)
    }

    /// Write a PNG or PDF file (`dpi` for the PDF page size).
    pub fn save_as(
        &self,
        path: impl AsRef<Path>,
        format: ImageFormat,
        dpi: f64,
    ) -> std::io::Result<()> {
        match format {
            ImageFormat::Png => self.save_png(path),
            ImageFormat::Pdf => {
                let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
                self.write_pdf(&mut f, dpi)?;
                f.flush()
            }
        }
    }

    /// Concatenated IDAT data of the image as an 8-bit RGB PNG (alpha dropped).
    fn rgb_idat(&self) -> Result<Vec<u8>, png::EncodingError> {
        let rgb: Vec<u8> = self
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let mut buf = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut buf, self.width as u32, self.height as u32);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            let mut wr = enc.write_header()?;
            wr.write_image_data(&rgb)?;
            wr.finish()?;
        }
        // Chunks after the 8-byte signature: length, type, data, CRC.
        let mut idat = Vec::new();
        let mut i = 8;
        while i + 8 <= buf.len() {
            let len = u32::from_be_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]) as usize;
            let kind = &buf[i + 4..i + 8];
            let data = &buf[i + 8..(i + 8 + len).min(buf.len())];
            if kind == b"IDAT" {
                idat.extend_from_slice(data);
            }
            i += 12 + len;
        }
        Ok(idat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(w: usize, h: usize) -> RgbaImage {
        let mut pixels = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                pixels.extend_from_slice(&[
                    (x * 7) as u8,
                    (y * 3) as u8,
                    ((x + y) % 256) as u8,
                    255,
                ]);
            }
        }
        RgbaImage {
            width: w,
            height: h,
            pixels,
        }
    }

    #[test]
    fn crop_is_clipped_and_keeps_pixels() {
        let img = gradient(40, 30);
        let c = img.crop(10, 5, 20, 10);
        assert_eq!((c.width, c.height), (20, 10));
        assert_eq!(
            &c.pixels[..4],
            &img.pixels[(5 * 40 + 10) * 4..(5 * 40 + 10) * 4 + 4]
        );
        let c = img.crop(30, 25, 100, 100);
        assert_eq!((c.width, c.height), (10, 5));
        let c = img.crop(50, 50, 10, 10);
        assert_eq!((c.width, c.height, c.pixels.len()), (0, 0, 0));
        assert!(!img.is_uniform());
        assert!(img.crop(0, 0, 1, 1).is_uniform());
    }

    #[test]
    fn png_has_the_size_of_the_crop() {
        let c = gradient(64, 48).crop(4, 4, 33, 21);
        let mut buf = Vec::new();
        c.write_png(&mut buf).unwrap();
        let dec = png::Decoder::new(std::io::Cursor::new(buf));
        let mut r = dec.read_info().unwrap();
        let mut px = vec![0; r.output_buffer_size().unwrap()];
        let info = r.next_frame(&mut px).unwrap();
        assert_eq!((info.width, info.height), (33, 21));
        assert_eq!(&px[..info.buffer_size()], &c.pixels[..]);
    }

    /// Reverse the PNG row filters (PDF `/Predictor 15`) of `rows` rows of `bpr` bytes.
    fn unfilter(data: &[u8], bpr: usize, bpp: usize) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        for (r, row) in data.chunks_exact(bpr + 1).enumerate() {
            let (ft, row) = (row[0], &row[1..]);
            let start = out.len();
            for i in 0..bpr {
                let a = if i >= bpp { out[start + i - bpp] } else { 0 };
                let b = if r > 0 { out[start + i - bpr] } else { 0 };
                let c = if r > 0 && i >= bpp {
                    out[start + i - bpr - bpp]
                } else {
                    0
                };
                let pred = match ft {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
                    4 => {
                        let p = i16::from(a) + i16::from(b) - i16::from(c);
                        let (pa, pb, pc) = (
                            (p - i16::from(a)).abs(),
                            (p - i16::from(b)).abs(),
                            (p - i16::from(c)).abs(),
                        );
                        if pa <= pb && pa <= pc {
                            a
                        } else if pb <= pc {
                            b
                        } else {
                            c
                        }
                    }
                    f => panic!("filter {f}"),
                };
                out.push(row[i].wrapping_add(pred));
            }
        }
        out
    }

    #[test]
    fn pdf_image_round_trip() {
        // Noise-like content makes the encoder use several filter types.
        let (w, h) = (37, 23);
        let mut img = gradient(w, h);
        let mut x = 12345u32;
        for p in img.pixels.as_chunks_mut::<4>().0.iter_mut().step_by(3) {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            p[0] = (x >> 16) as u8;
        }
        let mut buf = Vec::new();
        img.write_pdf(&mut buf, 72.0).unwrap();
        let find = |n: &[u8]| buf.windows(n.len()).position(|win| win == n).unwrap();
        let s = find(b"stream\n") + 7;
        let len_at = find(b"/Length ") + 8;
        let len: usize = String::from_utf8_lossy(&buf[len_at..s])
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&buf[s..s + len]).unwrap();
        assert_eq!(raw.len(), h * (1 + 3 * w));
        let rgb = unfilter(&raw, 3 * w, 3);
        let want: Vec<u8> = img
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        assert_eq!(rgb, want);
    }

    #[test]
    fn pdf_structure_is_valid() {
        let img = gradient(50, 20);
        let mut buf = Vec::new();
        img.write_pdf(&mut buf, 144.0).unwrap();
        assert!(buf.starts_with(b"%PDF-1.4"));
        assert!(buf.ends_with(b"%%EOF\n"));
        let text = String::from_utf8_lossy(&buf);
        assert!(text.contains("/Width 50 /Height 20"));
        // 50 × 20 px at 144 dpi = 25 × 10 pt.
        assert!(text.contains("/MediaBox [0 0 25.000 10.000]"));
        drop(text);
        // Every xref offset points at its object (byte offsets: the image data is binary).
        let find = |n: &[u8]| buf.windows(n.len()).position(|w| w == n);
        let rfind = |n: &[u8]| buf.windows(n.len()).rposition(|w| w == n);
        let ascii = |a: usize, b: usize| String::from_utf8(buf[a..b].to_vec()).unwrap();
        let x = rfind(b"startxref\n").unwrap() + 10;
        let xref: usize = ascii(x, buf.len()).lines().next().unwrap().parse().unwrap();
        let table = ascii(xref, x);
        assert!(table.starts_with("xref\n0 6\n"), "{table}");
        for (k, line) in table.lines().skip(3).take(5).enumerate() {
            let off: usize = line[..10].parse().unwrap();
            assert!(
                buf[off..].starts_with(format!("{} 0 obj", k + 1).as_bytes()),
                "object {}",
                k + 1
            );
        }
        // The image stream is as long as declared.
        let s = find(b"stream\n").unwrap() + 7;
        let len_at = find(b"/Length ").unwrap() + 8;
        let len: usize = ascii(len_at, s)
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(&buf[s + len..s + len + 10], b"\nendstream");
        assert!(img.crop(0, 0, 0, 0).write_pdf(Vec::new(), 72.0).is_err());
        assert_eq!(
            ImageFormat::from_path(Path::new("a/b.PDF")),
            ImageFormat::Pdf
        );
        assert_eq!(ImageFormat::from_path(Path::new("a/b")), ImageFormat::Png);
    }
}

/// Tester (MSRV 1.95 rewrite of `is_uniform` with `as_chunks`): buffers shorter than one
/// pixel do not panic, and the comparison covers every whole pixel.
#[cfg(test)]
mod uniform_edge_tests {
    use super::*;

    fn img(pixels: Vec<u8>) -> RgbaImage {
        RgbaImage {
            width: pixels.len() / 4,
            height: 1,
            pixels,
        }
    }

    #[test]
    fn short_buffers_do_not_panic() {
        for n in 0..4u8 {
            let i = img((1..=n).collect());
            // No whole pixel: nothing differs, so the (empty) image is uniform.
            assert!(i.is_uniform(), "{n} bytes");
        }
        assert!(img(vec![]).is_uniform());
    }

    #[test]
    fn every_whole_pixel_is_compared() {
        assert!(img([1, 2, 3, 4].repeat(9)).is_uniform());
        for k in 0..9 {
            for c in 0..4 {
                let mut p = [1u8, 2, 3, 4].repeat(9);
                p[k * 4 + c] ^= 0x80;
                assert!(!img(p).is_uniform(), "pixel {k} channel {c}");
            }
        }
        // A trailing partial pixel (not a whole RGBA quad) is not compared.
        let mut p = [1u8, 2, 3, 4].repeat(3);
        p.extend([9, 9]);
        assert!(img(p).is_uniform());
    }
}
