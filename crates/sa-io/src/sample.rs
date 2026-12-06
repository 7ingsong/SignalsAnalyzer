//! Sample encodings shared by the WAV and RAW readers and writers.

/// Byte order of multi-byte samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Endianness {
    /// Little-endian (WAV, most SDR software).
    #[default]
    Little,
    /// Big-endian.
    Big,
}

/// Encoding of a single sample value.
///
/// Integers are normalized to `[-1, 1)` by dividing by `2^(bits-1)`; unsigned types are offset
/// binary (`U8`: `(x - 128) / 128`, `U16`: `(x - 32768) / 32768`, `U32`: `(x - 2^31) / 2^31`);
/// floats are passed through unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampleType {
    /// Unsigned 8-bit (offset binary, as in 8-bit WAV and rtl_sdr `.cu8`).
    U8,
    /// Signed 8-bit.
    I8,
    /// Signed 16-bit.
    I16,
    /// Unsigned 16-bit (offset binary, SigMF `ru16` / `cu16`).
    U16,
    /// Signed 24-bit packed in 3 bytes.
    I24,
    /// Signed 32-bit.
    I32,
    /// Unsigned 32-bit (offset binary, SigMF `ru32` / `cu32`).
    U32,
    /// IEEE 754 single precision.
    F32,
    /// IEEE 754 double precision.
    F64,
}

impl SampleType {
    /// All sample types, for UI pickers.
    pub const ALL: [SampleType; 9] = [
        SampleType::U8,
        SampleType::I8,
        SampleType::I16,
        SampleType::U16,
        SampleType::I24,
        SampleType::I32,
        SampleType::U32,
        SampleType::F32,
        SampleType::F64,
    ];

    /// Size of one sample in bytes.
    pub fn bytes(self) -> usize {
        match self {
            SampleType::U8 | SampleType::I8 => 1,
            SampleType::I16 | SampleType::U16 => 2,
            SampleType::I24 => 3,
            SampleType::I32 | SampleType::U32 | SampleType::F32 => 4,
            SampleType::F64 => 8,
        }
    }

    /// Short name (`"u8"`, `"i16"`, `"f32"`, ...), also accepted by [`SampleType::parse`].
    pub fn name(self) -> &'static str {
        match self {
            SampleType::U8 => "u8",
            SampleType::I8 => "i8",
            SampleType::I16 => "i16",
            SampleType::U16 => "u16",
            SampleType::I24 => "i24",
            SampleType::I32 => "i32",
            SampleType::U32 => "u32",
            SampleType::F32 => "f32",
            SampleType::F64 => "f64",
        }
    }

    /// Parse a short name (case-insensitive).
    pub fn parse(s: &str) -> Option<SampleType> {
        let s = s.to_ascii_lowercase();
        SampleType::ALL.into_iter().find(|t| t.name() == s)
    }

    /// `true` for floating-point types.
    pub fn is_float(self) -> bool {
        matches!(self, SampleType::F32 | SampleType::F64)
    }

    /// Decoder for this type and byte order. The returned function expects a slice of exactly
    /// [`SampleType::bytes`] bytes (longer slices use only the first bytes).
    pub(crate) fn decoder(self, endian: Endianness) -> fn(&[u8]) -> f32 {
        use Endianness::*;
        match (self, endian) {
            (SampleType::U8, _) => |b| (f32::from(b[0]) - 128.0) / 128.0,
            (SampleType::I8, _) => |b| f32::from(b[0] as i8) / 128.0,
            (SampleType::I16, Little) => |b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0,
            (SampleType::I16, Big) => |b| f32::from(i16::from_be_bytes([b[0], b[1]])) / 32768.0,
            (SampleType::U16, Little) => {
                |b| (f32::from(u16::from_le_bytes([b[0], b[1]])) - 32768.0) / 32768.0
            }
            (SampleType::U16, Big) => {
                |b| (f32::from(u16::from_be_bytes([b[0], b[1]])) - 32768.0) / 32768.0
            }
            (SampleType::U32, Little) => |b| {
                ((f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])) - 2_147_483_648.0)
                    / 2_147_483_648.0) as f32
            },
            (SampleType::U32, Big) => |b| {
                ((f64::from(u32::from_be_bytes([b[0], b[1], b[2], b[3]])) - 2_147_483_648.0)
                    / 2_147_483_648.0) as f32
            },
            (SampleType::I24, Little) => {
                |b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8_388_608.0
            }
            (SampleType::I24, Big) => {
                |b| (i32::from_be_bytes([b[0], b[1], b[2], 0]) >> 8) as f32 / 8_388_608.0
            }
            (SampleType::I32, Little) => |b| {
                (f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])) / 2_147_483_648.0) as f32
            },
            (SampleType::I32, Big) => |b| {
                (f64::from(i32::from_be_bytes([b[0], b[1], b[2], b[3]])) / 2_147_483_648.0) as f32
            },
            (SampleType::F32, Little) => |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            (SampleType::F32, Big) => |b| f32::from_be_bytes([b[0], b[1], b[2], b[3]]),
            (SampleType::F64, Little) => {
                |b| f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32
            }
            (SampleType::F64, Big) => {
                |b| f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32
            }
        }
    }

    /// Encode a normalized value (clamped to the integer range for integer types).
    pub(crate) fn encode(self, v: f32, endian: Endianness, out: &mut Vec<u8>) {
        fn q(v: f32, scale: f64, min: f64, max: f64) -> f64 {
            let x = f64::from(v) * scale;
            if x.is_nan() {
                0.0
            } else {
                x.round().clamp(min, max)
            }
        }
        let le = endian == Endianness::Little;
        match self {
            SampleType::U8 => out.push((q(v, 128.0, -128.0, 127.0) + 128.0) as u8),
            SampleType::I8 => out.push(q(v, 128.0, -128.0, 127.0) as i8 as u8),
            SampleType::I16 => {
                let x = q(v, 32768.0, -32768.0, 32767.0) as i16;
                out.extend_from_slice(&if le { x.to_le_bytes() } else { x.to_be_bytes() });
            }
            SampleType::U16 => {
                let x = (q(v, 32768.0, -32768.0, 32767.0) + 32768.0) as u16;
                out.extend_from_slice(&if le { x.to_le_bytes() } else { x.to_be_bytes() });
            }
            SampleType::U32 => {
                let x = (q(v, 2_147_483_648.0, -2_147_483_648.0, 2_147_483_647.0) + 2_147_483_648.0)
                    as u32;
                out.extend_from_slice(&if le { x.to_le_bytes() } else { x.to_be_bytes() });
            }
            SampleType::I24 => {
                let x = q(v, 8_388_608.0, -8_388_608.0, 8_388_607.0) as i32;
                let b = x.to_le_bytes();
                if le {
                    out.extend_from_slice(&b[..3]);
                } else {
                    out.extend_from_slice(&[b[2], b[1], b[0]]);
                }
            }
            SampleType::I32 => {
                let x = q(v, 2_147_483_648.0, -2_147_483_648.0, 2_147_483_647.0) as i32;
                out.extend_from_slice(&if le { x.to_le_bytes() } else { x.to_be_bytes() });
            }
            SampleType::F32 => {
                out.extend_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() })
            }
            SampleType::F64 => {
                let x = f64::from(v);
                out.extend_from_slice(&if le { x.to_le_bytes() } else { x.to_be_bytes() });
            }
        }
    }
}

impl std::fmt::Display for SampleType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_known_values() {
        let d = SampleType::U8.decoder(Endianness::Little);
        assert_eq!(d(&[128]), 0.0);
        assert_eq!(d(&[0]), -1.0);
        let d = SampleType::I16.decoder(Endianness::Big);
        assert_eq!(d(&[0x80, 0x00]), -1.0);
        assert_eq!(d(&[0x40, 0x00]), 0.5);
        let d = SampleType::I24.decoder(Endianness::Little);
        assert_eq!(d(&[0x00, 0x00, 0xC0]), -0.5);
        let d = SampleType::I24.decoder(Endianness::Big);
        assert_eq!(d(&[0x40, 0x00, 0x00]), 0.5);
        let d = SampleType::I32.decoder(Endianness::Little);
        assert_eq!(d(&[0, 0, 0, 0x80]), -1.0);
        let d = SampleType::U16.decoder(Endianness::Little);
        assert_eq!(d(&[0x00, 0x80]), 0.0);
        assert_eq!(d(&[0x00, 0x00]), -1.0);
        assert_eq!(d(&[0x00, 0xC0]), 0.5);
        let d = SampleType::U16.decoder(Endianness::Big);
        assert_eq!(d(&[0xC0, 0x00]), 0.5);
        let d = SampleType::U32.decoder(Endianness::Little);
        assert_eq!(d(&[0, 0, 0, 0x80]), 0.0);
        assert_eq!(d(&[0, 0, 0, 0]), -1.0);
        let d = SampleType::U32.decoder(Endianness::Big);
        assert_eq!(d(&[0x40, 0, 0, 0]), -0.5);
    }

    #[test]
    fn encode_decode_round_trip() {
        for t in SampleType::ALL {
            for e in [Endianness::Little, Endianness::Big] {
                for v in [-1.0f32, -0.25, 0.0, 0.5, 0.75] {
                    let mut buf = Vec::new();
                    t.encode(v, e, &mut buf);
                    assert_eq!(buf.len(), t.bytes());
                    let back = t.decoder(e)(&buf);
                    assert!((back - v).abs() <= 1.0 / 127.0, "{t} {e:?} {v} -> {back}");
                }
            }
        }
    }

    #[test]
    fn encode_clamps() {
        let mut buf = Vec::new();
        SampleType::I16.encode(2.0, Endianness::Little, &mut buf);
        assert_eq!(i16::from_le_bytes([buf[0], buf[1]]), i16::MAX);
    }

    #[test]
    fn parse_names() {
        assert_eq!(SampleType::parse("F32"), Some(SampleType::F32));
        assert_eq!(SampleType::parse("x"), None);
    }
}
