//! Bit stream of the demodulators (P-21, E-3).
//!
//! Symbols are mapped to bits with the constellation's labels (Gray for PSK-2ⁿ and square
//! QAM, MSB first). **Differential** decoding (PSK only) maps the phase step
//! `(kₙ − kₙ₋₁) mod n` instead of the absolute index, which removes the carrier phase
//! ambiguity of the PLL (the first symbol has no reference and gives no bits); QAM is always
//! decoded absolutely.
//!
//! Output formats ([`BitFormat`]): `0`/`1` text, packed bytes (MSB first, the last byte
//! padded with zeros), HEX bytes separated by `x` (as SA's MFSK output, e.g. `A5x3Cx07`), or
//! one character per symbol from the code map `0–9A–V` (SA's default 32-symbol code map;
//! continued with `W–Z a–z + /` for QAM-64 by [`format_for`]). With differential decoding the code map shows
//! the phase steps. π/4-DQPSK maps the steps 1/3/5/7 × 45° to Gray dibits; "Swap I/Q"
//! ([`swap_iq`]) selects the other OQPSK lock state.

use serde::{Deserialize, Serialize};

use super::constellation::{Constellation, ConstellationKind};

/// Output format of the bit stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BitFormat {
    /// `0` / `1` characters.
    #[default]
    Bits,
    /// Packed bytes, MSB first.
    Bytes,
    /// HEX bytes separated by `x`.
    Hex,
    /// One character per symbol from [`CODE_MAP`].
    Symbols,
}

/// SA's default code map of 32 symbols.
pub const CODE_MAP: &[u8; 32] = b"0123456789ABCDEFGHIJKLMNOPQRSTUV";

/// Code map for up to 64 symbols (QAM-64): SA's 32-symbol map followed by `W–Z`, `a–z`, `+`,
/// `/`, so the first 32 codes are unchanged.
pub const CODE_MAP_64: &[u8; 64] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+/";

impl BitFormat {
    /// All formats.
    pub const ALL: [BitFormat; 4] = [
        BitFormat::Bits,
        BitFormat::Bytes,
        BitFormat::Hex,
        BitFormat::Symbols,
    ];

    /// UI / CLI name.
    pub fn name(self) -> &'static str {
        match self {
            BitFormat::Bits => "bin",
            BitFormat::Bytes => "bytes",
            BitFormat::Hex => "hex",
            BitFormat::Symbols => "symbols",
        }
    }

    /// UI label.
    pub fn label(self) -> &'static str {
        match self {
            BitFormat::Bits => "0/1",
            BitFormat::Bytes => "Bytes",
            BitFormat::Hex => "HEX (x)",
            BitFormat::Symbols => "Code map",
        }
    }

    /// Parse a [`BitFormat::name`].
    pub fn parse(s: &str) -> Option<BitFormat> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bin" | "bits" | "01" | "text" => Some(BitFormat::Bits),
            "bytes" | "binary" | "raw" => Some(BitFormat::Bytes),
            "hex" => Some(BitFormat::Hex),
            "symbols" | "codemap" | "code" => Some(BitFormat::Symbols),
            _ => None,
        }
    }
}

/// Symbol codes for the code-map output: the indices, or (`differential`, PSK and π/4-DQPSK)
/// the phase steps `(kₙ − kₙ₋₁) mod n` (the first symbol has no reference and is dropped).
pub fn symbol_codes(indices: &[u32], c: &Constellation, differential: bool) -> Vec<u32> {
    let n = c.order().max(1);
    if (differential && !c.kind().is_qam()) || c.kind() == ConstellationKind::Pi4Dqpsk {
        indices
            .windows(2)
            .map(|w| (w[1] + n - w[0] % n) % n)
            .collect()
    } else {
        indices.to_vec()
    }
}

/// OQPSK "Swap I/Q" (one of its lock states): the index of the point with I and Q
/// exchanged, `a ↦ j·ā`.
pub fn swap_iq(indices: &[u32], c: &Constellation) -> Vec<u32> {
    indices
        .iter()
        .map(|&i| {
            let a = c.point(i);
            c.decide(sa_core::Complex32::new(a.im, a.re))
        })
        .collect()
}

/// Bits (one `u8` 0/1 per bit) of the symbol `indices`. π/4-DQPSK is always differential:
/// the step `k ∈ {1, 3, 5, 7}` (×45°) gives the dibit `Gray((k − 1)/2)`.
pub fn symbol_bits(indices: &[u32], c: &Constellation, differential: bool) -> Vec<u8> {
    let b = c.bits_per_symbol();
    if b == 0 {
        return Vec::new();
    }
    let n = c.order();
    let mut out = Vec::with_capacity(indices.len() * b as usize);
    let mut push = |label: u32| {
        for k in (0..b).rev() {
            out.push(((label >> k) & 1) as u8);
        }
    };
    if c.kind() == ConstellationKind::Pi4Dqpsk {
        for d in symbol_codes(indices, c, true) {
            // Even steps are not π/4-DQPSK steps (decision errors): nearest odd step below.
            let q = (d.saturating_sub(1) / 2) % 4;
            push(q ^ (q >> 1));
        }
    } else if differential && !c.kind().is_qam() {
        for w in indices.windows(2) {
            let d = (w[1] + n - w[0] % n) % n;
            push(c.label(d));
        }
    } else {
        for &i in indices {
            push(c.label(i));
        }
    }
    out
}

/// Pack 0/1 bits into bytes, MSB first (the last byte zero-padded).
pub fn pack(bits: &[u8]) -> Vec<u8> {
    bits.chunks(8)
        .map(|ch| {
            ch.iter()
                .enumerate()
                .fold(0u8, |acc, (i, &b)| acc | ((b & 1) << (7 - i)))
        })
        .collect()
}

/// Format the bit stream (`indices` — the symbol codes, see [`symbol_codes`] — are used by
/// [`BitFormat::Symbols`]).
pub fn format(bits: &[u8], indices: &[u32], fmt: BitFormat) -> Vec<u8> {
    match fmt {
        BitFormat::Bits => bits.iter().map(|&b| b'0' + (b & 1)).collect(),
        BitFormat::Bytes => pack(bits),
        BitFormat::Hex => {
            let bytes = pack(bits);
            let mut s = String::with_capacity(bytes.len() * 3);
            for (i, b) in bytes.iter().enumerate() {
                if i > 0 {
                    s.push('x');
                }
                s.push_str(&format!("{b:02X}"));
            }
            s.into_bytes()
        }
        BitFormat::Symbols => code_map(indices, CODE_MAP),
    }
}

fn code_map(indices: &[u32], map: &[u8]) -> Vec<u8> {
    indices
        .iter()
        .map(|&i| map.get(i as usize).copied().unwrap_or(b'?'))
        .collect()
}

/// [`format`] for constellation `c`: the code map has 64 entries ([`CODE_MAP_64`]) when `c`
/// has more than 32 points (QAM-64), SA's 32 otherwise. Used by the UI and the CLI.
pub fn format_for(c: &Constellation, bits: &[u8], codes: &[u32], fmt: BitFormat) -> Vec<u8> {
    if fmt == BitFormat::Symbols && c.order() > 32 {
        code_map(codes, CODE_MAP_64)
    } else {
        format(bits, codes, fmt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phaseplane::constellation::ConstellationKind;

    #[test]
    fn gray_bits_and_formats() {
        let c = Constellation::new(ConstellationKind::Psk, 4);
        // Gray: 0→00, 1→01, 2→11, 3→10.
        assert_eq!(
            symbol_bits(&[0, 1, 2, 3], &c, false),
            vec![0, 0, 0, 1, 1, 1, 1, 0]
        );
        // Differential: steps 1, 1, 1 → 01 01 01.
        assert_eq!(symbol_bits(&[0, 1, 2, 3], &c, true), vec![0, 1, 0, 1, 0, 1]);
        // Rotation invariance of the differential bits.
        assert_eq!(
            symbol_bits(&[2, 3, 0, 1], &c, true),
            symbol_bits(&[0, 1, 2, 3], &c, true)
        );
        let bits = [1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0];
        assert_eq!(format(&bits, &[], BitFormat::Bits), b"1010010100111100");
        assert_eq!(format(&bits, &[], BitFormat::Bytes), vec![0xA5, 0x3C]);
        assert_eq!(format(&bits, &[], BitFormat::Hex), b"A5x3C");
        assert_eq!(pack(&[1, 1, 1]), vec![0xE0]);
        assert_eq!(format(&[], &[0, 10, 31], BitFormat::Symbols), b"0AV");
        assert_eq!(BitFormat::parse("hex"), Some(BitFormat::Hex));
        // Differential codes are phase steps; QAM-64 codes beyond 32.
        assert_eq!(symbol_codes(&[0, 1, 3, 2], &c, true), vec![1, 2, 3]);
        assert_eq!(format(&[], &[40, 63], BitFormat::Symbols), b"??");
        let q64 = Constellation::new(ConstellationKind::Qam64, 0);
        assert_eq!(
            format_for(&q64, &[], &[10, 40, 63], BitFormat::Symbols),
            b"Ae/"
        );
        // π/4-DQPSK: steps 1, 3, 5, 7 → 00, 01, 11, 10.
        let p4 = Constellation::new(ConstellationKind::Pi4Dqpsk, 8);
        assert_eq!(p4.bits_per_symbol(), 2);
        assert_eq!(
            symbol_bits(&[0, 1, 4, 1, 0], &p4, false),
            vec![0, 0, 0, 1, 1, 1, 1, 0]
        );
        // Swap I/Q of QPSK: 45° ↔ 45°, 135° ↔ 315°.
        assert_eq!(swap_iq(&[0, 1, 2, 3], &c), vec![0, 3, 2, 1]);
        // No labels for PSK-6.
        let c6 = Constellation::new(ConstellationKind::Psk, 6);
        assert!(symbol_bits(&[1, 2], &c6, false).is_empty());
    }
}
