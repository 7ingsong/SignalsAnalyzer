//! Shared generators of the D-33 tester tests (`d33t_async_decode.rs`, `slow_d33_auto.rs`):
//! a seeded RNG, the reviewer's Auto sweep cases (random ITA-2 letters with 1.5 / 2 stop
//! bits, random ASCII bytes 8N1 / 8N2, with and without idle mark, a 2-stop stream sent as
//! 1 stop with idle bits, noisy 7E1 text) and bit-error injection.

#![allow(dead_code)]

use sa_analysis::fsk::async_decode::{
    self as ad, AsyncCode, AsyncParams, Parity, StopBits, encode, ita2_encode,
};

/// SplitMix64: a small deterministic RNG (no `rand` dependency in the tests).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// Flip every bit with probability `ber` (a fraction, 0.01 = 1 %).
pub fn add_errors(bits: &[u8], ber: f64, rng: &mut Rng) -> Vec<u8> {
    bits.iter()
        .map(|&b| if rng.unit() < ber { b ^ 1 } else { b })
        .collect()
}

pub fn ita2(stop: StopBits) -> AsyncParams {
    AsyncParams {
        stop,
        ..AsyncParams::default()
    }
}

pub fn ascii(code: AsyncCode, parity: Parity, stop: StopBits) -> AsyncParams {
    AsyncParams {
        code,
        parity,
        stop,
        ..AsyncParams::default()
    }
}

/// ITA-2 codes of the letters of "THE QUICK BROWN FOX…" (LTRS case).
pub fn ita2_letters() -> Vec<u32> {
    ita2_encode("THEQUICKBROWNFOXJUMPSOVERTHELAZYDOG")[1..].to_vec()
}

/// A case of the reviewer's Auto sweep (`gen3.py`, `gen.py`, `gen2.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Case {
    /// LTRS + 800 random letters, ITA-2 5N2, back to back.
    Ita2Two,
    /// The same with 1.5 stop bits.
    Ita2OneHalf,
    /// 1.5 stop bits, 3 idle bits after every 16th character.
    Ita2OneHalfIdle,
    /// 800 random bytes 8N2.
    A8n2,
    /// 800 random bytes 8N1.
    A8n1,
    /// 8N1 with idle bits (0, 0, 1, 0, 3) after the characters.
    A8n1Idle,
    /// `gen.py a`: ITA-2 1 stop bit, idle (1, 1, 1, 0): 1 stop (gaps of 2 and 1, not
    /// alternating).
    GenA,
    /// `gen.py b`: ITA-2 1 stop bit, idle (1, 0): the same bit stream as 1.5 stop bits.
    GenB,
    /// `gen2.py`: "The quick brown fox…\r\n" × 20, ASCII 7E1.
    Text7e1,
}

impl Case {
    pub const AUTO: [Case; 9] = [
        Case::Ita2Two,
        Case::Ita2OneHalf,
        Case::Ita2OneHalfIdle,
        Case::A8n2,
        Case::A8n1,
        Case::A8n1Idle,
        Case::GenA,
        Case::GenB,
        Case::Text7e1,
    ];

    /// The setup Auto must find (label of [`AsyncParams::label`]).
    pub fn want(self) -> &'static str {
        match self {
            Case::Ita2Two => "ITA-2 5N2",
            Case::Ita2OneHalf | Case::Ita2OneHalfIdle | Case::GenB => "ITA-2 5N1.5",
            Case::GenA => "ITA-2 5N1",
            Case::A8n2 => "ASCII 8N2",
            Case::A8n1 | Case::A8n1Idle => "ASCII 8N1",
            Case::Text7e1 => "ASCII 7E1",
        }
    }

    /// The generating setup and the stream (no bit errors).
    pub fn stream(self, rng: &mut Rng) -> (AsyncParams, Vec<u8>) {
        let letters = ita2_letters();
        let mut ita2_codes = |n: usize| {
            let mut v = vec![31u32];
            v.extend((0..n).map(|_| letters[rng.below(letters.len() as u64) as usize]));
            v
        };
        match self {
            Case::Ita2Two => {
                let p = ita2(StopBits::Two);
                (p, encode(&ita2_codes(800), &p, &[]))
            }
            Case::Ita2OneHalf => {
                let p = ita2(StopBits::OneHalf);
                (p, encode(&ita2_codes(800), &p, &[]))
            }
            Case::Ita2OneHalfIdle => {
                let p = ita2(StopBits::OneHalf);
                let mut idle = [0usize; 16];
                idle[15] = 3;
                (p, encode(&ita2_codes(800), &p, &idle))
            }
            Case::GenA => {
                let p = ita2(StopBits::One);
                (p, encode(&ita2_codes(600), &p, &[1, 1, 1, 0]))
            }
            Case::GenB => {
                let p = ita2(StopBits::One);
                (p, encode(&ita2_codes(600), &p, &[1, 0]))
            }
            Case::A8n2 | Case::A8n1 | Case::A8n1Idle => {
                let stop = if self == Case::A8n2 {
                    StopBits::Two
                } else {
                    StopBits::One
                };
                let p = ascii(AsyncCode::Ascii8, Parity::None, stop);
                let v: Vec<u32> = (0..800).map(|_| rng.below(256) as u32).collect();
                let idle: &[usize] = if self == Case::A8n1Idle {
                    &[0, 0, 1, 0, 3]
                } else {
                    &[]
                };
                (p, encode(&v, &p, idle))
            }
            Case::Text7e1 => {
                let p = ascii(AsyncCode::Ascii7, Parity::Even, StopBits::One);
                let txt = "The quick brown fox jumps over the lazy dog. 0123456789\r\n".repeat(20);
                let v: Vec<u32> = txt.bytes().map(u32::from).collect();
                (p, encode(&v, &p, &[]))
            }
        }
    }
}

/// Auto's best setup label on `bits` (`None` when nothing frames).
pub fn auto_label(bits: &[u8]) -> Option<String> {
    let r = ad::auto_detect(
        bits,
        &AsyncParams::default(),
        &sa_dsp::progress::no_progress,
    )
    .expect("not cancelled");
    r.best().map(|b| b.params.label())
}
