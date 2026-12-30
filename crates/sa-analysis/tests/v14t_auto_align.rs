//! VMW Auto align (GitHub issue #14, keep list) tester round on the new acceptance rules of
//! `measure_period_with`: the best lag must be an interior local maximum of the ±5 % window,
//! the noise path (median + MAD) and the purely periodic path (≥ 0.5 of the zero-lag value,
//! 1.25 × above the 0.3…0.7·T band).
//!
//! * a period 4.8 % above / below T is still found (the interior rule must not cut the
//!   window's own edges);
//! * a frame signal with an interfering tone 9 dB weaker (HF carrier, hum) is still found;
//! * a periodic fax-like line (sync pulse + a fixed image row) with noise, with strobe 2;
//! * rectangular pulses at T, duty 10 / 30 / 50 % (periodic path);
//! * frames on a raw audio carrier (the S4285-like case) are refined to the frame period,
//!   not by a carrier cycle;
//! * edge inputs: a record shorter than 2.2 T, a constant record, NaN samples — no panic,
//!   no period;
//! * a chirp (aperiodic, strongly correlated locally) is rejected.

use sa_analysis::fsk::vmw::measure_period;

const SR: f64 = 8000.0;

/// xorshift64.
struct Rnd(u64);

impl Rnd {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn bit(&mut self) -> f32 {
        if self.next() & 1 == 0 { 1.0 } else { -1.0 }
    }
    /// Uniform in [-1, 1).
    fn uni(&mut self) -> f32 {
        (self.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0
    }
}

/// S4285-like frames: ±1 chips at 2400 Bd, 256-symbol frames (106.6667 ms) starting with
/// the same 80-symbol sync, the rest random; `n` samples at 8 kHz.
fn frames(n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rnd(seed);
    let sync: Vec<f32> = (0..80).map(|_| r.bit()).collect();
    let n_sym = (n as f64 * 2400.0 / SR) as usize + 2;
    let syms: Vec<f32> = (0..n_sym)
        .map(|k| if k % 256 < 80 { sync[k % 256] } else { r.bit() })
        .collect();
    (0..n)
        .map(|i| syms[(i as f64 * 2400.0 / SR) as usize])
        .collect()
}

const FRAME: f64 = 256.0 / 2400.0;

fn rel(a: f64, b: f64) -> f64 {
    (a / b - 1.0).abs()
}

/// The true period 4.8 % above and below T: found, within 1e-5.
#[test]
fn period_near_the_window_edges() {
    let x = frames(160_000, 7);
    for k in [1.048, 1.0 / 1.048, 1.03, 0.97] {
        let t = FRAME / k;
        let f = measure_period(&x, SR, 0.0, t, 200, 1)
            .unwrap_or_else(|| panic!("period at {k} × T not found"));
        println!("edge {k}: {:.6} ms", f.period_s * 1000.0);
        assert!(rel(f.period_s, FRAME) < 1e-5, "{k}: {}", f.period_s);
    }
}

/// Frames with an interfering tone 9 dB weaker than the frames (amplitude 0.5 against ±1:
/// a carrier / pilot at 1 kHz, mains hum at 50 Hz, a 7 Hz wobble): still found. A tone 18 dB
/// weaker passes today; at −9 dB the frame peak is lost under the tone's correlation.
#[test]
fn frames_with_a_weaker_tone() {
    let x = frames(160_000, 9);
    let mut missed = Vec::new();
    for f0 in [1000.0, 50.0, 7.0] {
        for a in [0.25f32, 0.5] {
            let y: Vec<f32> = x
                .iter()
                .enumerate()
                .map(|(i, &v)| v + a * (std::f64::consts::TAU * f0 * i as f64 / SR).sin() as f32)
                .collect();
            match measure_period(&y, SR, 0.0, 0.105, 200, 1) {
                Some(f) => assert!(rel(f.period_s, FRAME) < 1e-5, "{f0} {a}: {}", f.period_s),
                None => missed.push((f0, a)),
            }
        }
    }
    assert!(
        missed.is_empty(),
        "frames not found under tones (Hz, amplitude): {missed:?}"
    );
}

/// A fax-like line every 500 ms: a 5 % black sync pulse and the same image row (a few
/// stripes), plus noise at about 10 dB SNR: found from 480 ms, with strobe 1 and 2.
#[test]
fn fax_like_periodic_line_with_noise() {
    let line = 4000usize; // 500 ms
    let mut r = Rnd(5);
    let x: Vec<f32> = (0..line * 60)
        .map(|i| {
            let c = i % line;
            let v = if c < 200 {
                -1.0
            } else if (c / 150).is_multiple_of(3) {
                0.8
            } else {
                0.2
            };
            v + 0.3 * r.uni()
        })
        .collect();
    for step in [1u32, 2] {
        let f = measure_period(&x, SR, 0.0, 0.48, 200, step)
            .unwrap_or_else(|| panic!("fax line not found (step {step})"));
        println!("fax step {step}: {:.6} ms", f.period_s * 1000.0);
        assert!(rel(f.period_s, 0.5) < 1e-5, "{step}: {}", f.period_s);
    }
}

/// Rectangular pulses with period T (a fax line with a black / white bar, a 1:1 reversal
/// keyed at T): duty 10 %, 30 % and 50 %. The 50 % wave anti-correlates fully at T/2; the
/// periodic path ignores that anti-correlation (0.4…0.6 T), so it passes there too.
#[test]
fn rectangular_pulses_at_t() {
    let n = 800usize; // 100 ms
    let mut missed = Vec::new();
    for duty in [0.1, 0.3, 0.5] {
        let x: Vec<f32> = (0..160_000)
            .map(|i| {
                if ((i % n) as f64) < duty * n as f64 {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect();
        match measure_period(&x, SR, 0.0, 0.103, 200, 1) {
            Some(f) => assert!(rel(f.period_s, 0.1) < 1e-5, "duty {duty}: {}", f.period_s),
            None => missed.push(duty),
        }
    }
    assert!(missed.is_empty(), "no period for duty {missed:?}");
}

/// Frames keyed on a 1800 Hz audio carrier (BPSK, rectangular): the frame period, not off by
/// a carrier cycle (0.55 sample ≈ 5e-4).
#[test]
fn frames_on_a_raw_audio_carrier() {
    let b = frames(160_000, 11);
    let x: Vec<f32> = b
        .iter()
        .enumerate()
        .map(|(i, &v)| v * (std::f64::consts::TAU * 1800.0 * i as f64 / SR).cos() as f32)
        .collect();
    let f = measure_period(&x, SR, 0.0, 0.105, 200, 1).expect("frames on a carrier");
    println!("carrier: {:.6} ms", f.period_s * 1000.0);
    assert!(rel(f.period_s, FRAME) < 1e-5, "{}", f.period_s);
}

/// Short, constant and NaN records: no panic, no period; a chirp is rejected.
#[test]
fn edge_inputs_and_a_chirp() {
    let x = frames(1500, 3); // < 2.2 T
    assert!(measure_period(&x, SR, 0.0, 0.105, 200, 1).is_none());
    assert!(measure_period(&[0.5f32; 40_000], SR, 0.0, 0.105, 200, 1).is_none());
    assert!(measure_period(&[], SR, 0.0, 0.105, 200, 1).is_none());
    let mut y = frames(80_000, 4);
    for v in &mut y[10_000..10_050] {
        *v = f32::NAN;
    }
    let got = measure_period(&y, SR, 0.0, 0.105, 200, 1);
    assert!(
        got.is_none_or(|f| f.period_s.is_finite()),
        "NaN samples: {got:?}"
    );
    // Start past the end, T of a few samples.
    assert!(measure_period(&x, SR, 10.0, 0.105, 200, 1).is_none());
    assert!(measure_period(&x, SR, 0.0, 2.0 / SR, 200, 1).is_none());
    // Linear chirp 200 → 2000 Hz over 20 s.
    let n = 160_000;
    let chirp: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / SR;
            (std::f64::consts::TAU * (200.0 * t + 0.5 * 90.0 * t * t)).sin() as f32
        })
        .collect();
    let got = measure_period(&chirp, SR, 0.0, 0.105, 200, 1);
    assert!(got.is_none(), "chirp: {got:?}");
}

/// Asynchronous Baudot carrying text (a repeated message, not random bits): 50 Bd, start
/// bit, 5 data bits, 1.5 stop bits = 150-ms characters back to back, the discriminator
/// output ±1 with noise. Besides the character period, the bit structure of the text also
/// correlates at 0.3…0.7 T, where the noise path measures its "noise". Auto align must
/// still find ≈ 150 ms from 145, 149.7 and 155 ms.
#[test]
fn async_baudot_with_text() {
    let bit = 160usize; // 20 ms at 8 kHz
    let ch = bit * 15 / 2;
    let msg = b"THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG 0123456789 RYRYRY CQ CQ DE ";
    let mut r = Rnd(21);
    let mut x = Vec::new();
    let mut k = 0usize;
    while x.len() < 8000 * 40 {
        let code = (u32::from(msg[k % msg.len()]) * 7) % 32;
        k += 1;
        for i in 0..ch {
            let b = i / bit;
            let v = match b {
                0 => -1.0,
                1..=5 => {
                    if (code >> (b - 1)) & 1 == 1 {
                        1.0
                    } else {
                        -1.0
                    }
                }
                _ => 1.0,
            };
            x.push(v + 0.3 * r.uni());
        }
    }
    let mut missed = Vec::new();
    for t in [0.145, 0.1497, 0.155] {
        match measure_period(&x, SR, 0.0, t, 200, 1) {
            Some(f) => assert!(rel(f.period_s, 0.15) < 1e-4, "{t}: {}", f.period_s),
            None => missed.push(t),
        }
    }
    assert!(missed.is_empty(), "no character period from {missed:?}");
}
