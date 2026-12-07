//! Fast decoding of interleaved sample data (RAW / SigMF): parallel blocks (rayon) written into
//! one preallocated buffer, with a loop specialised for every sample type and byte order (no
//! per-sample indirect call; `ci16_le` / `cf32_le` single-channel frames use constant-size
//! chunks so the conversion vectorises). Progress and cancellation are checked between
//! batches of blocks on the calling thread.

use std::ops::ControlFlow;
use std::sync::Arc;

use rayon::prelude::*;
use sa_core::{Complex32, Samples};

use crate::error::{Error, Result};
use crate::raw::RawFormat;
use crate::sample::{Endianness, SampleType};

/// Frames decoded by one parallel task.
const BLOCK: usize = 1 << 16;

/// Output element: a real value or an I/Q pair.
trait Out: Copy + Default + Send + Sync {
    fn make(dec: impl Fn(&[u8]) -> f32, frame: &[u8], off: usize, n: usize, g: f32) -> Self;
}

impl Out for f32 {
    #[inline(always)]
    fn make(dec: impl Fn(&[u8]) -> f32, frame: &[u8], off: usize, _n: usize, g: f32) -> f32 {
        dec(&frame[off..]) * g
    }
}

impl Out for Complex32 {
    #[inline(always)]
    fn make(dec: impl Fn(&[u8]) -> f32, frame: &[u8], off: usize, n: usize, g: f32) -> Complex32 {
        Complex32::new(dec(&frame[off..]) * g, dec(&frame[off + n..]) * g)
    }
}

/// Decode `out.len()` frames of `fb` bytes from `src` with the sample decoder `dec`.
#[inline(always)]
fn fill<T: Out>(
    src: &[u8],
    fb: usize,
    off: usize,
    n: usize,
    g: f32,
    out: &mut [T],
    dec: impl Fn(&[u8]) -> f32 + Copy,
) {
    for (o, fr) in out.iter_mut().zip(src.chunks_exact(fb)) {
        *o = T::make(dec, fr, off, n, g);
    }
}

/// One block: the specialised loop for the format.
fn block<T: Out>(src: &[u8], fmt: &RawFormat, out: &mut [T]) {
    use Endianness::{Big, Little};
    let fb = fmt.frame_bytes();
    let n = fmt.sample_type.bytes();
    let off = usize::from(fmt.channel) * fmt.channel_bytes();
    let g = fmt.prescale;
    const K16: f32 = 1.0 / 32768.0;
    match (fmt.sample_type, fmt.endianness) {
        (SampleType::U8, _) => fill(src, fb, off, n, g, out, |b| {
            (f32::from(b[0]) - 128.0) / 128.0
        }),
        (SampleType::I8, _) => fill(src, fb, off, n, g, out, |b| f32::from(b[0] as i8) / 128.0),
        (SampleType::I16, Little) => fill(src, fb, off, n, g, out, |b| {
            f32::from(i16::from_le_bytes([b[0], b[1]])) * K16
        }),
        (SampleType::I16, Big) => fill(src, fb, off, n, g, out, |b| {
            f32::from(i16::from_be_bytes([b[0], b[1]])) * K16
        }),
        (SampleType::F32, Little) => fill(src, fb, off, n, g, out, |b| {
            f32::from_le_bytes([b[0], b[1], b[2], b[3]])
        }),
        (SampleType::F32, Big) => fill(src, fb, off, n, g, out, |b| {
            f32::from_be_bytes([b[0], b[1], b[2], b[3]])
        }),
        (t, e) => {
            let dec = t.decoder(e);
            fill(src, fb, off, n, g, out, dec)
        }
    }
}

/// Single-channel `ci16_le` (no pre-scaler): constant 4-byte frames, vectorisable.
fn block_ci16_le(src: &[u8], out: &mut [Complex32]) {
    const K: f32 = 1.0 / 32768.0;
    for (o, c) in out.iter_mut().zip(src.chunks_exact(4)) {
        *o = Complex32::new(
            f32::from(i16::from_le_bytes([c[0], c[1]])) * K,
            f32::from(i16::from_le_bytes([c[2], c[3]])) * K,
        );
    }
}

/// Single-channel `cf32_le` (no pre-scaler): constant 8-byte frames.
fn block_cf32_le(src: &[u8], out: &mut [Complex32]) {
    for (o, c) in out.iter_mut().zip(src.chunks_exact(8)) {
        *o = Complex32::new(
            f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
            f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
        );
    }
}

/// Decode all frames of `bytes` into `out` (preallocated, one element per frame) in parallel
/// blocks; `progress` gets the done fraction after every batch, `Break` → [`Error::Cancelled`].
fn run<T: Out>(
    bytes: &[u8],
    fmt: &RawFormat,
    out: &mut [T],
    progress: &mut dyn FnMut(f32) -> ControlFlow<()>,
    one: impl Fn(&[u8], &mut [T]) + Sync,
) -> Result<()> {
    let fb = fmt.frame_bytes();
    let total = out.len();
    let batch = BLOCK * rayon::current_num_threads().max(1) * 4;
    let mut done = 0;
    while done < total {
        let end = (done + batch).min(total);
        out[done..end]
            .par_chunks_mut(BLOCK)
            .enumerate()
            .for_each(|(i, o)| {
                let s = (done + i * BLOCK) * fb;
                one(&bytes[s..s + o.len() * fb], o);
            });
        done = end;
        if done < total && progress(done as f32 / total as f32).is_break() {
            return Err(Error::Cancelled);
        }
    }
    if progress(1.0).is_break() {
        return Err(Error::Cancelled);
    }
    Ok(())
}

/// Where decoded frames go: real values or I/Q pairs (must match `fmt.interleaved_iq`).
pub(crate) enum OutBuf<'a> {
    Real(&'a mut [f32]),
    Complex(&'a mut [Complex32]),
}

/// Decode `out.len()` frames of `bytes` (at least that many frames) into `out`.
pub(crate) fn decode_into(
    bytes: &[u8],
    fmt: &RawFormat,
    out: OutBuf<'_>,
    progress: &mut dyn FnMut(f32) -> ControlFlow<()>,
) -> Result<()> {
    let plain = fmt.channels == 1 && fmt.prescale == 1.0;
    match out {
        OutBuf::Complex(v) => match (fmt.sample_type, fmt.endianness) {
            (SampleType::I16, Endianness::Little) if plain => {
                run(bytes, fmt, v, progress, block_ci16_le)
            }
            (SampleType::F32, Endianness::Little) if plain => {
                run(bytes, fmt, v, progress, block_cf32_le)
            }
            _ => run(bytes, fmt, v, progress, |s, o| block(s, fmt, o)),
        },
        OutBuf::Real(v) => run(bytes, fmt, v, progress, |s, o| block(s, fmt, o)),
    }
}

/// Decode a whole buffer of sample data with `fmt` (validated by the caller; `data_start` /
/// `data_len` not applied). A trailing partial frame is ignored.
pub(crate) fn decode(
    bytes: &[u8],
    fmt: &RawFormat,
    progress: &mut dyn FnMut(f32) -> ControlFlow<()>,
) -> Result<Samples> {
    let n = bytes.len() / fmt.frame_bytes();
    // One allocation, written in place (no Vec → Arc copy of a multi-GB buffer).
    if fmt.interleaved_iq {
        let mut a: Arc<[Complex32]> = std::iter::repeat_n(Complex32::default(), n).collect();
        let v = Arc::get_mut(&mut a).expect("new Arc is unique");
        decode_into(bytes, fmt, OutBuf::Complex(v), progress)?;
        Ok(Samples::Complex(a))
    } else {
        let mut a: Arc<[f32]> = std::iter::repeat_n(0f32, n).collect();
        let v = Arc::get_mut(&mut a).expect("new Arc is unique");
        decode_into(bytes, fmt, OutBuf::Real(v), progress)?;
        Ok(Samples::Real(a))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference: the per-sample decoder, frame by frame.
    fn reference(bytes: &[u8], fmt: &RawFormat) -> Samples {
        let dec = fmt.sample_type.decoder(fmt.endianness);
        let (fb, n) = (fmt.frame_bytes(), fmt.sample_type.bytes());
        let off = usize::from(fmt.channel) * fmt.channel_bytes();
        let g = fmt.prescale;
        let frames = bytes.chunks_exact(fb);
        if fmt.interleaved_iq {
            frames
                .map(|f| Complex32::new(dec(&f[off..]) * g, dec(&f[off + n..]) * g))
                .collect::<Vec<_>>()
                .into()
        } else {
            frames
                .map(|f| dec(&f[off..]) * g)
                .collect::<Vec<_>>()
                .into()
        }
    }

    /// Every type / byte order / layout over several blocks and batches (with a partial
    /// trailing frame) equals the reference decoder bit for bit.
    #[test]
    fn parallel_decode_matches_reference() {
        let frames = BLOCK * 3 + 77;
        let mut x: u64 = 0x2545_F491_4F6C_DD1D;
        for t in SampleType::ALL {
            for e in [Endianness::Little, Endianness::Big] {
                for (iq, channels, channel, prescale) in [
                    (true, 1, 0, 1.0),
                    (false, 1, 0, 1.0),
                    (true, 3, 2, 1.0),
                    (false, 2, 1, 0.5),
                ] {
                    let fmt = RawFormat {
                        sample_type: t,
                        endianness: e,
                        interleaved_iq: iq,
                        channels,
                        channel,
                        prescale,
                        ..RawFormat::default()
                    };
                    let len = frames * fmt.frame_bytes() + fmt.frame_bytes() - 1;
                    // Full-range random bytes (negative integers, upper-half unsigned
                    // values, negative floats); for floats one exponent bit of every value
                    // is cleared so no NaN / Inf appears (NaN != NaN).
                    let n = t.bytes();
                    let exp_byte = |i: usize| match e {
                        Endianness::Little => i % n == n - 1,
                        Endianness::Big => i % n == 0,
                    };
                    let bytes: Vec<u8> = (0..len)
                        .map(|i| {
                            x ^= x << 13;
                            x ^= x >> 7;
                            x ^= x << 17;
                            let b = x as u8;
                            if t.is_float() && exp_byte(i) {
                                b & 0xBF
                            } else {
                                b
                            }
                        })
                        .collect();
                    let got = decode(&bytes, &fmt, &mut |_| ControlFlow::Continue(())).unwrap();
                    assert_eq!(got.len(), frames);
                    assert_eq!(got, reference(&bytes, &fmt), "{fmt:?}");
                }
            }
        }
    }

    #[test]
    fn progress_and_cancel() {
        let fmt = RawFormat {
            sample_type: SampleType::I16,
            interleaved_iq: true,
            ..RawFormat::default()
        };
        let bytes = vec![0u8; BLOCK * 4 * 4 * rayon::current_num_threads() * 3];
        let mut seen = Vec::new();
        decode(&bytes, &fmt, &mut |f| {
            seen.push(f);
            ControlFlow::Continue(())
        })
        .unwrap();
        assert!(seen.len() >= 2 && seen.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(seen.last(), Some(&1.0));
        assert!(matches!(
            decode(&bytes, &fmt, &mut |_| ControlFlow::Break(())),
            Err(Error::Cancelled)
        ));
        let empty = decode(&[], &fmt, &mut |_| ControlFlow::Continue(())).unwrap();
        assert!(empty.is_empty());
    }
}
