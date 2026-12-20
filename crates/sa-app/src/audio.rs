//! Playback of the V fragment or the whole signal (T-2) through the default output device.
//!
//! Real signals are played directly, complex ones as their real part (I). The device is
//! queried and the samples are resampled to its rate with the `sa-dsp` resampler in a
//! background job (at most [`MAX_PLAY_SECS`] of signal), then normalized to a peak of
//! −6 dBFS; the stream itself is created on the UI thread and plays from the pre-computed
//! buffer (the audio callback never allocates or locks).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, StreamConfig};
use sa_core::Samples;
use sa_dsp::Cancelled;
use sa_dsp::progress::Progress;
use sa_dsp::resample::{ResampleParams, Resampler};

/// Peak level of the played signal.
const PLAY_PEAK: f32 = 0.5;

/// Configuration of the default output device, queried in the playback-prep job.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceConfig {
    /// Stream configuration (channels, sample rate).
    pub config: StreamConfig,
    /// Sample format of the device.
    pub format: SampleFormat,
}

impl DeviceConfig {
    /// Sample rate in Hz.
    pub fn rate(&self) -> f64 {
        f64::from(self.config.sample_rate)
    }
}

/// Default output device configuration.
pub fn device_config() -> Result<DeviceConfig, String> {
    let device = cpal::default_host()
        .default_output_device()
        .ok_or("no audio output device")?;
    let cfg = device
        .default_output_config()
        .map_err(|e| format!("audio device: {e}"))?;
    Ok(DeviceConfig {
        format: cfg.sample_format(),
        config: cfg.into(),
    })
}

/// Why playback could not start.
#[derive(Debug, Clone, PartialEq)]
pub enum StartError {
    /// The default device's sample rate is no longer the one the buffer was prepared for.
    RateChanged,
    /// Any other audio error (message).
    Audio(String),
}

/// Longest playback, seconds of signal (longer selections are cut, with a message).
pub const MAX_PLAY_SECS: f64 = 600.0;

/// Mono buffer at `out_rate` for `samples[range]` at `sr` (complex → real part),
/// peak-normalized. The selection is never copied: real samples are resampled straight from
/// the slice, complex ones are resampled as I/Q and only the (device-rate, ≤ 10 min) result
/// is reduced to its real part. Returns the buffer and `true` if it was cut to
/// [`MAX_PLAY_SECS`].
pub fn prepare(
    samples: &Samples,
    range: (usize, usize),
    sr: f64,
    out_rate: f64,
    progress: Progress<'_>,
) -> Result<(Vec<f32>, bool), Cancelled> {
    let (a, b) = (range.0.min(samples.len()), range.1.min(samples.len()));
    let (a, b) = (a.min(b), a.max(b));
    let max = (MAX_PLAY_SECS * sr).floor() as usize;
    let truncated = b - a > max;
    let b = if truncated { a + max } else { b };
    let same = (sr - out_rate).abs() < 1e-9;
    let r = Resampler::new(sr, out_rate, &ResampleParams::default());
    let mut v = match samples {
        Samples::Real(x) if same => x[a..b].to_vec(),
        Samples::Real(x) => r.process_real(&x[a..b], progress)?,
        Samples::Complex(x) if same => x[a..b].iter().map(|c| c.re).collect(),
        Samples::Complex(x) => r
            .process_complex(&x[a..b], progress)?
            .into_iter()
            .map(|c| c.re)
            .collect(),
    };
    let peak = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    if peak > 0.0 {
        let g = PLAY_PEAK / peak;
        v.iter_mut().for_each(|x| *x *= g);
    }
    Ok((v, truncated))
}

/// A playing stream; dropping it stops playback.
pub struct Player {
    _stream: cpal::Stream,
    pos: Arc<AtomicUsize>,
    len: usize,
    done: Arc<AtomicBool>,
}

impl std::fmt::Debug for Player {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Player").field("len", &self.len).finish()
    }
}

impl Player {
    /// Start playing `buf` (mono, prepared at `dev.rate()`) on the default output device with
    /// the configuration found by the prep job. If the device's rate changed meanwhile,
    /// returns [`StartError::RateChanged`] (the caller prepares the buffer again).
    pub fn start(buf: Vec<f32>, dev: &DeviceConfig) -> Result<Player, StartError> {
        let device = cpal::default_host()
            .default_output_device()
            .ok_or_else(|| StartError::Audio("no audio output device".into()))?;
        // Cheap check (no re-query of everything): the device must still run at our rate.
        let now = device
            .default_output_config()
            .map_err(|e| StartError::Audio(format!("audio device: {e}")))?;
        if now.sample_rate() != dev.config.sample_rate {
            return Err(StartError::RateChanged);
        }
        let config = dev.config;
        let len = buf.len();
        let buf: Arc<[f32]> = buf.into();
        let pos = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicBool::new(false));
        let stream = match dev.format {
            SampleFormat::F32 => build::<f32>(&device, &config, &buf, &pos, &done),
            SampleFormat::I16 => build::<i16>(&device, &config, &buf, &pos, &done),
            SampleFormat::I32 => build::<i32>(&device, &config, &buf, &pos, &done),
            SampleFormat::U16 => build::<u16>(&device, &config, &buf, &pos, &done),
            SampleFormat::F64 => build::<f64>(&device, &config, &buf, &pos, &done),
            f => {
                return Err(StartError::Audio(format!(
                    "unsupported audio sample format {f}"
                )));
            }
        }
        .map_err(StartError::Audio)?;
        stream
            .play()
            .map_err(|e| StartError::Audio(format!("audio: {e}")))?;
        Ok(Player {
            _stream: stream,
            pos,
            len,
            done,
        })
    }

    /// `true` once the whole buffer has been played.
    pub fn is_finished(&self) -> bool {
        self.done.load(Ordering::Relaxed)
    }

    /// Fraction played.
    pub fn progress(&self) -> f32 {
        if self.len == 0 {
            1.0
        } else {
            self.pos.load(Ordering::Relaxed) as f32 / self.len as f32
        }
    }
}

/// The "long job finished" chime (U-38): two soft tones, 880 Hz then 1320 Hz, 0.18 s each
/// with 10 ms raised-cosine fades, peak 0.3, at `rate` Hz (mono).
pub fn chime(rate: f64) -> Vec<f32> {
    let rate = if rate.is_finite() && rate >= 8000.0 {
        rate
    } else {
        48_000.0
    };
    let n = (0.18 * rate).round() as usize;
    let fade = ((0.010 * rate).round() as usize).max(1);
    let mut v = Vec::with_capacity(2 * n);
    for f in [880.0f64, 1320.0] {
        for i in 0..n {
            let edge = i.min(n - 1 - i);
            let g = if edge < fade {
                0.5 - 0.5 * (std::f64::consts::PI * edge as f64 / fade as f64).cos()
            } else {
                1.0
            };
            let x = (2.0 * std::f64::consts::PI * f * i as f64 / rate).sin();
            v.push((0.3 * g * x) as f32);
        }
    }
    v
}

/// Play [`chime`] on the default output device from a short-lived background thread (the
/// device query and the stream stay off the UI thread; a stream is created and dropped on
/// the same thread). Errors (no device…) are ignored: the visible notice remains.
pub fn play_chime() {
    let _ = std::thread::Builder::new().name("chime".into()).spawn(|| {
        let Ok(dev) = device_config() else {
            return;
        };
        let Ok(p) = Player::start(chime(dev.rate()), &dev) else {
            return;
        };
        let t0 = std::time::Instant::now();
        while !p.is_finished() && t0.elapsed() < std::time::Duration::from_secs(2) {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        // Let the device drain its last buffer before the stream is dropped.
        std::thread::sleep(std::time::Duration::from_millis(100));
    });
}

fn build<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    buf: &Arc<[f32]>,
    pos: &Arc<AtomicUsize>,
    done: &Arc<AtomicBool>,
) -> Result<cpal::Stream, String>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = usize::from(config.channels).max(1);
    let (buf, pos, done) = (Arc::clone(buf), Arc::clone(pos), Arc::clone(done));
    device
        .build_output_stream(
            *config,
            move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                let mut p = pos.load(Ordering::Relaxed);
                for frame in data.chunks_mut(channels) {
                    let v = buf.get(p).copied().unwrap_or(0.0);
                    p = (p + 1).min(buf.len());
                    let s = T::from_sample(v);
                    frame.iter_mut().for_each(|o| *o = s);
                }
                pos.store(p, Ordering::Relaxed);
                if p >= buf.len() {
                    done.store(true, Ordering::Relaxed);
                }
            },
            |e| eprintln!("audio stream error: {e}"),
            None,
        )
        .map_err(|e| format!("audio: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sa_core::Complex32;
    use sa_dsp::no_progress;

    #[test]
    fn chime_shape() {
        let v = chime(48_000.0);
        assert_eq!(v.len(), 2 * 8640);
        let peak = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(peak <= 0.3 + 1e-6 && peak > 0.29, "{peak}");
        // Faded in and out: silent ends, no click.
        assert!(v[0].abs() < 1e-6 && v[v.len() - 1].abs() < 0.01);
        assert!(v[8639].abs() < 0.01 && v[8640].abs() < 1e-6);
        // A bad rate falls back to 48 kHz.
        assert_eq!(chime(f64::NAN).len(), v.len());
    }

    #[test]
    fn prepare_resamples_and_normalizes() {
        let x = sa_gen::tone(8000.0, 8000, 440.0, 0.1, 0.0);
        let (v, cut) = prepare(&x, (0, 4000), 8000.0, 48_000.0, &no_progress).unwrap();
        assert!(!cut);
        assert_eq!(v.len(), 24_000);
        let peak = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!((peak - PLAY_PEAK).abs() < 1e-3, "{peak}");
        let c: Samples = vec![Complex32::new(0.2, 0.9); 10].into();
        let (v, _) = prepare(&c, (2, 6), 1000.0, 1000.0, &no_progress).unwrap();
        assert_eq!(v, vec![PLAY_PEAK; 4]);
        // Complex at another rate: real part of the resampled I/Q.
        let c = sa_gen::complex_tone(8000.0, 8000, 300.0, 0.2);
        let (v, _) = prepare(&c, (0, 8000), 8000.0, 16_000.0, &no_progress).unwrap();
        assert_eq!(v.len(), 16_000);
        // Long selections are cut to MAX_PLAY_SECS.
        let long: Samples = vec![0.1f32; 700].into();
        let (v, cut) = prepare(&long, (0, 700), 1.0, 1.0, &no_progress).unwrap();
        assert!(cut);
        assert_eq!(v.len(), 600);
    }
}
