//! Segments of large recordings (U-7, a step towards F-8): open only samples
//! `[start, start + len)` of a file, read straight from their position in the file (through
//! the read-only map: only the pages of the segment are touched, the rest of the file is never
//! read).
//!
//! A [`Segment`] is counted in frames (samples per channel) so it is exact for every sample
//! rate; seconds are only the user's view of it ([`Segment::from_secs`], [`Segment::label`]).
//! [`Extent`] describes the sample data of a file (frames, bytes per frame, rate) and gives the
//! default segment of a large file ([`Extent::default_segment`]).

use serde::{Deserialize, Serialize};

/// Files whose sample data is larger than this (bytes, 300 MB) open through the segment
/// dialog instead of being loaded whole (U-7).
pub const LARGE_FILE_BYTES: u64 = 300_000_000;

/// Frames `[start, start + len)` of a recording (samples per channel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct Segment {
    /// First frame.
    pub start: u64,
    /// Number of frames.
    pub len: u64,
}

impl Segment {
    /// Frames `[start, start + len)`.
    pub fn new(start: u64, len: u64) -> Segment {
        Segment { start, len }
    }

    /// One past the last frame (saturating).
    pub fn end(&self) -> u64 {
        self.start.saturating_add(self.len)
    }

    /// The part of the segment inside a recording of `frames` frames (a start past the end
    /// gives an empty segment at the end).
    pub fn clamp(self, frames: u64) -> Segment {
        let s = self.start.min(frames);
        Segment {
            start: s,
            len: self.end().min(frames) - s,
        }
    }

    /// `true` if it covers all of a recording of `frames` frames.
    pub fn is_whole(&self, frames: u64) -> bool {
        self.start == 0 && self.len >= frames
    }

    /// Start `start_s` and duration `dur_s` in seconds at `sample_rate`, rounded to the
    /// nearest frame (negative / non-finite values count as 0).
    pub fn from_secs(start_s: f64, dur_s: f64, sample_rate: f64) -> Segment {
        let f = |s: f64| {
            let v = (s * sample_rate).round();
            if v.is_finite() && v > 0.0 {
                v.min(u64::MAX as f64) as u64
            } else {
                0
            }
        };
        Segment {
            start: f(start_s),
            len: f(dur_s),
        }
    }

    /// Start in seconds.
    pub fn start_secs(&self, sample_rate: f64) -> f64 {
        self.start as f64 / sample_rate
    }

    /// Duration in seconds.
    pub fn duration_secs(&self, sample_rate: f64) -> f64 {
        self.len as f64 / sample_rate
    }

    /// `"00:10:00.000 + 00:05:00.000"`: start and duration as `hh:mm:ss.mmm`.
    pub fn label(&self, sample_rate: f64) -> String {
        format!(
            "{} + {}",
            hms(self.start_secs(sample_rate)),
            hms(self.duration_secs(sample_rate))
        )
    }
}

/// `hh:mm:ss.mmm` (hours not limited to two digits; negative / non-finite as 0).
pub fn hms(secs: f64) -> String {
    let ms = if secs.is_finite() && secs > 0.0 {
        (secs * 1000.0).round() as u64
    } else {
        0
    };
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

/// The sample data of a file: what the segment dialog needs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Extent {
    /// Frames (samples per channel).
    pub frames: u64,
    /// Bytes of one frame in the file (all channels).
    pub frame_bytes: u64,
    /// Sample rate, Hz.
    pub sample_rate: f64,
}

impl Extent {
    /// Bytes of sample data.
    pub fn data_bytes(&self) -> u64 {
        self.frames.saturating_mul(self.frame_bytes)
    }

    /// Duration of the whole file, seconds.
    pub fn duration_secs(&self) -> f64 {
        self.frames as f64 / self.sample_rate
    }

    /// `true` if the data is over [`LARGE_FILE_BYTES`].
    pub fn is_large(&self) -> bool {
        self.data_bytes() > LARGE_FILE_BYTES
    }

    /// Frames of the longest segment whose data fits in `limit` bytes (at least 1 frame of a
    /// non-empty file; the whole file if it fits).
    pub fn max_frames(&self, limit: u64) -> u64 {
        (limit / self.frame_bytes.max(1)).clamp(1, self.frames.max(1))
    }

    /// The first segment of the largest duration under `limit` bytes; when at least a second
    /// fits, the duration is rounded down to whole seconds (a clean read-out such as
    /// `00:04:10.000`). The whole file if it fits.
    pub fn default_segment(&self, limit: u64) -> Segment {
        let max = self.max_frames(limit);
        if max >= self.frames {
            return Segment::new(0, self.frames);
        }
        let sr = self.sample_rate;
        let whole_secs = (max as f64 / sr).floor();
        let len = if whole_secs >= 1.0 {
            let f = (whole_secs * sr).round() as u64;
            // Rounding of a fractional rate must not step over the limit.
            if f > max { max } else { f }
        } else {
            max
        };
        Segment::new(0, len.max(1).min(self.frames))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_and_whole() {
        let s = Segment::new(90, 20);
        assert_eq!(s.clamp(100), Segment::new(90, 10));
        assert_eq!(Segment::new(150, 5).clamp(100), Segment::new(100, 0));
        assert_eq!(Segment::new(0, 0).clamp(100), Segment::new(0, 0));
        assert_eq!(Segment::new(u64::MAX - 1, 10).end(), u64::MAX);
        assert!(Segment::new(0, 100).is_whole(100));
        assert!(!Segment::new(1, 100).is_whole(100));
    }

    #[test]
    fn seconds_and_labels() {
        let s = Segment::from_secs(600.0, 300.0, 48_000.0);
        assert_eq!(s, Segment::new(28_800_000, 14_400_000));
        assert_eq!(s.label(48_000.0), "00:10:00.000 + 00:05:00.000");
        assert_eq!(
            Segment::from_secs(-1.0, f64::NAN, 8000.0),
            Segment::new(0, 0)
        );
        assert_eq!(hms(3725.0625), "01:02:05.063");
        assert_eq!(hms(0.0), "00:00:00.000");
        assert_eq!(hms(360_000.0), "100:00:00.000");
    }

    #[test]
    fn default_segment_fits_the_limit() {
        // 2.4 MS/s cf32 (8 bytes/frame), 1 hour: 300 MB = 37.5 M frames = 15.625 s → 15 s.
        let e = Extent {
            frames: 2_400_000 * 3600,
            frame_bytes: 8,
            sample_rate: 2_400_000.0,
        };
        assert!(e.is_large());
        let d = e.default_segment(LARGE_FILE_BYTES);
        assert_eq!(d, Segment::new(0, 15 * 2_400_000));
        assert!(d.len * e.frame_bytes <= LARGE_FILE_BYTES);
        // A small file: whole.
        let small = Extent {
            frames: 1000,
            frame_bytes: 2,
            sample_rate: 8000.0,
        };
        assert!(!small.is_large());
        assert_eq!(
            small.default_segment(LARGE_FILE_BYTES),
            Segment::new(0, 1000)
        );
        // Less than a second fits: the frames that fit.
        let fast = Extent {
            frames: 10_000_000,
            frame_bytes: 8,
            sample_rate: 1e9,
        };
        assert_eq!(fast.default_segment(4000), Segment::new(0, 500));
        // Fractional rate: never over the limit.
        let frac = Extent {
            frames: 1 << 40,
            frame_bytes: 4,
            sample_rate: 44_100.7,
        };
        let d = frac.default_segment(LARGE_FILE_BYTES);
        assert!(d.len * 4 <= LARGE_FILE_BYTES);
        assert_eq!(d.duration_secs(44_100.7).floor(), 1700.0);
    }
}
