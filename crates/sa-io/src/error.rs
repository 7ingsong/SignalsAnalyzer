//! Error type for `sa-io`.

/// Errors produced while reading or writing signal files.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Underlying I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// The file is not a RIFF/WAVE file.
    #[error("not a WAV file: {0}")]
    NotWav(String),
    /// The WAV header is structurally invalid.
    #[error("invalid WAV file: {0}")]
    InvalidWav(String),
    /// The WAV file uses a codec that cannot be decoded (yet).
    #[error("unsupported WAV format: {codec} (format tag 0x{tag:04X}, {bits} bits)")]
    UnsupportedFormat {
        /// Effective format tag (sub-format for `WAVE_FORMAT_EXTENSIBLE`).
        tag: u16,
        /// Codec name.
        codec: String,
        /// Bits per sample from the header.
        bits: u16,
    },
    /// A requested channel does not exist.
    #[error("channel {channel} out of range: the file has {channels} channel(s)")]
    ChannelOutOfRange {
        /// Requested channel (0-based).
        channel: u16,
        /// Available channels.
        channels: u16,
    },
    /// The operation was cancelled through its progress callback.
    #[error("cancelled")]
    Cancelled,
    /// A SigMF recording that cannot be read (metadata, archive or data size).
    #[error("invalid SigMF recording: {0}")]
    InvalidSigmf(String),
    /// An `hz_scale` document (values are frequencies in Hz) was to be written in an integer
    /// format, which clamps to ±1 ([`crate::check_hz_scale_format`]).
    #[error("{}", crate::writer::HZ_SCALE_INTEGER_MSG)]
    HzScaleInteger,
    /// Invalid parameters (RAW format, writer arguments, ...).
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
}

/// Result alias for `sa-io`.
pub type Result<T> = std::result::Result<T, Error>;
