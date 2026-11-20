//! `sa` — headless command-line interface to Signals Analyzer operations.

use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use sa_core::Samples;
use sa_gen::{Psk, PskParams};
use sa_io::{
    ChannelSelection, Endianness, RawFile, RawFormat, SampleType, WavFile, WavSampleFormat,
};

#[derive(Debug, Parser)]
#[command(name = "sa", version, about = "Signals Analyzer command-line tools")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Print format information, duration, sample rate and peak/RMS per channel.
    Info(InfoArgs),
    /// Generate a test signal into a WAV file.
    Gen(GenArgs),
}

#[derive(Debug, Args)]
struct InfoArgs {
    /// Input file (WAV, or any file with --raw).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
}

#[derive(Debug, Args)]
struct RawArgs {
    /// Read the file as headerless samples ("Open As Data"). Implied by --type.
    #[arg(long)]
    raw: bool,
    /// RAW sample type: u8, i8, i16, i24, i32, f32, f64.
    #[arg(long = "type", value_name = "TYPE", value_parser = parse_sample_type)]
    sample_type: Option<SampleType>,
    /// RAW byte order.
    #[arg(long, value_enum, default_value_t = Endian::Little)]
    endian: Endian,
    /// RAW samples are interleaved I/Q.
    #[arg(long)]
    iq: bool,
    /// RAW sample rate in Hz.
    #[arg(
        long = "raw-sr",
        value_name = "HZ",
        default_value_t = 8000.0,
        allow_negative_numbers = true
    )]
    raw_sr: f64,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Endian {
    Little,
    Big,
}

fn parse_sample_type(s: &str) -> Result<SampleType, String> {
    SampleType::parse(s)
        .ok_or_else(|| format!("unknown sample type '{s}' (u8, i8, i16, i24, i32, f32, f64)"))
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum GenKind {
    /// Sine tone at --freq.
    Tone,
    /// White Gaussian noise with RMS --amp.
    Noise,
    /// BPSK at carrier --freq and symbol rate --baud.
    Bpsk,
    /// QPSK at carrier --freq and symbol rate --baud.
    Qpsk,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum OutFormat {
    /// 16-bit PCM.
    Pcm16,
    /// 32-bit float.
    F32,
}

#[derive(Debug, Args)]
struct GenArgs {
    /// Signal type.
    #[arg(value_enum)]
    kind: GenKind,
    /// Sample rate in Hz.
    #[arg(long, default_value_t = 8000.0, allow_negative_numbers = true)]
    sr: f64,
    /// Tone / carrier frequency in Hz (may be negative for complex output).
    #[arg(long, default_value_t = 1000.0, allow_negative_numbers = true)]
    freq: f64,
    /// Symbol rate in Bd (bpsk, qpsk).
    #[arg(long, default_value_t = 300.0, allow_negative_numbers = true)]
    baud: f64,
    /// Duration in seconds.
    #[arg(long, default_value_t = 1.0, allow_negative_numbers = true)]
    dur: f64,
    /// Add white Gaussian noise at this SNR in dB (signal power / noise power over the full
    /// band; may be negative).
    #[arg(long, allow_negative_numbers = true)]
    snr: Option<f64>,
    /// Amplitude (RMS for noise).
    #[arg(long, default_value_t = 0.5, allow_negative_numbers = true)]
    amp: f64,
    /// Generate complex I/Q (written as stereo L = I, R = Q).
    #[arg(long)]
    complex: bool,
    /// Random seed (noise, symbols).
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Output sample format.
    #[arg(long, value_enum, default_value_t = OutFormat::Pcm16)]
    format: OutFormat,
    /// Output WAV file.
    #[arg(short, long)]
    output: PathBuf,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut out = std::io::stdout().lock();
    match cli.command {
        Command::Info(a) => info(&a, &mut out),
        Command::Gen(a) => gen_signal(&a, &mut out),
    }
}

fn dbfs(v: f32) -> String {
    if v > 0.0 {
        format!("{:.2} dBFS", 20.0 * f64::from(v).log10())
    } else {
        "-inf dBFS".into()
    }
}

fn print_stats(out: &mut impl Write, label: &str, s: &Samples) -> Result<()> {
    let labels: &[&str] = match s {
        Samples::Real(_) => &[""],
        Samples::Complex(_) => &[" I", " Q"],
    };
    for (st, l) in s.component_stats().iter().zip(labels) {
        writeln!(
            out,
            "  {label}{l}: peak {:.6} ({}), RMS {:.6} ({})",
            st.peak,
            dbfs(st.peak),
            st.rms,
            dbfs(st.rms)
        )?;
    }
    Ok(())
}

fn info(a: &InfoArgs, out: &mut impl Write) -> Result<()> {
    writeln!(out, "File: {}", a.file.display())?;
    if a.raw.raw || a.raw.sample_type.is_some() {
        let fmt = RawFormat {
            sample_type: a.raw.sample_type.unwrap_or(SampleType::I16),
            endianness: match a.raw.endian {
                Endian::Little => Endianness::Little,
                Endian::Big => Endianness::Big,
            },
            interleaved_iq: a.raw.iq,
            sample_rate: a.raw.raw_sr,
        };
        let f =
            RawFile::open(&a.file, fmt).with_context(|| format!("opening {}", a.file.display()))?;
        let frames = f.frames();
        writeln!(out, "Format: {}", fmt.short_description())?;
        writeln!(
            out,
            "Kind: {}",
            if fmt.interleaved_iq {
                "complex (I/Q)"
            } else {
                "real"
            }
        )?;
        writeln!(out, "File size: {} bytes", f.file_len())?;
        writeln!(out, "Sample rate: {} Hz", fmt.sample_rate)?;
        writeln!(out, "Samples: {frames}")?;
        writeln!(out, "Duration: {:.6} s", frames as f64 / fmt.sample_rate)?;
        writeln!(out, "Statistics:")?;
        print_stats(out, "data", &f.read()?)?;
        return Ok(());
    }

    let w = WavFile::open(&a.file).with_context(|| format!("opening {}", a.file.display()))?;
    let f = w.format();
    writeln!(out, "Format: {}", f.short_description())?;
    writeln!(
        out,
        "Codec: {} (format tag 0x{:04X})",
        f.codec, f.raw_format_tag
    )?;
    if f.extensible {
        writeln!(
            out,
            "Extensible: sub-format 0x{:04X}, valid bits {}, channel mask 0x{:X}",
            f.format_tag,
            f.valid_bits.unwrap_or(f.bits_per_sample),
            f.channel_mask.unwrap_or(0)
        )?;
    }
    writeln!(out, "Channels: {}", f.channels)?;
    // A WAV is loaded as real (one channel) unless the user picks "Load all samples as I/Q".
    writeln!(
        out,
        "Kind: real{}",
        if f.channels >= 2 {
            " (stereo: can be loaded as complex I/Q)"
        } else {
            ""
        }
    )?;
    writeln!(out, "Bits per sample: {}", f.bits_per_sample)?;
    writeln!(out, "Sample rate: {} Hz", f.sample_rate)?;
    writeln!(out, "Frames: {}", f.frames)?;
    writeln!(out, "Duration: {:.6} s", f.duration_secs())?;
    writeln!(out, "Chunks: {}", f.chunks.join(", "))?;
    if f.truncated {
        writeln!(out, "Warning: data chunk is truncated")?;
    }
    if f.sample_type.is_none() {
        writeln!(
            out,
            "Statistics: not available (codec cannot be decoded yet)"
        )?;
        return Ok(());
    }
    writeln!(out, "Statistics:")?;
    for c in 0..f.channels {
        let s = w.read(ChannelSelection::Single(c))?;
        let label = ChannelSelection::Single(c).describe();
        print_stats(out, &label, &s)?;
    }
    Ok(())
}

/// Number of sample components (I and Q counted separately) that clip when quantized to
/// 16-bit PCM (same rounding as the writer).
fn pcm16_clip_count(s: &Samples) -> usize {
    let clips = |v: f32| {
        let q = (f64::from(v) * 32768.0).round();
        !(-32768.0..=32767.0).contains(&q)
    };
    match s {
        Samples::Real(v) => v.iter().filter(|&&x| clips(x)).count(),
        Samples::Complex(v) => v
            .iter()
            .map(|c| usize::from(clips(c.re)) + usize::from(clips(c.im)))
            .sum(),
    }
}

fn gen_signal(a: &GenArgs, out: &mut impl Write) -> Result<()> {
    if !(a.sr.is_finite() && a.sr > 0.0) {
        bail!("--sr must be positive");
    }
    if !(a.dur.is_finite() && a.dur >= 0.0) {
        bail!("--dur must be non-negative");
    }
    let n = (a.sr * a.dur).round() as usize;
    let mut s = match a.kind {
        GenKind::Tone if a.complex => sa_gen::complex_tone(a.sr, n, a.freq, a.amp),
        GenKind::Tone => sa_gen::tone(a.sr, n, a.freq, a.amp, 0.0),
        GenKind::Noise => sa_gen::white_noise(n, a.amp, a.complex, a.seed),
        GenKind::Bpsk | GenKind::Qpsk => {
            if !(a.baud.is_finite() && a.baud > 0.0) {
                bail!("--baud must be positive");
            }
            sa_gen::psk(&PskParams {
                modulation: if matches!(a.kind, GenKind::Bpsk) {
                    Psk::Bpsk
                } else {
                    Psk::Qpsk
                },
                sample_rate: a.sr,
                carrier: a.freq,
                baud: a.baud,
                len: n,
                amp: a.amp,
                complex: a.complex,
                seed: a.seed,
            })
        }
    };
    if let Some(snr) = a.snr {
        s = sa_gen::add_awgn(&s, snr, a.seed.wrapping_add(0x5EED));
    }
    let fmt = match a.format {
        OutFormat::Pcm16 => WavSampleFormat::Pcm16,
        OutFormat::F32 => WavSampleFormat::Float32,
    };
    if fmt == WavSampleFormat::Pcm16 {
        let clipped = pcm16_clip_count(&s);
        if clipped > 0 {
            eprintln!(
                "warning: {clipped} sample value(s) exceed the 16-bit PCM range and will be \
                 clipped; lower --amp, raise --snr or use --format f32"
            );
        }
    }
    sa_io::write_wav_file(&a.output, &s, a.sr, fmt)
        .with_context(|| format!("writing {}", a.output.display()))?;
    writeln!(
        out,
        "Wrote {} samples ({:.3} s) to {}",
        n,
        a.dur,
        a.output.display()
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(args: &[&str]) -> Result<String> {
        let cli = Cli::try_parse_from(std::iter::once("sa").chain(args.iter().copied()))?;
        let mut out = Vec::new();
        match cli.command {
            Command::Info(a) => info(&a, &mut out)?,
            Command::Gen(a) => gen_signal(&a, &mut out)?,
        }
        Ok(String::from_utf8(out)?)
    }

    #[test]
    fn clip_count() {
        let s: Samples = vec![0.5f32, 1.0, -1.0, 0.9999, -1.2].into();
        assert_eq!(pcm16_clip_count(&s), 2); // 1.0 → 32768 and -1.2
        let c: Samples = vec![sa_core::Complex32::new(1.5, -1.5)].into();
        assert_eq!(pcm16_clip_count(&c), 2);
    }

    #[test]
    fn gen_then_info() {
        let dir = std::env::temp_dir().join(format!("sa-cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("bpsk.wav");
        let ps = p.to_str().unwrap();
        run(&[
            "gen", "bpsk", "--sr", "8000", "--freq", "1800", "--baud", "300", "--dur", "0.5",
            "--snr", "20", "-o", ps,
        ])
        .unwrap();
        let text = run(&["info", ps]).unwrap();
        assert!(text.contains("Format: PCM 16-bit"), "{text}");
        assert!(text.contains("Frames: 4000"), "{text}");
        assert!(text.contains("Duration: 0.500000 s"), "{text}");
        assert!(text.contains("channel L: peak"), "{text}");

        let p = dir.join("iq.wav");
        let ps = p.to_str().unwrap();
        run(&[
            "gen",
            "tone",
            "--complex",
            "--format",
            "f32",
            "--freq",
            "-500",
            "-o",
            ps,
        ])
        .unwrap();
        let text = run(&["info", ps]).unwrap();
        assert!(text.contains("Channels: 2"), "{text}");
        assert!(text.contains("Kind: real (stereo"), "{text}");
        assert!(text.contains("IEEE float 32-bit"), "{text}");
        assert!(text.contains("channel R: peak"), "{text}");

        // The same file read as RAW f32 I/Q: header bytes become samples, but it must decode.
        let text = run(&["info", ps, "--type", "f32", "--iq", "--raw-sr", "8000"]).unwrap();
        assert!(text.contains("Format: RAW f32 LE I/Q"), "{text}");
        assert!(text.contains("Kind: complex (I/Q)"), "{text}");
        assert!(text.contains("data I: peak"), "{text}");

        assert!(run(&["info", dir.join("missing.wav").to_str().unwrap()]).is_err());
        assert!(run(&["gen", "tone", "--sr", "0", "-o", ps]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
