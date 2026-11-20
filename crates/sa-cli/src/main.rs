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
    /// Render a sonogram PNG (same STFT and palettes as the app).
    Sonogram(SonogramArgs),
}

#[derive(Debug, Args)]
struct SonogramArgs {
    /// Input file (WAV, or any file with --raw).
    file: PathBuf,
    #[command(flatten)]
    raw: RawArgs,
    /// WAV channel to load (0 = L); ignored with --iq.
    #[arg(long, default_value_t = 0)]
    channel: u16,
    /// SizeFFT (power of two, 16..65536).
    #[arg(long, default_value_t = 1024)]
    fft: usize,
    /// Shear (step between FFT blocks in samples); default = SizeFFT.
    #[arg(long)]
    hop: Option<usize>,
    /// WinF: kaiser, hann, hamming, blackman, blackman-harris, flattop, rect.
    #[arg(long, default_value = "kaiser")]
    win: String,
    /// Kaiser β.
    #[arg(long, default_value_t = 8.0)]
    beta: f64,
    /// Image: dynamic range in dB.
    #[arg(long, default_value_t = 50.0)]
    image: f32,
    /// Level at the top of the palette, dBFS.
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    top: f32,
    /// ALC: normalize every FFT block by its strongest component.
    #[arg(long)]
    alc: bool,
    /// Palette: sa, gray, viridis, inferno.
    #[arg(long, default_value = "sa")]
    palette: String,
    /// Maximum image width; FFT columns are max-pooled to fit.
    #[arg(long, default_value_t = 2048)]
    max_width: usize,
    /// Maximum image height; bins are max-pooled to fit.
    #[arg(long, default_value_t = 2048)]
    max_height: usize,
    /// Output PNG.
    #[arg(short, long)]
    output: PathBuf,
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
    /// Add a real (or, with --complex, complex) tone FREQ:AMP on top of the signal; repeatable.
    #[arg(long = "add-tone", value_name = "FREQ:AMP", value_parser = parse_tone, allow_hyphen_values = true)]
    add_tone: Vec<(f64, f64)>,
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

fn parse_tone(s: &str) -> Result<(f64, f64), String> {
    let (f, a) = s
        .split_once(':')
        .ok_or_else(|| format!("expected FREQ:AMP, got '{s}'"))?;
    let f: f64 = f
        .trim()
        .parse()
        .map_err(|_| format!("bad frequency '{f}'"))?;
    let a: f64 = a
        .trim()
        .parse()
        .map_err(|_| format!("bad amplitude '{a}'"))?;
    if !(f.is_finite() && a.is_finite()) {
        return Err(format!("bad tone '{s}'"));
    }
    Ok((f, a))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut out = std::io::stdout().lock();
    run_command(cli.command, &mut out)
}

fn run_command(cmd: Command, out: &mut impl Write) -> Result<()> {
    match cmd {
        Command::Info(a) => info(&a, out),
        Command::Gen(a) => gen_signal(&a, out),
        Command::Sonogram(a) => sonogram(&a, out),
    }
}

fn raw_format(r: &RawArgs) -> RawFormat {
    RawFormat {
        sample_type: r.sample_type.unwrap_or(SampleType::I16),
        endianness: match r.endian {
            Endian::Little => Endianness::Little,
            Endian::Big => Endianness::Big,
        },
        interleaved_iq: r.iq,
        sample_rate: r.raw_sr,
    }
}

/// Load a signal: RAW with --raw/--type, else WAV channel `channel` (or I/Q with --iq).
fn load_signal(file: &PathBuf, r: &RawArgs, channel: u16) -> Result<sa_core::Signal> {
    if r.raw || r.sample_type.is_some() {
        let f = RawFile::open(file, raw_format(r))
            .with_context(|| format!("opening {}", file.display()))?;
        return Ok(f.read_signal()?);
    }
    let w = WavFile::open(file).with_context(|| format!("opening {}", file.display()))?;
    let sel = if r.iq {
        ChannelSelection::IQ
    } else {
        ChannelSelection::Single(channel)
    };
    Ok(w.read_signal(sel)?)
}

/// Max-pool groups of `factor` bins in every column (keeps narrow lines visible).
fn pool_bins(data: &[f32], bins: usize, factor: usize) -> (Vec<f32>, usize) {
    let out_bins = bins.div_ceil(factor);
    let cols = data.len() / bins.max(1);
    let mut out = Vec::with_capacity(cols * out_bins);
    for c in 0..cols {
        let col = &data[c * bins..(c + 1) * bins];
        out.extend(
            col.chunks(factor)
                .map(|g| g.iter().copied().fold(f32::NEG_INFINITY, f32::max)),
        );
    }
    (out, out_bins)
}

fn sonogram(a: &SonogramArgs, out: &mut impl Write) -> Result<()> {
    let window = sa_dsp::WindowKind::parse(&a.win, a.beta)
        .with_context(|| format!("unknown window '{}'", a.win))?;
    let palette = sa_render::Palette::parse(&a.palette)
        .with_context(|| format!("unknown palette '{}'", a.palette))?;
    let params = sa_dsp::StftParams {
        fft_size: a.fft,
        hop: a.hop.unwrap_or(a.fft),
        window,
    };
    let sig = load_signal(&a.file, &a.raw, a.channel)?;
    let stft = sa_dsp::Stft::new(params, sig.samples.kind())?;
    let cols = stft.n_columns(sig.samples.len());
    if cols == 0 {
        bail!("the signal is empty");
    }
    let pool = cols.div_ceil(a.max_width.max(1)).max(1);
    let spec = stft.compute_all(&sig.samples, pool);
    let factor = spec.bins.div_ceil(a.max_height.max(1)).max(1);
    let (data, bins) = if factor > 1 {
        pool_bins(&spec.data, spec.bins, factor)
    } else {
        (spec.data, spec.bins)
    };
    let map = sa_render::LevelMap {
        top_db: a.top,
        range_db: a.image,
        alc: a.alc,
    };
    let img = sa_render::render_columns(&data, &spec.peaks, bins, &map, palette);
    img.save_png(&a.output)
        .with_context(|| format!("writing {}", a.output.display()))?;
    writeln!(
        out,
        "Wrote {}x{} sonogram ({} FFT columns, {} per pixel; {} bins, {} per pixel; {} Hz/bin) to {}",
        img.width,
        img.height,
        cols,
        pool,
        spec.bins,
        factor,
        sig.info.sample_rate / a.fft as f64,
        a.output.display()
    )?;
    Ok(())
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

/// Element-wise sum of two signals of the same kind and length.
fn add_samples(a: &Samples, b: &Samples) -> Samples {
    match (a, b) {
        (Samples::Real(x), Samples::Real(y)) => x
            .iter()
            .zip(y.iter())
            .map(|(p, q)| p + q)
            .collect::<Vec<f32>>()
            .into(),
        (Samples::Complex(x), Samples::Complex(y)) => x
            .iter()
            .zip(y.iter())
            .map(|(p, q)| p + q)
            .collect::<Vec<_>>()
            .into(),
        _ => a.clone(),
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
    for &(f, amp) in &a.add_tone {
        let t = if a.complex {
            sa_gen::complex_tone(a.sr, n, f, amp)
        } else {
            sa_gen::tone(a.sr, n, f, amp, 0.0)
        };
        s = add_samples(&s, &t);
    }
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
        run_command(cli.command, &mut out)?;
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

    #[test]
    fn gen_with_tones_then_sonogram() {
        let dir = std::env::temp_dir().join(format!("sa-cli-sono-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("qpsk_tone.wav");
        let ws = wav.to_str().unwrap();
        run(&[
            "gen",
            "qpsk",
            "--sr",
            "8000",
            "--freq",
            "1800",
            "--baud",
            "600",
            "--dur",
            "2",
            "--amp",
            "0.3",
            "--add-tone",
            "3000:0.2",
            "--snr",
            "30",
            "-o",
            ws,
        ])
        .unwrap();
        let png = dir.join("s.png");
        let ps = png.to_str().unwrap();
        let text = run(&[
            "sonogram",
            ws,
            "-o",
            ps,
            "--fft",
            "256",
            "--hop",
            "128",
            "--win",
            "hann",
            "--palette",
            "viridis",
            "--max-width",
            "50",
        ])
        .unwrap();
        // 1 + ceil((16000 − 256) / 128) = 124 columns → 3 per pixel → 42 px wide; 129 bins.
        assert!(
            text.contains("Wrote 42x129 sonogram (124 FFT columns, 3 per pixel"),
            "{text}"
        );
        let bytes = std::fs::read(&png).unwrap();
        assert_eq!(&bytes[1..4], b"PNG");
        let text = run(&["sonogram", ws, "-o", ps, "--max-height", "64", "--alc"]).unwrap();
        assert!(text.contains("x57 sonogram"), "{text}"); // 513 bins / 9 per pixel
        assert!(run(&["sonogram", ws, "-o", ps, "--win", "nope"]).is_err());
        assert!(run(&["sonogram", ws, "-o", ps, "--fft", "1000"]).is_err());
        assert!(run(&["gen", "tone", "--add-tone", "abc", "-o", ws]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn bin_pooling() {
        let (d, b) = pool_bins(&[1.0, 5.0, 2.0, 0.0, 3.0, 4.0], 3, 2);
        assert_eq!((d, b), (vec![5.0, 2.0, 3.0, 4.0], 2));
    }
}
