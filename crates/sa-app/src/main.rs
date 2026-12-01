//! Signals Analyzer desktop application.

mod aof_view;
mod app;
mod audio;
mod bits_view;
mod fsk_view;
mod harmonics_view;
mod hist_panel;
mod loader;
mod ofdm_view;
mod overview;
mod params_bar;
mod phaseplane_view;
mod plot_util;
mod results;
mod screenshot;
mod sonogram_view;
mod spectrum_view;
mod view_state;
mod vmw_view;
mod wave_view;

use std::path::PathBuf;
use std::time::Duration;

use clap::Parser;

/// Signals Analyzer: offline analysis of recorded radio signals.
#[derive(Debug, Parser)]
#[command(name = "signals-analyzer", version)]
struct Args {
    /// Files to open.
    files: Vec<PathBuf>,
    /// Screenshot mode: open the files, wait for the sonograms, save a PNG and exit.
    #[arg(long, value_name = "PNG")]
    screenshot: Option<PathBuf>,
    /// Window size (logical points) as WIDTHxHEIGHT.
    #[arg(long, value_name = "WxH", value_parser = parse_size)]
    size: Option<(f32, f32)>,
    /// Place V markers at A:B seconds (screenshot mode).
    #[arg(long, value_name = "A:B", value_parser = parse_pair, allow_hyphen_values = true)]
    select_time: Option<(f64, f64)>,
    /// Place H markers at LO:HI Hz (screenshot mode).
    #[arg(long, value_name = "LO:HI", value_parser = parse_pair, allow_hyphen_values = true)]
    select_freq: Option<(f64, f64)>,
    /// Initial SizeFFT.
    #[arg(long)]
    fft: Option<usize>,
    /// Initial Shear (samples).
    #[arg(long)]
    hop: Option<usize>,
    /// Initial WinF: kaiser, hann, hamming, blackman, blackman-harris, flattop, rect.
    #[arg(long)]
    win: Option<String>,
    /// Kaiser β for --win kaiser.
    #[arg(long, default_value_t = 8.0)]
    beta: f64,
    /// Initial palette: sa, gray, viridis, inferno.
    #[arg(long)]
    palette: Option<String>,
    /// Initial Image (dynamic range, dB).
    #[arg(long)]
    image: Option<f32>,
    /// Load stereo files given on the command line as I/Q without asking.
    #[arg(long)]
    iq: bool,
    /// Show the waveform strip.
    #[arg(long)]
    waveform: bool,
    /// Turn ALC on.
    #[arg(long)]
    alc: bool,
    /// Initial time zoom A:B seconds.
    #[arg(long, value_name = "A:B", value_parser = parse_pair, allow_hyphen_values = true)]
    view_time: Option<(f64, f64)>,
    /// Initial frequency zoom LO:HI Hz.
    #[arg(long, value_name = "LO:HI", value_parser = parse_pair, allow_hyphen_values = true)]
    view_freq: Option<(f64, f64)>,
    /// Apply an operation to the first file after loading (e.g. `filter`, `resample`); the
    /// result opens in a new window. Uses --select-time / --select-freq as the markers.
    #[arg(long, value_name = "NAME")]
    op: Option<String>,
    /// Operation parameter KEY=VALUE (e.g. `sr=8061.58`, `hz=-100`); repeatable.
    #[arg(long = "op-arg", value_name = "KEY=VALUE")]
    op_args: Vec<String>,
    /// Screenshot mode: open a window on the target document (the --op result, or the first
    /// file): spectrum, wf, acf, ccf, phaseplane, harmonics. Repeatable.
    #[arg(long = "open", value_name = "WINDOW")]
    open: Vec<String>,
    /// Screenshot mode: run a measurement on the target document: freq (Measurement of
    /// Freq), adp. Repeatable.
    #[arg(long = "measure", value_name = "WHAT")]
    measure: Vec<String>,
    /// PhasePlane setting KEY=VALUE for --open phaseplane (fc, br, n, kind, display=points|
    /// transitions|trajectory|angles|eye, relative=1, pll, rrc, clock=off, offset, mode=
    /// spectrum, bits=1, isd=am|xn|both, isd_degree, isd_before=1, then_n=N: re-demodulate with
    /// n-Ary N after the first result). Also the settings of the M5 windows: wfhist lo/hi;
    /// aof block/step; fsk2/mfsk br, levels, lo, hi, threshold, map=apco25, format, pos;
    /// vmw period (ms), detune, step, rows, start, align=1; bits width, pattern, errors;
    /// ofdm tab=findct|adp|calck|channels, auto=findct|adp|channels, min_br, max_br,
    /// symbols, klist=1, autocorrect=1, bin, relative=1, each, start_plus, symbol,
    /// matrix=amp|phase|rel.
    /// Repeatable.
    #[arg(long = "demod", value_name = "KEY=VALUE")]
    demod: Vec<String>,
    /// V markers A:B seconds on the --op result.
    #[arg(long, value_name = "A:B", value_parser = parse_pair, allow_hyphen_values = true)]
    derived_select_time: Option<(f64, f64)>,
    /// H markers LO:HI Hz on the --op result.
    #[arg(long, value_name = "LO:HI", value_parser = parse_pair, allow_hyphen_values = true)]
    derived_select_freq: Option<(f64, f64)>,
    /// Screenshot timeout in seconds.
    #[arg(long, default_value_t = 30.0)]
    timeout: f64,
}

fn parse_size(s: &str) -> Result<(f32, f32), String> {
    let (w, h) = s
        .split_once(['x', 'X'])
        .ok_or_else(|| format!("expected WxH, got '{s}'"))?;
    let w: f32 = w.parse().map_err(|_| format!("bad width '{w}'"))?;
    let h: f32 = h.parse().map_err(|_| format!("bad height '{h}'"))?;
    if !(w >= 320.0 && h >= 240.0 && w.is_finite() && h.is_finite()) {
        return Err("size must be at least 320x240".into());
    }
    Ok((w, h))
}

fn parse_pair(s: &str) -> Result<(f64, f64), String> {
    let (a, b) = s
        .split_once(':')
        .ok_or_else(|| format!("expected A:B, got '{s}'"))?;
    let a: f64 = a.trim().parse().map_err(|_| format!("bad number '{a}'"))?;
    let b: f64 = b.trim().parse().map_err(|_| format!("bad number '{b}'"))?;
    if !(a.is_finite() && b.is_finite()) {
        return Err(format!("bad range '{s}'"));
    }
    Ok((a, b))
}

fn main() -> eframe::Result {
    let args = Args::parse();
    let window = match &args.win {
        Some(w) => match sa_dsp::WindowKind::parse(w, args.beta) {
            Some(k) => Some(k),
            None => {
                eprintln!("unknown window '{w}'");
                std::process::exit(2);
            }
        },
        None => None,
    };
    let palette = match &args.palette {
        Some(p) => match sa_render::Palette::parse(p) {
            Some(k) => Some(k),
            None => {
                eprintln!("unknown palette '{p}'");
                std::process::exit(2);
            }
        },
        None => None,
    };
    let op = match &args.op {
        Some(name) => {
            let mut kv = Vec::new();
            for a in &args.op_args {
                let Some((k, v)) = a.split_once('=') else {
                    eprintln!("expected KEY=VALUE, got '{a}'");
                    std::process::exit(2);
                };
                kv.push((k.to_string(), v.to_string()));
            }
            match sa_analysis::Operation::parse(name, &kv) {
                Ok(op) => Some(op),
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(2);
                }
            }
        }
        None => None,
    };
    let mut open = Vec::new();
    for o in &args.open {
        open.push(match o.to_ascii_lowercase().as_str() {
            "spectrum" => app::StartupOpen::Spectrum,
            "wf" | "wave" | "waveform" => app::StartupOpen::Wave,
            "acf" => app::StartupOpen::Acf,
            "ccf" => app::StartupOpen::Ccf,
            "phaseplane" | "pp" => app::StartupOpen::PhasePlane,
            "harmonics" | "xn" => app::StartupOpen::Harmonics,
            "wfhist" | "sum" | "count" => app::StartupOpen::WaveHist,
            "aof" => app::StartupOpen::Aof,
            "fsk2" => app::StartupOpen::Fsk2,
            "mfsk" => app::StartupOpen::Mfsk,
            "vmw" => app::StartupOpen::Vmw,
            "bits" => app::StartupOpen::Bits,
            "ofdm" => app::StartupOpen::Ofdm,
            _ => {
                eprintln!(
                    "unknown window '{o}' (spectrum, wf, acf, ccf, phaseplane, harmonics, \
                     wfhist, aof, fsk2, mfsk, vmw, bits, ofdm)"
                );
                std::process::exit(2);
            }
        });
    }
    let mut measure = Vec::new();
    for m in &args.measure {
        measure.push(match m.to_ascii_lowercase().as_str() {
            "freq" => app::StartupMeasure::Freq,
            "adp" => app::StartupMeasure::Adp,
            _ => {
                eprintln!("unknown measurement '{m}' (freq, adp)");
                std::process::exit(2);
            }
        });
    }
    let view = sonogram_view::StartupView {
        fft_size: args.fft,
        hop: args.hop,
        window,
        palette,
        alc: args.alc,
        show_waveform: args.waveform,
        image_db: args.image,
        view_time: args.view_time,
        view_freq: args.view_freq,
    };
    let (w, h) = args.size.unwrap_or((1280.0, 800.0));
    let opts = app::StartupOptions {
        files: args.files,
        screenshot: args.screenshot.map(|path| screenshot::ScreenshotOptions {
            path,
            select_time: args.select_time,
            select_freq: args.select_freq,
            timeout: Duration::from_secs_f64(args.timeout.max(1.0)),
        }),
        view,
        iq: args.iq,
        op,
        open,
        measure,
        derived_time: args.derived_select_time,
        derived_freq: args.derived_select_freq,
        demod: args
            .demod
            .iter()
            .filter_map(|kv| {
                kv.split_once('=')
                    .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
            })
            .collect(),
    };
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Signals Analyzer")
            .with_inner_size([w, h])
            .with_min_inner_size([640.0, 400.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "Signals Analyzer",
        options,
        Box::new(|cc| Ok(Box::new(app::SaApp::new(cc, opts)))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arg_parsers() {
        assert_eq!(parse_size("1400x900"), Ok((1400.0, 900.0)));
        assert!(parse_size("10x10").is_err());
        assert!(parse_size("abc").is_err());
        assert_eq!(parse_pair("1.5:2"), Ok((1.5, 2.0)));
        assert_eq!(parse_pair("-100:100"), Ok((-100.0, 100.0)));
        assert!(parse_pair("1").is_err());
        let a = Args::try_parse_from([
            "signals-analyzer",
            "--screenshot",
            "o.png",
            "--select-freq",
            "-500:500",
            "a.wav",
        ])
        .unwrap();
        assert_eq!(a.select_freq, Some((-500.0, 500.0)));
        assert_eq!(a.files, vec![PathBuf::from("a.wav")]);
    }
}
