# Signals Analyzer

[![CI](https://img.shields.io/github/check-runs/7ingsong/SignalsAnalyzer/main?label=CI)](https://github.com/7ingsong/SignalsAnalyzer/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/7ingsong/SignalsAnalyzer)](https://github.com/7ingsong/SignalsAnalyzer/releases)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)

An offline analyzer of recorded radio signals and a modern, cross-platform (macOS, Linux,
Windows) clone of **Signals Analyzer 6.2.6.7** from radioscanner.ru. Open a WAV, SigMF or raw
I/Q recording, mark the signal, prepare it, measure the symbol rate and carrier, and look inside
PSK/QAM, FSK/MFSK and OFDM signals down to a bit stream. Written in Rust with egui and wgpu.

![Sonogram of a QAM-16 signal with V/H markers, the Info overlay and the Waveform strip](assets/screenshots/qam16-sonogram.jpg)

| | |
|---|---|
| ![PhasePlane: QAM-16 constellation](assets/screenshots/qam16-phaseplane.jpg) | ![OFDM: Find CT on a WinDRM-like signal](assets/screenshots/ofdm-find-ct.png) |
| PhasePlane: QAM-16, carrier and clock locked | OFDM: Find CT correlation triangle (WinDRM-like) |
| ![MFSK-8 demodulator, dark theme](assets/screenshots/mfsk-dem-dark.png) | ![Signal Generator dialog](assets/screenshots/signal-generator.png) |
| MFSK dem on an 8-FSK signal (dark theme) | Signal Generator with the equivalent `sa gen` command |

All screenshots show synthetic signals made with `sa gen`.

## Features

- **Sonogram and markers:** GPU sonogram for multi-gigabyte files (SizeFFT up to 65536, Shear, WinF, ALC, HRes), V/H markers with SA's Info overlay, a Waveform strip under the sonogram; WAV, SigMF and raw I/Q with SA's Open file explorer; large files open as segments.
- **Preparation:** Filter, Remove band, Shift band down, Invert spectrum, Remove DC offset, I/Q → Real, Limiter, fractional Resample, Copy fragment, Playback. Results open in new windows; the source is never modified.
- **Measurements:** ADP (automatic Br), Measurement of Freq, Correction of BR, envelope and MFSK clock detectors, ACF / CCF, Spectrum, WF.
- **PSK/QAM:** Harmonics X^N, PhasePlane (carrier PLL, clock recovery, RRC, eye, MER/EVM, bits), ISD corrector.
- **FSK/MFSK:** phase detector, WF Sum with Count freqs, AOF, FSK-2 and MFSK dem (2–256 levels), VMW, bit stream viewer.
- **OFDM:** Find CT, ADP for OFDM, Calculator K, Resample to Fd, per-channel constellations, pilots and modulation ID.
- **Generator:** PSK, QAM, MSK/GMSK/GFSK, FSK/MFSK, C4FM, OFDM presets, pseudo-OFDM, with noise, multipath and Doppler.
- **Workflow:** sessions, Undo / Redo, export to WAV / RAW / SigMF, PNG / PDF, CSV and bits; light / dark theme; built-in user guide (F1) and interactive tours.
- **CLI:** every analysis is also available from the `sa` command-line tool.

## Download and install

Get the archive for your system from the [Releases page](https://github.com/7ingsong/SignalsAnalyzer/releases) (`SHA256SUMS.txt` has the checksums):

| System | Asset | Contents |
|---|---|---|
| macOS, Apple Silicon | `SignalsAnalyzer-<version>-macos-arm64.zip` | `Signals Analyzer.app` and `sa` |
| macOS, Intel | `SignalsAnalyzer-<version>-macos-x86_64.zip` | `Signals Analyzer.app` and `sa` |
| Linux x86_64 | `SignalsAnalyzer-<version>-linux-x86_64.tar.gz` | `signals-analyzer` and `sa` |
| Windows x86_64 | `SignalsAnalyzer-<version>-windows-x86_64.zip` | `signals-analyzer.exe` and `sa.exe` |

- **macOS** 11 or later. The app is ad-hoc signed, not notarized: right-click it and choose **Open**, or run `xattr -dr com.apple.quarantine "Signals Analyzer.app"`.
- **Linux:** built on Ubuntu 22.04 (glibc 2.35+); needs X11 or Wayland, a Vulkan or OpenGL driver, fontconfig and ALSA.
- **Windows:** unpack the zip and run `signals-analyzer.exe`.

## Quick start

1. **Open** a file (⌘O or drag and drop), or make one with **File ▸ Generate signal...** (⇧⌘N).
2. **Mark** the signal: left-drag a rectangle on the sonogram sets the V (time) and H (frequency) markers.
3. **Measure Br:** right-click → **Auto define params** (ADP); the result goes to every module opened next.
4. **PSK/QAM:** **X^N** (⇧⌘X) for n-Ary and the carrier, then **PhasePlane** (⌘P).
5. **OFDM:** **OFDM** (⇧⌘O) → **Find CT**, **ADP**, **Channels**.

**Help ▸ Tours** walks through these steps on generated signals; the
[user guide](docs/USER_GUIDE.md) (built in, **F1**) describes every window.

## Command-line tool `sa`

`sa` runs the same analysis code as the app and never modifies its input files:

```sh
sa gen qam16 --pulse rrc --freq 1800 --baud 1200 --dur 8 --snr 25 -o q.wav
sa measure adp q.wav --f 1000:2600
sa demod qam q.wav --fc 1800 --br 1200 --qam 16
sa gen ofdm --preset windrm --dur 20 --snr 25 --format f32 -o w.wav
sa ofdm find-ct w.wav --f 200:2900 --format csv > ct.csv
```

Full reference: [docs/CLI.md](docs/CLI.md).

## Build from source

Install Rust stable 1.95 or later with [rustup](https://rustup.rs), then:

```sh
git clone https://github.com/7ingsong/SignalsAnalyzer.git
cd SignalsAnalyzer
cargo build --release   # target/release/signals-analyzer and target/release/sa
```

On Linux (Debian / Ubuntu), install the development packages first:

```sh
sudo apt-get install -y --no-install-recommends \
  pkg-config libx11-dev libxcursor-dev libxrandr-dev libxi-dev \
  libxkbcommon-dev libxkbcommon-x11-dev libwayland-dev \
  libgl1-mesa-dev libvulkan-dev libfontconfig1-dev libasound2-dev
```

## Status and differences from SA

The current release covers most of SA 6.2.6.7 and adds sessions, undo, export, SigMF and
large-file segments. SA's 50 MB and 2 MHz limits are gone. A few behaviours differ (HRes method,
no PLL Hard, double-click hides markers instead of combining them); see
[Known limitations](docs/USER_GUIDE.md#known-limitations) for these and the measured accuracy limits.

## Contributing

[ARCHITECTURE.md](ARCHITECTURE.md) describes the stack, the crates and the key design
decisions; [REQUIREMENTS.md](REQUIREMENTS.md) lists the features with requirement IDs. Run the
checks before sending a change:

```sh
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
scripts/test.sh fast     # everything except the slow OFDM sweeps (~5 min)
scripts/test.sh ofdm     # only the OFDM suites (~12 min)
```

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

The original Signals Analyzer is the work of its authors at radioscanner.ru. This project is an
independent re-implementation and is not affiliated with them. It contains none of their code
or binaries.
