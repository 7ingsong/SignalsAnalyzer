# Signals Analyzer

[![CI](https://img.shields.io/github/check-runs/7ingsong/SignalsAnalyzer/main?label=CI)](https://github.com/7ingsong/SignalsAnalyzer/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/7ingsong/SignalsAnalyzer)](https://github.com/7ingsong/SignalsAnalyzer/releases)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)

An offline analyzer of recorded radio signals and a modern, cross-platform (macOS, Linux,
Windows) clone of **Signals Analyzer 6.2.6.7** from radioscanner.ru. Open a WAV or raw I/Q
recording, select the signal with markers, prepare it (filter, shift, resample), measure the
symbol rate and carrier, and look inside PSK/QAM, FSK/MFSK and OFDM signals, down to a bit
stream for an external decoder. It is an analyzer, not a real-time receiver or protocol
decoder. Written in Rust with egui and wgpu.

![Sonogram of a QAM-16 signal at 1200 Bd: V/H markers on the signal, the Info overlay with the measured Br and carrier](assets/screenshots/qam16-sonogram.jpg)

![PhasePlane on the same QAM-16 signal: carrier and clock locked, 16-point constellation](assets/screenshots/qam16-phaseplane.jpg)

*QAM-16, 1200 Bd, carrier 1800 Hz: the sonogram with the markers and the Info overlay (Br, Sc), then PhasePlane on the marked fragment.*

| | |
|---|---|
| ![PhasePlane: QAM-16 after the ISD corrector](assets/screenshots/phaseplane-qam16-isd.png) | ![OFDM window: Find CT on a WinDRM-like signal](assets/screenshots/ofdm-find-ct.png) |
| PhasePlane: QAM-16 through a multipath channel, after the ISD corrector | OFDM: Find CT correlation triangle on a WinDRM-like signal |
| ![MFSK-8 demodulator](assets/screenshots/mfsk-dem.png) | ![Open file explorer with quick preview](assets/screenshots/open-file-explorer.png) |
| MFSK dem: phase-detector output with levels and decisions | Open file explorer: raw I/Q detected from the file name, quick preview |
| ![Signal Generator dialog](assets/screenshots/signal-generator.png) | ![Sonogram of an 8-FSK signal](assets/screenshots/sonogram.jpg) |
| Signal Generator: an OFDM preset and the equivalent `sa gen` command | Sonogram of an 8-FSK signal with the waveform strip |

All screenshots show synthetic signals made with `sa gen`.

## Features

**Sonogram and markers**
- GPU sonogram that stays responsive on multi-gigabyte recordings; SizeFFT up to 65536, Shear,
  WinF, Image, automatic level, ALC, palettes.
- V markers (time) and H markers (frequency) as the input of every function, with SA's Info
  overlay (Fu, Fc, Fl, dF, t1, t2, dT, Br, Sc).
- WAV (PCM 8–32 bit, float), SigMF recordings (`.sigmf-meta` / `.sigmf-data` pairs and
  `.sigmf` archives, every datatype, metadata and annotations in the file info) and raw I/Q
  (cf32, cs16, cs8, cu8 and more) with SA's Open file explorer, quick preview, Use options and
  SDR file-name hints. Save As WAV, RAW or SigMF.

**Signal preparation** (each result opens in a new window; the source is never modified)
- Filter, Remove band, Remove rectangle, Shift band down (direct or inverted), Invert spectrum.
- I/Q → Real, Limiter, Derivative, Copy fragment, fractional Resample, Shift spectrum, Playback.

**Measurements**
- ADP (automatic Br), Measurement of Freq (better than 0.01 Hz on clean tones), Correction of BR.
- Envelope and MFSK clock detectors, ACF / CCF, averaged high-resolution Spectrum,
  WaveForm window with LPF / HPF.
- Measured Br and carrier propagate to every derived window and module.

**PSK/QAM**
- Harmonics X^N: carrier line, sidelines, suggested n-Ary.
- PhasePlane: carrier PLL, clock recovery, RRC, AFC, OQPSK; constellation, transitions,
  angles, eye; S/N, MER, EVM; bit output.
- ISD corrector: blind equalizer that cleans up multipath-distorted constellations.

**FSK/MFSK**
- Phase detector in Hz, WF Sum histogram with Count freqs, AOF.
- FSK-2 and MFSK demodulators (2–256 levels) with auto phase sync, Gray / APCO-25 maps,
  double half-wave detector; GMSK / MSK / GFSK helper.
- VMW raster and bit stream viewer with period and sync-word search.

**OFDM**
- Find CT (correlation triangle), ADP for OFDM (exact Br, LU/LG, offset, channel count),
  Calculator K with Magic K references, Resample to Fd.
- Channel analysis: symbol spectrum, constellations per channel, pilots, modulation ID,
  channels × symbols matrix; pseudo-OFDM.

**Generator**: PSK, QAM, π/4-DQPSK, MSK/GMSK/GFSK, FSK/MFSK, C4FM, OFDM presets (WinDRM and
others), pseudo-OFDM; noise, tones, multipath, Doppler. The same settings in the app and in
`sa gen`.

**Sessions and undo**: save and reopen a session (sources, operation chain, markers,
windows); Undo / Redo of operations, closed windows, marker and sonogram edits.

**Export**: Save As WAV / RAW with metadata (fractional sample rate, Br, carrier), window
images as PNG / PDF, result tables as CSV, bit streams as 0/1, bytes or HEX.

**Help**: the built-in user guide with search and context help (F1), and interactive tours of
the analysis workflows on generated signals (in place of SA's Demo clips).

**CLI**: every analysis is also available from the `sa` command-line tool.

## Download and install

Download the archive for your system from the
[Releases page](https://github.com/7ingsong/SignalsAnalyzer/releases):

| System | Asset | Contents |
|---|---|---|
| macOS, Apple Silicon | `SignalsAnalyzer-<version>-macos-arm64.zip` | `Signals Analyzer.app` and `sa` |
| macOS, Intel | `SignalsAnalyzer-<version>-macos-x86_64.zip` | `Signals Analyzer.app` and `sa` |
| Linux x86_64 | `SignalsAnalyzer-<version>-linux-x86_64.tar.gz` | `signals-analyzer` and `sa` |
| Windows x86_64 | `SignalsAnalyzer-<version>-windows-x86_64.zip` | `signals-analyzer.exe` and `sa.exe` |

`SHA256SUMS.txt` on the release page has the checksums.

**macOS.** The app is ad-hoc signed and not notarized. On first launch, right-click
`Signals Analyzer.app` and choose **Open**, or remove the quarantine flag:

```sh
xattr -dr com.apple.quarantine "Signals Analyzer.app"
```

macOS 11 or later is required.

**Linux.** The binaries are built on Ubuntu 22.04 (glibc 2.35 or later). At runtime they need
X11 or Wayland with libxkbcommon, a Vulkan or OpenGL driver, fontconfig, and ALSA
(`libasound2`) for playback. File dialogs use the XDG desktop portal.

**Windows.** Unpack the zip and run `signals-analyzer.exe`.

## Quick start

1. **Open a file.** **File ▸ Open file...** (⌘O) or drag a file onto the window. For raw I/Q
   recordings tick **Use options** and set Bits, Channels (`All - I/Q`) and Freq rate; names
   such as `rec_48000SPS.cf32` are recognised automatically. No recording at hand? Try
   **File ▸ Demo...** or **File ▸ Generate signal...** (⇧⌘N).
2. **Place the markers.** Left-drag a rectangle on the sonogram to set the V markers (time)
   and the H markers (frequency band) at once (a horizontal drag sets only V); Shift-drag or
   right-drag sets only the H markers. ⌘= zooms to the
   markers, ⌘0 resets the zoom, Space plays the fragment.
3. **Measure Br.** Right-click → **Auto define params** (ADP) on a few seconds of the signal.
   The result goes to Br in the Info overlay and to every module opened next.
4. **PSK/QAM.** Press **X^N** (⇧⌘X) to find n-Ary and the carrier from the N·Fc line, then
   **PhasePlane** (⌘P) to see the constellation. Use the ISD corrector inside PhasePlane on a
   distorted channel.
5. **OFDM.** Press **OFDM** (⇧⌘O): **Find CT** gives LU, LG and Br from the correlation
   triangle, **ADP** refines Br and counts the channels, **Channels** shows the per-channel
   constellations and pilots.

**Help ▸ Tours** walks through these workflows step by step on generated signals (First steps,
PSK/QAM, FSK/MFSK, OFDM), with **Do it for me** on every step. **Help ▸ Keyboard Shortcuts**
(⌘/) lists all shortcuts (⌘ is Ctrl on Linux and Windows). The
[user guide](docs/USER_GUIDE.md) describes every window and function; it is built in as
**Help ▸ User Guide...**, and **F1** opens it at the section of the topmost window.

## Command-line tool `sa`

`sa` runs the same analysis code as the app, for scripting and batch work. It never modifies
its input files. A few examples (each input is made by an earlier line):

```sh
sa gen qpsk --freq 1800 --baud 600 --dur 10 --amp 0.3 --add-tone 3000:0.1 --snr 25 -o q.wav
sa info q.wav
sa sonogram q.wav -o q.png --fft 1024 --hop 256 --win kaiser --image 50
sa measure adp q.wav --f 1200:2400
sa harmonics q.wav --auto --f 1000:2600
sa demod psk q.wav --fc 1800 --br 600 --n-ary 4 --bits b.txt --bits-format hex

sa gen qam16 --pulse rrc --freq 1800 --baud 1200 --dur 8 --snr 25 --multipath -o mp.wav
sa demod qam mp.wav --fc 1800 --br 1200 --qam 16 --isd mode=am

sa gen ofdm --preset windrm --sr 8000 --dur 20 --snr 25 --format f32 -o w.wav
sa ofdm find-ct w.wav --f 200:2900
sa ofdm adp w.wav --lu 171 --lg 42 --ls 213
sa ofdm find-ct w.wav --f 200:2900 --format csv > ct.csv
```

The full reference, including raw I/Q input, operations and the FSK/MFSK chain, is in
[docs/CLI.md](docs/CLI.md).

## Build from source

Install Rust stable with [rustup](https://rustup.rs) (1.95 or later), then:

```sh
git clone https://github.com/7ingsong/SignalsAnalyzer.git
cd SignalsAnalyzer
cargo build --release
```

The binaries are `target/release/signals-analyzer` (the desktop app) and `target/release/sa`
(the CLI). `cargo run --release -p sa-app -- file.wav` starts the app directly.

On Linux, install the development packages first (Debian / Ubuntu):

```sh
sudo apt-get install -y --no-install-recommends \
  pkg-config libx11-dev libxcursor-dev libxrandr-dev libxi-dev \
  libxkbcommon-dev libxkbcommon-x11-dev libwayland-dev \
  libgl1-mesa-dev libvulkan-dev libfontconfig1-dev libasound2-dev
```

## Project status and differences from SA

Version 0.1.0 covers most of SA 6.2.6.7: the sonogram and markers, signal preparation, the Br
and carrier measurements, PSK/QAM with PhasePlane and the ISD corrector, FSK/MFSK, OFDM, the
generator, plus sessions, undo and export, which SA does not have. The original program's help
is the reference for the methods and terminology; a regression suite (run on demand)
compares the results with the worked examples from SA's articles.

Known differences:

- **HRes** uses SA's method (an unsharp mask along frequency) on SA's dB levels of the displayed column rather than on SA's colour indices.
- **PLL Hard** (undocumented in SA 6.2.6.3) is not offered; PhasePlane has Slow / Medium / Quick.
- Double-click on the sonogram toggles the markers instead of SA's "combine markers".
- The phase detector's default LPF is 1.5·Br (MFSK) / Br (FSK-2) instead of SA's ≈ 0.6·Br.
- SA's 50 MB and 2 MHz limits are gone: multi-gigabyte files and high sample rates work.
- The interface is English only, using SA's original English terms.

See [Known limitations](docs/USER_GUIDE.md#known-limitations) in the user guide for the
measured accuracy limits.

## Contributing and development

- [ARCHITECTURE.md](ARCHITECTURE.md): the stack and the key design decisions.
- [REQUIREMENTS.md](REQUIREMENTS.md): the feature list with requirement IDs, derived from SA's
  help.

(Both are currently written in Russian.)

Run the checks before sending a change:

```sh
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
scripts/test.sh fast     # everything except the slow OFDM sweeps (~5 min)
scripts/test.sh ofdm     # only the OFDM suites (~12 min)
scripts/test.sh all      # everything
```

`cargo bench -p sa-dsp` measures the STFT throughput, `cargo bench -p sa-analysis` the time to
the first screen.

| Crate | Purpose |
|---|---|
| `sa-core` | Data model: samples (`f32` / `Complex<f32>`), V/H selection, signal parameters (Br, carrier), document graph |
| `sa-io` | WAV reader (own RIFF parser), RAW reader, WAV/RAW writers, read-only memory mapping |
| `sa-dsp` | Pure DSP: windows, STFT, FIR design and zero-phase filtering, band / shift / inversion, fractional resampler, tone measurement |
| `sa-analysis` | SA's analysis modules: tiled sonogram, operation registry shared by app and CLI, Br measurement, Harmonics, PhasePlane, ISD, FSK/MFSK, OFDM, CSV export |
| `sa-gen` | Deterministic test signals (the generator) |
| `sa-jobs` | Background jobs with progress and cancellation |
| `sa-render` | Palettes, dB → colour mapping, wgpu sonogram renderer, PNG / PDF writer |
| `sa-session` | Session files and replay |
| `sa-app` | Desktop application, binary `signals-analyzer` |
| `sa-cli` | Command-line tool, binary `sa` |

`sa-dsp` and `sa-analysis` do not depend on the UI; every operation can be called from the CLI.

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

The original Signals Analyzer is the work of its authors at radioscanner.ru. This project is an
independent re-implementation and is not affiliated with them. It contains none of their code
or binaries.
