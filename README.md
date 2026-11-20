# Signals Analyzer

A cross-platform (macOS first, then Linux and Windows) re-implementation of
**Signals Analyzer 6.2.6.7** for offline analysis of recorded radio signals:
sonogram, V/H-marker selection, signal preparation, Br/carrier measurement,
PSK/QAM, FSK/MFSK and OFDM analysis. It is an analyzer, not a real-time
receiver or protocol decoder.

Written in Rust with egui/eframe and wgpu. See [REQUIREMENTS.md](REQUIREMENTS.md)
for the feature list and [ARCHITECTURE.md](ARCHITECTURE.md) for the design and milestones.

Status: **M1**: GPU sonogram window (tiles + LOD), V/H markers, info fields A–G, zoom.

## Build and run

Requires Rust stable (via [rustup](https://rustup.rs)). On Linux, install the X11/Wayland
development packages listed in `.github/workflows/ci.yml`.

```sh
cargo run --release -p sa-app -- [files.wav...]   # desktop app ("signals-analyzer")
cargo run --release -p sa-cli -- info rec.wav     # CLI ("sa")
cargo run --release -p sa-cli -- info rec.cs16 --type i16 --iq --raw-sr 2400000
cargo run --release -p sa-cli -- gen bpsk --sr 8000 --freq 1800 --baud 300 --dur 5 --snr 20 -o bpsk.wav
cargo run --release -p sa-cli -- gen qpsk --freq 1800 --baud 600 --dur 10 --amp 0.3 --add-tone 3000:0.1 --snr 25 -o q.wav
cargo run --release -p sa-cli -- sonogram q.wav -o q.png --fft 1024 --hop 256 --win kaiser --image 50 --palette sa
cargo test --workspace
cargo bench -p sa-dsp      # STFT throughput;  cargo bench -p sa-analysis: first-screen time
```

## Sonogram window

Upper toolbar: **SizeFFT**, **Shear** (step between FFT blocks; quick choices Size, Size/2,
Size/4), **Image** (dynamic range below **Top**), **WinF** (Kaiser with β, Hann, Hamming,
Blackman, Blackman-Harris, Flat-top, Rectangular), **Fmin/Fmax** (highlighted when not the full
band), **ALC**, palette. Image/Top/ALC/palette only change the shader; SizeFFT/Shear/WinF
recompute the tiles in the background while the old image stays visible. The sonogram is
max-pooled in time and in frequency to the screen resolution (time/frequency LOD), so short
bursts and narrow lines stay visible even at SizeFFT 65536; zooming in shows full resolution. Areas without data
(before the start / after the end of the file) are dark blue.

Mouse and trackpad:

| Action | Effect |
|---|---|
| Left-drag in the sonogram | Set the V markers (time) |
| Shift + left-drag in the sonogram, or left-drag on the frequency axis | Set the H markers (frequency) |
| Left-drag on the time axis | Set the V markers |
| Drag a marker line or its handle | Move that marker |
| Double-click | Hide the markers / show them again (SA's "combine markers" variant of the double-click is intentionally replaced by this toggle) |
| Wheel, two-finger scroll | Pan time |
| Cmd/Ctrl + wheel, pinch | Zoom time around the pointer |
| Alt/Option + wheel or pinch | Zoom frequency around the pointer |
| Right- or middle-drag | Pan time |
| Scroll bar under the sonogram | Drag or click to move through the file |

Lower toolbar: **Zoom to H band** (frequency to the H markers, time to the V markers if set),
**Zoom back**, **Zoom reset**, **Waveform** strip, cursor readout (time, frequency, level) and the
progress indicator with **Stop**. Info fields: A/B H-marker frequencies, C = |B−A|,
D = Δt between the V markers (`MM:SS.mmm.uuu`), E = 1/Δt, F/G = times of the V markers.

### Screenshot mode

For visual checks and documentation the app can render a window and exit:

```sh
signals-analyzer --screenshot out.png --size 1400x900 [--iq] [--fft 1024 --hop 256 --win hann \
    --palette viridis --image 60 --alc --waveform --view-time 2:4 --view-freq 1000:3000 \
    --select-time 2.5:3.0 --select-freq 1500:2100 --timeout 30] files...
```

It waits until the files are loaded and the visible sonogram tiles are computed (or the
timeout), saves the PNG (physical pixels) and quits. Stereo files load channel L, or I/Q with
`--iq`.

Source files are always opened read-only and never modified.

## Crate layout

| Crate | Purpose |
|---|---|
| `sa-core` | Data model: samples (`f32` / `Complex<f32>`), V/H selection, signal parameters (Br, carrier), document graph |
| `sa-io` | WAV reader (own RIFF parser: PCM 8/16/24/32, float 32/64, extensible), RAW reader, WAV/RAW writers, read-only mmap |
| `sa-dsp` | Pure DSP math with no UI dependencies: window functions, STFT (realfft/rustfft + rayon) |
| `sa-analysis` | SA analysis modules, no UI dependencies: tiled LOD sonogram model with background worker and LRU cache |
| `sa-gen` | Deterministic test signals: tones, Gaussian noise at a given SNR, BPSK/QPSK |
| `sa-jobs` | Background jobs with progress and cancellation |
| `sa-render` | Palettes and dB→colour mapping (CPU, shared with the shader); wgpu sonogram renderer (feature `gpu`) |
| `sa-app` | Desktop application, binary `signals-analyzer` |
| `sa-cli` | Command-line tool, binary `sa` |

## License

Licensed under either of MIT or Apache-2.0, at your option.
