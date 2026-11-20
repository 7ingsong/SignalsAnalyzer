# Signals Analyzer

A cross-platform (macOS first, then Linux and Windows) re-implementation of
**Signals Analyzer 6.2.6.7** for offline analysis of recorded radio signals:
sonogram, V/H-marker selection, signal preparation, Br/carrier measurement,
PSK/QAM, FSK/MFSK and OFDM analysis. It is an analyzer, not a real-time
receiver or protocol decoder.

Written in Rust with egui/eframe and wgpu. See [REQUIREMENTS.md](REQUIREMENTS.md)
for the feature list and [ARCHITECTURE.md](ARCHITECTURE.md) for the design and milestones.

Status: **M0**: workspace, WAV/RAW loading, app skeleton, CLI, test signal generator.

## Build and run

Requires Rust stable (via [rustup](https://rustup.rs)). On Linux, install the X11/Wayland
development packages listed in `.github/workflows/ci.yml`.

```sh
cargo run --release -p sa-app -- [files.wav...]   # desktop app ("signals-analyzer")
cargo run --release -p sa-cli -- info rec.wav     # CLI ("sa")
cargo run --release -p sa-cli -- info rec.cs16 --type i16 --iq --raw-sr 2400000
cargo run --release -p sa-cli -- gen bpsk --sr 8000 --freq 1800 --baud 300 --dur 5 --snr 20 -o bpsk.wav
cargo test --workspace
```

Source files are always opened read-only and never modified.

## Crate layout

| Crate | Purpose |
|---|---|
| `sa-core` | Data model: samples (`f32` / `Complex<f32>`), V/H selection, signal parameters (Br, carrier), document graph |
| `sa-io` | WAV reader (own RIFF parser: PCM 8/16/24/32, float 32/64, extensible), RAW reader, WAV/RAW writers, read-only mmap |
| `sa-dsp` | Pure DSP math (FFT, filters, resampler, detectors) with no UI dependencies (stub) |
| `sa-analysis` | SA analysis modules (PhasePlane, AOF, OFDM, ...), no UI dependencies (stub) |
| `sa-gen` | Deterministic test signals: tones, Gaussian noise at a given SNR, BPSK/QPSK |
| `sa-jobs` | Background jobs with progress and cancellation |
| `sa-render` | wgpu rendering for sonogram/constellation (stub) |
| `sa-app` | Desktop application, binary `signals-analyzer` |
| `sa-cli` | Command-line tool, binary `sa` |

## License

Licensed under either of MIT or Apache-2.0, at your option.
