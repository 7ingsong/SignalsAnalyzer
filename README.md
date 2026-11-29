# Signals Analyzer

A cross-platform (macOS first, then Linux and Windows) re-implementation of
**Signals Analyzer 6.2.6.7** for offline analysis of recorded radio signals:
sonogram, V/H-marker selection, signal preparation, Br/carrier measurement,
PSK/QAM, FSK/MFSK and OFDM analysis. It is an analyzer, not a real-time
receiver or protocol decoder.

Written in Rust with egui/eframe and wgpu. See [REQUIREMENTS.md](REQUIREMENTS.md)
for the feature list and [ARCHITECTURE.md](ARCHITECTURE.md) for the design and milestones.

Status: **M4**: PSK/QAM analysis — Harmonics X^N window (H-1…H-3: N·Fc line, sidelines, suggested
n-Ary), PhasePlane demodulator and window (P-1, P-2, P-10…P-25: carrier PLL, Gardner clock
recovery, RRC, AFC, OQPSK auto-detect, absolute/relative constellation, density heatmap,
transitions, trajectory, angles + histogram, eye diagram, S/N/MER/EVM, lock indicators, dynamic
display, bit stream E-3) and the ISD corrector (P-30…P-35, blind fractionally spaced equalizer);
on top of **M3**: measurement of Br and carrier — Envelope (T-6) and MFSK clock (T-7) detectors,
Measurement of Freq (C-3), ADP (B-2), ACF/CCF (T-10, T-22), Correction of BR (C-4), averaged
Spectrum window (SP-1/SP-2), WaveForm window with LPF/HPF (W-1..W-7, W-9), Params bar (G-5);
on top of **M2**: signal preparation — Filter, Remove band/rectangle, Shift band down (direct /
inverted), Invert spectrum, I/Q → Real, Limiter, Derivative, Copy fragment, fractional Resample,
Shift spectrum, Save As, History, Playback (on top of M1: GPU sonogram, V/H markers, A–G, zoom).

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
cargo run --release -p sa-cli -- op filter q.wav --f 1500:2100 -o filtered.wav
cargo run --release -p sa-cli -- op resample q.wav --sr 8061.58 -o r.wav   # also: shift --hz, shift_down, ...
cargo run --release -p sa-cli -- measure adp q.wav --f 1200:2400 [--t 1:9] [--json]
cargo run --release -p sa-cli -- op envelope q.wav --f 1200:2400 -o env.wav
cargo run --release -p sa-cli -- measure freq env.wav --f 580:620           # clock line → Br
cargo run --release -p sa-cli -- measure spectrum env.wav --fft 65536 --avg max --peaks 5 --csv s.csv
cargo run --release -p sa-cli -- op correct-br q.wav --param measured=2373 --param nominal=2400 -o c.wav
cargo run --release -p sa-cli -- harmonics q.wav --auto --f 1000:2600      # X^N: n-Ary, Fc, Br
cargo run --release -p sa-cli -- demod psk q.wav --fc 1800 --br 600 --n-ary 4 --bits b.txt --bits-format hex --differential
cargo run --release -p sa-cli -- gen qam16 --pulse rrc --freq 1800 --baud 1200 --dur 8 --snr 25 --multipath -o mp.wav
cargo run --release -p sa-cli -- op isd-correct mp.wav -o eq.wav mode=am br=1200 carrier=1800 constellation=qam16
cargo run --release -p sa-cli -- demod qam eq.wav --iq --fc 0 --br 1200 --rrc off --no-clock   # ISD output is re-timed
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

### Operations (lower toolbar, SA's T-functions)

Every operation runs in the background (progress + **Stop** in the status bar) and opens its
result in a **new window** titled with its provenance (`q.wav ▸ Filter 1500–2100 Hz`); the
source window is never changed. Buttons are disabled, with a tooltip saying why, when the
required markers are missing.

| Button | SA function | Needs |
|---|---|---|
| Filter / Remove band | T-3 / T-4: keep / cut the H band (steep zero-phase FIR, edges outside the band, ≥ 90 dB) | H |
| Remove rectangle | T-5: cut the H band between the V markers only (5 ms crossfades) | V + H |
| Shift band down / (inv.) | T-15 / T-16: move the H band to just above 0 Hz, without / with inversion (guard 5 % of the bandwidth) | H |
| Invert spectrum | T-17: mirror inside the H band, or the whole spectrum without H markers | – |
| I/Q → Real | T-14: complex at SR → real at 2·SR, f → f + SR/2 | I/Q |
| Limiter, Derivative | T-13, T-21 | – |
| Copy fragment | T-18: the V fragment, sample-exact | V |
| Resample [SR] | T-19: fractional target SR (e.g. 8061.58), polyphase windowed sinc, ≥ 90 dB | – |
| Shift spectrum [Δf] | T-20: by a fractional Δf (real signals via the analytic signal) | – |
| ▶ Play | T-2: V fragment or whole file on the default audio device; any other action stops it | – |

**Edge** sets the transition width of the band operations (default *auto* = 2 × the sonogram bin
width, `2·SR/SizeFFT`; the tooltip shows the resulting filter length). Results larger than
2³¹ samples or half of the physical memory are refused with a message.

### Br / carrier measurement (M3)

The **Br / Fc** toolbar row and the context menu:

| Button | SA function | Result |
|---|---|---|
| Envelope | T-6 quadrature amplitude detector: \|z\| of the analytic signal of the H band (whole band without H), V fragment or whole record, mean removed | new window; its spectrum shows a line at Br for PSK/QAM |
| MFSK clock | T-7 modified amplitude detector: \|d/dt\| of the smoothed instantaneous frequency | new window; line at Br also for constant-envelope FSK/MFSK/GMSK |
| ACF | T-10 normalized autocorrelation of the V fragment | ACF window: lag (ms) with a peak list (lag, 1/lag) |
| CCF | T-22 normalized CCF of the V fragment with the whole record | drawn over the signal in the WF window, fragment in yellow |
| Spectrum | SP-1/SP-2 averaged spectrum (SizeFFT ≤ 2²⁰, zero-padding, WinF, overlap, mean / max-hold, dB / linear), Fl/Fu markers, peak list | Spectrum window; right-click → Measurement of Freq of the Fl–Fu range |
| ADP | B-2: Br from both detectors (harmonic consistency), refined; confidence and candidates | result window with **Set as Br** |
| Measure Freq | C-3: strongest line in V × H, ≤ 0.01 Hz on clean tones, with SNR and accuracy | result window with **Set as Br / Set as Carrier / Copy** |
| Correct Br [→ nominal] | C-4: resample so that the document's Br becomes the nominal one (SR unchanged, all frequencies × nominal/measured) | new window |

Every window has a **Params bar** with the current **Br** and **Carrier** and their source
(measured / ADP / manual); typing a value makes it manual. Derived windows inherit them, and the
History panel shows them.

**WaveForm** (context menu → WaveForm): min/max-decimated time plot (I, Q, \|z\| for I/Q), left-drag
sets the V markers (shared with the sonogram) with F/G/D/E readout, Zoom to V, Full, Auto Y or
Scale/Offset, Full screen, **LPF** (cut-off, cycles), **HPF**/DC-block, Copy fragment, ACF, CCF,
quick **Freq** of the V fragment (zero crossings), Measure Freq, Spectrum, Save As. Results of
WF functions open as WF windows (**Sonogram** switches the view).

Right-click the sonogram for **Save As…** (WAV float32/PCM16 or RAW float32/int16; I/Q as stereo
WAV or interleaved RAW). A fractional sample rate is kept exactly: WAV files get an extra `saSR`
chunk (read back by this program; the header holds the rounded rate), RAW files a `<file>.json`
sidecar that **Open As Data** uses to prefill its dialog. Saving over a source file is refused. **Window → History** shows the document graph; click to focus a window.
The same operations are available as `sa op <name> <file> [--t A:B] [--f LO:HI] ...`.

### PSK/QAM analysis (M4)

**Harmonics** (Br / Fc row, or the context menu; needs V × H): spectrum of the selection raised to
the power N (normalized `z^N/|z|^(N−1)` by default) with the marker N·Fc, ◀/▶ to change N, a
Carrier field with ±1 / ±0.1 / ±0.01 Hz, click in the plot to move the marker, **Measurement of
Freq** of the line (divided by N), **Set as Carrier**, **Set n-Ary**, **PhasePlane**. The first run
searches N = 2, 4, 8, 16 and suggests the smallest with a clear line (a weak line at N = 4 hints at
QAM); the sidelines N·Fc ± Br give Br. A line pair without a centre line at X² is reported as
MSK/GMSK-like (carrier = centre, Br = spacing). For PSK-16 the comb of lines is almost flat; the
carrier line is chosen with the spectral centroid of the signal.

**PhasePlane** (needs V × H; several windows can be open): mode *Spectrum* / *Phase plane*; Br,
Carrier and n-Ary are bound to the Params bar of the document; PSK (n-Ary 1…32, 1 = carrier PLL
off), π/4-DQPSK or QAM-16/32/64 (QAM-32 cross has no usable X⁴ line: enter its carrier to within a
few Hz); PLL Slow/Medium/Fast; RRC α; Clock sync and manual clock phase; exact phase
tune; Offset off / OQPSK / auto (with confidence); AFC; NonStop; Continuous. Displays: Points
(density heatmap), Transitions, Trajectory, Angles (with histogram and peak list), Eye (I and Q);
Absolute / Relative; ▶ Start / ■ Stop with speed, delay (tail length), brightness and Erase. The
side panel shows carrier / clock lock lamps (referenced to the constellation's noise baseline, so
dense QAM never reads "locked" on noise), S/N, MER, EVM, final Fc and Br, and warnings (e.g. a real
signal whose carrier is too close to 0 Hz). **Bits**: 0/1, bytes, HEX with `x`, or the code map
(32 symbols, 64 for QAM-64), differential decoding (phase steps), Swap I/Q (OQPSK lock state),
Copy / Save…. The signal selector
loads another window's document (P-23).

**ISD corrector** (panel in PhasePlane): AM and/or X^N criterion, degree, Improved
(decision-directed after convergence), blocks, taps; Step / Auto / Stop / Reset; convergence plot
(MER and cost per step), X^N spectrum of the corrected signal with the expected lines, Before /
After constellation, **Save as new document** (I/Q at 8 samples per symbol, carrier = residual
offset; PhasePlane opens it with clock sync and RRC off because it is already re-timed). The
corrector keeps the best taps (never worse than uncorrected); changed taps / blocks apply to the
next Step, a changed carrier / Br / RRC / constellation needs Reset.

**Save As keeps the document's metadata**: WAV files get an `saOP` chunk (JSON: the operation,
Br / carrier / n-Ary with their sources, demodulation hints), RAW files a `"meta"` entry in the
sidecar; reopening restores the parameters, and a reopened ISD output opens PhasePlane with clock
sync and RRC off.

### Screenshot mode

For visual checks and documentation the app can render a window and exit:

```sh
signals-analyzer --screenshot out.png --size 1400x900 [--iq] [--fft 1024 --hop 256 --win hann \
    --palette viridis --image 60 --alc --waveform --view-time 2:4 --view-freq 1000:3000 \
    --select-time 2.5:3.0 --select-freq 1500:2100 --op filter --op-arg sr=8061.58 --timeout 30 \
    --open spectrum|wf|acf|ccf|phaseplane|harmonics --measure freq|adp --derived-select-freq 1200:1270 \
    --demod fc=1800 --demod br=1200 --demod n=4 --demod display=eye --demod relative=1 --demod isd=am] files...
```

`--op` applies an operation to the first file (with the `--select-*` markers); `--open` /
`--measure` act on its result (with `--derived-select-*` markers) or, without `--op`, on the file. It waits until the files are loaded and the visible sonogram tiles are computed (or the
timeout), saves the PNG (physical pixels) and quits. Stereo files load channel L, or I/Q with
`--iq`.

Source files are always opened read-only and never modified.

## Crate layout

| Crate | Purpose |
|---|---|
| `sa-core` | Data model: samples (`f32` / `Complex<f32>`), V/H selection, signal parameters (Br, carrier), document graph |
| `sa-io` | WAV reader (own RIFF parser: PCM 8/16/24/32, float 32/64, extensible), RAW reader, WAV/RAW writers, read-only mmap |
| `sa-dsp` | Pure DSP math with no UI dependencies: window functions, STFT, FIR design + zero-phase overlap-save, band/shift/inversion ops, fractional resampler, tone measurement |
| `sa-analysis` | SA analysis modules, no UI dependencies: tiled LOD sonogram model; operation registry (M2) shared by app and CLI |
| `sa-gen` | Deterministic test signals: tones, noise at a given SNR, PSK/QAM-16 with RRC/Gaussian pulses, MSK/GMSK, FSK/MFSK |
| `sa-jobs` | Background jobs with progress and cancellation |
| `sa-render` | Palettes and dB→colour mapping (CPU, shared with the shader); wgpu sonogram renderer (feature `gpu`) |
| `sa-app` | Desktop application, binary `signals-analyzer` |
| `sa-cli` | Command-line tool, binary `sa` |

## License

Licensed under either of MIT or Apache-2.0, at your option.
