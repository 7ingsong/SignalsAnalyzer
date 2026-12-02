# Signals Analyzer

A cross-platform (macOS first, then Linux and Windows) re-implementation of
**Signals Analyzer 6.2.6.7** for offline analysis of recorded radio signals:
sonogram, V/H-marker selection, signal preparation, Br/carrier measurement,
PSK/QAM, FSK/MFSK and OFDM analysis. It is an analyzer, not a real-time
receiver or protocol decoder.

Written in Rust with egui/eframe and wgpu. See [REQUIREMENTS.md](REQUIREMENTS.md)
for the feature list and [ARCHITECTURE.md](ARCHITECTURE.md) for the design and milestones.

Status: **M6**: OFDM module — Find CT (2-D LS/LU search of the correlation triangle, results
table sortable by Am/K, triangle map with the LU marker, stepping by counts/symbols and
stability, review monitor; O-1…O-6), ADP for OFDM (exact Br, fractional LU, frequency offset,
channel count, positive triangle; O-10, O-11), Calculator K (List of K, Magic K reference,
Shift/Br/K calculator, Resample to Fd = LS·Br with Br compared before/after; O-20…O-23),
channel analysis (symbol spectrum, absolute/relative constellations with Each/Start+, virtual
shift, sync to pilot, pilot/service-symbol detection, modulation ID, model A/B/C, channels ×
symbols matrix; O-30…O-36), pseudo-OFDM (O-35), OFDM test generator (§14 presets); on top of
**M5**: FSK/MFSK analysis — phase detector (T-12, Hz output), AOF with histogram mode
(A-1…A-4), WF "Sum" histogram with Count freqs (W-8, D-20…D-23), FSK-2 and universal MFSK
demodulators with auto phase sync, levels/eye display and bit mapping (D-1…D-4, D-10…D-14),
GMSK/MSK/GFSK helper (D-31), VMW raster (V-1…V-5), bit stream viewer (D-30); on top of
**M4**: PSK/QAM analysis — Harmonics X^N window (H-1…H-3: N·Fc line, sidelines, suggested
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
cargo run --release -p sa-cli -- info SDRuno_20251021_071515Z_14485kHz.wav_10845000HZ_48000SPS.cf32  # hints from the name
cargo run --release -p sa-app -- rec_48000SPS.cf32           # raw I/Q opens in the Open file explorer, Use options prefilled
cargo run --release -p sa-cli -- preview big.wav -o p.png     # the explorer's quick preview (bounded read)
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
cargo run --release -p sa-cli -- gen ofdm --preset windrm --sr 8000 --dur 20 --snr 25 --format f32 -o w.wav
cargo run --release -p sa-cli -- ofdm find-ct w.wav --f 200:2900 [--min-br 10 --max-br 250 --symbols 40] [--json]
cargo run --release -p sa-cli -- ofdm adp w.wav --lu 171 --lg 42 --ls 213 [--shift-out opt.wav]
cargo run --release -p sa-cli -- ofdm k-list w.wav --br 37.4957 --shift 46.869 --resample 1 -o fd.wav
cargo run --release -p sa-cli -- ofdm channels fd.wav --lu 172 --lg 43 --bin 20 --relative [--auto]
cargo run --release -p sa-cli -- ofdm calc --shift 200 --br 120 --n 12
cargo run --release -p sa-cli -- ofdm pseudo mt63.wav --f 300:1700 --min-br 3 --max-br 40
cargo run --release -p sa-cli -- demod qam eq.wav --iq --fc 0 --br 1200 --rrc off --no-clock   # ISD output is re-timed
# §13.4 FSK/MFSK chain (M5)
cargo run --release -p sa-cli -- op copy m.wav --t 1:11 -o c1.wav
cargo run --release -p sa-cli -- op shift_down c1.wav --f 8500:9500 -o c2.wav
cargo run --release -p sa-cli -- op resample c2.wav --sr 4000 -o c3.wav
cargo run --release -p sa-cli -- measure adp c3.wav --f 0:1200
cargo run --release -p sa-cli -- op phase-detector c3.wav --f 0:1200 br=100 -o pd.wav   # Hz output, LPF 1.5·Br (Br for n_ary=2)
cargo run --release -p sa-cli -- count-freqs pd.wav --lo 200 --hi 900          # grid N, Δf
cargo run --release -p sa-cli -- demod mfsk pd.wav --levels 8 --lo 200 --hi 900 --bits b.txt --bits-format symbols
cargo run --release -p sa-cli -- demod fsk2 pd2.wav --lo 1650 --hi 1950 [--threshold 1800 --invert --differential]
cargo run --release -p sa-cli -- demod mfsk c4fm_pd.wav --levels 4 --lo 10200 --hi 13800 --map apco25 --bits d.txt
cargo run --release -p sa-cli -- demod fsk2 c4fm_pd.wav --rectify --rect-centre 12000 --lo 600 --hi 1800   # D-4 folded levels
cargo run --release -p sa-cli -- aof bul.wav --f 750:2650 --t 0.5:4.5 [--block 11 --step 3] [--hist] [--json]
cargo run --release -p sa-cli -- fsk-params gmsk_pd.wav [--br 500]             # h, shift, B·T (D-31)
cargo run --release -p sa-cli -- bits view b.txt [--width 120] [--pattern 0x5575F5] [--format text|hex|bytes]
cargo run --release -p sa-cli -- bits search b.txt --pattern 0x5575F5 --errors 1
cargo run --release -p sa-cli -- gen c4fm --sr 48000 --freq 12000 --dur 3 -o c4fm.wav   # also: gen gfsk --h 0.65 --bt 0.5
# Result tables as CSV (E-4): --format text|json|csv prints the table the app's "Export CSV..." writes
# (measure freq|adp|spectrum, aof [--table points|histogram|tones], count-freqs, ofdm find-ct, ofdm channels)
cargo run --release -p sa-cli -- measure adp q.wav --f 1200:2400 --format csv > adp.csv
cargo run --release -p sa-cli -- ofdm find-ct w.wav --f 200:2900 --format csv > ct.csv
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
| Drag one of the four marker lines (±5 px, resize cursor on hover) | Move only that line |
| Left-drag in an empty area | New V markers (time); H markers stay |
| Shift + left-drag, or right-drag, in the sonogram; left-drag on the frequency axis | New H markers (frequency); V markers stay |
| Cmd/Ctrl + left-drag | New V × H rectangle (both pairs) |
| Left-drag on the time axis | New V markers |
| Double-click | Hide the markers / show them again (SA's "combine markers" variant of the double-click is intentionally replaced by this toggle) |
| Wheel, two-finger scroll | Pan time |
| Cmd/Ctrl + wheel, pinch | Zoom time around the pointer |
| Alt/Option + wheel or pinch | Zoom frequency around the pointer |
| Middle-drag | Pan time |
| Right click (no drag) | Context menu: Save As, WaveForm, Measurement of Freq, Correction of BR, … |
| Scroll bar under the sonogram | Drag or click to move through the file |

The same scheme is shown as a hint line under every sonogram (also in derived windows).

**Top / auto** (upper toolbar): by default the display level is automatic — Top = 99.5th
percentile of the visible sonogram + 5 dB, kept between median + 35 dB and median + Image − 6 dB
(`sa_analysis::levels`), recomputed when the view, SizeFFT/Shear/WinF or Image change (not per
frame); the bottom of the palette is Top − Image. For a Filter result the statistics come from
the kept band only (its stop band would otherwise be the median and saturate the pass band). Typing a Top value
switches *auto* off (`--top DB` on the command line). `sa sonogram` uses the same automatic
level unless `--top` is given.

**Lower panel — SA's functions 1–25 in SA's order** (tooltip "N. name — needs: …"; disabled
buttons say what is missing): 1 Zoom H · 2 Back · 3 Full · 4 process indicator · 5 Stop (cancels
the running jobs / the sonogram) · 6 ▶ Play V · 7 ■ stop playback · 8 Filter · 9 Cut V×H (remove
rectangle) · 10 Cut H (remove band) · 11 AmpDet (quadrature amplitude detector) · 12 ModAmpDet
(modified amplitude detector, MFSK clock) · 13 X^N (Harmonics) · 14 PhasePlane · 15 ACF · 16 AOF ·
17 FreqDet (frequency / phase detector) · 18 Limiter · 19 IQ→Real · 20 H↓ (direct translation) ·
21 H↓inv (translation with inversion) · 22 Copy V · 23 Resample · 24 value field (new SR for 23,
Δf for 25; fractional) · 25 Shift. The **More** row has what SA's panel lacks: Edge, Invert,
Derivative, CCF, Spectrum, ADP, Measure Freq, Correct Br, WF, waveform Strip.
Info fields: A/B H-marker frequencies, C = |B−A|, D = Δt between the V markers
(`MM:SS.mmm.uuu`), E = 1/Δt, F/G = times of the V markers, then the cursor readout.

Inner windows have **Maximize / Restore** and **Close** buttons in their title (double-click
the title toggles Maximize); a maximized window fills the main window and follows its size.
Window ▸ Tile / Cascade arranges the signal windows.

**File ▸ Open file... (⌘O)** is SA's own explorer (SA 6.1.1.3+; there is no separate "Open
As Data"): folders, a file list with the detected type, fast search, the header info of the
selected file ("express data": white for 16-bit mono PCM, yellow otherwise) and a quick preview
of the whole file — envelope and a small sonogram with an automatic level — for the selected
file and, with **Auto preview**, for the file under the pointer. The preview runs in a
cancellable job and reads at most 16 MiB in strided chunks, so multi-GB records preview at
once. **Use options** reads the file as data: Bits (8u/8s/16/24/32/float 32/64, cf32/cs16/cs8/
cu8 presets), byte order A/B, Channels with `All - I/Q` / `Ch - N`, Data start, Freq rate and
the pre-scaler; every change updates the preview. The last folder is remembered.

**Raw / SDR files**: files with a raw extension (`.cf32 .cs16 .cs8 .cu8 .raw .iq .bin .dat
.pcm .sigmf-data`) dropped or given on the command line open the explorer with Use options on
(other files without a RIFF header are refused with a hint to use Use options / `sa … --raw`),
prefilled from a Save As sidecar or from the file name (`_48000SPS`, `2.4Msps`, `_10845000HZ`, `_14485kHz`, gqrx
names; the last frequency token is the centre, shown in Info; a `kHz`/`MHz` token is never
taken as the sample rate). On the command line `--raw cf32
--sr 48000` (also `--data-start BYTES`, `--prescale X`) opens without the explorer; screenshot
mode never shows it unless `--show open`. `sa` has the same `--data-start`, `--prescale`,
`--raw-channels N`, `--raw-channel K`.

### Operations (lower toolbar, SA's T-functions)

The tables below use the full names; the lower panel shows the short labels listed above
(e.g. Envelope = 11 AmpDet, MFSK clock = 12 ModAmpDet, Shift band down = 20 H↓).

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
sidecar that the explorer's **Use options** is prefilled from. Saving over a source file is refused. **Window → History** shows the document graph; click to focus a window.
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

### FSK/MFSK analysis (M5)

**Phase detector** (Br / Fc row → FSK, or the context menu; needs H): the instantaneous
frequency of the H band in **Hz** (exact phase difference about the band centre — linear over
the whole band; soft band edges so keyed signals do not ring; clicks at low SNR are held and
the output is limited to the band ±25 %; a V fragment is processed with margins of the
filters' reach). **A Br stored in the document (Params bar, ADP, a saved file's metadata, or
`br=`) switches on the automatic LPF**: Gaussian, −6 dB at 1.5·Br for MFSK, at Br when the
document's n-Ary is 2 (no overshoot); `fc=…` sets the cut-off, `lpf=off` disables it. For
FSK the lowest implementation loss comes from a tight H band: the tones ± Br/2 (the
demodulator shows this tip). The result opens as a WF window whose values are marked as Hz
(kept by Copy / LPF / Resample and in saved files).

**WF window**: **Sum** shows the level histogram (green on a Hz scale, light blue otherwise)
with two H markers (left-drag; right-click a marker's triangle fixes it, one at a time),
Hz/px zoom 0.5…0.01 and a pan slider; **Count freqs** gives the grid size N (4…400) and Δf,
draws the fitted grid and allows −/+ correction; when another grid fits about as well it says
**Ambiguous** with the alternatives (more lines or a longer fragment are needed), and "weak
lines between channels: N may be 2N−1" when weak peaks sit on the midlines of the grid; moving a
marker or the V fragment clears the result. **Set n-Ary** writes n-Ary and Shift.
**FSK-2 / MFSK** send the V fragment to a demodulator (the histogram markers become its level
markers), **VMW** opens the raster.

**FSK-2 / MFSK demodulator**: Br (Enter), levels 2…256, auto phase sync (default: clock line
of the transitions with a coarse Br search ±2 %, bursts / idle runs timed segment by segment;
"Clock line weak: check Br" when it is not clear) or coarse phase slider, fine phase,
integrate-and-dump decisions (default: the central half symbol for FSK-2, a point sample for
MFSK — the window would average in the transitions of close levels; C4FM gains from 0.5 at low
SNR; the level display always shows point samples, i.e. the true levels), double half-wave detector (the
centre c is frozen at the middle of the markers when it is switched on and can be edited;
the markers then sit on the folded levels); the signal plot shows the zero-beat lines
(boundaries), decision instants, the extreme-level markers (red), the inner level lines (blue)
and the decision line (yellow) — all draggable; eye diagram and the histogram of the values at
the sync instants (C4FM shows its four levels); bits Natural / Gray / APCO-25 / custom map,
Invert, Differential, 0/1 / bytes / HEX `x` / code map, inversion check (run lengths), Copy /
Save / **Bit viewer**.

**AOF** (needs V × H): L and S (samples), Start / Stop / progress, scatter time × frequency
(low-quality blocks grey), histogram with the tones, spacing and the recommended L (⅓ of the
shortest element; *Use L = …*), Set n-Ary / Set Shift.

**VMW**: rows of length T (V-marker Δt), coarse (log) and fine regulators, *by angle* ◀ ▶ (30°…
0.1° steps), stroboscopic step 1…1000, row height 2…10 px, γ / offset / contrast, start slider
and wheel; right-drag along a slanted feature corrects T; **Auto align** measures the period
(FFT autocorrelation in the background, Stop; a repeating sync word of 5 % of a frame is
enough, ≈ 1e-7 relative).

**Bit viewer** (from PhasePlane, the demodulators, or File → Open bit stream…): rows of
adjustable width with suggested widths (FFT autocorrelation pooled over the multiples of a
period, in the background, block-wise in O(max period) memory; frames up to 16 384 bits), sync word search (0/1 or `0x…`, error
tolerance, inverted; background job), Invert / Differential (periods recomputed), file format
guessed or chosen (0/1, HEX with `x` / `0x`, bytes).

### Known limitations

* PhasePlane AFC: with ≈ 5 Hz/s carrier drift plus a large carrier error, PSK-8/16 can rarely
  (4/72 runs) lock exactly Br/M off with both lamps green; see the `phaseplane` module docs.
* D-31 (`fsk-params`) handles binary FSK only (a rectangular-pulse signal with ≥ 3 levels is
  an error); below ≈ 20 dB Es/N0 the label says "low confidence". GMSK B·T 0.2 at 20 dB
  without LPF reads ≈ 0.165 (−18 %).
* Count freqs at 10 dB in-band SNR with 128+ lines can still pick a wrong grid without an
  "ambiguous" flag (2 of 108 cases in the tester's matrix); at ≥ 15 dB none.
* AOF tone frequencies of the extreme tones are biased by up to ≈ 2 Hz with very short blocks
  (L ≈ ⅓ symbol); the spacing stays within ±1 Hz (A-3).
* The phase detector's default LPF is 1.5·Br (MFSK) / Br (n-Ary 2) (Gaussian) instead of SA's
  ≈ 0.6·Br: the lower cut-off leaves inter-symbol interference on MFSK with large level jumps
  and gains nothing for FSK-2 with integrate-and-dump decisions (measured, see
  `sa_analysis::fsk::AUTO_LPF_BR_FACTOR`).

### Screenshot mode

For visual checks and documentation the app can render a window and exit:

```sh
signals-analyzer --screenshot out.png --size 1400x900 [--iq] [--raw cf32 --sr 48000] [--maximize] [--top -60] [--fft 1024 --hop 256 --win hann \
    --palette viridis --image 60 --alc --waveform --view-time 2:4 --view-freq 1000:3000 \
    --select-time 2.5:3.0 --select-freq 1500:2100 --op filter --op-arg sr=8061.58 --timeout 30 \
    --open spectrum|wf|acf|ccf|phaseplane|harmonics|wfhist|aof|fsk2|mfsk|vmw|bits \
    --measure freq|adp --derived-select-freq 1200:1270 \
    --demod fc=1800 --demod br=1200 --demod n=4 --demod display=eye --demod relative=1 --demod isd=am] files...
```

`--op` applies an operation to the first file (with the `--select-*` markers); `--open` /
`--measure` act on its result (with `--derived-select-*` markers) or, without `--op`, on the file. It waits until the files are loaded and the visible sonogram tiles are computed (or the
timeout), saves the PNG (physical pixels) and quits. Stereo files load channel L, or I/Q with
`--iq`. A file that fails to open is shot at once with the error; a watchdog thread exits the
process 15 s after the timeout if no frame could be rendered, so it never hangs. Exit code 0 =
saved, 1 = the PNG could not be written, 3 = no frame was rendered.

Source files are always opened read-only and never modified.

## Crate layout

| Crate | Purpose |
|---|---|
| `sa-core` | Data model: samples (`f32` / `Complex<f32>`), V/H selection, signal parameters (Br, carrier), document graph |
| `sa-io` | WAV reader (own RIFF parser: PCM 8/16/24/32, float 32/64, extensible), RAW reader, WAV/RAW writers, read-only mmap |
| `sa-dsp` | Pure DSP math with no UI dependencies: window functions, STFT, FIR design + zero-phase overlap-save, band/shift/inversion ops, fractional resampler, tone measurement |
| `sa-analysis` | SA analysis modules, no UI dependencies: tiled LOD sonogram model; operation registry (M2) shared by app and CLI; Involution, PhasePlane, ISD (M4); FSK/MFSK (M5: AOF, Count freqs, demodulators, VMW, bit viewer) |
| `sa-gen` | Deterministic test signals: tones, noise at a given SNR, PSK/QAM-16 with RRC/Gaussian pulses, MSK/GMSK, FSK/MFSK |
| `sa-jobs` | Background jobs with progress and cancellation |
| `sa-render` | Palettes and dB→colour mapping (CPU, shared with the shader); wgpu sonogram renderer (feature `gpu`) |
| `sa-app` | Desktop application, binary `signals-analyzer` |
| `sa-cli` | Command-line tool, binary `sa` |

## License

Licensed under either of MIT or Apache-2.0, at your option.
