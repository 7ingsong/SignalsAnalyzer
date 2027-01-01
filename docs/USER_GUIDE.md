# Signals Analyzer user guide

This guide describes the desktop application `signals-analyzer`. The same operations are
available from the command line, see [CLI.md](CLI.md). The original program's help
remains the reference for the method; this guide covers how this re-implementation works and
where it differs.

Shortcuts are written for macOS. On Linux and Windows, ⌘ is Ctrl and ⌥ is Alt.

## Contents

1. [Basic rules](#basic-rules)
2. [Opening files](#opening-files)
3. [The sonogram window](#the-sonogram-window)
4. [Signal preparation](#signal-preparation)
5. [Measuring Br and the carrier](#measuring-br-and-the-carrier)
6. [PSK/QAM analysis](#pskqam-analysis)
7. [FSK/MFSK analysis](#fskmfsk-analysis)
8. [OFDM analysis](#ofdm-analysis)
9. [Auto-classifier](#auto-classifier)
10. [Signal generator](#signal-generator)
11. [Saving, sessions and undo](#saving-sessions-and-undo)
12. [Export](#export)
13. [Keyboard shortcuts](#keyboard-shortcuts)
14. [Help and tours](#help-and-tours)
15. [Screenshot mode](#screenshot-mode)
16. [Known limitations](#known-limitations)

## Basic rules

* **Source files are never modified.** They are opened read-only, and saving over a source
  file is refused (this also applies to CSV, image and screenshot outputs).
* **Every operation opens a new window.** The result is a new document titled with its
  provenance, for example `q.wav ▸ Filter 1500–2100 Hz`, so you can compare "before" and
  "after" side by side. **Tools ▸ History** shows the document graph; click a node to focus
  its window.
* **Long operations run in the background.** The status bar shows progress and a **Stop**
  button (with **Options ▸ Busy indicator** on, an operation that runs longer than a
  second also gets a [busy indicator](#busy-indicator)); the interface stays
  responsive.
* **Markers are the input.** The V markers (time) and H markers (frequency) of the active
  window are the input of every function. Buttons that need markers are disabled until you
  set them, and their tooltip says what is missing.
* **Measured parameters propagate.** Br, the carrier and n-Ary measured in one window are
  passed on to the derived documents and to PhasePlane, the demodulators and the OFDM module.

## Opening files

### The Open file explorer

**File ▸ Open file...** (⌘O) is SA's own explorer (SA 6.1.1.3 and later; there is no separate
"Open As Data"). It has:

* the folder tree and a file list with the detected type, and a fast search;
* the header information of the selected file ("express data": white for 16-bit mono PCM,
  yellow otherwise);
* a **quick preview** of the whole file: the envelope and a small sonogram with an automatic
  level, for the selected file and, with **Auto preview**, for the file under the pointer.

The preview runs in a cancellable job and reads at most 16 MiB in strided chunks, so
multi-gigabyte recordings preview at once. The last folder is remembered.

**Sorting the list** (GitHub #48): click a column title — **Name**, **Type/Ext**, **Size** or
**Date** — to sort by it; click it again for the other direction. The active column shows ▲
(ascending) or ▼ (descending). **Date** and **Size** start newest / largest first, so the
latest recording is at the top after one click on Date; Name and Type start A → Z. Folders
always stay above the files; equal values are ordered by name, and files without a date go
last. The search and the Signals / All files filter work on the sorted list, the selected file
stays selected, the arrow keys follow the order shown, and the fast search selects the first
match in that order (under Date ▼ the newest matching file). The order is remembered between
runs (default: Name ascending). The **This PC** level lists the volumes in the system's order.
Names sort ignoring case and accents (`äpfel`, `Ärger` and `été` sort with `a` and `e`, not
after `Z`; the Cyrillic `й` and `ў` stay letters of their own, after `и` and `у`) and
numbers inside names by their value (`file2` before `file10`); names that still
compare equal (`file02` / `file2`, `A` / `a`) keep a fixed order. Besides the arrows, **Home**
and **End** select the first and the last file of the list as shown, and **PageUp** /
**PageDown** move the selection by the rows the list shows; the selected row is scrolled into
view. While the search field (or another text field) has the keyboard, these keys edit the
text instead.

**Drives ▾** (next to ⬅ ⬆, GitHub #41) lists the drives and volumes of the computer — on
Windows the drive letters, on macOS `/` (by its name, e.g. *Macintosh HD*) and the volumes in
`/Volumes` (external SSDs, pen drives, disk images, network shares), on Linux `/` and the
volumes in `/media/$USER`, `/run/media/$USER` and `/mnt` — and your home folder; a click opens
one. **⬆** at the root of a drive goes one level higher, to **This PC**, a list of the same
volumes (double-click or Enter opens one, the arrows move the highlight; ⬆ is disabled
there; typing `This PC` in the path field goes there too). Volumes are read in the background
and the list is read again each time the menu opens, so a pen drive plugged in meanwhile
appears and a dead network share never freezes the window.

**Use options** reads the file as raw data:

* **Bits**: 8u / 8s / 16 / 16u / 24 / 32 / 32u / float 32 / float 64, with presets cf32,
  cs16, cs8, cu8;
* **byte order** A / B;
* **Channels**: `All - I/Q`, `I/Q - K` (pair K of multi-channel I/Q data) or `Ch - N`;
* **Data start** (bytes to skip), **Freq rate** (sample rate) and the **pre-scaler** (gain).

Every change updates the preview.

**Not a sound file.** A file without a WAV header whose format is not known (see [Raw and
SDR files](#raw-and-sdr-files)) — a text file, an unknown dump, a WAV with a damaged
header — shows `Not a sound file` (or `Damaged WAV header`, `Unsupported WAV variant
(RF64)`) and `Data size = N` (bytes) in the info box; the preview uses a guess (16-bit, 8000 Hz), labelled as such. Ok or a
double-click does not open it with that guess: the explorer says **Please set / use
options.**, switches **Use options** on and puts the cursor in Data start. Set Data start,
Channels, Bits and Freq rate (check them on the preview), then Ok opens the file with these
options.

**Remove DC offset** (off by default, not remembered between runs) opens the record with its
DC offset removed: the exact mean of the whole record (of the segment, when only a segment is
opened) is subtracted (of I and Q separately for
I/Q). Only 0 Hz changes: there is no filter, no transient and no phase shift. The window
title ends with "(DC removed)", and the Info overlay and Signal info show the removed offset.
NaN / Inf samples are left out of the mean and kept as they are. The file itself is not
modified; Reopen and sessions read it the same way.

### Open Recent

**File ▸ Open Recent** lists the last 10 files and sessions opened, most recent first (short names; the parent folder is added when two have the same name; the full path is the tooltip), and **Clear list**. The same list drops down from **Recent ▾** in the Open file explorer. Every open of a file (Open file..., a drop, the command line, Open Recent) or of a session (Open Session...) moves it to the top; the same file reached through another path is one entry. A file opens again by its header, raw extension or sidecar, as a dropped file does (a file that needed Use options goes to the explorer to ask for them); a session opens as with Open Session... (asking first when windows are open). An entry whose file is gone says **File not found** and offers **Remove from list** or **Keep**. The list is kept between runs (settings.json).

### WAV files

WAV files are read with the program's own RIFF parser: PCM 8/16/24/32-bit, float 32/64 and
WAVE_FORMAT_EXTENSIBLE. Stereo files load channel L, or both channels as I/Q.

A stereo WAV that carries an **`auxi` chunk** (written only by SDR recorders such as SDR
Console and SDR-Radio.com, whose two channels are always I and Q) opens as I/Q at once,
without the "This file is stereo" question. So does a stereo file whose Signals Analyzer
metadata says I/Q. On the command line `--no-iq` loads the plain channels instead. A stereo
WAV without either still asks.

### Aaronia `.aid` recordings

Aaronia RTSA / Spectran `.aid` I/Q files open directly (File ▸ Open file…, drop, or the
command line): no question, no conversion. **The format is not documented by Aaronia**; the
reader follows a reverse-engineered layout, and the Info panel says so in the Recorder row.

* 24-bit I/Q, full scale ±1.0. The **centre frequency** comes from the file (0 = "not set"); the **sample
  rate is not stored** in it: it is derived from the timer in the block headers (Info:
  "derived from the header timer") and rounded to a round value (10 000 000 Hz for the
  recordings it was built from). If it is wrong for your recording, use `--raw-sr` on the
  command line; the app has no rate override for `.aid` yet.
* Info shows the number of blocks, **N gaps** (lost blocks are filled with zeros so the time
  axis stays right; where they are), the start time from the file name (local time of the
  recorder, zone unknown) and the part: "part 2 of 3, contiguous with the previous and next
  part", or the gap in µs when a neighbouring part does not continue.
* A long recording is split into `…_part0000_…`, `…_part0001_…` files (2 GB each). By default
  the selected part opens alone. The **Join parts** check box of the Open file dialog (shown
  when part files are found next to the file; off at start) reads the selected part and the
  contiguous parts after it (at most 256) as one signal; the command line has `--join-parts`.
  Memory does not grow with the number of parts: the files are memory-mapped, and a recording
  over 300 MB asks for a segment first (as every large file), so only that segment is decoded.
* A centre frequency of 0 in the header is shown as "not set".
* Use options (or `--raw`) reads the file as plain `i32` I/Q, headers included.

### SigMF recordings

[SigMF](https://github.com/sigmf/SigMF) recordings open by their metadata, without any
question: choose (or drop, or give on the command line) the `.sigmf-meta`, the `.sigmf-data`
or a `.sigmf` archive.

* The sample rate, real / I/Q and the sample format come from `core:datatype` and
  `core:sample_rate`. Every SigMF datatype is read (`cf32_le`, `ci16_le`, `cu8`, `rf64_be`…);
  integers are scaled to ±1, unsigned types are offset binary. The data is memory-mapped and
  previewed in a fraction of a second whatever its size.
* The explorer's info box shows the SigMF version, datatype, sample rate, samples, centre
  frequency (`captures[0] core:frequency`), date / time, description, author and the number of
  annotations.
* **Signal info** (Tools ▸ Signal info, or hover the path in the status bar) lists the same,
  each capture of a multi-capture recording, the annotations (time span, band relative to the
  centre, label, comment) and, in the collapsed **Metadata** section, every extension key of
  the file (`tracker:doppler`, `vrt:rx_gain`…).
* **Annotations** (`core:label`, `core:comment`, `core:sample_start` / `core:sample_count`,
  `core:freq_lower_edge` / `core:freq_upper_edge`) are drawn on the plots, as dataset tools
  show them. On the **sonogram** each is an outlined, translucent rectangle (time span × frequency
  band) with its label at the top left; every distinct label has its own colour. Hover a rectangle
  for the label, comment, start / stop time, lower / upper edge (absolute RF and relative to the
  centre) and the width. On the **Spectrum** each annotation that overlaps the spectrum's time
  fragment (all of them for the whole signal) is a shaded band between its edges, with the label.
  The edges are absolute RF Hz; the plots use Hz from the centre, so the capture's
  `core:frequency` is subtracted (with several captures, the one that covers the annotation's
  start). A missing edge leaves the band open on that side, a missing `core:sample_count` runs to
  the end, a count past the end is clipped, edges the wrong way round are swapped. Odd positions
  never stop a file from opening: a fractional start is rounded down and a fractional count up
  (to cover), a negative start is clamped to 0 (the count shortened), a negative or non-numeric
  count means "to the end", and an annotation whose start is not a number or that lies wholly
  before sample 0 is dropped; each fix or drop is a **Note** in Signal info and `sa info`
  ("annotation 3: negative core:sample_start clamped to 0"; the number is the annotation's position in the file, the same one the Info list and the plot show). Annotations
  outside the visible range are not drawn; a band that reaches past the view is clipped and its
  outline is open on that side. **Options ▸ Show annotations** (on by default, remembered) hides
  them; `--no-annotations` hides them for one run. `sa info` prints each annotation's band, width
  and the mean power in the band against the neighbouring bands ("in-band +10.0 dB vs outside").

  *After operations:* a window made by **Copy** (the fragment's own time starts at 0; annotations
  outside it are gone), **Remove DC offset**, the band filters (Filter, Remove band, Remove
  rectangle), Limiter, LPF / HPF / RRC and **Resample** keeps them exactly (they are stored in
  seconds and Hz); **Shift spectrum** keeps them and moves them with the signal. Every other
  operation (Shift band down, Shift & resample, I/Q → Real, the inversions, detectors,
  correlations, Derivative, Correction of BR, ISD…) makes a window without annotations, since
  the axes no longer mean the same; its Signal info says so
  ("annotations not carried: … changes the frequency axis / time base"). An opened segment ("Open a segment") keeps the annotations
  that overlap it, with their times counted from the segment's start; a restored session reads
  them from the file again. In a real (`r…`) recording the edges are Hz from the capture's centre too
  (a centre of 0 uses them as given), drawn on the 0 … sample rate / 2 axis. A complex band moved past
  half the sample rate by a shift is clipped, not wrapped.
* A multi-channel recording (`core:num_channels` > 1) and an archive with several recordings
  show a **Channel** / **Recording** picker under the info box: the preview follows it and
  Ok opens that channel / recording by its metadata (centre frequency, annotations and the
  session entry are kept). Dropped files and command-line files open channel 1 of the first
  recording; the others are listed in Signal info (`sa ... --recording K --channel N` on the
  command line).
* **Use options** read the samples as plain data instead (prefilled from the metadata; I/Q
  channel K of a multi-channel recording is `I/Q - K`). They describe at most 16 interleaved
  values per frame, so a recording with more than 8 I/Q channels opens only through the
  picker.
* Invalid metadata (missing `core:datatype` / `core:sample_rate`, an unknown datatype, a data
  file whose size is not a whole number of samples) is reported with what is wrong; a
  `.sigmf-data` with broken metadata can still be read with Use options.

The sonogram's frequency axis stays baseband (relative to the centre); the RF centre
frequency is shown in the file info.

### Raw and SDR files

Files with a raw extension (`.cf32 .cs16 .cs8 .cu8 .raw .iq .bin .dat .pcm`, and a
`.sigmf-data` without its `.sigmf-meta`) that are dropped on the window or given on the
command line open the explorer with **Use options** switched on (a valid WAV, whatever its
extension, opens by its header). The format of a file is
known from its WAV header, its SigMF metadata, a raw extension, a Save As sidecar, or a file
name that gives both the sample type and the rate; any other file is *not a sound file*:
dropped or given on the command line it opens the explorer with **Please set / use
options.** and Use options on, and is opened only with the options you set (or with the
command-line options below). `sa` refuses it with an error that names the options
(`--type`, `--raw-sr`…).

The options are prefilled from:

* a Save As sidecar (`<file>.json`), or
* the file name: `_48000SPS`, `2.4Msps`, `_10845000HZ`, `_14485kHz` and gqrx names. The last
  frequency token is taken as the centre frequency and shown in Info. A `kHz` / `MHz` token
  is never taken as the sample rate.

On the command line, `--raw cf32 --sr 48000` (and optionally `--data-start BYTES`,
`--prescale X`) opens a raw file without the explorer:

```sh
signals-analyzer rec_48000SPS.cf32               # explorer with Use options prefilled
signals-analyzer --raw cf32 --sr 48000 rec.bin   # opens directly
signals-analyzer dump.txt                        # not a sound file: explorer asks for options
```

Only `--raw`, `--sr`, `--data-start` and `--prescale` count as the format of a file that is
not a sound file. The app's `--iq` only loads a stereo WAV as I/Q and does not count (in
`sa`, `--iq` is a RAW option and does).

### Large files: open a segment

A file with more than **300 MB** of sample data (WAV, raw / SDR, SigMF) does not load whole.
The **Open a segment** dialog asks which part to read:

* **Start, s** and **Duration, s**, each with an `hh:mm:ss.mmm` read-out, and the end time.
* **Start / Previous / Next / End** move the segment by one duration. Next and End stop with
  the segment ending at the end of the file; Previous and Start stop at the beginning.
* The bar shows the whole file with the segment highlighted. Click or drag on it to move the
  segment.
* The default is the first segment of the largest duration whose samples take at most 600 MB
  of memory once decoded (4 bytes per real sample, 8 per I/Q sample; rounded down to whole
  seconds), so a `cu8` and a `cf32` recording get the same duration. The size line shows both
  the bytes read from the file and the memory (`file 148 MB, in memory 592 MB`). A longer
  segment is allowed, with a warning.
* **Load full file** reads the whole file instead of a segment (it opens as a plain window,
  as a small file would). Ticking it disables Start / Duration, the buttons and the bar. Next
  to the box is the memory the whole file needs once decoded; when that is more than 600 MB a
  warning says so in orange (`Needs 3.20 GB of memory; the program may become slow or run out
  of memory.`), and when it is more than 3/4 of the computer's physical memory (the samples
  are not all a window needs) the warning is red and stronger (the box stays usable). The box is off every time the dialog opens, so a huge
  file is never loaded whole by accident. Loading shows progress and can be stopped like any
  other open. (The physical memory is known on macOS and Linux; on Windows only the 600 MB
  warning is shown.)

Only the segment is read, straight from its position in the file; the rest of the file is never
read. For a smaller file, the **Segment…** button of the Open file explorer opens the same
dialog.

The window title shows the segment, e.g. `rec.cf32 [00:10:00.000 + 00:05:00.000]`. The time
axes start at 0 at the segment's start; Info shows where the segment is in the file
(**Segment**, **Segment offset**). Sessions, Undo of a close and History ▸ Reopen read the same
segment again. The session's fingerprint of the source also covers the segment: it hashes
the decoded samples of the segment's first and last 2^17 (131072) samples and its length, so a
change in the middle of a long segment is not noticed (as with the first / last MiB of the
file). An older version of the program ignores the segment and replays the whole file.
A file loaded with **Load full file** is saved without a segment, so sessions, Undo of a close
and History ▸ Reopen read the whole file again, whatever its size, without asking for a
segment (the dialog only appears when you open a file).

On the command line, `sa info`, `sa sonogram` and `sa op` take `--start SECONDS` and
`--duration SECONDS` (default: to the end of the file, but at most 600 MB of decoded samples, with a note).
Without `--start` and `--duration` the CLI reads the whole file, whatever its size:

```sh
sa info rec.sigmf-meta --start 600 --duration 300      # statistics of the segment
sa sonogram rec.cf32 --raw-sr 2.4e6 --start 60 --duration 10 -o seg.png
```

## The sonogram window

### Upper toolbar

`SizeFFT · Shear · Image · WinF · Scale · Avg · Fl · Fu · ALC · HRes · Info · Waveform`

| Control | Meaning |
|---|---|
| **SizeFFT** | FFT size (default 1024) |
| **Shear** | Step between FFT blocks; quick choices Size, Size/2, Size/4, Size/8 |
| **Image** | Dynamic range shown below **Top**; this combo also holds the automatic level and the Top value |
| **WinF** | Window. First SA's six, in SA's order: Kaiser 8, Kaiser 6, Kaiser 4, Hamming, Triangular, None (rectangular); then ours: Hann, Blackman, Blackman-Harris, Flat-top. With a Kaiser selected, **Kaiser b** sets any β (the combo then shows "Kaiser, b=…"). Symmetric (positions i/(N−1)) as in SA |
| **Scale** | Level scale: **SA** (default, SA's dB, see below) or **PSD** (power spectral density in dB/Hz, see [PSD scale](#psd-scale-and-avg)) |
| **Avg** | Welch averaging of 1 (default), 2, 4 or 8 FFT blocks per column, 50 % overlap: less speckle, weak steady signals stand out; short bursts and keying smear. The tooltip gives the time span of a column, e.g. `Avg 4 = 2.5×SizeFFT = 320 ms` |
| **Fl / Fu** | Lower / upper frequency of the view (highlighted when not the full band) |
| **ALC** | Automatic level control |
| **HRes** | High-resolution sonogram (SA 6.1.2.0), SA's method: an unsharp mask along frequency (kernel `L·x − neighbours`, `L = (round(pixels per bin) + 1)·18` pixels) on every displayed column — narrower traces, a darker, flatter floor. Each column is rescaled to its strongest signal, so do not measure levels with HRes on. Off by default. CLI: `sa sonogram --hres` |
| **Info** | The Info overlay (⌘I); off by default (Options ▸ Info by default) |
| **Waveform** | The Waveform strip under the sonogram (off by default; see [Waveform strip](#waveform-strip)) |

Image, Top, ALC, Scale and the palette only change the shader. SizeFFT, Shear, WinF and Avg
recompute the sonogram tiles in the background while the old image stays visible.

The sonogram is max-pooled in time and in frequency to the screen resolution, so short bursts
and narrow lines stay visible even at SizeFFT 65536; zooming in shows the full resolution.
Areas without data (before the start or after the end of the file) are black, as in SA.

**Levels (SA's scale).** The sonogram shows SA's level `20·log10(|X|/N + 1)` of the FFT of
16-bit samples: 0 dB is digital silence, the 16-bit range is ≈ 96 dB (a full-scale tone reads
≈ 77 dB with Kaiser 8, 84 dB without a window). The cursor readout uses the same dB.

**Colour control.** A narrow strip at the right of every sonogram: a dB axis, the histogram
of the visible levels, and two lines — Bottom (blue, first palette colour) and Top (orange,
last colour), linear in dB between. Drag a line to move it, between them to move both,
elsewhere to scroll the axis; the wheel zooms the axis. **Auto** (or a double-click) sets
automatic levels; right-click chooses the palette (SA, Gray, Viridis, Inferno, Green, SA red, SA
violet, Bipolar (blue–red)) and the smooth (bicubic) drawing of stretched images. With ALC Top is the column peak (0 dB) and only
the range changes.

**Automatic level.** By default the display level is automatic: Top = the 99.5th percentile
of the visible sonogram + 5 dB, at least median + 35 dB, and the range (Image) such that the
noise floor sits 6 dB above Bottom (30–120 dB); after choosing an Image value only Top is
automatic (kept below median + Image − 6 dB). It is recomputed when the view, SizeFFT, Shear,
WinF or Image change (not on every frame). The bottom of the palette is Top − Image.

**Quiet recordings.** SA's scale `20·log10(|X|/N + 1)` is not logarithmic near 0 dB: a
recording at about −90 dBFS has its noise floor at about 0.1 dB and its signals at 1–4 dB, and
"median + 35 dB" put Top at 35 dB with everything drawn dark blue. When the median is below
3 dB (less than about half a 16-bit step of noise per bin) the same rules are applied to the
amplitude over SA's "+1": Top = the 99.5th percentile + 1 dB (at least the floor + 35 dB) and
Bottom 6 dB below the floor, both in amplitude (the palette is then linear in amplitude, so
1 dB of headroom puts the 99.5th percentile at about 89 % of it, as 5 dB do on a 50 dB log
palette). With a fixed Image the palette starts at that Bottom. Such a recording then opens
at about Top 4 dB, Image 4 dB: the noise is dark and the bursts fill the palette. Between
0.5 and 3 dB the two rules are blended, so the level does not jump while scrolling; above
3 dB nothing changed. The same applies with a fixed Image, to the file preview and in
`sa sonogram`. The colour strip and the Range box go down to 1 dB, and the hysteresis that
keeps Top while panning is at most a tenth of the range (0.4 dB on a 4 dB palette).

**Time scale.** As in SA every FFT column is one pixel (one point): on open and after each
Shear / SizeFFT change the window shows `width × Shear` samples from its left edge. A larger
Shear fits more signal into the window; a smaller one makes the signal wider than the window
and the scroll bar under it moves through the file. A signal shorter than the window is drawn
from the left edge. Pinch or ⌘ + wheel still zooms time freely.

**Interpolation.** Where the image is stretched (few bins or columns on many pixels) it is
drawn with bicubic interpolation instead of blocks (display only, no level outside its
neighbours); where it is compressed every pixel keeps the maximum, so narrow lines never
disappear. For a Filter result the statistics come only from the
kept band (otherwise the stop band would be the median and the pass band would saturate).
Typing a Top value switches the automatic level off (`--top DB` on the command line).
`sa sonogram` uses the same automatic level unless `--top` is given. On the command line
`--f LO:HI` draws only the rows of a band, and without `--hop` the Shear is chosen for about
1024 columns (see [CLI.md](CLI.md#sonogram)).

### PSD scale and Avg

With **Scale PSD** (GitHub #45) the sonogram shows the power spectral density `|X|²/(fs·Σw²)` in dB/Hz: one-sided for a real
signal (doubled except at DC and Nyquist), two-sided for I/Q. It is the same picture as SA's
scale with another level axis, but the noise floor no longer moves with SizeFFT or WinF (on
SA's scale it drops 3 dB per SizeFFT doubling): white noise of variance σ² reads
`10·log10(2σ²/fs)` dB/Hz on a real record, `10·log10(σ²/fs)` on I/Q. So a fixed Top / Image
stays valid when SizeFFT, WinF or the record change, the cursor readout is an absolute density,
and the noise floors of two records compare directly. A tone reads its power over the window's
noise bandwidth in Hz, so it rises 3 dB per SizeFFT doubling, as a density should. Quiet
recordings need no special rule on this scale (it is a true log scale): the automatic levels
use the plain rule (Top = 99.5th percentile + 5 dB, at least median + 35 dB, the floor 6 dB
above Bottom). The colour strip, Top and the readout are in dB/Hz. (On a real record the
picture's DC and Nyquist rows read 3 dB under their one-sided density, which is not doubled
there; the cursor readout corrects them.) With ALC the levels are dB
below each column's peak (without SA's "+1" compression near −69 dB). HRes works on both
scales. Switching the scale with a fixed Top keeps its level.

**Avg K** averages K FFT blocks of SizeFFT samples with 50 % overlap, centred on each column,
in linear power, before the scale is applied (so it works with SA and PSD). A column then spans
(K+1)·SizeFFT/2 samples. The speckle of the noise floor falls by about √K (about 5.6 dB → 2.3 dB
at Avg 4 and 1.6 dB at Avg 8), so weak steady carriers and slow signals stand out — use Avg 4 to
search for them. Short bursts lose peak level and FSK keying smears, so keep Avg 1 for bursts and
keying. At the start and end of the record the blocks reaching past it are zero-padded, as the
plain column is, so a burst in the first or last samples still shows. The file
preview always shows SA / 1. On the command line: `sa sonogram --scale psd --avg 4`.

### Waveform strip

The **Waveform** check box (right of HRes, before Info; also View ▸ Waveform strip) shows the signal's
samples in a strip under the sonogram's time scale:

* **Same time axis.** The strip shows exactly the sonogram's time span and moves with it: the
  scroll bar, the zoom buttons, the wheel (scroll pans, pinch or ⌘ + wheel zooms around the
  pointer — in the strip too) and the full view.
* **Shared V markers.** Left-drag in the strip sets new V markers, also when it starts on a
  marker line (the strip has no triangles: move a single marker by its ▼ triangle in the
  sonogram); the sonogram shows the same markers (and the strip the sonogram's). Each drag is
  one Undo step. A double-click in the strip turns the window's markers off and back on, as in
  the sonogram. Middle-drag pans; scrolling keeps the markers on screen as in the sonogram.
  Right-click a marker to fix / free it (red).
* **Drawing.** The real samples: min/max-decimated per pixel column when zoomed out (spikes
  stay visible), the samples joined by lines when zoomed in, and past 4 points per sample the
  band-limited reconstruction (see below). A real signal is drawn around zero. An I/Q signal
  is drawn by default as its envelope **|I+jQ|** from the zero line at the bottom; right-click
  the strip for **I and Q** (blue and orange).
* **Height.** Drag the strip's top edge (40–400 points, default 100).
* The read-out in the sonogram's lower-left corner shows the time, the sample number and its
  value under the pointer.

Sessions remember the check box, the height and the I/Q choice of every window.

**Sinc interpolation in time plots (U-9).** The WF window, the Waveform strip, the FSK
demodulator's trace and the OFDM review plot draw the signal between its samples by the
Whittaker–Shannon reconstruction once one sample is 4 points wide or more: a Kaiser-windowed
sinc of ±32 samples; the line passes through every sample (a tone below 0.4 × the sample rate is drawn to
better than 0.1 % of its amplitude). For |I+jQ| I and Q are interpolated first. At the
start and end the record is mirrored, so the line does not ring towards zero there. This is only a display: the
measurements and the data are unchanged.

### Info overlay

The semi-transparent block in the upper-right corner shows:

* **Fu, Fc, Fl, dF**: the H markers (upper, centre, lower, width);
* **t1, t2, dT, S**: the V markers (`dT` as `MM:SS.mmm.uuu`);
* **Br**: the last Measurement of Freq / ADP / any Br measurement in a working window
  (33.33 by default, as in SA; a measured Br with up to three decimals);
* **Sc**: the last Measurement of Freq in the Harmonics window (the window's Fc until
  measured);
* **DC**: only for a record whose DC offset was removed (Remove DC offset, or Open file with
  Remove DC offset): the removed offset in the units of the samples (full scale = 1 for a
  recording, Hz for a frequency trace such as the phase detector's output), e.g.
  `DC = -0.0123`, or `DC = I -0.01, Q +0.02` for I/Q.

Frequencies and rates are shown with at least two decimals (Fu, Fc, Fl, dF, Sc: `1771.50`),
quantities that are usually below 100 Hz with three (S; Br up to three: `33.33`, `1199.901`). The same rule holds
for the other frequency read-outs of the GUI (cursor read-outs, Spectrum peak list,
Count freqs, AOF, PhasePlane, FSK / MFSK dem, OFDM); values that are measured more precisely
(Measurement of Freq, ADP, Hz/bin, ENBW, OFDM Br / Fd) keep their decimals. The `sa` command
line keeps its own formats.

Br and Sc are session-wide, as in SA: modules take them as defaults when they open, and
**Windows ▸ CloseAllWindows** resets them. The overlay is off by default: tick **Info** in a
window (sonogram, Harmonics, WF) to show it. **Options ▸ Info by default** On turns it on in
every sonogram window and in new Harmonics and WF windows (ACF, CCF and phase-detector results
included); the choice is remembered between runs. Opening a session restores each window's
own Info state and does not change Options ▸ Info by default.

### Mouse and trackpad

| Action | Effect |
|---|---|
| Drag a marker's triangle: ▼ at the top of the plot (V), ▶ at its left edge (H) | Move only that marker (resize cursor on the triangle). As in SA a marker is **not** grabbed by its line inside the plot: a press on a line works like a press on the empty plot (the cursor stays a crosshair) |
| Left-drag in an empty area | The dragged time × frequency rectangle sets the V and the H markers in one motion. An axis moved 3 points or less keeps its markers: a flat drag sets only V, a thin vertical one only H, a click nothing; small and narrow rectangles set both |
| Shift + left-drag or right-drag in the sonogram; left-drag on the frequency axis | New H markers (frequency); the V markers stay |
| ⌘/Ctrl + left-drag | The same V × H rectangle |
| Left-drag on the time scale (axis) | Between the two V markers: moves both (they stay inside the signal); on a V marker: moves only that one; elsewhere: new V markers |
| Left-drag on the frequency scale | The same for the H markers |
| Left-drag in the top band of the plot (the ▼ triangles of the V markers), in its left band (the ▶ triangles of the H markers) or its right band (10 points each; 20 with Options ▸ Cursor marks ▸ Large, the depth of the larger triangles) | On a triangle moves that marker, between that axis's two markers moves both. Anywhere else in a band the press is a plain press in the plot (rectangle / new markers), so a selection can start at the very edge of the plot (e.g. at t = 0) |
| Right click on a V marker (its line, its ▼ triangle or its place on the time scale) | Fixes the marker (red line and triangle; one per window; no popup). A fixed marker keeps its time while you scroll and never moves by a drag (also with Shift or ⌘): a drag on its triangle, between the triangles or on the time scale moves the other marker; a rectangle drag still sets the H markers (its V side starts at the fixed marker) and a vertical drag sets only the H markers. Right-click it again to free it. Scrolled off screen it is shown as a red mark at the window edge: right-click the mark to free it, and it returns to the place on the screen where it was fixed |
| Double-click in the plot | **This window's** markers off; a second double-click in the same window shows them again. The same in every window with markers: sonogram and Harmonics (V/H), WF and ACF (V and H), Spectrum (Fl/Fu). Other windows keep theirs. A clear is one Undo step (⌘Z) for the V/H markers. The WF and the sonogram of one document share the markers (a clear in one is seen in the other), but each remembers what it hid and brings it back on its own double-click |
| Double-click on a scale (time or frequency axis) | Full view (as the ✕ button) |
| Wheel, two-finger scroll (vertical or horizontal) | Pan time |
| ⌘/Ctrl + wheel, pinch | Zoom time around the pointer |
| ⌥/Alt + wheel or pinch | Zoom frequency around the pointer |
| Middle-drag | Pan time |
| Right click elsewhere (no drag) | Popup menu: Save as ▸, Wave Form module, Measurement of Freq, Auto define params, Correction of BR |
| Scroll bar under the sonogram | Drag or click to move through the file |

The same scheme is shown in **Help ▸ Markers and mouse**.

**Bipolar (blue–red)** is a diverging palette for signed values: blue below the middle of the
colour range, a dark grey (not the black of "no data") at the middle, red above it, equally
bright at equal distances on either side (CIELAB lightness rises linearly from 10 at the middle
to 64 at both ends). It is meant for the VMW raster of a phase-detector output or another
signed signal (see *Colour* in the VMW section): a phase increment shows in one colour, a
decrement in the other. On a sonogram (dB values have no zero) it simply maps Bottom → light
blue, the middle → dark, Top → light red.

**Default palette** (**Options ▸ Default palette**, remembered). Two groups of radio buttons:
**Sonogram** — the palette a newly opened sonogram window starts with (SA by default); **VMW**
— the palette a newly opened VMW raster starts with: **Auto (SA)** (the default: SA red, or SA
violet for a phase-detector output, see the VMW section) or any palette, which is then kept
whatever the source. The default applies only to new windows that have no palette of their
own: windows already open keep theirs, a window made by an operation keeps its source
window's palette, and a session restores the palettes it saved. A Harmonics (X^N)
window takes the palette of its document window, so it follows the Sonogram default in newly
opened files (the preview of the Open file explorer stays SA). For one run (screenshot
mode) `--palette NAME` and `--vmw-palette NAME|auto` override the defaults without changing
the remembered ones.

**Marker triangles** (**Options ▸ Cursor marks**, remembered). **Normal** (the default) draws
the ▼ / ▶ triangles of the markers (sonogram, WaveForm, ACF and phase-detector windows, VMW,
the FSK demodulator's level markers, the red edge mark of a fixed marker) small and plain, as
in SA. **Large** draws them twice as large with a 2-point outline in the complementary colour
of the triangle (black around a white one), so they stand out on every palette and are easier
to grab: the whole drawn triangle, outline included, grabs the marker — about 12 points on
each side of the line and 20 points deep in the sonogram. In both styles the triangle's pick
applies only in the band of its own triangles; on the marker lines and the scales outside the
plot the pick distance is the same.

**Markers stay on screen when scrolling** (as in SA; **Options ▸ Markers stay on screen when
scrolling**, on by default and remembered). When you scroll the time axis — scroll bar, wheel
or two-finger scroll, middle-drag, in the sonogram or its Waveform strip — the V markers keep
their place on the screen and the signal slides under them: t1 and t2 change, dT stays. So you
can browse the record and compare burst widths at a glance. At the ends of the record the pair
stops (dT kept). Zooming never moves the markers. A **fixed** (red) marker keeps its time while
the other one rides with the screen, so dT grows as you scroll: mark the edge of one pulse, fix
it, scroll to the next pulse and drag the other marker there for a long, accurate dT. Marker
moves caused by scrolling are not Undo steps. The sonogram and its WF window share the markers:
scrolling one window moves them once, and a marker fixed in the WF window also keeps its time
when the sonogram scrolls (and the other way round). With the option off the markers keep their times and
ride with the signal. (The sonogram's H markers do not move: its frequency axis has no
scrolling.) The **Spectrum** window does the same with its **Fl / Fu** markers: scrolling the
frequency axis (wheel or two-finger scroll, middle-drag) moves both by the scrolled Δf, so they
keep their place on the screen and dF; at the ends of the spectrum the pair stops (dF kept);
zooming, ✕ and a double-click on the scale (full view), Zoom to H and Zoom to markers do not
move them. The Spectrum's Fl / Fu belong to that window only (not to the document, not in
Undo), so no other window moves with them. They do follow the sonogram's **H markers** one way
(U-17): a Spectrum window opens with Fl / Fu on the H markers, and whenever the H markers change
(drag, new selection, Undo / Redo) Fl / Fu jump to them; H markers turned off leave Fl / Fu
where they are, and a pair hidden by a double-click stays hidden with the new values. A new
pair wholly outside the visible range scrolls the spectrum to it. **Zoom to H** and the **peak
list** use the latest H markers too: once the H markers stop moving, the peaks are picked again
from the computed spectrum (no new FFT); the "H" hint above the list shows the band.

**Every plot works the same way** (sonogram, Harmonics, WF, Spectrum, AOF, FSK demodulator,
OFDM triangle and review):

* scroll (wheel or two fingers, vertical or horizontal) pans along X; pinch or ⌘/Ctrl + wheel
  zooms X around the pointer; ⌥/Alt + wheel zooms Y where the plot has a Y zoom (sonogram:
  frequency, WF: vertical scale, AOF: frequency, OFDM channel spectrum: level);
* panning stays inside the signal. Only the sonogram can show a little black area past the
  ends of the record, as in SA;
* a double-click on a scale gives the full view, a double-click in the plot hides that
  window's markers (again: shows them);
* the red ✕ button (**Zoom: full reset**) next to the zoom buttons gives the full view.
* Exceptions: in VMW a vertical scroll moves through the rows of the file and a horizontal
  scroll (Shift + wheel) pans X (see *VMW*); the FSK level display zooms by octaves of bits
  per pixel (halving or doubling).

**Windows made by an operation** open with the time span of the window they came from when
the result has the same duration (a resampled result: the same seconds); the frequency zoom is
kept only when the operation does not move frequencies (filters, Copy, Resample, limiter,
derivative) and the band still fits. A source showing its whole record gives a result showing
its whole record. An ACF result (its axis is a lag), Redo, Reopen and sessions open with their
own view.

They also open with the **sonogram settings** of the window they came from: SizeFFT, Shear,
WinF (and Kaiser β), Image / Top / ALC, the automatic level, the palette, HRes and smooth
drawing — also the Harmonics (X^N) window. SizeFFT and Shear are taken over in samples, as
in the source: Size/k stays Size/k and SizeFFT 1024 stays 1024. A burst looked at with Shear
Size/16 and copied with the V markers shows at the same stretch in the new window (SA's time
scale with the inherited Shear when the duration differs); a result with a different sample
rate (X^N, Resample, I/Q → Real) therefore shows the signal stretched by that rate ratio. A
short result gets a smaller SizeFFT that fits it (at most a quarter of its length, at least
64), so a short burst still has several columns; Shear stays Size/k when that still holds,
otherwise it shows as a number of samples. A fixed Top is kept only by operations that keep the levels (Copy, filters, band
keep / remove, shifts, Resample, I/Q → Real, Shift & resample, Correction of BR); X^N, detectors, the
derivative and the limiter open with the automatic level. Results made from the WF window,
PhasePlane, OFDM or a demodulator take the settings of the document's sonogram window. Info,
the Waveform strip and the band Edge follow their own defaults. Redo, Reopen and sessions
bring back each window's own saved settings.

Scroll-bar handles are light green with an outline and grip marks (at least 18 points long);
window frames are 4 points wide in the colour of their file.

The mouse cursor follows one rule in every plot window: a crosshair where a click or drag
sets markers (also over a marker line inside the plot), a resize cursor on a marker's
triangle or near it on a scale, a grab hand between two markers on a scale, a hand on clickable items (OFDM channels and
matrix cells, PhasePlane carrier peaks), a "not allowed" sign on a locked (red) marker.

### Lower toolbar

The lower toolbar has SA's functions in SA's order. The tooltip of each button reads
"N. name", and a disabled button says what it needs.

| # | Button | # | Button |
|---|---|---|---|
| 1 | Zoom to the H band (and V interval) | 14 | Ph: PhasePlane |
| 2 | Zoom: step back | 15 | ACF |
| 3 | Zoom: full reset | 16 | AOF |
| 4 | Process indicator | – | CCF, OFDM |
| 5 | Stop (cancels the running jobs and the sonogram) | 17 | Phase detector (FreqDet) |
| 6 | ▶ Play V | 18 | Hard limiter |
| 7 | ■ Stop playback | 19 | I/Q → Real |
| 8 | Filter (keep the H band) | 20 | Shift band down (direct translation) |
| 9 | Remove V × H rectangle | 21 | Shift band down with inversion |
| 10 | Remove H band | – | In-band inversion |
| – | Double half-wave detector | 22 | Copy V fragment |
| 11 | Quadrature amplitude detector (AmpDet) | 23 | R: Resample |
| 12 | Modified amplitude detector (ModAmpDet, MFSK clock) | 24 | Value field: the new SR for 23, Δf for 25 (fractional; wide enough for `-nnnnnnnnnn.nn` and for the list values, up to 16 characters) |
| – | dT (derivative) | 25 | S: Shift spectrum |
| – | Spectrum of the V fragment (not in SA) | – | After 25: Shift & resample to H band (step + R), Remove DC offset ("DC" struck through, ⇧⌘D) |
| 13 | xⁿ: Harmonics | | |

The **Spectrum** button (a spectrum trace between two red V ticks, left of 13) is not an SA
function: it opens the Spectrum window of the fragment between the V markers, the same as
Tools ▸ Spectrum.

The functions that SA's panel does not have are in the **Tools** menu: Spectrum, X^N: suggest
n-Ary, Edge, Waveform strip, Palette, Signal info, History, Open bit stream..., and the
submenus **Tools ▸ Sonogram** and **Tools ▸ Lower toolbar** (every toolbar function with its
SA number and shortcut).

### Windows

Every result opens in a new window inside the main window, as in SA's cascading window
system. A window's title bar has, from left to right: the **collapse** triangle (minimize to
the title bar), the title, **Pop out**, **Maximize / Restore** and **Close**;
double-clicking the title toggles Maximize. A maximized window fills the main window and
follows its size. Right-click the title bar for Help on this window, Export image..., Pop
out / Dock and Close. Several PhasePlane windows can be open at the same time.

**Options ▸ New windows** chooses how a new window opens: **Maximized** (the default; Restore
gives its cascaded place) or **Cascaded** (normal size, cascaded over the others as in SA).
The choice is remembered between runs.

**Options ▸ Show scales** (on by default) shows the time / lag and amplitude scales of the
WaveForm, ACF and CCF windows (see [WaveForm window](#waveform-window)); off, these plots have
no scales, as before. The sonogram, Harmonics and the egui plot windows (Spectrum, AOF, FSK,
OFDM) always have theirs. Remembered between runs.

**Options ▸ Show annotations** (on by default, remembered) draws the annotations of a SigMF
file on the sonogram and the Spectrum windows (see SigMF recordings).

**Options ▸ Drag to change values** (on by default, remembered between runs): a horizontal
drag on a numeric field changes its value, as in egui. Turn it off if values change by
accident when you click a field: then only typing, the wheel and the arrow keys change them
(see [Numeric fields](#numeric-fields)); a click still opens the field for typing.

**Options ▸ Theme** switches the look of every window at once: **System** (the default,
follows the light / dark setting of the operating system), **Light** or **Dark**. **Options ▸
Bright icons** gives the toolbar buttons of every window a brighter face and brighter,
slightly bolder drawings, in both themes (off by default). Both are remembered between runs.
Started with `--theme light|dark`, the program uses that theme for this run only; the
remembered choice does not change unless you pick one in the menu.

The **Windows** menu arranges the windows of the main window:

| Item | What it does |
|---|---|
| Cascade | Overlapping windows, each title bar visible, the topmost stays on top |
| Tile | A grid (with many windows, cells stay at least the windows' minimum size and the rest are stacked on them) |
| Tile horizontally | Wide windows one above the other (up to 3 per column) |
| Tile vertically | Tall windows side by side (up to 3 per row) |
| Arrange icons | Lines the minimized (collapsed) windows up along the bottom |
| Minimize all / Restore all | Collapses every window to its title bar (lined up along the bottom) / brings minimized and maximized windows back to their normal size and place |
| Pop out / Dock window | Docks the floating window you used last, else floats the topmost window |
| Dock all floating windows | Puts every floating window back into the main window |
| CloseAllWindows | SA's full reset: closes every window and resets Br and Sc |

Below the commands the menu lists the open windows (with the colour of their file); click
one to bring it to the front.

**Floating windows.** The Pop out button moves a window into its own window, which you can put
on another monitor, resize, maximize with the operating system's controls, and so on. It works
exactly like inside the main window (sonogram, markers, menus, shortcuts). Its **Dock** button
puts it back into the main window at its previous place. Closing the floating window closes
the window (a closed signal window comes back with Undo or History ▸ Reopen). Export image...
docks the window first; Maximize / Restore active window maximizes its own window. While a
dialog of the main window is open, floating windows are disabled. Sessions remember which
windows float and where (a position on a monitor that is no longer attached is brought back
near the main window's monitor). Where the system
offers no separate windows, and in screenshot mode, floating windows are shown docked.

**Colours per file.** Every opened file gets its own colour (a colour-blind-friendly palette
of 7): the frame and title bar of its window and of every window made from it (operations,
WF, Spectrum, Harmonics, PhasePlane, AOF, FSK dem, bit viewers, OFDM) are drawn in it, and the
History panel shows it next to each entry. A file keeps its colour while the session lasts
(also through Undo and Save / Open Session); a new file gets the colour used least by the
other open files. **Options ▸ Colour windows by file** turns the colours off.

### Numeric fields

Every numeric field (SizeFFT-like counts, Hz, dB, Br, taps…) can be adjusted digit by digit,
whatever the drag option says:

- **Wheel over a digit**: point at a digit and turn the wheel; up raises the value by that
  digit's place, down lowers it, with carry and borrow (1499.9 → 1599.9 on the hundreds,
  9.99 → 10.00 on the hundredths). The digit under the pointer is underlined. The value stays
  within the field's range. A field takes the wheel when you point at it (move the pointer
  onto it), or when you rest on it and turn the wheel after the panel stopped scrolling: while
  you scroll a dialog with the wheel, a field that slides under the pointer does not catch the
  next notches. While a field has the wheel, the panel under it does not scroll.
- **While typing in a field** (after a click on it): the digit left of the text cursor is the
  active one (underlined; when the edit starts, the last digit shown, or the digit you clicked).
  **Up / Down** raise / lower it, **Left / Right** move to the previous / next digit (at the
  first / last digit they move the text cursor as usual; after you type, they move the cursor
  until the next step). Enter or a click elsewhere ends the edit.
- Negative values work the same way (up always raises the value: −12.5 → −2.5 on the tens).
  The frequency, BR and TS text fields that commit on Enter take the wheel and the arrows too;
  a wheel or arrow step commits at once and keeps the digits finer than shown (a carrier of
  1800.123456 Hz shown as 1800.12 becomes 1900.123456 on the hundreds). In the generator a
  step never makes the sample rate, duration, amplitude or Br invalid.
- A slider (OFDM Current LS, Symbols, Review start and Symbol; the Pre-scaler of the Open
  file window) has such a numeric field beside it; the wheel over the field steps the digit,
  the wheel over the rest of the row steps the slider as before.

### Busy indicator

**Options ▸ Busy indicator** and **Options ▸ Sound when a long job finishes** (both off by
default, remembered between runs) make long operations easy to follow from another desk.

With **Busy indicator** on, an operation that runs in the background for more than a second
(I/Q → Real, Resample, a phase detector, ISD corrector, opening a large file…) gets a
panel floating over the windows, centred at the top of the main window, in the normal font size:
the operation's name, a wide progress bar with the percentage, the
**Elapsed** time, the **ETA** and a **Stop** button. The ETA is the remaining time at
the average speed so far, smoothed so it does not jump; it shows `—` during the first 3
seconds and while the operation has not yet made 2 % of progress. Several operations at once
are listed under the main one (up to three, then "and N more"), each with its own Stop. The
status bar keeps its small progress bars as before.

The OFDM window's own long jobs are listed too, named with the window's title: the analytic
signal (`OFDM: analytic signal — <title>`), `Find CT`, the triangle map (`OFDM triangle`),
`OFDM ADP` and the channel analysis (`OFDM channels`, also the re-analysis of Auto / Sync /
Reset to ADP shift). Stop on the panel cancels the job; a long one stopped there leaves a
`Cancelled` notice, one the window replaces by a newer request leaves none.

The panel does not block anything: the windows under it work as usual, it can be dragged
anywhere in the main window, and **▴** collapses it to one line (percentage, ETA, name,
Stop; **▾** expands it again). The collapsed state is remembered between runs. In a narrow
main window the panel gets narrower. While a dialog is open the panel is still shown but
takes no clicks.

When an operation that ran **10 seconds or more** finishes, its result is written on the
status bar: `Done: I/Q → Real (starlink.wav) in 1 m 23 s`, `Failed: … after …: <error>`, or
`Cancelled: … after …` when you stopped it (Stop on the panel or the status bar, or the lower
toolbar's stop). Operations the program cancels itself (a request replaced by a newer one, a
window closed) end without a message. With **Busy indicator** on, the same text also stays
in the panel as a notice (✔ / ⚠) until you click its text or its **×**, so it is still there
when you come back from another computer; up to five are kept; hovering it shows the whole
text when it is cut.

With **Sound when a long job finishes** on, an operation of 10 seconds or more that finished
or failed also plays a short chime and, if the program is not the active window, asks the
operating system for attention (the taskbar button flashes on Windows, the Dock icon bounces
on macOS) until you switch to it. Several operations ending at the same moment give one
chime. A stopped operation never chimes. The chime is played on the default audio output
device; without one there is no sound. This option works also with Busy indicator off.

## Signal preparation

Every operation runs in the background and opens its result in a new window; the source
window is never changed. The lower toolbar shows short labels; the table uses the full names.

| Operation | Toolbar | What it does | Needs |
|---|---|---|---|
| Filter | 8 | Keep the H band: steep zero-phase FIR, edges outside the band, ≥ 90 dB stop band | H |
| Remove band | 10 | Cut the H band (same filter) | H |
| Remove rectangle | 9 | Cut the H band between the V markers only (5 ms crossfades) | V + H |
| Shift band down | 20 | Move the H band to just above 0 Hz (guard: 5 % of the bandwidth) | H |
| Shift band down (inv.) | 21 | The same with spectrum inversion | H |
| Invert spectrum | in-band inversion | Mirror inside the H band, or the whole spectrum without H markers | – |
| I/Q → Real | 19 | Complex at SR → real at 2·SR, f → f + SR/2 | I/Q |
| Limiter | 18 | Ideal (hard) limiter | – |
| Derivative | dT | Sample-to-sample derivative | – |
| Copy fragment | 22 | The V fragment, sample-exact | V |
| Resample | 23 + value | Fractional target SR (e.g. 8061.58); polyphase windowed sinc, ≥ 90 dB | – |
| Shift spectrum | 25 + value | Shift by a fractional Δf (real signals via the analytic signal) | – |
| Shift & resample to H band | step + R icon (⇧⌘R) | The H band fills the whole axis of the result, lower marker at the bottom edge: real → 0…Δf at SR = 2·Δf, I/Q → −Δf/2…Δf/2 at SR = Δf (SR rounded up to whole Hz) | H |
| Remove DC offset | "DC" icon at the end of the lower toolbar, or Tools ▸ Lower toolbar (⇧⌘D) | Subtract the exact mean of the whole record (I and Q separately); only 0 Hz changes, no filter, no transient. Info shows the removed offset | – |
| Play | 6 / 7 | Play the V fragment or the whole file on the default audio device; any other action stops it | – |

**Edge** (Tools ▸ Edge) sets the transition width of the band operations. The default, *auto*,
is 2 × the sonogram bin width (`2·SR/SizeFFT`); the tooltip shows the resulting filter length.

Results larger than 2³¹ samples or half of the physical memory are refused with a message.

## Measuring Br and the carrier

| Function | Where | Result |
|---|---|---|
| Envelope (quadrature amplitude detector) | 11 | \|z\| of the analytic signal of the H band (the whole band without H), V fragment or whole record, mean removed. Its spectrum shows a line at Br for PSK/QAM |
| MFSK clock (modified amplitude detector) | 12 | \|d/dt\| of the smoothed instantaneous frequency: a line at Br also for constant-envelope FSK/MFSK/GMSK |
| ACF | 15 | Normalized autocorrelation of the V fragment. As in SA it opens as a sonogram document; its **Wave Form module** (popup) is the ACF window: lag (ms) with a peak list (refined lag, 1/lag); **Peak** sets the V markers on the nearest peaks |
| CCF | CCF | Normalized cross-correlation of the V fragment with the whole record, drawn over the signal in the WaveForm window with the fragment in yellow |
| Spectrum | Tools ▸ Spectrum, or the Spectrum button of the lower toolbar | Averaged spectrum of the V fragment (whole signal without V markers): SizeFFT up to 2²⁰, zero-padding, WinF, overlap, mean or max-hold, dB or linear; Fl/Fu markers and a peak list. Fl/Fu start on the source's H markers and follow every change of them (U-17; one way: moving Fl/Fu does not move H, H off keeps Fl/Fu; I/Q: the same frequencies, negative ones included); Zoom to H and the peak list use the latest H markers; Fl/Fu stay on screen when you scroll, as the V markers. Right-click → Measurement of Freq of the Fl–Fu range |
| Auto define params (ADP) | popup menu | Br from both clock detectors (harmonic consistency), refined; confidence and candidates sorted by score, each with its kind (clock or another periodicity); "No clock found" when no line is credible; **Set as Br** |
| Measurement of Freq | popup menu | The strongest line in V × H, better than 0.01 Hz on clean tones, with SNR and accuracy; **Set as Br / Set as Carrier / Copy** |
| Correction of BR | popup menu | Resample so that the document's Br becomes the nominal one (SR unchanged, all frequencies × nominal/measured) |

Every window has a **Params bar** with the current **Br** and **Carrier** and their source
(measured, ADP or manual). Typing a value makes it manual. Derived windows inherit the
parameters, and the History panel shows them.

**Reading the ADP result** (B-2). Not every line of the clock detectors is a symbol clock.
ADP tells each candidate line's kind, and Br is only ever taken from a **clock** line:

* **burst/frame period**: the signal is switched on and off (bursts, TDMA frames) and the
  line is that cycle: a deep line of the power envelope, fewer than 3 periods per burst (with
  a line of some depth), a rate under 10 Bd seen by the envelope only, a rate under 1/150 of
  the occupied bandwidth, or a low multiple (up to the 64th) of such a rate in a comb of
  comparable lines. On/off activity is measured in blocks of at least 1 ms and 10/B (B the
  analysed band), so the noise of a continuous signal, even a slow one in a narrow band, is
  not taken for bursts; gaps that keep the signal off less than 30 % of the time must also
  show in blocks 4 times longer (the dips of a slow PSK at its phase reversals do not). A
  signal much narrower than the analysed band must keep its on/off contrast in blocks long
  enough for its own bandwidth (narrow noise in the whole band is no bursts) unless the
  on/off pattern is periodic (pulses); a record that is on only at its start or end is not
  bursty. When the bursts last 50 ms or more, ADP also searches for the clock inside the
  bursts only (the gaps are blanked). A clock switched on and off regularly has sidelines at
  Br ± the burst rate nearly as strong as Br: ADP takes the centre of that comb;
* **pulse train PRF**: the same, with pulses shorter than 5 ms or on less than 25 % of the
  time (radar);
* **mains hum**: an envelope line at 50, 60, 100 or 120 Hz (rectifier ripple) that is not
  an on/off gating and that the MFSK-clock detector does not see: hum modulates the
  amplitude only, while a 50 Bd PSK or on/off keying also moves the instantaneous frequency;
* **tone beat**: a line explained by two steady tones of the band beating (CW interferers),
  whichever detector sees it, a mix of two such beats (90 and 170 Hz beats give 10 Hz), a
  harmonic of a beat folded about Fs/2, or a pair of sidebands of a beat around it at ± the
  clock (BPSK 100 Bd with CWs 380 Hz apart: 280 and 480 Hz; the clock itself stays).
  Tones drifting together are checked in 2 s pieces of the fragment, and tones keyed on
  and off together (DTMF, bursts of two carriers) inside the bursts.
  With 3 or more strong beating tones, a Br commensurate with their spacings gets at most
  0.45, and so does, with 2 or more, a line of one detector more than 15 dB below their
  strongest beat. Low harmonics of a beat (2·b … 4·b, weaker than it) are beats too. A true Br that
  is exactly the sum or difference of two beats is flagged as well and hidden ("No clock
  found"): with CW interferers in the band, cut them out with the H markers (a band around
  the signal without the tones) and run ADP again. The same helps when two CWs are spaced
  commensurate with Br (Br = k·s or s/k, k ≤ 8): they look like FSK tone lines and cap the
  confidence at 0.45.

A clock line within 0.5 % of a stronger flagged line is the same periodicity seen by the
other detector and takes its kind. The list holds up to 8 lines, clocks first, each group by
score; flagged lines (with a note) get at least 2 places when there are any, and fill the
places the clocks leave. The confidence (0–1) grows with the line's SNR over the detection
threshold (full 7 dB above it), the number of symbol periods in the time the signal is on
(full at 100), the agreement of the two detectors (an envelope line alone counts 0.9), and
the margin over unrelated lines (harmonics, the other detector's view of the same line,
symmetric sidelines and sidelines at ½ to 3 times a burst or pulse rate are no rivals); a
crowd of comparable lines (OFDM, noise) or a comb with an ambiguous fundamental lowers it
(4 or more lines within 3 dB of the best: no clock), and a rate commensurate with steady
tone lines (integer-index FSK) is capped at 0.45 (a tone line must hold 0.3 % of the power
and keep its amplitude and phase over the fragment). Harmonics of Br above Fs/2 that fold
back (2400 Bd at 8000 Hz: 2·Br seen at 3200 Hz) are no rivals either. When the strongest line is a burst/frame
period or a pulse train, every clock line more than 10 dB below it is taken for a stray
line of its comb and flagged, unless it is one of the two strongest lines of the search
inside the bursts (with at least 10 periods per burst, not one of a crowd); the next clock
line is then the result. A low line with fewer than 10 periods per burst at up to 64 times
the burst rate is a line of the burst comb. Below 0.1 the result is **No clock found** and the strongest
periodicity is shown instead, with its kind, so you can tell a burst cycle from a clock too
weak to trust; the global Br is then left as it was. Steady tones only (their lines hold
90 % of the band's power and their beat is the strongest line), or a single steady tone
with 99.9 % of it and no clock line fully trusted by both detectors, also give **No clock found** (the result window then shows no low-confidence
warning). The CLI (`sa measure adp`) prints the same, plus a `bursts:` line (time on,
typical burst length) when the signal is bursty. With `--br-range` you assert where Br is:
lines inside the range are not flagged as burst/frame periods or pulse trains.

### WaveForm window

Open it with the popup menu → **Wave Form module**. It is a min/max-decimated time plot (I, Q
and |z| for I/Q signals) with:

* left-drag to set the V markers (shared with the sonogram), with the F/G/D/E readout; a
  marker is moved by its ▼ triangle in the top band (a drag on its line below starts a new
  pair), and a drag between the triangles moves both markers;
* right-click a marker to fix it (red): it keeps its time while you scroll (Markers stay on
  screen when scrolling, see the sonogram's mouse section) and a left drag moves the other one;
  right-click again to free it (off screen: right-click its red mark at the edge);
* Zoom to V, Full, Auto Y or Scale / Offset, Full screen; the red ✕ shows the whole signal
  (vertical scale 1);
* **◀▶** / **▶◀** (*Horizontal scale: stretch / shrink*) zoom time ×2 from the **left edge**
  of the view, as in SA: the time at the left edge stays put, so in an ACF lag 0 and the first
  peaks stay in sight after each press. Only when a shrink would run past the end of the record
  does the view move back to end there. The V markers keep their times (in SA they stay at
  their screen places);
* the wheel as in every plot: scroll pans, pinch or ⌘ + wheel zooms at the pointer,
  ⌥ + wheel changes the vertical scale; a double-click hides this window's V and H markers (again: shows them);
* the filter of the top toolbar, `LPF [value] <== RRC [α] [slider]` as in SA 6.2.1.4: the
  arrow button is the **filter switch**, it points at the active filter (`<==` = LPF,
  `==>` = RRC), toggles it, and the other side is greyed; a click on the `LPF` or `RRC`
  caption selects that filter (nothing changes when it is already active). **LPF**: the value is the cut-off; its list is SA's `Fr 5`, `Fr 10`, `Fr 20`, `Fr 35`, `Fr 50`, `Fr 75`, `Fr 100`, `Fr 200`, `Fr 300`, `Fr 600`, `Fr 800`, `Fr 1200`, `Fr 2400`, `Fr 4800`, `Fr 9600` (values below Fd/2), the current Br and the number of cycles. **RRC**: the value is the
  symbol rate Br (both copied from the global Br when the window opens, until a value is used: then a new WaveForm — also after the next phase detector — starts with the filter type, values, α and cycles last set or run in any WaveForm, kept between runs of the program, U-32) and α (0.05…1,
  default 0.5) is set with the field or the slider. **▶LPF** / **▶RRC** in the lower toolbar
  runs the active filter into a new window; the RRC is a zero-phase root-raised-cosine
  matched filter (−3 dB at Br/2, nothing above (1 + α)·Br/2, DC gain 1): the signal is not
  shifted in time, the markers stay on the same symbols, and a phase-detector output keeps
  its Hz scale. The RRC is 16 symbols long, 4/α symbols for α below 0.2 (a small α has long
  tails: the filter is slower and its transients at the ends of the record longer). It needs
  at most 4096 samples per symbol: a lower Br is refused ("Br too low for this sample rate:
  resample (decimate) first"). Its Br goes up to Fd/2 on a real record and up to 0.8·Fd on an
  I/Q record (the complex band −Fd/2…Fd/2 holds the filter's ±(1 + α)·Br/2; when (1 + α)·Br is wider than Fd the filter folds: `⚠ band > Fd` appears next to the row, and `sa op rrc` warns). The filter type, α and both values are kept in sessions;
* the **back** icon (↩) next to ▶LPF / ▶RRC: *Back to the signal before the filter* — raises
  the window of the signal before the WF processing (LPF / RRC / HPF / Copy made here; every
  filter opened a new window, nothing is undone). While a CCF is drawn over the signal the
  first press only clears the CCF (as popup ▸ More ▸ Clear CCF; its tooltip says so), the next
  one goes back; **HPF** / DC block (popup ▸ More);
* Copy fragment, ACF, CCF, a quick **Freq** of the V fragment (zero crossings), Measurement
  of Freq, Spectrum, Save As.

**H markers.** Every WF window has its own pair of H markers (▶ triangles at the left edge,
lines across the plot), as in SA, worked with the mouse as the sonogram's (see the mouse table
of the sonogram). Their values are those of the plot's vertical axis: frequencies after the
phase detector, correlation levels in the ACF window, the signal's units otherwise; they are
not the sonogram H markers of the document. The window opens without them; they appear when
you select:

| Action | Effect |
|---|---|
| Left-drag in the plot | The dragged rectangle sets the V and the H markers in one motion. An axis moved 3 points or less keeps its markers: a flat drag sets only V, a thin vertical one only H, a click nothing |
| Shift + left-drag or right-drag | New H markers; the V markers stay |
| Left-drag in the left band (the ▶ triangles) | On a triangle moves that marker, between the two triangles moves both (their distance kept); elsewhere in the band a plain press (a rectangle from the edge). The right band works as the scale (it has no triangles) |
| Left-drag on the scale left of the plot (Hz, correlation or amplitude) | The same: on a marker that one, between both, elsewhere a new pair |
| A press on an H line inside the plot | A press on the empty plot (the line is moved only by its triangle) |
| Right click on a ▶ triangle | Fixes the marker (red; one at a time): a press on its triangle or its place on the Hz scale does nothing, and every other H drag moves the other one. Again: frees it |
| Double-click in the plot | This window's V and H markers off; again: back on |

Moving them is an Undo step (⌘Z), and sessions keep them. **Sum**'s histogram, **Count
freqs** and **FSK dem** use the same pair. Info shows their values after the phase detector
(`Fu`, `Fc`, `Fl`, `dF` and `Hz/pix`) and in the ACF window (`A`, `B`, `A-B`, `B/A`, below);
in any other WF window, as in SA's browse mode, the markers are shown without their values.
Shift held at the press starts a new H pair; to snap a dragged V marker to a peak
(**Peak**, U-23) press Shift only at the release.

Results of the WF functions open as WF windows; **Sonogram** switches the view.

**Peak** (ACF window, or a CCF drawn over the signal). It is not easy to put a marker exactly
on a correlation peak, so **Peak** in the lower toolbar moves each V marker to the nearest
peak of the ACF (of the CCF curve when a CCF is shown): the highest local maximum within
±12 pixels of the marker (at least ±3 samples when zoomed far in). A fixed (red) marker and,
in the ACF, a marker at lag 0 stay where they are. Holding **Shift** while releasing a
marker you drag does the same for that marker. The marker sits on the peak's sample, but the
peak's lag is refined between samples with a parabola through the three samples around it;
Info (`lag1`, `lag2`, `dlag` with 4 or more decimals, `S` = 1/dlag), the lower read-out
right after Peak and the **ACF peaks** list (lag and 1/lag) show the refined value
(e.g. `106.6669 ms`), and VMW opened from this window takes the refined Δt as its line time
T (`As time` too). Moving the marker by hand drops its refinement. On the command line
`sa op acf --peaks N` (and `sa op ccf --peaks N`) prints the same peak list.

*Frame periods: take the ACF of the demodulated signal.* The ACF of raw audio (a carrier
keyed by the data) oscillates at the carrier frequency, so near the frame peak there are
carrier crests only a fraction of a millisecond apart; Peak lands on the highest crest, which
may be next to the true frame peak, and a VMW opened with that lag slants. For a frame period
take the ACF of the phase-detector output (or of the envelope, |z|) instead: its peak is the
frame peak itself and Peak gives the exact value.

**The ACF window.** ACF (15, or the WF window's ACF button) opens its result as a sonogram
document, as every function in SA; right-click it ▸ **Wave Form module** opens the ACF window
(lag mode). Sessions saved by earlier versions, where the ACF opened as this window directly,
restore as they were.

**H markers in the ACF window.** The ACF window (lag mode, as SA's WF-type ACF window) has the
same pair of H markers and the same mouse handling as every WF window above: none when it
opens; a left-drag rectangle in the plot sets the V and H markers in one motion (a flat drag
only V, a thin vertical one only H), Shift + left-drag or right-drag sets a new H pair, the ▶
triangles at the left edge and the correlation scale left of the plot move one marker or both,
a right click on a ▶ triangle fixes / frees it, and a double-click hides / shows this window's
V and H markers. Their values are correlation levels (the left scale), so they compare ACF
peak heights: with them set, Info shows `A` (the upper marker's level), `B` (the lower one's),
`A-B` and `B/A`, with `10·log10(B/A)` in dB when both levels are positive (the normalized ACF
is a power ratio: a component holding a fraction p of the power gives a peak of height p).
Undo / Redo cover them and sessions keep them. The peak list, Δlag / 1/Δlag, **Peak** and
**- VMW -** work as before; Shift held at the press starts an H pair, so press Shift only at
the release to snap a dragged V marker. Sum, Count freqs and FSK dem are not offered in the
ACF window.

**Scales.** Under the plot is the time scale (labelled as the sonogram's: `2.5 s`; once a tick
reaches a minute the whole scale reads m:ss, `0:55`, `1:00`, `1:02.5`),
left of it the amplitude scale in the signal's units, in Hz after the phase detector. Both
follow scrolling and zooming, the vertical scale (▲▼ / ▼▲, ⌥ + wheel) and the right scroll
bar's offset; a value on a scale is the value the cursor read-out shows at that place. In the
**ACF** window (lag mode) the lower scale is the lag in ms (s from 10 s on) and the left one the
correlation value. A **CCF** drawn over the signal has its own range, ±1 (I/Q: 0…1) when it
appears: its correlation values are labelled inside the plot at the right edge in the CCF
colour, the left scale stays the signal's, and the cursor read-out adds `CCF` with the curve
scale's value at the pointer. While the CCF is shown, **▲▼** / **▼▲** and ⌥ + wheel zoom the
pink CCF trace (the wheel at the pointer's CCF value), not the signal, and its labels follow;
a double-click on its labels at the right edge returns it to ±1 (I/Q: 0…1). Once the CCF is
cleared they act on the signal again. The time scale works the V markers like the band of the ▼ triangles:
a drag on a marker moves it, between the markers moves both, elsewhere sets a new pair (a red,
fixed marker stays and the other one moves); a right click on a marker fixes / frees it. A
double-click on either scale shows the full view; the wheel over a scale works as over the
plot. **Options ▸ Show scales** (on by default, remembered between runs) hides the scales in
every WF, ACF and CCF window at once; the plot then fills their space as before.

## PSK/QAM analysis

### Harmonics (X^N)

Toolbar 13 (⇧⌘X), needs V × H. The window shows the spectrum of the selection raised to the
power N (normalized as `z^N/|z|^(N−1)` by default) with a marker at N·Fc:

* ◀ / ▶ change N; the Carrier field has ±1 / ±0.1 / ±0.01 Hz steps; click in the plot to
  move the marker;
* **Measurement of Freq** of the line (the result is divided by N), **Set as Carrier**,
  **Set n-Ary**, **PhasePlane**.

The (q) window is a sonogram with the usual time scale under it and the frequency scale left
of it (always shown; Options ▸ Show scales does not hide them). It is complex and its axis
is relative to the Carrier field: a component at f of the signal appears at N·(f − Carrier),
so 0 Hz is the Carrier field and every offset is N times larger (as in SA). The Info overlay shows each marker also as the original frequency
(`100.00 → 1800.00` = Carrier + f/N), the cursor read-out adds it as well, and Measurement of Freq
gives the real carrier. Any N (odd too) can be set with ◀ / ▶.

The automatic search (Tools ▸ X^N: suggest n-Ary) tries N = 2, 3, 4, 6, 8, 12, 16 and suggests the smallest N with a clear line (a weak
line at N = 4 hints at QAM when the equalized constellation agrees, see the known limits
below). The sidelines N·Fc ± Br give Br.

**Coincident lines.** When no order has a clear line, the strongest lines of several orders
can still agree on one carrier: a short HF QAM-32 burst had no X⁴ line, but X⁶, X⁸ and X^12
all peaked at Fc ≈ −433.8 Hz with an SNR of 12–15 dB. Lines that are measured (status Ok),
at least 9 dB over their bin's noise, inside the occupied band and not at a tone of the plain
spectrum agree when their carriers differ by at most 3 bins / N of each order. Agreeing
orders whose greatest common divisor g has a line itself suggest PSK-g (X^8/X^16: PSK-8;
X²/X⁴/X⁸: BPSK; g = 2 or an odd g needs three orders — an FSK tone gave X²/X⁴, X²/X⁶ and
X³/X⁶); g = 4 is QPSK or QAM. Otherwise two or more agreeing multiples of 4 including X⁴ or
X^12, without an X³ line, are the pattern of QAM (lines at N = 4, 8, 12, 16 only). The
agreement is reported only when the equalized constellation at its carrier is QAM (as for
the weak-line note): n-Ary 4, "X^8/X^12 lines agree: probably QAM-16/32/64". Lines of several
orders also agree on the tones of an M-FSK (with h = 1 every tone is a line of every power),
but its equalized constellation is a constant modulus; a PSK's is too, so the PSK-g patterns
only keep a weak PSK-8 or BPSK from reading as QAM and are not reported themselves. A
QAM-32 whose only agreeing lines are X^8/X^16 (the PSK-8 pattern) is reported as QAM when the
equalized constellation is QAM. The carrier is the agreeing lines'
carriers weighted by their precision; the confidence is always low, a clear line of any
order wins, and lines a rule rejected or at both X² and X³ (a tone or a residual carrier)
never count. The band must centre on the common carrier: at the Br of the reference order
(its clock feature within 0.35·Br, else the spectral centroid within 0.15·Br), or a measured
clock feature centred on it, or — without any Br — the centroid within 2 % of the power
band, closer than an M-FSK's inner tones. Lines that agree on a sideline or on an FSK tone
suggest nothing (noise, OFDM, FSK, MFSK, MSK and tone combs gave no agreement in sweeps of
about 1900 records, 1008 of them M-FSK with h = 0.5…2). The reasons list the orders and the ones that do not fit (X⁶ of that burst). A pair of lines without a
centre line at X² is reported as MSK/GMSK/OQPSK-like (carrier = the centre, Br = the
spacing, the tones Fc ± Br/4 = the lines / 2), also on HF where fading spreads each line over
a few peaks and when the selection spans a gap between bursts. Br is the bit rate: OQPSK
gives the same pair, and its symbol rate is Br/2. A pair is no MSK when the spectrum within
±1.5·Br of its centre is less than 4 dB above the spectrum 1.5–4·Br away (an MSK is a hump of
about ±0.75·Br; 7.5 dB and more even at 0 dB SNR in a wide selection): two 1200 Bd BPSK on
carriers 40 Hz apart have X² lines 80 Hz apart without a centre line in a flat band of
1600 Hz (about 0.3 dB); nor when the hump at its centre is more than 2.5·Br wide (at 10 %
of its height over the floor; an MSK about 1.2·Br). When the selection holds nothing beyond
±1.5·Br the pair passes. A slow MSK over a few hundred bits (50 Bd over 4 s) has a weak line
at its centre (the mean of its phase walk, 12–15 dB below the pair); a centre line counts
only when it is within 10 dB of the pair in both prominence and level. Their X⁴
line at the pair's centre (2·f₁ + 2·f₂, six times stronger than 4·f₁ and 4·f₂) is then
rejected too ("co-channel centre"), and the result is the stronger carrier or none. An X^N line at a sum of two strong,
comparable tones of the plain spectrum, a·f₁ + (N − a)·f₂ with 0 < a < N (the midpoint for
even N), is an FSK with an integer index (h = 1: shift = Br, the tones are lines and z² has
a line at f₁ + f₂): the result is FSK-like with the two tones, no n-Ary. Only when the
tones switch (the power at each tone over 3/shift seconds, with its slow fading removed and
the variance the noise floor adds subtracted, correlates below −0.4 between the two tones:
FSK h = 1–4 −0.65…−0.9 from 10 down to −5 dB SNR, also on fading HF; two CWs on a PSK
−0.1…+0.8; on a record too short for that, when each tone with its gating lines holds at
least 12.5 % of the power) and the shift is a
whole multiple (1–4) of the signal's Br (the envelope's clock line, or its 2nd / 3rd
harmonic), or no Br is found: a PSK with a residual
carrier or a pilot and a CW interferer (Br 1200, the tones 500 Hz apart) keeps its n-Ary.
A line of the plain spectrum is a tone at 20 dB over its surroundings, or at 15 dB when it
holds at least 10 % of the power (a faded tone is spread over about ±1 Hz). With such an
FSK pair an X² / X⁴ line pair is no MSK (it is two members of the FSK's comb 2·f₁, f₁ + f₂,
2·f₂ when fading hides the third): the result stays FSK-like. Nor is a pair an MSK when
the plain spectrum is a line comb (periodic data: its z^N is a comb too). For PSK-16 the comb of lines is almost flat; the carrier line is chosen with the
spectral centroid of the signal.

A given Br (`--br`, the session's Br) is used when the signal has a clock feature at it. A
stale 2·Br is caught because Br/2 has a clock feature too; periodic data (the probe frames of
a serial-tone modem repeat every 160 symbols) also has features at Br/2, so the given Br is
still used when the envelope |z|² has a line at it at least 6 dB stronger than at Br/2. The
reported Br is the given one (when confirmed), the spacing of the MSK pair, or the sidelines'
spacing when a clock line of the envelope confirms it (a pair at 3·Br reports the envelope's
Br); sidelines that no clock feature confirms (a comb of periodic data) are reported as a
spacing, not as Br.

The search does not take every clear line (H-4). Strong tones of the plain spectrum (a CW
tone, a pilot) are subtracted before the signal is raised to the power N; when the plain
spectrum has five or more such lines inside the occupied band it has a line comb (periodic
data) and the lines in the band are not subtracted (removing its strongest members bent the
X^N lines of the modulation), unless they all lie close (within 5 % of the shift) around
two strong tones: an FSK pair in bursts, whose gating adds lines next to each tone. A hum
or spur comb outside the band is subtracted as usual. The
occupied band (rule 3) is taken from the plain spectrum with its narrow lines median-filtered
out, so a hum comb no longer pulls the band centre. A clear line is rejected when:

1. it lies at k·Br (also folded at the sample rate, sr ± k·Br with k ≤ 8): a clock line, e.g. the X²
   line at Br of an 8-PSK. A carrier at a multiple of Br/N puts the carrier line there too
   (PSK-8 at 1800 Hz, 2400 Bd: X⁸ line 14400 Hz = 6·Br), so the line is kept when it holds
   a large share of the power of z^N, or when the envelope |z|² has no line there, X^{2N}
   has a line at the same carrier and the carrier is at the centre of the clock feature
   (within 0.2·Br/N; 0.4·Br/N with a clear X^{2N} line). The X^{2N} line counts only if it
   is not a clock line itself (2k·Br in X^{2N} is the same clock evidence as k·Br in X^N):
   at a clock multiple it needs a large share or 2 dB over its ±Br neighbours. Without a
   line in X^{2N} the line must be a local maximum of its comb (2 dB over both ±Br
   neighbours). A line of X⁴, X⁸, … that lies beyond N/2 times the reach of the envelope
   |z|² (the width of the selected band; below 2·Br for an RRC pulse, whose envelope has
   no harmonic at 2·Br) cannot be a clock line and is kept, at most medium, when its
   carrier is the comb line nearest the clock-feature centre (QPSK at 1800 Hz, 1200 Bd
   through multipath: X⁴ 7200 Hz = 6·Br). A line folded at the sample
   rate counts as a clock line only when the record is aliased (the envelope shows the
   folded pattern of rect pulses at a few samples per symbol, a line of 13 dB); at 8000 Hz, 1200 Bd every
   multiple of 400 Hz is a folded multiple, so RRC PSK-8 there is not affected. The clock
   line at Br itself is never taken, unless it holds a large share of the power of z^N
   (BPSK with Fc = Br/2). A line of a higher order Br/N from a carrier rejected as a clock
   line is the next line of the same comb and is rejected too. Br is the one given
   (session Br, `--br`), else the order's sidelines or one found at a lower order;
2. its carrier f/N is a tone of the plain spectrum, unless the line is at the centre with
   symmetric ±Br sidelines or survived the tone's removal with a clear line in X^{2N} (a
   residual carrier). After a tone was removed, the order's own X² line must also hold at least 10 %
   of the power of z²: the residue of a removed tone gives a weak line at 2·f with no
   modulation behind it; at a higher order N the line is the residue when an order that N
   is no multiple of also has a clear line there (X² and X³: a PSK-M has lines only at
   multiples of M). A line Br away
   from N·f of a removed tone is the tone's sideline when the tone is nearer the band
   centre than the line's carrier. The line is at a sum of two strong comparable tones (FSK
   with an integer index, see above);
3. its carrier is outside the occupied band centre ± Br/2 (± 0.25·Br with a given Br that
   the signal confirms; without a Br ± 0.25 of the occupied bandwidth);
4. a comparable line (not a clock line) lies closer than about Br/2: a comb of lines from
   periodic data (test patterns, preambles) or FSK, not a carrier line with its sidelines.
   The comb's carrier is kept: the order's strongest line, with symmetric ±Br sidelines, at
   the centre of the clock feature of an envelope clock line (within 0.4·Br/N), at least
   3 dB above every comb line within the window (8-PSK at 1800 Hz, 2400 Bd with probe frames:
   X⁸ 36 dB, the comb 4 dB lower); it is then at most medium. The X² combs of such a PSK are
   flat (their strongest line leads by about 1 dB) and stay rejected.
   A line other than the strongest of its order is taken only with symmetric ±Br sidelines.
   PSK-3 / PSK-6 lines need a line at the same carrier in X⁶ / X¹².

The smallest N with a line that passes is suggested, with a confidence: **high** (the
order's strongest line by 6 dB, or 6 dB over its ±Br neighbours, not one of several
comparable lines, symmetric ±Br sidelines, the carrier at the clock-feature centre and a
line at the same carrier in X^{2N}), **medium** (sidelines or centre), **low** (neither).
A line picked from a flat comb (several comparable lines, e.g. through multipath) is at
most medium, with or without a given Br.
A line at a clock multiple is at most medium: treat it as a hint and check it with
PhasePlane. The status bar and `sa harmonics --auto` give the reasons (tones removed, each
rejected line with its rule); if no line passes, no n-Ary is suggested. Giving Br (ADP first)
makes the rules sharper.

`sa harmonics --auto` lists every order's lines; the tags are `strongest`, `band centre`,
`clear`, `suggested` (only the line of the suggestion) and `rejected: <rule>`; an order's own
line that was not taken is printed as "not taken". The last line is always a one-line
`Verdict:` (n-Ary with carrier and confidence, MSK/GMSK/OQPSK-like, FSK-like, or why there is
none). `sa harmonics --n N --br X` lists the sidelines at the given Br and says so in the
table header ("Br X given", or "given (not confirmed as the symbol clock)": a clock feature at Br/2 as strong, or none at Br); when the order's line is the
comb member nearest the band centre rather than the strongest peak, the strongest is named
under it.

Known limits of the suggestion (generated test signals):
- The line comb that keeps its tones is counted inside the occupied band taken as its power
  centroid ± half its width; on a tilted or lopsided spectrum comb lines near an edge may
  fall outside and be removed. Only the 8 most prominent lines of the plain spectrum are
  looked at as tones (at most 4 removed), plus lines outside the occupied band among the 20
  most prominent (up to 10 removed in all, a 50 Hz hum comb), so a strong hum comb outside
  the band can take most of the 8 and hide an in-band comb.
- Two signals on close carriers (co-channel) are one spectrum to the search: the suggestion
  follows the stronger one, and with equal levels there may be none (or one of the carriers
  when its X² line stands out, e.g. two BPSK 20 Hz apart). Their X² pair is no MSK when its
  hump is more than 2.5 times the pair's Br wide (two 600 Bd BPSK 65–100 Hz apart: 800 Hz
  for a pair Br of 130–200) or stands less than 4 dB out of its surroundings; two signals
  further apart than about Br/2 of the pair can still look like an MSK.
- An FSK with a strong CW near one of its tones (30 Hz away) is not recognised: only the two
  strongest lines are tried as the tone pair (the CW and the nearer tone, which do not
  switch), and the FSK's X² line at its midpoint gives a false n-Ary 2.
- A rect PSK with two CWs exactly ±Br/2 from its carrier is, with suitable CW phases, an FSK
  with h = 1 in all but the pulse (FSK h = 1 = two tones + a BPSK at the midpoint): the
  switching test then may call it FSK-like (the generator's CWs at phase 0 on a 1200 Bd
  BPSK: correlation −0.55). Other phases keep the PSK's n-Ary.
- A carrier outside the band that holds 80 % of the signal's power above the noise floor
  (10 % cut off on each side), by more than a tenth of that band's width, is rejected
  whatever the clock feature says. Inside that band the order's strongest line holding at
  least 30 % of z^N's power is not rejected by the clock-feature centre of a Br that was
  not given (a measured Br can be wrong: a clean BPSK at 1800 Hz, 1200 Bd measured 1600).
- A clipped real record (noise at full scale, e.g. a 16-bit WAV of a −5 dB signal with 8 %
  of the samples clipped) has non-Gaussian noise, whose fourth power has a line at the
  sample rate: X⁴ suggests "n-Ary 4 at sr/4" over the whole band. Select the signal's band
  (H markers) to avoid it.
- Rect pulses that alias weakly are not detected as aliased (8-PSK at 24000 Hz, 1800 Bd,
  1875 Hz: "6 @ 2200, medium" from an aliased X⁶ line at ≈ 13 samples per symbol; through
  multipath also at 5–7 samples per symbol, e.g. 9600 Hz, 1800 Bd, 1133 Hz: "4 @ 1950,
  medium").
- Rect QPSK at 8000 Hz, 1800 Bd, 1550 Hz through multipath (2.2·Br of a rect pulse wider
  than the band): with the H band 300–3300 Hz mostly "8 @ 1550, medium" (the right carrier,
  the n-Ary twice too high: X⁴ lost its line to the clock rule) or a wrong low BPSK; on the
  whole record mostly no suggestion. Check the n-Ary with PhasePlane.
- 2400 Bd in a 300–3300 Hz band at 11025 Hz: 2·Br lies outside the band, the pulse shape
  cannot be told and a line at a clock multiple needs X^{2N} or a dominant line; carriers at
  multiples of Br/N (e.g. 8-PSK at 1500 or 2100 Hz) then give no suggestion.
- The QAM note ("weak line: probably QAM", "first line at X^12: probably QAM") needs the
  constellation to agree: a weak X⁴ line alone also comes from QPSK through multipath, at a
  low SNR or in a short fragment. The fragment is equalized blind at the suggested carrier
  and Br (the ISD corrector in AM mode, up to 4000 symbols) and the note is given only when
  the symbols keep QAM's amplitude rings (1.25 ≤ E|y|⁴ ≤ 1.8; QPSK equalizes to a constant modulus, bursts with gaps between them give far more than 1.8)
  and a QAM grid fits them better than QPSK; the reasons show the measurement. On
  the generated sweep (QPSK / QAM-16 / QAM-64, 8000–48000 Hz, 1200–2400 Bd, five channels,
  6–30 dB, 0.4 and 4 s) QPSK got the note in 1 of 353 suggestions (205 before), every QAM
  that had it keeps it. Still possible on short (0.4 s) QPSK fragments at about 6 dB, where
  the two cannot be told apart. A fragment too short for the equalizer (under about 150
  symbols) gets no note. A first line at X^12 without the QAM evidence (PSK-12 also has
  its first line there and equalizes to a constant modulus) is reported as n-Ary 4 with low
  confidence: X^12 alone does not fix the n-Ary. The check is skipped (no note) when no Br
  candidate centres the band on the suggested carrier: the line is then probably a
  sideline.
- Rect QPSK at 22050 Hz, 2400 Bd, 3011 Hz through a strong one-symbol echo, no Br given:
  mostly "4 @ 1811, medium" (Fc − Br/2, a sideline at the edge of the occupied-band rule);
  with the Br given "8, medium". Check the carrier with PhasePlane.

### PhasePlane

Toolbar 14 (⌘P), needs V × H; several PhasePlane windows can be open.

**Settings.** Mode *Spectrum* or *Phase plane*. Br, Carrier and n-Ary are bound to the Params
bar of the document. Modulation: PSK (n-Ary 1…32; 1 = carrier PLL off), π/4-DQPSK, or
QAM-16/32/64 (QAM-32 cross has no usable X⁴ line: enter its carrier to within a few Hz).
PLL Slow / Medium / Quick / Hard; RRC α; clock sync and a manual clock phase; exact phase tune;
Offset off / OQPSK / auto (with confidence); AFC; **NonStop** (continuous: loop the display, demodulate in two passes) with **AutoReset** (reset the generators and PLL before each pass).
A new window opens as in SA: NonStop on, RRC off (α 0.5 when switched on), Points 2000,
n-Ary 2 unless the document's parameters give one, Contrast 80; a session keeps its own values.

**Br above half the sample rate (I/Q records).** On an I/Q (complex) record the signal may
take the whole band −Fd/2…Fd/2, so its Br may be above Fd/2: PhasePlane (and the ISD
corrector, the quality curve, `sa demod psk|qam`) accepts Br up to **0.8·Fd** there (38 400 Bd
at 48 kHz): the occupied band (1 + α)·Br fits in Fd up to α = 0.25. Below 2 samples per
symbol the matched filter runs on a copy upsampled by an integer factor (×3 at 24 000 Bd,
×4 at 38 400 Bd), so the loops see at least 4 samples per symbol; the times, markers, bits,
MER, Br and carrier stay those of the record, and the result is that of the same signal at
twice the rate (synthetic BPSK / QPSK / OQPSK at 24 000…34 000 Bd, 48 kHz: the MER within
0.12 dB of 96 kHz, the same bits). No need to convert I/Q → Real first. With RRC on, a
warning says when (1 + α)·Br is wider than Fd (the band edges overlap). A **real** record
keeps the limit Fd/2: its band 0…Fd/2 cannot hold more, and converting it to I/Q does not
widen it ("Br … is above half the sample rate … of this real record").

**Tracked BR.** With the clock recovery on, the BR field of a running PhasePlane follows
the clock loop. While the loop pulls in (from a BR 0.1 % off: about 400 symbols at Medium,
12 000 at Slow) it shows the loop's own estimate; then it shows the mean symbol rate of the
strobes since then, over at most the last 65 536 (Slow), 32 768 (Medium), 16 384 (Quick) or
8 192 (Hard) symbols, while the timing itself keeps following the signal (the loops are
unchanged; only the shown value is averaged). In time, at Slow: about
27 s at 2400 Bd, 3.6 min at 300 Bd, 22 min at 50 Bd (Medium half of it, Quick a quarter,
Hard an eighth; the pull-in before it at Slow: 5 s, 40 s, 4 min). On HF multipath the
channel's delay moves the timing by whole symbols within a second, which the loop's
estimate took for a rate change: on a STANAG 4285 record (2400 Bd) the BR now stays within
about ±0.15 Hz at Slow and Medium, ±0.2 Hz at Quick and ±0.3 Hz at Hard after the first
10 s, where it swung by ±1…5 Hz (Hard up to ±28 Hz) before. Use Slow or Medium for a BR
reading: on a weak or distorted signal (MER under about 7 dB without the equalizer) the
wide clock loops of Quick and Hard slip symbols now and then, and the mean rate shows it
(up to ±0.6 Hz at Quick, ±10 Hz at Hard on that record). The window starts over at Start, at a
NonStop pass, when the equalizer restarts and on a burst 10 dB over a noise lead-in. A BR
that really changes within a record is shown late (half of a step once as much time has
passed since the step as from the pull-in to it, at most about 0.7 × the window): Break and
Start again on it. After the run the field keeps the window's last value. `sa demod psk|qam` prints
the same value in its `tracked: … BR a -> b` line (JSON `tracked.br`, `stats.tracked_br`);
its `final … Br` line (`stats.final_br`) is the mean symbol rate of the whole run, pull-in
included, which the time mapping and the ISD corrector use.

**PLL speeds.** As in SA, the four buttons only change the bandwidth of the second-order
carrier loop (and here also of the clock loop and the AGC): carrier `B_n·T` 0.002 (Slow),
0.01 (Medium), 0.04 (Quick), 0.16 (**Hard**, 4× Quick as in SA). Hard follows a fast
frequency change (a swing of ±40 Hz at 3 Hz on QPSK at 1000 Bd, where Quick slips) but
passes the most noise into the phase: on a steady signal its clusters are wider than
Medium's. The bandwidths scale with Br; SA's are per sample, a fixed width in Hz (its Hard
is about 85 Hz wide), so Hard's carrier loop is at most 100 Hz wide and Quick's narrows to
at most 50 Hz once the carrier has locked (Quick's acquisition keeps the full width and
pull-in range for up to 16 384 symbols, then goes back to its start carrier; a burst
10 dB over a noise lead-in starts a new acquisition; from 1250 / 625 Bd up), but never
under twice the next narrower speed's.

*Trade-off at high Br:* with an unknown carrier (Range, Hz = auto), Quick and Hard search
widely during the first seconds of a record or a burst (6.8 s at 2400 Bd), so the tracked
carrier can swing by up to the carrier range before it locks or is pulled back. When the
carrier is known, enter **Range, Hz**: the wide acquisition is skipped, the capped loops run
from the first symbol, and an unlocked loop (AFC on, PSK) more than half the range off
drifts back towards the entered carrier without waiting for a first lock: the carrier stays
within about half the range from the start (a synthetic 8-PSK HF modem at 2400 Bd without
the equalizer, never locked: Quick within 11 / 22 Hz with Range 20 / 60 Hz, instead of
165 Hz in its first seconds). Only a pull-in within half the range is free: enter about
twice the uncertainty of the carrier (8-PSK through multipath at 2400 Bd, Quick with the
equalizer, carrier +40 Hz: Range 60 Hz does not lock, Range 100 Hz locks).

**Staying near the entered carrier** (GitHub #27). The AFC measures the carrier offset from
the X^N line before the loops start. Through a dispersive channel (multipath) or on a framed
HF modem the X^N spectrum can show several lines of comparable strength: when no line clearly
dominates, the AFC keeps the entered carrier rather than guess; after a noise lead-in it
measures the burst, not the noise ahead of it. Neither the AFC nor the carrier loop moves the
carrier more than the **carrier range** from the entered value: **Range, Hz** in the PLL
group (0 = auto), `sa demod --carrier-range HZ`, screenshot `--demod carrier_range=HZ`, kept
in sessions; when the carrier is known, enter about twice the uncertainty of the carrier (a pull-in within half the range is free);
an entered range also skips Quick's wide acquisition, see above. Auto keeps the carrier
inside the first point where a decision-directed loop can lock falsely, Br/M (the
constellation then turns by a whole symbol step per symbol): 0.9·Br/M, at most Br/4 (BPSK)
and at least 0.1·Br (PSK-16 and up); the AFC searches the same range; QAM, symmetric under a
quarter turn, as QPSK (0.225·Br). For 8-PSK at 2400 Bd that is ±270 Hz. With the AFC on,
a PSK loop that has locked and then stays clearly unlocked for about a thousand symbols (a
fade, a gap, heavy multipath) drifts back towards the AFC's carrier instead of wandering;
a locked loop and an acquisition (until the first lock after Start or an equalizer
restart: a pull-in from a carrier error) are not touched. Such a loop (also one that never
locked) is also re-checked by the AFC on the next stretch of the record, then at growing
intervals: a carrier step the loop slips on (Hard on a +30 Hz step of 8-PSK at Es/N0
12–14 dB, a +60 Hz step of QPSK at 10 dB) or a wide loop that wandered off a poor signal is
put back on the carrier the AFC measures. A line back at the entered or the previous AFC
carrier is taken; a new carrier only when its line is clearly stronger than the lines at
the tracked, the entered and the previous carrier, the signal is not in a gap or a fade,
and the line is not a whole Br/N from those carriers (a real step within about
16 · Br/(2048·N) of a whole Br/N, 300 ± 2.3 Hz for 8-PSK at 2400 Bd, is therefore not
taken). A line close to the tracked carrier changes nothing, and a steady tone (a CW
interferer, also one alone in a noise gap) is never taken; a tone about as strong as the
signal (S/I −2…+1 dB) still pulls the loop towards it, so Medium can end a few Hz off
(+7 Hz on a test record, +3 Hz before). **A PSK with a residual (unsuppressed) carrier** is
measured and followed: when the AFC finds no X^N line (a carrier of 7 % or more of an 8-PSK's
power bends its points so far that the line collapses) it removes the strongest line of the
plain spectrum and measures again, and takes the new line only when it sits at that line's
carrier (a residual carrier moves with the signal; a CW interferer elsewhere in the band is
not taken). While the loop of a QPSK or 8-PSK tracks, the carrier is a fixed point in the
derotated symbols: from 3 % of their power (up to 30 %; a signal whose mean ever held over
40 % counts as carrier-dominated and keeps its carrier) its running mean over 512 symbols is
taken off before the decisions (with the equalizer, off its input) once it is confirmed as a
carrier: the decisions leave it over and the symbols keep a constant modulus around it (with
the equalizer the modulus alone). A mean that is in the data itself (an unmodulated
preamble, unbalanced or idle data), also when a carrier vanishes and such data follows, is
not removed. A BPSK keeps its carrier (it bends its points too little to matter, and the
loop follows it as a pilot). The constellation and the trajectory are
shown as received, as in SA (the points sit around the carrier's offset); the MER is that of
the symbols without the carrier, and the status says **Residual carrier removed (x %): MER
without it**. BPSK / QPSK / 8-PSK with 3…15 % in the carrier are acquired 25 Hz off and
follow a further 30 Hz step at every speed, with and without the equalizer. A signal without
a residual carrier is demodulated bit for bit as before.
With the AFC on, a burst 10 dB
over a noise lead-in or a gap (also a gap only 10…20 dB under the burst, after about 8000
symbols of it) starts a new acquisition at every speed and the AFC measures the burst; a
loop that stayed locked through a shallow fade keeps its carrier. With the AFC on but
without a line (it abstained on a poor signal), the acquisition keeps its full integral
gain only while the signal's S/N says the decisions are reliable, at every speed (Slow
keeps its design gain in any case), and for the first few hundred symbols of a blind
equalizer's convergence. So Quick and Hard no longer wander tens of Hz off a fading 8-PSK.

*How far the AFC measures* (measured on generated BPSK / QPSK / 8-PSK / QAM-16 at 1200 Bd,
RRC 0.2…0.5, Es/N0 6…20 dB, flat and multipath channels): the X^N line gives the carrier,
and which line of its comb (lines Br apart, Br/N in carrier) is the carrier is decided by an
independent, decision-free estimate from the band edges — the spectral correlation at the
symbol rate, which needs some excess bandwidth (roll-off) and which multipath hardly moves.
On those records the AFC never took a comb sideline within its search (QPSK and QAM up to
0.225·Br, BPSK 0.25·Br, 8-PSK 0.1125·Br); it abstains without a usable X^N line (8-PSK at
6 dB) and rarely errs on QAM-16 through a deep multipath tilt (a wrong X^4 line). Without
that estimate (offset QPSK, a band without excess bandwidth, PSK-16 and up) the AFC picks
the comb line as before, from a coarse estimate and the entered carrier with a near-edge
confirmation; there a carrier at 0.20…0.22·Br can still take a sideline. Beyond the
range the carrier's own X^N line falls outside the
search and only a sideline is inside, at a false-lock point Br/N from the carrier: the AFC
abstains where it can tell (the comb points beyond its search), but the loops start from
the entered carrier and lock on that false point from there (QPSK at 0.24…0.3·Br: 3…8 of 8
records reported a lock 300 Hz from the carrier). The lock indicators cannot tell such a
lock from a true one. Enter a carrier within the range above (the X^N view shows the line).

**Upper graph (live AM / X^N view).** As in SA, the graph above the constellation is
computed from one window of **Blocks × 512** samples of the record (Blocks 10…50, or 1…200
in More ▾) and is re-drawn as soon as **Mode**, **N** or **Blocks** change, without Auto:

* **AM**: the spectrum of the envelope. Its line at the symbol rate shows Br; a click near
  the line snaps to it and sets **BR** (green cursor).
* **X^N**: the spectrum of x^N of the record mixed down by the carrier, drawn around a fixed
  red centre cursor at N·Carrier, with blue cursors at ±BR. A click near a line sets
  **Carrier = F / N**; the graph is re-computed and the line moves under the centre cursor.
  N = 1 shows the spectrum of the signal around the carrier. A line farther than Fs / 2
  from N·Carrier (a carrier more than Fs / (2N) off) wraps around, so start from a rough
  carrier.

The trace sits on the **noise floor at the bottom** of the graph (the median level of the
visible frequency range, so the noise lies on the bottom edge), and the **scroll bar at the
right is the vertical gain**: drag it up to stretch the trace upwards (lines rise, a strong
line may go off the top and is clipped), down to flatten it. At the middle position a line
20 dB or more above the noise reaches about 85 % of the height; a weaker line stays
proportionally lower (10 dB: about 40 %), so plain noise never looks like lines. This
applies to the AM, X^N and corrector spectra and to the signal's spectrum (not to the
Angles histogram). **Spectrum of the signal** takes its floor lower (the level 10 % of the
visible range lies under), because the signal's hump fills most of the band: the hump
stands above the noise outside it instead of lying on the bottom.

The **scroll bar under the graph moves the window through the record** (time, within the V
markers), so you can look for a place with a clean line. Zoom and pan the frequency axis with
the usual gestures (pinch or ⌘ + wheel, wheel or trackpad scroll; ✕ in the corner returns to
the full view). The window's time span is printed in the graph. During a Start run the
clicks do nothing (Break first, as for the fields). If a new graph cannot be computed, the
old one stays with a red "not updated" note in its label line. A click takes only a real
line (a peak 4.5 dB in AM, 6 dB in X^N, above its surroundings): a click on noise or on an
empty record changes nothing. After **Auto** the graph shows the
corrector's spectrum of the corrected signal until Mode, N, Blocks or the time bar change; its
right-click menu switches between the live graph, the corrector's output and the spectrum of
the signal (a click on a peak there sets the carrier). Sessions keep the time position.
`sa isd-view FILE --mode am|xn --n N --blocks B --start S --carrier HZ [--click HZ]` computes
the same graph and prints the BR or carrier a click on the line gives.

**Displays.** Points (density heatmap), Transitions, Trajectory, Angles (with histogram and
peak list), Eye (I and Q); Absolute or Relative; Start / Break, Points... (tail length),
Contrast and Clear. **Point style** (right-click the constellation; not in SA): **Density (as
SA)** — the default heatmap — or **Dots**, **Crosses**, **Circles**, **Squares** drawn one by
one (at most the latest 20 000 symbols), with **Point size** 1…5 px and **Connect consecutive
points** (a faint line through the symbols in order), as in the OFDM Channels boxes. It applies
to Points and Angles (Transitions and Trajectory keep their own drawing), per window, and is
kept in sessions. The **Delay** slider is the sampling instant within the symbol (clock
phase, in symbols; the only timing with Synch BR off).

**Run control and good segments.** As in SA, a Start run (with Life) can be slowed down,
paused and restricted to a good part of the record:

* **Speed** (under Contrast): symbols per second of the run, from 1 (slow motion, SA's Delay)
  to **max** (the whole run at once).
* **Pause / Resume**: holds the run where it is. The constellation, the tracked Carrier / BR
  in the fields and the position stay; Resume goes on from the same symbol, Break ends the
  run. The position of the run is shown in seconds on the progress bar, as a yellow tick on
  the time bar of the upper graph and as a dashed yellow line on the document's sonogram.
* **Mark segment**: sets the document's V markers around the symbols shown (during a run the
  last Points... symbols before the position). Undo restores the old markers.
* **Run segment**: Start again on the document's V markers only; **Whole** (right of the
  quality strip) returns to the whole selection. Sessions keep the segment.
* **Quality strip** (under the constellation): press **Quality** to compute, in the
  background, the relative S/N of every block of the selection (about 300 blocks of at least
  256 symbols), each demodulated on its own with the current Carrier, BR, n-Ary, PLL, RRC and
  modes. Green: carrier locked; yellow: a constellation above the noise; red: near the noise;
  grey: none found. Hover a block for its time and value; drag over several blocks to set
  the V markers to them, or double-click a block to set them to that block; **Best** sets them to the longest run within 3 dB of the typical
  level of the best part (short dips are bridged). Then Run segment demodulates just that part. After changing a setting the strip says
  so until Quality is pressed again. `sa pp-quality FILE --fc HZ --br BD --n-ary N` prints the
  same curve with the best segment.
  The strip frames (light blue) the time span the upper graph shows (`Blocks` × 512 samples
  where the time bar put it); a single click on the strip moves the upper graph there
  (centred on the click), as dragging the time bar would, and the frame follows the time bar
  and the Blocks setting.

**Equalizer** (not in SA; under RRC filter). An adaptive symbol-spaced equalizer inside the
demodulator: `Taps` (odd, 3…63; 11–21 suit most records) and `μ`. It starts blind (CMA) and
goes decision-directed (LMS) once the decisions are reliable; under the progress bar the mode,
the MER before → after it and a plot of the taps. **Training** trains it on a known probe
instead of waiting for the blind start:

* **None**: blind, as described.
* **STANAG 4285**: the standard's 80-symbol sync and three 16-symbol probes per 256-symbol
  frame are built in (8-PSK, n-Ary 8).
* **From selection…**: put the V markers around one clean occurrence of a modem's probe (zoom
  in the waveform or sonogram; 32…256 symbols, e.g. the 112-symbol BPSK probe of a QAM
  modem) after a run that covered it, and choose From selection…: the decided symbols of the
  shown result there become the probe (`Learned (N)`; the note under the row gives the count,
  the MER of the selection, yellow when it is noisy, and how often it was found again in the
  result). Symbols that do not repeat in those other occurrences (data caught in the
  selection, even a whole frame) are dropped; a yellow `not repeated in the record` means
  the selection was found nowhere else and trains only where it occurs. The window demodulates again with it.

Wherever the probe is found the taps are trained on its known symbols, decision-directed
between the probes; the rotation of the decisions (45° for 8-PSK, 90° for QAM) is taken from
the correlation, so the probe is found at any lock state (if the carrier slips inside a
probe, only the part at one rotation is trained on). The read-out adds `Probe: N hits,
MER x dB` (the MER of the probe symbols before training on them, last pass); `Probe not found: blind`
(and a warning in the output window) means the run is exactly the blind one. On a
STANAG-4285-like signal through a three-path channel the equalizer settles within 4…8 blocks
of 256 symbols instead of 16…27, and starts decision-directed after about 600 symbols instead
of 2000–3000. Sessions keep the training, learned symbols included.
`sa demod --eq --probe s4285|FILE`, `--learn-probe A:B`, `--save-probe FILE` (a probe file on
another scale is brought to unit power with a warning).

With the ISD corrector on (Corr-ON) the run demodulates the corrected signal (of the segment
after Run segment). It lasts as long as that part, so the position, Mark segment and Run
segment work as usual, and Quality computes the curve of the corrected signal (the strip's
title says so; after Reset or another step it asks for Quality again).

**Side panel.** Carrier and clock lock lamps (referenced to the constellation's noise
baseline, so dense QAM never reads "locked" on noise), S/N, MER, EVM, the final Fc and Br, and
warnings (for example a real signal whose carrier is too close to 0 Hz). For QAM the carrier
lamp also needs resolved clusters: `clusters` is the share of the symbols within a quarter of
the minimum point distance of their decided point; it must be at least 0.40 (0.30 for QAM-64,
whose clusters at Es/N0 21 dB with the Quick PLL read about 0.38; clean QAM reads 0.6–0.9,
a constellation smeared by frequency-selective fading or a carrier the PLL cannot follow
about 0.2, shown as "not resolved"). On noise-like clusters this is in effect a MER floor
(about 13 dB for QAM-16, 16 dB for QAM-32, 18 dB for QAM-64); a smeared constellation fails
it because its spread is that of a low MER, while the phase metric and the decision-directed
MER, folded into the decision cells, still pass. `sa demod qam` prints the same value and the PLL speed: the window opens with PLL
Quick (as SA), `sa demod` defaults to Medium — give `--pll fast` to get the window's result.

**Bits.** 0/1, bytes, HEX with `x`, or the code map (32 symbols, 64 for QAM-64); differential
decoding (phase steps); Swap I/Q (the other OQPSK lock state); Copy / Save.... The signal
selector loads another window's document.

### ISD corrector

A panel inside PhasePlane: a blind, fractionally spaced equalizer.

* Criterion: **Mode** AM and/or X^N (`More ▾` ▸ Criterion AM and X^N together: the X^N radio then reads
  `X^N + AM`), degree **N**; blocks, taps. The improved algorithm (decision-directed once the
  decisions are reliable) is always on.
* **Choosing N for QAM**: the X^N criterion of a QAM takes its phase reference from the line of
  y^N, and some degrees have almost none. When less than 5 % of the power of y^N is in the
  constellation's line (|E aᴺ|² / E|a|²ᴺ; always 0 when N is not a multiple of 4) a grey hint
  under the corrector, also in the output window, names the best degrees, e.g. `X^32 has almost
  no line for QAM-32: use 12 or 16`. QAM-32's line holds 1.2 / 2.7 / 16 / 17 / 1.4 / 21 / 17 /
  0.02 % of the power at N = 4, 8, 12, 16, 20, 24, 28, 32 (at N = 32 the 32nd powers of the
  eight outer points almost cancel), QAM-16's 15–27 % at every multiple of 4. Nothing is
  blocked; PSK gets no hint. `sa op isd-correct mode=xn degree=N` and `sa demod --isd` print
  the same text as a `warning:` line.
* **(B)**, as in SA: the X^N graph's title gives the line's peak-to-noise, e.g. `line 21.4 dB
  over noise`; with (B) on (the default) the sidebands at ±BR are not counted as noise
  (`(B: without ±Br)`), with (B) off they are. (B) changes nothing else.
* **Where it trains**: on the part of the record the upper graph shows (`Blocks` × 512 samples
  where the time bar put it, as in SA). Move the time bar to a good stretch (the quality strip
  helps: a click on it moves the graph there) and press Auto; after moving the time bar or
  changing Blocks, the next Auto starts a new session there. On an HF record the channel
  changes within seconds: the corrected signal therefore follows the channel from the trained
  taps (PSK, BPSK decision-directed; QAM keeps the trained taps), and the correction helps
  most near where it was trained (the output window says where).
* **Auto / Break / Reset**; a convergence plot (MER and cost per step); the X^N spectrum of the
  corrected signal on the same axis as the live graph (N·Carrier + f), the red line on its
  peak and the cyan lines at ±BR, the hover with F and F / N; a click on a line sets
  Carrier = F / N (then Auto (new)); Before / After constellation. **Reset** turns the
  corrector off and the upper graph shows the record's live graph again.
* With the corrector on (**Corr-ON**), Start and Run segment demodulate the corrected signal of
  the part they run (the selection, or the segment).
* **Save as new document**: I/Q at 8 samples per symbol, carrier = the residual offset; its
  sample rate is 8 × the symbol rate the clock loop measured (so it lasts as long as the
  fragment and its Br is the record's). PhasePlane opens it with clock sync and RRC off,
  because it is already re-timed.
* **After Auto the run goes on** (GitHub #26): when the step ends the window demodulates the
  corrected signal (Corr-ON). A playing run continues from the symbol it was at, a paused one
  resumes, NonStop keeps looping; without a run a new one starts. Press Auto again to keep
  improving while it runs (Run to convergence works the same way). Break starts nothing.

The corrector keeps the best taps (never worse than uncorrected). Changed taps apply to the
next Step. After a changed carrier, Br or RRC (for example a click on a line of the upper
graph), or once the upper graph's window moved (time bar, Blocks), the button reads
**Auto (new)**: one press resets the corrector and steps (on the window now shown).

## FSK/MFSK analysis

### Phase detector

Toolbar 17 (⇧⌘P), needs H. Output: the instantaneous frequency of the H band in **Hz**.

* Exact phase difference about the band centre: linear over the whole band; soft band edges,
  so keyed signals do not ring.
* At low SNR, clicks are held and the output is limited to the band ±25 %.
* A V fragment is processed with margins as long as the filters' reach.
* **A Br stored in the document** (Params bar, ADP, a saved file's metadata, or `br=`)
  **switches on the automatic LPF**: Gaussian, −6 dB at 1.5·Br for MFSK, or at Br when the
  document's n-Ary is 2 (no overshoot). `fc=...` sets the cut-off, `lpf=off` disables it.
* For FSK the lowest implementation loss comes from a tight H band: the tones ± Br/2 (the
  demodulator shows this tip).

The result opens as a sonogram document, as in SA; its values are marked as Hz (kept by Copy,
LPF, Resample and in saved files). Right-click it ▸ **Wave Form module** for the WaveForm on a
Hz scale (green trace), where Sum, Count freqs and FSK dem work on the frequency levels. The
FSK demodulator's own phase detector still opens its output as a WaveForm. Sessions saved by
earlier versions, where the phase detector opened a WaveForm directly, restore as they were.

### WF window: Sum and Count freqs

* **Sum** shows the level histogram (green on a Hz scale, light blue otherwise) between the
  window's H markers described above (Shift-drag or right-drag sets them, a rectangle drag
  too, a marker is moved by its ▶ triangle at the left edge; right-click a marker's triangle
  to fix it, one at a time; kept when Sum is turned off), Hz/px zoom 0.5…0.01 and a pan
  slider. In Sum a left-drag rectangle in the plot (or any new pair) replaces the H pair and
  clears the Count freqs result, which was fitted between the old markers. **Sum stays
  checked until you uncheck it** (GitHub #42): every new WaveForm window — the next phase
  detector output, another operation or document, a WaveForm opened from the FSK dem —
  opens with Sum as you last set it in any WF window, also after a restart (settings.json).
  Windows already open keep their own state; a session restores the state it saved.
* **Count freqs** gives the grid size N (4…400) and Δf, draws the fitted grid and allows −/+
  correction. When another grid fits about as well it says **Ambiguous** and lists the
  alternatives (more lines or a longer fragment are needed). "Weak lines between channels: N
  may be 2N−1" is shown when weak peaks sit on the midlines of the grid; "looks like FSK-2
  with split tones (shift X Hz)" when the only channels are two close pairs at both ends (an
  FSK-2 whose tones each show as two lines: not an N-tone grid). Moving a marker or the
  V fragment clears the result.
* The markers need not be exactly on the lines: each one snaps to the nearest line within a
  quarter of the line spacing (also to a weak extreme channel outside the strong lines), and
  the label shows "markers snapped to the lines: a / b" when they moved. Markers taken from
  AOF's extreme tones therefore work even though the phase detector shows the lines a few Hz
  elsewhere. A marker with no line near it gives "marker 1 (…) is not on a line … (nearest
  line …)"; a histogram without distinct lines (a noisy phase-detector output: narrow the H
  band or give Br for the LPF) says so. A marker within a line's own half width is always on
  it, and needle-thin peaks between the lines (flat runs a declicked phase detector holds at
  intermediate values) do not limit the snap and are not channels.
* Two levels (FSK-2) are no grid: `sa count-freqs` then reports the levels and the shift
  (`2 levels only … FSK-2`, `shift … Hz`) instead of "fewer than 4 frequencies".
* **Set n-Ary** writes n-Ary and Shift.
* **FSK-2 / MFSK** send the V fragment to a demodulator (the histogram markers become its
  level markers); **VMW** opens the raster.

### FSK-2 / MFSK demodulator

* Br (Enter), levels 2…256. Br may be up to 0.6·Fd (about 1.7 samples per symbol), so an I/Q
  record whose Br is about half its sample rate (e.g. 24 000.256 Bd at 48 kHz, 2 samples per
  symbol after the phase detector) is demodulated without resampling; a higher Br is refused
  ("Br … Bd is above 0.6 × the sample rate: resample up first").
* **Input filter** (left group of the top bar, as in SA 6.2.1.4): the **RRC** check box, the
  value box (type and press Enter, or pick from the list; it follows the dem's Br until you
  edit it, and its `(Br)` entry makes it follow again) and, under it, α with its slider
  (greyed while RRC is unchecked; the whole group is greyed for an I/Q input). RRC
  unchecked: a zero-phase LPF (as the WaveForm's ▶LPF, one pass) with the value as cut-off,
  1 Hz … 0.49·Fd. RRC checked: the zero-phase RRC matched filter (as the WaveForm's ▶RRC)
  with the value as Br, 5 Hz … 0.6·Fd, and α 0.05 … 1 (default 0.5); a Br below SR/4096 is
  refused ("Br too low for this sample rate: resample (decimate) first"). Switching the check
  box brings the value into the new mode's range.
  Nothing changes until you press **▶F** in the lower bar: the filter then runs on the dem's
  input (the phase detector output it was opened with; only the V fragment and a margin
  around it are filtered and kept) with progress, and the dem demodulates the filtered
  signal. A second ▶F replaces the first filter (filters are not stacked). **↺** goes back
  to the initial (unfiltered) input; pressed while the filter runs, it stops it. The text
  panel shows the filter in use, e.g. `Filter: RRC Br 75.00, α 0.50`. Settings and the
  filtered state are saved in sessions (the filter runs again when the session opens).
  On noisy input the LPF at about the Br narrows the level clouds and removes decision
  errors. The RRC is matched only to RRC-shaped transmissions: on the rectangular frequency
  steps of a plain FSK / MFSK its narrower band (−3 dB at Br/2) smears neighbouring symbols
  and can raise the error rate (on MFSK-4 in tests: 31 % → 40 %, the LPF: 31 % → 1.3 %) —
  use the LPF there.
* **Auto phase sync** (default), as SA's `A`: the Br in the box is taken as correct and only
  the best sampling instant is found — two Brent searches (the coarse offset in samples, then
  the fine phase) that maximise the mean absolute soft value at the instants (the distance
  from the decision line, or from the middle of the outer MFSK levels, a value beyond the
  outer levels counting as on them: the widest eye), the instant then centred on the eye's
  top. The Br is not estimated: a wrong Br shows as level lines that slope and cross along the
  fragment in the level display, and stepping the Br with the ▲▼ columns straightens them
  (e.g. 50.00 → 50.09 Bd on a Baudot record). When the eye is smeared at every phase the text
  panel says "Eye nearly closed (contrast …): check Br (or few transitions in the fragment)".
  Smooth-pulse 4-level keying such as C4FM at moderate SNR can read near that threshold even
  at the right Br.
* **No Br tracking in the window**, as in SA: the auto phase (and `A`, which adopts its
  phase and switches to manual) assumes the Br in the box is correct. Find the Br by looking
  at the level display: step it with the ▲▼ arrows (or type it) until the level lines are
  straight and the eye opens, then let the auto phase (or `A`) place the sampling instant.
  Near 2 samples per symbol enter the Br as exactly as you can, or resample up first
  (I/Q → Real) if the record allows it. Br tracking (the clock line of the transitions with a
  Br search ±2 %, bursts timed segment by segment, the upsampled path below 4 samples per
  symbol with its check of the mirror rate Fd − Br) is available only in the CLI:
  `sa demod fsk2|mfsk --track` (see below).
* Or a coarse phase slider, plus a fine phase. Unticking the check box keeps
  the phase the automatic synchronization found (as `A`); then a Br change (▲▼ per digit or
  the field) keeps the symbol grid at the left edge of the level display, so a Br error shows as
  level lines that cross and open along time and the right Br makes them straight.
* `sa demod fsk2|mfsk`: the auto phase (SA's, at `--br`) by default; `--track` tracks the Br
  (not with `--manual-phase`); the JSON `timing` has `mode` (`phase`, `track`, `manual`),
  `br_tracked` with `--track` and `eye_contrast` with the auto phase.
* Integrate-and-dump decisions. Default: the central half symbol for FSK-2, a point sample for
  MFSK (the window would average in the transitions of close levels; C4FM gains from 0.5 at low
  SNR). The level display always shows the point sample at each decision instant (interpolated
  at the fractional instant), that is the true levels: at a few samples per symbol (e.g. OQPSK
  at 4) each band is made of thin stripes, the levels of the ISI patterns at the instant.
* **Double half-wave detector**: the centre c is frozen at the middle of the markers when it
  is switched on and can be edited; the markers then sit on the folded levels.
* The signal plot shows the zero-beat lines (boundaries), the decision instants, the
  extreme-level markers (red), the inner level lines (blue) and the decision line (yellow), all
  draggable; an eye diagram and the histogram of the values at the sync instants (C4FM shows its
  four levels).
* Bits: Natural / Gray / APCO-25 / custom map, Invert, Differential; 0/1, bytes, HEX `x` or
  code map; an inversion check (run lengths); Copy / Save / **Bit viewer**.
* Level display: scroll moves through the symbols, pinch or ⌘ + wheel zooms by octaves of bits
  per pixel around the pointer; the red ✕ goes back to the automatic X scale (all symbols).
* **Colour** of the level display (GitHub #43): at its right is the sonogram's colour strip on
  the number of symbols in a pixel in dB (10·log10 n: 0 dB = one symbol; empty pixels stay
  black) — its histogram, the Top (orange) and Bottom (blue) lines to drag (between them:
  both), **Auto** (or a double-click; on by default: Top at the 99.5th percentile, Bottom low
  enough for single symbols to show, recomputed whenever the picture changes) and the palette
  on a right click (default Green). Palette and manual levels are saved in sessions. This
  replaces the brightness bar.
* **Moving the levels in the level display** (as in SA):
  * a ▶ marker at the left edge moves the lowest / highest level; the inner level lines (the
    short blue dashes at the left edge, or anywhere along the line) and the FSK-2 decision line
    move one by one. The pointer shows a vertical double arrow over them;
  * a press in the left marker strip (or in the level-number column on the right) **between the
    two ▶**, not on a line, grabs **all levels** (hand cursor) and moves them together, keeping
    their spacing;
  * while you drag, the scale stays as it was at the press, so the line stays under the
    pointer; it cannot leave the visible range. After the release the scale stays while the
    lines fit, otherwise the display fits the lines again (drag to the edge, release, drag
    again to go further). ▲▼ / ▼▲ and the full view also re-fit it;
  * lines keep their order and at least 6 points between neighbours (with many levels, half
    the mean spacing of the levels over the display, at least 1 point; repeated drags do
    not shrink it). Lines on top of each other are pulled apart by the
    direction: dragging up takes the topmost, dragging down the lowest; the decision line wins
    over a level line it sits on;
  * a click without moving changes nothing;
  * moving a ▶ marker scales the inner lines between the markers proportionally (equally
    spaced lines stay equally spaced); lines that reach the least gap pack against the
    marker, which stops when all have. A decision line you have dragged stays between the
    markers and moves only when a marker pushes it; the automatic one (midway between the
    markers) follows them. Lines all on one value (an old session) are pulled out of
    the stack one by one, also when no result can be computed;
  * the demodulation (bits, text) is updated when you release the mouse;
  * the lines in the signal trace plot follow the same rules (its vertical range stays as it
    was at the press until the release);
  * **Equal spacing** next to the level count (also in More ▾) puts the inner lines back to
    equal spacing between the markers.

### AOF

Toolbar 16, needs V × H. L and S (samples), Start / Stop / progress; a time × frequency scatter
(low-quality blocks in grey); a histogram with the tones, their spacing and the recommended L
(⅓ of the shortest element; *Use L = ...*); Set n-Ary / Set Shift.

*min quality* and **Auto** (on by default): blocks below the quality are left out of the
histogram. With Auto the threshold starts at the min quality (0.8) and is relaxed to 0.7, 0.6,
0.5 while fewer than a quarter of the blocks reach it — on wide-band MFSK, or with blocks near
the symbol length, only a few % of the blocks reach 0.8 and the histogram would miss most
tones. The toolbar shows the value used ("used q ≥ 0.50 (auto, relaxed)" in orange when it was
relaxed; the tooltip has the fractions). Auto off: the min quality is a fixed value. Sessions
saved before keep their fixed value.

### VMW

Rows of length TS (the V-marker Δt; after **Peak** in WaveForm with a CCF, the refined Δt
between the peaks), coarse (log) and fine regulators, *by angle* ◀ ▶ (30° …
0.1° steps), stroboscopic step 1…1000 (list `S 1`, `S 10`, `S 20`, `S 40`, `S 80`, `S 150`,
`S 300`, `S 500`, `S 800`, `S 1000` as in SA; any step can be typed), row height 1…10 px (and the zoom below), a start
slider and the wheel. Right-drag along a slanted feature corrects TS. **Auto align** measures the
period (FFT autocorrelation in the background, with Stop); a repeating sync word of 5 % of a
frame is enough, with about 1e-7 relative accuracy. A purely periodic waveform (a fax-like
image) and asynchronous characters (Baudot: start and stop bits around random data) work too.
Not found: a waveform that is the negative of itself half a period later (a square wave, only
odd harmonics) correlates as strongly at half the line time, so it is not taken for a period
of TS; neither is a tone or narrow-band noise whose period lies outside ±5 % of TS.

**More ▾** (at the right of the top row) opens a panel under the top row with our extras:
**Fine ±0.1 %**, **Straighten by angle** with ◀ ▶, **Zoomed out** Mean / Peak, **Zoom: X 0…TS,
Y scale preset**, **Clear row markers**, **Auto align** and **Multitone grid…**. The panel
is not a menu: it stays open while you use its controls and the raster (try Fine or ◀ ▶
several times and watch the rows straighten), until you press **More ▴** or the **×** at its
left. It takes its own row, so it never covers the raster.

**From the ACF.** The ACF window has its own **- VMW -** button: it opens the VMW of the
signal the ACF was made from, with TS = the Δlag of the ACF's V markers (after **Peak** the
refined lag, e.g. `106.6669 ms`), or the strongest ACF peak's lag when no markers are set.
The button is disabled when that lag is 8 samples or less (too short for a line). The raster
starts at the first V marker of the signal. Use the ACF of the phase-detector or envelope
output for frame periods (see *Peak* above): on a raw-audio ACF the peak may sit one carrier
crest off and the raster slants.

**Colour.** At the right of the raster is the sonogram's colour strip: the histogram of the
raster values (in the signal's units, Hz after the phase detector), the Top (orange) and
Bottom (blue) lines to drag (between them: both), **Auto** (or a double-click: Bottom / Top
at the 1st / 99th percentile of the raster, recomputed whenever the raster changes) and the
palette on a right click. The right scroll bar of the raster moves both levels. Palette and
levels are saved in sessions (sessions saved before open with the grey palette and
automatic levels). This replaces Bright and Contrast.

The raster opens in SA's colours: **SA red** (black → dark red → red → orange → light orange)
for an amplitude or any other signal, **SA violet** (near black → blue → violet → magenta →
orange → yellow) for a phase-detector output (Hz scale). Both palettes are in every palette
menu (sonogram too). A palette you pick in the VMW's strip menu replaces this default for
that window, whatever the source, and is kept in sessions; until then the VMW follows the
source's units. **Options ▸ Default palette ▸ VMW** sets another palette for every new VMW
raster (Auto (SA) is the rule above).

With **Bipolar (blue–red)** the colour range is centred on zero whenever the raster's values
cross it (the 1st / 99th percentiles have opposite signs: a signed waveform, the phase
detector of an I/Q record, an FSK discriminator with a zero crossing): Auto sets Bottom / Top to
± the larger of the two percentiles, so zero is the dark middle, positive values (a phase
increment) are red and negative ones (a decrement) blue, equally bright for equal deviations.
Dragging Top or Bottom moves the other line symmetrically about the centre; the right scroll
bar moves both, i.e. shifts the centre (to centre on a carrier offset). Choosing Bipolar with
manual levels on such a raster makes them ± the larger of |Bottom|, |Top|. Values that do not
cross zero (an amplitude, the phase detector of a real record, which gives absolute Hz such as
1300 / 1700 Hz) keep the plain percentiles: Bottom blue, Top red, their midpoint (about the
carrier for a two-tone FSK) dark.

**V markers.** The document's V markers are drawn in the raster as in SA (green ▼ at the top,
a line through the rows) at the place where their time lies in the rows. Drag a marker by its
▼ at the top of the raster to move it (by the drag's share of TS); press in the same band
between the two ▼ (the cursor becomes a hand) to move both by the same amount, keeping dT, as
on the scales of the sonogram and WaveForm; a left-drag in the raster
(also on a marker's line) sets a new pair. A fixed (red) marker does not move: a drag in the
raster, also between the two ▼, then puts the other marker at the time under the pointer.
Dragged together, the pair stops when the earlier ▼ reaches the left edge or the later ▼ the
right edge — it stops exactly on the edge, the same way a single ▼ does (see the next
paragraph) — and at the ends of the record. This works when the two ▼ are shown in order
(the later one to the right of the earlier one) and less than one line apart: a pair that
wraps round the edge, has a ▼ outside a zoomed view, or spans a whole line (dT = TS, the ▼
on both edges) is not moved by its middle — drag one ▼ instead. WaveForm and the sonogram
show the same markers. **Info** (the check box at the right of the top row, as in SA; one
setting with the WaveForm mode's Info) shows `dT`, `S = 1/dT` and `TSs = 1/TS`.

The later marker is drawn relative to the earlier one: when it is exactly one line after it,
it sits on the right edge of that line instead of wrapping to the left edge. Drag the left ▼
to the left edge and the right ▼ to the right edge: as in SA a ▼ dragged to or past an edge
stops on it (within 4 px counts as on it; it never wraps round to the other side), exactly (between samples if needed), so `dT` reads TS exactly (e.g.
`dT = 00:149.735.513` for TS = 149.735513 ms, and `S` = `TSs`). A marker more than one line
after the other wraps as before. The snapped position is kept with the marker (Undo / Redo
included) until it is moved by hand or a new pair is set; computing or clearing a CCF in the
WaveForm window drops it, as it drops the positions of **Peak**.

**As time.** With As time on, the regulator below the raster steps TS in whole multiples of
the markers' dT: 1×, 2×, 3× … dT (the multiple is shown next to it); the ‹ ›
arrows beside it step N by one up to 10, then by about 10 %. Switching As time on or off does
not change TS: if TS is not a multiple of dT, Info reads e.g. `TS ≈ 7.3 × dT` and TS stays
until you use the regulator or an arrow (› then goes to 8 × dT, ‹ to 7 × dT). Measure a bit or a frame with the
markers, switch As time on and move the regulator to look at 5, 10 or 20 frames per row. With
the markers on both edges (dT = TS) each › gives TS = 2, 3, 4 … × dT and the markers stay at
the left edge and at 1/2, 1/3, 1/4 … of the width. To keep a marker on the left edge at
column 0 when TS changes, As time may move row 0 by less than one line (to a line start of
that marker). Typing TS, clicking its digits, the slant line or Auto align switch As time
off.

**Scales.** With **Options ▸ Show scales** on, the raster has an X scale under it — the offset
within the line, 0…TS in ms, with `TS` at the end of the line — and a Y scale at its left with the absolute time of
the rows in the file (a row's start time is at its top edge; with a strobe step k the rows are
k·TS apart).

**Zoom and pan.** As in the other plots: pinch or ⌘/Ctrl + wheel zooms X around the pointer
(down to 8 samples, out to one line, 0…TS, as in SA; GitHub #39); ⌥/Alt + wheel zooms Y (up to 40 pixels
per row; below 1 pixel per row several rows are merged into one pixel row, down to the whole
record in the raster). Nothing is dropped when zoomed out: a pixel shows the mean of all the
rows and samples it covers, or with **More ▾ › Zoomed out: Peak** their minimum or maximum
(whichever is farther from the median), so a short isolated pulse keeps its full height. A
vertical scroll moves the rows in whole rows (the phase of row 0 stays) over the whole record;
a horizontal scroll (Shift + wheel) pans X. A double-click on the X scale goes back to 0…TS,
on the Y scale to the `Y scale - N` preset; the **Zoom: full reset** button (red ✕ at the
left of the bottom row, as in WaveForm) and **More ▾ › Zoom: X 0…TS, Y scale preset** do
both (the rows' position in the file, TS and the strobe step stay). `Y scale - N` and the strobe step stay quick presets; the combo shows `Y scale - 1/N`
when N rows share a pixel. The bottom scroll bar still moves row 0 anywhere in the file, the
right one still shifts the colour levels.

**Row markers.** Shift + left-drag in the raster sets two horizontal row markers (yellow,
with ▶ at the left edge) on the rows where the drag starts and ends. Drag a ▶ to move that
marker, or press between the two ▶ to move both by whole rows. **Info** shows their absolute
times `H1`, `H2` and `dH` in rows and seconds. With the V markers they form a crosshair: the
time of a dropout or any detail is the row's time plus the V marker's offset. They keep their
times when TS changes, are saved in sessions and are Undo / Redo steps like the V markers;
**More ▾ › Clear row markers** removes them. (Not in SA.)

**Markers off / on.** As in the other plots, a double-click in the raster hides this
window's markers — the V markers, the window's H markers (those of the WaveForm mode) and the
row markers — and the next double-click shows them again (a fixed marker comes back fixed).
Hiding is one Undo step; a session saved while they are hidden loads without them. As time
stays ticked while the markers are hidden and works again when they come back. A new marker
drag while they are hidden (in VMW or in the WaveForm mode) replaces them: the hidden ones
are dropped and the next double-click hides the new ones. As time then follows a new V pair
(TS = N × the new dT); with no V pair left (a new H or row-marker pair) it turns off as
without markers. A double-click in the WaveForm mode with nothing shown there brings back
the row markers hidden in VMW too. Undo of a hide brings a fixed marker back fixed. A
double-click on a scale resets that axis instead.

**Read-out.** Over the raster a box at the bottom shows the row, the row's start time, the
offset within the line (ms) and the value under the pointer, as on the colour strip (Hz after
the phase detector; `…` while the raster of a new view is computed).

### Bit viewer

Opened from PhasePlane, the demodulators, or **Tools ▸ Open bit stream...**:

* rows of adjustable **Width** (bits per row) with suggested widths: the strongest periods
  found in the background (buttons next to **Find period…**; the best one is taken as the
  width when the viewer opens); **−** / **+** and the **↑** / **↓** keys change the width by
  **Step** bits;
* sync word search (0/1 or `0x...`, error tolerance, inverted; background job);
* Invert (Polarity) / Differential (the periods are recomputed);
* the file format is guessed or chosen (0/1, HEX with `x` / `0x`, bytes).

**Find period…** opens the period panel: **Min**, **Max** (auto: an eighth of the stream, at
most 4096; type up to 16 384 for longer frames), **Level %** and **Find** (a background job
with a progress bar and Stop). The list gives each candidate period with its score in **% of
the best** and its **agreement** (the % of bits equal to the bit one period later: 50 % for
random bits, 100 % for an exact repetition); `×2`, `×3` … mark multiples of a listed period,
which come right after it. The plot shows the score of every period of the range (% of the
best) with the Level line (orange) and the significance limit (grey); the current width is
the yellow line. Click a candidate or a peak of the plot to use it as the width. The score
is a significance against chance: the correlation of the bits one period apart above the
background of the neighbouring lags, pooled over the first 16 multiples and normalised by the
number of overlapping bits, so a long lag with few pairs does not beat a short true period;
its unit is the noise of the correlation measured on the stream itself, so oversampled or
correlated bits without a period give no candidate. Feed the viewer decided bits (one value
per symbol), not samples: a stream with several samples per symbol can still show a false
period now and then. A sparse sync word (32 bits in a dozen frames of 3000 bits) is at the
limit of the search; search for the sync word itself instead. Level, Min and Max filter the list at
once; a range wider than the one searched needs **Find**.

*Example (async FSK Baudot, the "D" button of the FSK dem):* ITA-2 characters take 7.5 bits
(start, 5 data bits, 1.5 stop bits), so two characters repeat every 15 bits: Find period
lists 15 first, then 30, 45, … as its multiples. At width 15 the start and stop bits form
straight columns; with **Zoom Y** 1–2 px the whole record fits and the columns are easy to
see. Use the bit slip (◀ ▶ or ← / →) to move a start bit to the first column.

**View.** **Zoom X** (cell width) and **Y** (row height, down to 1 px) are separate;
**Grid** draws the cell lines where cells are 4 px or more, and the code group boundaries;
the colour scheme (Grey, Amber, Ocean, Paper) is chosen next to it. **Code** (5, 7 or 8 bits)
sets the group of **Reverse order** (the bits of each group, counted from the row start, are
shown in reverse: first bit = LSB) and of the Hex / Text views; choosing 5 bits switches
Reverse order on (ITA-2 sends the LSB first), leaving 5 bits switches it off. **Slip** shifts the start of
the rows by one bit (◀ ▶, the ← / → keys, or type the number of bits skipped). PageUp /
PageDown, Home / End and the wheel scroll the rows. **Bits** shows the raster, **Hex** each
row as code groups in hex, **Text** one character per group (5 bits: ITA-2 letters, with
Reverse order on; 7 / 8 bits: ASCII, `·` for the rest). The views
are no decoder: start / stop bits and letter / figure shifts are not handled (use the
Decoder panel).

**Read-out.** The line under the raster shows the bit under the pointer (index, row, column,
value) and the next 4 bytes from it in hex (with Reverse order applied), the selection (drag
over the raster; a click clears it) with its size, the first row shown and the slip. **Width
= selection** makes the selected length the width.

**Decoder…** (D-33) opens the asynchronous character decoder on the viewer's stream (after
its Invert / Differential):

* **Code**: ITA-2 (Baudot: 5 data bits, LTRS / FIGS shifts), ASCII 7 or ASCII 8; **Stop** 1,
  1.5 or 2; **Parity** (ASCII only): None, Even, Odd, Mark, Space; **Invert polarity** (start
  bit 1, stop bits 0); **MSB first** (default LSB first). For ITA-2 the figures table
  (ITA-2 international or US-TTY) and **Unshift on space** (a space in FIGS returns to
  letters; off by default).
* Each character starts at a 1 → 0 edge (the start bit) after the stop bits of the previous
  one, so idle mark between characters is skipped and 1.5 stop bits — 7- and 8-bit
  characters in turn when the stream holds one bit per symbol — decode without drift; a
  stream may begin on a start bit. At the start of the stream and after a framing error the
  decoder looks ahead: of the start edges within one character (and the bit where the next
  character would start if only the stop bit was hit by noise) it takes the one whose next
  six characters (back to back) have the most good stop bits, so leading garbage or a bit
  error costs a character or two and never leaves it on a false alignment (7-bit text sent
  as 8N1: the always-0 8th bit after a letter looks like a start bit). A long run of space
  (a break, a lost carrier) gives one framing error where it starts and no characters
  inside it.
* A character whose stop bit is not mark (framing error) or whose parity is wrong is shown as
  `�` (orange) and counted; the decoding goes on with the next start bit. The line above the
  text gives characters, errors and their %, orange above 10 %; the tooltip splits framing
  and parity errors and gives the mean gap between back-to-back characters (≈ the stop
  length when the characters follow each other).
  CR / LF become line breaks (CR LF, LF CR and CR CR LF one break; LF LF two), BELL and WRU show as `<BEL>` /
  `<WRU>`, codes without a printable form as `·`.
* **Auto** (a background job; the result is noted next to the counts) tries each framing —
  ITA-2 (5 bits), ASCII 7, 7 + 1 and 8 + 1 bits — with both polarities, and ranks them by
  their **framing** error rate (stop bits not mark); framings
  about as good (within 10 %) are ordered shortest first, normal polarity first. The bit
  after the data then decides the parity: even / odd / mark / space if one of them fits at
  least 75 % of the characters, else it is a data bit (7 + 1 = 8 data bits, no parity). So a
  noisy 7E1 stream stays 7E1 (its parity errors are counted but do not decide), and 7-bit
  text sent with 8 data bits reads as 7 bits with space parity (the same text). The stop
  bits come from the gaps between back-to-back characters: 2 when gaps of 1 bit are rare,
  1.5 when gaps of 1 and 2 bits alternate, else 1 (so noise, which hits the second stop bit
  of a 2-stop stream, does not turn it into 1 stop bit). At one bit per symbol some streams
  are the same bits either way: 1 stop bit with one idle bit after every other character
  reads as 1.5, with an idle bit after every character as 2. An extra bit that is always
  mark followed by one stop bit reads as 2 stop bits (8N2, not 8M1). Error rates that differ
  only by chance count as equal, so 7-bit text sent as 8N1, which also frames with inverted
  polarity, reads in normal polarity. MSB first and the ITA-2 options are kept.
* The text is selectable; **Copy** copies all of it, **Save…** writes it as a .txt file (the
  panel shows the first 100 000 characters). A click on a character selects its bits (start,
  data, parity, stop) in the raster and scrolls the raster to them; the character under the
  raster pointer is highlighted in the text.
* Decoding runs in the background with a progress bar and **Stop**; a stopped decoding is
  not restarted by itself (**Decode** runs it, as does a change of a setting). Save… never
  writes over the bit file the viewer was opened from.

*Example (async FSK Baudot):* open the bits of the FSK dem with **D**, press **Decoder…**
and **Auto**: ITA-2 5N1.5 with an error rate of a few % or less means the demodulation and
the inversion are right; a high error rate with every setup means the bits are not one per
symbol (check the Br and the sampling phase). `sa bits decode` does the same from the
command line.

## OFDM analysis

The **OFDM** toolbar button (⇧⌘O) opens the OFDM window on the V × H selection. It has four
tabs:

* **Find CT**: MinBr / MaxBr (or LS in samples), Symbols (red below 40), Survey, Find CT /
  Stop. Next to MinBr / MaxBr the LS of each end is shown (SA's Min Br-LS / Max Br-LS); with
  LS in samples, the Br of each end. The 2-D LS/LU search of the correlation triangle fills a
  results table (sortable by Am or K; double-click opens the channel analysis) and a triangle
  map (auto-scaled, positive part only, a yellow LU marker on the rising side: click or drag
  to move it, ←/→ step it; with **Centre on click** a click also scrolls the map so that the
  clicked point is in the centre). Stepping by counts and by symbols, the Symbols slider and a
  stability readout; a review monitor (1024 samples with a start slider, the cyclic prefix of
  every symbol shaded).
  * **Survey** (on when the window opens): instead of the triangle, the tab shows the
    spectrum of the Find CT window (Symbols × the LS of MinBr samples; SizeFFT selects the
    FFT size) at the slider below the read-outs **Total LS** (the fragment's length in LS of
    MinBr) and **Current LS** (the window's start in the same unit). Move the slider (◀ ▶ or
    the wheel over it) through the fragment: a preamble tone is a single line, the OFDM part
    a flat block of channels. The triangle cannot be found on a preamble, so put the slider
    where the OFDM band begins and press Find CT: the search starts there (the "from … s"
    read-out next to Find CT), and so do the triangle map, its stepping and ADP. Find CT
    switches Survey off; tick Survey to return to it. A window opened on a document that
    already has LU / LG starts without Survey.
* **ADP**: block size and iterations; the exact Br, the number of channels, the frequency
  offset, LU / LG / LS (fractional LU), Shift and K. **Set Params** writes Br, Shift and LU/LG
  into the document; **Shift to the optimal position** makes a new document; **Use virtual
  shift**. ADP measures over the whole fragment (SA measures over the Symbols from its
  current position, so on a fading HF record its values scatter more). Blocks without a
  cyclic-prefix triangle (a preamble, steady tones without a cyclic prefix, noise after the
  burst) are left out of the Br fit and of the offset, with a warning saying how many. The
  Br uncertainty (1σ) also covers the timing wander of an HF path and a section timed
  differently from the rest; the offset's is k = 2.
* **Calculator K**: the List of K with the Magic K matches highlighted, the reference table,
  the Shift / Br / K calculator, and **Resample to Fd = LS·Br** (a new document in which Find
  CT and ADP are repeated and Br before / after is compared).
* **Channels**: the FFT spectrum of the current symbol (click: the bin under the pointer;
  double-click: the first line of the channel range) with the channel strip (click: the
  nearest channel; Home: the lowest channel); the constellations of the selected bin (absolute and relative side by side, Each / Start+, First /
  Last, Show / Break, Equalised); virtual shift; Sync to pilot; Auto (pilot and
  service-symbol detection; blind from the data without them); the modulation per channel and
  model A / B / C; the channels × symbols matrix.
  * **Selecting a bin**: as in SA, a click in the spectrum selects exactly the bin under the
    pointer, whether or not it is a detected channel, so that a preamble tone or a pilot
    outside the channel block can be picked and its constellation seen. The red label at the
    top left reads `channel bin N (f)` for a channel and `bin N (f) (not a channel)` for any
    other bin; the constellation title reads `Bin N (not a channel)`. The margin bins at the
    ends of the spectrum (beyond the analysed bins) say `not analysed` and have no
    constellation. A click on the channel strip under the spectrum selects the nearest
    channel. From a bin that is not a channel, ←/→ go to the nearest channel below / above
    it. A new analysis over the same LU (Sync to pilot, virtual shift) keeps such a
    selection while the spectrum shows it; a session restored before any analysis keeps
    its bin the same way. Another LU, or a selected channel that is gone, selects a
    channel. Sync to pilot is disabled on a margin bin. The label ends with the bin's
    level in the units of the level scale, e.g. `channel bin 12 (1500.0000 Hz), 88.1%` or
    `…, -1.1 dB`.
  * **Sync to pilot, Auto and Reset to ADP shift**: Sync to pilot on a pilot (or a carrier,
    or a coherent tone outside the channels) stops its rotation. On a data channel it syncs
    to the nearest fixed pilot instead and says so, e.g. `Synced to pilot bin 81 (bin 33 is a
    data channel): -0.1973 Hz, LS 320.0010`: the rotation of random data (or of a scattered
    pilot carrier, coherent only every third symbol) says nothing about the offset. Without
    pilots a data channel syncs blind (below). A coherent tone outside the channels (a weak
    preamble tone, a neighbour transmission) syncs to itself wherever it lies, with a note
    when it is off the channels' grid. A tone more than Br/2 from its bin's centre is told
    from its alias 30 Hz away by its leakage into the neighbour bins (a tone x bins from the
    centre leaks x/(x − d) of its value into bin b + d: opposite signs for the two aliases);
    a neighbour that is a pilot or carrier (its own line may turn at the tone's rate) or lies
    outside the stored bins is not used. When the usable neighbours do not tell above the
    noise (a very weak tone, or none usable), the status says `the tone's side of bin N is
    uncertain … may be …` and names the other value. A bin that is not coherent changes nothing (`bin N is
    not coherent …`). A pilot's rotation gives the offset only modulo Br, and the
    two pilot models differ by a few hertz (7.5 Hz for a K = 1/4 modem's pilot on bin 81), so
    Sync and Auto take the alias nearest ADP's offset and refuse a result farther than
    max(3 × ADP's uncertainty, 5 % of the spacing) from it (`… refused — … off ADP's …; kept
    …`). From a shift that far off, Auto always first analyses the channels again at the
    reference's shift and then corrects. If ADP's offset itself is wrong (biased, or on
    another branch of the grid — its uncertainty covers only the fine estimate), **type** the
    right shift into Virtual shift: once the edit is committed (Enter, leaving the field, the
    end of a drag) the typed shift becomes the reference (± 5 % of the spacing) until the
    next ADP run, a new selection or Reset to ADP shift; a line `Reference: typed +x.xx Hz`
    with a **Use ADP's** button shows it, and sessions keep it. While the virtual
    shift is that far off the reference an amber line warns that the channels, pilots and
    constellations may be wrong, naming the reference (`reference: ADP` or `reference:
    typed`; with the channel and pilot counts when they differ from those at its shift).
    **Reset to ADP shift** puts ADP's shift and LS back, makes ADP the reference again and
    analyses again. Without an ADP result for the LU / LG in use and no typed shift there is
    no reference: no guard, and Reset is disabled. The status line at the top is cut to the
    window's width; hover over it for the whole text. CLI: `sa ofdm channels --sync BIN`
    (and `--auto`, which also comes back from a given `--offset` far off ADP's;
    `--reference offset` makes the given `--offset` the reference instead of ADP's).
  * **Bar colours**: as in SA, the bars alternate violet (odd bins) and cyan (even bins), so
    a comb of tones on every other bin (an end section, pilots) is all one colour; the
    selected bin is red and pilots are yellow.
  * **Channel count**: bins beside the channel block that carry no cyclic prefix of this
    signal (an adjacent weaker transmission, a fading tail) are not counted when they lie
    clearly (2 dB or more) under the block's edge, even when they are only a few dB under the
    channels: their cyclic-prefix test reads far under the channels'. Such a band is left out
    as a whole, never in part, and never takes a channel of the block. A band at or above the
    channels' level is counted with them: neither its level nor the cyclic-prefix test can
    tell where the block ends. Where the block's outer channels roll off (a filter edge), a
    band within about 2 dB of the last channel may be counted with them as well.
  * **Linear | dB**: the toggle next to the spectrum title sets the level scale of the bars.
    **Linear** (the default, as SA draws this spectrum): the bar height is the bin's
    amplitude relative to the strongest bin of the shown symbol, 0…100% (a bin 20 dB down
    is a 10% stub), so a comb of tones with weak gaps between them reads cleanly. **dB**:
    power in dB relative to the strongest bin of the shown symbol (0 dB at the top, 60 dB down at the bottom),
    which shows weak bins, the noise floor and small level differences. The choice is
    stored with the session; switching it resets the level zoom.
  * **Levels (Y zoom)**: the scale at the left edge gives the levels (% or dB re the
    strongest bin of the shown symbol). ⌥/Alt + wheel or ⌥/Alt + pinch over the spectrum
    zooms the levels around the pointer's level (down to 0.5 dB, or 0.5%, over the whole
    height), so that a tone or a pilot 1–3 dB above the data channels stands out: point near
    the top and zoom in. A double-click on the level scale, or Zoom: full reset, shows the
    whole range again. The level zoom stays while stepping or playing the symbols, and is
    reset by an analysis over other bins (another LU), as the channel zoom is.
  * **Symbols on another grid**: a part of the record whose tones lie between the channel
    bins (for example the odd-tone end section of an HF modem, on another frequency grid than
    its data symbols) would leak into every bin and look like noise. Such a symbol (at least
    0.2 bin off the channel grid by its cyclic prefix) is shown on its own grid instead, its FFT
    window placed at its own cyclic prefix (such a section may be timed differently), and a
    yellow note next to the title gives the shift used and its distance from the channels
    (`own grid: shift 0.89 Hz, -16.36 Hz off the channels`). The bin numbers stay; the
    constellations and the matrix still use the channel grid. `sa ofdm channels --symbol K`
    prints the same spectrum. The test is strict, so that a data symbol never switches by
    chance: with a short cyclic prefix or a weak signal some symbols of such a section stay
    on the channel grid (LG = LU/16: about a quarter at 10 dB SNR, half at 6 dB; LG = LU/8:
    about a quarter at 3 dB; any guard interval below about 2 dB).
  * **Constellations and playback**: the absolute box (left) and the relative one,
    v(k)·v*(k−1) (right), show the selected channel's symbols First…Last (by default from
    the current symbol to the last), every Each-th from Start+. First follows the current
    symbol (symbol stepping moves the constellations) until you edit First or press Show;
    "current" makes it follow again. ◀ ▶ step First and Last, "end" sets Last to the last
    symbol; editing Last keeps First following; First never passes Last. Playback runs only
    while the Channels tab is shown (its clock pauses on the other tabs).
    **Show** plays the channel from First to Last at the given speed (symbols per second,
    default 300, about as fast as SA; up to 5000; a session keeps its own speed): the
    points pile up in both boxes, one per shown symbol, and the spectrum, the matrix cursor
    and "symbol k / N" follow. The button becomes **Break**, which stops and
    keeps the points; Show starts again at First. It stops at Last, or starts again with
    **Loop**. Another channel, Each or Start+ during playback starts it again from First.
    With Each 3 and Start+ 0, 1, 2 a scattered pilot that repeats every 3 symbols shows as a
    fixed point in one of the three.
  * **Channel range** (SA's CH_Up / CH_Down), to count the channels by hand: double-click a
    bin of the spectrum for the first line (magenta), then click another bin for the second
    (yellow; the first turns red). The read-outs at the top right give `CH_Up` and `CH_Down`
    (the higher and the lower line, with their frequencies), `CH_Sel` (the number of
    channels from one to the other, both included) and `dFreqs` (the distance in Hz). A new
    double-click starts again. The click still selects the bin under it for the constellation;
    the lowest channel is Home (the double-click no longer selects it). The range follows
    zoom and scrolling, stays while stepping symbols, is saved in sessions and is cleared by
    an analysis with another LU.
  * **Symbol by symbol**: ◀ ▶ next to the Symbol slider, PgUp / PgDn, the wheel over these
    controls or ⌘/Ctrl + wheel over the constellation move exactly one symbol (clamped at the
    first and last); ←/→ do the same while the slider has the keyboard focus. The read-out
    shows `symbol k / N` (numbered from 0) and the time of the symbol's useful part in the
    document; the spectrum, the matrix cursor and (while First follows the current symbol)
    the constellations follow.
  * **Keys** (the pointer over the tab): ←/→ select the previous / next channel (the red
    cursor), Home/End the lowest / highest one. While a control has the keyboard focus (a
    text field, or the Symbol slider focused with Tab) the keys go to that control instead;
    Esc releases the focus. When zoomed in, the view scrolls to keep the selected channel
    visible, however it was selected; a new analysis over the same bins keeps the zoom.
  * **Zoom**: pinch or ⌘/Ctrl + wheel zooms the channels around the pointer, scroll pans
    (never past the first or last bin). The spectrum and the matrix (its channel axis is
    vertical) zoom together. The scroll bar under the channel strip moves the view; the red ✕
    or a double-click on the channel strip shows all channels.
  * **Bin numbers** appear under the channel strip when they fit; zoom in when they are
    hidden.
  * **Matrix channels × symbols**: a click selects the symbol and the channel under the
    pointer. **Drag left or right** over the matrix to set First and Last of the
    constellations at once (the symbols where you press and where you release, in either
    order; a band with `First f  Last l` shows the range while you drag; releasing past the
    right edge gives the last shown symbol; a press that moves less than 6 points sideways, even a long one, is a click). ⌥/Alt + wheel or ⌥/Alt + pinch zooms the
    **symbols** around the pointer (down to 8 symbols), Shift + wheel or a sideways swipe
    pans them; the title shows `symbols a…b` while zoomed. Plain scroll, pinch and
    ⌘/Ctrl + wheel work on the channels as in the spectrum. The red ✕ left of the matrix
    title shows all symbols and channels again.
  * **From the start of the selection**: by default the analysis starts at the start of the
    search (the Survey slider / Find CT). Tick this box in the parameters row to analyse
    from the start of the selection instead, with the LU, LG, LS, timing and virtual shift
    already found (nothing is measured again): the symbol grid is extended backwards and
    symbol 0 is the first whole symbol after the selection start, so a preamble before the
    search start can be stepped through and played. The current symbol, First / Last and the
    symbol zoom keep pointing at the same symbols, and the values and constellations (and a
    rotation found by Sync to pilot / Auto) are the same on the symbols both analyses share.
    The channels themselves are still found on the symbols from the start of the search, so a
    noise lead-in does not change them, except when fewer than 2 of the analysed symbols lie
    from the search start on (a lead-in of 1999 symbols or more fills the 2000-symbol limit):
    then they are found on the symbols from the selection start, lead-in included, and can
    differ. Kept in sessions; screenshot mode:
    `--demod from_selection=1`. `sa ofdm channels` always works from the start of the
    selection.
  * **Auto without pilots: Auto (blind)** (GitHub #35; not in SA). A QAM constellation needs
    the residual offset far better than ADP's (a few thousandths of a Hz over a long First…Last
    range): otherwise it turns slowly over the record (10…45° over 666 symbols, more on the
    upper bins) and the points smear into rings. With pilots or service symbols **Auto**
    corrects from them as before. Without them the button reads **Auto (blind)** and works
    from the data channels themselves: the values raised to the power M of their
    constellation (M = 4 for QAM / QPSK, 2 for BPSK, 8 for 8-PSK and π/4-DQPSK) have a steady
    mean whose common phase and slope over the channels, measured per block of symbols and
    fitted over the record, give the offset and the LS (timing drift), and the rotation sets
    the QAM grid axis-aligned. On a synthetic 16-QAM OFDM at 35 dB SNR the whole-record EVM
    of the absolute constellations goes from −12…−25 dB to about −35 dB (pilot Auto on the same
    signal with pilots: −37 dB). The status line reads `Auto (blind, M = 4): …`. Without
    pilots **Sync to pilot** on a data channel does the same from that channel alone (offset
    only; `Synced (blind, M = 4)`). Nothing is corrected when the data's M-th power is not
    coherent: no identified PSK / QAM, too noisy, or a residual offset beyond what blind Auto
    covers — in practice about ±Br/(18·M) for QPSK / 16-QAM and ±Br/(28·M) for 64-QAM,
    less with a timing drift (66.7 Bd 16-QAM ≈ ±0.9 Hz; ADP's offset is far better): run
    Find CT / ADP again or correct the offset coarsely first. When the virtual shift is not
    the reference's (ADP's, or a typed one) and blind Auto finds no lock or a result beyond
    the alias bound, it analyses again at the reference's shift and tries once more (`Auto
    (blind): no lock from the virtual shift … analysing again from that shift, then Auto`;
    `sa ofdm channels --blind-auto` likewise from ADP's offset). Not from within the blind
    pull-in of the reference (about ±Br/(18·M)): nothing to gain there. When the retry fails
    too, the virtual shift goes back to yours (`… back to the virtual shift …, offset
    unchanged`; the CLI keeps the given offset and reports `retried_at_hz`). At an exact alias the result is
    wrong without a refusal: at Δ = Br/M QPSK and 16-QAM are accepted with a residual of
    about 0 (a lock Br/M off), and at Δ = Br/8 a QPSK signal is classed π/4-DQPSK with
    M = 8. These ambiguities are fundamental; ADP's offset normally rules them out, so run
    Find CT / ADP first. For
    a model-B signal LS is not corrected blind (the known 2π·K·b turn per symbol absorbs a
    timing drift). With frequency-selective two-path propagation and a differential Doppler f_d between the paths (echo ≥ about 0.35 of the main path), blind Auto can lock on a line f_d/M off and leave an offset error of f_d/M; the pilot Auto does not have this problem.
  * **Point style** (right-click either constellation box; not in SA, GitHub #46): **Density
    (as SA)** — the default, brighter where more points fall — or **Dots**, **Crosses**,
    **Circles**, **Squares** drawn one by one, with **Point size** 1…5 px and **Connect
    consecutive points** (a faint line through the points in symbol order, useful with a short
    First…Last range or during Show). The choice applies to both boxes and is kept in sessions.
  * **Equalised** (check box next to Each / Start+; not in SA): the absolute box shows every
    value divided by a running gain of its channel — the phase from the pilot track, or
    without pilots from the data channels' M-th power per block (the blind track), then
    decision-directed on the identified constellation (16- or 64-QAM, whichever fits; QPSK,
    BPSK, 8-PSK; a pilot on one point) over ±10 symbols — and rotated so that a QAM grid is
    axis-aligned. Fading and a slow wander of the phase no longer smear the constellation (a
    synthetic 16-QAM with 0.35…1.65 amplitude fading and ±1 rad of phase wander: EVM −10 dB
    plain, −30 dB equalised). The box title reads `Absolute (equalised)`; both boxes show the
    EVM of the selected channel over First…Last in the shown mode (against the nearest
    points; the plain box with one best rotation and scale over the range). The relative box
    is unchanged (it is meant for differential PSK; a QAM has no clean relative lattice, in SA
    neither). Kept in sessions; screenshot mode `--demod equalised=1`. `sa ofdm channels
    --equalised` prints the EVM of the data channels (static and equalised) and, with
    `--bin`, the equalised points; `--blind-auto` applies the blind correction (with the same
    alias bound as `--auto`) and prints the EVM before and after.
    With **scattered pilots** the Equalised box also uses them as a channel estimate (O-43):
    the pilot values of every pilot carrier, averaged over a few symbols (the averaging chosen
    by how well each pilot value is predicted from its neighbours), are interpolated over the
    symbols and over the bins, and the data values divided by the estimate before the running
    gain; whichever input leaves the smaller decision error on the even symbols is kept. This follows fading that
    is faster than the ±10-symbol gain (a synthetic two-path channel with a 0.6 Hz differential
    Doppler: equalised EVM −12.4 dB without the estimate, −20.7 dB with it). The scattered
    pilots' values are left out of the Equalised box and of the EVM (they are not data; show
    them with Each / Start+ in the plain box). `sa ofdm channels --equalised` then prints
    `Equalised with the scattered pilots' channel estimate (O-43): pilot values averaged over
    ±h symbols, leave-one-out error …` (JSON `pilot_channel`). On a noisy record the estimate
    cannot clean the constellation: on the HF modem record of GitHub #34 the CP noise test
    reads about 2 dB SNR per channel (median), so its QPSK constellation stays a cloud (EVM
    about −4 dB against QPSK) with or without the pilots.

**Frequency offset sign.** The offset of ADP and of the channel analysis is where the channels
are: `+2.50 Hz` means every channel sits 2.50 Hz above its nominal place on the grid (the
grid is `bin × Shift`, Shift = SR / LU at the measured, fractional LU). The shift that puts the
channels back on the grid (SA's **Shift Frequency**, the `--shift-out` document) is the
opposite, `−2.50 Hz`. `sa ofdm adp` prints both (`Sign:` line).

**A whole burst.** ADP can be run on a whole transmission, preamble included: when the first
symbols of the V fragment hold no triangle (silence, a preamble tone, single-carrier or partial
symbols) or a clearly weaker one than later symbols (a fading stretch: Am lower by 0.15 or more),
the CT recheck, Am and the stability test use the best of 8 windows spread over the fragment (`CT recheck on the symbols from … s`); Br and the offset still come from the whole
fragment.

**Channels and pilots.** The channel count follows the level of the bins: when the channels
stand clear of the empty bins (≥ 9 dB between the two groups, the channels within a few dB of each other), every bin of
that block is a channel even where the CP-based noise test fails (multipath fills the CP with
the previous symbol); the floor is the noise of the empty bins. A short run of bins apart from the block and 10 dB
or more under the channels' median level (a noise peak or a spur in the empty band) is not a
channel. Pilots are found even when the
offset drifts during the record (ionospheric Doppler): a **fixed pilot** is a carrier whose
value is the same from symbol to symbol; **scattered pilots** are carriers that carry a constant
value only every p-th symbol (p = 2…8, each carrier at its own phase of the cycle, e.g. three
interleaved sets of carriers taking turns, p = 3). `sa ofdm channels` prints both (`pilots:
fixed on bin 81; scattered on 36 carriers, cycle 3 symbols` and a `Scattered pilots:` line
with the sets; JSON `pilots`, `scattered`). The scattered pilots' **pattern** (O-43) is
described as SA analysts read it off the matrix: the pilots of one symbol every D bins, moving
by d bins from one symbol to the next, cycle p = D / gcd(D, d), and their level against the
data of the same carriers — `Scattered pilot pattern: every 6 bins, shift +2 bins per symbol,
cycle 3 symbols (pilot carriers every 2 bins; symbol 0 from bin 9), 36 carriers (bins 9…79),
pilots +0.0 dB re. the data` (JSON `scattered.lattice` {`carrier_step`, `spacing`, `shift`,
`first_bin`}, `scattered.boost_db`; the Channels tab shows the same line under its header).
Carriers of the pattern between the first and the last found that missed the test on their
own (a faded or noisy carrier) are added when the pattern's phase is their most coherent one. When no carrier passes on its own — a noisy record,
or pilot carriers whose data symbols are partly coherent, as on the HF modem record of
GitHub #34 — a **pooled search** tries every lattice (cycle 2…8, pilot carriers every 1…16
bins, every phase step and start) and scores the coherence of its pilot symbols against its
other symbols over all its carriers at once; the best lattice is taken only when it stands out
far beyond chance (`found by the pooled lattice search`). A carrier of that lattice that is
coherent in every phase of the cycle and from symbol to symbol (the top tone of that modem) is
a fixed pilot. With pilots, the phase of every symbol is tracked
from them (common phase, a phase slope over the bins for a timing drift, and with dense pilots
the phase of each carrier from its neighbouring pilot carriers), and the modulation is judged
on the tracked values as well: when most channels of the dominant class were judged on the
tracked values (a 4-point constellation that stands still only against the pilots), it is
reported as `QPSK (coherent, against the pilots)`. The pilots also give the offset over time:
`Offset by the pilots: mean; over the record min…max (blocks of about 1 s)` (JSON
`pilot_track`), which shows a drifting offset — a preamble tone measures the offset at the
start of the burst only. Blocks without coherent pilots (the preamble, a deep fade) are left
out. When ADP could not tell how many whole bins the channels sit off the grid (the rotation
per symbol is then unknown), the mean is set to the ADP offset (`set to the ADP offset`) and
only the spread over the record is measured; with scattered pilots alone the line is then
omitted. When the fixed pilot and the pilot track give different offsets (a drifting offset, a
faded or band-edge pilot) by more than their combined uncertainty (k = 2), ADP warns (`the fixed
pilot and the pilot track differ by …`), keeps the one the CP value supports (else the fixed
pilot) and widens the uncertainty to cover both (also when they agree). The fixed pilot's offset is corrected for the
small timing drift left by the Br estimate (a phase slope over the bins growing from symbol to
symbol), and that correction's own error is part of its uncertainty. With scattered pilots
alone and the channels off the grid, the rotation per symbol is recovered from the pilots and
the data (an odd cycle p; QPSK-like or π/4-DQPSK data; left unknown when ambiguous), so the pilot tracking and a coherent QPSK still work. Scattered pilots need at least 24 pilot symbols per carrier (a short selection of a
few seconds may not show them).

Pseudo-OFDM (multi-tone signals such as MT63) is analysed with `sa ofdm pseudo`; it prints
a quality figure (the comb contrast) and says `WEAK / IMPLAUSIBLE`, with the reasons, when
the "comb" is noise, a line spectrum without a keying rate, or N does not fit. `sa ofdm adp`
/ `ofdm channels` without `--lu` / `--lg` (and without OFDM parameters in the file) run Find
CT first and use its best candidate. All heavy work runs in background jobs.

### Multitone grid

**Tools ▸ Multitone grid** (not in SA) analyses parallel on/off-keyed tones on an orthogonal
grid: in every symbol of length T some of the grid positions f₀ + m/T carry a tone and the
others are silent — OFDM without a cyclic prefix, several tones on at once (AOF assumes one
tone per symbol, pseudo-OFDM gaps between the tones, Find CT a cyclic prefix). It works on
the V × H selection of the active document (without H markers the occupied band is found),
real or I/Q, in a background job (■ Stop cancels). It is available from any signal window
(sonogram, WaveForm, ACF) and from the VMW window's **More ▾ › Multitone grid…**.
Non-finite samples (NaN, ±Inf) are analysed as 0 and counted in a warning.

* **T min / T max**: the symbol lengths searched (default 2…200 ms). ▶ Start runs again.
  The fitted T never leaves this range; a T at its edge is reported with the range (the
  true T may lie outside: widen it). Fewer than 8 symbols of T give no grid.
* The result lines: the verdict; T (ms and samples), Br, the grid spacing (= 1/T) and the grid
  offset; N (positions ever on), the active band and the number of symbols; tones per symbol
  (min / median / max, `constant K-of-N` when 95 % of the symbols have the same count);
  the on/off contrast, the boundary gain (how much better whole symbols fit than frames half a
  symbol off) and the ambiguous cells (within 3 dB of their threshold); warnings.
* **The activation matrix**: symbols to the right, grid positions upwards (on yellow, off
  dark; **Levels** shows the level of every cell instead). Hover shows the symbol, its time,
  the tone frequency and the level; a click sets the symbol / tone cursor; the wheel pans,
  pinch or ⌘ + wheel zooms the symbols, ✕ shows all.
* At the right: the **tones-per-symbol** histogram and the **tone histogram** (how often each
  grid frequency is on, as AOF's histogram for one tone per symbol).
* **Export CSV...**: the matrix (on/off or levels) or the tone histogram (formatted in a
  background job, then the file dialog; grid frequencies in the header to 0.001 Hz).

How T is found: the frame of exactly one symbol has all its energy on the FFT bins of
length T, so the per-symbol spectrum is as concentrated (few strong bins, deep nulls) as it
can be. Every window length from T min to T max is scored on the band mixed down and
decimated; the best lengths get a fit with whole symbols, then T, the symbol start and the
grid offset are refined below one sample (Br within about 1e-4 on 200 clean symbols; the
grid offset within 0.5 % of the spacing).
A window of 2T, 3T … also shows a grid (finer, with the tones on every 2nd, 3rd … bin);
the program checks the submultiples and reports **the shortest T that explains the data**
(frames of exactly one symbol are two-level: tones and floor, nothing in between). One
ambiguity remains: tones only on every 2nd position with each symbol sent twice looks like
T/2; the result warns when the symbols repeat in pairs.

The verdict: **grid** (confident from 0.6), **one tone per symbol** (MFSK: use AOF), **all
tones on** (phase/amplitude-keyed carriers such as CP-OFDM, OFDM without a CP or MT-63: use
Find CT or pseudo-OFDM; found from how steady the power of every grid position stays over
exactly framed symbols, with T = the symbol length; for a CP-OFDM the carrier spacing is
1/LU, not 1/T), **steady tones** (no symbol keying), **no grid** (noise) or **silence**. A tone
more than 14 dB under the symbol's strongest is off (the count of such cells is shown; many
of them on a fading HF channel: a warning), and a position on far more rarely than
the typical one (images near 0 Hz, sidelobes) is not counted. Look-alikes: a DBPSK
pseudo-OFDM whose carrier spacing equals its symbol rate (half-sine symbol window) *is*, to
this tool, on/off-keyed tones on the grid half a spacing off its carriers — it gives a
confident grid with offset ≈ 0.5 of the spacing and a very high boundary gain, and the
result then warns "may be a pseudo-OFDM with spacing = Br" (open pseudo-OFDM for the
carriers). Steady tones on at most 3 positions get the hint "single carrier: use X^N /
PhasePlane". `sa multitone` prints the same
(see the CLI reference); the generator's **Parallel multitone (on/off grid)** kind makes test
signals.

## Auto-classifier

**Tools ▸ Classify** in the app, or `sa classify FILE` (K-1…K-5), gives one quick
report on a selection: what kind of signal it probably is, with the main parameters, so you
know which module to open next. It is a first look, not a verdict: the confidence says how
far to trust it, and every class lists the evidence behind it.

**In the app.** Tools ▸ Classify runs on the active window's V × H selection (without
markers, the automatic choice below) in the background; the job shows its progress and can be
stopped like the others. The **Classify** window shows the class and its confidence, the
parameters, the segment and band analysed ("chosen automatically" when they were), the
evidence, the alternatives (click one to see its evidence), and the tools not run and the
timings (collapsed). **Apply to document** writes the measured Br, carrier, n-Ary and shift
(tone spacing, or the OFDM subcarrier spacing) into the document's parameters, which
PhasePlane, the demodulators and OFDM then use; it is one Undo step, values that were not
measured are left alone, and a guess (0.45 or less) or "unknown" asks before writing. Undo puts
back only the fields Apply changed; a field another tool wrote since (ADP's "Set as Br", Find
CT) stays, and the status bar says so.
**Show as markers** sets the V / H markers to what was analysed; **Copy** copies the same text
report as `sa classify`.

```sh
sa classify rec.wav                         # automatic segment and band
sa classify rec.wav --t 10:40 --f 1500:2300 # your V and H markers
sa classify rec.wav --json                  # everything, with the feature vector
```

**Selection.** Without `--t` / `--f` the classifier picks the band of the strongest signal
(the occupied band in the averaged spectrum; a narrow signal inside the noise of a receiver's
passband is found by a second look inside it) and the most active stretch of at most 30 s
(`--max-segment`), skipping silence and a steady-tone lead-in. It prints what it chose. Your
markers always win (a `--t` longer than `--max-segment` is cut to its most active stretch,
with a note, and shown as `(auto)`; a `--t` that is empty or lies past the end of the file is
an error); with two signals in the band, give the band of the one you want.

**Report.** The top line is the most probable class and its confidence, e.g.
`Class: PSK-8 (0.82)`. Then the parameters: occupied bandwidth (−3 dB, −10 dB, 99 %), the band
edges, Br (with ADP's confidence), the carrier or the tones (count, spacing, shift, h), n-Ary,
the OFDM numerology (N, Δf, symbol rate, LU / LG), the PRF or the chirp rate. Then every class
with some support, best first, with the evidence (which tool said what), the tools that were
not run and why, and the time each stage took.

| Class | What it rests on |
|---|---|
| Noise / no signal | nothing above the noise floor and no tool found any structure |
| CW / carrier | one line holds most of the power (with a slow fading's sidebands, QSB, counted in the line) |
| Analog (AM, SSB / voice-like) | no clock, line, tones or CP; the level varies like speech, or a carrier with mirror-symmetric sidebands (also weak ones just above the floor: a lightly modulated AM) |
| Analog FM (fax-like) | AOF's frequency track repeats with the lines of an image (facsimile 60–240 lines per minute, SSTV) and ADP finds no keying clock; the parameters give the extreme frequencies (black / white) and their centre |
| FSK-2, MFSK | AOF finds 2 (or ≥ 3, on a grid) tones; ADP finds a clock; the envelope is constant |
| MSK/GMSK | X^N's line pair without a centre line (or two tones with h ≈ ½), constant envelope |
| PSK | X^N suggests the n-Ary (BPSK, QPSK, PSK-8…) on the centre of the band and ADP's Br agrees; an X² (or X⁴) line that holds little of the power and is flanked by a frame comb (a serial-tone modem's sync and probes) is no BPSK: the classifier then demodulates a few windows through PhasePlane's blind equalizer, drops the frame positions that repeat and measures the order of the data on the symbols ("QPSK", "PSK-8"; without a clear order only the lower bound "PSK (n-Ary >= 4)", a guess), with the Br from X^N's own clock sidelines when ADP locked on a frame-comb line and the STANAG 4285 probe named in the evidence when it is found; "MSK/OQPSK-like" when the line pair comes with a varying envelope; "π/4-DQPSK" from the X⁴ line pair Br/8 off the centre when the steep edges (or sinc nulls) of the band put the carrier there — confident only from steep edges measured at two heights that agree and a single-path envelope, else a guess that also names the QPSK-through-an-echo reading (with a multipath-like envelope a QPSK guess with the carrier on the line, the π/4 reading in the evidence); without them it stays a QPSK guess (a QPSK through a tilted channel looks the same) |
| QAM | X^N's QAM hint (weak X⁴ line, confirmed by the equalized constellation) |
| CP-OFDM | Find CT finds a reliable correlation triangle; ADP for OFDM gives N, Δf, Br |
| Parallel multitone | a confident multitone grid (N, Br, spacing from it), a plausible pseudo-OFDM comb, or several steady lines with a varying envelope |
| Pulsed / radar | ADP's pulse-train PRF, short pulses with a low duty, or linear frequency sweeps (chirps) |
| Noise-like / spread | a flat band with a Gaussian envelope, no lines, no clock, no CP |
| Unknown | the best class has a confidence below 0.3: weak or contradictory evidence (shown with 0.3–0.45, never more) |

**How it decides.** It is a set of written rules, not a trained model. Cheap features come
first: the averaged spectrum (noise floor, in-band SNR, active band, flatness, lines) and the
analytic signal of the band (envelope kurtosis of short blocks, so fading does not count: 1 for a constant envelope, 2 for noise or
OFDM; on/off duty; level spread; sweeps of the frequency centroid). The heavy tools run only
where they are relevant: ADP always; X^N `--auto` for a single-carrier hump; AOF for a
near-constant envelope; Find CT and ADP for OFDM for a wide, Gaussian-like band without
lines; pseudo-OFDM and the multitone grid for a comb. Each class gets a support from its defining evidence; classes
that rest on the absence of structure (noise-like, analog) never get much. A strong rival
lowers the confidence (less when the two are related, as FSK-2 and MSK).

**Confidence.** As for ADP, a wrong answer should stay at or below 0.45: a class without its
specific confirmation is capped there. The confirmations are: for PSK / QAM, ADP's clock
agrees with the X^N Br, the carrier is not a tooth of an FM comb off the centre of the band
(0.09·Br or more off, sidelines as strong as the line and a constant envelope: an MFSK tone, C4FM;
the offset alone, as with multipath, is no evidence; a π/4 rotation puts X⁴'s line Br/8 off the
centre with one strong sideline) and not on a tone of an MFSK grid at
least 0.9 Br apart whose tones share the blocks; for FSK-2 / MFSK, AOF's tones come with an ADP clock (MFSK tones on a
regular grid; when X^N also sees a PSK line, the spacing must be a multiple of Br/2, or the FSK
clean — AOF good in 90 % of the blocks and a constant envelope, as C4FM; the hump and shoulders
of a near-constant-envelope PSK such as π/4-DQPSK look like tones; a tone at the carrier that dominates
the AOF blocks, where a rect-pulse PSK dwells between its phase steps, is never
confirmed (FSK tones share the blocks); two tones must explain the
−3 dB width, else AOF missed the outer tones of an MFSK); for MSK, a confident ADP clock at
X^N's line pair Br (or Br/2, not 2·Br) with a constant envelope, no dominant AOF tone at the carrier and, when AOF resolves two
tones, not more than 0.65 Br apart (or the shift is
Br/2: h within 0.1 of ½ with an ADP clock other than Envelope (MFSK or Square), 0.05 with an
Envelope clock, again with no dominant tone at the carrier and the −3 dB width explained);
MSK/OQPSK-like needs the pair with ADP's Br and a clearly varying envelope at
10 dB or more; for CP-OFDM, ADP for OFDM rates the
triangle reliable; for multitone, a confident multitone grid with two or more tones per symbol and a varying envelope (one tone at a time is an MFSK, also through an echo), or ADP clocks the comb's keying on the envelope (≥ 0.5); for pulsed,
an ADP PRF with gating in the envelope, or linear sweeps; for CW, X^N's "only a tone" or one
line with nearly all the power and a steady envelope (a slow fading, QSB, does not count:
the envelope is also measured against its own 0.1 s average; a keying does count), and no
mirror-symmetric sidebands above the floor (a lightly modulated AM is no CW); for analog, AM
sidebands mirrored about the carrier on at least 0.5 s (an AM whose carrier fades to the floor
in 3 % or more of the short blocks stays a guess: a deep fade looks like keying); for analog
FM, the frequency track repeating with its line period (autocorrelation 0.7 or more; a
repetition shorter than 0.2 s, such as an RTTY idling on one character, does not count)
without a keying clock; for a PSK under a frame comb, a clear order measured on its equalized
symbols; for noise, an in-band SNR below 1 dB. Noise-like never gets more than 0.45. Below
0.3 the answer is "unknown", listed with at least 0.3 so that no class after it shows more
(and at most 0.45). Treat 0.3–0.5 as a hint to
check with the module itself. Scrambled voice, mixed signals and very short or weak
fragments are the usual reasons for a low confidence. Known limits: an MSK on which ADP locks
at twice the bit rate reads as FSK-2 with h ≈ ¼ (half of ADP's Br is not used); a rect-pulse
OQPSK with a constant envelope may read as MSK/GMSK; at an SNR of a few dB, an MFSK or C4FM whose
outer tones AOF misses stays a capped guess, and so does a C4FM at about 5 samples per
symbol (24 kHz: AOF cannot resolve its tones; it reads as an MFSK-4 guess from the X⁴ lines);
an MFSK-4 whose tones AOF cannot resolve may read as a BPSK guess; a rect BPSK through an echo
half a symbol late whose carrier phase is turned by about a quarter cycle is, on the air, a
rect OQPSK with unequal arms and may read as a confident MSK/GMSK at 6–10 samples per symbol
(its X² pair, its spectrum's nulls and its constant envelope are an MSK's); the multitone
grid's confidence falls at a high SNR (an N 4 grid at 100 Bd and 40 dB may stay a guess).

## Signal generator

**File ▸ Generate signal...** (⇧⌘N) opens the generator dialog; **File ▸ Demo...** opens
ready-made 20 s, 8000 Hz test signals. The dialog has the same settings as `sa gen` (every
control is a CLI flag, and the equivalent command is shown in the dialog):

* PSK-N and QAM-16/32/64 with rectangular, RRC (α) or Gaussian (B·T) pulses, plus OQPSK,
  multipath and Doppler; π/4-DQPSK;
* MSK / GMSK (B·T), FSK / MFSK-N (shift, levels), GFSK (h, B·T), C4FM;
* OFDM with a cyclic prefix (N channels, spacing Fd/LU, Br = Fd/(LU+LG), pilots, service
  symbols, offset), with the presets `windrm`, `mil39`, `cis12`, `drm` and `test2`;
  pseudo-OFDM; parallel multitone (N tones on the 1/T grid, K of them on per symbol, fixed
  or random A…B, rect or smoothed keying);
* tones and noise; any signal with added tones and white Gaussian noise at a given SNR (the
  full-band SNR, not Es/N0).

Generation runs as a background job; the result records `op = generate` with its parameters.

## Saving, sessions and undo

### Save As

Right-click the sonogram → **Save as ▸ WaveFile / DataFile** (⇧⌘S): WAV float32 / PCM16, RAW
float32 / int16, or SigMF; I/Q as stereo WAV, interleaved RAW or `cf32_le` SigMF.

* **Real output of an I/Q document** (E-6). For a complex (I/Q) document — the ISD
  corrector's output, an I/Q recording or anything derived from one — the dialog has an
  **Output** choice: **I/Q (stereo / interleaved)** (the default: stereo WAV L = I, R = Q,
  interleaved RAW, `cf32_le` SigMF) or **Real**, a standard mono file that most external
  demodulators expect. Real moves the I/Q up by **Shift** (a component at f Hz is at
  f + Shift in the file), resamples it to the **Sample rate** (a typed value or one of
  8000 … 48000 Hz from **Common**; polyphase, the time base kept) and takes the real part, with
  the same amplitude: y[n] = Re(x[n]·e^{j2π·Shift·n/Fs}). The defaults (**Defaults** puts them
  back): Shift is the carrier the signal had in its real source when the document knows it —
  the ISD corrector's carrier when it ran on a real signal, also through a Copy / Filter /
  Resample of its output or after the file is reopened (not for an I/Q input, nor when the
  band would then fold over 0 Hz) — else the value that puts the occupied band (99 % of the
  power, measured when Real is first chosen) at a quarter of the sample rate, rounded to
  10 Hz; the sample rate is the document's, raised to the lowest common
  rate that holds the shifted band. The dialog shows the occupied band and where it lands,
  and warns when it would fold over 0 Hz or over the Nyquist frequency (aliasing). **Scale**:
  **Peak** normalizes the peak to −1 dBFS (or another level) or **Keep level**; 16-bit output
  never clips (a kept level above full scale is lowered to it). Everything outside the band
  that the real file can hold is filtered out (≥ 90 dB), never folded into the file. The
  conversion holds several full-length copies of the signal in memory (about 3.5 GB for an
  hour of I/Q at 48 kHz). The file's metadata records the conversion
  (`op = save_real` with the shift, rates, scale and gain; the carrier moves by the shift) and
  says it is not I/Q, so it reopens as a real document. `sa op copy FILE --iq --real` does the
  same on the command line. Real documents save as before.

* **Frequency traces (Hz)** — the phase detector's output and its Copy / LPF — hold values in
  Hz, which an integer format would clip to ±1. For such a document PCM16 and int16 are
  disabled (the tooltip says why); save it as float32 WAV / RAW or SigMF.

* **SigMF** writes `<name>.sigmf-meta` + `<name>.sigmf-data` (`cf32_le` for I/Q, `rf32_le` for
  real; `core:version` 1.2.0, `core:recorder` "Signals Analyzer"). The document's metadata
  goes into the `sa:meta` key of the `sa` extension namespace. For a document made from a
  SigMF recording, the RF centre frequency (`captures[0] core:frequency`) follows the operations: kept by Copy, the filters, Remove rectangle, Limiter, Derivative, Resample, LPF / HPF; moved by Shift, Shift band down, Shift & resample and I/Q → Real (an RF component stays at its RF); dropped by the inversions, Correction of BR and the detectors. Neither file may be a file of an open recording.

* A fractional sample rate is kept exactly: WAV files get an extra `saSR` chunk (read back by
  this program; the header holds the rounded rate), RAW files a `<file>.json` sidecar that the
  explorer's Use options is prefilled from.
* **The document's metadata is kept**: WAV files get an `saOP` chunk (JSON: the operation, Br /
  carrier / n-Ary with their sources, demodulation hints), RAW files a `"meta"` entry in the
  sidecar. Reopening restores the parameters, and a reopened ISD output opens PhasePlane with
  clock sync and RRC off.
* Saving over a source file is refused.

### Sessions

**File ▸ Save Session...** (⌥⌘S) and **Open Session...** (⌥⌘O) store and restore a
`.sasession` file (JSON, no samples): the sources (absolute path, how they were opened, and a
fingerprint), the operation graph with its parameters, the markers, the window layout and the
session's Br / Sc. Opening a session re-runs the operation chain in the background (cancellable,
with progress); missing sources are reported in a dialog. `sa session info` / `sa session
replay` do the same on the command line.

### Undo and redo

**Tools ▸ Undo** (⌘Z) / **Redo** (⇧⌘Z) cover the operation graph (new windows, reopen), closing
windows (one or a branch), moving the V/H markers (also the H markers of a WF window) and the sonogram settings (SizeFFT, Shear,
WinF, Image and so on). Br, Sc, the carrier and n-Ary are not undone: they are written by the
program (measurements, ADP) and tied to the session-wide Br / Sc.

## Export

* **Images**: **File ▸ Export image...** (⇧⌘E) or the window title menu saves the content of
  a window as PNG or single-page PDF.
* **Tables**: the **Export CSV...** buttons write result tables (Measurement of Freq, ADP,
  Spectrum peaks, AOF, Count freqs, OFDM Find CT and Channels) as CSV: RFC 4180 with LF line
  ends, UTF-8 without BOM, a dot as the decimal separator, ±∞ as `inf` / `-inf`. `sa ...
  --format csv` writes exactly the same bytes.
* **Bit streams**: from PhasePlane, the FSK/MFSK demodulators and the bit viewer (0/1, bytes,
  HEX with `x`, or code-map symbols).

## Keyboard shortcuts

**Help ▸ Keyboard Shortcuts** (⌘/) lists all of them. Shortcuts do not fire while a text field
has focus or a modal dialog is open.

| Shortcut | Command | Shortcut | Command |
|---|---|---|---|
| ⌘O | Open file... | ⌘= | 1. Zoom to markers |
| ⇧⌘N | Generate signal... | ⌘- | 2. Zoom: step back |
| ⌥⌘O / ⌥⌘S | Open / Save Session... | ⌘0 | 3. Zoom: full reset |
| ⇧⌘S | Save as WaveFile... | Space | 6 / 7. Play / Stop |
| ⇧⌘E | Export image... | ⌘F | 8. Filter |
| ⌘W / ⌥⌘W | Close window / CloseAllWindows | ⇧⌘X | 13. Harmonics |
| ⌘\` / ⇧⌘\` | Next / previous window | ⌘P | 14. PhasePlane |
| ⇧⌘M | Maximize / Restore | ⇧⌘A | 15. ACF |
| ⌘Z / ⇧⌘Z | Undo / Redo | ⇧⌘O | OFDM |
| ⌘I | Info overlay | ⇧⌘P | 17. Phase detector |
| ⌘L | ALC | ⌘D | 20. Shift band down |
| ⌘/ | Keyboard Shortcuts | ⇧⌘C | 22. Copy V fragment |
| ⌘Q | Exit | ⌘R | 23. Resample |
| F1 or ? | Help on this window | ⇧⌘R | Shift & resample to H band |
| | | ⇧⌘D | Remove DC offset |

SA's own keys stay inside their windows: Enter sets Br, Space stops a demonstration, ←/→
move the OFDM marker, and on the OFDM Channels tab ←/→ and Home/End select channels and
PgUp/PgDn step one symbol.

## Help and tours

### User Guide

**Help ▸ User Guide...** shows this guide in a window: the contents on the left (every
section), the chapter on the right, and a **Search** field that keeps only the sections
containing all the words typed and highlights them. Links between sections work; **◀ Back**
returns to the section shown before. The guide is built into the program, so it always
matches the version you run.

**Context help**: **F1** (or **?**) opens the guide at the section about the topmost window,
and every module window has **Help on this window** in the popup menu of its title bar
(sonogram, WaveForm, PhasePlane, Harmonics, FSK dem, OFDM, AOF, Spectrum, Open file, Signal
Generator...).

### Tours

SA's **Demo** menu replayed clips that drove the interface. **Help ▸ Tours** runs guided tours
instead, on a test signal the tour generates when it starts (written to the temporary folder;
no files are needed):

| Tour | What it shows |
|---|---|
| First steps | Open the generated file, read the sonogram, V and H markers, the Info overlay, zoom |
| PSK/QAM analysis | Envelope and ADP for Br, X^4 for the carrier, PhasePlane and Start, the ISD corrector on a multipath QAM-16 |
| FSK/MFSK analysis | Copy, Shift band down, Resample, ADP, the phase detector, WF Sum and Count freqs, the MFSK demodulator |
| OFDM with a cyclic prefix | Find CT, the triangle with the largest Am, ADP, List of K, Channels |

Every step shows a callout next to the control it is about and highlights it. Do the step in
the window yourself (the tour notices it and shows **Done**), or press **Do it for me**: the
tour sets the markers, presses the toolbar function, opens the module or presses Start for
you. **Next**, **Back**, **Skip** and **Exit** move through the tour; **Esc** ends it. The
windows stay open when the tour ends, so you can continue from there. While the pointer is
over the callout, the keyboard shortcuts (Space too) do not reach the application.

### Show tooltips

**Help ▸ Show tooltips** switches the hover tooltips of the whole program on or off: the
explanations that appear when the pointer rests on a menu item, a toolbar button or a control
of any window. It is **off** by default; tick it to get the tooltips back. The choice is
remembered between runs. It does not hide the read-outs: the values under the pointer
(cursor time and frequency, marker values, the bit under the pointer in Bits, the cell of
the multitone matrix, the equalizer tap, the FSK level display's symbol and value, the Open
file preview's frequency and time) and the figures shown only on hover (the PhasePlane
status bar's Br / MER / EVM / locks, the FSK dem's progress-bar figures, the file details on
the main status bar's path). Nor does it hide the tour callouts, context menus or drop-down
lists.

## Screenshot mode

For visual checks and documentation the app can render a window, save a PNG and exit:

```sh
signals-analyzer --screenshot out.png --size 1400x900 [options] files...
```

| Option | Meaning |
|---|---|
| `--size WxH` | Window size in logical points |
| `--iq`, `--raw cf32 --sr 48000`, `--data-start`, `--prescale` | How to read the files |
| `--fft`, `--hop`, `--win`, `--beta`, `--palette`, `--image`, `--top`, `--alc`, `--hres`, `--no-interp`, `--waveform` | Sonogram settings (`--top` in SA's dB, 0 = silence; `--palette` is also Options ▸ Default palette ▸ Sonogram for this run: sa, gray, viridis, inferno, green, sa-red, sa-violet, bipolar) |
| `--vmw-palette NAME\|auto` | Options ▸ Default palette ▸ VMW for this run (not remembered) |
| `--view-time A:B`, `--view-freq LO:HI` | Initial zoom |
| `--select-time A:B`, `--select-freq LO:HI` | V and H markers |
| `--op NAME --op-arg KEY=VALUE` | Apply an operation to the first file (with the `--select-*` markers) |
| `--derived-select-time`, `--derived-select-freq` | Markers on the `--op` result |
| `--open WINDOW` | spectrum, wf, acf, ccf, phaseplane, harmonics, wfhist, aof, fsk2, mfsk, vmw, bits, ofdm, multitone (alias mt) |
| `--measure freq\|adp` | Run a measurement |
| `--demod KEY=VALUE` | Settings of the opened window, e.g. `fc=1800`, `br=1200`, `n=4`, `display=eye`, `relative=1`, `isd=am`; OFDM `tab=findct\|adp\|calck\|channels`, `auto=findct\|adp\|channels` (see `signals-analyzer --help`) |
| `--show WHAT` | Also show `popup`, `presets`, `open` (the explorer), `generator`, `history`, `busy` (the busy indicator with two sample operations and a finish notice), `info` (Signal info), `metadata` (Signal info with Metadata expanded), `info-overlay` (Options ▸ Info by default On for this run: the Info overlay in every window), `shortcuts`, `help` (the User Guide) or a menu (`menu-file`, `menu-tools`, `menu-help-tours`..., `menu-options-palette`: Options ▸ Default palette) |
| `--help-section SLUG` | The section of `--show help`: its anchor, e.g. `phaseplane` or `ofdm-analysis` |
| `--tour NAME --tour-step N` | Start a tour (`first-steps`, `psk`, `fsk`, `ofdm`) and show step N; the steps before it are done with "Do it for me" |
| `--generate "SA GEN ARGS"` | Open a generated signal, e.g. `--generate "psk --order 4 --baud 1200 --freq 1800"` |
| `--export-window FILE` | Also export the topmost window as PNG or PDF |
| `--session FILE` | Open a saved session |
| `--layout cascade\|tile\|tile-h\|tile-v\|minimize` | Arrange the windows with the Windows menu command once the files are open |
| `--new-windows maximized\|cascaded` | How new windows open (Options ▸ New windows) |
| `--theme light\|dark` | Theme for this run instead of Options ▸ Theme |
| `--bright-icons` | Options ▸ Bright icons on for this run |
| `--timeout S` | Timeout in seconds (default 30) |

`--open` and `--measure` act on the `--op` result (with the `--derived-select-*` markers) or,
without `--op`, on the file.

The program waits until the files are loaded and the visible sonogram tiles are computed (or
the timeout expires), saves the PNG in physical pixels and quits. Stereo files load channel L,
or I/Q with `--iq`. The explorer is never shown in screenshot mode unless `--show open` is
given. A file that fails to open is shot at once with the error. A watchdog thread exits the
process 15 s after the timeout if no frame could be rendered, so it never hangs.

Exit codes: 0 = saved, 1 = the PNG could not be written, 3 = no frame was rendered.

Example (the main window with an Info overlay on a generated QPSK signal):

```sh
sa gen qpsk --freq 1800 --baud 600 --dur 10 --snr 25 -o qpsk.wav
signals-analyzer --screenshot shot.png --size 1400x900 --show info-overlay \
    --select-time 2:6 --select-freq 1400:2200 qpsk.wav
```

## Known limitations

* **HRes** uses SA's unsharp mask on SA's levels of the displayed (max-pooled) column instead of SA's colour indices after its gamma table; with more than 4096 displayed bins (deep frequency zoom at a large SizeFFT) the column is processed in bands of 2048 bins, each rescaled to its own maximum.
* **PLL Quick / Hard at high Br with an unknown carrier** search widely during the
  acquisition window (16 384 symbols, 6.8 s at 2400 Bd) with the AFC off: on a record that
  cannot lock (heavy ISI, a MER of 2…3 dB) the carrier can wander up to the carrier range,
  then it goes back to the start carrier and is held near it. Without the AFC, Hard does not follow a carrier step of a
  clean 8-PSK at Es/N0 12–14 dB (+30 Hz). When the carrier is known, enter **Range, Hz**
  (about twice the uncertainty of the carrier; a pull-in within half the range is free): the
  loop is then held near the carrier from the first symbol.
* **PLL bandwidths** scale with Br (`B_n·T`), SA's are fixed per sample: Quick and Hard are
  capped at 50 and 100 Hz once locked, but at 2400 Bd Quick is still wider than SA's Quick and its
  tracked carrier swings by several Hz even when locked (Medium about ±1.5 Hz). Use Medium
  for carrier readings.
* **Double-click** in a plot hides that window's markers (a second one brings them back)
  instead of SA's "combine markers".
* The WF window has no time scale, so dragging on a scale (both markers at once) is only in the
  sonogram, Harmonics and Spectrum windows.
* **PhasePlane AFC**: with about 5 Hz/s carrier drift plus a large carrier error, PSK-8/16 can
  rarely (4 of 72 runs) lock exactly Br/M off with both lamps green; see the `phaseplane`
  module documentation.
* **GMSK/MSK/GFSK helper** (`fsk-params`) handles binary FSK only (a rectangular-pulse signal
  with 3 or more levels is an error). Below about 20 dB Es/N0 the label says "low confidence".
  GMSK B·T 0.2 at 20 dB without LPF reads about 0.165 (−18 %).
* **Count freqs** at 10 dB in-band SNR with 128 or more lines can still pick a wrong grid
  without an "Ambiguous" flag (2 of 108 cases in the test matrix); at 15 dB and above, none.
* **AOF**: the frequencies of the extreme tones are biased by up to about 2 Hz with very short
  blocks (L ≈ ⅓ symbol); the spacing stays within ±1 Hz.
* **Phase detector LPF**: the default is 1.5·Br for MFSK and Br for n-Ary 2 (Gaussian) instead
  of SA's ≈ 0.6·Br. The lower cut-off leaves inter-symbol interference on MFSK with large level
  jumps and gains nothing for FSK-2 with integrate-and-dump decisions (measured, see
  `sa_analysis::fsk::AUTO_LPF_BR_FACTOR`).
