# `sa` command-line reference

`sa` is the command-line companion of the desktop application. It uses the same analysis
code as the app (the same operations, measurements, demodulators and OFDM module), so a
result from the CLI matches the result from the corresponding window. It never modifies its
input files, and it refuses to write an output over an input.

Every subcommand has `--help` with the full list of options:

```sh
sa --help
sa demod --help
```

The examples below build on each other: run them in order in an empty directory and every
command has its input. All input signals are synthetic and made with `sa gen`.

## Contents

* [Common options](#common-options)
* [Files: info, preview, raw I/Q](#files-info-preview-raw-iq)
* [Generator](#generator)
* [Sonogram](#sonogram)
* [Operations](#operations)
* [Measurements: Br and carrier](#measurements-br-and-carrier)
* [PSK/QAM: Harmonics, PhasePlane, ISD](#pskqam-harmonics-phaseplane-isd)
* [FSK/MFSK](#fskmfsk)
* [Bit streams](#bit-streams)
* [OFDM](#ofdm)
* [Multitone grid](#multitone-grid)
* [Auto-classifier](#auto-classifier)
* [Batch](#batch)
* [CSV and JSON output](#csv-and-json-output)
* [Sessions](#sessions)

## Common options

| Option | Meaning |
|---|---|
| `--t A:B` | V markers: the time interval in seconds |
| `--f LO:HI` | H markers: the frequency band in Hz |
| `--channel N` | WAV channel to load (0 = L) |
| `--iq` | Load a stereo WAV as I/Q (RAW: interleaved I/Q) |
| `--no-iq` | Load a stereo WAV as plain channels even if the file says it holds I/Q (Signals Analyzer metadata, or an SDR recorder's `auxi` chunk, which make it I/Q by default) |
| `--raw` | Read the file as headerless samples (SA's "Use options"); implied by `--type` and by a raw extension |
| `--type T` | RAW sample type: `u8 i8 i16 u16 i24 i32 u32 f32 f64`, or the I/Q types `cf32 cf64 cs16 cs8 cu8` (imply `--iq`) |
| `--raw-sr HZ` | RAW sample rate (default: from the file name or the sidecar, else 8000) |
| `--endian little\|big` | RAW byte order |
| `--data-start BYTES`, `--prescale X` | SA's Data start and pre-scaler |
| `--raw-channels N`, `--raw-channel K` | Multi-channel RAW data: number of channels, channel to load |
| `--recording K` | SigMF archive (`.sigmf`): the recording to read, 1-based (default 1) |
| `--start S`, `--duration S` | `sa info`, `sa sonogram`, `sa op`: read only this segment, in seconds (without `--duration`: to the end of the file, at most 600 MB of decoded samples, with a note). Without either option the whole file is read, whatever its size; there is no 300 MB limit and no segment dialog in the CLI |
| `--json` | Print the result as JSON (most analysis commands) |
| `--format text\|json\|csv` | Output format of the result tables (see [CSV and JSON output](#csv-and-json-output)) |

Raw files are recognised by their extension (`.cf32 .cs16 .cs8 .cu8 .raw .iq .bin .dat .pcm
.sigmf-data`). The format and the sample rate are taken from a Save As sidecar
(`<file>.json`) or from SDR file-name hints (`_48000SPS`, `2.4Msps`, `_10845000HZ`,
`_14485kHz`, gqrx names) unless given explicitly. A file with another extension is read as
data without options only if a sidecar or its name gives the format (the sample type and the
rate). Any other file without a RIFF header, and a WAV with a damaged header, is **not a sound
file** (SA's "Please set/use options."): the command fails (exit code 1) with

```text
opening dump.txt: not a sound file: give the format with --type TYPE (u8, i16, f32, cf32,
cs16…) and --raw-sr HZ, and if needed --data-start BYTES, --raw-channels N, --endian (Use
options); --raw reads it with the defaults (i16, 8000 Hz)
```

Any of the RAW options above (`--type`, `--raw-sr`, `--raw`, `--data-start`, `--endian`,
`--iq`…) counts as the format given, and the file opens with it. `sa preview` still shows
such a file with a guess, labelled `Not a sound file … preview guess`.

## Files: info, preview, raw I/Q, SigMF

```sh
sa gen qpsk --freq 1800 --baud 600 --dur 10 --amp 0.3 --add-tone 3000:0.1 --snr 25 -o q.wav
sa info q.wav                     # format, chunks, duration, peak / RMS per channel
sa preview q.wav -o p.png         # the explorer's quick preview (bounded, strided read)
```

Bytes after the last valid chunk (junk a recorder appended after `data`) are summarized as
`N unknown/trailing chunks (X bytes, ignored)` after the chunk list.

`sa preview` reads at most `--budget-mb` of the file (multi-GB recordings preview at once)
and prints the detected format, the envelope peak and the strongest line; `-o` writes the
quick sonogram as a PNG.

Raw I/Q recordings:

```sh
sa gen qpsk --complex --sr 48000 --freq 5000 --baud 2400 --dur 2 --format raw-i16 -o rec.cs16
sa info rec.cs16 --type i16 --iq --raw-sr 48000
sa gen qpsk --complex --sr 48000 --freq 5000 --baud 2400 --dur 2 --format raw-f32 -o rec_48000SPS.cf32
sa info rec_48000SPS.cf32         # rate from the file name (and the sidecar written by gen)
```

A file name such as `SDRuno_20251021_071515Z_14485kHz.wav_10845000HZ_48000SPS.cf32` gives
the sample rate (48000) and the centre frequency (the last frequency token, 10845000 Hz); a
`kHz` / `MHz` token is never taken as the sample rate.

SigMF recordings are read by their metadata — every command accepts the `.sigmf-meta`, the
`.sigmf-data` (when its `.sigmf-meta` is next to it) or a `.sigmf` archive:

```sh
sa gen qpsk --complex --sr 48000 --freq 5000 --baud 2400 --dur 2 --format sigmf -o rec.sigmf-meta
sa info rec.sigmf-data            # datatype, rate, centre frequency, date, annotations, extension keys
sa sonogram rec.sigmf-meta -o s.png
sa info set.sigmf --recording 2   # the second recording of an archive
sa info multi.sigmf-meta --channel 1   # channel 2 of a multi-channel recording (0-based)
```

`sa info` of a SigMF file lists the annotations and, for each with both frequency edges, its band
relative to the centre, the width and a sanity check: the mean power in the band against the mean
power of the neighbouring bands of the same width (`in-band +10.0 dB vs outside`, from an averaged
spectrum of the annotated time span of channel 1, at most its first 2^20 samples; at most 50
annotations). The application draws the annotations on the sonogram and the Spectrum
(`signals-analyzer --no-annotations` hides them).

All SigMF datatypes are read (`cf64 cf32 ci32 ci16 ci8 cu32 cu16 cu8` and the real `r…`
types, `_le` / `_be`); integers are scaled to ±1, unsigned types are offset binary. Invalid
metadata (no `core:datatype` or `core:sample_rate`, an unknown datatype, a data size that is
not a whole number of samples) stops with a message saying what is wrong. Data options
(`--type`, `--raw`…) read a `.sigmf-data` as plain RAW instead.

## Aaronia `.aid`

Aaronia RTSA / Spectran `.aid` I/Q recordings are read natively by every command that takes
a file (detected by the block header, not the extension). **The format is unofficial**: the
layout was reverse-engineered, `sa info` prints "Recorder: Aaronia .aid (reverse-engineered
layout)".

```sh
sa info 2020.01.02-03.04.05-AA.BB.CC.DD.EE.FF-1_part0000_0.00s.aid   # rate, centre, gaps, part 1 of 3, statistics
sa info rec_part0000_0.00s.aid --join-parts   # parts 0000, 0001, … as one signal (while contiguous)
sa info rec_part0000_0.00s.aid --raw-sr 10240000   # the rate is derived, not stored: override it
sa preview rec_part0001_0.03s.aid -o p.png
sa sonogram rec_part0000_0.00s.aid --join-parts --fft 4096 -o s.png
```

* Samples: 24-bit I/Q, full scale ±1.0 (as 24-bit WAV); 1011 complex samples per block.
* Centre frequency from the header. Sample rate: derived from the header timer (whole file,
  then snapped to the coarsest 1 MHz / 100 kHz / 10 kHz / 1 kHz value within
  `max(100 ppm, 2 µs / span)`); `--raw-sr` wins. A file with fewer than two blocks is read at
  10 MHz and says "assumed".
* Gaps: a block counter / sample counter jump of up to 10 000 blocks is filled with zeros;
  `info` prints `N gaps` and the first positions. Larger jumps, a repeated or backwards
  counter, or more than 10 000 invalid blocks in a row stop decoding with a note. A partial
  last block is ignored.
* Parts: the start time (local time, zone unknown), part number and offset come from the
  file name; `info` checks that the neighbouring parts continue without a gap (timer of the
  next part = last timer + one block) and names the gap in µs if not. `--join-parts` joins
  the contiguous following parts and stops, saying why, at the first that does not continue.
* `--raw` / `--type` read the file as plain data (i32 I/Q, headers included).

## Generator

`sa gen KIND` writes a test signal (the app's **File ▸ Generate signal...** dialog has the
same settings). Kinds: `tone noise psk qam bpsk qpsk psk8 qam16 pi4-dqpsk msk gmsk fsk c4fm
gfsk ofdm pseudo-ofdm multitone`. Useful options: `--sr`, `--freq`, `--baud`, `--dur`, `--snr` (full-band
SNR, not Es/N0), `--amp`, `--complex`, `--order`, `--pulse rect|rrc|gauss` with `--alpha` /
`--bt`, `--shift`, `--levels`, `--h`, `--multipath`, `--oqpsk`, `--doppler`, `--add-tone
FREQ:AMP`, `--seed`, `--format pcm16|f32|raw-f32|raw-i16|sigmf`. OFDM: `--preset
windrm|mil39|cis12|drm|test2` with overrides (`--channels`, `--lu`, `--lg`, `--fd`,
`--first-bin`, `--modulation`, `--pilots`, `--pilot-boost`, `--sync-every`, `--offset`,
`--at-fd`).

```sh
sa gen bpsk --sr 8000 --freq 1800 --baud 300 --dur 5 --snr 20 -o bpsk.wav
sa gen qam16 --pulse rrc --freq 1800 --baud 1200 --dur 8 --snr 25 --multipath -o mp.wav
sa gen c4fm --sr 48000 --freq 12000 --dur 3 -o c4fm.wav
sa gen gfsk --h 0.65 --bt 0.5 --freq 1500 --baud 500 --dur 3 -o gfsk.wav
sa gen ofdm --preset windrm --sr 8000 --dur 20 --snr 25 --format f32 -o w.wav
```

## Sonogram

```sh
sa sonogram q.wav -o q.png --fft 1024 --hop 256 --win kaiser --image 50 --palette sa
```

Windows: `kaiser` (with `--beta`), `hann`, `hamming`, `blackman`, `blackman-harris`,
`flattop`, `triangular`, `rect`. Palettes: `sa`, `gray`, `viridis`, `inferno`, `green`, `sa-red`, `sa-violet`. Levels are on SA's
scale `20·log10(|X|/N + 1)` (0 dB = silence, ≈ 96 dB = 16-bit range; `--scale dbfs` for 0 dBFS =
full-scale tone). Top and the range (`--image`) are automatic, as in the app's colour control,
unless `--top DB` / `--image DB` are given. `--hres` applies SA's HRes (sharpening along
frequency). `--scale psd` shows the power spectral density in dB/Hz (one-sided for real input,
two-sided for I/Q; the noise floor does not move with `--fft` / `--win`; `--top` is then in
dB/Hz and the automatic levels use the plain rule). `--avg K` (1, 2, 4, 8) averages K FFT
blocks per column with 50 % overlap (Welch; the report prints the span, e.g.
`Avg 4 = 2560 samples = 320.0 ms`).

```sh
sa sonogram weak.wav --scale psd --avg 4 -o weak.png   # dB/Hz, less speckle
```

Without `--hop` the Shear is automatic: about 1024 columns over the record (at most
`--max-width`), between SizeFFT/8 and SizeFFT (the report prints `hop N auto`); `--hop N`
fixes it. Before, the default hop was SizeFFT: scripts that need the old picture of a short
record pass `--hop <fft>` (e.g. `--hop 1024`). `--f LO:HI` draws only the rows of that band (a vertical zoom; the report gives the
bins and their frequency range). `-o /dev/null` prints the report without writing a PNG.

```sh
sa sonogram rec.wav --f 1000:2500 -o zoom.png     # rows 1000…2500 Hz only
```

## Operations

`sa op NAME FILE -o OUT` applies one of the app's operations and writes the result (with the
operation recorded in the file's metadata). `--format wav-f32|wav-pcm16|raw-f32|raw-i16|sigmf`
chooses the output (a frequency trace in Hz, such as `phase-detector` output, is refused in
`wav-pcm16` / `raw-i16`: use a float format): `sigmf` writes `OUT.sigmf-meta` + `OUT.sigmf-data` (`cf32_le` / `rf32_le`,
SigMF 1.2.0, the operation in the `sa:meta` extension key; for a SigMF source, the RF centre frequency (`captures[0] core:frequency`) follows the operations: kept by Copy, the filters, Remove rectangle, Limiter, Derivative, Resample, LPF / HPF / RRC; moved by Shift, Shift band down, Shift & resample and I/Q → Real (an RF component stays at its RF); dropped by the inversions, Correction of BR and the detectors). Operations: `filter`, `remove_band`,
`remove_rect`, `shift_down`, `shift_down_inv`, `invert`, `iq_to_real`, `limiter`,
`derivative`, `copy`, `resample`, `shift`; `envelope`, `mfsk_clock`, `acf`, `ccf`,
`correct_br`, `shift_resample`, `lowpass` / `highpass` (`--param fc=...`, `--param cycles=...`),
`rrc` (the WaveForm RRC filter: zero-phase root-raised-cosine matched filter, `--param br=...`
(default: the document's Br), `--param alpha=...` (0.05…1, default 0.5)),
`phase_detector`, `isd_correct`, `double_half_wave` (alias `dhw`), `remove_dc` (alias `dc`).
Dashes and underscores are
interchangeable. Further parameters are given as `--param KEY=VALUE` or as bare `KEY=VALUE`
arguments.

`--t A:B` (V markers) is honoured by every operation: the detectors, ACF / CCF, Copy and
Remove rectangle use the fragment themselves, and the operations of the whole record
(filter, remove_band, shift, shift_down, resample, invert, limiter…) run on the fragment cut
first — the result starts at A and the `Op:` record has `"time": [a, b]` (samples). `copy`
without `--t` copies the whole record. `-o /dev/null` (`NUL` on Windows) computes and reports
without writing a file.

`acf` / `ccf` with `--peaks N` also print the N strongest peaks: lag (samples, ms), the
refined lag (parabola through three samples, as the app's ACF peak list), 1/lag and the
level. ACF peaks start beyond the zero-lag lobe; CCF lags are counted from the fragment's
start (signed: a repetition before or after it), its match with itself is left out:

```sh
sa op envelope rec.wav --f 300:3300 -o env.wav
sa op acf env.wav --param max_lag=0.3 --peaks 5 -o /dev/null   # frame period = 1st lag
sa op ccf rec.wav --t 1.0:1.2 --peaks 4 -o /dev/null           # where the fragment repeats
```

```sh
sa op filter q.wav --f 1500:2100 -o filtered.wav
sa op resample q.wav --sr 8061.58 -o r.wav          # fractional SR, kept in the saSR chunk
sa op envelope q.wav --f 1200:2400 -o env.wav
sa op correct-br q.wav --param measured=2373 --param nominal=2400 -o c.wav
```

`shift --hz DF` shifts the spectrum, `shift_down` / `shift_down_inv` move the H band down to
just above 0 Hz. `shift_resample` makes the H band fill the whole axis: real input → real
at SR = 2·⌈Δf⌉ with the band at 0…Δf, I/Q → I/Q at SR = ⌈Δf⌉ with the lower marker at −SR/2:

```sh
sa op shift-resample q.wav --f 1500:2100 -o band.wav      # real, 1200 Hz, band 0…600 Hz
```

`--real` (E-6, the app's Save As **Real**) writes an I/Q result as a standard real (mono)
file: moved up by `--real-shift HZ` (a component at f is at f + shift), resampled to
`--real-sr HZ` and scaled by `--real-scale peak|keep` (`peak`: the peak at `--real-peak DBFS`,
default −1; `keep`: the level as it is, lowered to full scale for `wav-pcm16` / `raw-i16` if it
would clip; `--real-peak` with `keep` is an error). Everything outside the band the real file
can hold is filtered out, never folded in; memory: several full-length copies (about 3.5 GB
for an hour of I/Q at 48 kHz). Defaults: the shift is the carrier of the source signal when
the file knows it (ISD corrector output of a real signal; not for an I/Q input or when the
band would fold over 0 Hz), else the occupied band centred at a quarter of the output rate; the
rate is the document's, raised to a common rate (8000…48000 Hz) if the shifted band does not
fit. A band that would fold over 0 Hz or the Nyquist frequency is reported as `Warning:`. The
metadata records `op = save_real` and says the file is not I/Q; a real result is written as it
is:

```sh
sa op isd-correct mp.wav -o eq.wav mode=am br=1200 carrier=1800 constellation=qam16
sa op copy eq.wav --iq --real --real-sr 8000 -o eq_real.wav   # shift 1800 (from the ISD)
sa op copy iq.wav --iq --real --real-shift 1500 --format wav-pcm16 -o real.wav
```

`dc` (Remove DC offset) subtracts the exact mean of the whole record (a compensated `f64`
sum; I and Q separately with `--iq`). Only 0 Hz changes. The removed offset is printed in the
`Op:` line as `"dc": [mean]` or `"dc": [I, Q]`:

```sh
sa op dc rec.wav -o rec_nodc.wav
sa op dc iq.wav --iq -o iq_nodc.wav
```

## Measurements: Br and carrier

`sa measure freq|adp|spectrum FILE`:

```sh
sa measure adp q.wav --f 1200:2400                  # Br from both clock detectors
sa measure adp q.wav --f 1200:2400 --t 1:9 --json
sa measure freq env.wav --f 580:620                 # clock line of the envelope -> Br
sa measure spectrum env.wav --fft 65536 --avg max --peaks 5 --csv s.csv
```

`measure spectrum` options: `--fft` (up to 1048576), `--zero-pad`, `--win`, `--overlap`,
`--avg mean|max`, `--peaks N`, `--rank prominence|level`, `--csv FILE` (the whole spectrum as
`freq_hz,level_db`). The peak list skips DC of a real signal (below 2 Hz, at least 4 bins; an I/Q signal keeps its 0 Hz line, the centre carrier or LO leakage) and the Nyquist
edge, lists a weaker peak only when the spectrum dips at least 3 dB between it and a stronger
one (no sub-peaks of one line) and, with `--rank level`, only peaks with a positive
prominence. The report also gives the occupied bandwidth of the band (`--f`, else the whole
spectrum): −3 dB and −10 dB (the outermost bins within x dB of the strongest) and the 99 %
power bandwidth, with their edges (JSON `occupied_bandwidth`).
`measure adp` takes `--br-range LO:HI` to limit the candidates.

## PSK/QAM: Harmonics, PhasePlane, ISD

```sh
sa harmonics q.wav --auto --f 1000:2600             # X^N: n-Ary, Fc, Br from the sidelines
sa demod psk q.wav --fc 1800 --br 600 --n-ary 4 --bits b.txt --bits-format hex --differential
sa demod qam mp.wav --fc 1800 --br 1200 --qam 16 --isd mode=am
```

`sa harmonics` also takes `--n N` (a single power) and `--q-carrier HZ` (the app's Harmonics
window "(q)" signal).

`sa demod psk|qam` options: `--fc`, `--br`, `--n-ary` (1 = carrier PLL off), `--qam
16|32|64`, `--rrc ALPHA|off`, `--pll slow|medium|fast|hard`, `--no-clock`, `--clock-phase`,
`--phase` (exact phase tune, degrees), `--offset off|on|auto` (OQPSK), `--no-afc`,
`--carrier-range HZ` (the AFC and the PLL stay within ±HZ of `--fc`; 0 = auto: 0.9·Br/M, at least 0.1·Br, at most Br/4; QAM as M = 4), `--pi4-dqpsk`,
`--differential`, `--swap-iq`, `--bits FILE` with `--bits-format bin|bytes|hex|symbols`.
At high Br the carrier loop of `--pll fast` narrows to at most 50 Hz once it has locked (or
after 16384 symbols without a lock, back at the start carrier); `--pll hard` is at most 100 Hz.
With `--carrier-range HZ` > 0 (the carrier is known) the wide acquisition is skipped: the
capped loop runs from the first symbol and, unlocked and more than half the range off, drifts
back towards `--fc` (AFC on, PSK): enter about twice the uncertainty of the carrier (a pull-in within half the range is free).
`--f LO:HI` filters the band first (Filter, on the `--t` fragment only) — the same as `sa op
filter` followed by `sa demod`:

```sh
sa demod psk rec.wav --t 2:22 --f 1797:1897 --fc 1847.4 --br 100 --n-ary 2
```

When the symbols look like noise (wrong Fc / Br / band, or not this modulation) — no carrier
lock and the decision-free (M2M4) signal power not significantly above zero (4 standard
deviations of its value on noise, σ = 2/√n for n symbols: with 1000 symbols an S/N of about
0 dB at the strobes is enough, with 150 about 6 dB), or at its −10 dB floor — the result is
reported as `no constellation found` with the decision-directed value, not as a measured MER (JSON
`stats.mer_floor`, `stats.mer_dd_db`).

`--isd KEY=VALUE` runs the ISD corrector first and then demodulates the corrected signal (the
PhasePlane's Auto ×N, then Start with Corr-ON). Keys: `mode=am|xn|both` (default `xn`),
`degree=N` (4), `steps=N` (5), `blocks=N` (30), `taps=N` (21), `improved=0|1` (1: the
decision-directed stage, which the app always uses; SA's `(B)` checkbox is a display option of
the app), `training=N` symbols (20000), `start=SEC` (the training span starts there, seconds
from the start of the file; default the start of `--t`), `track=MU` (0.05; 0 … 0.5: the step
with which the corrected signal follows a changing channel from the trained taps, a normalized
constant-modulus update at every symbol, decision-directed for BPSK; QAM is not tracked; 0
keeps the trained taps unchanged). On an HF record the channel changes within seconds: train on
a short good stretch (as the app does on its upper graph's window, e.g. `--t 205:207` or
`start=205 training=4600`) and let the tracking follow the channel over the rest.

`--eq` switches on the PhasePlane's adaptive equalizer (not in SA; `--eq-taps N`, odd 3…63,
default 11; `--eq-mu X`, default 0.02): blind CMA, then decision-directed LMS. `--probe s4285`
trains it on the STANAG 4285 sync and probes (PSK n-Ary 8), `--probe FILE` on a probe
`{"symbols": [[re, im], null, …]}` (points of the unit-power constellation, `null` unknown;
a file more than 3 dB off unit power is scaled with a warning, one without power refused); `--learn-probe A:B` takes the
decided symbols of A:B seconds of a first demodulation as the probe (one clean probe, 32…256
symbols; those that do not repeat in its other occurrences become unknown, and a selection
found nowhere else gives a warning) and demodulates
again trained on it, `--save-probe
FILE` writes it for `--probe FILE`. Where the probe is found the taps are trained on its known
symbols (the 45° / 90° ambiguity of the decisions taken from the correlation's phase),
decision-directed between the probes; the output adds `Probe …: N hits (M trained), MER on
the probe x dB`, or `warning: Probe … not found: blind equalizer (CMA → LMS)` (the run is then
exactly the blind one). JSON: `equalizer.probe`, `learned_probe`.

```sh
sa demod psk s4285.wav --fc 1800 --br 2400 --n-ary 8 --rrc 0.35 --eq --probe s4285
sa demod qam m.wav --fc 1800 --br 2400 --qam 32 --eq --learn-probe 12.40:12.44 --save-probe p.json
sa demod qam m.wav --fc 1800 --br 2400 --qam 32 --eq --probe p.json --t 0:60
```

`sa pp-quality` prints the PhasePlane quality curve (P-44): every block of the selection (`--t`,
default the whole file; about 300 blocks of at least 256 symbols, or `--block-symbols N`) is
demodulated on its own with the same options as `sa demod psk|qam` (`--fc`, `--br`, `--n-ary`,
`--qam`, `--pi4-dqpsk`, `--rrc`, `--pll` — default `fast`, as the window —, `--no-clock`,
`--clock-phase`, `--offset`, `--no-afc`) after a lead-in (512 symbols with `--pll fast`, 1024
medium, 2048 slow, starting after a silence; the loops shift gear from fast to the given speed
over it), and its relative S/N
(the P-20 value, MER in dB; −10 dB = no constellation) is printed as `time_s,end_s,snr_db,
carrier_locked,floor` rows, followed by the longest good segment (blocks whose median of five is within `--drop-db`,
default 3 dB, of the typical level of the best part, short dips bridged). `--json` gives the
same as JSON. A `--t` that holds no sample of the file (past its end) is an error, as for
`sa demod`.

```sh
sa pp-quality rec.wav --fc 1800 --br 1000 --n-ary 2              # where is the record good?
sa demod psk rec.wav --fc 1800 --br 1000 --n-ary 2 --t 0.0:6.0   # demodulate that segment
```

The corrector can also write its output as a new file. The output is I/Q at 8 samples per
symbol (its rate is 8 × the symbol rate the clock loop measured) and already re-timed, so
demodulate it with clock sync and RRC off. The output follows the channel as `--isd` does
(`track=MU`, 0 … 0.5, default 0.05; `track=0` keeps the trained taps). The step is stored with
the operation; an operation stored before the tracking existed (no `track`) replays with the
trained taps, as it was made. `start=SEC` (or `start_sample=N`) and `training=N` symbols set
the training span as the app's corrector does on its upper graph's window: a document saved
from the app records them (`isd.start` in samples, `isd.training`), so
`start_sample=… training=…` reproduces it exactly:

```sh
sa op isd-correct mp.wav -o eq.wav mode=am br=1200 carrier=1800 constellation=qam16
sa demod qam eq.wav --iq --fc 0 --br 1200 --rrc off --no-clock
```

## FSK/MFSK

A typical MFSK chain: copy the fragment, move the band down, resample, measure Br, run the
phase detector, count the frequencies and demodulate.

```sh
sa gen fsk --sr 24000 --freq 9000 --levels 8 --shift 100 --baud 100 --dur 12 --snr 20 -o m.wav
sa op copy m.wav --t 1:11 -o c1.wav
sa op shift_down c1.wav --f 8500:9500 -o c2.wav
sa op resample c2.wav --sr 4000 -o c3.wav
sa measure adp c3.wav --f 0:1200
sa op phase-detector c3.wav --f 0:1200 br=100 -o pd.wav   # output in Hz, LPF 1.5·Br
sa count-freqs pd.wav --lo 200 --hi 900                   # grid size N and Δf
sa demod mfsk pd.wav --levels 8 --lo 200 --hi 900 --bits b8.txt --bits-format symbols
```

The phase detector switches on its automatic LPF when Br is known (`br=`, or the file's
metadata): Gaussian, −6 dB at 1.5·Br for MFSK, at Br for n-Ary 2. `fc=...` sets the cut-off,
`lpf=off` disables it.

FSK-2 (`--threshold`, `--invert`, `--differential` are optional):

```sh
sa gen fsk --sr 8000 --freq 1800 --levels 2 --shift 300 --baud 100 --dur 10 --snr 20 -o f2.wav
sa op phase-detector f2.wav --f 1550:2050 br=100 -o pd2.wav
sa demod fsk2 pd2.wav --lo 1650 --hi 1950
sa demod fsk2 pd2.wav --lo 1650 --hi 1950 --threshold 1800 --invert --differential --bits f2bits.txt
```

C4FM with the APCO-25 bit map, and the double half-wave detector (`--rectify`: decisions on
the folded levels |x − centre|):

```sh
sa op phase-detector c4fm.wav --f 9000:15000 br=4800 -o c4fm_pd.wav
sa demod mfsk c4fm_pd.wav --levels 4 --lo 10200 --hi 13800 --map apco25 --bits d.txt
sa demod fsk2 c4fm_pd.wav --rectify --rect-centre 12000 --lo 600 --hi 1800
```

Count freqs snaps each marker to the nearest line of the histogram within 25 % of that
line's spacing (a weak extreme channel outside the strong lines counts too; a marker within
the line's own half width is always on it, and needle-thin peaks — the flat runs of a
declicked detector — neither limit the snap nor count as channels) and prints the
snapped values (`markers snapped to the lines: …`; JSON `markers` and `markers_given`). A
marker with no line near it is an error that names the marker, its value and the nearest
line; a histogram without distinct lines (a noisy discriminator output) says so. Peaks
weaker than 10 % of the median line are not lines (only weak lines between channels). When
the only occupied channels are split pairs at both ends (`0, 1, N−2, N−1`) it warns
`looks like FSK-2 with split tones (shift X Hz)` (JSON `split_fsk2_shift`, else null).
Two levels (FSK-2) are no grid of 4…400: the report gives the levels and the shift instead
of an error (3 lines stay the error "fewer than 4 frequencies") (`Count freqs: 2 levels only (no grid of 4…400): FSK-2`, `levels … / … Hz`,
`shift … Hz`; JSON `ok: true`, `few_levels`, `levels`, exit 0).

`sa demod fsk2|mfsk --f LO:HI` on a recording runs the phase detector of the band first
(its LPF from `--br`); `--lo` / `--hi` are then in Hz:

```sh
sa demod fsk2 f2.wav --f 1550:2050 --br 100 --lo 1650 --hi 1950
```

AOF (approximation by one frequency): points, the tones and their spacing, the recommended
block length. `--block` and `--step` set L and S in samples, `--hist` prints the histogram.
The quality threshold of the histogram is adaptive: 0.8, relaxed to 0.7, 0.6, 0.5 while fewer
than a quarter of the blocks reach it (wide-band MFSK, blocks near the symbol length); the
`Quality:` line (JSON `min_quality`, `auto_quality`, `quality`) shows the value used.
`--min-quality Q` sets a fixed threshold:

```sh
sa aof f2.wav --f 1400:2200 --t 0.5:4.5
sa aof f2.wav --f 1400:2200 --t 0.5:4.5 --block 11 --step 3 --hist --json
sa aof f2.wav --f 1400:2200 --min-quality 0.9            # fixed threshold
```

`count-freqs --from-aof` does AOF and Count freqs in one step on the recording (real or
I/Q): AOF in the `--f` band, the phase detector on the same band and fragment (`--t`), and
Count freqs of its output with AOF's extreme tones as the markers (snapped to the lines). The
report has AOF's tones, spacing and grid, the phase detector's LPF and the Count freqs grid
N and Δf. Br (`--br`, else the file's) sets AOF's block (⅓ symbol) and the LPF; without it
the LPF follows an upper bound of Br from AOF's minimum element, printed as `Br ≤ … Bd`.
The default 2 ms block limits that bound, so when the element is shorter than 3 blocks AOF
is rerun once with a block of ⅓ the element; the rerun is used only when it is not
block-limited itself. `--json` gives the bound as `phase_detector.lpf_br_upper_bound` and
the block as `lpf_br_block` (`phase_detector.br` is the given Br, else null). The phase
detector gets AOF's N-ary only when the AOF grid has exactly as many channels as tones.
When AOF finds exactly 2 tones the report is `FSK-2, shift X Hz: no grid to count` (exit 0;
`--json`: `{ok: true, aof, fsk2: {tones, shift}, count_freqs: null}`).
`--block` and `--min-quality` are AOF's; `--json` prints
`{ok, aof, phase_detector, count_freqs}`, `--format csv` the grid:

```sh
sa count-freqs m.wav --from-aof --f 8500:9500 --t 1:11 --br 100
sa count-freqs m.wav --from-aof --f 8500:9500 --json
```

GMSK / MSK / GFSK helper: the modulation index h, the shift and B·T from a phase-detector
output (binary FSK only):

```sh
sa gen gmsk --sr 8000 --freq 1500 --baud 500 --bt 0.3 --dur 5 --snr 30 -o gmsk.wav
sa op phase-detector gmsk.wav --f 1000:2000 br=500 -o gmsk_pd.wav
sa fsk-params gmsk_pd.wav --br 500
```

## Bit streams

```sh
sa bits view b.txt --width 120
sa bits view b.txt --width 120 --pattern 0x5575F5 --format hex
sa bits search b.txt --pattern 0x5575F5 --errors 1
```

`bits view` prints the raster with suggested row widths (the fundamentals only; `none` when
no width repeats significantly; a width with a score below 0.3 is marked `weak`, JSON
`weak`) and the period candidates of the viewer's Find period panel: period, % of the best, agreement (% of bits
equal one period later), significance z and `×k of P` for a multiple of a listed period
(JSON `periods[].relative`, `agreement`, `z`, `multiple_of`; `min_period`, `max_period`).
`--min-period` (2) / `--max-period` (default an eighth of the stream, at most 4096; at most
16 384) set the range, `--level` (20 %) the listing threshold, `--candidates` (8) their
number; `--max-period` below `--min-period` is an error. JSON `score` is the correlation of
the rows one period apart above the background of the neighbouring lags (it was the pooled
correlation over the multiples), `z` the significance in units of the correlation noise measured on the stream
(so oversampled or correlated bits do not produce false periods). Before D-30a the default
range was 2…16 384. `--pattern` highlights a sync word. `--show hex|text` prints each row as code groups
in hex or as characters (`--code 5|7|8`, 5 = ITA-2 letters), `--reverse` reverses the bits
inside each group, `--offset N` skips N bits (bit slip).

```sh
sa bits view bits.txt --rows 8                       # async Baudot: 15 (×2 30, ×3 45 …)
sa bits view bits.txt --min-period 5 --max-period 100 --level 50
sa bits view bits.txt --width 15 --show hex --offset 1
```
`bits search` finds a sync word with an error tolerance. The input format (`--format
text|hex|bytes`) is guessed if not given.

```sh
sa bits decode bits.txt                               # ITA-2, 1.5 stop bits (default)
sa bits decode bits.txt --auto                        # rank the setups, decode with the best
sa bits decode bits.txt --code ascii7 --parity even --stop 1 --invert
sa bits decode bits.txt --auto --json                 # text, statistics, characters
```

`bits decode` (D-33) is the asynchronous character decoder of the viewer's Decoder panel:
start bit, `--code ita2|ascii7|ascii8` (5 / 7 / 8 data bits, LSB first; `--msb-first`),
`--parity none|even|odd|mark|space` (ASCII), `--stop 1|1.5|2`, `--invert` (start bit 1), `--differential` (differential decoding of the stream first).
ITA-2 keeps the LTRS / FIGS shift state (`--figures ita2|us`: international or US-TTY
figures; `--unshift-on-space`); CR / LF become line breaks, BELL / WRU print as `<BEL>` /
`<WRU>`, codes without a printable form as `·`. The framer resynchronises on every start-bit
edge. A frame whose stop bit is not mark (framing error) or whose parity is wrong prints as
`�`; the summary line gives characters, errors, % (framing / parity) and the mean gap
measured between back-to-back characters. `--auto` frames the stream as ITA-2, ASCII 7, 7 + 1
and 8 + 1 bits × polarity, ranks by the framing error rate alone, takes the parity from the
bit after the data (below 25 % parity errors, else 8 data bits; mark then one stop bit = 2
stop bits) and 1 / 1.5 / 2 stop bits from the gaps between back-to-back characters (2: gaps
of 1 bit rare; 1.5: gaps of 1 and 2 alternate; order and figures as given), prints
the five best setups with their framing and total errors and decodes with the best (an error
if none frames a character). `--positions` lists
each character's start-bit index, data bits and text instead of the text. JSON: `setup`,
`params`, `characters`, `errors`, `framing_errors`, `parity_errors`, `error_rate` (%),
`mean_stop`, `text`, `chars[]` (`start`, `bits`, `value`, `error`, `text_start`, `text_len`
in characters) and with `--auto` `auto.candidates[]` (`setup`, `params`, `frames`, `framing_errors`,
`framing_rate`, `errors`, `error_rate`).

## OFDM

```sh
sa ofdm find-ct w.wav --f 200:2900                  # correlation triangle: LU, LG, LS, Br, K
sa ofdm find-ct w.wav --f 200:2900 --min-br 10 --max-br 250 --symbols 40 --json
sa ofdm adp w.wav --lu 171 --lg 42 --ls 213 --shift-out opt.wav
sa ofdm k-list w.wav --br 37.4957 --shift 46.869 --resample 1 -o fd.wav
sa ofdm channels fd.wav --lu 172 --lg 43 --bin 20 --relative
sa ofdm channels fd.wav --lu 172 --lg 43 --bin 20 --relative --auto
sa ofdm calc --shift 200 --br 120 --n 12
```

* `find-ct`: the 2-D LS/LU search of the correlation triangle, results sorted by Am.
* `adp`: the exact Br, fractional LU, frequency offset, the channel count and whether the
  triangle is positive; `--shift-out` writes the signal shifted to the optimal position.
  LU / LG come from `--lu` / `--lg`, else from the file's OFDM parameters (a file saved after
  ADP), else Find CT runs first on the selection (around `--ls` if given) and its best
  candidate is used and printed (`Find CT (no --lu/--lg given): LU … LG … (Am …)`; below Am
  0.35 flagged as a weak triangle); a triangle with Am < 0.25 (not OFDM, or the wrong band /
  interval) is an error naming the best LU / LG, which `--lu` / `--lg` can still force. The same holds for `channels`.
* `k-list`: the List of K with the Magic K references; `--resample N -o FILE` resamples the
  signal to the Fd of row N (Fd = LS·Br).
* `channels`: the channel analysis at Fd (pilots, model A/B/C, modulation per channel);
  the offset is ADP's unless `--offset` is given. `--auto` corrects the frequency from the
  pilots (or the service symbols), starting from that offset, and prints the correction. The
  rotation is known only modulo Br/N (and the two pilot models differ by Br·frac(K·b)), so
  the alias and pilot model nearest the reference are taken — ADP's offset whenever ADP ran
  (unless `--timing`, `--offset` and `--ls` are all given), else the given `--offset`;
  `--reference offset` makes the given `--offset` the reference also when ADP ran (for an ADP
  offset on a wrong branch: give the right shift) — and a result farther than 3× ADP's
  uncertainty (k = 2; at least 5 % of the spacing; for the given offset 5 % of the spacing)
  from it is refused as an alias and the offset kept (JSON `auto`, with `reference_hz`); from
  a given `--offset` beyond that bound the channels are analysed again at ADP's offset first
  (`restarted_from_hz`). `--blind-auto` uses the same reference and restart. `--sync BIN` is
  the Channels tab's Sync to pilot: a pilot syncs to itself, a data channel to the nearest
  fixed pilot (blind without pilots), with the same reference and bound; a coherent tone
  outside the channels syncs to itself wherever it lies, not guarded (`off_grid`); a bin
  that is not coherent changes nothing (JSON `sync`: `bin`, `synced_bin`, `off_grid`,
  `blind`, `applied`, `offset_suggested_hz`, `reference_hz`, `bound_hz`). `--symbol K` prints the FFT spectrum of symbol K as the Channels tab shows
  it (dB re its strongest bin over the analysed bins; JSON `symbol_spectrum`): a symbol whose
  tones lie at least 0.2 bin off the channel grid (an end section of a modem on another
  frequency grid) is shown on its own grid and timing, the virtual shift and the window
  position its cyclic prefix gives, and the line says so (`on its own grid, shift … Hz (… Hz
  off the channels, CP coherence …, its CP … samples from the analysis timing)`; JSON
  `own_grid` with `offset_hz`, `delta_hz`, `coherence`, `timing_shift`).
* `calc`: the Shift / Br / K calculator.

Pseudo-OFDM (multi-tone signals without a cyclic prefix, such as MT63):

```sh
sa gen pseudo-ofdm --sr 8000 --freq 500 --tones 64 --shift 15.625 --baud 10 --dur 10 --format f32 -o mt63.wav
sa ofdm pseudo mt63.wav --f 300:1700 --min-br 3 --max-br 40
```

`pseudo` prints the spacing dF, Br, the band, the counted tones and N from SA's formula
(rounded; the raw value in brackets, `none` when below 1), and a quality line: the comb
contrast (mean level on the tone grid over the level halfway between, dB; white noise ≈ 0 dB, a keyed tone comb ≳ 3 dB; below 2 dB the comb is weak)
and `plausible pseudo-OFDM` or `WEAK / IMPLAUSIBLE` with the reasons — weak comb (< 2 dB),
fewer than 3 tones, N < 1, Br > 2·dF, no Br from the envelope (only a warning for a VFT-like comb:
≥ 6 dB deep, ≥ 50 Hz spacing, ≤ 32 tones — independently keyed tones have no common clock line,
while a repeated sequence gives many lines close together), N and the counted tones
disagree. JSON: `channels_n`, `contrast_db`, `plausible`, `warnings`.

## Multitone grid

`sa multitone FILE` (T-25): parallel on/off-keyed tones on an orthogonal grid (spacing 1/T,
several tones on per symbol, no cyclic prefix). It prints the verdict, T and Br, the grid
spacing and offset, N (positions ever on) and the active band, the tones per symbol
(min / median / max, a constant K as `K-of-N`, the histogram as rows), the quality (on/off
contrast, boundary gain, ambiguous cells) and the **tone histogram**: one row per grid
frequency with how many symbols it is on in.

```sh
sa gen multitone --sr 11025 --freq 420 --baud 47.115 --tones 66 --active 6:9 --dur 10 --snr 25 --amp 0.1 -o mt.wav
sa multitone mt.wav                          # auto band, T 2…200 ms
sa multitone mt.wav --f 380:3560 --br-min 30 --br-max 80
sa multitone mt.wav --json                   # with tone_freqs / tone_counts / histogram
sa multitone mt.wav --matrix mt.csv          # on/off matrix (1/0), --levels: dB
```

Options: `--t A:B`, `--f LO:HI` (without: the occupied band), `--t-min` / `--t-max` (ms) or
`--br-min` / `--br-max` (Bd), `--max-symbols` (matrix cap, default 20000), `--matrix FILE.csv`
(rows `symbol,time_s,<one column per grid frequency>`), `--levels` (dB relative to the median
on-level instead of 1/0), `--json`, and the usual input options. The generator's
`multitone` kind takes `--tones N`, `--active K` or `A:B` (random per symbol), `--keying
rect|smooth`, `--offset`, `--freq` (first tone) and `--baud` (= the spacing); its `--amp`
(RMS) defaults to 0.1 so that the peaks of several tones at once do not clip a 16-bit file.

Accuracy (synthetic grids, ≥ 200 symbols at 20 dB): Br within 1e-4 relative; the grid offset
within 0.5 % of the spacing (it is the absolute tone frequency modulo the spacing, so
the spacing error times the number of spacings from 0 Hz adds to it). T never leaves the
range searched; a T at its edge is reported with the range.

## Auto-classifier

`sa classify FILE` (K-1…K-4): the most probable signal class with a confidence, a ranked list
of the others with their evidence, and the parameters (occupied bandwidth, Br, carrier or
tones, n-Ary, OFDM N / Δf / symbol rate, PRF). See the user guide, section Auto-classifier.

```sh
sa gen psk --order 8 --sr 11025 --freq 1800 --baud 2400 --pulse rrc --dur 10 --snr 25 -o p8.wav
sa classify p8.wav                       # Class: PSK-8 (…), automatic segment and band
sa classify p8.wav --t 1:9 --f 300:3300  # explicit V / H markers
sa classify p8.wav --json                # the full result with the feature vector
```

Options: `--t A:B`, `--f LO:HI` (default: automatic, the choice is printed), `--max-segment S`
(longest segment analysed, default 30 s; a longer `--t` is cut to its most active stretch and
marked `(auto)`),
`--json`, and the usual input options (`--iq`, `--raw`, `--type`, `--start` / `--duration`…). Exit code 1 only on failure (unreadable file,
fewer than 256 samples, a `--t` that is empty or lies entirely past the end of the file, all
samples non-finite); "Unknown" is a result.

## Batch

`sa batch PATH...` (not in SA) runs one read-only operation over many recordings and prints one
row per file: for folders of WAV, SigMF and `.aid` files. A directory contributes its files
with a known extension (`.wav`, `.sigmf-meta`, `.sigmf`, `.aid`; with a data option such as
`--type cf32` or `--raw` also `.raw .iq .cf32 .cs16 .cs8 .cu8 .bin …`), sorted by path;
`--recursive` (`-r`) descends, `--ext wav,aid` replaces the list. Files named on the command
line are always used. Of a SigMF pair only the `.sigmf-meta` is a row. `._name` files
(macOS) are skipped. Source files are never modified.

```sh
sa batch recordings/                          # table: one line per .wav / .sigmf-meta / .aid
sa batch recordings/ -r --ext wav,aid --format csv -o files.csv
sa batch wefax/ --op classify --format csv -o classes.csv -j 2
sa batch day1.cf32 day2.cf32 --type cf32 --raw-sr 48000 --format json
```

`--op info` (default) reads headers only, never the samples, so multi-GB files are cheap.
Columns: `file, format, kind (real|complex), channels` (WAV only; empty for other formats)`,
sample_rate_hz, centre_hz` (empty if unknown)`,
samples, duration_s, size_bytes` (of the file holding the samples)`, start_utc` (empty if
unknown; WAV `auxi`, SigMF capture)`, error`.
A stereo WAV with nothing saying I/Q (no `auxi`, no SA metadata) is read as `real` (left channel
only) unless you pass `--iq`; `batch` then prints a note on stderr. A raw file without a rate in
its name is read at 8000 Hz unless `--raw-sr` is given.

`--op classify` adds `class, confidence, br_baud, carrier_hz, n_ary` (empty when the class has
no such parameter) before `error`, as `sa classify` computes them (`--t`, `--f`,
`--max-segment`, `--channel` as there; `--max-segment` is checked only for classify). To keep
memory bounded only the first part of each file is read: `--duration` seconds from `--start`
if given (then as in `sa classify`: your choice, no cap), else twice `--max-segment`
(at least 60 s) but never more than what decodes into 600 MB at the file's rate (a 20 MS/s
`cf32` file: 3.75 s). The classifier then picks its most active stretch of that. If classify
fails, the info columns stay in the row and only `error` is filled.

Formats: `--format table` (aligned columns, numbers right-aligned), `csv` (RFC 4180, LF),
`json` (array of objects, missing values are `null`). `-o FILE` writes there instead of
stdout. `--jobs N` (`-j`) processes N files at once (default 1); rows keep the sorted order. Memory grows with N: `classify` holds up to about
600 MB of decoded samples per file at a time.
`sample_rate_hz` is the exact rate a file is loaded with (a WAV with a fractional rate shows it
where `sa info` prints the integer `fmt` rate).
All the input options (`--iq`, `--raw`, `--type`, `--raw-sr`, `--recording`, `--join-parts`…)
apply to every file. Without `--join-parts` every `.aid` part is a row; with it a part that is really joined to an
earlier part of the batch is not a row of its own.

Table column widths count characters, not display width (wide CJK text may misalign); non-UTF-8
path bytes are shown lossy. A directory that cannot be read is an error row too. `-o FILE` is
written before the non-zero exit. With `--join-parts` every `.aid` of the batch is opened to see
which parts really join (a part that does not join stays a row).

A file that cannot be read gets an empty row with its message in `error`; the batch goes on.
`N files, M failed` is printed to stderr and the exit status is 1 if M > 0. `--fail-fast`
stops after the first failed file.

## CSV and JSON output

`--format text|json|csv` prints the table that the app's **Export CSV...** button writes
(byte-identical): `measure freq|adp|spectrum`, `aof` (`--table points|histogram|tones`),
`count-freqs`, `ofdm find-ct` and `ofdm channels`. CSV is RFC 4180 with LF line ends, UTF-8
without BOM, a dot as the decimal separator.

```sh
sa measure adp q.wav --f 1200:2400 --format csv > adp.csv
sa ofdm find-ct w.wav --f 200:2900 --format csv > ct.csv
sa aof f2.wav --f 1400:2200 --t 0.5:4.5 --table tones --format csv
```

**Exit status.** Every command exits with 1 when it fails, whatever the output format: with
`--json` (or `--format json`) the JSON is still printed on stdout when the command has one for
the failure (`sa count-freqs` prints `"ok": false` and the `error`), and the message goes to
stderr. A result that is valid but empty (ADP without a clock line, Find CT without a
triangle) is not a failure and exits with 0.

## Sessions

`sa session info FILE.sasession` lists the sources (with their fingerprint check), the
documents with their operations and the windows of a session saved by the app. `sa session
replay` re-runs the operation chain from the sources and writes the derived signals (32-bit
float WAV with the operation in the `saOP` metadata) to a directory. See `sa session --help`.
