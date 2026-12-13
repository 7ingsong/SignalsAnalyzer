# Signals Analyzer for macOS — requirements (based on SA 6.2.6.7 functionality)

Source: signals.radioscanner.ru (Help parts 1–6, version history 6.0.4.0 → 6.2.6.7, ~26 example articles by the author SergUA6, blog signals-analysis.blogspot.com). Original: Windows/Delphi, an offline analyzer of recordings (not a decoder, not real-time).

Notation: **V‑markers** — selection of a time interval, **H‑markers** — selection of a frequency band, **Br** — symbol rate (baud), **Fd/SR** — sampling rate, **CT** — OFDM correlation ("magic") triangle, **LU/LG/LS** — length of the useful part / guard interval (CP) / full OFDM symbol in samples, **K = LG/LU**.

Priorities: **P0** — without it the program is not an SA counterpart; **P1** — important SA function; **P2** — auxiliary or obsolete SA function; **NEW** — an improvement that SA does not have.

---

## 0. Product principles (from the SA philosophy)

| ID | Requirement | Pri |
|---|---|---|
| G-1 | Offline analysis of a recorded signal. Real-time reception and protocol decoding are out of scope (SA only prepares a bit stream for external decoders). | P0 |
| G-2 | The source file is never modified. Work is done on a working copy in the application's temporary directory; the source may be read‑only. | P0 |
| G-3 | Every operation (filter, shift, resampling, detector, fragment copy) creates a **new window/document** with the result, so "before/after" can be compared side by side. Unneeded windows are closed one at a time or all at once ("Close all windows"). | P0 |
| G-4 | Unified selection model: the V/H‑markers of the current window serve as input for any function. A function that needs a selection requires it explicitly. | P0 |
| G-5 | Measured parameters (Br, carrier) are automatically passed to other modules (PhasePlane, demodulators, OFDM). | P0 |
| G-6 | Progress indicator and a "Stop" button for long operations. | P0 |
| G-7 | Multithreading for heavy math (up to 8 cores in SA). On the Mac: GCD/Accelerate (vDSP) and Metal for FFT/sonogram. | P0 |
| G-8 | Support for multiple monitors and independent windows (several PhasePlane windows at once). | P1 |
| G-9 | The program interface is **English** only: menus, buttons, labels, messages, help. Terms are taken from SA's English help (SizeFFT, WinF, PhasePlane, ISD corrector, AOF, WF/VMW, Find CT, ADP, Count freqs, Measurement of Freq, etc.). | P0 |
| G-10 | Cascading MDI window system as in SA (GitHub issue #5): Windows menu — Cascade, Tile, Tile horizontally, Tile vertically, Arrange icons, Minimize all / Restore all, Pop out / Dock, CloseAllWindows and a list of open windows; Options ▸ New windows (Maximized by default / Cascaded) and Colour windows by file are remembered between launches. Floating windows: the Pop out button in the title bar moves a window into a separate OS window (egui multi‑viewport; the GPU sonogram works there too), the Dock button returns it to its previous place; closing the OS window closes the window. Frame and title color by source file (Okabe–Ito palette, distinguishable with color blindness) for all derived windows of the chain and in the History panel. Floating state (OS window position and size) and color assignments are saved in the session. Where the OS does not provide separate windows, and in screenshot mode, floating windows are shown inside the main one. | P1 |

---

## 1. Loading and data formats

| ID | Requirement | Pri |
|---|---|---|
| F-1 | WAV PCM: 8 bit (per the WAV specification — unsigned/offset‑binary; signed 8 bit — via RAW `i8`, F‑3), 16, 24, 32 int, 32 float, 64 float. | P0 |
| F-2 | Compressed WAV (A‑law, µ‑law, IMA/MS ADPCM, etc.) and MP3 (mono/stereo). Info shows the codec name from the header. A non-standard format tag must not hang the program. | P1 |
| F-3 | RAW ("Open as data"): any file as a stream of samples. The user sets the format (SA had only int16; the new version also has int8/16/32 and float32/64, byte order, sampling rate, I/Q interleaving). | P0 |
| F-4 | Stereo WAV, I/Q: on load, ask "choose channel L/R" or "load all samples as I/Q". | P0 |
| F-5 | I/Q → REAL converter: the result has SR = 2× the I/Q SR; the amount of data is preserved. | P0 |
| F-6 | Custom loader with a waveform preview: scaling and threshold clipping (suppression of strong impulse interference) **before** loading. For 24/32/float this is mandatory, otherwise dynamic range is lost. | P1 |
| F-7 | Drag‑and‑drop of files into the window and pasting a path from the clipboard. | P0 |
| F-8 | **Remove** SA's limits (50 MB, SR ≤ 2 MHz): memory‑mapped files, work with multi-gigabyte SDR recordings. Correct operation with SR up to 100 MHz and above. | NEW |
| F-9 | SDR formats: SigMF, `.cu8/.cs8/.cs16/.cf32` (rtl_sdr, HackRF, SDR#, SDRuno, HDSDR WAV with auxi‑chunk: center frequency, time). | NEW |
| F-10 | Status bar: full path to the original for the active window, SR, bit depth (in SA the bit depth field was buggy and always showed 16). | P1 |
| F-11 | SigMF (spec v1.x): opening a `.sigmf-meta` + `.sigmf-data` pair (via either of the two files) and a `.sigmf` archive (tar; with several recordings the first is opened and the rest are listed). All `core:datatype` (`c`/`r` × `f64 f32 i32 i16 i8 u32 u16 u8`, `_le`/`_be`; unsigned — offset binary), `core:num_channels` (channel 1, selection via Use options), `captures` (center frequency, time), `annotations` (list in info), extension keys (`vrt:`, `tracker:`…) in a collapsed Metadata section. Memory‑mapped reading; parameters are filled in without a dialog. Metadata errors (missing fields, unknown type, data size not a multiple of the sample size) — a clear message. Save As / `sa op --format sigmf` / `sa gen --format sigmf`: `cf32_le` / `rf32_le`, `core:version` 1.2.0, `core:recorder`, frequency, operation history in the `sa:meta` extension. The CLI and sessions use the same loader. | P1 |
| F-12 | Not a sound file (GitHub issue #19; SA: "Not sound file" / "Please set/use options."). A file is opened without asking only when its format is known: WAV header, SigMF metadata, raw extension (`.cf32 .cs16 .cs8 .cu8 .raw .iq .bin .dat .pcm .sigmf-data`), Save As sidecar, or a file name giving both the sample type and the rate. Any other file (no header, or a damaged WAV header) is "not a sound file" — no detection by content: the explorer's info shows `Not a sound file` (`Damaged WAV header`) and `Data size = N` bytes, the preview uses a guess labelled as such; Ok / double-click open nothing but show "Please set / use options.", switch Use options on and focus its fields; with Use options on Ok opens with them. Drag-and-drop and app command-line files: the explorer the same way, unless command-line data options (`--raw`, `--sr`, `--data-start`, `--prescale`) are given — then opened directly; the app's `--iq` is a WAV-channel option (stereo as I/Q) and does not count, unlike the CLI's `--iq`. A RIFF of another type (AVI…) is "Not a sound file", a RIFF/WAVE that does not parse is "Damaged WAV header", RF64 / BW64 "Unsupported WAV variant"; a valid WAV opens by its header whatever its extension (only `--raw` / `--type` and the other forcing options read it as data), and a raw extension does not override a damaged header. CLI: an error naming the options (`--type`, `--raw-sr`, `--data-start`, `--raw-channels`, `--endian`), exit code non-zero; any RAW option opens it. Sessions with saved options reopen without asking. | P1 |

## 2. Export

| ID | Requirement | Pri |
|---|---|---|
| E-1 | "Save As" of the contents of any signal window to WAV or RAW. | P0 |
| E-2 | Saving the WF/VMW output and the ISD corrector output to a file. | P0 |
| E-3 | Demodulator bit stream: symbols per code map (32 symbols by default) or HEX bytes with an "x" separator. To a text or binary file. | P0 |
| E-4 | Export of window images (PNG/PDF) and result tables (CSV). | NEW |
| E-5 | Saving a "session/project": windows, markers, parameters, operation history. | NEW |

---

## 3. Main working window — sonogram (spectrogram)

### 3.1 Display parameters (upper panel)
| ID | Requirement | Pri |
|---|---|---|
| S-1 | **SizeFFT**: FFT size, 1024 by default (range of powers of 2 from 16 to 64k and above). | P0 |
| S-2 | **Shift/Shear**: step between blocks (Size → no overlap, Size/2, Size/4, arbitrary). | P0 |
| S-3 | **Image**: lower bound of the dynamic range, 50 dB by default. | P0 |
| S-4 | **WinF**: window function, Kaiser β=8 by default (plus Hann, Hamming, Blackman(-Harris), Flat‑top, rectangular). | P0 |
| S-5 | **Fmin/Fmax**: visible frequency range. Changed fields are highlighted. | P0 |
| S-6 | **ALC**: normalization of each FFT block to its strongest component; affects only the image. | P0 |
| S-7 | Navigation slider / scrolling in time. Zero data is drawn as a dark blue background so the start and end of the file are visible. | P0 |
| S-8 | Palettes, brightness/contrast, linear or log scale. Smooth trackpad zoom (pinch) on both axes. Automatic levels on SA's scale `20·log10(|X|/N + 1)` also show quiet recordings: with the view's median below SA's floor (3 dB, under half a 16-bit step of noise per bin) Top (99.5th percentile + 1 dB, at least the floor + 35 dB) and Bottom (6 dB under the floor) are set on the amplitude over the "+1" (a fixed Image starts at that Bottom), blended with the plain rule between 0.5 and 3 dB (no jump), unchanged above 3 dB; the same with a fixed Image and in `sa sonogram` (a −90 dBFS I/Q record: Top ≈ 4 dB, Image ≈ 4 dB instead of 35 / 41 dB, bursts inside the palette, noise dark), also in the file preview; the colour strip and the Range box go down to 1 dB, and the panning hysteresis is at most 10 % of the range. | NEW |

### 3.2 Markers and info fields
| ID | Requirement | Pri |
|---|---|---|
| M-1 | A pair of **V‑markers** (time) and a pair of **H‑markers** (frequency). Moved by handles or by dragging the mouse across the field. Double-click aligns or turns off the markers. | P0 |
| M-2 | Info fields: A/B — H‑marker frequencies, C — their difference (bandwidth), D — Δt between V‑markers (mm:ss.ms.µs), **E — rate 1/Δt**, F/G — absolute time of the V‑markers. | P0 |
| M-3 | Cursor readout (time, frequency, dB level) under the pointer. | NEW |
| M-4 | Harmonic and multiple markers (a grid of N lines with step Δf or Δt) for visual checking of channel spacing or symbol timing. | NEW |

### 3.3 Lower panel functions (numbered 1–25 in SA)
| ID | Function | Pri |
|---|---|---|
| T-1 | Zoom to the H‑marker band, step back, full zoom reset. | P0 |
| T-2 | Playback of the selected V‑fragment / stop. Stops on any other action. | P1 |
| T-3 | **Filter**: keep only the H band. High filter order, rectangular frequency response. | P0 |
| T-4 | **Remove band**: cut out the H band over the whole length. | P0 |
| T-5 | **Remove rectangle**: cut out the V×H area. | P1 |
| T-6 | **Quadrature amplitude detector** (envelope) of the whole recording, for finding the symbol rate. | P0 |
| T-7 | **Modified amplitude detector** for the MFSK symbol rate. | P0 |
| T-8 | **Involution module (X^N)**, see §5. | P0 |
| T-9 | **PhasePlane** (needs a V+H selection), see §6. | P0 |
| T-10 | **ACF** (autocorrelation) over the V‑fragment. | P0 |
| T-11 | **AOF** (approximation by one frequency, needs V+H), see §7. | P0 |
| T-12 | **Frequency detector / phase detector (discriminator)**, H band → "keying voltage" in WF. Highly linear and wideband. | P0 |
| T-13 | Hard amplitude limiter. | P1 |
| T-14 | I/Q → REAL. | P0 |
| T-15 | Downshift of the H band **without inversion** (Direct translation). | P0 |
| T-16 | Downshift of the H band **with spectrum inversion**. | P0 |
| T-17 | Spectrum inversion within the H band, or of the whole spectrum (fast path) if H is off. | P0 |
| T-18 | Copy of the V‑fragment into a new window. | P0 |
| T-19 | **Resample** to a given SR, **with fractional values** (accuracy ≤1 Hz; OFDM needs accuracy down to 0.01 Hz). High-quality polyphase resampler. | P0 |
| T-20 | **Spectrum shift** by ±Δf Hz (fractional values). | P0 |
| T-21 | First derivative of the signal (difference of adjacent samples), e.g. for the envelope after a detector. | P1 |
| T-22 | **CCF**: cross-correlation of the V‑fragment with the whole recording; peaks show where it repeats. | P0 |
| T-23 | Color mark for functions that are parallelized (in SA: red = parallel, green = optimized). | P2 |
| T-24 | **Shift & resample to H band** (not in SA, user request): the band between the H‑markers fills the whole frequency axis of the result, with the lower marker at the lower edge. Real → real, SR = 2·⌈Δf⌉, band 0…Δf; I/Q → I/Q, SR = ⌈Δf⌉, lower marker at −SR/2. Button at the end of the lower panel, Tools ▸ Lower toolbar (⇧⌘R), `sa op shift_resample`, replay in sessions. | P1 |

### 3.4 Main window context menu
| ID | Function | Pri |
|---|---|---|
| C-1 | Save As (WAV/RAW). | P0 |
| C-2 | Open WaveForm (WF) for the selection. | P0 |
| C-3 | **Measurement of Freq**: precise frequency measurement of a spectral line in V+H (accuracy 0.1 Hz). The result is shown in a floating window and sent to the PhasePlane BR field. | P0 |
| C-4 | **Correction of BR**: recompute the recording if the symbol rate has "drifted" because of a sound card SR error (e.g. 2373 → 2400 Baud). | P1 |

### 3.5 "Graphic spectrum" mode
| ID | Requirement | Pri |
|---|---|---|
| SP-1 | High-resolution averaged power spectrum window for the selection: Fmin/Fmax, scale, Fl/Fu/dF markers, "channel distribution". | P0 |
| SP-2 | Max‑hold and averaging, log/linear scale, automatic peak search. | NEW |

---

## 4. Symbol rate measurement (Br)

| ID | Requirement | Pri |
|---|---|---|
| B-1 | Both detectors (classic and modified) plus the envelope spectrum. The symbol rate is visible as a spectral line. Measured via C‑3 with 0.1 Hz accuracy. | P0 |
| B-2 | **ADP (Auto Define Parameters)**: automatic Br estimate from a V+H selection (a 1–20 s fragment is recommended). The result is not guaranteed, so manual entry must always remain available. | P0 |
| B-3 | Measurement by V‑markers (Δt → rate, field E) in the sonogram, WF and VMW. | P0 |
| B-4 | Br found by any method becomes the signal's "current Br" and is filled into all modules (G‑5). | P0 |
| B-5 | Target Br accuracy: ≤0.01 %, and for OFDM down to 0.001–0.0005 %. | P0 |

---

## 5. Involution module (Involution / Harmonics, X^N)

| ID | Requirement | Pri |
|---|---|---|
| H-1 | Computing the spectrum of the signal raised to the power N (2, 4, 8, 12, …) to determine the PSK/QAM order and the carrier. Lines appear at N·Fc, and symbol-rate lines at N·Fc ± Br. | P0 |
| H-2 | Carrier field with a ±1 Hz step, harmonic selection (previous/next), carrier marker line over the spectrum. | P0 |
| H-3 | Measurement of Freq in the module (≈1–2 Hz); the result goes to the PhasePlane Carrier field. | P0 |
| H-4 | Robust automatic n-Ary / carrier suggestion (Tools ▸ X^N: suggest n-Ary, `sa harmonics --auto`). Strong discrete lines of the plain (X¹) spectrum (CW tones, pilots) are subtracted before powering. A clear X^N line is rejected when (1) it lies at k·Br, also folded at the sample rate (±sr ± k·Br, k ≤ 8) when the record is aliased (the envelope |z|² has a line of 13 dB at a folded position |sr − k·Br| that is no multiple of Br: rect pulses at a few samples per symbol; RRC records at 8000 Hz, 1200 Bd have every multiple of 400 Hz folded but no such line) (a clock line; Br from the given Br, the confirmed sidelines / comb, or a lower order), unless it holds a large share of z^N's power, or the envelope |z|² has no line there (from 6 dB of prominence), X^{2N} has a line at the same carrier that is no clock line itself (at a clock multiple it needs a large share or 2 dB over its ±Br neighbours: 2k·Br is the same clock evidence again) and the carrier is within 0.2·Br/N of the clock-feature centre (0.4·Br/N with a clear X^{2N} line; without the X^{2N} line it must be a local maximum of its comb, 2 dB over both ±Br neighbours, and unfolded); a line of an even order N ≥ 4 beyond N/2 times the reach of |z|² (the width of the selected band, below 2·Br with a band-limited pulse: the envelope has its line at Br but less than 10 dB at an observable 2·Br) cannot be a clock line (the clock lines of z^N are those of |z|^N) and is kept, at most medium, with its carrier within 0.4·Br/N of the clock-feature centre, unless the record is aliased (RRC QPSK at 1800 Hz, 1200 Bd through multipath); the clock line at Br itself (k = 1, unfolded) is never kept, except that a line with a large share of z^N's power is not tested as a clock line (BPSK with Fc = Br/2); a line of a higher order whose carrier is Br/N from a carrier a lower order dividing N rejected as a clock line is the next line of that comb and is rejected too; a line at a lower order dividing N at the same carrier caps the confidence at medium; (2) its carrier f/N is a discrete line of the X¹ spectrum (a tone, not a suppressed carrier), unless the line is at the centre with symmetric ±Br sidelines or survived the tone's removal with a clear X^{2N} line; (3) its carrier lies outside the occupied band centre ± Br/2 (±0.25·Br with a confirmed given Br; without a Br ±0.25 of the occupied bandwidth); (4) another comparable non-clock line lies closer than about Br/2 (a line comb of periodic data or FSK); another line of the same order than the strongest is taken only with symmetric ±Br sidelines (not at a clock multiple, not at DC); PSK-3 / PSK-6 need their line in X^{2N}. The smallest N with a line that passes is suggested (PSK-8: X² and X⁴ have no carrier line, X⁸ has). A first line at X^12 hints at QAM only when X⁴ did not have the carrier and lose it to the clock rule. The QAM hint (a weak X⁴ line below QAM_SHARE, or a first line at X^12) also needs the equalized constellation to agree: the fragment is equalized blind (ISD corrector, AM mode) at the carrier and each Br candidate (given Br, envelope clock lines, the rules' Br; the most compact result counts), and the hint requires E|y|⁴ ≥ 1.25 and a QAM grid fitting the symbols better than QPSK (QPSK through multipath, at a low SNR or in a short fragment has a weak X⁴ line too); only Br candidates whose clock feature (without any, the spectral centroid) is centred on the carrier count (otherwise the line is probably a sideline: no hint); a first line at X^12 without that evidence (PSK-12, constant modulus) is at most low confidence. Non-finite samples count as 0. A line 12 dB or more below the strongest line of its order is not taken. Rule 3 uses one occupied band (the clock-feature centre, else the plain spectrum's) for every order. An X²/X⁴ line pair is MSK-like only if it is not a pair of clock lines (both lines at multiples of Br with a spacing that does not fit Br, or around a multiple of Br) and, with Br given, is spaced N·Br/2 (or 2·Br). A selection that is only a tone (the removed tones leave 40 dB less power) gets no n-Ary, with that reason. (5) The result carries a confidence (high: the order's strongest line leading the next by 6 dB or 6 dB over its ±Br neighbours (multipath makes a sideline N·Fc ± Br the strongest by a few dB), not one of several comparable lines, symmetric sidelines, carrier at the clock-feature centre and confirmed by X^{2N}; a line at a clock multiple is at most medium; low) and the reasons (tones removed, rejected lines with the rule); when nothing qualifies, no n-Ary is suggested and the reasons are given. A wrong suggestion must never be high (Fc sweeps of PSK-2/4/8 at 8000, 11025, 48000 Hz; off-grid sweeps of PSK-4/8 and QAM-16 at 9600 / 22050 Hz, 600 / 1800 Bd, carriers 1133 / 1717 / 2333 Hz, and at 12000 / 16000 / 44100 Hz, 750 / 1200 / 2400 Bd). (6) Coincident lines: when no order's line passed, the strongest lines of several orders that agree on one carrier are evidence together — lines with Measurement of Freq status Ok, ≥ 9 dB in their bin, inside the occupied band and not at a plain-spectrum tone agree within 3 bins / N of each order; agreeing orders whose greatest common divisor g has a line give PSK-g (≥ 3 orders for g = 2 or an odd g: an FSK tone gave X²/X⁴, X²/X⁶, X³/X⁶; g = 4 is QPSK or QAM), otherwise two or more agreeing multiples of 4 including X⁴ or X^12 and no X³ line are the QAM pattern (other agreeing orders are listed as not fitting, e.g. X⁶ of an HF QAM-32 burst); an agreement is reported only when the equalized constellation at its carrier is QAM (the weak-line note's evidence): n-Ary 4 with "probably QAM-16/32/64" — an M-FSK's tones also give agreeing lines (h = 1: every tone is a line of every power) but a constant-modulus constellation, as a PSK does, so PSK-g patterns are not reported, and the X^8/X^16 pattern of a QAM-32 without its X⁴/X^12 lines is reported as QAM with that evidence; the carrier is the precision-weighted mean, the confidence low; lines at both X² and X³ (a tone) and lines a rule rejected never count; the band must centre on the common carrier (the reference order's Br: clock feature within 0.35·Br, else centroid within 0.15·Br; or a measured clock feature centred on it; without any Br the centroid within 2 % of the power band), so lines agreeing on a sideline or an FSK tone give none; noise, OFDM, FSK, MFSK (h = 0.5…2, 1008 records) and MSK and tone combs give none (≈ 1900 records). | P0 |

---

## 6. PhasePlane (phase plane / constellation) and ISD corrector

### 6.1 Window modes
| ID | Requirement | Pri |
|---|---|---|
| P-1 | "High-resolution spectrum" mode (default) and "phase plane" mode. | P0 |
| P-2 | Several PhasePlane windows work independently of each other. | P1 |

### 6.2 Demodulator / constellation
| ID | Parameter / function | Pri |
|---|---|---|
| P-10 | Modulation order **n‑Ary 1…32**. With n=1 the carrier PLL is off; the symbol timing PLL stays on. | P0 |
| P-11 | **BR** (symbol rate) and **Carrier** fields, filled in from measurements. | P0 |
| P-12 | **PLL: Slow / Medium / Fast(Quick)**. Fast is for quick acquisition, Medium for measurements, Slow for precise ones. | P0 |
| P-13 | Symbol timing synchronization on/off. Fine phase adjustment. | P0 |
| P-14 | **RRC filter** on/off with an α parameter. | P0 |
| P-15 | Display: **points**, **transitions** between points, movement **trajectory**. | P0 |
| P-16 | **Absolute** and **relative** (first phase difference, for DPSK/π/4‑DQPSK) constellation. | P0 |
| P-17 | **Angles mode**: measurement of keying angles and an **angle histogram**. | P0 |
| P-18 | Dynamic display (continuous animation). Delay (number of "tail" points), pixel brightness, clear, Start/Stop. | P0 |
| P-19 | Continuous and **NonStop**: reset of oscillators and PLL at the end of the file (for signals with large Doppler, satellites). UI implementation (as in SA 6.2.6.x): the **NonStop** checkbox = continuous mode (looped display, two-pass demodulation, `passes = 2`); the **AutoReset** checkbox = reset of oscillators and PLL before each following pass (`non_stop`). AutoReset is available only when NonStop is on. | P1 |
| P-20 | Relative S/N (quality) indicator. | P1 |
| P-21 | **Bit stream output** (for PSK) to a window and to a file. | P0 |
| P-22 | Automatic recognition of offset modes (OQPSK). The user must see that the result may be wrong. | P1 |
| P-23 | List of files and windows to load into PhasePlane. Name of the current file. | P0 |
| P-24 | **Eye diagram** (in SA it was in the universal demodulator; there was no separate window). | P1 |
| P-25 | Density (heatmap) constellation rendering, EVM/MER metrics, automatic QAM‑16/32/64 detection. Lock criteria: the carrier lamp needs the clock locked, the phase metric `E[cos(S·φ)]` over its noise value > 0.4 and the decision-directed MER 3 dB over the constellation's noise baseline; for QAM also resolved clusters — at least 40 % (QAM-64: 30 %, at Es/N0 21 dB with the Quick PLL it reads ≈ 0.38) of the symbols within a quarter of the minimum point distance of their decided point (`clusters`: clean QAM 0.6–0.9, a constellation smeared by frequency-selective fading or an untracked carrier ≈ 0.2) — on noise-like clusters in effect a MER floor (≈ 13.1 dB QAM-16, 16.1 dB QAM-32, 17.8 dB QAM-64), which a smeared constellation fails while the phase metric and the decision-directed MER of a dense QAM pass. The app and `sa demod qam` show the value; `sa demod` prints its PLL speed (the window opens with Quick, the CLI defaults to Medium). The tracked carrier's span is no criterion (a real Doppler drift moves it too). | NEW |

### 6.3 Semi-automatic intersymbol distortion corrector (ISD corrector)
| ID | Requirement | Pri |
|---|---|---|
| P-30 | Signal plot with lines of the expected "sidebands" (X^N mode) or the symbol-rate line (AM mode), plus the expected carrier line. | P0 |
| P-31 | Modes: **AM** (by symbol rate) and **X^N** (by the harmonic of power N). Modes can be combined. Harmonic selection (4/8/12…). | P0 |
| P-32 | "Improved/normal" algorithm switch. Number of blocks (more = more accurate and slower). Step / Stop / Reset / Auto buttons. | P0 |
| P-33 | Iterative application (in 4–5 passes the signal is restored to an "ideal" constellation). The result is saved as a new signal for comparison with the original. | P0 |
| P-34 | PSK demodulation output window. | P0 |
| P-35 | Modern alternative: adaptive equalizer (CMA/LMS/DFE) with the same display modes. | NEW |

---

## 7. AOF — approximation by one frequency (FSK/MFSK)

| ID | Requirement | Pri |
|---|---|---|
| A-1 | Sliding block of length L with step S. For each block one frequency is estimated and drawn as a point (highly linear instantaneous frequency). | P0 |
| A-2 | Block length and step settings, indicators, F range, number of samples between V. Recommended block length ≈ ⅓ of the shortest element. | P0 |
| A-3 | Frequency **histogram mode**. Result: number of frequencies, spacing (accuracy ±1 Hz). | P0 |
| A-4 | Start / Stop / Zoom, progress. | P0 |

---

## 8. WaveForm (WF) and VMW

### 8.1 WF — oscillogram / discriminator output
| ID | Requirement | Pri |
|---|---|---|
| W-1 | Waveform view for quality checks (overload, 8-bit "graininess", half-wave asymmetry, DC component, traces of AGC/compression). | P0 |
| W-2 | Vertical and horizontal scale, offset relative to zero, navigation, full-screen mode. **Quick zoom to the V‑fragment**. The horizontal `◀▶` / `▶◀` buttons (stretch / shrink ×2, also in the ACF / CCF window) keep the left edge of the view fixed, as in SA (GitHub issue #25: an ACF's lag 0 and first peaks stay in sight); only a shrink that would run past the end of the record moves the view back so that it ends there; the V markers keep their samples. Pinch / ⌘ + wheel zoom at the pointer (U-10). | P0 |
| W-3 | **LPF** with a manual or list-selected cutoff 1 Hz…Fd/2, repeated passes ("cycles" of soft filtering). If Br is known, the LPF after the phase detector is applied automatically. | P0 |
| W-4 | HPF / DC‑block with a given cutoff (e.g. 8/30 Hz), to model the distortions of a hardware discriminator. DC is kept by default. | P1 |
| W-5 | Quick frequency measurement over the V‑fragment, Δt and 1/Δt, V‑marker positions. | P0 |
| W-6 | Copying fragments from WF (more precise than from the sonogram) and sending a fragment directly to the FSK‑2 / MFSK demodulator. | P0 |
| W-7 | ACF (result in a new window) and CCF (result over the source, the fragment used highlighted in yellow). | P0 |
| W-8 | **Level histogram (Sum=ON)** and the **Count freqs** function (§9.3). Plot color: green if the input went through the SA phase detector (Hz scale known); light blue if loaded from a file (grid size only). | P0 |
| W-9 | Context menu: save WAV/RAW. | P0 |

### 8.2 VMW — raster display of the "keying voltage"
| ID | Requirement | Pri |
|---|---|---|
| V-1 | Raster (line-by-line) display of the signal: each line is a segment of length T, lines go from top to bottom (like a "fax" and a stroboscope). Lets you see the frame structure, sync sequences and the period. | P0 |
| V-2 | Modes: **As Time** (line length = Δt of the V‑markers) and **by angle** (slope step ±30°). Line length control (non-linear), stroboscopic step 1…1000. | P0 |
| V-3 | Vertical line stretch 2…10 px, non-linear brightness, offset, navigation. | P0 |
| V-4 | Slope alignment: draw a line with the right mouse button, and the line length is adjusted. | P0 |
| V-5 | Works with large files without errors. | P0 |
| V-6 | **Colour** (GitHub issue #14): the sonogram's colour strip at the right of the VMW raster — histogram of the raster values (in the signal's units, Hz after the phase detector), draggable Top / Bottom lines, Auto (Bottom / Top at the 1st / 99th percentile of the raster, recomputed with every new raster), palette on right click (SA, Gray, Viridis, Inferno, Green). Replaces Bright (gamma) and Contrast (the brightness of V-3); the right scroll bar (shift relative to zero) moves both levels. Palette and manual levels are saved in sessions; older sessions still load (grey palette, automatic levels). | P1 |
| V-7 | **V markers inside the raster** (#14): two draggable vertical markers with green ▼ triangles as in SA. They are the document's V markers (linked with the WaveForm and sonogram V markers): an absolute time t is drawn at the column frac((t − start) / TS), where it lies in the rows. As in U-13 a marker is grabbed only by its ▼ in the band at the top of the raster (both within reach: the unlocked one); a press on its line in the plot acts as a press on the empty plot. Dragging a ▼ by dx pixels moves the marker by dx / width × TS; a left-drag in the plot sets a new pair, or, with a locked (red, U-13) marker, the pair becomes (locked, the time under the pointer) — the locked marker never moves. Info overlay `dT`, `S = 1/dT`, `TSs = 1/TS`. | P1 |
| V-8 | **As time as in SA** (#14): with As time on, TS = N × dT of the V markers and the bottom regulator steps N (1×, 2×, 3× …, non-linear, up to the record length or 1000×; e.g. 149.7 → 748.7 → 1497 → 2994 ms). Switching it on or off never changes TS (V-15): a TS that is already N × dT (to 1e-9 relative) is bound to N × dT, another TS stays until the regulator or its arrows are used (› then goes to the smallest multiple above TS, ‹ to the largest below it, at least 1 × dT), and Info reads `TS ≈ 7.3 × dT` meanwhile; a restored session keeps its TS the same way; switching WaveForm → VMW again with new markers keeps As time and sets TS = N × the new dT; TS stays while a marker is dragged in the raster and becomes N × the new dT on release. Typing / clicking TS, the slant line, straighten by angle, Fine or Auto align switch As time off. | P1 |
| V-9 | **Initial TS** (#14): VMW opened from WaveForm takes the V markers' dT as TS, with the sub-sample refinement of a peak snap (U-23); the ACF window has a `- VMW -` button that opens the VMW of the signal the ACF was made from with TS = the refined Δlag of the ACF's V markers (else the strongest ACF peak's refined lag); the button is disabled (with the reason in its tooltip) when that lag is 8 samples or less. The raster's first row starts at the first V marker (the bottom scroll bar lets row 0 start anywhere up to the last row of the record). The colour strip's display unit and origin follow the raster (values of any magnitude, a flat raster far from zero). | P1 |
| V-10 | **Scales of the VMW raster** (#14, stage 2): with Options ▸ Show scales (the U-21 scales) an X scale under the raster = the offset within the line, 0…TS in ms, with `TS`, `2 TS` … labels (and a faint line inside the raster) where the view runs past the line's end, and a Y scale at its left = the absolute file time of the rows (a row's start at its top edge; rows k·TS apart with strobe step k). Off: the layout without scales. | P1 |
| V-11 | **Zoom and pan on both axes of the VMW raster** (#14): the rule of every plot — pinch or ⌘/Ctrl + wheel zooms X around the pointer (8 samples … 8 lines; past the line's end a row continues with the following samples and the V markers are drawn on every line shown), Alt + wheel zooms Y around the pointer (40 px per row … the whole record; below 1 px per row N rows merge into one pixel row); vertical scroll pans the rows in whole rows over the whole record (from the row holding the first sample to the last row; the phase of row 0 stays), horizontal scroll (Shift + wheel) pans X; a double-click on the X / Y scale resets that axis. Zoomed out nothing is dropped: a pixel is the mean of every row and sample it covers, or (`Peak`) their min or max, whichever is farther from the median of the pixels' means — an isolated one-sample pulse stays visible. `Y scale - N` and the strobe step stay presets; the right scroll bar stays the colour shift (V-6), the bottom one the navigation in the file. The raster is a cancellable background job (the old image stays until the new one is ready), O(pixels) at one row per pixel row and O(samples in view) zoomed out. View and mode are saved in sessions. | P1 |
| V-12 | **Row markers in the VMW raster** (#14; not in SA): Shift + left-drag sets two horizontal markers on the rows of the press and of the release (absolute times of the rows' starts, kept when TS changes), ▶ triangles at the left edge: on a triangle that marker follows the row under the pointer, between the two both move by whole rows. Info: `H1`, `H2` and `dH` in rows and seconds. With the V markers they make a crosshair. Saved in sessions (older sessions: none) and Undo / Redo steps like the V markers; More ▾ › Clear row markers. | P1 |
| V-13 | **Cursor read-out of the VMW raster** (#14): over the raster a box shows the row, the row's start time, the offset within the line and the value of the pixel under the pointer, formatted as on the colour strip (Hz after the phase detector; `…` while the raster of a new view is computed). | P1 |
| V-14 | **SA colours of the VMW raster**: two palettes estimated from SA 6.2.6.7's VMW window, **SA red** (black → dark red → red → orange → light orange, for an amplitude-detector or any non-frequency source) and **SA violet** (near black → blue → violet → magenta → orange → yellow, for a phase-detector output in Hz), with monotonically rising luminance; both in every palette menu and the CLI (`sa-red`, `sa-violet`). The VMW opens with SA red, SA violet on a Hz source; a palette chosen by the user in the VMW overrides the default, is saved in sessions and kept when the source's units change. Sonogram defaults unchanged. | P2 |
| V-15 | **V markers reach the VMW raster's edges, as in SA** (#14): the pair s ≤ e is drawn with the later marker relative to the earlier, x_e = x_s + (e − s) / TS × width when that is on or left of the right edge (inclusive), else wrapped as V-7 — s at a row start and e = s + TS sit on both edges, with As time (TS = N × dT) the right one at width / N. A ▼ dragged to or past an edge stops on it, as in SA (within 4 px of an edge counts as on it; it never wraps to the other side): on the left edge exactly at that edge's line position (start + n·TS), on the right edge exactly one line after the start of the other marker's line (e = s + TS), at a sub-sample position kept as the marker's refinement (U-23), so dT = TS to 1e-9 s (Info `dT = 00:149.735.513` for TS = 149.735513 ms, `S` = `TSs`); a locked marker (U-13) never moves. As time: arrows beside the regulator step N by one up to 10 (1×, 2×, 3×, 4×, 5× …), then by about 10 % (from a TS between multiples: to the next multiple above / below); switching As time on or off leaves TS unchanged (markers on both edges, dT = TS: N = 1); TS = N × dT exactly after a step, and an earlier marker on the left edge stays at column 0 (row 0 moves to one of its line starts). WaveForm and the sonogram see the same markers (integer samples, the WF its refinement). The refinements are carried with the marker Undo / Redo steps; a new pair, the pointer's marker of a locked drag and a hand move are on samples (a stale fraction of that sample is dropped); a CCF computed or cleared later in that WF window drops them (U-23). | P1 |
| V-16 | **Markers off / on and Zoom: full reset in the VMW raster** (GitHub issue #24), as in every plot (U-2, U-3): a double-click in the raster hides this window's markers — the V markers, the WF window's H pair and the row markers (V-12) — and the next one shows exactly those again (a locked V marker comes back locked); a new marker drag in the meantime drops the hidden ones. Hiding is one Undo / Redo step; hidden markers are none in a session (as U-25). `As time` stays on while the V markers are hidden and works again with them (TS unchanged); once the hidden markers are dropped (a new marker drag, in VMW or WF) and no V pair remains (an H or row-marker drag) it goes off as without markers; a new V pair keeps it and TS follows N × the new dT (V-8). A double-click in the WaveForm mode with nothing shown brings the hidden row markers back too (also rows hidden alone). Undo of a hide brings a locked V marker back locked. A double-click on the X / Y scale still resets only that axis (V-11). The `Zoom: full reset` button (red ✕, at the left of the bottom row, as in WaveForm's lower toolbar; always enabled, as in the other windows) sets X = 0…TS (the TS of the header field) and Y = the current `Y scale - N` preset; the rows' position, TS, the strobe step and the markers stay. | P1 |

---

## 9. Demodulators (bit stream preparation)

### 9.1 FSK‑2 demodulator
| ID | Requirement | Pri |
|---|---|---|
| D-1 | Input: discriminator output (WF). Br is set manually (Enter) or from a measurement. Zero-beat lines along the X axis serve for coarse symbol timing adjustment. | P0 |
| D-2 | Coarse phasing slider and fine phase. **Automatic phase synchronization** (on by default). | P0 |
| D-3 | "Decision line" (threshold): above = 1, below = 0. Display of levels at the synchronization point, which makes it possible to identify C4FM. | P0 |
| D-4 | Double half-wave detector (for "stressed" FSK and C4FM). | P1 |

### 9.2 Universal MFSK demodulator
| ID | Requirement | Pri |
|---|---|---|
| D-10 | Number of levels 2…256 (FSK‑2 as a special case). The main markers are placed on the outermost levels; additional marker lines are drawn between them. | P0 |
| D-11 | The outermost levels are not limited by the markers (wider capture range). | P0 |
| D-12 | Output: symbols per code map (32 symbols by default; maps for FSK‑2 and MFSK‑4/8/16) or HEX with an "x" separator. | P0 |
| D-13 | Eye diagram at small symbol timing offset (in SA it was in the universal demodulator). | P1 |
| D-14 | Stream inversion, differential decoding, dibit mapping (APCO‑25 preset per the C4FM standard, levels in order of increasing frequency: −1800→11, −600→10, +600→00, +1800→01; the map from the SA article "0→10, 1→00, 2→01, 3→11" refers to SA's own level numbering and is set as a custom one) and inversion check. SA did not have this, and the author referred users to external viewers. | NEW |

### 9.3 Count freqs (MFSK frequency grid estimate)
| ID | Requirement | Pri |
|---|---|---|
| D-20 | From the WF histogram: two H‑markers on the outermost channels. A marker is locked by right-clicking its triangle (green → red); only one can be locked. | P0 |
| D-21 | Vertical zoom 0.5…0.01 Hz/pixel and a slider, so that both outermost channels fit in the window. | P0 |
| D-22 | Result: grid size from 4 to ~400 frequencies (not the number of occupied channels). Works when 20–30 % of the channels are present. If the signal went through the phase detector, Δf is shown as well. | P0 |
| D-23 | Visual check of the result (grid overlaid on the histogram) and manual correction. The SA author had planned this. | NEW |

### 9.4 Other
| ID | Requirement | Pri |
|---|---|---|
| D-30 | Bit viewer: raster display of the stream with variable line width, period and sync word search. The SA author had planned it. | NEW |
| D-31 | GMSK/MSK/GFSK: estimate of BT and modulation index, spacing (MSK: Br/2, GFSK ≈ 0.6–0.7 Br). | NEW |
| D-32 | AOF and Count freqs work together on real MFSK: (1) Count freqs snaps each marker to the nearest histogram line within 25 % of that line's spacing (a weak extreme channel beyond the outermost strong line counts too) and reports the snapped values; it fails only when no line is near, naming the marker, its value and the nearest line, or when the histogram has no distinct lines. (2) AOF's quality threshold is adaptive by default: 0.8, relaxed to 0.7, 0.6, 0.5 while fewer than 25 % of the blocks reach it; the value used is shown (GUI: Auto check box and "used q ≥ …"; CLI: `Quality:` line / JSON `quality`); an explicit `--min-quality` (Auto off) is fixed. (3) Every `sa … --json` command exits non-zero on failure, as in text mode (the JSON, `"ok": false`, is still printed). (4) `sa count-freqs --from-aof --f LO:HI` runs AOF, the phase detector on the same band and Count freqs between AOF's extreme tones in one report. | NEW |

---

## 10. OFDM module (the key unique part of SA)

### 10.1 Correlation triangle (CT) search
| ID | Requirement | Pri |
|---|---|---|
| O-1 | **Find CT**: 2‑D search for LS/LG/LU by CP correlation (the "magic triangle"). Expected time 4–6 s. Can be stopped at any moment. | P0 |
| O-2 | Search range: **MinBr/MaxBr** (Hz) or min/max in samples. Number of symbols (40 by default; below 40 the field is highlighted in red). Long LS symbols up to 32000 samples. | P0 |
| O-3 | **Results table**: each row is a candidate (Am — triangle amplitude, SR, LU, LG, LS, Br, Shift, K). Sorting by Am (default) or by K. Double-click opens the constellations. | P0 |
| O-4 | **Triangle map** with autoscale (20–30 samples/pixel) and a yellow LU marker. The marker is placed on the "good" (left, rising) side. Only positive triangles are shown. | P0 |
| O-5 | Moving the triangle by samples (arrows) and **by symbols** (click between the slider and the arrows). "Symbols" slider. Correctness is checked like this: the triangle does not move when stepping by symbols or when changing the number of symbols. | P0 |
| O-6 | **review/browse** mode (default): a 1024-sample monitoring window with a slider for choosing the start point. | P0 |
| O-7 | The green marker can be moved from the keyboard (in dynamic mode). | P1 |
| O-8 | **Survey** (on when the window opens): a slider runs through the fragment in units of the longest LS of the search range (LS of MinBr); above it, the spectrum of the Find CT window at the slider (Symbols × LS of MinBr samples; SizeFFT selectable), so that the user sees where a preamble tone ends and the OFDM band begins. Read-outs as in SA: Min Br‑LS / Max Br‑LS (the LS of each end of the Br range), **Total LS** (fragment length in LS of MinBr) and **Current LS** (window start in the same unit). The slider (◀ ▶, the wheel) sets the start of the Find CT search; the triangle map, its stepping and ADP then start there. Find CT switches Survey off; ticking it again returns to it. A window opened with the document's LU/LG starts without Survey. | P0 |
| O-9 | Option "Centre on click" (off by default): a click on the triangle map also scrolls the map so that the clicked point is in the centre ("move the triangle to the cursor"). | P2 |

### 10.2 ADP / Get Br for OFDM
| ID | Requirement | Pri |
|---|---|---|
| O-10 | **ADP**: recheck of CT, precise Br (2–3 iterations, blocks of 20–30 symbols, configurable, minimum 6–8), shift of the signal to the optimal frequency position, bringing the triangle to positive polarity. | P0 |
| O-11 | Output: Br, number of channels, frequency offset (Hz, e.g. +22.0018), LU/LG/LS, Shift = Fd/LU, Br = Fd/LS. The offset is refined from the channel values (M-th power or pilots): the rotation is known modulo Br/(2M) and with an ambiguity of m·K·Br (shift of the channel grid by m bins), so the candidate from the lattice nearest to the CP estimate is taken only if it is unambiguous (the next candidate is farther than 3 × the CP uncertainty); otherwise the CP value is output. `offset_method` shows which method was used; both values are output with uncertainty (k = 2). K can be assumed exact ("Assume K", e.g. a Magic K chosen in Calculator K / List of K, or `sa ofdm adp --assume-k 17/64`): then the lattice uses this K as exact, and the method is labeled "assuming K = n/d"; the unconditional CP value is output alongside; a K that contradicts the measured LU/LS by more than 4σ is rejected with a warning; if other fractions fall within the same 4σ window (Magic K or denominator ≤ 2·LS), the lattice is solved for them too, the uncertainty is widened to the spread of the answers, and a warning is output that the data cannot distinguish these K. Assuming K is done explicitly (the "Assume this K" button), the state is shown next to the ADP button, and the result has a yellow "unverified" badge and the unconditional CP value. OFDM structure reliability: Reliable / Weak (Am 0.35–0.50 or unstable triangle) / None (Am < 0.35) with a warning. | P0 |

### 10.3 K calculator (and OCG calculator)
| ID | Requirement | Pri |
|---|---|---|
| O-20 | **List of K**: enumeration of SRnew = Br·n in the range [SR, 2·SR], discarding odd LU and unlikely candidates (300 → ~100). Ranked list of K with sorting. | P0 |
| O-21 | Reference of known "Magic K" values (WinDRM 1/4, DRM 1/9, CIS‑12 2/3, MIL‑188‑110B‑39 17/64, TANDEM 59/256, CIS‑45 7/8, 3/8…) with a hint on a match. | P0 |
| O-22 | Calculator: from Shift and Br (or K), output LU/LG pairs (only even LU, LU from N to 3N). A fractional LG indicates inaccuracy. | P0 |
| O-23 | "Resample to Fd = LS·Br" button (fractional SR) and repeating the analysis with one button. Comparison of Br before and after (error < 0.0005 %). | P0 |

### 10.4 Channel analysis
| ID | Requirement | Pri |
|---|---|---|
| O-30 | **FFT spectrum of the current symbol** ("FFT Size" field = LU): number and distribution of channels, pilots. A 10 px strip under the spectrum shows the channel line. A click in the spectrum selects the exact bin under the pointer, a channel or not (a preamble tone, a pilot outside the channel block), as in SA, and the constellations show that bin; a click on the channel strip selects the nearest channel; ←/→ step through the channels (from a non-channel bin: the nearest channel below / above); Home selects the lowest channel (SA's double-click sets the first line of the channel range, O-38, and no longer selects the lowest channel, which would scroll a zoomed view away). The bars are in dB relative to the strongest bin of the shown symbol (the top 60 dB at full view) with a level scale (ticks, dB) at the left edge; Alt + wheel / Alt + pinch zooms the levels around the pointer's level (U-10; at least 0.5 dB over the plot height, inside 0…−60 dB), a double-click on the level scale or Zoom: full reset shows the whole range; the level zoom is kept across symbol stepping and playback and reset with the channel zoom (an analysis over other bins, another LU). The red label of the selected bin ends with its level in the same units (`…, -1.1 dB`). | P0 |
| O-31 | **Constellations in channels**: two boxes side by side, absolute (left) and relative v(k)·v*(k−1) (right), with the same symbols, Each / Start+ and range; both stay visible in a narrow window (they shrink). Stepping symbol by symbol. | P0 |
| O-32 | **Dynamic display**: "Each" = N (every N-th symbol) and "Start +" = offset 0…N‑1, to search for service or pilot symbols (e.g. a scattered pilot every 3 symbols), applied to the static constellations and to the playback (O-39). Changing them during playback starts it again at First. | P0 |
| O-33 | Manual and **virtual** frequency shift (unlimited, the signal is not physically moved) to stop the constellation from rotating. Synchronization to a pilot tone. | P0 |
| O-34 | Identification of channel modulation (PSK/QAM/DQPSK/DPSK) and of models A/B/C (how the pilots are formed). | P1 |
| O-35 | Pseudo‑OFDM (MT‑63, OFDM without CP): classic analysis via the spectrum, ACF, envelope and the formula BW = (N‑1)·dF + 2·Br. | P1 |
| O-36 | Automatic frequency and phase tracking by pilots, a "channels × symbols" matrix (heatmap of phases/amplitudes). | NEW |
| O-37 | **Symbol-by-symbol stepping** on the Channels tab: ◀ ▶ next to the Symbol slider, PgUp/PgDn (also while the slider has the focus), ←/→ on the focused slider, the wheel over the stepping controls and ⌘/Ctrl + wheel over the constellation each move by exactly one symbol (LS), clamped at the first and last symbol; a read-out "symbol k / N" with the time of the symbol's useful part in the document. The symbol's spectrum and the matrix cursor follow, and so do the constellations while First follows the current symbol (O-39; a fixed First stays). The channel keys (←/→, Home/End without focus) and the triangle stepping by counts and symbols (O-5) are unchanged. | P0 |
| O-38 | **Manual channel range** on the spectrum of the current symbol, as in SA: a double-click on a bin sets the first line (magenta while alone, red once the second exists), a click sets the second, yellow line (the click still selects the bin under it for the constellation, whether or not it is a detected channel; a click on the channel strip selects the nearest channel). Read-outs as SA's: `CH_Up = n, Freq = f` (the higher line), `CH_Down = n, Freq = f` (the lower), `CH_Sel = Up − Down + 1, dFreqs = (Up − Down)·Δf`; before a selection 0 / 0 / 1 / 0. Frequencies as the channel frequencies (bin·Δf + virtual shift). The lines follow zoom and pan, survive symbol stepping, are saved in sessions and are cleared by a result of another LU. A manual check of the automatic channel count. | P1 |
| O-39 | **Constellation playback and symbol range**, as SA's Show / Break with the requested second handle: First and Last symbols (◀ ▶, "current", "end"; clamped to the analysed symbols, First ≤ Last; defaults the current and the last symbol). First follows the current symbol until First is edited or Show is pressed, and again after "current"; editing only Last keeps it following; without playback the boxes show First…Last. **Show** plays the selected channel from First to Last, one shown symbol (Each / Start+) per step at a speed in symbols/s (1…5000, default 300 — SA's pace, which measures about 270…320 symbols/s in a recording of SA; the field drags in steps proportional to the value; a session keeps its stored speed), accumulating the points in both boxes; the current symbol (its spectrum, the matrix cursor, "symbol k / N") follows; it stops at Last (or starts again with Loop); **Break** stops and keeps the points; Show again starts at First. Another channel, Each, Start+ or range during playback starts the accumulation again. Frame-rate independent (elapsed time × speed, at most 300 symbols per frame), repaints only while playing, points appended incrementally. Saved in sessions; screenshot keys `first`, `last`, `play_to`, `speed`. | P0 |

---

## 11. Test signal generator (in SA this is a separate program, OCG)

| ID | Requirement | Pri |
|---|---|---|
| GEN-1 | Synthesis of PSK‑N, QAM, FSK/MFSK (up to MFSK‑N), MSK/GMSK (BT), OFDM (N channels, spacing, Br, LU/LG/CP, pilots), with added noise (SNR). Needed for verifying the tools and for training. | P1 |
| GEN-2 | Saving to WAV or I/Q and opening directly in the analyzer. | P1 |

---

## 12. Other

| ID | Requirement | Pri |
|---|---|---|
| X-1 | Built-in help (in SA the help was a separate PDF) and interactive tours: SA had demo clips with automatic control of the interface and a "Demo" menu. | P1 |
| X-2 | Hotkeys (SA had almost none: Space — stop demo, Enter — confirm Br, keyboard — OFDM marker). Provide a full set of macOS keyboard shortcuts and menu commands. | NEW |
| X-3 | Undo / operation history (a "window → derived window" graph). | NEW |

> **Note on X-3 (M7 implementation):** Undo/Redo covers the operation graph (new windows, Reopen), closing windows (one or a branch), moving V/H-markers and sonogram settings (SizeFFT, Shear, WinF, Image…). Br, Sc, carrier and n-Ary are not undone: they are written by the program (measurements, ADP) and are tied to the session's shared Br/Sc values.
| X-4 | Do **not** copy SA licensing (HW‑ID key, free/full). | — |

**User suggestions (GitHub issue #6)**

| ID | Requirement | Pri |
|---|---|---|
| U-1 | Remove DC offset: an operation (with Undo, CLI `sa op dc`) subtracts the exact mean of the recording (compensated sum in f64; I and Q separately for I/Q). Only 0 Hz, no transient and no phase shift. "Remove DC offset" checkbox in the Open file window (off by default); Info shows the removed offset. | P1 |
| U-2 | Double-click in the plot area resets the markers in all windows with markers (sonogram, WF, spectrum, etc.). | P1 |
| U-3 | "Zoom: full reset" button (full view) in every window with zoom. | P1 |
| U-4 | An operation result opens with the zoom and time segment of the source window (if applicable to the result). | P1 |
| U-5 | Markers on the scale: dragging between two markers moves both, on a marker — only that marker, elsewhere — a new pair. | P1 |
| U-6 | More visible scrollbar thumbs (contrast, outline, grip lines, minimum length 18 pt; 16 pt height for the sonogram); window frame 4 pt. | P2 |
| U-7 | Large files (a step toward F‑8): a file larger than 300 MB opens a segment selection window — start and duration (s, also shown as h:mm:ss), Start / Previous / Next / End, a bar for the whole file (click/drag). The segment is read directly from its location in the file (WAV, raw, SigMF). The title and Info show the segment; sessions and Reopen read the same segment. | P1 |
| U-8 | "Waveform" checkbox to the right of Info in the sonogram (off by default): a waveform strip under the sonogram with shared V‑markers and a shared time axis. | P1 |
| U-9 | Time-based windows (WF, Waveform strip, FSK trace, OFDM review) at high zoom draw the signal with sinc interpolation (Kaiser window, ±32 samples, exact at the samples); \|I+jQ\| from the interpolated I and Q. Display only. | P2 |
| U-10 | Uniform wheel behavior in all plots: scrolling (wheel / trackpad) pans; X zoom around the pointer — pinch or ⌘/Ctrl + wheel. Panning does not go past the edges of the signal (except the sonogram, where past the end of the signal there is a black field, as in SA). Double-click on the scale = full view. | P1 |
| U-11 | OFDM ▸ Channels: with the pointer over the tab, ←/→ — previous/next channel, Home/End — the outermost ones; channel zoom with the wheel around the pointer, a scrollbar, the channel bin number when it fits, a "show all channels" button. | P2 |
| U-12 | Options ▸ Theme: System (default) / Light / Dark, remembered in settings.json; `--theme` on the command line takes precedence. Options ▸ Bright icons: brighter panel buttons (background and glyph) in both themes. | P2 |
| U-13 | V markers stay on screen when scrolling, as in SA: Options ▸ Markers stay on screen when scrolling (on by default, remembered in settings.json; off = markers keep their times). In the sonogram (and its Waveform strip), Harmonics and WF / ACF / CCF windows any pan of the time axis (scroll bar, wheel / trackpad, middle-drag) moves both V markers by the same Δt: they keep their screen place and dT; at the record's ends the pair stops, keeping dT. In the Spectrum window the same holds for its Fl/Fu markers on pans of the frequency axis (wheel / trackpad, middle-drag): both move by the same Δf keeping their screen place and dF, and stop at the ends of the spectrum keeping dF (they are that window's own markers, outside Undo). Zooming never moves markers. A right click on a V marker (line or ▼ triangle, also on the time scale) fixes it (red; one per window, no popup): it keeps its time during pans and is the anchor of the next left drag; a right click frees it, and a freed marker off screen (shown as a red mark at the edge) returns to its screen place at the time it was fixed. Marker moves from pans are not Undo steps; a pan shifts the shared markers once. The plot's top band (▼ triangles) works as the time scale, its left (▶ triangles) and right bands as the frequency scale (U-5 grabs: on a triangle → that marker, between the markers → both move; elsewhere in a band a press is a plain plot press, so a rectangle can start at the very edge); in WF the top band likewise. As in SA a marker is moved only by its triangle or on a scale: a press on a marker line inside the plot is a press on the empty plot (new pair; cursor Crosshair) — sonogram, Harmonics, WF (also its H level lines, by their ▶ triangles), Spectrum Fl/Fu (on the scale); the Waveform strip (no triangles) always sets a new pair. A fixed marker never moves by any drag or modifier. | P1 |
| U-14 | One mouse-cursor rule in every plot window: Crosshair where a click/drag sets markers or a selection; ResizeHorizontal on a V marker's triangle or near it on a scale, ResizeVertical on an H marker's / level line's triangle or near it on a scale (over a marker line inside the plot: Crosshair, U-13), the same while dragging one marker; Grab on a scale between two markers (a drag moves both), Grabbing while dragging a pair or panning; NotAllowed over a fixed/locked (red) marker that cannot be dragged; PointingHand over clickable items (OFDM channels and matrix cells, PhasePlane carrier peaks); default elsewhere. Cursors only for interactions the window already has, and only while the pointer is over that window's plot. | P1 |
| U-15 | Wide resample / shift value fields (GitHub issue #11): field 24 of the sonogram lower toolbar (new SR for R, Δf for S) shows a value of the form `-nnnnnnnnnn.nn` (14 characters) and every value of its list (up to 16 characters, 6 decimals) without scrolling, in the normal and the compact bar; its width follows the font's glyph width, its ▼ list is at least as wide. The same for the other frequency value fields (Harmonics Carrier, Correction of BR). | P2 |
| U-16 | Frequency read-outs with two or three decimals (GitHub issue #12): every frequency and rate read-out of the GUI (Info overlay Fu/Fc/Fl/dF/S/Br/Sc, cursor read-outs, Spectrum Fl/Fu/dF and peak list, Count freqs, Harmonics lines, PhasePlane F / Carrier / BR, FSK/MFSK dem, AOF, OFDM bands and channels, Measurement of Freq label) shows at least 2 decimals with trailing zeros kept, 3 for quantities typically below 100 Hz (S, tone spacing) or precision measurements, Br up to 3 (33.33 by default as in SA); number fields never round a value left without editing; values already shown with more decimals on purpose (Measurement of Freq, ADP, Hz/bin, ENBW, OFDM Br / Fd) keep them; sample rates stay exact. One shared formatting helper. Axis tick labels and the `sa` CLI output are unchanged. | P2 |
| U-17 | Spectrum of the V fragment from the sonogram (GitHub issue #8): a Spectrum button in the sonogram's lower toolbar (not an SA function; SA's spectrum viewer is PhasePlane's spectrum mode), left of 13 (xⁿ), opening the Spectrum window as Tools ▸ Spectrum (which stays; enabled by the same rule). The Spectrum window's Fl/Fu follow the source's H markers one way: on opening Fl/Fu = H markers (when on); while open, every change of the H markers (drag, new selection, Undo/Redo, scale drag) sets Fl/Fu to them; H markers off keep Fl/Fu; Fl/Fu moved in the spectrum stay until the next H change and never move the H markers; a pair hidden by a double-click (U-2) stays hidden with the new values; U-13 pan-follow unchanged; a new pair wholly outside the view scrolls the view to it (5 % padding). Zoom to H and the peak list use the latest H band (H off keeps it); the peaks are picked again from the computed spectrum (background job, no new FFT) once the H markers stop moving, and the list's hint shows the band. Non-finite H values are ignored. Both axes are the signal frequency in Hz (I/Q: two-sided, negative frequencies included), so the values are copied unchanged. Sessions keep the saved Fl/Fu and the latest H band until the H markers change after the restore. | P1 |
| U-18 | "Load full file" check box in the Open a segment dialog (U-7; GitHub issue #6): ticked, the segment controls and the bar are disabled and Open loads the whole file as a normal (non-segment) document, for WAV, raw/SDR and SigMF files of any size, as a cancellable job with progress. Next to it the decoded memory the whole file needs; above the 600 MB decoded budget a warning ("Needs 3.20 GB of memory; the program may become slow or run out of memory."), above 3/4 of the computer's physical memory (where it can be found without new dependencies: macOS, Linux) a stronger warning; the box stays enabled. Off every time the dialog opens. Sessions, Undo of a close and Reopen of such a document read the whole file again without the dialog. The CLI reads whole files unless `--start`/`--duration` are given. | P2 |
| U-19 | A window made by an operation (Copy fragment, filters, shifts, resample, detectors…, and the Harmonics (X^N) window) opens with the sonogram display settings of the window it came from: SizeFFT, Shear, WinF (Kaiser β), Image / Top / ALC, automatic level and range, palette, HRes, smooth drawing. SizeFFT and Shear are taken over in samples as in the source (Size/k stays Size/k, SizeFFT 1024 stays 1024), so a result with another sample rate (X^N, Resample, I/Q → Real, Shift & resample) shows the signal stretched by that rate ratio; a short result gets a smaller SizeFFT that fits it (at most a quarter of its length, never below 64), and Shear stays Size/k when that still holds, else it becomes an explicit Shear in samples. A fixed Top is kept only for operations that keep the levels (Copy, filters, band keep / remove, shifts, resample, I/Q ↔ Real, Shift & resample, Correction of BR); other results open with the automatic level. The U-4 time span applies when the durations match, otherwise SA's time scale (one FFT column per pixel) with the inherited Shear. Results made from module windows (WF, PhasePlane, OFDM, demodulators) take the document's sonogram window settings. Redo, Reopen and sessions restore the window's own saved settings; Lag results (ACF / CCF) keep their own view. | P1 |
| U-20 | FSK-2 / MFSK demodulator level display, dragging as in SA: the vertical mapping is frozen from the press to the release (the dragged ▶ marker / line moves exactly with the pointer, no runaway rescaling; values clamped to the visible range; after the release the range is kept while the lines fit it, else derived from the lines again); the pick is made at the press position (▶ markers ±7 pt in the 16-pt left strip and the level-number column, inner lines ±6 pt there and ±4 pt across the plot, FSK-2 decision line ±6 pt; nearest wins); a press in the left strip / number column between the two ▶ (not on a line) drags all levels together (Grab / Grabbing cursor); lines keep their order and at least 6 pt between neighbours, less for dense MFSK (half the mean spacing of M lines over the display, ≥ 1 pt; repeated drags do not shrink it) (no collapse); a click without motion changes nothing; the decision line wins a tie; lines on top of each other are separated by the drag direction (up: the topmost, down: the lowest); a ▶ marker scales the inner lines proportionally between the markers; the demodulation runs once on the release, not during the drag; the same rules (frozen Y range) in the signal trace plot; an "Equal spacing" button next to the level count. | P1 |
| U-21 | Scales in WaveForm, ACF / CCF and Harmonics (GitHub issue #13): the WF window shows an X scale under the plot (time, as the sonogram's time scale) and a Y scale left of it (amplitude in the signal's units; Hz after the phase detector), following pan / zoom, `vzoom` and the right scroll bar's offset; in the ACF window (lag mode) X is the lag in ms and Y the correlation value; a CCF drawn over the signal (W-7) gets its own correlation labels inside the plot at its right edge, in the CCF colour, and the read-out adds the CCF value at the pointer. Ticks and labels as the sonogram's scales (`nice_ticks` / `time_ticks`, strip sizes, font, colours, light / dark theme, about one Y tick per 64 pt in both); one unit / notation per axis, as many decimals as the grid needs (also sub-µs grids at high sample rates and the ±1e-7 range of a constant signal), every label distinct; a label too long for its strip loses its unit or is left out, never clipped; a tick's value is the cursor read-out at its position (the read-out shows enough decimals to resolve a pixel). Options ▸ Show scales (check box, on by default, remembered in settings.json) switches them in every such window at once; off = the layout without scales. The X scale works the V markers as the top band (U-5: on a marker that marker, between the markers both, elsewhere a new pair; a locked marker anchors, U-13), a right click on a marker there (un)locks it, a double-click on either scale = full view (U-10), the wheel over the scales as over the plot; no other scale actions (no axis zoom / pan / reset by the mouse). The Harmonics (X^N) window is a sonogram body and keeps its time and frequency scales (frequency relative to the Carrier field), independent of the option. Window images (Export image, screenshot mode) include the scales when shown. | P2 |
| U-22 | Sonogram lower toolbar in a narrow window (GitHub issue #16): when the icon row does not fit, its horizontal scroll bar is placed below the icons (never over them) and drawn in the program's style (the classic bar with arrows and the light-green thumb, track per light / dark theme) instead of egui's floating dark bar. The bar is shown, and takes height, only while the row overflows (a wide window looks as before); no blinking at the boundary width. A sideways wheel / trackpad swipe over the toolbar still scrolls it; the compact toolbar below 1250 points is unchanged. | P2 |
| U-23 | Peak snapping in the ACF / CCF window (GitHub issue #15): a `Peak` button in the WaveForm lower toolbar, enabled in the ACF window (lag mode) and in a WF window with a CCF overlay (and V markers), moves each V marker to the highest local maximum of the shown correlation (ACF curve, or the CCF curve) within ±12 screen pixels of it (at least ±3 samples); a locked (red, U-13) marker and, in the ACF, a marker at lag 0 do not move, a marker never lands on the other one, no local maximum in the window = no move. Shift held while a one-marker drag is released snaps that marker by the same rule. Sub-sample refinement: parabolic interpolation through the 3 samples around the peak; the marker stays on the sample, the refined position is kept with it (until it is moved by hand; it rides with U-13 pans; saved in sessions) and used by the Info overlay (`lag1`, `lag2`, `dlag` with ≥ 4 decimals of ms, enough for 1/1000 sample, `S` with 6 decimals), the read-out after Peak, the ACF peak list (refined lag and 1/lag, e.g. `106.6669 ms`) and VMW opened from the window (TS and `As time` = the refined Δt). Accuracy: within 1e-3 sample of the true peak for a smooth correlation peak. Refinements are dropped when the CCF overlay is replaced / cleared or the lag signal is rebuilt, and on a one-sided U-13 pan for the marker that moved. The direct ACF → VMW handoff (the ACF window's `- VMW -`) is V-9. | P1 |
| U-24 | RRC filter in the WaveForm window and the LPF / RRC switch, as in SA 6.2.1.4 (GitHub issues #17, #18): top toolbar `LPF [value] <== RRC [α] [slider]`; the arrow button is the filter switch (`<==` = LPF active, `==>` = RRC active, the inactive side greyed); a click on the `LPF` / `RRC` caption selects that filter (no change when it is already active — a deliberate deviation from SA's help, which calls the caption a switch); in RRC mode the value combo is the RRC's Br (default: the global Br at open, as the LPF cut-off) and α (0.05…1, default 0.5) is enabled. The lower-toolbar run button reads `▶LPF` / `▶RRC`; RRC = a zero-phase root-raised-cosine matched filter (sps = SR/Br, max(16, ⌈4/α⌉) symbols capped at 65 537 taps, group delay compensated: no time shift; DC gain 1, Hz scale kept; a Br below SR/4096 — 16 symbols would not fit — is refused: "Br too low for this sample rate: resample (decimate) first") whose result opens a new WF document (`op = rrc`, `br`, `rrc` = α; Undo / Redo / sessions / `sa op rrc`). The old `<==` function (raise the window of the signal before the WF processing chain) is a back icon next to `▶LPF` / `▶RRC` ("Back to the signal before the filter"); RRC results are part of that chain. Filter type, Br and α are saved in sessions (older sessions load as LPF). | P1 |
| U-25 | H markers in the phase-detector WaveForm window, as in the sonogram: a WF window on a Hz scale (phase-detector output) has its own pair of H markers (the output's frequency axis, not the document's sonogram H markers); none on open, they appear only when the user selects: a left-drag rectangle in the plot sets V and H in one motion (an axis moved ≤ 3 pt keeps its markers: flat drag = only V, thin vertical drag = only H, click = nothing); Shift + left-drag or right-drag → a new H pair, V stay; the ▶ triangles of the left band: on a triangle that marker moves, between the two both move (dF kept), elsewhere a plain press; the right band works as the Hz scale (no triangles there); a left drag on the Hz scale works the same (elsewhere a new pair); a press on a marker line inside the plot is a press on the empty plot (U-13); right click on a ▶ triangle fixes / frees it (D-20; a press on the fixed marker's triangle or its place on the Hz scale does nothing, every other H drag moves the other marker); a double-click hides this window's V and H markers, the next one shows them; Undo / Redo cover H-marker changes. With the markers set, Info shows `Fu`, `Fc`, `Fl`, `dF` (0.01 Hz) and `Hz/pix`; Sum's histogram, Count freqs and the FSK / MFSK dem levels use this one pair (merged with Sum's H markers). Sessions keep the markers; older sessions load without them. A plain WaveForm keeps its behaviour (H markers only in Sum, set by Shift- / right-drag). | P1 |
| U-26 | Input filter of the FSK-2 / MFSK demodulator, as in SA 6.2.1.4 (spec §5.4): the top-bar group `RRC` check box + editable value combo (always enabled; preset list + the dem's Br; follows the dem's Br — at open and after later BR edits — until edited by hand, the `(Br)` entry makes it follow again), under it α field + slider (0.05…1, default 0.5, greyed while RRC is unchecked, as in SA 6.2.6.7). Unchecked = zero-phase LPF (W-3 Butterworth, one pass) with the value as cut-off, 1 Hz…0.49·Fd (the IIR's limit, so the label is the cut-off used); checked = the U-24 zero-phase RRC matched filter with the value as Br, 5 Hz…Fd/2 (a Br below SR/4096 — 16 symbols would not fit — is refused with "Br too low for this sample rate: resample (decimate) first"). Lower bar: `▶F` runs the filter on the dem's initial input (the phase-detector output it was opened with; only the V fragment plus the filter's margin is filtered and kept, with its offset — no full-length copy; identical to a whole-record filter inside the fragment; the LPF can be stopped inside a pass) as a cancellable job with progress (no stop button, as in SA: `↺` stops a running filter), then the dem re-demodulates the filtered signal (no time shift, Hz scale kept); a second `▶F` replaces the first filter (not cumulative); `↺` returns to the initial input. The text panel shows `Filter: RRC Br 75.00, α 0.50` / `Filter: LPF 1200.00 Hz` while applied. Switching the check box re-clamps the value to the new mode's range. I/Q input: the whole group is greyed ("I/Q input: not available"). The check box, value (and whether it was edited by hand), α and the filtered state are saved in sessions (the filter runs again on load before the demodulation; older sessions load unfiltered with the value = Br). CLI: `sa demod fsk2\|mfsk --input-filter lpf=F\|rrc=BR[,ALPHA]`. | P1 |
| U-27 | H markers in the ACF / CCF result window (lag mode), as SA's WF-type ACF window: the window's own pair of H markers with the U-25 mouse handling — none on open; a left-drag rectangle in the plot sets V and H in one motion (an axis moved ≤ 3 pt keeps its markers); Shift + left-drag or right-drag → a new H pair, V stay; the ▶ triangles of the left band and the correlation (Y) scale move one marker (on it) or both (between, A-B kept), elsewhere a new pair; right click on a ▶ triangle fixes / frees it (D-20); a double-click hides / shows this window's V and H markers (locks kept); Undo / Redo cover them, sessions keep them. Values are ACF levels (Y units, normalized correlation); with the markers set Info shows `A` (upper), `B` (lower), `A-B` and `B/A`, the latter with `10·log10(B/A)` dB when both are positive (as many decimals as resolve a pixel, ≥ 4). The peak list, the V-marker read-out (Δlag, 1/Δlag), Peak snapping (U-23; Shift at the release of a V drag; Shift at the press is an H drag) and `- VMW -` keep working; Sum, Count freqs and FSK dem stay unavailable in lag mode; the signal WF is unchanged. | P2 |
| U-28 | WaveForm and VMW as in SA 6.2.6.7 (user screenshots): (a) every WF window (a plain signal too, not only a Hz scale (U-25) or the ACF (U-27)) has its own pair of H markers (▶ at the left edge, lines across the plot) with the U-25 mouse handling — none on open; left-drag rectangle V × H (an axis moved ≤ 3 pt keeps its markers); Shift + left-drag or right-drag a new H pair (Shift held only at the release of a V drag still snaps it, U-23); the ▶ band and the Y scale move one marker or both, elsewhere a new pair; right click on a ▶ fixes / frees it (D-20); double-click hides / shows V and H (locks kept); Undo / Redo, sessions. Sum's histogram, Count freqs and FSK dem use this one pair (Sum's own H handling is gone; right-drag in Sum still sets the pair, popup → Count freqs). Info shows H values only on a Hz scale (`Fu Fc Fl dF Hz/pix`) and in the ACF (`A B A-B B/A`); a plain WF shows the markers without values (SA browse mode: "values of horizontal markers are not displayed"; Info = `t1 t2 dT S Br`). (b) The VMW top row ends with an `Info` check box (`[S n] [Y scale - n] As time … WaveForm TS … Info`) bound to the window's one Info flag (shared with WF, kept in sessions); on: `dT`, `S = 1/dT`, `TSs = 1/TS`. (c) The WF LPF list is SA's `Fr 5, Fr 10, Fr 20, Fr 35, Fr 50, Fr 75, Fr 100, Fr 200, Fr 300, Fr 600, Fr 800, Fr 1200, Fr 2400, Fr 4800, Fr 9600` (items below Fd/2; the `(Br)` item and the cycles stay). (d) The VMW step list is SA's `S 1, S 10, S 20, S 40, S 80, S 150, S 300, S 500, S 800, S 1000` (any step 1…1000 can still be typed). | P1 |
| U-29 | CCF overlay controls (GitHub issue #21 "CCF pink trace"): while a CCF is drawn over the signal (W-7), the WF's ▲▼ / ▼▲ and Alt + wheel zoom the pink CCF trace vertically (its own zoom 1…10⁴ and centre; the wheel keeps the CCF value under the pointer in place; the right-edge CCF labels and the read-out's `CCF` value follow), not the signal, which keeps its scale; a double-click on the CCF labels at the right edge returns it to ±1 (I/Q 0…1); a new CCF starts at ±1; with the CCF cleared the buttons act on the signal again. The back icon (U-24): while a CCF is shown the first press only clears it (as popup `Clear CCF`, with its U-23 peak refinements; tooltip "Clear the CCF …"), the next press raises the signal before the filter as before. The CCF overlay is not part of sessions or Undo, so neither is its zoom or its clearing. | P2 |
| U-30 | ACF and the phase detector open a sonogram first, as in SA 6.2.6.7: ACF (15, and the WF window's ACF button) and the phase detector (17, sonogram toolbar and Functions menu) open their result as a sonogram document like every other function (U-19 display inheritance kept; an ACF does not take the source's time view, its axis is a lag). The document's WaveForm (popup ▸ Wave Form module) opens in the mode of its operation: an ACF document → the ACF window (lag ms, peak list, Peak, - VMW -, H markers with A/B, U-27); a phase-detector document → Hz scale (U-25). CCF stays an overlay on the source's WF (W-7, U-29); AOF and the FSK demodulator's own phase detector are unchanged. Sessions saved earlier (body `lag` / `wave`) restore as those windows; a saved ACF sonogram's WF restores in lag mode. Screenshot `--open acf` opens the ACF window over its sonogram. | P2 |

> **Note on U-2 / U-10:** double-click in the plot area resets the markers, double-click on the scale gives the full view; this way the gestures do not conflict.

> **Note on X-1 (implementation):** Help ▸ User Guide… shows `docs/USER_GUIDE.md` (embedded via `include_str!`): table of contents, section search, links, Back. F1 / ? and the "Help on this window" item in the window title menu open the section for the current window. Help ▸ Tours: First steps, PSK/QAM, FSK/MFSK, OFDM — following the §13 scenarios on `sa-gen` signals generated when the tour starts; a step is checked against the program state or performed with the "Do it for me" button. Screenshot mode: `--show help [--help-section SLUG]`, `--tour NAME --tour-step N`.

**Auto-classifier (GitHub issue #10)**

| ID | Requirement | Pri |
|---|---|---|
| K-1 | Classifier core (`sa_analysis::classify`): one quick report on a V × H selection — occupied bandwidth (−3 dB / −10 dB / 99 %) and band edges, Br with its confidence, carrier Fc or the tones (count, spacing, frequencies, shift, h), n-Ary, OFDM N / Δf / symbol rate / LU / LG, PRF or chirp rate — and the most probable class with a ranked list of the others, each with a confidence 0…1 and the evidence (which tool said what). Classes: noise / no signal, CW, analog (AM, SSB / voice-like), FSK-2, MFSK (N tones), MSK/GMSK, PSK (BPSK, QPSK, 8-PSK…; OQPSK as "MSK/OQPSK-like" where it cannot be told from MSK), QAM, CP-OFDM, parallel multitone (VFT, pseudo-OFDM comb), pulsed / radar (pulse trains, chirps), noise-like / spread, unknown. An explicit, documented rule set over a feature vector (no trained model): cheap features of the averaged spectrum and of the analytic signal (floor, in-band SNR, active band, flatness, lines, envelope kurtosis, on/off activity, level spread, frequency-centroid sweeps), then the existing tools only where the features make them relevant — ADP always, X^N `--auto` for a single-carrier hump, AOF for a near-constant envelope, Find CT + ADP for OFDM for a wide Gaussian-like line-less band, pseudo-OFDM for a comb. Cancellable with progress; the result (with the feature vector and the tools' summaries) is serde-serialisable; stage timings reported. A 60 s mono selection at 8–48 kHz classifies in a few seconds (release). | NEW |
| K-2 | Automatic selection when no V / H markers are given: the band = the occupied band of the strongest signal in the averaged spectrum (regions above the floor, comb-like neighbours merged, a narrow signal inside a receiver's noise passband found by a second pass); the segment = the most active stretch of at most 30 s (configurable), silence and a steady-tone lead-in skipped. What was chosen is reported. Explicit markers always win. | NEW |
| K-3 | CLI `sa classify FILE [--t A:B] [--f LO:HI] [--max-segment S] [--json]` with the usual input options: text with a top line `Class: PSK-8 (0.82)`, the parameters, the ranked alternatives with their evidence, the tools not run and the timings; `--json` the full result including the feature vector. Exit code 1 only on failure (unreadable file, a fragment shorter than 256 samples, a `--t` that is empty or lies entirely past the end of the file, all samples non-finite); an "unknown" answer is a result. A `--t` longer than `--max-segment` (any positive length, also below 1 s) is cut to its most active stretch and reported as an automatic segment. | NEW |
| K-4 | Confidence rules: never a high confidence for a guess. Every class gets a support from its defining evidence; a class without its *specific confirmation* is capped at 0.45, so a wrong unconfirmed answer stays ≤ 0.45 as for ADP (B-2). The confirmations: PSK / QAM — ADP's clock (≥ 0.5) agrees with the X^N Br, and the X^N carrier is not on a tone of an AOF grid (≥ 3 tones) at least 0.9 Br apart whose tones share the blocks (the line an MFSK with h ≥ 1 leaves on a tone); FSK-2 / MFSK — AOF's tones with an ADP clock (≥ 0.5), MFSK tones on a regular grid, and, when X^N found a PSK line, a tone spacing tied to Br (a multiple of Br/2, h within 0.05) or a clean FSK (AOF good in ≥ 90 % of the blocks, corrected kurtosis ≤ 1.05); never with a tone at the carrier of a PSK that dominates the AOF blocks (on X^N's carrier line with at least twice the blocks of any other tone, or an odd tone set's middle tone with ≥ 50 % of the blocks at the span centre: the carrier dwell of a rect-pulse PSK; FSK tones share the blocks, so a spurious X^N carrier on an FSK tone does not count); two tones (FSK-2, MSK from the shift) only when they explain the −3 dB width (≤ 1.6 × the shift for h < 0.75; a wider hump is an MFSK whose outer tones AOF missed, or a PSK hump); MSK — a confident ADP clock (≥ 0.5) at the X^N line pair's Br (or Br/2, the OQPSK symbol rate; not 2·Br) with a constant envelope (corrected kurtosis below 1.08) and no AOF tone at the pair's carrier with at least twice the blocks of every other tone (at most 3 tones; a low-BT GMSK has balanced tones there) and, when AOF resolves two tones (good blocks ≥ 50 %), not more than 0.65 Br apart (an FSK-2 with h 0.74 also shows an X⁴ pair; at a low SNR AOF may under-measure an MSK's h, so there is no lower bound), or a shift of Br/2 against a confident ADP Br (h within 0.1 of ½ with an ADP clock other than Envelope (MFSK or Square), 0.05 with an Envelope clock, no dominant AOF tone at a PSK carrier as for FSK, and the two tones explaining the −3 dB width); half of ADP's Br is never used, so an MSK on which ADP locks at 2·Br is reported as FSK-2 with h ≈ ¼ (a known recall loss); a rect-pulse OQPSK with a constant envelope can be told from MSK only by its carrier dwell, so "MSK/GMSK" is an accepted answer for it; MSK/OQPSK-like — the X^N pair with ADP's Br and a clearly varying envelope (corrected kurtosis ≥ 1.16) at an SNR ≥ 10 dB; CP-OFDM — ADP for OFDM rates the triangle Reliable (or Weak); multitone — the comb's keying clocked by ADP on the envelope (≥ 0.5); pulsed — an ADP PRF with gating in the envelope, or linear sweeps; CW — X^N "only a tone" or one line with ≥ 90 % of the power and nothing else above the floor; analog — AM sidebands mirrored about the carrier on a fragment of at least 0.5 s (a shorter spectrum is too coarse: a digital signal's main lobe reads as a carrier with sidebands); noise — an in-band SNR below 1 dB with no structure; noise-like — never. The confidence is the support reduced by the rival that costs the most (`s·(1 − κ·min(1, s_rival/s))`, κ ½ for an unrelated rival, ¼ for a related one); below 0.3 the answer is "unknown", with a confidence of at least 0.3, so no class listed after it shows more. | NEW |
| K-5 | GUI (stage 2, planned): Tools ▸ Classify on the window's selection as a background job, the report in a results window, the measured Br / carrier / n-Ary / shift written to the document's parameters (G-5) on request. | NEW |

---

## 13. Typical analysis scenarios (UX to preserve)

Below is the workflow from the articles. The interface must keep these chains short: the result of one step immediately serves as the input of the next.

### 13.1 General method
1. **Recording quality check** in WF: overload, clipping, DC, asymmetry, compression/AGC, coarse quantization. A mistake at this step makes the whole analysis unreliable.
2. **Sonogram**: set up the FFT, window and range. Find the signal with V/H‑markers, estimate the bandwidth (C) and durations (D/E).
3. **Preparation**: fragment copy, band downshift, filter, resampling to SR ≈ BW·(2.5…4). Do not "embellish" the source with filters unless necessary.
4. **Symbol rate**: envelope (classic and modified detectors), Measurement of Freq, ADP, verification by two methods.
5. **Modulation class**: frequency histogram (FSK/MFSK) → symbol-rate line in the envelope (PSK/QAM) → X^N (PSK order, carrier) → ACF (a second maximum due to the CP indicates OFDM).
6. **Detailed analysis**: PhasePlane, ISD corrector, AOF, demodulators, OFDM module.
7. **Output**: bit stream and parameters for an external decoder.

### 13.2 PSK/QAM (QAM‑16 example)
Estimate Fc from the spectrum → symbol rate by two methods → the frequency histogram rules out FSK → X^4: two lines, choose a carrier hypothesis → PhasePlane (degree 4) → after PLL lock the constellation stabilizes → the ISD corrector restores the constellation → "transitions" mode shows that the extra points are not connected to the main constellation, i.e. they are equalizer training symbols → corrector with degree 12 → save, compare with the original.

### 13.3 Unknown modem (Chinese serial modem)
Split into fragments and compare their sonograms → the OFDM hypothesis is rejected by ACF and envelope (there is a symbol-rate line) → FSK is ruled out by the phase detector → corrector in AM mode with the "PSK class" hypothesis and a known symbol rate → after 4–5 passes PSK is visible at the 8th power → check WF at the first power and compare with the original.

### 13.4 FSK/MFSK
Fragment copy → band downshift → SR reduction → Br (ADP or manual) → phase detector → WF (LPF, scale, offset) → Count freqs (grid size) → MFSK demodulator (markers on the outermost levels, lines fitted to the levels) → bit stream. For C4FM/APCO‑25: FSK‑2 at the synchronization point, prefiltering (soft LPF cycles, RRC α=0.2), dibit mapping and inversion check.

### 13.5 PSK angle measurement
Check the tool on a synthesized signal → n‑Ary, PLL Medium for acquisition → Slow (or n=1) → if the absolute constellation is chaotic, look at the relative one → Angles mode → angle histogram (asymmetry is visible in the histogram but not on the plane).

### 13.6 OFDM with CP
Reduce SR, shift the signal down (leave 2–3 empty channels on each side) → V‑fragment without pauses → Find CT → choose the triangle with the maximum Am → marker on the left slope → ADP → Br, LU/LG, offset → K = LG/LU, List of K or the reference → Fd = LS·Br, fractional resampling → repeat and cross-check (LU/LG match, Br error < 0.0005 %) → triangle stability checks → double-click opens the channel constellations → Each/Start+ for service symbols → virtual shift until the constellation stops rotating → model A/B/C and channel modulation.

### 13.7 GMSK vs OQPSK
Spectrum (main lobe width: MSK ≈1.5·Br, GMSK ≈ Br, sidelobes −25/−40/−70 dB) → two lines at the 2nd harmonic spaced by Br (a necessary but not sufficient condition) → eye diagram → phase plane (GMSK is "round", OQPSK is "square"). The analysis is better done on I/Q or IF rather than on the audio (baseband) output.

---

## 14. Reference test signals (for acceptance tests)

| Signal | Parameters |
|---|---|
| QAM‑16 (2008_21_12_fm.wav) | Fc ≈1336 Hz, X^4 |
| VDL‑2 | PSK‑8, Br 10500, bandwidth ≈17 kHz, I/Q |
| PakNet | GFSK, Br 8000, bandwidth ≈12 kHz, ACF 108/27 ms |
| TETRAPOL | GMSK BT≈0.25, Br 8000, ACF 20 ms |
| DCF77 | symbol rate ≈646 Hz, carrier ≈1493 Hz, angle ±15° |
| WinDRM | Br 37.495728, 51 channels, LU 172/LG 43 at SR 8062 |
| MIL‑188‑110B‑39 | Br 43.298284, LS 162, K 17/64 |
| CIS‑12 | Shift 200, Br 120, LU/LG 36/24 at Fd 7200 |
| DRM | Br ≈37.6, Shift 41.66, K 1/9 |
| BUL DIPLO 8‑tone | 240.18 Baud, 8 frequencies, step ≈242 Hz |
| JT65A | grid of 66 frequencies (Count freqs) |
| test2.wav (OCG) | 30 channels π/4‑DQPSK, Shift 80, Br 66.66, SR 6400, LU 80/LG 16 |

The generator (§11) must reproduce synthetic versions of all these signals so that the tests do not depend on external files.

---

## 15. Open questions (original materials needed)
- The exact algorithms of the "modified amplitude detector", ADP, the ISD corrector and the 2‑D CT search are not described in the sources. They will have to be designed from scratch and checked against the reference signals.
- The full SA help in PDF (`sa_help.rar`) and the video demos have not been read. They are worth downloading and checking against this list.
- `sa_full.exe` in the directory is a packed Delphi application; interface strings cannot be extracted from it. It can be run via CrossOver/Wine to take screenshots of the windows.
