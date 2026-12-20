//! Helpers for the plot windows: min/max decimation of long series to the screen resolution,
//! small formatting utilities, and the **one wheel / trackpad behaviour of every plot** (U-10,
//! with U-2 / U-3):
//!
//! * plain wheel / two-finger scroll pans along X (vertical and horizontal scroll both pan;
//!   Shift + wheel is a horizontal scroll) — [`read_wheel`], [`nav_range`];
//! * pinch, or ⌘/Ctrl + wheel, zooms X around the pointer; Alt/Option + wheel (or + pinch)
//!   zooms Y where a plot has a zoomable Y;
//! * panning stays inside the signal ([`clamp_range`]; the sonogram keeps SA's black area past
//!   the end, see [`crate::view_state`]);
//! * a double-click on a scale gives the full view; a double-click in the plot area turns that
//!   window's markers off / back on (U-2; each window does it with [`crate::markers::toggle`]);
//! * the "Zoom: full reset" button ([`zoom_reset_button`]).
//!
//! The egui_plot windows (Spectrum, AOF, FSK trace, OFDM review) get all of it through
//! [`nav_plot`], which switches egui_plot's own scroll / zoom / double-click reset off.

use eframe::egui;

/// Block size of the first pyramid level.
const BASE: usize = 64;
/// Ratio between pyramid levels.
const FAN: usize = 8;

/// Min/max pyramid of a series: level `k` holds the min and max of blocks of `64·8ᵏ` samples.
/// [`Pyramid::range`] answers "min and max of samples `[a, b)`" in `O(levels·8)` block reads
/// (plus at most 64 raw samples at each end), so a waveform of 10⁹ samples can be drawn per
/// pixel column at any zoom without scanning it. Memory ≈ 1/8 of the `f32` series.
#[derive(Debug, Clone, Default)]
pub struct Pyramid {
    levels: Vec<Level>,
}

#[derive(Debug, Clone)]
struct Level {
    block: usize,
    min: Vec<f32>,
    max: Vec<f32>,
}

impl Pyramid {
    /// Build from `len` values `get(i)` (NaN/inf ignored).
    pub fn build(len: usize, get: impl Fn(usize) -> f32) -> Pyramid {
        let mut levels = Vec::new();
        let nb = len.div_ceil(BASE);
        if nb == 0 {
            return Pyramid { levels };
        }
        let (mut min, mut max) = (Vec::with_capacity(nb), Vec::with_capacity(nb));
        for b in 0..nb {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for i in b * BASE..((b + 1) * BASE).min(len) {
                let v = get(i);
                if v.is_finite() {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            min.push(lo);
            max.push(hi);
        }
        levels.push(Level {
            block: BASE,
            min,
            max,
        });
        while levels.last().is_some_and(|l| l.min.len() > FAN) {
            let prev = levels.last().expect("non-empty");
            let n = prev.min.len().div_ceil(FAN);
            let mut min = Vec::with_capacity(n);
            let mut max = Vec::with_capacity(n);
            for b in 0..n {
                let r = b * FAN..((b + 1) * FAN).min(prev.min.len());
                min.push(
                    prev.min[r.clone()]
                        .iter()
                        .copied()
                        .fold(f32::INFINITY, f32::min),
                );
                max.push(
                    prev.max[r]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max),
                );
            }
            levels.push(Level {
                block: prev.block * FAN,
                min,
                max,
            });
        }
        Pyramid { levels }
    }

    /// Min and max of samples `[a, b)`; `raw(i)` reads one sample. `None` for an empty range
    /// or only non-finite values.
    pub fn range(&self, a: usize, b: usize, raw: &dyn Fn(usize) -> f32) -> Option<(f32, f32)> {
        let (lo, hi) = self.rec(self.levels.len(), a, b, raw);
        (lo <= hi).then_some((lo, hi))
    }

    fn rec(&self, k: usize, a: usize, b: usize, raw: &dyn Fn(usize) -> f32) -> (f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        if a >= b {
            return (lo, hi);
        }
        if k == 0 {
            for i in a..b {
                let v = raw(i);
                if v.is_finite() {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            return (lo, hi);
        }
        let l = &self.levels[k - 1];
        let fa = a.div_ceil(l.block);
        let fb = b / l.block;
        if fa >= fb {
            return self.rec(k - 1, a, b, raw);
        }
        for j in fa..fb.min(l.min.len()) {
            lo = lo.min(l.min[j]);
            hi = hi.max(l.max[j]);
        }
        let (l1, h1) = self.rec(k - 1, a, fa * l.block, raw);
        let (l2, h2) = self.rec(k - 1, fb * l.block, b, raw);
        (lo.min(l1).min(l2), hi.max(h1).max(h2))
    }
}

/// Samples read per column by the preview of [`decimate`] without a pyramid.
pub const PREVIEW_READS: usize = 4;

/// Polyline of a series (sample `i` at `x = x0 + i·dx`) for the visible x range with about
/// `px` columns: the raw samples when at most `2·px` are visible, otherwise a min/max zig-zag
/// per column (every overload spike stays visible). `y_map` is applied to the values.
///
/// Without a pyramid (still being built) the columns are a **strided preview**: at most
/// [`PREVIEW_READS`] evenly spaced samples per column, so a frame never scans the whole
/// series (spikes between the read samples may be missed until the pyramid is ready).
#[allow(clippy::too_many_arguments)]
pub fn decimate(
    len: usize,
    x0: f64,
    dx: f64,
    (xmin, xmax): (f64, f64),
    px: usize,
    raw: &dyn Fn(usize) -> f32,
    pyr: Option<&Pyramid>,
    y_map: &dyn Fn(f64) -> f64,
) -> Vec<[f64; 2]> {
    if len == 0 || dx.is_nan() || dx <= 0.0 || xmax.is_nan() || xmin.is_nan() || xmax <= xmin {
        return Vec::new();
    }
    let i0 = (((xmin - x0) / dx).floor().max(0.0) as usize).min(len - 1);
    let i1 = ((((xmax - x0) / dx).ceil() + 1.0).max(0.0) as usize).clamp(i0 + 1, len);
    let count = i1 - i0;
    let px = px.max(16);
    if count <= 2 * px {
        return (i0..i1)
            .map(|i| [x0 + i as f64 * dx, y_map(f64::from(raw(i)))])
            .collect();
    }
    let mut out = Vec::with_capacity(2 * px);
    for c in 0..px {
        let a = i0 + c * count / px;
        let b = (i0 + (c + 1) * count / px).max(a + 1);
        let mm = match pyr {
            Some(p) => p.range(a, b, raw),
            None => {
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                let step = (b - a).div_ceil(PREVIEW_READS).max(1);
                for i in (a..b).step_by(step) {
                    let v = raw(i);
                    if v.is_finite() {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                (lo <= hi).then_some((lo, hi))
            }
        };
        if let Some((lo, hi)) = mm {
            let x = x0 + (a + b) as f64 * 0.5 * dx;
            let (lo, hi) = (y_map(f64::from(lo)), y_map(f64::from(hi)));
            if c % 2 == 0 {
                out.push([x, lo]);
                out.push([x, hi]);
            } else {
                out.push([x, hi]);
                out.push([x, lo]);
            }
        }
    }
    out
}

/// Max-pooled polyline of a spectrum (bin `k` at `f0 + k·df`) for the visible range: peaks
/// (lines) stay visible when there are more bins than pixels.
pub fn max_pool(
    db: &[f32],
    f0: f64,
    df: f64,
    (xmin, xmax): (f64, f64),
    px: usize,
    y_map: &dyn Fn(f64) -> f64,
) -> Vec<[f64; 2]> {
    let len = db.len();
    if len == 0 || df.is_nan() || df <= 0.0 || xmax.is_nan() || xmin.is_nan() || xmax <= xmin {
        return Vec::new();
    }
    let i0 = (((xmin - f0) / df).floor().max(0.0) as usize).min(len - 1);
    let i1 = ((((xmax - f0) / df).ceil() + 1.0).max(0.0) as usize).clamp(i0 + 1, len);
    let count = i1 - i0;
    let px = px.max(16);
    if count <= 2 * px {
        return (i0..i1)
            .map(|k| [f0 + k as f64 * df, y_map(f64::from(db[k]))])
            .collect();
    }
    (0..px)
        .map(|c| {
            let a = i0 + c * count / px;
            let b = (i0 + (c + 1) * count / px).max(a + 1);
            let (k, v) =
                db[a..b]
                    .iter()
                    .enumerate()
                    .fold((a, f32::NEG_INFINITY), |acc, (j, &v)| {
                        if v > acc.1 { (a + j, v) } else { acc }
                    });
            [f0 + k as f64 * df, y_map(f64::from(v))]
        })
        .collect()
}

// ------------------------------------------------------------------ frequency readouts (U-16)

/// Fewest decimals of any frequency / rate readout in the GUI (U-16).
pub const HZ_DEC: usize = 2;
/// Decimals of a quantity typically below 100 Hz (Br, shift, AFC, tone spacing, S = 1/dT) or
/// of a precision measurement (U-16).
pub const HZ_DEC_FINE: usize = 3;

/// A frequency or rate readout (U-16): `dec` decimals but never fewer than [`HZ_DEC`],
/// trailing zeros kept so readouts line up (`1800.00`); `-` when not finite; never `-0.00`.
/// A caller asking for more decimals (Hz/bin, ENBW, Measurement of Freq) keeps them.
pub fn fmt_freq(v: f64, dec: usize) -> String {
    if !v.is_finite() {
        return "-".into();
    }
    let dec = dec.max(HZ_DEC);
    let s = format!("{v:.dec$}");
    match s.strip_prefix('-') {
        Some(rest) if rest.bytes().all(|b| b == b'0' || b == b'.') => rest.to_string(),
        _ => s,
    }
}

/// A frequency or rate readout with up to `max_dec` decimals but at least [`HZ_DEC`]: zeros
/// past the second decimal are dropped (`1200.00`, `1199.90139`).
pub fn fmt_freq_upto(v: f64, max_dec: usize) -> String {
    let s = fmt_freq(v, max_dec);
    match s.find('.') {
        Some(dot) => {
            let keep = dot + 1 + HZ_DEC;
            let trimmed = s.trim_end_matches('0');
            s[..trimmed.len().max(keep)].to_string()
        }
        None => s,
    }
}

/// [`fmt_freq`] with an explicit sign for positive values (`+12.500`; zero has none).
pub fn fmt_freq_signed(v: f64, dec: usize) -> String {
    let s = fmt_freq(v, dec);
    if v.is_finite() && !s.starts_with('-') && s.bytes().any(|b| (b'1'..=b'9').contains(&b)) {
        format!("+{s}")
    } else {
        s
    }
}

/// [`fmt_freq`] followed by ` Hz` (`-` alone when not finite).
pub fn fmt_hz(v: f64, dec: usize) -> String {
    if v.is_finite() {
        format!("{} Hz", fmt_freq(v, dec))
    } else {
        "-".into()
    }
}

/// Up to `dec` decimals without trailing zeros.
pub fn trim_num(v: f64, dec: usize) -> String {
    let s = format!("{v:.dec$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

// ------------------------------------------------------------------ sinc reconstruction (U-9)

/// Time plots (WF, the sonogram's Waveform strip, the FSK trace, the OFDM review) draw the
/// band-limited reconstruction ([`sa_dsp::sinc`]) when one sample is at least this many points
/// wide; below it the samples are joined by straight lines (or min/max-decimated). Display
/// only.
pub const SINC_PX_PER_SAMPLE: f64 = 4.0;

/// `true` when `samples` visible samples drawn over `px` points call for the reconstruction.
pub fn wants_sinc(samples: f64, px: f64) -> bool {
    samples.is_finite() && samples > 0.0 && px / samples >= SINC_PX_PER_SAMPLE
}

/// A series read sample by sample (`get(i)`).
pub type SampleFn<'a> = &'a dyn Fn(usize) -> f32;

/// Which trace of a reconstruction ([`SincScratch::points`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SincPart {
    /// The series (real), or I.
    I,
    /// Q (needs the Q series in [`SincScratch::eval`]).
    Q,
    /// `|I + jQ|` from the reconstructed I and Q.
    Mag,
}

/// Most grid points per sample.
const MAX_SUB: usize = 512;

/// The reconstruction of a view (U-9) and its buffers, kept by a view between frames: once
/// they have grown to the plot width the reconstruction itself allocates nothing.
///
/// The evaluation grid has `sub = ⌈points per sample⌉` points per sample and starts at a
/// sample, so **every sample position is a vertex** of the drawn line and has exactly the
/// sample's value (the line goes through the samples).
#[derive(Debug, Default, Clone)]
pub struct SincScratch {
    i: Vec<f32>,
    q: Vec<f32>,
    has_q: bool,
    /// First sample of the grid and grid points per sample.
    n0: i64,
    sub: usize,
    /// The points of the last [`SincScratch::points`] / [`sinc_points`] call:
    /// `[sample position, value]`.
    pub pts: Vec<[f64; 2]>,
}

impl SincScratch {
    /// Reconstruct `get` (and `q`, for I/Q) over the sample positions `(lo, hi)` widened to
    /// whole samples, clipped to `[clip.0, clip.1]` and to the series `[0, len − 1]`, with
    /// `px_per_sample` points per sample on screen.
    pub fn eval(
        &mut self,
        len: usize,
        get: SampleFn<'_>,
        q: Option<SampleFn<'_>>,
        (lo, hi): (f64, f64),
        clip: (f64, f64),
        px_per_sample: f64,
    ) {
        self.i.clear();
        self.q.clear();
        self.has_q = q.is_some();
        if len == 0 {
            return;
        }
        let lo = lo.max(clip.0).max(0.0).floor();
        let hi = hi.min(clip.1).min((len - 1) as f64).ceil();
        if !(lo.is_finite() && hi.is_finite()) || hi < lo {
            return;
        }
        let sub = if px_per_sample.is_finite() {
            (px_per_sample.ceil().max(1.0) as usize).min(MAX_SUB)
        } else {
            1
        };
        let m = (hi - lo) as usize * sub + 1;
        self.n0 = lo as i64;
        self.sub = sub;
        self.i.resize(m, 0.0);
        sa_dsp::sinc::sinc_fill_grid(len, get, self.n0, sub, &mut self.i);
        if let Some(q) = q {
            self.q.resize(m, 0.0);
            sa_dsp::sinc::sinc_fill_grid(len, q, self.n0, sub, &mut self.q);
        }
    }

    /// The points of one trace of the last [`SincScratch::eval`], left in `self.pts`.
    /// [`SincPart::Q`] / [`SincPart::Mag`] without a Q series give nothing.
    pub fn points(&mut self, part: SincPart) -> &[[f64; 2]] {
        self.pts.clear();
        let (n0, sub) = (self.n0 as f64, self.sub.max(1));
        let x = |j: usize| n0 + (j / sub) as f64 + (j % sub) as f64 / sub as f64;
        match part {
            SincPart::I => self.pts.extend(
                self.i
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| [x(j), f64::from(v)]),
            ),
            SincPart::Q if self.has_q => self.pts.extend(
                self.q
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| [x(j), f64::from(v)]),
            ),
            SincPart::Mag if self.has_q => self.pts.extend(
                self.i
                    .iter()
                    .zip(&self.q)
                    .enumerate()
                    .map(|(j, (&a, &b))| [x(j), f64::from(a.hypot(b))]),
            ),
            _ => {}
        }
        &self.pts
    }
}

/// [`SincScratch::eval`] and the points of `get` — or, with `q`, of `|get + j·q|` from the
/// reconstructed I and Q (U-9) — left in `scratch.pts`.
pub fn sinc_points(
    len: usize,
    get: SampleFn<'_>,
    q: Option<SampleFn<'_>>,
    range: (f64, f64),
    clip: (f64, f64),
    px_per_sample: f64,
    scratch: &mut SincScratch,
) {
    scratch.eval(len, get, q, range, clip, px_per_sample);
    scratch.points(if q.is_some() {
        SincPart::Mag
    } else {
        SincPart::I
    });
}

/// U-9 inside an egui_plot closure (FSK trace, OFDM review) whose X is `x = x0 + i·dx` for
/// sample `i`: `Some(points in plot coordinates)` when the view is zoomed in past
/// [`SINC_PX_PER_SAMPLE`], else `None` (draw the samples as before). The line passes through
/// every sample. The view of the last frame ± one span is covered, so this frame's pan or
/// zoom stays drawn; `used` receives the X bounds the decision was made on — pass it to
/// [`sinc_settle`] after the plot. The reconstruction reuses `scratch`, but the returned
/// `Vec` is new every frame: egui_plot takes ownership of its points.
#[allow(clippy::too_many_arguments)]
pub fn plot_sinc(
    pu: &egui_plot::PlotUi<'_>,
    len: usize,
    (x0, dx): (f64, f64),
    get: SampleFn<'_>,
    clip: (usize, usize),
    scratch: &mut SincScratch,
    used: &mut Option<(f64, f64)>,
) -> Option<Vec<[f64; 2]>> {
    let b = pu.plot_bounds();
    let (bx0, bx1) = (b.min()[0], b.max()[0]);
    *used = Some((bx0, bx1));
    let px = f64::from(pu.transform().frame().width());
    let bad = |v: f64| v.is_nan();
    if bad(dx) || bad(bx0) || bad(bx1) || dx <= 0.0 || bx1 <= bx0 || px <= 1.0 {
        return None;
    }
    let (s0, s1) = ((bx0 - x0) / dx, (bx1 - x0) / dx);
    if !wants_sinc(s1 - s0, px) {
        return None;
    }
    let span = s1 - s0;
    sinc_points(
        len,
        get,
        None,
        (s0 - span, s1 + span),
        (clip.0 as f64, clip.1.saturating_sub(1) as f64),
        px / span,
        scratch,
    );
    Some(scratch.pts.iter().map(|p| [x0 + p[0] * dx, p[1]]).collect())
}

/// After an egui_plot plot drawn with [`plot_sinc`]: when this frame moved the X bounds
/// (wheel, full view), draw once more so the reconstruction follows the new view.
pub fn sinc_settle(ui: &egui::Ui, used: Option<(f64, f64)>, now: &egui_plot::PlotTransform) {
    if let Some((a, b)) = used {
        let n = now.bounds();
        let eps = 1e-9 * (b - a).abs().max(1e-300);
        if (n.min()[0] - a).abs() > eps || (n.max()[0] - b).abs() > eps {
            ui.ctx().request_repaint();
        }
    }
}

// ------------------------------------------------------------------ wheel / trackpad (U-10)

/// Wheel / trackpad / pinch gesture of one frame over a plot (U-10).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wheel {
    /// Pan along X in points; > 0: the content moves right (the view goes to smaller X), as
    /// egui's scroll delta.
    pub pan: f32,
    /// Zoom factor along X around the pointer (> 1 zooms in); 1 = none.
    pub zoom_x: f64,
    /// Zoom factor along Y (Alt/Option + wheel or pinch; > 1 zooms in); 1 = none.
    pub zoom_y: f64,
}

impl Default for Wheel {
    fn default() -> Self {
        Wheel {
            pan: 0.0,
            zoom_x: 1.0,
            zoom_y: 1.0,
        }
    }
}

/// Speed of the Alt + wheel zoom: factor `exp(points · ALT_ZOOM_SPEED)`.
const ALT_ZOOM_SPEED: f64 = 0.003;

impl Wheel {
    /// `true` when the gesture does nothing.
    pub fn is_idle(&self) -> bool {
        self.pan == 0.0 && self.zoom_x == 1.0 && self.zoom_y == 1.0
    }
}

fn markers_on_screen_id() -> egui::Id {
    egui::Id::unique("sa_markers_on_screen")
}

/// Options ▸ Markers stay on screen when scrolling (U-13): the app sets it from the settings;
/// every time plot with V markers (sonogram and its Waveform strip, Harmonics, WF / ACF) and
/// the Spectrum window (Fl / Fu on frequency pans)
/// reads it through [`markers_on_screen`].
pub fn set_markers_on_screen(ctx: &egui::Context, on: bool) {
    ctx.data_mut(|d| d.insert_temp(markers_on_screen_id(), on));
}

/// Whether the V markers keep their screen position when the time axis pans (U-13, SA's
/// behaviour; on unless switched off). Off: they keep their times and ride with the signal.
pub fn markers_on_screen(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp(markers_on_screen_id()))
        .unwrap_or(true)
}

/// The shared gesture rule (U-10). `scroll` = egui's smooth scroll delta `[x, y]` (egui
/// already turns ⌘/Ctrl + wheel into `zoom` and Shift + wheel into a horizontal scroll),
/// `zoom` = egui's zoom delta (pinch, ⌘/Ctrl + wheel), `alt` = Alt/Option held.
/// Plain scroll pans X (both directions count), the zoom zooms X; with Alt both zoom Y.
pub fn wheel_from(scroll: [f32; 2], zoom: f32, alt: bool) -> Wheel {
    let d = scroll[0] + scroll[1];
    let d = if d.is_finite() { d } else { 0.0 };
    let zoom = if zoom.is_finite() && zoom > 0.0 {
        f64::from(zoom)
    } else {
        1.0
    };
    if alt {
        Wheel {
            zoom_y: zoom * (f64::from(d) * ALT_ZOOM_SPEED).exp(),
            ..Wheel::default()
        }
    } else {
        Wheel {
            pan: d,
            zoom_x: zoom,
            ..Wheel::default()
        }
    }
}

/// The gesture of this frame when `over` (the pointer is over the plot or its scales), else
/// nothing.
pub fn read_wheel(ui: &egui::Ui, over: bool) -> Wheel {
    if !over {
        return Wheel::default();
    }
    ui.input(|i| {
        wheel_from(
            [i.smooth_scroll_delta.x, i.smooth_scroll_delta.y],
            i.zoom_delta(),
            i.modifiers.alt,
        )
    })
}

/// Keep `(lo, hi)` inside `full` with a span of at least `min_span` (at most the full span):
/// a view past an end is moved back inside, not shrunk.
pub fn clamp_range((lo, hi): (f64, f64), full: (f64, f64), min_span: f64) -> (f64, f64) {
    let (a, b) = (full.0.min(full.1), full.0.max(full.1));
    let full_span = b - a;
    if !(lo.is_finite() && hi.is_finite()) || !(full_span > 0.0 && full_span.is_finite()) {
        return (a, b);
    }
    let span = (hi - lo)
        .abs()
        .clamp(min_span.max(0.0).min(full_span), full_span);
    // `b - span` can round one ulp below `a` when the span is the full span: never min > max
    // (f64::clamp panics).
    let lo = lo.min(hi).clamp(a, (b - span).max(a));
    (lo, lo + span)
}

/// Apply `w` to the visible X range `(lo, hi)` of a plot `width` points wide; `anchor` is the
/// pointer's fraction of the width (0 = left edge): the value under it stays put while
/// zooming. The result stays inside `full` with at least `min_span` (U-10).
pub fn nav_range(
    (lo, hi): (f64, f64),
    full: (f64, f64),
    min_span: f64,
    w: &Wheel,
    anchor: f64,
    width: f32,
) -> (f64, f64) {
    let (mut lo, mut hi) = clamp_range((lo, hi), full, min_span);
    if w.zoom_x != 1.0 && w.zoom_x.is_finite() && w.zoom_x > 0.0 {
        let a = if anchor.is_finite() {
            anchor.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let at = lo + a * (hi - lo);
        let span = ((hi - lo) / w.zoom_x).max(min_span);
        lo = at - a * span;
        hi = lo + span;
        (lo, hi) = clamp_range((lo, hi), full, min_span);
    }
    // A pan of the full view does nothing (shifting it and clamping back could round its
    // ends off the full range's by an ulp): the view covers the full range, or its span is
    // the full span to rounding.
    let (fa, fb) = (full.0.min(full.1), full.0.max(full.1));
    let full_view = (lo <= fa && hi >= fb) || (hi - lo) >= (fb - fa) * (1.0 - 1e-12);
    if w.pan != 0.0 && !full_view {
        let d = -f64::from(w.pan) / f64::from(width.max(1.0)) * (hi - lo);
        (lo, hi) = clamp_range((lo + d, hi + d), full, min_span);
    }
    (lo, hi)
}

/// Zoom in octave steps (U-10, FSK bits per pixel): `acc` collects `log2` of the zoom factors
/// of a gesture; every whole octave is returned as a step (+1 = one octave in) and removed
/// from `acc`.
pub fn octave_steps(acc: &mut f64, factor: f64) -> i32 {
    if factor.is_finite() && factor > 0.0 {
        *acc += factor.log2();
    }
    let n = acc.trunc();
    *acc -= n;
    n as i32
}

// ------------------------------------------------------------------ full view

/// Tooltip of the full-view button (U-3).
pub const ZOOM_RESET_TIP: &str = "Zoom: full reset (full view); also a double-click on a scale";

/// The "Zoom: full reset" button of every window with a zoom (U-3), in the style of SA's
/// lower toolbar (red ✕). Returns `true` when clicked.
pub fn zoom_reset_button(ui: &mut egui::Ui, enabled: bool) -> bool {
    let check = if enabled {
        Ok(())
    } else {
        Err("nothing to show yet".to_string())
    };
    crate::sa_icons::icon_button(ui, crate::sa_icons::Icon::ZoomReset, ZOOM_RESET_TIP, check)
        .clicked()
}

// ------------------------------------------------------------------ egui_plot windows

/// Extent and options of an egui_plot plot driven by [`nav_plot`].
#[derive(Debug, Clone, Copy)]
pub struct NavSpec {
    /// Memory key of the plot (its full-view request).
    pub id: egui::Id,
    /// The whole X range (the signal); the view never leaves it.
    pub full_x: (f64, f64),
    /// Smallest X span.
    pub min_span_x: f64,
    /// Alt + wheel zooms Y inside `Some(full Y range)`; `None` keeps Y as the plot sets it.
    pub full_y: Option<(f64, f64)>,
    /// Show the full view this frame (the window's full-reset button).
    pub full_now: bool,
}

/// What [`nav_plot`] returns: the plot's own response and its two scales (axis areas).
pub struct NavResponse<R> {
    pub plot: egui_plot::PlotResponse<R>,
    /// The X scale under the plot (click and drag; Spectrum markers, U-5).
    pub x_scale: egui::Response,
}

/// Screen rectangles `(x, y)` of the X and Y scales of an egui_plot widget: `whole` = the
/// widget (axes included), `frame` = the data area.
pub fn plot_scales(whole: egui::Rect, frame: egui::Rect) -> (egui::Rect, egui::Rect) {
    let x = egui::Rect::from_min_max(
        egui::pos2(frame.left(), frame.bottom()),
        egui::pos2(frame.right(), whole.bottom().max(frame.bottom())),
    );
    let y = egui::Rect::from_min_max(
        egui::pos2(whole.left().min(frame.left()), frame.top()),
        egui::pos2(frame.left(), frame.bottom()),
    );
    (x, y)
}

/// Show an egui_plot plot with the shared navigation (U-10, U-2): egui_plot's own scroll,
/// zoom, boxed zoom and double-click reset are off; the wheel pans / zooms X inside
/// `spec.full_x` ([`nav_range`]; a middle-drag pan is kept inside too), Alt zooms Y when
/// `spec.full_y` is set, a double-click on a scale (or `spec.full_now`) shows the full view,
/// a double-click in the plot is left to the caller (`plot.response.double_clicked()`: that
/// window's markers off / on, U-2).
///
/// **Assumption:** the plot keeps egui_plot's default axis placement — the X axis at the
/// bottom, the Y axis on the left ([`plot_scales`] takes the strips under and left of the
/// data area as the scales). A plot with `x_axis_position(Top)` / `y_axis_position(Right)`
/// would get empty or wrong strips (no scale double-click, no Spectrum scale drag). Every
/// caller (Spectrum, AOF, FSK trace, OFDM review) uses the defaults.
pub fn nav_plot<'a, R>(
    ui: &mut egui::Ui,
    plot: egui_plot::Plot<'a>,
    spec: NavSpec,
    add: impl FnOnce(&mut egui_plot::PlotUi<'a>) -> R + 'a,
) -> NavResponse<R> {
    let full_key = spec.id.with("nav_full");
    let whole_key = spec.id.with("nav_whole");
    let pending = ui
        .data_mut(|d| d.remove_temp::<bool>(full_key))
        .unwrap_or(false);
    let full = pending || spec.full_now;
    let last_whole: egui::Rect = ui
        .data(|d| d.get_temp(whole_key))
        .unwrap_or(egui::Rect::NOTHING);
    let layer = ui.layer_id();
    let plot = plot
        .allow_scroll(false)
        .allow_zoom(false)
        .allow_boxed_zoom(false)
        .allow_double_click_reset(false)
        .allow_axis_zoom_drag(false);
    let scope = ui.scope(|ui| {
        plot.show(ui, move |pu| {
            let (fx0, fx1) = spec.full_x;
            let valid = fx0.is_finite() && fx1.is_finite() && fx1 > fx0;
            if full && valid {
                pu.set_plot_bounds_x(fx0..=fx1);
                match spec.full_y {
                    Some((y0, y1)) if y1 > y0 => pu.set_plot_bounds_y(y0..=y1),
                    _ => pu.set_auto_bounds(egui::Vec2b::new(false, true)),
                }
            } else if valid {
                let ctx = pu.ctx().clone();
                let b = pu.plot_bounds();
                let cur = (b.min()[0], b.max()[0]);
                let frame = *pu.transform().frame();
                let hover = ctx.pointer_hover_pos();
                // Over the plot or its scales, in this window (not one on top of it).
                let over = hover.is_some_and(|p| {
                    (frame.contains(p) || last_whole.contains(p))
                        && ctx.layer_id_at(p) == Some(layer)
                });
                let w = if over {
                    ctx.input(|i| {
                        wheel_from(
                            [i.smooth_scroll_delta.x, i.smooth_scroll_delta.y],
                            i.zoom_delta(),
                            i.modifiers.alt,
                        )
                    })
                } else {
                    Wheel::default()
                };
                let anchor = hover.map_or(0.5, |p| {
                    f64::from((p.x - frame.left()) / frame.width().max(1.0))
                });
                let new = nav_range(cur, spec.full_x, spec.min_span_x, &w, anchor, frame.width());
                let eps = 1e-12 * (fx1 - fx0);
                if (new.0 - cur.0).abs() > eps || (new.1 - cur.1).abs() > eps {
                    let auto_y = pu.auto_bounds().y;
                    pu.set_plot_bounds_x(new.0..=new.1);
                    if auto_y {
                        pu.set_auto_bounds(egui::Vec2b::new(false, true));
                    }
                }
                if let Some((y0, y1)) = spec.full_y
                    && w.zoom_y != 1.0
                    && y1 > y0
                {
                    let a = hover.map_or(0.5, |p| {
                        f64::from((frame.bottom() - p.y) / frame.height().max(1.0))
                    });
                    let zy = Wheel {
                        zoom_x: w.zoom_y,
                        ..Wheel::default()
                    };
                    let ny = nav_range(
                        (b.min()[1], b.max()[1]),
                        (y0, y1),
                        (y1 - y0) * 1e-6,
                        &zy,
                        a,
                        frame.height(),
                    );
                    pu.set_plot_bounds_y(ny.0..=ny.1);
                }
            }
            add(pu)
        })
    });
    let whole = scope.response.rect;
    let plot = scope.inner;
    let frame = plot.response.rect;
    ui.data_mut(|d| d.insert_temp(whole_key, whole));
    let (xr, yr) = plot_scales(whole, frame);
    let x_scale = ui.interact(
        xr,
        spec.id.with("nav_x_scale"),
        egui::Sense::click_and_drag(),
    );
    let y_scale = ui.interact(yr, spec.id.with("nav_y_scale"), egui::Sense::click());
    if x_scale.double_clicked() || y_scale.double_clicked() {
        ui.data_mut(|d| d.insert_temp(full_key, true));
        ui.ctx().request_repaint();
    }
    NavResponse { plot, x_scale }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pyramid_matches_direct_min_max() {
        let v: Vec<f32> = (0..100_003)
            .map(|i| (i as f32 * 0.37).sin() * (i % 977) as f32)
            .collect();
        let p = Pyramid::build(v.len(), |i| v[i]);
        let raw = |i: usize| v[i];
        for &(a, b) in &[
            (0, 100_003),
            (5, 6),
            (63, 129),
            (1000, 77_777),
            (99_000, 100_003),
            (64, 4160),
        ] {
            let want = v[a..b]
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |m, &x| {
                    (m.0.min(x), m.1.max(x))
                });
            assert_eq!(p.range(a, b, &raw), Some(want), "{a}..{b}");
        }
        assert_eq!(p.range(10, 10, &raw), None);
        assert!(Pyramid::build(0, |_| 0.0).range(0, 0, &|_| 0.0).is_none());
    }

    #[test]
    fn decimation_keeps_spikes() {
        let mut v = vec![0.0f32; 1_000_000];
        v[543_210] = 1.0;
        let p = Pyramid::build(v.len(), |i| v[i]);
        let pts = decimate(
            v.len(),
            0.0,
            1.0,
            (0.0, 1e6),
            500,
            &|i| v[i],
            Some(&p),
            &|y| y,
        );
        assert!(pts.len() <= 1000);
        assert!(pts.iter().any(|p| p[1] == 1.0));
        // Zoomed in: raw samples.
        let pts = decimate(
            v.len(),
            0.0,
            1.0,
            (100.0, 200.0),
            500,
            &|i| v[i],
            None,
            &|y| y,
        );
        assert_eq!(pts.len(), 101); // samples 100..=200
        let s = max_pool(&[0.0, 5.0, 1.0, 2.0], 0.0, 1.0, (0.0, 3.0), 16, &|y| y);
        assert_eq!(s.len(), 4);
        assert_eq!(trim_num(1.500, 3), "1.5");
    }

    /// U-16: every frequency readout has at least two decimals, more on request.
    #[test]
    fn freq_readout_format() {
        assert_eq!(fmt_freq(1800.0, 0), "1800.00");
        assert_eq!(fmt_freq(1800.0, 2), "1800.00");
        assert_eq!(fmt_freq(33.3333, HZ_DEC_FINE), "33.333");
        assert_eq!(fmt_freq(1_199.901_39, 6), "1199.901390");
        assert_eq!(fmt_freq(-1962.0, 2), "-1962.00");
        assert_eq!(fmt_freq(-0.001, 2), "0.00");
        assert_eq!(fmt_freq(-0.0, 3), "0.000");
        assert_eq!(fmt_freq(f64::NAN, 2), "-");
        assert_eq!(fmt_freq(f64::INFINITY, 2), "-");
        assert_eq!(fmt_freq(-1_234_567_890.12, 2), "-1234567890.12");
        assert_eq!(fmt_freq_upto(1200.0, 5), "1200.00");
        assert_eq!(fmt_freq_upto(1_199.901_39, 5), "1199.90139");
        assert_eq!(fmt_freq_upto(33.3, 5), "33.30");
        assert_eq!(fmt_freq_upto(-0.000_001, 5), "0.00");
        assert_eq!(fmt_freq_upto(7.5, 1), "7.50");
        assert_eq!(fmt_freq_upto(f64::NAN, 5), "-");
        assert_eq!(fmt_freq_signed(12.5, 3), "+12.500");
        assert_eq!(fmt_freq_signed(-12.5, 0), "-12.50");
        assert_eq!(fmt_freq_signed(0.0001, 2), "0.00");
        assert_eq!(fmt_freq_signed(f64::NAN, 2), "-");
        assert_eq!(fmt_hz(1800.0, 1), "1800.00 Hz");
        assert_eq!(fmt_hz(0.5, 3), "0.500 Hz");
        assert_eq!(fmt_hz(f64::NAN, 3), "-");
    }

    /// U-10: one rule for every plot — scroll pans (both directions), pinch / ⌘-wheel zooms
    /// X, Alt zooms Y.
    #[test]
    fn wheel_gesture_rule() {
        let w = wheel_from([0.0, 30.0], 1.0, false);
        assert_eq!((w.pan, w.zoom_x, w.zoom_y), (30.0, 1.0, 1.0));
        // A horizontal scroll (trackpad, Shift + wheel) pans too.
        assert_eq!(wheel_from([-12.0, 0.0], 1.0, false).pan, -12.0);
        // Pinch / ⌘ + wheel: zoom X only.
        let w = wheel_from([0.0, 0.0], 1.25, false);
        assert_eq!((w.pan, w.zoom_x, w.zoom_y), (0.0, 1.25, 1.0));
        // Alt: the wheel and the pinch zoom Y, nothing pans.
        let w = wheel_from([0.0, 100.0], 1.0, true);
        assert_eq!(w.pan, 0.0);
        assert!(w.zoom_y > 1.3 && w.zoom_x == 1.0);
        assert!(wheel_from([0.0, 0.0], 1.0, false).is_idle());
        assert!(wheel_from([0.0, f32::NAN], f32::NAN, false).is_idle());
    }

    /// Panning and zooming never leave the signal; the value under the pointer stays put.
    #[test]
    fn nav_range_stays_inside() {
        let full = (0.0, 100.0);
        let pan = |p: f32| Wheel {
            pan: p,
            ..Wheel::default()
        };
        // A 100-point plot showing 10 units: 50 points = 5 units.
        let r = |w: &Wheel, a: f64| nav_range((40.0, 50.0), full, 1.0, w, a, 100.0);
        assert_eq!(r(&pan(-50.0), 0.5), (45.0, 55.0));
        assert_eq!(r(&pan(50.0), 0.5), (35.0, 45.0));
        // Clamped at both ends, the span kept.
        let w = pan(-500.0);
        assert_eq!(
            nav_range((85.0, 95.0), full, 1.0, &w, 0.5, 100.0),
            (90.0, 100.0)
        );
        let w = pan(500.0);
        assert_eq!(
            nav_range((5.0, 15.0), full, 1.0, &w, 0.5, 100.0),
            (0.0, 10.0)
        );
        // The full view stays exactly the full view, whatever the plot's width (VMW's X).
        for px in [1434.0, 1437.0, 1454.0] {
            for p in [-3000.0, 3000.0, -0.3] {
                assert_eq!(
                    nav_range((0.0, 1.0), (0.0, 1.0), 1e-3, &pan(p), 0.5, px),
                    (0.0, 1.0)
                );
            }
        }
        // Zoom in ×2 around the pointer at 1/4 of the width: 42.5 stays at 1/4.
        let z = |f: f64| Wheel {
            zoom_x: f,
            ..Wheel::default()
        };
        let (lo, hi) = r(&z(2.0), 0.25);
        assert!((lo - 41.25).abs() < 1e-12 && (hi - 46.25).abs() < 1e-12);
        // Minimum span.
        let (lo, hi) = r(&z(1000.0), 0.5);
        assert!((hi - lo - 1.0).abs() < 1e-12 && lo <= 45.0 && hi >= 45.0);
        // Zoom out past the signal: the full range.
        assert_eq!(r(&z(0.01), 0.9), full);
        // A range outside the signal is brought back; nonsense becomes the full range.
        assert_eq!(clamp_range((-20.0, -10.0), full, 1.0), (0.0, 10.0));
        assert_eq!(clamp_range((f64::NAN, 3.0), full, 1.0), full);
        assert_eq!(clamp_range((3.0, 3.0), full, 1.0), (3.0, 4.0));
        assert_eq!(clamp_range((3.0, 5.0), (1.0, 1.0), 1.0), (1.0, 1.0));
    }

    #[test]
    fn octaves_from_pinch_steps() {
        let mut acc = 0.0;
        // Small pinch steps add up to one octave.
        let mut n = 0;
        for _ in 0..10 {
            n += octave_steps(&mut acc, 2f64.powf(0.15));
        }
        assert_eq!(n, 1);
        assert!((acc - 0.5).abs() < 1e-9);
        assert_eq!(octave_steps(&mut acc, 0.125), -2);
        assert_eq!(octave_steps(&mut acc, f64::NAN), 0);
    }

    #[test]
    fn scales_of_an_egui_plot() {
        let whole = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(300.0, 200.0));
        let frame = egui::Rect::from_min_max(egui::pos2(40.0, 0.0), egui::pos2(300.0, 170.0));
        let (x, y) = plot_scales(whole, frame);
        assert_eq!(
            (x.left(), x.top(), x.right(), x.bottom()),
            (40.0, 170.0, 300.0, 200.0)
        );
        assert_eq!(
            (y.left(), y.top(), y.right(), y.bottom()),
            (0.0, 0.0, 40.0, 170.0)
        );
    }

    /// U-9: the line of the reconstruction passes through every sample (each integer
    /// position in the range is a vertex with the sample's value), stays inside the series
    /// and the clip range, and |I + jQ| comes from the interpolated parts.
    #[test]
    fn sinc_points_through_the_samples() {
        assert!(wants_sinc(100.0, 400.0));
        assert!(!wants_sinc(100.0, 399.0));
        assert!(!wants_sinc(0.0, 400.0));
        // A 0.4·fs tone: the worst case for a grid that misses the samples.
        let v: Vec<f32> = (0..64)
            .map(|i| (i as f32 * 0.8 * std::f32::consts::PI + 0.3).sin())
            .collect();
        let mut sc = SincScratch::default();
        for pps in [4.0, 5.3, 17.0, 64.0] {
            sinc_points(
                v.len(),
                &|i| v[i],
                None,
                (10.3, 30.7),
                (0.0, 63.0),
                pps,
                &mut sc,
            );
            for (n, &x) in v.iter().enumerate().take(32).skip(10) {
                let hit = sc.pts.iter().find(|p| p[0] == n as f64);
                assert_eq!(
                    hit.map(|p| p[1]),
                    Some(f64::from(x)),
                    "pps {pps}: sample {n} is a vertex"
                );
            }
            let sub = pps.ceil() as usize;
            assert_eq!(sc.pts.len(), 21 * sub + 1, "pps {pps}");
            assert!(sc.pts.windows(2).all(|w| w[1][0] > w[0][0]));
        }
        sinc_points(
            v.len(),
            &|i| v[i],
            None,
            (-10.0, 80.0),
            (0.0, 63.0),
            4.0,
            &mut sc,
        );
        assert_eq!(sc.pts.first().unwrap()[0], 0.0);
        assert_eq!(sc.pts.last().unwrap()[0], 63.0);
        sinc_points(
            v.len(),
            &|i| v[i],
            None,
            (10.0, 20.0),
            (12.0, 15.0),
            8.0,
            &mut sc,
        );
        assert!(sc.pts.iter().all(|p| p[0] >= 12.0 && p[0] <= 15.0));
        // A complex tone: constant magnitude; I, Q and |z| from one evaluation.
        let (re, im): (Vec<f32>, Vec<f32>) = (0..400)
            .map(|i| {
                let a = i as f32 * 0.9;
                (0.5 * a.cos(), 0.5 * a.sin())
            })
            .unzip();
        sc.eval(
            400,
            &|i| re[i],
            Some(&|i| im[i]),
            (150.0, 160.0),
            (0.0, 399.0),
            9.7,
        );
        assert!(
            sc.points(SincPart::Mag)
                .iter()
                .all(|p| (p[1] - 0.5).abs() < 1e-3)
        );
        let q = sc.points(SincPart::Q).to_vec();
        assert_eq!(q[0], [150.0, f64::from(im[150])]);
        assert_eq!(sc.points(SincPart::I)[10], [151.0, f64::from(re[151])]);
        sinc_points(0, &|i| v[i], None, (0.0, 1.0), (0.0, 1.0), 4.0, &mut sc);
        assert!(sc.pts.is_empty());
    }
}
