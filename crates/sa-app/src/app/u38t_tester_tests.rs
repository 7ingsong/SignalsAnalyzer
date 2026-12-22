//! Tester's workflow / edge-case tests of U-38 (GitHub #38), the busy indicator, on the whole
//! application (headless egui, injected clock, synthetic pointer events). Cases the
//! developer's suite does not cover:
//!
//! * defaults: a fresh app and an old settings.json without `busy` (indicator and sound off):
//!   a long job then shows no panel, keeps no notice and gives no alert, only the status text;
//! * Options ▸ Busy indicator / Sound when a long job finishes by real clicks, the round trip
//!   through settings.json;
//! * ETA through the app: a constant-rate job (exact from 3 s on), a job that speeds up and
//!   one that slows down (smoothed: no wild jumps), a job without progress (`—`);
//! * six jobs: three extra rows and "and 2 more"; Stop on a secondary row stops that job only;
//! * jobs the program cancels itself (Spectrum Recompute superseding the running one, a
//!   closed Spectrum window, Close All, a superseded window job) leave no notice;
//! * a failed job with a long error: the notice is cut to the panel and the whole text is on
//!   hover (Help ▸ Show tooltips off); the five-notice cap through real jobs;
//! * the collapsed state across a restart (settings round trip);
//! * a real egui Modal (the error box, About) open while a job runs: the panel is drawn but
//!   a click on its Stop goes to the modal;
//! * a 500 px wide window (and one shrunk to 500 px after the panel appeared);
//! * screenshot mode `--show busy`.

use super::*;
use crate::busy::Clock;
use crate::settings::Settings;
use eframe::egui::accesskit;
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, pos2};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const LABEL: &str = "I/Q → Real (starlink_iq-centro.wav, I/Q)";

/// A fake job whose progress and result the test drives.
struct Fake {
    ctx: sa_jobs::JobContext,
    tx: mpsc::Sender<loader::JobValue>,
}

impl Fake {
    fn progress(&self, p: f32) {
        self.ctx.set_progress(p);
    }
    fn done(&self) {
        let _ = self
            .tx
            .send(Ok(JobResult::Saved(PathBuf::from("/nowhere/x.wav"))));
    }
    fn fail(&self, msg: &str) {
        let _ = self.tx.send(Err(msg.to_string()));
    }
}

fn spawn_fake(label: &str) -> (JobHandle<loader::JobValue>, Fake) {
    let (tx, rx) = mpsc::channel::<loader::JobValue>();
    let (ctx_tx, ctx_rx) = mpsc::channel();
    let handle = sa_jobs::spawn(label.to_string(), move |ctx| -> loader::JobBody {
        ctx_tx.send(ctx.clone()).unwrap();
        loop {
            ctx.check()?;
            match rx.recv_timeout(Duration::from_millis(2)) {
                Ok(r) => return Ok(r),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(sa_jobs::Cancelled),
            }
        }
    });
    let ctx = ctx_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("job started");
    (handle, Fake { ctx, tx })
}

fn pending(label: &str, handle: JobHandle<loader::JobValue>) -> PendingJob {
    PendingJob {
        label: label.to_string(),
        handle,
        audio: false,
        spectrum: None,
        win: None,
        follow: None,
    }
}

struct Run {
    a: SaApp,
    screen: egui::Vec2,
    /// Last egui input time (kept increasing; the busy clock is set separately).
    time: f64,
    upd: Option<accesskit::TreeUpdate>,
    delay: Duration,
}

impl Run {
    fn with(opts: StartupOptions, screen: egui::Vec2) -> Run {
        let a = SaApp::with_context(egui::Context::default(), None, opts);
        a.ctx.enable_accesskit();
        Run {
            a,
            screen,
            time: 0.0,
            upd: None,
            delay: Duration::MAX,
        }
    }

    /// A fresh app with both busy options on, on a fixed clock at 0.
    fn on() -> Run {
        let mut r = Run::with(Default::default(), egui::vec2(1280.0, 800.0));
        r.a.busy_clock = Clock::Fixed(0.0);
        r.a.settings.busy.indicator = true;
        r.a.settings.busy.sound = true;
        r
    }

    fn push(&mut self, label: &str) -> Fake {
        let (h, f) = spawn_fake(label);
        self.a.jobs.push(pending(label, h));
        f
    }

    /// One frame at busy clock `t` (egui time moves on by 0.05 s at least).
    fn frame_at(&mut self, t: f64, events: Vec<Event>) {
        self.a.busy_clock = Clock::Fixed(t);
        self.time = (self.time + 0.05).max(t);
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.screen)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let ctx = self.a.ctx.clone();
        let mut f = eframe::Frame::_new_kittest();
        let mut out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
        self.upd = out.platform_output.accesskit_update.take();
        self.delay = out
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map_or(Duration::MAX, |v| v.repaint_delay);
        out.drop_without_applying_deltas();
    }

    /// Two frames at `t` (a new egui window is laid out invisibly in its first frame).
    fn show_at(&mut self, t: f64) {
        self.frame_at(t, vec![]);
        self.frame_at(t, vec![]);
    }

    fn click_at(&mut self, t: f64, p: Pos2) {
        let btn = |pressed| Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        self.frame_at(t, vec![Event::PointerMoved(p)]);
        self.frame_at(t, vec![btn(true)]);
        self.frame_at(t, vec![btn(false)]);
        self.frame_at(t, vec![]);
    }

    fn texts(&self) -> Vec<String> {
        self.upd
            .iter()
            .flat_map(|u| u.nodes.iter())
            .filter_map(|(_, n)| n.label().or(n.value()).map(str::to_string))
            .collect()
    }

    fn has(&self, s: &str) -> bool {
        self.texts().iter().any(|t| t == s)
    }

    /// Text `s` shown above the status bar (the panel; the status bar lists every job).
    fn panel_has(&self, s: &str) -> bool {
        self.upd
            .iter()
            .flat_map(|u| u.nodes.iter())
            .filter(|(_, n)| n.label().or(n.value()) == Some(s))
            .filter_map(|(_, n)| n.bounds())
            .any(|b| b.y1 < f64::from(self.screen.y) - 60.0)
    }

    /// Bounds of every node with this text and role.
    fn nodes(&self, role: accesskit::Role, text: &str) -> Vec<Rect> {
        self.upd
            .iter()
            .flat_map(|u| u.nodes.iter())
            .filter(|(_, n)| n.role() == role && n.label().or(n.value()) == Some(text))
            .filter_map(|(_, n)| n.bounds())
            .map(|b| {
                Rect::from_min_max(
                    pos2(b.x0 as f32, b.y0 as f32),
                    pos2(b.x1 as f32, b.y1 as f32),
                )
            })
            .collect()
    }

    /// The panel's buttons `text`, top to bottom (the status bar's are at the bottom).
    fn panel_buttons(&self, text: &str) -> Vec<Rect> {
        let mut v: Vec<Rect> = self
            .nodes(accesskit::Role::Button, text)
            .into_iter()
            .filter(|r| r.center().y < self.screen.y - 60.0)
            .collect();
        v.sort_by(|a, b| a.center().y.total_cmp(&b.center().y));
        v
    }

    /// Wait until every job thread has ended, then take the results at busy clock `t`.
    fn end_at(&mut self, t: f64) {
        let t0 = Instant::now();
        while !self.a.jobs.iter().all(|j| j.handle.is_finished()) {
            assert!(t0.elapsed() < Duration::from_secs(10), "job did not end");
            std::thread::sleep(Duration::from_millis(2));
        }
        self.frame_at(t, vec![]);
    }

    /// Wait until the job `idx` has ended and been taken (others keep running).
    fn wait_gone(&mut self, id: u64, t: f64) {
        let t0 = Instant::now();
        while self.a.jobs.iter().any(|j| j.handle.id() == id) {
            assert!(t0.elapsed() < Duration::from_secs(10), "job did not end");
            std::thread::sleep(Duration::from_millis(2));
            self.frame_at(t, vec![]);
        }
    }

    fn cancel_all(&mut self) {
        for j in &self.a.jobs {
            j.handle.cancel();
        }
    }
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u38t-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

// ---------------------------------------------------------------------------------------
// Defaults and the Options menu
// ---------------------------------------------------------------------------------------

/// Fresh app: both options off. A 30 s job then shows no panel at all, keeps no notice and
/// gives no alert; the status bar still says how it ended.
#[test]
fn defaults_off_on_a_fresh_app_long_job_gives_status_text_only() {
    let mut r = Run::with(Default::default(), egui::vec2(1280.0, 800.0));
    r.a.busy_clock = Clock::Fixed(0.0);
    assert_eq!(r.a.settings.busy, crate::busy::BusyOptions::default());
    assert!(!r.a.settings.busy.indicator && !r.a.settings.busy.sound);
    assert!(!r.a.settings.busy.collapsed);
    let f = r.push("ACF (a.wav)");
    f.progress(0.3);
    r.show_at(0.0);
    r.show_at(5.0);
    assert!(!r.has("Working…"), "no panel by default: {:?}", r.texts());
    assert!(!r.texts().iter().any(|t| t.starts_with("Elapsed")));
    f.fail("disk full");
    r.end_at(30.0);
    r.show_at(30.1);
    assert!(r.a.jobs.is_empty());
    assert_eq!(
        r.a.status_msg.as_deref(),
        Some("Failed: ACF (a.wav) after 30 s: disk full")
    );
    assert!(r.a.busy.notices().is_empty(), "no notice with the default");
    assert_eq!(r.a.busy_alerts, 0, "no alert with the default");
    assert!(!r.has("Finished"));
}

/// An old settings.json (every other field written, no `busy`) loads with both options off
/// and keeps its other values; a `busy` with an unknown extra field and a null keeps what it
/// can.
#[test]
fn old_settings_file_without_busy_loads_off() {
    let d = tmp("old");
    let f = d.join("settings.json");
    let mut s = Settings {
        show_scales: false,
        show_tooltips: true,
        ..Settings::default()
    };
    s.busy.indicator = true; // removed below
    let mut v: serde_json::Value = serde_json::to_value(&s).unwrap();
    let removed = v.as_object_mut().unwrap().remove("busy");
    assert!(removed.is_some(), "busy is written");
    std::fs::write(&f, serde_json::to_string_pretty(&v).unwrap()).unwrap();
    let old = Settings::load_from(&f);
    assert_eq!(old.busy, crate::busy::BusyOptions::default());
    assert!(!old.show_scales && old.show_tooltips, "other values kept");

    // A newer file: an extra field inside `busy`, a null.
    v["busy"] = serde_json::json!({"indicator": true, "sound": null, "volume": 3});
    std::fs::write(&f, serde_json::to_string_pretty(&v).unwrap()).unwrap();
    let newer = Settings::load_from(&f);
    assert!(newer.busy.indicator && !newer.busy.sound && !newer.busy.collapsed);
    assert!(!newer.show_scales && newer.show_tooltips);
    let _ = std::fs::remove_dir_all(&d);
}

/// Options ▸ Busy indicator and Sound when a long job finishes by real clicks: unchecked at
/// first, each click toggles its option only, the checkbox shows the state, and the choice
/// round-trips through settings.json. The panel follows the option at once.
#[test]
fn options_menu_clicks_toggle_and_round_trip() {
    let mut r = Run::with(Default::default(), egui::vec2(1280.0, 800.0));
    r.a.busy_clock = Clock::Fixed(0.0);
    r.show_at(0.0);
    let click_label = |r: &mut Run, label: &str| {
        let p = r
            .upd
            .iter()
            .flat_map(|u| u.nodes.iter())
            .find(|(_, n)| n.label() == Some(label))
            .and_then(|(_, n)| n.bounds())
            .map(|b| pos2(((b.x0 + b.x1) / 2.0) as f32, ((b.y0 + b.y1) / 2.0) as f32))
            .unwrap_or_else(|| panic!("no {label:?}: {:?}", r.texts()));
        let t = r.time;
        r.click_at(t, p);
    };
    let toggled = |r: &Run, label: &str| {
        r.upd
            .iter()
            .flat_map(|u| u.nodes.iter())
            .find(|(_, n)| n.label() == Some(label))
            .and_then(|(_, n)| n.toggled())
            .map(|t| t == accesskit::Toggled::True)
    };
    click_label(&mut r, "Options");
    assert_eq!(toggled(&r, "Busy indicator"), Some(false));
    assert_eq!(toggled(&r, "Sound when a long job finishes"), Some(false));
    click_label(&mut r, "Busy indicator");
    assert!(r.a.settings.busy.indicator);
    assert!(!r.a.settings.busy.sound, "only its own option");
    // The menu may close after a click: reopen it when needed.
    if toggled(&r, "Sound when a long job finishes").is_none() {
        click_label(&mut r, "Options");
    }
    assert_eq!(toggled(&r, "Busy indicator"), Some(true));
    click_label(&mut r, "Sound when a long job finishes");
    assert!(r.a.settings.busy.indicator && r.a.settings.busy.sound);
    assert!(!r.a.settings.busy.collapsed);

    let d = tmp("menu");
    let f = d.join("settings.json");
    r.a.settings.save_to(&f).unwrap();
    let back = Settings::load_from(&f);
    assert_eq!(back.busy, r.a.settings.busy);
    assert_eq!(back, r.a.settings);

    // The panel follows the option at once.
    let _f = r.push(LABEL);
    let t = r.time;
    r.show_at(t);
    r.show_at(t + 2.0);
    assert!(r.has("Working…"), "{:?}", r.texts());
    if toggled(&r, "Busy indicator").is_none() {
        click_label(&mut r, "Options");
    }
    click_label(&mut r, "Busy indicator");
    assert!(!r.a.settings.busy.indicator);
    let t = r.time;
    r.show_at(t + 0.1);
    assert!(!r.has("Working…"));
    r.cancel_all();
    let _ = std::fs::remove_dir_all(&d);
}

// ---------------------------------------------------------------------------------------
// ETA
// ---------------------------------------------------------------------------------------

fn eta_of(r: &Run, t: f64) -> Option<f64> {
    r.a.busy.visible(t).first().and_then(|l| l.eta)
}

/// Constant rate, 1.25 % per second (80 s in all), frames every 0.25 s: `ETA —` before 3 s,
/// then the exact remaining time on the panel (number and text).
#[test]
fn eta_constant_rate_is_exact_through_the_app() {
    let mut r = Run::on();
    let f = r.push(LABEL);
    let mut worst = 0.0f64;
    let mut k = 0;
    loop {
        let t = 0.25 * f64::from(k);
        if t > 60.0 {
            break;
        }
        f.progress((t / 80.0) as f32);
        r.frame_at(t, vec![]);
        let eta = eta_of(&r, t);
        if t < crate::busy::ETA_MIN_ELAPSED {
            assert_eq!(eta, None, "t={t}");
        } else {
            let e = eta.unwrap_or_else(|| panic!("t={t}: no ETA"));
            worst = worst.max((e - (80.0 - t)).abs());
        }
        if t >= 1.5 && (k % 20 == 0) {
            let want = match eta {
                None => "ETA —".to_string(),
                Some(_) => format!("ETA {}", crate::busy::fmt_duration(80.0 - t)),
            };
            assert!(r.has(&want), "t={t}: want {want:?} in {:?}", r.texts());
            assert!(r.has(&format!("Elapsed {}", crate::busy::fmt_duration(t))));
        }
        k += 1;
    }
    eprintln!("constant-rate ETA: worst error {worst:.4} s");
    assert!(worst < 0.05, "worst ETA error {worst} s");
    r.cancel_all();
}

/// A job that triples its speed at 20 s (1 %/s, then 3 %/s) and one that drops to a third
/// (3 %/s, then 1 %/s): the shown ETA changes smoothly (the predicted finish time moves at
/// most a few seconds per 0.25 s frame), always toward the new speed, and ends near the
/// truth.
#[test]
fn eta_two_rate_jobs_are_smoothed_without_jumps() {
    for (r1, r2) in [(0.01f64, 0.03f64), (0.03, 0.01)] {
        let mut r = Run::on();
        let f = r.push(LABEL);
        let p_at = |t: f64| {
            if t <= 20.0 {
                r1 * t
            } else {
                (r1 * 20.0 + r2 * (t - 20.0)).min(1.0)
            }
        };
        let t_end = 20.0 + (1.0 - r1 * 20.0) / r2;
        let mut prev_finish: Option<f64> = None;
        let mut max_step = 0.0f64;
        let mut k = 0;
        let mut finishes = Vec::new();
        loop {
            let t = 0.25 * f64::from(k);
            if t > t_end - 1.0 {
                break;
            }
            f.progress(p_at(t) as f32);
            r.frame_at(t, vec![]);
            if let Some(e) = eta_of(&r, t) {
                let fin = t + e;
                if let Some(p) = prev_finish {
                    max_step = max_step.max((fin - p).abs());
                    if t > 20.0 {
                        if r2 > r1 {
                            assert!(fin <= p + 1e-6, "speeding up: finish moved later at t={t}");
                        } else {
                            assert!(
                                fin >= p - 1e-6,
                                "slowing down: finish moved earlier at t={t}"
                            );
                        }
                    }
                }
                prev_finish = Some(fin);
                finishes.push((t, fin));
            }
            k += 1;
        }
        let (t_last, fin_last) = *finishes.last().unwrap();
        eprintln!(
            "two-rate {r1}->{r2}: max finish step {max_step:.2} s per 0.25 s frame; \
             at t={t_last}: predicted finish {fin_last:.1} s, true {t_end:.1} s"
        );
        // Before the change the rate is constant: the finish is exact.
        let at20 = finishes.iter().find(|(t, _)| *t >= 19.99).unwrap().1;
        assert!((at20 - 1.0 / r1).abs() < 0.1, "{at20}");
        // No wild jumps: one 0.25 s frame moves the predicted finish by at most 4 s.
        assert!(max_step < 4.0, "max step {max_step}");
        // Ends within 25 % of the true duration (average rate since start, then smoothed).
        assert!(
            (fin_last - t_end).abs() < 0.25 * t_end,
            "{fin_last} vs {t_end}"
        );
        r.cancel_all();
    }
}

/// A job that reports no progress (0 %) for a minute: `ETA —` in both panel forms.
#[test]
fn job_without_progress_shows_a_dash() {
    let mut r = Run::on();
    let _f = r.push(LABEL);
    for k in 0..=60 {
        r.frame_at(f64::from(k), vec![]);
    }
    r.show_at(60.0);
    assert!(r.has("ETA —"), "{:?}", r.texts());
    assert!(r.has("Elapsed 1 m 00 s"), "{:?}", r.texts());
    assert!(r.has("0 %"), "{:?}", r.texts());
    r.a.settings.busy.collapsed = true;
    r.show_at(60.5);
    assert!(r.has("0 %  ETA —"), "{:?}", r.texts());
    r.cancel_all();
}

// ---------------------------------------------------------------------------------------
// Several jobs
// ---------------------------------------------------------------------------------------

/// Six jobs: the oldest on top, three rows, "and 2 more". Stop on the second row stops that
/// job only; after 30 s it leaves "Cancelled", the others run on, the list moves up. A job
/// younger than 1 s is not counted yet.
#[test]
fn several_jobs_rows_and_more_and_stop_on_a_row() {
    let mut r = Run::on();
    let labels = ["J0 (a.wav)", "J1 (b.wav)", "J2 (c.wav)", "J3", "J4", "J5"];
    let fakes: Vec<Fake> = labels.iter().map(|l| r.push(l)).collect();
    for (k, f) in fakes.iter().enumerate() {
        f.progress(0.1 * k as f32);
    }
    let ids: Vec<u64> = r.a.jobs.iter().map(|j| j.handle.id()).collect();
    r.show_at(0.0);
    // A seventh, started later: not counted before 1 s.
    let _late = r.push("Late");
    r.show_at(29.5);
    r.show_at(30.0);
    assert!(r.panel_has("Working…"));
    assert!(r.panel_has("J0 (a.wav)"), "{:?}", r.texts());
    for l in &labels[1..4] {
        assert!(r.panel_has(l), "row {l}: {:?}", r.texts());
    }
    assert!(!r.panel_has("J4") && !r.panel_has("J5"), "only three rows");
    assert!(r.panel_has("and 2 more"), "{:?}", r.texts());
    let stops = r.panel_buttons("Stop");
    assert_eq!(stops.len(), 4, "main + 3 rows: {stops:?}");
    // The second row is J2.
    r.click_at(30.0, stops[2].center());
    // By id: on a slow runner the cancelled J2 may already have ended and left the list,
    // which shifts the indices.
    for j in &r.a.jobs {
        let k = ids.iter().position(|&id| id == j.handle.id());
        assert_eq!(
            j.handle.is_cancel_requested(),
            k == Some(2),
            "job {k:?} cancel state"
        );
    }
    r.wait_gone(ids[2], 30.0);
    assert_eq!(r.a.busy.notices().len(), 1);
    assert_eq!(
        r.a.busy.notices()[0].text(),
        "Cancelled: J2 (c.wav) after 30 s"
    );
    assert_eq!(r.a.busy_alerts, 0, "a Stop never chimes");
    r.show_at(30.2);
    assert!(r.panel_has("J3") && r.panel_has("J4"), "{:?}", r.texts());
    assert!(!r.panel_has("J5"));
    // Late (first seen at 29.5 s) is 0.7 s old: not counted yet; J5 is the 1 more.
    assert!(r.panel_has("and 1 more"), "{:?}", r.texts());
    assert!(r.panel_has("⚠ Cancelled: J2 (c.wav) after 30 s"));
    // From 30.5 s Late counts too.
    r.show_at(30.6);
    assert!(r.panel_has("and 2 more"), "{:?}", r.texts());
    // The collapsed form counts the others.
    r.a.settings.busy.collapsed = true;
    r.show_at(30.7);
    assert!(r.panel_has("J0 (a.wav) (+5)"), "{:?}", r.texts());
    r.cancel_all();
}

// ---------------------------------------------------------------------------------------
// Jobs the program cancels itself
// ---------------------------------------------------------------------------------------

fn wav(d: &Path) -> PathBuf {
    let sr = 8000.0;
    let x = sa_gen::tone(sr, 16_000, 1000.0, 0.3, 0.0);
    let path = d.join("a.wav");
    sa_io::write_wav_file_meta(&path, &x, sr, sa_io::WavSampleFormat::Float32, None).unwrap();
    path
}

fn pump(r: &mut Run, what: &str, done: impl Fn(&SaApp) -> bool) {
    let t0 = Instant::now();
    loop {
        let t = r.time;
        r.frame_at(t, vec![]);
        if done(&r.a) && r.a.jobs.is_empty() {
            return;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(60),
            "{what}: timed out; errors {:?}",
            r.a.errors
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Long jobs cancelled by the program: a Spectrum computation superseded by Recompute, one
/// whose Spectrum window is closed, a window job superseded by a newer request of its
/// window, and a job stopped by Close All. None leaves a notice, a "Cancelled" status text
/// or an alert, and no user stop is left over.
#[test]
fn program_cancels_leave_no_notice() {
    let d = tmp("superseded");
    let path = wav(&d);
    let mut r = Run::on();
    r.a.start_load(path, loader::LoadSource::Wav(ChannelSelection::LEFT));
    pump(&mut r, "open", |a| a.graph.len() == 1);
    let doc = r.a.graph.ids()[0];
    r.a.open_spectrum(doc);
    pump(&mut r, "spectrum", |a| !a.spectra.is_empty());
    let w = r.a.spectra[0].id;

    let check_silent = |r: &Run, what: &str| {
        assert!(
            r.a.busy.notices().is_empty(),
            "{what}: {:?}",
            r.a.busy.notices()
        );
        assert_eq!(r.a.busy_alerts, 0, "{what}");
        assert!(
            !r.a.status_msg
                .as_deref()
                .is_some_and(|m| m.starts_with("Cancelled")),
            "{what}: {:?}",
            r.a.status_msg
        );
        assert!(r.a.busy_user_stops.is_empty(), "{what}");
    };

    // 1. Spectrum Recompute (a parameter changed) while a long computation runs, twice.
    let mut t = 100.0;
    for _ in 0..2 {
        let (h, _f) = spawn_fake("Spectrum (a.wav)");
        let mut j = pending("Spectrum (a.wav)", h);
        j.spectrum = Some((w, 1000));
        r.a.jobs.push(j);
        r.show_at(t);
        r.show_at(t + 30.0);
        assert!(r.has("Working…"), "{:?}", r.texts());
        r.a.start_spectrum(w);
        t += 31.0;
        r.end_at(t);
        pump(&mut r, "recompute", |_| true);
        check_silent(&r, "superseded spectrum");
    }

    // 2. The Spectrum window closed while its long computation runs.
    let (h, _f) = spawn_fake("Spectrum (a.wav)");
    let mut j = pending("Spectrum (a.wav)", h);
    j.spectrum = Some((w, 2000));
    r.a.jobs.push(j);
    r.show_at(t);
    r.show_at(t + 40.0);
    r.a.spectra[0].open = false;
    t += 41.0;
    r.frame_at(t, vec![]);
    assert!(r.a.spectra.is_empty());
    r.end_at(t);
    check_silent(&r, "closed spectrum window");

    // 3. A window job superseded by a newer one of the same window (Harmonics, twice).
    for _ in 0..2 {
        let (h, _f) = spawn_fake("Harmonics (a.wav)");
        r.a.push_win_job("Harmonics (a.wav)".into(), h, 777, WinJob::Harmonics);
        r.show_at(t);
        t += 20.0;
        r.show_at(t);
    }
    // The first two were superseded; the last is cancelled with its window.
    r.a.cancel_window_jobs(777);
    r.end_at(t + 1.0);
    t += 2.0;
    check_silent(&r, "superseded / closed window job");

    // 4. Close All while a long job runs.
    let _f = r.push("ACF (a.wav)");
    r.show_at(t);
    r.show_at(t + 50.0);
    let ctx = r.a.ctx.clone();
    r.a.run_command(&ctx, Command::CloseAllWindows);
    t += 51.0;
    r.end_at(t);
    r.show_at(t);
    assert!(r.a.jobs.is_empty());
    check_silent(&r, "Close All");
    assert!(!r.has("Working…") && !r.has("Finished"));
    let _ = std::fs::remove_dir_all(&d);
}

// ---------------------------------------------------------------------------------------
// Notices
// ---------------------------------------------------------------------------------------

/// A failed job with a 600-character error: the notice row stays within the panel (cut, the
/// panel keeps its width) and the whole text appears on hover, also with Help ▸ Show tooltips
/// off; the status bar gets the whole text too.
#[test]
fn failed_notice_with_a_long_error_is_cut_and_whole_on_hover() {
    let mut r = Run::on();
    assert!(!r.a.settings.show_tooltips, "tooltips off by default");
    let err: String = (0..60).map(|k| format!("word{k:02} ")).collect::<String>();
    let err = err.trim_end().to_string();
    assert!(err.len() > 400);
    let f = r.push("ISD corrector (s4285.wav)");
    r.show_at(0.0);
    f.fail(&err);
    r.end_at(75.0);
    r.show_at(75.0);
    let want = format!("Failed: ISD corrector (s4285.wav) after 1 m 15 s: {err}");
    assert_eq!(r.a.status_msg.as_deref(), Some(&*want));
    let label = format!("⚠ {want}");
    let rows = r.nodes(accesskit::Role::Label, &label);
    assert_eq!(rows.len(), 1, "{:?}", r.texts());
    let row = rows[0];
    // The panel: 460 points wide plus margins; the row must not widen it.
    let fin = r.nodes(accesskit::Role::Label, "Finished");
    assert_eq!(fin.len(), 1);
    assert!(row.width() <= 470.0, "notice row {row:?} not cut");
    assert!(row.right() <= 1280.0 && row.left() >= 0.0);
    // A failed job without a window also opens the error box (an egui Modal) with the error;
    // while it is open the panel takes no pointer: close it first.
    assert_eq!(r.a.errors, std::slice::from_ref(&err));
    let ok = r.panel_buttons("OK");
    assert_eq!(ok.len(), 1);
    r.click_at(75.0, ok[0].center());
    assert!(r.a.errors.is_empty());
    // Hover: the whole text in a tooltip after egui's delay.
    let p = row.center();
    r.frame_at(75.0, vec![Event::PointerMoved(p)]);
    for k in 1..=20 {
        r.time += 0.05;
        r.frame_at(75.0 + 0.05 * f64::from(k), vec![]);
    }
    let shown = r.nodes(accesskit::Role::Label, &label);
    assert!(
        shown.len() >= 2,
        "tooltip with the whole text: {:?}",
        r.texts()
            .iter()
            .filter(|t| t.contains("word00"))
            .collect::<Vec<_>>()
    );
    // The tooltip stays on screen.
    for b in &shown {
        assert!(b.left() >= -0.5 && b.right() <= 1280.5, "{b:?}");
    }
    assert_eq!(r.a.busy.notices().len(), 1, "hover does not dismiss");
}

/// Seven long jobs in turn: only the five newest notices are kept and shown; × dismisses one.
#[test]
fn five_notice_cap_through_real_jobs() {
    let mut r = Run::on();
    let mut t = 0.0;
    for k in 0..7 {
        let f = r.push(&format!("Job{k}"));
        r.show_at(t);
        f.done();
        t += 12.0;
        r.end_at(t);
    }
    r.show_at(t);
    let n: Vec<String> = r.a.busy.notices().iter().map(|n| n.label.clone()).collect();
    assert_eq!(n, ["Job2", "Job3", "Job4", "Job5", "Job6"]);
    assert_eq!(r.a.busy_alerts, 7, "each frame's done job alerts");
    for k in 0..7 {
        let s = format!("✔ Done: Job{k} in 12 s");
        assert_eq!(r.has(&s), k >= 2, "{s}: {:?}", r.texts());
    }
    let xs = r.panel_buttons("×");
    assert_eq!(xs.len(), 5);
    r.click_at(t, xs[0].center());
    let n: Vec<String> = r.a.busy.notices().iter().map(|n| n.label.clone()).collect();
    assert_eq!(n, ["Job3", "Job4", "Job5", "Job6"]);
}

// ---------------------------------------------------------------------------------------
// Collapse across a restart
// ---------------------------------------------------------------------------------------

/// ▴ collapses the panel; the state round-trips through settings.json and a new app loaded
/// from it shows the one-line form at once; ▾ there expands it again (and it is written).
#[test]
fn collapse_persists_across_restart() {
    let d = tmp("collapse");
    let file = d.join("settings.json");
    {
        let mut r = Run::on();
        let f = r.push(LABEL);
        f.progress(0.4);
        r.show_at(0.0);
        r.show_at(2.0);
        let up = r.panel_buttons("▴");
        assert_eq!(up.len(), 1, "{:?}", r.texts());
        r.click_at(2.0, up[0].center());
        assert!(r.a.settings.busy.collapsed);
        r.show_at(2.5);
        assert!(r.has("40 %  ETA —"), "{:?}", r.texts());
        r.a.settings.save_to(&file).unwrap();
        r.cancel_all();
    }
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(text.contains("\"collapsed\": true"), "{text}");
    // Restart: settings are not read from disk in tests; put them in as `with_context` would.
    let mut r = Run::with(Default::default(), egui::vec2(1280.0, 800.0));
    r.a.settings = Settings::load_from(&file);
    assert!(r.a.settings.busy.indicator && r.a.settings.busy.collapsed);
    r.a.busy_clock = Clock::Fixed(0.0);
    let f = r.push(LABEL);
    f.progress(0.4);
    r.show_at(0.0);
    r.show_at(2.0);
    assert!(r.has("40 %  ETA —"), "{:?}", r.texts());
    assert!(!r.has("Working…"));
    let down = r.panel_buttons("▾");
    r.click_at(2.0, down[0].center());
    assert!(!r.a.settings.busy.collapsed);
    r.a.settings.save_to(&file).unwrap();
    assert!(!Settings::load_from(&file).busy.collapsed);
    r.cancel_all();
    let _ = std::fs::remove_dir_all(&d);
}

// ---------------------------------------------------------------------------------------
// Modal dialogs
// ---------------------------------------------------------------------------------------

/// The error box (an egui Modal) opens while a job runs: the panel is still drawn, a click on
/// its Stop does not stop the job, the modal's OK works; once it is closed the panel's Stop
/// works again. About (closes on a click outside) takes the click on the panel's Stop as a
/// click on its backdrop: it closes and the job runs on.
#[test]
fn modal_open_panel_visible_but_clicks_go_to_the_modal() {
    let mut r = Run::on();
    let _f = r.push(LABEL);
    r.show_at(0.0);
    r.show_at(2.0);
    let stop = r.panel_buttons("Stop")[0].center();

    r.a.errors.push("Test error: the file is gone".into());
    r.show_at(2.1);
    assert!(r.has("Test error: the file is gone"));
    assert!(r.has("Working…"), "panel drawn above the modal");
    assert_eq!(
        r.panel_buttons("Stop")[0].center(),
        stop,
        "panel did not move"
    );
    r.click_at(2.2, stop);
    assert!(
        !r.a.jobs[0].handle.is_cancel_requested(),
        "Stop clicked through a modal"
    );
    assert_eq!(r.a.errors.len(), 1, "the error box is still open");
    let ok = r.panel_buttons("OK");
    assert_eq!(ok.len(), 1, "{:?}", r.texts());
    r.click_at(2.4, ok[0].center());
    assert!(r.a.errors.is_empty(), "the modal's OK took the click");

    // About: a click outside it (on the panel's Stop) closes it; the job runs on.
    r.a.show_about = true;
    r.show_at(2.6);
    assert!(r.has("Signals Analyzer"));
    r.click_at(2.7, stop);
    assert!(!r.a.jobs[0].handle.is_cancel_requested());
    assert!(!r.a.show_about, "the backdrop click closed About");

    // No modal: the panel's Stop works.
    r.show_at(2.9);
    r.click_at(3.0, stop);
    // A cancelled job may already have ended and been removed in the click's frame
    // (fast runners), so either it is gone or its cancel was requested.
    assert!(
        r.a.jobs
            .first()
            .is_none_or(|j| j.handle.is_cancel_requested()),
        "the panel's Stop cancels the job"
    );
    r.end_at(3.2);
    assert!(r.a.jobs.is_empty());
}

// ---------------------------------------------------------------------------------------
// Narrow windows
// ---------------------------------------------------------------------------------------

fn assert_panel_inside(r: &Run, width: f32, what: &str) {
    let stops = r.panel_buttons("Stop");
    assert!(!stops.is_empty(), "{what}: {:?}", r.texts());
    for s in &stops {
        assert!(s.left() >= 0.0 && s.right() <= width, "{what}: Stop {s:?}");
    }
    for l in [LABEL, "Working…"] {
        for b in r.nodes(accesskit::Role::Label, l) {
            assert!(b.left() >= 0.0 && b.right() <= width, "{what}: {l} {b:?}");
        }
    }
    let bars: Vec<Rect> = r
        .upd
        .iter()
        .flat_map(|u| u.nodes.iter())
        .filter(|(_, n)| n.role() == accesskit::Role::ProgressIndicator)
        .filter_map(|(_, n)| n.bounds())
        .filter(|b| b.y1 < f64::from(r.screen.y) - 60.0)
        .map(|b| {
            Rect::from_min_max(
                pos2(b.x0 as f32, b.y0 as f32),
                pos2(b.x1 as f32, b.y1 as f32),
            )
        })
        .collect();
    assert!(!bars.is_empty(), "{what}: no progress bar in the panel");
    for b in bars {
        assert!(
            b.left() >= 0.0 && b.right() <= width,
            "{what}: progress {b:?}"
        );
    }
}

/// A 500 px wide main window: the panel fits (Stop, name, progress bar inside the window) in
/// both forms; a window shrunk from 1280 to 500 px after the panel appeared keeps it inside.
#[test]
fn narrow_window_panel_fits() {
    let mut r = Run::with(Default::default(), egui::vec2(500.0, 600.0));
    r.a.busy_clock = Clock::Fixed(0.0);
    r.a.settings.busy.indicator = true;
    let _f = r.push(LABEL);
    let _g = r.push("Spectrum (a long file name of a recording made somewhere far away.wav)");
    r.show_at(0.0);
    r.show_at(2.0);
    r.show_at(2.1);
    assert!(r.has("Working…"));
    assert_panel_inside(&r, 500.0, "500 px expanded");
    r.a.settings.busy.collapsed = true;
    r.show_at(2.2);
    r.show_at(2.3);
    assert_panel_inside(&r, 500.0, "500 px collapsed");
    r.cancel_all();

    let mut r = Run::on();
    let _f = r.push(LABEL);
    r.show_at(0.0);
    r.show_at(2.0);
    r.show_at(2.1);
    assert_panel_inside(&r, 1280.0, "1280 px");
    let stop = r.panel_buttons("Stop")[0];
    // Centred at the top: the main Stop is right of centre, within the 460 px panel.
    assert!(
        stop.right() <= 640.0 + 260.0 && stop.left() > 640.0,
        "{stop:?}"
    );
    r.screen = egui::vec2(500.0, 800.0);
    r.show_at(2.2);
    r.show_at(2.3);
    r.show_at(2.4);
    assert_panel_inside(&r, 500.0, "shrunk to 500 px");
    r.cancel_all();
}

// ---------------------------------------------------------------------------------------
// Screenshot mode
// ---------------------------------------------------------------------------------------

/// `--show busy` (screenshot mode): the panel with the sample jobs, the ETA and a notice on
/// the fixed clock, the indicator switched on for the run but nothing saved; a long job that
/// ends in screenshot mode counts an alert but plays nothing (guarded by `screenshot`).
#[test]
fn screenshot_show_busy() {
    let d = tmp("shot");
    let mut r = Run::with(
        StartupOptions {
            show_busy: true,
            screenshot: Some(crate::screenshot::ScreenshotOptions {
                path: d.join("shot.png"),
                select_time: None,
                select_freq: None,
                // Long: the watchdog exits the whole test process 15 s after the timeout.
                timeout: Duration::from_secs(3600),
            }),
            ..Default::default()
        },
        egui::vec2(1280.0, 800.0),
    );
    assert!(!r.a.persist_settings, "screenshot mode does not save");
    assert!(r.a.settings.busy.indicator);
    assert!(!r.a.settings.busy.sound, "sound stays off");
    // Frames without touching the busy clock (fixed at 100 by --show busy).
    for _ in 0..4 {
        r.time += 0.05;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, r.screen)),
            time: Some(r.time),
            ..Default::default()
        };
        let ctx = r.a.ctx.clone();
        let mut f = eframe::Frame::_new_kittest();
        let mut out = ctx.run_ui(input, |ui| eframe::App::ui(&mut r.a, ui, &mut f));
        r.upd = out.platform_output.accesskit_update.take();
        out.drop_without_applying_deltas();
    }
    assert!(matches!(r.a.busy_clock, Clock::Fixed(t) if t == 100.0));
    assert!(r.has("Working…"), "{:?}", r.texts());
    assert!(r.has(LABEL));
    assert!(r.has("Elapsed 1 m 23 s"), "{:?}", r.texts());
    let eta = format!("ETA {}", crate::busy::fmt_duration(0.53 * 83.0 / 0.47));
    assert!(r.has(&eta), "{eta}: {:?}", r.texts());
    assert!(r.has("Spectrum (starlink_iq-centro.wav)"));
    assert!(
        r.has("✔ Done: Phase detector (s4285.wav) in 2 m 05 s"),
        "{:?}",
        r.texts()
    );
    assert_eq!(r.a.busy_alerts, 0);
    // A long job ending in screenshot mode, with the sound on: counted, not played.
    r.a.settings.busy.sound = true;
    let f = r.push("ACF (a.wav)");
    r.frame_at(100.0, vec![]);
    f.done();
    r.end_at(130.0);
    assert_eq!(r.a.busy_alerts, 1);
    assert!(r.a.screenshot.is_some());
    let _ = std::fs::remove_dir_all(&d);
}

/// Idle with a kept notice: the app does not repaint continuously (no jobs → no 50 ms
/// repaint, and the panel asks for none).
#[test]
fn idle_notice_does_not_keep_repainting() {
    let mut r = Run::on();
    let f = r.push(LABEL);
    r.show_at(0.0);
    f.done();
    r.end_at(20.0);
    for k in 0..10 {
        r.frame_at(20.0 + f64::from(k), vec![]);
    }
    assert!(r.has(&format!("✔ Done: {LABEL} in 20 s")));
    assert!(
        r.delay >= Duration::from_millis(200),
        "idle repaint delay {:?}",
        r.delay
    );
}

/// `logic` (runs also while the window is minimized or covered): with a job running it asks
/// to be called again within 250 ms; once a job has finished it asks for one full frame even
/// while hidden (`RequestPaintWhileHidden` + an immediate repaint), so the result and the
/// alert are taken at once. No jobs: neither.
#[test]
fn logic_takes_finished_jobs_while_hidden() {
    let mut r = Run::on();
    let run_logic = |r: &mut Run| {
        r.time += 0.05;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, r.screen)),
            time: Some(r.time),
            ..Default::default()
        };
        let ctx = r.a.ctx.clone();
        let mut f = eframe::Frame::_new_kittest();
        let out = ctx.run_ui(input, |ui| eframe::App::logic(&mut r.a, ui.ctx(), &mut f));
        let v = out.viewport_output.get(&egui::ViewportId::ROOT).cloned();
        out.drop_without_applying_deltas();
        let v = v.expect("root viewport output");
        let hidden = v
            .commands
            .iter()
            .any(|c| matches!(c, egui::ViewportCommand::RequestPaintWhileHidden));
        (v.repaint_delay, hidden)
    };
    // (A new context repaints at once in its first frames.)
    for _ in 0..3 {
        run_logic(&mut r);
    }
    let (delay, hidden) = run_logic(&mut r);
    assert!(!hidden && delay > Duration::from_secs(1), "idle: {delay:?}");
    let f = r.push(LABEL);
    let (delay, hidden) = run_logic(&mut r);
    assert!(!hidden, "running: no paint while hidden");
    assert!(delay <= Duration::from_millis(250), "running: {delay:?}");
    f.done();
    let t0 = Instant::now();
    while !r.a.jobs[0].handle.is_finished() {
        assert!(t0.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(2));
    }
    let (delay, hidden) = run_logic(&mut r);
    assert!(hidden, "finished: paint while hidden");
    assert_eq!(delay, Duration::ZERO, "finished: at once");
}

/// The panel is movable: a drag on its frame (left margin, beside "Working…") moves it by the
/// drag, and it stays where it was put on later frames.
#[test]
fn panel_can_be_dragged() {
    let mut r = Run::on();
    let _f = r.push(LABEL);
    r.show_at(0.0);
    r.show_at(2.0);
    r.show_at(2.1);
    let stop0 = r.panel_buttons("Stop")[0];
    let title = r.nodes(accesskit::Role::Label, "Working…")[0];
    // In the frame's 12-point inner margin, left of the busy mark.
    let from = pos2(title.left() - 28.0, title.center().y);
    let to = from + egui::vec2(-150.0, 200.0);
    let btn = |p, pressed| Event::PointerButton {
        pos: p,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    r.frame_at(2.2, vec![Event::PointerMoved(from)]);
    r.frame_at(2.25, vec![btn(from, true)]);
    for k in 1..=10 {
        let p = from + (to - from) * (k as f32 / 10.0);
        r.frame_at(2.25 + 0.02 * f64::from(k), vec![Event::PointerMoved(p)]);
    }
    r.frame_at(2.5, vec![btn(to, false)]);
    r.show_at(2.6);
    let stop1 = r.panel_buttons("Stop")[0];
    let moved = stop1.center() - stop0.center();
    assert!(
        (moved - (to - from)).length() < 2.0,
        "moved by {moved:?}, dragged {:?}",
        to - from
    );
    r.show_at(5.0);
    assert_eq!(r.panel_buttons("Stop")[0], stop1, "stays where it was put");
    assert!(!r.a.jobs[0].handle.is_cancel_requested());
    r.cancel_all();
}
