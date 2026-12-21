//! U-38 (GitHub #38): the busy indicator over the main window — appears after 1 s, shows the
//! job with its progress / elapsed / ETA and a working Stop, a finish notice (and an alert)
//! after a long job only, dismissed by a click; Options ▸ Busy indicator off hides it.

use super::*;
use crate::busy::Clock;
use eframe::egui::accesskit;
use std::sync::mpsc;
use std::time::Duration;

fn job(label: &str, rx: mpsc::Receiver<Result<JobResult, String>>) -> PendingJob {
    let handle = sa_jobs::spawn(label.to_string(), move |ctx| -> loader::JobBody {
        loop {
            ctx.check()?;
            ctx.set_progress(0.25);
            match rx.recv_timeout(Duration::from_millis(5)) {
                Ok(r) => return Ok(r),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(sa_jobs::Cancelled),
            }
        }
    });
    let t0 = std::time::Instant::now();
    while handle.progress() < 0.25 {
        assert!(t0.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(1));
    }
    PendingJob {
        label: label.to_string(),
        handle,
        audio: false,
        spectrum: None,
        win: None,
        follow: None,
    }
}

fn app() -> SaApp {
    let mut a = SaApp::with_context(egui::Context::default(), None, Default::default());
    a.busy_clock = Clock::Fixed(0.0);
    // Both options are off by default; these tests switch them on.
    assert!(!a.settings.busy.indicator && !a.settings.busy.sound);
    a.settings.busy.indicator = true;
    a.settings.busy.sound = true;
    a.ctx.enable_accesskit();
    a
}

/// One frame at clock `t` with `events`; the accesskit tree.
fn frame(a: &mut SaApp, t: f64, events: Vec<egui::Event>) -> accesskit::TreeUpdate {
    frame_out(a, t, events).0
}

/// One frame: the accesskit tree and the main viewport's repaint delay.
fn frame_out(a: &mut SaApp, t: f64, events: Vec<egui::Event>) -> (accesskit::TreeUpdate, Duration) {
    a.busy_clock = Clock::Fixed(t);
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0, 800.0),
        )),
        time: Some(t),
        events,
        ..Default::default()
    };
    let ctx = a.ctx.clone();
    let mut f = eframe::Frame::_new_kittest();
    let mut out = ctx.run_ui(input, |ui| eframe::App::ui(a, ui, &mut f));
    let upd = out
        .platform_output
        .accesskit_update
        .take()
        .expect("accesskit");
    let delay = out
        .viewport_output
        .get(&egui::ViewportId::ROOT)
        .map_or(Duration::MAX, |v| v.repaint_delay);
    out.drop_without_applying_deltas();
    (upd, delay)
}

fn texts(upd: &accesskit::TreeUpdate) -> Vec<String> {
    upd.nodes
        .iter()
        .filter_map(|(_, n)| n.label().or(n.value()).map(str::to_string))
        .collect()
}

fn has(upd: &accesskit::TreeUpdate, pick: impl Fn(&str) -> bool) -> bool {
    texts(upd).iter().any(|t| pick(t))
}

/// Centre of the node with role `role` whose text matches, in the top half of the window
/// (the panel; the status bar has its own Stop buttons).
fn top_node(
    upd: &accesskit::TreeUpdate,
    role: accesskit::Role,
    pick: impl Fn(&str) -> bool,
) -> Option<egui::Pos2> {
    upd.nodes
        .iter()
        .filter(|(_, n)| n.role() == role && n.label().or(n.value()).is_some_and(&pick))
        .filter_map(|(_, n)| n.bounds())
        .map(|b| egui::pos2(((b.x0 + b.x1) / 2.0) as f32, ((b.y0 + b.y1) / 2.0) as f32))
        .find(|p| p.y < 400.0)
}

fn click(p: egui::Pos2) -> Vec<Vec<egui::Event>> {
    let btn = |pressed| egui::Event::PointerButton {
        pos: p,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: Default::default(),
    };
    vec![
        vec![egui::Event::PointerMoved(p)],
        vec![btn(true)],
        vec![btn(false)],
    ]
}

fn wait_finished(a: &SaApp) {
    let t0 = std::time::Instant::now();
    while !a.jobs.iter().all(|j| j.handle.is_finished()) {
        assert!(t0.elapsed() < Duration::from_secs(10), "job did not end");
        std::thread::sleep(Duration::from_millis(2));
    }
}

const LABEL: &str = "I/Q → Real (starlink_iq-centro.wav, I/Q)";

#[test]
fn overlay_appears_after_a_second_and_stop_cancels() {
    let mut a = app();
    let (_tx, rx) = mpsc::channel();
    a.jobs.push(job(LABEL, rx));
    let upd = frame(&mut a, 0.0, vec![]);
    assert!(!has(&upd, |t| t == "Working…"), "no panel at once");
    let upd = frame(&mut a, 0.9, vec![]);
    assert!(!has(&upd, |t| t == "Working…"), "no panel before 1 s");
    // (A new egui window is laid out invisibly in its first frame.)
    frame(&mut a, 1.15, vec![]);
    let upd = frame(&mut a, 1.2, vec![]);
    assert!(has(&upd, |t| t == "Working…"), "{:?}", texts(&upd));
    assert!(has(&upd, |t| t == LABEL));
    assert!(has(&upd, |t| t == "Elapsed 1 s"), "{:?}", texts(&upd));
    // Progress does not move here: no ETA.
    assert!(has(&upd, |t| t == "ETA —"), "{:?}", texts(&upd));
    // The panel's Stop cancels the job.
    let stop = top_node(&upd, accesskit::Role::Button, |t| t == "Stop").expect("Stop");
    for (k, ev) in click(stop).into_iter().enumerate() {
        frame(&mut a, 1.3 + 0.05 * k as f64, ev);
    }
    assert!(a.jobs.iter().all(|j| j.handle.is_cancel_requested()));
    wait_finished(&a);
    frame(&mut a, 1.6, vec![]);
    assert!(a.jobs.is_empty());
    // A short cancelled job: no notice, no alert.
    assert!(a.busy.notices().is_empty());
    assert_eq!(a.busy_alerts, 0);
    let upd = frame(&mut a, 1.7, vec![]);
    assert!(!has(&upd, |t| t == "Working…"));
}

#[test]
fn long_job_leaves_a_notice_until_clicked() {
    let mut a = app();
    let (tx, rx) = mpsc::channel();
    a.jobs.push(job(LABEL, rx));
    frame(&mut a, 0.0, vec![]);
    frame(&mut a, 30.0, vec![]);
    tx.send(Ok(JobResult::Saved(PathBuf::from("/nowhere/x.wav"))))
        .unwrap();
    wait_finished(&a);
    let upd = frame(&mut a, 83.0, vec![]);
    assert!(a.jobs.is_empty());
    assert_eq!(a.busy_alerts, 1, "done: the chime / attention alert");
    let notice = format!("✔ Done: {LABEL} in 1 m 23 s");
    assert!(has(&upd, |t| t == notice), "{:?}", texts(&upd));
    assert!(has(&upd, |t| t == "Finished"));
    // Still there much later (someone coming back from another PC).
    let upd = frame(&mut a, 2000.0, vec![]);
    assert!(has(&upd, |t| t == notice));
    // A click on the notice dismisses it and the panel goes.
    let p = top_node(&upd, accesskit::Role::Label, |t| t == notice).expect("notice");
    for (k, ev) in click(p).into_iter().enumerate() {
        frame(&mut a, 2000.1 + 0.05 * k as f64, ev);
    }
    assert!(a.busy.notices().is_empty());
    let upd = frame(&mut a, 2001.0, vec![]);
    assert!(!has(&upd, |t| t == notice || t == "Finished"));
}

#[test]
fn failed_long_job_says_so_and_short_one_is_silent() {
    let mut a = app();
    let (tx, rx) = mpsc::channel();
    let (tx2, rx2) = mpsc::channel();
    a.jobs.push(job("ACF (a.wav)", rx));
    a.jobs.push(job("Spectrum (a.wav)", rx2));
    frame(&mut a, 0.0, vec![]);
    tx2.send(Ok(JobResult::Saved(PathBuf::from("/nowhere/y.wav"))))
        .unwrap();
    frame(&mut a, 9.0, vec![]);
    let t0 = std::time::Instant::now();
    while a.jobs.len() > 1 {
        assert!(t0.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(2));
        frame(&mut a, 9.0, vec![]);
    }
    assert!(a.busy.notices().is_empty(), "9 s: no notice");
    tx.send(Err("out of memory".into())).unwrap();
    wait_finished(&a);
    let upd = frame(&mut a, 12.0, vec![]);
    assert_eq!(a.busy_alerts, 1);
    assert!(
        has(&upd, |t| t
            == "⚠ Failed: ACF (a.wav) after 12 s: out of memory"),
        "{:?}",
        texts(&upd)
    );
}

#[test]
fn option_off_hides_the_panel_and_collapsed_shows_one_line() {
    let mut a = app();
    let (_tx, rx) = mpsc::channel();
    a.jobs.push(job(LABEL, rx));
    frame(&mut a, 0.0, vec![]);
    a.settings.busy.indicator = false;
    let upd = frame(&mut a, 5.0, vec![]);
    assert!(!has(&upd, |t| t == "Working…" || t.starts_with("Elapsed")));
    a.settings.busy.indicator = true;
    a.settings.busy.collapsed = true;
    frame(&mut a, 5.05, vec![]);
    let upd = frame(&mut a, 5.1, vec![]);
    assert!(!has(&upd, |t| t == "Working…"));
    assert!(has(&upd, |t| t == "25 %  ETA —"), "{:?}", texts(&upd));
    // ▾ expands (remembered in the settings).
    let p = top_node(&upd, accesskit::Role::Button, |t| t == "▾").expect("expand");
    for (k, ev) in click(p).into_iter().enumerate() {
        frame(&mut a, 5.2 + 0.05 * k as f64, ev);
    }
    assert!(!a.settings.busy.collapsed);
    let upd = frame(&mut a, 5.5, vec![]);
    assert!(has(&upd, |t| t == "Working…"));
    for j in &a.jobs {
        j.handle.cancel();
    }
}

/// The panel itself asks for no repaints: with a job running the app repaints every 50 ms,
/// not at vsync.
#[test]
fn panel_does_not_repaint_at_vsync() {
    let mut a = app();
    let (_tx, rx) = mpsc::channel();
    a.jobs.push(job(LABEL, rx));
    frame(&mut a, 0.0, vec![]);
    for k in 0..4 {
        frame(&mut a, 2.0 + 0.05 * f64::from(k), vec![]);
    }
    // (A window's first frames repaint at once: fade-in and sizing.)
    for k in 0..8 {
        frame(&mut a, 2.31 + 0.05 * f64::from(k), vec![]);
    }
    let (upd, delay) = frame_out(&mut a, 3.3, vec![]);
    assert!(has(&upd, |t| t == "Working…"));
    assert!(delay >= Duration::from_millis(40), "{delay:?}");
    for j in &a.jobs {
        j.handle.cancel();
    }
}

fn run_to_end(a: &mut SaApp, t: f64) {
    wait_finished(a);
    frame(a, t, vec![]);
    assert!(a.jobs.is_empty());
}

/// A long job the program cancels itself (superseded, window closed) leaves no notice; one
/// the user stops leaves "Cancelled", without the chime.
#[test]
fn only_user_stops_leave_a_cancelled_notice() {
    let mut a = app();
    let (_tx, rx) = mpsc::channel();
    a.jobs.push(job("Spectrum (a.wav)", rx));
    frame(&mut a, 0.0, vec![]);
    frame(&mut a, 30.0, vec![]);
    a.jobs[0].handle.cancel();
    run_to_end(&mut a, 31.0);
    assert!(a.busy.notices().is_empty());
    assert_eq!(a.busy_alerts, 0);
    // The status bar's / lower toolbar's stop.
    let (_tx, rx) = mpsc::channel();
    a.jobs.push(job(LABEL, rx));
    frame(&mut a, 40.0, vec![]);
    a.handle_action(DocId(0), ViewAction::StopJobs);
    run_to_end(&mut a, 70.0);
    assert_eq!(a.busy.notices().len(), 1);
    assert_eq!(
        a.busy.notices()[0].text(),
        format!("Cancelled: {LABEL} after 30 s")
    );
    assert_eq!(a.busy_alerts, 0, "no chime for a Stop");
    assert!(a.busy_user_stops.is_empty());
}

/// Indicator off: no panel notice, but the status bar says it; the chime follows the sound
/// option only.
#[test]
fn indicator_off_keeps_the_status_text_and_sound_follows_its_option() {
    let mut a = app();
    a.settings.busy.indicator = false;
    let (tx, rx) = mpsc::channel();
    a.jobs.push(job(LABEL, rx));
    frame(&mut a, 0.0, vec![]);
    tx.send(Ok(JobResult::Saved(PathBuf::from("/nowhere/x.wav"))))
        .unwrap();
    // Only the notice text is checked: the Saved result writes its own status text after.
    wait_finished(&a);
    let mut fin = Vec::new();
    a.jobs.retain_mut(|j| {
        let id = j.handle.id();
        if j.handle.take_result().is_some() {
            fin.push(id);
            false
        } else {
            true
        }
    });
    a.busy_clock = Clock::Fixed(20.0);
    assert!(a.busy_finish(fin[0], crate::busy::Finish::Done));
    assert_eq!(
        a.status_msg.as_deref(),
        Some(&*format!("Done: {LABEL} in 20 s"))
    );
    assert!(
        a.busy.notices().is_empty(),
        "no notice with the indicator off"
    );
    // Sound off: no alert.
    a.settings.busy.sound = false;
    let (tx, rx) = mpsc::channel();
    a.jobs.push(job("ACF (a.wav)", rx));
    frame(&mut a, 30.0, vec![]);
    tx.send(Err("boom".into())).unwrap();
    run_to_end(&mut a, 50.0);
    assert_eq!(a.busy_alerts, 0);
    assert_eq!(
        a.status_msg.as_deref(),
        Some("Failed: ACF (a.wav) after 20 s: boom")
    );
}

/// Several long jobs ending in the same frame: one alert.
#[test]
fn one_alert_per_frame() {
    let mut a = app();
    let (tx1, rx1) = mpsc::channel();
    let (tx2, rx2) = mpsc::channel();
    a.jobs.push(job("A", rx1));
    a.jobs.push(job("B", rx2));
    frame(&mut a, 0.0, vec![]);
    tx1.send(Err("x".into())).unwrap();
    tx2.send(Err("y".into())).unwrap();
    run_to_end(&mut a, 15.0);
    assert_eq!(a.busy.notices().len(), 2);
    assert_eq!(a.busy_alerts, 1);
}

/// Frames at clock 0 until the new OFDM window's own start-up jobs (the analytic signal) end.
fn settle_ofdm(a: &mut SaApp) {
    let t0 = std::time::Instant::now();
    loop {
        frame(a, 0.0, vec![]);
        if a.ofdms[0].busy_jobs().is_empty() {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(20), "OFDM start-up");
        std::thread::sleep(Duration::from_millis(2));
    }
    frame(a, 0.0, vec![]);
    assert!(a.busy.notices().is_empty());
}

/// O-44 (GitHub #46): an OFDM window's long job (here a channel analysis that runs until
/// stopped) is listed in the panel with the window's title, and the panel's Stop cancels it.
#[test]
fn ofdm_job_is_listed_and_stop_cancels_it() {
    use sa_core::{OpRecord, Signal, SignalParams};
    let mut a = app();
    let x: Vec<f32> = (0..9600)
        .map(|n| ((n * 7919) % 101) as f32 / 101.0 - 0.5)
        .collect();
    let s = Signal::new(sa_core::Samples::Real(x.into()), 9600.0, "ofdm-busy");
    let op = OpRecord::new("open_file", serde_json::json!({}));
    let doc = a
        .graph
        .insert(None, op, s, SignalParams::default(), "ofdm-busy.wav");
    a.open_ofdm(doc, None);
    settle_ofdm(&mut a);
    let handle = sa_jobs::spawn("OFDM channels", |ctx| {
        loop {
            ctx.check()?;
            ctx.set_progress(0.4);
            std::thread::sleep(Duration::from_millis(2));
        }
    });
    let t0 = std::time::Instant::now();
    while handle.progress() < 0.4 {
        assert!(t0.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(1));
    }
    let id = handle.id();
    a.ofdms[0].set_ch_job(handle);
    frame(&mut a, 0.0, vec![]);
    frame(&mut a, 1.15, vec![]);
    let upd = frame(&mut a, 1.2, vec![]);
    assert!(has(&upd, |t| t == "Working…"), "{:?}", texts(&upd));
    assert!(
        has(&upd, |t| t.starts_with("OFDM channels — ")
            && t.contains("ofdm-busy")),
        "{:?}",
        texts(&upd)
    );
    let stop = top_node(&upd, accesskit::Role::Button, |t| t == "Stop").expect("Stop");
    for (k, ev) in click(stop).into_iter().enumerate() {
        frame(&mut a, 1.3 + 0.05 * k as f64, ev);
    }
    assert!(
        a.busy_user_stops.contains(&id) || a.ofdms[0].busy_jobs().is_empty(),
        "Stop did not reach the OFDM job"
    );
    // The job ends (cancelled) and leaves the panel; a short stopped job leaves no notice.
    let t0 = std::time::Instant::now();
    loop {
        frame(&mut a, 1.5, vec![]);
        if a.ofdms[0].busy_jobs().is_empty() && a.busy.visible(1e9).is_empty() {
            break;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(10),
            "the OFDM job did not stop"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(a.busy.notices().is_empty());
    let upd = frame(&mut a, 1.7, vec![]);
    assert!(!has(&upd, |t| t == "Working…"));
}

/// O-44: an OFDM job stopped from the panel after a long run leaves a "Stopped" notice; one
/// the program cancels (superseded) leaves none.
#[test]
fn ofdm_job_stopped_after_a_long_run_leaves_a_notice() {
    use sa_core::{OpRecord, Signal, SignalParams};
    let mut a = app();
    let x = vec![0.0f32; 9600];
    let s = Signal::new(sa_core::Samples::Real(x.into()), 9600.0, "ofdm-long");
    let op = OpRecord::new("open_file", serde_json::json!({}));
    let doc = a
        .graph
        .insert(None, op, s, SignalParams::default(), "ofdm-long.wav");
    a.open_ofdm(doc, None);
    settle_ofdm(&mut a);
    let spawn = || {
        sa_jobs::spawn("OFDM channels", |ctx| {
            loop {
                ctx.check()?;
                ctx.set_progress(0.4);
                std::thread::sleep(Duration::from_millis(2));
            }
        })
    };
    // Cancelled by the program: no notice even after a long run.
    let h = spawn();
    let id = h.id();
    a.ofdms[0].set_ch_job(h);
    frame(&mut a, 0.0, vec![]);
    frame(&mut a, 20.0, vec![]);
    assert!(a.busy.visible(1e9).iter().any(|j| j.id == id));
    assert!(a.ofdms[0].cancel_job(id));
    let t0 = std::time::Instant::now();
    while !a.busy.visible(1e9).is_empty() {
        frame(&mut a, 20.1, vec![]);
        assert!(t0.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(a.busy.notices().is_empty());
    // Stopped from the panel after 20 s: a notice.
    let h = spawn();
    let id = h.id();
    a.ofdms[0].set_ch_job(h);
    frame(&mut a, 30.0, vec![]);
    frame(&mut a, 50.0, vec![]);
    let upd = frame(&mut a, 50.05, vec![]);
    let stop = top_node(&upd, accesskit::Role::Button, |t| t == "Stop").expect("Stop");
    for (k, ev) in click(stop).into_iter().enumerate() {
        frame(&mut a, 50.1 + 0.05 * k as f64, ev);
    }
    assert!(a.busy_user_stops.contains(&id) || !a.busy.notices().is_empty());
    let t0 = std::time::Instant::now();
    while a.busy.notices().is_empty() {
        frame(&mut a, 50.5, vec![]);
        assert!(t0.elapsed() < Duration::from_secs(10), "no notice");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// O-44 review: a long OFDM job that ends while its window draws nothing (collapsed, or the
/// frame's busy check runs before the window's UI) still leaves its "Done" notice: the
/// indicator collects the window's jobs itself before it updates.
#[test]
fn long_ofdm_job_ending_unseen_leaves_a_done_notice() {
    use sa_core::{OpRecord, Selection, Signal, SignalParams};
    let mut a = app();
    let x: Vec<f32> = (0..9600)
        .map(|n| ((n * 7919) % 101) as f32 / 101.0 - 0.5)
        .collect();
    let s = Signal::new(sa_core::Samples::Real(x.into()), 9600.0, "ofdm-unseen");
    let op = OpRecord::new("open_file", serde_json::json!({}));
    let doc = a.graph.insert(
        None,
        op,
        s.clone(),
        SignalParams::default(),
        "ofdm-unseen.wav",
    );
    a.open_ofdm(doc, None);
    settle_ofdm(&mut a);
    let (tx, rx) = mpsc::channel::<()>();
    let handle = sa_jobs::spawn("OFDM: analytic signal", move |ctx| {
        loop {
            ctx.check()?;
            ctx.set_progress(0.5);
            if rx.recv_timeout(Duration::from_millis(2)).is_ok() {
                break;
            }
        }
        let p = sa_analysis::ofdm::prepare(&s, &Selection::default(), &sa_dsp::no_progress)
            .map(std::sync::Arc::new)
            .map_err(|e| e.to_string());
        Ok(p)
    });
    let id = handle.id();
    a.ofdms[0].set_prep_job(handle);
    frame(&mut a, 0.0, vec![]);
    frame(&mut a, 25.0, vec![]);
    assert!(a.busy.visible(25.0).iter().any(|j| j.id == id));
    // The job ends between frames; only the indicator's own step runs next.
    tx.send(()).unwrap();
    let t0 = std::time::Instant::now();
    while !a.ofdms[0].prep_job_finished() {
        assert!(
            t0.elapsed() < Duration::from_secs(20),
            "the job did not end"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    a.busy_clock = Clock::Fixed(26.0);
    let ctx = a.ctx.clone();
    a.busy_frame(&ctx);
    let n = a.busy.notices();
    assert_eq!(n.len(), 1, "{n:?}");
    assert_eq!(n[0].finish, crate::busy::Finish::Done);
    assert!(
        n[0].label.starts_with("OFDM: analytic signal — "),
        "{}",
        n[0].label
    );
}
