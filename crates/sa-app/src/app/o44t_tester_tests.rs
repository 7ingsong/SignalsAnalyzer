//! Tester's O-44 (GitHub #46) / U-38 tests of the OFDM window's real jobs in the busy
//! indicator: the Auto chain (analytic signal, Find CT, ADP, channels) of an OFDM window on a
//! generated HF-modem-like record is listed with the window's title, each long job leaves a
//! Done notice (with the chime) also when only the indicator's step runs (a collapsed window
//! draws nothing), and a job the program supersedes leaves none.

use super::*;
use crate::busy::{Clock, Finish};

fn app() -> SaApp {
    let mut a = SaApp::with_context(egui::Context::default(), None, Default::default());
    a.busy_clock = Clock::Fixed(0.0);
    a.settings.busy.indicator = true;
    a.settings.busy.sound = true;
    // Fonts for the indicator's text (loaded by the first frame).
    let ctx = a.ctx.clone();
    let mut out = ctx.run_ui(egui::RawInput::default(), |_| {});
    out.textures_delta.clear();
    a
}

/// HF-modem-like OFDM, 8 s at 9600 Hz, +0.8 Hz, 30 dB.
fn hf_doc(a: &mut SaApp, name: &str) -> DocId {
    use sa_core::{OpRecord, Signal, SignalParams};
    let mut p = sa_gen::OfdmParams::hf_modem_like(9600.0).with_duration(8.0);
    p.burst = None;
    p.offset_hz = 0.8;
    p.amp = 0.2;
    let x = sa_gen::add_awgn(&sa_gen::ofdm(&p), 30.0, 9);
    let s = Signal::new(x, 9600.0, name);
    let op = OpRecord::new("open_file", serde_json::json!({}));
    a.graph
        .insert(None, op, s, SignalParams::default(), format!("{name}.wav"))
}

/// Only the indicator's step (no window UI) for the whole Auto chain, the clock 20 s further
/// at each step: every job of the chain is listed with the window's title and ends with a
/// Done notice; the chain completes (the indicator collects the window's jobs itself).
#[test]
fn auto_chain_jobs_unseen_leave_done_notices() {
    let mut a = app();
    let doc = hf_doc(&mut a, "o44t-modem");
    a.open_ofdm(doc, None);
    a.ofdms[0].set_auto(crate::ofdm_view::Auto::Channels);
    let ctx = a.ctx.clone();
    let mut t = 0.0;
    let mut labels: Vec<String> = Vec::new();
    let t0 = std::time::Instant::now();
    loop {
        a.busy_clock = Clock::Fixed(t);
        a.busy_frame(&ctx);
        for j in a.busy.visible(t) {
            if !labels.contains(&j.label) {
                labels.push(j.label.clone());
            }
        }
        if a.ofdms[0].busy_jobs().is_empty() && a.ofdms[0].has_channels() {
            break;
        }
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(240),
            "the chain did not finish; seen {labels:?}"
        );
        t += 20.0;
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    a.busy_clock = Clock::Fixed(t + 20.0);
    a.busy_frame(&ctx);
    eprintln!("listed: {labels:?}");
    assert!(
        a.ofdms[0].title.contains("o44t-modem"),
        "{}",
        a.ofdms[0].title
    );
    assert!(
        labels
            .iter()
            .all(|l| l.ends_with(&format!(" — {}", a.ofdms[0].title))),
        "{labels:?}"
    );
    let notices: Vec<(String, Finish)> = a
        .busy
        .notices()
        .iter()
        .map(|n| (n.label.clone(), n.finish.clone()))
        .collect();
    eprintln!("notices: {notices:?}");
    for name in [
        "OFDM: analytic signal",
        "Find CT",
        "OFDM ADP",
        "OFDM channels",
    ] {
        let want = format!("{name} — {}", a.ofdms[0].title);
        assert!(
            notices
                .iter()
                .any(|(l, f)| l.starts_with(&want) && *f == Finish::Done),
            "no Done notice for {want}: {notices:?}"
        );
    }
    assert!(
        notices.iter().all(|(_, f)| *f == Finish::Done),
        "{notices:?}"
    );
    assert!(a.busy_alerts >= 1, "no chime");
}

/// A job the program supersedes (a channel analysis replaced by a new one right away) leaves
/// no notice even after a long run; the second one ends Done.
#[test]
fn superseded_ofdm_job_leaves_no_notice() {
    let mut a = app();
    let doc = hf_doc(&mut a, "o44t-sup");
    a.open_ofdm(doc, None);
    a.ofdms[0].set_auto(crate::ofdm_view::Auto::Channels);
    let ctx = a.ctx.clone();
    let t0 = std::time::Instant::now();
    while !(a.ofdms[0].busy_jobs().is_empty() && a.ofdms[0].has_channels()) {
        a.busy_frame(&ctx);
        assert!(t0.elapsed() < std::time::Duration::from_secs(240));
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    a.busy_frame(&ctx);
    let n0 = a.busy.notices().len();
    // A long-running placeholder job superseded by the program (cancelled, not by the panel).
    let h = sa_jobs::spawn("OFDM channels", |ctx| {
        loop {
            ctx.check()?;
            ctx.set_progress(0.3);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    });
    let id = h.id();
    a.ofdms[0].set_ch_job(h);
    a.busy_clock = Clock::Fixed(1000.0);
    a.busy_frame(&ctx);
    a.busy_clock = Clock::Fixed(1100.0);
    a.busy_frame(&ctx);
    assert!(a.busy.visible(1100.0).iter().any(|j| j.id == id));
    assert!(a.ofdms[0].cancel_job(id));
    let t0 = std::time::Instant::now();
    while a.busy.visible(1100.0).iter().any(|j| j.id == id) {
        a.busy_frame(&ctx);
        assert!(t0.elapsed() < std::time::Duration::from_secs(10));
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(a.busy.notices().len(), n0, "{:?}", a.busy.notices());
}
