//! GitHub #26 follow-up: with several jobs running (an ISD corrector and a PhasePlane
//! demodulation) the status bar's job names do not run over the file path: the jobs are
//! laid out first at the right, the path is cut short in the space left.

use super::*;
use eframe::egui::accesskit;
use std::time::{Duration, Instant};

fn label_rects(upd: &accesskit::TreeUpdate, pick: &dyn Fn(&str) -> bool) -> Vec<egui::Rect> {
    upd.nodes
        .iter()
        .filter(|(_, n)| {
            n.role() == accesskit::Role::Label
                && (n.label().is_some_and(pick) || n.value().is_some_and(pick))
        })
        .filter_map(|(_, n)| n.bounds())
        .map(|b| {
            egui::Rect::from_min_max(
                egui::pos2(b.x0 as f32, b.y0 as f32),
                egui::pos2(b.x1 as f32, b.y1 as f32),
            )
        })
        .collect()
}

/// A job that runs until it is cancelled.
fn endless(label: &str) -> PendingJob {
    let handle = sa_jobs::spawn(label.to_string(), |ctx| -> loader::JobBody {
        loop {
            ctx.check()?;
            std::thread::sleep(Duration::from_millis(5));
        }
    });
    PendingJob {
        label: label.to_string(),
        handle,
        audio: false,
        spectrum: None,
        win: None,
        follow: None,
    }
}

#[test]
fn jobs_do_not_overlap_the_file_path() {
    let deep = std::env::temp_dir().join(format!(
        "sa-status-{}/{}",
        std::process::id(),
        "a_rather_long_folder_name_for_a_recording_archive/".repeat(4)
    ));
    std::fs::create_dir_all(&deep).unwrap();
    let path = deep.join("stanag4285_recording_with_a_long_name.wav");
    let x: Vec<f32> = (0..8000).map(|i| (i as f32 * 0.3).sin() * 0.2).collect();
    sa_io::write_wav_file(&path, &x.into(), 8000.0, sa_io::WavSampleFormat::Pcm16).unwrap();
    let mut a = SaApp::with_context(egui::Context::default(), None, Default::default());
    a.open_wav(path.clone());
    let t0 = Instant::now();
    while a.graph.is_empty() || !a.jobs.is_empty() {
        a.poll_jobs();
        assert!(t0.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(3));
    }
    let isd = "ISD corrector (stanag4285_recording_with_a_long_name.wav)";
    let pp = "PhasePlane, ISD corrected (stanag4285_recording_with_a_long_name.wav)";
    a.jobs.push(endless(isd));
    a.jobs.push(endless(pp));
    let ctx = a.ctx.clone();
    ctx.enable_accesskit();
    let mut upd = None;
    for i in 0..3 {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 800.0),
            )),
            time: Some(i as f64 * 0.03),
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let mut out = ctx.run_ui(input, |ui| eframe::App::ui(&mut a, ui, &mut f));
        upd = out.platform_output.accesskit_update.take();
        out.drop_without_applying_deltas();
    }
    for j in &a.jobs {
        j.handle.cancel();
    }
    let upd = upd.expect("accesskit");
    let shown = path.display().to_string();
    let path_r = label_rects(&upd, &|t| t == shown);
    assert_eq!(path_r.len(), 1, "the path label");
    let jobs_r = label_rects(&upd, &|t| t == isd || t == pp);
    assert_eq!(jobs_r.len(), 2, "both job names");
    for r in &jobs_r {
        assert!(
            !r.intersects(path_r[0].shrink(0.5)),
            "job {r:?} over the path {:?}",
            path_r[0]
        );
        assert!(r.right() <= 1280.5 && r.left() >= 0.0, "{r:?}");
    }
    assert!(!jobs_r[0].intersects(jobs_r[1].shrink(0.5)));
    let _ = std::fs::remove_dir_all(
        std::env::temp_dir().join(format!("sa-status-{}", std::process::id())),
    );
}
