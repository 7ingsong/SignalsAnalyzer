//! T-25 / #31: Tools ▸ Multitone grid works from any signal window — a sonogram document and
//! a WaveForm document (results of WF functions, G-3), where it used to be greyed out.

use super::*;
use crate::loader::LoadSource;
use std::time::{Duration, Instant};

fn open_example(a: &mut SaApp) -> DocId {
    let d = std::env::temp_dir().join(format!("sa-t25-app-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let p = sa_gen::MultitoneGridParams::example(1.0);
    let path = d.join("mt.wav");
    sa_io::write_wav_file_meta(
        &path,
        &sa_gen::multitone_grid(&p),
        p.sample_rate,
        sa_io::WavSampleFormat::Float32,
        None,
    )
    .unwrap();
    a.start_load(path, LoadSource::Wav(ChannelSelection::LEFT));
    let t0 = Instant::now();
    while a.graph.len() != 1 || !a.jobs.is_empty() {
        a.poll_jobs();
        assert!(t0.elapsed() < Duration::from_secs(20), "open timed out");
        std::thread::sleep(Duration::from_millis(3));
    }
    *a.graph.ids().last().unwrap()
}

#[test]
fn multitone_grid_from_sonogram_and_waveform_documents() {
    let mut a = SaApp::with_context(egui::Context::default(), None, Default::default());
    assert_eq!(
        a.cmd_env().check(Command::MultitoneGrid),
        Err("no signal window".to_string())
    );
    let doc = open_example(&mut a);
    a.active = Some(doc);
    let ctx = a.ctx.clone();
    for (k, body) in [OpenAs::Sonogram, OpenAs::Wave, OpenAs::Lag]
        .into_iter()
        .enumerate()
    {
        a.views.get_mut(&doc).unwrap().body = body;
        let env = a.cmd_env();
        assert_eq!(env.sonogram, body == OpenAs::Sonogram);
        assert_eq!(env.check(Command::MultitoneGrid), Ok(()), "{body:?}");
        a.run_command(&ctx, Command::MultitoneGrid);
        assert_eq!(a.multitones.len(), k + 1, "{body:?}");
        assert_eq!(a.multitones[k].doc, doc);
    }
    for w in &mut a.multitones {
        w.stop();
    }
}
