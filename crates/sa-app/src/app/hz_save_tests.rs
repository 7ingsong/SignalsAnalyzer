//! Tester: E-1 export guard in the GUI, headless (no GPU, no file dialog). `start_save` of a
//! document in Hz (`hz_scale`) in an integer format reports the error and starts no job
//! (it returns before the native file dialog); the Save As modal moves an integer choice to
//! 32-bit float WAV for such documents and leaves normal documents alone.

use super::*;
use sa_core::{OpRecord, Signal, SignalParams};

fn app() -> SaApp {
    SaApp::with_context(egui::Context::default(), None, Default::default())
}

fn frame(a: &mut SaApp) {
    let ctx = a.ctx.clone();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1400.0, 900.0),
        )),
        ..Default::default()
    };
    let mut f = eframe::Frame::_new_kittest();
    let out = ctx.run_ui(input, |ui| eframe::App::ui(a, ui, &mut f));
    out.drop_without_applying_deltas();
}

fn doc(a: &mut SaApp, hz: bool) -> DocId {
    let s = Signal::new(
        (0..400)
            .map(|i| 1800.0 + (i % 7) as f32)
            .collect::<Vec<f32>>()
            .into(),
        8000.0,
        "pd",
    );
    let params = SignalParams {
        hz_scale: hz,
        ..Default::default()
    };
    let op = OpRecord::new(
        if hz { "phase_detector" } else { "open_file" },
        serde_json::json!({}),
    );
    a.graph.insert(None, op, s, params, "pd")
}

#[test]
fn start_save_refuses_integer_formats_for_hz_documents() {
    let mut a = app();
    let id = doc(&mut a, true);
    for f in SaveFormat::ALL.into_iter().filter(|f| f.is_integer()) {
        a.errors.clear();
        a.start_save(id, f, None);
        assert_eq!(
            a.errors,
            vec![sa_io::HZ_SCALE_INTEGER_MSG.to_string()],
            "{f:?}"
        );
        assert!(a.jobs.is_empty(), "{f:?}: a save job was started");
    }
    // The set of integer formats is exactly PCM16 WAV and int16 RAW.
    let ints: Vec<SaveFormat> = SaveFormat::ALL
        .into_iter()
        .filter(|f| f.is_integer())
        .collect();
    assert_eq!(ints, vec![SaveFormat::WavPcm16, SaveFormat::RawI16]);
}

#[test]
fn save_modal_moves_integer_choice_to_float_for_hz_documents() {
    for f in [SaveFormat::WavPcm16, SaveFormat::RawI16] {
        let mut a = app();
        let id = doc(&mut a, true);
        a.save_dialog = Some(SaveDialog {
            doc: id,
            format: f,
            real: None,
        });
        frame(&mut a);
        let d = a.save_dialog.as_ref().expect("dialog still open");
        assert_eq!(d.format, SaveFormat::WavF32, "{f:?}");
        assert!(a.jobs.is_empty());
    }
    // Float choices of an Hz document and integer choices of a normal one are kept.
    for (hz, f) in [
        (true, SaveFormat::RawF32),
        (false, SaveFormat::WavPcm16),
        (false, SaveFormat::RawI16),
    ] {
        let mut a = app();
        let id = doc(&mut a, hz);
        a.save_dialog = Some(SaveDialog {
            doc: id,
            format: f,
            real: None,
        });
        frame(&mut a);
        assert_eq!(a.save_dialog.as_ref().unwrap().format, f, "hz={hz} {f:?}");
    }
}
