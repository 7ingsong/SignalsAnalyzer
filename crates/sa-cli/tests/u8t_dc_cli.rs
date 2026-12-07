//! Tester (U-1, the lower toolbar's Remove DC offset button): `sa op dc` writes exactly
//! `sa_dsp::dc::remove_dc` of the record it reads (real and I/Q, float32 WAV) — the function
//! the app's button result is checked against bit for bit in
//! `sa-app/src/app/u8_tester_tests.rs` — so the button and the CLI give the same samples.

use std::path::PathBuf;
use std::process::Command;

use sa_core::{Complex32, Samples};
use sa_io::ChannelSelection;

fn dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-u8t-dc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn read(p: &PathBuf, sel: ChannelSelection) -> Samples {
    sa_io::WavFile::open(p)
        .unwrap()
        .read_signal(sel)
        .unwrap()
        .samples
}

#[test]
fn op_dc_equals_remove_dc_real_and_iq() {
    let d = dir();
    let sr = 8000.0;
    let real: Samples = sa_gen::add_awgn(&sa_gen::tone(sr, 16_000, 1000.0, 0.5, 0.2), 20.0, 4)
        .as_real()
        .unwrap()
        .iter()
        .map(|v| v - 0.031)
        .collect::<Vec<f32>>()
        .into();
    let iq: Samples = sa_gen::complex_tone(sr, 16_000, -1500.0, 0.5)
        .as_complex()
        .unwrap()
        .iter()
        .map(|c| Complex32::new(c.re - 0.031, c.im + 0.017))
        .collect::<Vec<_>>()
        .into();
    for (name, x, sel, extra) in [
        ("re", real, ChannelSelection::LEFT, None),
        ("iq", iq, ChannelSelection::IQ, Some("--iq")),
    ] {
        let src = d.join(format!("{name}.wav"));
        let out = d.join(format!("{name}-dc.wav"));
        sa_io::write_wav_file_meta(&src, &x, sr, sa_io::WavSampleFormat::Float32, None).unwrap();
        let input = read(&src, sel);
        let want = sa_dsp::dc::remove_dc(&input, &sa_dsp::no_progress)
            .unwrap()
            .0;
        let mut args = vec!["op".to_string(), "dc".into(), src.to_str().unwrap().into()];
        if let Some(e) = extra {
            args.push(e.into());
        }
        args.extend(["-o".into(), out.to_str().unwrap().into()]);
        let o = Command::new(env!("CARGO_BIN_EXE_sa"))
            .args(&args)
            .output()
            .unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let got = read(&out, sel);
        assert_eq!(got, want, "{name}: sa op dc differs from remove_dc");
    }
    let _ = std::fs::remove_dir_all(&d);
}
