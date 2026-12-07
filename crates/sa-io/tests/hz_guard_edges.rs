//! Tester: E-1 export guard edge cases for documents in Hz (`SignalParams::hz_scale`).
//! A refused integer export leaves a pre-existing destination (and a stale `.partial`)
//! byte-for-byte untouched; complex documents are guarded too; metadata without the flag,
//! empty or foreign JSON never blocks integer export.

use sa_core::{DocMeta, OpRecord, Samples, SignalParams};
use sa_io::{
    Error, SampleType, WavSampleFormat, check_hz_scale_format, meta_is_hz_scale,
    write_wav_file_meta, write_wav_meta,
};
use std::path::PathBuf;

fn meta(hz: bool) -> String {
    DocMeta {
        writer: "tester".into(),
        op: OpRecord::new("phase_detector", serde_json::json!({})),
        params: SignalParams {
            hz_scale: hz,
            ..Default::default()
        },
        hints: Default::default(),
        iq: false,
        level_band: None,
    }
    .to_json()
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-io-hzedge-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn refused_overwrite_leaves_destination_and_partial_untouched() {
    let d = dir("ow");
    let dest = d.join("pd.wav");
    let partial = d.join("pd.wav.partial");
    let old: Vec<u8> = b"previous contents, not a WAV".to_vec();
    let stale: Vec<u8> = b"stale partial".to_vec();
    std::fs::write(&dest, &old).unwrap();
    std::fs::write(&partial, &stale).unwrap();
    let mtime = std::fs::metadata(&dest).unwrap().modified().unwrap();

    let s: Samples = (0..100)
        .map(|i| 1200.0 + i as f32)
        .collect::<Vec<f32>>()
        .into();
    let r = write_wav_file_meta(&dest, &s, 8000.0, WavSampleFormat::Pcm16, Some(&meta(true)));
    assert!(matches!(r, Err(Error::HzScaleInteger)), "{r:?}");
    assert_eq!(std::fs::read(&dest).unwrap(), old, "destination modified");
    assert_eq!(std::fs::metadata(&dest).unwrap().modified().unwrap(), mtime);
    assert_eq!(std::fs::read(&partial).unwrap(), stale, ".partial touched");

    // The float export of the same document does replace it.
    write_wav_file_meta(
        &dest,
        &s,
        8000.0,
        WavSampleFormat::Float32,
        Some(&meta(true)),
    )
    .unwrap();
    let w = sa_io::WavFile::open(&dest).unwrap();
    assert_eq!(w.read(sa_io::ChannelSelection::LEFT).unwrap(), s);
    drop(w);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn complex_and_empty_hz_documents_are_refused_in_pcm16() {
    let m = meta(true);
    let c: Samples = vec![sa_core::Complex32::new(1500.0, -1500.0); 8].into();
    let empty: Samples = Vec::<f32>::new().into();
    for s in [c, empty] {
        let mut buf = Vec::new();
        let r = write_wav_meta(&mut buf, &s, 8000.0, WavSampleFormat::Pcm16, Some(&m));
        assert!(matches!(r, Err(Error::HzScaleInteger)), "{r:?}");
        assert!(buf.is_empty());
        let mut buf = Vec::new();
        write_wav_meta(&mut buf, &s, 8000.0, WavSampleFormat::Float32, Some(&m)).unwrap();
        assert!(!buf.is_empty());
    }
}

#[test]
fn metadata_without_the_flag_never_blocks() {
    for m in [
        String::new(),
        "{}".to_string(),
        "null".to_string(),
        r#"{"params":{"hz_scale":"yes"}}"#.to_string(),
        meta(false),
        // Old metadata (before the field existed): `hz_scale` removed from the JSON.
        {
            let mut v: serde_json::Value = serde_json::from_str(&meta(true)).unwrap();
            let params = v["params"].as_object_mut().unwrap();
            assert!(params.remove("hz_scale").is_some());
            v.to_string()
        },
    ] {
        assert!(!meta_is_hz_scale(Some(&m)), "{m}");
        for t in SampleType::ALL {
            assert!(check_hz_scale_format(Some(&m), t).is_ok(), "{m} {t:?}");
        }
        let mut buf = Vec::new();
        let s: Samples = vec![0.5f32; 4].into();
        write_wav_meta(&mut buf, &s, 8000.0, WavSampleFormat::Pcm16, Some(&m)).unwrap();
    }
    // The flag survives a JSON round trip of the metadata.
    let parsed = DocMeta::parse(&meta(true)).unwrap();
    assert!(parsed.params.hz_scale);
    assert!(meta_is_hz_scale(Some(&parsed.to_json())));
}
