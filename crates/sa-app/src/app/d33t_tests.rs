//! Tester D-33 / G-2: Save… of the decoded text never writes over the bit file a viewer was
//! opened from, however the path is spelled (`./`, `sub/../`, a symlink), with several
//! viewers open; a viewer of demodulated bits (no file) blocks nothing; the source list
//! follows the open viewers.

use super::*;

fn app_with_viewer(src: &Path, id: u64) -> SaApp {
    let mut a = SaApp::with_context(egui::Context::default(), None, Default::default());
    let mut b = crate::bits_view::BitWin::from_file(id, "bits.txt", std::fs::read(src).unwrap());
    b.source = Some(src.to_path_buf());
    a.bitwins.push(b);
    a
}

#[test]
fn d33t_save_never_overwrites_the_bit_file_by_any_name() {
    let d = std::env::temp_dir().join(format!("sa-d33t-src-{}", std::process::id()));
    std::fs::create_dir_all(d.join("sub")).unwrap();
    let src = d.join("bits.txt");
    std::fs::write(&src, "0111101").unwrap();
    let other_src = d.join("other.txt");
    std::fs::write(&other_src, "1100").unwrap();
    let mut a = app_with_viewer(&src, 1);
    // A second viewer of another file, and one of demodulated bits (no file).
    let mut b = crate::bits_view::BitWin::from_file(2, "other.txt", b"1100".to_vec());
    b.source = Some(other_src.clone());
    a.bitwins.push(b);
    a.bitwins
        .push(crate::bits_view::BitWin::new(3, "demod", vec![1, 0, 1]));
    let files = a.source_files();
    assert!(
        files.contains(&src) && files.contains(&other_src),
        "{files:?}"
    );
    assert_eq!(files.len(), 2, "{files:?}");
    // `mut` is only needed for the Unix symlink case below.
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut names = vec![
        src.clone(),
        d.join(".").join("bits.txt"),
        d.join("sub").join("..").join("bits.txt"),
        other_src.clone(),
    ];
    #[cfg(unix)]
    {
        let link = d.join("link.txt");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&src, &link).unwrap();
        names.push(link);
    }
    for name in &names {
        let n = a.errors.len();
        a.write_export(name, b"DECODED TEXT");
        assert_eq!(a.errors.len(), n + 1, "{name:?} written");
        assert!(a.errors.last().unwrap().contains("Refusing"));
    }
    assert_eq!(std::fs::read_to_string(&src).unwrap(), "0111101");
    assert_eq!(std::fs::read_to_string(&other_src).unwrap(), "1100");
    // Any other file is written (a new one and an existing non-source one).
    let out = d.join("decoded.txt");
    let _ = std::fs::remove_file(&out);
    a.write_export(&out, "Ünïcode text\n".as_bytes());
    assert_eq!(std::fs::read_to_string(&out).unwrap(), "Ünïcode text\n");
    a.write_export(&out, b"again");
    assert_eq!(std::fs::read_to_string(&out).unwrap(), "again");
    // Viewer closed: its file is no longer a source of this session.
    a.bitwins
        .retain(|w| w.source.as_deref() != Some(src.as_path()));
    assert_eq!(a.source_files(), vec![other_src.clone()]);
    let _ = std::fs::remove_dir_all(&d);
}
