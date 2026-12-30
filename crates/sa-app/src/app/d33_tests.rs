//! D-33 / G-2: the bit file a bit viewer was opened from is never overwritten by an export
//! (Save… of the decoded text, Save bits).

use super::*;

#[test]
fn d33_bit_viewer_source_file_is_never_overwritten() {
    let d = std::env::temp_dir().join(format!("sa-d33-src-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let src = d.join("bits.txt");
    std::fs::write(&src, "0101").unwrap();
    let mut a = SaApp::with_context(egui::Context::default(), None, Default::default());
    let mut b = crate::bits_view::BitWin::from_file(1, "bits.txt", std::fs::read(&src).unwrap());
    b.source = Some(src.clone());
    a.bitwins.push(b);
    assert_eq!(a.source_hit(std::slice::from_ref(&src)), Some(src.clone()));
    a.write_export(&src, b"decoded text");
    assert_eq!(std::fs::read_to_string(&src).unwrap(), "0101");
    assert!(
        a.errors.iter().any(|e| e.contains("Refusing")),
        "{:?}",
        a.errors
    );
    // Another file is written.
    let other = d.join("decoded.txt");
    a.write_export(&other, b"decoded text");
    assert_eq!(std::fs::read_to_string(&other).unwrap(), "decoded text");
    let _ = std::fs::remove_dir_all(&d);
}
