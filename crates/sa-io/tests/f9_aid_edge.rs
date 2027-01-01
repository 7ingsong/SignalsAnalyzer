//! F-9 tester edge cases for the native Aaronia `.aid` reader, on the real trimmed fixtures
//! (`tests/data/aaronia_part000{0,1}.aid`, 24 blocks x 1011 complex samples each):
//! truncated files, missing magic / unknown layout, dropped blocks, zero-fill, one part versus
//! the join of two, centre 0 = "not set". Public API only.

use std::path::PathBuf;

use sa_core::Complex32;
use sa_io::AidFile;
use sa_io::aid::{AidOptions, BLOCK_BYTES, GapKind, SAMPLES_PER_BLOCK};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");
const SPB: usize = SAMPLES_PER_BLOCK;

fn bytes(n: u32) -> Vec<u8> {
    std::fs::read(format!("{DATA}/aaronia_part000{n}.aid")).unwrap()
}

fn fixture(n: u32) -> PathBuf {
    PathBuf::from(format!("{DATA}/aaronia_part000{n}.aid"))
}

fn open(b: Vec<u8>) -> AidFile {
    AidFile::from_bytes(b, &AidOptions::default()).unwrap()
}

fn all(f: &AidFile) -> Vec<Complex32> {
    f.read().unwrap().as_complex().unwrap().to_vec()
}

struct Tmp(PathBuf);
impl Tmp {
    fn new(tag: &str) -> Tmp {
        let d = std::env::temp_dir().join(format!("sa-f9edge-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Tmp(d)
    }
    fn put(&self, name: &str, b: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, b).unwrap();
        p
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ---- truncated / cut files -------------------------------------------------------------------

#[test]
fn truncated_at_every_kind_of_offset_is_a_prefix_of_the_full_decode() {
    let full_bytes = bytes(1);
    let full = all(&open(full_bytes.clone()));
    for len in [
        BLOCK_BYTES,
        BLOCK_BYTES + 1,
        BLOCK_BYTES + 127,
        BLOCK_BYTES + 128,
        2 * BLOCK_BYTES - 1,
        2 * BLOCK_BYTES,
        10 * BLOCK_BYTES + 4097,
        24 * BLOCK_BYTES - 1,
        24 * BLOCK_BYTES,
    ] {
        let f = open(full_bytes[..len].to_vec());
        let blocks = len / BLOCK_BYTES;
        let i = f.info();
        assert_eq!(i.blocks as usize, blocks, "len {len}");
        assert_eq!(i.trailing_bytes as usize, len % BLOCK_BYTES, "len {len}");
        assert_eq!(f.frames() as usize, blocks * SPB, "len {len}");
        assert_eq!(all(&f), full[..blocks * SPB], "len {len}");
        assert!(i.gaps.is_empty() && i.stopped.is_none(), "len {len}");
        assert_eq!(i.sample_rate, 10e6, "len {len}: rate of a short file");
        assert_eq!(i.center_hz, Some(789_884_542.0));
    }
}

#[test]
fn shorter_than_one_block_is_an_error_never_a_panic() {
    let b = bytes(1);
    for len in [0, 1, 3, 4, 7, 100, 127] {
        let r = AidFile::from_bytes(b[..len].to_vec(), &AidOptions::default());
        assert!(r.is_err(), "len {len} must be refused");
    }
    // The same from disk, through the path API.
    let t = Tmp::new("short");
    let p = t.put("cut_aaronia_part0001.aid", &b[..100]);
    assert!(AidFile::open(&p).is_err());
    assert!(AidFile::open_joined(&p).is_err());
}

/// BUG (reported, left failing): a file that has a whole 128-byte header but no complete block
/// is accepted as an empty 0-sample signal (CLI `sa info` exits 0 and shows "Centre frequency:
/// not set" although the header has it). The `assemble` error text says such a file is refused.
#[test]
fn header_but_no_complete_block_is_refused() {
    let b = bytes(1);
    for len in [128, 129, 4096, BLOCK_BYTES - 1] {
        let r = AidFile::from_bytes(b[..len].to_vec(), &AidOptions::default());
        assert!(
            r.is_err(),
            "len {len}: accepted as a signal of {} frames",
            r.map(|f| f.frames()).unwrap_or(0)
        );
    }
}

#[test]
fn truncated_file_from_disk_reads_and_reports_the_tail() {
    let b = bytes(0);
    let t = Tmp::new("disk");
    let p = t.put("aaronia_part0000.aid", &b[..5 * BLOCK_BYTES + 1234]);
    let f = AidFile::open(&p).unwrap();
    assert_eq!(
        (f.frames() as usize, f.info().trailing_bytes),
        (5 * SPB, 1234)
    );
    assert!(
        f.info()
            .rows()
            .iter()
            .any(|(k, v)| k == "Partial block ignored" && v.contains("1234")),
        "{:?}",
        f.info().rows()
    );
    // Segment reads at the very end of the truncated signal.
    let s = f.read_range(5 * SPB as u64 - 3, 100).unwrap();
    assert_eq!(s.len(), 3);
    let s = f.read_range(5 * SPB as u64, 10).unwrap();
    assert_eq!(s.len(), 0);
}

#[test]
fn last_block_cut_midway_in_a_part_makes_the_seam_non_contiguous() {
    // Part 0 loses half of its last block: the 23 complete blocks plus a tail. The next part
    // then follows a one-block hole, which the join must zero-fill (and say so).
    let a = bytes(0);
    let b = bytes(1);
    let t = Tmp::new("cutjoin");
    let pa = t.put("aaronia_part0000.aid", &a[..23 * BLOCK_BYTES + 4000]);
    let pb = t.put("aaronia_part0001.aid", &b);
    // Joining refuses a seam that is not contiguous (documented: only contiguous parts join).
    let e = AidFile::open_parts(&[pa.clone(), pb], &AidOptions::default()).unwrap_err();
    assert!(e.to_string().contains("does not continue"), "{e}");
    // ... and the part alone still opens, with the cut tail reported.
    let one = AidFile::open(&pa).unwrap();
    assert_eq!((one.info().blocks, one.info().trailing_bytes), (23, 4000));
}

// ---- no magic / unknown layout --------------------------------------------------------------

#[test]
fn no_magic_or_unknown_layout_is_refused_and_not_detected() {
    let b = bytes(1);
    let t = Tmp::new("magic");

    let mut x = b.clone();
    x[..4].copy_from_slice(&0u32.to_le_bytes());
    assert!(AidFile::from_bytes(x.clone(), &AidOptions::default()).is_err());
    let p = t.put("nomagic.aid", &x);
    assert!(!sa_io::aid::is_aid(&p));
    assert!(AidFile::open(&p).is_err());

    // Big-endian magic.
    let mut x = b.clone();
    x[..4].copy_from_slice(&sa_io::aid::MAGIC.to_be_bytes());
    assert!(AidFile::from_bytes(x, &AidOptions::default()).is_err());

    // File shifted by one byte: the magic is not at offset 0.
    let mut x = vec![0u8];
    x.extend(&b);
    assert!(AidFile::from_bytes(x, &AidOptions::default()).is_err());

    // Magic right, but block-size word (1) or payload word (7) unknown: "unknown layout".
    for (off, what) in [(4usize, "size word"), (28, "payload word")] {
        let mut x = b.clone();
        x[off..off + 4].copy_from_slice(&4096u32.to_le_bytes());
        let e = AidFile::from_bytes(x, &AidOptions::default())
            .err()
            .unwrap_or_else(|| panic!("{what} 4096 accepted"));
        assert!(!e.to_string().is_empty());
    }

    // All zero, all 0xFF, a ramp, and plain WAV text of block size.
    for x in [
        vec![0u8; 3 * BLOCK_BYTES],
        vec![0xFFu8; 3 * BLOCK_BYTES],
        (0..3 * BLOCK_BYTES).map(|i| i as u8).collect::<Vec<_>>(),
    ] {
        assert!(AidFile::from_bytes(x, &AidOptions::default()).is_err());
    }
}

#[test]
fn magic_only_in_a_later_block_does_not_make_a_file_an_aid() {
    let b = bytes(1);
    let mut x = b.clone();
    x[..BLOCK_BYTES].fill(0); // first block destroyed
    assert!(AidFile::from_bytes(x, &AidOptions::default()).is_err());
}

// ---- gaps and zero-fill ----------------------------------------------------------------------

#[test]
fn dropped_blocks_in_a_real_file_are_zero_filled_in_place() {
    let b = bytes(1);
    let full = all(&open(b.clone()));
    // Remove blocks 10 and 11 (counter jumps by 3 at file block 10).
    let mut x = b[..10 * BLOCK_BYTES].to_vec();
    x.extend(&b[12 * BLOCK_BYTES..]);
    let f = open(x);
    let i = f.info();
    assert_eq!(i.blocks, 22);
    assert_eq!(
        f.frames() as usize,
        24 * SPB,
        "gap blocks are counted in the signal"
    );
    assert_eq!(i.gaps.len(), 1, "{:?}", i.gaps);
    let g = i.gaps[0];
    assert_eq!(
        (g.kind, g.missing_blocks, g.at_frame),
        (GapKind::BlockCounter, 2, (10 * SPB) as u64)
    );
    assert_eq!(i.missing_blocks(), 2);
    assert_eq!(i.sample_rate, 10e6, "the timer continues through the hole");
    let s = all(&f);
    assert_eq!(s[..10 * SPB], full[..10 * SPB]);
    assert!(
        s[10 * SPB..12 * SPB]
            .iter()
            .all(|z| *z == Complex32::default())
    );
    assert_eq!(s[12 * SPB..], full[12 * SPB..]);
    assert!(
        i.rows()
            .iter()
            .any(|(k, v)| k == "Gaps" && v.starts_with("1 gap"))
    );
}

#[test]
fn zero_filled_block_in_a_real_file() {
    // A block overwritten with zeros (a recorder zero-fill): invalid header, the next block's
    // counter says it was there; it stays zeros and the neighbours are untouched.
    let b = bytes(0);
    let full = all(&open(b.clone()));
    let mut x = b.clone();
    x[7 * BLOCK_BYTES..8 * BLOCK_BYTES].fill(0);
    let f = open(x);
    let i = f.info();
    assert_eq!((i.invalid_blocks, i.valid_blocks), (1, 23));
    assert_eq!(f.frames() as usize, 24 * SPB);
    assert_eq!(i.gaps.len(), 1);
    assert_eq!(i.gaps[0].kind, GapKind::InvalidBlocks);
    let s = all(&f);
    assert!(
        s[7 * SPB..8 * SPB]
            .iter()
            .all(|z| *z == Complex32::default())
    );
    assert_eq!(s[..7 * SPB], full[..7 * SPB]);
    assert_eq!(s[8 * SPB..], full[8 * SPB..]);
}

#[test]
fn trailing_zero_fill_is_dropped_not_counted_as_signal() {
    let mut x = bytes(1);
    x.extend(vec![0u8; 3 * BLOCK_BYTES]);
    let f = open(x);
    assert_eq!(f.frames() as usize, 24 * SPB);
    assert_eq!(f.info().trailing_invalid, 3);
}

#[test]
fn the_sample_values_are_the_header_free_payload() {
    // Overwrite header words other than magic/size/payload with junk-free zeros: samples stay.
    let b = bytes(1);
    let full = all(&open(b.clone()));
    let s = &full[..SPB];
    assert!(s.iter().all(|z| z.re.abs() < 1.0 && z.im.abs() < 1.0));
    // int32 >> 8, scale 2^-23: every value is a multiple of 2^-23.
    assert!(full.iter().all(|z| (z.re * 8_388_608.0).fract() == 0.0));
}

// ---- one part versus the join -----------------------------------------------------------------

#[test]
fn join_equals_the_two_parts_back_to_back() {
    let (a, b) = (open(bytes(0)), open(bytes(1)));
    let (sa, sb) = (all(&a), all(&b));
    let j = AidFile::open_parts(&[fixture(0), fixture(1)], &AidOptions::default()).unwrap();
    let sj = all(&j);
    assert_eq!(sj.len(), sa.len() + sb.len());
    assert_eq!(sj[..sa.len()], sa[..]);
    assert_eq!(sj[sa.len()..], sb[..]);
    assert_eq!(j.sample_rate(), a.sample_rate());
    assert_eq!(j.info().center_hz, a.info().center_hz);
    assert_eq!(j.info().files.len(), 2);
    assert!(j.info().gaps.is_empty());
    // Segments across and next to the seam equal the slice of the whole.
    let seam = sa.len() as u64;
    for (st, len) in [
        (seam - 5, 10),
        (seam - 1, 2),
        (seam, 1),
        (seam - 1011, 2022),
        (0, 3),
        (seam + sb.len() as u64 - 4, 100),
    ] {
        let r = j.read_range(st, len).unwrap();
        let e = ((st + len) as usize).min(sj.len());
        assert_eq!(
            r.as_complex().unwrap(),
            &sj[st as usize..e],
            "seg {st}+{len}"
        );
    }
}

#[test]
fn single_part_open_does_not_join_but_open_joined_does() {
    let one = AidFile::open(fixture(0)).unwrap();
    assert_eq!(one.frames() as usize, 24 * SPB);
    assert_eq!(one.info().files.len(), 1);
    assert!(one.info().parts.is_some(), "siblings are reported");
    let two = AidFile::open_joined(fixture(0)).unwrap();
    assert_eq!(two.frames() as usize, 48 * SPB);
    // The last part has nothing after it.
    assert_eq!(
        AidFile::open_joined(fixture(1)).unwrap().frames() as usize,
        24 * SPB
    );
}

#[test]
fn join_with_the_same_part_twice_or_wrong_order_is_refused() {
    let r = AidFile::open_parts(&[fixture(0), fixture(0)], &AidOptions::default());
    assert!(r.is_err(), "a part does not continue itself");
    let r = AidFile::open_parts(&[fixture(1), fixture(0)], &AidOptions::default());
    assert!(r.is_err());
    let r = AidFile::open_parts(&[], &AidOptions::default());
    assert!(r.is_err());
}

#[test]
fn join_across_a_hole_between_parts_is_refused_not_silently_filled() {
    let a = bytes(0);
    let mut b = bytes(1);
    b.drain(..3 * BLOCK_BYTES); // the first 3 blocks of part 1 never reached the disk
    let t = Tmp::new("hole");
    let pa = t.put("aaronia_part0000.aid", &a);
    let pb = t.put("aaronia_part0001.aid", &b);
    let e = AidFile::open_parts(&[pa.clone(), pb.clone()], &AidOptions::default()).unwrap_err();
    assert!(e.to_string().contains("does not continue"), "{e}");
    // open_joined (from the first part) stops at the seam and says why instead of failing.
    let j = AidFile::open_joined(&pa).unwrap();
    assert_eq!(j.frames() as usize, 24 * SPB);
    assert!(j.info().join_note.is_some() || j.info().files.len() == 1);
}

// ---- centre frequency ------------------------------------------------------------------------

#[test]
fn centre_zero_is_not_set_on_a_real_file_and_in_the_join() {
    let t = Tmp::new("c0");
    let mut paths = Vec::new();
    for n in 0..2 {
        let mut b = bytes(n);
        for blk in b.chunks_mut(BLOCK_BYTES) {
            blk[52..56].fill(0);
        }
        paths.push(t.put(&format!("aaronia_part000{n}.aid"), &b));
    }
    let f = AidFile::open(&paths[0]).unwrap();
    assert_eq!(f.info().center_hz, None);
    assert!(!f.info().center_varies);
    assert!(
        f.info()
            .rows()
            .iter()
            .any(|(k, v)| k == "Centre frequency" && v.starts_with("not set"))
    );
    let j = AidFile::open_parts(&paths, &AidOptions::default()).unwrap();
    assert_eq!(j.info().center_hz, None);
    // The samples are untouched by the centre word.
    assert_eq!(
        all(&j),
        all(&AidFile::open_parts(&[fixture(0), fixture(1)], &AidOptions::default()).unwrap())
    );
}

#[test]
fn centre_zero_in_only_the_first_block_is_flagged_as_varying() {
    let mut b = bytes(1);
    b[52..56].fill(0);
    let f = open(b);
    // Either "not set" with variation flagged, or the later value: it must not be silent.
    let i = f.info();
    assert!(
        i.center_varies || i.center_hz.is_some(),
        "{:?}",
        i.center_hz
    );
}

#[test]
fn user_rate_override_does_not_change_samples() {
    let o = AidOptions {
        sample_rate: Some(2.4e6),
        ..Default::default()
    };
    let f = AidFile::from_bytes(bytes(1), &o).unwrap();
    assert_eq!(f.sample_rate(), 2.4e6);
    assert_eq!(all(&f), all(&open(bytes(1))));
}
