use super::*;

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");

fn fixture(n: u32) -> PathBuf {
    PathBuf::from(format!("{DATA}/aaronia_part000{n}.aid"))
}

/// One synthetic block: sample `k` is `I = seed * 10000 + k`, `Q = -I` (stored `<< 8`).
fn mk_block(counter: u32, timer: u32, centre: u32, sctr: u32, seed: i32) -> Vec<u8> {
    let mut w = vec![0u32; 2048];
    w[0] = MAGIC;
    w[1] = 2048;
    w[2] = counter;
    w[7] = 2022;
    w[8] = timer;
    w[13] = centre;
    w[22] = sctr;
    w[24] = 0x8000_0000;
    w[25] = 0xFFFF_0000;
    for k in 0..SAMPLES_PER_BLOCK {
        let v = seed.wrapping_mul(10_000).wrapping_add(k as i32);
        w[26 + 2 * k] = (v << 8) as u32;
        w[27 + 2 * k] = ((-v) << 8) as u32;
    }
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Blocks with the given counters; timer follows the counter at `period` µs per block.
fn stream(counters: &[u32], period: f64, t0: u32, centre: u32) -> Vec<u8> {
    counters
        .iter()
        .flat_map(|&c| {
            let t = t0.wrapping_add((f64::from(c) * period).floor() as u32);
            mk_block(c, t, centre, c.wrapping_mul(1011), c as i32)
        })
        .collect()
}

fn open(bytes: Vec<u8>) -> AidFile {
    AidFile::from_bytes(bytes, &AidOptions::default()).unwrap()
}

fn re(s: &Samples, i: usize) -> f32 {
    s.as_complex().unwrap()[i].re
}

fn v(x: i32) -> f32 {
    x as f32 / 8_388_608.0
}

#[test]
fn detect_by_magic_not_extension() {
    assert!(is_aid(&fixture(0)));
    assert!(!is_aid(Path::new("/nonexistent/x.aid")));
    let d = std::env::temp_dir().join(format!("sa-aid-detect-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    // The data of a .aid under another extension is detected; a .aid that is not one is not.
    std::fs::copy(fixture(0), d.join("renamed.bin")).unwrap();
    std::fs::write(d.join("fake.aid"), b"RIFFxxxxxxxxxxxx").unwrap();
    std::fs::write(d.join("empty.aid"), b"").unwrap();
    assert!(is_aid(&d.join("renamed.bin")));
    assert!(!is_aid(&d.join("fake.aid")));
    assert!(!is_aid(&d.join("empty.aid")));
    assert!(AidFile::open(d.join("fake.aid")).is_err());
    assert!(AidFile::open(d.join("empty.aid")).is_err());
    std::fs::remove_dir_all(&d).unwrap();
}

/// Expected values come from an independent numpy read of the real files (`int32 >> 8`).
#[test]
fn real_fixture_values() {
    let f = AidFile::open(fixture(1)).unwrap(); // first 24 blocks of a real part
    let i = f.info();
    assert_eq!((i.blocks, i.valid_blocks, i.frames), (24, 24, 24 * 1011));
    assert_eq!(i.center_hz, Some(789_884_542.0));
    assert_eq!(i.sample_rate, 10e6);
    assert!(matches!(
        i.rate_source,
        RateSource::HeaderTimer { snapped: true, .. }
    ));
    assert!(i.gaps.is_empty() && i.stopped.is_none());
    let s = f.read().unwrap();
    let c = s.as_complex().unwrap();
    let at = |b: usize, k: usize| (c[b * 1011 + k].re, c[b * 1011 + k].im);
    assert_eq!(at(0, 0), (v(26), v(-430)));
    assert_eq!(at(0, 1), (v(-149), v(-180)));
    // The last sample of block 0 (an older converter dropped it) and the one before.
    assert_eq!(at(0, 1010), (v(-248), v(692)));
    assert_eq!(at(0, 1009), (v(-62), v(583)));
    assert_eq!(at(1, 0), (v(-346), v(700)));
    assert_eq!(at(1, 1), (v(-347), v(597)));
    assert_eq!(at(1, 1010), (v(181), v(917)));
    assert_eq!(at(23, 0), (v(43), v(-274)));
    assert_eq!(at(23, 1010), (v(823), v(-741)));
    // The last 24 blocks of the previous real part.
    let p = AidFile::open(fixture(0)).unwrap().read().unwrap();
    let c = p.as_complex().unwrap();
    assert_eq!((c[0].re, c[0].im), (v(-492), v(738)));
    assert_eq!((c[1010].re, c[1010].im), (v(-606), v(485)));
    assert_eq!((c[1011].re, c[1011].im), (v(-415), v(125)));
    assert_eq!((c[2021].re, c[2021].im), (v(-604), v(-1050)));
    assert_eq!((c[23 * 1011].re, c[23 * 1011].im), (v(512), v(309)));
    assert_eq!(
        (c[24 * 1011 - 1].re, c[24 * 1011 - 1].im),
        (v(241), v(-539))
    );
}

#[test]
fn real_parts_are_contiguous_and_join() {
    let (a, b) = (fixture(0), fixture(1));
    let j = AidFile::open_parts(&[a.clone(), b.clone()], &AidOptions::default()).unwrap();
    let i = j.info();
    assert_eq!((i.files.len(), i.blocks, i.frames), (2, 48, 48 * 1011));
    assert_eq!(i.sample_rate, 10e6);
    assert!(i.gaps.is_empty());
    // One stream: block 24 of the joined signal is block 0 of part 1.
    let s = j.read().unwrap();
    assert_eq!(re(&s, 24 * 1011), v(26));
    assert_eq!(re(&s, 24 * 1011 - 1), v(241));
    // Sibling detection from the file name (prefix `aaronia`, parts 0 and 1).
    let one = AidFile::open(&a).unwrap();
    let parts = one.info().parts.as_ref().unwrap();
    assert_eq!((parts.files.len(), parts.index), (2, 0));
    assert_eq!(parts.files[0].link_next, Some(Link::Contiguous));
    assert!(
        parts.describe().contains("part 1 of 2") && parts.describe().contains("contiguous"),
        "{}",
        parts.describe()
    );
    // open_joined from part 0 reads both; from part 1 only itself.
    let all = AidFile::open_joined(&a).unwrap();
    assert_eq!(all.frames(), 48 * 1011);
    assert_eq!(AidFile::open_joined(&b).unwrap().frames(), 24 * 1011);
    // The wrong order is not contiguous.
    let e = AidFile::open_parts(&[b, a], &AidOptions::default()).unwrap_err();
    assert!(e.to_string().contains("does not continue"), "{e}");
}

#[test]
fn rate_snapping() {
    assert_eq!(snap_rate(9_999_806.0, 25_780.0), Some(10e6));
    assert_eq!(snap_rate(10_240_000.0, 1e6), Some(10_240_000.0));
    assert_eq!(snap_rate(2_400_050.0, 1e6), Some(2_400_000.0));
    assert_eq!(snap_rate(61_440_000.0, 1e6), Some(61_440_000.0));
    // Nothing round fits: no snapping.
    assert_eq!(snap_rate(4_500.0, 1e6), None);
    assert_eq!(snap_rate(0.0, 1e6), None);
    assert_eq!(snap_rate(f64::NAN, 1e6), None);
    // 400 kHz must not become 0 on the 1 MHz grid.
    assert_eq!(snap_rate(400_010.0, 1e6), Some(400_000.0));
}

#[test]
fn rate_10_24_mhz_synthetic_with_timer_wrap() {
    let period = 1011.0 / 10.24e6 * 1e6;
    let counters: Vec<u32> = (0..300).collect();
    // The 32-bit timer wraps in the middle of the file.
    let f = open(stream(&counters, period, u32::MAX - 15_000, 1));
    assert_eq!(f.sample_rate(), 10_240_000.0);
    assert!(matches!(
        f.info().rate_source,
        RateSource::HeaderTimer { snapped: true, .. }
    ));
}

#[test]
fn rate_of_short_files() {
    let period = 101.1;
    // Two blocks: a (coarse) estimate from one step still snaps to 10 MHz.
    let f = open(stream(&[0, 1], period, 5_000, 1));
    assert_eq!(f.sample_rate(), 10e6);
    // One block: no timer span -> assumed, and flagged.
    let f = open(stream(&[0], period, 5_000, 1));
    assert_eq!(f.sample_rate(), FALLBACK_SAMPLE_RATE);
    assert_eq!(f.info().rate_source, RateSource::Assumed);
    assert!(f.info().rows().iter().any(|(_, t)| t.contains("assumed")));
    // A frozen timer is implausible: assumed.
    let mut b = mk_block(0, 7, 1, 0, 0);
    b.extend(mk_block(1, 7, 1, 1011, 1));
    assert_eq!(open(b).info().rate_source, RateSource::Assumed);
}

#[test]
fn user_rate_override_wins() {
    let o = AidOptions {
        sample_rate: Some(2.5e6),
        ..Default::default()
    };
    let f = AidFile::from_bytes(stream(&[0, 1, 2], 101.1, 0, 1), &o).unwrap();
    assert_eq!(f.sample_rate(), 2.5e6);
    assert_eq!(f.info().rate_source, RateSource::User);
    assert_eq!(f.read_signal().unwrap().info.sample_rate, 2.5e6);
    let bad = AidOptions {
        sample_rate: Some(-1.0),
        ..Default::default()
    };
    assert!(AidFile::from_bytes(stream(&[0, 1], 101.1, 0, 1), &bad).is_err());
}

#[test]
fn centre_is_unsigned_and_zero_means_unset() {
    let f = open(stream(&[0, 1, 2], 101.1, 0, 2_400_000_000));
    assert_eq!(f.info().center_hz, Some(2.4e9));
    assert!(!f.info().center_varies);
    let unset = open(stream(&[0, 1], 101.1, 0, 0));
    assert_eq!(unset.info().center_hz, None);
    // Info says so (the row is not left out).
    assert!(
        unset
            .info()
            .rows()
            .iter()
            .any(|(k, t)| k == "Centre frequency" && t.starts_with("not set"))
    );
    // A centre that changes inside the file is flagged.
    let mut b = mk_block(0, 0, 100, 0, 0);
    b.extend(mk_block(1, 101, 200, 1011, 1));
    let f = open(b);
    assert!(f.info().center_varies);
    assert_eq!(f.info().center_hz, Some(100.0));
}

#[test]
fn block_counter_gap_is_zero_filled() {
    let f = open(stream(&[0, 1, 2, 5, 6], 101.1, 0, 1));
    let i = f.info();
    assert_eq!(i.frames, 7 * 1011);
    assert_eq!(i.gaps.len(), 1);
    let g = i.gaps[0];
    assert_eq!(
        (g.missing_blocks, g.at_frame, g.file_block, g.kind),
        (2, 3 * 1011, 3, GapKind::BlockCounter)
    );
    assert_eq!(i.missing_blocks(), 2);
    assert!(
        i.rows()
            .iter()
            .any(|(k, t)| k == "Gaps" && t.starts_with("1 gap:"))
    );
    let s = f.read().unwrap();
    let c = s.as_complex().unwrap();
    // Blocks 3 and 4 are zeros, 5 and 6 are the recorded blocks 3 and 4 of the file.
    assert!(
        c[3 * 1011..5 * 1011]
            .iter()
            .all(|z| *z == Complex32::default())
    );
    assert_eq!(c[2 * 1011].re, v(2 * 10_000));
    assert_eq!(c[5 * 1011].re, v(5 * 10_000));
    assert_eq!(c[7 * 1011 - 1].re, v(6 * 10_000 + 1010));
    // The timer continues through the gap: the rate is not disturbed.
    assert_eq!(f.sample_rate(), 10e6);
    // Segments over the gap equal the slice of the whole.
    for (st, len) in [(3000, 3000), (3 * 1011 - 1, 2), (0, 7 * 1011), (6000, 5000)] {
        let part = f.read_range(st, len).unwrap();
        let e = (st + len).min(7 * 1011) as usize;
        assert_eq!(part.as_complex().unwrap(), &c[st as usize..e]);
    }
}

#[test]
fn sample_counter_jump_adds_a_gap() {
    // Block counter continuous, the sample counter says 3 blocks passed.
    let mut b = mk_block(0, 0, 1, 0, 0);
    b.extend(mk_block(1, 101, 1, 1011, 1));
    b.extend(mk_block(2, 202, 1, 4 * 1011, 2));
    let f = open(b);
    assert_eq!(f.info().gaps.len(), 1);
    assert_eq!(f.info().gaps[0].kind, GapKind::SampleCounter);
    assert_eq!(f.info().gaps[0].missing_blocks, 2);
    assert_eq!(f.frames(), 5 * 1011);
    // A sample counter that is not a multiple of 1011 apart is ignored (and counted).
    let mut b = mk_block(0, 0, 1, 0, 0);
    b.extend(mk_block(1, 101, 1, 1234, 1));
    let f = open(b);
    assert!(f.info().gaps.is_empty());
    assert_eq!(f.info().counter_anomalies, 1);
}

#[test]
fn big_jump_stops_decoding() {
    let o = AidOptions {
        max_gap_blocks: 100,
        ..Default::default()
    };
    let b = stream(&[0, 1, 2, 500, 501], 101.1, 0, 1);
    let f = AidFile::from_bytes(b.clone(), &o).unwrap();
    let st = f.info().stopped.unwrap();
    assert_eq!(
        (st.file_block, st.reason),
        (3, StopReason::JumpTooLarge { blocks: 497 })
    );
    assert_eq!(f.frames(), 3 * 1011);
    assert!(f.info().rows().iter().any(|(k, _)| k == "Decoding stopped"));
    // Exactly at the limit is still filled.
    let ok = stream(&[0, 1, 102], 101.1, 0, 1);
    assert_eq!(AidFile::from_bytes(ok, &o).unwrap().frames(), 103 * 1011);
    let over = stream(&[0, 1, 103], 101.1, 0, 1);
    assert!(
        AidFile::from_bytes(over, &o)
            .unwrap()
            .info()
            .stopped
            .is_some()
    );
}

#[test]
fn repeated_or_backwards_counter_stops() {
    let f = open(stream(&[0, 1, 1, 2], 101.1, 0, 1));
    assert_eq!(
        f.info().stopped.unwrap().reason,
        StopReason::CounterRepeated
    );
    assert_eq!(f.frames(), 2 * 1011);
    let f = open(stream(&[5, 6, 3, 4], 101.1, 0, 1));
    assert_eq!(
        f.info().stopped.unwrap().reason,
        StopReason::CounterBackwards
    );
    assert_eq!(f.frames(), 2 * 1011);
}

#[test]
fn counter_wraps_at_32_bits() {
    let f = open(stream(&[u32::MAX - 1, u32::MAX, 0, 1], 101.1, 0, 1));
    assert!(f.info().gaps.is_empty() && f.info().stopped.is_none());
    assert_eq!(f.frames(), 4 * 1011);
}

#[test]
fn truncated_block_is_ignored() {
    let mut b = stream(&[0, 1, 2], 101.1, 0, 1);
    b.extend(&mk_block(3, 303, 1, 3033, 3)[..5000]);
    let f = open(b);
    assert_eq!(f.info().blocks, 3);
    assert_eq!(f.info().trailing_bytes, 5000);
    assert_eq!(f.frames(), 3 * 1011);
    assert!(
        f.info()
            .rows()
            .iter()
            .any(|(k, _)| k == "Partial block ignored")
    );
    // A header only: no complete block, refused (not a panic).
    assert!(
        AidFile::from_bytes(
            mk_block(0, 0, 1, 0, 0)[..100].to_vec(),
            &AidOptions::default()
        )
        .is_err()
    );
}

#[test]
fn bad_blocks() {
    // Bad magic in the middle: one block of zeros, the counter of the next decides.
    let mut b = stream(&[0, 1, 2, 3], 101.1, 0, 1);
    b[2 * BLOCK_BYTES] ^= 0xFF;
    let f = open(b);
    let i = f.info();
    assert_eq!(
        (i.invalid_blocks, i.valid_blocks, i.frames),
        (1, 3, 4 * 1011)
    );
    assert_eq!(i.gaps.len(), 1);
    assert_eq!(
        (i.gaps[0].kind, i.gaps[0].missing_blocks),
        (GapKind::InvalidBlocks, 1)
    );
    let s = f.read().unwrap();
    assert!(
        s.as_complex().unwrap()[2 * 1011..3 * 1011]
            .iter()
            .all(|z| *z == Complex32::default())
    );
    assert_eq!(re(&s, 3 * 1011), v(3 * 10_000));
    // Wrong payload word in the middle: the same.
    let mut b = stream(&[0, 1, 2, 3], 101.1, 0, 1);
    b[BLOCK_BYTES + 28] = 7;
    assert_eq!(open(b).info().invalid_blocks, 1);
    // Invalid blocks at the end are dropped.
    let mut b = stream(&[0, 1, 2, 3], 101.1, 0, 1);
    b[3 * BLOCK_BYTES] = 0;
    b[2 * BLOCK_BYTES] = 0;
    let f = open(b);
    assert_eq!((f.info().trailing_invalid, f.frames()), (2, 2 * 1011));
    // The first block must be valid.
    let mut b = stream(&[0, 1], 101.1, 0, 1);
    b[0] ^= 0xFF;
    assert!(AidFile::from_bytes(b, &AidOptions::default()).is_err());
    let mut b = stream(&[0, 1], 101.1, 0, 1);
    b[28] = 7; // word 7: an unknown layout
    let e = AidFile::from_bytes(b, &AidOptions::default()).unwrap_err();
    assert!(e.to_string().contains("not known"), "{e}");
    // A long run of invalid blocks stops decoding.
    let o = AidOptions {
        max_gap_blocks: 3,
        ..Default::default()
    };
    let mut b = stream(&[0, 1, 2, 3, 4, 5, 6, 7], 101.1, 0, 1);
    for k in 2..7 {
        b[k * BLOCK_BYTES] = 0;
    }
    let f = AidFile::from_bytes(b, &o).unwrap();
    assert_eq!(f.info().stopped.unwrap().reason, StopReason::TooManyInvalid);
    assert_eq!(f.info().stopped.unwrap().file_block, 2);
    assert_eq!(f.frames(), 2 * 1011);
}

#[test]
fn offsets_above_4_gib_use_u64() {
    // 700 000 blocks = 5.7 GB, synthetic headers (no data); the timer starts near its wrap.
    let n = 700_000u64;
    let mut sc = Scanner::new(MAX_GAP_BLOCKS, MAX_TOTAL_FILL_BLOCKS);
    for i in 0..n {
        let t = (u32::MAX - 1_000).wrapping_add((i as f64 * 101.1) as u32);
        sc.feed(
            i,
            Some(BlockHdr {
                counter: i as u32,
                timer: t,
                centre: 1,
                sample_counter: (i * 1011) as u32,
            }),
        );
    }
    assert!(n * BLOCK_BYTES as u64 > 1 << 32);
    assert_eq!((sc.runs.len(), sc.out_blocks, sc.valid_blocks), (1, n, n));
    assert!(sc.gaps.is_empty() && sc.stop.is_none() && sc.counter_anomalies == 0);
    assert_eq!(sc.rate().0, 10e6);
    // The byte offset of the last block does not wrap.
    assert_eq!((n - 1) * BLOCK_BYTES as u64, 5_734_391_808);
}

/// Removes the directory when dropped, also when an assertion fails.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let d = std::env::temp_dir().join(format!("sa-aid-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        TempDir(d)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A real 5 GiB sparse file. Linux and macOS only: on Windows / NTFS `set_len` allocates the
/// whole file (`offsets_above_4_gib_use_u64` covers the arithmetic everywhere).
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn sparse_file_above_4_gib() {
    let d = TempDir::new("sparse");
    let p = d.0.join("big.aid");
    let size = 5u64 << 30;
    let f = std::fs::File::create(&p).unwrap();
    if f.set_len(size).is_err() {
        return; // no sparse files here
    }
    drop(f);
    // All zeros: not an .aid file.
    assert!(!is_aid(&p));
    assert!(AidFile::open(&p).is_err());
    // One valid block, then (sparse) zeros: opens, the invalid run stops decoding.
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
        f.write_all(&mk_block(0, 0, 1, 0, 0)).unwrap();
    }
    let a = AidFile::open(&p).unwrap();
    assert_eq!(a.info().file_len, size);
    assert_eq!(a.info().blocks, size / BLOCK_BYTES as u64);
    assert_eq!(a.frames(), 1011);
    assert_eq!(a.info().stopped.unwrap().reason, StopReason::TooManyInvalid);
    // The cheap probe: no valid last block within the search window.
    assert!(probe_info(&p).is_err());
}

/// Random header words (valid magic, size and payload word) must never panic, and the
/// decoded length always equals `frames`.
#[test]
fn hostile_header_words() {
    let mut x: u64 = 0x2545_F491_4F6C_DD1D;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for round in 0..60 {
        let n = 1 + (rnd() % 12) as usize;
        let mut b = Vec::new();
        for i in 0..n {
            let (c, t, ce, s) = match round % 3 {
                0 => (rnd() as u32, rnd() as u32, rnd() as u32, rnd() as u32),
                1 => (
                    i as u32 + (rnd() % 3) as u32,
                    rnd() as u32,
                    7,
                    (i as u32) * 1011,
                ),
                _ => (i as u32, i as u32 * 101, 7, rnd() as u32),
            };
            let mut blk = mk_block(c, t, ce, s, i as i32);
            // Garbage in the unknown header words and the samples too.
            for k in [3usize, 4, 6, 9, 15, 16, 18, 21] {
                blk[4 * k..4 * k + 4].copy_from_slice(&(rnd() as u32).to_le_bytes());
            }
            if rnd() % 5 == 0 {
                blk[(rnd() % 8192) as usize] = rnd() as u8;
            }
            b.extend(blk);
        }
        if rnd() % 2 == 0 {
            b.truncate(b.len() - (rnd() % 8000) as usize);
        }
        if let Ok(f) = AidFile::from_bytes(b, &AidOptions::default()) {
            let s = f.read().unwrap();
            assert_eq!(s.len() as u64, f.frames());
            let _ = f.info().rows();
            assert!(f.sample_rate().is_finite() && f.sample_rate() > 0.0);
            let _ = f.read_range(u64::MAX - 3, 10).unwrap();
        }
    }
}

#[test]
fn name_parsing() {
    let n = AidName::parse("2026.01.02-03.04.05-AA.BB.CC.DD.EE.FF-7_part0012_1.25s.aid");
    assert_eq!(n.start_local.as_deref(), Some("2026-01-02 03:04:05"));
    assert_eq!((n.part, n.offset_secs), (Some(12), Some(1.25)));
    assert_eq!(n.prefix, "2026.01.02-03.04.05-AA.BB.CC.DD.EE.FF-7");
    let n = AidName::parse("/some/dir/aaronia_part0001.aid");
    assert_eq!(
        (n.part, n.offset_secs, n.start_local.clone()),
        (Some(1), None, None)
    );
    assert_eq!(n.prefix, "aaronia");
    let n = AidName::parse("capture.aid");
    assert_eq!((n.part, n.start_local.clone()), (None, None));
    // Impossible dates and junk are not a start time.
    for bad in [
        "2026.13.02-03.04.05-x_part0.aid",
        "2026.01.02-25.04.05-x.aid",
        "2026.01.02",
        "é.aid",
    ] {
        assert_eq!(AidName::parse(bad).start_local, None, "{bad}");
    }
}

#[test]
fn sibling_parts_contiguity_and_gap_in_us() {
    let d = std::env::temp_dir().join(format!("sa-aid-parts-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let pre = "2026.01.02-03.04.05-AA.BB.CC.DD.EE.FF-7";
    let w = |n: u32, off: &str, counters: &[u32], t0: u32| {
        let p = d.join(format!("{pre}_part{n:04}_{off}s.aid"));
        std::fs::write(&p, stream(counters, 0.0, 0, 1)).ok();
        // Timers: 101.1 µs per block starting at t0 (the counter restarts per part).
        let mut b = Vec::new();
        for (i, &c) in counters.iter().enumerate() {
            b.extend(mk_block(
                c,
                t0 + (i as f64 * 101.1) as u32,
                1,
                c * 1011,
                c as i32,
            ));
        }
        std::fs::write(&p, b).unwrap();
        p
    };
    // Part 0: 100 blocks from t = 1000; part 1 continues at the end of part 0 + one block
    // (contiguous); part 2 starts 5000 µs late; part 4 follows a missing part 3.
    let c: Vec<u32> = (0..100).collect();
    let p0 = w(0, "0.00", &c, 1000);
    let end0 = 1000 + (99.0 * 101.1) as u32;
    let p1 = w(1, "0.01", &c, end0 + 101);
    let end1 = end0 + 101 + (99.0 * 101.1) as u32;
    let p2 = w(2, "0.02", &c, end1 + 101 + 5000);
    let p4 = w(4, "0.04", &c, end1 + 1_000_000);
    let f = AidFile::open(&p1).unwrap();
    let parts = f.info().parts.as_ref().unwrap();
    assert_eq!((parts.files.len(), parts.index), (4, 1));
    assert_eq!(parts.files[0].link_next, Some(Link::Contiguous));
    match &parts.files[1].link_next {
        Some(Link::Gap { us }) => assert!((us - 5000.0).abs() < 2.5, "{us}"),
        o => panic!("{o:?}"),
    }
    assert_eq!(
        parts.files[2].link_next,
        Some(Link::MissingParts { from: 2, to: 4 })
    );
    let t = parts.describe();
    assert!(
        t.starts_with("part 2 of 4") && t.contains("NOT contiguous with the next part: gap of"),
        "{t}"
    );
    // Joining from part 0 takes part 1 and stops at the gap, saying how long it is.
    let j = AidFile::open_joined(&p0).unwrap();
    assert_eq!(j.info().files.len(), 2);
    assert_eq!(j.frames(), 200 * 1011);
    let note = j.info().join_note.clone().unwrap();
    assert!(
        note.contains("part 3 does not continue") && note.contains("gap of"),
        "{note}"
    );
    assert!(j.info().rows().iter().any(|(k, _)| k == "Parts not joined"));
    // Explicit list: an error with the gap.
    let e = AidFile::open_parts(&[p1.clone(), p2.clone()], &AidOptions::default()).unwrap_err();
    assert!(e.to_string().contains("gap of"), "{e}");
    let rows = f.info().rows();
    assert!(rows.iter().any(|(k, t)| k == "Date/time (file name)"
        && t.contains("2026-01-02 03:04:05")
        && t.contains("zone unknown")));
    drop((f, j));
    let _ = p4;
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn progress_cancel_and_strided() {
    let counters: Vec<u32> = (0..200).collect();
    let f = open(stream(&counters, 101.1, 0, 1));
    let mut seen = Vec::new();
    f.read_range_with_progress(0, f.frames(), &mut |p| {
        seen.push(p);
        ControlFlow::Continue(())
    })
    .unwrap();
    assert_eq!(seen.last(), Some(&1.0));
    assert!(seen.windows(2).all(|w| w[0] <= w[1]));
    assert!(matches!(
        f.read_range_with_progress(0, f.frames(), &mut |_| ControlFlow::Break(())),
        Err(Error::Cancelled)
    ));
    let plan = crate::ReadPlan {
        columns: 8,
        min_frames: 256,
        budget_bytes: 1 << 30,
    };
    let r = read_strided(&f, &plan, &|| false).unwrap();
    assert!(r.whole && r.chunks.len() == 8 && r.total_frames == f.frames());
    let small = crate::ReadPlan {
        columns: 8,
        min_frames: 256,
        budget_bytes: 8 * 8 * 256,
    };
    let r = read_strided(&f, &small, &|| false).unwrap();
    assert!(!r.whole && r.bytes_read <= small.budget_bytes);
    assert!(matches!(
        read_strided(&f, &plan, &|| true),
        Err(Error::Cancelled)
    ));
    let sig = f
        .read_segment_with_progress(Some(Segment::new(1500, 100)), &mut |_| {
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(sig.samples.len(), 100);
    assert_eq!(
        sig.info.source_format.as_deref(),
        Some("Aaronia .aid, 24 bit I/Q")
    );
}

/// The first 1010 samples of every block, with a made-up seam sample between blocks (what an
/// earlier converter did), differ from this decoder by the dropped real sample of each block.
#[test]
fn all_1011_samples_decoded_no_interpolation() {
    let f = open(stream(&[0, 1], 101.1, 0, 1));
    let s = f.read().unwrap();
    let c = s.as_complex().unwrap();
    assert_eq!(c.len(), 2022);
    assert_eq!(c[1010].re, v(1010));
    assert_eq!(c[1011].re, v(10_000));
}

#[test]
fn probe_and_forced_data_format() {
    let p = crate::FileProbe::probe(&fixture(1)).unwrap();
    assert!(matches!(p.kind, crate::ProbeKind::Aid(_)));
    assert!(p.opens_by_header() && !p.is_wav() && !p.is_standard());
    let line = p.format_line();
    assert!(
        line.contains("Aaronia .aid") && line.contains("~10000000 Hz") && line.contains("estimate"),
        "{line}"
    );
    assert!(
        p.express_lines()
            .iter()
            .any(|l| l.starts_with("Gaps = not scanned"))
    );
    // Use options / --raw: the plain bytes as i32 I/Q at the derived rate.
    let (fmt, wav) = crate::forced_data_format(&fixture(1)).unwrap();
    assert!(!wav && fmt.interleaved_iq && fmt.sample_type == crate::SampleType::I32);
    assert_eq!(fmt.sample_rate, 10e6);
}

/// The cheap probe agrees with the full scan on a clean file and says it is an estimate.
#[test]
fn quick_probe_is_cheap_and_marked() {
    let q = probe_info(&fixture(0)).unwrap();
    let full = AidFile::open(fixture(0)).unwrap();
    assert!(q.quick && !full.info().quick);
    assert_eq!(q.sample_rate, 10e6);
    assert_eq!(q.center_hz, full.info().center_hz);
    assert_eq!((q.blocks, q.frames), (24, 24 * 1011));
    assert_eq!(q.parts.as_ref().map(|p| p.files.len()), Some(2));
    let rows = q.rows();
    assert!(
        rows.iter()
            .any(|(k, t)| k == "Sample rate source" && t.contains("ESTIMATE"))
    );
    assert!(
        rows.iter()
            .any(|(k, t)| k == "Gaps" && t.contains("not scanned"))
    );
    assert!(rows.iter().any(|(k, _)| k == "Part"));
    // A preview open has the same extent and decodes the same samples as the full open.
    let pv = AidFile::open_preview(fixture(0)).unwrap();
    assert_eq!(pv.frames(), full.frames());
    assert_eq!(pv.read().unwrap(), full.read().unwrap());
    assert!(probe_info(Path::new("/nonexistent/x.aid")).is_err());
}

#[test]
fn open_can_be_cancelled() {
    let r = AidFile::open_cancellable(fixture(0), false, &AidOptions::default(), &|| true);
    assert!(matches!(r, Err(Error::Cancelled)));
}

/// A jump on every block stays under the per-gap limit but the total fill is capped.
#[test]
fn total_zero_fill_is_capped() {
    let o = AidOptions {
        max_gap_blocks: 1000,
        ..Default::default()
    };
    // 300 blocks, a jump of 1000 missing blocks before each: ~3e5 blocks would be needed.
    let counters: Vec<u32> = (0..300u32).map(|i| i * 1001).collect();
    let f = AidFile::from_bytes(stream(&counters, 101.1, 0, 1), &o).unwrap();
    let st = f.info().stopped.unwrap();
    assert!(
        matches!(st.reason, StopReason::TooMuchFill { .. }),
        "{st:?}"
    );
    assert!(f.info().missing_blocks() <= 10_000);
    assert!(f.frames() <= 11_000 * 1011);
    assert!(
        f.info()
            .rows()
            .iter()
            .any(|(k, t)| k == "Decoding stopped" && t.contains("zero-filled"))
    );
    assert_eq!(f.read().unwrap().len() as u64, f.frames());
    // The fixed ceiling holds with many valid blocks too.
    let o = AidOptions {
        max_gap_blocks: 50,
        max_total_fill_blocks: 120,
        ..Default::default()
    };
    let counters: Vec<u32> = (0..100u32).map(|i| i * 41).collect();
    let f = AidFile::from_bytes(stream(&counters, 101.1, 0, 1), &o).unwrap();
    assert!(f.info().missing_blocks() <= 120);
    assert!(matches!(
        f.info().stopped.unwrap().reason,
        StopReason::TooMuchFill { .. }
    ));
    // Synthetic: 1e6 blocks each jumping by 10 000 (the per-gap limit); no huge signal.
    let mut sc = Scanner::new(MAX_GAP_BLOCKS, MAX_TOTAL_FILL_BLOCKS);
    for i in 0..1_000_000u64 {
        sc.feed(
            i,
            Some(BlockHdr {
                counter: (i * 10_000) as u32,
                timer: (i * 10_000 * 101) as u32,
                centre: 1,
                sample_counter: (i * 10_000 * 1011) as u32,
            }),
        );
    }
    assert!(sc.stop.is_some());
    assert!(sc.out_blocks <= MAX_TOTAL_FILL_BLOCKS + sc.valid_blocks);
}

/// A part whose last block is invalid still joins: the edge is the last VALID block, and the
/// invalid block (real time) is zero-filled between the parts.
#[test]
fn part_with_bad_final_block_joins() {
    let period = 101.1;
    let a = stream(&(0..10).collect::<Vec<_>>(), period, 1000, 1);
    let mut a2 = a.clone();
    a2[9 * BLOCK_BYTES] = 0; // block 9 invalid
    let t1 = 1000 + (10.0 * period) as u32;
    let b = stream(&(0..5).collect::<Vec<_>>(), period, t1, 1);
    let e = edge_of_bytes(&a2).unwrap();
    assert_eq!((e.trailing_invalid, e.last.counter), (1, 8));
    let j = AidFile::from_parts_bytes(vec![a2, b], &AidOptions::default()).unwrap();
    assert_eq!(j.info().files.len(), 2);
    // 9 valid + 1 zero-filled + 5 valid.
    assert_eq!(j.frames(), 15 * 1011);
    assert_eq!(j.info().gaps.len(), 1);
    assert_eq!(
        (j.info().gaps[0].missing_blocks, j.info().gaps[0].kind),
        (1, GapKind::InvalidBlocks)
    );
    let s = j.read().unwrap();
    assert!(
        s.as_complex().unwrap()[9 * 1011..10 * 1011]
            .iter()
            .all(|z| *z == Complex32::default())
    );
    assert_eq!(re(&s, 10 * 1011), v(0));
    // Not joined to a part that starts at the wrong time.
    let late = stream(&(0..5).collect::<Vec<_>>(), period, t1 + 5000, 1);
    assert!(AidFile::from_parts_bytes(vec![a, late], &AidOptions::default()).is_err());
}

/// `part0001` and `part1` name the same part: the opened file is listed, the duplicate is
/// reported.
#[test]
fn duplicate_part_numbers_do_not_hide_the_opened_file() {
    let d = TempDir::new("dups");
    let pre = "2020.01.02-03.04.05-AA.BB.CC.DD.EE.FF-7";
    let blocks: Vec<u32> = (0..10).collect();
    let names = ["_part0001_0.01s.aid", "_part1_0.01s.aid"];
    for name in names {
        std::fs::write(
            d.0.join(format!("{pre}{name}")),
            stream(&blocks, 101.1, 0, 1),
        )
        .unwrap();
    }
    for name in names {
        let p = d.0.join(format!("{pre}{name}"));
        let f = AidFile::open(&p).unwrap();
        let parts = f.info().parts.as_ref().unwrap();
        assert_eq!(parts.files.len(), 1);
        assert_eq!(
            parts.files[0].path, p,
            "the opened file must be the listed one"
        );
        assert_eq!(parts.duplicates, vec![1]);
        assert!(parts.describe().contains("more than one file name"));
        assert_eq!(following_parts(&p), vec![p.clone()]);
    }
}

#[test]
fn following_parts_lists_consecutive_numbers() {
    let p0 = fixture(0);
    assert_eq!(following_parts(&p0), vec![p0.clone(), fixture(1)]);
    assert_eq!(following_parts(&fixture(1)), vec![fixture(1)]);
    assert_eq!(following_parts(Path::new("/nonexistent/x.aid")).len(), 1);
}

/// At most MAX_JOIN_PARTS part files are listed (so joining and the fingerprint of a joined
/// source use the same bounded set), consecutive numbers only.
#[test]
fn joined_part_list_is_limited() {
    let d = TempDir::new("manyparts");
    let pre = "2020.01.02-03.04.05-AA.BB.CC.DD.EE.FF-7";
    for n in 0..(MAX_JOIN_PARTS + 44) {
        std::fs::write(d.0.join(format!("{pre}_part{n:04}_0s.aid")), b"").unwrap();
    }
    let first = d.0.join(format!("{pre}_part0000_0s.aid"));
    let f = following_parts(&first);
    assert_eq!(f.len(), MAX_JOIN_PARTS);
    assert_eq!(f[0], first);
    let from = d.0.join(format!("{pre}_part0100_0s.aid"));
    // From part 100 only the files up to the last one are left (below the limit).
    assert_eq!(following_parts(&from).len(), MAX_JOIN_PARTS + 44 - 100);
    // A hole stops the list.
    std::fs::remove_file(d.0.join(format!("{pre}_part0005_0s.aid"))).unwrap();
    assert_eq!(following_parts(&first).len(), 5);
}
