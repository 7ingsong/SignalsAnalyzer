//! Regression tests against the original author's published analyses
//! (signals.radioscanner.ru articles, SA 6.x screenshots).
//!
//! The corpus is the user's local data and is NOT part of the repository:
//! every test is `#[ignore]` and returns early (passes vacuously) when the
//! corpus directory is missing. Point `SA_ARTICLES` at it, default
//! `/Users/singsong/ai/SA/sa_articles`.
//!
//! Run: `cargo test -j 4 -p sa-cli --test articles_corpus -- --ignored`
//!
//! * `m_*` tests: MATCH cases; they assert our value against the author's
//!   value within the stated tolerance (see sa_articles/RESULTS.md).
//! * `gap_*` tests: confirmed gaps, failing by design until fixed. Each one
//!   names the gap in its comment and its `#[ignore]` reason.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

fn corpus() -> Option<PathBuf> {
    let p = std::env::var("SA_ARTICLES")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/Users/singsong/ai/SA/sa_articles"));
    if p.join("manifest.json").is_file() {
        Some(p)
    } else {
        eprintln!("articles corpus not found at {} - skipped", p.display());
        None
    }
}

/// Corpus file path; `None` (skip) when the corpus is missing.
macro_rules! need {
    ($rel:expr) => {
        match corpus() {
            Some(c) => {
                let f = c.join($rel);
                assert!(f.is_file(), "corpus file missing: {}", f.display());
                f.to_string_lossy().into_owned()
            }
            None => return,
        }
    };
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sa-articles-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn sa(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .output()
        .expect("failed to run sa")
}

fn ok(args: &[&str]) -> String {
    let o = sa(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

fn p(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// First number after `key` in `s` (e.g. key "Br " in "Br 66.666667 Bd").
fn num_after(s: &str, key: &str) -> f64 {
    let i = s
        .find(key)
        .unwrap_or_else(|| panic!("`{key}` not found in:\n{s}"));
    let rest = &s[i + key.len()..];
    let tok: String = rest
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-' || *c == '+')
        .collect();
    tok.parse()
        .unwrap_or_else(|_| panic!("no number after `{key}` in:\n{s}"))
}

/// Whitespace columns of the table row whose first column is `1`.
fn row1(s: &str) -> Vec<String> {
    s.lines()
        .map(|l| l.split_whitespace().map(str::to_owned).collect::<Vec<_>>())
        .find(|c| c.first().map(String::as_str) == Some("1") && c.len() > 5)
        .unwrap_or_else(|| panic!("no row 1 in:\n{s}"))
}

fn col(r: &[String], i: usize) -> f64 {
    r[i].parse().unwrap()
}

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

fn assert_rel(what: &str, ours: f64, author: f64, tol: f64) {
    let r = rel(ours, author);
    assert!(
        r <= tol,
        "{what}: ours {ours} vs author {author}: rel {r:.2e} > {tol:.0e}"
    );
}

fn assert_abs(what: &str, ours: f64, author: f64, tol: f64) {
    assert!(
        (ours - author).abs() <= tol,
        "{what}: ours {ours} vs author {author}: |d| {} > {tol}",
        (ours - author).abs()
    );
}

/// find-ct row 1: (LU, LG, Br, Shift).
fn find_ct(args: &[&str]) -> (i64, i64, f64, f64) {
    let mut a = vec!["ofdm", "find-ct"];
    a.extend_from_slice(args);
    let out = ok(&a);
    let r = row1(&out);
    (col(&r, 3) as i64, col(&r, 4) as i64, col(&r, 6), col(&r, 7))
}

fn adp(args: &[&str]) -> String {
    let mut a = vec!["ofdm", "adp"];
    a.extend_from_slice(args);
    ok(&a)
}

/// Runs `sa` with a watchdog; returns `None` when it is still running after
/// `limit` (the process is killed).
fn sa_with_timeout(args: &[&str], limit: Duration) -> Option<Output> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_sa"))
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sa");
    let t0 = Instant::now();
    loop {
        if child.try_wait().unwrap().is_some() {
            return Some(child.wait_with_output().unwrap());
        }
        if t0.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

const OFDM_BR: f64 = 1e-5; // O-11: OFDM Br <= 0.001 %

// ---------------------------------------------------------------- OFDM MATCH

/// item132/item125: synthesized test2.wav, 30 ch, LU 80, LG 16, Br 66.6(6).
#[test]
#[ignore = "corpus"]
fn m_item132_test2_ofdm() {
    let f = need!("item132/files/test2.wav");
    let (lu, lg, _, sh) = find_ct(&[&f, "--t", "0:5"]);
    assert_eq!((lu, lg), (80, 16));
    assert_abs("Shift", sh, 80.0, 1e-6);
    let o = adp(&[&f, "--t", "0:5", "--lu", "80", "--lg", "16"]);
    assert_rel("Br", num_after(&o, "Br "), 66.666_667, OFDM_BR);
    assert_eq!(num_after(&o, "Channels ") as i64, 30);
}

/// item253 example 1 (signal198, Chinese OFDM 19 tone): author ADP Br
/// 44.644673 (6000 Hz) / 44.643342 (after 6027 Hz), K 1/4, LU 108, LG 27.
#[test]
#[ignore = "corpus"]
fn m_item253_signal198_k_quarter() {
    let f = need!("item253/files/signal198_f.wav");
    let t = "3.029:16.597";
    let (lu, lg, _, _) = find_ct(&[
        &f,
        "--t",
        t,
        "--min-br",
        "43",
        "--max-br",
        "300",
        "--symbols",
        "30",
    ]);
    assert!(lu == 107 || lu == 108, "LU {lu}");
    assert!(lg == 26 || lg == 27, "LG {lg}");
    let o = adp(&[&f, "--t", t, "--lu", "108", "--lg", "26"]);
    let br = num_after(&o, "Br ");
    // The author's own three ADP values spread by 3e-5; we match his
    // post-resampling value 44.643342 within the O-11 0.001 %.
    assert_rel("Br", br, 44.643_342, OFDM_BR);
    assert!(o.contains("(= 1/4)"), "{o}");
    let k = ok(&[
        "ofdm",
        "k-list",
        &f,
        "--t",
        t,
        "--br",
        "44.644673",
        "--top",
        "3",
    ]);
    let r = row1(&k);
    assert_eq!((col(&r, 3) as i64, col(&r, 4) as i64), (108, 27));
    assert_abs("Fd", col(&r, 1), 6027.0, 1.0);
}

/// item253 example 2 (signal221): author ADP Br 72.2015 (8000 Hz) / 72.2 at
/// 7942 Hz, K 3/8, shift -7.913 Hz (= -offset).
#[test]
#[ignore = "corpus"]
fn m_item253_signal221_k_three_eighths() {
    let f = need!("item253/files/signal221_f.wav");
    let t = "4.703:12.736";
    let (lu, lg, _, _) = find_ct(&[
        &f,
        "--t",
        t,
        "--min-br",
        "71",
        "--max-br",
        "400",
        "--symbols",
        "30",
    ]);
    assert_eq!((lu, lg), (81, 30));
    let o = adp(&[&f, "--t", t, "--lu", "80", "--lg", "30"]);
    // Author: 72.2015 at 8000 Hz, 72.2000 at 7942 Hz (his own spread 2e-5);
    // we match the native-SR value within O-11 (vs 72.2015: 1.7e-5, CLOSE).
    assert_rel("Br", num_after(&o, "Br "), 72.2000, OFDM_BR);
    assert!(o.contains("(= 3/8)"), "{o}");
    assert_abs("shift", -num_after(&o, "offset "), -7.9130, 0.05);
}

/// item241 WinDrm: Br 37.495728, 51 channels, K 1/4, Fd 8061.58152.
#[test]
#[ignore = "corpus"]
fn m_item241_windrm() {
    let f = need!("item241/files/windrm.wav");
    let (lu, lg, _, _) = find_ct(&[&f, "--min-br", "37", "--max-br", "400", "--symbols", "30"]);
    assert_eq!((lu, lg), (171, 42));
    let o = adp(&[&f, "--lu", "171", "--lg", "42"]);
    assert_rel("Br", num_after(&o, "Br "), 37.495_728, OFDM_BR);
    assert_eq!(num_after(&o, "Channels ") as i64, 51);
    let k = ok(&["ofdm", "k-list", &f, "--br", "37.495728", "--top", "3"]);
    let r = row1(&k);
    assert_eq!((col(&r, 3) as i64, col(&r, 4) as i64), (172, 43));
    assert_abs("Fd", col(&r, 1), 8_061.581_52, 0.01);
}

/// item241 CIS-59 (Ferrite): Br 39.999281, LU 160, LG 40, 59 channels,
/// every 7th symbol special.
#[test]
#[ignore = "corpus"]
fn m_item241_cis59() {
    let f = need!("item241/files/signal242_f.wav");
    let (lu, lg, _, _) = find_ct(&[&f, "--min-br", "40", "--max-br", "400"]);
    assert_eq!((lu, lg), (160, 40));
    let o = adp(&[&f, "--lu", "160", "--lg", "40"]);
    assert_rel("Br", num_after(&o, "Br "), 39.999_281, OFDM_BR);
    assert_eq!(num_after(&o, "Channels ") as i64, 59);
    let c = ok(&["ofdm", "channels", &f, "--lu", "160", "--lg", "40"]);
    assert_eq!(num_after(&c, "Each = ") as i64, 7);
}

/// item241 CIS-79 Tandeme: K 59/256, Br 30.476190, SR 9600 native.
#[test]
#[ignore = "corpus"]
fn m_item241_tandeme() {
    let f = need!("item241/files/tandeme.wav");
    let (lu, lg, _, _) = find_ct(&[&f, "--min-br", "30", "--max-br", "480"]);
    assert_eq!((lu, lg), (256, 59));
    let o = adp(&[&f, "--lu", "256", "--lg", "59"]);
    assert_rel("Br", num_after(&o, "Br "), 30.476_190, OFDM_BR);
    assert!(o.contains("59/256"), "{o}");
    assert_eq!(num_after(&o, "Channels ") as i64, 79);
}

/// item241 OFDM-59: Br 39.998843 (11025 Hz), K 1/4, every 5th symbol.
#[test]
#[ignore = "corpus"]
fn m_item241_ofdm59() {
    let f = need!("item241/files/ofdm_59.wav");
    let o = adp(&[&f, "--lu", "220", "--lg", "55"]);
    assert_rel("Br", num_after(&o, "Br "), 39.998_843, OFDM_BR);
    assert!(o.contains("(= 1/4)"), "{o}");
}

/// item241 SkyOFDM: Br 64.099364, K 11/32, LU 96 LG 33, Fd 8268.817956, 28 ch.
#[test]
#[ignore = "corpus"]
fn m_item241_skyofdm() {
    let f = need!("item241/files/signal218_f28b.wav");
    let t = "1.056:7.296";
    let o = adp(&[&f, "--t", t, "--lu", "93", "--lg", "32"]);
    assert_rel("Br", num_after(&o, "Br "), 64.099_364, OFDM_BR);
    assert_eq!(num_after(&o, "Channels ") as i64, 28);
    let k = ok(&[
        "ofdm",
        "k-list",
        &f,
        "--t",
        t,
        "--br",
        "64.099364",
        "--top",
        "3",
    ]);
    let r = row1(&k);
    assert_eq!((col(&r, 3) as i64, col(&r, 4) as i64), (96, 33));
    assert_abs("Fd", col(&r, 1), 8_268.817_956, 0.001);
}

/// item188 MIL-188-110B-39 tone: Get Br 43.298284 at the header 8000 Hz,
/// then resample to 7014 Hz -> LU 128, LG 34 (K 17/64), Br 43.298254.
#[test]
#[ignore = "corpus"]
fn m_item188_mil39() {
    let f = need!("item188/files/signal97_f.wav");
    let t = "3.2:35.328";
    let (lu, lg, _, _) = find_ct(&[&f, "--t", t, "--min-br", "20", "--max-br", "400"]);
    assert_eq!((lu, lg), (146, 39));
    let o = adp(&[&f, "--t", t, "--lu", "146", "--lg", "39"]);
    assert_rel("Br", num_after(&o, "Br "), 43.298_284, OFDM_BR);
    let d = tmp("mil39");
    let r7014 = p(&d.join("r7014.wav"));
    ok(&["op", "resample", &f, "--sr", "7014", "-o", &r7014]);
    let (lu, lg, _, _) = find_ct(&[&r7014, "--t", t, "--min-br", "20", "--max-br", "400"]);
    assert_eq!((lu, lg), (128, 34));
    let o = adp(&[&r7014, "--t", t, "--lu", "128", "--lg", "34"]);
    assert_rel("Br", num_after(&o, "Br "), 43.298_254, OFDM_BR);
}

/// item284 CIS-45: shift band down, resample 6782 Hz, ADP Br 33.332695,
/// List of K: K 7/8, native Fd 6999.87 Hz (LU 112, LG 98), 45 channels.
#[test]
#[ignore = "corpus"]
fn m_item284_cis45_pipeline() {
    let f = need!("item284/files/signal46_f1.wav");
    let d = tmp("cis45");
    let sd = p(&d.join("sd.wav"));
    let rs = p(&d.join("r6782.wav"));
    ok(&["op", "shift_down", &f, "--f", "235:3557", "-o", &sd]);
    ok(&["op", "resample", &sd, "--sr", "6782", "-o", &rs]);
    let t = "0.603:10.342";
    let (lu, lg, _, _) = find_ct(&[
        &rs,
        "--t",
        t,
        "--min-br",
        "32",
        "--max-br",
        "339",
        "--symbols",
        "30",
    ]);
    assert_eq!(lu, 109);
    assert!(lg == 94 || lg == 95, "LG {lg}");
    let o = adp(&[&rs, "--t", t, "--lu", "109", "--lg", "94"]);
    assert_rel("Br", num_after(&o, "Br "), 33.332_695, OFDM_BR);
    assert!(o.contains("(= 7/8)"), "{o}");
    assert_eq!(num_after(&o, "Channels ") as i64, 45);
    let k = ok(&[
        "ofdm",
        "k-list",
        &rs,
        "--t",
        t,
        "--br",
        "33.332695",
        "--top",
        "3",
    ]);
    let r = row1(&k);
    assert_eq!((col(&r, 3) as i64, col(&r, 4) as i64), (112, 98));
    assert_abs("Fd", col(&r, 1), 6999.87, 0.01);
}

/// item284 DRM-A: shift down, resample 22232 Hz -> LS 593 (LU 534, LG 59),
/// ADP Br 37.500062, Magic K 1/9.
#[test]
#[ignore = "corpus"]
fn m_item284_drm_a_pipeline() {
    let f = need!("item284/files/signal171_f1.wav");
    let d = tmp("drm");
    let sd = p(&d.join("sd.wav"));
    let rs = p(&d.join("r22232.wav"));
    ok(&["op", "shift_down", &f, "--f", "1600:11700", "-o", &sd]);
    ok(&["op", "resample", &sd, "--sr", "22232", "-o", &rs]);
    let t = "0.368:7.507";
    let (lu, lg, _, _) = find_ct(&[
        &rs,
        "--t",
        t,
        "--min-br",
        "36",
        "--max-br",
        "1111",
        "--symbols",
        "30",
    ]);
    assert_eq!((lu, lg), (534, 59));
    let o = adp(&[&rs, "--t", t, "--lu", "534", "--lg", "59"]);
    assert_rel("Br", num_after(&o, "Br "), 37.500_062, OFDM_BR);
    assert!(o.contains("(= 1/9)"), "{o}");
}

/// item134/item125 DAB: LU 4000 (FFT size), Sh 1000 Hz, 1537 channels
/// (232...1768), Br ~802.57 (CT).
#[test]
#[ignore = "corpus"]
fn m_item134_dab() {
    let f = need!("item134/files/signal169_f.wav");
    let t = "0.051:0.137";
    let (lu, _, br, sh) = find_ct(&[
        &f,
        "--t",
        t,
        "--min-br",
        "800",
        "--max-br",
        "804",
        "--symbols",
        "5",
    ]);
    assert_eq!(lu, 4000);
    assert_abs("Shift", sh, 1000.0, 1e-6);
    assert_abs("Br (CT)", br, 802.57, 0.2);
    let o = adp(&[&f, "--t", t, "--lu", "4000", "--lg", "984", "--block", "6"]);
    assert_eq!(num_after(&o, "Channels ") as i64, 1537);
}

/// item134 WinDrm signal60_2: LS 250, LG 50, LU 200, Br 37.5, Sh 46.87.
#[test]
#[ignore = "corpus"]
fn m_item134_windrm_9374() {
    let f = need!("item134/files/signal60_2.wav");
    let (lu, lg, br, sh) = find_ct(&[&f, "--min-br", "23", "--max-br", "468"]);
    assert_eq!((lu, lg), (200, 50));
    assert_abs("Br", br, 37.5, 0.01);
    assert_abs("Sh", sh, 46.87, 0.01);
}

/// item134 Q15X25: LS 96, LG 32, LU 64, Br 83.33, Sh 125.
#[test]
#[ignore = "corpus"]
fn m_item134_q15x25() {
    let f = need!("item134/files/q15x25.wav");
    let (lu, lg, br, sh) = find_ct(&[&f, "--t", "0.1:1.076"]);
    assert_eq!((lu, lg), (64, 32));
    assert_abs("Br", br, 83.333, 0.01);
    assert_abs("Sh", sh, 125.0, 1e-6);
}

// ----------------------------------------------------- single-carrier MATCH

/// item101 QAM-16: author PhasePlane carrier 1336.14, BR 1336.07; (q) line
/// relative to 1349 Hz gives 1335.82..1336.14. ISD X^12 corrector -> QAM-16.
#[test]
#[ignore = "corpus"]
fn m_item101_qam16() {
    let f = need!("item101/files/2008_21_12_fm.wav");
    let a = ok(&["measure", "adp", &f]);
    assert_rel("Br", num_after(&a, "Br = "), 1336.07, 1e-4);
    let q = ok(&[
        "harmonics",
        &f,
        "--n",
        "4",
        "--q-carrier",
        "1349",
        "--f",
        "331:2367",
        "--q-line",
        "-200:200",
    ]);
    assert_abs("carrier (q)", num_after(&q, "carrier "), 1336.14, 0.05);
    let o = ok(&[
        "demod",
        "qam",
        &f,
        "--fc",
        "1336",
        "--br",
        "1336.05",
        "--qam",
        "16",
        "--rrc",
        "0.35",
        "--isd",
        "mode=xn",
        "--isd",
        "degree=12",
        "--isd",
        "steps=12",
    ]);
    assert!(
        o.contains("carrier locked") && o.contains("clock locked"),
        "{o}"
    );
    assert!(
        num_after(&o[o.find("PhasePlane").unwrap()..], "MER ") >= 16.0,
        "{o}"
    );
    assert_abs("final Fc", num_after(&o, "final Fc "), 1336.14, 0.1);
}

/// item82 Chinese serial modem, fragment 3: envelope clock 1627.32 Hz,
/// carrier 1414.94 Hz, PSK-8 after AM corrector (here AM + X^8).
#[test]
#[ignore = "corpus"]
fn m_item82_psk8() {
    let f = need!("item82/files/7970.wav");
    let t = "38.6:52.9";
    let a = ok(&["measure", "adp", &f, "--t", t, "--br-range", "1000:2000"]);
    assert_rel("Br", num_after(&a, "Br = "), 1627.32, 1e-4);
    let o = ok(&[
        "demod",
        "psk",
        &f,
        "--t",
        t,
        "--fc",
        "1414.94",
        "--br",
        "1627.32",
        "--n-ary",
        "8",
        "--isd",
        "mode=both",
        "--isd",
        "degree=8",
        "--isd",
        "steps=5",
    ]);
    assert!(o.contains("carrier locked"), "{o}");
    assert!(
        num_after(&o[o.find("PhasePlane").unwrap()..], "MER ") >= 18.0,
        "{o}"
    );
    assert_abs("final Fc", num_after(&o, "final Fc "), 1414.94, 0.15);
}

/// item142 DCF77: clock 645.84, carrier 1493.36 (author PhasePlane fields).
#[test]
#[ignore = "corpus"]
fn m_item142_dcf77() {
    let f = need!("item142/files/signal234_f.wav");
    let a = ok(&["measure", "adp", &f]);
    assert_abs("Br", num_after(&a, "Br = "), 645.84, 0.02);
    let h = ok(&["measure", "freq", &f, "--f", "1400:1600"]);
    assert_abs(
        "carrier",
        num_after(&h, "Measurement of Freq: "),
        1493.36,
        0.01,
    );
}

/// item193 APCO-25 IF: Br 4799.635 (FSK module) / 4799.56 (double
/// half-wave); 4 clean C4FM levels after LPF 4800 x4.
#[test]
#[ignore = "corpus"]
fn m_item193_apco25_levels() {
    let f = need!("item193/files/ap_25_1.wav");
    let a = ok(&["measure", "adp", &f, "--f", "5405:18162"]);
    let br = num_after(&a, "Br = ");
    assert_rel("Br", br, 4799.635, 1e-5);
    let d = tmp("apco");
    let pd = p(&d.join("pd.wav"));
    let lp = p(&d.join("lp.wav"));
    ok(&[
        "op",
        "phase_detector",
        &f,
        "--t",
        "0.074:7.807",
        "--f",
        "5405:18162",
        "-o",
        &pd,
    ]);
    ok(&[
        "op", "lowpass", &pd, "-o", &lp, "--param", "fc=4800", "--param", "cycles=4",
    ]);
    let m = ok(&[
        "demod", "mfsk", &lp, "--br", "4799.634", "--levels", "4", "--lo", "9800", "--hi", "13400",
        "--map", "apco25",
    ]);
    assert_abs(
        "ambiguous %",
        num_after(&m, "ambiguous decisions: "),
        0.0,
        0.05,
    );
}

/// item281 TETRAPOL: Br 8000, GMSK BT ~0.22.
#[test]
#[ignore = "corpus"]
fn m_item281_tetrapol_bt() {
    let f = need!("item281/files/signal258_f.wav");
    let a = ok(&["measure", "adp", &f]);
    assert_rel("Br", num_after(&a, "Br = "), 8000.0, 1e-4);
    let d = tmp("tetrapol");
    let pd = p(&d.join("pd.wav"));
    ok(&["op", "phase_detector", &f, "--f", "2000:13000", "-o", &pd]);
    let g = ok(&["fsk-params", &pd, "--br", "7999.85"]);
    assert_abs("BT", num_after(&g, "Gaussian fit B·T "), 0.22, 0.03);
    assert_abs("h", num_after(&g, "  h "), 0.5, 0.02);
}

/// item281 GSM BTS: Br 270833.33 (GSM), GMSK BT 0.3 (CLOSE: we get 0.27).
#[test]
#[ignore = "corpus"]
fn m_item281_gsm_br_with_range() {
    let f = need!("item281/files/signal153_bts_f.wav");
    let a = ok(&[
        "measure",
        "adp",
        &f,
        "--f",
        "150000:450000",
        "--br-range",
        "100000:400000",
    ]);
    assert_rel("Br", num_after(&a, "Br = "), 270_833.33, 1e-5);
}

/// item75 DRM (classical analysis): envelope of out-of-band noise -> clock
/// ~37.6 Hz (author, rough); the true DRM mode A value is 37.5.
#[test]
#[ignore = "corpus"]
fn m_item75_drm_out_of_band_clock() {
    let f = need!("item75/files/signal171_f1.wav");
    let a = ok(&[
        "measure",
        "adp",
        &f,
        "--f",
        "11500:11700",
        "--br-range",
        "20:100",
    ]);
    assert_abs("Br", num_after(&a, "Br = "), 37.6, 0.15);
}

/// item76 signal2 (Mixed mode PSK-2 + OFDM): clock 160 Hz from out-of-band
/// noise of the OFDM part.
#[test]
#[ignore = "corpus"]
fn m_item76_mixed_mode_160() {
    let f = need!("item76/files/signal203_f.wav");
    let a = ok(&[
        "measure",
        "adp",
        &f,
        "--t",
        "5:10",
        "--f",
        "300:700",
        "--br-range",
        "100:400",
    ]);
    assert_abs("Br", num_after(&a, "Br = "), 160.0, 0.5);
}

// ------------------------------------------------------------------ GAPS

/// GAP (bug, hang): PhasePlane PSK/QAM demodulation never returns on digital
/// silence. DCF77 signal234_f.wav ends with 0.58 s of zeros, so demodulating
/// the whole file hangs (>3 min CPU); `--t 27:27.4` alone hangs too; with
/// `--no-clock` it returns at once -> the clock-recovery loop does not
/// advance on a zero input (suspect a 0/0 -> NaN timing step).
#[test]
#[ignore = "GAP: PhasePlane demod hangs on all-zero input (clock recovery)"]
fn gap_demod_hangs_on_silence() {
    let d = tmp("zeros");
    let z = d.join("zeros.wav");
    // 0.4 s of 16-bit zeros at 6000 Hz.
    let n: u32 = 2400;
    let mut w = Vec::new();
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + 2 * n).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&6000u32.to_le_bytes());
    w.extend_from_slice(&12000u32.to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(2 * n).to_le_bytes());
    w.resize(w.len() + 2 * n as usize, 0);
    std::fs::write(&z, w).unwrap();
    let o = sa_with_timeout(
        &[
            "demod",
            "psk",
            &p(&z),
            "--fc",
            "1493",
            "--br",
            "645.848",
            "--n-ary",
            "2",
        ],
        Duration::from_secs(20),
    );
    assert!(
        o.is_some(),
        "sa demod psk did not finish within 20 s on silence"
    );
}

/// Same hang on the real record (whole DCF77 file, zero tail).
#[test]
#[ignore = "GAP: demod of DCF77 signal234_f.wav hangs (zero tail)"]
fn gap_item142_dcf77_whole_file_demod_finishes() {
    let f = need!("item142/files/signal234_f.wav");
    let o = sa_with_timeout(
        &[
            "demod", "psk", &f, "--fc", "1493.356", "--br", "645.848", "--n-ary", "2",
        ],
        Duration::from_secs(30),
    );
    assert!(o.is_some(), "did not finish within 30 s");
}

/// item241 Tandeme List of K (was a gap): native at 9600 Hz (LS 315, LU 256, LG 59,
/// K 59/256 = TANDEM Magic K). SRnew = 315*Br = 9599.998 is kept (the SR bounds have the
/// accuracy of a measured Br) and the exact 59/256 ranks above 3/13 (dev 0.063).
#[test]
#[ignore = "corpus"]
fn m_item241_tandeme_klist() {
    let f = need!("item241/files/tandeme.wav");
    let k = ok(&["ofdm", "k-list", &f, "--br", "30.476184", "--top", "3"]);
    let r = row1(&k);
    assert_eq!(
        (col(&r, 3) as i64, col(&r, 4) as i64),
        (256, 59),
        "List of K #1 should be LU 256 / LG 59 (TANDEM):\n{k}"
    );
}

/// item241 WinDrm `channels --auto` (O-36, was a gap): the pilots turn by the grid rotation
/// 2π·m·K = −π/2 per symbol (a whole-bin relabelling, not an offset); auto-correct moved the
/// shift by Br/4 and kept 6 of 51 channels. Now 51 channels at +21.87 Hz.
#[test]
#[ignore = "corpus"]
fn m_item241_windrm_channels_auto() {
    let f = need!("item241/files/windrm.wav");
    let d = tmp("windrm");
    let rs = p(&d.join("rs.wav"));
    ok(&["op", "resample", &f, "--sr", "8061.58152", "-o", &rs]);
    let c = ok(&[
        "ofdm", "channels", &rs, "--lu", "172", "--lg", "43", "--auto",
    ]);
    assert_eq!(num_after(&c, "Channels: ") as i64, 51, "{c}");
}

/// item241 OFDM-59 at 11000 Hz (was a gap): 59 channels (author: CH_Down 8 ... CH_Up 66);
/// the edge channel 66 (20 dB under the level, 8.6 dB over its noise, continuing the
/// roll-off) counts.
#[test]
#[ignore = "corpus"]
fn m_item241_ofdm59_channel_count() {
    let f = need!("item241/files/ofdm_59.wav");
    let d = tmp("ofdm59");
    let rs = p(&d.join("r11000.wav"));
    ok(&["op", "resample", &f, "--sr", "11000", "-o", &rs]);
    let o = adp(&[&rs, "--lu", "220", "--lg", "55"]);
    assert_eq!(num_after(&o, "Channels ") as i64, 59, "{o}");
}

/// GAP (H-3 auto, known): `harmonics --auto` on item101 suggests the 1668.8
/// line instead of the carrier 1336.1 the author chose.
#[test]
#[ignore = "GAP: harmonics --auto picks the wrong X^4 line (known, being fixed)"]
fn gap_item101_harmonics_auto_carrier() {
    let f = need!("item101/files/2008_21_12_fm.wav");
    let h = ok(&["harmonics", &f, "--auto", "--f", "331:2367"]);
    let fc = num_after(&h, "carrier ");
    assert_abs("suggested carrier", fc, 1336.14, 1.0);
}

/// GAP (B-2 ranking): on item82 fragment 3 ADP ranks an "MFSK clock" at
/// 203.46 Bd first; the envelope clock 1627.30 (author 1627.32) is #2.
#[test]
#[ignore = "GAP: ADP prefers an MFSK-clock subharmonic over the envelope line on PSK"]
fn gap_item82_adp_top_candidate() {
    let f = need!("item82/files/7970.wav");
    let a = ok(&["measure", "adp", &f, "--t", "38.6:52.9"]);
    assert_rel("Br", num_after(&a, "Br = "), 1627.32, 1e-4);
}

/// GAP (AFC after AM corrector): `demod psk --isd mode=am` on item82
/// fragment 3 reaches MER 19.9 dB in the corrector, then the Corr-ON
/// demodulation's coarse AFC jumps -69.9 Hz and the carrier does not lock
/// (MER 12.6 dB). With `--no-afc` it locks at 1414.85 Hz, MER 20.0 dB.
#[test]
#[ignore = "GAP: coarse AFC after AM-mode ISD jumps 70 Hz and loses the carrier"]
fn gap_item82_isd_am_afc() {
    let f = need!("item82/files/7970.wav");
    let o = ok(&[
        "demod",
        "psk",
        &f,
        "--t",
        "38.6:52.9",
        "--fc",
        "1414.94",
        "--br",
        "1627.32",
        "--n-ary",
        "8",
        "--isd",
        "mode=am",
        "--isd",
        "degree=8",
        "--isd",
        "steps=5",
    ]);
    assert!(o.contains("carrier locked"), "{o}");
    assert_abs("final Fc", num_after(&o, "final Fc "), 1414.94, 0.15);
}

/// GAP (B-2 default range): GSM BTS record - default ADP returns the TDMA
/// burst rate 1733.34 Hz instead of the symbol rate 270833 Bd; only with
/// an explicit band and --br-range is the right line found.
#[test]
#[ignore = "GAP: default ADP returns the GSM burst rate (1733 Hz) not the symbol rate"]
fn gap_item281_gsm_default_adp() {
    let f = need!("item281/files/signal153_bts_f.wav");
    let a = ok(&["measure", "adp", &f]);
    assert_rel("Br", num_after(&a, "Br = "), 270_833.33, 1e-4);
}

/// GAP (B-2 on a discriminator output): ADP on the phase-detector output of
/// APCO-25 returns 2.79 Bd (Envelope, confidence 0) instead of 4799.6;
/// the author measures it from the PD output via the double half-wave.
#[test]
#[ignore = "GAP: ADP on a phase-detector (Hz) output does not find the 4799.6 Bd clock"]
fn gap_item193_adp_on_pd_output() {
    let f = need!("item193/files/ap_25_1.wav");
    let d = tmp("apco-pd");
    let pd = p(&d.join("pd.wav"));
    ok(&[
        "op",
        "phase_detector",
        &f,
        "--t",
        "0.074:7.807",
        "--f",
        "5405:18162",
        "-o",
        &pd,
    ]);
    let a = ok(&["measure", "adp", &pd]);
    assert_rel("Br", num_after(&a, "Br = "), 4799.635, 1e-4);
}

/// GAP (P-* π/4-DQPSK): the author demodulates APCO-25 (C4FM) as π/4-DQPSK
/// at carrier 11607.39 / BR 4799.61 with a clean relative PSK-4; our
/// PhasePlane neither locks carrier nor clock (with or without AFC).
#[test]
#[ignore = "GAP: PhasePlane π/4-DQPSK does not lock on APCO-25 C4FM"]
fn gap_item166_apco_pi4dqpsk_lock() {
    let f = need!("item166/files/ap_25_1.wav");
    let o = ok(&[
        "demod",
        "psk",
        &f,
        "--t",
        "0.405:7.487",
        "--fc",
        "11607.39",
        "--br",
        "4799.61",
        "--n-ary",
        "8",
        "--pi4-dqpsk",
    ]);
    assert!(
        o.contains("carrier locked") && o.contains("clock locked"),
        "{o}"
    );
}

/// GAP (clock recovery on low-index PSK): DCF77 (±15° PSK on a strong
/// carrier) - the author's PhasePlane syncs at 645.84 Bd; ours reports
/// "clock NOT locked" and MER -10 dB on the first 16 s.
#[test]
#[ignore = "GAP: clock recovery does not lock on DCF77 ±15° PSK-2"]
fn gap_item142_dcf77_clock_lock() {
    let f = need!("item142/files/signal234_f.wav");
    let o = ok(&[
        "demod", "psk", &f, "--t", "0:16", "--fc", "1493.356", "--br", "645.848", "--n-ary", "2",
    ]);
    assert!(o.contains("clock locked"), "{o}");
}

/// article415 ADP LU (was a gap): the integer LU / LG follow the CP fit (LU 60.0000,
/// LG 28) where the triangle recheck preferred LU 59 by a hair.
#[test]
#[ignore = "corpus"]
fn m_article415_adp_lu() {
    let f = need!("article415/files/signal228_f1.wav");
    let o = adp(&[&f, "--lu", "60", "--lg", "28"]);
    assert_eq!(num_after(&o, "LU ") as i64, 60, "{o}");
}

/// item222 CIS-112 Find CT on the author's fragment (was a gap): the first 20 symbols are
/// a noise symbol and the tone preamble (no reliable triangle); the later windows of the
/// fragment give LU 430 / LG 66 (author: LS 496, LG 66).
#[test]
#[ignore = "corpus"]
fn m_item222_cis112_find_ct() {
    let f = need!("item222/files/signal229_f.wav");
    let (lu, lg, _, _) = find_ct(&[&f, "--t", "0.063:3.523", "--symbols", "20"]);
    assert_eq!((lu, lg), (430, 66));
}

/// item284 CIS-45 at its native Fd 6999.87 Hz: SA model B ("mode B", BPSK in every channel);
/// the relative orientation turns by 4·2π·K = π per channel.
#[test]
#[ignore = "corpus"]
fn m_item284_cis45_model_b() {
    let f = need!("item284/files/signal46_f1.wav");
    let d = tmp("cis45m");
    let sd = p(&d.join("sd.wav"));
    let rs = p(&d.join("fd.wav"));
    ok(&["op", "shift_down", &f, "--f", "235:3557", "-o", &sd]);
    ok(&["op", "resample", &sd, "--sr", "6999.866", "-o", &rs]);
    let c = ok(&[
        "ofdm", "channels", &rs, "--t", "0.6:10.3", "--lu", "112", "--lg", "98",
    ]);
    assert!(c.contains("Model B (continuous carriers)"), "{c}");
}

/// item188 MIL-39 at 7014 Hz: SA model C (channels A, pilot B). The channels are model A
/// (no turn from channel to channel); one pilot cannot be classified: "A or C".
#[test]
#[ignore = "corpus"]
fn m_item188_mil39_model() {
    let f = need!("item188/files/signal97_f.wav");
    let d = tmp("mil39m");
    let r = p(&d.join("r7014.wav"));
    ok(&["op", "resample", &f, "--sr", "7014", "-o", &r]);
    let c = ok(&[
        "ofdm",
        "channels",
        &r,
        "--t",
        "3.2:35.328",
        "--lu",
        "128",
        "--lg",
        "34",
    ]);
    assert!(c.contains("Model A or C"), "{c}");
}

/// item134 DAB: the DC null carrier (bin 1000, the centre of 1537) is a residual carrier,
/// not a pilot.
#[test]
#[ignore = "corpus"]
fn m_item134_dab_dc_carrier() {
    let f = need!("item134/files/signal169_f.wav");
    let c = ok(&[
        "ofdm",
        "channels",
        &f,
        "--t",
        "0.051:0.137",
        "--lu",
        "4000",
        "--lg",
        "984",
    ]);
    assert!(c.contains("DC carrier bin 1000"), "{c}");
    assert!(!c.contains("Pilot bin 1000"), "{c}");
}

/// item241 CIS-59: `channels --auto` from the service symbols (every 7th) stops the absolute
/// constellation of channel 66 (the author's still grid): the 4th-power orientation moves
/// < 8° per 200 symbols on average (≈ 35° without).
#[test]
#[ignore = "corpus"]
fn m_item241_cis59_auto_still() {
    let f = need!("item241/files/signal242_f.wav");
    let drift = |auto: bool| -> f64 {
        let mut a = vec![
            "ofdm", "channels", &f, "--lu", "160", "--lg", "40", "--bin", "66", "--json",
        ];
        if auto {
            a.push("--auto");
        }
        let v: serde_json::Value = serde_json::from_str(&ok(&a)).unwrap();
        let pts = v["constellation"]["points"].as_array().unwrap();
        let z: Vec<(f64, f64)> = pts
            .iter()
            .map(|p| (p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
            .collect();
        // 4th-power orientation of every 200-symbol window, degrees (mod 90).
        let ang: Vec<f64> = z
            .chunks(200)
            .filter(|c| c.len() == 200)
            .map(|c| {
                let (mut re, mut im) = (0.0, 0.0);
                for &(x, y) in c {
                    let (a, b) = (x * x - y * y, 2.0 * x * y);
                    re += a * a - b * b;
                    im += 2.0 * a * b;
                }
                im.atan2(re).to_degrees() / 4.0
            })
            .collect();
        let steps: Vec<f64> = ang
            .windows(2)
            .map(|w| {
                let d = (w[1] - w[0]).rem_euclid(90.0);
                d.min(90.0 - d)
            })
            .collect();
        steps.iter().sum::<f64>() / steps.len() as f64
    };
    let (before, after) = (drift(false), drift(true));
    assert!(
        after < 8.0 && after < before / 3.0,
        "mean drift per 200 symbols {before:.1}° → {after:.1}°"
    );
}

/// item188 MIL-39 at 7014 Hz: `channels --auto` keeps the ADP offset (+10.03 Hz). The pilot
/// at bin 7 is a continuous (model-B) carrier turning by 2π·(17/64)·7 per symbol; taken for
/// a grid rotation it moved the offset to +12.75 Hz.
#[test]
#[ignore = "corpus"]
fn m_item188_mil39_channels_auto() {
    let f = need!("item188/files/signal97_f.wav");
    let d = tmp("mil39a");
    let r = p(&d.join("r7014.wav"));
    ok(&["op", "resample", &f, "--sr", "7014", "-o", &r]);
    let args = [
        "ofdm",
        "channels",
        &r,
        "--t",
        "3.2:35.328",
        "--lu",
        "128",
        "--lg",
        "34",
    ];
    let a = num_after(&ok(&args), "offset ");
    let mut aa = args.to_vec();
    aa.push("--auto");
    let b = num_after(&ok(&aa), "offset ");
    assert_abs("offset after --auto", b, a, 0.1);
}
