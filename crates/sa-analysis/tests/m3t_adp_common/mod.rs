//! Shared helpers of the M3 ADP robustness matrix (`m3t_adp.rs`: the reduced set and the
//! edge cases; `slow_m3t_adp_matrix.rs`: the full matrix, release).
//!
//! SNR in these tests is the **in-band SNR**: signal power over the noise power inside the H
//! band given to ADP (not the full-band SNR of `sa_gen::add_awgn`).
#![allow(dead_code)]

use sa_analysis::measure::{self, AdpParams, AdpResult};
use sa_core::{Samples, Selection, Signal};
use sa_dsp::no_progress;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mod {
    /// Linear modulation: constellation, pulse.
    Lin(sa_gen::Constellation, sa_gen::Pulse),
    Msk,
    Gmsk(f64),
    /// CP-FSK: levels, shift as a fraction of Br.
    Fsk(u32, f64),
}

#[derive(Debug, Clone, Copy)]
pub struct Case {
    pub name: &'static str,
    pub m: Mod,
    pub br: f64,
    pub sr: f64,
    /// Carrier (real) or offset from DC (I/Q).
    pub fc: f64,
    pub complex: bool,
}

/// Occupied band half-width around the carrier.
pub fn half_bw(m: Mod, br: f64) -> f64 {
    match m {
        Mod::Lin(_, sa_gen::Pulse::Rrc { alpha, .. }) => 0.5 * (1.0 + alpha) * br * 1.05,
        Mod::Lin(_, _) => 1.0 * br, // rect / gaussian: main lobe ±Br
        Mod::Msk => 0.75 * br,
        Mod::Gmsk(_) => 0.6 * br,
        Mod::Fsk(m, s) => 0.5 * f64::from(m - 1) * s * br + 0.75 * br,
    }
}

pub fn make_sig(c: &Case, nsym: f64, seed: u64) -> Samples {
    let len = (nsym / c.br * c.sr).round() as usize;
    match c.m {
        Mod::Lin(constellation, pulse) => sa_gen::shaped(&sa_gen::ShapedParams {
            constellation,
            pulse,
            sample_rate: c.sr,
            carrier: c.fc,
            baud: c.br,
            len,
            amp: 0.3,
            complex: c.complex,
            seed,
        }),
        Mod::Msk | Mod::Gmsk(_) => sa_gen::msk(&sa_gen::MskParams {
            sample_rate: c.sr,
            carrier: c.fc,
            baud: c.br,
            len,
            amp: 0.3,
            bt: if let Mod::Gmsk(bt) = c.m {
                Some(bt)
            } else {
                None
            },
            complex: c.complex,
            seed,
        }),
        Mod::Fsk(levels, s) => sa_gen::fsk(&sa_gen::FskParams {
            sample_rate: c.sr,
            carrier: c.fc,
            shift: s * c.br,
            levels,
            baud: c.br,
            len,
            amp: 0.3,
            complex: c.complex,
            seed,
        }),
    }
}

/// Add noise so that the SNR inside `band` is `snr_db`.
pub fn noisy(x: &Samples, sr: f64, band: (f64, f64), snr_db: f64, seed: u64) -> Samples {
    let b = band.1 - band.0;
    let full = match x {
        Samples::Real(_) => sr / 2.0,
        Samples::Complex(_) => sr,
    };
    sa_gen::add_awgn(x, snr_db - 10.0 * (full / b).log10(), seed)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Outcome {
    Ok,
    /// Br within 1 % but not within 0.01 %.
    Inaccurate,
    /// Wrong line (harmonic, sub-harmonic, or unrelated).
    Wrong,
    None,
}

pub fn classify(r: &AdpResult, br: f64) -> (Outcome, f64) {
    match r.best {
        None => (Outcome::None, f64::NAN),
        Some(b) => {
            let e = (b.br - br) / br;
            let o = if e.abs() < 1e-4 {
                Outcome::Ok
            } else if e.abs() < 1e-2 {
                Outcome::Inaccurate
            } else {
                Outcome::Wrong
            };
            (o, e)
        }
    }
}

pub struct Stats {
    pub ok: usize,
    pub total: usize,
    pub confident_wrong: Vec<String>,
    pub b5_fail: Vec<String>,
}

pub fn run(c: &Case, snr: f64, nsym: f64, seeds: &[u64], st: &mut Stats) -> String {
    let h = half_bw(c.m, c.br);
    let band = (c.fc - h, c.fc + h);
    let mut ok = 0;
    let mut detail = String::new();
    for &seed in seeds {
        let x = noisy(&make_sig(c, nsym, seed), c.sr, band, snr, seed + 1000);
        let s = Signal::new(x, c.sr, c.name);
        let sel = Selection::default().with_freq(band.0, band.1);
        let r = measure::adp(&s, &sel, &AdpParams::default(), &no_progress);
        let (o, e, conf, br, u) = match &r {
            Ok(r) => {
                let (o, e) = classify(r, c.br);
                (
                    o,
                    e,
                    r.confidence,
                    r.best.map_or(f64::NAN, |b| b.br),
                    r.best.and_then(|b| b.uncertainty).unwrap_or(f64::NAN),
                )
            }
            Err(_) => (Outcome::None, f64::NAN, 0.0, f64::NAN, f64::NAN),
        };
        st.total += 1;
        if o == Outcome::Ok {
            ok += 1;
            st.ok += 1;
        }
        let tag = format!(
            "{} {} Br {} SNR {snr} dB {nsym} sym seed {seed}: {:?} Br {br:.6} err {e:+.2e} ±{:.1e} conf {conf:.2}",
            c.name,
            if c.complex { "IQ" } else { "real" },
            c.br,
            o,
            u / c.br
        );
        let covered = (br - c.br).abs() <= 3.0 * u;
        if conf >= 0.7 && (o == Outcome::Wrong || (o == Outcome::Inaccurate && !covered)) {
            st.confident_wrong.push(tag.clone());
        }
        if o != Outcome::Ok && snr >= 10.0 && nsym >= 2000.0 {
            st.b5_fail.push(tag.clone());
        }
        if o != Outcome::Ok {
            detail.push_str(&format!(" [{o:?} {e:+.1e} c{conf:.2}]"));
        }
    }
    format!("{ok}/{}{detail}", seeds.len())
}

pub fn rrc(a: f64) -> sa_gen::Pulse {
    sa_gen::Pulse::rrc(a)
}

pub fn cases() -> Vec<Case> {
    use sa_gen::Constellation as C;
    let r = |name, m, br, fc| Case {
        name,
        m,
        br,
        sr: 8000.0,
        fc,
        complex: false,
    };
    vec![
        r("QPSK RRC 0.2", Mod::Lin(C::Qpsk, rrc(0.2)), 1200.0, 1800.0),
        r(
            "QPSK RRC 0.35",
            Mod::Lin(C::Qpsk, rrc(0.35)),
            1200.0,
            1800.0,
        ),
        r("QPSK RRC 1.0", Mod::Lin(C::Qpsk, rrc(1.0)), 1200.0, 1800.0),
        r(
            "QPSK rect",
            Mod::Lin(C::Qpsk, sa_gen::Pulse::Rect),
            1200.0,
            1800.0,
        ),
        r(
            "PSK-8 RRC 0.35",
            Mod::Lin(C::Psk8, rrc(0.35)),
            1200.0,
            1700.3,
        ),
        r(
            "QAM-16 RRC 0.35",
            Mod::Lin(C::Qam16, rrc(0.35)),
            2400.0,
            1800.0,
        ),
        r(
            "QPSK RRC 0.35 Br50",
            Mod::Lin(C::Qpsk, rrc(0.35)),
            50.0,
            1234.5,
        ),
        r("MSK", Mod::Msk, 1200.0, 2000.0),
        r("GMSK BT0.25 (TETRAPOL)", Mod::Gmsk(0.25), 1200.0, 2000.0),
        r("FSK-2 h0.6 (GFSK-like)", Mod::Fsk(2, 0.6), 1200.0, 2000.0),
        r("MFSK-16 shift=Br", Mod::Fsk(16, 1.0), 100.0, 2000.0),
        r("MFSK-16 Br50", Mod::Fsk(16, 1.0), 50.0, 1500.0),
        Case {
            name: "VDL-2-like PSK-8 RRC 0.6",
            m: Mod::Lin(C::Psk8, rrc(0.6)),
            br: 10500.0,
            sr: 48_000.0,
            fc: 12_000.0,
            complex: false,
        },
        // I/Q versions with an offset carrier.
        Case {
            name: "QPSK RRC 0.35 IQ+500",
            m: Mod::Lin(C::Qpsk, rrc(0.35)),
            br: 1200.0,
            sr: 8000.0,
            fc: 500.0,
            complex: true,
        },
        Case {
            name: "GMSK BT0.25 IQ-700",
            m: Mod::Gmsk(0.25),
            br: 1200.0,
            sr: 8000.0,
            fc: -700.0,
            complex: true,
        },
        Case {
            name: "MFSK-16 IQ+300",
            m: Mod::Fsk(16, 1.0),
            br: 100.0,
            sr: 8000.0,
            fc: 300.0,
            complex: true,
        },
    ]
}

/// The B-2 / B-5 robustness matrix over `cases()` × `lens` (symbols) × `snrs` (in-band dB) ×
/// `seeds`: prints the table and asserts B-5 (Br within 0.01 % at SNR ≥ 10 dB and ≥ 2000
/// symbols) and no confident (≥ 0.7) wrong answer (see `m3t_adp.rs`).
pub fn robustness_matrix(snrs: &[f64], lens: &[f64], seeds: &[u64]) {
    let mut st = Stats {
        ok: 0,
        total: 0,
        confident_wrong: Vec::new(),
        b5_fail: Vec::new(),
    };
    for c in cases() {
        // VDL-2 at Br 10500 and Br 50 cases: 2000 symbols are enough, keep runtime sane.
        for &nsym in lens {
            let mut row = format!(
                "{:<28} {:<4} {:>5} sym |",
                c.name,
                if c.complex { "IQ" } else { "real" },
                nsym
            );
            for &snr in snrs {
                row.push_str(&format!(
                    " {snr:>2}dB {}",
                    run(&c, snr, nsym, seeds, &mut st)
                ));
                row.push_str(" |");
            }
            println!("{row}");
        }
    }
    println!(
        "ADP matrix: {}/{} within 0.01 % ({:.1} %)",
        st.ok,
        st.total,
        100.0 * st.ok as f64 / st.total as f64
    );
    for t in &st.confident_wrong {
        println!("CONFIDENT WRONG: {t}");
    }
    for t in &st.b5_fail {
        println!("B-5 FAIL: {t}");
    }
    assert!(
        st.confident_wrong.is_empty(),
        "{} confident (≥ 0.7) wrong ADP results:\n{}",
        st.confident_wrong.len(),
        st.confident_wrong.join("\n")
    );
    assert!(
        st.b5_fail.is_empty(),
        "{} B-5 failures at SNR ≥ 10 dB, ≥ 2000 symbols:\n{}",
        st.b5_fail.len(),
        st.b5_fail.join("\n")
    );
}
