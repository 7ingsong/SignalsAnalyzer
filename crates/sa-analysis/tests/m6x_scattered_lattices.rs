//! Tester's O-43 (GitHub #34): the scattered pilots' lattice on lattices other than the
//! HF modem's — cycles 2, 3, 4, 5, 8; carrier steps 1, 2, 3, 4, 12; negative shifts; a
//! first pilot on an odd / even bin; pilots on every carrier (step 1); boosted pilots
//! (+2.5 dB, DRM-like gain references, 16-QAM) — through the per-carrier test and the pooled
//! lattice search; robustness (spurious pilot-like carriers and CW tones off the grid,
//! frequency-selective fading, two-path Doppler 0.5…2 Hz, a residual offset 0.5…2 Hz); a
//! band with a gap of data-only carriers inside the pilot span (completion must not mark
//! them). A reduced set (one or two seeds); the seed sweeps are in
//! `slow_m6x_scattered_sweep.rs`.
//!
//! Every record: QPSK (or 16-QAM), LU 256 / LG 64 at 9600 Hz (Br 30 Bd), 600 symbols,
//! analysed at the generator's grid. "Detected" = the reported lattice describes the
//! transmitted pilot cells (step, spacing, signed shift, a pilot of symbol 0 at its first
//! bin), ≥ 80 % of the transmitted pilot carriers reported with their phase, and no reported
//! carrier that is not a pilot carrier at that phase.

#[path = "m6x_scattered_common/mod.rs"]
mod common;

use common::*;
use sa_gen::OfdmModulation;

fn lat(step: i64, cycle: i64, shift: i64, b0: i64) -> Option<Lat> {
    Some(Lat {
        step,
        cycle,
        shift,
        b0,
    })
}

fn case(channels: usize, l: Option<Lat>, seed: u64) -> Case {
    let mut c = Case::new(channels, 9, 600, seed);
    c.lat = l;
    c
}

/// Detected, no false carrier; `Err` names the failure.
fn detected(tag: &str, c: &Case) -> Result<sa_analysis::ofdm::ChannelAnalysis, String> {
    let ch = c.analyse();
    check_detected(c, &ch).map_err(|e| format!("{tag}: {e}"))?;
    let f = false_carriers(c, &ch);
    if !f.is_empty() {
        return Err(format!("{tag}: false carriers {f:?}"));
    }
    Ok(ch)
}

/// The lattices of the module docs at 25 dB: the per-carrier test finds every pilot carrier
/// (the set complete), the lattice with its signed shift, the level within 0.5 dB, and the
/// description names the shift with its sign. The Equalised constellation of a pilot carrier
/// leaves out exactly its pilot cells.
#[test]
fn lattice_variety_per_carrier() {
    let boost25 = 10f64.powf(2.5 / 20.0);
    // (tag, channels, lattice, boost, 16-QAM)
    let cases = [
        ("cycle 2, step 2", 73, lat(2, 2, 2, 9), 1.0, false),
        ("cycle 4, step 1, +1", 73, lat(1, 4, 1, 9), 1.0, false),
        (
            "cycle 4, step 1, -1, even first bin",
            73,
            lat(1, 4, -1, 10),
            1.0,
            false,
        ),
        ("cycle 8, step 1, +3", 73, lat(1, 8, 3, 9), 1.0, false),
        ("cycle 8, step 2, -6", 73, lat(2, 8, -6, 10), 1.0, false),
        (
            "cycle 3, step 3, -3, odd first bin",
            73,
            lat(3, 3, -3, 11),
            1.0,
            false,
        ),
        (
            "cycle 3, step 1, -1 (every carrier)",
            73,
            lat(1, 3, -1, 9),
            1.0,
            false,
        ),
        (
            "cycle 4, step 12 (37 channels)",
            37,
            lat(12, 4, 12, 9),
            1.0,
            false,
        ),
        (
            "DRM-like cycle 5, step 4, +2.5 dB, 16-QAM",
            73,
            lat(4, 5, 4, 10),
            boost25,
            true,
        ),
    ];
    let mut fails = Vec::new();
    for (i, &(tag, n, l, boost, qam)) in cases.iter().enumerate() {
        let mut c = case(n, l, 20 + i as u64);
        c.boost = boost;
        if qam {
            c.p.modulation = OfdmModulation::Qam16;
        }
        let ch = match detected(tag, &c) {
            Ok(ch) => ch,
            Err(e) => {
                fails.push(e);
                continue;
            }
        };
        let s = ch.scattered.as_ref().unwrap();
        let l = l.unwrap();
        let truth = c.pilot_carriers();
        if s.pooled || s.carriers.len() != truth.len() {
            fails.push(format!(
                "{tag}: pooled {} / {} of {} carriers",
                s.pooled,
                s.carriers.len(),
                truth.len()
            ));
        }
        let want_db = 20.0 * boost.log10();
        if (s.boost_db - want_db).abs() > 0.5 {
            fails.push(format!(
                "{tag}: boost {:.2} dB, want {want_db:.2}",
                s.boost_db
            ));
        }
        let d = s.describe();
        let want = format!(
            "every {} bins, shift {:+} bins per symbol, cycle {} symbols",
            l.step * l.cycle,
            l.reported_shift(),
            l.cycle
        );
        if !d.contains(&want) {
            fails.push(format!("{tag}: {d:?} lacks {want:?}"));
        }
        let b = truth[truth.len() / 2];
        let pts = ch.equalised_constellation(b, 1, 0, None);
        let pilots = (0..ch.nsym).filter(|&k| s.is_pilot(b, k)).count();
        if pts.len() + pilots != ch.nsym || pilots < ch.nsym / l.cycle as usize {
            fails.push(format!(
                "{tag}: bin {b}: {} equalised points, {pilots} pilot cells of {}",
                pts.len(),
                ch.nsym
            ));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// The pooled lattice search (the data symbol after each pilot symbol biased, coherence
/// 0.55…0.7: the per-carrier test rejects every carrier) on the lattices whose data then
/// still differ from the pilots (cycle ≥ 3), 15 dB. Step 12 is out of the pooled search's
/// range by design (steps up to channels / max(3, 10 % of the channels)).
#[test]
fn lattice_variety_pooled() {
    let cases = [
        ("cycle 3, step 2", 73, lat(2, 3, 2, 9)),
        ("cycle 4, step 2, -2", 73, lat(2, 4, -2, 9)),
        ("cycle 4, step 1, +1", 73, lat(1, 4, 1, 9)),
        ("cycle 8, step 1, +3", 73, lat(1, 8, 3, 9)),
        ("cycle 8, step 2, -6", 73, lat(2, 8, -6, 10)),
        ("cycle 3, step 3, -3, odd first bin", 73, lat(3, 3, -3, 11)),
        ("cycle 5, step 4", 73, lat(4, 5, 4, 10)),
    ];
    let mut fails = Vec::new();
    for (i, &(tag, n, l)) in cases.iter().enumerate() {
        let mut c = case(n, l, 3 + i as u64 % 2);
        c.bias = 1.3;
        c.snr = 15.0;
        match detected(tag, &c) {
            Ok(ch) if !ch.scattered.as_ref().unwrap().pooled => {
                fails.push(format!("{tag}: not by the pooled search"));
            }
            Ok(_) => {}
            Err(e) => fails.push(e),
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// Lattices whose pilot carriers fall in one phase at the service-symbol probe's stride
/// (every ⌈channels / 16⌉-th channel): step 1 / cycle 5 on 73 channels (stride 5), step 1 /
/// cycle 4 on 64 channels (stride 4), step 2 / cycle 2 on 64 channels, step 1 / cycle 3 on
/// 48 channels (stride 3). The probed channels all carry a pilot in the same symbols, which
/// must not be taken for service symbols (every channel known in those symbols): the
/// lattice is to be found as on any other layout.
#[test]
fn lattice_aligned_with_the_service_probe() {
    let cases = [
        ("step 1, cycle 5, 73 channels", 73, lat(1, 5, 1, 9)),
        ("step 1, cycle 4, 64 channels", 64, lat(1, 4, 1, 9)),
        ("step 2, cycle 2, 64 channels", 64, lat(2, 2, 2, 9)),
        ("step 1, cycle 3, 48 channels", 48, lat(1, 3, 1, 9)),
    ];
    let mut fails = Vec::new();
    for &(tag, n, l) in &cases {
        let c = case(n, l, 1);
        let ch = c.analyse();
        if let Err(e) = check_detected(&c, &ch) {
            fails.push(format!(
                "{tag}: {e}; service symbols {:?}, equalised EVM {:?} dB",
                ch.service,
                ch.evm_report(None)
                    .map(|r| (r.equalised_db * 10.0).round() / 10.0)
            ));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// One and two spurious pilot-like carriers off the lattice grid (a pilot every cycle on an
/// even bin), and two CW tones between the bins (40.5 and 60.3 bins, at and above the data
/// level): the lattice is still the HF modem's and no data carrier is marked.
#[test]
fn off_grid_carriers_do_not_spoil_the_lattice() {
    let mut fails = Vec::new();
    for spurs in [vec![(40, 1)], vec![(40, 1), (62, 2)]] {
        let mut c = Case::hf(600, 10);
        c.spurs = spurs.clone();
        if let Err(e) = detected(&format!("spurs {spurs:?}"), &c) {
            fails.push(e);
        }
    }
    let mut c = Case::hf(600, 10);
    c.tones = vec![(40.5 * 37.5, 1.0), (60.3 * 37.5, 1.5)];
    if let Err(e) = detected("CW tones", &c) {
        fails.push(e);
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// Frequency-selective fading (a static echo of 0.7 at 2 ms: notches every 500 Hz, 10 dB
/// deep), two-path fading with a differential Doppler of 0.5, 1 and 2 Hz, and a residual
/// frequency offset of 0.5, 1 and 2 Hz the analysis does not know: the HF lattice found.
#[test]
fn lattice_under_fading_doppler_and_offset() {
    let mut fails = Vec::new();
    for (echo, dop) in [(0.7, 0.0), (0.65, 0.5), (0.65, 1.0), (0.65, 2.0)] {
        let mut c = Case::hf(600, 11);
        c.fading = Some(Fading {
            echo,
            delay_s: 2e-3,
            doppler_hz: dop,
        });
        if let Err(e) = detected(&format!("echo {echo}, Doppler {dop} Hz"), &c) {
            fails.push(e);
        }
    }
    for off in [0.5, 1.0, 2.0] {
        let mut c = Case::hf(600, 12);
        c.p.offset_hz = off;
        if let Err(e) = detected(&format!("offset {off} Hz"), &c) {
            fails.push(e);
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// A gap of data-only carriers inside the pilot span (the HF lattice without pilots on bins
/// 39…55: 9 pilot carriers of 36 carry data in every symbol). Neither the per-carrier
/// test's lattice completion nor the pooled search may mark them as pilot carriers (a data
/// carrier's most coherent phase is the lattice's by chance in one case of p).
#[test]
fn gap_in_the_pilot_span_is_not_marked() {
    let gap: Vec<i64> = (39..=55).step_by(2).collect();
    let mut fails = Vec::new();
    for (seed, pooled) in [(9, false), (21, false), (22, false), (9, true)] {
        let mut c = Case::hf(600, seed);
        c.gap = gap.clone();
        if pooled {
            c.bias = 1.3;
            c.snr = 15.0;
        }
        let ch = c.analyse();
        let marked: Vec<_> = ch
            .scattered
            .as_ref()
            .map(|s| {
                s.carriers
                    .iter()
                    .filter(|x| gap.contains(&x.0))
                    .copied()
                    .collect()
            })
            .unwrap_or_default();
        if let Err(e) = check_detected(&c, &ch) {
            fails.push(format!("seed {seed}, pooled {pooled}: {e}"));
        }
        if !marked.is_empty() {
            let evm = ch.evm_report(None).map(|r| r.equalised_db);
            fails.push(format!(
                "seed {seed}, pooled {pooled}: gap carriers marked as pilots {marked:?} \
                 (equalised EVM readout {evm:?} dB)"
            ));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
