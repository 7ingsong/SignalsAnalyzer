//! Tester's property sweep of O-30 / GitHub #34: on random data-only OFDM records (LU 64…1024,
//! LG = LU/4…LU/32, BPSK…16-QAM and differential modulations, real and I/Q, SNR 0…20 dB,
//! multipath inside the CP, an analysis timing and shift slightly off as ADP's may be) no
//! symbol is ever shown on an "own grid". 160 signals: a slow sweep (release build).

mod m6t_o30_common;

use m6t_o30_common::{Rng, TwoSections, shown_all, switched};
use sa_gen::OfdmModulation;

#[test]
fn data_only_records_never_switch() {
    let mods = [
        OfdmModulation::Bpsk,
        OfdmModulation::Qpsk,
        OfdmModulation::Psk8,
        OfdmModulation::Qam16,
        OfdmModulation::Dbpsk,
        OfdmModulation::Dqpsk,
        OfdmModulation::Pi4Dqpsk,
    ];
    let mut rng = Rng::new(0x0030_0034);
    let mut fails = Vec::new();
    let mut total_symbols = 0usize;
    let t0 = std::time::Instant::now();
    for case in 0..160 {
        let lu = rng.pick(&[64usize, 128, 256, 256, 512, 1024]);
        let lg = lu / rng.pick(&[4usize, 8, 16, 32]);
        let lg = lg.max(2);
        let complex = rng.next().is_multiple_of(3);
        let shift = 9600.0 / lu as f64;
        let max_bins = if complex { lu * 3 / 4 } else { lu * 3 / 8 };
        let channels = ((rng.uniform(0.3, 1.0) * max_bins as f64) as usize).max(4);
        let first_bin = if complex {
            -((channels / 2) as i64)
        } else {
            (lu / 32).max(1) as i64
        };
        // 0…2 echoes inside the CP.
        let echoes: Vec<(f64, f64, f64)> = (0..rng.next() % 3)
            .map(|_| {
                let d = rng.uniform(1.0, (lg as f64 * 0.8).max(1.5)).round() / 9600.0;
                let g = rng.uniform(0.1, 0.6);
                let ph = rng.uniform(0.0, std::f64::consts::TAU);
                (d, g * ph.cos(), g * ph.sin())
            })
            .collect();
        let t = TwoSections {
            lu,
            lg,
            channels,
            first_bin,
            modulation: rng.pick(&mods),
            data_symbols: 30 + (rng.next() % 21) as usize,
            tail_symbols: 0,
            off_data: rng.uniform(-0.5, 0.5) * shift,
            snr: Some(rng.uniform(0.0, 20.0)),
            seed: 100 + case,
            complex,
            echoes,
            ..TwoSections::new()
        };
        let mut c = t.channel_params();
        // ADP-like errors: timing ±LG/8, shift ±0.05 bin.
        c.timing += rng.uniform(-1.0, 1.0) * lg as f64 / 8.0;
        c.offset_hz += rng.uniform(-0.05, 0.05) * shift;
        let what = format!(
            "case {case}: LU {lu} LG {lg} {:?} {} ch {channels} SNR {:.1} echoes {:?} \
             offset {:.2} (analysis {:.2}, timing {:.1})",
            t.modulation,
            if complex { "I/Q" } else { "real" },
            t.snr.unwrap(),
            t.echoes,
            t.off_data,
            c.offset_hz,
            c.timing
        );
        let (pr, a) = t.run_with(&c);
        total_symbols += a.nsym;
        let shown = shown_all(&pr, &a);
        let sw = switched(&shown);
        if !sw.is_empty() {
            let grids: Vec<_> = sw
                .iter()
                .map(|&k| (k, shown[k].own_grid.unwrap()))
                .collect();
            fails.push(format!(
                "{what}: switched {sw:?} of {}: {grids:?}\n  repro: {t:?}\n  analysis timing \
                 {:?} offset {:?}",
                a.nsym, c.timing, c.offset_hz
            ));
        }
    }
    eprintln!(
        "160 data-only records, {total_symbols} symbols, {} with switches, {:.1} s",
        fails.len(),
        t0.elapsed().as_secs_f64()
    );
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The same random records with a second section on another grid (0.25…0.5 bin off, either
/// sign, ±LG/2 timing): the data part never switches (the tail may stay on the channel grid
/// at a low SNR or a short LG).
#[test]
fn data_part_of_two_section_records_never_switches() {
    let mut rng = Rng::new(0x0034_0030);
    let mut fails = Vec::new();
    let (mut hit, mut tails) = (0usize, 0usize);
    for case in 0..80 {
        let lu = rng.pick(&[128usize, 256, 512]);
        let lg = lu / rng.pick(&[4usize, 8, 16]);
        let shift = 9600.0 / lu as f64;
        let sign = if rng.next().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let t = TwoSections {
            lu,
            lg,
            channels: lu * 3 / 8,
            first_bin: (lu / 32) as i64,
            data_symbols: 30,
            tail_symbols: 15,
            off_data: 0.0,
            off_tail: sign * rng.uniform(0.25, 0.5) * shift,
            tail_shift: (rng.uniform(-0.5, 0.5) * lg as f64).round() as i64,
            snr: Some(rng.uniform(0.0, 20.0)),
            seed: 500 + case,
            ..TwoSections::new()
        };
        let (pr, a) = t.run();
        let sw = switched(&shown_all(&pr, &a));
        let data: Vec<usize> = sw.iter().copied().filter(|&k| k < t.boundary()).collect();
        hit += sw.len() - data.len();
        tails += a.nsym - t.boundary();
        if !data.is_empty() {
            fails.push(format!(
                "case {case}: LU {lu} LG {lg} tail {:.2} Hz shift {} SNR {:.1}: data {data:?}",
                t.off_tail,
                t.tail_shift,
                t.snr.unwrap()
            ));
        }
    }
    eprintln!(
        "80 two-section records: tail symbols on their own grid {hit}/{tails}, {} with data \
         switches",
        fails.len()
    );
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
