//! M6 OFDM performance (O-1 target: Find CT 4–6 s on a 30 s record): Find CT on 30 s of
//! WinDRM-like OFDM at 8 kHz (default Br 10–250 and wide 5–400), at 48 kHz (periodogram-pruned
//! path), and ADP + channel analysis on the same record.

use criterion::{Criterion, criterion_group, criterion_main};
use sa_analysis::ofdm::{self, CtParams, OfdmAdpParams};
use sa_core::{Selection, Signal};
use sa_dsp::no_progress;
use sa_gen::{OfdmParams, add_awgn};

fn prepared(p: &OfdmParams) -> ofdm::Prepared {
    let x = add_awgn(&sa_gen::ofdm(p), 15.0, 1);
    let s = Signal::new(x, p.sample_rate, "bench");
    ofdm::prepare(&s, &Selection::default(), &no_progress).unwrap()
}

fn bench(c: &mut Criterion) {
    let p8 = OfdmParams::windrm(8000.0).with_duration(30.0);
    let pr8 = prepared(&p8);
    let p48 = OfdmParams::windrm(48000.0).with_duration(30.0);
    let pr48 = prepared(&p48);
    let mut g = c.benchmark_group("ofdm");
    g.sample_size(10);
    g.bench_function("find_ct_30s_8k_br10_250", |b| {
        b.iter(|| ofdm::find_ct(&pr8.z, pr8.sr, &CtParams::default(), &no_progress).unwrap())
    });
    g.bench_function("find_ct_30s_8k_br5_400", |b| {
        let cp = CtParams {
            min_br: 5.0,
            max_br: 400.0,
            ..Default::default()
        };
        b.iter(|| ofdm::find_ct(&pr8.z, pr8.sr, &cp, &no_progress).unwrap())
    });
    g.bench_function("find_ct_30s_48k_br10_250", |b| {
        b.iter(|| ofdm::find_ct(&pr48.z, pr48.sr, &CtParams::default(), &no_progress).unwrap())
    });
    let c0 = ofdm::find_ct(&pr8.z, pr8.sr, &CtParams::default(), &no_progress)
        .unwrap()
        .candidates[0];
    let mut ap = OfdmAdpParams::new(c0.lu, c0.lg);
    ap.ls = Some(c0.ls as f64);
    g.bench_function("adp_30s_8k", |b| {
        b.iter(|| ofdm::ofdm_adp(&pr8.z, pr8.sr, true, &ap, &no_progress).unwrap())
    });
    let a = ofdm::ofdm_adp(&pr8.z, pr8.sr, true, &ap, &no_progress).unwrap();
    let mut chp = ofdm::ChannelParams::new(a.lu, a.lg, a.ls, a.timing);
    chp.offset_hz = a.offset_hz;
    g.bench_function("channels_30s_8k", |b| {
        b.iter(|| ofdm::analyze_channels(&pr8.z, pr8.sr, true, &chp, &no_progress).unwrap())
    });
    g.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
