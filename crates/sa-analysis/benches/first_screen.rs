//! Time to the first complete screen of a 10-minute 48 kHz mono file (target < 300 ms):
//! a fresh model, whole file on 1300 px, until every visible tile is computed.

use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use sa_analysis::SonogramModel;
use sa_dsp::StftParams;

fn first_screen(c: &mut Criterion) {
    let sr = 48000.0;
    let x = sa_gen::white_noise(48000 * 600, 0.1, false, 1);
    let mut g = c.benchmark_group("sonogram");
    g.sample_size(10);
    g.bench_function("first_screen_10min_48k_1300px", |b| {
        b.iter(|| {
            let m = SonogramModel::new(x.clone(), sr, StftParams::default()).unwrap();
            loop {
                let v = m.tiles_for_view(0.0, 600.0, 1300.0);
                if v.missing == 0 {
                    break;
                }
                std::thread::sleep(Duration::from_micros(200));
            }
        })
    });
    g.finish();
}

criterion_group!(benches, first_screen);
criterion_main!(benches);
