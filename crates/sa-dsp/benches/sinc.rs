//! U-9 sinc reconstruction cost per frame: 4000 px at the 4 px / sample threshold (1000
//! samples × 4 points), at 16 px / sample, and the FSK trace's view ± one span (3×).

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use sa_dsp::sinc::{sinc_fill, sinc_fill_grid};

fn bench_sinc(c: &mut Criterion) {
    let x: Vec<f32> = sa_gen::white_noise(200_000, 0.1, false, 7)
        .as_real()
        .unwrap()
        .to_vec();
    let mut g = c.benchmark_group("sinc");
    for (name, points, sub) in [
        ("grid_4px", 4001usize, 4usize),
        ("grid_16px", 4001, 16),
        ("grid_4px_x3", 12_001, 4),
    ] {
        let mut out = vec![0.0f32; points];
        g.throughput(Throughput::Elements(points as u64));
        g.bench_function(BenchmarkId::new(name, points), |b| {
            b.iter(|| sinc_fill_grid(x.len(), |i| x[i], 50_000, sub, &mut out))
        });
    }
    let mut out = vec![0.0f32; 4001];
    g.throughput(Throughput::Elements(4001));
    g.bench_function("fill_4000_points", |b| {
        b.iter(|| sinc_fill(x.len(), |i| x[i], 70_000.3, 0.25, &mut out))
    });
    g.finish();
}

criterion_group!(benches, bench_sinc);
criterion_main!(benches);
