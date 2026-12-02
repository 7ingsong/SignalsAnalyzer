//! STFT throughput (columns/s) at SizeFFT 1024 and 8192, real and complex.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use sa_core::SignalKind;
use sa_dsp::{Stft, StftParams, WindowKind};

fn bench_stft(c: &mut Criterion) {
    let mut g = c.benchmark_group("stft");
    g.sample_size(10);
    for &n in &[1024usize, 8192] {
        let cols = 4096usize;
        let len = n * cols;
        for kind in [SignalKind::Real, SignalKind::Complex] {
            let samples = match kind {
                SignalKind::Real => sa_gen::white_noise(len, 0.1, false, 1),
                SignalKind::Complex => sa_gen::white_noise(len, 0.1, true, 1),
            };
            let params = StftParams {
                fft_size: n,
                hop: n,
                window: WindowKind::default(),
                hres: false,
            };
            let stft = Stft::new(params, kind).unwrap();
            let bins = stft.n_bins();
            let mut out = vec![0.0f32; cols * bins];
            let mut peaks = vec![0.0f32; cols];
            g.throughput(Throughput::Elements(cols as u64));
            g.bench_function(BenchmarkId::new(format!("{kind:?}"), n), |b| {
                b.iter(|| {
                    stft.compute_pooled(&samples, 0, 1, &mut out, &mut peaks, &|| false)
                        .unwrap()
                })
            });
        }
    }
    g.finish();
}

criterion_group!(benches, bench_stft);
criterion_main!(benches);
