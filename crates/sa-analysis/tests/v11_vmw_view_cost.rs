//! V-11 cost: zoomed-out VMW views of a 10-min record at 48 kHz (the whole record merged
//! into an 800-pixel-high raster, the X view up to 8 lines). Each view is computed in the
//! app's background job; this measures one job.

use sa_analysis::fsk::vmw::{self, Combine, RasterView};
use std::ops::ControlFlow;

const SR: f64 = 48_000.0;

#[test]
fn zoomed_out_views_of_a_long_record() {
    let n = 10 * 60 * 48_000usize;
    let mut r = sa_gen::Rng::new(4);
    let x: Vec<f32> = (0..n)
        .map(|_| (r.next_u64() >> 40) as f32 / 16_777_216.0 - 0.5)
        .collect();
    let dur = n as f64 / SR;
    let (w_px, h_px) = (1200usize, 800usize);
    println!("10 min @ 48 kHz ({n} samples), raster {w_px} × {h_px} px, whole record:");
    let mut worst = 0.0f64;
    for (ts, xspan, combine) in [
        (0.001, 1.0, Combine::Mean),
        (0.020, 1.0, Combine::Mean),
        (0.106_667, 1.0, Combine::Peak),
        (1.0, 1.0, Combine::Mean),
        (1.0, 8.0, Combine::Peak),
    ] {
        let total = (dur / ts).ceil();
        let merge = ((total / h_px as f64).ceil() as u32).max(1);
        let rows = ((total / f64::from(merge)).ceil() as usize).min(h_px);
        let width = vmw::useful_width(w_px, xspan, ts * SR, merge);
        let v = RasterView {
            start_s: 0.0,
            period_s: ts,
            step: 1,
            rows,
            width,
            x0: 0.0,
            xspan,
            merge,
            combine,
        };
        let t0 = std::time::Instant::now();
        let img = vmw::raster_view(&x, SR, &v, &|_| ControlFlow::Continue(())).unwrap();
        let el = t0.elapsed().as_secs_f64();
        assert_eq!(img.len(), rows * width);
        assert!(img.iter().filter(|v| v.is_finite()).count() > rows * width / 2);
        println!(
            "  TS {:9.3} ms ×{xspan} {combine:?}: merge {merge:4}, {rows} × {width} px: {:.1} ms",
            ts * 1e3,
            el * 1e3
        );
        worst = worst.max(el);
    }
    let limit = if cfg!(debug_assertions) { 10.0 } else { 2.0 };
    assert!(worst < limit, "zoomed-out raster {worst} s");
}
