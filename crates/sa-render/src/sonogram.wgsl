// Sonogram tile shader: dB texture → level → palette colour.
//
// One instance per (tile, frequency chunk). The quad covers the tile's visible time span and
// the full plot height; `uv` are texel coordinates (u = column, v = bin relative to the chunk,
// texel k covering [k, k+1)). Per axis:
//   * compressing (≥ 1 texel per pixel), or interpolation off: the fragment max-pools the
//     texels under its footprint (up to 8 samples) so narrow lines and short bursts are not
//     lost when zoomed out (SA: maximum hold when compressing);
//   * stretching (< 1 texel per pixel) with interpolation on (GitHub issue #1): bicubic
//     Catmull-Rom through the 4 nearest texels, clamped to the two middle ones (no overshoot:
//     no level appears that is not between its neighbours). Display only. The texture holds
//     `apron` columns of the neighbouring tiles on each side (texture row = column + apron),
//     so the cubic taps read across the tile edge and tiles join without a seam.
//
// Level (mirrors `colormap::LevelMap::level` / `normalize_level`):
//   k > 0 (SA scale, issue #4): level = 20·log10(k·10^(db/20) + 1)  (0 dB = silence)
//                         ALC: level = 20·log10(2900·10^((db − peak)/20) + 1) − 20·log10(2901)
//   k ≤ 0 (dBFS):         level = db, ALC: db − peak
//   top = alc ? 0 : top_db
//   t   = clamp((level - (top - range)) / range, 0, 1)
//   idx = floor(t * 255 + 0.5)         (interpolation on: linear between LUT entries)

struct Inst {
    @location(0) rect: vec4<f32>,  // ndc x0, x1, y0 (bottom), y1 (top)
    @location(1) uv: vec4<f32>,    // u0, u1, v0 (bottom), v1 (top)
    @location(2) foot: vec4<f32>,  // texels per pixel (u, v), dims (cols, bins)
    @location(3) map: vec4<f32>,   // top_db, range_db, alc (0/1), palette row
    @location(4) scale: vec4<f32>, // k (≤ 0: dBFS), interpolation (0/1), apron, unused
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) foot: vec4<f32>,
    @location(2) @interpolate(flat) map: vec4<f32>,
    @location(3) @interpolate(flat) scale: vec4<f32>,
};

@group(0) @binding(0) var data_tex: texture_2d<f32>;  // width = bins in chunk, height = cols + 2·apron
@group(0) @binding(1) var peak_tex: texture_2d<f32>;  // width = cols + 2·apron, height = 1
@group(0) @binding(2) var lut_tex: texture_2d<f32>;   // 256 × palettes

// 20·log10(x) and 10^(x/20).
const DB_PER_LOG2: f32 = 6.0205999;
const LOG2_10_OVER_20: f32 = 0.16609640;
const FLOOR_DB: f32 = -300.0;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, inst: Inst) -> VsOut {
    // Two triangles: (0,0) (1,0) (0,1) / (0,1) (1,0) (1,1)
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let c = corners[vi];
    var out: VsOut;
    let x = mix(inst.rect.x, inst.rect.y, c.x);
    let y = mix(inst.rect.z, inst.rect.w, c.y);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(mix(inst.uv.x, inst.uv.y, c.x), mix(inst.uv.z, inst.uv.w, c.y));
    out.foot = inst.foot;
    out.map = inst.map;
    out.scale = inst.scale;
    return out;
}

fn level(db: f32, peak: f32, k: f32, alc: bool) -> f32 {
    if (k > 0.0) {
        if (alc) {
            var rel = 0.0;
            if (db > FLOOR_DB) {
                rel = exp2((db - peak) * LOG2_10_OVER_20);
            }
            return DB_PER_LOG2 * (log2(2900.0 * rel + 1.0) - log2(2901.0));
        }
        if (!(db > FLOOR_DB)) {
            return 0.0;
        }
        return DB_PER_LOG2 * log2(k * exp2(db * LOG2_10_OVER_20) + 1.0);
    }
    if (alc) {
        return db - peak;
    }
    return db;
}

// Catmull-Rom weights of the taps −1, 0, 1, 2 at fraction t.
fn cubic_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return 0.5 * vec4<f32>(
        -t3 + 2.0 * t2 - t,
        3.0 * t3 - 5.0 * t2 + 2.0,
        -3.0 * t3 + 4.0 * t2 + t,
        t3 - t2,
    );
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let cols = in.foot.z;
    let bins = in.foot.w;
    if (in.uv.x < 0.0 || in.uv.x >= cols || in.uv.y < 0.0 || in.uv.y >= bins) {
        discard;
    }
    let fu = max(in.foot.x, 1e-6);
    let fv = max(in.foot.y, 1e-6);
    let top_db = in.map.x;
    let range = max(in.map.y, 0.1);
    let alc = in.map.z > 0.5;
    let k = in.scale.x;
    let interp = in.scale.y > 0.5;
    let apron = in.scale.z;
    let top = select(top_db, 0.0, alc);

    // Taps along u (columns) and v (bins): index (−1 = skip) and weight; `*_max`: max-pool.
    var ui: array<i32, 8>;
    var uw: array<f32, 8>;
    var un = 0;
    let u_cubic = interp && fu < 1.0;
    if (u_cubic) {
        let x = in.uv.x - 0.5;
        let i0 = floor(x);
        let w = cubic_weights(x - i0);
        for (var j = 0; j < 4; j = j + 1) {
            ui[j] = i32(clamp(i0 + f32(j - 1), -apron, cols - 1.0 + apron) + apron);
            uw[j] = w[j];
        }
        un = 4;
    } else {
        un = i32(clamp(ceil(fu), 1.0, 8.0));
        for (var j = 0; j < un; j = j + 1) {
            let u = in.uv.x - 0.5 * fu + (f32(j) + 0.5) * fu / f32(un);
            ui[j] = i32(clamp(floor(u), 0.0, cols - 1.0) + apron);
            uw[j] = 1.0;
        }
    }
    var vi: array<i32, 8>;
    var vw: array<f32, 8>;
    var vn = 0;
    let v_cubic = interp && fv < 1.0;
    if (v_cubic) {
        let y = in.uv.y - 0.5;
        let i0 = floor(y);
        let w = cubic_weights(y - i0);
        for (var j = 0; j < 4; j = j + 1) {
            vi[j] = i32(clamp(i0 + f32(j - 1), 0.0, bins - 1.0));
            vw[j] = w[j];
        }
        vn = 4;
    } else {
        vn = i32(clamp(ceil(fv), 1.0, 8.0));
        for (var j = 0; j < vn; j = j + 1) {
            let v = in.uv.y - 0.5 * fv + (f32(j) + 0.5) * fv / f32(vn);
            if (v < 0.0 || v >= bins) {
                vi[j] = -1;
            } else {
                vi[j] = i32(floor(v));
            }
            vw[j] = 1.0;
        }
    }

    var acc_u = select(-1e30, 0.0, u_cubic);
    var lo_u = 1e30;
    var hi_u = -1e30;
    for (var a = 0; a < un; a = a + 1) {
        let col = ui[a];
        let peak = textureLoad(peak_tex, vec2<i32>(col, 0), 0).r;
        var acc_v = select(-1e30, 0.0, v_cubic);
        var lo_v = 1e30;
        var hi_v = -1e30;
        for (var b = 0; b < vn; b = b + 1) {
            if (vi[b] < 0) {
                continue;
            }
            let db = textureLoad(data_tex, vec2<i32>(vi[b], col), 0).r;
            let lv = level(db, peak, k, alc);
            if (v_cubic) {
                acc_v = acc_v + vw[b] * lv;
                if (b == 1 || b == 2) {
                    lo_v = min(lo_v, lv);
                    hi_v = max(hi_v, lv);
                }
            } else {
                acc_v = max(acc_v, lv);
            }
        }
        if (v_cubic) {
            acc_v = clamp(acc_v, lo_v, hi_v);
        }
        if (u_cubic) {
            acc_u = acc_u + uw[a] * acc_v;
            if (a == 1 || a == 2) {
                lo_u = min(lo_u, acc_v);
                hi_u = max(hi_u, acc_v);
            }
        } else {
            acc_u = max(acc_u, acc_v);
        }
    }
    if (u_cubic) {
        acc_u = clamp(acc_u, lo_u, hi_u);
    }
    let best = max(-1.0, (acc_u - (top - range)) / range);
    let t = clamp(best, 0.0, 1.0);
    let row = i32(in.map.w);
    if (interp) {
        let x = t * 255.0;
        let i = min(i32(floor(x)), 254);
        let c0 = textureLoad(lut_tex, vec2<i32>(i, row), 0);
        let c1 = textureLoad(lut_tex, vec2<i32>(i + 1, row), 0);
        return mix(c0, c1, clamp(x - f32(i), 0.0, 1.0));
    }
    let idx = min(i32(floor(t * 255.0 + 0.5)), 255);
    return textureLoad(lut_tex, vec2<i32>(idx, row), 0);
}
