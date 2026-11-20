// Sonogram tile shader: dB texture → palette colour.
//
// One instance per (tile, frequency chunk). The quad covers the tile's visible time span and
// the full plot height; `uv` are texel coordinates (u = column, v = bin relative to the chunk,
// texel k covering [k, k+1)). Each fragment max-pools the texels under its footprint (up to
// 8×8 samples) so narrow lines and short bursts are not lost when zoomed out.
//
// Level mapping mirrors `colormap::LevelMap::normalize` + `lut_index` exactly:
//   top = alc ? column_peak : top_db
//   t   = clamp((db - (top - range)) / range, 0, 1)
//   idx = floor(t * 255 + 0.5)

struct Inst {
    @location(0) rect: vec4<f32>,  // ndc x0, x1, y0 (bottom), y1 (top)
    @location(1) uv: vec4<f32>,    // u0, u1, v0 (bottom), v1 (top)
    @location(2) foot: vec4<f32>,  // texels per pixel (u, v), dims (cols, bins)
    @location(3) map: vec4<f32>,   // top_db, range_db, alc (0/1), palette row
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) foot: vec4<f32>,
    @location(2) @interpolate(flat) map: vec4<f32>,
};

@group(0) @binding(0) var data_tex: texture_2d<f32>;  // width = bins in chunk, height = cols
@group(0) @binding(1) var peak_tex: texture_2d<f32>;  // width = cols, height = 1
@group(0) @binding(2) var lut_tex: texture_2d<f32>;   // 256 × palettes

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
    return out;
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
    let nu = i32(clamp(ceil(fu), 1.0, 8.0));
    let nv = i32(clamp(ceil(fv), 1.0, 8.0));
    let top_db = in.map.x;
    let range = max(in.map.y, 0.1);
    let alc = in.map.z > 0.5;
    var best = -1.0;
    for (var i = 0; i < nu; i = i + 1) {
        let u = in.uv.x - 0.5 * fu + (f32(i) + 0.5) * fu / f32(nu);
        let col = i32(clamp(floor(u), 0.0, cols - 1.0));
        let peak = textureLoad(peak_tex, vec2<i32>(col, 0), 0).r;
        let top = select(top_db, peak, alc);
        for (var j = 0; j < nv; j = j + 1) {
            let v = in.uv.y - 0.5 * fv + (f32(j) + 0.5) * fv / f32(nv);
            if (v < 0.0 || v >= bins) {
                continue;
            }
            let bin = i32(floor(v));
            let db = textureLoad(data_tex, vec2<i32>(bin, col), 0).r;
            best = max(best, (db - (top - range)) / range);
        }
    }
    let t = clamp(best, 0.0, 1.0);
    let idx = min(i32(floor(t * 255.0 + 0.5)), 255);
    return textureLoad(lut_tex, vec2<i32>(idx, i32(in.map.w)), 0);
}
