//! wgpu sonogram renderer, used through an `egui_wgpu` paint callback.
//!
//! Tiles from [`sa_analysis::SonogramModel`] are uploaded once as `R32Float` textures
//! (width = bins, height = columns; bins split into chunks no wider than the device's
//! `max_texture_dimension_2d`) plus a `cols × 1` peak texture for ALC, and kept in a GPU-side
//! LRU cache keyed by `(model id, tile key)`. Image / ALC / palette, the level scale (SA's
//! `20·log10(|X|/N + 1)` or dBFS) and the interpolation are per-instance shader parameters, so
//! changing them never re-uploads or recomputes anything. HRes tiles (display post-process)
//! have their own key (`TileKey::variant`).
//!
//! Usage: call [`SonogramRenderer::install`] once with the eframe `RenderState`, then each frame
//! add `egui_wgpu::Callback::new_paint_callback(rect, SonogramCallback { .. })` to the painter.

use std::collections::HashMap;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use egui_wgpu::wgpu;
use egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use sa_analysis::{Tile, TileKey};

use crate::colormap::{LUT_SIZE, LevelMap, Palette, all_luts};

/// Default GPU memory cap for cached tile textures.
pub const DEFAULT_GPU_CACHE_BYTES: usize = 512 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Instance {
    rect: [f32; 4],
    uv: [f32; 4],
    foot: [f32; 4],
    map: [f32; 4],
    scale: [f32; 4],
}

struct GpuChunk {
    bind_group: wgpu::BindGroup,
    bin0: usize,
    bins: usize,
}

struct GpuTile {
    chunks: Vec<GpuChunk>,
    bytes: usize,
    last_used: u64,
}

struct ViewDraw {
    buffer: wgpu::Buffer,
    capacity: usize,
    /// `(tile, chunk index)` per instance.
    draws: Vec<((u64, TileKey), usize)>,
}

/// GPU resources for all sonogram views; lives in egui_wgpu's `CallbackResources`.
pub struct SonogramRenderer {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    lut_view: wgpu::TextureView,
    max_dim: usize,
    tiles: HashMap<(u64, TileKey), GpuTile>,
    views: HashMap<u64, ViewDraw>,
    clock: u64,
    gpu_bytes: usize,
    cap_bytes: usize,
}

impl std::fmt::Debug for SonogramRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SonogramRenderer")
            .field("tiles", &self.tiles.len())
            .field("gpu_bytes", &self.gpu_bytes)
            .finish_non_exhaustive()
    }
}

impl SonogramRenderer {
    /// Create the renderer for a colour target of `format` (no depth buffer, 1× MSAA — the
    /// eframe defaults).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sonogram.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("sonogram.wgsl").into()),
        });
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                multisampled: false,
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sonogram_bgl"),
            entries: &[tex_entry(0), tex_entry(1), tex_entry(2)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sonogram_pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sonogram_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Instance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4,
                        4 => Float32x4
                    ],
                })],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // LUT: sRGB bytes. On an sRGB target, sample as sRGB so the output bytes are unchanged.
        let lut_format = if format.is_srgb() {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let rows = Palette::ALL.len() as u32;
        let lut = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sonogram_lut"),
            size: wgpu::Extent3d {
                width: LUT_SIZE as u32,
                height: rows,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: lut_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &lut,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &all_luts(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(LUT_SIZE as u32 * 4),
                rows_per_image: Some(rows),
            },
            wgpu::Extent3d {
                width: LUT_SIZE as u32,
                height: rows,
                depth_or_array_layers: 1,
            },
        );
        let lut_view = lut.create_view(&wgpu::TextureViewDescriptor::default());
        SonogramRenderer {
            pipeline,
            layout,
            lut_view,
            max_dim: device.limits().max_texture_dimension_2d as usize,
            tiles: HashMap::new(),
            views: HashMap::new(),
            clock: 0,
            gpu_bytes: 0,
            cap_bytes: DEFAULT_GPU_CACHE_BYTES,
        }
    }

    /// Create the renderer and store it in the render state's callback resources.
    pub fn install(rs: &egui_wgpu::RenderState) {
        let r = SonogramRenderer::new(&rs.device, &rs.queue, rs.target_format);
        rs.renderer.write().callback_resources.insert(r);
    }

    /// Drop all GPU tiles and view buffers of a model (when its document is closed).
    pub fn remove_model(rs: &egui_wgpu::RenderState, model_id: u64) {
        if let Some(r) = rs
            .renderer
            .write()
            .callback_resources
            .get_mut::<SonogramRenderer>()
        {
            let mut freed = 0;
            r.tiles.retain(|(m, _), t| {
                let keep = *m != model_id;
                if !keep {
                    freed += t.bytes;
                }
                keep
            });
            r.gpu_bytes -= freed;
            r.views.remove(&model_id);
        }
    }

    /// Number of tiles resident on the GPU and their size in bytes.
    pub fn usage(&self) -> (usize, usize) {
        (self.tiles.len(), self.gpu_bytes)
    }

    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, tile: &Tile) -> GpuTile {
        // Rows: the apron columns before the tile, the tile, the apron columns after it.
        let a = apron_of(tile);
        let (data, peaks): (std::borrow::Cow<'_, [f32]>, std::borrow::Cow<'_, [f32]>) = if a > 0 {
            let half = a * tile.bins;
            let mut d = Vec::with_capacity(tile.data.len() + 2 * half);
            d.extend_from_slice(&tile.apron_data[..half]);
            d.extend_from_slice(&tile.data);
            d.extend_from_slice(&tile.apron_data[half..]);
            let mut p = Vec::with_capacity(tile.peaks.len() + 2 * a);
            p.extend_from_slice(&tile.apron_peaks[..a]);
            p.extend_from_slice(&tile.peaks);
            p.extend_from_slice(&tile.apron_peaks[a..]);
            (d.into(), p.into())
        } else {
            ((&tile.data[..]).into(), (&tile.peaks[..]).into())
        };
        let cols = (tile.cols + 2 * a).max(1);
        let make_tex = |label: &str, w: usize, h: usize| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w as u32,
                    height: h as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let peak = make_tex("sonogram_peaks", cols, 1);
        queue.write_texture(
            peak.as_image_copy(),
            bytemuck::cast_slice(&peaks),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(cols as u32 * 4),
                rows_per_image: Some(1),
            },
            peak.size(),
        );
        let peak_view = peak.create_view(&wgpu::TextureViewDescriptor::default());
        let mut chunks = Vec::new();
        let chunk = self.max_dim.max(1);
        let mut bin0 = 0;
        while bin0 < tile.bins {
            let bins = chunk.min(tile.bins - bin0);
            let tex = make_tex("sonogram_tile", bins, cols);
            queue.write_texture(
                tex.as_image_copy(),
                bytemuck::cast_slice(&data),
                wgpu::TexelCopyBufferLayout {
                    offset: (bin0 * 4) as u64,
                    bytes_per_row: Some((tile.bins * 4) as u32),
                    rows_per_image: Some(cols as u32),
                },
                tex.size(),
            );
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sonogram_bg"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&peak_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.lut_view),
                    },
                ],
            });
            chunks.push(GpuChunk {
                bind_group,
                bin0,
                bins,
            });
            bin0 += bins;
        }
        GpuTile {
            chunks,
            bytes: tile.bytes(),
            last_used: self.clock,
        }
    }

    fn evict(&mut self, keep_clock: u64) {
        while self.gpu_bytes > self.cap_bytes {
            let Some(victim) = self
                .tiles
                .iter()
                .filter(|(_, t)| t.last_used < keep_clock)
                .min_by_key(|(_, t)| t.last_used)
                .map(|(k, _)| *k)
            else {
                break;
            };
            if let Some(t) = self.tiles.remove(&victim) {
                self.gpu_bytes -= t.bytes;
            }
        }
    }
}

/// What to draw for one sonogram view this frame.
#[derive(Debug, Clone)]
pub struct SonogramCallback {
    /// Unique id of the model (document); keys the GPU tile cache and the view's buffers.
    pub model_id: u64,
    /// Tiles back to front (from `SonogramModel::tiles_for_view`).
    pub tiles: Vec<Arc<Tile>>,
    /// Visible time range (s).
    pub t0: f64,
    /// Visible time range end (s).
    pub t1: f64,
    /// Visible frequency range, bottom of the plot (Hz).
    pub f_lo: f64,
    /// Visible frequency range, top of the plot (Hz).
    pub f_hi: f64,
    /// Plot size in physical pixels.
    pub size_px: [f32; 2],
    /// Level mapping.
    pub map: LevelMap,
    /// Palette.
    pub palette: Palette,
    /// Level scale: SA's factor `k` (`sa_dsp::level::sa_level_k`), `≤ 0` for dBFS.
    pub scale_k: f32,
    /// Smooth (bicubic) interpolation where the image is stretched (GitHub issue #1);
    /// compressing always keeps the maximum.
    pub interp: bool,
    /// Application-wide frame number (the root viewport's `cumulative_frame_nr`, the same for
    /// every viewport painted in that frame); the GPU tile LRU never evicts tiles used in the
    /// current frame.
    pub frame: u64,
}

impl SonogramCallback {
    fn instance(&self, tile: &Tile, chunk_bin0: usize, chunk_bins: usize) -> Option<Instance> {
        let span = self.t1 - self.t0;
        let fspan = self.f_hi - self.f_lo;
        if !(span > 0.0 && fspan > 0.0 && tile.col_dt > 0.0) {
            return None;
        }
        // Time: the tile's visible range (clipped to the file) ∩ the view.
        let (tts, tte) = tile.time_range();
        let ts = tts.max(self.t0);
        let te = tte.min(self.t1);
        // Frequency: the chunk's bins ∩ the view.
        let fs = (tile.f0 + (chunk_bin0 as f64 - 0.5) * tile.df).max(self.f_lo);
        let fe = (tile.f0 + ((chunk_bin0 + chunk_bins) as f64 - 0.5) * tile.df).min(self.f_hi);
        if !(te > ts && fe > fs) {
            return None;
        }
        let to_u = |t: f64| tile.time_to_col(t);
        let to_v = |f: f64| tile.freq_to_bin(f) + 0.5 - chunk_bin0 as f64;
        let to_x = |t: f64| -1.0 + 2.0 * (t - self.t0) / span;
        let to_y = |f: f64| -1.0 + 2.0 * (f - self.f_lo) / fspan;
        let (u0, u1) = (to_u(ts), to_u(te));
        let (v0, v1) = (to_v(fs), to_v(fe));
        let w_px = (te - ts) / span * f64::from(self.size_px[0]);
        let h_px = (fe - fs) / fspan * f64::from(self.size_px[1]);
        Some(Instance {
            rect: [
                to_x(ts) as f32,
                to_x(te) as f32,
                to_y(fs) as f32,
                to_y(fe) as f32,
            ],
            uv: [u0 as f32, u1 as f32, v0 as f32, v1 as f32],
            foot: [
                ((u1 - u0) / w_px.max(1e-6)) as f32,
                ((v1 - v0).abs() / h_px.max(1e-6)) as f32,
                tile.cols as f32,
                chunk_bins as f32,
            ],
            map: [
                self.map.top_db,
                self.map.range_db,
                if self.map.alc { 1.0 } else { 0.0 },
                self.palette.index() as f32,
            ],
            scale: [
                self.scale_k,
                if self.interp { 1.0 } else { 0.0 },
                apron_of(tile) as f32,
                0.0,
            ],
        })
    }
}

/// Apron columns of `tile` uploaded on each side (0 if its apron data is incomplete).
fn apron_of(tile: &Tile) -> usize {
    if tile.apron_data.len() == 2 * tile.apron * tile.bins
        && tile.apron_peaks.len() == 2 * tile.apron
    {
        tile.apron
    } else {
        0
    }
}

impl CallbackTrait for SonogramCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(r) = resources.get_mut::<SonogramRenderer>() else {
            return Vec::new();
        };
        // LRU clock = egui frame number, shared by all views painted in the same frame, so a
        // view never evicts tiles another view uses in this frame.
        r.clock = r.clock.max(self.frame);
        let clock = r.clock;
        let mut instances = Vec::new();
        let mut draws = Vec::new();
        for tile in &self.tiles {
            let key = (self.model_id, tile.key);
            if !r.tiles.contains_key(&key) {
                let g = r.upload(device, queue, tile);
                r.gpu_bytes += g.bytes;
                r.tiles.insert(key, g);
            }
            let g = r.tiles.get_mut(&key).expect("just inserted");
            g.last_used = clock;
            for (ci, c) in g.chunks.iter().enumerate() {
                if let Some(inst) = self.instance(tile, c.bin0, c.bins) {
                    instances.push(inst);
                    draws.push((key, ci));
                }
            }
        }
        r.evict(clock);

        let needed = instances.len().max(1);
        let realloc = r
            .views
            .get(&self.model_id)
            .is_none_or(|v| v.capacity < needed);
        if realloc {
            let capacity = needed.next_power_of_two().max(16);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sonogram_instances"),
                size: (capacity * std::mem::size_of::<Instance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            r.views.insert(
                self.model_id,
                ViewDraw {
                    buffer,
                    capacity,
                    draws: Vec::new(),
                },
            );
        }
        let v = r.views.get_mut(&self.model_id).expect("view exists");
        if !instances.is_empty() {
            queue.write_buffer(&v.buffer, 0, bytemuck::cast_slice(&instances));
        }
        v.draws = draws;
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &CallbackResources,
    ) {
        let Some(r) = resources.get::<SonogramRenderer>() else {
            return;
        };
        let Some(v) = r.views.get(&self.model_id) else {
            return;
        };
        if v.draws.is_empty() {
            return;
        }
        pass.set_pipeline(&r.pipeline);
        pass.set_vertex_buffer(0, v.buffer.slice(..));
        for (i, (key, ci)) in v.draws.iter().enumerate() {
            let Some(chunk) = r.tiles.get(key).and_then(|t| t.chunks.get(*ci)) else {
                continue;
            };
            pass.set_bind_group(0, &chunk.bind_group, &[]);
            pass.draw(0..6, i as u32..i as u32 + 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tile() -> Tile {
        Tile {
            key: TileKey {
                generation: 0,
                level: 0,
                blevel: 0,
                index: 0,
                band: 0,
                variant: 0,
            },
            first_col: 0,
            pool: 1,
            cols: 100,
            bins: 513,
            bin_pool: 1,
            bin0: 0,
            t_start: 0.0,
            t_end: 10.0,
            col_dt: 0.1,
            f0: 0.0,
            df: 10.0,
            data: Vec::new(),
            peaks: Vec::new(),
            apron: 0,
            apron_data: Vec::new(),
            apron_peaks: Vec::new(),
        }
    }

    fn cb() -> SonogramCallback {
        SonogramCallback {
            model_id: 1,
            tiles: Vec::new(),
            t0: 5.0,
            t1: 15.0,
            f_lo: 0.0,
            f_hi: 5120.0,
            size_px: [1000.0, 500.0],
            map: LevelMap::default(),
            palette: Palette::Viridis,
            scale_k: 6000.0,
            interp: true,
            frame: 1,
        }
    }

    #[test]
    fn instance_geometry_is_clipped_to_view() {
        let i = cb().instance(&tile(), 0, 513).unwrap();
        // Visible part 5..10 s → left half of the plot, columns 50..100.
        assert_eq!(i.rect, [-1.0, 0.0, -1.0, 1.0]);
        assert_eq!(&i.uv[..2], &[50.0, 100.0]);
        // 0 Hz is the centre of bin 0 → v = 0.5; 5120 Hz → 512.5.
        assert_eq!(&i.uv[2..], &[0.5, 512.5]);
        assert!((i.foot[0] - 0.1).abs() < 1e-6); // 50 columns on 500 px
        assert!((i.foot[1] - 1.024).abs() < 1e-6);
        assert_eq!(i.map[3], 2.0);
        assert_eq!(i.scale, [6000.0, 1.0, 0.0, 0.0]);
        // A tile with an apron passes its width to the shader.
        let mut t = tile();
        t.apron = 2;
        t.apron_data = vec![0.0; 4 * t.bins];
        t.apron_peaks = vec![0.0; 4];
        assert_eq!(cb().instance(&t, 0, 513).unwrap().scale[2], 2.0);
        // Tile outside the view: no instance.
        let mut c = cb();
        c.t0 = 20.0;
        c.t1 = 30.0;
        assert!(c.instance(&tile(), 0, 513).is_none());
        // Second frequency chunk starts at bin 256 (lower edge 2555 Hz): the quad starts there.
        let i = cb().instance(&tile(), 256, 257).unwrap();
        assert_eq!(i.uv[2], 0.0);
        assert!((i.rect[2] - (-1.0 + 2.0 * 2555.0 / 5120.0)).abs() < 1e-6);
        // A tile ending before the view end (end of file) is clipped there; the column mapping
        // stays uniform.
        let mut t = tile();
        t.t_end = 7.25;
        let i = cb().instance(&t, 0, 513).unwrap();
        assert_eq!(&i.uv[..2], &[50.0, 72.5]);
        // Negative mapping origin (Shear > SizeFFT) is clipped at t = 0.
        let mut t = tile();
        t.t_start = -0.5;
        let mut c = cb();
        c.t0 = -1.0;
        let i = c.instance(&t, 0, 513).unwrap();
        assert_eq!(i.uv[0], 5.0);
    }
}

#[cfg(test)]
mod shader_tests {
    #[test]
    fn wgsl_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(include_str!("sonogram.wgsl"))
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(include_str!("sonogram.wgsl"))));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("valid shader");
    }
}
