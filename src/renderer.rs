//! GPU instanced 2D world renderer built directly on Macroquad's underlying
//! `miniquad::RenderingBackend` (`VertexStep::PerInstance`).
//!
//! Draw-call budget per frame:
//! - Draw call 1: Static city grid / land parcels (uploaded only on map changes)
//! - Draw call 2: Static road geometry, lane markings, stop bars & intersection markings
//! - Draw call 3: Dynamic traffic signal lenses, hover ring & all active vehicles
//!
//! Total world rendering stays at <= 3 GPU instanced draw calls regardless of
//! whether 100 or 10,000+ vehicles are active.

use macroquad::camera::{Camera, Camera2D};
use macroquad::math::{Rect, Vec2};
use macroquad::miniquad::{
    self, Backend, BlendFactor, BlendState, BlendValue, BufferId, BufferLayout, BufferSource,
    BufferType, BufferUsage, Equation, PassAction, Pipeline, PipelineParams, RenderingBackend,
    ShaderMeta, ShaderSource, UniformBlockLayout, UniformDesc, UniformType, UniformsSource,
    VertexAttribute, VertexFormat, VertexStep,
};
use macroquad::window::{screen_height, screen_width};

use crate::logistics::{BayActivity, FacilityId, FacilityKind, LogisticsWorld};
use crate::road_graph::{
    point_segment_dist_sq, DeterministicRng, IntersectionNode, LightPhase, NodeId, RoadGraph,
    RoadId, SignalAxis, TrafficRule,
};
use crate::vehicle::TrafficSimulation;

/// Shape selector encoded into `QuadInstance::rot_shape[2]`.
const SHAPE_RECT: f32 = 0.0;
const SHAPE_TILE: f32 = 1.0;
const SHAPE_DISC: f32 = 2.0;
const SHAPE_VEHICLE: f32 = 3.0;

/// Per-vertex quad mesh layout (Buffer 0, `VertexStep::PerVertex`).
#[repr(C)]
#[derive(Clone, Copy)]
struct QuadVertex {
    pos: [f32; 2],
    uv: [f32; 2],
}

/// Per-instance data layout (Buffer 1, `VertexStep::PerInstance`, 48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QuadInstance {
    /// `[center_x, center_y, width_along_heading, height_across_heading]`
    pub pos_size: [f32; 4],
    /// `[cos_heading, sin_heading, shape_kind, aux_param]`
    pub rot_shape: [f32; 4],
    /// Primary RGBA color `[r, g, b, a]` in linear 0..1 space.
    pub color: [f32; 4],
}

impl QuadInstance {
    #[inline]
    pub fn rect(center: Vec2, size: Vec2, heading: Vec2, color: [f32; 4]) -> Self {
        Self {
            pos_size: [center.x, center.y, size.x, size.y],
            rot_shape: [heading.x, heading.y, SHAPE_RECT, 0.0],
            color,
        }
    }

    #[inline]
    pub fn tile(center: Vec2, size: Vec2, color: [f32; 4], border_emphasis: f32) -> Self {
        Self {
            pos_size: [center.x, center.y, size.x, size.y],
            rot_shape: [1.0, 0.0, SHAPE_TILE, border_emphasis],
            color,
        }
    }

    #[inline]
    pub fn rotated_tile(
        center: Vec2,
        size: Vec2,
        heading: Vec2,
        color: [f32; 4],
        border_emphasis: f32,
    ) -> Self {
        Self {
            pos_size: [center.x, center.y, size.x, size.y],
            rot_shape: [heading.x, heading.y, SHAPE_TILE, border_emphasis],
            color,
        }
    }

    #[inline]
    pub fn disc(center: Vec2, diameter: f32, color: [f32; 4], ring_mode: f32) -> Self {
        Self {
            pos_size: [center.x, center.y, diameter, diameter],
            rot_shape: [1.0, 0.0, SHAPE_DISC, ring_mode],
            color,
        }
    }

    #[inline]
    pub fn flat_disc(center: Vec2, diameter: f32, color: [f32; 4]) -> Self {
        Self::disc(center, diameter, color, -1.0)
    }

    #[inline]
    pub fn soft_disc(center: Vec2, diameter: f32, color: [f32; 4]) -> Self {
        Self::disc(center, diameter, color, -2.0)
    }

    #[inline]
    pub fn vehicle(
        center: Vec2,
        length: f32,
        width: f32,
        heading: Vec2,
        color: [f32; 4],
        brake_intensity: f32,
    ) -> Self {
        Self {
            pos_size: [center.x, center.y, length, width],
            rot_shape: [heading.x, heading.y, SHAPE_VEHICLE, brake_intensity],
            color,
        }
    }
}

/// Telemetry reported after each rendered frame for the HUD.
#[derive(Clone, Copy, Debug, Default)]
pub struct RenderStats {
    pub world_draw_calls: u32,
    pub grid_instances: usize,
    pub road_instances: usize,
    pub dynamic_instances: usize,
    pub gpu_instancing_supported: bool,
}

/// Growable GPU vertex buffer storing per-instance [`QuadInstance`] records.
struct InstanceLayer {
    buffer: BufferId,
    capacity: usize,
    count: usize,
    cpu_staging: Vec<QuadInstance>,
}

impl InstanceLayer {
    fn new(ctx: &mut dyn RenderingBackend, initial_capacity: usize, usage: BufferUsage) -> Self {
        let cap = initial_capacity.max(16);
        let buffer = ctx.new_buffer(
            BufferType::VertexBuffer,
            usage,
            BufferSource::empty::<QuadInstance>(cap),
        );
        Self {
            buffer,
            capacity: cap,
            count: 0,
            cpu_staging: Vec::with_capacity(cap),
        }
    }

    fn upload(&mut self, ctx: &mut dyn RenderingBackend, usage: BufferUsage) {
        self.count = self.cpu_staging.len();
        if self.count == 0 {
            return;
        }
        if self.count > self.capacity {
            ctx.delete_buffer(self.buffer);
            self.capacity = self.count.next_power_of_two().max(64);
            self.buffer = ctx.new_buffer(
                BufferType::VertexBuffer,
                usage,
                BufferSource::empty::<QuadInstance>(self.capacity),
            );
        }
        ctx.buffer_update(self.buffer, BufferSource::slice(&self.cpu_staging));
    }
}

/// GPU-instanced renderer for Incremental Traffic's grid, road graph, signals, and fleet.
pub struct InstancedWorldRenderer {
    pipeline: Pipeline,
    quad_vb: BufferId,
    quad_ib: BufferId,
    grid_layer: InstanceLayer,
    road_layer: InstanceLayer,
    dynamic_layer: InstanceLayer,
    cached_revision: u64,
    instancing_supported: bool,
    pub last_stats: RenderStats,
}

impl InstancedWorldRenderer {
    /// Creates GPU shaders, immutable unit quad mesh, and preallocated instance buffers.
    pub fn new(ctx: &mut dyn RenderingBackend) -> Self {
        let info = ctx.info();
        let instancing_supported = info.features.instancing;

        let shader_source = match info.backend {
            Backend::OpenGl => ShaderSource::Glsl {
                vertex: shader::VERTEX,
                fragment: shader::FRAGMENT,
            },
            Backend::Metal => ShaderSource::Msl {
                program: shader::METAL,
            },
        };
        let shader = ctx
            .new_shader(shader_source, shader::meta())
            .expect("Failed to compile instanced world shader");

        let pipeline = ctx.new_pipeline(
            &[
                BufferLayout {
                    stride: std::mem::size_of::<QuadVertex>() as i32,
                    step_func: VertexStep::PerVertex,
                    step_rate: 1,
                },
                BufferLayout {
                    stride: std::mem::size_of::<QuadInstance>() as i32,
                    step_func: VertexStep::PerInstance,
                    step_rate: 1,
                },
            ],
            &[
                VertexAttribute::with_buffer("a_pos", VertexFormat::Float2, 0),
                VertexAttribute::with_buffer("a_uv", VertexFormat::Float2, 0),
                VertexAttribute::with_buffer("i_pos_size", VertexFormat::Float4, 1),
                VertexAttribute::with_buffer("i_rot_shape", VertexFormat::Float4, 1),
                VertexAttribute::with_buffer("i_color", VertexFormat::Float4, 1),
            ],
            shader,
            PipelineParams {
                color_blend: Some(BlendState::new(
                    Equation::Add,
                    BlendFactor::Value(BlendValue::SourceAlpha),
                    BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
                )),
                // Preserve opaque WebGL canvas alpha so transparent edges never bleed HTML background.
                alpha_blend: Some(BlendState::new(
                    Equation::Add,
                    BlendFactor::Zero,
                    BlendFactor::One,
                )),
                ..Default::default()
            },
        );

        let vertices: [QuadVertex; 4] = [
            QuadVertex {
                pos: [-0.5, -0.5],
                uv: [0.0, 0.0],
            },
            QuadVertex {
                pos: [0.5, -0.5],
                uv: [1.0, 0.0],
            },
            QuadVertex {
                pos: [0.5, 0.5],
                uv: [1.0, 1.0],
            },
            QuadVertex {
                pos: [-0.5, 0.5],
                uv: [0.0, 1.0],
            },
        ];
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];

        let quad_vb = ctx.new_buffer(
            BufferType::VertexBuffer,
            BufferUsage::Immutable,
            BufferSource::slice(&vertices),
        );
        let quad_ib = ctx.new_buffer(
            BufferType::IndexBuffer,
            BufferUsage::Immutable,
            BufferSource::slice(&indices),
        );

        Self {
            pipeline,
            quad_vb,
            quad_ib,
            grid_layer: InstanceLayer::new(ctx, 256, BufferUsage::Dynamic),
            road_layer: InstanceLayer::new(ctx, 2048, BufferUsage::Dynamic),
            dynamic_layer: InstanceLayer::new(ctx, 512, BufferUsage::Stream),
            cached_revision: 0,
            instancing_supported,
            last_stats: RenderStats {
                gpu_instancing_supported: instancing_supported,
                ..Default::default()
            },
        }
    }

    /// Forces static ground and road GPU buffers to rebuild on the next render pass.
    pub fn invalidate_static_cache(&mut self) {
        self.cached_revision = 0;
    }

    /// Rebuilds static grid/road GPU buffers if the graph changed, updates dynamic vehicle,
    /// logistics, and signal instances, and submits <= 3 GPU instanced draw calls.
    pub fn render(
        &mut self,
        ctx: &mut dyn RenderingBackend,
        camera: &Camera2D,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        sim: &TrafficSimulation,
        hovered_node: Option<NodeId>,
        highlighted_facility: Option<FacilityId>,
    ) {
        self.render_in_viewport(
            ctx,
            camera,
            graph,
            logistics,
            sim,
            hovered_node,
            highlighted_facility,
            None,
        );
    }

    /// Renders the instanced world into either the full screen (`viewport_rect == None`)
    /// or clipped inside a logical screen-space `Rect` (used by the New Game map preview).
    #[allow(clippy::too_many_arguments)]
    pub fn render_in_viewport(
        &mut self,
        ctx: &mut dyn RenderingBackend,
        camera: &Camera2D,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        sim: &TrafficSimulation,
        hovered_node: Option<NodeId>,
        highlighted_facility: Option<FacilityId>,
        viewport_rect: Option<Rect>,
    ) {
        if self.cached_revision != graph.geometry_revision {
            self.rebuild_static_layers(ctx, graph, logistics);
            self.cached_revision = graph.geometry_revision;
        }

        self.rebuild_dynamic_layer(ctx, graph, logistics, sim, hovered_node, highlighted_facility);

        let uniforms = shader::Uniforms {
            view_proj: camera.matrix().to_cols_array(),
        };

        let mut draw_calls = 0u32;

        ctx.begin_default_pass(PassAction::Nothing);
        ctx.apply_pipeline(&self.pipeline);

        let mut scissor_empty = false;
        if let Some(rect) = viewport_rect {
            let (screen_w_px, screen_h_px) = miniquad::window::screen_size();
            let logical_w = screen_width().max(1.0);
            let logical_h = screen_height().max(1.0);
            let (vp, sc) = compute_viewport_and_scissor_px(
                rect,
                logical_w,
                logical_h,
                screen_w_px,
                screen_h_px,
            );
            ctx.apply_viewport(vp.0, vp.1, vp.2, vp.3);
            ctx.apply_scissor_rect(sc.0, sc.1, sc.2, sc.3);
            scissor_empty = sc.2 <= 0 || sc.3 <= 0;
        }

        ctx.apply_uniforms(UniformsSource::table(&uniforms));

        if !scissor_empty {
            if self.grid_layer.count > 0 {
                ctx.apply_bindings_from_slice(
                    &[self.quad_vb, self.grid_layer.buffer],
                    self.quad_ib,
                    &[],
                );
                ctx.draw(0, 6, self.grid_layer.count as i32);
                draw_calls += 1;
            }

            if self.road_layer.count > 0 {
                ctx.apply_bindings_from_slice(
                    &[self.quad_vb, self.road_layer.buffer],
                    self.quad_ib,
                    &[],
                );
                ctx.draw(0, 6, self.road_layer.count as i32);
                draw_calls += 1;
            }

            if self.dynamic_layer.count > 0 {
                ctx.apply_bindings_from_slice(
                    &[self.quad_vb, self.dynamic_layer.buffer],
                    self.quad_ib,
                    &[],
                );
                ctx.draw(0, 6, self.dynamic_layer.count as i32);
                draw_calls += 1;
            }
        }

        ctx.end_render_pass();

        self.last_stats = RenderStats {
            world_draw_calls: draw_calls,
            grid_instances: self.grid_layer.count,
            road_instances: self.road_layer.count,
            dynamic_instances: self.dynamic_layer.count,
            gpu_instancing_supported: self.instancing_supported,
        };
    }

    /// Populates static ground layer (organic road-aligned parcels for procedural maps or grid
    /// blocks for fixed grids), Farm/Market pads & bays, and static road geometry.
    fn rebuild_static_layers(
        &mut self,
        ctx: &mut dyn RenderingBackend,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
    ) {
        self.grid_layer.cpu_staging.clear();
        self.road_layer.cpu_staging.clear();

        // --- Layer 1: Ground backdrop / zoning parcels ---
        if graph.is_procedural {
            Self::populate_organic_ground(&mut self.grid_layer.cpu_staging, graph, logistics);
        } else {
            let spacing = graph.block_spacing;
            let origin_x = -0.5 * (graph.grid_cols - 1) as f32 * spacing;
            let origin_y = -0.5 * (graph.grid_rows - 1) as f32 * spacing;

            let min_c = -1isize;
            let max_c = graph.grid_cols as isize;
            let min_r = -1isize;
            let max_r = graph.grid_rows as isize;

            for r in min_r..max_r {
                for c in min_c..max_c {
                    let cx = origin_x + (c as f32 + 0.5) * spacing;
                    let cy = origin_y + (r as f32 + 0.5) * spacing;
                    let inside_active_grid = c >= 0
                        && c < (graph.grid_cols as isize - 1)
                        && r >= 0
                        && r < (graph.grid_rows as isize - 1);

                    if inside_active_grid {
                        if logistics.is_facility_block(graph, c, r) {
                            continue;
                        }
                        let block_size = spacing - 22.0;
                        self.grid_layer.cpu_staging.push(QuadInstance::tile(
                            Vec2::new(cx, cy),
                            Vec2::splat(block_size),
                            [0.118, 0.155, 0.210, 1.0],
                            0.45,
                        ));
                        let sub_offset = block_size * 0.24;
                        let sub_size = block_size * 0.40;
                        for &(ox, oy) in &[
                            (-sub_offset, -sub_offset),
                            (sub_offset, -sub_offset),
                            (-sub_offset, sub_offset),
                            (sub_offset, sub_offset),
                        ] {
                            self.grid_layer.cpu_staging.push(QuadInstance::tile(
                                Vec2::new(cx + ox, cy + oy),
                                Vec2::splat(sub_size),
                                [0.140, 0.184, 0.248, 1.0],
                                0.25,
                            ));
                        }
                    } else {
                        self.grid_layer.cpu_staging.push(QuadInstance::tile(
                            Vec2::new(cx, cy),
                            Vec2::splat(spacing - 10.0),
                            [0.088, 0.112, 0.152, 0.92],
                            0.22,
                        ));
                    }
                }
            }
        }

        // Static Farm/Market pads, storage yards, driveways, and truck bay stalls.
        for facility in &logistics.facilities {
            let center = facility.block_center;
            let size = facility.block_size;
            let host_pos = graph.nodes[facility.host_node].position;

            match facility.kind {
                FacilityKind::Source => {
                    self.grid_layer.cpu_staging.push(QuadInstance::tile(
                        center,
                        Vec2::splat(size),
                        [0.082, 0.210, 0.160, 1.0],
                        0.95,
                    ));
                    self.grid_layer.cpu_staging.push(QuadInstance::tile(
                        center + Vec2::new(-17.5, 9.0),
                        Vec2::new(29.0, 42.0),
                        [0.105, 0.275, 0.205, 1.0],
                        0.55,
                    ));
                    self.grid_layer.cpu_staging.push(QuadInstance::tile(
                        center + Vec2::new(16.0, 9.0),
                        Vec2::new(32.0, 42.0),
                        [0.070, 0.140, 0.120, 1.0],
                        0.50,
                    ));
                    self.grid_layer.cpu_staging.push(QuadInstance::tile(
                        center + Vec2::new(0.0, -size * 0.5 + 8.5),
                        Vec2::new(size - 6.0, 15.0),
                        [0.125, 0.155, 0.188, 1.0],
                        0.30,
                    ));
                    let apron_x = host_pos
                        .x
                        .clamp(center.x - size * 0.42, center.x + size * 0.42);
                    let apron_y = (center.y - size * 0.42)
                        .clamp(center.y - size * 0.42, center.y + size * 0.42);
                    let anchor = Vec2::new(
                        apron_x,
                        if host_pos.y <= center.y {
                            apron_y
                        } else {
                            center.y + size * 0.42
                        },
                    );
                    let mid = (host_pos + anchor) * 0.5;
                    let delta = anchor - host_pos;
                    let len = delta.length().max(0.1);
                    self.grid_layer.cpu_staging.push(QuadInstance::rect(
                        mid,
                        Vec2::new(len, 7.0),
                        delta / len,
                        [0.155, 0.195, 0.235, 1.0],
                    ));
                }
                FacilityKind::Destination => {
                    // Warm amber-burgundy Market depot pad (accepts circles directly; no storage yard)
                    self.grid_layer.cpu_staging.push(QuadInstance::tile(
                        center,
                        Vec2::splat(size),
                        [0.215, 0.132, 0.156, 1.0],
                        0.95,
                    ));
                    // Open commercial receiving plaza centered above the unloading bays
                    self.grid_layer.cpu_staging.push(QuadInstance::tile(
                        center + Vec2::new(0.0, -9.0),
                        Vec2::new(size - 10.0, 42.0),
                        [0.265, 0.162, 0.178, 1.0],
                        0.55,
                    ));
                    // South unloading-bay asphalt apron
                    self.grid_layer.cpu_staging.push(QuadInstance::tile(
                        center + Vec2::new(0.0, size * 0.5 - 8.5),
                        Vec2::new(size - 6.0, 15.0),
                        [0.135, 0.152, 0.188, 1.0],
                        0.30,
                    ));
                    let apron_x = host_pos
                        .x
                        .clamp(center.x - size * 0.42, center.x + size * 0.42);
                    let anchor = Vec2::new(
                        apron_x,
                        if host_pos.y >= center.y {
                            center.y + size * 0.42
                        } else {
                            center.y - size * 0.42
                        },
                    );
                    let mid = (host_pos + anchor) * 0.5;
                    let delta = anchor - host_pos;
                    let len = delta.length().max(0.1);
                    self.grid_layer.cpu_staging.push(QuadInstance::rect(
                        mid,
                        Vec2::new(len, 7.0),
                        delta / len,
                        [0.165, 0.190, 0.235, 1.0],
                    ));
                }
            }

            let stall_stripe = match facility.kind {
                FacilityKind::Source => [0.22, 0.72, 0.48, 0.72],
                FacilityKind::Destination => [0.92, 0.68, 0.24, 0.72],
            };
            for bay in &facility.bays {
                self.grid_layer.cpu_staging.push(QuadInstance::rect(
                    bay.world_pos,
                    Vec2::new(9.2, 4.6),
                    bay.heading,
                    stall_stripe,
                ));
                self.grid_layer.cpu_staging.push(QuadInstance::rect(
                    bay.world_pos,
                    Vec2::new(8.4, 3.8),
                    bay.heading,
                    [0.095, 0.118, 0.150, 1.0],
                ));
            }
        }

        // --- Layer 2: Road shoulders, asphalt carriageways, intersections, markings ---
        let curb_color = [0.22, 0.27, 0.34, 1.0];
        let asphalt_color = [0.165, 0.192, 0.238, 1.0];
        let junction_asphalt_color = [0.175, 0.205, 0.255, 1.0];
        let centerline_color = [0.85, 0.67, 0.22, 0.95];
        let lane_dash_color = [0.56, 0.63, 0.72, 0.68];
        let stop_bar_color = [0.88, 0.91, 0.96, 0.90];

        // 2a. Road outer curbs first, followed by intersection curb aprons.
        for edge in &graph.edges {
            let start_r = graph.nodes[edge.start_node].radius;
            let end_r = graph.nodes[edge.end_node].radius;
            let road_w = edge.total_width();
            let curb_offset = road_w + 0.85;
            let seg_start = (start_r * 0.35).max(0.0);
            let seg_end = (edge.length() - end_r * 0.35).min(edge.length());
            let span = (seg_end - seg_start).max(1.0);
            let segments = ((span / 4.2).ceil() as usize).clamp(4, 48);
            let seg_len = span / segments as f32;

            let mut prev = edge.spline.sample_at_distance(seg_start);
            for s in 1..=segments {
                let d1 = seg_start + s as f32 * seg_len;
                let next = edge.spline.sample_at_distance(d1);
                let c0 = prev.position + prev.right * curb_offset;
                let c1 = next.position + next.right * curb_offset;
                let delta = c1 - c0;
                let len = delta.length();
                if len > 0.01 {
                    self.road_layer.cpu_staging.push(QuadInstance::rect(
                        (c0 + c1) * 0.5,
                        Vec2::new(len + 1.25, 1.75),
                        delta / len,
                        curb_color,
                    ));
                }
                prev = next;
            }
        }

        for node in &graph.nodes {
            if graph.is_procedural || matches!(node.rule, TrafficRule::Roundabout { .. }) {
                self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                    node.position,
                    node.radius * 2.0 + 3.4,
                    curb_color,
                ));
            } else {
                let box_size = node.radius * 2.0 + 0.6;
                self.road_layer.cpu_staging.push(QuadInstance::tile(
                    node.position,
                    Vec2::splat(box_size + 2.8),
                    curb_color,
                    0.0,
                ));
            }
        }

        // 2b. Paved lane asphalt strips over curbs, then intersection decks on top.
        for edge in &graph.edges {
            let start_r = graph.nodes[edge.start_node].radius;
            let end_r = graph.nodes[edge.end_node].radius;
            let road_w = edge.total_width();
            let center_offset = road_w * 0.5;
            let seg_start = (start_r * 0.35).max(0.0);
            let seg_end = (edge.length() - end_r * 0.35).min(edge.length());
            let span = (seg_end - seg_start).max(1.0);
            let segments = ((span / 4.2).ceil() as usize).clamp(4, 48);
            let seg_len = span / segments as f32;

            let mut prev = edge.spline.sample_at_distance(seg_start);
            for s in 1..=segments {
                let d1 = seg_start + s as f32 * seg_len;
                let next = edge.spline.sample_at_distance(d1);
                let a0 = prev.position + prev.right * center_offset;
                let a1 = next.position + next.right * center_offset;
                let delta = a1 - a0;
                let len = delta.length();
                if len > 0.01 {
                    self.road_layer.cpu_staging.push(QuadInstance::rect(
                        (a0 + a1) * 0.5,
                        Vec2::new(len + 1.5, road_w + 0.4),
                        delta / len,
                        asphalt_color,
                    ));
                }
                prev = next;
            }
        }

        for node in &graph.nodes {
            if graph.is_procedural {
                self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                    node.position,
                    node.radius * 2.0 + 0.8,
                    asphalt_color,
                ));
            } else if matches!(node.rule, TrafficRule::Roundabout { .. }) {
                self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                    node.position,
                    node.radius * 2.0 + 0.6,
                    junction_asphalt_color,
                ));
            } else {
                let box_size = node.radius * 2.0 + 0.6;
                self.road_layer.cpu_staging.push(QuadInstance::tile(
                    node.position,
                    Vec2::splat(box_size),
                    junction_asphalt_color,
                    0.0,
                ));
            }
        }

        // 2c. Curved double yellow centerlines, dashed lane dividers, and white stop bars.
        for edge in &graph.edges {
            let start_r = graph.nodes[edge.start_node].radius;
            let end_r = graph.nodes[edge.end_node].radius;
            let mark_start = start_r + 1.0;
            let mark_end = (edge.stop_line_distance(end_r) - 1.2).max(mark_start);
            let mark_span = mark_end - mark_start;

            if mark_span > 2.0 {
                // Subdivided yellow offset line on each directed edge forms a smooth double yellow centerline.
                let line_segs = ((mark_span / 4.5).ceil() as usize).clamp(1, 44);
                let line_step = mark_span / line_segs as f32;
                let mut prev = edge.spline.sample_at_distance(mark_start);
                for s in 1..=line_segs {
                    let next = edge
                        .spline
                        .sample_at_distance(mark_start + s as f32 * line_step);
                    let p0 = prev.position + prev.right * 0.28;
                    let p1 = next.position + next.right * 0.28;
                    let delta = p1 - p0;
                    let len = delta.length();
                    if len > 0.01 {
                        self.road_layer.cpu_staging.push(QuadInstance::rect(
                            (p0 + p1) * 0.5,
                            Vec2::new(len + 0.35, 0.24),
                            delta / len,
                            centerline_color,
                        ));
                    }
                    prev = next;
                }

                // Dashed lane separators between multi-lane travel lanes.
                if edge.lanes.len() > 1 {
                    let dash_len = 3.2f32;
                    let dash_gap = 4.6f32;
                    let period = dash_len + dash_gap;
                    for lane_div in 1..edge.lanes.len() {
                        let div_offset = lane_div as f32 * graph.lane_width;
                        let mut d = mark_start + 1.5;
                        while d + dash_len <= mark_end {
                            let s0 = edge.spline.sample_at_distance(d);
                            let s1 = edge.spline.sample_at_distance(d + dash_len);
                            let p0 = s0.position + s0.right * div_offset;
                            let p1 = s1.position + s1.right * div_offset;
                            let delta = p1 - p0;
                            let len = delta.length();
                            if len > 0.01 {
                                self.road_layer.cpu_staging.push(QuadInstance::rect(
                                    (p0 + p1) * 0.5,
                                    Vec2::new(len, 0.22),
                                    delta / len,
                                    lane_dash_color,
                                ));
                            }
                            d += period;
                        }
                    }
                }
            }

            // Crisp stop bar right at `stop_line_distance` for active intersections.
            let end_node = &graph.nodes[edge.end_node];
            let draw_stop_bar = !graph.is_procedural
                || end_node.incoming_roads.len() >= 3
                || !matches!(end_node.rule, TrafficRule::Yield);
            if draw_stop_bar {
                let stop_d = edge.stop_line_distance(end_r);
                let stop_sample = edge.spline.sample_at_distance(stop_d);
                let road_w = edge.total_width();
                let bar_center = stop_sample.position + stop_sample.right * (road_w * 0.5);
                self.road_layer.cpu_staging.push(QuadInstance::rect(
                    bar_center,
                    Vec2::new(0.75, road_w - 0.8),
                    stop_sample.tangent,
                    stop_bar_color,
                ));
            }
        }

        // 2d. Static intersection rule hardware (signal housings, stop markers, roundabout islands).
        for node in &graph.nodes {
            if let TrafficRule::Roundabout { inner_radius } = node.rule {
                let max_lanes = node
                    .incoming_roads
                    .iter()
                    .chain(node.outgoing_roads.iter())
                    .map(|&rid| graph.edges[rid].lanes.len())
                    .max()
                    .unwrap_or(1);
                if max_lanes > 1 {
                    let mid_r = 0.5 * ((inner_radius + 0.8 + 1.1) + (node.radius - 1.1));
                    let dash_count = 16usize;
                    for i in 0..dash_count {
                        let theta = (i as f32 / dash_count as f32) * std::f32::consts::TAU;
                        let radial = Vec2::new(theta.cos(), theta.sin());
                        let tangent = Vec2::new(theta.sin(), -theta.cos());
                        self.road_layer.cpu_staging.push(QuadInstance::rect(
                            node.position + radial * mid_r,
                            Vec2::new(1.8, 0.22),
                            tangent,
                            lane_dash_color,
                        ));
                    }
                }

                self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                    node.position,
                    inner_radius * 2.0 + 1.6,
                    [0.54, 0.60, 0.68, 1.0],
                ));
                self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                    node.position,
                    inner_radius * 2.0,
                    [0.19, 0.42, 0.34, 1.0],
                ));
                self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                    node.position,
                    inner_radius * 1.15,
                    [0.23, 0.49, 0.39, 1.0],
                ));
                continue;
            }

            if graph.is_procedural {
                match node.rule {
                    TrafficRule::Roundabout { .. } => unreachable!(),
                    TrafficRule::TrafficLight(_) => {
                        for &road_id in &node.incoming_roads {
                            let p = approach_marker_pos(graph, node, road_id);
                            self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                                p,
                                3.0,
                                [0.08, 0.10, 0.13, 1.0],
                            ));
                        }
                    }
                    TrafficRule::StopSign { .. } => {
                        for &road_id in &node.incoming_roads {
                            let p = approach_marker_pos(graph, node, road_id);
                            self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                                p,
                                2.8,
                                [0.84, 0.21, 0.22, 1.0],
                            ));
                            self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                                p,
                                1.05,
                                [0.95, 0.96, 0.98, 0.95],
                            ));
                        }
                    }
                    TrafficRule::Yield => {
                        if node.incoming_roads.len() >= 3 {
                            for &road_id in &node.incoming_roads {
                                let p = approach_marker_pos(graph, node, road_id);
                                self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                                    p,
                                    1.8,
                                    [0.86, 0.66, 0.22, 0.78],
                                ));
                            }
                        }
                    }
                }
            } else {
                let corner_offset = node.radius + 1.4;
                match node.rule {
                    TrafficRule::Roundabout { .. } => unreachable!(),
                    TrafficRule::TrafficLight(_) => {
                        for &(sx, sy) in &[(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                            let p = node.position + Vec2::new(sx * corner_offset, sy * corner_offset);
                            self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                                p,
                                3.1,
                                [0.08, 0.10, 0.13, 1.0],
                            ));
                        }
                    }
                    TrafficRule::StopSign { .. } => {
                        for &(sx, sy) in &[(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                            let p = node.position + Vec2::new(sx * corner_offset, sy * corner_offset);
                            self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                                p,
                                2.9,
                                [0.84, 0.21, 0.22, 1.0],
                            ));
                            self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                                p,
                                1.1,
                                [0.95, 0.96, 0.98, 0.95],
                            ));
                        }
                    }
                    TrafficRule::Yield => {
                        for &(sx, sy) in &[(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                            let p = node.position + Vec2::new(sx * corner_offset, sy * corner_offset);
                            self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                                p,
                                1.9,
                                [0.86, 0.66, 0.22, 0.78],
                            ));
                        }
                    }
                }
            }
        }

        self.grid_layer.upload(ctx, BufferUsage::Dynamic);
        self.road_layer.upload(ctx, BufferUsage::Dynamic);
    }

    /// Generates an organic, non-grid ground layer of soft terrain zones and road-aligned
    /// building/park parcels hugging the curved road corridors.
    fn populate_organic_ground(
        staging: &mut Vec<QuadInstance>,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
    ) {
        let mut rng = DeterministicRng::new(graph.seed ^ 0x517C_C1B7_2722_0A95);

        // 1. Soft organic district backdrop discs beneath intersections & road midpoints.
        for node in &graph.nodes {
            let jitter = Vec2::new(rng.range_f32(-14.0, 14.0), rng.range_f32(-14.0, 14.0));
            let diam = rng.range_f32(96.0, 140.0);
            staging.push(QuadInstance::soft_disc(
                node.position + jitter,
                diam,
                [0.095, 0.125, 0.172, 0.48],
            ));
        }

        // Pre-sample undirected road polylines for fast road-clearance checks.
        let mut road_polylines: Vec<(Vec<Vec2>, f32)> = Vec::new();
        for edge in &graph.edges {
            if edge.start_node < edge.end_node {
                let pts: Vec<Vec2> = (0..=12)
                    .map(|i| edge.spline.sample_at_t(i as f32 / 12.0).position)
                    .collect();
                road_polylines.push((pts, edge.total_width()));
            }
        }

        let is_point_clear_of_roads = |pt: Vec2, extra_margin: f32| -> bool {
            for node in &graph.nodes {
                let min_r = node.radius + extra_margin + 3.5;
                if pt.distance_squared(node.position) < min_r * min_r {
                    return false;
                }
            }
            for (pts, road_w) in &road_polylines {
                let min_r = *road_w + extra_margin;
                let min_r_sq = min_r * min_r;
                if pts
                    .windows(2)
                    .any(|seg| point_segment_dist_sq(pt, seg[0], seg[1]) < min_r_sq)
                {
                    return false;
                }
            }
            true
        };

        // Keep track of placed lots `(center, bounding_radius)` to avoid overlapping parcels.
        let mut placed_lots: Vec<(Vec2, f32)> = Vec::new();

        // 2. Place varied building & park parcels aligned cleanly along both sides of curved roads.
        for edge in &graph.edges {
            if edge.start_node >= edge.end_node {
                continue;
            }
            let start_r = graph.nodes[edge.start_node].radius;
            let end_r = graph.nodes[edge.end_node].radius;
            let road_w = edge.total_width();
            let d_start = start_r + 12.0;
            let d_end = edge.length() - end_r - 12.0;
            if d_end <= d_start + 8.0 {
                continue;
            }

            for &side in &[-1.0f32, 1.0f32] {
                let mut d = d_start + rng.range_f32(2.0, 10.0);
                while d < d_end {
                    let lot_w = rng.range_f32(11.0, 21.0);
                    let lot_d = rng.range_f32(10.0, 17.0);
                    let gap = rng.range_f32(3.8, 7.2);
                    let step = lot_w + rng.range_f32(6.0, 13.0);

                    if rng.next_f32() < 0.78 {
                        let sample = edge.spline.sample_at_distance(d);
                        let setback = road_w + 1.8 + gap + lot_d * 0.5;
                        let center = sample.position + sample.right * (side * setback);
                        let hw = lot_w * 0.5;
                        let hd = lot_d * 0.5;
                        let bound_r = (hw * hw + hd * hd).sqrt();

                        // Check center and all 4 corners against roads/nodes, facilities, and existing lots.
                        let corners = [
                            center,
                            center + sample.tangent * hw + sample.right * hd,
                            center + sample.tangent * hw - sample.right * hd,
                            center - sample.tangent * hw + sample.right * hd,
                            center - sample.tangent * hw - sample.right * hd,
                        ];
                        let clear_roads = corners.iter().all(|&c| is_point_clear_of_roads(c, 3.2));
                        let clear_facilities = !logistics.overlaps_pad(center, bound_r);
                        let clear_lots = placed_lots.iter().all(|&(lc, lr)| {
                            let min_sep = (bound_r + lr) * 0.84 + 2.0;
                            center.distance_squared(lc) >= min_sep * min_sep
                        });

                        if clear_roads && clear_facilities && clear_lots {
                            placed_lots.push((center, bound_r));
                            let roll = rng.next_f32();
                            let color = if roll < 0.58 {
                                [0.114, 0.148, 0.202, 0.96]
                            } else if roll < 0.84 {
                                [0.130, 0.170, 0.230, 0.96]
                            } else {
                                [0.104, 0.172, 0.168, 0.92]
                            };
                            staging.push(QuadInstance::rotated_tile(
                                center,
                                Vec2::new(lot_w, lot_d),
                                sample.tangent,
                                color,
                                0.35,
                            ));
                            if roll < 0.78 && lot_w > 13.0 && lot_d > 11.5 {
                                staging.push(QuadInstance::rotated_tile(
                                    center,
                                    Vec2::new(lot_w * 0.58, lot_d * 0.56),
                                    sample.tangent,
                                    [0.145, 0.188, 0.252, 0.96],
                                    0.20,
                                ));
                            }
                        }
                    }
                    d += step;
                }
            }
        }

        // 3. Scatter a few quiet interior/perimeter greenbelt plazas in open pockets.
        let (bmin, bmax) = graph.world_bounds();
        for _ in 0..40 {
            let cx = rng.range_f32(bmin.x + 28.0, bmax.x - 28.0);
            let cy = rng.range_f32(bmin.y + 28.0, bmax.y - 28.0);
            let center = Vec2::new(cx, cy);
            let diam = rng.range_f32(15.0, 26.0);
            let rad = diam * 0.5;
            if is_point_clear_of_roads(center, rad + 4.0)
                && !logistics.overlaps_pad(center, rad)
                && placed_lots
                    .iter()
                    .all(|&(lc, lr)| center.distance_squared(lc) >= (rad + lr + 3.0).powi(2))
            {
                placed_lots.push((center, rad));
                staging.push(QuadInstance::flat_disc(
                    center,
                    diam,
                    [0.098, 0.148, 0.155, 0.85],
                ));
                staging.push(QuadInstance::flat_disc(
                    center,
                    diam * 0.62,
                    [0.122, 0.186, 0.178, 0.90],
                ));
            }
        }
    }

    /// Rebuilds the single per-frame dynamic GPU instance buffer (hover highlight, live
    /// traffic signal lights, Farm/Market emblems & bay progress, and all vehicles).
    fn rebuild_dynamic_layer(
        &mut self,
        ctx: &mut dyn RenderingBackend,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        sim: &TrafficSimulation,
        hovered_node: Option<NodeId>,
        highlighted_facility: Option<FacilityId>,
    ) {
        self.dynamic_layer.cpu_staging.clear();

        // 1. Optional hover/selection highlight for a Source/Destination facility or road intersection.
        if let Some(fid) = highlighted_facility {
            if let Some(fac) = logistics.facilities.get(fid) {
                let hl_col = match fac.kind {
                    FacilityKind::Source => [0.30, 0.96, 0.58, 0.20],
                    FacilityKind::Destination => [0.98, 0.76, 0.24, 0.20],
                };
                let ring_col = match fac.kind {
                    FacilityKind::Source => [0.30, 0.96, 0.58, 0.88],
                    FacilityKind::Destination => [0.98, 0.76, 0.24, 0.88],
                };
                self.dynamic_layer.cpu_staging.push(QuadInstance::tile(
                    fac.block_center,
                    Vec2::splat(fac.block_size + 2.5),
                    hl_col,
                    1.0,
                ));
                let host = &graph.nodes[fac.host_node];
                self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                    host.position,
                    host.radius * 2.55,
                    ring_col,
                    1.0,
                ));
            }
        } else if let Some(node_id) = hovered_node {
            if let Some(node) = graph.nodes.get(node_id) {
                self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                    node.position,
                    node.radius * 2.55,
                    [0.36, 0.78, 0.98, 0.72],
                    1.0, // Ring mode in fragment shader
                ));
            }
        }

        // 2. Live traffic light bulbs for every signalized intersection.
        for node in &graph.nodes {
            if let TrafficRule::TrafficLight(light) = node.rule {
                if graph.is_procedural {
                    for &road_id in &node.incoming_roads {
                        let edge = &graph.edges[road_id];
                        let stop_d = edge.stop_line_distance(node.radius);
                        let stop_sample = edge.spline.sample_at_distance(stop_d);
                        let axis = node.axis_for_approach(stop_sample.tangent);
                        let color = phase_color(light.signal_for_axis(axis));
                        let p = approach_marker_pos(graph, node, road_id);
                        self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                            p,
                            2.05,
                            color,
                            0.0,
                        ));
                    }
                } else {
                    let ns_color = phase_color(light.signal_for_axis(SignalAxis::NorthSouth));
                    let ew_color = phase_color(light.signal_for_axis(SignalAxis::EastWest));
                    let offset = node.radius + 1.4;

                    let markers = [
                        (Vec2::new(offset, -offset), ns_color),
                        (Vec2::new(-offset, offset), ns_color),
                        (Vec2::new(-offset, -offset), ew_color),
                        (Vec2::new(offset, offset), ew_color),
                    ];

                    for (delta, color) in markers {
                        self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                            node.position + delta,
                            2.15,
                            color,
                            0.0,
                        ));
                    }
                }
            }
        }

        // 3. Live Farm & Market emblems, Farm inventory pips, and bay progress bars.
        for facility in &logistics.facilities {
            let center = facility.block_center;
            let pulse = facility.activity_pulse;

            match facility.kind {
                FacilityKind::Source => {
                    let emblem_pos = center + Vec2::new(-17.5, 9.0);
                    self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                        emblem_pos,
                        18.0 + pulse * 3.5,
                        [0.24, 0.92, 0.56, 0.35 + pulse * 0.45],
                        1.0,
                    ));
                    self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                        emblem_pos,
                        12.5,
                        [0.30, 0.96, 0.58, 0.96],
                        0.0,
                    ));

                    // Live Circle inventory pips (adapts cleanly across configured capacities 1..=96)
                    let slot_count = facility.max_inventory.max(facility.inventory).max(1);
                    let (cols, dx, dy, diam, start_x, start_y) = if slot_count <= 24 {
                        let cols = 4u32;
                        let dx = 6.4f32;
                        let dy = 6.2f32;
                        let diam = 4.2f32;
                        let used_cols = slot_count.min(cols);
                        let rows = slot_count.div_ceil(cols);
                        let start_x = 16.0 - 0.5 * (used_cols - 1) as f32 * dx;
                        let start_y = 9.0 - 0.5 * (rows - 1) as f32 * dy;
                        (cols, dx, dy, diam, start_x, start_y)
                    } else if slot_count <= 48 {
                        let cols = 6u32;
                        let dx = 4.6f32;
                        let dy = 4.7f32;
                        let diam = 3.2f32;
                        let rows = slot_count.div_ceil(cols);
                        let start_x = 16.0 - 0.5 * (cols - 1) as f32 * dx;
                        let start_y = 9.0 - 0.5 * (rows - 1) as f32 * dy;
                        (cols, dx, dy, diam, start_x, start_y)
                    } else {
                        let cols = ((slot_count as f32 * (26.0 / 36.0)).sqrt().ceil() as u32)
                            .clamp(7, 10);
                        let rows = slot_count.div_ceil(cols);
                        let dx = 25.0 / (cols - 1).max(1) as f32;
                        let dy = (35.0 / (rows - 1).max(1) as f32).min(dx * 1.15);
                        let diam = (dx.min(dy) * 0.72).clamp(1.6, 3.0);
                        let start_x = 16.0 - 0.5 * (cols - 1) as f32 * dx;
                        let start_y = 9.0 - 0.5 * (rows - 1) as f32 * dy;
                        (cols, dx, dy, diam, start_x, start_y)
                    };
                    let grid_origin = center + Vec2::new(start_x, start_y);
                    for i in 0..facility.inventory.min(96) {
                        let col = (i % cols) as f32;
                        let row = (i / cols) as f32;
                        let pip_pos = grid_origin + Vec2::new(col * dx, row * dy);
                        self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                            pip_pos,
                            diam,
                            [0.32, 0.98, 0.60, 0.98],
                            0.0,
                        ));
                    }
                }
                FacilityKind::Destination => {
                    // Market "Accepts Circle" emblem centered on the open plaza (no local storage)
                    let emblem_pos = center + Vec2::new(0.0, -9.0);
                    if pulse > 0.02 {
                        self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                            emblem_pos,
                            24.0 + pulse * 10.0,
                            [0.98, 0.80, 0.28, pulse * 0.60],
                            1.0,
                        ));
                    }
                    self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                        emblem_pos,
                        24.0,
                        [0.98, 0.74, 0.22, 0.96],
                        1.0,
                    ));
                    self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                        emblem_pos,
                        12.0,
                        [0.98, 0.82, 0.36, 0.30 + pulse * 0.60],
                        0.0,
                    ));
                }
            }

            let bar_offset_y = match facility.kind {
                FacilityKind::Source => 6.4,
                FacilityKind::Destination => -6.4,
            };
            for bay in &facility.bays {
                let bar_pos = bay.world_pos + Vec2::new(0.0, bar_offset_y);
                let bar_w = 8.4;
                self.dynamic_layer.cpu_staging.push(QuadInstance::rect(
                    bar_pos,
                    Vec2::new(bar_w, 1.5),
                    Vec2::X,
                    [0.08, 0.10, 0.14, 0.9],
                ));
                if bay.occupant.is_some() {
                    let fill_color = match bay.activity {
                        BayActivity::Loading => [0.28, 0.96, 0.58, 1.0],
                        BayActivity::Unloading => [0.98, 0.76, 0.22, 1.0],
                        BayActivity::WaitingEmpty => [0.42, 0.68, 1.0, 1.0],
                        BayActivity::ReadyToExit => [0.36, 0.94, 0.96, 1.0],
                        BayActivity::Empty => [0.3, 0.3, 0.3, 0.0],
                    };
                    let fill_w = (bar_w * bay.progress.clamp(0.06, 1.0)).max(0.5);
                    let fill_pos = bar_pos + Vec2::new((fill_w - bar_w) * 0.5, 0.0);
                    self.dynamic_layer.cpu_staging.push(QuadInstance::rect(
                        fill_pos,
                        Vec2::new(fill_w, 1.5),
                        Vec2::X,
                        fill_color,
                    ));
                }
            }
        }

        // 4. All active vehicles (both on-road and docked inside bays) + visible Circle cargo on trucks.
        for vehicle in &sim.vehicles {
            let pose = sim.vehicle_pose(graph, logistics, vehicle);
            self.dynamic_layer.cpu_staging.push(QuadInstance::vehicle(
                pose.position,
                vehicle.length,
                vehicle.width,
                pose.heading,
                vehicle.color,
                vehicle.brake_intensity,
            ));

            if let Some(truck) = vehicle.as_truck() {
                if truck.cargo > 0 {
                    let right = Vec2::new(-pose.heading.y, pose.heading.x);
                    let cargo_count = truck.cargo.min(truck.max_load) as usize;
                    for c in 0..cargo_count {
                        let (along, across) = match cargo_count {
                            1 => (-0.12 * vehicle.length, 0.0),
                            2 => ((-0.26 + c as f32 * 0.24) * vehicle.length, 0.0),
                            3 => ((-0.30 + c as f32 * 0.18) * vehicle.length, 0.0),
                            _ => {
                                let row = (c / 2) as f32;
                                let col = if c % 2 == 0 { -0.22 } else { 0.22 };
                                (
                                    (-0.32 + row * 0.19) * vehicle.length,
                                    col * vehicle.width,
                                )
                            }
                        };
                        let pip_pos = pose.position + pose.heading * along + right * across;
                        self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                            pip_pos,
                            1.45,
                            [0.24, 0.98, 0.56, 1.0],
                            0.0,
                        ));
                    }
                }
            }
        }

        self.dynamic_layer.upload(ctx, BufferUsage::Stream);
    }
}

/// Computes a curb-side marker position right beside an incoming road's stop bar,
/// nudged along the curb if another incident road passes nearby.
fn approach_marker_pos(graph: &RoadGraph, node: &IntersectionNode, road_id: RoadId) -> Vec2 {
    let edge = &graph.edges[road_id];
    let stop_d = edge.stop_line_distance(node.radius);
    let stop_sample = edge.spline.sample_at_distance(stop_d);
    let road_w = edge.total_width();

    for back_shift in [0.0f32, 2.2, 4.4] {
        let s = edge
            .spline
            .sample_at_distance((stop_d - back_shift).max(4.0));
        let candidate = s.position + s.right * (road_w + 2.0);
        let clear = node.incoming_roads.iter().all(|&other_id| {
            if other_id == road_id {
                return true;
            }
            let oe = &graph.edges[other_id];
            let p_a = oe.spline.sample_at_distance((oe.length() - node.radius * 2.0).max(0.0)).position;
            let p_b = oe.spline.p3;
            point_segment_dist_sq(candidate, p_a, p_b) >= (oe.total_width() + 1.3).powi(2)
        });
        if clear {
            return candidate;
        }
    }

    stop_sample.position + stop_sample.right * (road_w + 1.6)
}

#[inline]
fn phase_color(phase: LightPhase) -> [f32; 4] {
    match phase {
        LightPhase::Green => [0.18, 0.90, 0.48, 1.0],
        LightPhase::Yellow => [0.98, 0.78, 0.22, 1.0],
        LightPhase::AllRed => [0.95, 0.25, 0.25, 1.0],
    }
}

mod shader {
    use super::*;

    pub const VERTEX: &str = r#"#version 100
attribute vec2 a_pos;
attribute vec2 a_uv;
attribute vec4 i_pos_size;
attribute vec4 i_rot_shape;
attribute vec4 i_color;

uniform mat4 u_view_proj;

varying mediump vec2 v_uv;
varying mediump vec4 v_color;
varying mediump vec2 v_shape;

void main() {
    vec2 scaled = a_pos * i_pos_size.zw;
    vec2 rotated = vec2(
        scaled.x * i_rot_shape.x - scaled.y * i_rot_shape.y,
        scaled.x * i_rot_shape.y + scaled.y * i_rot_shape.x
    );
    vec2 world_pos = i_pos_size.xy + rotated;
    gl_Position = u_view_proj * vec4(world_pos, 0.0, 1.0);
    v_uv = a_uv;
    v_color = i_color;
    v_shape = i_rot_shape.zw;
}
"#;

    // Keep comments free of the word "attribute" because miniquad's WebGL2
    // gl.js shim uses substring checks to distinguish vertex vs fragment GLSL.
    pub const FRAGMENT: &str = r#"#version 100
precision mediump float;

varying mediump vec2 v_uv;
varying mediump vec4 v_color;
varying mediump vec2 v_shape;

float rounded_box_sdf(vec2 p, vec2 half_extents, float radius) {
    vec2 q = abs(p) - half_extents + vec2(radius);
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}

void main() {
    float kind = v_shape.x;
    float aux = v_shape.y;
    vec2 p = v_uv - vec2(0.5);

    if (kind < 0.5) {
        gl_FragColor = v_color;
        return;
    }

    if (kind < 1.5) {
        float d = rounded_box_sdf(p, vec2(0.49), 0.045);
        float alpha = 1.0 - smoothstep(-0.008, 0.012, d);
        if (alpha <= 0.01) {
            discard;
        }
        float border = smoothstep(-0.032, -0.008, d) * aux;
        vec3 col = mix(v_color.rgb, v_color.rgb + vec3(0.09, 0.12, 0.16), border);
        gl_FragColor = vec4(col, v_color.a * alpha);
        return;
    }

    if (kind < 2.5) {
        float dist = length(p);
        if (aux < -1.5) {
            float soft = 1.0 - smoothstep(0.05, 0.50, dist);
            if (soft <= 0.01) {
                discard;
            }
            gl_FragColor = vec4(v_color.rgb, v_color.a * soft);
            return;
        }
        if (aux < -0.5) {
            float flat_alpha = 1.0 - smoothstep(0.47, 0.50, dist);
            if (flat_alpha <= 0.01) {
                discard;
            }
            gl_FragColor = vec4(v_color.rgb, v_color.a * flat_alpha);
            return;
        }
        float outer = 1.0 - smoothstep(0.44, 0.50, dist);
        if (aux > 0.5) {
            float inner = smoothstep(0.36, 0.42, dist);
            float ring_alpha = outer * inner;
            if (ring_alpha <= 0.01) {
                discard;
            }
            gl_FragColor = vec4(v_color.rgb, v_color.a * ring_alpha);
            return;
        }
        if (outer <= 0.01) {
            discard;
        }
        float glow = 1.0 - smoothstep(0.0, 0.45, dist);
        vec3 col = v_color.rgb + vec3(0.14) * glow;
        gl_FragColor = vec4(col, v_color.a * outer);
        return;
    }

    // Procedural top-down vehicle silhouette: chassis, windshield, headlights & brake lights.
    float body_d = rounded_box_sdf(p, vec2(0.47, 0.43), 0.14);
    float body_alpha = 1.0 - smoothstep(-0.02, 0.03, body_d);
    if (body_alpha <= 0.01) {
        discard;
    }

    vec3 col = v_color.rgb;

    // Subtle roof/cabin highlight
    float cabin_d = rounded_box_sdf(p - vec2(-0.04, 0.0), vec2(0.24, 0.29), 0.07);
    float cabin_mask = 1.0 - smoothstep(-0.02, 0.02, cabin_d);
    col = mix(col, col * 1.12 + vec3(0.03), cabin_mask * 0.65);

    // Dark tinted front windshield (+X is forward)
    float front_glass_d = rounded_box_sdf(p - vec2(0.17, 0.0), vec2(0.095, 0.30), 0.03);
    float front_glass = 1.0 - smoothstep(-0.015, 0.015, front_glass_d);
    col = mix(col, vec3(0.09, 0.14, 0.21), front_glass * 0.92);

    // Subtle rear window (-X is rear)
    float rear_glass_d = rounded_box_sdf(p - vec2(-0.26, 0.0), vec2(0.055, 0.27), 0.02);
    float rear_glass = 1.0 - smoothstep(-0.015, 0.015, rear_glass_d);
    col = mix(col, vec3(0.10, 0.15, 0.22), rear_glass * 0.78);

    // Warm headlights at front corners
    float side_lamp = step(0.16, abs(p.y)) * (1.0 - step(0.37, abs(p.y)));
    float headlight = smoothstep(0.37, 0.44, p.x) * side_lamp;
    col = mix(col, vec3(1.0, 0.96, 0.80), headlight * 0.9);

    // Dynamic brake lights at rear corners driven by aux (brake_intensity)
    float taillight = smoothstep(-0.37, -0.44, p.x) * side_lamp;
    vec3 brake_col = mix(vec3(0.55, 0.10, 0.10), vec3(1.0, 0.14, 0.14), clamp(aux, 0.0, 1.0));
    col = mix(col, brake_col, taillight * (0.45 + 0.55 * clamp(aux, 0.0, 1.0)));

    // Crisp dark outline around the chassis perimeter for readability
    float outline = smoothstep(-0.07, -0.01, body_d);
    col = mix(col, col * 0.42, outline * 0.72);

    gl_FragColor = vec4(col, v_color.a * body_alpha);
}
"#;

    pub const METAL: &str = r#"#include <metal_stdlib>
using namespace metal;

struct Uniforms
{
    float4x4 u_view_proj;
};

struct Vertex
{
    float2 a_pos       [[attribute(0)]];
    float2 a_uv        [[attribute(1)]];
    float4 i_pos_size  [[attribute(2)]];
    float4 i_rot_shape [[attribute(3)]];
    float4 i_color     [[attribute(4)]];
};

struct RasterizerData
{
    float4 position [[position]];
    float2 v_uv     [[user(locn0)]];
    float4 v_color  [[user(locn1)]];
    float2 v_shape  [[user(locn2)]];
};

static inline float rounded_box_sdf(float2 p, float2 half_extents, float radius) {
    float2 q = abs(p) - half_extents + float2(radius);
    return length(max(q, 0.0f)) + min(max(q.x, q.y), 0.0f) - radius;
}

vertex RasterizerData vertexShader(Vertex v [[stage_in]], constant Uniforms& uniforms [[buffer(0)]])
{
    RasterizerData out;
    float2 scaled = v.a_pos * v.i_pos_size.zw;
    float2 rotated = float2(
        scaled.x * v.i_rot_shape.x - scaled.y * v.i_rot_shape.y,
        scaled.x * v.i_rot_shape.y + scaled.y * v.i_rot_shape.x
    );
    float2 world_pos = v.i_pos_size.xy + rotated;
    out.position = uniforms.u_view_proj * float4(world_pos, 0.0f, 1.0f);
    out.v_uv = v.a_uv;
    out.v_color = v.i_color;
    out.v_shape = v.i_rot_shape.zw;
    return out;
}

fragment float4 fragmentShader(RasterizerData in [[stage_in]])
{
    float kind = in.v_shape.x;
    float aux = in.v_shape.y;
    float2 p = in.v_uv - float2(0.5f);

    if (kind < 0.5f) {
        return in.v_color;
    }

    if (kind < 1.5f) {
        float d = rounded_box_sdf(p, float2(0.49f), 0.045f);
        float alpha = 1.0f - smoothstep(-0.008f, 0.012f, d);
        if (alpha <= 0.01f) {
            discard_fragment();
        }
        float border = smoothstep(-0.032f, -0.008f, d) * aux;
        float3 col = mix(in.v_color.rgb, in.v_color.rgb + float3(0.09f, 0.12f, 0.16f), border);
        return float4(col, in.v_color.a * alpha);
    }

    if (kind < 2.5f) {
        float dist = length(p);
        if (aux < -1.5f) {
            float soft = 1.0f - smoothstep(0.05f, 0.50f, dist);
            if (soft <= 0.01f) {
                discard_fragment();
            }
            return float4(in.v_color.rgb, in.v_color.a * soft);
        }
        if (aux < -0.5f) {
            float flat_alpha = 1.0f - smoothstep(0.47f, 0.50f, dist);
            if (flat_alpha <= 0.01f) {
                discard_fragment();
            }
            return float4(in.v_color.rgb, in.v_color.a * flat_alpha);
        }
        float outer = 1.0f - smoothstep(0.44f, 0.50f, dist);
        if (aux > 0.5f) {
            float inner = smoothstep(0.36f, 0.42f, dist);
            float ring_alpha = outer * inner;
            if (ring_alpha <= 0.01f) {
                discard_fragment();
            }
            return float4(in.v_color.rgb, in.v_color.a * ring_alpha);
        }
        if (outer <= 0.01f) {
            discard_fragment();
        }
        float glow = 1.0f - smoothstep(0.0f, 0.45f, dist);
        float3 col = in.v_color.rgb + float3(0.14f) * glow;
        return float4(col, in.v_color.a * outer);
    }

    float body_d = rounded_box_sdf(p, float2(0.47f, 0.43f), 0.14f);
    float body_alpha = 1.0f - smoothstep(-0.02f, 0.03f, body_d);
    if (body_alpha <= 0.01f) {
        discard_fragment();
    }

    float3 col = in.v_color.rgb;

    float cabin_d = rounded_box_sdf(p - float2(-0.04f, 0.0f), float2(0.24f, 0.29f), 0.07f);
    float cabin_mask = 1.0f - smoothstep(-0.02f, 0.02f, cabin_d);
    col = mix(col, col * 1.12f + float3(0.03f), cabin_mask * 0.65f);

    float front_glass_d = rounded_box_sdf(p - float2(0.17f, 0.0f), float2(0.095f, 0.30f), 0.03f);
    float front_glass = 1.0f - smoothstep(-0.015f, 0.015f, front_glass_d);
    col = mix(col, float3(0.09f, 0.14f, 0.21f), front_glass * 0.92f);

    float rear_glass_d = rounded_box_sdf(p - float2(-0.26f, 0.0f), float2(0.055f, 0.27f), 0.02f);
    float rear_glass = 1.0f - smoothstep(-0.015f, 0.015f, rear_glass_d);
    col = mix(col, float3(0.10f, 0.15f, 0.22f), rear_glass * 0.78f);

    float side_lamp = step(0.16f, abs(p.y)) * (1.0f - step(0.37f, abs(p.y)));
    float headlight = smoothstep(0.37f, 0.44f, p.x) * side_lamp;
    col = mix(col, float3(1.0f, 0.96f, 0.80f), headlight * 0.9f);

    float taillight = smoothstep(-0.37f, -0.44f, p.x) * side_lamp;
    float3 brake_col = mix(float3(0.55f, 0.10f, 0.10f), float3(1.0f, 0.14f, 0.14f), clamp(aux, 0.0f, 1.0f));
    col = mix(col, brake_col, taillight * (0.45f + 0.55f * clamp(aux, 0.0f, 1.0f)));

    float outline = smoothstep(-0.07f, -0.01f, body_d);
    col = mix(col, col * 0.42f, outline * 0.72f);

    return float4(col, in.v_color.a * body_alpha);
}
"#;

    pub fn meta() -> ShaderMeta {
        ShaderMeta {
            images: vec![],
            uniforms: UniformBlockLayout {
                uniforms: vec![UniformDesc::new("u_view_proj", UniformType::Mat4)],
            },
        }
    }

    #[repr(C)]
    pub struct Uniforms {
        pub view_proj: [f32; 16],
    }
}

/// Converts a top-left logical screen `Rect` into bottom-left physical-pixel
/// `(viewport, scissor)` tuples suitable for `miniquad::RenderingBackend`.
pub fn compute_viewport_and_scissor_px(
    rect: Rect,
    logical_w: f32,
    logical_h: f32,
    screen_w_px: f32,
    screen_h_px: f32,
) -> ((i32, i32, i32, i32), (i32, i32, i32, i32)) {
    let scale_x = screen_w_px / logical_w.max(1.0);
    let scale_y = screen_h_px / logical_h.max(1.0);

    let vx = (rect.x * scale_x).round() as i32;
    let vw = (rect.w * scale_x).round().max(1.0) as i32;
    let vh = (rect.h * scale_y).round().max(1.0) as i32;
    let vy = (screen_h_px - (rect.y + rect.h) * scale_y).round() as i32;

    let sx0 = (rect.x * scale_x).round().clamp(0.0, screen_w_px) as i32;
    let sx1 = ((rect.x + rect.w) * scale_x)
        .round()
        .clamp(0.0, screen_w_px) as i32;
    let sy_top = (rect.y * scale_y).round().clamp(0.0, screen_h_px) as i32;
    let sy_bot = ((rect.y + rect.h) * scale_y)
        .round()
        .clamp(0.0, screen_h_px) as i32;
    let sw = (sx1 - sx0).max(0);
    let sh = (sy_bot - sy_top).max(0);
    let sy = (screen_h_px.round() as i32 - sy_bot).max(0);

    ((vx, vy, vw, vh), (sx0, sy, sw, sh))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viewport_and_scissor_convert_top_left_logical_to_bottom_left_physical_pixels() {
        // 1x DPI: logical 1280x800 == physical 1280x800
        let rect = Rect::new(24.0, 80.0, 600.0, 500.0);
        let (vp, sc) = compute_viewport_and_scissor_px(rect, 1280.0, 800.0, 1280.0, 800.0);
        assert_eq!(vp, (24, 220, 600, 500));
        assert_eq!(sc, (24, 220, 600, 500));

        // 2x HiDPI: logical 1280x800 -> physical 2560x1600
        let (vp_hi, sc_hi) = compute_viewport_and_scissor_px(rect, 1280.0, 800.0, 2560.0, 1600.0);
        assert_eq!(vp_hi, (48, 440, 1200, 1000));
        assert_eq!(sc_hi, (48, 440, 1200, 1000));
    }
}

