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
use macroquad::math::Vec2;
use macroquad::miniquad::{
    Backend, BlendFactor, BlendState, BlendValue, BufferId, BufferLayout, BufferSource, BufferType,
    BufferUsage, Equation, PassAction, Pipeline, PipelineParams, RenderingBackend, ShaderMeta,
    ShaderSource, UniformBlockLayout, UniformDesc, UniformType, UniformsSource, VertexAttribute,
    VertexFormat, VertexStep,
};

use crate::road_graph::{LightPhase, NodeId, RoadGraph, SignalAxis, TrafficRule};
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
    pub fn disc(center: Vec2, diameter: f32, color: [f32; 4], ring_mode: f32) -> Self {
        Self {
            pos_size: [center.x, center.y, diameter, diameter],
            rot_shape: [1.0, 0.0, SHAPE_DISC, ring_mode],
            color,
        }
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

    /// Rebuilds static grid/road GPU buffers if the graph changed, updates dynamic vehicle
    /// and signal instances, and submits <= 3 GPU instanced draw calls.
    pub fn render(
        &mut self,
        ctx: &mut dyn RenderingBackend,
        camera: &Camera2D,
        graph: &RoadGraph,
        sim: &TrafficSimulation,
        hovered_node: Option<NodeId>,
    ) {
        if self.cached_revision != graph.geometry_revision {
            self.rebuild_static_layers(ctx, graph);
            self.cached_revision = graph.geometry_revision;
        }

        self.rebuild_dynamic_layer(ctx, graph, sim, hovered_node);

        let uniforms = shader::Uniforms {
            view_proj: camera.matrix().to_cols_array(),
        };

        let mut draw_calls = 0u32;

        ctx.begin_default_pass(PassAction::Nothing);
        ctx.apply_pipeline(&self.pipeline);
        ctx.apply_uniforms(UniformsSource::table(&uniforms));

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

        ctx.end_render_pass();

        self.last_stats = RenderStats {
            world_draw_calls: draw_calls,
            grid_instances: self.grid_layer.count,
            road_instances: self.road_layer.count,
            dynamic_instances: self.dynamic_layer.count,
            gpu_instancing_supported: self.instancing_supported,
        };
    }

    /// Populates static grid tiles (active city blocks + expandable outer land parcels)
    /// and static road network geometry (shoulders, asphalt, lane dashes, stop bars, signage).
    fn rebuild_static_layers(&mut self, ctx: &mut dyn RenderingBackend, graph: &RoadGraph) {
        self.grid_layer.cpu_staging.clear();
        self.road_layer.cpu_staging.clear();

        // --- Layer 1: City blocks & surrounding expansion parcels ---
        let spacing = graph.block_spacing;
        let origin_x = -0.5 * (graph.grid_cols - 1) as f32 * spacing;
        let origin_y = -0.5 * (graph.grid_rows - 1) as f32 * spacing;

        // Render active blocks (0..cols-1, 0..rows-1) plus a 1-ring border of purchasable land tiles.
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
                    let block_size = spacing - 22.0;
                    // Primary developed city block
                    self.grid_layer.cpu_staging.push(QuadInstance::tile(
                        Vec2::new(cx, cy),
                        Vec2::splat(block_size),
                        [0.118, 0.155, 0.210, 1.0],
                        0.45,
                    ));
                    // Subtle 2x2 sub-lot pads inside each city block (visual logistics zoning)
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
                    // Surrounding expandable parcel grid
                    self.grid_layer.cpu_staging.push(QuadInstance::tile(
                        Vec2::new(cx, cy),
                        Vec2::splat(spacing - 10.0),
                        [0.088, 0.112, 0.152, 0.92],
                        0.22,
                    ));
                }
            }
        }

        // --- Layer 2: Road shoulders, asphalt carriageways, intersections, markings ---
        let curb_color = [0.22, 0.27, 0.34, 1.0];
        let asphalt_color = [0.165, 0.192, 0.238, 1.0];
        let junction_asphalt_color = [0.175, 0.205, 0.255, 1.0];
        let centerline_color = [0.85, 0.67, 0.22, 0.95];
        let lane_dash_color = [0.56, 0.63, 0.72, 0.68];
        let stop_bar_color = [0.88, 0.91, 0.96, 0.90];

        // 2a. Road shoulders & asphalt (sampled along spline so curved splines also render cleanly).
        for edge in &graph.edges {
            let start_r = graph.nodes[edge.start_node].radius;
            let end_r = graph.nodes[edge.end_node].radius;
            let road_w = edge.total_width();
            let center_offset = road_w * 0.5;
            let seg_start = (start_r - 1.5).max(0.0);
            let seg_end = (edge.length() - end_r + 1.5).min(edge.length());
            let span = (seg_end - seg_start).max(1.0);
            let segments = ((span / 18.0).ceil() as usize).clamp(1, 16);
            let seg_len = span / segments as f32;

            for s in 0..segments {
                let d_mid = seg_start + (s as f32 + 0.5) * seg_len;
                let sample = edge.spline.sample_at_distance(d_mid);
                let strip_center = sample.position + sample.right * center_offset;

                // Outer curb/sidewalk edge strip
                let curb_pos = sample.position + sample.right * (road_w + 0.85);
                self.road_layer.cpu_staging.push(QuadInstance::rect(
                    curb_pos,
                    Vec2::new(seg_len + 0.5, 1.7),
                    sample.tangent,
                    curb_color,
                ));

                // Paved lane asphalt strip
                self.road_layer.cpu_staging.push(QuadInstance::rect(
                    strip_center,
                    Vec2::new(seg_len + 0.6, road_w + 0.25),
                    sample.tangent,
                    asphalt_color,
                ));
            }
        }

        // 2b. Intersection asphalt boxes (drawn over road joints for seamless corners).
        for node in &graph.nodes {
            let box_size = node.radius * 2.0 + 0.6;
            // Subtle sidewalk corner apron
            self.road_layer.cpu_staging.push(QuadInstance::tile(
                node.position,
                Vec2::splat(box_size + 2.8),
                curb_color,
                0.0,
            ));
            // Main junction asphalt deck
            self.road_layer.cpu_staging.push(QuadInstance::tile(
                node.position,
                Vec2::splat(box_size),
                junction_asphalt_color,
                0.0,
            ));
        }

        // 2c. Double yellow centerlines, dashed lane dividers, and white stop bars.
        for edge in &graph.edges {
            let start_r = graph.nodes[edge.start_node].radius;
            let end_r = graph.nodes[edge.end_node].radius;
            let mark_start = start_r + 1.0;
            let mark_end = (edge.stop_line_distance(end_r) - 1.2).max(mark_start);
            let mark_span = mark_end - mark_start;

            if mark_span > 2.0 {
                // Single yellow offset line on each directed edge forms a double yellow centerline.
                let mid = edge
                    .spline
                    .sample_at_distance(mark_start + mark_span * 0.5);
                self.road_layer.cpu_staging.push(QuadInstance::rect(
                    mid.position + mid.right * 0.28,
                    Vec2::new(mark_span, 0.24),
                    mid.tangent,
                    centerline_color,
                ));

                // Dashed lane separators between multi-lane travel lanes.
                if edge.lanes.len() > 1 {
                    let dash_len = 3.2f32;
                    let dash_gap = 4.6f32;
                    let period = dash_len + dash_gap;
                    for lane_div in 1..edge.lanes.len() {
                        let div_offset = lane_div as f32 * graph.lane_width;
                        let mut d = mark_start + 1.5;
                        while d + dash_len <= mark_end {
                            let sample = edge.spline.sample_at_distance(d + dash_len * 0.5);
                            self.road_layer.cpu_staging.push(QuadInstance::rect(
                                sample.position + sample.right * div_offset,
                                Vec2::new(dash_len, 0.22),
                                sample.tangent,
                                lane_dash_color,
                            ));
                            d += period;
                        }
                    }
                }
            }

            // Crisp stop bar right at `stop_line_distance`.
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

        // 2d. Static intersection rule hardware (signal housings, stop markers, roundabout islands).
        for node in &graph.nodes {
            let corner_offset = node.radius + 1.4;
            match node.rule {
                TrafficRule::TrafficLight(_) => {
                    for &(sx, sy) in &[(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                        let p = node.position + Vec2::new(sx * corner_offset, sy * corner_offset);
                        self.road_layer.cpu_staging.push(QuadInstance::disc(
                            p,
                            3.1,
                            [0.08, 0.10, 0.13, 1.0],
                            0.0,
                        ));
                    }
                }
                TrafficRule::StopSign { .. } => {
                    for &(sx, sy) in &[(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                        let p = node.position + Vec2::new(sx * corner_offset, sy * corner_offset);
                        self.road_layer.cpu_staging.push(QuadInstance::disc(
                            p,
                            2.9,
                            [0.84, 0.21, 0.22, 1.0],
                            0.0,
                        ));
                        self.road_layer.cpu_staging.push(QuadInstance::disc(
                            p,
                            1.1,
                            [0.95, 0.96, 0.98, 0.95],
                            0.0,
                        ));
                    }
                }
                TrafficRule::Roundabout { inner_radius } => {
                    // Outer stone curb ring + central greenery island
                    self.road_layer.cpu_staging.push(QuadInstance::disc(
                        node.position,
                        inner_radius * 2.0 + 1.6,
                        [0.54, 0.60, 0.68, 1.0],
                        0.0,
                    ));
                    self.road_layer.cpu_staging.push(QuadInstance::disc(
                        node.position,
                        inner_radius * 2.0,
                        [0.19, 0.42, 0.34, 1.0],
                        0.0,
                    ));
                }
                TrafficRule::Yield => {
                    // Subtle amber yield corner beacons
                    for &(sx, sy) in &[(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                        let p = node.position + Vec2::new(sx * corner_offset, sy * corner_offset);
                        self.road_layer.cpu_staging.push(QuadInstance::disc(
                            p,
                            1.9,
                            [0.86, 0.66, 0.22, 0.72],
                            0.0,
                        ));
                    }
                }
            }
        }

        self.grid_layer.upload(ctx, BufferUsage::Dynamic);
        self.road_layer.upload(ctx, BufferUsage::Dynamic);
    }

    /// Rebuilds the single per-frame dynamic GPU instance buffer (hover highlight, live
    /// traffic signal lights, and all vehicles).
    fn rebuild_dynamic_layer(
        &mut self,
        ctx: &mut dyn RenderingBackend,
        graph: &RoadGraph,
        sim: &TrafficSimulation,
        hovered_node: Option<NodeId>,
    ) {
        self.dynamic_layer.cpu_staging.clear();

        // 1. Optional hover ring around the intersection under the mouse cursor.
        if let Some(node_id) = hovered_node {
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
                let ns_color = phase_color(light.signal_for_axis(SignalAxis::NorthSouth));
                let ew_color = phase_color(light.signal_for_axis(SignalAxis::EastWest));
                let offset = node.radius + 1.4;

                // Place N-S signals on NE/SW corners and E-W signals on NW/SE corners
                // aligned with approaching right-hand lanes.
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

        // 3. All active vehicles (1D spline position -> 2D pose -> 1 instanced quad each).
        for vehicle in &sim.vehicles {
            let pose = sim.vehicle_pose(graph, vehicle);
            self.dynamic_layer.cpu_staging.push(QuadInstance::vehicle(
                pose.position,
                vehicle.length,
                vehicle.width,
                pose.heading,
                vehicle.color,
                vehicle.brake_intensity,
            ));
        }

        self.dynamic_layer.upload(ctx, BufferUsage::Stream);
    }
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
