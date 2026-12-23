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

use crate::logistics::{
    BayActivity, CommodityKind, FacilityId, FacilityKind, LogisticsFacility, LogisticsWorld,
    RouteDirection, TruckType, DRIVEWAY_LANE_OFFSET,
};
use crate::path_editor::PathEditorRenderView;
use crate::road_graph::{
    point_segment_dist_sq, roundabout_outer_radius, Bridge, DeterministicRng, IntersectionNode,
    LightPhase, NodeId, River, RoadGraph, RoadId, SignalAxis, Spline1D, TrafficRule,
    TrafficRuleKind, YieldArm,
};
use crate::vehicle::{TrafficSimulation, Vehicle};

/// Transient Yield placement highlight state passed from the active intersection tool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct YieldPlacementPreview {
    pub pending_node: Option<NodeId>,
    pub hovered_arm: Option<(NodeId, YieldArm)>,
}

/// Shape selector encoded into `QuadInstance::rot_shape[2]`.
const SHAPE_RECT: f32 = 0.0;
const SHAPE_TILE: f32 = 1.0;
const SHAPE_DISC: f32 = 2.0;
const SHAPE_VEHICLE: f32 = 3.0;
const SHAPE_COMMODITY_GLYPH: f32 = 4.0;
const SHAPE_TRUCK_CAB: f32 = 5.0;
const SHAPE_TRUCK_BED: f32 = 6.0;
const SHAPE_YIELD_TRI: f32 = 7.0;

#[inline]
pub fn commodity_glyph_id(commodity: CommodityKind) -> f32 {
    match commodity {
        CommodityKind::Circle => 0.0,
        CommodityKind::Square => 1.0,
        CommodityKind::Triangle => 2.0,
        CommodityKind::Prism | CommodityKind::Alloy => 3.0,
        CommodityKind::Ring => 4.0,
        CommodityKind::Module | CommodityKind::Core => 5.0,
        CommodityKind::Beacon | CommodityKind::Optics => 6.0,
        CommodityKind::Gear | CommodityKind::Turbine | CommodityKind::Dynamo => 7.0,
        CommodityKind::Block | CommodityKind::Engine => 8.0,
    }
}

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
    pub fn commodity_glyph(
        center: Vec2,
        diameter: f32,
        heading: Vec2,
        color: [f32; 4],
        commodity: CommodityKind,
    ) -> Self {
        let h = heading.normalize_or_zero();
        let (hx, hy) = if h.length_squared() > 0.5 {
            (h.x, h.y)
        } else {
            (1.0, 0.0)
        };
        Self {
            pos_size: [center.x, center.y, diameter, diameter],
            rot_shape: [hx, hy, SHAPE_COMMODITY_GLYPH, commodity_glyph_id(commodity)],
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

    #[inline]
    pub fn truck_cab(
        center: Vec2,
        length: f32,
        width: f32,
        heading: Vec2,
        color: [f32; 4],
        brake_intensity: f32,
    ) -> Self {
        Self {
            pos_size: [center.x, center.y, length, width],
            rot_shape: [heading.x, heading.y, SHAPE_TRUCK_CAB, brake_intensity],
            color,
        }
    }

    #[inline]
    pub fn truck_bed(
        center: Vec2,
        length: f32,
        width: f32,
        heading: Vec2,
        color: [f32; 4],
        brake_intensity: f32,
    ) -> Self {
        Self {
            pos_size: [center.x, center.y, length, width],
            rot_shape: [heading.x, heading.y, SHAPE_TRUCK_BED, brake_intensity],
            color,
        }
    }

    #[inline]
    pub fn yield_triangle(center: Vec2, size: f32, heading: Vec2, color: [f32; 4]) -> Self {
        Self {
            pos_size: [center.x, center.y, size, size],
            rot_shape: [heading.x, heading.y, SHAPE_YIELD_TRI, 0.0],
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
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        ctx: &mut dyn RenderingBackend,
        camera: &Camera2D,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        sim: &TrafficSimulation,
        hovered_node: Option<NodeId>,
        inspected_node: Option<NodeId>,
        highlighted_facility: Option<FacilityId>,
        selected_tool: Option<TrafficRuleKind>,
        path_editor: Option<PathEditorRenderView<'_>>,
        yield_preview: YieldPlacementPreview,
    ) {
        self.render_in_viewport(
            ctx,
            camera,
            graph,
            logistics,
            sim,
            hovered_node,
            inspected_node,
            highlighted_facility,
            selected_tool,
            path_editor,
            yield_preview,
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
        inspected_node: Option<NodeId>,
        highlighted_facility: Option<FacilityId>,
        selected_tool: Option<TrafficRuleKind>,
        path_editor: Option<PathEditorRenderView<'_>>,
        yield_preview: YieldPlacementPreview,
        viewport_rect: Option<Rect>,
    ) {
        if self.cached_revision != graph.geometry_revision {
            self.rebuild_static_layers(ctx, graph, logistics);
            self.cached_revision = graph.geometry_revision;
        }

        self.rebuild_dynamic_layer(
            ctx,
            graph,
            logistics,
            sim,
            hovered_node,
            inspected_node,
            highlighted_facility,
            selected_tool,
            path_editor,
            yield_preview,
        );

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
                        self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                            Vec2::new(cx + 1.4, cy + 1.6),
                            Vec2::splat(block_size + 1.0),
                            Vec2::X,
                            [0.03, 0.04, 0.06, 0.45],
                            0.0,
                        ));
                        self.grid_layer.cpu_staging.push(QuadInstance::tile(
                            Vec2::new(cx, cy),
                            Vec2::splat(block_size),
                            [0.114, 0.148, 0.200, 1.0],
                            0.45,
                        ));
                        let sub_offset = block_size * 0.24;
                        let sub_size = block_size * 0.40;
                        for (idx_b, &(ox, oy)) in [
                            (-sub_offset, -sub_offset),
                            (sub_offset, -sub_offset),
                            (-sub_offset, sub_offset),
                            (sub_offset, sub_offset),
                        ]
                        .iter()
                        .enumerate()
                        {
                            let roof_col = if idx_b == 2 {
                                [0.102, 0.172, 0.160, 1.0]
                            } else {
                                [0.142, 0.186, 0.248, 1.0]
                            };
                            self.grid_layer.cpu_staging.push(QuadInstance::tile(
                                Vec2::new(cx + ox, cy + oy),
                                Vec2::splat(sub_size),
                                roof_col,
                                0.30,
                            ));
                            if idx_b != 2 {
                                self.grid_layer.cpu_staging.push(QuadInstance::tile(
                                    Vec2::new(cx + ox, cy + oy),
                                    Vec2::splat(sub_size * 0.44),
                                    [0.175, 0.228, 0.302, 0.96],
                                    0.18,
                                ));
                            } else {
                                self.grid_layer.cpu_staging.push(QuadInstance::flat_disc(
                                    Vec2::new(cx + ox, cy + oy),
                                    sub_size * 0.46,
                                    [0.16, 0.34, 0.24, 0.95],
                                ));
                            }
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
            if let Some(ref river) = graph.river {
                Self::push_river_quads(&mut self.grid_layer.cpu_staging, river);
            }
        }

        // Static oriented Farm, Processor, Market & Train Station compounds, walls, gates, and bays.
        for facility in &logistics.facilities {
            let center = facility.block_center;
            let size = facility.block_size;
            let half = size * 0.5;
            let fwd = facility.fwd();
            let right = facility.right();
            let ac = facility.commodity.accent_rgb();

            let (base_col, wall_col, gate_col, yard_col, stall_stripe) = match facility.kind {
                FacilityKind::Source => (
                    [0.055 + ac[0] * 0.10, 0.080 + ac[1] * 0.13, 0.095 + ac[2] * 0.12, 1.0],
                    [0.085 + ac[0] * 0.18, 0.125 + ac[1] * 0.22, 0.145 + ac[2] * 0.20, 1.0],
                    [ac[0].max(0.22), ac[1].max(0.22), ac[2].max(0.22), 0.95],
                    [0.114, 0.144, 0.184, 1.0],
                    [ac[0], ac[1], ac[2], 0.75],
                ),
                FacilityKind::Processor => (
                    [0.085 + ac[0] * 0.11, 0.078 + ac[1] * 0.10, 0.122 + ac[2] * 0.13, 1.0],
                    [0.150 + ac[0] * 0.20, 0.138 + ac[1] * 0.18, 0.210 + ac[2] * 0.22, 1.0],
                    [ac[0].max(0.25), ac[1].max(0.25), ac[2].max(0.25), 0.96],
                    [0.110, 0.128, 0.172, 1.0],
                    [ac[0] * 0.9, ac[1] * 0.9, ac[2] * 0.9, 0.76],
                ),
                FacilityKind::Destination => {
                    if facility.commodity == CommodityKind::Block {
                        (
                            [0.165, 0.115, 0.232, 1.0],
                            [0.320, 0.205, 0.440, 1.0],
                            [0.78, 0.50, 1.0, 0.95],
                            [0.124, 0.132, 0.180, 1.0],
                            [0.74, 0.46, 0.98, 0.78],
                        )
                    } else {
                        (
                            [0.110 + ac[0] * 0.14, 0.088 + ac[1] * 0.10, 0.105 + ac[2] * 0.10, 1.0],
                            [0.205 + ac[0] * 0.24, 0.155 + ac[1] * 0.18, 0.175 + ac[2] * 0.18, 1.0],
                            [0.96, 0.72, 0.24, 0.95],
                            [0.124, 0.140, 0.180, 1.0],
                            [0.92, 0.68, 0.24, 0.75],
                        )
                    }
                }
            };

            // Ground ambient shadow anchoring the facility compound onto the city terrain.
            self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                center + Vec2::new(1.8, 2.0),
                Vec2::splat(size + 2.4),
                fwd,
                [0.025, 0.038, 0.058, 0.48],
                0.0,
            ));

            // Outer structural base pad rotated along driveway approach heading.
            self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                center,
                Vec2::splat(size),
                fwd,
                base_col,
                0.95,
            ));

            // Gate threshold apron seamlessly bridging the external driveway into the courtyard.
            self.grid_layer.cpu_staging.push(QuadInstance::rect(
                facility.to_world(Vec2::new(-half + 0.3, 0.0)),
                Vec2::new(2.8, DRIVEWAY_LANE_OFFSET * 4.0 + 1.0),
                fwd,
                [0.155, 0.185, 0.230, 1.0],
            ));
            self.grid_layer.cpu_staging.push(QuadInstance::rect(
                facility.to_world(Vec2::new(-half + 0.8, 0.0)),
                Vec2::new(0.45, DRIVEWAY_LANE_OFFSET * 4.0),
                fwd,
                [gate_col[0], gate_col[1], gate_col[2], 0.32],
            ));

            // Paved interior truck maneuvering courtyard & loading dock apron.
            let courtyard_start_x = -half + 1.6;
            let courtyard_end_x = 12.2f32;
            let courtyard_len = (courtyard_end_x - courtyard_start_x).max(16.0);
            let courtyard_cx = 0.5 * (courtyard_start_x + courtyard_end_x);
            self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                facility.to_world(Vec2::new(courtyard_cx, 0.0)),
                Vec2::new(courtyard_len, size - 4.8),
                fwd,
                yard_col,
                0.35,
            ));

            // Courtyard painted dock lane guide edge along rear apron border.
            self.grid_layer.cpu_staging.push(QuadInstance::rect(
                facility.to_world(Vec2::new(courtyard_end_x - 0.5, 0.0)),
                Vec2::new(0.55, size - 10.0),
                fwd,
                [stall_stripe[0], stall_stripe[1], stall_stripe[2], 0.40],
            ));

            // Rear production wing (Farms), factory bays (Processor), pavilion (Dest), or rail siding (Station).
            let wing_start_x = 12.8f32;
            let wing_end_x = half - 2.4;
            let wing_w = (wing_end_x - wing_start_x).max(8.0);
            let wing_cx = 0.5 * (wing_start_x + wing_end_x);
            match facility.kind {
                FacilityKind::Source => {
                    let zone_h = (half - 4.0).max(10.0);
                    let zone_cy = 1.2 + zone_h * 0.5;
                    let prod_pad = [
                        0.065 + ac[0] * 0.15,
                        0.095 + ac[1] * 0.18,
                        0.115 + ac[2] * 0.18,
                        1.0,
                    ];
                    let roof_base = [
                        0.095 + ac[0] * 0.22,
                        0.140 + ac[1] * 0.25,
                        0.165 + ac[2] * 0.24,
                        1.0,
                    ];
                    let roof_ridge = [ac[0].max(0.24), ac[1].max(0.24), ac[2].max(0.24), 0.88];
                    let hvac_col = [
                        0.32 + ac[0] * 0.36,
                        0.42 + ac[1] * 0.34,
                        0.48 + ac[2] * 0.32,
                        0.85,
                    ];
                    let hopper_pad = [
                        0.055 + ac[0] * 0.05,
                        0.075 + ac[1] * 0.08,
                        0.105 + ac[2] * 0.09,
                        1.0,
                    ];
                    let hopper_rim = [
                        0.095 + ac[0] * 0.10,
                        0.130 + ac[1] * 0.16,
                        0.165 + ac[2] * 0.16,
                        0.72,
                    ];

                    // +y Production warehouse building with layered gable roof, skylights & loading canopy.
                    self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                        facility.to_world(Vec2::new(wing_cx, zone_cy)),
                        Vec2::new(wing_w, zone_h),
                        fwd,
                        prod_pad,
                        0.55,
                    ));
                    self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                        facility.to_world(Vec2::new(wing_cx + 0.6, zone_cy)),
                        Vec2::new(wing_w * 0.78, zone_h * 0.82),
                        fwd,
                        roof_base,
                        0.45,
                    ));
                    // Gable ridge crest + rooftop skylights/HVAC fans
                    self.grid_layer.cpu_staging.push(QuadInstance::rect(
                        facility.to_world(Vec2::new(wing_cx + 0.6, zone_cy)),
                        Vec2::new(1.1, zone_h * 0.74),
                        fwd,
                        roof_ridge,
                    ));
                    for &sy in &[-zone_h * 0.22, zone_h * 0.22] {
                        self.grid_layer.cpu_staging.push(QuadInstance::flat_disc(
                            facility.to_world(Vec2::new(wing_cx - wing_w * 0.16, zone_cy + sy)),
                            2.4,
                            hvac_col,
                        ));
                    }
                    // Canopy awning protruding slightly along dock apron edge
                    self.grid_layer.cpu_staging.push(QuadInstance::rect(
                        facility.to_world(Vec2::new(wing_start_x + 0.2, zone_cy)),
                        Vec2::new(1.6, zone_h * 0.78),
                        fwd,
                        gate_col,
                    ));

                    // -y Storage silo & cargo grid yard deck
                    self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                        facility.to_world(Vec2::new(wing_cx, -zone_cy)),
                        Vec2::new(wing_w, zone_h),
                        fwd,
                        hopper_pad,
                        0.50,
                    ));
                    self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                        facility.to_world(Vec2::new(wing_cx, -zone_cy)),
                        Vec2::new(wing_w * 0.86, zone_h * 0.86),
                        fwd,
                        hopper_rim,
                        0.28,
                    ));
                }
                FacilityKind::Processor => {
                    // +Y upper wing = input receiving deck(s); center = forge strip; -Y lower wing = output rack.
                    let in_zone_h = (half - 8.0).max(10.0);
                    let in_zone_cy = 5.2 + in_zone_h * 0.5;
                    let inputs = facility.recipe.map(|r| r.inputs).unwrap_or([None, None]);
                    if let (Some(i0), Some(i1)) = (inputs[0], inputs[1]) {
                        let c0 = i0.commodity.accent_rgb();
                        let c1 = i1.commodity.accent_rgb();
                        let sub_w = (wing_w - 1.4) * 0.5;
                        self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                            facility.to_world(Vec2::new(wing_start_x + sub_w * 0.5, in_zone_cy)),
                            Vec2::new(sub_w, in_zone_h),
                            fwd,
                            [0.05 + c0[0] * 0.13, 0.07 + c0[1] * 0.14, 0.10 + c0[2] * 0.14, 1.0],
                            0.50,
                        ));
                        self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                            facility.to_world(Vec2::new(wing_end_x - sub_w * 0.5, in_zone_cy)),
                            Vec2::new(sub_w, in_zone_h),
                            fwd,
                            [0.05 + c1[0] * 0.13, 0.07 + c1[1] * 0.14, 0.10 + c1[2] * 0.14, 1.0],
                            0.50,
                        ));
                    } else if let Some(i0) = inputs[0] {
                        let c0 = i0.commodity.accent_rgb();
                        self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                            facility.to_world(Vec2::new(wing_cx, in_zone_cy)),
                            Vec2::new(wing_w, in_zone_h),
                            fwd,
                            [0.05 + c0[0] * 0.13, 0.07 + c0[1] * 0.14, 0.10 + c0[2] * 0.14, 1.0],
                            0.55,
                        ));
                    }

                    // Central assembler/press core divider bar with skylight vents & loading trim
                    self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                        facility.to_world(Vec2::new(wing_cx, 0.0)),
                        Vec2::new(wing_w, 8.8),
                        fwd,
                        [0.08, 0.09, 0.13, 1.0],
                        0.60,
                    ));
                    self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                        facility.to_world(Vec2::new(wing_cx, 0.0)),
                        Vec2::new(wing_w * 0.72, 5.4),
                        fwd,
                        [0.14 + ac[0] * 0.18, 0.15 + ac[1] * 0.16, 0.22 + ac[2] * 0.18, 1.0],
                        0.40,
                    ));
                    self.grid_layer.cpu_staging.push(QuadInstance::rect(
                        facility.to_world(Vec2::new(wing_start_x + 0.25, 0.0)),
                        Vec2::new(1.4, 7.6),
                        fwd,
                        gate_col,
                    ));

                    // Output rack deck (-Y side)
                    self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                        facility.to_world(Vec2::new(wing_cx, -in_zone_cy)),
                        Vec2::new(wing_w, in_zone_h),
                        fwd,
                        [0.06 + ac[0] * 0.11, 0.07 + ac[1] * 0.12, 0.11 + ac[2] * 0.14, 1.0],
                        0.55,
                    ));
                    self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                        facility.to_world(Vec2::new(wing_cx, -in_zone_cy)),
                        Vec2::new(wing_w * 0.86, in_zone_h * 0.86),
                        fwd,
                        [0.10 + ac[0] * 0.16, 0.11 + ac[1] * 0.16, 0.16 + ac[2] * 0.18, 0.70],
                        0.28,
                    ));
                }
                FacilityKind::Destination => {
                    if facility.commodity == CommodityKind::Block {
                        // Train Station receiving platform + vaulted skylight roof + rail siding + train.
                        let rail_band = 10.8f32;
                        let platform_end_x = (wing_end_x - rail_band).max(wing_start_x + 4.5);
                        let plat_w = (platform_end_x - wing_start_x).max(4.5);
                        let plat_cx = 0.5 * (wing_start_x + platform_end_x);
                        self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                            facility.to_world(Vec2::new(plat_cx, 0.0)),
                            Vec2::new(plat_w, size - 5.6),
                            fwd,
                            [0.210, 0.142, 0.285, 1.0],
                            0.55,
                        ));
                        // Yellow tactile safety line along the platform track edge & vaulted skylights
                        self.grid_layer.cpu_staging.push(QuadInstance::rect(
                            facility.to_world(Vec2::new(platform_end_x - 0.55, 0.0)),
                            Vec2::new(0.5, size - 8.5),
                            fwd,
                            [0.95, 0.78, 0.24, 0.90],
                        ));
                        for &sky_y in &[-(size - 16.0) * 0.26, 0.0, (size - 16.0) * 0.26] {
                            self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                                facility.to_world(Vec2::new(plat_cx, sky_y)),
                                Vec2::new(plat_w * 0.52, (size * 0.18).max(4.5)),
                                fwd,
                                [0.42, 0.62, 0.88, 0.68],
                                0.30,
                            ));
                        }

                        let rail_x = wing_end_x - rail_band * 0.48;
                        let rail_center = facility.to_world(Vec2::new(rail_x, 0.0));
                        let rail_span = size - 6.0;
                        self.grid_layer.cpu_staging.push(QuadInstance::rect(
                            rail_center,
                            Vec2::new(rail_span, 9.2),
                            right,
                            [0.105, 0.110, 0.142, 1.0],
                        ));
                        let tie_count = 12usize;
                        let tie_span = (size - 10.0).max(8.0);
                        for i in 0..tie_count {
                            let ty =
                                -tie_span * 0.5 + (i as f32 + 0.5) * (tie_span / tie_count as f32);
                            self.grid_layer.cpu_staging.push(QuadInstance::rect(
                                facility.to_world(Vec2::new(rail_x, ty)),
                                Vec2::new(1.5, 8.0),
                                right,
                                [0.27, 0.20, 0.17, 1.0],
                            ));
                        }
                        for &dx in &[-2.2f32, 2.2f32] {
                            self.grid_layer.cpu_staging.push(QuadInstance::rect(
                                facility.to_world(Vec2::new(rail_x + dx, 0.0)),
                                Vec2::new(rail_span, 0.8),
                                right,
                                [0.68, 0.74, 0.84, 0.96],
                            ));
                        }
                        // Detailed freight/commuter cars + lead locomotive
                        for &(car_y, car_len, is_loco, trim_col) in &[
                            (-14.5f32, 17.5f32, false, [0.76, 0.48, 0.98, 0.94]),
                            (11.0f32, 20.5f32, true, [0.42, 0.82, 0.98, 0.94]),
                        ] {
                            let car_pos = facility.to_world(Vec2::new(rail_x, car_y));
                            self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                                car_pos,
                                Vec2::new(car_len, 6.2),
                                right,
                                [0.26, 0.22, 0.35, 1.0],
                                0.55,
                            ));
                            self.grid_layer.cpu_staging.push(QuadInstance::rect(
                                car_pos,
                                Vec2::new(car_len - 4.0, 2.0),
                                right,
                                trim_col,
                            ));
                            if is_loco {
                                let cab_pos =
                                    facility.to_world(Vec2::new(rail_x, car_y + car_len * 0.34));
                                self.grid_layer.cpu_staging.push(QuadInstance::rect(
                                    cab_pos,
                                    Vec2::new(2.2, 4.6),
                                    right,
                                    [0.09, 0.14, 0.22, 0.95],
                                ));
                                self.grid_layer.cpu_staging.push(QuadInstance::flat_disc(
                                    facility.to_world(Vec2::new(rail_x, car_y + car_len * 0.46)),
                                    1.6,
                                    [1.0, 0.94, 0.62, 0.95],
                                ));
                            }
                        }
                    } else {
                        // Market / Exchange Hall pavilion + tiered roof skylights + colorful merchant awnings.
                        self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                            facility.to_world(Vec2::new(wing_cx, 0.0)),
                            Vec2::new(wing_w, size - 5.6),
                            fwd,
                            [0.14 + ac[0] * 0.14, 0.11 + ac[1] * 0.10, 0.13 + ac[2] * 0.10, 1.0],
                            0.55,
                        ));
                        self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                            facility.to_world(Vec2::new(wing_cx + 0.7, 0.0)),
                            Vec2::new(wing_w * 0.76, (size - 10.0).max(10.0)),
                            fwd,
                            [0.20 + ac[0] * 0.18, 0.14 + ac[1] * 0.14, 0.16 + ac[2] * 0.12, 1.0],
                            0.40,
                        ));
                        // Central skylight atrium dome
                        self.grid_layer.cpu_staging.push(QuadInstance::flat_disc(
                            facility.to_world(Vec2::new(wing_cx + 0.8, 0.0)),
                            (wing_w * 0.56).min(9.5),
                            [0.34 + ac[0] * 0.22, 0.20 + ac[1] * 0.16, 0.20 + ac[2] * 0.12, 0.96],
                        ));
                        self.grid_layer.cpu_staging.push(QuadInstance::flat_disc(
                            facility.to_world(Vec2::new(wing_cx + 0.8, 0.0)),
                            (wing_w * 0.34).min(5.8),
                            [0.94, 0.72, 0.32, 0.92],
                        ));
                        // Colorful market vendor awnings along the courtyard canopy
                        let awning_cols = [
                            [0.92, 0.42, 0.32, 0.92],
                            [0.96, 0.72, 0.24, 0.92],
                            [ac[0].max(0.28), ac[1].max(0.45), ac[2].max(0.32), 0.94],
                            [0.92, 0.42, 0.32, 0.92],
                            [0.34, 0.78, 0.96, 0.92],
                            [0.96, 0.72, 0.24, 0.92],
                        ];
                        let span_h = (size - 12.0).max(12.0);
                        let stall_h = (span_h / awning_cols.len() as f32) * 0.82;
                        for (idx_a, &col_a) in awning_cols.iter().enumerate() {
                            let ay = -span_h * 0.5
                                + (idx_a as f32 + 0.5) * (span_h / awning_cols.len() as f32);
                            self.grid_layer.cpu_staging.push(QuadInstance::rect(
                                facility.to_world(Vec2::new(wing_start_x + 0.45, ay)),
                                Vec2::new(2.1, stall_h),
                                fwd,
                                col_a,
                            ));
                        }
                    }
                }
            }

            // Perimeter walls & front entrance gate flanking the 2-lane driveway opening.
            for &side_s in &[-1.0f32, 1.0f32] {
                self.grid_layer.cpu_staging.push(QuadInstance::rect(
                    facility.to_world(Vec2::new(0.0, side_s * (half - 0.85))),
                    Vec2::new(size - 0.8, 1.5),
                    fwd,
                    wall_col,
                ));
            }
            self.grid_layer.cpu_staging.push(QuadInstance::rect(
                facility.to_world(Vec2::new(half - 0.85, 0.0)),
                Vec2::new(1.5, size - 1.0),
                fwd,
                wall_col,
            ));
            let gate_half_open = DRIVEWAY_LANE_OFFSET * 2.0 + 0.8;
            let front_wing_len = (half - gate_half_open).max(2.0);
            let front_wing_ly = gate_half_open + front_wing_len * 0.5;
            for &side_s in &[-1.0f32, 1.0f32] {
                self.grid_layer.cpu_staging.push(QuadInstance::rect(
                    facility.to_world(Vec2::new(-half + 0.85, side_s * front_wing_ly)),
                    Vec2::new(1.5, front_wing_len),
                    fwd,
                    wall_col,
                ));
                let pillar = facility.to_world(Vec2::new(-half + 0.95, side_s * (gate_half_open + 0.4)));
                self.grid_layer.cpu_staging.push(QuadInstance::rotated_tile(
                    pillar,
                    Vec2::splat(2.6),
                    fwd,
                    gate_col,
                    0.45,
                ));
                self.grid_layer.cpu_staging.push(QuadInstance::flat_disc(
                    pillar,
                    1.15,
                    [0.98, 0.96, 0.86, 0.92],
                ));
            }

            // Lengthened loading / unloading bay stalls sized for doubled multi-segment articulated trucks.
            for bay in &facility.bays {
                self.grid_layer.cpu_staging.push(QuadInstance::rect(
                    bay.world_pos,
                    Vec2::new(26.8, 6.2),
                    bay.heading,
                    stall_stripe,
                ));
                self.grid_layer.cpu_staging.push(QuadInstance::rect(
                    bay.world_pos,
                    Vec2::new(25.8, 5.3),
                    bay.heading,
                    [0.090, 0.112, 0.145, 1.0],
                ));
                // Wheel-stop front curb & rear stall entry chevron mark
                self.grid_layer.cpu_staging.push(QuadInstance::rect(
                    bay.world_pos + bay.heading * 12.5,
                    Vec2::new(0.95, 4.8),
                    bay.heading,
                    [0.78, 0.84, 0.92, 0.65],
                ));
                self.grid_layer.cpu_staging.push(QuadInstance::rect(
                    bay.world_pos - bay.heading * 12.4,
                    Vec2::new(0.55, 4.4),
                    bay.heading,
                    [stall_stripe[0], stall_stripe[1], stall_stripe[2], 0.45],
                ));
            }
        }

        // --- Layer 2: Road shoulders, asphalt carriageways, intersections, markings ---
        const DRIVEWAY_HALF_WIDTH: f32 = DRIVEWAY_LANE_OFFSET * 2.0;
        let curb_color = [0.22, 0.27, 0.34, 1.0];
        let asphalt_color = [0.165, 0.192, 0.238, 1.0];
        let junction_asphalt_color = [0.175, 0.205, 0.255, 1.0];
        let centerline_color = [0.85, 0.67, 0.22, 0.95];
        let lane_dash_color = [0.56, 0.63, 0.72, 0.68];
        let stop_bar_color = [0.88, 0.91, 0.96, 0.90];
        let stub_fade = |u: f32| -> f32 {
            if u < 0.28 {
                1.0
            } else {
                (1.0 - (u - 0.28) / 0.72).clamp(0.0, 1.0).powf(1.45)
            }
        };

        #[derive(Clone, Copy)]
        enum ArmKind {
            Road {
                out_edge: Option<RoadId>,
                in_edge: Option<RoadId>,
            },
            Driveway {
                facility_id: FacilityId,
            },
            Stub {
                stub_id: usize,
            },
        }

        #[derive(Clone, Copy)]
        struct JunctionArm {
            angle: f32,
            out_dir: Vec2,
            pos_width: f32,
            neg_width: f32,
            max_trim: f32,
            kind: ArmKind,
        }

        let mut edge_start_trim: Vec<f32> = graph
            .edges
            .iter()
            .map(|e| graph.nodes[e.start_node].radius * 0.35)
            .collect();
        let mut edge_end_trim: Vec<f32> = graph
            .edges
            .iter()
            .map(|e| graph.nodes[e.end_node].radius * 0.35)
            .collect();
        let mut driveway_trim_pos: Vec<f32> = logistics
            .facilities
            .iter()
            .map(|f| graph.nodes[f.host_node].radius * 0.35)
            .collect();
        let mut driveway_trim_neg: Vec<f32> = logistics
            .facilities
            .iter()
            .map(|f| graph.nodes[f.host_node].radius * 0.35)
            .collect();
        let mut stub_trim_pos: Vec<f32> = graph
            .expansion_stubs
            .iter()
            .map(|s| graph.nodes[s.node_id].radius * 0.35)
            .collect();
        let mut stub_trim_neg: Vec<f32> = graph
            .expansion_stubs
            .iter()
            .map(|s| graph.nodes[s.node_id].radius * 0.35)
            .collect();
        let mut node_arm_counts = vec![0usize; graph.nodes.len()];
        let mut junction_asphalt_extras: Vec<QuadInstance> = Vec::new();

        // Precompute non-roundabout junction corners (rounded concave inner fillets & smooth outer bends)
        // so 2-way nodes stay continuous, 3-way nodes form crisp T-junctions, and 4-way crossroads avoid discs.
        for node in &graph.nodes {
            let mut arms: Vec<JunctionArm> = Vec::new();
            let mut used_in: Vec<RoadId> = Vec::new();

            for &out_id in &node.outgoing_roads {
                let out_edge = &graph.edges[out_id];
                let out_dir = out_edge
                    .spline
                    .sample_at_distance(0.0)
                    .tangent
                    .normalize_or_zero();
                let in_id = node
                    .incoming_roads
                    .iter()
                    .copied()
                    .find(|&iid| {
                        !used_in.contains(&iid) && graph.edges[iid].start_node == out_edge.end_node
                    });
                if let Some(iid) = in_id {
                    used_in.push(iid);
                }
                let pos_width = out_edge.total_width();
                let neg_width = in_id.map_or(pos_width, |iid| graph.edges[iid].total_width());
                arms.push(JunctionArm {
                    angle: out_dir.y.atan2(out_dir.x),
                    out_dir,
                    pos_width,
                    neg_width,
                    max_trim: (out_edge.length() * 0.42).max(0.0),
                    kind: ArmKind::Road {
                        out_edge: Some(out_id),
                        in_edge: in_id,
                    },
                });
            }

            for &in_id in &node.incoming_roads {
                if used_in.contains(&in_id) {
                    continue;
                }
                let in_edge = &graph.edges[in_id];
                let out_dir = -in_edge
                    .spline
                    .sample_at_distance(in_edge.length())
                    .tangent
                    .normalize_or_zero();
                let w = in_edge.total_width();
                arms.push(JunctionArm {
                    angle: out_dir.y.atan2(out_dir.x),
                    out_dir,
                    pos_width: w,
                    neg_width: w,
                    max_trim: (in_edge.length() * 0.42).max(0.0),
                    kind: ArmKind::Road {
                        out_edge: None,
                        in_edge: Some(in_id),
                    },
                });
            }

            for &stub_id in &node.expansion_stubs {
                let stub = &graph.expansion_stubs[stub_id];
                let out_dir = stub
                    .spline
                    .sample_at_distance(0.0)
                    .tangent
                    .normalize_or_zero();
                let w = stub.total_width();
                arms.push(JunctionArm {
                    angle: out_dir.y.atan2(out_dir.x),
                    out_dir,
                    pos_width: w,
                    neg_width: w,
                    max_trim: (stub.length() * 0.42).max(0.0),
                    kind: ArmKind::Stub { stub_id },
                });
            }

            for (fid, fac) in logistics.facilities.iter().enumerate() {
                if fac.host_node == node.id {
                    let out_dir = fac.fwd();
                    arms.push(JunctionArm {
                        angle: out_dir.y.atan2(out_dir.x),
                        out_dir,
                        pos_width: DRIVEWAY_HALF_WIDTH,
                        neg_width: DRIVEWAY_HALF_WIDTH,
                        max_trim: (fac.driveway_length() - 3.5).max(0.0),
                        kind: ArmKind::Driveway { facility_id: fid },
                    });
                }
            }

            node_arm_counts[node.id] = arms.len();

            if matches!(node.rule, TrafficRule::Roundabout { .. }) {
                self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                    node.position,
                    node.radius * 2.0 + 3.4,
                    curb_color,
                ));
                continue;
            }

            if arms.is_empty() {
                continue;
            }

            arms.sort_by(|a, b| a.angle.total_cmp(&b.angle));

            let min_arm_w = arms
                .iter()
                .map(|a| a.pos_width.min(a.neg_width))
                .fold(f32::INFINITY, f32::min);
            if arms.len() >= 2 && min_arm_w.is_finite() {
                junction_asphalt_extras.push(QuadInstance::flat_disc(
                    node.position,
                    min_arm_w * 2.0 + 0.35,
                    asphalt_color,
                ));
            }

            let mut set_pos_trim = |arm: &JunctionArm, trim: f32| match arm.kind {
                ArmKind::Road {
                    out_edge: Some(oid),
                    ..
                } => {
                    edge_start_trim[oid] = trim;
                }
                ArmKind::Driveway { facility_id } => {
                    driveway_trim_pos[facility_id] = trim;
                }
                ArmKind::Stub { stub_id } => {
                    stub_trim_pos[stub_id] = trim;
                }
                _ => {}
            };
            let mut set_neg_trim = |arm: &JunctionArm, trim: f32| match arm.kind {
                ArmKind::Road {
                    in_edge: Some(iid), ..
                } => {
                    edge_end_trim[iid] = trim;
                }
                ArmKind::Driveway { facility_id } => {
                    driveway_trim_neg[facility_id] = trim;
                }
                ArmKind::Stub { stub_id } => {
                    stub_trim_neg[stub_id] = trim;
                }
                _ => {}
            };

            let arm_count = arms.len();
            for i in 0..arm_count {
                let a = arms[i];
                let b = arms[(i + 1) % arm_count];
                let theta = if arm_count == 1 {
                    std::f32::consts::TAU
                } else {
                    let mut d = b.angle - a.angle;
                    if d <= 0.0 {
                        d += std::f32::consts::TAU;
                    }
                    d
                };

                let n_a = Vec2::new(-a.out_dir.y, a.out_dir.x);
                let n_b = -Vec2::new(-b.out_dir.y, b.out_dir.x);
                let w_a = a.pos_width;
                let w_b = b.neg_width;

                if arm_count >= 2 && theta > 0.22 && theta < 2.705 {
                    let sin_t = theta.sin().max(0.15);
                    let cos_t = theta.cos();
                    let u_q = ((w_b + w_a * cos_t) / sin_t).max(0.0);
                    let v_q = ((w_a + w_b * cos_t) / sin_t).max(0.0);
                    let q = node.position + a.out_dir * u_q + n_a * w_a;
                    let cot_half = ((1.0 + cos_t) / sin_t).max(0.05);

                    let mut r_asph = 2.65 * (sin_t / 0.85).clamp(0.45, 1.0);
                    let max_r_a = if cot_half > 0.01 {
                        (a.max_trim - u_q) / cot_half
                    } else {
                        r_asph
                    };
                    let max_r_b = if cot_half > 0.01 {
                        (b.max_trim - v_q) / cot_half
                    } else {
                        r_asph
                    };
                    r_asph = r_asph.min(max_r_a).min(max_r_b).max(0.9);

                    let t_a = (u_q + r_asph * cot_half).clamp(0.0, a.max_trim);
                    let t_b = (v_q + r_asph * cot_half).clamp(0.0, b.max_trim);
                    set_pos_trim(&a, t_a);
                    set_neg_trim(&b, t_b);

                    let r_curb = (r_asph - 0.85).max(0.15);
                    let c = node.position + a.out_dir * t_a + n_a * (w_a + r_asph);
                    let ang_start = (-n_a.y).atan2(-n_a.x);
                    let sweep = -(std::f32::consts::PI - theta);
                    let steps = ((sweep.abs() / 0.35).ceil() as usize).clamp(3, 6);

                    for s in 0..steps {
                        let f0 = s as f32 / steps as f32;
                        let f1 = (s + 1) as f32 / steps as f32;
                        let u0 = Vec2::from_angle(ang_start + sweep * f0);
                        let u1 = Vec2::from_angle(ang_start + sweep * f1);

                        let c0 = c + u0 * r_curb;
                        let c1 = c + u1 * r_curb;
                        let cd = c1 - c0;
                        let clen = cd.length();
                        if clen > 0.01 {
                            self.road_layer.cpu_staging.push(QuadInstance::rect(
                                (c0 + c1) * 0.5,
                                Vec2::new(clen + 0.65, 1.75),
                                cd / clen,
                                curb_color,
                            ));
                        }

                        let a0 = c + u0 * r_asph;
                        let a1 = c + u1 * r_asph;
                        let a_mid = (a0 + a1) * 0.5;
                        let chord = a1 - a0;
                        let chord_len = chord.length();
                        let to_q = q - a_mid;
                        let dist_to_q = to_q.length();
                        if chord_len > 0.01 && dist_to_q > 0.02 {
                            let u_in = to_q / dist_to_q;
                            junction_asphalt_extras.push(QuadInstance::rect(
                                a_mid + u_in * 0.38,
                                Vec2::new(chord_len + 0.4, 0.78),
                                chord / chord_len,
                                asphalt_color,
                            ));
                            junction_asphalt_extras.push(QuadInstance::rect(
                                (a_mid + q) * 0.5,
                                Vec2::new(dist_to_q + 0.35, chord_len * 0.58 + 0.25),
                                u_in,
                                asphalt_color,
                            ));
                        }
                    }
                } else if arm_count >= 2 && theta <= 3.578 {
                    set_pos_trim(&a, 0.0);
                    set_neg_trim(&b, 0.0);
                    let ca = node.position + n_a * (w_a + 0.85);
                    let cb = node.position + n_b * (w_b + 0.85);
                    let cdist = ca.distance(cb);
                    if cdist > 0.08 {
                        self.road_layer.cpu_staging.push(QuadInstance::rect(
                            (ca + cb) * 0.5,
                            Vec2::new(cdist + 0.9, 1.75),
                            (cb - ca) / cdist,
                            curb_color,
                        ));
                    }
                    let pa = node.position + n_a * w_a;
                    let pb = node.position + n_b * w_b;
                    let p_mid = (pa + pb) * 0.5;
                    if theta > std::f32::consts::PI + 0.02
                        || (w_a - w_b).abs() > 0.2
                        || cdist > 0.25
                    {
                        let to_mid = p_mid - node.position;
                        let rlen = to_mid.length();
                        if rlen > 0.1 {
                            junction_asphalt_extras.push(QuadInstance::rect(
                                node.position + to_mid * 0.5,
                                Vec2::new(rlen + 0.25, pa.distance(pb).max(1.2) + 0.4),
                                to_mid / rlen,
                                asphalt_color,
                            ));
                        }
                    }
                } else {
                    set_pos_trim(&a, 0.0);
                    set_neg_trim(&b, 0.0);
                    let sweep = (theta - std::f32::consts::PI).max(0.1);
                    let ang_start = n_a.y.atan2(n_a.x);
                    let steps = ((sweep / 0.35).ceil() as usize).clamp(2, 10);

                    for s in 0..steps {
                        let f0 = s as f32 / steps as f32;
                        let f1 = (s + 1) as f32 / steps as f32;
                        let w0 = w_a + (w_b - w_a) * f0;
                        let w1 = w_a + (w_b - w_a) * f1;
                        let dir0 = Vec2::from_angle(ang_start + sweep * f0);
                        let dir1 = Vec2::from_angle(ang_start + sweep * f1);

                        let c0 = node.position + dir0 * (w0 + 0.85);
                        let c1 = node.position + dir1 * (w1 + 0.85);
                        let cd = c1 - c0;
                        let clen = cd.length();
                        if clen > 0.01 {
                            self.road_layer.cpu_staging.push(QuadInstance::rect(
                                (c0 + c1) * 0.5,
                                Vec2::new(clen + 0.65, 1.75),
                                cd / clen,
                                curb_color,
                            ));
                        }

                        let a0 = node.position + dir0 * w0;
                        let a1 = node.position + dir1 * w1;
                        let a_mid = (a0 + a1) * 0.5;
                        let to_a = a_mid - node.position;
                        let rlen = to_a.length();
                        let chord = a1 - a0;
                        let chord_len = chord.length();
                        if rlen > 0.1 && chord_len > 0.01 {
                            let u_rad = to_a / rlen;
                            junction_asphalt_extras.push(QuadInstance::rect(
                                node.position + u_rad * (rlen * 0.5),
                                Vec2::new(rlen + 0.25, chord_len * 0.65 + 0.3),
                                u_rad,
                                asphalt_color,
                            ));
                            junction_asphalt_extras.push(QuadInstance::rect(
                                a_mid - u_rad * 0.36,
                                Vec2::new(chord_len + 0.35, 0.78),
                                chord / chord_len,
                                asphalt_color,
                            ));
                        }
                    }
                }
            }
        }

        // 2a. Road outer curbs (internal edges, fading off-map stubs, and driveways), trimmed at corner fillets.
        for edge in &graph.edges {
            let road_w = edge.total_width();
            let curb_offset = road_w + 0.85;
            let seg_start = edge_start_trim[edge.id].clamp(0.0, edge.length());
            let seg_end = (edge.length() - edge_end_trim[edge.id]).max(seg_start);
            let span = seg_end - seg_start;
            if span < 0.25 {
                continue;
            }
            let segments = ((span / 4.2).ceil() as usize).clamp(1, 48);
            let seg_len = span / segments as f32;

            let mut prev = edge.spline.sample_at_distance(seg_start);
            for s in 1..=segments {
                let d0 = seg_start + (s - 1) as f32 * seg_len;
                let d1 = seg_start + s as f32 * seg_len;
                let d_mid = 0.5 * (d0 + d1);
                let next = edge.spline.sample_at_distance(d1);
                let on_bridge = edge
                    .bridge
                    .is_some_and(|span| d_mid >= span.start_dist - 0.5 && d_mid <= span.end_dist + 0.5);
                if !on_bridge {
                    let c0 = prev.position + prev.right * curb_offset;
                    let c1 = next.position + next.right * curb_offset;
                    let delta = c1 - c0;
                    let len = delta.length();
                    if len > 0.01 {
                        let overlap = if s == 1 || s == segments { 0.65 } else { 1.1 };
                        self.road_layer.cpu_staging.push(QuadInstance::rect(
                            (c0 + c1) * 0.5,
                            Vec2::new(len + overlap, 1.75),
                            delta / len,
                            curb_color,
                        ));
                    }
                }
                prev = next;
            }
        }
        for stub in &graph.expansion_stubs {
            let road_w = stub.total_width();
            let curb_offset = road_w + 0.85;
            let seg_end = stub.length();
            for (trim, side) in [
                (stub_trim_pos[stub.id], 1.0f32),
                (stub_trim_neg[stub.id], -1.0f32),
            ] {
                let seg_start = trim.clamp(0.0, seg_end);
                let span = seg_end - seg_start;
                if span < 0.25 {
                    continue;
                }
                let segments = ((span / 4.2).ceil() as usize).clamp(4, 40);
                let seg_len = span / segments as f32;
                let mut prev = stub.spline.sample_at_distance(seg_start);
                for s in 1..=segments {
                    let d1 = seg_start + s as f32 * seg_len;
                    let d_mid = d1 - 0.5 * seg_len;
                    let next = stub.spline.sample_at_distance(d1);
                    let alpha = stub_fade((d_mid / seg_end.max(1.0)).clamp(0.0, 1.0));
                    if alpha > 0.02 {
                        let mut col = curb_color;
                        col[3] *= alpha;
                        let c0 = prev.position + prev.right * (curb_offset * side);
                        let c1 = next.position + next.right * (curb_offset * side);
                        let delta = c1 - c0;
                        let len = delta.length();
                        if len > 0.01 {
                            let overlap = if s == 1 { 0.65 } else { 1.25 };
                            self.road_layer.cpu_staging.push(QuadInstance::rect(
                                (c0 + c1) * 0.5,
                                Vec2::new(len + overlap, 1.75),
                                delta / len,
                                col,
                            ));
                        }
                    }
                    prev = next;
                }
            }
        }

        for (fid, facility) in logistics.facilities.iter().enumerate() {
            let dw_len = facility.driveway_length();
            let host_pos = graph.nodes[facility.host_node].position;
            let fwd = facility.fwd();
            let right = facility.right();
            for (trim, side_s) in [
                (driveway_trim_pos[fid], 1.0f32),
                (driveway_trim_neg[fid], -1.0f32),
            ] {
                let d0 = trim.clamp(0.0, dw_len);
                let span = dw_len - d0;
                if span > 0.2 {
                    let p0 = host_pos + fwd * d0 + right * (side_s * (DRIVEWAY_HALF_WIDTH + 0.85));
                    let p1 =
                        host_pos + fwd * dw_len + right * (side_s * (DRIVEWAY_HALF_WIDTH + 0.85));
                    self.road_layer.cpu_staging.push(QuadInstance::rect(
                        (p0 + p1) * 0.5,
                        Vec2::new(span + 0.65, 1.75),
                        fwd,
                        curb_color,
                    ));
                }
            }
        }

        // 2a-b. Bridge water shadows, riverbank abutments, and girder decks underneath road asphalt.
        if !graph.bridges.is_empty() {
            Self::push_bridge_structures(&mut self.road_layer.cpu_staging, &graph.bridges);
        }

        // 2b. Paved road, expansion stub & driveway asphalt strips over curbs, then junction decks.
        for edge in &graph.edges {
            let start_node = &graph.nodes[edge.start_node];
            let end_node = &graph.nodes[edge.end_node];
            let road_w = edge.total_width();
            let center_offset = road_w * 0.5;
            let seg_start = if matches!(start_node.rule, TrafficRule::Roundabout { .. }) {
                start_node.radius * 0.35
            } else {
                0.0
            };
            let seg_end = if matches!(end_node.rule, TrafficRule::Roundabout { .. }) {
                (edge.length() - end_node.radius * 0.35).max(seg_start)
            } else {
                edge.length()
            };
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
        for stub in &graph.expansion_stubs {
            let start_node = &graph.nodes[stub.node_id];
            let road_w = stub.total_width();
            let seg_start = if matches!(start_node.rule, TrafficRule::Roundabout { .. }) {
                start_node.radius * 0.35
            } else {
                0.0
            };
            let seg_end = stub.length();
            let span = (seg_end - seg_start).max(1.0);
            let segments = ((span / 4.2).ceil() as usize).clamp(6, 40);
            let seg_len = span / segments as f32;

            let mut prev = stub.spline.sample_at_distance(seg_start);
            for s in 1..=segments {
                let d1 = seg_start + s as f32 * seg_len;
                let d_mid = d1 - 0.5 * seg_len;
                let next = stub.spline.sample_at_distance(d1);
                let alpha = stub_fade((d_mid / seg_end.max(1.0)).clamp(0.0, 1.0));
                if alpha > 0.02 {
                    let mut col = asphalt_color;
                    col[3] *= alpha;
                    let a0 = prev.position;
                    let a1 = next.position;
                    let delta = a1 - a0;
                    let len = delta.length();
                    if len > 0.01 {
                        self.road_layer.cpu_staging.push(QuadInstance::rect(
                            (a0 + a1) * 0.5,
                            Vec2::new(len + 1.5, road_w * 2.0 + 0.4),
                            delta / len,
                            col,
                        ));
                    }
                }
                prev = next;
            }
        }

        for facility in &logistics.facilities {
            let dw_len = facility.driveway_length();
            let host_node = &graph.nodes[facility.host_node];
            let asph_start = if matches!(host_node.rule, TrafficRule::Roundabout { .. }) {
                host_node.radius * 0.35
            } else {
                0.0
            };
            let span = (dw_len - asph_start).max(0.5);
            self.road_layer.cpu_staging.push(QuadInstance::rect(
                host_node.position + facility.fwd() * (asph_start + span * 0.5),
                Vec2::new(span + 0.8, DRIVEWAY_HALF_WIDTH * 2.0 + 0.4),
                facility.fwd(),
                asphalt_color,
            ));
        }

        self.road_layer
            .cpu_staging
            .extend(junction_asphalt_extras);

        for node in &graph.nodes {
            if matches!(node.rule, TrafficRule::Roundabout { .. }) {
                self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                    node.position,
                    node.radius * 2.0 + 0.6,
                    junction_asphalt_color,
                ));
            }
        }

        // 2c. Curved double yellow centerlines, dashed lane dividers, driveway markings & bay guide paths.
        for edge in &graph.edges {
            let start_node = &graph.nodes[edge.start_node];
            let end_node = &graph.nodes[edge.end_node];
            let start_r = start_node.radius;
            let end_r = end_node.radius;
            let continuous_start = node_arm_counts[edge.start_node] == 2
                && matches!(start_node.rule, TrafficRule::Yield { .. });
            let continuous_end = node_arm_counts[edge.end_node] == 2
                && matches!(end_node.rule, TrafficRule::Yield { .. });
            let mark_start = if continuous_start { 0.0 } else { start_r + 1.0 };
            let mark_end = if continuous_end {
                edge.length()
            } else {
                (edge.stop_line_distance(end_r) - 1.2).max(mark_start)
            };
            let mark_span = mark_end - mark_start;

            if mark_span > 2.0 {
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

            match end_node.rule {
                TrafficRule::Yield { .. } => {
                    if end_node.rule.yield_matches_road(edge.id) {
                        let stop_d = edge.stop_line_distance(end_r);
                        let stop_sample = edge.spline.sample_at_distance(stop_d);
                        let road_w = edge.total_width();
                        let seg_count = edge.lanes.len().max(1) * 2;
                        let seg_w = (road_w - 0.8) / seg_count as f32;
                        for s_idx in 0..seg_count {
                            let lateral = 0.4 + (s_idx as f32 + 0.5) * seg_w;
                            let seg_center = stop_sample.position + stop_sample.right * lateral;
                            self.road_layer.cpu_staging.push(QuadInstance::rect(
                                seg_center,
                                Vec2::new(0.85, seg_w * 0.68),
                                stop_sample.tangent,
                                [0.96, 0.78, 0.28, 0.94],
                            ));
                        }
                    }
                }
                _ => {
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
        }
        for (stub_idx, stub) in graph.expansion_stubs.iter().enumerate() {
            let start_r = graph.nodes[stub.node_id].radius;
            let mark_start = start_r + 1.4;
            let mark_end = stub.length();
            let mark_span = (mark_end - mark_start).max(1.0);
            let line_segs = ((mark_span / 4.5).ceil() as usize).clamp(4, 36);
            let line_step = mark_span / line_segs as f32;
            let mut prev = stub.spline.sample_at_distance(mark_start);
            for s in 1..=line_segs {
                let next = stub
                    .spline
                    .sample_at_distance(mark_start + s as f32 * line_step);
                let alpha = stub_fade((s as f32 - 0.5) / line_segs as f32);
                if alpha > 0.02 {
                    let mut col = centerline_color;
                    col[3] *= alpha;
                    for side in [-1.0f32, 1.0f32] {
                        let p0 = prev.position + prev.right * (0.28 * side);
                        let p1 = next.position + next.right * (0.28 * side);
                        let delta = p1 - p0;
                        let len = delta.length();
                        if len > 0.01 {
                            self.road_layer.cpu_staging.push(QuadInstance::rect(
                                (p0 + p1) * 0.5,
                                Vec2::new(len + 0.35, 0.24),
                                delta / len,
                                col,
                            ));
                        }
                    }
                }
                prev = next;
            }

            // Subtle amber frontier closure bar near the junction to show the stub is locked for later.
            let barrier_s = stub.spline.sample_at_distance(start_r + 2.4);
            let road_w = stub.total_width();
            for offset in [-road_w * 0.55, 0.0, road_w * 0.55] {
                self.road_layer.cpu_staging.push(QuadInstance::rect(
                    barrier_s.position + barrier_s.right * offset,
                    Vec2::new(0.75, (road_w * 0.42).max(1.2)),
                    barrier_s.tangent,
                    [0.92, 0.52, 0.22, 0.85],
                ));
            }
            if graph.nodes[stub.node_id].rule.yield_matches_stub(stub_idx) {
                let stop_s = stub
                    .spline
                    .sample_at_distance((start_r + 1.1).min(stub.length()));
                let seg_count = stub.lane_count.max(1) * 2;
                let seg_w = (road_w - 0.8) / seg_count as f32;
                for s_idx in 0..seg_count {
                    let lateral = 0.4 + (s_idx as f32 + 0.5) * seg_w;
                    let seg_center = stop_s.position - stop_s.right * lateral;
                    self.road_layer.cpu_staging.push(QuadInstance::rect(
                        seg_center,
                        Vec2::new(0.85, seg_w * 0.68),
                        stop_s.tangent,
                        [0.96, 0.78, 0.28, 0.94],
                    ));
                }
            }
        }

        if !graph.bridges.is_empty() {
            Self::push_bridge_railings(&mut self.road_layer.cpu_staging, &graph.bridges);
        }

        let draw_spline_dashes =
            |staging: &mut Vec<QuadInstance>, segs: &[Spline1D], color: [f32; 4], width: f32| {
                let dash_len = 2.0f32;
                let dash_gap = 2.4f32;
                let period = dash_len + dash_gap;
                for seg in segs {
                    let slen = seg.length();
                    let mut d = 0.8f32;
                    while d + 0.6 < slen {
                        let d1 = (d + dash_len).min(slen);
                        let p0 = seg.sample_at_distance(d).position;
                        let p1 = seg.sample_at_distance(d1).position;
                        let delta = p1 - p0;
                        let len = delta.length();
                        if len > 0.2 {
                            staging.push(QuadInstance::rect(
                                (p0 + p1) * 0.5,
                                Vec2::new(len, width),
                                delta / len,
                                color,
                            ));
                        }
                        d += period;
                    }
                }
            };

        for facility in &logistics.facilities {
            let dw_len = facility.driveway_length();
            let host_node = &graph.nodes[facility.host_node];
            let host_pos = host_node.position;
            let fwd = facility.fwd();
            let right = facility.right();

            let mark_start = (host_node.radius + 1.2).min(dw_len);
            if dw_len - mark_start > 1.0 {
                let span = dw_len - mark_start;
                let mid_d = 0.5 * (mark_start + dw_len);
                for &lat in &[-0.28f32, 0.28f32] {
                    self.road_layer.cpu_staging.push(QuadInstance::rect(
                        host_pos + fwd * mid_d + right * lat,
                        Vec2::new(span + 0.2, 0.24),
                        fwd,
                        centerline_color,
                    ));
                }
            }

            let stop_d = (host_node.radius + 1.2).min(dw_len - 1.0);
            if stop_d > 0.5 {
                self.road_layer.cpu_staging.push(QuadInstance::rect(
                    host_pos + fwd * stop_d - right * DRIVEWAY_LANE_OFFSET,
                    Vec2::new(0.7, DRIVEWAY_HALF_WIDTH - 0.7),
                    -fwd,
                    stop_bar_color,
                ));
            }

            let ac = facility.commodity.accent_rgb();
            let entry_dash_color = if facility.kind == FacilityKind::Destination {
                [0.92, 0.72, 0.28, 0.34]
            } else {
                [ac[0], ac[1], ac[2], 0.36]
            };
            let exit_dash_color = [0.56, 0.66, 0.78, 0.28];
            for (bay_idx, bay) in facility.bays.iter().enumerate() {
                draw_spline_dashes(
                    &mut self.road_layer.cpu_staging,
                    bay.entry_from_gate.segments(),
                    entry_dash_color,
                    0.26,
                );
                let exit_segs = bay.exit_to_gate.segments();
                let drawn_exit = if bay_idx == 0 {
                    exit_segs
                } else {
                    &exit_segs[..exit_segs.len().saturating_sub(2)]
                };
                draw_spline_dashes(
                    &mut self.road_layer.cpu_staging,
                    drawn_exit,
                    exit_dash_color,
                    0.24,
                );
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
                let attached_facilities = logistics
                    .facilities
                    .iter()
                    .filter(|f| f.host_node == node.id);
                match node.rule {
                    TrafficRule::Roundabout { .. } => unreachable!(),
                    TrafficRule::TrafficLight(_) => {
                        for &road_id in &node.incoming_roads {
                            let p = approach_marker_pos(graph, logistics, node, road_id);
                            self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                                p,
                                3.0,
                                [0.08, 0.10, 0.13, 1.0],
                            ));
                        }
                        for fac in attached_facilities {
                            let p = driveway_marker_pos(graph, node, fac);
                            self.road_layer.cpu_staging.push(QuadInstance::flat_disc(
                                p,
                                3.0,
                                [0.08, 0.10, 0.13, 1.0],
                            ));
                        }
                    }
                    TrafficRule::StopSign { .. } => {}
                    TrafficRule::Yield { .. } => {
                        for arm in node.rule.yield_arms().into_iter().flatten() {
                            match arm {
                                YieldArm::IncomingRoad(road_id) => {
                                    if node.incoming_roads.contains(&road_id) {
                                        let p = approach_marker_pos(graph, logistics, node, road_id);
                                        let edge = &graph.edges[road_id];
                                        let stop_d = edge.stop_line_distance(node.radius);
                                        let tang = edge.spline.sample_at_distance(stop_d).tangent;
                                        self.road_layer.cpu_staging.push(
                                            QuadInstance::yield_triangle(
                                                p,
                                                2.85,
                                                -tang,
                                                [0.95, 0.72, 0.20, 0.96],
                                            ),
                                        );
                                    }
                                }
                                YieldArm::ExpansionStub(stub_id) => {
                                    if let Some(stub) = graph.expansion_stubs.get(stub_id) {
                                        let stop_s = stub.spline.sample_at_distance(
                                            (node.radius + 1.2).min(stub.length()),
                                        );
                                        let road_w = stub.total_width();
                                        let p = stop_s.position - stop_s.right * (road_w + 2.0);
                                        self.road_layer.cpu_staging.push(
                                            QuadInstance::yield_triangle(
                                                p,
                                                2.85,
                                                stop_s.tangent,
                                                [0.95, 0.72, 0.20, 0.96],
                                            ),
                                        );
                                    }
                                }
                            }
                        }
                        for fac in attached_facilities {
                            let p = driveway_marker_pos(graph, node, fac);
                            self.road_layer.cpu_staging.push(QuadInstance::yield_triangle(
                                p,
                                2.45,
                                -fac.fwd(),
                                [0.90, 0.68, 0.22, 0.90],
                            ));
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
                    TrafficRule::StopSign { .. } => {}
                    TrafficRule::Yield { .. } => {
                        for arm in node.rule.yield_arms().into_iter().flatten() {
                            if let YieldArm::IncomingRoad(road_id) = arm {
                                if node.incoming_roads.contains(&road_id) {
                                    let p = approach_marker_pos(graph, logistics, node, road_id);
                                    let edge = &graph.edges[road_id];
                                    let stop_d = edge.stop_line_distance(node.radius);
                                    let tang = edge.spline.sample_at_distance(stop_d).tangent;
                                    self.road_layer.cpu_staging.push(QuadInstance::yield_triangle(
                                        p,
                                        2.85,
                                        -tang,
                                        [0.95, 0.72, 0.20, 0.96],
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        self.grid_layer.upload(ctx, BufferUsage::Dynamic);
        self.road_layer.upload(ctx, BufferUsage::Dynamic);
    }

    /// Emits a multi-tone layered tree silhouette (ground shadow + deep outer crown + sunlit inner foliage).
    #[inline]
    fn push_layered_tree(staging: &mut Vec<QuadInstance>, pos: Vec2, diam: f32, tone_shift: f32) {
        staging.push(QuadInstance::soft_disc(
            pos + Vec2::new(diam * 0.16, diam * 0.18),
            diam * 1.18,
            [0.025, 0.045, 0.048, 0.42],
        ));
        staging.push(QuadInstance::flat_disc(
            pos,
            diam,
            [0.088 + tone_shift * 0.02, 0.245 + tone_shift * 0.04, 0.168, 0.96],
        ));
        staging.push(QuadInstance::flat_disc(
            pos - Vec2::new(diam * 0.10, diam * 0.12),
            diam * 0.66,
            [0.145 + tone_shift * 0.03, 0.365 + tone_shift * 0.05, 0.215, 0.96],
        ));
        staging.push(QuadInstance::flat_disc(
            pos - Vec2::new(diam * 0.16, diam * 0.18),
            diam * 0.34,
            [0.240 + tone_shift * 0.04, 0.495 + tone_shift * 0.05, 0.275, 0.92],
        ));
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

        // 1b. Render winding river channel & shorelines cleanly above ground discs and below lots/roads.
        if let Some(ref river) = graph.river {
            Self::push_river_quads(staging, river);
        }

        // Pre-sample undirected road & expansion-stub polylines for fast road-clearance checks.
        let mut road_polylines: Vec<(Vec<Vec2>, f32)> = Vec::new();
        for edge in &graph.edges {
            if edge.start_node < edge.end_node {
                let pts: Vec<Vec2> = (0..=12)
                    .map(|i| edge.spline.sample_at_t(i as f32 / 12.0).position)
                    .collect();
                road_polylines.push((pts, edge.total_width()));
            }
        }
        for stub in &graph.expansion_stubs {
            let pts: Vec<Vec2> = (0..=10)
                .map(|i| stub.spline.sample_at_t(i as f32 / 10.0).position)
                .collect();
            road_polylines.push((pts, stub.total_width()));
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

        // 2. Place varied architectural blocks & pocket parks aligned cleanly along curved roads.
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

                    let on_bridge = edge
                        .bridge
                        .is_some_and(|span| d >= span.start_dist - 4.0 && d <= span.end_dist + 4.0);
                    if !on_bridge && rng.next_f32() < 0.80 {
                        let sample = edge.spline.sample_at_distance(d);
                        let setback = road_w + 1.8 + gap + lot_d * 0.5;
                        let center = sample.position + sample.right * (side * setback);
                        let hw = lot_w * 0.5;
                        let hd = lot_d * 0.5;
                        let bound_r = (hw * hw + hd * hd).sqrt();

                        // Check center and all 4 corners against roads/nodes, facilities, river, and lots.
                        let corners = [
                            center,
                            center + sample.tangent * hw + sample.right * hd,
                            center + sample.tangent * hw - sample.right * hd,
                            center - sample.tangent * hw + sample.right * hd,
                            center - sample.tangent * hw - sample.right * hd,
                        ];
                        let clear_river = graph.river.as_ref().is_none_or(|r| {
                            r.clears_point(center, r.half_width + bound_r + 3.5)
                                && corners
                                    .iter()
                                    .all(|&c| r.clears_point(c, r.half_width + 4.5))
                        });
                        let clear_roads =
                            clear_river && corners.iter().all(|&c| is_point_clear_of_roads(c, 3.2));
                        let clear_facilities = clear_roads && !logistics.overlaps_pad(center, bound_r);
                        let clear_lots = clear_facilities
                            && placed_lots.iter().all(|&(lc, lr)| {
                                let min_sep = (bound_r + lr) * 0.84 + 2.0;
                                center.distance_squared(lc) >= min_sep * min_sep
                            });

                        if clear_lots {
                            placed_lots.push((center, bound_r));
                            let roll = rng.next_f32();
                            let tone = rng.range_f32(-0.5, 1.0);
                            if roll < 0.30 {
                                // Stepped Commercial Tower with parapet rim & rooftop mechanical fans.
                                staging.push(QuadInstance::rotated_tile(
                                    center + Vec2::new(1.3, 1.5),
                                    Vec2::new(lot_w + 0.6, lot_d + 0.6),
                                    sample.tangent,
                                    [0.025, 0.036, 0.056, 0.44],
                                    0.0,
                                ));
                                staging.push(QuadInstance::rotated_tile(
                                    center,
                                    Vec2::new(lot_w, lot_d),
                                    sample.tangent,
                                    [0.112, 0.148, 0.204, 0.96],
                                    0.45,
                                ));
                                if lot_w > 12.0 && lot_d > 10.5 {
                                    staging.push(QuadInstance::rotated_tile(
                                        center,
                                        Vec2::new(lot_w * 0.62, lot_d * 0.60),
                                        sample.tangent,
                                        [0.152, 0.198, 0.268, 0.98],
                                        0.30,
                                    ));
                                    staging.push(QuadInstance::rotated_tile(
                                        center + sample.tangent * (lot_w * 0.10),
                                        Vec2::new(lot_w * 0.26, lot_d * 0.34),
                                        sample.tangent,
                                        [0.24, 0.40, 0.56, 0.85],
                                        0.20,
                                    ));
                                    staging.push(QuadInstance::flat_disc(
                                        center - sample.tangent * (lot_w * 0.16),
                                        (lot_d * 0.18).clamp(1.6, 2.6),
                                        [0.32, 0.39, 0.48, 0.92],
                                    ));
                                }
                            } else if roll < 0.58 {
                                // Gabled Townhouse / Villa Roof with warm ridge trim & skylights.
                                let roof_base = if roll < 0.44 {
                                    [0.165, 0.146, 0.188, 0.96]
                                } else {
                                    [0.128, 0.166, 0.214, 0.96]
                                };
                                let roof_sun = if roll < 0.44 {
                                    [0.215, 0.175, 0.208, 0.96]
                                } else {
                                    [0.158, 0.206, 0.266, 0.96]
                                };
                                staging.push(QuadInstance::rotated_tile(
                                    center + Vec2::new(1.2, 1.4),
                                    Vec2::new(lot_w + 0.5, lot_d + 0.5),
                                    sample.tangent,
                                    [0.025, 0.036, 0.056, 0.42],
                                    0.0,
                                ));
                                staging.push(QuadInstance::rotated_tile(
                                    center,
                                    Vec2::new(lot_w, lot_d),
                                    sample.tangent,
                                    roof_base,
                                    0.38,
                                ));
                                staging.push(QuadInstance::rect(
                                    center - sample.right * (lot_d * 0.20),
                                    Vec2::new(lot_w * 0.86, lot_d * 0.38),
                                    sample.tangent,
                                    roof_sun,
                                ));
                                staging.push(QuadInstance::rect(
                                    center,
                                    Vec2::new(lot_w * 0.86, 0.55),
                                    sample.tangent,
                                    [0.34, 0.38, 0.44, 0.72],
                                ));
                            } else if roll < 0.79 {
                                // Courtyard Campus Block with garden patio and layered tree.
                                staging.push(QuadInstance::rotated_tile(
                                    center + Vec2::new(1.2, 1.4),
                                    Vec2::new(lot_w + 0.5, lot_d + 0.5),
                                    sample.tangent,
                                    [0.025, 0.036, 0.056, 0.40],
                                    0.0,
                                ));
                                staging.push(QuadInstance::rotated_tile(
                                    center,
                                    Vec2::new(lot_w, lot_d),
                                    sample.tangent,
                                    [0.105, 0.148, 0.172, 0.94],
                                    0.32,
                                ));
                                let wing_pos = center - sample.tangent * (lot_w * 0.18);
                                staging.push(QuadInstance::rotated_tile(
                                    wing_pos,
                                    Vec2::new(lot_w * 0.54, lot_d * 0.82),
                                    sample.tangent,
                                    [0.144, 0.188, 0.246, 0.96],
                                    0.28,
                                ));
                                let patio_pos = center + sample.tangent * (lot_w * 0.26);
                                Self::push_layered_tree(
                                    staging,
                                    patio_pos,
                                    (lot_d * 0.42).clamp(3.2, 5.2),
                                    tone,
                                );
                            } else {
                                // Roadside Pocket Park with lawn tiers, stone path & multi-tone trees.
                                staging.push(QuadInstance::rotated_tile(
                                    center,
                                    Vec2::new(lot_w, lot_d),
                                    sample.tangent,
                                    [0.090, 0.168, 0.145, 0.94],
                                    0.28,
                                ));
                                staging.push(QuadInstance::rotated_tile(
                                    center,
                                    Vec2::new(lot_w * 0.82, lot_d * 0.78),
                                    sample.tangent,
                                    [0.114, 0.214, 0.170, 0.94],
                                    0.15,
                                ));
                                staging.push(QuadInstance::rect(
                                    center,
                                    Vec2::new(lot_w * 0.78, 1.3),
                                    sample.tangent,
                                    [0.24, 0.28, 0.34, 0.58],
                                ));
                                let tree_offset = sample.tangent * (lot_w * 0.22);
                                let tree_lat = sample.right * (lot_d * 0.20);
                                let td = (lot_d * 0.38).clamp(3.0, 5.0);
                                Self::push_layered_tree(
                                    staging,
                                    center + tree_offset + tree_lat,
                                    td,
                                    tone,
                                );
                                Self::push_layered_tree(
                                    staging,
                                    center - tree_offset - tree_lat,
                                    td * 0.88,
                                    tone * 0.5,
                                );
                            }
                        }
                    }
                    d += step;
                }
            }
        }

        // 3. Scatter lush interior/perimeter greenbelt parks with fountains & clustered layered trees.
        let (bmin, bmax) = graph.world_bounds();
        for p_idx in 0..90 {
            let cx = rng.range_f32(bmin.x + 28.0, bmax.x - 28.0);
            let cy = rng.range_f32(bmin.y + 28.0, bmax.y - 28.0);
            let center = Vec2::new(cx, cy);
            let diam = rng.range_f32(15.0, 26.0);
            let rad = diam * 0.5;
            let clear_river = graph
                .river
                .as_ref()
                .is_none_or(|r| r.clears_point(center, r.half_width + rad + 5.0));
            if clear_river
                && is_point_clear_of_roads(center, rad + 4.0)
                && !logistics.overlaps_pad(center, rad)
                && placed_lots
                    .iter()
                    .all(|&(lc, lr)| center.distance_squared(lc) >= (rad + lr + 3.0).powi(2))
            {
                placed_lots.push((center, rad));
                staging.push(QuadInstance::flat_disc(
                    center,
                    diam,
                    [0.088, 0.162, 0.145, 0.90],
                ));
                staging.push(QuadInstance::flat_disc(
                    center,
                    diam * 0.68,
                    [0.118, 0.214, 0.175, 0.92],
                ));
                if p_idx % 3 == 0 && diam > 19.0 {
                    // Park stone plaza + calm turquoise fountain basin
                    staging.push(QuadInstance::flat_disc(
                        center,
                        4.8,
                        [0.24, 0.28, 0.34, 0.92],
                    ));
                    staging.push(QuadInstance::flat_disc(
                        center,
                        3.0,
                        [0.12, 0.42, 0.58, 0.94],
                    ));
                }
                let tree_count = if diam > 20.0 { 4 } else { 3 };
                let base_ang = rng.range_f32(0.0, std::f32::consts::TAU);
                for ti in 0..tree_count {
                    let ang = base_ang
                        + ti as f32 * (std::f32::consts::TAU / tree_count as f32)
                        + rng.range_f32(-0.35, 0.35);
                    let dist_r = rad * rng.range_f32(0.38, 0.64);
                    let tpos = center + Vec2::new(ang.cos(), ang.sin()) * dist_r;
                    let td = rng.range_f32(3.6, 5.4);
                    Self::push_layered_tree(staging, tpos, td, rng.range_f32(-0.4, 1.0));
                }
            }
        }

        // 4. Scatter standalone shade trees in remaining grassy open pockets.
        for _ in 0..75 {
            let cx = rng.range_f32(bmin.x + 22.0, bmax.x - 22.0);
            let cy = rng.range_f32(bmin.y + 22.0, bmax.y - 22.0);
            let center = Vec2::new(cx, cy);
            let diam = rng.range_f32(4.4, 6.8);
            let rad = diam * 0.5;
            let clear_river = graph
                .river
                .as_ref()
                .is_none_or(|r| r.clears_point(center, r.half_width + rad + 5.0));
            if clear_river
                && is_point_clear_of_roads(center, rad + 4.0)
                && !logistics.overlaps_pad(center, rad + 2.0)
                && placed_lots
                    .iter()
                    .all(|&(lc, lr)| center.distance_squared(lc) >= (rad + lr + 2.5).powi(2))
            {
                placed_lots.push((center, rad + 1.0));
                Self::push_layered_tree(staging, center, diam, rng.range_f32(-0.4, 1.0));
            }
        }
    }

    /// Emits layered shoreline embankment, sandy shore, shallow water edge,
    /// deep river channel, shore stones, and crisp flow ripples into GPU Layer 1.
    fn push_river_quads(staging: &mut Vec<QuadInstance>, river: &River) {
        if river.points.len() < 2 {
            return;
        }
        let grass_berm = [0.095, 0.165, 0.140, 0.88];
        let bank_color = [0.162, 0.178, 0.172, 0.92];
        let shallow_color = [0.068, 0.252, 0.368, 0.96];
        let deep_color = [0.048, 0.312, 0.478, 1.0];
        let current_color = [0.082, 0.415, 0.602, 0.72];
        let shimmer_color = [0.24, 0.66, 0.86, 0.42];
        let foam_color = [0.58, 0.86, 0.96, 0.36];
        let overlap = (river.width * 0.24).max(4.5);

        for (seg_idx, win) in river.points.windows(2).enumerate() {
            let a = win[0];
            let b = win[1];
            let delta = b - a;
            let len = delta.length();
            if len < 0.05 {
                continue;
            }
            let dir = delta / len;
            let right = Vec2::new(-dir.y, dir.x);
            let mid = (a + b) * 0.5;
            let seg_w = len + overlap;

            staging.push(QuadInstance::rect(
                mid,
                Vec2::new(seg_w, river.width + 15.0),
                dir,
                grass_berm,
            ));
            staging.push(QuadInstance::rect(
                mid,
                Vec2::new(seg_w, river.width + 9.2),
                dir,
                bank_color,
            ));
            staging.push(QuadInstance::rect(
                mid,
                Vec2::new(seg_w, river.width + 3.4),
                dir,
                shallow_color,
            ));
            staging.push(QuadInstance::rect(
                mid,
                Vec2::new(seg_w, river.width),
                dir,
                deep_color,
            ));
            staging.push(QuadInstance::rect(
                mid,
                Vec2::new(seg_w, river.width * 0.48),
                dir,
                current_color,
            ));

            // Alternating mid-stream current streaks & soft white water ripples
            if seg_idx % 2 == 0 {
                let lat = match seg_idx % 6 {
                    0 => river.width * 0.14,
                    2 => -river.width * 0.17,
                    _ => 0.0,
                };
                staging.push(QuadInstance::rect(
                    mid + right * lat,
                    Vec2::new(len * 0.78, 1.5),
                    dir,
                    shimmer_color,
                ));
            }
            if seg_idx % 4 == 1 {
                let side_sign = if seg_idx % 8 == 1 { 1.0 } else { -1.0 };
                staging.push(QuadInstance::rect(
                    mid + right * (side_sign * river.width * 0.36),
                    Vec2::new(len * 0.52, 0.9),
                    dir,
                    foam_color,
                ));
            }
            // Occasional mossy riverbank stones & boulders tucked on shore margins
            if seg_idx % 5 == 2 {
                let side_sign = if seg_idx % 10 == 2 { -1.0 } else { 1.0 };
                let stone_pos = mid + right * (side_sign * (river.half_width + 2.6));
                staging.push(QuadInstance::flat_disc(
                    stone_pos,
                    3.2,
                    [0.24, 0.27, 0.30, 0.92],
                ));
                staging.push(QuadInstance::flat_disc(
                    stone_pos + dir * 2.4 + right * (side_sign * 0.7),
                    2.0,
                    [0.20, 0.24, 0.26, 0.90],
                ));
            }
        }
    }

    /// Emits water drop shadows, concrete/stone riverbank abutments, and bridge deck slabs into Layer 2.
    fn push_bridge_structures(staging: &mut Vec<QuadInstance>, bridges: &[Bridge]) {
        let shadow_color = [0.02, 0.05, 0.09, 0.44];
        let deck_color = [0.32, 0.37, 0.45, 1.0];
        let abutment_base_color = [0.27, 0.32, 0.40, 1.0];
        let abutment_cap_color = [0.44, 0.50, 0.58, 1.0];

        for bridge in bridges {
            let span = bridge.end_dist - bridge.start_dist;
            if span < 1.0 {
                continue;
            }
            let segments = ((span / 4.2).ceil() as usize).clamp(4, 40);
            let seg_len = span / segments as f32;
            let deck_w = bridge.half_width * 2.0 + 3.2;

            // Subtle shadow thrown onto river below bridge deck.
            let shadow_start = (bridge.start_dist + 1.5).min(bridge.end_dist);
            let shadow_end = (bridge.end_dist - 1.5).max(shadow_start);
            if shadow_end - shadow_start > 1.0 {
                let shadow_step = (shadow_end - shadow_start) / segments as f32;
                let mut prev = bridge.spline.sample_at_distance(shadow_start);
                for s in 1..=segments {
                    let next = bridge
                        .spline
                        .sample_at_distance(shadow_start + s as f32 * shadow_step);
                    let delta = next.position - prev.position;
                    let len = delta.length();
                    if len > 0.01 {
                        staging.push(QuadInstance::rect(
                            (prev.position + next.position) * 0.5 + Vec2::new(3.2, 4.2),
                            Vec2::new(len + 1.2, deck_w + 1.0),
                            delta / len,
                            shadow_color,
                        ));
                    }
                    prev = next;
                }
            }

            // Stone/concrete riverbank abutments anchoring both ends of the bridge onto dry banks.
            for &abut_d in &[bridge.start_dist, bridge.end_dist] {
                let abut = bridge.spline.sample_at_distance(abut_d);
                staging.push(QuadInstance::rect(
                    abut.position,
                    Vec2::new(5.6, bridge.half_width * 2.0 + 5.8),
                    abut.tangent,
                    abutment_base_color,
                ));
                staging.push(QuadInstance::rect(
                    abut.position,
                    Vec2::new(3.8, bridge.half_width * 2.0 + 4.4),
                    abut.tangent,
                    abutment_cap_color,
                ));
            }

            // Structural deck slab beneath asphalt and markings.
            let mut prev = bridge.spline.sample_at_distance(bridge.start_dist);
            for s in 1..=segments {
                let next = bridge
                    .spline
                    .sample_at_distance(bridge.start_dist + s as f32 * seg_len);
                let delta = next.position - prev.position;
                let len = delta.length();
                if len > 0.01 {
                    staging.push(QuadInstance::rect(
                        (prev.position + next.position) * 0.5,
                        Vec2::new(len + 1.2, deck_w),
                        delta / len,
                        deck_color,
                    ));
                }
                prev = next;
            }
        }
    }

    /// Emits bridge side parapets/guardrails and rhythmic structural railing posts into Layer 2.
    fn push_bridge_railings(staging: &mut Vec<QuadInstance>, bridges: &[Bridge]) {
        let rail_color = [0.66, 0.74, 0.84, 0.96];
        let post_color = [0.84, 0.90, 0.96, 1.0];

        for bridge in bridges {
            let span = bridge.end_dist - bridge.start_dist;
            if span < 1.0 {
                continue;
            }
            let rail_offset = bridge.half_width + 0.85;
            let segments = ((span / 4.2).ceil() as usize).clamp(4, 40);
            let seg_len = span / segments as f32;

            let mut prev = bridge.spline.sample_at_distance(bridge.start_dist);
            for s in 1..=segments {
                let next = bridge
                    .spline
                    .sample_at_distance(bridge.start_dist + s as f32 * seg_len);
                for &side in &[-1.0f32, 1.0f32] {
                    let p0 = prev.position + prev.right * (side * rail_offset);
                    let p1 = next.position + next.right * (side * rail_offset);
                    let delta = p1 - p0;
                    let len = delta.length();
                    if len > 0.01 {
                        staging.push(QuadInstance::rect(
                            (p0 + p1) * 0.5,
                            Vec2::new(len + 0.85, 0.95),
                            delta / len,
                            rail_color,
                        ));
                    }
                }
                prev = next;
            }

            // Abutment end posts and evenly spaced bridge parapet stanchions.
            let post_intervals = ((span / 9.5).round() as usize).max(2);
            for p_idx in 0..=post_intervals {
                let d = bridge.start_dist + span * p_idx as f32 / post_intervals as f32;
                let s = bridge.spline.sample_at_distance(d);
                let is_end = p_idx == 0 || p_idx == post_intervals;
                let post_size = if is_end {
                    Vec2::new(2.2, 2.0)
                } else {
                    Vec2::new(1.3, 1.35)
                };
                for &side in &[-1.0f32, 1.0f32] {
                    staging.push(QuadInstance::rect(
                        s.position + s.right * (side * rail_offset),
                        post_size,
                        s.tangent,
                        post_color,
                    ));
                }
            }
        }
    }

    /// Rebuilds the single per-frame dynamic GPU instance buffer (hover highlight, live
    /// traffic signal lights, Farm/Market emblems & bay progress, and all vehicles).
    #[allow(clippy::too_many_arguments)]
    fn rebuild_dynamic_layer(
        &mut self,
        ctx: &mut dyn RenderingBackend,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        sim: &TrafficSimulation,
        hovered_node: Option<NodeId>,
        inspected_node: Option<NodeId>,
        highlighted_facility: Option<FacilityId>,
        selected_tool: Option<TrafficRuleKind>,
        path_editor: Option<PathEditorRenderView<'_>>,
        yield_preview: YieldPlacementPreview,
    ) {
        self.dynamic_layer.cpu_staging.clear();

        let push_yield_arm_highlight =
            |staging: &mut Vec<QuadInstance>, node_id: NodeId, arm: YieldArm, hovered: bool| {
                let Some(node) = graph.nodes.get(node_id) else {
                    return;
                };
                let ribbon_col = if hovered {
                    [0.96, 0.74, 0.26, 0.36]
                } else {
                    [0.96, 0.74, 0.26, 0.14]
                };
                let preview_col = [0.98, 0.82, 0.34, 0.94];
                match arm {
                    YieldArm::IncomingRoad(road_id) => {
                        let Some(edge) = graph.edges.get(road_id) else {
                            return;
                        };
                        let start_r = graph.nodes[edge.start_node].radius;
                        let road_w = edge.total_width();
                        let end_d = (edge.length() - node.radius).max(start_r + 1.0);
                        let start_d = (end_d - 32.0).max(start_r + 0.5);
                        let segs = 8usize;
                        let step = (end_d - start_d) / segs as f32;
                        if step > 0.2 {
                            let mut prev = edge.spline.sample_at_distance(start_d);
                            for s in 1..=segs {
                                let next = edge.spline.sample_at_distance(start_d + s as f32 * step);
                                let delta = next.position - prev.position;
                                let len = delta.length();
                                if len > 0.01 {
                                    staging.push(QuadInstance::rect(
                                        (prev.position + next.position) * 0.5,
                                        Vec2::new(len + 0.4, road_w * 2.1),
                                        delta / len,
                                        ribbon_col,
                                    ));
                                }
                                prev = next;
                            }
                        }
                        if hovered {
                            let stop_d = edge.stop_line_distance(node.radius);
                            let stop_s = edge.spline.sample_at_distance(stop_d);
                            let seg_count = edge.lanes.len().max(1) * 2;
                            let seg_w = (road_w - 0.8) / seg_count as f32;
                            for s_idx in 0..seg_count {
                                let lateral = 0.4 + (s_idx as f32 + 0.5) * seg_w;
                                staging.push(QuadInstance::rect(
                                    stop_s.position + stop_s.right * lateral,
                                    Vec2::new(0.9, seg_w * 0.68),
                                    stop_s.tangent,
                                    preview_col,
                                ));
                            }
                            let p = approach_marker_pos(graph, logistics, node, road_id);
                            staging.push(QuadInstance::flat_disc(p, 2.2, preview_col));
                        }
                    }
                    YieldArm::ExpansionStub(stub_id) => {
                        let Some(stub) = graph.expansion_stubs.get(stub_id) else {
                            return;
                        };
                        let road_w = stub.total_width();
                        let start_d = node.radius;
                        let end_d = (start_d + 26.0).min(stub.length());
                        let segs = 6usize;
                        let step = (end_d - start_d) / segs as f32;
                        if step > 0.2 {
                            let mut prev = stub.spline.sample_at_distance(start_d);
                            for s in 1..=segs {
                                let next = stub.spline.sample_at_distance(start_d + s as f32 * step);
                                let delta = next.position - prev.position;
                                let len = delta.length();
                                if len > 0.01 {
                                    staging.push(QuadInstance::rect(
                                        (prev.position + next.position) * 0.5,
                                        Vec2::new(len + 0.4, road_w * 2.1),
                                        delta / len,
                                        ribbon_col,
                                    ));
                                }
                                prev = next;
                            }
                        }
                        if hovered {
                            let stop_s = stub
                                .spline
                                .sample_at_distance((node.radius + 1.1).min(stub.length()));
                            let seg_count = stub.lane_count.max(1) * 2;
                            let seg_w = (road_w - 0.8) / seg_count as f32;
                            for s_idx in 0..seg_count {
                                let lateral = 0.4 + (s_idx as f32 + 0.5) * seg_w;
                                staging.push(QuadInstance::rect(
                                    stop_s.position - stop_s.right * lateral,
                                    Vec2::new(0.9, seg_w * 0.68),
                                    stop_s.tangent,
                                    preview_col,
                                ));
                            }
                            let p = stop_s.position - stop_s.right * (road_w + 2.0);
                            staging.push(QuadInstance::flat_disc(p, 2.2, preview_col));
                        }
                    }
                }
            };

        if path_editor.is_none() {
            if let Some(insp_id) = inspected_node {
                if let Some(node) = graph.nodes.get(insp_id) {
                    self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                        node.position,
                        node.radius * 2.65,
                        [0.42, 0.82, 0.98, 0.86],
                        1.0,
                    ));
                }
            }

            if let Some(pending_id) = yield_preview.pending_node {
                if let Some(node) = graph.nodes.get(pending_id) {
                    self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                        node.position,
                        node.radius * 2.55,
                        [0.96, 0.74, 0.26, 0.88],
                        1.0,
                    ));
                    let hovered_pair = yield_preview
                        .hovered_arm
                        .filter(|(nid, _)| *nid == pending_id)
                        .map(|(_, h)| (h, graph.opposite_yield_arm(pending_id, h)));
                    for arm in graph.node_yield_arms(pending_id) {
                        let is_hovered =
                            hovered_pair.is_some_and(|(a, b)| arm == a || b == Some(arm));
                        push_yield_arm_highlight(
                            &mut self.dynamic_layer.cpu_staging,
                            pending_id,
                            arm,
                            is_hovered,
                        );
                    }
                }
            } else if let Some((arm_node_id, arm)) = yield_preview.hovered_arm {
                if let Some(node) = graph.nodes.get(arm_node_id) {
                    self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                        node.position,
                        node.radius * 2.55,
                        [0.96, 0.74, 0.26, 0.88],
                        1.0,
                    ));
                    push_yield_arm_highlight(
                        &mut self.dynamic_layer.cpu_staging,
                        arm_node_id,
                        arm,
                        true,
                    );
                    if let Some(opposite) = graph.opposite_yield_arm(arm_node_id, arm) {
                        push_yield_arm_highlight(
                            &mut self.dynamic_layer.cpu_staging,
                            arm_node_id,
                            opposite,
                            true,
                        );
                    }
                }
            }
        }

        // 1. Optional path-editor overlays, facility route & tile highlight, or road intersection tool ring.
        if let Some(pe) = path_editor {
            push_path_editor_overlays(&mut self.dynamic_layer.cpu_staging, graph, pe);
        } else if let Some(fid) = highlighted_facility {
            push_facility_route_overlays(&mut self.dynamic_layer.cpu_staging, graph, logistics, fid);
            if let Some(fac) = logistics.facilities.get(fid) {
                let ac = fac.commodity.accent_rgb();
                let hl_col = [ac[0], ac[1], ac[2], 0.22];
                self.dynamic_layer.cpu_staging.push(QuadInstance::rotated_tile(
                    fac.block_center,
                    Vec2::splat(fac.block_size + 2.5),
                    fac.fwd(),
                    hl_col,
                    1.0,
                ));
            }
        } else if let Some(node_id) = hovered_node {
            let already_yield_highlighted = yield_preview.pending_node == Some(node_id)
                || yield_preview.hovered_arm.is_some_and(|(hn, _)| hn == node_id);
            if !already_yield_highlighted {
                if let Some(node) = graph.nodes.get(node_id) {
                    let (ring_diam, ring_col) = match selected_tool {
                        Some(TrafficRuleKind::Yield) if !graph.supports_yield(node_id) => {
                            (node.radius * 2.55, [0.90, 0.32, 0.32, 0.80])
                        }
                        Some(TrafficRuleKind::Yield) => {
                            (node.radius * 2.55, [0.96, 0.74, 0.26, 0.90])
                        }
                        Some(kind) if node.rule.kind() == kind => {
                            (node.radius * 2.55, [0.55, 0.62, 0.72, 0.45])
                        }
                        Some(TrafficRuleKind::Roundabout) => (
                            roundabout_outer_radius(node.base_radius) * 2.25,
                            [0.36, 0.78, 0.98, 0.90],
                        ),
                        Some(TrafficRuleKind::TrafficLight) => {
                            (node.radius * 2.55, [0.28, 0.92, 0.54, 0.90])
                        }
                        Some(TrafficRuleKind::StopSign) => {
                            (node.radius * 2.55, [0.94, 0.36, 0.36, 0.90])
                        }
                        None => (node.radius * 2.55, [0.36, 0.78, 0.98, 0.56]),
                    };
                    self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                        node.position,
                        ring_diam,
                        ring_col,
                        1.0, // Ring mode in fragment shader
                    ));
                }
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
                        let p = approach_marker_pos(graph, logistics, node, road_id);
                        self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                            p,
                            2.05,
                            color,
                            0.0,
                        ));
                    }
                    for fac in logistics.facilities.iter().filter(|f| f.host_node == node.id) {
                        let axis = node.axis_for_approach(-fac.fwd());
                        let color = phase_color(light.signal_for_axis(axis));
                        let p = driveway_marker_pos(graph, node, fac);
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

        // 3. Live Farm, Processor, Market & Train Station emblems, inventory/input pips, and bay progress bars.
        for facility in &logistics.facilities {
            let half = facility.block_size * 0.5;
            let fwd = facility.fwd();
            let right = facility.right();
            let pulse = facility.activity_pulse;
            let ac = facility.commodity.accent_rgb();

            let wing_start_x = 12.8f32;
            let wing_end_x = half - 2.4;
            let wing_w = (wing_end_x - wing_start_x).max(8.0);
            let wing_cx = 0.5 * (wing_start_x + wing_end_x);

            let push_pip_grid = |staging: &mut Vec<QuadInstance>,
                                 box_cx: f32,
                                 box_cy: f32,
                                 max_span_x: f32,
                                 max_span_y: f32,
                                 count: u32,
                                 cap: u32,
                                 commodity: CommodityKind| {
                let slot_count = cap.max(count).max(1);
                let (cols, dx, dy, diam, start_x, start_y) = if slot_count <= 24 {
                    let cols = 4u32.min(slot_count);
                    let rows = slot_count.div_ceil(4);
                    let dx = (max_span_x / (cols.saturating_sub(1).max(1) as f32)).min(3.8);
                    let dy = (max_span_y / (rows.saturating_sub(1).max(1) as f32)).min(4.2);
                    let start_x = box_cx - 0.5 * (cols - 1) as f32 * dx;
                    let start_y = box_cy - 0.5 * (rows - 1) as f32 * dy;
                    let diam = dx.min(dy).clamp(1.6, 2.9);
                    (cols, dx, dy, diam, start_x, start_y)
                } else {
                    let cols = ((slot_count as f32 * (max_span_x / max_span_y.max(1.0)))
                        .sqrt()
                        .ceil() as u32)
                        .clamp(4, 8);
                    let rows = slot_count.div_ceil(cols);
                    let dx = max_span_x / (cols - 1).max(1) as f32;
                    let dy = (max_span_y / (rows - 1).max(1) as f32).min(dx * 1.15);
                    let diam = (dx.min(dy) * 0.74).clamp(1.2, 2.2);
                    let start_x = box_cx - 0.5 * (cols - 1) as f32 * dx;
                    let start_y = box_cy - 0.5 * (rows - 1) as f32 * dy;
                    (cols, dx, dy, diam, start_x, start_y)
                };
                let c = commodity.accent_rgb();
                for i in 0..count.min(96) {
                    let col = (i % cols) as f32;
                    let row = (i / cols) as f32;
                    let pip_pos =
                        facility.to_world(Vec2::new(start_x + col * dx, start_y + row * dy));
                    staging.push(QuadInstance::commodity_glyph(
                        pip_pos,
                        diam * 1.05,
                        fwd,
                        [(c[0] * 1.1).min(1.0), (c[1] * 1.1).min(1.0), (c[2] * 1.1).min(1.0), 0.98],
                        commodity,
                    ));
                }
            };

            match facility.kind {
                FacilityKind::Source => {
                    let zone_h = (half - 4.0).max(10.0);
                    let zone_cy = 1.2 + zone_h * 0.5;
                    let emblem_pos = facility.to_world(Vec2::new(wing_cx, zone_cy));
                    if pulse > 0.02 {
                        self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                            emblem_pos,
                            15.2 + pulse * 4.5,
                            [ac[0], ac[1], ac[2], 0.24 + pulse * 0.42],
                            1.0,
                        ));
                    }
                    self.dynamic_layer.cpu_staging.push(QuadInstance::commodity_glyph(
                        emblem_pos,
                        11.5,
                        Vec2::new(0.0, -1.0),
                        [ac[0], ac[1], ac[2], 0.96],
                        facility.commodity,
                    ));

                    push_pip_grid(
                        &mut self.dynamic_layer.cpu_staging,
                        wing_cx,
                        -zone_cy,
                        (wing_w - 3.6).max(8.0),
                        (zone_h - 4.2).max(10.0),
                        facility.inventory,
                        facility.max_inventory,
                        facility.commodity,
                    );
                }
                FacilityKind::Processor => {
                    let in_zone_h = (half - 8.0).max(10.0);
                    let in_zone_cy = 5.2 + in_zone_h * 0.5;
                    let inputs = facility.recipe.map(|r| r.inputs).unwrap_or([None, None]);

                    // Render input buffer tray pips (1 or 2 slots) in the +Y rear wing.
                    if let (Some(i0), Some(i1)) = (inputs[0], inputs[1]) {
                        let sub_w = (wing_w - 1.4) * 0.5;
                        push_pip_grid(
                            &mut self.dynamic_layer.cpu_staging,
                            wing_start_x + sub_w * 0.5,
                            in_zone_cy,
                            (sub_w - 2.0).max(5.0),
                            (in_zone_h - 3.2).max(8.0),
                            facility.input_inventories[0],
                            facility.max_input_inventory,
                            i0.commodity,
                        );
                        push_pip_grid(
                            &mut self.dynamic_layer.cpu_staging,
                            wing_end_x - sub_w * 0.5,
                            in_zone_cy,
                            (sub_w - 2.0).max(5.0),
                            (in_zone_h - 3.2).max(8.0),
                            facility.input_inventories[1],
                            facility.max_input_inventory,
                            i1.commodity,
                        );
                    } else if let Some(i0) = inputs[0] {
                        push_pip_grid(
                            &mut self.dynamic_layer.cpu_staging,
                            wing_cx,
                            in_zone_cy,
                            (wing_w - 3.6).max(8.0),
                            (in_zone_h - 3.2).max(8.0),
                            facility.input_inventories[0],
                            facility.max_input_inventory,
                            i0.commodity,
                        );
                    }

                    // Central assembler core emblem between input and output wings.
                    let emblem_pos = facility.to_world(Vec2::new(wing_cx, 0.0));
                    if pulse > 0.02 {
                        self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                            emblem_pos,
                            11.5 + pulse * 4.5,
                            [ac[0], ac[1], ac[2], 0.28 + pulse * 0.48],
                            1.0,
                        ));
                    }
                    self.dynamic_layer.cpu_staging.push(QuadInstance::commodity_glyph(
                        emblem_pos,
                        8.4,
                        Vec2::new(0.0, -1.0),
                        [ac[0], ac[1], ac[2], 0.98],
                        facility.commodity,
                    ));

                    // Render crafted output inventory pips in the -Y rear wing.
                    push_pip_grid(
                        &mut self.dynamic_layer.cpu_staging,
                        wing_cx,
                        -in_zone_cy,
                        (wing_w - 3.6).max(8.0),
                        (in_zone_h - 3.2).max(8.0),
                        facility.inventory,
                        facility.max_inventory,
                        facility.commodity,
                    );
                }
                FacilityKind::Destination => {
                    let emblem_pos = if facility.commodity == CommodityKind::Block {
                        let rail_band = 10.5f32;
                        let plat_end_x = (wing_end_x - rail_band).max(wing_start_x + 4.0);
                        let plat_cx = 0.5 * (wing_start_x + plat_end_x);
                        facility.to_world(Vec2::new(plat_cx, 0.0))
                    } else {
                        facility.to_world(Vec2::new(wing_cx, 0.0))
                    };
                    if pulse > 0.02 {
                        self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                            emblem_pos,
                            16.5 + pulse * 7.5,
                            [ac[0], ac[1], ac[2], pulse * 0.56],
                            1.0,
                        ));
                    }
                    self.dynamic_layer.cpu_staging.push(QuadInstance::disc(
                        emblem_pos,
                        15.0,
                        [0.98, 0.78, 0.26, 0.90],
                        1.0,
                    ));
                    self.dynamic_layer.cpu_staging.push(QuadInstance::commodity_glyph(
                        emblem_pos,
                        9.6,
                        Vec2::new(0.0, -1.0),
                        [ac[0], ac[1], ac[2], 0.45 + pulse * 0.55],
                        facility.commodity,
                    ));
                }
            }

            for bay in &facility.bays {
                let bar_pos = bay.world_pos + fwd * 14.3;
                let bar_w = 4.6f32;
                self.dynamic_layer.cpu_staging.push(QuadInstance::rect(
                    bar_pos,
                    Vec2::new(bar_w, 1.45),
                    right,
                    [0.08, 0.10, 0.14, 0.92],
                ));
                if bay.occupant.is_some() {
                    let fill_color = match bay.activity {
                        BayActivity::Loading => [ac[0], ac[1], ac[2], 1.0],
                        BayActivity::Unloading => [0.98, 0.76, 0.22, 1.0],
                        BayActivity::WaitingEmpty => [0.42, 0.68, 1.0, 1.0],
                        BayActivity::ReadyToExit => [0.36, 0.94, 0.96, 1.0],
                        BayActivity::Empty => [0.3, 0.3, 0.3, 0.0],
                    };
                    let fill_w = (bar_w * bay.progress.clamp(0.06, 1.0)).max(0.45);
                    let fill_pos = bar_pos + right * ((fill_w - bar_w) * 0.5);
                    self.dynamic_layer.cpu_staging.push(QuadInstance::rect(
                        fill_pos,
                        Vec2::new(fill_w, 1.45),
                        right,
                        fill_color,
                    ));
                }
            }

            if !facility.spawn_queue.is_empty() {
                let visible = facility.spawn_queue.len().min(6);
                let queue_x = -half + 6.0;
                let step_y = 2.8f32;
                let top_y = half - 4.6;
                let tray_h = visible as f32 * step_y + 2.2;
                let tray_cy = top_y - 0.5 * (visible.saturating_sub(1) as f32 * step_y);
                let tray_pos = facility.to_world(Vec2::new(queue_x, tray_cy));
                self.dynamic_layer.cpu_staging.push(QuadInstance::rect(
                    tray_pos,
                    Vec2::new(8.6, tray_h),
                    fwd,
                    [0.08, 0.11, 0.16, 0.90],
                ));
                let ac_q = facility.commodity.accent_rgb();
                let pip_col = [ac_q[0], ac_q[1], ac_q[2], 0.95];
                for (idx, queued) in facility.spawn_queue.iter().take(visible).enumerate() {
                    let pip_y = top_y - idx as f32 * step_y;
                    let pip_pos = facility.to_world(Vec2::new(queue_x, pip_y));
                    let mini_scale = 0.26f32;
                    let (cab_off, bed_offs, _) = queued.truck_type.segment_offsets();
                    for &boff in &bed_offs {
                        self.dynamic_layer.cpu_staging.push(QuadInstance::truck_bed(
                            pip_pos + fwd * (boff * mini_scale),
                            TruckType::BED_LENGTH * mini_scale,
                            1.55,
                            fwd,
                            [pip_col[0] * 0.85, pip_col[1] * 0.85, pip_col[2] * 0.85, 0.95],
                            0.0,
                        ));
                    }
                    self.dynamic_layer.cpu_staging.push(QuadInstance::truck_cab(
                        pip_pos + fwd * (cab_off * mini_scale),
                        TruckType::CAB_LENGTH * mini_scale,
                        1.52,
                        fwd,
                        pip_col,
                        0.0,
                    ));
                }
            }
        }

        // 4. All active vehicles (articulated multi-segment trucks + cars) + visible commodity cargo glyphs.
        for vehicle in &sim.vehicles {
            Self::push_vehicle_instances(
                &mut self.dynamic_layer.cpu_staging,
                graph,
                logistics,
                sim,
                vehicle,
            );
        }

        self.dynamic_layer.upload(ctx, BufferUsage::Stream);
    }

    /// Emits GPU instances for a single active vehicle: either a multi-segment articulated
    /// delivery truck (drawbar hitches, curved trailer beds with up to 2 cargo glyphs per bed,
    /// and leading tractor cab) or a streamlined ambient passenger vehicle.
    fn push_vehicle_instances(
        staging: &mut Vec<QuadInstance>,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        sim: &TrafficSimulation,
        vehicle: &Vehicle,
    ) {
        if let Some(truck) = vehicle.as_truck() {
            let truck_type = truck.truck_type;
            let (cab_off, bed_offs, hitch_offs) = truck_type.segment_offsets();
            let c = truck.commodity.accent_rgb();
            let badge_col = [c[0], c[1], c[2], 0.94];

            // 1. Connecting fifth-wheel / drawbar hitches along the curved spine.
            for &hitch_off in &hitch_offs {
                let hp = sim.vehicle_pose_at_offset(graph, logistics, vehicle, hitch_off);
                staging.push(QuadInstance::rect(
                    hp.position,
                    Vec2::new(TruckType::HITCH_GAP + 1.30, 0.92),
                    hp.heading,
                    [0.24, 0.30, 0.38, 1.0],
                ));
            }

            // 2. Articulated 2-item cargo beds & individual cargo glyphs seated inside each bed.
            let bed_frame_col = [
                vehicle.color[0] * 0.85,
                vehicle.color[1] * 0.87,
                vehicle.color[2] * 0.91,
                vehicle.color[3],
            ];
            let cargo_count = truck.cargo.min(truck.max_load) as usize;
            let item_scale = (vehicle.width / 4.90).clamp(0.88, 1.05);
            for (bed_idx, &bed_off) in bed_offs.iter().enumerate() {
                let bp = sim.vehicle_pose_at_offset(graph, logistics, vehicle, bed_off);
                let is_last_bed = bed_idx + 1 == bed_offs.len();
                staging.push(QuadInstance::truck_bed(
                    bp.position,
                    TruckType::BED_LENGTH + 0.24,
                    vehicle.width * 1.06,
                    bp.heading,
                    bed_frame_col,
                    if is_last_bed { vehicle.brake_intensity } else { 0.0 },
                ));

                for slot in 0..2usize {
                    let item_idx = bed_idx * 2 + slot;
                    if item_idx >= cargo_count {
                        break;
                    }
                    let local_x = if slot == 0 { 1.36 } else { -1.36 };
                    let pip_pos = bp.position + bp.heading * local_x;
                    staging.push(QuadInstance::commodity_glyph(
                        pip_pos,
                        2.84 * item_scale,
                        bp.heading,
                        [c[0], c[1], c[2], 1.0],
                        truck.commodity,
                    ));
                }
            }

            // 3. Leading tractor cab + sleeper roof route stripe.
            let cp = sim.vehicle_pose_at_offset(graph, logistics, vehicle, cab_off);
            staging.push(QuadInstance::truck_cab(
                cp.position,
                TruckType::CAB_LENGTH + 0.32,
                vehicle.width * 1.05,
                cp.heading,
                vehicle.color,
                0.0,
            ));
            staging.push(QuadInstance::rect(
                cp.position - cp.heading * 0.72,
                Vec2::new(0.92, vehicle.width * 0.60),
                cp.heading,
                badge_col,
            ));
        } else {
            let pose = sim.vehicle_pose(graph, logistics, vehicle);
            staging.push(QuadInstance::vehicle(
                pose.position,
                vehicle.length,
                vehicle.width,
                pose.heading,
                vehicle.color,
                vehicle.brake_intensity,
            ));
        }
    }
}

/// Computes a curb-side marker position right beside an incoming road's stop bar,
/// nudged along the curb if another incident road or facility driveway passes nearby.
fn approach_marker_pos(
    graph: &RoadGraph,
    logistics: &LogisticsWorld,
    node: &IntersectionNode,
    road_id: RoadId,
) -> Vec2 {
    let edge = &graph.edges[road_id];
    let stop_d = edge.stop_line_distance(node.radius);
    let stop_sample = edge.spline.sample_at_distance(stop_d);
    let road_w = edge.total_width();

    for back_shift in [0.0f32, 2.2, 4.4] {
        let s = edge
            .spline
            .sample_at_distance((stop_d - back_shift).max(4.0));
        let candidate = s.position + s.right * (road_w + 2.0);
        let clear_roads = node.incoming_roads.iter().all(|&other_id| {
            if other_id == road_id {
                return true;
            }
            let oe = &graph.edges[other_id];
            let p_a = oe
                .spline
                .sample_at_distance((oe.length() - node.radius * 2.0).max(0.0))
                .position;
            let p_b = oe.spline.p3;
            point_segment_dist_sq(candidate, p_a, p_b) >= (oe.total_width() + 1.3).powi(2)
        });
        let clear_driveways = logistics
            .facilities
            .iter()
            .filter(|f| f.host_node == node.id)
            .all(|f| {
                point_segment_dist_sq(candidate, node.position, f.gate_center())
                    >= (DRIVEWAY_LANE_OFFSET * 2.0 + 1.3).powi(2)
            });
        if clear_roads && clear_driveways {
            return candidate;
        }
    }

    stop_sample.position + stop_sample.right * (road_w + 1.6)
}

/// Computes a curb-side marker position right beside an attached facility driveway's outbound stop bar,
/// nudged along the driveway curb if an incoming road passes nearby.
fn driveway_marker_pos(
    graph: &RoadGraph,
    node: &IntersectionNode,
    facility: &LogisticsFacility,
) -> Vec2 {
    let dw_len = facility.driveway_length();
    let stop_d = (node.radius + 1.2).min(dw_len - 1.0);
    let fwd = facility.fwd();
    let right = facility.right();
    let max_d = (dw_len - 2.2).max(stop_d);
    let driveway_half_w = DRIVEWAY_LANE_OFFSET * 2.0;

    for back_shift in [0.0f32, 2.2, 4.4] {
        let d = (stop_d + back_shift).min(max_d);
        let candidate = node.position + fwd * d - right * (driveway_half_w + 2.0);
        let clear = node.incoming_roads.iter().all(|&other_id| {
            let oe = &graph.edges[other_id];
            let p_a = oe
                .spline
                .sample_at_distance((oe.length() - node.radius * 2.0).max(0.0))
                .position;
            let p_b = oe.spline.p3;
            point_segment_dist_sq(candidate, p_a, p_b) >= (oe.total_width() + 1.3).powi(2)
        });
        if clear {
            return candidate;
        }
    }

    node.position + fwd * stop_d - right * (driveway_half_w + 1.6)
}

fn push_facility_route_overlays(
    staging: &mut Vec<QuadInstance>,
    graph: &RoadGraph,
    logistics: &LogisticsWorld,
    facility_id: FacilityId,
) {
    for route in logistics.routes_for_facility(facility_id) {
        let (out_dir, ret_dir) = if route.source_id == facility_id {
            (RouteDirection::ToDestination, RouteDirection::ToSource)
        } else {
            (RouteDirection::ToSource, RouteDirection::ToDestination)
        };
        let ac = route.commodity.accent_rgb();
        let out_col = [ac[0], ac[1], ac[2], 0.48];
        let out_chev = [
            (ac[0] * 0.45 + 0.55).min(1.0),
            (ac[1] * 0.45 + 0.55).min(1.0),
            (ac[2] * 0.45 + 0.55).min(1.0),
            0.88,
        ];
        let ret_col = [0.98, 0.74, 0.28, 0.34];
        let ret_chev = [1.0, 0.88, 0.62, 0.72];

        for &rid in route.path_for(ret_dir) {
            push_lane_highlight_strip(staging, graph, rid, 2.7, ret_col, Some(ret_chev));
        }
        for &rid in route.path_for(out_dir) {
            push_lane_highlight_strip(staging, graph, rid, 3.5, out_col, Some(out_chev));
        }
    }
}

fn push_path_editor_overlays(
    staging: &mut Vec<QuadInstance>,
    graph: &RoadGraph,
    pe: PathEditorRenderView<'_>,
) {
    // Faint reference overlay of the previous active path.
    for &rid in pe.previous_path {
        if !pe.chosen_edges.contains(&rid) && !pe.valid_next_edges.contains(&rid) {
            push_lane_highlight_strip(staging, graph, rid, 2.6, [0.48, 0.60, 0.78, 0.24], None);
        }
    }

    // Valid outgoing candidate roads from current_node.
    for &rid in pe.valid_next_edges {
        if pe.hovered_candidate == Some(rid) {
            continue;
        }
        push_lane_highlight_strip(
            staging,
            graph,
            rid,
            3.5,
            [0.24, 0.72, 0.98, 0.50],
            Some([0.74, 0.94, 1.0, 0.84]),
        );
    }

    // Hovered candidate road and its downstream intersection target ring.
    if let Some(hov_rid) = pe.hovered_candidate {
        if let Some(edge) = graph.edges.get(hov_rid) {
            let finishes = edge.end_node == pe.target_node;
            let (strip_col, chev_col) = if finishes {
                ([0.34, 0.96, 0.66, 0.82], [0.88, 1.0, 0.94, 0.98])
            } else {
                ([0.40, 0.86, 1.0, 0.82], [0.88, 0.98, 1.0, 0.98])
            };
            push_lane_highlight_strip(staging, graph, hov_rid, 4.4, strip_col, Some(chev_col));
            if let Some(end_node) = graph.nodes.get(edge.end_node) {
                staging.push(QuadInstance::disc(
                    end_node.position,
                    end_node.radius * 2.5,
                    strip_col,
                    1.0,
                ));
            }
        }
    }

    // Chosen edges committed so far along the path.
    for &rid in pe.chosen_edges {
        let is_undo = pe.hovered_undo == Some(rid);
        let (strip_col, chev_col) = if is_undo {
            ([1.0, 0.48, 0.34, 0.82], [1.0, 0.84, 0.78, 0.95])
        } else {
            ([0.30, 0.94, 0.60, 0.74], [0.84, 1.0, 0.90, 0.94])
        };
        push_lane_highlight_strip(staging, graph, rid, 4.0, strip_col, Some(chev_col));
    }

    // Start, Target, and Current intersection marker rings.
    if let Some(origin) = graph.nodes.get(pe.origin_node) {
        staging.push(QuadInstance::disc(
            origin.position,
            origin.radius * 2.45,
            [0.28, 0.92, 0.58, 0.84],
            1.0,
        ));
    }
    if let Some(target) = graph.nodes.get(pe.target_node) {
        staging.push(QuadInstance::disc(
            target.position,
            target.radius * 2.75,
            [1.0, 0.76, 0.24, 0.96],
            1.0,
        ));
    }
    if let Some(curr) = graph.nodes.get(pe.current_node) {
        staging.push(QuadInstance::disc(
            curr.position,
            curr.radius * 2.65,
            [0.34, 0.88, 1.0, 0.96],
            1.0,
        ));
    }
}

fn push_lane_highlight_strip(
    staging: &mut Vec<QuadInstance>,
    graph: &RoadGraph,
    edge_id: RoadId,
    width: f32,
    color: [f32; 4],
    chevron_color: Option<[f32; 4]>,
) {
    let Some(edge) = graph.edges.get(edge_id) else {
        return;
    };
    let len = edge.length();
    if len <= 1.0 {
        return;
    }
    let start_r = graph
        .nodes
        .get(edge.start_node)
        .map_or(8.0, |n| n.radius);
    let end_r = graph.nodes.get(edge.end_node).map_or(8.0, |n| n.radius);
    let d0 = (start_r * 0.45).min(len * 0.25);
    let d1 = (len - end_r * 0.45).max(d0 + 1.0).min(len);
    let span = d1 - d0;
    if span <= 0.5 {
        return;
    }

    let lane_mid_offset = if edge.lanes.is_empty() {
        2.0
    } else {
        0.5 * (edge.lanes[0].lateral_offset + edge.lanes[edge.lanes.len() - 1].lateral_offset)
    };

    let segs = ((span / 5.5).ceil() as usize).clamp(2, 36);
    let step = span / segs as f32;
    let sample_pos = |d: f32| {
        let s = edge.spline.sample_at_distance(d);
        (s.position + s.right * lane_mid_offset, s.tangent, s.right)
    };

    let (mut prev_p, _, _) = sample_pos(d0);
    for i in 1..=segs {
        let d = d0 + i as f32 * step;
        let (cur_p, _, _) = sample_pos(d);
        let delta = cur_p - prev_p;
        let seg_len = delta.length();
        if seg_len > 0.05 {
            staging.push(QuadInstance::rect(
                (prev_p + cur_p) * 0.5,
                Vec2::new(seg_len + 0.45, width),
                delta / seg_len,
                color,
            ));
        }
        prev_p = cur_p;
    }

    if let Some(chev_col) = chevron_color {
        let chev_count = ((span / 30.0).floor() as usize).clamp(1, 5);
        for c in 0..chev_count {
            let frac = (c as f32 + 0.5) / chev_count as f32;
            let d = d0 + span * frac;
            let (tip_p, tangent, right) = sample_pos(d);
            push_directional_chevron(staging, tip_p + tangent * 0.5, tangent, right, width * 0.72, chev_col);
        }
    }
}

fn push_directional_chevron(
    staging: &mut Vec<QuadInstance>,
    tip: Vec2,
    tangent: Vec2,
    right: Vec2,
    arm_len: f32,
    color: [f32; 4],
) {
    let thickness = (arm_len * 0.28).clamp(0.45, 0.9);
    let d_a = (tangent * 0.76 + right * 0.65).normalize();
    let d_b = (tangent * 0.76 - right * 0.65).normalize();
    staging.push(QuadInstance::rect(
        tip - d_a * (arm_len * 0.46),
        Vec2::new(arm_len, thickness),
        d_a,
        color,
    ));
    staging.push(QuadInstance::rect(
        tip - d_b * (arm_len * 0.46),
        Vec2::new(arm_len, thickness),
        d_b,
        color,
    ));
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

    if (kind < 3.5) {
        // Procedural top-down car silhouette: chassis, cabin, windshield, headlights & brake lights.
        float body_d = rounded_box_sdf(p, vec2(0.47, 0.43), 0.14);
        float body_alpha = 1.0 - smoothstep(-0.02, 0.03, body_d);
        if (body_alpha <= 0.01) {
            discard;
        }

        vec3 col = v_color.rgb;

        float cabin_d = rounded_box_sdf(p - vec2(-0.04, 0.0), vec2(0.24, 0.29), 0.07);
        float cabin_mask = 1.0 - smoothstep(-0.02, 0.02, cabin_d);
        col = mix(col, col * 1.12 + vec3(0.03), cabin_mask * 0.65);

        float front_glass_d = rounded_box_sdf(p - vec2(0.17, 0.0), vec2(0.095, 0.30), 0.03);
        float front_glass = 1.0 - smoothstep(-0.015, 0.015, front_glass_d);
        col = mix(col, vec3(0.09, 0.14, 0.21), front_glass * 0.92);

        float rear_glass_d = rounded_box_sdf(p - vec2(-0.26, 0.0), vec2(0.055, 0.27), 0.02);
        float rear_glass = 1.0 - smoothstep(-0.015, 0.015, rear_glass_d);
        col = mix(col, vec3(0.10, 0.15, 0.22), rear_glass * 0.78);

        float side_lamp = step(0.16, abs(p.y)) * (1.0 - step(0.37, abs(p.y)));
        float headlight = smoothstep(0.37, 0.44, p.x) * side_lamp;
        col = mix(col, vec3(1.0, 0.96, 0.80), headlight * 0.9);

        float taillight = smoothstep(-0.37, -0.44, p.x) * side_lamp;
        vec3 brake_col = mix(vec3(0.55, 0.10, 0.10), vec3(1.0, 0.14, 0.14), clamp(aux, 0.0, 1.0));
        col = mix(col, brake_col, taillight * (0.45 + 0.55 * clamp(aux, 0.0, 1.0)));

        float outline = smoothstep(-0.07, -0.01, body_d);
        col = mix(col, col * 0.42, outline * 0.72);

        gl_FragColor = vec4(col, v_color.a * body_alpha);
        return;
    }

    if (kind < 4.5) {
        // SHAPE_COMMODITY_GLYPH: Procedural SDF commodity glyphs (Circle..Block/Engine).
        float d = 0.0;
        float rim = 0.0;
        if (aux < 0.5) {
            d = length(p) - 0.43;
            rim = 1.0 - smoothstep(0.0, 0.40, length(p));
        } else if (aux < 1.5) {
            d = rounded_box_sdf(p, vec2(0.42), 0.055);
            rim = smoothstep(-0.10, -0.02, d) * 0.6;
        } else if (aux < 2.5) {
            vec2 tp = vec2(p.y, p.x);
            float k = 1.7320508;
            float r = 0.37;
            tp.x = abs(tp.x) - r;
            tp.y = tp.y + r / k;
            if (tp.x + k * tp.y > 0.0) {
                tp = vec2(tp.x - k * tp.y, -k * tp.x - tp.y) * 0.5;
            }
            tp.x -= clamp(tp.x, -2.0 * r, 0.0);
            d = -length(tp) * sign(tp.y) - 0.03;
            rim = 1.0 - smoothstep(0.0, 0.35, length(p));
        } else if (aux < 3.5) {
            d = abs(p.x) * 1.12 + abs(p.y) * 0.90 - 0.42;
            rim = 1.0 - smoothstep(0.0, 0.30, abs(p.x) + abs(p.y));
        } else if (aux < 4.5) {
            d = abs(length(p) - 0.31) - 0.11;
            rim = 1.0 - smoothstep(0.0, 0.11, abs(length(p) - 0.31));
        } else if (aux < 5.5) {
            vec2 hp = abs(p);
            d = max(hp.x * 0.8660254 + hp.y * 0.5, hp.y) - 0.39;
            rim = smoothstep(-0.12, -0.03, d) * 0.55;
        } else if (aux < 6.5) {
            vec2 sp = abs(p);
            d = min(sp.x * 2.4 + sp.y, sp.x + sp.y * 2.4) * 0.43 - 0.19;
            rim = 1.0 - smoothstep(0.0, 0.32, length(p));
        } else if (aux < 7.5) {
            float rad = length(p);
            float ang = atan(p.y, p.x);
            float teeth = cos(ang * 6.0) * 0.055;
            d = max(rad - (0.37 + teeth), 0.12 - rad);
            rim = 0.25 * (1.0 - smoothstep(0.12, 0.38, rad));
        } else {
            vec2 bp = abs(p);
            d = max(max(bp.x, bp.y), (bp.x + bp.y) * 0.76) - 0.41;
            float hole = 0.14 - max(bp.x, bp.y);
            rim = max(smoothstep(-0.11, -0.02, d) * 0.65, 1.0 - smoothstep(-0.02, 0.02, abs(hole)));
        }
        float g_alpha = 1.0 - smoothstep(-0.015, 0.020, d);
        if (g_alpha <= 0.01) {
            discard;
        }
        vec3 g_col = v_color.rgb + vec3(0.15) * clamp(rim, 0.0, 1.0);
        gl_FragColor = vec4(g_col, v_color.a * g_alpha);
        return;
    }

    if (kind < 5.5) {
        // SHAPE_TRUCK_CAB: Tractor nose, hood, grille, windshield, sleeper roof, tires & mirrors.
        float f_wheel_d = rounded_box_sdf(
            vec2(abs(p.x - 0.18), abs(p.y)) - vec2(0.0, 0.42),
            vec2(0.11, 0.055),
            0.02
        );
        float r_wheel_d = rounded_box_sdf(
            vec2(abs(p.x + 0.24), abs(p.y)) - vec2(0.0, 0.42),
            vec2(0.11, 0.055),
            0.02
        );
        float mirror_d = rounded_box_sdf(
            vec2(abs(p.x - 0.10), abs(p.y)) - vec2(0.0, 0.45),
            vec2(0.04, 0.035),
            0.012
        );
        float wheel_d = min(f_wheel_d, r_wheel_d);
        float cab_d = rounded_box_sdf(p, vec2(0.455, 0.39), 0.11);
        float total_d = min(cab_d, min(wheel_d, mirror_d));
        float alpha = 1.0 - smoothstep(-0.015, 0.025, total_d);
        if (alpha <= 0.01) {
            discard;
        }

        vec3 col = v_color.rgb;
        if (cab_d > 0.01) {
            col = (wheel_d <= mirror_d) ? vec3(0.07, 0.08, 0.11) : vec3(0.16, 0.20, 0.26);
        } else {
            float hood_d = rounded_box_sdf(p - vec2(0.32, 0.0), vec2(0.10, 0.26), 0.03);
            float hood_mask = 1.0 - smoothstep(-0.015, 0.015, hood_d);
            col = mix(col, col * 0.88, hood_mask * 0.65);

            float roof_d = rounded_box_sdf(p - vec2(-0.14, 0.0), vec2(0.17, 0.27), 0.055);
            float roof_mask = 1.0 - smoothstep(-0.02, 0.02, roof_d);
            col = mix(col, col * 1.15 + vec3(0.04), roof_mask * 0.72);

            float glass_d = rounded_box_sdf(p - vec2(0.15, 0.0), vec2(0.088, 0.29), 0.032);
            float glass_mask = 1.0 - smoothstep(-0.015, 0.015, glass_d);
            col = mix(col, vec3(0.08, 0.13, 0.21), glass_mask * 0.94);

            float grille = smoothstep(0.40, 0.44, p.x) * (1.0 - step(0.18, abs(p.y)));
            col = mix(col, vec3(0.62, 0.70, 0.78), grille * 0.82);

            float side_lamp = step(0.17, abs(p.y)) * (1.0 - step(0.35, abs(p.y)));
            float headlight = smoothstep(0.37, 0.43, p.x) * side_lamp;
            col = mix(col, vec3(1.0, 0.96, 0.78), headlight * 0.92);

            float outline = smoothstep(-0.06, -0.005, cab_d);
            col = mix(col, col * 0.40, outline * 0.76);
        }

        gl_FragColor = vec4(col, v_color.a * alpha);
        return;
    }

    if (kind < 6.5) {
        // SHAPE_TRUCK_BED: Trailer flatbed/container walls, tandem axle tires, deck tray & rear tail lights.
        float f_wheel_d = rounded_box_sdf(
            vec2(abs(p.x - 0.12), abs(p.y)) - vec2(0.0, 0.435),
            vec2(0.10, 0.045),
            0.018
        );
        float r_wheel_d = rounded_box_sdf(
            vec2(abs(p.x + 0.24), abs(p.y)) - vec2(0.0, 0.435),
            vec2(0.10, 0.045),
            0.018
        );
        float wheel_d = min(f_wheel_d, r_wheel_d);
        float bed_d = rounded_box_sdf(p, vec2(0.47, 0.415), 0.065);
        float total_d = min(bed_d, wheel_d);
        float alpha = 1.0 - smoothstep(-0.015, 0.025, total_d);
        if (alpha <= 0.01) {
            discard;
        }

        vec3 col = v_color.rgb;
        if (bed_d > 0.01) {
            col = vec3(0.07, 0.08, 0.11);
        } else {
            float tray_d = rounded_box_sdf(p - vec2(-0.01, 0.0), vec2(0.39, 0.305), 0.04);
            float tray_mask = 1.0 - smoothstep(-0.015, 0.015, tray_d);
            vec3 deck_col = mix(vec3(0.09, 0.12, 0.17), vec3(0.15, 0.20, 0.27), step(abs(p.x), 0.035));
            col = mix(col, deck_col, tray_mask * 0.94);

            // Subtle cradle dividers marking the 2 cargo item slots inside this bed
            float slot_rib = (1.0 - smoothstep(0.0, 0.03, abs(p.x))) * tray_mask;
            col = mix(col, v_color.rgb * 0.72, slot_rib * 0.60);

            float side_lamp = step(0.16, abs(p.y)) * (1.0 - step(0.36, abs(p.y)));
            float taillight = smoothstep(-0.38, -0.45, p.x) * side_lamp;
            vec3 brake_col = mix(vec3(0.55, 0.10, 0.10), vec3(1.0, 0.14, 0.14), clamp(aux, 0.0, 1.0));
            col = mix(col, brake_col, taillight * (0.48 + 0.52 * clamp(aux, 0.0, 1.0)));

            float outline = smoothstep(-0.055, -0.005, bed_d);
            col = mix(col, col * 0.40, outline * 0.74);
        }

        gl_FragColor = vec4(col, v_color.a * alpha);
        return;
    }

    // SHAPE_YIELD_TRI: Pointing equilateral Yield emblem with crisp dark rim & inner white core.
    float d_base = -0.38 - p.x;
    float d_side = (p.x - 0.40) * 0.474 + abs(p.y) * 0.880;
    float tri_d = max(d_base, d_side);
    float tri_alpha = 1.0 - smoothstep(-0.015, 0.015, tri_d);
    if (tri_alpha <= 0.01) {
        discard;
    }
    vec3 tri_col = vec3(0.96, 0.94, 0.88);
    tri_col = mix(tri_col, v_color.rgb, smoothstep(-0.125, -0.105, tri_d));
    tri_col = mix(tri_col, vec3(0.09, 0.11, 0.15), smoothstep(-0.045, -0.025, tri_d));
    gl_FragColor = vec4(tri_col, v_color.a * tri_alpha);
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

    if (kind < 3.5f) {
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

    if (kind < 4.5f) {
        float d = 0.0f;
        float rim = 0.0f;
        if (aux < 0.5f) {
            d = length(p) - 0.43f;
            rim = 1.0f - smoothstep(0.0f, 0.40f, length(p));
        } else if (aux < 1.5f) {
            d = rounded_box_sdf(p, float2(0.42f), 0.055f);
            rim = smoothstep(-0.10f, -0.02f, d) * 0.6f;
        } else if (aux < 2.5f) {
            float2 tp = float2(p.y, p.x);
            float k = 1.7320508f;
            float r = 0.37f;
            tp.x = abs(tp.x) - r;
            tp.y = tp.y + r / k;
            if (tp.x + k * tp.y > 0.0f) {
                tp = float2(tp.x - k * tp.y, -k * tp.x - tp.y) * 0.5f;
            }
            tp.x -= clamp(tp.x, -2.0f * r, 0.0f);
            d = -length(tp) * (tp.y >= 0.0f ? 1.0f : -1.0f) - 0.03f;
            rim = 1.0f - smoothstep(0.0f, 0.35f, length(p));
        } else if (aux < 3.5f) {
            d = abs(p.x) * 1.12f + abs(p.y) * 0.90f - 0.42f;
            rim = 1.0f - smoothstep(0.0f, 0.30f, abs(p.x) + abs(p.y));
        } else if (aux < 4.5f) {
            d = abs(length(p) - 0.31f) - 0.11f;
            rim = 1.0f - smoothstep(0.0f, 0.11f, abs(length(p) - 0.31f));
        } else if (aux < 5.5f) {
            float2 hp = abs(p);
            d = max(hp.x * 0.8660254f + hp.y * 0.5f, hp.y) - 0.39f;
            rim = smoothstep(-0.12f, -0.03f, d) * 0.55f;
        } else if (aux < 6.5f) {
            float2 sp = abs(p);
            d = min(sp.x * 2.4f + sp.y, sp.x + sp.y * 2.4f) * 0.43f - 0.19f;
            rim = 1.0f - smoothstep(0.0f, 0.32f, length(p));
        } else if (aux < 7.5f) {
            float rad = length(p);
            float ang = atan2(p.y, p.x);
            float teeth = cos(ang * 6.0f) * 0.055f;
            d = max(rad - (0.37f + teeth), 0.12f - rad);
            rim = 0.25f * (1.0f - smoothstep(0.12f, 0.38f, rad));
        } else {
            float2 bp = abs(p);
            d = max(max(bp.x, bp.y), (bp.x + bp.y) * 0.76f) - 0.41f;
            float hole = 0.14f - max(bp.x, bp.y);
            rim = max(smoothstep(-0.11f, -0.02f, d) * 0.65f, 1.0f - smoothstep(-0.02f, 0.02f, abs(hole)));
        }
        float g_alpha = 1.0f - smoothstep(-0.015f, 0.020f, d);
        if (g_alpha <= 0.01f) {
            discard_fragment();
        }
        float3 g_col = in.v_color.rgb + float3(0.15f) * clamp(rim, 0.0f, 1.0f);
        return float4(g_col, in.v_color.a * g_alpha);
    }

    if (kind < 5.5f) {
        float f_wheel_d = rounded_box_sdf(
            float2(abs(p.x - 0.18f), abs(p.y)) - float2(0.0f, 0.42f),
            float2(0.11f, 0.055f),
            0.02f
        );
        float r_wheel_d = rounded_box_sdf(
            float2(abs(p.x + 0.24f), abs(p.y)) - float2(0.0f, 0.42f),
            float2(0.11f, 0.055f),
            0.02f
        );
        float mirror_d = rounded_box_sdf(
            float2(abs(p.x - 0.10f), abs(p.y)) - float2(0.0f, 0.45f),
            float2(0.04f, 0.035f),
            0.012f
        );
        float wheel_d = min(f_wheel_d, r_wheel_d);
        float cab_d = rounded_box_sdf(p, float2(0.455f, 0.39f), 0.11f);
        float total_d = min(cab_d, min(wheel_d, mirror_d));
        float alpha = 1.0f - smoothstep(-0.015f, 0.025f, total_d);
        if (alpha <= 0.01f) {
            discard_fragment();
        }

        float3 col = in.v_color.rgb;
        if (cab_d > 0.01f) {
            col = (wheel_d <= mirror_d) ? float3(0.07f, 0.08f, 0.11f) : float3(0.16f, 0.20f, 0.26f);
        } else {
            float hood_d = rounded_box_sdf(p - float2(0.32f, 0.0f), float2(0.10f, 0.26f), 0.03f);
            float hood_mask = 1.0f - smoothstep(-0.015f, 0.015f, hood_d);
            col = mix(col, col * 0.88f, hood_mask * 0.65f);

            float roof_d = rounded_box_sdf(p - float2(-0.14f, 0.0f), float2(0.17f, 0.27f), 0.055f);
            float roof_mask = 1.0f - smoothstep(-0.02f, 0.02f, roof_d);
            col = mix(col, col * 1.15f + float3(0.04f), roof_mask * 0.72f);

            float glass_d = rounded_box_sdf(p - float2(0.15f, 0.0f), float2(0.088f, 0.29f), 0.032f);
            float glass_mask = 1.0f - smoothstep(-0.015f, 0.015f, glass_d);
            col = mix(col, float3(0.08f, 0.13f, 0.21f), glass_mask * 0.94f);

            float grille = smoothstep(0.40f, 0.44f, p.x) * (1.0f - step(0.18f, abs(p.y)));
            col = mix(col, float3(0.62f, 0.70f, 0.78f), grille * 0.82f);

            float side_lamp = step(0.17f, abs(p.y)) * (1.0f - step(0.35f, abs(p.y)));
            float headlight = smoothstep(0.37f, 0.43f, p.x) * side_lamp;
            col = mix(col, float3(1.0f, 0.96f, 0.78f), headlight * 0.92f);

            float outline = smoothstep(-0.06f, -0.005f, cab_d);
            col = mix(col, col * 0.40f, outline * 0.76f);
        }

        return float4(col, in.v_color.a * alpha);
    }

    if (kind < 6.5f) {
        float f_wheel_d = rounded_box_sdf(
            float2(abs(p.x - 0.12f), abs(p.y)) - float2(0.0f, 0.435f),
            float2(0.10f, 0.045f),
            0.018f
        );
        float r_wheel_d = rounded_box_sdf(
            float2(abs(p.x + 0.24f), abs(p.y)) - float2(0.0f, 0.435f),
            float2(0.10f, 0.045f),
            0.018f
        );
        float wheel_d = min(f_wheel_d, r_wheel_d);
        float bed_d = rounded_box_sdf(p, float2(0.47f, 0.415f), 0.065f);
        float total_d = min(bed_d, wheel_d);
        float alpha = 1.0f - smoothstep(-0.015f, 0.025f, total_d);
        if (alpha <= 0.01f) {
            discard_fragment();
        }

        float3 col = in.v_color.rgb;
        if (bed_d > 0.01f) {
            col = float3(0.07f, 0.08f, 0.11f);
        } else {
            float tray_d = rounded_box_sdf(p - float2(-0.01f, 0.0f), float2(0.39f, 0.305f), 0.04f);
            float tray_mask = 1.0f - smoothstep(-0.015f, 0.015f, tray_d);
            float3 deck_col = mix(float3(0.09f, 0.12f, 0.17f), float3(0.15f, 0.20f, 0.27f), step(abs(p.x), 0.035f));
            col = mix(col, deck_col, tray_mask * 0.94f);

            float slot_rib = (1.0f - smoothstep(0.0f, 0.03f, abs(p.x))) * tray_mask;
            col = mix(col, in.v_color.rgb * 0.72f, slot_rib * 0.60f);

            float side_lamp = step(0.16f, abs(p.y)) * (1.0f - step(0.36f, abs(p.y)));
            float taillight = smoothstep(-0.38f, -0.45f, p.x) * side_lamp;
            float3 brake_col = mix(float3(0.55f, 0.10f, 0.10f), float3(1.0f, 0.14f, 0.14f), clamp(aux, 0.0f, 1.0f));
            col = mix(col, brake_col, taillight * (0.48f + 0.52f * clamp(aux, 0.0f, 1.0f)));

            float outline = smoothstep(-0.055f, -0.005f, bed_d);
            col = mix(col, col * 0.40f, outline * 0.74f);
        }

        return float4(col, in.v_color.a * alpha);
    }

    float d_base = -0.38f - p.x;
    float d_side = (p.x - 0.40f) * 0.474f + abs(p.y) * 0.880f;
    float tri_d = max(d_base, d_side);
    float tri_alpha = 1.0f - smoothstep(-0.015f, 0.015f, tri_d);
    if (tri_alpha <= 0.01f) {
        discard_fragment();
    }
    float3 tri_col = float3(0.96f, 0.94f, 0.88f);
    tri_col = mix(tri_col, in.v_color.rgb, smoothstep(-0.125f, -0.105f, tri_d));
    tri_col = mix(tri_col, float3(0.09f, 0.11f, 0.15f), smoothstep(-0.045f, -0.025f, tri_d));
    return float4(tri_col, in.v_color.a * tri_alpha);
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

    #[test]
    fn driveway_and_road_approach_markers_clear_buildings_and_opposite_approaches() {
        use crate::road_graph::hash_seed;

        for seed_name in ["harbor-7", "cedar-42", "tokyo-99", "river-42"] {
            let mut graph = RoadGraph::new_organic(hash_seed(seed_name), 1);
            let logistics = LogisticsWorld::new_farm_and_market(&graph);

            for fac in &logistics.facilities {
                let host_id = fac.host_node;
                while !matches!(graph.nodes[host_id].rule, TrafficRule::TrafficLight(_)) {
                    graph.cycle_intersection_rule(host_id);
                }
                let node = &graph.nodes[host_id];
                let dw_marker = driveway_marker_pos(&graph, node, fac);

                // Driveway marker stays outside the building compound and clear of driveway center.
                let local = fac.to_local(dw_marker);
                let half = fac.block_size * 0.5;
                assert!(
                    local.x < -half + 0.5,
                    "Driveway marker entered facility building on {seed_name}: local={local:?}"
                );
                assert!(
                    dw_marker.distance(node.position) > node.radius,
                    "Driveway marker fell inside intersection on {seed_name}"
                );

                for &road_id in &node.incoming_roads {
                    let rm = approach_marker_pos(&graph, &logistics, node, road_id);
                    assert!(rm.x.is_finite() && rm.y.is_finite());
                }
            }
        }
    }

    #[test]
    fn route_and_path_editor_overlays_emit_valid_instances() {
        use crate::path_editor::{PathEditRequest, PathEditor};
        use crate::road_graph::hash_seed;

        let graph = RoadGraph::new_organic(hash_seed("harbor-7"), 1);
        let logistics = LogisticsWorld::new_city(&graph);
        let mut staging = Vec::new();
        push_facility_route_overlays(&mut staging, &graph, &logistics, 0);
        assert!(
            !staging.is_empty(),
            "Highlighted facility should emit route overlay quads"
        );
        for inst in &staging {
            assert!(inst.pos_size.iter().all(|v| v.is_finite()));
            assert!(inst.rot_shape.iter().all(|v| v.is_finite()));
        }

        let mut editor = PathEditor::default();
        assert!(editor.begin(
            &graph,
            &logistics,
            PathEditRequest {
                route_id: 0,
                direction: RouteDirection::ToDestination,
                opened_from_facility: logistics.routes[0].source_id,
            }
        ));
        let pe_view = editor.render_view().expect("active editor view");
        let mut pe_staging = Vec::new();
        push_path_editor_overlays(&mut pe_staging, &graph, pe_view);
        assert!(pe_staging.len() >= 3);
        for inst in &pe_staging {
            assert!(inst.pos_size.iter().all(|v| v.is_finite()));
            assert!(inst.rot_shape.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn river_and_bridge_rendering_emits_valid_instances_and_keeps_lots_dry() {
        use crate::road_graph::hash_seed;

        for seed_name in ["harbor-7", "cedar-42", "tokyo-99"] {
            let graph = RoadGraph::new_organic(hash_seed(seed_name), 1);
            let logistics = LogisticsWorld::new_city(&graph);
            let river = graph.river.as_ref().expect("organic map must have a river");

            let mut river_staging = Vec::new();
            InstancedWorldRenderer::push_river_quads(&mut river_staging, river);
            assert!(
                !river_staging.is_empty(),
                "{seed_name}: push_river_quads must emit river channel quads"
            );
            for inst in &river_staging {
                assert!(inst.pos_size.iter().all(|v| v.is_finite()));
                assert!(inst.rot_shape.iter().all(|v| v.is_finite()));
            }

            let mut bridge_struct_staging = Vec::new();
            InstancedWorldRenderer::push_bridge_structures(&mut bridge_struct_staging, &graph.bridges);
            assert!(
                !bridge_struct_staging.is_empty(),
                "{seed_name}: push_bridge_structures must emit abutments/decks for {} bridges",
                graph.bridges.len()
            );
            for inst in &bridge_struct_staging {
                assert!(inst.pos_size.iter().all(|v| v.is_finite()));
                assert!(inst.rot_shape.iter().all(|v| v.is_finite()));
            }

            let mut bridge_rail_staging = Vec::new();
            InstancedWorldRenderer::push_bridge_railings(&mut bridge_rail_staging, &graph.bridges);
            assert!(
                !bridge_rail_staging.is_empty(),
                "{seed_name}: push_bridge_railings must emit guardrails/posts"
            );
            for inst in &bridge_rail_staging {
                assert!(inst.pos_size.iter().all(|v| v.is_finite()));
                assert!(inst.rot_shape.iter().all(|v| v.is_finite()));
            }

            let mut ground_staging = Vec::new();
            InstancedWorldRenderer::populate_organic_ground(&mut ground_staging, &graph, &logistics);
            assert!(
                ground_staging.len() > river_staging.len(),
                "{seed_name}: populate_organic_ground should emit river quads + land lots"
            );
            let river_start = ground_staging
                .windows(river_staging.len())
                .position(|win| {
                    win.iter()
                        .zip(river_staging.iter())
                        .all(|(a, b)| a.pos_size == b.pos_size && a.color == b.color)
                })
                .expect("populate_organic_ground must embed push_river_quads");
            let river_end = river_start + river_staging.len();

            for (qi, inst) in ground_staging.iter().enumerate() {
                assert!(inst.pos_size.iter().all(|v| v.is_finite()));
                assert!(inst.rot_shape.iter().all(|v| v.is_finite()));
                if qi >= river_start && qi < river_end {
                    continue;
                }
                let center = Vec2::new(inst.pos_size[0], inst.pos_size[1]);
                assert!(
                    river.clears_point(center, river.half_width + 2.0),
                    "{seed_name}: ground parcel/greenbelt #{qi} center {center:?} overlaps river (pos_size={:?}, rot_shape={:?}, color={:?})",
                    inst.pos_size,
                    inst.rot_shape,
                    inst.color,
                );
            }
        }
    }

    #[test]
    fn glsl_fragment_shader_avoids_attribute_keyword_for_webgl2() {
        assert!(
            !shader::FRAGMENT.to_ascii_lowercase().contains("attribute"),
            "miniquad WebGL2 gl.js misclassifies GLSL fragment shaders containing 'attribute'"
        );
    }

    #[test]
    fn multi_segment_trucks_emit_cab_beds_hitches_and_cargo_per_bed() {
        use crate::vehicle::{TruckPhase, TruckState, VehicleRole};

        let graph = RoadGraph::new_grid(3, 3, 100.0, 1);
        let logistics = LogisticsWorld::new_farm_and_market(&graph);
        let sim = TrafficSimulation::new(1);

        let make_truck = |id, ttype: TruckType, cargo| Vehicle {
            id,
            road_id: 0,
            lane_index: 0,
            distance_along_road: 45.0,
            current_speed: 10.0,
            length: ttype.length(),
            width: ttype.width(),
            target_speed: 15.0,
            color: ttype.chassis_color(),
            brake_intensity: 0.25,
            next_route: None,
            prev_route: None,
            prev_facility_exit: None,
            facility_drive: None,
            stop_wait_time: 0.0,
            intersection_cleared: false,
            claimed_node: None,
            trips_completed: 0,
            role: VehicleRole::DeliveryTruck(TruckState {
                source_id: logistics.source_id,
                dest_id: logistics.dest_id,
                commodity: CommodityKind::Circle,
                truck_type: ttype,
                cargo,
                max_load: ttype.capacity(),
                phase: TruckPhase::HeadingToDestination,
                round_trips_completed: 0,
            }),
        };

        let mut light_out = Vec::new();
        InstancedWorldRenderer::push_vehicle_instances(
            &mut light_out,
            &graph,
            &logistics,
            &sim,
            &make_truck(0, TruckType::Light, 2),
        );
        assert_eq!(
            light_out.iter().filter(|q| q.rot_shape[2] == SHAPE_TRUCK_CAB).count(),
            1
        );
        assert_eq!(
            light_out.iter().filter(|q| q.rot_shape[2] == SHAPE_TRUCK_BED).count(),
            1
        );
        assert_eq!(
            light_out
                .iter()
                .filter(|q| q.rot_shape[2] == SHAPE_COMMODITY_GLYPH)
                .count(),
            2
        );

        let mut heavy_out = Vec::new();
        InstancedWorldRenderer::push_vehicle_instances(
            &mut heavy_out,
            &graph,
            &logistics,
            &sim,
            &make_truck(1, TruckType::Heavy, 5),
        );
        assert_eq!(
            heavy_out.iter().filter(|q| q.rot_shape[2] == SHAPE_TRUCK_CAB).count(),
            1
        );
        assert_eq!(
            heavy_out.iter().filter(|q| q.rot_shape[2] == SHAPE_TRUCK_BED).count(),
            3
        );
        assert_eq!(
            heavy_out
                .iter()
                .filter(|q| q.rot_shape[2] == SHAPE_COMMODITY_GLYPH)
                .count(),
            5
        );

        let light_cab = light_out
            .iter()
            .find(|q| q.rot_shape[2] == SHAPE_TRUCK_CAB)
            .unwrap();
        let light_bed = light_out
            .iter()
            .find(|q| q.rot_shape[2] == SHAPE_TRUCK_BED)
            .unwrap();
        let heavy_bed = heavy_out
            .iter()
            .find(|q| q.rot_shape[2] == SHAPE_TRUCK_BED)
            .unwrap();
        let light_cargo = light_out
            .iter()
            .find(|q| q.rot_shape[2] == SHAPE_COMMODITY_GLYPH)
            .unwrap();
        assert!((TruckType::Light.length() - 11.70).abs() < 1e-4);
        assert!((TruckType::Heavy.length() - 25.50).abs() < 1e-4);
        assert!(light_cab.pos_size[2] > 5.0 && light_bed.pos_size[2] > 6.0);
        assert!(light_cargo.pos_size[2] > 2.4);
        assert!(heavy_bed.pos_size[3] < graph.lane_width);
    }
}


