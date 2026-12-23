//! Incremental Traffic — Phase 1 Foundation
//!
//! Lightweight 2D top-down traffic and logistics simulation built with Rust,
//! Macroquad, and WebAssembly:
//! - Deterministic 1D lane-bound simulation (zero 2D rigid-body physics)
//! - Intelligent Driver Model (IDM-lite) car-following & intersection rules
//! - True GPU instanced rendering (<= 3 world draw calls per frame)

mod renderer;
mod road_graph;
mod vehicle;

use macroquad::prelude::*;

use renderer::InstancedWorldRenderer;
use road_graph::{NodeId, RoadGraph};
use vehicle::TrafficSimulation;

/// Deterministic fixed simulation step (60 Hz) decoupled from frame rate.
const FIXED_DT: f32 = 1.0 / 60.0;
const MAX_FRAME_DT: f32 = 0.1;
const GRID_COLS: usize = 4;
const GRID_ROWS: usize = 4;
const BLOCK_SPACING_METERS: f32 = 95.0;
const LANES_PER_DIRECTION: usize = 2;
const INITIAL_VEHICLE_COUNT: usize = 100;
const SIMULATION_SEED: u64 = 0x5452_4146_4649_4331;

/// Deep slate-navy backdrop color.
const BG_COLOR: Color = Color::new(0.068, 0.088, 0.122, 1.0);

fn window_conf() -> Conf {
    Conf {
        window_title: "Incremental Traffic — Phase 1".to_owned(),
        window_width: 1280,
        window_height: 800,
        high_dpi: true,
        window_resizable: true,
        sample_count: 4,
        ..Default::default()
    }
}

/// Interactive 2D orthographic camera controller with smooth pan, cursor-centered zoom,
/// and drag-vs-click disambiguation.
struct CameraRig {
    target: Vec2,
    pixels_per_meter: f32,
    min_ppm: f32,
    max_ppm: f32,
    drag_anchor_world: Option<Vec2>,
    drag_start_screen: Vec2,
    dragged_beyond_threshold: bool,
}

impl CameraRig {
    fn fit_graph(graph: &RoadGraph) -> Self {
        let (min_b, max_b) = graph.world_bounds();
        let span = max_b - min_b;
        let fit_w = (screen_width() * 0.88) / span.x.max(1.0);
        let fit_h = (screen_height() * 0.88) / span.y.max(1.0);
        let ppm = fit_w.min(fit_h).clamp(0.75, 5.0);

        Self {
            target: (min_b + max_b) * 0.5,
            pixels_per_meter: ppm,
            min_ppm: 0.45,
            max_ppm: 14.0,
            drag_anchor_world: None,
            drag_start_screen: Vec2::ZERO,
            dragged_beyond_threshold: false,
        }
    }

    fn reset(&mut self, graph: &RoadGraph) {
        let fitted = Self::fit_graph(graph);
        self.target = fitted.target;
        self.pixels_per_meter = fitted.pixels_per_meter;
    }

    fn to_camera2d(&self) -> Camera2D {
        let sw = screen_width().max(1.0);
        let sh = screen_height().max(1.0);
        Camera2D {
            target: self.target,
            zoom: vec2(
                2.0 * self.pixels_per_meter / sw,
                2.0 * self.pixels_per_meter / sh,
            ),
            ..Default::default()
        }
    }

    /// Updates pan/zoom from keyboard and mouse input.
    /// Returns `Some(world_pos)` if the user completed a clean click (no drag).
    fn update(&mut self, frame_dt: f32, graph: &RoadGraph) -> Option<Vec2> {
        let mut clicked_world: Option<Vec2> = None;

        // 1. Keyboard panning (WASD / Arrow keys), scaled cleanly by current zoom level.
        let mut pan_dir = Vec2::ZERO;
        if is_key_down(KeyCode::W) || is_key_down(KeyCode::Up) {
            pan_dir.y -= 1.0;
        }
        if is_key_down(KeyCode::S) || is_key_down(KeyCode::Down) {
            pan_dir.y += 1.0;
        }
        if is_key_down(KeyCode::A) || is_key_down(KeyCode::Left) {
            pan_dir.x -= 1.0;
        }
        if is_key_down(KeyCode::D) || is_key_down(KeyCode::Right) {
            pan_dir.x += 1.0;
        }
        if pan_dir.length_squared() > 0.0 {
            let pan_speed_world = 420.0 / self.pixels_per_meter;
            self.target += pan_dir.normalize() * pan_speed_world * frame_dt;
        }

        // 2. Keyboard zoom (+ / - / Q / E) and camera reset (R).
        let mut zoom_factor = 1.0f32;
        if is_key_down(KeyCode::Equal) || is_key_down(KeyCode::KpAdd) || is_key_down(KeyCode::E) {
            zoom_factor *= 1.0 + 1.6 * frame_dt;
        }
        if is_key_down(KeyCode::Minus)
            || is_key_down(KeyCode::KpSubtract)
            || is_key_down(KeyCode::Q)
        {
            zoom_factor /= 1.0 + 1.6 * frame_dt;
        }

        // 3. Mouse wheel zoom anchored around the cursor's world coordinate.
        let (_, wheel_y) = mouse_wheel();
        if wheel_y.abs() > 0.001 {
            // Normalize both desktop notch values (~1.0) and browser pixel wheel deltas.
            let step = wheel_y.signum() * wheel_y.abs().min(3.0);
            zoom_factor *= 1.12f32.powf(step);
        }

        let mouse_screen = Vec2::from(mouse_position());
        if (zoom_factor - 1.0).abs() > 1e-4 {
            let before_world = self.to_camera2d().screen_to_world(mouse_screen);
            self.pixels_per_meter =
                (self.pixels_per_meter * zoom_factor).clamp(self.min_ppm, self.max_ppm);
            let after_world = self.to_camera2d().screen_to_world(mouse_screen);
            self.target += before_world - after_world;
        }

        if is_key_pressed(KeyCode::R) {
            self.reset(graph);
        }

        // 4. Mouse drag pan (left, right, or middle button) with click disambiguation.
        let drag_pressed = is_mouse_button_pressed(MouseButton::Left)
            || is_mouse_button_pressed(MouseButton::Right)
            || is_mouse_button_pressed(MouseButton::Middle);
        let drag_down = is_mouse_button_down(MouseButton::Left)
            || is_mouse_button_down(MouseButton::Right)
            || is_mouse_button_down(MouseButton::Middle);

        if drag_pressed {
            self.drag_anchor_world = Some(self.to_camera2d().screen_to_world(mouse_screen));
            self.drag_start_screen = mouse_screen;
            self.dragged_beyond_threshold = false;
        }

        if drag_down {
            if let Some(anchor_world) = self.drag_anchor_world {
                if mouse_screen.distance(self.drag_start_screen) > 6.0 {
                    self.dragged_beyond_threshold = true;
                }
                if self.dragged_beyond_threshold {
                    let current_world = self.to_camera2d().screen_to_world(mouse_screen);
                    self.target += anchor_world - current_world;
                }
            }
        } else {
            if self.drag_anchor_world.is_some()
                && !self.dragged_beyond_threshold
                && is_mouse_button_released(MouseButton::Left)
            {
                clicked_world = Some(self.to_camera2d().screen_to_world(mouse_screen));
            }
            self.drag_anchor_world = None;
            self.dragged_beyond_threshold = false;
        }

        clicked_world
    }
}

/// Draws a compact, readable telemetry & controls overlay in screen space.
fn draw_hud(
    graph: &RoadGraph,
    sim: &TrafficSimulation,
    renderer: &InstancedWorldRenderer,
    paused: bool,
    time_scale: f32,
    hovered_node: Option<NodeId>,
) {
    let stats = renderer.last_stats;
    let avg_kmh = sim.average_speed() * 3.6;
    let queued = sim.queued_vehicle_count();
    let total_instances = stats.grid_instances + stats.road_instances + stats.dynamic_instances;

    // Top-left telemetry card
    let panel_x = 14.0;
    let panel_y = 14.0;
    let panel_w = 344.0;
    let panel_h = if hovered_node.is_some() { 154.0 } else { 132.0 };
    draw_rectangle(
        panel_x,
        panel_y,
        panel_w,
        panel_h,
        Color::new(0.05, 0.07, 0.10, 0.84),
    );
    draw_rectangle_lines(
        panel_x,
        panel_y,
        panel_w,
        panel_h,
        1.5,
        Color::new(0.24, 0.34, 0.46, 0.85),
    );

    let title_color = Color::new(0.92, 0.95, 1.0, 1.0);
    let accent_color = Color::new(0.36, 0.78, 0.98, 1.0);
    let muted_color = Color::new(0.72, 0.79, 0.88, 1.0);

    let mode_label = if paused {
        "PAUSED".to_owned()
    } else {
        format!("{:.0}x", time_scale)
    };

    draw_text(
        "INCREMENTAL TRAFFIC  [Phase 1]",
        panel_x + 12.0,
        panel_y + 24.0,
        20.0,
        title_color,
    );
    draw_text(
        &format!(
            "FPS: {:>3}   Sim: {}   Grid: {}x{}",
            get_fps(),
            mode_label,
            graph.grid_cols,
            graph.grid_rows
        ),
        panel_x + 12.0,
        panel_y + 48.0,
        17.0,
        accent_color,
    );
    draw_text(
        &format!(
            "Fleet: {} active  ({} queued)  Avg: {:.1} km/h",
            sim.vehicles.len(),
            queued,
            avg_kmh
        ),
        panel_x + 12.0,
        panel_y + 70.0,
        16.0,
        muted_color,
    );
    draw_text(
        &format!(
            "GPU Draw Calls: {} instanced ({} quads)",
            stats.world_draw_calls, total_instances
        ),
        panel_x + 12.0,
        panel_y + 92.0,
        16.0,
        muted_color,
    );
    draw_text(
        &format!(
            "Segments Cleared: {}   Instancing: {}",
            sim.total_trips_completed,
            if stats.gpu_instancing_supported {
                "HW"
            } else {
                "SW"
            }
        ),
        panel_x + 12.0,
        panel_y + 114.0,
        16.0,
        muted_color,
    );

    if let Some(node_id) = hovered_node {
        let node = &graph.nodes[node_id];
        draw_text(
            &format!(
                "Node #{:02}: {}  (Click to cycle)",
                node_id,
                node.rule.label()
            ),
            panel_x + 12.0,
            panel_y + 138.0,
            16.0,
            Color::new(0.96, 0.78, 0.30, 1.0),
        );
    }

    // Bottom compact controls bar
    let controls_text = "WASD / Drag: Pan   |   Wheel / Q,E: Zoom   |   Click Node: Cycle Rule   |   Space: Pause   |   1-3: Speed   |   R: Reset";
    let text_dims = measure_text(controls_text, None, 15, 1.0);
    let bar_h = 28.0;
    let bar_y = screen_height() - bar_h - 10.0;
    let bar_w = (text_dims.width + 24.0).min(screen_width() - 28.0);
    draw_rectangle(14.0, bar_y, bar_w, bar_h, Color::new(0.05, 0.07, 0.10, 0.80));
    draw_rectangle_lines(
        14.0,
        bar_y,
        bar_w,
        bar_h,
        1.0,
        Color::new(0.24, 0.34, 0.46, 0.65),
    );
    draw_text(controls_text, 26.0, bar_y + 19.0, 15.0, muted_color);
}

#[macroquad::main(window_conf)]
async fn main() {
    // 1. Initialize the 4x4 directional road network and spawn 100 vehicles.
    let mut graph = RoadGraph::new_grid(
        GRID_COLS,
        GRID_ROWS,
        BLOCK_SPACING_METERS,
        LANES_PER_DIRECTION,
    );
    let mut sim = TrafficSimulation::new(SIMULATION_SEED);
    sim.spawn_fleet(&graph, INITIAL_VEHICLE_COUNT);

    // 2. Initialize GPU instanced renderer directly against Macroquad's miniquad backend.
    let mut renderer = {
        let InternalGlContext {
            quad_context: ctx, ..
        } = unsafe { get_internal_gl() };
        InstancedWorldRenderer::new(ctx)
    };

    // 3. Configure camera & deterministic fixed-timestep simulation state.
    let mut camera_rig = CameraRig::fit_graph(&graph);
    let mut accumulator = 0.0f32;
    let mut paused = false;
    let mut time_scale = 1.0f32;

    loop {
        let frame_dt = get_frame_time().min(MAX_FRAME_DT);

        // Simulation playback hotkeys
        if is_key_pressed(KeyCode::Space) {
            paused = !paused;
        }
        if is_key_pressed(KeyCode::Key1) {
            time_scale = 1.0;
            paused = false;
        }
        if is_key_pressed(KeyCode::Key2) {
            time_scale = 2.0;
            paused = false;
        }
        if is_key_pressed(KeyCode::Key3) {
            time_scale = 4.0;
            paused = false;
        }

        // Camera pan/zoom & intersection rule click-to-cycle
        let clicked_world = camera_rig.update(frame_dt, &graph);
        let camera = camera_rig.to_camera2d();
        let mouse_world = camera.screen_to_world(Vec2::from(mouse_position()));
        let hovered_node = graph.pick_intersection(mouse_world);

        if let Some(click_pos) = clicked_world {
            if let Some(node_id) = graph.pick_intersection(click_pos) {
                graph.cycle_intersection_rule(node_id);
            }
        }

        // Deterministic fixed-timestep traffic simulation update
        if !paused {
            accumulator += frame_dt * time_scale;
            let mut substeps = 0u32;
            while accumulator >= FIXED_DT && substeps < 8 {
                sim.update(&mut graph, FIXED_DT);
                accumulator -= FIXED_DT;
                substeps += 1;
            }
            if substeps == 8 {
                accumulator = 0.0;
            }
        }

        // Render pass: clear backdrop, flush Macroquad state, run <= 3 GPU instanced draws.
        clear_background(BG_COLOR);
        {
            let mut gl = unsafe { get_internal_gl() };
            gl.flush();
            renderer.render(gl.quad_context, &camera, &graph, &sim, hovered_node);
        }

        // Screen-space HUD overlay rendered via Macroquad's batched 2D UI layer.
        set_default_camera();
        draw_hud(&graph, &sim, &renderer, paused, time_scale, hovered_node);

        next_frame().await;
    }
}
