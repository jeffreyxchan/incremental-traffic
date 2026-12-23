//! Incremental Traffic — Phase 2 Logistics & 1D Traffic Simulation
//!
//! Lightweight 2D top-down traffic and logistics simulation built with Rust,
//! Macroquad, and WebAssembly:
//! - Deterministic 1D lane-bound simulation (zero 2D rigid-body physics)
//! - Intelligent Driver Model (IDM-lite) car-following & intersection rules
//! - Source (Circle Farm) & Destination (Circle Market) with truck bays,
//!   inventory production, round-trip routing, and 10-second bay timeout rules
//! - True GPU instanced rendering (<= 3 world draw calls per frame)

mod logistics;
mod node_menu;
mod renderer;
mod road_graph;
mod settings;
mod vehicle;

use macroquad::prelude::*;

use logistics::{
    FacilityId, FacilityKind, LogisticsWorld, BAY_TIMEOUT_SECONDS, DELIVERY_RATE_WINDOW_SECONDS,
};
use node_menu::{NodeMenu, NodeMenuOutcome};
use renderer::InstancedWorldRenderer;
use road_graph::{NodeId, RoadGraph};
use settings::{GameSettings, SettingsMenu, HUD_BUTTON_WIDTH};
use vehicle::{TrafficSimulation, TruckPhase, TRUCK_MAX_LOAD};

/// Deterministic fixed simulation step (60 Hz) decoupled from frame rate.
const FIXED_DT: f32 = 1.0 / 60.0;
const MAX_FRAME_DT: f32 = 0.1;
const GRID_COLS: usize = 4;
const GRID_ROWS: usize = 4;
const BLOCK_SPACING_METERS: f32 = 95.0;
const LANES_PER_DIRECTION: usize = 1;
const DELIVERY_TRUCK_COUNT: usize = 1;
const AMBIENT_VEHICLE_COUNT: usize = 0;
const SIMULATION_SEED: u64 = 0x5452_4146_4649_4331;
/// Base exponential zoom multiplier per normalized scroll notch at 1.0x sensitivity.
const WHEEL_ZOOM_BASE: f32 = 1.08;
const MAX_WHEEL_NOTCHES_PER_FRAME: f32 = 4.0;

/// Deep slate-navy backdrop color.
const BG_COLOR: Color = Color::new(0.068, 0.088, 0.122, 1.0);

fn window_conf() -> Conf {
    Conf {
        window_title: "Incremental Traffic — Circle Logistics".to_owned(),
        window_width: 1280,
        window_height: 800,
        high_dpi: true,
        window_resizable: true,
        sample_count: 4,
        ..Default::default()
    }
}

/// Platform-appropriate divisor converting raw `mouse_wheel().1` deltas into ~1.0 per detent.
#[inline]
const fn wheel_platform_divisor() -> f32 {
    if cfg!(target_arch = "wasm32") {
        100.0
    } else if cfg!(target_os = "windows") {
        120.0
    } else if cfg!(target_os = "macos") {
        25.0
    } else {
        1.0
    }
}

/// Normalizes a raw vertical mouse wheel delta into clamped scroll notches.
#[inline]
fn normalize_wheel_delta_with_divisor(wheel_y: f32, divisor: f32) -> f32 {
    if wheel_y.abs() <= 0.001 {
        return 0.0;
    }
    (wheel_y / divisor.max(1e-3)).clamp(-MAX_WHEEL_NOTCHES_PER_FRAME, MAX_WHEEL_NOTCHES_PER_FRAME)
}

/// Computes the zoom multiplier for a raw vertical wheel delta and user sensitivity setting.
#[inline]
fn compute_wheel_zoom_factor(wheel_y: f32, scroll_sensitivity: f32, divisor: f32) -> f32 {
    let step = normalize_wheel_delta_with_divisor(wheel_y, divisor);
    if step == 0.0 {
        1.0
    } else {
        WHEEL_ZOOM_BASE.powf(step * scroll_sensitivity.max(0.0))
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

    fn cancel_drag(&mut self) {
        self.drag_anchor_world = None;
        self.dragged_beyond_threshold = false;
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
    fn update(
        &mut self,
        frame_dt: f32,
        graph: &RoadGraph,
        scroll_sensitivity: f32,
    ) -> Option<Vec2> {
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
        zoom_factor *= compute_wheel_zoom_factor(
            wheel_y,
            scroll_sensitivity,
            wheel_platform_divisor(),
        );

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

/// Draws crisp screen-space facility badges anchored cleanly beside the Farm & Market pads.
fn draw_world_labels(camera: &Camera2D, logistics: &LogisticsWorld) {
    for facility in &logistics.facilities {
        let anchor_offset = match facility.kind {
            FacilityKind::Source => Vec2::new(0.0, facility.block_size * 0.5 - 3.5),
            FacilityKind::Destination => Vec2::new(0.0, -facility.block_size * 0.5 + 3.5),
        };
        let screen_pos = camera.world_to_screen(facility.block_center + anchor_offset);

        // Skip labels that fall completely offscreen.
        if screen_pos.x < -120.0
            || screen_pos.x > screen_width() + 120.0
            || screen_pos.y < -40.0
            || screen_pos.y > screen_height() + 40.0
        {
            continue;
        }

        let (tag, accent) = match facility.kind {
            FacilityKind::Source => (
                format!(
                    "FARM [{}] {}/{}",
                    facility.commodity.label(),
                    facility.inventory,
                    facility.max_inventory
                ),
                Color::new(0.30, 0.96, 0.58, 1.0),
            ),
            FacilityKind::Destination => (
                format!(
                    "MARKET [{}] {}",
                    facility.commodity.label(),
                    facility.total_delivered
                ),
                Color::new(0.98, 0.76, 0.24, 1.0),
            ),
        };

        let dims = measure_text(&tag, None, 14, 1.0);
        let pad_x = 6.0;
        let box_w = dims.width + pad_x * 2.0;
        let box_h = 20.0;
        let bx = screen_pos.x - box_w * 0.5;
        let by = screen_pos.y - box_h * 0.5;

        draw_rectangle(bx, by, box_w, box_h, Color::new(0.04, 0.06, 0.09, 0.88));
        draw_rectangle_lines(bx, by, box_w, box_h, 1.0, accent);
        draw_text(&tag, bx + pad_x, by + 14.5, 14.0, accent);
    }
}

/// Draws compact telemetry & logistics overlays in screen space.
fn draw_hud(
    graph: &RoadGraph,
    logistics: &LogisticsWorld,
    sim: &TrafficSimulation,
    renderer: &InstancedWorldRenderer,
    paused: bool,
    time_scale: f32,
    hovered_node: Option<NodeId>,
    hovered_facility: Option<FacilityId>,
) {
    let stats = renderer.last_stats;
    let avg_kmh = sim.average_speed() * 3.6;
    let queued = sim.queued_vehicle_count();
    let total_instances = stats.grid_instances + stats.road_instances + stats.dynamic_instances;

    let title_color = Color::new(0.92, 0.95, 1.0, 1.0);
    let accent_color = Color::new(0.36, 0.78, 0.98, 1.0);
    let muted_color = Color::new(0.72, 0.79, 0.88, 1.0);
    let farm_color = Color::new(0.30, 0.96, 0.58, 1.0);
    let market_color = Color::new(0.98, 0.76, 0.24, 1.0);
    let wait_color = Color::new(0.46, 0.72, 1.0, 1.0);

    // --- Top-Left Engine & Traffic Telemetry Card ---
    let panel_x = 14.0;
    let panel_y = 14.0;
    let panel_w = 344.0;
    let has_hover_hint = hovered_facility.is_some() || hovered_node.is_some();
    let panel_h = if has_hover_hint { 154.0 } else { 132.0 };
    draw_rectangle(
        panel_x,
        panel_y,
        panel_w,
        panel_h,
        Color::new(0.05, 0.07, 0.10, 0.86),
    );
    draw_rectangle_lines(
        panel_x,
        panel_y,
        panel_w,
        panel_h,
        1.5,
        Color::new(0.24, 0.34, 0.46, 0.85),
    );

    let mode_label = if paused {
        "PAUSED".to_owned()
    } else {
        format!("{:.0}x", time_scale)
    };

    draw_text(
        "INCREMENTAL TRAFFIC  [Logistics]",
        panel_x + 12.0,
        panel_y + 24.0,
        19.0,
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

    if let Some(fid) = hovered_facility {
        let fac = &logistics.facilities[fid];
        let col = match fac.kind {
            FacilityKind::Source => farm_color,
            FacilityKind::Destination => market_color,
        };
        draw_text(
            &format!("{}  (Click to open menu)", fac.name),
            panel_x + 12.0,
            panel_y + 138.0,
            16.0,
            col,
        );
    } else if let Some(node_id) = hovered_node {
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

    // --- Top-Right Delivery Rate & Supply Chain Card ---
    let farm = logistics.source();
    let market = logistics.destination();
    let trucks = sim.truck_summary();
    let rate = logistics.delivery_rate;

    let log_w = 356.0;
    let log_h = 266.0;
    let log_x = (screen_width() - log_w - 14.0).max(panel_x + panel_w + 10.0);
    let log_y = 14.0;
    if log_x + log_w <= screen_width() + 2.0 {
        draw_rectangle(
            log_x,
            log_y,
            log_w,
            log_h,
            Color::new(0.05, 0.07, 0.10, 0.88),
        );
        draw_rectangle_lines(
            log_x,
            log_y,
            log_w,
            log_h,
            1.5,
            Color::new(0.24, 0.34, 0.46, 0.85),
        );

        // Header + Funds readout
        draw_text(
            "CIRCLE SUPPLY CHAIN",
            log_x + 12.0,
            log_y + 24.0,
            17.0,
            title_color,
        );
        let funds_str = format!("${}", logistics.credits);
        let funds_dims = measure_text(&funds_str, None, 18, 1.0);
        draw_text(
            &funds_str,
            log_x + log_w - funds_dims.width - 12.0,
            log_y + 24.0,
            18.0,
            farm_color,
        );

        // Highlighted 10-second Delivery Rate box (Circles / min)
        let rate_box = Rect::new(log_x + 10.0, log_y + 34.0, log_w - 20.0, 56.0);
        draw_rectangle(
            rate_box.x,
            rate_box.y,
            rate_box.w,
            rate_box.h,
            Color::new(0.09, 0.125, 0.18, 0.95),
        );
        draw_rectangle_lines(
            rate_box.x,
            rate_box.y,
            rate_box.w,
            rate_box.h,
            1.0,
            Color::new(0.98, 0.76, 0.24, 0.55),
        );
        draw_text(
            &format!("Delivery Rate: {:.1} circles/min", rate.circles_per_minute),
            rate_box.x + 10.0,
            rate_box.y + 21.0,
            17.0,
            market_color,
        );
        draw_text(
            &format!(
                "{:.0}s calc in {:.1}s  |  Current window: {}",
                DELIVERY_RATE_WINDOW_SECONDS,
                rate.seconds_until_next_calc(),
                rate.current_window_count
            ),
            rate_box.x + 10.0,
            rate_box.y + 39.0,
            13.5,
            muted_color,
        );
        // 10s sampling window progress track
        let prog_x = rate_box.x + 10.0;
        let prog_y = rate_box.y + 46.0;
        let prog_w = rate_box.w - 20.0;
        draw_rectangle(prog_x, prog_y, prog_w, 4.0, Color::new(0.14, 0.19, 0.27, 1.0));
        draw_rectangle(
            prog_x,
            prog_y,
            (prog_w * rate.window_progress()).max(2.0),
            4.0,
            market_color,
        );

        // Source (Farm)
        draw_text(
            &format!(
                "{} (#{:02}) - Produces: {}",
                farm.name,
                farm.host_node,
                farm.commodity.label()
            ),
            log_x + 12.0,
            log_y + 110.0,
            15.0,
            farm_color,
        );
        draw_text(
            &format!(
                "Stock: {:>2}/{}   Rate: {:.2}/s   Bays: {}/{}",
                farm.inventory,
                farm.max_inventory,
                farm.production_rate,
                farm.occupied_bays(),
                farm.bays.len()
            ),
            log_x + 12.0,
            log_y + 130.0,
            15.0,
            muted_color,
        );

        // Destination (Market — accepts immediately, no storage)
        draw_text(
            &format!(
                "{} (#{:02}) - Accepts: {} (${}/ea)",
                market.name,
                market.host_node,
                market.commodity.label(),
                logistics.payout_per_circle
            ),
            log_x + 12.0,
            log_y + 158.0,
            15.0,
            market_color,
        );
        draw_text(
            &format!(
                "Delivered: {:>3}   Bays: {}/{}   Trips: {}",
                market.total_delivered,
                market.occupied_bays(),
                market.bays.len(),
                trucks.total_round_trips
            ),
            log_x + 12.0,
            log_y + 178.0,
            15.0,
            muted_color,
        );

        // Truck Fleet & Single/Multi-Truck Telemetry
        draw_text(
            &format!(
                "TRUCKS: {}  (Max {} | {:.0}s Timeout)",
                trucks.total_trucks, TRUCK_MAX_LOAD, BAY_TIMEOUT_SECONDS
            ),
            log_x + 12.0,
            log_y + 206.0,
            15.5,
            accent_color,
        );
        if trucks.total_trucks == 1 {
            if let Some(truck) = sim.vehicles.iter().find_map(|v| v.as_truck()) {
                let (phase_label, timer_label, status_color) = match truck.phase {
                    TruckPhase::HeadingToSource => (
                        "Driving -> Farm",
                        format!("Cargo: {}/{}", truck.cargo, truck.max_load),
                        muted_color,
                    ),
                    TruckPhase::LoadingAtSource {
                        bay_index,
                        wait_timer,
                        ..
                    } => (
                        "Loading at Farm",
                        format!(
                            "Bay #{} | {:.1}s/{:.0}s | Load {}/{}",
                            bay_index + 1,
                            wait_timer,
                            BAY_TIMEOUT_SECONDS,
                            truck.cargo,
                            truck.max_load
                        ),
                        farm_color,
                    ),
                    TruckPhase::HeadingToDestination => (
                        "Driving -> Market",
                        format!("Cargo: {}/{}", truck.cargo, truck.max_load),
                        market_color,
                    ),
                    TruckPhase::UnloadingAtDestination {
                        bay_index,
                        wait_timer,
                        arrived_empty,
                        ..
                    } => {
                        if arrived_empty {
                            (
                                "Empty Wait at Market",
                                format!(
                                    "Bay #{} | {:.1}s/{:.0}s | Empty",
                                    bay_index + 1,
                                    wait_timer,
                                    BAY_TIMEOUT_SECONDS
                                ),
                                wait_color,
                            )
                        } else {
                            (
                                "Unloading at Market",
                                format!(
                                    "Bay #{} | Cargo Left: {}/{}",
                                    bay_index + 1,
                                    truck.cargo,
                                    truck.max_load
                                ),
                                market_color,
                            )
                        }
                    }
                    TruckPhase::WaitingToDispatch {
                        next_phase_to_dest, ..
                    } => (
                        if next_phase_to_dest {
                            "Dispatching -> Market"
                        } else {
                            "Dispatching -> Farm"
                        },
                        format!("Cargo: {}/{}", truck.cargo, truck.max_load),
                        accent_color,
                    ),
                };
                draw_text(
                    &format!("Truck #1: {}", phase_label),
                    log_x + 12.0,
                    log_y + 228.0,
                    15.0,
                    status_color,
                );
                draw_text(
                    &timer_label,
                    log_x + 12.0,
                    log_y + 248.0,
                    15.0,
                    muted_color,
                );
            }
        } else {
            draw_text(
                &format!(
                    "To Farm: {}  Loading: {}  To Mkt: {}",
                    trucks.to_source, trucks.loading, trucks.to_dest
                ),
                log_x + 12.0,
                log_y + 228.0,
                15.0,
                muted_color,
            );
            draw_text(
                &format!(
                    "Unloading: {}  Empty Wait: {}  Cargo: {}",
                    trucks.unloading, trucks.waiting_empty, trucks.cargo_in_transit
                ),
                log_x + 12.0,
                log_y + 248.0,
                15.0,
                if trucks.waiting_empty > 0 {
                    wait_color
                } else {
                    muted_color
                },
            );
        }
    }

    // --- Bottom Compact Controls Bar ---
    let controls_text = "Click Farm/Market: Node Menu | Click Road Node: Rule | WASD/Drag: Pan | 1-3: Speed | P: Farm | X: Clear | Esc: Settings";
    let text_dims = measure_text(controls_text, None, 14, 1.0);
    let bar_h = 28.0;
    let bar_y = screen_height() - bar_h - 10.0;
    let max_bar_w = (screen_width() - HUD_BUTTON_WIDTH - 36.0).max(120.0);
    let bar_w = (text_dims.width + 22.0).min(max_bar_w);
    draw_rectangle(14.0, bar_y, bar_w, bar_h, Color::new(0.05, 0.07, 0.10, 0.82));
    draw_rectangle_lines(
        14.0,
        bar_y,
        bar_w,
        bar_h,
        1.0,
        Color::new(0.24, 0.34, 0.46, 0.65),
    );
    draw_text(controls_text, 25.0, bar_y + 19.0, 14.0, muted_color);
}

#[macroquad::main(window_conf)]
async fn main() {
    // 1. Initialize the 4x4 directional road network, Farm/Market logistics hubs, and single test truck.
    let mut graph = RoadGraph::new_grid(
        GRID_COLS,
        GRID_ROWS,
        BLOCK_SPACING_METERS,
        LANES_PER_DIRECTION,
    );
    let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
    let mut paused_farm_rate: Option<f32> = None;
    let mut sim = TrafficSimulation::new(SIMULATION_SEED);
    sim.spawn_mixed_fleet(
        &graph,
        &mut logistics,
        DELIVERY_TRUCK_COUNT,
        AMBIENT_VEHICLE_COUNT,
    );

    // 2. Initialize GPU instanced renderer directly against Macroquad's miniquad backend.
    let mut renderer = {
        let InternalGlContext {
            quad_context: ctx, ..
        } = unsafe { get_internal_gl() };
        InstancedWorldRenderer::new(ctx)
    };

    // 3. Configure camera, popups, settings, & deterministic fixed-timestep simulation state.
    let mut camera_rig = CameraRig::fit_graph(&graph);
    let mut settings = GameSettings::default();
    let mut settings_menu = SettingsMenu::new();
    let mut node_menu = NodeMenu::new();
    let mut accumulator = 0.0f32;
    let mut user_paused = false;
    let mut time_scale = 1.0f32;

    loop {
        let frame_dt = get_frame_time().min(MAX_FRAME_DT);

        // Coordinate Settings modal (top priority, pauses sim) vs Source/Destination Node Menu.
        let mut node_outcome = NodeMenuOutcome::default();
        let settings_outcome = if settings_menu.is_open {
            settings_menu.update(&mut settings)
        } else if node_menu.is_open() {
            node_outcome = node_menu.update(frame_dt, &mut graph, &mut logistics, &mut sim);
            if node_outcome.consumed_escape || node_outcome.is_open {
                settings::SettingsFrameOutcome::default()
            } else {
                // Node popup just closed via outside click; check if that click hit the Settings button.
                settings_menu.update(&mut settings)
            }
        } else {
            settings_menu.update(&mut settings)
        };

        if settings_outcome.just_opened {
            node_menu.dismiss();
            camera_rig.cancel_drag();
        }

        let ui_consumes_world =
            settings_outcome.consumes_world_input || node_outcome.consumes_world_input;

        let mut hovered_node = None;
        let mut hovered_facility = None;

        if !ui_consumes_world {
            // Simulation playback & logistics verification hotkeys
            if is_key_pressed(KeyCode::Space) {
                user_paused = !user_paused;
            }
            if is_key_pressed(KeyCode::Key1) {
                time_scale = 1.0;
                user_paused = false;
            }
            if is_key_pressed(KeyCode::Key2) {
                time_scale = 2.0;
                user_paused = false;
            }
            if is_key_pressed(KeyCode::Key3) {
                time_scale = 4.0;
                user_paused = false;
            }
            if is_key_pressed(KeyCode::P) {
                let src = logistics.source_id;
                let farm = &mut logistics.facilities[src];
                if let Some(saved_rate) = paused_farm_rate.take() {
                    farm.production_rate += saved_rate;
                } else {
                    paused_farm_rate = Some(farm.production_rate);
                    farm.production_rate = 0.0;
                }
            }
            if is_key_pressed(KeyCode::X) {
                let src = logistics.source_id;
                logistics.facilities[src].inventory = 0;
                logistics.facilities[src].production_accum = 0.0;
            }

            // Camera pan/zoom, Source/Destination node menu click, & intersection rule click-to-cycle
            let clicked_world = camera_rig.update(frame_dt, &graph, settings.scroll_sensitivity);
            let camera = camera_rig.to_camera2d();
            let mouse_world = camera.screen_to_world(Vec2::from(mouse_position()));
            hovered_facility = logistics.pick_facility(&graph, mouse_world);
            if hovered_facility.is_none() {
                hovered_node = graph.pick_intersection(mouse_world);
            }

            if let Some(click_pos) = clicked_world {
                if let Some(fid) = logistics.pick_facility(&graph, click_pos) {
                    camera_rig.cancel_drag();
                    node_menu.open(fid);
                } else if let Some(node_id) = graph.pick_intersection(click_pos) {
                    graph.cycle_intersection_rule(node_id);
                }
            }
        }

        let effective_paused = user_paused || settings_outcome.is_open;
        let camera = camera_rig.to_camera2d();
        let highlighted_facility = node_menu.open_facility.or(hovered_facility);

        // Deterministic fixed-timestep traffic & logistics simulation update
        if !effective_paused {
            accumulator += frame_dt * time_scale;
            let mut substeps = 0u32;
            while accumulator >= FIXED_DT && substeps < 8 {
                sim.update(&mut graph, &mut logistics, FIXED_DT);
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
            renderer.render(
                gl.quad_context,
                &camera,
                &graph,
                &logistics,
                &sim,
                hovered_node,
                highlighted_facility,
            );
        }

        // Screen-space facility badges, HUD telemetry, node popup, & settings modal.
        set_default_camera();
        draw_world_labels(&camera, &logistics);
        draw_hud(
            &graph,
            &logistics,
            &sim,
            &renderer,
            effective_paused,
            time_scale,
            hovered_node,
            hovered_facility,
        );
        node_menu.draw(&logistics, &sim);
        settings_menu.draw(&settings);

        next_frame().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wheel_normalization_scales_browser_and_desktop_deltas_cleanly() {
        assert_eq!(compute_wheel_zoom_factor(0.0, 1.0, 100.0), 1.0);
        assert_eq!(compute_wheel_zoom_factor(0.0005, 1.0, 100.0), 1.0);

        let wasm_notch = compute_wheel_zoom_factor(100.0, 1.0, 100.0);
        let linux_notch = compute_wheel_zoom_factor(1.0, 1.0, 1.0);
        let win_notch = compute_wheel_zoom_factor(120.0, 1.0, 120.0);
        assert!((wasm_notch - WHEEL_ZOOM_BASE).abs() < 1e-6);
        assert!((linux_notch - WHEEL_ZOOM_BASE).abs() < 1e-6);
        assert!((win_notch - WHEEL_ZOOM_BASE).abs() < 1e-6);

        let mut accum_trackpad = 1.0f32;
        for delta in [5.0, 12.0, 20.0, 26.0, 20.0, 12.0, 5.0] {
            accum_trackpad *= compute_wheel_zoom_factor(delta, 1.0, 100.0);
        }
        assert!((accum_trackpad - WHEEL_ZOOM_BASE).abs() < 1e-5);

        let zoom_in = compute_wheel_zoom_factor(100.0, 1.5, 100.0);
        let zoom_out = compute_wheel_zoom_factor(-100.0, 1.5, 100.0);
        assert!((zoom_in * zoom_out - 1.0).abs() < 1e-6);

        let half = compute_wheel_zoom_factor(100.0, 0.5, 100.0);
        let full = compute_wheel_zoom_factor(100.0, 1.0, 100.0);
        assert!((half * half - full).abs() < 1e-6);
    }
}
