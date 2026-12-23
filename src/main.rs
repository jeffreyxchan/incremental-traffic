//! Incremental Traffic — Phase 2 Logistics & 1D Traffic Simulation
//!
//! Lightweight 2D top-down traffic and logistics simulation built with Rust,
//! Macroquad, and WebAssembly:
//! - Deterministic 1D lane-bound simulation (zero 2D rigid-body physics)
//! - Intelligent Driver Model (IDM-lite) car-following & intersection rules
//! - Source (Circle Farm) & Destination (Circle Market) with truck bays,
//!   inventory production, round-trip routing, and 10-second bay timeout rules
//! - True GPU instanced rendering (<= 3 world draw calls per frame)

mod intersection_dialog;
mod intersection_menu;
mod logistics;
mod menu;
mod node_menu;
mod path_editor;
mod renderer;
mod road_graph;
mod save;
mod settings;
mod storage;
mod truck_menu;
mod unlock_popup;
mod vehicle;

use macroquad::prelude::*;

use intersection_dialog::{
    IntersectionDialog, IntersectionDialogAction, IntersectionDialogOutcome,
};
use intersection_menu::{is_rule_unlocked, IntersectionMenu};
use logistics::{
    CommodityKind, FacilityId, FacilityKind, LevelUnlockSummary, LogisticsWorld, ProgressionGoal,
    TruckType, BAY_TIMEOUT_SECONDS,
};
use menu::{
    draw_preview_world_labels, preview_camera_for_bounds, AppScreen, EscapeMenu, EscapeMenuAction,
    EscapeMenuOutcome, FrontPageAction, FrontPageUi, NewGameAction, NewGameLayout, NewGameUi,
    DEFAULT_SEED,
};
use node_menu::{NodeMenu, NodeMenuOutcome};
use path_editor::{PathEditor, PathEditorOutcome};
use renderer::{InstancedWorldRenderer, YieldPlacementPreview};
use road_graph::{hash_seed, NodeId, RoadGraph, TrafficRuleKind, YieldArm};
use save::{
    load_settings_from, load_valid_save_from, save_game_to, save_settings_to, GameSave, SaveSummary,
};
use settings::{GameSettings, SettingsFrameOutcome, SettingsMenu, HUD_BUTTON_WIDTH};
use storage::{default_storage, Storage};
use truck_menu::{TruckMenu, TruckMenuOutcome};
use unlock_popup::{LevelUnlockPopup, LevelUnlockPopupOutcome};
use vehicle::{TrafficSimulation, TruckPhase};

/// Deterministic fixed simulation step (60 Hz) decoupled from frame rate.
const FIXED_DT: f32 = 1.0 / 60.0;
const MAX_FRAME_DT: f32 = 0.1;
const AUTOSAVE_INTERVAL_SECONDS: f32 = 10.0;
const LANES_PER_DIRECTION: usize = 1;
const DELIVERY_TRUCK_COUNT: usize = 0;
const AMBIENT_VEHICLE_COUNT: usize = 0;
/// Base exponential zoom multiplier per normalized scroll notch at 1.0x sensitivity.
const WHEEL_ZOOM_BASE: f32 = 1.08;
const MAX_WHEEL_NOTCHES_PER_FRAME: f32 = 4.0;

/// Deep slate-navy backdrop color.
const BG_COLOR: Color = Color::new(0.068, 0.088, 0.122, 1.0);

/// Builds a fresh deterministic [`RoadGraph`], [`LogisticsWorld`], and [`TrafficSimulation`]
/// from a user-supplied text seed.
fn generate_world(seed_text: &str) -> (RoadGraph, LogisticsWorld, TrafficSimulation) {
    let numeric_seed = hash_seed(seed_text);
    let graph = RoadGraph::new_organic(numeric_seed, LANES_PER_DIRECTION);
    let mut logistics = LogisticsWorld::new_city(&graph);
    let mut sim = TrafficSimulation::new(numeric_seed ^ 0x5452_4146_4649_4331);
    sim.spawn_mixed_fleet(
        &graph,
        &mut logistics,
        DELIVERY_TRUCK_COUNT,
        AMBIENT_VEHICLE_COUNT,
    );
    (graph, logistics, sim)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorldTarget {
    Intersection(NodeId),
    Facility(FacilityId),
}

/// Resolves what world object is under `world_pos`, giving intersections priority over
/// facility buildings so intersections in front of Source/Destination buildings are never
/// shadowed by the buildings.
fn pick_world_target(
    graph: &RoadGraph,
    logistics: &LogisticsWorld,
    world_pos: Vec2,
) -> Option<WorldTarget> {
    if let Some(node_id) = graph.pick_intersection(world_pos) {
        Some(WorldTarget::Intersection(node_id))
    } else {
        logistics
            .pick_facility(graph, world_pos)
            .map(WorldTarget::Facility)
    }
}

fn clear_node_claims(sim: &mut TrafficSimulation, node_id: NodeId) {
    for vehicle in &mut sim.vehicles {
        if vehicle.claimed_node == Some(node_id) {
            vehicle.claimed_node = None;
        }
    }
}

/// Applies `kind` directly to `node_id` and clears stale occupancy claims referencing it.
fn apply_intersection_rule_and_clear_claims(
    graph: &mut RoadGraph,
    sim: &mut TrafficSimulation,
    node_id: NodeId,
    kind: TrafficRuleKind,
) -> Option<road_graph::TrafficRule> {
    let next_rule = graph.set_intersection_rule(node_id, kind)?;
    clear_node_claims(sim, node_id);
    Some(next_rule)
}

/// Applies street-specific 3-way `Yield` on `node_id` and clears stale vehicle claims.
fn apply_yield_rule_and_clear_claims(
    graph: &mut RoadGraph,
    sim: &mut TrafficSimulation,
    node_id: NodeId,
    yield_arm: YieldArm,
) -> Option<road_graph::TrafficRule> {
    let next_rule = graph.set_yield_rule(node_id, yield_arm)?;
    clear_node_claims(sim, node_id);
    Some(next_rule)
}

/// Executes an option chosen inside [`IntersectionDialog`].
fn apply_intersection_dialog_action(
    graph: &mut RoadGraph,
    sim: &mut TrafficSimulation,
    node_id: NodeId,
    action: IntersectionDialogAction,
) -> bool {
    match action {
        IntersectionDialogAction::RemoveUpgrade => apply_intersection_rule_and_clear_claims(
            graph,
            sim,
            node_id,
            TrafficRuleKind::StopSign,
        )
        .is_some(),
    }
}

/// Cycles the traffic rule on `node_id` and clears stale occupancy claims referencing it.
#[allow(dead_code)]
fn cycle_intersection_and_clear_claims(
    graph: &mut RoadGraph,
    sim: &mut TrafficSimulation,
    node_id: NodeId,
) -> Option<road_graph::TrafficRule> {
    let next_rule = graph.cycle_intersection_rule(node_id)?;
    clear_node_claims(sim, node_id);
    Some(next_rule)
}

fn window_conf() -> Conf {
    Conf {
        window_title: "Incremental Traffic — City Logistics".to_owned(),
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

#[derive(Clone, Copy, Debug, Default)]
struct CameraClickOutcome {
    left_click_world: Option<Vec2>,
    right_clicked: bool,
}

/// Interactive 2D orthographic camera controller with smooth pan, cursor-centered zoom,
/// and drag-vs-click disambiguation.
struct CameraRig {
    target: Vec2,
    pixels_per_meter: f32,
    min_ppm: f32,
    max_ppm: f32,
    drag_anchor_world: Option<Vec2>,
    drag_button: Option<MouseButton>,
    drag_start_screen: Vec2,
    dragged_beyond_threshold: bool,
}

impl CameraRig {
    fn fit_graph(graph: &RoadGraph, logistics: &LogisticsWorld) -> Self {
        Self::fit_graph_for_viewport(graph, logistics, screen_width(), screen_height())
    }

    fn fit_graph_for_viewport(
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        sw: f32,
        sh: f32,
    ) -> Self {
        let (g_min, g_max) = graph.world_bounds();
        let (l_min, l_max) = logistics.world_bounds();
        let min_b = g_min.min(l_min);
        let max_b = g_max.max(l_max);
        let span = max_b - min_b;
        let fit_w = (sw * 0.76) / span.x.max(1.0);
        let fit_h = (sh * 0.66) / span.y.max(1.0);
        let ppm = fit_w.min(fit_h).clamp(0.38, 5.0);

        Self {
            target: (min_b + max_b) * 0.5,
            pixels_per_meter: ppm,
            min_ppm: 0.38,
            max_ppm: 14.0,
            drag_anchor_world: None,
            drag_button: None,
            drag_start_screen: Vec2::ZERO,
            dragged_beyond_threshold: false,
        }
    }

    fn reset(&mut self, graph: &RoadGraph, logistics: &LogisticsWorld) {
        let fitted = Self::fit_graph(graph, logistics);
        self.target = fitted.target;
        self.pixels_per_meter = fitted.pixels_per_meter;
        self.cancel_drag();
    }

    fn cancel_drag(&mut self) {
        self.drag_anchor_world = None;
        self.drag_button = None;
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
    /// Returns clean left-click world position and right-click state (without drag).
    fn update(
        &mut self,
        frame_dt: f32,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        scroll_sensitivity: f32,
        block_keys: bool,
        block_mouse: bool,
    ) -> CameraClickOutcome {
        let mut outcome = CameraClickOutcome::default();
        let mut zoom_factor = 1.0f32;

        if !block_keys {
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
            if is_key_down(KeyCode::Equal)
                || is_key_down(KeyCode::KpAdd)
                || is_key_down(KeyCode::E)
            {
                zoom_factor *= 1.0 + 1.6 * frame_dt;
            }
            if is_key_down(KeyCode::Minus)
                || is_key_down(KeyCode::KpSubtract)
                || is_key_down(KeyCode::Q)
            {
                zoom_factor /= 1.0 + 1.6 * frame_dt;
            }
        }

        // 3. Mouse wheel zoom anchored around the cursor's world coordinate.
        let mouse_screen = Vec2::from(mouse_position());
        if !block_mouse {
            let (_, wheel_y) = mouse_wheel();
            zoom_factor *= compute_wheel_zoom_factor(
                wheel_y,
                scroll_sensitivity,
                wheel_platform_divisor(),
            );
        }

        if (zoom_factor - 1.0).abs() > 1e-4 {
            let before_world = self.to_camera2d().screen_to_world(mouse_screen);
            self.pixels_per_meter =
                (self.pixels_per_meter * zoom_factor).clamp(self.min_ppm, self.max_ppm);
            let after_world = self.to_camera2d().screen_to_world(mouse_screen);
            self.target += before_world - after_world;
        }

        if !block_keys && is_key_pressed(KeyCode::R) {
            self.reset(graph, logistics);
        }

        // 4. Mouse drag pan (left, right, or middle button) with click disambiguation.
        if block_mouse {
            self.cancel_drag();
            return outcome;
        }

        let pressed_btn = if is_mouse_button_pressed(MouseButton::Left) {
            Some(MouseButton::Left)
        } else if is_mouse_button_pressed(MouseButton::Right) {
            Some(MouseButton::Right)
        } else if is_mouse_button_pressed(MouseButton::Middle) {
            Some(MouseButton::Middle)
        } else {
            None
        };

        if let Some(btn) = pressed_btn {
            self.drag_anchor_world = Some(self.to_camera2d().screen_to_world(mouse_screen));
            self.drag_button = Some(btn);
            self.drag_start_screen = mouse_screen;
            self.dragged_beyond_threshold = false;
        }

        if let Some(btn) = self.drag_button {
            if is_mouse_button_down(btn) {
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
                if self.drag_anchor_world.is_some() && !self.dragged_beyond_threshold {
                    if btn == MouseButton::Left && is_mouse_button_released(MouseButton::Left) {
                        outcome.left_click_world =
                            Some(self.to_camera2d().screen_to_world(mouse_screen));
                    } else if btn == MouseButton::Right
                        && is_mouse_button_released(MouseButton::Right)
                    {
                        outcome.right_clicked = true;
                    }
                }
                self.cancel_drag();
            }
        }

        outcome
    }
}


fn top_left_hud_rect(has_hover_hint: bool) -> Rect {
    let panel_h = if has_hover_hint { 174.0 } else { 150.0 };
    Rect::new(14.0, 14.0, 344.0, panel_h)
}

fn commodity_hud_color(commodity: CommodityKind) -> Color {
    let [r, g, b] = commodity.accent_rgb();
    Color::new(r, g, b, 1.0)
}

fn ordered_active_commodities(logistics: &LogisticsWorld) -> Vec<CommodityKind> {
    logistics.active_destination_commodities()
}

fn supply_chains_hud_height(logistics: &LogisticsWorld) -> f32 {
    let active_kinds = ordered_active_commodities(logistics);
    let compact = active_kinds.len() >= 3;
    let line_step = if compact { 15.5 } else { 18.0 };
    let div_step = if compact { 22.0 } else { 28.0 };
    let mut y = 148.0;
    for &kind in &active_kinds {
        if logistics.destination_for(kind).is_none() {
            continue;
        }
        y += line_step;
        if let Some(proc_fac) = logistics.processor_for(kind) {
            y += line_step;
            if compact {
                y += line_step;
            } else {
                let feed_routes = logistics
                    .routes
                    .iter()
                    .filter(|r| r.dest_id == proc_fac.id)
                    .count();
                y += feed_routes as f32 * line_step + line_step;
            }
        } else if compact {
            y += 2.0 * line_step;
        } else {
            let src_count = logistics.sources_for(kind).len();
            y += src_count as f32 * line_step + line_step;
        }
        y += div_step - line_step;
    }
    y + 76.0
}

fn top_right_hud_rect_for_width(
    sw: f32,
    top_left: Rect,
    logistics: &LogisticsWorld,
) -> Option<Rect> {
    let log_w = 376.0;
    let log_h = supply_chains_hud_height(logistics);
    let log_x = (sw - log_w - 14.0).max(top_left.x + top_left.w + 10.0);
    if log_x + log_w <= sw + 2.0 {
        Some(Rect::new(log_x, 14.0, log_w, log_h))
    } else {
        None
    }
}

fn top_right_hud_rect(top_left: Rect, logistics: &LogisticsWorld) -> Option<Rect> {
    top_right_hud_rect_for_width(screen_width(), top_left, logistics)
}

fn bottom_controls_bar_rect() -> (Rect, &'static str) {
    let controls_text = "Click Hub/Upgrade: Menu | Left Menu: Upgrade | WASD/Drag: Pan | 1-3: Speed | P: Pause | X: Clear | Esc: Menu";
    let text_dims = measure_text(controls_text, None, 14, 1.0);
    let bar_h = 28.0;
    let bar_y = screen_height() - bar_h - 10.0;
    let max_bar_w = (screen_width() - HUD_BUTTON_WIDTH - 36.0).max(120.0);
    let bar_w = (text_dims.width + 22.0).min(max_bar_w);
    (Rect::new(14.0, bar_y, bar_w, bar_h), controls_text)
}

fn settings_button_rect() -> Rect {
    let btn_h = 28.0;
    Rect::new(
        (screen_width() - HUD_BUTTON_WIDTH - 14.0).max(14.0),
        screen_height() - btn_h - 10.0,
        HUD_BUTTON_WIDTH,
        btn_h,
    )
}

const EXPAND_BUTTON_WIDTH: f32 = 224.0;
const EXPAND_BUTTON_HEIGHT: f32 = 42.0;

fn expand_button_rect_for_size(sw: f32, sh: f32) -> Rect {
    Rect::new(
        (sw - EXPAND_BUTTON_WIDTH - 14.0).max(14.0),
        (sh - 38.0 - EXPAND_BUTTON_HEIGHT - 10.0).max(14.0),
        EXPAND_BUTTON_WIDTH,
        EXPAND_BUTTON_HEIGHT,
    )
}

fn expand_button_rect() -> Rect {
    expand_button_rect_for_size(screen_width(), screen_height())
}

/// Draws crisp screen-space facility badges anchored cleanly beside the Source, Processor & Destination pads.
fn draw_world_labels(camera: &Camera2D, logistics: &LogisticsWorld) {
    for facility in &logistics.facilities {
        let anchor_world = facility.to_world(Vec2::new(facility.block_size * 0.5 - 2.5, 0.0));
        let screen_pos = camera.world_to_screen(anchor_world);

        // Skip labels that fall completely offscreen.
        if screen_pos.x < -120.0
            || screen_pos.x > screen_width() + 120.0
            || screen_pos.y < -40.0
            || screen_pos.y > screen_height() + 40.0
        {
            continue;
        }

        let accent = commodity_hud_color(facility.commodity);
        let tag = match facility.kind {
            FacilityKind::Source => format!(
                "{} {}/{}",
                facility.name.to_uppercase(),
                facility.inventory,
                facility.max_inventory
            ),
            FacilityKind::Processor => {
                if let Some(recipe) = facility.recipe {
                    if recipe.inputs[1].is_some() {
                        format!(
                            "{} {}+{} -> {}/{}",
                            facility.name.to_uppercase(),
                            facility.input_inventories[0],
                            facility.input_inventories[1],
                            facility.inventory,
                            facility.max_inventory
                        )
                    } else {
                        format!(
                            "{} IN:{} OUT:{}/{}",
                            facility.name.to_uppercase(),
                            facility.input_inventories[0],
                            facility.inventory,
                            facility.max_inventory
                        )
                    }
                } else {
                    format!(
                        "{} {}/{}",
                        facility.name.to_uppercase(),
                        facility.inventory,
                        facility.max_inventory
                    )
                }
            }
            FacilityKind::Destination => {
                format!("{} {}", facility.name.to_uppercase(), facility.total_delivered)
            }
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

        let queued = facility.queued_spawn_count();
        if queued > 0 {
            let q_tag = format!("QUEUE: {queued}");
            let q_dims = measure_text(&q_tag, None, 13, 1.0);
            let q_pad_x = 5.0;
            let q_w = q_dims.width + q_pad_x * 2.0;
            let q_h = 17.0;
            let qx = screen_pos.x - q_w * 0.5;
            let qy = by + box_h + 3.0;
            let q_accent = Color::new(1.0, 0.78, 0.28, 1.0);
            draw_rectangle(qx, qy, q_w, q_h, Color::new(0.06, 0.08, 0.12, 0.92));
            draw_rectangle_lines(qx, qy, q_w, q_h, 1.0, q_accent);
            draw_text(&q_tag, qx + q_pad_x, qy + 12.5, 13.0, q_accent);
        }
    }
}

/// Draws compact telemetry & logistics overlays in screen space.
#[allow(clippy::too_many_arguments)]
fn draw_hud(
    graph: &RoadGraph,
    logistics: &LogisticsWorld,
    sim: &TrafficSimulation,
    renderer: &InstancedWorldRenderer,
    active_seed: &str,
    paused: bool,
    time_scale: f32,
    hovered_node: Option<NodeId>,
    hovered_facility: Option<FacilityId>,
    selected_tool: Option<TrafficRuleKind>,
    any_modal_open: bool,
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
    let has_hover_hint = hovered_facility.is_some() || hovered_node.is_some();
    let top_left = top_left_hud_rect(has_hover_hint);
    let panel_x = top_left.x;
    let panel_y = top_left.y;
    let panel_w = top_left.w;
    let panel_h = top_left.h;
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
    let layout_label = if graph.is_procedural {
        if graph.bridges.is_empty() {
            format!("Map: {}N/{}R", graph.nodes.len(), graph.edges.len() / 2)
        } else {
            format!(
                "Map: {}N/{}R/{}B",
                graph.nodes.len(),
                graph.edges.len() / 2,
                graph.bridges.len()
            )
        }
    } else {
        format!("Grid: {}x{}", graph.grid_cols, graph.grid_rows)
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
            "FPS: {:>3}   Sim: {}   {}",
            get_fps(),
            mode_label,
            layout_label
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

    let seed_label = if active_seed.is_empty() {
        "Seed: (empty)".to_owned()
    } else if active_seed.chars().count() > 24 {
        let short: String = active_seed.chars().take(23).collect();
        format!("Seed: \"{}...\"", short)
    } else {
        format!("Seed: \"{}\"", active_seed)
    };
    draw_text(&seed_label, panel_x + 12.0, panel_y + 136.0, 15.0, accent_color);

    if let Some(fid) = hovered_facility {
        let fac = &logistics.facilities[fid];
        let col = commodity_hud_color(fac.commodity);
        draw_text(
            &format!("{}  (Click to open menu)", fac.name),
            panel_x + 12.0,
            panel_y + 160.0,
            16.0,
            col,
        );
    } else if let Some(node_id) = hovered_node {
        let node = &graph.nodes[node_id];
        let (hint, hint_col) = match selected_tool {
            Some(TrafficRuleKind::Yield) if !graph.supports_yield(node_id) => (
                format!("Node #{:02}: {}  (3/4-way only!)", node_id, node.rule.label()),
                Color::new(0.95, 0.45, 0.45, 1.0),
            ),
            Some(TrafficRuleKind::Yield) => (
                format!("Node #{:02}: {} -> Click street to yield", node_id, node.rule.label()),
                Color::new(0.96, 0.78, 0.30, 1.0),
            ),
            Some(tool) if node.rule.kind() == tool => (
                format!("Node #{:02}: {}  (Already set)", node_id, node.rule.label()),
                muted_color,
            ),
            Some(tool) => (
                format!(
                    "Node #{:02}: {} -> {}",
                    node_id,
                    node.rule.label(),
                    tool.label()
                ),
                farm_color,
            ),
            None if node.rule.kind() != TrafficRuleKind::StopSign => (
                format!("Node #{:02}: {}  (Click to edit)", node_id, node.rule.label()),
                Color::new(0.36, 0.78, 1.0, 1.0),
            ),
            None => (
                format!(
                    "Node #{:02}: {}  (Pick upgrade on left)",
                    node_id,
                    node.rule.label()
                ),
                Color::new(0.96, 0.78, 0.30, 1.0),
            ),
        };
        draw_text(&hint, panel_x + 12.0, panel_y + 160.0, 16.0, hint_col);
    }

    // --- Top-Right Delivery Rate & Dynamic Supply Chains Card ---
    let trucks = sim.truck_summary();
    let active_kinds = ordered_active_commodities(logistics);

    let top_right = top_right_hud_rect(top_left, logistics);
    if let Some(log_rect) = top_right {
        let log_x = log_rect.x;
        let log_y = log_rect.y;
        let log_w = log_rect.w;
        let log_h = log_rect.h;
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

        // Header + World Level badge + Funds readout
        draw_text(
            "SUPPLY CHAINS",
            log_x + 12.0,
            log_y + 24.0,
            17.0,
            title_color,
        );
        let lv_badge = Rect::new(log_x + 146.0, log_y + 10.0, 50.0, 17.0);
        draw_rectangle(
            lv_badge.x,
            lv_badge.y,
            lv_badge.w,
            lv_badge.h,
            Color::new(0.11, 0.16, 0.24, 0.94),
        );
        draw_rectangle_lines(
            lv_badge.x,
            lv_badge.y,
            lv_badge.w,
            lv_badge.h,
            1.0,
            accent_color,
        );
        let lv_label = format!("LV {}/4", logistics.world_level());
        let lvd = measure_text(&lv_label, None, 12, 1.0);
        draw_text(
            &lv_label,
            lv_badge.x + (lv_badge.w - lvd.width) * 0.5,
            lv_badge.y + 12.5,
            12.0,
            accent_color,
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

        // Highlighted Smoothed Delivery Rate & Active Goal box (dynamic for unlocked commodities)
        let primary_kind = active_kinds.first().copied().unwrap_or(CommodityKind::Circle);
        let [br, bg, bb] = primary_kind.accent_rgb();
        let rate_border = Color::new(br, bg, bb, 0.55);
        let rate_box = Rect::new(log_x + 10.0, log_y + 34.0, log_w - 20.0, 96.0);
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
            rate_border,
        );
        if active_kinds.len() <= 1 {
            let primary_rate = logistics.delivery_rate_for(primary_kind).circles_per_minute;
            draw_text(
                &format!("{}s: {:.1}/min", primary_kind.label(), primary_rate),
                rate_box.x + 10.0,
                rate_box.y + 20.0,
                15.5,
                commodity_hud_color(primary_kind),
            );
            draw_text(
                "(smoothed)",
                rate_box.x + rate_box.w - 84.0,
                rate_box.y + 20.0,
                13.0,
                muted_color,
            );
        } else if active_kinds.len() == 2 {
            let k0 = active_kinds[0];
            let k1 = active_kinds[1];
            draw_text(
                &format!(
                    "{}s: {:.1}/min",
                    k0.label(),
                    logistics.delivery_rate_for(k0).circles_per_minute
                ),
                rate_box.x + 10.0,
                rate_box.y + 20.0,
                15.0,
                commodity_hud_color(k0),
            );
            draw_text(
                &format!(
                    "{}s: {:.1}/min",
                    k1.label(),
                    logistics.delivery_rate_for(k1).circles_per_minute
                ),
                rate_box.x + 182.0,
                rate_box.y + 20.0,
                15.0,
                commodity_hud_color(k1),
            );
        } else {
            let col_w = (rate_box.w - 16.0) / active_kinds.len() as f32;
            for (slot, &k) in active_kinds.iter().enumerate() {
                let r = logistics.delivery_rate_for(k).circles_per_minute;
                draw_text(
                    &format!("{} {:.1}/m", k.short_tag(), r),
                    rate_box.x + 8.0 + slot as f32 * col_w,
                    rate_box.y + 19.5,
                    12.5,
                    commodity_hud_color(k),
                );
            }
        }

        draw_line(
            rate_box.x + 8.0,
            rate_box.y + 28.0,
            rate_box.x + rate_box.w - 8.0,
            rate_box.y + 28.0,
            1.0,
            Color::new(0.20, 0.28, 0.38, 0.70),
        );

        // Goal tier badges [1] [2] [3] [4] on top-right of goal sub-panel
        let pip_w = 16.0;
        let pip_h = 15.0;
        let pip_gap = 4.0;
        let pips_total_w = 4.0 * pip_w + 3.0 * pip_gap;
        let pip_x0 = rate_box.x + rate_box.w - 10.0 - pips_total_w;
        let pip_y = rate_box.y + 33.0;
        for idx in 0..4 {
            let px = pip_x0 + idx as f32 * (pip_w + pip_gap);
            let done = logistics.progression.completed[idx];
            let active = logistics.progression.current_goal_index == idx;
            let (bg, border, fg) = if done {
                (
                    Color::new(0.16, 0.56, 0.34, 0.36),
                    farm_color,
                    farm_color,
                )
            } else if active {
                (
                    Color::new(0.96, 0.74, 0.22, 0.22),
                    market_color,
                    market_color,
                )
            } else {
                (
                    Color::new(0.10, 0.14, 0.20, 0.80),
                    Color::new(0.24, 0.32, 0.42, 0.70),
                    Color::new(0.46, 0.54, 0.64, 0.80),
                )
            };
            draw_rectangle(px, pip_y, pip_w, pip_h, bg);
            draw_rectangle_lines(px, pip_y, pip_w, pip_h, 1.0, border);
            let label = format!("{}", idx + 1);
            let ld = measure_text(&label, None, 12, 1.0);
            draw_text(
                &label,
                px + (pip_w - ld.width) * 0.5,
                pip_y + 11.5,
                12.0,
                fg,
            );
        }

        let (goal_title, goal_detail, goal_pct, bar_col) =
            if let Some((idx, goal)) = logistics.progression.active_goal() {
                if logistics.current_goal_reached() && logistics.has_remaining_expansion() {
                    (
                        format!("GOAL {}/4 MET! Expand Map", idx + 1),
                        format!("Press Expand Map -> World Lv {}", logistics.world_level() + 1),
                        1.0,
                        farm_color,
                    )
                } else {
                    let rates = logistics.goal_rates_array();
                    let active_slots = active_kinds.len().max(1);
                    let pct = goal.progress_for_rates(rates, active_slots);
                    let title = format!(
                        "GOAL {}/4: {}",
                        idx + 1,
                        format_goal_summary(goal, &active_kinds)
                    );
                    let rows = logistics.active_goal_rows(goal);
                    let detail = if rows.is_empty() {
                        "Goal target is 0 (ready!)".to_owned()
                    } else if rows.len() == 1 {
                        let (k, cur, tgt) = rows[0];
                        format!(
                            "Progress: {:.1} / {} {}/min  ({:.0}%)",
                            cur,
                            format_goal_num(tgt),
                            k.plural_lower(),
                            pct * 100.0
                        )
                    } else {
                        let joined = rows
                            .into_iter()
                            .map(|(k, cur, tgt)| {
                                format!("{} {:.1}/{}", k.short_tag(), cur, format_goal_num(tgt))
                            })
                            .collect::<Vec<_>>()
                            .join(" ");
                        format!("{joined} ({:.0}%)", pct * 100.0)
                    };
                    let col = if pct >= 0.999 {
                        farm_color
                    } else {
                        market_color
                    };
                    (title, detail, pct, col)
                }
            } else {
                (
                    "ALL GOALS COMPLETE (4/4)".to_owned(),
                    "World Level 4 mastery reached!".to_owned(),
                    1.0,
                    farm_color,
                )
            };

        draw_text(
            &goal_title,
            rate_box.x + 10.0,
            rate_box.y + 46.0,
            13.5,
            if logistics.progression.all_completed() || logistics.can_expand() {
                farm_color
            } else {
                accent_color
            },
        );
        draw_text(
            &goal_detail,
            rate_box.x + 10.0,
            rate_box.y + 66.0,
            13.0,
            muted_color,
        );

        let prog_x = rate_box.x + 10.0;
        let prog_y = rate_box.y + 78.0;
        let prog_w = rate_box.w - 20.0;
        draw_rectangle(prog_x, prog_y, prog_w, 6.0, Color::new(0.14, 0.19, 0.27, 1.0));
        if goal_pct > 0.0 {
            draw_rectangle(
                prog_x,
                prog_y,
                (prog_w * goal_pct).max(3.0),
                6.0,
                bar_col,
            );
        }

        let describe_single_truck = |commodity: CommodityKind,
                                     src_col: Color,
                                     dst_col: Color|
         -> Option<(String, Color)> {
            let truck = sim
                .vehicles
                .iter()
                .filter_map(|v| v.as_truck())
                .find(|t| t.commodity == commodity)?;
            let src_label = logistics.facilities[truck.source_id].commodity.short_tag();
            let dst_label = if logistics.facilities[truck.dest_id].kind == FacilityKind::Processor
            {
                logistics.facilities[truck.dest_id].commodity.short_tag()
            } else {
                "Dest"
            };
            let (label, col) = match truck.phase {
                TruckPhase::HeadingToSource => (
                    format!("Truck: -> {src_label} ({}/{})", truck.cargo, truck.max_load),
                    muted_color,
                ),
                TruckPhase::LoadingAtSource {
                    bay_index,
                    wait_timer,
                    ..
                } => (
                    format!(
                        "Truck: Bay #{} Load {}/{} ({:.1}s)",
                        bay_index + 1,
                        truck.cargo,
                        truck.max_load,
                        wait_timer
                    ),
                    src_col,
                ),
                TruckPhase::HeadingToDestination => (
                    format!("Truck: -> {dst_label} ({}/{})", truck.cargo, truck.max_load),
                    dst_col,
                ),
                TruckPhase::UnloadingAtDestination {
                    bay_index,
                    wait_timer,
                    arrived_empty,
                    ..
                } => {
                    if arrived_empty {
                        (
                            format!(
                                "Truck: Bay #{} Empty Wait {:.1}s",
                                bay_index + 1,
                                wait_timer
                            ),
                            wait_color,
                        )
                    } else {
                        (
                            format!(
                                "Truck: Bay #{} Unload ({}/{})",
                                bay_index + 1,
                                truck.cargo,
                                truck.max_load
                            ),
                            dst_col,
                        )
                    }
                }
                TruckPhase::WaitingToDispatch {
                    next_phase_to_dest, ..
                } => (
                    format!(
                        "Truck: Dispatch -> {} ({}/{})",
                        if next_phase_to_dest { dst_label } else { src_label },
                        truck.cargo,
                        truck.max_load
                    ),
                    accent_color,
                ),
            };
            Some((label, col))
        };

        let compact = active_kinds.len() >= 3;
        let line_step = if compact { 15.5 } else { 18.0 };
        let div_step = if compact { 22.0 } else { 28.0 };
        let mut cursor_y = log_y + 148.0;
        for kind in &active_kinds {
            let Some(dest_fac) = logistics.destination_for(*kind) else {
                continue;
            };
            let dst_col = commodity_hud_color(*kind);
            let proc_opt = logistics.processor_for(*kind);

            draw_text(
                &format!(
                    "{} (#{:02})   Deliv: {:>3}   ${}",
                    dest_fac.name,
                    dest_fac.host_node,
                    dest_fac.total_delivered,
                    logistics.payout_for(*kind)
                ),
                log_x + 12.0,
                cursor_y,
                if compact { 14.0 } else { 15.0 },
                dst_col,
            );
            cursor_y += line_step;

            if let Some(proc_fac) = proc_opt {
                let mut feed_trucks = 0usize;
                let mut feed_queued = 0usize;
                let mut feed_routes = 0usize;
                let in_label = if let Some(recipe) = proc_fac.recipe {
                    match (recipe.inputs[0], recipe.inputs[1]) {
                        (Some(a), Some(b)) => format!(
                            "In:{}+{}({}+{})",
                            a.commodity.short_tag(),
                            b.commodity.short_tag(),
                            proc_fac.input_inventories[0],
                            proc_fac.input_inventories[1]
                        ),
                        (Some(a), None) => format!(
                            "In:{}({}/{})",
                            a.commodity.short_tag(),
                            proc_fac.input_inventories[0],
                            proc_fac.max_input_inventory
                        ),
                        _ => format!(
                            "In:{}",
                            proc_fac.input_inventories[0] + proc_fac.input_inventories[1]
                        ),
                    }
                } else {
                    format!(
                        "In:{}",
                        proc_fac.input_inventories[0] + proc_fac.input_inventories[1]
                    )
                };
                for route in &logistics.routes {
                    if route.dest_id == proc_fac.id {
                        feed_routes += 1;
                        feed_trucks += sim.trucks_on_route(route.source_id, route.dest_id);
                        feed_queued +=
                            logistics.queued_spawns_for_route(route.source_id, route.dest_id);
                    }
                }
                let out_trucks = sim.trucks_on_route(proc_fac.id, dest_fac.id);
                let out_queued = logistics.queued_spawns_for_route(proc_fac.id, dest_fac.id);
                let proc_col = commodity_hud_color(proc_fac.commodity);

                draw_text(
                    &format!(
                        "{} (#{:02}) {}  Out:{}/{} ({:.2}/s)",
                        proc_fac.name,
                        proc_fac.host_node,
                        in_label,
                        proc_fac.inventory,
                        proc_fac.max_inventory,
                        proc_fac.production_rate,
                    ),
                    log_x + 12.0,
                    cursor_y,
                    if compact { 12.5 } else { 13.5 },
                    proc_col,
                );
                cursor_y += line_step;

                if compact {
                    let feed_label = if feed_queued > 0 {
                        format!("{feed_trucks}+{feed_queued}Q T")
                    } else {
                        format!("{feed_trucks} T")
                    };
                    let out_label = if out_queued > 0 {
                        format!("{out_trucks} (+{out_queued}Q)")
                    } else {
                        out_trucks.to_string()
                    };
                    draw_text(
                        &format!(
                            "Feed routes: {} ({}) | Out Trucks: {}",
                            feed_routes, feed_label, out_label
                        ),
                        log_x + 12.0,
                        cursor_y,
                        12.5,
                        muted_color,
                    );
                    cursor_y += line_step;
                } else {
                    for route in &logistics.routes {
                        if route.dest_id == proc_fac.id {
                            let src_fac = &logistics.facilities[route.source_id];
                            let rt = sim.trucks_on_route(route.source_id, route.dest_id);
                            let rq =
                                logistics.queued_spawns_for_route(route.source_id, route.dest_id);
                            let t_str = if rq > 0 {
                                format!("{rt}+{rq}Q")
                            } else {
                                rt.to_string()
                            };
                            let src_col = commodity_hud_color(src_fac.commodity);
                            draw_text(
                                &format!(
                                    "<- {} (#{:02})  {:>2}/{} ({:.2}/s)  T:{}",
                                    src_fac.name,
                                    src_fac.host_node,
                                    src_fac.inventory,
                                    src_fac.max_inventory,
                                    src_fac.production_rate,
                                    t_str
                                ),
                                log_x + 12.0,
                                cursor_y,
                                13.5,
                                src_col,
                            );
                            cursor_y += line_step;
                        }
                    }
                    let rate = logistics.delivery_rate_for(*kind).circles_per_minute;
                    let out_label = if out_queued > 0 {
                        format!("{out_trucks} (+{out_queued}Q)")
                    } else {
                        out_trucks.to_string()
                    };
                    draw_text(
                        &format!("Out Trucks: {}  |  Rate: {:.1}/min", out_label, rate),
                        log_x + 12.0,
                        cursor_y,
                        13.5,
                        muted_color,
                    );
                    cursor_y += line_step;
                }
            } else {
                let srcs = logistics.sources_for(*kind);
                let chain_trucks = sim.truck_summary_for_commodity(*kind);
                let chain_queued = logistics.queued_spawns_for_commodity(*kind);
                let farm_color = dst_col;
                if compact {
                    let tot_inv: u32 = srcs.iter().map(|s| s.inventory).sum();
                    let tot_cap: u32 = srcs.iter().map(|s| s.max_inventory).sum();
                    let tot_rate: f32 = srcs.iter().map(|s| s.production_rate).sum();
                    draw_text(
                        &format!(
                            "{} Farms ({}): {}/{} ({:.2}/s)",
                            kind.label(),
                            srcs.len(),
                            tot_inv,
                            tot_cap,
                            tot_rate
                        ),
                        log_x + 12.0,
                        cursor_y,
                        13.0,
                        dst_col,
                    );
                    cursor_y += line_step;

                    let rate = logistics.delivery_rate_for(*kind).circles_per_minute;
                    let truck_line = if chain_queued > 0 {
                        format!(
                            "Trucks: {} (+{}Q, Cargo: {})  Rate: {:.1}/min",
                            chain_trucks.total_trucks,
                            chain_queued,
                            chain_trucks.cargo_in_transit,
                            rate
                        )
                    } else {
                        format!(
                            "Trucks: {} (Cargo: {})  Rate: {:.1}/min",
                            chain_trucks.total_trucks, chain_trucks.cargo_in_transit, rate
                        )
                    };
                    draw_text(&truck_line, log_x + 12.0, cursor_y, 12.5, muted_color);
                    cursor_y += line_step;
                } else {
                    for src_fac in &srcs {
                        let route_trucks = sim.trucks_on_route(src_fac.id, dest_fac.id);
                        let route_queued =
                            logistics.queued_spawns_for_route(src_fac.id, dest_fac.id);
                        let truck_label = if route_queued > 0 {
                            format!("{route_trucks} (+{route_queued}Q)")
                        } else {
                            route_trucks.to_string()
                        };
                        draw_text(
                            &format!(
                                "{} (#{:02})  {:>2}/{} ({:.2}/s)  Trucks: {}",
                                src_fac.name,
                                src_fac.host_node,
                                src_fac.inventory,
                                src_fac.max_inventory,
                                src_fac.production_rate,
                                truck_label
                            ),
                            log_x + 12.0,
                            cursor_y,
                            14.0,
                            farm_color,
                        );
                        cursor_y += line_step;
                    }

                    if chain_trucks.total_trucks == 0 && chain_queued == 0 {
                        draw_text(
                            "Trucks: None assigned (Click hub to add)",
                            log_x + 12.0,
                            cursor_y,
                            13.5,
                            muted_color,
                        );
                    } else if chain_trucks.total_trucks == 0 {
                        draw_text(
                            &format!("Trucks: {} queued (waiting for open bay)", chain_queued),
                            log_x + 12.0,
                            cursor_y,
                            13.5,
                            wait_color,
                        );
                    } else if chain_trucks.total_trucks == 1 && chain_queued == 0 {
                        if let Some((status, col)) =
                            describe_single_truck(*kind, farm_color, dst_col)
                        {
                            draw_text(&status, log_x + 12.0, cursor_y, 14.0, col);
                        }
                    } else if chain_queued > 0 {
                        draw_text(
                            &format!(
                                "Active ->F:{} L:{} ->{}:{} U:{}  Q:{}  Cargo: {}",
                                chain_trucks.to_source,
                                chain_trucks.loading,
                                kind.short_tag(),
                                chain_trucks.to_dest,
                                chain_trucks.unloading,
                                chain_queued,
                                chain_trucks.cargo_in_transit
                            ),
                            log_x + 12.0,
                            cursor_y,
                            13.5,
                            muted_color,
                        );
                    } else {
                        draw_text(
                            &format!(
                                "Active ->F:{} L:{} ->{}:{} U:{}  Cargo: {}",
                                chain_trucks.to_source,
                                chain_trucks.loading,
                                kind.short_tag(),
                                chain_trucks.to_dest,
                                chain_trucks.unloading,
                                chain_trucks.cargo_in_transit
                            ),
                            log_x + 12.0,
                            cursor_y,
                            13.5,
                            muted_color,
                        );
                    }
                    cursor_y += line_step;
                }
            }

            let div_y = cursor_y - 7.0;
            draw_line(
                log_x + 12.0,
                div_y,
                log_x + log_w - 12.0,
                div_y,
                1.0,
                Color::new(0.20, 0.28, 0.38, 0.70),
            );
            cursor_y += div_step - line_step;
        }

        // Combined Fleet Telemetry
        let (min_cap, max_cap) = logistics
            .routes
            .iter()
            .filter(|r| r.trucks_purchased > 0)
            .fold((u32::MAX, 0u32), |(lo, hi), r| {
                let c = r.truck_type.capacity();
                (lo.min(c), hi.max(c))
            });
        let cap_label = if max_cap == 0 {
            format!("Cap {}", TruckType::DEFAULT.capacity())
        } else if min_cap == max_cap {
            format!("Cap {max_cap}")
        } else {
            format!("Cap {min_cap}-{max_cap}")
        };
        let total_queued = logistics.total_queued_spawns();
        let fleet_title = if total_queued > 0 {
            format!(
                "FLEET: {} (+{}Q)  ({:.1} m/s | {} | {:.0}s)",
                trucks.total_trucks,
                total_queued,
                sim.truck_speed,
                cap_label,
                BAY_TIMEOUT_SECONDS
            )
        } else {
            format!(
                "FLEET: {} Trucks  ({:.1} m/s | {} | {:.0}s)",
                trucks.total_trucks, sim.truck_speed, cap_label, BAY_TIMEOUT_SECONDS
            )
        };
        draw_text(
            &fleet_title,
            log_x + 12.0,
            cursor_y,
            15.0,
            accent_color,
        );
        draw_text(
            &format!(
                "To Farm: {}   Loading: {}   To Dest: {}",
                trucks.to_source, trucks.loading, trucks.to_dest
            ),
            log_x + 12.0,
            cursor_y + 21.0,
            14.5,
            muted_color,
        );
        draw_text(
            &format!(
                "Unloading: {}   Empty Wait: {}   Cargo: {}",
                trucks.unloading, trucks.waiting_empty, trucks.cargo_in_transit
            ),
            log_x + 12.0,
            cursor_y + 41.0,
            14.5,
            if trucks.waiting_empty > 0 {
                wait_color
            } else {
                muted_color
            },
        );
        let footer_line = if total_queued > 0 {
            format!(
                "Round Trips: {}   Queued for bay: {}",
                trucks.total_round_trips, total_queued
            )
        } else {
            format!(
                "Round Trips: {}   (Open hubs for upgrades)",
                trucks.total_round_trips
            )
        };
        draw_text(
            &footer_line,
            log_x + 12.0,
            cursor_y + 61.0,
            14.5,
            if total_queued > 0 {
                wait_color
            } else {
                muted_color
            },
        );
    }

    // --- Bottom-Right Expand Map Button ---
    let expand_btn = expand_button_rect();
    let mouse = if any_modal_open {
        Vec2::new(-1000.0, -1000.0)
    } else {
        Vec2::from(mouse_position())
    };
    if let Some(step) = logistics.next_expansion_step() {
        let unlocked = logistics.can_expand();
        let next_lvl = logistics.world_level() + 1;
        let [ar, ag, ab] = step.new_destination.accent_rgb();
        let accent = Color::new(ar, ag, ab, 1.0);
        if unlocked {
            let hovered = expand_btn.contains(mouse);
            let title_str = format!("EXPAND MAP -> LV {next_lvl}");
            let subtitle = if let Some(proc_out) = step.new_processor {
                format!(
                    "+ {} -> {}",
                    proc_out.short_tag(),
                    step.new_destination.destination_name()
                )
            } else if let Some(raw) = step.new_sources.first().copied() {
                format!("+ {} Farm & Region", raw.label())
            } else {
                format!("+ {}", step.new_destination.destination_name())
            };
            draw_rectangle(
                expand_btn.x,
                expand_btn.y,
                expand_btn.w,
                expand_btn.h,
                if hovered {
                    Color::new(0.11, 0.22, 0.20, 0.96)
                } else {
                    Color::new(0.06, 0.13, 0.14, 0.94)
                },
            );
            draw_rectangle_lines(
                expand_btn.x,
                expand_btn.y,
                expand_btn.w,
                expand_btn.h,
                if hovered { 2.0 } else { 1.5 },
                accent,
            );
            let td = measure_text(&title_str, None, 15, 1.0);
            draw_text(
                &title_str,
                expand_btn.x + (expand_btn.w - td.width) * 0.5,
                expand_btn.y + 17.0,
                15.0,
                title_color,
            );
            let sd = measure_text(&subtitle, None, 12, 1.0);
            draw_text(
                &subtitle,
                expand_btn.x + (expand_btn.w - sd.width) * 0.5,
                expand_btn.y + 34.0,
                12.5,
                accent,
            );
        } else {
            let goal_num = (logistics.progression.current_goal_index + 1).min(4);
            let title_str = format!("EXPAND LOCKED (LV {})", logistics.world_level());
            let sub_str = format!("Meet Goal {goal_num}/4 -> Lv {next_lvl}");
            draw_rectangle(
                expand_btn.x,
                expand_btn.y,
                expand_btn.w,
                expand_btn.h,
                Color::new(0.05, 0.07, 0.10, 0.84),
            );
            draw_rectangle_lines(
                expand_btn.x,
                expand_btn.y,
                expand_btn.w,
                expand_btn.h,
                1.0,
                Color::new(0.24, 0.34, 0.46, 0.65),
            );
            let td = measure_text(&title_str, None, 14, 1.0);
            draw_text(
                &title_str,
                expand_btn.x + (expand_btn.w - td.width) * 0.5,
                expand_btn.y + 17.0,
                14.0,
                muted_color,
            );
            let sd = measure_text(&sub_str, None, 12, 1.0);
            draw_text(
                &sub_str,
                expand_btn.x + (expand_btn.w - sd.width) * 0.5,
                expand_btn.y + 33.5,
                12.0,
                Color::new(0.78, 0.66, 0.36, 0.90),
            );
        }
    } else {
        draw_rectangle(
            expand_btn.x,
            expand_btn.y,
            expand_btn.w,
            expand_btn.h,
            Color::new(0.05, 0.07, 0.10, 0.78),
        );
        draw_rectangle_lines(
            expand_btn.x,
            expand_btn.y,
            expand_btn.w,
            expand_btn.h,
            1.0,
            Color::new(0.24, 0.34, 0.46, 0.55),
        );
        let title_str = "MAP EXPANDED (LV 4/4)";
        let sub_str = "All regions unlocked";
        let td = measure_text(title_str, None, 14, 1.0);
        draw_text(
            title_str,
            expand_btn.x + (expand_btn.w - td.width) * 0.5,
            expand_btn.y + 17.0,
            14.0,
            muted_color,
        );
        let sd = measure_text(sub_str, None, 12, 1.0);
        draw_text(
            sub_str,
            expand_btn.x + (expand_btn.w - sd.width) * 0.5,
            expand_btn.y + 33.0,
            12.0,
            Color::new(0.55, 0.62, 0.72, 0.9),
        );
    }

    // --- Bottom Compact Controls Bar ---
    let (bar, controls_text) = bottom_controls_bar_rect();
    draw_rectangle(bar.x, bar.y, bar.w, bar.h, Color::new(0.05, 0.07, 0.10, 0.82));
    draw_rectangle_lines(
        bar.x,
        bar.y,
        bar.w,
        bar.h,
        1.0,
        Color::new(0.24, 0.34, 0.46, 0.65),
    );
    draw_text(controls_text, bar.x + 11.0, bar.y + 19.0, 14.0, muted_color);
}

fn format_goal_num(value: f32) -> String {
    if (value - value.round()).abs() < 0.05 {
        format!("{:.0}", value.round())
    } else {
        format!("{:.1}", value)
    }
}

fn format_goal_summary(goal: ProgressionGoal, chains: &[CommodityKind]) -> String {
    let active: Vec<(CommodityKind, f32)> = chains
        .iter()
        .enumerate()
        .filter_map(|(idx, &kind)| {
            let t = goal.targets_per_minute[idx];
            if t > 0.0 {
                Some((kind, t))
            } else {
                None
            }
        })
        .collect();
    match active.len() {
        0 => "0/min".to_owned(),
        1 => {
            let (kind, t) = active[0];
            format!("{} {}/min", format_goal_num(t), kind.plural_lower())
        }
        _ => {
            let joined = active
                .into_iter()
                .map(|(k, t)| format!("{} {}", format_goal_num(t), k.short_tag()))
                .collect::<Vec<_>>()
                .join(" + ");
            format!("{joined} /m")
        }
    }
}

/// Processes newly reached progression goals, updating the HUD toast notification
/// and providing the central hook point for future map expansion & feature unlocks.
fn handle_goal_completions(
    logistics: &mut LogisticsWorld,
    goal_banner: &mut Option<(String, f32)>,
) {
    let events = logistics.drain_goal_completions();
    for ev in events {
        let msg = if logistics.progression.all_completed() {
            format!(
                "GOAL {}/4 COMPLETE! All progression goals reached!",
                ev.goal_number
            )
        } else if logistics.has_remaining_expansion() {
            format!(
                "GOAL {}/4 REACHED! Press Expand Map for World Level {}!",
                ev.goal_number,
                logistics.world_level() + 1
            )
        } else {
            format!("GOAL {}/4 COMPLETE!", ev.goal_number)
        };
        *goal_banner = Some((msg, 6.0));
    }
}

fn draw_goal_completion_banner(goal_banner: &Option<(String, f32)>) {
    let Some((msg, remaining)) = goal_banner.as_ref() else {
        return;
    };
    let alpha = (*remaining / 0.8).clamp(0.0, 1.0);
    let text_dims = measure_text(msg, None, 16, 1.0);
    let box_w = (text_dims.width + 34.0).min((screen_width() - 28.0).max(160.0));
    let box_h = 34.0;
    let box_x = ((screen_width() - box_w) * 0.5).round();
    let expand_btn = expand_button_rect();
    let default_y = (screen_height() - 80.0).max(18.0);
    let box_y = if box_x + box_w > expand_btn.x - 10.0 {
        (expand_btn.y - box_h - 10.0).max(18.0)
    } else {
        default_y
    };
    draw_rectangle(
        box_x,
        box_y,
        box_w,
        box_h,
        Color::new(0.06, 0.14, 0.11, 0.94 * alpha),
    );
    draw_rectangle_lines(
        box_x,
        box_y,
        box_w,
        box_h,
        1.6,
        Color::new(0.30, 0.96, 0.58, 0.95 * alpha),
    );
    let tx = box_x + (box_w - text_dims.width) * 0.5;
    let ty = box_y + 22.5;
    draw_text(msg, tx, ty, 16.0, Color::new(0.90, 1.0, 0.94, alpha));
}

struct StartupSession {
    screen: AppScreen,
    active_seed: String,
    graph: RoadGraph,
    logistics: LogisticsWorld,
    sim: TrafficSimulation,
    camera_rig: CameraRig,
    paused_farm_rates: Vec<(FacilityId, f32)>,
    user_paused: bool,
    time_scale: f32,
    save_summary: Option<SaveSummary>,
}

fn perform_region_expansion(
    graph: &mut RoadGraph,
    logistics: &mut LogisticsWorld,
    paused_farm_rates: &mut Vec<(FacilityId, f32)>,
) -> Option<LevelUnlockSummary> {
    let before_count = logistics.facilities.len();
    let summary = logistics.expand_for_region_with_summary(graph)?;
    if !paused_farm_rates.is_empty() {
        for idx in before_count..logistics.facilities.len() {
            if matches!(
                logistics.facilities[idx].kind,
                FacilityKind::Source | FacilityKind::Processor
            ) {
                paused_farm_rates.push((idx, logistics.facilities[idx].production_rate));
                logistics.facilities[idx].production_rate = 0.0;
            }
        }
    }
    Some(summary)
}

fn apply_settings_to_logistics(
    logistics: &mut LogisticsWorld,
    settings: &GameSettings,
    paused_farm_rates: &mut [(FacilityId, f32)],
) {
    logistics.apply_cheats_tuning(
        settings.storage_capacities,
        settings.production_speeds,
        settings.base_loading_speed,
        settings.base_unloading_speed,
    );
    logistics.apply_goal_settings(settings.goals);
    for (fac_id, saved_rate) in paused_farm_rates {
        if let Some(fac) = logistics.facilities.get_mut(*fac_id) {
            if matches!(fac.kind, FacilityKind::Source | FacilityKind::Processor) {
                *saved_rate = fac.production_rate;
                fac.production_rate = 0.0;
            }
        }
    }
}

fn restore_saved_session(
    store: &dyn Storage,
    settings: &GameSettings,
    sw: f32,
    sh: f32,
) -> Option<(StartupSession, SaveSummary)> {
    let save = load_valid_save_from(store, LANES_PER_DIRECTION)?;
    let summary = save.summary();
    let restored = save.restore_world(LANES_PER_DIRECTION)?;

    let mut logistics = restored.logistics;
    let mut sim = restored.sim;
    let mut paused_farm_rates = restored.paused_farm_rates;
    apply_settings_to_logistics(&mut logistics, settings, &mut paused_farm_rates);
    sim.set_truck_speed(settings.truck_speed);

    let mut camera_rig = CameraRig::fit_graph_for_viewport(&restored.graph, &logistics, sw, sh);
    camera_rig.target = restored.camera_target;
    camera_rig.pixels_per_meter = restored.camera_ppm;

    let session = StartupSession {
        screen: AppScreen::InGame,
        active_seed: restored.active_seed,
        graph: restored.graph,
        logistics,
        sim,
        camera_rig,
        paused_farm_rates,
        user_paused: restored.user_paused,
        time_scale: restored.time_scale,
        save_summary: Some(summary.clone()),
    };
    Some((session, summary))
}

fn resolve_startup_session(
    store: &dyn Storage,
    settings: &GameSettings,
    default_seed: &str,
    sw: f32,
    sh: f32,
) -> StartupSession {
    if let Some((session, _)) = restore_saved_session(store, settings, sw, sh) {
        return session;
    }

    let (graph, logistics, sim) = generate_world(default_seed);
    let camera_rig = CameraRig::fit_graph_for_viewport(&graph, &logistics, sw, sh);
    StartupSession {
        screen: AppScreen::FrontPage,
        active_seed: default_seed.to_owned(),
        graph,
        logistics,
        sim,
        camera_rig,
        paused_farm_rates: Vec::new(),
        user_paused: false,
        time_scale: 1.0,
        save_summary: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn save_current_game(
    store: &dyn Storage,
    active_seed: &str,
    camera_rig: &CameraRig,
    user_paused: bool,
    time_scale: f32,
    paused_farm_rates: &[(FacilityId, f32)],
    graph: &RoadGraph,
    logistics: &LogisticsWorld,
    sim: &TrafficSimulation,
) -> SaveSummary {
    let save = GameSave::capture(
        active_seed,
        macroquad::miniquad::date::now(),
        camera_rig.target,
        camera_rig.pixels_per_meter,
        user_paused,
        time_scale,
        paused_farm_rates,
        graph,
        logistics,
        sim,
    );
    let summary = save.summary();
    save_game_to(store, &save);
    summary
}

#[macroquad::main(window_conf)]
async fn main() {
    // 1. Initialize storage, saved settings, and auto-load existing autosave straight into game.
    let store = default_storage();
    let mut settings = load_settings_from(&store).unwrap_or_default();

    let (mut preview_graph, mut preview_logistics, mut preview_sim) = generate_world(DEFAULT_SEED);
    preview_sim.set_truck_speed(settings.truck_speed);
    let startup = resolve_startup_session(
        &store,
        &settings,
        DEFAULT_SEED,
        screen_width(),
        screen_height(),
    );

    let mut screen = startup.screen;
    let mut active_seed = startup.active_seed;
    let mut graph = startup.graph;
    let mut logistics = startup.logistics;
    let mut sim = startup.sim;
    let mut camera_rig = startup.camera_rig;
    let mut paused_farm_rates = startup.paused_farm_rates;
    let mut user_paused = startup.user_paused;
    let mut time_scale = startup.time_scale;

    // 2. Initialize GPU instanced renderer directly against Macroquad's miniquad backend.
    let mut renderer = {
        let InternalGlContext {
            quad_context: ctx, ..
        } = unsafe { get_internal_gl() };
        InstancedWorldRenderer::new(ctx)
    };

    // 3. Configure screens, popups, & fixed-timestep state.
    let mut front_page = FrontPageUi::new();
    front_page.set_save_summary(startup.save_summary);
    let mut new_game_ui = NewGameUi::new(DEFAULT_SEED);

    let mut escape_menu = EscapeMenu::new();
    let mut settings_menu = SettingsMenu::new();
    let mut node_menu = NodeMenu::new();
    let mut intersection_menu = IntersectionMenu::new();
    let mut truck_menu = TruckMenu::new();
    let mut path_editor = PathEditor::default();
    let mut intersection_dialog = IntersectionDialog::new();
    let mut level_popup = LevelUnlockPopup::new();
    let mut accumulator = 0.0f32;
    let mut preview_accum = 0.0f32;
    let mut autosave_timer = 0.0f32;
    let mut prev_has_hover_hint = false;
    let mut hud_mouse_captured = false;
    let mut goal_banner: Option<(String, f32)> = None;

    loop {
        let frame_dt = get_frame_time().min(MAX_FRAME_DT);

        match screen {
            AppScreen::FrontPage => {
                let prev_settings = settings;
                let settings_outcome =
                    settings_menu.update_with_options(&mut settings, false, false, false, false);
                if settings != prev_settings {
                    save_settings_to(&store, &settings);
                    preview_sim.set_truck_speed(settings.truck_speed);
                }
                let action = front_page.update(settings_outcome.is_open);

                match action {
                    FrontPageAction::NewGame => {
                        let (pg, pl, mut ps) = generate_world(&new_game_ui.preview_seed);
                        ps.set_truck_speed(settings.truck_speed);
                        preview_graph = pg;
                        preview_logistics = pl;
                        preview_sim = ps;
                        preview_accum = 0.0;
                        new_game_ui.clear_transient_state();
                        renderer.invalidate_static_cache();
                        screen = AppScreen::NewGame;
                    }
                    FrontPageAction::Continue => {
                        if let Some((session, summary)) = restore_saved_session(
                            &store,
                            &settings,
                            screen_width(),
                            screen_height(),
                        ) {
                            active_seed = session.active_seed;
                            graph = session.graph;
                            logistics = session.logistics;
                            sim = session.sim;
                            paused_farm_rates = session.paused_farm_rates;
                            user_paused = session.user_paused;
                            time_scale = session.time_scale;
                            camera_rig = session.camera_rig;
                            front_page.set_save_summary(Some(summary));
                            node_menu.dismiss();
                            intersection_menu.dismiss();
                            truck_menu.reset();
                            path_editor.cancel();
                            intersection_dialog.dismiss();
                            level_popup.dismiss();
                            escape_menu.dismiss();
                            settings_menu.dismiss();
                            accumulator = 0.0;
                            autosave_timer = 0.0;
                            prev_has_hover_hint = false;
                            hud_mouse_captured = false;
                            goal_banner = None;
                            renderer.invalidate_static_cache();
                            screen = AppScreen::InGame;
                        } else {
                            front_page.set_save_summary(None);
                        }
                    }
                    FrontPageAction::OpenSettings => {
                        settings_menu.open();
                    }
                    FrontPageAction::None => {}
                }

                // Gently animate the ambient map in the background behind the Front Page.
                if screen == AppScreen::FrontPage && !settings_outcome.is_open {
                    preview_accum += frame_dt;
                    let mut substeps = 0u32;
                    while preview_accum >= FIXED_DT && substeps < 4 {
                        preview_sim.update(&mut preview_graph, &mut preview_logistics, FIXED_DT);
                        preview_accum -= FIXED_DT;
                        substeps += 1;
                    }
                    if substeps == 4 {
                        preview_accum = 0.0;
                    }
                }

                let bg_camera =
                    CameraRig::fit_graph(&preview_graph, &preview_logistics).to_camera2d();
                clear_background(BG_COLOR);
                {
                    let mut gl = unsafe { get_internal_gl() };
                    gl.flush();
                    renderer.render(
                        gl.quad_context,
                        &bg_camera,
                        &preview_graph,
                        &preview_logistics,
                        &preview_sim,
                        None,
                        None,
                        None,
                        None,
                        None,
                        YieldPlacementPreview::default(),
                    );
                }
                set_default_camera();
                front_page.draw(settings_outcome.is_open);
                settings_menu.draw_with_options(&settings, 0, false, false);
            }

            AppScreen::NewGame => {
                let prev_settings = settings;
                let settings_was_open = settings_menu.is_open;
                let ng_action = new_game_ui.update(frame_dt, settings_was_open);
                let settings_outcome = if settings_was_open {
                    settings_menu.update_with_options(&mut settings, false, false, false, false)
                } else {
                    SettingsFrameOutcome::default()
                };
                if settings != prev_settings {
                    save_settings_to(&store, &settings);
                    preview_sim.set_truck_speed(settings.truck_speed);
                }

                match ng_action {
                    NewGameAction::BackToFrontPage => {
                        front_page.clear_transient_state();
                        screen = AppScreen::FrontPage;
                    }
                    NewGameAction::OpenSettings => {
                        settings_menu.open();
                    }
                    NewGameAction::RegeneratePreview(seed) => {
                        let (pg, pl, mut ps) = generate_world(&seed);
                        ps.set_truck_speed(settings.truck_speed);
                        preview_graph = pg;
                        preview_logistics = pl;
                        preview_sim = ps;
                        preview_accum = 0.0;
                        renderer.invalidate_static_cache();
                    }
                    NewGameAction::StartGame(seed) => {
                        active_seed = seed;
                        let (new_graph, mut new_logistics, mut new_sim) =
                            generate_world(&active_seed);
                        new_logistics.apply_cheats_tuning(
                            settings.storage_capacities,
                            settings.production_speeds,
                            settings.base_loading_speed,
                            settings.base_unloading_speed,
                        );
                        new_sim.set_truck_speed(settings.truck_speed);
                        new_logistics.apply_goal_settings(settings.goals);
                        graph = new_graph;
                        logistics = new_logistics;
                        sim = new_sim;
                        paused_farm_rates.clear();
                        node_menu.dismiss();
                        intersection_menu.dismiss();
                        truck_menu.reset();
                        path_editor = PathEditor::default();
                        intersection_dialog.dismiss();
                        level_popup.dismiss();
                        escape_menu.dismiss();
                        settings_menu.dismiss();
                        accumulator = 0.0;
                        autosave_timer = 0.0;
                        user_paused = false;
                        time_scale = 1.0;
                        prev_has_hover_hint = false;
                        hud_mouse_captured = false;
                        goal_banner = None;
                        renderer.invalidate_static_cache();
                        camera_rig.reset(&graph, &logistics);

                        // Overwrite the single save slot immediately on New Game.
                        let summary = save_current_game(
                            &store,
                            &active_seed,
                            &camera_rig,
                            user_paused,
                            time_scale,
                            &paused_farm_rates,
                            &graph,
                            &logistics,
                            &sim,
                        );
                        front_page.set_save_summary(Some(summary));
                        screen = AppScreen::InGame;
                    }
                    NewGameAction::None => {}
                }

                if screen == AppScreen::NewGame {
                    let layout = NewGameLayout::compute(screen_width(), screen_height());
                    let preview_camera = preview_camera_for_bounds(
                        &preview_graph,
                        &preview_logistics,
                        layout.map_viewport,
                    );

                    clear_background(BG_COLOR);
                    new_game_ui.draw_chrome(
                        &preview_graph,
                        &preview_logistics,
                        settings_outcome.is_open,
                    );
                    {
                        let mut gl = unsafe { get_internal_gl() };
                        gl.flush();
                        renderer.render_in_viewport(
                            gl.quad_context,
                            &preview_camera,
                            &preview_graph,
                            &preview_logistics,
                            &preview_sim,
                            None,
                            None,
                            None,
                            None,
                            None,
                            YieldPlacementPreview::default(),
                            Some(layout.map_viewport),
                        );
                    }
                    set_default_camera();
                    draw_preview_world_labels(
                        &preview_camera,
                        layout.map_viewport,
                        &preview_logistics,
                    );
                    new_game_ui.draw_preview_frame_overlay();
                    settings_menu.draw_with_options(&settings, 0, false, false);
                }
            }

            AppScreen::InGame => {
                // Keep character queue drained while in gameplay so stray typing doesn't carry into menus.
                while get_char_pressed().is_some() {}

                let top_left_rect = top_left_hud_rect(prev_has_hover_hint);
                let top_right_rect = top_right_hud_rect(top_left_rect, &logistics);
                let intersection_rect = intersection_menu.panel_rect();
                let truck_rect = truck_menu.panel_rect();
                let (bottom_bar_rect, _) = bottom_controls_bar_rect();
                let settings_btn_rect = settings_button_rect();
                let expand_btn_rect = expand_button_rect();

                let mouse_screen = Vec2::from(mouse_position());
                let over_hud_chrome = top_left_rect.contains(mouse_screen)
                    || top_right_rect.map_or(false, |r| r.contains(mouse_screen))
                    || intersection_rect.contains(mouse_screen)
                    || truck_rect.contains(mouse_screen)
                    || bottom_bar_rect.contains(mouse_screen)
                    || settings_btn_rect.contains(mouse_screen)
                    || expand_btn_rect.contains(mouse_screen)
                    || path_editor
                        .panel_rect()
                        .is_some_and(|r| r.contains(mouse_screen));
                let dialog_rect = if !settings_menu.is_open
                    && !escape_menu.is_open
                    && !level_popup.is_open()
                    && !node_menu.is_open()
                    && !path_editor.is_active()
                {
                    intersection_dialog.panel_rect(&camera_rig.to_camera2d(), &graph)
                } else {
                    None
                };
                let over_hud =
                    over_hud_chrome || dialog_rect.is_some_and(|r| r.contains(mouse_screen));

                let any_mouse_pressed = is_mouse_button_pressed(MouseButton::Left)
                    || is_mouse_button_pressed(MouseButton::Right)
                    || is_mouse_button_pressed(MouseButton::Middle);
                let any_mouse_down = is_mouse_button_down(MouseButton::Left)
                    || is_mouse_button_down(MouseButton::Right)
                    || is_mouse_button_down(MouseButton::Middle);

                if any_mouse_pressed && over_hud {
                    hud_mouse_captured = true;
                }
                let block_camera_mouse = hud_mouse_captured || over_hud;
                if !any_mouse_down {
                    hud_mouse_captured = false;
                }

                // Coordinate Settings modal, Escape Menu (1: Main Menu, 2: Settings), Node Menu,
                // Path Editor, left-side Intersection tool palette, and upgraded-intersection dialog.
                let prev_settings = settings;
                let mut level_popup_outcome = LevelUnlockPopupOutcome::default();
                let mut node_outcome = NodeMenuOutcome::default();
                let mut path_editor_outcome = PathEditorOutcome::default();
                let mut escape_outcome = EscapeMenuOutcome::default();
                let mut settings_outcome = SettingsFrameOutcome::default();
                let mut intersection_outcome =
                    intersection_menu::IntersectionMenuOutcome::default();
                let mut truck_outcome = TruckMenuOutcome::default();
                let mut dialog_outcome = IntersectionDialogOutcome::default();

                intersection_menu.sanitize_selection_for_level(logistics.world_level());

                if settings_menu.is_open {
                    intersection_menu.clear_transient_state();
                    let _ = truck_menu.update(frame_dt, &mut logistics, true);
                    intersection_dialog.dismiss();
                    settings_outcome =
                        settings_menu.update_with_options(&mut settings, true, true, true, false);
                } else if escape_menu.is_open {
                    intersection_menu.clear_transient_state();
                    let _ = truck_menu.update(frame_dt, &mut logistics, true);
                    intersection_dialog.dismiss();
                    escape_outcome = escape_menu.update();
                    match escape_outcome.action {
                        EscapeMenuAction::MainMenu => {
                            settings_outcome.return_to_menu = true;
                        }
                        EscapeMenuAction::OpenSettings => {
                            settings_menu.open();
                            settings_outcome.is_open = true;
                            settings_outcome.just_opened = true;
                            settings_outcome.consumes_world_input = true;
                        }
                        EscapeMenuAction::None | EscapeMenuAction::Closed => {}
                    }
                } else if level_popup.is_open() {
                    intersection_menu.clear_transient_state();
                    let _ = truck_menu.update(frame_dt, &mut logistics, true);
                    intersection_dialog.dismiss();
                    level_popup_outcome = level_popup.update();
                    settings_outcome = SettingsFrameOutcome {
                        cheat_money_grant: settings_menu.poll_cheat_hotkeys(&settings),
                        ..Default::default()
                    };
                } else if node_menu.is_open() {
                    intersection_menu.clear_transient_state();
                    let _ = truck_menu.update(frame_dt, &mut logistics, true);
                    intersection_dialog.dismiss();
                    node_outcome = node_menu.update(frame_dt, &mut graph, &mut logistics, &mut sim);
                    if let Some(edit_req) = node_outcome.edit_request {
                        intersection_menu.clear_tool();
                        camera_rig.cancel_drag();
                        path_editor.begin(&graph, &logistics, edit_req);
                    }
                    if node_outcome.consumed_escape
                        || node_outcome.is_open
                        || node_outcome.edit_request.is_some()
                    {
                        settings_outcome = SettingsFrameOutcome {
                            cheat_money_grant: settings_menu.poll_cheat_hotkeys(&settings),
                            ..Default::default()
                        };
                    } else {
                        // Node popup just closed via outside click; check Escape or HUD Settings button.
                        escape_outcome = escape_menu.update();
                        if !escape_outcome.is_open && !escape_outcome.consumes_world_input {
                            settings_outcome = settings_menu.update_with_options(
                                &mut settings,
                                true,
                                true,
                                true,
                                false,
                            );
                        }
                    }
                } else if path_editor.is_active() {
                    intersection_menu.clear_transient_state();
                    let _ = truck_menu.update(frame_dt, &mut logistics, true);
                    path_editor_outcome =
                        path_editor.update_ui(&graph, &mut logistics, &mut sim, frame_dt);
                    if path_editor_outcome.consumed_escape
                        || path_editor_outcome.consumes_pointer_over_ui
                        || path_editor_outcome.completed
                        || path_editor_outcome.cancelled
                    {
                        settings_outcome = SettingsFrameOutcome {
                            cheat_money_grant: settings_menu.poll_cheat_hotkeys(&settings),
                            ..Default::default()
                        };
                    } else {
                        escape_outcome = escape_menu.update();
                        if !escape_outcome.is_open && !escape_outcome.consumes_world_input {
                            settings_outcome = settings_menu.update_with_options(
                                &mut settings,
                                true,
                                true,
                                true,
                                false,
                            );
                        }
                    }
                } else {
                    let _ = path_editor.update_ui(&graph, &mut logistics, &mut sim, frame_dt);
                    intersection_outcome =
                        intersection_menu.update(false, logistics.world_level());
                    truck_outcome = truck_menu.update(frame_dt, &mut logistics, false);
                    if intersection_menu.selected_tool.is_some() {
                        intersection_dialog.dismiss();
                    }
                    if !intersection_outcome.consumed_escape {
                        dialog_outcome = intersection_dialog.update(
                            &camera_rig.to_camera2d(),
                            &graph,
                            false,
                            over_hud_chrome,
                        );
                        if let Some((node_id, action)) = dialog_outcome.selected_action {
                            apply_intersection_dialog_action(&mut graph, &mut sim, node_id, action);
                            intersection_dialog.dismiss();
                        }
                        if !dialog_outcome.consumed_escape {
                            escape_outcome = escape_menu.update();
                            if !escape_outcome.is_open && !escape_outcome.consumes_world_input {
                                settings_outcome = settings_menu.update_with_options(
                                    &mut settings,
                                    true,
                                    true,
                                    true,
                                    false,
                                );
                            }
                        } else {
                            settings_outcome = SettingsFrameOutcome {
                                cheat_money_grant: settings_menu.poll_cheat_hotkeys(&settings),
                                ..Default::default()
                            };
                        }
                    } else {
                        settings_outcome = SettingsFrameOutcome {
                            cheat_money_grant: settings_menu.poll_cheat_hotkeys(&settings),
                            ..Default::default()
                        };
                    }
                }

                if settings != prev_settings {
                    save_settings_to(&store, &settings);
                }

                let production_speeds_changed = settings
                    .production_speeds
                    .iter()
                    .zip(prev_settings.production_speeds.iter())
                    .any(|(a, b)| (a - b).abs() > 1e-5);
                let goals_changed = settings
                    .goals
                    .iter()
                    .zip(prev_settings.goals.iter())
                    .any(|(a, b)| {
                        a.targets_per_minute
                            .iter()
                            .zip(b.targets_per_minute.iter())
                            .any(|(x, y)| (x - y).abs() > 1e-5)
                    });
                if settings.storage_capacities != prev_settings.storage_capacities
                    || production_speeds_changed
                    || goals_changed
                    || (settings.base_loading_speed - prev_settings.base_loading_speed).abs()
                        > 1e-5
                    || (settings.base_unloading_speed - prev_settings.base_unloading_speed).abs()
                        > 1e-5
                {
                    apply_settings_to_logistics(
                        &mut logistics,
                        &settings,
                        &mut paused_farm_rates,
                    );
                }
                if (settings.truck_speed - prev_settings.truck_speed).abs() > 1e-4 {
                    sim.set_truck_speed(settings.truck_speed);
                }

                if settings_outcome.cheat_money_grant > 0 {
                    logistics.credits = logistics
                        .credits
                        .saturating_add(settings_outcome.cheat_money_grant);
                }
                if settings_outcome.reset_goal_progress {
                    logistics.reset_goal_progress();
                    goal_banner = None;
                }

                if settings_outcome.return_to_menu {
                    let summary = save_current_game(
                        &store,
                        &active_seed,
                        &camera_rig,
                        user_paused,
                        time_scale,
                        &paused_farm_rates,
                        &graph,
                        &logistics,
                        &sim,
                    );
                    autosave_timer = 0.0;
                    node_menu.dismiss();
                    intersection_menu.dismiss();
                    truck_menu.reset();
                    path_editor = PathEditor::default();
                    intersection_dialog.dismiss();
                    level_popup.dismiss();
                    escape_menu.dismiss();
                    settings_menu.dismiss();
                    camera_rig.cancel_drag();
                    hud_mouse_captured = false;
                    goal_banner = None;
                    front_page.clear_transient_state();
                    front_page.set_save_summary(Some(summary));
                    let (pg, pl, mut ps) = generate_world(&new_game_ui.preview_seed);
                    ps.set_truck_speed(settings.truck_speed);
                    preview_graph = pg;
                    preview_logistics = pl;
                    preview_sim = ps;
                    preview_accum = 0.0;
                    renderer.invalidate_static_cache();
                    screen = AppScreen::FrontPage;
                    next_frame().await;
                    continue;
                }

                if settings_outcome.just_opened || escape_outcome.just_opened {
                    node_menu.dismiss();
                    intersection_menu.clear_transient_state();
                    truck_menu.clear_transient_state();
                    path_editor.cancel();
                    intersection_dialog.dismiss();
                    camera_rig.cancel_drag();
                    hud_mouse_captured = false;
                }

                let ui_consumes_world = settings_outcome.consumes_world_input
                    || escape_outcome.consumes_world_input
                    || level_popup_outcome.consumes_world_input
                    || node_outcome.consumes_world_input;

                if !ui_consumes_world
                    && !intersection_outcome.consumes_mouse
                    && !truck_outcome.consumes_mouse
                    && !dialog_outcome.consumes_mouse
                    && !settings_menu.is_open
                    && !escape_menu.is_open
                    && !level_popup.is_open()
                    && !node_menu.is_open()
                    && !path_editor.is_active()
                    && is_mouse_button_pressed(MouseButton::Left)
                    && expand_btn_rect.contains(mouse_screen)
                    && logistics.can_expand()
                {
                    if let Some(unlock_summary) =
                        perform_region_expansion(&mut graph, &mut logistics, &mut paused_farm_rates)
                    {
                        intersection_dialog.dismiss();
                        intersection_menu.pending_yield_node = None;
                        intersection_menu.clear_transient_state();
                        truck_menu.clear_transient_state();
                        camera_rig.reset(&graph, &logistics);
                        renderer.invalidate_static_cache();
                        autosave_timer = 0.0;
                        goal_banner = None;
                        let summary = save_current_game(
                            &store,
                            &active_seed,
                            &camera_rig,
                            user_paused,
                            time_scale,
                            &paused_farm_rates,
                            &graph,
                            &logistics,
                            &sim,
                        );
                        front_page.set_save_summary(Some(summary));
                        level_popup.open(unlock_summary);
                    }
                }

                let effective_block_camera_mouse = block_camera_mouse
                    || intersection_outcome.consumes_mouse
                    || truck_outcome.consumes_mouse
                    || path_editor_outcome.consumes_pointer_over_ui
                    || dialog_outcome.consumes_mouse;

                let mut hovered_node = None;
                let mut hovered_facility = None;
                let mut hovered_yield_arm: Option<(NodeId, YieldArm)> = None;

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
                        if paused_farm_rates.is_empty() {
                            for (idx, fac) in logistics.facilities.iter_mut().enumerate() {
                                if matches!(fac.kind, FacilityKind::Source | FacilityKind::Processor)
                                {
                                    paused_farm_rates.push((idx, fac.production_rate));
                                    fac.production_rate = 0.0;
                                }
                            }
                        } else {
                            for (idx, saved_rate) in paused_farm_rates.drain(..) {
                                if let Some(fac) = logistics.facilities.get_mut(idx) {
                                    if matches!(
                                        fac.kind,
                                        FacilityKind::Source | FacilityKind::Processor
                                    ) {
                                        fac.production_rate = saved_rate;
                                    }
                                }
                            }
                        }
                    }
                    if is_key_pressed(KeyCode::X) {
                        for fac in &mut logistics.facilities {
                            if matches!(fac.kind, FacilityKind::Source | FacilityKind::Processor) {
                                fac.clear_buffers();
                            }
                        }
                    }

                    // Camera pan/zoom, Path Editor road clicks, Source/Destination node menu click, & intersection tool placement
                    let cam_outcome = camera_rig.update(
                        frame_dt,
                        &graph,
                        &logistics,
                        settings.scroll_sensitivity,
                        false,
                        effective_block_camera_mouse,
                    );

                    let camera = camera_rig.to_camera2d();
                    let mouse_world = camera.screen_to_world(Vec2::from(mouse_position()));

                    if path_editor.is_active() {
                        if cam_outcome.right_clicked {
                            path_editor.handle_right_click(&graph);
                        }
                        if !effective_block_camera_mouse {
                            path_editor.update_hover(
                                mouse_world,
                                &graph,
                                camera_rig.pixels_per_meter,
                            );
                        } else {
                            path_editor.clear_hover();
                        }
                        if let Some(click_pos) = cam_outcome.left_click_world {
                            if !path_editor_outcome.consumes_pointer_over_ui {
                                path_editor.handle_world_click(
                                    click_pos,
                                    &mut graph,
                                    &mut logistics,
                                    &mut sim,
                                    camera_rig.pixels_per_meter,
                                );
                            }
                        }
                    } else {
                        if cam_outcome.right_clicked && intersection_menu.selected_tool.is_some() {
                            intersection_menu.clear_tool();
                        }

                        if !effective_block_camera_mouse {
                            if intersection_menu.selected_tool == Some(TrafficRuleKind::Yield) {
                            if let Some(pending_id) = intersection_menu.pending_yield_node {
                                hovered_yield_arm = graph
                                    .nodes
                                    .get(pending_id)
                                    .filter(|n| mouse_world.distance(n.position) > n.radius * 0.55)
                                    .and_then(|_| graph.pick_yield_arm_for_node(pending_id, mouse_world))
                                    .map(|arm| (pending_id, arm));
                                if hovered_yield_arm.is_none() {
                                    if let Some(WorldTarget::Intersection(node_id)) =
                                        pick_world_target(&graph, &logistics, mouse_world)
                                    {
                                        hovered_node = Some(node_id);
                                    }
                                }
                            } else {
                                let picked = pick_world_target(&graph, &logistics, mouse_world);
                                match picked {
                                    Some(WorldTarget::Intersection(node_id)) => {
                                        hovered_node = Some(node_id);
                                        if graph.supports_yield(node_id)
                                            && mouse_world.distance(graph.nodes[node_id].position)
                                                > graph.nodes[node_id].radius * 0.65
                                        {
                                            hovered_yield_arm = graph
                                                .pick_yield_arm_for_node(node_id, mouse_world)
                                                .map(|arm| (node_id, arm));
                                        }
                                    }
                                    _ => {
                                        if let Some((nid, arm)) =
                                            graph.pick_yield_approach(mouse_world)
                                        {
                                            hovered_yield_arm = Some((nid, arm));
                                        } else if let Some(WorldTarget::Facility(fid)) = picked {
                                            hovered_facility = Some(fid);
                                        }
                                    }
                                }
                            }
                        } else {
                            match pick_world_target(&graph, &logistics, mouse_world) {
                                Some(WorldTarget::Intersection(node_id)) => {
                                    hovered_node = Some(node_id);
                                }
                                Some(WorldTarget::Facility(fid)) => {
                                    hovered_facility = Some(fid);
                                }
                                None => {}
                            }
                        }
                    }

                    if let Some(click_pos) = cam_outcome.left_click_world {
                        if let Some(tool) = intersection_menu.selected_tool {
                            if is_rule_unlocked(tool, logistics.world_level()) {
                                if tool == TrafficRuleKind::Yield {
                                    if let Some(pending_id) = intersection_menu.pending_yield_node {
                                        let click_arm = graph
                                            .nodes
                                            .get(pending_id)
                                            .filter(|n| {
                                                click_pos.distance(n.position) > n.radius * 0.55
                                            })
                                            .and_then(|_| {
                                                graph.pick_yield_arm_for_node(pending_id, click_pos)
                                            });
                                        if let Some(arm) = click_arm {
                                            apply_yield_rule_and_clear_claims(
                                                &mut graph,
                                                &mut sim,
                                                pending_id,
                                                arm,
                                            );
                                            intersection_menu.pending_yield_node = None;
                                        } else if let Some(WorldTarget::Intersection(other_id)) =
                                            pick_world_target(&graph, &logistics, click_pos)
                                        {
                                            if graph.supports_yield(other_id)
                                                && other_id != pending_id
                                            {
                                                intersection_menu.pending_yield_node =
                                                    Some(other_id);
                                            } else {
                                                intersection_menu.pending_yield_node = None;
                                            }
                                        } else {
                                            intersection_menu.pending_yield_node = None;
                                        }
                                    } else {
                                        let picked =
                                            pick_world_target(&graph, &logistics, click_pos);
                                        let direct_arm = match picked {
                                            Some(WorldTarget::Intersection(nid)) => graph
                                                .nodes
                                                .get(nid)
                                                .filter(|n| {
                                                    click_pos.distance(n.position)
                                                        > n.radius * 0.65
                                                })
                                                .and_then(|_| {
                                                    graph.pick_yield_arm_for_node(nid, click_pos)
                                                })
                                                .map(|arm| (nid, arm)),
                                            _ => graph.pick_yield_approach(click_pos),
                                        };
                                        if let Some((nid, arm)) = direct_arm {
                                            apply_yield_rule_and_clear_claims(
                                                &mut graph,
                                                &mut sim,
                                                nid,
                                                arm,
                                            );
                                        } else if let Some(WorldTarget::Intersection(nid)) = picked
                                        {
                                            if graph.supports_yield(nid) {
                                                intersection_menu.pending_yield_node = Some(nid);
                                            }
                                        } else if let Some(WorldTarget::Facility(fid)) = picked {
                                            intersection_dialog.dismiss();
                                            camera_rig.cancel_drag();
                                            node_menu.open(fid);
                                        }
                                    }
                                } else {
                                    match pick_world_target(&graph, &logistics, click_pos) {
                                        Some(WorldTarget::Intersection(node_id)) => {
                                            apply_intersection_rule_and_clear_claims(
                                                &mut graph, &mut sim, node_id, tool,
                                            );
                                        }
                                        Some(WorldTarget::Facility(fid)) => {
                                            intersection_dialog.dismiss();
                                            camera_rig.cancel_drag();
                                            node_menu.open(fid);
                                        }
                                        None => {}
                                    }
                                }
                            }
                        } else {
                            match pick_world_target(&graph, &logistics, click_pos) {
                                Some(WorldTarget::Intersection(node_id)) => {
                                    if intersection_dialog.inspected_node == Some(node_id) {
                                        intersection_dialog.dismiss();
                                    } else if !intersection_dialog.open(node_id, &graph) {
                                        intersection_dialog.dismiss();
                                    }
                                }
                                Some(WorldTarget::Facility(fid)) => {
                                    intersection_dialog.dismiss();
                                    camera_rig.cancel_drag();
                                    node_menu.open(fid);
                                }
                                None => {
                                    intersection_dialog.dismiss();
                                }
                            }
                        }
                    }
                }
                } else {
                    path_editor.clear_hover();
                }
                let hud_hovered_node = hovered_node.or(hovered_yield_arm.map(|(nid, _)| nid));
                prev_has_hover_hint =
                    hovered_facility.is_some() || hud_hovered_node.is_some();

                let effective_paused = user_paused
                    || settings_outcome.is_open
                    || escape_outcome.is_open
                    || level_popup.is_open();
                let camera = camera_rig.to_camera2d();
                let highlighted_facility = node_menu.open_facility.or(hovered_facility);
                let any_modal_open = settings_menu.is_open
                    || escape_menu.is_open
                    || node_menu.is_open()
                    || level_popup.is_open();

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
                if let Some((_, remaining)) = goal_banner.as_mut() {
                    *remaining -= frame_dt;
                    if *remaining <= 0.0 {
                        goal_banner = None;
                    }
                }
                handle_goal_completions(&mut logistics, &mut goal_banner);

                // Periodic 10-second autosave while in active gameplay.
                autosave_timer += frame_dt;
                if autosave_timer >= AUTOSAVE_INTERVAL_SECONDS {
                    autosave_timer = 0.0;
                    let summary = save_current_game(
                        &store,
                        &active_seed,
                        &camera_rig,
                        user_paused,
                        time_scale,
                        &paused_farm_rates,
                        &graph,
                        &logistics,
                        &sim,
                    );
                    front_page.set_save_summary(Some(summary));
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
                        intersection_dialog.inspected_node,
                        highlighted_facility,
                        intersection_menu.selected_tool,
                        path_editor.render_view(),
                        YieldPlacementPreview {
                            pending_node: intersection_menu.pending_yield_node,
                            hovered_arm: hovered_yield_arm,
                        },
                    );
                }

                // Screen-space facility badges, HUD telemetry, left intersection menu, path editor,
                // node popup, level unlock popup, Escape menu, & settings modal.
                set_default_camera();
                draw_world_labels(&camera, &logistics);
                draw_hud(
                    &graph,
                    &logistics,
                    &sim,
                    &renderer,
                    &active_seed,
                    effective_paused,
                    time_scale,
                    hud_hovered_node,
                    hovered_facility,
                    intersection_menu.selected_tool,
                    any_modal_open,
                );
                draw_goal_completion_banner(&goal_banner);
                intersection_menu.draw(
                    any_modal_open || path_editor.is_active(),
                    logistics.world_level(),
                );
                truck_menu.draw(&logistics, any_modal_open || path_editor.is_active());
                intersection_dialog.draw(&camera, &graph, any_modal_open || path_editor.is_active());
                let yield_target_node = hovered_yield_arm.map(|(nid, _)| nid).or(hovered_node);
                intersection_menu.draw_cursor_badge(
                    hud_hovered_node.map(|nid| graph.nodes[nid].rule.kind()),
                    hovered_node.is_some_and(|nid| graph.supports_yield(nid))
                        || hovered_yield_arm.is_some(),
                    yield_target_node
                        .is_some_and(|nid| graph.nodes[nid].connected_road_count() == 4),
                    hovered_yield_arm.is_some(),
                    !any_modal_open
                        && !path_editor.is_active()
                        && !effective_block_camera_mouse
                        && !ui_consumes_world
                        && hovered_facility.is_none(),
                );
                node_menu.draw(&graph, &logistics, &sim);
                path_editor.draw_ui(&graph, &logistics);
                level_popup.draw();
                let world_chains = logistics.world_plan.destination_commodities();
                if settings_menu.is_open {
                    escape_menu.draw();
                    settings_menu.draw_with_world_chains(
                        &settings,
                        logistics.credits,
                        true,
                        true,
                        world_chains,
                    );
                } else {
                    settings_menu.draw_with_world_chains(
                        &settings,
                        logistics.credits,
                        true,
                        true,
                        world_chains,
                    );
                    escape_menu.draw();
                }
            }
        }

        next_frame().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use intersection_menu::IntersectionMenuLayout;
    use save::load_save_summary_from;
    use storage::GAME_SAVE_KEY;
    use truck_menu::TruckMenuLayout;

    fn rects_overlap(a: Rect, b: Rect) -> bool {
        a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y
    }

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

    #[test]
    fn generate_world_is_deterministic_per_seed_and_builds_connected_logistics() {
        let (g1, l1, s1) = generate_world(DEFAULT_SEED);
        let (g2, l2, s2) = generate_world(DEFAULT_SEED);
        let (g3, _, _) = generate_world("cedar-42");

        assert!(g1.is_procedural);
        assert_eq!(g1.nodes.len(), g2.nodes.len());
        assert_eq!(g1.edges.len(), g2.edges.len());
        assert_eq!(g1.expansion_stubs.len(), g2.expansion_stubs.len());
        assert!(
            g1.nodes
                .iter()
                .all(|n| (3..=4).contains(&n.connected_road_count())),
            "every intersection must connect 3 or 4 roads"
        );
        for (a, b) in g1.nodes.iter().zip(g2.nodes.iter()) {
            assert_eq!(a.position, b.position);
            assert_eq!(a.rule.label(), b.rule.label());
            assert_eq!(a.rule.kind(), TrafficRuleKind::StopSign);
        }
        assert_eq!(l1.facilities.len(), 3);
        assert_eq!(l1.routes.len(), 2);
        assert_eq!(l1.source().host_node, l2.source().host_node);
        assert_eq!(l1.destination().host_node, l2.destination().host_node);
        let mut g1_exp = g1.clone();
        let mut g2_exp = g2.clone();
        let mut l1_exp = l1.clone();
        let mut l2_exp = l2.clone();
        for expected_lvl in 2..=4u32 {
            assert!(l1_exp.expand_for_region(&mut g1_exp));
            assert!(l2_exp.expand_for_region(&mut g2_exp));
            assert_eq!(l1_exp.world_level(), expected_lvl);
            assert_eq!(l2_exp.world_level(), expected_lvl);
            assert_eq!(l1_exp.facilities.len(), l2_exp.facilities.len());
            assert_eq!(l1_exp.routes.len(), l2_exp.routes.len());
            assert_eq!(
                l1_exp.active_destination_commodities(),
                l2_exp.active_destination_commodities()
            );
            for (f1, f2) in l1_exp.facilities.iter().zip(l2_exp.facilities.iter()) {
                assert_eq!(f1.host_node, f2.host_node);
                assert_eq!(f1.kind, f2.kind);
                assert_eq!(f1.commodity, f2.commodity);
            }
        }
        assert_eq!(l1.world_bounds(), l2.world_bounds());
        assert!(s1.vehicles.is_empty());
        assert!(s2.vehicles.is_empty());
        assert_eq!(l1.total_queued_spawns(), 0);
        assert_eq!(l2.total_queued_spawns(), 0);
        assert!(l1.routes.iter().all(|r| r.trucks_purchased == 0));

        let diff_positions = g1.nodes.len() != g3.nodes.len()
            || g1
                .nodes
                .iter()
                .zip(g3.nodes.iter())
                .any(|(a, b)| a.position != b.position);
        assert!(diff_positions, "distinct seeds must produce distinct maps");
    }

    #[test]
    fn hud_panels_do_not_overlap_at_desktop_or_narrow_widths() {
        let top_left = top_left_hud_rect(true);
        let (mut graph, mut logistics, _) = generate_world(DEFAULT_SEED);

        for level in 1..=4_u32 {
            if level > 1 {
                assert!(logistics.expand_for_region(&mut graph));
            }
            assert_eq!(logistics.world_level(), level);
            let top_right_desktop =
                top_right_hud_rect_for_width(1280.0, top_left, &logistics).unwrap();
            assert!(!rects_overlap(top_left, top_right_desktop));

            let top_right_narrow =
                top_right_hud_rect_for_width(900.0, top_left, &logistics).unwrap();
            assert!(!rects_overlap(top_left, top_right_narrow));

            for (sw, sh) in [(1280.0, 800.0), (900.0, 600.0), (800.0, 600.0)] {
                let side_menu = IntersectionMenuLayout::compute(sw, sh).panel;
                let truck_menu = TruckMenuLayout::compute(sw, sh).panel;
                let expand_btn = expand_button_rect_for_size(sw, sh);
                let bottom_bar_y = sh - 28.0 - 10.0;
                assert!(!rects_overlap(top_left, side_menu));
                assert!(!rects_overlap(top_left, truck_menu));
                assert!(!rects_overlap(side_menu, truck_menu));
                assert!(!rects_overlap(side_menu, expand_btn));
                assert!(!rects_overlap(truck_menu, expand_btn));
                assert!(expand_btn.y + expand_btn.h <= bottom_bar_y - 4.0);
                if let Some(top_right) = top_right_hud_rect_for_width(sw, top_left, &logistics) {
                    assert!(!rects_overlap(top_right, side_menu));
                    assert!(!rects_overlap(top_right, truck_menu));
                    assert!(!rects_overlap(top_right, expand_btn));
                }
                assert!(side_menu.y + side_menu.h <= bottom_bar_y - 4.0);
                assert!(truck_menu.y + truck_menu.h <= bottom_bar_y - 4.0);
            }
        }
    }

    #[test]
    fn save_current_game_persists_and_overwrites_single_slot_for_continue() {
        let store = storage::MemoryStorage::new();
        let (mut g1, mut l1, mut s1) = generate_world("harbor-7");
        let cam1 = CameraRig::fit_graph_for_viewport(&g1, &l1, 1280.0, 800.0);
        l1.credits = 555;
        for _ in 0..120 {
            s1.update(&mut g1, &mut l1, FIXED_DT);
        }

        let sum1 = save_current_game(&store, "harbor-7", &cam1, false, 1.0, &[], &g1, &l1, &s1);
        assert_eq!(sum1.seed, "harbor-7");
        assert_eq!(sum1.credits, 555);
        assert_eq!(
            load_save_summary_from(&store, LANES_PER_DIRECTION).as_ref(),
            Some(&sum1)
        );

        // Starting a new game overwrites the single save slot completely.
        let (g2, l2, s2) = generate_world("river-19");
        let cam2 = CameraRig::fit_graph_for_viewport(&g2, &l2, 1280.0, 800.0);
        let sum2 = save_current_game(&store, "river-19", &cam2, false, 1.0, &[], &g2, &l2, &s2);
        assert_eq!(sum2.seed, "river-19");
        let loaded = load_valid_save_from(&store, LANES_PER_DIRECTION)
            .and_then(|s| s.restore_world(LANES_PER_DIRECTION))
            .unwrap();
        assert_eq!(loaded.active_seed, "river-19");
        assert_eq!(loaded.logistics.credits, l2.credits);
    }

    #[test]
    fn startup_skips_menus_when_autosave_exists_and_shows_front_page_otherwise() {
        let store = storage::MemoryStorage::new();
        let settings = GameSettings::default();

        // 1. No autosave -> starts on FrontPage.
        let no_save = resolve_startup_session(&store, &settings, DEFAULT_SEED, 1280.0, 800.0);
        assert_eq!(no_save.screen, AppScreen::FrontPage);
        assert!(no_save.save_summary.is_none());

        // 2. Corrupt/outdated autosave -> falls back to FrontPage.
        store.set(GAME_SAVE_KEY, "{\"version\":999}");
        let bad_save = resolve_startup_session(&store, &settings, DEFAULT_SEED, 1280.0, 800.0);
        assert_eq!(bad_save.screen, AppScreen::FrontPage);
        assert!(bad_save.save_summary.is_none());

        // 3. Valid autosave -> skips FrontPage and NewGame straight into InGame.
        let (mut g, mut l, mut s) = generate_world("cedar-42");
        let mut cam = CameraRig::fit_graph_for_viewport(&g, &l, 1280.0, 800.0);
        cam.target = Vec2::new(18.0, -9.0);
        cam.pixels_per_meter = 2.5;
        l.credits = 777;
        for _ in 0..90 {
            s.update(&mut g, &mut l, FIXED_DT);
        }
        save_current_game(&store, "cedar-42", &cam, true, 2.0, &[], &g, &l, &s);

        let auto_loaded = resolve_startup_session(&store, &settings, DEFAULT_SEED, 1280.0, 800.0);
        assert_eq!(auto_loaded.screen, AppScreen::InGame);
        assert_eq!(auto_loaded.active_seed, "cedar-42");
        assert_eq!(auto_loaded.logistics.credits, 777);
        assert_eq!(auto_loaded.camera_rig.target, Vec2::new(18.0, -9.0));
        assert!((auto_loaded.camera_rig.pixels_per_meter - 2.5).abs() < 1e-6);
        assert!(auto_loaded.user_paused);
        assert!((auto_loaded.time_scale - 2.0).abs() < 1e-6);
        assert_eq!(
            auto_loaded.save_summary.as_ref().map(|s| s.seed.as_str()),
            Some("cedar-42")
        );
    }

    #[test]
    fn clicking_intersection_in_front_of_buildings_cycles_rule_instead_of_opening_building() {
        use road_graph::TrafficRule;

        let (mut graph, mut logistics, mut sim) = generate_world(DEFAULT_SEED);
        let farm_id = logistics.source_id;
        let market_id = logistics.dest_id;
        assert_eq!(
            sim.purchase_and_spawn_route_truck_at(&graph, &mut logistics, 0, farm_id),
            Some(true)
        );
        let farm_host = logistics.facilities[farm_id].host_node;
        let market_host = logistics.facilities[market_id].host_node;

        // Clicking the buildings themselves selects the facilities.
        assert_eq!(
            pick_world_target(&graph, &logistics, logistics.facilities[farm_id].block_center),
            Some(WorldTarget::Facility(farm_id))
        );
        assert_eq!(
            pick_world_target(
                &graph,
                &logistics,
                logistics.facilities[market_id].block_center
            ),
            Some(WorldTarget::Facility(market_id))
        );

        // Clicking the intersections in front of Farm and Market selects the intersections
        // and cycles them through all 4 intersection types cleanly.
        for (fid, host_id) in [(farm_id, farm_host), (market_id, market_host)] {
            let host_pos = graph.nodes[host_id].position;
            let driveway_side_rim =
                host_pos + logistics.facilities[fid].fwd() * (graph.nodes[host_id].radius * 1.1);

            assert_eq!(
                pick_world_target(&graph, &logistics, host_pos),
                Some(WorldTarget::Intersection(host_id))
            );
            assert_eq!(
                pick_world_target(&graph, &logistics, driveway_side_rim),
                Some(WorldTarget::Intersection(host_id))
            );

            sim.vehicles[0].claimed_node = Some(host_id);
            let mut seen_labels = Vec::new();
            for _ in 0..4 {
                let next_rule =
                    cycle_intersection_and_clear_claims(&mut graph, &mut sim, host_id).unwrap();
                seen_labels.push(next_rule.label());
                assert_eq!(sim.vehicles[0].claimed_node, None);
                assert_eq!(
                    pick_world_target(&graph, &logistics, host_pos),
                    Some(WorldTarget::Intersection(host_id))
                );
            }
            let expected_labels: &[&str] = if graph.supports_yield(host_id) {
                &["Yield", "All-Way Stop", "Traffic Light", "Roundabout"]
            } else {
                &["All-Way Stop", "Traffic Light", "Roundabout"]
            };
            for &expected in expected_labels {
                assert!(
                    seen_labels.contains(&expected),
                    "Expected cycling host node #{host_id} to visit {expected}, got {seen_labels:?}"
                );
            }

            // Leave host intersection as a TrafficLight and verify simulation still runs cleanly.
            while !matches!(graph.nodes[host_id].rule, TrafficRule::TrafficLight(_)) {
                cycle_intersection_and_clear_claims(&mut graph, &mut sim, host_id).unwrap();
            }
        }

        // Advance simulation with signalized host intersections and verify truck completes deliveries.
        for _ in 0..(240 * 60) {
            sim.update(&mut graph, &mut logistics, FIXED_DT);
        }
        assert!(
            logistics.destination().total_delivered > 0,
            "Expected Market deliveries within 240s, got {}",
            logistics.destination().total_delivered
        );
    }

    #[test]
    fn selecting_roundabout_tool_applies_roundabouts_to_clicked_intersections() {
        use road_graph::TrafficRule;

        let (mut graph, mut logistics, mut sim) = generate_world(DEFAULT_SEED);
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut logistics, 0));
        assert!(graph
            .nodes
            .iter()
            .all(|n| n.rule.kind() == TrafficRuleKind::StopSign));

        let mut tool_menu = IntersectionMenu::new();
        tool_menu.select_or_toggle(TrafficRuleKind::Roundabout);
        let selected = tool_menu.selected_tool.expect("roundabout tool active");

        // Apply Roundabout directly to two clicked intersections while leaving others as 4-Way Stops.
        let target_nodes = [0usize, logistics.destination().host_node];
        for &nid in &target_nodes {
            let click_pos = graph.nodes[nid].position;
            let WorldTarget::Intersection(picked) =
                pick_world_target(&graph, &logistics, click_pos).unwrap()
            else {
                panic!("expected intersection target");
            };
            sim.vehicles[0].claimed_node = Some(picked);
            let applied =
                apply_intersection_rule_and_clear_claims(&mut graph, &mut sim, picked, selected)
                    .expect("node converts directly to roundabout");
            assert!(matches!(applied, TrafficRule::Roundabout { .. }));
            assert_eq!(sim.vehicles[0].claimed_node, None);
            assert!(graph.nodes[picked].radius > graph.nodes[picked].base_radius + 2.0);
        }

        for node in &graph.nodes {
            if target_nodes.contains(&node.id) {
                assert_eq!(node.rule.kind(), TrafficRuleKind::Roundabout);
            } else {
                assert_eq!(node.rule.kind(), TrafficRuleKind::StopSign);
            }
        }

        // Simulation runs cleanly after converting multiple intersections to roundabouts.
        for _ in 0..(120 * 60) {
            sim.update(&mut graph, &mut logistics, FIXED_DT);
        }
        assert!(logistics.destination().total_delivered > 0);
    }

    #[test]
    fn cheats_production_speeds_apply_live_and_preserve_paused_farms() {
        let store = storage::MemoryStorage::new();
        let (mut graph, mut logistics, sim) = generate_world(DEFAULT_SEED);
        let cam = CameraRig::fit_graph_for_viewport(&graph, &logistics, 1280.0, 800.0);
        logistics.credits = 500;
        let farm1_id = logistics.source_id;
        let farm2_id = logistics.sources_for(logistics.starting_commodity)[1].id;

        assert!(logistics.buy_upgrade(
            farm1_id,
            logistics::NodeUpgradeKind::ProductionSpeed,
            &mut graph
        ));
        assert!((logistics.facilities[farm1_id].production_rate - 1.65).abs() < 1e-5);
        assert!((logistics.facilities[farm2_id].production_rate - 1.15).abs() < 1e-5);

        let mut paused = vec![
            (farm1_id, logistics.facilities[farm1_id].production_rate),
            (farm2_id, logistics.facilities[farm2_id].production_rate),
        ];
        logistics.facilities[farm1_id].production_rate = 0.0;
        logistics.facilities[farm2_id].production_rate = 0.0;

        assert!(perform_region_expansion(
            &mut graph,
            &mut logistics,
            &mut paused
        )
        .is_some());
        assert!(paused.len() >= 3);
        let expanded_ids: Vec<usize> = paused[2..].iter().map(|&(fid, _)| fid).collect();
        for &eid in &expanded_ids {
            assert_eq!(logistics.facilities[eid].production_rate, 0.0);
        }

        let mut settings = GameSettings::default();
        settings.set_production_speed(0, 0.90);
        settings.set_production_speed(1, 2.80);
        settings.set_truck_speed(21.0);

        apply_settings_to_logistics(&mut logistics, &settings, &mut paused);
        assert_eq!(logistics.facilities[farm1_id].production_rate, 0.0);
        assert_eq!(logistics.facilities[farm2_id].production_rate, 0.0);
        for &eid in &expanded_ids {
            assert_eq!(logistics.facilities[eid].production_rate, 0.0);
        }
        assert!((paused[0].1 - 2.80).abs() < 1e-5);
        assert!((paused[1].1 - 0.90).abs() < 1e-5);
        for &(_, saved_rate) in &paused[2..] {
            assert!((saved_rate - 0.90).abs() < 1e-5);
        }

        save_current_game(
            &store,
            DEFAULT_SEED,
            &cam,
            false,
            1.0,
            &paused,
            &graph,
            &logistics,
            &sim,
        );
        let (restored, _) =
            restore_saved_session(&store, &settings, 1280.0, 800.0).expect("restored");
        assert_eq!(restored.logistics.facilities[farm1_id].production_rate, 0.0);
        assert_eq!(restored.logistics.facilities[farm2_id].production_rate, 0.0);
        assert!((restored.paused_farm_rates[0].1 - 2.80).abs() < 1e-5);
        assert!((restored.paused_farm_rates[1].1 - 0.90).abs() < 1e-5);
        assert_eq!(restored.paused_farm_rates.len(), paused.len());
        assert!((restored.sim.truck_speed - 21.0).abs() < 1e-5);
    }

    #[test]
    fn progression_goals_integrate_with_settings_sim_banner_and_save() {
        let store = storage::MemoryStorage::new();
        let (mut graph, mut logistics, mut sim) = generate_world(DEFAULT_SEED);
        let cam = CameraRig::fit_graph_for_viewport(&graph, &logistics, 1280.0, 800.0);
        let mut paused = Vec::new();

        // Live cheat goal edits apply immediately to logistics progression.
        let mut settings = GameSettings::default();
        settings.set_goal_target(0, 0, 5.0);
        settings.set_goal_target(1, 0, 8.0);
        apply_settings_to_logistics(&mut logistics, &settings, &mut paused);
        assert!((logistics.progression.goals[0].targets_per_minute[0] - 5.0).abs() < 1e-5);
        assert!((logistics.progression.goals[1].targets_per_minute[0] - 8.0).abs() < 1e-5);

        // Restore default Goal 1 (3.0/min): verify an initial trip at default 1.15/min
        // farm speed does not spike to 3.0/min prematurely, then boost production and intersection
        // flow so real simulated truck deliveries sustain >= 3.0/min and trigger Goal 1.
        settings.reset_cheats();
        apply_settings_to_logistics(&mut logistics, &settings, &mut paused);
        assert!((logistics.progression.goals[0].targets_per_minute[0] - 3.0).abs() < 1e-5);
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut logistics, 0));

        let mut goal_banner: Option<(String, f32)> = None;
        for _ in 0..(60 * 60) {
            sim.update(&mut graph, &mut logistics, FIXED_DT);
            handle_goal_completions(&mut logistics, &mut goal_banner);
            assert!(
                goal_banner.is_none(),
                "Goal 1 should not trigger falsely on a single burst during the first 60s"
            );
        }

        settings.set_production_speed(0, 6.0);
        apply_settings_to_logistics(&mut logistics, &settings, &mut paused);
        logistics.credits = 1000;
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut logistics, 0));
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut logistics, 0));
        for nid in 0..graph.nodes.len() {
            apply_intersection_rule_and_clear_claims(
                &mut graph,
                &mut sim,
                nid,
                TrafficRuleKind::Roundabout,
            );
        }

        let mut saw_banner = false;
        for _ in 0..(360 * 60) {
            sim.update(&mut graph, &mut logistics, FIXED_DT);
            handle_goal_completions(&mut logistics, &mut goal_banner);
            if goal_banner.is_some() {
                saw_banner = true;
                break;
            }
        }
        assert!(
            saw_banner,
            "expected simulated truck deliveries to complete Goal 1 (3.0/min); rate={}, delivered={}, prod_rate={}, trucks={:?}",
            logistics.delivery_rate_for(logistics.facilities[logistics.source_id].commodity).circles_per_minute,
            logistics.destination().total_delivered,
            logistics.facilities[logistics.source_id].production_rate,
            sim.truck_summary()
        );
        assert!(logistics.progression.completed[0]);
        assert_eq!(
            logistics.progression.current_goal_index, 0,
            "Goal 1 must not auto-advance until Expand Map is pressed"
        );
        assert!(logistics.can_expand());
        assert_eq!(logistics.world_level(), 1);
        assert!(
            goal_banner
                .as_ref()
                .is_some_and(|(m, _)| m.contains("Expand Map") && m.contains("Level 2")),
            "expected Expand Map prompt in banner, got {:?}",
            goal_banner
        );

        save_current_game(
            &store,
            DEFAULT_SEED,
            &cam,
            false,
            1.0,
            &paused,
            &graph,
            &logistics,
            &sim,
        );
        let (restored, _) =
            restore_saved_session(&store, &settings, 1280.0, 800.0).expect("restored");
        assert_eq!(
            restored.logistics.progression.completed,
            logistics.progression.completed
        );
        assert_eq!(
            restored.logistics.progression.current_goal_index,
            logistics.progression.current_goal_index
        );
        assert!(restored.logistics.can_expand());
        for i in 0..4 {
            for slot in 0..logistics::MAX_GOAL_TARGETS {
                assert!(
                    (restored.logistics.progression.goals[i].targets_per_minute[slot]
                        - logistics.progression.goals[i].targets_per_minute[slot])
                        .abs()
                        < 1e-5
                );
            }
        }

        // Expanding the map unlocks Level 2, advances current_goal_index to 1, and feeds LevelUnlockPopup.
        let summary = perform_region_expansion(&mut graph, &mut logistics, &mut paused)
            .expect("Level 1->2 expansion succeeds");
        assert_eq!(summary.previous_level, 1);
        assert_eq!(summary.new_level, 2);
        assert!(summary.unlocked_intersections);
        assert!(summary.new_commodity.is_some());
        assert_eq!(logistics.world_level(), 2);
        assert_eq!(logistics.progression.current_goal_index, 1);
        assert!(!logistics.can_expand());

        let mut popup = LevelUnlockPopup::new();
        popup.open(summary);
        assert!(popup.is_open());
        popup.dismiss();
        assert!(!popup.is_open());

        // Verify draining after handle_goal_completions is empty and reset clears progress for current level.
        assert!(logistics.drain_goal_completions().is_empty());
        logistics.reset_goal_progress();
        assert!(!logistics.progression.completed[1]);
        assert_eq!(logistics.progression.current_goal_index, 1);
    }

    #[test]
    fn world_progression_gates_four_levels_and_unlocks_intersections_on_expand() {
        let (mut graph, mut logistics, _) = generate_world(DEFAULT_SEED);
        let mut paused = Vec::new();
        let mut settings = GameSettings::default();
        for goal_idx in 0..4 {
            for slot_idx in 0..logistics::MAX_GOAL_TARGETS {
                settings.set_goal_target(goal_idx, slot_idx, 0.0);
            }
        }
        apply_settings_to_logistics(&mut logistics, &settings, &mut paused);

        // Level 1: only Yield is unlocked, starting map nodes default to StopSign.
        assert_eq!(logistics.world_level(), 1);
        assert!(graph
            .nodes
            .iter()
            .all(|n| n.rule.kind() == TrafficRuleKind::StopSign));
        assert!(is_rule_unlocked(TrafficRuleKind::Yield, logistics.world_level()));
        assert!(!is_rule_unlocked(TrafficRuleKind::StopSign, logistics.world_level()));
        assert!(!is_rule_unlocked(TrafficRuleKind::TrafficLight, logistics.world_level()));
        assert!(!is_rule_unlocked(TrafficRuleKind::Roundabout, logistics.world_level()));

        let mut menu = IntersectionMenu::new();
        assert!(!menu.select_or_toggle_for_level(TrafficRuleKind::Roundabout, logistics.world_level()));
        assert!(menu.select_or_toggle_for_level(TrafficRuleKind::Yield, logistics.world_level()));

        // Goal 1 (0/min cheat) becomes ready immediately, unlocks Expand Map, and waits on player.
        assert!(!logistics.progression.completed[0]);
        logistics
            .progression
            .evaluate_for_slots([0.0; logistics::MAX_GOAL_TARGETS], 1);
        assert!(logistics.progression.completed[0]);
        assert_eq!(logistics.progression.current_goal_index, 0);
        assert!(logistics.can_expand());

        // Level 1 -> Level 2 unlocks intersections & adds new chain at Lv 2.
        let s2 = perform_region_expansion(&mut graph, &mut logistics, &mut paused).unwrap();
        assert_eq!(s2.new_level, 2);
        assert!(s2.unlocked_intersections);
        assert!(s2.new_commodity.is_some());
        assert_eq!(logistics.world_level(), 2);
        assert_eq!(logistics.active_destination_commodities().len(), 2);
        assert!(TrafficRuleKind::ALL
            .iter()
            .all(|&k| is_rule_unlocked(k, logistics.world_level())));

        // Goal 2 -> Level 3 unlocks 3rd chain.
        logistics
            .progression
            .evaluate_for_slots([0.0; logistics::MAX_GOAL_TARGETS], 2);
        assert!(logistics.can_expand());
        let s3 = perform_region_expansion(&mut graph, &mut logistics, &mut paused).unwrap();
        assert_eq!(s3.new_level, 3);
        assert!(!s3.unlocked_intersections);
        assert!(s3.new_commodity.is_some());
        assert_eq!(logistics.active_destination_commodities().len(), 3);

        // Goal 3 -> Level 4 unlocks 4th chain.
        logistics
            .progression
            .evaluate_for_slots([0.0; logistics::MAX_GOAL_TARGETS], 3);
        assert!(logistics.can_expand());
        let s4 = perform_region_expansion(&mut graph, &mut logistics, &mut paused).unwrap();
        assert_eq!(s4.new_level, 4);
        assert!(!s4.unlocked_intersections);
        assert!(s4.new_commodity.is_some());
        assert_eq!(logistics.active_destination_commodities().len(), 4);
        assert!(!logistics.has_remaining_expansion());

        // Goal 4 completes all tiers.
        logistics
            .progression
            .evaluate_for_slots([0.0; logistics::MAX_GOAL_TARGETS], 4);
        assert!(logistics.progression.all_completed());
        assert!(!logistics.can_expand());
    }

    #[test]
    fn clicking_upgraded_intersection_opens_dialog_and_remove_restores_all_way_stop() {
        use intersection_dialog::{dialog_options_for_rule, IntersectionDialog};
        use intersection_menu::IntersectionMenuLayout;

        let (mut graph, mut logistics, mut sim) = generate_world(DEFAULT_SEED);
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut logistics, 0));
        let menu_layout = IntersectionMenuLayout::compute(1280.0, 800.0);
        assert!(!menu_layout
            .rows
            .iter()
            .any(|(kind, _, _)| *kind == TrafficRuleKind::StopSign));

        let three_way = graph
            .nodes
            .iter()
            .position(|n| graph.is_three_way_intersection(n.id))
            .expect("Expected 3-way intersection");
        let base_r = graph.nodes[three_way].base_radius;
        let arm = graph.default_yield_arm(three_way).unwrap();

        let mut dialog = IntersectionDialog::new();
        assert!(!dialog.open(three_way, &graph));

        // 1. Roundabout -> opens dialog with "Remove roundabout" -> Remove restores All-Way Stop
        apply_intersection_rule_and_clear_claims(
            &mut graph,
            &mut sim,
            three_way,
            TrafficRuleKind::Roundabout,
        )
        .unwrap();
        assert!(graph.nodes[three_way].radius > base_r + 2.0);
        assert!(dialog.open(three_way, &graph));
        let opts = dialog_options_for_rule(graph.nodes[three_way].rule.kind());
        assert_eq!(opts[0].label, "Remove roundabout");
        sim.vehicles[0].claimed_node = Some(three_way);
        assert!(apply_intersection_dialog_action(
            &mut graph,
            &mut sim,
            three_way,
            opts[0].action
        ));
        assert_eq!(graph.nodes[three_way].rule.kind(), TrafficRuleKind::StopSign);
        assert_eq!(graph.nodes[three_way].rule.label(), "All-Way Stop");
        assert!((graph.nodes[three_way].radius - base_r).abs() < 1e-4);
        assert_eq!(sim.vehicles[0].claimed_node, None);
        assert!(!dialog.open(three_way, &graph));

        // 2. Traffic Light -> opens dialog with "Remove traffic light" -> Remove restores All-Way Stop
        apply_intersection_rule_and_clear_claims(
            &mut graph,
            &mut sim,
            three_way,
            TrafficRuleKind::TrafficLight,
        )
        .unwrap();
        assert!(dialog.open(three_way, &graph));
        let opts = dialog_options_for_rule(graph.nodes[three_way].rule.kind());
        assert_eq!(opts[0].label, "Remove traffic light");
        assert!(apply_intersection_dialog_action(
            &mut graph,
            &mut sim,
            three_way,
            opts[0].action
        ));
        assert_eq!(graph.nodes[three_way].rule.kind(), TrafficRuleKind::StopSign);

        // 3. Yield -> opens dialog with "Remove yield" -> Remove restores All-Way Stop
        apply_yield_rule_and_clear_claims(&mut graph, &mut sim, three_way, arm).unwrap();
        assert!(dialog.open(three_way, &graph));
        let opts = dialog_options_for_rule(graph.nodes[three_way].rule.kind());
        assert_eq!(opts[0].label, "Remove yield");
        assert!(apply_intersection_dialog_action(
            &mut graph,
            &mut sim,
            three_way,
            opts[0].action
        ));
        assert_eq!(graph.nodes[three_way].rule.kind(), TrafficRuleKind::StopSign);
    }

    #[test]
    fn yield_tool_selects_three_and_four_way_streets_with_opposite_pairing() {
        let (mut graph, mut logistics, mut sim) = generate_world(DEFAULT_SEED);
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut logistics, 0));
        let three_way = graph
            .nodes
            .iter()
            .position(|n| graph.is_three_way_intersection(n.id))
            .expect("Expected 3-way intersection");
        let four_way = graph
            .nodes
            .iter()
            .position(|n| n.connected_road_count() == 4)
            .expect("Expected 4-way intersection");

        // Accepts clicking any of the 3 connected streets on a 3-way intersection.
        let arms = graph.node_yield_arms(three_way);
        assert_eq!(arms.len(), 3);
        let node_pos = graph.nodes[three_way].position;
        let sample_dist = graph.nodes[three_way].radius + 14.0;
        for &arm in &arms {
            let dir = graph.arm_outward_dir(three_way, arm);
            let street_click = node_pos + dir * sample_dist;
            let (picked_node, picked_arm) = graph
                .pick_yield_approach(street_click)
                .expect("Clicking street near 3-way node should pick its YieldArm");
            assert_eq!(picked_node, three_way);
            assert_eq!(picked_arm, arm);

            sim.vehicles[0].claimed_node = Some(three_way);
            let rule =
                apply_yield_rule_and_clear_claims(&mut graph, &mut sim, picked_node, picked_arm)
                    .expect("Valid 3-way Yield should apply");
            assert!(matches!(
                rule,
                road_graph::TrafficRule::Yield { yield_arm, secondary_arm: None } if yield_arm == arm
            ));
            assert_eq!(sim.vehicles[0].claimed_node, None);
        }

        // Accepts clicking any of the 4 connected streets on a 4-way intersection and auto-pairs
        // the opposite street across the intersection.
        let arms4 = graph.node_yield_arms(four_way);
        assert_eq!(arms4.len(), 4);
        let node4_pos = graph.nodes[four_way].position;
        let sample4_dist = graph.nodes[four_way].radius + 14.0;
        for &arm in &arms4 {
            let dir = graph.arm_outward_dir(four_way, arm);
            let street_click = node4_pos + dir * sample4_dist;
            let (picked_node, picked_arm) = graph
                .pick_yield_approach(street_click)
                .expect("Clicking street near 4-way node should pick its YieldArm");
            assert_eq!(picked_node, four_way);
            assert_eq!(picked_arm, arm);

            let opp = graph
                .opposite_yield_arm(four_way, arm)
                .expect("4-way intersection should resolve opposite arm");
            if !graph.nodes[four_way].rule.yield_matches_arm(arm) {
                sim.vehicles[0].claimed_node = Some(four_way);
                let rule =
                    apply_yield_rule_and_clear_claims(&mut graph, &mut sim, picked_node, picked_arm)
                        .expect("Valid 4-way Yield should apply");
                assert!(matches!(
                    rule,
                    road_graph::TrafficRule::Yield {
                        yield_arm,
                        secondary_arm: Some(sec)
                    } if yield_arm == arm && sec == opp
                ));
                assert_eq!(sim.vehicles[0].claimed_node, None);
            }
        }
    }
}
