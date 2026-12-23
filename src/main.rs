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

use macroquad::miniquad;
use macroquad::prelude::*;

use logistics::{
    FacilityId, FacilityKind, LogisticsWorld, BAY_TIMEOUT_SECONDS, DELIVERY_RATE_WINDOW_SECONDS,
};
use node_menu::{NodeMenu, NodeMenuOutcome};
use renderer::InstancedWorldRenderer;
use road_graph::{hash_seed, NodeId, RoadGraph};
use settings::{GameSettings, SettingsFrameOutcome, SettingsMenu, HUD_BUTTON_WIDTH};
use vehicle::{TrafficSimulation, TruckPhase, TRUCK_MAX_LOAD};

/// Deterministic fixed simulation step (60 Hz) decoupled from frame rate.
const FIXED_DT: f32 = 1.0 / 60.0;
const MAX_FRAME_DT: f32 = 0.1;
const LANES_PER_DIRECTION: usize = 1;
const DELIVERY_TRUCK_COUNT: usize = 1;
const AMBIENT_VEHICLE_COUNT: usize = 0;
const DEFAULT_SEED: &str = "harbor-7";
const MAX_SEED_CHARS: usize = 32;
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
    let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
    let mut sim = TrafficSimulation::new(numeric_seed ^ 0x5452_4146_4649_4331);
    sim.spawn_mixed_fleet(
        &graph,
        &mut logistics,
        DELIVERY_TRUCK_COUNT,
        AMBIENT_VEHICLE_COUNT,
    );
    (graph, logistics, sim)
}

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
    fn fit_graph(graph: &RoadGraph, logistics: &LogisticsWorld) -> Self {
        let (g_min, g_max) = graph.world_bounds();
        let (l_min, l_max) = logistics.world_bounds();
        let min_b = g_min.min(l_min);
        let max_b = g_max.max(l_max);
        let span = max_b - min_b;
        let fit_w = (screen_width() * 0.86) / span.x.max(1.0);
        let fit_h = (screen_height() * 0.76) / span.y.max(1.0);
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

    fn reset(&mut self, graph: &RoadGraph, logistics: &LogisticsWorld) {
        let fitted = Self::fit_graph(graph, logistics);
        self.target = fitted.target;
        self.pixels_per_meter = fitted.pixels_per_meter;
        self.cancel_drag();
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
        logistics: &LogisticsWorld,
        scroll_sensitivity: f32,
        block_keys: bool,
        block_mouse: bool,
    ) -> Option<Vec2> {
        let mut clicked_world: Option<Vec2> = None;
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
            return None;
        }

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

#[derive(Default)]
struct KeyRepeatState {
    hold_time: f32,
    repeat_accum: f32,
}

impl KeyRepeatState {
    fn step(&mut self, key: KeyCode, dt: f32) -> bool {
        if is_key_pressed(key) {
            self.hold_time = 0.0;
            self.repeat_accum = 0.0;
            return true;
        }
        if is_key_down(key) {
            self.hold_time += dt;
            if self.hold_time >= 0.36 {
                self.repeat_accum += dt;
                if self.repeat_accum >= 0.042 {
                    self.repeat_accum -= 0.042;
                    return true;
                }
            }
        } else {
            self.hold_time = 0.0;
            self.repeat_accum = 0.0;
        }
        false
    }
}

struct SeedUiUpdate {
    regenerate: bool,
    consumed_escape: bool,
    block_camera_keys: bool,
    block_camera_mouse: bool,
}

#[derive(Clone, Copy, Debug)]
struct SeedPanelLayout {
    panel: Rect,
    input: Rect,
    button: Rect,
}

/// Interactive HUD widget providing a seed text box and a "Regenerate" button.
struct SeedControlUi {
    text: String,
    active_seed: String,
    cursor: usize,
    focused: bool,
    select_all: bool,
    blink_timer: f32,
    backspace_repeat: KeyRepeatState,
    delete_repeat: KeyRepeatState,
    left_repeat: KeyRepeatState,
    right_repeat: KeyRepeatState,
    hovered_input: bool,
    hovered_button: bool,
    pressed_button: bool,
    mouse_captured: bool,
}

impl SeedControlUi {
    fn new(initial_seed: &str) -> Self {
        Self {
            text: initial_seed.to_owned(),
            active_seed: initial_seed.to_owned(),
            cursor: initial_seed.chars().count(),
            focused: false,
            select_all: false,
            blink_timer: 0.0,
            backspace_repeat: KeyRepeatState::default(),
            delete_repeat: KeyRepeatState::default(),
            left_repeat: KeyRepeatState::default(),
            right_repeat: KeyRepeatState::default(),
            hovered_input: false,
            hovered_button: false,
            pressed_button: false,
            mouse_captured: false,
        }
    }

    fn clear_transient_state(&mut self) {
        self.focused = false;
        self.select_all = false;
        self.pressed_button = false;
        self.mouse_captured = false;
        self.hovered_input = false;
        self.hovered_button = false;
    }

    fn layout_for_size(
        sw: f32,
        top_left_rect: Rect,
        top_right_rect: Option<Rect>,
    ) -> SeedPanelLayout {
        let panel_w = 344.0;
        let panel_h = 92.0;
        let min_x = top_left_rect.x + top_left_rect.w + 10.0;
        let max_x = match top_right_rect {
            Some(tr) => tr.x - 10.0,
            None => sw - 14.0,
        };
        let (panel_x, panel_y) = if max_x - min_x >= panel_w {
            let centered = ((sw - panel_w) * 0.5).clamp(min_x, max_x - panel_w);
            (centered, 14.0)
        } else {
            (14.0, 178.0)
        };
        let panel = Rect::new(panel_x, panel_y, panel_w, panel_h);
        let input = Rect::new(panel_x + 12.0, panel_y + 34.0, 200.0, 30.0);
        let button = Rect::new(input.x + input.w + 8.0, panel_y + 34.0, 112.0, 30.0);
        SeedPanelLayout {
            panel,
            input,
            button,
        }
    }

    fn layout(top_left_rect: Rect, top_right_rect: Option<Rect>) -> SeedPanelLayout {
        Self::layout_for_size(screen_width(), top_left_rect, top_right_rect)
    }

    fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
        s.char_indices()
            .nth(char_idx)
            .map(|(b, _)| b)
            .unwrap_or(s.len())
    }

    fn insert_str(&mut self, incoming: &str) {
        let cleaned: String = incoming.chars().filter(|&c| !c.is_control()).collect();
        if cleaned.is_empty() {
            return;
        }
        if self.select_all {
            self.text.clear();
            self.cursor = 0;
            self.select_all = false;
        }
        let current_len = self.text.chars().count();
        let room = MAX_SEED_CHARS.saturating_sub(current_len);
        if room == 0 {
            return;
        }
        let to_insert: String = cleaned.chars().take(room).collect();
        let byte_idx = Self::char_to_byte_idx(&self.text, self.cursor);
        self.text.insert_str(byte_idx, &to_insert);
        self.cursor += to_insert.chars().count();
        self.blink_timer = 0.0;
    }

    fn update(
        &mut self,
        dt: f32,
        modal_blocking: bool,
        top_left_rect: Rect,
        top_right_rect: Option<Rect>,
        bottom_bar_rect: Rect,
        settings_btn_rect: Rect,
    ) -> SeedUiUpdate {
        // Always drain char queue every frame so stray keystrokes while unfocused
        // or while Settings is open never queue up.
        let mut typed_chars = Vec::new();
        while let Some(ch) = get_char_pressed() {
            typed_chars.push(ch);
        }

        if modal_blocking {
            self.clear_transient_state();
            return SeedUiUpdate {
                regenerate: false,
                consumed_escape: false,
                block_camera_keys: true,
                block_camera_mouse: true,
            };
        }

        let layout = Self::layout(top_left_rect, top_right_rect);
        let mouse_screen = Vec2::from(mouse_position());
        self.hovered_input = layout.input.contains(mouse_screen);
        self.hovered_button = layout.button.contains(mouse_screen);

        let over_hud = layout.panel.contains(mouse_screen)
            || top_left_rect.contains(mouse_screen)
            || top_right_rect.map_or(false, |r| r.contains(mouse_screen))
            || bottom_bar_rect.contains(mouse_screen)
            || settings_btn_rect.contains(mouse_screen);

        let mut regenerate = false;
        let mut consumed_escape = false;

        let any_mouse_pressed = is_mouse_button_pressed(MouseButton::Left)
            || is_mouse_button_pressed(MouseButton::Right)
            || is_mouse_button_pressed(MouseButton::Middle);
        let any_mouse_down = is_mouse_button_down(MouseButton::Left)
            || is_mouse_button_down(MouseButton::Right)
            || is_mouse_button_down(MouseButton::Middle);

        if is_mouse_button_pressed(MouseButton::Left) {
            if self.hovered_input {
                self.focused = true;
                self.blink_timer = 0.0;
                self.select_all = false;
                self.mouse_captured = true;

                // Position caret near clicked character inside the input box.
                let click_rel_x = mouse_screen.x - (layout.input.x + 8.0);
                let char_count = self.text.chars().count();
                let mut best_idx = char_count;
                let mut best_dist = f32::INFINITY;
                for idx in 0..=char_count {
                    let byte_end = Self::char_to_byte_idx(&self.text, idx);
                    let w = measure_text(&self.text[..byte_end], None, 16, 1.0).width;
                    let d = (w - click_rel_x).abs();
                    if d < best_dist {
                        best_dist = d;
                        best_idx = idx;
                    }
                }
                self.cursor = best_idx;
            } else if self.hovered_button {
                self.focused = false;
                self.select_all = false;
                self.pressed_button = true;
                self.mouse_captured = true;
            } else if over_hud {
                self.focused = false;
                self.select_all = false;
                self.mouse_captured = true;
            } else {
                self.focused = false;
                self.select_all = false;
            }
        } else if any_mouse_pressed && over_hud {
            self.focused = false;
            self.select_all = false;
            self.mouse_captured = true;
        }

        if is_mouse_button_released(MouseButton::Left) {
            if self.pressed_button && self.hovered_button {
                regenerate = true;
            }
            self.pressed_button = false;
        }

        let block_camera_mouse = self.mouse_captured || over_hud;
        if !any_mouse_down {
            self.mouse_captured = false;
            self.pressed_button = false;
        }

        if self.focused {
            self.blink_timer = (self.blink_timer + dt) % 1.0;

            let ctrl = is_key_down(KeyCode::LeftControl)
                || is_key_down(KeyCode::RightControl)
                || is_key_down(KeyCode::LeftSuper)
                || is_key_down(KeyCode::RightSuper);

            if ctrl && is_key_pressed(KeyCode::A) {
                self.select_all = true;
            }

            if ctrl && is_key_pressed(KeyCode::V) {
                if let Some(clipboard_text) = miniquad::window::clipboard_get() {
                    self.insert_str(&clipboard_text);
                }
            }

            if !ctrl {
                let typed: String = typed_chars
                    .into_iter()
                    .filter(|&c| !c.is_control())
                    .collect();
                if !typed.is_empty() {
                    self.insert_str(&typed);
                }
            }

            if self.backspace_repeat.step(KeyCode::Backspace, dt) {
                if self.select_all {
                    self.text.clear();
                    self.cursor = 0;
                    self.select_all = false;
                } else if self.cursor > 0 {
                    let start = Self::char_to_byte_idx(&self.text, self.cursor - 1);
                    let end = Self::char_to_byte_idx(&self.text, self.cursor);
                    self.text.replace_range(start..end, "");
                    self.cursor -= 1;
                }
                self.blink_timer = 0.0;
            }

            if self.delete_repeat.step(KeyCode::Delete, dt) {
                if self.select_all {
                    self.text.clear();
                    self.cursor = 0;
                    self.select_all = false;
                } else {
                    let char_len = self.text.chars().count();
                    if self.cursor < char_len {
                        let start = Self::char_to_byte_idx(&self.text, self.cursor);
                        let end = Self::char_to_byte_idx(&self.text, self.cursor + 1);
                        self.text.replace_range(start..end, "");
                    }
                }
                self.blink_timer = 0.0;
            }

            if self.left_repeat.step(KeyCode::Left, dt) {
                self.select_all = false;
                self.cursor = self.cursor.saturating_sub(1);
                self.blink_timer = 0.0;
            }

            if self.right_repeat.step(KeyCode::Right, dt) {
                self.select_all = false;
                let char_len = self.text.chars().count();
                self.cursor = (self.cursor + 1).min(char_len);
                self.blink_timer = 0.0;
            }

            if is_key_pressed(KeyCode::Home) {
                self.select_all = false;
                self.cursor = 0;
                self.blink_timer = 0.0;
            }

            if is_key_pressed(KeyCode::End) {
                self.select_all = false;
                self.cursor = self.text.chars().count();
                self.blink_timer = 0.0;
            }

            if is_key_pressed(KeyCode::Enter) || is_key_pressed(KeyCode::KpEnter) {
                regenerate = true;
            }

            if is_key_pressed(KeyCode::Escape) {
                self.focused = false;
                self.select_all = false;
                consumed_escape = true;
            }
        }

        if regenerate {
            self.active_seed = self.text.clone();
        }

        SeedUiUpdate {
            regenerate,
            consumed_escape,
            block_camera_keys: self.focused,
            block_camera_mouse,
        }
    }

    fn draw(&self, graph: &RoadGraph, top_left_rect: Rect, top_right_rect: Option<Rect>) {
        let layout = Self::layout(top_left_rect, top_right_rect);
        let p = layout.panel;

        draw_rectangle(p.x, p.y, p.w, p.h, Color::new(0.05, 0.07, 0.10, 0.86));
        draw_rectangle_lines(
            p.x,
            p.y,
            p.w,
            p.h,
            1.5,
            Color::new(0.24, 0.34, 0.46, 0.85),
        );

        let title_color = Color::new(0.92, 0.95, 1.0, 1.0);
        let accent_color = Color::new(0.36, 0.78, 0.98, 1.0);
        let muted_color = Color::new(0.72, 0.79, 0.88, 1.0);

        draw_text("MAP SEED", p.x + 12.0, p.y + 22.0, 18.0, title_color);
        let meta_label = format!("{} nodes / {} roads", graph.nodes.len(), graph.edges.len() / 2);
        let meta_w = measure_text(&meta_label, None, 15, 1.0).width;
        draw_text(
            &meta_label,
            p.x + p.w - meta_w - 12.0,
            p.y + 22.0,
            15.0,
            accent_color,
        );

        // Seed text box
        let inp = layout.input;
        draw_rectangle(inp.x, inp.y, inp.w, inp.h, Color::new(0.03, 0.045, 0.07, 0.96));
        let (inp_border, inp_thickness) = if self.focused {
            (Color::new(0.36, 0.78, 0.98, 0.98), 2.0)
        } else if self.hovered_input {
            (Color::new(0.38, 0.56, 0.76, 0.95), 1.5)
        } else {
            (Color::new(0.24, 0.34, 0.46, 0.85), 1.2)
        };
        draw_rectangle_lines(inp.x, inp.y, inp.w, inp.h, inp_thickness, inp_border);

        let text_x = inp.x + 8.0;
        let text_y = inp.y + 20.0;
        let max_text_w = inp.w - 16.0;

        if self.text.is_empty() && !self.focused {
            draw_text(
                "Enter seed...",
                text_x,
                text_y,
                16.0,
                Color::new(0.46, 0.53, 0.64, 0.85),
            );
        } else {
            // Trim visible start/end if seed text exceeds box width so caret stays visible.
            let char_count = self.text.chars().count();
            let clamped_cursor = self.cursor.min(char_count);
            let mut start_char = 0usize;
            while start_char < clamped_cursor {
                let b_start = Self::char_to_byte_idx(&self.text, start_char);
                let b_cur = Self::char_to_byte_idx(&self.text, clamped_cursor);
                if measure_text(&self.text[b_start..b_cur], None, 16, 1.0).width <= max_text_w {
                    break;
                }
                start_char += 1;
            }
            let b_vis_start = Self::char_to_byte_idx(&self.text, start_char);
            let mut end_char = char_count;
            while end_char > clamped_cursor {
                let b_end = Self::char_to_byte_idx(&self.text, end_char);
                if measure_text(&self.text[b_vis_start..b_end], None, 16, 1.0).width <= max_text_w
                {
                    break;
                }
                end_char -= 1;
            }
            let b_vis_end = Self::char_to_byte_idx(&self.text, end_char);
            let visible_text = &self.text[b_vis_start..b_vis_end];

            if self.select_all && self.focused && !visible_text.is_empty() {
                let sel_w = measure_text(visible_text, None, 16, 1.0)
                    .width
                    .min(max_text_w);
                draw_rectangle(
                    text_x - 1.0,
                    inp.y + 5.0,
                    sel_w + 2.0,
                    inp.h - 10.0,
                    Color::new(0.24, 0.56, 0.82, 0.45),
                );
            }

            draw_text(visible_text, text_x, text_y, 16.0, title_color);

            if self.focused && self.blink_timer < 0.55 {
                let b_cur = Self::char_to_byte_idx(&self.text, clamped_cursor);
                let prefix_w =
                    measure_text(&self.text[b_vis_start..b_cur], None, 16, 1.0).width;
                let caret_x = (text_x + prefix_w).min(inp.x + inp.w - 6.0);
                draw_line(
                    caret_x,
                    inp.y + 6.0,
                    caret_x,
                    inp.y + inp.h - 6.0,
                    1.6,
                    accent_color,
                );
            }
        }

        // Regenerate button
        let btn = layout.button;
        let btn_bg = if self.pressed_button {
            Color::new(0.14, 0.36, 0.56, 1.0)
        } else if self.hovered_button {
            Color::new(0.24, 0.56, 0.82, 1.0)
        } else {
            Color::new(0.16, 0.43, 0.65, 0.96)
        };
        draw_rectangle(btn.x, btn.y, btn.w, btn.h, btn_bg);
        draw_rectangle_lines(
            btn.x,
            btn.y,
            btn.w,
            btn.h,
            1.4,
            Color::new(0.42, 0.78, 0.98, 0.92),
        );
        let btn_label = "Regenerate";
        let btn_dims = measure_text(btn_label, None, 16, 1.0);
        draw_text(
            btn_label,
            btn.x + (btn.w - btn_dims.width) * 0.5,
            btn.y + 20.0,
            16.0,
            title_color,
        );

        let hint = if self.active_seed.is_empty() {
            "Active: (empty)  |  Enter or click Regenerate".to_owned()
        } else if self.active_seed.chars().count() > 16 {
            let short: String = self.active_seed.chars().take(15).collect();
            format!("Active: \"{}...\" | Enter or Regenerate", short)
        } else {
            format!("Active: \"{}\"  |  Enter or Regenerate", self.active_seed)
        };
        draw_text(&hint, p.x + 12.0, p.y + 82.0, 14.0, muted_color);
    }
}

fn top_left_hud_rect(has_hover_hint: bool) -> Rect {
    let panel_h = if has_hover_hint { 154.0 } else { 132.0 };
    Rect::new(14.0, 14.0, 344.0, panel_h)
}

fn top_right_hud_rect_for_width(sw: f32, top_left: Rect) -> Option<Rect> {
    let log_w = 356.0;
    let log_h = 266.0;
    let log_x = (sw - log_w - 14.0).max(top_left.x + top_left.w + 10.0);
    if log_x + log_w <= sw + 2.0 {
        Some(Rect::new(log_x, 14.0, log_w, log_h))
    } else {
        None
    }
}

fn top_right_hud_rect(top_left: Rect) -> Option<Rect> {
    top_right_hud_rect_for_width(screen_width(), top_left)
}

fn bottom_controls_bar_rect() -> (Rect, &'static str) {
    let controls_text = "Click Farm/Market: Node Menu | Click Road Node: Rule | WASD/Drag: Pan | 1-3: Speed | P: Farm | X: Clear | Esc: Settings";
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
    seed_ui: &SeedControlUi,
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
        format!("Map: {}N/{}R", graph.nodes.len(), graph.edges.len() / 2)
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

    let top_right = top_right_hud_rect(top_left);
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

    // Top-center (or stacked on narrow screens) seed generator panel
    seed_ui.draw(graph, top_left, top_right);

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

#[macroquad::main(window_conf)]
async fn main() {
    // 1. Initialize the procedural curvy road network, Farm/Market logistics hubs, and single test truck.
    let (mut graph, mut logistics, mut sim) = generate_world(DEFAULT_SEED);
    let mut paused_farm_rate: Option<f32> = None;
    let mut seed_ui = SeedControlUi::new(DEFAULT_SEED);

    // 2. Initialize GPU instanced renderer directly against Macroquad's miniquad backend.
    let mut renderer = {
        let InternalGlContext {
            quad_context: ctx, ..
        } = unsafe { get_internal_gl() };
        InstancedWorldRenderer::new(ctx)
    };

    // 3. Configure camera, popups, settings, & deterministic fixed-timestep simulation state.
    let mut camera_rig = CameraRig::fit_graph(&graph, &logistics);
    let mut settings = GameSettings::default();
    let mut settings_menu = SettingsMenu::new();
    let mut node_menu = NodeMenu::new();
    let mut accumulator = 0.0f32;
    let mut user_paused = false;
    let mut time_scale = 1.0f32;
    let mut prev_has_hover_hint = false;

    loop {
        let frame_dt = get_frame_time().min(MAX_FRAME_DT);

        let top_left_rect = top_left_hud_rect(prev_has_hover_hint);
        let top_right_rect = top_right_hud_rect(top_left_rect);
        let (bottom_bar_rect, _) = bottom_controls_bar_rect();
        let settings_btn_rect = settings_button_rect();

        let modal_blocking = settings_menu.is_open || node_menu.is_open();
        let seed_outcome = seed_ui.update(
            frame_dt,
            modal_blocking,
            top_left_rect,
            top_right_rect,
            bottom_bar_rect,
            settings_btn_rect,
        );

        if seed_outcome.regenerate {
            let (new_graph, mut new_logistics, new_sim) = generate_world(&seed_ui.active_seed);
            new_logistics.apply_cheats_tuning(
                settings.storage_capacities,
                settings.base_loading_speed,
                settings.base_unloading_speed,
            );
            graph = new_graph;
            logistics = new_logistics;
            paused_farm_rate = None;
            sim = new_sim;
            node_menu.dismiss();
            accumulator = 0.0;
            renderer.invalidate_static_cache();
            camera_rig.reset(&graph, &logistics);
        }

        // Coordinate Settings modal (top priority, pauses sim) vs Source/Destination Node Menu vs Seed UI.
        let prev_settings = settings;
        let mut node_outcome = NodeMenuOutcome::default();
        let settings_outcome = if settings_menu.is_open {
            settings_menu.update(&mut settings)
        } else if node_menu.is_open() {
            node_outcome = node_menu.update(frame_dt, &mut graph, &mut logistics, &mut sim);
            if node_outcome.consumed_escape || node_outcome.is_open {
                SettingsFrameOutcome {
                    cheat_money_grant: settings_menu.poll_cheat_hotkeys(&settings),
                    ..Default::default()
                }
            } else {
                // Node popup just closed via outside click; check if that click hit the Settings button.
                settings_menu.update(&mut settings)
            }
        } else if seed_outcome.consumed_escape {
            // Esc unfocused an active seed box this frame; don't simultaneously open Settings.
            SettingsFrameOutcome::default()
        } else {
            settings_menu.update(&mut settings)
        };

        if settings.storage_capacities != prev_settings.storage_capacities
            || (settings.base_loading_speed - prev_settings.base_loading_speed).abs() > 1e-5
            || (settings.base_unloading_speed - prev_settings.base_unloading_speed).abs() > 1e-5
        {
            logistics.apply_cheats_tuning(
                settings.storage_capacities,
                settings.base_loading_speed,
                settings.base_unloading_speed,
            );
        }

        // Ignore cheat keyboard hotkeys while the user is typing into the Seed text box.
        let allow_cheat_grant = settings_menu.is_open || !seed_outcome.block_camera_keys;
        if allow_cheat_grant && settings_outcome.cheat_money_grant > 0 {
            logistics.credits = logistics
                .credits
                .saturating_add(settings_outcome.cheat_money_grant);
        }

        if settings_outcome.just_opened {
            node_menu.dismiss();
            seed_ui.clear_transient_state();
            camera_rig.cancel_drag();
        }

        let ui_consumes_world =
            settings_outcome.consumes_world_input || node_outcome.consumes_world_input;

        let mut hovered_node = None;
        let mut hovered_facility = None;

        if !ui_consumes_world {
            if !seed_outcome.block_camera_keys {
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
            }

            // Camera pan/zoom, Source/Destination node menu click, & intersection rule click-to-cycle
            let clicked_world = camera_rig.update(
                frame_dt,
                &graph,
                &logistics,
                settings.scroll_sensitivity,
                seed_outcome.block_camera_keys,
                seed_outcome.block_camera_mouse,
            );
            let camera = camera_rig.to_camera2d();
            let mouse_world = camera.screen_to_world(Vec2::from(mouse_position()));
            if !seed_outcome.block_camera_mouse {
                hovered_facility = logistics.pick_facility(&graph, mouse_world);
                if hovered_facility.is_none() {
                    hovered_node = graph.pick_intersection(mouse_world);
                }
            }

            if let Some(click_pos) = clicked_world {
                if let Some(fid) = logistics.pick_facility(&graph, click_pos) {
                    camera_rig.cancel_drag();
                    node_menu.open(fid);
                } else if let Some(node_id) = graph.pick_intersection(click_pos) {
                    if graph.cycle_intersection_rule(node_id).is_some() {
                        for vehicle in &mut sim.vehicles {
                            if vehicle.claimed_node == Some(node_id) {
                                vehicle.claimed_node = None;
                            }
                        }
                    }
                }
            }
        }
        prev_has_hover_hint = hovered_facility.is_some() || hovered_node.is_some();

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
            &seed_ui,
            effective_paused,
            time_scale,
            hovered_node,
            hovered_facility,
        );
        node_menu.draw(&logistics, &sim);
        settings_menu.draw(&settings, logistics.credits);

        next_frame().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        for (a, b) in g1.nodes.iter().zip(g2.nodes.iter()) {
            assert_eq!(a.position, b.position);
            assert_eq!(a.rule.label(), b.rule.label());
        }
        assert_eq!(l1.source().host_node, l2.source().host_node);
        assert_eq!(l1.destination().host_node, l2.destination().host_node);
        assert_eq!(l1.world_bounds(), l2.world_bounds());
        assert_eq!(s1.vehicles.len(), 1);
        assert_eq!(s1.vehicles[0].road_id, s2.vehicles[0].road_id);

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

        // 1280x800 desktop layout: Top-Center sits cleanly between Top-Left and Top-Right.
        let top_right_desktop = top_right_hud_rect_for_width(1280.0, top_left).unwrap();
        let seed_desktop =
            SeedControlUi::layout_for_size(1280.0, top_left, Some(top_right_desktop));
        assert!(!rects_overlap(seed_desktop.panel, top_left));
        assert!(!rects_overlap(seed_desktop.panel, top_right_desktop));
        assert!(!rects_overlap(top_left, top_right_desktop));

        // Narrower viewport (e.g. 900px): stacks below Top-Left without overlapping either card.
        let top_right_narrow = top_right_hud_rect_for_width(900.0, top_left).unwrap();
        let seed_narrow = SeedControlUi::layout_for_size(900.0, top_left, Some(top_right_narrow));
        assert!(!rects_overlap(seed_narrow.panel, top_left));
        assert!(!rects_overlap(seed_narrow.panel, top_right_narrow));
    }
}
