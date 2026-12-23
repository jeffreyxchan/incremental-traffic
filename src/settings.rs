//! Settings menu popup state, multi-tab layout, and interactive Controls & Cheats UI.

use macroquad::miniquad;
use macroquad::prelude::*;

use crate::logistics::{
    CommodityKind, ProgressionGoal, DEFAULT_BASE_LOADING_SPEED, DEFAULT_BASE_UNLOADING_SPEED,
    DEFAULT_PRODUCTION_SPEEDS, DEFAULT_PROGRESSION_GOALS, DEFAULT_STORAGE_CAPACITIES,
    MAX_GOAL_RATE, MAX_PRODUCTION_SPEED, MAX_STORAGE_CAPACITY, MAX_TRANSFER_SPEED, MIN_GOAL_RATE,
    MIN_PRODUCTION_SPEED, MIN_STORAGE_CAPACITY, MIN_TRANSFER_SPEED,
};
use crate::vehicle::{clamp_truck_speed, DEFAULT_TRUCK_SPEED, MAX_TRUCK_SPEED, MIN_TRUCK_SPEED};

/// Minimum configurable mouse scroll zoom sensitivity multiplier.
pub const MIN_SCROLL_SENSITIVITY: f32 = 0.10;
/// Maximum configurable mouse scroll zoom sensitivity multiplier.
pub const MAX_SCROLL_SENSITIVITY: f32 = 3.00;
/// Default mouse scroll zoom sensitivity multiplier.
pub const DEFAULT_SCROLL_SENSITIVITY: f32 = 1.00;
/// Step delta applied by the `-` / `+` fine-adjustment buttons.
const SENSITIVITY_STEP: f32 = 0.10;
/// Step delta applied by the `-` / `+` buttons on loading/unloading speed sliders.
const TRANSFER_SPEED_STEP: f32 = 0.10;
/// Step delta applied by `-` / `+` on the Truck Speed slider (m/s).
const TRUCK_SPEED_STEP: f32 = 0.50;
/// Fine step delta applied by `-` / `+` on Farm item generation speed cells (items/sec).
const PRODUCTION_SPEED_FINE_STEP: f32 = 0.05;
/// Coarse step delta applied by `-0.5` / `+0.5` on Farm item generation speed cells (items/sec).
const PRODUCTION_SPEED_COARSE_STEP: f32 = 0.50;
/// Width of the HUD Settings button aligned in the bottom-right corner.
pub const HUD_BUTTON_WIDTH: f32 = 132.0;

/// Credits awarded each time the Give Money cheat button or hotkey is triggered.
pub const CHEAT_MONEY_GRANT: u64 = 1_000;
/// Default keyboard shortcut that grants cheat money (`M`).
pub const DEFAULT_CHEAT_MONEY_KEY: KeyCode = KeyCode::M;

/// Persistent user-configurable settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GameSettings {
    /// Multiplier applied to normalized mouse wheel / trackpad zoom deltas.
    pub scroll_sensitivity: f32,
    /// Hotkey that triggers the Give Money cheat (defaults to `M`).
    pub cheat_money_key: KeyCode,
    /// Configurable Farm storage capacities for upgrade levels 1 through 4.
    pub storage_capacities: [u32; 4],
    /// Configurable Farm item generation speeds (items/sec) for upgrade levels 1 through 4.
    pub production_speeds: [f32; 4],
    /// Configurable base Farm bay loading speed (circles/sec).
    pub base_loading_speed: f32,
    /// Configurable base Market bay unloading speed (circles/sec).
    pub base_unloading_speed: f32,
    /// Configurable travel speed for delivery trucks (meters/second).
    pub truck_speed: f32,
    /// Configurable progression goals (Goals 1-4) in items/minute.
    pub goals: [ProgressionGoal; 4],
}

impl Default for GameSettings {
    fn default() -> Self {
        Self {
            scroll_sensitivity: DEFAULT_SCROLL_SENSITIVITY,
            cheat_money_key: DEFAULT_CHEAT_MONEY_KEY,
            storage_capacities: DEFAULT_STORAGE_CAPACITIES,
            production_speeds: DEFAULT_PRODUCTION_SPEEDS,
            base_loading_speed: DEFAULT_BASE_LOADING_SPEED,
            base_unloading_speed: DEFAULT_BASE_UNLOADING_SPEED,
            truck_speed: DEFAULT_TRUCK_SPEED,
            goals: DEFAULT_PROGRESSION_GOALS,
        }
    }
}

impl GameSettings {
    pub fn set_scroll_sensitivity(&mut self, value: f32) {
        self.scroll_sensitivity = value.clamp(MIN_SCROLL_SENSITIVITY, MAX_SCROLL_SENSITIVITY);
    }

    pub fn adjust_scroll_sensitivity(&mut self, delta: f32) {
        // Snap cleanly to 0.05 increments when nudged via +/- buttons so readouts stay crisp.
        let raw = self.scroll_sensitivity + delta;
        let snapped = (raw * 20.0).round() / 20.0;
        self.set_scroll_sensitivity(snapped);
    }

    pub fn reset_controls(&mut self) {
        self.scroll_sensitivity = DEFAULT_SCROLL_SENSITIVITY;
    }

    #[inline]
    pub fn is_controls_default(&self) -> bool {
        (self.scroll_sensitivity - DEFAULT_SCROLL_SENSITIVITY).abs() < 0.005
    }

    pub fn set_cheat_money_key(&mut self, key: KeyCode) {
        self.cheat_money_key = key;
    }

    pub fn set_storage_capacity(&mut self, level_idx: usize, value: u32) {
        if let Some(slot) = self.storage_capacities.get_mut(level_idx) {
            *slot = value.clamp(MIN_STORAGE_CAPACITY, MAX_STORAGE_CAPACITY);
        }
    }

    pub fn adjust_storage_capacity(&mut self, level_idx: usize, delta: i32) {
        if let Some(&current) = self.storage_capacities.get(level_idx) {
            let next = (current as i32 + delta)
                .clamp(MIN_STORAGE_CAPACITY as i32, MAX_STORAGE_CAPACITY as i32)
                as u32;
            self.set_storage_capacity(level_idx, next);
        }
    }

    pub fn set_production_speed(&mut self, level_idx: usize, value: f32) {
        if let Some(slot) = self.production_speeds.get_mut(level_idx) {
            let safe = if value.is_finite() {
                value
            } else {
                MIN_PRODUCTION_SPEED
            };
            *slot = safe.clamp(MIN_PRODUCTION_SPEED, MAX_PRODUCTION_SPEED);
        }
    }

    pub fn adjust_production_speed(&mut self, level_idx: usize, delta: f32) {
        if let Some(&current) = self.production_speeds.get(level_idx) {
            let raw = current + delta;
            let snapped = (raw * 20.0).round() / 20.0;
            self.set_production_speed(level_idx, snapped);
        }
    }

    pub fn set_base_loading_speed(&mut self, value: f32) {
        self.base_loading_speed = value.clamp(MIN_TRANSFER_SPEED, MAX_TRANSFER_SPEED);
    }

    pub fn adjust_base_loading_speed(&mut self, delta: f32) {
        let raw = self.base_loading_speed + delta;
        let snapped = (raw * 20.0).round() / 20.0;
        self.set_base_loading_speed(snapped);
    }

    pub fn set_base_unloading_speed(&mut self, value: f32) {
        self.base_unloading_speed = value.clamp(MIN_TRANSFER_SPEED, MAX_TRANSFER_SPEED);
    }

    pub fn adjust_base_unloading_speed(&mut self, delta: f32) {
        let raw = self.base_unloading_speed + delta;
        let snapped = (raw * 20.0).round() / 20.0;
        self.set_base_unloading_speed(snapped);
    }

    pub fn set_truck_speed(&mut self, value: f32) {
        self.truck_speed = clamp_truck_speed(value);
    }

    pub fn adjust_truck_speed(&mut self, delta: f32) {
        let raw = self.truck_speed + delta;
        let snapped = (raw * 10.0).round() / 10.0;
        self.set_truck_speed(snapped);
    }

    pub fn set_goal_circles(&mut self, goal_idx: usize, value: f32) {
        if let Some(goal) = self.goals.get_mut(goal_idx) {
            let safe = if value.is_finite() {
                value
            } else {
                MIN_GOAL_RATE
            };
            goal.circles_per_minute = safe.clamp(MIN_GOAL_RATE, MAX_GOAL_RATE);
        }
    }

    pub fn adjust_goal_circles(&mut self, goal_idx: usize, delta: f32) {
        if let Some(&goal) = self.goals.get(goal_idx) {
            let raw = goal.circles_per_minute + delta;
            let snapped = (raw * 2.0).round() / 2.0;
            self.set_goal_circles(goal_idx, snapped);
        }
    }

    pub fn set_goal_squares(&mut self, goal_idx: usize, value: f32) {
        if let Some(goal) = self.goals.get_mut(goal_idx) {
            let safe = if value.is_finite() {
                value
            } else {
                MIN_GOAL_RATE
            };
            goal.squares_per_minute = safe.clamp(MIN_GOAL_RATE, MAX_GOAL_RATE);
        }
    }

    pub fn adjust_goal_squares(&mut self, goal_idx: usize, delta: f32) {
        if let Some(&goal) = self.goals.get(goal_idx) {
            let raw = goal.squares_per_minute + delta;
            let snapped = (raw * 2.0).round() / 2.0;
            self.set_goal_squares(goal_idx, snapped);
        }
    }

    pub fn reset_cheats(&mut self) {
        self.cheat_money_key = DEFAULT_CHEAT_MONEY_KEY;
        self.storage_capacities = DEFAULT_STORAGE_CAPACITIES;
        self.production_speeds = DEFAULT_PRODUCTION_SPEEDS;
        self.base_loading_speed = DEFAULT_BASE_LOADING_SPEED;
        self.base_unloading_speed = DEFAULT_BASE_UNLOADING_SPEED;
        self.truck_speed = DEFAULT_TRUCK_SPEED;
        self.goals = DEFAULT_PROGRESSION_GOALS;
    }

    #[inline]
    pub fn is_cheats_default(&self) -> bool {
        self.cheat_money_key == DEFAULT_CHEAT_MONEY_KEY
            && self.storage_capacities == DEFAULT_STORAGE_CAPACITIES
            && self
                .production_speeds
                .iter()
                .zip(DEFAULT_PRODUCTION_SPEEDS.iter())
                .all(|(a, b)| (a - b).abs() < 0.005)
            && (self.base_loading_speed - DEFAULT_BASE_LOADING_SPEED).abs() < 0.005
            && (self.base_unloading_speed - DEFAULT_BASE_UNLOADING_SPEED).abs() < 0.005
            && (self.truck_speed - DEFAULT_TRUCK_SPEED).abs() < 0.05
            && self
                .goals
                .iter()
                .zip(DEFAULT_PROGRESSION_GOALS.iter())
                .all(|(a, b)| {
                    (a.circles_per_minute - b.circles_per_minute).abs() < 0.005
                        && (a.squares_per_minute - b.squares_per_minute).abs() < 0.005
                })
    }
}

/// Top-level tabs inside the settings popup rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsTab {
    Controls,
    Cheats,
}

impl SettingsTab {
    pub const ALL: &'static [SettingsTab] = &[SettingsTab::Controls, SettingsTab::Cheats];

    pub const fn label(self) -> &'static str {
        match self {
            SettingsTab::Controls => "Controls",
            SettingsTab::Cheats => "Cheats",
        }
    }
}

/// Outcome returned by [`SettingsMenu::update`] so the main loop can coordinate
/// simulation pause state, suppress background world input, and apply cheat grants.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SettingsFrameOutcome {
    /// True whenever the settings popup is currently visible (game must remain paused).
    pub is_open: bool,
    /// True if the popup opened during this frame (caller should cancel active world drags).
    pub just_opened: bool,
    /// True if world input (camera pan/zoom, map clicks, playback hotkeys) must be suppressed.
    pub consumes_world_input: bool,
    /// Cheat credits granted on this frame via the Cheats tab button or hotkey.
    pub cheat_money_grant: u64,
    /// True if the player clicked "Main Menu" inside Settings.
    pub return_to_menu: bool,
    /// True if the player clicked "Reset Progress" in Cheats > Progression Goals.
    pub reset_goal_progress: bool,
}

#[derive(Clone, Copy, Debug)]
struct StorageLevelLayout {
    cell: Rect,
    sub5_button: Rect,
    sub1_button: Rect,
    value_box: Rect,
    add1_button: Rect,
    add5_button: Rect,
}

#[derive(Clone, Copy, Debug)]
struct ProductionLevelLayout {
    cell: Rect,
    sub_half_button: Rect,
    sub_step_button: Rect,
    value_box: Rect,
    add_step_button: Rect,
    add_half_button: Rect,
}

#[derive(Clone, Copy, Debug)]
struct GoalTargetStepperLayout {
    sub5_button: Rect,
    sub1_button: Rect,
    value_box: Rect,
    add1_button: Rect,
    add5_button: Rect,
}

#[derive(Clone, Copy, Debug)]
struct GoalRowLayout {
    row: Rect,
    circles: GoalTargetStepperLayout,
    squares: GoalTargetStepperLayout,
}

/// Screen-space geometry for the HUD button and centered popup rectangle.
#[derive(Clone, Copy, Debug)]
struct PopupLayout {
    hud_button: Rect,
    popup: Rect,
    close_button: Rect,
    tab_bar: Rect,
    content: Rect,
    footer: Rect,
    reset_button: Rect,
    menu_button: Rect,
    done_button: Rect,
    // Controls tab
    minus_button: Rect,
    plus_button: Rect,
    slider_track: Rect,
    slider_hit: Rect,
    // Cheats tab viewport & scrollbar
    cheats_viewport: Rect,
    cheats_max_scroll: f32,
    scrollbar_track: Rect,
    scrollbar_hit: Rect,
    scrollbar_thumb: Rect,
    // Cheats tab: Give Money
    money_card: Rect,
    give_money_button: Rect,
    rebind_money_key_button: Rect,
    // Cheats tab: Farm Storage Capacity (Levels 1-4)
    storage_card: Rect,
    storage_levels: [StorageLevelLayout; 4],
    // Cheats tab: Item Generation Speed (Levels 1-4)
    production_card: Rect,
    production_levels: [ProductionLevelLayout; 4],
    // Cheats tab: Bay Loading & Unloading Speed
    speed_card: Rect,
    loading_minus_button: Rect,
    loading_plus_button: Rect,
    loading_slider_track: Rect,
    loading_slider_hit: Rect,
    unloading_minus_button: Rect,
    unloading_plus_button: Rect,
    unloading_slider_track: Rect,
    unloading_slider_hit: Rect,
    // Cheats tab: Truck Travel Speed
    truck_speed_card: Rect,
    truck_minus_button: Rect,
    truck_plus_button: Rect,
    truck_slider_track: Rect,
    truck_slider_hit: Rect,
    // Cheats tab: Progression Goals (Goals 1-4)
    goals_card: Rect,
    reset_goals_progress_button: Rect,
    goal_rows: [GoalRowLayout; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveSlider {
    ScrollSensitivity,
    LoadingSpeed,
    UnloadingSpeed,
    TruckSpeed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeldStepper {
    ScrollSensitivity(i8),
    Storage { level_idx: usize, delta: i32 },
    Production { level_idx: usize, step_hundredths: i32 },
    LoadingSpeed(i8),
    UnloadingSpeed(i8),
    TruckSpeed(i8),
    GoalCircles { goal_idx: usize, delta: i32 },
    GoalSquares { goal_idx: usize, delta: i32 },
}

/// Interactive tabbed settings popup controller.
#[derive(Clone, Debug)]
pub struct SettingsMenu {
    pub is_open: bool,
    pub active_tab: SettingsTab,
    active_slider: Option<ActiveSlider>,
    held_stepper: Option<(HeldStepper, f32, f32)>,
    listening_for_money_key: bool,
    cheats_scroll: f32,
    scrollbar_drag: Option<f32>,
}

impl Default for SettingsMenu {
    fn default() -> Self {
        Self::new()
    }
}

impl SettingsMenu {
    pub fn new() -> Self {
        Self {
            is_open: false,
            active_tab: SettingsTab::Controls,
            active_slider: None,
            held_stepper: None,
            listening_for_money_key: false,
            cheats_scroll: 0.0,
            scrollbar_drag: None,
        }
    }

    pub fn open(&mut self) {
        self.is_open = true;
        self.active_slider = None;
        self.held_stepper = None;
        self.listening_for_money_key = false;
        self.cheats_scroll = 0.0;
        self.scrollbar_drag = None;
    }

    pub fn dismiss(&mut self) {
        self.is_open = false;
        self.active_slider = None;
        self.held_stepper = None;
        self.listening_for_money_key = false;
        self.cheats_scroll = 0.0;
        self.scrollbar_drag = None;
    }

    #[allow(dead_code)]
    pub fn toggle(&mut self) {
        if self.is_open {
            self.dismiss();
        } else {
            self.open();
        }
    }

    pub fn select_tab(&mut self, tab: SettingsTab) {
        if self.active_tab != tab {
            self.active_tab = tab;
            self.active_slider = None;
            self.held_stepper = None;
            self.listening_for_money_key = false;
            self.scrollbar_drag = None;
        }
    }

    /// Checks whether the Give Money cheat hotkey was pressed while Settings is closed
    /// (so pressing `M` works both in-world and while shopping inside a Node Menu).
    pub fn poll_cheat_hotkeys(&self, settings: &GameSettings) -> u64 {
        if !self.listening_for_money_key && is_key_pressed(settings.cheat_money_key) {
            CHEAT_MONEY_GRANT
        } else {
            0
        }
    }

    /// Processes keyboard/mouse interactions for the HUD Settings button and popup rectangle.
    #[allow(dead_code)]
    pub fn update(&mut self, settings: &mut GameSettings) -> SettingsFrameOutcome {
        self.update_with_options(settings, true, false, true, true)
    }

    /// Processes keyboard/mouse interactions with control over HUD button visibility,
    /// whether the footer offers a "Main Menu" return button, whether cheat actions are active,
    /// and whether pressing `Esc` when closed opens Settings directly.
    pub fn update_with_options(
        &mut self,
        settings: &mut GameSettings,
        show_hud_button: bool,
        can_return_to_menu: bool,
        allow_cheats: bool,
        allow_escape_open: bool,
    ) -> SettingsFrameOutcome {
        let sw = screen_width();
        let sh = screen_height();
        let mut layout = compute_layout(sw, sh, self.cheats_scroll);
        self.cheats_scroll = self.cheats_scroll.clamp(0.0, layout.cheats_max_scroll);
        let mouse = Vec2::from(mouse_position());
        let left_pressed = is_mouse_button_pressed(MouseButton::Left);
        let left_down = is_mouse_button_down(MouseButton::Left);
        let mut just_opened = false;
        let mut cheat_money_grant = 0u64;
        let mut reset_goal_progress = false;

        // If waiting for a new cheat keybind inside the Cheats tab, capture the next keypress.
        if self.is_open && self.listening_for_money_key {
            if is_key_pressed(KeyCode::Escape) || left_pressed {
                self.listening_for_money_key = false;
            } else if let Some(new_key) = detect_bindable_key_pressed() {
                settings.set_cheat_money_key(new_key);
                self.listening_for_money_key = false;
            }
            return SettingsFrameOutcome {
                is_open: true,
                just_opened: false,
                consumes_world_input: true,
                cheat_money_grant: 0,
                return_to_menu: false,
                reset_goal_progress: false,
            };
        }

        // Esc closes Settings when open, and opens it only if `allow_escape_open` is enabled.
        if is_key_pressed(KeyCode::Escape) {
            if self.is_open {
                self.dismiss();
                return SettingsFrameOutcome {
                    is_open: false,
                    just_opened: false,
                    consumes_world_input: true,
                    cheat_money_grant: 0,
                    return_to_menu: false,
                    reset_goal_progress: false,
                };
            } else if allow_escape_open {
                self.open();
                return SettingsFrameOutcome {
                    is_open: true,
                    just_opened: true,
                    consumes_world_input: true,
                    cheat_money_grant: 0,
                    return_to_menu: false,
                    reset_goal_progress: false,
                };
            }
        }

        // Trigger Give Money hotkey anytime (default `M`) when in active gameplay.
        if allow_cheats && is_key_pressed(settings.cheat_money_key) {
            cheat_money_grant = cheat_money_grant.saturating_add(CHEAT_MONEY_GRANT);
        }

        // Handle HUD Settings button click when popup is closed.
        if !self.is_open {
            if show_hud_button && left_pressed && layout.hud_button.contains(mouse) {
                self.open();
                just_opened = true;
            }
            return SettingsFrameOutcome {
                is_open: self.is_open,
                just_opened,
                consumes_world_input: self.is_open,
                cheat_money_grant,
                return_to_menu: false,
                reset_goal_progress: false,
            };
        }

        // Popup is currently open: handle slider/scrollbar drags & stepper releases first.
        if !left_down {
            self.active_slider = None;
            self.held_stepper = None;
            self.scrollbar_drag = None;
        }

        if let Some(grab_offset) = self.scrollbar_drag {
            if left_down && layout.cheats_max_scroll > 0.0 {
                let track_span = (layout.scrollbar_track.h - layout.scrollbar_thumb.h).max(1.0);
                let thumb_top = mouse.y - grab_offset;
                let t = ((thumb_top - layout.scrollbar_track.y) / track_span).clamp(0.0, 1.0);
                self.cheats_scroll = t * layout.cheats_max_scroll;
                layout = compute_layout(sw, sh, self.cheats_scroll);
            }
        }

        if self.active_tab == SettingsTab::Cheats
            && layout.cheats_max_scroll > 0.0
            && self.active_slider.is_none()
            && self.scrollbar_drag.is_none()
        {
            let (_, wheel_y) = mouse_wheel();
            if wheel_y.abs() > 0.001 && layout.popup.contains(mouse) {
                let notches = (wheel_y / cheats_wheel_platform_divisor().max(1e-3)).clamp(-4.0, 4.0);
                self.cheats_scroll =
                    (self.cheats_scroll - notches * 38.0).clamp(0.0, layout.cheats_max_scroll);
                layout = compute_layout(sw, sh, self.cheats_scroll);
            }
        }

        if let Some(slider) = self.active_slider {
            if left_down {
                match slider {
                    ActiveSlider::ScrollSensitivity => {
                        let value = slider_x_to_value(mouse.x, layout.slider_track);
                        settings.set_scroll_sensitivity(value);
                    }
                    ActiveSlider::LoadingSpeed => {
                        let value = slider_x_to_range(
                            mouse.x,
                            layout.loading_slider_track,
                            MIN_TRANSFER_SPEED,
                            MAX_TRANSFER_SPEED,
                        );
                        settings.set_base_loading_speed(value);
                    }
                    ActiveSlider::UnloadingSpeed => {
                        let value = slider_x_to_range(
                            mouse.x,
                            layout.unloading_slider_track,
                            MIN_TRANSFER_SPEED,
                            MAX_TRANSFER_SPEED,
                        );
                        settings.set_base_unloading_speed(value);
                    }
                    ActiveSlider::TruckSpeed => {
                        let value = slider_x_to_range(
                            mouse.x,
                            layout.truck_slider_track,
                            MIN_TRUCK_SPEED,
                            MAX_TRUCK_SPEED,
                        );
                        settings.set_truck_speed(value);
                    }
                }
            }
        }

        if !left_pressed && left_down {
            if let Some((stepper, ref mut hold_t, ref mut repeat_t)) = self.held_stepper {
                let in_viewport = matches!(stepper, HeldStepper::ScrollSensitivity(_))
                    || layout.cheats_viewport.contains(mouse);
                if in_viewport && stepper_rect(&layout, stepper).contains(mouse) {
                    let dt = get_frame_time().min(0.1);
                    *hold_t += dt;
                    if *hold_t >= 0.35 {
                        *repeat_t += dt;
                        while *repeat_t >= 0.06 {
                            *repeat_t -= 0.06;
                            apply_stepper(settings, stepper);
                        }
                    }
                } else {
                    self.held_stepper = None;
                }
            }
        }

        if left_pressed {
            // 1. Dismiss buttons (`X` or `Close`) or clicking outside the popup rectangle.
            if layout.close_button.contains(mouse)
                || layout.done_button.contains(mouse)
                || !layout.popup.contains(mouse)
            {
                self.dismiss();
                return SettingsFrameOutcome {
                    is_open: false,
                    just_opened: false,
                    consumes_world_input: true,
                    cheat_money_grant,
                    return_to_menu: false,
                    reset_goal_progress: false,
                };
            }

            // 1b. Optional Main Menu footer button (available during active gameplay).
            if can_return_to_menu && layout.menu_button.contains(mouse) {
                self.dismiss();
                return SettingsFrameOutcome {
                    is_open: false,
                    just_opened: false,
                    consumes_world_input: true,
                    cheat_money_grant: 0,
                    return_to_menu: true,
                    reset_goal_progress: false,
                };
            }

            // 2. Tab bar switching (iterate dynamically over all registered tabs).
            for (tab, tab_rect) in tab_rects(layout.tab_bar) {
                if tab_rect.contains(mouse) {
                    self.select_tab(tab);
                    return SettingsFrameOutcome {
                        is_open: true,
                        just_opened: false,
                        consumes_world_input: true,
                        cheat_money_grant,
                        return_to_menu: false,
                        reset_goal_progress: false,
                    };
                }
            }

            // 3. Footer Reset button.
            if layout.reset_button.contains(mouse) {
                match self.active_tab {
                    SettingsTab::Controls => settings.reset_controls(),
                    SettingsTab::Cheats => settings.reset_cheats(),
                }
            }

            // 4. Active tab controls.
            match self.active_tab {
                SettingsTab::Controls => {
                    if layout.minus_button.contains(mouse) {
                        let stepper = HeldStepper::ScrollSensitivity(-1);
                        apply_stepper(settings, stepper);
                        self.held_stepper = Some((stepper, 0.0, 0.0));
                    } else if layout.plus_button.contains(mouse) {
                        let stepper = HeldStepper::ScrollSensitivity(1);
                        apply_stepper(settings, stepper);
                        self.held_stepper = Some((stepper, 0.0, 0.0));
                    } else if layout.slider_hit.contains(mouse) {
                        self.active_slider = Some(ActiveSlider::ScrollSensitivity);
                        let value = slider_x_to_value(mouse.x, layout.slider_track);
                        settings.set_scroll_sensitivity(value);
                    }
                }
                SettingsTab::Cheats => {
                    let thumb_hit = Rect::new(
                        layout.scrollbar_thumb.x - 4.0,
                        layout.scrollbar_thumb.y,
                        layout.scrollbar_thumb.w + 8.0,
                        layout.scrollbar_thumb.h,
                    );
                    if layout.cheats_max_scroll > 0.0 && thumb_hit.contains(mouse) {
                        self.scrollbar_drag = Some(mouse.y - layout.scrollbar_thumb.y);
                    } else if layout.cheats_max_scroll > 0.0 && layout.scrollbar_hit.contains(mouse) {
                        let track_span =
                            (layout.scrollbar_track.h - layout.scrollbar_thumb.h).max(1.0);
                        let thumb_top = mouse.y - layout.scrollbar_thumb.h * 0.5;
                        let t = ((thumb_top - layout.scrollbar_track.y) / track_span).clamp(0.0, 1.0);
                        self.cheats_scroll = t * layout.cheats_max_scroll;
                        self.scrollbar_drag = Some(layout.scrollbar_thumb.h * 0.5);
                    } else if layout.cheats_viewport.contains(mouse) {
                        if layout.give_money_button.contains(mouse) {
                            if allow_cheats {
                                cheat_money_grant =
                                    cheat_money_grant.saturating_add(CHEAT_MONEY_GRANT);
                            }
                        } else if layout.rebind_money_key_button.contains(mouse) {
                            self.listening_for_money_key = true;
                        } else if layout.reset_goals_progress_button.contains(mouse) {
                            if allow_cheats {
                                reset_goal_progress = true;
                            }
                        } else if layout.loading_minus_button.contains(mouse) {
                            let stepper = HeldStepper::LoadingSpeed(-1);
                            apply_stepper(settings, stepper);
                            self.held_stepper = Some((stepper, 0.0, 0.0));
                        } else if layout.loading_plus_button.contains(mouse) {
                            let stepper = HeldStepper::LoadingSpeed(1);
                            apply_stepper(settings, stepper);
                            self.held_stepper = Some((stepper, 0.0, 0.0));
                        } else if layout.loading_slider_hit.contains(mouse) {
                            self.active_slider = Some(ActiveSlider::LoadingSpeed);
                            let value = slider_x_to_range(
                                mouse.x,
                                layout.loading_slider_track,
                                MIN_TRANSFER_SPEED,
                                MAX_TRANSFER_SPEED,
                            );
                            settings.set_base_loading_speed(value);
                        } else if layout.unloading_minus_button.contains(mouse) {
                            let stepper = HeldStepper::UnloadingSpeed(-1);
                            apply_stepper(settings, stepper);
                            self.held_stepper = Some((stepper, 0.0, 0.0));
                        } else if layout.unloading_plus_button.contains(mouse) {
                            let stepper = HeldStepper::UnloadingSpeed(1);
                            apply_stepper(settings, stepper);
                            self.held_stepper = Some((stepper, 0.0, 0.0));
                        } else if layout.unloading_slider_hit.contains(mouse) {
                            self.active_slider = Some(ActiveSlider::UnloadingSpeed);
                            let value = slider_x_to_range(
                                mouse.x,
                                layout.unloading_slider_track,
                                MIN_TRANSFER_SPEED,
                                MAX_TRANSFER_SPEED,
                            );
                            settings.set_base_unloading_speed(value);
                        } else if layout.truck_minus_button.contains(mouse) {
                            let stepper = HeldStepper::TruckSpeed(-1);
                            apply_stepper(settings, stepper);
                            self.held_stepper = Some((stepper, 0.0, 0.0));
                        } else if layout.truck_plus_button.contains(mouse) {
                            let stepper = HeldStepper::TruckSpeed(1);
                            apply_stepper(settings, stepper);
                            self.held_stepper = Some((stepper, 0.0, 0.0));
                        } else if layout.truck_slider_hit.contains(mouse) {
                            self.active_slider = Some(ActiveSlider::TruckSpeed);
                            let value = slider_x_to_range(
                                mouse.x,
                                layout.truck_slider_track,
                                MIN_TRUCK_SPEED,
                                MAX_TRUCK_SPEED,
                            );
                            settings.set_truck_speed(value);
                        } else {
                            let mut handled = false;
                            for (level_idx, row) in layout.storage_levels.iter().enumerate() {
                                let delta = if row.sub5_button.contains(mouse) {
                                    Some(-5)
                                } else if row.sub1_button.contains(mouse) {
                                    Some(-1)
                                } else if row.add1_button.contains(mouse) {
                                    Some(1)
                                } else if row.add5_button.contains(mouse) {
                                    Some(5)
                                } else {
                                    None
                                };
                                if let Some(d) = delta {
                                    let stepper = HeldStepper::Storage {
                                        level_idx,
                                        delta: d,
                                    };
                                    apply_stepper(settings, stepper);
                                    self.held_stepper = Some((stepper, 0.0, 0.0));
                                    handled = true;
                                    break;
                                }
                            }
                            if !handled {
                                for (level_idx, row) in layout.production_levels.iter().enumerate() {
                                    let step_hundredths = if row.sub_half_button.contains(mouse) {
                                        Some(-50)
                                    } else if row.sub_step_button.contains(mouse) {
                                        Some(-5)
                                    } else if row.add_step_button.contains(mouse) {
                                        Some(5)
                                    } else if row.add_half_button.contains(mouse) {
                                        Some(50)
                                    } else {
                                        None
                                    };
                                    if let Some(step) = step_hundredths {
                                        let stepper = HeldStepper::Production {
                                            level_idx,
                                            step_hundredths: step,
                                        };
                                        apply_stepper(settings, stepper);
                                        self.held_stepper = Some((stepper, 0.0, 0.0));
                                        handled = true;
                                        break;
                                    }
                                }
                            }
                            if !handled {
                                for (goal_idx, row) in layout.goal_rows.iter().enumerate() {
                                    let c_delta = goal_stepper_hit(&row.circles, mouse);
                                    if let Some(d) = c_delta {
                                        let stepper = HeldStepper::GoalCircles {
                                            goal_idx,
                                            delta: d,
                                        };
                                        apply_stepper(settings, stepper);
                                        self.held_stepper = Some((stepper, 0.0, 0.0));
                                        break;
                                    }
                                    let s_delta = goal_stepper_hit(&row.squares, mouse);
                                    if let Some(d) = s_delta {
                                        let stepper = HeldStepper::GoalSquares {
                                            goal_idx,
                                            delta: d,
                                        };
                                        apply_stepper(settings, stepper);
                                        self.held_stepper = Some((stepper, 0.0, 0.0));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        SettingsFrameOutcome {
            is_open: self.is_open,
            just_opened: false,
            consumes_world_input: true,
            cheat_money_grant,
            return_to_menu: false,
            reset_goal_progress,
        }
    }

    /// Draws the HUD Settings button (always visible) and the modal popup rectangle when open.
    #[allow(dead_code)]
    pub fn draw(&self, settings: &GameSettings, current_credits: u64) {
        self.draw_with_options(settings, current_credits, true, false);
    }

    /// Draws the Settings modal (with optional HUD button and optional footer Main Menu button).
    pub fn draw_with_options(
        &self,
        settings: &GameSettings,
        current_credits: u64,
        show_hud_button: bool,
        can_return_to_menu: bool,
    ) {
        self.draw_with_world_options(
            settings,
            current_credits,
            show_hud_button,
            can_return_to_menu,
            CommodityKind::Circle,
        );
    }

    /// Draws the Settings modal with world-aware commodity labels on Progression Goals in Cheats.
    pub fn draw_with_world_options(
        &self,
        settings: &GameSettings,
        current_credits: u64,
        show_hud_button: bool,
        can_return_to_menu: bool,
        starting_commodity: CommodityKind,
    ) {
        let sw = screen_width();
        let sh = screen_height();
        let layout = compute_layout(sw, sh, self.cheats_scroll);
        let mouse = Vec2::from(mouse_position());

        if show_hud_button {
            self.draw_hud_button(layout.hud_button, mouse);
        }

        if !self.is_open {
            return;
        }

        let title_color = Color::new(0.92, 0.95, 1.0, 1.0);
        let accent_color = Color::new(0.36, 0.78, 0.98, 1.0);
        let muted_color = Color::new(0.72, 0.79, 0.88, 1.0);
        let border_color = Color::new(0.28, 0.42, 0.58, 0.95);

        // 1. Dimmed modal backdrop over the paused game world.
        draw_rectangle(0.0, 0.0, sw, sh, Color::new(0.02, 0.03, 0.05, 0.58));

        // 2. Drop shadow + popup rectangle container.
        let p = layout.popup;
        draw_rectangle(
            p.x + 5.0,
            p.y + 7.0,
            p.w,
            p.h,
            Color::new(0.0, 0.0, 0.0, 0.45),
        );
        draw_rectangle(p.x, p.y, p.w, p.h, Color::new(0.06, 0.085, 0.125, 0.97));
        draw_rectangle_lines(p.x, p.y, p.w, p.h, 2.0, border_color);

        // 3. Header bar with title, PAUSED pill, and [X] close button.
        let header_h = 44.0;
        draw_rectangle(
            p.x + 1.0,
            p.y + 1.0,
            p.w - 2.0,
            header_h - 1.0,
            Color::new(0.08, 0.115, 0.17, 1.0),
        );
        draw_line(
            p.x,
            p.y + header_h,
            p.x + p.w,
            p.y + header_h,
            1.0,
            Color::new(0.22, 0.32, 0.44, 0.85),
        );
        draw_text("SETTINGS", p.x + 20.0, p.y + 29.0, 21.0, title_color);

        // Small amber PAUSED badge next to SETTINGS title.
        let badge_rect = Rect::new(p.x + 126.0, p.y + 11.0, 72.0, 22.0);
        draw_rectangle(
            badge_rect.x,
            badge_rect.y,
            badge_rect.w,
            badge_rect.h,
            Color::new(0.96, 0.78, 0.30, 0.14),
        );
        draw_rectangle_lines(
            badge_rect.x,
            badge_rect.y,
            badge_rect.w,
            badge_rect.h,
            1.0,
            Color::new(0.96, 0.78, 0.30, 0.65),
        );
        draw_centered_text(
            "PAUSED",
            badge_rect,
            13.0,
            Color::new(0.96, 0.78, 0.30, 1.0),
        );

        // Header close [X] button.
        let cb = layout.close_button;
        let close_hovered = cb.contains(mouse);
        draw_rectangle(
            cb.x,
            cb.y,
            cb.w,
            cb.h,
            if close_hovered {
                Color::new(0.86, 0.28, 0.30, 0.30)
            } else {
                Color::new(0.11, 0.15, 0.22, 0.80)
            },
        );
        draw_rectangle_lines(
            cb.x,
            cb.y,
            cb.w,
            cb.h,
            1.0,
            if close_hovered {
                Color::new(0.94, 0.42, 0.42, 0.90)
            } else {
                Color::new(0.24, 0.34, 0.46, 0.75)
            },
        );
        let pad = 7.5;
        let x_col = if close_hovered {
            Color::new(1.0, 0.82, 0.82, 1.0)
        } else {
            muted_color
        };
        draw_line(
            cb.x + pad,
            cb.y + pad,
            cb.x + cb.w - pad,
            cb.y + cb.h - pad,
            1.8,
            x_col,
        );
        draw_line(
            cb.x + cb.w - pad,
            cb.y + pad,
            cb.x + pad,
            cb.y + cb.h - pad,
            1.8,
            x_col,
        );

        // 4. Multi-tab navigation bar.
        let tb = layout.tab_bar;
        draw_rectangle(
            tb.x,
            tb.y,
            tb.w,
            tb.h,
            Color::new(0.048, 0.068, 0.104, 1.0),
        );
        draw_line(
            tb.x,
            tb.y + tb.h,
            tb.x + tb.w,
            tb.y + tb.h,
            1.0,
            Color::new(0.22, 0.32, 0.44, 0.85),
        );

        for (tab, tr) in tab_rects(tb) {
            let active = tab == self.active_tab;
            let hovered = tr.contains(mouse);
            let bg = if active {
                Color::new(0.06, 0.085, 0.125, 1.0)
            } else if hovered {
                Color::new(0.10, 0.145, 0.21, 0.85)
            } else {
                Color::new(0.075, 0.105, 0.155, 0.70)
            };
            draw_rectangle(tr.x, tr.y, tr.w, tr.h, bg);
            draw_rectangle_lines(
                tr.x,
                tr.y,
                tr.w,
                tr.h,
                1.0,
                if active {
                    Color::new(0.28, 0.42, 0.58, 0.95)
                } else {
                    Color::new(0.20, 0.28, 0.38, 0.65)
                },
            );
            if active {
                draw_line(
                    tr.x + 1.0,
                    tr.y + tr.h,
                    tr.x + tr.w - 1.0,
                    tr.y + tr.h,
                    2.0,
                    Color::new(0.06, 0.085, 0.125, 1.0),
                );
                draw_line(tr.x, tr.y + 1.0, tr.x + tr.w, tr.y + 1.0, 2.5, accent_color);
            }
            draw_centered_text(
                tab.label(),
                tr,
                16.0,
                if active { title_color } else { muted_color },
            );
        }

        // 5. Active tab content.
        match self.active_tab {
            SettingsTab::Controls => {
                self.draw_controls_tab(
                    layout,
                    settings,
                    mouse,
                    title_color,
                    accent_color,
                    muted_color,
                );
            }
            SettingsTab::Cheats => {
                self.draw_cheats_tab(
                    layout,
                    settings,
                    current_credits,
                    can_return_to_menu,
                    starting_commodity,
                    mouse,
                    title_color,
                    accent_color,
                    muted_color,
                );
            }
        }

        // 6. Footer bar with Reset Default and Close buttons.
        let ft = layout.footer;
        draw_line(
            ft.x,
            ft.y,
            ft.x + ft.w,
            ft.y,
            1.0,
            Color::new(0.22, 0.32, 0.44, 0.85),
        );

        let is_default = match self.active_tab {
            SettingsTab::Controls => settings.is_controls_default(),
            SettingsTab::Cheats => settings.is_cheats_default(),
        };
        let reset_hovered = !is_default && layout.reset_button.contains(mouse);
        draw_rectangle(
            layout.reset_button.x,
            layout.reset_button.y,
            layout.reset_button.w,
            layout.reset_button.h,
            if is_default {
                Color::new(0.08, 0.11, 0.16, 0.55)
            } else if reset_hovered {
                Color::new(0.15, 0.21, 0.30, 0.95)
            } else {
                Color::new(0.10, 0.14, 0.21, 0.90)
            },
        );
        draw_rectangle_lines(
            layout.reset_button.x,
            layout.reset_button.y,
            layout.reset_button.w,
            layout.reset_button.h,
            1.0,
            if is_default {
                Color::new(0.20, 0.27, 0.36, 0.45)
            } else if reset_hovered {
                accent_color
            } else {
                Color::new(0.26, 0.37, 0.50, 0.85)
            },
        );
        draw_centered_text(
            "Reset Default",
            layout.reset_button,
            15.0,
            if is_default {
                Color::new(0.45, 0.52, 0.62, 0.65)
            } else {
                muted_color
            },
        );

        if can_return_to_menu {
            let menu_hovered = layout.menu_button.contains(mouse);
            draw_rectangle(
                layout.menu_button.x,
                layout.menu_button.y,
                layout.menu_button.w,
                layout.menu_button.h,
                if menu_hovered {
                    Color::new(0.18, 0.24, 0.34, 0.95)
                } else {
                    Color::new(0.10, 0.14, 0.21, 0.90)
                },
            );
            draw_rectangle_lines(
                layout.menu_button.x,
                layout.menu_button.y,
                layout.menu_button.w,
                layout.menu_button.h,
                1.0,
                if menu_hovered {
                    accent_color
                } else {
                    Color::new(0.28, 0.40, 0.54, 0.85)
                },
            );
            draw_centered_text(
                "Main Menu",
                layout.menu_button,
                15.0,
                if menu_hovered { title_color } else { muted_color },
            );
        }

        let done_hovered = layout.done_button.contains(mouse);
        draw_rectangle(
            layout.done_button.x,
            layout.done_button.y,
            layout.done_button.w,
            layout.done_button.h,
            if done_hovered {
                Color::new(0.18, 0.44, 0.64, 0.98)
            } else {
                Color::new(0.13, 0.33, 0.49, 0.95)
            },
        );
        draw_rectangle_lines(
            layout.done_button.x,
            layout.done_button.y,
            layout.done_button.w,
            layout.done_button.h,
            1.5,
            if done_hovered {
                Color::new(0.55, 0.87, 1.0, 1.0)
            } else {
                accent_color
            },
        );
        draw_centered_text("Close", layout.done_button, 16.0, title_color);
    }

    fn draw_hud_button(&self, rect: Rect, mouse: Vec2) {
        let hovered = rect.contains(mouse);
        let fill = if self.is_open {
            Color::new(0.12, 0.28, 0.42, 0.94)
        } else if hovered {
            Color::new(0.09, 0.14, 0.21, 0.94)
        } else {
            Color::new(0.05, 0.07, 0.10, 0.84)
        };
        let border = if self.is_open || hovered {
            Color::new(0.36, 0.78, 0.98, 0.95)
        } else {
            Color::new(0.24, 0.34, 0.46, 0.85)
        };
        draw_rectangle(rect.x, rect.y, rect.w, rect.h, fill);
        draw_rectangle_lines(rect.x, rect.y, rect.w, rect.h, 1.5, border);
        draw_centered_text(
            "Settings",
            rect,
            16.0,
            if self.is_open || hovered {
                Color::new(0.95, 0.98, 1.0, 1.0)
            } else {
                Color::new(0.84, 0.90, 0.97, 1.0)
            },
        );
    }

    fn draw_controls_tab(
        &self,
        layout: PopupLayout,
        settings: &GameSettings,
        mouse: Vec2,
        title_color: Color,
        accent_color: Color,
        muted_color: Color,
    ) {
        let c = layout.content;
        let card = Rect::new(c.x, c.y, c.w, 126.0);
        draw_card_box(card);

        draw_text(
            "Mouse Scroll Sensitivity",
            card.x + 16.0,
            card.y + 28.0,
            18.0,
            title_color,
        );

        let value_text = format!("{:.2}x", settings.scroll_sensitivity);
        let value_badge = Rect::new(card.x + card.w - 82.0, card.y + 11.0, 66.0, 24.0);
        draw_value_badge(value_badge, &value_text, accent_color, 15.0);

        draw_text(
            "Adjusts zoom speed for mouse wheel and trackpad scrolling.",
            card.x + 16.0,
            card.y + 50.0,
            14.0,
            muted_color,
        );

        draw_step_button(
            layout.minus_button,
            false,
            true,
            mouse,
            accent_color,
            muted_color,
        );
        draw_step_button(
            layout.plus_button,
            true,
            true,
            mouse,
            accent_color,
            muted_color,
        );

        draw_slider_widget(
            layout.slider_track,
            layout.slider_hit,
            value_to_slider_t(settings.scroll_sensitivity),
            value_to_slider_t(DEFAULT_SCROLL_SENSITIVITY),
            self.active_slider == Some(ActiveSlider::ScrollSensitivity),
            mouse,
            accent_color,
        );

        let tr = layout.slider_track;
        let default_x = tr.x + value_to_slider_t(DEFAULT_SCROLL_SENSITIVITY) * tr.w;
        let label_y = tr.y + tr.h + 21.0;
        let dim_label = Color::new(0.56, 0.64, 0.74, 1.0);
        draw_text("0.10x (Slow)", tr.x, label_y, 13.0, dim_label);

        let def_label = "1.00x";
        let def_dims = measure_text(def_label, None, 13, 1.0);
        draw_text(
            def_label,
            default_x - def_dims.width * 0.5,
            label_y,
            13.0,
            dim_label,
        );

        let max_label = "3.00x (Fast)";
        let max_dims = measure_text(max_label, None, 13, 1.0);
        draw_text(
            max_label,
            tr.x + tr.w - max_dims.width,
            label_y,
            13.0,
            dim_label,
        );

        // Quick-reference Shortcuts card below the sensitivity slider.
        let ref_card = Rect::new(c.x, c.y + 138.0, c.w, (c.h - 138.0).max(120.0));
        draw_card_box(ref_card);
        draw_text(
            "Controls & Hotkeys",
            ref_card.x + 16.0,
            ref_card.y + 26.0,
            18.0,
            title_color,
        );
        draw_text(
            "Camera navigation, facility management, and simulation playback.",
            ref_card.x + 16.0,
            ref_card.y + 46.0,
            14.0,
            muted_color,
        );

        let money_key_str = format!("[{}]", key_label(settings.cheat_money_key));
        let shortcuts: [(&str, &str); 10] = [
            ("WASD / Arrows / Drag", "Pan camera"),
            ("Wheel / Q, E / -, +", "Zoom camera"),
            ("R", "Reset camera view"),
            ("Left Menu + Node", "Apply intersection type"),
            ("Click Farm/Market/Station", "Open upgrades & trucks"),
            ("Space", "Pause / Resume"),
            ("1 / 2 / 3", "Speed (1x / 2x / 4x)"),
            ("P / X", "Farm prod / Clear stock"),
            (&money_key_str, "Give cheat money"),
            ("Esc", "Game Menu / Close"),
        ];

        let col_gap = 12.0;
        let col_w = (ref_card.w - 32.0 - col_gap) * 0.5;
        let row_h = 36.0;
        let row_gap = 6.0;
        let start_y = ref_card.y + 62.0;
        for (idx, (keys, desc)) in shortcuts.iter().enumerate() {
            let col = idx / 5;
            let row = idx % 5;
            let rx = ref_card.x + 16.0 + col as f32 * (col_w + col_gap);
            let ry = start_y + row as f32 * (row_h + row_gap);
            if ry + row_h > ref_card.y + ref_card.h - 6.0 {
                continue;
            }
            let box_rect = Rect::new(rx, ry, col_w, row_h);
            draw_rectangle(
                box_rect.x,
                box_rect.y,
                box_rect.w,
                box_rect.h,
                Color::new(0.055, 0.08, 0.12, 0.85),
            );
            draw_rectangle_lines(
                box_rect.x,
                box_rect.y,
                box_rect.w,
                box_rect.h,
                1.0,
                Color::new(0.18, 0.27, 0.38, 0.65),
            );
            draw_text(keys, box_rect.x + 9.0, box_rect.y + 15.0, 13.5, accent_color);
            draw_text(desc, box_rect.x + 9.0, box_rect.y + 30.0, 13.0, muted_color);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_cheats_tab(
        &self,
        layout: PopupLayout,
        settings: &GameSettings,
        current_credits: u64,
        allow_run_cheats: bool,
        starting_commodity: CommodityKind,
        mouse: Vec2,
        title_color: Color,
        accent_color: Color,
        muted_color: Color,
    ) {
        let emerald = Color::new(0.30, 0.96, 0.58, 1.0);
        let amber = Color::new(0.98, 0.76, 0.24, 1.0);
        let content_mouse =
            if layout.cheats_viewport.contains(mouse) && self.scrollbar_drag.is_none() {
                mouse
            } else {
                Vec2::new(-10000.0, -10000.0)
            };

        let vp = layout.cheats_viewport;
        {
            let gl = unsafe { get_internal_gl() };
            let (screen_w_px, screen_h_px) = miniquad::window::screen_size();
            let scale_x = screen_w_px / screen_width().max(1.0);
            let scale_y = screen_h_px / screen_height().max(1.0);
            let sx0 = ((vp.x - 1.0) * scale_x).round().clamp(0.0, screen_w_px) as i32;
            let sx1 = ((vp.x + vp.w + 1.0) * scale_x)
                .round()
                .clamp(0.0, screen_w_px) as i32;
            let sy0 = (vp.y * scale_y).round().clamp(0.0, screen_h_px) as i32;
            let sy1 = ((vp.y + vp.h) * scale_y)
                .round()
                .clamp(0.0, screen_h_px) as i32;
            gl.quad_gl
                .scissor(Some((sx0, sy0, (sx1 - sx0).max(0), (sy1 - sy0).max(0))));
        }

        // --- Card 1: Give Money ---
        let money_card = layout.money_card;
        draw_card_box(money_card);
        draw_text(
            "Give Money",
            money_card.x + 16.0,
            money_card.y + 24.0,
            18.0,
            title_color,
        );

        let funds_str = format!("Funds: ${}", current_credits);
        let funds_dims = measure_text(&funds_str, None, 15, 1.0);
        let badge_w = (funds_dims.width + 20.0).max(96.0);
        let funds_badge = Rect::new(
            money_card.x + money_card.w - badge_w - 16.0,
            money_card.y + 8.0,
            badge_w,
            23.0,
        );
        draw_rectangle(
            funds_badge.x,
            funds_badge.y,
            funds_badge.w,
            funds_badge.h,
            Color::new(0.18, 0.72, 0.44, 0.16),
        );
        draw_rectangle_lines(
            funds_badge.x,
            funds_badge.y,
            funds_badge.w,
            funds_badge.h,
            1.0,
            Color::new(0.30, 0.90, 0.56, 0.65),
        );
        draw_centered_text(&funds_str, funds_badge, 15.0, emerald);

        draw_text(
            format!(
                "Grants +${} immediately. Works anytime via hotkey [{}].",
                CHEAT_MONEY_GRANT,
                key_label(settings.cheat_money_key)
            ),
            money_card.x + 16.0,
            money_card.y + 42.0,
            13.5,
            muted_color,
        );

        let gm = layout.give_money_button;
        let gm_hovered = gm.contains(content_mouse);
        draw_rectangle(
            gm.x,
            gm.y,
            gm.w,
            gm.h,
            if gm_hovered {
                Color::new(0.20, 0.72, 0.46, 0.38)
            } else {
                Color::new(0.16, 0.58, 0.36, 0.24)
            },
        );
        draw_rectangle_lines(
            gm.x,
            gm.y,
            gm.w,
            gm.h,
            1.4,
            if gm_hovered {
                Color::new(0.46, 1.0, 0.70, 1.0)
            } else {
                emerald
            },
        );
        draw_centered_text(
            &format!("+ Give ${}", CHEAT_MONEY_GRANT),
            gm,
            15.5,
            emerald,
        );

        let rb = layout.rebind_money_key_button;
        let rb_hovered = rb.contains(content_mouse);
        draw_text(
            "Hotkey:",
            rb.x - 56.0,
            rb.y + rb.h * 0.5 + 5.0,
            14.0,
            muted_color,
        );
        draw_rectangle(
            rb.x,
            rb.y,
            rb.w,
            rb.h,
            if self.listening_for_money_key {
                Color::new(0.96, 0.78, 0.30, 0.22)
            } else if rb_hovered {
                Color::new(0.14, 0.22, 0.32, 0.95)
            } else {
                Color::new(0.10, 0.145, 0.21, 0.92)
            },
        );
        draw_rectangle_lines(
            rb.x,
            rb.y,
            rb.w,
            rb.h,
            1.2,
            if self.listening_for_money_key {
                amber
            } else if rb_hovered {
                accent_color
            } else {
                Color::new(0.26, 0.38, 0.52, 0.85)
            },
        );
        let key_text = if self.listening_for_money_key {
            "Press key...".to_owned()
        } else {
            format!("[{}]", key_label(settings.cheat_money_key))
        };
        draw_centered_text(
            &key_text,
            rb,
            14.0,
            if self.listening_for_money_key {
                amber
            } else {
                title_color
            },
        );

        // --- Card 2: Farm Storage Capacity (Levels 1-4) ---
        let storage_card = layout.storage_card;
        draw_card_box(storage_card);
        draw_text(
            "Farm Storage Capacity",
            storage_card.x + 16.0,
            storage_card.y + 23.0,
            18.0,
            title_color,
        );

        let tiers_summary = format!(
            "{} / {} / {} / {}",
            settings.storage_capacities[0],
            settings.storage_capacities[1],
            settings.storage_capacities[2],
            settings.storage_capacities[3]
        );
        let tiers_dims = measure_text(&tiers_summary, None, 14, 1.0);
        let tiers_w = (tiers_dims.width + 18.0).max(98.0);
        let tiers_badge = Rect::new(
            storage_card.x + storage_card.w - tiers_w - 16.0,
            storage_card.y + 8.0,
            tiers_w,
            22.0,
        );
        draw_value_badge(tiers_badge, &tiers_summary, accent_color, 14.0);

        draw_text(
            "Configure max cargo storage for each Farm upgrade level (1-96).",
            storage_card.x + 16.0,
            storage_card.y + 41.0,
            13.5,
            muted_color,
        );

        for (idx, row) in layout.storage_levels.iter().enumerate() {
            let cap = settings.storage_capacities[idx];
            let is_modified = cap != DEFAULT_STORAGE_CAPACITIES[idx];
            let cell_hovered = row.cell.contains(content_mouse);

            draw_rectangle(
                row.cell.x,
                row.cell.y,
                row.cell.w,
                row.cell.h,
                if cell_hovered {
                    Color::new(0.075, 0.105, 0.155, 0.95)
                } else {
                    Color::new(0.055, 0.08, 0.12, 0.90)
                },
            );
            draw_rectangle_lines(
                row.cell.x,
                row.cell.y,
                row.cell.w,
                row.cell.h,
                1.0,
                if is_modified {
                    Color::new(0.30, 0.80, 0.56, 0.55)
                } else {
                    Color::new(0.19, 0.28, 0.40, 0.72)
                },
            );

            draw_text(
                format!("Level {}", idx + 1),
                row.cell.x + 10.0,
                row.cell.y + 21.0,
                14.5,
                title_color,
            );

            let can_dec = cap > MIN_STORAGE_CAPACITY;
            let can_inc = cap < MAX_STORAGE_CAPACITY;
            draw_text_button(
                row.sub5_button,
                "-5",
                can_dec,
                content_mouse,
                accent_color,
                muted_color,
            );
            draw_text_button(
                row.sub1_button,
                "-",
                can_dec,
                content_mouse,
                accent_color,
                muted_color,
            );

            draw_rectangle(
                row.value_box.x,
                row.value_box.y,
                row.value_box.w,
                row.value_box.h,
                Color::new(0.035, 0.052, 0.082, 0.96),
            );
            draw_rectangle_lines(
                row.value_box.x,
                row.value_box.y,
                row.value_box.w,
                row.value_box.h,
                1.0,
                if is_modified {
                    Color::new(0.30, 0.90, 0.56, 0.65)
                } else {
                    Color::new(0.24, 0.34, 0.46, 0.80)
                },
            );
            draw_centered_text(
                &cap.to_string(),
                row.value_box,
                14.5,
                if is_modified { emerald } else { title_color },
            );

            draw_text_button(
                row.add1_button,
                "+",
                can_inc,
                content_mouse,
                accent_color,
                muted_color,
            );
            draw_text_button(
                row.add5_button,
                "+5",
                can_inc,
                content_mouse,
                accent_color,
                muted_color,
            );
        }

        // --- Card 3: Item Generation Speed (Levels 1-4) ---
        let production_card = layout.production_card;
        draw_card_box(production_card);
        draw_text(
            "Item Generation Speed",
            production_card.x + 16.0,
            production_card.y + 23.0,
            18.0,
            title_color,
        );

        let prod_summary = format!(
            "{:.2} / {:.2} / {:.2} / {:.2}",
            settings.production_speeds[0],
            settings.production_speeds[1],
            settings.production_speeds[2],
            settings.production_speeds[3]
        );
        let prod_dims = measure_text(&prod_summary, None, 13, 1.0);
        let prod_w = (prod_dims.width + 16.0).max(120.0);
        let prod_badge = Rect::new(
            production_card.x + production_card.w - prod_w - 16.0,
            production_card.y + 8.0,
            prod_w,
            22.0,
        );
        draw_value_badge(prod_badge, &prod_summary, accent_color, 13.0);

        draw_text(
            "Configure generation speed (/s) for each Farm level (0.10-10.00).",
            production_card.x + 16.0,
            production_card.y + 41.0,
            13.5,
            muted_color,
        );

        for (idx, row) in layout.production_levels.iter().enumerate() {
            let spd = settings.production_speeds[idx];
            let is_modified = (spd - DEFAULT_PRODUCTION_SPEEDS[idx]).abs() >= 0.005;
            let cell_hovered = row.cell.contains(content_mouse);

            draw_rectangle(
                row.cell.x,
                row.cell.y,
                row.cell.w,
                row.cell.h,
                if cell_hovered {
                    Color::new(0.075, 0.105, 0.155, 0.95)
                } else {
                    Color::new(0.055, 0.08, 0.12, 0.90)
                },
            );
            draw_rectangle_lines(
                row.cell.x,
                row.cell.y,
                row.cell.w,
                row.cell.h,
                1.0,
                if is_modified {
                    Color::new(0.30, 0.80, 0.56, 0.55)
                } else {
                    Color::new(0.19, 0.28, 0.40, 0.72)
                },
            );

            draw_text(
                format!("Level {}", idx + 1),
                row.cell.x + 8.0,
                row.cell.y + 21.0,
                14.0,
                title_color,
            );

            let can_dec = spd > MIN_PRODUCTION_SPEED + 0.005;
            let can_inc = spd < MAX_PRODUCTION_SPEED - 0.005;
            draw_text_button_sized(
                row.sub_half_button,
                "-0.5",
                11.5,
                can_dec,
                content_mouse,
                accent_color,
                muted_color,
            );
            draw_text_button_sized(
                row.sub_step_button,
                "-",
                13.5,
                can_dec,
                content_mouse,
                accent_color,
                muted_color,
            );

            draw_rectangle(
                row.value_box.x,
                row.value_box.y,
                row.value_box.w,
                row.value_box.h,
                Color::new(0.035, 0.052, 0.082, 0.96),
            );
            draw_rectangle_lines(
                row.value_box.x,
                row.value_box.y,
                row.value_box.w,
                row.value_box.h,
                1.0,
                if is_modified {
                    Color::new(0.30, 0.90, 0.56, 0.65)
                } else {
                    Color::new(0.24, 0.34, 0.46, 0.80)
                },
            );
            draw_centered_text(
                &format!("{:.2}", spd),
                row.value_box,
                14.0,
                if is_modified { emerald } else { title_color },
            );

            draw_text_button_sized(
                row.add_step_button,
                "+",
                13.5,
                can_inc,
                content_mouse,
                accent_color,
                muted_color,
            );
            draw_text_button_sized(
                row.add_half_button,
                "+0.5",
                11.5,
                can_inc,
                content_mouse,
                accent_color,
                muted_color,
            );
        }

        // --- Card 4: Bay Loading & Unloading Speed ---
        let speed_card = layout.speed_card;
        draw_card_box(speed_card);
        draw_text(
            "Bay Loading & Unloading Speed",
            speed_card.x + 16.0,
            speed_card.y + 23.0,
            18.0,
            title_color,
        );
        draw_text(
            "Base transfer rate per bay (0.10 - 5.00/s; tick mark = default).",
            speed_card.x + 16.0,
            speed_card.y + 41.0,
            13.5,
            muted_color,
        );

        // Row 1: Farm Loading Speed
        draw_text(
            "Farm Loading Speed",
            speed_card.x + 16.0,
            speed_card.y + 65.0,
            15.0,
            title_color,
        );
        draw_text(
            format!("(Def: {:.2}/s)", DEFAULT_BASE_LOADING_SPEED),
            speed_card.x + 166.0,
            speed_card.y + 65.0,
            13.0,
            Color::new(0.56, 0.64, 0.74, 1.0),
        );
        let load_badge = Rect::new(
            speed_card.x + speed_card.w - 16.0 - 78.0,
            speed_card.y + 50.0,
            78.0,
            21.0,
        );
        draw_value_badge(
            load_badge,
            &format!("{:.2}/s", settings.base_loading_speed),
            emerald,
            14.5,
        );

        draw_step_button(
            layout.loading_minus_button,
            false,
            settings.base_loading_speed > MIN_TRANSFER_SPEED + 0.005,
            content_mouse,
            emerald,
            muted_color,
        );
        draw_step_button(
            layout.loading_plus_button,
            true,
            settings.base_loading_speed < MAX_TRANSFER_SPEED - 0.005,
            content_mouse,
            emerald,
            muted_color,
        );
        draw_slider_widget(
            layout.loading_slider_track,
            layout.loading_slider_hit,
            range_to_slider_t(
                settings.base_loading_speed,
                MIN_TRANSFER_SPEED,
                MAX_TRANSFER_SPEED,
            ),
            range_to_slider_t(
                DEFAULT_BASE_LOADING_SPEED,
                MIN_TRANSFER_SPEED,
                MAX_TRANSFER_SPEED,
            ),
            self.active_slider == Some(ActiveSlider::LoadingSpeed),
            content_mouse,
            emerald,
        );

        // Row 2: Market / Station Unloading Speed
        draw_text(
            "Market/Station Unload",
            speed_card.x + 16.0,
            speed_card.y + 125.0,
            15.0,
            title_color,
        );
        draw_text(
            format!("(Def: {:.2}/s)", DEFAULT_BASE_UNLOADING_SPEED),
            speed_card.x + 190.0,
            speed_card.y + 125.0,
            13.0,
            Color::new(0.56, 0.64, 0.74, 1.0),
        );
        let unload_badge = Rect::new(
            speed_card.x + speed_card.w - 16.0 - 78.0,
            speed_card.y + 110.0,
            78.0,
            21.0,
        );
        draw_value_badge(
            unload_badge,
            &format!("{:.2}/s", settings.base_unloading_speed),
            amber,
            14.5,
        );

        draw_step_button(
            layout.unloading_minus_button,
            false,
            settings.base_unloading_speed > MIN_TRANSFER_SPEED + 0.005,
            content_mouse,
            amber,
            muted_color,
        );
        draw_step_button(
            layout.unloading_plus_button,
            true,
            settings.base_unloading_speed < MAX_TRANSFER_SPEED - 0.005,
            content_mouse,
            amber,
            muted_color,
        );
        draw_slider_widget(
            layout.unloading_slider_track,
            layout.unloading_slider_hit,
            range_to_slider_t(
                settings.base_unloading_speed,
                MIN_TRANSFER_SPEED,
                MAX_TRANSFER_SPEED,
            ),
            range_to_slider_t(
                DEFAULT_BASE_UNLOADING_SPEED,
                MIN_TRANSFER_SPEED,
                MAX_TRANSFER_SPEED,
            ),
            self.active_slider == Some(ActiveSlider::UnloadingSpeed),
            content_mouse,
            amber,
        );

        // --- Card 5: Truck Travel Speed ---
        let truck_card = layout.truck_speed_card;
        let truck_accent = Color::new(0.42, 0.80, 1.0, 1.0);
        draw_card_box(truck_card);
        draw_text(
            "Truck Travel Speed",
            truck_card.x + 16.0,
            truck_card.y + 23.0,
            18.0,
            title_color,
        );
        draw_text(
            format!(
                "Single speed for all trucks ({:.1} - {:.1} m/s; tick mark = default).",
                MIN_TRUCK_SPEED, MAX_TRUCK_SPEED
            ),
            truck_card.x + 16.0,
            truck_card.y + 41.0,
            13.5,
            muted_color,
        );
        draw_text(
            format!("(Def: {:.1} m/s)", DEFAULT_TRUCK_SPEED),
            truck_card.x + 16.0,
            truck_card.y + 65.0,
            13.0,
            Color::new(0.56, 0.64, 0.74, 1.0),
        );
        let truck_badge = Rect::new(
            truck_card.x + truck_card.w - 16.0 - 94.0,
            truck_card.y + 50.0,
            94.0,
            21.0,
        );
        draw_value_badge(
            truck_badge,
            &format!("{:.1} m/s", settings.truck_speed),
            truck_accent,
            14.5,
        );

        draw_step_button(
            layout.truck_minus_button,
            false,
            settings.truck_speed > MIN_TRUCK_SPEED + 0.05,
            content_mouse,
            truck_accent,
            muted_color,
        );
        draw_step_button(
            layout.truck_plus_button,
            true,
            settings.truck_speed < MAX_TRUCK_SPEED - 0.05,
            content_mouse,
            truck_accent,
            muted_color,
        );
        draw_slider_widget(
            layout.truck_slider_track,
            layout.truck_slider_hit,
            range_to_slider_t(settings.truck_speed, MIN_TRUCK_SPEED, MAX_TRUCK_SPEED),
            range_to_slider_t(DEFAULT_TRUCK_SPEED, MIN_TRUCK_SPEED, MAX_TRUCK_SPEED),
            self.active_slider == Some(ActiveSlider::TruckSpeed),
            content_mouse,
            truck_accent,
        );

        // --- Card 6: Progression Goals (Goals 1-4) ---
        let goals_card = layout.goals_card;
        let sky = Color::new(0.36, 0.78, 1.0, 1.0);
        let violet = Color::new(0.78, 0.56, 1.0, 1.0);
        draw_card_box(goals_card);
        draw_text(
            "Progression Goals",
            goals_card.x + 16.0,
            goals_card.y + 23.0,
            18.0,
            title_color,
        );

        draw_text_button_sized(
            layout.reset_goals_progress_button,
            "Reset Progress",
            12.5,
            allow_run_cheats,
            content_mouse,
            amber,
            muted_color,
        );

        let goals_subtitle = match starting_commodity {
            CommodityKind::Circle => {
                "Configure Circles/min (Lv 1+) & Squares/min (Lv 3+) for Goals 1-4 (0 = off)."
            }
            CommodityKind::Square => {
                "Configure Squares/min (Lv 1+) & Circles/min (Lv 3+) for Goals 1-4 (0 = off)."
            }
        };
        draw_text(
            goals_subtitle,
            goals_card.x + 16.0,
            goals_card.y + 41.0,
            13.5,
            muted_color,
        );

        for (idx, row) in layout.goal_rows.iter().enumerate() {
            let goal = settings.goals[idx];
            let def = DEFAULT_PROGRESSION_GOALS[idx];
            let c_modified = (goal.circles_per_minute - def.circles_per_minute).abs() >= 0.005;
            let s_modified = (goal.squares_per_minute - def.squares_per_minute).abs() >= 0.005;
            let is_modified = c_modified || s_modified;
            let row_hovered = row.row.contains(content_mouse);

            draw_rectangle(
                row.row.x,
                row.row.y,
                row.row.w,
                row.row.h,
                if row_hovered {
                    Color::new(0.075, 0.105, 0.155, 0.95)
                } else {
                    Color::new(0.055, 0.08, 0.12, 0.90)
                },
            );
            draw_rectangle_lines(
                row.row.x,
                row.row.y,
                row.row.w,
                row.row.h,
                1.0,
                if is_modified {
                    Color::new(0.30, 0.80, 0.56, 0.55)
                } else {
                    Color::new(0.19, 0.28, 0.40, 0.72)
                },
            );

            draw_text(
                format!("Goal {}", idx + 1),
                row.row.x + 10.0,
                row.row.y + 22.0,
                14.5,
                title_color,
            );

            let cy = row.row.y + row.row.h * 0.5;
            let primary_col = match starting_commodity {
                CommodityKind::Circle => amber,
                CommodityKind::Square => sky,
            };
            let secondary_col = match starting_commodity {
                CommodityKind::Circle => sky,
                CommodityKind::Square => amber,
            };

            let p_icon_x = row.circles.sub5_button.x - 27.0;
            match starting_commodity {
                CommodityKind::Circle => {
                    draw_circle(p_icon_x, cy, 4.5, amber);
                    draw_text("C", p_icon_x + 8.0, row.row.y + 21.5, 13.5, amber);
                }
                CommodityKind::Square => {
                    draw_rectangle(p_icon_x - 4.5, cy - 4.5, 9.0, 9.0, violet);
                    draw_text("S", p_icon_x + 8.0, row.row.y + 21.5, 13.5, sky);
                }
            }
            draw_goal_stepper(
                row.circles,
                goal.circles_per_minute,
                c_modified,
                content_mouse,
                primary_col,
                title_color,
                muted_color,
            );

            let s_icon_x = row.squares.sub5_button.x - 31.0;
            match starting_commodity {
                CommodityKind::Circle => {
                    draw_rectangle(s_icon_x, cy - 4.5, 9.0, 9.0, violet);
                    draw_text("S", s_icon_x + 12.0, row.row.y + 21.5, 13.5, sky);
                }
                CommodityKind::Square => {
                    draw_circle(s_icon_x + 4.5, cy, 4.5, amber);
                    draw_text("C", s_icon_x + 12.0, row.row.y + 21.5, 13.5, amber);
                }
            }
            draw_goal_stepper(
                row.squares,
                goal.squares_per_minute,
                s_modified,
                content_mouse,
                secondary_col,
                title_color,
                muted_color,
            );
        }

        {
            let gl = unsafe { get_internal_gl() };
            gl.quad_gl.scissor(None);
        }

        // Vertical scrollbar on the right edge of the Cheats content area.
        if layout.cheats_max_scroll > 0.0 {
            let track = layout.scrollbar_track;
            let thumb = layout.scrollbar_thumb;
            let thumb_hit = Rect::new(thumb.x - 4.0, thumb.y, thumb.w + 8.0, thumb.h);
            let hovered = thumb_hit.contains(mouse) || layout.scrollbar_hit.contains(mouse);
            let dragging = self.scrollbar_drag.is_some();

            draw_rectangle(
                track.x,
                track.y,
                track.w,
                track.h,
                Color::new(0.045, 0.065, 0.098, 0.90),
            );
            draw_rectangle_lines(
                track.x,
                track.y,
                track.w,
                track.h,
                1.0,
                Color::new(0.18, 0.26, 0.36, 0.65),
            );
            draw_rectangle(
                thumb.x + 1.0,
                thumb.y + 1.0,
                (thumb.w - 2.0).max(2.0),
                (thumb.h - 2.0).max(6.0),
                if dragging {
                    Color::new(0.46, 0.84, 1.0, 0.96)
                } else if hovered {
                    Color::new(0.36, 0.66, 0.86, 0.90)
                } else {
                    Color::new(0.24, 0.38, 0.52, 0.85)
                },
            );
        }
    }
}

fn format_goal_rate(value: f32) -> String {
    if (value - value.round()).abs() < 0.05 {
        format!("{:.0}", value.round())
    } else {
        format!("{:.1}", value)
    }
}

fn draw_goal_stepper(
    stepper: GoalTargetStepperLayout,
    value: f32,
    is_modified: bool,
    mouse: Vec2,
    accent_color: Color,
    title_color: Color,
    muted_color: Color,
) {
    let can_dec = value > MIN_GOAL_RATE + 0.005;
    let can_inc = value < MAX_GOAL_RATE - 0.005;
    draw_text_button_sized(
        stepper.sub5_button,
        "-5",
        11.5,
        can_dec,
        mouse,
        accent_color,
        muted_color,
    );
    draw_text_button_sized(
        stepper.sub1_button,
        "-",
        13.5,
        can_dec,
        mouse,
        accent_color,
        muted_color,
    );
    draw_rectangle(
        stepper.value_box.x,
        stepper.value_box.y,
        stepper.value_box.w,
        stepper.value_box.h,
        Color::new(0.035, 0.052, 0.082, 0.96),
    );
    draw_rectangle_lines(
        stepper.value_box.x,
        stepper.value_box.y,
        stepper.value_box.w,
        stepper.value_box.h,
        1.0,
        if is_modified {
            Color::new(0.30, 0.90, 0.56, 0.65)
        } else {
            Color::new(0.24, 0.34, 0.46, 0.80)
        },
    );
    let emerald = Color::new(0.30, 0.96, 0.58, 1.0);
    draw_centered_text(
        &format_goal_rate(value),
        stepper.value_box,
        13.5,
        if is_modified { emerald } else { title_color },
    );
    draw_text_button_sized(
        stepper.add1_button,
        "+",
        13.5,
        can_inc,
        mouse,
        accent_color,
        muted_color,
    );
    draw_text_button_sized(
        stepper.add5_button,
        "+5",
        11.5,
        can_inc,
        mouse,
        accent_color,
        muted_color,
    );
}

fn goal_stepper_hit(stepper: &GoalTargetStepperLayout, mouse: Vec2) -> Option<i32> {
    if stepper.sub5_button.contains(mouse) {
        Some(-5)
    } else if stepper.sub1_button.contains(mouse) {
        Some(-1)
    } else if stepper.add1_button.contains(mouse) {
        Some(1)
    } else if stepper.add5_button.contains(mouse) {
        Some(5)
    } else {
        None
    }
}

#[inline]
const fn cheats_wheel_platform_divisor() -> f32 {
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

fn apply_stepper(settings: &mut GameSettings, stepper: HeldStepper) {
    match stepper {
        HeldStepper::ScrollSensitivity(dir) => {
            settings.adjust_scroll_sensitivity(dir as f32 * SENSITIVITY_STEP);
        }
        HeldStepper::Storage { level_idx, delta } => {
            settings.adjust_storage_capacity(level_idx, delta);
        }
        HeldStepper::Production {
            level_idx,
            step_hundredths,
        } => {
            let delta = match step_hundredths {
                s if s <= -50 => -PRODUCTION_SPEED_COARSE_STEP,
                s if s >= 50 => PRODUCTION_SPEED_COARSE_STEP,
                s if s < 0 => -PRODUCTION_SPEED_FINE_STEP,
                _ => PRODUCTION_SPEED_FINE_STEP,
            };
            settings.adjust_production_speed(level_idx, delta);
        }
        HeldStepper::LoadingSpeed(dir) => {
            settings.adjust_base_loading_speed(dir as f32 * TRANSFER_SPEED_STEP);
        }
        HeldStepper::UnloadingSpeed(dir) => {
            settings.adjust_base_unloading_speed(dir as f32 * TRANSFER_SPEED_STEP);
        }
        HeldStepper::TruckSpeed(dir) => {
            settings.adjust_truck_speed(dir as f32 * TRUCK_SPEED_STEP);
        }
        HeldStepper::GoalCircles { goal_idx, delta } => {
            settings.adjust_goal_circles(goal_idx, delta as f32);
        }
        HeldStepper::GoalSquares { goal_idx, delta } => {
            settings.adjust_goal_squares(goal_idx, delta as f32);
        }
    }
}

fn stepper_rect(layout: &PopupLayout, stepper: HeldStepper) -> Rect {
    match stepper {
        HeldStepper::ScrollSensitivity(dir) => {
            if dir < 0 {
                layout.minus_button
            } else {
                layout.plus_button
            }
        }
        HeldStepper::Storage { level_idx, delta } => {
            let row = layout.storage_levels[level_idx];
            match delta {
                d if d <= -5 => row.sub5_button,
                d if d < 0 => row.sub1_button,
                d if d >= 5 => row.add5_button,
                _ => row.add1_button,
            }
        }
        HeldStepper::Production {
            level_idx,
            step_hundredths,
        } => {
            let row = layout.production_levels[level_idx];
            match step_hundredths {
                s if s <= -50 => row.sub_half_button,
                s if s < 0 => row.sub_step_button,
                s if s >= 50 => row.add_half_button,
                _ => row.add_step_button,
            }
        }
        HeldStepper::LoadingSpeed(dir) => {
            if dir < 0 {
                layout.loading_minus_button
            } else {
                layout.loading_plus_button
            }
        }
        HeldStepper::UnloadingSpeed(dir) => {
            if dir < 0 {
                layout.unloading_minus_button
            } else {
                layout.unloading_plus_button
            }
        }
        HeldStepper::TruckSpeed(dir) => {
            if dir < 0 {
                layout.truck_minus_button
            } else {
                layout.truck_plus_button
            }
        }
        HeldStepper::GoalCircles { goal_idx, delta } => {
            let s = layout.goal_rows[goal_idx].circles;
            match delta {
                d if d <= -5 => s.sub5_button,
                d if d < 0 => s.sub1_button,
                d if d >= 5 => s.add5_button,
                _ => s.add1_button,
            }
        }
        HeldStepper::GoalSquares { goal_idx, delta } => {
            let s = layout.goal_rows[goal_idx].squares;
            match delta {
                d if d <= -5 => s.sub5_button,
                d if d < 0 => s.sub1_button,
                d if d >= 5 => s.add5_button,
                _ => s.add1_button,
            }
        }
    }
}

fn draw_card_box(card: Rect) {
    draw_rectangle(
        card.x,
        card.y,
        card.w,
        card.h,
        Color::new(0.08, 0.115, 0.168, 0.85),
    );
    draw_rectangle_lines(
        card.x,
        card.y,
        card.w,
        card.h,
        1.0,
        Color::new(0.20, 0.30, 0.42, 0.70),
    );
}

fn draw_value_badge(rect: Rect, text: &str, accent: Color, font_size: f32) {
    draw_rectangle(
        rect.x,
        rect.y,
        rect.w,
        rect.h,
        Color::new(accent.r * 0.22, accent.g * 0.24, accent.b * 0.30, 0.55),
    );
    draw_rectangle_lines(
        rect.x,
        rect.y,
        rect.w,
        rect.h,
        1.0,
        Color::new(accent.r, accent.g, accent.b, 0.65),
    );
    draw_centered_text(text, rect, font_size, accent);
}

fn draw_slider_widget(
    tr: Rect,
    hit: Rect,
    t: f32,
    default_t: f32,
    is_dragging: bool,
    mouse: Vec2,
    accent_color: Color,
) {
    let knob_x = tr.x + t * tr.w;
    let knob_y = tr.y + tr.h * 0.5;
    let slider_hovered = is_dragging || hit.contains(mouse);

    draw_rectangle(
        tr.x,
        tr.y,
        tr.w,
        tr.h,
        Color::new(0.14, 0.19, 0.27, 1.0),
    );
    draw_rectangle(
        tr.x,
        tr.y,
        (knob_x - tr.x).max(0.0),
        tr.h,
        accent_color,
    );
    draw_rectangle_lines(
        tr.x,
        tr.y,
        tr.w,
        tr.h,
        1.0,
        Color::new(0.26, 0.38, 0.52, 0.85),
    );

    let default_x = tr.x + default_t * tr.w;
    draw_line(
        default_x,
        tr.y - 4.0,
        default_x,
        tr.y + tr.h + 4.0,
        1.5,
        Color::new(0.84, 0.90, 0.98, 0.72),
    );

    let knob_r = if slider_hovered { 9.0 } else { 7.5 };
    draw_circle(
        knob_x,
        knob_y,
        knob_r + 1.5,
        Color::new(0.05, 0.08, 0.12, 0.95),
    );
    draw_circle(
        knob_x,
        knob_y,
        knob_r,
        if is_dragging {
            Color::new(0.88, 0.97, 1.0, 1.0)
        } else if slider_hovered {
            Color::new(0.95, 0.98, 1.0, 1.0)
        } else {
            Color::new(0.86, 0.93, 0.99, 1.0)
        },
    );
    draw_circle_lines(knob_x, knob_y, knob_r, 1.5, accent_color);
}

fn draw_text_button(
    rect: Rect,
    label: &str,
    enabled: bool,
    mouse: Vec2,
    accent_color: Color,
    muted_color: Color,
) {
    draw_text_button_sized(rect, label, 13.0, enabled, mouse, accent_color, muted_color);
}

fn draw_text_button_sized(
    rect: Rect,
    label: &str,
    font_size: f32,
    enabled: bool,
    mouse: Vec2,
    accent_color: Color,
    muted_color: Color,
) {
    let hovered = enabled && rect.contains(mouse);
    draw_rectangle(
        rect.x,
        rect.y,
        rect.w,
        rect.h,
        if !enabled {
            Color::new(0.07, 0.095, 0.14, 0.55)
        } else if hovered {
            Color::new(0.14, 0.22, 0.32, 0.95)
        } else {
            Color::new(0.10, 0.145, 0.21, 0.90)
        },
    );
    draw_rectangle_lines(
        rect.x,
        rect.y,
        rect.w,
        rect.h,
        1.0,
        if !enabled {
            Color::new(0.18, 0.24, 0.33, 0.45)
        } else if hovered {
            accent_color
        } else {
            Color::new(0.24, 0.34, 0.46, 0.80)
        },
    );
    draw_centered_text(
        label,
        rect,
        font_size,
        if !enabled {
            Color::new(0.42, 0.48, 0.58, 0.55)
        } else if hovered {
            Color::new(0.96, 0.99, 1.0, 1.0)
        } else {
            muted_color
        },
    );
}

/// Human-readable short key label for HUD & keybind UI badges.
pub const fn key_label(key: KeyCode) -> &'static str {
    match key {
        KeyCode::A => "A",
        KeyCode::B => "B",
        KeyCode::C => "C",
        KeyCode::D => "D",
        KeyCode::E => "E",
        KeyCode::F => "F",
        KeyCode::G => "G",
        KeyCode::H => "H",
        KeyCode::I => "I",
        KeyCode::J => "J",
        KeyCode::K => "K",
        KeyCode::L => "L",
        KeyCode::M => "M",
        KeyCode::N => "N",
        KeyCode::O => "O",
        KeyCode::P => "P",
        KeyCode::Q => "Q",
        KeyCode::R => "R",
        KeyCode::S => "S",
        KeyCode::T => "T",
        KeyCode::U => "U",
        KeyCode::V => "V",
        KeyCode::W => "W",
        KeyCode::X => "X",
        KeyCode::Y => "Y",
        KeyCode::Z => "Z",
        KeyCode::Key0 => "0",
        KeyCode::Key1 => "1",
        KeyCode::Key2 => "2",
        KeyCode::Key3 => "3",
        KeyCode::Key4 => "4",
        KeyCode::Key5 => "5",
        KeyCode::Key6 => "6",
        KeyCode::Key7 => "7",
        KeyCode::Key8 => "8",
        KeyCode::Key9 => "9",
        KeyCode::F1 => "F1",
        KeyCode::F2 => "F2",
        KeyCode::F3 => "F3",
        KeyCode::F4 => "F4",
        KeyCode::F5 => "F5",
        KeyCode::F6 => "F6",
        KeyCode::F7 => "F7",
        KeyCode::F8 => "F8",
        KeyCode::F9 => "F9",
        KeyCode::F10 => "F10",
        KeyCode::F11 => "F11",
        KeyCode::F12 => "F12",
        KeyCode::Tab => "Tab",
        KeyCode::Backslash => "\\",
        KeyCode::GraveAccent => "`",
        _ => "Key",
    }
}

const BINDABLE_KEYS: &[KeyCode] = &[
    KeyCode::A,
    KeyCode::B,
    KeyCode::C,
    KeyCode::D,
    KeyCode::E,
    KeyCode::F,
    KeyCode::G,
    KeyCode::H,
    KeyCode::I,
    KeyCode::J,
    KeyCode::K,
    KeyCode::L,
    KeyCode::M,
    KeyCode::N,
    KeyCode::O,
    KeyCode::P,
    KeyCode::Q,
    KeyCode::R,
    KeyCode::S,
    KeyCode::T,
    KeyCode::U,
    KeyCode::V,
    KeyCode::W,
    KeyCode::X,
    KeyCode::Y,
    KeyCode::Z,
    KeyCode::Key0,
    KeyCode::Key1,
    KeyCode::Key2,
    KeyCode::Key3,
    KeyCode::Key4,
    KeyCode::Key5,
    KeyCode::Key6,
    KeyCode::Key7,
    KeyCode::Key8,
    KeyCode::Key9,
    KeyCode::F1,
    KeyCode::F2,
    KeyCode::F3,
    KeyCode::F4,
    KeyCode::F5,
    KeyCode::F6,
    KeyCode::F7,
    KeyCode::F8,
    KeyCode::F9,
    KeyCode::F10,
    KeyCode::F11,
    KeyCode::F12,
    KeyCode::Tab,
    KeyCode::Backslash,
    KeyCode::GraveAccent,
];

fn detect_bindable_key_pressed() -> Option<KeyCode> {
    BINDABLE_KEYS.iter().copied().find(|&k| is_key_pressed(k))
}

/// Resolves a persisted key label (from [`key_label`]) back to a bindable [`KeyCode`].
pub fn key_from_label(label: &str) -> Option<KeyCode> {
    BINDABLE_KEYS
        .iter()
        .copied()
        .find(|&k| key_label(k) == label)
}

fn draw_step_button(
    rect: Rect,
    is_plus: bool,
    enabled: bool,
    mouse: Vec2,
    accent_color: Color,
    muted_color: Color,
) {
    let hovered = enabled && rect.contains(mouse);
    draw_rectangle(
        rect.x,
        rect.y,
        rect.w,
        rect.h,
        if !enabled {
            Color::new(0.07, 0.095, 0.14, 0.55)
        } else if hovered {
            Color::new(0.14, 0.22, 0.32, 0.95)
        } else {
            Color::new(0.10, 0.145, 0.21, 0.90)
        },
    );
    draw_rectangle_lines(
        rect.x,
        rect.y,
        rect.w,
        rect.h,
        1.0,
        if !enabled {
            Color::new(0.18, 0.24, 0.33, 0.45)
        } else if hovered {
            accent_color
        } else {
            Color::new(0.24, 0.34, 0.46, 0.80)
        },
    );

    let cx = rect.x + rect.w * 0.5;
    let cy = rect.y + rect.h * 0.5;
    let half = 4.5;
    let col = if !enabled {
        Color::new(0.42, 0.48, 0.58, 0.55)
    } else if hovered {
        Color::new(0.95, 0.98, 1.0, 1.0)
    } else {
        muted_color
    };
    draw_line(cx - half, cy, cx + half, cy, 2.0, col);
    if is_plus {
        draw_line(cx, cy - half, cx, cy + half, 2.0, col);
    }
}

fn draw_centered_text(text: &str, rect: Rect, font_size: f32, color: Color) {
    let dims = measure_text(text, None, font_size as u16, 1.0);
    let x = rect.x + (rect.w - dims.width) * 0.5;
    let baseline_y = rect.y + rect.h * 0.5 + dims.offset_y - dims.height * 0.5;
    draw_text(text, x, baseline_y, font_size, color);
}

fn compute_layout(sw: f32, sh: f32, cheats_scroll: f32) -> PopupLayout {
    let btn_w = HUD_BUTTON_WIDTH;
    let btn_h = 28.0;
    let hud_button = Rect::new(
        (sw - btn_w - 14.0).max(14.0),
        (sh - btn_h - 10.0).max(14.0),
        btn_w,
        btn_h,
    );

    let popup_w = 560.0f32.min((sw - 32.0).max(280.0));
    let popup_h = 576.0f32.min((sh - 24.0).max(300.0));
    let popup_x = (sw - popup_w) * 0.5;
    let popup_y = (sh - popup_h) * 0.5;
    let popup = Rect::new(popup_x, popup_y, popup_w, popup_h);

    let header_h = 44.0;
    let close_button = Rect::new(popup_x + popup_w - 38.0, popup_y + 8.0, 28.0, 28.0);
    let tab_bar = Rect::new(popup_x + 1.0, popup_y + header_h, popup_w - 2.0, 36.0);

    let footer_h = 50.0;
    let footer = Rect::new(
        popup_x + 1.0,
        popup_y + popup_h - footer_h,
        popup_w - 2.0,
        footer_h,
    );
    let content = Rect::new(
        popup_x + 20.0,
        tab_bar.y + tab_bar.h + 12.0,
        popup_w - 40.0,
        footer.y - (tab_bar.y + tab_bar.h) - 24.0,
    );

    let reset_button = Rect::new(footer.x + 19.0, footer.y + 9.0, 118.0, 32.0);
    let done_button = Rect::new(footer.x + footer.w - 121.0, footer.y + 9.0, 102.0, 32.0);
    let gap_start = reset_button.x + reset_button.w + 10.0;
    let gap_end = (done_button.x - 10.0).max(gap_start + 60.0);
    let menu_w = 114.0f32.min(gap_end - gap_start);
    let menu_x = gap_start + ((gap_end - gap_start) - menu_w) * 0.5;
    let menu_button = Rect::new(menu_x, footer.y + 9.0, menu_w, 32.0);

    // Controls tab slider row geometry inside content card
    let row_y = content.y + 68.0;
    let btn_size = 26.0;
    let minus_button = Rect::new(content.x + 16.0, row_y, btn_size, btn_size);
    let plus_button = Rect::new(content.x + content.w - 16.0 - btn_size, row_y, btn_size, btn_size);
    let track_x = minus_button.x + minus_button.w + 14.0;
    let track_w = (plus_button.x - 14.0 - track_x).max(40.0);
    let track_h = 6.0;
    let slider_track = Rect::new(
        track_x,
        row_y + (btn_size - track_h) * 0.5,
        track_w,
        track_h,
    );
    let slider_hit = Rect::new(track_x - 8.0, row_y - 4.0, track_w + 16.0, btn_size + 8.0);

    // Cheats tab scrollable viewport & right-side scrollbar
    let scrollbar_w = 8.0;
    let scrollbar_gap = 8.0;
    let cheats_viewport = Rect::new(
        content.x,
        content.y,
        (content.w - scrollbar_w - scrollbar_gap).max(200.0),
        content.h,
    );
    let card_gap = 8.0;
    let money_h = 100.0;
    let storage_h = 130.0;
    let production_h = 130.0;
    let speed_h = 172.0;
    let truck_h = 108.0;
    let goals_h = 218.0;
    let cheats_total_h = money_h
        + card_gap
        + storage_h
        + card_gap
        + production_h
        + card_gap
        + speed_h
        + card_gap
        + truck_h
        + card_gap
        + goals_h;
    let cheats_max_scroll = (cheats_total_h - cheats_viewport.h).max(0.0);
    let clamped_scroll = cheats_scroll.clamp(0.0, cheats_max_scroll);

    let scrollbar_track = Rect::new(
        content.x + content.w - scrollbar_w,
        content.y + 2.0,
        scrollbar_w,
        (content.h - 4.0).max(24.0),
    );
    let scrollbar_hit = Rect::new(
        scrollbar_track.x - 4.0,
        scrollbar_track.y,
        scrollbar_track.w + 8.0,
        scrollbar_track.h,
    );
    let visible_ratio = (cheats_viewport.h / cheats_total_h.max(1.0)).clamp(0.08, 1.0);
    let thumb_h = (scrollbar_track.h * visible_ratio).clamp(28.0, scrollbar_track.h);
    let scroll_t = if cheats_max_scroll > 0.0 {
        (clamped_scroll / cheats_max_scroll).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let thumb_y = scrollbar_track.y + scroll_t * (scrollbar_track.h - thumb_h);
    let scrollbar_thumb = Rect::new(scrollbar_track.x, thumb_y, scrollbar_track.w, thumb_h);

    let card_x = cheats_viewport.x;
    let card_w = cheats_viewport.w;
    let scroll_y0 = cheats_viewport.y - clamped_scroll;

    // Cheats tab Card 1: Give Money
    let money_card = Rect::new(card_x, scroll_y0, card_w, money_h);
    let cheat_row_y = money_card.y + 57.0;
    let cheat_btn_h = 32.0;
    let give_money_button = Rect::new(money_card.x + 16.0, cheat_row_y, 168.0, cheat_btn_h);
    let rebind_w = 104.0;
    let rebind_money_key_button = Rect::new(
        money_card.x + money_card.w - 16.0 - rebind_w,
        cheat_row_y,
        rebind_w,
        cheat_btn_h,
    );

    // Cheats tab Card 2: Farm Storage Capacity (Levels 1-4 in 2x2 grid)
    let storage_card = Rect::new(
        card_x,
        money_card.y + money_card.h + card_gap,
        card_w,
        storage_h,
    );
    let grid_y = storage_card.y + 50.0;
    let cell_gap_x = 10.0;
    let cell_gap_y = 6.0;
    let cell_w = (storage_card.w - 32.0 - cell_gap_x) * 0.5;
    let cell_h = 32.0;

    let mut storage_levels = [StorageLevelLayout {
        cell: Rect::default(),
        sub5_button: Rect::default(),
        sub1_button: Rect::default(),
        value_box: Rect::default(),
        add1_button: Rect::default(),
        add5_button: Rect::default(),
    }; 4];

    for (idx, slot) in storage_levels.iter_mut().enumerate() {
        let col = (idx % 2) as f32;
        let row = (idx / 2) as f32;
        let cell = Rect::new(
            storage_card.x + 16.0 + col * (cell_w + cell_gap_x),
            grid_y + row * (cell_h + cell_gap_y),
            cell_w,
            cell_h,
        );
        let btn_h = 22.0;
        let btn_y = cell.y + (cell.h - btn_h) * 0.5;
        let w5 = 26.0;
        let w1 = 22.0;
        let wv = 38.0;
        let gap = 4.0;
        let add5_x = cell.x + cell.w - 8.0 - w5;
        let add1_x = add5_x - gap - w1;
        let val_x = add1_x - gap - wv;
        let sub1_x = val_x - gap - w1;
        let sub5_x = sub1_x - gap - w5;
        *slot = StorageLevelLayout {
            cell,
            sub5_button: Rect::new(sub5_x, btn_y, w5, btn_h),
            sub1_button: Rect::new(sub1_x, btn_y, w1, btn_h),
            value_box: Rect::new(val_x, btn_y, wv, btn_h),
            add1_button: Rect::new(add1_x, btn_y, w1, btn_h),
            add5_button: Rect::new(add5_x, btn_y, w5, btn_h),
        };
    }

    // Cheats tab Card 3: Item Generation Speed (Levels 1-4 in 2x2 grid)
    let production_card = Rect::new(
        card_x,
        storage_card.y + storage_card.h + card_gap,
        card_w,
        production_h,
    );
    let prod_grid_y = production_card.y + 50.0;
    let mut production_levels = [ProductionLevelLayout {
        cell: Rect::default(),
        sub_half_button: Rect::default(),
        sub_step_button: Rect::default(),
        value_box: Rect::default(),
        add_step_button: Rect::default(),
        add_half_button: Rect::default(),
    }; 4];

    for (idx, slot) in production_levels.iter_mut().enumerate() {
        let col = (idx % 2) as f32;
        let row = (idx / 2) as f32;
        let cell = Rect::new(
            production_card.x + 16.0 + col * (cell_w + cell_gap_x),
            prod_grid_y + row * (cell_h + cell_gap_y),
            cell_w,
            cell_h,
        );
        let btn_h = 22.0;
        let btn_y = cell.y + (cell.h - btn_h) * 0.5;
        let w_half = 31.0;
        let w_step = 20.0;
        let wv = 44.0;
        let gap = 3.0;
        let add_half_x = cell.x + cell.w - 6.0 - w_half;
        let add_step_x = add_half_x - gap - w_step;
        let val_x = add_step_x - gap - wv;
        let sub_step_x = val_x - gap - w_step;
        let sub_half_x = sub_step_x - gap - w_half;
        *slot = ProductionLevelLayout {
            cell,
            sub_half_button: Rect::new(sub_half_x, btn_y, w_half, btn_h),
            sub_step_button: Rect::new(sub_step_x, btn_y, w_step, btn_h),
            value_box: Rect::new(val_x, btn_y, wv, btn_h),
            add_step_button: Rect::new(add_step_x, btn_y, w_step, btn_h),
            add_half_button: Rect::new(add_half_x, btn_y, w_half, btn_h),
        };
    }

    // Cheats tab Card 4: Bay Loading & Unloading Speed
    let speed_card = Rect::new(
        card_x,
        production_card.y + production_card.h + card_gap,
        card_w,
        speed_h,
    );
    let speed_btn_size = 24.0;
    let load_row_y = speed_card.y + 75.0;
    let loading_minus_button = Rect::new(speed_card.x + 16.0, load_row_y, speed_btn_size, speed_btn_size);
    let loading_plus_button = Rect::new(
        speed_card.x + speed_card.w - 16.0 - speed_btn_size,
        load_row_y,
        speed_btn_size,
        speed_btn_size,
    );
    let speed_track_x = loading_minus_button.x + loading_minus_button.w + 12.0;
    let speed_track_w = (loading_plus_button.x - 12.0 - speed_track_x).max(40.0);
    let speed_track_h = 6.0;
    let loading_slider_track = Rect::new(
        speed_track_x,
        load_row_y + (speed_btn_size - speed_track_h) * 0.5,
        speed_track_w,
        speed_track_h,
    );
    let loading_slider_hit = Rect::new(
        speed_track_x - 8.0,
        load_row_y - 4.0,
        speed_track_w + 16.0,
        speed_btn_size + 8.0,
    );

    let unload_row_y = speed_card.y + 135.0;
    let unloading_minus_button = Rect::new(
        speed_card.x + 16.0,
        unload_row_y,
        speed_btn_size,
        speed_btn_size,
    );
    let unloading_plus_button = Rect::new(
        speed_card.x + speed_card.w - 16.0 - speed_btn_size,
        unload_row_y,
        speed_btn_size,
        speed_btn_size,
    );
    let unloading_slider_track = Rect::new(
        speed_track_x,
        unload_row_y + (speed_btn_size - speed_track_h) * 0.5,
        speed_track_w,
        speed_track_h,
    );
    let unloading_slider_hit = Rect::new(
        speed_track_x - 8.0,
        unload_row_y - 4.0,
        speed_track_w + 16.0,
        speed_btn_size + 8.0,
    );

    // Cheats tab Card 5: Truck Travel Speed
    let truck_speed_card = Rect::new(
        card_x,
        speed_card.y + speed_card.h + card_gap,
        card_w,
        truck_h,
    );
    let truck_row_y = truck_speed_card.y + 74.0;
    let truck_minus_button = Rect::new(
        truck_speed_card.x + 16.0,
        truck_row_y,
        speed_btn_size,
        speed_btn_size,
    );
    let truck_plus_button = Rect::new(
        truck_speed_card.x + truck_speed_card.w - 16.0 - speed_btn_size,
        truck_row_y,
        speed_btn_size,
        speed_btn_size,
    );
    let truck_track_x = truck_minus_button.x + truck_minus_button.w + 12.0;
    let truck_track_w = (truck_plus_button.x - 12.0 - truck_track_x).max(40.0);
    let truck_slider_track = Rect::new(
        truck_track_x,
        truck_row_y + (speed_btn_size - speed_track_h) * 0.5,
        truck_track_w,
        speed_track_h,
    );
    let truck_slider_hit = Rect::new(
        truck_track_x - 8.0,
        truck_row_y - 4.0,
        truck_track_w + 16.0,
        speed_btn_size + 8.0,
    );

    // Cheats tab Card 6: Progression Goals (Goals 1-4)
    let goals_card = Rect::new(
        card_x,
        truck_speed_card.y + truck_speed_card.h + card_gap,
        card_w,
        goals_h,
    );
    let reset_goals_progress_button = Rect::new(
        goals_card.x + goals_card.w - 16.0 - 114.0,
        goals_card.y + 8.0,
        114.0,
        22.0,
    );
    let empty_stepper = GoalTargetStepperLayout {
        sub5_button: Rect::default(),
        sub1_button: Rect::default(),
        value_box: Rect::default(),
        add1_button: Rect::default(),
        add5_button: Rect::default(),
    };
    let mut goal_rows = [GoalRowLayout {
        row: Rect::default(),
        circles: empty_stepper,
        squares: empty_stepper,
    }; 4];

    let goals_row_y0 = goals_card.y + 52.0;
    let goals_row_w = (goals_card.w - 32.0).max(200.0);
    let goals_row_h = 34.0;
    let goals_row_gap = 6.0;
    let make_goal_stepper = |end_x: f32, row_y: f32| -> GoalTargetStepperLayout {
        let btn_h = 22.0;
        let btn_y = row_y + (goals_row_h - btn_h) * 0.5;
        let w5 = 24.0;
        let w1 = 20.0;
        let wv = 36.0;
        let gap = 3.0;
        let add5_x = end_x - w5;
        let add1_x = add5_x - gap - w1;
        let val_x = add1_x - gap - wv;
        let sub1_x = val_x - gap - w1;
        let sub5_x = sub1_x - gap - w5;
        GoalTargetStepperLayout {
            sub5_button: Rect::new(sub5_x, btn_y, w5, btn_h),
            sub1_button: Rect::new(sub1_x, btn_y, w1, btn_h),
            value_box: Rect::new(val_x, btn_y, wv, btn_h),
            add1_button: Rect::new(add1_x, btn_y, w1, btn_h),
            add5_button: Rect::new(add5_x, btn_y, w5, btn_h),
        }
    };

    for (idx, slot) in goal_rows.iter_mut().enumerate() {
        let ry = goals_row_y0 + idx as f32 * (goals_row_h + goals_row_gap);
        let row = Rect::new(goals_card.x + 16.0, ry, goals_row_w, goals_row_h);
        let right_x = row.x + 66.0;
        let right_w = (row.w - 74.0).max(120.0);
        let group_gap = 12.0;
        let group_w = (right_w - group_gap) * 0.5;
        let c_end = right_x + group_w;
        let s_end = row.x + row.w - 8.0;
        *slot = GoalRowLayout {
            row,
            circles: make_goal_stepper(c_end, ry),
            squares: make_goal_stepper(s_end, ry),
        };
    }

    PopupLayout {
        hud_button,
        popup,
        close_button,
        tab_bar,
        content,
        footer,
        reset_button,
        menu_button,
        done_button,
        minus_button,
        plus_button,
        slider_track,
        slider_hit,
        cheats_viewport,
        cheats_max_scroll,
        scrollbar_track,
        scrollbar_hit,
        scrollbar_thumb,
        money_card,
        give_money_button,
        rebind_money_key_button,
        storage_card,
        storage_levels,
        production_card,
        production_levels,
        speed_card,
        loading_minus_button,
        loading_plus_button,
        loading_slider_track,
        loading_slider_hit,
        unloading_minus_button,
        unloading_plus_button,
        unloading_slider_track,
        unloading_slider_hit,
        truck_speed_card,
        truck_minus_button,
        truck_plus_button,
        truck_slider_track,
        truck_slider_hit,
        goals_card,
        reset_goals_progress_button,
        goal_rows,
    }
}

fn tab_rects(tab_bar: Rect) -> Vec<(SettingsTab, Rect)> {
    let mut result = Vec::with_capacity(SettingsTab::ALL.len());
    let mut x = tab_bar.x + 19.0;
    let y = tab_bar.y + 5.0;
    let h = tab_bar.h - 5.0;
    for &tab in SettingsTab::ALL {
        let label = tab.label();
        let text_w = label.len() as f32 * 9.0;
        let w = (text_w + 34.0).max(108.0);
        result.push((tab, Rect::new(x, y, w, h)));
        x += w + 8.0;
    }
    result
}

#[inline]
pub fn range_to_slider_t(value: f32, min_val: f32, max_val: f32) -> f32 {
    let span = (max_val - min_val).max(1e-4);
    ((value - min_val) / span).clamp(0.0, 1.0)
}

#[inline]
pub fn slider_x_to_range(mouse_x: f32, track: Rect, min_val: f32, max_val: f32) -> f32 {
    let t = ((mouse_x - track.x) / track.w.max(1.0)).clamp(0.0, 1.0);
    let raw = min_val + t * (max_val - min_val);
    let snapped = (raw * 20.0).round() / 20.0;
    snapped.clamp(min_val, max_val)
}

#[inline]
pub fn value_to_slider_t(value: f32) -> f32 {
    range_to_slider_t(value, MIN_SCROLL_SENSITIVITY, MAX_SCROLL_SENSITIVITY)
}

#[inline]
pub fn slider_x_to_value(mouse_x: f32, track: Rect) -> f32 {
    slider_x_to_range(mouse_x, track, MIN_SCROLL_SENSITIVITY, MAX_SCROLL_SENSITIVITY)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn game_settings_clamps_and_resets_scroll_sensitivity() {
        let mut settings = GameSettings::default();
        assert!((settings.scroll_sensitivity - 1.0).abs() < 1e-6);
        assert!(settings.is_controls_default());

        settings.set_scroll_sensitivity(0.01);
        assert!((settings.scroll_sensitivity - MIN_SCROLL_SENSITIVITY).abs() < 1e-6);
        assert!(!settings.is_controls_default());

        settings.set_scroll_sensitivity(10.0);
        assert!((settings.scroll_sensitivity - MAX_SCROLL_SENSITIVITY).abs() < 1e-6);

        settings.set_scroll_sensitivity(1.0);
        settings.adjust_scroll_sensitivity(-0.10);
        assert!((settings.scroll_sensitivity - 0.90).abs() < 1e-5);

        settings.reset_controls();
        assert!((settings.scroll_sensitivity - DEFAULT_SCROLL_SENSITIVITY).abs() < 1e-6);
        assert!(settings.is_controls_default());
    }

    #[test]
    fn game_settings_defaults_cheats_and_clamps_storage_and_speeds() {
        let mut settings = GameSettings::default();
        assert_eq!(settings.cheat_money_key, KeyCode::M);
        assert_eq!(key_label(settings.cheat_money_key), "M");
        assert_eq!(settings.storage_capacities, [4, 8, 12, 16]);
        assert_eq!(settings.production_speeds, DEFAULT_PRODUCTION_SPEEDS);
        assert_eq!(settings.goals, DEFAULT_PROGRESSION_GOALS);
        assert!((settings.base_loading_speed - 1.10).abs() < 1e-6);
        assert!((settings.base_unloading_speed - 1.25).abs() < 1e-6);
        assert!(settings.is_cheats_default());

        settings.set_cheat_money_key(KeyCode::G);
        assert_eq!(settings.cheat_money_key, KeyCode::G);
        assert!(!settings.is_cheats_default());

        settings.adjust_storage_capacity(0, -10);
        assert_eq!(settings.storage_capacities[0], MIN_STORAGE_CAPACITY);
        settings.adjust_storage_capacity(3, 500);
        assert_eq!(settings.storage_capacities[3], MAX_STORAGE_CAPACITY);
        settings.set_storage_capacity(1, 20);
        assert_eq!(settings.storage_capacities[1], 20);

        settings.adjust_production_speed(0, -5.0);
        assert!((settings.production_speeds[0] - MIN_PRODUCTION_SPEED).abs() < 1e-6);
        settings.adjust_production_speed(3, 50.0);
        assert!((settings.production_speeds[3] - MAX_PRODUCTION_SPEED).abs() < 1e-6);
        settings.set_production_speed(1, 3.00);
        settings.adjust_production_speed(1, -0.05);
        assert!((settings.production_speeds[1] - 2.95).abs() < 1e-5);
        settings.adjust_production_speed(1, 0.50);
        assert!((settings.production_speeds[1] - 3.45).abs() < 1e-5);

        settings.adjust_goal_circles(0, -10.0);
        assert!((settings.goals[0].circles_per_minute - MIN_GOAL_RATE).abs() < 1e-6);
        settings.adjust_goal_circles(0, 5.0);
        assert!((settings.goals[0].circles_per_minute - 5.0).abs() < 1e-6);
        settings.adjust_goal_squares(2, 500.0);
        assert!((settings.goals[2].squares_per_minute - MAX_GOAL_RATE).abs() < 1e-6);
        settings.set_goal_squares(1, 4.5);
        assert!((settings.goals[1].squares_per_minute - 4.5).abs() < 1e-6);

        settings.set_base_loading_speed(0.01);
        assert!((settings.base_loading_speed - MIN_TRANSFER_SPEED).abs() < 1e-6);
        settings.set_base_unloading_speed(20.0);
        assert!((settings.base_unloading_speed - MAX_TRANSFER_SPEED).abs() < 1e-6);

        assert!((settings.truck_speed - DEFAULT_TRUCK_SPEED).abs() < 1e-6);
        settings.set_truck_speed(0.2);
        assert!((settings.truck_speed - MIN_TRUCK_SPEED).abs() < 1e-6);
        settings.set_truck_speed(99.0);
        assert!((settings.truck_speed - MAX_TRUCK_SPEED).abs() < 1e-6);
        settings.set_truck_speed(15.0);
        settings.adjust_truck_speed(-0.5);
        assert!((settings.truck_speed - 14.5).abs() < 1e-5);
        assert!(!settings.is_cheats_default());

        settings.reset_cheats();
        assert_eq!(settings.cheat_money_key, KeyCode::M);
        assert_eq!(settings.storage_capacities, [4, 8, 12, 16]);
        assert_eq!(settings.production_speeds, DEFAULT_PRODUCTION_SPEEDS);
        assert_eq!(settings.goals, DEFAULT_PROGRESSION_GOALS);
        assert!((settings.base_loading_speed - 1.10).abs() < 1e-6);
        assert!((settings.base_unloading_speed - 1.25).abs() < 1e-6);
        assert!((settings.truck_speed - DEFAULT_TRUCK_SPEED).abs() < 1e-6);
        assert!(settings.is_cheats_default());
    }

    #[test]
    fn settings_menu_tracks_open_dismiss_and_tabs() {
        let mut menu = SettingsMenu::new();
        assert!(!menu.is_open);
        assert_eq!(menu.active_tab, SettingsTab::Controls);
        assert_eq!(
            SettingsTab::ALL,
            &[SettingsTab::Controls, SettingsTab::Cheats]
        );
        assert_eq!(SettingsTab::Controls.label(), "Controls");
        assert_eq!(SettingsTab::Cheats.label(), "Cheats");

        menu.open();
        assert!(menu.is_open);

        menu.select_tab(SettingsTab::Cheats);
        assert_eq!(menu.active_tab, SettingsTab::Cheats);
        menu.select_tab(SettingsTab::Controls);
        assert_eq!(menu.active_tab, SettingsTab::Controls);

        menu.dismiss();
        assert!(!menu.is_open);

        menu.toggle();
        assert!(menu.is_open);
        menu.toggle();
        assert!(!menu.is_open);
    }

    #[test]
    fn slider_and_cheats_layout_fit_cleanly_inside_popup() {
        let layout = compute_layout(1280.0, 800.0, 0.0);
        let track = layout.slider_track;

        assert!((slider_x_to_value(track.x - 50.0, track) - MIN_SCROLL_SENSITIVITY).abs() < 1e-5);
        assert!(
            (slider_x_to_value(track.x + track.w + 50.0, track) - MAX_SCROLL_SENSITIVITY).abs()
                < 1e-5
        );

        let default_x = track.x + value_to_slider_t(DEFAULT_SCROLL_SENSITIVITY) * track.w;
        assert!((slider_x_to_value(default_x, track) - DEFAULT_SCROLL_SENSITIVITY).abs() < 1e-5);

        let load_default_x = layout.loading_slider_track.x
            + range_to_slider_t(
                DEFAULT_BASE_LOADING_SPEED,
                MIN_TRANSFER_SPEED,
                MAX_TRANSFER_SPEED,
            ) * layout.loading_slider_track.w;
        assert!(
            (slider_x_to_range(
                load_default_x,
                layout.loading_slider_track,
                MIN_TRANSFER_SPEED,
                MAX_TRANSFER_SPEED,
            ) - DEFAULT_BASE_LOADING_SPEED)
                .abs()
                < 1e-5
        );

        let tabs = tab_rects(layout.tab_bar);
        assert_eq!(tabs.len(), 2);
        assert_eq!(tabs[0].0, SettingsTab::Controls);
        assert_eq!(tabs[1].0, SettingsTab::Cheats);
        assert!(layout.popup.contains(tabs[0].1.point()));
        assert!(layout.popup.contains(tabs[1].1.point()));

        // Verify Give Money, 4 Storage Level cells, and 4 Production Level cells fit cleanly at scroll=0.
        assert!(layout.cheats_max_scroll > 0.0);
        assert!(layout.content.contains(layout.scrollbar_track.point()));
        assert!(layout.scrollbar_track.contains(layout.scrollbar_thumb.point()));
        assert!(layout
            .cheats_viewport
            .contains(layout.give_money_button.point()));
        assert!(layout
            .cheats_viewport
            .contains(layout.rebind_money_key_button.point()));
        assert!(
            layout.give_money_button.x + layout.give_money_button.w
                < layout.rebind_money_key_button.x - 60.0
        );

        for row in &layout.storage_levels {
            assert!(layout.storage_card.contains(row.cell.point()));
            assert!(row.cell.contains(row.sub5_button.point()));
            assert!(row.cell.contains(row.add5_button.point()));
            assert!(row.sub5_button.x + row.sub5_button.w < row.sub1_button.x);
            assert!(row.sub1_button.x + row.sub1_button.w < row.value_box.x);
            assert!(row.value_box.x + row.value_box.w < row.add1_button.x);
            assert!(row.add1_button.x + row.add1_button.w < row.add5_button.x);
        }

        assert!(
            layout.production_card.y + layout.production_card.h
                <= layout.cheats_viewport.y + layout.cheats_viewport.h + 0.5
        );
        for row in &layout.production_levels {
            assert!(layout.production_card.contains(row.cell.point()));
            assert!(row.sub_half_button.x > row.cell.x + 58.0);
            assert!(row.cell.contains(row.sub_half_button.point()));
            assert!(row.cell.contains(row.add_half_button.point()));
            assert!(row.sub_half_button.x + row.sub_half_button.w < row.sub_step_button.x);
            assert!(row.sub_step_button.x + row.sub_step_button.w < row.value_box.x);
            assert!(row.value_box.x + row.value_box.w < row.add_step_button.x);
            assert!(row.add_step_button.x + row.add_step_button.w < row.add_half_button.x);
        }

        // Scrolling partway reveals Bay Loading & Unloading Speed and Truck Travel Speed cleanly inside the viewport.
        let speed_scroll = compute_layout(
            1280.0,
            800.0,
            (layout.speed_card.y - layout.cheats_viewport.y).clamp(0.0, layout.cheats_max_scroll),
        );
        assert!(speed_scroll.speed_card.y >= speed_scroll.cheats_viewport.y - 0.5);
        assert!(
            speed_scroll.speed_card.y + speed_scroll.speed_card.h
                <= speed_scroll.cheats_viewport.y + speed_scroll.cheats_viewport.h + 0.5
        );
        assert!(speed_scroll
            .speed_card
            .contains(speed_scroll.loading_minus_button.point()));
        assert!(speed_scroll
            .speed_card
            .contains(speed_scroll.loading_plus_button.point()));
        assert!(speed_scroll
            .speed_card
            .contains(speed_scroll.unloading_minus_button.point()));
        assert!(speed_scroll
            .speed_card
            .contains(speed_scroll.unloading_plus_button.point()));

        let truck_scroll = compute_layout(
            1280.0,
            800.0,
            (layout.truck_speed_card.y - layout.cheats_viewport.y)
                .clamp(0.0, layout.cheats_max_scroll),
        );
        assert!(truck_scroll.truck_speed_card.y >= truck_scroll.cheats_viewport.y - 0.5);
        assert!(
            truck_scroll.truck_speed_card.y + truck_scroll.truck_speed_card.h
                <= truck_scroll.cheats_viewport.y + truck_scroll.cheats_viewport.h + 0.5
        );
        assert!(truck_scroll
            .truck_speed_card
            .contains(truck_scroll.truck_minus_button.point()));
        assert!(truck_scroll
            .truck_speed_card
            .contains(truck_scroll.truck_plus_button.point()));

        // Scrolling to max reveals Progression Goals (Goals 1-4) cleanly inside the viewport.
        let scrolled = compute_layout(1280.0, 800.0, layout.cheats_max_scroll);
        assert!(scrolled.goals_card.y >= scrolled.cheats_viewport.y - 0.5);
        assert!(
            scrolled.goals_card.y + scrolled.goals_card.h
                <= scrolled.cheats_viewport.y + scrolled.cheats_viewport.h + 0.5
        );
        assert!(scrolled
            .goals_card
            .contains(scrolled.reset_goals_progress_button.point()));
        for row in &scrolled.goal_rows {
            assert!(scrolled.goals_card.contains(row.row.point()));
            assert!(row.row.contains(row.circles.sub5_button.point()));
            assert!(row.row.contains(row.circles.add5_button.point()));
            assert!(row.row.contains(row.squares.sub5_button.point()));
            assert!(row.row.contains(row.squares.add5_button.point()));
            assert!(
                row.circles.add5_button.x + row.circles.add5_button.w
                    < row.squares.sub5_button.x - 24.0
            );
        }
        assert!(
            scrolled.scrollbar_thumb.y + scrolled.scrollbar_thumb.h
                <= scrolled.scrollbar_track.y + scrolled.scrollbar_track.h + 0.5
        );
    }
}
