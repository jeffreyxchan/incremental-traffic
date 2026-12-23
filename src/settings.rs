//! Settings menu popup state, multi-tab layout, and interactive Controls & Cheats UI.

use macroquad::prelude::*;

/// Minimum configurable mouse scroll zoom sensitivity multiplier.
pub const MIN_SCROLL_SENSITIVITY: f32 = 0.10;
/// Maximum configurable mouse scroll zoom sensitivity multiplier.
pub const MAX_SCROLL_SENSITIVITY: f32 = 3.00;
/// Default mouse scroll zoom sensitivity multiplier.
pub const DEFAULT_SCROLL_SENSITIVITY: f32 = 1.00;
/// Step delta applied by the `-` / `+` fine-adjustment buttons.
const SENSITIVITY_STEP: f32 = 0.10;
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
}

impl Default for GameSettings {
    fn default() -> Self {
        Self {
            scroll_sensitivity: DEFAULT_SCROLL_SENSITIVITY,
            cheat_money_key: DEFAULT_CHEAT_MONEY_KEY,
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

    pub fn reset_cheats(&mut self) {
        self.cheat_money_key = DEFAULT_CHEAT_MONEY_KEY;
    }

    #[inline]
    pub fn is_cheats_default(&self) -> bool {
        self.cheat_money_key == DEFAULT_CHEAT_MONEY_KEY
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
    done_button: Rect,
    minus_button: Rect,
    plus_button: Rect,
    slider_track: Rect,
    slider_hit: Rect,
    give_money_button: Rect,
    rebind_money_key_button: Rect,
}

/// Interactive tabbed settings popup controller.
#[derive(Clone, Debug)]
pub struct SettingsMenu {
    pub is_open: bool,
    pub active_tab: SettingsTab,
    dragging_slider: bool,
    listening_for_money_key: bool,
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
            dragging_slider: false,
            listening_for_money_key: false,
        }
    }

    pub fn open(&mut self) {
        self.is_open = true;
        self.dragging_slider = false;
        self.listening_for_money_key = false;
    }

    pub fn dismiss(&mut self) {
        self.is_open = false;
        self.dragging_slider = false;
        self.listening_for_money_key = false;
    }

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
            self.dragging_slider = false;
            self.listening_for_money_key = false;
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
    pub fn update(&mut self, settings: &mut GameSettings) -> SettingsFrameOutcome {
        let sw = screen_width();
        let sh = screen_height();
        let layout = compute_layout(sw, sh);
        let mouse = Vec2::from(mouse_position());
        let left_pressed = is_mouse_button_pressed(MouseButton::Left);
        let left_down = is_mouse_button_down(MouseButton::Left);
        let was_open = self.is_open;
        let mut just_opened = false;
        let mut cheat_money_grant = 0u64;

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
            };
        }

        // Esc toggles the popup open or closed from anywhere.
        if is_key_pressed(KeyCode::Escape) {
            self.toggle();
            just_opened = !was_open && self.is_open;
            return SettingsFrameOutcome {
                is_open: self.is_open,
                just_opened,
                consumes_world_input: was_open || self.is_open,
                cheat_money_grant: 0,
            };
        }

        // Trigger Give Money hotkey anytime (default `M`).
        if is_key_pressed(settings.cheat_money_key) {
            cheat_money_grant = cheat_money_grant.saturating_add(CHEAT_MONEY_GRANT);
        }

        // Handle HUD Settings button click when popup is closed.
        if !self.is_open {
            if left_pressed && layout.hud_button.contains(mouse) {
                self.open();
                just_opened = true;
            }
            return SettingsFrameOutcome {
                is_open: self.is_open,
                just_opened,
                consumes_world_input: self.is_open,
                cheat_money_grant,
            };
        }

        // Popup is currently open: handle slider drag release first.
        if !left_down {
            self.dragging_slider = false;
        }

        if self.dragging_slider && left_down {
            let value = slider_x_to_value(mouse.x, layout.slider_track);
            settings.set_scroll_sensitivity(value);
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
                        settings.adjust_scroll_sensitivity(-SENSITIVITY_STEP);
                    } else if layout.plus_button.contains(mouse) {
                        settings.adjust_scroll_sensitivity(SENSITIVITY_STEP);
                    } else if layout.slider_hit.contains(mouse) {
                        self.dragging_slider = true;
                        let value = slider_x_to_value(mouse.x, layout.slider_track);
                        settings.set_scroll_sensitivity(value);
                    }
                }
                SettingsTab::Cheats => {
                    if layout.give_money_button.contains(mouse) {
                        cheat_money_grant = cheat_money_grant.saturating_add(CHEAT_MONEY_GRANT);
                    } else if layout.rebind_money_key_button.contains(mouse) {
                        self.listening_for_money_key = true;
                    }
                }
            }
        }

        SettingsFrameOutcome {
            is_open: self.is_open,
            just_opened: false,
            consumes_world_input: true,
            cheat_money_grant,
        }
    }

    /// Draws the HUD Settings button (always visible) and the modal popup rectangle when open.
    pub fn draw(&self, settings: &GameSettings, current_credits: u64) {
        let sw = screen_width();
        let sh = screen_height();
        let layout = compute_layout(sw, sh);
        let mouse = Vec2::from(mouse_position());

        self.draw_hud_button(layout.hud_button, mouse);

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
        let header_h = 46.0;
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
        draw_text("SETTINGS", p.x + 20.0, p.y + 30.0, 21.0, title_color);

        // Small amber PAUSED badge next to SETTINGS title.
        let badge_rect = Rect::new(p.x + 126.0, p.y + 12.0, 72.0, 22.0);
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
            "Settings [Esc]",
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

        draw_text(
            "Mouse Scroll Sensitivity",
            card.x + 16.0,
            card.y + 28.0,
            18.0,
            title_color,
        );

        let value_text = format!("{:.2}x", settings.scroll_sensitivity);
        let value_badge = Rect::new(card.x + card.w - 82.0, card.y + 11.0, 66.0, 24.0);
        draw_rectangle(
            value_badge.x,
            value_badge.y,
            value_badge.w,
            value_badge.h,
            Color::new(0.11, 0.24, 0.36, 0.85),
        );
        draw_rectangle_lines(
            value_badge.x,
            value_badge.y,
            value_badge.w,
            value_badge.h,
            1.0,
            Color::new(0.36, 0.78, 0.98, 0.65),
        );
        draw_centered_text(&value_text, value_badge, 15.0, accent_color);

        draw_text(
            "Adjusts zoom speed for mouse wheel and trackpad scrolling.",
            card.x + 16.0,
            card.y + 50.0,
            14.0,
            muted_color,
        );

        draw_step_button(layout.minus_button, false, mouse, accent_color, muted_color);
        draw_step_button(layout.plus_button, true, mouse, accent_color, muted_color);

        let tr = layout.slider_track;
        let t = value_to_slider_t(settings.scroll_sensitivity);
        let knob_x = tr.x + t * tr.w;
        let knob_y = tr.y + tr.h * 0.5;
        let slider_hovered = self.dragging_slider || layout.slider_hit.contains(mouse);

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

        let default_t = value_to_slider_t(DEFAULT_SCROLL_SENSITIVITY);
        let default_x = tr.x + default_t * tr.w;
        draw_line(
            default_x,
            tr.y - 4.0,
            default_x,
            tr.y + tr.h + 4.0,
            1.5,
            Color::new(0.72, 0.79, 0.88, 0.65),
        );

        let knob_r = if slider_hovered { 9.5 } else { 8.0 };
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
            if self.dragging_slider {
                Color::new(0.72, 0.93, 1.0, 1.0)
            } else if slider_hovered {
                Color::new(0.95, 0.98, 1.0, 1.0)
            } else {
                Color::new(0.86, 0.93, 0.99, 1.0)
            },
        );
        draw_circle_lines(knob_x, knob_y, knob_r, 1.5, accent_color);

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
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_cheats_tab(
        &self,
        layout: PopupLayout,
        settings: &GameSettings,
        current_credits: u64,
        mouse: Vec2,
        title_color: Color,
        accent_color: Color,
        muted_color: Color,
    ) {
        let c = layout.content;
        let emerald = Color::new(0.30, 0.96, 0.58, 1.0);
        let amber = Color::new(0.98, 0.76, 0.24, 1.0);

        let card = Rect::new(c.x, c.y, c.w, 126.0);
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

        draw_text("Give Money", card.x + 16.0, card.y + 28.0, 18.0, title_color);

        // Live Funds pill on top right of card.
        let funds_str = format!("Funds: ${}", current_credits);
        let funds_dims = measure_text(&funds_str, None, 15, 1.0);
        let badge_w = (funds_dims.width + 20.0).max(96.0);
        let funds_badge = Rect::new(card.x + card.w - badge_w - 16.0, card.y + 11.0, badge_w, 24.0);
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
            &format!(
                "Grants +${} immediately. Works anytime via hotkey [{}].",
                CHEAT_MONEY_GRANT,
                key_label(settings.cheat_money_key)
            ),
            card.x + 16.0,
            card.y + 50.0,
            14.0,
            muted_color,
        );

        // Give Money action button.
        let gm = layout.give_money_button;
        let gm_hovered = gm.contains(mouse);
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
            16.0,
            emerald,
        );

        // Keybind selector on right of action row.
        let rb = layout.rebind_money_key_button;
        let rb_hovered = rb.contains(mouse);
        draw_text(
            "Hotkey:",
            rb.x - 58.0,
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
    }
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

fn draw_step_button(
    rect: Rect,
    is_plus: bool,
    mouse: Vec2,
    accent_color: Color,
    muted_color: Color,
) {
    let hovered = rect.contains(mouse);
    draw_rectangle(
        rect.x,
        rect.y,
        rect.w,
        rect.h,
        if hovered {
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
        if hovered {
            accent_color
        } else {
            Color::new(0.24, 0.34, 0.46, 0.80)
        },
    );

    let cx = rect.x + rect.w * 0.5;
    let cy = rect.y + rect.h * 0.5;
    let half = 5.0;
    let col = if hovered {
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

fn compute_layout(sw: f32, sh: f32) -> PopupLayout {
    let btn_w = HUD_BUTTON_WIDTH;
    let btn_h = 28.0;
    let hud_button = Rect::new(
        (sw - btn_w - 14.0).max(14.0),
        (sh - btn_h - 10.0).max(14.0),
        btn_w,
        btn_h,
    );

    let popup_w = 540.0f32.min((sw - 32.0).max(280.0));
    let popup_h = 304.0f32.min((sh - 32.0).max(250.0));
    let popup_x = (sw - popup_w) * 0.5;
    let popup_y = (sh - popup_h) * 0.5;
    let popup = Rect::new(popup_x, popup_y, popup_w, popup_h);

    let header_h = 46.0;
    let close_button = Rect::new(popup_x + popup_w - 38.0, popup_y + 9.0, 28.0, 28.0);
    let tab_bar = Rect::new(popup_x + 1.0, popup_y + header_h, popup_w - 2.0, 38.0);

    let footer_h = 54.0;
    let footer = Rect::new(
        popup_x + 1.0,
        popup_y + popup_h - footer_h,
        popup_w - 2.0,
        footer_h,
    );
    let content = Rect::new(
        popup_x + 20.0,
        tab_bar.y + tab_bar.h + 16.0,
        popup_w - 40.0,
        footer.y - (tab_bar.y + tab_bar.h) - 28.0,
    );

    let reset_button = Rect::new(footer.x + 19.0, footer.y + 11.0, 118.0, 32.0);
    let done_button = Rect::new(footer.x + footer.w - 121.0, footer.y + 11.0, 102.0, 32.0);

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

    // Cheats tab action row geometry inside content card
    let cheat_row_y = content.y + 72.0;
    let cheat_btn_h = 34.0;
    let give_money_button = Rect::new(content.x + 16.0, cheat_row_y, 168.0, cheat_btn_h);
    let rebind_w = 104.0;
    let rebind_money_key_button = Rect::new(
        content.x + content.w - 16.0 - rebind_w,
        cheat_row_y,
        rebind_w,
        cheat_btn_h,
    );

    PopupLayout {
        hud_button,
        popup,
        close_button,
        tab_bar,
        content,
        footer,
        reset_button,
        done_button,
        minus_button,
        plus_button,
        slider_track,
        slider_hit,
        give_money_button,
        rebind_money_key_button,
    }
}

fn tab_rects(tab_bar: Rect) -> Vec<(SettingsTab, Rect)> {
    let mut result = Vec::with_capacity(SettingsTab::ALL.len());
    let mut x = tab_bar.x + 19.0;
    let y = tab_bar.y + 6.0;
    let h = tab_bar.h - 6.0;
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
pub fn value_to_slider_t(value: f32) -> f32 {
    let span = MAX_SCROLL_SENSITIVITY - MIN_SCROLL_SENSITIVITY;
    ((value - MIN_SCROLL_SENSITIVITY) / span).clamp(0.0, 1.0)
}

#[inline]
pub fn slider_x_to_value(mouse_x: f32, track: Rect) -> f32 {
    let t = ((mouse_x - track.x) / track.w.max(1.0)).clamp(0.0, 1.0);
    let raw = MIN_SCROLL_SENSITIVITY + t * (MAX_SCROLL_SENSITIVITY - MIN_SCROLL_SENSITIVITY);
    let snapped = (raw * 20.0).round() / 20.0;
    snapped.clamp(MIN_SCROLL_SENSITIVITY, MAX_SCROLL_SENSITIVITY)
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
    fn game_settings_defaults_cheat_money_key_to_m_and_resets() {
        let mut settings = GameSettings::default();
        assert_eq!(settings.cheat_money_key, KeyCode::M);
        assert_eq!(key_label(settings.cheat_money_key), "M");
        assert!(settings.is_cheats_default());

        settings.set_cheat_money_key(KeyCode::G);
        assert_eq!(settings.cheat_money_key, KeyCode::G);
        assert!(!settings.is_cheats_default());

        settings.reset_cheats();
        assert_eq!(settings.cheat_money_key, KeyCode::M);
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
        let layout = compute_layout(1280.0, 800.0);
        let track = layout.slider_track;

        assert!((slider_x_to_value(track.x - 50.0, track) - MIN_SCROLL_SENSITIVITY).abs() < 1e-5);
        assert!(
            (slider_x_to_value(track.x + track.w + 50.0, track) - MAX_SCROLL_SENSITIVITY).abs()
                < 1e-5
        );

        let default_x = track.x + value_to_slider_t(DEFAULT_SCROLL_SENSITIVITY) * track.w;
        assert!((slider_x_to_value(default_x, track) - DEFAULT_SCROLL_SENSITIVITY).abs() < 1e-5);

        let tabs = tab_rects(layout.tab_bar);
        assert_eq!(tabs.len(), 2);
        assert_eq!(tabs[0].0, SettingsTab::Controls);
        assert_eq!(tabs[1].0, SettingsTab::Cheats);
        assert!(layout.popup.contains(tabs[0].1.point()));
        assert!(layout.popup.contains(tabs[1].1.point()));

        // Verify Give Money button and Hotkey rebind button sit cleanly inside content with no overlap.
        assert!(layout.content.contains(layout.give_money_button.point()));
        assert!(layout
            .content
            .contains(layout.rebind_money_key_button.point()));
        assert!(
            layout.give_money_button.x + layout.give_money_button.w
                < layout.rebind_money_key_button.x - 60.0
        );
    }
}
