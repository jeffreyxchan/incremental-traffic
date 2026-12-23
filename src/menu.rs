//! Front Page title screen and New Game configuration screen (with seeded map preview).

use macroquad::miniquad;
use macroquad::prelude::*;

use crate::logistics::{CommodityKind, FacilityKind, LogisticsWorld, STARTING_CREDITS};
use crate::road_graph::{DeterministicRng, RoadGraph, TrafficRule};
use crate::save::SaveSummary;

pub const DEFAULT_SEED: &str = "harbor-7";
pub const MAX_SEED_CHARS: usize = 32;

const SEED_ADJECTIVES: &[&str] = &[
    "harbor", "cedar", "meadow", "canyon", "river", "summit", "bridge", "delta", "valley",
    "cobalt", "amber", "metro", "willow", "clover", "beacon", "timber", "aurora", "granite",
];

/// Top-level application screen state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppScreen {
    FrontPage,
    NewGame,
    InGame,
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

#[derive(Default)]
struct ShortcutSubscriber {
    subscriber_id: Option<usize>,
    ctrl_a: bool,
    ctrl_v: bool,
    any_ctrl_chord: bool,
}

impl ShortcutSubscriber {
    fn poll(&mut self) {
        let id = *self
            .subscriber_id
            .get_or_insert_with(macroquad::input::utils::register_input_subscriber);
        self.ctrl_a = false;
        self.ctrl_v = false;
        self.any_ctrl_chord = false;
        macroquad::input::utils::repeat_all_miniquad_input(self, id);
    }
}

impl miniquad::EventHandler for ShortcutSubscriber {
    fn update(&mut self) {}
    fn draw(&mut self) {}

    fn key_down_event(
        &mut self,
        keycode: miniquad::KeyCode,
        keymods: miniquad::KeyMods,
        _repeat: bool,
    ) {
        if keymods.ctrl || keymods.logo {
            self.any_ctrl_chord = true;
            match keycode {
                miniquad::KeyCode::A => self.ctrl_a = true,
                miniquad::KeyCode::V => self.ctrl_v = true,
                _ => {}
            }
        }
    }
}

/// Reusable single-line text input box for entering map seeds.
pub struct SeedInputBox {
    pub text: String,
    pub cursor: usize,
    pub focused: bool,
    pub select_all: bool,
    blink_timer: f32,
    last_click_elapsed: f32,
    backspace_repeat: KeyRepeatState,
    delete_repeat: KeyRepeatState,
    left_repeat: KeyRepeatState,
    right_repeat: KeyRepeatState,
    shortcuts: ShortcutSubscriber,
    hovered: bool,
}

impl SeedInputBox {
    pub fn new(initial: &str) -> Self {
        Self {
            text: initial.to_owned(),
            cursor: initial.chars().count(),
            focused: false,
            select_all: false,
            blink_timer: 0.0,
            last_click_elapsed: 1.0,
            backspace_repeat: KeyRepeatState::default(),
            delete_repeat: KeyRepeatState::default(),
            left_repeat: KeyRepeatState::default(),
            right_repeat: KeyRepeatState::default(),
            shortcuts: ShortcutSubscriber::default(),
            hovered: false,
        }
    }

    pub fn set_text(&mut self, value: &str) {
        self.text = value.chars().take(MAX_SEED_CHARS).collect();
        self.cursor = self.text.chars().count();
        self.select_all = false;
        self.blink_timer = 0.0;
    }

    pub fn clear_transient_state(&mut self) {
        self.focused = false;
        self.select_all = false;
        self.hovered = false;
    }

    fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
        s.char_indices()
            .nth(char_idx)
            .map(|(b, _)| b)
            .unwrap_or(s.len())
    }

    pub fn insert_str(&mut self, incoming: &str) {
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

    pub fn backspace(&mut self) {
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

    /// Processes mouse click focus and keyboard text editing inside `input_rect`.
    /// Returns `(submit_enter, consumed_escape)`.
    pub fn update(&mut self, dt: f32, input_rect: Rect, modal_blocking: bool) -> (bool, bool) {
        self.last_click_elapsed = (self.last_click_elapsed + dt).min(2.0);
        self.shortcuts.poll();

        let mut typed_chars = Vec::new();
        while let Some(ch) = get_char_pressed() {
            typed_chars.push(ch);
        }

        if modal_blocking {
            self.clear_transient_state();
            return (false, false);
        }

        let mouse = Vec2::from(mouse_position());
        self.hovered = input_rect.contains(mouse);

        if is_mouse_button_pressed(MouseButton::Left) {
            if self.hovered {
                let double_clicked = self.focused && self.last_click_elapsed <= 0.35;
                self.last_click_elapsed = 0.0;
                self.focused = true;
                self.blink_timer = 0.0;

                if double_clicked {
                    self.select_all = !self.text.is_empty();
                    self.cursor = self.text.chars().count();
                } else {
                    self.select_all = false;
                    let click_rel_x = mouse.x - (input_rect.x + 12.0);
                    let char_count = self.text.chars().count();
                    let mut best_idx = char_count;
                    let mut best_dist = f32::INFINITY;
                    for idx in 0..=char_count {
                        let byte_end = Self::char_to_byte_idx(&self.text, idx);
                        let w = measure_text(&self.text[..byte_end], None, 18, 1.0).width;
                        let d = (w - click_rel_x).abs();
                        if d < best_dist {
                            best_dist = d;
                            best_idx = idx;
                        }
                    }
                    self.cursor = best_idx;
                }
            } else {
                self.focused = false;
                self.select_all = false;
            }
        }

        let mut submitted = false;
        let mut consumed_escape = false;

        if self.focused {
            self.blink_timer = (self.blink_timer + dt) % 1.0;

            let ctrl = self.shortcuts.any_ctrl_chord
                || is_key_down(KeyCode::LeftControl)
                || is_key_down(KeyCode::RightControl)
                || is_key_down(KeyCode::LeftSuper)
                || is_key_down(KeyCode::RightSuper)
                || is_key_pressed(KeyCode::LeftControl)
                || is_key_pressed(KeyCode::RightControl)
                || is_key_pressed(KeyCode::LeftSuper)
                || is_key_pressed(KeyCode::RightSuper);

            if self.shortcuts.ctrl_a || (ctrl && is_key_pressed(KeyCode::A)) {
                self.select_all = true;
            }

            if self.shortcuts.ctrl_v || (ctrl && is_key_pressed(KeyCode::V)) {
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
                self.backspace();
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
                submitted = true;
            }

            if is_key_pressed(KeyCode::Escape) {
                self.focused = false;
                self.select_all = false;
                consumed_escape = true;
            }
        }

        (submitted, consumed_escape)
    }

    pub fn draw(&self, rect: Rect) {
        let title_color = Color::new(0.92, 0.95, 1.0, 1.0);
        let accent_color = Color::new(0.36, 0.78, 0.98, 1.0);

        draw_rectangle(rect.x, rect.y, rect.w, rect.h, Color::new(0.03, 0.045, 0.072, 0.98));
        let (border, thickness) = if self.focused {
            (Color::new(0.36, 0.78, 0.98, 0.98), 2.0)
        } else if self.hovered {
            (Color::new(0.38, 0.56, 0.76, 0.95), 1.5)
        } else {
            (Color::new(0.24, 0.34, 0.46, 0.85), 1.2)
        };
        draw_rectangle_lines(rect.x, rect.y, rect.w, rect.h, thickness, border);

        let font_size = 18u16;
        let text_x = rect.x + 12.0;
        let max_text_w = (rect.w - 24.0).max(24.0);
        let sample_dims = measure_text("Mg", None, font_size, 1.0);
        let baseline_y = rect.y + rect.h * 0.5 + sample_dims.offset_y - sample_dims.height * 0.5;

        if self.text.is_empty() && !self.focused {
            draw_text(
                "Enter seed...",
                text_x,
                baseline_y,
                font_size as f32,
                Color::new(0.46, 0.53, 0.64, 0.85),
            );
            return;
        }

        let char_count = self.text.chars().count();
        let clamped_cursor = self.cursor.min(char_count);
        let mut start_char = 0usize;
        while start_char < clamped_cursor {
            let b_start = Self::char_to_byte_idx(&self.text, start_char);
            let b_cur = Self::char_to_byte_idx(&self.text, clamped_cursor);
            if measure_text(&self.text[b_start..b_cur], None, font_size, 1.0).width <= max_text_w {
                break;
            }
            start_char += 1;
        }
        let b_vis_start = Self::char_to_byte_idx(&self.text, start_char);
        let mut end_char = char_count;
        while end_char > clamped_cursor {
            let b_end = Self::char_to_byte_idx(&self.text, end_char);
            if measure_text(&self.text[b_vis_start..b_end], None, font_size, 1.0).width
                <= max_text_w
            {
                break;
            }
            end_char -= 1;
        }
        let b_vis_end = Self::char_to_byte_idx(&self.text, end_char);
        let visible_text = &self.text[b_vis_start..b_vis_end];

        if self.select_all && self.focused && !visible_text.is_empty() {
            let sel_w = measure_text(visible_text, None, font_size, 1.0)
                .width
                .min(max_text_w);
            draw_rectangle(
                text_x - 2.0,
                rect.y + 6.0,
                sel_w + 4.0,
                rect.h - 12.0,
                Color::new(0.24, 0.56, 0.82, 0.45),
            );
        }

        draw_text(visible_text, text_x, baseline_y, font_size as f32, title_color);

        if self.focused && self.blink_timer < 0.55 {
            let b_cur = Self::char_to_byte_idx(&self.text, clamped_cursor);
            let prefix_w =
                measure_text(&self.text[b_vis_start..b_cur], None, font_size, 1.0).width;
            let caret_x = (text_x + prefix_w).min(rect.x + rect.w - 8.0);
            draw_line(
                caret_x,
                rect.y + 7.0,
                caret_x,
                rect.y + rect.h - 7.0,
                1.8,
                accent_color,
            );
        }
    }
}

// ============================================================================
// Front Page (Title Screen)
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FrontPageAction {
    #[default]
    None,
    NewGame,
    Continue,
    OpenSettings,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrontButtonId {
    NewGame,
    Continue,
    Settings,
}

#[derive(Clone, Copy, Debug)]
pub struct FrontPageLayout {
    pub card: Rect,
    pub new_game_button: Rect,
    pub continue_button: Rect,
    pub settings_button: Rect,
}

impl FrontPageLayout {
    pub fn compute(sw: f32, sh: f32) -> Self {
        let card_w = 440.0f32.min((sw - 32.0).max(280.0));
        let card_h = 426.0f32.min((sh - 32.0).max(320.0));
        let card_x = ((sw - card_w) * 0.5).round();
        let card_y = ((sh - card_h) * 0.5).round();
        let card = Rect::new(card_x, card_y, card_w, card_h);

        let btn_w = card_w - 72.0;
        let btn_x = card_x + 36.0;
        let start_y = card_y + 178.0;

        let new_game_button = Rect::new(btn_x, start_y, btn_w, 50.0);
        let continue_button = Rect::new(btn_x, start_y + 62.0, btn_w, 52.0);
        let settings_button = Rect::new(btn_x, start_y + 126.0, btn_w, 42.0);

        Self {
            card,
            new_game_button,
            continue_button,
            settings_button,
        }
    }
}

#[derive(Default)]
pub struct FrontPageUi {
    pressed: Option<FrontButtonId>,
    save_summary: Option<SaveSummary>,
}

impl FrontPageUi {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_save_summary(&mut self, summary: Option<SaveSummary>) {
        self.save_summary = summary;
    }

    #[cfg(test)]
    pub fn has_save(&self) -> bool {
        self.save_summary.is_some()
    }

    pub fn clear_transient_state(&mut self) {
        self.pressed = None;
    }

    pub fn update(&mut self, modal_blocking: bool) -> FrontPageAction {
        // Drain stray text input on the front page so it never leaks into the seed box.
        while get_char_pressed().is_some() {}

        if modal_blocking {
            self.clear_transient_state();
            return FrontPageAction::None;
        }

        let layout = FrontPageLayout::compute(screen_width(), screen_height());
        let mouse = Vec2::from(mouse_position());
        let can_continue = self.save_summary.is_some();

        if is_mouse_button_pressed(MouseButton::Left) {
            self.pressed = if layout.new_game_button.contains(mouse) {
                Some(FrontButtonId::NewGame)
            } else if can_continue && layout.continue_button.contains(mouse) {
                Some(FrontButtonId::Continue)
            } else if layout.settings_button.contains(mouse) {
                Some(FrontButtonId::Settings)
            } else {
                None
            };
        }

        let mut action = FrontPageAction::None;
        if is_mouse_button_released(MouseButton::Left) {
            if let Some(pressed_id) = self.pressed.take() {
                match pressed_id {
                    FrontButtonId::NewGame if layout.new_game_button.contains(mouse) => {
                        action = FrontPageAction::NewGame;
                    }
                    FrontButtonId::Continue
                        if can_continue && layout.continue_button.contains(mouse) =>
                    {
                        action = FrontPageAction::Continue;
                    }
                    FrontButtonId::Settings if layout.settings_button.contains(mouse) => {
                        action = FrontPageAction::OpenSettings;
                    }
                    _ => {}
                }
            }
        }

        if !is_mouse_button_down(MouseButton::Left) && !is_mouse_button_released(MouseButton::Left) {
            self.pressed = None;
        }

        action
    }

    pub fn draw(&self, modal_blocking: bool) {
        let sw = screen_width();
        let sh = screen_height();
        let layout = FrontPageLayout::compute(sw, sh);
        let mouse = if modal_blocking {
            Vec2::new(-1000.0, -1000.0)
        } else {
            Vec2::from(mouse_position())
        };

        // Dim atmospheric overlay over the ambient background world.
        draw_rectangle(0.0, 0.0, sw, sh, Color::new(0.032, 0.046, 0.074, 0.78));

        let c = layout.card;
        let title_color = Color::new(0.94, 0.96, 1.0, 1.0);
        let accent_color = Color::new(0.36, 0.78, 0.98, 1.0);
        let muted_color = Color::new(0.68, 0.76, 0.86, 1.0);
        let farm_color = Color::new(0.30, 0.96, 0.58, 1.0);

        // Drop shadow + card container
        draw_rectangle(
            c.x + 6.0,
            c.y + 8.0,
            c.w,
            c.h,
            Color::new(0.0, 0.0, 0.0, 0.48),
        );
        draw_rectangle(c.x, c.y, c.w, c.h, Color::new(0.055, 0.078, 0.118, 0.96));
        draw_rectangle_lines(
            c.x,
            c.y,
            c.w,
            c.h,
            1.8,
            Color::new(0.26, 0.39, 0.54, 0.92),
        );
        // Top accent line
        draw_line(c.x + 1.0, c.y + 2.0, c.x + c.w - 1.0, c.y + 2.0, 3.0, accent_color);

        // Traffic-signal pill icon centered near top of card
        let pill = Rect::new(c.x + c.w * 0.5 - 38.0, c.y + 28.0, 76.0, 24.0);
        draw_rectangle(pill.x, pill.y, pill.w, pill.h, Color::new(0.08, 0.115, 0.17, 1.0));
        draw_rectangle_lines(
            pill.x,
            pill.y,
            pill.w,
            pill.h,
            1.0,
            Color::new(0.22, 0.32, 0.45, 0.85),
        );
        let cy = pill.y + pill.h * 0.5;
        draw_circle(pill.x + 18.0, cy, 4.5, Color::new(0.95, 0.28, 0.28, 1.0));
        draw_circle(pill.x + 38.0, cy, 4.5, Color::new(0.97, 0.79, 0.28, 1.0));
        draw_circle(pill.x + 58.0, cy, 4.5, Color::new(0.18, 0.88, 0.48, 1.0));

        // Game Title
        let title_font = if c.w < 380.0 { 26.0 } else { 32.0 };
        let title_rect = Rect::new(c.x + 16.0, c.y + 68.0, c.w - 32.0, 42.0);
        draw_centered_text("INCREMENTAL TRAFFIC", title_rect, title_font, title_color);

        let sub_rect = Rect::new(c.x + 16.0, c.y + 112.0, c.w - 32.0, 22.0);
        draw_centered_text(
            "CIRCLE LOGISTICS & TRAFFIC SIMULATION",
            sub_rect,
            14.0,
            accent_color,
        );

        draw_line(
            c.x + 36.0,
            c.y + 154.0,
            c.x + c.w - 36.0,
            c.y + 154.0,
            1.0,
            Color::new(0.22, 0.32, 0.44, 0.75),
        );

        // Button 1: New Game (Primary CTA)
        let ng = layout.new_game_button;
        let ng_hovered = ng.contains(mouse);
        let ng_pressed = self.pressed == Some(FrontButtonId::NewGame) && ng_hovered;
        let ng_fill = if ng_pressed {
            Color::new(0.12, 0.34, 0.52, 1.0)
        } else if ng_hovered {
            Color::new(0.20, 0.50, 0.74, 1.0)
        } else {
            Color::new(0.14, 0.38, 0.58, 0.96)
        };
        let ng_border = if ng_hovered {
            Color::new(0.55, 0.88, 1.0, 1.0)
        } else {
            accent_color
        };
        draw_rectangle(ng.x, ng.y, ng.w, ng.h, ng_fill);
        draw_rectangle_lines(ng.x, ng.y, ng.w, ng.h, 1.6, ng_border);
        draw_centered_text("New Game", ng, 20.0, title_color);

        // Button 2: Continue (Active when a valid save exists; muted inactive otherwise)
        let cont = layout.continue_button;
        if let Some(summary) = &self.save_summary {
            let cont_hovered = cont.contains(mouse);
            let cont_pressed = self.pressed == Some(FrontButtonId::Continue) && cont_hovered;
            let cont_fill = if cont_pressed {
                Color::new(0.10, 0.34, 0.22, 1.0)
            } else if cont_hovered {
                Color::new(0.15, 0.48, 0.31, 1.0)
            } else {
                Color::new(0.11, 0.36, 0.24, 0.95)
            };
            let cont_border = if cont_hovered {
                Color::new(0.45, 1.0, 0.70, 1.0)
            } else {
                farm_color
            };
            draw_rectangle(cont.x, cont.y, cont.w, cont.h, cont_fill);
            draw_rectangle_lines(cont.x, cont.y, cont.w, cont.h, 1.5, cont_border);

            let top_half = Rect::new(cont.x, cont.y + 4.0, cont.w, 24.0);
            draw_centered_text("Continue", top_half, 19.0, title_color);

            let seed_display = if summary.seed.is_empty() {
                "(empty)".to_owned()
            } else if summary.seed.chars().count() > 12 {
                let short: String = summary.seed.chars().take(11).collect();
                format!("\"{short}...\"")
            } else {
                format!("\"{}\"", summary.seed)
            };
            let truck_word = if summary.truck_count == 1 {
                "truck"
            } else {
                "trucks"
            };
            let meta = format!(
                "{seed_display}  |  ${}  |  {} deliv  |  {} {truck_word}",
                summary.credits, summary.total_delivered, summary.truck_count
            );
            let bottom_half = Rect::new(cont.x + 8.0, cont.y + 27.0, cont.w - 16.0, 19.0);
            draw_centered_text(&meta, bottom_half, 12.0, Color::new(0.76, 0.96, 0.85, 0.95));
        } else {
            draw_rectangle(cont.x, cont.y, cont.w, cont.h, Color::new(0.07, 0.095, 0.14, 0.72));
            draw_rectangle_lines(
                cont.x,
                cont.y,
                cont.w,
                cont.h,
                1.2,
                Color::new(0.20, 0.27, 0.36, 0.60),
            );
            draw_centered_text(
                "Continue",
                cont,
                18.0,
                Color::new(0.48, 0.55, 0.66, 0.85),
            );
        }

        // Button 3: Settings
        let set_btn = layout.settings_button;
        let set_hovered = set_btn.contains(mouse);
        let set_pressed = self.pressed == Some(FrontButtonId::Settings) && set_hovered;
        let set_fill = if set_pressed {
            Color::new(0.08, 0.13, 0.20, 0.98)
        } else if set_hovered {
            Color::new(0.13, 0.19, 0.28, 0.95)
        } else {
            Color::new(0.09, 0.13, 0.19, 0.90)
        };
        draw_rectangle(set_btn.x, set_btn.y, set_btn.w, set_btn.h, set_fill);
        draw_rectangle_lines(
            set_btn.x,
            set_btn.y,
            set_btn.w,
            set_btn.h,
            1.2,
            if set_hovered {
                accent_color
            } else {
                Color::new(0.24, 0.34, 0.46, 0.85)
            },
        );
        draw_centered_text(
            "Settings",
            set_btn,
            17.0,
            if set_hovered { title_color } else { muted_color },
        );

        // Footer hint inside card
        let footer_rect = Rect::new(c.x + 20.0, c.y + c.h - 40.0, c.w - 40.0, 22.0);
        draw_centered_text(
            "Configure your road network seed and grow circle deliveries.",
            footer_rect,
            13.5,
            Color::new(0.54, 0.62, 0.72, 0.90),
        );
    }
}

// ============================================================================
// New Game Configuration Screen
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NewGameAction {
    None,
    BackToFrontPage,
    OpenSettings,
    RegeneratePreview(String),
    StartGame(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NewGameButtonId {
    Back,
    Settings,
    Regenerate,
    RandomSeed,
    StartGame,
}

#[derive(Clone, Copy, Debug)]
pub struct NewGameLayout {
    pub header: Rect,
    pub back_button: Rect,
    pub settings_button: Rect,
    pub preview_box: Rect,
    pub map_viewport: Rect,
    pub config_panel: Rect,
    pub seed_input: Rect,
    pub regenerate_button: Rect,
    pub random_button: Rect,
    pub summary_card: Rect,
    pub start_button: Rect,
}

impl NewGameLayout {
    pub fn compute(sw: f32, sh: f32) -> Self {
        let margin_x = 20.0;
        let top_y = 14.0;
        let header_h = 52.0;
        let header = Rect::new(margin_x, top_y, (sw - margin_x * 2.0).max(280.0), header_h);
        let back_button = Rect::new(header.x + 12.0, header.y + 10.0, 96.0, 32.0);
        let settings_button = Rect::new(
            header.x + header.w - 138.0,
            header.y + 10.0,
            126.0,
            32.0,
        );

        let content_top = header.y + header.h + 14.0;
        let content_bottom = (sh - 20.0).max(content_top + 320.0);
        let content_h = content_bottom - content_top;
        let content_w = (sw - margin_x * 2.0).max(280.0);

        let (preview_box, config_panel) = if sw >= 820.0 {
            let gutter = 18.0;
            let config_w = ((content_w - gutter) * 0.40).clamp(320.0, 440.0);
            let preview_w = (content_w - gutter - config_w).max(320.0);
            let preview_box = Rect::new(margin_x, content_top, preview_w, content_h);
            let config_panel = Rect::new(
                preview_box.x + preview_box.w + gutter,
                content_top,
                config_w,
                content_h,
            );
            (preview_box, config_panel)
        } else {
            let gap = 14.0;
            let preview_h = ((content_h - gap) * 0.44).clamp(180.0, 300.0);
            let preview_box = Rect::new(margin_x, content_top, content_w, preview_h);
            let config_panel = Rect::new(
                margin_x,
                preview_box.y + preview_box.h + gap,
                content_w,
                (content_h - preview_h - gap).max(280.0),
            );
            (preview_box, config_panel)
        };

        let preview_header_h = 36.0;
        let preview_footer_h = 30.0;
        let map_viewport = Rect::new(
            preview_box.x + 2.0,
            preview_box.y + preview_header_h,
            (preview_box.w - 4.0).max(40.0),
            (preview_box.h - preview_header_h - preview_footer_h).max(80.0),
        );

        let pad = 20.0;
        let inner_w = (config_panel.w - pad * 2.0).max(160.0);
        let inner_x = config_panel.x + pad;

        let seed_input = Rect::new(inner_x, config_panel.y + 84.0, inner_w, 38.0);

        let btn_row_y = seed_input.y + seed_input.h + 12.0;
        let btn_gap = 10.0;
        let regen_w = ((inner_w - btn_gap) * 0.62).round();
        let rand_w = (inner_w - btn_gap - regen_w).max(80.0);
        let regenerate_button = Rect::new(inner_x, btn_row_y, regen_w, 38.0);
        let random_button = Rect::new(inner_x + regen_w + btn_gap, btn_row_y, rand_w, 38.0);

        let start_h = 50.0;
        let start_button = Rect::new(
            inner_x,
            config_panel.y + config_panel.h - pad - start_h,
            inner_w,
            start_h,
        );

        let summary_top = btn_row_y + 38.0 + 36.0;
        let summary_bottom = (start_button.y - 16.0).max(summary_top + 60.0);
        let summary_card = Rect::new(
            inner_x,
            summary_top,
            inner_w,
            (summary_bottom - summary_top).max(60.0),
        );

        Self {
            header,
            back_button,
            settings_button,
            preview_box,
            map_viewport,
            config_panel,
            seed_input,
            regenerate_button,
            random_button,
            summary_card,
            start_button,
        }
    }
}

pub struct NewGameUi {
    pub seed_input: SeedInputBox,
    pub preview_seed: String,
    rng: DeterministicRng,
    pressed: Option<NewGameButtonId>,
}

impl NewGameUi {
    pub fn new(initial_seed: &str) -> Self {
        let time_bits = miniquad::date::now().to_bits();
        Self {
            seed_input: SeedInputBox::new(initial_seed),
            preview_seed: initial_seed.to_owned(),
            rng: DeterministicRng::new(time_bits ^ 0x9E37_79B9_7F4A_7C15),
            pressed: None,
        }
    }

    pub fn clear_transient_state(&mut self) {
        self.pressed = None;
        self.seed_input.clear_transient_state();
    }

    /// Generates a readable random seed guaranteed to differ from `avoid`.
    pub fn next_random_seed(&mut self, avoid: &str) -> String {
        for _ in 0..8 {
            let word = SEED_ADJECTIVES[self.rng.next_usize(SEED_ADJECTIVES.len())];
            let num = 1 + self.rng.next_usize(99);
            let candidate = format!("{word}-{num}");
            if candidate != avoid {
                return candidate;
            }
        }
        format!("map-{}", 100 + self.rng.next_usize(900))
    }

    pub fn update(&mut self, dt: f32, modal_blocking: bool) -> NewGameAction {
        let layout = NewGameLayout::compute(screen_width(), screen_height());
        let (enter_submitted, consumed_escape) =
            self.seed_input.update(dt, layout.seed_input, modal_blocking);

        if modal_blocking {
            self.clear_transient_state();
            return NewGameAction::None;
        }

        if consumed_escape {
            return NewGameAction::None;
        }

        if is_key_pressed(KeyCode::Escape) {
            self.clear_transient_state();
            return NewGameAction::BackToFrontPage;
        }

        if enter_submitted {
            self.preview_seed = self.seed_input.text.clone();
            return NewGameAction::RegeneratePreview(self.preview_seed.clone());
        }

        let mouse = Vec2::from(mouse_position());
        if is_mouse_button_pressed(MouseButton::Left) {
            self.pressed = if layout.back_button.contains(mouse) {
                Some(NewGameButtonId::Back)
            } else if layout.settings_button.contains(mouse) {
                Some(NewGameButtonId::Settings)
            } else if layout.regenerate_button.contains(mouse) {
                Some(NewGameButtonId::Regenerate)
            } else if layout.random_button.contains(mouse) {
                Some(NewGameButtonId::RandomSeed)
            } else if layout.start_button.contains(mouse) {
                Some(NewGameButtonId::StartGame)
            } else {
                None
            };
        }

        let mut action = NewGameAction::None;
        if is_mouse_button_released(MouseButton::Left) {
            if let Some(pressed_id) = self.pressed.take() {
                match pressed_id {
                    NewGameButtonId::Back if layout.back_button.contains(mouse) => {
                        self.clear_transient_state();
                        action = NewGameAction::BackToFrontPage;
                    }
                    NewGameButtonId::Settings if layout.settings_button.contains(mouse) => {
                        action = NewGameAction::OpenSettings;
                    }
                    NewGameButtonId::Regenerate if layout.regenerate_button.contains(mouse) => {
                        self.preview_seed = self.seed_input.text.clone();
                        action = NewGameAction::RegeneratePreview(self.preview_seed.clone());
                    }
                    NewGameButtonId::RandomSeed if layout.random_button.contains(mouse) => {
                        let current_seed = self.seed_input.text.clone();
                        let new_seed = self.next_random_seed(&current_seed);
                        self.seed_input.set_text(&new_seed);
                        self.preview_seed = new_seed.clone();
                        action = NewGameAction::RegeneratePreview(new_seed);
                    }
                    NewGameButtonId::StartGame if layout.start_button.contains(mouse) => {
                        let chosen_seed = self.seed_input.text.clone();
                        self.preview_seed = chosen_seed.clone();
                        self.clear_transient_state();
                        action = NewGameAction::StartGame(chosen_seed);
                    }
                    _ => {}
                }
            }
        }

        if !is_mouse_button_down(MouseButton::Left) && !is_mouse_button_released(MouseButton::Left) {
            self.pressed = None;
        }

        action
    }

    /// Draws the New Game header, left preview box background, and right configuration panel.
    /// Call `InstancedWorldRenderer::render_in_viewport(..., Some(layout.map_viewport))` right
    /// after this, followed by `draw_preview_frame_overlay`.
    pub fn draw_chrome(
        &self,
        preview_graph: &RoadGraph,
        preview_logistics: &LogisticsWorld,
        modal_blocking: bool,
    ) {
        let sw = screen_width();
        let sh = screen_height();
        let layout = NewGameLayout::compute(sw, sh);
        let mouse = if modal_blocking {
            Vec2::new(-1000.0, -1000.0)
        } else {
            Vec2::from(mouse_position())
        };

        let title_color = Color::new(0.94, 0.96, 1.0, 1.0);
        let accent_color = Color::new(0.36, 0.78, 0.98, 1.0);
        let muted_color = Color::new(0.72, 0.79, 0.88, 1.0);
        let farm_color = Color::new(0.30, 0.96, 0.58, 1.0);
        let market_color = Color::new(0.98, 0.76, 0.24, 1.0);
        let border_color = Color::new(0.24, 0.34, 0.46, 0.90);

        // 1. Top Header Bar
        let h = layout.header;
        draw_rectangle(h.x, h.y, h.w, h.h, Color::new(0.055, 0.078, 0.118, 0.95));
        draw_rectangle_lines(h.x, h.y, h.w, h.h, 1.5, border_color);

        // Back button
        let bk = layout.back_button;
        let bk_hovered = bk.contains(mouse);
        let bk_pressed = self.pressed == Some(NewGameButtonId::Back) && bk_hovered;
        draw_rectangle(
            bk.x,
            bk.y,
            bk.w,
            bk.h,
            if bk_pressed {
                Color::new(0.09, 0.14, 0.21, 0.98)
            } else if bk_hovered {
                Color::new(0.14, 0.20, 0.30, 0.95)
            } else {
                Color::new(0.09, 0.13, 0.19, 0.90)
            },
        );
        draw_rectangle_lines(
            bk.x,
            bk.y,
            bk.w,
            bk.h,
            1.2,
            if bk_hovered { accent_color } else { border_color },
        );
        draw_centered_text(
            "< Back",
            bk,
            16.0,
            if bk_hovered { title_color } else { muted_color },
        );

        draw_text("NEW GAME", bk.x + bk.w + 18.0, h.y + 32.0, 22.0, title_color);
        if sw >= 740.0 {
            draw_text(
                "Configure game & preview map seed",
                bk.x + bk.w + 144.0,
                h.y + 31.0,
                15.0,
                muted_color,
            );
        }

        // Settings button in top-right of header
        let sb = layout.settings_button;
        let sb_hovered = sb.contains(mouse);
        let sb_pressed = self.pressed == Some(NewGameButtonId::Settings) && sb_hovered;
        draw_rectangle(
            sb.x,
            sb.y,
            sb.w,
            sb.h,
            if sb_pressed {
                Color::new(0.09, 0.14, 0.21, 0.98)
            } else if sb_hovered {
                Color::new(0.14, 0.20, 0.30, 0.95)
            } else {
                Color::new(0.09, 0.13, 0.19, 0.90)
            },
        );
        draw_rectangle_lines(
            sb.x,
            sb.y,
            sb.w,
            sb.h,
            1.2,
            if sb_hovered { accent_color } else { border_color },
        );
        draw_centered_text(
            "Settings",
            sb,
            15.0,
            if sb_hovered { title_color } else { muted_color },
        );

        // 2. Left Map Preview Box Backdrop
        let pb = layout.preview_box;
        draw_rectangle(pb.x, pb.y, pb.w, pb.h, Color::new(0.045, 0.064, 0.096, 0.98));
        // Preview header bar
        let mv = layout.map_viewport;
        draw_rectangle(
            pb.x + 1.0,
            pb.y + 1.0,
            pb.w - 2.0,
            (mv.y - pb.y - 1.0).max(20.0),
            Color::new(0.068, 0.095, 0.142, 1.0),
        );
        draw_text("MAP PREVIEW", pb.x + 14.0, pb.y + 23.0, 16.0, accent_color);

        let seed_tag = if self.preview_seed.is_empty() {
            "Seed: (empty)".to_owned()
        } else {
            format!("Seed: \"{}\"", self.preview_seed)
        };
        let counts_tag = if preview_graph.bridges.is_empty() {
            format!(
                "{} nodes  |  {}+{} roads",
                preview_graph.nodes.len(),
                preview_graph.edges.len() / 2,
                preview_graph.expansion_stubs.len()
            )
        } else {
            let bw = if preview_graph.bridges.len() == 1 {
                "bridge"
            } else {
                "bridges"
            };
            format!(
                "{} nodes  |  {}+{} roads  |  {} {bw}",
                preview_graph.nodes.len(),
                preview_graph.edges.len() / 2,
                preview_graph.expansion_stubs.len(),
                preview_graph.bridges.len(),
            )
        };
        let counts_w = measure_text(&counts_tag, None, 14, 1.0).width;
        draw_text(
            &counts_tag,
            pb.x + pb.w - counts_w - 14.0,
            pb.y + 23.0,
            14.0,
            muted_color,
        );
        let seed_tag_w = measure_text(&seed_tag, None, 14, 1.0).width;
        if pb.x + 142.0 + seed_tag_w + 16.0 < pb.x + pb.w - counts_w - 14.0 {
            draw_text(&seed_tag, pb.x + 136.0, pb.y + 23.0, 14.0, title_color);
        }

        // Fill inside map viewport before GPU world pass renders on top
        draw_rectangle(mv.x, mv.y, mv.w, mv.h, Color::new(0.068, 0.088, 0.122, 1.0));

        // Preview footer legend bar
        let foot_y = mv.y + mv.h;
        let foot_h = (pb.y + pb.h - foot_y).max(20.0);
        draw_rectangle(
            pb.x + 1.0,
            foot_y,
            pb.w - 2.0,
            foot_h - 1.0,
            Color::new(0.062, 0.086, 0.13, 1.0),
        );
        let leg_cy = foot_y + foot_h * 0.5;
        let leg_ty = foot_y + foot_h * 0.5 + 4.5;
        let mut lx = pb.x + 14.0;
        let square_farm_color = Color::new(0.36, 0.78, 1.0, 1.0);
        let station_color = Color::new(0.78, 0.56, 1.0, 1.0);
        let (src_legend, dst_legend) = match preview_logistics.starting_commodity {
            CommodityKind::Circle => ((farm_color, "Circle Farm"), (market_color, "Circle Market")),
            CommodityKind::Square => (
                (square_farm_color, "Square Farm"),
                (station_color, "Train Station"),
            ),
        };
        let legend_items = [
            src_legend,
            dst_legend,
            (Color::new(0.18, 0.90, 0.48, 1.0), "Signal"),
            (Color::new(0.84, 0.21, 0.22, 1.0), "Stop"),
            (Color::new(0.54, 0.60, 0.68, 1.0), "Roundabout"),
        ];
        for (col, label) in legend_items {
            let label_w = measure_text(label, None, 13, 1.0).width;
            if lx + 16.0 + label_w > pb.x + pb.w - 10.0 {
                break;
            }
            draw_circle(lx + 4.0, leg_cy, 4.0, col);
            draw_text(label, lx + 13.0, leg_ty, 13.0, muted_color);
            lx += 13.0 + label_w + 16.0;
        }

        // 3. Right Configuration Panel
        let cp = layout.config_panel;
        draw_rectangle(cp.x, cp.y, cp.w, cp.h, Color::new(0.055, 0.078, 0.118, 0.96));
        draw_rectangle_lines(cp.x, cp.y, cp.w, cp.h, 1.5, border_color);

        let inner_x = layout.seed_input.x;
        draw_text(
            "GAME CONFIGURATION",
            inner_x,
            cp.y + 30.0,
            17.0,
            accent_color,
        );
        draw_line(
            inner_x,
            cp.y + 42.0,
            cp.x + cp.w - 20.0,
            cp.y + 42.0,
            1.0,
            Color::new(0.20, 0.30, 0.42, 0.75),
        );

        draw_text("Map Seed", inner_x, cp.y + 66.0, 16.0, title_color);
        draw_text(
            "Any word or number",
            cp.x + cp.w - 20.0 - measure_text("Any word or number", None, 13, 1.0).width,
            cp.y + 66.0,
            13.0,
            muted_color,
        );

        self.seed_input.draw(layout.seed_input);

        // Regenerate button
        let reg = layout.regenerate_button;
        let reg_hovered = reg.contains(mouse);
        let reg_pressed = self.pressed == Some(NewGameButtonId::Regenerate) && reg_hovered;
        draw_rectangle(
            reg.x,
            reg.y,
            reg.w,
            reg.h,
            if reg_pressed {
                Color::new(0.13, 0.35, 0.54, 1.0)
            } else if reg_hovered {
                Color::new(0.22, 0.54, 0.80, 1.0)
            } else {
                Color::new(0.16, 0.42, 0.64, 0.96)
            },
        );
        draw_rectangle_lines(
            reg.x,
            reg.y,
            reg.w,
            reg.h,
            1.4,
            if reg_hovered {
                Color::new(0.55, 0.88, 1.0, 1.0)
            } else {
                accent_color
            },
        );
        draw_centered_text("Regenerate", reg, 16.0, title_color);

        // Random seed button
        let rnd = layout.random_button;
        let rnd_hovered = rnd.contains(mouse);
        let rnd_pressed = self.pressed == Some(NewGameButtonId::RandomSeed) && rnd_hovered;
        draw_rectangle(
            rnd.x,
            rnd.y,
            rnd.w,
            rnd.h,
            if rnd_pressed {
                Color::new(0.08, 0.13, 0.20, 0.98)
            } else if rnd_hovered {
                Color::new(0.13, 0.19, 0.29, 0.95)
            } else {
                Color::new(0.09, 0.13, 0.20, 0.92)
            },
        );
        draw_rectangle_lines(
            rnd.x,
            rnd.y,
            rnd.w,
            rnd.h,
            1.2,
            if rnd_hovered { accent_color } else { border_color },
        );
        draw_centered_text(
            "Random",
            rnd,
            15.5,
            if rnd_hovered { title_color } else { muted_color },
        );

        // Seed status feedback
        let status_y = reg.y + reg.h + 22.0;
        if self.seed_input.text != self.preview_seed {
            draw_text(
                "Seed changed - press Regenerate or Enter to preview",
                inner_x,
                status_y,
                13.5,
                market_color,
            );
        } else {
            let label = if self.preview_seed.is_empty() {
                "Showing preview for empty seed".to_owned()
            } else {
                format!("Showing preview for \"{}\"", self.preview_seed)
            };
            draw_text(&label, inner_x, status_y, 13.5, muted_color);
        }

        // Map Summary Card
        let sc = layout.summary_card;
        if sc.h >= 60.0 {
            draw_rectangle(sc.x, sc.y, sc.w, sc.h, Color::new(0.075, 0.105, 0.155, 0.88));
            draw_rectangle_lines(
                sc.x,
                sc.y,
                sc.w,
                sc.h,
                1.0,
                Color::new(0.20, 0.30, 0.42, 0.80),
            );

            let (mut lights, mut stops, mut roundabouts, mut yields) = (0usize, 0usize, 0usize, 0usize);
            for node in &preview_graph.nodes {
                match node.rule {
                    TrafficRule::TrafficLight(_) => lights += 1,
                    TrafficRule::StopSign { .. } => stops += 1,
                    TrafficRule::Roundabout { .. } => roundabouts += 1,
                    TrafficRule::Yield { .. } => yields += 1,
                }
            }
            let start_kind = preview_logistics.starting_commodity;
            let chain_col = match start_kind {
                CommodityKind::Circle => farm_color,
                CommodityKind::Square => square_farm_color,
            };

            draw_text("MAP SUMMARY", sc.x + 14.0, sc.y + 22.0, 14.0, accent_color);

            let mut rows = vec![
                (
                    if preview_graph.bridges.is_empty() {
                        format!(
                            "Network: {} intersections, {}+{} roads",
                            preview_graph.nodes.len(),
                            preview_graph.edges.len() / 2,
                            preview_graph.expansion_stubs.len()
                        )
                    } else {
                        let bw = if preview_graph.bridges.len() == 1 {
                            "bridge"
                        } else {
                            "bridges"
                        };
                        format!(
                            "Network: {} nodes, {}+{} roads, {} {bw}",
                            preview_graph.nodes.len(),
                            preview_graph.edges.len() / 2,
                            preview_graph.expansion_stubs.len(),
                            preview_graph.bridges.len()
                        )
                    },
                    title_color,
                ),
                (
                    format!(
                        "Rules: {} lights, {} stops, {} roundabouts, {} yields",
                        lights, stops, roundabouts, yields
                    ),
                    muted_color,
                ),
            ];
            for route in &preview_logistics.routes {
                let src = &preview_logistics.facilities[route.source_id];
                let dst = &preview_logistics.facilities[route.dest_id];
                let road_count = route.to_dest_path.len();
                let meters = preview_graph.path_distance(&route.to_dest_path).round() as u32;
                rows.push((
                    format!(
                        "{} (#{:02}) -> {} (#{:02})  ({} roads, {} m)",
                        src.name, src.host_node, dst.name, dst.host_node, road_count, meters
                    ),
                    chain_col,
                ));
            }
            rows.push((
                format!(
                    "Starting Funds: ${}   |   Trucks: 0   |   1 lane/dir",
                    STARTING_CREDITS
                ),
                muted_color,
            ));
            let mut ry = sc.y + 46.0;
            for (line, col) in rows {
                if ry + 8.0 <= sc.y + sc.h - 8.0 {
                    draw_text(&line, sc.x + 14.0, ry, 14.0, col);
                }
                ry += 22.0;
            }
        }

        // Start Game CTA button
        let st = layout.start_button;
        let st_hovered = st.contains(mouse);
        let st_pressed = self.pressed == Some(NewGameButtonId::StartGame) && st_hovered;
        draw_rectangle(
            st.x,
            st.y,
            st.w,
            st.h,
            if st_pressed {
                Color::new(0.10, 0.38, 0.24, 1.0)
            } else if st_hovered {
                Color::new(0.16, 0.58, 0.38, 1.0)
            } else {
                Color::new(0.12, 0.46, 0.30, 0.98)
            },
        );
        draw_rectangle_lines(
            st.x,
            st.y,
            st.w,
            st.h,
            1.8,
            if st_hovered {
                Color::new(0.45, 1.0, 0.70, 1.0)
            } else {
                farm_color
            },
        );
        draw_centered_text("Start Game", st, 20.0, title_color);
    }

    /// Draws the crisp outer border of the left preview box after the GPU instanced map pass.
    pub fn draw_preview_frame_overlay(&self) {
        let layout = NewGameLayout::compute(screen_width(), screen_height());
        let pb = layout.preview_box;
        let mv = layout.map_viewport;
        draw_line(
            pb.x,
            mv.y,
            pb.x + pb.w,
            mv.y,
            1.0,
            Color::new(0.20, 0.30, 0.42, 0.85),
        );
        draw_line(
            pb.x,
            mv.y + mv.h,
            pb.x + pb.w,
            mv.y + mv.h,
            1.0,
            Color::new(0.20, 0.30, 0.42, 0.85),
        );
        draw_rectangle_lines(
            pb.x,
            pb.y,
            pb.w,
            pb.h,
            1.8,
            Color::new(0.26, 0.39, 0.54, 0.92),
        );
    }
}

/// Builds an isotropic `Camera2D` fitted to display the entire map inside `viewport`.
pub fn preview_camera_for_bounds(
    graph: &RoadGraph,
    logistics: &LogisticsWorld,
    viewport: Rect,
) -> Camera2D {
    let (g_min, g_max) = graph.world_bounds();
    let (l_min, l_max) = logistics.world_bounds();
    let min_b = g_min.min(l_min);
    let max_b = g_max.max(l_max);
    let span = max_b - min_b;
    let fit_w = (viewport.w * 0.88) / span.x.max(1.0);
    let fit_h = (viewport.h * 0.86) / span.y.max(1.0);
    let ppm = fit_w.min(fit_h).clamp(0.35, 5.0);

    Camera2D {
        target: (min_b + max_b) * 0.5,
        zoom: vec2(
            2.0 * ppm / viewport.w.max(1.0),
            2.0 * ppm / viewport.h.max(1.0),
        ),
        ..Default::default()
    }
}

/// Converts a world-space point into logical screen coordinates inside `viewport`
/// using `camera`'s NDC transform (safe across any HiDPI scale).
pub fn world_to_viewport_screen(camera: &Camera2D, viewport: Rect, world_pos: Vec2) -> Vec2 {
    let ndc = camera
        .matrix()
        .transform_point3(vec3(world_pos.x, world_pos.y, 0.0));
    vec2(
        viewport.x + (ndc.x * 0.5 + 0.5) * viewport.w,
        viewport.y + (0.5 - ndc.y * 0.5) * viewport.h,
    )
}

/// Draws Farm and Market badges clipped cleanly inside `viewport`.
pub fn draw_preview_world_labels(
    camera: &Camera2D,
    viewport: Rect,
    logistics: &LogisticsWorld,
) {
    {
        let gl = unsafe { get_internal_gl() };
        let (screen_w_px, screen_h_px) = miniquad::window::screen_size();
        let scale_x = screen_w_px / screen_width().max(1.0);
        let scale_y = screen_h_px / screen_height().max(1.0);
        let sx0 = (viewport.x * scale_x).round().clamp(0.0, screen_w_px) as i32;
        let sx1 = ((viewport.x + viewport.w) * scale_x)
            .round()
            .clamp(0.0, screen_w_px) as i32;
        let sy0 = (viewport.y * scale_y).round().clamp(0.0, screen_h_px) as i32;
        let sy1 = ((viewport.y + viewport.h) * scale_y)
            .round()
            .clamp(0.0, screen_h_px) as i32;
        gl.quad_gl
            .scissor(Some((sx0, sy0, (sx1 - sx0).max(0), (sy1 - sy0).max(0))));
    }

    for facility in &logistics.facilities {
        let anchor_world = facility.to_world(Vec2::new(facility.block_size * 0.5 - 2.5, 0.0));
        let screen_pos = world_to_viewport_screen(camera, viewport, anchor_world);

        let (tag, accent) = match (facility.kind, facility.commodity) {
            (FacilityKind::Source, CommodityKind::Circle) => (
                facility.name.to_uppercase().replace("CIRCLE ", ""),
                Color::new(0.30, 0.96, 0.58, 1.0),
            ),
            (FacilityKind::Source, CommodityKind::Square) => (
                facility.name.to_uppercase().replace("SQUARE ", "SQ "),
                Color::new(0.36, 0.78, 1.0, 1.0),
            ),
            (FacilityKind::Destination, CommodityKind::Circle) => (
                "MARKET".to_owned(),
                Color::new(0.98, 0.76, 0.24, 1.0),
            ),
            (FacilityKind::Destination, CommodityKind::Square) => (
                "STATION".to_owned(),
                Color::new(0.78, 0.56, 1.0, 1.0),
            ),
        };

        let dims = measure_text(&tag, None, 13, 1.0);
        let pad_x = 6.0;
        let box_w = dims.width + pad_x * 2.0;
        let box_h = 18.0;
        let bx = screen_pos.x - box_w * 0.5;
        let by = screen_pos.y - box_h * 0.5;

        draw_rectangle(bx, by, box_w, box_h, Color::new(0.04, 0.06, 0.09, 0.90));
        draw_rectangle_lines(bx, by, box_w, box_h, 1.0, accent);
        draw_text(&tag, bx + pad_x, by + 13.0, 13.0, accent);
    }

    {
        let gl = unsafe { get_internal_gl() };
        gl.quad_gl.scissor(None);
    }
}

// ============================================================================
// In-Game Escape Menu (Main Menu / Settings)
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EscapeMenuAction {
    #[default]
    None,
    MainMenu,
    OpenSettings,
    Closed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EscapeMenuOutcome {
    pub is_open: bool,
    pub just_opened: bool,
    pub consumes_world_input: bool,
    pub action: EscapeMenuAction,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EscapeButtonId {
    MainMenu,
    Settings,
}

#[derive(Clone, Copy, Debug)]
pub struct EscapeMenuLayout {
    pub popup: Rect,
    pub close_button: Rect,
    pub main_menu_button: Rect,
    pub settings_button: Rect,
}

impl EscapeMenuLayout {
    pub fn compute(sw: f32, sh: f32) -> Self {
        let popup_w = 344.0f32.min((sw - 32.0).max(260.0));
        let popup_h = 236.0f32.min((sh - 32.0).max(220.0));
        let popup_x = ((sw - popup_w) * 0.5).round();
        let popup_y = ((sh - popup_h) * 0.5).round();
        let popup = Rect::new(popup_x, popup_y, popup_w, popup_h);

        let close_button = Rect::new(popup_x + popup_w - 36.0, popup_y + 9.0, 26.0, 26.0);
        let btn_w = popup_w - 48.0;
        let btn_x = popup_x + 24.0;
        let start_y = popup_y + 66.0;

        let main_menu_button = Rect::new(btn_x, start_y, btn_w, 48.0);
        let settings_button = Rect::new(btn_x, start_y + 60.0, btn_w, 48.0);

        Self {
            popup,
            close_button,
            main_menu_button,
            settings_button,
        }
    }
}

/// In-game Escape pause menu offering (1) Main Menu and (2) Settings.
#[derive(Clone, Debug, Default)]
pub struct EscapeMenu {
    pub is_open: bool,
    pressed: Option<EscapeButtonId>,
}

impl EscapeMenu {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn open(&mut self) {
        self.is_open = true;
        self.pressed = None;
    }

    pub fn dismiss(&mut self) {
        self.is_open = false;
        self.pressed = None;
    }

    pub fn update(&mut self) -> EscapeMenuOutcome {
        if is_key_pressed(KeyCode::Escape) {
            if self.is_open {
                self.dismiss();
                return EscapeMenuOutcome {
                    is_open: false,
                    just_opened: false,
                    consumes_world_input: true,
                    action: EscapeMenuAction::Closed,
                };
            } else {
                self.open();
                return EscapeMenuOutcome {
                    is_open: true,
                    just_opened: true,
                    consumes_world_input: true,
                    action: EscapeMenuAction::None,
                };
            }
        }

        if !self.is_open {
            return EscapeMenuOutcome::default();
        }

        let layout = EscapeMenuLayout::compute(screen_width(), screen_height());
        let mouse = Vec2::from(mouse_position());

        if is_mouse_button_pressed(MouseButton::Left) {
            if layout.close_button.contains(mouse) || !layout.popup.contains(mouse) {
                self.dismiss();
                return EscapeMenuOutcome {
                    is_open: false,
                    just_opened: false,
                    consumes_world_input: true,
                    action: EscapeMenuAction::Closed,
                };
            }

            self.pressed = if layout.main_menu_button.contains(mouse) {
                Some(EscapeButtonId::MainMenu)
            } else if layout.settings_button.contains(mouse) {
                Some(EscapeButtonId::Settings)
            } else {
                None
            };
        }

        let mut action = EscapeMenuAction::None;
        if is_mouse_button_released(MouseButton::Left) {
            if let Some(pressed_id) = self.pressed.take() {
                match pressed_id {
                    EscapeButtonId::MainMenu if layout.main_menu_button.contains(mouse) => {
                        self.dismiss();
                        action = EscapeMenuAction::MainMenu;
                    }
                    EscapeButtonId::Settings if layout.settings_button.contains(mouse) => {
                        self.dismiss();
                        action = EscapeMenuAction::OpenSettings;
                    }
                    _ => {}
                }
            }
        }

        if !is_mouse_button_down(MouseButton::Left) && !is_mouse_button_released(MouseButton::Left) {
            self.pressed = None;
        }

        EscapeMenuOutcome {
            is_open: self.is_open,
            just_opened: false,
            consumes_world_input: true,
            action,
        }
    }

    pub fn draw(&self) {
        if !self.is_open {
            return;
        }

        let sw = screen_width();
        let sh = screen_height();
        let layout = EscapeMenuLayout::compute(sw, sh);
        let mouse = Vec2::from(mouse_position());

        let title_color = Color::new(0.92, 0.95, 1.0, 1.0);
        let accent_color = Color::new(0.36, 0.78, 0.98, 1.0);
        let muted_color = Color::new(0.72, 0.79, 0.88, 1.0);
        let border_color = Color::new(0.28, 0.42, 0.58, 0.95);

        // Dimmed modal backdrop over the paused game world.
        draw_rectangle(0.0, 0.0, sw, sh, Color::new(0.02, 0.03, 0.05, 0.58));

        let p = layout.popup;
        draw_rectangle(
            p.x + 5.0,
            p.y + 7.0,
            p.w,
            p.h,
            Color::new(0.0, 0.0, 0.0, 0.48),
        );
        draw_rectangle(p.x, p.y, p.w, p.h, Color::new(0.06, 0.085, 0.125, 0.97));
        draw_rectangle_lines(p.x, p.y, p.w, p.h, 2.0, border_color);

        // Header bar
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
        draw_text("GAME MENU", p.x + 18.0, p.y + 29.0, 20.0, title_color);

        let badge_rect = Rect::new(p.x + 136.0, p.y + 11.0, 70.0, 22.0);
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

        // Close [X] button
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

        // Option 1: Main Menu
        let mm = layout.main_menu_button;
        let mm_hovered = mm.contains(mouse);
        let mm_pressed = self.pressed == Some(EscapeButtonId::MainMenu) && mm_hovered;
        draw_rectangle(
            mm.x,
            mm.y,
            mm.w,
            mm.h,
            if mm_pressed {
                Color::new(0.12, 0.34, 0.52, 1.0)
            } else if mm_hovered {
                Color::new(0.20, 0.50, 0.74, 1.0)
            } else {
                Color::new(0.14, 0.38, 0.58, 0.96)
            },
        );
        draw_rectangle_lines(
            mm.x,
            mm.y,
            mm.w,
            mm.h,
            1.5,
            if mm_hovered {
                Color::new(0.55, 0.88, 1.0, 1.0)
            } else {
                accent_color
            },
        );
        draw_centered_text("Main Menu", mm, 19.0, title_color);

        // Option 2: Settings
        let st = layout.settings_button;
        let st_hovered = st.contains(mouse);
        let st_pressed = self.pressed == Some(EscapeButtonId::Settings) && st_hovered;
        draw_rectangle(
            st.x,
            st.y,
            st.w,
            st.h,
            if st_pressed {
                Color::new(0.08, 0.13, 0.20, 0.98)
            } else if st_hovered {
                Color::new(0.13, 0.19, 0.28, 0.95)
            } else {
                Color::new(0.09, 0.13, 0.19, 0.90)
            },
        );
        draw_rectangle_lines(
            st.x,
            st.y,
            st.w,
            st.h,
            1.2,
            if st_hovered { accent_color } else { border_color },
        );
        draw_centered_text(
            "Settings",
            st,
            18.0,
            if st_hovered { title_color } else { muted_color },
        );

        let footer_rect = Rect::new(p.x + 16.0, p.y + p.h - 32.0, p.w - 32.0, 20.0);
        draw_centered_text(
            "Esc or click outside to resume",
            footer_rect,
            13.5,
            Color::new(0.54, 0.62, 0.72, 0.90),
        );
    }
}

fn draw_centered_text(text: &str, rect: Rect, font_size: f32, color: Color) {
    let dims = measure_text(text, None, font_size as u16, 1.0);
    let x = rect.x + (rect.w - dims.width) * 0.5;
    let baseline_y = rect.y + rect.h * 0.5 + dims.offset_y - dims.height * 0.5;
    draw_text(text, x, baseline_y, font_size, color);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rects_overlap(a: Rect, b: Rect) -> bool {
        a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y
    }

    #[test]
    fn front_page_layout_contains_and_separates_buttons() {
        for (sw, sh) in [(1280.0, 800.0), (800.0, 600.0), (420.0, 460.0)] {
            let layout = FrontPageLayout::compute(sw, sh);
            assert!(layout.card.x >= 0.0 && layout.card.y >= 0.0);
            assert!(layout.card.x + layout.card.w <= sw + 0.5);
            assert!(layout.card.y + layout.card.h <= sh + 0.5);

            assert!(layout.card.contains(layout.new_game_button.point()));
            assert!(layout.card.contains(layout.continue_button.point()));
            assert!(layout.card.contains(layout.settings_button.point()));

            assert!(!rects_overlap(layout.new_game_button, layout.continue_button));
            assert!(!rects_overlap(layout.continue_button, layout.settings_button));
            assert!(!rects_overlap(layout.new_game_button, layout.settings_button));
        }
    }

    #[test]
    fn escape_menu_layout_contains_and_separates_two_options() {
        for (sw, sh) in [(1280.0, 800.0), (800.0, 600.0), (420.0, 460.0)] {
            let layout = EscapeMenuLayout::compute(sw, sh);
            assert!(layout.popup.x >= 0.0 && layout.popup.y >= 0.0);
            assert!(layout.popup.x + layout.popup.w <= sw + 0.5);
            assert!(layout.popup.y + layout.popup.h <= sh + 0.5);

            assert!(layout.popup.contains(layout.close_button.point()));
            assert!(layout.popup.contains(layout.main_menu_button.point()));
            assert!(layout.popup.contains(layout.settings_button.point()));
            assert!(!rects_overlap(layout.main_menu_button, layout.settings_button));
            assert!(!rects_overlap(layout.close_button, layout.main_menu_button));
        }

        let mut menu = EscapeMenu::new();
        assert!(!menu.is_open);
        menu.open();
        assert!(menu.is_open);
        menu.dismiss();
        assert!(!menu.is_open);
    }

    #[test]
    fn new_game_layout_places_preview_box_on_left_without_overlap() {
        let desktop = NewGameLayout::compute(1280.0, 800.0);
        // Preview box sits strictly on the left side of the config panel.
        assert!(desktop.preview_box.x + desktop.preview_box.w < desktop.config_panel.x);
        assert!(desktop.preview_box.x < 1280.0 * 0.5);
        assert!(desktop.config_panel.x > 1280.0 * 0.5);

        assert!(!rects_overlap(desktop.header, desktop.preview_box));
        assert!(!rects_overlap(desktop.header, desktop.config_panel));
        assert!(!rects_overlap(desktop.preview_box, desktop.config_panel));
        assert!(!rects_overlap(desktop.back_button, desktop.settings_button));
        assert!(!rects_overlap(desktop.seed_input, desktop.regenerate_button));
        assert!(!rects_overlap(desktop.regenerate_button, desktop.random_button));
        assert!(!rects_overlap(desktop.summary_card, desktop.start_button));

        // Map viewport lies inside preview_box.
        assert!(desktop.map_viewport.x >= desktop.preview_box.x);
        assert!(desktop.map_viewport.y >= desktop.preview_box.y);
        assert!(
            desktop.map_viewport.x + desktop.map_viewport.w
                <= desktop.preview_box.x + desktop.preview_box.w
        );
        assert!(
            desktop.map_viewport.y + desktop.map_viewport.h
                <= desktop.preview_box.y + desktop.preview_box.h
        );

        // Narrow viewport still stays non-overlapping.
        let narrow = NewGameLayout::compute(640.0, 720.0);
        assert!(!rects_overlap(narrow.preview_box, narrow.config_panel));
        assert!(!rects_overlap(narrow.regenerate_button, narrow.random_button));
        assert!(!rects_overlap(narrow.summary_card, narrow.start_button));
    }

    #[test]
    fn seed_input_box_supports_insertion_select_all_and_length_cap() {
        let mut box_ui = SeedInputBox::new(DEFAULT_SEED);
        assert_eq!(box_ui.text, DEFAULT_SEED);

        box_ui.select_all = true;
        box_ui.insert_str("cedar-42");
        assert_eq!(box_ui.text, "cedar-42");
        assert!(!box_ui.select_all);

        box_ui.backspace();
        assert_eq!(box_ui.text, "cedar-4");

        // Enforce MAX_SEED_CHARS cap cleanly across multi-char paste.
        box_ui.insert_str(&"x".repeat(64));
        assert_eq!(box_ui.text.chars().count(), MAX_SEED_CHARS);
    }

    #[test]
    fn new_game_random_seed_differs_from_current_and_preview_camera_projects_center() {
        let mut ui = NewGameUi::new(DEFAULT_SEED);
        let r1 = ui.next_random_seed(DEFAULT_SEED);
        assert_ne!(r1, DEFAULT_SEED);
        assert!(!r1.is_empty());

        let graph = RoadGraph::new_organic(crate::road_graph::hash_seed(&r1), 1);
        let logistics = LogisticsWorld::new_city(&graph);
        let layout = NewGameLayout::compute(1280.0, 800.0);
        let cam = preview_camera_for_bounds(&graph, &logistics, layout.map_viewport);
        let center_screen = world_to_viewport_screen(&cam, layout.map_viewport, cam.target);
        let expected_x = layout.map_viewport.x + layout.map_viewport.w * 0.5;
        let expected_y = layout.map_viewport.y + layout.map_viewport.h * 0.5;
        assert!((center_screen.x - expected_x).abs() < 1e-3);
        assert!((center_screen.y - expected_y).abs() < 1e-3);
    }

    #[test]
    fn front_page_tracks_save_summary_availability() {
        let mut ui = FrontPageUi::new();
        assert!(!ui.has_save());

        ui.set_save_summary(Some(SaveSummary {
            seed: "harbor-7".to_owned(),
            credits: 340,
            total_delivered: 12,
            truck_count: 2,
        }));
        assert!(ui.has_save());

        ui.set_save_summary(None);
        assert!(!ui.has_save());
    }
}
