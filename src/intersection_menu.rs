//! Left-side intersection rule selector menu and vector icons.
//!
//! Players pick one of the 3 intersection upgrades (`Yield`, `Traffic Light`,
//! `Roundabout`) from the side palette, then apply them on the map. Removing an
//! upgrade returns the intersection to an All-Way Stop.

use macroquad::prelude::*;

use crate::road_graph::{NodeId, TrafficRuleKind};

/// Frame outcome returned by [`IntersectionMenu::update`] for coordinating HUD pointer
/// capture and `Esc` tool-clearing precedence in the main loop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntersectionMenuOutcome {
    /// True while the pointer is over the left menu or interacting with one of its buttons.
    pub consumes_mouse: bool,
    /// True if pressing `Esc` cleared an active tool (preventing Escape Menu from opening).
    pub consumed_escape: bool,
}

/// Screen-space geometry of the left-side intersection tool palette.
#[derive(Clone, Copy, Debug)]
pub struct IntersectionMenuLayout {
    pub panel: Rect,
    pub header: Rect,
    pub clear_button: Rect,
    pub rows: [(TrafficRuleKind, Rect, Rect); 3],
    pub footer: Rect,
}

impl IntersectionMenuLayout {
    pub fn compute(sw: f32, sh: f32) -> Self {
        let _ = sw;
        let panel_x = 14.0;
        // Anchor stably below the expanded top-left telemetry card (14 + 174 = 188)
        // so hover hints in the top-left HUD never cause the side menu to jump.
        let panel_y = 198.0;
        let panel_w = 224.0;

        let header_h = 30.0;
        let pad_y = 7.0;
        let row_gap = 6.0;
        let footer_h = 26.0;

        let truck_top = crate::truck_menu::TruckMenuLayout::compute(sw, sh).panel.y;
        let max_bottom = (truck_top - 10.0).min(sh - 46.0).max(panel_y + 184.0);
        let available_h = (max_bottom - panel_y).max(184.0);
        let row_h = ((available_h - header_h - pad_y * 2.0 - footer_h - 2.0 * row_gap) / 3.0)
            .clamp(34.0, 48.0);
        let panel_h = header_h + pad_y * 2.0 + 3.0 * row_h + 2.0 * row_gap + footer_h;

        let panel = Rect::new(panel_x, panel_y, panel_w, panel_h);
        let header = Rect::new(panel_x, panel_y, panel_w, header_h);
        let clear_button = Rect::new(panel_x + panel_w - 54.0, panel_y + 5.0, 46.0, 20.0);

        let icon_size = (row_h - 12.0).clamp(24.0, 34.0);
        let mut rows = [(TrafficRuleKind::Yield, Rect::default(), Rect::default()); 3];
        let mut y = panel_y + header_h + pad_y;
        for (idx, &kind) in TrafficRuleKind::UPGRADE_TOOLS.iter().enumerate() {
            let row_rect = Rect::new(panel_x + 8.0, y, panel_w - 16.0, row_h);
            let icon_rect = Rect::new(
                row_rect.x + 8.0,
                row_rect.y + (row_rect.h - icon_size) * 0.5,
                icon_size,
                icon_size,
            );
            rows[idx] = (kind, row_rect, icon_rect);
            y += row_h + row_gap;
        }

        let footer = Rect::new(panel_x, panel_y + panel_h - footer_h, panel_w, footer_h);

        Self {
            panel,
            header,
            clear_button,
            rows,
            footer,
        }
    }
}

/// Interactive left-side palette for selecting and applying intersection upgrades.
#[derive(Clone, Debug, Default)]
pub struct IntersectionMenu {
    pub selected_tool: Option<TrafficRuleKind>,
    /// Set after clicking a 3-way intersection with the Yield tool while waiting
    /// for the player to click the specific street arm that must yield.
    pub pending_yield_node: Option<NodeId>,
    pressed_tool: Option<TrafficRuleKind>,
    pressed_clear: bool,
}

/// Returns whether `kind` can be selected and placed at `world_level`.
///
/// In World Level 1 only Yield intersections are selectable in the palette;
/// from World Level 2 onward all four intersection types are unlocked.
pub fn is_rule_unlocked(kind: TrafficRuleKind, world_level: u32) -> bool {
    world_level >= 2 || kind == TrafficRuleKind::Yield
}

impl IntersectionMenu {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear_transient_state(&mut self) {
        self.pressed_tool = None;
        self.pressed_clear = false;
    }

    pub fn clear_tool(&mut self) {
        self.selected_tool = None;
        self.pending_yield_node = None;
        self.clear_transient_state();
    }

    pub fn dismiss(&mut self) {
        self.clear_tool();
    }

    /// Clears `selected_tool` and any transient press if the rule is locked at `world_level`.
    pub fn sanitize_selection_for_level(&mut self, world_level: u32) {
        if let Some(kind) = self.selected_tool {
            if !is_rule_unlocked(kind, world_level) {
                self.selected_tool = None;
                self.pending_yield_node = None;
            }
        }
        if let Some(pk) = self.pressed_tool {
            if !is_rule_unlocked(pk, world_level) {
                self.pressed_tool = None;
            }
        }
    }

    /// Selects `kind`, or toggles it off if it is already the active tool.
    pub fn select_or_toggle(&mut self, kind: TrafficRuleKind) {
        self.pending_yield_node = None;
        if self.selected_tool == Some(kind) {
            self.selected_tool = None;
        } else {
            self.selected_tool = Some(kind);
        }
    }

    /// Selects or toggles `kind` only if unlocked at `world_level`.
    pub fn select_or_toggle_for_level(&mut self, kind: TrafficRuleKind, world_level: u32) -> bool {
        if !is_rule_unlocked(kind, world_level) {
            return false;
        }
        self.select_or_toggle(kind);
        true
    }

    pub fn panel_rect(&self) -> Rect {
        IntersectionMenuLayout::compute(screen_width(), screen_height()).panel
    }

    /// Processes pointer interactions on the left-side palette and `Esc` tool clearing.
    pub fn update(&mut self, modal_blocking: bool, world_level: u32) -> IntersectionMenuOutcome {
        self.sanitize_selection_for_level(world_level);
        if modal_blocking {
            self.clear_transient_state();
            return IntersectionMenuOutcome::default();
        }

        if is_key_pressed(KeyCode::Escape) {
            if self.pending_yield_node.take().is_some() {
                self.clear_transient_state();
                return IntersectionMenuOutcome {
                    consumes_mouse: false,
                    consumed_escape: true,
                };
            }
            if self.selected_tool.is_some() {
                self.clear_tool();
                return IntersectionMenuOutcome {
                    consumes_mouse: false,
                    consumed_escape: true,
                };
            }
        }

        let layout = IntersectionMenuLayout::compute(screen_width(), screen_height());
        let mouse = Vec2::from(mouse_position());
        let over_panel = layout.panel.contains(mouse);

        if is_mouse_button_pressed(MouseButton::Left) {
            if self.selected_tool.is_some() && layout.clear_button.contains(mouse) {
                self.pressed_clear = true;
                self.pressed_tool = None;
            } else if let Some((kind, _, _)) =
                layout.rows.iter().find(|(_, r, _)| r.contains(mouse))
            {
                if is_rule_unlocked(*kind, world_level) {
                    self.pressed_tool = Some(*kind);
                } else {
                    self.pressed_tool = None;
                }
                self.pressed_clear = false;
            } else {
                self.clear_transient_state();
            }
        }

        if is_mouse_button_released(MouseButton::Left) {
            if self.pressed_clear && self.selected_tool.is_some() && layout.clear_button.contains(mouse)
            {
                self.selected_tool = None;
                self.pending_yield_node = None;
            } else if let Some(pk) = self.pressed_tool {
                if layout
                    .rows
                    .iter()
                    .any(|(k, r, _)| *k == pk && r.contains(mouse))
                {
                    self.select_or_toggle_for_level(pk, world_level);
                }
            }
            self.clear_transient_state();
        }

        if !is_mouse_button_down(MouseButton::Left) && !is_mouse_button_released(MouseButton::Left) {
            self.clear_transient_state();
        }

        IntersectionMenuOutcome {
            consumes_mouse: over_panel || self.pressed_tool.is_some() || self.pressed_clear,
            consumed_escape: false,
        }
    }

    /// Renders the left-side intersection tool palette with icons and active selection state.
    pub fn draw(&self, modal_blocking: bool, world_level: u32) {
        let layout = IntersectionMenuLayout::compute(screen_width(), screen_height());
        let mouse = if modal_blocking {
            Vec2::new(-1000.0, -1000.0)
        } else {
            Vec2::from(mouse_position())
        };

        let title_color = Color::new(0.92, 0.95, 1.0, 1.0);
        let accent_color = Color::new(0.36, 0.78, 0.98, 1.0);
        let muted_color = Color::new(0.70, 0.78, 0.88, 1.0);
        let border_color = Color::new(0.24, 0.34, 0.46, 0.85);
        let active_tool = self
            .selected_tool
            .filter(|&kind| is_rule_unlocked(kind, world_level));

        let p = layout.panel;
        draw_rectangle(p.x, p.y, p.w, p.h, Color::new(0.05, 0.07, 0.10, 0.88));
        draw_rectangle_lines(p.x, p.y, p.w, p.h, 1.5, border_color);

        // Header strip
        let hd = layout.header;
        draw_rectangle(
            hd.x + 1.0,
            hd.y + 1.0,
            hd.w - 2.0,
            hd.h - 1.0,
            Color::new(0.075, 0.108, 0.16, 0.96),
        );
        draw_line(
            hd.x,
            hd.y + hd.h,
            hd.x + hd.w,
            hd.y + hd.h,
            1.0,
            Color::new(0.20, 0.30, 0.42, 0.75),
        );
        draw_text("INTERSECTIONS", hd.x + 10.0, hd.y + 20.0, 14.0, accent_color);

        if active_tool.is_some() {
            let cb = layout.clear_button;
            let cb_hovered = cb.contains(mouse);
            let cb_pressed = self.pressed_clear && cb_hovered;
            draw_rectangle(
                cb.x,
                cb.y,
                cb.w,
                cb.h,
                if cb_pressed {
                    Color::new(0.24, 0.36, 0.50, 0.95)
                } else if cb_hovered {
                    Color::new(0.18, 0.28, 0.40, 0.95)
                } else {
                    Color::new(0.11, 0.16, 0.24, 0.90)
                },
            );
            draw_rectangle_lines(
                cb.x,
                cb.y,
                cb.w,
                cb.h,
                1.0,
                if cb_hovered { accent_color } else { border_color },
            );
            draw_centered_text(
                "Clear",
                cb,
                12.5,
                if cb_hovered { title_color } else { muted_color },
            );
        } else if world_level <= 1 {
            let badge = Rect::new(hd.x + hd.w - 46.0, hd.y + 6.0, 38.0, 18.0);
            draw_rectangle(
                badge.x,
                badge.y,
                badge.w,
                badge.h,
                Color::new(0.16, 0.13, 0.06, 0.95),
            );
            draw_rectangle_lines(
                badge.x,
                badge.y,
                badge.w,
                badge.h,
                1.0,
                Color::new(0.76, 0.58, 0.22, 0.85),
            );
            draw_centered_text(
                "LV 1",
                badge,
                11.5,
                Color::new(0.96, 0.80, 0.38, 0.98),
            );
        }

        // 3 intersection tool rows (only Yield is unlocked in Level 1)
        for &(kind, row_rect, icon_rect) in &layout.rows {
            let unlocked = is_rule_unlocked(kind, world_level);
            let selected = unlocked && self.selected_tool == Some(kind);
            let hovered = unlocked && row_rect.contains(mouse);
            let pressed = unlocked && self.pressed_tool == Some(kind) && hovered;
            let kind_accent = rule_accent_color(kind);

            let bg = if !unlocked {
                Color::new(0.055, 0.072, 0.105, 0.82)
            } else if pressed {
                Color::new(
                    kind_accent.r * 0.24,
                    kind_accent.g * 0.28,
                    kind_accent.b * 0.34,
                    0.96,
                )
            } else if selected {
                Color::new(
                    kind_accent.r * 0.18,
                    kind_accent.g * 0.22,
                    kind_accent.b * 0.28,
                    0.96,
                )
            } else if hovered {
                Color::new(0.105, 0.15, 0.22, 0.95)
            } else {
                Color::new(0.078, 0.11, 0.162, 0.92)
            };

            let row_border = if !unlocked {
                Color::new(0.16, 0.21, 0.29, 0.65)
            } else if selected {
                kind_accent
            } else if hovered {
                Color::new(0.36, 0.54, 0.74, 0.92)
            } else {
                Color::new(0.19, 0.28, 0.40, 0.80)
            };

            draw_rectangle(row_rect.x, row_rect.y, row_rect.w, row_rect.h, bg);
            draw_rectangle_lines(
                row_rect.x,
                row_rect.y,
                row_rect.w,
                row_rect.h,
                if selected { 1.6 } else { 1.0 },
                row_border,
            );

            if selected {
                draw_rectangle(
                    row_rect.x + 1.0,
                    row_rect.y + 1.0,
                    3.5,
                    row_rect.h - 2.0,
                    kind_accent,
                );
            }

            // Icon container frame + custom top-down icon
            draw_rectangle(
                icon_rect.x,
                icon_rect.y,
                icon_rect.w,
                icon_rect.h,
                if unlocked {
                    Color::new(0.045, 0.065, 0.10, 0.98)
                } else {
                    Color::new(0.04, 0.055, 0.085, 0.86)
                },
            );
            draw_rectangle_lines(
                icon_rect.x,
                icon_rect.y,
                icon_rect.w,
                icon_rect.h,
                1.0,
                if !unlocked {
                    Color::new(0.17, 0.22, 0.30, 0.55)
                } else if selected {
                    Color::new(kind_accent.r, kind_accent.g, kind_accent.b, 0.75)
                } else {
                    Color::new(0.22, 0.32, 0.44, 0.75)
                },
            );
            draw_intersection_icon(kind, icon_rect);
            if !unlocked {
                draw_rectangle(
                    icon_rect.x + 1.0,
                    icon_rect.y + 1.0,
                    icon_rect.w - 2.0,
                    icon_rect.h - 2.0,
                    Color::new(0.04, 0.055, 0.085, 0.58),
                );
            }

            let text_x = icon_rect.x + icon_rect.w + 10.0;
            let label_y = row_rect.y + row_rect.h * 0.44;
            let sub_y = row_rect.y + row_rect.h * 0.79;
            draw_text(
                kind.label(),
                text_x,
                label_y,
                15.0,
                if !unlocked {
                    Color::new(0.50, 0.57, 0.66, 0.88)
                } else if selected || hovered {
                    title_color
                } else {
                    Color::new(0.86, 0.91, 0.97, 1.0)
                },
            );
            if unlocked {
                draw_text(
                    rule_subtitle(kind),
                    text_x,
                    sub_y,
                    12.5,
                    if selected { kind_accent } else { muted_color },
                );
            } else {
                draw_text(
                    "Locked (Level 2)",
                    text_x,
                    sub_y,
                    12.0,
                    Color::new(0.46, 0.54, 0.64, 0.88),
                );
                let lock_pill = Rect::new(row_rect.x + row_rect.w - 44.0, row_rect.y + 7.0, 37.0, 15.0);
                draw_rectangle(
                    lock_pill.x,
                    lock_pill.y,
                    lock_pill.w,
                    lock_pill.h,
                    Color::new(0.13, 0.17, 0.24, 0.92),
                );
                draw_rectangle_lines(
                    lock_pill.x,
                    lock_pill.y,
                    lock_pill.w,
                    lock_pill.h,
                    1.0,
                    Color::new(0.28, 0.35, 0.46, 0.80),
                );
                draw_centered_text(
                    "LOCK",
                    lock_pill,
                    10.5,
                    Color::new(0.62, 0.70, 0.80, 0.92),
                );
            }

            if selected {
                let dot_x = row_rect.x + row_rect.w - 11.0;
                let dot_y = row_rect.y + row_rect.h * 0.5;
                draw_circle(dot_x, dot_y, 3.8, kind_accent);
            }
        }

        // Compact footer hint
        let ft = layout.footer;
        draw_line(
            ft.x + 8.0,
            ft.y,
            ft.x + ft.w - 8.0,
            ft.y,
            1.0,
            Color::new(0.18, 0.27, 0.38, 0.65),
        );
        let (footer_msg, footer_col) = if active_tool == Some(TrafficRuleKind::Yield) {
            if self.pending_yield_node.is_some() {
                (
                    "Click yielding street (Esc)".to_owned(),
                    rule_accent_color(TrafficRuleKind::Yield),
                )
            } else {
                (
                    "Click street or node (Esc)".to_owned(),
                    rule_accent_color(TrafficRuleKind::Yield),
                )
            }
        } else if let Some(kind) = active_tool {
            (
                format!("Click node -> {} (Esc)", kind.label()),
                rule_accent_color(kind),
            )
        } else if world_level <= 1 {
            (
                "Yield only (Lv 2 unlocks all)".to_owned(),
                Color::new(0.92, 0.74, 0.34, 0.96),
            )
        } else {
            ("Click upgrade, or inspect node".to_owned(), muted_color)
        };
        draw_text(&footer_msg, ft.x + 10.0, ft.y + 17.0, 12.0, footer_col);
    }

    /// Draws a lightweight cursor badge while an intersection placement tool is active over the map.
    pub fn draw_cursor_badge(
        &self,
        hovered_node_rule: Option<TrafficRuleKind>,
        hovered_supports_yield: bool,
        hovered_is_four_way: bool,
        hovered_yield_arm: bool,
        show: bool,
    ) {
        if !show {
            return;
        }
        let Some(kind) = self.selected_tool else {
            return;
        };

        let mouse = Vec2::from(mouse_position());
        let accent = rule_accent_color(kind);
        let (label, text_col, border_col) = if kind == TrafficRuleKind::Yield {
            if hovered_yield_arm {
                (
                    if hovered_is_four_way {
                        "Yield cross-street".to_owned()
                    } else {
                        "Yield this street".to_owned()
                    },
                    Color::new(0.95, 0.98, 1.0, 1.0),
                    accent,
                )
            } else if self.pending_yield_node.is_some() {
                (
                    "Click street to yield".to_owned(),
                    Color::new(0.95, 0.98, 1.0, 1.0),
                    accent,
                )
            } else if hovered_node_rule.is_some() && !hovered_supports_yield {
                (
                    "3-way or 4-way only".to_owned(),
                    Color::new(0.98, 0.56, 0.56, 1.0),
                    Color::new(0.90, 0.32, 0.32, 0.90),
                )
            } else if hovered_supports_yield {
                (
                    "Click node or street".to_owned(),
                    Color::new(0.95, 0.98, 1.0, 1.0),
                    accent,
                )
            } else {
                (
                    "Yield (click street/node)".to_owned(),
                    Color::new(0.92, 0.96, 1.0, 1.0),
                    accent,
                )
            }
        } else {
            match hovered_node_rule {
                Some(existing) if existing == kind => (
                    format!("Already {}", kind.label()),
                    Color::new(0.70, 0.78, 0.88, 1.0),
                    Color::new(0.36, 0.44, 0.54, 0.85),
                ),
                Some(_) => (
                    format!("Apply {}", kind.label()),
                    Color::new(0.95, 0.98, 1.0, 1.0),
                    accent,
                ),
                None => (
                    kind.label().to_owned(),
                    Color::new(0.92, 0.96, 1.0, 1.0),
                    accent,
                ),
            }
        };

        let text_w = measure_text(&label, None, 13, 1.0).width;
        let icon_s = 18.0;
        let pill_w = 8.0 + icon_s + 6.0 + text_w + 10.0;
        let pill_h = 26.0;
        let px = (mouse.x + 16.0).min((screen_width() - pill_w - 8.0).max(8.0));
        let py = (mouse.y + 16.0).min((screen_height() - pill_h - 8.0).max(8.0));

        draw_rectangle(px, py, pill_w, pill_h, Color::new(0.05, 0.075, 0.11, 0.92));
        draw_rectangle_lines(px, py, pill_w, pill_h, 1.2, border_col);

        let icon_rect = Rect::new(px + 5.0, py + (pill_h - icon_s) * 0.5, icon_s, icon_s);
        draw_intersection_icon(kind, icon_rect);
        draw_text(&label, icon_rect.x + icon_s + 6.0, py + 17.5, 13.0, text_col);
    }
}

pub fn rule_accent_color(kind: TrafficRuleKind) -> Color {
    match kind {
        TrafficRuleKind::StopSign => Color::new(0.94, 0.36, 0.36, 1.0),
        TrafficRuleKind::Yield => Color::new(0.96, 0.74, 0.26, 1.0),
        TrafficRuleKind::TrafficLight => Color::new(0.28, 0.92, 0.54, 1.0),
        TrafficRuleKind::Roundabout => Color::new(0.36, 0.78, 0.98, 1.0),
    }
}

const fn rule_subtitle(kind: TrafficRuleKind) -> &'static str {
    match kind {
        TrafficRuleKind::StopSign => "All-way halt",
        TrafficRuleKind::Yield => "Street yield",
        TrafficRuleKind::TrafficLight => "2-phase signal",
        TrafficRuleKind::Roundabout => "Center island",
    }
}

/// Draws a crisp top-down vector icon for `kind` inside `rect`.
pub fn draw_intersection_icon(kind: TrafficRuleKind, rect: Rect) {
    let cx = rect.x + rect.w * 0.5;
    let cy = rect.y + rect.h * 0.5;
    let r = rect.w.min(rect.h) * 0.5;

    match kind {
        TrafficRuleKind::StopSign => {
            draw_poly(cx, cy, 8, r * 0.78, 22.5, Color::new(0.84, 0.21, 0.22, 1.0));
            draw_poly_lines(
                cx,
                cy,
                8,
                r * 0.66,
                22.5,
                (r * 0.10).max(1.0),
                Color::new(0.96, 0.97, 0.99, 0.95),
            );
            draw_circle(cx, cy, (r * 0.18).max(2.0), Color::new(0.96, 0.97, 0.99, 0.95));
        }
        TrafficRuleKind::Yield => {
            let top_y = cy - r * 0.52;
            let bot_y = cy + r * 0.66;
            let half_w = r * 0.72;
            let v1 = Vec2::new(cx - half_w, top_y);
            let v2 = Vec2::new(cx + half_w, top_y);
            let v3 = Vec2::new(cx, bot_y);
            draw_triangle(v1, v2, v3, Color::new(0.90, 0.68, 0.22, 1.0));

            let centroid = Vec2::new(cx, (top_y * 2.0 + bot_y) / 3.0);
            let inner = 0.46;
            draw_triangle(
                centroid + (v1 - centroid) * inner,
                centroid + (v2 - centroid) * inner,
                centroid + (v3 - centroid) * inner,
                Color::new(0.05, 0.075, 0.11, 1.0),
            );
            draw_triangle_lines(v1, v2, v3, 1.2, Color::new(0.98, 0.82, 0.36, 0.95));
        }
        TrafficRuleKind::TrafficLight => {
            let box_w = (r * 0.84).max(8.0);
            let box_h = (r * 1.56).max(14.0);
            let bx = cx - box_w * 0.5;
            let by = cy - box_h * 0.5;
            draw_rectangle(bx, by, box_w, box_h, Color::new(0.08, 0.10, 0.14, 1.0));
            draw_rectangle_lines(
                bx,
                by,
                box_w,
                box_h,
                1.0,
                Color::new(0.45, 0.55, 0.68, 0.95),
            );
            let lens_r = (box_w * 0.28).max(1.8);
            let dy = box_h * 0.28;
            draw_circle(cx, cy - dy, lens_r, Color::new(0.95, 0.25, 0.25, 1.0));
            draw_circle(cx, cy, lens_r, Color::new(0.98, 0.78, 0.22, 1.0));
            draw_circle(cx, cy + dy, lens_r, Color::new(0.18, 0.90, 0.48, 1.0));
        }
        TrafficRuleKind::Roundabout => {
            draw_circle(cx, cy, r * 0.80, Color::new(0.48, 0.55, 0.65, 0.95));
            draw_circle(cx, cy, r * 0.69, Color::new(0.17, 0.21, 0.27, 1.0));
            let arc_r = r * 0.48;
            let arc_t = (r * 0.11).max(1.1);
            draw_arc(
                cx,
                cy,
                10,
                arc_r,
                25.0,
                arc_t,
                120.0,
                Color::new(0.76, 0.88, 0.98, 0.85),
            );
            draw_arc(
                cx,
                cy,
                10,
                arc_r,
                205.0,
                arc_t,
                120.0,
                Color::new(0.76, 0.88, 0.98, 0.85),
            );
            draw_circle(cx, cy, r * 0.36, Color::new(0.56, 0.62, 0.70, 1.0));
            draw_circle(cx, cy, r * 0.27, Color::new(0.22, 0.52, 0.40, 1.0));
        }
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
    fn intersection_menu_layout_contains_upgrade_tools_without_all_way_stop() {
        for (sw, sh) in [(1280.0, 800.0), (800.0, 600.0), (640.0, 480.0)] {
            let layout = IntersectionMenuLayout::compute(sw, sh);
            assert!(layout.panel.x >= 0.0 && layout.panel.y >= 190.0);
            assert!(layout.panel.contains(layout.clear_button.point()));
            assert!(!rects_overlap(layout.header, layout.footer));

            let kinds: Vec<TrafficRuleKind> = layout.rows.iter().map(|(k, _, _)| *k).collect();
            assert_eq!(kinds, TrafficRuleKind::UPGRADE_TOOLS);
            assert!(!kinds.contains(&TrafficRuleKind::StopSign));

            for (idx, (_, row, icon)) in layout.rows.iter().enumerate() {
                assert!(layout.panel.contains(Vec2::new(row.x + 1.0, row.y + 1.0)));
                assert!(layout
                    .panel
                    .contains(Vec2::new(row.x + row.w - 1.0, row.y + row.h - 1.0)));
                assert!(row.contains(Vec2::new(icon.x + 1.0, icon.y + 1.0)));
                assert!(row.contains(Vec2::new(icon.x + icon.w - 1.0, icon.y + icon.h - 1.0)));
                assert!(!rects_overlap(*row, layout.header));
                assert!(!rects_overlap(*row, layout.footer));
                for (other_idx, (_, other_row, _)) in layout.rows.iter().enumerate() {
                    if idx != other_idx {
                        assert!(!rects_overlap(*row, *other_row));
                    }
                }
            }
        }
    }

    #[test]
    fn intersection_menu_selection_toggles_switches_and_clears() {
        let mut menu = IntersectionMenu::new();
        assert_eq!(menu.selected_tool, None);
        assert_eq!(menu.pending_yield_node, None);

        menu.select_or_toggle(TrafficRuleKind::Roundabout);
        assert_eq!(menu.selected_tool, Some(TrafficRuleKind::Roundabout));

        // Clicking a different rule switches directly to it and clears pending yield state.
        menu.pending_yield_node = Some(3);
        menu.select_or_toggle(TrafficRuleKind::TrafficLight);
        assert_eq!(menu.selected_tool, Some(TrafficRuleKind::TrafficLight));
        assert_eq!(menu.pending_yield_node, None);

        // Clicking the already selected rule toggles it back off.
        menu.select_or_toggle(TrafficRuleKind::TrafficLight);
        assert_eq!(menu.selected_tool, None);

        menu.select_or_toggle(TrafficRuleKind::Yield);
        menu.pending_yield_node = Some(7);
        menu.clear_tool();
        assert_eq!(menu.selected_tool, None);
        assert_eq!(menu.pending_yield_node, None);
    }

    #[test]
    fn level_one_only_unlocks_yield_while_level_two_unlocks_all_rules() {
        assert!(!is_rule_unlocked(TrafficRuleKind::StopSign, 1));
        assert!(is_rule_unlocked(TrafficRuleKind::Yield, 1));
        assert!(!is_rule_unlocked(TrafficRuleKind::TrafficLight, 1));
        assert!(!is_rule_unlocked(TrafficRuleKind::Roundabout, 1));

        for level in [2, 3, 4] {
            for &kind in TrafficRuleKind::ALL.iter() {
                assert!(
                    is_rule_unlocked(kind, level),
                    "{kind:?} should be unlocked at level {level}"
                );
            }
        }

        let mut menu = IntersectionMenu::new();
        assert!(!menu.select_or_toggle_for_level(TrafficRuleKind::StopSign, 1));
        assert!(!menu.select_or_toggle_for_level(TrafficRuleKind::TrafficLight, 1));
        assert!(!menu.select_or_toggle_for_level(TrafficRuleKind::Roundabout, 1));
        assert_eq!(menu.selected_tool, None);

        assert!(menu.select_or_toggle_for_level(TrafficRuleKind::Yield, 1));
        assert_eq!(menu.selected_tool, Some(TrafficRuleKind::Yield));

        assert!(menu.select_or_toggle_for_level(TrafficRuleKind::Roundabout, 2));
        assert_eq!(menu.selected_tool, Some(TrafficRuleKind::Roundabout));

        menu.sanitize_selection_for_level(1);
        assert_eq!(menu.selected_tool, None);
    }
}
