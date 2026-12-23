//! Dismissable World Level Unlock modal shown when expanding the map.
//!
//! While open, the simulation pauses and the player can inspect newly unlocked
//! intersection types, newly added resource chains/facilities, and updated
//! delivery targets before clicking `Continue` (or pressing `Esc` / `Enter`).

use macroquad::prelude::*;

use crate::intersection_menu::{draw_intersection_icon, rule_accent_color};
use crate::logistics::{CommodityKind, FacilityKind, LevelUnlockSummary, ProgressionGoal};
use crate::road_graph::TrafficRuleKind;

const UNLOCKED_L2_RULES: [TrafficRuleKind; 2] = [
    TrafficRuleKind::TrafficLight,
    TrafficRuleKind::Roundabout,
];

/// Frame result returned by [`LevelUnlockPopup::update`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LevelUnlockPopupOutcome {
    /// True while the modal remains open (meaning the simulation should stay paused).
    pub is_open: bool,
    /// True while the popup intercepted world input this frame (including the closing click/key).
    pub consumes_world_input: bool,
    /// True when `Esc` dismissed the popup this frame (so Escape Menu does not also open).
    pub consumed_escape: bool,
}

/// Screen-space geometry for [`LevelUnlockPopup`].
#[derive(Clone, Debug)]
pub struct LevelUnlockPopupLayout {
    pub compact: bool,
    pub backdrop: Rect,
    pub modal: Rect,
    pub header: Rect,
    pub paused_badge: Rect,
    pub close_button: Rect,
    pub region_banner: Rect,
    pub intersections_card: Option<Rect>,
    pub intersection_tiles: [(TrafficRuleKind, Rect, Rect); 2],
    pub resources_card: Rect,
    pub goals_card: Rect,
    pub footer: Rect,
    pub continue_button: Rect,
}

impl LevelUnlockPopupLayout {
    pub fn compute(sw: f32, sh: f32, summary: &LevelUnlockSummary) -> Self {
        let modal_w = (sw - 36.0).clamp(360.0, 560.0);
        let max_h = (sh - 28.0).max(360.0);
        let compact = max_h < 520.0;

        let outer_pad_x = if compact { 14.0 } else { 18.0 };
        let top_pad = if compact { 8.0 } else { 10.0 };
        let bot_pad = if compact { 8.0 } else { 10.0 };
        let gap = if compact { 7.0 } else { 10.0 };

        let header_h = if compact { 40.0 } else { 46.0 };
        let region_h = if compact { 28.0 } else { 32.0 };
        let intersections_h = if summary.unlocked_intersections {
            if compact { 70.0 } else { 86.0 }
        } else {
            0.0
        };

        let fac_rows = summary.added_facilities.len().max(1) as f32;
        let route_rows = summary.added_routes.len().max(1) as f32;
        let comm_banner_h = if summary.new_commodity.is_some() {
            if compact { 20.0 } else { 24.0 }
        } else {
            0.0
        };
        let resources_h = if compact {
            34.0 + comm_banner_h + fac_rows * 17.0 + route_rows * 16.0
        } else {
            42.0 + comm_banner_h + fac_rows * 20.0 + route_rows * 18.0
        }
        .max(if compact { 68.0 } else { 84.0 });

        let goals_h = if compact { 96.0 } else { 114.0 };
        let footer_h = if compact { 40.0 } else { 46.0 };

        let content_h = header_h
            + top_pad
            + region_h
            + gap
            + if summary.unlocked_intersections {
                intersections_h + gap
            } else {
                0.0
            }
            + resources_h
            + gap
            + goals_h
            + gap
            + footer_h
            + bot_pad;

        let modal_h = content_h.min(max_h);
        let modal_x = ((sw - modal_w) * 0.5).max(12.0);
        let modal_y = ((sh - modal_h) * 0.5).max(12.0);
        let modal = Rect::new(modal_x, modal_y, modal_w, modal_h);

        let header = Rect::new(modal.x, modal.y, modal.w, header_h);
        let close_w = if compact { 28.0 } else { 30.0 };
        let close_button = Rect::new(
            header.x + header.w - close_w - 10.0,
            header.y + (header.h - close_w) * 0.5,
            close_w,
            close_w,
        );
        let badge_w = 64.0;
        let badge_h = 20.0;
        let paused_badge = Rect::new(
            close_button.x - badge_w - 8.0,
            header.y + (header.h - badge_h) * 0.5,
            badge_w,
            badge_h,
        );

        let inner_x = modal.x + outer_pad_x;
        let inner_w = modal.w - outer_pad_x * 2.0;
        let mut cursor_y = header.y + header.h + top_pad;

        let region_banner = Rect::new(inner_x, cursor_y, inner_w, region_h);
        cursor_y += region_h + gap;

        let mut intersection_tiles =
            [(TrafficRuleKind::TrafficLight, Rect::default(), Rect::default()); 2];
        let intersections_card = if summary.unlocked_intersections {
            let card = Rect::new(inner_x, cursor_y, inner_w, intersections_h);
            let title_offset = if compact { 21.0 } else { 25.0 };
            let tile_y = card.y + title_offset;
            let tile_h = (card.h - title_offset - 7.0).max(34.0);
            let tile_gap = 10.0;
            let tile_w = (card.w - 16.0 - tile_gap) / 2.0;
            let icon_size = (tile_h - 8.0).clamp(24.0, 36.0);
            for (i, kind) in UNLOCKED_L2_RULES.into_iter().enumerate() {
                let tx = card.x + 8.0 + (i as f32) * (tile_w + tile_gap);
                let tile_rect = Rect::new(tx, tile_y, tile_w, tile_h);
                let icon_rect = Rect::new(
                    tile_rect.x + 8.0,
                    tile_rect.y + (tile_rect.h - icon_size) * 0.5,
                    icon_size,
                    icon_size,
                );
                intersection_tiles[i] = (kind, tile_rect, icon_rect);
            }
            cursor_y += intersections_h + gap;
            Some(card)
        } else {
            None
        };

        let min_goals_h = if compact { 76.0 } else { 90.0 };
        let min_resources_h = if compact { 68.0 } else { 84.0 };
        let max_resources_h =
            (modal.y + modal.h - bot_pad - footer_h - gap - min_goals_h - gap - cursor_y)
                .max(min_resources_h);
        let actual_resources_h = resources_h.min(max_resources_h);
        let resources_card = Rect::new(inner_x, cursor_y, inner_w, actual_resources_h);
        cursor_y += actual_resources_h + gap;

        // Clamp goals_h slightly if a tiny custom viewport constrains max_h.
        let remaining_before_footer =
            (modal.y + modal.h - bot_pad - footer_h - gap - cursor_y).max(min_goals_h);
        let actual_goals_h = goals_h.min(remaining_before_footer);
        let goals_card = Rect::new(inner_x, cursor_y, inner_w, actual_goals_h);

        let footer = Rect::new(modal.x, modal.y + modal.h - footer_h, modal.w, footer_h);
        let btn_w = if compact { 114.0 } else { 126.0 };
        let btn_h = if compact { 28.0 } else { 32.0 };
        let continue_button = Rect::new(
            footer.x + footer.w - btn_w - outer_pad_x,
            footer.y + (footer.h - btn_h) * 0.5,
            btn_w,
            btn_h,
        );

        Self {
            compact,
            backdrop: Rect::new(0.0, 0.0, sw, sh),
            modal,
            header,
            paused_badge,
            close_button,
            region_banner,
            intersections_card,
            intersection_tiles,
            resources_card,
            goals_card,
            footer,
            continue_button,
        }
    }
}

/// Interactive state and rendering for the World Level Unlock notification modal.
#[derive(Clone, Debug, Default)]
pub struct LevelUnlockPopup {
    summary: Option<LevelUnlockSummary>,
    pressed_close: bool,
    pressed_continue: bool,
    pressed_outside: bool,
}

impl LevelUnlockPopup {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_open(&self) -> bool {
        self.summary.is_some()
    }

    #[cfg(test)]
    pub fn current_summary(&self) -> Option<&LevelUnlockSummary> {
        self.summary.as_ref()
    }

    pub fn clear_transient_state(&mut self) {
        self.pressed_close = false;
        self.pressed_continue = false;
        self.pressed_outside = false;
    }

    pub fn open(&mut self, summary: LevelUnlockSummary) {
        self.summary = Some(summary);
        self.clear_transient_state();
    }

    pub fn dismiss(&mut self) {
        self.summary = None;
        self.clear_transient_state();
    }

    /// Processes keyboard (`Esc`, `Enter`) and pointer dismissal while open.
    pub fn update(&mut self) -> LevelUnlockPopupOutcome {
        let Some(summary) = self.summary.clone() else {
            return LevelUnlockPopupOutcome::default();
        };

        if is_key_pressed(KeyCode::Escape) {
            self.dismiss();
            return LevelUnlockPopupOutcome {
                is_open: false,
                consumes_world_input: true,
                consumed_escape: true,
            };
        }

        if is_key_pressed(KeyCode::Enter) || is_key_pressed(KeyCode::KpEnter) {
            self.dismiss();
            return LevelUnlockPopupOutcome {
                is_open: false,
                consumes_world_input: true,
                consumed_escape: false,
            };
        }

        let layout = LevelUnlockPopupLayout::compute(screen_width(), screen_height(), &summary);
        let mouse = Vec2::from(mouse_position());

        if is_mouse_button_pressed(MouseButton::Left) {
            self.pressed_close = layout.close_button.contains(mouse);
            self.pressed_continue = layout.continue_button.contains(mouse);
            self.pressed_outside = !layout.modal.contains(mouse);
        }

        if is_mouse_button_released(MouseButton::Left) {
            let dismiss_close = self.pressed_close && layout.close_button.contains(mouse);
            let dismiss_continue = self.pressed_continue && layout.continue_button.contains(mouse);
            let dismiss_outside = self.pressed_outside && !layout.modal.contains(mouse);
            if dismiss_close || dismiss_continue || dismiss_outside {
                self.dismiss();
                return LevelUnlockPopupOutcome {
                    is_open: false,
                    consumes_world_input: true,
                    consumed_escape: false,
                };
            }
            self.clear_transient_state();
        }

        if !is_mouse_button_down(MouseButton::Left) && !is_mouse_button_released(MouseButton::Left) {
            self.clear_transient_state();
        }

        LevelUnlockPopupOutcome {
            is_open: self.is_open(),
            consumes_world_input: true,
            consumed_escape: false,
        }
    }

    /// Renders the dimmed overlay and level unlock summary modal when open.
    pub fn draw(&self) {
        let Some(summary) = &self.summary else {
            return;
        };

        let layout = LevelUnlockPopupLayout::compute(screen_width(), screen_height(), summary);
        let mouse = Vec2::from(mouse_position());
        let compact = layout.compact;

        // Backdrop scrim
        draw_rectangle(
            layout.backdrop.x,
            layout.backdrop.y,
            layout.backdrop.w,
            layout.backdrop.h,
            Color::new(0.015, 0.022, 0.038, 0.72),
        );

        let m = layout.modal;
        let title_color = Color::new(0.94, 0.97, 1.0, 1.0);
        let accent_color = Color::new(0.38, 0.80, 0.99, 1.0);
        let muted_color = Color::new(0.70, 0.78, 0.88, 1.0);
        let amber_color = Color::new(0.98, 0.78, 0.30, 1.0);
        let emerald_color = Color::new(0.34, 0.90, 0.62, 1.0);
        let border_color = Color::new(0.30, 0.56, 0.82, 0.94);

        // Modal surface & accent strip
        draw_rectangle(m.x, m.y, m.w, m.h, Color::new(0.055, 0.078, 0.122, 0.98));
        draw_rectangle_lines(m.x, m.y, m.w, m.h, 1.8, border_color);

        let hd = layout.header;
        draw_rectangle(
            hd.x + 1.0,
            hd.y + 1.0,
            hd.w - 2.0,
            hd.h - 1.0,
            Color::new(0.075, 0.112, 0.178, 0.98),
        );
        draw_rectangle(hd.x + 1.0, hd.y + 1.0, hd.w - 2.0, 3.0, accent_color);
        draw_line(
            hd.x,
            hd.y + hd.h,
            hd.x + hd.w,
            hd.y + hd.h,
            1.0,
            Color::new(0.22, 0.34, 0.48, 0.85),
        );

        let header_title = format!("WORLD LEVEL {} UNLOCKED!", summary.new_level);
        draw_text(
            &header_title,
            hd.x + 16.0,
            hd.y + if compact { 26.0 } else { 30.0 },
            if compact { 17.5 } else { 20.0 },
            title_color,
        );

        // PAUSED pill
        let pb = layout.paused_badge;
        draw_rectangle(pb.x, pb.y, pb.w, pb.h, Color::new(0.22, 0.15, 0.05, 0.96));
        draw_rectangle_lines(pb.x, pb.y, pb.w, pb.h, 1.0, Color::new(0.84, 0.64, 0.22, 0.92));
        draw_centered_text("PAUSED", pb, 11.5, amber_color);

        // Close [X] button
        let cb = layout.close_button;
        let cb_hover = cb.contains(mouse);
        let cb_press = self.pressed_close && cb_hover;
        draw_rectangle(
            cb.x,
            cb.y,
            cb.w,
            cb.h,
            if cb_press {
                Color::new(0.32, 0.16, 0.18, 0.98)
            } else if cb_hover {
                Color::new(0.22, 0.14, 0.18, 0.96)
            } else {
                Color::new(0.10, 0.14, 0.22, 0.92)
            },
        );
        draw_rectangle_lines(
            cb.x,
            cb.y,
            cb.w,
            cb.h,
            1.0,
            if cb_hover {
                Color::new(0.95, 0.46, 0.46, 0.95)
            } else {
                Color::new(0.26, 0.36, 0.48, 0.85)
            },
        );
        draw_centered_text("X", cb, 14.5, title_color);

        // Region expansion banner
        let rb = layout.region_banner;
        draw_rectangle(rb.x, rb.y, rb.w, rb.h, Color::new(0.058, 0.132, 0.125, 0.92));
        draw_rectangle_lines(rb.x, rb.y, rb.w, rb.h, 1.0, Color::new(0.22, 0.62, 0.48, 0.82));
        draw_circle(rb.x + 12.0, rb.y + rb.h * 0.5, 4.0, emerald_color);
        let text_y = rb.y + rb.h * 0.5 + 4.5;
        draw_text("NEW REGION CONNECTED", rb.x + 23.0, text_y, if compact { 12.5 } else { 13.5 }, emerald_color);
        let road_stats = format!(
            "+{} intersections  |  +{} road segments",
            summary.new_nodes_count, summary.new_roads_count
        );
        let stats_font = if compact { 12.0 } else { 13.0 };
        let stats_w = measure_text(&road_stats, None, stats_font as u16, 1.0).width;
        draw_text(
            &road_stats,
            (rb.x + rb.w - stats_w - 10.0).max(rb.x + 185.0),
            text_y,
            stats_font,
            Color::new(0.84, 0.92, 0.98, 0.96),
        );

        // Intersections Unlocked card (Level 1 -> Level 2)
        if let Some(ic) = layout.intersections_card {
            draw_rectangle(ic.x, ic.y, ic.w, ic.h, Color::new(0.070, 0.100, 0.152, 0.94));
            draw_rectangle_lines(ic.x, ic.y, ic.w, ic.h, 1.0, Color::new(0.24, 0.44, 0.64, 0.85));
            draw_text(
                "INTERSECTION TYPES UNLOCKED",
                ic.x + 10.0,
                ic.y + if compact { 16.0 } else { 19.0 },
                if compact { 12.0 } else { 13.0 },
                accent_color,
            );

            for &(kind, tile_rect, icon_rect) in &layout.intersection_tiles {
                let kind_accent = rule_accent_color(kind);
                draw_rectangle(
                    tile_rect.x,
                    tile_rect.y,
                    tile_rect.w,
                    tile_rect.h,
                    Color::new(0.052, 0.075, 0.115, 0.96),
                );
                draw_rectangle_lines(
                    tile_rect.x,
                    tile_rect.y,
                    tile_rect.w,
                    tile_rect.h,
                    1.0,
                    Color::new(kind_accent.r, kind_accent.g, kind_accent.b, 0.55),
                );
                draw_rectangle(
                    icon_rect.x,
                    icon_rect.y,
                    icon_rect.w,
                    icon_rect.h,
                    Color::new(0.038, 0.055, 0.088, 0.98),
                );
                draw_intersection_icon(kind, icon_rect);

                let tx = icon_rect.x + icon_rect.w + 7.0;
                draw_text(
                    kind.label(),
                    tx,
                    tile_rect.y + tile_rect.h * 0.46,
                    if compact { 12.5 } else { 13.5 },
                    title_color,
                );
                draw_text(
                    "Unlocked",
                    tx,
                    tile_rect.y + tile_rect.h * 0.80,
                    if compact { 11.0 } else { 11.5 },
                    kind_accent,
                );
            }
        }

        // New Resources & Routes card
        let rc = layout.resources_card;
        draw_rectangle(rc.x, rc.y, rc.w, rc.h, Color::new(0.070, 0.100, 0.152, 0.94));
        draw_rectangle_lines(rc.x, rc.y, rc.w, rc.h, 1.0, Color::new(0.24, 0.36, 0.52, 0.85));
        let res_heading = if summary.new_commodity.is_some() {
            "NEW RESOURCE CHAIN & FACILITIES"
        } else {
            "NEW FACILITIES & ROUTES ADDED"
        };
        let mut ry = rc.y + if compact { 16.0 } else { 19.0 };
        draw_text(res_heading, rc.x + 10.0, ry, if compact { 12.0 } else { 13.0 }, accent_color);
        ry += if compact { 17.0 } else { 20.0 };

        if let Some(new_comm) = summary.new_commodity {
            let comm_col = commodity_color(new_comm);
            draw_commodity_glyph(new_comm, rc.x + 16.0, ry - 4.0, 5.0);
            let banner = if let Some(rec) = summary.new_recipe {
                format!(
                    "New Chain Unlocked: {} ({})!",
                    new_comm.label(),
                    rec.summary()
                )
            } else {
                format!("New Commodity Unlocked: {}s!", new_comm.label())
            };
            draw_text(
                &banner,
                rc.x + 28.0,
                ry,
                if compact { 12.5 } else { 13.5 },
                comm_col,
            );
            ry += if compact { 17.5 } else { 20.5 };
        }

        for (name, kind, comm) in &summary.added_facilities {
            draw_commodity_glyph(*comm, rc.x + 16.0, ry - 4.0, 4.2);
            let detail = match kind {
                FacilityKind::Source => {
                    format!("{name} (Source - produces {}s)", comm.label())
                }
                FacilityKind::Processor => {
                    if let Some(rec) = comm.recipe() {
                        format!("{name} (Processor - {})", rec.summary())
                    } else {
                        format!("{name} (Processor)")
                    }
                }
                FacilityKind::Destination => {
                    format!("{name} (Destination - accepts {}s)", comm.label())
                }
            };
            draw_text(
                &detail,
                rc.x + 27.0,
                ry,
                if compact { 12.0 } else { 13.0 },
                title_color,
            );
            ry += if compact { 15.5 } else { 18.0 };
        }

        let route_step = if compact { 14.5 } else { 16.5 };
        let route_font = if compact { 11.5 } else { 12.5 };
        let max_ry = rc.y + rc.h - 4.0;
        let max_route_lines = if max_ry >= ry {
            ((max_ry - ry) / route_step).floor() as usize + 1
        } else {
            0
        };
        if summary.added_routes.len() <= max_route_lines {
            for route_label in &summary.added_routes {
                draw_text(
                    &format!("Route: {route_label}"),
                    rc.x + 14.0,
                    ry,
                    route_font,
                    muted_color,
                );
                ry += route_step;
            }
        } else if max_route_lines > 0 {
            let shown = max_route_lines - 1;
            for route_label in &summary.added_routes[..shown] {
                draw_text(
                    &format!("Route: {route_label}"),
                    rc.x + 14.0,
                    ry,
                    route_font,
                    muted_color,
                );
                ry += route_step;
            }
            let remaining = summary.added_routes.len() - shown;
            draw_text(
                &format!("... +{remaining} more routes"),
                rc.x + 14.0,
                ry,
                route_font,
                muted_color,
            );
        }

        // Delivery Goals Updated card
        let gc = layout.goals_card;
        draw_rectangle(gc.x, gc.y, gc.w, gc.h, Color::new(0.070, 0.100, 0.152, 0.94));
        draw_rectangle_lines(gc.x, gc.y, gc.w, gc.h, 1.0, Color::new(0.32, 0.44, 0.62, 0.85));
        let mut gy = gc.y + if compact { 16.0 } else { 19.0 };
        draw_text(
            "DELIVERY GOALS UPDATED",
            gc.x + 10.0,
            gy,
            if compact { 12.0 } else { 13.0 },
            amber_color,
        );
        gy += if compact { 18.0 } else { 21.0 };

        let prev_text = format!(
            "Previous (Goal {}):  {}",
            summary.previous_level,
            format_goal_targets(summary.previous_goal, &summary.active_chains)
        );
        draw_text(&prev_text, gc.x + 12.0, gy, if compact { 12.0 } else { 13.0 }, muted_color);
        let met_w = measure_text("MET", None, 12, 1.0).width;
        draw_text(
            "MET",
            gc.x + gc.w - met_w - 12.0,
            gy,
            12.0,
            emerald_color,
        );
        gy += if compact { 12.0 } else { 14.0 };

        let next_box = Rect::new(gc.x + 8.0, gy, gc.w - 16.0, if compact { 25.0 } else { 29.0 });
        draw_rectangle(
            next_box.x,
            next_box.y,
            next_box.w,
            next_box.h,
            Color::new(0.088, 0.145, 0.228, 0.96),
        );
        draw_rectangle_lines(
            next_box.x,
            next_box.y,
            next_box.w,
            next_box.h,
            1.0,
            Color::new(0.36, 0.72, 0.96, 0.85),
        );
        let next_text = format!(
            "New Target (Goal {}):  {}",
            summary.new_level,
            format_goal_targets(summary.new_goal, &summary.active_chains)
        );
        let next_font = if next_text.len() > 54 {
            if compact { 11.0 } else { 12.0 }
        } else if compact {
            12.5
        } else {
            13.5
        };
        draw_text(
            &next_text,
            next_box.x + 8.0,
            next_box.y + next_box.h * 0.5 + 4.5,
            next_font,
            title_color,
        );
        gy = next_box.y + next_box.h + if compact { 15.0 } else { 18.0 };

        let delta_text = format_goal_delta(
            summary.previous_goal,
            summary.new_goal,
            &summary.active_chains,
        );
        let delta_font = if delta_text.len() > 54 {
            if compact { 11.0 } else { 11.5 }
        } else if compact {
            12.0
        } else {
            12.5
        };
        draw_text(&delta_text, gc.x + 12.0, gy, delta_font, amber_color);

        // Footer bar + Continue button
        let ft = layout.footer;
        draw_line(
            ft.x + 10.0,
            ft.y,
            ft.x + ft.w - 10.0,
            ft.y,
            1.0,
            Color::new(0.18, 0.28, 0.40, 0.75),
        );
        draw_text(
            "Paused until dismissed (Esc / Enter)",
            ft.x + 16.0,
            ft.y + ft.h * 0.5 + 4.5,
            if compact { 12.0 } else { 13.0 },
            muted_color,
        );

        let btn = layout.continue_button;
        let btn_hover = btn.contains(mouse);
        let btn_press = self.pressed_continue && btn_hover;
        draw_rectangle(
            btn.x,
            btn.y,
            btn.w,
            btn.h,
            if btn_press {
                Color::new(0.18, 0.48, 0.74, 0.98)
            } else if btn_hover {
                Color::new(0.14, 0.40, 0.64, 0.98)
            } else {
                Color::new(0.10, 0.30, 0.50, 0.96)
            },
        );
        draw_rectangle_lines(
            btn.x,
            btn.y,
            btn.w,
            btn.h,
            1.3,
            if btn_hover {
                Color::new(0.56, 0.88, 1.0, 1.0)
            } else {
                accent_color
            },
        );
        draw_centered_text(
            "Continue",
            btn,
            if compact { 14.0 } else { 15.0 },
            title_color,
        );
    }
}

fn commodity_color(kind: CommodityKind) -> Color {
    let ac = kind.accent_rgb();
    Color::new(ac[0], ac[1], ac[2], 1.0)
}

fn draw_commodity_glyph(kind: CommodityKind, cx: f32, cy: f32, radius: f32) {
    let col = commodity_color(kind);
    match kind {
        CommodityKind::Circle => draw_circle(cx, cy, radius, col),
        CommodityKind::Square => {
            draw_rectangle(cx - radius, cy - radius, radius * 2.0, radius * 2.0, col);
        }
        CommodityKind::Triangle => {
            let h = radius * 1.1;
            draw_triangle(
                Vec2::new(cx, cy - h),
                Vec2::new(cx - h, cy + h * 0.78),
                Vec2::new(cx + h, cy + h * 0.78),
                col,
            );
        }
        CommodityKind::Ring => {
            draw_circle_lines(cx, cy, radius * 0.92, (radius * 0.42).max(1.5), col);
        }
        CommodityKind::Block | CommodityKind::Engine => {
            draw_rectangle(cx - radius, cy - radius, radius * 2.0, radius * 2.0, col);
            let inner = radius * 0.45;
            draw_rectangle(
                cx - inner,
                cy - inner,
                inner * 2.0,
                inner * 2.0,
                Color::new(0.08, 0.11, 0.16, 0.95),
            );
        }
        CommodityKind::Prism | CommodityKind::Alloy => {
            draw_poly(cx, cy, 4, radius * 1.12, 0.0, col);
        }
        CommodityKind::Module | CommodityKind::Core => {
            draw_poly(cx, cy, 6, radius * 1.05, 0.0, col);
        }
        CommodityKind::Beacon | CommodityKind::Optics => {
            draw_poly(cx, cy, 4, radius * 1.18, 0.0, col);
            draw_poly(cx, cy, 4, radius * 0.86, 45.0, col);
        }
        CommodityKind::Gear | CommodityKind::Turbine | CommodityKind::Dynamo => {
            draw_poly(cx, cy, 8, radius * 1.05, 0.0, col);
            draw_circle(cx, cy, radius * 0.38, Color::new(0.08, 0.11, 0.16, 0.95));
        }
    }
}

fn chain_label_at(chains: &[CommodityKind], slot: usize) -> String {
    chains
        .get(slot)
        .map(|c| c.short_tag().to_owned())
        .unwrap_or_else(|| format!("C{}", slot + 1))
}

fn format_goal_targets(goal: ProgressionGoal, chains: &[CommodityKind]) -> String {
    let mut parts = Vec::new();
    for (i, &req) in goal.targets_per_minute.iter().enumerate() {
        if req > 0.0 {
            let tag = chains
                .get(i)
                .map(|c| c.label().to_owned())
                .unwrap_or_else(|| format!("Chain {}", i + 1));
            parts.push(format!("{req:.1} {tag}/m"));
        }
    }
    if parts.is_empty() {
        "None (Freeplay)".to_owned()
    } else {
        parts.join(" + ")
    }
}

fn format_goal_delta(
    prev: ProgressionGoal,
    next: ProgressionGoal,
    chains: &[CommodityKind],
) -> String {
    let mut parts = Vec::new();
    for i in 0..next.targets_per_minute.len() {
        let diff = next.targets_per_minute[i] - prev.targets_per_minute[i];
        if diff.abs() >= 0.05 {
            let sign = if diff >= 0.0 { "+" } else { "" };
            let tag = chain_label_at(chains, i);
            parts.push(format!("{sign}{diff:.1} {tag}/m"));
        }
    }
    if parts.is_empty() {
        "Rate targets unchanged".to_owned()
    } else {
        format!("Delta: {}", parts.join(", "))
    }
}

fn draw_centered_text(text: &str, rect: Rect, font_size: f32, color: Color) {
    let dims = measure_text(text, None, font_size as u16, 1.0);
    let tx = rect.x + (rect.w - dims.width) * 0.5;
    let ty = rect.y + (rect.h + dims.height) * 0.5 - 1.0;
    draw_text(text, tx, ty, font_size, color);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rects_overlap(a: Rect, b: Rect) -> bool {
        a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y
    }

    fn sample_summaries() -> Vec<LevelUnlockSummary> {
        vec![
            LevelUnlockSummary {
                previous_level: 1,
                new_level: 2,
                previous_goal: ProgressionGoal::from_targets([3.0, 0.0, 0.0, 0.0]),
                new_goal: ProgressionGoal::from_targets([6.0, 3.0, 0.0, 0.0]),
                active_chains: vec![CommodityKind::Circle, CommodityKind::Block],
                unlocked_intersections: true,
                new_commodity: Some(CommodityKind::Block),
                new_recipe: CommodityKind::Block.recipe(),
                added_facilities: vec![
                    (
                        "Square Farm 1".to_owned(),
                        FacilityKind::Source,
                        CommodityKind::Square,
                    ),
                    (
                        "Block Press".to_owned(),
                        FacilityKind::Processor,
                        CommodityKind::Block,
                    ),
                    (
                        "Train Station".to_owned(),
                        FacilityKind::Destination,
                        CommodityKind::Block,
                    ),
                ],
                added_routes: vec![
                    "Square Farm 1 -> Block Press".to_owned(),
                    "Block Press -> Train Station".to_owned(),
                ],
                new_nodes_count: 5,
                new_roads_count: 7,
            },
            LevelUnlockSummary {
                previous_level: 2,
                new_level: 3,
                previous_goal: ProgressionGoal::from_targets([6.0, 3.0, 0.0, 0.0]),
                new_goal: ProgressionGoal::from_targets([8.5, 4.0, 2.5, 0.0]),
                active_chains: vec![
                    CommodityKind::Circle,
                    CommodityKind::Block,
                    CommodityKind::Core,
                ],
                unlocked_intersections: false,
                new_commodity: Some(CommodityKind::Core),
                new_recipe: CommodityKind::Core.recipe(),
                added_facilities: vec![
                    (
                        "Circle Farm 3".to_owned(),
                        FacilityKind::Source,
                        CommodityKind::Circle,
                    ),
                    (
                        "Core Plant".to_owned(),
                        FacilityKind::Processor,
                        CommodityKind::Core,
                    ),
                    (
                        "Spaceport".to_owned(),
                        FacilityKind::Destination,
                        CommodityKind::Core,
                    ),
                ],
                added_routes: vec![
                    "Block Press -> Core Plant".to_owned(),
                    "Circle Farm 3 -> Core Plant".to_owned(),
                    "Core Plant -> Spaceport".to_owned(),
                ],
                new_nodes_count: 6,
                new_roads_count: 8,
            },
            LevelUnlockSummary {
                previous_level: 3,
                new_level: 4,
                previous_goal: ProgressionGoal::from_targets([8.5, 4.0, 2.5, 0.0]),
                new_goal: ProgressionGoal::from_targets([11.0, 5.5, 3.5, 2.5]),
                active_chains: vec![
                    CommodityKind::Circle,
                    CommodityKind::Block,
                    CommodityKind::Core,
                    CommodityKind::Beacon,
                ],
                unlocked_intersections: false,
                new_commodity: Some(CommodityKind::Beacon),
                new_recipe: CommodityKind::Beacon.recipe(),
                added_facilities: vec![
                    (
                        "Triangle Farm 1".to_owned(),
                        FacilityKind::Source,
                        CommodityKind::Triangle,
                    ),
                    (
                        "Beacon Lab".to_owned(),
                        FacilityKind::Processor,
                        CommodityKind::Beacon,
                    ),
                    (
                        "Harbor Port".to_owned(),
                        FacilityKind::Destination,
                        CommodityKind::Beacon,
                    ),
                ],
                added_routes: vec![
                    "Circle Farm 2 -> Beacon Lab".to_owned(),
                    "Triangle Farm 1 -> Beacon Lab".to_owned(),
                    "Beacon Lab -> Harbor Port".to_owned(),
                ],
                new_nodes_count: 4,
                new_roads_count: 6,
            },
        ]
    }

    #[test]
    fn unlock_popup_open_and_dismiss_tracks_state() {
        let mut popup = LevelUnlockPopup::new();
        assert!(!popup.is_open());

        let summaries = sample_summaries();
        popup.open(summaries[0].clone());
        assert!(popup.is_open());
        assert_eq!(popup.current_summary().unwrap().new_level, 2);

        popup.dismiss();
        assert!(!popup.is_open());
        assert!(popup.current_summary().is_none());
    }

    #[test]
    fn unlock_popup_layout_handles_many_added_routes_without_overflow() {
        let mut summary = sample_summaries().pop().unwrap();
        summary.unlocked_intersections = true;
        summary.added_routes = vec![
            "Triangle Farm 1 -> Triangle Bazaar".to_owned(),
            "Triangle Farm 2 -> Triangle Bazaar".to_owned(),
            "Triangle Farm 3 -> Triangle Bazaar".to_owned(),
            "Triangle Farm 1 -> Prism Forge".to_owned(),
            "Triangle Farm 2 -> Prism Forge".to_owned(),
            "Triangle Farm 3 -> Prism Forge".to_owned(),
            "Prism Forge -> Observatory".to_owned(),
        ];

        for (sw, sh) in [(1280.0, 800.0), (800.0, 600.0), (640.0, 480.0)] {
            let layout = LevelUnlockPopupLayout::compute(sw, sh, &summary);
            assert!(
                layout.backdrop.contains(Vec2::new(layout.modal.x + 1.0, layout.modal.y + 1.0))
                    && layout.backdrop.contains(Vec2::new(
                        layout.modal.x + layout.modal.w - 1.0,
                        layout.modal.y + layout.modal.h - 1.0
                    )),
                "modal out of screen bounds at {sw}x{sh}"
            );
            assert!(layout.resources_card.bottom() < layout.goals_card.y);
            assert!(layout.goals_card.bottom() < layout.footer.y);
            assert!(layout.footer.bottom() <= layout.modal.bottom() + 0.5);
            assert!(layout.footer.contains(Vec2::new(
                layout.continue_button.x + 1.0,
                layout.continue_button.y + 1.0
            )));
            let cards = [
                layout.header,
                layout.region_banner,
                layout.intersections_card.unwrap(),
                layout.resources_card,
                layout.goals_card,
                layout.footer,
            ];
            for (i, a) in cards.iter().enumerate() {
                assert!(
                    layout.modal.contains(Vec2::new(a.x + 1.0, a.y + 1.0))
                        && layout.modal.contains(Vec2::new(a.right() - 1.0, a.bottom() - 1.0)),
                    "card {i} outside modal at {sw}x{sh}"
                );
                for b in &cards[(i + 1)..] {
                    assert!(!rects_overlap(*a, *b), "cards overlap at {sw}x{sh}");
                }
            }
        }
    }

    #[test]
    fn unlock_popup_layout_contains_all_sections_without_overlap() {
        for summary in sample_summaries() {
            for (sw, sh) in [(1280.0, 800.0), (800.0, 600.0), (640.0, 480.0)] {
                let layout = LevelUnlockPopupLayout::compute(sw, sh, &summary);
                assert!(
                    layout.backdrop.contains(Vec2::new(layout.modal.x + 1.0, layout.modal.y + 1.0))
                        && layout.backdrop.contains(Vec2::new(
                            layout.modal.x + layout.modal.w - 1.0,
                            layout.modal.y + layout.modal.h - 1.0
                        )),
                    "modal out of screen bounds for lv {} at {sw}x{sh}",
                    summary.new_level
                );

                assert!(layout.header.contains(Vec2::new(
                    layout.close_button.x + 1.0,
                    layout.close_button.y + 1.0
                )));
                assert!(layout.header.contains(Vec2::new(
                    layout.paused_badge.x + 1.0,
                    layout.paused_badge.y + 1.0
                )));
                assert!(!rects_overlap(layout.paused_badge, layout.close_button));
                assert!(layout.footer.contains(Vec2::new(
                    layout.continue_button.x + 1.0,
                    layout.continue_button.y + 1.0
                )));

                let mut blocks = vec![
                    layout.header,
                    layout.region_banner,
                    layout.resources_card,
                    layout.goals_card,
                    layout.footer,
                ];
                if let Some(ic) = layout.intersections_card {
                    blocks.push(ic);
                    for (idx, (_, tile, icon)) in layout.intersection_tiles.iter().enumerate() {
                        assert!(ic.contains(Vec2::new(tile.x + 1.0, tile.y + 1.0)));
                        assert!(ic.contains(Vec2::new(
                            tile.x + tile.w - 1.0,
                            tile.y + tile.h - 1.0
                        )));
                        assert!(tile.contains(Vec2::new(icon.x + 1.0, icon.y + 1.0)));
                        for (other_idx, (_, other_tile, _)) in
                            layout.intersection_tiles.iter().enumerate()
                        {
                            if idx != other_idx {
                                assert!(!rects_overlap(*tile, *other_tile));
                            }
                        }
                    }
                }

                for (i, a) in blocks.iter().enumerate() {
                    assert!(
                        layout.modal.contains(Vec2::new(a.x + 0.5, a.y + 0.5))
                            && layout.modal.contains(Vec2::new(
                                a.x + a.w - 0.5,
                                a.y + a.h - 0.5
                            )),
                        "block {i} escaped modal for lv {} at {sw}x{sh}",
                        summary.new_level
                    );
                    for (j, b) in blocks.iter().enumerate() {
                        if i != j {
                            assert!(
                                !rects_overlap(*a, *b),
                                "blocks {i} and {j} overlap for lv {} at {sw}x{sh}: {a:?} vs {b:?}",
                                summary.new_level
                            );
                        }
                    }
                }
            }
        }
    }
}
