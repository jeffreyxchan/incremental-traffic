//! Bottom-left truck licensing menu and top-down truck icons.
//!
//! Players start with the default 2-item Light Truck licensed and can unlock
//! higher-capacity trucks (such as the 4-item Box Truck and 6-item Heavy Truck)
//! here before upgrading routes and adding trucks of the new type.

use macroquad::prelude::*;

use crate::logistics::{LogisticsWorld, TruckType};

/// Frame outcome returned by [`TruckMenu::update`] for coordinating HUD pointer
/// capture and feedback in the main loop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TruckMenuOutcome {
    /// True while the pointer is over the bottom-left truck menu or interacting with its rows.
    pub consumes_mouse: bool,
    /// Non-None when the player newly licensed a truck type this frame.
    pub licensed_type: Option<TruckType>,
}

/// Screen-space geometry of the bottom-left truck licensing palette.
#[derive(Clone, Copy, Debug)]
pub struct TruckMenuLayout {
    pub compact: bool,
    pub panel: Rect,
    pub header: Rect,
    pub rows: [(TruckType, Rect, Rect, Rect); TruckType::COUNT],
    pub footer: Rect,
}

impl TruckMenuLayout {
    pub fn compute(sw: f32, sh: f32) -> Self {
        let _ = sw;
        let panel_x = 14.0;
        let panel_w = 324.0;
        let compact = sh < 690.0;

        let header_h = if compact { 26.0 } else { 30.0 };
        let pad_y = if compact { 4.0 } else { 7.0 };
        let row_h = if compact {
            32.0
        } else {
            (56.0 + (sh - 690.0) * 0.14).clamp(56.0, 68.0)
        };
        let row_gap = if compact { 4.0 } else { 6.0 };
        let footer_h = if compact { 20.0 } else { 24.0 };

        let count_f = TruckType::COUNT as f32;
        let panel_h =
            header_h + pad_y * 2.0 + count_f * row_h + (count_f - 1.0) * row_gap + footer_h;

        // Sit cleanly above the bottom controls bar (`sh - 38.0`) with a 10px margin.
        let bottom_bar_top = sh - 38.0;
        let panel_y = (bottom_bar_top - 10.0 - panel_h).max(198.0);

        let panel = Rect::new(panel_x, panel_y, panel_w, panel_h);
        let header = Rect::new(panel_x, panel_y, panel_w, header_h);

        let icon_w = if compact { 104.0 } else { 122.0 };
        let icon_h = if compact { 27.0 } else { (row_h - 10.0).clamp(44.0, 56.0) };
        let action_w = if compact { 58.0 } else { 64.0 };
        let action_h = if compact { 20.0 } else { 26.0 };

        let mut rows = [(
            TruckType::Light,
            Rect::default(),
            Rect::default(),
            Rect::default(),
        ); TruckType::COUNT];
        let mut y = panel_y + header_h + pad_y;
        for (idx, &kind) in TruckType::ALL.iter().enumerate() {
            let row_rect = Rect::new(panel_x + 8.0, y, panel_w - 16.0, row_h);
            let icon_rect = Rect::new(
                row_rect.x + 6.0,
                row_rect.y + (row_rect.h - icon_h) * 0.5,
                icon_w,
                icon_h,
            );
            let action_rect = Rect::new(
                row_rect.right() - action_w - 5.0,
                row_rect.y + (row_rect.h - action_h) * 0.5,
                action_w,
                action_h,
            );
            rows[idx] = (kind, row_rect, icon_rect, action_rect);
            y += row_h + row_gap;
        }

        let footer = Rect::new(panel_x, panel_y + panel_h - footer_h, panel_w, footer_h);

        Self {
            compact,
            panel,
            header,
            rows,
            footer,
        }
    }
}

/// Interactive bottom-left menu for inspecting and licensing truck types.
#[derive(Clone, Debug, Default)]
pub struct TruckMenu {
    pressed_type: Option<TruckType>,
    feedback_text: Option<String>,
    feedback_timer: f32,
}

impl TruckMenu {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear_transient_state(&mut self) {
        self.pressed_type = None;
    }

    pub fn reset(&mut self) {
        self.pressed_type = None;
        self.feedback_text = None;
        self.feedback_timer = 0.0;
    }

    fn set_feedback(&mut self, msg: impl Into<String>) {
        self.feedback_text = Some(msg.into());
        self.feedback_timer = 2.6;
    }

    pub fn panel_rect(&self) -> Rect {
        TruckMenuLayout::compute(screen_width(), screen_height()).panel
    }

    /// Processes pointer interactions on the bottom-left truck licensing menu.
    pub fn update(
        &mut self,
        frame_dt: f32,
        logistics: &mut LogisticsWorld,
        modal_blocking: bool,
    ) -> TruckMenuOutcome {
        if self.feedback_timer > 0.0 {
            self.feedback_timer = (self.feedback_timer - frame_dt).max(0.0);
            if self.feedback_timer <= 0.0 {
                self.feedback_text = None;
            }
        }

        if modal_blocking {
            self.clear_transient_state();
            return TruckMenuOutcome::default();
        }

        let layout = TruckMenuLayout::compute(screen_width(), screen_height());
        let mouse = Vec2::from(mouse_position());
        let over_panel = layout.panel.contains(mouse);
        let mut licensed_type = None;

        if is_mouse_button_pressed(MouseButton::Left) {
            if let Some((kind, _, _, _)) = layout.rows.iter().find(|(_, r, _, _)| r.contains(mouse))
            {
                self.pressed_type = Some(*kind);
            } else {
                self.clear_transient_state();
            }
        }

        if is_mouse_button_released(MouseButton::Left) {
            if let Some(pk) = self.pressed_type {
                if layout
                    .rows
                    .iter()
                    .any(|(k, r, _, _)| *k == pk && r.contains(mouse))
                {
                    if logistics.is_truck_licensed(pk) {
                        self.set_feedback(format!(
                            "{} holds {} items",
                            pk.short_label(),
                            pk.capacity()
                        ));
                    } else if logistics.credits < pk.license_cost() {
                        self.set_feedback(format!(
                            "Need ${} for {}",
                            pk.license_cost(),
                            pk.short_label()
                        ));
                    } else if logistics.license_truck(pk) {
                        licensed_type = Some(pk);
                        self.set_feedback(format!(
                            "Licensed {} ({} items)!",
                            pk.label(),
                            pk.capacity()
                        ));
                    }
                }
            }
            self.clear_transient_state();
        }

        if !is_mouse_button_down(MouseButton::Left) && !is_mouse_button_released(MouseButton::Left) {
            self.clear_transient_state();
        }

        TruckMenuOutcome {
            consumes_mouse: over_panel || self.pressed_type.is_some(),
            licensed_type,
        }
    }

    /// Renders the bottom-left truck licensing menu.
    pub fn draw(&self, logistics: &LogisticsWorld, modal_blocking: bool) {
        let layout = TruckMenuLayout::compute(screen_width(), screen_height());
        let mouse = if modal_blocking {
            Vec2::new(-1000.0, -1000.0)
        } else {
            Vec2::from(mouse_position())
        };
        let compact = layout.compact;

        let title_color = Color::new(0.92, 0.95, 1.0, 1.0);
        let accent_color = Color::new(0.36, 0.78, 0.98, 1.0);
        let muted_color = Color::new(0.70, 0.78, 0.88, 1.0);
        let emerald_color = Color::new(0.30, 0.96, 0.58, 1.0);
        let border_color = Color::new(0.24, 0.34, 0.46, 0.85);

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
        draw_text(
            "TRUCKS",
            hd.x + 10.0,
            hd.y + if compact { 18.0 } else { 20.0 },
            if compact { 13.5 } else { 14.0 },
            accent_color,
        );

        let count_badge = Rect::new(
            hd.x + hd.w - 46.0,
            hd.y + (hd.h - 18.0) * 0.5,
            38.0,
            18.0,
        );
        draw_rectangle(
            count_badge.x,
            count_badge.y,
            count_badge.w,
            count_badge.h,
            Color::new(0.11, 0.16, 0.24, 0.94),
        );
        draw_rectangle_lines(
            count_badge.x,
            count_badge.y,
            count_badge.w,
            count_badge.h,
            1.0,
            Color::new(0.30, 0.54, 0.76, 0.85),
        );
        draw_centered_text(
            &format!("{}/{}", logistics.licensed_truck_count(), TruckType::COUNT),
            count_badge,
            11.5,
            title_color,
        );

        // Truck rows
        for &(kind, row_rect, icon_rect, action_rect) in &layout.rows {
            let licensed = logistics.is_truck_licensed(kind);
            let affordable = !licensed && logistics.credits >= kind.license_cost();
            let hovered = row_rect.contains(mouse);
            let pressed = self.pressed_type == Some(kind) && hovered;
            let [ar, ag, ab, aa] = kind.accent_rgba();
            let kind_accent = Color::new(ar, ag, ab, aa);

            let bg = if licensed {
                if hovered {
                    Color::new(0.095, 0.145, 0.20, 0.95)
                } else {
                    Color::new(0.075, 0.112, 0.165, 0.92)
                }
            } else if pressed {
                Color::new(0.16, 0.34, 0.26, 0.96)
            } else if hovered && affordable {
                Color::new(0.11, 0.19, 0.18, 0.95)
            } else if hovered {
                Color::new(0.09, 0.12, 0.17, 0.92)
            } else {
                Color::new(0.062, 0.086, 0.128, 0.88)
            };

            let row_border = if licensed {
                Color::new(kind_accent.r, kind_accent.g, kind_accent.b, 0.65)
            } else if affordable && hovered {
                emerald_color
            } else if affordable {
                Color::new(0.28, 0.76, 0.50, 0.85)
            } else {
                Color::new(0.18, 0.25, 0.35, 0.75)
            };

            draw_rectangle(row_rect.x, row_rect.y, row_rect.w, row_rect.h, bg);
            draw_rectangle_lines(
                row_rect.x,
                row_rect.y,
                row_rect.w,
                row_rect.h,
                if licensed || (affordable && hovered) {
                    1.3
                } else {
                    1.0
                },
                row_border,
            );

            // Icon box
            draw_rectangle(
                icon_rect.x,
                icon_rect.y,
                icon_rect.w,
                icon_rect.h,
                Color::new(0.042, 0.06, 0.095, 0.98),
            );
            draw_rectangle_lines(
                icon_rect.x,
                icon_rect.y,
                icon_rect.w,
                icon_rect.h,
                1.0,
                if licensed {
                    Color::new(kind_accent.r, kind_accent.g, kind_accent.b, 0.75)
                } else {
                    Color::new(0.22, 0.30, 0.42, 0.70)
                },
            );
            draw_truck_icon(kind, icon_rect, licensed);

            let text_x = icon_rect.x + icon_rect.w + 9.0;
            let title_y = row_rect.y + row_rect.h * if compact { 0.44 } else { 0.44 };
            let sub_y = row_rect.y + row_rect.h * if compact { 0.82 } else { 0.72 };
            draw_text(
                kind.label(),
                text_x,
                title_y,
                if compact { 12.5 } else { 14.0 },
                if licensed {
                    title_color
                } else {
                    Color::new(0.84, 0.90, 0.96, 0.92)
                },
            );
            draw_text(
                &format!("Cap: {} items", kind.capacity()),
                text_x,
                sub_y,
                if compact { 11.0 } else { 12.5 },
                if licensed { kind_accent } else { muted_color },
            );

            // Right badge / license button
            let (act_bg, act_border, act_fg, act_label) = if licensed {
                (
                    Color::new(0.14, 0.46, 0.30, 0.22),
                    Color::new(0.28, 0.88, 0.56, 0.70),
                    emerald_color,
                    "Licensed".to_owned(),
                )
            } else if affordable {
                (
                    if pressed {
                        Color::new(0.20, 0.68, 0.42, 0.48)
                    } else if hovered {
                        Color::new(0.22, 0.76, 0.48, 0.36)
                    } else {
                        Color::new(0.18, 0.62, 0.38, 0.24)
                    },
                    emerald_color,
                    emerald_color,
                    format!("Buy ${}", kind.license_cost()),
                )
            } else {
                (
                    Color::new(0.10, 0.13, 0.18, 0.70),
                    Color::new(0.24, 0.30, 0.38, 0.70),
                    Color::new(0.54, 0.60, 0.68, 0.88),
                    format!("${}", kind.license_cost()),
                )
            };
            draw_rectangle(
                action_rect.x,
                action_rect.y,
                action_rect.w,
                action_rect.h,
                act_bg,
            );
            draw_rectangle_lines(
                action_rect.x,
                action_rect.y,
                action_rect.w,
                action_rect.h,
                1.1,
                act_border,
            );
            draw_centered_text(
                &act_label,
                action_rect,
                if compact { 11.0 } else { 11.5 },
                act_fg,
            );
        }

        // Compact footer
        let ft = layout.footer;
        draw_line(
            ft.x + 8.0,
            ft.y,
            ft.x + ft.w - 8.0,
            ft.y,
            1.0,
            Color::new(0.18, 0.27, 0.38, 0.65),
        );
        let footer_msg = self
            .feedback_text
            .as_deref()
            .unwrap_or("License trucks for routes");
        let footer_col = if self.feedback_text.is_some() {
            emerald_color
        } else {
            muted_color
        };
        draw_text(
            footer_msg,
            ft.x + 10.0,
            ft.y + if compact { 14.0 } else { 16.5 },
            if compact { 11.0 } else { 11.5 },
            footer_col,
        );
    }
}

/// Draws a crisp top-down articulated truck icon inside `rect`:
/// tractor cab on the right (+X) towing `kind.cargo_beds()` distinct 2-item cargo beds.
pub fn draw_truck_icon(kind: TruckType, rect: Rect, licensed: bool) {
    let cx = rect.x + rect.w * 0.5;
    let cy = rect.y + rect.h * 0.5;
    let [cr, cg, cb, _] = kind.chassis_color();
    let [ar, ag, ab, _] = kind.accent_rgba();
    let alpha = if licensed { 1.0 } else { 0.58 };
    let cab_col = Color::new(cr, cg, cb, alpha);
    let bed_frame_col = Color::new(cr * 0.80, cg * 0.82, cb * 0.86, alpha);
    let deck_col = Color::new(0.11, 0.15, 0.22, alpha);
    let outline_col = Color::new(0.12, 0.17, 0.25, alpha);
    let hitch_col = Color::new(0.42, 0.50, 0.60, alpha);
    let wheel_col = Color::new(0.05, 0.07, 0.10, alpha);
    let pip_col = Color::new(ar, ag, ab, alpha);

    // Scale meters -> UI pixels so Heavy (3 beds = 12.75m) fills the doubled icon width cleanly.
    let scale = ((rect.w - 10.0) / TruckType::Heavy.length()).max(2.4);
    let total_w = kind.length() * scale;
    let start_x = cx - total_w * 0.5;
    let beds = kind.cargo_beds();

    let cab_w = (TruckType::CAB_LENGTH * scale).max(7.5);
    let bed_w = (TruckType::BED_LENGTH * scale).max(8.5);
    let gap_w = ((total_w - cab_w - beds as f32 * bed_w) / beds as f32).max(2.0);

    let bed_h = (rect.h * 0.58).min(bed_w * 0.96).clamp(11.0, 29.0);
    let cab_h = (bed_h * 0.90).max(9.5);
    let hitch_h = (bed_h * 0.22).max(2.4);
    let wheel_protrude = (bed_h * 0.12).clamp(1.3, 3.0);

    // Draw trailers/cargo beds from rear (left) to front (right), each with tires, deck & 2 items.
    let mut cursor_x = start_x;
    for _ in 0..beds {
        let bx = cursor_x;
        let by = cy - bed_h * 0.5;

        // Twin rear axle tires peeking outside the trailer rails
        let wheel_w = (bed_w * 0.22).clamp(2.2, 6.2);
        for &wx_frac in &[0.24f32, 0.68f32] {
            let wx = bx + bed_w * wx_frac - wheel_w * 0.5;
            draw_rectangle(wx, by - wheel_protrude, wheel_w, wheel_protrude + 1.5, wheel_col);
            draw_rectangle(
                wx,
                by + bed_h - 1.5,
                wheel_w,
                wheel_protrude + 1.5,
                wheel_col,
            );
        }

        // Steel drawbar / coupler leading forward toward the next segment
        draw_rectangle(
            bx + bed_w - 0.5,
            cy - hitch_h * 0.5,
            gap_w + 1.4,
            hitch_h,
            hitch_col,
        );

        // Cargo bed outer frame & recessed cargo deck
        draw_rectangle(bx, by, bed_w, bed_h, bed_frame_col);
        draw_rectangle_lines(bx, by, bed_w, bed_h, 1.2, outline_col);
        let inset = (bed_h * 0.13).clamp(1.8, 3.2);
        if bed_w > inset * 2.0 + 1.0 && bed_h > inset * 2.0 + 1.0 {
            draw_rectangle(
                bx + inset,
                by + inset,
                bed_w - inset * 2.0,
                bed_h - inset * 2.0,
                deck_col,
            );
        }

        // Two distinct cargo items held inside this bed
        let item_r = (bed_h * 0.21).clamp(1.9, 5.2);
        for &fx in &[0.31f32, 0.69f32] {
            let ix = bx + bed_w * fx;
            draw_circle(ix, cy, item_r, pip_col);
            draw_circle(
                ix - item_r * 0.22,
                cy - item_r * 0.22,
                item_r * 0.36,
                Color::new(1.0, 1.0, 1.0, 0.38 * alpha),
            );
        }

        cursor_x += bed_w + gap_w;
    }

    // Front tractor cab (nose toward +X)
    let cab_x = cursor_x;
    let cab_y = cy - cab_h * 0.5;
    let wheel_w = (cab_w * 0.26).clamp(2.4, 5.8);
    // Steer tires near front axle
    let steer_x = cab_x + cab_w * 0.60;
    draw_rectangle(
        steer_x,
        cab_y - wheel_protrude,
        wheel_w,
        wheel_protrude + 1.5,
        wheel_col,
    );
    draw_rectangle(
        steer_x,
        cab_y + cab_h - 1.5,
        wheel_w,
        wheel_protrude + 1.5,
        wheel_col,
    );

    // Side mirrors protruding outward near the windshield pillars
    let mirror_x = cab_x + cab_w * 0.55;
    let mirror_w = (cab_w * 0.11).clamp(1.5, 2.5);
    let mirror_h = (wheel_protrude * 1.15).clamp(1.8, 3.2);
    draw_rectangle(mirror_x, cab_y - mirror_h + 0.3, mirror_w, mirror_h, outline_col);
    draw_rectangle(mirror_x, cab_y + cab_h - 0.3, mirror_w, mirror_h, outline_col);

    // Cab chassis + metallic front bumper/grille
    draw_rectangle(cab_x, cab_y, cab_w, cab_h, cab_col);
    draw_rectangle_lines(cab_x, cab_y, cab_w, cab_h, 1.2, outline_col);
    let bumper_w = (cab_w * 0.11).clamp(1.5, 2.6);
    draw_rectangle(
        cab_x + cab_w - bumper_w,
        cab_y + 1.5,
        bumper_w + 0.3,
        cab_h - 3.0,
        Color::new(0.76, 0.84, 0.92, alpha),
    );
    // Twin warm headlights at +X nose corners
    let hl_w = (cab_w * 0.11).clamp(1.4, 2.4);
    let hl_h = (cab_h * 0.17).clamp(1.8, 3.6);
    let hl_col = Color::new(1.0, 0.92, 0.55, alpha);
    draw_rectangle(cab_x + cab_w - hl_w, cab_y + 1.5, hl_w + 0.2, hl_h, hl_col);
    draw_rectangle(
        cab_x + cab_w - hl_w,
        cab_y + cab_h - hl_h - 1.5,
        hl_w + 0.2,
        hl_h,
        hl_col,
    );

    // Tinted panoramic windshield + sleeper roof seam
    let ws_w = (cab_w * 0.26).max(2.2);
    let ws_h = cab_h * 0.72;
    let ws_inset = (cab_w * 0.14).max(2.0);
    draw_rectangle(
        cab_x + cab_w - ws_w - ws_inset,
        cy - ws_h * 0.5,
        ws_w,
        ws_h,
        Color::new(0.08, 0.14, 0.22, alpha),
    );
    let roof_x = cab_x + (cab_w * 0.14).max(1.8);
    draw_rectangle(
        roof_x,
        cy - (cab_h * 0.44) * 0.5,
        (cab_w * 0.28).max(2.2),
        cab_h * 0.44,
        Color::new(ar, ag, ab, 0.68 * alpha),
    );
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
    use crate::intersection_menu::IntersectionMenuLayout;

    fn rects_overlap(a: Rect, b: Rect) -> bool {
        a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y
    }

    #[test]
    fn truck_menu_layout_fits_bottom_left_without_overlapping_intersection_menu() {
        for (sw, sh) in [(1280.0_f32, 800.0_f32), (900.0_f32, 600.0_f32), (800.0_f32, 600.0_f32)] {
            let tm = TruckMenuLayout::compute(sw, sh);
            let im = IntersectionMenuLayout::compute(sw, sh);
            let bottom_bar_y = sh - 38.0;

            assert!(tm.panel.x >= 0.0 && tm.panel.y >= 198.0);
            assert!(tm.panel.bottom() <= bottom_bar_y - 4.0);
            assert!(!rects_overlap(tm.panel, im.panel));
            assert!(!rects_overlap(tm.header, tm.footer));

            let types: Vec<TruckType> = tm.rows.iter().map(|(t, _, _, _)| *t).collect();
            assert_eq!(types, TruckType::ALL);

            for (idx, (_, row, icon, action)) in tm.rows.iter().enumerate() {
                assert!(tm.panel.contains(Vec2::new(row.x + 1.0, row.y + 1.0)));
                assert!(tm
                    .panel
                    .contains(Vec2::new(row.right() - 1.0, row.bottom() - 1.0)));
                assert!(row.contains(Vec2::new(icon.x + 1.0, icon.y + 1.0)));
                assert!(row.contains(Vec2::new(action.x + 1.0, action.y + 1.0)));
                assert!(icon.right() < action.x);
                assert!(!rects_overlap(*row, tm.header));
                assert!(!rects_overlap(*row, tm.footer));
                for (other_idx, (_, other_row, _, _)) in tm.rows.iter().enumerate() {
                    if idx != other_idx {
                        assert!(!rects_overlap(*row, *other_row));
                    }
                }
            }
        }
    }
}
