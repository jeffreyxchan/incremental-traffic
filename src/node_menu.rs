//! Interactive Source/Destination node popup menu for purchasing node upgrades
//! and adding delivery trucks to logistics routes.

use macroquad::prelude::*;

use crate::logistics::{
    CommodityKind, FacilityId, FacilityKind, LogisticsWorld, NodeUpgradeKind, RouteId,
    UpgradeOffer, BAY_TIMEOUT_SECONDS,
};
use crate::road_graph::RoadGraph;
use crate::vehicle::{TrafficSimulation, TRUCK_MAX_LOAD};

/// Frame outcome returned by [`NodeMenu::update`] so the main loop can coordinate
/// input routing and `Esc` precedence alongside [`crate::settings::SettingsMenu`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NodeMenuOutcome {
    /// True while a Source/Destination node popup is open.
    pub is_open: bool,
    /// True when the node popup consumed this frame's `Esc` or pointer input.
    pub consumes_world_input: bool,
    /// True when the node popup consumed `Esc` to dismiss itself (preventing Settings from opening).
    pub consumed_escape: bool,
}

#[derive(Clone, Debug)]
struct NodePopupLayout {
    popup: Rect,
    header_h: f32,
    close_button: Rect,
    done_button: Rect,
    stats_bar: Rect,
    upgrades_title_y: f32,
    upgrade_rows: Vec<(NodeUpgradeKind, Rect, Rect)>, // (kind, row_rect, buy_button_rect)
    routes_divider_y: f32,
    routes_title_y: f32,
    route_rows: Vec<(RouteId, Rect, Rect)>, // (route_id, card_rect, add_truck_button_rect)
    footer: Rect,
}

/// Interactive popup controller for clicking Source (Farm) and Destination (Market) nodes.
#[derive(Clone, Debug, Default)]
pub struct NodeMenu {
    pub open_facility: Option<FacilityId>,
    /// Brief status feedback message displayed in the footer (e.g. "Added Truck #2").
    feedback_text: Option<String>,
    feedback_timer: f32,
}

impl NodeMenu {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn is_open(&self) -> bool {
        self.open_facility.is_some()
    }

    pub fn open(&mut self, facility_id: FacilityId) {
        self.open_facility = Some(facility_id);
        self.feedback_text = None;
        self.feedback_timer = 0.0;
    }

    pub fn dismiss(&mut self) {
        self.open_facility = None;
        self.feedback_text = None;
        self.feedback_timer = 0.0;
    }

    fn set_feedback(&mut self, msg: impl Into<String>) {
        self.feedback_text = Some(msg.into());
        self.feedback_timer = 2.6;
    }

    /// Processes keyboard/mouse interactions for the node popup when open.
    pub fn update(
        &mut self,
        frame_dt: f32,
        graph: &mut RoadGraph,
        logistics: &mut LogisticsWorld,
        sim: &mut TrafficSimulation,
    ) -> NodeMenuOutcome {
        if self.feedback_timer > 0.0 {
            self.feedback_timer = (self.feedback_timer - frame_dt).max(0.0);
            if self.feedback_timer <= 0.0 {
                self.feedback_text = None;
            }
        }

        let Some(facility_id) = self.open_facility else {
            return NodeMenuOutcome::default();
        };

        // Esc dismisses the node popup without opening Settings.
        if is_key_pressed(KeyCode::Escape) {
            self.dismiss();
            return NodeMenuOutcome {
                is_open: false,
                consumes_world_input: true,
                consumed_escape: true,
            };
        }

        let offers = logistics.upgrade_offers(facility_id);
        let route_ids: Vec<RouteId> = logistics
            .routes_for_facility(facility_id)
            .into_iter()
            .map(|r| r.id)
            .collect();
        let layout = compute_layout(screen_width(), screen_height(), &offers, &route_ids);
        let mouse = Vec2::from(mouse_position());
        let left_pressed = is_mouse_button_pressed(MouseButton::Left);

        if left_pressed {
            // Dismiss via [X], Close button, or clicking outside the popup rectangle.
            if layout.close_button.contains(mouse)
                || layout.done_button.contains(mouse)
                || !layout.popup.contains(mouse)
            {
                self.dismiss();
                return NodeMenuOutcome {
                    is_open: false,
                    consumes_world_input: true,
                    consumed_escape: false,
                };
            }

            // Check Node Upgrade Buy buttons.
            for (kind, _, buy_btn) in &layout.upgrade_rows {
                if buy_btn.contains(mouse) {
                    if let Some(offer) = offers.iter().find(|o| o.kind == *kind) {
                        if offer.is_maxed() {
                            self.set_feedback(format!("{} is already maxed", offer.title));
                        } else if logistics.credits < offer.cost {
                            self.set_feedback(format!("Need ${} for {}", offer.cost, offer.title));
                        } else if logistics.buy_upgrade(facility_id, *kind, graph) {
                            self.set_feedback(format!("Upgraded {}!", offer.title));
                        }
                    }
                    return NodeMenuOutcome {
                        is_open: true,
                        consumes_world_input: true,
                        consumed_escape: false,
                    };
                }
            }

            // Check Route "+ Add Truck" buttons.
            for (route_id, _, add_btn) in &layout.route_rows {
                if add_btn.contains(mouse) {
                    if let Some(route) = logistics.routes.get(*route_id) {
                        let cost = route.next_truck_cost();
                        let route_name = route.name.clone();
                        if logistics.credits < cost {
                            self.set_feedback(format!("Need ${} to add truck", cost));
                        } else if sim.purchase_and_spawn_route_truck(graph, logistics, *route_id) {
                            let total = sim.trucks_on_route(
                                logistics.routes[*route_id].source_id,
                                logistics.routes[*route_id].dest_id,
                            );
                            self.set_feedback(format!(
                                "Added truck #{} on {}",
                                total, route_name
                            ));
                        } else {
                            self.set_feedback("No open bay or lane to spawn truck");
                        }
                    }
                    return NodeMenuOutcome {
                        is_open: true,
                        consumes_world_input: true,
                        consumed_escape: false,
                    };
                }
            }
        }

        // Consume world input whenever the popup is open (or hovered) so clicks/scrolls stay inside UI.
        NodeMenuOutcome {
            is_open: true,
            consumes_world_input: true,
            consumed_escape: false,
        }
    }

    /// Renders the centered Source/Destination node popup menu.
    pub fn draw(&self, logistics: &LogisticsWorld, sim: &TrafficSimulation) {
        let Some(facility_id) = self.open_facility else {
            return;
        };
        let Some(facility) = logistics.facilities.get(facility_id) else {
            return;
        };

        let sw = screen_width();
        let sh = screen_height();
        let offers = logistics.upgrade_offers(facility_id);
        let route_ids: Vec<RouteId> = logistics
            .routes_for_facility(facility_id)
            .into_iter()
            .map(|r| r.id)
            .collect();
        let layout = compute_layout(sw, sh, &offers, &route_ids);
        let mouse = Vec2::from(mouse_position());

        let title_color = Color::new(0.92, 0.95, 1.0, 1.0);
        let accent_color = Color::new(0.36, 0.78, 0.98, 1.0);
        let muted_color = Color::new(0.72, 0.79, 0.88, 1.0);
        let farm_color = Color::new(0.30, 0.96, 0.58, 1.0);
        let market_color = Color::new(0.98, 0.76, 0.24, 1.0);
        let square_farm_color = Color::new(0.30, 0.82, 1.0, 1.0);
        let station_color = Color::new(0.78, 0.50, 1.0, 1.0);
        let node_accent = match (facility.kind, facility.commodity) {
            (FacilityKind::Source, CommodityKind::Circle) => farm_color,
            (FacilityKind::Source, CommodityKind::Square) => square_farm_color,
            (FacilityKind::Destination, CommodityKind::Circle) => market_color,
            (FacilityKind::Destination, CommodityKind::Square) => station_color,
        };
        let border_color = Color::new(0.28, 0.42, 0.58, 0.95);

        // 1. Light dimmed backdrop (simulation continues running visibly behind the popup).
        draw_rectangle(0.0, 0.0, sw, sh, Color::new(0.02, 0.03, 0.05, 0.34));

        // 2. Drop shadow + popup container.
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

        // 3. Header bar with node name, SOURCE/DESTINATION badge, live Funds, and [X].
        draw_rectangle(
            p.x + 1.0,
            p.y + 1.0,
            p.w - 2.0,
            layout.header_h - 1.0,
            Color::new(0.08, 0.115, 0.17, 1.0),
        );
        draw_line(
            p.x,
            p.y + layout.header_h,
            p.x + p.w,
            p.y + layout.header_h,
            1.0,
            Color::new(0.22, 0.32, 0.44, 0.85),
        );

        let title = facility.name.to_uppercase();
        let title_dims = measure_text(&title, None, 20, 1.0);
        draw_text(&title, p.x + 18.0, p.y + 30.0, 20.0, title_color);

        // Role badge pill next to title.
        let role_tag = match facility.kind {
            FacilityKind::Source => "SOURCE",
            FacilityKind::Destination => "DESTINATION",
        };
        let role_w = if facility.kind == FacilityKind::Source {
            66.0
        } else {
            98.0
        };
        let badge_rect = Rect::new(p.x + 28.0 + title_dims.width, p.y + 12.0, role_w, 22.0);
        draw_rectangle(
            badge_rect.x,
            badge_rect.y,
            badge_rect.w,
            badge_rect.h,
            Color::new(node_accent.r, node_accent.g, node_accent.b, 0.14),
        );
        draw_rectangle_lines(
            badge_rect.x,
            badge_rect.y,
            badge_rect.w,
            badge_rect.h,
            1.0,
            Color::new(node_accent.r, node_accent.g, node_accent.b, 0.70),
        );
        draw_centered_text(role_tag, badge_rect, 13.0, node_accent);

        // Live Funds pill aligned left of [X] button.
        let funds_text = format!("Funds: ${}", logistics.credits);
        let funds_dims = measure_text(&funds_text, None, 16, 1.0);
        let funds_rect = Rect::new(
            layout.close_button.x - funds_dims.width - 26.0,
            p.y + 10.0,
            funds_dims.width + 16.0,
            26.0,
        );
        draw_rectangle(
            funds_rect.x,
            funds_rect.y,
            funds_rect.w,
            funds_rect.h,
            Color::new(0.18, 0.72, 0.44, 0.16),
        );
        draw_rectangle_lines(
            funds_rect.x,
            funds_rect.y,
            funds_rect.w,
            funds_rect.h,
            1.0,
            Color::new(0.30, 0.90, 0.56, 0.65),
        );
        draw_centered_text(&funds_text, funds_rect, 16.0, farm_color);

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

        // 4. Live facility stats strip.
        let sb = layout.stats_bar;
        draw_rectangle(sb.x, sb.y, sb.w, sb.h, Color::new(0.085, 0.118, 0.172, 0.95));
        draw_rectangle_lines(sb.x, sb.y, sb.w, sb.h, 1.0, Color::new(0.20, 0.30, 0.42, 0.75));
        let stats_line = match facility.kind {
            FacilityKind::Source => format!(
                "Node #{:02} | Produces: {} ({:.2}/s) | Stock: {}/{} | Bays: {}/{}",
                facility.host_node,
                facility.commodity.label(),
                facility.production_rate,
                facility.inventory,
                facility.max_inventory,
                facility.occupied_bays(),
                facility.bays.len()
            ),
            FacilityKind::Destination => format!(
                "Node #{:02} | Accepts: {} | Delivered: {} | {:.1}/min | Bays: {}/{}",
                facility.host_node,
                facility.commodity.label(),
                facility.total_delivered,
                logistics
                    .delivery_rate_for(facility.commodity)
                    .circles_per_minute,
                facility.occupied_bays(),
                facility.bays.len()
            ),
        };
        draw_text(&stats_line, sb.x + 10.0, sb.y + 20.0, 14.0, muted_color);

        // 5. Section 1: NODE UPGRADES
        draw_text(
            "NODE UPGRADES",
            p.x + 18.0,
            layout.upgrades_title_y,
            14.0,
            accent_color,
        );

        for ((kind, row_rect, buy_btn), offer) in layout.upgrade_rows.iter().zip(offers.iter()) {
            let _ = kind;
            let row_hovered = row_rect.contains(mouse);
            draw_rectangle(
                row_rect.x,
                row_rect.y,
                row_rect.w,
                row_rect.h,
                if row_hovered {
                    Color::new(0.10, 0.145, 0.21, 0.95)
                } else {
                    Color::new(0.08, 0.115, 0.168, 0.92)
                },
            );
            draw_rectangle_lines(
                row_rect.x,
                row_rect.y,
                row_rect.w,
                row_rect.h,
                1.0,
                Color::new(0.20, 0.30, 0.42, 0.80),
            );

            let lvl_text = match offer.max_level {
                Some(max) => format!("{} ({}/{})", offer.title, offer.level, max),
                None => format!("{} (Lv {})", offer.title, offer.level),
            };
            draw_text(&lvl_text, row_rect.x + 12.0, row_rect.y + 18.0, 15.0, title_color);
            draw_text(
                &offer.detail,
                row_rect.x + 12.0,
                row_rect.y + 35.0,
                14.0,
                muted_color,
            );

            // Buy / MAX button.
            let maxed = offer.is_maxed();
            let affordable = !maxed && logistics.credits >= offer.cost;
            let btn_hovered = buy_btn.contains(mouse) && affordable;
            let (btn_bg, btn_border, btn_fg, btn_label) = if maxed {
                (
                    Color::new(0.22, 0.24, 0.30, 0.55),
                    Color::new(0.45, 0.50, 0.58, 0.70),
                    muted_color,
                    "MAX".to_owned(),
                )
            } else if affordable {
                (
                    if btn_hovered {
                        Color::new(0.22, 0.76, 0.48, 0.36)
                    } else {
                        Color::new(0.18, 0.64, 0.40, 0.22)
                    },
                    farm_color,
                    farm_color,
                    format!("Buy ${}", offer.cost),
                )
            } else {
                (
                    Color::new(0.10, 0.13, 0.18, 0.65),
                    Color::new(0.24, 0.30, 0.38, 0.65),
                    Color::new(0.50, 0.56, 0.64, 0.85),
                    format!("${}", offer.cost),
                )
            };

            draw_rectangle(buy_btn.x, buy_btn.y, buy_btn.w, buy_btn.h, btn_bg);
            draw_rectangle_lines(buy_btn.x, buy_btn.y, buy_btn.w, buy_btn.h, 1.2, btn_border);
            draw_centered_text(&btn_label, *buy_btn, 15.0, btn_fg);
        }

        // 6. Section 2: ROUTES & TRUCKS
        draw_line(
            p.x + 16.0,
            layout.routes_divider_y,
            p.x + p.w - 16.0,
            layout.routes_divider_y,
            1.0,
            Color::new(0.20, 0.30, 0.42, 0.75),
        );
        draw_text(
            "ROUTES & TRUCKS",
            p.x + 18.0,
            layout.routes_title_y,
            14.0,
            accent_color,
        );

        for (route_id, card_rect, add_btn) in &layout.route_rows {
            let Some(route) = logistics.routes.get(*route_id) else {
                continue;
            };
            let active_trucks = sim.trucks_on_route(route.source_id, route.dest_id);
            let cost = route.next_truck_cost();
            let affordable = logistics.credits >= cost;
            let btn_hovered = add_btn.contains(mouse) && affordable;

            draw_rectangle(
                card_rect.x,
                card_rect.y,
                card_rect.w,
                card_rect.h,
                Color::new(0.085, 0.125, 0.185, 0.96),
            );
            draw_rectangle_lines(
                card_rect.x,
                card_rect.y,
                card_rect.w,
                card_rect.h,
                1.2,
                Color::new(0.24, 0.42, 0.58, 0.85),
            );

            draw_text(
                &route.name,
                card_rect.x + 12.0,
                card_rect.y + 22.0,
                16.0,
                title_color,
            );
            let route_col = match route.commodity {
                CommodityKind::Circle => farm_color,
                CommodityKind::Square => square_farm_color,
            };
            draw_text(
                &format!(
                    "Shape: {}  |  Active Trucks: {}",
                    route.commodity.label(),
                    active_trucks
                ),
                card_rect.x + 12.0,
                card_rect.y + 42.0,
                14.0,
                route_col,
            );
            draw_text(
                &format!(
                    "Max Load: {}  |  Timeout: {:.0}s",
                    TRUCK_MAX_LOAD, BAY_TIMEOUT_SECONDS
                ),
                card_rect.x + 12.0,
                card_rect.y + 59.0,
                13.0,
                muted_color,
            );

            let (btn_bg, btn_border, btn_fg) = if affordable {
                (
                    if btn_hovered {
                        Color::new(0.28, 0.68, 0.94, 0.36)
                    } else {
                        Color::new(0.24, 0.58, 0.86, 0.22)
                    },
                    accent_color,
                    title_color,
                )
            } else {
                (
                    Color::new(0.10, 0.13, 0.18, 0.65),
                    Color::new(0.24, 0.30, 0.38, 0.65),
                    Color::new(0.50, 0.56, 0.64, 0.85),
                )
            };

            draw_rectangle(add_btn.x, add_btn.y, add_btn.w, add_btn.h, btn_bg);
            draw_rectangle_lines(add_btn.x, add_btn.y, add_btn.w, add_btn.h, 1.3, btn_border);
            draw_centered_text(&format!("+ Add Truck (${})", cost), *add_btn, 15.0, btn_fg);
        }

        // 7. Footer bar with status feedback & Close button.
        let ft = layout.footer;
        draw_line(
            p.x,
            ft.y,
            p.x + p.w,
            ft.y,
            1.0,
            Color::new(0.22, 0.32, 0.44, 0.85),
        );
        let footer_msg = self
            .feedback_text
            .as_deref()
            .unwrap_or("Esc or click outside to close");
        let footer_col = if self.feedback_text.is_some() {
            node_accent
        } else {
            muted_color
        };
        draw_text(footer_msg, ft.x + 18.0, ft.y + 27.0, 14.0, footer_col);

        let db = layout.done_button;
        let done_hovered = db.contains(mouse);
        draw_rectangle(
            db.x,
            db.y,
            db.w,
            db.h,
            if done_hovered {
                Color::new(0.24, 0.44, 0.62, 0.55)
            } else {
                Color::new(0.14, 0.22, 0.32, 0.85)
            },
        );
        draw_rectangle_lines(db.x, db.y, db.w, db.h, 1.2, border_color);
        draw_centered_text("Close", db, 15.0, title_color);
    }
}

fn compute_layout(
    sw: f32,
    sh: f32,
    offers: &[UpgradeOffer],
    route_ids: &[RouteId],
) -> NodePopupLayout {
    let header_h = 46.0;
    let stats_h = 30.0;
    let row_h = 44.0;
    let row_gap = 7.0;
    let route_h = 68.0;
    let footer_h = 44.0;

    let upgrades_block_h = if offers.is_empty() {
        0.0
    } else {
        offers.len() as f32 * row_h + (offers.len() - 1) as f32 * row_gap
    };
    let routes_block_h = if route_ids.is_empty() {
        0.0
    } else {
        route_ids.len() as f32 * route_h + (route_ids.len() - 1) as f32 * row_gap
    };

    let popup_w = 532.0f32.min((sw - 28.0).max(320.0));
    let desired_h = header_h + 12.0 + stats_h + 28.0 + upgrades_block_h + 36.0 + routes_block_h + 16.0 + footer_h;
    let popup_h = desired_h.min((sh - 28.0).max(280.0));

    let popup_x = ((sw - popup_w) * 0.5).round();
    let popup_y = ((sh - popup_h) * 0.5).round();
    let popup = Rect::new(popup_x, popup_y, popup_w, popup_h);

    let close_button = Rect::new(popup.x + popup.w - 36.0, popup.y + 10.0, 26.0, 26.0);
    let stats_bar = Rect::new(popup.x + 16.0, popup.y + header_h + 10.0, popup.w - 32.0, stats_h);

    let upgrades_title_y = stats_bar.y + stats_bar.h + 22.0;
    let mut y = upgrades_title_y + 8.0;
    let buy_w = 96.0;
    let mut upgrade_rows = Vec::with_capacity(offers.len());
    for offer in offers {
        let row_rect = Rect::new(popup.x + 16.0, y, popup.w - 32.0, row_h);
        let buy_btn = Rect::new(
            row_rect.x + row_rect.w - buy_w - 8.0,
            row_rect.y + 7.0,
            buy_w,
            row_h - 14.0,
        );
        upgrade_rows.push((offer.kind, row_rect, buy_btn));
        y += row_h + row_gap;
    }

    let routes_divider_y = y + 5.0;
    let routes_title_y = routes_divider_y + 20.0;
    let mut ry = routes_title_y + 8.0;
    let add_w = 152.0;
    let mut route_rows = Vec::with_capacity(route_ids.len());
    for &route_id in route_ids {
        let card_rect = Rect::new(popup.x + 16.0, ry, popup.w - 32.0, route_h);
        let add_btn = Rect::new(
            card_rect.x + card_rect.w - add_w - 10.0,
            card_rect.y + (route_h - 34.0) * 0.5,
            add_w,
            34.0,
        );
        route_rows.push((route_id, card_rect, add_btn));
        ry += route_h + row_gap;
    }

    let footer = Rect::new(popup.x, popup.y + popup.h - footer_h, popup.w, footer_h);
    let done_button = Rect::new(footer.x + footer.w - 94.0, footer.y + 8.0, 78.0, 28.0);

    NodePopupLayout {
        popup,
        header_h,
        close_button,
        done_button,
        stats_bar,
        upgrades_title_y,
        upgrade_rows,
        routes_divider_y,
        routes_title_y,
        route_rows,
        footer,
    }
}

fn draw_centered_text(text: &str, rect: Rect, font_size: f32, color: Color) {
    let dims = measure_text(text, None, font_size as u16, 1.0);
    let tx = rect.x + (rect.w - dims.width) * 0.5;
    let ty = rect.y + (rect.h + dims.offset_y) * 0.5 - 1.0;
    draw_text(text, tx, ty, font_size, color);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::road_graph::RoadGraph;

    #[test]
    fn node_menu_layout_fits_inside_popup_for_level1_and_expanded_facilities() {
        let mut graph = RoadGraph::new_organic(crate::road_graph::hash_seed("tokyo-99"), 1);
        let mut logistics = LogisticsWorld::new_city(&graph);
        assert_eq!(logistics.facilities.len(), 3);
        assert!(logistics.expand_for_region(&mut graph));
        assert_eq!(logistics.facilities.len(), 5);

        for fid in 0..logistics.facilities.len() {
            let offers = logistics.upgrade_offers(fid);
            let route_ids: Vec<RouteId> = logistics
                .routes_for_facility(fid)
                .into_iter()
                .map(|r| r.id)
                .collect();
            assert!(!offers.is_empty());
            if fid == logistics.dest_id {
                assert_eq!(
                    route_ids.len(),
                    2,
                    "Level 1 destination should list both incoming routes"
                );
            } else {
                assert_eq!(route_ids.len(), 1);
            }

            let layout = compute_layout(1280.0, 800.0, &offers, &route_ids);
            assert!(layout.popup.x >= 0.0 && layout.popup.y >= 0.0);
            for (_, row, btn) in &layout.upgrade_rows {
                assert!(layout.popup.contains(Vec2::new(row.x + 1.0, row.y + 1.0)));
                assert!(row.contains(Vec2::new(btn.x + 1.0, btn.y + 1.0)));
            }
            for (_, card, btn) in &layout.route_rows {
                assert!(card.y + card.h <= layout.footer.y + 1.0);
                assert!(card.contains(Vec2::new(btn.x + 1.0, btn.y + 1.0)));
            }
        }
    }

    #[test]
    fn node_menu_open_and_dismiss_tracks_selected_facility() {
        let mut menu = NodeMenu::new();
        assert!(!menu.is_open());
        menu.open(0);
        assert_eq!(menu.open_facility, Some(0));
        menu.open(1);
        assert_eq!(menu.open_facility, Some(1));
        menu.dismiss();
        assert!(!menu.is_open());
    }
}
