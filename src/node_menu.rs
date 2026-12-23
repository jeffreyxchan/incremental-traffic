//! Interactive Source/Destination node popup menu for purchasing node upgrades
//! and adding delivery trucks to logistics routes.

use macroquad::prelude::*;

use crate::logistics::{
    FacilityId, FacilityKind, LogisticsWorld, NodeUpgradeKind, RouteDirection, RouteId,
    UpgradeOffer, BAY_TIMEOUT_SECONDS,
};
use crate::path_editor::PathEditRequest;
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
    /// Non-None when the player clicked `[Edit]` on a directional route leg to start path editing.
    pub edit_request: Option<PathEditRequest>,
}

#[derive(Clone, Copy, Debug)]
struct RouteLegRowLayout {
    direction: RouteDirection,
    row_rect: Rect,
    edit_button: Rect,
    reset_button: Rect,
}

#[derive(Clone, Debug)]
struct RouteRowLayout {
    route_id: RouteId,
    card_rect: Rect,
    add_truck_button: Rect,
    legs: [RouteLegRowLayout; 2],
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
    route_rows: Vec<RouteRowLayout>,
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
                edit_request: None,
            };
        }

        let offers = logistics.upgrade_offers(facility_id);
        let route_ids: Vec<RouteId> = logistics
            .routes_for_facility(facility_id)
            .into_iter()
            .map(|r| r.id)
            .collect();
        let layout = compute_layout(
            screen_width(),
            screen_height(),
            &offers,
            &route_ids,
            logistics,
            facility_id,
        );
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
                    edit_request: None,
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
                        edit_request: None,
                    };
                }
            }

            // Check Route "+ Add Truck", "[Edit]", and "[Reset]" buttons.
            for row in &layout.route_rows {
                if row.add_truck_button.contains(mouse) {
                    if let Some(route) = logistics.routes.get(row.route_id) {
                        let cost = route.next_truck_cost();
                        let route_name = route.name.clone();
                        if logistics.credits < cost {
                            self.set_feedback(format!("Need ${} to add truck", cost));
                        } else if sim.purchase_and_spawn_route_truck(graph, logistics, row.route_id)
                        {
                            let total = sim.trucks_on_route(
                                logistics.routes[row.route_id].source_id,
                                logistics.routes[row.route_id].dest_id,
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
                        edit_request: None,
                    };
                }

                for (leg_idx, leg) in row.legs.iter().enumerate() {
                    if leg.edit_button.contains(mouse) {
                        let req = PathEditRequest {
                            route_id: row.route_id,
                            direction: leg.direction,
                            opened_from_facility: facility_id,
                        };
                        self.dismiss();
                        return NodeMenuOutcome {
                            is_open: false,
                            consumes_world_input: true,
                            consumed_escape: false,
                            edit_request: Some(req),
                        };
                    }
                    if leg.reset_button.contains(mouse) {
                        let Some(route) = logistics.routes.get(row.route_id) else {
                            continue;
                        };
                        if route.is_custom(leg.direction) {
                            let src_id = route.source_id;
                            let dst_id = route.dest_id;
                            if logistics.reset_route_path_to_shortest(
                                graph,
                                row.route_id,
                                leg.direction,
                            ) {
                                sim.refresh_pending_truck_routes(
                                    graph,
                                    logistics,
                                    src_id,
                                    dst_id,
                                    leg.direction,
                                );
                                let label = if leg_idx == 0 { "Outbound" } else { "Return" };
                                self.set_feedback(format!("{label} path reset to shortest"));
                            }
                        } else {
                            self.set_feedback("Already using shortest path");
                        }
                        return NodeMenuOutcome {
                            is_open: true,
                            consumes_world_input: true,
                            consumed_escape: false,
                            edit_request: None,
                        };
                    }
                }
            }
        }

        // Consume world input whenever the popup is open (or hovered) so clicks/scrolls stay inside UI.
        NodeMenuOutcome {
            is_open: true,
            consumes_world_input: true,
            consumed_escape: false,
            edit_request: None,
        }
    }

    /// Renders the centered Source/Destination node popup menu.
    pub fn draw(&self, graph: &RoadGraph, logistics: &LogisticsWorld, sim: &TrafficSimulation) {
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
        let layout = compute_layout(sw, sh, &offers, &route_ids, logistics, facility_id);
        let mouse = Vec2::from(mouse_position());

        let title_color = Color::new(0.92, 0.95, 1.0, 1.0);
        let accent_color = Color::new(0.36, 0.78, 0.98, 1.0);
        let muted_color = Color::new(0.72, 0.79, 0.88, 1.0);
        let farm_color = Color::new(0.30, 0.96, 0.58, 1.0);
        let ac = facility.commodity.accent_rgb();
        let node_accent = Color::new(ac[0], ac[1], ac[2], 1.0);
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

        // 3. Header bar with node name, SOURCE/PROCESSOR/DESTINATION badge, live Funds, and [X].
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
            FacilityKind::Processor => {
                if facility.recipe.is_some_and(|r| r.inputs[1].is_some()) {
                    "COMBINER"
                } else {
                    "PROCESSOR"
                }
            }
            FacilityKind::Destination => "DESTINATION",
        };
        let role_w = match facility.kind {
            FacilityKind::Source => 66.0,
            FacilityKind::Processor => 86.0,
            FacilityKind::Destination => 98.0,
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
            FacilityKind::Processor => {
                let in_str = match facility.recipe.map(|r| r.inputs) {
                    Some([Some(i0), Some(i1)]) => format!(
                        "In {} {}/{}+{} {}/{}",
                        i0.commodity.short_tag(),
                        facility.input_inventories[0],
                        facility.max_input_inventory,
                        i1.commodity.short_tag(),
                        facility.input_inventories[1],
                        facility.max_input_inventory,
                    ),
                    Some([Some(i0), None]) => format!(
                        "In {} {}/{}",
                        i0.commodity.short_tag(),
                        facility.input_inventories[0],
                        facility.max_input_inventory,
                    ),
                    _ => String::from("In --"),
                };
                format!(
                    "Node #{:02} | {} | Out {} {}/{} ({:.2}/s) | Bays {}/{}",
                    facility.host_node,
                    in_str,
                    facility.commodity.short_tag(),
                    facility.inventory,
                    facility.max_inventory,
                    facility.production_rate,
                    facility.occupied_bays(),
                    facility.bays.len()
                )
            }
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
        let stats_font = if stats_line.len() > 60 { 12.5 } else { 14.0 };
        draw_text(&stats_line, sb.x + 10.0, sb.y + 19.0, stats_font, muted_color);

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

        for row in &layout.route_rows {
            let Some(route) = logistics.routes.get(row.route_id) else {
                continue;
            };
            let card_rect = row.card_rect;
            let add_btn = &row.add_truck_button;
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

            let compact_card = card_rect.h < 110.0;
            let tight_card = card_rect.h < 94.0;
            draw_text(
                &route.name,
                card_rect.x + 12.0,
                card_rect.y + if tight_card { 15.5 } else if compact_card { 17.0 } else { 20.0 },
                if tight_card { 14.5 } else if compact_card { 15.0 } else { 16.0 },
                title_color,
            );
            let ac = route.commodity.accent_rgb();
            let route_col = Color::new(ac[0], ac[1], ac[2], 1.0);
            let role_dir = if route.source_id == facility_id {
                "OUTBOUND"
            } else if facility.kind == FacilityKind::Processor {
                "INPUT FEED"
            } else {
                "INBOUND"
            };
            if compact_card {
                draw_text(
                    &format!(
                        "{} ({})  |  Trucks: {}  |  Max {} · {:.0}s",
                        route.commodity.label(),
                        role_dir,
                        active_trucks,
                        TRUCK_MAX_LOAD,
                        BAY_TIMEOUT_SECONDS
                    ),
                    card_rect.x + 12.0,
                    card_rect.y + if card_rect.h < 80.0 { 26.0 } else if tight_card { 31.5 } else { 34.0 },
                    if card_rect.h < 80.0 { 11.5 } else if tight_card { 12.0 } else { 12.5 },
                    route_col,
                );
            } else {
                draw_text(
                    &format!(
                        "Shape: {} ({})  |  Active Trucks: {}",
                        route.commodity.label(),
                        role_dir,
                        active_trucks
                    ),
                    card_rect.x + 12.0,
                    card_rect.y + 39.0,
                    14.0,
                    route_col,
                );
                draw_text(
                    &format!(
                        "Max Load: {}  |  Timeout: {:.0}s",
                        TRUCK_MAX_LOAD, BAY_TIMEOUT_SECONDS
                    ),
                    card_rect.x + 12.0,
                    card_rect.y + 55.0,
                    13.0,
                    muted_color,
                );
            }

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
            draw_centered_text(
                &format!("+ Add Truck (${})", cost),
                *add_btn,
                if tight_card { 13.5 } else if compact_card { 14.0 } else { 15.0 },
                btn_fg,
            );

            let div_y = card_rect.y + if tight_card { 38.5 } else if compact_card { 41.0 } else { 63.0 };
            draw_line(
                card_rect.x + 10.0,
                div_y,
                card_rect.x + card_rect.w - 10.0,
                div_y,
                1.0,
                Color::new(0.20, 0.30, 0.42, 0.65),
            );

            for (leg_idx, leg) in row.legs.iter().enumerate() {
                let path = route.path_for(leg.direction);
                let road_count = path.len();
                let meters = graph.path_distance(path).round() as u32;
                let is_custom = route.is_custom(leg.direction);
                let leg_tag = if leg_idx == 0 { "Out:" } else { "Ret:" };
                let mode_tag = if is_custom { "Custom" } else { "Shortest" };
                let leg_text = format!(
                    "{leg_tag} {road_count} rd · {meters} m [{mode_tag}]"
                );
                let leg_color = if is_custom {
                    Color::new(0.98, 0.78, 0.36, 1.0)
                } else {
                    Color::new(0.68, 0.86, 0.96, 1.0)
                };
                draw_text(
                    &leg_text,
                    leg.row_rect.x + 12.0,
                    leg.row_rect.y + if tight_card { 14.5 } else { 17.5 },
                    if tight_card { 12.5 } else { 13.0 },
                    leg_color,
                );

                // [Reset] button (active when path is custom).
                let reset_hovered = is_custom && leg.reset_button.contains(mouse);
                let (r_bg, r_border, r_fg) = if is_custom {
                    (
                        if reset_hovered {
                            Color::new(0.20, 0.44, 0.52, 0.90)
                        } else {
                            Color::new(0.14, 0.32, 0.40, 0.82)
                        },
                        Color::new(0.38, 0.80, 0.88, 0.92),
                        title_color,
                    )
                } else {
                    (
                        Color::new(0.10, 0.13, 0.18, 0.55),
                        Color::new(0.22, 0.28, 0.36, 0.55),
                        Color::new(0.46, 0.52, 0.60, 0.78),
                    )
                };
                draw_rectangle(
                    leg.reset_button.x,
                    leg.reset_button.y,
                    leg.reset_button.w,
                    leg.reset_button.h,
                    r_bg,
                );
                draw_rectangle_lines(
                    leg.reset_button.x,
                    leg.reset_button.y,
                    leg.reset_button.w,
                    leg.reset_button.h,
                    1.1,
                    r_border,
                );
                draw_centered_text("Reset", leg.reset_button, 12.5, r_fg);

                // [Edit] button.
                let edit_hovered = leg.edit_button.contains(mouse);
                let e_bg = if edit_hovered {
                    Color::new(0.28, 0.62, 0.92, 0.42)
                } else {
                    Color::new(0.20, 0.46, 0.74, 0.28)
                };
                draw_rectangle(
                    leg.edit_button.x,
                    leg.edit_button.y,
                    leg.edit_button.w,
                    leg.edit_button.h,
                    e_bg,
                );
                draw_rectangle_lines(
                    leg.edit_button.x,
                    leg.edit_button.y,
                    leg.edit_button.w,
                    leg.edit_button.h,
                    1.1,
                    accent_color,
                );
                draw_centered_text("Edit", leg.edit_button, 12.5, title_color);
            }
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
    logistics: &LogisticsWorld,
    facility_id: FacilityId,
) -> NodePopupLayout {
    let max_h = (sh - 28.0).max(280.0);
    let calc_desired = |header_h: f32,
                        stats_h: f32,
                        row_h: f32,
                        row_gap: f32,
                        route_h: f32,
                        footer_h: f32,
                        gaps: (f32, f32, f32, f32, f32, f32, f32)| {
        let (stats_top, up_title, up_list, rt_div, rt_title, rt_list, bot_pad) = gaps;
        let up_span = offers.len() as f32 * (row_h + row_gap);
        let rt_span = if route_ids.is_empty() {
            0.0
        } else {
            route_ids.len() as f32 * route_h + (route_ids.len() - 1) as f32 * row_gap
        };
        header_h
            + stats_top
            + stats_h
            + up_title
            + up_list
            + up_span
            + rt_div
            + rt_title
            + rt_list
            + rt_span
            + bot_pad
            + footer_h
    };

    let full_gaps = (10.0, 22.0, 8.0, 5.0, 20.0, 8.0, 14.0);
    let full_desired = calc_desired(46.0, 30.0, 44.0, 7.0, 126.0, 44.0, full_gaps);
    let compact_gaps = (8.0, 18.0, 6.0, 3.0, 16.0, 6.0, 10.0);
    let compact_desired = calc_desired(40.0, 26.0, 36.0, 5.0, 98.0, 40.0, compact_gaps);
    let tight_gaps = (6.0, 16.0, 5.0, 3.0, 14.0, 5.0, 8.0);
    let tight_desired = calc_desired(38.0, 24.0, 33.0, 4.0, 87.0, 36.0, tight_gaps);

    let compact = full_desired > max_h;
    let tight = compact_desired > max_h;

    let (
        mut header_h,
        mut stats_h,
        mut row_h,
        mut row_gap,
        mut route_h,
        mut footer_h,
        gaps,
    ) = if tight {
        (38.0, 24.0, 33.0, 4.0, 87.0, 36.0, tight_gaps)
    } else if compact {
        (40.0, 26.0, 36.0, 5.0, 98.0, 40.0, compact_gaps)
    } else {
        (46.0, 30.0, 44.0, 7.0, 126.0, 44.0, full_gaps)
    };

    // If a Processor/Combiner has >=3 routes on an 800x600 screen, scale down upgrade & route heights
    // uniformly so every route card and leg control stays comfortably inside the modal footer.
    if tight_desired > max_h {
        let mut overflow = tight_desired - max_h;
        if !offers.is_empty() {
            let max_up_shrink = ((row_h - 26.0) * offers.len() as f32).max(0.0);
            let take_up = overflow.min(max_up_shrink);
            row_h -= take_up / offers.len() as f32;
            overflow -= take_up;
        }
        if overflow > 0.0 && !route_ids.is_empty() {
            let max_rt_shrink = ((route_h - 68.0) * route_ids.len() as f32).max(0.0);
            let take_rt = overflow.min(max_rt_shrink);
            route_h -= take_rt / route_ids.len() as f32;
            overflow -= take_rt;
        }
        if overflow > 0.0 {
            let gap_budget = (row_gap - 2.0_f32).max(0.0_f32);
            let take_gap = overflow.min(gap_budget * (offers.len() + route_ids.len()) as f32);
            if offers.len() + route_ids.len() > 0 {
                row_gap -= take_gap / (offers.len() + route_ids.len()) as f32;
            }
            header_h = 34.0;
            stats_h = 22.0;
            footer_h = 32.0;
        }
    }
    let (stats_top, up_title, up_list, rt_div, rt_title, rt_list, bot_pad) = gaps;

    let desired_h = calc_desired(
        header_h,
        stats_h,
        row_h,
        row_gap,
        route_h,
        footer_h,
        (stats_top, up_title, up_list, rt_div, rt_title, rt_list, bot_pad),
    );
    let popup_w = 532.0f32.min((sw - 28.0).max(320.0));
    let popup_h = desired_h.min(max_h);

    let popup_x = ((sw - popup_w) * 0.5).round();
    let popup_y = ((sh - popup_h) * 0.5).round();
    let popup = Rect::new(popup_x, popup_y, popup_w, popup_h);

    let close_button = Rect::new(
        popup.x + popup.w - 36.0,
        popup.y + ((header_h - 26.0) * 0.5).round(),
        26.0,
        26.0,
    );
    let stats_bar = Rect::new(
        popup.x + 16.0,
        popup.y + header_h + stats_top,
        popup.w - 32.0,
        stats_h,
    );

    let upgrades_title_y = stats_bar.y + stats_bar.h + up_title;
    let mut y = upgrades_title_y + up_list;
    let buy_w = 96.0;
    let btn_pad = if row_h < 30.0 {
        3.0
    } else if tight {
        4.0
    } else if compact {
        5.0
    } else {
        7.0
    };
    let mut upgrade_rows = Vec::with_capacity(offers.len());
    for offer in offers {
        let row_rect = Rect::new(popup.x + 16.0, y, popup.w - 32.0, row_h);
        let buy_btn = Rect::new(
            row_rect.x + row_rect.w - buy_w - 8.0,
            row_rect.y + btn_pad,
            buy_w,
            row_h - btn_pad * 2.0,
        );
        upgrade_rows.push((offer.kind, row_rect, buy_btn));
        y += row_h + row_gap;
    }

    let routes_divider_y = y + rt_div;
    let routes_title_y = routes_divider_y + rt_title;
    let mut ry = routes_title_y + rt_list;
    let add_w = 152.0;
    let edit_w = 52.0;
    let reset_w = 58.0;
    let leg_btn_gap = 6.0;
    let mut route_rows = Vec::with_capacity(route_ids.len());
    for &route_id in route_ids {
        let card_rect = Rect::new(popup.x + 16.0, ry, popup.w - 32.0, route_h);
        let ultra_tight = route_h < 80.0;
        let add_truck_button = Rect::new(
            card_rect.x + card_rect.w - add_w - 10.0,
            card_rect.y
                + if ultra_tight {
                    3.0
                } else if tight {
                    6.0
                } else if compact {
                    7.0
                } else {
                    14.0
                },
            add_w,
            if ultra_tight {
                22.0
            } else if tight {
                27.0
            } else if compact {
                28.0
            } else {
                34.0
            },
        );

        let is_source = logistics
            .routes
            .get(route_id)
            .is_some_and(|r| r.source_id == facility_id);
        let dirs = if is_source {
            [RouteDirection::ToDestination, RouteDirection::ToSource]
        } else {
            [RouteDirection::ToSource, RouteDirection::ToDestination]
        };

        let make_leg = |idx: usize, direction: RouteDirection| {
            let (leg_start, leg_step, leg_h, btn_h, btn_y_off) = if ultra_tight {
                (29.0, 19.0, 18.0, 16.0, 1.0)
            } else if tight {
                (43.0, 21.0, 20.0, 18.0, 1.0)
            } else if compact {
                (44.0, 26.0, 24.0, 20.0, 2.0)
            } else {
                (66.0, 28.0, 26.0, 22.0, 2.0)
            };
            let row_y = card_rect.y + leg_start + idx as f32 * leg_step;
            let row_rect = Rect::new(card_rect.x, row_y, card_rect.w, leg_h);
            let edit_x = card_rect.right() - 10.0 - edit_w;
            let reset_x = edit_x - leg_btn_gap - reset_w;
            RouteLegRowLayout {
                direction,
                row_rect,
                edit_button: Rect::new(edit_x, row_y + btn_y_off, edit_w, btn_h),
                reset_button: Rect::new(reset_x, row_y + btn_y_off, reset_w, btn_h),
            }
        };

        route_rows.push(RouteRowLayout {
            route_id,
            card_rect,
            add_truck_button,
            legs: [make_leg(0, dirs[0]), make_leg(1, dirs[1])],
        });
        ry += route_h + row_gap;
    }

    let footer = Rect::new(popup.x, popup.y + popup.h - footer_h, popup.w, footer_h);
    let done_button = Rect::new(
        footer.x + footer.w - 94.0,
        footer.y + ((footer_h - 28.0) * 0.5).round(),
        78.0,
        28.0,
    );
    let _ = bot_pad;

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

        for step in 0..4u32 {
            if step > 0 {
                assert!(logistics.expand_for_region(&mut graph));
            }

            for (sw, sh) in [(1280.0_f32, 800.0_f32), (800.0_f32, 600.0_f32)] {
                for fid in 0..logistics.facilities.len() {
                    let offers = logistics.upgrade_offers(fid);
                    let route_ids: Vec<RouteId> = logistics
                        .routes_for_facility(fid)
                        .into_iter()
                        .map(|r| r.id)
                        .collect();
                    assert!(!offers.is_empty());

                    let layout = compute_layout(sw, sh, &offers, &route_ids, &logistics, fid);
                    assert!(layout.popup.x >= 0.0 && layout.popup.y >= 0.0);
                    for (_, row, btn) in &layout.upgrade_rows {
                        assert!(layout.popup.contains(Vec2::new(row.x + 1.0, row.y + 1.0)));
                        assert!(row.contains(Vec2::new(btn.x + 1.0, btn.y + 1.0)));
                    }
                    for row in &layout.route_rows {
                        assert!(
                            row.card_rect.y + row.card_rect.h <= layout.footer.y + 1.0,
                            "route card overflowed footer for fac {fid} (exp {step}) at {sw}x{sh}: {} vs {}",
                            row.card_rect.y + row.card_rect.h,
                            layout.footer.y
                        );
                        assert!(row.card_rect.contains(Vec2::new(
                            row.add_truck_button.x + 1.0,
                            row.add_truck_button.y + 1.0
                        )));
                        let is_src = logistics.routes[row.route_id].source_id == fid;
                        let expected_first_dir = if is_src {
                            RouteDirection::ToDestination
                        } else {
                            RouteDirection::ToSource
                        };
                        assert_eq!(row.legs[0].direction, expected_first_dir);
                        for leg in &row.legs {
                            assert!(row.card_rect.contains(Vec2::new(
                                leg.edit_button.x + 1.0,
                                leg.edit_button.y + 1.0
                            )));
                            assert!(row.card_rect.contains(Vec2::new(
                                leg.reset_button.x + 1.0,
                                leg.reset_button.y + 1.0
                            )));
                            assert!(leg.reset_button.right() < leg.edit_button.x);
                        }
                        assert!(row.add_truck_button.bottom() < row.legs[0].row_rect.y);
                    }
                }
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
