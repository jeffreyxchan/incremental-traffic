//! Interactive Source/Destination node popup menu for purchasing node upgrades
//! and adding delivery trucks to logistics routes.

use macroquad::prelude::*;

use crate::logistics::{
    FacilityId, FacilityKind, LogisticsRoute, LogisticsWorld, NodeUpgradeKind, RouteDirection,
    RouteId, TruckType, UpgradeOffer, BAY_TIMEOUT_SECONDS,
};
use crate::path_editor::PathEditRequest;
use crate::road_graph::RoadGraph;
use crate::vehicle::TrafficSimulation;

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
    type_buttons: [(TruckType, Rect); TruckType::COUNT],
    upgrade_all_button: Rect,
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
    routes_viewport: Rect,
    routes_max_scroll: f32,
    scrollbar_track: Rect,
    scrollbar_hit: Rect,
    scrollbar_thumb: Rect,
    route_rows: Vec<RouteRowLayout>,
    footer: Rect,
}

/// Interactive popup controller for clicking Source (Farm) and Destination (Market) nodes.
#[derive(Clone, Debug, Default)]
pub struct NodeMenu {
    pub open_facility: Option<FacilityId>,
    selected_route_types: Vec<(RouteId, TruckType)>,
    routes_scroll: f32,
    scrollbar_drag: Option<f32>,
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
        self.selected_route_types.clear();
        self.routes_scroll = 0.0;
        self.scrollbar_drag = None;
        self.feedback_text = None;
        self.feedback_timer = 0.0;
    }

    pub fn dismiss(&mut self) {
        self.open_facility = None;
        self.selected_route_types.clear();
        self.routes_scroll = 0.0;
        self.scrollbar_drag = None;
        self.feedback_text = None;
        self.feedback_timer = 0.0;
    }

    fn set_feedback(&mut self, msg: impl Into<String>) {
        self.feedback_text = Some(msg.into());
        self.feedback_timer = 2.8;
    }

    fn selected_type_for(
        &self,
        route: &LogisticsRoute,
        logistics: &LogisticsWorld,
        active_trucks: usize,
    ) -> TruckType {
        if let Some(&(_, sel)) = self
            .selected_route_types
            .iter()
            .find(|&&(id, _)| id == route.id)
        {
            if !logistics.is_truck_licensed(sel) {
                return route.truck_type;
            }
            if active_trucks > 0 && sel < route.truck_type {
                return route.truck_type;
            }
            sel
        } else {
            route.truck_type
        }
    }

    fn set_selected_type(&mut self, route_id: RouteId, truck_type: TruckType) {
        if let Some((_, slot)) = self
            .selected_route_types
            .iter_mut()
            .find(|(id, _)| *id == route_id)
        {
            *slot = truck_type;
        } else {
            self.selected_route_types.push((route_id, truck_type));
        }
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
        let sw = screen_width();
        let sh = screen_height();
        let mut layout = compute_layout(
            sw,
            sh,
            &offers,
            &route_ids,
            logistics,
            facility_id,
            self.routes_scroll,
        );
        self.routes_scroll = if layout.routes_max_scroll > 0.5 {
            self.routes_scroll.clamp(0.0, layout.routes_max_scroll)
        } else {
            0.0
        };
        let mouse = Vec2::from(mouse_position());
        let left_pressed = is_mouse_button_pressed(MouseButton::Left);
        let left_down = is_mouse_button_down(MouseButton::Left);

        if layout.routes_max_scroll <= 0.5 || !left_down {
            self.scrollbar_drag = None;
        }
        if left_down {
            if let Some(grab_offset) = self.scrollbar_drag {
                if layout.routes_max_scroll > 0.5 {
                    let travel = (layout.scrollbar_track.h - layout.scrollbar_thumb.h).max(1.0);
                    let target_thumb_y = mouse.y - grab_offset;
                    let t =
                        ((target_thumb_y - layout.scrollbar_track.y) / travel).clamp(0.0, 1.0);
                    self.routes_scroll = t * layout.routes_max_scroll;
                    layout = compute_layout(
                        sw,
                        sh,
                        &offers,
                        &route_ids,
                        logistics,
                        facility_id,
                        self.routes_scroll,
                    );
                }
            }
        }

        if self.scrollbar_drag.is_none()
            && layout.routes_max_scroll > 0.5
            && layout.popup.contains(mouse)
        {
            let (_, wheel_y) = mouse_wheel();
            if wheel_y.abs() > 0.01 {
                #[cfg(target_arch = "wasm32")]
                let divisor = 100.0;
                #[cfg(all(not(target_arch = "wasm32"), target_os = "windows"))]
                let divisor = 120.0;
                #[cfg(all(not(target_arch = "wasm32"), target_os = "macos"))]
                let divisor = 25.0;
                #[cfg(all(
                    not(target_arch = "wasm32"),
                    not(target_os = "windows"),
                    not(target_os = "macos")
                ))]
                let divisor = 1.0;

                let notches = wheel_y / divisor;
                let prev_scroll = self.routes_scroll;
                self.routes_scroll =
                    (self.routes_scroll - notches * 36.0).clamp(0.0, layout.routes_max_scroll);
                if (self.routes_scroll - prev_scroll).abs() > f32::EPSILON {
                    layout = compute_layout(
                        sw,
                        sh,
                        &offers,
                        &route_ids,
                        logistics,
                        facility_id,
                        self.routes_scroll,
                    );
                }
            }
        }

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

            // Handle route scrollbar clicks before node/route item clicks.
            if layout.routes_max_scroll > 0.5 {
                let thumb_hit = Rect::new(
                    layout.scrollbar_thumb.x - 4.0,
                    layout.scrollbar_thumb.y,
                    layout.scrollbar_thumb.w + 8.0,
                    layout.scrollbar_thumb.h,
                );
                if thumb_hit.contains(mouse) {
                    self.scrollbar_drag = Some(mouse.y - layout.scrollbar_thumb.y);
                    return NodeMenuOutcome {
                        is_open: true,
                        consumes_world_input: true,
                        consumed_escape: false,
                        edit_request: None,
                    };
                } else if layout.scrollbar_hit.contains(mouse) {
                    let travel = (layout.scrollbar_track.h - layout.scrollbar_thumb.h).max(1.0);
                    let target_thumb_y = mouse.y - layout.scrollbar_thumb.h * 0.5;
                    let t =
                        ((target_thumb_y - layout.scrollbar_track.y) / travel).clamp(0.0, 1.0);
                    self.routes_scroll = t * layout.routes_max_scroll;
                    self.scrollbar_drag = Some(layout.scrollbar_thumb.h * 0.5);
                    return NodeMenuOutcome {
                        is_open: true,
                        consumes_world_input: true,
                        consumed_escape: false,
                        edit_request: None,
                    };
                }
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
                            if *kind == NodeUpgradeKind::AddBay {
                                let spawned =
                                    sim.spawn_queued_trucks_for_facility(logistics, facility_id);
                                if spawned > 0 {
                                    self.set_feedback(format!(
                                        "Upgraded {}! {} queued truck(s) entered bay",
                                        offer.title, spawned
                                    ));
                                } else {
                                    self.set_feedback(format!("Upgraded {}!", offer.title));
                                }
                            } else {
                                self.set_feedback(format!("Upgraded {}!", offer.title));
                            }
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

            // Check Route truck type selector, "Upgrade All Trucks", "+ Add Truck", "[Edit]", and "[Reset]".
            if layout.routes_viewport.contains(mouse) {
                for row in &layout.route_rows {
                for &(kind, type_btn) in &row.type_buttons {
                    if type_btn.contains(mouse) {
                        if let Some(route) = logistics.routes.get(row.route_id).cloned() {
                            let total_trucks =
                                sim.total_trucks_on_route(logistics, route.source_id, route.dest_id);
                            if !logistics.is_truck_licensed(kind) {
                                self.set_feedback(format!(
                                    "License {} in bottom-left Truck Menu first",
                                    kind.label()
                                ));
                            } else if total_trucks == 0 {
                                if logistics.set_empty_route_truck_type(row.route_id, kind, 0) {
                                    self.set_selected_type(row.route_id, kind);
                                    self.set_feedback(format!(
                                        "{} set to {} ({} items)",
                                        route.name,
                                        kind.label(),
                                        kind.capacity()
                                    ));
                                }
                            } else if kind < route.truck_type {
                                self.set_selected_type(row.route_id, route.truck_type);
                                self.set_feedback(format!(
                                    "Route already upgraded to {}",
                                    route.truck_type.label()
                                ));
                            } else {
                                self.set_selected_type(row.route_id, kind);
                                if kind != route.truck_type {
                                    let up_cost =
                                        route.upgrade_all_trucks_cost(total_trucks, kind);
                                    self.set_feedback(format!(
                                        "Upgrade all {} trucks (${}) before adding {}",
                                        total_trucks,
                                        up_cost,
                                        kind.short_label()
                                    ));
                                }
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

                if row.upgrade_all_button.contains(mouse) {
                    if let Some(route) = logistics.routes.get(row.route_id).cloned() {
                        let total_trucks =
                            sim.total_trucks_on_route(logistics, route.source_id, route.dest_id);
                        let selected = self.selected_type_for(&route, logistics, total_trucks);
                        if total_trucks > 0 && selected != route.truck_type {
                            let cost = route.upgrade_all_trucks_cost(total_trucks, selected);
                            if logistics.credits < cost {
                                self.set_feedback(format!(
                                    "Need ${} to upgrade {} trucks",
                                    cost, total_trucks
                                ));
                            } else if sim.upgrade_all_route_trucks(
                                graph,
                                logistics,
                                row.route_id,
                                selected,
                            ) {
                                self.set_selected_type(row.route_id, selected);
                                self.set_feedback(format!(
                                    "Upgraded {} trucks to {}!",
                                    total_trucks,
                                    selected.label()
                                ));
                            }
                        }
                    }
                    return NodeMenuOutcome {
                        is_open: true,
                        consumes_world_input: true,
                        consumed_escape: false,
                        edit_request: None,
                    };
                }

                if row.add_truck_button.contains(mouse) {
                    if let Some(route) = logistics.routes.get(row.route_id).cloned() {
                        let total_trucks =
                            sim.total_trucks_on_route(logistics, route.source_id, route.dest_id);
                        let selected = self.selected_type_for(&route, logistics, total_trucks);
                        if total_trucks > 0 && selected != route.truck_type {
                            self.set_feedback(format!(
                                "Upgrade all trucks to {} first!",
                                selected.short_label()
                            ));
                        } else {
                            let cost = route.next_truck_cost_for(selected);
                            if logistics.credits < cost {
                                self.set_feedback(format!("Need ${} to add truck", cost));
                            } else {
                                match sim.purchase_and_spawn_route_truck_of_type_at(
                                    graph,
                                    logistics,
                                    row.route_id,
                                    selected,
                                    facility_id,
                                ) {
                                    Some(spawned_in_bay) => {
                                        let total = sim.total_trucks_on_route(
                                            logistics,
                                            route.source_id,
                                            route.dest_id,
                                        );
                                        let fac_name = logistics.facilities[facility_id].name.as_str();
                                        if spawned_in_bay {
                                            self.set_feedback(format!(
                                                "Spawned {} #{} at {} bay ({})",
                                                selected.short_label(),
                                                total,
                                                fac_name,
                                                route.name
                                            ));
                                        } else {
                                            let q_len = logistics.facilities[facility_id]
                                                .queued_spawn_count();
                                            self.set_feedback(format!(
                                                "Bays full — {} #{} queued at {} ({} in queue)",
                                                selected.short_label(),
                                                total,
                                                fac_name,
                                                q_len
                                            ));
                                        }
                                    }
                                    None => {
                                        self.set_feedback("Unable to add truck for this route");
                                    }
                                }
                            }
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
        let layout = compute_layout(
            sw,
            sh,
            &offers,
            &route_ids,
            logistics,
            facility_id,
            self.routes_scroll,
        );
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
        let queued_here = facility.queued_spawn_count();
        let bay_label = if queued_here > 0 {
            format!(
                "Bays: {}/{} (+{}Q)",
                facility.occupied_bays(),
                facility.bays.len(),
                queued_here
            )
        } else {
            format!("Bays: {}/{}", facility.occupied_bays(), facility.bays.len())
        };
        let stats_line = match facility.kind {
            FacilityKind::Source => format!(
                "Node #{:02} | Produces: {} ({:.2}/s) | Stock: {}/{} | {}",
                facility.host_node,
                facility.commodity.label(),
                facility.production_rate,
                facility.inventory,
                facility.max_inventory,
                bay_label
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
                "Node #{:02} | Accepts: {} | Delivered: {} | {:.1}/min | {}",
                facility.host_node,
                facility.commodity.label(),
                facility.total_delivered,
                logistics
                    .delivery_rate_for(facility.commodity)
                    .circles_per_minute,
                bay_label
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
        let routes_heading = if layout.route_rows.len() > 1 {
            format!("ROUTES & TRUCKS ({})", layout.route_rows.len())
        } else {
            "ROUTES & TRUCKS".to_string()
        };
        draw_text(
            &routes_heading,
            p.x + 18.0,
            layout.routes_title_y,
            14.0,
            accent_color,
        );
        if layout.routes_max_scroll > 0.5 {
            let hint = "Scroll";
            let hint_dims = measure_text(hint, None, 12, 1.0);
            draw_text(
                hint,
                p.x + p.w - 18.0 - hint_dims.width,
                layout.routes_title_y,
                12.0,
                Color::new(0.60, 0.73, 0.86, 0.88),
            );
        }

        let vp = layout.routes_viewport;
        let routes_mouse = if vp.contains(mouse) && self.scrollbar_drag.is_none() {
            mouse
        } else {
            Vec2::new(-10_000.0, -10_000.0)
        };
        {
            let gl = unsafe { get_internal_gl() };
            let (screen_w_px, screen_h_px) = macroquad::miniquad::window::screen_size();
            let scale_x = screen_w_px / sw.max(1.0);
            let scale_y = screen_h_px / sh.max(1.0);
            let sx0 = ((vp.x - 1.0) * scale_x).round().clamp(0.0, screen_w_px) as i32;
            let sx1 = ((vp.x + vp.w + 1.0) * scale_x).round().clamp(0.0, screen_w_px) as i32;
            let sy0 = (vp.y * scale_y).round().clamp(0.0, screen_h_px) as i32;
            let sy1 = ((vp.y + vp.h) * scale_y).round().clamp(0.0, screen_h_px) as i32;
            gl.quad_gl
                .scissor(Some((sx0, sy0, (sx1 - sx0).max(0), (sy1 - sy0).max(0))));
        }
        {
            let mouse = routes_mouse;
            for row in &layout.route_rows {
                if row.card_rect.bottom() < vp.y || row.card_rect.y > vp.bottom() {
                    continue;
                }
            let Some(route) = logistics.routes.get(row.route_id) else {
                continue;
            };
            let card_rect = row.card_rect;
            let add_btn = &row.add_truck_button;
            let active_trucks = sim.trucks_on_route(route.source_id, route.dest_id);
            let queued_route = logistics.queued_spawns_for_route(route.source_id, route.dest_id);
            let total_route_trucks = active_trucks + queued_route;
            let queued_here =
                logistics.facilities[facility_id].queued_spawns_for_route(route.source_id, route.dest_id);
            let selected_type = self.selected_type_for(route, logistics, total_route_trucks);
            let needs_uniform_upgrade =
                total_route_trucks > 0 && selected_type != route.truck_type;
            let upgrade_cost = route.upgrade_all_trucks_cost(total_route_trucks, selected_type);
            let add_cost = route.next_truck_cost_for(selected_type);
            let affordable_add = !needs_uniform_upgrade && logistics.credits >= add_cost;
            let btn_hovered = add_btn.contains(mouse) && affordable_add;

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

            let compact_card = card_rect.h < 134.0;
            let tight_card = card_rect.h < 116.0;
            draw_text(
                &route.name,
                card_rect.x + 12.0,
                card_rect.y + if tight_card { 14.5 } else if compact_card { 16.5 } else { 19.0 },
                if tight_card { 14.0 } else if compact_card { 14.5 } else { 15.5 },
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
                let truck_label = if queued_route > 0 {
                    format!("{active_trucks} (+{queued_route}Q)")
                } else {
                    active_trucks.to_string()
                };
                draw_text(
                    &format!(
                        "{} ({})  |  Trucks: {}  |  {} ({} max) · {:.0}s",
                        route.commodity.label(),
                        role_dir,
                        truck_label,
                        route.truck_type.short_label(),
                        route.truck_type.capacity(),
                        BAY_TIMEOUT_SECONDS
                    ),
                    card_rect.x + 12.0,
                    card_rect.y
                        + if card_rect.h < 103.0 {
                            24.5
                        } else if tight_card {
                            28.5
                        } else {
                            32.0
                        },
                    if card_rect.h < 103.0 {
                        11.0
                    } else if tight_card {
                        11.5
                    } else {
                        12.0
                    },
                    route_col,
                );
            } else {
                let truck_line = if queued_route > 0 {
                    if queued_here == queued_route {
                        format!(
                            "Shape: {} ({})  |  Trucks: {} (+{} Queued)",
                            route.commodity.label(),
                            role_dir,
                            active_trucks,
                            queued_route
                        )
                    } else {
                        format!(
                            "Shape: {} ({})  |  Trucks: {} (+{}Q, {} here)",
                            route.commodity.label(),
                            role_dir,
                            active_trucks,
                            queued_route,
                            queued_here
                        )
                    }
                } else {
                    format!(
                        "Shape: {} ({})  |  Active Trucks: {}",
                        route.commodity.label(),
                        role_dir,
                        active_trucks
                    )
                };
                draw_text(
                    &truck_line,
                    card_rect.x + 12.0,
                    card_rect.y + 36.0,
                    13.5,
                    route_col,
                );
                draw_text(
                    &format!(
                        "Type: {} ({} items)  |  Timeout: {:.0}s",
                        route.truck_type.label(),
                        route.truck_type.capacity(),
                        BAY_TIMEOUT_SECONDS
                    ),
                    card_rect.x + 12.0,
                    card_rect.y + 51.0,
                    12.5,
                    muted_color,
                );
            }

            let (btn_bg, btn_border, btn_fg, add_label) = if needs_uniform_upgrade {
                (
                    Color::new(0.14, 0.14, 0.17, 0.72),
                    Color::new(0.45, 0.40, 0.28, 0.75),
                    Color::new(0.68, 0.64, 0.54, 0.90),
                    "Upgrade Route First".to_owned(),
                )
            } else if affordable_add {
                (
                    if btn_hovered {
                        Color::new(0.28, 0.68, 0.94, 0.36)
                    } else {
                        Color::new(0.24, 0.58, 0.86, 0.22)
                    },
                    accent_color,
                    title_color,
                    format!("+ Add {} (${})", selected_type.short_label(), add_cost),
                )
            } else {
                (
                    Color::new(0.10, 0.13, 0.18, 0.65),
                    Color::new(0.24, 0.30, 0.38, 0.65),
                    Color::new(0.50, 0.56, 0.64, 0.85),
                    format!("+ Add {} (${})", selected_type.short_label(), add_cost),
                )
            };

            draw_rectangle(add_btn.x, add_btn.y, add_btn.w, add_btn.h, btn_bg);
            draw_rectangle_lines(add_btn.x, add_btn.y, add_btn.w, add_btn.h, 1.3, btn_border);
            draw_centered_text(
                &add_label,
                *add_btn,
                if tight_card { 12.5 } else if compact_card { 13.0 } else { 14.0 },
                btn_fg,
            );

            // Truck type selector strip + "Upgrade All Trucks" button
            let strip_y = row.type_buttons[0].1.y + row.type_buttons[0].1.h * 0.5 + 4.0;
            draw_text(
                "Truck:",
                card_rect.x + 12.0,
                strip_y,
                if tight_card { 11.5 } else { 12.0 },
                muted_color,
            );

            for &(kind, tbtn) in &row.type_buttons {
                let licensed = logistics.is_truck_licensed(kind);
                let superseded = active_trucks > 0 && kind < route.truck_type;
                let is_selected = kind == selected_type;
                let is_current = kind == route.truck_type;
                let selectable = licensed && !superseded;
                let t_hovered = selectable && tbtn.contains(mouse);
                let [ar, ag, ab, _] = kind.accent_rgba();
                let k_col = Color::new(ar, ag, ab, 1.0);

                let (t_bg, t_border, t_fg) = if !licensed {
                    (
                        Color::new(0.06, 0.08, 0.12, 0.72),
                        Color::new(0.18, 0.22, 0.30, 0.65),
                        Color::new(0.42, 0.48, 0.58, 0.80),
                    )
                } else if superseded {
                    (
                        Color::new(0.07, 0.09, 0.13, 0.65),
                        Color::new(0.20, 0.25, 0.32, 0.60),
                        Color::new(0.48, 0.54, 0.62, 0.78),
                    )
                } else if is_selected {
                    (
                        Color::new(k_col.r * 0.24, k_col.g * 0.30, k_col.b * 0.36, 0.96),
                        k_col,
                        title_color,
                    )
                } else if t_hovered {
                    (
                        Color::new(0.14, 0.20, 0.28, 0.95),
                        k_col,
                        title_color,
                    )
                } else if is_current {
                    (
                        Color::new(0.10, 0.15, 0.22, 0.92),
                        Color::new(k_col.r, k_col.g, k_col.b, 0.65),
                        muted_color,
                    )
                } else {
                    (
                        Color::new(0.09, 0.13, 0.19, 0.90),
                        Color::new(0.24, 0.36, 0.50, 0.82),
                        Color::new(0.84, 0.90, 0.97, 0.95),
                    )
                };

                draw_rectangle(tbtn.x, tbtn.y, tbtn.w, tbtn.h, t_bg);
                draw_rectangle_lines(
                    tbtn.x,
                    tbtn.y,
                    tbtn.w,
                    tbtn.h,
                    if is_selected { 1.4 } else { 1.0 },
                    t_border,
                );
                let pill_label = if !licensed {
                    format!("{} ({}) *", kind.short_label(), kind.capacity())
                } else {
                    format!("{} ({})", kind.short_label(), kind.capacity())
                };
                draw_centered_text(
                    &pill_label,
                    tbtn,
                    if tight_card { 11.0 } else { 11.5 },
                    t_fg,
                );
            }

            let up_btn = row.upgrade_all_button;
            if needs_uniform_upgrade {
                let can_afford_up = logistics.credits >= upgrade_cost;
                let up_hovered = can_afford_up && up_btn.contains(mouse);
                let amber_col = Color::new(0.98, 0.78, 0.26, 1.0);
                let (u_bg, u_border, u_fg) = if can_afford_up {
                    (
                        if up_hovered {
                            Color::new(0.24, 0.74, 0.46, 0.38)
                        } else {
                            Color::new(0.18, 0.60, 0.38, 0.25)
                        },
                        farm_color,
                        farm_color,
                    )
                } else {
                    (
                        Color::new(0.14, 0.13, 0.11, 0.75),
                        Color::new(0.56, 0.44, 0.20, 0.75),
                        amber_col,
                    )
                };
                draw_rectangle(up_btn.x, up_btn.y, up_btn.w, up_btn.h, u_bg);
                draw_rectangle_lines(up_btn.x, up_btn.y, up_btn.w, up_btn.h, 1.3, u_border);
                draw_centered_text(
                    &format!("Upgrade All Trucks (${})", upgrade_cost),
                    up_btn,
                    if tight_card { 11.0 } else { 11.5 },
                    u_fg,
                );
            } else {
                let status_label = if active_trucks == 0 {
                    format!("Ready: {} ({})", selected_type.short_label(), selected_type.capacity())
                } else {
                    format!(
                        "Uniform: {} ({})",
                        route.truck_type.short_label(),
                        route.truck_type.capacity()
                    )
                };
                draw_rectangle(
                    up_btn.x,
                    up_btn.y,
                    up_btn.w,
                    up_btn.h,
                    Color::new(0.07, 0.10, 0.15, 0.72),
                );
                draw_rectangle_lines(
                    up_btn.x,
                    up_btn.y,
                    up_btn.w,
                    up_btn.h,
                    1.0,
                    Color::new(0.20, 0.30, 0.42, 0.55),
                );
                draw_centered_text(
                    &status_label,
                    up_btn,
                    if tight_card { 11.0 } else { 11.5 },
                    muted_color,
                );
            }

            let div_y = card_rect.y + if tight_card { 58.0 } else if compact_card { 65.0 } else { 86.0 };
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
                    leg.row_rect.y + if tight_card { 14.0 } else { 16.5 },
                    if tight_card { 12.0 } else { 12.5 },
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
                draw_centered_text("Reset", leg.reset_button, 12.0, r_fg);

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
                draw_centered_text("Edit", leg.edit_button, 12.0, title_color);
            }
        }
        }
        {
            let gl = unsafe { get_internal_gl() };
            gl.quad_gl.scissor(None);
        }

        if layout.routes_max_scroll > 0.5 {
            let tr = layout.scrollbar_track;
            draw_rectangle(tr.x, tr.y, tr.w, tr.h, Color::new(0.06, 0.09, 0.14, 0.90));
            draw_rectangle_lines(
                tr.x,
                tr.y,
                tr.w,
                tr.h,
                1.0,
                Color::new(0.18, 0.27, 0.38, 0.75),
            );
            let th = layout.scrollbar_thumb;
            let thumb_hovered = layout.scrollbar_hit.contains(mouse)
                && th.y - 2.0 <= mouse.y
                && mouse.y <= th.bottom() + 2.0;
            let thumb_color = if self.scrollbar_drag.is_some() {
                Color::new(0.46, 0.75, 0.97, 0.95)
            } else if thumb_hovered {
                Color::new(0.35, 0.60, 0.82, 0.90)
            } else {
                Color::new(0.24, 0.42, 0.58, 0.82)
            };
            draw_rectangle(
                th.x + 1.0,
                th.y + 1.0,
                (th.w - 2.0).max(2.0),
                (th.h - 2.0).max(4.0),
                thumb_color,
            );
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
        draw_text(
            footer_msg,
            ft.x + 18.0,
            ft.y + ft.h * 0.5 + 4.5,
            if layout.footer.h < 35.0 { 13.0 } else { 14.0 },
            footer_col,
        );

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
        draw_centered_text("Close", db, 14.5, title_color);
    }
}

fn compute_layout(
    sw: f32,
    sh: f32,
    offers: &[UpgradeOffer],
    route_ids: &[RouteId],
    logistics: &LogisticsWorld,
    facility_id: FacilityId,
    routes_scroll: f32,
) -> NodePopupLayout {
    let max_h = (sh - 28.0).max(280.0);
    let calc_fixed = |header_h: f32,
                      stats_h: f32,
                      row_h: f32,
                      row_gap: f32,
                      footer_h: f32,
                      gaps: (f32, f32, f32, f32, f32, f32, f32)| {
        let (stats_top, up_title, up_list, rt_div, rt_title, rt_list, bot_pad) = gaps;
        let up_span = offers.len() as f32 * (row_h + row_gap);
        header_h
            + stats_top
            + stats_h
            + up_title
            + up_list
            + up_span
            + rt_div
            + rt_title
            + rt_list
            + bot_pad
            + footer_h
    };
    let calc_rt_span = |route_h: f32, row_gap: f32| {
        if route_ids.is_empty() {
            0.0
        } else {
            route_ids.len() as f32 * route_h + (route_ids.len() - 1) as f32 * row_gap
        }
    };

    let full_gaps = (8.0, 20.0, 6.0, 4.0, 18.0, 6.0, 10.0);
    let full_desired =
        calc_fixed(44.0, 28.0, 40.0, 6.0, 42.0, full_gaps) + calc_rt_span(148.0, 6.0);
    let compact_gaps = (6.0, 16.0, 4.0, 4.0, 15.0, 4.0, 8.0);
    let compact_desired =
        calc_fixed(38.0, 25.0, 34.0, 5.0, 38.0, compact_gaps) + calc_rt_span(124.0, 5.0);
    let tight_gaps = (4.0, 14.0, 3.0, 2.0, 12.0, 3.0, 5.0);
    let tight_desired =
        calc_fixed(34.0, 22.0, 30.0, 3.0, 32.0, tight_gaps) + calc_rt_span(110.0, 3.0);

    let needs_scroll = tight_desired > max_h;
    let use_compact_scroll = needs_scroll && sh >= 700.0;
    let compact = full_desired > max_h && (use_compact_scroll || compact_desired <= max_h);
    let tight = !compact && full_desired > max_h;

    let (header_h, stats_h, mut row_h, row_gap, route_h, footer_h, gaps) = if tight {
        (34.0, 22.0, 30.0, 3.0, 110.0, 32.0, tight_gaps)
    } else if compact {
        (38.0, 25.0, 34.0, 5.0, 124.0, 38.0, compact_gaps)
    } else {
        (44.0, 28.0, 40.0, 6.0, 148.0, 42.0, full_gaps)
    };
    let (stats_top, up_title, up_list, rt_div, rt_title, rt_list, bot_pad) = gaps;

    // On ultra-short viewports ensure at least one full route card fits cleanly inside routes_viewport.
    let min_viewport_h = if route_ids.is_empty() { 0.0 } else { route_h };
    let fixed_h = calc_fixed(header_h, stats_h, row_h, row_gap, footer_h, gaps);
    if fixed_h + min_viewport_h > max_h && !offers.is_empty() {
        let overflow = (fixed_h + min_viewport_h) - max_h;
        let max_up_shrink = ((row_h - 26.0) * offers.len() as f32).max(0.0);
        row_h -= overflow.min(max_up_shrink) / offers.len() as f32;
    }

    let routes_total_h = calc_rt_span(route_h, row_gap);
    let desired_h = calc_fixed(header_h, stats_h, row_h, row_gap, footer_h, gaps) + routes_total_h;
    let popup_w = 572.0f32.min((sw - 28.0).max(320.0));
    let popup_h = desired_h.min(max_h);

    let popup_x = ((sw - popup_w) * 0.5).round();
    let popup_y = ((sh - popup_h) * 0.5).round();
    let popup = Rect::new(popup_x, popup_y, popup_w, popup_h);

    let close_button = Rect::new(
        popup.x + popup.w - 36.0,
        popup.y + ((header_h - 24.0) * 0.5).round(),
        24.0,
        24.0,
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
        2.5
    } else if tight {
        3.5
    } else if compact {
        4.5
    } else {
        6.5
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

    let footer = Rect::new(popup.x, popup.y + popup.h - footer_h, popup.w, footer_h);
    let done_h = if tight { 24.0 } else { 28.0 };
    let done_button = Rect::new(
        footer.x + footer.w - 94.0,
        footer.y + ((footer_h - done_h) * 0.5).round(),
        78.0,
        done_h,
    );

    let routes_divider_y = y + rt_div;
    let routes_title_y = routes_divider_y + rt_title;
    let routes_start_y = routes_title_y + rt_list;
    let routes_viewport_h = (footer.y - bot_pad - routes_start_y).max(0.0);
    let routes_max_scroll = (routes_total_h - routes_viewport_h).max(0.0);
    let clamped_scroll = routes_scroll.clamp(0.0, routes_max_scroll);
    let needs_scrollbar = routes_max_scroll > 0.5;
    let scrollbar_w = 8.0;
    let scrollbar_gap = 6.0;
    let card_w = if needs_scrollbar {
        (popup.w - 32.0 - scrollbar_w - scrollbar_gap).max(260.0)
    } else {
        popup.w - 32.0
    };
    let routes_viewport = Rect::new(popup.x + 16.0, routes_start_y, card_w, routes_viewport_h);

    let scrollbar_track = Rect::new(
        routes_viewport.right() + scrollbar_gap,
        routes_viewport.y + 1.0,
        scrollbar_w,
        (routes_viewport.h - 2.0).max(20.0),
    );
    let scrollbar_hit = Rect::new(
        scrollbar_track.x - 4.0,
        scrollbar_track.y,
        scrollbar_track.w + 8.0,
        scrollbar_track.h,
    );
    let visible_ratio = (routes_viewport.h / routes_total_h.max(1.0)).clamp(0.10, 1.0);
    let thumb_h = (scrollbar_track.h * visible_ratio).clamp(24.0, scrollbar_track.h);
    let scroll_t = if routes_max_scroll > 0.0 {
        (clamped_scroll / routes_max_scroll).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let thumb_y = scrollbar_track.y + scroll_t * (scrollbar_track.h - thumb_h);
    let scrollbar_thumb = Rect::new(scrollbar_track.x, thumb_y, scrollbar_w, thumb_h);

    let mut ry = routes_start_y - clamped_scroll;
    let add_w = 160.0;
    let edit_w = 52.0;
    let reset_w = 58.0;
    let leg_btn_gap = 6.0;
    let mut route_rows = Vec::with_capacity(route_ids.len());
    for &route_id in route_ids {
        let card_rect = Rect::new(routes_viewport.x, ry, card_w, route_h);
        let add_truck_button = Rect::new(
            card_rect.x + card_rect.w - add_w - 10.0,
            card_rect.y
                + if tight {
                    4.0
                } else if compact {
                    5.0
                } else {
                    10.0
                },
            add_w,
            if tight {
                25.0
            } else if compact {
                28.0
            } else {
                32.0
            },
        );

        let (strip_y, strip_h, pill_w, up_w) = if tight {
            (card_rect.y + 33.0, 21.0, 76.0, 194.0)
        } else if compact {
            (card_rect.y + 38.0, 22.0, 78.0, 198.0)
        } else {
            (card_rect.y + 56.0, 24.0, 82.0, 204.0)
        };
        let mut type_buttons = [(TruckType::Light, Rect::default()); TruckType::COUNT];
        for (idx, &kind) in TruckType::ALL.iter().enumerate() {
            let px = card_rect.x + 56.0 + idx as f32 * (pill_w + 5.0);
            type_buttons[idx] = (kind, Rect::new(px, strip_y, pill_w, strip_h));
        }
        let upgrade_all_button = Rect::new(card_rect.right() - 10.0 - up_w, strip_y, up_w, strip_h);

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
            let (leg_start, leg_step, leg_h, btn_h, btn_y_off) = if tight {
                (61.0, 22.0, 20.0, 18.0, 1.0)
            } else if compact {
                (69.0, 25.0, 23.0, 19.0, 2.0)
            } else {
                (90.0, 27.0, 25.0, 21.0, 2.0)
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
            type_buttons,
            upgrade_all_button,
            legs: [make_leg(0, dirs[0]), make_leg(1, dirs[1])],
        });
        ry += route_h + row_gap;
    }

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
        routes_viewport,
        routes_max_scroll,
        scrollbar_track,
        scrollbar_hit,
        scrollbar_thumb,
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

                    let layout = compute_layout(sw, sh, &offers, &route_ids, &logistics, fid, 0.0);
                    assert!(layout.popup.x >= 0.0 && layout.popup.y >= 0.0);
                    assert!(layout.routes_viewport.y > layout.routes_title_y);
                    assert!(layout.routes_viewport.bottom() <= layout.footer.y);
                    for (_, row, btn) in &layout.upgrade_rows {
                        assert!(layout.popup.contains(Vec2::new(row.x + 1.0, row.y + 1.0)));
                        assert!(row.contains(Vec2::new(btn.x + 1.0, btn.y + 1.0)));
                        assert!(row.bottom() < layout.routes_divider_y);
                    }
                    if layout.routes_max_scroll > 0.5 {
                        assert!(layout.popup.contains(Vec2::new(
                            layout.scrollbar_track.x + 1.0,
                            layout.scrollbar_track.y + 1.0
                        )));
                        assert!(layout.scrollbar_track.x > layout.routes_viewport.right());
                        assert!(
                            layout.scrollbar_thumb.bottom() <= layout.scrollbar_track.bottom() + 0.5
                        );
                        let scrolled_end = compute_layout(
                            sw,
                            sh,
                            &offers,
                            &route_ids,
                            &logistics,
                            fid,
                            layout.routes_max_scroll,
                        );
                        let last = scrolled_end.route_rows.last().unwrap();
                        assert!(last.card_rect.bottom() <= scrolled_end.routes_viewport.bottom() + 1.0);
                    } else if let Some(last) = layout.route_rows.last() {
                        assert!(
                            last.card_rect.bottom() <= layout.footer.y + 1.0,
                            "route card overflowed footer for fac {fid} (exp {step}) at {sw}x{sh}: {} vs {}",
                            last.card_rect.bottom(),
                            layout.footer.y
                        );
                    }
                    for row in &layout.route_rows {
                        assert!(row.card_rect.contains(Vec2::new(
                            row.add_truck_button.x + 1.0,
                            row.add_truck_button.y + 1.0
                        )));
                        for (idx, &(_, tbtn)) in row.type_buttons.iter().enumerate() {
                            assert!(row.card_rect.contains(Vec2::new(tbtn.x + 1.0, tbtn.y + 1.0)));
                            assert!(tbtn.y > row.add_truck_button.bottom());
                            assert!(tbtn.bottom() < row.legs[0].row_rect.y);
                            if idx + 1 < row.type_buttons.len() {
                                assert!(tbtn.right() < row.type_buttons[idx + 1].1.x);
                            }
                        }
                        assert!(row.card_rect.contains(Vec2::new(
                            row.upgrade_all_button.x + 1.0,
                            row.upgrade_all_button.y + 1.0
                        )));
                        assert!(
                            row.type_buttons.last().unwrap().1.right() < row.upgrade_all_button.x
                        );
                        assert!(row.upgrade_all_button.bottom() < row.legs[0].row_rect.y);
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
