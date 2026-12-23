//! Interactive road-by-road path editor for configuring directional truck routes
//! between Source and Destination facilities.

use macroquad::color::Color;
use macroquad::input::{is_key_pressed, is_mouse_button_pressed, mouse_position, KeyCode, MouseButton};
use macroquad::math::{Rect, Vec2};
use macroquad::shapes::{draw_rectangle, draw_rectangle_lines};
use macroquad::text::{draw_text, measure_text};
use macroquad::window::{screen_height, screen_width};

use crate::logistics::{
    CommodityKind, FacilityId, LogisticsWorld, RouteDirection, RouteId,
};
use crate::road_graph::{point_segment_dist_sq, NodeId, RoadGraph, RoadId};
use crate::vehicle::TrafficSimulation;

/// Request emitted by `NodeMenu` when the player clicks `[Edit]` on a route leg.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathEditRequest {
    pub route_id: RouteId,
    pub direction: RouteDirection,
    pub opened_from_facility: FacilityId,
}

/// Interactive hover/click target within the road network during path editing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathEditorPick {
    /// Extend the path along a valid next outgoing road leaving `current_node`.
    CandidateRoad(RoadId),
    /// Undo/remove the most recently added road segment from `chosen_edges`.
    UndoLastRoad(RoadId),
}

/// Result of attempting to select a road edge in the active session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathStepResult {
    /// The click did not extend or finish the path.
    Ignored,
    /// The path advanced one edge to an intermediate intersection.
    Extended,
    /// The path reached `target_node` and is complete (`chosen_edges` returned).
    Completed(Vec<RoadId>),
}

/// Active path-editing session tracing simple directed edges from `origin_node` to `target_node`.
#[derive(Clone, Debug)]
pub struct PathEditSession {
    pub route_id: RouteId,
    pub direction: RouteDirection,
    pub start_facility: FacilityId,
    pub target_facility: FacilityId,
    pub origin_node: NodeId,
    pub current_node: NodeId,
    pub target_node: NodeId,
    pub chosen_edges: Vec<RoadId>,
    pub visited_nodes: Vec<NodeId>,
    pub previous_path: Vec<RoadId>,
    pub valid_next_edges: Vec<RoadId>,
    pub hovered_pick: Option<PathEditorPick>,
}

/// Read-only frame snapshot consumed by [`InstancedWorldRenderer`] while editing.
#[derive(Clone, Copy, Debug)]
pub struct PathEditorRenderView<'a> {
    pub origin_node: NodeId,
    pub current_node: NodeId,
    pub target_node: NodeId,
    pub previous_path: &'a [RoadId],
    pub chosen_edges: &'a [RoadId],
    pub valid_next_edges: &'a [RoadId],
    pub hovered_candidate: Option<RoadId>,
    pub hovered_undo: Option<RoadId>,
}

/// Frame outcome produced by `PathEditor::update_ui`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PathEditorOutcome {
    pub is_active: bool,
    pub consumes_world_input: bool,
    pub consumes_pointer_over_ui: bool,
    pub consumed_escape: bool,
    pub changed_route: Option<(RouteId, RouteDirection)>,
    pub completed: bool,
    pub cancelled: bool,
}

#[derive(Clone, Copy, Debug)]
struct ToolbarLayout {
    panel: Rect,
    undo_button: Rect,
    reset_button: Rect,
    cancel_button: Rect,
}

/// Stateful controller owning the active `PathEditSession` and toolbar UI.
#[derive(Clone, Debug, Default)]
pub struct PathEditor {
    session: Option<PathEditSession>,
    feedback_message: Option<String>,
    feedback_timer: f32,
}

impl PathEditSession {
    /// Initializes a path-editing session for `(route_id, direction)`.
    pub fn start(
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        req: PathEditRequest,
    ) -> Option<Self> {
        let route = logistics.routes.get(req.route_id)?;
        let (start_facility, target_facility) = route.endpoint_facilities(req.direction);
        let origin_node = logistics.facilities.get(start_facility)?.host_node;
        let target_node = logistics.facilities.get(target_facility)?.host_node;
        if origin_node >= graph.nodes.len() || target_node >= graph.nodes.len() {
            return None;
        }
        let visited_nodes = vec![origin_node];
        let valid_next_edges =
            graph.valid_next_path_edges(origin_node, target_node, &visited_nodes);
        if valid_next_edges.is_empty() {
            return None;
        }
        let previous_path = route.path_for(req.direction).to_vec();

        Some(Self {
            route_id: req.route_id,
            direction: req.direction,
            start_facility,
            target_facility,
            origin_node,
            current_node: origin_node,
            target_node,
            chosen_edges: Vec::new(),
            visited_nodes,
            previous_path,
            valid_next_edges,
            hovered_pick: None,
        })
    }

    /// Recomputes candidate outgoing roads from `current_node` avoiding `visited_nodes`.
    pub fn refresh_candidates(&mut self, graph: &RoadGraph) {
        self.valid_next_edges = graph.valid_next_path_edges(
            self.current_node,
            self.target_node,
            &self.visited_nodes,
        );
    }

    /// Attempts to extend the chosen path along `road_id`.
    pub fn try_select_road(&mut self, road_id: RoadId, graph: &RoadGraph) -> PathStepResult {
        if !self.valid_next_edges.contains(&road_id) {
            return PathStepResult::Ignored;
        }
        let Some(edge) = graph.edges.get(road_id) else {
            return PathStepResult::Ignored;
        };
        self.chosen_edges.push(road_id);
        self.visited_nodes.push(edge.end_node);
        self.current_node = edge.end_node;
        self.hovered_pick = None;

        if self.current_node == self.target_node {
            PathStepResult::Completed(self.chosen_edges.clone())
        } else {
            self.refresh_candidates(graph);
            PathStepResult::Extended
        }
    }

    /// Pops the most recently selected road segment, if any.
    pub fn undo_step(&mut self, graph: &RoadGraph) -> bool {
        if self.chosen_edges.pop().is_some() {
            if self.visited_nodes.len() > 1 {
                self.visited_nodes.pop();
            }
            self.current_node = *self.visited_nodes.last().unwrap_or(&self.origin_node);
            self.hovered_pick = None;
            self.refresh_candidates(graph);
            true
        } else {
            false
        }
    }

    /// Returns a lightweight borrowed view of the current editing overlays for rendering.
    pub fn render_view(&self) -> PathEditorRenderView<'_> {
        let (hovered_candidate, hovered_undo) = match self.hovered_pick {
            Some(PathEditorPick::CandidateRoad(rid)) => (Some(rid), None),
            Some(PathEditorPick::UndoLastRoad(rid)) => (None, Some(rid)),
            None => (None, None),
        };
        PathEditorRenderView {
            origin_node: self.origin_node,
            current_node: self.current_node,
            target_node: self.target_node,
            previous_path: &self.previous_path,
            chosen_edges: &self.chosen_edges,
            valid_next_edges: &self.valid_next_edges,
            hovered_candidate,
            hovered_undo,
        }
    }
}

impl PathEditor {
    pub fn is_active(&self) -> bool {
        self.session.is_some()
    }

    #[cfg(test)]
    pub fn active_session(&self) -> Option<&PathEditSession> {
        self.session.as_ref()
    }

    pub fn render_view(&self) -> Option<PathEditorRenderView<'_>> {
        self.session.as_ref().map(PathEditSession::render_view)
    }

    /// Returns the toolbar rectangle in logical screen coordinates when active.
    pub fn panel_rect(&self) -> Option<Rect> {
        self.session
            .as_ref()
            .map(|_| compute_toolbar_layout(screen_width(), screen_height()).panel)
    }

    /// Starts a new path-editing session from `req`.
    pub fn begin(
        &mut self,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        req: PathEditRequest,
    ) -> bool {
        if let Some(session) = PathEditSession::start(graph, logistics, req) {
            self.session = Some(session);
            self.feedback_message = None;
            self.feedback_timer = 0.0;
            true
        } else {
            self.set_feedback("Unable to start path editor for this route.");
            false
        }
    }

    /// Cancels any active session without modifying the saved route paths.
    pub fn cancel(&mut self) -> bool {
        if self.session.take().is_some() {
            self.set_feedback("Path editing cancelled.");
            true
        } else {
            false
        }
    }

    /// Clears hover state when pointer leaves world space.
    pub fn clear_hover(&mut self) {
        if let Some(session) = &mut self.session {
            session.hovered_pick = None;
        }
    }

    /// Updates hovered candidate/undo road from world cursor position.
    pub fn update_hover(&mut self, world_pos: Vec2, graph: &RoadGraph, camera_ppm: f32) {
        let Some(session) = &mut self.session else {
            return;
        };
        session.hovered_pick = pick_road_interaction(session, world_pos, graph, camera_ppm);
    }

    /// Handles a left-click in world coordinates during active path editing.
    pub fn handle_world_click(
        &mut self,
        world_pos: Vec2,
        graph: &mut RoadGraph,
        logistics: &mut LogisticsWorld,
        sim: &mut TrafficSimulation,
        camera_ppm: f32,
    ) -> PathEditorOutcome {
        let mut outcome = PathEditorOutcome {
            is_active: self.session.is_some(),
            consumes_world_input: self.session.is_some(),
            ..Default::default()
        };
        let Some(session) = &mut self.session else {
            return outcome;
        };
        let Some(pick) = pick_road_interaction(session, world_pos, graph, camera_ppm) else {
            return outcome;
        };

        match pick {
            PathEditorPick::UndoLastRoad(_) => {
                session.undo_step(graph);
                return outcome;
            }
            PathEditorPick::CandidateRoad(road_id) => {
                match session.try_select_road(road_id, graph) {
                    PathStepResult::Completed(new_path) => {
                        let route_id = session.route_id;
                        let direction = session.direction;
                        let road_count = new_path.len();
                        let meters = graph.path_distance(&new_path).round() as u32;
                        let applied = logistics.set_route_path(graph, route_id, direction, new_path);
                        if applied {
                            if let Some(route) = logistics.routes.get(route_id) {
                                sim.refresh_pending_truck_routes(
                                    graph,
                                    logistics,
                                    route.source_id,
                                    route.dest_id,
                                    direction,
                                );
                            }
                            self.session = None;
                            self.set_feedback(format!(
                                "Custom path applied ({road_count} roads, {meters} m)."
                            ));
                            outcome.is_active = false;
                            outcome.changed_route = Some((route_id, direction));
                            outcome.completed = true;
                        } else {
                            // Keep session open if validation unexpectedly rejected path.
                            session.undo_step(graph);
                            self.set_feedback("Selected path is invalid.");
                        }
                    }
                    PathStepResult::Extended | PathStepResult::Ignored => {}
                }
            }
        }

        outcome
    }

    /// Handles a right-click in world space as a quick one-step undo while active.
    pub fn handle_right_click(&mut self, graph: &RoadGraph) -> bool {
        self.session
            .as_mut()
            .is_some_and(|session| session.undo_step(graph))
    }

    /// Updates toolbar buttons, hotkeys (`Esc`, `Backspace`, `Z`), and feedback timer.
    pub fn update_ui(
        &mut self,
        graph: &RoadGraph,
        logistics: &mut LogisticsWorld,
        sim: &mut TrafficSimulation,
        dt: f32,
    ) -> PathEditorOutcome {
        if self.feedback_timer > 0.0 {
            self.feedback_timer = (self.feedback_timer - dt).max(0.0);
            if self.feedback_timer <= 0.0 {
                self.feedback_message = None;
            }
        }

        let Some(session) = &mut self.session else {
            return PathEditorOutcome::default();
        };

        let layout = compute_toolbar_layout(screen_width(), screen_height());
        let (mx, my) = mouse_position();
        let mouse = Vec2::new(mx, my);
        let over_panel = layout.panel.contains(mouse);

        let mut outcome = PathEditorOutcome {
            is_active: true,
            consumes_world_input: true,
            consumes_pointer_over_ui: over_panel,
            ..Default::default()
        };

        if is_key_pressed(KeyCode::Escape) {
            self.cancel();
            outcome.is_active = false;
            outcome.consumed_escape = true;
            outcome.cancelled = true;
            return outcome;
        }

        if is_key_pressed(KeyCode::Backspace) || is_key_pressed(KeyCode::Z) {
            session.undo_step(graph);
            return outcome;
        }

        if over_panel && is_mouse_button_pressed(MouseButton::Left) {
            if layout.undo_button.contains(mouse) {
                session.undo_step(graph);
            } else if layout.reset_button.contains(mouse) {
                let route_id = session.route_id;
                let direction = session.direction;
                if logistics.reset_route_path_to_shortest(graph, route_id, direction) {
                    if let Some(route) = logistics.routes.get(route_id) {
                        sim.refresh_pending_truck_routes(
                            graph,
                            logistics,
                            route.source_id,
                            route.dest_id,
                            direction,
                        );
                        let meters = graph.path_distance(route.path_for(direction)).round() as u32;
                        let count = route.path_for(direction).len();
                        self.set_feedback(format!(
                            "Reset path to shortest ({count} roads, {meters} m)."
                        ));
                    } else {
                        self.set_feedback("Reset path to shortest.");
                    }
                    self.session = None;
                    outcome.is_active = false;
                    outcome.changed_route = Some((route_id, direction));
                    outcome.completed = true;
                }
            } else if layout.cancel_button.contains(mouse) {
                self.cancel();
                outcome.is_active = false;
                outcome.cancelled = true;
            }
        }

        outcome
    }

    /// Draws the floating bottom path-editor toolbar, cursor badge, and feedback toast.
    pub fn draw_ui(&self, graph: &RoadGraph, logistics: &LogisticsWorld) {
        let sw = screen_width();
        let sh = screen_height();

        if let Some(session) = &self.session {
            let layout = compute_toolbar_layout(sw, sh);
            let (mx, my) = mouse_position();
            let mouse = Vec2::new(mx, my);

            draw_rectangle(
                layout.panel.x,
                layout.panel.y,
                layout.panel.w,
                layout.panel.h,
                Color::from_rgba(14, 18, 26, 238),
            );
            draw_rectangle_lines(
                layout.panel.x,
                layout.panel.y,
                layout.panel.w,
                layout.panel.h,
                1.5,
                Color::from_rgba(92, 178, 255, 220),
            );

            let start_name = facility_display_name(logistics, session.start_facility);
            let target_name = facility_display_name(logistics, session.target_facility);
            let commodity_color = logistics
                .routes
                .get(session.route_id)
                .map_or(Color::from_rgba(110, 200, 255, 255), |r| match r.commodity {
                    CommodityKind::Circle => Color::from_rgba(94, 214, 255, 255),
                    CommodityKind::Square => Color::from_rgba(255, 194, 88, 255),
                });

            let dir_tag = match session.direction {
                RouteDirection::ToDestination => "Outbound",
                RouteDirection::ToSource => "Return",
            };
            let title = format!("EDIT PATH ({dir_tag}): {start_name} -> {target_name}");
            draw_rectangle(
                layout.panel.x + 12.0,
                layout.panel.y + 13.0,
                8.0,
                8.0,
                commodity_color,
            );
            draw_text(
                &title,
                layout.panel.x + 26.0,
                layout.panel.y + 22.0,
                16.0,
                Color::from_rgba(240, 245, 252, 255),
            );

            let chosen_meters = graph.path_distance(&session.chosen_edges).round() as u32;
            let progress_txt = if session.chosen_edges.is_empty() {
                "0 roads chosen".to_owned()
            } else if session.chosen_edges.len() == 1 {
                format!("1 road ({chosen_meters} m)")
            } else {
                format!("{} roads ({chosen_meters} m)", session.chosen_edges.len())
            };
            let prog_dim = measure_text(&progress_txt, None, 15, 1.0);
            draw_text(
                &progress_txt,
                layout.panel.right() - 12.0 - prog_dim.width,
                layout.panel.y + 22.0,
                15.0,
                Color::from_rgba(165, 216, 255, 255),
            );

            let prompt_txt = if session.chosen_edges.is_empty() {
                format!("Click a road leaving {start_name} (Right-click or Z to undo)")
            } else {
                format!("Keep clicking highlighted roads to reach {target_name}")
            };
            let max_prompt_w = (layout.undo_button.x - (layout.panel.x + 12.0) - 10.0).max(60.0);
            let prompt_fit = truncate_text_to_width(&prompt_txt, 14, max_prompt_w);
            draw_text(
                &prompt_fit,
                layout.panel.x + 12.0,
                layout.panel.y + 53.0,
                14.0,
                Color::from_rgba(182, 194, 212, 240),
            );

            draw_action_button(
                layout.undo_button,
                "Undo",
                !session.chosen_edges.is_empty(),
                layout.undo_button.contains(mouse),
                Color::from_rgba(52, 66, 88, 255),
                Color::from_rgba(128, 165, 214, 230),
            );
            draw_action_button(
                layout.reset_button,
                "Reset Shortest",
                true,
                layout.reset_button.contains(mouse),
                Color::from_rgba(42, 74, 86, 255),
                Color::from_rgba(104, 206, 218, 235),
            );
            draw_action_button(
                layout.cancel_button,
                "Cancel",
                true,
                layout.cancel_button.contains(mouse),
                Color::from_rgba(88, 44, 48, 255),
                Color::from_rgba(232, 122, 128, 235),
            );

            // Cursor badge when pointer hovers over the world outside the toolbar.
            if !layout.panel.contains(mouse) {
                draw_cursor_hint(session, graph, logistics, mouse, &target_name);
            }
        } else if let Some(msg) = &self.feedback_message {
            let text_w = measure_text(msg, None, 16, 1.0).width;
            let pill_w = (text_w + 26.0).min(sw - 32.0);
            let pill_h = 30.0;
            let pill_x = (sw - pill_w) * 0.5;
            let pill_y = sh - 38.0 - pill_h - 10.0;
            draw_rectangle(
                pill_x,
                pill_y,
                pill_w,
                pill_h,
                Color::from_rgba(16, 24, 34, 235),
            );
            draw_rectangle_lines(
                pill_x,
                pill_y,
                pill_w,
                pill_h,
                1.2,
                Color::from_rgba(94, 214, 152, 230),
            );
            draw_text(
                msg,
                pill_x + (pill_w - text_w) * 0.5,
                pill_y + 20.0,
                16.0,
                Color::from_rgba(220, 246, 232, 255),
            );
        }
    }

    fn set_feedback(&mut self, msg: impl Into<String>) {
        self.feedback_message = Some(msg.into());
        self.feedback_timer = 3.2;
    }
}

/// Resolves which road candidate (or undo target) the world pointer is selecting.
pub fn pick_road_interaction(
    session: &PathEditSession,
    world_pos: Vec2,
    graph: &RoadGraph,
    camera_ppm: f32,
) -> Option<PathEditorPick> {
    let hit_radius = (11.0 / camera_ppm.max(0.25)).clamp(5.8, 15.0);
    let max_dist_sq = hit_radius * hit_radius;
    let curr_node = &graph.nodes[session.current_node];

    // Inside the active hub center itself, road beginnings overlap heavily, so avoid ambiguous picks
    // unless the pointer clearly moves along a road arm leaving the junction.
    let dist_to_curr = (world_pos - curr_node.position).length();

    // 1. Direct road-corridor hit testing on valid next edges (checking both centerline & driver lane).
    let mut best_candidate: Option<(RoadId, f32)> = None;
    for &rid in &session.valid_next_edges {
        if let Some(d_sq) = edge_distance_sq(graph, rid, world_pos, true) {
            if d_sq <= max_dist_sq && dist_to_curr >= curr_node.radius * 0.55 {
                if best_candidate.is_none_or(|(_, best_sq)| d_sq < best_sq) {
                    best_candidate = Some((rid, d_sq));
                }
            }
        }
    }
    if let Some((rid, _)) = best_candidate {
        return Some(PathEditorPick::CandidateRoad(rid));
    }

    // 2. Adjacent-intersection ergonomic fallback: clicking directly on a downstream intersection
    // node reached by a unique valid candidate road selects that road.
    if let Some(clicked_node) = graph.pick_intersection(world_pos) {
        if clicked_node != session.current_node {
            let mut matching = session
                .valid_next_edges
                .iter()
                .copied()
                .filter(|&rid| graph.edges[rid].end_node == clicked_node);
            if let Some(first_rid) = matching.next() {
                if matching.next().is_none() {
                    return Some(PathEditorPick::CandidateRoad(first_rid));
                }
            }
        }
    }

    // 3. Clicking cleanly along the middle/body of the last chosen edge offers a 1-click Undo.
    if let Some(&last_rid) = session.chosen_edges.last() {
        if dist_to_curr > curr_node.radius * 1.15 {
            if let Some(d_sq) = edge_distance_sq(graph, last_rid, world_pos, false) {
                let undo_radius = hit_radius * 0.92;
                if d_sq <= undo_radius * undo_radius {
                    return Some(PathEditorPick::UndoLastRoad(last_rid));
                }
            }
        }
    }

    None
}

fn edge_distance_sq(
    graph: &RoadGraph,
    road_id: RoadId,
    world_pos: Vec2,
    trim_near_start: bool,
) -> Option<f32> {
    let edge = graph.edges.get(road_id)?;
    let len = edge.length();
    if len <= 1.0 {
        return None;
    }
    let start_r = graph.nodes[edge.start_node].radius;
    let end_r = graph.nodes[edge.end_node].radius;
    let d_min = if trim_near_start {
        (start_r * 0.55).min(len * 0.35)
    } else {
        (start_r * 0.85).min(len * 0.45)
    };
    let d_max = (len - end_r * 0.35).max(d_min + 2.0).min(len);
    let steps = ((d_max - d_min) / 6.0).ceil().clamp(4.0, 28.0) as usize;

    let mut best_sq = f32::INFINITY;
    let mut prev_center = edge.spline.sample_at_distance(d_min).position;
    let mut prev_lane = edge.sample_lane(d_min, 0).position;

    for s in 1..=steps {
        let t = s as f32 / steps as f32;
        let d = d_min + (d_max - d_min) * t;
        let cur_center = edge.spline.sample_at_distance(d).position;
        let cur_lane = edge.sample_lane(d, 0).position;
        best_sq = best_sq
            .min(point_segment_dist_sq(world_pos, prev_center, cur_center))
            .min(point_segment_dist_sq(world_pos, prev_lane, cur_lane));
        prev_center = cur_center;
        prev_lane = cur_lane;
    }

    Some(best_sq)
}

fn compute_toolbar_layout(sw: f32, sh: f32) -> ToolbarLayout {
    let w = (sw - 28.0).clamp(320.0, 620.0);
    let h = 74.0;
    let x = (sw - w) * 0.5;
    let y = (sh - 38.0 - h - 10.0).max(16.0);
    let panel = Rect::new(x, y, w, h);

    let btn_h = 26.0;
    let btn_y = y + 36.0;
    let gap = 8.0;
    let cancel_w = 78.0;
    let reset_w = 122.0;
    let undo_w = 68.0;

    let cancel_x = panel.right() - 12.0 - cancel_w;
    let reset_x = cancel_x - gap - reset_w;
    let undo_x = reset_x - gap - undo_w;

    ToolbarLayout {
        panel,
        undo_button: Rect::new(undo_x, btn_y, undo_w, btn_h),
        reset_button: Rect::new(reset_x, btn_y, reset_w, btn_h),
        cancel_button: Rect::new(cancel_x, btn_y, cancel_w, btn_h),
    }
}

fn draw_action_button(
    rect: Rect,
    label: &str,
    enabled: bool,
    hovered: bool,
    base_bg: Color,
    border: Color,
) {
    let bg = if !enabled {
        Color::from_rgba(28, 34, 44, 210)
    } else if hovered {
        Color::new(
            (base_bg.r + 0.12).min(1.0),
            (base_bg.g + 0.12).min(1.0),
            (base_bg.b + 0.12).min(1.0),
            base_bg.a,
        )
    } else {
        base_bg
    };
    let line_col = if !enabled {
        Color::from_rgba(64, 74, 92, 180)
    } else {
        border
    };
    let txt_col = if !enabled {
        Color::from_rgba(105, 118, 136, 200)
    } else {
        Color::from_rgba(242, 246, 252, 255)
    };

    draw_rectangle(rect.x, rect.y, rect.w, rect.h, bg);
    draw_rectangle_lines(rect.x, rect.y, rect.w, rect.h, 1.3, line_col);
    let dim = measure_text(label, None, 14, 1.0);
    draw_text(
        label,
        rect.x + (rect.w - dim.width) * 0.5,
        rect.y + 17.5,
        14.0,
        txt_col,
    );
}

fn draw_cursor_hint(
    session: &PathEditSession,
    graph: &RoadGraph,
    _logistics: &LogisticsWorld,
    mouse: Vec2,
    target_name: &str,
) {
    let (hint, border) = match session.hovered_pick {
        Some(PathEditorPick::CandidateRoad(rid)) => {
            let edge = &graph.edges[rid];
            let meters = edge.length().round() as u32;
            if edge.end_node == session.target_node {
                (
                    format!("Finish at {target_name} (+{meters} m)"),
                    Color::from_rgba(92, 236, 152, 245),
                )
            } else {
                (
                    format!("Select road (+{meters} m)"),
                    Color::from_rgba(96, 198, 255, 245),
                )
            }
        }
        Some(PathEditorPick::UndoLastRoad(_)) => (
            "Undo last road".to_owned(),
            Color::from_rgba(255, 184, 92, 245),
        ),
        None => return,
    };

    let dim = measure_text(&hint, None, 14, 1.0);
    let bw = dim.width + 18.0;
    let bh = 24.0;
    let bx = (mouse.x + 16.0).min(screen_width() - bw - 8.0);
    let by = (mouse.y - bh - 6.0).max(8.0);
    draw_rectangle(bx, by, bw, bh, Color::from_rgba(14, 18, 26, 232));
    draw_rectangle_lines(bx, by, bw, bh, 1.2, border);
    draw_text(
        &hint,
        bx + 9.0,
        by + 16.5,
        14.0,
        Color::from_rgba(240, 246, 252, 255),
    );
}

pub fn facility_display_name<'a>(logistics: &'a LogisticsWorld, fid: FacilityId) -> &'a str {
    logistics
        .facilities
        .get(fid)
        .map_or("Facility", |fac| fac.name.as_str())
}

fn truncate_text_to_width(text: &str, font_size: u16, max_width: f32) -> String {
    if measure_text(text, None, font_size, 1.0).width <= max_width {
        return text.to_owned();
    }
    let mut out = String::new();
    for ch in text.chars() {
        out.push(ch);
        let probe = format!("{out}...");
        if measure_text(&probe, None, font_size, 1.0).width > max_width {
            out.pop();
            break;
        }
    }
    format!("{out}...")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::road_graph::TrafficRule;

    #[test]
    fn path_editor_traces_simple_custom_path_undoes_and_applies_on_target() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        for n in &mut graph.nodes {
            n.rule = TrafficRule::StopSign { min_stop_time: 0.0 };
        }
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let mut sim = TrafficSimulation::new(55);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 2, 0);

        let orig_fwd = logistics.routes[0].to_dest_path.clone();
        let orig_rev = logistics.routes[0].to_source_path.clone();

        let mut editor = PathEditor::default();
        assert!(editor.begin(
            &graph,
            &logistics,
            PathEditRequest {
                route_id: 0,
                direction: RouteDirection::ToDestination,
                opened_from_facility: logistics.source_id,
            }
        ));
        assert!(editor.is_active());

        // Click along edge (0 -> 4) instead of default shortest (0 -> 1).
        let edge_0_4 = graph
            .edges
            .iter()
            .find(|e| e.start_node == 0 && e.end_node == 4)
            .unwrap()
            .id;
        let mid_0_4 = graph.edges[edge_0_4]
            .spline
            .sample_at_distance(graph.edges[edge_0_4].length() * 0.5)
            .position;
        let pick = pick_road_interaction(editor.active_session().unwrap(), mid_0_4, &graph, 1.5);
        assert_eq!(pick, Some(PathEditorPick::CandidateRoad(edge_0_4)));

        // Advance step and test right-click undo back to node 0.
        let outcome = editor.handle_world_click(mid_0_4, &mut graph, &mut logistics, &mut sim, 1.5);
        assert!(outcome.is_active);
        assert!(!outcome.completed);
        assert_eq!(editor.active_session().unwrap().current_node, 4);

        assert!(editor.handle_right_click(&graph));
        assert_eq!(editor.active_session().unwrap().current_node, 0);
        assert!(editor.active_session().unwrap().chosen_edges.is_empty());

        // Now complete custom path down left column then across bottom row: 0->4->8->12->13->14->15.
        let pairs = [(0, 4), (4, 8), (8, 12), (12, 13), (13, 14), (14, 15)];
        let mut expected_custom = Vec::new();
        for (idx, &(a, b)) in pairs.iter().enumerate() {
            let rid = graph
                .edges
                .iter()
                .find(|e| e.start_node == a && e.end_node == b)
                .unwrap()
                .id;
            expected_custom.push(rid);
            let click_pos = graph.edges[rid]
                .spline
                .sample_at_distance(graph.edges[rid].length() * 0.55)
                .position;
            let step = editor.handle_world_click(click_pos, &mut graph, &mut logistics, &mut sim, 1.2);
            if idx + 1 < pairs.len() {
                assert!(step.is_active);
                assert!(!step.completed);
            } else {
                assert!(!step.is_active);
                assert!(step.completed);
                assert_eq!(step.changed_route, Some((0, RouteDirection::ToDestination)));
            }
        }

        assert_eq!(logistics.routes[0].to_dest_path, expected_custom);
        assert_ne!(logistics.routes[0].to_dest_path, orig_fwd);
        assert!(logistics.routes[0].to_dest_custom);
        // Return trip remains independently on its original shortest corridor.
        assert_eq!(logistics.routes[0].to_source_path, orig_rev);
        assert!(!logistics.routes[0].to_source_custom);
    }

    #[test]
    fn path_editor_toolbar_clears_all_hud_panels_without_overlap() {
        for (sw, sh) in [(1280.0_f32, 800.0_f32), (800.0_f32, 600.0_f32)] {
            let layout = compute_toolbar_layout(sw, sh);
            assert!(layout.panel.x >= 0.0 && layout.panel.right() <= sw);
            assert!(layout.panel.bottom() < sh - 38.0);
            assert!(layout.undo_button.x > layout.panel.x);
            assert!(layout.undo_button.right() < layout.reset_button.x);
            assert!(layout.reset_button.right() < layout.cancel_button.x);
            assert!(layout.cancel_button.right() <= layout.panel.right());
        }
    }
}
