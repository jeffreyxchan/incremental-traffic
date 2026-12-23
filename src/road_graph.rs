//! Directional road network graph with 1D arc-length parameterized splines
//! and intersection traffic-control rules.
//!
//! Vehicles live strictly in 1D lane space (`distance_along_road`) and are
//! projected to 2D world coordinates solely via [`RoadEdge::sample_lane`] or
//! smooth C1-continuous intersection transition curves.

use macroquad::math::Vec2;

/// Unique index of an [`IntersectionNode`] inside [`RoadGraph::nodes`].
pub type NodeId = usize;
/// Unique index of a directed [`RoadEdge`] inside [`RoadGraph::edges`].
pub type RoadId = usize;
/// Zero-based lane index on a directed [`RoadEdge`] (0 = inner/center-side lane).
pub type LaneIndex = usize;

/// Number of arc-length table samples per [`Spline1D`].
const ARC_LENGTH_SAMPLES: usize = 32;

/// Axis orientation for two-phase traffic lights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignalAxis {
    NorthSouth,
    EastWest,
}

impl SignalAxis {
    /// Returns the orthogonal signal axis.
    pub fn opposite(self) -> Self {
        match self {
            SignalAxis::NorthSouth => SignalAxis::EastWest,
            SignalAxis::EastWest => SignalAxis::NorthSouth,
        }
    }

    /// Maps an approach direction vector to its dominant cardinal axis.
    pub fn from_direction(dir: Vec2) -> Self {
        if dir.x.abs() >= dir.y.abs() {
            SignalAxis::EastWest
        } else {
            SignalAxis::NorthSouth
        }
    }
}

/// Current phase of a two-axis traffic signal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightPhase {
    Green,
    Yellow,
    AllRed,
}

/// Deterministic state machine for a two-phase intersection traffic light.
#[derive(Clone, Copy, Debug)]
pub struct TrafficLightState {
    pub active_axis: SignalAxis,
    pub phase: LightPhase,
    pub timer: f32,
    pub green_duration: f32,
    pub yellow_duration: f32,
    pub all_red_duration: f32,
}

impl TrafficLightState {
    pub fn new(initial_axis: SignalAxis, phase_offset: f32) -> Self {
        let mut light = Self {
            active_axis: initial_axis,
            phase: LightPhase::Green,
            timer: 0.0,
            green_duration: 7.5,
            yellow_duration: 2.0,
            all_red_duration: 0.9,
        };
        if phase_offset > 0.0 {
            light.advance(phase_offset);
        }
        light
    }

    /// Deterministically advances the signal timer by `dt` seconds.
    pub fn advance(&mut self, dt: f32) {
        self.timer += dt;
        loop {
            let phase_limit = match self.phase {
                LightPhase::Green => self.green_duration,
                LightPhase::Yellow => self.yellow_duration,
                LightPhase::AllRed => self.all_red_duration,
            };
            if self.timer < phase_limit {
                break;
            }
            self.timer -= phase_limit;
            match self.phase {
                LightPhase::Green => self.phase = LightPhase::Yellow,
                LightPhase::Yellow => self.phase = LightPhase::AllRed,
                LightPhase::AllRed => {
                    self.active_axis = self.active_axis.opposite();
                    self.phase = LightPhase::Green;
                }
            }
        }
    }

    /// Signal state visible to traffic approaching along `axis`.
    pub fn signal_for_axis(&self, axis: SignalAxis) -> LightPhase {
        if axis != self.active_axis {
            LightPhase::AllRed
        } else {
            self.phase
        }
    }
}

/// Default minimum dwell time (seconds) vehicles must wait at an all-way stop sign.
pub const DEFAULT_STOP_SIGN_MIN_TIME: f32 = 0.45;

/// Placement rule governing how vehicles negotiate an [`IntersectionNode`].
#[derive(Clone, Copy, Debug)]
pub enum TrafficRule {
    /// Uncontrolled / yield-to-occupant intersection.
    Yield,
    /// All-way stop sign: vehicles must halt briefly at the stop bar before entering.
    StopSign { min_stop_time: f32 },
    /// Timed two-axis traffic light.
    TrafficLight(TrafficLightState),
    /// Roundabout junction (Phase 2 expansion hook; currently uses yield-on-entry semantics).
    Roundabout { inner_radius: f32 },
}

impl TrafficRule {
    /// Cycles through Phase 1 interactive traffic rules (Yield -> StopSign -> TrafficLight -> Roundabout).
    pub fn cycle_next(self) -> Self {
        match self {
            TrafficRule::Yield => TrafficRule::StopSign {
                min_stop_time: DEFAULT_STOP_SIGN_MIN_TIME,
            },
            TrafficRule::StopSign { .. } => {
                TrafficRule::TrafficLight(TrafficLightState::new(SignalAxis::NorthSouth, 0.0))
            }
            TrafficRule::TrafficLight(_) => TrafficRule::Roundabout { inner_radius: 4.5 },
            TrafficRule::Roundabout { .. } => TrafficRule::Yield,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            TrafficRule::Yield => "Yield",
            TrafficRule::StopSign { .. } => "4-Way Stop",
            TrafficRule::TrafficLight(_) => "Traffic Light",
            TrafficRule::Roundabout { .. } => "Roundabout",
        }
    }
}

/// Clearance decision returned by an intersection to an approaching vehicle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApproachClearance {
    /// Vehicle may enter and traverse the intersection.
    Proceed,
    /// Vehicle must decelerate and hold behind the stop line.
    HoldAtStopLine,
}

/// Live runtime occupancy state for an intersection conflict box.
#[derive(Clone, Copy, Debug, Default)]
pub struct IntersectionOccupancy {
    /// Vehicle ID currently holding exclusive traversal priority (used for Yield/Stop/Roundabout).
    pub active_vehicle: Option<usize>,
    /// Axis currently traversing a signalized intersection to avoid cross-axis clipping during phase change.
    pub active_axis: Option<SignalAxis>,
    /// Number of vehicles currently inside the intersection box.
    pub occupants: u32,
    /// Fail-safe release timer so a paused or deleted vehicle can never deadlock a node.
    pub hold_timer: f32,
}

/// A graph vertex connecting incoming and outgoing [`RoadEdge`]s.
#[derive(Clone, Debug)]
pub struct IntersectionNode {
    pub id: NodeId,
    pub position: Vec2,
    pub radius: f32,
    pub rule: TrafficRule,
    pub occupancy: IntersectionOccupancy,
    pub incoming_roads: Vec<RoadId>,
    pub outgoing_roads: Vec<RoadId>,
}

impl IntersectionNode {
    pub fn new(id: NodeId, position: Vec2, radius: f32, rule: TrafficRule) -> Self {
        Self {
            id,
            position,
            radius,
            rule,
            occupancy: IntersectionOccupancy::default(),
            incoming_roads: Vec::new(),
            outgoing_roads: Vec::new(),
        }
    }

    /// Advances signal state and occupancy safety timers.
    pub fn update(&mut self, dt: f32) {
        if let TrafficRule::TrafficLight(ref mut light) = self.rule {
            light.advance(dt);
        }

        if self.occupancy.occupants > 0 || self.occupancy.active_vehicle.is_some() {
            self.occupancy.hold_timer += dt;
            // Safety valve: release stale reservations after 4 seconds.
            if self.occupancy.hold_timer > 4.0 {
                self.occupancy = IntersectionOccupancy::default();
            }
        }
    }

    /// Evaluates whether `vehicle_id` approaching along `approach_dir` is permitted to cross.
    pub fn evaluate_clearance(
        &self,
        approach_dir: Vec2,
        vehicle_id: usize,
        stop_wait_time: f32,
        dist_to_stop: f32,
    ) -> ApproachClearance {
        let axis = SignalAxis::from_direction(approach_dir);

        match self.rule {
            TrafficRule::TrafficLight(light) => {
                if light.signal_for_axis(axis) != LightPhase::Green {
                    return ApproachClearance::HoldAtStopLine;
                }
                // Wait until any cross-axis traffic from the previous phase finishes clearing the box.
                if self.occupancy.occupants > 0
                    && self.occupancy.active_axis.is_some_and(|a| a != axis)
                {
                    return ApproachClearance::HoldAtStopLine;
                }
                ApproachClearance::Proceed
            }
            TrafficRule::StopSign { min_stop_time } => {
                // Vehicle must come close to the stop line and wait `min_stop_time`.
                if dist_to_stop > 2.8 || stop_wait_time < min_stop_time {
                    return ApproachClearance::HoldAtStopLine;
                }
                match self.occupancy.active_vehicle {
                    None => ApproachClearance::Proceed,
                    Some(holder) if holder == vehicle_id => ApproachClearance::Proceed,
                    Some(_) => ApproachClearance::HoldAtStopLine,
                }
            }
            TrafficRule::Yield | TrafficRule::Roundabout { .. } => {
                // Only allow entry if no other vehicle currently occupies the box,
                // or if traffic is moving along the exact same axis at a Yield node.
                match self.occupancy.active_vehicle {
                    None => ApproachClearance::Proceed,
                    Some(holder) if holder == vehicle_id => ApproachClearance::Proceed,
                    Some(_) => {
                        if matches!(self.rule, TrafficRule::Yield)
                            && self.occupancy.active_axis == Some(axis)
                        {
                            ApproachClearance::Proceed
                        } else {
                            ApproachClearance::HoldAtStopLine
                        }
                    }
                }
            }
        }
    }

    /// Claims traversal occupancy when a vehicle commits to entering the intersection box.
    pub fn claim(&mut self, vehicle_id: usize, approach_dir: Vec2) {
        let axis = SignalAxis::from_direction(approach_dir);
        if self.occupancy.active_vehicle.is_none() {
            self.occupancy.active_vehicle = Some(vehicle_id);
        }
        self.occupancy.active_axis = Some(axis);
        self.occupancy.occupants = self.occupancy.occupants.saturating_add(1);
        self.occupancy.hold_timer = 0.0;
    }

    /// Releases traversal occupancy once a vehicle clears the intersection box.
    pub fn release(&mut self, vehicle_id: usize) {
        self.occupancy.occupants = self.occupancy.occupants.saturating_sub(1);
        if self.occupancy.active_vehicle == Some(vehicle_id) || self.occupancy.occupants == 0 {
            self.occupancy.active_vehicle = None;
        }
        if self.occupancy.occupants == 0 {
            self.occupancy.active_axis = None;
            self.occupancy.hold_timer = 0.0;
        }
    }
}

/// 2D spatial pose sampled along a 1D road spline or lane.
#[derive(Clone, Copy, Debug)]
pub struct SplineSample {
    pub position: Vec2,
    /// Unit forward direction along the spline.
    pub tangent: Vec2,
    /// Unit vector pointing to the driver's right in top-down screen space (+X right, +Y down).
    pub right: Vec2,
}

/// Cubic Bézier spline with an arc-length lookup table for uniform 1D distance indexing.
#[derive(Clone, Debug)]
pub struct Spline1D {
    pub p0: Vec2,
    pub p1: Vec2,
    pub p2: Vec2,
    pub p3: Vec2,
    arc_lengths: [f32; ARC_LENGTH_SAMPLES + 1],
    total_length: f32,
}

impl Spline1D {
    /// Creates a straight 1D spline connecting `start` to `end`.
    pub fn straight(start: Vec2, end: Vec2) -> Self {
        let p1 = start.lerp(end, 1.0 / 3.0);
        let p2 = start.lerp(end, 2.0 / 3.0);
        Self::cubic(start, p1, p2, end)
    }

    /// Creates a general cubic Bézier 1D spline with precomputed arc-length table.
    pub fn cubic(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2) -> Self {
        let mut arc_lengths = [0.0f32; ARC_LENGTH_SAMPLES + 1];
        let mut prev = p0;
        let mut accum = 0.0f32;

        for (i, slot) in arc_lengths.iter_mut().enumerate().skip(1) {
            let t = i as f32 / ARC_LENGTH_SAMPLES as f32;
            let pt = eval_cubic_position(p0, p1, p2, p3, t);
            accum += pt.distance(prev);
            *slot = accum;
            prev = pt;
        }

        Self {
            p0,
            p1,
            p2,
            p3,
            arc_lengths,
            total_length: accum.max(0.001),
        }
    }

    #[inline]
    pub fn length(&self) -> f32 {
        self.total_length
    }

    /// Converts a 1D arc-length `distance` (meters) into normalized curve parameter `t ∈ [0, 1]`.
    pub fn distance_to_t(&self, distance: f32) -> f32 {
        let d = distance.clamp(0.0, self.total_length);
        let mut lo = 0usize;
        let mut hi = ARC_LENGTH_SAMPLES;

        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if self.arc_lengths[mid] <= d {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        let seg_start = self.arc_lengths[lo];
        let seg_end = self.arc_lengths[hi];
        let denom = (seg_end - seg_start).max(1e-6);
        let frac = ((d - seg_start) / denom).clamp(0.0, 1.0);
        (lo as f32 + frac) / ARC_LENGTH_SAMPLES as f32
    }

    /// Samples position, forward tangent, and driver-right normal at 1D `distance`.
    pub fn sample_at_distance(&self, distance: f32) -> SplineSample {
        let t = self.distance_to_t(distance);
        self.sample_at_t(t)
    }

    /// Samples position, forward tangent, and driver-right normal at curve parameter `t ∈ [0, 1]`.
    pub fn sample_at_t(&self, t: f32) -> SplineSample {
        let t = t.clamp(0.0, 1.0);
        let position = eval_cubic_position(self.p0, self.p1, self.p2, self.p3, t);
        let deriv = eval_cubic_derivative(self.p0, self.p1, self.p2, self.p3, t);
        let fallback = (self.p3 - self.p0).normalize_or_zero();
        let tangent = if deriv.length_squared() > 1e-6 {
            deriv.normalize()
        } else if fallback.length_squared() > 1e-6 {
            fallback
        } else {
            Vec2::X
        };
        // In top-down screen space (+X right, +Y down), rotating tangent 90 deg clockwise
        // points to the driver's right-hand side.
        let right = Vec2::new(-tangent.y, tangent.x);

        SplineSample {
            position,
            tangent,
            right,
        }
    }
}

/// Evaluates a cubic Bézier curve connecting two poses (`start_pos`/`start_dir` -> `end_pos`/`end_dir`)
/// at normalized parameter `u ∈ [0, 1]`. Used for smooth C1-continuous intersection turns.
pub fn sample_hermite_turn(
    start_pos: Vec2,
    start_dir: Vec2,
    end_pos: Vec2,
    end_dir: Vec2,
    u: f32,
) -> SplineSample {
    let chord = start_pos.distance(end_pos);
    let handle = (chord * 0.45).clamp(1.0, 14.0);
    let p0 = start_pos;
    let p1 = start_pos + start_dir * handle;
    let p2 = end_pos - end_dir * handle;
    let p3 = end_pos;

    let t = u.clamp(0.0, 1.0);
    let position = eval_cubic_position(p0, p1, p2, p3, t);
    let deriv = eval_cubic_derivative(p0, p1, p2, p3, t);
    let tangent = if deriv.length_squared() > 1e-6 {
        deriv.normalize()
    } else {
        start_dir.lerp(end_dir, t).normalize_or_zero()
    };
    let right = Vec2::new(-tangent.y, tangent.x);
    SplineSample {
        position,
        tangent,
        right,
    }
}

#[inline]
fn eval_cubic_position(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, t: f32) -> Vec2 {
    let inv = 1.0 - t;
    let inv2 = inv * inv;
    let t2 = t * t;
    p0 * (inv2 * inv) + p1 * (3.0 * inv2 * t) + p2 * (3.0 * inv * t2) + p3 * (t2 * t)
}

#[inline]
fn eval_cubic_derivative(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, t: f32) -> Vec2 {
    let inv = 1.0 - t;
    (p1 - p0) * (3.0 * inv * inv) + (p2 - p1) * (6.0 * inv * t) + (p3 - p2) * (3.0 * t * t)
}

/// Metadata for a single unidirectional travel lane belonging to a [`RoadEdge`].
#[derive(Clone, Copy, Debug)]
pub struct Lane {
    pub index: LaneIndex,
    /// Lane width in world meters.
    pub width: f32,
    /// Lateral offset to the driver's right of the corridor centerline (meters).
    pub lateral_offset: f32,
    /// Posted lane speed limit in meters/second.
    pub speed_limit: f32,
}

/// A directed road segment (one or more lanes) between two [`IntersectionNode`]s.
#[derive(Clone, Debug)]
pub struct RoadEdge {
    pub id: RoadId,
    pub start_node: NodeId,
    pub end_node: NodeId,
    pub lanes: Vec<Lane>,
    pub spline: Spline1D,
}

impl RoadEdge {
    /// Total 1D arc length of the road centerline from start node to end node (meters).
    #[inline]
    pub fn length(&self) -> f32 {
        self.spline.length()
    }

    /// 1D distance along this road where approaching vehicles must halt for the end intersection.
    #[inline]
    pub fn stop_line_distance(&self, end_node_radius: f32) -> f32 {
        (self.length() - end_node_radius - 1.2).max(2.0)
    }

    /// 1D distance along this road where exiting vehicles have cleared the start intersection box.
    #[inline]
    pub fn entry_clearance_distance(&self, start_node_radius: f32) -> f32 {
        (start_node_radius + 0.5).min(self.length() * 0.4)
    }

    /// Samples the 2D world position and orientation of `lane_index` at 1D `distance`.
    pub fn sample_lane(&self, distance: f32, lane_index: LaneIndex) -> SplineSample {
        let base = self.spline.sample_at_distance(distance);
        let offset = self
            .lanes
            .get(lane_index)
            .map_or(0.0, |lane| lane.lateral_offset);
        SplineSample {
            position: base.position + base.right * offset,
            tangent: base.tangent,
            right: base.right,
        }
    }

    /// Total paved width occupied by all lanes of this directed edge.
    pub fn total_width(&self) -> f32 {
        self.lanes.iter().map(|l| l.width).sum()
    }
}

/// Complete directional road network graph plus grid metadata for rendering.
#[derive(Clone, Debug)]
pub struct RoadGraph {
    pub nodes: Vec<IntersectionNode>,
    pub edges: Vec<RoadEdge>,
    pub grid_cols: usize,
    pub grid_rows: usize,
    pub block_spacing: f32,
    pub lane_width: f32,
    /// Incremented whenever the graph topology or geometry changes so GPU static buffers rebuild.
    pub geometry_revision: u64,
}

impl RoadGraph {
    /// Builds a clean `cols x rows` intersection grid with bidirectional road corridors.
    pub fn new_grid(
        cols: usize,
        rows: usize,
        block_spacing: f32,
        lanes_per_direction: usize,
    ) -> Self {
        assert!(cols >= 2 && rows >= 2, "Grid must be at least 2x2");
        assert!(lanes_per_direction >= 1, "Roads need at least 1 lane");

        let lane_width = 3.8f32;
        let half_corridor_width = lane_width * lanes_per_direction as f32;
        let intersection_radius = half_corridor_width + 2.4;

        let mut graph = Self {
            nodes: Vec::with_capacity(cols * rows),
            edges: Vec::with_capacity((cols * (rows - 1) + rows * (cols - 1)) * 2),
            grid_cols: cols,
            grid_rows: rows,
            block_spacing,
            lane_width,
            geometry_revision: 1,
        };

        // Center the grid around world origin (0, 0) for clean camera framing.
        let origin_x = -0.5 * (cols - 1) as f32 * block_spacing;
        let origin_y = -0.5 * (rows - 1) as f32 * block_spacing;

        for r in 0..rows {
            for c in 0..cols {
                let id = r * cols + c;
                let pos = Vec2::new(
                    origin_x + c as f32 * block_spacing,
                    origin_y + r as f32 * block_spacing,
                );

                // All intersections start off as all-way stops; players can click
                // any node to cycle its rule (StopSign -> TrafficLight -> Roundabout -> Yield).
                let rule = TrafficRule::StopSign {
                    min_stop_time: DEFAULT_STOP_SIGN_MIN_TIME,
                };

                graph
                    .nodes
                    .push(IntersectionNode::new(id, pos, intersection_radius, rule));
            }
        }

        // Connect adjacent intersections with paired opposing directed RoadEdges.
        let edge_lane_width = graph.lane_width;
        for r in 0..rows {
            for c in 0..cols {
                let a = r * cols + c;
                if c + 1 < cols {
                    let b = r * cols + (c + 1);
                    graph.add_bidirectional_road(a, b, lanes_per_direction, edge_lane_width);
                }
                if r + 1 < rows {
                    let b = (r + 1) * cols + c;
                    graph.add_bidirectional_road(a, b, lanes_per_direction, edge_lane_width);
                }
            }
        }

        graph
    }

    /// Adds two opposite directed [`RoadEdge`]s connecting `node_a` and `node_b`.
    pub fn add_bidirectional_road(
        &mut self,
        node_a: NodeId,
        node_b: NodeId,
        lanes_per_direction: usize,
        lane_width: f32,
    ) {
        self.add_directed_road(node_a, node_b, lanes_per_direction, lane_width);
        self.add_directed_road(node_b, node_a, lanes_per_direction, lane_width);
    }

    /// Adds a single directed [`RoadEdge`] from `start_node` to `end_node`.
    pub fn add_directed_road(
        &mut self,
        start_node: NodeId,
        end_node: NodeId,
        lane_count: usize,
        lane_width: f32,
    ) -> RoadId {
        assert!(lane_count >= 1, "Roads need at least 1 lane");
        let start_pos = self.nodes[start_node].position;
        let end_pos = self.nodes[end_node].position;
        let id = self.edges.len();

        let lanes = (0..lane_count)
            .map(|idx| {
                // Inner lane (idx 0) sits right next to the centerline; outer lanes step outward.
                let lateral_offset = (idx as f32 + 0.5) * lane_width;
                // Slightly faster posted speed in the inner lane for natural lane differentiation.
                let speed_limit = if idx == 0 { 17.5 } else { 14.5 };
                Lane {
                    index: idx,
                    width: lane_width,
                    lateral_offset,
                    speed_limit,
                }
            })
            .collect();

        let required_radius = lane_count as f32 * lane_width + 2.4;
        self.nodes[start_node].radius = self.nodes[start_node].radius.max(required_radius);
        self.nodes[end_node].radius = self.nodes[end_node].radius.max(required_radius);

        let edge = RoadEdge {
            id,
            start_node,
            end_node,
            lanes,
            spline: Spline1D::straight(start_pos, end_pos),
        };

        self.edges.push(edge);
        self.nodes[start_node].outgoing_roads.push(id);
        self.nodes[end_node].incoming_roads.push(id);
        self.geometry_revision = self.geometry_revision.wrapping_add(1);
        id
    }

    /// Advances all intersection signal cycles and occupancy timers by `dt` seconds.
    pub fn update_intersections(&mut self, dt: f32) {
        for node in &mut self.nodes {
            node.update(dt);
        }
    }

    /// Finds the intersection node containing `world_pos` within its clickable radius.
    pub fn pick_intersection(&self, world_pos: Vec2) -> Option<NodeId> {
        self.nodes
            .iter()
            .find(|node| node.position.distance_squared(world_pos) <= (node.radius * 1.25).powi(2))
            .map(|node| node.id)
    }

    /// Cycles the traffic rule on `node_id` and resets its occupancy lock cleanly.
    pub fn cycle_intersection_rule(&mut self, node_id: NodeId) -> Option<TrafficRule> {
        let node = self.nodes.get_mut(node_id)?;
        node.rule = node.rule.cycle_next();
        if let TrafficRule::Roundabout {
            ref mut inner_radius,
        } = node.rule
        {
            *inner_radius = (node.radius * 0.45).clamp(2.0, 5.0);
        }
        node.occupancy = IntersectionOccupancy::default();
        self.geometry_revision = self.geometry_revision.wrapping_add(1);
        Some(node.rule)
    }

    /// World-space bounding box `(min, max)` covering the grid plus one parcel margin.
    pub fn world_bounds(&self) -> (Vec2, Vec2) {
        let half_w = 0.5 * self.grid_cols as f32 * self.block_spacing;
        let half_h = 0.5 * self.grid_rows as f32 * self.block_spacing;
        (Vec2::new(-half_w, -half_h), Vec2::new(half_w, half_h))
    }

    /// Computes hop-count shortest-path distances from every node to `target` using reverse BFS.
    /// Unreachable nodes receive `u32::MAX`.
    pub fn distances_to(&self, target: NodeId) -> Vec<u32> {
        let mut dist = vec![u32::MAX; self.nodes.len()];
        if target >= self.nodes.len() {
            return dist;
        }
        dist[target] = 0;

        let mut queue = Vec::with_capacity(self.nodes.len());
        queue.push(target);
        let mut head = 0usize;

        while head < queue.len() {
            let curr = queue[head];
            head += 1;
            let next_d = dist[curr] + 1;

            for &in_edge_id in &self.nodes[curr].incoming_roads {
                let prev = self.edges[in_edge_id].start_node;
                if dist[prev] == u32::MAX {
                    dist[prev] = next_d;
                    queue.push(prev);
                }
            }
        }

        dist
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spline_arc_length_mapping_is_uniform_and_monotonic() {
        let spline = Spline1D::cubic(
            Vec2::new(0.0, 0.0),
            Vec2::new(30.0, 0.0),
            Vec2::new(70.0, 40.0),
            Vec2::new(100.0, 40.0),
        );
        assert!(spline.length() > 107.0 && spline.length() < 115.0);

        let start = spline.sample_at_distance(0.0);
        let end = spline.sample_at_distance(spline.length());
        assert!(start.position.distance(Vec2::new(0.0, 0.0)) < 1e-3);
        assert!(end.position.distance(Vec2::new(100.0, 40.0)) < 1e-3);

        // Verify equal distance increments yield near-equal Euclidean steps.
        let mut prev_pos = start.position;
        let step = spline.length() / 20.0;
        for i in 1..=20 {
            let s = spline.sample_at_distance(i as f32 * step);
            let seg = s.position.distance(prev_pos);
            assert!(
                (seg - step).abs() < 0.35,
                "Arc-length step mismatch: got {seg}, expected ~{step}"
            );
            assert!((s.tangent.length() - 1.0).abs() < 1e-4);
            assert!(s.tangent.dot(s.right).abs() < 1e-4);
            prev_pos = s.position;
        }
    }

    #[test]
    fn grid_4x4_single_lane_topology_and_mixed_edge_upgrade_ready() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        assert_eq!(graph.nodes.len(), 16);
        // 4x4 grid has 24 undirected edges -> 48 directed RoadEdges.
        assert_eq!(graph.edges.len(), 48);
        assert!(graph.edges.iter().all(|e| e.lanes.len() == 1));
        assert!((graph.nodes[0].radius - (graph.lane_width + 2.4)).abs() < 1e-4);

        // Verify right-hand lane offsets oppose each other on bidirectional pairs.
        let east = graph
            .edges
            .iter()
            .find(|e| e.start_node == 0 && e.end_node == 1)
            .unwrap();
        let west = graph
            .edges
            .iter()
            .find(|e| e.start_node == 1 && e.end_node == 0)
            .unwrap();
        let p_east = east.sample_lane(east.length() * 0.5, 0).position;
        let p_west = west.sample_lane(west.length() * 0.5, 0).position;
        // Eastbound lane sits south (+Y) of centerline; westbound lane sits north (-Y).
        assert!(p_east.y > p_west.y);

        // Adding a multi-lane directed edge expands connecting node radii cleanly.
        let extra_id = graph.add_directed_road(0, 4, 2, graph.lane_width);
        assert_eq!(graph.edges[extra_id].lanes.len(), 2);
        assert!((graph.nodes[0].radius - (2.0 * graph.lane_width + 2.4)).abs() < 1e-4);
        assert!((graph.nodes[4].radius - (2.0 * graph.lane_width + 2.4)).abs() < 1e-4);
        // Unrelated nodes keep the single-lane intersection radius.
        assert!((graph.nodes[15].radius - (graph.lane_width + 2.4)).abs() < 1e-4);
    }

    #[test]
    fn grid_4x4_topology_and_traffic_light_cycle() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 2);
        assert_eq!(graph.nodes.len(), 16);
        // 4x4 grid has 24 undirected edges -> 48 directed RoadEdges.
        assert_eq!(graph.edges.len(), 48);
        assert!(graph.edges.iter().all(|e| e.lanes.len() == 2));

        // Verify right-hand lane offsets oppose each other on bidirectional pairs.
        let east = graph
            .edges
            .iter()
            .find(|e| e.start_node == 0 && e.end_node == 1)
            .unwrap();
        let west = graph
            .edges
            .iter()
            .find(|e| e.start_node == 1 && e.end_node == 0)
            .unwrap();
        let p_east = east.sample_lane(east.length() * 0.5, 0).position;
        let p_west = west.sample_lane(west.length() * 0.5, 0).position;
        // Eastbound lane sits south (+Y) of centerline; westbound lane sits north (-Y).
        assert!(p_east.y > p_west.y);

        // Verify traffic lights cycle cleanly through Green -> Yellow -> AllRed -> Switch.
        let mut light = TrafficLightState::new(SignalAxis::NorthSouth, 0.0);
        assert_eq!(
            light.signal_for_axis(SignalAxis::NorthSouth),
            LightPhase::Green
        );
        light.advance(light.green_duration + 0.1);
        assert_eq!(
            light.signal_for_axis(SignalAxis::NorthSouth),
            LightPhase::Yellow
        );
        light.advance(light.yellow_duration + 0.1);
        assert_eq!(
            light.signal_for_axis(SignalAxis::NorthSouth),
            LightPhase::AllRed
        );
        light.advance(light.all_red_duration + 0.1);
        assert_eq!(light.active_axis, SignalAxis::EastWest);
        assert_eq!(
            light.signal_for_axis(SignalAxis::EastWest),
            LightPhase::Green
        );

        // Ensure cycling an intersection rule updates the graph revision.
        let rev_before = graph.geometry_revision;
        assert!(graph.cycle_intersection_rule(0).is_some());
        assert_ne!(graph.geometry_revision, rev_before);
    }

    #[test]
    fn all_intersections_start_as_all_way_stops() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        assert_eq!(graph.nodes.len(), 16);
        assert!(graph.nodes.iter().all(|node| matches!(
            node.rule,
            TrafficRule::StopSign { min_stop_time }
                if (min_stop_time - DEFAULT_STOP_SIGN_MIN_TIME).abs() < 1e-6
        )));

        // Verify clicking cycles StopSign -> TrafficLight -> Roundabout -> Yield -> StopSign.
        assert!(matches!(
            graph.cycle_intersection_rule(0),
            Some(TrafficRule::TrafficLight(_))
        ));
        assert!(matches!(
            graph.cycle_intersection_rule(0),
            Some(TrafficRule::Roundabout { .. })
        ));
        assert!(matches!(
            graph.cycle_intersection_rule(0),
            Some(TrafficRule::Yield)
        ));
        assert!(matches!(
            graph.cycle_intersection_rule(0),
            Some(TrafficRule::StopSign { .. })
        ));
    }
}
