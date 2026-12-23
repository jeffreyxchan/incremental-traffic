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
const ARC_LENGTH_SAMPLES: usize = 48;

/// Zero-dependency deterministic SplitMix64 PRNG so map generation and traffic
/// simulations reproduce identically on native builds and WebAssembly.
#[derive(Clone, Debug)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn state(&self) -> u64 {
        self.state
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_usize(&mut self, upper_exclusive: usize) -> usize {
        if upper_exclusive <= 1 {
            return 0;
        }
        (self.next_u64() % upper_exclusive as u64) as usize
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // 24 bits of mantissa precision in [0.0, 1.0).
        let bits = (self.next_u64() >> 40) as u32;
        bits as f32 / (1u32 << 24) as f32
    }

    #[inline]
    pub fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32()
    }
}

/// Deterministically hashes an arbitrary seed string (text or numeric) into a 64-bit seed
/// using FNV-1a followed by SplitMix64 avalanche mixing.
pub fn hash_seed(seed_text: &str) -> u64 {
    let trimmed = seed_text.trim();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in trimmed.as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    let mut rng = DeterministicRng::new(hash ^ (trimmed.len() as u64).wrapping_mul(0x9E37_79B9));
    let _ = rng.next_u64();
    rng.next_u64()
}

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

/// Selectable intersection traffic-control type used by the side tool menu and rule setters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrafficRuleKind {
    StopSign,
    Yield,
    TrafficLight,
    Roundabout,
}

/// Which approach arm at a 3-way [`IntersectionNode`] must yield to the other two roads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YieldArm {
    /// Incoming directed road edge (`RoadId` with `end_node == node.id`) that must yield.
    IncomingRoad(RoadId),
    /// Off-map expansion stub (`ExpansionStub::id` attached to `node.id`) that must yield.
    ExpansionStub(usize),
}

impl YieldArm {
    #[inline]
    pub const fn matches_road(self, road_id: RoadId) -> bool {
        matches!(self, YieldArm::IncomingRoad(id) if id == road_id)
    }
}

impl TrafficRuleKind {
    /// Ordered list of upgrade options shown in the left intersection tool menu
    /// (excludes All-Way Stop, which is the base state restored when removing an upgrade).
    pub const UPGRADE_TOOLS: &'static [TrafficRuleKind] = &[
        TrafficRuleKind::Yield,
        TrafficRuleKind::TrafficLight,
        TrafficRuleKind::Roundabout,
    ];

    /// All 4 intersection rule kinds supported by the simulation.
    #[allow(dead_code)]
    pub const ALL: &'static [TrafficRuleKind] = &[
        TrafficRuleKind::StopSign,
        TrafficRuleKind::Yield,
        TrafficRuleKind::TrafficLight,
        TrafficRuleKind::Roundabout,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            TrafficRuleKind::StopSign => "All-Way Stop",
            TrafficRuleKind::Yield => "Yield",
            TrafficRuleKind::TrafficLight => "Traffic Light",
            TrafficRuleKind::Roundabout => "Roundabout",
        }
    }

    /// Instantiates a fresh non-Yield [`TrafficRule`] with default parameters for this kind.
    /// Returns `None` for [`TrafficRuleKind::Yield`], which requires choosing a yielding street on a 3-way intersection.
    pub fn default_rule(self) -> Option<TrafficRule> {
        match self {
            TrafficRuleKind::StopSign => Some(TrafficRule::StopSign {
                min_stop_time: DEFAULT_STOP_SIGN_MIN_TIME,
            }),
            TrafficRuleKind::Yield => None,
            TrafficRuleKind::TrafficLight => Some(TrafficRule::TrafficLight(
                TrafficLightState::new(SignalAxis::NorthSouth, 0.0),
            )),
            TrafficRuleKind::Roundabout => Some(TrafficRule::Roundabout { inner_radius: 5.85 }),
        }
    }
}

/// Placement rule governing how vehicles negotiate an [`IntersectionNode`].
#[derive(Clone, Copy, Debug)]
pub enum TrafficRule {
    /// 3-way yield junction: only `yield_arm` yields; cars on the other two roads never slow down.
    Yield { yield_arm: YieldArm },
    /// All-way stop sign: vehicles must halt briefly at the stop bar before entering.
    StopSign { min_stop_time: f32 },
    /// Timed two-axis traffic light.
    TrafficLight(TrafficLightState),
    /// Roundabout junction: multi-vehicle counter-clockwise circulation with ring-yield semantics.
    Roundabout { inner_radius: f32 },
}

impl TrafficRule {
    /// Returns the matching [`TrafficRuleKind`] discriminant for this rule.
    pub const fn kind(self) -> TrafficRuleKind {
        match self {
            TrafficRule::Yield { .. } => TrafficRuleKind::Yield,
            TrafficRule::StopSign { .. } => TrafficRuleKind::StopSign,
            TrafficRule::TrafficLight(_) => TrafficRuleKind::TrafficLight,
            TrafficRule::Roundabout { .. } => TrafficRuleKind::Roundabout,
        }
    }

    pub const fn label(&self) -> &'static str {
        self.kind().label()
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
    /// Vehicle ID currently holding exclusive traversal priority (used for StopSign).
    pub active_vehicle: Option<usize>,
    /// Axis currently traversing a signalized intersection to avoid cross-axis clipping during phase change.
    pub active_axis: Option<SignalAxis>,
    /// Unit approach vector of the occupant to avoid angled Y-junction collisions on shared signal axes.
    pub active_approach_dir: Option<Vec2>,
    /// Number of vehicles currently inside the intersection box.
    pub occupants: u32,
    /// Fail-safe release timer so a paused or deleted vehicle can never deadlock a node.
    pub hold_timer: f32,
}

/// Computes the enlarged outer junction radius when an intersection becomes a roundabout.
#[inline]
pub fn roundabout_outer_radius(base_radius: f32) -> f32 {
    base_radius + 6.0
}

/// Computes the landscaped center island radius for a roundabout of outer radius `outer_radius`.
#[inline]
pub fn roundabout_inner_radius(outer_radius: f32) -> f32 {
    (outer_radius * 0.48).clamp(3.2, 6.8)
}

/// A graph vertex connecting incoming and outgoing [`RoadEdge`]s.
#[derive(Clone, Debug)]
pub struct IntersectionNode {
    pub id: NodeId,
    pub position: Vec2,
    pub radius: f32,
    pub base_radius: f32,
    pub rule: TrafficRule,
    /// Unit vector defining the node's local "East-West" signal axis for angled/organic intersections.
    pub signal_basis: Vec2,
    pub occupancy: IntersectionOccupancy,
    pub incoming_roads: Vec<RoadId>,
    pub outgoing_roads: Vec<RoadId>,
    /// Indices into [`RoadGraph::expansion_stubs`] for roads leading off the unlocked map edge.
    pub expansion_stubs: Vec<usize>,
}

impl IntersectionNode {
    pub fn new(id: NodeId, position: Vec2, radius: f32, rule: TrafficRule) -> Self {
        let mut node = Self {
            id,
            position,
            radius,
            base_radius: radius,
            rule,
            signal_basis: Vec2::X,
            occupancy: IntersectionOccupancy::default(),
            incoming_roads: Vec::new(),
            outgoing_roads: Vec::new(),
            expansion_stubs: Vec::new(),
        };
        node.sync_radius_for_rule();
        node
    }

    /// Total number of connected road arms at this intersection (internal roads + off-map stubs).
    #[inline]
    pub fn connected_road_count(&self) -> usize {
        self.outgoing_roads.len().max(self.incoming_roads.len()) + self.expansion_stubs.len()
    }

    /// Synchronizes `radius` (and roundabout `inner_radius`) from `base_radius` and `rule`.
    pub fn sync_radius_for_rule(&mut self) {
        match self.rule {
            TrafficRule::Roundabout {
                ref mut inner_radius,
            } => {
                self.radius = roundabout_outer_radius(self.base_radius);
                *inner_radius = roundabout_inner_radius(self.radius);
            }
            _ => {
                self.radius = self.base_radius;
            }
        }
    }

    /// Sets a new traffic rule, updates node sizing, and clears occupancy locks.
    pub fn set_rule(&mut self, rule: TrafficRule) {
        self.rule = rule;
        self.sync_radius_for_rule();
        self.occupancy = IntersectionOccupancy::default();
    }

    /// Expands `base_radius` if newly attached roads require a wider junction footprint.
    pub fn ensure_min_base_radius(&mut self, required_base_radius: f32) {
        if required_base_radius > self.base_radius {
            self.base_radius = required_base_radius;
        }
        self.sync_radius_for_rule();
    }

    /// Maps a world-space `approach_dir` onto this intersection's local [`SignalAxis`].
    #[inline]
    pub fn axis_for_approach(&self, approach_dir: Vec2) -> SignalAxis {
        let bx = self.signal_basis.normalize_or_zero();
        let bx = if bx.length_squared() > 0.5 {
            bx
        } else {
            Vec2::X
        };
        let by = Vec2::new(-bx.y, bx.x);
        let local = Vec2::new(approach_dir.dot(bx), approach_dir.dot(by));
        SignalAxis::from_direction(local)
    }

    /// Advances signal state and occupancy safety timers.
    pub fn update(&mut self, dt: f32) {
        if let TrafficRule::TrafficLight(ref mut light) = self.rule {
            light.advance(dt);
        }

        if self.occupancy.occupants > 0 || self.occupancy.active_vehicle.is_some() {
            self.occupancy.hold_timer += dt;
            let fail_safe_timeout = match self.rule {
                TrafficRule::Roundabout { .. } => 10.0,
                _ => 4.0,
            };
            // Safety valve: release stale reservations if a vehicle takes abnormally long.
            if self.occupancy.hold_timer > fail_safe_timeout {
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
        let axis = self.axis_for_approach(approach_dir);
        let dir_norm = approach_dir.normalize_or_zero();

        match self.rule {
            TrafficRule::TrafficLight(light) => {
                if light.signal_for_axis(axis) != LightPhase::Green {
                    return ApproachClearance::HoldAtStopLine;
                }
                // Wait until any cross-axis or non-collinear traffic finishes clearing the box.
                if self.occupancy.occupants > 0 {
                    if self.occupancy.active_axis.is_some_and(|a| a != axis) {
                        return ApproachClearance::HoldAtStopLine;
                    }
                    if self
                        .occupancy
                        .active_approach_dir
                        .is_some_and(|active_dir| active_dir.dot(dir_norm).abs() < 0.45)
                    {
                        return ApproachClearance::HoldAtStopLine;
                    }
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
            // Per-street Yield conflict checks & roundabout ring physics are evaluated
            // against live approaching vehicles inside `TrafficSimulation`.
            TrafficRule::Yield { .. } | TrafficRule::Roundabout { .. } => ApproachClearance::Proceed,
        }
    }

    /// Claims traversal occupancy when a vehicle commits to entering the intersection box.
    pub fn claim(&mut self, vehicle_id: usize, approach_dir: Vec2) {
        let axis = self.axis_for_approach(approach_dir);
        if !matches!(self.rule, TrafficRule::Roundabout { .. })
            && self.occupancy.active_vehicle.is_none()
        {
            self.occupancy.active_vehicle = Some(vehicle_id);
        }
        self.occupancy.active_axis = Some(axis);
        self.occupancy.active_approach_dir = Some(approach_dir.normalize_or_zero());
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
            self.occupancy.active_approach_dir = None;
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
    #[allow(dead_code)]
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

/// Piecewise cubic Bézier path parameterized continuously by total 1D arc length.
#[derive(Clone, Debug, Default)]
pub struct CompositeSpline1D {
    segments: Vec<Spline1D>,
    cumulative_lengths: Vec<f32>,
    total_length: f32,
}

impl CompositeSpline1D {
    pub fn new(segments: Vec<Spline1D>) -> Self {
        let mut cumulative_lengths = Vec::with_capacity(segments.len());
        let mut accum = 0.0f32;
        for seg in &segments {
            accum += seg.length();
            cumulative_lengths.push(accum);
        }
        Self {
            segments,
            cumulative_lengths,
            total_length: accum.max(0.001),
        }
    }

    #[inline]
    pub fn length(&self) -> f32 {
        self.total_length
    }

    #[inline]
    pub fn segments(&self) -> &[Spline1D] {
        &self.segments
    }

    pub fn sample_at_distance(&self, distance: f32) -> SplineSample {
        if self.segments.is_empty() {
            return SplineSample {
                position: Vec2::ZERO,
                tangent: Vec2::X,
                right: Vec2::Y,
            };
        }
        let d = distance.clamp(0.0, self.total_length);
        for (idx, &end_d) in self.cumulative_lengths.iter().enumerate() {
            if d <= end_d || idx + 1 == self.segments.len() {
                let start_d = if idx == 0 {
                    0.0
                } else {
                    self.cumulative_lengths[idx - 1]
                };
                return self.segments[idx].sample_at_distance((d - start_d).max(0.0));
            }
        }
        self.segments
            .last()
            .unwrap()
            .sample_at_distance(self.segments.last().unwrap().length())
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

/// Geometry and lane parameters describing a traversal through a roundabout intersection.
#[derive(Clone, Copy, Debug)]
pub struct RoundaboutTurnParams {
    pub center: Vec2,
    pub outer_radius: f32,
    pub inner_radius: f32,
    pub start_pos: Vec2,
    pub start_dir: Vec2,
    pub start_lane_index: LaneIndex,
    pub start_lane_count: usize,
    pub end_pos: Vec2,
    pub end_dir: Vec2,
    pub end_lane_index: LaneIndex,
    pub end_lane_count: usize,
}

/// Closed-form angular & radial metadata for a [`RoundaboutTurnParams`] traversal.
#[derive(Clone, Copy, Debug)]
pub struct RoundaboutArcGeometry {
    pub r_start: f32,
    pub r_end: f32,
    pub theta_in: f32,
    pub pt_sweep: f32,
    pub theta_enter: f32,
    pub theta_exit: f32,
    pub arc_sweep: f32,
}

impl RoundaboutTurnParams {
    /// Computes the circulating ring radii and counter-clockwise polar sweep angles in O(1).
    pub fn arc_geometry(self) -> RoundaboutArcGeometry {
        let island_curb_r = self.inner_radius + 0.8;
        let min_r = (island_curb_r + 1.1).min((self.outer_radius - 0.5).max(1.0));
        let max_r = (self.outer_radius - 1.1).max(min_r);

        let lane_ring_radius = |lane_idx: LaneIndex, lane_count: usize| -> f32 {
            let count = lane_count.max(1);
            let idx = lane_idx.min(count - 1);
            let frac = (idx as f32 + 0.5) / count as f32;
            min_r + (max_r - min_r) * frac
        };

        let r_start = lane_ring_radius(self.start_lane_index, self.start_lane_count);
        let r_end = lane_ring_radius(self.end_lane_index, self.end_lane_count);

        let v_in = self.start_pos - self.center;
        let v_out = self.end_pos - self.center;
        let theta_in = v_in.y.atan2(v_in.x);
        let theta_out = v_out.y.atan2(v_out.x);

        // In screen coordinates (+X right, +Y down), right-hand traffic circulates
        // counter-clockwise around the center island, which decreases polar angle `theta`.
        let mut pt_sweep = (theta_in - theta_out).rem_euclid(std::f32::consts::TAU);
        if pt_sweep < 0.05 {
            pt_sweep += std::f32::consts::TAU;
        }

        let delta = 0.42f32.min(pt_sweep * 0.44);
        let theta_enter = theta_in - delta;
        let arc_sweep = (pt_sweep - 2.0 * delta).max(0.0);
        let theta_exit = theta_enter - arc_sweep;

        RoundaboutArcGeometry {
            r_start,
            r_end,
            theta_in,
            pt_sweep,
            theta_enter,
            theta_exit,
            arc_sweep,
        }
    }
}

const ROUNDABOUT_ARC_SAMPLES: usize = 16;

pub struct RoundaboutCurve {
    center: Vec2,
    r_start: f32,
    r_end: f32,
    theta_enter: f32,
    arc_sweep: f32,
    arc_table: [f32; ROUNDABOUT_ARC_SAMPLES + 1],
    arc_len: f32,
    entry_spline: Spline1D,
    exit_spline: Spline1D,
    geom: RoundaboutArcGeometry,
}

impl RoundaboutCurve {
    pub fn new(params: RoundaboutTurnParams) -> Self {
        let start_dir = params.start_dir.normalize_or_zero();
        let end_dir = params.end_dir.normalize_or_zero();
        let start_dir = if start_dir.length_squared() > 1e-6 {
            start_dir
        } else {
            Vec2::X
        };
        let end_dir = if end_dir.length_squared() > 1e-6 {
            end_dir
        } else {
            Vec2::X
        };

        let geom = params.arc_geometry();
        let r_start = geom.r_start;
        let r_end = geom.r_end;
        let theta_enter = geom.theta_enter;
        let arc_sweep = geom.arc_sweep;
        let theta_exit = geom.theta_exit;

        let p_enter =
            params.center + Vec2::new(theta_enter.cos(), theta_enter.sin()) * r_start;
        let t_enter = Vec2::new(theta_enter.sin(), -theta_enter.cos());

        let p_exit = params.center + Vec2::new(theta_exit.cos(), theta_exit.sin()) * r_end;
        let t_exit = Vec2::new(theta_exit.sin(), -theta_exit.cos());

        let chord_in = params.start_pos.distance(p_enter);
        let h_in = (chord_in * 0.36).clamp(0.4, 8.0);
        let entry_spline = Spline1D::cubic(
            params.start_pos,
            params.start_pos + start_dir * h_in,
            p_enter - t_enter * h_in,
            p_enter,
        );

        let chord_out = p_exit.distance(params.end_pos);
        let h_out = (chord_out * 0.36).clamp(0.4, 8.0);
        let exit_spline = Spline1D::cubic(
            p_exit,
            p_exit + t_exit * h_out,
            params.end_pos - end_dir * h_out,
            params.end_pos,
        );

        let mut arc_table = [0.0f32; ROUNDABOUT_ARC_SAMPLES + 1];
        let arc_len = if arc_sweep <= 1e-4 {
            0.0
        } else if (r_start - r_end).abs() < 1e-3 {
            let len = 0.5 * (r_start + r_end) * arc_sweep;
            for (i, slot) in arc_table.iter_mut().enumerate() {
                *slot = len * (i as f32 / ROUNDABOUT_ARC_SAMPLES as f32);
            }
            len
        } else {
            let mut prev = p_enter;
            let mut accum = 0.0f32;
            for (i, slot) in arc_table.iter_mut().enumerate().skip(1) {
                let tau = i as f32 / ROUNDABOUT_ARC_SAMPLES as f32;
                let r = eval_smooth_radius(r_start, r_end, tau);
                let theta = theta_enter - tau * arc_sweep;
                let pt = params.center + Vec2::new(theta.cos(), theta.sin()) * r;
                accum += pt.distance(prev);
                *slot = accum;
                prev = pt;
            }
            accum
        };

        Self {
            center: params.center,
            r_start,
            r_end,
            theta_enter,
            arc_sweep,
            arc_table,
            arc_len,
            entry_spline,
            exit_spline,
            geom,
        }
    }

    #[inline]
    pub fn geometry(&self) -> RoundaboutArcGeometry {
        self.geom
    }

    #[inline]
    pub fn total_length(&self) -> f32 {
        (self.entry_spline.length() + self.arc_len + self.exit_spline.length()).max(0.001)
    }

    fn sample_arc_at_distance(&self, s_arc: f32) -> SplineSample {
        let tau = if (self.r_start - self.r_end).abs() < 1e-3 || self.arc_len <= 1e-5 {
            (s_arc / self.arc_len.max(1e-6)).clamp(0.0, 1.0)
        } else {
            let d = s_arc.clamp(0.0, self.arc_len);
            let mut lo = 0usize;
            let mut hi = ROUNDABOUT_ARC_SAMPLES;
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                if self.arc_table[mid] <= d {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let seg_start = self.arc_table[lo];
            let seg_end = self.arc_table[hi];
            let frac = ((d - seg_start) / (seg_end - seg_start).max(1e-6)).clamp(0.0, 1.0);
            (lo as f32 + frac) / ROUNDABOUT_ARC_SAMPLES as f32
        };

        let r = eval_smooth_radius(self.r_start, self.r_end, tau);
        let dr_dtau = (self.r_end - self.r_start) * (6.0 * tau * (1.0 - tau));
        let theta = self.theta_enter - tau * self.arc_sweep;
        let radial = Vec2::new(theta.cos(), theta.sin());
        let ccw_tangent = Vec2::new(theta.sin(), -theta.cos());
        let deriv = radial * dr_dtau + ccw_tangent * (r * self.arc_sweep);
        let tangent = if deriv.length_squared() > 1e-6 {
            deriv.normalize()
        } else {
            ccw_tangent
        };
        let right = Vec2::new(-tangent.y, tangent.x);
        SplineSample {
            position: self.center + radial * r,
            tangent,
            right,
        }
    }

    pub fn sample(&self, u: f32) -> SplineSample {
        let total = self.total_length();
        let s = u.clamp(0.0, 1.0) * total;
        let entry_len = self.entry_spline.length();

        if s <= entry_len {
            self.entry_spline.sample_at_distance(s)
        } else if s <= entry_len + self.arc_len && self.arc_len > 1e-5 {
            self.sample_arc_at_distance(s - entry_len)
        } else {
            let exit_s = (s - entry_len - self.arc_len).clamp(0.0, self.exit_spline.length());
            self.exit_spline.sample_at_distance(exit_s)
        }
    }
}

#[inline]
fn eval_smooth_radius(r0: f32, r1: f32, tau: f32) -> f32 {
    let t = tau.clamp(0.0, 1.0);
    r0 + (r1 - r0) * (t * t * (3.0 - 2.0 * t))
}

/// Returns the total 2D arc length (meters) of a roundabout traversal curve.
pub fn roundabout_turn_length(params: RoundaboutTurnParams) -> f32 {
    RoundaboutCurve::new(params).total_length()
}

/// Evaluates a smooth C1-continuous, arc-length parameterized roundabout traversal
/// at normalized parameter `u ∈ [0, 1]`, circling counter-clockwise around the center island.
pub fn sample_roundabout_turn(params: RoundaboutTurnParams, u: f32) -> SplineSample {
    RoundaboutCurve::new(params).sample(u)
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

/// A directed multi-lane road segment between two [`IntersectionNode`]s.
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

/// A bidirectional road stub extending past the active map edge toward an
/// unbuilt/locked region for future map expansion.
#[derive(Clone, Debug)]
pub struct ExpansionStub {
    pub id: usize,
    pub node_id: NodeId,
    pub lane_count: usize,
    pub lane_width: f32,
    pub direction: Vec2,
    pub spline: Spline1D,
}

impl ExpansionStub {
    /// Total paved width of both opposing lanes on this road stub.
    #[inline]
    pub fn total_width(&self) -> f32 {
        self.lane_count as f32 * self.lane_width
    }

    #[inline]
    pub fn length(&self) -> f32 {
        self.spline.length()
    }
}

/// Facility footprint and driveway clearance zone avoided during region expansion.
#[derive(Clone, Copy, Debug)]
pub struct BlockedFacilityZone {
    pub host_node: NodeId,
    pub center: Vec2,
    pub host_pos: Vec2,
    pub gate_pos: Vec2,
    pub half_size: f32,
}

/// Validated candidate region branching off an existing [`ExpansionStub`].
#[derive(Clone, Debug)]
pub struct PlannedExpansion {
    pub stub_idx: usize,
    pub anchor_node: NodeId,
    pub bridge_spline: Spline1D,
    pub new_positions: Vec<Vec2>,
    pub new_radii: Vec<f32>,
    pub new_bases: Vec<Vec2>,
    pub new_edges: Vec<(usize, usize, Vec2, Vec2)>,
    /// Optional loop connections `(local_node, existing_node, consumed_stub, p1, p2)`
    /// stitching the expanded district back into nearby existing intersections/stubs.
    pub tie_edges: Vec<(usize, NodeId, Option<usize>, Vec2, Vec2)>,
    /// Distinct indices into [`RoadGraph::expansion_stubs`] consumed by this expansion.
    pub consumed_stubs: Vec<usize>,
    pub new_stubs: Vec<(usize, Vec2, Spline1D)>,
    pub clearance_score: f32,
}

/// Result returned when applying a [`PlannedExpansion`] to a [`RoadGraph`].
#[derive(Clone, Debug)]
pub struct ExpandedRegionResult {
    pub new_nodes: Vec<NodeId>,
    #[allow(dead_code)]
    pub anchor_node: NodeId,
    #[allow(dead_code)]
    pub tie_nodes: Vec<NodeId>,
}

/// Complete directional road network graph plus layout metadata for rendering.
#[derive(Clone, Debug)]
pub struct RoadGraph {
    pub nodes: Vec<IntersectionNode>,
    pub edges: Vec<RoadEdge>,
    pub expansion_stubs: Vec<ExpansionStub>,
    pub grid_cols: usize,
    pub grid_rows: usize,
    pub block_spacing: f32,
    pub lane_width: f32,
    pub seed: u64,
    pub is_procedural: bool,
    pub bounds_min: Vec2,
    pub bounds_max: Vec2,
    /// Incremented whenever the graph topology or geometry changes so GPU static buffers rebuild.
    pub geometry_revision: u64,
}

impl RoadGraph {
    /// Builds a clean `cols x rows` intersection grid with bidirectional multi-lane road corridors.
    #[allow(dead_code)]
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
        let half_w = 0.5 * cols as f32 * block_spacing;
        let half_h = 0.5 * rows as f32 * block_spacing;

        let mut graph = Self {
            nodes: Vec::with_capacity(cols * rows),
            edges: Vec::with_capacity((cols * (rows - 1) + rows * (cols - 1)) * 2),
            expansion_stubs: Vec::new(),
            grid_cols: cols,
            grid_rows: rows,
            block_spacing,
            lane_width,
            seed: 0,
            is_procedural: false,
            bounds_min: Vec2::new(-half_w, -half_h),
            bounds_max: Vec2::new(half_w, half_h),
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
        for r in 0..rows {
            for c in 0..cols {
                let a = r * cols + c;
                if c + 1 < cols {
                    let b = r * cols + (c + 1);
                    graph.add_bidirectional_road(a, b, lanes_per_direction, lane_width);
                }
                if r + 1 < rows {
                    let b = (r + 1) * cols + c;
                    graph.add_bidirectional_road(a, b, lanes_per_direction, lane_width);
                }
            }
        }

        graph
    }

    /// Deterministically generates an organic, curvy, non-grid road network from `seed`
    /// where every intersection connects 3 or 4 roads (including off-map expansion stubs).
    pub fn new_organic(seed: u64, lanes_per_direction: usize) -> Self {
        assert!(lanes_per_direction >= 1, "Roads need at least 1 lane");

        let mut rng = DeterministicRng::new(seed ^ 0xA076_1D64_78BD_642F);
        let lane_width = 3.8f32;
        let half_corridor_width = lane_width * lanes_per_direction as f32;
        let base_radius = half_corridor_width + 2.4;

        // 1. Place 7..=9 intersections with generous road separation so longer roads create
        //    interior city blocks wide enough for facility pads inside the starting network.
        let target_nodes = 7 + rng.next_usize(3);
        let half_w = rng.range_f32(235.0, 290.0);
        let half_h = rng.range_f32(175.0, 225.0);
        let tilt = rng.range_f32(-0.52, 0.52);
        let cos_t = tilt.cos();
        let sin_t = tilt.sin();
        let lobe_phase_a = rng.range_f32(0.0, std::f32::consts::TAU);
        let lobe_phase_b = rng.range_f32(0.0, std::f32::consts::TAU);
        let lobe_amp_a = rng.range_f32(0.06, 0.14);
        let lobe_amp_b = rng.range_f32(0.05, 0.12);

        let mut positions: Vec<Vec2> = Vec::with_capacity(target_nodes);
        // Seed one slightly off-center hub node so interior loops form naturally.
        positions.push(Vec2::new(
            rng.range_f32(-30.0, 30.0),
            rng.range_f32(-24.0, 24.0),
        ));

        let mut min_node_dist = 136.0f32;
        let mut attempts = 0usize;
        while positions.len() < target_nodes && attempts < 1400 {
            attempts += 1;
            if attempts == 550 && positions.len() < target_nodes {
                min_node_dist = 116.0;
            }
            if attempts == 1000 && positions.len() < target_nodes {
                min_node_dist = 98.0;
            }
            let angle = rng.range_f32(0.0, std::f32::consts::TAU);
            let radial_mod =
                1.0 + lobe_amp_a * (2.0 * angle + lobe_phase_a).sin()
                    + lobe_amp_b * (3.0 * angle + lobe_phase_b).cos();
            let r = rng.next_f32().sqrt() * radial_mod.clamp(0.76, 1.16);
            let lx = angle.cos() * r * half_w;
            let ly = angle.sin() * r * half_h;
            let candidate = Vec2::new(lx * cos_t - ly * sin_t, lx * sin_t + ly * cos_t);

            if positions
                .iter()
                .all(|p| p.distance_squared(candidate) >= min_node_dist * min_node_dist)
            {
                positions.push(candidate);
            }
        }

        // Light relaxation pass to smooth tight clusters while preserving organic variety.
        let mut n = positions.len();
        for _ in 0..5 {
            let mut forces = vec![Vec2::ZERO; n];
            for i in 0..n {
                for j in (i + 1)..n {
                    let delta = positions[j] - positions[i];
                    let dist = delta.length().max(0.01);
                    if dist < 138.0 {
                        let push = (delta / dist) * (138.0 - dist) * 0.26;
                        forces[i] -= push;
                        forces[j] += push;
                    }
                }
            }
            for i in 0..n {
                positions[i] += forces[i];
            }
        }

        // Center node cloud around world origin.
        let (mut min_p, mut max_p) = (positions[0], positions[0]);
        for &p in &positions {
            min_p = min_p.min(p);
            max_p = max_p.max(p);
        }
        let center_offset = (min_p + max_p) * 0.5;
        for p in &mut positions {
            *p -= center_offset;
        }

        // 2. Build a connected planar undirected edge list (EMST + chords + off-map stubs)
        //    so every intersection has 3 or 4 connected roads and >= 2 internal roads.
        let mut pairs: Vec<(usize, usize, f32)> = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                pairs.push((i, j, positions[i].distance(positions[j])));
            }
        }
        pairs.sort_by(|a, b| a.2.total_cmp(&b.2));

        let mut undirected_edges: Vec<(usize, usize)> = Vec::new();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut uf: Vec<usize> = (0..n).collect();

        fn uf_find(uf: &mut [usize], mut x: usize) -> usize {
            while uf[x] != x {
                uf[x] = uf[uf[x]];
                x = uf[x];
            }
            x
        }

        // 2a. Euclidean Minimum Spanning Tree (capping vertex degree at 4 whenever possible).
        for &(u, v, _) in &pairs {
            if adj[u].len() >= 4 || adj[v].len() >= 4 {
                continue;
            }
            let ru = uf_find(&mut uf, u);
            let rv = uf_find(&mut uf, v);
            if ru != rv {
                uf[ru] = rv;
                undirected_edges.push((u, v));
                adj[u].push(v);
                adj[v].push(u);
            }
        }
        // Safety fallback if degree-4 cap prevented connecting any remaining component.
        for &(u, v, _) in &pairs {
            let ru = uf_find(&mut uf, u);
            let rv = uf_find(&mut uf, v);
            if ru != rv {
                uf[ru] = rv;
                undirected_edges.push((u, v));
                adj[u].push(v);
                adj[v].push(u);
            }
        }

        #[derive(Clone, Copy)]
        struct PlannedStub {
            node: usize,
            dir: Vec2,
            length: f32,
        }

        let can_add_chord_with_stubs = |u: usize,
                                        v: usize,
                                        pos: &[Vec2],
                                        edges: &[(usize, usize)],
                                        adj_list: &[Vec<usize>],
                                        stubs: &[PlannedStub],
                                        min_angle_rad: f32,
                                        node_clearance: f32,
                                        seg_clearance: f32,
                                        max_degree: usize|
         -> bool {
            if u == v || adj_list[u].contains(&v) {
                return false;
            }
            let stubs_u = stubs.iter().filter(|s| s.node == u).count();
            let stubs_v = stubs.iter().filter(|s| s.node == v).count();
            if adj_list[u].len() + stubs_u >= max_degree
                || adj_list[v].len() + stubs_v >= max_degree
            {
                return false;
            }
            let pa = pos[u];
            let pb = pos[v];
            let dir_uv = (pb - pa).normalize_or_zero();
            let min_cos = min_angle_rad.cos();

            for &nbr in &adj_list[u] {
                let d = (pos[nbr] - pa).normalize_or_zero();
                if d.dot(dir_uv) > min_cos {
                    return false;
                }
            }
            for &nbr in &adj_list[v] {
                let d = (pos[nbr] - pb).normalize_or_zero();
                if d.dot(-dir_uv) > min_cos {
                    return false;
                }
            }
            for s in stubs {
                if s.node == u && s.dir.dot(dir_uv) > min_cos {
                    return false;
                }
                if s.node == v && s.dir.dot(-dir_uv) > min_cos {
                    return false;
                }
            }

            let node_clear_sq = node_clearance * node_clearance;
            for (w, &pw) in pos.iter().enumerate() {
                if w != u && w != v && point_segment_dist_sq(pw, pa, pb) < node_clear_sq {
                    return false;
                }
            }

            for &(ea, eb) in edges {
                if ea == u || ea == v || eb == u || eb == v {
                    continue;
                }
                let pc = pos[ea];
                let pd = pos[eb];
                if segments_intersect(pa, pb, pc, pd)
                    || segment_segment_dist_sq(pa, pb, pc, pd) < seg_clearance * seg_clearance
                {
                    return false;
                }
            }
            for s in stubs {
                if s.node == u || s.node == v {
                    continue;
                }
                let sa = pos[s.node];
                let sb = sa + s.dir * s.length;
                if segments_intersect(pa, pb, sa, sb)
                    || segment_segment_dist_sq(pa, pb, sa, sb) < seg_clearance * seg_clearance
                {
                    return false;
                }
            }
            true
        };

        let find_clear_stub_dir = |u: usize,
                                   pos: &[Vec2],
                                   edges: &[(usize, usize)],
                                   adj_list: &[Vec<usize>],
                                   stubs: &[PlannedStub],
                                   min_angle_rad: f32,
                                   ray_clear: f32,
                                   stub_len: f32,
                                   rng_val: f32|
         -> Option<Vec2> {
            let pa = pos[u];
            let far = 1200.0f32;
            let min_cos = min_angle_rad.cos();
            let centroid = pos.iter().copied().sum::<Vec2>() / pos.len().max(1) as f32;
            let outward = (pa - centroid).normalize_or_zero();

            let mut best: Option<(Vec2, f32)> = None;
            let steps = 48usize;
            for k in 0..steps {
                let angle = (k as f32 / steps as f32 + rng_val) * std::f32::consts::TAU;
                let dir = Vec2::new(angle.cos(), angle.sin());

                // Check angular separation against all incident internal edges and stubs at `u`.
                let mut min_arm_dot = -1.0f32;
                let mut angle_ok = true;
                for &nbr in &adj_list[u] {
                    let d = (pos[nbr] - pa).normalize_or_zero();
                    let dot = d.dot(dir);
                    min_arm_dot = min_arm_dot.max(dot);
                    if dot > min_cos {
                        angle_ok = false;
                        break;
                    }
                }
                if !angle_ok {
                    continue;
                }
                for s in stubs {
                    if s.node == u {
                        let dot = s.dir.dot(dir);
                        min_arm_dot = min_arm_dot.max(dot);
                        if dot > min_cos {
                            angle_ok = false;
                            break;
                        }
                    }
                }
                if !angle_ok {
                    continue;
                }

                // Infinite-ray clearance guarantees the stub leads off the exterior perimeter.
                let ray_end = pa + dir * far;
                let stub_end = pa + dir * stub_len;

                let mut clear = true;
                for (w, &pw) in pos.iter().enumerate() {
                    if w == u {
                        continue;
                    }
                    let req = if adj_list[u].contains(&w) {
                        22.0
                    } else {
                        ray_clear
                    };
                    if point_segment_dist_sq(pw, pa, ray_end) < req * req {
                        clear = false;
                        break;
                    }
                }
                if !clear {
                    continue;
                }

                for &(ea, eb) in edges {
                    if ea == u || eb == u {
                        continue;
                    }
                    let pc = pos[ea];
                    let pd = pos[eb];
                    if segments_intersect(pa, ray_end, pc, pd)
                        || segment_segment_dist_sq(pa, ray_end, pc, pd)
                            < (ray_clear * 0.85).powi(2)
                    {
                        clear = false;
                        break;
                    }
                }
                if !clear {
                    continue;
                }

                for s in stubs {
                    if s.node == u {
                        continue;
                    }
                    let sa = pos[s.node];
                    let s_ray = sa + s.dir * far;
                    let s_end = sa + s.dir * s.length;
                    if segments_intersect(pa, ray_end, sa, s_ray)
                        || segment_segment_dist_sq(pa, stub_end, sa, s_end) < 44.0 * 44.0
                        || segment_segment_dist_sq(pa, ray_end, sa, s_ray) < 30.0 * 30.0
                    {
                        clear = false;
                        break;
                    }
                }
                if !clear {
                    continue;
                }

                // Score directions that balance intersection angles while pointing outward off-map.
                let angular_balance = 1.0 - min_arm_dot;
                let score = angular_balance * 2.0 + dir.dot(outward) * 0.85;
                if best.is_none_or(|(_, bs)| score > bs) {
                    best = Some((dir, score));
                }
            }
            best.map(|(d, _)| d)
        };

        let mut planned_stubs: Vec<PlannedStub> = Vec::new();
        let mut node_order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.next_usize(i + 1);
            node_order.swap(i, j);
        }

        // 2b. Eliminate internal degree-1 dead ends so every node has >= 2 internal roads.
        for &u in &node_order {
            if adj[u].len() >= 2 {
                continue;
            }
            let mut candidates: Vec<(usize, f32)> = (0..n)
                .filter(|&v| v != u)
                .map(|v| (v, positions[u].distance(positions[v]) * rng.range_f32(0.92, 1.08)))
                .collect();
            candidates.sort_by(|a, b| a.1.total_cmp(&b.1));

            let mut added = false;
            for &(min_deg, nc, sc) in &[
                (48.0f32, 33.0f32, 28.0f32),
                (36.0f32, 27.0f32, 22.0f32),
                (26.0f32, 22.0f32, 18.0f32),
            ] {
                for &(v, _) in &candidates {
                    if can_add_chord_with_stubs(
                        u,
                        v,
                        &positions,
                        &undirected_edges,
                        &adj,
                        &planned_stubs,
                        min_deg.to_radians(),
                        nc,
                        sc,
                        4,
                    ) {
                        undirected_edges.push((u, v));
                        adj[u].push(v);
                        adj[v].push(u);
                        added = true;
                        break;
                    }
                }
                if added {
                    break;
                }
            }
        }

        // 2c. Prioritize upgrading interior degree-2 nodes to >= 3 BEFORE adding optional
        //     cross-chords so interior junctions never get boxed in by degree-4 neighbors.
        let mut interior_deg2: Vec<usize> = node_order
            .iter()
            .copied()
            .filter(|&u| {
                adj[u].len() == 2
                    && find_clear_stub_dir(
                        u,
                        &positions,
                        &undirected_edges,
                        &adj,
                        &planned_stubs,
                        50.0f32.to_radians(),
                        36.0,
                        130.0,
                        0.0,
                    )
                    .is_none()
            })
            .collect();
        for &u in &interior_deg2 {
            if adj[u].len() >= 3 {
                continue;
            }
            let mut candidates: Vec<(usize, f32)> = (0..n)
                .filter(|&v| v != u)
                .map(|v| {
                    let deg_bonus = if adj[v].len() == 2 { 0.72 } else { 1.0 };
                    (
                        v,
                        positions[u].distance(positions[v]) * deg_bonus * rng.range_f32(0.92, 1.08),
                    )
                })
                .collect();
            candidates.sort_by(|a, b| a.1.total_cmp(&b.1));

            for &(min_deg, nc, sc) in &[
                (50.0f32, 34.0f32, 28.0f32),
                (38.0f32, 28.0f32, 23.0f32),
                (28.0f32, 22.0f32, 18.0f32),
            ] {
                let mut added = false;
                for &(v, _) in &candidates {
                    if can_add_chord_with_stubs(
                        u,
                        v,
                        &positions,
                        &undirected_edges,
                        &adj,
                        &planned_stubs,
                        min_deg.to_radians(),
                        nc,
                        sc,
                        4,
                    ) {
                        undirected_edges.push((u, v));
                        adj[u].push(v);
                        adj[v].push(u);
                        added = true;
                        break;
                    }
                }
                if added {
                    break;
                }
            }
        }
        interior_deg2.clear();

        // 2d. Add organic cross-connections & loops up to target internal edge count.
        let target_edges = ((n as f32 * 1.48).round() as usize + rng.next_usize(3)).min(n * 2);
        let mut weighted_pairs: Vec<(usize, usize, f32)> = pairs
            .iter()
            .filter(|&&(u, v, dist)| dist <= 295.0 && !adj[u].contains(&v))
            .map(|&(u, v, dist)| {
                let deg_weight = if adj[u].len() == 2 && adj[v].len() == 2 {
                    0.68
                } else if adj[u].len() == 2 || adj[v].len() == 2 {
                    0.82
                } else {
                    1.08
                };
                (u, v, dist * deg_weight * rng.range_f32(0.84, 1.22))
            })
            .collect();
        weighted_pairs.sort_by(|a, b| a.2.total_cmp(&b.2));

        for (u, v, _) in weighted_pairs {
            if undirected_edges.len() >= target_edges {
                break;
            }
            if can_add_chord_with_stubs(
                u,
                v,
                &positions,
                &undirected_edges,
                &adj,
                &planned_stubs,
                55.0f32.to_radians(),
                36.0,
                30.0,
                4,
            ) {
                undirected_edges.push((u, v));
                adj[u].push(v);
                adj[v].push(u);
            }
        }

        // 2e. Resolve any remaining degree < 3 nodes with either an outward off-map stub
        //     or an internal chord, and ensure a healthy spread of off-map expansion roads.
        let total_deg = |u: usize, adj_list: &[Vec<usize>], stubs: &[PlannedStub]| -> usize {
            adj_list[u].len() + stubs.iter().filter(|s| s.node == u).count()
        };

        for &u in &node_order {
            if total_deg(u, &adj, &planned_stubs) >= 3 {
                continue;
            }
            // Prefer an off-map expansion stub on perimeter nodes (~55% chance if <= 6 stubs,
            // or whenever no clean internal chord exists).
            let stub_len = rng.range_f32(115.0, 155.0);
            let jitter = rng.next_f32() / 48.0;
            let stub_dir = find_clear_stub_dir(
                u,
                &positions,
                &undirected_edges,
                &adj,
                &planned_stubs,
                48.0f32.to_radians(),
                36.0,
                stub_len,
                jitter,
            );

            let mut resolved = false;
            if let Some(dir) = stub_dir {
                if planned_stubs.len() < 7 || rng.next_f32() < 0.55 {
                    planned_stubs.push(PlannedStub {
                        node: u,
                        dir,
                        length: stub_len,
                    });
                    resolved = true;
                }
            }

            if !resolved {
                let mut candidates: Vec<(usize, f32)> = (0..n)
                    .filter(|&v| v != u)
                    .map(|v| (v, positions[u].distance(positions[v]) * rng.range_f32(0.92, 1.08)))
                    .collect();
                candidates.sort_by(|a, b| a.1.total_cmp(&b.1));

                for &(min_deg, nc, sc) in &[
                    (46.0f32, 32.0f32, 26.0f32),
                    (34.0f32, 26.0f32, 20.0f32),
                    (24.0f32, 20.0f32, 16.0f32),
                ] {
                    for &(v, _) in &candidates {
                        if can_add_chord_with_stubs(
                            u,
                            v,
                            &positions,
                            &undirected_edges,
                            &adj,
                            &planned_stubs,
                            min_deg.to_radians(),
                            nc,
                            sc,
                            4,
                        ) {
                            undirected_edges.push((u, v));
                            adj[u].push(v);
                            adj[v].push(u);
                            resolved = true;
                            break;
                        }
                    }
                    if resolved {
                        break;
                    }
                }
            }

            if !resolved {
                if let Some(dir) = find_clear_stub_dir(
                    u,
                    &positions,
                    &undirected_edges,
                    &adj,
                    &planned_stubs,
                    38.0f32.to_radians(),
                    28.0,
                    stub_len,
                    jitter,
                ) {
                    planned_stubs.push(PlannedStub {
                        node: u,
                        dir,
                        length: stub_len,
                    });
                }
            }
        }

        // 2f. Add extra off-map expansion stubs on eligible 3-way perimeter nodes (bringing them to 4)
        //     so there are always 3..=6 roads leading off the map in varied directions.
        let target_stubs = 4 + rng.next_usize(3);
        let mut stub_candidates: Vec<(usize, Vec2)> = Vec::new();
        for &u in &node_order {
            if total_deg(u, &adj, &planned_stubs) >= 4
                || planned_stubs.iter().any(|s| s.node == u)
            {
                continue;
            }
            if let Some(dir) = find_clear_stub_dir(
                u,
                &positions,
                &undirected_edges,
                &adj,
                &planned_stubs,
                54.0f32.to_radians(),
                38.0,
                135.0,
                rng.next_f32() / 48.0,
            ) {
                stub_candidates.push((u, dir));
            }
        }
        // Greedily pick candidates with diverse outgoing angles around the map perimeter.
        while planned_stubs.len() < target_stubs && !stub_candidates.is_empty() {
            let mut best_idx = 0usize;
            let mut best_div = f32::NEG_INFINITY;
            for (ci, &(_, dir)) in stub_candidates.iter().enumerate() {
                let min_ang_sep = planned_stubs
                    .iter()
                    .map(|s| 1.0 - s.dir.dot(dir))
                    .fold(f32::INFINITY, f32::min);
                let score = if planned_stubs.is_empty() {
                    1.0
                } else {
                    min_ang_sep
                };
                if score > best_div {
                    best_div = score;
                    best_idx = ci;
                }
            }
            let (u, _) = stub_candidates.remove(best_idx);
            if total_deg(u, &adj, &planned_stubs) >= 4 {
                continue;
            }
            let stub_len = rng.range_f32(115.0, 155.0);
            if let Some(dir) = find_clear_stub_dir(
                u,
                &positions,
                &undirected_edges,
                &adj,
                &planned_stubs,
                52.0f32.to_radians(),
                36.0,
                stub_len,
                rng.next_f32() / 48.0,
            ) {
                planned_stubs.push(PlannedStub {
                    node: u,
                    dir,
                    length: stub_len,
                });
            }
        }

        // 2g. Belt-and-suspenders pass: dissolve any stubborn node still below degree 3
        //     (or below 2 internal roads) so every remaining intersection strictly has 3 or 4 roads.
        let mut safety_iters = 0usize;
        while safety_iters < 32 {
            safety_iters += 1;
            let bad = (0..n).find(|&u| total_deg(u, &adj, &planned_stubs) < 3 || adj[u].len() < 2);
            let Some(u) = bad else {
                break;
            };

            // First try freeing a degree-4 chord (x, y) if needed and connecting u -> x.
            let mut fixed = false;
            for &(x, y) in &undirected_edges {
                if x == u || y == u {
                    continue;
                }
                if total_deg(x, &adj, &planned_stubs) == 4
                    && total_deg(y, &adj, &planned_stubs) == 4
                    && adj[x].len() >= 3
                    && adj[y].len() >= 3
                {
                    let pa = positions[u];
                    let px = positions[x];
                    let crosses = undirected_edges.iter().any(|&(ea, eb)| {
                        ea != u
                            && eb != u
                            && ea != x
                            && eb != x
                            && !(ea == x && eb == y)
                            && !(ea == y && eb == x)
                            && segments_intersect(pa, px, positions[ea], positions[eb])
                    });
                    if !crosses && !adj[u].contains(&x) {
                        // Drop chord (x, y) only if graph remains connected without it.
                        let mut test_edges = undirected_edges.clone();
                        if let Some(pos_e) = test_edges
                            .iter()
                            .position(|&(ea, eb)| (ea == x && eb == y) || (ea == y && eb == x))
                        {
                            test_edges.swap_remove(pos_e);
                            test_edges.push((u, x));
                            let mut seen = vec![false; n];
                            let mut stack = vec![0usize];
                            seen[0] = true;
                            while let Some(c) = stack.pop() {
                                for &(ea, eb) in &test_edges {
                                    let nxt = if ea == c {
                                        Some(eb)
                                    } else if eb == c {
                                        Some(ea)
                                    } else {
                                        None
                                    };
                                    if let Some(nxt) = nxt {
                                        if !seen[nxt] {
                                            seen[nxt] = true;
                                            stack.push(nxt);
                                        }
                                    }
                                }
                            }
                            if seen.iter().all(|&v| v) {
                                undirected_edges = test_edges;
                                adj[x].retain(|&w| w != y);
                                adj[y].retain(|&w| w != x);
                                adj[u].push(x);
                                adj[x].push(u);
                                fixed = true;
                                break;
                            }
                        }
                    }
                }
            }
            if fixed {
                continue;
            }

            // Otherwise dissolve degree-2 node `u` (if it has 2 internal neighbors) by bridging (a, b)
            // or removing `u` if (a, b) already exists and both stay >= 3.
            let can_dissolve = adj[u].len() == 2 && planned_stubs.iter().all(|s| s.node != u);
            if can_dissolve {
                let a = adj[u][0];
                let b = adj[u][1];
                let already_linked = adj[a].contains(&b);
                let bridge_ok = already_linked
                    || !undirected_edges.iter().any(|&(ea, eb)| {
                        ea != u
                            && eb != u
                            && ea != a
                            && eb != a
                            && ea != b
                            && eb != b
                            && segments_intersect(
                                positions[a],
                                positions[b],
                                positions[ea],
                                positions[eb],
                            )
                    });
                if bridge_ok
                    && (!already_linked
                        || (total_deg(a, &adj, &planned_stubs) >= 4
                            && total_deg(b, &adj, &planned_stubs) >= 4))
                {
                    let map_idx = |idx: usize| -> usize { if idx > u { idx - 1 } else { idx } };
                    positions.remove(u);
                    undirected_edges.retain(|&(ea, eb)| ea != u && eb != u);
                    if !already_linked {
                        undirected_edges.push((a, b));
                    }
                    for e in &mut undirected_edges {
                        e.0 = map_idx(e.0);
                        e.1 = map_idx(e.1);
                    }
                    for s in &mut planned_stubs {
                        s.node = map_idx(s.node);
                    }
                    n = positions.len();
                    adj = vec![Vec::new(); n];
                    for &(ea, eb) in &undirected_edges {
                        adj[ea].push(eb);
                        adj[eb].push(ea);
                    }
                    continue;
                }
            }
            break;
        }

        // 2.5 Compute canonical per-node arm tangents across internal edges & expansion stubs so:
        //     - 3-way nodes form T-junctions (one 180 deg straight-through pair + ~90 deg stem)
        //     - 4-way nodes form crossroads (two 180 deg straight-through pairs)
        #[derive(Clone, Copy)]
        enum ArmTarget {
            EdgeStart(usize),
            EdgeEnd(usize),
            Stub(usize),
        }

        let edge_count = undirected_edges.len();
        let mut desired_dirs: Vec<(Vec2, Vec2)> = vec![(Vec2::X, -Vec2::X); edge_count];
        for (e_idx, &(u, v)) in undirected_edges.iter().enumerate() {
            let d = (positions[v] - positions[u]).normalize_or_zero();
            desired_dirs[e_idx] = (d, -d);
        }
        let mut desired_stub_dirs: Vec<Vec2> = planned_stubs.iter().map(|s| s.dir).collect();

        let rotate_clamped_toward = |from: Vec2, to: Vec2, max_rad: f32| -> Vec2 {
            let f = from.normalize_or_zero();
            let t = to.normalize_or_zero();
            if f.length_squared() < 0.5 || t.length_squared() < 0.5 {
                return f;
            }
            let dot = f.dot(t).clamp(-1.0, 1.0);
            let angle = dot.acos();
            if angle <= max_rad {
                return t;
            }
            let cross = f.x * t.y - f.y * t.x;
            let signed_rot = if cross >= 0.0 { max_rad } else { -max_rad };
            let (s, c) = signed_rot.sin_cos();
            Vec2::new(f.x * c - f.y * s, f.x * s + f.y * c).normalize_or_zero()
        };

        for u in 0..n {
            let mut arms: Vec<(ArmTarget, Vec2)> = Vec::new();
            for (e_idx, &(ea, eb)) in undirected_edges.iter().enumerate() {
                if ea == u {
                    let d = (positions[eb] - positions[u]).normalize_or_zero();
                    arms.push((ArmTarget::EdgeStart(e_idx), d));
                } else if eb == u {
                    let d = (positions[ea] - positions[u]).normalize_or_zero();
                    arms.push((ArmTarget::EdgeEnd(e_idx), d));
                }
            }
            for (s_idx, stub) in planned_stubs.iter().enumerate() {
                if stub.node == u {
                    arms.push((ArmTarget::Stub(s_idx), stub.dir));
                }
            }
            let set_arm_dir = |desired: &mut [(Vec2, Vec2)],
                               stub_dirs: &mut [Vec2],
                               target: ArmTarget,
                               dir: Vec2| {
                match target {
                    ArmTarget::EdgeStart(ei) => desired[ei].0 = dir,
                    ArmTarget::EdgeEnd(ei) => desired[ei].1 = dir,
                    ArmTarget::Stub(si) => stub_dirs[si] = dir,
                }
            };

            match arms.len() {
                2 => {
                    let axis = (arms[0].1 - arms[1].1).normalize_or_zero();
                    if axis.length_squared() > 0.5 {
                        set_arm_dir(&mut desired_dirs, &mut desired_stub_dirs, arms[0].0, axis);
                        set_arm_dir(&mut desired_dirs, &mut desired_stub_dirs, arms[1].0, -axis);
                    }
                }
                3 => {
                    let mut best_pair = (0usize, 1usize);
                    let mut best_dot = f32::INFINITY;
                    for i in 0..3 {
                        for j in (i + 1)..3 {
                            let d = arms[i].1.dot(arms[j].1);
                            if d < best_dot {
                                best_dot = d;
                                best_pair = (i, j);
                            }
                        }
                    }
                    let c = 3 - best_pair.0 - best_pair.1;
                    let axis = (arms[best_pair.0].1 - arms[best_pair.1].1).normalize_or_zero();
                    if axis.length_squared() > 0.5 {
                        set_arm_dir(
                            &mut desired_dirs,
                            &mut desired_stub_dirs,
                            arms[best_pair.0].0,
                            axis,
                        );
                        set_arm_dir(
                            &mut desired_dirs,
                            &mut desired_stub_dirs,
                            arms[best_pair.1].0,
                            -axis,
                        );
                        let perp = Vec2::new(-axis.y, axis.x);
                        let stem_target = if arms[c].1.dot(perp) >= 0.0 { perp } else { -perp };
                        let stem = rotate_clamped_toward(
                            arms[c].1,
                            stem_target,
                            46.0f32.to_radians(),
                        );
                        set_arm_dir(&mut desired_dirs, &mut desired_stub_dirs, arms[c].0, stem);
                    }
                }
                4 => {
                    arms.sort_by(|a, b| {
                        a.1.y.atan2(a.1.x).total_cmp(&b.1.y.atan2(b.1.x))
                    });
                    let axis_02 = (arms[0].1 - arms[2].1).normalize_or_zero();
                    let axis_13_raw = (arms[1].1 - arms[3].1).normalize_or_zero();
                    if axis_02.length_squared() > 0.5 && axis_13_raw.length_squared() > 0.5 {
                        let perp_02 = Vec2::new(-axis_02.y, axis_02.x);
                        let perp_signed = if axis_13_raw.dot(perp_02) >= 0.0 {
                            perp_02
                        } else {
                            -perp_02
                        };
                        let axis_13_snapped = rotate_clamped_toward(
                            axis_13_raw,
                            perp_signed,
                            22.0f32.to_radians(),
                        );
                        let min_cos = 44.0f32.to_radians().cos();
                        let axis_13 = if arms[1].1.dot(axis_13_snapped) >= min_cos
                            && arms[3].1.dot(-axis_13_snapped) >= min_cos
                        {
                            axis_13_snapped
                        } else {
                            axis_13_raw
                        };
                        set_arm_dir(
                            &mut desired_dirs,
                            &mut desired_stub_dirs,
                            arms[0].0,
                            axis_02,
                        );
                        set_arm_dir(
                            &mut desired_dirs,
                            &mut desired_stub_dirs,
                            arms[2].0,
                            -axis_02,
                        );
                        set_arm_dir(
                            &mut desired_dirs,
                            &mut desired_stub_dirs,
                            arms[1].0,
                            axis_13,
                        );
                        set_arm_dir(
                            &mut desired_dirs,
                            &mut desired_stub_dirs,
                            arms[3].0,
                            -axis_13,
                        );
                    }
                }
                k if k >= 5 => {
                    let mut best_pair = (0usize, 1usize);
                    let mut best_dot = f32::INFINITY;
                    for i in 0..k {
                        for j in (i + 1)..k {
                            let d = arms[i].1.dot(arms[j].1);
                            if d < best_dot {
                                best_dot = d;
                                best_pair = (i, j);
                            }
                        }
                    }
                    let axis = (arms[best_pair.0].1 - arms[best_pair.1].1).normalize_or_zero();
                    if axis.length_squared() > 0.5 {
                        set_arm_dir(
                            &mut desired_dirs,
                            &mut desired_stub_dirs,
                            arms[best_pair.0].0,
                            axis,
                        );
                        set_arm_dir(
                            &mut desired_dirs,
                            &mut desired_stub_dirs,
                            arms[best_pair.1].0,
                            -axis,
                        );
                    }
                }
                _ => {}
            }
        }

        // 3. Assign curvy cubic Bézier control points matching aligned junction tangents,
        //    falling back to relaxed tangents only if clearance requires it.
        let mut curve_controls: Vec<Option<(Vec2, Vec2)>> = vec![None; edge_count];
        let mut edge_samples: Vec<Vec<Vec2>> = vec![Vec::new(); edge_count];

        let mut edge_order: Vec<usize> = (0..edge_count).collect();
        for i in (1..edge_count).rev() {
            let j = rng.next_usize(i + 1);
            edge_order.swap(i, j);
        }

        for &e_idx in &edge_order {
            let (u, v) = undirected_edges[e_idx];
            let pa = positions[u];
            let pb = positions[v];
            let chord = pb - pa;
            let len = chord.length().max(1.0);
            let dir = chord / len;
            let (aligned_u, aligned_v) = desired_dirs[e_idx];

            let h1 = rng.range_f32(0.34, 0.44);
            let h2 = rng.range_f32(0.34, 0.44);

            // First try keeping exact aligned junction tangents across handle scales;
            // only blend toward chord if clearances prevent exact alignment.
            let candidates: &[(f32, f32, f32)] = &[
                (0.0, h1, h2),
                (0.0, 0.36, 0.36),
                (0.0, 0.30, 0.30),
                (0.0, 0.45, 0.45),
                (0.0, 0.24, 0.24),
                (0.0, 0.18, 0.18),
                (0.28, 0.34, 0.34),
                (0.55, 0.33, 0.33),
                (0.80, 0.33, 0.33),
                (1.0, 1.0 / 3.0, 1.0 / 3.0),
            ];

            let mut chosen: Option<(Vec2, Vec2, Vec<Vec2>)> = None;
            for &(relax, ct1, ct2) in candidates {
                let exit_u = aligned_u.lerp(dir, relax).normalize_or_zero();
                let exit_v = aligned_v.lerp(-dir, relax).normalize_or_zero();
                let p1 = pa + exit_u * (ct1 * len);
                let p2 = pb + exit_v * (ct2 * len);

                // Verify tangent separation at both endpoints against all incident edges & stubs.
                let mut angle_ok = true;
                for (other_idx, &(ou, ov)) in undirected_edges.iter().enumerate() {
                    if other_idx == e_idx {
                        continue;
                    }
                    if ou == u || ov == u {
                        let other_dir = if let Some((op1, op2)) = curve_controls[other_idx] {
                            let target = if ou == u { op1 } else { op2 };
                            (target - pa).normalize_or_zero()
                        } else if ou == u {
                            desired_dirs[other_idx].0
                        } else {
                            desired_dirs[other_idx].1
                        };
                        let min_deg = if curve_controls[other_idx].is_some() {
                            38.0f32
                        } else {
                            34.0f32
                        };
                        if exit_u.dot(other_dir) > min_deg.to_radians().cos() {
                            angle_ok = false;
                            break;
                        }
                    }
                    if ou == v || ov == v {
                        let other_dir = if let Some((op1, op2)) = curve_controls[other_idx] {
                            let target = if ou == v { op1 } else { op2 };
                            (target - pb).normalize_or_zero()
                        } else if ou == v {
                            desired_dirs[other_idx].0
                        } else {
                            desired_dirs[other_idx].1
                        };
                        let min_deg = if curve_controls[other_idx].is_some() {
                            38.0f32
                        } else {
                            34.0f32
                        };
                        if exit_v.dot(other_dir) > min_deg.to_radians().cos() {
                            angle_ok = false;
                            break;
                        }
                    }
                }
                if angle_ok {
                    for s in &planned_stubs {
                        if s.node == u && exit_u.dot(s.dir) > 34.0f32.to_radians().cos() {
                            angle_ok = false;
                            break;
                        }
                        if s.node == v && exit_v.dot(s.dir) > 34.0f32.to_radians().cos() {
                            angle_ok = false;
                            break;
                        }
                    }
                }
                if !angle_ok {
                    continue;
                }

                // Sample curve and verify smooth turning + node/edge clearances.
                let mut pts = Vec::with_capacity(13);
                let mut prev_tan: Option<Vec2> = None;
                let mut smooth_ok = true;
                for s in 0..=12 {
                    let t = s as f32 / 12.0;
                    pts.push(eval_cubic_position(pa, p1, p2, pb, t));
                    let deriv = eval_cubic_derivative(pa, p1, p2, pb, t);
                    if deriv.length_squared() < 1e-4 {
                        smooth_ok = false;
                        break;
                    }
                    let tan = deriv.normalize();
                    if let Some(pt) = prev_tan {
                        if pt.dot(tan) < 0.70 {
                            smooth_ok = false;
                            break;
                        }
                    }
                    prev_tan = Some(tan);
                }
                if !smooth_ok {
                    continue;
                }

                // Clearance against all third nodes.
                let mut clear_ok = true;
                for (w, &pw) in positions.iter().enumerate() {
                    if w == u || w == v {
                        continue;
                    }
                    if pts
                        .windows(2)
                        .any(|seg| point_segment_dist_sq(pw, seg[0], seg[1]) < 28.0 * 28.0)
                    {
                        clear_ok = false;
                        break;
                    }
                }
                if !clear_ok {
                    continue;
                }

                // Clearance against planned expansion stubs.
                for s in &planned_stubs {
                    let sa = positions[s.node];
                    let sb = sa + s.dir * s.length;
                    let shares_s = s.node == u || s.node == v;
                    for seg in pts.windows(2) {
                        let mid = (seg[0] + seg[1]) * 0.5;
                        let near_shared = shares_s && mid.distance(sa) < 35.0;
                        if shares_s && mid.distance(sa) < 12.0 {
                            continue;
                        }
                        if segments_intersect(seg[0], seg[1], sa, sb)
                            || (!near_shared
                                && segment_segment_dist_sq(seg[0], seg[1], sa, sb) < 25.0 * 25.0)
                        {
                            clear_ok = false;
                            break;
                        }
                    }
                    if !clear_ok {
                        break;
                    }
                }
                if !clear_ok {
                    continue;
                }

                // Clearance against already-finalized curved roads.
                for (other_idx, &(ou, ov)) in undirected_edges.iter().enumerate() {
                    if curve_controls[other_idx].is_none() {
                        continue;
                    }
                    let other_pts = &edge_samples[other_idx];
                    let shares_u = ou == u || ov == u;
                    let shares_v = ou == v || ov == v;

                    for s1 in pts.windows(2) {
                        let m1 = (s1[0] + s1[1]) * 0.5;
                        if (shares_u && m1.distance(pa) < 12.0)
                            || (shares_v && m1.distance(pb) < 12.0)
                        {
                            continue;
                        }
                        for s2 in other_pts.windows(2) {
                            let m2 = (s2[0] + s2[1]) * 0.5;
                            if (shares_u && m2.distance(pa) < 12.0)
                                || (shares_v && m2.distance(pb) < 12.0)
                            {
                                continue;
                            }
                            let near_shared = (shares_u
                                && m1.distance(pa) < 35.0
                                && m2.distance(pa) < 35.0)
                                || (shares_v && m1.distance(pb) < 35.0 && m2.distance(pb) < 35.0);
                            if segments_intersect(s1[0], s1[1], s2[0], s2[1])
                                || (!near_shared
                                    && segment_segment_dist_sq(s1[0], s1[1], s2[0], s2[1])
                                        < 25.0 * 25.0)
                            {
                                clear_ok = false;
                                break;
                            }
                        }
                        if !clear_ok {
                            break;
                        }
                    }
                    if !clear_ok {
                        break;
                    }
                }

                if clear_ok {
                    chosen = Some((p1, p2, pts));
                    break;
                }
            }

            let (p1, p2, pts) = chosen.unwrap_or_else(|| {
                let p1 = pa.lerp(pb, 1.0 / 3.0);
                let p2 = pa.lerp(pb, 2.0 / 3.0);
                let pts = (0..=12)
                    .map(|s| pa.lerp(pb, s as f32 / 12.0))
                    .collect();
                (p1, p2, pts)
            });
            curve_controls[e_idx] = Some((p1, p2));
            edge_samples[e_idx] = pts;
        }

        // 3b. Build curved Spline1D geometry for each off-map expansion stub.
        let mut built_stubs: Vec<ExpansionStub> = Vec::with_capacity(planned_stubs.len());
        for (stub_id, ps) in planned_stubs.iter().enumerate() {
            let pa = positions[ps.node];
            let pb = pa + ps.dir * ps.length;
            let perp = Vec2::new(-ps.dir.y, ps.dir.x);
            let bend = if rng.next_f32() < 0.5 { 1.0 } else { -1.0 } * rng.range_f32(0.05, 0.13);
            let bend2 = if rng.next_f32() < 0.65 { bend } else { -bend * 0.7 };
            let aligned_dir = desired_stub_dirs[stub_id];
            let stub_candidates = [
                (
                    pa + aligned_dir * (0.34 * ps.length),
                    pb - aligned_dir * (0.34 * ps.length),
                ),
                (
                    pa + ps.dir * (0.34 * ps.length) + perp * (bend * ps.length),
                    pb - ps.dir * (0.34 * ps.length) + perp * (bend2 * ps.length),
                ),
                (
                    pa + ps.dir * (0.34 * ps.length) - perp * (bend * ps.length),
                    pb - ps.dir * (0.34 * ps.length) - perp * (bend2 * ps.length),
                ),
                (
                    pa + ps.dir * (0.34 * ps.length),
                    pb - ps.dir * (0.34 * ps.length),
                ),
            ];

            let mut chosen_spline: Option<Spline1D> = None;
            for &(p1, p2) in &stub_candidates {
                let exit_dir = (p1 - pa).normalize_or_zero();

                // Verify tangent separation at `ps.node` against all incident internal edges.
                let mut ok = true;
                for (e_idx, &(ea, eb)) in undirected_edges.iter().enumerate() {
                    if ea != ps.node && eb != ps.node {
                        continue;
                    }
                    let (ep1, ep2) = curve_controls[e_idx].unwrap();
                    let other_dir = if ea == ps.node {
                        (ep1 - pa).normalize_or_zero()
                    } else {
                        (ep2 - pa).normalize_or_zero()
                    };
                    if exit_dir.dot(other_dir) > 38.0f32.to_radians().cos() {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let pts: Vec<Vec2> = (0..=8)
                        .map(|s| eval_cubic_position(pa, p1, p2, pb, s as f32 / 8.0))
                        .collect();
                    for (other_idx, &(ou, ov)) in undirected_edges.iter().enumerate() {
                        let shares = ou == ps.node || ov == ps.node;
                        for s1 in pts.windows(2) {
                            let m1 = (s1[0] + s1[1]) * 0.5;
                            if shares && m1.distance(pa) < 20.0 {
                                continue;
                            }
                            for s2 in edge_samples[other_idx].windows(2) {
                                let m2 = (s2[0] + s2[1]) * 0.5;
                                if shares && m2.distance(pa) < 20.0 {
                                    continue;
                                }
                                if segments_intersect(s1[0], s1[1], s2[0], s2[1])
                                    || segment_segment_dist_sq(s1[0], s1[1], s2[0], s2[1])
                                        < 22.0 * 22.0
                                {
                                    ok = false;
                                    break;
                                }
                            }
                            if !ok {
                                break;
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                }
                if ok {
                    chosen_spline = Some(Spline1D::cubic(pa, p1, p2, pb));
                    break;
                }
            }

            let spline = chosen_spline.unwrap_or_else(|| Spline1D::straight(pa, pb));
            let dir_out = (spline.p1 - spline.p0).normalize_or_zero();
            built_stubs.push(ExpansionStub {
                id: stub_id,
                node_id: ps.node,
                lane_count: lanes_per_direction,
                lane_width,
                direction: if dir_out.length_squared() > 0.5 {
                    dir_out
                } else {
                    ps.dir
                },
                spline,
            });
        }

        // 4. Compute per-node intersection radii & signal basis from finalized curve & stub tangents.
        let mut node_radii = vec![base_radius; n];
        let mut node_bases = vec![Vec2::X; n];

        for u in 0..n {
            let mut exit_dirs: Vec<Vec2> = Vec::new();
            let mut min_len = f32::INFINITY;
            for (e_idx, &(ea, eb)) in undirected_edges.iter().enumerate() {
                if ea != u && eb != u {
                    continue;
                }
                let (p1, p2) = curve_controls[e_idx].unwrap();
                let dir = if ea == u {
                    (p1 - positions[u]).normalize_or_zero()
                } else {
                    (p2 - positions[u]).normalize_or_zero()
                };
                if dir.length_squared() > 0.5 {
                    exit_dirs.push(dir);
                }
                min_len = min_len.min(positions[ea].distance(positions[eb]));
            }
            for stub in &built_stubs {
                if stub.node_id == u && stub.direction.length_squared() > 0.5 {
                    exit_dirs.push(stub.direction);
                    min_len = min_len.min(stub.length());
                }
            }

            if exit_dirs.len() >= 2 {
                let mut angles: Vec<f32> =
                    exit_dirs.iter().map(|d| d.y.atan2(d.x)).collect();
                angles.sort_by(|a, b| a.total_cmp(b));
                let mut min_sep = std::f32::consts::TAU;
                for i in 0..angles.len() {
                    let next = if i + 1 < angles.len() {
                        angles[i + 1]
                    } else {
                        angles[0] + std::f32::consts::TAU
                    };
                    min_sep = min_sep.min(next - angles[i]);
                }
                let half_tan = (0.5 * min_sep.clamp(0.45, std::f32::consts::PI)).tan();
                let needed = (half_corridor_width / half_tan.max(0.25)) + 1.2;
                let max_allowed = (min_len * 0.24).max(base_radius);
                node_radii[u] = base_radius
                    .max(needed)
                    .clamp(base_radius, max_allowed.min(base_radius + 4.0));

                // Align traffic light axis with the most nearly collinear pair of arms.
                let mut best_dot = 1.0f32;
                let mut best_pair = (0usize, 1usize);
                for i in 0..exit_dirs.len() {
                    for j in (i + 1)..exit_dirs.len() {
                        let d = exit_dirs[i].dot(exit_dirs[j]);
                        if d < best_dot {
                            best_dot = d;
                            best_pair = (i, j);
                        }
                    }
                }
                if best_dot <= -0.45 {
                    let basis =
                        (exit_dirs[best_pair.0] - exit_dirs[best_pair.1]).normalize_or_zero();
                    if basis.length_squared() > 0.5 {
                        node_bases[u] = basis;
                    }
                } else {
                    node_bases[u] = exit_dirs[0];
                }
            }
        }

        // 5. All intersections start off as all-way stops regardless of map seed/randomization;
        //    players can convert intersections via the side intersection tool menu.
        let mut graph = Self {
            nodes: Vec::with_capacity(n),
            edges: Vec::with_capacity(edge_count * 2),
            expansion_stubs: built_stubs,
            grid_cols: 0,
            grid_rows: 0,
            block_spacing: 95.0,
            lane_width,
            seed,
            is_procedural: true,
            bounds_min: Vec2::ZERO,
            bounds_max: Vec2::ZERO,
            geometry_revision: (seed & 0xFFFF_FFFF).wrapping_shl(16) | 1,
        };

        for u in 0..n {
            let rule = TrafficRule::StopSign {
                min_stop_time: DEFAULT_STOP_SIGN_MIN_TIME,
            };
            let mut node = IntersectionNode::new(u, positions[u], node_radii[u], rule);
            node.signal_basis = node_bases[u];
            graph.nodes.push(node);
        }

        for stub in &graph.expansion_stubs {
            graph.nodes[stub.node_id].expansion_stubs.push(stub.id);
        }

        // 6. Create paired opposing curved RoadEdges.
        for (e_idx, &(u, v)) in undirected_edges.iter().enumerate() {
            let (p1, p2) = curve_controls[e_idx].unwrap();
            graph.add_curved_bidirectional_road(u, v, p1, p2, lanes_per_direction, lane_width);
        }

        // 7. Compute exact world bounds from nodes, curved edges, and expansion stubs.
        graph.recompute_bounds();
        graph
    }

    /// Recomputes world-space bounding box from all nodes, curved edges, and expansion stubs.
    pub fn recompute_bounds(&mut self) {
        let mut bmin = Vec2::splat(f32::INFINITY);
        let mut bmax = Vec2::splat(f32::NEG_INFINITY);
        for node in &self.nodes {
            let pad = Vec2::splat(node.radius + 8.0);
            bmin = bmin.min(node.position - pad);
            bmax = bmax.max(node.position + pad);
        }
        for edge in &self.edges {
            for s in 1..8 {
                let pt = edge.spline.sample_at_t(s as f32 / 8.0).position;
                bmin = bmin.min(pt);
                bmax = bmax.max(pt);
            }
        }
        for stub in &self.expansion_stubs {
            let mid_pt = stub.spline.sample_at_t(0.65).position;
            bmin = bmin.min(mid_pt);
            bmax = bmax.max(mid_pt);
        }
        let margin = Vec2::splat(48.0);
        self.bounds_min = bmin - margin;
        self.bounds_max = bmax + margin;
    }

    /// Evaluates expanding off `stub_idx` into open space clear of existing roads,
    /// intersections, remaining stubs, and `blocked_zones`, varying region shapes and
    /// stitching tie-in loops back into nearby perimeter nodes or stubs when clear.
    pub fn try_plan_expansion_from_stub(
        &self,
        stub_idx: usize,
        blocked_zones: &[BlockedFacilityZone],
        expansion_salt: u64,
    ) -> Option<PlannedExpansion> {
        let stub = self.expansion_stubs.get(stub_idx)?;
        let anchor_node = stub.node_id;
        let anchor_pos = self.nodes[anchor_node].position;
        let n0_pos = stub.spline.p3;
        let stub_len = stub.length();
        let end_dir = stub
            .spline
            .sample_at_distance(stub_len)
            .tangent
            .normalize_or_zero();
        if end_dir.length_squared() < 0.5 {
            return None;
        }

        let mut facility_hosts = vec![false; self.nodes.len()];
        for z in blocked_zones {
            if let Some(slot) = facility_hosts.get_mut(z.host_node) {
                *slot = true;
            }
        }

        let map_centroid = if self.nodes.is_empty() {
            Vec2::ZERO
        } else {
            self.nodes
                .iter()
                .map(|n| n.position)
                .fold(Vec2::ZERO, |acc, p| acc + p)
                / self.nodes.len() as f32
        };

        // Graph hop distances from `anchor_node` so tie-in loops across wider sections rank higher.
        let hop_dist = self.distances_to(anchor_node);

        #[inline]
        fn pts_aabb(pts: &[Vec2]) -> (Vec2, Vec2) {
            let mut bmin = Vec2::splat(f32::INFINITY);
            let mut bmax = Vec2::splat(f32::NEG_INFINITY);
            for &p in pts {
                bmin = bmin.min(p);
                bmax = bmax.max(p);
            }
            (bmin, bmax)
        }

        // Pre-sample existing internal edges, bridge stub, and other stubs (with AABBs) for fast clearance checks.
        let mut existing_edge_polylines: Vec<(NodeId, NodeId, Vec2, Vec2, Vec<Vec2>)> = Vec::new();
        for edge in &self.edges {
            if edge.start_node < edge.end_node {
                let pts: Vec<Vec2> = (0..=6)
                    .map(|i| edge.spline.sample_at_t(i as f32 / 6.0).position)
                    .collect();
                let (bmin, bmax) = pts_aabb(&pts);
                existing_edge_polylines.push((edge.start_node, edge.end_node, bmin, bmax, pts));
            }
        }
        let bridge_pts: Vec<Vec2> = (0..=6)
            .map(|i| stub.spline.sample_at_t(i as f32 / 6.0).position)
            .collect();
        let (bridge_min, bridge_max) = pts_aabb(&bridge_pts);
        let mut other_stub_polylines: Vec<(usize, NodeId, Vec2, Vec2, Vec<Vec2>)> = Vec::new();
        for (sid, s) in self.expansion_stubs.iter().enumerate() {
            if sid == stub_idx {
                continue;
            }
            let pts: Vec<Vec2> = (0..=6)
                .map(|i| s.spline.sample_at_t(i as f32 / 6.0).position)
                .collect();
            let (bmin, bmax) = pts_aabb(&pts);
            other_stub_polylines.push((sid, s.node_id, bmin, bmax, pts));
        }

        // Core point clearance uses `roundabout_outer_radius(node.base_radius)` rather than mutable
        // `node.radius` so expansion topology remains 100% invariant across roundabout toggles & saves.
        let is_point_clear_core = |pt: Vec2, is_n0: bool| -> Option<f32> {
            let mut min_clear = f32::INFINITY;
            for node in &self.nodes {
                if is_n0 && node.id == anchor_node {
                    continue;
                }
                let potential_r = roundabout_outer_radius(node.base_radius);
                let req = 76.0 + potential_r;
                let d = pt.distance(node.position);
                if d < req {
                    return None;
                }
                min_clear = min_clear.min(d - potential_r);
            }
            for z in blocked_zones {
                let pad_req = z.half_size * 1.42 + if is_n0 { 16.0 } else { 24.0 };
                let d_pad = pt.distance(z.center);
                if d_pad < pad_req {
                    return None;
                }
                min_clear = min_clear.min(d_pad - z.half_size * 1.42);
                let d_dw = point_segment_dist_sq(pt, z.host_pos, z.gate_pos).sqrt();
                if d_dw < 32.0 {
                    return None;
                }
                min_clear = min_clear.min(d_dw);
            }
            let edge_req = if is_n0 { 28.0 } else { 42.0 };
            for (ea, eb, bmin, bmax, pts) in &existing_edge_polylines {
                if is_n0 && (*ea == anchor_node || *eb == anchor_node) {
                    continue;
                }
                if pt.x + edge_req < bmin.x
                    || pt.x - edge_req > bmax.x
                    || pt.y + edge_req < bmin.y
                    || pt.y - edge_req > bmax.y
                {
                    continue;
                }
                for seg in pts.windows(2) {
                    let d = point_segment_dist_sq(pt, seg[0], seg[1]).sqrt();
                    if d < edge_req {
                        return None;
                    }
                    min_clear = min_clear.min(d);
                }
            }
            Some(min_clear)
        };

        let Some(n0_clear) = is_point_clear_core(n0_pos, true) else {
            return None;
        };
        // Reject immediately if `n0_pos` sits on top of another unconsumed stub's base/stem.
        for (_, s_node, _, _, pts) in &other_stub_polylines {
            if *s_node == anchor_node {
                continue;
            }
            for seg in pts.windows(2) {
                if point_segment_dist_sq(n0_pos, seg[0], seg[1]) < 28.0 * 28.0 {
                    return None;
                }
            }
        }

        let lanes_per_dir = self.edges.first().map_or(1, |e| e.lanes.len());
        let base_radius = self.lane_width * lanes_per_dir as f32 + 2.4;
        let half_corridor_width = self.lane_width * lanes_per_dir as f32;
        let bridge_in_dir = (stub.spline.p2 - n0_pos).normalize_or_zero();

        let rotate_vec = |v: Vec2, angle: f32| -> Vec2 {
            let (s, c) = angle.sin_cos();
            Vec2::new(v.x * c - v.y * s, v.x * s + v.y * c).normalize_or_zero()
        };

        // Precompute outgoing tangent directions per existing node for Case B degree-3 tie checks.
        let existing_arm_dirs: Vec<Vec<Vec2>> = (0..self.nodes.len())
            .map(|nid| {
                let mut dirs: Vec<Vec2> = self.nodes[nid]
                    .outgoing_roads
                    .iter()
                    .map(|&rid| {
                        self.edges[rid]
                            .spline
                            .sample_at_distance(0.5)
                            .tangent
                            .normalize_or_zero()
                    })
                    .collect();
                for &sid in &self.nodes[nid].expansion_stubs {
                    dirs.push(
                        self.expansion_stubs[sid]
                            .spline
                            .sample_at_distance(0.5)
                            .tangent
                            .normalize_or_zero(),
                    );
                }
                dirs
            })
            .collect();

        let preferred_shape = ((self.seed ^ expansion_salt ^ (stub_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) % 4) as usize;
        let shape_templates: [(usize, &[(usize, usize)]); 4] = [
            // 0: Asymmetric 3-node crescent wedge
            (0, &[(0, 1), (0, 2), (1, 2)]),
            // 1: Swept 4-node boomerang / L-boulevard quad
            (1, &[(0, 1), (1, 3), (3, 2), (2, 0)]),
            // 2: Offset 4-node twin-triangle chevron
            (2, &[(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]),
            // 3: Staggered 5-node cantilevered district
            (3, &[(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4)]),
        ];

        #[inline]
        fn aabb_disjoint(a_min: Vec2, a_max: Vec2, b_min: Vec2, b_max: Vec2, pad: f32) -> bool {
            a_max.x + pad < b_min.x
                || b_max.x + pad < a_min.x
                || a_max.y + pad < b_min.y
                || b_max.y + pad < a_min.y
        }

        let mut best_plan: Option<PlannedExpansion> = None;

        for &shape_kind_ref in &shape_templates {
            let (shape_kind, edge_pairs) = shape_kind_ref;
            for &flip_side in &[false, true] {
                let side = if flip_side { 1.0f32 } else { -1.0f32 };
                for &angle_deg in &[0.0f32, 18.0, -18.0, 36.0, -36.0, 54.0, -54.0, 72.0, -72.0] {
                    if angle_deg.abs() > 60.0
                        && best_plan.as_ref().is_some_and(|p| !p.tie_edges.is_empty())
                    {
                        continue;
                    }
                    for &scale in &[1.0f32, 1.15, 0.88] {
                        if scale < 0.95
                            && best_plan.as_ref().is_some_and(|p| !p.tie_edges.is_empty())
                        {
                            continue;
                        }
                        let mut rng = DeterministicRng::new(
                            self.seed
                                ^ expansion_salt
                                ^ ((stub_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                ^ ((shape_kind as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                                ^ (if flip_side { 0x94D0_49BB_1331_11EB } else { 0 }),
                        );
                        let fwd = rotate_vec(end_dir, angle_deg.to_radians());
                        let perp = Vec2::new(-fwd.y, fwd.x) * side;

                        let new_positions: Vec<Vec2> = match shape_kind {
                            0 => {
                                let n1 = n0_pos
                                    + fwd * (rng.range_f32(114.0, 144.0) * scale)
                                    + perp * (rng.range_f32(88.0, 120.0) * scale);
                                let n2 = n0_pos
                                    + fwd * (rng.range_f32(154.0, 194.0) * scale)
                                    - perp * (rng.range_f32(46.0, 82.0) * scale);
                                vec![n0_pos, n1, n2]
                            }
                            1 => {
                                let n1 = n0_pos
                                    + fwd * (rng.range_f32(64.0, 98.0) * scale)
                                    + perp * (rng.range_f32(114.0, 148.0) * scale);
                                let n2 = n0_pos
                                    + fwd * (rng.range_f32(142.0, 182.0) * scale)
                                    - perp * (rng.range_f32(38.0, 70.0) * scale);
                                let n3 = n0_pos
                                    + fwd * (rng.range_f32(204.0, 248.0) * scale)
                                    + perp * (rng.range_f32(70.0, 118.0) * scale);
                                vec![n0_pos, n1, n2, n3]
                            }
                            2 => {
                                let n1 = n0_pos
                                    + fwd * (rng.range_f32(114.0, 144.0) * scale)
                                    - perp * (rng.range_f32(68.0, 96.0) * scale);
                                let n2 = n0_pos
                                    + fwd * (rng.range_f32(78.0, 108.0) * scale)
                                    + perp * (rng.range_f32(94.0, 126.0) * scale);
                                let n3 = n0_pos
                                    + fwd * (rng.range_f32(200.0, 244.0) * scale)
                                    + perp * (rng.range_f32(24.0, 66.0) * scale);
                                vec![n0_pos, n1, n2, n3]
                            }
                            _ => {
                                let n1 = n0_pos
                                    + fwd * (rng.range_f32(94.0, 122.0) * scale)
                                    - perp * (rng.range_f32(66.0, 90.0) * scale);
                                let n2 = n0_pos
                                    + fwd * (rng.range_f32(118.0, 148.0) * scale)
                                    + perp * (rng.range_f32(94.0, 126.0) * scale);
                                let n3 = n0_pos
                                    + fwd * (rng.range_f32(208.0, 246.0) * scale)
                                    - perp * (rng.range_f32(24.0, 56.0) * scale);
                                let n4 = n0_pos
                                    + fwd * (rng.range_f32(234.0, 276.0) * scale)
                                    + perp * (rng.range_f32(88.0, 126.0) * scale);
                                vec![n0_pos, n1, n2, n3, n4]
                            }
                        };

                        // Check node clearances against existing core geometry and pairwise spacing.
                        let mut min_clear = n0_clear;
                        let mut nodes_ok = true;
                        for &pt in &new_positions[1..] {
                            if let Some(c) = is_point_clear_core(pt, false) {
                                min_clear = min_clear.min(c);
                            } else {
                                nodes_ok = false;
                                break;
                            }
                        }
                        if !nodes_ok {
                            continue;
                        }
                        for i in 0..new_positions.len() {
                            for j in (i + 1)..new_positions.len() {
                                if new_positions[i].distance(new_positions[j]) < 84.0 {
                                    nodes_ok = false;
                                    break;
                                }
                            }
                            if !nodes_ok {
                                break;
                            }
                        }
                        if !nodes_ok {
                            continue;
                        }

                        // Preliminary straight-segment clearance check for internal edges.
                        let mut segs_ok = true;
                        for &(lu, lv) in edge_pairs {
                            let pa = new_positions[lu];
                            let pb = new_positions[lv];
                            let smin = pa.min(pb);
                            let smax = pa.max(pb);
                            for node in &self.nodes {
                                let potential_r = roundabout_outer_radius(node.base_radius);
                                let req = potential_r + 28.0;
                                if node.position.x + req < smin.x
                                    || node.position.x - req > smax.x
                                    || node.position.y + req < smin.y
                                    || node.position.y - req > smax.y
                                {
                                    continue;
                                }
                                if point_segment_dist_sq(node.position, pa, pb) < req * req {
                                    segs_ok = false;
                                    break;
                                }
                            }
                            if !segs_ok {
                                break;
                            }
                            for (lk, &lp) in new_positions.iter().enumerate() {
                                if lk != lu
                                    && lk != lv
                                    && point_segment_dist_sq(lp, pa, pb) < 42.0 * 42.0
                                {
                                    segs_ok = false;
                                    break;
                                }
                            }
                            if !segs_ok {
                                break;
                            }
                            for z in blocked_zones {
                                if point_segment_dist_sq(z.center, pa, pb)
                                    < (z.half_size * 1.42 + 16.0).powi(2)
                                    || segment_segment_dist_sq(pa, pb, z.host_pos, z.gate_pos)
                                        < 28.0 * 28.0
                                {
                                    segs_ok = false;
                                    break;
                                }
                            }
                            if !segs_ok {
                                break;
                            }
                            for (_, _, bmin, bmax, pts) in &existing_edge_polylines {
                                if aabb_disjoint(smin, smax, *bmin, *bmax, 28.0) {
                                    continue;
                                }
                                if pts.windows(2).any(|s| {
                                    segments_intersect(pa, pb, s[0], s[1])
                                        || segment_segment_dist_sq(pa, pb, s[0], s[1])
                                            < 28.0 * 28.0
                                }) {
                                    segs_ok = false;
                                    break;
                                }
                            }
                            if !segs_ok {
                                break;
                            }
                            if !aabb_disjoint(smin, smax, bridge_min, bridge_max, 26.0)
                                && bridge_pts.windows(2).any(|s| {
                                    let skip_n0 =
                                        (lu == 0 || lv == 0) && s[1].distance(n0_pos) < 28.0;
                                    !skip_n0
                                        && (segments_intersect(pa, pb, s[0], s[1])
                                            || segment_segment_dist_sq(pa, pb, s[0], s[1])
                                                < 26.0 * 26.0)
                                })
                            {
                                segs_ok = false;
                                break;
                            }
                        }
                        if !segs_ok {
                            continue;
                        }

                        // Compute aligned, gently curved Bézier controls for internal edges.
                        let mut desired_dirs: Vec<(Vec2, Vec2)> = edge_pairs
                            .iter()
                            .map(|&(lu, lv)| {
                                let d = (new_positions[lv] - new_positions[lu]).normalize_or_zero();
                                (d, -d)
                            })
                            .collect();

                        // Smoothly align degree-3 pass-through pairs where collinear enough.
                        for lu in 1..new_positions.len() {
                            let mut inc: Vec<(usize, bool, Vec2)> = Vec::new();
                            for (ei, &(ea, eb)) in edge_pairs.iter().enumerate() {
                                if ea == lu {
                                    inc.push((ei, true, desired_dirs[ei].0));
                                } else if eb == lu {
                                    inc.push((ei, false, desired_dirs[ei].1));
                                }
                            }
                            if inc.len() == 3 {
                                let mut best = (0usize, 1usize);
                                let mut best_dot = f32::INFINITY;
                                for i in 0..3 {
                                    for j in (i + 1)..3 {
                                        let d = inc[i].2.dot(inc[j].2);
                                        if d < best_dot {
                                            best_dot = d;
                                            best = (i, j);
                                        }
                                    }
                                }
                                if best_dot < -0.55 {
                                    let axis = (inc[best.0].2 - inc[best.1].2).normalize_or_zero();
                                    if axis.length_squared() > 0.5
                                        && axis.dot(inc[best.0].2) > 0.80
                                        && (-axis).dot(inc[best.1].2) > 0.80
                                    {
                                        if inc[best.0].1 {
                                            desired_dirs[inc[best.0].0].0 = axis;
                                        } else {
                                            desired_dirs[inc[best.0].0].1 = axis;
                                        }
                                        if inc[best.1].1 {
                                            desired_dirs[inc[best.1].0].0 = -axis;
                                        } else {
                                            desired_dirs[inc[best.1].0].1 = -axis;
                                        }
                                    }
                                }
                            }
                        }

                        // Check angular separation between incident arms at every local node >= 36 deg.
                        let min_arm_cos = 36.0f32.to_radians().cos();
                        let mut angles_ok = true;
                        for lu in 0..new_positions.len() {
                            let mut arms: Vec<Vec2> = Vec::new();
                            if lu == 0 && bridge_in_dir.length_squared() > 0.5 {
                                arms.push(bridge_in_dir);
                            }
                            for (ei, &(ea, eb)) in edge_pairs.iter().enumerate() {
                                if ea == lu {
                                    arms.push(desired_dirs[ei].0);
                                } else if eb == lu {
                                    arms.push(desired_dirs[ei].1);
                                }
                            }
                            for i in 0..arms.len() {
                                for j in (i + 1)..arms.len() {
                                    if arms[i].dot(arms[j]) > min_arm_cos {
                                        angles_ok = false;
                                        break;
                                    }
                                }
                                if !angles_ok {
                                    break;
                                }
                            }
                            if !angles_ok {
                                break;
                            }
                        }
                        if !angles_ok {
                            continue;
                        }

                        let mut new_edges: Vec<(usize, usize, Vec2, Vec2)> =
                            Vec::with_capacity(edge_pairs.len());
                        let mut new_edge_samples: Vec<(usize, usize, Vec2, Vec2, Vec<Vec2>)> =
                            Vec::with_capacity(edge_pairs.len());
                        let mut curves_ok = true;
                        for (ei, &(lu, lv)) in edge_pairs.iter().enumerate() {
                            let pa = new_positions[lu];
                            let pb = new_positions[lv];
                            let len = pa.distance(pb).max(1.0);
                            let chord_dir = (pb - pa) / len;
                            let chord_perp = Vec2::new(-chord_dir.y, chord_dir.x);
                            let (du, dv) = desired_dirs[ei];
                            let bend_sign = if ei % 2 == 0 { 1.0 } else { -1.0 };
                            let bend_amt = rng.range_f32(0.05, 0.11) * len * bend_sign;
                            let candidates = [
                                (
                                    pa + du * (0.35 * len) + chord_perp * (bend_amt * 0.6),
                                    pb + dv * (0.35 * len) + chord_perp * (bend_amt * 0.6),
                                ),
                                (
                                    pa + du * (0.35 * len) - chord_perp * (bend_amt * 0.5),
                                    pb + dv * (0.35 * len) - chord_perp * (bend_amt * 0.5),
                                ),
                                (pa + du * (0.35 * len), pb + dv * (0.35 * len)),
                            ];
                            let mut picked: Option<(Vec2, Vec2, Vec2, Vec2, Vec<Vec2>)> = None;
                            for &(p1, p2) in &candidates {
                                let pts: Vec<Vec2> = (0..=6)
                                    .map(|s| eval_cubic_position(pa, p1, p2, pb, s as f32 / 6.0))
                                    .collect();
                                let (cmin, cmax) = pts_aabb(&pts);
                                let mut c_ok = true;
                                for node in &self.nodes {
                                    let pot_r = roundabout_outer_radius(node.base_radius);
                                    let req = pot_r + 24.0;
                                    if node.position.x + req < cmin.x
                                        || node.position.x - req > cmax.x
                                        || node.position.y + req < cmin.y
                                        || node.position.y - req > cmax.y
                                    {
                                        continue;
                                    }
                                    if pts.windows(2).any(|seg| {
                                        point_segment_dist_sq(node.position, seg[0], seg[1])
                                            < req * req
                                    }) {
                                        c_ok = false;
                                        break;
                                    }
                                }
                                if !c_ok {
                                    continue;
                                }
                                for (lk, &lp) in new_positions.iter().enumerate() {
                                    if lk == lu || lk == lv {
                                        continue;
                                    }
                                    if lp.x + 36.0 < cmin.x
                                        || lp.x - 36.0 > cmax.x
                                        || lp.y + 36.0 < cmin.y
                                        || lp.y - 36.0 > cmax.y
                                    {
                                        continue;
                                    }
                                    if pts.windows(2).any(|seg| {
                                        point_segment_dist_sq(lp, seg[0], seg[1]) < 36.0 * 36.0
                                    }) {
                                        c_ok = false;
                                        break;
                                    }
                                }
                                if !c_ok {
                                    continue;
                                }
                                for z in blocked_zones {
                                    let req = z.half_size * 1.42 + 14.0;
                                    if z.center.x + req < cmin.x
                                        || z.center.x - req > cmax.x
                                        || z.center.y + req < cmin.y
                                        || z.center.y - req > cmax.y
                                    {
                                        if segment_segment_dist_sq(
                                            pa, pb, z.host_pos, z.gate_pos,
                                        ) < 26.0 * 26.0
                                        {
                                            c_ok = false;
                                            break;
                                        }
                                        continue;
                                    }
                                    if pts.windows(2).any(|seg| {
                                        point_segment_dist_sq(z.center, seg[0], seg[1]) < req * req
                                            || segment_segment_dist_sq(
                                                seg[0], seg[1], z.host_pos, z.gate_pos,
                                            ) < 26.0 * 26.0
                                    }) {
                                        c_ok = false;
                                        break;
                                    }
                                }
                                if !c_ok {
                                    continue;
                                }
                                for (_, _, emin, emax, epts) in &existing_edge_polylines {
                                    if aabb_disjoint(cmin, cmax, *emin, *emax, 24.0) {
                                        continue;
                                    }
                                    for seg in pts.windows(2) {
                                        if epts.windows(2).any(|s| {
                                            segments_intersect(seg[0], seg[1], s[0], s[1])
                                                || segment_segment_dist_sq(
                                                    seg[0], seg[1], s[0], s[1],
                                                ) < 24.0 * 24.0
                                        }) {
                                            c_ok = false;
                                            break;
                                        }
                                    }
                                    if !c_ok {
                                        break;
                                    }
                                }
                                if !c_ok {
                                    continue;
                                }
                                for &(ou, ov, omin, omax, ref opts) in &new_edge_samples {
                                    if aabb_disjoint(cmin, cmax, omin, omax, 22.0) {
                                        continue;
                                    }
                                    let share_u = ou == lu || ov == lu;
                                    let share_v = ou == lv || ov == lv;
                                    for s1 in pts.windows(2) {
                                        let m1 = (s1[0] + s1[1]) * 0.5;
                                        let touch_u1 = share_u
                                            && (s1[0].distance(pa) < 1.0
                                                || s1[1].distance(pa) < 1.0
                                                || m1.distance(pa) < 22.0);
                                        let touch_v1 = share_v
                                            && (s1[0].distance(pb) < 1.0
                                                || s1[1].distance(pb) < 1.0
                                                || m1.distance(pb) < 22.0);
                                        if touch_u1 || touch_v1 {
                                            continue;
                                        }
                                        for s2 in opts.windows(2) {
                                            let m2 = (s2[0] + s2[1]) * 0.5;
                                            let touch_u2 = share_u
                                                && (s2[0].distance(pa) < 1.0
                                                    || s2[1].distance(pa) < 1.0
                                                    || m2.distance(pa) < 22.0);
                                            let touch_v2 = share_v
                                                && (s2[0].distance(pb) < 1.0
                                                    || s2[1].distance(pb) < 1.0
                                                    || m2.distance(pb) < 22.0);
                                            if touch_u2 || touch_v2 {
                                                continue;
                                            }
                                            let near_shared = (share_u
                                                && m1.distance(pa) < 44.0
                                                && m2.distance(pa) < 44.0)
                                                || (share_v
                                                    && m1.distance(pb) < 44.0
                                                    && m2.distance(pb) < 44.0);
                                            if segments_intersect(s1[0], s1[1], s2[0], s2[1])
                                                || (!near_shared
                                                    && segment_segment_dist_sq(
                                                        s1[0], s1[1], s2[0], s2[1],
                                                    ) < 22.0 * 22.0)
                                            {
                                                c_ok = false;
                                                break;
                                            }
                                        }
                                        if !c_ok {
                                            break;
                                        }
                                    }
                                    if !c_ok {
                                        break;
                                    }
                                }
                                if c_ok {
                                    picked = Some((p1, p2, cmin, cmax, pts));
                                    break;
                                }
                            }
                            if let Some((p1, p2, cmin, cmax, pts)) = picked {
                                new_edges.push((lu, lv, p1, p2));
                                new_edge_samples.push((lu, lv, cmin, cmax, pts));
                            } else {
                                curves_ok = false;
                                break;
                            }
                        }
                        if !curves_ok {
                            continue;
                        }

                        // Compute per-local-node current degree and arm exit tangents.
                        let mut local_deg = vec![0usize; new_positions.len()];
                        local_deg[0] = 1; // bridge from anchor_node
                        let mut local_arm_dirs: Vec<Vec<Vec2>> = vec![Vec::new(); new_positions.len()];
                        if bridge_in_dir.length_squared() > 0.5 {
                            local_arm_dirs[0].push(bridge_in_dir);
                        }
                        for (ei, &(lu, lv)) in edge_pairs.iter().enumerate() {
                            local_deg[lu] += 1;
                            local_deg[lv] += 1;
                            local_arm_dirs[lu].push(desired_dirs[ei].0);
                            local_arm_dirs[lv].push(desired_dirs[ei].1);
                        }

                        // Search for up to `max_ties` loop connections back to existing nodes/stubs.
                        let max_ties = if new_positions.len() <= 3 { 1usize } else { 2usize };
                        let min_tie_arm_cos = 40.0f32.to_radians().cos();
                        let min_exist_arm_cos = 42.0f32.to_radians().cos();

                        struct TieCand {
                            lu: usize,
                            existing_v: NodeId,
                            consumed_stub: Option<usize>,
                            p1: Vec2,
                            p2: Vec2,
                            dir_at_lu: Vec2,
                            score: f32,
                        }

                        let mut tie_cands: Vec<TieCand> = Vec::new();
                        for lu in 1..new_positions.len() {
                            if local_deg[lu] >= 4 {
                                continue;
                            }
                            let pa = new_positions[lu];

                            // Sub-case A: stitch directly onto another existing ExpansionStub.
                            for (sid, s) in self.expansion_stubs.iter().enumerate() {
                                if sid == stub_idx || s.node_id == anchor_node {
                                    continue;
                                }
                                let existing_v = s.node_id;
                                if facility_hosts.get(existing_v).copied().unwrap_or(false) {
                                    continue;
                                }
                                let pb = self.nodes[existing_v].position;
                                let dist = pa.distance(pb);
                                if !(88.0..=305.0).contains(&dist) {
                                    continue;
                                }
                                let stub_exit_dir = (s.spline.p1 - pb).normalize_or_zero();
                                let stub_dir = if stub_exit_dir.length_squared() > 0.5 {
                                    stub_exit_dir
                                } else {
                                    s.direction
                                };
                                let v_to_lu = (pa - pb).normalize_or_zero();
                                if v_to_lu.dot(stub_dir) < 0.25 {
                                    continue;
                                }
                                let dir_lu = (pb - pa).normalize_or_zero();
                                if local_arm_dirs[lu]
                                    .iter()
                                    .any(|a| a.dot(dir_lu) > min_tie_arm_cos)
                                {
                                    continue;
                                }
                                let p1 = pa + dir_lu * (0.35 * dist);
                                let p2 = pb + stub_dir * (0.35 * dist);
                                let t_mid = eval_cubic_derivative(pa, p1, p2, pb, 0.5).normalize_or_zero();
                                if t_mid.dot(dir_lu) < 0.15 {
                                    continue;
                                }
                                let hops = hop_dist.get(existing_v).copied().unwrap_or(1).min(5);
                                tie_cands.push(TieCand {
                                    lu,
                                    existing_v,
                                    consumed_stub: Some(sid),
                                    p1,
                                    p2,
                                    dir_at_lu: dir_lu,
                                    score: 48.0 + (hops as f32) * 14.0 - dist * 0.08,
                                });
                            }

                            // Sub-case B: tie directly into an existing 3-way non-facility node.
                            for existing_v in 0..self.nodes.len() {
                                if existing_v == anchor_node
                                    || facility_hosts.get(existing_v).copied().unwrap_or(false)
                                    || self.nodes[existing_v].connected_road_count() != 3
                                    || !self.nodes[existing_v].expansion_stubs.is_empty()
                                {
                                    continue;
                                }
                                let pb = self.nodes[existing_v].position;
                                let dist = pa.distance(pb);
                                if !(90.0..=275.0).contains(&dist) {
                                    continue;
                                }
                                let v_to_lu = (pa - pb).normalize_or_zero();
                                let dir_lu = -v_to_lu;
                                if local_arm_dirs[lu]
                                    .iter()
                                    .any(|a| a.dot(dir_lu) > min_tie_arm_cos)
                                {
                                    continue;
                                }
                                // Pick cleanly separated departure angle at existing_v.
                                let mut best_exit: Option<(Vec2, f32)> = None;
                                for &deg in &[0.0f32, 12.0, -12.0, 22.0, -22.0] {
                                    let cand_exit = rotate_vec(v_to_lu, deg.to_radians());
                                    if existing_arm_dirs[existing_v]
                                        .iter()
                                        .all(|a| a.dot(cand_exit) <= min_exist_arm_cos)
                                    {
                                        let min_dot = existing_arm_dirs[existing_v]
                                            .iter()
                                            .map(|a| a.dot(cand_exit))
                                            .fold(-1.0f32, f32::max);
                                        if best_exit.is_none_or(|b| min_dot < b.1) {
                                            best_exit = Some((cand_exit, min_dot));
                                        }
                                    }
                                }
                                let Some((exit_v, _)) = best_exit else {
                                    continue;
                                };
                                let p1 = pa + dir_lu * (0.35 * dist);
                                let p2 = pb + exit_v * (0.35 * dist);
                                let hops = hop_dist.get(existing_v).copied().unwrap_or(1).min(5);
                                tie_cands.push(TieCand {
                                    lu,
                                    existing_v,
                                    consumed_stub: None,
                                    p1,
                                    p2,
                                    dir_at_lu: dir_lu,
                                    score: 22.0 + (hops as f32) * 14.0 - dist * 0.08,
                                });
                            }
                        }

                        // Filter candidate tie edges lazily in score order against geometry.
                        tie_cands.sort_by(|a, b| b.score.total_cmp(&a.score));
                        let mut tie_edges: Vec<(usize, NodeId, Option<usize>, Vec2, Vec2)> =
                            Vec::new();
                        let mut tie_polylines: Vec<(usize, NodeId, Vec<Vec2>, Vec2, Vec2)> =
                            Vec::new();
                        let mut used_existing_ties: Vec<NodeId> = Vec::new();
                        let mut consumed_stubs: Vec<usize> = vec![stub_idx];
                        let mut tie_bonus_score = 0.0f32;

                        for tc in tie_cands {
                            if tie_edges.len() >= max_ties {
                                break;
                            }
                            if local_deg[tc.lu] >= 4
                                || used_existing_ties.contains(&tc.existing_v)
                            {
                                continue;
                            }
                            if let Some(cs) = tc.consumed_stub {
                                if consumed_stubs.contains(&cs) {
                                    continue;
                                }
                            }
                            let pa = new_positions[tc.lu];
                            let pb = self.nodes[tc.existing_v].position;
                            let pts: Vec<Vec2> = (0..=6)
                                .map(|k| {
                                    eval_cubic_position(pa, tc.p1, tc.p2, pb, k as f32 / 6.0)
                                })
                                .collect();
                            let (tmin, tmax) = pts_aabb(&pts);

                            let mut clear = true;
                            for node in &self.nodes {
                                let pot_r = roundabout_outer_radius(node.base_radius);
                                let req = pot_r + 24.0;
                                if node.position.x + req < tmin.x
                                    || node.position.x - req > tmax.x
                                    || node.position.y + req < tmin.y
                                    || node.position.y - req > tmax.y
                                {
                                    continue;
                                }
                                for seg in pts.windows(2) {
                                    let mid = (seg[0] + seg[1]) * 0.5;
                                    if node.id == tc.existing_v && mid.distance(pb) < 28.0 {
                                        continue;
                                    }
                                    if point_segment_dist_sq(node.position, seg[0], seg[1])
                                        < req * req
                                    {
                                        clear = false;
                                        break;
                                    }
                                }
                                if !clear {
                                    break;
                                }
                            }
                            if !clear {
                                continue;
                            }
                            for (lk, &lp) in new_positions.iter().enumerate() {
                                if lk == tc.lu {
                                    continue;
                                }
                                if lp.x + 40.0 < tmin.x
                                    || lp.x - 40.0 > tmax.x
                                    || lp.y + 40.0 < tmin.y
                                    || lp.y - 40.0 > tmax.y
                                {
                                    continue;
                                }
                                if pts.windows(2).any(|seg| {
                                    point_segment_dist_sq(lp, seg[0], seg[1]) < 40.0 * 40.0
                                }) {
                                    clear = false;
                                    break;
                                }
                            }
                            if !clear {
                                continue;
                            }
                            for z in blocked_zones {
                                if pts.windows(2).any(|seg| {
                                    point_segment_dist_sq(z.center, seg[0], seg[1])
                                        < (z.half_size * 1.42 + 16.0).powi(2)
                                        || segment_segment_dist_sq(
                                            seg[0], seg[1], z.host_pos, z.gate_pos,
                                        ) < 28.0 * 28.0
                                }) {
                                    clear = false;
                                    break;
                                }
                            }
                            if !clear {
                                continue;
                            }
                            for (ea, eb, emin, emax, opts) in &existing_edge_polylines {
                                if aabb_disjoint(tmin, tmax, *emin, *emax, 24.0) {
                                    continue;
                                }
                                let incident_v = *ea == tc.existing_v || *eb == tc.existing_v;
                                for seg in pts.windows(2) {
                                    let mid = (seg[0] + seg[1]) * 0.5;
                                    for s2 in opts.windows(2) {
                                        let m2 = (s2[0] + s2[1]) * 0.5;
                                        if incident_v
                                            && mid.distance(pb) < 34.0
                                            && m2.distance(pb) < 34.0
                                        {
                                            continue;
                                        }
                                        if segments_intersect(seg[0], seg[1], s2[0], s2[1])
                                            || segment_segment_dist_sq(
                                                seg[0], seg[1], s2[0], s2[1],
                                            ) < 24.0 * 24.0
                                        {
                                            clear = false;
                                            break;
                                        }
                                    }
                                    if !clear {
                                        break;
                                    }
                                }
                                if !clear {
                                    break;
                                }
                            }
                            if !clear {
                                continue;
                            }
                            if !aabb_disjoint(tmin, tmax, bridge_min, bridge_max, 26.0)
                                && pts.windows(2).any(|seg| {
                                    bridge_pts.windows(2).any(|bseg| {
                                        segments_intersect(seg[0], seg[1], bseg[0], bseg[1])
                                            || segment_segment_dist_sq(
                                                seg[0], seg[1], bseg[0], bseg[1],
                                            ) < 26.0 * 26.0
                                    })
                                })
                            {
                                continue;
                            }
                            for (ou, ov, omin, omax, opts) in &new_edge_samples {
                                if aabb_disjoint(tmin, tmax, *omin, *omax, 24.0) {
                                    continue;
                                }
                                let incident_u = *ou == tc.lu || *ov == tc.lu;
                                for seg in pts.windows(2) {
                                    let mid = (seg[0] + seg[1]) * 0.5;
                                    for s2 in opts.windows(2) {
                                        let m2 = (s2[0] + s2[1]) * 0.5;
                                        if incident_u
                                            && mid.distance(pa) < 32.0
                                            && m2.distance(pa) < 32.0
                                        {
                                            continue;
                                        }
                                        if segments_intersect(seg[0], seg[1], s2[0], s2[1])
                                            || segment_segment_dist_sq(
                                                seg[0], seg[1], s2[0], s2[1],
                                            ) < 24.0 * 24.0
                                        {
                                            clear = false;
                                            break;
                                        }
                                    }
                                    if !clear {
                                        break;
                                    }
                                }
                                if !clear {
                                    break;
                                }
                            }
                            if !clear {
                                continue;
                            }
                            for (tu, _tv, tpts, tpmin, tpmax) in &tie_polylines {
                                if aabb_disjoint(tmin, tmax, *tpmin, *tpmax, 28.0) {
                                    continue;
                                }
                                let incident_tu = *tu == tc.lu;
                                for seg in pts.windows(2) {
                                    let mid = (seg[0] + seg[1]) * 0.5;
                                    for s2 in tpts.windows(2) {
                                        let m2 = (s2[0] + s2[1]) * 0.5;
                                        if incident_tu
                                            && mid.distance(pa) < 32.0
                                            && m2.distance(pa) < 32.0
                                        {
                                            continue;
                                        }
                                        if segments_intersect(seg[0], seg[1], s2[0], s2[1])
                                            || segment_segment_dist_sq(
                                                seg[0], seg[1], s2[0], s2[1],
                                            ) < 28.0 * 28.0
                                        {
                                            clear = false;
                                            break;
                                        }
                                    }
                                    if !clear {
                                        break;
                                    }
                                }
                                if !clear {
                                    break;
                                }
                            }
                            if !clear {
                                continue;
                            }

                            local_deg[tc.lu] += 1;
                            local_arm_dirs[tc.lu].push(tc.dir_at_lu);
                            used_existing_ties.push(tc.existing_v);
                            if let Some(cs) = tc.consumed_stub {
                                consumed_stubs.push(cs);
                            }
                            tie_bonus_score += if tie_edges.is_empty() {
                                135.0 + tc.score
                            } else {
                                42.0 + tc.score * 0.5
                            };
                            tie_edges.push((
                                tc.lu,
                                tc.existing_v,
                                tc.consumed_stub,
                                tc.p1,
                                tc.p2,
                            ));
                            tie_polylines.push((tc.lu, tc.existing_v, pts, tmin, tmax));
                        }

                        // Ensure all unconsumed stubs remain clear of `new_positions[1..]`, `new_edges`,
                        // and `tie_polylines`.
                        let mut unconsumed_ok = true;
                        for (sid, s_node, sbmin, sbmax, spts) in &other_stub_polylines {
                            if consumed_stubs.contains(sid) {
                                continue;
                            }
                            for &np in &new_positions[1..] {
                                if np.x + 40.0 < sbmin.x
                                    || np.x - 40.0 > sbmax.x
                                    || np.y + 40.0 < sbmin.y
                                    || np.y - 40.0 > sbmax.y
                                {
                                    continue;
                                }
                                for s2 in spts.windows(2) {
                                    if point_segment_dist_sq(np, s2[0], s2[1]) < 40.0 * 40.0 {
                                        unconsumed_ok = false;
                                        break;
                                    }
                                }
                                if !unconsumed_ok {
                                    break;
                                }
                            }
                            if !unconsumed_ok {
                                break;
                            }
                            for (_, _, nmin, nmax, npts) in &new_edge_samples {
                                if aabb_disjoint(*sbmin, *sbmax, *nmin, *nmax, 26.0) {
                                    continue;
                                }
                                for s1 in npts.windows(2) {
                                    if spts.windows(2).any(|s2| {
                                        segments_intersect(s1[0], s1[1], s2[0], s2[1])
                                            || segment_segment_dist_sq(s1[0], s1[1], s2[0], s2[1])
                                                < 26.0 * 26.0
                                    }) {
                                        unconsumed_ok = false;
                                        break;
                                    }
                                }
                                if !unconsumed_ok {
                                    break;
                                }
                            }
                            if !unconsumed_ok {
                                break;
                            }
                            for &(_, tv, ref tpts, tpmin, tpmax) in &tie_polylines {
                                if aabb_disjoint(*sbmin, *sbmax, tpmin, tpmax, 26.0) {
                                    continue;
                                }
                                let pb = self.nodes[tv].position;
                                let same_host = *s_node == tv;
                                for s1 in tpts.windows(2) {
                                    let m1 = (s1[0] + s1[1]) * 0.5;
                                    for s2 in spts.windows(2) {
                                        let m2 = (s2[0] + s2[1]) * 0.5;
                                        if same_host
                                            && m1.distance(pb) < 32.0
                                            && m2.distance(pb) < 32.0
                                        {
                                            continue;
                                        }
                                        if segments_intersect(s1[0], s1[1], s2[0], s2[1])
                                            || segment_segment_dist_sq(s1[0], s1[1], s2[0], s2[1])
                                                < 26.0 * 26.0
                                        {
                                            unconsumed_ok = false;
                                            break;
                                        }
                                    }
                                    if !unconsumed_ok {
                                        break;
                                    }
                                }
                                if !unconsumed_ok {
                                    break;
                                }
                            }
                            if !unconsumed_ok {
                                break;
                            }
                        }
                        if !unconsumed_ok {
                            continue;
                        }

                        // Place outward expansion stubs: mandatory for any degree-2 node, then
                        // optional frontier stub(s) on outer degree-3 nodes up to `>= 1` total.
                        let mut new_stubs: Vec<(usize, Vec2, Spline1D)> = Vec::new();
                        let try_place_stub_on = |local_n: usize,
                                                 arm_dirs: &[Vec2],
                                                 existing_stubs: &[(usize, Vec2, Spline1D)],
                                                 rng: &mut DeterministicRng|
                         -> Option<(Vec2, Spline1D)> {
                            let pa = new_positions[local_n];
                            let stub_len = rng.range_f32(105.0, 136.0);
                            let out_from_map = (pa - map_centroid).normalize_or_zero();
                            let out_from_n0 = (pa - n0_pos).normalize_or_zero();
                            let base_dir = (out_from_map * 0.65 + fwd * 0.35 + out_from_n0 * 0.25)
                                .normalize_or_zero();
                            let base_dir = if base_dir.length_squared() > 0.25 {
                                base_dir
                            } else {
                                fwd
                            };

                            for &deg in &[
                                0.0f32, 20.0, -20.0, 42.0, -42.0, 65.0, -65.0, 90.0, -90.0, 120.0,
                                -120.0,
                            ] {
                                let dir = rotate_vec(base_dir, deg.to_radians());
                                if arm_dirs
                                    .iter()
                                    .any(|a| a.dot(dir) > 44.0f32.to_radians().cos())
                                {
                                    continue;
                                }
                                let pb = pa + dir * stub_len;
                                let rmin = pa.min(pb);
                                let rmax = pa.max(pb);
                                let mut clear_ok = true;
                                for (li, &lp) in new_positions.iter().enumerate() {
                                    if li != local_n
                                        && point_segment_dist_sq(lp, pa, pb) < 42.0 * 42.0
                                    {
                                        clear_ok = false;
                                        break;
                                    }
                                }
                                if !clear_ok {
                                    continue;
                                }
                                for node in &self.nodes {
                                    let pot_r = roundabout_outer_radius(node.base_radius);
                                    if point_segment_dist_sq(node.position, pa, pb)
                                        < (pot_r + 34.0).powi(2)
                                    {
                                        clear_ok = false;
                                        break;
                                    }
                                }
                                if !clear_ok {
                                    continue;
                                }
                                for z in blocked_zones {
                                    if point_segment_dist_sq(z.center, pa, pb)
                                        < (z.half_size * 1.42 + 18.0).powi(2)
                                        || segment_segment_dist_sq(
                                            pa, pb, z.host_pos, z.gate_pos,
                                        ) < 26.0 * 26.0
                                    {
                                        clear_ok = false;
                                        break;
                                    }
                                }
                                if !clear_ok {
                                    continue;
                                }
                                for (_, _, emin, emax, pts) in &existing_edge_polylines {
                                    if aabb_disjoint(rmin, rmax, *emin, *emax, 28.0) {
                                        continue;
                                    }
                                    if pts.windows(2).any(|s| {
                                        segments_intersect(pa, pb, s[0], s[1])
                                            || segment_segment_dist_sq(pa, pb, s[0], s[1])
                                                < 28.0 * 28.0
                                    }) {
                                        clear_ok = false;
                                        break;
                                    }
                                }
                                if !clear_ok {
                                    continue;
                                }
                                for (sid, _, sbmin, sbmax, spts) in &other_stub_polylines {
                                    if consumed_stubs.contains(sid)
                                        || aabb_disjoint(rmin, rmax, *sbmin, *sbmax, 30.0)
                                    {
                                        continue;
                                    }
                                    if spts.windows(2).any(|s| {
                                        segments_intersect(pa, pb, s[0], s[1])
                                            || segment_segment_dist_sq(pa, pb, s[0], s[1])
                                                < 30.0 * 30.0
                                    }) {
                                        clear_ok = false;
                                        break;
                                    }
                                }
                                if !clear_ok {
                                    continue;
                                }
                                for &(ou, ov, nmin, nmax, ref npts) in &new_edge_samples {
                                    if aabb_disjoint(rmin, rmax, nmin, nmax, 26.0) {
                                        continue;
                                    }
                                    let incident = ou == local_n || ov == local_n;
                                    for s in npts.windows(2) {
                                        let m = (s[0] + s[1]) * 0.5;
                                        if incident && m.distance(pa) < 28.0 {
                                            continue;
                                        }
                                        if segments_intersect(pa, pb, s[0], s[1])
                                            || segment_segment_dist_sq(pa, pb, s[0], s[1])
                                                < 26.0 * 26.0
                                        {
                                            clear_ok = false;
                                            break;
                                        }
                                    }
                                    if !clear_ok {
                                        break;
                                    }
                                }
                                if !clear_ok {
                                    continue;
                                }
                                for &(tu, _, ref tpts, tpmin, tpmax) in &tie_polylines {
                                    if aabb_disjoint(rmin, rmax, tpmin, tpmax, 26.0) {
                                        continue;
                                    }
                                    let incident = tu == local_n;
                                    for s in tpts.windows(2) {
                                        let m = (s[0] + s[1]) * 0.5;
                                        if incident && m.distance(pa) < 28.0 {
                                            continue;
                                        }
                                        if segments_intersect(pa, pb, s[0], s[1])
                                            || segment_segment_dist_sq(pa, pb, s[0], s[1])
                                                < 26.0 * 26.0
                                        {
                                            clear_ok = false;
                                            break;
                                        }
                                    }
                                    if !clear_ok {
                                        break;
                                    }
                                }
                                if !clear_ok {
                                    continue;
                                }
                                for (other_ln, _, other_sp) in existing_stubs {
                                    let oa = new_positions[*other_ln];
                                    let ob = other_sp.p3;
                                    if segments_intersect(pa, pb, oa, ob)
                                        || segment_segment_dist_sq(pa, pb, oa, ob) < 40.0 * 40.0
                                    {
                                        clear_ok = false;
                                        break;
                                    }
                                }
                                if clear_ok {
                                    let s_perp = Vec2::new(-dir.y, dir.x);
                                    let bend = s_perp * (side * 0.09 * stub_len);
                                    let spline = Spline1D::cubic(
                                        pa,
                                        pa + dir * (0.34 * stub_len) + bend * 0.4,
                                        pb - dir * (0.34 * stub_len) + bend,
                                        pb,
                                    );
                                    return Some((dir, spline));
                                }
                            }
                            None
                        };

                        let mut stubs_ok = true;
                        for lu in 0..new_positions.len() {
                            if local_deg[lu] == 2 {
                                if let Some((dir, spline)) = try_place_stub_on(
                                    lu,
                                    &local_arm_dirs[lu],
                                    &new_stubs,
                                    &mut rng,
                                ) {
                                    local_deg[lu] += 1;
                                    local_arm_dirs[lu].push(dir);
                                    new_stubs.push((lu, dir, spline));
                                } else {
                                    stubs_ok = false;
                                    break;
                                }
                            }
                        }
                        if !stubs_ok {
                            continue;
                        }

                        // Ensure at least 1-2 outward stubs for chaining subsequent map expansions.
                        if new_stubs.len() < 2 {
                            let mut frontier: Vec<usize> = (1..new_positions.len())
                                .filter(|&lu| local_deg[lu] == 3)
                                .collect();
                            frontier.sort_by(|&a, &b| {
                                new_positions[b]
                                    .distance_squared(map_centroid)
                                    .total_cmp(&new_positions[a].distance_squared(map_centroid))
                            });
                            for lu in frontier {
                                if new_stubs.len() >= 2 {
                                    break;
                                }
                                if let Some((dir, spline)) = try_place_stub_on(
                                    lu,
                                    &local_arm_dirs[lu],
                                    &new_stubs,
                                    &mut rng,
                                ) {
                                    local_deg[lu] += 1;
                                    local_arm_dirs[lu].push(dir);
                                    new_stubs.push((lu, dir, spline));
                                }
                            }
                        }

                        if new_stubs.is_empty()
                            || local_deg.iter().any(|&d| d < 3 || d > 4)
                        {
                            continue;
                        }

                        // Compute radii and signal bases for the new intersections.
                        let mut new_radii = vec![base_radius; new_positions.len()];
                        let mut new_bases = vec![Vec2::X; new_positions.len()];
                        for lu in 0..new_positions.len() {
                            let mut exit_dirs: Vec<Vec2> = Vec::new();
                            let mut min_len = f32::INFINITY;
                            if lu == 0 && bridge_in_dir.length_squared() > 0.5 {
                                exit_dirs.push(bridge_in_dir);
                                min_len = min_len.min(anchor_pos.distance(n0_pos));
                            }
                            for (ei, &(ea, eb)) in edge_pairs.iter().enumerate() {
                                if ea == lu {
                                    exit_dirs.push(desired_dirs[ei].0);
                                    min_len = min_len
                                        .min(new_positions[ea].distance(new_positions[eb]));
                                } else if eb == lu {
                                    exit_dirs.push(desired_dirs[ei].1);
                                    min_len = min_len
                                        .min(new_positions[ea].distance(new_positions[eb]));
                                }
                            }
                            for (ti, &(t_lu, existing_v, _, _, _)) in tie_edges.iter().enumerate()
                            {
                                if t_lu == lu {
                                    let pb = self.nodes[existing_v].position;
                                    let d = tie_polylines[ti]
                                        .2
                                        .get(1)
                                        .map_or(pb - new_positions[lu], |&pt| {
                                            pt - new_positions[lu]
                                        })
                                        .normalize_or_zero();
                                    if d.length_squared() > 0.5 {
                                        exit_dirs.push(d);
                                    }
                                    min_len = min_len.min(new_positions[lu].distance(pb));
                                }
                            }
                            for (sn, sdir, sp) in &new_stubs {
                                if *sn == lu {
                                    exit_dirs.push(*sdir);
                                    min_len = min_len.min(sp.length());
                                }
                            }
                            if exit_dirs.len() >= 2 {
                                let mut angles: Vec<f32> =
                                    exit_dirs.iter().map(|d| d.y.atan2(d.x)).collect();
                                angles.sort_by(|a, b| a.total_cmp(b));
                                let mut min_sep = std::f32::consts::TAU;
                                for i in 0..angles.len() {
                                    let next = if i + 1 < angles.len() {
                                        angles[i + 1]
                                    } else {
                                        angles[0] + std::f32::consts::TAU
                                    };
                                    min_sep = min_sep.min(next - angles[i]);
                                }
                                let half_tan =
                                    (0.5 * min_sep.clamp(0.45, std::f32::consts::PI)).tan();
                                let needed = (half_corridor_width / half_tan.max(0.25)) + 1.2;
                                let max_allowed = (min_len * 0.24).max(base_radius);
                                new_radii[lu] = base_radius
                                    .max(needed)
                                    .clamp(base_radius, max_allowed.min(base_radius + 4.0));

                                let mut best_dot = 1.0f32;
                                let mut best_pair = (0usize, 1usize);
                                for i in 0..exit_dirs.len() {
                                    for j in (i + 1)..exit_dirs.len() {
                                        let d = exit_dirs[i].dot(exit_dirs[j]);
                                        if d < best_dot {
                                            best_dot = d;
                                            best_pair = (i, j);
                                        }
                                    }
                                }
                                if best_dot <= -0.45 {
                                    let basis = (exit_dirs[best_pair.0] - exit_dirs[best_pair.1])
                                        .normalize_or_zero();
                                    if basis.length_squared() > 0.5 {
                                        new_bases[lu] = basis;
                                    }
                                } else {
                                    new_bases[lu] = exit_dirs[0];
                                }
                            }
                        }

                        consumed_stubs.sort_unstable();
                        consumed_stubs.dedup();
                        let shape_bonus = if shape_kind == preferred_shape { 18.0 } else { 0.0 };
                        let score = tie_bonus_score
                            + min_clear * 0.65
                            + shape_bonus
                            - angle_deg.abs() * 0.14
                            - (scale - 1.0).abs() * 10.0;

                        if best_plan.as_ref().is_none_or(|p| score > p.clearance_score) {
                            best_plan = Some(PlannedExpansion {
                                stub_idx,
                                anchor_node,
                                bridge_spline: stub.spline.clone(),
                                new_positions,
                                new_radii,
                                new_bases,
                                new_edges,
                                tie_edges,
                                consumed_stubs,
                                new_stubs,
                                clearance_score: score,
                            });
                        }
                    }
                }
            }
        }

        best_plan
    }

    /// Commits a [`PlannedExpansion`], turning consumed stubs into bidirectional roads
    /// and appending the new intersections, curvy roads, tie-in loop roads, and outward
    /// stubs while preserving all existing node and road IDs.
    pub fn apply_expansion(&mut self, plan: PlannedExpansion) -> ExpandedRegionResult {
        let lanes_per_direction = self.edges.first().map_or(1, |e| e.lanes.len());
        let lane_width = self.lane_width;
        let base_node_id = self.nodes.len();

        // 1. Remove all consumed expansion stubs in descending order so earlier indices stay valid.
        let mut to_remove = plan.consumed_stubs;
        if !to_remove.contains(&plan.stub_idx) {
            to_remove.push(plan.stub_idx);
        }
        to_remove.sort_unstable();
        to_remove.dedup();
        for &idx in to_remove.iter().rev() {
            if idx < self.expansion_stubs.len() {
                self.expansion_stubs.remove(idx);
            }
        }

        let mut new_nodes = Vec::with_capacity(plan.new_positions.len());
        for (li, &pos) in plan.new_positions.iter().enumerate() {
            let nid = base_node_id + li;
            let rule = TrafficRule::StopSign {
                min_stop_time: DEFAULT_STOP_SIGN_MIN_TIME,
            };
            let mut node = IntersectionNode::new(nid, pos, plan.new_radii[li], rule);
            node.signal_basis = plan.new_bases[li];
            self.nodes.push(node);
            new_nodes.push(nid);
        }

        // 2. Connect anchor_node <-> new_0 using the exact stub spline, preserving anchor junction geometry.
        self.add_curved_bidirectional_road(
            plan.anchor_node,
            base_node_id,
            plan.bridge_spline.p1,
            plan.bridge_spline.p2,
            lanes_per_direction,
            lane_width,
        );

        // 3. Connect the new region's internal roads.
        for (lu, lv, p1, p2) in plan.new_edges {
            self.add_curved_bidirectional_road(
                base_node_id + lu,
                base_node_id + lv,
                p1,
                p2,
                lanes_per_direction,
                lane_width,
            );
        }

        // 4. Connect tie-in loop roads back to existing intersections.
        let tie_consumed_stubs: Vec<(usize, NodeId, usize)> = plan
            .tie_edges
            .iter()
            .filter_map(|&(lu, existing_v, cs, _, _)| cs.map(|sid| (lu, existing_v, sid)))
            .collect();
        let mut tie_nodes = Vec::with_capacity(plan.tie_edges.len());
        for (lu, existing_v, _consumed_stub, p1, p2) in plan.tie_edges {
            self.add_curved_bidirectional_road(
                base_node_id + lu,
                existing_v,
                p1,
                p2,
                lanes_per_direction,
                lane_width,
            );
            tie_nodes.push(existing_v);
        }

        // 5. Append the new outward expansion stubs and re-index all stub IDs cleanly.
        for (local_n, dir, spline) in plan.new_stubs {
            self.expansion_stubs.push(ExpansionStub {
                id: 0,
                node_id: base_node_id + local_n,
                lane_count: lanes_per_direction,
                lane_width,
                direction: dir,
                spline,
            });
        }
        for node in &mut self.nodes {
            node.expansion_stubs.clear();
        }
        for (sid, stub) in self.expansion_stubs.iter_mut().enumerate() {
            stub.id = sid;
            self.nodes[stub.node_id].expansion_stubs.push(sid);
        }

        // Preserve 3-way street-specific Yield rules across replaced/re-indexed expansion stubs,
        // and fall back to StopSign if a tie road turns a 3-way Yield node into 4-way.
        let bridge_in_road = self
            .edges
            .iter()
            .find(|e| e.start_node == base_node_id && e.end_node == plan.anchor_node)
            .map(|e| e.id);
        let mut replaced_stub_roads: Vec<(usize, NodeId, RoadId)> = Vec::new();
        if let Some(rid) = bridge_in_road {
            replaced_stub_roads.push((plan.stub_idx, plan.anchor_node, rid));
        }
        for (lu, existing_v, cs) in tie_consumed_stubs {
            if let Some(rid) = self
                .edges
                .iter()
                .find(|e| e.start_node == base_node_id + lu && e.end_node == existing_v)
                .map(|e| e.id)
            {
                replaced_stub_roads.push((cs, existing_v, rid));
            }
        }
        for node in &mut self.nodes {
            if let TrafficRule::Yield { yield_arm } = node.rule {
                match yield_arm {
                    YieldArm::ExpansionStub(sid) if to_remove.contains(&sid) => {
                        if let Some(&(_, host_v, road_id)) = replaced_stub_roads
                            .iter()
                            .find(|&&(s, v, _)| s == sid && v == node.id)
                        {
                            if node.id == host_v && node.connected_road_count() == 3 {
                                node.rule = TrafficRule::Yield {
                                    yield_arm: YieldArm::IncomingRoad(road_id),
                                };
                            } else {
                                node.set_rule(TrafficRule::StopSign {
                                    min_stop_time: DEFAULT_STOP_SIGN_MIN_TIME,
                                });
                            }
                        } else {
                            node.set_rule(TrafficRule::StopSign {
                                min_stop_time: DEFAULT_STOP_SIGN_MIN_TIME,
                            });
                        }
                    }
                    YieldArm::ExpansionStub(sid) => {
                        let shifted = sid - to_remove.iter().filter(|&&r| r < sid).count();
                        node.rule = TrafficRule::Yield {
                            yield_arm: YieldArm::ExpansionStub(shifted),
                        };
                    }
                    YieldArm::IncomingRoad(_) => {
                        if node.connected_road_count() != 3 {
                            node.set_rule(TrafficRule::StopSign {
                                min_stop_time: DEFAULT_STOP_SIGN_MIN_TIME,
                            });
                        }
                    }
                }
            }
        }

        // Refresh deterministic signal_basis on any existing intersection that gained a new arm.
        for &existing_v in &tie_nodes {
            let mut exit_dirs: Vec<Vec2> = self.nodes[existing_v]
                .outgoing_roads
                .iter()
                .map(|&rid| {
                    self.edges[rid]
                        .spline
                        .sample_at_distance(0.5)
                        .tangent
                        .normalize_or_zero()
                })
                .collect();
            for &sid in &self.nodes[existing_v].expansion_stubs {
                exit_dirs.push(
                    self.expansion_stubs[sid]
                        .spline
                        .sample_at_distance(0.5)
                        .tangent
                        .normalize_or_zero(),
                );
            }
            if exit_dirs.len() >= 2 {
                let mut best_dot = 1.0f32;
                let mut best_pair = (0usize, 1usize);
                for i in 0..exit_dirs.len() {
                    for j in (i + 1)..exit_dirs.len() {
                        let d = exit_dirs[i].dot(exit_dirs[j]);
                        if d < best_dot {
                            best_dot = d;
                            best_pair = (i, j);
                        }
                    }
                }
                if best_dot <= -0.45 {
                    let basis = (exit_dirs[best_pair.0] - exit_dirs[best_pair.1])
                        .normalize_or_zero();
                    if basis.length_squared() > 0.5 {
                        self.nodes[existing_v].signal_basis = basis;
                    }
                }
            }
        }

        self.recompute_bounds();
        self.geometry_revision = self.geometry_revision.wrapping_add(1);

        ExpandedRegionResult {
            new_nodes,
            anchor_node: plan.anchor_node,
            tie_nodes,
        }
    }

    /// Adds two opposite directed [`RoadEdge`]s connecting `node_a` and `node_b` along a straight line.
    #[allow(dead_code)]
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

    /// Adds two opposite directed [`RoadEdge`]s sharing the same cubic Bézier centerline (`p1`, `p2`).
    pub fn add_curved_bidirectional_road(
        &mut self,
        node_a: NodeId,
        node_b: NodeId,
        p1: Vec2,
        p2: Vec2,
        lanes_per_direction: usize,
        lane_width: f32,
    ) {
        let pos_a = self.nodes[node_a].position;
        let pos_b = self.nodes[node_b].position;
        self.add_directed_road_with_spline(
            node_a,
            node_b,
            lanes_per_direction,
            lane_width,
            Spline1D::cubic(pos_a, p1, p2, pos_b),
        );
        self.add_directed_road_with_spline(
            node_b,
            node_a,
            lanes_per_direction,
            lane_width,
            Spline1D::cubic(pos_b, p2, p1, pos_a),
        );
    }

    /// Adds a single straight directed [`RoadEdge`] from `start_node` to `end_node`.
    #[allow(dead_code)]
    pub fn add_directed_road(
        &mut self,
        start_node: NodeId,
        end_node: NodeId,
        lane_count: usize,
        lane_width: f32,
    ) -> RoadId {
        let start_pos = self.nodes[start_node].position;
        let end_pos = self.nodes[end_node].position;
        self.add_directed_road_with_spline(
            start_node,
            end_node,
            lane_count,
            lane_width,
            Spline1D::straight(start_pos, end_pos),
        )
    }

    /// Adds a single directed [`RoadEdge`] from `start_node` to `end_node` along a custom [`Spline1D`].
    pub fn add_directed_road_with_spline(
        &mut self,
        start_node: NodeId,
        end_node: NodeId,
        lane_count: usize,
        lane_width: f32,
        spline: Spline1D,
    ) -> RoadId {
        assert!(lane_count >= 1, "Roads need at least 1 lane");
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
        self.nodes[start_node].ensure_min_base_radius(required_radius);
        self.nodes[end_node].ensure_min_base_radius(required_radius);

        let edge = RoadEdge {
            id,
            start_node,
            end_node,
            lanes,
            spline,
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

    /// True if `node_id` exists and connects exactly 3 road arms (eligible for Yield).
    #[inline]
    pub fn is_three_way_intersection(&self, node_id: NodeId) -> bool {
        self.nodes
            .get(node_id)
            .is_some_and(|n| n.connected_road_count() == 3)
    }

    /// Returns all approach arms (`IncomingRoad`s + `ExpansionStub`s) connected to `node_id`.
    pub fn node_yield_arms(&self, node_id: NodeId) -> Vec<YieldArm> {
        let Some(node) = self.nodes.get(node_id) else {
            return Vec::new();
        };
        let mut arms =
            Vec::with_capacity(node.incoming_roads.len() + node.expansion_stubs.len());
        for &rid in &node.incoming_roads {
            arms.push(YieldArm::IncomingRoad(rid));
        }
        for &sid in &node.expansion_stubs {
            arms.push(YieldArm::ExpansionStub(sid));
        }
        arms
    }

    /// Outward unit direction vector leaving `node_id` along `arm`.
    pub fn arm_outward_dir(&self, node_id: NodeId, arm: YieldArm) -> Vec2 {
        let _ = node_id;
        match arm {
            YieldArm::IncomingRoad(rid) => {
                let edge = &self.edges[rid];
                -edge
                    .spline
                    .sample_at_distance(edge.length())
                    .tangent
                    .normalize_or_zero()
            }
            YieldArm::ExpansionStub(sid) => self.expansion_stubs[sid]
                .spline
                .sample_at_distance(0.0)
                .tangent
                .normalize_or_zero(),
        }
    }

    /// Picks the default yielding arm (preferring the T-junction stem) for a 3-way intersection.
    pub fn default_yield_arm(&self, node_id: NodeId) -> Option<YieldArm> {
        if !self.is_three_way_intersection(node_id) {
            return None;
        }
        let arms = self.node_yield_arms(node_id);
        if arms.len() != 3 {
            return arms.first().copied();
        }
        let dirs = [
            self.arm_outward_dir(node_id, arms[0]),
            self.arm_outward_dir(node_id, arms[1]),
            self.arm_outward_dir(node_id, arms[2]),
        ];
        let mut best_pair = (0usize, 1usize);
        let mut best_dot = f32::INFINITY;
        for i in 0..3 {
            for j in (i + 1)..3 {
                let d = dirs[i].dot(dirs[j]);
                if d < best_dot {
                    best_dot = d;
                    best_pair = (i, j);
                }
            }
        }
        let stem_idx = 3 - best_pair.0 - best_pair.1;
        Some(arms[stem_idx])
    }

    /// Picks whichever street arm of 3-way `node_id` lies under `world_pos` (used during Yield street selection).
    pub fn pick_yield_arm_for_node(&self, node_id: NodeId, world_pos: Vec2) -> Option<YieldArm> {
        if !self.is_three_way_intersection(node_id) {
            return None;
        }
        let node = &self.nodes[node_id];
        let arms = self.node_yield_arms(node_id);
        let mut best: Option<(YieldArm, f32)> = None;

        for arm in arms {
            let (dist_sq, hit_radius) = match arm {
                YieldArm::IncomingRoad(rid) => {
                    let edge = &self.edges[rid];
                    let len = edge.length();
                    let d_start = (len * 0.45).max(len - node.radius - 44.0);
                    let d_end = (len - node.radius * 0.35).max(d_start);
                    let steps = 10usize;
                    let mut min_d_sq = f32::INFINITY;
                    let mut prev = edge.spline.sample_at_distance(d_start).position;
                    for s in 1..=steps {
                        let d = d_start + (d_end - d_start) * (s as f32 / steps as f32);
                        let cur = edge.spline.sample_at_distance(d).position;
                        min_d_sq = min_d_sq.min(point_segment_dist_sq(world_pos, prev, cur));
                        prev = cur;
                    }
                    (min_d_sq, edge.total_width() + 5.2)
                }
                YieldArm::ExpansionStub(sid) => {
                    let stub = &self.expansion_stubs[sid];
                    let d_start = (node.radius * 0.35).min(stub.length());
                    let d_end = stub.length().min(48.0).max(d_start);
                    let steps = 10usize;
                    let mut min_d_sq = f32::INFINITY;
                    let mut prev = stub.spline.sample_at_distance(d_start).position;
                    for s in 1..=steps {
                        let d = d_start + (d_end - d_start) * (s as f32 / steps as f32);
                        let cur = stub.spline.sample_at_distance(d).position;
                        min_d_sq = min_d_sq.min(point_segment_dist_sq(world_pos, prev, cur));
                        prev = cur;
                    }
                    (min_d_sq, stub.total_width() + 5.2)
                }
            };

            if dist_sq <= hit_radius * hit_radius
                && best.is_none_or(|(_, best_sq)| dist_sq < best_sq)
            {
                best = Some((arm, dist_sq));
            }
        }

        if let Some((arm, _)) = best {
            return Some(arm);
        }

        // Forgiving angular fallback right around the intersection perimeter.
        let rel = world_pos - node.position;
        let r = rel.length();
        if r >= node.radius * 0.45 && r <= node.radius + 18.0 {
            let dir = rel / r.max(1e-4);
            let mut best_dot = 0.65f32;
            let mut best_arm = None;
            for arm in self.node_yield_arms(node_id) {
                let d = dir.dot(self.arm_outward_dir(node_id, arm));
                if d > best_dot {
                    best_dot = d;
                    best_arm = Some(arm);
                }
            }
            return best_arm;
        }

        None
    }

    /// Picks a street approach directly leading into any 3-way intersection (outside node hubs).
    pub fn pick_three_way_yield_approach(&self, world_pos: Vec2) -> Option<(NodeId, YieldArm)> {
        if self.pick_intersection(world_pos).is_some() {
            return None;
        }
        let mut best: Option<(NodeId, YieldArm, f32)> = None;

        for node in &self.nodes {
            if node.connected_road_count() != 3 {
                continue;
            }
            for arm in self.node_yield_arms(node.id) {
                let (dist_sq, hit_radius) = match arm {
                    YieldArm::IncomingRoad(rid) => {
                        let edge = &self.edges[rid];
                        let len = edge.length();
                        let d_start = (len * 0.55).max(len - node.radius - 30.0);
                        let d_end = (len - node.radius * 1.05).max(d_start);
                        if d_end <= d_start + 1.0 {
                            continue;
                        }
                        let steps = 8usize;
                        let mut min_d_sq = f32::INFINITY;
                        let mut prev = edge.spline.sample_at_distance(d_start).position;
                        for s in 1..=steps {
                            let d = d_start + (d_end - d_start) * (s as f32 / steps as f32);
                            let cur = edge.spline.sample_at_distance(d).position;
                            min_d_sq = min_d_sq.min(point_segment_dist_sq(world_pos, prev, cur));
                            prev = cur;
                        }
                        (min_d_sq, edge.total_width() + 3.8)
                    }
                    YieldArm::ExpansionStub(sid) => {
                        let stub = &self.expansion_stubs[sid];
                        let d_start = (node.radius * 1.05).min(stub.length());
                        let d_end = stub.length().min(node.radius + 30.0).max(d_start);
                        if d_end <= d_start + 1.0 {
                            continue;
                        }
                        let steps = 8usize;
                        let mut min_d_sq = f32::INFINITY;
                        let mut prev = stub.spline.sample_at_distance(d_start).position;
                        for s in 1..=steps {
                            let d = d_start + (d_end - d_start) * (s as f32 / steps as f32);
                            let cur = stub.spline.sample_at_distance(d).position;
                            min_d_sq = min_d_sq.min(point_segment_dist_sq(world_pos, prev, cur));
                            prev = cur;
                        }
                        (min_d_sq, stub.total_width() + 3.8)
                    }
                };
                if dist_sq <= hit_radius * hit_radius
                    && best.is_none_or(|(_, _, best_sq)| dist_sq < best_sq)
                {
                    best = Some((node.id, arm, dist_sq));
                }
            }
        }

        best.map(|(nid, arm, _)| (nid, arm))
    }

    /// Applies non-Yield `kind` directly to `node_id` and resets its occupancy lock cleanly.
    /// Returns `None` if `node_id` is out of bounds, `kind == Yield` (use [`Self::set_yield_rule`]),
    /// or `node_id` already uses `kind`.
    pub fn set_intersection_rule(
        &mut self,
        node_id: NodeId,
        kind: TrafficRuleKind,
    ) -> Option<TrafficRule> {
        let next_rule = kind.default_rule()?;
        let node = self.nodes.get_mut(node_id)?;
        if node.rule.kind() == kind {
            return None;
        }
        node.set_rule(next_rule);
        self.geometry_revision = self.geometry_revision.wrapping_add(1);
        Some(node.rule)
    }

    /// Applies `TrafficRule::Yield { yield_arm }` to a 3-way intersection `node_id`.
    /// Returns `None` if `node_id` is not 3-way, `yield_arm` does not belong to `node_id`,
    /// or that exact Yield arm is already active.
    pub fn set_yield_rule(
        &mut self,
        node_id: NodeId,
        yield_arm: YieldArm,
    ) -> Option<TrafficRule> {
        if !self.is_three_way_intersection(node_id) {
            return None;
        }
        let node = self.nodes.get(node_id)?;
        let arm_valid = match yield_arm {
            YieldArm::IncomingRoad(rid) => node.incoming_roads.contains(&rid),
            YieldArm::ExpansionStub(sid) => node.expansion_stubs.contains(&sid),
        };
        if !arm_valid {
            return None;
        }
        if matches!(node.rule, TrafficRule::Yield { yield_arm: existing } if existing == yield_arm)
        {
            return None;
        }
        self.nodes[node_id].set_rule(TrafficRule::Yield { yield_arm });
        self.geometry_revision = self.geometry_revision.wrapping_add(1);
        Some(self.nodes[node_id].rule)
    }

    /// Cycles the traffic rule on `node_id` and resets its occupancy lock cleanly.
    /// Yield is visited only on 3-way intersections (using the T-stem arm).
    #[allow(dead_code)]
    pub fn cycle_intersection_rule(&mut self, node_id: NodeId) -> Option<TrafficRule> {
        let current_kind = self.nodes.get(node_id)?.rule.kind();
        let is_three_way = self.is_three_way_intersection(node_id);
        let next_rule = match current_kind {
            TrafficRuleKind::StopSign => TrafficRuleKind::TrafficLight.default_rule()?,
            TrafficRuleKind::TrafficLight => TrafficRuleKind::Roundabout.default_rule()?,
            TrafficRuleKind::Roundabout => {
                if is_three_way {
                    let arm = self.default_yield_arm(node_id)?;
                    TrafficRule::Yield { yield_arm: arm }
                } else {
                    TrafficRuleKind::StopSign.default_rule()?
                }
            }
            TrafficRuleKind::Yield => TrafficRuleKind::StopSign.default_rule()?,
        };
        self.nodes[node_id].set_rule(next_rule);
        self.geometry_revision = self.geometry_revision.wrapping_add(1);
        Some(self.nodes[node_id].rule)
    }

    /// World-space bounding box `(min, max)` covering the map plus outer margin.
    pub fn world_bounds(&self) -> (Vec2, Vec2) {
        (self.bounds_min, self.bounds_max)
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

    /// Computes the single deterministic shortest directed path from `start_node` to
    /// `target_node` weighted by physical road arc length (`RoadEdge::length()`),
    /// breaking exact distance ties by hop count and road ID.
    pub fn shortest_path_by_distance(
        &self,
        start_node: NodeId,
        target_node: NodeId,
    ) -> Option<Vec<RoadId>> {
        let n = self.nodes.len();
        if start_node >= n || target_node >= n {
            return None;
        }
        if start_node == target_node {
            return Some(Vec::new());
        }

        #[derive(Clone, Copy, Debug)]
        struct State {
            dist: f64,
            hops: usize,
            node: NodeId,
        }
        impl PartialEq for State {
            fn eq(&self, other: &Self) -> bool {
                self.dist.to_bits() == other.dist.to_bits()
                    && self.hops == other.hops
                    && self.node == other.node
            }
        }
        impl Eq for State {}
        impl PartialOrd for State {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for State {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                other
                    .dist
                    .total_cmp(&self.dist)
                    .then_with(|| other.hops.cmp(&self.hops))
                    .then_with(|| other.node.cmp(&self.node))
            }
        }

        let mut best_dist = vec![f64::INFINITY; n];
        let mut best_hops = vec![usize::MAX; n];
        let mut prev: Vec<Option<(NodeId, RoadId)>> = vec![None; n];
        let mut heap = std::collections::BinaryHeap::new();

        best_dist[start_node] = 0.0;
        best_hops[start_node] = 0;
        heap.push(State {
            dist: 0.0,
            hops: 0,
            node: start_node,
        });

        while let Some(State { dist, hops, node }) = heap.pop() {
            if dist > best_dist[node] || (dist == best_dist[node] && hops > best_hops[node]) {
                continue;
            }
            if node == target_node {
                break;
            }

            for &edge_id in &self.nodes[node].outgoing_roads {
                let edge = &self.edges[edge_id];
                let next = edge.end_node;
                let cand_dist = dist + edge.length() as f64;
                let cand_hops = hops + 1;
                let prev_edge = prev[next].map_or(usize::MAX, |(_, rid)| rid);

                let better = cand_dist < best_dist[next]
                    || (cand_dist == best_dist[next]
                        && (cand_hops < best_hops[next]
                            || (cand_hops == best_hops[next] && edge_id < prev_edge)));

                if better {
                    best_dist[next] = cand_dist;
                    best_hops[next] = cand_hops;
                    prev[next] = Some((node, edge_id));
                    heap.push(State {
                        dist: cand_dist,
                        hops: cand_hops,
                        node: next,
                    });
                }
            }
        }

        prev[target_node]?;
        let mut path = Vec::new();
        let mut curr = target_node;
        while curr != start_node {
            let (p_node, edge_id) = prev[curr]?;
            path.push(edge_id);
            curr = p_node;
        }
        path.reverse();
        Some(path)
    }

    /// Total physical centerline arc length (meters) across `edges`.
    pub fn path_distance(&self, edges: &[RoadId]) -> f32 {
        edges
            .iter()
            .filter_map(|&eid| self.edges.get(eid))
            .map(RoadEdge::length)
            .sum()
    }

    /// Returns true if `edges` is a valid contiguous directed walk from `start_node` to `target_node`.
    pub fn is_valid_path(&self, start_node: NodeId, target_node: NodeId, edges: &[RoadId]) -> bool {
        let n = self.nodes.len();
        if start_node >= n || target_node >= n {
            return false;
        }
        if start_node == target_node {
            return edges.is_empty();
        }
        if edges.is_empty() {
            return false;
        }

        let mut curr = start_node;
        for &eid in edges {
            let Some(edge) = self.edges.get(eid) else {
                return false;
            };
            if edge.start_node != curr {
                return false;
            }
            curr = edge.end_node;
        }
        curr == target_node
    }

    /// Returns true if `edges` is a valid simple directed path (no repeated intersection nodes)
    /// from `start_node` to `target_node`.
    pub fn is_simple_path(&self, start_node: NodeId, target_node: NodeId, edges: &[RoadId]) -> bool {
        if !self.is_valid_path(start_node, target_node, edges) {
            return false;
        }
        if edges.is_empty() {
            return true;
        }
        let mut seen = vec![false; self.nodes.len()];
        seen[start_node] = true;
        for &eid in edges {
            let next = self.edges[eid].end_node;
            if seen[next] {
                return false;
            }
            seen[next] = true;
        }
        true
    }

    /// Builds the reverse directed edge sequence along the exact same physical corridor
    /// as `forward_edges`, or returns `None` if any segment lacks an opposing edge.
    pub fn reverse_path_edges(&self, forward_edges: &[RoadId]) -> Option<Vec<RoadId>> {
        let mut rev = Vec::with_capacity(forward_edges.len());
        for &eid in forward_edges.iter().rev() {
            let edge = self.edges.get(eid)?;
            let from = edge.end_node;
            let to = edge.start_node;
            let rev_eid = self.nodes[from]
                .outgoing_roads
                .iter()
                .copied()
                .filter(|&cand| self.edges[cand].end_node == to)
                .min_by(|&a, &b| {
                    self.edges[a]
                        .length()
                        .total_cmp(&self.edges[b].length())
                        .then_with(|| a.cmp(&b))
                })?;
            rev.push(rev_eid);
        }
        Some(rev)
    }

    /// Returns true if `target_node` is reachable from `from_node` via directed edges
    /// without entering any node in `blocked_nodes`.
    pub fn can_reach_avoiding(
        &self,
        from_node: NodeId,
        target_node: NodeId,
        blocked_nodes: &[NodeId],
    ) -> bool {
        let n = self.nodes.len();
        if from_node >= n || target_node >= n {
            return false;
        }
        if from_node == target_node {
            return true;
        }
        let mut blocked = vec![false; n];
        for &b in blocked_nodes {
            if b < n {
                blocked[b] = true;
            }
        }
        if blocked[target_node] {
            return false;
        }
        let mut visited = vec![false; n];
        let mut queue = Vec::new();
        visited[from_node] = true;
        queue.push(from_node);
        let mut head = 0usize;

        while head < queue.len() {
            let curr = queue[head];
            head += 1;
            for &eid in &self.nodes[curr].outgoing_roads {
                let next = self.edges[eid].end_node;
                if next == target_node {
                    return true;
                }
                if !blocked[next] && !visited[next] {
                    visited[next] = true;
                    queue.push(next);
                }
            }
        }
        false
    }

    /// Returns outgoing road IDs from `current_node` that extend a simple path toward
    /// `target_node` without creating cycles or dead ends.
    pub fn valid_next_path_edges(
        &self,
        current_node: NodeId,
        target_node: NodeId,
        visited_nodes: &[NodeId],
    ) -> Vec<RoadId> {
        let Some(node) = self.nodes.get(current_node) else {
            return Vec::new();
        };
        if current_node == target_node {
            return Vec::new();
        }
        node.outgoing_roads
            .iter()
            .copied()
            .filter(|&eid| {
                let next = self.edges[eid].end_node;
                !visited_nodes.contains(&next)
                    && (next == target_node
                        || self.can_reach_avoiding(next, target_node, visited_nodes))
            })
            .collect()
    }
}

/// Squared Euclidean distance from point `p` to closed line segment `ab`.
#[inline]
pub(crate) fn point_segment_dist_sq(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq < 1e-6 {
        return p.distance_squared(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance_squared(a + ab * t)
}

#[inline]
fn cross2d(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

/// Returns true if closed 2D line segments `ab` and `cd` intersect.
fn segments_intersect(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool {
    let ab = b - a;
    let cd = d - c;
    let d1 = cross2d(ab, c - a);
    let d2 = cross2d(ab, d - a);
    let d3 = cross2d(cd, a - c);
    let d4 = cross2d(cd, b - c);

    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }

    let eps = 1e-4;
    (d1.abs() <= eps && on_segment(a, b, c))
        || (d2.abs() <= eps && on_segment(a, b, d))
        || (d3.abs() <= eps && on_segment(c, d, a))
        || (d4.abs() <= eps && on_segment(c, d, b))
}

#[inline]
fn on_segment(a: Vec2, b: Vec2, p: Vec2) -> bool {
    p.x >= a.x.min(b.x) - 1e-4
        && p.x <= a.x.max(b.x) + 1e-4
        && p.y >= a.y.min(b.y) - 1e-4
        && p.y <= a.y.max(b.y) + 1e-4
}

/// Squared minimum distance between closed segments `ab` and `cd`.
pub(crate) fn segment_segment_dist_sq(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> f32 {
    if segments_intersect(a, b, c, d) {
        return 0.0;
    }
    point_segment_dist_sq(a, c, d)
        .min(point_segment_dist_sq(b, c, d))
        .min(point_segment_dist_sq(c, a, b))
        .min(point_segment_dist_sq(d, a, b))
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
        assert_eq!(graph.edges.len(), 48);
        assert!(graph.edges.iter().all(|e| e.lanes.len() == 1));
        assert!((graph.nodes[0].radius - (graph.lane_width + 2.4)).abs() < 1e-4);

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
        assert!(p_east.y > p_west.y);

        let extra_id = graph.add_directed_road(0, 4, 2, graph.lane_width);
        assert_eq!(graph.edges[extra_id].lanes.len(), 2);
        assert!((graph.nodes[0].radius - (2.0 * graph.lane_width + 2.4)).abs() < 1e-4);
        assert!((graph.nodes[4].radius - (2.0 * graph.lane_width + 2.4)).abs() < 1e-4);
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
        let mut grid = RoadGraph::new_grid(4, 4, 95.0, 1);
        assert_eq!(grid.nodes.len(), 16);
        assert!(grid.nodes.iter().all(|node| matches!(
            node.rule,
            TrafficRule::StopSign { min_stop_time }
                if (min_stop_time - DEFAULT_STOP_SIGN_MIN_TIME).abs() < 1e-6
        )));

        // Every intersection on randomized organic maps must also start as an all-way stop.
        for seed_name in [
            "harbor-7",
            "cedar-42",
            "river-19",
            "canyon-99",
            "tokyo-12",
            "delta-1",
            "",
        ] {
            let organic = RoadGraph::new_organic(hash_seed(seed_name), 1);
            assert!(
                !organic.nodes.is_empty()
                    && organic.nodes.iter().all(|node| matches!(
                        node.rule,
                        TrafficRule::StopSign { min_stop_time }
                            if (min_stop_time - DEFAULT_STOP_SIGN_MIN_TIME).abs() < 1e-6
                    )),
                "Expected all intersections to start as all-way stops for seed {seed_name:?}"
            );
        }

        // Verify direct rule application updates rule, sizing, and revision without resetting matching rules.
        let mut organic = RoadGraph::new_organic(hash_seed("harbor-7"), 1);
        let base_r = organic.nodes[0].base_radius;
        let rev0 = organic.geometry_revision;
        assert!(organic.set_intersection_rule(0, TrafficRuleKind::StopSign).is_none());
        assert_eq!(organic.geometry_revision, rev0);

        let rb = organic
            .set_intersection_rule(0, TrafficRuleKind::Roundabout)
            .expect("converting stop sign to roundabout");
        assert!(matches!(rb, TrafficRule::Roundabout { .. }));
        assert!(organic.nodes[0].radius > base_r + 2.0);
        assert_ne!(organic.geometry_revision, rev0);

        let rev1 = organic.geometry_revision;
        assert!(organic.set_intersection_rule(0, TrafficRuleKind::Roundabout).is_none());
        assert_eq!(organic.geometry_revision, rev1);

        assert!(matches!(
            organic.set_intersection_rule(0, TrafficRuleKind::TrafficLight),
            Some(TrafficRule::TrafficLight(_))
        ));
        assert!((organic.nodes[0].radius - base_r).abs() < 1e-5);

        // Generic set_intersection_rule does not apply Yield without a chosen street arm.
        assert!(organic.set_intersection_rule(0, TrafficRuleKind::Yield).is_none());

        // 3-way nodes allow Yield on any of their 3 arms; 4-way nodes reject Yield.
        let three_way = organic
            .nodes
            .iter()
            .find(|n| n.connected_road_count() == 3)
            .expect("harbor-7 has 3-way nodes")
            .id;
        let four_way = organic
            .nodes
            .iter()
            .find(|n| n.connected_road_count() == 4)
            .expect("harbor-7 has 4-way nodes")
            .id;
        let arms3 = organic.node_yield_arms(three_way);
        assert_eq!(arms3.len(), 3);
        assert!(matches!(
            organic.set_yield_rule(three_way, arms3[0]),
            Some(TrafficRule::Yield { yield_arm }) if yield_arm == arms3[0]
        ));
        assert!(organic.set_yield_rule(three_way, arms3[0]).is_none());
        assert!(matches!(
            organic.set_yield_rule(three_way, arms3[1]),
            Some(TrafficRule::Yield { yield_arm }) if yield_arm == arms3[1]
        ));
        assert!(matches!(
            organic.set_intersection_rule(three_way, TrafficRuleKind::StopSign),
            Some(TrafficRule::StopSign { .. })
        ));

        let arms4 = organic.node_yield_arms(four_way);
        assert!(organic.set_yield_rule(four_way, arms4[0]).is_none());

        // Verify clicking cycle helper on a 3-way node visits StopSign -> TrafficLight -> Roundabout -> Yield -> StopSign,
        // and on a 4-way node skips Yield.
        assert!(matches!(
            grid.cycle_intersection_rule(1),
            Some(TrafficRule::TrafficLight(_))
        ));
        assert!(matches!(
            grid.cycle_intersection_rule(1),
            Some(TrafficRule::Roundabout { .. })
        ));
        assert!(matches!(
            grid.cycle_intersection_rule(1),
            Some(TrafficRule::Yield { .. })
        ));
        assert!(matches!(
            grid.cycle_intersection_rule(1),
            Some(TrafficRule::StopSign { .. })
        ));

        assert!(matches!(
            grid.cycle_intersection_rule(5),
            Some(TrafficRule::TrafficLight(_))
        ));
        assert!(matches!(
            grid.cycle_intersection_rule(5),
            Some(TrafficRule::Roundabout { .. })
        ));
        assert!(matches!(
            grid.cycle_intersection_rule(5),
            Some(TrafficRule::StopSign { .. })
        ));
    }

    #[test]
    fn organic_map_is_deterministic_curvy_connected_and_varies_by_seed() {
        let seed_a = hash_seed("harbor-7");
        let seed_b = hash_seed("canyon-99");
        assert_ne!(seed_a, seed_b);

        let g1 = RoadGraph::new_organic(seed_a, 2);
        let g1_repeat = RoadGraph::new_organic(seed_a, 2);
        let g2 = RoadGraph::new_organic(seed_b, 2);

        // Identical seeds produce identical node positions, curves, stubs, and rules.
        assert_eq!(g1.nodes.len(), g1_repeat.nodes.len());
        assert_eq!(g1.edges.len(), g1_repeat.edges.len());
        assert_eq!(g1.expansion_stubs.len(), g1_repeat.expansion_stubs.len());
        for (na, nb) in g1.nodes.iter().zip(g1_repeat.nodes.iter()) {
            assert_eq!(na.position.x.to_bits(), nb.position.x.to_bits());
            assert_eq!(na.position.y.to_bits(), nb.position.y.to_bits());
            assert_eq!(na.radius.to_bits(), nb.radius.to_bits());
            assert_eq!(na.rule.label(), nb.rule.label());
            assert_eq!(na.expansion_stubs, nb.expansion_stubs);
        }
        for (ea, eb) in g1.edges.iter().zip(g1_repeat.edges.iter()) {
            assert_eq!(ea.start_node, eb.start_node);
            assert_eq!(ea.end_node, eb.end_node);
            assert_eq!(ea.spline.p1.x.to_bits(), eb.spline.p1.x.to_bits());
            assert_eq!(ea.spline.p2.y.to_bits(), eb.spline.p2.y.to_bits());
        }

        // Different seeds produce distinct layouts.
        let differs = g1.nodes.len() != g2.nodes.len()
            || g1
                .nodes
                .iter()
                .zip(g2.nodes.iter())
                .any(|(a, b)| a.position.distance(b.position) > 1.0);
        assert!(differs, "Expected distinct seeds to yield distinct maps");

        // Validate smaller starting footprint, connectivity, 3-or-4-road intersections, stubs,
        // and curvature across 120 seeds.
        for i in 0..120u64 {
            let s = hash_seed(&format!("test-seed-{i}"));
            let g = RoadGraph::new_organic(s, 2);
            assert!(
                g.nodes.len() >= 5 && g.nodes.len() <= 9,
                "Unexpected node count {} for seed {i}",
                g.nodes.len()
            );
            assert!(g.edges.len() >= g.nodes.len() * 2);
            assert!(
                !g.expansion_stubs.is_empty(),
                "Expected off-map expansion stubs on seed {i}"
            );

            // Every intersection connects 3 or 4 roads (no 2-road bends) and has >= 2 internal roads.
            for node in &g.nodes {
                let deg = node.connected_road_count();
                assert!(
                    deg == 3 || deg == 4,
                    "Intersection {} has {} roads (expected 3 or 4) on seed {i} (internal={}, stubs={})",
                    node.id,
                    deg,
                    node.outgoing_roads.len(),
                    node.expansion_stubs.len()
                );
                assert!(
                    node.incoming_roads.len() >= 2 && node.outgoing_roads.len() >= 2,
                    "Dead-end node {} on seed {i}",
                    node.id
                );
            }

            // Expansion stubs extend cleanly away from their host node without hitting other nodes.
            for stub in &g.expansion_stubs {
                assert!(stub.length() > 75.0);
                let end_pt = stub.spline.p3;
                for (nid, other) in g.nodes.iter().enumerate() {
                    if nid != stub.node_id {
                        assert!(
                            other.position.distance(end_pt) > 35.0,
                            "Stub {} terminated too close to node {nid} on seed {i}",
                            stub.id
                        );
                    }
                }
            }

            // Reachability from node 0 via directed internal edges.
            let mut visited = vec![false; g.nodes.len()];
            let mut stack = vec![0usize];
            visited[0] = true;
            while let Some(cur) = stack.pop() {
                for &eid in &g.nodes[cur].outgoing_roads {
                    let nxt = g.edges[eid].end_node;
                    if !visited[nxt] {
                        visited[nxt] = true;
                        stack.push(nxt);
                    }
                }
            }
            assert!(visited.iter().all(|&v| v), "Disconnected graph on seed {i}");

            // Majority of roads have meaningful curvature (midpoint offset from chord).
            let curvy_count = g
                .edges
                .iter()
                .filter(|e| {
                    let mid = e.spline.sample_at_t(0.5).position;
                    let q1 = e.spline.sample_at_t(0.25).position;
                    let q3 = e.spline.sample_at_t(0.75).position;
                    let a = e.spline.p0;
                    let b = e.spline.p3;
                    let max_dev = point_segment_dist_sq(mid, a, b)
                        .max(point_segment_dist_sq(q1, a, b))
                        .max(point_segment_dist_sq(q3, a, b))
                        .sqrt();
                    max_dev > 3.5
                })
                .count();
            assert!(
                curvy_count * 5 >= g.edges.len() * 2,
                "Expected curvy roads on seed {i}, got {curvy_count}/{}",
                g.edges.len()
            );
        }
    }

    #[test]
    fn organic_region_expansion_adds_connected_nodes_without_breaking_existing_ids() {
        let mut saw_counts: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        let mut tie_loop_seeds = 0usize;

        for i in 0..80u64 {
            let s = hash_seed(&format!("expand-seed-{i}"));
            let mut g = RoadGraph::new_organic(s, 1);

            for step in 1..=2u64 {
                let orig_nodes = g.nodes.len();
                let orig_edges = g.edges.len();
                let orig_stubs = g.expansion_stubs.len();
                let orig_pos0 = g.nodes[0].position;

                let best = (0..g.expansion_stubs.len())
                    .filter_map(|si| g.try_plan_expansion_from_stub(si, &[], step))
                    .max_by(|a, b| a.clearance_score.total_cmp(&b.clearance_score))
                    .unwrap_or_else(|| {
                        panic!("at least one expansion stub should be clear (seed {i} step {step}, stubs={})", g.expansion_stubs.len())
                    });

                let expected_added_nodes = best.new_positions.len();
                let expected_consumed = best.consumed_stubs.len();
                let expected_added_stubs = best.new_stubs.len();
                if step == 1 && !best.tie_edges.is_empty() {
                    tie_loop_seeds += 1;
                }
                if step == 1 {
                    saw_counts.insert(expected_added_nodes);
                }

                let res = g.apply_expansion(best);
                assert!((3..=5).contains(&res.new_nodes.len()));
                assert_eq!(res.new_nodes.len(), expected_added_nodes);
                assert_eq!(g.nodes.len(), orig_nodes + expected_added_nodes);
                assert_eq!(g.nodes[0].position, orig_pos0);
                assert!(g.edges.len() > orig_edges);
                assert_eq!(
                    g.expansion_stubs.len(),
                    orig_stubs - expected_consumed + expected_added_stubs
                );

                for (idx, stub) in g.expansion_stubs.iter().enumerate() {
                    assert_eq!(stub.id, idx);
                    assert!(g.nodes[stub.node_id].expansion_stubs.contains(&idx));
                }
                for node in &g.nodes {
                    let deg = node.connected_road_count();
                    assert!(
                        deg == 3 || deg == 4,
                        "Expanded node {} has {} roads on seed {i} step {step}",
                        node.id,
                        deg
                    );
                    assert!(node.incoming_roads.len() >= 2 && node.outgoing_roads.len() >= 2);
                }

                let dists = g.distances_to(0);
                assert!(
                    dists.iter().all(|&d| d != u32::MAX),
                    "Expanded graph disconnected on seed {i} step {step}"
                );
            }
        }

        assert!(
            saw_counts.len() >= 2,
            "Expected varied expansion region sizes across seeds, got {saw_counts:?}"
        );
        assert!(
            tie_loop_seeds >= 50,
            "Expected majority of expansions to stitch loop ties back to existing map, got {tie_loop_seeds}/80"
        );
    }

    #[test]
    fn roundabout_node_enlarges_when_active_and_restores_base_radius_on_exit() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let node_id = 5;
        let base_r = graph.nodes[node_id].radius;
        assert!((base_r - (graph.lane_width + 2.4)).abs() < 1e-4);

        // Cycle StopSign -> TrafficLight -> Roundabout
        assert!(matches!(
            graph.cycle_intersection_rule(node_id),
            Some(TrafficRule::TrafficLight(_))
        ));
        let rule = graph.cycle_intersection_rule(node_id).unwrap();
        let inner_r = match rule {
            TrafficRule::Roundabout { inner_radius } => inner_radius,
            other => panic!("Expected Roundabout, got {other:?}"),
        };
        let roundabout_r = graph.nodes[node_id].radius;
        assert!(
            (roundabout_r - (base_r + 6.0)).abs() < 1e-4 && (roundabout_r - 12.2).abs() < 1e-4,
            "1-lane roundabout outer radius should match moderate sizing (12.2m): base={base_r}, roundabout={roundabout_r}"
        );
        assert!(
            (inner_r - 5.856).abs() < 1e-3 && roundabout_r - inner_r > 6.0,
            "1-lane roundabout inner radius should scale moderately (~5.856m) with wide ring: inner={inner_r}, outer={roundabout_r}"
        );

        // Upgrading an attached edge while in Roundabout keeps enlarged scaling.
        graph.add_directed_road(node_id, 6, 2, graph.lane_width);
        let multi_base = 2.0 * graph.lane_width + 2.4;
        assert!(
            (graph.nodes[node_id].radius - (multi_base + 6.0)).abs() < 1e-4
                && (graph.nodes[node_id].radius - 16.0).abs() < 1e-4,
            "2-lane roundabout outer radius should scale to 16.0m: got {}",
            graph.nodes[node_id].radius
        );
        match graph.nodes[node_id].rule {
            TrafficRule::Roundabout { inner_radius } => {
                assert!(
                    (inner_radius - 6.8).abs() < 1e-4,
                    "2-lane roundabout inner radius should clamp to 6.8m: got {inner_radius}"
                );
            }
            other => panic!("Expected Roundabout after upgrade, got {other:?}"),
        }

        // Cycle Roundabout -> StopSign on 4-way node 5: radius returns to the multi-lane base_radius.
        let next_rule = graph.cycle_intersection_rule(node_id).unwrap();
        assert!(matches!(next_rule, TrafficRule::StopSign { .. }));
        assert!((graph.nodes[node_id].radius - multi_base).abs() < 1e-4);
    }

    #[test]
    fn roundabout_curve_circles_counter_clockwise_around_island_with_c1_continuity() {
        let center = Vec2::ZERO;
        let outer_r = roundabout_outer_radius(6.2);
        let inner_r = roundabout_inner_radius(outer_r);
        let island_curb_r = inner_r + 0.8;
        let lane_offset = 1.9;

        // Incoming Eastbound lane on West leg: (-outer_r, +lane_offset), heading East (+1, 0)
        let start_pos = Vec2::new(-outer_r, lane_offset);
        let start_dir = Vec2::X;

        // Test all 4 exit legs: Right (South), Straight (East), Left (North), U-Turn (West)
        let exits = [
            ("Right", Vec2::new(-lane_offset, outer_r), Vec2::Y),
            ("Straight", Vec2::new(outer_r, lane_offset), Vec2::X),
            ("Left", Vec2::new(lane_offset, -outer_r), -Vec2::Y),
            ("U-Turn", Vec2::new(-outer_r, -lane_offset), -Vec2::X),
        ];

        for (label, end_pos, end_dir) in exits {
            let params = RoundaboutTurnParams {
                center,
                outer_radius: outer_r,
                inner_radius: inner_r,
                start_pos,
                start_dir,
                start_lane_index: 0,
                start_lane_count: 1,
                end_pos,
                end_dir,
                end_lane_index: 0,
                end_lane_count: 1,
            };

            let s0 = sample_roundabout_turn(params, 0.0);
            let s1 = sample_roundabout_turn(params, 1.0);
            assert!(s0.position.distance(start_pos) < 1e-3, "{label}: bad start pos");
            assert!(s0.tangent.dot(start_dir) > 0.999, "{label}: bad start dir");
            assert!(s1.position.distance(end_pos) < 1e-3, "{label}: bad end pos");
            assert!(s1.tangent.dot(end_dir) > 0.999, "{label}: bad end dir");

            // Check C1 continuity across the u = 0.5 edge handoff and across the whole curve.
            let left_mid = sample_roundabout_turn(params, 0.499);
            let right_mid = sample_roundabout_turn(params, 0.501);
            assert!(
                left_mid.position.distance(right_mid.position) < 0.25,
                "{label}: discontinuity at u=0.5"
            );
            assert!(
                left_mid.tangent.dot(right_mid.tangent) > 0.995,
                "{label}: tangent jump at u=0.5"
            );

            // Check island clearance, outer curb containment, and uniform arc-length steps.
            let total_len = roundabout_turn_length(params);
            let steps = 40;
            let expected_step = total_len / steps as f32;
            let mut prev_pos = s0.position;
            let mut min_radial = f32::INFINITY;
            let mut saw_southern_arc = false;

            for i in 1..=steps {
                let u = i as f32 / steps as f32;
                let s = sample_roundabout_turn(params, u);
                let dist_center = s.position.distance(center);
                min_radial = min_radial.min(dist_center);
                assert!(
                    dist_center > island_curb_r + 0.5,
                    "{label}: clipped center island at u={u}: r={dist_center}, curb={island_curb_r}"
                );
                assert!(
                    dist_center <= outer_r + 0.25,
                    "{label}: left outer roadway at u={u}: r={dist_center}, outer={outer_r}"
                );

                if s.position.y > 3.0 {
                    saw_southern_arc = true;
                }

                if u > 0.25 && u < 0.75 {
                    let rel = s.position - center;
                    let cross = rel.x * s.tangent.y - rel.y * s.tangent.x;
                    assert!(
                        cross < -0.5,
                        "{label}: expected counter-clockwise circulation around island at u={u}, cross={cross}"
                    );
                }

                let step_len = s.position.distance(prev_pos);
                assert!(
                    (step_len - expected_step).abs() < 0.35,
                    "{label}: non-uniform step at u={u}: got {step_len}, expected ~{expected_step}"
                );
                prev_pos = s.position;
            }

            assert!(saw_southern_arc, "{label}: did not route around southern arc");
            assert!(min_radial > island_curb_r + 0.5);
        }
    }

    #[test]
    fn organic_junctions_align_opposing_roads_cleanly() {
        let mut t_total = 0usize;
        let mut t_aligned = 0usize;
        let mut x4_total = 0usize;
        let mut x4_aligned = 0usize;
        let mut d2_total = 0usize;

        for i in 0..30u64 {
            let g = RoadGraph::new_organic(hash_seed(&format!("junction-seed-{i}")), 1);
            for node in &g.nodes {
                let mut dirs: Vec<Vec2> = node
                    .outgoing_roads
                    .iter()
                    .map(|&rid| g.edges[rid].spline.sample_at_distance(0.5).tangent)
                    .collect();
                for &sid in &node.expansion_stubs {
                    dirs.push(g.expansion_stubs[sid].spline.sample_at_distance(0.5).tangent);
                }

                if dirs.len() == 2 {
                    d2_total += 1;
                } else if dirs.len() == 3 {
                    t_total += 1;
                    let has_straight_pair = (0..3)
                        .any(|a| ((a + 1)..3).any(|b| dirs[a].dot(dirs[b]) <= -0.94));
                    if has_straight_pair {
                        t_aligned += 1;
                    }
                } else if dirs.len() == 4 {
                    x4_total += 1;
                    let mut sorted = dirs.clone();
                    sorted.sort_by(|a, b| a.y.atan2(a.x).total_cmp(&b.y.atan2(b.x)));
                    if sorted[0].dot(sorted[2]) <= -0.94 && sorted[1].dot(sorted[3]) <= -0.94 {
                        x4_aligned += 1;
                    }
                }
            }
        }

        assert_eq!(d2_total, 0, "expected zero 2-way intersections");
        assert!(t_total > 0 && t_aligned * 10 >= t_total * 8, "T-junctions aligned: {t_aligned}/{t_total}");
        assert!(x4_total > 0 && x4_aligned * 10 >= x4_total * 7, "4-way aligned: {x4_aligned}/{x4_total}");
    }

    #[test]
    fn shortest_path_by_distance_prefers_shorter_road_length_over_fewer_hops() {
        let mut graph = RoadGraph {
            nodes: Vec::new(),
            edges: Vec::new(),
            expansion_stubs: Vec::new(),
            grid_cols: 0,
            grid_rows: 0,
            block_spacing: 95.0,
            lane_width: 3.8,
            seed: 0,
            is_procedural: false,
            bounds_min: Vec2::ZERO,
            bounds_max: Vec2::ZERO,
            geometry_revision: 1,
        };
        let rule = TrafficRule::StopSign {
            min_stop_time: DEFAULT_STOP_SIGN_MIN_TIME,
        };
        graph.nodes.push(IntersectionNode::new(0, Vec2::new(0.0, 0.0), 6.0, rule));
        graph.nodes.push(IntersectionNode::new(1, Vec2::new(50.0, 0.0), 6.0, rule));
        graph.nodes.push(IntersectionNode::new(2, Vec2::new(100.0, 0.0), 6.0, rule));

        // 1-hop long curved bypass (0 -> 2): > 200m
        let long_direct = graph.add_directed_road_with_spline(
            0,
            2,
            1,
            3.8,
            Spline1D::cubic(
                Vec2::new(0.0, 0.0),
                Vec2::new(10.0, 120.0),
                Vec2::new(90.0, 120.0),
                Vec2::new(100.0, 0.0),
            ),
        );
        // 2-hop straight corridor (0 -> 1 -> 2): 50m + 50m = 100m
        graph.add_bidirectional_road(0, 1, 1, 3.8);
        graph.add_bidirectional_road(1, 2, 1, 3.8);

        let bfs_hops = graph.distances_to(2);
        assert_eq!(bfs_hops[0], 1, "hop BFS sees 1-hop bypass");

        let shortest = graph.shortest_path_by_distance(0, 2).expect("path exists");
        assert_ne!(shortest, vec![long_direct]);
        assert_eq!(shortest.len(), 2);
        assert!((graph.path_distance(&shortest) - 100.0).abs() < 0.5);
        assert!(graph.is_simple_path(0, 2, &shortest));

        // Reverse path uses exact opposing edges (2 -> 1 -> 0) even though 0 -> 2 was one-way.
        let reversed = graph.reverse_path_edges(&shortest).expect("bidirectional 2-hop corridor");
        assert!(graph.is_simple_path(2, 0, &reversed));
        assert_eq!(graph.edges[reversed[0]].start_node, 2);
        assert_eq!(graph.edges[reversed[0]].end_node, 1);
        assert_eq!(graph.edges[reversed[1]].start_node, 1);
        assert_eq!(graph.edges[reversed[1]].end_node, 0);
        assert!(graph.reverse_path_edges(&[long_direct]).is_none());
    }

    #[test]
    fn valid_next_path_edges_prevents_cycles_and_dead_ends() {
        let mut graph = RoadGraph::new_grid(2, 2, 95.0, 1);
        // Add a dead-end spur node #4 attached only to node #1.
        graph.nodes.push(IntersectionNode::new(
            4,
            Vec2::new(150.0, -95.0),
            6.2,
            TrafficRule::StopSign {
                min_stop_time: DEFAULT_STOP_SIGN_MIN_TIME,
            },
        ));
        graph.add_bidirectional_road(1, 4, 1, 3.8);

        // Starting at node 1 toward target node 3, visited=[0, 1]:
        // - Going back to 0 is blocked (cycle)
        // - Going into dead-end spur 4 is blocked (cannot reach 3 without revisiting 1)
        // - Only road 1 -> 3 should remain valid!
        let nexts = graph.valid_next_path_edges(1, 3, &[0, 1]);
        assert_eq!(nexts.len(), 1);
        assert_eq!(graph.edges[nexts[0]].end_node, 3);
    }

    #[test]
    fn yield_arm_picking_selects_each_street_on_three_way_and_rejects_four_way() {
        let g = RoadGraph::new_organic(hash_seed("harbor-7"), 1);
        let three_way = g
            .nodes
            .iter()
            .find(|n| n.connected_road_count() == 3)
            .expect("3-way node");
        let four_way = g
            .nodes
            .iter()
            .find(|n| n.connected_road_count() == 4)
            .expect("4-way node");

        assert!(g.is_three_way_intersection(three_way.id));
        assert!(!g.is_three_way_intersection(four_way.id));
        assert_eq!(g.pick_yield_arm_for_node(four_way.id, four_way.position), None);

        for arm in g.node_yield_arms(three_way.id) {
            let sample_pos = match arm {
                YieldArm::IncomingRoad(rid) => {
                    let e = &g.edges[rid];
                    e.spline
                        .sample_at_distance(e.length() - three_way.radius - 10.0)
                        .position
                }
                YieldArm::ExpansionStub(sid) => g.expansion_stubs[sid]
                    .spline
                    .sample_at_distance(three_way.radius + 10.0)
                    .position,
            };
            assert_eq!(
                g.pick_yield_arm_for_node(three_way.id, sample_pos),
                Some(arm)
            );
            assert_eq!(
                g.pick_three_way_yield_approach(sample_pos),
                Some((three_way.id, arm))
            );
        }
    }
}


