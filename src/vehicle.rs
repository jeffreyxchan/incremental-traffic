//! 1D lane-bound vehicle representation and Intelligent Driver Model (IDM-lite)
//! traffic simulation system.
//!
//! No 2D rigid-body physics or polygon collision checks are performed: all
//! spacing, braking, and intersection negotiations occur in 1D lane coordinates
//! along [`RoadGraph`] edges, keeping simulation updates deterministic and O(N log N).

use macroquad::math::Vec2;

use crate::road_graph::{
    sample_hermite_turn, ApproachClearance, LaneIndex, NodeId, RoadGraph, RoadId,
};

/// Zero-dependency deterministic SplitMix64 PRNG so simulations reproduce identically
/// on native builds and WebAssembly without extra crates.
#[derive(Clone, Debug)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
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

/// Parameters governing the Intelligent Driver Model (IDM) car-following behavior.
#[derive(Clone, Copy, Debug)]
pub struct IdmParams {
    /// Maximum free-road acceleration `a` (m/s^2).
    pub max_accel: f32,
    /// Comfortable braking deceleration `b` (m/s^2, positive).
    pub comfortable_decel: f32,
    /// Hard emergency deceleration ceiling (m/s^2, positive).
    pub max_brake: f32,
    /// Minimum bumper-to-bumper jam gap `s0` (meters).
    pub min_gap: f32,
    /// Desired safe time headway `T` (seconds).
    pub time_headway: f32,
}

impl Default for IdmParams {
    fn default() -> Self {
        Self {
            max_accel: 3.4,
            comfortable_decel: 4.5,
            max_brake: 10.5,
            min_gap: 2.5,
            time_headway: 1.05,
        }
    }
}

impl IdmParams {
    /// Computes 1D longitudinal acceleration (m/s^2) using IDM-lite.
    ///
    /// - `speed`: current vehicle speed `v` (m/s)
    /// - `desired_speed`: effective target speed `v0` (m/s)
    /// - `obstacle`: optional `(net_bumper_gap_meters, leader_speed_mps)`
    #[inline]
    pub fn compute_acceleration(
        &self,
        speed: f32,
        desired_speed: f32,
        obstacle: Option<(f32, f32)>,
    ) -> f32 {
        let v = speed.max(0.0);
        let v0 = desired_speed.max(0.5);
        let ratio = (v / v0).min(1.5);
        let ratio2 = ratio * ratio;
        let free_term = 1.0 - ratio2 * ratio2;

        let interaction_term = if let Some((gap, lead_speed)) = obstacle {
            let delta_v = v - lead_speed;
            let brake_denom = 2.0 * (self.max_accel * self.comfortable_decel).sqrt();
            let dynamic_gap = v * self.time_headway + (v * delta_v) / brake_denom;
            let desired_gap = self.min_gap + dynamic_gap.max(0.0);
            let safe_gap = gap.max(0.15);
            let ratio_s = desired_gap / safe_gap;
            ratio_s * ratio_s
        } else {
            0.0
        };

        let accel = self.max_accel * (free_term - interaction_term);
        accel.clamp(-self.max_brake, self.max_accel)
    }
}

/// Visual fleet archetype for varied vehicle lengths, speeds, and palette colors.
#[derive(Clone, Copy, Debug)]
struct FleetPreset {
    length: f32,
    width: f32,
    target_speed: f32,
    color: [f32; 4],
}

const FLEET_PRESETS: [FleetPreset; 6] = [
    // Express courier van (amber)
    FleetPreset {
        length: 5.4,
        width: 2.1,
        target_speed: 14.5,
        color: [0.96, 0.68, 0.20, 1.0],
    },
    // Urban sedan (cyan-blue)
    FleetPreset {
        length: 4.3,
        width: 1.9,
        target_speed: 16.5,
        color: [0.27, 0.68, 0.94, 1.0],
    },
    // Compact hatchback (coral)
    FleetPreset {
        length: 4.0,
        width: 1.85,
        target_speed: 17.2,
        color: [0.92, 0.36, 0.34, 1.0],
    },
    // Cold-chain delivery truck (mint/teal)
    FleetPreset {
        length: 6.8,
        width: 2.3,
        target_speed: 12.2,
        color: [0.24, 0.80, 0.66, 1.0],
    },
    // City commuter (off-white)
    FleetPreset {
        length: 4.5,
        width: 1.95,
        target_speed: 15.8,
        color: [0.90, 0.92, 0.95, 1.0],
    },
    // Freight box truck (violet-indigo)
    FleetPreset {
        length: 7.4,
        width: 2.35,
        target_speed: 11.4,
        color: [0.64, 0.50, 0.94, 1.0],
    },
];

/// A single vehicle simulated strictly in 1D road-lane coordinates.
#[derive(Clone, Debug)]
pub struct Vehicle {
    pub id: usize,
    pub road_id: RoadId,
    pub lane_index: LaneIndex,
    /// 1D longitudinal position (center of vehicle) along `road_id` in meters.
    pub distance_along_road: f32,
    /// Current forward speed in meters/second.
    pub current_speed: f32,
    /// Bumper-to-bumper vehicle length in meters.
    pub length: f32,
    /// Vehicle width in meters (for rendering).
    pub width: f32,
    /// Driver's desired free-flow speed in meters/second.
    pub target_speed: f32,
    /// Primary body color RGBA `[0..1]`.
    pub color: [f32; 4],
    /// Normalized brake-light intensity `[0..1]` for instanced shader feedback.
    pub brake_intensity: f32,
    /// Pre-selected outgoing `(road_id, lane_index)` at the end of the current road.
    pub next_route: Option<(RoadId, LaneIndex)>,
    /// Previous `(road_id, lane_index)` used for smooth C1 intersection exit curves.
    pub prev_route: Option<(RoadId, LaneIndex)>,
    /// Accumulated dwell time while halted at a stop line (seconds).
    pub stop_wait_time: f32,
    /// True once this vehicle has been granted clearance to cross the upcoming intersection.
    pub intersection_cleared: bool,
    /// Intersection node currently holding an occupancy claim for this vehicle.
    pub claimed_node: Option<NodeId>,
    /// Number of road segments traversed by this vehicle.
    pub trips_completed: u32,
}

/// 2D world pose derived from a vehicle's 1D position along the road network.
#[derive(Clone, Copy, Debug)]
pub struct VehiclePose {
    pub position: Vec2,
    /// Unit forward heading `(cos(theta), sin(theta))`.
    pub heading: Vec2,
}

/// Deterministic 1D traffic simulation manager with reusable per-lane spatial buckets.
pub struct TrafficSimulation {
    pub vehicles: Vec<Vehicle>,
    pub idm: IdmParams,
    pub tick_count: u64,
    pub total_trips_completed: u64,
    rng: DeterministicRng,
    /// Flattened `(road_id, lane_index) -> sorted list of (distance, vehicle_idx)` rebuilt each tick.
    lane_offsets: Vec<usize>,
    lane_buckets: Vec<Vec<(f32, usize)>>,
    /// Scratch buffers reused across ticks to avoid per-frame allocations.
    accelerations: Vec<f32>,
    max_safe_advances: Vec<f32>,
    stop_line_caps: Vec<Option<f32>>,
}

impl TrafficSimulation {
    pub fn new(seed: u64) -> Self {
        Self {
            vehicles: Vec::new(),
            idm: IdmParams::default(),
            tick_count: 0,
            total_trips_completed: 0,
            rng: DeterministicRng::new(seed),
            lane_offsets: Vec::new(),
            lane_buckets: Vec::new(),
            accelerations: Vec::new(),
            max_safe_advances: Vec::new(),
            stop_line_caps: Vec::new(),
        }
    }

    /// Spawns `count` active vehicles distributed cleanly across the graph's lanes
    /// with guaranteed non-overlapping bumper spacing.
    pub fn spawn_fleet(&mut self, graph: &RoadGraph, count: usize) {
        self.vehicles.clear();
        self.total_trips_completed = 0;

        // Enumerate all (road_id, lane_index) slots.
        let mut slots: Vec<(RoadId, LaneIndex)> = Vec::new();
        for edge in &graph.edges {
            for lane in &edge.lanes {
                slots.push((edge.id, lane.index));
            }
        }
        if slots.is_empty() || count == 0 {
            return;
        }

        // Deterministically shuffle slots so initial distribution is natural and balanced.
        for i in (1..slots.len()).rev() {
            let j = self.rng.next_usize(i + 1);
            slots.swap(i, j);
        }

        // Count how many vehicles will land in each lane slot so we can space them evenly.
        let mut per_slot_counts = vec![0usize; slots.len()];
        for i in 0..count {
            per_slot_counts[i % slots.len()] += 1;
        }

        let mut next_id = 0usize;
        for (slot_idx, &(road_id, lane_index)) in slots.iter().enumerate() {
            let slot_count = per_slot_counts[slot_idx];
            if slot_count == 0 {
                continue;
            }

            let edge = &graph.edges[road_id];
            let start_r = graph.nodes[edge.start_node].radius;
            let end_r = graph.nodes[edge.end_node].radius;
            let usable_start = edge.entry_clearance_distance(start_r) + 4.0;
            let usable_end = edge.stop_line_distance(end_r) - 4.0;
            let usable_span = (usable_end - usable_start).max(1.0);
            let step = usable_span / slot_count as f32;

            for k in 0..slot_count {
                let preset = FLEET_PRESETS[self.rng.next_usize(FLEET_PRESETS.len())];
                let jitter = self.rng.range_f32(-0.18, 0.18) * step;
                let dist = (usable_start + (k as f32 + 0.5) * step + jitter)
                    .clamp(usable_start, usable_end);
                let speed_jitter = self.rng.range_f32(0.92, 1.08);
                let target_speed = preset.target_speed * speed_jitter;
                let lane_limit = edge.lanes[lane_index].speed_limit;
                let initial_speed = target_speed.min(lane_limit) * self.rng.range_f32(0.45, 0.85);
                let next_route = self.choose_next_route(graph, road_id, lane_index);

                self.vehicles.push(Vehicle {
                    id: next_id,
                    road_id,
                    lane_index,
                    distance_along_road: dist,
                    current_speed: initial_speed,
                    length: preset.length,
                    width: preset.width,
                    target_speed,
                    color: preset.color,
                    brake_intensity: 0.0,
                    next_route,
                    prev_route: None,
                    stop_wait_time: 0.0,
                    intersection_cleared: false,
                    claimed_node: None,
                    trips_completed: 0,
                });
                next_id += 1;
            }
        }
    }

    /// Advances the entire traffic simulation by a fixed deterministic timestep `dt` (seconds).
    pub fn update(&mut self, graph: &mut RoadGraph, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        self.tick_count = self.tick_count.wrapping_add(1);

        // 1. Advance intersection traffic light timers and occupancy safety valves.
        graph.update_intersections(dt);

        if self.vehicles.is_empty() {
            return;
        }

        // 2. Rebuild per-(road, lane) sorted spatial index for O(1) car-ahead lookups.
        self.rebuild_lane_buckets(graph);

        let n = self.vehicles.len();
        self.accelerations.resize(n, 0.0);
        self.max_safe_advances.resize(n, f32::INFINITY);
        self.stop_line_caps.resize(n, None);

        // 3. Evaluate IDM-lite car-following & intersection stopping rules for every vehicle.
        for idx in 0..n {
            // Ensure vehicle has a chosen outgoing route for cross-intersection checks.
            if self.vehicles[idx].next_route.is_none() {
                let road_id = self.vehicles[idx].road_id;
                let lane_index = self.vehicles[idx].lane_index;
                self.vehicles[idx].next_route = self.choose_next_route(graph, road_id, lane_index);
            }

            let veh_id = self.vehicles[idx].id;
            let road_id = self.vehicles[idx].road_id;
            let lane_index = self.vehicles[idx].lane_index;
            let dist = self.vehicles[idx].distance_along_road;
            let speed = self.vehicles[idx].current_speed;
            let length = self.vehicles[idx].length;
            let target_speed = self.vehicles[idx].target_speed;
            let next_route = self.vehicles[idx].next_route;

            let edge = &graph.edges[road_id];
            let end_node_id = edge.end_node;
            let end_node_radius = graph.nodes[end_node_id].radius;
            let lane_speed_limit = edge.lanes[lane_index].speed_limit;
            let desired_speed = target_speed.min(lane_speed_limit);
            let stop_line_d = edge.stop_line_distance(end_node_radius);
            let front_bumper = dist + length * 0.5;
            let dist_to_stop = stop_line_d - front_bumper;

            // --- Obstacle A: Car immediately ahead in same lane (or rear-most car on next lane) ---
            let mut car_obstacle: Option<(f32, f32)> = None;
            let mut hard_gap_cap = f32::INFINITY;

            let bucket_idx = self.bucket_index(road_id, lane_index);
            let bucket = &self.lane_buckets[bucket_idx];
            if let Some(pos_in_bucket) = bucket.iter().position(|&(_, vi)| vi == idx) {
                if pos_in_bucket + 1 < bucket.len() {
                    let lead_idx = bucket[pos_in_bucket + 1].1;
                    let lead = &self.vehicles[lead_idx];
                    let lead_rear = lead.distance_along_road - lead.length * 0.5;
                    let gap = lead_rear - front_bumper;
                    car_obstacle = Some((gap, lead.current_speed));
                    hard_gap_cap = (gap - 0.35).max(0.0);
                } else if let Some((next_road, next_lane)) = next_route {
                    // Front car in lane: check rear-most car on chosen downstream lane.
                    let next_bucket = &self.lane_buckets[self.bucket_index(next_road, next_lane)];
                    if let Some(&(_, lead_idx)) = next_bucket.first() {
                        if lead_idx != idx {
                            let lead = &self.vehicles[lead_idx];
                            let remaining_on_edge = edge.length() - front_bumper;
                            let lead_rear = lead.distance_along_road - lead.length * 0.5;
                            let gap = remaining_on_edge + lead_rear;
                            car_obstacle = Some((gap, lead.current_speed));
                            hard_gap_cap = (gap - 0.35).max(0.0);
                        }
                    }
                }
            }

            // --- Obstacle B: Upcoming intersection stopping / yield / signal rules ---
            let mut must_hold_at_stop = false;

            if !self.vehicles[idx].intersection_cleared {
                // Only interact with the stop bar while approaching it within sensor range.
                if dist_to_stop > -0.75 && dist_to_stop < 48.0 {
                    // Track dwell time near the stop line for 4-way stop signs.
                    if dist_to_stop <= 3.0 && speed <= 0.45 {
                        self.vehicles[idx].stop_wait_time += dt;
                    } else if dist_to_stop > 4.0 {
                        self.vehicles[idx].stop_wait_time = 0.0;
                    }

                    // Check "don't block the box": downstream lane must have room for this vehicle.
                    let downstream_has_room = if let Some((next_road, next_lane)) = next_route {
                        let next_bucket =
                            &self.lane_buckets[self.bucket_index(next_road, next_lane)];
                        match next_bucket.first() {
                            Some(&(_, rear_idx)) if rear_idx != idx => {
                                let rear = &self.vehicles[rear_idx];
                                let rear_bumper = rear.distance_along_road - rear.length * 0.5;
                                let next_edge = &graph.edges[next_road];
                                let next_start_r = graph.nodes[next_edge.start_node].radius;
                                rear_bumper > next_start_r + length * 0.5 + 1.2
                            }
                            _ => true,
                        }
                    } else {
                        true
                    };

                    let approach_dir = edge.spline.sample_at_distance(stop_line_d).tangent;
                    let clearance = if downstream_has_room {
                        graph.nodes[end_node_id].evaluate_clearance(
                            approach_dir,
                            veh_id,
                            self.vehicles[idx].stop_wait_time,
                            dist_to_stop,
                        )
                    } else {
                        ApproachClearance::HoldAtStopLine
                    };

                    match clearance {
                        ApproachClearance::Proceed => {
                            // Commit and claim the intersection box once close enough to cross.
                            if dist_to_stop <= 6.5 {
                                graph.nodes[end_node_id].claim(veh_id, approach_dir);
                                self.vehicles[idx].intersection_cleared = true;
                                self.vehicles[idx].claimed_node = Some(end_node_id);
                                self.vehicles[idx].stop_wait_time = 0.0;
                            }
                        }
                        ApproachClearance::HoldAtStopLine => {
                            must_hold_at_stop = true;
                        }
                    }
                }
            }

            // Compute acceleration against car-ahead AND (if holding) virtual stopped barrier at stop line.
            let accel_car = self
                .idm
                .compute_acceleration(speed, desired_speed, car_obstacle);

            let (final_accel, stop_cap) = if must_hold_at_stop {
                // Shift the virtual obstacle slightly beyond the stop bar so IDM's
                // `min_gap` equilibrium brings the front bumper cleanly ~0.45m behind the white line.
                let stop_gap = (dist_to_stop + (self.idm.min_gap - 0.45)).max(0.05);
                let accel_stop = self
                    .idm
                    .compute_acceleration(speed, desired_speed, Some((stop_gap, 0.0)));
                let max_center_d = stop_line_d - length * 0.5 - 0.15;
                (accel_car.min(accel_stop), Some(max_center_d))
            } else {
                (accel_car, None)
            };

            self.accelerations[idx] = final_accel;
            self.max_safe_advances[idx] = hard_gap_cap;
            self.stop_line_caps[idx] = stop_cap;
        }

        // 4. Integrate 1D kinematics and perform deterministic edge-to-edge transitions.
        for idx in 0..n {
            let accel = self.accelerations[idx];
            let prev_speed = self.vehicles[idx].current_speed;
            let road_id = self.vehicles[idx].road_id;
            let lane_index = self.vehicles[idx].lane_index;
            let lane_limit = graph.edges[road_id].lanes[lane_index].speed_limit;
            let max_speed = self.vehicles[idx].target_speed.min(lane_limit) * 1.1;

            let mut next_speed = (prev_speed + accel * dt).clamp(0.0, max_speed);
            let mut advance = 0.5 * (prev_speed + next_speed) * dt;

            // Enforce hard anti-overlap safety clamp with immediate leader.
            let safe_cap = self.max_safe_advances[idx];
            if advance > safe_cap {
                advance = safe_cap;
                if safe_cap < 0.05 {
                    next_speed = 0.0;
                }
            }

            let mut new_dist = self.vehicles[idx].distance_along_road + advance;

            // Enforce stop-line barrier when holding for a red light / stop sign / yield.
            if let Some(stop_center_cap) = self.stop_line_caps[idx] {
                if self.vehicles[idx].distance_along_road <= stop_center_cap + 0.35
                    && new_dist >= stop_center_cap
                {
                    new_dist = stop_center_cap;
                    next_speed = 0.0;
                } else if (stop_center_cap - new_dist) <= 1.1 && next_speed < 0.35 && accel <= 0.05
                {
                    // Avoid endless asymptotic creep once cleanly stopped behind the stop bar.
                    next_speed = 0.0;
                }
            }

            // Smoothly update brake light intensity when decelerating or stopped in queue.
            let braking_target = if accel < -1.1 {
                ((-accel - 0.8) / 4.5).clamp(0.25, 1.0)
            } else if next_speed < 0.25 {
                0.75
            } else {
                0.0
            };
            self.vehicles[idx].brake_intensity +=
                (braking_target - self.vehicles[idx].brake_intensity) * (10.0 * dt).min(1.0);

            self.vehicles[idx].current_speed = next_speed;
            self.vehicles[idx].distance_along_road = new_dist;

            // Release intersection occupancy once vehicle has cleared the start intersection box.
            let start_node_id = graph.edges[road_id].start_node;
            let start_clearance = graph.edges[road_id]
                .entry_clearance_distance(graph.nodes[start_node_id].radius);
            if self.vehicles[idx].claimed_node == Some(start_node_id)
                && self.vehicles[idx].distance_along_road >= start_clearance
            {
                let veh_id = self.vehicles[idx].id;
                graph.nodes[start_node_id].release(veh_id);
                self.vehicles[idx].claimed_node = None;
            }

            // Transition to next directed RoadEdge when reaching the end of the current spline.
            let edge_len = graph.edges[road_id].length();
            if self.vehicles[idx].distance_along_road >= edge_len {
                let overflow = self.vehicles[idx].distance_along_road - edge_len;
                let chosen = self.vehicles[idx]
                    .next_route
                    .or_else(|| self.choose_next_route(graph, road_id, lane_index));

                if let Some((next_road, next_lane)) = chosen {
                    let prev_road = road_id;
                    let prev_lane = lane_index;
                    let next_len = graph.edges[next_road].length();

                    self.vehicles[idx].prev_route = Some((prev_road, prev_lane));
                    self.vehicles[idx].road_id = next_road;
                    self.vehicles[idx].lane_index = next_lane;
                    self.vehicles[idx].distance_along_road = overflow.clamp(0.0, next_len * 0.5);
                    self.vehicles[idx].intersection_cleared = false;
                    self.vehicles[idx].stop_wait_time = 0.0;
                    self.vehicles[idx].trips_completed =
                        self.vehicles[idx].trips_completed.saturating_add(1);
                    self.total_trips_completed = self.total_trips_completed.saturating_add(1);
                    self.vehicles[idx].next_route =
                        self.choose_next_route(graph, next_road, next_lane);
                } else {
                    self.vehicles[idx].distance_along_road = edge_len;
                    self.vehicles[idx].current_speed = 0.0;
                }
            }
        }
    }

    /// Computes a vehicle's 2D world position and unit heading from its 1D spline position,
    /// blending smoothly along a C1-continuous cubic turn arc across intersection boxes.
    pub fn vehicle_pose(&self, graph: &RoadGraph, vehicle: &Vehicle) -> VehiclePose {
        let edge = &graph.edges[vehicle.road_id];
        let start_r = graph.nodes[edge.start_node].radius;
        let end_r = graph.nodes[edge.end_node].radius;
        let edge_len = edge.length();
        let d = vehicle.distance_along_road;

        // First half of intersection transition: leaving current edge toward next_route.
        if d > edge_len - end_r {
            if let Some((next_road_id, next_lane)) = vehicle.next_route {
                let next_edge = &graph.edges[next_road_id];
                let p_start = edge.sample_lane((edge_len - end_r).max(0.0), vehicle.lane_index);
                let p_end = next_edge.sample_lane(end_r.min(next_edge.length()), next_lane);
                let u = (0.5 * (d - (edge_len - end_r)) / end_r.max(0.1)).clamp(0.0, 0.5);
                let sample = sample_hermite_turn(
                    p_start.position,
                    p_start.tangent,
                    p_end.position,
                    p_end.tangent,
                    u,
                );
                return VehiclePose {
                    position: sample.position,
                    heading: sample.tangent,
                };
            }
        }

        // Second half of intersection transition: entering current edge from prev_route.
        if d < start_r {
            if let Some((prev_road_id, prev_lane)) = vehicle.prev_route {
                let prev_edge = &graph.edges[prev_road_id];
                let p_start =
                    prev_edge.sample_lane((prev_edge.length() - start_r).max(0.0), prev_lane);
                let p_end = edge.sample_lane(start_r.min(edge_len), vehicle.lane_index);
                let u = (0.5 + 0.5 * (d / start_r.max(0.1))).clamp(0.5, 1.0);
                let sample = sample_hermite_turn(
                    p_start.position,
                    p_start.tangent,
                    p_end.position,
                    p_end.tangent,
                    u,
                );
                return VehiclePose {
                    position: sample.position,
                    heading: sample.tangent,
                };
            }
        }

        let sample = edge.sample_lane(d, vehicle.lane_index);
        VehiclePose {
            position: sample.position,
            heading: sample.tangent,
        }
    }

    /// Average fleet speed across all active vehicles (meters/second).
    pub fn average_speed(&self) -> f32 {
        if self.vehicles.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.vehicles.iter().map(|v| v.current_speed).sum();
        sum / self.vehicles.len() as f32
    }

    /// Number of vehicles currently stopped/queued (`current_speed < 0.8 m/s`).
    pub fn queued_vehicle_count(&self) -> usize {
        self.vehicles
            .iter()
            .filter(|v| v.current_speed < 0.8)
            .count()
    }

    /// Deterministically picks the next outgoing `(road_id, lane_index)` at the end of `road_id`.
    fn choose_next_route(
        &mut self,
        graph: &RoadGraph,
        road_id: RoadId,
        current_lane: LaneIndex,
    ) -> Option<(RoadId, LaneIndex)> {
        let edge = &graph.edges[road_id];
        let end_node = &graph.nodes[edge.end_node];
        if end_node.outgoing_roads.is_empty() {
            return None;
        }

        // Prefer non-U-turn exits whenever available.
        let mut non_uturn_count = 0usize;
        let mut candidates = [0usize; 8];
        for &out_id in &end_node.outgoing_roads {
            if graph.edges[out_id].end_node != edge.start_node && non_uturn_count < candidates.len()
            {
                candidates[non_uturn_count] = out_id;
                non_uturn_count += 1;
            }
        }

        let next_road = if non_uturn_count > 0 {
            candidates[self.rng.next_usize(non_uturn_count)]
        } else {
            end_node.outgoing_roads[self.rng.next_usize(end_node.outgoing_roads.len())]
        };

        let lane_count = graph.edges[next_road].lanes.len().max(1);
        // Keep current lane most of the time, occasionally shifting for balanced multi-lane usage.
        let next_lane = if lane_count > 1 && self.rng.next_f32() < 0.25 {
            self.rng.next_usize(lane_count)
        } else {
            current_lane.min(lane_count - 1)
        };

        Some((next_road, next_lane))
    }

    #[inline]
    fn bucket_index(&self, road_id: RoadId, lane_index: LaneIndex) -> usize {
        self.lane_offsets[road_id] + lane_index
    }

    fn rebuild_lane_buckets(&mut self, graph: &RoadGraph) {
        self.lane_offsets.clear();
        let mut total_lanes = 0usize;
        for edge in &graph.edges {
            self.lane_offsets.push(total_lanes);
            total_lanes += edge.lanes.len();
        }

        if self.lane_buckets.len() < total_lanes {
            self.lane_buckets.resize_with(total_lanes, Vec::new);
        }
        for bucket in &mut self.lane_buckets[..total_lanes] {
            bucket.clear();
        }

        for (idx, veh) in self.vehicles.iter().enumerate() {
            let b_idx = self.lane_offsets[veh.road_id] + veh.lane_index;
            self.lane_buckets[b_idx].push((veh.distance_along_road, idx));
        }

        for bucket in &mut self.lane_buckets[..total_lanes] {
            if bucket.len() > 1 {
                bucket.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::road_graph::{LightPhase, SignalAxis, TrafficLightState, TrafficRule};

    #[test]
    fn idm_brakes_smoothly_and_prevents_overlap_behind_stopped_leader() {
        let mut graph = RoadGraph::new_grid(2, 2, 120.0, 1);
        // Force target intersection to stay Yield so leader can sit stopped mid-road.
        graph.nodes[1].rule = TrafficRule::Yield;

        let mut sim = TrafficSimulation::new(42);
        let road_id = graph
            .edges
            .iter()
            .find(|e| e.start_node == 0 && e.end_node == 1)
            .unwrap()
            .id;

        // Stopped leader at d = 70m, fast follower at d = 30m moving at 15 m/s.
        sim.vehicles.push(Vehicle {
            id: 0,
            road_id,
            lane_index: 0,
            distance_along_road: 70.0,
            current_speed: 0.0,
            length: 5.0,
            width: 2.0,
            target_speed: 0.0, // Stationary blocker
            color: [1.0; 4],
            brake_intensity: 0.0,
            next_route: None,
            prev_route: None,
            stop_wait_time: 0.0,
            intersection_cleared: false,
            claimed_node: None,
            trips_completed: 0,
        });
        sim.vehicles.push(Vehicle {
            id: 1,
            road_id,
            lane_index: 0,
            distance_along_road: 30.0,
            current_speed: 15.0,
            length: 4.5,
            width: 2.0,
            target_speed: 16.0,
            color: [1.0; 4],
            brake_intensity: 0.0,
            next_route: None,
            prev_route: None,
            stop_wait_time: 0.0,
            intersection_cleared: false,
            claimed_node: None,
            trips_completed: 0,
        });

        let dt = 1.0 / 60.0;
        for _ in 0..360 {
            // Keep leader parked for test isolation.
            sim.vehicles[0].current_speed = 0.0;
            sim.vehicles[0].distance_along_road = 70.0;
            sim.update(&mut graph, dt);

            let follower_front = sim.vehicles[1].distance_along_road + sim.vehicles[1].length * 0.5;
            let leader_rear = sim.vehicles[0].distance_along_road - sim.vehicles[0].length * 0.5;
            assert!(
                follower_front < leader_rear,
                "Follower penetrated leader: front={follower_front}, leader_rear={leader_rear}"
            );
        }

        // Follower should have come nearly to rest behind the stopped car.
        assert!(
            sim.vehicles[1].current_speed < 0.2,
            "Follower failed to brake to a stop: speed={}",
            sim.vehicles[1].current_speed
        );
    }

    #[test]
    fn red_traffic_light_holds_vehicle_behind_stop_line() {
        let mut graph = RoadGraph::new_grid(2, 2, 100.0, 1);
        // Set node 1 to Red for East-West traffic (North-South green for 10s + 1.5s yellow + 0.5s all-red = 12s).
        graph.nodes[1].rule = TrafficRule::TrafficLight(TrafficLightState {
            active_axis: SignalAxis::NorthSouth,
            phase: LightPhase::Green,
            timer: 0.0,
            green_duration: 10.0,
            yellow_duration: 1.5,
            all_red_duration: 0.5,
        });

        let road_id = graph
            .edges
            .iter()
            .find(|e| e.start_node == 0 && e.end_node == 1)
            .unwrap()
            .id;
        let stop_line = graph.edges[road_id].stop_line_distance(graph.nodes[1].radius);

        let mut sim = TrafficSimulation::new(7);
        sim.vehicles.push(Vehicle {
            id: 0,
            road_id,
            lane_index: 0,
            distance_along_road: 35.0,
            current_speed: 14.0,
            length: 4.5,
            width: 2.0,
            target_speed: 15.0,
            color: [1.0; 4],
            brake_intensity: 0.0,
            next_route: None,
            prev_route: None,
            stop_wait_time: 0.0,
            intersection_cleared: false,
            claimed_node: None,
            trips_completed: 0,
        });

        // Phase 1: 9.0 simulated seconds (light stays red for East-West).
        let dt = 1.0 / 60.0;
        for _ in 0..540 {
            sim.update(&mut graph, dt);
        }

        let v = &sim.vehicles[0];
        assert_eq!(v.road_id, road_id, "Vehicle ran a red light!");
        let front_bumper = v.distance_along_road + v.length * 0.5;
        assert!(
            front_bumper <= stop_line + 0.05 && front_bumper >= stop_line - 2.5,
            "Vehicle stopped out of expected stop-bar zone: front={front_bumper}, stop_line={stop_line}"
        );
        assert!(
            v.current_speed < 0.15,
            "Expected vehicle to be fully stopped at red light: speed={}, front_bumper={}, stop_line={}",
            v.current_speed,
            front_bumper,
            stop_line
        );

        // Phase 2: Advance another 6.0 simulated seconds (East-West turns Green at t=12s).
        for _ in 0..360 {
            sim.update(&mut graph, dt);
        }
        assert_ne!(
            sim.vehicles[0].road_id, road_id,
            "Vehicle failed to proceed through intersection after light turned green"
        );
    }

    #[test]
    fn grid_4x4_with_100_vehicles_is_deterministic_and_overlap_free() {
        let mut graph_a = RoadGraph::new_grid(4, 4, 95.0, 2);
        let mut sim_a = TrafficSimulation::new(0x5452_4146_4649_4331);
        sim_a.spawn_fleet(&graph_a, 100);
        assert_eq!(sim_a.vehicles.len(), 100);

        let mut graph_b = RoadGraph::new_grid(4, 4, 95.0, 2);
        let mut sim_b = TrafficSimulation::new(0x5452_4146_4649_4331);
        sim_b.spawn_fleet(&graph_b, 100);

        let dt = 1.0 / 60.0;
        for _ in 0..600 {
            sim_a.update(&mut graph_a, dt);
            sim_b.update(&mut graph_b, dt);
        }

        // Verify bit-for-bit determinism across two independent runs.
        assert_eq!(sim_a.total_trips_completed, sim_b.total_trips_completed);
        for (va, vb) in sim_a.vehicles.iter().zip(sim_b.vehicles.iter()) {
            assert_eq!(va.road_id, vb.road_id);
            assert_eq!(va.lane_index, vb.lane_index);
            assert_eq!(
                va.distance_along_road.to_bits(),
                vb.distance_along_road.to_bits()
            );
            assert_eq!(va.current_speed.to_bits(), vb.current_speed.to_bits());
            assert!(va.distance_along_road.is_finite());
            assert!(va.current_speed.is_finite());
        }

        // Verify traffic is actively flowing through intersections.
        assert!(
            sim_a.total_trips_completed > 40,
            "Expected active traffic flow, got only {} trips",
            sim_a.total_trips_completed
        );

        // Verify zero same-lane vehicle overlaps after 600 ticks.
        sim_a.rebuild_lane_buckets(&graph_a);
        for bucket in &sim_a.lane_buckets {
            for pair in bucket.windows(2) {
                let rear = &sim_a.vehicles[pair[0].1];
                let front = &sim_a.vehicles[pair[1].1];
                let rear_front_bumper = rear.distance_along_road + rear.length * 0.5;
                let front_rear_bumper = front.distance_along_road - front.length * 0.5;
                assert!(
                    rear_front_bumper <= front_rear_bumper + 0.05,
                    "Overlap detected on road {} lane {}: rear_front={rear_front_bumper}, front_rear={front_rear_bumper}",
                    rear.road_id,
                    rear.lane_index
                );
            }
        }
    }
}
