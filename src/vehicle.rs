//! 1D lane-bound vehicle representation, Intelligent Driver Model (IDM-lite)
//! traffic simulation, and Source-to-Destination delivery truck logistics.
//!
//! No 2D rigid-body physics or polygon collision checks are performed: all
//! spacing, braking, and intersection negotiations occur in 1D lane coordinates
//! along [`RoadGraph`] edges, while docked trucks occupy discrete facility bays.

use macroquad::math::Vec2;

use crate::logistics::{
    BayActivity, CommodityKind, FacilityId, FacilityKind, LogisticsWorld, RouteId,
    BAY_STALL_EXIT_CLEARANCE, BAY_TIMEOUT_SECONDS,
};
pub use crate::road_graph::DeterministicRng;
use crate::road_graph::{
    roundabout_turn_length, sample_hermite_turn, sample_roundabout_turn, ApproachClearance,
    LaneIndex, NodeId, RoadGraph, RoadId, RoundaboutTurnParams, SplineSample, TrafficRule,
};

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

/// Visual fleet archetype for ambient city vehicles.
#[derive(Clone, Copy, Debug)]
struct FleetPreset {
    length: f32,
    width: f32,
    target_speed: f32,
    color: [f32; 4],
}

const AMBIENT_PRESETS: [FleetPreset; 5] = [
    FleetPreset {
        length: 4.3,
        width: 1.9,
        target_speed: 16.5,
        color: [0.30, 0.56, 0.78, 1.0],
    },
    FleetPreset {
        length: 4.0,
        width: 1.85,
        target_speed: 17.0,
        color: [0.76, 0.36, 0.36, 1.0],
    },
    FleetPreset {
        length: 4.6,
        width: 1.95,
        target_speed: 15.6,
        color: [0.68, 0.73, 0.80, 1.0],
    },
    FleetPreset {
        length: 5.2,
        width: 2.05,
        target_speed: 14.2,
        color: [0.56, 0.48, 0.78, 1.0],
    },
    FleetPreset {
        length: 4.4,
        width: 1.9,
        target_speed: 16.0,
        color: [0.32, 0.64, 0.62, 1.0],
    },
];

/// Distinct high-contrast chassis palette for active delivery trucks.
const TRUCK_COLOR: [f32; 4] = [0.95, 0.96, 0.98, 1.0];
const TRUCK_LENGTH: f32 = 7.4;
const TRUCK_WIDTH: f32 = 2.45;
const TRUCK_TARGET_SPEED: f32 = 13.8;
pub const TRUCK_MAX_LOAD: u32 = 5;

/// Round-trip state machine for a delivery truck hauling shapes between Source and Destination.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TruckPhase {
    /// Driving on the road network toward its assigned Source facility (Farm).
    HeadingToSource,
    /// Docked in a Source bay, picking up items until `cargo == max_load` or `wait_timer >= 10s`.
    LoadingAtSource {
        bay_index: usize,
        wait_timer: f32,
        transfer_accum: f32,
    },
    /// Driving on the road network toward its assigned Destination facility (Market).
    HeadingToDestination,
    /// Docked in a Destination bay:
    /// - If `arrived_empty == false`: unloads cargo and leaves immediately once `cargo == 0`.
    /// - If `arrived_empty == true`: waits `10s` before returning to the Source.
    UnloadingAtDestination {
        bay_index: usize,
        wait_timer: f32,
        transfer_accum: f32,
        arrived_empty: bool,
    },
    /// Finished bay operation; holding inside the bay until the outgoing road lane has room.
    WaitingToDispatch {
        facility_id: FacilityId,
        bay_index: usize,
        next_phase_to_dest: bool,
    },
}

/// Logistics state attached to a delivery truck vehicle.
#[derive(Clone, Copy, Debug)]
pub struct TruckState {
    pub source_id: FacilityId,
    pub dest_id: FacilityId,
    pub commodity: CommodityKind,
    pub cargo: u32,
    pub max_load: u32,
    pub phase: TruckPhase,
    pub round_trips_completed: u32,
}

impl TruckState {
    /// Returns `Some(target_facility_id)` while the truck is driving toward a facility.
    #[inline]
    pub fn driving_target_facility(&self) -> Option<FacilityId> {
        match self.phase {
            TruckPhase::HeadingToSource => Some(self.source_id),
            TruckPhase::HeadingToDestination => Some(self.dest_id),
            _ => None,
        }
    }

    /// Returns `Some((facility_id, bay_index))` if the truck is currently parked inside a bay.
    #[inline]
    pub fn docked_bay(&self) -> Option<(FacilityId, usize)> {
        match self.phase {
            TruckPhase::LoadingAtSource { bay_index, .. } => Some((self.source_id, bay_index)),
            TruckPhase::UnloadingAtDestination { bay_index, .. } => Some((self.dest_id, bay_index)),
            TruckPhase::WaitingToDispatch {
                facility_id,
                bay_index,
                ..
            } => Some((facility_id, bay_index)),
            _ => None,
        }
    }
}

/// Differentiates ambient background traffic from routed delivery trucks.
#[derive(Clone, Copy, Debug)]
pub enum VehicleRole {
    Ambient,
    DeliveryTruck(TruckState),
}

/// Active 1D movement along a facility's access driveway and interior bay apron.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FacilityDrive {
    /// Turning from `host_node` down the inbound driveway, queuing at the gate if needed,
    /// and curving into `bay_index` inside the structure.
    Entering {
        facility_id: FacilityId,
        bay_index: Option<usize>,
        dist: f32,
        from_road: RoadId,
        from_lane: LaneIndex,
    },
    /// Pulling out of a bay stall along the exit loop and outbound driveway to `host_node`,
    /// waiting for clearance before merging onto `out_route`.
    Exiting {
        facility_id: FacilityId,
        holding_bay_index: Option<usize>,
        path_bay_index: usize,
        dist: f32,
        target_fid: FacilityId,
        out_route: Option<(RoadId, LaneIndex)>,
        stop_wait_time: f32,
        intersection_cleared: bool,
    },
}

/// A single vehicle simulated strictly in 1D road-lane coordinates (or docked in a bay).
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
    /// Previous `(facility_id, bay_index)` used for smooth C1 exit curves leaving a facility driveway.
    pub prev_facility_exit: Option<(FacilityId, usize)>,
    /// Active movement along a facility driveway / courtyard when off the main road graph.
    pub facility_drive: Option<FacilityDrive>,
    /// Accumulated dwell time while halted at a stop line (seconds).
    pub stop_wait_time: f32,
    /// True once this vehicle has been granted clearance to cross the upcoming intersection.
    pub intersection_cleared: bool,
    /// Intersection node currently holding an occupancy claim for this vehicle.
    pub claimed_node: Option<NodeId>,
    /// Number of road segments traversed by this vehicle.
    pub trips_completed: u32,
    /// Ambient city traffic vs routed delivery truck.
    pub role: VehicleRole,
}

impl Vehicle {
    /// True while this vehicle is actively driving on the road network (neither docked nor inside a facility driveway).
    #[inline]
    pub fn is_on_road(&self) -> bool {
        if self.facility_drive.is_some() {
            return false;
        }
        match self.role {
            VehicleRole::Ambient => true,
            VehicleRole::DeliveryTruck(truck) => truck.docked_bay().is_none(),
        }
    }

    #[inline]
    pub fn as_truck(&self) -> Option<&TruckState> {
        match &self.role {
            VehicleRole::DeliveryTruck(t) => Some(t),
            VehicleRole::Ambient => None,
        }
    }
}

/// 2D world pose derived from a vehicle's 1D spline position or its docked bay stall.
#[derive(Clone, Copy, Debug)]
pub struct VehiclePose {
    pub position: Vec2,
    /// Unit forward heading `(cos(theta), sin(theta))`.
    pub heading: Vec2,
}

/// Live breakdown of delivery truck states for the Logistics HUD.
#[derive(Clone, Copy, Debug, Default)]
pub struct TruckSummary {
    pub total_trucks: usize,
    pub to_source: usize,
    pub loading: usize,
    pub to_dest: usize,
    pub unloading: usize,
    pub waiting_empty: usize,
    pub cargo_in_transit: u32,
    pub total_round_trips: u32,
}

/// Deterministic 1D traffic & logistics simulation manager.
pub struct TrafficSimulation {
    pub vehicles: Vec<Vehicle>,
    pub idm: IdmParams,
    pub tick_count: u64,
    pub total_trips_completed: u64,
    rng: DeterministicRng,
    /// Flattened `(road_id, lane_index) -> sorted list of (distance, vehicle_idx)` rebuilt each tick.
    lane_offsets: Vec<usize>,
    lane_buckets: Vec<Vec<(f32, usize)>>,
    /// Scratch buffers reused across ticks to avoid per-frame heap allocations.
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

    #[inline]
    pub fn rng_state(&self) -> u64 {
        self.rng.state()
    }

    /// Spawns a mixed fleet of `truck_count` Circle delivery trucks (doing Farm <-> Market
    /// round trips) and `ambient_count` city commuters distributed safely across all lanes.
    pub fn spawn_mixed_fleet(
        &mut self,
        graph: &RoadGraph,
        logistics: &mut LogisticsWorld,
        truck_count: usize,
        ambient_count: usize,
    ) {
        self.vehicles.clear();
        self.total_trips_completed = 0;

        let mut next_id = 0usize;

        // 1. Place up to 2 initial delivery trucks per route directly inside Source bays so
        //    loading starts visibly on frame 1 for every active supply chain.
        let route_count = logistics.routes.len();
        let mut docked_per_route = vec![0usize; route_count];
        let mut docked_start_trucks = 0usize;

        if route_count > 0 {
            for t_idx in 0..truck_count {
                let r_idx = t_idx % route_count;
                if docked_per_route[r_idx] >= 2 {
                    continue;
                }
                let route = &logistics.routes[r_idx];
                let source_id = route.source_id;
                let dest_id = route.dest_id;
                let commodity = route.commodity;
                if let Some(bay_idx) =
                    logistics.facilities[source_id].claim_free_bay(next_id, BayActivity::Loading)
                {
                    self.vehicles.push(Vehicle {
                        id: next_id,
                        road_id: 0,
                        lane_index: 0,
                        distance_along_road: 0.0,
                        current_speed: 0.0,
                        length: TRUCK_LENGTH,
                        width: TRUCK_WIDTH,
                        target_speed: TRUCK_TARGET_SPEED,
                        color: TRUCK_COLOR,
                        brake_intensity: 0.0,
                        next_route: None,
                        prev_route: None,
                        prev_facility_exit: None,
                        facility_drive: None,
                        stop_wait_time: 0.0,
                        intersection_cleared: false,
                        claimed_node: None,
                        trips_completed: 0,
                        role: VehicleRole::DeliveryTruck(TruckState {
                            source_id,
                            dest_id,
                            commodity,
                            cargo: 0,
                            max_load: TRUCK_MAX_LOAD,
                            phase: TruckPhase::LoadingAtSource {
                                bay_index: bay_idx,
                                wait_timer: 0.0,
                                transfer_accum: 0.0,
                            },
                            round_trips_completed: 0,
                        }),
                    });
                    docked_per_route[r_idx] += 1;
                    docked_start_trucks += 1;
                    next_id += 1;
                }
            }
        }

        // 2. Distribute remaining delivery trucks + ambient commuters cleanly across all road lanes.
        let road_trucks_remaining = truck_count.saturating_sub(docked_start_trucks);
        let total_road_vehicles = road_trucks_remaining + ambient_count;

        let mut slots: Vec<(RoadId, LaneIndex, usize)> = Vec::new();
        for edge in &graph.edges {
            let start_r = graph.nodes[edge.start_node].radius;
            let end_r = graph.nodes[edge.end_node].radius;
            let usable_start = edge.entry_clearance_distance(start_r) + 4.5;
            let usable_end = edge.stop_line_distance(end_r) - 4.5;
            let usable_span = (usable_end - usable_start).max(0.0);
            let cap = if usable_span >= 10.0 {
                (usable_span / 12.5).floor().max(1.0) as usize
            } else {
                0
            };
            if cap > 0 {
                for lane in &edge.lanes {
                    slots.push((edge.id, lane.index, cap));
                }
            }
        }
        if slots.is_empty() || total_road_vehicles == 0 {
            return;
        }

        // Deterministically shuffle lane slots.
        for i in (1..slots.len()).rev() {
            let j = self.rng.next_usize(i + 1);
            slots.swap(i, j);
        }

        let mut per_slot_counts = vec![0usize; slots.len()];
        let mut remaining = total_road_vehicles;
        let mut made_progress = true;
        while remaining > 0 && made_progress {
            made_progress = false;
            for (slot_idx, &(_, _, cap)) in slots.iter().enumerate() {
                if remaining == 0 {
                    break;
                }
                if per_slot_counts[slot_idx] < cap {
                    per_slot_counts[slot_idx] += 1;
                    remaining -= 1;
                    made_progress = true;
                }
            }
        }

        let mut trucks_spawned_on_road = 0usize;

        for (slot_idx, &(road_id, lane_index, _)) in slots.iter().enumerate() {
            let slot_count = per_slot_counts[slot_idx];
            if slot_count == 0 {
                continue;
            }

            let edge = &graph.edges[road_id];
            let start_r = graph.nodes[edge.start_node].radius;
            let end_r = graph.nodes[edge.end_node].radius;
            let usable_start = edge.entry_clearance_distance(start_r) + 4.5;
            let usable_end = edge.stop_line_distance(end_r) - 4.5;
            let usable_span = (usable_end - usable_start).max(1.0);
            let step = usable_span / slot_count as f32;

            for k in 0..slot_count {
                let jitter = self.rng.range_f32(-0.16, 0.16) * step;
                let dist = (usable_start + (k as f32 + 0.5) * step + jitter)
                    .clamp(usable_start, usable_end);
                let lane_limit = edge.lanes[lane_index].speed_limit;

                if trucks_spawned_on_road < road_trucks_remaining && route_count > 0 {
                    let route = &logistics.routes[trucks_spawned_on_road % route_count];
                    let source_id = route.source_id;
                    let dest_id = route.dest_id;
                    let commodity = route.commodity;

                    // Alternate initial road trucks between heading to Destination (with cargo)
                    // and heading back to Source (empty) for immediate visual activity.
                    let heading_to_dest = (trucks_spawned_on_road / route_count) % 2 == 0;
                    let phase = if heading_to_dest {
                        TruckPhase::HeadingToDestination
                    } else {
                        TruckPhase::HeadingToSource
                    };
                    let initial_cargo = if heading_to_dest {
                        2 + (trucks_spawned_on_road as u32 % (TRUCK_MAX_LOAD - 1))
                    } else {
                        0
                    };
                    let target_fid = if heading_to_dest { dest_id } else { source_id };
                    let target_speed = TRUCK_TARGET_SPEED * self.rng.range_f32(0.95, 1.05);
                    let initial_speed =
                        target_speed.min(lane_limit) * self.rng.range_f32(0.45, 0.8);
                    let next_route =
                        self.choose_truck_route(graph, logistics, road_id, lane_index, target_fid);

                    self.vehicles.push(Vehicle {
                        id: next_id,
                        road_id,
                        lane_index,
                        distance_along_road: dist,
                        current_speed: initial_speed,
                        length: TRUCK_LENGTH,
                        width: TRUCK_WIDTH,
                        target_speed,
                        color: TRUCK_COLOR,
                        brake_intensity: 0.0,
                        next_route,
                        prev_route: None,
                        prev_facility_exit: None,
                        facility_drive: None,
                        stop_wait_time: 0.0,
                        intersection_cleared: false,
                        claimed_node: None,
                        trips_completed: 0,
                        role: VehicleRole::DeliveryTruck(TruckState {
                            source_id,
                            dest_id,
                            commodity,
                            cargo: initial_cargo,
                            max_load: TRUCK_MAX_LOAD,
                            phase,
                            round_trips_completed: 0,
                        }),
                    });
                    trucks_spawned_on_road += 1;
                } else {
                    let preset = AMBIENT_PRESETS[self.rng.next_usize(AMBIENT_PRESETS.len())];
                    let target_speed = preset.target_speed * self.rng.range_f32(0.92, 1.08);
                    let initial_speed =
                        target_speed.min(lane_limit) * self.rng.range_f32(0.45, 0.85);
                    let next_route = self.choose_ambient_route(graph, road_id, lane_index);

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
                        prev_facility_exit: None,
                        facility_drive: None,
                        stop_wait_time: 0.0,
                        intersection_cleared: false,
                        claimed_node: None,
                        trips_completed: 0,
                        role: VehicleRole::Ambient,
                    });
                }
                next_id += 1;
            }
        }
    }

    /// Advances the entire traffic & logistics simulation by a fixed deterministic timestep `dt`.
    pub fn update(&mut self, graph: &mut RoadGraph, logistics: &mut LogisticsWorld, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        self.tick_count = self.tick_count.wrapping_add(1);

        // 1. Advance intersection traffic lights and facility production.
        graph.update_intersections(dt);
        logistics.update(graph, dt);

        if self.vehicles.is_empty() {
            return;
        }

        // 2. Rebuild per-(road, lane) sorted spatial index for active on-road vehicles.
        self.rebuild_lane_buckets(graph);

        // 3. Process docked trucks (Source loading/10s timeout, Destination unloading/10s empty wait,
        //    and starting bay exit onto the facility exit loop).
        self.update_docked_trucks(graph, logistics, dt);

        // 4. Advance trucks driving inside facility driveways, courtyards, and parking into bays.
        let merged_onto_road = self.update_facility_drives(graph, logistics, dt);

        // Ensure buckets remain sorted if any trucks just exited facility driveways onto roads.
        if merged_onto_road {
            for bucket in &mut self.lane_buckets {
                if bucket.len() > 1 {
                    bucket.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                }
            }
        }

        let n = self.vehicles.len();
        self.accelerations.resize(n, 0.0);
        self.max_safe_advances.resize(n, f32::INFINITY);
        self.stop_line_caps.resize(n, None);

        // 5. Evaluate IDM-lite car-following, intersection stopping rules, and facility entry.
        for idx in 0..n {
            if !self.vehicles[idx].is_on_road() {
                self.accelerations[idx] = 0.0;
                self.max_safe_advances[idx] = 0.0;
                self.stop_line_caps[idx] = None;
                continue;
            }

            let road_id = self.vehicles[idx].road_id;
            let lane_index = self.vehicles[idx].lane_index;
            let target_facility = self.vehicles[idx]
                .as_truck()
                .and_then(TruckState::driving_target_facility);

            // Ensure vehicle has an upcoming route decision (unless entering target facility at end_node).
            let end_node_id = graph.edges[road_id].end_node;
            let arriving_at_target_facility = target_facility
                .filter(|&fid| logistics.facilities[fid].host_node == end_node_id);

            if arriving_at_target_facility.is_none() && self.vehicles[idx].next_route.is_none() {
                self.vehicles[idx].next_route = match target_facility {
                    Some(fid) => {
                        self.choose_truck_route(graph, logistics, road_id, lane_index, fid)
                    }
                    None => self.choose_ambient_route(graph, road_id, lane_index),
                };
            }

            let veh_id = self.vehicles[idx].id;
            let dist = self.vehicles[idx].distance_along_road;
            let speed = self.vehicles[idx].current_speed;
            let length = self.vehicles[idx].length;
            let target_speed = self.vehicles[idx].target_speed;
            let next_route = self.vehicles[idx].next_route;

            let edge = &graph.edges[road_id];
            let start_node_id = edge.start_node;
            let start_node_radius = graph.nodes[start_node_id].radius;
            let end_node_radius = graph.nodes[end_node_id].radius;
            let lane_speed_limit = edge.lanes[lane_index].speed_limit;
            let base_desired_speed = target_speed.min(lane_speed_limit);
            let mut desired_speed = base_desired_speed;

            const ROUNDABOUT_SPEED_2D: f32 = 10.5;
            const ROUNDABOUT_APPROACH_DECEL_DIST: f32 = 20.0;

            if dist < start_node_radius {
                let rb_params = if let Some((prev_road, prev_lane)) = self.vehicles[idx].prev_route {
                    Self::roundabout_params_for_transition(
                        graph, prev_road, prev_lane, road_id, lane_index,
                    )
                } else if let Some((fid, _)) = self.vehicles[idx].prev_facility_exit {
                    Self::roundabout_params_for_facility_exit(
                        graph, logistics, fid, road_id, lane_index,
                    )
                } else {
                    None
                };
                if let Some(params) = rb_params {
                    let path_len = roundabout_turn_length(params);
                    let span_1d = 2.0 * start_node_radius;
                    let v_1d = (ROUNDABOUT_SPEED_2D * span_1d / path_len)
                        .clamp(3.2, base_desired_speed);
                    desired_speed = desired_speed.min(v_1d);
                }
            }

            let entry_d = (edge.length() - end_node_radius).max(0.0);
            if dist > entry_d - ROUNDABOUT_APPROACH_DECEL_DIST {
                let rb_params = if let Some((next_road, next_lane)) = next_route {
                    Self::roundabout_params_for_transition(
                        graph, road_id, lane_index, next_road, next_lane,
                    )
                } else if let Some(fid) = arriving_at_target_facility {
                    Self::roundabout_params_for_facility_entry(
                        graph, logistics, road_id, lane_index, fid,
                    )
                } else {
                    None
                };
                if let Some(params) = rb_params {
                    let path_len = roundabout_turn_length(params);
                    let span_1d = 2.0 * end_node_radius;
                    let v_1d = (ROUNDABOUT_SPEED_2D * span_1d / path_len)
                        .clamp(3.2, base_desired_speed);
                    let blend = ((dist - (entry_d - ROUNDABOUT_APPROACH_DECEL_DIST))
                        / ROUNDABOUT_APPROACH_DECEL_DIST)
                        .clamp(0.0, 1.0);
                    let ramped = base_desired_speed + (v_1d - base_desired_speed) * blend;
                    desired_speed = desired_speed.min(ramped);
                }
            }

            let stop_line_d = edge.stop_line_distance(end_node_radius);
            let front_bumper = dist + length * 0.5;
            let dist_to_stop = stop_line_d - front_bumper;

            // --- Obstacle A: Car immediately ahead in same lane (or rear-most car on next lane / driveway) ---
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
                } else if let Some(fid) = arriving_at_target_facility {
                    if let Some((lead_rear, lead_speed)) = self.earliest_entering_rear(fid) {
                        let remaining_on_edge = edge.length() - front_bumper;
                        let gap = remaining_on_edge + lead_rear;
                        car_obstacle = Some((gap, lead_speed));
                        hard_gap_cap = (gap - 0.35).max(0.0);
                    }
                } else if let Some((next_road, next_lane)) = next_route {
                    let next_bucket =
                        &self.lane_buckets[self.bucket_index(next_road, next_lane)];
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

            // --- Obstacle B: Upcoming intersection stopping / yield / signal / downstream clearance ---
            let mut must_hold_at_stop = false;

            if !self.vehicles[idx].intersection_cleared {
                if dist_to_stop > -0.75 && dist_to_stop < 48.0 {
                    if dist_to_stop <= 3.0 && speed <= 0.45 {
                        self.vehicles[idx].stop_wait_time += dt;
                    } else if dist_to_stop > 4.0 {
                        self.vehicles[idx].stop_wait_time = 0.0;
                    }

                    // Check "don't block the box": downstream road lane (or facility driveway) must have room.
                    let downstream_has_room = if let Some(fid) = arriving_at_target_facility {
                        self.earliest_entering_rear(fid)
                            .is_none_or(|(rear_d, _)| rear_d > end_node_radius + length * 0.5 + 1.4)
                    } else if let Some((next_road, next_lane)) = next_route {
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

            let accel_car = self
                .idm
                .compute_acceleration(speed, desired_speed, car_obstacle);

            let (final_accel, stop_cap) = if must_hold_at_stop {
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

        // 6. Integrate 1D kinematics and perform deterministic edge-to-edge or edge-to-facility transitions.
        for idx in 0..n {
            if !self.vehicles[idx].is_on_road() {
                continue;
            }

            let accel = self.accelerations[idx];
            let prev_speed = self.vehicles[idx].current_speed;
            let road_id = self.vehicles[idx].road_id;
            let lane_index = self.vehicles[idx].lane_index;
            let lane_limit = graph.edges[road_id].lanes[lane_index].speed_limit;
            let max_speed = self.vehicles[idx].target_speed.min(lane_limit) * 1.1;

            let mut next_speed = (prev_speed + accel * dt).clamp(0.0, max_speed);
            let mut advance = 0.5 * (prev_speed + next_speed) * dt;

            let safe_cap = self.max_safe_advances[idx];
            if advance > safe_cap {
                advance = safe_cap;
                if safe_cap < 0.05 {
                    next_speed = 0.0;
                }
            }

            let mut new_dist = self.vehicles[idx].distance_along_road + advance;

            if let Some(stop_center_cap) = self.stop_line_caps[idx] {
                if self.vehicles[idx].distance_along_road <= stop_center_cap + 0.35
                    && new_dist >= stop_center_cap
                {
                    new_dist = stop_center_cap;
                    next_speed = 0.0;
                } else if (stop_center_cap - new_dist) <= 1.1 && next_speed < 0.35 && accel <= 0.05
                {
                    next_speed = 0.0;
                }
            }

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

            // Release intersection occupancy once vehicle clears the start intersection box.
            let start_node_id = graph.edges[road_id].start_node;
            let start_clearance = graph.edges[road_id]
                .entry_clearance_distance(graph.nodes[start_node_id].radius);
            if self.vehicles[idx].distance_along_road >= start_clearance {
                self.vehicles[idx].prev_facility_exit = None;
                if self.vehicles[idx].claimed_node == Some(start_node_id) {
                    let veh_id = self.vehicles[idx].id;
                    graph.nodes[start_node_id].release(veh_id);
                    self.vehicles[idx].claimed_node = None;
                }
            }

            // Transition to next RoadEdge or into the target facility's inbound driveway at `edge_len`.
            let edge_len = graph.edges[road_id].length();
            if self.vehicles[idx].distance_along_road >= edge_len {
                let overflow = self.vehicles[idx].distance_along_road - edge_len;
                let target_facility = self.vehicles[idx]
                    .as_truck()
                    .and_then(TruckState::driving_target_facility);
                let end_node_id = graph.edges[road_id].end_node;
                let arriving_fid = target_facility
                    .filter(|&fid| logistics.facilities[fid].host_node == end_node_id);

                if let Some(fid) = arriving_fid {
                    let host_r = graph.nodes[end_node_id].radius;
                    self.vehicles[idx].prev_route = None;
                    self.vehicles[idx].prev_facility_exit = None;
                    self.vehicles[idx].next_route = None;
                    self.vehicles[idx].intersection_cleared = false;
                    self.vehicles[idx].stop_wait_time = 0.0;
                    self.vehicles[idx].trips_completed =
                        self.vehicles[idx].trips_completed.saturating_add(1);
                    self.total_trips_completed = self.total_trips_completed.saturating_add(1);
                    self.vehicles[idx].facility_drive = Some(FacilityDrive::Entering {
                        facility_id: fid,
                        bay_index: None,
                        dist: overflow.clamp(0.0, host_r * 0.5),
                        from_road: road_id,
                        from_lane: lane_index,
                    });
                    continue;
                }

                let chosen = self.vehicles[idx].next_route.or_else(|| match target_facility {
                    Some(fid) => {
                        self.choose_truck_route(graph, logistics, road_id, lane_index, fid)
                    }
                    None => self.choose_ambient_route(graph, road_id, lane_index),
                });

                if let Some((next_road, next_lane)) = chosen {
                    let prev_road = road_id;
                    let prev_lane = lane_index;
                    let next_len = graph.edges[next_road].length();

                    self.vehicles[idx].prev_route = Some((prev_road, prev_lane));
                    self.vehicles[idx].prev_facility_exit = None;
                    self.vehicles[idx].road_id = next_road;
                    self.vehicles[idx].lane_index = next_lane;
                    self.vehicles[idx].distance_along_road = overflow.clamp(0.0, next_len * 0.5);
                    self.vehicles[idx].intersection_cleared = false;
                    self.vehicles[idx].stop_wait_time = 0.0;
                    self.vehicles[idx].trips_completed =
                        self.vehicles[idx].trips_completed.saturating_add(1);
                    self.total_trips_completed = self.total_trips_completed.saturating_add(1);

                    let next_end_node = graph.edges[next_road].end_node;
                    let arriving_next = target_facility
                        .is_some_and(|fid| logistics.facilities[fid].host_node == next_end_node);

                    self.vehicles[idx].next_route = if arriving_next {
                        None
                    } else {
                        match target_facility {
                            Some(fid) => self.choose_truck_route(
                                graph, logistics, next_road, next_lane, fid,
                            ),
                            None => self.choose_ambient_route(graph, next_road, next_lane),
                        }
                    };
                } else {
                    self.vehicles[idx].distance_along_road = edge_len;
                    self.vehicles[idx].current_speed = 0.0;
                }
            }
        }
    }

    /// Returns `(rear_dist, speed)` of the earliest truck currently on `facility_id`'s inbound driveway.
    fn earliest_entering_rear(&self, facility_id: FacilityId) -> Option<(f32, f32)> {
        let mut best: Option<(f32, f32, f32)> = None;
        for v in &self.vehicles {
            if let Some(FacilityDrive::Entering {
                facility_id: fid,
                dist,
                ..
            }) = v.facility_drive
            {
                if fid == facility_id && best.is_none_or(|(bd, _, _)| dist < bd) {
                    let rear = dist - v.length * 0.5;
                    best = Some((dist, rear, v.current_speed));
                }
            }
        }
        best.map(|(_, rear, spd)| (rear, spd))
    }

    /// Updates all delivery trucks currently docked in Source or Destination bays.
    fn update_docked_trucks(
        &mut self,
        graph: &RoadGraph,
        logistics: &mut LogisticsWorld,
        dt: f32,
    ) {
        let n = self.vehicles.len();
        for idx in 0..n {
            let veh_len = self.vehicles[idx].length;

            let VehicleRole::DeliveryTruck(mut truck) = self.vehicles[idx].role else {
                continue;
            };

            match truck.phase {
                TruckPhase::LoadingAtSource {
                    bay_index,
                    mut wait_timer,
                    mut transfer_accum,
                } => {
                    wait_timer += dt;
                    let source = &mut logistics.facilities[truck.source_id];

                    // Pick up items from Source inventory up to `max_load`.
                    if truck.cargo < truck.max_load && source.inventory > 0 {
                        transfer_accum += source.transfer_rate * dt;
                        while transfer_accum >= 1.0 && truck.cargo < truck.max_load {
                            if source.take_one_item() {
                                transfer_accum -= 1.0;
                                truck.cargo += 1;
                            } else {
                                break;
                            }
                        }
                    } else {
                        transfer_accum = 0.0;
                    }

                    // Update bay status bar with 10-second timeout progress.
                    if let Some(bay) = source.bays.get_mut(bay_index) {
                        bay.activity = BayActivity::Loading;
                        bay.progress = (wait_timer / BAY_TIMEOUT_SECONDS).clamp(0.0, 1.0);
                    }

                    // Dispatch as soon as truck hits max load OR 10s timeout elapses.
                    if truck.cargo >= truck.max_load || wait_timer >= BAY_TIMEOUT_SECONDS {
                        if let Some(bay) = source.bays.get_mut(bay_index) {
                            bay.activity = BayActivity::ReadyToExit;
                            bay.progress = 1.0;
                        }
                        truck.phase = TruckPhase::WaitingToDispatch {
                            facility_id: truck.source_id,
                            bay_index,
                            next_phase_to_dest: true,
                        };
                    } else {
                        truck.phase = TruckPhase::LoadingAtSource {
                            bay_index,
                            wait_timer,
                            transfer_accum,
                        };
                    }
                }

                TruckPhase::UnloadingAtDestination {
                    bay_index,
                    mut wait_timer,
                    mut transfer_accum,
                    arrived_empty,
                } => {
                    let dest = &mut logistics.facilities[truck.dest_id];

                    if arrived_empty {
                        // Arrived with no load: wait 10s before returning to source.
                        wait_timer += dt;
                        if let Some(bay) = dest.bays.get_mut(bay_index) {
                            bay.activity = BayActivity::WaitingEmpty;
                            bay.progress = (wait_timer / BAY_TIMEOUT_SECONDS).clamp(0.0, 1.0);
                        }

                        if wait_timer >= BAY_TIMEOUT_SECONDS {
                            truck.round_trips_completed =
                                truck.round_trips_completed.saturating_add(1);
                            if let Some(bay) = dest.bays.get_mut(bay_index) {
                                bay.activity = BayActivity::ReadyToExit;
                                bay.progress = 1.0;
                            }
                            truck.phase = TruckPhase::WaitingToDispatch {
                                facility_id: truck.dest_id,
                                bay_index,
                                next_phase_to_dest: false,
                            };
                        } else {
                            truck.phase = TruckPhase::UnloadingAtDestination {
                                bay_index,
                                wait_timer,
                                transfer_accum,
                                arrived_empty: true,
                            };
                        }
                    } else {
                        // Arrived with cargo matching the destination's demanded shape:
                        // unload and depart immediately upon finishing.
                        let mut delivered_this_tick = 0u32;
                        if truck.cargo > 0 && dest.commodity == truck.commodity {
                            transfer_accum += dest.transfer_rate * dt;
                            while transfer_accum >= 1.0 && truck.cargo > 0 {
                                transfer_accum -= 1.0;
                                truck.cargo -= 1;
                                delivered_this_tick += 1;
                            }
                        }

                        if let Some(bay) = dest.bays.get_mut(bay_index) {
                            bay.activity = BayActivity::Unloading;
                            bay.progress =
                                1.0 - (truck.cargo as f32 / truck.max_load.max(1) as f32);
                        }

                        if truck.cargo == 0 {
                            truck.round_trips_completed =
                                truck.round_trips_completed.saturating_add(1);
                            if let Some(bay) = dest.bays.get_mut(bay_index) {
                                bay.activity = BayActivity::ReadyToExit;
                                bay.progress = 1.0;
                            }
                            truck.phase = TruckPhase::WaitingToDispatch {
                                facility_id: truck.dest_id,
                                bay_index,
                                next_phase_to_dest: false,
                            };
                        } else {
                            truck.phase = TruckPhase::UnloadingAtDestination {
                                bay_index,
                                wait_timer,
                                transfer_accum,
                                arrived_empty: false,
                            };
                        }

                        for _ in 0..delivered_this_tick {
                            logistics.deliver_item_to(truck.dest_id);
                        }
                    }
                }

                TruckPhase::WaitingToDispatch { .. } => {}

                TruckPhase::HeadingToSource | TruckPhase::HeadingToDestination => {}
            }

            if let TruckPhase::WaitingToDispatch {
                facility_id,
                bay_index,
                next_phase_to_dest,
            } = truck.phase
            {
                let fac = &logistics.facilities[facility_id];
                let bay_exit_total = fac.outbound_total_length(bay_index);
                let exit_start_clear = self.vehicles.iter().enumerate().all(|(vi, other)| {
                    if vi == idx {
                        return true;
                    }
                    if let Some(FacilityDrive::Exiting {
                        facility_id: other_fid,
                        path_bay_index: other_bay,
                        dist: other_dist,
                        ..
                    }) = other.facility_drive
                    {
                        if other_fid == facility_id {
                            let other_rem =
                                logistics.facilities[other_fid].outbound_total_length(other_bay)
                                    - other_dist;
                            if (other_rem - bay_exit_total).abs() < veh_len + 3.0 {
                                return false;
                            }
                            if other_dist < 11.0 && other_bay >= bay_index {
                                return false;
                            }
                        }
                    }
                    true
                });

                if exit_start_clear {
                    let host_node = logistics.facilities[facility_id].host_node;
                    let target_fid = if next_phase_to_dest {
                        truck.dest_id
                    } else {
                        truck.source_id
                    };
                    let out_route =
                        self.choose_truck_route_from_node(graph, logistics, host_node, target_fid);

                    truck.phase = if next_phase_to_dest {
                        TruckPhase::HeadingToDestination
                    } else {
                        TruckPhase::HeadingToSource
                    };

                    self.vehicles[idx].current_speed = 1.5;
                    self.vehicles[idx].brake_intensity = 0.0;
                    self.vehicles[idx].prev_route = None;
                    self.vehicles[idx].prev_facility_exit = None;
                    self.vehicles[idx].next_route = None;
                    self.vehicles[idx].intersection_cleared = false;
                    self.vehicles[idx].claimed_node = None;
                    self.vehicles[idx].stop_wait_time = 0.0;
                    self.vehicles[idx].facility_drive = Some(FacilityDrive::Exiting {
                        facility_id,
                        holding_bay_index: Some(bay_index),
                        path_bay_index: bay_index,
                        dist: 0.0,
                        target_fid,
                        out_route,
                        stop_wait_time: 0.0,
                        intersection_cleared: false,
                    });
                }
            }

            self.vehicles[idx].role = VehicleRole::DeliveryTruck(truck);
        }
    }

    /// Advances trucks driving through facility driveways, courtyards, and bay maneuvers.
    /// Returns `true` if any exiting truck merged onto a road edge this tick.
    fn update_facility_drives(
        &mut self,
        graph: &mut RoadGraph,
        logistics: &mut LogisticsWorld,
        dt: f32,
    ) -> bool {
        let mut merged_onto_road = false;
        let n = self.vehicles.len();

        // Process Entering trucks in descending `dist` order so the front-most unassigned
        // truck claims any newly opened bay first.
        let mut entering_indices: Vec<(f32, usize)> = self
            .vehicles
            .iter()
            .enumerate()
            .filter_map(|(idx, v)| match v.facility_drive {
                Some(FacilityDrive::Entering { dist, .. }) => Some((dist, idx)),
                _ => None,
            })
            .collect();
        entering_indices.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

        for (_, idx) in entering_indices {
            let Some(FacilityDrive::Entering {
                facility_id,
                mut bay_index,
                dist,
                from_road,
                from_lane,
            }) = self.vehicles[idx].facility_drive
            else {
                continue;
            };

            let veh_id = self.vehicles[idx].id;
            let speed = self.vehicles[idx].current_speed;
            let length = self.vehicles[idx].length;
            let target_speed = self.vehicles[idx].target_speed;

            let host_node = logistics.facilities[facility_id].host_node;
            let host_r = graph.nodes[host_node].radius;
            let dw_len = logistics.facilities[facility_id].driveway_length();
            let gate_stop_d = (dw_len - 1.2).max(host_r + length * 0.5 + 1.0);

            // Claim a free bay for the front-most unassigned truck approaching the structure gate.
            if bay_index.is_none() && dist >= host_r.min(gate_stop_d * 0.5) {
                let is_front_unassigned = self.vehicles.iter().enumerate().all(|(vi, other)| {
                    if vi == idx {
                        return true;
                    }
                    !matches!(
                        other.facility_drive,
                        Some(FacilityDrive::Entering {
                            facility_id: other_fid,
                            bay_index: None,
                            dist: other_dist,
                            ..
                        }) if other_fid == facility_id && other_dist > dist
                    )
                });
                if is_front_unassigned {
                    let is_source =
                        logistics.facilities[facility_id].kind == FacilityKind::Source;
                    let cargo_now = self.vehicles[idx].as_truck().map_or(0, |t| t.cargo);
                    let initial_activity = if is_source {
                        BayActivity::Loading
                    } else if cargo_now == 0 {
                        BayActivity::WaitingEmpty
                    } else {
                        BayActivity::Unloading
                    };
                    if let Some(claimed_bay) =
                        logistics.facilities[facility_id].claim_free_bay(veh_id, initial_activity)
                    {
                        bay_index = Some(claimed_bay);
                    }
                }
            }

            let fac = &logistics.facilities[facility_id];
            if let Some(bi) = bay_index {
                if bi >= fac.bays.len() {
                    bay_index = None;
                }
            }

            let mut desired_speed = target_speed.min(13.0);
            if dist < host_r {
                if let Some(params) = Self::roundabout_params_for_facility_entry(
                    graph, logistics, from_road, from_lane, facility_id,
                ) {
                    let path_len = roundabout_turn_length(params);
                    let v_1d = (10.5 * 2.0 * host_r / path_len).clamp(3.2, desired_speed);
                    desired_speed = desired_speed.min(v_1d);
                }
            }
            if dist >= dw_len - 10.0 {
                let blend = ((dist - (dw_len - 10.0)) / 10.0).clamp(0.0, 1.0);
                let yard_speed = if bay_index.is_some() { 9.5 } else { 10.5 };
                desired_speed = desired_speed.min(desired_speed + (yard_speed - desired_speed) * blend);
            }
            if let Some(bi) = bay_index {
                let total_len = fac.inbound_total_length(bi);
                let rem = (total_len - dist).max(0.0);
                if rem < 10.0 {
                    desired_speed = desired_speed.min(5.0 + (rem / 10.0) * 4.5);
                }
            }

            // Car-following against any Entering truck ahead in the driveway or shared courtyard.
            let mut car_obstacle: Option<(f32, f32)> = None;
            let mut hard_gap_cap = f32::INFINITY;
            let mut best_lead_dist = f32::INFINITY;
            for (vi, other) in self.vehicles.iter().enumerate() {
                if vi == idx {
                    continue;
                }
                if let Some(FacilityDrive::Entering {
                    facility_id: other_fid,
                    bay_index: other_bay,
                    dist: other_dist,
                    ..
                }) = other.facility_drive
                {
                    if other_fid == facility_id
                        && other_dist > dist
                        && other_dist < best_lead_dist
                        && (other_dist < dw_len + 12.0 || other_bay == bay_index)
                    {
                        best_lead_dist = other_dist;
                        let gap = (other_dist - other.length * 0.5) - (dist + length * 0.5);
                        car_obstacle = Some((gap, other.current_speed));
                        hard_gap_cap = (gap - 0.35).max(0.0);
                    }
                }
            }

            let accel_car = self
                .idm
                .compute_acceleration(speed, desired_speed, car_obstacle);

            let (final_accel, stop_cap) = if let Some(bi) = bay_index {
                let total_len = fac.inbound_total_length(bi);
                let rem_to_park = (total_len - dist).max(0.0);
                let stop_gap = if rem_to_park <= 3.5 {
                    rem_to_park + self.idm.min_gap + 0.65
                } else {
                    (rem_to_park + self.idm.min_gap).max(0.05)
                };
                let accel_park = self
                    .idm
                    .compute_acceleration(speed, desired_speed, Some((stop_gap, 0.0)));
                (accel_car.min(accel_park), Some(total_len))
            } else {
                let dist_to_stop = gate_stop_d - (dist + length * 0.5);
                if dist_to_stop > -0.75 && dist_to_stop < 45.0 {
                    let stop_gap = (dist_to_stop + (self.idm.min_gap - 0.45)).max(0.05);
                    let accel_stop = self
                        .idm
                        .compute_acceleration(speed, desired_speed, Some((stop_gap, 0.0)));
                    let max_center_d = gate_stop_d - length * 0.5 - 0.15;
                    (accel_car.min(accel_stop), Some(max_center_d))
                } else {
                    (accel_car, None)
                }
            };

            let mut next_speed = (speed + final_accel * dt).clamp(0.0, desired_speed * 1.1);
            let mut advance = 0.5 * (speed + next_speed) * dt;
            if advance > hard_gap_cap {
                advance = hard_gap_cap;
                if hard_gap_cap < 0.05 {
                    next_speed = 0.0;
                }
            }
            let mut new_dist = dist + advance;
            if let Some(cap) = stop_cap {
                if bay_index.is_some() {
                    if new_dist > cap {
                        new_dist = cap;
                    }
                } else if dist <= cap + 0.35 && new_dist >= cap {
                    new_dist = cap;
                    next_speed = 0.0;
                } else if (cap - new_dist) <= 1.1 && next_speed < 0.35 && final_accel <= 0.05 {
                    next_speed = 0.0;
                }
            }

            let braking_target = if final_accel < -1.1 {
                ((-final_accel - 0.8) / 4.5).clamp(0.25, 1.0)
            } else if next_speed < 0.25 {
                0.75
            } else {
                0.0
            };
            self.vehicles[idx].brake_intensity +=
                (braking_target - self.vehicles[idx].brake_intensity) * (10.0 * dt).min(1.0);
            self.vehicles[idx].current_speed = next_speed;

            if new_dist >= host_r + 0.5 && self.vehicles[idx].claimed_node == Some(host_node) {
                graph.nodes[host_node].release(veh_id);
                self.vehicles[idx].claimed_node = None;
            }

            if let Some(bi) = bay_index {
                let total_len = logistics.facilities[facility_id].inbound_total_length(bi);
                if new_dist >= total_len - 0.14 {
                    if let Some(claimed) = self.vehicles[idx].claimed_node.take() {
                        graph.nodes[claimed].release(veh_id);
                    }
                    self.vehicles[idx].current_speed = 0.0;
                    self.vehicles[idx].brake_intensity = 0.0;
                    self.vehicles[idx].facility_drive = None;
                    let is_source =
                        logistics.facilities[facility_id].kind == FacilityKind::Source;
                    if let VehicleRole::DeliveryTruck(ref mut truck) = self.vehicles[idx].role {
                        truck.phase = if is_source {
                            TruckPhase::LoadingAtSource {
                                bay_index: bi,
                                wait_timer: 0.0,
                                transfer_accum: 0.0,
                            }
                        } else {
                            TruckPhase::UnloadingAtDestination {
                                bay_index: bi,
                                wait_timer: 0.0,
                                transfer_accum: 0.0,
                                arrived_empty: truck.cargo == 0,
                            }
                        };
                    }
                    continue;
                }
            }

            self.vehicles[idx].facility_drive = Some(FacilityDrive::Entering {
                facility_id,
                bay_index,
                dist: new_dist,
                from_road,
                from_lane,
            });
        }

        // Process Exiting trucks.
        for idx in 0..n {
            let Some(FacilityDrive::Exiting {
                facility_id,
                mut holding_bay_index,
                path_bay_index,
                dist,
                target_fid,
                mut out_route,
                mut stop_wait_time,
                mut intersection_cleared,
            }) = self.vehicles[idx].facility_drive
            else {
                continue;
            };

            let veh_id = self.vehicles[idx].id;
            let speed = self.vehicles[idx].current_speed;
            let length = self.vehicles[idx].length;
            let target_speed = self.vehicles[idx].target_speed;

            let host_node = logistics.facilities[facility_id].host_node;
            let host_r = graph.nodes[host_node].radius;
            if out_route.is_none() {
                out_route =
                    self.choose_truck_route_from_node(graph, logistics, host_node, target_fid);
            }

            let fac = &logistics.facilities[facility_id];
            let bay_count = fac.bays.len().max(1);
            let safe_bay = path_bay_index.min(bay_count - 1);
            let exit_path_len = fac.bays[safe_bay].exit_to_gate.length();
            let dw_len = fac.driveway_length();
            let total_len = exit_path_len + dw_len;
            let rem = total_len - dist;
            let stop_line_d = (total_len - host_r - 1.2).max(exit_path_len + 1.0);
            let dist_to_stop = stop_line_d - (dist + length * 0.5);

            let mut desired_speed = if dist < exit_path_len {
                9.8
            } else {
                target_speed.min(13.5)
            };
            let entry_d = (total_len - host_r).max(0.0);
            if dist > entry_d - 20.0 {
                if let Some((out_road, out_lane)) = out_route {
                    if let Some(params) = Self::roundabout_params_for_facility_exit(
                        graph, logistics, facility_id, out_road, out_lane,
                    ) {
                        let path_len = roundabout_turn_length(params);
                        let v_1d = (10.5 * 2.0 * host_r / path_len).clamp(3.2, desired_speed);
                        let blend = ((dist - (entry_d - 20.0)) / 20.0).clamp(0.0, 1.0);
                        desired_speed = desired_speed.min(desired_speed + (v_1d - desired_speed) * blend);
                    }
                }
            }

            // Car-following against any Exiting truck closer to `host_node` (smaller `rem`).
            let mut car_obstacle: Option<(f32, f32)> = None;
            let mut hard_gap_cap = f32::INFINITY;
            let mut best_lead_rem = f32::NEG_INFINITY;
            for (vi, other) in self.vehicles.iter().enumerate() {
                if vi == idx {
                    continue;
                }
                if let Some(FacilityDrive::Exiting {
                    facility_id: other_fid,
                    path_bay_index: other_bay,
                    dist: other_dist,
                    ..
                }) = other.facility_drive
                {
                    if other_fid == facility_id {
                        let other_rem =
                            logistics.facilities[other_fid].outbound_total_length(other_bay)
                                - other_dist;
                        if other_rem < rem && other_rem > best_lead_rem {
                            best_lead_rem = other_rem;
                            let gap = (rem - other_rem) - 0.5 * (length + other.length);
                            car_obstacle = Some((gap, other.current_speed));
                            hard_gap_cap = (gap - 0.35).max(0.0);
                        }
                    }
                }
            }

            if car_obstacle.is_none() {
                if let Some((out_road, out_lane)) = out_route {
                    let next_bucket = &self.lane_buckets[self.bucket_index(out_road, out_lane)];
                    if let Some(&(_, lead_idx)) = next_bucket.first() {
                        if lead_idx != idx {
                            let lead = &self.vehicles[lead_idx];
                            let lead_rear = lead.distance_along_road - lead.length * 0.5;
                            let gap = (rem - length * 0.5) + lead_rear;
                            car_obstacle = Some((gap, lead.current_speed));
                            hard_gap_cap = (gap - 0.35).max(0.0);
                        }
                    }
                }
            }

            let mut must_hold_at_stop = false;
            if !intersection_cleared && dist_to_stop > -0.75 && dist_to_stop < 42.0 {
                if dist_to_stop <= 3.0 && speed <= 0.45 {
                    stop_wait_time += dt;
                } else if dist_to_stop > 4.0 {
                    stop_wait_time = 0.0;
                }

                let downstream_has_room = if let Some((out_road, out_lane)) = out_route {
                    let next_bucket = &self.lane_buckets[self.bucket_index(out_road, out_lane)];
                    match next_bucket.first() {
                        Some(&(_, rear_idx)) if rear_idx != idx => {
                            let rear = &self.vehicles[rear_idx];
                            let rear_bumper = rear.distance_along_road - rear.length * 0.5;
                            rear_bumper > host_r + length * 0.5 + 1.2
                        }
                        _ => true,
                    }
                } else {
                    true
                };

                let approach_dir = -fac.fwd();
                let clearance = if downstream_has_room {
                    graph.nodes[host_node].evaluate_clearance(
                        approach_dir,
                        veh_id,
                        stop_wait_time,
                        dist_to_stop,
                    )
                } else {
                    ApproachClearance::HoldAtStopLine
                };

                match clearance {
                    ApproachClearance::Proceed => {
                        if dist_to_stop <= 6.5 {
                            graph.nodes[host_node].claim(veh_id, approach_dir);
                            intersection_cleared = true;
                            self.vehicles[idx].claimed_node = Some(host_node);
                            stop_wait_time = 0.0;
                        }
                    }
                    ApproachClearance::HoldAtStopLine => {
                        must_hold_at_stop = true;
                    }
                }
            }

            let accel_car = self
                .idm
                .compute_acceleration(speed, desired_speed, car_obstacle);
            let (final_accel, stop_cap) = if must_hold_at_stop {
                let stop_gap = (dist_to_stop + (self.idm.min_gap - 0.45)).max(0.05);
                let accel_stop = self
                    .idm
                    .compute_acceleration(speed, desired_speed, Some((stop_gap, 0.0)));
                let max_center_d = stop_line_d - length * 0.5 - 0.15;
                (accel_car.min(accel_stop), Some(max_center_d))
            } else {
                (accel_car, None)
            };

            let mut next_speed = (speed + final_accel * dt).clamp(0.0, desired_speed * 1.1);
            let mut advance = 0.5 * (speed + next_speed) * dt;
            if advance > hard_gap_cap {
                advance = hard_gap_cap;
                if hard_gap_cap < 0.05 {
                    next_speed = 0.0;
                }
            }

            let mut new_dist = dist + advance;
            if let Some(cap) = stop_cap {
                if dist <= cap + 0.35 && new_dist >= cap {
                    new_dist = cap;
                    next_speed = 0.0;
                } else if (cap - new_dist) <= 1.1 && next_speed < 0.35 && final_accel <= 0.05 {
                    next_speed = 0.0;
                }
            }

            let braking_target = if final_accel < -1.1 {
                ((-final_accel - 0.8) / 4.5).clamp(0.25, 1.0)
            } else if next_speed < 0.25 {
                0.75
            } else {
                0.0
            };
            self.vehicles[idx].brake_intensity +=
                (braking_target - self.vehicles[idx].brake_intensity) * (10.0 * dt).min(1.0);
            self.vehicles[idx].current_speed = next_speed;

            if let Some(hb) = holding_bay_index {
                if new_dist >= BAY_STALL_EXIT_CLEARANCE {
                    logistics.facilities[facility_id].release_bay(hb, veh_id);
                    holding_bay_index = None;
                }
            }

            if new_dist >= total_len {
                if let Some((out_road, out_lane)) = out_route {
                    if let Some(hb) = holding_bay_index {
                        logistics.facilities[facility_id].release_bay(hb, veh_id);
                    }
                    let overflow = new_dist - total_len;
                    let next_len = graph.edges[out_road].length();
                    let entry_d = overflow.clamp(0.0, next_len * 0.5);

                    self.vehicles[idx].road_id = out_road;
                    self.vehicles[idx].lane_index = out_lane;
                    self.vehicles[idx].distance_along_road = entry_d;
                    self.vehicles[idx].prev_route = None;
                    self.vehicles[idx].prev_facility_exit = Some((facility_id, safe_bay));
                    self.vehicles[idx].facility_drive = None;
                    self.vehicles[idx].intersection_cleared = false;
                    self.vehicles[idx].stop_wait_time = 0.0;

                    let next_end = graph.edges[out_road].end_node;
                    let arrives_immediately =
                        logistics.facilities[target_fid].host_node == next_end;
                    self.vehicles[idx].next_route = if arrives_immediately {
                        None
                    } else {
                        self.choose_truck_route(graph, logistics, out_road, out_lane, target_fid)
                    };

                    let b_idx = self.bucket_index(out_road, out_lane);
                    self.lane_buckets[b_idx].push((entry_d, idx));
                    merged_onto_road = true;
                    continue;
                } else {
                    new_dist = total_len;
                    self.vehicles[idx].current_speed = 0.0;
                }
            }

            self.vehicles[idx].facility_drive = Some(FacilityDrive::Exiting {
                facility_id,
                holding_bay_index,
                path_bay_index: safe_bay,
                dist: new_dist,
                target_fid,
                out_route,
                stop_wait_time,
                intersection_cleared,
            });
        }

        merged_onto_road
    }

    fn roundabout_params_for_transition(
        graph: &RoadGraph,
        in_road_id: RoadId,
        in_lane: LaneIndex,
        out_road_id: RoadId,
        out_lane: LaneIndex,
    ) -> Option<RoundaboutTurnParams> {
        let in_edge = &graph.edges[in_road_id];
        let out_edge = &graph.edges[out_road_id];
        let junction = &graph.nodes[in_edge.end_node];
        let TrafficRule::Roundabout { inner_radius } = junction.rule else {
            return None;
        };
        let r = junction.radius;
        let p_start = in_edge.sample_lane((in_edge.length() - r).max(0.0), in_lane);
        let p_end = out_edge.sample_lane(r.min(out_edge.length()), out_lane);
        Some(RoundaboutTurnParams {
            center: junction.position,
            outer_radius: r,
            inner_radius,
            start_pos: p_start.position,
            start_dir: p_start.tangent,
            start_lane_index: in_lane,
            start_lane_count: in_edge.lanes.len(),
            end_pos: p_end.position,
            end_dir: p_end.tangent,
            end_lane_index: out_lane,
            end_lane_count: out_edge.lanes.len(),
        })
    }

    fn roundabout_params_for_facility_entry(
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        in_road_id: RoadId,
        in_lane: LaneIndex,
        facility_id: FacilityId,
    ) -> Option<RoundaboutTurnParams> {
        let in_edge = &graph.edges[in_road_id];
        let fac = logistics.facilities.get(facility_id)?;
        let junction = &graph.nodes[fac.host_node];
        let TrafficRule::Roundabout { inner_radius } = junction.rule else {
            return None;
        };
        let r = junction.radius;
        let p_start = in_edge.sample_lane((in_edge.length() - r).max(0.0), in_lane);
        let p_end = fac.driveway_inbound_sample(r);
        Some(RoundaboutTurnParams {
            center: junction.position,
            outer_radius: r,
            inner_radius,
            start_pos: p_start.position,
            start_dir: p_start.tangent,
            start_lane_index: in_lane,
            start_lane_count: in_edge.lanes.len(),
            end_pos: p_end.position,
            end_dir: p_end.tangent,
            end_lane_index: 0,
            end_lane_count: 1,
        })
    }

    fn roundabout_params_for_facility_exit(
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        facility_id: FacilityId,
        out_road_id: RoadId,
        out_lane: LaneIndex,
    ) -> Option<RoundaboutTurnParams> {
        let fac = logistics.facilities.get(facility_id)?;
        let out_edge = &graph.edges[out_road_id];
        let junction = &graph.nodes[fac.host_node];
        let TrafficRule::Roundabout { inner_radius } = junction.rule else {
            return None;
        };
        let r = junction.radius;
        let p_start = fac.driveway_outbound_sample((fac.driveway_length() - r).max(0.0));
        let p_end = out_edge.sample_lane(r.min(out_edge.length()), out_lane);
        Some(RoundaboutTurnParams {
            center: junction.position,
            outer_radius: r,
            inner_radius,
            start_pos: p_start.position,
            start_dir: p_start.tangent,
            start_lane_index: 0,
            start_lane_count: 1,
            end_pos: p_end.position,
            end_dir: p_end.tangent,
            end_lane_index: out_lane,
            end_lane_count: out_edge.lanes.len(),
        })
    }

    #[inline]
    fn sample_junction_blend(
        rb_params: Option<RoundaboutTurnParams>,
        p_start: SplineSample,
        p_end: SplineSample,
        u: f32,
    ) -> SplineSample {
        if let Some(params) = rb_params {
            sample_roundabout_turn(params, u)
        } else {
            sample_hermite_turn(
                p_start.position,
                p_start.tangent,
                p_end.position,
                p_end.tangent,
                u,
            )
        }
    }

    /// Computes a vehicle's 2D world position and unit heading from its docked bay stall,
    /// active facility driveway maneuver, or 1D spline position (with C1 turn blending).
    pub fn vehicle_pose(
        &self,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        vehicle: &Vehicle,
    ) -> VehiclePose {
        if let Some(drive) = vehicle.facility_drive {
            match drive {
                FacilityDrive::Entering {
                    facility_id,
                    bay_index,
                    dist,
                    from_road,
                    from_lane,
                } => {
                    let fac = &logistics.facilities[facility_id];
                    let host_r = graph.nodes[fac.host_node].radius;
                    let sample = if dist < host_r {
                        let u = (0.5 + 0.5 * (dist / host_r.max(0.1))).clamp(0.5, 1.0);
                        let in_edge = &graph.edges[from_road];
                        let p_start =
                            in_edge.sample_lane((in_edge.length() - host_r).max(0.0), from_lane);
                        let p_end = fac.driveway_inbound_sample(host_r);
                        let rb = Self::roundabout_params_for_facility_entry(
                            graph, logistics, from_road, from_lane, facility_id,
                        );
                        Self::sample_junction_blend(rb, p_start, p_end, u)
                    } else {
                        fac.sample_inbound_at(bay_index, dist)
                    };
                    return VehiclePose {
                        position: sample.position,
                        heading: sample.tangent,
                    };
                }
                FacilityDrive::Exiting {
                    facility_id,
                    path_bay_index,
                    dist,
                    out_route,
                    ..
                } => {
                    let fac = &logistics.facilities[facility_id];
                    let host_r = graph.nodes[fac.host_node].radius;
                    let safe_bay = path_bay_index.min(fac.bays.len().saturating_sub(1));
                    let total_len = fac.outbound_total_length(safe_bay);
                    let sample = if dist > total_len - host_r {
                        if let Some((out_road, out_lane)) = out_route {
                            let u = (0.5 * (dist - (total_len - host_r)) / host_r.max(0.1))
                                .clamp(0.0, 0.5);
                            let p_start = fac
                                .driveway_outbound_sample((fac.driveway_length() - host_r).max(0.0));
                            let out_edge = &graph.edges[out_road];
                            let p_end =
                                out_edge.sample_lane(host_r.min(out_edge.length()), out_lane);
                            let rb = Self::roundabout_params_for_facility_exit(
                                graph, logistics, facility_id, out_road, out_lane,
                            );
                            Self::sample_junction_blend(rb, p_start, p_end, u)
                        } else {
                            fac.sample_outbound_at(safe_bay, dist)
                        }
                    } else {
                        fac.sample_outbound_at(safe_bay, dist)
                    };
                    return VehiclePose {
                        position: sample.position,
                        heading: sample.tangent,
                    };
                }
            }
        }

        if let Some(truck) = vehicle.as_truck() {
            if let Some((fid, bay_idx)) = truck.docked_bay() {
                if let Some(bay) = logistics
                    .facilities
                    .get(fid)
                    .and_then(|f| f.bays.get(bay_idx))
                {
                    return VehiclePose {
                        position: bay.world_pos,
                        heading: bay.heading,
                    };
                }
            }
        }

        let edge = &graph.edges[vehicle.road_id];
        let start_r = graph.nodes[edge.start_node].radius;
        let end_r = graph.nodes[edge.end_node].radius;
        let edge_len = edge.length();
        let d = vehicle.distance_along_road;

        if d > edge_len - end_r {
            if let Some((next_road_id, next_lane)) = vehicle.next_route {
                let u = (0.5 * (d - (edge_len - end_r)) / end_r.max(0.1)).clamp(0.0, 0.5);
                let next_edge = &graph.edges[next_road_id];
                let p_start = edge.sample_lane((edge_len - end_r).max(0.0), vehicle.lane_index);
                let p_end = next_edge.sample_lane(end_r.min(next_edge.length()), next_lane);
                let rb = Self::roundabout_params_for_transition(
                    graph,
                    vehicle.road_id,
                    vehicle.lane_index,
                    next_road_id,
                    next_lane,
                );
                let sample = Self::sample_junction_blend(rb, p_start, p_end, u);
                return VehiclePose {
                    position: sample.position,
                    heading: sample.tangent,
                };
            }
            if let Some(fid) = vehicle
                .as_truck()
                .and_then(TruckState::driving_target_facility)
                .filter(|&fid| logistics.facilities[fid].host_node == edge.end_node)
            {
                let u = (0.5 * (d - (edge_len - end_r)) / end_r.max(0.1)).clamp(0.0, 0.5);
                let p_start = edge.sample_lane((edge_len - end_r).max(0.0), vehicle.lane_index);
                let p_end = logistics.facilities[fid].driveway_inbound_sample(end_r);
                let rb = Self::roundabout_params_for_facility_entry(
                    graph,
                    logistics,
                    vehicle.road_id,
                    vehicle.lane_index,
                    fid,
                );
                let sample = Self::sample_junction_blend(rb, p_start, p_end, u);
                return VehiclePose {
                    position: sample.position,
                    heading: sample.tangent,
                };
            }
        }

        if d < start_r {
            if let Some((prev_road_id, prev_lane)) = vehicle.prev_route {
                let u = (0.5 + 0.5 * (d / start_r.max(0.1))).clamp(0.5, 1.0);
                let prev_edge = &graph.edges[prev_road_id];
                let p_start =
                    prev_edge.sample_lane((prev_edge.length() - start_r).max(0.0), prev_lane);
                let p_end = edge.sample_lane(start_r.min(edge_len), vehicle.lane_index);
                let rb = Self::roundabout_params_for_transition(
                    graph,
                    prev_road_id,
                    prev_lane,
                    vehicle.road_id,
                    vehicle.lane_index,
                );
                let sample = Self::sample_junction_blend(rb, p_start, p_end, u);
                return VehiclePose {
                    position: sample.position,
                    heading: sample.tangent,
                };
            }
            if let Some((fid, _)) = vehicle.prev_facility_exit {
                let fac = &logistics.facilities[fid];
                let u = (0.5 + 0.5 * (d / start_r.max(0.1))).clamp(0.5, 1.0);
                let p_start =
                    fac.driveway_outbound_sample((fac.driveway_length() - start_r).max(0.0));
                let p_end = edge.sample_lane(start_r.min(edge_len), vehicle.lane_index);
                let rb = Self::roundabout_params_for_facility_exit(
                    graph,
                    logistics,
                    fid,
                    vehicle.road_id,
                    vehicle.lane_index,
                );
                let sample = Self::sample_junction_blend(rb, p_start, p_end, u);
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

    /// Average speed across all currently driving (on-road) vehicles (meters/second).
    pub fn average_speed(&self) -> f32 {
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for v in &self.vehicles {
            if v.is_on_road() {
                sum += v.current_speed;
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            sum / count as f32
        }
    }

    /// Number of on-road vehicles currently stopped/queued (`current_speed < 0.8 m/s`).
    pub fn queued_vehicle_count(&self) -> usize {
        self.vehicles
            .iter()
            .filter(|v| v.is_on_road() && v.current_speed < 0.8)
            .count()
    }

    /// Aggregates live delivery truck states across all commodities.
    pub fn truck_summary(&self) -> TruckSummary {
        self.summarize_trucks(|_| true)
    }

    /// Aggregates live delivery truck states filtered to `commodity`.
    pub fn truck_summary_for_commodity(&self, commodity: CommodityKind) -> TruckSummary {
        self.summarize_trucks(|t| t.commodity == commodity)
    }

    fn summarize_trucks<F: Fn(&TruckState) -> bool>(&self, pred: F) -> TruckSummary {
        let mut summary = TruckSummary::default();
        for v in &self.vehicles {
            if let Some(t) = v.as_truck() {
                if !pred(t) {
                    continue;
                }
                summary.total_trucks += 1;
                summary.cargo_in_transit += t.cargo;
                summary.total_round_trips += t.round_trips_completed;
                match t.phase {
                    TruckPhase::HeadingToSource => summary.to_source += 1,
                    TruckPhase::LoadingAtSource { .. } => summary.loading += 1,
                    TruckPhase::HeadingToDestination => summary.to_dest += 1,
                    TruckPhase::UnloadingAtDestination { arrived_empty, .. } => {
                        if arrived_empty {
                            summary.waiting_empty += 1;
                        } else {
                            summary.unloading += 1;
                        }
                    }
                    TruckPhase::WaitingToDispatch {
                        next_phase_to_dest, ..
                    } => {
                        if next_phase_to_dest {
                            summary.loading += 1;
                        } else {
                            summary.unloading += 1;
                        }
                    }
                }
            }
        }
        summary
    }

    /// Counts active delivery trucks currently assigned to `(source_id -> dest_id)`.
    pub fn trucks_on_route(&self, source_id: FacilityId, dest_id: FacilityId) -> usize {
        self.vehicles
            .iter()
            .filter_map(|v| v.as_truck())
            .filter(|t| t.source_id == source_id && t.dest_id == dest_id)
            .count()
    }

    /// Purchases and spawns a new delivery truck assigned to `route_id`.
    /// Places the truck directly into an open Source bay when available, or onto the nearest
    /// clear road lane heading toward the Source if all bays are currently occupied.
    pub fn purchase_and_spawn_route_truck(
        &mut self,
        graph: &RoadGraph,
        logistics: &mut LogisticsWorld,
        route_id: RouteId,
    ) -> bool {
        let Some(route) = logistics.routes.get(route_id) else {
            return false;
        };
        let source_id = route.source_id;
        let cost = route.next_truck_cost();
        if logistics.credits < cost {
            return false;
        }

        // Verify spawn room (free Source bay or open road lane) before charging credits.
        let has_free_bay = logistics.facilities[source_id].find_free_bay().is_some();
        let fallback_road_spot = if has_free_bay {
            None
        } else {
            self.rebuild_lane_buckets(graph);
            self.find_clear_spawn_spot_near(graph, logistics.facilities[source_id].host_node)
        };

        if !has_free_bay && fallback_road_spot.is_none() {
            return false;
        }

        let Some((src, dst, commodity)) = logistics.try_purchase_route_truck(route_id) else {
            return false;
        };

        let new_id = self.vehicles.iter().map(|v| v.id).max().map_or(0, |m| m + 1);
        let target_speed = TRUCK_TARGET_SPEED * self.rng.range_f32(0.95, 1.05);

        if let Some(bay_idx) =
            logistics.facilities[src].claim_free_bay(new_id, BayActivity::Loading)
        {
            self.vehicles.push(Vehicle {
                id: new_id,
                road_id: 0,
                lane_index: 0,
                distance_along_road: 0.0,
                current_speed: 0.0,
                length: TRUCK_LENGTH,
                width: TRUCK_WIDTH,
                target_speed,
                color: TRUCK_COLOR,
                brake_intensity: 0.0,
                next_route: None,
                prev_route: None,
                prev_facility_exit: None,
                facility_drive: None,
                stop_wait_time: 0.0,
                intersection_cleared: false,
                claimed_node: None,
                trips_completed: 0,
                role: VehicleRole::DeliveryTruck(TruckState {
                    source_id: src,
                    dest_id: dst,
                    commodity,
                    cargo: 0,
                    max_load: TRUCK_MAX_LOAD,
                    phase: TruckPhase::LoadingAtSource {
                        bay_index: bay_idx,
                        wait_timer: 0.0,
                        transfer_accum: 0.0,
                    },
                    round_trips_completed: 0,
                }),
            });
            return true;
        }

        if let Some((road_id, lane_index, spawn_d)) = fallback_road_spot {
            let arrives_next =
                graph.edges[road_id].end_node == logistics.facilities[src].host_node;
            let next_route = if arrives_next {
                None
            } else {
                self.choose_truck_route(graph, logistics, road_id, lane_index, src)
            };

            self.vehicles.push(Vehicle {
                id: new_id,
                road_id,
                lane_index,
                distance_along_road: spawn_d,
                current_speed: 2.0,
                length: TRUCK_LENGTH,
                width: TRUCK_WIDTH,
                target_speed,
                color: TRUCK_COLOR,
                brake_intensity: 0.0,
                next_route,
                prev_route: None,
                prev_facility_exit: None,
                facility_drive: None,
                stop_wait_time: 0.0,
                intersection_cleared: false,
                claimed_node: None,
                trips_completed: 0,
                role: VehicleRole::DeliveryTruck(TruckState {
                    source_id: src,
                    dest_id: dst,
                    commodity,
                    cargo: 0,
                    max_load: TRUCK_MAX_LOAD,
                    phase: TruckPhase::HeadingToSource,
                    round_trips_completed: 0,
                }),
            });
            return true;
        }

        false
    }

    /// Finds an unobstructed road spot near `host_node` (preferring incoming roads) for spawning a truck.
    fn find_clear_spawn_spot_near(
        &self,
        graph: &RoadGraph,
        host_node: NodeId,
    ) -> Option<(RoadId, LaneIndex, f32)> {
        // Prefer incoming roads into the facility's host node so the truck queues right outside.
        for &road_id in &graph.nodes[host_node].incoming_roads {
            let edge = &graph.edges[road_id];
            let start_r = graph.nodes[edge.start_node].radius;
            let spawn_d = edge.entry_clearance_distance(start_r) + 2.0;
            for lane in &edge.lanes {
                if self.lane_entry_is_clear(road_id, lane.index, spawn_d, TRUCK_LENGTH) {
                    return Some((road_id, lane.index, spawn_d));
                }
            }
        }
        // Fallback: any clear edge on the graph.
        for edge in &graph.edges {
            let start_r = graph.nodes[edge.start_node].radius;
            let spawn_d = edge.entry_clearance_distance(start_r) + 2.0;
            for lane in &edge.lanes {
                if self.lane_entry_is_clear(edge.id, lane.index, spawn_d, TRUCK_LENGTH) {
                    return Some((edge.id, lane.index, spawn_d));
                }
            }
        }
        None
    }

    /// Returns true if no on-road vehicle occupies the entry zone around `entry_d`.
    fn lane_entry_is_clear(
        &self,
        road_id: RoadId,
        lane_index: LaneIndex,
        entry_d: f32,
        veh_len: f32,
    ) -> bool {
        let b_idx = self.bucket_index(road_id, lane_index);
        let min_front = entry_d - veh_len * 0.5 - 2.0;
        let max_rear = entry_d + veh_len * 0.5 + 3.0;

        for &(_, vi) in &self.lane_buckets[b_idx] {
            let other = &self.vehicles[vi];
            let other_rear = other.distance_along_road - other.length * 0.5;
            let other_front = other.distance_along_road + other.length * 0.5;
            if other_front > min_front && other_rear < max_rear {
                return false;
            }
        }
        true
    }

    /// Picks a shortest-path outgoing `(road_id, lane_index)` leaving `curr_node` toward `target_fid`.
    fn choose_truck_route_from_node(
        &mut self,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        curr_node: NodeId,
        target_fid: FacilityId,
    ) -> Option<(RoadId, LaneIndex)> {
        let target_host = logistics.facilities[target_fid].host_node;
        if curr_node == target_host {
            return None;
        }

        let dist_field = &logistics.facilities[target_fid].distances_to_host;
        let curr_d = dist_field[curr_node];
        let end_node = &graph.nodes[curr_node];
        if end_node.outgoing_roads.is_empty() {
            return None;
        }

        let mut best_roads = [0usize; 8];
        let mut best_count = 0usize;
        for &out_id in &end_node.outgoing_roads {
            let next_node = graph.edges[out_id].end_node;
            if dist_field[next_node] < curr_d && best_count < best_roads.len() {
                best_roads[best_count] = out_id;
                best_count += 1;
            }
        }

        let next_road = if best_count > 0 {
            best_roads[self.rng.next_usize(best_count)]
        } else {
            end_node.outgoing_roads[self.rng.next_usize(end_node.outgoing_roads.len())]
        };

        let lane_count = graph.edges[next_road].lanes.len().max(1);
        let next_lane = if lane_count > 1 && self.rng.next_f32() < 0.35 {
            self.rng.next_usize(lane_count)
        } else {
            0
        };

        Some((next_road, next_lane))
    }

    /// Picks a shortest-path outgoing `(road_id, lane_index)` toward `target_fid`.
    fn choose_truck_route(
        &mut self,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        road_id: RoadId,
        current_lane: LaneIndex,
        target_fid: FacilityId,
    ) -> Option<(RoadId, LaneIndex)> {
        let curr_node = graph.edges[road_id].end_node;
        let (next_road, _) =
            self.choose_truck_route_from_node(graph, logistics, curr_node, target_fid)?;
        let lane_count = graph.edges[next_road].lanes.len().max(1);
        let next_lane = if lane_count > 1 && self.rng.next_f32() < 0.35 {
            self.rng.next_usize(lane_count)
        } else {
            current_lane.min(lane_count - 1)
        };
        Some((next_road, next_lane))
    }

    /// Deterministically picks the next outgoing `(road_id, lane_index)` for an ambient vehicle.
    fn choose_ambient_route(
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
            if !veh.is_on_road() {
                continue;
            }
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

    fn make_test_vehicle(id: usize, road_id: RoadId, dist: f32, speed: f32, role: VehicleRole) -> Vehicle {
        Vehicle {
            id,
            road_id,
            lane_index: 0,
            distance_along_road: dist,
            current_speed: speed,
            length: 4.5,
            width: 2.0,
            target_speed: 15.0,
            color: [1.0; 4],
            brake_intensity: 0.0,
            next_route: None,
            prev_route: None,
            prev_facility_exit: None,
            facility_drive: None,
            stop_wait_time: 0.0,
            intersection_cleared: false,
            claimed_node: None,
            trips_completed: 0,
            role,
        }
    }

    #[test]
    fn idm_brakes_smoothly_and_prevents_overlap_behind_stopped_leader() {
        let mut graph = RoadGraph::new_grid(2, 2, 120.0, 1);
        graph.nodes[1].rule = TrafficRule::Yield;
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);

        let mut sim = TrafficSimulation::new(42);
        let road_id = graph
            .edges
            .iter()
            .find(|e| e.start_node == 0 && e.end_node == 1)
            .unwrap()
            .id;

        let mut leader = make_test_vehicle(0, road_id, 70.0, 0.0, VehicleRole::Ambient);
        leader.length = 5.0;
        leader.target_speed = 0.0;
        sim.vehicles.push(leader);
        sim.vehicles
            .push(make_test_vehicle(1, road_id, 30.0, 15.0, VehicleRole::Ambient));

        let dt = 1.0 / 60.0;
        for _ in 0..360 {
            sim.vehicles[0].current_speed = 0.0;
            sim.vehicles[0].distance_along_road = 70.0;
            sim.update(&mut graph, &mut logistics, dt);

            let follower_front = sim.vehicles[1].distance_along_road + sim.vehicles[1].length * 0.5;
            let leader_rear = sim.vehicles[0].distance_along_road - sim.vehicles[0].length * 0.5;
            assert!(
                follower_front < leader_rear,
                "Follower penetrated leader: front={follower_front}, leader_rear={leader_rear}"
            );
        }

        assert!(
            sim.vehicles[1].current_speed < 0.2,
            "Follower failed to brake to a stop: speed={}",
            sim.vehicles[1].current_speed
        );
    }

    #[test]
    fn red_traffic_light_holds_vehicle_behind_stop_line() {
        let mut graph = RoadGraph::new_grid(2, 2, 100.0, 1);
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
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
        sim.vehicles
            .push(make_test_vehicle(0, road_id, 35.0, 14.0, VehicleRole::Ambient));

        let dt = 1.0 / 60.0;
        for _ in 0..540 {
            sim.update(&mut graph, &mut logistics, dt);
        }

        let v = &sim.vehicles[0];
        assert_eq!(v.road_id, road_id, "Vehicle ran a red light!");
        let front_bumper = v.distance_along_road + v.length * 0.5;
        assert!(
            front_bumper <= stop_line + 0.05 && front_bumper >= stop_line - 2.5,
            "Vehicle stopped out of expected stop-bar zone: front={front_bumper}, stop_line={stop_line}"
        );
        assert!(v.current_speed < 0.15);

        for _ in 0..360 {
            sim.update(&mut graph, &mut logistics, dt);
        }
        assert_ne!(
            sim.vehicles[0].road_id, road_id,
            "Vehicle failed to proceed through intersection after light turned green"
        );
    }

    #[test]
    fn default_all_way_stop_halts_vehicle_before_proceeding() {
        let mut graph = RoadGraph::new_grid(2, 2, 100.0, 1);
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let road_id = graph
            .edges
            .iter()
            .find(|e| e.start_node == 0 && e.end_node == 1)
            .unwrap()
            .id;
        let stop_line = graph.edges[road_id].stop_line_distance(graph.nodes[1].radius);

        let mut sim = TrafficSimulation::new(13);
        sim.vehicles
            .push(make_test_vehicle(0, road_id, 55.0, 14.0, VehicleRole::Ambient));

        let dt = 1.0 / 60.0;
        let mut observed_full_stop = false;
        for _ in 0..360 {
            sim.update(&mut graph, &mut logistics, dt);
            let v = &sim.vehicles[0];
            if v.road_id == road_id && v.current_speed < 0.1 && !v.intersection_cleared {
                let front_bumper = v.distance_along_road + v.length * 0.5;
                assert!(
                    front_bumper <= stop_line + 0.05 && front_bumper >= stop_line - 2.5,
                    "Vehicle stopped out of expected stop-bar zone: front={front_bumper}, stop_line={stop_line}"
                );
                observed_full_stop = true;
                break;
            }
            assert_eq!(
                v.road_id, road_id,
                "Vehicle blew through default all-way stop without stopping!"
            );
        }
        assert!(observed_full_stop, "Vehicle never came to a stop at the stop sign");

        for _ in 0..240 {
            sim.update(&mut graph, &mut logistics, dt);
        }
        assert_ne!(
            sim.vehicles[0].road_id, road_id,
            "Vehicle failed to proceed after dwelling at all-way stop"
        );
    }

    #[test]
    fn truck_at_source_dispatches_early_when_full_or_after_10s_timeout() {
        let mut graph = RoadGraph::new_grid(2, 2, 95.0, 2);
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let src = logistics.source_id;
        let dst = logistics.dest_id;

        // Case A: Plentiful inventory -> truck fills to max_load (4) and dispatches in ~2s (< 10s).
        logistics.facilities[src].inventory = 10;
        logistics.facilities[src].production_rate = 0.0;
        logistics.facilities[src].transfer_rate = 2.5;
        let bay_a = logistics.facilities[src]
            .claim_free_bay(0, BayActivity::Loading)
            .unwrap();

        let mut sim_a = TrafficSimulation::new(1);
        sim_a.vehicles.push(make_test_vehicle(
            0,
            0,
            0.0,
            0.0,
            VehicleRole::DeliveryTruck(TruckState {
                source_id: src,
                dest_id: dst,
                commodity: CommodityKind::Circle,
                cargo: 0,
                max_load: 4,
                phase: TruckPhase::LoadingAtSource {
                    bay_index: bay_a,
                    wait_timer: 0.0,
                    transfer_accum: 0.0,
                },
                round_trips_completed: 0,
            }),
        ));

        let dt = 1.0 / 60.0;
        for _ in 0..180 {
            // 3.0 simulated seconds
            sim_a.update(&mut graph, &mut logistics, dt);
        }
        let truck_a = sim_a.vehicles[0].as_truck().unwrap();
        assert_eq!(truck_a.cargo, 4);
        assert_eq!(truck_a.phase, TruckPhase::HeadingToDestination);
        assert_eq!(logistics.facilities[src].inventory, 6);

        // Case B: Insufficient inventory (only 2 items, 0 production) -> waits until 10s timeout, then dispatches with 2.
        let mut logistics_b = LogisticsWorld::new_farm_and_market(&graph);
        logistics_b.facilities[src].inventory = 2;
        logistics_b.facilities[src].production_rate = 0.0;
        logistics_b.facilities[src].transfer_rate = 2.5;
        let bay_b = logistics_b.facilities[src]
            .claim_free_bay(0, BayActivity::Loading)
            .unwrap();

        let mut sim_b = TrafficSimulation::new(2);
        sim_b.vehicles.push(make_test_vehicle(
            0,
            0,
            0.0,
            0.0,
            VehicleRole::DeliveryTruck(TruckState {
                source_id: src,
                dest_id: dst,
                commodity: CommodityKind::Circle,
                cargo: 0,
                max_load: 4,
                phase: TruckPhase::LoadingAtSource {
                    bay_index: bay_b,
                    wait_timer: 0.0,
                    transfer_accum: 0.0,
                },
                round_trips_completed: 0,
            }),
        ));

        // After 9.5 seconds: still waiting in bay with partial cargo of 2.
        for _ in 0..570 {
            sim_b.update(&mut graph, &mut logistics_b, dt);
        }
        let truck_b_mid = sim_b.vehicles[0].as_truck().unwrap();
        assert_eq!(truck_b_mid.cargo, 2);
        assert!(matches!(
            truck_b_mid.phase,
            TruckPhase::LoadingAtSource { .. }
        ));

        // After 10.5 seconds total: timed out and dispatched toward Market with partial load 2.
        for _ in 0..60 {
            sim_b.update(&mut graph, &mut logistics_b, dt);
        }
        let truck_b_end = sim_b.vehicles[0].as_truck().unwrap();
        assert_eq!(truck_b_end.cargo, 2);
        assert_eq!(truck_b_end.phase, TruckPhase::HeadingToDestination);
    }

    #[test]
    fn truck_at_destination_leaves_immediately_after_unloading_or_waits_10s_if_empty() {
        let mut graph = RoadGraph::new_grid(2, 2, 95.0, 2);
        let dt = 1.0 / 60.0;

        // Case A: Truck arrives with 3 circles -> unloads at 3/s and departs immediately (~1.1s).
        let mut logistics_a = LogisticsWorld::new_farm_and_market(&graph);
        let src = logistics_a.source_id;
        let dst = logistics_a.dest_id;
        logistics_a.facilities[dst].transfer_rate = 3.0;
        let bay_a = logistics_a.facilities[dst]
            .claim_free_bay(0, BayActivity::Unloading)
            .unwrap();

        let mut sim_a = TrafficSimulation::new(10);
        sim_a.vehicles.push(make_test_vehicle(
            0,
            0,
            0.0,
            0.0,
            VehicleRole::DeliveryTruck(TruckState {
                source_id: src,
                dest_id: dst,
                commodity: CommodityKind::Circle,
                cargo: 3,
                max_load: 5,
                phase: TruckPhase::UnloadingAtDestination {
                    bay_index: bay_a,
                    wait_timer: 0.0,
                    transfer_accum: 0.0,
                    arrived_empty: false,
                },
                round_trips_completed: 0,
            }),
        ));

        for _ in 0..90 {
            // 1.5s
            sim_a.update(&mut graph, &mut logistics_a, dt);
        }
        let truck_a = sim_a.vehicles[0].as_truck().unwrap();
        assert_eq!(truck_a.cargo, 0);
        assert_eq!(truck_a.phase, TruckPhase::HeadingToSource);
        assert_eq!(logistics_a.destination().total_delivered, 3);
        assert_eq!(truck_a.round_trips_completed, 1);

        // Case B: Truck arrives with NO load -> waits full 10s, then heads back to Source.
        let mut logistics_b = LogisticsWorld::new_farm_and_market(&graph);
        let bay_b = logistics_b.facilities[dst]
            .claim_free_bay(0, BayActivity::WaitingEmpty)
            .unwrap();

        let mut sim_b = TrafficSimulation::new(11);
        sim_b.vehicles.push(make_test_vehicle(
            0,
            0,
            0.0,
            0.0,
            VehicleRole::DeliveryTruck(TruckState {
                source_id: src,
                dest_id: dst,
                commodity: CommodityKind::Circle,
                cargo: 0,
                max_load: 5,
                phase: TruckPhase::UnloadingAtDestination {
                    bay_index: bay_b,
                    wait_timer: 0.0,
                    transfer_accum: 0.0,
                    arrived_empty: true,
                },
                round_trips_completed: 0,
            }),
        ));

        // After 9.5 seconds: still waiting in Market bay.
        for _ in 0..570 {
            sim_b.update(&mut graph, &mut logistics_b, dt);
        }
        assert!(matches!(
            sim_b.vehicles[0].as_truck().unwrap().phase,
            TruckPhase::UnloadingAtDestination {
                arrived_empty: true,
                ..
            }
        ));

        // After 10.5 seconds total: departed back to Source.
        for _ in 0..60 {
            sim_b.update(&mut graph, &mut logistics_b, dt);
        }
        let truck_b = sim_b.vehicles[0].as_truck().unwrap();
        assert_eq!(truck_b.phase, TruckPhase::HeadingToSource);
        assert_eq!(logistics_b.destination().total_delivered, 0);
    }

    fn assert_grid_4x4_100_vehicles_and_circle_logistics_deterministic(lanes_per_direction: usize) {
        let mut graph_a = RoadGraph::new_grid(4, 4, 95.0, lanes_per_direction);
        let mut logistics_a = LogisticsWorld::new_farm_and_market(&graph_a);
        let mut sim_a = TrafficSimulation::new(0x5452_4146_4649_4331);
        sim_a.spawn_mixed_fleet(&graph_a, &mut logistics_a, 12, 88);
        assert_eq!(sim_a.vehicles.len(), 100);
        assert!(sim_a
            .vehicles
            .iter()
            .filter(|v| v.is_on_road())
            .all(|v| v.lane_index < lanes_per_direction));

        let mut graph_b = RoadGraph::new_grid(4, 4, 95.0, lanes_per_direction);
        let mut logistics_b = LogisticsWorld::new_farm_and_market(&graph_b);
        let mut sim_b = TrafficSimulation::new(0x5452_4146_4649_4331);
        sim_b.spawn_mixed_fleet(&graph_b, &mut logistics_b, 12, 88);

        let dt = 1.0 / 60.0;
        // Simulate 40 seconds so trucks complete real Farm <-> Market deliveries across the 4x4 grid.
        for _ in 0..2400 {
            sim_a.update(&mut graph_a, &mut logistics_a, dt);
            sim_b.update(&mut graph_b, &mut logistics_b, dt);
        }

        // Bit-for-bit determinism across runs.
        assert_eq!(sim_a.total_trips_completed, sim_b.total_trips_completed);
        assert_eq!(
            logistics_a.destination().total_delivered,
            logistics_b.destination().total_delivered
        );
        for (va, vb) in sim_a.vehicles.iter().zip(sim_b.vehicles.iter()) {
            assert_eq!(va.road_id, vb.road_id);
            assert_eq!(va.lane_index, vb.lane_index);
            assert_eq!(
                va.distance_along_road.to_bits(),
                vb.distance_along_road.to_bits()
            );
            assert_eq!(va.current_speed.to_bits(), vb.current_speed.to_bits());
        }

        // Verify Circle shapes were actually produced at the Farm and delivered to the Market.
        assert!(
            logistics_a.destination().total_delivered > 0,
            "Expected trucks to deliver circles to the Market ({lanes_per_direction}-lane grid)"
        );
        assert!(
            sim_a.truck_summary().total_round_trips > 0,
            "Expected trucks to complete round trips ({lanes_per_direction}-lane grid)"
        );

        // Verify zero same-lane overlaps among active on-road vehicles.
        sim_a.rebuild_lane_buckets(&graph_a);
        for bucket in &sim_a.lane_buckets {
            for pair in bucket.windows(2) {
                let rear = &sim_a.vehicles[pair[0].1];
                let front = &sim_a.vehicles[pair[1].1];
                let rear_front = rear.distance_along_road + rear.length * 0.5;
                let front_rear = front.distance_along_road - front.length * 0.5;
                assert!(
                    rear_front <= front_rear + 0.05,
                    "Overlap detected on road {} lane {}: rear_front={rear_front}, front_rear={front_rear}",
                    rear.road_id,
                    rear.lane_index
                );
            }
        }
    }

    #[test]
    fn grid_4x4_single_lane_with_100_vehicles_and_circle_logistics_delivers() {
        assert_grid_4x4_100_vehicles_and_circle_logistics_deterministic(1);
    }

    #[test]
    fn grid_4x4_with_100_vehicles_and_circle_logistics_is_deterministic_and_delivers() {
        assert_grid_4x4_100_vehicles_and_circle_logistics_deterministic(2);
    }

    #[test]
    fn mixed_single_and_multi_lane_edges_with_logistics_simulate_cleanly() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        // Simulate a future per-edge upgrade by adding a 2-lane edge between interior nodes.
        let upgraded_id = graph.add_directed_road(5, 6, 2, graph.lane_width);
        assert_eq!(graph.edges[upgraded_id].lanes.len(), 2);

        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let mut sim = TrafficSimulation::new(12345);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 12, 88);

        let dt = 1.0 / 60.0;
        for _ in 0..2400 {
            sim.update(&mut graph, &mut logistics, dt);
        }

        assert!(logistics.destination().total_delivered > 0);
        for v in &sim.vehicles {
            if v.is_on_road() {
                assert!(v.lane_index < graph.edges[v.road_id].lanes.len());
                assert!(v.distance_along_road.is_finite());
            }
        }

        sim.rebuild_lane_buckets(&graph);
        for bucket in &sim.lane_buckets {
            for pair in bucket.windows(2) {
                let rear = &sim.vehicles[pair[0].1];
                let front = &sim.vehicles[pair[1].1];
                let rear_front = rear.distance_along_road + rear.length * 0.5;
                let front_rear = front.distance_along_road - front.length * 0.5;
                assert!(rear_front <= front_rear + 0.05);
            }
        }
    }

    #[test]
    fn single_truck_completes_multiple_round_trips_between_farm_and_market() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let mut sim = TrafficSimulation::new(0x5452_4146_4649_4331);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 1, 0);
        assert_eq!(sim.vehicles.len(), 1);

        let dt = 1.0 / 60.0;
        // 400 simulated seconds -> enough for at least 2 full Farm <-> Market round trips
        // including physical driveway, courtyard bay parking, and all-way stop waits.
        for _ in 0..(400 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
        }

        let truck = sim.vehicles[0].as_truck().unwrap();
        assert!(
            truck.round_trips_completed >= 2,
            "Expected at least 2 full round trips, got {}",
            truck.round_trips_completed
        );
        assert!(
            logistics.destination().total_delivered >= 10,
            "Expected at least 10 circles delivered across round trips, got {}",
            logistics.destination().total_delivered
        );
    }

    #[test]
    fn purchasing_route_trucks_spawns_into_bays_and_falls_back_to_road() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        logistics.credits = 2000;
        let mut sim = TrafficSimulation::new(99);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 1, 0);
        assert_eq!(logistics.source().bays.len(), 1);
        assert_eq!(logistics.source().occupied_bays(), 1);
        assert_eq!(sim.trucks_on_route(logistics.source_id, logistics.dest_id), 1);

        // Single Level 1 bay is occupied, so Truck #2 spawns cleanly on an approach road.
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut logistics, 0));
        assert_eq!(sim.trucks_on_route(logistics.source_id, logistics.dest_id), 2);
        assert!(sim.vehicles[1].is_on_road());
        assert_eq!(
            sim.vehicles[1].as_truck().unwrap().phase,
            TruckPhase::HeadingToSource
        );

        // Upgrading Farm to 2 bays lets Truck #3 spawn directly into the newly opened bay.
        assert!(logistics.buy_upgrade(
            logistics.source_id,
            crate::logistics::NodeUpgradeKind::AddBay,
            &mut graph
        ));
        assert_eq!(logistics.source().bays.len(), 2);
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut logistics, 0));
        assert_eq!(logistics.source().occupied_bays(), 2);
        assert!(!sim.vehicles[2].is_on_road());
    }

    #[test]
    fn organic_map_with_truck_and_ambient_delivers_deterministically() {
        let seed = crate::road_graph::hash_seed("harbor-7");
        let mut graph_a = RoadGraph::new_organic(seed, 1);
        let mut logistics_a = LogisticsWorld::new_farm_and_market(&graph_a);
        let mut sim_a = TrafficSimulation::new(seed ^ 0x9E37_79B9_7F4A_7C15);
        sim_a.spawn_mixed_fleet(&graph_a, &mut logistics_a, 1, 18);

        let mut graph_b = RoadGraph::new_organic(seed, 1);
        let mut logistics_b = LogisticsWorld::new_farm_and_market(&graph_b);
        let mut sim_b = TrafficSimulation::new(seed ^ 0x9E37_79B9_7F4A_7C15);
        sim_b.spawn_mixed_fleet(&graph_b, &mut logistics_b, 1, 18);

        let dt = 1.0 / 60.0;
        for _ in 0..(240 * 60) {
            sim_a.update(&mut graph_a, &mut logistics_a, dt);
            sim_b.update(&mut graph_b, &mut logistics_b, dt);
        }

        assert_eq!(sim_a.total_trips_completed, sim_b.total_trips_completed);
        assert_eq!(
            logistics_a.destination().total_delivered,
            logistics_b.destination().total_delivered
        );
        assert!(
            logistics_a.destination().total_delivered >= 5,
            "Expected deliveries on procedural curvy map, got {}",
            logistics_a.destination().total_delivered
        );
        for (va, vb) in sim_a.vehicles.iter().zip(sim_b.vehicles.iter()) {
            assert_eq!(va.road_id, vb.road_id);
            assert_eq!(
                va.distance_along_road.to_bits(),
                vb.distance_along_road.to_bits()
            );
            let pose = sim_a.vehicle_pose(&graph_a, &logistics_a, va);
            assert!(pose.position.x.is_finite() && pose.position.y.is_finite());
        }
    }

    #[test]
    fn vehicle_animation_circles_around_roundabout_without_crossing_center_island() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        // Convert interior node #5 from StopSign -> TrafficLight -> Roundabout
        graph.cycle_intersection_rule(5);
        let rule = graph.cycle_intersection_rule(5).unwrap();
        let inner_r = match rule {
            TrafficRule::Roundabout { inner_radius } => inner_radius,
            other => panic!("Expected Roundabout on node 5, got {other:?}"),
        };
        let node5_pos = graph.nodes[5].position;
        let node5_r = graph.nodes[5].radius;
        assert!(node5_r > graph.nodes[0].radius + 2.0);

        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);

        let in_road = graph
            .edges
            .iter()
            .find(|e| e.start_node == 4 && e.end_node == 5)
            .unwrap()
            .id;
        let left_road = graph
            .edges
            .iter()
            .find(|e| e.start_node == 5 && e.end_node == 6)
            .unwrap()
            .id;
        let straight_road = graph
            .edges
            .iter()
            .find(|e| e.start_node == 5 && e.end_node == 9)
            .unwrap()
            .id;

        for (label, out_road) in [("LeftTurn", left_road), ("Straight", straight_road)] {
            graph.nodes[5].occupancy = crate::road_graph::IntersectionOccupancy::default();
            let mut sim = TrafficSimulation::new(99);
            let mut veh = make_test_vehicle(0, in_road, 45.0, 14.0, VehicleRole::Ambient);
            veh.next_route = Some((out_road, 0));
            sim.vehicles.push(veh);

            let dt = 1.0 / 60.0;
            let mut prev_pose = sim.vehicle_pose(&graph, &logistics, &sim.vehicles[0]);
            let mut min_dist_to_center = f32::INFINITY;
            let mut entered_roundabout = false;
            let mut exited_roundabout = false;
            let mut max_frame_step = 0.0f32;
            let mut max_heading_step_deg = 0.0f32;

            for _ in 0..360 {
                sim.update(&mut graph, &mut logistics, dt);
                let v = &sim.vehicles[0];
                let pose = sim.vehicle_pose(&graph, &logistics, v);
                let dist_c = pose.position.distance(node5_pos);

                if dist_c <= node5_r + 0.5 {
                    entered_roundabout = true;
                    min_dist_to_center = min_dist_to_center.min(dist_c);
                    assert!(
                        dist_c > inner_r + 0.8 + 0.5,
                        "{label}: car clipped roundabout center island! dist={dist_c}, island_curb={}",
                        inner_r + 0.8
                    );
                } else if entered_roundabout
                    && v.road_id == out_road
                    && v.distance_along_road > node5_r + 2.0
                {
                    exited_roundabout = true;
                }

                let step = pose.position.distance(prev_pose.position);
                max_frame_step = max_frame_step.max(step);
                let dot = prev_pose.heading.dot(pose.heading).clamp(-1.0, 1.0);
                let angle_deg = dot.acos().to_degrees();
                max_heading_step_deg = max_heading_step_deg.max(angle_deg);

                prev_pose = pose;
                if exited_roundabout {
                    break;
                }
            }

            assert!(entered_roundabout, "{label}: vehicle never entered roundabout");
            assert!(exited_roundabout, "{label}: vehicle never exited roundabout");
            assert!(
                min_dist_to_center > inner_r + 1.3 && min_dist_to_center < node5_r,
                "{label}: unexpected radial track min={min_dist_to_center}, outer={node5_r}"
            );
            assert!(
                max_frame_step < 0.35,
                "{label}: position jump detected: {max_frame_step} m/frame"
            );
            assert!(
                max_heading_step_deg < 4.5,
                "{label}: heading snap detected: {max_heading_step_deg} deg/frame"
            );
        }
    }

    #[test]
    fn mixed_fleet_and_trucks_navigate_multiple_roundabouts_without_deadlock() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        // Cycle StopSign -> TrafficLight -> Roundabout on all 4 interior nodes.
        for node_id in [5usize, 6, 9, 10] {
            graph.cycle_intersection_rule(node_id);
            graph.cycle_intersection_rule(node_id);
        }
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let mut sim = TrafficSimulation::new(0x5452_4146_4649_4331);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 8, 40);

        let dt = 1.0 / 60.0;
        for _ in 0..(65 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
            for v in &sim.vehicles {
                if v.is_on_road() {
                    let pose = sim.vehicle_pose(&graph, &logistics, v);
                    for node_id in [5usize, 6, 9, 10] {
                        let node = &graph.nodes[node_id];
                        let TrafficRule::Roundabout { inner_radius } = node.rule else {
                            unreachable!();
                        };
                        let dist_c = pose.position.distance(node.position);
                        assert!(
                            dist_c > inner_radius + 0.8 + 0.3,
                            "Vehicle {} penetrated roundabout #{node_id} center island: dist={dist_c}",
                            v.id
                        );
                    }
                }
            }
        }

        assert!(
            logistics.destination().total_delivered > 0,
            "Expected deliveries through roundabout network"
        );
    }

    #[test]
    fn organic_map_vehicles_clear_roundabout_islands_across_all_roundabout_nodes() {
        let seed = crate::road_graph::hash_seed("riverbend-12");
        let mut graph = RoadGraph::new_organic(seed, 1);
        // Ensure at least one roundabout exists and verify no vehicle cuts across any roundabout island.
        if !graph
            .nodes
            .iter()
            .any(|n| matches!(n.rule, TrafficRule::Roundabout { .. }))
        {
            while !matches!(graph.nodes[0].rule, TrafficRule::Roundabout { .. }) {
                graph.cycle_intersection_rule(0);
            }
        }
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let mut sim = TrafficSimulation::new(seed ^ 0x1234_5678);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 4, 24);

        let dt = 1.0 / 60.0;
        for _ in 0..(45 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
            for v in &sim.vehicles {
                if v.is_on_road() {
                    let pose = sim.vehicle_pose(&graph, &logistics, v);
                    for node in &graph.nodes {
                        if let TrafficRule::Roundabout { inner_radius } = node.rule {
                            assert!(
                                node.radius > node.base_radius + 2.0,
                                "Organic roundabout node {} not enlarged",
                                node.id
                            );
                            let dist_c = pose.position.distance(node.position);
                            assert!(
                                dist_c > inner_radius + 0.8 + 0.3,
                                "Vehicle {} clipped organic roundabout #{} island: dist={dist_c}",
                                v.id,
                                node.id
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn truck_physically_drives_into_structure_parks_in_bay_and_exits_smoothly() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let dest_id = logistics.dest_id;
        let dest_host = logistics.facilities[dest_id].host_node;
        let in_road = graph.nodes[dest_host].incoming_roads[0];
        let dw_len = logistics.facilities[dest_id].driveway_length();

        let mut sim = TrafficSimulation::new(77);
        let mut truck = make_test_vehicle(
            0,
            in_road,
            65.0,
            12.0,
            VehicleRole::DeliveryTruck(TruckState {
                source_id: logistics.source_id,
                dest_id,
                commodity: CommodityKind::Circle,
                cargo: 3,
                max_load: TRUCK_MAX_LOAD,
                phase: TruckPhase::HeadingToDestination,
                round_trips_completed: 0,
            }),
        );
        truck.length = TRUCK_LENGTH;
        truck.width = TRUCK_WIDTH;
        truck.target_speed = TRUCK_TARGET_SPEED;
        sim.vehicles.push(truck);

        let dt = 1.0 / 60.0;
        let mut prev_pose = sim.vehicle_pose(&graph, &logistics, &sim.vehicles[0]);
        let mut saw_entering_inside_structure = false;
        let mut saw_parked_in_bay = false;
        let mut saw_exiting_drive = false;
        let mut returned_to_road = false;

        for _ in 0..(40 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
            let v = &sim.vehicles[0];
            let pose = sim.vehicle_pose(&graph, &logistics, v);

            let step = pose.position.distance(prev_pose.position);
            let dot = pose.heading.dot(prev_pose.heading).clamp(-1.0, 1.0);
            let heading_deg = dot.acos().to_degrees();
            assert!(step < 0.35, "Pose jump during facility maneuver: {step}");
            assert!(
                heading_deg < 6.0,
                "Heading snap during facility maneuver: {heading_deg} deg/frame"
            );
            prev_pose = pose;

            match v.facility_drive {
                Some(FacilityDrive::Entering {
                    facility_id,
                    dist,
                    ..
                }) if facility_id == dest_id && dist >= dw_len + 2.0 => {
                    saw_entering_inside_structure = true;
                }
                Some(FacilityDrive::Exiting { facility_id, .. }) if facility_id == dest_id => {
                    saw_exiting_drive = true;
                }
                None if v.is_on_road() && saw_exiting_drive => {
                    returned_to_road = true;
                    break;
                }
                None if !v.is_on_road() => {
                    let t = v.as_truck().unwrap();
                    if let TruckPhase::UnloadingAtDestination { bay_index, .. } = t.phase {
                        let bay = &logistics.facilities[dest_id].bays[bay_index];
                        assert!(
                            pose.position.distance(bay.world_pos) < 0.25,
                            "Docked truck off bay center: {:?}",
                            pose.position - bay.world_pos
                        );
                        assert!(
                            pose.heading.dot(bay.heading) > 0.995,
                            "Docked truck misaligned with bay heading"
                        );
                        saw_parked_in_bay = true;
                    }
                }
                _ => {}
            }
        }

        assert!(
            saw_entering_inside_structure,
            "Expected truck to physically drive past the gate inside the facility structure"
        );
        assert!(
            saw_parked_in_bay,
            "Expected truck to park squarely inside bay stall to unload"
        );
        assert!(
            saw_exiting_drive && returned_to_road,
            "Expected truck to exit via internal loop and driveway back onto road network"
        );
        assert_eq!(logistics.destination().total_delivered, 3);
    }

    #[test]
    fn multiple_trucks_queue_on_driveway_and_clear_roundabout_host_node() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let dest_id = logistics.dest_id;
        let dest_host = logistics.facilities[dest_id].host_node;

        // Convert the destination facility's host intersection to a Roundabout (Stop -> Signal -> Roundabout).
        graph.cycle_intersection_rule(dest_host);
        let rule = graph.cycle_intersection_rule(dest_host).unwrap();
        let inner_r = match rule {
            TrafficRule::Roundabout { inner_radius } => inner_radius,
            other => panic!("Expected Roundabout at host node {dest_host}, got {other:?}"),
        };
        let host_pos = graph.nodes[dest_host].position;
        let host_r = graph.nodes[dest_host].radius;

        let in_roads = &graph.nodes[dest_host].incoming_roads;
        assert!(in_roads.len() >= 2);

        let mut sim = TrafficSimulation::new(1234);
        for (i, (&in_road, cargo)) in in_roads.iter().take(2).zip([5u32, 2u32]).enumerate() {
            let mut truck = make_test_vehicle(
                i,
                in_road,
                if i == 0 { 68.0 } else { 52.0 },
                11.0,
                VehicleRole::DeliveryTruck(TruckState {
                    source_id: logistics.source_id,
                    dest_id,
                    commodity: CommodityKind::Circle,
                    cargo,
                    max_load: TRUCK_MAX_LOAD,
                    phase: TruckPhase::HeadingToDestination,
                    round_trips_completed: 0,
                }),
            );
            truck.length = TRUCK_LENGTH;
            truck.width = TRUCK_WIDTH;
            truck.target_speed = TRUCK_TARGET_SPEED;
            sim.vehicles.push(truck);
        }

        let dt = 1.0 / 60.0;
        let mut saw_unassigned_wait = false;

        for _ in 0..(45 * 60) {
            sim.update(&mut graph, &mut logistics, dt);

            let p0 = sim.vehicle_pose(&graph, &logistics, &sim.vehicles[0]);
            let p1 = sim.vehicle_pose(&graph, &logistics, &sim.vehicles[1]);
            let sep = p0.position.distance(p1.position);
            assert!(
                sep >= 7.2,
                "Trucks overlapped while approaching/maneuvering at facility: sep={sep}"
            );

            for v in &sim.vehicles {
                let pose = sim.vehicle_pose(&graph, &logistics, v);
                let dist_host = pose.position.distance(host_pos);
                let in_hub = v.is_on_road()
                    || matches!(
                        v.facility_drive,
                        Some(FacilityDrive::Entering { dist, .. }) if dist < host_r - 0.1
                    )
                    || matches!(
                        v.facility_drive,
                        Some(FacilityDrive::Exiting { dist, .. })
                            if dist > logistics.facilities[dest_id].outbound_total_length(0) - host_r + 0.1
                    );
                if in_hub && dist_host < host_r + 0.2 {
                    assert!(
                        dist_host > inner_r + 0.8 + 0.2,
                        "Truck {} clipped host roundabout island during facility entry/exit: dist={dist_host}",
                        v.id
                    );
                }
            }

            if matches!(
                sim.vehicles[1].facility_drive,
                Some(FacilityDrive::Entering { bay_index: None, .. })
            ) {
                saw_unassigned_wait = true;
            }
        }

        assert!(
            saw_unassigned_wait,
            "Expected second truck to wait in driveway without a bay while Level 1 bay was occupied"
        );
        assert_eq!(
            logistics.destination().total_delivered,
            7,
            "Expected both trucks to sequentially park, unload, and depart"
        );
    }

    #[test]
    fn organic_map_city_with_circle_and_square_routes_delivers_both_commodities() {
        let seed = crate::road_graph::hash_seed("harbor-7");
        let mut graph = RoadGraph::new_organic(seed, 1);
        let mut logistics = LogisticsWorld::new_city(&graph);
        let mut sim = TrafficSimulation::new(seed ^ 0x5452_4146_4649_4331);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 2, 0);

        assert_eq!(sim.vehicles.len(), 2);
        assert_eq!(
            sim.truck_summary_for_commodity(CommodityKind::Circle)
                .total_trucks,
            1
        );
        assert_eq!(
            sim.truck_summary_for_commodity(CommodityKind::Square)
                .total_trucks,
            1
        );

        let dt = 1.0 / 60.0;
        for _ in 0..(240 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
        }

        assert!(
            logistics.destination().total_delivered >= 4,
            "Expected Circle Market deliveries, got {}",
            logistics.destination().total_delivered
        );
        assert!(
            logistics.square_destination().unwrap().total_delivered >= 4,
            "Expected Train Station Square deliveries, got {}",
            logistics.square_destination().unwrap().total_delivered
        );
        assert!(
            sim.truck_summary_for_commodity(CommodityKind::Circle)
                .total_round_trips
                >= 1
        );
        assert!(
            sim.truck_summary_for_commodity(CommodityKind::Square)
                .total_round_trips
                >= 1
        );
    }
}
