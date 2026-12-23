//! 1D lane-bound vehicle representation, Intelligent Driver Model (IDM-lite)
//! traffic simulation, and Source-to-Destination delivery truck logistics.
//!
//! No 2D rigid-body physics or polygon collision checks are performed: all
//! spacing, braking, and intersection negotiations occur in 1D lane coordinates
//! along [`RoadGraph`] edges, while docked trucks occupy discrete facility bays.

use macroquad::math::Vec2;

use crate::logistics::{
    BayActivity, CommodityKind, FacilityId, FacilityKind, LogisticsWorld, QueuedTruckSpawn,
    RouteDirection, RouteId, TruckType, BAY_STALL_EXIT_CLEARANCE, BAY_TIMEOUT_SECONDS,
};
pub use crate::road_graph::DeterministicRng;
use crate::road_graph::{
    roundabout_turn_length, sample_hermite_turn, sample_roundabout_turn, ApproachClearance,
    LaneIndex, NodeId, RoadGraph, RoadId, RoundaboutArcGeometry, RoundaboutCurve,
    RoundaboutTurnParams, SplineSample, TrafficRule,
};
#[cfg(test)]
use crate::road_graph::YieldArm;

const ROUNDABOUT_SPEED_2D: f32 = 9.0;
const ROUNDABOUT_APPROACH_DECEL_DIST: f32 = 20.0;
const ROUNDABOUT_COURTESY_WAIT_SECONDS: f32 = 4.5;
const ROUNDABOUT_CLAIM_DIST: f32 = 6.5;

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

pub const DEFAULT_TRUCK_SPEED: f32 = 13.8;
pub const MIN_TRUCK_SPEED: f32 = 2.0;
pub const MAX_TRUCK_SPEED: f32 = 30.0;

/// Clamps a configured truck speed into valid finite `[MIN_TRUCK_SPEED, MAX_TRUCK_SPEED]` bounds.
#[inline]
pub fn clamp_truck_speed(speed: f32) -> f32 {
    if speed.is_finite() {
        speed.clamp(MIN_TRUCK_SPEED, MAX_TRUCK_SPEED)
    } else {
        DEFAULT_TRUCK_SPEED
    }
}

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
    pub truck_type: TruckType,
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

#[derive(Clone, Copy, Debug)]
struct RoundaboutOccupant {
    veh_idx: usize,
    node_id: NodeId,
    entry_road: Option<(RoadId, LaneIndex)>,
    entry_facility: Option<FacilityId>,
    exit_road: Option<(RoadId, LaneIndex)>,
    exit_facility: Option<FacilityId>,
    inside_curve: bool,
    u: f32,
    path_len: f32,
    dist_before_entry: f32,
    dist_after_exit: f32,
    theta: f32,
    r_curr: f32,
    geom: RoundaboutArcGeometry,
    speed_2d: f32,
    length: f32,
    width: f32,
}

#[derive(Clone, Copy, Debug)]
struct RoundaboutWaiter {
    veh_idx: usize,
    node_id: NodeId,
    theta_in: f32,
    stop_wait_time: f32,
    downstream_has_room: bool,
    dist_to_stop: f32,
}

#[derive(Clone, Copy, Debug)]
struct ClaimCandidate {
    veh_idx: usize,
    veh_id: usize,
    is_facility_exit: bool,
    node_id: NodeId,
    approach_dir: Vec2,
    stop_wait_time: f32,
    dist_to_stop: f32,
    downstream_has_room: bool,
    speed: f32,
    target_speed: f32,
    length: f32,
    width: f32,
    entry_road: Option<(RoadId, LaneIndex)>,
    entry_facility: Option<FacilityId>,
    rb_params: Option<RoundaboutTurnParams>,
}

/// Deterministic 1D traffic & logistics simulation manager.
pub struct TrafficSimulation {
    pub vehicles: Vec<Vehicle>,
    pub idm: IdmParams,
    pub tick_count: u64,
    pub total_trips_completed: u64,
    pub truck_speed: f32,
    rng: DeterministicRng,
    /// Flattened `(road_id, lane_index) -> sorted list of (distance, vehicle_idx)` rebuilt each tick.
    lane_offsets: Vec<usize>,
    lane_buckets: Vec<Vec<(f32, usize)>>,
    /// Scratch buffers reused across ticks to avoid per-frame heap allocations.
    accelerations: Vec<f32>,
    max_safe_advances: Vec<f32>,
    stop_line_caps: Vec<Option<f32>>,
    rb_occupants: Vec<RoundaboutOccupant>,
    rb_waiters: Vec<RoundaboutWaiter>,
    claim_candidates: Vec<ClaimCandidate>,
    just_merged_from_exit: Vec<bool>,
}

impl TrafficSimulation {
    pub fn new(seed: u64) -> Self {
        Self {
            vehicles: Vec::new(),
            idm: IdmParams::default(),
            tick_count: 0,
            total_trips_completed: 0,
            truck_speed: DEFAULT_TRUCK_SPEED,
            rng: DeterministicRng::new(seed),
            lane_offsets: Vec::new(),
            lane_buckets: Vec::new(),
            accelerations: Vec::new(),
            max_safe_advances: Vec::new(),
            stop_line_caps: Vec::new(),
            rb_occupants: Vec::new(),
            rb_waiters: Vec::new(),
            claim_candidates: Vec::new(),
            just_merged_from_exit: Vec::new(),
        }
    }

    #[inline]
    pub fn rng_state(&self) -> u64 {
        self.rng.state()
    }

    /// Updates the configured delivery truck target speed live for both existing and future trucks.
    pub fn set_truck_speed(&mut self, speed: f32) {
        let clamped = clamp_truck_speed(speed);
        self.truck_speed = clamped;
        for v in &mut self.vehicles {
            if matches!(v.role, VehicleRole::DeliveryTruck(_)) {
                v.target_speed = clamped;
            }
        }
    }

    /// Spawns a mixed fleet of `truck_count` delivery trucks (doing Source <-> Destination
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
        for fac in &mut logistics.facilities {
            fac.spawn_queue.clear();
            fac.prefer_spawn_queue = true;
        }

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
                let truck_type = route.truck_type;
                if let Some(bay_idx) =
                    logistics.facilities[source_id].claim_free_bay(next_id, BayActivity::Loading)
                {
                    self.vehicles.push(Vehicle {
                        id: next_id,
                        road_id: 0,
                        lane_index: 0,
                        distance_along_road: 0.0,
                        current_speed: 0.0,
                        length: truck_type.length(),
                        width: truck_type.width(),
                        target_speed: self.truck_speed,
                        color: truck_type.chassis_color(),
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
                            truck_type,
                            cargo: 0,
                            max_load: truck_type.capacity(),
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
                    let truck_type = route.truck_type;
                    let max_load = truck_type.capacity();

                    // Alternate initial road trucks between heading to Destination (with cargo)
                    // and heading back to Source (empty) for immediate visual activity.
                    let heading_to_dest = (trucks_spawned_on_road / route_count) % 2 == 0;
                    let phase = if heading_to_dest {
                        TruckPhase::HeadingToDestination
                    } else {
                        TruckPhase::HeadingToSource
                    };
                    let initial_cargo = if heading_to_dest {
                        1 + (trucks_spawned_on_road as u32 % max_load.max(1))
                    } else {
                        0
                    };
                    let target_fid = if heading_to_dest { dest_id } else { source_id };
                    let target_speed = self.truck_speed;
                    let initial_speed =
                        (target_speed * self.rng.range_f32(0.45, 0.8)).min(target_speed);
                    let next_route = if graph.edges[road_id].end_node
                        == logistics.facilities[target_fid].host_node
                    {
                        None
                    } else {
                        self.choose_truck_route(
                            graph, logistics, road_id, lane_index, source_id, dest_id, target_fid,
                        )
                    };

                    self.vehicles.push(Vehicle {
                        id: next_id,
                        road_id,
                        lane_index,
                        distance_along_road: dist,
                        current_speed: initial_speed,
                        length: truck_type.length(),
                        width: truck_type.width(),
                        target_speed,
                        color: truck_type.chassis_color(),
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
                            truck_type,
                            cargo: initial_cargo,
                            max_load,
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

        // Drain any facility spawn queues whose bays are already free before early-returning
        // when no active vehicles are yet on the map.
        self.process_facility_spawn_queues(graph, logistics, false);

        if self.vehicles.is_empty() {
            return;
        }

        // 2. Rebuild per-(road, lane) sorted spatial index for active on-road vehicles.
        self.rebuild_lane_buckets(graph);

        // 3. Process docked trucks (Source loading/10s timeout, Destination unloading/10s empty wait,
        //    and starting bay exit onto the facility exit loop).
        self.update_docked_trucks(graph, logistics, dt);

        // 4. Advance trucks entering facility driveways and parking into bays (fairly alternating
        //    any newly freed bay between waiting entering trucks and facility spawn queues).
        self.rebuild_roundabout_occupants(graph, logistics);
        self.process_facility_spawn_queues(graph, logistics, true);
        self.update_facility_entering(graph, logistics, dt);

        // 5. Update wait timers, snapshot roundabout occupants/waiters, and grant intersection
        //    clearances fairly across both road vehicles and exiting facility trucks.
        let n = self.vehicles.len();
        self.just_merged_from_exit.resize(n, false);
        self.just_merged_from_exit.fill(false);
        self.resolve_intersection_claims(graph, logistics, dt);

        // 6. Advance trucks exiting facility bays & driveways, merging onto roads when ready.
        let merged_onto_road = self.update_facility_exiting(graph, logistics, dt);

        // Ensure buckets and roundabout snapshot remain fresh if any trucks merged onto roads.
        if merged_onto_road {
            for bucket in &mut self.lane_buckets {
                if bucket.len() > 1 {
                    bucket.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                }
            }
            self.rebuild_roundabout_occupants(graph, logistics);
        }

        self.accelerations.resize(n, 0.0);
        self.max_safe_advances.resize(n, f32::INFINITY);
        self.stop_line_caps.resize(n, None);

        // 7. Evaluate IDM-lite car-following (plus 2D roundabout ring physics) and intersection holding.
        for idx in 0..n {
            if !self.vehicles[idx].is_on_road() || self.just_merged_from_exit[idx] {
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
            let end_node_id = graph.edges[road_id].end_node;
            let arriving_at_target_facility = target_facility
                .filter(|&fid| logistics.facilities[fid].host_node == end_node_id);

            let veh_id = self.vehicles[idx].id;
            let dist = self.vehicles[idx].distance_along_road;
            let speed = self.vehicles[idx].current_speed;
            let length = self.vehicles[idx].length;
            let width = self.vehicles[idx].width;
            let target_speed = self.vehicles[idx].target_speed;
            let next_route = self.vehicles[idx].next_route;

            let edge = &graph.edges[road_id];
            let start_node_id = edge.start_node;
            let start_node_radius = graph.nodes[start_node_id].radius;
            let end_node_radius = graph.nodes[end_node_id].radius;
            let lane_speed_limit = edge.lanes[lane_index].speed_limit;
            let is_truck = matches!(self.vehicles[idx].role, VehicleRole::DeliveryTruck(_));
            let base_desired_speed = if is_truck {
                target_speed
            } else {
                target_speed.min(lane_speed_limit)
            };
            let mut desired_speed = base_desired_speed;

            let start_is_rb = matches!(graph.nodes[start_node_id].rule, TrafficRule::Roundabout { .. });
            let end_is_rb = matches!(graph.nodes[end_node_id].rule, TrafficRule::Roundabout { .. });

            let start_rb_params = if start_is_rb && dist < start_node_radius {
                if let Some((prev_road, prev_lane)) = self.vehicles[idx].prev_route {
                    Self::roundabout_params_for_transition(
                        graph, prev_road, prev_lane, road_id, lane_index,
                    )
                } else if let Some((fid, _)) = self.vehicles[idx].prev_facility_exit {
                    Self::roundabout_params_for_facility_exit(
                        graph, logistics, fid, road_id, lane_index,
                    )
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(params) = start_rb_params {
                let path_len = roundabout_turn_length(params);
                let span_1d = 2.0 * start_node_radius;
                let rb_min = 3.2f32.min(base_desired_speed);
                let v_1d =
                    (ROUNDABOUT_SPEED_2D * span_1d / path_len).clamp(rb_min, base_desired_speed);
                desired_speed = desired_speed.min(v_1d);
            }

            let entry_d = (edge.length() - end_node_radius).max(0.0);
            let end_rb_params = if end_is_rb {
                if let Some((next_road, next_lane)) = next_route {
                    Self::roundabout_params_for_transition(
                        graph, road_id, lane_index, next_road, next_lane,
                    )
                } else if let Some(fid) = arriving_at_target_facility {
                    Self::roundabout_params_for_facility_entry(
                        graph, logistics, road_id, lane_index, fid,
                    )
                } else {
                    None
                }
            } else {
                None
            };

            if dist > entry_d - ROUNDABOUT_APPROACH_DECEL_DIST {
                if let Some(params) = end_rb_params {
                    let path_len = roundabout_turn_length(params);
                    let span_1d = 2.0 * end_node_radius;
                    let rb_min = 3.2f32.min(base_desired_speed);
                    let v_1d = (ROUNDABOUT_SPEED_2D * span_1d / path_len)
                        .clamp(rb_min, base_desired_speed);
                    let blend_span = (ROUNDABOUT_APPROACH_DECEL_DIST - 1.2).max(1.0);
                    let blend =
                        ((dist - (entry_d - ROUNDABOUT_APPROACH_DECEL_DIST)) / blend_span)
                            .clamp(0.0, 1.0);
                    let ramped = base_desired_speed + (v_1d - base_desired_speed) * blend;
                    desired_speed = desired_speed.min(ramped);
                }
            }

            // Determine whether this vehicle is currently traversing a roundabout curve `[entry_d, exit_d]`
            // so IDM spacing, speed, and braking operate in true 2D curvilinear distance.
            let active_rb_ctx = if let Some(params) = start_rb_params {
                let u = (0.5 + 0.5 * (dist / start_node_radius.max(0.1))).clamp(0.5, 1.0);
                let curve = RoundaboutCurve::new(params);
                let path_len = curve.total_length();
                let scale = path_len / (2.0 * start_node_radius).max(0.1);
                Some((
                    start_node_id,
                    params,
                    curve,
                    path_len,
                    u,
                    0.0f32,
                    scale,
                    true,
                    self.vehicles[idx].prev_route,
                    self.vehicles[idx].prev_facility_exit.map(|(f, _)| f),
                    Some((road_id, lane_index)),
                    None,
                ))
            } else if let Some(params) = end_rb_params {
                if dist > entry_d {
                    let u = (0.5 * (dist - entry_d) / end_node_radius.max(0.1)).clamp(0.0, 0.5);
                    let curve = RoundaboutCurve::new(params);
                    let path_len = curve.total_length();
                    let scale = path_len / (2.0 * end_node_radius).max(0.1);
                    Some((
                        end_node_id,
                        params,
                        curve,
                        path_len,
                        u,
                        0.0f32,
                        scale,
                        true,
                        Some((road_id, lane_index)),
                        None,
                        next_route,
                        arriving_at_target_facility,
                    ))
                } else if self.vehicles[idx].claimed_node == Some(end_node_id) {
                    let curve = RoundaboutCurve::new(params);
                    let path_len = curve.total_length();
                    Some((
                        end_node_id,
                        params,
                        curve,
                        path_len,
                        0.0f32,
                        (entry_d - dist).max(0.0),
                        1.0f32,
                        false,
                        Some((road_id, lane_index)),
                        None,
                        next_route,
                        arriving_at_target_facility,
                    ))
                } else {
                    None
                }
            } else {
                None
            };

            let scale_1d_to_2d = active_rb_ctx.as_ref().map_or(1.0, |c| c.6);
            let stop_line_d = edge.stop_line_distance(end_node_radius);
            let front_bumper = dist + length * 0.5;
            let dist_to_stop = stop_line_d - front_bumper;

            // --- Obstacle A: Car immediately ahead (1D road + 2D roundabout ring/exit) ---
            let mut best_obstacle: Option<(f32, f32)> = None; // (gap_in_active_units, speed_in_active_units)
            let mut consider_obstacle = |gap: f32, lead_speed: f32| {
                if best_obstacle.is_none_or(|(bg, _)| gap < bg) {
                    best_obstacle = Some((gap, lead_speed));
                }
            };

            let bucket_idx = self.bucket_index(road_id, lane_index);
            let bucket = &self.lane_buckets[bucket_idx];
            if let Some(pos_in_bucket) = bucket.iter().position(|&(_, vi)| vi == idx) {
                // Find first vehicle ahead on the same road beyond any shared roundabout entry/exit zone.
                let mut found_same_road_lead = false;
                for &(_, lead_idx) in &bucket[(pos_in_bucket + 1)..] {
                    let lead = &self.vehicles[lead_idx];
                    // If both are inside `start_node` roundabout (`d < start_r`), ring physics below tracks true 2D gap.
                    if start_rb_params.is_some() && lead.distance_along_road < start_node_radius {
                        continue;
                    }
                    // If both are past `entry_d` on `end_node` roundabout, ring physics below tracks true 2D gap.
                    if end_is_rb && dist > entry_d && lead.distance_along_road > entry_d {
                        continue;
                    }

                    found_same_road_lead = true;
                    if let Some((_, _, _, path_len, u, _, _, true, _, _, _, _)) = &active_rb_ctx {
                        if start_rb_params.is_some() {
                            // `V` is exiting `start_node` roundabout (`u ∈ [0.5, 1)`), `lead` is past `start_node_radius`.
                            let rem_2d = (1.0 - *u) * *path_len;
                            let dist_past = lead.distance_along_road - start_node_radius;
                            let gap_2d = (rem_2d + dist_past) - 0.5 * (length + lead.length);
                            consider_obstacle(gap_2d, lead.current_speed);
                        } else {
                            // `V` is inside `end_node` roundabout (`u ∈ (0, 0.5]`), `lead` is somehow ahead past `entry_d`.
                            let gap = (lead.distance_along_road - lead.length * 0.5) - front_bumper;
                            consider_obstacle(gap * scale_1d_to_2d, lead.current_speed * scale_1d_to_2d);
                        }
                    } else if end_is_rb && lead.distance_along_road > entry_d {
                        // `V` is approaching `entry_d` (`scale == 1.0`), `lead` is inside `end_node` roundabout: handled by ring check if occupant,
                        // or fallback here via 1D gap if `lead` lacks occupant entry.
                        let lead_rear = lead.distance_along_road - lead.length * 0.5;
                        let gap = lead_rear - front_bumper;
                        consider_obstacle(gap, lead.current_speed);
                    } else {
                        let lead_rear = lead.distance_along_road - lead.length * 0.5;
                        let gap = lead_rear - front_bumper;
                        consider_obstacle(gap, lead.current_speed);
                    }
                    break;
                }

                if !found_same_road_lead {
                    if let Some(fid) = arriving_at_target_facility {
                        if let Some((lead_dist, lead_speed, lead_len)) =
                            self.earliest_entering_past(fid, if end_is_rb { end_node_radius } else { 0.0 })
                        {
                            let gap = if let Some((_, _, _, path_len, u, _, _, true, _, _, _, _)) =
                                &active_rb_ctx
                            {
                                if end_is_rb && dist > entry_d {
                                    let rem_2d = (1.0 - *u) * *path_len;
                                    let dist_past = lead_dist - end_node_radius;
                                    (rem_2d + dist_past) - 0.5 * (length + lead_len)
                                } else {
                                    (edge.length() - front_bumper) + (lead_dist - lead_len * 0.5)
                                }
                            } else if end_is_rb {
                                let params = end_rb_params.unwrap();
                                let path_len = roundabout_turn_length(params);
                                (entry_d - dist) + path_len + (lead_dist - end_node_radius)
                                    - 0.5 * (length + lead_len)
                            } else {
                                (edge.length() - front_bumper) + (lead_dist - lead_len * 0.5)
                            };
                            consider_obstacle(gap, lead_speed);
                        }
                    } else if let Some((next_road, next_lane)) = next_route {
                        let next_bucket =
                            &self.lane_buckets[self.bucket_index(next_road, next_lane)];
                        for &(_, lead_idx) in next_bucket {
                            if lead_idx == idx {
                                continue;
                            }
                            let lead = &self.vehicles[lead_idx];
                            if end_is_rb && lead.distance_along_road < end_node_radius {
                                // Still inside `end_node` roundabout; tracked by 2D ring check below.
                                continue;
                            }
                            let gap = if let Some((_, _, _, path_len, u, _, _, true, _, _, _, _)) =
                                &active_rb_ctx
                            {
                                if end_is_rb && dist > entry_d {
                                    let rem_2d = (1.0 - *u) * *path_len;
                                    let dist_past = lead.distance_along_road - end_node_radius;
                                    (rem_2d + dist_past) - 0.5 * (length + lead.length)
                                } else {
                                    (edge.length() - front_bumper)
                                        + (lead.distance_along_road - lead.length * 0.5)
                                }
                            } else if end_is_rb {
                                let params = end_rb_params.unwrap();
                                let path_len = roundabout_turn_length(params);
                                (entry_d - dist) + path_len + (lead.distance_along_road - end_node_radius)
                                    - 0.5 * (length + lead.length)
                            } else {
                                (edge.length() - front_bumper)
                                    + (lead.distance_along_road - lead.length * 0.5)
                            };
                            consider_obstacle(gap, lead.current_speed);
                            break;
                        }
                    }
                }
            }

            // Also check 2D roundabout ring obstacles whenever inside or committed to a roundabout.
            if let Some((
                rb_node_id,
                params,
                ref curve,
                path_len,
                u,
                dist_before_entry,
                _,
                inside_curve,
                entry_road,
                entry_facility,
                exit_road,
                exit_facility,
            )) = active_rb_ctx
            {
                let geom = curve.geometry();
                let pose = if inside_curve {
                    curve.sample(u)
                } else {
                    curve.sample(0.0)
                };
                let rel = pose.position - params.center;
                let theta = rel.y.atan2(rel.x);
                let r_curr = rel.length();
                if let Some((ring_gap, ring_speed_2d)) = self.roundabout_ring_obstacle(
                    idx,
                    rb_node_id,
                    geom,
                    u,
                    path_len,
                    dist_before_entry,
                    inside_curve,
                    theta,
                    r_curr,
                    length,
                    width,
                    entry_road,
                    entry_facility,
                    exit_road,
                    exit_facility,
                ) {
                    consider_obstacle(ring_gap, ring_speed_2d);
                }
            }

            let hard_gap_cap = match best_obstacle {
                Some((gap_active, _)) => (gap_active - 0.35).max(0.0) / scale_1d_to_2d,
                None => f32::INFINITY,
            };

            // --- Obstacle B: Upcoming intersection stopping / yield / signal / roundabout clearance ---
            let mut must_hold_at_stop = false;

            if !self.vehicles[idx].intersection_cleared {
                let min_stop_check = if end_is_rb {
                    -(1.2 + length * 0.5)
                } else {
                    -0.75
                };
                let lookahead = 48.0f32.max(speed * 2.5);
                if dist_to_stop > min_stop_check && dist_to_stop < lookahead {
                    let end_rule = graph.nodes[end_node_id].rule;
                    let is_yield_rule = matches!(end_rule, TrafficRule::Yield { .. });
                    let is_yield_priority =
                        is_yield_rule && !end_rule.yield_matches_road(road_id);

                    let downstream_has_room = if let Some(fid) = arriving_at_target_facility {
                        self.downstream_facility_has_room(fid, end_is_rb, end_node_radius, length)
                    } else if let Some((next_road, next_lane)) = next_route {
                        self.downstream_road_has_room(
                            graph,
                            next_road,
                            next_lane,
                            end_is_rb,
                            is_yield_priority,
                            end_node_radius,
                            length,
                            idx,
                        )
                    } else {
                        true
                    };

                    let approach_dir = edge.spline.sample_at_distance(stop_line_d).tangent;
                    let clearance = if !downstream_has_room {
                        ApproachClearance::HoldAtStopLine
                    } else if end_is_rb {
                        if let Some(params) = end_rb_params {
                            let dist_before = (entry_d - dist).max(0.0);
                            let entry_ok = self.is_roundabout_entry_clear(
                                idx,
                                end_node_id,
                                params,
                                Some((road_id, lane_index)),
                                None,
                                speed,
                                length,
                                width,
                                dist_to_stop,
                                dist_before,
                            );
                            let courtesy_yield = dist_to_stop <= 26.0
                                && self.should_courtesy_yield_at_roundabout(
                                    idx,
                                    self.vehicles[idx].stop_wait_time,
                                    params.arc_geometry(),
                                    end_node_id,
                                );
                            if entry_ok && !courtesy_yield {
                                ApproachClearance::Proceed
                            } else {
                                ApproachClearance::HoldAtStopLine
                            }
                        } else {
                            ApproachClearance::Proceed
                        }
                    } else if is_yield_rule {
                        self.evaluate_yield_clearance(
                            graph,
                            logistics,
                            idx,
                            end_node_id,
                            end_rule,
                            Some(road_id),
                            dist_to_stop,
                            speed,
                            target_speed,
                            length,
                        )
                    } else {
                        graph.nodes[end_node_id].evaluate_clearance(
                            approach_dir,
                            veh_id,
                            self.vehicles[idx].stop_wait_time,
                            dist_to_stop,
                        )
                    };

                    if clearance == ApproachClearance::HoldAtStopLine {
                        must_hold_at_stop = true;
                    }
                }
            }

            let accel_car = if scale_1d_to_2d != 1.0 {
                let v_2d = speed * scale_1d_to_2d;
                let des_2d = desired_speed * scale_1d_to_2d;
                self.idm
                    .compute_acceleration(v_2d, des_2d, best_obstacle)
                    / scale_1d_to_2d
            } else {
                self.idm
                    .compute_acceleration(speed, desired_speed, best_obstacle)
            };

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

        // 8. Integrate 1D kinematics and perform deterministic edge-to-edge or edge-to-facility transitions.
        for idx in 0..n {
            if !self.vehicles[idx].is_on_road() || self.just_merged_from_exit[idx] {
                continue;
            }

            let accel = self.accelerations[idx];
            let prev_speed = self.vehicles[idx].current_speed;
            let road_id = self.vehicles[idx].road_id;
            let lane_index = self.vehicles[idx].lane_index;
            let lane_limit = graph.edges[road_id].lanes[lane_index].speed_limit;
            let is_truck = matches!(self.vehicles[idx].role, VehicleRole::DeliveryTruck(_));
            let max_speed = if is_truck {
                self.vehicles[idx].target_speed * 1.1
            } else {
                self.vehicles[idx].target_speed.min(lane_limit) * 1.1
            };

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
                let truck_route_info = self.vehicles[idx]
                    .as_truck()
                    .and_then(|t| t.driving_target_facility().map(|fid| (t.source_id, t.dest_id, fid)));
                let target_facility = truck_route_info.map(|(_, _, fid)| fid);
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

                let chosen = self.vehicles[idx].next_route.or_else(|| match truck_route_info {
                    Some((src_id, dst_id, fid)) => self.choose_truck_route(
                        graph, logistics, road_id, lane_index, src_id, dst_id, fid,
                    ),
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
                        match truck_route_info {
                            Some((src_id, dst_id, fid)) => self.choose_truck_route(
                                graph, logistics, next_road, next_lane, src_id, dst_id, fid,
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

        // Populate bays freed by exiting trucks during step 6 on the very same tick.
        self.process_facility_spawn_queues(graph, logistics, false);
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

    /// Returns `(dist, speed, length)` of the earliest truck on `facility_id`'s inbound driveway
    /// whose center has passed `min_dist`.
    fn earliest_entering_past(
        &self,
        facility_id: FacilityId,
        min_dist: f32,
    ) -> Option<(f32, f32, f32)> {
        let mut best: Option<(f32, f32, f32)> = None;
        for v in &self.vehicles {
            if let Some(FacilityDrive::Entering {
                facility_id: fid,
                dist,
                ..
            }) = v.facility_drive
            {
                if fid == facility_id
                    && dist >= min_dist
                    && best.is_none_or(|(bd, _, _)| dist < bd)
                {
                    best = Some((dist, v.current_speed, v.length));
                }
            }
        }
        best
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
                    let is_processor =
                        logistics.facilities[truck.dest_id].kind == FacilityKind::Processor;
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
                        // Arrived with cargo: unload at Destination, or into finite Processor input
                        // buffer (retrying/timing out cleanly after 10s if buffer remains full).
                        let mut delivered_this_tick = 0u32;
                        if truck.cargo > 0 {
                            if is_processor {
                                let free_cap = dest
                                    .input_slot_for(truck.commodity)
                                    .map_or(0, |slot| {
                                        dest.max_input_inventory
                                            .saturating_sub(dest.input_inventories[slot])
                                    });
                                if free_cap > 0 {
                                    transfer_accum += dest.transfer_rate * dt;
                                    while transfer_accum >= 1.0
                                        && truck.cargo > 0
                                        && delivered_this_tick < free_cap
                                    {
                                        transfer_accum -= 1.0;
                                        truck.cargo -= 1;
                                        delivered_this_tick += 1;
                                    }
                                    if delivered_this_tick > 0 {
                                        wait_timer = 0.0;
                                    } else {
                                        wait_timer += dt;
                                    }
                                } else {
                                    transfer_accum = 0.0;
                                    wait_timer += dt;
                                }
                            } else if dest.commodity == truck.commodity {
                                transfer_accum += dest.transfer_rate * dt;
                                while transfer_accum >= 1.0 && truck.cargo > 0 {
                                    transfer_accum -= 1.0;
                                    truck.cargo -= 1;
                                    delivered_this_tick += 1;
                                }
                            }
                        }

                        if let Some(bay) = dest.bays.get_mut(bay_index) {
                            if is_processor && truck.cargo > 0 && delivered_this_tick == 0 && wait_timer > 0.0 {
                                bay.activity = BayActivity::WaitingEmpty;
                                bay.progress = (wait_timer / BAY_TIMEOUT_SECONDS).clamp(0.0, 1.0);
                            } else {
                                bay.activity = BayActivity::Unloading;
                                bay.progress =
                                    1.0 - (truck.cargo as f32 / truck.max_load.max(1) as f32);
                            }
                        }

                        let done_unloading = truck.cargo == 0
                            || (is_processor && wait_timer >= BAY_TIMEOUT_SECONDS);
                        if done_unloading {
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
                            if is_processor {
                                logistics.deliver_input_to_processor(truck.dest_id, truck.commodity);
                            } else {
                                logistics.deliver_item_to(truck.dest_id);
                            }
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
                    let out_route = self.choose_truck_route_from_node(
                        graph,
                        logistics,
                        host_node,
                        truck.source_id,
                        truck.dest_id,
                        target_fid,
                        None,
                    );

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

    /// Advances trucks entering facility driveways, courtyards, and parking into bays.
    fn update_facility_entering(
        &mut self,
        graph: &mut RoadGraph,
        logistics: &mut LogisticsWorld,
        dt: f32,
    ) {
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
            let width = self.vehicles[idx].width;
            let target_speed = self.vehicles[idx].target_speed;

            let host_node = logistics.facilities[facility_id].host_node;
            let host_r = graph.nodes[host_node].radius;
            let host_is_rb = matches!(graph.nodes[host_node].rule, TrafficRule::Roundabout { .. });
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
                    let is_loading = self.vehicles[idx]
                        .as_truck()
                        .is_some_and(|t| t.source_id == facility_id);
                    let cargo_now = self.vehicles[idx].as_truck().map_or(0, |t| t.cargo);
                    let initial_activity = if is_loading {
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

            let mut desired_speed = target_speed;
            let mut rb_scale = 1.0f32;
            let mut rb_ctx = None;
            if host_is_rb && dist < host_r {
                if let Some(params) = Self::roundabout_params_for_facility_entry(
                    graph, logistics, from_road, from_lane, facility_id,
                ) {
                    let curve = RoundaboutCurve::new(params);
                    let path_len = curve.total_length();
                    let span_1d = (2.0 * host_r).max(0.1);
                    let rb_min = 3.2f32.min(desired_speed);
                    let v_1d = (ROUNDABOUT_SPEED_2D * span_1d / path_len).clamp(rb_min, desired_speed);
                    desired_speed = desired_speed.min(v_1d);
                    rb_scale = path_len / span_1d;
                    let u = (0.5 + 0.5 * (dist / host_r.max(0.1))).clamp(0.5, 1.0);
                    rb_ctx = Some((params, curve, path_len, u));
                }
            }
            if dist >= dw_len - 10.0 {
                let blend = ((dist - (dw_len - 10.0)) / 10.0).clamp(0.0, 1.0);
                let yard_base = if bay_index.is_some() { 9.5 } else { 10.5 };
                let yard_speed =
                    (yard_base * (target_speed / DEFAULT_TRUCK_SPEED).clamp(0.15, 1.5)).min(target_speed);
                desired_speed =
                    desired_speed.min(desired_speed + (yard_speed - desired_speed) * blend);
            }
            if let Some(bi) = bay_index {
                let total_len = fac.inbound_total_length(bi);
                let rem = (total_len - dist).max(0.0);
                if rem < 10.0 {
                    desired_speed = desired_speed.min(5.0 + (rem / 10.0) * 4.5);
                }
            }

            // Car-following against any Entering truck ahead in the driveway, courtyard, or roundabout ring.
            let mut best_obstacle: Option<(f32, f32)> = None;
            let mut consider_obstacle = |gap: f32, lead_speed: f32| {
                if best_obstacle.is_none_or(|(bg, _)| gap < bg) {
                    best_obstacle = Some((gap, lead_speed));
                }
            };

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
                        if rb_ctx.is_some() && other_dist < host_r {
                            // Both are inside the roundabout ring; handled in 2D by `rb_occupants`.
                            continue;
                        }
                        best_lead_dist = other_dist;
                        let gap = if let Some((_, _, path_len, u)) = &rb_ctx {
                            let rem_2d = (1.0 - *u) * *path_len;
                            let past_r = other_dist - host_r;
                            (rem_2d + past_r) - 0.5 * (length + other.length)
                        } else {
                            (other_dist - other.length * 0.5) - (dist + length * 0.5)
                        };
                        consider_obstacle(gap, other.current_speed);
                    }
                }
            }

            if let Some((params, ref curve, path_len, u)) = rb_ctx {
                let geom = curve.geometry();
                let pose = curve.sample(u);
                let rel = pose.position - params.center;
                let theta = rel.y.atan2(rel.x);
                let r_curr = rel.length();
                if let Some((ring_gap, ring_speed_2d)) = self.roundabout_ring_obstacle(
                    idx,
                    host_node,
                    geom,
                    u,
                    path_len,
                    0.0,
                    true,
                    theta,
                    r_curr,
                    length,
                    width,
                    Some((from_road, from_lane)),
                    None,
                    None,
                    Some(facility_id),
                ) {
                    consider_obstacle(ring_gap, ring_speed_2d);
                }
            }

            let hard_gap_cap = match best_obstacle {
                Some((gap_active, _)) => (gap_active - 0.35).max(0.0) / rb_scale,
                None => f32::INFINITY,
            };

            let accel_car = if rb_scale != 1.0 {
                self.idm.compute_acceleration(
                    speed * rb_scale,
                    desired_speed * rb_scale,
                    best_obstacle,
                ) / rb_scale
            } else {
                self.idm
                    .compute_acceleration(speed, desired_speed, best_obstacle)
            };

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
                    let is_loading = self.vehicles[idx]
                        .as_truck()
                        .is_some_and(|t| t.source_id == facility_id);
                    if let VehicleRole::DeliveryTruck(ref mut truck) = self.vehicles[idx].role {
                        truck.phase = if is_loading {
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
    }

    /// Updates stop-line wait timers, rebuilds the live roundabout occupant/waiter snapshots,
    /// and resolves intersection entry claims in fair `(stop_wait_time DESC, dist_to_stop ASC)` order.
    fn resolve_intersection_claims(
        &mut self,
        graph: &mut RoadGraph,
        logistics: &LogisticsWorld,
        dt: f32,
    ) {
        self.rb_waiters.clear();
        self.claim_candidates.clear();

        let n = self.vehicles.len();
        for idx in 0..n {
            if let Some(FacilityDrive::Exiting {
                facility_id,
                path_bay_index,
                dist,
                target_fid,
                mut out_route,
                mut stop_wait_time,
                intersection_cleared,
                ..
            }) = self.vehicles[idx].facility_drive
            {
                let host_node = logistics.facilities[facility_id].host_node;
                if out_route.is_none() {
                    if let Some(truck) = self.vehicles[idx].as_truck().copied() {
                        out_route = self.choose_truck_route_from_node(
                            graph,
                            logistics,
                            host_node,
                            truck.source_id,
                            truck.dest_id,
                            target_fid,
                            None,
                        );
                    }
                    if let Some(FacilityDrive::Exiting {
                        out_route: ref mut stored,
                        ..
                    }) = self.vehicles[idx].facility_drive
                    {
                        *stored = out_route;
                    }
                }
                if !intersection_cleared {
                    let fac = &logistics.facilities[facility_id];
                    let safe_bay = path_bay_index.min(fac.bays.len().max(1) - 1);
                    let total_len = fac.outbound_total_length(safe_bay);
                    let host_r = graph.nodes[host_node].radius;
                    let stop_line_d =
                        (total_len - host_r - 1.2).max(fac.bays[safe_bay].exit_to_gate.length() + 1.0);
                    let length = self.vehicles[idx].length;
                    let width = self.vehicles[idx].width;
                    let speed = self.vehicles[idx].current_speed;
                    let dist_to_stop = stop_line_d - (dist + length * 0.5);

                    let exit_lookahead = 42.0f32.max(speed * 2.2);
                    if dist_to_stop > -0.75 && dist_to_stop < exit_lookahead {
                        if dist_to_stop <= 3.0 && speed <= 0.45 {
                            stop_wait_time += dt;
                        } else if dist_to_stop > 4.0 {
                            stop_wait_time = 0.0;
                        }
                        if let Some(FacilityDrive::Exiting {
                            stop_wait_time: ref mut stored_wait,
                            ..
                        }) = self.vehicles[idx].facility_drive
                        {
                            *stored_wait = stop_wait_time;
                        }

                        let host_is_rb =
                            matches!(graph.nodes[host_node].rule, TrafficRule::Roundabout { .. });
                        let downstream_has_room = if let Some((out_road, out_lane)) = out_route {
                            self.downstream_road_has_room(
                                graph,
                                out_road,
                                out_lane,
                                host_is_rb,
                                false,
                                host_r,
                                length,
                                idx,
                            )
                        } else {
                            true
                        };
                        let rb_params = if host_is_rb {
                            out_route.and_then(|(out_road, out_lane)| {
                                Self::roundabout_params_for_facility_exit(
                                    graph,
                                    logistics,
                                    facility_id,
                                    out_road,
                                    out_lane,
                                )
                            })
                        } else {
                            None
                        };
                        if let Some(params) = rb_params {
                            if dist_to_stop <= 3.5 && downstream_has_room {
                                self.rb_waiters.push(RoundaboutWaiter {
                                    veh_idx: idx,
                                    node_id: host_node,
                                    theta_in: params.arc_geometry().theta_in,
                                    stop_wait_time,
                                    downstream_has_room,
                                    dist_to_stop,
                                });
                            }
                        }

                        let claim_limit = match graph.nodes[host_node].rule {
                            TrafficRule::StopSign { .. } => 2.8,
                            _ => ROUNDABOUT_CLAIM_DIST,
                        };
                        let min_stop_ok = match graph.nodes[host_node].rule {
                            TrafficRule::StopSign { min_stop_time } => {
                                stop_wait_time >= min_stop_time
                            }
                            _ => true,
                        };
                        if downstream_has_room && dist_to_stop <= claim_limit && min_stop_ok {
                            let approach_dir = -fac.fwd();
                            self.claim_candidates.push(ClaimCandidate {
                                veh_idx: idx,
                                veh_id: self.vehicles[idx].id,
                                is_facility_exit: true,
                                node_id: host_node,
                                approach_dir,
                                stop_wait_time,
                                dist_to_stop,
                                downstream_has_room,
                                speed,
                                target_speed: self.vehicles[idx].target_speed,
                                length,
                                width,
                                entry_road: None,
                                entry_facility: Some(facility_id),
                                rb_params,
                            });
                        }
                    }
                }
                continue;
            }

            if !self.vehicles[idx].is_on_road() {
                continue;
            }

            let road_id = self.vehicles[idx].road_id;
            let lane_index = self.vehicles[idx].lane_index;
            let truck_route_info = self.vehicles[idx]
                .as_truck()
                .and_then(|t| t.driving_target_facility().map(|fid| (t.source_id, t.dest_id, fid)));
            let target_facility = truck_route_info.map(|(_, _, fid)| fid);
            let end_node_id = graph.edges[road_id].end_node;
            let arriving_at_target_facility =
                target_facility.filter(|&fid| logistics.facilities[fid].host_node == end_node_id);

            if arriving_at_target_facility.is_none() && self.vehicles[idx].next_route.is_none() {
                self.vehicles[idx].next_route = match truck_route_info {
                    Some((src_id, dst_id, fid)) => self.choose_truck_route(
                        graph, logistics, road_id, lane_index, src_id, dst_id, fid,
                    ),
                    None => self.choose_ambient_route(graph, road_id, lane_index),
                };
            }

            if self.vehicles[idx].intersection_cleared {
                continue;
            }

            let edge = &graph.edges[road_id];
            let end_node_radius = graph.nodes[end_node_id].radius;
            let stop_line_d = edge.stop_line_distance(end_node_radius);
            let length = self.vehicles[idx].length;
            let width = self.vehicles[idx].width;
            let speed = self.vehicles[idx].current_speed;
            let dist_to_stop = stop_line_d - (self.vehicles[idx].distance_along_road + length * 0.5);

            let end_is_rb =
                matches!(graph.nodes[end_node_id].rule, TrafficRule::Roundabout { .. });
            let min_stop_check = if end_is_rb {
                -(1.2 + length * 0.5)
            } else {
                -0.75
            };
            let road_lookahead = 48.0f32.max(speed * 2.5);
            if dist_to_stop > min_stop_check && dist_to_stop < road_lookahead {
                if dist_to_stop <= 3.0 && speed <= 0.45 {
                    self.vehicles[idx].stop_wait_time += dt;
                } else if dist_to_stop > 4.0 {
                    self.vehicles[idx].stop_wait_time = 0.0;
                }
                let stop_wait_time = self.vehicles[idx].stop_wait_time;

                let next_route = self.vehicles[idx].next_route;
                let end_rule = graph.nodes[end_node_id].rule;
                let is_yield_priority =
                    matches!(end_rule, TrafficRule::Yield { .. }) && !end_rule.yield_matches_road(road_id);
                let downstream_has_room = if let Some(fid) = arriving_at_target_facility {
                    self.downstream_facility_has_room(fid, end_is_rb, end_node_radius, length)
                } else if let Some((next_road, next_lane)) = next_route {
                    self.downstream_road_has_room(
                        graph,
                        next_road,
                        next_lane,
                        end_is_rb,
                        is_yield_priority,
                        end_node_radius,
                        length,
                        idx,
                    )
                } else {
                    true
                };

                let rb_params = if end_is_rb {
                    if let Some((next_road, next_lane)) = next_route {
                        Self::roundabout_params_for_transition(
                            graph, road_id, lane_index, next_road, next_lane,
                        )
                    } else if let Some(fid) = arriving_at_target_facility {
                        Self::roundabout_params_for_facility_entry(
                            graph, logistics, road_id, lane_index, fid,
                        )
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(params) = rb_params {
                    if dist_to_stop <= 3.5 && downstream_has_room {
                        self.rb_waiters.push(RoundaboutWaiter {
                            veh_idx: idx,
                            node_id: end_node_id,
                            theta_in: params.arc_geometry().theta_in,
                            stop_wait_time,
                            downstream_has_room,
                            dist_to_stop,
                        });
                    }
                }

                let claim_limit = match graph.nodes[end_node_id].rule {
                    TrafficRule::StopSign { .. } => 2.8,
                    _ => ROUNDABOUT_CLAIM_DIST,
                };
                let min_stop_ok = match graph.nodes[end_node_id].rule {
                    TrafficRule::StopSign { min_stop_time } => stop_wait_time >= min_stop_time,
                    _ => true,
                };
                if downstream_has_room && dist_to_stop <= claim_limit && min_stop_ok {
                    let approach_dir = edge.spline.sample_at_distance(stop_line_d).tangent;
                    self.claim_candidates.push(ClaimCandidate {
                        veh_idx: idx,
                        veh_id: self.vehicles[idx].id,
                        is_facility_exit: false,
                        node_id: end_node_id,
                        approach_dir,
                        stop_wait_time,
                        dist_to_stop,
                        downstream_has_room,
                        speed,
                        target_speed: self.vehicles[idx].target_speed,
                        length,
                        width,
                        entry_road: Some((road_id, lane_index)),
                        entry_facility: None,
                        rb_params,
                    });
                }
            }
        }

        // Rebuild live roundabout occupant snapshot right before granting new claims.
        self.rebuild_roundabout_occupants(graph, logistics);

        if self.claim_candidates.is_empty() {
            return;
        }

        // Prioritize longest-waiting vehicles first, then closest to the stop line,
        // eliminating array-index drain bias across approaches.
        self.claim_candidates.sort_unstable_by(|a, b| {
            b.stop_wait_time
                .total_cmp(&a.stop_wait_time)
                .then_with(|| a.dist_to_stop.total_cmp(&b.dist_to_stop))
                .then_with(|| (a.veh_id ^ a.node_id).cmp(&(b.veh_id ^ b.node_id)))
                .then_with(|| a.veh_id.cmp(&b.veh_id))
        });

        let candidate_count = self.claim_candidates.len();
        for ci in 0..candidate_count {
            let cand = self.claim_candidates[ci];
            if !cand.downstream_has_room {
                continue;
            }
            let is_rb = matches!(
                graph.nodes[cand.node_id].rule,
                TrafficRule::Roundabout { .. }
            );
            let granted = if is_rb {
                if let Some(params) = cand.rb_params {
                    let dist_before = (cand.dist_to_stop + 1.2 + cand.length * 0.5).max(0.0);
                    let entry_ok = self.is_roundabout_entry_clear(
                        cand.veh_idx,
                        cand.node_id,
                        params,
                        cand.entry_road,
                        cand.entry_facility,
                        cand.speed,
                        cand.length,
                        cand.width,
                        cand.dist_to_stop,
                        dist_before,
                    );
                    let courtesy_yield = self.should_courtesy_yield_at_roundabout(
                        cand.veh_idx,
                        cand.stop_wait_time,
                        params.arc_geometry(),
                        cand.node_id,
                    );
                    entry_ok && !courtesy_yield
                } else {
                    true
                }
            } else if matches!(graph.nodes[cand.node_id].rule, TrafficRule::Yield { .. }) {
                self.evaluate_yield_clearance(
                    graph,
                    logistics,
                    cand.veh_idx,
                    cand.node_id,
                    graph.nodes[cand.node_id].rule,
                    cand.entry_road.map(|(r, _)| r),
                    cand.dist_to_stop,
                    cand.speed,
                    cand.target_speed,
                    cand.length,
                ) == ApproachClearance::Proceed
            } else {
                graph.nodes[cand.node_id].evaluate_clearance(
                    cand.approach_dir,
                    cand.veh_id,
                    cand.stop_wait_time,
                    cand.dist_to_stop,
                ) == ApproachClearance::Proceed
            };

            if !granted {
                continue;
            }

            graph.nodes[cand.node_id].claim(cand.veh_id, cand.approach_dir);
            self.vehicles[cand.veh_idx].claimed_node = Some(cand.node_id);
            if cand.is_facility_exit {
                if let Some(FacilityDrive::Exiting {
                    ref mut intersection_cleared,
                    ref mut stop_wait_time,
                    ..
                }) = self.vehicles[cand.veh_idx].facility_drive
                {
                    *intersection_cleared = true;
                    *stop_wait_time = 0.0;
                }
            } else {
                self.vehicles[cand.veh_idx].intersection_cleared = true;
                self.vehicles[cand.veh_idx].stop_wait_time = 0.0;
            }

            if is_rb {
                if let Some(params) = cand.rb_params {
                    let (exit_road, exit_facility) = if cand.is_facility_exit {
                        match self.vehicles[cand.veh_idx].facility_drive {
                            Some(FacilityDrive::Exiting { out_route, .. }) => (out_route, None),
                            _ => (None, None),
                        }
                    } else {
                        let road_id = self.vehicles[cand.veh_idx].road_id;
                        let end_node_id = graph.edges[road_id].end_node;
                        let arriving_fid = self.vehicles[cand.veh_idx]
                            .as_truck()
                            .and_then(TruckState::driving_target_facility)
                            .filter(|&fid| logistics.facilities[fid].host_node == end_node_id);
                        if let Some(fid) = arriving_fid {
                            (None, Some(fid))
                        } else {
                            (self.vehicles[cand.veh_idx].next_route, None)
                        }
                    };
                    let occ = Self::build_roundabout_occupant(
                        cand.veh_idx,
                        cand.node_id,
                        params,
                        cand.entry_road,
                        cand.entry_facility,
                        exit_road,
                        exit_facility,
                        false,
                        0.0,
                        (cand.dist_to_stop + 1.2 + cand.length * 0.5).max(0.0),
                        0.0,
                        cand.speed,
                        graph.nodes[cand.node_id].radius,
                        cand.length,
                        cand.width,
                    );
                    self.rb_occupants.push(occ);
                }
            }
        }
    }

    /// Advances trucks driving along facility exit loops and outbound driveways onto the road network.
    /// Returns `true` if any exiting truck merged onto a road edge this tick.
    fn update_facility_exiting(
        &mut self,
        graph: &mut RoadGraph,
        logistics: &mut LogisticsWorld,
        dt: f32,
    ) -> bool {
        let mut merged_onto_road = false;
        let n = self.vehicles.len();

        for idx in 0..n {
            let Some(FacilityDrive::Exiting {
                facility_id,
                mut holding_bay_index,
                path_bay_index,
                dist,
                target_fid,
                out_route,
                stop_wait_time,
                intersection_cleared,
            }) = self.vehicles[idx].facility_drive
            else {
                continue;
            };

            let veh_id = self.vehicles[idx].id;
            let speed = self.vehicles[idx].current_speed;
            let length = self.vehicles[idx].length;
            let width = self.vehicles[idx].width;
            let target_speed = self.vehicles[idx].target_speed;

            let host_node = logistics.facilities[facility_id].host_node;
            let host_r = graph.nodes[host_node].radius;
            let host_is_rb = matches!(graph.nodes[host_node].rule, TrafficRule::Roundabout { .. });

            let fac = &logistics.facilities[facility_id];
            let bay_count = fac.bays.len().max(1);
            let safe_bay = path_bay_index.min(bay_count - 1);
            let exit_path_len = fac.bays[safe_bay].exit_to_gate.length();
            let dw_len = fac.driveway_length();
            let total_len = exit_path_len + dw_len;
            let rem = total_len - dist;
            let stop_line_d = (total_len - host_r - 1.2).max(exit_path_len + 1.0);
            let dist_to_stop = stop_line_d - (dist + length * 0.5);

            let yard_exit_speed =
                (9.8 * (target_speed / DEFAULT_TRUCK_SPEED).clamp(0.15, 1.5)).min(target_speed);
            let mut desired_speed = if dist < exit_path_len {
                yard_exit_speed
            } else {
                target_speed
            };
            let entry_d = (total_len - host_r).max(0.0);
            let rb_params = if host_is_rb {
                out_route.and_then(|(out_road, out_lane)| {
                    Self::roundabout_params_for_facility_exit(
                        graph,
                        logistics,
                        facility_id,
                        out_road,
                        out_lane,
                    )
                })
            } else {
                None
            };
            if dist > entry_d - ROUNDABOUT_APPROACH_DECEL_DIST {
                if let Some(params) = rb_params {
                    let path_len = roundabout_turn_length(params);
                    let rb_min = 3.2f32.min(desired_speed);
                    let v_1d =
                        (ROUNDABOUT_SPEED_2D * 2.0 * host_r / path_len).clamp(rb_min, desired_speed);
                    let blend_span = (ROUNDABOUT_APPROACH_DECEL_DIST - 1.2).max(1.0);
                    let blend = ((dist - (entry_d - ROUNDABOUT_APPROACH_DECEL_DIST)) / blend_span)
                        .clamp(0.0, 1.0);
                    desired_speed =
                        desired_speed.min(desired_speed + (v_1d - desired_speed) * blend);
                }
            }

            let active_rb_ctx = if let Some(params) = rb_params {
                if dist > entry_d {
                    let u = (0.5 * (dist - entry_d) / host_r.max(0.1)).clamp(0.0, 0.5);
                    let curve = RoundaboutCurve::new(params);
                    let path_len = curve.total_length();
                    let scale = path_len / (2.0 * host_r).max(0.1);
                    Some((curve, path_len, u, 0.0f32, scale, true))
                } else if self.vehicles[idx].claimed_node == Some(host_node) {
                    let curve = RoundaboutCurve::new(params);
                    let path_len = curve.total_length();
                    Some((curve, path_len, 0.0f32, (entry_d - dist).max(0.0), 1.0f32, false))
                } else {
                    None
                }
            } else {
                None
            };
            let rb_scale = active_rb_ctx.as_ref().map_or(1.0, |c| c.4);

            // Car-following against any Exiting truck closer to `host_node` (smaller `rem`),
            // outgoing road vehicles past `host_r`, and 2D roundabout ring occupants.
            let mut best_obstacle: Option<(f32, f32)> = None;
            let mut consider_obstacle = |gap: f32, lead_speed: f32| {
                if best_obstacle.is_none_or(|(bg, _)| gap < bg) {
                    best_obstacle = Some((gap, lead_speed));
                }
            };

            let mut best_lead_rem = f32::NEG_INFINITY;
            let mut found_same_fac_lead = false;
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
                        let other_total =
                            logistics.facilities[other_fid].outbound_total_length(other_bay);
                        let other_rem = other_total - other_dist;
                        if other_rem < rem && other_rem > best_lead_rem {
                            if host_is_rb
                                && dist > entry_d
                                && other_dist > (other_total - host_r).max(0.0)
                            {
                                continue;
                            }
                            found_same_fac_lead = true;
                            best_lead_rem = other_rem;
                            let gap = (rem - other_rem) - 0.5 * (length + other.length);
                            consider_obstacle(gap * rb_scale, other.current_speed * rb_scale);
                        }
                    }
                }
            }

            if !found_same_fac_lead {
                if let Some((out_road, out_lane)) = out_route {
                    let next_bucket = &self.lane_buckets[self.bucket_index(out_road, out_lane)];
                    for &(_, lead_idx) in next_bucket {
                        if lead_idx == idx {
                            continue;
                        }
                        let lead = &self.vehicles[lead_idx];
                        if host_is_rb && lead.distance_along_road < host_r {
                            continue;
                        }
                        let gap = if let Some((_, path_len, u, _, _, true)) = &active_rb_ctx {
                            let rem_2d = (1.0 - *u) * *path_len;
                            let dist_past = lead.distance_along_road - host_r;
                            (rem_2d + dist_past) - 0.5 * (length + lead.length)
                        } else if let Some(params) = rb_params {
                            let path_len = roundabout_turn_length(params);
                            (entry_d - dist) + path_len + (lead.distance_along_road - host_r)
                                - 0.5 * (length + lead.length)
                        } else {
                            let lead_rear = lead.distance_along_road - lead.length * 0.5;
                            (rem - length * 0.5) + lead_rear
                        };
                        consider_obstacle(gap, lead.current_speed);
                        break;
                    }
                }
            }

            if let (Some(params), Some((ref curve, path_len, u, dist_before, _, inside_curve))) =
                (rb_params, active_rb_ctx.as_ref())
            {
                let geom = curve.geometry();
                let pose = if *inside_curve {
                    curve.sample(*u)
                } else {
                    curve.sample(0.0)
                };
                let rel = pose.position - params.center;
                let theta = rel.y.atan2(rel.x);
                let r_curr = rel.length();
                if let Some((ring_gap, ring_speed_2d)) = self.roundabout_ring_obstacle(
                    idx,
                    host_node,
                    geom,
                    *u,
                    *path_len,
                    *dist_before,
                    *inside_curve,
                    theta,
                    r_curr,
                    length,
                    width,
                    None,
                    Some(facility_id),
                    out_route,
                    None,
                ) {
                    consider_obstacle(ring_gap, ring_speed_2d);
                }
            }

            let hard_gap_cap = match best_obstacle {
                Some((gap_active, _)) => (gap_active - 0.35).max(0.0) / rb_scale,
                None => f32::INFINITY,
            };

            let mut must_hold_at_stop = false;
            let exit_clearance_lookahead = 42.0f32.max(speed * 2.2);
            if !intersection_cleared && dist_to_stop > -0.75 && dist_to_stop < exit_clearance_lookahead {
                let downstream_has_room = if let Some((out_road, out_lane)) = out_route {
                    self.downstream_road_has_room(
                        graph,
                        out_road,
                        out_lane,
                        host_is_rb,
                        false,
                        host_r,
                        length,
                        idx,
                    )
                } else {
                    true
                };

                let approach_dir = -fac.fwd();
                let clearance = if !downstream_has_room {
                    ApproachClearance::HoldAtStopLine
                } else if host_is_rb {
                    if let Some(params) = rb_params {
                        let dist_before = (entry_d - dist).max(0.0);
                        let entry_ok = self.is_roundabout_entry_clear(
                            idx,
                            host_node,
                            params,
                            None,
                            Some(facility_id),
                            speed,
                            length,
                            width,
                            dist_to_stop,
                            dist_before,
                        );
                        let courtesy_yield = dist_to_stop <= 26.0
                            && self.should_courtesy_yield_at_roundabout(
                                idx,
                                stop_wait_time,
                                params.arc_geometry(),
                                host_node,
                            );
                        if entry_ok && !courtesy_yield {
                            ApproachClearance::Proceed
                        } else {
                            ApproachClearance::HoldAtStopLine
                        }
                    } else {
                        ApproachClearance::Proceed
                    }
                } else if matches!(graph.nodes[host_node].rule, TrafficRule::Yield { .. }) {
                    self.evaluate_yield_clearance(
                        graph,
                        logistics,
                        idx,
                        host_node,
                        graph.nodes[host_node].rule,
                        None,
                        dist_to_stop,
                        speed,
                        target_speed,
                        length,
                    )
                } else {
                    graph.nodes[host_node].evaluate_clearance(
                        approach_dir,
                        veh_id,
                        stop_wait_time,
                        dist_to_stop,
                    )
                };

                if clearance == ApproachClearance::HoldAtStopLine {
                    must_hold_at_stop = true;
                }
            }

            let accel_car = if rb_scale != 1.0 {
                self.idm
                    .compute_acceleration(speed * rb_scale, desired_speed * rb_scale, best_obstacle)
                    / rb_scale
            } else {
                self.idm
                    .compute_acceleration(speed, desired_speed, best_obstacle)
            };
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
                let release_dist =
                    (self.vehicles[idx].length * 0.9).max(BAY_STALL_EXIT_CLEARANCE);
                if new_dist >= release_dist {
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
                    } else if let Some(truck) = self.vehicles[idx].as_truck().copied() {
                        self.choose_truck_route(
                            graph,
                            logistics,
                            out_road,
                            out_lane,
                            truck.source_id,
                            truck.dest_id,
                            target_fid,
                        )
                    } else {
                        None
                    };

                    let b_idx = self.bucket_index(out_road, out_lane);
                    self.lane_buckets[b_idx].push((entry_d, idx));
                    self.just_merged_from_exit[idx] = true;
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

    #[inline]
    fn rem_sweep_from(
        u: f32,
        dist_before_entry: f32,
        dist_after_exit: f32,
        theta: f32,
        geom: RoundaboutArcGeometry,
    ) -> f32 {
        if dist_before_entry > 0.0 {
            return geom.pt_sweep;
        }
        if dist_after_exit > 0.0 || u >= 0.999 {
            return 0.0;
        }
        let mut progressed = (geom.theta_in - theta).rem_euclid(std::f32::consts::TAU);
        if progressed > geom.pt_sweep + 0.35 {
            progressed = if u < 0.25 { 0.0 } else { geom.pt_sweep };
        }
        (geom.pt_sweep - progressed).max(0.0)
    }

    #[inline]
    fn roundabout_lanes_overlap(
        r_a_curr: f32,
        geom_a: RoundaboutArcGeometry,
        w_a: f32,
        r_b_curr: f32,
        geom_b: RoundaboutArcGeometry,
        w_b: f32,
    ) -> bool {
        let same_lane_tier = (geom_a.r_start - geom_b.r_start).abs() < 1.2
            && (geom_a.r_end - geom_b.r_end).abs() < 1.2;
        if same_lane_tier {
            return true;
        }
        let thresh = 0.5 * (w_a + w_b) + 0.35;
        (r_a_curr - r_b_curr).abs() < thresh
            || ((r_a_curr - geom_b.r_end).abs() < thresh
                && (geom_b.r_start - geom_b.r_end).abs() > 0.5)
            || ((geom_a.r_end - r_b_curr).abs() < thresh
                && (geom_a.r_start - geom_a.r_end).abs() > 0.5)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_roundabout_occupant(
        veh_idx: usize,
        node_id: NodeId,
        params: RoundaboutTurnParams,
        entry_road: Option<(RoadId, LaneIndex)>,
        entry_facility: Option<FacilityId>,
        exit_road: Option<(RoadId, LaneIndex)>,
        exit_facility: Option<FacilityId>,
        inside_curve: bool,
        u: f32,
        dist_before_entry: f32,
        dist_after_exit: f32,
        v_speed_1d: f32,
        node_r: f32,
        length: f32,
        width: f32,
    ) -> RoundaboutOccupant {
        let curve = RoundaboutCurve::new(params);
        let geom = curve.geometry();
        let path_len = curve.total_length();
        let pose = if dist_after_exit > 0.0 {
            curve.sample(1.0)
        } else if !inside_curve {
            curve.sample(0.0)
        } else {
            curve.sample(u)
        };
        let rel = pose.position - params.center;
        let theta = rel.y.atan2(rel.x);
        let r_curr = rel.length();
        let span_1d = (2.0 * node_r).max(0.1);
        let speed_2d = if inside_curve {
            v_speed_1d * (path_len / span_1d)
        } else {
            v_speed_1d
        };

        RoundaboutOccupant {
            veh_idx,
            node_id,
            entry_road,
            entry_facility,
            exit_road,
            exit_facility,
            inside_curve,
            u,
            path_len,
            dist_before_entry,
            dist_after_exit,
            theta,
            r_curr,
            geom,
            speed_2d,
            length,
            width,
        }
    }

    fn rebuild_roundabout_occupants(&mut self, graph: &RoadGraph, logistics: &LogisticsWorld) {
        self.rb_occupants.clear();

        for (vi, v) in self.vehicles.iter().enumerate() {
            if let Some(drive) = v.facility_drive {
                match drive {
                    FacilityDrive::Entering {
                        facility_id,
                        dist,
                        from_road,
                        from_lane,
                        ..
                    } => {
                        let host_node = logistics.facilities[facility_id].host_node;
                        if matches!(graph.nodes[host_node].rule, TrafficRule::Roundabout { .. }) {
                            let host_r = graph.nodes[host_node].radius;
                            if dist < host_r || v.claimed_node == Some(host_node) {
                                if let Some(params) = Self::roundabout_params_for_facility_entry(
                                    graph,
                                    logistics,
                                    from_road,
                                    from_lane,
                                    facility_id,
                                ) {
                                    let inside = dist < host_r;
                                    let u = if inside {
                                        (0.5 + 0.5 * (dist / host_r.max(0.1))).clamp(0.5, 1.0)
                                    } else {
                                        1.0
                                    };
                                    self.rb_occupants.push(Self::build_roundabout_occupant(
                                        vi,
                                        host_node,
                                        params,
                                        Some((from_road, from_lane)),
                                        None,
                                        None,
                                        Some(facility_id),
                                        inside,
                                        u,
                                        0.0,
                                        (dist - host_r).max(0.0),
                                        v.current_speed,
                                        host_r,
                                        v.length,
                                        v.width,
                                    ));
                                }
                            }
                        }
                    }
                    FacilityDrive::Exiting {
                        facility_id,
                        path_bay_index,
                        dist,
                        out_route,
                        ..
                    } => {
                        let fac = &logistics.facilities[facility_id];
                        let host_node = fac.host_node;
                        if matches!(graph.nodes[host_node].rule, TrafficRule::Roundabout { .. }) {
                            let host_r = graph.nodes[host_node].radius;
                            let safe_bay = path_bay_index.min(fac.bays.len().max(1) - 1);
                            let total_len = fac.outbound_total_length(safe_bay);
                            let entry_d = (total_len - host_r).max(0.0);
                            if v.claimed_node == Some(host_node) || dist > entry_d {
                                if let Some((out_road, out_lane)) = out_route {
                                    if let Some(params) = Self::roundabout_params_for_facility_exit(
                                        graph,
                                        logistics,
                                        facility_id,
                                        out_road,
                                        out_lane,
                                    ) {
                                        let inside = dist > entry_d;
                                        let u = if inside {
                                            (0.5 * (dist - entry_d) / host_r.max(0.1))
                                                .clamp(0.0, 0.5)
                                        } else {
                                            0.0
                                        };
                                        self.rb_occupants.push(Self::build_roundabout_occupant(
                                            vi,
                                            host_node,
                                            params,
                                            None,
                                            Some(facility_id),
                                            Some((out_road, out_lane)),
                                            None,
                                            inside,
                                            u,
                                            (entry_d - dist).max(0.0),
                                            0.0,
                                            v.current_speed,
                                            host_r,
                                            v.length,
                                            v.width,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }

            if !v.is_on_road() {
                continue;
            }

            let edge = &graph.edges[v.road_id];
            let d = v.distance_along_road;

            let start_node = edge.start_node;
            let start_r = graph.nodes[start_node].radius;
            if matches!(graph.nodes[start_node].rule, TrafficRule::Roundabout { .. })
                && (d < start_r || v.claimed_node == Some(start_node))
            {
                let params = if let Some((prev_road, prev_lane)) = v.prev_route {
                    Self::roundabout_params_for_transition(
                        graph,
                        prev_road,
                        prev_lane,
                        v.road_id,
                        v.lane_index,
                    )
                } else if let Some((fid, _)) = v.prev_facility_exit {
                    Self::roundabout_params_for_facility_exit(
                        graph,
                        logistics,
                        fid,
                        v.road_id,
                        v.lane_index,
                    )
                } else {
                    None
                };
                if let Some(params) = params {
                    let inside = d < start_r;
                    let u = if inside {
                        (0.5 + 0.5 * (d / start_r.max(0.1))).clamp(0.5, 1.0)
                    } else {
                        1.0
                    };
                    self.rb_occupants.push(Self::build_roundabout_occupant(
                        vi,
                        start_node,
                        params,
                        v.prev_route,
                        v.prev_facility_exit.map(|(f, _)| f),
                        Some((v.road_id, v.lane_index)),
                        None,
                        inside,
                        u,
                        0.0,
                        (d - start_r).max(0.0),
                        v.current_speed,
                        start_r,
                        v.length,
                        v.width,
                    ));
                }
            }

            let end_node = edge.end_node;
            let end_r = graph.nodes[end_node].radius;
            let entry_d = (edge.length() - end_r).max(0.0);
            if matches!(graph.nodes[end_node].rule, TrafficRule::Roundabout { .. })
                && (v.claimed_node == Some(end_node) || d > entry_d)
            {
                let arriving_fid = v
                    .as_truck()
                    .and_then(TruckState::driving_target_facility)
                    .filter(|&fid| logistics.facilities[fid].host_node == end_node);
                let (params, exit_road, exit_facility) = if let Some((next_road, next_lane)) =
                    v.next_route
                {
                    (
                        Self::roundabout_params_for_transition(
                            graph,
                            v.road_id,
                            v.lane_index,
                            next_road,
                            next_lane,
                        ),
                        Some((next_road, next_lane)),
                        None,
                    )
                } else if let Some(fid) = arriving_fid {
                    (
                        Self::roundabout_params_for_facility_entry(
                            graph,
                            logistics,
                            v.road_id,
                            v.lane_index,
                            fid,
                        ),
                        None,
                        Some(fid),
                    )
                } else {
                    (None, None, None)
                };
                if let Some(params) = params {
                    let inside = d > entry_d;
                    let u = if inside {
                        (0.5 * (d - entry_d) / end_r.max(0.1)).clamp(0.0, 0.5)
                    } else {
                        0.0
                    };
                    self.rb_occupants.push(Self::build_roundabout_occupant(
                        vi,
                        end_node,
                        params,
                        Some((v.road_id, v.lane_index)),
                        None,
                        exit_road,
                        exit_facility,
                        inside,
                        u,
                        (entry_d - d).max(0.0),
                        0.0,
                        v.current_speed,
                        end_r,
                        v.length,
                        v.width,
                    ));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn is_roundabout_entry_clear(
        &self,
        v_idx: usize,
        node_id: NodeId,
        params: RoundaboutTurnParams,
        v_entry_road: Option<(RoadId, LaneIndex)>,
        v_entry_facility: Option<FacilityId>,
        v_speed: f32,
        v_length: f32,
        v_width: f32,
        dist_to_stop: f32,
        dist_before_entry: f32,
    ) -> bool {
        let geom_v = params.arc_geometry();
        let r_ring_v = 0.5 * (geom_v.r_start + geom_v.r_end);
        let tau = std::f32::consts::TAU;
        let t_v = if dist_to_stop <= 1.5 {
            0.0
        } else {
            (dist_before_entry / v_speed.max(5.5)).min(1.4)
        };

        for occ in &self.rb_occupants {
            if occ.node_id != node_id || occ.veh_idx == v_idx {
                continue;
            }
            if occ.dist_after_exit > 0.0 {
                continue;
            }

            let same_entry = (v_entry_road.is_some() && occ.entry_road == v_entry_road)
                || (v_entry_facility.is_some() && occ.entry_facility == v_entry_facility);
            if same_entry {
                if !occ.inside_curve {
                    if occ.dist_before_entry < dist_before_entry && dist_to_stop <= ROUNDABOUT_CLAIM_DIST
                    {
                        return false;
                    }
                    continue;
                }
                let s_occ = occ.u * occ.path_len;
                let needed_entry_clear = 0.5 * (v_length + occ.length) + self.idm.min_gap + 1.2;
                if dist_to_stop <= ROUNDABOUT_CLAIM_DIST && s_occ < needed_entry_clear {
                    return false;
                }
                continue;
            }

            let lanes_conflict = if params.start_lane_count > 1 {
                if params.start_lane_index == 0 {
                    true
                } else {
                    let thresh = 0.5 * (v_width + occ.width) + 0.5;
                    (occ.r_curr - geom_v.r_start).abs() < thresh
                        || (occ.geom.r_end - geom_v.r_start).abs() < thresh
                }
            } else {
                true
            };
            if !lanes_conflict {
                continue;
            }

            let rem_sweep_occ = Self::rem_sweep_from(
                occ.u,
                occ.dist_before_entry,
                occ.dist_after_exit,
                occ.theta,
                occ.geom,
            );
            let ang_up = (occ.theta - geom_v.theta_in).rem_euclid(tau);
            let ang_down = (geom_v.theta_in - occ.theta).rem_euclid(tau);

            if ang_down <= 0.75 && rem_sweep_occ > 0.08 {
                let projected_down = ang_down * r_ring_v + occ.speed_2d * t_v * 0.65;
                let min_entry_clear = 0.5 * (v_length + occ.length) + self.idm.min_gap + 0.5;
                if projected_down < min_entry_clear {
                    return false;
                }
            }

            if ang_up > 0.0 && rem_sweep_occ > ang_up - 0.04 {
                let dist_up_now = occ.dist_before_entry + ang_up * r_ring_v;
                let dist_up_at_entry = dist_up_now - occ.speed_2d * t_v;
                let min_body_sep = 0.5 * (v_length + occ.length) + self.idm.min_gap;
                if dist_up_at_entry > -(min_body_sep + 0.5) {
                    let v_enter = if dist_to_stop <= 1.5 {
                        v_speed.max(0.0)
                    } else {
                        v_speed.max(4.5)
                    };
                    let dv = (occ.speed_2d - v_enter).max(0.0);
                    let accel_catchup = 0.5 * dv * dv / 5.2;
                    let reaction_margin = occ.speed_2d * 0.55;
                    let needed_upstream = min_body_sep + accel_catchup + reaction_margin;
                    if dist_up_at_entry < needed_upstream {
                        return false;
                    }
                }
            }
        }

        true
    }

    fn should_courtesy_yield_at_roundabout(
        &self,
        v_idx: usize,
        v_wait: f32,
        v_geom: RoundaboutArcGeometry,
        node_id: NodeId,
    ) -> bool {
        let tau = std::f32::consts::TAU;
        for w in &self.rb_waiters {
            if w.node_id != node_id || w.veh_idx == v_idx {
                continue;
            }
            if !w.downstream_has_room || w.dist_to_stop > 3.5 {
                continue;
            }
            if w.stop_wait_time < ROUNDABOUT_COURTESY_WAIT_SECONDS {
                continue;
            }
            if w.stop_wait_time <= v_wait + 1.0 {
                continue;
            }
            if self
                .rb_occupants
                .iter()
                .any(|o| o.node_id == node_id && o.veh_idx == w.veh_idx)
            {
                continue;
            }
            let ang_to_w = (v_geom.theta_in - w.theta_in).rem_euclid(tau);
            if ang_to_w > 0.08 && v_geom.pt_sweep > ang_to_w - 0.04 {
                return true;
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn roundabout_ring_obstacle(
        &self,
        v_idx: usize,
        node_id: NodeId,
        geom_v: RoundaboutArcGeometry,
        u_v: f32,
        path_len_v: f32,
        dist_before_entry_v: f32,
        inside_curve_v: bool,
        theta_v: f32,
        r_curr_v: f32,
        length_v: f32,
        width_v: f32,
        entry_road_v: Option<(RoadId, LaneIndex)>,
        entry_facility_v: Option<FacilityId>,
        exit_road_v: Option<(RoadId, LaneIndex)>,
        exit_facility_v: Option<FacilityId>,
    ) -> Option<(f32, f32)> {
        let tau = std::f32::consts::TAU;
        let rem_sweep_v = Self::rem_sweep_from(u_v, dist_before_entry_v, 0.0, theta_v, geom_v);
        let mut best: Option<(f32, f32)> = None;

        for occ in &self.rb_occupants {
            if occ.node_id != node_id || occ.veh_idx == v_idx || occ.dist_after_exit > 0.0 {
                continue;
            }

            let same_entry = (entry_road_v.is_some() && occ.entry_road == entry_road_v)
                || (entry_facility_v.is_some() && occ.entry_facility == entry_facility_v);
            let same_exit = (exit_road_v.is_some() && occ.exit_road == exit_road_v)
                || (exit_facility_v.is_some() && occ.exit_facility == exit_facility_v);

            let arc_dist = if same_entry {
                if !inside_curve_v && !occ.inside_curve {
                    if occ.dist_before_entry < dist_before_entry_v {
                        dist_before_entry_v - occ.dist_before_entry
                    } else {
                        continue;
                    }
                } else if !inside_curve_v && occ.inside_curve {
                    dist_before_entry_v + occ.u * occ.path_len
                } else if inside_curve_v && !occ.inside_curve {
                    continue;
                } else if same_exit {
                    if occ.u > u_v {
                        (occ.u - u_v) * path_len_v
                    } else {
                        continue;
                    }
                } else if u_v <= 0.35 && occ.u <= 0.45 {
                    let s_diff = occ.u * occ.path_len - u_v * path_len_v;
                    if s_diff > -0.25 {
                        s_diff.max(0.0)
                    } else {
                        continue;
                    }
                } else {
                    if !Self::roundabout_lanes_overlap(
                        r_curr_v,
                        geom_v,
                        width_v,
                        occ.r_curr,
                        occ.geom,
                        occ.width,
                    ) {
                        continue;
                    }
                    let dtheta = (theta_v - occ.theta).rem_euclid(tau);
                    if dtheta > 0.001 && dtheta <= rem_sweep_v + 0.05 && dtheta <= 2.4 {
                        dtheta * 0.5 * (r_curr_v + occ.r_curr)
                    } else {
                        continue;
                    }
                }
            } else {
                if !occ.inside_curve && occ.dist_before_entry > 1.2 {
                    continue;
                }
                if !Self::roundabout_lanes_overlap(
                    r_curr_v,
                    geom_v,
                    width_v,
                    occ.r_curr,
                    occ.geom,
                    occ.width,
                ) {
                    continue;
                }
                if same_exit && inside_curve_v && occ.inside_curve && u_v >= 0.5 && occ.u >= 0.5 {
                    let rem_v = (1.0 - u_v) * path_len_v;
                    let rem_occ = (1.0 - occ.u) * occ.path_len;
                    if rem_occ < rem_v {
                        rem_v - rem_occ
                    } else {
                        continue;
                    }
                } else {
                    let dtheta = (theta_v - occ.theta).rem_euclid(tau);
                    if dtheta > 0.001 && dtheta <= rem_sweep_v + 0.05 && dtheta <= 2.4 {
                        dist_before_entry_v + dtheta * 0.5 * (r_curr_v + occ.r_curr)
                    } else {
                        continue;
                    }
                }
            };

            let gap_2d = arc_dist - 0.5 * (length_v + occ.length);
            if best.is_none_or(|(bg, _)| gap_2d < bg) {
                best = Some((gap_2d, occ.speed_2d));
            }
        }

        best
    }

    fn kinematic_travel_time(dist: f32, speed: f32, max_speed: f32, accel: f32) -> f32 {
        if dist <= 0.0 {
            return 0.0;
        }
        let v0 = speed.max(0.0);
        let v_max = max_speed.max(v0).max(1.0);
        let a = accel.max(0.25);
        let t_acc = (v_max - v0) / a;
        let d_acc = 0.5 * (v0 + v_max) * t_acc;
        if dist <= d_acc {
            let disc = (v0 * v0 + 2.0 * a * dist).max(0.0);
            (-v0 + disc.sqrt()) / a
        } else {
            t_acc + (dist - d_acc) / v_max
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_yield_clearance(
        &self,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        veh_idx: usize,
        node_id: NodeId,
        rule: TrafficRule,
        entry_road: Option<RoadId>,
        dist_to_stop: f32,
        speed: f32,
        target_speed: f32,
        length: f32,
    ) -> ApproachClearance {
        if entry_road.is_some_and(|r| !rule.yield_matches_road(r)) {
            return ApproachClearance::Proceed;
        }

        let eff_target = if let Some(r) = entry_road {
            let lane = self.vehicles[veh_idx].lane_index;
            if matches!(self.vehicles[veh_idx].role, VehicleRole::DeliveryTruck(_)) {
                target_speed
            } else {
                target_speed.min(graph.edges[r].lanes[lane].speed_limit)
            }
        } else {
            target_speed.min(13.5)
        };
        let node_r = graph.nodes[node_id].radius;
        let dist_entry = dist_to_stop.max(0.0);
        let dist_exit = dist_entry + 2.0 * node_r + length + 1.5;
        let t_enter_v =
            Self::kinematic_travel_time(dist_entry, speed, eff_target, self.idm.max_accel);
        let t_exit_v =
            Self::kinematic_travel_time(dist_exit, speed, eff_target, self.idm.max_accel);

        let overlaps_conflict = |t_enter_o: f32, t_exit_o: f32| -> bool {
            (t_enter_v - 0.25) <= (t_exit_o + 0.55) && (t_enter_o - 0.35) <= (t_exit_v + 0.55)
        };

        for (vi, ov) in self.vehicles.iter().enumerate() {
            if vi == veh_idx {
                continue;
            }
            if let Some(drive) = ov.facility_drive {
                match drive {
                    FacilityDrive::Entering {
                        facility_id, dist, ..
                    } => {
                        if logistics.facilities[facility_id].host_node == node_id {
                            let clear_dist = node_r + ov.length * 0.5 + 1.0;
                            if dist < clear_dist {
                                let rem = (clear_dist - dist).max(0.0);
                                let t_exit_o = Self::kinematic_travel_time(
                                    rem,
                                    ov.current_speed,
                                    ov.target_speed.min(13.5),
                                    self.idm.max_accel,
                                );
                                if overlaps_conflict(0.0, t_exit_o) {
                                    return ApproachClearance::HoldAtStopLine;
                                }
                            }
                        }
                    }
                    FacilityDrive::Exiting {
                        facility_id,
                        path_bay_index,
                        dist,
                        intersection_cleared: ov_cleared,
                        ..
                    } => {
                        let fac = &logistics.facilities[facility_id];
                        if fac.host_node == node_id
                            && (ov_cleared || ov.claimed_node == Some(node_id))
                        {
                            let safe_bay = path_bay_index.min(fac.bays.len().max(1) - 1);
                            let total_len = fac.outbound_total_length(safe_bay);
                            let stop_line_d = (total_len - node_r - 1.2)
                                .max(fac.bays[safe_bay].exit_to_gate.length() + 1.0);
                            let o_dist_to_stop =
                                (stop_line_d - (dist + ov.length * 0.5)).max(0.0);
                            let o_dist_to_exit =
                                ((total_len + node_r + ov.length * 0.5 + 1.0) - dist).max(0.0);
                            let o_vmax = ov.target_speed.min(13.5);
                            let t_enter_o = Self::kinematic_travel_time(
                                o_dist_to_stop,
                                ov.current_speed,
                                o_vmax,
                                self.idm.max_accel,
                            );
                            let t_exit_o = Self::kinematic_travel_time(
                                o_dist_to_exit,
                                ov.current_speed,
                                o_vmax,
                                self.idm.max_accel,
                            );
                            if overlaps_conflict(t_enter_o, t_exit_o) {
                                return ApproachClearance::HoldAtStopLine;
                            }
                        }
                    }
                }
            } else if ov.is_on_road() {
                let o_edge = &graph.edges[ov.road_id];
                if o_edge.end_node == node_id {
                    if Some(ov.road_id) == entry_road {
                        continue;
                    }
                    let is_o_priority = !rule.yield_matches_road(ov.road_id);
                    let o_stop_d = o_edge.stop_line_distance(node_r);
                    let o_committed = ov.claimed_node == Some(node_id)
                        || ov.intersection_cleared
                        || (ov.distance_along_road + ov.length * 0.5 > o_stop_d - 0.5);
                    if is_o_priority || o_committed {
                        let o_dist_to_stop =
                            (o_stop_d - (ov.distance_along_road + ov.length * 0.5)).max(0.0);
                        let o_dist_to_exit =
                            ((o_edge.length() + node_r + ov.length * 0.5 + 1.0)
                                - ov.distance_along_road)
                                .max(0.0);
                        let o_vmax = if matches!(ov.role, VehicleRole::DeliveryTruck(_)) {
                            ov.target_speed
                        } else {
                            ov.target_speed.min(o_edge.lanes[ov.lane_index].speed_limit)
                        };
                        let t_enter_o = Self::kinematic_travel_time(
                            o_dist_to_stop,
                            ov.current_speed,
                            o_vmax,
                            self.idm.max_accel,
                        );
                        let t_exit_o = Self::kinematic_travel_time(
                            o_dist_to_exit,
                            ov.current_speed,
                            o_vmax,
                            self.idm.max_accel,
                        );
                        if overlaps_conflict(t_enter_o, t_exit_o) {
                            return ApproachClearance::HoldAtStopLine;
                        }
                    }
                } else if o_edge.start_node == node_id {
                    if ov.prev_route.is_some_and(|(pr, _)| Some(pr) == entry_road) {
                        continue;
                    }
                    let clear_dist = node_r + ov.length * 0.5 + 1.0;
                    if ov.distance_along_road < clear_dist {
                        let rem = (clear_dist - ov.distance_along_road).max(0.0);
                        let o_vmax = if matches!(ov.role, VehicleRole::DeliveryTruck(_)) {
                            ov.target_speed
                        } else {
                            ov.target_speed.min(o_edge.lanes[ov.lane_index].speed_limit)
                        };
                        let t_exit_o = Self::kinematic_travel_time(
                            rem,
                            ov.current_speed,
                            o_vmax,
                            self.idm.max_accel,
                        );
                        if overlaps_conflict(0.0, t_exit_o) {
                            return ApproachClearance::HoldAtStopLine;
                        }
                    }
                }
            }
        }

        ApproachClearance::Proceed
    }

    #[allow(clippy::too_many_arguments)]
    fn downstream_road_has_room(
        &self,
        graph: &RoadGraph,
        out_road: RoadId,
        out_lane: LaneIndex,
        is_roundabout_node: bool,
        allow_rolling_tail: bool,
        node_r: f32,
        veh_len: f32,
        skip_idx: usize,
    ) -> bool {
        let next_bucket = &self.lane_buckets[self.bucket_index(out_road, out_lane)];
        let next_start_r = graph.nodes[graph.edges[out_road].start_node].radius;
        if !is_roundabout_node {
            return match next_bucket.first() {
                Some(&(_, rear_idx)) if rear_idx != skip_idx => {
                    let rear = &self.vehicles[rear_idx];
                    if allow_rolling_tail && rear.current_speed >= 2.5 {
                        return true;
                    }
                    let rear_bumper = rear.distance_along_road - rear.length * 0.5;
                    rear_bumper > next_start_r + veh_len * 0.5 + 1.2
                }
                _ => true,
            };
        }

        let mut count_inside_exit = 0usize;
        for &(_, rear_idx) in next_bucket {
            if rear_idx == skip_idx {
                continue;
            }
            let rear = &self.vehicles[rear_idx];
            if rear.distance_along_road < next_start_r {
                if rear.current_speed < 1.2 {
                    return false;
                }
                count_inside_exit += 1;
                continue;
            }
            let rear_bumper = rear.distance_along_road - rear.length * 0.5;
            let extra_space = count_inside_exit as f32 * (veh_len + self.idm.min_gap);
            return rear_bumper > node_r + veh_len * 0.5 + 1.2 + extra_space;
        }
        true
    }

    fn downstream_facility_has_room(
        &self,
        facility_id: FacilityId,
        is_roundabout_node: bool,
        host_r: f32,
        veh_len: f32,
    ) -> bool {
        if !is_roundabout_node {
            return self
                .earliest_entering_rear(facility_id)
                .is_none_or(|(rear_d, _)| rear_d > host_r + veh_len * 0.5 + 1.4);
        }

        let mut count_inside = 0usize;
        let mut earliest_past_r: Option<f32> = None;
        for v in &self.vehicles {
            if let Some(FacilityDrive::Entering {
                facility_id: fid,
                dist,
                ..
            }) = v.facility_drive
            {
                if fid != facility_id {
                    continue;
                }
                if dist < host_r {
                    if v.current_speed < 1.2 {
                        return false;
                    }
                    count_inside += 1;
                } else {
                    let rear = dist - v.length * 0.5;
                    if earliest_past_r.is_none_or(|best| rear < best) {
                        earliest_past_r = Some(rear);
                    }
                }
            }
        }
        match earliest_past_r {
            Some(rear_d) => {
                let extra_space = count_inside as f32 * (veh_len + self.idm.min_gap);
                rear_d > host_r + veh_len * 0.5 + 1.4 + extra_space
            }
            None => true,
        }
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
        self.vehicle_pose_at_offset(graph, logistics, vehicle, 0.0)
    }

    /// Computes a 2D pose shifted longitudinally along the vehicle's active trajectory by
    /// `offset_m` (`+` forward toward the cab, `-` backward toward trailing cargo beds),
    /// articulating smoothly across road-to-road corners, roundabouts, and facility driveways.
    pub fn vehicle_pose_at_offset(
        &self,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        vehicle: &Vehicle,
        offset_m: f32,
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
                    let host_r = graph.nodes[fac.host_node].radius.max(0.1);
                    let in_edge = &graph.edges[from_road];
                    let in_len = in_edge.length();
                    let s = dist + offset_m;
                    let sample = if s >= host_r {
                        fac.sample_inbound_at(bay_index, s)
                    } else if s >= -host_r {
                        let u = (0.5 + 0.5 * (s / host_r)).clamp(0.0, 1.0);
                        let p_start = in_edge.sample_lane((in_len - host_r).max(0.0), from_lane);
                        let p_end = fac.driveway_inbound_sample(host_r);
                        let rb = Self::roundabout_params_for_facility_entry(
                            graph,
                            logistics,
                            from_road,
                            from_lane,
                            facility_id,
                        );
                        Self::sample_junction_blend(rb, p_start, p_end, u)
                    } else {
                        in_edge.sample_lane((in_len + s).clamp(0.0, in_len), from_lane)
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
                    let host_r = graph.nodes[fac.host_node].radius.max(0.1);
                    let safe_bay = path_bay_index.min(fac.bays.len().saturating_sub(1));
                    let total_len = fac.outbound_total_length(safe_bay);
                    let s = dist + offset_m;
                    if s < 0.0 {
                        let sample0 = fac.sample_outbound_at(safe_bay, 0.0);
                        return VehiclePose {
                            position: sample0.position + sample0.tangent * s,
                            heading: sample0.tangent,
                        };
                    }
                    let sample = if s > total_len - host_r {
                        if let Some((out_road, out_lane)) = out_route {
                            let excess = s - (total_len - host_r);
                            let out_edge = &graph.edges[out_road];
                            let out_len = out_edge.length();
                            if excess <= 2.0 * host_r {
                                let u = (0.5 * excess / host_r).clamp(0.0, 1.0);
                                let p_start = fac.driveway_outbound_sample(
                                    (fac.driveway_length() - host_r).max(0.0),
                                );
                                let p_end = out_edge.sample_lane(host_r.min(out_len), out_lane);
                                let rb = Self::roundabout_params_for_facility_exit(
                                    graph,
                                    logistics,
                                    facility_id,
                                    out_road,
                                    out_lane,
                                );
                                Self::sample_junction_blend(rb, p_start, p_end, u)
                            } else {
                                let d_out = (host_r + (excess - 2.0 * host_r)).clamp(0.0, out_len);
                                out_edge.sample_lane(d_out, out_lane)
                            }
                        } else {
                            fac.sample_outbound_at(safe_bay, s)
                        }
                    } else {
                        fac.sample_outbound_at(safe_bay, s)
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
                        position: bay.world_pos + bay.heading * offset_m,
                        heading: bay.heading,
                    };
                }
            }
        }

        let edge = &graph.edges[vehicle.road_id];
        let start_r = graph.nodes[edge.start_node].radius.max(0.1);
        let end_r = graph.nodes[edge.end_node].radius.max(0.1);
        let edge_len = edge.length();
        let s = vehicle.distance_along_road + offset_m;

        if s > edge_len - end_r {
            if let Some((next_road_id, next_lane)) = vehicle.next_route {
                let excess = s - (edge_len - end_r);
                let next_edge = &graph.edges[next_road_id];
                let next_len = next_edge.length();
                let sample = if excess <= 2.0 * end_r {
                    let u = (0.5 * excess / end_r).clamp(0.0, 1.0);
                    let p_start = edge.sample_lane((edge_len - end_r).max(0.0), vehicle.lane_index);
                    let p_end = next_edge.sample_lane(end_r.min(next_len), next_lane);
                    let rb = Self::roundabout_params_for_transition(
                        graph,
                        vehicle.road_id,
                        vehicle.lane_index,
                        next_road_id,
                        next_lane,
                    );
                    Self::sample_junction_blend(rb, p_start, p_end, u)
                } else {
                    let d_next = (end_r + (excess - 2.0 * end_r)).clamp(0.0, next_len);
                    next_edge.sample_lane(d_next, next_lane)
                };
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
                let fac = &logistics.facilities[fid];
                let excess = s - (edge_len - end_r);
                let sample = if excess <= 2.0 * end_r {
                    let u = (0.5 * excess / end_r).clamp(0.0, 1.0);
                    let p_start = edge.sample_lane((edge_len - end_r).max(0.0), vehicle.lane_index);
                    let p_end = fac.driveway_inbound_sample(end_r);
                    let rb = Self::roundabout_params_for_facility_entry(
                        graph,
                        logistics,
                        vehicle.road_id,
                        vehicle.lane_index,
                        fid,
                    );
                    Self::sample_junction_blend(rb, p_start, p_end, u)
                } else {
                    fac.sample_inbound_at(Some(0), end_r + (excess - 2.0 * end_r))
                };
                return VehiclePose {
                    position: sample.position,
                    heading: sample.tangent,
                };
            }
        }

        if s < start_r {
            if let Some((prev_road_id, prev_lane)) = vehicle.prev_route {
                let prev_edge = &graph.edges[prev_road_id];
                let prev_len = prev_edge.length();
                let sample = if s >= -start_r {
                    let u = (0.5 + 0.5 * (s / start_r)).clamp(0.0, 1.0);
                    let p_start = prev_edge.sample_lane((prev_len - start_r).max(0.0), prev_lane);
                    let p_end = edge.sample_lane(start_r.min(edge_len), vehicle.lane_index);
                    let rb = Self::roundabout_params_for_transition(
                        graph,
                        prev_road_id,
                        prev_lane,
                        vehicle.road_id,
                        vehicle.lane_index,
                    );
                    Self::sample_junction_blend(rb, p_start, p_end, u)
                } else {
                    prev_edge.sample_lane((prev_len + s).clamp(0.0, prev_len), prev_lane)
                };
                return VehiclePose {
                    position: sample.position,
                    heading: sample.tangent,
                };
            }
            if let Some((fid, safe_bay)) = vehicle.prev_facility_exit {
                let fac = &logistics.facilities[fid];
                let sample = if s >= -start_r {
                    let u = (0.5 + 0.5 * (s / start_r)).clamp(0.0, 1.0);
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
                    Self::sample_junction_blend(rb, p_start, p_end, u)
                } else {
                    let total_exit = fac.outbound_total_length(safe_bay);
                    fac.sample_outbound_at(safe_bay, (total_exit + s).max(0.0))
                };
                return VehiclePose {
                    position: sample.position,
                    heading: sample.tangent,
                };
            }
        }

        if s < 0.0 {
            let sample = edge.sample_lane(0.0, vehicle.lane_index);
            return VehiclePose {
                position: sample.position + sample.tangent * s,
                heading: sample.tangent,
            };
        }
        if s > edge_len {
            let sample = edge.sample_lane(edge_len, vehicle.lane_index);
            return VehiclePose {
                position: sample.position + sample.tangent * (s - edge_len),
                heading: sample.tangent,
            };
        }
        let sample = edge.sample_lane(s, vehicle.lane_index);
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

    /// Counts all delivery trucks owned by `(source_id -> dest_id)`, including trucks waiting
    /// in any facility's spawn queue until a bay opens.
    pub fn total_trucks_on_route(
        &self,
        logistics: &LogisticsWorld,
        source_id: FacilityId,
        dest_id: FacilityId,
    ) -> usize {
        self.trucks_on_route(source_id, dest_id)
            + logistics.queued_spawns_for_route(source_id, dest_id)
    }

    /// Returns true if every active and queued truck on `(source_id, dest_id)` matches `expected_type`.
    pub fn route_trucks_uniform_of_type(
        &self,
        source_id: FacilityId,
        dest_id: FacilityId,
        expected_type: TruckType,
    ) -> bool {
        self.vehicles
            .iter()
            .filter_map(|v| v.as_truck())
            .filter(|t| t.source_id == source_id && t.dest_id == dest_id)
            .all(|t| t.truck_type == expected_type && t.max_load == expected_type.capacity())
    }

    /// Upgrades all active and queued trucks currently assigned to `route_id` uniformly to `to_type`.
    /// If the route currently has 0 active or queued trucks, switches its assigned type for free.
    pub fn upgrade_all_route_trucks(
        &mut self,
        graph: &RoadGraph,
        logistics: &mut LogisticsWorld,
        route_id: RouteId,
        to_type: TruckType,
    ) -> bool {
        let Some(route) = logistics.routes.get(route_id) else {
            return false;
        };
        let total_trucks = self.total_trucks_on_route(logistics, route.source_id, route.dest_id);
        let Some((src, dst, new_type, _cost)) =
            logistics.try_upgrade_route_trucks(route_id, total_trucks, to_type)
        else {
            return false;
        };

        let new_len = new_type.length();
        let new_width = new_type.width();
        let new_color = new_type.chassis_color();
        let new_cap = new_type.capacity();

        for fac in &mut logistics.facilities {
            for q in &mut fac.spawn_queue {
                if q.source_id == src && q.dest_id == dst {
                    q.truck_type = new_type;
                }
            }
        }

        for v in &mut self.vehicles {
            let VehicleRole::DeliveryTruck(mut truck) = v.role else {
                continue;
            };
            if truck.source_id != src || truck.dest_id != dst {
                continue;
            }
            let old_len = v.length;
            v.length = new_len;
            v.width = new_width;
            v.color = new_color;

            if new_len > old_len {
                if v.is_on_road() && !v.intersection_cleared {
                    let edge = &graph.edges[v.road_id];
                    let end_r = graph.nodes[edge.end_node].radius;
                    let stop_line_d = edge.stop_line_distance(end_r);
                    let old_front = v.distance_along_road + old_len * 0.5;
                    let new_front = v.distance_along_road + new_len * 0.5;
                    if old_front <= stop_line_d + 0.15 && new_front > stop_line_d - 0.15 {
                        v.distance_along_road = (stop_line_d - new_len * 0.5 - 0.15).max(0.0);
                    }
                } else if let Some(FacilityDrive::Exiting {
                    facility_id,
                    path_bay_index,
                    ref mut dist,
                    intersection_cleared: false,
                    ..
                }) = v.facility_drive
                {
                    let fac = &logistics.facilities[facility_id];
                    let safe_bay = path_bay_index.min(fac.bays.len().max(1) - 1);
                    let total_len = fac.outbound_total_length(safe_bay);
                    let host_r = graph.nodes[fac.host_node].radius;
                    let stop_line_d = (total_len - host_r - 1.2)
                        .max(fac.bays[safe_bay].exit_to_gate.length() + 1.0);
                    let old_front = *dist + old_len * 0.5;
                    let new_front = *dist + new_len * 0.5;
                    if old_front <= stop_line_d + 0.15 && new_front > stop_line_d - 0.15 {
                        *dist = (stop_line_d - new_len * 0.5 - 0.15).max(0.0);
                    }
                }
            }

            truck.truck_type = new_type;
            truck.max_load = new_cap;
            v.role = VehicleRole::DeliveryTruck(truck);
        }

        true
    }

    /// Purchases and spawns a new delivery truck of the route's current uniform type from its Source.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn purchase_and_spawn_route_truck(
        &mut self,
        graph: &RoadGraph,
        logistics: &mut LogisticsWorld,
        route_id: RouteId,
    ) -> bool {
        let Some(route) = logistics.routes.get(route_id) else {
            return false;
        };
        self.purchase_and_spawn_route_truck_of_type_at(
            graph,
            logistics,
            route_id,
            route.truck_type,
            route.source_id,
        )
        .is_some()
    }

    /// Purchases and spawns a new delivery truck of `requested_type` on `route_id` from its Source
    /// (spawning inside an open Source bay immediately, or queuing at the Source until a bay opens).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn purchase_and_spawn_route_truck_of_type(
        &mut self,
        graph: &RoadGraph,
        logistics: &mut LogisticsWorld,
        route_id: RouteId,
        requested_type: TruckType,
    ) -> bool {
        let Some(source_id) = logistics.routes.get(route_id).map(|r| r.source_id) else {
            return false;
        };
        self.purchase_and_spawn_route_truck_of_type_at(
            graph,
            logistics,
            route_id,
            requested_type,
            source_id,
        )
        .is_some()
    }

    /// Purchases and spawns a new delivery truck of the route's current type from `origin_facility_id`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn purchase_and_spawn_route_truck_at(
        &mut self,
        graph: &RoadGraph,
        logistics: &mut LogisticsWorld,
        route_id: RouteId,
        origin_facility_id: FacilityId,
    ) -> Option<bool> {
        let route_type = logistics.routes.get(route_id)?.truck_type;
        self.purchase_and_spawn_route_truck_of_type_at(
            graph,
            logistics,
            route_id,
            route_type,
            origin_facility_id,
        )
    }

    /// Purchases a new delivery truck of `requested_type` on `route_id` from `origin_facility_id`.
    /// Enforces route uniformity across active and queued trucks; spawns directly inside an open
    /// bay at `origin_facility_id`, or places the truck into `origin_facility_id`'s spawn queue.
    ///
    /// Returns:
    /// - `Some(true)` if the purchased truck spawned immediately into an open bay,
    /// - `Some(false)` if the purchased truck was placed into the building's spawn queue,
    /// - `None` if invalid, unlicensed, non-uniform, or insufficient credits.
    pub fn purchase_and_spawn_route_truck_of_type_at(
        &mut self,
        _graph: &RoadGraph,
        logistics: &mut LogisticsWorld,
        route_id: RouteId,
        requested_type: TruckType,
        origin_facility_id: FacilityId,
    ) -> Option<bool> {
        if !logistics.is_truck_licensed(requested_type) {
            return None;
        }
        let route = logistics.routes.get(route_id)?;
        let source_id = route.source_id;
        let dest_id = route.dest_id;
        if origin_facility_id != source_id && origin_facility_id != dest_id {
            return None;
        }
        let total_count = self.total_trucks_on_route(logistics, source_id, dest_id);
        let active_count = self.trucks_on_route(source_id, dest_id);
        let queued_uniform = logistics
            .facilities
            .iter()
            .flat_map(|f| f.spawn_queue.iter())
            .filter(|q| q.source_id == source_id && q.dest_id == dest_id)
            .all(|q| q.truck_type == requested_type);
        if total_count > 0
            && (route.truck_type != requested_type
                || (active_count > 0
                    && !self.route_trucks_uniform_of_type(source_id, dest_id, requested_type))
                || !queued_uniform)
        {
            return None;
        }
        if total_count == 0 && route.truck_type != requested_type {
            if !logistics.set_empty_route_truck_type(route_id, requested_type, 0) {
                return None;
            }
        }

        let Some((src, dst, commodity, truck_type)) = logistics.try_purchase_route_truck(route_id)
        else {
            return None;
        };

        let spawn = QueuedTruckSpawn {
            source_id: src,
            dest_id: dst,
            commodity,
            truck_type,
        };
        logistics.facilities[origin_facility_id]
            .spawn_queue
            .push(spawn);
        self.spawn_queued_trucks_for_facility(logistics, origin_facility_id);
        let spawned_now = logistics.facilities[origin_facility_id]
            .spawn_queue
            .is_empty();
        Some(spawned_now)
    }

    /// Spawns queued trucks at `facility_id` into currently unoccupied bays in FIFO order.
    /// Returns how many queued trucks were spawned.
    pub fn spawn_queued_trucks_for_facility(
        &mut self,
        logistics: &mut LogisticsWorld,
        facility_id: FacilityId,
    ) -> usize {
        let mut spawned = 0usize;
        while logistics
            .facilities
            .get(facility_id)
            .is_some_and(|f| !f.spawn_queue.is_empty() && f.find_free_bay().is_some())
        {
            let spawn = logistics.facilities[facility_id].spawn_queue.remove(0);
            if self.spawn_truck_in_bay(logistics, facility_id, spawn).is_some() {
                spawned += 1;
            } else {
                logistics.facilities[facility_id].spawn_queue.insert(0, spawn);
                break;
            }
        }
        spawned
    }

    /// Spawns queued trucks into newly opened facility bays, alternating fairly with incoming
    /// trucks waiting on the facility driveway so neither side can starve under continuous load.
    fn process_facility_spawn_queues(
        &mut self,
        graph: &RoadGraph,
        logistics: &mut LogisticsWorld,
        flip_on_yield: bool,
    ) {
        let fac_count = logistics.facilities.len();
        for fid in 0..fac_count {
            if logistics.facilities[fid].spawn_queue.is_empty() {
                continue;
            }

            let waiting_entering = self.count_waiting_entering_trucks(graph, logistics, fid);
            let mut free_bays = logistics.facilities[fid]
                .bays
                .iter()
                .filter(|b| b.is_free())
                .count();

            while free_bays > 0 && !logistics.facilities[fid].spawn_queue.is_empty() {
                let spawn_now = if waiting_entering == 0 || free_bays > waiting_entering {
                    true
                } else if logistics.facilities[fid].prefer_spawn_queue {
                    logistics.facilities[fid].prefer_spawn_queue = false;
                    true
                } else {
                    if flip_on_yield {
                        logistics.facilities[fid].prefer_spawn_queue = true;
                    }
                    false
                };

                if !spawn_now {
                    break;
                }

                let spawn = logistics.facilities[fid].spawn_queue.remove(0);
                if self.spawn_truck_in_bay(logistics, fid, spawn).is_some() {
                    free_bays -= 1;
                } else {
                    logistics.facilities[fid].spawn_queue.insert(0, spawn);
                    break;
                }
            }
        }
    }

    /// Counts trucks approaching `facility_id`'s interior bay gate that are currently eligible to
    /// claim an open bay (`bay_index.is_none()` and past the gate threshold).
    fn count_waiting_entering_trucks(
        &self,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        facility_id: FacilityId,
    ) -> usize {
        let host_node = logistics.facilities[facility_id].host_node;
        let host_r = graph.nodes[host_node].radius;
        let dw_len = logistics.facilities[facility_id].driveway_length();

        self.vehicles
            .iter()
            .filter(|v| {
                let gate_stop_d = (dw_len - 1.2).max(host_r + v.length * 0.5 + 1.0);
                let gate_threshold = host_r.min(gate_stop_d * 0.5);
                matches!(
                    v.facility_drive,
                    Some(FacilityDrive::Entering {
                        facility_id: fid,
                        bay_index: None,
                        dist,
                        ..
                    }) if fid == facility_id && dist >= gate_threshold
                )
            })
            .count()
    }

    /// Claims a free bay at `origin_facility_id` and spawns `spawn` docked inside it.
    fn spawn_truck_in_bay(
        &mut self,
        logistics: &mut LogisticsWorld,
        origin_facility_id: FacilityId,
        spawn: QueuedTruckSpawn,
    ) -> Option<usize> {
        if logistics.facilities.get(origin_facility_id).is_none() {
            return None;
        }
        let new_id = self.vehicles.iter().map(|v| v.id).max().map_or(0, |m| m + 1);
        let target_speed = self.truck_speed;
        let truck_type = spawn.truck_type;

        let (bay_idx, initial_activity, initial_progress, phase) =
            if origin_facility_id == spawn.source_id {
                let bay_idx = logistics.facilities[origin_facility_id]
                    .claim_free_bay(new_id, BayActivity::Loading)?;
                (
                    bay_idx,
                    BayActivity::Loading,
                    0.0,
                    TruckPhase::LoadingAtSource {
                        bay_index: bay_idx,
                        wait_timer: 0.0,
                        transfer_accum: 0.0,
                    },
                )
            } else if origin_facility_id == spawn.dest_id {
                let bay_idx = logistics.facilities[origin_facility_id]
                    .claim_free_bay(new_id, BayActivity::ReadyToExit)?;
                (
                    bay_idx,
                    BayActivity::ReadyToExit,
                    1.0,
                    TruckPhase::WaitingToDispatch {
                        facility_id: origin_facility_id,
                        bay_index: bay_idx,
                        next_phase_to_dest: false,
                    },
                )
            } else {
                return None;
            };

        if let Some(bay) = logistics.facilities[origin_facility_id]
            .bays
            .get_mut(bay_idx)
        {
            bay.activity = initial_activity;
            bay.progress = initial_progress;
        }

        self.vehicles.push(Vehicle {
            id: new_id,
            road_id: 0,
            lane_index: 0,
            distance_along_road: 0.0,
            current_speed: 0.0,
            length: truck_type.length(),
            width: truck_type.width(),
            target_speed,
            color: truck_type.chassis_color(),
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
                source_id: spawn.source_id,
                dest_id: spawn.dest_id,
                commodity: spawn.commodity,
                truck_type,
                cargo: 0,
                max_load: truck_type.capacity(),
                phase,
                round_trips_completed: 0,
            }),
        });

        Some(bay_idx)
    }

    /// Clears uncommitted upcoming intersection turns for trucks on `(source_id, dest_id)`
    /// heading in `dir` so they immediately adopt a newly edited or reset path.
    pub fn refresh_pending_truck_routes(
        &mut self,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        source_id: FacilityId,
        dest_id: FacilityId,
        dir: RouteDirection,
    ) {
        let want_to_dest = dir == RouteDirection::ToDestination;
        for v in &mut self.vehicles {
            let VehicleRole::DeliveryTruck(truck) = v.role else {
                continue;
            };
            if truck.source_id != source_id || truck.dest_id != dest_id {
                continue;
            }
            let matches_dir = match truck.phase {
                TruckPhase::HeadingToDestination => want_to_dest,
                TruckPhase::HeadingToSource => !want_to_dest,
                TruckPhase::WaitingToDispatch {
                    next_phase_to_dest, ..
                } => next_phase_to_dest == want_to_dest,
                _ => false,
            };
            if !matches_dir {
                continue;
            }

            if let Some(FacilityDrive::Exiting {
                ref mut out_route,
                intersection_cleared,
                ..
            }) = v.facility_drive
            {
                if !intersection_cleared && v.claimed_node.is_none() {
                    *out_route = None;
                }
            } else if v.is_on_road() && !v.intersection_cleared && v.claimed_node.is_none() {
                let end_r = graph.nodes[graph.edges[v.road_id].end_node].radius;
                if v.distance_along_road <= (graph.edges[v.road_id].length() - end_r).max(0.0) {
                    let target_fid = if want_to_dest { dest_id } else { source_id };
                    if logistics.facilities[target_fid].host_node
                        != graph.edges[v.road_id].end_node
                    {
                        v.next_route = None;
                    }
                }
            }
        }
    }

    /// Picks the single deterministic outgoing `(road_id, lane_index)` leaving `curr_node`
    /// along the route's configured path (or shortest distance fallback if off-path).
    #[allow(clippy::too_many_arguments)]
    fn choose_truck_route_from_node(
        &mut self,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        curr_node: NodeId,
        source_id: FacilityId,
        dest_id: FacilityId,
        target_fid: FacilityId,
        prev_road: Option<RoadId>,
    ) -> Option<(RoadId, LaneIndex)> {
        let target_host = logistics.facilities.get(target_fid)?.host_node;
        if curr_node == target_host {
            return None;
        }
        let end_node = &graph.nodes[curr_node];
        if end_node.outgoing_roads.is_empty() {
            return None;
        }

        let path_road = logistics
            .active_path_for_truck(source_id, dest_id, target_fid)
            .and_then(|path| {
                if let Some(pr) = prev_road {
                    if let Some(pos) = path.iter().position(|&r| r == pr) {
                        if let Some(&next_r) = path.get(pos + 1) {
                            if graph.edges[next_r].start_node == curr_node {
                                return Some(next_r);
                            }
                        }
                    }
                }
                path.iter()
                    .copied()
                    .find(|&rid| graph.edges[rid].start_node == curr_node)
            });

        let next_road = if let Some(rid) = path_road {
            rid
        } else if let Some(shortest) = graph.shortest_path_by_distance(curr_node, target_host) {
            if let Some(&first_road) = shortest.first() {
                first_road
            } else {
                return None;
            }
        } else {
            end_node.outgoing_roads[0]
        };

        let lane_count = graph.edges[next_road].lanes.len().max(1);
        let next_lane = if lane_count > 1 && self.rng.next_f32() < 0.35 {
            self.rng.next_usize(lane_count)
        } else {
            0
        };

        Some((next_road, next_lane))
    }

    /// Picks the single deterministic outgoing `(road_id, lane_index)` toward `target_fid`.
    #[allow(clippy::too_many_arguments)]
    fn choose_truck_route(
        &mut self,
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        road_id: RoadId,
        current_lane: LaneIndex,
        source_id: FacilityId,
        dest_id: FacilityId,
        target_fid: FacilityId,
    ) -> Option<(RoadId, LaneIndex)> {
        let curr_node = graph.edges[road_id].end_node;
        let (next_road, _) = self.choose_truck_route_from_node(
            graph,
            logistics,
            curr_node,
            source_id,
            dest_id,
            target_fid,
            Some(road_id),
        )?;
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
        let yield_other = graph
            .edges
            .iter()
            .find(|e| e.end_node == 1 && e.start_node != 0)
            .unwrap()
            .id;
        graph.nodes[1].rule = TrafficRule::Yield {
            yield_arm: YieldArm::IncomingRoad(yield_other),
            secondary_arm: None,
        };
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
                truck_type: TruckType::Medium,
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
                truck_type: TruckType::Medium,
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
                truck_type: TruckType::Heavy,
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
                truck_type: TruckType::Heavy,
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
        // Simulate 60 seconds so trucks complete real Farm <-> Market deliveries across the 4x4 grid.
        for _ in 0..3600 {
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
            logistics.destination().total_delivered >= 4,
            "Expected at least 4 circles delivered across round trips with 2-item trucks, got {}",
            logistics.destination().total_delivered
        );
    }

    #[test]
    fn purchasing_route_trucks_spawns_into_bays_and_queues_without_road_spawn() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        logistics.credits = 2000;
        let src_id = logistics.source_id;
        let dst_id = logistics.dest_id;
        logistics.facilities[src_id].inventory = 15;

        let mut sim = TrafficSimulation::new(99);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 0, 0);
        assert!(sim.vehicles.is_empty());
        assert_eq!(logistics.total_queued_spawns(), 0);
        assert_eq!(logistics.source().bays.len(), 1);

        // Truck #1 spawns directly into Farm bay 0 and starts loading.
        assert_eq!(
            sim.purchase_and_spawn_route_truck_at(&graph, &mut logistics, 0, src_id),
            Some(true)
        );
        assert_eq!(sim.vehicles.len(), 1);
        assert_eq!(logistics.source().occupied_bays(), 1);
        assert_eq!(logistics.source().queued_spawn_count(), 0);
        assert!(!sim.vehicles[0].is_on_road());
        assert!(matches!(
            sim.vehicles[0].as_truck().unwrap().phase,
            TruckPhase::LoadingAtSource { bay_index: 0, .. }
        ));

        // Single Level 1 bay is full, so Trucks #2 and #3 wait in Farm's spawn queue rather than
        // spawning onto random roads.
        assert_eq!(
            sim.purchase_and_spawn_route_truck_at(&graph, &mut logistics, 0, src_id),
            Some(false)
        );
        assert_eq!(
            sim.purchase_and_spawn_route_truck_at(&graph, &mut logistics, 0, src_id),
            Some(false)
        );
        assert_eq!(sim.vehicles.len(), 1);
        assert_eq!(logistics.source().queued_spawn_count(), 2);
        assert_eq!(sim.total_trucks_on_route(&logistics, src_id, dst_id), 3);

        // Once Truck #1 loads and exits its bay, Truck #2 automatically spawns into bay 0 to load.
        let dt = 1.0 / 60.0;
        let mut truck2_spawned = false;
        for _ in 0..(40 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
            if sim.vehicles.len() == 2 {
                truck2_spawned = true;
                break;
            }
        }
        assert!(
            truck2_spawned,
            "Queued Truck #2 should spawn into Farm bay as soon as Truck #1 exits"
        );
        assert_eq!(logistics.source().queued_spawn_count(), 1);
        assert!(!sim.vehicles[1].is_on_road());
        assert!(matches!(
            sim.vehicles[1].as_truck().unwrap().phase,
            TruckPhase::LoadingAtSource { bay_index: 0, .. }
        ));

        // Continuing simulation allows Truck #3 to spawn into the opened bay as well.
        for _ in 0..(40 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
            if sim.vehicles.len() == 3 {
                break;
            }
        }
        assert_eq!(sim.vehicles.len(), 3);
        assert_eq!(logistics.source().queued_spawn_count(), 0);
        assert_eq!(sim.total_trucks_on_route(&logistics, src_id, dst_id), 3);
    }

    #[test]
    fn purchasing_truck_at_destination_spawns_in_dest_bay_and_departs_to_source() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        logistics.credits = 2000;
        let src_id = logistics.source_id;
        let dst_id = logistics.dest_id;
        logistics.facilities[src_id].inventory = 15;

        let mut sim = TrafficSimulation::new(107);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 0, 0);

        // Adding a truck from Market spawns inside Market bay 0 ready to depart to Farm.
        assert_eq!(
            sim.purchase_and_spawn_route_truck_at(&graph, &mut logistics, 0, dst_id),
            Some(true)
        );
        assert_eq!(sim.vehicles.len(), 1);
        assert_eq!(logistics.destination().occupied_bays(), 1);
        assert_eq!(logistics.destination().total_delivered, 0);
        assert_eq!(
            sim.vehicles[0].as_truck().unwrap().phase,
            TruckPhase::WaitingToDispatch {
                facility_id: dst_id,
                bay_index: 0,
                next_phase_to_dest: false,
            }
        );
        assert_eq!(sim.vehicles[0].as_truck().unwrap().round_trips_completed, 0);

        // Adding a second truck at Market while bay 0 is occupied queues it at Market.
        assert_eq!(
            sim.purchase_and_spawn_route_truck_at(&graph, &mut logistics, 0, dst_id),
            Some(false)
        );
        assert_eq!(sim.vehicles.len(), 1);
        assert_eq!(logistics.destination().queued_spawn_count(), 1);

        let dt = 1.0 / 60.0;
        let mut truck2_spawned = false;
        let mut any_heading_to_source = false;
        for _ in 0..(260 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
            if matches!(
                sim.vehicles[0].as_truck().unwrap().phase,
                TruckPhase::HeadingToSource
            ) {
                any_heading_to_source = true;
            }
            if sim.vehicles.len() == 2 {
                truck2_spawned = true;
            }
            if truck2_spawned && logistics.destination().total_delivered >= 4 {
                break;
            }
        }
        assert!(any_heading_to_source);
        assert!(truck2_spawned);
        assert_eq!(logistics.destination().queued_spawn_count(), 0);
        assert!(
            logistics.destination().total_delivered >= 4,
            "Expected trucks spawned at Market to reach Farm, load, and complete deliveries, got {}",
            logistics.destination().total_delivered
        );
    }

    #[test]
    fn add_bay_upgrade_drains_queued_trucks_into_new_bay() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        logistics.credits = 2000;
        let src_id = logistics.source_id;

        let mut sim = TrafficSimulation::new(113);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 0, 0);

        assert_eq!(
            sim.purchase_and_spawn_route_truck_at(&graph, &mut logistics, 0, src_id),
            Some(true)
        );
        assert_eq!(
            sim.purchase_and_spawn_route_truck_at(&graph, &mut logistics, 0, src_id),
            Some(false)
        );
        assert_eq!(
            sim.purchase_and_spawn_route_truck_at(&graph, &mut logistics, 0, src_id),
            Some(false)
        );
        assert_eq!(logistics.source().queued_spawn_count(), 2);

        // Upgrading Farm to 2 bays + draining queued trucks fills bay 1 immediately while paused.
        assert!(logistics.buy_upgrade(
            src_id,
            crate::logistics::NodeUpgradeKind::AddBay,
            &mut graph
        ));
        assert_eq!(sim.spawn_queued_trucks_for_facility(&mut logistics, src_id), 1);
        assert_eq!(logistics.source().bays.len(), 2);
        assert_eq!(logistics.source().occupied_bays(), 2);
        assert_eq!(logistics.source().queued_spawn_count(), 1);
        assert_eq!(sim.vehicles.len(), 2);
        assert!(matches!(
            sim.vehicles[1].as_truck().unwrap().phase,
            TruckPhase::LoadingAtSource { bay_index: 1, .. }
        ));
    }

    #[test]
    fn spawn_queue_and_incoming_trucks_alternate_fairly_at_bay() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        logistics.credits = 2000;
        let src_id = logistics.source_id;
        let dst_id = logistics.dest_id;
        logistics.facilities[src_id].inventory = 20;

        let mut sim = TrafficSimulation::new(127);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 0, 0);

        // 1. Truck #0 spawns in Farm bay 0.
        assert_eq!(
            sim.purchase_and_spawn_route_truck_at(&graph, &mut logistics, 0, src_id),
            Some(true)
        );
        assert_eq!(sim.vehicles[0].id, 0);

        // 2. Place incoming Truck #1 outside the interior bay gate waiting for bay 0.
        let host_node = logistics.facilities[src_id].host_node;
        let host_r = graph.nodes[host_node].radius;
        let dw_len = logistics.facilities[src_id].driveway_length();
        let default_type = TruckType::DEFAULT;
        let gate_stop_d = (dw_len - 1.2).max(host_r + default_type.length() * 0.5 + 1.0);
        let incoming_road = graph.nodes[host_node].incoming_roads[0];
        sim.vehicles.push(Vehicle {
            id: 1,
            road_id: incoming_road,
            lane_index: 0,
            distance_along_road: 0.0,
            current_speed: 0.0,
            length: default_type.length(),
            width: default_type.width(),
            target_speed: sim.truck_speed,
            color: default_type.chassis_color(),
            brake_intensity: 0.0,
            next_route: None,
            prev_route: None,
            prev_facility_exit: None,
            facility_drive: Some(FacilityDrive::Entering {
                facility_id: src_id,
                bay_index: None,
                dist: gate_stop_d,
                from_road: incoming_road,
                from_lane: 0,
            }),
            stop_wait_time: 0.0,
            intersection_cleared: false,
            claimed_node: None,
            trips_completed: 0,
            role: VehicleRole::DeliveryTruck(TruckState {
                source_id: src_id,
                dest_id: dst_id,
                commodity: logistics.routes[0].commodity,
                truck_type: default_type,
                cargo: 0,
                max_load: default_type.capacity(),
                phase: TruckPhase::HeadingToSource,
                round_trips_completed: 0,
            }),
        });

        // 3. Queue two additional trucks (#2 and #3) in Farm's spawn queue.
        assert_eq!(
            sim.purchase_and_spawn_route_truck_at(&graph, &mut logistics, 0, src_id),
            Some(false)
        );
        assert_eq!(
            sim.purchase_and_spawn_route_truck_at(&graph, &mut logistics, 0, src_id),
            Some(false)
        );
        assert_eq!(logistics.facilities[src_id].spawn_queue.len(), 2);

        let dt = 1.0 / 60.0;
        let mut first_replacement: Option<usize> = None;
        let mut second_replacement: Option<usize> = None;

        for _ in 0..(90 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
            let occ = logistics.facilities[src_id].bays[0].occupant;
            if let Some(id) = occ {
                if id != 0 && first_replacement.is_none() {
                    first_replacement = Some(id);
                } else if first_replacement.is_some()
                    && Some(id) != first_replacement
                    && second_replacement.is_none()
                {
                    second_replacement = Some(id);
                    break;
                }
            }
        }

        // First freed slot goes to queued Truck #2 (`prefer_spawn_queue` starts true),
        // then next freed slot goes to incoming Truck #1 instead of starving behind queued Truck #3.
        assert_eq!(first_replacement, Some(2));
        assert_eq!(second_replacement, Some(1));

        // Incoming Truck #1 claimed bay 0 while queued Truck #3 waited cleanly for turn 3.
        for _ in 0..(40 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
            if logistics.facilities[src_id].spawn_queue.is_empty() {
                break;
            }
        }
        assert!(logistics.facilities[src_id].spawn_queue.is_empty());
        assert_eq!(sim.vehicles.len(), 4);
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
            logistics_a.destination().total_delivered >= 2,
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
            .find(|e| e.start_node == 5 && e.end_node == 1)
            .unwrap()
            .id;
        let straight_road = graph
            .edges
            .iter()
            .find(|e| e.start_node == 5 && e.end_node == 6)
            .unwrap()
            .id;
        let right_road = graph
            .edges
            .iter()
            .find(|e| e.start_node == 5 && e.end_node == 9)
            .unwrap()
            .id;

        for (label, out_road) in [
            ("LeftTurn", left_road),
            ("Straight", straight_road),
            ("RightTurn", right_road),
        ] {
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

            for _ in 0..720 {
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
                truck_type: TruckType::Medium,
                cargo: 3,
                max_load: TruckType::Medium.capacity(),
                phase: TruckPhase::HeadingToDestination,
                round_trips_completed: 0,
            }),
        );
        truck.length = TruckType::Medium.length();
        truck.width = TruckType::Medium.width();
        truck.target_speed = DEFAULT_TRUCK_SPEED;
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
                    truck_type: TruckType::Heavy,
                    cargo,
                    max_load: TruckType::Heavy.capacity(),
                    phase: TruckPhase::HeadingToDestination,
                    round_trips_completed: 0,
                }),
            );
            truck.length = TruckType::Heavy.length();
            truck.width = TruckType::Heavy.width();
            truck.target_speed = DEFAULT_TRUCK_SPEED;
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
    fn organic_map_city_expands_and_simulates_multi_tier_and_combiner_chains() {
        let seed = crate::road_graph::hash_seed("multi-tier-sim-7");
        let mut graph = RoadGraph::new_organic(seed, 1);
        let mut logistics = LogisticsWorld::new_city_with_commodity(&graph, CommodityKind::Circle);
        logistics.world_plan = crate::logistics::WorldTreePlan {
            starting_commodity: CommodityKind::Circle,
            expansions: [
                crate::logistics::ExpansionBlueprint {
                    style: crate::logistics::WorldBranchStyle::NewMultiTierChain,
                    new_destination: CommodityKind::Block,
                    new_sources: vec![CommodityKind::Square],
                    new_processor: Some(CommodityKind::Block),
                    reuse_existing_inputs: Vec::new(),
                },
                crate::logistics::ExpansionBlueprint {
                    style: crate::logistics::WorldBranchStyle::CombineUnlockedToTier3,
                    new_destination: CommodityKind::Core,
                    new_sources: vec![CommodityKind::Circle],
                    new_processor: Some(CommodityKind::Core),
                    reuse_existing_inputs: vec![CommodityKind::Block],
                },
                crate::logistics::ExpansionBlueprint {
                    style: crate::logistics::WorldBranchStyle::CombineUnlockedToTier3,
                    new_destination: CommodityKind::Beacon,
                    new_sources: vec![CommodityKind::Triangle],
                    new_processor: Some(CommodityKind::Beacon),
                    reuse_existing_inputs: vec![CommodityKind::Circle],
                },
            ],
        };
        let mut sim = TrafficSimulation::new(seed ^ 0x5452_4146_4649_4331);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 2, 0);

        assert_eq!(sim.vehicles.len(), 2);
        assert_eq!(sim.truck_summary_for_commodity(CommodityKind::Circle).total_trucks, 2);

        // Expansion 1 (Level 2): Square Farm 1 -> Block Press -> Train Station
        assert!(logistics.expand_for_region(&mut graph));
        assert_eq!(logistics.routes.len(), 4);
        assert_eq!(
            sim.trucks_on_route(logistics.routes[2].source_id, logistics.routes[2].dest_id),
            0
        );
        assert_eq!(
            sim.trucks_on_route(logistics.routes[3].source_id, logistics.routes[3].dest_id),
            0
        );

        // Buy trucks for BOTH legs: Square Farm -> Block Press and Block Press -> Train Station.
        logistics.credits = 5000;
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut logistics, 2));
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut logistics, 3));
        assert_eq!(sim.vehicles.len(), 4);
        assert_eq!(sim.truck_summary_for_commodity(CommodityKind::Square).total_trucks, 1);
        assert_eq!(sim.truck_summary_for_commodity(CommodityKind::Block).total_trucks, 1);

        let dt = 1.0 / 60.0;
        assert_eq!(logistics.processor_for(CommodityKind::Block).unwrap().inventory, 0);
        for _ in 0..(900 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
        }

        let circle_dest = logistics.destination_for(CommodityKind::Circle).unwrap();
        let train_station = logistics.destination_for(CommodityKind::Block).unwrap();
        let block_press = logistics.processor_for(CommodityKind::Block).unwrap();
        assert!(
            circle_dest.total_delivered >= 4,
            "Expected Circle Market deliveries, got {}",
            circle_dest.total_delivered
        );
        assert!(
            block_press.total_delivered >= 4,
            "Expected Square inputs unloaded into Block Press, got {}",
            block_press.total_delivered
        );
        assert!(
            train_station.total_delivered >= 2,
            "Expected finished Block deliveries at Train Station, got {}",
            train_station.total_delivered
        );
        assert!(sim.truck_summary_for_commodity(CommodityKind::Square).total_round_trips >= 1);
        assert!(sim.truck_summary_for_commodity(CommodityKind::Block).total_round_trips >= 1);

        // Expansion 2 (Level 3): adds Core Plant (Block + Circle -> Core -> Spaceport).
        let routes_before_lv3 = logistics.routes.len();
        assert!(logistics.expand_for_region(&mut graph));
        assert_eq!(logistics.routes.len(), routes_before_lv3 + 6);
        assert_eq!(logistics.processor_for(CommodityKind::Core).unwrap().inventory, 0);
        for rid in routes_before_lv3..logistics.routes.len() {
            assert!(sim.purchase_and_spawn_route_truck(&graph, &mut logistics, rid));
        }

        for _ in 0..(1500 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
            if logistics
                .destination_for(CommodityKind::Core)
                .is_some_and(|d| d.total_delivered >= 2)
            {
                break;
            }
        }

        let spaceport = logistics.destination_for(CommodityKind::Core).unwrap();
        assert!(
            spaceport.total_delivered >= 2,
            "Expected combined Core deliveries at Spaceport, got {}",
            spaceport.total_delivered
        );
    }

    #[test]
    fn configurable_truck_speed_applies_live_across_min_and_max_bounds_including_roundabouts() {
        let seed = crate::road_graph::hash_seed("speed-test-1");
        let mut graph = RoadGraph::new_organic(seed, 1);
        for nid in 0..graph.nodes.len() {
            while !matches!(
                graph.nodes[nid].rule,
                crate::road_graph::TrafficRule::Roundabout { .. }
            ) {
                graph.cycle_intersection_rule(nid);
            }
        }
        let mut logistics = LogisticsWorld::new_city_with_commodity(&graph, CommodityKind::Circle);
        let mut sim = TrafficSimulation::new(seed ^ 0x1234);
        sim.set_truck_speed(MIN_TRUCK_SPEED);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 2, 0);

        for v in &sim.vehicles {
            assert!((v.target_speed - MIN_TRUCK_SPEED).abs() < 1e-5);
        }

        let dt = 1.0 / 60.0;
        for _ in 0..(20 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
        }

        sim.set_truck_speed(MAX_TRUCK_SPEED);
        assert!((sim.truck_speed - MAX_TRUCK_SPEED).abs() < 1e-5);
        for v in &sim.vehicles {
            assert!((v.target_speed - MAX_TRUCK_SPEED).abs() < 1e-5);
        }

        let mut peak_speed = 0.0f32;
        for _ in 0..(30 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
            for v in &sim.vehicles {
                peak_speed = peak_speed.max(v.current_speed);
            }
        }
        assert!(
            peak_speed > 20.0,
            "Expected high-speed trucks to exceed lane limits (> 20.0 m/s), peaked at {peak_speed:.2}"
        );
    }

    #[test]
    fn roundabout_allows_simultaneous_multi_car_occupancy_and_safe_platoon_following() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        graph.cycle_intersection_rule(5);
        let rule = graph.cycle_intersection_rule(5).unwrap();
        let inner_r = match rule {
            TrafficRule::Roundabout { inner_radius } => inner_radius,
            other => panic!("Expected Roundabout on node 5, got {other:?}"),
        };
        for &perimeter in &[1usize, 4, 6, 9] {
            if graph.is_three_way_intersection(perimeter) {
                let arm = graph.nodes[perimeter]
                    .incoming_roads
                    .iter()
                    .copied()
                    .find(|&r| graph.edges[r].start_node != 5)
                    .map(YieldArm::IncomingRoad)
                    .unwrap();
                graph.set_yield_rule(perimeter, arm);
            } else {
                graph.set_intersection_rule(
                    perimeter,
                    crate::road_graph::TrafficRuleKind::Roundabout,
                );
            }
        }
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let node5_pos = graph.nodes[5].position;
        let node5_r = graph.nodes[5].radius;

        let (arms, in_45, out_51) = {
            let find_road = |a: usize, b: usize| {
                graph
                    .edges
                    .iter()
                    .find(|e| e.start_node == a && e.end_node == b)
                    .unwrap()
                    .id
            };
            (
                [
                    (find_road(4, 5), find_road(5, 9)),
                    (find_road(9, 5), find_road(5, 6)),
                    (find_road(6, 5), find_road(5, 1)),
                    (find_road(1, 5), find_road(5, 4)),
                ],
                find_road(4, 5),
                find_road(5, 1),
            )
        };

        let mut sim = TrafficSimulation::new(101);
        for (id, &(in_r, out_r)) in arms.iter().enumerate() {
            let mut v = make_test_vehicle(id, in_r, 76.0, 10.0, VehicleRole::Ambient);
            v.next_route = Some((out_r, 0));
            sim.vehicles.push(v);
        }

        let dt = 1.0 / 60.0;
        let mut max_concurrent_claimed = 0usize;
        let mut max_concurrent_inside = 0usize;
        let mut min_pair_sep = f32::INFINITY;
        let mut exited = [false; 4];

        for _ in 0..900 {
            sim.update(&mut graph, &mut logistics, dt);
            let claimed = sim
                .vehicles
                .iter()
                .filter(|v| v.claimed_node == Some(5))
                .count();
            max_concurrent_claimed = max_concurrent_claimed.max(claimed);

            let mut inside = 0usize;
            for (idx, v) in sim.vehicles.iter().enumerate() {
                let pose = sim.vehicle_pose(&graph, &logistics, v);
                let dist_c = pose.position.distance(node5_pos);
                if dist_c <= node5_r - 0.1 {
                    inside += 1;
                    assert!(
                        dist_c > inner_r + 0.8 + 0.3,
                        "Vehicle {idx} clipped island during multi-car occupancy: dist={dist_c}"
                    );
                }
                if v.road_id == arms[idx].1 && v.distance_along_road > node5_r + 1.0 {
                    exited[idx] = true;
                }
            }
            max_concurrent_inside = max_concurrent_inside.max(inside);

            for i in 0..sim.vehicles.len() {
                let pi = sim.vehicle_pose(&graph, &logistics, &sim.vehicles[i]).position;
                for j in (i + 1)..sim.vehicles.len() {
                    let pj = sim.vehicle_pose(&graph, &logistics, &sim.vehicles[j]).position;
                    min_pair_sep = min_pair_sep.min(pi.distance(pj));
                }
            }
            if exited.iter().all(|&done| done) {
                break;
            }
        }

        assert!(
            max_concurrent_claimed >= 2,
            "Expected multiple cars to hold node 5 roundabout claim concurrently, got {max_concurrent_claimed}"
        );
        assert!(
            max_concurrent_inside >= 2,
            "Expected multiple cars physically inside node 5 roundabout concurrently, got {max_concurrent_inside}"
        );
        assert!(
            min_pair_sep >= 4.8,
            "Vehicles overlapped during concurrent roundabout occupancy: min_sep={min_pair_sep}"
        );
        assert!(
            exited.iter().all(|&done| done),
            "All 4 vehicles should exit roundabout: {exited:?}"
        );

        // Scenario B: 3 same-lane vehicles making the long LeftTurn (4->5 -> 5->1) platoon safely.
        graph.nodes[5].occupancy = crate::road_graph::IntersectionOccupancy::default();
        let mut platoon_sim = TrafficSimulation::new(102);
        for (id, dist) in [73.0f32, 63.0, 53.0].into_iter().enumerate() {
            let mut v = make_test_vehicle(id, in_45, dist, 11.0, VehicleRole::Ambient);
            v.next_route = Some((out_51, 0));
            platoon_sim.vehicles.push(v);
        }

        let mut platoon_max_inside = 0usize;
        let mut platoon_min_sep = f32::INFINITY;
        let mut platoon_exited = [false; 3];
        for _ in 0..1500 {
            platoon_sim.update(&mut graph, &mut logistics, dt);
            let mut inside = 0usize;
            for (idx, v) in platoon_sim.vehicles.iter().enumerate() {
                let pose = platoon_sim.vehicle_pose(&graph, &logistics, v);
                if pose.position.distance(node5_pos) <= node5_r - 0.1 {
                    inside += 1;
                }
                if v.road_id == out_51 && v.distance_along_road > node5_r + 1.0 {
                    platoon_exited[idx] = true;
                }
            }
            platoon_max_inside = platoon_max_inside.max(inside);
            for i in 0..3 {
                let pi = platoon_sim
                    .vehicle_pose(&graph, &logistics, &platoon_sim.vehicles[i])
                    .position;
                for j in (i + 1)..3 {
                    let pj = platoon_sim
                        .vehicle_pose(&graph, &logistics, &platoon_sim.vehicles[j])
                        .position;
                    platoon_min_sep = platoon_min_sep.min(pi.distance(pj));
                }
            }
            if platoon_exited.iter().all(|&done| done) {
                break;
            }
        }

        assert!(
            platoon_max_inside >= 2,
            "Expected >= 2 same-lane vehicles inside roundabout platoon simultaneously, got {platoon_max_inside}"
        );
        assert!(
            platoon_min_sep >= 4.8,
            "Platoon overlapped inside roundabout: min_sep={platoon_min_sep}"
        );
        assert!(
            platoon_exited.iter().all(|&done| done),
            "All 3 platoon vehicles should exit onto 5->1: {platoon_exited:?}"
        );
    }

    #[test]
    fn roundabout_circulating_vehicle_has_priority_over_entering_vehicle() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        graph.cycle_intersection_rule(5);
        graph.cycle_intersection_rule(5).unwrap();
        for &perimeter in &[1usize, 4, 6, 9] {
            if graph.is_three_way_intersection(perimeter) {
                let arm = graph.nodes[perimeter]
                    .incoming_roads
                    .iter()
                    .copied()
                    .find(|&r| graph.edges[r].start_node != 5)
                    .map(YieldArm::IncomingRoad)
                    .unwrap();
                graph.set_yield_rule(perimeter, arm);
            } else {
                graph.set_intersection_rule(
                    perimeter,
                    crate::road_graph::TrafficRuleKind::Roundabout,
                );
            }
        }
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let node5_r = graph.nodes[5].radius;

        let find_road = |a: usize, b: usize| {
            graph
                .edges
                .iter()
                .find(|e| e.start_node == a && e.end_node == b)
                .unwrap()
                .id
        };

        let road_45 = find_road(4, 5);
        let road_95 = find_road(9, 5);
        let road_51 = find_road(5, 1);

        let mut sim = TrafficSimulation::new(202);
        // Vehicle 0: already entering/circulating from West (4->5) LeftTurn to North (5->1),
        // sweeping right across South (9->5).
        let mut circ = make_test_vehicle(0, road_45, 82.5, 9.0, VehicleRole::Ambient);
        circ.claimed_node = Some(5);
        circ.next_route = Some((road_51, 0));

        // Vehicle 1: approaching South (9->5) StopLine (~81.6m), heading Straight to North (5->1).
        let mut enter = make_test_vehicle(1, road_95, 76.0, 11.0, VehicleRole::Ambient);
        enter.next_route = Some((road_51, 0));

        sim.vehicles.push(circ);
        sim.vehicles.push(enter);

        let dt = 1.0 / 60.0;
        let mut circ_entered_out = false;
        let mut enter_claimed_tick: Option<usize> = None;
        let mut circ_past_south_tick: Option<usize> = None;
        let mut enter_saw_yield_wait = false;
        let mut enter_exited = false;
        let mut min_sep = f32::INFINITY;

        for tick in 0..1200 {
            sim.update(&mut graph, &mut logistics, dt);
            let p0 = sim.vehicle_pose(&graph, &logistics, &sim.vehicles[0]).position;
            let p1 = sim.vehicle_pose(&graph, &logistics, &sim.vehicles[1]).position;
            min_sep = min_sep.min(p0.distance(p1));

            let v0 = &sim.vehicles[0];
            let v1 = &sim.vehicles[1];
            if v0.road_id == road_51 {
                circ_entered_out = true;
                if circ_past_south_tick.is_none() && v0.distance_along_road > node5_r * 0.45 {
                    circ_past_south_tick = Some(tick);
                }
            }
            if enter_claimed_tick.is_none() && v1.claimed_node == Some(5) {
                enter_claimed_tick = Some(tick);
            }
            if v1.claimed_node.is_none() && v1.stop_wait_time > 0.05 {
                enter_saw_yield_wait = true;
            }
            if v1.road_id == road_51 && v1.distance_along_road > node5_r + 1.0 {
                enter_exited = true;
            }
            if circ_entered_out && enter_exited {
                break;
            }
        }

        assert!(
            enter_saw_yield_wait,
            "Entering South vehicle should yield while circulating West->North vehicle crosses South"
        );
        let claimed_t = enter_claimed_tick.expect("Entering vehicle should eventually claim node 5");
        let passed_t =
            circ_past_south_tick.expect("Circulating vehicle should pass South quadrant onto 5->1");
        assert!(
            claimed_t > 0 && circ_entered_out && enter_exited,
            "Both vehicles should complete maneuver cleanly: claimed_t={claimed_t}, passed_t={passed_t}"
        );
        assert!(
            min_sep >= 4.8,
            "Circulating and entering vehicles overlapped: min_sep={min_sep}"
        );
    }

    #[test]
    fn roundabout_courtesy_anti_starvation_prevents_upstream_line_draining() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        graph.cycle_intersection_rule(5);
        graph.cycle_intersection_rule(5).unwrap();
        for &perimeter in &[1usize, 4, 6, 9] {
            if graph.is_three_way_intersection(perimeter) {
                let arm = graph.nodes[perimeter]
                    .incoming_roads
                    .iter()
                    .copied()
                    .find(|&r| graph.edges[r].start_node != 5)
                    .map(YieldArm::IncomingRoad)
                    .unwrap();
                graph.set_yield_rule(perimeter, arm);
            } else {
                graph.set_intersection_rule(
                    perimeter,
                    crate::road_graph::TrafficRuleKind::Roundabout,
                );
            }
        }
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let node5_r = graph.nodes[5].radius;

        let find_road = |a: usize, b: usize| {
            graph
                .edges
                .iter()
                .find(|e| e.start_node == a && e.end_node == b)
                .unwrap()
                .id
        };

        let road_15 = find_road(1, 5);
        let road_45 = find_road(4, 5);
        let road_56 = find_road(5, 6);

        let mut sim = TrafficSimulation::new(303);
        // 8 lower-ID upstream vehicles queued on North (1->5) turning Left to East (5->6),
        // which sweeps across the West (4->5) entry.
        for id in 0..8usize {
            let dist = 77.5 - (id as f32) * 8.5;
            let mut v = make_test_vehicle(id, road_15, dist, 9.0, VehicleRole::Ambient);
            v.next_route = Some((road_56, 0));
            sim.vehicles.push(v);
        }

        // 3 higher-ID downstream vehicles waiting at West (4->5) going Straight to East (5->6).
        for offset in 0..3usize {
            let dist = 77.0 - (offset as f32) * 8.5;
            let mut v = make_test_vehicle(10 + offset, road_45, dist, 3.0, VehicleRole::Ambient);
            v.next_route = Some((road_56, 0));
            sim.vehicles.push(v);
        }

        let dt = 1.0 / 60.0;
        let mut first_claim_order: Vec<usize> = Vec::new();
        let mut min_pair_sep = f32::INFINITY;
        let mut min_pair_info = String::new();
        let mut exited = vec![false; sim.vehicles.len()];

        for tick in 0..(40 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
            for (idx, v) in sim.vehicles.iter().enumerate() {
                if (v.claimed_node == Some(5) || v.road_id == road_56)
                    && !first_claim_order.contains(&v.id)
                {
                    first_claim_order.push(v.id);
                }
                if v.road_id == road_56 && v.distance_along_road > node5_r + 1.0 {
                    exited[idx] = true;
                }
            }

            for i in 0..sim.vehicles.len() {
                let vi = &sim.vehicles[i];
                let pi = sim.vehicle_pose(&graph, &logistics, vi);
                for j in (i + 1)..sim.vehicles.len() {
                    let vj = &sim.vehicles[j];
                    let pj = sim.vehicle_pose(&graph, &logistics, vj);
                    assert!(
                        !vehicles_overlap_2d(pi, vi.length, vi.width, pj, vj.length, vj.width, 0.1),
                        "2D bounding box overlap at tick {tick}: v{} vs v{}",
                        vi.id,
                        vj.id
                    );
                    let d = pi.position.distance(pj.position);
                    if d < min_pair_sep {
                        min_pair_sep = d;
                        min_pair_info = format!(
                            "tick={tick} v{}(road={},d={:.2},spd={:.2},claimed={:?},clr={},prev={:?},next={:?}) vs v{}(road={},d={:.2},spd={:.2},claimed={:?},clr={},prev={:?},next={:?}) pos=({:.2},{:.2}) vs ({:.2},{:.2})",
                            vi.id, vi.road_id, vi.distance_along_road, vi.current_speed, vi.claimed_node, vi.intersection_cleared, vi.prev_route, vi.next_route,
                            vj.id, vj.road_id, vj.distance_along_road, vj.current_speed, vj.claimed_node, vj.intersection_cleared, vj.prev_route, vj.next_route,
                            pi.position.x, pi.position.y, pj.position.x, pj.position.y
                        );
                    }
                }
            }
            if exited.iter().all(|&done| done) {
                break;
            }
        }

        let first_west_pos = first_claim_order
            .iter()
            .position(|&id| id == 10)
            .expect("First West vehicle should claim node 5");
        assert!(
            first_west_pos < 8,
            "Courtesy anti-starvation should let waiting West vehicle enter before all 8 North vehicles drain: order={first_claim_order:?}"
        );
        assert!(
            min_pair_sep >= 4.7,
            "Vehicles overlapped during courtesy alternation: min_pair_sep={min_pair_sep} ({min_pair_info})"
        );
        assert!(
            exited.iter().all(|&done| done),
            "All 11 vehicles should clear node 5 onto 5->6: exited={exited:?}"
        );
    }

    fn vehicles_overlap_2d(
        p0: crate::vehicle::VehiclePose,
        len0: f32,
        w0: f32,
        p1: crate::vehicle::VehiclePose,
        len1: f32,
        w1: f32,
        pad: f32,
    ) -> bool {
        let d = p1.position - p0.position;
        let f0 = p0.heading.normalize_or_zero();
        let r0 = glam_perp(f0);
        let f1 = p1.heading.normalize_or_zero();
        let r1 = glam_perp(f1);
        let hl0 = len0 * 0.5 + pad;
        let hw0 = w0 * 0.5 + pad;
        let hl1 = len1 * 0.5 + pad;
        let hw1 = w1 * 0.5 + pad;

        for axis in [f0, r0, f1, r1] {
            let dist = d.dot(axis).abs();
            let proj0 = hl0 * f0.dot(axis).abs() + hw0 * r0.dot(axis).abs();
            let proj1 = hl1 * f1.dot(axis).abs() + hw1 * r1.dot(axis).abs();
            if dist >= proj0 + proj1 {
                return false;
            }
        }
        true
    }

    fn glam_perp(v: macroquad::prelude::Vec2) -> macroquad::prelude::Vec2 {
        macroquad::prelude::vec2(-v.y, v.x)
    }

    #[test]
    fn roundabout_four_way_heavy_queue_clears_without_deadlock_or_overlap() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        graph.cycle_intersection_rule(5);
        let rule = graph.cycle_intersection_rule(5).unwrap();
        let inner_r = match rule {
            TrafficRule::Roundabout { inner_radius } => inner_radius,
            other => panic!("Expected Roundabout on node 5, got {other:?}"),
        };
        for &perimeter in &[1usize, 4, 6, 9] {
            if graph.is_three_way_intersection(perimeter) {
                let arm = graph.nodes[perimeter]
                    .incoming_roads
                    .iter()
                    .copied()
                    .find(|&r| graph.edges[r].start_node != 5)
                    .map(YieldArm::IncomingRoad)
                    .unwrap();
                graph.set_yield_rule(perimeter, arm);
            } else {
                graph.set_intersection_rule(
                    perimeter,
                    crate::road_graph::TrafficRuleKind::Roundabout,
                );
            }
        }
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let node5_pos = graph.nodes[5].position;
        let node5_r = graph.nodes[5].radius;

        let find_road = |a: usize, b: usize| {
            graph
                .edges
                .iter()
                .find(|e| e.start_node == a && e.end_node == b)
                .unwrap()
                .id
        };

        let r_15 = find_road(1, 5);
        let r_45 = find_road(4, 5);
        let r_65 = find_road(6, 5);
        let r_95 = find_road(9, 5);
        let r_51 = find_road(5, 1);
        let r_54 = find_road(5, 4);
        let r_56 = find_road(5, 6);
        let r_59 = find_road(5, 9);

        let configs = [
            (r_15, [r_56, r_59, r_54]),
            (r_45, [r_51, r_56, r_59]),
            (r_65, [r_59, r_54, r_51]),
            (r_95, [r_54, r_51, r_56]),
        ];

        let mut sim = TrafficSimulation::new(404);
        let mut target_exits = Vec::new();
        let mut next_id = 0usize;
        for (in_r, outs) in configs {
            for (q_idx, &out_r) in outs.iter().enumerate() {
                let dist = 77.5 - (q_idx as f32) * 9.0;
                let mut v = make_test_vehicle(next_id, in_r, dist, 5.0, VehicleRole::Ambient);
                v.next_route = Some((out_r, 0));
                sim.vehicles.push(v);
                target_exits.push(out_r);
                next_id += 1;
            }
        }

        let dt = 1.0 / 60.0;
        let mut max_concurrent_inside = 0usize;
        let mut min_inside_sep = f32::INFINITY;
        let mut min_inside_info = String::new();
        let mut exited = vec![false; sim.vehicles.len()];

        for tick in 0..(60 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
            let mut inside = 0usize;
            for (idx, v) in sim.vehicles.iter().enumerate() {
                let pose = sim.vehicle_pose(&graph, &logistics, v);
                let dist_c = pose.position.distance(node5_pos);
                if dist_c <= node5_r - 0.1 {
                    inside += 1;
                    assert!(
                        dist_c > inner_r + 0.8 + 0.3,
                        "Vehicle {} clipped center island in 4-way saturation: dist={dist_c}",
                        v.id
                    );
                }
                if v.road_id == target_exits[idx] && v.distance_along_road > node5_r + 1.0 {
                    exited[idx] = true;
                }
            }
            max_concurrent_inside = max_concurrent_inside.max(inside);

            for i in 0..sim.vehicles.len() {
                let vi = &sim.vehicles[i];
                let pi = sim.vehicle_pose(&graph, &logistics, vi);
                let in_i = pi.position.distance(node5_pos) <= node5_r;
                for j in (i + 1)..sim.vehicles.len() {
                    let vj = &sim.vehicles[j];
                    let pj = sim.vehicle_pose(&graph, &logistics, vj);
                    assert!(
                        !vehicles_overlap_2d(pi, vi.length, vi.width, pj, vj.length, vj.width, 0.1),
                        "2D bounding box overlap at tick {tick}: v{}(road={},d={:.2},spd={:.2},claimed={:?},clr={},prev={:?},next={:?},pos=({:.2},{:.2}),hdg=({:.2},{:.2})) vs v{}(road={},d={:.2},spd={:.2},claimed={:?},clr={},prev={:?},next={:?},pos=({:.2},{:.2}),hdg=({:.2},{:.2})) d={:.2}",
                        vi.id, vi.road_id, vi.distance_along_road, vi.current_speed, vi.claimed_node, vi.intersection_cleared, vi.prev_route, vi.next_route, pi.position.x, pi.position.y, pi.heading.x, pi.heading.y,
                        vj.id, vj.road_id, vj.distance_along_road, vj.current_speed, vj.claimed_node, vj.intersection_cleared, vj.prev_route, vj.next_route, pj.position.x, pj.position.y, pj.heading.x, pj.heading.y,
                        pi.position.distance(pj.position)
                    );
                    let in_j = pj.position.distance(node5_pos) <= node5_r;
                    if in_i && in_j {
                        let d = pi.position.distance(pj.position);
                        if d < min_inside_sep {
                            min_inside_sep = d;
                            min_inside_info = format!(
                                "tick={tick} v{}(d={:.2},claimed={:?}) vs v{}(d={:.2},claimed={:?})",
                                vi.id, vi.distance_along_road, vi.claimed_node,
                                vj.id, vj.distance_along_road, vj.claimed_node,
                            );
                        }
                    }
                }
            }
            if exited.iter().all(|&done| done) {
                break;
            }
        }

        assert!(
            max_concurrent_inside >= 2,
            "Expected multiple vehicles inside 4-way roundabout simultaneously, got {max_concurrent_inside}"
        );
        assert!(
            min_inside_sep >= 4.6,
            "Vehicles crowded too close inside roundabout: min_inside_sep={min_inside_sep} ({min_inside_info})"
        );
        assert!(
            exited.iter().all(|&done| done),
            "All 12 vehicles should clear 4-way roundabout without deadlock: exited={exited:?}"
        );
    }

    #[test]
    fn two_lane_roundabout_handles_continuous_paths_without_island_clip() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 2);
        graph.cycle_intersection_rule(5);
        let rule = graph.cycle_intersection_rule(5).unwrap();
        let inner_r = match rule {
            TrafficRule::Roundabout { inner_radius } => inner_radius,
            other => panic!("Expected Roundabout on 2-lane node 5, got {other:?}"),
        };
        let node5_pos = graph.nodes[5].position;
        let node5_r = graph.nodes[5].radius;
        let expected_r = crate::road_graph::roundabout_outer_radius(graph.nodes[5].base_radius);
        let expected_inner = crate::road_graph::roundabout_inner_radius(expected_r);
        assert!((node5_r - expected_r).abs() < 1e-4, "2-lane radius={node5_r}");
        assert!((inner_r - expected_inner).abs() < 1e-4, "2-lane inner={inner_r}");

        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let find_road = |a: usize, b: usize| {
            graph
                .edges
                .iter()
                .find(|e| e.start_node == a && e.end_node == b)
                .unwrap()
                .id
        };
        let in_road = find_road(4, 5);
        let left_road = find_road(5, 1);
        let straight_road = find_road(5, 6);
        let right_road = find_road(5, 9);

        for lane in 0..2usize {
            for (label, out_road) in [
                ("LeftTurn", left_road),
                ("Straight", straight_road),
                ("RightTurn", right_road),
            ] {
                graph.nodes[5].occupancy = crate::road_graph::IntersectionOccupancy::default();
                let mut sim = TrafficSimulation::new(505 + lane as u64);
                let mut veh = make_test_vehicle(0, in_road, 52.0, 14.0, VehicleRole::Ambient);
                veh.lane_index = lane;
                veh.next_route = Some((out_road, lane));
                sim.vehicles.push(veh);

                let dt = 1.0 / 60.0;
                let mut prev_pose = sim.vehicle_pose(&graph, &logistics, &sim.vehicles[0]);
                let mut entered = false;
                let mut exited = false;
                let mut max_step = 0.0f32;

                for _ in 0..900 {
                    sim.update(&mut graph, &mut logistics, dt);
                    let v = &sim.vehicles[0];
                    let pose = sim.vehicle_pose(&graph, &logistics, v);
                    let dist_c = pose.position.distance(node5_pos);
                    if dist_c <= node5_r + 0.5 {
                        entered = true;
                        assert!(
                            dist_c > inner_r + 0.8 + 0.4,
                            "lane {lane} {label}: clipped 2-lane center island dist={dist_c}"
                        );
                    } else if entered && v.road_id == out_road && v.distance_along_road > node5_r + 2.0 {
                        exited = true;
                    }
                    max_step = max_step.max(pose.position.distance(prev_pose.position));
                    prev_pose = pose;
                    if exited {
                        break;
                    }
                }

                assert!(entered && exited, "lane {lane} {label}: did not complete 2-lane roundabout");
                assert!(
                    max_step < 0.35,
                    "lane {lane} {label}: discontinuous jump max_step={max_step}"
                );
            }
        }
    }

    #[test]
    fn intersection_claim_prioritizes_longest_waiting_vehicle_over_lower_id() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        assert!(matches!(graph.nodes[5].rule, TrafficRule::StopSign { .. }));
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);

        let find_road = |a: usize, b: usize| {
            graph
                .edges
                .iter()
                .find(|e| e.start_node == a && e.end_node == b)
                .unwrap()
                .id
        };
        let r_15 = find_road(1, 5);
        let r_45 = find_road(4, 5);
        let r_56 = find_road(5, 6);
        let r_59 = find_road(5, 9);

        let mut sim = TrafficSimulation::new(606);
        // Index 0 (lower ID) is within claim range at StopSign with zero prior wait time.
        let stop_line = graph.edges[r_15].length() - graph.nodes[5].radius - 1.2;
        let mut v_recent =
            make_test_vehicle(0, r_15, stop_line - 2.75, 0.0, VehicleRole::Ambient);
        v_recent.stop_wait_time = 0.0;
        v_recent.next_route = Some((r_59, 0));

        // Index 1 (higher ID) has already been waiting at StopSign for 2.0 seconds.
        let mut v_waited =
            make_test_vehicle(1, r_45, stop_line - 2.75, 0.0, VehicleRole::Ambient);
        v_waited.stop_wait_time = 2.0;
        v_waited.next_route = Some((r_56, 0));

        sim.vehicles.push(v_recent);
        sim.vehicles.push(v_waited);

        let dt = 1.0 / 60.0;
        let mut first_claim_id = None;
        for _ in 0..180 {
            sim.update(&mut graph, &mut logistics, dt);
            for v in &sim.vehicles {
                if v.claimed_node == Some(5) {
                    first_claim_id = Some(v.id);
                    break;
                }
            }
            if first_claim_id.is_some() {
                break;
            }
        }

        assert_eq!(
            first_claim_id,
            Some(1),
            "Vehicle 1 with longer stop_wait_time should claim StopSign before lower-ID vehicle 0"
        );
    }

    #[test]
    fn trucks_follow_exact_single_shortest_path_and_adopt_custom_edited_paths() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        for nid in 0..graph.nodes.len() {
            if graph.is_three_way_intersection(nid) {
                // Make the inward interior spoke yield so both perimeter corridors flow without stopping.
                let spoke = graph.nodes[nid]
                    .incoming_roads
                    .iter()
                    .copied()
                    .find(|&r| {
                        let s = graph.edges[r].start_node;
                        matches!(s, 5 | 6 | 9 | 10)
                    })
                    .unwrap();
                graph.set_yield_rule(nid, YieldArm::IncomingRoad(spoke));
            } else {
                graph.nodes[nid].rule = TrafficRule::StopSign { min_stop_time: 0.0 };
            }
        }
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        logistics.credits = 2000;
        let src = logistics.source_id;
        assert!(logistics.buy_upgrade(src, crate::logistics::NodeUpgradeKind::AddBay, &mut graph));
        assert!(logistics.buy_upgrade(
            logistics.dest_id,
            crate::logistics::NodeUpgradeKind::AddBay,
            &mut graph
        ));

        let mut sim = TrafficSimulation::new(777);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 2, 0);
        assert_eq!(sim.vehicles.len(), 2);

        let expected_fwd = logistics.routes[0].to_dest_path.clone();
        let expected_rev = logistics.routes[0].to_source_path.clone();
        assert_eq!(
            graph.reverse_path_edges(&expected_fwd).as_ref(),
            Some(&expected_rev)
        );

        let mut recorded_fwd: [Vec<RoadId>; 2] = [Vec::new(), Vec::new()];
        let mut recorded_rev: [Vec<RoadId>; 2] = [Vec::new(), Vec::new()];
        let mut trip1_done = [false; 2];
        let dt = 1.0 / 60.0;

        for _ in 0..(240 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
            for (ti, v) in sim.vehicles.iter().enumerate() {
                if trip1_done[ti] {
                    continue;
                }
                let truck = v.as_truck().unwrap();
                if !recorded_rev[ti].is_empty()
                    && matches!(truck.phase, TruckPhase::LoadingAtSource { .. })
                {
                    trip1_done[ti] = true;
                    continue;
                }
                if v.is_on_road() {
                    let phase = truck.phase;
                    if phase == TruckPhase::HeadingToDestination && truck.round_trips_completed == 0
                    {
                        if recorded_fwd[ti].last() != Some(&v.road_id) {
                            recorded_fwd[ti].push(v.road_id);
                        }
                    } else if phase == TruckPhase::HeadingToSource
                        && truck.round_trips_completed == 1
                        && recorded_rev[ti].last() != Some(&v.road_id)
                    {
                        recorded_rev[ti].push(v.road_id);
                    }
                }
            }
            if trip1_done == [true, true]
                && matches!(
                    sim.vehicles[0].as_truck().unwrap().phase,
                    TruckPhase::LoadingAtSource { .. }
                )
            {
                break;
            }
        }

        assert_eq!(recorded_fwd[0], expected_fwd);
        assert_eq!(recorded_fwd[1], expected_fwd);
        assert_eq!(recorded_rev[0], expected_rev);
        assert_eq!(recorded_rev[1], expected_rev);

        // Configure a custom outbound path (down column 0, then across row 3) while keeping
        // the return path on the original shortest corridor.
        let find_road = |a: NodeId, b: NodeId| {
            graph
                .edges
                .iter()
                .find(|e| e.start_node == a && e.end_node == b)
                .unwrap()
                .id
        };
        let custom_fwd = vec![
            find_road(0, 4),
            find_road(4, 8),
            find_road(8, 12),
            find_road(12, 13),
            find_road(13, 14),
            find_road(14, 15),
        ];
        assert_ne!(custom_fwd, expected_fwd);
        assert!(logistics.set_route_path(
            &graph,
            0,
            RouteDirection::ToDestination,
            custom_fwd.clone(),
        ));
        sim.refresh_pending_truck_routes(
            &graph,
            &logistics,
            logistics.source_id,
            logistics.dest_id,
            RouteDirection::ToDestination,
        );

        // Wait until a fresh dispatch from Source completes a trip to Destination and back.
        let mut saw_custom_fwd_trip = false;
        let mut saw_orig_rev_trip = false;
        let mut trip_fwd = Vec::new();
        let mut trip_rev = Vec::new();
        let mut tracking_fwd = matches!(
            sim.vehicles[0].as_truck().unwrap().phase,
            TruckPhase::LoadingAtSource { .. }
        );
        let mut tracking_rev = false;

        for _ in 0..(300 * 60) {
            sim.update(&mut graph, &mut logistics, dt);
            let v = &sim.vehicles[0];
            let truck = v.as_truck().unwrap();
            if matches!(truck.phase, TruckPhase::LoadingAtSource { .. }) {
                if tracking_rev && !trip_rev.is_empty() {
                    if trip_rev == expected_rev {
                        saw_orig_rev_trip = true;
                    }
                    trip_rev.clear();
                    tracking_rev = false;
                }
                trip_fwd.clear();
                tracking_fwd = true;
            } else if matches!(truck.phase, TruckPhase::UnloadingAtDestination { .. }) {
                if tracking_fwd && !trip_fwd.is_empty() {
                    if trip_fwd == custom_fwd {
                        saw_custom_fwd_trip = true;
                    }
                    trip_fwd.clear();
                    tracking_fwd = false;
                }
                trip_rev.clear();
                tracking_rev = true;
            } else if v.is_on_road() {
                if tracking_fwd && truck.phase == TruckPhase::HeadingToDestination {
                    if trip_fwd.last() != Some(&v.road_id) {
                        trip_fwd.push(v.road_id);
                    }
                } else if tracking_rev
                    && truck.phase == TruckPhase::HeadingToSource
                    && trip_rev.last() != Some(&v.road_id)
                {
                    trip_rev.push(v.road_id);
                }
            }
            if saw_custom_fwd_trip && saw_orig_rev_trip {
                break;
            }
        }

        assert!(saw_custom_fwd_trip, "Truck did not follow custom outbound path");
        assert!(
            saw_orig_rev_trip,
            "Truck did not preserve separate return path"
        );
    }

    #[test]
    fn yield_priority_roads_never_slow_down_for_intersection() {
        let mut graph = RoadGraph::new_grid(3, 3, 100.0, 1);
        let node_id = graph
            .nodes
            .iter()
            .position(|n| graph.is_three_way_intersection(n.id))
            .expect("3x3 grid should have a 3-way perimeter node");
        let yield_arm = graph.default_yield_arm(node_id).unwrap();
        graph.set_yield_rule(node_id, yield_arm).unwrap();
        let YieldArm::IncomingRoad(yield_road) = yield_arm else {
            panic!("Expected IncomingRoad yield arm on grid node");
        };

        let prio_ins: Vec<RoadId> = graph.nodes[node_id]
            .incoming_roads
            .iter()
            .copied()
            .filter(|&r| r != yield_road)
            .collect();
        assert_eq!(prio_ins.len(), 2);
        let prio_a = prio_ins[0];
        let prio_b = prio_ins[1];
        let find_partner_out = |in_road: RoadId| -> RoadId {
            let from = graph.edges[in_road].start_node;
            graph.nodes[node_id]
                .outgoing_roads
                .iter()
                .copied()
                .find(|&r| graph.edges[r].end_node == from)
                .unwrap()
        };
        let out_a = find_partner_out(prio_a);
        let out_b = find_partner_out(prio_b);

        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let mut sim = TrafficSimulation::new(77);

        let mut p0 = make_test_vehicle(0, prio_a, 60.0, 16.0, VehicleRole::Ambient);
        p0.target_speed = 16.0;
        p0.next_route = Some((out_b, 0));

        let mut p1 = make_test_vehicle(1, prio_b, 62.0, 16.0, VehicleRole::Ambient);
        p1.target_speed = 16.0;
        p1.next_route = Some((out_a, 0));

        let stop_y = graph.edges[yield_road].stop_line_distance(graph.nodes[node_id].radius);
        let mut y2 = make_test_vehicle(2, yield_road, stop_y - 2.4, 0.0, VehicleRole::Ambient);
        y2.target_speed = 16.0;
        y2.next_route = Some((out_b, 0));

        sim.vehicles.push(p0);
        sim.vehicles.push(p1);
        sim.vehicles.push(y2);

        let dt = 1.0 / 60.0;
        let node_r = graph.nodes[node_id].radius;
        let mut p0_min_speed = f32::INFINITY;
        let mut p1_min_speed = f32::INFINITY;
        let mut p0_crossed = false;
        let mut p1_crossed = false;
        let mut y2_crossed = false;

        for tick in 0..(60 * 10) {
            sim.update(&mut graph, &mut logistics, dt);

            for i in 0..sim.vehicles.len() {
                let pi = sim.vehicle_pose(&graph, &logistics, &sim.vehicles[i]);
                for j in (i + 1)..sim.vehicles.len() {
                    let pj = sim.vehicle_pose(&graph, &logistics, &sim.vehicles[j]);
                    assert!(
                        !vehicles_overlap_2d(
                            pi,
                            sim.vehicles[i].length,
                            sim.vehicles[i].width,
                            pj,
                            sim.vehicles[j].length,
                            sim.vehicles[j].width,
                            0.1,
                        ),
                        "2D overlap at tick {tick} between v{} and v{}",
                        sim.vehicles[i].id,
                        sim.vehicles[j].id
                    );
                }
            }

            let v0 = &sim.vehicles[0];
            if v0.road_id == prio_a || (v0.road_id == out_b && v0.distance_along_road <= node_r + 8.0) {
                p0_min_speed = p0_min_speed.min(v0.current_speed);
            }
            if v0.road_id == out_b && v0.distance_along_road > node_r + 5.0 {
                p0_crossed = true;
            }

            let v1 = &sim.vehicles[1];
            if v1.road_id == prio_b || (v1.road_id == out_a && v1.distance_along_road <= node_r + 8.0) {
                p1_min_speed = p1_min_speed.min(v1.current_speed);
            }
            if v1.road_id == out_a && v1.distance_along_road > node_r + 5.0 {
                p1_crossed = true;
            }

            let v2 = &sim.vehicles[2];
            if v2.road_id == out_b && v2.distance_along_road > node_r + 2.0 {
                y2_crossed = true;
            }
        }

        assert!(p0_crossed && p1_crossed, "Both priority cars must cross the Yield intersection");
        assert!(
            p0_min_speed >= 15.8 && p1_min_speed >= 15.8,
            "Priority vehicles must not slow down for Yield intersections: p0_min={p0_min_speed:.3}, p1_min={p1_min_speed:.3}"
        );
        assert!(
            y2_crossed,
            "Yielding vehicle should proceed smoothly once priority traffic clears"
        );
    }

    #[test]
    fn yield_arm_waits_for_approaching_priority_and_never_cuts_off() {
        let mut graph = RoadGraph::new_grid(3, 3, 100.0, 1);
        let node_id = graph
            .nodes
            .iter()
            .position(|n| graph.is_three_way_intersection(n.id))
            .unwrap();
        let yield_arm = graph.default_yield_arm(node_id).unwrap();
        graph.set_yield_rule(node_id, yield_arm).unwrap();
        let YieldArm::IncomingRoad(yield_road) = yield_arm else {
            panic!();
        };
        let prio_in = graph.nodes[node_id]
            .incoming_roads
            .iter()
            .copied()
            .find(|&r| r != yield_road)
            .unwrap();
        let prio_out = graph.nodes[node_id]
            .outgoing_roads
            .iter()
            .copied()
            .find(|&r| graph.edges[r].end_node != graph.edges[yield_road].start_node && graph.edges[r].end_node != graph.edges[prio_in].start_node)
            .unwrap();

        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let mut sim = TrafficSimulation::new(88);

        let node_r = graph.nodes[node_id].radius;
        let stop_p = graph.edges[prio_in].stop_line_distance(node_r);
        let stop_y = graph.edges[yield_road].stop_line_distance(node_r);

        // Priority car ~28m upstream cruising at 16 m/s (~1.75s to stop line).
        let mut p = make_test_vehicle(0, prio_in, stop_p - 30.0, 16.0, VehicleRole::Ambient);
        p.target_speed = 16.0;
        p.next_route = Some((prio_out, 0));

        // Yielding car approaching stop line from 14m back at 11 m/s: must yield rather than cutting off.
        let mut y = make_test_vehicle(1, yield_road, stop_y - 16.0, 11.0, VehicleRole::Ambient);
        y.target_speed = 16.0;
        y.next_route = Some((prio_out, 0));

        sim.vehicles.push(p);
        sim.vehicles.push(y);

        let dt = 1.0 / 60.0;
        let mut p_entered_tick = None;
        let mut y_entered_tick = None;
        let mut y_min_speed_before_cross = f32::INFINITY;

        for tick in 0..(60 * 10) {
            sim.update(&mut graph, &mut logistics, dt);
            if p_entered_tick.is_none() && sim.vehicles[0].road_id == prio_out {
                p_entered_tick = Some(tick);
            }
            if y_entered_tick.is_none() && sim.vehicles[1].road_id == prio_out {
                y_entered_tick = Some(tick);
            }
            if sim.vehicles[1].road_id == yield_road {
                y_min_speed_before_cross = y_min_speed_before_cross.min(sim.vehicles[1].current_speed);
            }
            let p_pose = sim.vehicle_pose(&graph, &logistics, &sim.vehicles[0]);
            let y_pose = sim.vehicle_pose(&graph, &logistics, &sim.vehicles[1]);
            assert!(!vehicles_overlap_2d(
                p_pose,
                sim.vehicles[0].length,
                sim.vehicles[0].width,
                y_pose,
                sim.vehicles[1].length,
                sim.vehicles[1].width,
                0.15,
            ));
        }

        let pt = p_entered_tick.expect("Priority vehicle must clear junction");
        let yt = y_entered_tick.expect("Yielding vehicle must eventually clear junction");
        assert!(
            yt > pt,
            "Yielding vehicle (tick {yt}) must yield and enter after priority vehicle (tick {pt})"
        );
        assert!(
            y_min_speed_before_cross < 6.0,
            "Yielding vehicle should decelerate while waiting for priority car (min={y_min_speed_before_cross:.2})"
        );
    }

    #[test]
    fn route_uniformity_and_upgrading_route_trucks_in_sim() {
        let mut graph = RoadGraph::new_organic(crate::road_graph::hash_seed("TruckUniform"), 1);
        let mut logistics = LogisticsWorld::new_city(&graph);
        let mut sim = TrafficSimulation::new(7);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 2, 0);

        let route_src = logistics.routes[0].source_id;
        let route_dst = logistics.routes[0].dest_id;
        assert_eq!(TruckType::DEFAULT.capacity(), 2);
        assert_eq!(sim.trucks_on_route(route_src, route_dst), 1);
        assert_eq!(sim.vehicles.len(), 2);
        assert!(sim.route_trucks_uniform_of_type(route_src, route_dst, TruckType::Light));

        // Unlicensed Box Truck cannot be added.
        logistics.credits = 500;
        assert!(!sim.purchase_and_spawn_route_truck_of_type(
            &graph,
            &mut logistics,
            0,
            TruckType::Medium,
        ));

        // Once licensed, adding Box Truck still fails until existing Light trucks are upgraded.
        assert!(logistics.license_truck(TruckType::Medium));
        assert!(!sim.purchase_and_spawn_route_truck_of_type(
            &graph,
            &mut logistics,
            0,
            TruckType::Medium,
        ));

        // Upgrading all active trucks on the route succeeds, makes them Box Trucks (4 capacity),
        // and lets the player add new Box Trucks on the route.
        assert!(sim.upgrade_all_route_trucks(&graph, &mut logistics, 0, TruckType::Medium));
        assert_eq!(logistics.routes[0].truck_type, TruckType::Medium);
        assert!(sim.route_trucks_uniform_of_type(route_src, route_dst, TruckType::Medium));
        assert!(!sim.upgrade_all_route_trucks(&graph, &mut logistics, 0, TruckType::Light));

        let before_count = sim.total_trucks_on_route(&logistics, route_src, route_dst);
        assert!(sim.purchase_and_spawn_route_truck_of_type(
            &graph,
            &mut logistics,
            0,
            TruckType::Medium,
        ));
        assert_eq!(
            sim.total_trucks_on_route(&logistics, route_src, route_dst),
            before_count + 1
        );
        assert_eq!(logistics.facilities[route_src].queued_spawn_count(), 1);
        assert_eq!(
            logistics.facilities[route_src].spawn_queue[0].truck_type,
            TruckType::Medium
        );
        assert!(sim.route_trucks_uniform_of_type(route_src, route_dst, TruckType::Medium));

        // Upgrading the route to Heavy while a truck is queued updates both active and queued trucks.
        logistics.credits = 2000;
        assert!(logistics.license_truck(TruckType::Heavy));
        assert!(sim.upgrade_all_route_trucks(&graph, &mut logistics, 0, TruckType::Heavy));
        assert_eq!(logistics.routes[0].truck_type, TruckType::Heavy);
        assert_eq!(
            logistics.facilities[route_src].spawn_queue[0].truck_type,
            TruckType::Heavy
        );
        assert!(sim.route_trucks_uniform_of_type(route_src, route_dst, TruckType::Heavy));
        for _ in 0..(40 * 60) {
            sim.update(&mut graph, &mut logistics, 1.0 / 60.0);
            if logistics.facilities[route_src].queued_spawn_count() == 0 {
                break;
            }
        }
        assert_eq!(logistics.facilities[route_src].queued_spawn_count(), 0);
        assert_eq!(sim.trucks_on_route(route_src, route_dst), before_count + 1);
        assert!(sim.route_trucks_uniform_of_type(route_src, route_dst, TruckType::Heavy));

        // Expand world to expose a fresh empty route and verify it switches for free before spawning.
        logistics.credits = 1000;
        assert!(logistics.expand_for_region(&mut graph));
        assert!(logistics.routes.len() > 2);
        let empty_r = logistics.routes.len() - 1;
        let er_src = logistics.routes[empty_r].source_id;
        let er_dst = logistics.routes[empty_r].dest_id;
        assert_eq!(sim.trucks_on_route(er_src, er_dst), 0);
        assert!(sim.purchase_and_spawn_route_truck_of_type(
            &graph,
            &mut logistics,
            empty_r,
            TruckType::Medium,
        ));
        assert_eq!(logistics.routes[empty_r].truck_type, TruckType::Medium);
        assert_eq!(sim.trucks_on_route(er_src, er_dst), 1);
        assert!(sim.route_trucks_uniform_of_type(er_src, er_dst, TruckType::Medium));
    }

    #[test]
    fn trucks_traverse_river_bridges_to_deliver_between_opposite_banks() {
        use crate::road_graph::hash_seed;

        let mut graph = RoadGraph::new_organic(hash_seed("harbor-7"), 1);
        let mut logistics = LogisticsWorld::new_city(&graph);
        let river = graph.river.as_ref().expect("organic map must have a river").clone();

        assert_ne!(
            river.side_of(logistics.facilities[logistics.source_id].block_center),
            river.side_of(logistics.facilities[logistics.dest_id].block_center),
            "harbor-7 primary facilities must span opposite riverbanks"
        );

        let mut sim = TrafficSimulation::new(hash_seed("harbor-7"));
        sim.spawn_mixed_fleet(&graph, &mut logistics, 2, 0);
        assert_eq!(sim.vehicles.len(), 2);

        let mut saw_bridge_edge = false;
        let mut saw_mid_bridge_span = false;

        for _tick in 0..(120 * 60) {
            sim.update(&mut graph, &mut logistics, 1.0 / 60.0);

            let mut active_poses = Vec::new();
            for v in &sim.vehicles {
                let pose = sim.vehicle_pose(&graph, &logistics, v);
                assert!(
                    pose.position.x.is_finite() && pose.position.y.is_finite(),
                    "vehicle pose became non-finite: {:?}",
                    pose.position
                );
                if v.facility_drive.is_none() {
                    active_poses.push(pose.position);
                    let edge = &graph.edges[v.road_id];
                    if let Some(span) = &edge.bridge {
                        saw_bridge_edge = true;
                        if v.distance_along_road >= span.start_dist
                            && v.distance_along_road <= span.end_dist
                        {
                            saw_mid_bridge_span = true;
                            let river_dist = river.dist_to_centerline(pose.position);
                            let max_bridge_dist =
                                river.half_width + edge.total_width() * 0.8 + graph.lane_width + 5.0;
                            assert!(
                                river_dist <= max_bridge_dist,
                                "bridge-traversing vehicle drifted far from river channel: {river_dist}"
                            );
                        }
                    }
                }
            }

            for a in 0..active_poses.len() {
                for b in (a + 1)..active_poses.len() {
                    let sep = active_poses[a].distance(active_poses[b]);
                    assert!(
                        sep > 1.2,
                        "vehicles overlapped during river simulation: sep={sep:.2}"
                    );
                }
            }
        }

        assert!(saw_bridge_edge, "no truck ever entered a bridge edge");
        assert!(saw_mid_bridge_span, "no truck ever traversed over the river bridge span");
        assert!(
            logistics.facilities[logistics.dest_id].total_delivered > 0,
            "expected cross-river deliveries within 120 simulated seconds"
        );
    }

    #[test]
    fn four_way_yield_opposite_arms_yield_while_priority_corridor_flows_unobstructed() {
        let mut graph = RoadGraph::new_grid(3, 3, 100.0, 1);
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        logistics.facilities.clear();
        logistics.routes.clear();

        // 4-way center node 4: neighbors 1 (North), 7 (South), 3 (West), 5 (East).
        let find_road = |a: usize, b: usize| {
            graph
                .edges
                .iter()
                .find(|e| e.start_node == a && e.end_node == b)
                .unwrap()
                .id
        };
        let north_in = find_road(1, 4);
        let south_in = find_road(7, 4);
        let south_out = find_road(4, 7);
        let north_out = find_road(4, 1);
        let west_in = find_road(3, 4);
        let east_out = find_road(4, 5);

        let rule = graph
            .set_yield_rule(4, YieldArm::IncomingRoad(north_in))
            .expect("4-way intersection supports Yield with opposite arm pairing");
        assert!(rule.yield_matches_road(north_in));
        assert!(rule.yield_matches_road(south_in));
        assert!(!rule.yield_matches_road(west_in));

        let mut sim = TrafficSimulation::new(99);
        let r_stop = graph.edges[west_in].length() - graph.nodes[4].radius - 1.2;

        // Priority West->East vehicle near stop bar (38m back at 16 m/s -> reaches stop line ~1.3s).
        let mut prio = make_test_vehicle(0, west_in, r_stop - 22.0, 16.0, VehicleRole::Ambient);
        prio.target_speed = 16.0;
        prio.next_route = Some((east_out, 0));

        // North & South vehicles queued right near their yield bars.
        let mut yield_n = make_test_vehicle(1, north_in, r_stop - 1.0, 0.0, VehicleRole::Ambient);
        yield_n.target_speed = 15.0;
        yield_n.next_route = Some((south_out, 0));

        let mut yield_s = make_test_vehicle(2, south_in, r_stop - 1.0, 0.0, VehicleRole::Ambient);
        yield_s.target_speed = 15.0;
        yield_s.next_route = Some((north_out, 0));

        sim.vehicles = vec![prio, yield_n, yield_s];

        let mut prio_min_speed = f32::INFINITY;
        let mut prio_cleared = false;
        let mut yielding_held_while_prio_approaching = true;

        for _ in 0..(10 * 60) {
            sim.update(&mut graph, &mut logistics, 1.0 / 60.0);
            let vp = &sim.vehicles[0];
            if vp.road_id == west_in || !prio_cleared {
                prio_min_speed = prio_min_speed.min(vp.current_speed);
                if vp.road_id == east_out {
                    prio_cleared = true;
                }
            }
            if vp.road_id == west_in && vp.distance_along_road > r_stop - 20.0 {
                if sim.vehicles[1].road_id != north_in
                    || sim.vehicles[2].road_id != south_in
                {
                    yielding_held_while_prio_approaching = false;
                }
            }
        }

        assert!(prio_cleared, "Priority vehicle must cross 4-way Yield junction");
        assert!(
            prio_min_speed >= 15.5,
            "Priority corridor at 4-way Yield must not brake (min_speed={prio_min_speed:.2})"
        );
        assert!(
            yielding_held_while_prio_approaching,
            "Both North and South yielding arms must hold until priority West->East clears"
        );
        assert_eq!(sim.vehicles[1].road_id, south_out);
        assert_eq!(sim.vehicles[2].road_id, north_out);
    }

    #[test]
    fn multi_segment_truck_articulates_smoothly_around_corners_and_roundabouts() {
        assert_eq!(TruckType::Light.cargo_beds(), 1);
        assert_eq!(TruckType::Medium.cargo_beds(), 2);
        assert_eq!(TruckType::Heavy.cargo_beds(), 3);
        assert!(TruckType::Light.length() < TruckType::Medium.length());
        assert!(TruckType::Medium.length() < TruckType::Heavy.length());
        for kind in TruckType::ALL {
            let (cab, beds, hitches) = kind.segment_offsets();
            assert_eq!(beds.len(), kind.cargo_beds());
            assert_eq!(hitches.len(), kind.cargo_beds());
            assert!(cab > beds[0]);
            for w in beds.windows(2) {
                assert!(w[0] > w[1]);
            }
        }

        let mut graph = RoadGraph::new_grid(3, 3, 100.0, 1);
        let mut logistics = LogisticsWorld::new_farm_and_market(&graph);
        let find_road = |a: usize, b: usize| {
            graph
                .edges
                .iter()
                .find(|e| e.start_node == a && e.end_node == b)
                .unwrap()
                .id
        };
        let west_in = find_road(3, 4);
        let south_out = find_road(4, 7);

        // Convert center node 4 into a roundabout so a 3-bed Heavy truck articulates cleanly around the curve.
        graph.cycle_intersection_rule(4);
        assert!(matches!(
            graph.cycle_intersection_rule(4),
            Some(TrafficRule::Roundabout { .. })
        ));

        let mut truck = make_test_vehicle(0, west_in, 55.0, 12.0, VehicleRole::Ambient);
        truck.length = TruckType::Heavy.length();
        truck.width = TruckType::Heavy.width();
        truck.target_speed = 12.0;
        truck.next_route = Some((south_out, 0));

        let mut sim = TrafficSimulation::new(17);
        sim.vehicles.push(truck);

        let (cab_off, bed_offs, _) = TruckType::Heavy.segment_offsets();
        let mut max_articulation_bend = 1.0f32;

        for _ in 0..(12 * 60) {
            sim.update(&mut graph, &mut logistics, 1.0 / 60.0);
            let v = &sim.vehicles[0];
            let cab_pose = sim.vehicle_pose_at_offset(&graph, &logistics, v, cab_off);
            let mid_pose = sim.vehicle_pose_at_offset(&graph, &logistics, v, bed_offs[1]);
            let rear_pose = sim.vehicle_pose_at_offset(&graph, &logistics, v, bed_offs[2]);

            assert!(cab_pose.position.is_finite() && rear_pose.position.is_finite());
            // Longitudinal chord between cab and rear bed never collapses or explodes.
            let chord = cab_pose.position.distance(rear_pose.position);
            assert!(
                (4.0..=TruckType::Heavy.length()).contains(&chord),
                "Articulated cab-to-rear chord out of physical range: {chord:.2}"
            );
            max_articulation_bend = max_articulation_bend.min(cab_pose.heading.dot(rear_pose.heading));
            let _ = mid_pose;
        }

        assert!(
            max_articulation_bend < 0.90,
            "Expected multi-bed truck cab & rear bed headings to articulate around roundabout turn (min dot={max_articulation_bend:.3})"
        );
    }
}

