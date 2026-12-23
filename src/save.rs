//! Zero-dependency versioned JSON save/load serialization for the single active
//! game autosave slot and persistent user settings.
//!
//! Static world geometry (`RoadGraph` curves/splines, facility pad positions,
//! and shortest-path distance fields) is deterministically regenerated from
//! `active_seed` on load, keeping the serialized save compact and fast.

use std::fmt::Write as _;

use macroquad::math::Vec2;

use crate::logistics::{
    BayActivity, BaySlot, CommodityKind, DeliveryRateTracker, FacilityKind, FacilityUpgrades,
    GoalProgression, LogisticsWorld, ProgressionGoal, QueuedTruckSpawn, TruckType,
    DEFAULT_PRODUCTION_SPEEDS, DEFAULT_PROGRESSION_GOALS, MAX_FACILITY_BAYS, MAX_GOAL_TARGETS,
    MAX_MAP_EXPANSIONS, MAX_PRODUCTION_SPEED, MAX_STORAGE_CAPACITY, MAX_TRANSFER_SPEED,
    MIN_PRODUCTION_SPEED, MIN_STORAGE_CAPACITY, MIN_TRANSFER_SPEED,
};
use crate::road_graph::{
    hash_seed, IntersectionOccupancy, LightPhase, RoadGraph, RoadId, SignalAxis, TrafficLightState,
    TrafficRule, YieldArm,
};
use crate::settings::{key_from_label, key_label, GameSettings};
use crate::storage::{Storage, GAME_SAVE_KEY, SETTINGS_SAVE_KEY};
use crate::vehicle::{
    FacilityDrive, TrafficSimulation, TruckPhase, TruckState, Vehicle, VehicleRole,
};

/// Schema version for the single active-game save slot.
/// Incompatible or corrupted saves are ignored and overwritten on the next New Game.
pub const SAVE_FORMAT_VERSION: u32 = 10;
/// Schema version for persisted user settings.
pub const SETTINGS_FORMAT_VERSION: u32 = 2;

/// Lightweight summary displayed on the Front Page "Continue" button.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveSummary {
    pub seed: String,
    pub credits: u64,
    pub total_delivered: u64,
    pub truck_count: usize,
}

/// Complete restored world and session state ready to resume in `AppScreen::InGame`.
pub struct RestoredWorld {
    pub active_seed: String,
    pub graph: RoadGraph,
    pub logistics: LogisticsWorld,
    pub sim: TrafficSimulation,
    pub camera_target: Vec2,
    pub camera_ppm: f32,
    pub user_paused: bool,
    pub time_scale: f32,
    pub paused_farm_rates: Vec<(usize, f32)>,
}

#[derive(Clone, Debug)]
pub struct SavedNodeState {
    pub rule: TrafficRule,
    pub occupancy: IntersectionOccupancy,
}

#[derive(Clone, Debug)]
pub struct SavedBayState {
    pub occupant: Option<usize>,
    pub activity: BayActivity,
    pub progress: f32,
}

#[derive(Clone, Debug)]
pub struct SavedFacilityState {
    pub inventory: u32,
    pub max_inventory: u32,
    pub input_inventories: [u32; 2],
    pub max_input_inventory: u32,
    pub production_rate: f32,
    pub production_accum: f32,
    pub transfer_rate: f32,
    pub total_produced: u64,
    pub total_delivered: u64,
    pub activity_pulse: f32,
    pub upgrades: FacilityUpgrades,
    pub bays: Vec<SavedBayState>,
    pub spawn_queue: Vec<QueuedTruckSpawn>,
    pub prefer_spawn_queue: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedRoutePathState {
    pub to_dest_path: Vec<RoadId>,
    pub to_source_path: Vec<RoadId>,
    pub to_dest_custom: bool,
    pub to_source_custom: bool,
}

#[derive(Clone, Debug)]
pub struct SavedProgressionState {
    pub goals: [ProgressionGoal; 4],
    pub completed: [bool; 4],
    pub current_goal_index: usize,
}

impl Default for SavedProgressionState {
    fn default() -> Self {
        Self {
            goals: DEFAULT_PROGRESSION_GOALS,
            completed: [false; 4],
            current_goal_index: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SavedLogisticsState {
    pub credits: u64,
    pub payouts: [u64; CommodityKind::COUNT],
    pub storage_capacities: [u32; 4],
    pub production_speeds: [f32; 4],
    pub base_loading_speed: f32,
    pub base_unloading_speed: f32,
    pub delivery_rates: [DeliveryRateTracker; CommodityKind::COUNT],
    pub progression: SavedProgressionState,
    pub facilities: Vec<SavedFacilityState>,
    pub licensed_trucks: [bool; TruckType::COUNT],
    pub routes_trucks_purchased: Vec<u32>,
    pub routes_truck_types: Vec<TruckType>,
    pub route_paths: Vec<SavedRoutePathState>,
}

#[derive(Clone, Debug)]
pub struct SavedSimulationState {
    pub tick_count: u64,
    pub total_trips_completed: u64,
    pub rng_state: u64,
    pub vehicles: Vec<Vehicle>,
}

/// Serializable snapshot of the active game's seed and mutable simulation state.
#[derive(Clone, Debug)]
pub struct GameSave {
    pub version: u32,
    pub active_seed: String,
    pub saved_at_secs: f64,
    pub expansion_count: u32,
    pub camera_target: [f32; 2],
    pub camera_ppm: f32,
    pub user_paused: bool,
    pub time_scale: f32,
    pub paused_farm_rates: Vec<(usize, f32)>,
    pub nodes: Vec<SavedNodeState>,
    pub logistics: SavedLogisticsState,
    pub sim: SavedSimulationState,
}

impl GameSave {
    #[allow(clippy::too_many_arguments)]
    pub fn capture(
        active_seed: &str,
        saved_at_secs: f64,
        camera_target: Vec2,
        camera_ppm: f32,
        user_paused: bool,
        time_scale: f32,
        paused_farm_rates: &[(usize, f32)],
        graph: &RoadGraph,
        logistics: &LogisticsWorld,
        sim: &TrafficSimulation,
    ) -> Self {
        let nodes = graph
            .nodes
            .iter()
            .map(|n| SavedNodeState {
                rule: n.rule,
                occupancy: n.occupancy,
            })
            .collect();

        let facilities = logistics
            .facilities
            .iter()
            .map(|f| SavedFacilityState {
                inventory: f.inventory,
                max_inventory: f.max_inventory,
                input_inventories: f.input_inventories,
                max_input_inventory: f.max_input_inventory,
                production_rate: f.production_rate,
                production_accum: f.production_accum,
                transfer_rate: f.transfer_rate,
                total_produced: f.total_produced,
                total_delivered: f.total_delivered,
                activity_pulse: f.activity_pulse,
                upgrades: f.upgrades,
                bays: f
                    .bays
                    .iter()
                    .map(|b| SavedBayState {
                        occupant: b.occupant,
                        activity: b.activity,
                        progress: b.progress,
                    })
                    .collect(),
                spawn_queue: f.spawn_queue.clone(),
                prefer_spawn_queue: f.prefer_spawn_queue,
            })
            .collect();

        let routes_trucks_purchased = logistics
            .routes
            .iter()
            .map(|r| r.trucks_purchased)
            .collect();
        let routes_truck_types = logistics
            .routes
            .iter()
            .map(|r| r.truck_type)
            .collect();
        let route_paths = logistics
            .routes
            .iter()
            .map(|r| SavedRoutePathState {
                to_dest_path: r.to_dest_path.clone(),
                to_source_path: r.to_source_path.clone(),
                to_dest_custom: r.to_dest_custom,
                to_source_custom: r.to_source_custom,
            })
            .collect();

        Self {
            version: SAVE_FORMAT_VERSION,
            active_seed: active_seed.to_owned(),
            saved_at_secs,
            expansion_count: logistics.expansion_count,
            camera_target: [camera_target.x, camera_target.y],
            camera_ppm,
            user_paused,
            time_scale,
            paused_farm_rates: paused_farm_rates.to_vec(),
            nodes,
            logistics: SavedLogisticsState {
                credits: logistics.credits,
                payouts: logistics.payouts,
                storage_capacities: logistics.storage_capacities,
                production_speeds: logistics.production_speeds,
                base_loading_speed: logistics.base_loading_speed,
                base_unloading_speed: logistics.base_unloading_speed,
                delivery_rates: logistics.delivery_rates,
                progression: SavedProgressionState {
                    goals: logistics.progression.goals,
                    completed: logistics.progression.completed,
                    current_goal_index: logistics.progression.current_goal_index,
                },
                facilities,
                licensed_trucks: logistics.licensed_trucks,
                routes_trucks_purchased,
                routes_truck_types,
                route_paths,
            },
            sim: SavedSimulationState {
                tick_count: sim.tick_count,
                total_trips_completed: sim.total_trips_completed,
                rng_state: sim.rng_state(),
                vehicles: sim.vehicles.clone(),
            },
        }
    }

    pub fn summary(&self) -> SaveSummary {
        let total_delivered = self
            .logistics
            .facilities
            .iter()
            .map(|f| f.total_delivered)
            .sum();
        let active_trucks = self
            .sim
            .vehicles
            .iter()
            .filter(|v| v.as_truck().is_some())
            .count();
        let queued_trucks: usize = self
            .logistics
            .facilities
            .iter()
            .map(|f| f.spawn_queue.len())
            .sum();
        let truck_count = active_trucks + queued_trucks;

        SaveSummary {
            seed: self.active_seed.clone(),
            credits: self.logistics.credits,
            total_delivered,
            truck_count,
        }
    }

    /// Rebuilds the deterministic map from `active_seed` and overlays all saved state.
    /// Returns `None` if the save is incompatible or contains invalid/corrupted values.
    pub fn restore_world(&self, lanes_per_direction: usize) -> Option<RestoredWorld> {
        if self.version != SAVE_FORMAT_VERSION {
            return None;
        }
        if self.expansion_count > MAX_MAP_EXPANSIONS {
            return None;
        }
        if !self.camera_target[0].is_finite()
            || !self.camera_target[1].is_finite()
            || !self.camera_ppm.is_finite()
            || self.camera_ppm <= 0.0
            || !self.time_scale.is_finite()
            || self.time_scale <= 0.0
        {
            return None;
        }
        for &(_, rate) in &self.paused_farm_rates {
            if !rate.is_finite() || rate < 0.0 {
                return None;
            }
        }

        let numeric_seed = hash_seed(&self.active_seed);
        let mut graph = RoadGraph::new_organic(numeric_seed, lanes_per_direction);
        let mut logistics = LogisticsWorld::new_city(&graph);
        for _ in 0..self.expansion_count {
            if !logistics.expand_for_region(&mut graph) {
                return None;
            }
        }
        let mut sim = TrafficSimulation::new(self.sim.rng_state);

        if self.nodes.len() != graph.nodes.len() {
            return None;
        }
        if self.logistics.facilities.len() != logistics.facilities.len() {
            return None;
        }
        if self.logistics.routes_trucks_purchased.len() != logistics.routes.len()
            || self.logistics.routes_truck_types.len() != logistics.routes.len()
            || !self.logistics.licensed_trucks[TruckType::DEFAULT.index()]
        {
            return None;
        }
        for &(fac_id, _) in &self.paused_farm_rates {
            if fac_id >= logistics.facilities.len() {
                return None;
            }
        }

        for (node_idx, saved_node) in self.nodes.iter().enumerate() {
            if !validate_traffic_rule(&saved_node.rule)
                || !validate_occupancy(&saved_node.occupancy)
            {
                return None;
            }
            if let TrafficRule::Yield {
                yield_arm,
                secondary_arm,
            } = saved_node.rule
            {
                let arm_valid = |arm: YieldArm| {
                    let node = &graph.nodes[node_idx];
                    match arm {
                        YieldArm::IncomingRoad(r) => node.incoming_roads.contains(&r),
                        YieldArm::ExpansionStub(s) => node.expansion_stubs.contains(&s),
                    }
                };
                let road_count = graph.nodes[node_idx].connected_road_count();
                let valid = match road_count {
                    3 => arm_valid(yield_arm) && secondary_arm.is_none(),
                    4 => {
                        arm_valid(yield_arm)
                            && secondary_arm.is_some_and(|sec| {
                                arm_valid(sec)
                                    && graph.opposite_yield_arm(node_idx, yield_arm) == Some(sec)
                            })
                    }
                    _ => false,
                };
                if !valid {
                    return None;
                }
            }
            let node = &mut graph.nodes[node_idx];
            node.rule = saved_node.rule;
            node.sync_radius_for_rule();
            node.occupancy = saved_node.occupancy;
        }
        graph.geometry_revision = graph.geometry_revision.wrapping_add(1);

        for rate in &self.logistics.delivery_rates {
            if !rate.primary_tau_seconds.is_finite()
                || rate.primary_tau_seconds <= 0.0
                || !rate.smoothing_tau_seconds.is_finite()
                || rate.smoothing_tau_seconds <= 0.0
                || !rate.fast_rate.is_finite()
                || rate.fast_rate < 0.0
                || !rate.circles_per_minute.is_finite()
                || rate.circles_per_minute < 0.0
            {
                return None;
            }
        }
        if self.logistics.progression.current_goal_index > 4
            || self.logistics.progression.goals.iter().any(|g| {
                g.targets_per_minute
                    .iter()
                    .any(|v| !v.is_finite() || *v < 0.0)
            })
        {
            return None;
        }
        if !self.logistics.base_loading_speed.is_finite()
            || !self.logistics.base_unloading_speed.is_finite()
            || self
                .logistics
                .production_speeds
                .iter()
                .any(|s| !s.is_finite())
        {
            return None;
        }

        logistics.credits = self.logistics.credits;
        logistics.payouts = self.logistics.payouts;
        logistics.storage_capacities = self
            .logistics
            .storage_capacities
            .map(|c| c.clamp(MIN_STORAGE_CAPACITY, MAX_STORAGE_CAPACITY));
        logistics.production_speeds = self
            .logistics
            .production_speeds
            .map(|s| s.clamp(MIN_PRODUCTION_SPEED, MAX_PRODUCTION_SPEED));
        logistics.base_loading_speed = self
            .logistics
            .base_loading_speed
            .clamp(MIN_TRANSFER_SPEED, MAX_TRANSFER_SPEED);
        logistics.base_unloading_speed = self
            .logistics
            .base_unloading_speed
            .clamp(MIN_TRANSFER_SPEED, MAX_TRANSFER_SPEED);
        for (dst, saved) in logistics
            .delivery_rates
            .iter_mut()
            .zip(self.logistics.delivery_rates.iter())
        {
            *dst = DeliveryRateTracker {
                primary_tau_seconds: saved.primary_tau_seconds.max(1.0),
                smoothing_tau_seconds: saved.smoothing_tau_seconds.max(0.5),
                fast_rate: saved.fast_rate.max(0.0),
                circles_per_minute: saved.circles_per_minute.max(0.0),
                total_recorded: saved.total_recorded,
            };
        }
        logistics.progression = GoalProgression {
            goals: self.logistics.progression.goals.map(ProgressionGoal::clamped),
            completed: self.logistics.progression.completed,
            current_goal_index: self.logistics.progression.current_goal_index,
            pending_events: Vec::new(),
        };

        for (fac, saved_fac) in logistics
            .facilities
            .iter_mut()
            .zip(self.logistics.facilities.iter())
        {
            if saved_fac.bays.is_empty() || saved_fac.bays.len() > MAX_FACILITY_BAYS {
                return None;
            }
            if !saved_fac.production_rate.is_finite()
                || saved_fac.production_rate < 0.0
                || !saved_fac.production_accum.is_finite()
                || saved_fac.production_accum < 0.0
                || !saved_fac.transfer_rate.is_finite()
                || saved_fac.transfer_rate <= 0.0
                || !saved_fac.activity_pulse.is_finite()
            {
                return None;
            }

            fac.inventory = saved_fac.inventory.min(saved_fac.max_inventory);
            fac.max_inventory = saved_fac.max_inventory;
            fac.input_inventories = [
                saved_fac.input_inventories[0].min(saved_fac.max_input_inventory),
                saved_fac.input_inventories[1].min(saved_fac.max_input_inventory),
            ];
            fac.max_input_inventory = saved_fac.max_input_inventory;
            fac.production_rate = saved_fac.production_rate;
            fac.production_accum = saved_fac.production_accum;
            fac.transfer_rate = saved_fac.transfer_rate;
            fac.total_produced = saved_fac.total_produced;
            fac.total_delivered = saved_fac.total_delivered;
            fac.activity_pulse = saved_fac.activity_pulse.clamp(0.0, 1.0);
            fac.upgrades = saved_fac.upgrades;

            fac.bays.clear();
            for sb in &saved_fac.bays {
                if !sb.progress.is_finite() {
                    return None;
                }
                let mut bay = BaySlot::new(fac.block_center, Vec2::Y);
                bay.occupant = sb.occupant;
                bay.activity = sb.activity;
                bay.progress = sb.progress.clamp(0.0, 1.0);
                fac.bays.push(bay);
            }
            fac.relayout_bays();
            fac.spawn_queue = saved_fac.spawn_queue.clone();
            fac.prefer_spawn_queue = saved_fac.prefer_spawn_queue;
        }

        logistics.licensed_trucks = self.logistics.licensed_trucks;
        logistics.licensed_trucks[TruckType::DEFAULT.index()] = true;

        for ((route, &purchased), &truck_type) in logistics
            .routes
            .iter_mut()
            .zip(self.logistics.routes_trucks_purchased.iter())
            .zip(self.logistics.routes_truck_types.iter())
        {
            if !self.logistics.licensed_trucks[truck_type.index()] {
                return None;
            }
            route.trucks_purchased = purchased;
            route.truck_type = truck_type;
        }
        if !self.logistics.route_paths.is_empty() {
            if self.logistics.route_paths.len() != logistics.routes.len() {
                return None;
            }
            let facs = &logistics.facilities;
            for (route, saved_path) in logistics
                .routes
                .iter_mut()
                .zip(self.logistics.route_paths.iter())
            {
                let src_node = facs[route.source_id].host_node;
                let dst_node = facs[route.dest_id].host_node;
                if saved_path.to_dest_custom {
                    if !graph.is_simple_path(src_node, dst_node, &saved_path.to_dest_path) {
                        return None;
                    }
                    route.to_dest_path = saved_path.to_dest_path.clone();
                    route.to_dest_custom = true;
                } else if graph.is_simple_path(src_node, dst_node, &saved_path.to_dest_path) {
                    route.to_dest_path = saved_path.to_dest_path.clone();
                    route.to_dest_custom = false;
                }

                if saved_path.to_source_custom {
                    if !graph.is_simple_path(dst_node, src_node, &saved_path.to_source_path) {
                        return None;
                    }
                    route.to_source_path = saved_path.to_source_path.clone();
                    route.to_source_custom = true;
                } else if graph.is_simple_path(dst_node, src_node, &saved_path.to_source_path) {
                    route.to_source_path = saved_path.to_source_path.clone();
                    route.to_source_custom = false;
                }
            }
        }
        logistics.set_cached_graph_revision(graph.geometry_revision);

        for (fid, fac) in logistics.facilities.iter().enumerate() {
            for q in &fac.spawn_queue {
                let valid_origin = match fac.kind {
                    FacilityKind::Source => fid == q.source_id && fac.commodity == q.commodity,
                    FacilityKind::Processor => {
                        (fid == q.source_id && fac.commodity == q.commodity)
                            || (fid == q.dest_id && fac.input_slot_for(q.commodity).is_some())
                    }
                    FacilityKind::Destination => fid == q.dest_id && fac.commodity == q.commodity,
                };
                if !valid_origin {
                    return None;
                }
                let route = logistics.route_for_endpoints(q.source_id, q.dest_id)?;
                if route.commodity != q.commodity
                    || q.truck_type != route.truck_type
                    || !logistics.is_truck_licensed(q.truck_type)
                {
                    return None;
                }
            }
        }

        for v in &self.sim.vehicles {
            if !validate_vehicle(v, &graph, &logistics) {
                return None;
            }
            if let VehicleRole::DeliveryTruck(t) = v.role {
                let Some(route) = logistics
                    .routes
                    .iter()
                    .find(|r| r.source_id == t.source_id && r.dest_id == t.dest_id)
                else {
                    return None;
                };
                if t.truck_type != route.truck_type {
                    return None;
                }
            }
        }
        sim.tick_count = self.sim.tick_count;
        sim.total_trips_completed = self.sim.total_trips_completed;
        sim.vehicles = self.sim.vehicles.clone();
        for v in &mut sim.vehicles {
            if let VehicleRole::DeliveryTruck(t) = v.role {
                v.length = t.truck_type.length();
                v.width = t.truck_type.width();
            }
        }

        Some(RestoredWorld {
            active_seed: self.active_seed.clone(),
            graph,
            logistics,
            sim,
            camera_target: Vec2::new(self.camera_target[0], self.camera_target[1]),
            camera_ppm: self.camera_ppm.clamp(0.38, 14.0),
            user_paused: self.user_paused,
            time_scale: self.time_scale.clamp(0.25, 16.0),
            paused_farm_rates: self.paused_farm_rates.clone(),
        })
    }

    pub fn to_json(&self) -> String {
        let mut w = json::Writer::with_capacity(4096);
        w.begin_object();
        w.field_u64("version", self.version as u64);
        w.field_str("active_seed", &self.active_seed);
        w.field_f64("saved_at_secs", self.saved_at_secs);
        w.field_u64("expansion_count", self.expansion_count as u64);
        w.field_key("camera_target");
        w.begin_array();
        w.f32(self.camera_target[0]);
        w.f32(self.camera_target[1]);
        w.end_array();
        w.field_f32("camera_ppm", self.camera_ppm);
        w.field_bool("user_paused", self.user_paused);
        w.field_f32("time_scale", self.time_scale);
        w.field_key("paused_farm_rates");
        w.begin_array();
        for &(fac_id, rate) in &self.paused_farm_rates {
            w.begin_object();
            w.field_u64("facility_id", fac_id as u64);
            w.field_f32("rate", rate);
            w.end_object();
        }
        w.end_array();

        w.field_key("nodes");
        w.begin_array();
        for n in &self.nodes {
            write_saved_node(&mut w, n);
        }
        w.end_array();

        w.field_key("logistics");
        write_saved_logistics(&mut w, &self.logistics);

        w.field_key("sim");
        write_saved_sim(&mut w, &self.sim);

        w.end_object();
        w.finish()
    }

    pub fn from_json(raw: &str) -> Option<Self> {
        let root = json::parse(raw)?;
        let obj = root.as_object()?;
        let version = obj.get("version")?.as_u32()?;
        if version != SAVE_FORMAT_VERSION {
            return None;
        }
        let active_seed = obj.get("active_seed")?.as_str()?.to_owned();
        let saved_at_secs = obj.get("saved_at_secs")?.as_f64()?;
        let expansion_count = obj.get("expansion_count")?.as_u32()?;
        let cam_arr = obj.get("camera_target")?.as_array()?;
        if cam_arr.len() != 2 {
            return None;
        }
        let camera_target = [cam_arr[0].as_f32()?, cam_arr[1].as_f32()?];
        let camera_ppm = obj.get("camera_ppm")?.as_f32()?;
        let user_paused = obj.get("user_paused")?.as_bool()?;
        let time_scale = obj.get("time_scale")?.as_f32()?;
        let paused_arr = obj.get("paused_farm_rates")?.as_array()?;
        let mut paused_farm_rates = Vec::with_capacity(paused_arr.len());
        for item in paused_arr {
            let p_obj = item.as_object()?;
            paused_farm_rates.push((
                p_obj.get("facility_id")?.as_usize()?,
                p_obj.get("rate")?.as_f32()?,
            ));
        }

        let nodes_arr = obj.get("nodes")?.as_array()?;
        let mut nodes = Vec::with_capacity(nodes_arr.len());
        for item in nodes_arr {
            nodes.push(read_saved_node(item)?);
        }

        let logistics = read_saved_logistics(obj.get("logistics")?)?;
        let sim = read_saved_sim(obj.get("sim")?)?;

        Some(Self {
            version,
            active_seed,
            saved_at_secs,
            expansion_count,
            camera_target,
            camera_ppm,
            user_paused,
            time_scale,
            paused_farm_rates,
            nodes,
            logistics,
            sim,
        })
    }
}

/// Persists a [`GameSave`] snapshot into `store`, overwriting any previous save.
pub fn save_game_to(store: &dyn Storage, save: &GameSave) -> bool {
    store.set(GAME_SAVE_KEY, &save.to_json())
}

/// Loads and structurally validates a [`GameSave`] against `lanes_per_direction`.
pub fn load_valid_save_from(store: &dyn Storage, lanes_per_direction: usize) -> Option<GameSave> {
    let raw = store.get(GAME_SAVE_KEY)?;
    let save = GameSave::from_json(&raw)?;
    save.restore_world(lanes_per_direction)?;
    Some(save)
}

/// Loads and validates a [`SaveSummary`] for the Front Page Continue button.
#[cfg(test)]
pub fn load_save_summary_from(
    store: &dyn Storage,
    lanes_per_direction: usize,
) -> Option<SaveSummary> {
    load_valid_save_from(store, lanes_per_direction).map(|s| s.summary())
}

/// Serializes [`GameSettings`] into compact JSON.
pub fn settings_to_json(settings: &GameSettings) -> String {
    let mut w = json::Writer::with_capacity(512);
    w.begin_object();
    w.field_u64("version", SETTINGS_FORMAT_VERSION as u64);
    w.field_f32("scroll_sensitivity", settings.scroll_sensitivity);
    w.field_str("cheat_money_key", key_label(settings.cheat_money_key));
    w.field_key("storage_capacities");
    w.begin_array();
    for cap in settings.storage_capacities {
        w.u64(cap as u64);
    }
    w.end_array();
    w.field_key("production_speeds");
    w.begin_array();
    for spd in settings.production_speeds {
        w.f32(spd);
    }
    w.end_array();
    w.field_f32("base_loading_speed", settings.base_loading_speed);
    w.field_f32("base_unloading_speed", settings.base_unloading_speed);
    w.field_f32("truck_speed", settings.truck_speed);
    w.field_key("goals");
    w.begin_array();
    for goal in settings.goals {
        w.begin_object();
        w.field_key("targets");
        w.begin_array();
        for t in goal.targets_per_minute {
            w.f32(t);
        }
        w.end_array();
        w.end_object();
    }
    w.end_array();
    w.end_object();
    w.finish()
}

/// Parses [`GameSettings`] from JSON, returning `None` if outdated or invalid.
pub fn settings_from_json(raw: &str) -> Option<GameSettings> {
    let root = json::parse(raw)?;
    let obj = root.as_object()?;
    if obj.get("version")?.as_u32()? != SETTINGS_FORMAT_VERSION {
        return None;
    }

    let mut settings = GameSettings::default();
    let scroll = obj.get("scroll_sensitivity")?.as_f32()?;
    if !scroll.is_finite() {
        return None;
    }
    settings.set_scroll_sensitivity(scroll);

    let key_str = obj.get("cheat_money_key")?.as_str()?;
    let key = key_from_label(key_str)?;
    settings.set_cheat_money_key(key);

    let caps = obj.get("storage_capacities")?.as_array()?;
    if caps.len() != 4 {
        return None;
    }
    for (idx, item) in caps.iter().enumerate() {
        settings.set_storage_capacity(idx, item.as_u32()?);
    }

    if let Some(prod_val) = obj.get("production_speeds") {
        let prods = prod_val.as_array()?;
        if prods.len() != 4 {
            return None;
        }
        for (idx, item) in prods.iter().enumerate() {
            let spd = item.as_f32()?;
            if !spd.is_finite() {
                return None;
            }
            settings.set_production_speed(idx, spd);
        }
    }

    let load_spd = obj.get("base_loading_speed")?.as_f32()?;
    let unload_spd = obj.get("base_unloading_speed")?.as_f32()?;
    if !load_spd.is_finite() || !unload_spd.is_finite() {
        return None;
    }
    settings.set_base_loading_speed(load_spd);
    settings.set_base_unloading_speed(unload_spd);

    if let Some(truck_val) = obj.get("truck_speed") {
        let truck_spd = truck_val.as_f32()?;
        if !truck_spd.is_finite() {
            return None;
        }
        settings.set_truck_speed(truck_spd);
    }

    if let Some(goals_val) = obj.get("goals") {
        let goals_arr = goals_val.as_array()?;
        if goals_arr.len() != 4 {
            return None;
        }
        for (idx, item) in goals_arr.iter().enumerate() {
            let gobj = item.as_object()?;
            let t_arr = gobj.get("targets")?.as_array()?;
            if t_arr.len() != MAX_GOAL_TARGETS {
                return None;
            }
            for (slot, tv) in t_arr.iter().enumerate() {
                let rate = tv.as_f32()?;
                if !rate.is_finite() {
                    return None;
                }
                settings.set_goal_target(idx, slot, rate);
            }
        }
    }

    Some(settings)
}

pub fn save_settings_to(store: &dyn Storage, settings: &GameSettings) -> bool {
    store.set(SETTINGS_SAVE_KEY, &settings_to_json(settings))
}

pub fn load_settings_from(store: &dyn Storage) -> Option<GameSettings> {
    let raw = store.get(SETTINGS_SAVE_KEY)?;
    settings_from_json(&raw)
}

fn validate_traffic_rule(rule: &TrafficRule) -> bool {
    match *rule {
        TrafficRule::Yield { .. } => true,
        TrafficRule::StopSign { min_stop_time } => {
            min_stop_time.is_finite() && min_stop_time >= 0.0
        }
        TrafficRule::TrafficLight(light) => {
            light.timer.is_finite()
                && light.timer >= 0.0
                && light.green_duration.is_finite()
                && light.green_duration > 0.0
                && light.yellow_duration.is_finite()
                && light.yellow_duration > 0.0
                && light.all_red_duration.is_finite()
                && light.all_red_duration > 0.0
        }
        TrafficRule::Roundabout { inner_radius } => {
            inner_radius.is_finite() && inner_radius > 0.0
        }
    }
}

fn validate_occupancy(occ: &IntersectionOccupancy) -> bool {
    occ.hold_timer.is_finite()
        && occ.hold_timer >= 0.0
        && occ
            .active_approach_dir
            .is_none_or(|d| d.x.is_finite() && d.y.is_finite())
}

fn validate_vehicle(v: &Vehicle, graph: &RoadGraph, logistics: &LogisticsWorld) -> bool {
    if v.road_id >= graph.edges.len() || v.lane_index >= graph.edges[v.road_id].lanes.len() {
        return false;
    }
    if !v.distance_along_road.is_finite()
        || v.distance_along_road < 0.0
        || !v.current_speed.is_finite()
        || v.current_speed < 0.0
        || !v.length.is_finite()
        || v.length <= 0.0
        || !v.width.is_finite()
        || v.width <= 0.0
        || !v.target_speed.is_finite()
        || v.target_speed <= 0.0
        || !v.brake_intensity.is_finite()
        || !v.stop_wait_time.is_finite()
        || v.stop_wait_time < 0.0
        || v.color.iter().any(|c| !c.is_finite())
    {
        return false;
    }
    if let Some((nr, nl)) = v.next_route {
        if nr >= graph.edges.len() || nl >= graph.edges[nr].lanes.len() {
            return false;
        }
    }
    if let Some((pr, pl)) = v.prev_route {
        if pr >= graph.edges.len() || pl >= graph.edges[pr].lanes.len() {
            return false;
        }
    }
    if let Some((fid, bay_idx)) = v.prev_facility_exit {
        if fid >= logistics.facilities.len() || bay_idx >= logistics.facilities[fid].bays.len() {
            return false;
        }
    }
    if let Some(drive) = v.facility_drive {
        match drive {
            FacilityDrive::Entering {
                facility_id,
                bay_index,
                dist,
                from_road,
                from_lane,
            } => {
                if facility_id >= logistics.facilities.len()
                    || bay_index.is_some_and(|b| b >= logistics.facilities[facility_id].bays.len())
                    || !dist.is_finite()
                    || dist < 0.0
                    || from_road >= graph.edges.len()
                    || from_lane >= graph.edges[from_road].lanes.len()
                {
                    return false;
                }
            }
            FacilityDrive::Exiting {
                facility_id,
                holding_bay_index,
                path_bay_index,
                dist,
                target_fid,
                out_route,
                stop_wait_time,
                ..
            } => {
                if facility_id >= logistics.facilities.len()
                    || holding_bay_index
                        .is_some_and(|b| b >= logistics.facilities[facility_id].bays.len())
                    || path_bay_index >= logistics.facilities[facility_id].bays.len()
                    || !dist.is_finite()
                    || dist < 0.0
                    || target_fid >= logistics.facilities.len()
                    || out_route.is_some_and(|(r, l)| {
                        r >= graph.edges.len() || l >= graph.edges[r].lanes.len()
                    })
                    || !stop_wait_time.is_finite()
                    || stop_wait_time < 0.0
                {
                    return false;
                }
            }
        }
    }
    if let Some(cn) = v.claimed_node {
        if cn >= graph.nodes.len() {
            return false;
        }
    }

    match v.role {
        VehicleRole::Ambient => true,
        VehicleRole::DeliveryTruck(t) => {
            if t.source_id >= logistics.facilities.len()
                || t.dest_id >= logistics.facilities.len()
                || t.max_load != t.truck_type.capacity()
                || t.cargo > t.max_load
            {
                return false;
            }
            let src_fac = &logistics.facilities[t.source_id];
            let dst_fac = &logistics.facilities[t.dest_id];
            let valid_dest = (dst_fac.kind == FacilityKind::Destination
                && dst_fac.commodity == t.commodity)
                || (dst_fac.kind == FacilityKind::Processor
                    && dst_fac.input_slot_for(t.commodity).is_some());
            if t.commodity != src_fac.commodity || !valid_dest {
                return false;
            }
            match t.phase {
                TruckPhase::HeadingToSource | TruckPhase::HeadingToDestination => true,
                TruckPhase::LoadingAtSource {
                    bay_index,
                    wait_timer,
                    transfer_accum,
                } => {
                    bay_index < logistics.facilities[t.source_id].bays.len()
                        && wait_timer.is_finite()
                        && wait_timer >= 0.0
                        && transfer_accum.is_finite()
                        && transfer_accum >= 0.0
                }
                TruckPhase::UnloadingAtDestination {
                    bay_index,
                    wait_timer,
                    transfer_accum,
                    ..
                } => {
                    bay_index < logistics.facilities[t.dest_id].bays.len()
                        && wait_timer.is_finite()
                        && wait_timer >= 0.0
                        && transfer_accum.is_finite()
                        && transfer_accum >= 0.0
                }
                TruckPhase::WaitingToDispatch {
                    facility_id,
                    bay_index,
                    ..
                } => {
                    facility_id < logistics.facilities.len()
                        && bay_index < logistics.facilities[facility_id].bays.len()
                }
            }
        }
    }
}

fn signal_axis_str(axis: SignalAxis) -> &'static str {
    match axis {
        SignalAxis::NorthSouth => "ns",
        SignalAxis::EastWest => "ew",
    }
}

fn parse_signal_axis(s: &str) -> Option<SignalAxis> {
    match s {
        "ns" => Some(SignalAxis::NorthSouth),
        "ew" => Some(SignalAxis::EastWest),
        _ => None,
    }
}

fn light_phase_str(phase: LightPhase) -> &'static str {
    match phase {
        LightPhase::Green => "green",
        LightPhase::Yellow => "yellow",
        LightPhase::AllRed => "all_red",
    }
}

fn parse_light_phase(s: &str) -> Option<LightPhase> {
    match s {
        "green" => Some(LightPhase::Green),
        "yellow" => Some(LightPhase::Yellow),
        "all_red" => Some(LightPhase::AllRed),
        _ => None,
    }
}

fn bay_activity_str(act: BayActivity) -> &'static str {
    match act {
        BayActivity::Empty => "empty",
        BayActivity::Loading => "loading",
        BayActivity::Unloading => "unloading",
        BayActivity::WaitingEmpty => "waiting_empty",
        BayActivity::ReadyToExit => "ready_to_exit",
    }
}

fn parse_bay_activity(s: &str) -> Option<BayActivity> {
    match s {
        "empty" => Some(BayActivity::Empty),
        "loading" => Some(BayActivity::Loading),
        "unloading" => Some(BayActivity::Unloading),
        "waiting_empty" => Some(BayActivity::WaitingEmpty),
        "ready_to_exit" => Some(BayActivity::ReadyToExit),
        _ => None,
    }
}

fn commodity_str(c: CommodityKind) -> &'static str {
    match c {
        CommodityKind::Circle => "circle",
        CommodityKind::Square => "square",
        CommodityKind::Triangle => "triangle",
        CommodityKind::Block => "block",
        CommodityKind::Ring => "ring",
        CommodityKind::Prism => "prism",
        CommodityKind::Gear => "gear",
        CommodityKind::Beacon => "beacon",
        CommodityKind::Module => "module",
        CommodityKind::Core => "core",
        CommodityKind::Engine => "engine",
        CommodityKind::Turbine => "turbine",
        CommodityKind::Dynamo => "dynamo",
        CommodityKind::Optics => "optics",
        CommodityKind::Alloy => "alloy",
    }
}

fn parse_commodity(s: &str) -> Option<CommodityKind> {
    match s {
        "circle" => Some(CommodityKind::Circle),
        "square" => Some(CommodityKind::Square),
        "triangle" => Some(CommodityKind::Triangle),
        "block" => Some(CommodityKind::Block),
        "ring" => Some(CommodityKind::Ring),
        "prism" => Some(CommodityKind::Prism),
        "gear" => Some(CommodityKind::Gear),
        "beacon" => Some(CommodityKind::Beacon),
        "module" => Some(CommodityKind::Module),
        "core" => Some(CommodityKind::Core),
        "engine" => Some(CommodityKind::Engine),
        "turbine" => Some(CommodityKind::Turbine),
        "dynamo" => Some(CommodityKind::Dynamo),
        "optics" => Some(CommodityKind::Optics),
        "alloy" => Some(CommodityKind::Alloy),
        _ => None,
    }
}

fn write_saved_node(w: &mut json::Writer, node: &SavedNodeState) {
    w.begin_object();
    w.field_key("rule");
    w.begin_object();
    match node.rule {
        TrafficRule::Yield {
            yield_arm,
            secondary_arm,
        } => {
            w.field_str("kind", "yield");
            match yield_arm {
                YieldArm::IncomingRoad(road_id) => w.field_u64("yield_road", road_id as u64),
                YieldArm::ExpansionStub(stub_idx) => w.field_u64("yield_stub", stub_idx as u64),
            }
            if let Some(sec) = secondary_arm {
                match sec {
                    YieldArm::IncomingRoad(road_id) => {
                        w.field_u64("secondary_yield_road", road_id as u64)
                    }
                    YieldArm::ExpansionStub(stub_idx) => {
                        w.field_u64("secondary_yield_stub", stub_idx as u64)
                    }
                }
            }
        }
        TrafficRule::StopSign { min_stop_time } => {
            w.field_str("kind", "stop_sign");
            w.field_f32("min_stop_time", min_stop_time);
        }
        TrafficRule::TrafficLight(light) => {
            w.field_str("kind", "traffic_light");
            w.field_str("active_axis", signal_axis_str(light.active_axis));
            w.field_str("phase", light_phase_str(light.phase));
            w.field_f32("timer", light.timer);
            w.field_f32("green_duration", light.green_duration);
            w.field_f32("yellow_duration", light.yellow_duration);
            w.field_f32("all_red_duration", light.all_red_duration);
        }
        TrafficRule::Roundabout { inner_radius } => {
            w.field_str("kind", "roundabout");
            w.field_f32("inner_radius", inner_radius);
        }
    }
    w.end_object();

    w.field_key("occupancy");
    w.begin_object();
    w.field_opt_u64("active_vehicle", node.occupancy.active_vehicle.map(|id| id as u64));
    w.field_opt_str(
        "active_axis",
        node.occupancy.active_axis.map(signal_axis_str),
    );
    w.field_key("active_approach_dir");
    match node.occupancy.active_approach_dir {
        Some(dir) => {
            w.begin_array();
            w.f32(dir.x);
            w.f32(dir.y);
            w.end_array();
        }
        None => w.null(),
    }
    w.field_u64("occupants", node.occupancy.occupants as u64);
    w.field_f32("hold_timer", node.occupancy.hold_timer);
    w.end_object();

    w.end_object();
}

fn read_saved_node(val: &json::Value) -> Option<SavedNodeState> {
    let obj = val.as_object()?;
    let rule_obj = obj.get("rule")?.as_object()?;
    let rule = match rule_obj.get("kind")?.as_str()? {
        "yield" => {
            let yield_arm = match (rule_obj.get("yield_road"), rule_obj.get("yield_stub")) {
                (Some(r), None) => YieldArm::IncomingRoad(r.as_usize()?),
                (None, Some(s)) => YieldArm::ExpansionStub(s.as_usize()?),
                _ => return None,
            };
            let secondary_arm = match (
                rule_obj.get("secondary_yield_road"),
                rule_obj.get("secondary_yield_stub"),
            ) {
                (None, None) => None,
                (Some(r), None) => Some(YieldArm::IncomingRoad(r.as_usize()?)),
                (None, Some(s)) => Some(YieldArm::ExpansionStub(s.as_usize()?)),
                _ => return None,
            };
            TrafficRule::Yield {
                yield_arm,
                secondary_arm,
            }
        }
        "stop_sign" => TrafficRule::StopSign {
            min_stop_time: rule_obj.get("min_stop_time")?.as_f32()?,
        },
        "traffic_light" => TrafficRule::TrafficLight(TrafficLightState {
            active_axis: parse_signal_axis(rule_obj.get("active_axis")?.as_str()?)?,
            phase: parse_light_phase(rule_obj.get("phase")?.as_str()?)?,
            timer: rule_obj.get("timer")?.as_f32()?,
            green_duration: rule_obj.get("green_duration")?.as_f32()?,
            yellow_duration: rule_obj.get("yellow_duration")?.as_f32()?,
            all_red_duration: rule_obj.get("all_red_duration")?.as_f32()?,
        }),
        "roundabout" => TrafficRule::Roundabout {
            inner_radius: rule_obj.get("inner_radius")?.as_f32()?,
        },
        _ => return None,
    };

    let occ_obj = obj.get("occupancy")?.as_object()?;
    let active_vehicle = occ_obj.get("active_vehicle")?.as_opt_usize()?;
    let active_axis = match occ_obj.get("active_axis")?.as_opt_str()? {
        Some(s) => Some(parse_signal_axis(s)?),
        None => None,
    };
    let active_approach_dir = match occ_obj.get("active_approach_dir")? {
        json::Value::Null => None,
        other => {
            let arr = other.as_array()?;
            if arr.len() != 2 {
                return None;
            }
            Some(Vec2::new(arr[0].as_f32()?, arr[1].as_f32()?))
        }
    };
    let occupants = occ_obj.get("occupants")?.as_u32()?;
    let hold_timer = occ_obj.get("hold_timer")?.as_f32()?;

    Some(SavedNodeState {
        rule,
        occupancy: IntersectionOccupancy {
            active_vehicle,
            active_axis,
            active_approach_dir,
            occupants,
            hold_timer,
        },
    })
}

fn write_delivery_rate(w: &mut json::Writer, dr: &DeliveryRateTracker) {
    w.begin_object();
    w.field_f32("primary_tau_seconds", dr.primary_tau_seconds);
    w.field_f32("smoothing_tau_seconds", dr.smoothing_tau_seconds);
    w.field_f32("fast_rate", dr.fast_rate);
    w.field_f32("circles_per_minute", dr.circles_per_minute);
    w.field_u64("total_recorded", dr.total_recorded);
    w.end_object();
}

fn read_delivery_rate(val: &json::Value) -> Option<DeliveryRateTracker> {
    let dr_obj = val.as_object()?;
    if dr_obj.get("primary_tau_seconds").is_some() {
        Some(DeliveryRateTracker {
            primary_tau_seconds: dr_obj.get("primary_tau_seconds")?.as_f32()?,
            smoothing_tau_seconds: dr_obj.get("smoothing_tau_seconds")?.as_f32()?,
            fast_rate: dr_obj.get("fast_rate")?.as_f32()?,
            circles_per_minute: dr_obj.get("circles_per_minute")?.as_f32()?,
            total_recorded: dr_obj.get("total_recorded")?.as_u64()?,
        })
    } else {
        // Legacy v2 10s-window save migration.
        let cpm = dr_obj.get("circles_per_minute")?.as_f32()?;
        Some(DeliveryRateTracker::from_steady_rate(cpm))
    }
}

fn write_saved_logistics(w: &mut json::Writer, log: &SavedLogisticsState) {
    w.begin_object();
    w.field_u64("credits", log.credits);

    w.field_key("payouts");
    w.begin_array();
    for p in log.payouts {
        w.u64(p);
    }
    w.end_array();

    w.field_key("storage_capacities");
    w.begin_array();
    for cap in log.storage_capacities {
        w.u64(cap as u64);
    }
    w.end_array();

    w.field_key("production_speeds");
    w.begin_array();
    for spd in log.production_speeds {
        w.f32(spd);
    }
    w.end_array();

    w.field_f32("base_loading_speed", log.base_loading_speed);
    w.field_f32("base_unloading_speed", log.base_unloading_speed);

    w.field_key("delivery_rates");
    w.begin_array();
    for dr in &log.delivery_rates {
        write_delivery_rate(w, dr);
    }
    w.end_array();

    w.field_key("progression");
    w.begin_object();
    w.field_u64(
        "current_goal_index",
        log.progression.current_goal_index as u64,
    );
    w.field_key("completed");
    w.begin_array();
    for &done in &log.progression.completed {
        w.bool(done);
    }
    w.end_array();
    w.field_key("goals");
    w.begin_array();
    for goal in log.progression.goals {
        w.begin_object();
        w.field_key("targets");
        w.begin_array();
        for t in goal.targets_per_minute {
            w.f32(t);
        }
        w.end_array();
        w.end_object();
    }
    w.end_array();
    w.end_object();

    w.field_key("facilities");
    w.begin_array();
    for f in &log.facilities {
        w.begin_object();
        w.field_u64("inventory", f.inventory as u64);
        w.field_u64("max_inventory", f.max_inventory as u64);
        w.field_key("input_inventories");
        w.begin_array();
        for qty in f.input_inventories {
            w.u64(qty as u64);
        }
        w.end_array();
        w.field_u64("max_input_inventory", f.max_input_inventory as u64);
        w.field_f32("production_rate", f.production_rate);
        w.field_f32("production_accum", f.production_accum);
        w.field_f32("transfer_rate", f.transfer_rate);
        w.field_u64("total_produced", f.total_produced);
        w.field_u64("total_delivered", f.total_delivered);
        w.field_f32("activity_pulse", f.activity_pulse);

        w.field_key("upgrades");
        w.begin_object();
        w.field_u64("production_level", f.upgrades.production_level as u64);
        w.field_u64("storage_level", f.upgrades.storage_level as u64);
        w.field_u64("transfer_level", f.upgrades.transfer_level as u64);
        w.field_u64("bay_upgrades", f.upgrades.bay_upgrades as u64);
        w.field_u64("payout_level", f.upgrades.payout_level as u64);
        w.end_object();

        w.field_key("bays");
        w.begin_array();
        for b in &f.bays {
            w.begin_object();
            w.field_opt_u64("occupant", b.occupant.map(|o| o as u64));
            w.field_str("activity", bay_activity_str(b.activity));
            w.field_f32("progress", b.progress);
            w.end_object();
        }
        w.end_array();

        w.field_key("spawn_queue");
        w.begin_array();
        for q in &f.spawn_queue {
            w.begin_object();
            w.field_u64("source_id", q.source_id as u64);
            w.field_u64("dest_id", q.dest_id as u64);
            w.field_str("commodity", commodity_str(q.commodity));
            w.field_str("truck_type", q.truck_type.as_str());
            w.end_object();
        }
        w.end_array();
        w.field_bool("prefer_spawn_queue", f.prefer_spawn_queue);
        w.end_object();
    }
    w.end_array();

    w.field_key("licensed_trucks");
    w.begin_array();
    for &lic in &log.licensed_trucks {
        w.bool(lic);
    }
    w.end_array();

    w.field_key("routes_trucks_purchased");
    w.begin_array();
    for &count in &log.routes_trucks_purchased {
        w.u64(count as u64);
    }
    w.end_array();

    w.field_key("routes_truck_types");
    w.begin_array();
    for &tt in &log.routes_truck_types {
        w.str(tt.as_str());
    }
    w.end_array();

    w.field_key("route_paths");
    w.begin_array();
    for rp in &log.route_paths {
        w.begin_object();
        w.field_key("to_dest_path");
        w.begin_array();
        for &rid in &rp.to_dest_path {
            w.u64(rid as u64);
        }
        w.end_array();
        w.field_key("to_source_path");
        w.begin_array();
        for &rid in &rp.to_source_path {
            w.u64(rid as u64);
        }
        w.end_array();
        w.field_bool("to_dest_custom", rp.to_dest_custom);
        w.field_bool("to_source_custom", rp.to_source_custom);
        w.end_object();
    }
    w.end_array();

    w.end_object();
}

fn read_saved_logistics(val: &json::Value) -> Option<SavedLogisticsState> {
    let obj = val.as_object()?;
    let credits = obj.get("credits")?.as_u64()?;

    let payouts_arr = obj.get("payouts")?.as_array()?;
    if payouts_arr.len() != CommodityKind::COUNT {
        return None;
    }
    let mut payouts = [0u64; CommodityKind::COUNT];
    for (idx, item) in payouts_arr.iter().enumerate() {
        payouts[idx] = item.as_u64()?;
    }

    let caps_arr = obj.get("storage_capacities")?.as_array()?;
    if caps_arr.len() != 4 {
        return None;
    }
    let storage_capacities = [
        caps_arr[0].as_u32()?,
        caps_arr[1].as_u32()?,
        caps_arr[2].as_u32()?,
        caps_arr[3].as_u32()?,
    ];

    let production_speeds = if let Some(prod_val) = obj.get("production_speeds") {
        let prod_arr = prod_val.as_array()?;
        if prod_arr.len() != 4 {
            return None;
        }
        [
            prod_arr[0].as_f32()?,
            prod_arr[1].as_f32()?,
            prod_arr[2].as_f32()?,
            prod_arr[3].as_f32()?,
        ]
    } else {
        DEFAULT_PRODUCTION_SPEEDS
    };

    let base_loading_speed = obj.get("base_loading_speed")?.as_f32()?;
    let base_unloading_speed = obj.get("base_unloading_speed")?.as_f32()?;

    let rates_arr = obj.get("delivery_rates")?.as_array()?;
    if rates_arr.len() != CommodityKind::COUNT {
        return None;
    }
    let mut delivery_rates = [DeliveryRateTracker::default(); CommodityKind::COUNT];
    for (idx, item) in rates_arr.iter().enumerate() {
        delivery_rates[idx] = read_delivery_rate(item)?;
    }

    let progression = if let Some(prog_val) = obj.get("progression") {
        let pobj = prog_val.as_object()?;
        let current_goal_index = pobj.get("current_goal_index")?.as_usize()?;
        let comp_arr = pobj.get("completed")?.as_array()?;
        if comp_arr.len() != 4 {
            return None;
        }
        let completed = [
            comp_arr[0].as_bool()?,
            comp_arr[1].as_bool()?,
            comp_arr[2].as_bool()?,
            comp_arr[3].as_bool()?,
        ];
        let goals_arr = pobj.get("goals")?.as_array()?;
        if goals_arr.len() != 4 {
            return None;
        }
        let mut goals = DEFAULT_PROGRESSION_GOALS;
        for (idx, item) in goals_arr.iter().enumerate() {
            let gobj = item.as_object()?;
            let t_arr = gobj.get("targets")?.as_array()?;
            if t_arr.len() != MAX_GOAL_TARGETS {
                return None;
            }
            let mut targets = [0.0f32; MAX_GOAL_TARGETS];
            for (slot, tv) in t_arr.iter().enumerate() {
                targets[slot] = tv.as_f32()?;
            }
            goals[idx] = ProgressionGoal::from_targets(targets);
        }
        SavedProgressionState {
            goals,
            completed,
            current_goal_index,
        }
    } else {
        SavedProgressionState::default()
    };

    let fac_arr = obj.get("facilities")?.as_array()?;
    let mut facilities = Vec::with_capacity(fac_arr.len());
    for fval in fac_arr {
        let fobj = fval.as_object()?;
        let up_obj = fobj.get("upgrades")?.as_object()?;
        let upgrades = FacilityUpgrades {
            production_level: up_obj.get("production_level")?.as_u32()?,
            storage_level: up_obj.get("storage_level")?.as_u32()?,
            transfer_level: up_obj.get("transfer_level")?.as_u32()?,
            bay_upgrades: up_obj.get("bay_upgrades")?.as_u32()?,
            payout_level: up_obj.get("payout_level")?.as_u32()?,
        };

        let bays_arr = fobj.get("bays")?.as_array()?;
        let mut bays = Vec::with_capacity(bays_arr.len());
        for bval in bays_arr {
            let bobj = bval.as_object()?;
            bays.push(SavedBayState {
                occupant: bobj.get("occupant")?.as_opt_usize()?,
                activity: parse_bay_activity(bobj.get("activity")?.as_str()?)?,
                progress: bobj.get("progress")?.as_f32()?,
            });
        }

        let in_arr = fobj.get("input_inventories")?.as_array()?;
        if in_arr.len() != 2 {
            return None;
        }
        let input_inventories = [in_arr[0].as_u32()?, in_arr[1].as_u32()?];
        let max_input_inventory = fobj.get("max_input_inventory")?.as_u32()?;
        let spawn_queue = if let Some(sq_val) = fobj.get("spawn_queue") {
            let sq_arr = sq_val.as_array()?;
            let mut out = Vec::with_capacity(sq_arr.len());
            for qval in sq_arr {
                let qobj = qval.as_object()?;
                out.push(QueuedTruckSpawn {
                    source_id: qobj.get("source_id")?.as_usize()?,
                    dest_id: qobj.get("dest_id")?.as_usize()?,
                    commodity: parse_commodity(qobj.get("commodity")?.as_str()?)?,
                    truck_type: match qobj.get("truck_type") {
                        Some(v) => TruckType::parse(v.as_str()?)?,
                        None => TruckType::DEFAULT,
                    },
                });
            }
            out
        } else {
            Vec::new()
        };
        let prefer_spawn_queue = match fobj.get("prefer_spawn_queue") {
            Some(v) => v.as_bool()?,
            None => true,
        };

        facilities.push(SavedFacilityState {
            inventory: fobj.get("inventory")?.as_u32()?,
            max_inventory: fobj.get("max_inventory")?.as_u32()?,
            input_inventories,
            max_input_inventory,
            production_rate: fobj.get("production_rate")?.as_f32()?,
            production_accum: fobj.get("production_accum")?.as_f32()?,
            transfer_rate: fobj.get("transfer_rate")?.as_f32()?,
            total_produced: fobj.get("total_produced")?.as_u64()?,
            total_delivered: fobj.get("total_delivered")?.as_u64()?,
            activity_pulse: fobj.get("activity_pulse")?.as_f32()?,
            upgrades,
            bays,
            spawn_queue,
            prefer_spawn_queue,
        });
    }

    let lic_arr = obj.get("licensed_trucks")?.as_array()?;
    if lic_arr.len() != TruckType::COUNT {
        return None;
    }
    let mut licensed_trucks = [false; TruckType::COUNT];
    for (dst, item) in licensed_trucks.iter_mut().zip(lic_arr.iter()) {
        *dst = item.as_bool()?;
    }

    let routes_arr = obj.get("routes_trucks_purchased")?.as_array()?;
    let mut routes_trucks_purchased = Vec::with_capacity(routes_arr.len());
    for item in routes_arr {
        routes_trucks_purchased.push(item.as_u32()?);
    }

    let route_types_arr = obj.get("routes_truck_types")?.as_array()?;
    let mut routes_truck_types = Vec::with_capacity(route_types_arr.len());
    for item in route_types_arr {
        routes_truck_types.push(TruckType::parse(item.as_str()?)?);
    }

    let route_paths = if let Some(rp_val) = obj.get("route_paths") {
        let rp_arr = rp_val.as_array()?;
        let mut out = Vec::with_capacity(rp_arr.len());
        for item in rp_arr {
            let robj = item.as_object()?;
            let mut to_dest_path = Vec::new();
            for rv in robj.get("to_dest_path")?.as_array()? {
                to_dest_path.push(rv.as_usize()?);
            }
            let mut to_source_path = Vec::new();
            for rv in robj.get("to_source_path")?.as_array()? {
                to_source_path.push(rv.as_usize()?);
            }
            let to_dest_custom = robj.get("to_dest_custom")?.as_bool()?;
            let to_source_custom = robj.get("to_source_custom")?.as_bool()?;
            out.push(SavedRoutePathState {
                to_dest_path,
                to_source_path,
                to_dest_custom,
                to_source_custom,
            });
        }
        out
    } else {
        Vec::new()
    };

    Some(SavedLogisticsState {
        credits,
        payouts,
        storage_capacities,
        production_speeds,
        base_loading_speed,
        base_unloading_speed,
        delivery_rates,
        progression,
        facilities,
        licensed_trucks,
        routes_trucks_purchased,
        routes_truck_types,
        route_paths,
    })
}

fn write_saved_sim(w: &mut json::Writer, sim: &SavedSimulationState) {
    w.begin_object();
    w.field_u64("tick_count", sim.tick_count);
    w.field_u64("total_trips_completed", sim.total_trips_completed);
    w.field_u64("rng_state", sim.rng_state);
    w.field_key("vehicles");
    w.begin_array();
    for v in &sim.vehicles {
        write_vehicle(w, v);
    }
    w.end_array();
    w.end_object();
}

fn read_saved_sim(val: &json::Value) -> Option<SavedSimulationState> {
    let obj = val.as_object()?;
    let tick_count = obj.get("tick_count")?.as_u64()?;
    let total_trips_completed = obj.get("total_trips_completed")?.as_u64()?;
    let rng_state = obj.get("rng_state")?.as_u64()?;
    let veh_arr = obj.get("vehicles")?.as_array()?;
    let mut vehicles = Vec::with_capacity(veh_arr.len());
    for vval in veh_arr {
        vehicles.push(read_vehicle(vval)?);
    }

    Some(SavedSimulationState {
        tick_count,
        total_trips_completed,
        rng_state,
        vehicles,
    })
}

fn write_route_pair(w: &mut json::Writer, pair: Option<(usize, usize)>) {
    match pair {
        Some((r, l)) => {
            w.begin_array();
            w.u64(r as u64);
            w.u64(l as u64);
            w.end_array();
        }
        None => w.null(),
    }
}

fn read_route_pair(val: &json::Value) -> Option<Option<(usize, usize)>> {
    match val {
        json::Value::Null => Some(None),
        other => {
            let arr = other.as_array()?;
            if arr.len() != 2 {
                return None;
            }
            Some(Some((arr[0].as_usize()?, arr[1].as_usize()?)))
        }
    }
}

fn write_vehicle(w: &mut json::Writer, v: &Vehicle) {
    w.begin_object();
    w.field_u64("id", v.id as u64);
    w.field_u64("road_id", v.road_id as u64);
    w.field_u64("lane_index", v.lane_index as u64);
    w.field_f32("distance_along_road", v.distance_along_road);
    w.field_f32("current_speed", v.current_speed);
    w.field_f32("length", v.length);
    w.field_f32("width", v.width);
    w.field_f32("target_speed", v.target_speed);
    w.field_key("color");
    w.begin_array();
    for c in v.color {
        w.f32(c);
    }
    w.end_array();
    w.field_f32("brake_intensity", v.brake_intensity);
    w.field_key("next_route");
    write_route_pair(w, v.next_route);
    w.field_key("prev_route");
    write_route_pair(w, v.prev_route);
    w.field_key("prev_facility_exit");
    write_route_pair(w, v.prev_facility_exit);
    w.field_key("facility_drive");
    write_facility_drive(w, v.facility_drive);
    w.field_f32("stop_wait_time", v.stop_wait_time);
    w.field_bool("intersection_cleared", v.intersection_cleared);
    w.field_opt_u64("claimed_node", v.claimed_node.map(|n| n as u64));
    w.field_u64("trips_completed", v.trips_completed as u64);

    w.field_key("role");
    w.begin_object();
    match v.role {
        VehicleRole::Ambient => {
            w.field_str("kind", "ambient");
        }
        VehicleRole::DeliveryTruck(t) => {
            w.field_str("kind", "truck");
            w.field_u64("source_id", t.source_id as u64);
            w.field_u64("dest_id", t.dest_id as u64);
            w.field_str("commodity", commodity_str(t.commodity));
            w.field_str("truck_type", t.truck_type.as_str());
            w.field_u64("cargo", t.cargo as u64);
            w.field_u64("max_load", t.max_load as u64);
            w.field_u64("round_trips_completed", t.round_trips_completed as u64);
            w.field_key("phase");
            w.begin_object();
            match t.phase {
                TruckPhase::HeadingToSource => {
                    w.field_str("kind", "heading_to_source");
                }
                TruckPhase::LoadingAtSource {
                    bay_index,
                    wait_timer,
                    transfer_accum,
                } => {
                    w.field_str("kind", "loading_at_source");
                    w.field_u64("bay_index", bay_index as u64);
                    w.field_f32("wait_timer", wait_timer);
                    w.field_f32("transfer_accum", transfer_accum);
                }
                TruckPhase::HeadingToDestination => {
                    w.field_str("kind", "heading_to_destination");
                }
                TruckPhase::UnloadingAtDestination {
                    bay_index,
                    wait_timer,
                    transfer_accum,
                    arrived_empty,
                } => {
                    w.field_str("kind", "unloading_at_destination");
                    w.field_u64("bay_index", bay_index as u64);
                    w.field_f32("wait_timer", wait_timer);
                    w.field_f32("transfer_accum", transfer_accum);
                    w.field_bool("arrived_empty", arrived_empty);
                }
                TruckPhase::WaitingToDispatch {
                    facility_id,
                    bay_index,
                    next_phase_to_dest,
                } => {
                    w.field_str("kind", "waiting_to_dispatch");
                    w.field_u64("facility_id", facility_id as u64);
                    w.field_u64("bay_index", bay_index as u64);
                    w.field_bool("next_phase_to_dest", next_phase_to_dest);
                }
            }
            w.end_object();
        }
    }
    w.end_object();
    w.end_object();
}

fn write_facility_drive(w: &mut json::Writer, drive: Option<FacilityDrive>) {
    match drive {
        None => w.null(),
        Some(FacilityDrive::Entering {
            facility_id,
            bay_index,
            dist,
            from_road,
            from_lane,
        }) => {
            w.begin_object();
            w.field_str("kind", "entering");
            w.field_u64("facility_id", facility_id as u64);
            w.field_opt_u64("bay_index", bay_index.map(|b| b as u64));
            w.field_f32("dist", dist);
            w.field_u64("from_road", from_road as u64);
            w.field_u64("from_lane", from_lane as u64);
            w.end_object();
        }
        Some(FacilityDrive::Exiting {
            facility_id,
            holding_bay_index,
            path_bay_index,
            dist,
            target_fid,
            out_route,
            stop_wait_time,
            intersection_cleared,
        }) => {
            w.begin_object();
            w.field_str("kind", "exiting");
            w.field_u64("facility_id", facility_id as u64);
            w.field_opt_u64("holding_bay_index", holding_bay_index.map(|b| b as u64));
            w.field_u64("path_bay_index", path_bay_index as u64);
            w.field_f32("dist", dist);
            w.field_u64("target_fid", target_fid as u64);
            w.field_key("out_route");
            write_route_pair(w, out_route);
            w.field_f32("stop_wait_time", stop_wait_time);
            w.field_bool("intersection_cleared", intersection_cleared);
            w.end_object();
        }
    }
}

fn read_facility_drive(val: &json::Value) -> Option<Option<FacilityDrive>> {
    match val {
        json::Value::Null => Some(None),
        other => {
            let obj = other.as_object()?;
            let drive = match obj.get("kind")?.as_str()? {
                "entering" => FacilityDrive::Entering {
                    facility_id: obj.get("facility_id")?.as_usize()?,
                    bay_index: obj.get("bay_index")?.as_opt_usize()?,
                    dist: obj.get("dist")?.as_f32()?,
                    from_road: obj.get("from_road")?.as_usize()?,
                    from_lane: obj.get("from_lane")?.as_usize()?,
                },
                "exiting" => FacilityDrive::Exiting {
                    facility_id: obj.get("facility_id")?.as_usize()?,
                    holding_bay_index: obj.get("holding_bay_index")?.as_opt_usize()?,
                    path_bay_index: obj.get("path_bay_index")?.as_usize()?,
                    dist: obj.get("dist")?.as_f32()?,
                    target_fid: obj.get("target_fid")?.as_usize()?,
                    out_route: read_route_pair(obj.get("out_route")?)?,
                    stop_wait_time: obj.get("stop_wait_time")?.as_f32()?,
                    intersection_cleared: obj.get("intersection_cleared")?.as_bool()?,
                },
                _ => return None,
            };
            Some(Some(drive))
        }
    }
}

fn read_vehicle(val: &json::Value) -> Option<Vehicle> {
    let obj = val.as_object()?;
    let color_arr = obj.get("color")?.as_array()?;
    if color_arr.len() != 4 {
        return None;
    }
    let color = [
        color_arr[0].as_f32()?,
        color_arr[1].as_f32()?,
        color_arr[2].as_f32()?,
        color_arr[3].as_f32()?,
    ];

    let role_obj = obj.get("role")?.as_object()?;
    let role = match role_obj.get("kind")?.as_str()? {
        "ambient" => VehicleRole::Ambient,
        "truck" => {
            let phase_obj = role_obj.get("phase")?.as_object()?;
            let phase = match phase_obj.get("kind")?.as_str()? {
                "heading_to_source" => TruckPhase::HeadingToSource,
                "loading_at_source" => TruckPhase::LoadingAtSource {
                    bay_index: phase_obj.get("bay_index")?.as_usize()?,
                    wait_timer: phase_obj.get("wait_timer")?.as_f32()?,
                    transfer_accum: phase_obj.get("transfer_accum")?.as_f32()?,
                },
                "heading_to_destination" => TruckPhase::HeadingToDestination,
                "unloading_at_destination" => TruckPhase::UnloadingAtDestination {
                    bay_index: phase_obj.get("bay_index")?.as_usize()?,
                    wait_timer: phase_obj.get("wait_timer")?.as_f32()?,
                    transfer_accum: phase_obj.get("transfer_accum")?.as_f32()?,
                    arrived_empty: phase_obj.get("arrived_empty")?.as_bool()?,
                },
                "waiting_to_dispatch" => TruckPhase::WaitingToDispatch {
                    facility_id: phase_obj.get("facility_id")?.as_usize()?,
                    bay_index: phase_obj.get("bay_index")?.as_usize()?,
                    next_phase_to_dest: phase_obj.get("next_phase_to_dest")?.as_bool()?,
                },
                _ => return None,
            };

            VehicleRole::DeliveryTruck(TruckState {
                source_id: role_obj.get("source_id")?.as_usize()?,
                dest_id: role_obj.get("dest_id")?.as_usize()?,
                commodity: parse_commodity(role_obj.get("commodity")?.as_str()?)?,
                truck_type: TruckType::parse(role_obj.get("truck_type")?.as_str()?)?,
                cargo: role_obj.get("cargo")?.as_u32()?,
                max_load: role_obj.get("max_load")?.as_u32()?,
                phase,
                round_trips_completed: role_obj.get("round_trips_completed")?.as_u32()?,
            })
        }
        _ => return None,
    };

    Some(Vehicle {
        id: obj.get("id")?.as_usize()?,
        road_id: obj.get("road_id")?.as_usize()?,
        lane_index: obj.get("lane_index")?.as_usize()?,
        distance_along_road: obj.get("distance_along_road")?.as_f32()?,
        current_speed: obj.get("current_speed")?.as_f32()?,
        length: obj.get("length")?.as_f32()?,
        width: obj.get("width")?.as_f32()?,
        target_speed: obj.get("target_speed")?.as_f32()?,
        color,
        brake_intensity: obj.get("brake_intensity")?.as_f32()?,
        next_route: read_route_pair(obj.get("next_route")?)?,
        prev_route: read_route_pair(obj.get("prev_route")?)?,
        prev_facility_exit: read_route_pair(obj.get("prev_facility_exit")?)?,
        facility_drive: read_facility_drive(obj.get("facility_drive")?)?,
        stop_wait_time: obj.get("stop_wait_time")?.as_f32()?,
        intersection_cleared: obj.get("intersection_cleared")?.as_bool()?,
        claimed_node: obj.get("claimed_node")?.as_opt_usize()?,
        trips_completed: obj.get("trips_completed")?.as_u32()?,
        role,
    })
}

/// Minimal zero-dependency JSON writer and recursive-descent parser.
/// Numbers are stored verbatim as raw strings so `u64` values do not lose precision.
mod json {
    use super::*;

    pub struct Writer {
        buf: String,
        container_has_item: Vec<bool>,
        expecting_value: bool,
    }

    impl Writer {
        pub fn with_capacity(cap: usize) -> Self {
            Self {
                buf: String::with_capacity(cap),
                container_has_item: Vec::new(),
                expecting_value: false,
            }
        }

        pub fn finish(self) -> String {
            self.buf
        }

        fn prep_value(&mut self) {
            if self.expecting_value {
                self.expecting_value = false;
                return;
            }
            if let Some(has_item) = self.container_has_item.last_mut() {
                if *has_item {
                    self.buf.push(',');
                } else {
                    *has_item = true;
                }
            }
        }

        pub fn begin_object(&mut self) {
            self.prep_value();
            self.buf.push('{');
            self.container_has_item.push(false);
        }

        pub fn end_object(&mut self) {
            self.expecting_value = false;
            self.container_has_item.pop();
            self.buf.push('}');
        }

        pub fn begin_array(&mut self) {
            self.prep_value();
            self.buf.push('[');
            self.container_has_item.push(false);
        }

        pub fn end_array(&mut self) {
            self.expecting_value = false;
            self.container_has_item.pop();
            self.buf.push(']');
        }

        pub fn field_key(&mut self, key: &str) {
            if let Some(has_item) = self.container_has_item.last_mut() {
                if *has_item {
                    self.buf.push(',');
                } else {
                    *has_item = true;
                }
            }
            write_escaped_str(&mut self.buf, key);
            self.buf.push(':');
            self.expecting_value = true;
        }

        pub fn null(&mut self) {
            self.prep_value();
            self.buf.push_str("null");
        }

        pub fn bool(&mut self, v: bool) {
            self.prep_value();
            self.buf.push_str(if v { "true" } else { "false" });
        }

        pub fn u64(&mut self, v: u64) {
            self.prep_value();
            let _ = write!(&mut self.buf, "{v}");
        }

        pub fn f32(&mut self, v: f32) {
            self.prep_value();
            let safe = if v.is_finite() { v } else { 0.0 };
            let _ = write!(&mut self.buf, "{safe}");
        }

        pub fn f64(&mut self, v: f64) {
            self.prep_value();
            let safe = if v.is_finite() { v } else { 0.0 };
            let _ = write!(&mut self.buf, "{safe}");
        }

        pub fn str(&mut self, s: &str) {
            self.prep_value();
            write_escaped_str(&mut self.buf, s);
        }

        pub fn field_u64(&mut self, key: &str, v: u64) {
            self.field_key(key);
            self.u64(v);
        }

        pub fn field_f32(&mut self, key: &str, v: f32) {
            self.field_key(key);
            self.f32(v);
        }

        pub fn field_f64(&mut self, key: &str, v: f64) {
            self.field_key(key);
            self.f64(v);
        }

        pub fn field_bool(&mut self, key: &str, v: bool) {
            self.field_key(key);
            self.bool(v);
        }

        pub fn field_str(&mut self, key: &str, v: &str) {
            self.field_key(key);
            self.str(v);
        }

        pub fn field_opt_u64(&mut self, key: &str, v: Option<u64>) {
            self.field_key(key);
            match v {
                Some(n) => self.u64(n),
                None => self.null(),
            }
        }

        pub fn field_opt_str(&mut self, key: &str, v: Option<&str>) {
            self.field_key(key);
            match v {
                Some(s) => self.str(s),
                None => self.null(),
            }
        }
    }

    fn write_escaped_str(out: &mut String, s: &str) {
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\x08' => out.push_str("\\b"),
                '\x0c' => out.push_str("\\f"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    #[derive(Debug, Clone)]
    pub enum Value {
        Null,
        Bool(bool),
        Number(String),
        Str(String),
        Array(Vec<Value>),
        Object(Object),
    }

    #[derive(Debug, Clone)]
    pub struct Object {
        fields: Vec<(String, Value)>,
    }

    impl Object {
        pub fn get(&self, key: &str) -> Option<&Value> {
            self.fields.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        }
    }

    impl Value {
        pub fn as_object(&self) -> Option<&Object> {
            match self {
                Value::Object(o) => Some(o),
                _ => None,
            }
        }

        pub fn as_array(&self) -> Option<&[Value]> {
            match self {
                Value::Array(a) => Some(a),
                _ => None,
            }
        }

        pub fn as_str(&self) -> Option<&str> {
            match self {
                Value::Str(s) => Some(s.as_str()),
                _ => None,
            }
        }

        pub fn as_opt_str(&self) -> Option<Option<&str>> {
            match self {
                Value::Null => Some(None),
                Value::Str(s) => Some(Some(s.as_str())),
                _ => None,
            }
        }

        pub fn as_bool(&self) -> Option<bool> {
            match self {
                Value::Bool(b) => Some(*b),
                _ => None,
            }
        }

        pub fn as_u64(&self) -> Option<u64> {
            match self {
                Value::Number(n) => n.parse::<u64>().ok(),
                _ => None,
            }
        }

        pub fn as_opt_usize(&self) -> Option<Option<usize>> {
            match self {
                Value::Null => Some(None),
                Value::Number(n) => n.parse::<usize>().ok().map(Some),
                _ => None,
            }
        }

        pub fn as_u32(&self) -> Option<u32> {
            match self {
                Value::Number(n) => n.parse::<u32>().ok(),
                _ => None,
            }
        }

        pub fn as_usize(&self) -> Option<usize> {
            match self {
                Value::Number(n) => n.parse::<usize>().ok(),
                _ => None,
            }
        }

        pub fn as_f32(&self) -> Option<f32> {
            match self {
                Value::Number(n) => n.parse::<f32>().ok().filter(|v| v.is_finite()),
                _ => None,
            }
        }

        pub fn as_f64(&self) -> Option<f64> {
            match self {
                Value::Number(n) => n.parse::<f64>().ok().filter(|v| v.is_finite()),
                _ => None,
            }
        }
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
        depth: usize,
    }

    impl<'a> Parser<'a> {
        fn new(src: &'a str) -> Self {
            Self {
                bytes: src.as_bytes(),
                pos: 0,
                depth: 0,
            }
        }

        fn skip_ws(&mut self) {
            while let Some(&b) = self.bytes.get(self.pos) {
                if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.bytes.get(self.pos).copied()
        }

        fn parse_value(&mut self) -> Option<Value> {
            if self.depth > 64 {
                return None;
            }
            match self.peek()? {
                b'{' => self.parse_object(),
                b'[' => self.parse_array(),
                b'"' => self.parse_string().map(Value::Str),
                b't' => self.expect_bytes(b"true").map(|()| Value::Bool(true)),
                b'f' => self.expect_bytes(b"false").map(|()| Value::Bool(false)),
                b'n' => self.expect_bytes(b"null").map(|()| Value::Null),
                b'-' | b'0'..=b'9' => self.parse_number().map(Value::Number),
                _ => None,
            }
        }

        fn expect_bytes(&mut self, expected: &[u8]) -> Option<()> {
            if self.bytes.get(self.pos..self.pos + expected.len())? == expected {
                self.pos += expected.len();
                Some(())
            } else {
                None
            }
        }

        fn parse_object(&mut self) -> Option<Value> {
            self.pos += 1;
            self.depth += 1;
            let mut fields = Vec::new();
            if self.peek()? == b'}' {
                self.pos += 1;
                self.depth -= 1;
                return Some(Value::Object(Object { fields }));
            }
            loop {
                if self.peek()? != b'"' {
                    return None;
                }
                let key = self.parse_string()?;
                if self.peek()? != b':' {
                    return None;
                }
                self.pos += 1;
                let value = self.parse_value()?;
                fields.push((key, value));
                match self.peek()? {
                    b',' => self.pos += 1,
                    b'}' => {
                        self.pos += 1;
                        self.depth -= 1;
                        return Some(Value::Object(Object { fields }));
                    }
                    _ => return None,
                }
            }
        }

        fn parse_array(&mut self) -> Option<Value> {
            self.pos += 1;
            self.depth += 1;
            let mut items = Vec::new();
            if self.peek()? == b']' {
                self.pos += 1;
                self.depth -= 1;
                return Some(Value::Array(items));
            }
            loop {
                items.push(self.parse_value()?);
                match self.peek()? {
                    b',' => self.pos += 1,
                    b']' => {
                        self.pos += 1;
                        self.depth -= 1;
                        return Some(Value::Array(items));
                    }
                    _ => return None,
                }
            }
        }

        fn parse_string(&mut self) -> Option<String> {
            self.pos += 1;
            let mut out = String::new();
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if b == b'"' {
                    self.pos += 1;
                    return Some(out);
                }
                if b == b'\\' {
                    self.pos += 1;
                    let esc = *self.bytes.get(self.pos)?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code1 = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code1) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return None;
                                }
                                self.pos += 2;
                                let code2 = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&code2) {
                                    return None;
                                }
                                let combined = 0x10000
                                    + (((code1 as u32 - 0xD800) << 10) | (code2 as u32 - 0xDC00));
                                out.push(char::from_u32(combined)?);
                            } else {
                                out.push(char::from_u32(code1 as u32)?);
                            }
                        }
                        _ => return None,
                    }
                } else if b < 0x20 {
                    return None;
                } else {
                    let s = std::str::from_utf8(&self.bytes[self.pos..]).ok()?;
                    let ch = s.chars().next()?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
            None
        }

        fn parse_hex4(&mut self) -> Option<u16> {
            let slice = self.bytes.get(self.pos..self.pos + 4)?;
            let s = std::str::from_utf8(slice).ok()?;
            let val = u16::from_str_radix(s, 16).ok()?;
            self.pos += 4;
            Some(val)
        }

        fn parse_number(&mut self) -> Option<String> {
            let start = self.pos;
            if self.bytes.get(self.pos) == Some(&b'-') {
                self.pos += 1;
            }
            let first = *self.bytes.get(self.pos)?;
            match first {
                b'0' => {
                    self.pos += 1;
                }
                b'1'..=b'9' => {
                    while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                _ => return None,
            }
            if self.bytes.get(self.pos) == Some(&b'.') {
                self.pos += 1;
                if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    return None;
                }
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
                self.pos += 1;
                if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    return None;
                }
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            std::str::from_utf8(&self.bytes[start..self.pos])
                .ok()
                .map(str::to_owned)
        }
    }

    pub fn parse(src: &str) -> Option<Value> {
        let mut parser = Parser::new(src);
        let value = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return None;
        }
        Some(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logistics::NodeUpgradeKind;
    use crate::road_graph::TrafficRule;
    use crate::storage::MemoryStorage;
    use macroquad::prelude::KeyCode;

    #[test]
    fn game_save_round_trips_exact_simulation_state_and_rng() {
        let seed_text = "harbor-\"7\"\\test";
        let num_seed = hash_seed(seed_text);
        let mut graph = RoadGraph::new_organic(num_seed, 1);
        let mut logistics = LogisticsWorld::new_city(&graph);
        let mut sim = TrafficSimulation::new(num_seed ^ 0x5452_4146_4649_4331);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 2, 0);

        // Advance simulation, purchase upgrades + another truck, and cycle a node rule.
        for _ in 0..300 {
            sim.update(&mut graph, &mut logistics, 1.0 / 60.0);
        }
        logistics.credits = 2000;
        let src_id = logistics.source_id;
        let dst_id = logistics.dest_id;
        assert!(logistics.buy_upgrade(src_id, NodeUpgradeKind::AddBay, &mut graph));
        assert!(logistics.buy_upgrade(src_id, NodeUpgradeKind::StorageCapacity, &mut graph));
        assert!(logistics.buy_upgrade(dst_id, NodeUpgradeKind::SalePayout, &mut graph));
        for kind in logistics.active_destination_commodities() {
            if let Some(dst) = logistics.destination_for(kind) {
                if dst.id != dst_id {
                    assert!(logistics.buy_upgrade(dst.id, NodeUpgradeKind::SalePayout, &mut graph));
                }
            }
        }
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut logistics, 0));
        graph.cycle_intersection_rule(0);
        logistics.progression.completed[0] = true;
        logistics.progression.current_goal_index = 1;
        logistics.progression.goals[1] = ProgressionGoal::from_targets([7.5, 2.0, 0.0, 0.0]);
        for _ in 0..90 {
            sim.update(&mut graph, &mut logistics, 1.0 / 60.0);
        }

        let save = GameSave::capture(
            seed_text,
            1234.5,
            Vec2::new(14.5, -22.25),
            2.4,
            true,
            2.0,
            &[(src_id, 1.65)],
            &graph,
            &logistics,
            &sim,
        );

        let store = MemoryStorage::new();
        assert!(save_game_to(&store, &save));

        let summary = load_save_summary_from(&store, 1).expect("valid summary");
        assert_eq!(summary.seed, seed_text);
        assert_eq!(summary.credits, logistics.credits);
        assert_eq!(summary.truck_count, 3);

        let loaded = load_valid_save_from(&store, 1).expect("valid save");
        let mut restored = loaded.restore_world(1).expect("restore world");
        assert_eq!(restored.active_seed, seed_text);
        assert_eq!(restored.camera_target, Vec2::new(14.5, -22.25));
        assert!((restored.camera_ppm - 2.4).abs() < 1e-6);
        assert!(restored.user_paused);
        assert!((restored.time_scale - 2.0).abs() < 1e-6);
        assert_eq!(restored.paused_farm_rates, vec![(src_id, 1.65)]);
        assert_eq!(restored.logistics.credits, logistics.credits);
        assert_eq!(restored.logistics.payouts, logistics.payouts);
        assert_eq!(restored.logistics.source().bays.len(), 2);
        assert_eq!(
            restored.logistics.source().max_inventory,
            logistics.source().max_inventory
        );
        assert_eq!(restored.logistics.progression.current_goal_index, 1);
        assert!(restored.logistics.progression.completed[0]);
        assert_eq!(
            restored.logistics.progression.goals[1],
            ProgressionGoal::from_targets([7.5, 2.0, 0.0, 0.0])
        );
        assert_eq!(restored.sim.vehicles.len(), sim.vehicles.len());
        assert_eq!(restored.sim.rng_state(), sim.rng_state());
        assert_eq!(restored.graph.nodes[0].rule.label(), graph.nodes[0].rule.label());

        // Stepping both the original and restored worlds produces identical results.
        for _ in 0..240 {
            sim.update(&mut graph, &mut logistics, 1.0 / 60.0);
            restored
                .sim
                .update(&mut restored.graph, &mut restored.logistics, 1.0 / 60.0);
        }
        assert_eq!(restored.sim.tick_count, sim.tick_count);
        assert_eq!(restored.sim.rng_state(), sim.rng_state());
        assert_eq!(restored.logistics.credits, logistics.credits);
        assert_eq!(
            restored.logistics.destination().total_delivered,
            logistics.destination().total_delivered
        );
        for kind in logistics.active_destination_commodities() {
            assert_eq!(
                restored
                    .logistics
                    .destination_for(kind)
                    .map(|d| d.total_delivered),
                logistics.destination_for(kind).map(|d| d.total_delivered)
            );
        }
        for (a, b) in sim.vehicles.iter().zip(restored.sim.vehicles.iter()) {
            assert_eq!(a.road_id, b.road_id);
            assert_eq!(a.distance_along_road.to_bits(), b.distance_along_road.to_bits());
            assert_eq!(a.current_speed.to_bits(), b.current_speed.to_bits());
        }
    }

    #[test]
    fn multi_tier_processor_and_combiner_save_round_trips_exact_state() {
        // Pick a deterministic string seed with a Processor in its WorldTreePlan for full save/load verification.
        let mut candidate_seed = "maple-4".to_owned();
        for idx in 0..64u32 {
            let s = format!("tree-chain-{idx}");
            let g = RoadGraph::new_organic(hash_seed(&s), 1);
            let l = LogisticsWorld::new_city(&g);
            if l.world_plan.expansions.iter().any(|st| st.new_processor.is_some()) {
                candidate_seed = s;
                break;
            }
        }
        let mut g2 = RoadGraph::new_organic(hash_seed(&candidate_seed), 1);
        let mut l2 = LogisticsWorld::new_city(&g2);
        let mut sim2 = TrafficSimulation::new(999);
        sim2.spawn_mixed_fleet(&g2, &mut l2, 2, 0);
        for _ in 0..3 {
            assert!(l2.expand_for_region(&mut g2));
        }
        l2.credits = 5000;
        for r_idx in 0..l2.routes.len() {
            assert!(sim2.purchase_and_spawn_route_truck(&g2, &mut l2, r_idx));
        }
        let proc_idx = l2
            .facilities
            .iter()
            .position(|f| f.kind == crate::logistics::FacilityKind::Processor)
            .expect("seed plan should include at least one Processor");
        l2.facilities[proc_idx].input_inventories[0] = 3;
        l2.facilities[proc_idx].max_input_inventory = 16;
        l2.facilities[proc_idx].inventory = 2;
        for _ in 0..180 {
            sim2.update(&mut g2, &mut l2, 1.0 / 60.0);
        }

        let snap = GameSave::capture(
            &candidate_seed,
            42.0,
            Vec2::ZERO,
            1.5,
            false,
            1.0,
            &[],
            &g2,
            &l2,
            &sim2,
        );
        let store = MemoryStorage::new();
        assert!(save_game_to(&store, &snap));
        let loaded = load_valid_save_from(&store, 1).expect("multi-tier save should validate");
        let mut restored = loaded.restore_world(1).expect("multi-tier world should restore");
        assert_eq!(restored.logistics.facilities.len(), l2.facilities.len());
        assert_eq!(
            restored.logistics.facilities[proc_idx].input_inventories,
            l2.facilities[proc_idx].input_inventories
        );
        assert_eq!(
            restored.logistics.facilities[proc_idx].max_input_inventory,
            l2.facilities[proc_idx].max_input_inventory
        );
        assert_eq!(
            restored.logistics.facilities[proc_idx].inventory,
            l2.facilities[proc_idx].inventory
        );

        for _ in 0..180 {
            sim2.update(&mut g2, &mut l2, 1.0 / 60.0);
            restored
                .sim
                .update(&mut restored.graph, &mut restored.logistics, 1.0 / 60.0);
        }
        assert_eq!(restored.logistics.credits, l2.credits);
        assert_eq!(restored.sim.rng_state(), sim2.rng_state());
    }

    #[test]
    fn expanded_city_with_roundabouts_round_trips_deterministically_through_save() {
        let seed_text = "tokyo-99";
        let num_seed = hash_seed(seed_text);
        let mut graph = RoadGraph::new_organic(num_seed, 1);
        let mut logistics = LogisticsWorld::new_city(&graph);
        let mut sim = TrafficSimulation::new(num_seed ^ 0x5452_4146_4649_4331);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 2, 0);

        // Turn a starting node into a Roundabout before expanding, then expand and buy a truck on the new route.
        for _ in 0..3 {
            graph.cycle_intersection_rule(0);
        }
        assert!(logistics.expand_for_region(&mut graph));
        assert_eq!(logistics.expansion_count, 1);
        let lv2_facs = logistics.facilities.len();
        let lv2_routes = logistics.routes.len();
        assert!(lv2_facs >= 4);
        assert!(lv2_routes >= 3);
        logistics.credits = 500;
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut logistics, 2));

        for _ in 0..180 {
            sim.update(&mut graph, &mut logistics, 1.0 / 60.0);
        }

        let save = GameSave::capture(
            seed_text,
            42.0,
            Vec2::new(5.0, -5.0),
            1.8,
            false,
            1.0,
            &[],
            &graph,
            &logistics,
            &sim,
        );
        let store = MemoryStorage::new();
        assert!(save_game_to(&store, &save));
        let loaded = load_valid_save_from(&store, 1).expect("expanded save valid");
        assert_eq!(loaded.expansion_count, 1);

        let mut restored = loaded.restore_world(1).expect("expanded world restores");
        assert_eq!(restored.graph.nodes.len(), graph.nodes.len());
        assert_eq!(restored.logistics.facilities.len(), lv2_facs);
        assert_eq!(restored.logistics.routes.len(), lv2_routes);
        assert_eq!(restored.logistics.world_level(), 2);
        assert_eq!(restored.sim.vehicles.len(), sim.vehicles.len());

        for _ in 0..240 {
            sim.update(&mut graph, &mut logistics, 1.0 / 60.0);
            restored
                .sim
                .update(&mut restored.graph, &mut restored.logistics, 1.0 / 60.0);
        }
        assert_eq!(restored.sim.rng_state(), sim.rng_state());
        assert_eq!(restored.logistics.credits, logistics.credits);
        for (a, b) in sim.vehicles.iter().zip(restored.sim.vehicles.iter()) {
            assert_eq!(a.road_id, b.road_id);
            assert_eq!(a.distance_along_road.to_bits(), b.distance_along_road.to_bits());
        }

        // Advance through expansions 2 and 3 (Level 4) and round-trip again.
        assert!(logistics.expand_for_region(&mut graph));
        assert!(logistics.expand_for_region(&mut graph));
        assert_eq!(logistics.expansion_count, 3);
        assert_eq!(logistics.world_level(), 4);
        let lv4_facs = logistics.facilities.len();
        let lv4_routes = logistics.routes.len();
        assert!(lv4_facs > lv2_facs);
        assert!(lv4_routes > lv2_routes);
        logistics.credits = 5000;
        for rid in lv2_routes..lv4_routes {
            assert!(sim.purchase_and_spawn_route_truck(&graph, &mut logistics, rid));
        }
        for _ in 0..120 {
            sim.update(&mut graph, &mut logistics, 1.0 / 60.0);
        }

        let lv4_save = GameSave::capture(
            seed_text,
            99.0,
            Vec2::new(8.0, -3.0),
            1.6,
            false,
            1.0,
            &[],
            &graph,
            &logistics,
            &sim,
        );
        assert!(save_game_to(&store, &lv4_save));
        let loaded4 = load_valid_save_from(&store, 1).expect("lv4 save valid");
        let mut restored4 = loaded4.restore_world(1).expect("lv4 world restores");
        assert_eq!(restored4.logistics.expansion_count, 3);
        assert_eq!(restored4.logistics.facilities.len(), lv4_facs);
        assert_eq!(restored4.logistics.routes.len(), lv4_routes);
        assert_eq!(restored4.sim.vehicles.len(), sim.vehicles.len());
        for _ in 0..120 {
            sim.update(&mut graph, &mut logistics, 1.0 / 60.0);
            restored4
                .sim
                .update(&mut restored4.graph, &mut restored4.logistics, 1.0 / 60.0);
        }
        assert_eq!(restored4.sim.rng_state(), sim.rng_state());
        assert_eq!(restored4.logistics.credits, logistics.credits);
    }

    #[test]
    fn new_game_overwrites_old_or_invalid_save_cleanly() {
        let store = MemoryStorage::new();
        // Seed storage with corrupt / incompatible save data.
        store.set(GAME_SAVE_KEY, "{\"version\":999,\"bad\":true}");
        assert!(load_valid_save_from(&store, 1).is_none());
        assert!(load_save_summary_from(&store, 1).is_none());

        store.set(GAME_SAVE_KEY, "{not-valid-json");
        assert!(load_valid_save_from(&store, 1).is_none());

        // Starting a new game overwrites the incompatible save cleanly.
        let graph = RoadGraph::new_organic(hash_seed("cedar-42"), 1);
        let mut logistics = LogisticsWorld::new_city(&graph);
        let mut sim = TrafficSimulation::new(123);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 2, 0);
        let fresh = GameSave::capture(
            "cedar-42",
            10.0,
            Vec2::ZERO,
            1.5,
            false,
            1.0,
            &[],
            &graph,
            &logistics,
            &sim,
        );
        assert!(save_game_to(&store, &fresh));
        let summary = load_save_summary_from(&store, 1).expect("fresh save valid");
        assert_eq!(summary.seed, "cedar-42");
    }

    #[test]
    fn restore_rejects_out_of_bounds_vehicle_and_mismatched_node_count() {
        let graph = RoadGraph::new_organic(hash_seed("harbor-7"), 1);
        let mut logistics = LogisticsWorld::new_city(&graph);
        let mut sim = TrafficSimulation::new(99);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 2, 0);

        let mut save = GameSave::capture(
            "harbor-7",
            0.0,
            Vec2::ZERO,
            1.0,
            false,
            1.0,
            &[],
            &graph,
            &logistics,
            &sim,
        );
        save.sim.vehicles[0].road_id = 9999;
        assert!(save.restore_world(1).is_none());

        save.sim.vehicles[0].road_id = 0;
        save.nodes.pop();
        assert!(save.restore_world(1).is_none());

        // Roundabout radius is preserved/synced on restore.
        let mut save_ok = GameSave::capture(
            "harbor-7",
            0.0,
            Vec2::ZERO,
            1.0,
            false,
            1.0,
            &[],
            &graph,
            &logistics,
            &sim,
        );
        save_ok.nodes[0].rule = TrafficRule::Roundabout { inner_radius: 4.5 };
        let restored = save_ok.restore_world(1).unwrap();
        assert!(matches!(
            restored.graph.nodes[0].rule,
            TrafficRule::Roundabout { .. }
        ));
        assert!(restored.graph.nodes[0].radius > restored.graph.nodes[0].base_radius);
    }

    #[test]
    fn settings_round_trip_and_reject_invalid_versions() {
        let store = MemoryStorage::new();
        let mut settings = GameSettings::default();
        settings.set_scroll_sensitivity(2.15);
        settings.set_cheat_money_key(KeyCode::G);
        settings.set_storage_capacity(0, 10);
        settings.set_storage_capacity(3, 48);
        settings.set_production_speed(0, 0.75);
        settings.set_production_speed(3, 4.50);
        settings.set_base_loading_speed(2.40);
        settings.set_base_unloading_speed(3.15);
        settings.set_truck_speed(22.5);
        settings.set_goal_target(0, 0, 5.0);
        settings.set_goal_target(1, 1, 2.5);
        settings.set_goal_target(2, 2, 1.5);
        settings.set_goal_target(3, 0, 20.0);

        assert!(save_settings_to(&store, &settings));
        let loaded = load_settings_from(&store).expect("settings loaded");
        assert!((loaded.scroll_sensitivity - 2.15).abs() < 1e-5);
        assert_eq!(loaded.cheat_money_key, KeyCode::G);
        assert_eq!(loaded.storage_capacities, [10, 8, 12, 48]);
        assert!((loaded.production_speeds[0] - 0.75).abs() < 1e-5);
        assert!((loaded.production_speeds[1] - 1.65).abs() < 1e-5);
        assert!((loaded.production_speeds[2] - 2.15).abs() < 1e-5);
        assert!((loaded.production_speeds[3] - 4.50).abs() < 1e-5);
        assert!((loaded.base_loading_speed - 2.40).abs() < 1e-5);
        assert!((loaded.base_unloading_speed - 3.15).abs() < 1e-5);
        assert!((loaded.truck_speed - 22.5).abs() < 1e-5);
        assert!((loaded.goals[0].targets_per_minute[0] - 5.0).abs() < 1e-5);
        assert!((loaded.goals[1].targets_per_minute[1] - 2.5).abs() < 1e-5);
        assert!((loaded.goals[2].targets_per_minute[2] - 1.5).abs() < 1e-5);
        assert!((loaded.goals[3].targets_per_minute[0] - 20.0).abs() < 1e-5);

        // Minimal v2 settings without `production_speeds`, `truck_speed`, or `goals` fall back cleanly to defaults.
        store.set(
            SETTINGS_SAVE_KEY,
            "{\"version\":2,\"scroll_sensitivity\":1.5,\"cheat_money_key\":\"M\",\"storage_capacities\":[4,8,12,16],\"base_loading_speed\":1.1,\"base_unloading_speed\":1.25}",
        );
        let minimal = load_settings_from(&store).expect("minimal v2 settings loaded");
        assert_eq!(minimal.production_speeds, DEFAULT_PRODUCTION_SPEEDS);
        assert!((minimal.truck_speed - crate::vehicle::DEFAULT_TRUCK_SPEED).abs() < 1e-5);
        assert_eq!(minimal.goals, DEFAULT_PROGRESSION_GOALS);

        // Incompatible older or future versions are rejected cleanly.
        store.set(
            SETTINGS_SAVE_KEY,
            "{\"version\":1,\"scroll_sensitivity\":1.5,\"cheat_money_key\":\"M\",\"storage_capacities\":[4,8,12,16],\"base_loading_speed\":1.1,\"base_unloading_speed\":1.25}",
        );
        assert!(load_settings_from(&store).is_none());

        store.set(SETTINGS_SAVE_KEY, "{\"version\":99}");
        assert!(load_settings_from(&store).is_none());
    }

    #[test]
    fn custom_route_paths_round_trip_and_invalid_path_rejected() {
        let store = MemoryStorage::new();
        let seed_text = "maple-route-save-7";
        let graph = RoadGraph::new_organic(hash_seed(seed_text), 1);
        let mut logistics = LogisticsWorld::new_city(&graph);
        let mut sim = TrafficSimulation::new(321);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 2, 0);

        let route = &logistics.routes[0];
        let src_node = logistics.facilities[route.source_id].host_node;
        let dst_node = logistics.facilities[route.dest_id].host_node;
        let orig_fwd = route.to_dest_path.clone();
        let orig_rev = route.to_source_path.clone();

        // Pick any valid alternative simple path for ToDestination if available.
        let mut alt_fwd: Option<Vec<RoadId>> = None;
        for &first_rid in &graph.nodes[src_node].outgoing_roads {
            if Some(&first_rid) == orig_fwd.first() {
                continue;
            }
            let next_node = graph.edges[first_rid].end_node;
            if let Some(tail) = graph.shortest_path_by_distance(next_node, dst_node) {
                let mut candidate = vec![first_rid];
                for rid in tail {
                    if !candidate.contains(&rid) {
                        candidate.push(rid);
                    }
                }
                if graph.is_simple_path(src_node, dst_node, &candidate) && candidate != orig_fwd {
                    alt_fwd = Some(candidate);
                    break;
                }
            }
        }
        let alt_fwd = alt_fwd.expect("organic graph should offer alternative path from Source");
        assert!(logistics.set_route_path(
            &graph,
            0,
            crate::logistics::RouteDirection::ToDestination,
            alt_fwd.clone(),
        ));

        let save = GameSave::capture(
            seed_text,
            5.0,
            Vec2::ZERO,
            1.2,
            false,
            1.0,
            &[],
            &graph,
            &logistics,
            &sim,
        );
        assert!(save_game_to(&store, &save));

        let loaded = load_valid_save_from(&store, 1).expect("save with custom paths should parse");
        let restored = loaded
            .restore_world(1)
            .expect("save with custom paths should restore");
        assert_eq!(restored.logistics.routes[0].to_dest_path, alt_fwd);
        assert!(restored.logistics.routes[0].to_dest_custom);
        assert_eq!(restored.logistics.routes[0].to_source_path, orig_rev);
        assert!(!restored.logistics.routes[0].to_source_custom);

        let mut corrupt = loaded.clone();
        corrupt.logistics.route_paths[0].to_dest_path = vec![graph.edges.len() + 5];
        assert!(corrupt.restore_world(1).is_none());

        let mut legacy = loaded;
        legacy.logistics.route_paths.clear();
        let legacy_restored = legacy
            .restore_world(1)
            .expect("legacy save without route_paths should restore defaults");
        assert_eq!(legacy_restored.logistics.routes[0].to_dest_path, orig_fwd);
        assert!(!legacy_restored.logistics.routes[0].to_dest_custom);
    }

    #[test]
    fn yield_rule_round_trips_and_rejects_invalid_node_or_arm() {
        let mut graph = RoadGraph::new_organic(hash_seed("harbor-7"), 1);
        let logistics = LogisticsWorld::new_city(&graph);
        let sim = TrafficSimulation::new(11);

        let three_way = graph
            .nodes
            .iter()
            .position(|n| graph.is_three_way_intersection(n.id))
            .expect("Organic graph should contain a 3-way intersection");
        let four_way = graph
            .nodes
            .iter()
            .position(|n| n.connected_road_count() == 4)
            .expect("Organic graph should contain a 4-way intersection");
        let arm = graph.default_yield_arm(three_way).unwrap();
        assert!(graph.set_yield_rule(three_way, arm).is_some());
        let arm4 = graph.default_yield_arm(four_way).unwrap();
        let opp4 = graph
            .opposite_yield_arm(four_way, arm4)
            .expect("4-way intersection should have an opposite yield arm");
        assert!(graph.set_yield_rule(four_way, arm4).is_some());

        let save = GameSave::capture(
            "harbor-7",
            12.0,
            Vec2::ZERO,
            1.0,
            false,
            1.0,
            &[],
            &graph,
            &logistics,
            &sim,
        );
        let encoded = save.to_json();
        let decoded = GameSave::from_json(&encoded).expect("Yield save JSON should decode");
        let restored = decoded
            .restore_world(1)
            .expect("Valid 3-way and 4-way Yield save should restore");
        assert!(matches!(
            restored.graph.nodes[three_way].rule,
            TrafficRule::Yield { yield_arm, secondary_arm: None } if yield_arm == arm
        ));
        assert!(matches!(
            restored.graph.nodes[four_way].rule,
            TrafficRule::Yield { yield_arm, secondary_arm: Some(sec) } if yield_arm == arm4 && sec == opp4
        ));

        // 4-way Yield without matching opposite secondary_arm must be rejected.
        let mut missing_secondary = decoded.clone();
        missing_secondary.nodes[four_way].rule = TrafficRule::Yield {
            yield_arm: arm4,
            secondary_arm: None,
        };
        assert!(missing_secondary.restore_world(1).is_none());

        let ortho4 = graph
            .node_yield_arms(four_way)
            .into_iter()
            .find(|&a| a != arm4 && a != opp4)
            .expect("4-way should have orthogonal arm");
        let mut wrong_pair = decoded.clone();
        wrong_pair.nodes[four_way].rule = TrafficRule::Yield {
            yield_arm: arm4,
            secondary_arm: Some(ortho4),
        };
        assert!(wrong_pair.restore_world(1).is_none());

        let mut bad_arm = decoded;
        bad_arm.nodes[three_way].rule = TrafficRule::Yield {
            yield_arm: YieldArm::IncomingRoad(99999),
            secondary_arm: None,
        };
        assert!(bad_arm.restore_world(1).is_none());

        let broken_json = encoded.replace("\"yield_road\"", "\"ignored_field\"");
        if broken_json != encoded {
            assert!(GameSave::from_json(&broken_json).is_none());
        }
    }

    #[test]
    fn truck_licenses_route_types_and_upgraded_trucks_round_trip() {
        let graph = RoadGraph::new_organic(hash_seed("harbor-7"), 1);
        let mut logistics = LogisticsWorld::new_city(&graph);
        let mut sim = TrafficSimulation::new(17);
        sim.spawn_mixed_fleet(&graph, &mut logistics, 2, 0);

        logistics.credits = 600;
        assert!(logistics.license_truck(TruckType::Medium));
        assert!(sim.upgrade_all_route_trucks(&graph, &mut logistics, 0, TruckType::Medium));
        assert!(sim.purchase_and_spawn_route_truck_of_type(
            &graph,
            &mut logistics,
            0,
            TruckType::Medium,
        ));

        let save = GameSave::capture(
            "harbor-7",
            45.0,
            Vec2::ZERO,
            1.0,
            false,
            1.0,
            &[],
            &graph,
            &logistics,
            &sim,
        );
        assert_eq!(save.summary().truck_count, 3);
        let raw = save.to_json();
        let decoded = GameSave::from_json(&raw).expect("Save with upgraded trucks should decode");
        let restored = decoded
            .restore_world(1)
            .expect("Valid upgraded-truck save should restore");

        let route0_src = restored.logistics.routes[0].source_id;
        let route0_dst = restored.logistics.routes[0].dest_id;
        assert!(restored.logistics.is_truck_licensed(TruckType::Light));
        assert!(restored.logistics.is_truck_licensed(TruckType::Medium));
        assert!(!restored.logistics.is_truck_licensed(TruckType::Heavy));
        assert_eq!(restored.logistics.routes[0].truck_type, TruckType::Medium);
        assert!(restored
            .sim
            .route_trucks_uniform_of_type(route0_src, route0_dst, TruckType::Medium));
        assert_eq!(restored.sim.trucks_on_route(route0_src, route0_dst), 1);
        assert_eq!(
            restored
                .sim
                .total_trucks_on_route(&restored.logistics, route0_src, route0_dst),
            2
        );
        assert_eq!(
            restored.logistics.facilities[route0_src].queued_spawn_count(),
            1
        );
        assert_eq!(
            restored.logistics.facilities[route0_src].spawn_queue[0].truck_type,
            TruckType::Medium
        );
        assert_eq!(restored.sim.vehicles.len(), 2);

        // Tampering a single truck to break route uniformity must be rejected on restore.
        let mut mixed_save = decoded.clone();
        if let Some(first_truck) = mixed_save
            .sim
            .vehicles
            .iter_mut()
            .find(|v| v.as_truck().is_some())
        {
            if let VehicleRole::DeliveryTruck(ref mut t) = first_truck.role {
                t.truck_type = TruckType::Light;
                t.max_load = TruckType::Light.capacity();
            }
        }
        assert!(mixed_save.restore_world(1).is_none());

        // Disabling Light license or mismatching max_load vs truck_type must be rejected.
        let mut unlic_light = decoded.clone();
        unlic_light.logistics.licensed_trucks[TruckType::Light.index()] = false;
        assert!(unlic_light.restore_world(1).is_none());

        let mut bad_cap = decoded;
        if let Some(first_truck) = bad_cap
            .sim
            .vehicles
            .iter_mut()
            .find(|v| v.as_truck().is_some())
        {
            if let VehicleRole::DeliveryTruck(ref mut t) = first_truck.role {
                t.max_load = 99;
            }
        }
        assert!(bad_cap.restore_world(1).is_none());
    }

    #[test]
    fn queued_facility_spawns_round_trip_and_reject_invalid_targets() {
        let seed_text = "harbor-7";
        let graph = RoadGraph::new_organic(hash_seed(seed_text), 1);
        let mut logistics = LogisticsWorld::new_city(&graph);
        logistics.credits = 2000;
        let src_id = logistics.source_id;
        let dst_id = logistics.dest_id;
        let mut sim = TrafficSimulation::new(37);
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
            sim.purchase_and_spawn_route_truck_at(&graph, &mut logistics, 0, dst_id),
            Some(true)
        );
        assert_eq!(
            sim.purchase_and_spawn_route_truck_at(&graph, &mut logistics, 0, dst_id),
            Some(false)
        );
        logistics.facilities[src_id].prefer_spawn_queue = false;

        let save = GameSave::capture(
            seed_text,
            42.0,
            Vec2::ZERO,
            1.0,
            false,
            1.0,
            &[],
            &graph,
            &logistics,
            &sim,
        );
        assert_eq!(save.summary().truck_count, 4);

        let encoded = save.to_json();
        let decoded = GameSave::from_json(&encoded).expect("Save JSON with queues should decode");
        assert_eq!(decoded.summary().truck_count, 4);
        let restored = decoded
            .restore_world(1)
            .expect("Save with valid Source and Destination queues should restore");

        assert_eq!(
            restored.logistics.facilities[src_id].spawn_queue,
            logistics.facilities[src_id].spawn_queue
        );
        assert_eq!(
            restored.logistics.facilities[dst_id].spawn_queue,
            logistics.facilities[dst_id].spawn_queue
        );
        assert!(!restored.logistics.facilities[src_id].prefer_spawn_queue);
        assert!(restored.logistics.facilities[dst_id].prefer_spawn_queue);

        let mut bad_origin = decoded.clone();
        bad_origin.logistics.facilities[src_id].spawn_queue[0].source_id = dst_id;
        assert!(bad_origin.restore_world(1).is_none());

        let mut bad_type = decoded.clone();
        bad_type.logistics.facilities[src_id].spawn_queue[0].truck_type = TruckType::Heavy;
        assert!(bad_type.restore_world(1).is_none());

        let mut bad_route = decoded;
        bad_route.logistics.facilities[dst_id].spawn_queue[0].source_id = 999;
        assert!(bad_route.restore_world(1).is_none());
    }
}

