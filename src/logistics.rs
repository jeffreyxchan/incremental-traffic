//! Logistics facilities (Source Farms & Destination Markets), cargo commodities,
//! loading/unloading bays, 10-second delivery rate telemetry, node upgrades,
//! and route definitions.

use macroquad::math::Vec2;

use crate::road_graph::{
    point_segment_dist_sq, CompositeSpline1D, NodeId, RoadGraph, Spline1D, SplineSample,
};

/// Unique index of a [`LogisticsFacility`] inside [`LogisticsWorld::facilities`].
pub type FacilityId = usize;
/// Unique index of a [`LogisticsRoute`] inside [`LogisticsWorld::routes`].
pub type RouteId = usize;

/// Standardized timeout (seconds) for:
/// 1. Waiting at a Source bay before dispatching with partial/empty load.
/// 2. Waiting at a Destination bay when a truck arrives with zero cargo.
pub const BAY_TIMEOUT_SECONDS: f32 = 10.0;

/// Sampling window (seconds) for calculating destination delivery throughput (circles/min).
pub const DELIVERY_RATE_WINDOW_SECONDS: f32 = 10.0;

/// Number of truck bays a facility starts with at Level 1.
pub const INITIAL_FACILITY_BAYS: usize = 1;
/// Maximum number of truck bays a single facility can hold after upgrades.
pub const MAX_FACILITY_BAYS: usize = 6;

/// Starting funds so players can immediately experiment with upgrades and adding trucks.
pub const STARTING_CREDITS: u64 = 150;
/// Base payout earned for each Circle accepted at the Market.
pub const BASE_CIRCLE_PAYOUT: u64 = 10;
/// Base payout earned for each Square accepted at the Train Station.
pub const BASE_SQUARE_PAYOUT: u64 = 15;

/// Default Farm storage capacities across upgrade levels 1 through 4.
pub const DEFAULT_STORAGE_CAPACITIES: [u32; 4] = [4, 8, 12, 16];
/// Minimum configurable Farm storage capacity for any upgrade level.
pub const MIN_STORAGE_CAPACITY: u32 = 1;
/// Maximum configurable Farm storage capacity for any upgrade level.
pub const MAX_STORAGE_CAPACITY: u32 = 96;

/// Default Farm item generation speeds (items/sec) across upgrade levels 1 through 4.
pub const DEFAULT_PRODUCTION_SPEEDS: [f32; 4] = [1.15, 1.65, 2.15, 2.65];
/// Minimum configurable Farm item generation speed for any upgrade level (items/sec).
pub const MIN_PRODUCTION_SPEED: f32 = 0.10;
/// Maximum configurable Farm item generation speed for any upgrade level (items/sec).
pub const MAX_PRODUCTION_SPEED: f32 = 10.00;

/// Default base Farm bay loading speed (circles/sec, half of original 2.20/s).
pub const DEFAULT_BASE_LOADING_SPEED: f32 = 1.10;
/// Default base Market bay unloading speed (circles/sec, half of original 2.50/s).
pub const DEFAULT_BASE_UNLOADING_SPEED: f32 = 1.25;
/// Incremental loading speed added per Farm Loading Speed upgrade (half of original 1.00/s).
pub const LOADING_SPEED_UPGRADE_STEP: f32 = 0.50;
/// Incremental unloading speed added per Market Unloading Speed upgrade (half of original 1.20/s).
pub const UNLOADING_SPEED_UPGRADE_STEP: f32 = 0.60;
/// Minimum configurable base loading/unloading speed (circles/sec).
pub const MIN_TRANSFER_SPEED: f32 = 0.10;
/// Maximum configurable base loading/unloading speed (circles/sec).
pub const MAX_TRANSFER_SPEED: f32 = 5.00;

/// Cargo shape/commodity types carried by delivery fleets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommodityKind {
    Circle,
    Square,
}

impl CommodityKind {
    pub fn label(self) -> &'static str {
        match self {
            CommodityKind::Circle => "Circle",
            CommodityKind::Square => "Square",
        }
    }

    pub fn plural_lower(self) -> &'static str {
        match self {
            CommodityKind::Circle => "circles",
            CommodityKind::Square => "squares",
        }
    }
}

/// Functional role of a logistics facility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FacilityKind {
    /// Produces a commodity into local inventory for truck pickup.
    Source,
    /// Final destination that immediately accepts delivered items (no storage needed).
    Destination,
}

/// Visual telemetry state for a single truck bay stall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BayActivity {
    Empty,
    Loading,
    Unloading,
    WaitingEmpty,
    ReadyToExit,
}

/// A physical truck parking bay belonging to a source or destination facility.
#[derive(Clone, Debug)]
pub struct BaySlot {
    pub world_pos: Vec2,
    /// Unit heading vector the docked truck faces while parked in this bay.
    pub heading: Vec2,
    /// Smooth 1D spline path from the facility's inbound gate into this bay stall.
    pub entry_from_gate: CompositeSpline1D,
    /// Smooth 1D spline path from this bay stall around the service lane to the outbound gate.
    pub exit_to_gate: CompositeSpline1D,
    /// Vehicle ID currently occupying this bay, if any.
    pub occupant: Option<usize>,
    /// Current bay operation for visual indicator feedback.
    pub activity: BayActivity,
    /// Normalized progress `[0..1]` for the bay status bar (load/unload or 10s countdown).
    pub progress: f32,
}

impl BaySlot {
    pub fn new(world_pos: Vec2, heading: Vec2) -> Self {
        Self {
            world_pos,
            heading: heading.normalize_or_zero(),
            entry_from_gate: CompositeSpline1D::default(),
            exit_to_gate: CompositeSpline1D::default(),
            occupant: None,
            activity: BayActivity::Empty,
            progress: 0.0,
        }
    }

    #[inline]
    pub fn is_free(&self) -> bool {
        self.occupant.is_none()
    }
}

/// Calculates destination delivery throughput (circles per minute) every 10 simulated seconds.
#[derive(Clone, Copy, Debug)]
pub struct DeliveryRateTracker {
    pub window_seconds: f32,
    /// Elapsed simulated seconds in the active 10s window `[0, window_seconds)`.
    pub elapsed: f32,
    /// Items accepted during the current in-progress 10s window.
    pub current_window_count: u32,
    /// Items accepted during the most recently completed 10s window.
    pub last_window_count: u32,
    /// Delivery rate in circles/minute computed at the end of each 10s window.
    pub circles_per_minute: f32,
    /// Total number of completed 10s sampling windows.
    pub completed_windows: u64,
}

impl Default for DeliveryRateTracker {
    fn default() -> Self {
        Self::new(DELIVERY_RATE_WINDOW_SECONDS)
    }
}

impl DeliveryRateTracker {
    pub fn new(window_seconds: f32) -> Self {
        Self {
            window_seconds: window_seconds.max(1.0),
            elapsed: 0.0,
            current_window_count: 0,
            last_window_count: 0,
            circles_per_minute: 0.0,
            completed_windows: 0,
        }
    }

    /// Records `count` delivered items into the active 10s measurement window.
    pub fn record_delivery(&mut self, count: u32) {
        self.current_window_count = self.current_window_count.saturating_add(count);
    }

    /// Advances the 10s sampling clock by `dt` seconds and recalculates circles/min on rollover.
    pub fn update(&mut self, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        self.elapsed += dt;
        while self.elapsed >= self.window_seconds {
            self.elapsed -= self.window_seconds;
            self.last_window_count = self.current_window_count;
            self.circles_per_minute =
                self.current_window_count as f32 * (60.0 / self.window_seconds);
            self.current_window_count = 0;
            self.completed_windows = self.completed_windows.saturating_add(1);
        }
    }

    /// Remaining seconds until the next 10s delivery rate recalculation.
    #[inline]
    pub fn seconds_until_next_calc(&self) -> f32 {
        (self.window_seconds - self.elapsed).max(0.0)
    }

    /// Normalized progress `[0..1]` through the active 10s window.
    #[inline]
    pub fn window_progress(&self) -> f32 {
        (self.elapsed / self.window_seconds).clamp(0.0, 1.0)
    }
}

/// Upgradeable attributes available inside a Source or Destination node popup menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeUpgradeKind {
    /// Source: increases commodity production rate (items/s).
    ProductionSpeed,
    /// Source: expands maximum commodity inventory storage.
    StorageCapacity,
    /// Source: increases bay loading throughput (items/s).
    LoadingSpeed,
    /// Destination: increases bay unloading throughput (items/s).
    UnloadingSpeed,
    /// Source or Destination: adds another physical truck bay stall (up to `MAX_FACILITY_BAYS`).
    AddBay,
    /// Destination: increases credits earned per accepted commodity unit.
    SalePayout,
}

/// Concrete upgrade row rendered in the node popup menu.
#[derive(Clone, Debug)]
pub struct UpgradeOffer {
    pub kind: NodeUpgradeKind,
    pub title: &'static str,
    pub level: u32,
    pub max_level: Option<u32>,
    pub detail: String,
    pub cost: u64,
}

impl UpgradeOffer {
    #[inline]
    pub fn is_maxed(&self) -> bool {
        self.max_level.is_some_and(|max| self.level >= max)
    }
}

/// Per-facility upgrade level counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct FacilityUpgrades {
    pub production_level: u32,
    pub storage_level: u32,
    pub transfer_level: u32,
    pub bay_upgrades: u32,
    pub payout_level: u32,
}

/// A logistics route linking a Source facility to a Destination facility.
#[derive(Clone, Debug)]
pub struct LogisticsRoute {
    pub id: RouteId,
    pub name: &'static str,
    pub source_id: FacilityId,
    pub dest_id: FacilityId,
    pub commodity: CommodityKind,
    pub base_truck_cost: u64,
    pub trucks_purchased: u32,
}

impl LogisticsRoute {
    /// Cost to add the next delivery truck to this route (scales smoothly per purchase).
    pub fn next_truck_cost(&self) -> u64 {
        scaled_cost(self.base_truck_cost, self.trucks_purchased, 1.35)
    }
}

/// Lateral lane centerline offset (meters) on the 2-lane facility access driveway.
pub const DRIVEWAY_LANE_OFFSET: f32 = 1.9;
/// Distance (meters) along the bay exit path before a departing truck releases its bay stall.
pub const BAY_STALL_EXIT_CLEARANCE: f32 = 8.5;

/// A logistics hub (Farm or Market) linked to a host [`IntersectionNode`] on the road graph.
#[derive(Clone, Debug)]
pub struct LogisticsFacility {
    pub id: FacilityId,
    pub name: &'static str,
    pub kind: FacilityKind,
    pub commodity: CommodityKind,
    /// Road graph intersection node where trucks enter/exit this facility's bays.
    pub host_node: NodeId,
    /// World coordinates of `host_node` (cached so bay layout remains self-contained).
    pub host_position: Vec2,
    /// World center of the facility compound housing its yard & bays.
    pub block_center: Vec2,
    /// Footprint size of the square facility structure (meters).
    pub block_size: f32,
    /// Current integer inventory available for pickup (Source only; Destinations have no storage).
    pub inventory: u32,
    /// Maximum stored inventory (Source only; 0 for Destinations).
    pub max_inventory: u32,
    /// Production rate in items per second (Source only; 0.0 for Destinations).
    pub production_rate: f32,
    /// Fractional accumulator for deterministic production ticks.
    pub production_accum: f32,
    /// Loading or unloading throughput per bay (items per second).
    pub transfer_rate: f32,
    /// Lifetime items produced (Source) or accepted/delivered (Destination).
    pub total_produced: u64,
    pub total_delivered: u64,
    /// Visual pulse timer `[0..1]` triggered whenever an item is produced or accepted.
    pub activity_pulse: f32,
    /// Truck loading/unloading bays owned by this facility.
    pub bays: Vec<BaySlot>,
    /// Cached shortest-path hop distances from every graph node to `host_node`.
    pub distances_to_host: Vec<u32>,
    /// Upgrade levels purchased on this facility node.
    pub upgrades: FacilityUpgrades,
}

impl LogisticsFacility {
    /// Unit forward vector pointing from `host_node` into this facility structure.
    #[inline]
    pub fn fwd(&self) -> Vec2 {
        let dir = (self.block_center - self.host_position).normalize_or_zero();
        if dir.length_squared() > 0.5 {
            dir
        } else {
            Vec2::Y
        }
    }

    /// Driver's right-hand unit vector when driving along `fwd()` into the facility.
    #[inline]
    pub fn right(&self) -> Vec2 {
        let f = self.fwd();
        Vec2::new(-f.y, f.x)
    }

    /// Converts facility-local coordinates `(along_fwd, along_right)` centered at `block_center`
    /// into 2D world coordinates.
    #[inline]
    pub fn to_world(&self, local: Vec2) -> Vec2 {
        self.block_center + self.fwd() * local.x + self.right() * local.y
    }

    /// Converts 2D world coordinates into facility-local coordinates `(along_fwd, along_right)`.
    #[inline]
    pub fn to_local(&self, world: Vec2) -> Vec2 {
        let d = world - self.block_center;
        Vec2::new(d.dot(self.fwd()), d.dot(self.right()))
    }

    /// Center of the vehicle entry/exit gate on the `host_node`-facing wall of the structure.
    #[inline]
    pub fn gate_center(&self) -> Vec2 {
        self.block_center - self.fwd() * (self.block_size * 0.5)
    }

    /// Distance from `host_position` along the access driveway centerline to `gate_center()`.
    #[inline]
    pub fn driveway_length(&self) -> f32 {
        self.host_position.distance(self.gate_center()).max(4.0)
    }

    /// Samples the right-hand inbound driveway lane at `dist_from_host` meters from `host_position`.
    #[inline]
    pub fn driveway_inbound_sample(&self, dist_from_host: f32) -> SplineSample {
        let f = self.fwd();
        let r = self.right();
        let d = dist_from_host.clamp(0.0, self.driveway_length());
        SplineSample {
            position: self.host_position + f * d + r * DRIVEWAY_LANE_OFFSET,
            tangent: f,
            right: r,
        }
    }

    /// Samples the right-hand outbound driveway lane at `dist_from_gate` meters from `gate_center()`
    /// heading back toward `host_position`.
    #[inline]
    pub fn driveway_outbound_sample(&self, dist_from_gate: f32) -> SplineSample {
        let f = self.fwd();
        let r = self.right();
        let len = self.driveway_length();
        let d = dist_from_gate.clamp(0.0, len);
        SplineSample {
            position: self.gate_center() - f * d - r * DRIVEWAY_LANE_OFFSET,
            tangent: -f,
            right: -r,
        }
    }

    /// Total 1D distance from `host_position` along the inbound driveway and into `bay_idx`.
    #[inline]
    pub fn inbound_total_length(&self, bay_idx: usize) -> f32 {
        self.driveway_length() + self.bays[bay_idx].entry_from_gate.length()
    }

    /// Total 1D distance from `bay_idx` along the facility exit loop and outbound driveway to `host_position`.
    #[inline]
    pub fn outbound_total_length(&self, bay_idx: usize) -> f32 {
        self.bays[bay_idx].exit_to_gate.length() + self.driveway_length()
    }

    /// Samples pose along the inbound driveway (and interior bay entry curve if `bay_idx` is `Some`).
    pub fn sample_inbound_at(&self, bay_idx: Option<usize>, dist: f32) -> SplineSample {
        let dw_len = self.driveway_length();
        if dist <= dw_len {
            return self.driveway_inbound_sample(dist);
        }
        if let Some(bi) = bay_idx.and_then(|i| self.bays.get(i)) {
            bi.entry_from_gate.sample_at_distance(dist - dw_len)
        } else {
            self.driveway_inbound_sample(dw_len)
        }
    }

    /// Samples pose along the interior bay exit curve and outbound driveway back to `host_position`.
    pub fn sample_outbound_at(&self, bay_idx: usize, dist: f32) -> SplineSample {
        let bay = &self.bays[bay_idx];
        let exit_len = bay.exit_to_gate.length();
        if dist <= exit_len {
            bay.exit_to_gate.sample_at_distance(dist)
        } else {
            self.driveway_outbound_sample(dist - exit_len)
        }
    }

    /// Advances commodity production (for Sources) and visual pulse decay.
    pub fn update(&mut self, dt: f32) {
        self.activity_pulse = (self.activity_pulse - dt * 2.2).max(0.0);

        if self.kind == FacilityKind::Source && self.production_rate > 0.0 {
            if self.inventory < self.max_inventory {
                self.production_accum += self.production_rate * dt;
                while self.production_accum >= 1.0 && self.inventory < self.max_inventory {
                    self.production_accum -= 1.0;
                    self.inventory += 1;
                    self.total_produced += 1;
                    self.activity_pulse = 1.0;
                }
            } else {
                self.production_accum = self.production_accum.min(0.99);
            }
        }
    }

    /// Returns the index of the first unoccupied bay, if any.
    pub fn find_free_bay(&self) -> Option<usize> {
        self.bays.iter().position(BaySlot::is_free)
    }

    /// Attempts to claim a free bay for `vehicle_id`, returning its bay index.
    pub fn claim_free_bay(&mut self, vehicle_id: usize, activity: BayActivity) -> Option<usize> {
        let bay_idx = self.find_free_bay()?;
        let bay = &mut self.bays[bay_idx];
        bay.occupant = Some(vehicle_id);
        bay.activity = activity;
        bay.progress = 0.0;
        Some(bay_idx)
    }

    /// Releases `bay_idx` if occupied by `vehicle_id`.
    pub fn release_bay(&mut self, bay_idx: usize, vehicle_id: usize) {
        if let Some(bay) = self.bays.get_mut(bay_idx) {
            if bay.occupant == Some(vehicle_id) {
                bay.occupant = None;
                bay.activity = BayActivity::Empty;
                bay.progress = 0.0;
            }
        }
    }

    /// Removes one unit of commodity from Source inventory if available.
    pub fn take_one_item(&mut self) -> bool {
        if self.kind == FacilityKind::Source && self.inventory > 0 {
            self.inventory -= 1;
            true
        } else {
            false
        }
    }

    /// Accepts one delivered item at a Destination facility (no storage accumulation).
    pub fn accept_one_item(&mut self) {
        self.total_delivered = self.total_delivered.saturating_add(1);
        self.activity_pulse = 1.0;
    }

    /// Number of bays currently holding a truck.
    pub fn occupied_bays(&self) -> usize {
        self.bays.iter().filter(|b| !b.is_free()).count()
    }

    /// Symmetrically distributes bay stalls inside the facility's loading courtyard and builds
    /// smooth entry/exit splines connecting each stall to the gate while preserving occupants.
    pub fn relayout_bays(&mut self) {
        let count = self.bays.len();
        if count == 0 {
            return;
        }
        let fwd = self.fwd();
        let right = self.right();
        let half = self.block_size * 0.5;

        let bay_x = -2.5f32;
        let usable_y_min = -(half - 18.0);
        let usable_y_max = half - 13.0;
        let span = (usable_y_max - usable_y_min).max(12.0);
        let step = if count <= 1 {
            0.0
        } else {
            (span / (count - 1) as f32).min(8.6)
        };
        let group_half = 0.5 * step * (count - 1) as f32;
        let center_y = 2.5f32.clamp(usable_y_min + group_half, usable_y_max - group_half);

        let aisle_x = 8.0f32;
        let return_y = -(half - 6.5);
        let p_gate_in = self.to_world(Vec2::new(-half, DRIVEWAY_LANE_OFFSET));
        let p_gate_out = self.to_world(Vec2::new(-half, -DRIVEWAY_LANE_OFFSET));
        let p_ret_start = self.to_world(Vec2::new(1.5, return_y));
        let p_ret_end = self.to_world(Vec2::new(-10.5, return_y));
        let s_handle = ((half - 10.5) * 0.45).clamp(4.0, 11.0);
        let seg_return_straight = Spline1D::straight(p_ret_start, p_ret_end);
        let seg_gate_out = Spline1D::cubic(
            p_ret_end,
            p_ret_end - fwd * s_handle,
            p_gate_out + fwd * s_handle,
            p_gate_out,
        );

        for i in 0..count {
            let bay_y = center_y + (i as f32 - 0.5 * (count - 1) as f32) * step;
            let p_bay = self.to_world(Vec2::new(bay_x, bay_y));

            let entry_from_gate = if (bay_y - DRIVEWAY_LANE_OFFSET).abs() < 0.35 {
                CompositeSpline1D::new(vec![Spline1D::straight(p_gate_in, p_bay)])
            } else {
                let pre_x = bay_x - 6.5;
                let p_pre = self.to_world(Vec2::new(pre_x, bay_y));
                let h_in = ((pre_x - (-half)) * 0.45).clamp(4.0, 12.0);
                CompositeSpline1D::new(vec![
                    Spline1D::cubic(
                        p_gate_in,
                        p_gate_in + fwd * h_in,
                        p_pre - fwd * h_in,
                        p_pre,
                    ),
                    Spline1D::straight(p_pre, p_bay),
                ])
            };

            let p_out_stall = self.to_world(Vec2::new(bay_x + 4.5, bay_y));
            let mut exit_segs = vec![Spline1D::straight(p_bay, p_out_stall)];
            let turn_y_room = bay_y - return_y;
            if turn_y_room >= 16.0 {
                let p_aisle_start = self.to_world(Vec2::new(aisle_x, bay_y - 6.5));
                let p_aisle_end = self.to_world(Vec2::new(aisle_x, return_y + 6.5));
                exit_segs.push(Spline1D::cubic(
                    p_out_stall,
                    p_out_stall + fwd * 3.8,
                    p_aisle_start + right * 3.8,
                    p_aisle_start,
                ));
                if p_aisle_start.distance(p_aisle_end) > 0.5 {
                    exit_segs.push(Spline1D::straight(p_aisle_start, p_aisle_end));
                }
                exit_segs.push(Spline1D::cubic(
                    p_aisle_end,
                    p_aisle_end - right * 3.8,
                    p_ret_start + fwd * 3.8,
                    p_ret_start,
                ));
            } else {
                exit_segs.push(Spline1D::cubic(
                    p_out_stall,
                    p_out_stall + fwd * 7.2,
                    p_ret_start + fwd * 7.2,
                    p_ret_start,
                ));
            }
            exit_segs.push(seg_return_straight.clone());
            exit_segs.push(seg_gate_out.clone());
            let exit_to_gate = CompositeSpline1D::new(exit_segs);

            let bay = &mut self.bays[i];
            bay.world_pos = p_bay;
            bay.heading = fwd;
            bay.entry_from_gate = entry_from_gate;
            bay.exit_to_gate = exit_to_gate;
        }
    }

    /// Appends a new bay stall if below [`MAX_FACILITY_BAYS`] and re-centers all bays.
    pub fn add_bay(&mut self) -> bool {
        if self.bays.len() >= MAX_FACILITY_BAYS {
            return false;
        }
        let fwd = self.fwd();
        self.bays.push(BaySlot::new(self.block_center, fwd));
        self.relayout_bays();
        true
    }
}

/// Container holding all logistics facilities, routes, economy credits, and 10s delivery rates.
#[derive(Clone, Debug)]
pub struct LogisticsWorld {
    pub facilities: Vec<LogisticsFacility>,
    pub routes: Vec<LogisticsRoute>,
    pub source_id: FacilityId,
    pub dest_id: FacilityId,
    pub square_source_id: Option<FacilityId>,
    pub square_dest_id: Option<FacilityId>,
    /// Player funds earned from deliveries, spent on node upgrades and route trucks.
    pub credits: u64,
    /// Credits awarded per Circle accepted at the Market.
    pub payout_per_circle: u64,
    /// Credits awarded per Square accepted at the Train Station.
    pub payout_per_square: u64,
    /// Configured Farm storage capacities for upgrade levels 1 through 4.
    pub storage_capacities: [u32; 4],
    /// Configured Farm item generation speeds (items/s) for upgrade levels 1 through 4.
    pub production_speeds: [f32; 4],
    /// Configured base Farm loading rate per bay (items/s) before node upgrades.
    pub base_loading_speed: f32,
    /// Configured base Market/Station unloading rate per bay (items/s) before node upgrades.
    pub base_unloading_speed: f32,
    /// Circle destination throughput tracker calculated every 10 simulated seconds.
    pub delivery_rate: DeliveryRateTracker,
    /// Square destination (Train Station) throughput tracker calculated every 10 simulated seconds.
    pub square_delivery_rate: DeliveryRateTracker,
    cached_graph_revision: u64,
}

impl LogisticsWorld {
    /// Creates the Circle Farm (Source) and Circle Market (Destination) on either a fixed grid
    /// or a procedural organic [`RoadGraph`], placing pads clear of roads and intersections.
    #[cfg(test)]
    pub fn new_farm_and_market(graph: &RoadGraph) -> Self {
        Self::new_farm_and_market_with_tuning(
            graph,
            DEFAULT_STORAGE_CAPACITIES,
            DEFAULT_PRODUCTION_SPEEDS,
            DEFAULT_BASE_LOADING_SPEED,
            DEFAULT_BASE_UNLOADING_SPEED,
        )
    }

    /// Creates the Circle Farm and Circle Market initialized with explicit storage tier
    /// capacities, production speed tiers, and base loading/unloading speeds.
    #[cfg(test)]
    pub fn new_farm_and_market_with_tuning(
        graph: &RoadGraph,
        storage_capacities: [u32; 4],
        production_speeds: [f32; 4],
        base_loading_speed: f32,
        base_unloading_speed: f32,
    ) -> Self {
        Self::build_world(
            graph,
            storage_capacities,
            production_speeds,
            base_loading_speed,
            base_unloading_speed,
            false,
        )
    }

    /// Creates both supply chains on the map:
    /// - Circle Farm -> Circle Market
    /// - Square Farm -> Train Station
    pub fn new_city(graph: &RoadGraph) -> Self {
        Self::new_city_with_tuning(
            graph,
            DEFAULT_STORAGE_CAPACITIES,
            DEFAULT_PRODUCTION_SPEEDS,
            DEFAULT_BASE_LOADING_SPEED,
            DEFAULT_BASE_UNLOADING_SPEED,
        )
    }

    /// Creates both Circle and Square supply chains initialized with explicit tuning values.
    #[allow(dead_code)]
    pub fn new_city_with_tuning(
        graph: &RoadGraph,
        storage_capacities: [u32; 4],
        production_speeds: [f32; 4],
        base_loading_speed: f32,
        base_unloading_speed: f32,
    ) -> Self {
        Self::build_world(
            graph,
            storage_capacities,
            production_speeds,
            base_loading_speed,
            base_unloading_speed,
            true,
        )
    }

    fn build_world(
        graph: &RoadGraph,
        storage_capacities: [u32; 4],
        production_speeds: [f32; 4],
        base_loading_speed: f32,
        base_unloading_speed: f32,
        include_squares: bool,
    ) -> Self {
        let storage_capacities =
            storage_capacities.map(|c| c.clamp(MIN_STORAGE_CAPACITY, MAX_STORAGE_CAPACITY));
        let production_speeds = production_speeds.map(|s| {
            if s.is_finite() {
                s.clamp(MIN_PRODUCTION_SPEED, MAX_PRODUCTION_SPEED)
            } else {
                MIN_PRODUCTION_SPEED
            }
        });
        let base_loading_speed = base_loading_speed.clamp(MIN_TRANSFER_SPEED, MAX_TRANSFER_SPEED);
        let base_unloading_speed =
            base_unloading_speed.clamp(MIN_TRANSFER_SPEED, MAX_TRANSFER_SPEED);
        let initial_cap = storage_capacities[0];
        let initial_inv = initial_cap.min(4);
        let initial_prod = production_speeds[0];

        let mut placed_pads: Vec<(Vec2, f32, NodeId)> = Vec::new();
        let (
            circle_farm_host,
            circle_farm_center,
            circle_market_host,
            circle_market_center,
            square_nodes,
            block_size,
        ) = if !graph.is_procedural {
            let spacing = graph.block_spacing;
            let origin_x = -0.5 * (graph.grid_cols - 1) as f32 * spacing;
            let origin_y = -0.5 * (graph.grid_rows - 1) as f32 * spacing;
            let block_size = (spacing - 31.0).max(52.0);
            let farm_host: NodeId = 0;
            let farm_center = Vec2::new(origin_x + 0.5 * spacing, origin_y + 0.5 * spacing);
            let market_host: NodeId = graph.nodes.len() - 1;
            let market_c = (graph.grid_cols - 2) as f32;
            let market_r = (graph.grid_rows - 2) as f32;
            let market_center = Vec2::new(
                origin_x + (market_c + 0.5) * spacing,
                origin_y + (market_r + 0.5) * spacing,
            );
            let sq = if include_squares && graph.grid_cols >= 3 && graph.grid_rows >= 3 {
                let s_farm_host = graph.grid_cols - 1;
                let s_farm_center = Vec2::new(
                    origin_x + (graph.grid_cols as f32 - 1.5) * spacing,
                    origin_y + 0.5 * spacing,
                );
                let s_dest_host = (graph.grid_rows - 1) * graph.grid_cols;
                let s_dest_center = Vec2::new(
                    origin_x + 0.5 * spacing,
                    origin_y + (graph.grid_rows as f32 - 1.5) * spacing,
                );
                Some((s_farm_host, s_farm_center, s_dest_host, s_dest_center))
            } else {
                None
            };
            (
                farm_host,
                farm_center,
                market_host,
                market_center,
                sq,
                block_size,
            )
        } else {
            let block_size = 70.0f32;
            if include_squares && graph.nodes.len() >= 4 {
                let (c_src, c_dst, s_src, s_dst) = pick_four_facility_nodes(graph);
                let c_src_center =
                    find_clear_facility_center(graph, c_src, block_size, true, &placed_pads);
                placed_pads.push((c_src_center, block_size, c_src));

                let c_dst_center =
                    find_clear_facility_center(graph, c_dst, block_size, false, &placed_pads);
                placed_pads.push((c_dst_center, block_size, c_dst));

                let s_src_center =
                    find_clear_facility_center(graph, s_src, block_size, true, &placed_pads);
                placed_pads.push((s_src_center, block_size, s_src));

                let s_dst_center =
                    find_clear_facility_center(graph, s_dst, block_size, false, &placed_pads);
                placed_pads.push((s_dst_center, block_size, s_dst));

                (
                    c_src,
                    c_src_center,
                    c_dst,
                    c_dst_center,
                    Some((s_src, s_src_center, s_dst, s_dst_center)),
                    block_size,
                )
            } else {
                let (farm_host, market_host) = pick_far_node_pair(graph);
                let farm_center =
                    find_clear_facility_center(graph, farm_host, block_size, true, &placed_pads);
                placed_pads.push((farm_center, block_size, farm_host));
                let market_center =
                    find_clear_facility_center(graph, market_host, block_size, false, &placed_pads);
                (
                    farm_host,
                    farm_center,
                    market_host,
                    market_center,
                    None,
                    block_size,
                )
            }
        };

        let mut circle_farm = LogisticsFacility {
            id: 0,
            name: "Circle Farm",
            kind: FacilityKind::Source,
            commodity: CommodityKind::Circle,
            host_node: circle_farm_host,
            host_position: graph.nodes[circle_farm_host].position,
            block_center: circle_farm_center,
            block_size,
            inventory: initial_inv,
            max_inventory: initial_cap,
            production_rate: initial_prod,
            production_accum: 0.0,
            transfer_rate: base_loading_speed,
            total_produced: initial_inv as u64,
            total_delivered: 0,
            activity_pulse: 0.0,
            bays: (0..INITIAL_FACILITY_BAYS)
                .map(|_| BaySlot::new(circle_farm_center, Vec2::Y))
                .collect(),
            distances_to_host: graph.distances_to(circle_farm_host),
            upgrades: FacilityUpgrades::default(),
        };
        circle_farm.relayout_bays();

        // Final destinations accept items immediately and hold no local storage inventory.
        let mut circle_market = LogisticsFacility {
            id: 1,
            name: "Circle Market",
            kind: FacilityKind::Destination,
            commodity: CommodityKind::Circle,
            host_node: circle_market_host,
            host_position: graph.nodes[circle_market_host].position,
            block_center: circle_market_center,
            block_size,
            inventory: 0,
            max_inventory: 0,
            production_rate: 0.0,
            production_accum: 0.0,
            transfer_rate: base_unloading_speed,
            total_produced: 0,
            total_delivered: 0,
            activity_pulse: 0.0,
            bays: (0..INITIAL_FACILITY_BAYS)
                .map(|_| BaySlot::new(circle_market_center, Vec2::NEG_Y))
                .collect(),
            distances_to_host: graph.distances_to(circle_market_host),
            upgrades: FacilityUpgrades::default(),
        };
        circle_market.relayout_bays();

        let source_id = circle_farm.id;
        let dest_id = circle_market.id;
        let mut facilities = vec![circle_farm, circle_market];
        let mut routes = vec![LogisticsRoute {
            id: 0,
            name: "Circle Farm -> Circle Market",
            source_id,
            dest_id,
            commodity: CommodityKind::Circle,
            base_truck_cost: 50,
            trucks_purchased: 0,
        }];

        let mut square_source_id = None;
        let mut square_dest_id = None;

        if let Some((sq_farm_host, sq_farm_center, station_host, station_center)) = square_nodes {
            let sq_src_id = facilities.len();
            let mut square_farm = LogisticsFacility {
                id: sq_src_id,
                name: "Square Farm",
                kind: FacilityKind::Source,
                commodity: CommodityKind::Square,
                host_node: sq_farm_host,
                host_position: graph.nodes[sq_farm_host].position,
                block_center: sq_farm_center,
                block_size,
                inventory: initial_inv,
                max_inventory: initial_cap,
                production_rate: initial_prod,
                production_accum: 0.0,
                transfer_rate: base_loading_speed,
                total_produced: initial_inv as u64,
                total_delivered: 0,
                activity_pulse: 0.0,
                bays: (0..INITIAL_FACILITY_BAYS)
                    .map(|_| BaySlot::new(sq_farm_center, Vec2::Y))
                    .collect(),
                distances_to_host: graph.distances_to(sq_farm_host),
                upgrades: FacilityUpgrades::default(),
            };
            square_farm.relayout_bays();

            let sq_dst_id = sq_src_id + 1;
            let mut train_station = LogisticsFacility {
                id: sq_dst_id,
                name: "Train Station",
                kind: FacilityKind::Destination,
                commodity: CommodityKind::Square,
                host_node: station_host,
                host_position: graph.nodes[station_host].position,
                block_center: station_center,
                block_size,
                inventory: 0,
                max_inventory: 0,
                production_rate: 0.0,
                production_accum: 0.0,
                transfer_rate: base_unloading_speed,
                total_produced: 0,
                total_delivered: 0,
                activity_pulse: 0.0,
                bays: (0..INITIAL_FACILITY_BAYS)
                    .map(|_| BaySlot::new(station_center, Vec2::NEG_Y))
                    .collect(),
                distances_to_host: graph.distances_to(station_host),
                upgrades: FacilityUpgrades::default(),
            };
            train_station.relayout_bays();

            facilities.push(square_farm);
            facilities.push(train_station);

            let route_id = routes.len();
            routes.push(LogisticsRoute {
                id: route_id,
                name: "Square Farm -> Train Station",
                source_id: sq_src_id,
                dest_id: sq_dst_id,
                commodity: CommodityKind::Square,
                base_truck_cost: 65,
                trucks_purchased: 0,
            });
            square_source_id = Some(sq_src_id);
            square_dest_id = Some(sq_dst_id);
        }

        Self {
            facilities,
            routes,
            source_id,
            dest_id,
            square_source_id,
            square_dest_id,
            credits: STARTING_CREDITS,
            payout_per_circle: BASE_CIRCLE_PAYOUT,
            payout_per_square: BASE_SQUARE_PAYOUT,
            storage_capacities,
            production_speeds,
            base_loading_speed,
            base_unloading_speed,
            delivery_rate: DeliveryRateTracker::default(),
            square_delivery_rate: DeliveryRateTracker::default(),
            cached_graph_revision: graph.geometry_revision,
        }
    }

    /// Applies updated Cheats settings live to active facilities while preserving
    /// purchased upgrade levels.
    pub fn apply_cheats_tuning(
        &mut self,
        storage_capacities: [u32; 4],
        production_speeds: [f32; 4],
        base_loading_speed: f32,
        base_unloading_speed: f32,
    ) {
        let storage_capacities =
            storage_capacities.map(|c| c.clamp(MIN_STORAGE_CAPACITY, MAX_STORAGE_CAPACITY));
        let production_speeds = production_speeds.map(|s| {
            if s.is_finite() {
                s.clamp(MIN_PRODUCTION_SPEED, MAX_PRODUCTION_SPEED)
            } else {
                MIN_PRODUCTION_SPEED
            }
        });
        let base_loading_speed = base_loading_speed.clamp(MIN_TRANSFER_SPEED, MAX_TRANSFER_SPEED);
        let base_unloading_speed =
            base_unloading_speed.clamp(MIN_TRANSFER_SPEED, MAX_TRANSFER_SPEED);

        self.storage_capacities = storage_capacities;
        self.production_speeds = production_speeds;
        self.base_loading_speed = base_loading_speed;
        self.base_unloading_speed = base_unloading_speed;

        for fac in &mut self.facilities {
            match fac.kind {
                FacilityKind::Source => {
                    let prod_lvl = (fac.upgrades.production_level as usize).min(3);
                    fac.production_rate = production_speeds[prod_lvl];
                    let store_lvl = (fac.upgrades.storage_level as usize).min(3);
                    fac.max_inventory = storage_capacities[store_lvl];
                    fac.inventory = fac.inventory.min(fac.max_inventory);
                    fac.transfer_rate = base_loading_speed
                        + fac.upgrades.transfer_level as f32 * LOADING_SPEED_UPGRADE_STEP;
                }
                FacilityKind::Destination => {
                    fac.transfer_rate = base_unloading_speed
                        + fac.upgrades.transfer_level as f32 * UNLOADING_SPEED_UPGRADE_STEP;
                }
            }
        }
    }

    #[inline]
    pub fn source(&self) -> &LogisticsFacility {
        &self.facilities[self.source_id]
    }

    #[inline]
    pub fn destination(&self) -> &LogisticsFacility {
        &self.facilities[self.dest_id]
    }

    #[inline]
    pub fn set_cached_graph_revision(&mut self, revision: u64) {
        self.cached_graph_revision = revision;
    }

    #[inline]
    pub fn square_source(&self) -> Option<&LogisticsFacility> {
        self.square_source_id.and_then(|id| self.facilities.get(id))
    }

    #[inline]
    pub fn square_destination(&self) -> Option<&LogisticsFacility> {
        self.square_dest_id.and_then(|id| self.facilities.get(id))
    }

    #[inline]
    pub fn payout_for(&self, commodity: CommodityKind) -> u64 {
        match commodity {
            CommodityKind::Circle => self.payout_per_circle,
            CommodityKind::Square => self.payout_per_square,
        }
    }

    #[inline]
    pub fn delivery_rate_for(&self, commodity: CommodityKind) -> &DeliveryRateTracker {
        match commodity {
            CommodityKind::Circle => &self.delivery_rate,
            CommodityKind::Square => &self.square_delivery_rate,
        }
    }

    /// Accepts a single delivered item at `dest_id`, updates the matching 10s delivery rate window,
    /// and awards delivery credits without storing inventory at the destination.
    pub fn deliver_item_to(&mut self, dest_id: FacilityId) {
        if let Some(dest) = self.facilities.get_mut(dest_id) {
            let commodity = dest.commodity;
            dest.accept_one_item();
            match commodity {
                CommodityKind::Circle => {
                    self.delivery_rate.record_delivery(1);
                    self.credits = self.credits.saturating_add(self.payout_per_circle);
                }
                CommodityKind::Square => {
                    self.square_delivery_rate.record_delivery(1);
                    self.credits = self.credits.saturating_add(self.payout_per_square);
                }
            }
        }
    }

    /// Recomputes cached shortest-path fields if `graph` topology changed, advances production,
    /// and steps the 10-second delivery rate windows.
    pub fn update(&mut self, graph: &RoadGraph, dt: f32) {
        if self.cached_graph_revision != graph.geometry_revision {
            for facility in &mut self.facilities {
                facility.distances_to_host = graph.distances_to(facility.host_node);
            }
            self.cached_graph_revision = graph.geometry_revision;
        }

        for facility in &mut self.facilities {
            facility.update(dt);
        }

        self.delivery_rate.update(dt);
        self.square_delivery_rate.update(dt);
    }

    /// Returns whether a grid city block `(c, r)` is occupied by a logistics facility.
    pub fn is_facility_block(&self, graph: &RoadGraph, c: isize, r: isize) -> bool {
        if graph.is_procedural {
            return false;
        }
        if c == 0 && r == 0 {
            return true;
        }
        if c == (graph.grid_cols as isize - 2) && r == (graph.grid_rows as isize - 2) {
            return true;
        }
        if self.square_source_id.is_some() {
            if c == (graph.grid_cols as isize - 2) && r == 0 {
                return true;
            }
            if c == 0 && r == (graph.grid_rows as isize - 2) {
                return true;
            }
        }
        false
    }

    /// Hit-tests `world_pos` against every Source/Destination building footprint
    /// (never matching the intersection node in front of the facility).
    pub fn pick_facility(&self, graph: &RoadGraph, world_pos: Vec2) -> Option<FacilityId> {
        if graph.pick_intersection(world_pos).is_some() {
            return None;
        }
        for facility in &self.facilities {
            let half = facility.block_size * 0.5 + 2.0;
            let local = facility.to_local(world_pos);
            if local.x.abs() <= half && local.y.abs() <= half {
                return Some(facility.id);
            }
        }
        None
    }

    /// Lists routes connected to `facility_id` (either as source or destination).
    pub fn routes_for_facility(&self, facility_id: FacilityId) -> Vec<&LogisticsRoute> {
        self.routes
            .iter()
            .filter(|r| r.source_id == facility_id || r.dest_id == facility_id)
            .collect()
    }

    /// Returns the buyable upgrades for `facility_id` with current levels, effects, and costs.
    pub fn upgrade_offers(&self, facility_id: FacilityId) -> Vec<UpgradeOffer> {
        let Some(fac) = self.facilities.get(facility_id) else {
            return Vec::new();
        };

        match fac.kind {
            FacilityKind::Source => {
                let prod_lvl = fac.upgrades.production_level.min(3);
                let store_lvl = fac.upgrades.storage_level.min(3);
                let load_lvl = fac.upgrades.transfer_level;
                let bay_lvl = fac.upgrades.bay_upgrades;
                let next_prod_idx = (prod_lvl as usize + 1).min(3);
                let next_prod = self.production_speeds[next_prod_idx];
                let next_cap_idx = (store_lvl as usize + 1).min(3);
                let next_cap = self.storage_capacities[next_cap_idx];

                vec![
                    UpgradeOffer {
                        kind: NodeUpgradeKind::ProductionSpeed,
                        title: "Production Speed",
                        level: prod_lvl + 1,
                        max_level: Some(4),
                        detail: if prod_lvl + 1 >= 4 {
                            format!("{:.2}/s (Maxed)", fac.production_rate)
                        } else {
                            format!("{:.2}/s -> {:.2}/s", fac.production_rate, next_prod)
                        },
                        cost: scaled_cost(40, prod_lvl, 1.55),
                    },
                    UpgradeOffer {
                        kind: NodeUpgradeKind::StorageCapacity,
                        title: "Storage Capacity",
                        level: store_lvl + 1,
                        max_level: Some(4),
                        detail: if store_lvl + 1 >= 4 {
                            format!("{} max (Maxed)", fac.max_inventory)
                        } else {
                            format!(
                                "{} -> {} {}",
                                fac.max_inventory,
                                next_cap,
                                fac.commodity.plural_lower()
                            )
                        },
                        cost: scaled_cost(35, store_lvl, 1.60),
                    },
                    UpgradeOffer {
                        kind: NodeUpgradeKind::LoadingSpeed,
                        title: "Bay Loading Speed",
                        level: load_lvl + 1,
                        max_level: None,
                        detail: format!(
                            "{:.2}/s -> {:.2}/s",
                            fac.transfer_rate,
                            fac.transfer_rate + LOADING_SPEED_UPGRADE_STEP
                        ),
                        cost: scaled_cost(45, load_lvl, 1.55),
                    },
                    UpgradeOffer {
                        kind: NodeUpgradeKind::AddBay,
                        title: "Add Loading Bay",
                        level: fac.bays.len() as u32,
                        max_level: Some(MAX_FACILITY_BAYS as u32),
                        detail: if fac.bays.len() >= MAX_FACILITY_BAYS {
                            format!("{} bays (Maxed)", fac.bays.len())
                        } else {
                            format!("{} -> {} bays", fac.bays.len(), fac.bays.len() + 1)
                        },
                        cost: scaled_cost(80, bay_lvl, 1.75),
                    },
                ]
            }
            FacilityKind::Destination => {
                let unload_lvl = fac.upgrades.transfer_level;
                let bay_lvl = fac.upgrades.bay_upgrades;
                let payout_lvl = fac.upgrades.payout_level;
                let cur_payout = self.payout_for(fac.commodity);
                let (payout_title, unit_label) = match fac.commodity {
                    CommodityKind::Circle => ("Circle Sale Value", "circle"),
                    CommodityKind::Square => ("Square Freight Value", "square"),
                };

                vec![
                    UpgradeOffer {
                        kind: NodeUpgradeKind::UnloadingSpeed,
                        title: "Bay Unloading Speed",
                        level: unload_lvl + 1,
                        max_level: None,
                        detail: format!(
                            "{:.2}/s -> {:.2}/s",
                            fac.transfer_rate,
                            fac.transfer_rate + UNLOADING_SPEED_UPGRADE_STEP
                        ),
                        cost: scaled_cost(45, unload_lvl, 1.55),
                    },
                    UpgradeOffer {
                        kind: NodeUpgradeKind::AddBay,
                        title: "Add Unloading Bay",
                        level: fac.bays.len() as u32,
                        max_level: Some(MAX_FACILITY_BAYS as u32),
                        detail: if fac.bays.len() >= MAX_FACILITY_BAYS {
                            format!("{} bays (Maxed)", fac.bays.len())
                        } else {
                            format!("{} -> {} bays", fac.bays.len(), fac.bays.len() + 1)
                        },
                        cost: scaled_cost(80, bay_lvl, 1.75),
                    },
                    UpgradeOffer {
                        kind: NodeUpgradeKind::SalePayout,
                        title: payout_title,
                        level: payout_lvl + 1,
                        max_level: None,
                        detail: format!("${} -> ${} / {}", cur_payout, cur_payout + 5, unit_label),
                        cost: scaled_cost(60, payout_lvl, 1.70),
                    },
                ]
            }
        }
    }

    /// Purchases `kind` on `facility_id` if affordable and not maxed, updating GPU geometry revision
    /// whenever physical bay layout changes.
    pub fn buy_upgrade(
        &mut self,
        facility_id: FacilityId,
        kind: NodeUpgradeKind,
        graph: &mut RoadGraph,
    ) -> bool {
        let Some(offer) = self
            .upgrade_offers(facility_id)
            .into_iter()
            .find(|o| o.kind == kind)
        else {
            return false;
        };

        if offer.is_maxed() || self.credits < offer.cost {
            return false;
        }

        let Some(fac) = self.facilities.get_mut(facility_id) else {
            return false;
        };

        match kind {
            NodeUpgradeKind::ProductionSpeed if fac.kind == FacilityKind::Source => {
                let next_lvl = fac.upgrades.production_level + 1;
                if (next_lvl as usize) < self.production_speeds.len() {
                    fac.upgrades.production_level = next_lvl;
                    fac.production_rate = self.production_speeds[next_lvl as usize];
                } else {
                    return false;
                }
            }
            NodeUpgradeKind::StorageCapacity if fac.kind == FacilityKind::Source => {
                let next_lvl = fac.upgrades.storage_level + 1;
                if (next_lvl as usize) < self.storage_capacities.len() {
                    fac.upgrades.storage_level = next_lvl;
                    fac.max_inventory = self.storage_capacities[next_lvl as usize];
                    fac.inventory = fac.inventory.min(fac.max_inventory);
                } else {
                    return false;
                }
            }
            NodeUpgradeKind::LoadingSpeed if fac.kind == FacilityKind::Source => {
                fac.transfer_rate += LOADING_SPEED_UPGRADE_STEP;
                fac.upgrades.transfer_level += 1;
            }
            NodeUpgradeKind::UnloadingSpeed if fac.kind == FacilityKind::Destination => {
                fac.transfer_rate += UNLOADING_SPEED_UPGRADE_STEP;
                fac.upgrades.transfer_level += 1;
            }
            NodeUpgradeKind::AddBay => {
                if !fac.add_bay() {
                    return false;
                }
                fac.upgrades.bay_upgrades += 1;
                // Trigger static GPU bay geometry rebuild on the next render frame.
                graph.geometry_revision = graph.geometry_revision.wrapping_add(1);
            }
            NodeUpgradeKind::SalePayout if fac.kind == FacilityKind::Destination => {
                fac.upgrades.payout_level += 1;
                match fac.commodity {
                    CommodityKind::Circle => self.payout_per_circle += 5,
                    CommodityKind::Square => self.payout_per_square += 5,
                }
            }
            _ => return false,
        }

        self.credits -= offer.cost;
        true
    }

    /// Deducts credits for adding a truck to `route_id` and increments the route's purchase counter.
    pub fn try_purchase_route_truck(
        &mut self,
        route_id: RouteId,
    ) -> Option<(FacilityId, FacilityId, CommodityKind)> {
        let route = self.routes.get_mut(route_id)?;
        let cost = route.next_truck_cost();
        if self.credits < cost {
            return None;
        }
        self.credits -= cost;
        route.trucks_purchased = route.trucks_purchased.saturating_add(1);
        Some((route.source_id, route.dest_id, route.commodity))
    }

    /// Returns true if a circle centered at `pt` with radius `pad_radius` overlaps any facility pad or driveway.
    pub fn overlaps_pad(&self, pt: Vec2, pad_radius: f32) -> bool {
        self.facilities.iter().any(|f| {
            let half = f.block_size * 0.5 + pad_radius + 4.0;
            let local = f.to_local(pt);
            let hits_pad = local.x.abs() < half && local.y.abs() < half;
            let hits_driveway =
                point_segment_dist_sq(pt, f.host_position, f.gate_center())
                    < (pad_radius + 9.0).powi(2);
            hits_pad || hits_driveway
        })
    }

    /// World-space bounding box `(min, max)` covering all facilities plus margin.
    pub fn world_bounds(&self) -> (Vec2, Vec2) {
        let mut bmin = Vec2::splat(f32::INFINITY);
        let mut bmax = Vec2::splat(f32::NEG_INFINITY);
        for f in &self.facilities {
            let pad = Vec2::splat(f.block_size * 0.72 + 22.0);
            bmin = bmin.min(f.block_center - pad);
            bmax = bmax.max(f.block_center + pad);
        }
        (bmin, bmax)
    }
}

#[inline]
fn scaled_cost(base: u64, purchases: u32, multiplier: f32) -> u64 {
    let raw = base as f32 * multiplier.powi(purchases as i32);
    // Round to clean $5 increments for readable incremental pricing.
    ((raw / 5.0).round() as u64 * 5).max(base)
}

/// Selects a well-separated `(source_node, dest_node)` pair across `graph`.
fn pick_far_node_pair(graph: &RoadGraph) -> (NodeId, NodeId) {
    let n = graph.nodes.len();
    if n < 2 {
        return (0, 0);
    }

    let mut best_pair = (0usize, n - 1);
    let mut best_score = f32::NEG_INFINITY;

    for target in 0..n {
        let dists = graph.distances_to(target);
        for start in (target + 1)..n {
            let hops = dists[start];
            if hops == u32::MAX {
                continue;
            }
            let euclid = graph.nodes[start]
                .position
                .distance(graph.nodes[target].position);
            let score = hops as f32 * 1000.0 + euclid;
            if score > best_score {
                best_score = score;
                best_pair = (start, target);
            }
        }
    }

    let p0 = graph.nodes[best_pair.0].position;
    let p1 = graph.nodes[best_pair.1].position;
    if p0.x + p0.y <= p1.x + p1.y {
        best_pair
    } else {
        (best_pair.1, best_pair.0)
    }
}

/// Selects four distinct, well-separated nodes `(circle_src, circle_dst, square_src, square_dst)`
/// across `graph`, giving both supply chains cross-city routes and keeping all pads separated.
fn pick_four_facility_nodes(graph: &RoadGraph) -> (NodeId, NodeId, NodeId, NodeId) {
    let (c_src, c_dst) = pick_far_node_pair(graph);
    let n = graph.nodes.len();
    if n < 4 {
        return (c_src, c_dst, c_src, c_dst);
    }

    let all_dists: Vec<Vec<u32>> = (0..n).map(|t| graph.distances_to(t)).collect();
    let c_src_pos = graph.nodes[c_src].position;
    let c_dst_pos = graph.nodes[c_dst].position;

    let mut best_sq = (0usize, 1usize);
    let mut best_score = f32::NEG_INFINITY;

    for u in 0..n {
        if u == c_src || u == c_dst {
            continue;
        }
        let pu = graph.nodes[u].position;
        let du_c = pu.distance(c_src_pos).min(pu.distance(c_dst_pos));

        for v in 0..n {
            if v == u || v == c_src || v == c_dst {
                continue;
            }
            let hops = all_dists[v][u];
            if hops == u32::MAX {
                continue;
            }
            let pv = graph.nodes[v].position;
            let dv_c = pv.distance(c_src_pos).min(pv.distance(c_dst_pos));
            let min_c_sep = du_c.min(dv_c);
            let euclid = pu.distance(pv);

            // Strongly prefer nodes at least 85m away from Circle endpoints so 70x70 pads
            // never crowd around the same junction, and lightly favor perimeter Train Stations.
            let crowd_penalty = if min_c_sep < 85.0 {
                (85.0 - min_c_sep) * 28.0
            } else {
                0.0
            };
            let station_perimeter_bonus = if !graph.nodes[v].expansion_stubs.is_empty() {
                45.0
            } else {
                0.0
            };

            let score = hops as f32 * 1000.0 + euclid + 0.45 * min_c_sep + station_perimeter_bonus
                - crowd_penalty;
            if score > best_score {
                best_score = score;
                best_sq = (u, v);
            }
        }
    }

    (c_src, c_dst, best_sq.0, best_sq.1)
}

/// Searches around `host_node` for an oriented facility pad center and driveway clear of all
/// roads, off-map stubs, intersection nodes, and previously placed facility pads.
fn find_clear_facility_center(
    graph: &RoadGraph,
    host_node: NodeId,
    block_size: f32,
    prefer_host_above: bool,
    placed_pads: &[(Vec2, f32, NodeId)],
) -> Vec2 {
    let host = &graph.nodes[host_node];
    let host_pos = host.position;
    let host_r = host.radius;

    let mut centroid = Vec2::ZERO;
    for node in &graph.nodes {
        centroid += node.position;
    }
    centroid /= graph.nodes.len().max(1) as f32;

    let mut outward = (host_pos - centroid).normalize_or_zero();
    if outward.length_squared() < 0.25 {
        outward = if prefer_host_above {
            Vec2::new(-0.7, -0.7)
        } else {
            Vec2::new(0.7, 0.7)
        };
    }
    let prefer_dir = if prefer_host_above {
        Vec2::Y
    } else {
        Vec2::NEG_Y
    };

    let mut host_arm_dirs: Vec<Vec2> = host
        .outgoing_roads
        .iter()
        .map(|&rid| graph.edges[rid].spline.sample_at_distance(0.5).tangent)
        .collect();
    for &sid in &host.expansion_stubs {
        host_arm_dirs.push(graph.expansion_stubs[sid].spline.sample_at_distance(0.5).tangent);
    }
    let min_arm_cos = 40.0f32.to_radians().cos();

    // Pre-sample undirected road & expansion-stub polylines for fast clearance checks.
    let mut road_polylines: Vec<(NodeId, NodeId, Vec<Vec2>, f32)> = Vec::new();
    for edge in &graph.edges {
        if edge.start_node < edge.end_node {
            let pts: Vec<Vec2> = (0..=12)
                .map(|i| edge.spline.sample_at_t(i as f32 / 12.0).position)
                .collect();
            road_polylines.push((edge.start_node, edge.end_node, pts, edge.total_width()));
        }
    }
    for stub in &graph.expansion_stubs {
        let pts: Vec<Vec2> = (0..=10)
            .map(|i| stub.spline.sample_at_t(i as f32 / 10.0).position)
            .collect();
        road_polylines.push((stub.node_id, stub.node_id, pts, stub.total_width()));
    }

    let half = block_size * 0.5;
    let is_pad_and_driveway_clear = |center: Vec2, dir: Vec2| -> bool {
        if host_arm_dirs.iter().any(|&a| a.dot(dir) > min_arm_cos) {
            return false;
        }

        let right = Vec2::new(-dir.y, dir.x);
        for &(oc, osize, o_host) in placed_pads {
            let min_sep = (half + osize * 0.5) * 1.42 + 12.0;
            if center.distance_squared(oc) < min_sep * min_sep {
                return false;
            }
            let o_gate = oc - (oc - graph.nodes[o_host].position).normalize_or_zero() * (osize * 0.5);
            if point_segment_dist_sq(center, graph.nodes[o_host].position, o_gate)
                < (half * 1.42 + 8.0).powi(2)
            {
                return false;
            }
        }

        // Check rotated compound perimeter & interior points against all nodes & roads/stubs.
        for gx in [-1.0f32, -0.5, 0.0, 0.5, 1.0] {
            for gy in [-1.0f32, -0.5, 0.0, 0.5, 1.0] {
                let pt = center + dir * (gx * half) + right * (gy * half);
                for node in &graph.nodes {
                    let potential_r = node
                        .radius
                        .max(crate::road_graph::roundabout_outer_radius(node.base_radius));
                    let min_r = (node.radius + 8.0).max(potential_r + 3.0);
                    if pt.distance_squared(node.position) < min_r * min_r {
                        return false;
                    }
                }
                for (_, _, pts, road_w) in &road_polylines {
                    let min_r = *road_w + 5.8;
                    let min_r_sq = min_r * min_r;
                    if pts
                        .windows(2)
                        .any(|seg| point_segment_dist_sq(pt, seg[0], seg[1]) < min_r_sq)
                    {
                        return false;
                    }
                }
            }
        }

        // Check driveway segment outside host_node's immediate apron.
        let gate_pos = center - dir * half;
        let dw_start = host_pos + dir * (host_r + 12.0);
        if dw_start.distance_squared(gate_pos) > 1.0 {
            for (nid, node) in graph.nodes.iter().enumerate() {
                if nid == host_node {
                    continue;
                }
                let potential_r = node
                    .radius
                    .max(crate::road_graph::roundabout_outer_radius(node.base_radius));
                let min_r = (node.radius + 9.0).max(potential_r + 3.5);
                if point_segment_dist_sq(node.position, dw_start, gate_pos) < min_r * min_r {
                    return false;
                }
            }
            for (ea, eb, pts, road_w) in &road_polylines {
                let touches_host = *ea == host_node || *eb == host_node;
                let min_r = *road_w + 6.5;
                let min_r_sq = min_r * min_r;
                for seg in pts.windows(2) {
                    let mid = (seg[0] + seg[1]) * 0.5;
                    if touches_host && mid.distance(host_pos) < host_r + 11.0 {
                        continue;
                    }
                    if point_segment_dist_sq(mid, dw_start, gate_pos) < min_r_sq
                        || point_segment_dist_sq(seg[0], dw_start, gate_pos) < min_r_sq
                        || point_segment_dist_sq(seg[1], dw_start, gate_pos) < min_r_sq
                    {
                        return false;
                    }
                }
            }
        }

        true
    };

    for &dist in &[64.0f32, 74.0, 86.0, 100.0, 116.0, 134.0, 154.0, 176.0] {
        let mut best_candidate: Option<(Vec2, f32)> = None;
        for step in 0..32 {
            let angle = (step as f32 / 32.0) * std::f32::consts::TAU;
            let dir = Vec2::new(angle.cos(), angle.sin());
            let candidate = host_pos + dir * dist;
            if is_pad_and_driveway_clear(candidate, dir) {
                let ortho_bonus = (1.0 - dir.dot(host.signal_basis).abs()) * 10.0;
                let score = dir.dot(outward) * 40.0
                    + dir.dot(prefer_dir) * 14.0
                    + ortho_bonus
                    - dist * 0.25;
                if best_candidate.is_none_or(|(_, bs)| score > bs) {
                    best_candidate = Some((candidate, score));
                }
            }
        }
        if let Some((pos, _)) = best_candidate {
            return pos;
        }
    }

    host_pos + outward * 96.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::road_graph::hash_seed;

    #[test]
    fn farm_produces_circles_at_configured_rate_up_to_cap() {
        let graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut world = LogisticsWorld::new_farm_and_market(&graph);
        world.facilities[world.source_id].inventory = 0;
        world.facilities[world.source_id].total_produced = 0;
        world.facilities[world.source_id].production_rate = 2.0;
        world.facilities[world.source_id].max_inventory = 10;

        let dt = 1.0 / 60.0;
        for _ in 0..180 {
            world.update(&graph, dt);
        }
        assert_eq!(world.source().inventory, 6);
        assert_eq!(world.source().total_produced, 6);

        for _ in 0..300 {
            world.update(&graph, dt);
        }
        assert_eq!(world.source().inventory, 10);
        assert_eq!(world.source().total_produced, 10);
    }

    #[test]
    fn market_accepts_items_without_inventory_and_tracks_10s_delivery_rate() {
        let graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut world = LogisticsWorld::new_farm_and_market(&graph);
        let dest_id = world.dest_id;
        let start_credits = world.credits;

        assert_eq!(world.destination().inventory, 0);
        assert_eq!(world.destination().max_inventory, 0);

        // Deliver 5 circles during the first 10-second window.
        for _ in 0..5 {
            world.deliver_item_to(dest_id);
        }
        assert_eq!(world.destination().total_delivered, 5);
        assert_eq!(world.destination().inventory, 0);
        assert_eq!(world.destination().max_inventory, 0);
        assert_eq!(world.credits, start_credits + 5 * BASE_CIRCLE_PAYOUT);
        // Rate hasn't recalculated yet before the 10s boundary.
        assert_eq!(world.delivery_rate.circles_per_minute, 0.0);

        // Advance 9.9 seconds -> still inside first 10s window.
        let dt = 1.0 / 60.0;
        for _ in 0..594 {
            world.update(&graph, dt);
        }
        assert_eq!(world.delivery_rate.completed_windows, 0);

        // Cross the 10s boundary -> 5 circles in 10s = 30.0 circles/min.
        for _ in 0..10 {
            world.update(&graph, dt);
        }
        assert_eq!(world.delivery_rate.completed_windows, 1);
        assert!((world.delivery_rate.circles_per_minute - 30.0).abs() < 1e-4);
        assert_eq!(world.delivery_rate.current_window_count, 0);

        // Second 10s window with 2 deliveries -> 12.0 circles/min.
        world.deliver_item_to(dest_id);
        world.deliver_item_to(dest_id);
        for _ in 0..600 {
            world.update(&graph, dt);
        }
        assert_eq!(world.delivery_rate.completed_windows, 2);
        assert!((world.delivery_rate.circles_per_minute - 12.0).abs() < 1e-4);
    }

    #[test]
    fn buying_node_upgrades_applies_effects_and_expands_bays() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut world = LogisticsWorld::new_farm_and_market(&graph);
        world.credits = 1000;

        let src = world.source_id;
        let dst = world.dest_id;
        let old_rate = world.source().production_rate;
        assert_eq!(world.source().bays.len(), 1);
        assert_eq!(world.destination().bays.len(), 1);
        let rev_before = graph.geometry_revision;

        assert!(world.buy_upgrade(src, NodeUpgradeKind::ProductionSpeed, &mut graph));
        assert!((world.source().production_rate - (old_rate + 0.50)).abs() < 1e-4);

        assert!(world.buy_upgrade(src, NodeUpgradeKind::AddBay, &mut graph));
        assert_eq!(world.source().bays.len(), 2);
        assert_ne!(graph.geometry_revision, rev_before);

        assert!(world.buy_upgrade(dst, NodeUpgradeKind::SalePayout, &mut graph));
        assert_eq!(world.payout_per_circle, BASE_CIRCLE_PAYOUT + 5);

        // Picking the facility building resolves the facility ID, while its host road node
        // and approach driveway remain separate from the building.
        assert_eq!(
            world.pick_facility(&graph, world.source().block_center),
            Some(src)
        );
        assert_eq!(
            world.pick_facility(&graph, graph.nodes[world.destination().host_node].position),
            None
        );
    }

    #[test]
    fn host_intersections_are_separate_from_buildings_and_selectable_across_rules() {
        for i in 0..40u64 {
            let seed_name = format!("seed-{i}");
            let mut graph = RoadGraph::new_organic(hash_seed(&seed_name), 1);
            let world = LogisticsWorld::new_city(&graph);

            for fac in &world.facilities {
                let host_id = fac.host_node;
                assert_eq!(world.pick_facility(&graph, fac.block_center), Some(fac.id));

                // Host intersection center and edge remain pickable as an intersection, not a facility.
                let host_pos = graph.nodes[host_id].position;
                assert_eq!(world.pick_facility(&graph, host_pos), None);
                assert_eq!(graph.pick_intersection(host_pos), Some(host_id));

                let rim_pos = host_pos + fac.fwd() * (graph.nodes[host_id].radius * 1.1);
                assert_eq!(world.pick_facility(&graph, rim_pos), None);
                assert_eq!(graph.pick_intersection(rim_pos), Some(host_id));

                // Verify that when a true 2-road host node becomes a TrafficLight, the driveway
                // gets its own signal phase distinct from the through-road.
                if graph.nodes[host_id].connected_road_count() == 2 {
                    let node = &graph.nodes[host_id];
                    let dw_axis = node.axis_for_approach(-fac.fwd());
                    for &rid in &node.incoming_roads {
                        let e = &graph.edges[rid];
                        let dir = e
                            .spline
                            .sample_at_distance(e.stop_line_distance(node.radius))
                            .tangent;
                        let road_axis = node.axis_for_approach(dir);
                        assert_ne!(
                            dw_axis, road_axis,
                            "Seed {seed_name} node {host_id}: driveway axis matches 2-way road axis"
                        );
                    }
                }

                // Cycling all rules (including Roundabout expansion) keeps host node independent.
                for _ in 0..4 {
                    assert!(graph.cycle_intersection_rule(host_id).is_some());
                    assert_eq!(world.pick_facility(&graph, host_pos), None);
                    assert_eq!(graph.pick_intersection(host_pos), Some(host_id));
                    let expanded_rim =
                        host_pos + fac.fwd() * (graph.nodes[host_id].radius * 1.1);
                    assert_eq!(world.pick_facility(&graph, expanded_rim), None);
                    assert_eq!(graph.pick_intersection(expanded_rim), Some(host_id));
                }
            }
        }
    }

    #[test]
    fn shortest_path_distance_field_matches_4x4_manhattan_grid() {
        let graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let world = LogisticsWorld::new_farm_and_market(&graph);
        assert_eq!(world.destination().distances_to_host[0], 6);
        assert_eq!(world.destination().distances_to_host[15], 0);
        assert_eq!(world.source().distances_to_host[15], 6);
        assert_eq!(world.source().distances_to_host[0], 0);
    }

    #[test]
    fn procedural_farm_and_market_place_cleanly_without_overlap() {
        for seed_name in ["harbor-7", "tokyo-99", "river-42", "delta-1"] {
            let graph = RoadGraph::new_organic(hash_seed(seed_name), 1);
            let world = LogisticsWorld::new_farm_and_market(&graph);
            let farm = world.source();
            let market = world.destination();

            assert_ne!(farm.host_node, market.host_node);
            assert_ne!(farm.distances_to_host[market.host_node], u32::MAX);
            assert_ne!(market.distances_to_host[farm.host_node], u32::MAX);
            assert!(
                farm.block_center.distance(market.block_center) > farm.block_size + 10.0,
                "Farm and Market pads overlap on seed {seed_name}"
            );
        }
    }

    #[test]
    fn city_world_places_circle_and_square_facilities_without_overlap_and_tracks_squares() {
        for seed_name in ["harbor-7", "tokyo-99", "river-42", "delta-1", "cedar-42"] {
            let mut graph = RoadGraph::new_organic(hash_seed(seed_name), 1);
            let mut world = LogisticsWorld::new_city(&graph);
            assert_eq!(world.facilities.len(), 4);
            assert_eq!(world.routes.len(), 2);

            let sq_farm_id = world.square_source_id.unwrap();
            let station_id = world.square_dest_id.unwrap();
            let sq_farm = &world.facilities[sq_farm_id];
            let station = &world.facilities[station_id];
            assert_eq!(sq_farm.name, "Square Farm");
            assert_eq!(sq_farm.commodity, CommodityKind::Square);
            assert_eq!(station.name, "Train Station");
            assert_eq!(station.commodity, CommodityKind::Square);
            assert_eq!(station.kind, FacilityKind::Destination);

            // All 4 host nodes are distinct and mutually reachable; no two pads overlap.
            let mut hosts = Vec::new();
            for (i, fi) in world.facilities.iter().enumerate() {
                assert!(!hosts.contains(&fi.host_node));
                hosts.push(fi.host_node);
                for (j, fj) in world.facilities.iter().enumerate() {
                    if i < j {
                        let sep = fi.block_size * 0.5 + fj.block_size * 0.5 + 10.0;
                        let dx = (fi.block_center.x - fj.block_center.x).abs();
                        let dy = (fi.block_center.y - fj.block_center.y).abs();
                        assert!(
                            dx >= sep || dy >= sep,
                            "Facilities {} and {} overlap on seed {seed_name}",
                            fi.name,
                            fj.name
                        );
                    }
                }
            }
            assert_ne!(sq_farm.distances_to_host[station.host_node], u32::MAX);
            assert_ne!(station.distances_to_host[sq_farm.host_node], u32::MAX);

            // Delivering squares to Train Station pays square payout and advances square_delivery_rate.
            let credits_before = world.credits;
            world.deliver_item_to(station_id);
            assert_eq!(world.credits, credits_before + BASE_SQUARE_PAYOUT);
            assert_eq!(world.facilities[station_id].total_delivered, 1);
            assert_eq!(world.square_delivery_rate.current_window_count, 1);
            assert_eq!(world.delivery_rate.current_window_count, 0);

            world.credits = 500;
            assert!(world.buy_upgrade(station_id, NodeUpgradeKind::SalePayout, &mut graph));
            assert_eq!(world.payout_per_square, BASE_SQUARE_PAYOUT + 5);
        }
    }

    #[test]
    fn default_storage_starts_at_four_and_upgrades_across_configurable_levels() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut world = LogisticsWorld::new_farm_and_market(&graph);
        world.credits = 5000;
        let src = world.source_id;
        let dst = world.dest_id;

        // Default Level 1 capacity is 4 and base speeds are half of original (1.10/s & 1.25/s).
        assert_eq!(world.source().max_inventory, 4);
        assert_eq!(world.source().inventory, 4);
        assert!((world.source().transfer_rate - 1.10).abs() < 1e-5);
        assert!((world.destination().transfer_rate - 1.25).abs() < 1e-5);

        // Upgrade through Levels 2, 3, and 4 -> [8, 12, 16].
        assert!(world.buy_upgrade(src, NodeUpgradeKind::StorageCapacity, &mut graph));
        assert_eq!(world.source().max_inventory, 8);
        assert!(world.buy_upgrade(src, NodeUpgradeKind::StorageCapacity, &mut graph));
        assert_eq!(world.source().max_inventory, 12);
        assert!(world.buy_upgrade(src, NodeUpgradeKind::StorageCapacity, &mut graph));
        assert_eq!(world.source().max_inventory, 16);
        assert!(!world.buy_upgrade(src, NodeUpgradeKind::StorageCapacity, &mut graph));

        // Buy 1 loading & 1 unloading speed upgrade, then apply live Cheats overrides.
        assert!(world.buy_upgrade(src, NodeUpgradeKind::LoadingSpeed, &mut graph));
        assert!(world.buy_upgrade(dst, NodeUpgradeKind::UnloadingSpeed, &mut graph));
        assert!((world.source().transfer_rate - 1.60).abs() < 1e-5);
        assert!((world.destination().transfer_rate - 1.85).abs() < 1e-5);

        // Reconfigure Level 4 storage down to 3 and base speeds to 2.00 / 2.50 live.
        world.facilities[src].inventory = 10;
        world.apply_cheats_tuning([4, 8, 12, 3], DEFAULT_PRODUCTION_SPEEDS, 2.00, 2.50);
        assert_eq!(world.source().max_inventory, 3);
        assert_eq!(world.source().inventory, 3);
        assert!((world.source().transfer_rate - (2.00 + LOADING_SPEED_UPGRADE_STEP)).abs() < 1e-5);
        assert!(
            (world.destination().transfer_rate - (2.50 + UNLOADING_SPEED_UPGRADE_STEP)).abs()
                < 1e-5
        );
    }

    #[test]
    fn production_speed_upgrades_across_four_configurable_levels_for_all_farms() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut world = LogisticsWorld::new_city(&graph);
        world.credits = 5000;
        let circle_src = world.source_id;
        let square_src = world.square_source_id.unwrap();

        // Both Circle Farm and Square Farm start at Level 1 (1.15/s).
        assert!((world.facilities[circle_src].production_rate - 1.15).abs() < 1e-5);
        assert!((world.facilities[square_src].production_rate - 1.15).abs() < 1e-5);

        // Upgrade Circle Farm through Levels 2, 3, and 4 -> [1.65, 2.15, 2.65], capped at Level 4.
        assert!(world.buy_upgrade(circle_src, NodeUpgradeKind::ProductionSpeed, &mut graph));
        assert!((world.facilities[circle_src].production_rate - 1.65).abs() < 1e-5);
        assert!(world.buy_upgrade(circle_src, NodeUpgradeKind::ProductionSpeed, &mut graph));
        assert!((world.facilities[circle_src].production_rate - 2.15).abs() < 1e-5);
        assert!(world.buy_upgrade(circle_src, NodeUpgradeKind::ProductionSpeed, &mut graph));
        assert!((world.facilities[circle_src].production_rate - 2.65).abs() < 1e-5);
        assert!(!world.buy_upgrade(circle_src, NodeUpgradeKind::ProductionSpeed, &mut graph));

        let offer = world
            .upgrade_offers(circle_src)
            .into_iter()
            .find(|o| o.kind == NodeUpgradeKind::ProductionSpeed)
            .unwrap();
        assert_eq!(offer.level, 4);
        assert_eq!(offer.max_level, Some(4));
        assert!(offer.is_maxed());

        // Apply custom per-level speeds live: Square Farm (Level 1) gets index 0, Circle Farm (Level 4) gets index 3.
        world.apply_cheats_tuning(
            DEFAULT_STORAGE_CAPACITIES,
            [0.85, 1.50, 2.40, 4.25],
            DEFAULT_BASE_LOADING_SPEED,
            DEFAULT_BASE_UNLOADING_SPEED,
        );
        assert!((world.facilities[square_src].production_rate - 0.85).abs() < 1e-5);
        assert!((world.facilities[circle_src].production_rate - 4.25).abs() < 1e-5);
    }
}
