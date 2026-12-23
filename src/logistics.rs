//! Logistics facilities (Source Farms & Destination Markets), cargo commodities,
//! loading/unloading bays, smoothed per-minute delivery rate telemetry, progression goals,
//! node upgrades, and route definitions.

use macroquad::math::Vec2;

use crate::road_graph::{
    point_segment_dist_sq, BlockedFacilityZone, CompositeSpline1D, NodeId, RoadGraph, RoadId,
    Spline1D, SplineSample,
};

/// Deterministically selects which commodity chain leads Level 1 from `seed`.
pub fn starting_commodity_for_seed(seed: u64) -> CommodityKind {
    // Keep seed 0 (used by non-procedural grid test maps) starting with Circle.
    if seed == 0 {
        return CommodityKind::Circle;
    }
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    if (x & 1) == 0 {
        CommodityKind::Circle
    } else {
        CommodityKind::Square
    }
}

/// Canonical numbered Source facility name (e.g. `"Circle Farm 1"`, `"Square Farm 2"`).
pub fn source_facility_name(commodity: CommodityKind, index_one_based: usize) -> String {
    match commodity {
        CommodityKind::Circle => format!("Circle Farm {index_one_based}"),
        CommodityKind::Square => format!("Square Farm {index_one_based}"),
    }
}

/// Canonical Destination facility name for a commodity chain.
pub fn destination_facility_name(commodity: CommodityKind) -> &'static str {
    match commodity {
        CommodityKind::Circle => "Circle Market",
        CommodityKind::Square => "Train Station",
    }
}

/// Unique index of a [`LogisticsFacility`] inside [`LogisticsWorld::facilities`].
pub type FacilityId = usize;
/// Unique index of a [`LogisticsRoute`] inside [`LogisticsWorld::routes`].
pub type RouteId = usize;

/// Standardized timeout (seconds) for:
/// 1. Waiting at a Source bay before dispatching with partial/empty load.
/// 2. Waiting at a Destination bay when a truck arrives with zero cargo.
pub const BAY_TIMEOUT_SECONDS: f32 = 10.0;

/// Primary exponential time constant (seconds) for smoothing discrete truck delivery bursts.
pub const DELIVERY_RATE_PRIMARY_TAU_SECONDS: f32 = 60.0;
/// Secondary smoothing time constant (seconds) producing a ripple-free per-minute readout.
pub const DELIVERY_RATE_SMOOTH_TAU_SECONDS: f32 = 30.0;

/// Minimum configurable per-minute delivery rate target for any progression goal tier.
pub const MIN_GOAL_RATE: f32 = 0.0;
/// Maximum configurable per-minute delivery rate target for any progression goal tier.
pub const MAX_GOAL_RATE: f32 = 100.0;

/// Maximum number of region expansions across the 4 world levels (Level 1 -> 2 -> 3 -> 4).
pub const MAX_MAP_EXPANSIONS: u32 = 3;

/// Default multi-tier progression goals (Goals 1-4): starts at 3 items/min of the starting
/// commodity and scales up, introducing the second commodity chain at Level 3.
pub const DEFAULT_PROGRESSION_GOALS: [ProgressionGoal; 4] = [
    ProgressionGoal {
        circles_per_minute: 3.0,
        squares_per_minute: 0.0,
    },
    ProgressionGoal {
        circles_per_minute: 6.0,
        squares_per_minute: 0.0,
    },
    ProgressionGoal {
        circles_per_minute: 9.0,
        squares_per_minute: 3.0,
    },
    ProgressionGoal {
        circles_per_minute: 12.0,
        squares_per_minute: 6.0,
    },
];

/// Maps primary/secondary configurable goals (`DEFAULT_PROGRESSION_GOALS` convention where
/// `circles_per_minute` is the primary Level 1 commodity and `squares_per_minute` is the
/// secondary commodity) onto concrete Circle and Square delivery targets for `starting_commodity`.
pub fn goals_for_starting_commodity(
    goals: [ProgressionGoal; 4],
    starting_commodity: CommodityKind,
) -> [ProgressionGoal; 4] {
    match starting_commodity {
        CommodityKind::Circle => goals.map(ProgressionGoal::clamped),
        CommodityKind::Square => goals.map(|g| {
            ProgressionGoal {
                circles_per_minute: g.squares_per_minute,
                squares_per_minute: g.circles_per_minute,
            }
            .clamped()
        }),
    }
}

/// Returns the default 4-tier progression goals aligned to `starting_commodity`.
pub fn default_goals_for(starting_commodity: CommodityKind) -> [ProgressionGoal; 4] {
    goals_for_starting_commodity(DEFAULT_PROGRESSION_GOALS, starting_commodity)
}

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
    pub fn opposite(self) -> Self {
        match self {
            CommodityKind::Circle => CommodityKind::Square,
            CommodityKind::Square => CommodityKind::Circle,
        }
    }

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

/// Tracks destination delivery throughput (items per minute) using a two-stage continuous
/// exponential moving average (~60s-90s response) so batch truck unloadings converge cleanly
/// to the true per-minute delivery rate without spiking or dropping to zero between round trips.
#[derive(Clone, Copy, Debug)]
pub struct DeliveryRateTracker {
    /// Primary leaky-integrator time constant (seconds).
    pub primary_tau_seconds: f32,
    /// Secondary smoothing filter time constant (seconds).
    pub smoothing_tau_seconds: f32,
    /// First-stage impulse-filtered rate (items/minute).
    pub fast_rate: f32,
    /// Smoothed delivery throughput in items/minute.
    pub circles_per_minute: f32,
    /// Total items recorded by this tracker.
    pub total_recorded: u64,
}

impl Default for DeliveryRateTracker {
    fn default() -> Self {
        Self::new(
            DELIVERY_RATE_PRIMARY_TAU_SECONDS,
            DELIVERY_RATE_SMOOTH_TAU_SECONDS,
        )
    }
}

impl DeliveryRateTracker {
    pub fn new(primary_tau_seconds: f32, smoothing_tau_seconds: f32) -> Self {
        Self {
            primary_tau_seconds: primary_tau_seconds.max(1.0),
            smoothing_tau_seconds: smoothing_tau_seconds.max(0.5),
            fast_rate: 0.0,
            circles_per_minute: 0.0,
            total_recorded: 0,
        }
    }

    /// Reconstructs a smoothed tracker pre-seeded at `steady_rate_per_min` (e.g. legacy save migration).
    pub fn from_steady_rate(steady_rate_per_min: f32) -> Self {
        let rate = if steady_rate_per_min.is_finite() && steady_rate_per_min > 0.0 {
            steady_rate_per_min
        } else {
            0.0
        };
        Self {
            primary_tau_seconds: DELIVERY_RATE_PRIMARY_TAU_SECONDS,
            smoothing_tau_seconds: DELIVERY_RATE_SMOOTH_TAU_SECONDS,
            fast_rate: rate,
            circles_per_minute: rate,
            total_recorded: 0,
        }
    }

    /// Records `count` delivered items into the smoothed per-minute estimator.
    pub fn record_delivery(&mut self, count: u32) {
        if count == 0 {
            return;
        }
        self.total_recorded = self.total_recorded.saturating_add(count as u64);
        self.fast_rate += count as f32 * (60.0 / self.primary_tau_seconds.max(1.0));
    }

    /// Advances the two-stage exponential moving average by `dt` simulated seconds.
    pub fn update(&mut self, dt: f32) {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }
        let tau1 = self.primary_tau_seconds.max(1.0);
        let tau2 = self.smoothing_tau_seconds.max(0.5);
        let d1 = (-dt / tau1).exp();
        self.fast_rate *= d1;
        let d2 = (-dt / tau2).exp();
        let alpha2 = -(-dt / tau2).exp_m1();
        self.circles_per_minute = (self.circles_per_minute * d2 + self.fast_rate * alpha2).max(0.0);
    }
}

/// Target delivery throughput (items/minute) required to complete a single progression goal tier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProgressionGoal {
    pub circles_per_minute: f32,
    pub squares_per_minute: f32,
}

impl ProgressionGoal {
    pub fn clamped(self) -> Self {
        let clamp_rate = |v: f32| {
            if v.is_finite() {
                v.clamp(MIN_GOAL_RATE, MAX_GOAL_RATE)
            } else {
                MIN_GOAL_RATE
            }
        };
        Self {
            circles_per_minute: clamp_rate(self.circles_per_minute),
            squares_per_minute: clamp_rate(self.squares_per_minute),
        }
    }

    #[inline]
    pub fn is_met(&self, circle_rate: f32, square_rate: f32) -> bool {
        let c_ok = self.circles_per_minute <= 0.0 || circle_rate + 1e-4 >= self.circles_per_minute;
        let s_ok = self.squares_per_minute <= 0.0 || square_rate + 1e-4 >= self.squares_per_minute;
        c_ok && s_ok
    }

    /// Normalized `[0..1]` completion progress toward this goal across required commodities.
    pub fn progress(&self, circle_rate: f32, square_rate: f32) -> f32 {
        let c_req = self.circles_per_minute > 0.0;
        let s_req = self.squares_per_minute > 0.0;
        let c_frac = if c_req {
            (circle_rate / self.circles_per_minute).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let s_frac = if s_req {
            (square_rate / self.squares_per_minute).clamp(0.0, 1.0)
        } else {
            1.0
        };
        match (c_req, s_req) {
            (true, true) => c_frac.min(s_frac),
            (true, false) => c_frac,
            (false, true) => s_frac,
            (false, false) => 1.0,
        }
    }
}

/// Event emitted whenever a progression goal tier is reached.
/// Reaching Levels 1-3 unlocks map expansion; reaching Level 4 completes all progression goals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoalCompletedEvent {
    pub goal_index: usize,
    pub goal_number: usize,
    pub goal: ProgressionGoal,
    pub circle_rate: f32,
    pub square_rate: f32,
}

/// Describes what a specific map expansion step (Level 1->2, 2->3, or 3->4) adds to the world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpansionStepKind {
    /// Level 1 -> Level 2: adds a 3rd Source for the starting commodity and unlocks all intersection rules.
    PrimaryThirdSource(CommodityKind),
    /// Level 2 -> Level 3: introduces the 2nd commodity chain (1 Source + 1 Destination).
    SecondaryChain(CommodityKind),
    /// Level 3 -> Level 4: adds a 2nd Source for the 2nd commodity.
    SecondarySecondSource(CommodityKind),
}

/// Summary of everything unlocked when the player presses Expand Map to advance a world level.
#[derive(Clone, Debug, PartialEq)]
pub struct LevelUnlockSummary {
    pub previous_level: u32,
    pub new_level: u32,
    pub previous_goal: ProgressionGoal,
    pub new_goal: ProgressionGoal,
    pub unlocked_intersections: bool,
    pub new_commodity: Option<CommodityKind>,
    pub added_facilities: Vec<(String, FacilityKind, CommodityKind)>,
    pub added_routes: Vec<String>,
    pub new_nodes_count: usize,
    pub new_roads_count: usize,
}

/// Tracks multi-tier progression goals (`Goal 1-4`) tied to world expansion levels.
/// Goals 1-3 unlock map expansion when met and only advance `current_goal_index` once
/// the player expands the map; Goal 4 completes all tiers.
#[derive(Clone, Debug)]
pub struct GoalProgression {
    pub goals: [ProgressionGoal; 4],
    pub completed: [bool; 4],
    pub current_goal_index: usize,
    pub pending_events: Vec<GoalCompletedEvent>,
}

impl Default for GoalProgression {
    fn default() -> Self {
        Self::new(DEFAULT_PROGRESSION_GOALS)
    }
}

impl GoalProgression {
    pub fn new(goals: [ProgressionGoal; 4]) -> Self {
        Self {
            goals: goals.map(ProgressionGoal::clamped),
            completed: [false; 4],
            current_goal_index: 0,
            pending_events: Vec::new(),
        }
    }

    pub fn set_goals(&mut self, goals: [ProgressionGoal; 4]) {
        self.goals = goals.map(ProgressionGoal::clamped);
    }

    #[allow(dead_code)]
    pub fn reset_progress(&mut self) {
        self.completed = [false; 4];
        self.current_goal_index = 0;
        self.pending_events.clear();
    }

    /// Resets goal progress while preserving alignment with the current `expansion_count` (0..=3).
    pub fn reset_for_expansion_count(&mut self, expansion_count: u32) {
        let level_idx = (expansion_count as usize).min(self.goals.len() - 1);
        for (i, slot) in self.completed.iter_mut().enumerate() {
            *slot = i < level_idx;
        }
        self.current_goal_index = level_idx;
        self.pending_events.clear();
    }

    /// Advances the active goal tier after the map expands to `expansion_count` (1..=3).
    pub fn advance_to_expansion(&mut self, expansion_count: u32) {
        let next_idx = (expansion_count as usize).min(self.goals.len() - 1);
        for i in 0..next_idx {
            self.completed[i] = true;
        }
        self.current_goal_index = next_idx;
        self.pending_events.clear();
    }

    #[inline]
    pub fn active_goal(&self) -> Option<(usize, ProgressionGoal)> {
        self.goals
            .get(self.current_goal_index)
            .copied()
            .map(|g| (self.current_goal_index, g))
    }

    #[allow(dead_code)]
    #[inline]
    pub fn is_current_goal_completed(&self) -> bool {
        self.completed
            .get(self.current_goal_index)
            .copied()
            .unwrap_or(true)
    }

    #[allow(dead_code)]
    #[inline]
    pub fn completed_count(&self) -> usize {
        self.completed.iter().filter(|&&done| done).count()
    }

    #[inline]
    pub fn all_completed(&self) -> bool {
        self.current_goal_index >= self.goals.len()
    }

    /// Evaluates the active goal tier against current smoothed delivery rates.
    /// When Goals 1-3 are reached, marks `completed[idx] = true` and emits a [`GoalCompletedEvent`]
    /// to unlock map expansion without advancing `current_goal_index` until expansion occurs.
    /// Reaching Goal 4 completes all progression tiers.
    pub fn evaluate(&mut self, circle_rate: f32, square_rate: f32) {
        let idx = self.current_goal_index;
        if idx >= self.goals.len() {
            return;
        }
        let goal = self.goals[idx];
        if !self.completed[idx] && goal.is_met(circle_rate, square_rate) {
            self.completed[idx] = true;
            self.pending_events.push(GoalCompletedEvent {
                goal_index: idx,
                goal_number: idx + 1,
                goal,
                circle_rate,
                square_rate,
            });
            if idx + 1 == self.goals.len() {
                self.current_goal_index = self.goals.len();
            }
        }
    }

    pub fn drain_events(&mut self) -> Vec<GoalCompletedEvent> {
        std::mem::take(&mut self.pending_events)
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

/// Directional leg of a Source <-> Destination logistics route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteDirection {
    /// Outbound haul from `route.source_id` to `route.dest_id`.
    ToDestination,
    /// Return haul from `route.dest_id` back to `route.source_id`.
    ToSource,
}

/// Licensed delivery truck tiers with increasing cargo capacity and chassis dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TruckType {
    /// Default starting truck holding 2 items.
    Light = 0,
    /// Second truck tier holding 4 items.
    Medium = 1,
    /// Third truck tier holding 6 items.
    Heavy = 2,
}

impl TruckType {
    pub const COUNT: usize = 3;
    pub const DEFAULT: Self = Self::Light;
    pub const ALL: [Self; Self::COUNT] = [Self::Light, Self::Medium, Self::Heavy];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Light => "light",
            Self::Medium => "medium",
            Self::Heavy => "heavy",
        }
    }

    #[inline]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "light" => Some(Self::Light),
            "medium" => Some(Self::Medium),
            "heavy" => Some(Self::Heavy),
            _ => None,
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Light => "Light Truck",
            Self::Medium => "Box Truck",
            Self::Heavy => "Heavy Truck",
        }
    }

    #[inline]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Light => "Light",
            Self::Medium => "Box",
            Self::Heavy => "Heavy",
        }
    }

    #[inline]
    pub const fn capacity(self) -> u32 {
        match self {
            Self::Light => 2,
            Self::Medium => 4,
            Self::Heavy => 6,
        }
    }

    /// Number of discrete 2-item cargo beds articulated behind the tractor cab.
    #[inline]
    pub const fn cargo_beds(self) -> usize {
        match self {
            Self::Light => 1,
            Self::Medium => 2,
            Self::Heavy => 3,
        }
    }

    #[inline]
    pub const fn license_cost(self) -> u64 {
        match self {
            Self::Light => 0,
            Self::Medium => 120,
            Self::Heavy => 300,
        }
    }

    #[inline]
    pub const fn cost_multiplier(self) -> f32 {
        match self {
            Self::Light => 1.0,
            Self::Medium => 1.6,
            Self::Heavy => 2.4,
        }
    }

    pub const CAB_LENGTH: f32 = 2.4;
    pub const BED_LENGTH: f32 = 3.0;
    pub const HITCH_GAP: f32 = 0.45;

    /// Returns `(cab_center_offset, bed_center_offsets, hitch_center_offsets)` relative to the
    /// vehicle's logical midpoint (`+` forward toward cab nose, `-` backward toward last trailer).
    #[inline]
    pub fn segment_offsets(self) -> (f32, Vec<f32>, Vec<f32>) {
        let beds = self.cargo_beds();
        let half_len = self.length() * 0.5;
        let cab_offset = half_len - Self::CAB_LENGTH * 0.5;
        let mut bed_offsets = Vec::with_capacity(beds);
        let mut hitch_offsets = Vec::with_capacity(beds);
        for b in 0..beds {
            let bed_front = half_len
                - Self::CAB_LENGTH
                - (b as f32 + 1.0) * Self::HITCH_GAP
                - (b as f32) * Self::BED_LENGTH;
            hitch_offsets.push(bed_front + Self::HITCH_GAP * 0.5);
            bed_offsets.push(bed_front - Self::BED_LENGTH * 0.5);
        }
        (cab_offset, bed_offsets, hitch_offsets)
    }

    #[inline]
    pub const fn length(self) -> f32 {
        Self::CAB_LENGTH
            + (self.cargo_beds() as f32) * (Self::HITCH_GAP + Self::BED_LENGTH)
    }

    #[inline]
    pub const fn width(self) -> f32 {
        match self {
            Self::Light => 2.25,
            Self::Medium => 2.45,
            Self::Heavy => 2.60,
        }
    }

    #[inline]
    pub const fn chassis_color(self) -> [f32; 4] {
        match self {
            Self::Light => [0.95, 0.96, 0.98, 1.0],
            Self::Medium => [0.84, 0.93, 1.0, 1.0],
            Self::Heavy => [0.98, 0.90, 0.70, 1.0],
        }
    }

    #[inline]
    pub const fn accent_rgba(self) -> [f32; 4] {
        match self {
            Self::Light => [0.66, 0.80, 0.94, 1.0],
            Self::Medium => [0.36, 0.78, 0.98, 1.0],
            Self::Heavy => [0.98, 0.76, 0.24, 1.0],
        }
    }
}

/// A logistics route linking a Source facility to a Destination facility.
#[derive(Clone, Debug)]
pub struct LogisticsRoute {
    pub id: RouteId,
    pub name: String,
    pub source_id: FacilityId,
    pub dest_id: FacilityId,
    pub commodity: CommodityKind,
    pub base_truck_cost: u64,
    pub trucks_purchased: u32,
    /// Uniform truck type currently assigned to all trucks on this route.
    pub truck_type: TruckType,
    /// Single ordered directed road path from `source_id` to `dest_id`.
    pub to_dest_path: Vec<RoadId>,
    /// Single ordered directed road path from `dest_id` back to `source_id`.
    pub to_source_path: Vec<RoadId>,
    /// True if `to_dest_path` was manually configured by the player.
    pub to_dest_custom: bool,
    /// True if `to_source_path` was manually configured by the player.
    pub to_source_custom: bool,
}

impl LogisticsRoute {
    /// Base per-truck cost for `kind` on this route, rounded cleanly to `$5` increments.
    pub fn unit_base_cost(&self, kind: TruckType) -> u64 {
        let raw = self.base_truck_cost as f32 * kind.cost_multiplier();
        ((raw / 5.0).round() as u64 * 5).max(self.base_truck_cost)
    }

    /// Cost to add the next delivery truck of `kind` to this route.
    pub fn next_truck_cost_for(&self, kind: TruckType) -> u64 {
        scaled_cost(self.unit_base_cost(kind), self.trucks_purchased, 1.35)
    }

    /// Cost to add the next delivery truck of the route's current uniform type.
    pub fn next_truck_cost(&self) -> u64 {
        self.next_truck_cost_for(self.truck_type)
    }

    /// Cost per existing truck to upgrade this route from `self.truck_type` to `to_type`.
    pub fn upgrade_per_truck_cost(&self, to_type: TruckType) -> u64 {
        if to_type <= self.truck_type {
            0
        } else {
            self.unit_base_cost(to_type)
                .saturating_sub(self.unit_base_cost(self.truck_type))
        }
    }

    /// Total cost to upgrade all `active_trucks` currently on this route to `to_type`.
    pub fn upgrade_all_trucks_cost(&self, active_trucks: usize, to_type: TruckType) -> u64 {
        self.upgrade_per_truck_cost(to_type)
            .saturating_mul(active_trucks as u64)
    }

    #[inline]
    pub fn path_for(&self, dir: RouteDirection) -> &[RoadId] {
        match dir {
            RouteDirection::ToDestination => &self.to_dest_path,
            RouteDirection::ToSource => &self.to_source_path,
        }
    }

    #[inline]
    pub fn is_custom(&self, dir: RouteDirection) -> bool {
        match dir {
            RouteDirection::ToDestination => self.to_dest_custom,
            RouteDirection::ToSource => self.to_source_custom,
        }
    }

    #[inline]
    pub fn endpoint_facilities(&self, dir: RouteDirection) -> (FacilityId, FacilityId) {
        match dir {
            RouteDirection::ToDestination => (self.source_id, self.dest_id),
            RouteDirection::ToSource => (self.dest_id, self.source_id),
        }
    }
}

/// Lateral lane centerline offset (meters) on the 2-lane facility access driveway.
pub const DRIVEWAY_LANE_OFFSET: f32 = 1.9;
/// Distance (meters) along the bay exit path before a departing truck releases its bay stall.
pub const BAY_STALL_EXIT_CLEARANCE: f32 = 8.5;

/// A newly purchased delivery truck waiting in a facility's spawn queue until a bay opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueuedTruckSpawn {
    pub source_id: FacilityId,
    pub dest_id: FacilityId,
    pub commodity: CommodityKind,
    pub truck_type: TruckType,
}

/// A logistics hub (Farm or Market) linked to a host [`IntersectionNode`] on the road graph.
#[derive(Clone, Debug)]
pub struct LogisticsFacility {
    pub id: FacilityId,
    pub name: String,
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
    /// FIFO queue of newly purchased trucks waiting to spawn once a bay opens at this facility.
    pub spawn_queue: Vec<QueuedTruckSpawn>,
    /// Fair alternation flag between `spawn_queue` and incoming driveway trucks when bays open.
    pub prefer_spawn_queue: bool,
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

    /// Number of newly purchased trucks waiting in this facility's spawn queue.
    #[inline]
    pub fn queued_spawn_count(&self) -> usize {
        self.spawn_queue.len()
    }

    /// Number of newly purchased trucks in this facility's spawn queue assigned to `(source_id, dest_id)`.
    pub fn queued_spawns_for_route(&self, source_id: FacilityId, dest_id: FacilityId) -> usize {
        self.spawn_queue
            .iter()
            .filter(|q| q.source_id == source_id && q.dest_id == dest_id)
            .count()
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

        let bay_x = -4.5f32;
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

        let aisle_x = 9.0f32;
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
                let pre_x = bay_x - 8.5;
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

            let p_out_stall = self.to_world(Vec2::new(bay_x + 5.5, bay_y));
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

/// Container holding all logistics facilities, routes, economy credits, smoothed delivery rates,
/// and multi-tier progression goals.
#[derive(Clone, Debug)]
pub struct LogisticsWorld {
    pub facilities: Vec<LogisticsFacility>,
    pub routes: Vec<LogisticsRoute>,
    /// Starting Level 1 supply chain commodity chosen deterministically from map seed.
    pub starting_commodity: CommodityKind,
    /// Number of map expansions performed so far (deterministically replayed on save load).
    pub expansion_count: u32,
    #[allow(dead_code)]
    pub source_id: FacilityId,
    #[allow(dead_code)]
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
    /// Circle destination throughput tracker (smoothed items/minute).
    pub delivery_rate: DeliveryRateTracker,
    /// Square destination (Train Station) throughput tracker (smoothed items/minute).
    pub square_delivery_rate: DeliveryRateTracker,
    /// Active multi-tier progression goals (Goals 1-4) and completion event queue.
    pub progression: GoalProgression,
    /// Which [`TruckType`] tiers have been licensed for purchase/route upgrades.
    pub licensed_trucks: [bool; TruckType::COUNT],
    cached_graph_revision: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InitialWorldMode {
    #[allow(dead_code)]
    SingleCirclePair,
    LevelOneDualSources(CommodityKind),
}

impl LogisticsWorld {
    /// Creates a single Circle Farm (`Circle Farm 1`) and `Circle Market` on either a fixed grid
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

    /// Creates a single Circle Farm and Circle Market initialized with explicit storage tier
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
            InitialWorldMode::SingleCirclePair,
        )
    }

    /// Creates a Level 1 city whose starting supply chain varies deterministically by map seed:
    /// either `Circle Farm 1 & 2 -> Circle Market` or `Square Farm 1 & 2 -> Train Station`.
    pub fn new_city(graph: &RoadGraph) -> Self {
        Self::new_city_with_tuning(
            graph,
            DEFAULT_STORAGE_CAPACITIES,
            DEFAULT_PRODUCTION_SPEEDS,
            DEFAULT_BASE_LOADING_SPEED,
            DEFAULT_BASE_UNLOADING_SPEED,
        )
    }

    /// Creates a Level 1 city with an explicit starting commodity chain (for deterministic tests).
    #[cfg(test)]
    pub fn new_city_with_commodity(graph: &RoadGraph, commodity: CommodityKind) -> Self {
        Self::build_world(
            graph,
            DEFAULT_STORAGE_CAPACITIES,
            DEFAULT_PRODUCTION_SPEEDS,
            DEFAULT_BASE_LOADING_SPEED,
            DEFAULT_BASE_UNLOADING_SPEED,
            InitialWorldMode::LevelOneDualSources(commodity),
        )
    }

    /// Creates a Level 1 city initialized with explicit tuning values.
    #[allow(dead_code)]
    pub fn new_city_with_tuning(
        graph: &RoadGraph,
        storage_capacities: [u32; 4],
        production_speeds: [f32; 4],
        base_loading_speed: f32,
        base_unloading_speed: f32,
    ) -> Self {
        let starting_commodity = starting_commodity_for_seed(graph.seed);
        Self::build_world(
            graph,
            storage_capacities,
            production_speeds,
            base_loading_speed,
            base_unloading_speed,
            InitialWorldMode::LevelOneDualSources(starting_commodity),
        )
    }

    fn build_world(
        graph: &RoadGraph,
        storage_capacities: [u32; 4],
        production_speeds: [f32; 4],
        base_loading_speed: f32,
        base_unloading_speed: f32,
        mode: InitialWorldMode,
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

        let starting_commodity = match mode {
            InitialWorldMode::SingleCirclePair => CommodityKind::Circle,
            InitialWorldMode::LevelOneDualSources(c) => c,
        };
        let dual_sources = matches!(mode, InitialWorldMode::LevelOneDualSources(_));

        let mut placed_pads: Vec<(Vec2, f32, NodeId)> = Vec::new();
        let (src_hosts, dst_host, dst_center, block_size) = if !graph.is_procedural {
            let spacing = graph.block_spacing;
            let origin_x = -0.5 * (graph.grid_cols - 1) as f32 * spacing;
            let origin_y = -0.5 * (graph.grid_rows - 1) as f32 * spacing;
            let block_size = (spacing - 31.0).max(52.0);
            let src1_host: NodeId = 0;
            let src1_center = Vec2::new(origin_x + 0.5 * spacing, origin_y + 0.5 * spacing);
            let dst_host: NodeId = graph.nodes.len() - 1;
            let dst_c = (graph.grid_cols - 2) as f32;
            let dst_r = (graph.grid_rows - 2) as f32;
            let dst_center = Vec2::new(
                origin_x + (dst_c + 0.5) * spacing,
                origin_y + (dst_r + 0.5) * spacing,
            );
            let mut src_hosts = vec![(src1_host, src1_center)];
            if dual_sources && graph.grid_cols >= 3 && graph.grid_rows >= 3 {
                let src2_host = graph.grid_cols - 1;
                let src2_center = Vec2::new(
                    origin_x + (graph.grid_cols as f32 - 1.5) * spacing,
                    origin_y + 0.5 * spacing,
                );
                src_hosts.push((src2_host, src2_center));
            }
            (src_hosts, dst_host, dst_center, block_size)
        } else {
            let block_size = 70.0f32;
            if dual_sources && graph.nodes.len() >= 3 {
                let (src1_host, src2_host, dst_host) = pick_three_facility_nodes(graph);
                let src1_center =
                    find_clear_facility_center(graph, src1_host, block_size, true, &placed_pads);
                placed_pads.push((src1_center, block_size, src1_host));

                let src2_center =
                    find_clear_facility_center(graph, src2_host, block_size, true, &placed_pads);
                placed_pads.push((src2_center, block_size, src2_host));

                let dst_center =
                    find_clear_facility_center(graph, dst_host, block_size, false, &placed_pads);
                placed_pads.push((dst_center, block_size, dst_host));

                (
                    vec![(src1_host, src1_center), (src2_host, src2_center)],
                    dst_host,
                    dst_center,
                    block_size,
                )
            } else {
                let (src1_host, dst_host) = pick_far_node_pair(graph);
                let src1_center =
                    find_clear_facility_center(graph, src1_host, block_size, true, &placed_pads);
                placed_pads.push((src1_center, block_size, src1_host));
                let dst_center =
                    find_clear_facility_center(graph, dst_host, block_size, false, &placed_pads);
                (vec![(src1_host, src1_center)], dst_host, dst_center, block_size)
            }
        };

        let mut facilities: Vec<LogisticsFacility> = Vec::with_capacity(src_hosts.len() + 1);
        for (idx, &(host_node, block_center)) in src_hosts.iter().enumerate() {
            let mut farm = LogisticsFacility {
                id: idx,
                name: source_facility_name(starting_commodity, idx + 1),
                kind: FacilityKind::Source,
                commodity: starting_commodity,
                host_node,
                host_position: graph.nodes[host_node].position,
                block_center,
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
                    .map(|_| BaySlot::new(block_center, Vec2::Y))
                    .collect(),
                spawn_queue: Vec::new(),
                prefer_spawn_queue: true,
                distances_to_host: graph.distances_to(host_node),
                upgrades: FacilityUpgrades::default(),
            };
            farm.relayout_bays();
            facilities.push(farm);
        }

        let dst_id = facilities.len();
        let dest_name = destination_facility_name(starting_commodity).to_string();
        // Final destinations accept items immediately and hold no local storage inventory.
        let mut dest_fac = LogisticsFacility {
            id: dst_id,
            name: dest_name.clone(),
            kind: FacilityKind::Destination,
            commodity: starting_commodity,
            host_node: dst_host,
            host_position: graph.nodes[dst_host].position,
            block_center: dst_center,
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
                .map(|_| BaySlot::new(dst_center, Vec2::NEG_Y))
                .collect(),
            spawn_queue: Vec::new(),
            prefer_spawn_queue: true,
            distances_to_host: graph.distances_to(dst_host),
            upgrades: FacilityUpgrades::default(),
        };
        dest_fac.relayout_bays();
        facilities.push(dest_fac);

        let base_truck_cost = match starting_commodity {
            CommodityKind::Circle => 50,
            CommodityKind::Square => 65,
        };
        let mut routes = Vec::with_capacity(src_hosts.len());
        for (idx, &(src_host, _)) in src_hosts.iter().enumerate() {
            let route_name = format!("{} -> {}", facilities[idx].name, dest_name);
            let (fwd, rev) = compute_canonical_route_paths(graph, src_host, dst_host);
            routes.push(LogisticsRoute {
                id: idx,
                name: route_name,
                source_id: idx,
                dest_id: dst_id,
                commodity: starting_commodity,
                base_truck_cost,
                trucks_purchased: 0,
                truck_type: TruckType::DEFAULT,
                to_dest_path: fwd,
                to_source_path: rev,
                to_dest_custom: false,
                to_source_custom: false,
            });
        }

        let source_id = 0;
        let dest_id = dst_id;
        let (square_source_id, square_dest_id) = match starting_commodity {
            CommodityKind::Square => (Some(source_id), Some(dest_id)),
            CommodityKind::Circle => (None, None),
        };

        Self {
            facilities,
            routes,
            starting_commodity,
            expansion_count: 0,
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
            progression: GoalProgression::new(default_goals_for(starting_commodity)),
            licensed_trucks: [true, false, false],
            cached_graph_revision: graph.geometry_revision,
        }
    }

    /// Current world progression level (`1..=4`).
    #[inline]
    pub fn world_level(&self) -> u32 {
        (self.expansion_count + 1).min(MAX_MAP_EXPANSIONS + 1)
    }

    /// Returns what the next Expand Map step will unlock, or `None` at max level (Level 4).
    pub fn next_expansion_step(&self) -> Option<ExpansionStepKind> {
        match self.expansion_count {
            0 => Some(ExpansionStepKind::PrimaryThirdSource(self.starting_commodity)),
            1 => Some(ExpansionStepKind::SecondaryChain(
                self.starting_commodity.opposite(),
            )),
            2 => Some(ExpansionStepKind::SecondarySecondSource(
                self.starting_commodity.opposite(),
            )),
            _ => None,
        }
    }

    /// Returns whether another map expansion remains (`world_level < 4`).
    #[inline]
    pub fn has_remaining_expansion(&self) -> bool {
        self.next_expansion_step().is_some()
    }

    /// Returns `true` when the active level's delivery goal has been satisfied to unlock expansion.
    #[inline]
    pub fn current_goal_reached(&self) -> bool {
        self.has_remaining_expansion()
            && self
                .progression
                .completed
                .get(self.expansion_count as usize)
                .copied()
                .unwrap_or(false)
    }

    /// Returns `true` when the player can currently click Expand Map (a region expansion remains
    /// AND the active level's delivery goal has been reached).
    #[inline]
    pub fn can_expand(&self) -> bool {
        self.has_remaining_expansion() && self.current_goal_reached()
    }

    /// Unlocks the next connected map region and advances world progression by one level
    /// (`1->2`, `2->3`, or `3->4`). Returns `false` if already at max level or no clear region fits.
    pub fn expand_for_region(&mut self, graph: &mut RoadGraph) -> bool {
        self.expand_for_region_with_summary(graph).is_some()
    }

    /// Unlocks the next connected map region, places its new facilities & routes, advances the
    /// active goal tier, and returns a [`LevelUnlockSummary`] describing what changed.
    pub fn expand_for_region_with_summary(
        &mut self,
        graph: &mut RoadGraph,
    ) -> Option<LevelUnlockSummary> {
        let step = self.next_expansion_step()?;
        let prev_level = self.world_level();
        let prev_goal_idx = (prev_level as usize - 1).min(self.progression.goals.len() - 1);
        let previous_goal = self.progression.goals[prev_goal_idx];

        let old_node_count = graph.nodes.len();
        let edges_before = graph.edges.len();
        let blocked_zones: Vec<BlockedFacilityZone> = self
            .facilities
            .iter()
            .map(|f| BlockedFacilityZone {
                host_node: f.host_node,
                center: f.block_center,
                host_pos: f.host_position,
                gate_pos: f.gate_center(),
                half_size: f.block_size * 0.5,
            })
            .collect();

        let expansion_salt = (self.expansion_count as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ graph.seed;

        let mut candidate_plans: Vec<crate::road_graph::PlannedExpansion> = Vec::new();
        for stub_idx in 0..graph.expansion_stubs.len() {
            if let Some(plan) =
                graph.try_plan_expansion_from_stub(stub_idx, &blocked_zones, expansion_salt)
            {
                candidate_plans.push(plan);
            }
        }
        if candidate_plans.is_empty() {
            return None;
        }
        candidate_plans.sort_by(|a, b| b.clearance_score.total_cmp(&a.clearance_score));

        let block_size = self.facilities.first().map_or(70.0, |f| f.block_size);
        let mut base_placed_pads: Vec<(Vec2, f32, NodeId)> = self
            .facilities
            .iter()
            .map(|f| (f.block_center, f.block_size, f.host_node))
            .collect();
        let mut occupied_hosts = vec![false; old_node_count];
        for f in &self.facilities {
            if let Some(slot) = occupied_hosts.get_mut(f.host_node) {
                *slot = true;
            }
        }

        // Precompute intersections and edges traversed by active routes before expanding.
        let mut existing_route_nodes = vec![false; old_node_count];
        let mut existing_route_edges: std::collections::BTreeSet<(NodeId, NodeId)> =
            std::collections::BTreeSet::new();
        for route in &self.routes {
            if !route.to_dest_path.is_empty() || !route.to_source_path.is_empty() {
                for &rid in route.to_dest_path.iter().chain(route.to_source_path.iter()) {
                    if let Some(edge) = graph.edges.get(rid) {
                        if let Some(slot) = existing_route_nodes.get_mut(edge.start_node) {
                            *slot = true;
                        }
                        if let Some(slot) = existing_route_nodes.get_mut(edge.end_node) {
                            *slot = true;
                        }
                        existing_route_edges.insert((
                            edge.start_node.min(edge.end_node),
                            edge.start_node.max(edge.end_node),
                        ));
                    }
                }
            } else {
                let s_host = self.facilities[route.source_id].host_node;
                let d_host = self.facilities[route.dest_id].host_node;
                if let Some(path) = shortest_path_nodes(graph, s_host, d_host) {
                    for &nid in &path {
                        if let Some(slot) = existing_route_nodes.get_mut(nid) {
                            *slot = true;
                        }
                    }
                    for w in path.windows(2) {
                        existing_route_edges.insert((w[0].min(w[1]), w[0].max(w[1])));
                    }
                }
            }
        }

        let mut added_facilities: Vec<(String, FacilityKind, CommodityKind)> = Vec::new();
        let mut added_routes: Vec<String> = Vec::new();
        let mut new_commodity: Option<CommodityKind> = None;

        match step {
            ExpansionStepKind::PrimaryThirdSource(commodity)
            | ExpansionStepKind::SecondarySecondSource(commodity) => {
                let dst_fac = self.destination_for(commodity)?;
                let dst_id = dst_fac.id;
                let dst_host = dst_fac.host_node;
                let dst_name = dst_fac.name.clone();
                let dst_old = dst_host < old_node_count;

                let mut best_single: Option<(f32, crate::road_graph::PlannedExpansion, NodeId, Vec2)> =
                    None;
                for plan in candidate_plans.iter().take(4) {
                    let mut cand_graph = graph.clone();
                    let expanded = cand_graph.apply_expansion(plan.clone());
                    let total_nodes = cand_graph.nodes.len();
                    let frontier_anchor = expanded.new_nodes.first().copied();

                    for u in 0..total_nodes {
                        if u < old_node_count && occupied_hosts[u] {
                            continue;
                        }
                        if u == dst_host {
                            continue;
                        }
                        let pref = if u < old_node_count { Some(true) } else { None };
                        let Some((u_center, u_int)) = try_find_clear_facility_center(
                            &cand_graph,
                            u,
                            block_size,
                            false,
                            &base_placed_pads,
                            pref,
                        ) else {
                            continue;
                        };
                        let Some(path) = shortest_path_nodes(&cand_graph, u, dst_host) else {
                            continue;
                        };

                        let u_new = u >= old_node_count;
                        let crosses_boundary = u_new ^ !dst_old;
                        let crossed_existing_nodes =
                            path.iter().filter(|&&nid| nid < old_node_count).count();
                        let shared_traffic_nodes = path
                            .iter()
                            .filter(|&&nid| nid < old_node_count && existing_route_nodes[nid])
                            .count();
                        let shared_traffic_edges = path
                            .windows(2)
                            .filter(|w| {
                                existing_route_edges.contains(&(w[0].min(w[1]), w[0].max(w[1])))
                            })
                            .count();
                        let interior_bonus = if !u_new {
                            u_int.max(-0.2) * 90.0
                        } else {
                            0.0
                        };
                        let frontier_bonus = if u_new && Some(u) != frontier_anchor {
                            35.0
                        } else {
                            0.0
                        };
                        let hops = path.len().saturating_sub(1);
                        let hop_score = if hops < 3 {
                            -350.0
                        } else {
                            (hops.min(7) as f32) * 40.0
                        };

                        let score = if crosses_boundary { 900.0 } else { 0.0 }
                            + crossed_existing_nodes as f32 * 120.0
                            + shared_traffic_nodes as f32 * 110.0
                            + shared_traffic_edges as f32 * 100.0
                            + interior_bonus
                            + frontier_bonus
                            + hop_score
                            + plan.clearance_score * 0.25;

                        if best_single
                            .as_ref()
                            .is_none_or(|(best_s, _, _, _)| score > *best_s)
                        {
                            best_single = Some((score, plan.clone(), u, u_center));
                        }
                    }
                }

                let (src_host, src_center) =
                    if let Some((_, best_plan, u, sc)) = best_single {
                        graph.apply_expansion(best_plan);
                        (u, sc)
                    } else {
                        let fallback_plan = candidate_plans.into_iter().next().unwrap();
                        let expanded = graph.apply_expansion(fallback_plan);
                        let u = *expanded.new_nodes.last().unwrap_or(&0);
                        let sc =
                            find_clear_facility_center(graph, u, block_size, true, &base_placed_pads);
                        (u, sc)
                    };

                let existing_same_commodity_sources = self.sources_for(commodity).len();
                let src_name = source_facility_name(commodity, existing_same_commodity_sources + 1);
                let initial_cap = self.storage_capacities[0];
                let initial_inv = initial_cap.min(4);
                let initial_prod = self.production_speeds[0];

                let new_src_id = self.facilities.len();
                let mut new_src = LogisticsFacility {
                    id: new_src_id,
                    name: src_name.clone(),
                    kind: FacilityKind::Source,
                    commodity,
                    host_node: src_host,
                    host_position: graph.nodes[src_host].position,
                    block_center: src_center,
                    block_size,
                    inventory: initial_inv,
                    max_inventory: initial_cap,
                    production_rate: initial_prod,
                    production_accum: 0.0,
                    transfer_rate: self.base_loading_speed,
                    total_produced: initial_inv as u64,
                    total_delivered: 0,
                    activity_pulse: 0.0,
                    bays: (0..INITIAL_FACILITY_BAYS)
                        .map(|_| BaySlot::new(src_center, Vec2::Y))
                        .collect(),
                    spawn_queue: Vec::new(),
                    prefer_spawn_queue: true,
                    distances_to_host: Vec::new(),
                    upgrades: FacilityUpgrades::default(),
                };
                new_src.relayout_bays();
                self.facilities.push(new_src);
                added_facilities.push((src_name.clone(), FacilityKind::Source, commodity));

                let route_id = self.routes.len();
                let base_truck_cost = match commodity {
                    CommodityKind::Circle => 50,
                    CommodityKind::Square => 65,
                };
                let route_name = format!("{src_name} -> {dst_name}");
                let (fwd, rev) = compute_canonical_route_paths(graph, src_host, dst_host);
                self.routes.push(LogisticsRoute {
                    id: route_id,
                    name: route_name.clone(),
                    source_id: new_src_id,
                    dest_id: dst_id,
                    commodity,
                    base_truck_cost,
                    trucks_purchased: 0,
                    truck_type: TruckType::DEFAULT,
                    to_dest_path: fwd,
                    to_source_path: rev,
                    to_dest_custom: false,
                    to_source_custom: false,
                });
                added_routes.push(route_name);
            }
            ExpansionStepKind::SecondaryChain(chain_commodity) => {
                new_commodity = Some(chain_commodity);

                let prefer_new_source = ((graph.seed
                    ^ (self.expansion_count as u64).wrapping_mul(0x517c_c1b7_2722_0a95))
                    & 1)
                    == 0;

                let mut best_choice: Option<(
                    f32,
                    crate::road_graph::PlannedExpansion,
                    NodeId,
                    Vec2,
                    NodeId,
                    Vec2,
                )> = None;

                for plan in candidate_plans.iter().take(4) {
                    let mut cand_graph = graph.clone();
                    let expanded = cand_graph.apply_expansion(plan.clone());
                    let total_nodes = cand_graph.nodes.len();

                    // Cache strict clear placement per unoccupied intersection (preferring interior
                    // block pockets on existing-map nodes so facilities can appear inside the city).
                    let mut node_placements: Vec<Option<(Vec2, f32)>> = vec![None; total_nodes];
                    for (nid, slot) in node_placements.iter_mut().enumerate() {
                        if nid < old_node_count && occupied_hosts[nid] {
                            continue;
                        }
                        let pref = if nid < old_node_count {
                            Some(true)
                        } else {
                            None
                        };
                        *slot = try_find_clear_facility_center(
                            &cand_graph,
                            nid,
                            block_size,
                            false,
                            &base_placed_pads,
                            pref,
                        );
                    }

                    let frontier_anchor = expanded.new_nodes.first().copied();

                    for (u, u_opt) in node_placements.iter().enumerate() {
                        let Some((u_center, u_int)) = *u_opt else {
                            continue;
                        };
                        let mut with_u_cache: Option<Vec<(Vec2, f32, NodeId)>> = None;

                        for (v, v_opt) in node_placements.iter().enumerate() {
                            if u == v {
                                continue;
                            }
                            let Some((v_center_cand, v_int_cand)) = *v_opt else {
                                continue;
                            };

                            let (v_center, v_int) = if pads_pair_clear(
                                &cand_graph,
                                u,
                                u_center,
                                v,
                                v_center_cand,
                                block_size,
                            ) {
                                (v_center_cand, v_int_cand)
                            } else {
                                let with_u = with_u_cache.get_or_insert_with(|| {
                                    let mut pads = base_placed_pads.clone();
                                    pads.push((u_center, block_size, u));
                                    pads
                                });
                                let pref_v = if v < old_node_count { Some(true) } else { None };
                                if let Some(res_v) = try_find_clear_facility_center(
                                    &cand_graph,
                                    v,
                                    block_size,
                                    false,
                                    with_u,
                                    pref_v,
                                ) {
                                    res_v
                                } else {
                                    continue;
                                }
                            };

                            let Some(path) = shortest_path_nodes(&cand_graph, u, v) else {
                                continue;
                            };

                            let u_new = u >= old_node_count;
                            let v_new = v >= old_node_count;
                            let crosses_boundary = u_new ^ v_new;

                            let crossed_existing_nodes =
                                path.iter().filter(|&&nid| nid < old_node_count).count();
                            let shared_traffic_nodes = path
                                .iter()
                                .filter(|&&nid| nid < old_node_count && existing_route_nodes[nid])
                                .count();
                            let shared_traffic_edges = path
                                .windows(2)
                                .filter(|w| {
                                    existing_route_edges
                                        .contains(&(w[0].min(w[1]), w[0].max(w[1])))
                                })
                                .count();

                            let interior_bonus = if !u_new {
                                u_int.max(-0.2) * 90.0
                            } else {
                                0.0
                            } + if !v_new {
                                v_int.max(-0.2) * 90.0
                            } else {
                                0.0
                            };

                            let frontier_bonus = if (u_new && Some(u) != frontier_anchor)
                                || (v_new && Some(v) != frontier_anchor)
                            {
                                35.0
                            } else {
                                0.0
                            };
                            let role_parity_bonus =
                                if crosses_boundary && (u_new == prefer_new_source) {
                                    75.0
                                } else {
                                    0.0
                                };
                            let hops = path.len().saturating_sub(1);
                            let hop_score = if hops < 3 {
                                -350.0
                            } else {
                                (hops.min(7) as f32) * 40.0
                            };

                            let score = if crosses_boundary { 1400.0 } else { 0.0 }
                                + crossed_existing_nodes as f32 * 160.0
                                + shared_traffic_nodes as f32 * 145.0
                                + shared_traffic_edges as f32 * 130.0
                                + interior_bonus
                                + frontier_bonus
                                + role_parity_bonus
                                + hop_score
                                + plan.clearance_score * 0.25;

                            if best_choice
                                .as_ref()
                                .is_none_or(|(best_s, _, _, _, _, _)| score > *best_s)
                            {
                                best_choice =
                                    Some((score, plan.clone(), u, u_center, v, v_center));
                            }
                        }
                    }
                }

                let (src_host, src_center, dst_host, dst_center) =
                    if let Some((_, best_plan, u, sc, v, dc)) = best_choice {
                        graph.apply_expansion(best_plan);
                        (u, sc, v, dc)
                    } else {
                        let fallback_plan = candidate_plans.into_iter().next().unwrap();
                        let expanded = graph.apply_expansion(fallback_plan);
                        let candidates: Vec<NodeId> = if expanded.new_nodes.len() >= 3 {
                            expanded.new_nodes[1..].to_vec()
                        } else {
                            expanded.new_nodes.clone()
                        };
                        let u = *candidates.last().unwrap_or(&0);
                        let v = *candidates.first().unwrap_or(&0);
                        let sc =
                            find_clear_facility_center(graph, u, block_size, true, &base_placed_pads);
                        base_placed_pads.push((sc, block_size, u));
                        let dc = find_clear_facility_center(
                            graph,
                            v,
                            block_size,
                            false,
                            &base_placed_pads,
                        );
                        (u, sc, v, dc)
                    };

                let existing_same_commodity_sources = self.sources_for(chain_commodity).len();
                let src_name =
                    source_facility_name(chain_commodity, existing_same_commodity_sources + 1);
                let dst_name = destination_facility_name(chain_commodity).to_string();
                let initial_cap = self.storage_capacities[0];
                let initial_inv = initial_cap.min(4);
                let initial_prod = self.production_speeds[0];

                let new_src_id = self.facilities.len();
                let mut new_src = LogisticsFacility {
                    id: new_src_id,
                    name: src_name.clone(),
                    kind: FacilityKind::Source,
                    commodity: chain_commodity,
                    host_node: src_host,
                    host_position: graph.nodes[src_host].position,
                    block_center: src_center,
                    block_size,
                    inventory: initial_inv,
                    max_inventory: initial_cap,
                    production_rate: initial_prod,
                    production_accum: 0.0,
                    transfer_rate: self.base_loading_speed,
                    total_produced: initial_inv as u64,
                    total_delivered: 0,
                    activity_pulse: 0.0,
                    bays: (0..INITIAL_FACILITY_BAYS)
                        .map(|_| BaySlot::new(src_center, Vec2::Y))
                        .collect(),
                    spawn_queue: Vec::new(),
                    prefer_spawn_queue: true,
                    distances_to_host: Vec::new(),
                    upgrades: FacilityUpgrades::default(),
                };
                new_src.relayout_bays();

                let new_dst_id = new_src_id + 1;
                let mut new_dst = LogisticsFacility {
                    id: new_dst_id,
                    name: dst_name.clone(),
                    kind: FacilityKind::Destination,
                    commodity: chain_commodity,
                    host_node: dst_host,
                    host_position: graph.nodes[dst_host].position,
                    block_center: dst_center,
                    block_size,
                    inventory: 0,
                    max_inventory: 0,
                    production_rate: 0.0,
                    production_accum: 0.0,
                    transfer_rate: self.base_unloading_speed,
                    total_produced: 0,
                    total_delivered: 0,
                    activity_pulse: 0.0,
                    bays: (0..INITIAL_FACILITY_BAYS)
                        .map(|_| BaySlot::new(dst_center, Vec2::NEG_Y))
                        .collect(),
                    spawn_queue: Vec::new(),
                    prefer_spawn_queue: true,
                    distances_to_host: Vec::new(),
                    upgrades: FacilityUpgrades::default(),
                };
                new_dst.relayout_bays();

                self.facilities.push(new_src);
                self.facilities.push(new_dst);
                added_facilities.push((src_name.clone(), FacilityKind::Source, chain_commodity));
                added_facilities.push((
                    dst_name.clone(),
                    FacilityKind::Destination,
                    chain_commodity,
                ));

                let route_id = self.routes.len();
                let base_truck_cost = match chain_commodity {
                    CommodityKind::Circle => 50,
                    CommodityKind::Square => 65,
                };
                let route_name = format!("{src_name} -> {dst_name}");
                let (fwd, rev) = compute_canonical_route_paths(graph, src_host, dst_host);
                self.routes.push(LogisticsRoute {
                    id: route_id,
                    name: route_name.clone(),
                    source_id: new_src_id,
                    dest_id: new_dst_id,
                    commodity: chain_commodity,
                    base_truck_cost,
                    trucks_purchased: 0,
                    truck_type: TruckType::DEFAULT,
                    to_dest_path: fwd,
                    to_source_path: rev,
                    to_dest_custom: false,
                    to_source_custom: false,
                });
                added_routes.push(route_name);

                if chain_commodity == CommodityKind::Square {
                    self.square_source_id.get_or_insert(new_src_id);
                    self.square_dest_id.get_or_insert(new_dst_id);
                }
            }
        }

        let new_nodes_count = graph.nodes.len().saturating_sub(old_node_count);
        let new_roads_count = graph.edges.len().saturating_sub(edges_before) / 2;
        for fac in &mut self.facilities {
            fac.distances_to_host = graph.distances_to(fac.host_node);
        }
        for route in &mut self.routes {
            let s_host = self.facilities[route.source_id].host_node;
            let d_host = self.facilities[route.dest_id].host_node;
            let (fwd, rev) = compute_canonical_route_paths(graph, s_host, d_host);
            if !route.to_dest_custom || !graph.is_simple_path(s_host, d_host, &route.to_dest_path) {
                route.to_dest_path = fwd;
                route.to_dest_custom = false;
            }
            if !route.to_source_custom
                || !graph.is_simple_path(d_host, s_host, &route.to_source_path)
            {
                route.to_source_path = rev;
                route.to_source_custom = false;
            }
        }

        self.expansion_count = self.expansion_count.saturating_add(1);
        self.progression.advance_to_expansion(self.expansion_count);
        self.cached_graph_revision = graph.geometry_revision;

        let new_level = self.world_level();
        let new_goal_idx = (new_level as usize - 1).min(self.progression.goals.len() - 1);
        let new_goal = self.progression.goals[new_goal_idx];

        Some(LevelUnlockSummary {
            previous_level: prev_level,
            new_level,
            previous_goal,
            new_goal,
            unlocked_intersections: prev_level == 1 && new_level == 2,
            new_commodity,
            added_facilities,
            added_routes,
            new_nodes_count,
            new_roads_count,
        })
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

    /// Updates configured progression goal targets live without resetting completed tiers,
    /// mapping primary/secondary rates to the world's `starting_commodity`.
    pub fn apply_goal_settings(&mut self, goals: [ProgressionGoal; 4]) {
        self.progression
            .set_goals(goals_for_starting_commodity(goals, self.starting_commodity));
    }

    /// Resets goal completion state for the current world level (re-locking expansion if unexpanded).
    pub fn reset_goal_progress(&mut self) {
        self.progression
            .reset_for_expansion_count(self.expansion_count);
    }

    /// Drains newly completed goal events for HUD notifications and future map expansion hooks.
    pub fn drain_goal_completions(&mut self) -> Vec<GoalCompletedEvent> {
        self.progression.drain_events()
    }

    #[inline]
    #[allow(dead_code)]
    pub fn source(&self) -> &LogisticsFacility {
        &self.facilities[self.source_id]
    }

    #[inline]
    #[allow(dead_code)]
    pub fn destination(&self) -> &LogisticsFacility {
        &self.facilities[self.dest_id]
    }

    #[inline]
    pub fn set_cached_graph_revision(&mut self, revision: u64) {
        self.cached_graph_revision = revision;
    }

    /// Returns all active Source facilities producing `commodity`, in facility order.
    pub fn sources_for(&self, commodity: CommodityKind) -> Vec<&LogisticsFacility> {
        self.facilities
            .iter()
            .filter(|f| f.kind == FacilityKind::Source && f.commodity == commodity)
            .collect()
    }

    /// Returns the Destination facility receiving `commodity`, if unlocked.
    pub fn destination_for(&self, commodity: CommodityKind) -> Option<&LogisticsFacility> {
        self.facilities
            .iter()
            .find(|f| f.kind == FacilityKind::Destination && f.commodity == commodity)
    }

    /// Returns whether `commodity`'s supply chain is present on the map.
    #[inline]
    pub fn has_commodity(&self, commodity: CommodityKind) -> bool {
        self.destination_for(commodity).is_some()
    }

    #[inline]
    #[allow(dead_code)]
    pub fn square_source(&self) -> Option<&LogisticsFacility> {
        self.square_source_id.and_then(|id| self.facilities.get(id))
    }

    #[inline]
    #[allow(dead_code)]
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

    /// Accepts a single delivered item at `dest_id`, records it in the smoothed delivery rate
    /// tracker, and awards delivery credits without storing inventory at the destination.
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
    /// steps the smoothed delivery rate trackers, and evaluates progression goals.
    pub fn update(&mut self, graph: &RoadGraph, dt: f32) {
        if self.cached_graph_revision != graph.geometry_revision {
            for facility in &mut self.facilities {
                facility.distances_to_host = graph.distances_to(facility.host_node);
            }
            for route in &mut self.routes {
                let src_host = self.facilities[route.source_id].host_node;
                let dst_host = self.facilities[route.dest_id].host_node;
                let (fwd, rev) = compute_canonical_route_paths(graph, src_host, dst_host);
                if !route.to_dest_custom
                    || !graph.is_simple_path(src_host, dst_host, &route.to_dest_path)
                {
                    route.to_dest_path = fwd;
                    route.to_dest_custom = false;
                }
                if !route.to_source_custom
                    || !graph.is_simple_path(dst_host, src_host, &route.to_source_path)
                {
                    route.to_source_path = rev;
                    route.to_source_custom = false;
                }
            }
            self.cached_graph_revision = graph.geometry_revision;
        }

        for facility in &mut self.facilities {
            facility.update(dt);
        }

        self.delivery_rate.update(dt);
        self.square_delivery_rate.update(dt);
        self.progression.evaluate(
            self.delivery_rate.circles_per_minute,
            self.square_delivery_rate.circles_per_minute,
        );
    }

    /// Returns whether a grid city block `(c, r)` is occupied by a logistics facility.
    pub fn is_facility_block(&self, graph: &RoadGraph, c: isize, r: isize) -> bool {
        if graph.is_procedural {
            return false;
        }
        let spacing = graph.block_spacing;
        let origin_x = -0.5 * (graph.grid_cols - 1) as f32 * spacing;
        let origin_y = -0.5 * (graph.grid_rows - 1) as f32 * spacing;
        let block_center = Vec2::new(
            origin_x + (c as f32 + 0.5) * spacing,
            origin_y + (r as f32 + 0.5) * spacing,
        );
        let threshold_sq = (spacing * 0.35).powi(2);
        self.facilities
            .iter()
            .any(|f| f.block_center.distance_squared(block_center) < threshold_sq)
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

    /// Finds the [`LogisticsRoute`] serving `(source_id, dest_id)`.
    pub fn route_for_endpoints(
        &self,
        source_id: FacilityId,
        dest_id: FacilityId,
    ) -> Option<&LogisticsRoute> {
        self.routes
            .iter()
            .find(|r| r.source_id == source_id && r.dest_id == dest_id)
    }

    /// Total newly purchased trucks currently queued across facilities for `(source_id, dest_id)`.
    pub fn queued_spawns_for_route(&self, source_id: FacilityId, dest_id: FacilityId) -> usize {
        self.facilities
            .iter()
            .map(|f| f.queued_spawns_for_route(source_id, dest_id))
            .sum()
    }

    /// Total newly purchased trucks currently queued across facilities for `commodity`.
    pub fn queued_spawns_for_commodity(&self, commodity: CommodityKind) -> usize {
        self.facilities
            .iter()
            .flat_map(|f| f.spawn_queue.iter())
            .filter(|q| q.commodity == commodity)
            .count()
    }

    /// Total newly purchased trucks waiting in spawn queues across all facilities.
    pub fn total_queued_spawns(&self) -> usize {
        self.facilities.iter().map(|f| f.spawn_queue.len()).sum()
    }

    /// Returns the active single directed path for a truck belonging to `(source_id, dest_id)`
    /// driving toward `target_fid`.
    pub fn active_path_for_truck(
        &self,
        source_id: FacilityId,
        dest_id: FacilityId,
        target_fid: FacilityId,
    ) -> Option<&[RoadId]> {
        let route = self.route_for_endpoints(source_id, dest_id)?;
        if target_fid == dest_id {
            Some(&route.to_dest_path)
        } else if target_fid == source_id {
            Some(&route.to_source_path)
        } else {
            None
        }
    }

    /// Replaces the directed path for `(route_id, dir)` with a player-configured simple path.
    pub fn set_route_path(
        &mut self,
        graph: &RoadGraph,
        route_id: RouteId,
        dir: RouteDirection,
        edges: Vec<RoadId>,
    ) -> bool {
        let Some(route) = self.routes.get(route_id) else {
            return false;
        };
        let (origin_fid, target_fid) = route.endpoint_facilities(dir);
        let Some(origin_node) = self.facilities.get(origin_fid).map(|f| f.host_node) else {
            return false;
        };
        let Some(target_node) = self.facilities.get(target_fid).map(|f| f.host_node) else {
            return false;
        };
        if !graph.is_simple_path(origin_node, target_node, &edges) {
            return false;
        }
        let route = &mut self.routes[route_id];
        match dir {
            RouteDirection::ToDestination => {
                route.to_dest_path = edges;
                route.to_dest_custom = true;
            }
            RouteDirection::ToSource => {
                route.to_source_path = edges;
                route.to_source_custom = true;
            }
        }
        true
    }

    /// Resets the directed path for `(route_id, dir)` back to the canonical shortest path by road length.
    pub fn reset_route_path_to_shortest(
        &mut self,
        graph: &RoadGraph,
        route_id: RouteId,
        dir: RouteDirection,
    ) -> bool {
        let Some(route) = self.routes.get(route_id) else {
            return false;
        };
        let src_host = self.facilities[route.source_id].host_node;
        let dst_host = self.facilities[route.dest_id].host_node;
        let (fwd, rev) = compute_canonical_route_paths(graph, src_host, dst_host);
        let route = &mut self.routes[route_id];
        match dir {
            RouteDirection::ToDestination => {
                route.to_dest_path = fwd;
                route.to_dest_custom = false;
            }
            RouteDirection::ToSource => {
                route.to_source_path = rev;
                route.to_source_custom = false;
            }
        }
        true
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

    /// Returns whether `kind` has been licensed for deployment and route upgrades.
    #[inline]
    pub fn is_truck_licensed(&self, kind: TruckType) -> bool {
        self.licensed_trucks
            .get(kind.index())
            .copied()
            .unwrap_or(false)
    }

    /// Number of currently licensed truck tiers.
    #[inline]
    pub fn licensed_truck_count(&self) -> usize {
        self.licensed_trucks.iter().filter(|&&v| v).count()
    }

    /// Purchases a license for `kind` if not already owned and affordable.
    pub fn license_truck(&mut self, kind: TruckType) -> bool {
        if self.is_truck_licensed(kind) {
            return false;
        }
        let cost = kind.license_cost();
        if self.credits < cost {
            return false;
        }
        self.credits -= cost;
        self.licensed_trucks[kind.index()] = true;
        true
    }

    /// Switches an empty route (`active_trucks_on_route == 0`) to any licensed `kind` at no cost.
    pub fn set_empty_route_truck_type(
        &mut self,
        route_id: RouteId,
        kind: TruckType,
        active_trucks_on_route: usize,
    ) -> bool {
        if active_trucks_on_route != 0 || !self.is_truck_licensed(kind) {
            return false;
        }
        let Some(route) = self.routes.get_mut(route_id) else {
            return false;
        };
        route.truck_type = kind;
        true
    }

    /// Deducts credits to upgrade all existing trucks on `route_id` uniformly to `to_type`.
    pub fn try_upgrade_route_trucks(
        &mut self,
        route_id: RouteId,
        active_trucks_on_route: usize,
        to_type: TruckType,
    ) -> Option<(FacilityId, FacilityId, TruckType, u64)> {
        if !self.is_truck_licensed(to_type) {
            return None;
        }
        let route = self.routes.get_mut(route_id)?;
        if active_trucks_on_route == 0 {
            route.truck_type = to_type;
            return Some((route.source_id, route.dest_id, to_type, 0));
        }
        if to_type <= route.truck_type {
            return None;
        }
        let cost = route.upgrade_all_trucks_cost(active_trucks_on_route, to_type);
        if self.credits < cost {
            return None;
        }
        self.credits -= cost;
        route.truck_type = to_type;
        Some((route.source_id, route.dest_id, to_type, cost))
    }

    /// Deducts credits for adding a truck of the route's current uniform type to `route_id`.
    pub fn try_purchase_route_truck(
        &mut self,
        route_id: RouteId,
    ) -> Option<(FacilityId, FacilityId, CommodityKind, TruckType)> {
        let truck_type = self.routes.get(route_id)?.truck_type;
        if !self.is_truck_licensed(truck_type) {
            return None;
        }
        let route = self.routes.get_mut(route_id)?;
        let cost = route.next_truck_cost();
        if self.credits < cost {
            return None;
        }
        self.credits -= cost;
        route.trucks_purchased = route.trucks_purchased.saturating_add(1);
        Some((route.source_id, route.dest_id, route.commodity, truck_type))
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

/// Computes `(to_dest_path, to_source_path)` where `to_dest_path` is the shortest path by
/// road length and `to_source_path` mirrors the exact same corridor in reverse (falling back
/// to shortest path if any segment is one-way).
pub fn compute_canonical_route_paths(
    graph: &RoadGraph,
    src_host: NodeId,
    dst_host: NodeId,
) -> (Vec<RoadId>, Vec<RoadId>) {
    let fwd = graph
        .shortest_path_by_distance(src_host, dst_host)
        .unwrap_or_default();
    let rev = graph
        .reverse_path_edges(&fwd)
        .or_else(|| graph.shortest_path_by_distance(dst_host, src_host))
        .unwrap_or_default();
    (fwd, rev)
}

/// Mixes `seed` bits to deterministically vary placement choices across maps.
#[inline]
fn mix_placement_seed(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Selects a well-separated `(source_node, dest_node)` pair across `graph`.
/// When a river splits the map, seeds randomly produce either cross-river or
/// same-side source/destination placements.
fn pick_far_node_pair(graph: &RoadGraph) -> (NodeId, NodeId) {
    let n = graph.nodes.len();
    if n < 2 {
        return (0, 0);
    }

    let pad_centers: Vec<Option<Vec2>> = (0..n)
        .map(|u| {
            try_find_clear_facility_center(graph, u, 70.0, false, &[], None).map(|(c, _)| c)
        })
        .collect();

    let roll = mix_placement_seed(graph.seed ^ 0x5249_5645_525f_5350);
    let prefer_same_bank = (roll % 100) < 45;
    let preferred_same_bank = if ((roll >> 8) & 1) == 0 {
        crate::road_graph::RiverBank::Negative
    } else {
        crate::road_graph::RiverBank::Positive
    };

    let mut best_pair = (0usize, n - 1);
    let mut best_score = f32::NEG_INFINITY;

    for target in 0..n {
        let dists = graph.distances_to(target);
        let target_bank = graph
            .river
            .as_ref()
            .map(|r| r.side_of(graph.nodes[target].position));
        for start in (target + 1)..n {
            let hops = dists[start];
            if hops == u32::MAX {
                continue;
            }
            let euclid = graph.nodes[start]
                .position
                .distance(graph.nodes[target].position);
            let mut pad_bonus = match (pad_centers[start], pad_centers[target]) {
                (Some(cs), Some(ct)) => {
                    let sep_ok = pads_pair_clear(graph, start, cs, target, ct, 70.0)
                        || try_find_clear_facility_center(
                            graph,
                            target,
                            70.0,
                            false,
                            &[(cs, 70.0, start)],
                            None,
                        )
                        .is_some();
                    if sep_ok { 200_000.0 } else { 40_000.0 }
                }
                _ => 0.0,
            };
            if euclid < 86.0 {
                pad_bonus -= 90_000.0;
            }
            let bank_bonus = match (target_bank, graph.river.as_ref()) {
                (Some(tb), Some(river)) => {
                    let sb = river.side_of(graph.nodes[start].position);
                    if prefer_same_bank {
                        if sb == tb {
                            if sb == preferred_same_bank {
                                55_000.0
                            } else {
                                45_000.0
                            }
                        } else {
                            0.0
                        }
                    } else if sb != tb {
                        50_000.0
                    } else {
                        0.0
                    }
                }
                _ => 0.0,
            };
            let score = pad_bonus + bank_bonus + hops as f32 * 1000.0 + euclid;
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

/// Selects three distinct, well-separated nodes `(src1_node, src2_node, dest_node)`
/// across `graph`, giving both identical Level 1 sources independent cross-city routes to the destination.
fn pick_three_facility_nodes(graph: &RoadGraph) -> (NodeId, NodeId, NodeId) {
    let (src1, dst) = pick_far_node_pair(graph);
    let n = graph.nodes.len();
    if n < 3 {
        return (src1, src1, dst);
    }

    let mut sim_pads: Vec<(Vec2, f32, NodeId)> = Vec::new();
    let src1_center = find_clear_facility_center(graph, src1, 70.0, true, &sim_pads);
    sim_pads.push((src1_center, 70.0, src1));
    let dst_center = find_clear_facility_center(graph, dst, 70.0, false, &sim_pads);
    sim_pads.push((dst_center, 70.0, dst));

    let dists_to_dst = graph.distances_to(dst);
    let src1_pos = graph.nodes[src1].position;
    let dst_pos = graph.nodes[dst].position;

    let mut best_src2 = (0..n).find(|&i| i != src1 && i != dst).unwrap_or(src1);
    let mut best_score = f32::NEG_INFINITY;

    for u in 0..n {
        if u == src1 || u == dst {
            continue;
        }
        let hops = dists_to_dst[u];
        if hops == u32::MAX {
            continue;
        }
        let pad_bonus =
            if try_find_clear_facility_center(graph, u, 70.0, true, &sim_pads, None).is_some() {
                200_000.0
            } else {
                0.0
            };
        let pu = graph.nodes[u].position;
        let dist_dst = pu.distance(dst_pos);
        let dist_src1 = pu.distance(src1_pos);
        let min_sep = dist_dst.min(dist_src1);
        let crowd_penalty = if min_sep < 82.0 {
            (82.0 - min_sep) * 30.0
        } else {
            0.0
        };

        let score =
            pad_bonus + hops as f32 * 500.0 + dist_dst * 0.75 + dist_src1 * 0.65 - crowd_penalty;
        if score > best_score {
            best_score = score;
            best_src2 = u;
        }
    }

    (src1, best_src2, dst)
}

/// Returns a deterministic shortest-path vertex sequence from `start` to `goal` using
/// canonical shortest road distance matching [`RoadGraph::shortest_path_by_distance`].
fn shortest_path_nodes(graph: &RoadGraph, start: NodeId, goal: NodeId) -> Option<Vec<NodeId>> {
    if start >= graph.nodes.len() || goal >= graph.nodes.len() {
        return None;
    }
    if start == goal {
        return Some(vec![start]);
    }
    let road_ids = graph.shortest_path_by_distance(start, goal)?;
    let mut path = Vec::with_capacity(road_ids.len() + 1);
    path.push(start);
    for rid in road_ids {
        path.push(graph.edges[rid].end_node);
    }
    Some(path)
}

/// Returns true if two `(host, center)` facility pads & driveways are mutually clear of one another.
fn pads_pair_clear(
    graph: &RoadGraph,
    host_a: NodeId,
    center_a: Vec2,
    host_b: NodeId,
    center_b: Vec2,
    block_size: f32,
) -> bool {
    let half = block_size * 0.5;
    let diag_sep = block_size * 1.42 + 12.0;
    if center_a.distance_squared(center_b) < diag_sep * diag_sep {
        return false;
    }
    let axis_sep = block_size + 10.0;
    if (center_a.x - center_b.x).abs() < axis_sep && (center_a.y - center_b.y).abs() < axis_sep {
        return false;
    }
    let pos_a = graph.nodes[host_a].position;
    let pos_b = graph.nodes[host_b].position;
    let gate_a = center_a - (center_a - pos_a).normalize_or_zero() * half;
    let gate_b = center_b - (center_b - pos_b).normalize_or_zero() * half;
    let dw_clear = (half * 1.42 + 8.0).powi(2);
    point_segment_dist_sq(center_b, pos_a, gate_a) >= dw_clear
        && point_segment_dist_sq(center_a, pos_b, gate_b) >= dw_clear
}

/// Searches around `host_node` for a strictly clear `(center, interior_dot)` where `interior_dot`
/// is `-dir.dot(outward)` (`+1.0` inside map core, `-1.0` on outer perimeter). Returns `None` if
/// no clear placement exists without overlapping existing pads, roads, stubs, or intersections.
///
/// Uses `roundabout_outer_radius(node.base_radius)` rather than mutable `node.radius` so placement
/// stays invariant across saved roundabout states.
fn try_find_clear_facility_center(
    graph: &RoadGraph,
    host_node: NodeId,
    block_size: f32,
    prefer_host_above: bool,
    placed_pads: &[(Vec2, f32, NodeId)],
    prefer_interior: Option<bool>,
) -> Option<(Vec2, f32)> {
    let host = graph.nodes.get(host_node)?;
    let host_pos = host.position;
    let host_pot_r = crate::road_graph::roundabout_outer_radius(host.base_radius);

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

    // Pre-sample undirected road & expansion-stub polylines with AABBs for fast clearance checks.
    let mut road_polylines: Vec<(NodeId, NodeId, Vec2, Vec2, Vec<Vec2>, f32)> = Vec::new();
    let polyline_aabb = |pts: &[Vec2]| -> (Vec2, Vec2) {
        let mut bmin = Vec2::splat(f32::INFINITY);
        let mut bmax = Vec2::splat(f32::NEG_INFINITY);
        for &p in pts {
            bmin = bmin.min(p);
            bmax = bmax.max(p);
        }
        (bmin, bmax)
    };
    for edge in &graph.edges {
        if edge.start_node < edge.end_node {
            let pts: Vec<Vec2> = (0..=10)
                .map(|i| edge.spline.sample_at_t(i as f32 / 10.0).position)
                .collect();
            let (bmin, bmax) = polyline_aabb(&pts);
            road_polylines.push((
                edge.start_node,
                edge.end_node,
                bmin,
                bmax,
                pts,
                edge.total_width(),
            ));
        }
    }
    for stub in &graph.expansion_stubs {
        let pts: Vec<Vec2> = (0..=8)
            .map(|i| stub.spline.sample_at_t(i as f32 / 8.0).position)
            .collect();
        let (bmin, bmax) = polyline_aabb(&pts);
        road_polylines.push((
            stub.node_id,
            stub.node_id,
            bmin,
            bmax,
            pts,
            stub.total_width(),
        ));
    }

    let half = block_size * 0.5;
    let host_bank = graph.river.as_ref().map(|r| r.side_of(host_pos));
    let is_pad_and_driveway_clear = |center: Vec2, dir: Vec2| -> bool {
        if host_arm_dirs.iter().any(|&a| a.dot(dir) > min_arm_cos) {
            return false;
        }

        let right = Vec2::new(-dir.y, dir.x);
        if let Some(ref river) = graph.river {
            if let Some(hb) = host_bank {
                if river.side_of(center) != hb {
                    return false;
                }
            }
            let pad_clear = river.half_width + 7.5;
            if !river.clears_point(center, pad_clear) {
                return false;
            }
            let c00 = center - dir * half - right * half;
            let c10 = center + dir * half - right * half;
            let c11 = center + dir * half + right * half;
            let c01 = center - dir * half + right * half;
            if !river.clears_segment(c00, c10, pad_clear)
                || !river.clears_segment(c10, c11, pad_clear)
                || !river.clears_segment(c11, c01, pad_clear)
                || !river.clears_segment(c01, c00, pad_clear)
            {
                return false;
            }
        }

        for &(oc, osize, o_host) in placed_pads {
            let min_sep = (half + osize * 0.5) * 1.42 + 12.0;
            if center.distance_squared(oc) < min_sep * min_sep {
                return false;
            }
            let axis_sep = half + osize * 0.5 + 10.0;
            if (center.x - oc.x).abs() < axis_sep && (center.y - oc.y).abs() < axis_sep {
                return false;
            }
            let o_gate = oc - (oc - graph.nodes[o_host].position).normalize_or_zero() * (osize * 0.5);
            if point_segment_dist_sq(center, graph.nodes[o_host].position, o_gate)
                < (half * 1.42 + 8.0).powi(2)
            {
                return false;
            }
        }

        // Pad bounding radius for fast broadphase against nodes and road AABBs.
        let pad_diag = half * 1.45;

        // Check rotated compound perimeter & interior points against all nodes & roads/stubs.
        for gx in [-1.0f32, -0.5, 0.0, 0.5, 1.0] {
            for gy in [-1.0f32, -0.5, 0.0, 0.5, 1.0] {
                let pt = center + dir * (gx * half) + right * (gy * half);
                for node in &graph.nodes {
                    let potential_r = crate::road_graph::roundabout_outer_radius(node.base_radius);
                    let min_r = potential_r + 8.0;
                    if pt.distance_squared(node.position) < min_r * min_r {
                        return false;
                    }
                }
                for (_, _, bmin, bmax, pts, road_w) in &road_polylines {
                    let min_r = *road_w + 5.8;
                    if pt.x + min_r < bmin.x
                        || pt.x - min_r > bmax.x
                        || pt.y + min_r < bmin.y
                        || pt.y - min_r > bmax.y
                    {
                        continue;
                    }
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
        let _ = pad_diag;

        // Check driveway segment outside host_node's roundabout-safe apron.
        let gate_pos = center - dir * half;
        let dw_start = host_pos + dir * (host_pot_r + 8.0);
        if let Some(ref river) = graph.river {
            if !river.clears_segment(host_pos, gate_pos, river.half_width + 7.5) {
                return false;
            }
        }
        if dw_start.distance_squared(gate_pos) > 1.0 {
            let dmin = dw_start.min(gate_pos);
            let dmax = dw_start.max(gate_pos);
            for &(oc, osize, _) in placed_pads {
                let min_pad_r = osize * 0.5 * 1.42 + 8.0;
                if point_segment_dist_sq(oc, dw_start, gate_pos) < min_pad_r * min_pad_r {
                    return false;
                }
            }
            for (nid, node) in graph.nodes.iter().enumerate() {
                if nid == host_node {
                    continue;
                }
                let potential_r = crate::road_graph::roundabout_outer_radius(node.base_radius);
                let min_r = potential_r + 9.0;
                if point_segment_dist_sq(node.position, dw_start, gate_pos) < min_r * min_r {
                    return false;
                }
            }
            for (ea, eb, bmin, bmax, pts, road_w) in &road_polylines {
                let min_r = *road_w + 6.5;
                if dmax.x + min_r < bmin.x
                    || bmax.x + min_r < dmin.x
                    || dmax.y + min_r < bmin.y
                    || bmax.y + min_r < dmin.y
                {
                    continue;
                }
                let touches_host = *ea == host_node || *eb == host_node;
                let min_r_sq = min_r * min_r;
                for seg in pts.windows(2) {
                    let mid = (seg[0] + seg[1]) * 0.5;
                    if touches_host && mid.distance(host_pos) < host_pot_r + 7.5 {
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

    let evaluate_rings = |dists: &[f32]| -> Option<(Vec2, f32)> {
        let mut best: Option<(Vec2, f32, f32)> = None;
        for &dist in dists {
            for step in 0..32 {
                let angle = (step as f32 / 32.0) * std::f32::consts::TAU;
                let dir = Vec2::new(angle.cos(), angle.sin());
                let candidate = host_pos + dir * dist;
                if is_pad_and_driveway_clear(candidate, dir) {
                    let out_dot = dir.dot(outward);
                    let interior_dot = -out_dot;
                    let radial_bias = match prefer_interior {
                        Some(true) => interior_dot * 38.0,
                        Some(false) => out_dot * 28.0,
                        None => 0.0,
                    };
                    let ortho_bonus = (1.0 - dir.dot(host.signal_basis).abs()) * 10.0;
                    let pref_bonus = if prefer_interior.is_some() {
                        dir.dot(prefer_dir) * 8.0
                    } else {
                        dir.dot(prefer_dir) * 14.0
                    };
                    let score = radial_bias + pref_bonus + ortho_bonus - dist * 0.25;
                    if best.is_none_or(|(_, bs, _)| score > bs) {
                        best = Some((candidate, score, interior_dot));
                    }
                }
            }
        }
        best.map(|(pos, _, int_dot)| (pos, int_dot))
    };

    evaluate_rings(&[64.0f32, 74.0, 86.0, 100.0, 116.0, 134.0])
        .or_else(|| evaluate_rings(&[154.0f32, 176.0, 198.0]))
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
    if let Some((pos, _)) =
        try_find_clear_facility_center(graph, host_node, block_size, prefer_host_above, placed_pads, None)
    {
        return pos;
    }

    let host_pos = graph.nodes[host_node].position;
    let half = block_size * 0.5;
    let host_bank = graph.river.as_ref().map(|r| r.side_of(host_pos));
    for dist in [74.0f32, 92.0, 112.0, 134.0, 158.0, 184.0, 212.0] {
        for step in 0..48 {
            let angle = (step as f32 / 48.0) * std::f32::consts::TAU;
            let dir = Vec2::new(angle.cos(), angle.sin());
            let cand = host_pos + dir * dist;
            if let Some(ref river) = graph.river {
                if let Some(hb) = host_bank {
                    if river.side_of(cand) != hb {
                        continue;
                    }
                }
                if !river.clears_point(cand, river.half_width + half + 6.0)
                    || !river.clears_segment(host_pos, cand, river.half_width + 6.0)
                {
                    continue;
                }
            }
            let pads_ok = placed_pads.iter().all(|&(oc, osize, _)| {
                let sep = half + osize * 0.5 + 10.5;
                let euclid_sep = (half + osize * 0.5) * 1.42 + 12.0;
                ((cand.x - oc.x).abs() >= sep || (cand.y - oc.y).abs() >= sep)
                    && cand.distance_squared(oc) >= euclid_sep * euclid_sep
            });
            let nodes_ok = graph.nodes.iter().all(|node| {
                let min_r = crate::road_graph::roundabout_outer_radius(node.base_radius) + half + 4.0;
                cand.distance_squared(node.position) >= min_r * min_r
            });
            if pads_ok && nodes_ok {
                return cand;
            }
        }
    }

    if let Some(ref river) = graph.river {
        let away = match river.side_of(host_pos) {
            crate::road_graph::RiverBank::Negative => -river.perp_dir,
            crate::road_graph::RiverBank::Positive => river.perp_dir,
        };
        let fallback = host_pos + away * 104.0;
        if river.clears_point(fallback, river.half_width + half + 8.0) {
            return fallback;
        }
    }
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
    fn market_accepts_items_without_inventory_and_smooths_delivery_rate() {
        let graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut world = LogisticsWorld::new_farm_and_market(&graph);
        let dest_id = world.dest_id;
        let start_credits = world.credits;

        assert_eq!(world.destination().inventory, 0);
        assert_eq!(world.destination().max_inventory, 0);

        // Deliver a burst of 5 circles immediately: rate does NOT jump to 30/min.
        for _ in 0..5 {
            world.deliver_item_to(dest_id);
        }
        assert_eq!(world.destination().total_delivered, 5);
        assert_eq!(world.destination().inventory, 0);
        assert_eq!(world.destination().max_inventory, 0);
        assert_eq!(world.credits, start_credits + 5 * BASE_CIRCLE_PAYOUT);
        assert_eq!(world.delivery_rate.total_recorded, 5);
        assert_eq!(world.delivery_rate.circles_per_minute, 0.0);

        // Over 90s with no further deliveries, smoothed rate peaks gently (~2.5/min) without ever
        // spiking to 30/min or snapping immediately to 0/min 10s later.
        let dt = 1.0 / 60.0;
        let mut peak = 0.0f32;
        for step in 0..(90 * 60) {
            world.update(&graph, dt);
            peak = peak.max(world.delivery_rate.circles_per_minute);
            if step == 15 * 60 {
                assert!(
                    world.delivery_rate.circles_per_minute > 1.0,
                    "Smoothed rate should stay non-zero between truck trips"
                );
            }
        }
        assert!(
            peak > 2.0 && peak < 3.0,
            "Expected single 5-circle burst peak around ~2.5/min (not 30/min), got {peak}"
        );

        // Periodic truck deliveries of 5 circles every 75s (true rate = 4.0/min) converge
        // cleanly around 4.0/min without dipping to 0 between trips.
        let mut world2 = LogisticsWorld::new_farm_and_market(&graph);
        let dest2 = world2.dest_id;
        for sec in 0..600 {
            if sec % 75 == 45 {
                for _ in 0..5 {
                    world2.deliver_item_to(dest2);
                }
            }
            for _ in 0..60 {
                world2.update(&graph, dt);
            }
            if sec >= 300 {
                let r = world2.delivery_rate.circles_per_minute;
                assert!(
                    (2.8..=4.8).contains(&r),
                    "Expected steady smoothed rate near 4.0/min at t={sec}s, got {r}"
                );
            }
        }
    }

    #[test]
    fn smoothed_rate_converges_to_constant_delivery_stream_and_decays_to_zero() {
        let graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut world = LogisticsWorld::new_farm_and_market(&graph);
        let dest_id = world.dest_id;
        let dt = 1.0 / 60.0;

        // Deliver 6 circles/min (1 every 10s) for 6 minutes -> converges near 6.0/min.
        for sec in 0..360 {
            if sec % 10 == 0 {
                world.deliver_item_to(dest_id);
            }
            for _ in 0..60 {
                world.update(&graph, dt);
            }
        }
        let steady = world.delivery_rate.circles_per_minute;
        assert!(
            (steady - 6.0).abs() < 0.45,
            "Expected convergence near 6.0/min, got {steady}"
        );

        // Stop deliveries for 6 minutes -> decays cleanly below 0.25/min.
        for _ in 0..(360 * 60) {
            world.update(&graph, dt);
        }
        assert!(
            world.delivery_rate.circles_per_minute < 0.25,
            "Expected rate decay near 0 after stoppage, got {}",
            world.delivery_rate.circles_per_minute
        );
    }

    #[test]
    fn progression_goals_gate_on_expansion_through_four_levels() {
        let mut prog = GoalProgression::default();
        assert_eq!(prog.active_goal(), Some((0, DEFAULT_PROGRESSION_GOALS[0])));
        assert_eq!(prog.completed_count(), 0);
        assert!(!prog.all_completed());
        assert!(!prog.is_current_goal_completed());

        // Reaching 2.9 circles/min does not complete Goal 1 (3.0/min).
        prog.evaluate(2.9, 5.0);
        assert_eq!(prog.current_goal_index, 0);
        assert!(!prog.completed[0]);
        assert!(prog.drain_events().is_empty());

        // Reaching 3.1 circles/min marks Goal 1 complete & emits event, but stays on Goal 1
        // until the map expands (even if rate already exceeds Goal 2).
        prog.evaluate(9.5, 5.0);
        let ev1 = prog.drain_events();
        assert_eq!(ev1.len(), 1);
        assert_eq!(ev1[0].goal_index, 0);
        assert_eq!(ev1[0].goal_number, 1);
        assert_eq!(prog.current_goal_index, 0);
        assert!(prog.completed[0]);
        assert!(!prog.completed[1]);
        assert!(prog.is_current_goal_completed());

        // Repeated evaluations before expanding do not emit duplicate events or auto-advance.
        prog.evaluate(9.5, 5.0);
        assert!(prog.drain_events().is_empty());
        assert_eq!(prog.current_goal_index, 0);

        // Expanding to Level 2 advances active goal to Goal 2 (6.0 circles/min).
        prog.advance_to_expansion(1);
        assert_eq!(prog.current_goal_index, 1);
        assert!(!prog.is_current_goal_completed());

        prog.evaluate(9.5, 1.0);
        let ev2 = prog.drain_events();
        assert_eq!(ev2.len(), 1);
        assert_eq!(ev2[0].goal_index, 1);
        assert!(prog.completed[1]);
        assert_eq!(prog.current_goal_index, 1);

        // Expanding to Level 3 advances active goal to Goal 3 (9.0 circles + 3.0 squares).
        prog.advance_to_expansion(2);
        assert_eq!(prog.current_goal_index, 2);
        prog.evaluate(9.5, 1.0);
        assert!(!prog.completed[2]);
        assert!(prog.drain_events().is_empty());

        prog.evaluate(9.5, 3.2);
        let ev3 = prog.drain_events();
        assert_eq!(ev3.len(), 1);
        assert_eq!(ev3[0].goal_index, 2);
        assert!(prog.completed[2]);
        assert_eq!(prog.current_goal_index, 2);

        // Expanding to Level 4 advances active goal to Goal 4 (12C / 6S).
        prog.advance_to_expansion(3);
        assert_eq!(prog.current_goal_index, 3);
        assert!(!prog.completed[3]);

        // Live Cheats override lowers Goal 4 -> completes Goal 4 and marks all goals complete.
        let mut custom = prog.goals;
        custom[3] = ProgressionGoal {
            circles_per_minute: 8.0,
            squares_per_minute: 3.0,
        };
        prog.set_goals(custom);
        prog.evaluate(9.5, 3.2);
        let ev4 = prog.drain_events();
        assert_eq!(ev4.len(), 1);
        assert_eq!(ev4[0].goal_index, 3);
        assert!(prog.all_completed());
        assert_eq!(prog.completed_count(), 4);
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
    fn city_world_places_level1_dual_sources_and_expands_across_all_four_levels() {
        for seed_name in ["harbor-7", "tokyo-99", "river-42", "delta-1", "cedar-42"] {
            let mut graph = RoadGraph::new_organic(hash_seed(seed_name), 1);
            let mut world = LogisticsWorld::new_city(&graph);
            assert_eq!(world.world_level(), 1);
            assert_eq!(world.facilities.len(), 3);
            assert_eq!(world.routes.len(), 2);
            assert!(world.has_remaining_expansion());
            assert!(!world.can_expand(), "Expand must remain locked until Goal 1 is met");

            let start_kind = world.starting_commodity;
            let second_kind = start_kind.opposite();
            let srcs = world.sources_for(start_kind);
            assert_eq!(srcs.len(), 2);
            assert_eq!(srcs[0].name, source_facility_name(start_kind, 1));
            assert_eq!(srcs[1].name, source_facility_name(start_kind, 2));
            let dst = world.destination_for(start_kind).unwrap();
            assert_eq!(dst.name, destination_facility_name(start_kind));
            assert_eq!(world.routes_for_facility(dst.id).len(), 2);

            // Simulate reaching Goal 1 -> unlocks Expand Map to Level 2.
            world.progression.completed[0] = true;
            assert!(world.can_expand());

            // Expansion 1 (Level 1 -> Level 2): adds Primary Farm 3 + unlocks intersections.
            let sum1 = world
                .expand_for_region_with_summary(&mut graph)
                .unwrap_or_else(|| panic!("Seed {seed_name} failed Level 1 -> 2 expansion"));
            assert_eq!(sum1.previous_level, 1);
            assert_eq!(sum1.new_level, 2);
            assert!(sum1.unlocked_intersections);
            assert_eq!(sum1.new_commodity, None);
            assert_eq!(world.world_level(), 2);
            assert_eq!(world.facilities.len(), 4);
            assert_eq!(world.routes.len(), 3);
            assert_eq!(world.sources_for(start_kind).len(), 3);
            assert_eq!(
                world.sources_for(start_kind)[2].name,
                source_facility_name(start_kind, 3)
            );
            assert_eq!(world.progression.current_goal_index, 1);
            assert!(!world.can_expand());

            // Simulate reaching Goal 2 -> unlocks Expand Map to Level 3.
            world.progression.completed[1] = true;
            assert!(world.can_expand());

            // Expansion 2 (Level 2 -> Level 3): introduces secondary commodity chain (Farm 1 + Dest).
            let sum2 = world
                .expand_for_region_with_summary(&mut graph)
                .unwrap_or_else(|| panic!("Seed {seed_name} failed Level 2 -> 3 expansion"));
            assert_eq!(sum2.previous_level, 2);
            assert_eq!(sum2.new_level, 3);
            assert!(!sum2.unlocked_intersections);
            assert_eq!(sum2.new_commodity, Some(second_kind));
            assert_eq!(world.world_level(), 3);
            assert_eq!(world.facilities.len(), 6);
            assert_eq!(world.routes.len(), 4);
            assert!(world.has_commodity(second_kind));
            assert_eq!(world.sources_for(second_kind).len(), 1);
            assert_eq!(world.progression.current_goal_index, 2);
            assert!(!world.can_expand());

            // Simulate reaching Goal 3 -> unlocks Expand Map to Level 4.
            world.progression.completed[2] = true;
            assert!(world.can_expand());

            // Expansion 3 (Level 3 -> Level 4): adds secondary Farm 2.
            let sum3 = world
                .expand_for_region_with_summary(&mut graph)
                .unwrap_or_else(|| panic!("Seed {seed_name} failed Level 3 -> 4 expansion"));
            assert_eq!(sum3.previous_level, 3);
            assert_eq!(sum3.new_level, 4);
            assert!(!sum3.unlocked_intersections);
            assert_eq!(sum3.new_commodity, None);
            assert_eq!(world.world_level(), 4);
            assert_eq!(world.facilities.len(), 7);
            assert_eq!(world.routes.len(), 5);
            assert_eq!(world.sources_for(second_kind).len(), 2);
            assert_eq!(
                world.sources_for(second_kind)[1].name,
                source_facility_name(second_kind, 2)
            );
            assert_eq!(world.progression.current_goal_index, 3);
            assert!(!world.has_remaining_expansion());
            assert!(!world.can_expand());
            assert!(!world.expand_for_region(&mut graph));

            let sq_farm_id = world.square_source_id.unwrap();
            let station_id = world.square_dest_id.unwrap();
            let sq_farm = &world.facilities[sq_farm_id];
            let station = &world.facilities[station_id];
            assert_eq!(sq_farm.name, "Square Farm 1");
            assert_eq!(sq_farm.commodity, CommodityKind::Square);
            assert_eq!(station.name, "Train Station");
            assert_eq!(station.commodity, CommodityKind::Square);
            assert_eq!(station.kind, FacilityKind::Destination);

            // All 7 host nodes are distinct and mutually reachable; no two pads overlap.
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
            assert_eq!(world.square_delivery_rate.total_recorded, 1);
            assert!(world.square_delivery_rate.fast_rate > 0.0);

            world.credits = 500;
            assert!(world.buy_upgrade(station_id, NodeUpgradeKind::SalePayout, &mut graph));
            assert_eq!(world.payout_per_square, BASE_SQUARE_PAYOUT + 5);
        }
    }

    #[test]
    fn level1_starting_chain_varies_across_seeds_and_expands_three_times_on_many_maps() {
        let mut saw_circle_start = false;
        let mut saw_square_start = false;
        let mut cross_map_count = 0usize;
        let mut shared_traffic_count = 0usize;
        let mut interior_count = 0usize;
        let mut saw_existing_src = false;
        let mut saw_existing_dst = false;

        for i in 0..80u64 {
            let seed = hash_seed(&format!("level-var-{i}"));
            let mut graph = RoadGraph::new_organic(seed, 1);
            let mut world = LogisticsWorld::new_city(&graph);
            match world.starting_commodity {
                CommodityKind::Circle => {
                    saw_circle_start = true;
                    assert!((world.progression.goals[0].circles_per_minute - 3.0).abs() < 1e-5);
                    assert!((world.progression.goals[0].squares_per_minute - 0.0).abs() < 1e-5);
                }
                CommodityKind::Square => {
                    saw_square_start = true;
                    assert!((world.progression.goals[0].squares_per_minute - 3.0).abs() < 1e-5);
                    assert!((world.progression.goals[0].circles_per_minute - 0.0).abs() < 1e-5);
                    assert!((world.progression.goals[2].squares_per_minute - 9.0).abs() < 1e-5);
                    assert!((world.progression.goals[2].circles_per_minute - 3.0).abs() < 1e-5);
                }
            }

            assert!(
                world.expand_for_region(&mut graph),
                "Map seed index {i} failed expansion 1 (L1->L2)"
            );
            assert_eq!(world.facilities.len(), 4);
            assert_eq!(world.routes.len(), 3);
            assert_eq!(world.routes[2].trucks_purchased, 0);

            let pre_exp2_nodes = graph.nodes.len();
            let mut base_route_nodes = vec![false; pre_exp2_nodes];
            for r in &world.routes {
                if let Some(p) = shortest_path_nodes(
                    &graph,
                    world.facilities[r.source_id].host_node,
                    world.facilities[r.dest_id].host_node,
                ) {
                    for nid in p {
                        base_route_nodes[nid] = true;
                    }
                }
            }

            assert!(
                world.expand_for_region(&mut graph),
                "Map seed index {i} failed expansion 2 (L2->L3)"
            );
            assert!(
                world.expand_for_region(&mut graph),
                "Map seed index {i} failed expansion 3 (L3->L4)"
            );
            assert!(world.has_commodity(CommodityKind::Circle));
            assert!(world.has_commodity(CommodityKind::Square));
            assert_eq!(world.facilities.len(), 7);
            assert_eq!(world.routes.len(), 5);
            assert_eq!(world.routes[3].trucks_purchased, 0);
            assert_eq!(world.routes[4].trucks_purchased, 0);

            // Check no overlapping pads or shared host nodes across all 7 facilities.
            for a in 0..world.facilities.len() {
                for b in (a + 1)..world.facilities.len() {
                    let fa = &world.facilities[a];
                    let fb = &world.facilities[b];
                    assert_ne!(fa.host_node, fb.host_node, "Shared host on seed {i}");
                    let sep = fa.block_size * 0.5 + fb.block_size * 0.5 + 10.0;
                    let dx = (fa.block_center.x - fb.block_center.x).abs();
                    let dy = (fa.block_center.y - fb.block_center.y).abs();
                    assert!(
                        dx >= sep || dy >= sep,
                        "Facilities {} and {} overlap on seed {i}",
                        fa.name,
                        fb.name
                    );
                }
            }

            // Verify SecondaryChain route (`routes[3]`, added at L2->L3) bridges across new & existing map.
            let r3 = &world.routes[3];
            let s_host = world.facilities[r3.source_id].host_node;
            let d_host = world.facilities[r3.dest_id].host_node;
            let s_old = s_host < pre_exp2_nodes;
            let d_old = d_host < pre_exp2_nodes;
            if s_old ^ d_old {
                cross_map_count += 1;
                if s_old {
                    saw_existing_src = true;
                } else {
                    saw_existing_dst = true;
                }
            }

            let path = shortest_path_nodes(&graph, s_host, d_host).expect("expanded route path");
            let crossed = path.iter().filter(|&&n| n < pre_exp2_nodes).count();
            assert!(
                crossed >= 2 || !(s_old ^ d_old),
                "Expected cross-map route to traverse >=2 existing nodes on seed {i}"
            );
            if path
                .iter()
                .any(|&n| n < pre_exp2_nodes && base_route_nodes[n])
            {
                shared_traffic_count += 1;
            }

            let orig_centroid = graph.nodes[..pre_exp2_nodes]
                .iter()
                .map(|n| n.position)
                .fold(Vec2::ZERO, |acc, p| acc + p)
                / pre_exp2_nodes as f32;
            for &fid in &[r3.source_id, r3.dest_id] {
                let fac = &world.facilities[fid];
                if fac.host_node < pre_exp2_nodes {
                    let outward = (fac.host_position - orig_centroid).normalize_or_zero();
                    let dir = (fac.block_center - fac.host_position).normalize_or_zero();
                    if dir.dot(outward) < -0.05 {
                        interior_count += 1;
                        break;
                    }
                }
            }
        }

        assert!(saw_circle_start, "Expected some seeds to start with Circle");
        assert!(saw_square_start, "Expected some seeds to start with Square");
        assert!(
            cross_map_count >= 72,
            "Expected expanded routes to bridge across new & existing map on >=72/80 seeds, got {cross_map_count}"
        );
        assert!(
            shared_traffic_count >= 65,
            "Expected expanded routes to cross active existing traffic corridors on >=65/80 seeds, got {shared_traffic_count}"
        );
        assert!(
            interior_count >= 15,
            "Expected existing-map interior facility placements across seeds, got {interior_count}/80"
        );
        assert!(
            saw_existing_src && saw_existing_dst,
            "Expected both Source and Destination to appear on existing-map endpoints"
        );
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
        let farm1 = world.source_id;
        let farm2 = world.sources_for(world.starting_commodity)[1].id;

        // Both Circle Farms start at Level 1 (1.15/s).
        assert!((world.facilities[farm1].production_rate - 1.15).abs() < 1e-5);
        assert!((world.facilities[farm2].production_rate - 1.15).abs() < 1e-5);

        // Upgrade Farm 1 through Levels 2, 3, and 4 -> [1.65, 2.15, 2.65], capped at Level 4.
        assert!(world.buy_upgrade(farm1, NodeUpgradeKind::ProductionSpeed, &mut graph));
        assert!((world.facilities[farm1].production_rate - 1.65).abs() < 1e-5);
        assert!(world.buy_upgrade(farm1, NodeUpgradeKind::ProductionSpeed, &mut graph));
        assert!((world.facilities[farm1].production_rate - 2.15).abs() < 1e-5);
        assert!(world.buy_upgrade(farm1, NodeUpgradeKind::ProductionSpeed, &mut graph));
        assert!((world.facilities[farm1].production_rate - 2.65).abs() < 1e-5);
        assert!(!world.buy_upgrade(farm1, NodeUpgradeKind::ProductionSpeed, &mut graph));

        let offer = world
            .upgrade_offers(farm1)
            .into_iter()
            .find(|o| o.kind == NodeUpgradeKind::ProductionSpeed)
            .unwrap();
        assert_eq!(offer.level, 4);
        assert_eq!(offer.max_level, Some(4));
        assert!(offer.is_maxed());

        // Apply custom per-level speeds live: Farm 2 (Level 1) gets index 0, Farm 1 (Level 4) gets index 3.
        world.apply_cheats_tuning(
            DEFAULT_STORAGE_CAPACITIES,
            [0.85, 1.50, 2.40, 4.25],
            DEFAULT_BASE_LOADING_SPEED,
            DEFAULT_BASE_UNLOADING_SPEED,
        );
        assert!((world.facilities[farm2].production_rate - 0.85).abs() < 1e-5);
        assert!((world.facilities[farm1].production_rate - 4.25).abs() < 1e-5);
    }

    #[test]
    fn routes_initialize_with_mirrored_shortest_paths_and_support_independent_custom_edits() {
        let graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut world = LogisticsWorld::new_city(&graph);

        for route in &world.routes {
            assert!(!route.to_dest_custom);
            assert!(!route.to_source_custom);
            let src_host = world.facilities[route.source_id].host_node;
            let dst_host = world.facilities[route.dest_id].host_node;
            assert!(graph.is_simple_path(src_host, dst_host, &route.to_dest_path));
            assert!(graph.is_simple_path(dst_host, src_host, &route.to_source_path));
            assert_eq!(
                graph.reverse_path_edges(&route.to_dest_path).as_ref(),
                Some(&route.to_source_path),
                "Initial outbound and return paths should mirror the exact same shortest corridor"
            );
        }

        // Build an alternate valid path from node 0 -> node 15 on the 4x4 grid (down first, then right).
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
        assert_ne!(custom_fwd, world.routes[0].to_dest_path);
        let orig_rev = world.routes[0].to_source_path.clone();

        // Reject invalid / disconnected path.
        assert!(!world.set_route_path(&graph, 0, RouteDirection::ToDestination, vec![find_road(0, 4)]));
        // Accept valid custom outbound path while preserving return path independently.
        assert!(world.set_route_path(&graph, 0, RouteDirection::ToDestination, custom_fwd.clone()));
        assert!(world.routes[0].to_dest_custom);
        assert_eq!(world.routes[0].to_dest_path, custom_fwd);
        assert!(!world.routes[0].to_source_custom);
        assert_eq!(world.routes[0].to_source_path, orig_rev);

        // Resetting restores the canonical shortest path.
        assert!(world.reset_route_path_to_shortest(&graph, 0, RouteDirection::ToDestination));
        assert!(!world.routes[0].to_dest_custom);
        assert_eq!(
            graph.reverse_path_edges(&world.routes[0].to_dest_path).as_ref(),
            Some(&world.routes[0].to_source_path)
        );
    }

    #[test]
    fn truck_licensing_and_route_upgrade_cost_rules() {
        let graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut world = LogisticsWorld::new_city(&graph);

        assert_eq!(TruckType::DEFAULT, TruckType::Light);
        assert_eq!(TruckType::DEFAULT.capacity(), 2);
        assert_eq!(TruckType::Medium.capacity(), 4);
        assert_eq!(TruckType::Heavy.capacity(), 6);
        assert!(world.is_truck_licensed(TruckType::Light));
        assert!(!world.is_truck_licensed(TruckType::Medium));
        assert!(!world.is_truck_licensed(TruckType::Heavy));
        assert_eq!(world.licensed_truck_count(), 1);
        assert_eq!(world.routes[0].truck_type, TruckType::Light);

        // Cannot license Box Truck without sufficient credits or license an already owned tier.
        world.credits = 100;
        assert!(!world.license_truck(TruckType::Medium));
        assert!(!world.license_truck(TruckType::Light));

        world.credits = 150;
        assert!(world.license_truck(TruckType::Medium));
        assert_eq!(world.credits, 30);
        assert!(world.is_truck_licensed(TruckType::Medium));
        assert_eq!(world.licensed_truck_count(), 2);
        assert!(!world.license_truck(TruckType::Medium));

        // Empty route switches for free, non-empty route requires paying uniform upgrade cost.
        assert!(!world.set_empty_route_truck_type(0, TruckType::Heavy, 0));
        assert!(!world.set_empty_route_truck_type(0, TruckType::Medium, 2));
        assert!(world.set_empty_route_truck_type(0, TruckType::Medium, 0));
        assert_eq!(world.routes[0].truck_type, TruckType::Medium);
        assert!(world.set_empty_route_truck_type(0, TruckType::Light, 0));

        // Upgrading 2 Light trucks ($50 base) to Box ($80 base) costs 2 * ($80 - $50) = $60.
        let expected_upgrade_cost = world.routes[0].upgrade_all_trucks_cost(2, TruckType::Medium);
        assert_eq!(expected_upgrade_cost, 60);
        world.credits = 59;
        assert!(world.try_upgrade_route_trucks(0, 2, TruckType::Medium).is_none());

        world.credits = 200;
        let upgraded = world
            .try_upgrade_route_trucks(0, 2, TruckType::Medium)
            .expect("Affordable route upgrade should succeed");
        assert_eq!(upgraded.2, TruckType::Medium);
        assert_eq!(upgraded.3, 60);
        assert_eq!(world.credits, 140);
        assert_eq!(world.routes[0].truck_type, TruckType::Medium);

        // Downgrading while active trucks run on the route is disallowed.
        assert!(world.try_upgrade_route_trucks(0, 2, TruckType::Light).is_none());
    }

    #[test]
    fn level1_facilities_split_across_river_and_pads_stay_dry_across_expansions() {
        use crate::road_graph::hash_seed;

        let check_all_facilities_dry_and_disjoint = |world: &LogisticsWorld, graph: &RoadGraph, label: &str| {
            let river = graph.river.as_ref().expect("organic map must have a river");
            for (fi, f) in world.facilities.iter().enumerate() {
                let host_pos = graph.nodes[f.host_node].position;
                let host_bank = river.side_of(host_pos);
                let half = f.block_size * 0.5;
                let pad_pts = [
                    f.block_center,
                    f.block_center + (-half) * f.right() + (-half) * f.fwd(),
                    f.block_center + half * f.right() + (-half) * f.fwd(),
                    f.block_center + half * f.right() + half * f.fwd(),
                    f.block_center + (-half) * f.right() + half * f.fwd(),
                ];
                for pt in pad_pts {
                    assert_eq!(
                        river.side_of(pt),
                        host_bank,
                        "{label}: facility {fi} ({}) crosses river bank",
                        f.name
                    );
                    assert!(
                        river.clears_point(pt, river.half_width + 2.0),
                        "{label}: facility {fi} ({}) pad point inside river",
                        f.name
                    );
                }
                let perimeter = [pad_pts[1], pad_pts[2], pad_pts[3], pad_pts[4], pad_pts[1]];
                assert!(
                    river.clears_polyline(&perimeter, river.half_width + 2.0),
                    "{label}: facility {fi} ({}) perimeter enters river",
                    f.name
                );
                let driveway = [host_pos, f.block_center];
                assert!(
                    river.clears_polyline(&driveway, river.half_width + 1.0),
                    "{label}: facility {fi} ({}) driveway enters river",
                    f.name
                );
            }

            for a in 0..world.facilities.len() {
                for b in (a + 1)..world.facilities.len() {
                    let fa = &world.facilities[a];
                    let fb = &world.facilities[b];
                    assert_ne!(fa.host_node, fb.host_node, "{label}: shared host node");
                    let sep = fa.block_size * 0.5 + fb.block_size * 0.5 + 8.0;
                    let dx = (fa.block_center.x - fb.block_center.x).abs();
                    let dy = (fa.block_center.y - fb.block_center.y).abs();
                    assert!(
                        dx >= sep || dy >= sep,
                        "{label}: facilities {} and {} overlap",
                        fa.name,
                        fb.name
                    );
                }
            }
        };

        let mut same_bank_count = 0usize;
        let mut opposite_bank_count = 0usize;

        for idx in 0..30u64 {
            let seed = hash_seed(&format!("river-logistics-{idx}"));
            let mut graph = RoadGraph::new_organic(seed, 1);
            let mut world = LogisticsWorld::new_city(&graph);
            let river = graph.river.as_ref().expect("organic map must have a river");

            let src1 = &world.facilities[world.source_id];
            let dst = &world.facilities[world.dest_id];
            if river.side_of(src1.block_center) == river.side_of(dst.block_center) {
                same_bank_count += 1;
            } else {
                opposite_bank_count += 1;
                assert!(
                    world.routes[0].to_dest_path.iter().any(|&ei| graph.edges[ei].bridge.is_some()),
                    "Opposite-bank Level 1 route 0 to_dest must cross at least one bridge (seed idx {idx})"
                );
                assert!(
                    world.routes[0].to_source_path.iter().any(|&ei| graph.edges[ei].bridge.is_some()),
                    "Opposite-bank Level 1 route 0 to_source must cross at least one bridge (seed idx {idx})"
                );
            }

            check_all_facilities_dry_and_disjoint(&world, &graph, &format!("L1 seed {idx}"));

            for step in 1..=3 {
                assert!(
                    world.expand_for_region(&mut graph),
                    "seed idx {idx} failed expansion step {step}"
                );
                check_all_facilities_dry_and_disjoint(&world, &graph, &format!("L{} seed {idx}", step + 1));
            }
            assert_eq!(world.facilities.len(), 7, "expected 7 facilities at Level 4 (seed idx {idx})");
        }

        assert!(
            same_bank_count >= 5,
            "Expected multiple seeds to place primary source and destination on the same riverbank, got {same_bank_count}/30"
        );
        assert!(
            opposite_bank_count >= 5,
            "Expected multiple seeds to place primary source and destination on opposite riverbanks, got {opposite_bank_count}/30"
        );
    }
}
