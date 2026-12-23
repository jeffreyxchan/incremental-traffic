//! Logistics facilities (Source Farms, Processing Plants, and Destination Hubs),
//! multi-tier cargo commodities, loading/unloading bays, smoothed per-minute delivery
//! rate telemetry, progression goals, node upgrades, and route definitions.

use macroquad::math::Vec2;

use crate::road_graph::{
    point_segment_dist_sq, BlockedFacilityZone, CompositeSpline1D, NodeId, RoadGraph, RoadId,
    Spline1D, SplineSample,
};

/// Deterministically selects which Tier-1 commodity chain leads Level 1 from `seed`.
pub fn starting_commodity_for_seed(seed: u64) -> CommodityKind {
    // Keep seed 0 (used by non-procedural grid test maps) starting with Circle.
    if seed == 0 {
        return CommodityKind::Circle;
    }
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    match x % 3 {
        0 => CommodityKind::Circle,
        1 => CommodityKind::Square,
        _ => CommodityKind::Triangle,
    }
}

/// Canonical numbered Source facility name (e.g. `"Circle Farm 1"`, `"Square Farm 2"`).
pub fn source_facility_name(commodity: CommodityKind, index_one_based: usize) -> String {
    format!("{} Farm {index_one_based}", commodity.label())
}

/// Canonical Processor facility name for a processed/combined commodity.
pub fn processor_facility_name(commodity: CommodityKind) -> &'static str {
    commodity.processor_name()
}

/// Canonical Destination facility name for a commodity chain.
pub fn destination_facility_name(commodity: CommodityKind) -> &'static str {
    commodity.destination_name()
}

/// Unique index of a [`LogisticsFacility`] inside [`LogisticsWorld::facilities`].
pub type FacilityId = usize;
/// Unique index of a [`LogisticsRoute`] inside [`LogisticsWorld::routes`].
pub type RouteId = usize;

/// Standardized timeout (seconds) for:
/// 1. Waiting at a Source/Processor bay before dispatching with partial/empty load.
/// 2. Waiting at a Destination/Processor bay when a truck arrives with zero cargo or full buffer.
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
/// Maximum number of destination chain slots tracked per progression goal (Levels 1..=4).
pub const MAX_GOAL_TARGETS: usize = 4;

/// Default multi-tier progression goals (Goals 1-4): starts at 3 items/min on Chain 1,
/// introduces Chain 2 (new resource or processed chain) at Level 2, and ramps up through
/// Tier-2/3 combining chains at Levels 3 and 4.
pub const DEFAULT_PROGRESSION_GOALS: [ProgressionGoal; 4] = [
    ProgressionGoal {
        targets_per_minute: [3.0, 0.0, 0.0, 0.0],
    },
    ProgressionGoal {
        targets_per_minute: [6.0, 3.0, 0.0, 0.0],
    },
    ProgressionGoal {
        targets_per_minute: [8.5, 4.0, 2.5, 0.0],
    },
    ProgressionGoal {
        targets_per_minute: [11.0, 5.5, 3.5, 2.5],
    },
];

/// Returns clamped 4-tier progression goals.
pub fn sanitize_progression_goals(goals: [ProgressionGoal; 4]) -> [ProgressionGoal; 4] {
    goals.map(ProgressionGoal::clamped)
}

/// Returns the default 4-tier progression goals.
pub fn default_goals_for(_starting_commodity: CommodityKind) -> [ProgressionGoal; 4] {
    DEFAULT_PROGRESSION_GOALS
}

/// Number of truck bays a Source or Destination facility starts with.
pub const INITIAL_FACILITY_BAYS: usize = 1;
/// Number of truck bays a Processor/Combiner starts with (serves inbound + outbound legs).
pub const INITIAL_PROCESSOR_BAYS: usize = 2;
/// Maximum number of truck bays a single facility can hold after upgrades.
pub const MAX_FACILITY_BAYS: usize = 6;

/// Starting funds so players can immediately experiment with upgrades and adding trucks.
pub const STARTING_CREDITS: u64 = 150;
/// Base payout earned for each Circle accepted at the Market.
pub const BASE_CIRCLE_PAYOUT: u64 = 10;
/// Base payout earned for each Square accepted at a Square Depot.
pub const BASE_SQUARE_PAYOUT: u64 = 15;

/// Default Farm/Processor storage capacities across upgrade levels 1 through 4.
pub const DEFAULT_STORAGE_CAPACITIES: [u32; 4] = [4, 8, 12, 16];
/// Multiplier applied to `max_inventory` for Processor per-input buffer capacity.
pub const PROCESSOR_INPUT_BUFFER_MULT: u32 = 2;
/// Minimum configurable Farm storage capacity for any upgrade level.
pub const MIN_STORAGE_CAPACITY: u32 = 1;
/// Maximum configurable Farm storage capacity for any upgrade level.
pub const MAX_STORAGE_CAPACITY: u32 = 96;

/// Default Farm/Processor item generation speeds (items/sec) across upgrade levels 1 through 4.
pub const DEFAULT_PRODUCTION_SPEEDS: [f32; 4] = [1.15, 1.65, 2.15, 2.65];
/// Minimum configurable Farm item generation speed for any upgrade level (items/sec).
pub const MIN_PRODUCTION_SPEED: f32 = 0.10;
/// Maximum configurable Farm item generation speed for any upgrade level (items/sec).
pub const MAX_PRODUCTION_SPEED: f32 = 10.00;

/// Default base Farm bay loading speed (items/sec).
pub const DEFAULT_BASE_LOADING_SPEED: f32 = 1.10;
/// Default base Destination/Processor bay unloading speed (items/sec).
pub const DEFAULT_BASE_UNLOADING_SPEED: f32 = 1.25;
/// Incremental loading/processor bay transfer speed added per upgrade.
pub const LOADING_SPEED_UPGRADE_STEP: f32 = 0.50;
/// Incremental unloading speed added per Destination Unloading Speed upgrade.
pub const UNLOADING_SPEED_UPGRADE_STEP: f32 = 0.60;
/// Minimum configurable base loading/unloading speed (items/sec).
pub const MIN_TRANSFER_SPEED: f32 = 0.10;
/// Maximum configurable base loading/unloading speed (items/sec).
pub const MAX_TRANSFER_SPEED: f32 = 5.00;

/// Single input ingredient requirement for a [`FacilityRecipe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecipeInput {
    pub commodity: CommodityKind,
    pub amount: u32,
}

/// Crafting/combining recipe converting 1 or 2 input commodities into `output`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FacilityRecipe {
    pub inputs: [Option<RecipeInput>; 2],
    pub output: CommodityKind,
}

impl FacilityRecipe {
    /// Returns the input slot index (`0` or `1`) accepting `commodity`, if any.
    #[inline]
    pub fn slot_for(&self, commodity: CommodityKind) -> Option<usize> {
        self.inputs
            .iter()
            .position(|slot| slot.is_some_and(|req| req.commodity == commodity))
    }

    /// Returns a compact human-readable recipe formula string (e.g. `"2x Square -> Block"` or
    /// `"Block + Circle -> Core"`).
    pub fn summary(&self) -> String {
        let lhs = match (self.inputs[0], self.inputs[1]) {
            (Some(a), Some(b)) => format!("{} + {}", format_input(a), format_input(b)),
            (Some(a), None) => format_input(a),
            (None, Some(b)) => format_input(b),
            (None, None) => String::from("None"),
        };
        format!("{lhs} -> {}", self.output.label())
    }
}

fn format_input(inp: RecipeInput) -> String {
    if inp.amount <= 1 {
        inp.commodity.label().to_string()
    } else {
        format!("{} {}", inp.amount, inp.commodity.label())
    }
}

/// Cargo shape/commodity types carried across raw farms, processors/combiners, and destinations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CommodityKind {
    // Tier 1 Raw
    Circle,
    Square,
    Triangle,
    // Tier 2 Processed (2 raw -> 1 crafted)
    Block,
    Ring,
    Prism,
    // Tier 3 Combiners (1 + 1 -> 1 combined)
    Gear,
    Beacon,
    Module,
    Core,
    Engine,
    Turbine,
    Dynamo,
    Optics,
    Alloy,
}

impl CommodityKind {
    pub const COUNT: usize = 15;

    pub const ALL: [CommodityKind; Self::COUNT] = [
        CommodityKind::Circle,
        CommodityKind::Square,
        CommodityKind::Triangle,
        CommodityKind::Block,
        CommodityKind::Ring,
        CommodityKind::Prism,
        CommodityKind::Gear,
        CommodityKind::Beacon,
        CommodityKind::Module,
        CommodityKind::Core,
        CommodityKind::Engine,
        CommodityKind::Turbine,
        CommodityKind::Dynamo,
        CommodityKind::Optics,
        CommodityKind::Alloy,
    ];

    pub const RAW_ALL: [CommodityKind; 3] = [
        CommodityKind::Circle,
        CommodityKind::Square,
        CommodityKind::Triangle,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn label(self) -> &'static str {
        match self {
            CommodityKind::Circle => "Circle",
            CommodityKind::Square => "Square",
            CommodityKind::Triangle => "Triangle",
            CommodityKind::Block => "Block",
            CommodityKind::Ring => "Ring",
            CommodityKind::Prism => "Prism",
            CommodityKind::Gear => "Gear",
            CommodityKind::Beacon => "Beacon",
            CommodityKind::Module => "Module",
            CommodityKind::Core => "Core",
            CommodityKind::Engine => "Engine",
            CommodityKind::Turbine => "Turbine",
            CommodityKind::Dynamo => "Dynamo",
            CommodityKind::Optics => "Optics",
            CommodityKind::Alloy => "Alloy",
        }
    }

    pub const fn short_tag(self) -> &'static str {
        match self {
            CommodityKind::Circle => "CIR",
            CommodityKind::Square => "SQR",
            CommodityKind::Triangle => "TRI",
            CommodityKind::Block => "BLK",
            CommodityKind::Ring => "RNG",
            CommodityKind::Prism => "PRS",
            CommodityKind::Gear => "GER",
            CommodityKind::Beacon => "BCN",
            CommodityKind::Module => "MOD",
            CommodityKind::Core => "COR",
            CommodityKind::Engine => "ENG",
            CommodityKind::Turbine => "TRB",
            CommodityKind::Dynamo => "DYN",
            CommodityKind::Optics => "OPT",
            CommodityKind::Alloy => "ALY",
        }
    }

    pub const fn plural_lower(self) -> &'static str {
        match self {
            CommodityKind::Circle => "circles",
            CommodityKind::Square => "squares",
            CommodityKind::Triangle => "triangles",
            CommodityKind::Block => "blocks",
            CommodityKind::Ring => "rings",
            CommodityKind::Prism => "prisms",
            CommodityKind::Gear => "gears",
            CommodityKind::Beacon => "beacons",
            CommodityKind::Module => "modules",
            CommodityKind::Core => "cores",
            CommodityKind::Engine => "engines",
            CommodityKind::Turbine => "turbines",
            CommodityKind::Dynamo => "dynamos",
            CommodityKind::Optics => "optics",
            CommodityKind::Alloy => "alloys",
        }
    }

    /// Supply-chain depth tier (`1` = raw farm, `2` = single-input processor, `3` = 2-input combiner).
    pub const fn tier(self) -> u8 {
        match self {
            CommodityKind::Circle | CommodityKind::Square | CommodityKind::Triangle => 1,
            CommodityKind::Block | CommodityKind::Ring | CommodityKind::Prism => 2,
            CommodityKind::Gear
            | CommodityKind::Beacon
            | CommodityKind::Module
            | CommodityKind::Core
            | CommodityKind::Engine
            | CommodityKind::Turbine
            | CommodityKind::Dynamo
            | CommodityKind::Optics
            | CommodityKind::Alloy => 3,
        }
    }

    /// Distinct accent RGB (`0..1`) used across HUD badges, facility emblems, route pins, and cargo.
    pub const fn accent_rgb(self) -> [f32; 3] {
        match self {
            CommodityKind::Circle => [0.22, 0.80, 0.44],   // Emerald green
            CommodityKind::Square => [0.24, 0.68, 0.96],   // Sky blue
            CommodityKind::Triangle => [0.96, 0.66, 0.16], // Amber gold
            CommodityKind::Block => [0.62, 0.44, 0.96],    // Indigo violet
            CommodityKind::Ring => [0.16, 0.84, 0.86],     // Bright cyan
            CommodityKind::Prism => [0.92, 0.36, 0.78],    // Magenta crystal
            CommodityKind::Gear => [0.96, 0.46, 0.18],     // Forged orange
            CommodityKind::Beacon => [0.98, 0.82, 0.20],   // Radiant yellow
            CommodityKind::Module => [0.20, 0.86, 0.68],   // Mint teal
            CommodityKind::Core => [0.54, 0.34, 0.94],     // Deep violet
            CommodityKind::Engine => [0.94, 0.30, 0.34],   // Crimson alloy
            CommodityKind::Turbine => [0.28, 0.50, 0.96],  // Cobalt blue
            CommodityKind::Dynamo => [0.58, 0.88, 0.26],   // Electric lime
            CommodityKind::Optics => [0.42, 0.90, 0.98],   // Laser ice
            CommodityKind::Alloy => [0.92, 0.52, 0.62],    // Rose titanium
        }
    }

    /// Base payout earned when a unit is accepted at its final Destination.
    pub const fn base_payout(self) -> u64 {
        match self {
            CommodityKind::Circle => BASE_CIRCLE_PAYOUT,
            CommodityKind::Square => BASE_SQUARE_PAYOUT,
            CommodityKind::Triangle => 14,
            CommodityKind::Block => 28,
            CommodityKind::Ring => 26,
            CommodityKind::Prism => 28,
            CommodityKind::Gear => 38,
            CommodityKind::Beacon => 38,
            CommodityKind::Module => 40,
            CommodityKind::Core => 52,
            CommodityKind::Engine => 54,
            CommodityKind::Turbine => 50,
            CommodityKind::Dynamo => 50,
            CommodityKind::Optics => 52,
            CommodityKind::Alloy => 52,
        }
    }

    /// Handling fee awarded immediately when a truck delivers an input item to a Processor.
    pub const fn handling_payout(self) -> u64 {
        match self.tier() {
            1 => 4,
            2 => 7,
            _ => 10,
        }
    }

    /// Base cost to purchase the first truck on a route hauling this commodity.
    pub const fn base_truck_cost(self) -> u64 {
        match self {
            CommodityKind::Circle => 50,
            CommodityKind::Triangle => 60,
            CommodityKind::Square => 65,
            CommodityKind::Block | CommodityKind::Ring | CommodityKind::Prism => 75,
            CommodityKind::Gear | CommodityKind::Beacon | CommodityKind::Module => 85,
            CommodityKind::Core
            | CommodityKind::Engine
            | CommodityKind::Turbine
            | CommodityKind::Dynamo
            | CommodityKind::Optics
            | CommodityKind::Alloy => 95,
        }
    }

    /// Canonical Processor facility name for crafted/combined commodities.
    pub const fn processor_name(self) -> &'static str {
        match self {
            CommodityKind::Block => "Block Press",
            CommodityKind::Ring => "Ring Mill",
            CommodityKind::Prism => "Prism Forge",
            CommodityKind::Gear => "Gear Works",
            CommodityKind::Beacon => "Beacon Lab",
            CommodityKind::Module => "Assembly Plant",
            CommodityKind::Core => "Core Plant",
            CommodityKind::Engine => "Engine Works",
            CommodityKind::Turbine => "Turbine Plant",
            CommodityKind::Dynamo => "Dynamo Works",
            CommodityKind::Optics => "Optics Foundry",
            CommodityKind::Alloy => "Alloy Smelter",
            CommodityKind::Circle | CommodityKind::Square | CommodityKind::Triangle => "Processor",
        }
    }

    /// Canonical Destination facility name for this commodity.
    pub const fn destination_name(self) -> &'static str {
        match self {
            CommodityKind::Circle => "Circle Market",
            CommodityKind::Square => "Square Depot",
            CommodityKind::Triangle => "Triangle Bazaar",
            CommodityKind::Block => "Train Station",
            CommodityKind::Ring => "Clocktower",
            CommodityKind::Prism => "Observatory",
            CommodityKind::Gear => "Workshop",
            CommodityKind::Beacon => "Harbor Port",
            CommodityKind::Module => "Tech Hub",
            CommodityKind::Core => "Spaceport",
            CommodityKind::Engine => "Grand Terminal",
            CommodityKind::Turbine => "Power Grid",
            CommodityKind::Dynamo => "Metro Substation",
            CommodityKind::Optics => "Relay Array",
            CommodityKind::Alloy => "Skyfoundry",
        }
    }

    /// Returns the processing/combining recipe that crafts `self`, or `None` for Tier-1 raw goods.
    pub const fn recipe(self) -> Option<FacilityRecipe> {
        const fn ri(commodity: CommodityKind, amount: u32) -> Option<RecipeInput> {
            Some(RecipeInput { commodity, amount })
        }
        match self {
            CommodityKind::Circle | CommodityKind::Square | CommodityKind::Triangle => None,
            CommodityKind::Block => Some(FacilityRecipe {
                inputs: [ri(CommodityKind::Square, 2), None],
                output: CommodityKind::Block,
            }),
            CommodityKind::Ring => Some(FacilityRecipe {
                inputs: [ri(CommodityKind::Circle, 2), None],
                output: CommodityKind::Ring,
            }),
            CommodityKind::Prism => Some(FacilityRecipe {
                inputs: [ri(CommodityKind::Triangle, 2), None],
                output: CommodityKind::Prism,
            }),
            CommodityKind::Gear => Some(FacilityRecipe {
                inputs: [ri(CommodityKind::Circle, 1), ri(CommodityKind::Square, 1)],
                output: CommodityKind::Gear,
            }),
            CommodityKind::Beacon => Some(FacilityRecipe {
                inputs: [ri(CommodityKind::Circle, 1), ri(CommodityKind::Triangle, 1)],
                output: CommodityKind::Beacon,
            }),
            CommodityKind::Module => Some(FacilityRecipe {
                inputs: [ri(CommodityKind::Square, 1), ri(CommodityKind::Triangle, 1)],
                output: CommodityKind::Module,
            }),
            CommodityKind::Core => Some(FacilityRecipe {
                inputs: [ri(CommodityKind::Block, 1), ri(CommodityKind::Circle, 1)],
                output: CommodityKind::Core,
            }),
            CommodityKind::Engine => Some(FacilityRecipe {
                inputs: [ri(CommodityKind::Block, 1), ri(CommodityKind::Triangle, 1)],
                output: CommodityKind::Engine,
            }),
            CommodityKind::Turbine => Some(FacilityRecipe {
                inputs: [ri(CommodityKind::Ring, 1), ri(CommodityKind::Square, 1)],
                output: CommodityKind::Turbine,
            }),
            CommodityKind::Dynamo => Some(FacilityRecipe {
                inputs: [ri(CommodityKind::Ring, 1), ri(CommodityKind::Triangle, 1)],
                output: CommodityKind::Dynamo,
            }),
            CommodityKind::Optics => Some(FacilityRecipe {
                inputs: [ri(CommodityKind::Prism, 1), ri(CommodityKind::Circle, 1)],
                output: CommodityKind::Optics,
            }),
            CommodityKind::Alloy => Some(FacilityRecipe {
                inputs: [ri(CommodityKind::Prism, 1), ri(CommodityKind::Square, 1)],
                output: CommodityKind::Alloy,
            }),
        }
    }

    /// Maps a Tier-1 raw commodity to its Tier-2 single-input processed counterpart.
    pub const fn tier2_upgrade(self) -> Option<CommodityKind> {
        match self {
            CommodityKind::Square => Some(CommodityKind::Block),
            CommodityKind::Circle => Some(CommodityKind::Ring),
            CommodityKind::Triangle => Some(CommodityKind::Prism),
            _ => None,
        }
    }

    /// Looks up the Tier-3 2-input combiner that combines `(a, b)`, in either order.
    pub fn combiner_for(a: CommodityKind, b: CommodityKind) -> Option<CommodityKind> {
        if a == b {
            return None;
        }
        CommodityKind::ALL.into_iter().find(|&cand| {
            let Some(rec) = cand.recipe() else {
                return false;
            };
            match (rec.inputs[0], rec.inputs[1]) {
                (Some(i0), Some(i1)) => {
                    (i0.commodity == a && i1.commodity == b)
                        || (i0.commodity == b && i1.commodity == a)
                }
                _ => false,
            }
        })
    }
}

/// Functional role of a logistics facility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FacilityKind {
    /// Generates raw Tier-1 commodities directly into local output inventory.
    Source,
    /// Accepts 1 or 2 input commodities into finite buffers and crafts its output commodity.
    Processor,
    /// Final destination that immediately accepts delivered finished items.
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

/// Target delivery throughput (items/minute) required to complete a single progression goal tier
/// across the active destination chains `[Chain 1, Chain 2, Chain 3, Chain 4]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProgressionGoal {
    pub targets_per_minute: [f32; MAX_GOAL_TARGETS],
}

impl ProgressionGoal {
    #[allow(dead_code)]
    pub const fn zero() -> Self {
        Self {
            targets_per_minute: [0.0; MAX_GOAL_TARGETS],
        }
    }

    pub fn from_targets(targets_per_minute: [f32; MAX_GOAL_TARGETS]) -> Self {
        Self { targets_per_minute }.clamped()
    }

    pub fn clamped(self) -> Self {
        let clamp_rate = |v: f32| {
            if v.is_finite() {
                v.clamp(MIN_GOAL_RATE, MAX_GOAL_RATE)
            } else {
                MIN_GOAL_RATE
            }
        };
        Self {
            targets_per_minute: self.targets_per_minute.map(clamp_rate),
        }
    }

    /// Returns true if all active required targets (`<= active_slots`, or all if `active_slots == 0`) are met.
    #[inline]
    pub fn is_met_for_rates(
        &self,
        rates: [f32; MAX_GOAL_TARGETS],
        active_slots: usize,
    ) -> bool {
        let check_len = if active_slots == 0 {
            MAX_GOAL_TARGETS
        } else {
            active_slots.min(MAX_GOAL_TARGETS)
        };
        for i in 0..check_len {
            let req = self.targets_per_minute[i];
            if req > 0.0 && rates[i] + 1e-4 < req {
                return false;
            }
        }
        true
    }

    #[allow(dead_code)]
    #[inline]
    pub fn is_met(&self, rates: [f32; MAX_GOAL_TARGETS]) -> bool {
        self.is_met_for_rates(rates, MAX_GOAL_TARGETS)
    }

    /// Normalized `[0..1]` completion progress toward this goal across active required chains.
    pub fn progress_for_rates(
        &self,
        rates: [f32; MAX_GOAL_TARGETS],
        active_slots: usize,
    ) -> f32 {
        let check_len = if active_slots == 0 {
            MAX_GOAL_TARGETS
        } else {
            active_slots.min(MAX_GOAL_TARGETS)
        };
        let mut any_req = false;
        let mut min_frac = 1.0f32;
        for i in 0..check_len {
            let req = self.targets_per_minute[i];
            if req > 0.0 {
                any_req = true;
                min_frac = min_frac.min((rates[i] / req).clamp(0.0, 1.0));
            }
        }
        if any_req {
            min_frac
        } else {
            1.0
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub fn progress(&self, rates: [f32; MAX_GOAL_TARGETS]) -> f32 {
        self.progress_for_rates(rates, MAX_GOAL_TARGETS)
    }
}

/// Event emitted whenever a progression goal tier is reached.
/// Reaching Levels 1-3 unlocks map expansion; reaching Level 4 completes all progression goals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoalCompletedEvent {
    pub goal_index: usize,
    pub goal_number: usize,
    pub goal: ProgressionGoal,
    pub actual_rates: [f32; MAX_GOAL_TARGETS],
}

/// Categorizes the supply-tree archetype introduced at an expansion step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorldBranchStyle {
    /// Introduces a new Tier-1 Source + Tier-2 Processor + Destination (e.g. Square -> Block Press -> Train Station).
    NewMultiTierChain,
    /// Upgrades an already-unlocked Tier-1 commodity into Tier-2 (+ a new helper Farm).
    UpgradeExistingToTier2,
    /// Introduces a fresh Tier-1 raw chain (`Farm -> Destination`) on an independent road corridor.
    NewRawChain,
    /// Introduces a 2-input Combiner (optionally with an extra Farm) crafting a Tier-3 product.
    CombineUnlockedToTier3,
}

/// Describes what a specific map expansion step (Level 1->2, 2->3, or 3->4) adds to the world.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpansionBlueprint {
    pub style: WorldBranchStyle,
    /// New Destination commodity unlocked at this tier (`D2`, `D3`, or `D4`).
    pub new_destination: CommodityKind,
    /// New Tier-1 Source Farms spawned during this expansion.
    pub new_sources: Vec<CommodityKind>,
    /// Optional Processor or Combiner facility crafted during this expansion.
    pub new_processor: Option<CommodityKind>,
    /// Recipe inputs to connect from already-unlocked producers (`Source` or `Processor`).
    pub reuse_existing_inputs: Vec<CommodityKind>,
}

/// Pre-planned 4-level commodity tree deterministically derived from map seed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorldTreePlan {
    pub starting_commodity: CommodityKind,
    /// Blueprints for `[Level 1->2, Level 2->3, Level 3->4]`.
    pub expansions: [ExpansionBlueprint; 3],
}

impl WorldTreePlan {
    /// Returns the ordered final destination commodities `[D1, D2, D3, D4]` for Levels 1..=4.
    pub fn destination_commodities(&self) -> [CommodityKind; 4] {
        [
            self.starting_commodity,
            self.expansions[0].new_destination,
            self.expansions[1].new_destination,
            self.expansions[2].new_destination,
        ]
    }
}

/// Summary of everything unlocked when the player presses Expand Map to advance a world level.
#[derive(Clone, Debug, PartialEq)]
pub struct LevelUnlockSummary {
    pub previous_level: u32,
    pub new_level: u32,
    pub previous_goal: ProgressionGoal,
    pub new_goal: ProgressionGoal,
    pub active_chains: Vec<CommodityKind>,
    pub unlocked_intersections: bool,
    pub new_commodity: Option<CommodityKind>,
    pub new_recipe: Option<FacilityRecipe>,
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

    /// Evaluates the active goal tier against current smoothed delivery rates across active chains.
    /// When Goals 1-3 are reached, marks `completed[idx] = true` and emits a [`GoalCompletedEvent`]
    /// to unlock map expansion without advancing `current_goal_index` until expansion occurs.
    /// Reaching Goal 4 completes all progression tiers.
    pub fn evaluate_for_slots(&mut self, actual_rates: [f32; MAX_GOAL_TARGETS], active_slots: usize) {
        let idx = self.current_goal_index;
        if idx >= self.goals.len() {
            return;
        }
        let goal = self.goals[idx];
        if !self.completed[idx] && goal.is_met_for_rates(actual_rates, active_slots) {
            self.completed[idx] = true;
            self.pending_events.push(GoalCompletedEvent {
                goal_index: idx,
                goal_number: idx + 1,
                goal,
                actual_rates,
            });
            if idx + 1 == self.goals.len() {
                self.current_goal_index = self.goals.len();
            }
        }
    }

    #[allow(dead_code)]
    pub fn evaluate(&mut self, actual_rates: [f32; MAX_GOAL_TARGETS]) {
        self.evaluate_for_slots(actual_rates, MAX_GOAL_TARGETS);
    }

    pub fn drain_events(&mut self) -> Vec<GoalCompletedEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// Upgradeable attributes available inside a Source, Processor, or Destination node popup menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeUpgradeKind {
    /// Source or Processor: increases commodity generation/crafting rate (items/s).
    ProductionSpeed,
    /// Source or Processor: expands maximum output (and Processor input buffer) storage.
    StorageCapacity,
    /// Source or Processor: increases bay loading (and Processor input unloading) throughput (items/s).
    LoadingSpeed,
    /// Destination: increases bay unloading throughput (items/s).
    UnloadingSpeed,
    /// Source, Processor, or Destination: adds another physical truck bay stall (up to `MAX_FACILITY_BAYS`).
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

/// A logistics hub (Farm, Processor, or Destination) linked to a host [`IntersectionNode`] on the road graph.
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
    /// Current integer output inventory available for pickup (Source/Processor).
    pub inventory: u32,
    /// Maximum stored output inventory (0 for Destinations).
    pub max_inventory: u32,
    /// Recipe definition when `kind == FacilityKind::Processor`.
    pub recipe: Option<FacilityRecipe>,
    /// Current buffered input items per recipe slot `[slot0, slot1]` (Processor only).
    pub input_inventories: [u32; 2],
    /// Maximum items stored per input slot (Processor only; 0 otherwise).
    pub max_input_inventory: u32,
    /// Production or crafting rate in items per second (0.0 for Destinations).
    pub production_rate: f32,
    /// Fractional accumulator for deterministic production/crafting ticks.
    pub production_accum: f32,
    /// Loading or unloading throughput per bay (items per second).
    pub transfer_rate: f32,
    /// Lifetime items produced/crafted (Source/Processor) or accepted (Destination).
    pub total_produced: u64,
    pub total_delivered: u64,
    /// Visual pulse timer `[0..1]` triggered whenever an item is produced, crafted, or accepted.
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

    /// Advances commodity production (for Sources), recipe crafting (for Processors), and pulse decay.
    pub fn update(&mut self, dt: f32) {
        self.activity_pulse = (self.activity_pulse - dt * 2.2).max(0.0);

        match self.kind {
            FacilityKind::Source if self.production_rate > 0.0 => {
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
            FacilityKind::Processor if self.production_rate > 0.0 => {
                if let Some(recipe) = self.recipe {
                    let has_room_and_inputs = |inv: u32, max_inv: u32, inputs: &[u32; 2]| -> bool {
                        if inv >= max_inv {
                            return false;
                        }
                        for (slot, req_opt) in recipe.inputs.iter().enumerate() {
                            if let Some(req) = req_opt {
                                if inputs[slot] < req.amount {
                                    return false;
                                }
                            }
                        }
                        true
                    };
                    if has_room_and_inputs(
                        self.inventory,
                        self.max_inventory,
                        &self.input_inventories,
                    ) {
                        self.production_accum += self.production_rate * dt;
                        while self.production_accum >= 1.0
                            && has_room_and_inputs(
                                self.inventory,
                                self.max_inventory,
                                &self.input_inventories,
                            )
                        {
                            self.production_accum -= 1.0;
                            for (slot, req_opt) in recipe.inputs.iter().enumerate() {
                                if let Some(req) = req_opt {
                                    self.input_inventories[slot] -= req.amount;
                                }
                            }
                            self.inventory += 1;
                            self.total_produced += 1;
                            self.activity_pulse = 1.0;
                        }
                    } else {
                        self.production_accum = self.production_accum.min(0.99);
                    }
                }
            }
            _ => {}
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

    /// Removes one unit of output commodity from Source or Processor inventory if available.
    pub fn take_one_item(&mut self) -> bool {
        if matches!(self.kind, FacilityKind::Source | FacilityKind::Processor)
            && self.inventory > 0
        {
            self.inventory -= 1;
            true
        } else {
            false
        }
    }

    /// Returns the Processor input slot index accepting `commodity`, if this facility is a matching Processor.
    #[inline]
    pub fn input_slot_for(&self, commodity: CommodityKind) -> Option<usize> {
        if self.kind != FacilityKind::Processor {
            return None;
        }
        self.recipe.and_then(|rec| rec.slot_for(commodity))
    }

    /// Returns true if this Processor's buffer for `commodity` has free space.
    #[allow(dead_code)]
    #[inline]
    pub fn can_accept_input(&self, commodity: CommodityKind) -> bool {
        self.input_slot_for(commodity)
            .is_some_and(|slot| self.input_inventories[slot] < self.max_input_inventory)
    }

    /// Accepts one delivered input commodity into a Processor's finite buffer if space remains.
    pub fn accept_input_item(&mut self, commodity: CommodityKind) -> bool {
        let Some(slot) = self.input_slot_for(commodity) else {
            return false;
        };
        if self.input_inventories[slot] >= self.max_input_inventory {
            return false;
        }
        self.input_inventories[slot] += 1;
        self.total_delivered = self.total_delivered.saturating_add(1);
        self.activity_pulse = 1.0;
        true
    }

    /// Clears output and input buffers (used by debug clear stock shortcut).
    pub fn clear_buffers(&mut self) {
        self.inventory = 0;
        self.input_inventories = [0, 0];
        self.production_accum = 0.0;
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
/// seeded supply tree plan, and multi-tier progression goals.
#[derive(Clone, Debug)]
pub struct LogisticsWorld {
    pub facilities: Vec<LogisticsFacility>,
    pub routes: Vec<LogisticsRoute>,
    /// Starting Level 1 supply chain commodity chosen deterministically from map seed.
    pub starting_commodity: CommodityKind,
    /// Pre-generated 4-level resource tree blueprint deterministically derived from map seed.
    pub world_plan: WorldTreePlan,
    /// Number of map expansions performed so far (deterministically replayed on save load).
    pub expansion_count: u32,
    #[allow(dead_code)]
    pub source_id: FacilityId,
    #[allow(dead_code)]
    pub dest_id: FacilityId,
    /// Player funds earned from deliveries, spent on node upgrades and route trucks.
    pub credits: u64,
    /// Per-commodity final Destination payout table indexed by `CommodityKind::index()`.
    pub payouts: [u64; CommodityKind::COUNT],
    /// Configured Farm/Processor output capacities for upgrade levels 1 through 4.
    pub storage_capacities: [u32; 4],
    /// Configured Farm/Processor generation speeds (items/s) for upgrade levels 1 through 4.
    pub production_speeds: [f32; 4],
    /// Configured base Farm/Processor loading rate per bay (items/s) before node upgrades.
    pub base_loading_speed: f32,
    /// Configured base Destination unloading rate per bay (items/s) before node upgrades.
    pub base_unloading_speed: f32,
    /// Per-commodity Destination throughput trackers indexed by `CommodityKind::index()`.
    pub delivery_rates: [DeliveryRateTracker; CommodityKind::COUNT],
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

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Deterministically builds a random 4-level commodity expansion tree from `(seed, starting_commodity)`.
/// Level 2 always unlocks a new resource or Tier-2 processor chain; Levels 3 and 4 weave in
/// Tier-2 processors and 2-input Tier-3 combiners so every seed guarantees multi-tier and
/// combined supply chains by Level 4.
pub fn build_world_tree_plan(seed: u64, starting_commodity: CommodityKind) -> WorldTreePlan {
    let r1 = if starting_commodity.tier() == 1 {
        starting_commodity
    } else {
        CommodityKind::Circle
    };
    let others: [CommodityKind; 2] = match r1 {
        CommodityKind::Circle => [CommodityKind::Square, CommodityKind::Triangle],
        CommodityKind::Square => [CommodityKind::Circle, CommodityKind::Triangle],
        _ => [CommodityKind::Circle, CommodityKind::Square],
    };

    let mut rng = seed
        ^ 0xd6e8_feb8_6659_fd93
        ^ (r1.index() as u64).wrapping_mul(0xa076_1d64_78bd_642f);

    let (r2, r3) = if seed == 0 {
        (CommodityKind::Square, CommodityKind::Triangle)
    } else if (splitmix64(&mut rng) & 1) == 0 {
        (others[0], others[1])
    } else {
        (others[1], others[0])
    };

    let mut raw_present: Vec<CommodityKind> = vec![r1];
    let mut tier2_present: Vec<CommodityKind> = Vec::new();
    let mut dest_present: Vec<CommodityKind> = vec![r1];

    // --- Level 2 blueprint ---
    let lv2_roll = if seed == 0 {
        0u64
    } else {
        splitmix64(&mut rng) % 4
    };
    let exp1 = match lv2_roll {
        // ~50%: Introduce a fresh Tier-1 raw + Tier-2 Processor -> Destination (e.g. Square -> Block Press -> Train Station).
        0 | 1 => {
            let p2 = r2.tier2_upgrade().unwrap();
            raw_present.push(r2);
            tier2_present.push(p2);
            dest_present.push(p2);
            ExpansionBlueprint {
                style: WorldBranchStyle::NewMultiTierChain,
                new_destination: p2,
                new_sources: vec![r2],
                new_processor: Some(p2),
                reuse_existing_inputs: Vec::new(),
            }
        }
        // ~25%: Upgrade Lv1 resource into its Tier-2 Processor + add Farm 3 to supply it.
        2 => {
            let p1 = r1.tier2_upgrade().unwrap();
            tier2_present.push(p1);
            dest_present.push(p1);
            ExpansionBlueprint {
                style: WorldBranchStyle::UpgradeExistingToTier2,
                new_destination: p1,
                new_sources: vec![r1],
                new_processor: Some(p1),
                reuse_existing_inputs: Vec::new(),
            }
        }
        // ~25%: Introduce a 2nd Tier-1 raw chain ready for combining in Level 3.
        _ => {
            raw_present.push(r2);
            dest_present.push(r2);
            ExpansionBlueprint {
                style: WorldBranchStyle::NewRawChain,
                new_destination: r2,
                new_sources: vec![r2],
                new_processor: None,
                reuse_existing_inputs: Vec::new(),
            }
        }
    };

    // Helper generating all valid next expansions for Level 3 or Level 4.
    let mut pick_next_expansion = |is_level4: bool, rng: &mut u64| -> ExpansionBlueprint {
        let has_tier3 = dest_present.iter().any(|c| c.tier() == 3);
        let has_tier2 = !tier2_present.is_empty();

        let mut combiner_candidates: Vec<(u32, ExpansionBlueprint)> = Vec::new();
        let mut tier2_candidates: Vec<(u32, ExpansionBlueprint)> = Vec::new();

        // 1. Tier-3 Combiner pairing an already-built Tier-2 Processor with a raw input.
        for &t2 in &tier2_present {
            for &raw_b in &CommodityKind::RAW_ALL {
                let Some(comb) = CommodityKind::combiner_for(t2, raw_b) else {
                    continue;
                };
                if dest_present.contains(&comb) {
                    continue;
                }
                // Spawn a new Farm for `raw_b` (which both unlocks `raw_b` if new AND prevents starving
                // existing `raw_b` markets) and connect the existing `t2` Processor to the Combiner.
                let weight = if !raw_present.contains(&raw_b) {
                    6
                } else {
                    5
                };
                combiner_candidates.push((
                    weight,
                    ExpansionBlueprint {
                        style: WorldBranchStyle::CombineUnlockedToTier3,
                        new_destination: comb,
                        new_sources: vec![raw_b],
                        new_processor: Some(comb),
                        reuse_existing_inputs: vec![t2],
                    },
                ));
            }
        }

        // 2. Tier-3 Combiner pairing an already-present raw commodity `ra` with another raw commodity `rb`.
        for &ra in &raw_present {
            for &rb in &CommodityKind::RAW_ALL {
                if ra == rb {
                    continue;
                }
                let Some(comb) = CommodityKind::combiner_for(ra, rb) else {
                    continue;
                };
                if dest_present.contains(&comb) {
                    continue;
                }
                // Spawn a new Source for `rb` (unlocks `rb` if missing or boosts supply if present) and reuse `ra`.
                let weight = if !raw_present.contains(&rb) { 5 } else { 3 };
                combiner_candidates.push((
                    weight,
                    ExpansionBlueprint {
                        style: WorldBranchStyle::CombineUnlockedToTier3,
                        new_destination: comb,
                        new_sources: vec![rb],
                        new_processor: Some(comb),
                        reuse_existing_inputs: vec![ra],
                    },
                ));
            }
        }

        // 3. Another Tier-2 single-input Processor chain.
        for &raw_x in &[r2, r3, r1] {
            let Some(px) = raw_x.tier2_upgrade() else {
                continue;
            };
            if tier2_present.contains(&px) || dest_present.contains(&px) {
                continue;
            }
            let style = if raw_present.contains(&raw_x) {
                WorldBranchStyle::UpgradeExistingToTier2
            } else {
                WorldBranchStyle::NewMultiTierChain
            };
            let weight = if !raw_present.contains(&raw_x) { 4 } else { 2 };
            tier2_candidates.push((
                weight,
                ExpansionBlueprint {
                    style,
                    new_destination: px,
                    new_sources: vec![raw_x],
                    new_processor: Some(px),
                    reuse_existing_inputs: Vec::new(),
                },
            ));
        }

        let pool: Vec<(u32, ExpansionBlueprint)> = if is_level4 && !has_tier3 && !combiner_candidates.is_empty() {
            combiner_candidates
        } else if is_level4 && !has_tier2 && !tier2_candidates.is_empty() {
            tier2_candidates
        } else {
            let mut merged = Vec::new();
            merged.extend(combiner_candidates);
            if !is_level4 || splitmix64(rng) % 5 == 0 {
                merged.extend(tier2_candidates);
            }
            if merged.is_empty() {
                // Guarantee non-empty fallback across any edge case.
                let fallback_raw = r3;
                let fallback_p = fallback_raw.tier2_upgrade().unwrap();
                vec![(
                    1,
                    ExpansionBlueprint {
                        style: WorldBranchStyle::NewMultiTierChain,
                        new_destination: fallback_p,
                        new_sources: vec![fallback_raw],
                        new_processor: Some(fallback_p),
                        reuse_existing_inputs: Vec::new(),
                    },
                )]
            } else {
                merged
            }
        };

        let total_w: u32 = pool.iter().map(|(w, _)| *w).sum::<u32>().max(1);
        let mut pick = (splitmix64(rng) % total_w as u64) as u32;
        let chosen = pool
            .into_iter()
            .find(|(w, _)| {
                if pick < *w {
                    true
                } else {
                    pick -= *w;
                    false
                }
            })
            .unwrap()
            .1;

        for &src_c in &chosen.new_sources {
            if !raw_present.contains(&src_c) {
                raw_present.push(src_c);
            }
        }
        if let Some(p) = chosen.new_processor {
            if p.tier() == 2 && !tier2_present.contains(&p) {
                tier2_present.push(p);
            }
        }
        dest_present.push(chosen.new_destination);
        chosen
    };

    let exp2 = pick_next_expansion(false, &mut rng);
    let exp3 = pick_next_expansion(true, &mut rng);

    WorldTreePlan {
        starting_commodity: r1,
        expansions: [exp1, exp2, exp3],
    }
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

    /// Creates a Level 1 city whose starting supply chain and 4-level expansion tree vary
    /// deterministically by map seed.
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
            InitialWorldMode::LevelOneDualSources(c) => {
                if c.tier() == 1 {
                    c
                } else {
                    CommodityKind::Circle
                }
            }
        };
        let dual_sources = matches!(mode, InitialWorldMode::LevelOneDualSources(_));
        let world_plan = build_world_tree_plan(graph.seed, starting_commodity);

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
                recipe: None,
                input_inventories: [0, 0],
                max_input_inventory: 0,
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
            recipe: None,
            input_inventories: [0, 0],
            max_input_inventory: 0,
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

        let base_truck_cost = starting_commodity.base_truck_cost();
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
        let payouts = CommodityKind::ALL.map(CommodityKind::base_payout);
        let delivery_rates = [DeliveryRateTracker::default(); CommodityKind::COUNT];

        Self {
            facilities,
            routes,
            starting_commodity,
            world_plan,
            expansion_count: 0,
            source_id,
            dest_id,
            credits: STARTING_CREDITS,
            payouts,
            storage_capacities,
            production_speeds,
            base_loading_speed,
            base_unloading_speed,
            delivery_rates,
            progression: GoalProgression::new(default_goals_for(starting_commodity)),
            licensed_trucks: [true, false, false],
            cached_graph_revision: graph.geometry_revision,
        }
    }

    /// Recomputes `world_plan` deterministically from `seed` and current `starting_commodity` (e.g. on save load).
    #[allow(dead_code)]
    pub fn rebuild_world_plan_for_seed(&mut self, seed: u64) {
        self.world_plan = build_world_tree_plan(seed, self.starting_commodity);
    }

    /// Current world progression level (`1..=4`).
    #[inline]
    pub fn world_level(&self) -> u32 {
        (self.expansion_count + 1).min(MAX_MAP_EXPANSIONS + 1)
    }

    /// Returns what the next Expand Map step will unlock, or `None` at max level (Level 4).
    pub fn next_expansion_step(&self) -> Option<ExpansionBlueprint> {
        self.world_plan
            .expansions
            .get(self.expansion_count as usize)
            .cloned()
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

    /// Returns ordered final destination commodities currently active in the world `[D1, D2, ...]`.
    pub fn active_destination_commodities(&self) -> Vec<CommodityKind> {
        self.facilities
            .iter()
            .filter(|f| f.kind == FacilityKind::Destination)
            .map(|f| f.commodity)
            .collect()
    }

    /// Returns current delivery rates `[rate(D1), rate(D2), rate(D3), rate(D4)]` across unlocked chains.
    pub fn goal_rates_array(&self) -> [f32; MAX_GOAL_TARGETS] {
        let mut rates = [0.0f32; MAX_GOAL_TARGETS];
        let dest_commodities = self.active_destination_commodities();
        for (i, &c) in dest_commodities.iter().take(MAX_GOAL_TARGETS).enumerate() {
            rates[i] = self.delivery_rate_for(c).circles_per_minute;
        }
        rates
    }

    /// Returns `(slot_commodity, actual_rate, target_rate)` rows for active unlocked destination chains.
    pub fn active_goal_rows(&self, goal: ProgressionGoal) -> Vec<(CommodityKind, f32, f32)> {
        self.active_destination_commodities()
            .into_iter()
            .enumerate()
            .take(MAX_GOAL_TARGETS)
            .map(|(i, c)| {
                (
                    c,
                    self.delivery_rate_for(c).circles_per_minute,
                    goal.targets_per_minute[i],
                )
            })
            .collect()
    }

    /// Picks the best existing producer (`Source` or `Processor`) of `commodity`, balancing load by
    /// favoring facilities with fewer outbound routes (then highest ID).
    fn pick_existing_producer_for(&self, commodity: CommodityKind) -> Option<FacilityId> {
        self.facilities
            .iter()
            .filter(|f| {
                matches!(f.kind, FacilityKind::Source | FacilityKind::Processor)
                    && f.commodity == commodity
            })
            .min_by_key(|f| {
                let outbound = self
                    .routes
                    .iter()
                    .filter(|r| r.source_id == f.id)
                    .count();
                (outbound, std::cmp::Reverse(f.id))
            })
            .map(|f| f.id)
    }

    /// Unlocks the next connected map region, places its new facilities & routes, advances the
    /// active goal tier, and returns a [`LevelUnlockSummary`] describing what changed.
    pub fn expand_for_region_with_summary(
        &mut self,
        graph: &mut RoadGraph,
    ) -> Option<LevelUnlockSummary> {
        let blueprint = self.next_expansion_step()?;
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
        let base_placed_pads: Vec<(Vec2, f32, NodeId)> = self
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

        // Determine ordered new facility slots `(kind, commodity)` plus logical connections
        // between new slots `(slot_src, slot_dst)` and existing producers `(exist_fid, proc_slot)`.
        #[derive(Clone, Copy)]
        struct NewFacilitySlot {
            kind: FacilityKind,
            commodity: CommodityKind,
            recipe: Option<FacilityRecipe>,
        }
        let mut new_slots: Vec<NewFacilitySlot> = Vec::new();
        let mut internal_links: Vec<(usize, usize, CommodityKind)> = Vec::new();
        let mut external_input_links: Vec<(FacilityId, usize, CommodityKind)> = Vec::new();

        for &src_c in &blueprint.new_sources {
            new_slots.push(NewFacilitySlot {
                kind: FacilityKind::Source,
                commodity: src_c,
                recipe: None,
            });
        }
        let proc_slot_idx = if let Some(proc_c) = blueprint.new_processor {
            let idx = new_slots.len();
            let recipe = proc_c.recipe();
            new_slots.push(NewFacilitySlot {
                kind: FacilityKind::Processor,
                commodity: proc_c,
                recipe,
            });
            Some(idx)
        } else {
            None
        };
        let dest_slot_idx = new_slots.len();
        new_slots.push(NewFacilitySlot {
            kind: FacilityKind::Destination,
            commodity: blueprint.new_destination,
            recipe: None,
        });

        if let Some(p_idx) = proc_slot_idx {
            let proc_c = new_slots[p_idx].commodity;
            let recipe = proc_c.recipe().expect("Processor commodity must have recipe");
            for (s_idx, src_slot) in new_slots.iter().enumerate() {
                if src_slot.kind == FacilityKind::Source
                    && recipe.slot_for(src_slot.commodity).is_some()
                {
                    internal_links.push((s_idx, p_idx, src_slot.commodity));
                }
            }
            for req_opt in &recipe.inputs {
                let Some(req) = req_opt else {
                    continue;
                };
                let explicitly_reused = blueprint.reuse_existing_inputs.contains(&req.commodity);
                let has_new_src = internal_links
                    .iter()
                    .any(|&(_, dst_slot, c)| dst_slot == p_idx && c == req.commodity);
                if explicitly_reused || !has_new_src {
                    if let Some(exist_fid) = self.pick_existing_producer_for(req.commodity) {
                        external_input_links.push((exist_fid, p_idx, req.commodity));
                    }
                }
            }
            internal_links.push((p_idx, dest_slot_idx, proc_c));
        } else {
            for (s_idx, src_slot) in new_slots.iter().enumerate() {
                if src_slot.kind == FacilityKind::Source {
                    internal_links.push((s_idx, dest_slot_idx, src_slot.commodity));
                }
            }
        }

        let k = new_slots.len();
        debug_assert!((1..=3).contains(&k));

        // Search across all candidate expansion stubs for the best mutually clear K-tuple of hosts.
        let mut best_k_choice: Option<(f32, crate::road_graph::PlannedExpansion, Vec<(NodeId, Vec2)>)> =
            None;

        let score_node_pair = |cand_graph: &RoadGraph,
                               u: NodeId,
                               v: NodeId,
                               frontier_anchor: Option<NodeId>|
         -> Option<f32> {
            let path = shortest_path_nodes(cand_graph, u, v)?;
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
                    existing_route_edges.contains(&(w[0].min(w[1]), w[0].max(w[1])))
                })
                .count();
            let frontier_bonus = if (u_new && Some(u) != frontier_anchor)
                || (v_new && Some(v) != frontier_anchor)
            {
                35.0
            } else {
                0.0
            };
            let hops = path.len().saturating_sub(1);
            let hop_score = if hops < 3 {
                -320.0
            } else {
                (hops.min(7) as f32) * 40.0
            };
            Some(
                if crosses_boundary { 950.0 } else { 0.0 }
                    + crossed_existing_nodes as f32 * 130.0
                    + shared_traffic_nodes as f32 * 115.0
                    + shared_traffic_edges as f32 * 105.0
                    + frontier_bonus
                    + hop_score,
            )
        };

        for plan in &candidate_plans {
            let mut cand_graph = graph.clone();
            let expanded = cand_graph.apply_expansion(plan.clone());
            let total_nodes = cand_graph.nodes.len();
            let frontier_anchor = expanded.new_nodes.first().copied();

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

            let valid_nodes: Vec<(NodeId, Vec2, f32)> = node_placements
                .iter()
                .enumerate()
                .filter_map(|(nid, opt)| opt.map(|(c, int)| (nid, c, int)))
                .collect();
            if valid_nodes.len() < k {
                continue;
            }

            // Precompute mutual pad+driveway clearance matrix over valid nodes.
            let m = valid_nodes.len();
            let mut pair_clear = vec![vec![false; m]; m];
            for a in 0..m {
                for b in (a + 1)..m {
                    let ok = pads_pair_clear(
                        &cand_graph,
                        valid_nodes[a].0,
                        valid_nodes[a].1,
                        valid_nodes[b].0,
                        valid_nodes[b].1,
                        block_size,
                    );
                    pair_clear[a][b] = ok;
                    pair_clear[b][a] = ok;
                }
            }

            let eval_tuple = |idxs: &[usize]| -> Option<f32> {
                let mut total = plan.clearance_score * 0.25;
                let mut any_new = false;
                let mut any_old = false;
                for &vi in idxs {
                    let (nid, _, int_dot) = valid_nodes[vi];
                    if nid >= old_node_count {
                        any_new = true;
                    } else {
                        any_old = true;
                        total += int_dot.max(-0.2) * 85.0;
                    }
                }
                if any_new && any_old {
                    total += 450.0;
                } else if any_new {
                    total += 120.0;
                }
                for &(sa, sb, _) in &internal_links {
                    let ua = valid_nodes[idxs[sa]].0;
                    let vb = valid_nodes[idxs[sb]].0;
                    total += score_node_pair(&cand_graph, ua, vb, frontier_anchor)?;
                }
                for &(exist_fid, p_slot, _) in &external_input_links {
                    let exist_host = self.facilities[exist_fid].host_node;
                    let p_host = valid_nodes[idxs[p_slot]].0;
                    total += score_node_pair(&cand_graph, exist_host, p_host, frontier_anchor)?;
                }
                Some(total)
            };

            match k {
                1 => {
                    for a in 0..m {
                        if let Some(score) = eval_tuple(&[a]) {
                            if best_k_choice.as_ref().is_none_or(|(bs, _, _)| score > *bs) {
                                best_k_choice = Some((
                                    score,
                                    plan.clone(),
                                    vec![(valid_nodes[a].0, valid_nodes[a].1)],
                                ));
                            }
                        }
                    }
                }
                2 => {
                    for a in 0..m {
                        for b in 0..m {
                            if a == b || !pair_clear[a][b] {
                                continue;
                            }
                            if let Some(score) = eval_tuple(&[a, b]) {
                                if best_k_choice.as_ref().is_none_or(|(bs, _, _)| score > *bs) {
                                    best_k_choice = Some((
                                        score,
                                        plan.clone(),
                                        vec![
                                            (valid_nodes[a].0, valid_nodes[a].1),
                                            (valid_nodes[b].0, valid_nodes[b].1),
                                        ],
                                    ));
                                }
                            }
                        }
                    }
                }
                _ => {
                    // K == 3
                    for a in 0..m {
                        for b in 0..m {
                            if a == b || !pair_clear[a][b] {
                                continue;
                            }
                            for c in 0..m {
                                if c == a || c == b || !pair_clear[a][c] || !pair_clear[b][c] {
                                    continue;
                                }
                                if let Some(score) = eval_tuple(&[a, b, c]) {
                                    if best_k_choice
                                        .as_ref()
                                        .is_none_or(|(bs, _, _)| score > *bs)
                                    {
                                        best_k_choice = Some((
                                            score,
                                            plan.clone(),
                                            vec![
                                                (valid_nodes[a].0, valid_nodes[a].1),
                                                (valid_nodes[b].0, valid_nodes[b].1),
                                                (valid_nodes[c].0, valid_nodes[c].1),
                                            ],
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Sequential fallback if precomputed single-node angles had mutual collisions.
        let chosen_placements: Vec<(NodeId, Vec2)> =
            if let Some((_, best_plan, pts)) = best_k_choice {
                graph.apply_expansion(best_plan);
                pts
            } else {
                let fallback_plan = candidate_plans.into_iter().next().unwrap();
                let expanded = graph.apply_expansion(fallback_plan);
                let mut running_pads = base_placed_pads.clone();
                let mut pts = Vec::with_capacity(k);
                let mut used_nodes = vec![false; graph.nodes.len()];
                for nid in 0..old_node_count {
                    used_nodes[nid] = occupied_hosts[nid];
                }
                for slot_idx in 0..k {
                    let prefer_above = slot_idx % 2 == 0;
                    // Try new expansion nodes first, then unoccupied existing nodes.
                    let candidate_order: Vec<NodeId> = expanded
                        .new_nodes
                        .iter()
                        .copied()
                        .chain((0..graph.nodes.len()).filter(|n| !expanded.new_nodes.contains(n)))
                        .filter(|&nid| !used_nodes[nid])
                        .collect();
                    let mut picked: Option<(NodeId, Vec2)> = None;
                    for nid in candidate_order {
                        if let Some((center, _)) = try_find_clear_facility_center(
                            graph,
                            nid,
                            block_size,
                            prefer_above,
                            &running_pads,
                            None,
                        ) {
                            picked = Some((nid, center));
                            break;
                        }
                    }
                    let (nid, center) = picked.unwrap_or_else(|| {
                        let fallback_nid = (0..graph.nodes.len())
                            .find(|&n| !used_nodes[n])
                            .unwrap_or(0);
                        let c = find_clear_facility_center(
                            graph,
                            fallback_nid,
                            block_size,
                            prefer_above,
                            &running_pads,
                        );
                        (fallback_nid, c)
                    });
                    used_nodes[nid] = true;
                    running_pads.push((center, block_size, nid));
                    pts.push((nid, center));
                }
                pts
            };

        let mut added_facilities: Vec<(String, FacilityKind, CommodityKind)> = Vec::new();
        let mut added_routes: Vec<String> = Vec::new();

        let initial_cap = self.storage_capacities[0];
        let initial_prod = self.production_speeds[0];

        for (slot_idx, slot) in new_slots.iter().enumerate() {
            let (host_node, block_center) = chosen_placements[slot_idx];
            let fac_id = self.facilities.len();
            let (name, inv, max_inv, max_in, prod, xfer, bay_cnt) = match slot.kind {
                FacilityKind::Source => {
                    let count = self.sources_for(slot.commodity).len();
                    (
                        source_facility_name(slot.commodity, count + 1),
                        initial_cap.min(4),
                        initial_cap,
                        0,
                        initial_prod,
                        self.base_loading_speed,
                        INITIAL_FACILITY_BAYS,
                    )
                }
                FacilityKind::Processor => (
                    processor_facility_name(slot.commodity).to_string(),
                    0,
                    initial_cap,
                    initial_cap * PROCESSOR_INPUT_BUFFER_MULT,
                    initial_prod,
                    self.base_loading_speed,
                    INITIAL_PROCESSOR_BAYS,
                ),
                FacilityKind::Destination => (
                    destination_facility_name(slot.commodity).to_string(),
                    0,
                    0,
                    0,
                    0.0,
                    self.base_unloading_speed,
                    INITIAL_FACILITY_BAYS,
                ),
            };
            let init_heading = match slot.kind {
                FacilityKind::Destination => Vec2::NEG_Y,
                _ => Vec2::Y,
            };
            let mut fac = LogisticsFacility {
                id: fac_id,
                name: name.clone(),
                kind: slot.kind,
                commodity: slot.commodity,
                host_node,
                host_position: graph.nodes[host_node].position,
                block_center,
                block_size,
                inventory: inv,
                max_inventory: max_inv,
                recipe: slot.recipe,
                input_inventories: [0, 0],
                max_input_inventory: max_in,
                production_rate: prod,
                production_accum: 0.0,
                transfer_rate: xfer,
                total_produced: inv as u64,
                total_delivered: 0,
                activity_pulse: 0.0,
                bays: (0..bay_cnt)
                    .map(|_| BaySlot::new(block_center, init_heading))
                    .collect(),
                spawn_queue: Vec::new(),
                prefer_spawn_queue: true,
                distances_to_host: Vec::new(),
                upgrades: FacilityUpgrades::default(),
            };
            fac.relayout_bays();
            self.facilities.push(fac);
            added_facilities.push((name, slot.kind, slot.commodity));
        }

        // Connect every producer (Source/Processor) to every compatible consumer
        // (Destination of the same commodity, or Processor accepting that commodity)
        // so identical sources and destinations are never segregated.
        let fac_count = self.facilities.len();
        for src_id in 0..fac_count {
            if !matches!(
                self.facilities[src_id].kind,
                FacilityKind::Source | FacilityKind::Processor
            ) {
                continue;
            }
            let commodity = self.facilities[src_id].commodity;
            for dst_id in 0..fac_count {
                if src_id == dst_id {
                    continue;
                }
                let accepts = {
                    let dst = &self.facilities[dst_id];
                    (dst.kind == FacilityKind::Destination && dst.commodity == commodity)
                        || dst.input_slot_for(commodity).is_some()
                };
                if !accepts
                    || self
                        .routes
                        .iter()
                        .any(|r| r.source_id == src_id && r.dest_id == dst_id)
                {
                    continue;
                }
                let route_id = self.routes.len();
                let route_name = format!(
                    "{} -> {}",
                    self.facilities[src_id].name, self.facilities[dst_id].name
                );
                let s_host = self.facilities[src_id].host_node;
                let d_host = self.facilities[dst_id].host_node;
                let (fwd, rev) = compute_canonical_route_paths(graph, s_host, d_host);
                self.routes.push(LogisticsRoute {
                    id: route_id,
                    name: route_name.clone(),
                    source_id: src_id,
                    dest_id: dst_id,
                    commodity,
                    base_truck_cost: commodity.base_truck_cost(),
                    trucks_purchased: 0,
                    truck_type: TruckType::DEFAULT,
                    to_dest_path: fwd,
                    to_source_path: rev,
                    to_dest_custom: false,
                    to_source_custom: false,
                });
                added_routes.push(route_name);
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
            active_chains: self.active_destination_commodities(),
            unlocked_intersections: prev_level == 1 && new_level == 2,
            new_commodity: Some(blueprint.new_destination),
            new_recipe: blueprint.new_processor.and_then(|c| c.recipe()),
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
                FacilityKind::Processor => {
                    let prod_lvl = (fac.upgrades.production_level as usize).min(3);
                    fac.production_rate = production_speeds[prod_lvl];
                    let store_lvl = (fac.upgrades.storage_level as usize).min(3);
                    fac.max_inventory = storage_capacities[store_lvl];
                    fac.inventory = fac.inventory.min(fac.max_inventory);
                    fac.max_input_inventory =
                        fac.max_inventory.saturating_mul(PROCESSOR_INPUT_BUFFER_MULT);
                    for inp in &mut fac.input_inventories {
                        *inp = (*inp).min(fac.max_input_inventory);
                    }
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

    /// Updates configured progression goal targets live without resetting completed tiers.
    pub fn apply_goal_settings(&mut self, goals: [ProgressionGoal; 4]) {
        self.progression.set_goals(sanitize_progression_goals(goals));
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

    /// Returns the Processor facility crafting `commodity`, if unlocked.
    pub fn processor_for(&self, commodity: CommodityKind) -> Option<&LogisticsFacility> {
        self.facilities
            .iter()
            .find(|f| f.kind == FacilityKind::Processor && f.commodity == commodity)
    }

    /// Returns the Destination facility receiving `commodity`, if unlocked.
    pub fn destination_for(&self, commodity: CommodityKind) -> Option<&LogisticsFacility> {
        self.facilities
            .iter()
            .find(|f| f.kind == FacilityKind::Destination && f.commodity == commodity)
    }

    /// Returns whether `commodity` participates in any active facility on the map.
    #[allow(dead_code)]
    #[inline]
    pub fn has_commodity(&self, commodity: CommodityKind) -> bool {
        self.facilities.iter().any(|f| f.commodity == commodity)
    }

    #[inline]
    pub fn payout_for(&self, commodity: CommodityKind) -> u64 {
        self.payouts[commodity.index()]
    }

    #[inline]
    pub fn delivery_rate_for(&self, commodity: CommodityKind) -> &DeliveryRateTracker {
        &self.delivery_rates[commodity.index()]
    }

    /// Accepts a single delivered item at final Destination `dest_id`, records it in the smoothed
    /// delivery rate tracker, and awards delivery credits without storing inventory at the destination.
    pub fn deliver_item_to(&mut self, dest_id: FacilityId) {
        if let Some(dest) = self.facilities.get_mut(dest_id) {
            let commodity = dest.commodity;
            dest.accept_one_item();
            if dest.kind == FacilityKind::Destination {
                let idx = commodity.index();
                self.delivery_rates[idx].record_delivery(1);
                self.credits = self.credits.saturating_add(self.payouts[idx]);
            }
        }
    }

    /// Accepts a single delivered raw/intermediate item into a `Processor` buffer and awards
    /// its intermediate handling fee. Returns `false` if the facility is full or mismatched.
    pub fn deliver_input_to_processor(
        &mut self,
        processor_id: FacilityId,
        commodity: CommodityKind,
    ) -> bool {
        if let Some(fac) = self.facilities.get_mut(processor_id) {
            if fac.accept_input_item(commodity) {
                self.credits = self.credits.saturating_add(commodity.handling_payout());
                return true;
            }
        }
        false
    }

    /// Recomputes cached shortest-path fields if `graph` topology changed, advances production/crafting,
    /// steps smoothed delivery rate trackers, and evaluates progression goals across active chains.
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

        for tracker in &mut self.delivery_rates {
            tracker.update(dt);
        }

        let active_slots = self
            .active_destination_commodities()
            .len()
            .clamp(1, MAX_GOAL_TARGETS);
        let actual_rates = self.goal_rates_array();
        self.progression
            .evaluate_for_slots(actual_rates, active_slots);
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

    /// Hit-tests `world_pos` against every Source/Processor/Destination building footprint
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
            FacilityKind::Processor => {
                let prod_lvl = fac.upgrades.production_level.min(3);
                let store_lvl = fac.upgrades.storage_level.min(3);
                let load_lvl = fac.upgrades.transfer_level;
                let bay_lvl = fac.upgrades.bay_upgrades;
                let next_prod_idx = (prod_lvl as usize + 1).min(3);
                let next_prod = self.production_speeds[next_prod_idx];
                let next_cap_idx = (store_lvl as usize + 1).min(3);
                let next_cap = self.storage_capacities[next_cap_idx];
                let next_in_cap = next_cap.saturating_mul(PROCESSOR_INPUT_BUFFER_MULT);

                vec![
                    UpgradeOffer {
                        kind: NodeUpgradeKind::ProductionSpeed,
                        title: "Crafting Speed",
                        level: prod_lvl + 1,
                        max_level: Some(4),
                        detail: if prod_lvl + 1 >= 4 {
                            format!("{:.2}/s (Maxed)", fac.production_rate)
                        } else {
                            format!("{:.2}/s -> {:.2}/s", fac.production_rate, next_prod)
                        },
                        cost: scaled_cost(50, prod_lvl, 1.55),
                    },
                    UpgradeOffer {
                        kind: NodeUpgradeKind::StorageCapacity,
                        title: "Buffer Capacity",
                        level: store_lvl + 1,
                        max_level: Some(4),
                        detail: if store_lvl + 1 >= 4 {
                            format!(
                                "{} in / {} out (Maxed)",
                                fac.max_input_inventory, fac.max_inventory
                            )
                        } else {
                            format!(
                                "{}in/{}out -> {}in/{}out",
                                fac.max_input_inventory, fac.max_inventory, next_in_cap, next_cap
                            )
                        },
                        cost: scaled_cost(45, store_lvl, 1.60),
                    },
                    UpgradeOffer {
                        kind: NodeUpgradeKind::LoadingSpeed,
                        title: "Bay Transfer Speed",
                        level: load_lvl + 1,
                        max_level: None,
                        detail: format!(
                            "{:.2}/s -> {:.2}/s",
                            fac.transfer_rate,
                            fac.transfer_rate + LOADING_SPEED_UPGRADE_STEP
                        ),
                        cost: scaled_cost(50, load_lvl, 1.55),
                    },
                    UpgradeOffer {
                        kind: NodeUpgradeKind::AddBay,
                        title: "Add Service Bay",
                        level: fac.bays.len() as u32,
                        max_level: Some(MAX_FACILITY_BAYS as u32),
                        detail: if fac.bays.len() >= MAX_FACILITY_BAYS {
                            format!("{} bays (Maxed)", fac.bays.len())
                        } else {
                            format!("{} -> {} bays", fac.bays.len(), fac.bays.len() + 1)
                        },
                        cost: scaled_cost(85, bay_lvl, 1.75),
                    },
                ]
            }
            FacilityKind::Destination => {
                let unload_lvl = fac.upgrades.transfer_level;
                let bay_lvl = fac.upgrades.bay_upgrades;
                let payout_lvl = fac.upgrades.payout_level;
                let cur_payout = self.payout_for(fac.commodity);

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
                        title: "Delivery Value",
                        level: payout_lvl + 1,
                        max_level: None,
                        detail: format!(
                            "${} -> ${} / {}",
                            cur_payout,
                            cur_payout + 5,
                            fac.commodity.label()
                        ),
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
            NodeUpgradeKind::ProductionSpeed
                if matches!(fac.kind, FacilityKind::Source | FacilityKind::Processor) =>
            {
                let next_lvl = fac.upgrades.production_level + 1;
                if (next_lvl as usize) < self.production_speeds.len() {
                    fac.upgrades.production_level = next_lvl;
                    fac.production_rate = self.production_speeds[next_lvl as usize];
                } else {
                    return false;
                }
            }
            NodeUpgradeKind::StorageCapacity
                if matches!(fac.kind, FacilityKind::Source | FacilityKind::Processor) =>
            {
                let next_lvl = fac.upgrades.storage_level + 1;
                if (next_lvl as usize) < self.storage_capacities.len() {
                    fac.upgrades.storage_level = next_lvl;
                    fac.max_inventory = self.storage_capacities[next_lvl as usize];
                    fac.inventory = fac.inventory.min(fac.max_inventory);
                    if fac.kind == FacilityKind::Processor {
                        fac.max_input_inventory =
                            fac.max_inventory.saturating_mul(PROCESSOR_INPUT_BUFFER_MULT);
                        for inp in &mut fac.input_inventories {
                            *inp = (*inp).min(fac.max_input_inventory);
                        }
                    }
                } else {
                    return false;
                }
            }
            NodeUpgradeKind::LoadingSpeed
                if matches!(fac.kind, FacilityKind::Source | FacilityKind::Processor) =>
            {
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
                let idx = fac.commodity.index();
                self.payouts[idx] = self.payouts[idx].saturating_add(5);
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
        let circle_tracker = world.delivery_rate_for(CommodityKind::Circle);
        assert_eq!(circle_tracker.total_recorded, 5);
        assert_eq!(circle_tracker.circles_per_minute, 0.0);

        // Over 90s with no further deliveries, smoothed rate peaks gently (~2.5/min) without ever
        // spiking to 30/min or snapping immediately to 0/min 10s later.
        let dt = 1.0 / 60.0;
        let mut peak = 0.0f32;
        for step in 0..(90 * 60) {
            world.update(&graph, dt);
            let cur = world.delivery_rate_for(CommodityKind::Circle).circles_per_minute;
            peak = peak.max(cur);
            if step == 15 * 60 {
                assert!(
                    cur > 1.0,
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
                let r = world2.delivery_rate_for(CommodityKind::Circle).circles_per_minute;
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
        let steady = world.delivery_rate_for(CommodityKind::Circle).circles_per_minute;
        assert!(
            (steady - 6.0).abs() < 0.45,
            "Expected convergence near 6.0/min, got {steady}"
        );

        // Stop deliveries for 6 minutes -> decays cleanly below 0.25/min.
        for _ in 0..(360 * 60) {
            world.update(&graph, dt);
        }
        assert!(
            world.delivery_rate_for(CommodityKind::Circle).circles_per_minute < 0.25,
            "Expected rate decay near 0 after stoppage, got {}",
            world.delivery_rate_for(CommodityKind::Circle).circles_per_minute
        );
    }

    #[test]
    fn progression_goals_gate_on_expansion_through_four_levels() {
        let mut prog = GoalProgression::default();
        assert_eq!(prog.active_goal(), Some((0, DEFAULT_PROGRESSION_GOALS[0])));
        assert_eq!(prog.completed_count(), 0);
        assert!(!prog.all_completed());
        assert!(!prog.is_current_goal_completed());

        // Reaching 2.9 on Chain 1 does not complete Goal 1 (3.0/min).
        prog.evaluate([2.9, 5.0, 0.0, 0.0]);
        assert_eq!(prog.current_goal_index, 0);
        assert!(!prog.completed[0]);
        assert!(prog.drain_events().is_empty());

        // Reaching >= 3.0 on Chain 1 marks Goal 1 complete & emits event, staying on Goal 1 until expansion.
        prog.evaluate([9.5, 5.0, 0.0, 0.0]);
        let ev1 = prog.drain_events();
        assert_eq!(ev1.len(), 1);
        assert_eq!(ev1[0].goal_index, 0);
        assert_eq!(ev1[0].goal_number, 1);
        assert_eq!(prog.current_goal_index, 0);
        assert!(prog.completed[0]);
        assert!(!prog.completed[1]);
        assert!(prog.is_current_goal_completed());

        // Repeated evaluations before expanding do not emit duplicate events.
        prog.evaluate([9.5, 5.0, 0.0, 0.0]);
        assert!(prog.drain_events().is_empty());
        assert_eq!(prog.current_goal_index, 0);

        // Expanding to Level 2 advances active goal to Goal 2 (6.0 / 3.0).
        prog.advance_to_expansion(1);
        assert_eq!(prog.current_goal_index, 1);
        assert!(!prog.is_current_goal_completed());

        // Failing Chain 2 target (1.0 < 3.0) keeps Goal 2 incomplete.
        prog.evaluate([9.5, 1.0, 0.0, 0.0]);
        assert!(!prog.completed[1]);
        assert!(prog.drain_events().is_empty());

        // Meeting Chain 1 & Chain 2 completes Goal 2.
        prog.evaluate([9.5, 3.2, 0.0, 0.0]);
        let ev2 = prog.drain_events();
        assert_eq!(ev2.len(), 1);
        assert_eq!(ev2[0].goal_index, 1);
        assert!(prog.completed[1]);

        // Expanding to Level 3 advances active goal to Goal 3 (8.5 / 4.0 / 2.5).
        prog.advance_to_expansion(2);
        assert_eq!(prog.current_goal_index, 2);
        prog.evaluate([9.5, 4.5, 1.0, 0.0]);
        assert!(!prog.completed[2]);
        prog.evaluate([9.5, 4.5, 2.7, 0.0]);
        let ev3 = prog.drain_events();
        assert_eq!(ev3.len(), 1);
        assert_eq!(ev3[0].goal_index, 2);
        assert!(prog.completed[2]);

        // Expanding to Level 4 advances active goal to Goal 4.
        prog.advance_to_expansion(3);
        assert_eq!(prog.current_goal_index, 3);
        assert!(!prog.completed[3]);

        // Live Cheats override lowers Goal 4 -> completes Goal 4 and marks all goals complete.
        let mut custom = prog.goals;
        custom[3] = ProgressionGoal::from_targets([8.0, 3.0, 2.0, 1.5]);
        prog.set_goals(custom);
        prog.evaluate([9.5, 4.5, 2.7, 2.0]);
        let ev4 = prog.drain_events();
        assert_eq!(ev4.len(), 1);
        assert_eq!(ev4[0].goal_index, 3);
        assert!(prog.all_completed());
        assert_eq!(prog.completed_count(), 4);
    }

    #[test]
    fn processor_and_combiner_craft_with_finite_buffers_and_handling_payouts() {
        let mut graph = RoadGraph::new_organic(hash_seed("proc-craft-test"), 1);
        let mut world = LogisticsWorld::new_city_with_commodity(&graph, CommodityKind::Circle);
        // On seed=0-like or any Block Press plan, ensure Square -> Block Press -> Train Station crafts properly.
        world.world_plan = WorldTreePlan {
            starting_commodity: CommodityKind::Circle,
            expansions: [
                ExpansionBlueprint {
                    style: WorldBranchStyle::NewMultiTierChain,
                    new_destination: CommodityKind::Block,
                    new_sources: vec![CommodityKind::Square],
                    new_processor: Some(CommodityKind::Block),
                    reuse_existing_inputs: Vec::new(),
                },
                ExpansionBlueprint {
                    style: WorldBranchStyle::CombineUnlockedToTier3,
                    new_destination: CommodityKind::Core,
                    new_sources: vec![CommodityKind::Circle],
                    new_processor: Some(CommodityKind::Core),
                    reuse_existing_inputs: vec![CommodityKind::Block],
                },
                ExpansionBlueprint {
                    style: WorldBranchStyle::CombineUnlockedToTier3,
                    new_destination: CommodityKind::Beacon,
                    new_sources: vec![CommodityKind::Triangle],
                    new_processor: Some(CommodityKind::Beacon),
                    reuse_existing_inputs: vec![CommodityKind::Circle],
                },
            ],
        };

        let sum2 = world.expand_for_region_with_summary(&mut graph).unwrap();
        assert_eq!(sum2.new_commodity, Some(CommodityKind::Block));
        assert_eq!(sum2.new_recipe, CommodityKind::Block.recipe());

        let press_id = world.processor_for(CommodityKind::Block).unwrap().id;
        let station_id = world.destination_for(CommodityKind::Block).unwrap().id;
        assert_eq!(world.facilities[press_id].name, "Block Press");
        assert_eq!(world.facilities[station_id].name, "Train Station");
        assert_eq!(world.facilities[press_id].max_inventory, 4);
        assert_eq!(world.facilities[press_id].max_input_inventory, 8);
        assert_eq!(world.facilities[press_id].bays.len(), INITIAL_PROCESSOR_BAYS);

        // Intermediary processors must start with zero output and input buffers; test finite input capacity (8 max).
        assert_eq!(world.facilities[press_id].inventory, 0);
        assert_eq!(world.facilities[press_id].total_produced, 0);
        assert_eq!(world.facilities[press_id].input_inventories, [0, 0]);
        let credits_before = world.credits;
        for _ in 0..8 {
            assert!(world.deliver_input_to_processor(press_id, CommodityKind::Square));
        }
        assert!(
            !world.deliver_input_to_processor(press_id, CommodityKind::Square),
            "9th Square must be rejected when input buffer is at cap (8)"
        );
        assert!(
            !world.deliver_input_to_processor(press_id, CommodityKind::Circle),
            "Mismatched input commodity must be rejected by Block Press"
        );
        assert_eq!(
            world.credits,
            credits_before + 8 * CommodityKind::Square.handling_payout(),
            "Delivering 8 Squares to Block Press should pay handling fees"
        );

        // Simulate 4s: crafting rate 1.15/s -> crafts all 4 Blocks from 8 Squares (2 Squares each).
        for _ in 0..(4 * 60) {
            world.update(&graph, 1.0 / 60.0);
        }
        assert_eq!(world.facilities[press_id].input_inventories[0], 0);
        assert_eq!(world.facilities[press_id].inventory, 4);
        assert_eq!(
            world.delivery_rate_for(CommodityKind::Block).total_recorded,
            0,
            "Delivering Squares to Block Press must NOT count as finished Block deliveries"
        );

        // Expanding to Lv3 spawns Core Plant combining Block + Circle -> Spaceport.
        let sum3 = world.expand_for_region_with_summary(&mut graph).unwrap();
        assert_eq!(sum3.new_commodity, Some(CommodityKind::Core));
        let core_plant_id = world.processor_for(CommodityKind::Core).unwrap().id;
        assert_eq!(world.facilities[core_plant_id].name, "Core Plant");
        assert_eq!(world.facilities[core_plant_id].inventory, 0);
        assert_eq!(world.facilities[core_plant_id].total_produced, 0);
        assert_eq!(world.facilities[core_plant_id].input_inventories, [0, 0]);

        // Only supplying Circle (missing Block) must NOT craft Core yet.
        assert!(world.deliver_input_to_processor(core_plant_id, CommodityKind::Circle));
        for _ in 0..120 {
            world.update(&graph, 1.0 / 60.0);
        }
        assert_eq!(world.facilities[core_plant_id].inventory, 0);
        assert_eq!(world.facilities[core_plant_id].input_inventories, [0, 1]);

        // Supplying Block completes both inputs -> crafts 1 Core.
        assert!(world.deliver_input_to_processor(core_plant_id, CommodityKind::Block));
        for _ in 0..120 {
            world.update(&graph, 1.0 / 60.0);
        }
        assert_eq!(world.facilities[core_plant_id].inventory, 1);
        assert_eq!(world.facilities[core_plant_id].input_inventories, [0, 0]);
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
        assert_eq!(world.payout_for(CommodityKind::Circle), BASE_CIRCLE_PAYOUT + 5);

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
            let srcs = world.sources_for(start_kind);
            assert_eq!(srcs.len(), 2);
            assert_eq!(srcs[0].name, source_facility_name(start_kind, 1));
            assert_eq!(srcs[1].name, source_facility_name(start_kind, 2));
            let dst = world.destination_for(start_kind).unwrap();
            assert_eq!(dst.name, destination_facility_name(start_kind));
            assert_eq!(world.routes_for_facility(dst.id).len(), 2);

            // Simulate reaching Goal 1 -> unlocks Expand Map to Level 2 (new resource or Tier-2).
            world.progression.completed[0] = true;
            assert!(world.can_expand());

            let sum1 = world
                .expand_for_region_with_summary(&mut graph)
                .unwrap_or_else(|| panic!("Seed {seed_name} failed Level 1 -> 2 expansion"));
            assert_eq!(sum1.previous_level, 1);
            assert_eq!(sum1.new_level, 2);
            assert!(sum1.unlocked_intersections);
            assert!(sum1.new_commodity.is_some());
            assert_eq!(world.world_level(), 2);
            assert_eq!(world.active_destination_commodities().len(), 2);
            assert!(!world.can_expand());

            world.progression.completed[1] = true;
            let sum2 = world
                .expand_for_region_with_summary(&mut graph)
                .unwrap_or_else(|| panic!("Seed {seed_name} failed Level 2 -> 3 expansion"));
            assert_eq!(sum2.previous_level, 2);
            assert_eq!(sum2.new_level, 3);
            assert!(!sum2.unlocked_intersections);
            assert!(sum2.new_commodity.is_some());
            assert_eq!(world.active_destination_commodities().len(), 3);

            world.progression.completed[2] = true;
            let sum3 = world
                .expand_for_region_with_summary(&mut graph)
                .unwrap_or_else(|| panic!("Seed {seed_name} failed Level 3 -> 4 expansion"));
            assert_eq!(sum3.previous_level, 3);
            assert_eq!(sum3.new_level, 4);
            assert_eq!(world.active_destination_commodities().len(), 4);
            assert!(!world.has_remaining_expansion());
            assert!(!world.expand_for_region(&mut graph));

            // Every host node is distinct, every pad is clear, and every Processor has inbound routes for all inputs.
            let mut hosts = Vec::new();
            for (i, fi) in world.facilities.iter().enumerate() {
                assert!(!hosts.contains(&fi.host_node));
                hosts.push(fi.host_node);
                if fi.kind == FacilityKind::Source {
                    assert!(
                        fi.inventory > 0,
                        "Source {} should start with initial inventory on seed {seed_name}",
                        fi.name
                    );
                } else if fi.kind == FacilityKind::Processor {
                    assert_eq!(
                        fi.inventory, 0,
                        "Processor {} must start with 0 output inventory on seed {seed_name}",
                        fi.name
                    );
                    assert_eq!(
                        fi.total_produced, 0,
                        "Processor {} must start with 0 total_produced on seed {seed_name}",
                        fi.name
                    );
                    assert_eq!(
                        fi.input_inventories, [0, 0],
                        "Processor {} must start with 0 input inventory on seed {seed_name}",
                        fi.name
                    );
                    let rec = fi.recipe.expect("Processor missing recipe");
                    for req in rec.inputs.iter().flatten() {
                        assert!(
                            world
                                .routes
                                .iter()
                                .any(|r| r.dest_id == fi.id && r.commodity == req.commodity),
                            "Processor {} missing inbound route for {} on seed {seed_name}",
                            fi.name,
                            req.commodity.label()
                        );
                    }
                    assert!(
                        world
                            .routes
                            .iter()
                            .any(|r| r.source_id == fi.id && r.commodity == fi.commodity),
                        "Processor {} missing outbound route on seed {seed_name}",
                        fi.name
                    );
                }
                if matches!(fi.kind, FacilityKind::Source | FacilityKind::Processor) {
                    for fj in &world.facilities {
                        let compatible = (fj.kind == FacilityKind::Destination
                            && fj.commodity == fi.commodity)
                            || fj.input_slot_for(fi.commodity).is_some();
                        if compatible {
                            let route_count = world
                                .routes
                                .iter()
                                .filter(|r| {
                                    r.source_id == fi.id
                                        && r.dest_id == fj.id
                                        && r.commodity == fi.commodity
                                })
                                .count();
                            assert_eq!(
                                route_count, 1,
                                "Expected exactly 1 route {} -> {} ({}) on seed {seed_name}, found {route_count}",
                                fi.name,
                                fj.name,
                                fi.commodity.label()
                            );
                        }
                    }
                }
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
            for route in &world.routes {
                let s_host = world.facilities[route.source_id].host_node;
                let d_host = world.facilities[route.dest_id].host_node;
                assert_ne!(
                    world.facilities[route.source_id].distances_to_host[d_host],
                    u32::MAX
                );
                assert_ne!(
                    world.facilities[route.dest_id].distances_to_host[s_host],
                    u32::MAX
                );
                assert!(graph.is_simple_path(s_host, d_host, &route.to_dest_path));
                assert!(graph.is_simple_path(d_host, s_host, &route.to_source_path));
            }
        }
    }

    #[test]
    fn eighty_seed_sweep_generates_varied_multi_tier_and_combined_trees_cleanly() {
        let mut saw_circle = false;
        let mut saw_square = false;
        let mut saw_triangle = false;
        let mut saw_tier2_lv2 = 0usize;
        let mut distinct_plans = std::collections::HashSet::new();

        for i in 0..80u64 {
            let seed = hash_seed(&format!("level-var-{i}"));
            let mut graph = RoadGraph::new_organic(seed, 1);
            let mut world = LogisticsWorld::new_city(&graph);
            match world.starting_commodity {
                CommodityKind::Circle => saw_circle = true,
                CommodityKind::Square => saw_square = true,
                CommodityKind::Triangle => saw_triangle = true,
                _ => panic!("Level 1 must start with Tier-1 raw commodity"),
            }
            distinct_plans.insert(format!("{:?}", world.world_plan.destination_commodities()));

            assert!(world.expand_for_region(&mut graph), "Seed {i} Lv1->2 failed");
            if world.world_plan.expansions[0].new_destination.tier() >= 2 {
                saw_tier2_lv2 += 1;
            }
            // All newly added expansion routes start with 0 free trucks.
            assert!(world.routes[2..].iter().all(|r| r.trucks_purchased == 0));

            assert!(world.expand_for_region(&mut graph), "Seed {i} Lv2->3 failed");
            assert!(world.expand_for_region(&mut graph), "Seed {i} Lv3->4 failed");

            let dests = world.active_destination_commodities();
            assert_eq!(dests.len(), 4);
            assert!(
                world.facilities.iter().any(|f| f.kind == FacilityKind::Processor),
                "Expected at least 1 Processor/Combiner by Level 4 on seed {i}"
            );
            assert!(
                dests.iter().any(|c| c.tier() == 3),
                "Expected at least 1 Tier-3 Combiner Destination by Level 4 on seed {i}: {:?}",
                dests
            );

            // Verify no overlapping pads or shared host nodes across all facilities.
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

            // Verify leaf Sources start with inventory, intermediary Processors start empty,
            // and every producer connects to every compatible consumer without segregation.
            for fac in &world.facilities {
                match fac.kind {
                    FacilityKind::Source => assert!(
                        fac.inventory > 0,
                        "Source {} should start with initial inventory on seed {i}",
                        fac.name
                    ),
                    FacilityKind::Processor => {
                        assert_eq!(
                            fac.inventory, 0,
                            "Processor {} must start with 0 output inventory on seed {i}",
                            fac.name
                        );
                        assert_eq!(
                            fac.total_produced, 0,
                            "Processor {} must start with 0 total_produced on seed {i}",
                            fac.name
                        );
                        assert_eq!(
                            fac.input_inventories, [0, 0],
                            "Processor {} must start with 0 input inventory on seed {i}",
                            fac.name
                        );
                    }
                    FacilityKind::Destination => {}
                }
            }
            for src in &world.facilities {
                if !matches!(src.kind, FacilityKind::Source | FacilityKind::Processor) {
                    continue;
                }
                for dst in &world.facilities {
                    let compatible =
                        (dst.kind == FacilityKind::Destination && dst.commodity == src.commodity)
                            || dst.input_slot_for(src.commodity).is_some();
                    if compatible {
                        let count = world
                            .routes
                            .iter()
                            .filter(|r| {
                                r.source_id == src.id
                                    && r.dest_id == dst.id
                                    && r.commodity == src.commodity
                            })
                            .count();
                        assert_eq!(
                            count, 1,
                            "Seed {i}: expected 1 route {} -> {} ({}), got {count}",
                            src.name,
                            dst.name,
                            src.commodity.label()
                        );
                    }
                }
            }

            // Every route has valid bidirectional paths and connects valid matching facility endpoints.
            for route in &world.routes {
                let src = &world.facilities[route.source_id];
                let dst = &world.facilities[route.dest_id];
                assert_eq!(src.commodity, route.commodity);
                assert!(
                    (dst.kind == FacilityKind::Destination && dst.commodity == route.commodity)
                        || dst.input_slot_for(route.commodity).is_some(),
                    "Invalid route {} -> {} for {}",
                    src.name,
                    dst.name,
                    route.commodity.label()
                );
                assert!(graph.is_simple_path(src.host_node, dst.host_node, &route.to_dest_path));
                assert!(graph.is_simple_path(dst.host_node, src.host_node, &route.to_source_path));
            }
        }

        assert!(saw_circle && saw_square && saw_triangle);
        assert!(
            saw_tier2_lv2 >= 40,
            "Expected >= 40/80 seeds to spawn Tier-2 chains immediately at Level 2, got {saw_tier2_lv2}"
        );
        assert!(
            distinct_plans.len() >= 15,
            "Expected high procedural variety of 4-level commodity trees, got {}",
            distinct_plans.len()
        );
    }

    #[test]
    fn triangle_farms_all_connect_to_both_bazaar_and_prism_forge_and_forge_starts_empty() {
        let seed = hash_seed("prism-route-mesh-test");
        let mut graph = RoadGraph::new_organic(seed, 1);
        let mut world = LogisticsWorld::new_city_with_commodity(&graph, CommodityKind::Triangle);
        world.world_plan = WorldTreePlan {
            starting_commodity: CommodityKind::Triangle,
            expansions: [
                ExpansionBlueprint {
                    style: WorldBranchStyle::NewMultiTierChain,
                    new_destination: CommodityKind::Prism,
                    new_sources: vec![CommodityKind::Triangle],
                    new_processor: Some(CommodityKind::Prism),
                    reuse_existing_inputs: Vec::new(),
                },
                ExpansionBlueprint {
                    style: WorldBranchStyle::CombineUnlockedToTier3,
                    new_destination: CommodityKind::Core,
                    new_sources: vec![CommodityKind::Circle, CommodityKind::Square],
                    new_processor: Some(CommodityKind::Core),
                    reuse_existing_inputs: Vec::new(),
                },
                ExpansionBlueprint {
                    style: WorldBranchStyle::CombineUnlockedToTier3,
                    new_destination: CommodityKind::Beacon,
                    new_sources: vec![CommodityKind::Circle],
                    new_processor: Some(CommodityKind::Beacon),
                    reuse_existing_inputs: vec![CommodityKind::Triangle],
                },
            ],
        };

        assert!(world.expand_for_region(&mut graph));

        let farms: Vec<FacilityId> = world
            .facilities
            .iter()
            .filter(|f| f.kind == FacilityKind::Source && f.commodity == CommodityKind::Triangle)
            .map(|f| f.id)
            .collect();
        assert_eq!(farms.len(), 3);
        for &fid in &farms {
            assert!(
                world.facilities[fid].inventory > 0,
                "Leaf source {} should start with inventory",
                world.facilities[fid].name
            );
        }

        let bazaar_id = world.destination_for(CommodityKind::Triangle).unwrap().id;
        let forge_id = world.processor_for(CommodityKind::Prism).unwrap().id;
        let observatory_id = world.destination_for(CommodityKind::Prism).unwrap().id;

        // Prism Forge (intermediary processor) must start with 0 inventory and inputs.
        assert_eq!(world.facilities[forge_id].inventory, 0);
        assert_eq!(world.facilities[forge_id].total_produced, 0);
        assert_eq!(world.facilities[forge_id].total_delivered, 0);
        assert_eq!(world.facilities[forge_id].input_inventories, [0, 0]);

        // All 3 Triangle Farms must have routes to both Triangle Bazaar and Prism Forge (no segregation).
        for &fid in &farms {
            assert_eq!(
                world
                    .routes
                    .iter()
                    .filter(|r| {
                        r.source_id == fid
                            && r.dest_id == bazaar_id
                            && r.commodity == CommodityKind::Triangle
                    })
                    .count(),
                1,
                "Missing route {} -> Triangle Bazaar",
                world.facilities[fid].name
            );
            assert_eq!(
                world
                    .routes
                    .iter()
                    .filter(|r| {
                        r.source_id == fid
                            && r.dest_id == forge_id
                            && r.commodity == CommodityKind::Triangle
                    })
                    .count(),
                1,
                "Missing route {} -> Prism Forge",
                world.facilities[fid].name
            );
        }
        assert_eq!(
            world
                .routes
                .iter()
                .filter(|r| {
                    r.source_id == forge_id
                        && r.dest_id == observatory_id
                        && r.commodity == CommodityKind::Prism
                })
                .count(),
            1
        );

        let find_route = |src: FacilityId, dst: FacilityId| -> RouteId {
            world
                .routes
                .iter()
                .position(|r| r.source_id == src && r.dest_id == dst)
                .expect("route should exist")
        };
        let r_f1_forge = find_route(farms[0], forge_id);
        let r_f2_forge = find_route(farms[1], forge_id);
        let r_f3_bazaar = find_route(farms[2], bazaar_id);
        let r_forge_obs = find_route(forge_id, observatory_id);

        // Purchase trucks crossing the previously segregated routes:
        // Triangle Farm 1 & 2 -> Prism Forge, Triangle Farm 3 -> Triangle Bazaar, and Prism Forge -> Observatory.
        let mut sim = crate::vehicle::TrafficSimulation::new(seed ^ 0x5052_4953_4d31);
        world.credits = 10_000;
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut world, r_f1_forge));
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut world, r_f2_forge));
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut world, r_f3_bazaar));
        assert!(sim.purchase_and_spawn_route_truck(&graph, &mut world, r_forge_obs));

        let dt = 1.0 / 60.0;
        for _ in 0..(540 * 60) {
            sim.update(&mut graph, &mut world, dt);
        }

        assert!(
            world.facilities[bazaar_id].total_delivered >= 2,
            "Triangle Farm 3 should deliver Triangles to Triangle Bazaar, got {}",
            world.facilities[bazaar_id].total_delivered
        );
        assert!(
            world.facilities[forge_id].total_delivered >= 4,
            "Triangle Farms 1 & 2 should deliver Triangles to Prism Forge, got {}",
            world.facilities[forge_id].total_delivered
        );
        assert!(
            world.facilities[forge_id].total_produced >= 1,
            "Prism Forge should craft Prisms once supplied, got {}",
            world.facilities[forge_id].total_produced
        );
        assert!(
            world.facilities[observatory_id].total_delivered >= 1,
            "Prism Forge should deliver crafted Prisms to Observatory, got {}",
            world.facilities[observatory_id].total_delivered
        );
    }

    #[test]
    fn default_storage_starts_at_four_and_upgrades_across_configurable_levels() {
        let mut graph = RoadGraph::new_grid(4, 4, 95.0, 1);
        let mut world = LogisticsWorld::new_farm_and_market(&graph);
        world.credits = 5000;
        let src = world.source_id;
        let dst = world.dest_id;

        assert_eq!(world.source().max_inventory, 4);
        assert_eq!(world.source().inventory, 4);
        assert!((world.source().transfer_rate - 1.10).abs() < 1e-5);
        assert!((world.destination().transfer_rate - 1.25).abs() < 1e-5);

        assert!(world.buy_upgrade(src, NodeUpgradeKind::StorageCapacity, &mut graph));
        assert_eq!(world.source().max_inventory, 8);
        assert!(world.buy_upgrade(src, NodeUpgradeKind::StorageCapacity, &mut graph));
        assert_eq!(world.source().max_inventory, 12);
        assert!(world.buy_upgrade(src, NodeUpgradeKind::StorageCapacity, &mut graph));
        assert_eq!(world.source().max_inventory, 16);
        assert!(!world.buy_upgrade(src, NodeUpgradeKind::StorageCapacity, &mut graph));

        assert!(world.buy_upgrade(src, NodeUpgradeKind::LoadingSpeed, &mut graph));
        assert!(world.buy_upgrade(dst, NodeUpgradeKind::UnloadingSpeed, &mut graph));
        assert!((world.source().transfer_rate - 1.60).abs() < 1e-5);
        assert!((world.destination().transfer_rate - 1.85).abs() < 1e-5);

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

        assert!((world.facilities[farm1].production_rate - 1.15).abs() < 1e-5);
        assert!((world.facilities[farm2].production_rate - 1.15).abs() < 1e-5);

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

        assert!(!world.set_route_path(&graph, 0, RouteDirection::ToDestination, vec![find_road(0, 4)]));
        assert!(world.set_route_path(&graph, 0, RouteDirection::ToDestination, custom_fwd.clone()));
        assert!(world.routes[0].to_dest_custom);
        assert_eq!(world.routes[0].to_dest_path, custom_fwd);
        assert!(!world.routes[0].to_source_custom);
        assert_eq!(world.routes[0].to_source_path, orig_rev);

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
            assert!(
                world.facilities.len() >= 7,
                "expected at least 7 facilities at Level 4 (seed idx {idx}), got {}",
                world.facilities.len()
            );
            assert_eq!(world.active_destination_commodities().len(), 4);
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
