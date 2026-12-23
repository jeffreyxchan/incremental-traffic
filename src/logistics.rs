//! Logistics facilities (Source Farms & Destination Markets), cargo commodities,
//! loading/unloading bays, and cached shortest-path routing fields.

use macroquad::math::Vec2;

use crate::road_graph::{NodeId, RoadGraph};

/// Unique index of a [`LogisticsFacility`] inside [`LogisticsWorld::facilities`].
pub type FacilityId = usize;

/// Standardized timeout (seconds) for:
/// 1. Waiting at a Source bay before dispatching with partial/empty load.
/// 2. Waiting at a Destination bay when a truck arrives with zero cargo.
pub const BAY_TIMEOUT_SECONDS: f32 = 10.0;

/// Cargo shape/commodity types carried by delivery fleets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommodityKind {
    Circle,
}

impl CommodityKind {
    pub fn label(self) -> &'static str {
        match self {
            CommodityKind::Circle => "Circle",
        }
    }
}

/// Functional role of a logistics facility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FacilityKind {
    /// Produces a commodity into local inventory for truck pickup.
    Source,
    /// Consumes/receives a demanded commodity dropped off by trucks.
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

/// A logistics hub (Farm or Market) linked to a host [`IntersectionNode`] on the road graph.
#[derive(Clone, Debug)]
pub struct LogisticsFacility {
    pub id: FacilityId,
    pub name: &'static str,
    pub kind: FacilityKind,
    pub commodity: CommodityKind,
    /// Road graph intersection node where trucks enter/exit this facility's bays.
    pub host_node: NodeId,
    /// World center of the city block housing this facility's yard & bays.
    pub block_center: Vec2,
    /// Footprint size of the facility lot inside its city block (meters).
    pub block_size: f32,
    /// Current integer inventory available for pickup (Source) or recently received buffer (Destination).
    pub inventory: u32,
    /// Maximum stored inventory at a Source (or visual dock buffer cap at a Destination).
    pub max_inventory: u32,
    /// Production rate in items per second (Source only; 0.0 for Destination).
    pub production_rate: f32,
    /// Fractional accumulator for deterministic production ticks.
    pub production_accum: f32,
    /// Loading or unloading throughput per bay (items per second).
    pub transfer_rate: f32,
    /// Lifetime items produced (Source) or delivered (Destination).
    pub total_produced: u64,
    pub total_delivered: u64,
    /// Visual pulse timer `[0..1]` triggered whenever an item is produced or delivered.
    pub activity_pulse: f32,
    /// Truck loading/unloading bays owned by this facility.
    pub bays: Vec<BaySlot>,
    /// Cached shortest-path hop distances from every graph node to `host_node`.
    pub distances_to_host: Vec<u32>,
}

impl LogisticsFacility {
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
                // Hold accumulator capped near threshold when storage is full.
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
        if self.inventory > 0 {
            self.inventory -= 1;
            true
        } else {
            false
        }
    }

    /// Records one unit of commodity delivered to a Destination facility.
    pub fn receive_one_item(&mut self) {
        self.total_delivered += 1;
        // Keep a rolling visual dock pile capped at `max_inventory`.
        self.inventory = (self.inventory + 1).min(self.max_inventory);
        self.activity_pulse = 1.0;
    }

    /// Number of bays currently holding a truck.
    pub fn occupied_bays(&self) -> usize {
        self.bays.iter().filter(|b| !b.is_free()).count()
    }
}

/// Container holding all logistics facilities on the map and keeping their
/// shortest-path routing fields synchronized with [`RoadGraph`].
#[derive(Clone, Debug)]
pub struct LogisticsWorld {
    pub facilities: Vec<LogisticsFacility>,
    pub source_id: FacilityId,
    pub dest_id: FacilityId,
    cached_graph_revision: u64,
}

impl LogisticsWorld {
    /// Creates the default Farm (Source) and Market (Destination) on the 4x4 grid:
    /// - **Farm** in top-left city block `(0, 0)`, connected to Node `#00`, producing Circles.
    /// - **Market** in bottom-right city block `(cols-2, rows-2)`, connected to Node `#15`, wanting Circles.
    pub fn new_farm_and_market(graph: &RoadGraph) -> Self {
        let spacing = graph.block_spacing;
        let origin_x = -0.5 * (graph.grid_cols - 1) as f32 * spacing;
        let origin_y = -0.5 * (graph.grid_rows - 1) as f32 * spacing;
        let block_size = spacing - 22.0;

        // Top-left city block (0, 0) adjacent to intersection Node #00.
        let farm_host: NodeId = 0;
        let farm_center = Vec2::new(origin_x + 0.5 * spacing, origin_y + 0.5 * spacing);
        // Line 4 loading bays neatly along the upper-left apron of the Farm lot, facing North.
        let farm_bays = (0..4)
            .map(|i| {
                let offset_x = -21.0 + i as f32 * 11.5;
                let pos = farm_center + Vec2::new(offset_x, -block_size * 0.5 + 7.5);
                BaySlot::new(pos, Vec2::new(0.0, -1.0))
            })
            .collect();

        let farm = LogisticsFacility {
            id: 0,
            name: "Circle Farm",
            kind: FacilityKind::Source,
            commodity: CommodityKind::Circle,
            host_node: farm_host,
            block_center: farm_center,
            block_size,
            inventory: 8,
            max_inventory: 24,
            production_rate: 1.15, // Produces ~1.15 circles/sec
            production_accum: 0.0,
            transfer_rate: 2.2, // Loads ~2.2 circles/sec per bay
            total_produced: 8,
            total_delivered: 0,
            activity_pulse: 0.0,
            bays: farm_bays,
            distances_to_host: graph.distances_to(farm_host),
        };

        // Bottom-right city block (cols-2, rows-2) adjacent to intersection Node #(cols*rows - 1).
        let market_host: NodeId = graph.nodes.len() - 1;
        let market_c = (graph.grid_cols - 2) as f32;
        let market_r = (graph.grid_rows - 2) as f32;
        let market_center = Vec2::new(
            origin_x + (market_c + 0.5) * spacing,
            origin_y + (market_r + 0.5) * spacing,
        );
        // Line 4 unloading bays neatly along the lower-right apron of the Market lot, facing South.
        let market_bays = (0..4)
            .map(|i| {
                let offset_x = -13.5 + i as f32 * 11.5;
                let pos = market_center + Vec2::new(offset_x, block_size * 0.5 - 7.5);
                BaySlot::new(pos, Vec2::new(0.0, 1.0))
            })
            .collect();

        let market = LogisticsFacility {
            id: 1,
            name: "Circle Market",
            kind: FacilityKind::Destination,
            commodity: CommodityKind::Circle,
            host_node: market_host,
            block_center: market_center,
            block_size,
            inventory: 0,
            max_inventory: 24,
            production_rate: 0.0,
            production_accum: 0.0,
            transfer_rate: 2.5, // Unloads ~2.5 circles/sec per bay
            total_produced: 0,
            total_delivered: 0,
            activity_pulse: 0.0,
            bays: market_bays,
            distances_to_host: graph.distances_to(market_host),
        };

        let source_id = farm.id;
        let dest_id = market.id;

        Self {
            facilities: vec![farm, market],
            source_id,
            dest_id,
            cached_graph_revision: graph.geometry_revision,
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

    /// Recomputes cached shortest-path fields if `graph` topology changed, and advances production.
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
    }

    /// Returns whether a grid city block `(c, r)` is occupied by a logistics facility.
    pub fn is_facility_block(&self, graph: &RoadGraph, c: isize, r: isize) -> bool {
        if c == 0 && r == 0 {
            return true;
        }
        c == (graph.grid_cols as isize - 2) && r == (graph.grid_rows as isize - 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn farm_produces_circles_at_configured_rate_up_to_cap() {
        let graph = RoadGraph::new_grid(4, 4, 95.0, 2);
        let mut world = LogisticsWorld::new_farm_and_market(&graph);
        world.facilities[world.source_id].inventory = 0;
        world.facilities[world.source_id].total_produced = 0;
        world.facilities[world.source_id].production_rate = 2.0; // 2 items/sec
        world.facilities[world.source_id].max_inventory = 10;

        let dt = 1.0 / 60.0;
        // Simulate 3.0 seconds -> should produce 6 circles.
        for _ in 0..180 {
            world.update(&graph, dt);
        }
        assert_eq!(world.source().inventory, 6);
        assert_eq!(world.source().total_produced, 6);

        // Simulate 5.0 more seconds -> should cap at max_inventory (10).
        for _ in 0..300 {
            world.update(&graph, dt);
        }
        assert_eq!(world.source().inventory, 10);
        assert_eq!(world.source().total_produced, 10);
    }

    #[test]
    fn shortest_path_distance_field_matches_4x4_manhattan_grid() {
        let graph = RoadGraph::new_grid(4, 4, 95.0, 2);
        let world = LogisticsWorld::new_farm_and_market(&graph);
        // On a 4x4 grid, Node #00 (0,0) to Node #15 (3,3) is exactly 6 hops.
        assert_eq!(world.destination().distances_to_host[0], 6);
        assert_eq!(world.destination().distances_to_host[15], 0);
        assert_eq!(world.source().distances_to_host[15], 6);
        assert_eq!(world.source().distances_to_host[0], 0);
    }
}
