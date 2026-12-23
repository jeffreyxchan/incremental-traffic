# Incremental Traffic — Development Guide

**Incremental Traffic** is a lightweight, deterministic 2D top-down traffic and logistics simulation built with **Rust**, **Macroquad**, and **WebAssembly (`wasm32-unknown-unknown`)**.

---

## Architecture Summary

| Module | Responsibility |
| --- | --- |
| `src/road_graph.rs` | Directional road network (`RoadGraph`), `IntersectionNode` (All-Way Stop, 3-way Yield, Traffic Light, Roundabout), `RoadEdge`, `Lane`, arc-length parameterized `Spline1D` curves, and reverse-BFS shortest-path fields. |
| `src/logistics.rs` | Supply-chain facilities (`LogisticsWorld`, `LogisticsFacility`, `BaySlot`, `CommodityKind::Circle`): **Circle Farm** (Source producing circles into inventory) and **Circle Market** (Destination demanding circles), each with truck loading/unloading bays. |
| `src/vehicle.rs` | 1D lane-bound `Vehicle` state, zero-dependency `DeterministicRng`, and `TrafficSimulation` running a 60 Hz IDM-lite car-following loop plus delivery truck round trips (load to max or 10s source timeout; immediate exit after unloading or 10s empty wait at destination). |
| `src/renderer.rs` | Hardware **GPU instanced renderer** built on Macroquad's underlying `miniquad::RenderingBackend` (`VertexStep::PerInstance`). Renders the grid, facilities, bays, roads/markings, live circle inventory/cargo, and all active vehicles in **<= 3 world draw calls**. |
| `src/main.rs` | Primary game loop, camera pan/zoom controller, intersection upgrade menu & inspection dialog, traffic + supply-chain HUD overlays, and simulation loop. |
| `src/settings.rs` | Modal tabbed settings popup (`SettingsMenu`, `SettingsTab`, `GameSettings`), pause-while-open lifecycle, and the **Controls** mouse scroll sensitivity slider. |

---

## Prerequisites

1. Install Rust via [rustup](https://rustup.rs/).
2. Add the WebAssembly compilation target:
   ```bash
   rustup target add wasm32-unknown-unknown
   ```
3. *(Linux native desktop runs only)* Install Macroquad's system libraries:
   ```bash
   sudo apt-get install pkg-config libx11-dev libxi-dev libgl1-mesa-dev libasound2-dev
   ```

---

## Running Natively (Desktop)

```bash
# Type-check & verify borrow checker
cargo check

# Run unit tests (splines, IDM braking, traffic signals, 100-vehicle determinism)
cargo test

# Launch native desktop window
cargo run
```

---

## Building for WebAssembly (Local Browser Testing)

1. Compile the optimized release WASM binary:
   ```bash
   cargo build --target wasm32-unknown-unknown --release
   ```
2. Assemble the static `dist/` directory:
   ```bash
   mkdir -p dist
   cp target/wasm32-unknown-unknown/release/incremental-traffic.wasm dist/
   cp index.html mq_js_bundle.js dist/
   ```
3. Serve `dist/` over a local static HTTP server (browsers require HTTP for `.wasm` streaming):

   **Option A — Python 3 (built-in on macOS/Linux):**
   ```bash
   python3 -m http.server 8080 --directory dist
   ```

   **Option B — Rust `basic-http-server`:**
   ```bash
   cargo install basic-http-server
   basic-http-server dist -a 127.0.0.1:8080
   ```

   Then open `http://localhost:8080` in your browser.

---

## Controls

- **Pan Camera**: `W/A/S/D`, Arrow keys, or click-and-drag
- **Zoom**: Mouse wheel, `Q`/`E`, or `-`/`+`
- **Upgrade Intersections**: Select an upgrade (`Yield`, `Traffic Light`, `Roundabout`) from the left-side palette and click a map node (or click the yielding street on a 3-way intersection for `Yield`). Click any upgraded intersection with no tool active to open its menu and remove the upgrade back to an All-Way Stop (`Esc`, right-click, or click again to clear)
- **Simulation Speed**: `Space` (Pause/Resume), `1` (1x), `2` (2x), `3` (4x)
- **Reset Camera**: `R`
- **Settings Menu**: `Esc` or bottom-right **Settings** button (pauses simulation while open; includes the **Controls** tab with Mouse Scroll Sensitivity)

---

## Automated GitHub Pages Deployment

Every push to the `main` branch triggers `.github/workflows/deploy.yml`, which builds the release WASM bundle into `dist/` and publishes it to GitHub Pages.

> **One-time GitHub repository setup:** Go to **Settings -> Pages -> Build and deployment -> Source** and select **GitHub Actions**.
