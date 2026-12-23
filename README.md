# Incremental Traffic (Browser Rebuild)

> **Note:** This is an unofficial side project created to see if **Google Antigravity** could rebuild [**Incremental Traffic**](https://store.steampowered.com/app/5475960/Incremental_Traffic/) for the web browser so I could play it directly from the browser.

**Quick Play:** [Play Incremental Traffic in your browser](https://jeffreyxchan.github.io/incremental-traffic/)

## Original Game

All credit for the game concept and original design goes to [**Incremental Traffic**](https://store.steampowered.com/app/5475960/Incremental_Traffic/) by **Rischer Kriebl** on Steam. Since the original Steam release is Windows-only, this project explores recreating its core traffic-and-logistics gameplay loop in **Rust + Macroquad + WebAssembly**.

If you enjoy the idea, please check out and support the [original game on Steam](https://store.steampowered.com/app/5475960/Incremental_Traffic/).

---

## Play in the Browser

The latest `main` build is deployed automatically to GitHub Pages:

- **[Play Now on GitHub Pages](https://jeffreyxchan.github.io/incremental-traffic/)**

---

## What's Implemented

- **Seeded Procedural Maps:** Deterministic valley-town generation with curvy roads, a river splitting the map with bridges, and a New Game seed preview screen.
- **Supply Chains & Progression:** Multi-tier commodity trees starting from Tier-1 raw farms (**Circle**, **Square**, **Triangle**) through Tier-2 processors and Tier-3 2-input combiners to destination hubs, with 4-level delivery-rate goals that unlock map expansion, new chains, and additional intersection rules.
- **Facility & Fleet Management:** Upgradeable farm/processor production speed, storage capacity, and loading/unloading bays; three licensed truck tiers (**Light Truck**, **Box Truck**, **Heavy Truck**); and an interactive road-by-road **Path Editor** for customizing outbound and return routes.
- **Traffic Rules & Simulation:** Fixed road network where intersections start as **All-Way Stops** and can be upgraded via the left-side palette to **Yield** (including street-specific 3-way yields), **Traffic Lights**, or **Roundabouts**, running on a deterministic 60 Hz 1D lane-following simulation rendered with GPU instancing.
- **Browser Persistence:** Automatic `localStorage` autosave/continue support in the browser (and atomic local file saves when run natively).

---

## Controls

| Action | Input |
| --- | --- |
| Pan camera | `W` / `A` / `S` / `D`, Arrow keys, or click-and-drag |
| Zoom | Mouse wheel, `Q` / `E`, or `-` / `+` |
| Reset camera | `R` |
| Pause / Resume simulation | `Space` |
| Simulation speed (`1x` / `2x` / `4x`) | `1` / `2` / `3` |
| Pause / Settings / Cheats menu | `Esc` (or bottom-right **Settings** button) |

---

## Building & Running Locally

Requires [Rust](https://rustup.rs/) with the `wasm32-unknown-unknown` target:

```bash
# Run tests
cargo test

# Run natively on desktop
cargo run

# Build for browser (WebAssembly)
rustup target add wasm32-unknown-unknown
cargo build --target wasm32-unknown-unknown --release
mkdir -p dist
cp target/wasm32-unknown-unknown/release/incremental-traffic.wasm dist/
cp index.html mq_js_bundle.js dist/
python3 -m http.server 8080 --directory dist
```

See [DEVELOPMENT.md](DEVELOPMENT.md) for architecture notes, Linux desktop dependencies, and GitHub Pages deployment setup.
