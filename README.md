# CnC4Axis

**DIY 4-axis CNC CAM tool** — voxel-based material removal simulation, toolpath generation, and G-code output for indexed rotary machining.

Built from scratch in Python. Designed for carving D&D miniatures on a Snapmaker Artisan, but the architecture is general-purpose.

<p align="center">
  <img src="benchmark/output/run64_3d_4ang/turntable.gif" alt="Carved DNA helix — 360° turntable" width="400">
  <img src="demos/output/helix/02_helix_turntable.gif" alt="DNA helix reference shape" width="400">
</p>
<p align="center">
  <em>Left: CNC-carved result (simulated) &nbsp;|&nbsp; Right: Target reference shape</em>
</p>

---

## What It Does

```
STL/OBJ model  →  Voxelize  →  Generate toolpaths  →  Simulate cuts  →  G-code
```

1. **Voxelize** a 3D model (or built-in test shapes) into a high-resolution grid (down to 0.1mm)
2. **Generate toolpaths** for indexed 4-axis machining — the workpiece rotates to discrete angles (0°, 90°, 180°, 270°) and the tool carves from each direction
3. **Simulate** material removal with exact voxel subtraction and collision detection
4. **Output G-code** ready for your CNC machine

<p align="center">
  <img src="benchmark/output/run35_8ang_split/timelapse_small.gif" alt="8-angle indexed machining timelapse" width="600">
</p>
<p align="center"><em>Timelapse: material removal across 8 rotary angles</em></p>

---

## Quick Start

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (Python package manager)
- OpenGL-capable GPU (for 3D visualization)

### Install

```bash
git clone https://github.com/frizzerdk/CnC4Axis.git
cd CnC4Axis
uv sync
```

### Run

```bash
# Interactive 3D viewer — carve with keyboard controls
uv run python main.py

# Run all demos (generates PNGs and GIFs to demos/output/)
uv run python demos/run_all.py

# Generate toolpath for a model
uv run python benchmark/run.py --stl your_model.stl

# Generate toolpath for built-in DNA helix test shape
uv run python benchmark/run.py --res 0.5 --angles 4
```

### Interactive Viewer Controls

| Key | Action |
|-----|--------|
| Arrow keys | Move tool X/Y |
| `W` / `S` | Move tool Z up/down |
| `Space` | Cut material |
| `R` | Reset stock |
| `Esc` | Quit |
| Mouse drag | Orbit camera |
| Scroll | Zoom |

---

## How It Works

### The Pipeline

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────┐
│  Load mesh  │────▶│  Voxelize    │────▶│  For each    │────▶│  Output  │
│  (STL/OBJ)  │     │  to 3D grid  │     │  rotation:   │     │  G-code  │
└─────────────┘     └──────────────┘     │             │     └──────────┘
                                          │ 1. Compute  │
                                          │    safe zone│
                                          │ 2. Generate │
                                          │    scanlines│
                                          │ 3. Simulate │
                                          │    & verify │
                                          └─────────────┘
```

### Indexed 4-Axis Machining

The workpiece is mounted on a rotary axis (A-axis, parallel to X). Instead of continuous rotation, the part **indexes** — locks at fixed angles — while the tool cuts a 3-axis profile from that direction. Rotating through multiple angles gives access to the full surface.

<p align="center">
  <img src="demos/output/simulation/step_0_A0.png" alt="A=0°" width="195">
  <img src="demos/output/simulation/step_1_A90.png" alt="A=90°" width="195">
  <img src="demos/output/simulation/step_2_A180.png" alt="A=180°" width="195">
  <img src="demos/output/simulation/step_3_A270.png" alt="A=270°" width="195">
</p>
<p align="center"><em>Progressive carving at A = 0° → 90° → 180° → 270°</em></p>

### Forbidden Zone (Collision Avoidance)

For each angle, the system computes a **3D forbidden zone** — all positions where the tool center would collide with the target shape. This is a Minkowski sum computed via FFT convolution in O(N log N), making 0.1mm resolution feasible.

### Tool Types

```
  Ball Nose        Flat End Mill       V-Bit
     ╭╮               ┌┐               /\
    ╭╯╰╮             ┌┘└┐             /  \
    │  │             │  │            /    \
    │  │             │  │           │    │
    │  │             │  │           │    │
```

Each tool profile generates a precomputed voxel footprint, cached per resolution for fast material subtraction.

---

## Project Structure

```
cnc/
├── voxel/        Voxel grid, shapes, boolean ops
├── tool/         Tool geometry, swept volumes, collision
├── machine/      Coordinate transforms, Snapmaker config
├── sim/          Simulation engine, G-code playback
├── surface/      Marching cubes (full + incremental)
├── gcode/        G-code parsing and generation
└── vis/          3D rendering (moderngl + pyglet)

benchmark/        Toolpath algorithm, scoring, benchmarks
demos/            Interactive demos with visual output
tests/            Unit tests
```

### Key Modules

| Module | What it does |
|--------|-------------|
| `cnc/voxel/grid.py` | Core `VoxelGrid` — uint8 numpy array with coordinate transforms |
| `cnc/tool/geometry.py` | Tool profiles (BallNose, FlatEndMill, VBit) with footprint generation |
| `cnc/tool/sweep.py` | Swept volume computation for linear tool motion |
| `cnc/sim/engine.py` | Simulation orchestrator — frame transforms, material removal, collision |
| `cnc/surface/incremental_mc.py` | Block-based incremental marching cubes (19x faster at 0.1mm) |
| `benchmark/toolpath.py` | The main toolpath generation algorithm |

---

## Performance

Core algorithms are optimized for high-resolution grids:

| Technique | Speedup | Used for |
|-----------|---------|----------|
| **FFT convolution** | O(N log N) vs O(N*K) | 3D forbidden zone dilation |
| **Incremental marching cubes** | 19x faster | Real-time mesh updates at 0.1mm |
| **Numba JIT** | ~10x | Footprint stamping inner loop |
| **Material-aware scanlines** | 39% less machining time | Skip air where previous angles already cut |
| **Precomputed footprints** | Cached per resolution | Avoid recomputing tool geometry |

---

## Demos

Run individual demos to see specific features:

```bash
uv run python demos/demo_voxel.py        # Voxel grid + boolean operations
uv run python demos/demo_tool.py         # Tool footprints and swept cuts
uv run python demos/demo_helix.py        # DNA helix reference shape
uv run python demos/demo_simulation.py   # Full indexed 4-axis simulation
uv run python demos/demo_gcode.py        # G-code generation and playback
uv run python demos/demo_coordinates.py  # Coordinate system transforms
uv run python demos/demo_viewer.py       # Interactive 3D viewer
```

<p align="center">
  <img src="demos/output/voxel/01_cylinder.png" alt="Cylinder stock" width="260">
  <img src="demos/output/tool/01_crosshatch.png" alt="Tool crosshatch cuts" width="260">
  <img src="demos/output/helix/01_helix.png" alt="DNA helix" width="260">
</p>
<p align="center"><em>Stock cylinder &nbsp;|&nbsp; Tool crosshatch pattern &nbsp;|&nbsp; DNA helix target</em></p>

---

## Benchmarks

The benchmark pipeline scores toolpath quality on accuracy, material removal, speed, and efficiency:

```bash
# Run with defaults (DNA helix, 0.5mm, 4 angles)
uv run python benchmark/run.py

# High resolution
uv run python benchmark/run.py --res 0.1 --angles 4

# Custom model
uv run python benchmark/run.py --stl model.stl --diameter 35 --length 70

# Different tool
uv run python benchmark/run.py --tool ballnose --tool-diameter 6
```

Output goes to `benchmark/output/` with rendered PNGs, GIFs, score breakdowns, and generated G-code.

---

## Machine Configuration

Default config targets the **Snapmaker Artisan** with rotary module:

| Axis | Direction | Range |
|------|-----------|-------|
| **X** | Left/right (gantry) | 0–400mm |
| **Y** | Front/back (bed) | 0–400mm |
| **Z** | Up/down (spindle) | 0–400mm |
| **A** | Rotation (parallel to X) | 0–360° |

The coordinate system and machine config are abstracted in `cnc/machine/` — swap in your own machine by providing different axis limits and conventions.

---

## Tech Stack

- **Python 3.12** managed with [uv](https://docs.astral.sh/uv/)
- **numpy** — vectorized voxel operations
- **moderngl + pyglet** — GPU-accelerated 3D visualization
- **scikit-image** — marching cubes isosurface extraction
- **trimesh** — mesh loading (STL, OBJ, PLY)
- **numba** — JIT compilation for inner loops
- **scipy** — FFT convolution for forbidden zone computation

---

## Tests

```bash
uv run pytest tests/
```

---

## License

This project is currently unlicensed. All rights reserved.
