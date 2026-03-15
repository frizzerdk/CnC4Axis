# CnC - DIY 4-Axis CNC CAM Tool

## Project Overview
Python tool for indexed 4-axis (3+1) CNC carving of D&D miniatures on a Snapmaker Artisan.
Material removal simulation, toolpath generation, and G-code output — built from scratch.

## Tech Stack
- Python 3.12, managed with **uv** (`uv add`, `uv run`, etc.)
- numpy, moderngl + pyglet, scikit-image, trimesh
- Minimize external dependencies — build core algorithms ourselves

## Architecture
- `cnc/voxel/` — Voxel grid (numpy uint8), shapes, boolean ops
- `cnc/tool/` — Tool geometry, swept volumes, collision detection
- `cnc/machine/` — Coordinate transforms, A-axis rotation, Snapmaker config
- `cnc/vis/` — moderngl + pyglet rendering, shaders
- `cnc/surface/` — Marching cubes isosurface extraction
- `cnc/sim/` — Simulation orchestrator

## Key Principles
- Build from scratch where it makes sense — no poorly maintained C++ library deps
- Solve the specific problem first (Snapmaker Artisan + miniatures), but keep interfaces clean for generalization
- Voxel grid at 0.1mm resolution, uint8 (not bitpacked) — simplicity over memory savings
- Precomputed tool footprints for fast vectorized subtraction
- Don't over-engineer — keep it simple, iterate
- **Modular design**: rendering, tool algorithms, and input formats should be swappable. Use clean interfaces so we can change the renderer, swap in a different toolpath algorithm, or add new input formats (STL, OBJ, etc.) without rewriting the core.

## Conventions
- Use numpy vectorized operations over Python loops wherever possible
- Coordinate systems: machine (X,Y,Z,A) → workpiece (rotated by A around X) → voxel indices
- Snapmaker Artisan axes: X=left/right (gantry), Y=front/back (bed), Z=up/down (spindle), A=rotation (degrees, parallel to X)
- Z convention: positive=up, negative=plunge into material. Z=0 at work surface.
- Rotary axis (A-axis) is along X. Workpiece is long along X, held by chucks at both X ends.
- Input meshes loaded via trimesh (STL, OBJ, PLY support) and voxelized into the grid
