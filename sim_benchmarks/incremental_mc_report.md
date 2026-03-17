# Incremental Marching Cubes — Performance Report

## Problem
At 0.1mm resolution (741×391×391 = 113M voxels), each `extract_surface()` call
takes 1.78s. With 100+ timelapse frames, marching cubes alone costs ~178s.
The full benchmark with rendering took 1549s (26 min), with >75% spent on rendering.

## Solution
Block-based incremental marching cubes: divide the grid into 32³ blocks (4056 total).
On each frame, only re-extract blocks that were modified by the tool.

The tool footprint at 0.1mm spans 1×1×8 blocks per stamp. With accumulated dirty
tracking between frames, each update re-extracts ~8-32 blocks instead of the full grid.

## Results

### Per-frame extraction time
| Resolution | Full MC | Incremental MC | Speedup | Dirty blocks |
|-----------|---------|----------------|---------|-------------|
| 0.5mm | 0.023s | 0.005s | 4x | ~2 |
| 0.3mm | 0.084s | 0.018s | 5x | ~12 |
| 0.2mm | 0.249s | 0.034s | 7x | ~16 |
| **0.1mm** | **1.779s** | **0.096s** | **19x** | **~32** |

### End-to-end benchmark (0.1mm, 4 angles, stepover 1.0mm)
| | Full MC (run79) | Incremental MC (run82) |
|---|---|---|
| Wall time | **1549s (26 min)** | **633s (10.5 min)** |
| Score | 93.0 | 93.0 (identical) |
| Overcut | 0 | 0 (identical) |
| Accuracy | 98.2% | 98.2% (identical) |
| Timelapse frames | 253 | 253 |

**59% faster overall** with identical output quality.

### Projected 100-frame timelapse
| Resolution | Full MC | Incremental MC | Saved |
|-----------|---------|----------------|-------|
| 0.5mm | 2s | 1s | 2s |
| 0.3mm | 8s | 2s | 6s |
| 0.2mm | 25s | 4s | 21s |
| **0.1mm** | **178s** | **11s** | **167s** |

## Implementation
- `cnc/surface/incremental_mc.py`: `IncrementalMC` class
  - `extract_full()`: initial full pass (caches all blocks)
  - `update_blocks(dirty)`: re-extracts only dirty blocks, returns merged mesh
  - `dirty_blocks_for_region(center, footprint)`: computes which blocks a stamp touches
- Block size: 32 (3.2mm at 0.1mm res) — optimal for this footprint size
- Each block extracted with 1-voxel overlap, faces clipped to block interior

## Block size comparison (0.1mm)
| Block size | Init time | Update time | Total blocks |
|-----------|-----------|-------------|-------------|
| 32 | 1.88s | 0.098s | 4056 |
| 48 | 2.01s | 0.117s | 1296 |
| 64 | 2.17s | 0.148s | 588 |

BS=32 is fastest for incremental updates despite more blocks — smaller blocks
mean less wasted computation per dirty block.
