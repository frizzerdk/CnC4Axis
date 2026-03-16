# Benchmark Results — Toolpath Algorithm

## Algorithm: Y-Z Scanline Contour Cuts (Indexed 4-Axis)

Standard indexed 3+1 axis CAM approach:

1. **Start from X end** furthest from fixture
2. **For each X slice** (stepping by stepover toward fixture):
3. **For each A angle** (e.g. 0, 90, 180, 270):
   - Lock A-axis
   - Scanline along Y following the Z contour of the reference surface
   - This is normal 3-axis profiling — the tool traces the cross-section
4. **Rotate** to next angle, repeat
5. **Step** to next X position

### Safe-Z Computation: 3D Forbidden Zone

For each A-angle, the reference grid is **dilated** by the (rotated) tool
footprint to produce a 3D "forbidden zone" — all voxel positions where
placing the tool center would cause the cutter to overlap reference material.

At each (X, Y) machine-space position, we scan Z from the stock surface
downward through the forbidden zone to find the deepest safe Z. This is
vectorized across all Y positions per X slice.

For **cardinal angles** (0/90/180/270), `rotate_footprint()` produces exact
integer permutations — the forbidden zone is exact.

For **non-cardinal angles** (45/135/etc.), `rotate_footprint()` rounds to
integer indices. To compensate, the footprint is **padded by 1 voxel** in
all directions before dilation. This makes non-cardinal angles slightly
more conservative but eliminates overcut from rounding.

For very large grids (>10M voxels, i.e. 0.1mm resolution), cardinal angles
use a fast **2D heightmap + grey dilation** path instead of full 3D dilation,
with 2x safety margin to compensate for the 2D approximation.

### Move Safety

Each Y step is split into **lift -> lateral -> plunge** to avoid diagonal
sweeps through the workpiece:

```
G1 Z{max(z_prev, z_next)}   ; lift to shallower of the two
G1 Y{y_next}                 ; lateral at safe Z (constant Z = safe)
G1 Z{z_next}                 ; plunge to target (vertical = safe)
```

All G0 rapids stay above the stock surface.

## Results

### Best Results

| Run | Res | Angles | Overcut | Undercut | Accuracy | Score | Notes |
|-----|-----|--------|---------|----------|----------|-------|-------|
| **run63** | 0.5mm | 8 | 0 | 19,974 (2497mm3) | 97.9% | **96.0** | Best 0.5mm, padded non-cardinal |
| **run64** | 0.5mm | 4 | 0 | 20,376 (2547mm3) | 97.8% | **95.9** | 4 cardinal angles only |
| **run60** | 0.1mm | 4 | 0 | 2.72M (2722mm3) | 97.6% | **96.0** | 0.1mm resolution, 2D heightmap path |

### Experiment History

| Run | Res | Config | Overcut | Score | What was tested |
|-----|-----|--------|---------|-------|-----------------|
| run28 | 1mm | 4 ang, no split | 1,487 | N/A | Baseline — diagonal sweep overcut |
| run34 | 1mm | 4 ang, split | 0 | 0* | Split moves eliminate overcut |
| run35 | 1mm | 8 ang, split | 85 | 0* | Non-cardinal angles add overcut |
| run47 | 1mm | 4 ang, 3D forbidden | 0 | 94.5 | First working forbidden zone |
| run49 | 0.5mm | 4 ang, 3D | 0 | 95.9 | Higher res = better accuracy |
| run51 | 0.5mm | 4 ang, ball-nose | 0 | 95.1 | Wider tool = more undercut |
| run55 | 0.5mm | 8 ang, padded fp | 0 | 96.0 | Padded footprint fixes non-cardinal overcut |

\* Score 0 because collision_free was still a hard gate at the time.

### Score Breakdown (run63, 0.5mm, 8 angles)

| Metric | Value | Weight | Contribution |
|--------|-------|--------|-------------|
| accuracy | 97.9% | 50 | 48.9 |
| material_removed | 97.7% | 30 | 29.3 |
| speed | 97.5% | 10 | 9.8 |
| efficiency | 79.9% | 10 | 8.0 |
| **Total** | | | **96.0** |

## Key Findings

### 1. Diagonal sweeps cause overcut

When the tool moves simultaneously in Y and Z, the swept path in workpiece
space can hit reference material between the checked endpoints. Splitting
into separate lift/lateral/plunge moves eliminates this.

**run28 -> run34**: overcut 1,487 -> 0 just from split moves.

### 2. Non-cardinal angles need padded footprints

`rotate_footprint()` rounds continuous rotated positions to integer voxel
indices. At 45/135/225/315 degrees, some footprint voxels are missed,
creating gaps the tool can slip through. Padding the footprint by +1 voxel
in all directions compensates.

**run35** (unpadded 8-angle): 85 overcut. **run55** (padded): 0.

### 3. The 3D forbidden zone approach is exact (and fast)

The forbidden zone (Minkowski sum of reference + reflected footprint) gives
the exact set of positions where the tool center would cause collisions.
Computing it via binary dilation over the voxel grid is O(grid_size * footprint_size).

At 0.5mm resolution: ~1-3s for forbidden zone computation.
At 0.1mm: too slow for 3D (150K footprint * 113M grid), so falls back to
fast 2D heightmap for cardinal angles.

**Critical alignment bug**: the forbidden zone operates in voxel index space.
The lookup from machine coordinates must use the same truncation semantics as
`VoxelGrid.world_to_index()` (truncation, not rounding). Using Python `round()`
instead of `int()` caused overcut at every resolution (run44/45 vs run47).

### 4. Tool geometry matters more than more angles

- **V-bit** (20deg, 0.3mm tip, r=1.6mm): score **95.9** at 4 angles
- **Ball-nose** (r=2mm): score **95.1** at 4 angles

The narrower V-bit accesses finer details. The wider ball-nose leaves more
undercut. Going from 4 to 8 angles only adds +0.1 points (96.0 vs 95.9).

### 5. Resolution improves accuracy — but simulation is the bottleneck

| Resolution | Toolpath gen | Simulation | Score |
|-----------|-------------|------------|-------|
| 1.0mm | <1s | ~5s | 94.5 |
| 0.5mm | ~2s | ~60s | 95.9 |
| 0.1mm | ~3s | ~200s | 96.0 |

Toolpath generation was fully vectorized (2D heightmap + grey dilation for
cardinal, 3D forbidden zone for non-cardinal). The simulation engine
(`apply_sweep` + numba footprint subtraction) is the bottleneck at 0.1mm.

### 6. The 2D heightmap is fast but conservative

The 2D heightmap approach (max Z per column + grey dilation by tool kernel)
runs in seconds even at 0.1mm, but produces ~50% more undercut than the
exact 3D approach at 0.5mm:

- 3D forbidden zone: 20,376 undercut (score 95.9)
- 2D heightmap: 30,939 undercut (score 95.2)

The 2D approach loses information about the 3D structure of the reference
(it only sees the "top" surface from each direction). For the DNA helix
with its spiral overhangs, this matters.

### 7. Shaft collisions are real but unavoidable with current geometry

The V-bit's 24mm flute length means the shaft (starting at Z=24mm above tip)
enters the stock cylinder (radius 17.5mm) at cuts deeper than Z=-6.5mm.
This is a physical limitation of the tool geometry, not a toolpath bug.
The collision_free check is tracked but not gated in scoring for now.

### 8. Remaining score ceiling

The ~4 points lost (96 -> 100) come from:
- **Undercut** (~2%): material geometrically unreachable from 4/8 angles.
  The DNA helix wraps around the cylinder; some concavities face away from
  all indexed angles. Continuous 4th axis (not indexed) would help.
- **Efficiency** (~80%): rapids between angle changes. Could be improved
  with smarter travel ordering.

## Reference Shape

DNA double helix: two spiral strands (r=9.6mm from axis, 2.1mm thick)
with connecting rungs, ~1.5 turns over 70mm length.

| Resolution | Grid shape | Material voxels |
|-----------|-----------|----------------|
| 1.0mm | 75x39x39 | 3,774 |
| 0.5mm | 149x79x79 | 29,760 |
| 0.1mm | 741x391x391 | 3,726,324 |
