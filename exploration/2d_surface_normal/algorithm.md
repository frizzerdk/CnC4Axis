# Continuous 4-Axis Toolpath Algorithm

## Problem Statement

Given a cylindrical stock and a reference shape inside it, generate G-code that
removes all stock material outside the reference using continuous 4-axis CNC
(Y, Z simultaneous with A rotation). The tool assembly (cutter + attachment +
spindle) must never collide with reference material.

## Tool Assembly (Real Snapmaker Dimensions)

```
                 ┌─────────────────────┐  ← Spindle plane (infinite, 30mm above tip)
            ┌────┴────┐                   ← Stage 2: r=3.0mm, l=3mm (holder)
            └────┬────┘
              ┌──┴──┐                     ← Stage 1: r=1.5875mm, l=3mm (collet)
              │     │                     ← Cylinder: r=1.5875mm (z=8.15..24mm)
              \     /                     ← Cone: r(z) = 0.15 + z×tan(10°)
               \ /
                v                         ← Tip: r=0.15mm
```

- V-bit 20° angle, 0.15mm tip, 1.5875mm max radius, 24mm flute
- Stage 1: r=1.5875mm, 3mm. Stage 2: r=3mm, 3mm. Spindle plane: 30mm above tip.

## Key Insights from Research

1. **All axes move simultaneously** — Y, Z, and A change together in every G1 move.
   The tool traces a continuous curve in (Y, Z, A) space, not discrete plunge-retract cycles.
2. **Inverse kinematics** — for a surface point with outward normal at angle θ,
   set A=θ so machine Z aligns with the approach direction. Y offsets to reach the point.
3. **Singularity at rotary center** — when tool passes near A-axis center, required
   angular velocity → infinity. Need avoidance or temporal smoothing (slow down).
4. **G93 inverse time feed** — for combined linear+rotary, F=1/time ensures constant
   surface speed regardless of distance from rotation center.
5. **Bridge trick** — connect separate reference blobs with thin (1px) bridges for
   planning purposes only. Makes collision checking simpler (one connected shape).
   Bridges are NOT part of the real reference — tool cuts through them freely.
6. **Tool body is infinite** — collision check must cover cutter cone, cylinder,
   stages, and spindle plane at every position along the path.
7. **Accessibility analysis** — at each A-angle, determine which Y positions allow
   the full tool assembly to reach the reference boundary without collision.

## Algorithm (Per-X-Slice, 2D)

### Step 0: Bridge blobs
Connect all reference blobs to the center with 1-pixel bridges → one connected
planning shape. Real reference (for scoring) stays as separate blobs.

### Step 1: Boundary + normals
Find boundary pixels of planning reference. Compute outward normal at each.
Each point gets: position (y_mm, z_mm), normal angle θ.

### Step 2: Rotated heightmap
For each A-angle (0→360, 1° steps):
- Rotate the planning reference by -A into machine frame
- For each Y position, find the topmost reference pixel → this is the "surface"
  as seen by the tool from above at this angle
- This gives a 1D heightmap: safe_z(y) at this angle

### Step 3: Trace the contour
At each A-angle, the tool tip should be at the reference surface. This means:
- Find the Y position where the surface is deepest (most material to remove)
- Or trace the full surface profile if multiple passes are needed
- The path in (Y, Z, A) space follows the reference contour continuously

### Step 4: Assembly collision filter
At each proposed (Y, Z, A) position, verify the full tool assembly clears:
- No reference pixel inside cutter footprint (except the cutting surface)
- No reference pixel inside stage1/stage2 footprint
- Spindle plane above stock surface at tool's Y position
Reject positions that fail. Find nearest legal position.

### Step 5: Generate G-code
Output continuous G1 moves with Y, Z, A (and F for feed rate).
Use G93 inverse time for proper surface speed near rotation center.

### Step 6: Multi-pass and cleanup
One revolution may not reach everything. Repeat with different depth offsets
or Y offsets until all accessible material is removed. Shadow zones may need
discrete retract-rotate-plunge moves.

## Strategies to Implement

### Strategy A: Contour-Following Sweep
At each A-angle, compute the rotated heightmap. Position tool tip at the
reference surface boundary at Y=0 (or nearest accessible Y). Sweep A 0→360
continuously. Simple, one pass per revolution. Limited by Y=0 constraint.

### Strategy B: Full Y-Scan Sweep
At each A-angle, scan across all Y positions. At each Y, plunge to safe Z.
This is like a lathe pass but with the tool moving sideways. Multiple Y
positions per angle step → much more material removed per revolution.
Trade-off: more moves, slower per revolution but fewer revolutions needed.

### Strategy C: Boundary-Tracing Spiral
Instead of sweeping by A-angle, trace the actual boundary of the reference
shape. The tool tip follows the contour in workpiece space, which maps to
a continuous (Y, Z, A) path. Natural surface-normal alignment. Multiple
concentric passes from stock surface down to reference boundary.

### Strategy D: Radial Depth Layers
Like roughing passes: start at stock surface, take successive depth layers.
At each layer depth, sweep A 0→360, moving Y to follow the layer contour.
Progressively deeper until reaching reference surface. Good for heavy
material removal with controlled chip load.
