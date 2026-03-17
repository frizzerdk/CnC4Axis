# Toolpath Efficiency Research

## Goal
Same accuracy and zero overcut, but significantly less travel distance and estimated machining time.

## Baseline (run64, 0.5mm, 4 angles)
- Cutting distance: 79,090 mm
- Rapid distance: 20,176 mm
- Total distance: 99,266 mm
- Estimated time: 135 min
- Efficiency: 79.7%
- Accuracy: 97.8%
- Score: 95.9

## Where time is wasted

### 1. Cutting air (~30-40% of cuts estimated)
The tool follows the safe-Z contour at every (X, Y, angle) even if a previous
angle already removed the material there. At angle 90, the tool re-traces
areas already carved at angle 0.

### 2. Retract/reposition rapids (~20% of distance)
For each (X, angle) combination: retract to retract_z, rotate, reposition X/Y,
plunge. With 4 angles × ~140 X slices = 560 retract cycles.

### 3. Full Y scan width
Every scanline spans the full Y range (-19 to +19mm). But at many X positions,
only a portion of the Y range has material.

## Strategies to explore

### A. Material-aware cutting (skip air)
After computing the forbidden zone for all angles, simulate the removal order:
track which voxels have been carved. For subsequent angles, only generate
G-code where material still remains above the safe-Z.

### B. Smarter travel ordering
- Process angles that share retract position together
- Minimize retract height (only retract to local clearance, not full retract_z)
- Skip scanlines entirely when no material to remove

### C. Continuous 4-axis rotation
Instead of lock-A-then-scan, rotate A as the tool moves. The tool spiral-wraps
around the workpiece, always cutting from the optimal direction.

### D. Adaptive stepover
Use coarser X step in flat areas, finer in detailed areas.

## Experiment Log

| # | Change | Cut dist | Rapid | Time | Accuracy | Score | Notes |
|---|--------|----------|-------|------|----------|-------|-------|
| 64 | Baseline 4-ang | 79,090 | 20,176 | 135m | 97.8% | 95.9 | |
| 63 | Baseline 8-ang | 159,460 | 40,192 | 272m | 97.9% | 96.0 | |
| 66 | Cylinder surface skip | 76,866 | 20,174 | 131m | 97.8% | 95.9 | -3% cut, trims Y edges |
| 67 | + local retract (broken) | 76,866 | 20,174 | 131m | 97.8% | 95.9 | no effect, max=retract_z |
| 68 | Full diagonal moves | 70,708 | 20,174 | 121m | 97.7% | 0.0 | 4369 overcut! |
| 69 | Smart diagonal (2*res) | 75,228 | 20,174 | 128m | 97.9% | 96.0 | safe, -5% cut |
| 70 | Angle-first ordering | 75,228 | 20,588 | 128m | 97.9% | 95.9 | slight rapid increase |
| 71 | Local retract (fixed) | 71,403 | 17,017 | 121m | 97.9% | 96.2 | **-16% rapid** |
| 72 | Saved run71 | 71,403 | 17,017 | 121m | 97.9% | 96.2 | |
| 73 | Diagonal 3*res thresh | 70,910 | 17,017 | 121m | 98.0% | 96.2 | -10% cut, +0.1% acc |
| 74 | Material-aware (segmented) | 39,301 | 25,635 | 69m | 97.8% | 93.7 | -45% cut, but low eff |
| 76 | + gap bridging | 42,912 | 18,673 | 74m | 97.8% | 94.8 | better eff |
| **77** | **Scanline-level skip** | **48,295** | **12,186** | **82m** | **97.9%** | **96.0** | **-39% time, same acc** |
| **78** | **+ stepover 1.0mm** | **25,122** | **6,674** | **42m** | **97.6%** | **95.7** | **-69% time, -0.2 score** |

## Key findings so far

### 75% of cutting distance was Z lift/plunge (SOLVED)
Split-move pattern (lift→lateral→plunge) added 3x overhead vs direct diagonal.
Safe threshold: 3*res allows diagonal moves for gentle slopes. Steeper transitions
still use split pattern. Saves ~10% cutting distance.

### Rapid distance dominated by Z retract (PARTIALLY SOLVED)
97% of rapid distance was Z movement (retract to 19.5mm and back). Local retract
based on the safe-Z profile maximum + clearance reduces rapids by 16%. Further
reduction possible by inter-scanline transitions without full retract.

### Angle-first ordering doesn't help
Processing all X slices at one angle before rotating reduces angle changes from
556 to 3, but doesn't significantly reduce rapids since most rapids are Z retracts
at each scanline, not angle-change positioning.

### Material-aware scanline skipping (IMPLEMENTED)
Interleaved simulation: after each angle's G-code is generated, simulate it on
a copy of the stock. The next angle's stock heightmap reflects the carved state.
If the stock heightmap shows no material above the safe-Z for an entire scanline,
skip it.

Key insight: segmenting within scanlines (multiple segments per Y scan) hurts
efficiency because each segment adds retract/approach rapids. Instead, skip
at the WHOLE SCANLINE level: if any Y position has material, cut the full contour.

Result: **39% less time** (82m vs 135m) with same accuracy and zero overcut.

### Score formula insight
The speed metric = cutting_time / total_time (a ratio), not absolute time.
Approaches that reduce cutting distance but add relative rapids (like fine
segmenting) hurt the ratio even though absolute time improves. The scanline-
level skip avoids this by not adding segment-level rapids.

## Next experiments to try
- Continuous 4-axis rotation (spiral toolpath)
- Adaptive stepover (coarser in flat areas)
- Different angle orderings for better material-aware skipping
- Multi-pass rough/finish (aggressive rough, conservative finish)
