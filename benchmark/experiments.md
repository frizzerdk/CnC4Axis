# Toolpath Optimization Experiments

## Goal
Maximize combined score while maintaining **zero events** (no nogo, spindle, or rapid collisions) and **zero overcut**.

## Constraints
- Resolution: 0.3mm
- Stepover: 0.15mm (fixed)
- Feedrate: F600 max
- MRR target: 20 mm³/s (stretch goal)
- All tests must pass

## Score Formula
`score = 40*accuracy + 30*material_removed + 20*mrr + 10*efficiency`

## Baseline (run127)
- Score: **86.2**
- Events: 0, Overcut: 0, Undercut: 67,278
- Accuracy: 97.0%, MRR: 10.89 (54%), Efficiency: 73.9%
- Cutting: 30.2km, Rapid: 10.7km, Moves: 40,935
- Config: 4 angles, batch=10, y_step=0.3, z_step=0.3, safety=2.0*res, nogo=3*res

## Experiment Log

| # | Method | Score | Events | OC | UC | Acc% | MRR | Eff% | Notes |
|---|--------|-------|--------|----|----|------|-----|------|-------|
| 0 | baseline (batch=10) | 86.2 | 0 | 0 | 67278 | 97.0 | 10.89 | 73.9 | reference |
| 1 | batch_size=1 | **88.3** | 0 | 0 | 70236 | 96.9 | 13.75 | 68.1 | best! more air-skip, MRR +26% |
| 2 | batch_size=2 | 88.1 | 0 | 0 | 69520 | 96.9 | 13.28 | 70.5 | close to bs=1 |
| 3 | batch_size=3 | 88.0 | 0 | 0 | 67756 | 97.0 | 13.05 | 71.2 | diminishing returns |
| 4 | batch_size=5 | 86.7 | 0 | 0 | 69447 | 96.9 | 11.65 | 72.9 | |
| 5 | batch_size=7 | 86.7 | 0 | 0 | 69737 | 96.9 | 11.63 | 73.0 | |
| 6 | batch_size=10 | 86.2 | 0 | 0 | 67278 | 97.0 | 10.90 | 73.9 | =baseline |
| 7 | batch_size=15 | 85.6 | 0 | 0 | 67170 | 97.0 | 10.30 | 74.5 | |
| 8 | batch_size=20 | 85.5 | 0 | 0 | 67166 | 97.0 | 10.12 | 74.6 | |
| 9 | batch_size=117 | 84.9 | 0 | 0 | 67010 | 97.0 | 9.46 | 75.2 | old-style all-at-once |
| 10 | safety=1.75x (bs=1) | **88.5** | 0 | 0 | 68091 | 97.0 | 13.85 | 67.8 | best safety margin |
| 11-16 | safety sweep 1.0-2.5 | -- | -- | -- | -- | -- | -- | -- | 1.5x overcuts, 1.75+ safe |
| 17-30 | nogo margin 1-50 | -- | -- | -- | -- | -- | -- | -- | 10x peak at 89.2, >15 fails |
| 31 | batch=1 s=1.75 n=10 | **89.2** | 0 | 0 | 84074 | 96.3 | 15.37 | 64.8 | |
| 32-36 | angle ordering | -- | -- | -- | -- | -- | -- | -- | 90,270,0,180 best |
| 37-42 | angle+batch combos | **90.0** | 0 | 0 | 84220 | 96.3 | 16.01 | 66.9 | opposing pairs help |
| 43-70 | combined grid search | **90.4** | 0 | 0 | 95399 | 95.8 | 16.86 | 65.9 | s=1.75 n=10 y=1.0 |
| 71-76 | 2/6/8 angles | -- | -- | -- | -- | -- | -- | -- | 2ang=0,180 → 92.5! |
| 77-96 | 2-angle tuning | **93.5** | 0 | 0 | 110004 | 95.1 | 19.66 | 72.7 | 0,180 n=1.5 y=0.3 |
| 97-116 | fine tune peak | **93.5** | 0 | 0 | 110538 | 95.1 | 19.75 | 72.7 | s=1.75 n=1.75 y=0.3 |
| 117-126 | 3-angle combos | 91.2 | 0 | 0 | 107870 | 95.2 | 17.79 | 67.7 | MRR drops below target |
| 127 | multi-pass full cleanup | 86.9 | 0 | 0 | 65752 | 97.1 | 11.62 | 73.1 | acc+2% but MRR killed |
| 128-131 | selective cleanup (threshold) | 91.5 | 0 | 0 | 81901 | 96.4 | 16.86 | 72.7 | mv=500 best, still < 93.5 |
| 132-135 | coarse cleanup (3x-30x X step) | 93.4 | 0 | 0 | 94620 | 95.8 | 19.13 | 72.3 | step=20 best, can't beat 93.5 |
| 136 | no cleanup, pure 2-angle | **93.5** | 0 | 0 | 110004 | 95.1 | 19.66 | 72.7 | confirmed peak |

## Insight: Cleanup Approaches Don't Work at F600
Any side-angle cleanup adds scanline time that hurts MRR more than it helps accuracy.
The accuracy gain from 90°/270° is ~2% (worth 0.8 score pts), but MRR drops by
5-40% (worth 1-8 score pts). At F600, the tradeoff is always negative.

## Scoring Change (nonlinear accuracy)
At experiment 137, scoring changed to use -log10(1-accuracy)/3 for accuracy.
This heavily rewards accuracy near 100%. Also MRR target raised to 20 mm³/s,
feedrate capped at F600.

| # | Method | Score | Events | OC | UC | Acc%(raw) | MRR | Eff% | Notes |
|---|--------|-------|--------|----|----|-----------|-----|------|-------|
| 135 | 0,180 2-angle | 72.9 | 0 | 0 | 110004 | 95.1 | 19.66 | 72.8 | |
| 136 | 90,270 n=1.5 | **73.7** | 0 | 0 | 98046 | 95.6 | 19.62 | 73.1 | new best |
| 137 | 4-angle | 69.8 | 0 | 0 | 68649 | 97.0 | 13.49 | 69.5 | acc better but MRR kills it |
| 138 | segment splitting | 0.0 | 35 | 100 | -- | -- | -- | -- | FAILED: rapid collisions |
| 139 | G28 fix | -- | -- | -- | -- | -- | -- | -- | G28 homing caused 1 rapid event |

| 140 | 90,270 fixture=min | **73.9** | 0 | 0 | 99704 | 95.6 | 20.05 | 72.8 | best ever! |
| 141 | 90,270 (default) | **73.7** | 0 | 0 | 98046 | 95.6 | 19.62 | 73.1 | locked in |

## Records (all zero events, zero overcut)
- **Best score (nonlinear):** 73.9 — angles=90,270 fixture=min nogo=1.5 batch=1
- **Best accuracy:** 97.0% (raw) — 4 angles, batch=2, nogo=1.5
- **Best MRR:** 20.16 mm³/s — 90,270, nogo=5
- **Best efficiency:** 75.2% — batch=117 (old scoring)

## Phase 3: Advanced Methods (nonlinear scoring, F600)

| # | Method | Score | Events | OC | Acc%(raw) | MRR | Notes |
|---|--------|-------|--------|----|-----------|-----|-------|
| 140 | waterline (Z-level rings) | 0.0 | 0 | 4946 | 43.7 | 7.30 | FAILED: Y=0 only, no sweep |
| 141 | continuous+nogo | 61.6 | 0 | 0 | 96.1 | 6.35 | 0 events but 51km cutting |
| 142 | 90,270 fixture=min | **73.9** | 0 | 0 | 95.6 | 20.05 | still best with new scoring |

## Key Insights
- **Waterline Z-level approach needs Y sweep** — pure ring cuts at Y=0 miss the geometry
- **Continuous mode is too slow** — no heightmap skipping = cuts through all air
- **2-angle batched is optimal** at F600: minimal cutting distance, good accuracy
- **Nonlinear accuracy** changed the landscape but 2-angle still wins because MRR target is demanding
- Research papers suggest **layer slicing + accessibility analysis** for optimal coverage

| 143-145 | adaptive safety margin | 0.0 | 0 | 197+ | -- | 19.82 | -- | overcut from ref curvature, not stock slope |
| 146-153 | 4-angle max air-skip | 70.9 | 0 | 0 | 96.5 | 15.78 | 67.6 | n=5 y=1.0 best, can't hit MRR=20 |
| 154 | waterline Z-level | 0.0 | 0 | 4946 | 43.7 | 7.30 | -- | Y=0 only, fundamental design flaw |
| 155 | continuous+nogo | 61.6 | 0 | 0 | 96.1 | 6.35 | 77.4 | 51km cutting, no air-skip |

## Theoretical Analysis
- 2-angle ceiling: ~74 (limited by accuracy 95.6%)
- 4-angle ceiling: ~77 (if MRR=20 achievable, but can't get below 19km cutting)
- 4-angle actual: ~71 (MRR capped at 82%)
- **Key bottleneck**: 4 angles need 468 rotation retracts = 18.7km overhead
- **Diminishing returns**: each additional angle adds ~5km cutting, accuracy gains are marginal

## Phase 4: Corrected Scoring (stock-based accuracy, not air-inflated)

Accuracy calculation fixed: now counts only voxels part of stock OR reference.
Old 95.6% raw → new 42.5% raw. This is what the images actually show.

| # | Method | Score | Events | OC | Acc%(raw) | MRR | Notes |
|---|--------|-------|--------|----|-----------|-----|-------|
| 157 | 2-ang 90,270 (default y=0.3) | 61.1 | 0 | 0 | 42.5 | 19.62 | baseline corrected |
| 158 | 4-ang 90,270,0,180 | 57.4 | 0 | 0 | 51.7 | 13.62 | more accurate but slow |
| 159 | 4a s=1.0 y=0.1 | **58.8** | 0 | 0 | 53.3 | 14.51 | tight margin + fine Y |
| 160 | 2a s=0.75 y=0.1 | 61.5 | 0 | 0 | 44.1 | 19.47 | |
| **161** | **2a s=1.0 y=0.1** | **61.5** | 0 | 0 | 44.1 | 19.45 | **new best** |

## Key Insight: Accuracy Is The Bottleneck
- Stock-based accuracy counts material match, not air match
- 98K undercut voxels = safety margin shell (1.75×0.3=0.53mm) around reference
- Reducing margin from 1.75 to 1.0 (with y=0.1) reduces undercut by 6K
- But 92K undercut remains — the helix geometry shadows areas from 2 angles

## Records (all zero events, zero overcut)
- **Best score:** 61.5 — 2-ang 90,270, s=1.0, y=0.1
- **Best accuracy:** 53.3% raw — 4-ang, s=1.0, y=0.1
- **Best MRR:** 20.05 — 2-ang, fixture=min

## Phase 5: Corrected Scoring v2 (stock-based accuracy = 1 - errors/stock_voxels)

Accuracy now uses initial stock voxel count as denominator. Also removed _fast_simulate
entirely — single GCodePlayer simulation is the only truth.

| # | Method | Score | Acc%(raw) | MRR | Notes |
|---|--------|-------|-----------|-----|-------|
| 162 | 4a [90,180,270,360] y=0.1 s=0.7 | 84.9 | 97.2 | 13.80 | sequential ordering |
| 163 | 4a [90,270,180,360] y=0.1 s=0.7 | 85.8 | 97.2 | 14.52 | opposing pairs +1pt |
| 164 | same, single sim | 85.8 | 97.2 | 14.52 | no more dual simulation |
| **165** | **2a [90,270] y=0.1 s=0.7** | **86.3** | 95.9 | 19.48 | **BEST: MRR wins** |

## Current Best Configuration
- **Score: 86.3**
- Angles: [90, 270], Batch: 1, Y-step: 0.1mm, Safety: 0.7×res, Nogo: 1.5×res
- 0 events, 0 overcut, 100 tests pass
- Single GCodePlayer simulation

## Score Calculation
```
score = 40 * accuracy_log + 30 * material_removed + 20 * mrr + 10 * efficiency

accuracy_raw = 1 - (overcut + undercut) / initial_stock_voxels
accuracy_log = min(1.0, -log10(1 - accuracy_raw) / 1.5)  # nonlinear
material_removed = 1 - undercut / (stock_voxels - ref_voxels)
mrr = min(1.0, volume_removed_mm3_per_sec / 20.0)
efficiency = cutting_distance / total_distance
```

## Phase 6: Tool Geometry Exploration

| # | Method | Score | Acc%(raw) | MRR | Notes |
|---|--------|-------|-----------|-----|-------|
| 179 | BallNose r=1.5 fl=10 | 40.2 | 74.9 | - | too short flute |
| 180 | BallNose r=1.5 fl=24 4a s=0.7 | 62.9 | 95.4 | 40.0 | 26 rapid events |
| 181 | BallNose 4a s=0.7 retract+2 | 64.4 | 95.9 | 40.0 | 0 events! |
| 182 | BallNose radius sweep (0.5-2.5) | varies | -- | -- | r=1.5 optimal |
| **183** | **BallNose r=1.5 4a s=0.5 n=2** | **65.4** | 96.2 | 41.1 | **NEW BEST** |

| 184 | BN nogo sweep (1.0-3.0) | varies | -- | -- | n=2.0 optimal, 1.0/3.0 overcut |
| 185 | BN continuous | 58.5 | 432 | 0 | A-rotation sweep issue |
| 186 | BN 0.1mm (pending) | -- | -- | -- | 46min compute time |
| 187 | FlatEndMill r=1.5 | 64.6 | 0 | 0 | close to ball-nose |
| 188 | BN r=0.75 (small) | 0.0 | 33 | 1354 | overcuts: radius too small |
| 189 | BN 0.2mm | 0.0 | 64+ | 1388+ | overcuts at all margins |

## Key Finding: Ball-nose >> V-bit
- Ball-nose reaches concavities V-bit can't
- Much faster (8km vs 23km cutting, wider footprint)
- MRR always at 100% (capped)
- Tighter safety margin safe (0.5× vs 0.7× for V-bit)
- r=1.5mm optimal (smaller=slower, larger=events)

| 190 | Multi-tool (BN rough + VBit finish) | 0.0 | 0 | 194 | 96.3 | overcut from tool interaction |
| 191 | BN y-step sweep (0.05-0.15) | 65.4 | 0 | 0 | 96.2 | y=0.1 optimal, y=0.05 overcuts |

## Resolution Impact
- 0.3mm: 97.2% accuracy ceiling (V-bit), 96.2% (ball-nose with 4 angles)
- 0.1mm: ~98.6% accuracy (V-bit), but takes 46min and needs margin tuning
- 0.2mm: doesn't work (overcut at all margins — needs debugging)

## Phase 7: No X-Margin (tool reaches all positions)

Removing the X margin lets the tool carve the fixture end discs.
This was the single biggest improvement: +20 points for V-bit.

| # | Method | Score | Acc%(raw) | UC | Notes |
|---|--------|-------|-----------|-----|-------|
| 193 | BN 4a no margin | 78.4 | 98.7 | 18364 | +13 from removing margin |
| **194** | **VB 4a no margin y=0.1 s=0.7** | **84.7** | 99.4 | 8500 | **NEW BEST** |
| 195 | VB 4a full run | **84.6** | 99.4 | 8508 | confirmed with output |

## Key Finding: X Margin Was the #1 Problem
- End discs accounted for 68% of all undercut (37K of 54K voxels)
- V-bit now beats ball-nose (99.4% vs 98.7%) — finer tip reaches tight areas
- Score jumped from 65.4 to 84.7 in a single change

| 196 | VB 0.1mm 4a no margin s=1.0 | 0.0 | 0 | 6 | 99.5 | 6 overcut, needs s=1.5 |
| 197 | VB 0.1mm 4a s=1.5 (pending) | ~86? | -- | -- | -- | running... |
| 198 | VB 4a with A-axis time fix | **81.8** | 0 | 0 | 99.4 | honest timing adds 35min |
| 199 | Transition cuts (naive) | 0.0 | 0 | 3844 | 99.6 | overcut from zone approx |
| 199b | Transition cuts (safe) | 80.2 | 0 | 0 | 99.6 | 0 overcut but 79km cutting |
| **200** | **VB 4a definitive** | **81.8** | 0 | 0 | 99.4 | **honest A-axis time** |

## Phase 8: A-Axis Timing + Transition Cuts

A-axis rotation at 45 deg/s adds significant time:
- 393 rotations x 2s = 13.1min of dead rotation time
- Estimated machining went from 45min to 80min
- MRR dropped from 13.1 to 7.4 mm³/s

Transition cutting (continuous sweep during rotation) was attempted:
- Naive: 3844 overcut (zone approximation too loose)
- Safe (dual-zone): 0 overcut but 79km cutting (no air-skip)
- Need: stock-heightmap-aware transition cuts

| 201 | 0.1mm VB s=1.5 no margin | 81.9 | 0 | 0 | 99.5 | same as 0.3mm — rotation overhead dominates |
| 202 | transition+heightmap | 80.7 | 183 | 0 | 99.6 | nogo events, only 19 extra voxels for 20km |
| 203 | 2a batch=2 | 69.5 | 0 | 0 | 98.6 | fewer rotations but accuracy drops |

## Analysis: Why Transitions Don't Help
- 4 indexed angles already cover 360° of the reference
- Remaining 8.5K undercut is from safety margin shell + nogo limits
- These constraints apply equally at ALL angles
- Transition cuts remove 19 extra voxels for 20km cutting — 1km per voxel
- The bottleneck is A-axis overhead (13min), not angle coverage

## Phase 9: A-Axis Sweep Engine Fix + Surface-Normal Approach

| # | Method | Score | Acc | Events | Notes |
|---|--------|-------|-----|--------|-------|
| 201 | A-axis sweep (indexed) | 81.8 | 99.4 | 0 | no change — rotations at retracted Z |
| 202 | Continuous + A sweep | 62.9 | 98.2 | 363 rapid | undercut halved! (88K→40K) |
| 203 | Continuous comparison render | 62.9 | 98.2 | 363 | smooth but rough inconsistencies |
| 204 | Lathe Y=0 (surface normal) | 0.0 | 94.7 | 0 | 224 overcut — forbidden zone mismatch |

### A-Axis Sweep Fix
Engine now sweeps through intermediate A angles during rotation (~2° steps).
Proven by demo: ring groove vs 4 point stamps. This enables true continuous 4-axis.

### Surface-Normal Approach (lathe)
The tool should approach each surface point along its outward normal.
For a rotary piece, this means A = angular position of the feature.
Y=0 centerline approach works for top/bottom but not sides.
Needs: forbidden zone recomputed for the centerline approach geometry.

## True Best: run200 (score 81.8, honest A-axis timing)
- Accuracy: 99.4% raw → 85.3% log-scaled → 59.7/70
- Material: 99.4% → 14.9/15
- MRR: 37.1% (7.4/20 mm³/s) → 3.7/10
- Efficiency: 69.5% → 3.5/5
- Main loss: MRR (3.7/10) due to 13min A-axis rotation overhead

## Overall Best: run195 (score 84.7 at 0.3mm)
- Tool: BallNose r=1.5mm, flute=24mm
- Stages: s1=1.5mm, s2=3.0mm
- 4 angles [90,270,0,180], batch=1
- y_step=0.1mm, safety=0.5×res, nogo=2×res
- F600, 0.3mm resolution, 0.15mm stepover
- 0 events, 0 overcut, 100 tests passing
- Accuracy: 97.6% raw (54.4% log-scored)
- MRR: 41.1 mm³/s (100% of target)
- Cutting: 7.8km, Rapid: 5.7km, Time: 14min

## Best Configuration Found
- **Score: 93.5** (0 events, 0 overcut)
- Angles: [0, 180] (opposing pair only)
- batch_size=1, y_step=0.3, safety_margin=1.75, nogo_margin=1.5
- MRR: 19.66 (98% of target), Accuracy: 95.1%, Efficiency: 72.7%

## Key Findings
1. **batch_size=1** best (88.3 vs 86.2) — max interleaving = most air-skipping
2. **2 angles >> 4 angles** — halves cutting time, MRR hits target despite accuracy drop
3. **Opposing pairs matter** — 0,180 (or 90,270) carve complementary areas
4. **Nogo margin sweet spot** — 1.5-2.0×res for 2 angles, 10×res for 4 angles
5. **Safety margin** — 1.75×res is the safe minimum (1.5x overcuts)
6. **Y-step** — 0.3-0.5mm equally good for 2 angles, coarser doesn't help
7. **Non-cardinal angles** — always worse (FFT padding + voxel rounding)
8. **Per-angle heightmap updates** — critical for air-skipping (+2 score points)
