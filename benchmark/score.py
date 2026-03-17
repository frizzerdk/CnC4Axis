"""Scoring function — compare a carved grid against a reference shape."""

import numpy as np

from cnc.gcode.types import GCodeProgram
from cnc.voxel.grid import VoxelGrid


def _working_region_mask(reference: VoxelGrid) -> np.ndarray:
    """Compute a mask of the working region — X slices that contain reference material.

    Only voxels within the reference's active X range are scored.
    Material outside this range (chuck stubs, uncarved ends) is ignored
    for undercut purposes, but overcut outside is still penalized.
    """
    from cnc.machine.config import SNAPMAKER_ARTISAN
    ax = SNAPMAKER_ARTISAN.axes.rotary
    r = reference.data

    # Find which X slices have any reference material
    has_material = np.any(r, axis=tuple(i for i in range(3) if i != ax))
    # Build 3D mask: True for all voxels in X slices that have reference material
    mask = np.zeros_like(r, dtype=bool)
    slicing = [slice(None)] * 3
    for ix in range(r.shape[ax]):
        if has_material[ix]:
            slicing[ax] = ix
            mask[tuple(slicing)] = True
    return mask


def score_result(carved: VoxelGrid, reference: VoxelGrid,
                 overcut_weight: float = 100.0) -> dict:
    """Score how well a carved result matches a reference shape.

    Only scores within the working region (X slices where reference has material).
    Undercut outside this region is not penalized — it's just uncarved stock.
    Overcut anywhere is always penalized.

    Voxel categories:
        correct:  carved matches reference (both air or both material)
        undercut: carved=1, ref=0 — material left that should be removed (light)
        overcut:  carved=0, ref=1 — material removed that should remain (HEAVY)

    Args:
        carved: The simulation result grid.
        reference: The target shape grid (same dimensions).
        overcut_weight: Penalty multiplier for over-cut voxels.

    Returns:
        Dict with counts, volumes, penalty, and accuracy.
    """
    assert carved.shape == reference.shape, (
        f"Grid shapes must match: carved {carved.shape} != reference {reference.shape}")

    c = carved.data
    r = reference.data
    work = _working_region_mask(reference)

    # Overcut: always counted everywhere (removing reference material is always bad)
    overcut_mask = (c == 0) & (r == 1)
    overcut_count = int(np.count_nonzero(overcut_mask))

    # Undercut: only counted within the working region
    undercut_mask = (c == 1) & (r == 0) & work
    undercut_count = int(np.count_nonzero(undercut_mask))

    # Correct: matches within working region
    correct_in_work = int(np.count_nonzero((c == r) & work))
    total_in_work = int(np.count_nonzero(work))

    voxel_vol = carved.resolution ** 3
    ref_material = int(np.count_nonzero(r))

    return {
        'overcut_count': overcut_count,
        'undercut_count': undercut_count,
        'correct_count': correct_in_work,
        'total_voxels': total_in_work,
        'overcut_volume_mm3': overcut_count * voxel_vol,
        'undercut_volume_mm3': undercut_count * voxel_vol,
        'penalty': undercut_count + overcut_count * overcut_weight,
        'accuracy': correct_in_work / total_in_work if total_in_work > 0 else 0.0,
        'overcut_fraction': overcut_count / ref_material if ref_material > 0 else 0.0,
        'undercut_fraction': undercut_count / ref_material if ref_material > 0 else 0.0,
        'reference_material': ref_material,
        'carved_material': int(np.count_nonzero(c & work)),
    }


def check_x_progression(program: GCodeProgram, tolerance_mm: float = 5.0) -> bool:
    """Check that the cutting toolpath processes X slices in monotonic order.

    Only considers cutting moves (G1). Resets the progression tracker at
    angle changes (allows angle-first ordering where X restarts for each
    angle). Allows small backward jumps within tolerance.

    Returns True if X progression is ordered, False otherwise.
    """
    cutting_moves = [m for m in program.moves if not m.is_rapid]
    if len(cutting_moves) < 2:
        return True

    max_x = cutting_moves[0].target[0]
    prev_angle = cutting_moves[0].a_angle

    for move in cutting_moves[1:]:
        # Reset on angle change
        if move.a_angle is not None and prev_angle is not None:
            if abs(move.a_angle - prev_angle) > 0.1:
                max_x = move.target[0]
                prev_angle = move.a_angle
                continue

        x = move.target[0]
        if x > max_x:
            max_x = x
        elif max_x - x > tolerance_mm:
            return False
        prev_angle = move.a_angle

    return True


def compute_combined_score(score: dict, program: GCodeProgram,
                           nogo_collisions: int,
                           weights: dict | None = None) -> dict:
    """Compute a combined weighted score from all metrics.

    Hard pass/fail (any fail = score 0):
        collision_free — nogo geometry never touched material
        overcut_free — zero overcut
        x_ordered — X slices processed in order

    Scored metrics (weighted sum, higher = better):
        accuracy (0-1) — fraction of voxels matching reference (weight: 50)
        efficiency (0-1) — cutting_distance / total_distance (weight: 10)
        speed (0-1) — reference_time / actual_time clamped to 1.0 (weight: 10)
        material_removed (0-1) — fraction of removable material removed (weight: 30)

    Returns dict with pass/fail flags, individual metrics, and combined score.
    """
    if weights is None:
        weights = {
            'accuracy': 50,
            'efficiency': 10,
            'speed': 10,
            'material_removed': 30,
        }

    # Pass/fail checks
    collision_free = nogo_collisions == 0
    overcut_free = score['overcut_count'] == 0
    x_ordered = check_x_progression(program)

    # Individual metrics
    accuracy = score['accuracy']

    cutting_dist = program.cutting_distance
    total_dist = cutting_dist + program.rapid_distance
    efficiency = cutting_dist / total_dist if total_dist > 0 else 0.0

    actual_time = program.duration_seconds()
    # Reference time: just the cutting time (ideal = no rapids needed)
    ref_time = program.cutting_time_seconds
    speed = min(1.0, ref_time / actual_time) if actual_time > 0 else 1.0

    # Material removed fraction: how much removable material was actually removed
    # removable = stock voxels that are air in reference (within working region)
    # removed = removable - undercut
    ref_material = score['reference_material']
    total_in_work = score['total_voxels']
    removable = total_in_work - ref_material if total_in_work > ref_material else 0
    if removable > 0:
        material_removed = 1.0 - (score['undercut_count'] / removable)
        material_removed = max(0.0, material_removed)
    else:
        material_removed = 1.0

    metrics = {
        'accuracy': accuracy,
        'efficiency': efficiency,
        'speed': speed,
        'material_removed': material_removed,
    }

    # Combined score (collision_free tracked but not a hard gate — for now)
    all_pass = overcut_free and x_ordered
    if all_pass:
        total_weight = sum(weights.values())
        combined = sum(weights[k] * metrics[k] for k in weights) / total_weight * 100
    else:
        combined = 0.0

    return {
        'collision_free': collision_free,
        'overcut_free': overcut_free,
        'x_ordered': x_ordered,
        'all_pass': all_pass,
        'nogo_collisions': nogo_collisions,
        **metrics,
        'combined_score': combined,
        'weights': weights,
    }


def print_score(score: dict, label: str = "",
                combined: dict | None = None, program: GCodeProgram | None = None):
    """Print a formatted score report."""
    if label:
        print(f"\n  --- {label} ---")

    if combined:
        print(f"  PASS/FAIL:")
        _pf = lambda v: "PASS" if v else "FAIL"
        print(f"    Collision-free:  {_pf(combined['collision_free'])}")
        print(f"    Zero overcut:    {_pf(combined['overcut_free'])}")
        print(f"    X-ordered:       {_pf(combined['x_ordered'])}")
        print()

    print(f"  Carving:")
    print(f"    Overcut:   {score['overcut_count']:,} voxels "
          f"({score['overcut_volume_mm3']:.1f} mm3)")
    print(f"    Undercut:  {score['undercut_count']:,} voxels "
          f"({score['undercut_volume_mm3']:.1f} mm3)")
    print(f"    Accuracy:  {score['accuracy']*100:.1f}%")

    if program:
        print()
        print(f"  Motion:")
        print(f"    Cutting distance:  {program.cutting_distance:,.1f} mm")
        print(f"    Rapid distance:    {program.rapid_distance:,.1f} mm")
        if combined:
            print(f"    Efficiency:        {combined['efficiency']*100:.1f}%")
        total_secs = program.duration_seconds()
        mins, secs = divmod(int(total_secs), 60)
        print(f"    Estimated time:    {mins}m {secs:02d}s")

    if combined:
        print()
        print(f"  Combined score:  {combined['combined_score']:.1f} / 100")
