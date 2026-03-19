"""Scoring function — compare a carved grid against a reference shape."""

import numpy as np

from cnc.gcode.types import GCodeProgram
from cnc.voxel.grid import VoxelGrid


def _working_region_mask(reference: VoxelGrid, tool_radius: float = 2.0) -> np.ndarray:
    """Compute a mask of the working region — X slices that contain reference material.

    All X slices with reference material are included since the tool
    can reach all positions (no X margin restriction).
    """
    from cnc.machine.config import SNAPMAKER_ARTISAN
    ax = SNAPMAKER_ARTISAN.axes.rotary
    r = reference.data

    has_material = np.any(r, axis=tuple(i for i in range(3) if i != ax))
    mask = np.zeros_like(r, dtype=bool)
    slicing = [slice(None)] * 3
    for ix in range(r.shape[ax]):
        if has_material[ix]:
            slicing[ax] = ix
            mask[tuple(slicing)] = True
    return mask


def score_result(carved: VoxelGrid, reference: VoxelGrid,
                 overcut_weight: float = 100.0,
                 tool_radius: float = 2.0) -> dict:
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
    work = _working_region_mask(reference, tool_radius=tool_radius)

    # Overcut: always counted everywhere (removing reference material is always bad)
    overcut_mask = (c == 0) & (r == 1)
    overcut_count = int(np.count_nonzero(overcut_mask))

    # Undercut: only counted within the working region
    undercut_mask = (c == 1) & (r == 0) & work
    undercut_count = int(np.count_nonzero(undercut_mask))

    # Correct: matches within working region
    correct_in_work = int(np.count_nonzero((c == r) & work))
    total_in_work = int(np.count_nonzero(work))

    carved_material = int(np.count_nonzero(c))
    ref_material = int(np.count_nonzero(r))

    voxel_vol = carved.resolution ** 3

    return {
        'overcut_count': overcut_count,
        'undercut_count': undercut_count,
        'correct_count': correct_in_work,
        'total_voxels': total_in_work,
        'carved_material': carved_material,
        'overcut_volume_mm3': overcut_count * voxel_vol,
        'undercut_volume_mm3': undercut_count * voxel_vol,
        'penalty': undercut_count + overcut_count * overcut_weight,
        # accuracy: computed in compute_combined_score using stock_voxels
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
                           weights: dict | None = None,
                           stock_voxels: int = 0,
                           voxel_volume: float = 1.0,
                           target_mrr: float | None = None) -> dict:
    """Compute a combined weighted score from all metrics.

    Hard pass/fail (any fail = score 0):
        overcut_free — zero overcut
        x_ordered — X slices processed in order

    Scored metrics (weighted sum, higher = better):
        accuracy (0-1) — fraction of voxels matching reference (weight: 40)
        material_removed (0-1) — fraction of removable material removed (weight: 30)
        mrr (0-1) — material removal rate vs target (weight: 20)
        efficiency (0-1) — cutting_distance / total_distance (weight: 10)

    MRR (material removal rate):
        volume_removed_mm3 / total_time_seconds, normalized to [0, 1] by
        dividing by target_mrr. Clamped to 1.0 — no extra credit for
        exceeding the target (too aggressive = hard on the tool).

        Default target_mrr: computed from removable volume assuming a
        reasonable 2-hour machining time for this stock size.

    Returns dict with pass/fail flags, individual metrics, and combined score.
    """
    if weights is None:
        weights = {
            'accuracy': 70,
            'material_removed': 15,
            'mrr': 10,
            'efficiency': 5,
        }

    # Pass/fail checks
    collision_free = nogo_collisions == 0
    overcut_free = score['overcut_count'] == 0
    x_ordered = check_x_progression(program)

    # --- Individual metrics ---

    # Stock-based accuracy: fraction of initial stock voxels correctly handled.
    # errors = overcut + undercut; accuracy = 1 - errors / stock_voxels
    # This avoids inflation from air voxels while not being overly harsh.
    errors = score['overcut_count'] + score['undercut_count']
    if stock_voxels > 0:
        accuracy = max(0.0, 1.0 - errors / stock_voxels)
    else:
        accuracy = score['accuracy']  # fallback to grid-based

    cutting_dist = program.cutting_distance
    total_dist = cutting_dist + program.rapid_distance
    efficiency = cutting_dist / total_dist if total_dist > 0 else 0.0

    # Material removed fraction — based on actual stock, not grid air.
    # removable = stock voxels that are NOT reference material
    ref_material = score['reference_material']
    if stock_voxels > 0:
        removable = max(0, stock_voxels - ref_material)
    else:
        # Fallback: use total_in_work (inflated by air, but better than nothing)
        removable = max(0, score['total_voxels'] - ref_material)
    if removable > 0:
        material_removed = 1.0 - (score['undercut_count'] / removable)
        material_removed = max(0.0, material_removed)
    else:
        material_removed = 1.0

    # MRR: material removal rate (mm³/s)
    # Volume removed = initial stock - remaining carved material.
    # stock_voxels should be the initial stock count (before carving).
    carved_voxels = score.get('carved_material', 0)
    actual_removed_voxels = max(0, stock_voxels - carved_voxels)
    actual_removed_vol = actual_removed_voxels * voxel_volume
    actual_time = program.duration_seconds()
    mrr_raw = actual_removed_vol / actual_time if actual_time > 0 else 0.0

    # Target MRR: 20 mm³/s — aggressive but achievable for Snapmaker Artisan
    # with proper toolpath optimization. Higher target pushes for faster cuts.
    if target_mrr is None:
        target_mrr = 20.0

    mrr_score = min(1.0, mrr_raw / target_mrr) if target_mrr > 0 else 0.0

    # Nonlinear accuracy: -log10(1 - accuracy) / 2.6, normalized to [0, 1].
    # Heavily rewards accuracy near 100%:
    #   99.9% → 1.0 (full points)
    #   99%   → 0.77
    #   97%   → 0.59
    #   95%   → 0.50 (half points = threshold for acceptable quality)
    #   90%   → 0.38
    import math
    error_rate = max(1e-4, 1.0 - accuracy)  # clamp to avoid log(0)
    accuracy_score = min(1.0, -math.log10(error_rate) / 2.6)

    metrics = {
        'accuracy': accuracy_score,
        'efficiency': efficiency,
        'mrr': mrr_score,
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
        'accuracy_raw': accuracy,
        'mrr_raw': mrr_raw,
        'target_mrr': target_mrr,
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

    if combined:
        print()
        w = combined.get('weights', {})
        print(f"  Score breakdown (weights: acc={w.get('accuracy',70)}, mat={w.get('material_removed',15)}, mrr={w.get('mrr',10)}, eff={w.get('efficiency',5)}):")
        acc_s = combined.get('accuracy', 0)
        mat_s = combined.get('material_removed', 0)
        mrr_s = combined.get('mrr', 0)
        eff_s = combined.get('efficiency', 0)
        wa = w.get('accuracy', 70)
        wm = w.get('material_removed', 15)
        wr = w.get('mrr', 10)
        we = w.get('efficiency', 5)
        tw = wa + wm + wr + we
        print(f"    Accuracy:   {acc_s*100:5.1f}% -> {wa*acc_s:5.1f}/{wa}  "
              f"(raw {combined.get('accuracy_raw', 0)*100:.1f}%, "
              f"log-scaled)")
        print(f"    Material:   {mat_s*100:5.1f}% -> {wm*mat_s:5.1f}/{wm}  "
              f"(undercut {score['undercut_count']:,} voxels)")
        print(f"    MRR:        {mrr_s*100:5.1f}% -> {wr*mrr_s:5.1f}/{wr}  "
              f"({combined.get('mrr_raw', 0):.1f} / "
              f"{combined.get('target_mrr', 0):.0f} mm3/s)")
        print(f"    Efficiency: {eff_s*100:5.1f}% -> {we*eff_s:5.1f}/{we}")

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
        if 'mrr_raw' in combined:
            print(f"    MRR:               {combined['mrr_raw']:.2f} mm3/s "
                  f"(target: {combined['target_mrr']:.2f}, score: {combined['mrr']*100:.0f}%)")
        print()
        print(f"  Combined score:  {combined['combined_score']:.1f} / 100")
