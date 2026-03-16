"""Scoring function — compare a carved grid against a reference shape."""

import numpy as np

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


def print_score(score: dict, label: str = ""):
    """Print a formatted score report."""
    if label:
        print(f"\n  --- {label} ---")
    print(f"  Overcut:   {score['overcut_count']:,} voxels "
          f"({score['overcut_volume_mm3']:.1f} mm3)")
    print(f"  Undercut:  {score['undercut_count']:,} voxels "
          f"({score['undercut_volume_mm3']:.1f} mm3)")
    print(f"  Accuracy:  {score['accuracy']*100:.1f}%")
    print(f"  Penalty:   {score['penalty']:,.0f}")
    print(f"  Ref material:    {score['reference_material']:,} voxels")
    print(f"  Carved material: {score['carved_material']:,} voxels")
