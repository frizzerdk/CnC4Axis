"""Tool collision detection against voxel grid."""

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.tool.geometry import Tool


def _check_footprint_collision(grid: VoxelGrid, offsets: np.ndarray,
                               center_idx: np.ndarray) -> int:
    """Count how many voxels in a footprint overlap with material."""
    if len(offsets) == 0:
        return 0
    indices = offsets + center_idx
    mask = grid.in_bounds(indices)
    valid = indices[mask]
    if len(valid) == 0:
        return 0
    hits = grid.data[valid[:, 0], valid[:, 1], valid[:, 2]]
    return int(np.count_nonzero(hits))


def check_collision_footprint(grid: VoxelGrid, footprint: np.ndarray,
                              position: np.ndarray) -> dict:
    """Check if a pre-rotated footprint collides with material.

    Args:
        grid: The voxel grid.
        footprint: (N, 3) int array of relative voxel offsets (already rotated).
        position: Tool tip position in world coords (3,).

    Returns:
        Dict with 'collision' (bool) and 'collision_count' (int).
    """
    position = np.asarray(position, dtype=np.float64)
    center_idx = grid.world_to_index(position)[0]
    count = _check_footprint_collision(grid, footprint, center_idx)
    return {
        'collision': count > 0,
        'collision_count': count,
    }


def check_spindle_clearance(machine_z: float, clearance_z: float,
                             stock_radius: float) -> bool:
    """Check if the spindle plane clears the stock surface.

    The spindle plane is at machine_z + clearance_z above the work surface.
    The stock surface at the tool's Y position is at most stock_radius.
    Returns True if collision (plane below stock surface).
    """
    return (machine_z + clearance_z) < stock_radius


def check_collision(grid: VoxelGrid, tool: Tool,
                    position: np.ndarray) -> dict:
    """Check if the tool stage1 or stage2 collides with material.

    Args:
        grid: The voxel grid.
        tool: The full tool (with stages).
        position: Tool tip position in world coords (3,).

    Returns:
        Dict with 'stage1_collision', 'collision_count', and 'nogo_collision_count'.
    """
    position = np.asarray(position, dtype=np.float64)
    center_idx = grid.world_to_index(position)[0]

    stage1_count = _check_footprint_collision(
        grid, tool.stage1_footprint(grid.resolution), center_idx)
    stage2_count = _check_footprint_collision(
        grid, tool.stage2_footprint(grid.resolution), center_idx)

    nogo_count = stage1_count + stage2_count

    return {
        'stage1_collision': stage1_count > 0,
        'shaft_collision': stage1_count > 0,  # legacy alias
        'collision_count': stage1_count,
        'nogo_collision_count': nogo_count,
    }
