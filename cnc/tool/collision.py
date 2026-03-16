"""Tool collision detection against voxel grid."""

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.tool.geometry import ToolAssembly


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


def check_collision(grid: VoxelGrid, assembly: ToolAssembly,
                    position: np.ndarray) -> dict:
    """Check if the tool shaft or holder collides with material.

    Args:
        grid: The voxel grid.
        assembly: The full tool assembly.
        position: Tool tip position in world coords (3,).

    Returns:
        Dict with 'shaft_collision', 'collision_count', and 'nogo_collision_count'.
    """
    position = np.asarray(position, dtype=np.float64)
    center_idx = grid.world_to_index(position)[0]

    shaft_count = _check_footprint_collision(
        grid, assembly.shaft_footprint(grid.resolution), center_idx)
    holder_count = _check_footprint_collision(
        grid, assembly.holder_footprint(grid.resolution), center_idx)

    nogo_count = shaft_count + holder_count

    return {
        'shaft_collision': shaft_count > 0,
        'collision_count': shaft_count,
        'nogo_collision_count': nogo_count,
    }
