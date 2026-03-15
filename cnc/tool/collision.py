"""Tool collision detection against voxel grid."""

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.tool.geometry import ToolAssembly


def check_collision(grid: VoxelGrid, assembly: ToolAssembly,
                    position: np.ndarray) -> dict:
    """Check if the tool shaft or holder collides with material.

    Args:
        grid: The voxel grid.
        assembly: The full tool assembly.
        position: Tool tip position in world coords (3,).

    Returns:
        Dict with 'shaft_collision' (bool) and 'collision_count' (int).
    """
    position = np.asarray(position, dtype=np.float64)
    center_idx = grid.world_to_index(position)[0]

    shaft_offsets = assembly.shaft_footprint(grid.resolution)
    shaft_indices = shaft_offsets + center_idx

    # Filter in-bounds
    mask = grid.in_bounds(shaft_indices)
    valid = shaft_indices[mask]

    if len(valid) == 0:
        return {'shaft_collision': False, 'collision_count': 0}

    hits = grid.data[valid[:, 0], valid[:, 1], valid[:, 2]]
    collision_count = int(np.count_nonzero(hits))

    return {
        'shaft_collision': collision_count > 0,
        'collision_count': collision_count,
    }
