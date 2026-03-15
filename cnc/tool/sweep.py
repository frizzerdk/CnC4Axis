"""Tool swept volume computation along linear moves."""

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.tool.geometry import ToolProfile


def sweep_line(grid: VoxelGrid, tool: ToolProfile,
               start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Compute all voxel indices swept by a tool moving in a straight line.

    Args:
        grid: The voxel grid (for resolution and coordinate transforms).
        tool: The tool profile.
        start: Start position in world coords (3,).
        end: End position in world coords (3,).

    Returns:
        (N, 3) int array of unique voxel indices to subtract.
    """
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    footprint = tool.get_footprint(grid.resolution)

    dist = np.linalg.norm(end - start)
    if dist < 1e-10:
        # Stationary: just the footprint at this position
        center_idx = grid.world_to_index(start)[0]
        return footprint + center_idx

    # Sample positions along the line at half-voxel intervals
    step = grid.resolution / 2.0
    n_steps = max(1, int(np.ceil(dist / step)))
    t_values = np.linspace(0, 1, n_steps + 1)

    all_indices = []
    for t in t_values:
        pos = start + t * (end - start)
        center_idx = grid.world_to_index(pos)[0]
        all_indices.append(footprint + center_idx)

    combined = np.vstack(all_indices)
    # Remove duplicates
    unique = np.unique(combined, axis=0)
    return unique


def apply_sweep(grid: VoxelGrid, tool: ToolProfile,
                start: np.ndarray, end: np.ndarray):
    """Sweep a tool along a line and subtract from the grid."""
    indices = sweep_line(grid, tool, start, end)
    grid.subtract_indices(indices)
