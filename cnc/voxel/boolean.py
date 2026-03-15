"""Boolean operations on voxel grids."""

import numpy as np

from cnc.voxel.grid import VoxelGrid


def subtract_sphere(grid: VoxelGrid, center: np.ndarray, radius: float):
    """Subtract a sphere from the grid (set voxels inside sphere to air)."""
    center = np.asarray(center, dtype=np.float64)

    # Only check voxels in the bounding box of the sphere
    min_corner = center - radius
    max_corner = center + radius
    min_idx = grid.world_to_index(min_corner)[0]
    max_idx = grid.world_to_index(max_corner)[0]

    min_idx = np.maximum(min_idx, 0)
    max_idx = np.minimum(max_idx, np.array(grid.shape) - 1)

    # Build local coordinate arrays
    ix = np.arange(min_idx[0], max_idx[0] + 1)
    iy = np.arange(min_idx[1], max_idx[1] + 1)
    iz = np.arange(min_idx[2], max_idx[2] + 1)

    if len(ix) == 0 or len(iy) == 0 or len(iz) == 0:
        return

    # World positions of these voxels
    wx = ix * grid.resolution + grid.origin[0] + grid.resolution / 2.0
    wy = iy * grid.resolution + grid.origin[1] + grid.resolution / 2.0
    wz = iz * grid.resolution + grid.origin[2] + grid.resolution / 2.0

    gx, gy, gz = np.meshgrid(wx, wy, wz, indexing='ij')
    dist_sq = (gx - center[0])**2 + (gy - center[1])**2 + (gz - center[2])**2
    mask = dist_sq <= radius**2

    sub = grid.data[min_idx[0]:max_idx[0]+1, min_idx[1]:max_idx[1]+1, min_idx[2]:max_idx[2]+1]
    sub[mask] = 0
    grid._dirty = True


def subtract_tool_footprint(grid: VoxelGrid, center_world: np.ndarray,
                            footprint_offsets: np.ndarray):
    """Subtract a precomputed tool footprint at a world position.

    Args:
        grid: The voxel grid.
        center_world: Tool center in world coordinates (3,).
        footprint_offsets: Relative voxel offsets (N, 3) int array.
    """
    center_idx = grid.world_to_index(center_world)[0]
    absolute_indices = footprint_offsets + center_idx
    grid.subtract_indices(absolute_indices)
