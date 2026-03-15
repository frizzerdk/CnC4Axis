"""Stock shape generators for voxel grids.

Only shapes that represent actual CNC stock material belong here.
Test/demo shapes live in demos/ or tests/.
"""

import numpy as np

from cnc.voxel.grid import VoxelGrid


def fill_cylinder(grid: VoxelGrid, axis: int = 0, radius: float | None = None,
                  center: np.ndarray | None = None):
    """Fill the grid with a cylinder aligned to the given axis.

    This is the standard stock shape for rotary CNC — a round blank
    held between chucks along the rotary axis.

    Args:
        grid: The voxel grid to fill.
        axis: Axis the cylinder is aligned to (0=X, 1=Y, 2=Z).
        radius: Cylinder radius in mm. Defaults to half the smaller cross-section dimension.
        center: Center of the cylinder cross-section in world coords. Defaults to grid center.
    """
    cross_axes = [i for i in range(3) if i != axis]

    if radius is None:
        cross_sizes = [grid.shape[a] * grid.resolution for a in cross_axes]
        radius = min(cross_sizes) / 2.0

    if center is None:
        center_world = grid.origin + grid.size_mm / 2.0
    else:
        center_world = np.asarray(center, dtype=np.float64)

    coords = []
    for a in range(3):
        coords.append(
            np.arange(grid.shape[a]) * grid.resolution + grid.origin[a] + grid.resolution / 2.0
        )

    c0, c1 = np.meshgrid(coords[cross_axes[0]], coords[cross_axes[1]], indexing='ij')
    dist_sq = (c0 - center_world[cross_axes[0]])**2 + (c1 - center_world[cross_axes[1]])**2
    cross_mask = dist_sq <= radius**2

    slices = [None, None, None]
    slices[cross_axes[0]] = slice(None)
    slices[cross_axes[1]] = slice(None)
    slices[axis] = np.newaxis

    mask_3d = np.broadcast_to(cross_mask[tuple(slices)], grid.shape)
    grid.data[mask_3d] = 1
    grid._dirty = True
