"""Marching cubes isosurface extraction from voxel grids."""

import numpy as np
from skimage.measure import marching_cubes as _marching_cubes

from cnc.voxel.grid import VoxelGrid


def extract_surface(grid: VoxelGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Extract a triangle mesh from the voxel grid surface.

    Returns:
        (vertices, faces, normals) or None if the grid is empty/full.
        vertices: (V, 3) float array in world coordinates.
        faces: (F, 3) int array of triangle indices.
        normals: (V, 3) float array of per-vertex normals.
    """
    if grid.count_material() == 0 or grid.count_material() == grid.count_total():
        return None

    # Pad the grid with zeros so marching cubes can find the surface at edges
    padded = np.pad(grid.data, pad_width=1, mode='constant', constant_values=0)

    try:
        verts, faces, normals, _ = _marching_cubes(
            padded.astype(np.float32),
            level=0.5,
            spacing=(grid.resolution, grid.resolution, grid.resolution),
        )
    except (ValueError, RuntimeError):
        return None

    # Adjust for padding offset and grid origin
    verts = verts - grid.resolution  # undo pad offset
    verts = verts + grid.origin      # to world coordinates

    return verts, faces, normals
