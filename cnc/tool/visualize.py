"""Tool visualization — convert footprint to renderable mesh."""

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.surface.marching_cubes import extract_surface


def footprint_to_mesh(footprint: np.ndarray, resolution: float,
                      position: np.ndarray | None = None):
    """Convert a tool footprint (voxel offsets) into a triangle mesh.

    Creates a small voxel grid containing the footprint, runs marching cubes,
    and returns vertices/faces/normals positioned at the given world location.

    This produces the EXACT shape that gets subtracted from the stock grid,
    guaranteeing the visual matches the simulation.

    Args:
        footprint: (N, 3) int array of relative voxel offsets.
        resolution: Voxel size in mm.
        position: World position to place the mesh at. If None, centered at origin.

    Returns:
        (vertices, faces, normals) or None if empty.
    """
    if len(footprint) == 0:
        return None

    # Bounding box of footprint offsets
    fp_min = footprint.min(axis=0)
    fp_max = footprint.max(axis=0)

    # Pad by 1 voxel on each side for marching cubes surface detection
    pad = 1
    grid_shape = (fp_max - fp_min) + 1 + 2 * pad
    grid_size = grid_shape * resolution

    grid = VoxelGrid(
        size_mm=tuple(grid_size.astype(float)),
        resolution=resolution,
        origin=np.zeros(3),  # we'll offset manually
    )

    # Fill footprint voxels (shifted so fp_min maps to index [pad, pad, pad])
    shifted = footprint - fp_min + pad
    grid.fill_indices(shifted)

    result = extract_surface(grid)
    if result is None:
        return None

    verts, faces, normals = result

    # Offset vertices: grid origin is at 0, voxel [pad,pad,pad] should map
    # to the world position of footprint offset fp_min.
    # grid.index_to_world maps index [pad] -> pad * res + 0 + res/2
    # We want that to correspond to fp_min * resolution (relative to tool center).
    # So shift by: fp_min * resolution - (pad * resolution + resolution/2)
    offset = fp_min * resolution - (pad * resolution + resolution / 2.0)
    verts = verts + offset

    # Translate to world position if given
    if position is not None:
        verts = verts + np.asarray(position, dtype=np.float32)

    return verts, faces, normals
