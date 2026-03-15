"""Primitive shape generators for voxel grids."""

import numpy as np

from cnc.voxel.grid import VoxelGrid


def fill_cylinder(grid: VoxelGrid, axis: int = 1, radius: float | None = None,
                  center: np.ndarray | None = None):
    """Fill the grid with a cylinder aligned to the given axis.

    Args:
        grid: The voxel grid to fill.
        axis: Axis the cylinder is aligned to (0=X, 1=Y, 2=Z).
        radius: Cylinder radius in mm. Defaults to half the smaller cross-section dimension.
        center: Center of the cylinder cross-section in world coords. Defaults to grid center.
    """
    # Determine cross-section axes
    cross_axes = [i for i in range(3) if i != axis]

    if radius is None:
        cross_sizes = [grid.shape[a] * grid.resolution for a in cross_axes]
        radius = min(cross_sizes) / 2.0

    if center is None:
        center_world = grid.origin + grid.size_mm / 2.0
    else:
        center_world = np.asarray(center, dtype=np.float64)

    # Build coordinate arrays for the cross-section
    coords = []
    for a in range(3):
        coords.append(
            np.arange(grid.shape[a]) * grid.resolution + grid.origin[a] + grid.resolution / 2.0
        )

    # Create meshgrid for cross-section axes only
    c0, c1 = np.meshgrid(coords[cross_axes[0]], coords[cross_axes[1]], indexing='ij')
    dist_sq = (c0 - center_world[cross_axes[0]])**2 + (c1 - center_world[cross_axes[1]])**2
    cross_mask = dist_sq <= radius**2

    # Broadcast along the cylinder axis
    slices = [None, None, None]
    slices[cross_axes[0]] = slice(None)
    slices[cross_axes[1]] = slice(None)
    slices[axis] = np.newaxis

    mask_3d = np.broadcast_to(cross_mask[tuple(slices)], grid.shape)
    grid.data[mask_3d] = 1
    grid._dirty = True


def fill_box(grid: VoxelGrid, min_corner: np.ndarray | None = None,
             max_corner: np.ndarray | None = None):
    """Fill a rectangular region of the grid."""
    if min_corner is None:
        min_corner = grid.origin
    if max_corner is None:
        max_corner = grid.origin + grid.size_mm

    min_idx = grid.world_to_index(np.array(min_corner))[0]
    max_idx = grid.world_to_index(np.array(max_corner))[0]

    min_idx = np.clip(min_idx, 0, np.array(grid.shape) - 1)
    max_idx = np.clip(max_idx, 0, np.array(grid.shape) - 1)

    grid.data[min_idx[0]:max_idx[0]+1, min_idx[1]:max_idx[1]+1, min_idx[2]:max_idx[2]+1] = 1
    grid._dirty = True


def fill_sphere(grid: VoxelGrid, center: np.ndarray, radius: float):
    """Fill a sphere in the grid."""
    center = np.asarray(center, dtype=np.float64)

    coords = []
    for a in range(3):
        coords.append(
            np.arange(grid.shape[a]) * grid.resolution + grid.origin[a] + grid.resolution / 2.0
        )

    xx, yy, zz = np.meshgrid(coords[0], coords[1], coords[2], indexing='ij')
    dist_sq = (xx - center[0])**2 + (yy - center[1])**2 + (zz - center[2])**2
    mask = dist_sq <= radius**2

    grid.data[mask] = 1
    grid._dirty = True


def fill_dna_helix(grid: VoxelGrid, helix_radius: float = 10.0,
                   strand_radius: float = 2.0, rung_radius: float = 1.5,
                   pitch: float = 20.0, rungs_per_turn: int = 10,
                   axis: int = 1):
    """Fill the grid with a DNA double helix shape.

    Args:
        grid: The voxel grid to fill.
        helix_radius: Radius of the helix path in mm.
        strand_radius: Tube radius of each strand in mm.
        rung_radius: Tube radius of connecting rungs in mm.
        pitch: Distance per full helix turn in mm.
        rungs_per_turn: Number of connecting rungs per full turn.
        axis: Axis the helix runs along (0=X, 1=Y, 2=Z).
    """
    # Build world coordinate arrays
    coords = []
    for a in range(3):
        coords.append(
            np.arange(grid.shape[a]) * grid.resolution + grid.origin[a] + grid.resolution / 2.0
        )

    xx, yy, zz = np.meshgrid(coords[0], coords[1], coords[2], indexing='ij')
    world = np.stack([xx, yy, zz], axis=-1)  # (nx, ny, nz, 3)

    center = grid.origin + grid.size_mm / 2.0

    # Map to helix-local coordinates: along_axis, and two cross axes
    cross_axes = [i for i in range(3) if i != axis]
    along = world[..., axis] - center[axis]
    c0 = world[..., cross_axes[0]] - center[cross_axes[0]]
    c1 = world[..., cross_axes[1]] - center[cross_axes[1]]

    # Height along the helix axis
    length = grid.shape[axis] * grid.resolution

    # Sample points along each strand for distance computation
    n_samples = int(length / grid.resolution * 2)
    t = np.linspace(-length / 2, length / 2, n_samples)

    mask = np.zeros(grid.shape, dtype=bool)

    # Two strands offset by pi
    for k in range(2):
        phase = k * np.pi
        strand_c0 = helix_radius * np.cos(2 * np.pi * t / pitch + phase)
        strand_c1 = helix_radius * np.sin(2 * np.pi * t / pitch + phase)

        # For each sample point, compute distance to all voxels
        # This is O(n_voxels * n_samples), so we chunk it
        chunk_size = max(1, n_samples // 20)
        for i in range(0, n_samples, chunk_size):
            end = min(i + chunk_size, n_samples)
            for j in range(i, end):
                d_along = along - t[j]
                d_c0 = c0 - strand_c0[j]
                d_c1 = c1 - strand_c1[j]
                dist_sq = d_along**2 + d_c0**2 + d_c1**2
                mask |= dist_sq <= strand_radius**2

    # Rungs connecting the two strands
    n_turns = length / pitch
    n_rungs = int(n_turns * rungs_per_turn)
    for r in range(n_rungs):
        rung_t = -length / 2 + (r + 0.5) * length / n_rungs
        angle = 2 * np.pi * rung_t / pitch

        # Endpoints on each strand
        p0 = np.array([
            helix_radius * np.cos(angle),
            helix_radius * np.sin(angle),
        ])
        p1 = np.array([
            helix_radius * np.cos(angle + np.pi),
            helix_radius * np.sin(angle + np.pi),
        ])

        # Distance from each voxel to the line segment between p0 and p1
        # The rung is at fixed position along the helix axis
        d_along = along - rung_t
        # Project onto line segment in cross-section plane
        seg = p1 - p0
        seg_len_sq = np.dot(seg, seg)
        param = ((c0 - p0[0]) * seg[0] + (c1 - p0[1]) * seg[1]) / seg_len_sq
        param = np.clip(param, 0, 1)
        closest_c0 = p0[0] + param * seg[0]
        closest_c1 = p0[1] + param * seg[1]
        dist_sq = d_along**2 + (c0 - closest_c0)**2 + (c1 - closest_c1)**2
        mask |= dist_sq <= rung_radius**2

    grid.data[mask] = 1
    grid._dirty = True
