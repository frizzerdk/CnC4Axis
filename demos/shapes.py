"""Demo/test shape generators — not part of the core CNC library."""

import numpy as np
from numba import njit, prange

from cnc.voxel.grid import VoxelGrid


@njit(parallel=True, cache=True)
def _helix_distance_field_two_strands(along, c0, c1, shape,
                                      helix_radius, strand_radius_sq,
                                      pitch, n_samples, length):
    """Compute which voxels are inside either of two helix strands (offset by pi)."""
    mask = np.zeros(shape, dtype=np.bool_)
    two_pi = 2.0 * np.pi
    half_len = length / 2.0
    dt = length / n_samples

    for i in prange(shape[0]):
        for j in range(shape[1]):
            for k in range(shape[2]):
                a = along[i, j, k]
                v0 = c0[i, j, k]
                v1 = c1[i, j, k]

                t_min = max(-half_len, a - pitch)
                t_max = min(half_len, a + pitch)
                i_start = max(0, int((t_min + half_len) / dt))
                i_end = min(n_samples, int((t_max + half_len) / dt) + 1)

                found = False
                for si in range(i_start, i_end):
                    t_s = -half_len + si * dt
                    angle = two_pi * t_s / pitch
                    cos_a = np.cos(angle)
                    sin_a = np.sin(angle)
                    d_along = a - t_s

                    # Strand 0
                    d0 = v0 - helix_radius * cos_a
                    d1 = v1 - helix_radius * sin_a
                    if d_along * d_along + d0 * d0 + d1 * d1 <= strand_radius_sq:
                        found = True
                        break

                    # Strand 1 (offset by pi)
                    d0 = v0 + helix_radius * cos_a
                    d1 = v1 + helix_radius * sin_a
                    if d_along * d_along + d0 * d0 + d1 * d1 <= strand_radius_sq:
                        found = True
                        break

                mask[i, j, k] = found

    return mask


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


def fill_dna_helix(grid: VoxelGrid, helix_radius: float = 10.0,
                   strand_radius: float = 2.0, rung_radius: float = 1.5,
                   pitch: float = 20.0, rungs_per_turn: int = 10,
                   axis: int = 0):
    """Fill the grid with a DNA double helix shape."""
    coords = []
    for a in range(3):
        coords.append(
            np.arange(grid.shape[a]) * grid.resolution + grid.origin[a] + grid.resolution / 2.0
        )

    xx, yy, zz = np.meshgrid(coords[0], coords[1], coords[2], indexing='ij')
    world = np.stack([xx, yy, zz], axis=-1)

    center = grid.origin + grid.size_mm / 2.0

    cross_axes = [i for i in range(3) if i != axis]
    along = world[..., axis] - center[axis]
    c0 = world[..., cross_axes[0]] - center[cross_axes[0]]
    c1 = world[..., cross_axes[1]] - center[cross_axes[1]]

    length = grid.shape[axis] * grid.resolution
    n_samples = int(length / grid.resolution * 2)

    mask = _helix_distance_field_two_strands(
        along, c0, c1, grid.shape,
        helix_radius, strand_radius**2,
        pitch, n_samples, length,
    )

    # Rungs connecting the two strands
    n_turns = length / pitch
    n_rungs = int(n_turns * rungs_per_turn)
    for r in range(n_rungs):
        rung_t = -length / 2 + (r + 0.5) * length / n_rungs
        angle = 2 * np.pi * rung_t / pitch

        p0 = np.array([helix_radius * np.cos(angle), helix_radius * np.sin(angle)])
        p1 = np.array([helix_radius * np.cos(angle + np.pi), helix_radius * np.sin(angle + np.pi)])

        d_along = along - rung_t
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
