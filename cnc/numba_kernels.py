"""Numba-accelerated kernels for performance-critical CNC operations.

All numba code for core CNC functions lives here.
Functions are JIT-compiled on first call.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def _subtract_footprint_numba(data, footprint, center, shape):
    """Apply a tool footprint at a center position, writing directly into the grid.

    Inlined bounds checking — no temporary arrays.
    """
    n = footprint.shape[0]
    sx, sy, sz = shape[0], shape[1], shape[2]
    cx, cy, cz = center[0], center[1], center[2]

    for i in range(n):
        x = footprint[i, 0] + cx
        y = footprint[i, 1] + cy
        z = footprint[i, 2] + cz
        if 0 <= x < sx and 0 <= y < sy and 0 <= z < sz:
            data[x, y, z] = 0


@njit(cache=True)
def _compute_ballnose_footprint(radius, flute_length, resolution):
    """Compute ball-nose footprint as a flat array of (ix, iy, iz) offsets."""
    r = radius
    r_vox = int(np.ceil(r / resolution))
    h_vox = int(np.ceil(flute_length / resolution))

    max_size = (2 * r_vox + 1) * (2 * r_vox + 1) * (h_vox + 2 * r_vox + 2)
    out = np.empty((max_size, 3), dtype=np.int64)
    count = 0

    for ix in range(-r_vox, r_vox + 1):
        for iy in range(-r_vox, r_vox + 1):
            xy_dist_sq = (ix * resolution) ** 2 + (iy * resolution) ** 2
            if xy_dist_sq > r * r:
                continue
            z_min = -np.sqrt(max(0.0, r * r - xy_dist_sq))
            z_min_vox = int(np.floor(z_min / resolution))
            for iz in range(z_min_vox, h_vox + 1):
                out[count, 0] = ix
                out[count, 1] = iy
                out[count, 2] = iz
                count += 1

    return out[:count].copy()


@njit(cache=True)
def _compute_flatend_footprint(radius, flute_length, resolution):
    """Compute flat end mill footprint."""
    r = radius
    r_vox = int(np.ceil(r / resolution))
    h_vox = int(np.ceil(flute_length / resolution))

    max_size = (2 * r_vox + 1) * (2 * r_vox + 1) * (h_vox + 1)
    out = np.empty((max_size, 3), dtype=np.int64)
    count = 0

    for ix in range(-r_vox, r_vox + 1):
        for iy in range(-r_vox, r_vox + 1):
            if (ix * resolution) ** 2 + (iy * resolution) ** 2 > r * r:
                continue
            for iz in range(0, h_vox + 1):
                out[count, 0] = ix
                out[count, 1] = iy
                out[count, 2] = iz
                count += 1

    return out[:count].copy()
