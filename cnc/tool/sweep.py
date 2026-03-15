"""Tool swept volume computation along linear moves."""

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.tool.geometry import ToolProfile


def sweep_line(grid: VoxelGrid, footprint: np.ndarray,
               start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Compute all voxel indices swept by a tool moving in a straight line.

    Reference implementation — builds full index array with deduplication.
    Correct but slow at fine resolutions. Use apply_sweep() for performance.

    Args:
        grid: The voxel grid.
        footprint: (N, 3) int array of relative voxel offsets.
        start: Start position in world coords.
        end: End position in world coords.

    Returns:
        (N, 3) int array of unique voxel indices to subtract.
    """
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)

    dist = np.linalg.norm(end - start)
    if dist < 1e-10:
        center_idx = grid.world_to_index(start)[0]
        return footprint + center_idx

    step = grid.resolution / 2.0
    n_steps = max(1, int(np.ceil(dist / step)))
    t_values = np.linspace(0, 1, n_steps + 1)

    all_indices = []
    for t in t_values:
        pos = start + t * (end - start)
        center_idx = grid.world_to_index(pos)[0]
        all_indices.append(footprint + center_idx)

    combined = np.vstack(all_indices)
    unique = np.unique(combined, axis=0)
    return unique


def apply_sweep(grid: VoxelGrid, footprint: np.ndarray,
                start: np.ndarray, end: np.ndarray):
    """Sweep a tool footprint along a line and subtract from the grid.

    Fast path: writes directly into the grid at each sampled position,
    avoiding the massive vstack + unique bottleneck.
    Setting a voxel to 0 is idempotent, so overlapping writes are fine.

    Args:
        grid: The voxel grid.
        footprint: (N, 3) int array of relative voxel offsets (already
                   rotated for the current A-angle if needed).
        start: Start position in workpiece world coords.
        end: End position in workpiece world coords.
    """
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)

    dist = np.linalg.norm(end - start)
    if dist < 1e-10:
        center_idx = grid.world_to_index(start)[0]
        _subtract_footprint_direct(grid, footprint, center_idx)
        return

    step = grid.resolution / 2.0
    n_steps = max(1, int(np.ceil(dist / step)))

    # Precompute all center indices at once
    t_values = np.linspace(0, 1, n_steps + 1)
    positions = start[np.newaxis, :] + t_values[:, np.newaxis] * (end - start)[np.newaxis, :]
    center_indices = grid.world_to_index(positions)

    # Deduplicate consecutive identical centers
    mask = np.ones(len(center_indices), dtype=bool)
    mask[1:] = np.any(center_indices[1:] != center_indices[:-1], axis=1)
    unique_centers = center_indices[mask]

    for center in unique_centers:
        _subtract_footprint_direct(grid, footprint, center)

    grid._dirty = True


def _subtract_footprint_direct(grid: VoxelGrid, footprint: np.ndarray,
                                center_idx: np.ndarray):
    """Subtract a footprint at a center position directly into the grid."""
    from cnc.numba_kernels import _subtract_footprint_numba
    _subtract_footprint_numba(
        grid.data, footprint,
        np.asarray(center_idx, dtype=np.int64),
        np.array(grid.shape, dtype=np.int64),
    )
