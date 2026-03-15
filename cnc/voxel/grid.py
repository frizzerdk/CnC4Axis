"""Voxel grid data structure for material representation."""

import numpy as np


class VoxelGrid:
    """3D voxel grid representing material (1) and air (0).

    Uses a numpy uint8 array for simplicity. At 0.1mm resolution,
    a 30x30x70mm miniature is ~63MB — fits comfortably in RAM.
    """

    def __init__(self, size_mm: tuple[float, float, float], resolution: float,
                 origin: np.ndarray | None = None):
        """Create an empty voxel grid.

        Args:
            size_mm: Physical size (x, y, z) in millimeters.
            resolution: Size of each voxel in mm.
            origin: World position of voxel [0,0,0]. Defaults to centered on all axes
                    (workpiece centered at world origin, aligned with rotary axis).
        """
        self.resolution = resolution
        # Ensure odd voxel counts so that a voxel center aligns with each axis.
        # This guarantees symmetric voxelization of shapes centered at the origin.
        self.shape = tuple(
            n if n % 2 == 1 else n + 1
            for n in (int(np.ceil(s / resolution)) for s in size_mm)
        )
        self.data = np.zeros(self.shape, dtype=np.uint8)
        self._dirty = True

        if origin is not None:
            self.origin = np.asarray(origin, dtype=np.float64)
        else:
            # Center so that the middle voxel's center is at (0,0,0).
            actual_size = np.array(self.shape) * resolution
            self.origin = np.array([
                -actual_size[0] / 2.0,
                -actual_size[1] / 2.0,
                -actual_size[2] / 2.0,
            ], dtype=np.float64)

    @property
    def dirty(self) -> bool:
        return self._dirty

    def clear_dirty(self):
        self._dirty = False

    @property
    def size_mm(self) -> np.ndarray:
        return np.array(self.shape, dtype=np.float64) * self.resolution

    def world_to_index(self, points: np.ndarray) -> np.ndarray:
        """Convert world coordinates (N,3) to voxel indices (N,3) int."""
        points = np.asarray(points, dtype=np.float64)
        if points.ndim == 1:
            points = points[np.newaxis, :]
        indices = ((points - self.origin) / self.resolution).astype(np.int64)
        return indices

    def index_to_world(self, indices: np.ndarray) -> np.ndarray:
        """Convert voxel indices (N,3) to world coordinates (N,3) float."""
        indices = np.asarray(indices, dtype=np.float64)
        return indices * self.resolution + self.origin + self.resolution / 2.0

    def in_bounds(self, indices: np.ndarray) -> np.ndarray:
        """Return boolean mask of which indices are within the grid."""
        indices = np.asarray(indices)
        if indices.ndim == 1:
            indices = indices[np.newaxis, :]
        return (
            (indices[:, 0] >= 0) & (indices[:, 0] < self.shape[0]) &
            (indices[:, 1] >= 0) & (indices[:, 1] < self.shape[1]) &
            (indices[:, 2] >= 0) & (indices[:, 2] < self.shape[2])
        )

    def subtract_indices(self, indices: np.ndarray):
        """Set voxels at the given indices to air (0)."""
        indices = np.asarray(indices)
        if indices.ndim == 1:
            indices = indices[np.newaxis, :]
        mask = self.in_bounds(indices)
        valid = indices[mask]
        if len(valid) > 0:
            self.data[valid[:, 0], valid[:, 1], valid[:, 2]] = 0
            self._dirty = True

    def fill_indices(self, indices: np.ndarray):
        """Set voxels at the given indices to material (1)."""
        indices = np.asarray(indices)
        if indices.ndim == 1:
            indices = indices[np.newaxis, :]
        mask = self.in_bounds(indices)
        valid = indices[mask]
        if len(valid) > 0:
            self.data[valid[:, 0], valid[:, 1], valid[:, 2]] = 1
            self._dirty = True

    def count_material(self) -> int:
        return int(np.count_nonzero(self.data))

    def count_total(self) -> int:
        return int(self.data.size)

    def fill_fraction(self) -> float:
        return self.count_material() / self.count_total()
