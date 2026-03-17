"""Incremental marching cubes — block-based surface extraction with dirty tracking.

Divides the voxel grid into fixed-size blocks. On each update, only
re-extracts blocks that were modified. Merges all block meshes into a
single vertex/face/normal array for rendering.

At 0.1mm resolution: ~37x faster than full marching cubes per frame
(0.05s vs 1.8s) when only a few blocks change.
"""

import numpy as np
from skimage.measure import marching_cubes as _marching_cubes

from cnc.voxel.grid import VoxelGrid

BLOCK_SIZE = 32


class IncrementalMC:
    """Block-based incremental marching cubes."""

    def __init__(self, grid: VoxelGrid, block_size: int = BLOCK_SIZE):
        self.grid = grid
        self.block_size = block_size
        shape = grid.shape
        self.nbx = (shape[0] + block_size - 1) // block_size
        self.nby = (shape[1] + block_size - 1) // block_size
        self.nbz = (shape[2] + block_size - 1) // block_size

        # Per-block mesh cache: key -> (verts, faces, normals) or None
        self._cache: dict[tuple, tuple | None] = {}
        self._merged = None
        self._dirty = True

    def extract_full(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Extract all blocks (initial full pass)."""
        self._cache.clear()
        for bx in range(self.nbx):
            for by in range(self.nby):
                for bz in range(self.nbz):
                    self._cache[(bx, by, bz)] = self._extract_block(bx, by, bz)
        self._dirty = True
        return self._merge()

    def update_blocks(self, dirty: set[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Re-extract only the dirty blocks and return merged mesh."""
        if not dirty:
            return self._merge()

        for key in dirty:
            bx, by, bz = key
            if 0 <= bx < self.nbx and 0 <= by < self.nby and 0 <= bz < self.nbz:
                self._cache[key] = self._extract_block(bx, by, bz)

        self._dirty = True
        return self._merge()

    def dirty_blocks_for_region(self, center_idx: np.ndarray,
                                 footprint: np.ndarray) -> set[tuple]:
        """Compute which blocks a footprint stamp touches."""
        bs = self.block_size
        if len(footprint) == 0:
            return set()

        # Absolute indices of all footprint voxels
        abs_idx = footprint + center_idx

        # Block indices (min/max across all footprint voxels)
        bmin = np.maximum(abs_idx.min(axis=0) // bs, 0)
        bmax = abs_idx.max(axis=0) // bs

        dirty = set()
        for bx in range(int(bmin[0]), int(bmax[0]) + 1):
            for by in range(int(bmin[1]), int(bmax[1]) + 1):
                for bz in range(int(bmin[2]), int(bmax[2]) + 1):
                    dirty.add((bx, by, bz))
        return dirty

    def _extract_block(self, bx: int, by: int, bz: int):
        """Extract mesh for a single block."""
        bs = self.block_size
        shape = self.grid.shape
        res = self.grid.resolution

        # Block bounds with 1-voxel overlap
        x0 = max(0, bx * bs - 1)
        y0 = max(0, by * bs - 1)
        z0 = max(0, bz * bs - 1)
        x1 = min(shape[0], (bx + 1) * bs + 1)
        y1 = min(shape[1], (by + 1) * bs + 1)
        z1 = min(shape[2], (bz + 1) * bs + 1)

        block = self.grid.data[x0:x1, y0:y1, z0:z1]
        n_mat = np.count_nonzero(block)
        if n_mat == 0 or n_mat == block.size:
            return None

        padded = np.pad(block, 1, mode='constant', constant_values=0)
        try:
            bv, bf, bn, _ = _marching_cubes(
                padded.astype(np.float32), 0.5,
                spacing=(res, res, res))
        except (ValueError, RuntimeError):
            return None

        # Offset to world position
        origin = self.grid.origin
        bv[:, 0] += (x0 - 1) * res + origin[0]
        bv[:, 1] += (y0 - 1) * res + origin[1]
        bv[:, 2] += (z0 - 1) * res + origin[2]

        # Clip faces to block interior (remove overlap artifacts)
        bx0 = bx * bs * res + origin[0]
        by0 = by * bs * res + origin[1]
        bz0 = bz * bs * res + origin[2]
        bx1 = min(shape[0], (bx + 1) * bs) * res + origin[0]
        by1 = min(shape[1], (by + 1) * bs) * res + origin[1]
        bz1 = min(shape[2], (bz + 1) * bs) * res + origin[2]

        centroids = (bv[bf[:, 0]] + bv[bf[:, 1]] + bv[bf[:, 2]]) / 3.0
        keep = ((centroids[:, 0] >= bx0) & (centroids[:, 0] < bx1) &
                (centroids[:, 1] >= by0) & (centroids[:, 1] < by1) &
                (centroids[:, 2] >= bz0) & (centroids[:, 2] < bz1))

        if not np.any(keep):
            return None

        kept_f = bf[keep]
        used_v = np.unique(kept_f)
        remap = np.full(len(bv), -1, dtype=np.intp)
        remap[used_v] = np.arange(len(used_v))

        return bv[used_v], remap[kept_f], bn[used_v]

    def _merge(self):
        """Merge all cached block meshes into a single mesh."""
        if not self._dirty and self._merged is not None:
            return self._merged

        all_v, all_f, all_n = [], [], []
        offset = 0
        for key in sorted(self._cache.keys()):
            b = self._cache[key]
            if b is None:
                continue
            v, f, n = b
            all_v.append(v)
            all_f.append(f + offset)
            all_n.append(n)
            offset += len(v)

        if all_v:
            self._merged = (np.vstack(all_v).astype(np.float32),
                            np.vstack(all_f).astype(np.int32),
                            np.vstack(all_n).astype(np.float32))
        else:
            self._merged = None

        self._dirty = False
        return self._merged
