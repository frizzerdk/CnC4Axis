"""Tool geometric definitions with precomputed voxel footprints."""

from abc import ABC, abstractmethod

import numpy as np


class ToolProfile(ABC):
    """Base class for CNC tool cutting geometry."""

    @abstractmethod
    def compute_footprint(self, resolution: float) -> np.ndarray:
        """Compute the voxel footprint as relative index offsets.

        Args:
            resolution: Voxel size in mm.

        Returns:
            (N, 3) int array of relative voxel offsets from tool center.
        """
        ...

    def get_footprint(self, resolution: float) -> np.ndarray:
        """Get cached footprint, computing if needed."""
        if not hasattr(self, '_cache') or self._cache_res != resolution:
            self._cache = self.compute_footprint(resolution)
            self._cache_res = resolution
        return self._cache


class BallNose(ToolProfile):
    """Ball-nose end mill: hemisphere tip + cylinder above."""

    def __init__(self, radius: float, flute_length: float):
        self.radius = radius
        self.flute_length = flute_length

    def compute_footprint(self, resolution: float) -> np.ndarray:
        r = self.radius
        r_vox = int(np.ceil(r / resolution))
        h_vox = int(np.ceil(self.flute_length / resolution))

        offsets = []
        # Hemisphere tip (center at z=0, hemisphere goes downward)
        for ix in range(-r_vox, r_vox + 1):
            for iy in range(-r_vox, r_vox + 1):
                xy_dist_sq = (ix * resolution)**2 + (iy * resolution)**2
                if xy_dist_sq > r**2:
                    continue
                # Hemisphere: z from -sqrt(r^2 - xy_dist^2) to 0
                z_min = -np.sqrt(max(0, r**2 - xy_dist_sq))
                z_min_vox = int(np.floor(z_min / resolution))
                for iz in range(z_min_vox, 1):
                    offsets.append([ix, iy, iz])
                # Cylinder above: z from 0 to flute_length
                for iz in range(1, h_vox + 1):
                    offsets.append([ix, iy, iz])

        return np.array(offsets, dtype=np.int64) if offsets else np.zeros((0, 3), dtype=np.int64)


class FlatEndMill(ToolProfile):
    """Flat end mill: cylinder with flat bottom."""

    def __init__(self, radius: float, flute_length: float):
        self.radius = radius
        self.flute_length = flute_length

    def compute_footprint(self, resolution: float) -> np.ndarray:
        r = self.radius
        r_vox = int(np.ceil(r / resolution))
        h_vox = int(np.ceil(self.flute_length / resolution))

        offsets = []
        for ix in range(-r_vox, r_vox + 1):
            for iy in range(-r_vox, r_vox + 1):
                if (ix * resolution)**2 + (iy * resolution)**2 > r**2:
                    continue
                for iz in range(0, h_vox + 1):
                    offsets.append([ix, iy, iz])

        return np.array(offsets, dtype=np.int64) if offsets else np.zeros((0, 3), dtype=np.int64)


class VBit(ToolProfile):
    """V-bit / tapered end mill: cone shape."""

    def __init__(self, angle_deg: float, tip_radius: float = 0.0,
                 flute_length: float = 10.0):
        self.angle_deg = angle_deg
        self.tip_radius = tip_radius
        self.flute_length = flute_length

    def compute_footprint(self, resolution: float) -> np.ndarray:
        half_angle = np.radians(self.angle_deg / 2.0)
        tan_a = np.tan(half_angle)
        h_vox = int(np.ceil(self.flute_length / resolution))
        max_r = self.tip_radius + self.flute_length * tan_a
        r_vox = int(np.ceil(max_r / resolution))

        offsets = []
        for iz in range(0, h_vox + 1):
            z_mm = iz * resolution
            r_at_z = self.tip_radius + z_mm * tan_a
            for ix in range(-r_vox, r_vox + 1):
                for iy in range(-r_vox, r_vox + 1):
                    if (ix * resolution)**2 + (iy * resolution)**2 <= r_at_z**2:
                        offsets.append([ix, iy, iz])

        return np.array(offsets, dtype=np.int64) if offsets else np.zeros((0, 3), dtype=np.int64)


class ToolAssembly:
    """Complete tool: cutter + shaft + holder for collision detection."""

    def __init__(self, cutter: ToolProfile, shaft_radius: float = 3.0,
                 shaft_length: float = 20.0, holder_radius: float = 15.0,
                 holder_length: float = 30.0):
        self.cutter = cutter
        self.shaft_radius = shaft_radius
        self.shaft_length = shaft_length
        self.holder_radius = holder_radius
        self.holder_length = holder_length

    def cutting_footprint(self, resolution: float) -> np.ndarray:
        return self.cutter.get_footprint(resolution)

    def shaft_footprint(self, resolution: float) -> np.ndarray:
        """Shaft cylinder starting above the cutter."""
        r = self.shaft_radius
        r_vox = int(np.ceil(r / resolution))
        cutter_top = int(np.ceil(self.cutter.flute_length / resolution))
        h_vox = int(np.ceil(self.shaft_length / resolution))

        offsets = []
        for ix in range(-r_vox, r_vox + 1):
            for iy in range(-r_vox, r_vox + 1):
                if (ix * resolution)**2 + (iy * resolution)**2 > r**2:
                    continue
                for iz in range(cutter_top + 1, cutter_top + h_vox + 1):
                    offsets.append([ix, iy, iz])

        return np.array(offsets, dtype=np.int64) if offsets else np.zeros((0, 3), dtype=np.int64)
