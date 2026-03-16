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
        from cnc.numba_kernels import _compute_ballnose_footprint
        return _compute_ballnose_footprint(self.radius, self.flute_length, resolution)


class FlatEndMill(ToolProfile):
    """Flat end mill: cylinder with flat bottom."""

    def __init__(self, radius: float, flute_length: float):
        self.radius = radius
        self.flute_length = flute_length

    def compute_footprint(self, resolution: float) -> np.ndarray:
        from cnc.numba_kernels import _compute_flatend_footprint
        return _compute_flatend_footprint(self.radius, self.flute_length, resolution)


class VBit(ToolProfile):
    """V-bit / tapered end mill: conical tip + straight cylindrical flute.

    The cone widens from tip_radius at z=0 until it reaches max_radius
    (defaults to shank diameter), then continues as a straight cylinder
    for the rest of the flute length.
    """

    def __init__(self, angle_deg: float, tip_radius: float = 0.0,
                 flute_length: float = 10.0, max_radius: float | None = None):
        self.angle_deg = angle_deg
        self.tip_radius = tip_radius
        self.flute_length = flute_length
        # Default max_radius: where cone would reach at flute_length
        half_angle = np.radians(angle_deg / 2.0)
        cone_r_at_top = tip_radius + flute_length * np.tan(half_angle)
        self.max_radius = max_radius if max_radius is not None else cone_r_at_top
        # Height where cone transitions to cylinder
        if np.tan(half_angle) > 0 and self.max_radius > tip_radius:
            self.transition_z = (self.max_radius - tip_radius) / np.tan(half_angle)
        else:
            self.transition_z = flute_length

    @property
    def radius(self):
        """Max cutting radius (for compatibility)."""
        return self.max_radius

    def compute_footprint(self, resolution: float) -> np.ndarray:
        half_angle = np.radians(self.angle_deg / 2.0)
        tan_a = np.tan(half_angle)
        h_vox = int(np.ceil(self.flute_length / resolution))
        r_vox = int(np.ceil(self.max_radius / resolution))

        offsets = []
        for iz in range(0, h_vox + 1):
            z_mm = iz * resolution
            # Cone up to transition, then straight cylinder
            if z_mm <= self.transition_z:
                r_at_z = self.tip_radius + z_mm * tan_a
            else:
                r_at_z = self.max_radius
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

    def holder_footprint(self, resolution: float) -> np.ndarray:
        """Holder cylinder starting above the shaft."""
        r = self.holder_radius
        r_vox = int(np.ceil(r / resolution))
        cutter_top = int(np.ceil(self.cutter.flute_length / resolution))
        shaft_top = cutter_top + int(np.ceil(self.shaft_length / resolution))
        h_vox = int(np.ceil(self.holder_length / resolution))

        offsets = []
        for ix in range(-r_vox, r_vox + 1):
            for iy in range(-r_vox, r_vox + 1):
                if (ix * resolution)**2 + (iy * resolution)**2 > r**2:
                    continue
                for iz in range(shaft_top + 1, shaft_top + h_vox + 1):
                    offsets.append([ix, iy, iz])

        return np.array(offsets, dtype=np.int64) if offsets else np.zeros((0, 3), dtype=np.int64)

    def nogo_footprint(self, resolution: float) -> np.ndarray:
        """Combined shaft + holder footprint (everything above the cutter)."""
        shaft = self.shaft_footprint(resolution)
        holder = self.holder_footprint(resolution)
        if len(shaft) == 0:
            return holder
        if len(holder) == 0:
            return shaft
        return np.vstack([shaft, holder])
