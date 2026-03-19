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


class Tool:
    """Complete CNC tool: cutter geometry + attachment stages + spindle plane.

    This is the single object used across toolpath planning, simulation,
    collision detection, and visualization.

    Three collision zones from tip upward:
    - Cutter (ToolProfile): active cutting geometry, removes material on G1
    - Stage 1: cylinder just above flute (collet/nut area)
    - Stage 2: wider cylinder above stage 1
    - Spindle plane: infinite plane at flute_length + stage1 + stage2
    """

    def __init__(self, cutter: ToolProfile,
                 stage1_radius: float | None = None,
                 stage1_length: float = 3.0,
                 stage2_radius: float = 3.0,
                 stage2_length: float = 3.0,
                 # Legacy ToolAssembly kwargs (mapped to stage1/stage2)
                 shaft_radius: float | None = None,
                 shaft_length: float | None = None,
                 holder_radius: float | None = None,
                 holder_length: float | None = None):
        self.cutter = cutter
        # Map legacy kwargs if provided
        if shaft_radius is not None:
            stage1_radius = shaft_radius
        if shaft_length is not None:
            stage1_length = shaft_length
        if holder_radius is not None:
            stage2_radius = holder_radius
        if holder_length is not None:
            stage2_length = holder_length
        self.stage1_radius = stage1_radius if stage1_radius is not None else self.cutter.radius
        self.stage1_length = stage1_length
        self.stage2_radius = stage2_radius
        self.stage2_length = stage2_length

    @property
    def radius(self):
        """Max cutting radius (delegates to cutter)."""
        return self.cutter.radius

    @property
    def flute_length(self):
        """Flute length (delegates to cutter)."""
        return self.cutter.flute_length

    @property
    def spindle_clearance_z(self) -> float:
        """Distance from tip to spindle plane (mm)."""
        return self.flute_length + self.stage1_length + self.stage2_length

    def get_footprint(self, resolution: float) -> np.ndarray:
        """Get cutter footprint (delegates to cutter)."""
        return self.cutter.get_footprint(resolution)

    def cutting_footprint(self, resolution: float) -> np.ndarray:
        """Cutter voxel offsets."""
        return self.cutter.get_footprint(resolution)

    def stage1_footprint(self, resolution: float) -> np.ndarray:
        """Stage 1 cylinder above the flute."""
        return self._cylinder_footprint(
            resolution, self.stage1_radius,
            self.flute_length, self.stage1_length)

    def stage2_footprint(self, resolution: float) -> np.ndarray:
        """Stage 2 cylinder above stage 1."""
        return self._cylinder_footprint(
            resolution, self.stage2_radius,
            self.flute_length + self.stage1_length, self.stage2_length)

    def nogo_footprint(self, resolution: float) -> np.ndarray:
        """Combined stage1 + stage2 footprint (everything above the cutter)."""
        s1 = self.stage1_footprint(resolution)
        s2 = self.stage2_footprint(resolution)
        if len(s1) == 0:
            return s2
        if len(s2) == 0:
            return s1
        return np.vstack([s1, s2])

    # Legacy aliases for backward compatibility with ToolAssembly API
    def shaft_footprint(self, resolution: float) -> np.ndarray:
        """Legacy alias: shaft → stage1."""
        return self.stage1_footprint(resolution)

    def holder_footprint(self, resolution: float) -> np.ndarray:
        """Legacy alias: holder → stage2."""
        return self.stage2_footprint(resolution)

    @property
    def shaft_radius(self):
        return self.stage1_radius

    @property
    def shaft_length(self):
        return self.stage1_length

    @property
    def holder_radius(self):
        return self.stage2_radius

    @property
    def holder_length(self):
        return self.stage2_length

    def _cylinder_footprint(self, resolution: float, radius: float,
                            z_start_mm: float, length_mm: float) -> np.ndarray:
        """Generic cylinder footprint starting at z_start_mm above tip."""
        r_vox = int(np.ceil(radius / resolution))
        z_start = int(np.ceil(z_start_mm / resolution))
        h_vox = int(np.ceil(length_mm / resolution))

        offsets = []
        for ix in range(-r_vox, r_vox + 1):
            for iy in range(-r_vox, r_vox + 1):
                if (ix * resolution)**2 + (iy * resolution)**2 > radius**2:
                    continue
                for iz in range(z_start + 1, z_start + h_vox + 1):
                    offsets.append([ix, iy, iz])

        return np.array(offsets, dtype=np.int64) if offsets else np.zeros((0, 3), dtype=np.int64)


# Legacy alias for backward compatibility
ToolAssembly = Tool
