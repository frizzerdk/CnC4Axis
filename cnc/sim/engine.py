"""Simulation orchestrator — single interface between machine and workpiece frames."""

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.boolean import subtract_tool_footprint
from cnc.tool.geometry import ToolProfile, ToolAssembly
from cnc.tool.collision import check_collision, check_collision_footprint
from cnc.tool.sweep import apply_sweep, _subtract_footprint_direct
from cnc.machine.coordinates import machine_to_workpiece, rotate_footprint


class SimEngine:
    """Orchestrates material removal simulation.

    This is the SINGLE interface between machine coords and workpiece/voxel
    coords. Callers pass machine-space positions + A-angle; the engine
    handles all frame transforms internally, including rotating the tool
    footprint to match the tool's orientation in workpiece space.
    """

    def __init__(self, grid: VoxelGrid, tool: ToolProfile,
                 assembly: ToolAssembly | None = None):
        self.grid = grid
        self.tool = tool
        self.assembly = assembly
        self._last_wp_position: np.ndarray | None = None
        self._last_a_angle: float | None = None
        self.collision_info: dict = {}
        self.total_nogo_collisions: int = 0

        # Footprint cache: keyed by (resolution, a_angle)
        self._fp_cache: dict[tuple[float, float], np.ndarray] = {}
        self._nogo_cache: dict[tuple[float, float], np.ndarray] = {}

    def _get_rotated_footprint(self, a_angle: float) -> np.ndarray:
        """Get the tool footprint rotated for the given A-angle. Cached."""
        key = (self.grid.resolution, a_angle % 360)
        if key not in self._fp_cache:
            base_fp = self.tool.get_footprint(self.grid.resolution)
            self._fp_cache[key] = rotate_footprint(base_fp, a_angle)
        return self._fp_cache[key]

    def _get_rotated_nogo(self, a_angle: float) -> np.ndarray:
        """Get the nogo footprint rotated for the given A-angle. Cached."""
        key = (self.grid.resolution, a_angle % 360)
        if key not in self._nogo_cache:
            base_nogo = self.assembly.nogo_footprint(self.grid.resolution)
            self._nogo_cache[key] = rotate_footprint(base_nogo, a_angle)
        return self._nogo_cache[key]

    def step(self, machine_position: np.ndarray, a_angle: float,
             cutting: bool = True) -> dict:
        """Process one simulation step.

        Args:
            machine_position: Tool tip position in machine coords [X, Y, Z].
            a_angle: A-axis angle in degrees.
            cutting: Whether the tool is actively cutting.

        Returns:
            Dict with 'collision' info and 'voxels_removed' count.
        """
        machine_position = np.asarray(machine_position, dtype=np.float64)
        wp_position = machine_to_workpiece(machine_position, a_angle)
        result = {'voxels_removed': 0, 'collision': False}

        # Check collision (in workpiece space, with rotated nogo footprint)
        if self.assembly:
            nogo_fp = self._get_rotated_nogo(a_angle)
            self.collision_info = check_collision_footprint(
                self.grid, nogo_fp, wp_position)
            result['collision'] = self.collision_info.get('collision', False)
            nogo = self.collision_info.get('collision_count', 0)
            if nogo > 0:
                self.total_nogo_collisions += nogo

        if cutting:
            before = self.grid.count_material()
            footprint = self._get_rotated_footprint(a_angle)

            # Only sweep if we have a previous position at the SAME angle
            if (self._last_wp_position is not None
                    and self._last_a_angle is not None
                    and abs(self._last_a_angle - a_angle) < 0.01):
                dist = np.linalg.norm(wp_position - self._last_wp_position)
                if dist > self.grid.resolution * 0.5:
                    apply_sweep(self.grid, footprint,
                                self._last_wp_position, wp_position)
                else:
                    center_idx = self.grid.world_to_index(wp_position)[0]
                    _subtract_footprint_direct(self.grid, footprint, center_idx)
            else:
                # First cut at this angle — no sweep, just stamp
                center_idx = self.grid.world_to_index(wp_position)[0]
                _subtract_footprint_direct(self.grid, footprint, center_idx)

            after = self.grid.count_material()
            result['voxels_removed'] = before - after

        self._last_wp_position = wp_position.copy()
        self._last_a_angle = a_angle
        return result

    def reset(self):
        """Reset sweep tracking state."""
        self._last_wp_position = None
        self._last_a_angle = None
        self._fp_cache.clear()
        self._nogo_cache.clear()
        self.total_nogo_collisions = 0
