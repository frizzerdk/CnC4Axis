"""Simulation orchestrator."""

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.boolean import subtract_tool_footprint
from cnc.tool.geometry import ToolProfile, ToolAssembly
from cnc.tool.collision import check_collision
from cnc.tool.sweep import apply_sweep


class SimEngine:
    """Orchestrates material removal simulation."""

    def __init__(self, grid: VoxelGrid, tool: ToolProfile,
                 assembly: ToolAssembly | None = None):
        self.grid = grid
        self.tool = tool
        self.assembly = assembly
        self._last_position: np.ndarray | None = None
        self.collision_info: dict = {}

    def step(self, position: np.ndarray, cutting: bool = True) -> dict:
        """Process one simulation step.

        Args:
            position: Tool tip position in world coords.
            cutting: Whether the tool is actively cutting.

        Returns:
            Dict with 'collision' info and 'voxels_removed' count.
        """
        position = np.asarray(position, dtype=np.float64)
        result = {'voxels_removed': 0, 'collision': False}

        # Check collision
        if self.assembly:
            self.collision_info = check_collision(self.grid, self.assembly, position)
            result['collision'] = self.collision_info.get('shaft_collision', False)

        if cutting:
            before = self.grid.count_material()

            if self._last_position is not None:
                dist = np.linalg.norm(position - self._last_position)
                if dist > self.grid.resolution * 0.5:
                    # Sweep between positions
                    apply_sweep(self.grid, self.tool, self._last_position, position)
                else:
                    # Stationary cut
                    footprint = self.tool.get_footprint(self.grid.resolution)
                    subtract_tool_footprint(self.grid, position, footprint)
            else:
                footprint = self.tool.get_footprint(self.grid.resolution)
                subtract_tool_footprint(self.grid, position, footprint)

            after = self.grid.count_material()
            result['voxels_removed'] = before - after

        self._last_position = position.copy()
        return result
