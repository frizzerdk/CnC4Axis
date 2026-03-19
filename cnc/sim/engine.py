"""Simulation orchestrator — single interface between machine and workpiece frames."""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.boolean import subtract_tool_footprint
from cnc.tool.geometry import ToolProfile, Tool
from cnc.tool.collision import check_collision, check_collision_footprint, check_spindle_clearance
from cnc.tool.sweep import apply_sweep, _subtract_footprint_direct
from cnc.machine.coordinates import machine_to_workpiece, rotate_footprint


@dataclass
class SimEvent:
    """A notable event during simulation."""
    type: str          # 'rapid_collision', 'nogo_collision', 'spindle_breach'
    step: int          # step counter
    machine_pos: tuple # (X, Y, Z)
    a_angle: float
    detail: str        # human-readable description
    voxels: int = 0    # affected voxel count


class SimEngine:
    """Orchestrates material removal simulation.

    This is the SINGLE interface between machine coords and workpiece/voxel
    coords. Callers pass machine-space positions + A-angle; the engine
    handles all frame transforms internally, including rotating the tool
    footprint to match the tool's orientation in workpiece space.
    """

    def __init__(self, grid: VoxelGrid, tool: Tool | ToolProfile,
                 assembly: Tool | None = None,
                 stock_radius: float | None = None,
                 on_event: Callable[['SimEvent'], None] | None = None):
        self.grid = grid
        # Support both old (ToolProfile + assembly) and new (Tool) calling conventions
        if isinstance(tool, Tool):
            self.tool = tool
        elif assembly is not None and isinstance(assembly, Tool):
            self.tool = assembly
            self.tool.cutter = tool  # keep the cutter reference
        else:
            # Bare ToolProfile — wrap in a Tool with default stages
            self.tool = Tool(tool)
        self._last_wp_position: np.ndarray | None = None
        self._last_machine_position: np.ndarray | None = None
        self._last_a_angle: float | None = None
        self.collision_info: dict = {}
        self.total_nogo_collisions: int = 0
        self.total_spindle_collisions: int = 0
        self.stock_radius = stock_radius
        self._step_count: int = 0

        # Event log — only notable events (collisions, rapid material removal)
        self.events: list[SimEvent] = []
        self._on_event = on_event  # optional callback

        # Footprint cache: keyed by (resolution, a_angle)
        self._fp_cache: dict[tuple[float, float], np.ndarray] = {}
        self._nogo_cache: dict[tuple[float, float], np.ndarray] = {}

    # Legacy property for backward compatibility
    @property
    def assembly(self):
        return self.tool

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
            base_nogo = self.tool.nogo_footprint(self.grid.resolution)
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
        result = {'voxels_removed': 0, 'collision': False, 'spindle_collision': False}
        self._step_count += 1
        pos_tuple = tuple(float(x) for x in machine_position)

        # Check nogo collision (in workpiece space, with rotated nogo footprint)
        nogo_fp = self._get_rotated_nogo(a_angle)
        self.collision_info = check_collision_footprint(
            self.grid, nogo_fp, wp_position)
        result['collision'] = self.collision_info.get('collision', False)
        nogo = self.collision_info.get('collision_count', 0)
        if nogo > 0:
            self.total_nogo_collisions += nogo
            self._emit(SimEvent(
                type='nogo_collision', step=self._step_count,
                machine_pos=pos_tuple, a_angle=a_angle, voxels=nogo,
                detail=f"Stage1/stage2 overlaps {nogo} stock voxels"))

        # Check spindle clearance
        if self.stock_radius is not None:
            machine_z = float(machine_position[2])
            spindle_hit = check_spindle_clearance(
                machine_z, self.tool.spindle_clearance_z, self.stock_radius)
            result['spindle_collision'] = spindle_hit
            if spindle_hit:
                self.total_spindle_collisions += 1
                plane_z = machine_z + self.tool.spindle_clearance_z
                self._emit(SimEvent(
                    type='spindle_breach', step=self._step_count,
                    machine_pos=pos_tuple, a_angle=a_angle,
                    detail=f"Spindle plane at Z={plane_z:.1f} below stock "
                           f"surface {self.stock_radius:.1f}"))

        # The cutter ALWAYS removes material it touches — the spindle doesn't
        # stop spinning during rapids. G0 through stock = crash that destroys
        # material. We simulate this faithfully.
        before = self.grid.count_material()

        if (self._last_wp_position is not None
                and self._last_a_angle is not None):
            a_delta = abs(a_angle - self._last_a_angle)

            if a_delta < 0.01:
                # Same angle — sweep in workpiece space (linear interpolation)
                footprint = self._get_rotated_footprint(a_angle)
                dist = np.linalg.norm(wp_position - self._last_wp_position)
                if dist > self.grid.resolution * 0.5:
                    apply_sweep(self.grid, footprint,
                                self._last_wp_position, wp_position)
                else:
                    center_idx = self.grid.world_to_index(wp_position)[0]
                    _subtract_footprint_direct(self.grid, footprint, center_idx)
            else:
                # A-axis rotation: sample intermediate angles along the arc.
                # Machine XYZ interpolates linearly while A interpolates.
                # Each sample stamps the rotated footprint at the intermediate
                # workpiece position — this traces the actual tool path through
                # the rotating workpiece.
                last_machine = np.asarray(
                    [self._last_wp_position[0], 0.0, 0.0], dtype=np.float64)
                # Recover machine position from last workpiece position
                # (approximate: use current machine position for XYZ interpolation)
                n_samples = max(2, int(a_delta / 2.0))  # ~2 degree steps
                prev_wp_sample = self._last_wp_position
                for si in range(1, n_samples + 1):
                    t = si / n_samples
                    interp_a = self._last_a_angle + t * (a_angle - self._last_a_angle)
                    interp_xyz = machine_position  # XYZ stays constant during pure rotation
                    # For simultaneous moves, interpolate XYZ too
                    if self._last_machine_position is not None:
                        interp_xyz = self._last_machine_position + t * (machine_position - self._last_machine_position)
                    interp_wp = machine_to_workpiece(interp_xyz, interp_a)
                    fp = self._get_rotated_footprint(interp_a)

                    # Sweep from previous sample to this one
                    dist = np.linalg.norm(interp_wp - prev_wp_sample)
                    if dist > self.grid.resolution * 0.5:
                        apply_sweep(self.grid, fp, prev_wp_sample, interp_wp)
                    else:
                        center_idx = self.grid.world_to_index(interp_wp)[0]
                        _subtract_footprint_direct(self.grid, fp, center_idx)
                    prev_wp_sample = interp_wp
        else:
            # First position — just stamp
            footprint = self._get_rotated_footprint(a_angle)
            center_idx = self.grid.world_to_index(wp_position)[0]
            _subtract_footprint_direct(self.grid, footprint, center_idx)

        after = self.grid.count_material()
        removed = before - after
        result['voxels_removed'] = removed
        result['is_rapid'] = not cutting

        # Rapid through material = crash
        if not cutting and removed > 0:
            self._emit(SimEvent(
                type='rapid_collision', step=self._step_count,
                machine_pos=pos_tuple, a_angle=a_angle, voxels=removed,
                detail=f"G0 rapid removed {removed} voxels of stock material"))

        self._last_wp_position = wp_position.copy()
        self._last_machine_position = machine_position.copy()
        self._last_a_angle = a_angle
        return result

    def _emit(self, event: SimEvent):
        """Record an event and optionally notify callback."""
        self.events.append(event)
        if self._on_event is not None:
            self._on_event(event)

    def event_summary(self) -> dict:
        """Summarize events by type."""
        counts = {}
        for e in self.events:
            counts[e.type] = counts.get(e.type, 0) + 1
        return {
            'total_events': len(self.events),
            'by_type': counts,
            'total_steps': self._step_count,
        }

    def write_event_log(self, path) -> int:
        """Write event log to a text file. Returns number of events written."""
        from pathlib import Path
        path = Path(path)
        with open(path, 'w') as f:
            f.write(f"# Simulation event log — {len(self.events)} events "
                    f"from {self._step_count} steps\n")
            f.write(f"# Format: step | type | X,Y,Z | A | voxels | detail\n\n")
            for e in self.events:
                x, y, z = e.machine_pos
                f.write(f"{e.step:6d} | {e.type:<18s} | "
                        f"X={x:7.2f} Y={y:7.2f} Z={z:7.2f} | "
                        f"A={e.a_angle:6.1f} | {e.voxels:5d} | {e.detail}\n")
            f.write(f"\n# Summary:\n")
            summary = self.event_summary()
            for etype, count in summary['by_type'].items():
                f.write(f"#   {etype}: {count}\n")
        return len(self.events)

    def reset(self):
        """Reset sweep tracking state."""
        self._last_wp_position = None
        self._last_machine_position = None
        self._last_a_angle = None
        self._fp_cache.clear()
        self._nogo_cache.clear()
        self.total_nogo_collisions = 0
        self.total_spindle_collisions = 0
        self._step_count = 0
        self.events.clear()
