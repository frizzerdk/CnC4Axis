"""Heightmap-based toolpath generation with per-point Z profiling.

For each A-axis angle, computes a tool-compensated heightmap and generates
contour-following passes where Z varies along X to match the reference surface.
"""

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.tool.geometry import ToolProfile
from cnc.gcode.parser import parse_gcode
from cnc.gcode.types import GCodeProgram
from cnc.machine.coordinates import machine_to_workpiece, rotate_footprint
from cnc.machine.config import SNAPMAKER_ARTISAN

AX = SNAPMAKER_ARTISAN.axes


def _trim_footprint(footprint: np.ndarray, max_z_voxels: int) -> np.ndarray:
    """Trim a footprint to only include voxels up to max_z_voxels above center.

    The full flute extends far above the tip but most of it is irrelevant
    for the safety check — only the lower portion near the cut matters.
    """
    mask = footprint[:, 2] <= max_z_voxels
    return footprint[mask]


def _find_safe_z_at_point(reference: VoxelGrid, rfp: np.ndarray,
                          x_m: float, y_m: float, a_angle: float,
                          z_top: float, z_bottom: float,
                          z_step: float) -> float:
    """Find the deepest safe Z at a single (X, Y) machine position.

    Scans from top down, checking the rotated footprint against the reference.
    Uses vectorized numpy for the footprint collision check.
    """
    shape = np.array(reference.shape)
    best_z = z_top

    for z_m in np.arange(z_top, z_bottom, -z_step):
        wp = machine_to_workpiece(np.array([x_m, y_m, z_m]), a_angle)
        center_idx = reference.world_to_index(wp)[0]
        abs_idx = rfp + center_idx

        # Vectorized bounds check
        in_bounds = np.all((abs_idx >= 0) & (abs_idx < shape), axis=1)
        valid = abs_idx[in_bounds]

        if len(valid) > 0 and np.any(
                reference.data[valid[:, 0], valid[:, 1], valid[:, 2]] == 1):
            break

        best_z = z_m

    return best_z


def generate_toolpath(reference: VoxelGrid, stock_radius: float,
                      tool: ToolProfile, angles: list[float] | None = None,
                      stepover: float = 0.5, feedrate: float = 600.0) -> GCodeProgram:
    """Generate a contour-following toolpath from a reference shape.

    For each angle and Y row, computes the safe Z at each X position
    and generates G1 moves that follow the surface contour. This allows
    the tool to cut between helix strands instead of being limited to
    the shallowest point along the row.

    Args:
        reference: Target shape in workpiece space.
        stock_radius: Cylinder stock radius.
        tool: Cutting tool profile.
        angles: A-axis angles. Default [0, 90, 180, 270].
        stepover: Y distance between rows (mm).
        feedrate: Cutting feedrate (mm/min).
    """
    if angles is None:
        angles = [0, 90, 180, 270]

    safe_z = stock_radius + 5.0
    retract_z = stock_radius + 2.0
    res = reference.resolution

    # X positions from grid voxel centers, trimmed at edges
    nx = reference.shape[AX.rotary]
    all_x = np.arange(nx) * res + reference.origin[AX.rotary] + res / 2
    margin = max(3, int(np.ceil(getattr(tool, 'flute_length', 8) / res)) + 1)
    x_positions = all_x[margin:-margin]

    z_top = stock_radius + 1.0
    z_bottom = -stock_radius + res
    z_step = res

    lines = []
    lines.append(f"; Contour toolpath — {len(angles)} angles, stepover={stepover}")
    lines.append(f"G0 Z{safe_z}")
    lines.append("M3 S12000")
    lines.append(f"F{feedrate}")

    for angle in angles:
        footprint = tool.get_footprint(res)
        # Trim footprint: only check voxels near the tip.
        # The flute extends far above but retracts clear it. We only need
        # to check the cone/cutting zone, not the full shank.
        tip_r = getattr(tool, 'tip_radius', getattr(tool, 'radius', 2.0))
        max_r = getattr(tool, 'max_radius', getattr(tool, 'radius', 2.0))
        # Check up to where the tool reaches its max radius + margin
        if hasattr(tool, 'transition_z'):
            check_mm = tool.transition_z + 2 * res
        else:
            check_mm = max_r + 2 * res
        check_vox = int(np.ceil(check_mm / res))
        trimmed = _trim_footprint(footprint, check_vox)
        rfp = rotate_footprint(trimmed, angle)

        lines.append(f"; --- A={angle} ---")
        lines.append(f"G0 Z{safe_z}")
        lines.append(f"G0 A{angle}")

        y_positions = np.arange(-stock_radius, stock_radius + stepover / 2,
                                stepover)
        forward = True

        for y_m in y_positions:
            # Compute safe Z at each X position along this row
            x_list = x_positions if forward else x_positions[::-1]

            z_profile = np.array([
                _find_safe_z_at_point(reference, rfp, float(x), y_m, angle,
                                      z_top, z_bottom, z_step)
                for x in x_list
            ])

            # Add safety margin (1 voxel)
            z_profile = z_profile + res

            # Smooth: limit Z descent rate between consecutive points.
            # The sweep interpolates diagonally — steep Z changes cause the
            # tool to cut through material between checked positions.
            max_drop = 1.5 * res  # max Z drop per X step
            for i in range(1, len(z_profile)):
                z_profile[i] = max(z_profile[i], z_profile[i-1] - max_drop)
            for i in range(len(z_profile) - 2, -1, -1):
                z_profile[i] = max(z_profile[i], z_profile[i+1] - max_drop)

            # Clamp: don't go below stock, don't go above retract
            z_profile = np.clip(z_profile, z_bottom, retract_z)

            # Skip row if tool never enters stock
            if np.all(z_profile >= stock_radius):
                continue

            # Generate move to start of row
            lines.append(f"G0 Z{retract_z}")
            lines.append(f"G0 X{x_list[0]:.3f} Y{y_m:.3f}")

            # Plunge to first cut Z
            lines.append(f"G1 Z{z_profile[0]:.3f} F{feedrate/2}")

            # Follow the contour along X
            for i in range(1, len(x_list)):
                z = z_profile[i]
                x = x_list[i]
                lines.append(f"G1 X{x:.3f} Z{z:.3f} F{feedrate}")

            # Retract
            lines.append(f"G0 Z{retract_z}")

            forward = not forward

    lines.append("M5")
    lines.append(f"G0 Z{safe_z}")
    lines.append("G28")

    return parse_gcode('\n'.join(lines), name="contour_toolpath")
