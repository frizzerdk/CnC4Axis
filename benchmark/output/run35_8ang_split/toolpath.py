"""Indexed 4-axis rotary toolpath — Y-Z scanline contour cuts.

Strategy:
    Start at the X end furthest from the fixture.
    For each X position (stepping by stepover toward the fixture):
        For each A-axis angle (e.g. 0, 90, 180, 270):
            Cut a scanline along Y, following the Z contour of the
            reference surface — like a 2D profile pass across the
            cross-section at this (X, A).

This is classic indexed 4-axis CAM: lock A, do a 3-axis profile cut
along Y following Z, rotate, repeat. One X slice is fully machined
(all rotations) before moving to the next.

Travel safety:
    - All G0 rapids above stock surface
    - Angle changes between scanlines → engine stamps first G1
    - Scanline follows safe-Z contour → tool never enters reference
"""

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.tool.geometry import ToolProfile
from cnc.gcode.parser import parse_gcode
from cnc.gcode.types import GCodeProgram
from cnc.machine.coordinates import machine_to_workpiece, rotate_footprint
from cnc.machine.config import SNAPMAKER_ARTISAN

AX = SNAPMAKER_ARTISAN.axes


def _check_footprint_safe(reference: VoxelGrid, rfp: np.ndarray,
                          x_m: float, y_m: float, z_m: float,
                          a_angle: float) -> bool:
    """Check if the tool footprint at this position hits reference material."""
    shape = np.array(reference.shape)
    wp = machine_to_workpiece(np.array([x_m, y_m, z_m]), a_angle)
    center_idx = reference.world_to_index(wp)[0]
    abs_idx = rfp + center_idx

    in_bounds = np.all((abs_idx >= 0) & (abs_idx < shape), axis=1)
    valid = abs_idx[in_bounds]

    if len(valid) == 0:
        return True
    return not np.any(reference.data[valid[:, 0], valid[:, 1], valid[:, 2]] == 1)


def _find_safe_z(reference: VoxelGrid, rfp: np.ndarray,
                 x_m: float, y_m: float, a_angle: float,
                 z_top: float, z_bottom: float, z_step: float) -> float:
    """Find the deepest safe Z at a single (X, Y, A) position.

    Scans from z_top downward. Returns the deepest Z where the
    footprint doesn't overlap reference material.
    Returns z_top if even the shallowest position is unsafe.
    """
    best_z = z_top + z_step  # above surface = no cut
    for z_m in np.arange(z_top, z_bottom, -z_step):
        if _check_footprint_safe(reference, rfp, x_m, y_m, z_m, a_angle):
            best_z = z_m
        else:
            break
    return float(best_z)


def generate_toolpath(reference: VoxelGrid, stock_radius: float,
                      tool: ToolProfile, angles: list[float] | None = None,
                      stepover: float = 0.5, feedrate: float = 600.0,
                      depth_step: float = 1.0,
                      fixture_end: str = "max") -> GCodeProgram:
    """Generate Y-Z scanline contour cuts, one X slice at a time.

    For each X position (from far end, stepping toward fixture):
        For each A angle:
            Scanline along Y following the safe-Z contour of the reference.

    Args:
        fixture_end: Which end of X the fixture is ("min" or "max").
                     Cutting starts from the opposite end.
    """
    if angles is None:
        angles = [0.0, 90.0, 180.0, 270.0]

    safe_z_height = stock_radius + 5.0
    retract_z = stock_radius + 2.0
    res = reference.resolution

    full_fp = tool.get_footprint(res)

    # X positions along the rotary axis
    nx = reference.shape[AX.rotary]
    all_x = np.arange(nx) * res + reference.origin[AX.rotary] + res / 2
    max_r = getattr(tool, 'max_radius', getattr(tool, 'radius', 2.0))
    x_margin = max(2, int(np.ceil(max_r / res)) + 1)
    x_positions = all_x[x_margin:-x_margin]

    # Apply X stepover
    x_step = max(1, int(round(stepover / res)))
    x_positions = x_positions[::x_step]

    # Start from end furthest from fixture
    if fixture_end == "max":
        x_positions = x_positions      # min→max, start from min
    else:
        x_positions = x_positions[::-1]  # start from max

    # Y positions across the stock (perpendicular to rotary axis)
    y_range = stock_radius + max_r
    y_positions = np.arange(-y_range, y_range + res, res)

    z_bottom = -stock_radius + res
    z_top = stock_radius

    # Pre-compute rotated footprints
    rfp_cache = {angle: rotate_footprint(full_fp, angle) for angle in angles}

    lines = []
    lines.append(f"; Indexed 4-axis Y-Z scanline toolpath")
    lines.append(f"; {len(x_positions)} X slices, {len(angles)} angles, "
                 f"{len(y_positions)} Y positions per scanline")
    lines.append(f"; Fixture at X {fixture_end}, cutting from opposite end")
    lines.append(f"G0 Z{safe_z_height}")
    lines.append("M3 S12000")
    lines.append(f"F{feedrate}")

    forward_y = True  # zig-zag Y direction

    for x_m in x_positions:
        x_val = float(x_m)

        for angle in angles:
            rfp = rfp_cache[angle]

            # Compute safe Z at each Y position for this (X, A) scanline
            y_order = y_positions if forward_y else y_positions[::-1]

            safe_zs = np.array([
                _find_safe_z(reference, rfp, x_val, float(y), angle,
                             z_top, z_bottom, res)
                for y in y_order
            ])

            # Safety margin
            safe_zs = safe_zs + res
            safe_zs = np.clip(safe_zs, -stock_radius, retract_z)

            # Find Y range where we actually cut (Z below stock surface)
            cutting_mask = safe_zs < stock_radius
            if not np.any(cutting_mask):
                continue

            cut_indices = np.where(cutting_mask)[0]
            first_cut = cut_indices[0]
            last_cut = cut_indices[-1]

            # Travel: retract, set angle, position at start of scanline
            y_start = float(y_order[first_cut])
            lines.append(f"G0 Z{retract_z}")
            lines.append(f"G0 A{angle}")
            lines.append(f"G0 X{x_val:.3f} Y{y_start:.3f}")

            # Scanline: follow Y-Z contour, splitting each step into
            # lift → lateral → plunge to avoid diagonal sweeps
            z_prev = retract_z
            for i in range(first_cut, last_cut + 1):
                y_i = float(y_order[i])
                z_i = float(safe_zs[i])

                # Lift to the shallower of current and target Z
                z_safe = max(z_prev, z_i)
                if z_safe > z_prev + 0.01:
                    lines.append(f"G1 Z{z_safe:.3f} F{feedrate}")

                # Lateral move at safe Z
                lines.append(f"G1 Y{y_i:.3f} F{feedrate}")

                # Plunge to target Z
                if z_i < z_safe - 0.01:
                    lines.append(f"G1 Z{z_i:.3f} F{feedrate}")

                z_prev = z_i

            # Retract after scanline
            lines.append(f"G0 Z{retract_z}")

            forward_y = not forward_y

    lines.append("M5")
    lines.append(f"G0 Z{safe_z_height}")
    lines.append("G28")

    return parse_gcode('\n'.join(lines), name="scanline_4axis_toolpath")
