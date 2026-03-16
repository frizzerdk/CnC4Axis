"""Indexed 4-axis rotary toolpath — vectorized scanline contour cuts.

Strategy:
    For each A-axis angle, pre-compute a 3D forbidden zone by shifting
    the reference grid for each (rotated) footprint offset and OR-ing.
    Then for each X slice, find the max forbidden Z per column.
    Generate scanline G-code from the safe-Z profile.

    The forbidden zone is computed entirely in workpiece voxel index space.
"""

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.tool.geometry import ToolProfile
from cnc.gcode.parser import parse_gcode
from cnc.gcode.types import GCodeProgram
from cnc.machine.coordinates import machine_to_workpiece, rotate_footprint
from cnc.machine.config import SNAPMAKER_ARTISAN

AX = SNAPMAKER_ARTISAN.axes


def _compute_forbidden_zone(reference: VoxelGrid, rfp: np.ndarray) -> np.ndarray:
    """Compute 3D forbidden zone via manual dilation.

    For each footprint offset F, shift the reference grid by -F (the
    reflected offset) and OR into the forbidden zone. A position is
    forbidden if the tool center there would cause any footprint voxel
    to overlap reference material.

    Returns:
        3D bool array, same shape as reference.data.
    """
    ref = reference.data > 0
    shape = ref.shape
    forbidden = np.zeros(shape, dtype=bool)

    for i in range(len(rfp)):
        dx, dy, dz = -rfp[i]  # reflected offset

        # Compute source and destination slices for the shift
        sx = slice(max(0, -dx), min(shape[0], shape[0] - dx))
        sy = slice(max(0, -dy), min(shape[1], shape[1] - dy))
        sz = slice(max(0, -dz), min(shape[2], shape[2] - dz))

        dx_s = slice(max(0, dx), min(shape[0], shape[0] + dx))
        dy_s = slice(max(0, dy), min(shape[1], shape[1] + dy))
        dz_s = slice(max(0, dz), min(shape[2], shape[2] + dz))

        forbidden[dx_s, dy_s, dz_s] |= ref[sx, sy, sz]

    return forbidden


def generate_toolpath(reference: VoxelGrid, stock_radius: float,
                      tool: ToolProfile, angles: list[float] | None = None,
                      stepover: float = 0.5, feedrate: float = 600.0,
                      depth_step: float = 1.0,
                      fixture_end: str = "max") -> GCodeProgram:
    """Generate Y-Z scanline contour cuts.

    For each X position (from far end, stepping toward fixture):
        For each A angle:
            Extract safe-Z from pre-computed forbidden zone.
            Generate scanline G-code.
    """
    if angles is None:
        angles = [0.0, 90.0, 180.0, 270.0]

    safe_z_height = stock_radius + 5.0
    retract_z = stock_radius + 2.0
    res = reference.resolution
    max_r = getattr(tool, 'max_radius', getattr(tool, 'radius', 2.0))

    # Pre-compute forbidden zones for each angle
    print(f"  Computing forbidden zones ({len(angles)} angles)...")
    forbidden_cache = {}
    for angle in angles:
        rfp = rotate_footprint(tool.get_footprint(res), angle)
        fz = _compute_forbidden_zone(reference, rfp)
        forbidden_cache[angle] = fz
        print(f"    Angle {angle}: {np.count_nonzero(fz):,} forbidden voxels")
    print(f"  Forbidden zones done. Generating G-code...")

    # X positions along the rotary axis
    nx = reference.shape[AX.rotary]
    all_x = np.arange(nx) * res + reference.origin[AX.rotary] + res / 2
    x_margin = max(2, int(np.ceil(max_r / res)) + 1)
    x_positions = all_x[x_margin:-x_margin]

    # Apply X stepover
    x_step = max(1, int(round(stepover / res)))
    x_positions = x_positions[::x_step]

    if fixture_end == "max":
        x_positions = x_positions
    else:
        x_positions = x_positions[::-1]

    # Y positions: machine Y covers the stock cross-section.
    y_range = stock_radius + max_r
    y_machine_positions = np.arange(-y_range, y_range + res, res)

    lines = []
    lines.append(f"; Indexed 4-axis Y-Z scanline toolpath")
    lines.append(f"; {len(x_positions)} X slices, {len(angles)} angles")
    lines.append(f"G0 Z{safe_z_height}")
    lines.append("M3 S12000")
    lines.append(f"F{feedrate}")

    forward_y = True
    origin = reference.origin
    shape = np.array(reference.shape)

    for x_m in x_positions:
        x_val = float(x_m)
        # Convert machine X to workpiece voxel index (X unchanged by rotation)
        ix = int((x_m - origin[0]) / res)
        if ix < 0 or ix >= shape[0]:
            continue

        for angle in angles:
            forbidden = forbidden_cache[angle]

            y_order = y_machine_positions if forward_y else y_machine_positions[::-1]

            # Compute safe Z at each Y position
            # The forbidden zone is in workpiece space.
            # Machine (x, y, z) -> workpiece via rotation by -angle.
            # For a Z scan at fixed (x_m, y_m), as z_m varies,
            # the workpiece (y, z) trace a line in the (iy, iz) plane.
            safe_zs = np.full(len(y_order), retract_z)

            for j, y_m in enumerate(y_order):
                # Scan Z from top down, checking forbidden zone
                best_z = retract_z
                for z_m in np.arange(stock_radius, -stock_radius, -res):
                    wp = machine_to_workpiece(
                        np.array([x_m, y_m, z_m]), angle)
                    # Use same truncation as VoxelGrid.world_to_index
                    iy = int((wp[1] - origin[1]) / res)
                    iz = int((wp[2] - origin[2]) / res)
                    if (0 <= iy < shape[1] and 0 <= iz < shape[2]
                            and forbidden[ix, iy, iz]):
                        break
                    best_z = z_m

                safe_zs[j] = best_z

            # Add safety margin and clamp
            safe_zs = safe_zs + res
            safe_zs = np.clip(safe_zs, -stock_radius, retract_z)

            # Find Y range where we actually cut
            cutting_mask = safe_zs < stock_radius
            if not np.any(cutting_mask):
                continue

            cut_indices = np.where(cutting_mask)[0]
            first_cut = cut_indices[0]
            last_cut = cut_indices[-1]

            y_start = float(y_order[first_cut])
            lines.append(f"G0 Z{retract_z}")
            lines.append(f"G0 A{angle}")
            lines.append(f"G0 X{x_val:.3f} Y{y_start:.3f}")

            z_prev = retract_z
            for i in range(first_cut, last_cut + 1):
                y_i = float(y_order[i])
                z_i = float(safe_zs[i])

                z_safe = max(z_prev, z_i)
                if z_safe > z_prev + 0.01:
                    lines.append(f"G1 Z{z_safe:.3f} F{feedrate}")

                lines.append(f"G1 Y{y_i:.3f} F{feedrate}")

                if z_i < z_safe - 0.01:
                    lines.append(f"G1 Z{z_i:.3f} F{feedrate}")

                z_prev = z_i

            lines.append(f"G0 Z{retract_z}")
            forward_y = not forward_y

    lines.append("M5")
    lines.append(f"G0 Z{safe_z_height}")
    lines.append("G28")

    return parse_gcode('\n'.join(lines), name="scanline_4axis_toolpath")
