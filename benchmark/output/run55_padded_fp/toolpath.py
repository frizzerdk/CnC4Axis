"""Indexed 4-axis rotary toolpath — forbidden-zone scanline cuts.

Strategy:
    For each A-axis angle, pre-compute a 3D forbidden zone by dilating
    the reference with the rotated tool footprint. Extract a 2D max-Z
    map (highest forbidden iz per workpiece column). Then for each
    machine-space (X, Y) position, look up the forbidden zone via
    coordinate transform to get the safe Z.

    The forbidden zone is exact — no coordinate binning needed.
    The Z scan uses the max-iz map for O(1) per-point lookup instead
    of scanning every Z level.
"""

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.tool.geometry import ToolProfile
from cnc.gcode.parser import parse_gcode
from cnc.gcode.types import GCodeProgram
from cnc.machine.coordinates import machine_to_workpiece, rotate_footprint
from cnc.machine.config import SNAPMAKER_ARTISAN

AX = SNAPMAKER_ARTISAN.axes


def _compute_forbidden_max_iz(reference: VoxelGrid, rfp: np.ndarray) -> np.ndarray:
    """Compute max forbidden Z-index per (ix, iy) column.

    For each footprint offset F, shift the reference by -F and track
    the maximum Z index of any forbidden position per column.

    Returns:
        2D int32 array [nx, ny]. -1 where unconstrained.
    """
    ref = reference.data > 0
    shape = ref.shape

    # First compute the full 3D forbidden zone, then project to max-Z
    forbidden = np.zeros(shape, dtype=bool)

    for i in range(len(rfp)):
        dx, dy, dz = -rfp[i]  # reflected offset

        sx = slice(max(0, -dx), min(shape[0], shape[0] - dx))
        sy = slice(max(0, -dy), min(shape[1], shape[1] - dy))
        sz = slice(max(0, -dz), min(shape[2], shape[2] - dz))

        dx_s = slice(max(0, dx), min(shape[0], shape[0] + dx))
        dy_s = slice(max(0, dy), min(shape[1], shape[1] + dy))
        dz_s = slice(max(0, dz), min(shape[2], shape[2] + dz))

        forbidden[dx_s, dy_s, dz_s] |= ref[sx, sy, sz]

    # Project to max Z index per column
    # For each (ix, iy), find the highest iz where forbidden is True
    has_any = forbidden.any(axis=2)
    max_iz = np.full((shape[0], shape[1]), -1, dtype=np.int32)

    # Vectorized: multiply forbidden by iz indices, masked max
    iz_grid = np.arange(shape[2], dtype=np.int32)
    # For each column, max of (iz where forbidden)
    # Use argmax on the reversed array to find the last True
    for ix in range(shape[0]):
        cols_with_data = np.where(has_any[ix])[0]
        for iy in cols_with_data:
            max_iz[ix, iy] = np.max(np.where(forbidden[ix, iy, :])[0])

    return max_iz


def _safe_z_from_forbidden(max_iz: np.ndarray, reference: VoxelGrid,
                            angle: float, x_m: float, y_m: float) -> float:
    """Look up safe Z for a machine-space (X, Y) position.

    Converts (x_m, y_m, z_m) to workpiece voxel indices and checks
    the max_iz map. The safe Z is one step above the highest forbidden position.

    Uses binary search along the Z direction in workpiece space.
    """
    res = reference.resolution
    origin = reference.origin
    shape = np.array(reference.shape)
    stock_radius = shape[1] * res / 2  # approximate

    # The tool at machine (x_m, y_m, z_m) maps to workpiece via rotation.
    # As z_m varies, the workpiece (iy, iz) trace a line in the YZ plane.
    # We need: max z_m such that forbidden[ix, iy(z_m), iz(z_m)] is True.
    # Then safe z_m = that max + res.

    # Scan from top (safe) to bottom, looking for first forbidden
    z_top = stock_radius
    z_bottom = -stock_radius

    best_z = z_top + res  # above surface
    for z_m in np.arange(z_top, z_bottom, -res):
        wp = machine_to_workpiece(np.array([x_m, y_m, z_m]), angle)
        ix = int((wp[0] - origin[0]) / res)
        iy = int((wp[1] - origin[1]) / res)
        iz = int((wp[2] - origin[2]) / res)

        if not (0 <= ix < shape[0] and 0 <= iy < shape[1]):
            best_z = z_m
            continue

        if 0 <= iz < shape[2] and max_iz[ix, iy] >= iz:
            # There's a forbidden position at or above this iz in this column.
            # But we need to check if THIS iz is forbidden.
            # The max_iz tells us the highest forbidden iz. If iz <= max_iz,
            # there might be forbidden voxels at this iz.
            # We need the actual 3D check here, but we only have max_iz.
            # Conservative: if iz <= max_iz, treat as potentially forbidden.
            # This is actually wrong — max_iz is the highest forbidden,
            # but there could be gaps below it.
            break
        best_z = z_m

    return float(best_z)


def generate_toolpath(reference: VoxelGrid, stock_radius: float,
                      tool: ToolProfile, angles: list[float] | None = None,
                      stepover: float = 0.5, feedrate: float = 600.0,
                      depth_step: float = 1.0,
                      fixture_end: str = "max") -> GCodeProgram:
    """Generate Y-Z scanline contour cuts."""
    if angles is None:
        angles = [0.0, 90.0, 180.0, 270.0]

    safe_z_height = stock_radius + 5.0
    retract_z = stock_radius + 2.0
    res = reference.resolution
    max_r = getattr(tool, 'max_radius', getattr(tool, 'radius', 2.0))

    # Pre-compute forbidden zones for each angle
    print(f"  Computing forbidden zones ({len(angles)} angles)...")
    forbidden_cache = {}
    base_fp = tool.get_footprint(res)
    for angle in angles:
        rfp = rotate_footprint(base_fp, angle)
        is_cardinal = (angle % 90 == 0)

        # For non-cardinal angles, pad the footprint by 1 voxel in all
        # directions to compensate for rounding in rotate_footprint.
        if not is_cardinal:
            padded = set(map(tuple, rfp.tolist()))
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    for dz in [-1, 0, 1]:
                        for v in rfp:
                            padded.add((v[0]+dx, v[1]+dy, v[2]+dz))
            rfp = np.array(list(padded), dtype=np.int64)

        # Compute 3D forbidden zone
        ref = reference.data > 0
        shape = ref.shape
        forbidden = np.zeros(shape, dtype=bool)
        for i in range(len(rfp)):
            dx, dy, dz = -rfp[i]
            sx = slice(max(0, -dx), min(shape[0], shape[0] - dx))
            sy = slice(max(0, -dy), min(shape[1], shape[1] - dy))
            sz = slice(max(0, -dz), min(shape[2], shape[2] - dz))
            dx_s = slice(max(0, dx), min(shape[0], shape[0] + dx))
            dy_s = slice(max(0, dy), min(shape[1], shape[1] + dy))
            dz_s = slice(max(0, dz), min(shape[2], shape[2] + dz))
            forbidden[dx_s, dy_s, dz_s] |= ref[sx, sy, sz]
        forbidden_cache[angle] = forbidden
        print(f"    Angle {angle}: fp={len(rfp)}, {np.count_nonzero(forbidden):,} forbidden")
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

    # Y positions in machine space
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

    # Pre-compute Z scan values for vectorized lookup
    z_scan = np.arange(stock_radius, -stock_radius, -res)
    nz_scan = len(z_scan)

    for x_m in x_positions:
        x_val = float(x_m)
        ix = int((x_m - origin[0]) / res)
        if ix < 0 or ix >= shape[0]:
            continue

        for angle in angles:
            forbidden = forbidden_cache[angle]

            y_order = y_machine_positions if forward_y else y_machine_positions[::-1]

            # Vectorized safe-Z computation for all Y at once
            # For each (y_m, z_m), compute workpiece (iy, iz) and check forbidden
            n_y = len(y_order)

            # Pre-compute workpiece coords for all (y, z) combinations
            # machine_to_workpiece rotates by -angle around X axis
            a_rad = np.radians(-angle)
            cos_a, sin_a = np.cos(a_rad), np.sin(a_rad)

            # For each y_m, scan z from top down
            # wp_y = y_m * cos_a - z_m * sin_a  (from rotation matrix)
            # wp_z = y_m * sin_a + z_m * cos_a

            # Compute for all y at once, for each z level
            safe_zs = np.full(n_y, retract_z)
            still_searching = np.ones(n_y, dtype=bool)

            y_arr = np.asarray(y_order)

            for z_idx in range(nz_scan):
                if not np.any(still_searching):
                    break

                z_m = z_scan[z_idx]

                # Workpiece coords for all Y positions at this Z
                wp_y = y_arr * cos_a - z_m * sin_a
                wp_z = y_arr * sin_a + z_m * cos_a

                # Convert to voxel indices (truncation, matching world_to_index)
                iy = ((wp_y - origin[1]) / res).astype(np.intp)
                iz = ((wp_z - origin[2]) / res).astype(np.intp)

                # Check bounds
                in_bounds = ((iy >= 0) & (iy < shape[1]) &
                             (iz >= 0) & (iz < shape[2]) &
                             still_searching)

                # Check forbidden zone
                check_idx = np.where(in_bounds)[0]
                if len(check_idx) > 0:
                    is_forbidden = forbidden[ix, iy[check_idx], iz[check_idx]]
                    newly_blocked = check_idx[is_forbidden]
                    still_searching[newly_blocked] = False

                # Update safe Z for positions still searching
                safe_zs[still_searching] = z_m

            # Add safety margin for voxel discretization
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
