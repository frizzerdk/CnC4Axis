"""Indexed 4-axis rotary toolpath — hybrid forbidden-zone approach.

For cardinal angles (0, 90, 180, 270): uses fast 2D heightmap + grey
dilation (exact, no rounding issues, O(grid_size * kernel_size)).

For non-cardinal angles: uses 3D forbidden zone with padded footprint
to compensate for voxel rounding.

Both approaches are vectorized across all Y positions per X slice.
"""

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.tool.geometry import ToolProfile
from cnc.gcode.parser import parse_gcode
from cnc.gcode.types import GCodeProgram
from cnc.machine.coordinates import machine_to_workpiece, rotate_footprint
from cnc.machine.config import SNAPMAKER_ARTISAN

AX = SNAPMAKER_ARTISAN.axes


def _compute_tool_kernel_2d(tool: ToolProfile, resolution: float) -> np.ndarray:
    """Compute 2D tool height offset kernel for grey dilation.

    kernel[dx, dy] = -min_dz(dx, dy) from the footprint.
    safe_z = max over (dx, dy) of (heightmap[x+dx, y+dy] + kernel[dx, dy])
    """
    fp = tool.get_footprint(resolution)
    if len(fp) == 0:
        return np.zeros((1, 1))

    dx_range = (fp[:, 0].min(), fp[:, 0].max())
    dy_range = (fp[:, 1].min(), fp[:, 1].max())

    kw = dx_range[1] - dx_range[0] + 1
    kh = dy_range[1] - dy_range[0] + 1

    min_dz = np.full((kw, kh), np.inf)
    for i in range(len(fp)):
        ix = fp[i, 0] - dx_range[0]
        iy = fp[i, 1] - dy_range[0]
        dz = fp[i, 2]
        if dz < min_dz[ix, iy]:
            min_dz[ix, iy] = dz

    kernel = np.where(np.isfinite(min_dz), -min_dz, -np.inf)
    return kernel


def _grey_dilate(heightmap: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Grey dilation: for each position, max of (heightmap + kernel) over kernel."""
    kh, kw = kernel.shape
    pad_x = kh // 2
    pad_y = kw // 2
    padded = np.pad(heightmap, ((pad_x, kh - 1 - pad_x), (pad_y, kw - 1 - pad_y)),
                    mode='constant', constant_values=-np.inf)

    result = np.full_like(heightmap, -np.inf)
    for di in range(kh):
        for dj in range(kw):
            if kernel[di, dj] == -np.inf:
                continue
            shifted = padded[di:di + heightmap.shape[0], dj:dj + heightmap.shape[1]]
            np.maximum(result, shifted + kernel[di, dj], out=result)
    return result


def _compute_cardinal_safe_z(reference: VoxelGrid, tool: ToolProfile,
                              angle: float) -> np.ndarray:
    """Fast 2D safe-Z for cardinal angles (0, 90, 180, 270).

    Uses exact axis permutation + 2D grey dilation. No rounding errors.

    Returns:
        2D array [nx, ny_workpiece] of safe Z in WORKPIECE iz units.
        -1 where unconstrained (tool can go all the way down).
    """
    ref = reference.data > 0
    shape = ref.shape  # (nx, ny, nz)
    res = reference.resolution

    kernel = _compute_tool_kernel_2d(tool, res)

    # At each cardinal angle, the machine Z direction maps to a different
    # workpiece axis. The heightmap is the max index along that axis.
    angle_mod = angle % 360

    if angle_mod == 0:
        # Machine Z = workpiece Z. heightmap = max iz per (ix, iy) column.
        hmap = np.full((shape[0], shape[1]), -np.inf)
        # Vectorized: for each Z level, update max where material exists
        for iz in range(shape[2] - 1, -1, -1):
            has_mat = ref[:, :, iz]
            update = has_mat & (hmap == -np.inf)  # first (highest) hit
            hmap[update] = float(iz)
        return _grey_dilate(hmap, kernel)

    elif angle_mod == 90:
        # Machine Z = workpiece Y. heightmap = max iy per (ix, iz) column.
        hmap = np.full((shape[0], shape[2]), -np.inf)
        for iy in range(shape[1] - 1, -1, -1):
            has_mat = ref[:, iy, :]
            update = has_mat & (hmap == -np.inf)
            hmap[update] = float(iy)
        return _grey_dilate(hmap, kernel)

    elif angle_mod == 180:
        # Machine Z = -workpiece Z. heightmap = -(min iz) per (ix, iy).
        hmap = np.full((shape[0], shape[1]), -np.inf)
        for iz in range(shape[2]):
            has_mat = ref[:, :, iz]
            update = has_mat & (hmap == -np.inf)
            hmap[update] = float(-iz)
        return _grey_dilate(hmap, kernel)

    elif angle_mod == 270:
        # Machine Z = -workpiece Y. heightmap = -(min iy) per (ix, iz).
        hmap = np.full((shape[0], shape[2]), -np.inf)
        for iy in range(shape[1]):
            has_mat = ref[:, iy, :]
            update = has_mat & (hmap == -np.inf)
            hmap[update] = float(-iy)
        return _grey_dilate(hmap, kernel)

    raise ValueError(f"Not a cardinal angle: {angle}")


def _cardinal_lookup_vec(dilated: np.ndarray, reference: VoxelGrid,
                         angle: float, ix: int, y_arr: np.ndarray,
                         stock_radius: float) -> np.ndarray:
    """Vectorized lookup of safe machine Z for all Y positions."""
    res = reference.resolution
    origin = reference.origin
    shape = reference.shape
    angle_mod = angle % 360
    n_y = len(y_arr)
    unconstrained = -stock_radius - res
    result = np.full(n_y, unconstrained)

    if angle_mod == 0:
        iy = ((y_arr - origin[1]) / res).astype(np.intp)
        valid = (iy >= 0) & (iy < shape[1])
        vals = np.where(valid, dilated[ix, np.clip(iy, 0, shape[1]-1)], -np.inf)
        finite = np.isfinite(vals)
        result[finite] = vals[finite] * res + origin[2]

    elif angle_mod == 90:
        iz_wp = ((-y_arr - origin[2]) / res).astype(np.intp)
        valid = (iz_wp >= 0) & (iz_wp < shape[2])
        vals = np.where(valid, dilated[ix, np.clip(iz_wp, 0, shape[2]-1)], -np.inf)
        finite = np.isfinite(vals)
        result[finite] = vals[finite] * res + origin[1]

    elif angle_mod == 180:
        iy = ((-y_arr - origin[1]) / res).astype(np.intp)
        valid = (iy >= 0) & (iy < shape[1])
        vals = np.where(valid, dilated[ix, np.clip(iy, 0, shape[1]-1)], -np.inf)
        finite = np.isfinite(vals)
        result[finite] = -(vals[finite] * res + origin[2])

    elif angle_mod == 270:
        iz_wp = ((y_arr - origin[2]) / res).astype(np.intp)
        valid = (iz_wp >= 0) & (iz_wp < shape[2])
        vals = np.where(valid, dilated[ix, np.clip(iz_wp, 0, shape[2]-1)], -np.inf)
        finite = np.isfinite(vals)
        result[finite] = -(vals[finite] * res + origin[1])

    return result


def _compute_3d_forbidden(reference: VoxelGrid, tool: ToolProfile,
                           angle: float) -> np.ndarray:
    """Compute 3D forbidden zone. Pads footprint only for non-cardinal angles."""
    res = reference.resolution
    base_fp = tool.get_footprint(res)
    rfp = rotate_footprint(base_fp, angle)

    is_cardinal = (angle % 90 == 0)
    if not is_cardinal:
        # Pad footprint by 1 voxel to compensate for rounding in rotate_footprint
        padded = set(map(tuple, rfp.tolist()))
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    for v in rfp:
                        padded.add((v[0]+dx, v[1]+dy, v[2]+dz))
        rfp = np.array(list(padded), dtype=np.int64)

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

    return forbidden


def generate_toolpath(reference: VoxelGrid, stock_radius: float,
                      tool: ToolProfile, angles: list[float] | None = None,
                      stepover: float = 0.5, feedrate: float = 600.0,
                      depth_step: float = 1.0,
                      fixture_end: str = "max") -> GCodeProgram:
    """Generate Y-Z scanline contour cuts — hybrid 2D/3D approach."""
    if angles is None:
        angles = [0.0, 90.0, 180.0, 270.0]

    safe_z_height = stock_radius + 5.0
    retract_z = stock_radius + 2.0
    res = reference.resolution
    max_r = getattr(tool, 'max_radius', getattr(tool, 'radius', 2.0))
    origin = reference.origin
    shape = np.array(reference.shape)

    # Pre-compute safe-Z data for each angle
    print(f"  Computing safe-Z data ({len(angles)} angles)...")
    angle_data = {}  # angle -> ('cardinal', dilated) or ('3d', forbidden)
    for angle in angles:
        is_cardinal = (angle % 90 == 0)
        # Use fast 2D heightmap only for very large grids (0.1mm resolution)
        # where 3D dilation would be too slow. Otherwise use exact 3D.
        grid_voxels = np.prod(reference.shape)
        use_2d = is_cardinal and grid_voxels > 10_000_000

        if use_2d:
            dilated = _compute_cardinal_safe_z(reference, tool, angle)
            angle_data[angle] = ('cardinal', dilated)
            print(f"    Angle {angle}: 2D heightmap (fast)")
        else:
            forbidden = _compute_3d_forbidden(reference, tool, angle)
            angle_data[angle] = ('3d', forbidden)
            print(f"    Angle {angle}: 3D forbidden ({np.count_nonzero(forbidden):,})")
    print(f"  Safe-Z data done. Generating G-code...")

    # X positions along the rotary axis
    nx = reference.shape[AX.rotary]
    all_x = np.arange(nx) * res + origin[AX.rotary] + res / 2
    x_margin = max(2, int(np.ceil(max_r / res)) + 1)
    x_positions = all_x[x_margin:-x_margin]

    x_step_vox = max(1, int(round(stepover / res)))
    x_positions = x_positions[::x_step_vox]

    if fixture_end == "max":
        x_positions = x_positions
    else:
        x_positions = x_positions[::-1]

    y_range = stock_radius + max_r
    y_machine_positions = np.arange(-y_range, y_range + res, res)

    lines = []
    lines.append(f"; Indexed 4-axis Y-Z scanline toolpath")
    lines.append(f"; {len(x_positions)} X slices, {len(angles)} angles")
    lines.append(f"G0 Z{safe_z_height}")
    lines.append("M3 S12000")
    lines.append(f"F{feedrate}")

    forward_y = True
    z_scan = np.arange(stock_radius, -stock_radius, -res)

    for x_m in x_positions:
        x_val = float(x_m)
        ix = int((x_m - origin[0]) / res)
        if ix < 0 or ix >= shape[0]:
            continue

        for angle in angles:
            mode, data = angle_data[angle]

            y_order = y_machine_positions if forward_y else y_machine_positions[::-1]
            n_y = len(y_order)

            if mode == 'cardinal':
                # Vectorized lookup from dilated heightmap
                dilated = data
                safe_zs = _cardinal_lookup_vec(
                    dilated, reference, angle, ix,
                    np.asarray(y_order), stock_radius)
            else:
                # 3D forbidden zone scan (vectorized across Y)
                forbidden = data
                safe_zs = np.full(n_y, retract_z)
                still_searching = np.ones(n_y, dtype=bool)
                y_arr = np.asarray(y_order)

                a_rad = np.radians(-angle)
                cos_a, sin_a = np.cos(a_rad), np.sin(a_rad)

                for z_idx in range(len(z_scan)):
                    if not np.any(still_searching):
                        break
                    z_m = z_scan[z_idx]
                    wp_y = y_arr * cos_a - z_m * sin_a
                    wp_z = y_arr * sin_a + z_m * cos_a
                    iy = ((wp_y - origin[1]) / res).astype(np.intp)
                    iz = ((wp_z - origin[2]) / res).astype(np.intp)
                    in_bounds = ((iy >= 0) & (iy < shape[1]) &
                                 (iz >= 0) & (iz < shape[2]) &
                                 still_searching)
                    check_idx = np.where(in_bounds)[0]
                    if len(check_idx) > 0:
                        is_forbidden = forbidden[ix, iy[check_idx], iz[check_idx]]
                        still_searching[check_idx[is_forbidden]] = False
                    safe_zs[still_searching] = z_m

            # Safety margin: 2*res for 2D heightmap (needs extra for discretization),
            # 1*res for exact 3D forbidden zone
            margin = 2 * res if mode == 'cardinal' else res
            safe_zs = safe_zs + margin
            safe_zs = np.clip(safe_zs, -stock_radius, retract_z)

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
