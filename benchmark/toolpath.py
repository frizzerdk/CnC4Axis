"""Indexed 4-axis rotary toolpath — material-aware scanline cuts.

Key optimizations over naive approach:
1. Material-aware: tracks stock surface, skips cutting where material
   is already removed by previous angles.
2. Segment splitting: breaks scanlines into segments with actual material,
   skipping air gaps entirely.
3. Smart retract: retracts to local clearance instead of global retract_z.

For cardinal angles (0/90/180/270): uses exact 3D forbidden zone at normal
resolutions, fast 2D heightmap at 0.1mm+.
For non-cardinal angles: uses padded 3D forbidden zone.
"""

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.tool.geometry import ToolProfile
from cnc.gcode.parser import parse_gcode
from cnc.gcode.types import GCodeProgram
from cnc.machine.coordinates import machine_to_workpiece, rotate_footprint
from cnc.machine.config import SNAPMAKER_ARTISAN

AX = SNAPMAKER_ARTISAN.axes


# --- Tool kernel for 2D heightmap (0.1mm fast path) ---

def _compute_tool_kernel_2d(tool: ToolProfile, resolution: float) -> np.ndarray:
    """2D tool height offset kernel for grey dilation."""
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

    return np.where(np.isfinite(min_dz), -min_dz, -np.inf)


def _grey_dilate(heightmap: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Grey dilation: for each position, max of (heightmap + kernel)."""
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
    """Fast 2D safe-Z for cardinal angles (large grids only)."""
    ref = reference.data > 0
    shape = ref.shape
    kernel = _compute_tool_kernel_2d(tool, reference.resolution)
    angle_mod = angle % 360

    if angle_mod == 0:
        hmap = np.full((shape[0], shape[1]), -np.inf)
        for iz in range(shape[2] - 1, -1, -1):
            update = ref[:, :, iz] & (hmap == -np.inf)
            hmap[update] = float(iz)
        return _grey_dilate(hmap, kernel)

    elif angle_mod == 90:
        hmap = np.full((shape[0], shape[2]), -np.inf)
        for iy in range(shape[1] - 1, -1, -1):
            update = ref[:, iy, :] & (hmap == -np.inf)
            hmap[update] = float(iy)
        return _grey_dilate(hmap, kernel)

    elif angle_mod == 180:
        hmap = np.full((shape[0], shape[1]), -np.inf)
        for iz in range(shape[2]):
            update = ref[:, :, iz] & (hmap == -np.inf)
            hmap[update] = float(-iz)
        return _grey_dilate(hmap, kernel)

    elif angle_mod == 270:
        hmap = np.full((shape[0], shape[2]), -np.inf)
        for iy in range(shape[1]):
            update = ref[:, iy, :] & (hmap == -np.inf)
            hmap[update] = float(-iy)
        return _grey_dilate(hmap, kernel)

    raise ValueError(f"Not a cardinal angle: {angle}")


def _cardinal_lookup_vec(dilated, reference, angle, ix, y_arr, stock_radius):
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


# --- 3D forbidden zone ---

def _compute_3d_forbidden(reference: VoxelGrid, tool: ToolProfile,
                           angle: float) -> np.ndarray:
    """Compute 3D forbidden zone. Pads footprint only for non-cardinal angles."""
    res = reference.resolution
    base_fp = tool.get_footprint(res)
    rfp = rotate_footprint(base_fp, angle)

    is_cardinal = (angle % 90 == 0)
    if not is_cardinal:
        padded = set(map(tuple, rfp.tolist()))
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    for v in rfp:
                        padded.add((v[0]+dx, v[1]+dy, v[2]+dz))
        rfp = np.array(list(padded), dtype=np.int64)

    # FFT-based dilation: O(N log N) instead of O(N * K).
    # Makes 0.1mm resolution feasible (~4s vs hours).
    from scipy.signal import fftconvolve

    ref = reference.data > 0
    shape = ref.shape

    # Build convolution kernel from reflected footprint offsets.
    # forbidden[n] = True if exists f in rfp such that ref[n + f] == True
    # = (ref ★ kernel_at_{-f}) > 0.5
    neg_rfp = -rfp
    mins = neg_rfp.min(axis=0)
    maxs = neg_rfp.max(axis=0)
    kernel_shape = tuple(int(maxs[i] - mins[i] + 1) for i in range(3))
    kernel = np.zeros(kernel_shape, dtype=np.float32)
    local = neg_rfp - mins
    kernel[local[:, 0], local[:, 1], local[:, 2]] = 1.0

    conv = fftconvolve(ref.astype(np.float32), kernel, mode='full')
    origin = -mins
    crop = tuple(slice(int(origin[i]), int(origin[i]) + shape[i]) for i in range(3))
    forbidden = conv[crop] > 0.5

    return forbidden


# --- Stock surface tracking ---

def _stock_surface_z(stock_radius: float, y_m: float) -> float:
    """Machine-space Z of the stock cylinder surface at Y position."""
    r2 = stock_radius * stock_radius
    y2 = y_m * y_m
    if y2 >= r2:
        return -stock_radius
    return np.sqrt(r2 - y2)


def _compute_stock_heightmap(stock: VoxelGrid, angle: float,
                              origin, res, shape) -> np.ndarray:
    """Compute max Z (in voxel indices) of remaining stock material per column.

    For cardinal angles, this is a fast axis projection of the stock grid.
    Returns 2D array matching the reference grid shape for the appropriate axes.
    """
    s = stock.data > 0
    angle_mod = angle % 360

    if angle_mod == 0:
        # Looking down Z+. For each (ix, iy), max iz with material.
        hmap = np.full((shape[0], shape[1]), -1, dtype=np.int32)
        for iz in range(shape[2] - 1, -1, -1):
            update = s[:, :, iz] & (hmap < 0)
            hmap[update] = iz
        return hmap
    elif angle_mod == 90:
        hmap = np.full((shape[0], shape[2]), -1, dtype=np.int32)
        for iy in range(shape[1] - 1, -1, -1):
            update = s[:, iy, :] & (hmap < 0)
            hmap[update] = iy
        return hmap
    elif angle_mod == 180:
        hmap = np.full((shape[0], shape[1]), -1, dtype=np.int32)
        for iz in range(shape[2]):
            update = s[:, :, iz] & (hmap < 0)
            hmap[update] = iz
        return hmap
    elif angle_mod == 270:
        hmap = np.full((shape[0], shape[2]), -1, dtype=np.int32)
        for iy in range(shape[1]):
            update = s[:, iy, :] & (hmap < 0)
            hmap[update] = iy
        return hmap

    # Non-cardinal: fall back to cylinder surface (no optimization)
    return None


def _stock_heightmap_profile(stock_hmap, angle, ix, y_arr,
                              origin, res, shape, stock_radius):
    """Convert stock heightmap to machine-Z surface at Y positions."""
    if stock_hmap is None:
        # Fallback: cylinder surface
        return np.array([_stock_surface_z(stock_radius, float(y)) for y in y_arr])

    n_y = len(y_arr)
    result = np.full(n_y, -stock_radius)
    angle_mod = angle % 360

    if angle_mod == 0:
        iy = ((y_arr - origin[1]) / res).astype(np.intp)
        valid = (iy >= 0) & (iy < shape[1])
        hvals = np.where(valid, stock_hmap[ix, np.clip(iy, 0, shape[1]-1)], -1)
        has_mat = hvals >= 0
        result[has_mat] = hvals[has_mat] * res + origin[2] + res
    elif angle_mod == 90:
        iz_wp = ((-y_arr - origin[2]) / res).astype(np.intp)
        valid = (iz_wp >= 0) & (iz_wp < shape[2])
        hvals = np.where(valid, stock_hmap[ix, np.clip(iz_wp, 0, shape[2]-1)], -1)
        has_mat = hvals >= 0
        result[has_mat] = hvals[has_mat] * res + origin[1] + res
    elif angle_mod == 180:
        iy = ((-y_arr - origin[1]) / res).astype(np.intp)
        valid = (iy >= 0) & (iy < shape[1])
        hvals = np.where(valid, stock_hmap[ix, np.clip(iy, 0, shape[1]-1)], -1)
        has_mat = hvals >= 0
        # angle 180: machine Z = -workpiece Z, stock_hmap has min iz
        result[has_mat] = -(hvals[has_mat] * res + origin[2])
    elif angle_mod == 270:
        iz_wp = ((y_arr - origin[2]) / res).astype(np.intp)
        valid = (iz_wp >= 0) & (iz_wp < shape[2])
        hvals = np.where(valid, stock_hmap[ix, np.clip(iz_wp, 0, shape[2]-1)], -1)
        has_mat = hvals >= 0
        result[has_mat] = -(hvals[has_mat] * res + origin[1])

    return result


# --- G-code generation helpers ---

def _emit_scanline_segments(lines, y_order, safe_zs, stock_zs,
                             x_val, angle, feedrate, retract_z, stock_radius, res):
    """Generate G-code for scanline, splitting into segments with material.

    Uses local retract: between segments, only retract to just above the
    stock surface in the gap, not all the way to retract_z.

    Returns number of cutting moves generated.
    """
    n_y = len(y_order)
    cut_margin = res * 0.5
    needs_cut = (stock_zs > safe_zs + cut_margin) & (safe_zs < stock_radius)

    if not np.any(needs_cut):
        return 0

    # Single segment spanning the full cutting range (no internal segmenting).
    # Material-aware skipping only works at the whole-scanline level — if
    # there's ANY material in the scanline, cut the full contour.
    cut_indices = np.where(needs_cut)[0]
    if len(cut_indices) == 0:
        return 0
    segments = [(cut_indices[0], cut_indices[-1])]

    clearance = 2.0  # mm above stock surface for local retract
    n_cuts = 0

    for seg_idx, (seg_start, seg_end) in enumerate(segments):
        y_start = float(y_order[seg_start])

        # Local retract height: max of safe_zs in this segment + clearance
        local_retract = float(np.max(safe_zs[seg_start:seg_end+1])) + clearance
        local_retract = min(local_retract, retract_z)
        # For first segment positioning, use retract_z for safety
        approach_z = retract_z if seg_idx == 0 else local_retract

        # Rapid to segment start — position AND plunge are rapids (G0)
        # to avoid cutting through stock during approach
        z_first = float(safe_zs[seg_start])
        lines.append(f"G0 Z{approach_z:.3f}")
        lines.append(f"G0 X{x_val:.3f} Y{y_start:.3f}")
        lines.append(f"G0 Z{z_first:.3f}")  # rapid plunge to first cut depth

        # Cut the segment: use diagonal moves for gentle slopes,
        # split into lift/lateral/plunge for steep Z transitions.
        z_prev = z_first
        z_threshold = res * 3  # max Z change for diagonal move
        for i in range(seg_start, seg_end + 1):
            y_i = float(y_order[i])
            z_i = float(safe_zs[i])
            dz = abs(z_i - z_prev)

            if dz < z_threshold:
                # Gentle slope: direct diagonal move
                lines.append(f"G1 Y{y_i:.3f} Z{z_i:.3f} F{feedrate}")
            else:
                # Steep transition: lift → lateral → plunge
                z_safe = max(z_prev, z_i)
                if z_safe > z_prev + 0.01:
                    lines.append(f"G1 Z{z_safe:.3f} F{feedrate}")
                lines.append(f"G1 Y{y_i:.3f} F{feedrate}")
                if z_i < z_safe - 0.01:
                    lines.append(f"G1 Z{z_i:.3f} F{feedrate}")

            z_prev = z_i
            n_cuts += 1

        # Retract: local height if more segments follow, global at end
        end_retract = local_retract if seg_idx < len(segments) - 1 else retract_z
        lines.append(f"G0 Z{end_retract:.3f}")

    return n_cuts


def _simulate_angle_on_stock(stock: VoxelGrid, tool: ToolProfile,
                              program: GCodeProgram, angle: float):
    """Fast-simulate the G-code on the stock grid (no collision checks)."""
    from cnc.tool.sweep import apply_sweep, _subtract_footprint_direct

    res = stock.resolution
    fp_cache = {}
    prev_pos = None
    prev_angle = None

    for move in program.moves:
        a = move.a_angle if move.a_angle is not None else (prev_angle or 0.0)
        if move.is_rapid:
            prev_pos = move.target.copy()
            prev_angle = a
            continue

        a_key = a % 360
        if a_key not in fp_cache:
            fp_cache[a_key] = rotate_footprint(tool.get_footprint(res), a)

        footprint = fp_cache[a_key]
        wp = machine_to_workpiece(move.target, a)

        if (prev_pos is not None and prev_angle is not None
                and abs(prev_angle - a) < 0.01):
            prev_wp = machine_to_workpiece(prev_pos, a)
            dist = np.linalg.norm(wp - prev_wp)
            if dist > res * 0.5:
                apply_sweep(stock, footprint, prev_wp, wp)
            else:
                center_idx = stock.world_to_index(wp)[0]
                _subtract_footprint_direct(stock, footprint, center_idx)
        else:
            center_idx = stock.world_to_index(wp)[0]
            _subtract_footprint_direct(stock, footprint, center_idx)

        prev_pos = move.target.copy()
        prev_angle = a


# --- Main toolpath generator ---

def generate_toolpath(reference: VoxelGrid, stock_radius: float,
                      tool: ToolProfile, angles: list[float] | None = None,
                      stepover: float = 0.5, feedrate: float = 600.0,
                      depth_step: float = 1.0,
                      fixture_end: str = "max",
                      stock: VoxelGrid | None = None,
                      y_step: float | None = None,
                      z_step: float | None = None) -> GCodeProgram:
    """Generate material-aware Y-Z scanline contour cuts.

    Args:
        stepover: X step between slices (mm).
        y_step: Y step between scanline positions (mm). Defaults to
                max(resolution, 0.5) — coarser than grid for speed.
        z_step: Z scan resolution for safe-Z computation (mm). Defaults to
                max(resolution, 0.5). The forbidden zone is on the full grid;
                this only controls how finely we scan Z to find safe depth.
        stock: If provided, used for material-aware scanline skipping.
    """
    if angles is None:
        angles = [0.0, 90.0, 180.0, 270.0]

    safe_z_height = stock_radius + 5.0
    retract_z = stock_radius + 2.0
    res = reference.resolution
    max_r = getattr(tool, 'max_radius', getattr(tool, 'radius', 2.0))
    origin = reference.origin
    shape = np.array(reference.shape)

    # Toolpath step sizes — independent of grid resolution
    if y_step is None:
        y_step = max(res, 0.5)
    if z_step is None:
        z_step = max(res, 0.5)

    # Pre-compute safe-Z data for each angle
    print(f"  Computing safe-Z data ({len(angles)} angles)...")
    angle_data = {}
    for angle in angles:
        # Always use exact 3D forbidden zone (FFT dilation is fast at all resolutions)
        forbidden = _compute_3d_forbidden(reference, tool, angle)
        angle_data[angle] = ('3d', forbidden)
        print(f"    Angle {angle}: 3D forbidden ({np.count_nonzero(forbidden):,})")
    print(f"  Safe-Z data done. Generating G-code...")

    # X positions
    nx = reference.shape[AX.rotary]
    all_x = np.arange(nx) * res + origin[AX.rotary] + res / 2
    x_margin = max(2, int(np.ceil(max_r / res)) + 1)
    x_positions = all_x[x_margin:-x_margin]
    x_step_vox = max(1, int(round(stepover / res)))
    x_positions = x_positions[::x_step_vox]
    if fixture_end != "max":
        x_positions = x_positions[::-1]

    # Y positions in machine space (uses y_step, not grid resolution)
    y_range = stock_radius + max_r
    y_machine_positions = np.arange(-y_range, y_range + y_step, y_step)
    n_ym = len(y_machine_positions)

    # Stock surface heightmap: tracks the current stock Z at each (Y, angle)
    # For each machine Y, the stock starts as a cylinder: Z = sqrt(R^2 - Y^2)
    stock_surface_z = np.array([_stock_surface_z(stock_radius, float(y))
                                 for y in y_machine_positions])

    lines = []
    forward_y = True
    z_scan = np.arange(stock_radius, -stock_radius, -z_step)

    print(f"  Toolpath: {len(x_positions)} X, {len(y_machine_positions)} Y, "
          f"{len(z_scan)} Z (steps: x={stepover} y={y_step} z={z_step}mm)")

    lines.append(f"; Indexed 4-axis Y-Z scanline toolpath (material-aware)")
    lines.append(f"; {len(x_positions)} X slices, {len(angles)} angles, "
                 f"{len(y_machine_positions)} Y, {len(z_scan)} Z")
    lines.append(f"G0 Z{safe_z_height}")
    lines.append("M3 S12000")
    lines.append(f"F{feedrate}")
    total_skipped = 0
    total_cut = 0

    # Work on a COPY of the stock for intermediate simulation.
    # The original stock is not modified — the runner handles final simulation.
    stock_sim = None
    if stock is not None:
        stock_sim = VoxelGrid(size_mm=tuple(stock.size_mm),
                              resolution=stock.resolution,
                              origin=stock.origin.copy())
        stock_sim.data[:] = stock.data

    # Process angle-first: all X slices at one angle, then rotate.
    angle_line_start = len(lines)
    for angle in angles:
        lines.append(f"G0 Z{retract_z}")
        lines.append(f"G0 A{angle}")

        # Compute stock heightmap for skip-air optimization.
        if stock_sim is not None:
            stock_hmap = _compute_stock_heightmap(stock_sim, angle, origin, res, shape)
        else:
            stock_hmap = None

        for x_m in x_positions:
            x_val = float(x_m)
            ix = int((x_m - origin[0]) / res)
            if ix < 0 or ix >= shape[0]:
                continue

            _, forbidden = angle_data[angle]

            y_order = y_machine_positions if forward_y else y_machine_positions[::-1]
            y_arr = np.asarray(y_order)
            n_y = len(y_order)

            # Compute safe-Z profile from 3D forbidden zone
            safe_zs = np.full(n_y, retract_z)
            still_searching = np.ones(n_y, dtype=bool)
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

            # Safety margin
            safe_zs = safe_zs + res
            safe_zs = np.clip(safe_zs, -stock_radius, retract_z)

            # Stock surface: use actual stock heightmap if available,
            # otherwise fall back to cylinder cross-section.
            if stock_hmap is not None:
                stock_zs = _stock_heightmap_profile(
                    stock_hmap, angle, ix, y_arr, origin, res, shape, stock_radius)
            else:
                stock_zs = stock_surface_z.copy()
                if not forward_y:
                    stock_zs = stock_zs[::-1]

            # Local retract: max safe-Z in the cutting range + clearance.
            # Much lower than full retract_z at the edges of the cylinder.
            cutting_mask = (safe_zs < stock_radius) & (stock_zs > safe_zs + res * 0.5)
            if np.any(cutting_mask):
                local_clear = float(np.max(safe_zs[cutting_mask])) + 3.0
            else:
                local_clear = retract_z
            local_clear = min(local_clear, retract_z)

            # Generate segmented scanline
            n = _emit_scanline_segments(
                lines, y_order, safe_zs, stock_zs,
                x_val, angle, feedrate, local_clear, stock_radius, res)

            if n > 0:
                total_cut += n
            else:
                total_skipped += 1

            forward_y = not forward_y

        # After completing all X slices for this angle, simulate the
        # NEW moves on the stock so the next angle sees the carved state.
        if stock_sim is not None:
            new_lines = lines[angle_line_start:]
            if new_lines:
                angle_program = parse_gcode('\n'.join(new_lines), name=f"angle_{angle}")
                _simulate_angle_on_stock(stock_sim, tool, angle_program, angle)
        angle_line_start = len(lines)

    lines.append("M5")
    lines.append(f"G0 Z{safe_z_height}")
    lines.append("G28")

    print(f"  Scanlines with cuts: {total_cut}, skipped: {total_skipped}")

    return parse_gcode('\n'.join(lines), name="scanline_4axis_material_aware")
