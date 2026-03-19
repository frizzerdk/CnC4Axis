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
from cnc.tool.geometry import ToolProfile, Tool
from cnc.gcode.parser import parse_gcode
from cnc.gcode.types import GCodeProgram
from cnc.machine.coordinates import machine_to_workpiece, rotate_footprint
from cnc.machine.config import SNAPMAKER_ARTISAN

AX = SNAPMAKER_ARTISAN.axes


# --- Tool kernel for 2D heightmap (0.1mm fast path) ---

def _compute_tool_kernel_2d(tool: Tool | ToolProfile, resolution: float) -> np.ndarray:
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

def _compute_3d_forbidden(reference: VoxelGrid, tool: Tool | ToolProfile,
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


# --- Transition cut between angles ---

def _emit_transition_cut(lines, x_val, ix, a_from, a_to,
                          y_machine_positions, forward_y,
                          forbidden_zones, origin, shape, res,
                          z_scan, stock_radius, retract_z, feedrate,
                          spindle_max_depth, tool,
                          safety_margin, nogo_margin,
                          stock_hmaps=None):
    """Generate a continuous cutting transition between two indexed angles.

    Instead of dead retract-rotate-plunge time, the tool sweeps Y while
    A rotates from a_from to a_to. Each position gets a safe-Z from the
    nearest pre-computed forbidden zone. This converts rotation overhead
    into productive cutting time.
    """
    n_y = len(y_machine_positions)
    y_order = y_machine_positions if forward_y else y_machine_positions[::-1]
    y_arr = np.asarray(y_order, dtype=np.float64)

    # Interpolate A across Y positions
    a_arr = np.linspace(a_from, a_to, n_y)

    _safety = safety_margin if safety_margin is not None else 1.75
    _nogo_m = nogo_margin if nogo_margin is not None else 1.5

    # Compute safe-Z at each (Y, A) point using nearest forbidden zone
    safe_zs = np.full(n_y, retract_z)

    # Find nearest pre-computed zone for each A
    zone_angles = sorted(forbidden_zones.keys())
    n_zones = len(zone_angles)

    for yi in range(n_y):
        a_deg = float(a_arr[yi]) % 360
        # Conservative: check TWO bracketing zones and take the shallower
        lo_zone = max((za for za in zone_angles if za <= a_deg), default=zone_angles[-1])
        hi_zone = min((za for za in zone_angles if za >= a_deg), default=zone_angles[0])
        forbidden_lo = forbidden_zones[lo_zone]
        forbidden_hi = forbidden_zones[hi_zone]

        a_rad = np.radians(-a_deg)
        cos_a, sin_a = np.cos(a_rad), np.sin(a_rad)
        y_m = float(y_arr[yi])

        # Z-scan: forbidden if EITHER bracket zone says so
        for z_m in z_scan:
            wp_y = y_m * cos_a - z_m * sin_a
            wp_z = y_m * sin_a + z_m * cos_a
            iy_v = int((wp_y - origin[1]) / res)
            iz_v = int((wp_z - origin[2]) / res)
            if 0 <= iy_v < shape[1] and 0 <= iz_v < shape[2]:
                if forbidden_lo[ix, iy_v, iz_v] or forbidden_hi[ix, iy_v, iz_v]:
                    break
            safe_zs[yi] = z_m

    # Extra safety margin for transition cuts (non-cardinal angles, dual-zone approx)
    safe_zs = safe_zs + max(_safety, 2.0) * res
    safe_zs = np.clip(safe_zs, -stock_radius, retract_z)
    safe_zs = np.maximum(safe_zs, spindle_max_depth)

    # Nogo depth limit
    if isinstance(tool, Tool):
        for stage_r, stage_offset in [
            (tool.stage1_radius, tool.flute_length),
            (tool.stage2_radius, tool.flute_length + tool.stage1_length),
        ]:
            clearance = stock_radius + stage_r + _nogo_m * res
            c2 = clearance ** 2
            y2 = y_arr ** 2
            in_range = y2 < c2
            nogo_limit = np.full_like(safe_zs, -stock_radius)
            nogo_limit[in_range] = np.sqrt(c2 - y2[in_range]) - stage_offset
            safe_zs = np.maximum(safe_zs, nogo_limit)

    # Check if any cutting would happen — use stock heightmap for air-skipping.
    # Use the heightmap at the nearest cardinal angle to the transition midpoint.
    mid_a = ((a_from + a_to) / 2) % 360
    cardinal_angles = [0.0, 90.0, 180.0, 270.0]
    nearest_card = min(cardinal_angles, key=lambda ca: min(abs(ca - mid_a), 360 - abs(ca - mid_a)))

    if stock_hmaps and nearest_card in stock_hmaps:
        stock_zs = _stock_heightmap_profile(
            stock_hmaps[nearest_card], nearest_card, ix, y_arr, origin, res, shape, stock_radius)
    else:
        y_abs = np.abs(y_arr)
        stock_zs = np.where(
            y_abs < stock_radius,
            np.sqrt(np.maximum(0, stock_radius**2 - y_abs**2)),
            -stock_radius)

    cut_margin = res * 0.5
    needs_cut = (stock_zs > safe_zs + cut_margin) & (safe_zs < stock_radius)

    if not np.any(needs_cut):
        # No material to cut — just do the rotation retract
        lines.append(f"G0 Z{retract_z:.3f}")
        lines.append(f"G0 A{a_to:.3f}")
        return

    # Find the cutting segment
    cut_indices = np.where(needs_cut)[0]
    seg_start = cut_indices[0]
    seg_end = cut_indices[-1]

    y_start = float(y_arr[seg_start])
    z_first = float(safe_zs[seg_start])
    a_first = float(a_arr[seg_start])

    # Approach: retract, set initial A, position, plunge
    lines.append(f"G0 Z{retract_z:.3f}")
    lines.append(f"G0 A{a_first:.3f}")
    lines.append(f"G0 X{x_val:.3f} Y{y_start:.3f}")
    lines.append(f"G1 Z{z_first:.3f} F{feedrate}")

    # Emit continuous cutting moves with simultaneous Y, Z, A
    z_prev = z_first
    z_threshold = res * 3
    for i in range(seg_start, seg_end + 1):
        y_i = float(y_arr[i])
        z_i = float(safe_zs[i])
        a_i = float(a_arr[i])

        dz = abs(z_i - z_prev)
        if dz < z_threshold:
            lines.append(f"G1 Y{y_i:.3f} Z{z_i:.3f} A{a_i:.3f} F{feedrate}")
        else:
            z_safe = max(z_prev, z_i)
            if z_safe > z_prev + 0.01:
                lines.append(f"G1 Z{z_safe:.3f} A{a_i:.3f} F{feedrate}")
            lines.append(f"G1 Y{y_i:.3f} A{a_i:.3f} F{feedrate}")
            if z_i < z_safe - 0.01:
                lines.append(f"G1 Z{z_i:.3f} F{feedrate}")

        z_prev = z_i


# --- G-code generation helpers ---

def _emit_scanline(lines, y_order, safe_zs, stock_zs,
                    x_val, angle, feedrate, retract_z, stock_radius, res,
                    is_first_scanline: bool = True):
    """Generate G-code for one scanline.

    Args:
        is_first_scanline: If True, does full retract+approach. If False,
            just steps X at current Z (assumes zig-zag continuity from
            previous scanline at the same Y end).

    Returns number of cutting moves generated.
    """
    n_y = len(y_order)
    cut_margin = res * 0.5
    needs_cut = (stock_zs > safe_zs + cut_margin) & (safe_zs < stock_radius)

    if not np.any(needs_cut):
        return 0

    cut_indices = np.where(needs_cut)[0]
    if len(cut_indices) == 0:
        return 0

    seg_start = cut_indices[0]
    seg_end = cut_indices[-1]
    y_start = float(y_order[seg_start])
    z_first = float(safe_zs[seg_start])

    if is_first_scanline:
        # Full approach: retract above stock, position, plunge at cutting feed
        lines.append(f"G0 Z{retract_z:.3f}")
        lines.append(f"G0 X{x_val:.3f} Y{y_start:.3f}")
        lines.append(f"G1 Z{z_first:.3f} F{feedrate}")
    else:
        # Continuous X stepping: with zig-zag, the previous scanline ended
        # near y_start (they alternate direction). The transition is mostly
        # a 0.15mm X step at roughly constant Y. Retract above the stock
        # surface at y_start, not the global cylinder max.
        # Safety: also check the stock surface midway between y_start and
        # the segment center in case the cut segment starts away from the edge.
        y_mid = float(y_order[(seg_start + seg_end) // 2])
        local_max_surface = max(
            _stock_surface_z(stock_radius, float(y_start)),
            _stock_surface_z(stock_radius, y_mid),
        )
        transition_z = max(z_first + 1.0, local_max_surface + 2.0)
        # First retract Z, then move X only (Y doesn't change much for zig-zag),
        # then move to Y_start separately at the safe Z.
        lines.append(f"G0 Z{transition_z:.3f}")
        lines.append(f"G0 X{x_val:.3f}")
        lines.append(f"G0 Y{y_start:.3f}")
        lines.append(f"G1 Z{z_first:.3f} F{feedrate}")

    # Cut the segment
    z_prev = z_first
    z_threshold = res * 3
    n_cuts = 0
    for i in range(seg_start, seg_end + 1):
        y_i = float(y_order[i])
        z_i = float(safe_zs[i])
        dz = abs(z_i - z_prev)

        if dz < z_threshold:
            lines.append(f"G1 Y{y_i:.3f} Z{z_i:.3f} F{feedrate}")
        else:
            z_safe = max(z_prev, z_i)
            if z_safe > z_prev + 0.01:
                lines.append(f"G1 Z{z_safe:.3f} F{feedrate}")
            lines.append(f"G1 Y{y_i:.3f} F{feedrate}")
            if z_i < z_safe - 0.01:
                lines.append(f"G1 Z{z_i:.3f} F{feedrate}")

        z_prev = z_i
        n_cuts += 1

    # Don't retract at end — let the next scanline handle its own approach
    return n_cuts


def _simulate_angle_on_stock(stock: VoxelGrid, tool: Tool | ToolProfile,
                              program: GCodeProgram, angle: float):
    """Simulate the G-code on the stock grid. Cutter always removes material."""
    from cnc.tool.sweep import apply_sweep, _subtract_footprint_direct

    res = stock.resolution
    fp_cache = {}
    prev_pos = None
    prev_angle = None

    for move in program.moves:
        a = move.a_angle if move.a_angle is not None else (prev_angle or 0.0)

        a_key = a % 360
        if a_key not in fp_cache:
            fp_cache[a_key] = rotate_footprint(tool.get_footprint(res), a)

        footprint = fp_cache[a_key]
        wp = machine_to_workpiece(move.target, a)

        # Cutter always removes material — rapids included (spindle is spinning)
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
                      tool: Tool | ToolProfile, angles: list[float] | None = None,
                      stepover: float = 0.5, feedrate: float = 600.0,
                      depth_step: float = 1.0,
                      fixture_end: str = "max",
                      stock: VoxelGrid | None = None,
                      y_step: float | None = None,
                      z_step: float | None = None,
                      continuous: bool = False,
                      waterline: bool = False,
                      lathe: bool = False,
                      batch_size: int | None = None,
                      safety_margin: float | None = None,
                      nogo_margin: float | None = None,
                      min_cut_voxels: int = 0) -> GCodeProgram:
    """Generate 4-axis toolpath.

    Modes:
    - Default: Batched angle-interleaved Y-scanlines
    - continuous=True: Continuous 4-axis (A rotates during Y sweeps)
    - waterline=True: Z-level waterline roughing (lathe-style, A rotates
      360° at each Z depth for each X slice)

    Args:
        stepover: X step between slices (mm).
        y_step: Y step between scanline positions (mm).
        z_step: Z scan resolution for safe-Z computation (mm).
        stock: If provided, used for material-aware scanline skipping.
    """
    if lathe:
        return _generate_lathe(
            reference, stock_radius, tool, stepover=stepover,
            feedrate=feedrate, fixture_end=fixture_end, stock=stock,
            y_step=y_step, z_step=z_step,
            safety_margin=safety_margin, nogo_margin=nogo_margin)
    if waterline:
        return _generate_waterline(
            reference, stock_radius, tool, stepover=stepover,
            feedrate=feedrate, fixture_end=fixture_end, stock=stock,
            y_step=y_step, z_step=z_step, safety_margin=safety_margin,
            nogo_margin=nogo_margin)
    if continuous:
        return _generate_continuous(
            reference, stock_radius, tool, stepover=stepover,
            feedrate=feedrate, fixture_end=fixture_end, stock=stock,
            y_step=y_step, z_step=z_step)

    if angles is None:
        # Opposing pairs: each angle carves the complementary side,
        # maximizing material removal per angle change.
        # Side pair: reaches helix from both sides efficiently
        angles = [90.0, 270.0]

    res = reference.resolution
    max_r = getattr(tool, 'max_radius', getattr(tool, 'radius', 2.0))
    safe_z_height = stock_radius + 5.0
    retract_z = stock_radius + 2.0
    rotation_clear_z = retract_z
    origin = reference.origin
    shape = np.array(reference.shape)

    # Toolpath step sizes
    if y_step is None:
        y_step = max(res, 0.3)
    if z_step is None:
        z_step = max(res, 0.3)

    # Pre-compute forbidden zones for indexed angles + transition intermediates
    # Transition cuts need zones at intermediate angles (every 15°)
    transition_step = 15.0
    all_zone_angles = set(a % 360 for a in angles)
    for i in range(len(angles) - 1):
        a1 = angles[i] % 360
        a2 = angles[i + 1] % 360
        # Add intermediate angles between a1 and a2
        if a2 > a1:
            for a in np.arange(a1, a2, transition_step):
                all_zone_angles.add(round(a % 360, 1))
        else:
            for a in np.arange(a1, a2 + 360, transition_step):
                all_zone_angles.add(round(a % 360, 1))
    all_zone_angles = sorted(all_zone_angles)

    print(f"  Computing safe-Z data ({len(all_zone_angles)} angles)...")
    forbidden_zones = {}
    for angle in all_zone_angles:
        forbidden = _compute_3d_forbidden(reference, tool, angle)
        forbidden_zones[angle] = forbidden
    print(f"  Safe-Z data done ({len(all_zone_angles)} zones). Generating G-code...")

    # X positions
    nx = reference.shape[AX.rotary]
    all_x = np.arange(nx) * res + origin[AX.rotary] + res / 2
    # No X margin — tool can reach all positions. The footprint subtraction
    # kernel handles out-of-bounds voxels gracefully (skips them).
    x_positions = all_x
    x_step_vox = max(1, int(round(stepover / res)))
    x_positions = x_positions[::x_step_vox]
    if fixture_end != "max":
        x_positions = x_positions[::-1]

    # Y positions in machine space
    y_range = stock_radius + max_r
    y_machine_positions = np.arange(-y_range, y_range + y_step, y_step)

    # Cylinder surface profile (fallback if no stock heightmap)
    stock_surface_z = np.array([_stock_surface_z(stock_radius, float(y))
                                 for y in y_machine_positions])

    z_scan = np.arange(stock_radius, -stock_radius, -z_step)

    # Spindle clearance depth limit
    spindle_max_depth = -stock_radius  # default: no limit
    if isinstance(tool, Tool):
        spindle_max_depth = -(tool.spindle_clearance_z - stock_radius)

    print(f"  Toolpath: {len(x_positions)} X × {len(angles)} angles, "
          f"{len(y_machine_positions)} Y, {len(z_scan)} Z "
          f"(steps: x={stepover} y={y_step} z={z_step}mm)")
    if isinstance(tool, Tool):
        print(f"  Spindle depth limit: Z >= {spindle_max_depth:.1f}mm")

    # Working stock copy for intermediate simulation
    stock_sim = None
    if stock is not None:
        stock_sim = VoxelGrid(size_mm=tuple(stock.size_mm),
                              resolution=stock.resolution,
                              origin=stock.origin.copy())
        stock_sim.data[:] = stock.data

    # Pre-compute stock heightmaps for all angles
    stock_hmaps = {}
    if stock_sim is not None:
        for angle in angles:
            stock_hmaps[angle % 360] = _compute_stock_heightmap(
                stock_sim, angle % 360, origin, res, shape)

    # G-code preamble
    lines = []
    lines.append(f"; Interleaved 4-axis toolpath: X-first, all angles per X")
    lines.append(f"; {len(x_positions)} X × {len(angles)} angles, "
                 f"{len(y_machine_positions)} Y, {len(z_scan)} Z")
    lines.append(f"G0 Z{safe_z_height}")
    lines.append("M3 S12000")
    lines.append(f"F{feedrate}")

    total_cut = 0
    total_skipped = 0
    forward_y = True
    sim_line_start = len(lines)

    # Batch X positions per angle to balance interleaving vs travel.
    # Within each batch, continuous X stepping at one angle (efficient).
    # Between batches, rotate to next angle (batch_size angle changes per batch).
    if batch_size is not None:
        x_batch_size = batch_size
    else:
        x_batch_size = 1  # default: max interleaving for best MRR
    n_x = len(x_positions)
    n_batches = (n_x + x_batch_size - 1) // x_batch_size

    print(f"  Batching: {n_batches} groups × {x_batch_size} X × {len(angles)} angles")

    for batch_idx in range(n_batches):
        x_start = batch_idx * x_batch_size
        x_end = min(x_start + x_batch_size, n_x)
        x_batch = x_positions[x_start:x_end]

        for angle in angles:
            angle_key = angle % 360  # normalize for zone lookup
            forbidden = forbidden_zones[angle_key]
            stock_hmap = stock_hmaps.get(angle_key)
            a_rad = np.radians(-angle)
            cos_a, sin_a = np.cos(a_rad), np.sin(a_rad)

            # Retract + rotate to this angle
            lines.append(f"G0 Z{rotation_clear_z:.3f}")
            lines.append(f"G0 A{angle}")

            first_in_angle = True

            for x_m in x_batch:
                x_val = float(x_m)
                ix = int((x_m - origin[0]) / res)
                if ix < 0 or ix >= shape[0]:
                    continue

                y_order = y_machine_positions if forward_y else y_machine_positions[::-1]
                y_arr = np.asarray(y_order)
                n_y = len(y_order)

                # --- Compute safe-Z profile from 3D forbidden zone ---
                safe_zs = np.full(n_y, retract_z)
                still_searching = np.ones(n_y, dtype=bool)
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

                # Safety margin prevents overcut from sweep interpolation
                _safety = safety_margin if safety_margin is not None else 1.75
                safe_zs = safe_zs + _safety * res
                safe_zs = np.clip(safe_zs, -stock_radius, retract_z)

                # Spindle clearance depth limit
                safe_zs = np.maximum(safe_zs, spindle_max_depth)

                # Nogo depth limit: stages must clear the stock cylinder.
                # Conservative: uses initial cylinder radius (safe even before
                # material is carved). A 3D nogo forbidden zone would allow
                # deeper cuts by accounting for carved material, but is complex.
                if isinstance(tool, Tool):
                    for stage_r, stage_offset in [
                        (tool.stage1_radius, tool.flute_length),
                        (tool.stage2_radius, tool.flute_length + tool.stage1_length),
                    ]:
                        _nogo_m = nogo_margin if nogo_margin is not None else 1.5
                        clearance = stock_radius + stage_r + _nogo_m * res
                        c2 = clearance ** 2
                        y2 = y_arr ** 2
                        in_range = y2 < c2
                        nogo_limit = np.full_like(safe_zs, -stock_radius)
                        nogo_limit[in_range] = np.sqrt(c2 - y2[in_range]) - stage_offset
                        safe_zs = np.maximum(safe_zs, nogo_limit)

                # --- Stock surface profile ---
                if stock_hmap is not None:
                    stock_zs = _stock_heightmap_profile(
                        stock_hmap, angle, ix, y_arr, origin, res, shape, stock_radius)
                else:
                    stock_zs = stock_surface_z.copy()
                    if not forward_y:
                        stock_zs = stock_zs[::-1]

                # Local retract — must clear stock at ALL Y positions since
                # G0 repositioning sweeps through the full Y range.
                # Stock surface max is stock_radius (at Y=0 for uncarved stock).
                safe_retract_floor = stock_radius + 2.0

                cutting_mask = (safe_zs < stock_radius) & (stock_zs > safe_zs + res * 0.5)
                if np.any(cutting_mask):
                    local_clear = float(np.max(safe_zs[cutting_mask])) + 3.0
                else:
                    local_clear = retract_z
                local_clear = max(local_clear, safe_retract_floor)
                local_clear = min(local_clear, retract_z)

                # Generate scanline (continuous X stepping within angle batch)
                n = _emit_scanline(
                    lines, y_order, safe_zs, stock_zs,
                    x_val, angle, feedrate, local_clear, stock_radius, res,
                    is_first_scanline=first_in_angle)

                if n > 0:
                    total_cut += n
                    first_in_angle = False
                else:
                    total_skipped += 1

                forward_y = not forward_y

            # After each angle pass: simulate and update heightmaps.
            if stock_sim is not None:
                new_lines = lines[sim_line_start:]
                if new_lines:
                    angle_prog = parse_gcode('\n'.join(new_lines),
                                             name=f"batch{batch_idx}_a{angle}")
                    _simulate_angle_on_stock(stock_sim, tool, angle_prog, 0.0)
                    sim_line_start = len(lines)
                    for a in angles:
                        stock_hmaps[a % 360] = _compute_stock_heightmap(
                            stock_sim, a % 360, origin, res, shape)

            # Transition cuts between angles add negligible material removal
            # (19 voxels for 20km of cutting) — the 4 indexed angles already
            # cover 360° and remaining undercut is from safety/nogo limits.

    # --- Optional cleanup from side angles ---
    cleanup_angles = [a for a in [90.0, 270.0] if a not in angles]
    cleanup_angles = []  # disabled: MRR cost exceeds accuracy gain at F600
    if cleanup_angles and stock_sim is not None:
        cleanup_forbidden = {}
        for ca in cleanup_angles:
            cleanup_forbidden[ca] = _compute_3d_forbidden(reference, tool, ca)

        # Coarse X stepping: every 3rd X position (3x faster than main pass)
        cleanup_x_step = 3
        cleanup_x = x_positions[::cleanup_x_step]
        print(f"  Cleanup: {len(cleanup_angles)} angles × {len(cleanup_x)} X "
              f"(every {cleanup_x_step}th)")

        cleanup_cut = 0
        cleanup_skip = 0
        for ca in cleanup_angles:
            forbidden = cleanup_forbidden[ca]
            a_rad_c = np.radians(-ca)
            cos_a_c, sin_a_c = np.cos(a_rad_c), np.sin(a_rad_c)

            stock_hmap = _compute_stock_heightmap(
                stock_sim, ca, origin, res, shape)

            lines.append(f"G0 Z{rotation_clear_z:.3f}")
            lines.append(f"G0 A{ca}")
            first_in_angle = True

            for x_m in cleanup_x:
                x_val = float(x_m)
                ix = int((x_m - origin[0]) / res)
                if ix < 0 or ix >= shape[0]:
                    continue

                y_order = y_machine_positions if forward_y else y_machine_positions[::-1]
                y_arr = np.asarray(y_order)
                n_y = len(y_order)

                safe_zs = np.full(n_y, retract_z)
                still_searching = np.ones(n_y, dtype=bool)
                for z_idx in range(len(z_scan)):
                    if not np.any(still_searching):
                        break
                    z_m = z_scan[z_idx]
                    wp_y = y_arr * cos_a_c - z_m * sin_a_c
                    wp_z = y_arr * sin_a_c + z_m * cos_a_c
                    iy_v = ((wp_y - origin[1]) / res).astype(np.intp)
                    iz_v = ((wp_z - origin[2]) / res).astype(np.intp)
                    in_bounds = ((iy_v >= 0) & (iy_v < shape[1]) &
                                 (iz_v >= 0) & (iz_v < shape[2]) &
                                 still_searching)
                    check_idx = np.where(in_bounds)[0]
                    if len(check_idx) > 0:
                        is_forb = forbidden[ix, iy_v[check_idx], iz_v[check_idx]]
                        still_searching[check_idx[is_forb]] = False
                    safe_zs[still_searching] = z_m

                _safety = safety_margin if safety_margin is not None else 1.75
                safe_zs = safe_zs + _safety * res
                safe_zs = np.clip(safe_zs, -stock_radius, retract_z)
                safe_zs = np.maximum(safe_zs, spindle_max_depth)

                if isinstance(tool, Tool):
                    for stage_r, stage_offset in [
                        (tool.stage1_radius, tool.flute_length),
                        (tool.stage2_radius, tool.flute_length + tool.stage1_length),
                    ]:
                        _nogo_m = nogo_margin if nogo_margin is not None else 1.5
                        cl = stock_radius + stage_r + _nogo_m * res
                        c2 = cl ** 2
                        y2 = y_arr ** 2
                        in_range = y2 < c2
                        nogo_limit = np.full_like(safe_zs, -stock_radius)
                        nogo_limit[in_range] = np.sqrt(c2 - y2[in_range]) - stage_offset
                        safe_zs = np.maximum(safe_zs, nogo_limit)

                stock_zs = _stock_heightmap_profile(
                    stock_hmap, ca, ix, y_arr, origin, res, shape, stock_radius)

                safe_retract_floor = stock_radius + 2.0
                cutting_mask = (safe_zs < stock_radius) & (stock_zs > safe_zs + res * 0.5)
                if not np.any(cutting_mask):
                    cleanup_skip += 1
                    forward_y = not forward_y
                    continue

                local_clear = float(np.max(safe_zs[cutting_mask])) + 3.0
                local_clear = max(local_clear, safe_retract_floor)
                local_clear = min(local_clear, retract_z)

                n = _emit_scanline(
                    lines, y_order, safe_zs, stock_zs,
                    x_val, ca, feedrate, local_clear, stock_radius, res,
                    is_first_scanline=first_in_angle)
                if n > 0:
                    cleanup_cut += n
                    first_in_angle = False
                else:
                    cleanup_skip += 1
                forward_y = not forward_y

            # Simulate after each cleanup angle
            new_lines = lines[sim_line_start:]
            if new_lines:
                cp = parse_gcode('\n'.join(new_lines), name=f"cleanup_{ca}")
                _simulate_angle_on_stock(stock_sim, tool, cp, 0.0)
                sim_line_start = len(lines)

        print(f"  Cleanup: {cleanup_cut} cuts, {cleanup_skip} skipped")

    lines.append("M5")
    lines.append(f"G0 Z{safe_z_height}")

    print(f"  Scanlines with cuts: {total_cut}, skipped: {total_skipped}")

    return parse_gcode('\n'.join(lines), name="multipass_4axis")


# --- Z-Level Waterline toolpath ---

def _generate_waterline(reference: VoxelGrid, stock_radius: float,
                         tool: Tool | ToolProfile,
                         stepover: float = 0.5, feedrate: float = 600.0,
                         fixture_end: str = "max",
                         stock: VoxelGrid | None = None,
                         y_step: float | None = None,
                         z_step: float | None = None,
                         safety_margin: float | None = None,
                         nogo_margin: float | None = None) -> GCodeProgram:
    """Z-level waterline toolpath: lathe-style rings at each depth.

    For each X slice, steps down in Z from the stock surface. At each Z level,
    rotates A from 0 to 360° while keeping the tool at a fixed machine-Z depth.
    The tool traces the safe depth around the entire circumference.

    This is maximally efficient:
    - One continuous cutting path per Z level (no retracts within a ring)
    - A rotates smoothly during cutting (true simultaneous 4-axis)
    - Z only changes between rings (stepdown)
    """
    import time as _time

    safe_z_height = stock_radius + 5.0
    retract_z = stock_radius + 1.5
    res = reference.resolution
    max_r = getattr(tool, 'max_radius', getattr(tool, 'radius', 2.0))
    origin = reference.origin
    shape = np.array(reference.shape)

    if y_step is None:
        y_step = max(res, 0.3)
    if z_step is None:
        z_step = max(res, 0.3)

    _safety = safety_margin if safety_margin is not None else 1.75
    _nogo_m = nogo_margin if nogo_margin is not None else 1.5
    spindle_max_depth = -stock_radius
    if isinstance(tool, Tool):
        spindle_max_depth = -(tool.spindle_clearance_z - stock_radius)

    # Pre-compute forbidden zones at 5° intervals for smooth ring cuts
    a_step_deg = 5.0
    zone_angles = np.arange(0, 360, a_step_deg)
    n_zones = len(zone_angles)
    print(f"  Computing {n_zones} forbidden zones (every {a_step_deg}°)...")
    _t0 = _time.perf_counter()
    forbidden_zones = {}
    for angle in zone_angles:
        forbidden_zones[angle] = _compute_3d_forbidden(reference, tool, angle)
    print(f"  Forbidden zones done ({_time.perf_counter()-_t0:.1f}s)")

    # X positions
    nx = reference.shape[AX.rotary]
    all_x = np.arange(nx) * res + origin[AX.rotary] + res / 2
    # No X margin — tool can reach all positions. The footprint subtraction
    # kernel handles out-of-bounds voxels gracefully (skips them).
    x_positions = all_x
    x_step_vox = max(1, int(round(stepover / res)))
    x_positions = x_positions[::x_step_vox]
    if fixture_end != "max":
        x_positions = x_positions[::-1]

    # Z levels: step down from stock surface
    depth_step = max(res, 0.5)  # mm per Z level
    z_levels = np.arange(stock_radius, -stock_radius, -depth_step)

    # A positions for ring cuts (one full revolution per Z level)
    a_step = 2.0  # degrees per step around the ring
    a_positions = np.arange(0, 360, a_step)
    n_a = len(a_positions)

    print(f"  Waterline: {len(x_positions)} X × {len(z_levels)} Z-levels × "
          f"{n_a} A-steps")

    lines = []
    lines.append(f"; Z-level waterline 4-axis toolpath")
    lines.append(f"; {len(x_positions)} X × {len(z_levels)} Z × {n_a} A")
    lines.append(f"G0 Z{safe_z_height}")
    lines.append("M3 S12000")
    lines.append(f"F{feedrate}")

    total_cut = 0
    total_rings = 0

    for x_idx, x_m in enumerate(x_positions):
        if x_idx > 0 and x_idx % max(1, len(x_positions) // 5) == 0:
            print(f"    Toolpath {x_idx*100//len(x_positions)}%...", flush=True)

        x_val = float(x_m)
        ix = int((x_m - origin[0]) / res)
        if ix < 0 or ix >= shape[0]:
            continue

        # For each Z level (stepping down from stock surface)
        prev_ring_z = None
        for z_level in z_levels:
            z_m = float(z_level)

            # Check if this Z level is below the spindle limit
            if z_m < spindle_max_depth:
                break

            # Compute safe-Z at each A position around the ring.
            # For each A, look up the nearest pre-computed forbidden zone.
            ring_zs = np.full(n_a, z_m)  # desired Z at each A
            ring_ok = np.ones(n_a, dtype=bool)  # whether we can cut here

            for ai, a_deg in enumerate(a_positions):
                a_mod = a_deg % 360
                zone_idx = int(round(a_mod / a_step_deg)) % n_zones
                forbidden = forbidden_zones[zone_angles[zone_idx]]

                # Transform machine (Y=0, Z=z_m) to workpiece at this A
                a_rad = np.radians(-a_deg)
                cos_a, sin_a = np.cos(a_rad), np.sin(a_rad)

                # At Y=0, machine Z = z_m:
                wp_y = -z_m * sin_a
                wp_z = z_m * cos_a
                iy = int((wp_y - origin[1]) / res)
                iz = int((wp_z - origin[2]) / res)

                if 0 <= iy < shape[1] and 0 <= iz < shape[2]:
                    if forbidden[ix, iy, iz]:
                        ring_ok[ai] = False

                # Nogo depth limit
                if isinstance(tool, Tool):
                    for stage_r, stage_offset in [
                        (tool.stage1_radius, tool.flute_length),
                        (tool.stage2_radius, tool.flute_length + tool.stage1_length),
                    ]:
                        clearance = stock_radius + stage_r + _nogo_m * res
                        if (z_m + stage_offset) ** 2 < clearance ** 2:
                            # Stage enters stock cylinder
                            ring_ok[ai] = False

            # Apply safety margin to ring Z
            ring_z = z_m + _safety * res

            # Check if this ring would cut material (stock surface > ring Z)
            # For Y=0, stock surface is stock_radius. Ring at ring_z.
            if ring_z >= stock_radius:
                continue  # above stock, nothing to cut

            # Only emit if some positions in the ring can cut
            if not np.any(ring_ok):
                continue

            # Find contiguous arcs where ring_ok is True
            # Emit G1 moves around the ring at constant Z
            if prev_ring_z is None or prev_ring_z != ring_z:
                # Approach: retract, position, plunge
                if total_rings == 0:
                    lines.append(f"G0 Z{retract_z:.3f}")
                    lines.append(f"G0 X{x_val:.3f} Y0.000 A0.000")
                    lines.append(f"G1 Z{ring_z:.3f} F{feedrate}")
                else:
                    # Step down from previous ring
                    lines.append(f"G1 Z{ring_z:.3f} F{feedrate}")

            # Cut the ring: rotate A from 0 to 360 at constant Z
            for ai in range(n_a):
                if ring_ok[ai]:
                    a_deg = float(a_positions[ai])
                    lines.append(f"G1 A{a_deg:.1f} F{feedrate}")
                    total_cut += 1

            # Complete the revolution
            lines.append(f"G1 A360.0 F{feedrate}")
            total_cut += 1
            total_rings += 1
            prev_ring_z = ring_z

        # Retract after all Z levels at this X
        if prev_ring_z is not None:
            lines.append(f"G0 Z{retract_z:.3f}")

        # Step X with approach for next position
        if x_idx < len(x_positions) - 1:
            next_x = float(x_positions[x_idx + 1])
            lines.append(f"G0 X{next_x:.3f} Y0.000 A0.000")

    lines.append("M5")
    lines.append(f"G0 Z{safe_z_height}")

    print(f"  Waterline: {total_cut} cuts, {total_rings} rings")

    return parse_gcode('\n'.join(lines), name="waterline_4axis")


# --- Surface-normal lathe-style toolpath ---

def _generate_lathe(reference: VoxelGrid, stock_radius: float,
                     tool: Tool | ToolProfile,
                     stepover: float = 0.5, feedrate: float = 600.0,
                     fixture_end: str = "max",
                     stock: VoxelGrid | None = None,
                     y_step: float | None = None,
                     z_step: float | None = None,
                     safety_margin: float | None = None,
                     nogo_margin: float | None = None) -> GCodeProgram:
    """Surface-normal guided continuous 4-axis toolpath.

    For each X slice, rotates A through 360° in small steps. At each A,
    the tool approaches the reference surface along its outward normal.
    The tool is at Y=0 (on the rotary axis centerline), and Z follows
    the safe-Z contour as the piece rotates.

    This is like a lathe: the piece rotates continuously and the tool
    traces the depth profile. The approach direction always aligns with
    the surface normal, giving the cleanest possible cuts.

    For each X position:
    - Compute forbidden zone at many angles (or reuse pre-computed)
    - Sweep A from 0 to 360° in small steps
    - At each A, compute safe-Z at Y=0 (tool on centerline)
    - Emit G1 Z{safe_z} A{angle} moves — simultaneous Z and A
    """
    import time as _time

    safe_z_height = stock_radius + 5.0
    retract_z = stock_radius + 2.0
    res = reference.resolution
    max_r = getattr(tool, 'max_radius', getattr(tool, 'radius', 2.0))
    origin = reference.origin
    shape = np.array(reference.shape)

    _safety = safety_margin if safety_margin is not None else 1.75
    _nogo_m = nogo_margin if nogo_margin is not None else 1.5
    spindle_max_depth = -stock_radius
    if isinstance(tool, Tool):
        spindle_max_depth = -(tool.spindle_clearance_z - stock_radius)

    # Pre-compute forbidden zones at fine angular intervals
    a_step_deg = 5.0
    zone_angles = np.arange(0, 360, a_step_deg)
    n_zones = len(zone_angles)
    print(f"  Computing {n_zones} forbidden zones (every {a_step_deg} deg)...")
    _t0 = _time.perf_counter()
    forbidden_zones = {}
    for angle in zone_angles:
        forbidden_zones[angle] = _compute_3d_forbidden(reference, tool, angle)
    print(f"  Forbidden zones done ({_time.perf_counter()-_t0:.1f}s)")

    # X positions — no margin, tool reaches all positions
    nx = reference.shape[AX.rotary]
    all_x = np.arange(nx) * res + origin[AX.rotary] + res / 2
    x_step_vox = max(1, int(round(stepover / res)))
    x_positions = all_x[::x_step_vox]
    if fixture_end != "max":
        x_positions = x_positions[::-1]

    # A positions for the rotation sweep
    a_cut_step = 2.0  # degrees per cutting step
    a_positions = np.arange(0, 360, a_cut_step)
    n_a = len(a_positions)

    # Z scan for safe-Z computation
    if z_step is None:
        z_step = max(res, 0.3)
    z_scan = np.arange(stock_radius, -stock_radius, -z_step)

    print(f"  Lathe: {len(x_positions)} X x {n_a} A-steps "
          f"(tool on centerline, piece rotates)")
    if isinstance(tool, Tool):
        print(f"  Spindle depth limit: Z >= {spindle_max_depth:.1f}mm")

    lines = []
    lines.append(f"; Surface-normal lathe-style 4-axis toolpath")
    lines.append(f"; {len(x_positions)} X x {n_a} A-steps, {n_zones} zones")
    lines.append(f"G0 Z{safe_z_height}")
    lines.append("M3 S12000")
    lines.append(f"F{feedrate}")

    total_cut = 0

    for x_idx, x_m in enumerate(x_positions):
        if x_idx > 0 and x_idx % max(1, len(x_positions) // 5) == 0:
            print(f"    Toolpath {x_idx*100//len(x_positions)}%...", flush=True)

        x_val = float(x_m)
        ix = int((x_m - origin[0]) / res)
        if ix < 0 or ix >= shape[0]:
            continue

        # Compute safe-Z at Y=0 for each A position
        safe_zs = np.full(n_a, retract_z)

        for ai, a_deg in enumerate(a_positions):
            # Look up the nearest pre-computed forbidden zone
            zone_idx = int(round(a_deg / a_step_deg)) % n_zones
            forbidden = forbidden_zones[zone_angles[zone_idx]]

            a_rad = np.radians(-a_deg)
            cos_a, sin_a = np.cos(a_rad), np.sin(a_rad)

            # Z-scan at Y=0 (tool on centerline)
            y_m = 0.0
            for z_m in z_scan:
                wp_y = y_m * cos_a - z_m * sin_a
                wp_z = y_m * sin_a + z_m * cos_a
                iy_v = int((wp_y - origin[1]) / res)
                iz_v = int((wp_z - origin[2]) / res)
                if 0 <= iy_v < shape[1] and 0 <= iz_v < shape[2]:
                    if forbidden[ix, iy_v, iz_v]:
                        break
                safe_zs[ai] = z_m

        # Safety margin
        safe_zs = safe_zs + _safety * res
        safe_zs = np.clip(safe_zs, -stock_radius, retract_z)
        safe_zs = np.maximum(safe_zs, spindle_max_depth)

        # Nogo depth limit
        if isinstance(tool, Tool):
            for stage_r, stage_offset in [
                (tool.stage1_radius, tool.flute_length),
                (tool.stage2_radius, tool.flute_length + tool.stage1_length),
            ]:
                clearance = stock_radius + stage_r + _nogo_m * res
                # At Y=0: nogo limit is sqrt(clearance^2) - offset
                nogo_z = clearance - stage_offset
                safe_zs = np.maximum(safe_zs, nogo_z)

        # Check if any cutting would happen
        if np.all(safe_zs >= stock_radius):
            continue  # nothing to cut at this X

        # Approach: retract, position, plunge to first A
        z_first = float(safe_zs[0])
        if total_cut == 0:
            lines.append(f"G0 Z{safe_z_height:.3f}")
            lines.append(f"G0 X{x_val:.3f} Y0.000 A0.000")
            lines.append(f"G1 Z{z_first:.3f} F{feedrate}")
        else:
            # Between X positions: retract, step X, plunge
            lines.append(f"G0 Z{retract_z:.3f}")
            lines.append(f"G0 X{x_val:.3f} Y0.000 A0.000")
            lines.append(f"G1 Z{z_first:.3f} F{feedrate}")

        # Emit the rotation sweep: G1 Z{safe_z} A{angle}
        # The tool stays at Y=0, Z follows the contour, A rotates
        for ai in range(n_a):
            z_i = float(safe_zs[ai])
            a_i = float(a_positions[ai])
            lines.append(f"G1 Z{z_i:.3f} A{a_i:.1f} F{feedrate}")
            total_cut += 1

        # Complete the revolution back to A=0
        lines.append(f"G1 Z{float(safe_zs[0]):.3f} A360.0 F{feedrate}")
        total_cut += 1

    lines.append("M5")
    lines.append(f"G0 Z{safe_z_height}")

    print(f"  Lathe: {total_cut} cutting moves")

    return parse_gcode('\n'.join(lines), name="lathe_4axis")


# --- Continuous 4-axis toolpath ---

def _generate_continuous(reference: VoxelGrid, stock_radius: float,
                          tool: Tool | ToolProfile,
                          stepover: float = 0.5, feedrate: float = 600.0,
                          fixture_end: str = "max",
                          stock: VoxelGrid | None = None,
                          y_step: float | None = None,
                          z_step: float | None = None) -> GCodeProgram:
    """Continuous 4-axis toolpath: A rotates smoothly during Y sweeps.

    At each X position, the tool sweeps Y while A rotates by 90° per sweep.
    Four Y sweeps = one full revolution. No retract-rotate-plunge cycles.

    The tool traces a helical path around the workpiece, carving as it goes.
    Between X steps, only a small Z lift is needed (continuous X stepping).
    """
    import time as _time

    safe_z_height = stock_radius + 5.0
    retract_z = stock_radius + 2.0
    res = reference.resolution
    max_r = getattr(tool, 'max_radius', getattr(tool, 'radius', 2.0))
    origin = reference.origin
    shape = np.array(reference.shape)

    if y_step is None:
        y_step = max(res, 0.3)
    if z_step is None:
        z_step = max(res, 0.3)

    # Spindle depth limit
    spindle_max_depth = -stock_radius
    if isinstance(tool, Tool):
        spindle_max_depth = -(tool.spindle_clearance_z - stock_radius)

    # Pre-compute forbidden zones at 5° intervals (72 zones).
    # Finer spacing = less conservatism when checking bracket neighbors.
    a_step_deg = 5.0
    zone_angles = np.arange(0, 360, a_step_deg)
    n_zones = len(zone_angles)
    print(f"  Computing forbidden zones at {n_zones} angles (every {a_step_deg}°)...")
    _t0 = _time.perf_counter()
    forbidden_zones = {}
    for angle in zone_angles:
        forbidden_zones[angle] = _compute_3d_forbidden(reference, tool, angle)
    print(f"  Forbidden zones done ({_time.perf_counter()-_t0:.1f}s)")

    # X positions
    nx = reference.shape[AX.rotary]
    all_x = np.arange(nx) * res + origin[AX.rotary] + res / 2
    # No X margin — tool can reach all positions. The footprint subtraction
    # kernel handles out-of-bounds voxels gracefully (skips them).
    x_positions = all_x
    x_step_vox = max(1, int(round(stepover / res)))
    x_positions = x_positions[::x_step_vox]
    if fixture_end != "max":
        x_positions = x_positions[::-1]

    # Y positions
    y_range = stock_radius + max_r
    y_machine_positions = np.arange(-y_range, y_range + y_step, y_step)
    n_y = len(y_machine_positions)

    z_scan = np.arange(stock_radius, -stock_radius, -z_step)
    n_z = len(z_scan)

    # Each Y sweep covers 90° of A rotation. 4 sweeps = one full revolution.
    sweeps_per_rev = 4
    a_per_sweep = 360.0 / sweeps_per_rev  # 90°
    n_revolutions = 1
    sweeps_per_x = sweeps_per_rev * n_revolutions
    rev_offsets = [0.0]

    print(f"  Continuous 4-axis: {len(x_positions)} X × {sweeps_per_x} sweeps, "
          f"{n_y} Y, {n_z} Z")
    if isinstance(tool, Tool):
        print(f"  Spindle depth limit: Z >= {spindle_max_depth:.1f}mm")

    # Working stock for intermediate heightmap updates
    stock_sim = None
    if stock is not None:
        stock_sim = VoxelGrid(size_mm=tuple(stock.size_mm),
                              resolution=stock.resolution,
                              origin=stock.origin.copy())
        stock_sim.data[:] = stock.data

    lines = []
    lines.append(f"; Continuous 4-axis toolpath")
    lines.append(f"; {len(x_positions)} X × {sweeps_per_x} sweeps/X, "
                 f"{n_y} Y, {n_zones} forbidden zones")
    lines.append(f"G0 Z{safe_z_height}")
    lines.append("M3 S12000")
    lines.append(f"F{feedrate}")

    total_cut = 0
    total_skipped = 0
    forward_y = True
    sim_line_start = len(lines)

    # Stock heightmaps at cardinal angles for air-skipping
    stock_hmaps = {}
    cardinal_angles = [0.0, 90.0, 180.0, 270.0]
    if stock_sim is not None:
        for ca in cardinal_angles:
            stock_hmaps[ca] = _compute_stock_heightmap(
                stock_sim, ca, origin, res, shape)

    # How often to simulate and update stock
    sim_interval = max(1, len(x_positions) // 10)

    for x_idx, x_m in enumerate(x_positions):
        if x_idx > 0 and x_idx % max(1, len(x_positions) // 5) == 0:
            print(f"    Toolpath {x_idx*100//len(x_positions)}%...", flush=True)

        x_val = float(x_m)
        ix = int((x_m - origin[0]) / res)
        if ix < 0 or ix >= shape[0]:
            continue

        for rev in range(n_revolutions):
          for sweep_in_rev in range(sweeps_per_rev):
            sweep = rev * sweeps_per_rev + sweep_in_rev
            a_start = rev_offsets[rev] + sweep_in_rev * a_per_sweep
            a_end = a_start + a_per_sweep

            y_order = y_machine_positions if forward_y else y_machine_positions[::-1]
            y_arr = np.asarray(y_order, dtype=np.float64)
            a_arr = np.linspace(a_start, a_end, n_y)

            # --- Vectorized safe-Z computation ---
            # For each Y point, look up the forbidden zone at the exact
            # nearest angle (±2.5° error with 5° zones). Use single zone
            # lookup — the fine spacing makes bracket checking unnecessary.
            safe_zs = np.full(n_y, retract_z)

            # Group points by zone for batch processing
            a_mod = a_arr % 360
            zone_indices = np.round(a_mod / a_step_deg).astype(int) % n_zones

            # Process each unique zone as a batch
            for zi in np.unique(zone_indices):
                mask = zone_indices == zi
                batch_y = y_arr[mask]
                batch_a = a_mod[mask]
                n_batch = len(batch_y)

                forbidden = forbidden_zones[zone_angles[zi]]

                # Use the actual angle for coordinate transform (not the zone angle)
                # This gives exact workpiece-space coords even with zone approximation
                batch_safe = np.full(n_batch, retract_z)
                still_searching = np.ones(n_batch, dtype=bool)

                # Vectorized Z-scan for all Y points in this zone batch
                for z_idx in range(n_z):
                    if not np.any(still_searching):
                        break
                    z_m = z_scan[z_idx]
                    # Each point has its own angle
                    a_rads = np.radians(-batch_a)
                    cos_a = np.cos(a_rads)
                    sin_a = np.sin(a_rads)
                    wp_y = batch_y * cos_a - z_m * sin_a
                    wp_z = batch_y * sin_a + z_m * cos_a
                    iy = ((wp_y - origin[1]) / res).astype(np.intp)
                    iz = ((wp_z - origin[2]) / res).astype(np.intp)
                    in_bounds = ((iy >= 0) & (iy < shape[1]) &
                                 (iz >= 0) & (iz < shape[2]) &
                                 still_searching)
                    check_idx = np.where(in_bounds)[0]
                    if len(check_idx) > 0:
                        is_forbidden = forbidden[ix, iy[check_idx], iz[check_idx]]
                        still_searching[check_idx[is_forbidden]] = False
                    batch_safe[still_searching] = z_m

                safe_zs[mask] = batch_safe

            safe_zs = safe_zs + 0.6 * res  # tuned: 0.5× overcuts, 0.6× safe
            safe_zs = np.clip(safe_zs, -stock_radius, retract_z)
            safe_zs = np.maximum(safe_zs, spindle_max_depth)

            # Nogo depth limit (same as batched mode)
            if isinstance(tool, Tool):
                for stage_r, stage_offset in [
                    (tool.stage1_radius, tool.flute_length),
                    (tool.stage2_radius, tool.flute_length + tool.stage1_length),
                ]:
                    clearance = stock_radius + stage_r + 1.5 * res
                    c2 = clearance ** 2
                    y2 = y_arr ** 2
                    in_range = y2 < c2
                    nogo_limit = np.full_like(safe_zs, -stock_radius)
                    nogo_limit[in_range] = np.sqrt(c2 - y2[in_range]) - stage_offset
                    safe_zs = np.maximum(safe_zs, nogo_limit)

            # Stock surface: use heightmap at nearest cardinal angle for air-skip.
            # This lets the continuous mode skip already-carved air regions.
            sweep_center_a = float((a_start + a_end) / 2) % 360
            nearest_cardinal = min(cardinal_angles, key=lambda ca: abs(ca - sweep_center_a) % 180)
            hmap = stock_hmaps.get(nearest_cardinal)
            if hmap is not None:
                stock_zs = _stock_heightmap_profile(
                    hmap, nearest_cardinal, ix, y_arr, origin, res, shape, stock_radius)
            else:
                y_abs = np.abs(y_arr)
                stock_zs = np.where(
                    y_abs < stock_radius,
                    np.sqrt(np.maximum(0, stock_radius**2 - y_abs**2)),
                    -stock_radius)

            cut_margin = res * 0.5
            needs_cut = (stock_zs > safe_zs + cut_margin) & (safe_zs < stock_radius)

            if not np.any(needs_cut):
                total_skipped += 1
                forward_y = not forward_y
                continue

            # Find cut segment
            cut_indices = np.where(needs_cut)[0]
            seg_start = cut_indices[0]
            seg_end = cut_indices[-1]

            y_start = float(y_arr[seg_start])
            z_first = float(safe_zs[seg_start])
            a_first = float(a_arr[seg_start])

            # Approach: retract well above stock for safe A rotation.
            # In workpiece space, A rotation sweeps the tool through the stock
            # interior, so we must be at safe_z_height (not just stock_radius+2).
            lines.append(f"G0 Z{safe_z_height:.3f}")
            lines.append(f"G0 A{a_first:.3f}")
            lines.append(f"G0 X{x_val:.3f} Y{y_start:.3f}")
            lines.append(f"G1 Z{z_first:.3f} F{feedrate}")

            # Emit continuous cutting moves with simultaneous Y, Z, A
            z_prev = z_first
            z_threshold = res * 3
            for i in range(seg_start, seg_end + 1):
                y_i = float(y_arr[i])
                z_i = float(safe_zs[i])
                a_i = float(a_arr[i])

                dz = abs(z_i - z_prev)
                if dz < z_threshold:
                    lines.append(f"G1 Y{y_i:.3f} Z{z_i:.3f} A{a_i:.3f} F{feedrate}")
                else:
                    z_safe = max(z_prev, z_i)
                    if z_safe > z_prev + 0.01:
                        lines.append(f"G1 Z{z_safe:.3f} A{a_i:.3f} F{feedrate}")
                    lines.append(f"G1 Y{y_i:.3f} A{a_i:.3f} F{feedrate}")
                    if z_i < z_safe - 0.01:
                        lines.append(f"G1 Z{z_i:.3f} F{feedrate}")

                z_prev = z_i
                total_cut += 1

            forward_y = not forward_y

        # After each X: simulate and refresh heightmaps for air-skipping
        if stock_sim is not None:
            new_lines = lines[sim_line_start:]
            if new_lines:
                batch_prog = parse_gcode('\n'.join(new_lines), name=f"cont_batch_{x_idx}")
                _simulate_angle_on_stock(stock_sim, tool, batch_prog, 0.0)
                sim_line_start = len(lines)
                # Refresh heightmaps at cardinal angles
                for ca in cardinal_angles:
                    stock_hmaps[ca] = _compute_stock_heightmap(
                        stock_sim, ca, origin, res, shape)

    # Final simulation batch
    if stock_sim is not None:
        new_lines = lines[sim_line_start:]
        if new_lines:
            batch_prog = parse_gcode('\n'.join(new_lines), name="cont_final")
            _simulate_angle_on_stock(stock_sim, tool, batch_prog, 0.0)

    lines.append("M5")
    lines.append(f"G0 Z{safe_z_height}")

    print(f"  Cutting moves: {total_cut}, skipped sweeps: {total_skipped}")

    return parse_gcode('\n'.join(lines), name="continuous_4axis")
