"""Continuous 4-axis toolpath for 2D cross-section.

Three strategies compared:
A) Baseline: Y=0, sweep A 0→360
B) Multi-Y: retract-plunge at multiple Y per angle
C) Continuous: Y sweep with smart retract

All use JIT-compiled safe_z computation for speed.

Usage: uv run python exploration/2d_surface_normal/toolpath_normal.py
"""

import numpy as np
from numba import njit
from pathlib import Path
import time

import sys
sys.path.insert(0, str(Path(__file__).parent))
from sim2d import (
    Sim2D, make_scene, render_machine_view, OUTPUT,
    RESOLUTION, STOCK_RADIUS, tool_footprint_array,
)


# --- JIT-compiled safe Z scan ---

@njit(cache=True)
def _safe_z_at_y_a(plan_ref, footprint, cy, cz, h, w,
                     y_mm, a_deg, res, stock_radius):
    """Find safe Z at (y_mm, a_deg) by scanning from outside inward.

    Returns safe_z in mm, or 999.0 if no material to cut.
    """
    a_rad = a_deg * (np.pi / 180.0)
    cos_a = np.cos(a_rad)
    sin_a = np.sin(a_rad)
    tip_my = cz + int(round(y_mm / res))

    if abs(y_mm) >= stock_radius:
        return 999.0
    stock_z = np.sqrt(stock_radius**2 - y_mm**2)

    n_fp = footprint.shape[0]

    z_start = stock_z + 2.0
    z_end = -stock_z - 2.0

    z_mm = z_start
    while z_mm > z_end:
        tip_mz = cy - int(round(z_mm / res))
        collision = False

        for i in range(n_fp):
            dy_pix = footprint[i, 0]
            dz_pix = footprint[i, 1]
            f_col = tip_my + dy_pix
            f_row = tip_mz - dz_pix
            fdy = f_row - cy
            fdz = f_col - cz
            wiy = int(round(fdy * cos_a - fdz * sin_a + cy))
            wiz = int(round(fdy * sin_a + fdz * cos_a + cz))
            if 0 <= wiy < h and 0 <= wiz < w:
                if plan_ref[wiy, wiz]:
                    collision = True
                    break

        if collision:
            safe_z = z_mm + 6 * res
            if safe_z < stock_z:
                return safe_z
            else:
                return 999.0

        z_mm -= res

    return -stock_z  # can go all the way


@njit(cache=True)
def _compute_all_safe_z(plan_ref, footprint, cy, cz, h, w,
                          y_positions, angles, res, stock_radius):
    """Precompute safe Z for all (Y, A) combinations.

    Returns 2D array: safe_z[angle_idx, y_idx].
    999.0 means nothing to cut at that position.
    """
    n_angles = len(angles)
    n_y = len(y_positions)
    result = np.full((n_angles, n_y), 999.0)

    for ai in range(n_angles):
        a_deg = angles[ai]
        for yi in range(n_y):
            y_mm = y_positions[yi]
            result[ai, yi] = _safe_z_at_y_a(
                plan_ref, footprint, cy, cz, h, w,
                y_mm, a_deg, res, stock_radius)
    return result


# --- Strategy A: Y=0 baseline ---

def strategy_a(safe_z_table, angles, y_positions):
    """Y=0 sweep. Pick the Y=0 column, sweep-safe across adjacent angles."""
    y0_idx = np.argmin(np.abs(y_positions))
    n_angles = len(angles)
    lines = ["; A: Y=0 sweep",
             f"G0 Z{STOCK_RADIUS + 5:.1f}", "F600",
             f"G0 Y0.0 Z{STOCK_RADIUS + 3:.1f} A0.0"]
    n = 0
    for ai, a_deg in enumerate(angles):
        z = safe_z_table[ai, y0_idx]
        for da in range(-2, 3):
            ni = (ai + da) % n_angles
            z = max(z, safe_z_table[ni, y0_idx])
        if z < 900:
            lines.append(f"G1 Y0.00 Z{z:.2f} A{a_deg:.1f} F600")
            n += 1
    lines.append(f"G0 Z{STOCK_RADIUS + 5:.1f}")
    print(f"  A: {n} cuts")
    return '\n'.join(lines)


# --- Strategy B: Multi-Y retract-plunge ---

def strategy_b(safe_z_table, angles, y_positions):
    """At each A, cut at multiple Y with retract between each.

    Safe Z takes the max (shallowest) of current and adjacent angles
    to account for interpolation sweep.
    """
    lines = ["; B: Multi-Y retract-plunge",
             f"G0 Z{STOCK_RADIUS + 5:.1f}", "F600",
             f"G0 Y0.0 Z{STOCK_RADIUS + 3:.1f} A0.0"]
    n = 0
    n_angles = len(angles)
    for ai, a_deg in enumerate(angles):
        for yi, y_mm in enumerate(y_positions):
            # Take max safe_z across this angle and ±2 neighbors (sweep safety)
            z = safe_z_table[ai, yi]
            for da in range(-2, 3):
                ni = (ai + da) % n_angles
                z = max(z, safe_z_table[ni, yi])
            if z < 900:
                lines.append(f"G1 Z{STOCK_RADIUS + 3:.1f} F600")
                lines.append(f"G1 Y{y_mm:.2f} A{a_deg:.1f} F600")
                lines.append(f"G1 Z{z:.2f} F600")
                n += 1
    lines.append(f"G0 Z{STOCK_RADIUS + 5:.1f}")
    print(f"  B: {n} cuts")
    return '\n'.join(lines)


# --- Strategy C: Continuous Y sweep ---

def strategy_c(safe_z_table, angles, y_positions):
    """Continuous Y+Z+A. At each A, sweep Y with smart retract.

    The tool follows the safe_z profile. When Z needs to rise
    significantly (blob in the way), retract over it.
    """
    lines = ["; C: Continuous Y sweep",
             f"G0 Z{STOCK_RADIUS + 5:.1f}", "F600",
             f"G0 Y0.0 Z{STOCK_RADIUS + 3:.1f} A0.0"]
    n = 0
    prev_z = STOCK_RADIUS + 3

    for ai, a_deg in enumerate(angles):
        # Collect valid (y, z) pairs at this angle
        cuts = []
        for yi, y_mm in enumerate(y_positions):
            z = safe_z_table[ai, yi]
            if z < 900:
                cuts.append((y_mm, z))

        if not cuts:
            continue

        for y_mm, z_mm in cuts:
            # If Z needs to jump up a lot, retract first
            if z_mm > prev_z + 1.0:
                retract_z = max(z_mm, prev_z) + 1.0
                lines.append(f"G1 Z{retract_z:.2f} F600")

            lines.append(f"G1 Y{y_mm:.2f} Z{z_mm:.2f} A{a_deg:.1f} F600")
            n += 1
            prev_z = z_mm

    lines.append(f"G0 Z{STOCK_RADIUS + 5:.1f}")
    print(f"  C: {n} cuts")
    return '\n'.join(lines)


# --- Simulation ---

def parse_and_simulate(gcode, stock, reference, cy, cz):
    sim = Sim2D(stock, reference, cy, cz)
    frames = []
    cur_y, cur_z, cur_a = 0.0, STOCK_RADIUS + 5, 0.0
    move_count = 0
    frame_every = 20

    for line in gcode.strip().split('\n'):
        line = line.strip()
        if not line or line.startswith(';') or line.startswith('M') or line.startswith('F'):
            continue
        parts = line.split()
        y, z, a = cur_y, cur_z, cur_a
        for p in parts[1:]:
            if p.startswith('Y'): y = float(p[1:])
            elif p.startswith('Z'): z = float(p[1:])
            elif p.startswith('A'): a = float(p[1:])
        sim.step(y, z, a)
        cur_y, cur_z, cur_a = y, z, a
        move_count += 1
        if move_count % frame_every == 0:
            frames.append(render_machine_view(sim))

    frames.append(render_machine_view(sim))
    return sim, frames


def run(name, gcode, stock, reference, cy, cz, excess):
    t0 = time.time()
    sim, frames = parse_and_simulate(gcode, stock, reference, cy, cz)
    dt = time.time() - t0
    rem = sim.remaining()
    oc = sim.overcut_count()
    pct = (excess - rem) / excess * 100
    moves = sum(1 for l in gcode.split('\n') if l.startswith('G'))
    print(f"  -> {pct:.1f}% removed, {rem} undercut, {oc} overcut, {moves} moves, {dt:.1f}s sim")

    tag = name.lower().replace(' ', '_')
    with open(OUTPUT / f"{tag}.gcode", 'w') as f:
        f.write(gcode)
    if frames:
        frames[-1].save(OUTPUT / f"{tag}_final.png")
        step = max(1, len(frames) // 150)
        gf = frames[::step] + [frames[-1]] * 10
        gf[0].save(OUTPUT / f"{tag}.gif", save_all=True,
                    append_images=gf[1:], duration=30, loop=0)
    return pct, rem, oc


def main():
    stock, reference, plan_ref, cy, cz = make_scene(n_blobs=4, blob_radius=3.0)
    excess = int(np.sum((stock == 1) & (reference == 0)))
    n_ref = int(np.sum(reference))
    print(f"Scene: {n_ref} ref, {excess} to remove\n")

    sim_init = Sim2D(stock, reference, cy, cz)
    render_machine_view(sim_init).save(OUTPUT / "scene_4blob.png")

    # Precompute safe Z table
    footprint = tool_footprint_array()
    h, w = plan_ref.shape
    a_step = 1.0
    y_step = 1.0
    angles = np.arange(0, 360, a_step)
    y_positions = np.arange(-STOCK_RADIUS + 1, STOCK_RADIUS, y_step)

    print(f"Precomputing safe Z: {len(angles)} angles x {len(y_positions)} Y...")
    t0 = time.time()
    safe_z_table = _compute_all_safe_z(
        plan_ref, footprint, cy, cz, h, w,
        y_positions, angles, RESOLUTION, STOCK_RADIUS)
    dt = time.time() - t0
    valid = np.sum(safe_z_table < 900)
    print(f"  Done in {dt:.1f}s, {valid} valid positions\n")

    results = {}

    print("=== A: Y=0 baseline ===")
    results['A'] = run("baseline", strategy_a(safe_z_table, angles, y_positions),
                       stock, reference, cy, cz, excess)

    print("\n=== B: Multi-Y retract-plunge ===")
    results['B'] = run("multi_y", strategy_b(safe_z_table, angles, y_positions),
                       stock, reference, cy, cz, excess)

    print("\n=== C: Continuous Y sweep ===")
    results['C'] = run("continuous", strategy_c(safe_z_table, angles, y_positions),
                       stock, reference, cy, cz, excess)

    print("\n=== Summary ===")
    for name, (pct, rem, oc) in results.items():
        print(f"  {name}: {pct:.1f}% removed, {rem} undercut, {oc} overcut")


if __name__ == "__main__":
    main()
