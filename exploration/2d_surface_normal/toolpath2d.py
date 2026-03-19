"""Generate a 2D toolpath as G-code and simulate it.

1. Computes safe depth at each A-angle (avoids reference)
2. Outputs G-code (G0/G1 with Y, Z, A)
3. Feeds G-code into sim2d and renders the result

Usage: uv run python exploration/2d_surface_normal/toolpath2d.py
"""

import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent))
from sim2d import (
    Sim2D, make_scene, render_machine_view, OUTPUT,
    RESOLUTION, STOCK_RADIUS, tool_footprint_array, tool_half_width_mm,
)


def compute_safe_depth(reference, cy, cz, a_deg, tool_y_mm=0.0):
    """Compute the deepest Z the tool can go at this Y and A without hitting reference.

    Scans from outside (Z = stock_radius) inward (Z decreasing toward center).
    At each Z, checks if ANY pixel of the tool footprint overlaps reference material
    in the rotated frame.

    Returns safe Z in mm (positive = above center, larger = shallower).
    """
    h, w = reference.shape
    a_rad = np.radians(a_deg)
    cos_a = np.cos(a_rad)
    sin_a = np.sin(a_rad)

    footprint = tool_footprint_array()

    # Scan Z from outside inward
    for z_mm in np.arange(STOCK_RADIUS + 2, -STOCK_RADIUS - 2, -RESOLUTION):
        tip_my = cz + int(tool_y_mm / RESOLUTION)
        tip_mz = cy - int(z_mm / RESOLUTION)

        # Check if any footprint pixel overlaps reference
        hit = False
        for k in range(footprint.shape[0]):
            dy_pix = footprint[k, 0]
            dz_pix = footprint[k, 1]
            m_iz = tip_my + dy_pix
            m_iy = tip_mz - dz_pix

            # Machine → workpiece
            dy = m_iy - cy
            dz = m_iz - cz
            wiy = int(round(dy * cos_a - dz * sin_a + cy))
            wiz = int(round(dy * sin_a + dz * cos_a + cz))

            if 0 <= wiy < h and 0 <= wiz < w:
                if reference[wiy, wiz]:
                    hit = True
                    break

        if hit:
            return z_mm + 4 * RESOLUTION  # safety margin for sweep interpolation

    return -STOCK_RADIUS  # can go all the way through


def generate_gcode(reference, cy, cz, feedrate=600):
    """Generate G-code for one full revolution at Y=0.

    At each A-angle, plunge to the safe depth, then rotate.
    """
    lines = []
    lines.append("; 2D surface-normal toolpath")
    lines.append(f"; Resolution: {RESOLUTION}mm, Stock R: {STOCK_RADIUS}mm")
    lines.append(f"G0 Z{STOCK_RADIUS + 5:.1f}")  # retract
    lines.append("M3 S12000")
    lines.append(f"F{feedrate}")

    # Compute safe depth at each angle
    a_step = 2.0
    angles = np.arange(0, 360 + a_step, a_step)

    print(f"  Computing safe depth at {len(angles)} angles...")
    safe_z = []
    for a in angles:
        z = compute_safe_depth(reference, cy, cz, a, tool_y_mm=0.0)
        safe_z.append(z)
    safe_z = np.array(safe_z)

    print(f"  Safe Z range: {safe_z.min():.1f} to {safe_z.max():.1f} mm")

    # First: retract and position
    lines.append(f"G0 Y0.0 Z{STOCK_RADIUS + 3:.1f} A0.0")

    # Plunge to first safe depth
    lines.append(f"G1 Y0.0 Z{safe_z[0]:.2f} F{feedrate}")

    # Sweep: simultaneous Y, Z + A moves
    # For now Y stays at 0 (on centerline). TODO: move Y to follow surface.
    for i in range(1, len(angles)):
        a = angles[i]
        z = safe_z[i]
        lines.append(f"G1 Y0.0 Z{z:.2f} A{a:.1f} F{feedrate}")

    # Retract
    lines.append(f"G0 Z{STOCK_RADIUS + 5:.1f}")

    gcode = '\n'.join(lines)
    return gcode, angles, safe_z


def parse_and_simulate(gcode, stock, reference, cy, cz):
    """Parse G-code and feed it into the 2D simulator."""
    sim = Sim2D(stock, reference, cy, cz)
    frames = []

    current_y = 0.0
    current_z = STOCK_RADIUS + 5
    current_a = 0.0

    frame_every = 1  # capture every move

    for line_num, line in enumerate(gcode.strip().split('\n')):
        line = line.strip()
        if not line or line.startswith(';') or line.startswith('M') or line.startswith('F'):
            continue

        # Parse G0/G1
        is_rapid = line.startswith('G0')
        parts = line.split()

        y, z, a = current_y, current_z, current_a
        for part in parts[1:]:  # skip G0/G1
            if part.startswith('Y'):
                y = float(part[1:])
            elif part.startswith('Z'):
                z = float(part[1:])
            elif part.startswith('A'):
                a = float(part[1:])
            elif part.startswith('F'):
                pass  # ignore feedrate for sim

        # Execute the move
        removed = sim.step(y, z, a)

        current_y, current_z, current_a = y, z, a

        # Capture frame
        if line_num % frame_every == 0:
            frames.append(render_machine_view(sim))

    return sim, frames


def main():
    stock, reference, cy, cz = make_scene(x_index=65)
    initial_excess = int(np.sum((stock == 1) & (reference == 0)))
    print(f"Scene: to remove {initial_excess} pixels")

    # Generate G-code
    print("\nGenerating G-code...")
    gcode, angles, safe_z = generate_gcode(reference, cy, cz)

    # Save G-code
    gcode_path = OUTPUT / "toolpath2d.gcode"
    with open(gcode_path, 'w') as f:
        f.write(gcode)
    n_moves = sum(1 for l in gcode.split('\n') if l.startswith('G'))
    print(f"  -> {gcode_path} ({n_moves} moves)")

    # Simulate
    print("\nSimulating G-code...")
    sim, frames = parse_and_simulate(gcode, stock, reference, cy, cz)

    remaining = sim.remaining()
    overcut = sim.overcut_count()
    pct = (initial_excess - remaining) / initial_excess * 100
    print(f"  Result: {pct:.1f}% removed, {remaining} undercut, {overcut} overcut")

    # Save frames
    if frames:
        # Key frames as PNGs
        for i in [0, len(frames)//4, len(frames)//2, 3*len(frames)//4, len(frames)-1]:
            if i < len(frames):
                frames[i].save(OUTPUT / f"tp2d_frame_{i:03d}.png")

        # Final
        final = frames[-1]
        final.save(OUTPUT / "tp2d_final.png")
        print(f"  -> tp2d_final.png")

        # GIF
        frames_gif = frames + [frames[-1]] * 10
        frames_gif[0].save(OUTPUT / "tp2d.gif", save_all=True,
                           append_images=frames_gif[1:], duration=30, loop=0)
        print(f"  -> tp2d.gif ({len(frames_gif)} frames)")


if __name__ == "__main__":
    main()
