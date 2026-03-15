"""Generate G-code for common machining patterns."""

import numpy as np

from cnc.gcode.types import GCodeProgram
from cnc.gcode.parser import parse_gcode


def facing_pass(x_range: tuple[float, float],
                y_range: tuple[float, float],
                z_surface: float,
                z_cut: float,
                stepover: float = 2.0,
                feedrate: float = 600.0,
                safe_z: float = 5.0,
                a_angle: float = 0.0) -> GCodeProgram:
    """Generate G-code for a simple facing/surfacing pass.

    Zig-zag pattern along X, stepping over in Y.
    """
    lines = []
    lines.append("; Facing pass")
    lines.append(f"; X: {x_range[0]} to {x_range[1]}")
    lines.append(f"; Y: {y_range[0]} to {y_range[1]}")
    lines.append(f"; Z surface: {z_surface}, cut to: {z_cut}")
    lines.append(f"G0 Z{safe_z}")
    lines.append(f"G0 A{a_angle}")
    lines.append("M3 S12000")  # spindle on
    lines.append(f"F{feedrate}")

    y_positions = np.arange(y_range[0], y_range[1] + stepover * 0.5, stepover)
    forward = True

    for y in y_positions:
        x_start, x_end = (x_range[0], x_range[1]) if forward else (x_range[1], x_range[0])

        # Rapid to start of row
        lines.append(f"G0 X{x_start:.3f} Y{y:.3f}")
        # Plunge to cut depth
        lines.append(f"G1 Z{z_cut:.3f} F{feedrate/2}")
        # Cut across
        lines.append(f"G1 X{x_end:.3f} F{feedrate}")
        # Retract
        lines.append(f"G0 Z{safe_z}")

        forward = not forward

    lines.append("M5")  # spindle off
    lines.append(f"G0 Z{safe_z}")
    lines.append("G28")

    return parse_gcode('\n'.join(lines), name="facing_pass")


def rotary_facing(x_range: tuple[float, float],
                  y_range: tuple[float, float],
                  z_surface: float,
                  z_cut: float,
                  angles: list[float] | None = None,
                  stepover: float = 2.0,
                  feedrate: float = 600.0,
                  safe_z: float = 5.0,
                  depth_per_pass: float | None = None,
                  stock_radius: float | None = None) -> GCodeProgram:
    """Generate G-code for indexed rotary facing — cut at multiple A-axis angles.

    If depth_per_pass is set, takes multiple progressive passes at each angle.
    If stock_radius is set, the Y range narrows at each depth to follow the
    cylindrical surface — wider at the top, tapering toward the center.

    Args:
        z_surface: Top of stock (tool reference when not cutting).
        z_cut: Final target depth.
        depth_per_pass: Max depth per pass. None = single pass to z_cut.
        stock_radius: Cylinder radius. When set, Y range follows the surface
                      profile: half_width = sqrt(R² - (R-depth)²).
    """
    if angles is None:
        angles = [0, 90, 180, 270]

    total_depth = z_surface - z_cut
    if depth_per_pass and depth_per_pass < total_depth:
        n_passes = int(np.ceil(total_depth / depth_per_pass))
        z_levels = [z_surface - (i + 1) * depth_per_pass for i in range(n_passes)]
        z_levels[-1] = z_cut  # ensure we hit the exact final depth
    else:
        z_levels = [z_cut]

    lines = []
    lines.append(f"; Indexed rotary facing — {len(z_levels)} depth pass(es)")
    lines.append(f"G0 Z{safe_z}")
    lines.append("M3 S12000")
    lines.append(f"F{feedrate}")

    for angle in angles:
        for pass_idx, z in enumerate(z_levels):
            depth = z_surface - z

            # Compute Y range for this depth
            if stock_radius is not None and depth > 0:
                # Chord half-width at this depth into a cylinder
                r = stock_radius
                half_width = np.sqrt(max(0, r * r - (r - depth) ** 2))
                y_lo = max(y_range[0], -half_width)
                y_hi = min(y_range[1], half_width)
            else:
                y_lo, y_hi = y_range

            if y_lo >= y_hi:
                continue

            lines.append(f"; --- A={angle} pass {pass_idx+1}/{len(z_levels)} "
                         f"depth={depth:.1f}mm Y=[{y_lo:.1f}, {y_hi:.1f}] ---")
            lines.append(f"G0 Z{safe_z}")
            lines.append(f"G0 A{angle}")

            y_positions = np.arange(y_lo, y_hi + stepover * 0.5, stepover)
            forward = True

            for y in y_positions:
                x_start, x_end = (x_range[0], x_range[1]) if forward else (x_range[1], x_range[0])
                lines.append(f"G0 X{x_start:.3f} Y{y:.3f}")
                lines.append(f"G1 Z{z:.3f} F{feedrate/2}")
                lines.append(f"G1 X{x_end:.3f} F{feedrate}")
                lines.append(f"G0 Z{safe_z}")
                forward = not forward

    lines.append("M5")
    lines.append(f"G0 Z{safe_z}")
    lines.append("G28")

    return parse_gcode('\n'.join(lines), name="rotary_facing")


def v_facing(x_range: tuple[float, float],
             z_surface: float,
             z_depths: list[float],
             y_positions: list[float] | None = None,
             stepover: float = 2.0,
             feedrate: float = 600.0,
             safe_z: float = 5.0,
             a_angle: float = 0.0) -> GCodeProgram:
    """Generate G-code for a V-shaped facing pass — each Y row at a different Z.

    The z_depths list gives the Z coordinate for each row. Rows are spaced
    by stepover, centered around Y=0. This creates a V or triangle profile
    for stress-testing the simulation at varying depths.

    Example: z_depths=[0, -1, -2, -3, -2, -1, 0] makes a V-groove.

    Args:
        x_range: X travel range.
        z_surface: Z level of the stock surface (for safe retract reference).
        z_depths: Z coordinate for each row (absolute, not relative).
        y_positions: Explicit Y positions. If None, centered around 0 with stepover.
        feedrate: Cutting feed rate mm/min.
        a_angle: A-axis angle.
    """
    n = len(z_depths)
    if y_positions is None:
        half = (n - 1) * stepover / 2.0
        y_positions = [round(-half + i * stepover, 3) for i in range(n)]

    # Retract just above the surface between rows, full safe_z only at start/end
    retract_z = z_surface + 2.0

    lines = []
    lines.append(f"; V-facing pass — {n} rows at A={a_angle}")
    lines.append(f"G0 Z{safe_z}")
    lines.append(f"G0 A{a_angle}")
    lines.append("M3 S12000")
    lines.append(f"F{feedrate}")

    forward = True
    for y, z in zip(y_positions, z_depths):
        x_start, x_end = (x_range[0], x_range[1]) if forward else (x_range[1], x_range[0])
        lines.append(f"G0 Z{retract_z}")
        lines.append(f"G0 Y{y:.3f}")
        lines.append(f"G1 Z{z:.3f} F{feedrate/2}")
        lines.append(f"G1 X{x_end:.3f} F{feedrate}")
        forward = not forward

    lines.append("M5")
    lines.append(f"G0 Z{safe_z}")

    return parse_gcode('\n'.join(lines), name="v_facing")


def rotary_v_facing(x_range: tuple[float, float],
                    z_surface: float,
                    z_depths: list[float],
                    angles: list[float] | None = None,
                    stepover: float = 2.0,
                    feedrate: float = 600.0,
                    safe_z: float = 5.0) -> GCodeProgram:
    """V-shaped facing at multiple indexed A-axis angles."""
    if angles is None:
        angles = [0, 90, 180, 270]

    n = len(z_depths)
    half = (n - 1) * stepover / 2.0
    y_positions = [round(-half + i * stepover, 3) for i in range(n)]

    retract_z = z_surface + 2.0

    lines = []
    lines.append(f"; Rotary V-facing — {len(angles)} angles, {n} rows")
    lines.append(f"G0 Z{safe_z}")
    lines.append("M3 S12000")
    lines.append(f"F{feedrate}")

    for angle in angles:
        lines.append(f"; --- A={angle} ---")
        lines.append(f"G0 Z{safe_z}")
        lines.append(f"G0 A{angle}")

        forward = True
        for y, z in zip(y_positions, z_depths):
            x_start, x_end = (x_range[0], x_range[1]) if forward else (x_range[1], x_range[0])
            lines.append(f"G0 Z{retract_z}")
            lines.append(f"G0 Y{y:.3f}")
            lines.append(f"G1 Z{z:.3f} F{feedrate/2}")
            lines.append(f"G1 X{x_end:.3f} F{feedrate}")
            forward = not forward

    lines.append("M5")
    lines.append(f"G0 Z{safe_z}")
    lines.append("G28")

    return parse_gcode('\n'.join(lines), name="rotary_v_facing")
