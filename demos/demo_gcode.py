"""Demo: G-code simulation — generate G-code, simulate with tool visualization.

The workpiece rotates (A-axis) while the tool always cuts from the top (Z+),
matching how real indexed 4-axis CNC machining works.

Usage: uv run python demos/demo_gcode.py [--res 0.5] [--speed 5] [--no-view]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pyglet
from pyglet.window import key

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from cnc.surface.marching_cubes import extract_surface
from cnc.tool.geometry import BallNose, VBit, ToolAssembly
from cnc.sim.engine import SimEngine
from cnc.sim.player import GCodePlayer
from cnc.gcode.generator import rotary_facing, rotary_v_facing
from cnc.vis.window import CNCWindow
from cnc.vis.line_renderer import LineRenderer, make_chuck_lines
from cnc.vis.mesh_renderer import MeshRenderer
from cnc.machine.config import SNAPMAKER_ARTISAN
from cnc.machine.coordinates import workpiece_model_matrix
from cnc.tool.visualize import footprint_to_mesh

AX = SNAPMAKER_ARTISAN.axes


def make_toolpath_lines(program, current_move_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Create toolpath line geometry in machine space.

    All moves shown in machine coords — tool always comes from the top.
    Completed = green, current = yellow, future = dim gray.
    """
    lines_v = []
    lines_c = []

    for i in range(1, len(program.moves)):
        move = program.moves[i]
        prev = program.moves[i - 1]

        dist = np.linalg.norm(move.target - prev.target)
        if dist < 1e-6:
            continue

        if i < current_move_idx:
            color = [0.1, 0.7, 0.1] if not move.is_rapid else [0.1, 0.4, 0.1]
        elif i == current_move_idx:
            color = [1.0, 1.0, 0.0]
        else:
            color = [0.3, 0.3, 0.3] if not move.is_rapid else [0.2, 0.2, 0.2]

        lines_v.extend([prev.target.astype(np.float32),
                         move.target.astype(np.float32)])
        lines_c.extend([color, color])

    if not lines_v:
        return (np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32))

    return (np.array(lines_v, dtype=np.float32),
            np.array(lines_c, dtype=np.float32))


DEPTH_PRESETS = {
    'shallow': 0.5,
    'medium': 3.0,
    'deep': 8.0,
    'full': 11.5,
}


def _make_program(depth, stock_radius):
    """Build the G-code program for the given depth mode."""
    z_surface = stock_radius
    safe_z = z_surface + 10.0
    # X range covers most of the stock length, leaving ends for chucks
    x_range = (-STOCK_LENGTH / 2 + 5, STOCK_LENGTH / 2 - 5)
    # Stepover: slightly wider than tip for fewer passes
    stepover = 0.5

    if depth == 'v':
        # V-groove stress test: V-shaped depth profile, limited to where tool touches
        max_depth = 6.0
        # Max Y where the deepest cut touches the cylinder surface:
        # chord half-width = sqrt(2*R*d - d²)
        R = stock_radius
        y_max = np.sqrt(max(0, 2 * R * max_depth - max_depth ** 2))
        n_rows = max(3, int(2 * y_max / stepover))
        if n_rows % 2 == 0:
            n_rows += 1  # odd for a center row

        z_depths = []
        for i in range(n_rows):
            frac = i / (n_rows - 1)  # 0..1
            d = max_depth * (1.0 - abs(2 * frac - 1))  # triangle
            z_depths.append(z_surface - d)

        half = (n_rows - 1) * stepover / 2.0
        print(f"  V-groove: {n_rows} rows over Y=[{-half:.1f}, {half:.1f}]mm, "
              f"max depth {max_depth}mm")
        return rotary_v_facing(
            x_range=x_range,
            z_surface=z_surface,
            z_depths=z_depths,
            angles=[0, 90, 180, 270],
            stepover=stepover,
            feedrate=600.0,
            safe_z=safe_z,
        )
    else:
        depth = float(depth)
        z_cut = z_surface - depth
        y_half = min(8.0, stock_radius - 1.0)
        print(f"  Depth: {depth}mm (z_cut={z_cut})")
        return rotary_facing(
            x_range=x_range,
            y_range=(-y_half, y_half),
            z_surface=z_surface,
            z_cut=z_cut,
            angles=[0, 90, 180, 270],
            stepover=stepover,
            feedrate=600.0,
            safe_z=safe_z,
        )


# Snapmaker Artisan Straight Groove V-bit (20deg, 0.3mm tip, 24mm flute)
VBIT_ANGLE = 20.0
VBIT_TIP_RADIUS = 0.15  # 0.3mm diameter
VBIT_FLUTE_LENGTH = 24.0
VBIT_SHANK_RADIUS = 3.175 / 2.0  # 1/8" shank
VBIT_SHANK_LENGTH = 26.0  # 50mm total - 24mm flute

# Stock: 35mm diameter x 70mm long cylinder
STOCK_DIAMETER = 35.0
STOCK_LENGTH = 70.0


def _stock_size():
    s = [STOCK_DIAMETER + 4, STOCK_DIAMETER + 4, STOCK_DIAMETER + 4]
    s[AX.rotary] = STOCK_LENGTH + 4  # small margin around stock
    return tuple(s)


def run(resolution: float = 0.5, speed: float = 5.0, depth='3.0',
        output_dir: Path | None = None):
    """Run the G-code simulation demo."""
    stock_radius = STOCK_DIAMETER / 2.0

    grid = VoxelGrid(size_mm=_stock_size(), resolution=resolution)
    fill_cylinder(grid, axis=AX.rotary, radius=stock_radius)

    tool = VBit(angle_deg=VBIT_ANGLE, tip_radius=VBIT_TIP_RADIUS,
                flute_length=VBIT_FLUTE_LENGTH, max_radius=VBIT_SHANK_RADIUS)
    assembly = ToolAssembly(cutter=tool, shaft_radius=VBIT_SHANK_RADIUS,
                            shaft_length=VBIT_SHANK_LENGTH)
    engine = SimEngine(grid, tool, assembly)

    print(f"  Stock: {STOCK_DIAMETER}mm dia x {STOCK_LENGTH}mm")
    print(f"  Tool: {VBIT_ANGLE}deg V-bit, {VBIT_TIP_RADIUS*2}mm tip")

    program = _make_program(depth, stock_radius)

    print(f"  G-code: {len(program.moves)} moves, "
          f"{program.cutting_moves} cutting, "
          f"{program.total_distance:.0f}mm travel")
    print(f"  Est. time: {program.duration_seconds():.0f}s")

    player = GCodePlayer(program, engine, speed_multiplier=speed)

    if output_dir:
        _run_offscreen(grid, tool, assembly, player, program, output_dir,
                       resolution, stock_radius)
    return grid, player


def _run_offscreen(grid, tool, assembly, player, program, output_dir, resolution,
                   stock_radius=17.5, frames_per_pass=5):
    """Run simulation offscreen, saving timelapse GIF with tool visible."""
    from cnc.vis.capture import OffscreenRenderer
    from demos.demo_common import setup_renderer
    from cnc.machine.coordinates import workpiece_model_matrix

    r = OffscreenRenderer(800, 600)
    setup_renderer(r, grid, radius=stock_radius)
    r.camera.elevation = 30

    # Tool overlay — semi-transparent red, in machine space (always on top)
    tool_overlay = r.add_overlay(color=(1.0, 0.2, 0.1), alpha=0.5,
                                 machine_space=True)
    base_tool_mesh = footprint_to_mesh(tool.get_footprint(grid.resolution),
                                       grid.resolution)

    def update_tool_overlay():
        if base_tool_mesh is None:
            return
        verts, faces, normals = base_tool_mesh
        tool_overlay.update_mesh(verts + player.position.astype(np.float32),
                                 faces, normals)

    result = extract_surface(grid)
    if result:
        r.mesh_renderer.update_mesh(*result)
    update_tool_overlay()
    r.save_screenshot(output_dir / "00_initial.png")
    print(f"  -> {output_dir / '00_initial.png'}")

    # Step through each move explicitly, capturing a frame at each one
    frames = []
    total_moves = len(program.moves)

    for target_move in range(total_moves):
        # Advance player until it reaches this move
        while player.move_index <= target_move and not player.finished:
            player.step(1.0 / 60.0)

        result = extract_surface(grid)
        if result:
            r.mesh_renderer.update_mesh(*result)
        update_tool_overlay()
        r.model_matrix = workpiece_model_matrix(player.a_angle)
        r.camera.azimuth = 45 + player.progress * 60
        frames.append(r.render_frame().convert('RGB'))

    # Final frame (tool retracted)
    result = extract_surface(grid)
    if result:
        r.mesh_renderer.update_mesh(*result)
    # Move tool out of view for final shot
    if base_tool_mesh:
        verts, faces, normals = base_tool_mesh
        tool_overlay.update_mesh(verts + np.array([0, 0, 200], dtype=np.float32),
                                 faces, normals)
    r.save_screenshot(output_dir / "final.png")
    print(f"  -> {output_dir / 'final.png'}")

    # Timelapse GIF
    if frames:
        frames.extend([frames[-1]] * 15)
        frames[0].save(output_dir / "timelapse.gif", save_all=True,
                       append_images=frames[1:], duration=50, loop=0)
        print(f"  -> {output_dir / 'timelapse.gif'} ({len(frames)} frames)")

    # Turntable of final result
    r.save_turntable(output_dir / "turntable.gif", n_frames=36)
    print(f"  -> {output_dir / 'turntable.gif'}")
    r.release()


def run_interactive(resolution: float = 0.5, speed: float = 5.0, depth='3.0'):
    """Run interactive G-code simulation with live visualization.

    The workpiece rotates via the model matrix while the tool stays on top.
    """
    from demos.demo_common import CHUCK_JAW_LEN

    stock_radius = STOCK_DIAMETER / 2.0

    grid = VoxelGrid(size_mm=_stock_size(), resolution=resolution)
    fill_cylinder(grid, axis=AX.rotary, radius=stock_radius)
    initial_voxels = grid.count_material()

    tool = VBit(angle_deg=VBIT_ANGLE, tip_radius=VBIT_TIP_RADIUS,
                flute_length=VBIT_FLUTE_LENGTH, max_radius=VBIT_SHANK_RADIUS)
    assembly = ToolAssembly(cutter=tool, shaft_radius=VBIT_SHANK_RADIUS,
                            shaft_length=VBIT_SHANK_LENGTH)
    engine = SimEngine(grid, tool, assembly)

    print(f"  Stock: {STOCK_DIAMETER}mm dia x {STOCK_LENGTH}mm")
    print(f"  Tool: {VBIT_ANGLE}deg V-bit, {VBIT_TIP_RADIUS*2}mm tip")

    program = _make_program(depth, stock_radius)

    print(f"  G-code: {len(program.moves)} moves, "
          f"{program.cutting_moves} cutting")

    player = GCodePlayer(program, engine, speed_multiplier=speed)
    player.paused = True  # start paused so you can see the initial setup

    # Window
    window = CNCWindow(width=1280, height=800)
    window.set_caption('CnC - G-code Simulation')

    # Camera points at origin (workpiece center is at origin)
    window.view3d.camera.target = np.array([0.0, 0.0, 0.0])
    window.view3d.camera.distance = 120.0

    # Tool mesh overlay (exact footprint shape, rendered semi-transparent)
    # Use the BASE (unrotated) footprint — the tool always looks the same
    # in machine space (tip down, shaft up). The workpiece rotates, not the tool.
    tool_mesh = MeshRenderer(window.ctx)
    _base_tool_mesh = footprint_to_mesh(tool.get_footprint(grid.resolution),
                                        grid.resolution)

    # Toolpath line renderer (in machine space)
    path_lines = LineRenderer(window.ctx)

    # Mesh update throttling
    mesh_update_interval = 0.15
    last_mesh_update = 0.0
    needs_mesh_update = True

    def update_mesh():
        nonlocal needs_mesh_update
        result = extract_surface(grid)
        if result:
            window.view3d.mesh_renderer.update_mesh(*result)
            grid.clear_dirty()
        needs_mesh_update = False

    update_mesh()

    def update_model_matrix():
        """Set workpiece rotation model matrix from current A-angle."""
        window.view3d.model_matrix = workpiece_model_matrix(player.a_angle)

    update_model_matrix()

    def update_tool_visual():
        """Update tool mesh at current machine-space position."""
        if _base_tool_mesh is None:
            return
        verts, faces, normals = _base_tool_mesh
        translated = verts + player.position.astype(np.float32)
        tool_mesh.update_mesh(translated, faces, normals)

    def update_path_visual():
        """Update toolpath lines in machine space."""
        pv, pc = make_toolpath_lines(program, player.move_index)
        if len(pv) > 0:
            path_lines.update_lines(pv, pc)

    update_tool_visual()
    update_path_visual()

    # Custom draw: stock with rotation model, tool mesh + path lines with identity
    original_on_draw = window.on_draw

    def custom_on_draw():
        original_on_draw()
        window.ctx.enable(window.ctx.DEPTH_TEST)
        window.ctx.fbo.use()
        aspect = window.width / max(window.height, 1)
        view = window.view3d.camera.view_matrix()
        proj = window.view3d.camera.projection_matrix(aspect)
        model = np.eye(4, dtype=np.float32)
        cam_pos = window.view3d.camera.position

        # Toolpath lines
        path_lines.render(model, view, proj, line_width=1.0)

        # Tool mesh (semi-transparent red, in machine space)
        window.ctx.enable(window.ctx.BLEND)
        tool_mesh.render(model, view, proj, cam_pos,
                         color=(1.0, 0.2, 0.1), alpha=0.5)
        window.ctx.disable(window.ctx.BLEND)

    window.on_draw = custom_on_draw

    # Controls
    def on_key_press(symbol, modifiers):
        if symbol == key.SPACE:
            player.paused = not player.paused
            print(f"  {'Paused' if player.paused else 'Playing'}")
        elif symbol == key.R:
            grid.data[:] = 0
            fill_cylinder(grid, axis=AX.rotary, radius=stock_radius)
            player.reset()
            engine.reset()
            update_mesh()
            update_model_matrix()
            print("  Reset")
        elif symbol == key.BRACKETRIGHT:
            player.speed_multiplier = min(100.0, player.speed_multiplier * 2)
            print(f"  Speed: {player.speed_multiplier:.0f}x")
        elif symbol == key.BRACKETLEFT:
            player.speed_multiplier = max(0.5, player.speed_multiplier / 2)
            print(f"  Speed: {player.speed_multiplier:.0f}x")

    window.on_key_callback = on_key_press

    last_a_angle = 0.0

    def update(dt):
        nonlocal last_mesh_update, needs_mesh_update, last_a_angle

        if not player.finished and not player.paused:
            result = player.step(dt)

            if result.get('voxels_removed', 0) > 0:
                needs_mesh_update = True

            last_mesh_update += dt
            if needs_mesh_update and last_mesh_update > mesh_update_interval:
                update_mesh()
                last_mesh_update = 0.0

            # Update workpiece rotation when A-angle changes
            if abs(player.a_angle - last_a_angle) > 0.01:
                update_model_matrix()
                last_a_angle = player.a_angle

            update_tool_visual()

            if int(player.move_index) % 5 == 0:
                update_path_visual()

        # Info panel
        move = player.current_move
        window.panel.set("Status", "PAUSED" if player.paused
                         else ("DONE" if player.finished else "Running"))
        window.panel.set("Progress", f"{player.progress*100:.1f}%")
        window.panel.set("Move", f"{player.move_index}/{len(program.moves)}")
        window.panel.set("A-angle", f"{player.a_angle:.0f} deg")
        window.panel.set("Speed", f"{player.speed_multiplier:.0f}x")
        window.panel.set("Position",
                         f"X={player.position[0]:.1f} Y={player.position[1]:.1f} "
                         f"Z={player.position[2]:.1f}")
        window.panel.set("Cutting", "YES" if (move and not move.is_rapid) else "no")
        fill_pct = grid.count_material() / max(initial_voxels, 1) * 100
        window.panel.set("Material", f"{fill_pct:.1f}%")
        window.panel.set("Removed", f"{player.total_voxels_removed:,} voxels")
        if move and move.raw:
            window.panel.set("G-code", move.raw[:50])

    pyglet.clock.schedule_interval(update, 1/60)

    print("\n  Controls:")
    print("    Space: play/pause")
    print("    [ / ]: speed down/up")
    print("    R: reset")
    print("    Mouse: orbit/pan/zoom")
    print("    ESC: quit")
    print()

    pyglet.app.run()
    tool_mesh.release()
    path_lines.release()
    window.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--res", type=float, default=0.5)
    parser.add_argument("--speed", type=float, default=5.0)
    parser.add_argument("--depth", default="medium",
                        help="'shallow', 'medium', 'deep', 'full', 'v' (V-groove), "
                             "or a number in mm")
    parser.add_argument("--no-view", action="store_true")
    args = parser.parse_args()

    # Parse depth: preset name, 'v', or number
    if args.depth in DEPTH_PRESETS:
        depth = str(DEPTH_PRESETS[args.depth])
    elif args.depth == 'v':
        depth = 'v'
    else:
        depth = args.depth  # pass as string, _make_program will float() it

    print("=== G-code Simulation Demo ===")
    t0 = time.perf_counter()

    if args.no_view:
        grid, player = run(resolution=args.res, speed=args.speed, depth=depth)
        while not player.finished:
            player.step(1.0 / 30.0)
        print(f"  Final: {grid.fill_fraction()*100:.1f}% remaining, "
              f"{player.total_voxels_removed:,} voxels removed")
    else:
        run_interactive(resolution=args.res, speed=args.speed, depth=depth)

    print(f"\n=== Done [{time.perf_counter() - t0:.2f}s] ===")


if __name__ == '__main__':
    main()
