"""Demo: Indexed 4-axis carving simulation.

Usage: uv run python demos/demo_simulation.py [--res 0.5] [--no-view]
"""

import argparse
from pathlib import Path

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from cnc.tool.geometry import BallNose
from cnc.tool.sweep import apply_sweep
from cnc.machine.coordinates import machine_to_workpiece
from cnc.surface.marching_cubes import extract_surface
from cnc.machine.config import SNAPMAKER_ARTISAN

AX = SNAPMAKER_ARTISAN.axes


def run(resolution: float = 0.5, output_dir: Path | None = None):
    """Run the simulation demo. Returns the final grid."""
    from demos.demo_common import stock_size, setup_renderer, STOCK_RADIUS

    grid = VoxelGrid(size_mm=stock_size(), resolution=resolution)
    fill_cylinder(grid, axis=AX.rotary, radius=STOCK_RADIUS)
    tool = BallNose(radius=2.5, flute_length=8.0)

    # Z position of tool in machine coords (top of stock)
    z_surface = grid.origin[AX.spindle] + grid.size_mm[AX.spindle] / 2.0 + STOCK_RADIUS
    z_cut = z_surface - 3.0

    angles = [0, 90, 180, 270]

    r = None
    if output_dir:
        from cnc.vis.capture import OffscreenRenderer
        r = OffscreenRenderer(800, 600)
        setup_renderer(r, grid)
        r.camera.elevation = 30

    frames = []
    for step, a_angle in enumerate(angles):
        for x in np.linspace(-28, 28, 8):
            for y_machine in np.linspace(-8, 8, 5):
                tool_machine = np.array([x, y_machine, z_cut])
                tool_wp = machine_to_workpiece(tool_machine, a_angle)
                apply_sweep(grid, tool.get_footprint(grid.resolution), tool_wp, tool_wp)

        print(f"  A={a_angle:3d}: {grid.fill_fraction()*100:.1f}% remaining")

        if r and output_dir:
            result = extract_surface(grid)
            if result:
                r.mesh_renderer.update_mesh(*result)
            r.camera.azimuth = 45 + a_angle * 0.2
            r.save_screenshot(output_dir / f"step_{step}_A{a_angle}.png")
            frames.append(r.render_frame().convert('RGB'))
            print(f"  -> {output_dir / f'step_{step}_A{a_angle}.png'}")

    if r and output_dir:
        from PIL import Image
        expanded = []
        for f in frames:
            expanded.extend([f] * 8)
        expanded[0].save(output_dir / "indexed_machining.gif", save_all=True,
                         append_images=expanded[1:], duration=150, loop=0)
        print(f"  -> {output_dir / 'indexed_machining.gif'}")

        r.camera.azimuth = 45
        result = extract_surface(grid)
        if result:
            r.mesh_renderer.update_mesh(*result)
        r.save_turntable(output_dir / "final_turntable.gif", n_frames=36)
        print(f"  -> {output_dir / 'final_turntable.gif'}")
        r.release()

    return grid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--res", type=float, default=0.5)
    parser.add_argument("--no-view", action="store_true")
    args = parser.parse_args()

    import time
    print("=== Simulation Demo ===")
    t0 = time.perf_counter()
    grid = run(resolution=args.res)
    print(f"=== Done [{time.perf_counter() - t0:.2f}s] ===")

    if not args.no_view:
        from demos.viewer_utils import show_grid
        show_grid(grid, title="Indexed 4-axis Simulation")


if __name__ == '__main__':
    main()
