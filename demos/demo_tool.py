"""Demo: Tool geometry — footprints, swept cuts, collision detection.

Usage: uv run python demos/demo_tool.py [--res 0.5] [--no-view]
"""

import argparse
import time
from pathlib import Path

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from cnc.tool.geometry import BallNose, FlatEndMill, VBit, ToolAssembly
from cnc.tool.collision import check_collision
from cnc.tool.sweep import apply_sweep
from cnc.surface.marching_cubes import extract_surface
from cnc.machine.config import SNAPMAKER_ARTISAN

AX = SNAPMAKER_ARTISAN.axes


def run(resolution: float = 0.5, output_dir: Path | None = None):
    """Run the tool demo. Returns the final grid."""
    from demos.demo_common import stock_size, STOCK_RADIUS

    grid = VoxelGrid(size_mm=stock_size(), resolution=resolution)
    fill_cylinder(grid, axis=AX.rotary, radius=STOCK_RADIUS)
    tool = BallNose(radius=2.0, flute_length=8.0)

    # Print footprint info
    for name, t in [
        ("BallNose(r=2.0)", tool),
        ("FlatEndMill(r=2.0)", FlatEndMill(radius=2.0, flute_length=10.0)),
        ("VBit(60deg)", VBit(angle_deg=60.0, tip_radius=0.1, flute_length=5.0)),
    ]:
        fp = t.compute_footprint(resolution)
        print(f"  {name}: {len(fp):,} voxels")

    # Cross-hatch carving on the top surface
    z_cut = grid.origin[AX.spindle] + grid.size_mm[AX.spindle] / 2.0 + STOCK_RADIUS - 4.0
    for y in np.linspace(-8, 8, 5):
        s = np.array([-30.0, y, z_cut])
        e = np.array([30.0, y, z_cut])
        apply_sweep(grid, tool.get_footprint(grid.resolution), s, e)
    for x in np.linspace(-25, 25, 8):
        s = np.array([x, -10.0, z_cut])
        e = np.array([x, 10.0, z_cut])
        apply_sweep(grid, tool.get_footprint(grid.resolution), s, e)

    print(f"  After carving: {grid.fill_fraction()*100:.1f}% fill")

    if output_dir:
        from cnc.vis.capture import OffscreenRenderer
        from demos.demo_common import setup_renderer

        r = OffscreenRenderer(800, 600)
        setup_renderer(r, grid)
        r.camera.elevation = 40

        result = extract_surface(grid)
        r.mesh_renderer.update_mesh(*result)
        r.save_screenshot(output_dir / "01_crosshatch.png")
        r.save_turntable(output_dir / "02_crosshatch_turntable.gif", n_frames=36)
        print(f"  -> {output_dir / '01_crosshatch.png'}")
        print(f"  -> {output_dir / '02_crosshatch_turntable.gif'}")
        r.release()

    return grid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--res", type=float, default=0.5)
    parser.add_argument("--no-view", action="store_true")
    args = parser.parse_args()

    import time
    print("=== Tool Demo ===")
    t0 = time.perf_counter()
    grid = run(resolution=args.res)
    print(f"=== Done [{time.perf_counter() - t0:.2f}s] ===")

    if not args.no_view:
        from demos.viewer_utils import show_grid
        show_grid(grid, title="Tool Demo")


if __name__ == '__main__':
    main()
