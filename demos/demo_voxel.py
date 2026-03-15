"""Demo: Voxel grid basics — create shapes, boolean ops, visualize.

Usage: uv run python demos/demo_voxel.py [--res 0.5] [--no-view]
"""

import argparse
from pathlib import Path

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from cnc.voxel.boolean import subtract_sphere
from demos.shapes import fill_sphere
from cnc.surface.marching_cubes import extract_surface
from cnc.machine.config import SNAPMAKER_ARTISAN

AX = SNAPMAKER_ARTISAN.axes
STOCK_RADIUS = 12.0


def run(resolution: float = 0.5, output_dir: Path | None = None):
    """Run the voxel demo. Returns the final grid."""
    size = [30.0, 30.0, 30.0]
    size[AX.rotary] = 70.0

    grid = VoxelGrid(size_mm=tuple(size), resolution=resolution)
    fill_cylinder(grid, axis=AX.rotary, radius=STOCK_RADIUS)
    print(f"  Cylinder: {grid.count_material():,} voxels, {grid.fill_fraction()*100:.1f}% fill")

    # Subtract spheres
    center = grid.origin + grid.size_mm / 2.0
    subtract_sphere(grid, center, 8.0)
    for offset in [[15, -8, 0], [-15, 8, 0], [0, 0, 8], [0, 0, -8]]:
        subtract_sphere(grid, center + np.array(offset, dtype=np.float64), 5.0)

    if output_dir:
        from cnc.vis.capture import OffscreenRenderer
        from demos.demo_common import setup_renderer

        r = OffscreenRenderer(800, 600)
        setup_renderer(r, grid, radius=STOCK_RADIUS)

        # Before cuts
        grid_stock = VoxelGrid(size_mm=tuple(size), resolution=resolution)
        fill_cylinder(grid_stock, axis=AX.rotary, radius=STOCK_RADIUS)
        result = extract_surface(grid_stock)
        r.mesh_renderer.update_mesh(*result)
        r.save_screenshot(output_dir / "01_cylinder.png")
        print(f"  -> {output_dir / '01_cylinder.png'}")

        # After cuts
        result = extract_surface(grid)
        r.mesh_renderer.update_mesh(*result)
        r.save_screenshot(output_dir / "02_multi_cut.png")
        r.save_turntable(output_dir / "03_turntable.gif", n_frames=36)
        print(f"  -> {output_dir / '02_multi_cut.png'}")
        print(f"  -> {output_dir / '03_turntable.gif'}")
        r.release()

    return grid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--res", type=float, default=0.5)
    parser.add_argument("--no-view", action="store_true")
    args = parser.parse_args()

    import time
    print("=== Voxel Demo ===")
    t0 = time.perf_counter()
    grid = run(resolution=args.res)
    print(f"=== Done [{time.perf_counter() - t0:.2f}s] ===")

    if not args.no_view:
        from demos.viewer_utils import show_grid
        show_grid(grid, title="Voxel Demo")


if __name__ == '__main__':
    main()
