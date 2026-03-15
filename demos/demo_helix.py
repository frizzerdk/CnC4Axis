"""Demo: DNA helix shape generation and visualization.

Usage: uv run python demos/demo_helix.py [--res 0.5] [--no-view]
"""

import argparse
import time
from pathlib import Path

from cnc.voxel.grid import VoxelGrid
from demos.shapes import fill_dna_helix
from cnc.surface.marching_cubes import extract_surface
from cnc.machine.config import SNAPMAKER_ARTISAN

AX = SNAPMAKER_ARTISAN.axes


def run(resolution: float = 0.5, output_dir: Path | None = None):
    """Run the helix demo. Returns the final grid."""
    grid = VoxelGrid(size_mm=(25.0, 24.0, 24.0), resolution=resolution)

    t0 = time.perf_counter()
    fill_dna_helix(grid, helix_radius=6.0, strand_radius=1.8,
                   rung_radius=1.2, pitch=25.0, rungs_per_turn=5,
                   axis=AX.rotary)
    print(f"  Generated in {time.perf_counter()-t0:.1f}s: {grid.count_material():,} voxels")

    if output_dir:
        from cnc.vis.capture import OffscreenRenderer
        from demos.demo_common import setup_renderer

        r = OffscreenRenderer(800, 600)
        setup_renderer(r, grid, radius=6.0 + 1.8)
        r.camera.elevation = 15

        result = extract_surface(grid)
        r.mesh_renderer.update_mesh(*result)
        r.save_screenshot(output_dir / "01_helix.png")
        r.save_turntable(output_dir / "02_helix_turntable.gif", n_frames=36)
        print(f"  -> {output_dir / '01_helix.png'}")
        print(f"  -> {output_dir / '02_helix_turntable.gif'}")
        r.release()

    return grid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--res", type=float, default=0.5)
    parser.add_argument("--no-view", action="store_true")
    args = parser.parse_args()

    import time
    print("=== Helix Demo ===")
    t0 = time.perf_counter()
    grid = run(resolution=args.res)
    print(f"=== Done [{time.perf_counter() - t0:.2f}s] ===")

    if not args.no_view:
        from demos.viewer_utils import show_grid
        show_grid(grid, title="DNA Helix")


if __name__ == '__main__':
    main()
