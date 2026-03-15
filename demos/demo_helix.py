"""Demo: DNA helix shape generation, stats, and visualization."""

import sys
import time
import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_dna_helix
from cnc.surface.marching_cubes import extract_surface


def main():
    show = "--no-view" not in sys.argv

    print("=== DNA Helix Demo ===\n")

    # Use coarser resolution for speed in demo
    grid = VoxelGrid(size_mm=(30.0, 70.0, 30.0), resolution=0.5)
    print(f"Grid shape: {grid.shape}")
    print(f"Memory: {grid.data.nbytes / 1e6:.1f} MB")

    print("\nGenerating DNA helix...")
    t0 = time.perf_counter()
    fill_dna_helix(grid, helix_radius=8.0, strand_radius=2.0,
                   rung_radius=1.5, pitch=20.0, rungs_per_turn=5)
    t1 = time.perf_counter()
    print(f"  Done in {t1-t0:.1f}s")
    print(f"  Material voxels: {grid.count_material():,}")
    print(f"  Fill: {grid.fill_fraction()*100:.1f}%")

    print("\nExtracting surface...")
    t0 = time.perf_counter()
    result = extract_surface(grid)
    t1 = time.perf_counter()
    if result:
        verts, faces, normals = result
        print(f"  Done in {t1-t0:.3f}s")
        print(f"  Vertices: {len(verts):,}")
        print(f"  Triangles: {len(faces):,}")

    print("\n=== Done ===")

    if show:
        print("\nOpening viewer... (close window or press ESC to exit)")
        from demos.viewer_utils import show_grid
        show_grid(grid, title="DNA Helix")


if __name__ == '__main__':
    main()
