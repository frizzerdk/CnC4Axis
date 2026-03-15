"""Demo: Voxel grid basics — create shapes, extract surfaces, print stats, and visualize."""

import sys
import time
import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder, fill_sphere, fill_box
from cnc.voxel.boolean import subtract_sphere
from cnc.surface.marching_cubes import extract_surface


def main():
    show = "--no-view" not in sys.argv

    print("=== Voxel Grid Demo ===\n")

    # Create a grid for a small workpiece
    grid = VoxelGrid(size_mm=(30.0, 70.0, 30.0), resolution=0.2)
    print(f"Grid shape: {grid.shape}")
    print(f"Grid size (mm): {grid.size_mm}")
    print(f"Resolution: {grid.resolution} mm")
    print(f"Memory: {grid.data.nbytes / 1e6:.1f} MB")
    print(f"Fill: {grid.fill_fraction()*100:.1f}%\n")

    # Fill with a cylinder (stock material)
    print("Filling cylinder...")
    t0 = time.perf_counter()
    fill_cylinder(grid, axis=1, radius=12.0)
    t1 = time.perf_counter()
    print(f"  Done in {t1-t0:.3f}s")
    print(f"  Material voxels: {grid.count_material():,}")
    print(f"  Fill: {grid.fill_fraction()*100:.1f}%\n")

    # Extract surface mesh
    print("Extracting surface (marching cubes)...")
    t0 = time.perf_counter()
    result = extract_surface(grid)
    t1 = time.perf_counter()
    if result:
        verts, faces, normals = result
        print(f"  Done in {t1-t0:.3f}s")
        print(f"  Vertices: {len(verts):,}")
        print(f"  Triangles: {len(faces):,}")
        print(f"  Bounds: {verts.min(axis=0)} to {verts.max(axis=0)}")
    print()

    # Subtract a sphere (simulate a cut)
    print("Subtracting sphere (r=5mm) at center...")
    center = grid.origin + grid.size_mm / 2.0
    t0 = time.perf_counter()
    subtract_sphere(grid, center, 5.0)
    t1 = time.perf_counter()
    print(f"  Done in {t1-t0:.3f}s")
    print(f"  Material voxels: {grid.count_material():,}")

    # Re-extract surface
    print("Re-extracting surface...")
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
        show_grid(grid, title="Voxel Demo: Cylinder with sphere cut")


if __name__ == '__main__':
    main()
