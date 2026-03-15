"""Demo: Tool geometry — compute footprints, test subtraction, and visualize."""

import sys
import time
import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from cnc.voxel.boolean import subtract_tool_footprint
from cnc.tool.geometry import BallNose, FlatEndMill, VBit, ToolAssembly
from cnc.tool.collision import check_collision
from cnc.tool.sweep import sweep_line
from cnc.surface.marching_cubes import extract_surface


def main():
    show = "--no-view" not in sys.argv

    print("=== Tool Geometry Demo ===\n")

    resolution = 0.2

    # Test each tool type
    for name, tool in [
        ("BallNose(r=1.5, fl=8)", BallNose(radius=1.5, flute_length=8.0)),
        ("FlatEndMill(r=2.0, fl=10)", FlatEndMill(radius=2.0, flute_length=10.0)),
        ("VBit(60deg, tip=0.1, fl=5)", VBit(angle_deg=60.0, tip_radius=0.1, flute_length=5.0)),
    ]:
        t0 = time.perf_counter()
        footprint = tool.compute_footprint(resolution)
        t1 = time.perf_counter()
        print(f"{name}:")
        print(f"  Footprint voxels: {len(footprint):,}")
        print(f"  Compute time: {t1-t0:.3f}s")
        if len(footprint) > 0:
            mins = footprint.min(axis=0) * resolution
            maxs = footprint.max(axis=0) * resolution
            print(f"  Extent (mm): {mins} to {maxs}")
        print()

    # Test tool sweep on a cylinder
    print("--- Sweep Test ---")
    grid = VoxelGrid(size_mm=(30.0, 70.0, 30.0), resolution=0.5)
    fill_cylinder(grid, axis=1, radius=12.0)
    before = grid.count_material()

    tool = BallNose(radius=1.5, flute_length=8.0)
    start = np.array([0.0, -30.0, 15.0])
    end = np.array([0.0, 30.0, 15.0])

    print(f"Sweeping BallNose along Y axis ({np.linalg.norm(end-start):.0f}mm)...")
    t0 = time.perf_counter()
    indices = sweep_line(grid, tool, start, end)
    grid.subtract_indices(indices)
    t1 = time.perf_counter()
    after = grid.count_material()
    print(f"  Sweep voxels: {len(indices):,}")
    print(f"  Voxels removed: {before - after:,}")
    print(f"  Time: {t1-t0:.3f}s\n")

    # Add more cuts at different positions for visual interest
    for x_off in [-5, 5]:
        s = np.array([x_off, -30.0, 15.0])
        e = np.array([x_off, 30.0, 15.0])
        idx = sweep_line(grid, tool, s, e)
        grid.subtract_indices(idx)

    # Test collision detection
    print("--- Collision Test ---")
    assembly = ToolAssembly(cutter=tool, shaft_radius=3.0, shaft_length=20.0)
    shaft_fp = assembly.shaft_footprint(0.5)
    print(f"Shaft footprint voxels: {len(shaft_fp):,}")

    pos_inside = np.array([0.0, 0.0, 5.0])
    result = check_collision(grid, assembly, pos_inside)
    print(f"Tool at Z=5mm (inside stock): collision={result['shaft_collision']}, "
          f"count={result['collision_count']}")

    pos_above = np.array([0.0, 0.0, 25.0])
    result = check_collision(grid, assembly, pos_above)
    print(f"Tool at Z=25mm (above stock): collision={result['shaft_collision']}, "
          f"count={result['collision_count']}")

    print("\n=== Done ===")

    if show:
        print("\nOpening viewer... (close window or press ESC to exit)")
        from demos.viewer_utils import show_grid
        show_grid(grid, title="Tool Demo: Cylinder with swept cuts")


if __name__ == '__main__':
    main()
