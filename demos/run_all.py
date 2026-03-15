"""Run all demos with visual output."""

import shutil
import time
from pathlib import Path

import numpy as np

OUTPUT_DIR = Path(__file__).parent / "output"

# Standard workpiece parameters
# Rotary axis is X — workpiece is long along X
STOCK_RADIUS = 12.0
STOCK_LENGTH = 70.0
STOCK_SIZE = (STOCK_LENGTH, 30.0, 30.0)  # X=long, Y/Z = cross-section
ROTARY_AXIS = 0  # X
CHUCK_JAW_LEN = 5.0


def clear_output():
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    for name in ["voxel", "tool", "helix", "coordinates", "simulation"]:
        (OUTPUT_DIR / name).mkdir(parents=True, exist_ok=True)
    print(f"Cleared output directory: {OUTPUT_DIR}\n")


def _setup_renderer_with_chucks(r, grid, radius=STOCK_RADIUS):
    """Point camera at workpiece and add chucks at both ends along X axis."""
    center = grid.origin + grid.size_mm / 2.0
    r.camera.target = center
    r.camera.distance = float(np.linalg.norm(grid.size_mm)) * 1.8

    # Chuck at each end of the workpiece (along X axis = rotary axis)
    x_min = grid.origin[0]
    x_max = grid.origin[0] + grid.size_mm[0]
    r.add_chuck(axis=ROTARY_AXIS, position=x_min, radius=radius, jaw_length=CHUCK_JAW_LEN)
    r.add_chuck(axis=ROTARY_AXIS, position=x_max, radius=radius, jaw_length=CHUCK_JAW_LEN)


def demo_voxel():
    print("=== Voxel Demo ===")
    from cnc.voxel.grid import VoxelGrid
    from cnc.voxel.shapes import fill_cylinder
    from cnc.voxel.boolean import subtract_sphere
    from cnc.vis.capture import OffscreenRenderer
    from cnc.surface.marching_cubes import extract_surface

    out = OUTPUT_DIR / "voxel"

    grid = VoxelGrid(size_mm=STOCK_SIZE, resolution=0.5)
    fill_cylinder(grid, axis=ROTARY_AXIS, radius=STOCK_RADIUS)
    print(f"  Cylinder: {grid.count_material():,} voxels, {grid.fill_fraction()*100:.1f}% fill")

    r = OffscreenRenderer(800, 600)
    _setup_renderer_with_chucks(r, grid)

    result = extract_surface(grid)
    r.mesh_renderer.update_mesh(*result)
    r.save_screenshot(out / "01_cylinder.png")
    print(f"  -> {out / '01_cylinder.png'}")

    # Subtract spheres
    center = grid.origin + grid.size_mm / 2.0
    subtract_sphere(grid, center, 8.0)
    for offset in [[15, -8, 0], [-15, 8, 0], [0, 0, 8], [0, 0, -8]]:
        subtract_sphere(grid, center + np.array(offset, dtype=np.float64), 5.0)
    result = extract_surface(grid)
    r.mesh_renderer.update_mesh(*result)
    r.save_screenshot(out / "02_multi_cut.png")
    r.save_turntable(out / "03_turntable.gif", n_frames=36)
    print(f"  -> {out / '02_multi_cut.png'}")
    print(f"  -> {out / '03_turntable.gif'}")

    r.release()
    print()


def demo_tool():
    print("=== Tool Demo ===")
    from cnc.voxel.grid import VoxelGrid
    from cnc.voxel.shapes import fill_cylinder
    from cnc.tool.geometry import BallNose
    from cnc.tool.sweep import sweep_line
    from cnc.vis.capture import OffscreenRenderer
    from cnc.surface.marching_cubes import extract_surface

    out = OUTPUT_DIR / "tool"

    grid = VoxelGrid(size_mm=STOCK_SIZE, resolution=0.5)
    fill_cylinder(grid, axis=ROTARY_AXIS, radius=STOCK_RADIUS)
    tool = BallNose(radius=2.0, flute_length=8.0)

    # Cross-hatch carving on the top surface (Z = top of cylinder)
    z_cut = grid.origin[2] + grid.size_mm[2] / 2.0 + STOCK_RADIUS - 4.0
    # Grooves along X (the long axis)
    for y in np.linspace(-8, 8, 5):
        s = np.array([-30.0, y, z_cut])
        e = np.array([30.0, y, z_cut])
        grid.subtract_indices(sweep_line(grid, tool, s, e))

    # Grooves along Y (across the cylinder)
    for x in np.linspace(-25, 25, 8):
        s = np.array([x, -10.0, z_cut])
        e = np.array([x, 10.0, z_cut])
        grid.subtract_indices(sweep_line(grid, tool, s, e))

    print(f"  After carving: {grid.fill_fraction()*100:.1f}% fill")

    r = OffscreenRenderer(800, 600)
    _setup_renderer_with_chucks(r, grid)
    r.camera.elevation = 40

    result = extract_surface(grid)
    r.mesh_renderer.update_mesh(*result)
    r.save_screenshot(out / "01_crosshatch.png")
    r.save_turntable(out / "02_crosshatch_turntable.gif", n_frames=36)
    print(f"  -> {out / '01_crosshatch.png'}")
    print(f"  -> {out / '02_crosshatch_turntable.gif'}")

    r.release()
    print()


def demo_helix():
    print("=== Helix Demo ===")
    from cnc.voxel.grid import VoxelGrid
    from cnc.voxel.shapes import fill_dna_helix
    from cnc.vis.capture import OffscreenRenderer
    from cnc.surface.marching_cubes import extract_surface

    out = OUTPUT_DIR / "helix"

    # Compact helix along X axis
    grid = VoxelGrid(size_mm=(25.0, 24.0, 24.0), resolution=0.5)
    t0 = time.perf_counter()
    fill_dna_helix(grid, helix_radius=6.0, strand_radius=1.8,
                   rung_radius=1.2, pitch=25.0, rungs_per_turn=5,
                   axis=ROTARY_AXIS)
    t1 = time.perf_counter()
    print(f"  Generated in {t1-t0:.1f}s: {grid.count_material():,} voxels")

    r = OffscreenRenderer(800, 600)
    _setup_renderer_with_chucks(r, grid, radius=6.0 + 1.8)
    r.camera.elevation = 15

    result = extract_surface(grid)
    r.mesh_renderer.update_mesh(*result)
    r.save_screenshot(out / "01_helix.png")
    r.save_turntable(out / "02_helix_turntable.gif", n_frames=36)
    print(f"  -> {out / '01_helix.png'}")
    print(f"  -> {out / '02_helix_turntable.gif'}")

    r.release()
    print()


def demo_coordinates():
    print("=== Coordinates Demo ===")
    from cnc.machine.coordinates import machine_to_workpiece, workpiece_to_machine

    out = OUTPUT_DIR / "coordinates"

    # Rotation around X axis now
    tool_pos = np.array([10.0, 0.0, 20.0])
    lines = [f"Tool in machine coords: {tool_pos}"]
    lines.append(f"Rotary axis: X (axis={ROTARY_AXIS})\n")

    for angle in [0, 45, 90, 180, 270]:
        wp = machine_to_workpiece(tool_pos, angle, rotary_axis=ROTARY_AXIS)
        back = workpiece_to_machine(wp, angle, rotary_axis=ROTARY_AXIS)
        error = np.linalg.norm(back - tool_pos)
        lines.append(f"  A={angle:3d} -> workpiece: [{wp[0]:7.2f}, {wp[1]:7.2f}, {wp[2]:7.2f}]  "
                     f"roundtrip error: {error:.2e}")

    text = "\n".join(lines)
    print(text)
    (out / "transforms.txt").write_text(text)
    print(f"\n  -> {out / 'transforms.txt'}")
    print()


def demo_simulation():
    print("=== Simulation Demo (indexed 4-axis carving) ===")
    from cnc.voxel.grid import VoxelGrid
    from cnc.voxel.shapes import fill_cylinder
    from cnc.tool.geometry import BallNose
    from cnc.tool.sweep import sweep_line
    from cnc.machine.coordinates import machine_to_workpiece
    from cnc.vis.capture import OffscreenRenderer
    from cnc.surface.marching_cubes import extract_surface

    out = OUTPUT_DIR / "simulation"

    grid = VoxelGrid(size_mm=STOCK_SIZE, resolution=0.5)
    fill_cylinder(grid, axis=ROTARY_AXIS, radius=STOCK_RADIUS)
    tool = BallNose(radius=2.5, flute_length=8.0)

    r = OffscreenRenderer(800, 600)
    _setup_renderer_with_chucks(r, grid)
    r.camera.elevation = 30

    # Z position of tool in machine coords (top of stock)
    z_surface = grid.origin[2] + grid.size_mm[2] / 2.0 + STOCK_RADIUS
    z_cut = z_surface - 3.0  # 3mm plunge

    # Simulate indexed machining: carve from 4 angles
    # Tool sweeps along X (rotary axis) and steps in Y
    angles = [0, 90, 180, 270]
    frames = []

    for step, a_angle in enumerate(angles):
        for x in np.linspace(-28, 28, 8):
            for y_machine in np.linspace(-8, 8, 5):
                tool_machine = np.array([x, y_machine, z_cut])
                tool_wp = machine_to_workpiece(tool_machine, a_angle, rotary_axis=ROTARY_AXIS)
                idx = sweep_line(grid, tool, tool_wp, tool_wp)
                grid.subtract_indices(idx)

        result = extract_surface(grid)
        if result:
            r.mesh_renderer.update_mesh(*result)
        r.camera.azimuth = 45 + a_angle * 0.2
        r.save_screenshot(out / f"step_{step}_A{a_angle}.png")
        frames.append(r.render_frame().convert('RGB'))
        print(f"  A={a_angle:3d}: {grid.fill_fraction()*100:.1f}% remaining")
        print(f"  -> {out / f'step_{step}_A{a_angle}.png'}")

    # Animation of all 4 steps
    from PIL import Image
    expanded = []
    for f in frames:
        expanded.extend([f] * 8)
    expanded[0].save(out / "indexed_machining.gif", save_all=True,
                     append_images=expanded[1:], duration=150, loop=0)
    print(f"  -> {out / 'indexed_machining.gif'}")

    # Final turntable
    r.camera.azimuth = 45
    result = extract_surface(grid)
    if result:
        r.mesh_renderer.update_mesh(*result)
    r.save_turntable(out / "final_turntable.gif", n_frames=36)
    print(f"  -> {out / 'final_turntable.gif'}")

    r.release()
    print()


def main():
    t_start = time.perf_counter()

    clear_output()
    demo_voxel()
    demo_tool()
    demo_helix()
    demo_coordinates()
    demo_simulation()

    elapsed = time.perf_counter() - t_start
    print(f"=== All demos complete in {elapsed:.1f}s ===")

    # List all output files
    files = sorted(OUTPUT_DIR.rglob("*"))
    files = [f for f in files if f.is_file()]
    print(f"\nGenerated {len(files)} files:")
    for f in files:
        size = f.stat().st_size
        unit = "KB" if size < 1_000_000 else "MB"
        val = size / 1000 if size < 1_000_000 else size / 1_000_000
        print(f"  {f.relative_to(OUTPUT_DIR)}  ({val:.0f} {unit})")


if __name__ == "__main__":
    main()
