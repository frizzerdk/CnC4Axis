"""Demo: Full interactive viewer — cylinder stock with keyboard carving."""

import numpy as np
import pyglet
from pyglet.window import key

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from cnc.surface.marching_cubes import extract_surface
from cnc.tool.geometry import BallNose, ToolAssembly
from cnc.tool.collision import check_collision
from cnc.vis.window import CNCWindow
from cnc.sim.engine import SimEngine
from cnc.machine.config import SNAPMAKER_ARTISAN


def main():
    print("=== Interactive CNC Viewer Demo ===")
    print("Controls:")
    print("  Mouse drag (left): orbit camera")
    print("  Mouse drag (right): pan camera")
    print("  Scroll: zoom")
    print("  Arrow keys: move tool X/Y")
    print("  W/S: move tool Z")
    print("  Space (hold): cut material")
    print("  R: reset stock")
    print("  ESC: quit")
    print()

    # Create stock
    resolution = 0.5  # coarser for interactive speed
    grid = VoxelGrid(size_mm=(30.0, 70.0, 30.0), resolution=resolution)
    fill_cylinder(grid, axis=SNAPMAKER_ARTISAN.axes.rotary, radius=12.0)

    # Create tool
    tool = BallNose(radius=2.0, flute_length=10.0)
    assembly = ToolAssembly(cutter=tool, shaft_radius=3.0, shaft_length=20.0)
    engine = SimEngine(grid, tool, assembly)

    # Tool state
    tool_pos = np.array([0.0, 0.0, 20.0])
    cutting = False
    move_speed = 0.5
    keys_held = set()

    # Create window
    window = CNCWindow(width=1280, height=800)

    # Point camera at workpiece center
    workpiece_center = grid.origin + grid.size_mm / 2.0
    window.view3d.camera.target = workpiece_center
    window.view3d.camera.distance = 100.0

    # Initial mesh
    def update_mesh():
        result = extract_surface(grid)
        if result:
            verts, faces, normals = result
            window.view3d.mesh_renderer.update_mesh(verts, faces, normals)
            grid.clear_dirty()

    update_mesh()

    # Create a simple tool indicator mesh (sphere)
    def make_tool_mesh(pos, radius=2.0):
        """Create a small sphere mesh at the tool position."""
        from cnc.voxel.grid import VoxelGrid as VG
        from demos.shapes import fill_sphere
        from cnc.surface.marching_cubes import extract_surface as mc
        g = VG(size_mm=(radius*4, radius*4, radius*4), resolution=resolution,
               origin=pos - radius*2)
        fill_sphere(g, pos, radius)
        return mc(g)

    tool_renderer = window.view3d.add_overlay(color=(1.0, 0.2, 0.2), alpha=0.6)

    def update_tool_visual():
        result = make_tool_mesh(tool_pos, tool.radius)
        if result:
            verts, faces, normals = result
            tool_renderer.update_mesh(verts, faces, normals)

    update_tool_visual()

    def on_key_press(symbol, modifiers):
        nonlocal cutting, tool_pos, grid
        keys_held.add(symbol)
        if symbol == key.SPACE:
            cutting = True
        elif symbol == key.R:
            # Reset stock
            grid.data[:] = 0
            fill_cylinder(grid, axis=SNAPMAKER_ARTISAN.axes.rotary, radius=12.0)
            update_mesh()

    def on_key_release(symbol, modifiers):
        nonlocal cutting
        keys_held.discard(symbol)
        if symbol == key.SPACE:
            cutting = False

    window.on_key_callback = on_key_press
    window.push_handlers(on_key_release=on_key_release)

    def update(dt):
        nonlocal tool_pos

        # Move tool based on held keys
        delta = np.zeros(3)
        if key.LEFT in keys_held:
            delta[0] -= move_speed
        if key.RIGHT in keys_held:
            delta[0] += move_speed
        if key.UP in keys_held:
            delta[1] += move_speed
        if key.DOWN in keys_held:
            delta[1] -= move_speed
        if key.W in keys_held:
            delta[2] += move_speed
        if key.S in keys_held:
            delta[2] -= move_speed

        moved = np.any(delta != 0)
        if moved:
            tool_pos = tool_pos + delta
            update_tool_visual()

        # Cut if space held
        if cutting:
            result = engine.step(tool_pos, a_angle=0.0, cutting=True)
            if grid.dirty:
                update_mesh()

        # Collision check
        collision = check_collision(grid, assembly, tool_pos)

        # Update panel
        window.panel.set("Tool X", f"{tool_pos[0]:.1f} mm")
        window.panel.set("Tool Y", f"{tool_pos[1]:.1f} mm")
        window.panel.set("Tool Z", f"{tool_pos[2]:.1f} mm")
        window.panel.set("Cutting", "YES" if cutting else "no")
        window.panel.set("Collision", "WARNING" if collision['shaft_collision'] else "clear")
        window.panel.set("Material", f"{grid.count_material():,} voxels")
        window.panel.set("Fill", f"{grid.fill_fraction()*100:.1f}%")

    pyglet.clock.schedule_interval(update, 1/60)
    pyglet.app.run()


if __name__ == '__main__':
    main()
