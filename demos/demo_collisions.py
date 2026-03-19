"""Demo: Collision detection edge cases — visual proof that the simulation
faithfully detects all interactions.

Generates a series of annotated images showing:
1. RAPID THROUGH STOCK — G0 plunge removes material (spindle is always spinning)
2. NOGO COLLISION — attachment stages hit remaining stock on deep cuts
3. SPINDLE PLANE COLLISION — spindle housing too close to stock surface
4. SAFE CUT — tool clears all zones, no collision
5. SAFE RAPID — G0 above stock, no interaction

Usage: uv run python demos/demo_collisions.py
"""

from pathlib import Path

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from cnc.tool.geometry import VBit, Tool
from cnc.tool.collision import check_spindle_clearance, _check_footprint_collision
from cnc.tool.visualize import footprint_to_mesh
from cnc.sim.engine import SimEngine
from cnc.surface.marching_cubes import extract_surface
from cnc.machine.coordinates import machine_to_workpiece, rotate_footprint, workpiece_model_matrix
from cnc.machine.config import SNAPMAKER_ARTISAN

AX = SNAPMAKER_ARTISAN.axes
STOCK_RADIUS = 17.5
STOCK_LENGTH = 35.0
RESOLUTION = 1.0  # coarse for fast demo + visible voxels


def make_stock():
    """Create a stock cylinder grid."""
    cross = STOCK_RADIUS * 2 + 4
    size = [cross, cross, cross]
    size[AX.rotary] = STOCK_LENGTH
    grid = VoxelGrid(size_mm=tuple(size), resolution=RESOLUTION)
    fill_cylinder(grid, axis=AX.rotary, radius=STOCK_RADIUS)
    return grid


def make_tool():
    """Real Snapmaker V-bit with attachment stages."""
    cutter = VBit(angle_deg=20.0, tip_radius=0.15, flute_length=24.0,
                  max_radius=3.175 / 2)
    return Tool(cutter,
                stage1_radius=cutter.max_radius,
                stage1_length=3.0,
                stage2_radius=3.0,
                stage2_length=3.0)


def render_scenario(r, stock, tool, machine_pos, a_angle, reference_stock,
                    title, output_path, cut_half=False):
    """Render a single collision scenario and save annotated image.

    Args:
        cut_half: If True, remove the front half of the stock in the RENDER
                  so the tool is visible inside. Collision checks use full stock.
    """
    res = stock.resolution
    wp = machine_to_workpiece(machine_pos, a_angle)

    # For rendering: optionally cut away front half for cross-section view
    render_stock = stock
    if cut_half:
        render_stock = VoxelGrid(size_mm=tuple(stock.size_mm),
                                 resolution=stock.resolution,
                                 origin=stock.origin.copy())
        render_stock.data[:] = stock.data
        # Remove front half (Y > center) for cross-section visibility
        cy = render_stock.shape[1] // 2
        render_stock.data[:, cy:, :] = 0

    # Check collisions
    cutting_fp = rotate_footprint(tool.cutting_footprint(res), a_angle)
    nogo_fp = rotate_footprint(tool.nogo_footprint(res), a_angle)
    s1_fp = rotate_footprint(tool.stage1_footprint(res), a_angle)
    s2_fp = rotate_footprint(tool.stage2_footprint(res), a_angle)
    center_idx = stock.world_to_index(wp)[0]

    cutter_hits = _check_footprint_collision(stock, cutting_fp, center_idx)
    s1_hits = _check_footprint_collision(stock, s1_fp, center_idx)
    s2_hits = _check_footprint_collision(stock, s2_fp, center_idx)
    nogo_hits = s1_hits + s2_hits
    spindle_hit = check_spindle_clearance(
        float(machine_pos[2]), tool.spindle_clearance_z, STOCK_RADIUS)

    print(f"\n  === {title} ===")
    print(f"  Machine pos: X={machine_pos[0]:.1f} Y={machine_pos[1]:.1f} "
          f"Z={machine_pos[2]:.1f}  A={a_angle:.0f}")
    print(f"  Cutter overlap:  {cutter_hits} voxels")
    print(f"  Stage1 overlap:  {s1_hits} voxels")
    print(f"  Stage2 overlap:  {s2_hits} voxels")
    print(f"  Spindle plane:   {'COLLISION' if spindle_hit else 'clear'}")

    # Render stock mesh (cross-section if requested)
    stock_mesh = extract_surface(render_stock)
    if stock_mesh:
        r.mesh_renderer.update_mesh(*stock_mesh)

    r.model_matrix = workpiece_model_matrix(a_angle)
    pos32 = machine_pos.astype(np.float32)

    # Color code:
    #   Cutter: green (cutting is its job), red only on rapid collision
    #   Stages: green=clear, red=collision
    cutter_color = (0.2, 0.9, 0.2)  # green — cutter touching stock is normal
    s1_color = (1.0, 0.0, 0.0) if s1_hits > 0 else (0.9, 0.9, 0.1)  # yellow=safe
    s2_color = (1.0, 0.0, 0.0) if s2_hits > 0 else (1.0, 0.6, 0.1)  # orange=safe

    # Cutter overlay
    cutter_mesh = footprint_to_mesh(tool.cutting_footprint(res), res)
    if cutter_mesh:
        v, f, n = cutter_mesh
        cutter_ol = r.add_overlay(color=cutter_color, alpha=0.7,
                                   machine_space=True)
        cutter_ol.update_mesh(v + pos32, f, n)

    # Stage 1 overlay
    s1_mesh = footprint_to_mesh(tool.stage1_footprint(res), res)
    if s1_mesh:
        v, f, n = s1_mesh
        s1_ol = r.add_overlay(color=s1_color, alpha=0.7,
                               machine_space=True)
        s1_ol.update_mesh(v + pos32, f, n)

    # Stage 2 overlay
    s2_mesh = footprint_to_mesh(tool.stage2_footprint(res), res)
    if s2_mesh:
        v, f, n = s2_mesh
        s2_ol = r.add_overlay(color=s2_color, alpha=0.7,
                               machine_space=True)
        s2_ol.update_mesh(v + pos32, f, n)

    r.save_screenshot(output_path)
    print(f"  -> {output_path}")

    # Clean up overlays (hide them off-screen for next scenario)
    _hide_v = np.array([[9999, 9999, 9999]], dtype=np.float32)
    _hide_f = np.array([[0, 0, 0]], dtype=np.int32)
    _hide_n = np.array([[0, 0, 1]], dtype=np.float32)
    for renderer, params in list(r.overlay_renderers) + list(r.machine_overlay_renderers):
        renderer.update_mesh(_hide_v, _hide_f, _hide_n)

    return {
        'cutter_hits': cutter_hits,
        'nogo_hits': nogo_hits,
        'spindle_hit': spindle_hit,
    }


def demo_rapid_through_stock(r, tool, output_dir):
    """Scenario 1: G0 rapid plunges through stock material."""
    stock = make_stock()
    before = stock.count_material()

    # G-code: rapid to above stock, then rapid plunge INTO stock
    gcode = f"""
    G0 X15 Y0 Z{STOCK_RADIUS + 5:.1f} A0
    G0 X15 Y0 Z-5
    """
    _simulate_gcode(stock, tool, gcode)

    after = stock.count_material()
    removed = before - after

    print(f"\n  === RAPID THROUGH STOCK ===")
    print(f"  G-code: G0 Z{STOCK_RADIUS+5:.0f} then G0 Z-5")
    print(f"  Material removed by rapid: {removed} voxels")
    print(f"  (Spindle is always spinning — rapids destroy material!)")

    # Show the damage
    r.camera.elevation = 20
    r.camera.azimuth = 30
    _cleanup_overlays(r)
    _render_stock_with_label(r, stock)

    # Show tool at the crash position
    pos = np.array([15.0, 0.0, -5.0], dtype=np.float32)
    cutter_mesh = footprint_to_mesh(tool.cutting_footprint(RESOLUTION), RESOLUTION)
    if cutter_mesh:
        v, f, n = cutter_mesh
        ol = r.add_overlay(color=(1.0, 0.0, 0.0), alpha=0.8, machine_space=True)
        ol.update_mesh(v + pos, f, n)

    path = output_dir / "1_rapid_through_stock.png"
    r.save_screenshot(path)
    print(f"  -> {path}")
    _cleanup_overlays(r)

    assert removed > 0, "Rapid through stock MUST remove material"
    return removed


def demo_nogo_collision(r, tool, output_dir):
    """Scenario 2: Deep cut where stage1/stage2 hits stock."""
    stock = make_stock()

    # At Z=-14, A=0: stage1 starts at Z=-14+24=10mm above center,
    # stock extends to 17.5mm. Stage1 at radius 1.6mm, at Y=10..13
    # is well inside the 17.5mm stock cylinder.
    machine_pos = np.array([15.0, 0.0, -14.0])
    r.camera.azimuth = 0   # side view to show tool depth
    r.camera.elevation = 10
    result = render_scenario(
        r, stock, tool, machine_pos, 0.0, stock,
        "NOGO COLLISION — deep cut, stages hit stock",
        output_dir / "2_nogo_collision.png",
        cut_half=True)

    assert result['nogo_hits'] > 0, "Nogo stages MUST collide at Z=-14"
    return result


def demo_spindle_collision(r, tool, output_dir):
    """Scenario 3: Spindle plane too close to stock surface."""
    stock = make_stock()

    # At Z=-13: spindle plane at -13+30=17mm < 17.5mm stock radius
    machine_pos = np.array([15.0, 0.0, -13.0])
    r.camera.azimuth = 0
    r.camera.elevation = 10
    result = render_scenario(
        r, stock, tool, machine_pos, 0.0, stock,
        "SPINDLE PLANE COLLISION — housing below stock surface",
        output_dir / "3_spindle_collision.png",
        cut_half=True)

    assert result['spindle_hit'], "Spindle plane MUST collide at Z=-13"
    return result


def demo_safe_cut(r, tool, output_dir):
    """Scenario 4: Proper cut where everything clears."""
    stock = make_stock()

    # At Z=-3, A=0: cutter just touches top of stock,
    # stage1 at Z=21mm, stage2 at Z=24mm — both well above 17.5mm stock.
    # Spindle at Z=-3+30=27mm > 17.5 → clear
    machine_pos = np.array([15.0, 0.0, -3.0])
    r.camera.azimuth = 40
    r.camera.elevation = 25
    result = render_scenario(
        r, stock, tool, machine_pos, 0.0, stock,
        "SAFE CUT — all zones clear",
        output_dir / "4_safe_cut.png",
        cut_half=True)

    assert result['nogo_hits'] == 0, "Nogo should be clear at Z=-3"
    assert not result['spindle_hit'], "Spindle should be clear at Z=-3"
    return result


def demo_safe_rapid(r, tool, output_dir):
    """Scenario 5: Rapid above stock — no contact at all."""
    stock = make_stock()

    # At Z=20, well above stock (radius 17.5)
    machine_pos = np.array([15.0, 0.0, 20.0])
    result = render_scenario(
        r, stock, tool, machine_pos, 0.0, stock,
        "SAFE RAPID — above stock, no contact",
        output_dir / "5_safe_rapid.png")

    assert result['cutter_hits'] == 0, "Cutter should not touch stock at Z=20"
    assert result['nogo_hits'] == 0, "Nogo should be clear at Z=20"
    assert not result['spindle_hit'], "Spindle should be clear at Z=20"
    return result


def demo_rotated_nogo(r, tool, output_dir):
    """Scenario 6: At A=90°, stage2 (wider) rotates into stock."""
    stock = make_stock()

    machine_pos = np.array([15.0, 0.0, -14.0])
    r.camera.azimuth = 0
    r.camera.elevation = 10
    result = render_scenario(
        r, stock, tool, machine_pos, 90.0, stock,
        "NOGO AT A=90deg — wider stage2 rotates into stock",
        output_dir / "6_nogo_at_90deg.png",
        cut_half=True)

    assert result['nogo_hits'] > 0, "Nogo stages MUST collide at A=90 Z=-14"
    return result


def _cleanup_overlays(r):
    """Hide all overlays off-screen."""
    _hide_v = np.array([[9999, 9999, 9999]], dtype=np.float32)
    _hide_f = np.array([[0, 0, 0]], dtype=np.int32)
    _hide_n = np.array([[0, 0, 1]], dtype=np.float32)
    for renderer, params in list(r.overlay_renderers) + list(r.machine_overlay_renderers):
        renderer.update_mesh(_hide_v, _hide_f, _hide_n)


def _render_stock_with_label(r, stock, a_angle=0.0):
    """Update the renderer with the current stock mesh."""
    mesh = extract_surface(stock)
    if mesh:
        r.mesh_renderer.update_mesh(*mesh)
    r.model_matrix = workpiece_model_matrix(a_angle)


def _simulate_gcode(stock, tool, gcode_text):
    """Run G-code through the real GCodePlayer simulation. Returns voxels removed."""
    from cnc.gcode.parser import parse_gcode
    from cnc.sim.player import GCodePlayer

    program = parse_gcode(gcode_text, name="demo")
    engine = SimEngine(stock, tool, stock_radius=STOCK_RADIUS)
    player = GCodePlayer(program, engine, speed_multiplier=1000.0)

    # Step through every move
    total_moves = len(program.moves)
    for target_move in range(total_moves):
        while player.move_index <= target_move and not player.finished:
            player.step(1.0 / 60.0)
    while not player.finished:
        player.step(1.0 / 60.0)

    return player.total_voxels_removed


def demo_g1_vs_g0(r, tool, output_dir):
    """Scenario 7: G1 cut vs G0 rapid — both remove identical material.

    Two separate stocks. Each gets an identical Y-sweep across the top,
    driven by real G-code through the GCodePlayer. One uses G1 (cutting feed),
    the other uses G0 (rapid). Both must carve the same groove.
    """
    z_cut = 5.0  # shallow cut into top of stock (stock top at ~17.5)

    # G-code for G1 cutting pass
    g1_lines = ["G0 Z25", "G0 X15 Y-20 A0", f"G1 Z{z_cut} F1000"]
    for y in np.linspace(-20, 20, 40):
        g1_lines.append(f"G1 X15 Y{y:.1f} Z{z_cut} F1000")
    g1_gcode = '\n'.join(g1_lines)

    # G-code for G0 rapid pass — identical path but G0 instead of G1
    g0_lines = ["G0 Z25", "G0 X15 Y-20 A0", f"G0 Z{z_cut}"]
    for y in np.linspace(-20, 20, 40):
        g0_lines.append(f"G0 X15 Y{y:.1f} Z{z_cut}")
    g0_gcode = '\n'.join(g0_lines)

    # --- Run G1 ---
    stock_g1 = make_stock()
    before_g1 = stock_g1.count_material()
    _simulate_gcode(stock_g1, tool, g1_gcode)
    removed_g1 = before_g1 - stock_g1.count_material()

    # --- Run G0 ---
    stock_g0 = make_stock()
    before_g0 = stock_g0.count_material()
    _simulate_gcode(stock_g0, tool, g0_gcode)
    removed_g0 = before_g0 - stock_g0.count_material()

    print(f"\n  === G1 CUT vs G0 RAPID — same path, same result ===")
    print(f"  Path: Y sweep -20 to +20 at Z={z_cut}, via real G-code + GCodePlayer")
    print(f"  G1 (cutting feed): removed {removed_g1} voxels")
    print(f"  G0 (rapid):        removed {removed_g0} voxels")
    print(f"  Match: {'YES — spindle is always spinning' if removed_g1 == removed_g0 else 'NO — BUG!'}")

    # Render G1 result
    r.camera.elevation = 50
    r.camera.azimuth = 20
    _cleanup_overlays(r)
    _render_stock_with_label(r, stock_g1)
    path_g1 = output_dir / "7a_g1_cutting_pass.png"
    r.save_screenshot(path_g1)
    print(f"  -> {path_g1}")

    # Render G0 result
    _render_stock_with_label(r, stock_g0)
    path_g0 = output_dir / "7b_g0_rapid_pass.png"
    r.save_screenshot(path_g0)
    print(f"  -> {path_g0}")

    assert removed_g1 > 0, "G1 pass must remove material"
    assert removed_g0 > 0, "G0 pass must remove material"
    assert removed_g1 == removed_g0, (
        f"G1 and G0 must remove identical material: G1={removed_g1} G0={removed_g0}")

    return removed_g1, removed_g0


def run(output_dir: Path | None = None):
    from cnc.vis.capture import OffscreenRenderer

    if output_dir is None:
        output_dir = Path("demos/output/collisions")
    output_dir.mkdir(parents=True, exist_ok=True)

    tool = make_tool()
    print(f"Tool: V-bit, flute={tool.flute_length}mm, "
          f"stage1 r={tool.stage1_radius}mm l={tool.stage1_length}mm, "
          f"stage2 r={tool.stage2_radius}mm l={tool.stage2_length}mm")
    print(f"Spindle clearance: {tool.spindle_clearance_z}mm above tip")
    print(f"Stock: {STOCK_RADIUS*2}mm dia × {STOCK_LENGTH}mm cylinder")

    r = OffscreenRenderer(800, 600)
    r.camera.distance = 80.0
    r.camera.elevation = 25
    r.camera.azimuth = 40

    # Run all scenarios
    demo_rapid_through_stock(r, tool, output_dir)
    demo_nogo_collision(r, tool, output_dir)
    demo_spindle_collision(r, tool, output_dir)
    demo_safe_cut(r, tool, output_dir)
    demo_safe_rapid(r, tool, output_dir)
    demo_rotated_nogo(r, tool, output_dir)
    demo_g1_vs_g0(r, tool, output_dir)

    r.release()
    print(f"\n  All demos passed. Output in {output_dir}/")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Collision detection demo")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    out = Path(args.output) if args.output else None
    run(out)
