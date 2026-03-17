"""Pipeline orchestrator — reference → toolpath → simulate → score → render."""

from pathlib import Path

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from cnc.tool.geometry import ToolProfile, ToolAssembly
from cnc.sim.engine import SimEngine
from cnc.sim.player import GCodePlayer
from cnc.surface.marching_cubes import extract_surface
from cnc.machine.config import SNAPMAKER_ARTISAN
from cnc.machine.coordinates import workpiece_model_matrix
from cnc.tool.visualize import footprint_to_mesh

from benchmark.score import score_result, compute_combined_score
from benchmark.toolpath import generate_toolpath

AX = SNAPMAKER_ARTISAN.axes


def run_benchmark(reference: VoxelGrid,
                  stock_radius: float,
                  tool: ToolProfile,
                  stepover: float = 0.5,
                  feedrate: float = 600.0,
                  output_dir: Path | None = None,
                  assembly: ToolAssembly | None = None) -> dict:
    """Run the full benchmark pipeline.

    1. Create stock cylinder (same grid dims as reference)
    2. Generate toolpath from reference (algorithm decides its own angles/strategy)
    3. Simulate the toolpath (with optional animation output)
    4. Score the result

    Args:
        output_dir: If set, saves timelapse.gif, final.png, turntable.gif.
        assembly: Tool assembly for nogo collision detection. If None, one is
                  created with default dimensions.

    Returns:
        Dict with 'score', 'combined', 'program', 'carved_grid', 'reference_grid'.
    """
    if assembly is None:
        assembly = ToolAssembly(tool)

    stock = VoxelGrid(size_mm=tuple(reference.size_mm),
                      resolution=reference.resolution,
                      origin=reference.origin.copy())
    fill_cylinder(stock, axis=AX.rotary, radius=stock_radius)
    initial_stock_voxels = stock.count_material()

    program = generate_toolpath(
        reference=reference,
        stock_radius=stock_radius,
        tool=tool,
        stepover=stepover,
        feedrate=feedrate,
        stock=stock,
    )

    engine = SimEngine(stock, tool, assembly=assembly)
    player = GCodePlayer(program, engine, speed_multiplier=1000.0)

    # Always use fast simulation for accurate material removal
    import time as _time
    print(f"  Simulating {len(program.moves):,} moves...")
    _t0 = _time.perf_counter()
    _fast_simulate(stock, tool, program)
    print(f"  Simulation done ({_time.perf_counter()-_t0:.1f}s)")

    if output_dir:
        # Re-simulate with player on a fresh stock for render only
        render_stock = VoxelGrid(size_mm=tuple(reference.size_mm),
                                 resolution=reference.resolution,
                                 origin=reference.origin.copy())
        fill_cylinder(render_stock, axis=AX.rotary, radius=stock_radius)
        render_engine = SimEngine(render_stock, tool)
        render_player = GCodePlayer(program, render_engine, speed_multiplier=1000.0)
        _simulate_with_render(render_stock, tool, render_player, program,
                              stock_radius, reference, output_dir)

    result = score_result(stock, reference)
    combined = compute_combined_score(
        result, program, engine.total_nogo_collisions,
        stock_voxels=initial_stock_voxels,
        voxel_volume=reference.resolution ** 3)

    return {
        'score': result,
        'combined': combined,
        'program': program,
        'carved_grid': stock,
        'reference_grid': reference,
    }


def _fast_simulate(stock: VoxelGrid, tool: ToolProfile, program):
    """Fast simulation: process G-code moves directly without interpolation.

    Skips collision detection, per-step counting, and player overhead.
    Just stamps/sweeps the tool footprint at each move position.
    """
    from cnc.machine.coordinates import machine_to_workpiece, rotate_footprint
    from cnc.tool.sweep import apply_sweep, _subtract_footprint_direct

    import time as _time
    res = stock.resolution
    fp_cache = {}
    n_moves = len(program.moves)
    report_interval = max(1, n_moves // 10)  # report every 10%

    prev_pos = None
    prev_angle = None

    for move_idx, move in enumerate(program.moves):
        if move_idx > 0 and move_idx % report_interval == 0:
            print(f"    {move_idx*100//n_moves}%...", end=" ", flush=True)

        a = move.a_angle if move.a_angle is not None else (prev_angle or 0.0)

        if move.is_rapid:
            prev_pos = move.target.copy()
            prev_angle = a
            continue

        # Get rotated footprint (cached)
        a_key = a % 360
        if a_key not in fp_cache:
            fp_cache[a_key] = rotate_footprint(
                tool.get_footprint(res), a)

        footprint = fp_cache[a_key]
        wp = machine_to_workpiece(move.target, a)

        if (prev_pos is not None and prev_angle is not None
                and abs(prev_angle - a) < 0.01):
            prev_wp = machine_to_workpiece(prev_pos, a)
            dist = np.linalg.norm(wp - prev_wp)
            if dist > res * 0.5:
                apply_sweep(stock, footprint, prev_wp, wp)
            else:
                center_idx = stock.world_to_index(wp)[0]
                _subtract_footprint_direct(stock, footprint, center_idx)
        else:
            center_idx = stock.world_to_index(wp)[0]
            _subtract_footprint_direct(stock, footprint, center_idx)

        prev_pos = move.target.copy()
        prev_angle = a


def _save_turntable_reverse(r, path, n_frames=36, duration_ms=80):
    """Save turntable GIF spinning in the reverse direction."""
    from PIL import Image
    path = Path(path)
    frames = []
    original_azimuth = r.camera.azimuth
    for i in range(n_frames):
        r.camera.azimuth = original_azimuth - (360.0 * i / n_frames)
        frame = r.render_frame()
        frames.append(frame.convert('RGB'))
    r.camera.azimuth = original_azimuth
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=duration_ms, loop=0)


def _render_comparison(stock, reference, r, output_dir):
    """Render color-coded comparison: green=correct, white=undercut, red=overcut."""
    from benchmark.score import _working_region_mask

    c = stock.data
    ref = reference.data
    work = _working_region_mask(reference)

    # Green: correct material (carved=1, ref=1)
    correct_grid = VoxelGrid(size_mm=tuple(stock.size_mm),
                             resolution=stock.resolution,
                             origin=stock.origin.copy())
    correct_grid.data[(c == 1) & (ref == 1)] = 1

    # White: undercut (carved=1, ref=0, in working region)
    undercut_grid = VoxelGrid(size_mm=tuple(stock.size_mm),
                              resolution=stock.resolution,
                              origin=stock.origin.copy())
    undercut_grid.data[(c == 1) & (ref == 0) & work] = 1

    # Red: overcut (carved=0, ref=1)
    overcut_grid = VoxelGrid(size_mm=tuple(stock.size_mm),
                             resolution=stock.resolution,
                             origin=stock.origin.copy())
    overcut_grid.data[(c == 0) & (ref == 1)] = 1

    # Hide existing meshes by moving them far off-screen
    _hide_v = np.array([[9999, 9999, 9999]], dtype=np.float32)
    _hide_f = np.array([[0, 0, 0]], dtype=np.int32)
    _hide_n = np.array([[0, 0, 1]], dtype=np.float32)
    r.mesh_renderer.update_mesh(_hide_v, _hide_f, _hide_n)
    for renderer, params in r.overlay_renderers:
        renderer.update_mesh(_hide_v, _hide_f, _hide_n)

    # Add color-coded overlays
    green_overlay = r.add_overlay(color=(0.2, 0.9, 0.2), alpha=1.0)
    white_overlay = r.add_overlay(color=(0.9, 0.9, 0.9), alpha=0.7)
    red_overlay = r.add_overlay(color=(1.0, 0.15, 0.1), alpha=0.5)

    green_mesh = extract_surface(correct_grid)
    if green_mesh:
        green_overlay.update_mesh(*green_mesh)

    undercut_mesh = extract_surface(undercut_grid)
    if undercut_mesh:
        white_overlay.update_mesh(*undercut_mesh)

    overcut_mesh = extract_surface(overcut_grid)
    if overcut_mesh:
        red_overlay.update_mesh(*overcut_mesh)

    r.save_screenshot(output_dir / "comparison.png")
    print(f"  -> {output_dir / 'comparison.png'}")


def _simulate_with_render(stock, tool, player, program, stock_radius,
                          reference, output_dir):
    """Run simulation while rendering a timelapse animation."""
    from cnc.vis.capture import OffscreenRenderer
    from cnc.vis.line_renderer import make_chuck_lines
    from demos.demo_common import CHUCK_JAW_LEN

    import shutil
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the algorithm source alongside results
    shutil.copy2(Path(__file__).parent / 'toolpath.py',
                 output_dir / 'toolpath.py')
    # Save the G-code
    with open(output_dir / 'toolpath.gcode', 'w') as f:
        for m in program.moves:
            f.write(m.raw + '\n')

    r = OffscreenRenderer(800, 600)

    # Camera setup — higher elevation to see carved surface better
    r.camera.target = np.array([0.0, 0.0, 0.0])
    r.camera.distance = float(np.linalg.norm(stock.size_mm)) * 1.8
    r.camera.elevation = 45
    r.camera.azimuth = 45

    # Chucks
    ax_min = stock.origin[AX.rotary]
    ax_max = stock.origin[AX.rotary] + stock.size_mm[AX.rotary]
    r.add_chuck(axis=AX.rotary, position=ax_min, radius=stock_radius,
                jaw_length=CHUCK_JAW_LEN)
    r.add_chuck(axis=AX.rotary, position=ax_max, radius=stock_radius,
                jaw_length=CHUCK_JAW_LEN)

    # Reference shape as green transparent overlay (rotates with workpiece)
    ref_overlay = r.add_overlay(color=(0.2, 0.8, 0.2), alpha=0.15,
                                machine_space=False)
    ref_mesh = extract_surface(reference)
    if ref_mesh:
        ref_overlay.update_mesh(*ref_mesh)

    # Tool overlay in machine space
    tool_overlay = r.add_overlay(color=(1.0, 0.2, 0.1), alpha=0.5,
                                 machine_space=True)
    base_tool_mesh = footprint_to_mesh(tool.get_footprint(stock.resolution),
                                       stock.resolution)

    def update_tool():
        if base_tool_mesh:
            v, f, n = base_tool_mesh
            tool_overlay.update_mesh(v + player.position.astype(np.float32), f, n)

    # Reference shape alone
    r.model_matrix = np.eye(4, dtype=np.float32)
    if ref_mesh:
        r.mesh_renderer.update_mesh(*ref_mesh)
    r.save_screenshot(output_dir / "00_reference.png")
    print(f"  -> {output_dir / '00_reference.png'}")

    # Initial stock
    result = extract_surface(stock)
    if result:
        r.mesh_renderer.update_mesh(*result)
    update_tool()
    r.save_screenshot(output_dir / "01_initial.png")
    print(f"  -> {output_dir / '01_initial.png'}")

    # Step through every move, capturing frames.
    # Uses incremental marching cubes: only re-extracts blocks the tool touched.
    from cnc.surface.incremental_mc import IncrementalMC
    from cnc.machine.coordinates import machine_to_workpiece as mc_m2w

    imc = IncrementalMC(stock)
    imc_mesh = imc.extract_full()
    if imc_mesh:
        r.mesh_renderer.update_mesh(*imc_mesh)

    fp_for_dirty = tool.get_footprint(stock.resolution)
    frames = []
    total_moves = len(program.moves)
    max_frames = 100
    frame_interval = max(1, total_moves // max_frames)

    pending_dirty = set()

    render_report = max(1, total_moves // 5)
    for target_move in range(total_moves):
        if target_move > 0 and target_move % render_report == 0:
            print(f"    Render {target_move*100//total_moves}%...", flush=True)
        while player.move_index <= target_move and not player.finished:
            player.step(1.0 / 60.0)

        # Track dirty blocks from cutting moves
        move = program.moves[target_move]
        if not move.is_rapid:
            a = move.a_angle if move.a_angle is not None else 0.0
            wp = mc_m2w(move.target, a)
            cidx = stock.world_to_index(wp)[0]
            pending_dirty |= imc.dirty_blocks_for_region(cidx, fp_for_dirty)

        if target_move % frame_interval == 0 or player.finished:
            if pending_dirty:
                imc_mesh = imc.update_blocks(pending_dirty)
                if imc_mesh:
                    r.mesh_renderer.update_mesh(*imc_mesh)
                pending_dirty = set()
            update_tool()
            r.model_matrix = workpiece_model_matrix(player.a_angle)
            r.camera.azimuth = 45 - player.progress * 60
            frames.append(r.render_frame().convert('RGB'))

    # Drain any remaining
    while not player.finished:
        player.step(1.0 / 30.0)

    # Final frame (no tool) — plain carved mesh
    result = extract_surface(stock)
    if result:
        r.mesh_renderer.update_mesh(*result)
    r.model_matrix = workpiece_model_matrix(0)
    if base_tool_mesh:
        v, f, n = base_tool_mesh
        tool_overlay.update_mesh(v + np.array([0, 0, 200], dtype=np.float32), f, n)

    r.save_screenshot(output_dir / "final.png")
    print(f"  -> {output_dir / 'final.png'}")

    # Color-coded comparison: replace the main mesh with green/white/red overlays
    _render_comparison(stock, reference, r, output_dir)

    # Timelapse
    if frames:
        frames.extend([frames[-1]] * 15)
        frames[0].save(output_dir / "timelapse.gif", save_all=True,
                       append_images=frames[1:], duration=50, loop=0)
        print(f"  -> {output_dir / 'timelapse.gif'} ({len(frames)} frames)")

    # Turntable of color-coded comparison (not plain mesh)
    r.camera.elevation = 45
    _save_turntable_reverse(r, output_dir / "turntable.gif", n_frames=36)
    print(f"  -> {output_dir / 'turntable.gif'}")

    r.release()
