"""Pipeline orchestrator — reference → toolpath → simulate → score → render."""

from pathlib import Path

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from cnc.tool.geometry import ToolProfile
from cnc.sim.engine import SimEngine
from cnc.sim.player import GCodePlayer
from cnc.surface.marching_cubes import extract_surface
from cnc.machine.config import SNAPMAKER_ARTISAN
from cnc.machine.coordinates import workpiece_model_matrix
from cnc.tool.visualize import footprint_to_mesh

from benchmark.score import score_result
from benchmark.toolpath import generate_toolpath

AX = SNAPMAKER_ARTISAN.axes


def run_benchmark(reference: VoxelGrid,
                  stock_radius: float,
                  tool: ToolProfile,
                  angles: list[float] | None = None,
                  stepover: float = 0.5,
                  feedrate: float = 600.0,
                  output_dir: Path | None = None) -> dict:
    """Run the full benchmark pipeline.

    1. Create stock cylinder (same grid dims as reference)
    2. Generate toolpath from reference
    3. Simulate the toolpath (with optional animation output)
    4. Score the result

    Args:
        output_dir: If set, saves timelapse.gif, final.png, turntable.gif.

    Returns:
        Dict with 'score', 'program', 'carved_grid', 'reference_grid'.
    """
    if angles is None:
        angles = [0, 90, 180, 270]

    stock = VoxelGrid(size_mm=tuple(reference.size_mm),
                      resolution=reference.resolution,
                      origin=reference.origin.copy())
    fill_cylinder(stock, axis=AX.rotary, radius=stock_radius)

    program = generate_toolpath(
        reference=reference,
        stock_radius=stock_radius,
        tool=tool,
        angles=angles,
        stepover=stepover,
        feedrate=feedrate,
    )

    engine = SimEngine(stock, tool)
    player = GCodePlayer(program, engine, speed_multiplier=1000.0)

    if output_dir:
        _simulate_with_render(stock, tool, player, program, stock_radius,
                              reference, output_dir)
    else:
        while not player.finished:
            player.step(1.0 / 30.0)

    result = score_result(stock, reference)

    return {
        'score': result,
        'program': program,
        'carved_grid': stock,
        'reference_grid': reference,
    }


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

    # Camera setup
    r.camera.target = np.array([0.0, 0.0, 0.0])
    r.camera.distance = float(np.linalg.norm(stock.size_mm)) * 1.8
    r.camera.elevation = 30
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

    # Step through every move, capturing frames
    frames = []
    total_moves = len(program.moves)
    # Capture every Nth move to keep frame count reasonable
    frame_interval = max(1, total_moves // 400)

    for target_move in range(total_moves):
        while player.move_index <= target_move and not player.finished:
            player.step(1.0 / 60.0)

        if target_move % frame_interval == 0 or player.finished:
            result = extract_surface(stock)
            if result:
                r.mesh_renderer.update_mesh(*result)
            update_tool()
            r.model_matrix = workpiece_model_matrix(player.a_angle)
            r.camera.azimuth = 45 + player.progress * 60
            frames.append(r.render_frame().convert('RGB'))

    # Drain any remaining
    while not player.finished:
        player.step(1.0 / 30.0)

    # Final frame (no tool)
    result = extract_surface(stock)
    if result:
        r.mesh_renderer.update_mesh(*result)
    r.model_matrix = workpiece_model_matrix(0)
    if base_tool_mesh:
        v, f, n = base_tool_mesh
        tool_overlay.update_mesh(v + np.array([0, 0, 200], dtype=np.float32), f, n)

    r.save_screenshot(output_dir / "final.png")
    print(f"  -> {output_dir / 'final.png'}")

    # Timelapse
    if frames:
        frames.extend([frames[-1]] * 15)
        frames[0].save(output_dir / "timelapse.gif", save_all=True,
                       append_images=frames[1:], duration=50, loop=0)
        print(f"  -> {output_dir / 'timelapse.gif'} ({len(frames)} frames)")

    # Turntable of final result
    r.save_turntable(output_dir / "turntable.gif", n_frames=36)
    print(f"  -> {output_dir / 'turntable.gif'}")

    r.release()
