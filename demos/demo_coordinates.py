"""Demo: Coordinate transforms -- verify rotations work correctly.

Usage: uv run python demos/demo_coordinates.py
"""

from pathlib import Path

import numpy as np

from cnc.machine.config import SNAPMAKER_ARTISAN
from cnc.machine.coordinates import machine_to_workpiece, workpiece_to_machine, rotation_matrix_axis

AX = SNAPMAKER_ARTISAN.axes


def run(output_dir: Path | None = None, **kwargs):
    """Run the coordinates demo."""
    tool_pos = np.array([10.0, 0.0, 20.0])
    lines = [f"Tool in machine coords: {tool_pos}"]
    lines.append(f"Rotary axis: index={AX.rotary}\n")

    for angle in [0, 45, 90, 180, 270]:
        wp = machine_to_workpiece(tool_pos, angle)
        back = workpiece_to_machine(wp, angle)
        error = np.linalg.norm(back - tool_pos)
        lines.append(f"  A={angle:3d} -> workpiece: [{wp[0]:7.2f}, {wp[1]:7.2f}, {wp[2]:7.2f}]  "
                     f"roundtrip error: {error:.2e}")

    text = "\n".join(lines)
    print(text)

    if output_dir:
        (output_dir / "transforms.txt").write_text(text)
        print(f"\n  -> {output_dir / 'transforms.txt'}")


def main():
    import time
    print("=== Coordinates Demo ===")
    t0 = time.perf_counter()
    run()
    print(f"\n=== Done [{time.perf_counter() - t0:.2f}s] ===")


if __name__ == '__main__':
    main()
