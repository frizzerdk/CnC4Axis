"""Demo: Coordinate transforms — verify rotations work correctly."""

import numpy as np

from cnc.machine.coordinates import (
    machine_to_workpiece, workpiece_to_machine,
    rotation_matrix_axis,
)


def main():
    print("=== Coordinate Transform Demo ===\n")

    # Test point: tool at (10, 0, 20) in machine space
    tool_pos = np.array([10.0, 0.0, 20.0])
    print(f"Tool in machine coords: {tool_pos}")

    # Rotate workpiece by various A angles
    for angle in [0, 45, 90, 180, 270]:
        wp = machine_to_workpiece(tool_pos, angle, rotary_axis=1)
        print(f"  A={angle:3d}° -> workpiece coords: [{wp[0]:7.2f}, {wp[1]:7.2f}, {wp[2]:7.2f}]")

    print()

    # Verify roundtrip
    print("Roundtrip test (machine -> workpiece -> machine):")
    for angle in [0, 37, 90, 180, 275]:
        wp = machine_to_workpiece(tool_pos, angle)
        back = workpiece_to_machine(wp, angle)
        error = np.linalg.norm(back - tool_pos)
        print(f"  A={angle:3d}°: error = {error:.2e}")

    print()

    # Show rotation matrices
    print("Rotation matrices:")
    for angle in [90, 180]:
        R = rotation_matrix_axis(angle, axis=1)
        print(f"  Y-rotation {angle}°:")
        for row in R:
            print(f"    [{row[0]:6.3f}, {row[1]:6.3f}, {row[2]:6.3f}]")

    print("\n=== Done ===")


if __name__ == '__main__':
    main()
