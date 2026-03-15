"""Tests for coordinate transforms."""

import numpy as np
import pytest

from cnc.machine.coordinates import (
    rotation_matrix_axis,
    machine_to_workpiece,
    workpiece_to_machine,
)


class TestRotationMatrix:
    def test_identity_at_zero(self):
        R = rotation_matrix_axis(0, axis=1)
        np.testing.assert_allclose(R, np.eye(3), atol=1e-10)

    def test_90_degree_y(self):
        R = rotation_matrix_axis(90, axis=1)
        # Y-rotation by 90: X -> Z, Z -> -X
        point = np.array([1, 0, 0])
        result = R @ point
        np.testing.assert_allclose(result, [0, 0, -1], atol=1e-10)

    def test_180_degree_y(self):
        R = rotation_matrix_axis(180, axis=1)
        point = np.array([1, 0, 0])
        result = R @ point
        np.testing.assert_allclose(result, [-1, 0, 0], atol=1e-10)

    def test_rotation_preserves_length(self):
        for angle in [0, 30, 45, 90, 137, 180, 270]:
            R = rotation_matrix_axis(angle, axis=1)
            point = np.array([3, 4, 5], dtype=np.float64)
            result = R @ point
            np.testing.assert_allclose(
                np.linalg.norm(result), np.linalg.norm(point), atol=1e-10,
                err_msg=f"Rotation by {angle} changed vector length"
            )


class TestCoordinateTransforms:
    def test_roundtrip(self):
        """machine -> workpiece -> machine should be identity."""
        pos = np.array([10.0, 5.0, 20.0])
        for angle in [0, 37, 90, 180, 275, 360]:
            wp = machine_to_workpiece(pos, angle)
            back = workpiece_to_machine(wp, angle)
            np.testing.assert_allclose(back, pos, atol=1e-10,
                                       err_msg=f"Roundtrip failed at {angle}")

    def test_zero_angle_identity(self):
        pos = np.array([10.0, 5.0, 20.0])
        wp = machine_to_workpiece(pos, 0.0)
        np.testing.assert_allclose(wp, pos, atol=1e-10)

    def test_y_component_unchanged(self):
        """Rotation around Y should not affect Y coordinate."""
        pos = np.array([10.0, 7.0, 20.0])
        for angle in [0, 45, 90, 180, 270]:
            wp = machine_to_workpiece(pos, angle)
            assert abs(wp[1] - pos[1]) < 1e-10, \
                f"Y changed at angle {angle}: {wp[1]} != {pos[1]}"

    def test_180_flips_xz(self):
        """At 180 degrees, X and Z should negate."""
        pos = np.array([10.0, 5.0, 20.0])
        wp = machine_to_workpiece(pos, 180.0)
        np.testing.assert_allclose(wp[0], -pos[0], atol=1e-10)
        np.testing.assert_allclose(wp[2], -pos[2], atol=1e-10)
