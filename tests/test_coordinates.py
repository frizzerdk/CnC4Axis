"""Tests for coordinate transforms."""

import numpy as np
import pytest

from cnc.machine.config import SNAPMAKER_ARTISAN
from cnc.machine.coordinates import (
    rotation_matrix_axis,
    machine_to_workpiece,
    workpiece_to_machine,
)

AX = SNAPMAKER_ARTISAN.axes


class TestRotationMatrix:
    def test_identity_at_zero(self):
        R = rotation_matrix_axis(0, axis=AX.rotary)
        np.testing.assert_allclose(R, np.eye(3), atol=1e-10)

    def test_90_degree(self):
        R = rotation_matrix_axis(90, axis=AX.rotary)
        # Rotating 90 around the rotary axis should preserve that axis component
        point = np.array([0, 0, 0], dtype=np.float64)
        point[AX.rotary] = 1.0
        result = R @ point
        # The rotary component should be unchanged
        assert abs(result[AX.rotary] - 1.0) < 1e-10

    def test_rotation_preserves_length(self):
        for angle in [0, 30, 45, 90, 137, 180, 270]:
            R = rotation_matrix_axis(angle, axis=AX.rotary)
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

    def test_rotary_component_unchanged(self):
        """Rotation around the rotary axis should not affect that axis coordinate."""
        pos = np.array([10.0, 7.0, 20.0])
        for angle in [0, 45, 90, 180, 270]:
            wp = machine_to_workpiece(pos, angle)
            assert abs(wp[AX.rotary] - pos[AX.rotary]) < 1e-10, \
                f"Rotary axis changed at angle {angle}: {wp[AX.rotary]} != {pos[AX.rotary]}"

    def test_180_flips_cross_section(self):
        """At 180 degrees, the two cross-section axes should negate."""
        pos = np.array([10.0, 5.0, 20.0])
        wp = machine_to_workpiece(pos, 180.0)
        for ax in AX.cross_section:
            np.testing.assert_allclose(wp[ax], -pos[ax], atol=1e-10)
