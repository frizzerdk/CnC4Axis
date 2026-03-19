"""Tests for rotary frame transforms and material removal symmetry.

These tests verify that SimEngine correctly handles the machine-to-workpiece
coordinate transform and rotates the tool footprint to match the tool's
orientation in workpiece space.
"""

import numpy as np
import pytest

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from cnc.tool.geometry import BallNose, FlatEndMill
from cnc.sim.engine import SimEngine
from cnc.machine.coordinates import (
    rotate_footprint, machine_to_workpiece, workpiece_to_machine,
)
from cnc.machine.config import SNAPMAKER_ARTISAN

AX = SNAPMAKER_ARTISAN.axes


class TestFootprintRotation:
    """Verify rotate_footprint produces correct orientations."""

    def test_identity_at_zero(self):
        fp = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.int64)
        rotated = rotate_footprint(fp, 0.0)
        np.testing.assert_array_equal(rotated, fp)

    def test_90_rotates_yz(self):
        """At A=90, rotation around X: (ix, iy, iz) -> (ix, iz, -iy)."""
        fp = np.array([[0, 0, 1]], dtype=np.int64)  # one voxel at +Z
        rotated = rotate_footprint(fp, 90.0)
        # -90 around X: Z -> Y, Y -> -Z  =>  (0, 0, 1) -> (0, 1, 0)
        np.testing.assert_array_equal(rotated, [[0, 1, 0]])

    def test_180_flips_yz(self):
        """At A=180: (ix, iy, iz) -> (ix, -iy, -iz)."""
        fp = np.array([[0, 2, 3]], dtype=np.int64)
        rotated = rotate_footprint(fp, 180.0)
        np.testing.assert_array_equal(rotated, [[0, -2, -3]])

    def test_preserves_count(self):
        """Rotation should not change the number of voxels."""
        tool = BallNose(radius=2.0, flute_length=6.0)
        fp = tool.get_footprint(0.5)
        for angle in [0, 45, 90, 135, 180, 270]:
            rotated = rotate_footprint(fp, angle)
            assert len(rotated) == len(fp), f"Count changed at A={angle}"

    def test_roundtrip(self):
        """Rotating by A then -A should return to original (for 90° multiples)."""
        fp = np.array([[1, 2, 3], [-1, 0, 5], [0, -3, 2]], dtype=np.int64)
        for angle in [90, 180, 270]:
            rotated = rotate_footprint(fp, angle)
            back = rotate_footprint(rotated, -angle)
            np.testing.assert_array_equal(back, fp,
                err_msg=f"Roundtrip failed at A={angle}")


class TestEngineFrameTransform:
    """Verify SimEngine correctly transforms positions and footprints."""

    def _make_engine(self, size=40.0, resolution=1.0):
        """Create a grid fully filled with material and an engine."""
        grid = VoxelGrid(size_mm=(size, size, size), resolution=resolution)
        grid.data[:] = 1  # fill everything
        tool = FlatEndMill(radius=2.0, flute_length=4.0)
        return SimEngine(grid, tool), grid

    def test_single_cut_symmetry_full_grid(self):
        """Same machine-space cut at 4 angles on a full grid removes equal voxels."""
        results = []
        for angle in [0, 90, 180, 270]:
            engine, grid = self._make_engine()
            initial = grid.count_material()
            engine.step(np.array([0.0, 0.0, 5.0]), angle, cutting=True)
            removed = initial - grid.count_material()
            results.append(removed)

        # All should be identical on a full grid (no surface effects)
        assert results[0] == results[1] == results[2] == results[3], (
            f"Asymmetric removal on full grid: {results}")

    def test_cylinder_symmetry_exact(self):
        """Same facing cut at 4 angles on a cylinder removes exactly equal material.

        The grid uses odd voxel counts to guarantee symmetric voxelization,
        so all 4 angles must produce identical results.
        """
        results = []
        for angle in [0, 90, 180, 270]:
            grid = VoxelGrid(size_mm=(60, 40, 40), resolution=0.5)
            fill_cylinder(grid, axis=AX.rotary, radius=12.0)
            initial = grid.count_material()

            tool = BallNose(radius=2.0, flute_length=6.0)
            engine = SimEngine(grid, tool)

            engine.step(np.array([0.0, 0.0, 10.0]), angle, cutting=True)
            removed = initial - grid.count_material()
            results.append(removed)

        assert results[0] == results[1] == results[2] == results[3], (
            f"Asymmetric removal on cylinder: {results}")

    def test_cut_position_matches_angle(self):
        """A cut at machine (0,0,5) with A=0 should remove material at workpiece Z=5.
        A cut with A=90 should remove material at workpiece Y=5 instead."""
        # A=0: tool at machine Z=5 -> workpiece Z=5
        engine0, grid0 = self._make_engine(resolution=1.0)
        engine0.step(np.array([0.0, 0.0, 5.0]), 0.0, cutting=True)

        # A=90: tool at machine Z=5 -> workpiece Y=5 (rotated)
        engine90, grid90 = self._make_engine(resolution=1.0)
        engine90.step(np.array([0.0, 0.0, 5.0]), 90.0, cutting=True)

        # At A=0, material should be removed around workpiece (0, 0, 5)
        # The tool footprint extends along +Z from the tip
        wp_center_0 = machine_to_workpiece(np.array([0.0, 0.0, 5.0]), 0.0)
        idx_0 = grid0.world_to_index(wp_center_0)[0]
        assert grid0.data[idx_0[0], idx_0[1], idx_0[2]] == 0, (
            "A=0: material should be removed at tool center")

        # At A=90, material should be removed around workpiece (0, 5, 0)
        wp_center_90 = machine_to_workpiece(np.array([0.0, 0.0, 5.0]), 90.0)
        idx_90 = grid90.world_to_index(wp_center_90)[0]
        assert grid90.data[idx_90[0], idx_90[1], idx_90[2]] == 0, (
            "A=90: material should be removed at rotated tool center")

        # And the opposite should still have material
        assert grid0.data[idx_90[0], idx_90[1], idx_90[2]] == 1, (
            "A=0: workpiece Y=5 should still have material")
        assert grid90.data[idx_0[0], idx_0[1], idx_0[2]] == 1, (
            "A=90: workpiece Z=5 should still have material")

    def test_sweep_respects_angle(self):
        """A sweep along machine X at A=0 vs A=90 should cut different voxels."""
        engine0, grid0 = self._make_engine(size=30.0, resolution=1.0)
        engine90, grid90 = self._make_engine(size=30.0, resolution=1.0)

        start = np.array([-10.0, 0.0, 5.0])
        end = np.array([10.0, 0.0, 5.0])

        # A=0: sweep at workpiece Z=5
        engine0.step(start, 0.0, cutting=True)
        engine0.step(end, 0.0, cutting=True)

        # A=90: sweep at workpiece Y=5
        engine90.step(start, 90.0, cutting=True)
        engine90.step(end, 90.0, cutting=True)

        removed_0 = np.sum(grid0.data == 0)
        removed_90 = np.sum(grid90.data == 0)

        # Same number of voxels removed (symmetric grid, same path length)
        assert removed_0 == removed_90, (
            f"Sweep removal mismatch: A=0 removed {removed_0}, A=90 removed {removed_90}")

        # But in DIFFERENT locations
        # A=0: channel along X at Z=5
        # A=90: channel along X at Y=5
        diff = np.sum(np.abs(grid0.data.astype(int) - grid90.data.astype(int)))
        assert diff > 0, "A=0 and A=90 should cut in different locations"

    def test_engine_sweeps_during_angle_change(self):
        """Engine sweeps through intermediate angles during A-axis rotation."""
        engine, grid = self._make_engine(size=30.0, resolution=1.0)
        initial = grid.count_material()

        # Cut at A=0
        engine.step(np.array([0.0, 0.0, 5.0]), 0.0, cutting=True)
        removed_1 = initial - grid.count_material()

        before_2 = grid.count_material()
        # Rotate to A=90 — sweeps through intermediate angles
        engine.step(np.array([0.0, 0.0, 5.0]), 90.0, cutting=True)
        removed_2 = before_2 - grid.count_material()

        # First cut is a single stamp
        assert removed_1 < 200, f"First cut removed too many: {removed_1}"
        # A rotation sweep should remove MORE than a single stamp
        assert removed_2 > removed_1, (
            f"A rotation should sweep more than a stamp: "
            f"stamp={removed_1}, rotation={removed_2}")
