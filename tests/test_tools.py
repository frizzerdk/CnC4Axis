"""Tests for tool geometry and operations."""

import numpy as np
import pytest

from cnc.tool.geometry import BallNose, FlatEndMill, VBit, ToolAssembly
from cnc.tool.collision import check_collision
from cnc.tool.sweep import sweep_line
from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from cnc.voxel.boolean import subtract_tool_footprint


class TestToolFootprints:
    def test_ballnose_footprint_shape(self):
        tool = BallNose(radius=1.5, flute_length=8.0)
        fp = tool.compute_footprint(0.5)
        assert len(fp) > 0
        # Should extend below center (hemisphere) and above (cylinder)
        assert fp[:, 2].min() < 0, "Ball-nose should extend below center"
        assert fp[:, 2].max() > 0, "Ball-nose should extend above center"

    def test_flatend_footprint_no_negative_z(self):
        tool = FlatEndMill(radius=2.0, flute_length=10.0)
        fp = tool.compute_footprint(0.5)
        assert fp[:, 2].min() >= 0, "Flat end mill should not extend below tip"

    def test_vbit_footprint_wider_at_top(self):
        tool = VBit(angle_deg=90.0, tip_radius=0.0, flute_length=5.0)
        fp = tool.compute_footprint(0.5)
        # At z=0, radius should be 0 (just the tip)
        at_bottom = fp[fp[:, 2] == 0]
        at_top = fp[fp[:, 2] == fp[:, 2].max()]
        # Top should have more voxels than bottom
        assert len(at_top) > len(at_bottom)

    def test_footprint_caching(self):
        tool = BallNose(radius=1.0, flute_length=5.0)
        fp1 = tool.get_footprint(0.5)
        fp2 = tool.get_footprint(0.5)
        assert fp1 is fp2, "Footprint should be cached"

    def test_footprint_cache_invalidates_on_resolution_change(self):
        tool = BallNose(radius=1.0, flute_length=5.0)
        fp1 = tool.get_footprint(0.5)
        fp2 = tool.get_footprint(1.0)
        assert fp1 is not fp2

    def test_ballnose_radius_determines_width(self):
        tool = BallNose(radius=3.0, flute_length=5.0)
        fp = tool.compute_footprint(0.5)
        max_xy = max(fp[:, 0].max(), fp[:, 1].max()) * 0.5  # in mm
        # Should be approximately the radius
        assert abs(max_xy - 3.0) < 0.5


class TestSubtraction:
    def test_subtract_removes_material(self):
        grid = VoxelGrid(size_mm=(20, 20, 20), resolution=0.5)
        fill_cylinder(grid, axis=1, radius=8.0)
        before = grid.count_material()

        tool = BallNose(radius=2.0, flute_length=5.0)
        fp = tool.get_footprint(grid.resolution)
        center = np.array([0.0, 0.0, 0.0])  # center of grid/cylinder
        subtract_tool_footprint(grid, center, fp)

        after = grid.count_material()
        assert after < before, "Subtraction should remove material"

    def test_subtract_outside_does_nothing(self):
        grid = VoxelGrid(size_mm=(20, 20, 20), resolution=0.5)
        fill_cylinder(grid, axis=1, radius=5.0)
        before = grid.count_material()

        tool = BallNose(radius=1.0, flute_length=3.0)
        fp = tool.get_footprint(grid.resolution)
        # Position far outside the cylinder
        center = np.array([50.0, 50.0, 50.0])
        subtract_tool_footprint(grid, center, fp)

        after = grid.count_material()
        assert after == before


class TestSweep:
    def test_sweep_removes_channel(self):
        grid = VoxelGrid(size_mm=(20, 40, 20), resolution=1.0)
        fill_cylinder(grid, axis=1, radius=8.0)
        before = grid.count_material()

        tool = BallNose(radius=1.0, flute_length=5.0)
        start = np.array([0.0, -15.0, 0.0])
        end = np.array([0.0, 15.0, 0.0])
        indices = sweep_line(grid, tool.get_footprint(grid.resolution), start, end)
        grid.subtract_indices(indices)

        after = grid.count_material()
        assert after < before, "Sweep should remove a channel"

    def test_sweep_stationary(self):
        grid = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        fill_cylinder(grid, axis=1, radius=4.0)

        tool = BallNose(radius=1.0, flute_length=3.0)
        pos = np.array([0.0, 0.0, 0.0])
        indices = sweep_line(grid, tool.get_footprint(grid.resolution), pos, pos)
        assert len(indices) > 0


class TestCollision:
    def test_collision_inside_stock(self):
        grid = VoxelGrid(size_mm=(20, 40, 20), resolution=1.0)
        fill_cylinder(grid, axis=1, radius=8.0)

        tool = BallNose(radius=1.0, flute_length=5.0)
        assembly = ToolAssembly(cutter=tool, shaft_radius=3.0, shaft_length=15.0)

        # Tool deep inside stock — shaft should collide
        result = check_collision(grid, assembly, np.array([0.0, 0.0, -5.0]))
        assert result['shaft_collision'] is True
        assert result['collision_count'] > 0

    def test_no_collision_above_stock(self):
        grid = VoxelGrid(size_mm=(20, 40, 20), resolution=1.0)
        fill_cylinder(grid, axis=1, radius=8.0)

        tool = BallNose(radius=1.0, flute_length=5.0)
        assembly = ToolAssembly(cutter=tool, shaft_radius=3.0, shaft_length=15.0)

        # Tool well above stock
        result = check_collision(grid, assembly, np.array([0.0, 0.0, 20.0]))
        assert result['shaft_collision'] is False
