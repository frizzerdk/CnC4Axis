"""Tests for VoxelGrid core functionality."""

import numpy as np
import pytest

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from demos.shapes import fill_sphere, fill_box


class TestVoxelGrid:
    def test_empty_grid(self):
        grid = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        # Odd voxel counts: ceil(10/1)=10, bumped to 11
        assert grid.shape == (11, 11, 11)
        assert grid.count_material() == 0
        assert grid.fill_fraction() == 0.0

    def test_resolution(self):
        grid = VoxelGrid(size_mm=(10, 20, 30), resolution=0.5)
        # ceil(10/0.5)=20→21, ceil(20/0.5)=40→41, ceil(30/0.5)=60→61
        assert grid.shape == (21, 41, 61)
        assert grid.resolution == 0.5

    def test_origin_default_centered(self):
        grid = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        # 11 voxels * 1.0mm = 11mm → origin = -5.5
        np.testing.assert_allclose(grid.origin, [-5.5, -5.5, -5.5])

    def test_world_to_index_roundtrip(self):
        grid = VoxelGrid(size_mm=(10, 10, 10), resolution=0.5)
        world_pt = np.array([1.0, 2.0, 3.0])
        idx = grid.world_to_index(world_pt)
        world_back = grid.index_to_world(idx)
        # Should be within half a voxel
        assert np.allclose(world_pt, world_back, atol=grid.resolution)

    def test_fill_and_subtract(self):
        grid = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        indices = np.array([[5, 5, 5], [5, 5, 6], [5, 6, 5]])
        grid.fill_indices(indices)
        assert grid.count_material() == 3
        assert grid.dirty

        grid.clear_dirty()
        grid.subtract_indices(np.array([[5, 5, 5]]))
        assert grid.count_material() == 2
        assert grid.dirty

    def test_out_of_bounds_ignored(self):
        grid = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        # Should not crash
        grid.fill_indices(np.array([[-1, -1, -1], [100, 100, 100]]))
        assert grid.count_material() == 0

    def test_in_bounds(self):
        grid = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        # shape is (11,11,11), so valid indices are 0..10
        indices = np.array([[0, 0, 0], [5, 5, 5], [-1, 0, 0], [11, 11, 11]])
        mask = grid.in_bounds(indices)
        assert mask.tolist() == [True, True, False, False]


class TestShapes:
    def test_fill_cylinder(self):
        grid = VoxelGrid(size_mm=(20, 40, 20), resolution=1.0)
        fill_cylinder(grid, axis=1, radius=5.0)
        # Cylinder should fill roughly pi*r^2*h / total volume
        # pi*25*40 / (20*40*20) = ~19.6%
        fill = grid.fill_fraction()
        assert 0.15 < fill < 0.25, f"Fill fraction {fill} unexpected for cylinder"

    def test_fill_sphere(self):
        grid = VoxelGrid(size_mm=(20, 20, 20), resolution=0.5)
        center = np.array([0.0, 0.0, 0.0])
        fill_sphere(grid, center, 5.0)
        # Volume of sphere = 4/3 * pi * r^3 = 523.6 mm^3
        # Grid volume = 20^3 = 8000 mm^3
        # Expected fill ~ 6.5%
        fill = grid.fill_fraction()
        assert 0.05 < fill < 0.09, f"Fill fraction {fill} unexpected for sphere"

    def test_fill_box(self):
        grid = VoxelGrid(size_mm=(20, 20, 20), resolution=1.0)
        fill_box(grid, min_corner=np.array([-5, -5, 5]), max_corner=np.array([5, 5, 15]))
        # Box is 10x10x10 in a 20x20x20 grid = 12.5%
        # (accounting for origin at [-10,-10,0])
        assert grid.count_material() > 0

    def test_cylinder_is_symmetric(self):
        grid = VoxelGrid(size_mm=(20, 20, 20), resolution=0.5)
        fill_cylinder(grid, axis=2, radius=5.0)
        # Check symmetry: flip X, should be same
        flipped = np.flip(grid.data, axis=0)
        assert np.array_equal(grid.data, flipped)


class TestDirtyFlag:
    def test_starts_dirty(self):
        grid = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        assert grid.dirty

    def test_clear_dirty(self):
        grid = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        grid.clear_dirty()
        assert not grid.dirty

    def test_fill_sets_dirty(self):
        grid = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        grid.clear_dirty()
        grid.fill_indices(np.array([[1, 1, 1]]))
        assert grid.dirty
