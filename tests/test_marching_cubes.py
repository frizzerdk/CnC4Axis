"""Tests for marching cubes surface extraction."""

import numpy as np
import pytest

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from demos.shapes import fill_sphere
from cnc.surface.marching_cubes import extract_surface


class TestMarchingCubes:
    def test_empty_grid_returns_none(self):
        grid = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        assert extract_surface(grid) is None

    def test_full_grid_returns_none(self):
        grid = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        grid.data[:] = 1
        assert extract_surface(grid) is None

    def test_sphere_produces_mesh(self):
        grid = VoxelGrid(size_mm=(20, 20, 20), resolution=0.5)
        fill_sphere(grid, center=np.array([0.0, 0.0, 0.0]), radius=5.0)
        result = extract_surface(grid)
        assert result is not None
        verts, faces, normals = result
        assert len(verts) > 100, "Sphere should produce substantial mesh"
        assert len(faces) > 100
        assert verts.shape[1] == 3
        assert faces.shape[1] == 3
        assert normals.shape == verts.shape

    def test_mesh_vertices_in_world_coords(self):
        """Vertices should be in world coordinates, not voxel indices."""
        grid = VoxelGrid(size_mm=(20, 20, 20), resolution=1.0)
        fill_sphere(grid, center=np.array([0.0, 0.0, 0.0]), radius=5.0)
        result = extract_surface(grid)
        assert result is not None
        verts, _, _ = result
        # Center of sphere should be approximately at (0, 0, 0)
        center = verts.mean(axis=0)
        assert abs(center[2]) < 2.0, \
            f"Mesh center Z={center[2]:.1f}, expected ~0.0"

    def test_cylinder_produces_mesh(self):
        grid = VoxelGrid(size_mm=(20, 40, 20), resolution=1.0)
        fill_cylinder(grid, axis=1, radius=5.0)
        result = extract_surface(grid)
        assert result is not None
        verts, faces, _ = result
        assert len(faces) > 50

    def test_normals_are_unit_length(self):
        grid = VoxelGrid(size_mm=(20, 20, 20), resolution=0.5)
        fill_sphere(grid, center=np.array([0.0, 0.0, 0.0]), radius=5.0)
        result = extract_surface(grid)
        assert result is not None
        _, _, normals = result
        lengths = np.linalg.norm(normals, axis=1)
        np.testing.assert_allclose(lengths, 1.0, atol=0.01,
                                   err_msg="Normals should be unit length")
