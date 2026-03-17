"""Voxelize reference shapes — from STL files or built-in generators."""

from pathlib import Path

import numpy as np

from cnc.voxel.grid import VoxelGrid
from cnc.machine.config import SNAPMAKER_ARTISAN

AX = SNAPMAKER_ARTISAN.axes


def load_reference(stl_path: str | Path,
                   target_length: float = 70.0,
                   target_diameter: float = 35.0,
                   resolution: float = 1.0,
                   rotary_axis: int | None = None) -> VoxelGrid:
    """Load an STL file and voxelize it as a reference shape.

    The mesh is scaled to fit within the target cylinder (length × diameter),
    centered at the origin, aligned to the rotary axis.

    Args:
        stl_path: Path to STL/OBJ/PLY file.
        target_length: Max length along rotary axis (mm).
        target_diameter: Max diameter in cross-section (mm).
        resolution: Voxel resolution (mm).
        rotary_axis: Which axis is the rotary axis (default: config).

    Returns:
        VoxelGrid with the reference shape filled.
    """
    import trimesh

    if rotary_axis is None:
        rotary_axis = AX.rotary

    mesh = trimesh.load(str(stl_path))

    # Scale to fit target dimensions
    bounds = mesh.bounds  # (2, 3) — min and max corners
    mesh_size = bounds[1] - bounds[0]

    # Find which mesh axis maps to length (longest) and diameter (others)
    mesh_long_axis = int(np.argmax(mesh_size))
    mesh_cross_axes = [i for i in range(3) if i != mesh_long_axis]

    scale_length = target_length / mesh_size[mesh_long_axis]
    scale_diam = target_diameter / max(mesh_size[mesh_cross_axes[0]],
                                        mesh_size[mesh_cross_axes[1]])
    scale = min(scale_length, scale_diam) * 0.95  # 5% margin

    mesh.apply_scale(scale)

    # Reorient: mesh_long_axis → rotary_axis
    if mesh_long_axis != rotary_axis:
        # Build permutation matrix
        perm = np.eye(4)
        # Swap the axes
        perm_3 = np.eye(3)
        perm_3[:, [mesh_long_axis, rotary_axis]] = perm_3[:, [rotary_axis, mesh_long_axis]]
        perm[:3, :3] = perm_3
        mesh.apply_transform(perm)

    # Center at origin
    center = mesh.bounds.mean(axis=0)
    mesh.apply_translation(-center)

    # Create grid and voxelize
    return _voxelize_mesh(mesh, resolution)


def make_helix_reference(resolution: float = 1.0,
                         stock_length: float = 35.0,
                         stock_diameter: float = 35.0) -> VoxelGrid:
    """Create a DNA helix reference shape (no STL needed).

    Wider spacing between strands so the tool can reach between them.
    The helix is centered in the grid with the full stock length.
    """
    from demos.shapes import fill_dna_helix

    stock_radius = stock_diameter / 2.0

    size = [stock_diameter + 4, stock_diameter + 4, stock_diameter + 4]
    size[AX.rotary] = stock_length + 4

    grid = VoxelGrid(size_mm=tuple(size), resolution=resolution)
    fill_dna_helix(grid,
                   helix_radius=stock_radius * 0.55,   # 9.6mm from axis
                   strand_radius=stock_radius * 0.12,   # 2.1mm strand thickness
                   rung_radius=stock_radius * 0.08,     # 1.4mm rung thickness
                   pitch=stock_length / 0.75,           # ~47mm per turn (~0.75 turns)
                   rungs_per_turn=3,                    # fewer rungs = more gaps
                   axis=AX.rotary)
    return grid


def _voxelize_mesh(mesh, resolution: float) -> VoxelGrid:
    """Voxelize a trimesh mesh into a VoxelGrid."""
    bounds = mesh.bounds
    size_mm = tuple((bounds[1] - bounds[0]) + resolution * 4)  # padding

    grid = VoxelGrid(size_mm=size_mm, resolution=resolution)

    # Generate all voxel center positions
    nx, ny, nz = grid.shape
    ix = np.arange(nx)
    iy = np.arange(ny)
    iz = np.arange(nz)
    gx, gy, gz = np.meshgrid(ix, iy, iz, indexing='ij')
    indices = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    points = grid.index_to_world(indices)

    # Check which points are inside the mesh
    inside = mesh.contains(points)
    grid.data[gx.ravel()[inside], gy.ravel()[inside], gz.ravel()[inside]] = 1
    grid._dirty = True

    return grid
