"""Shared utilities for demo visualization."""

import numpy as np
import pyglet

from cnc.voxel.grid import VoxelGrid
from cnc.surface.marching_cubes import extract_surface
from cnc.vis.window import CNCWindow


def show_grid(grid: VoxelGrid, title: str = "CnC Viewer",
              overlays: list[tuple[VoxelGrid, tuple, float]] | None = None):
    """Show a voxel grid in an interactive 3D viewer.

    Args:
        grid: The voxel grid to display.
        title: Window title.
        overlays: Optional list of (grid, color_rgb, alpha) to show as overlays.
    """
    window = CNCWindow(width=1024, height=768)
    window.set_caption(title)

    # Point camera at workpiece center
    center = grid.origin + grid.size_mm / 2.0
    window.view3d.camera.target = center
    window.view3d.camera.distance = np.linalg.norm(grid.size_mm) * 1.5

    # Main mesh
    result = extract_surface(grid)
    if result:
        verts, faces, normals = result
        window.view3d.mesh_renderer.update_mesh(verts, faces, normals)

    # Overlay meshes
    if overlays:
        for overlay_grid, color, alpha in overlays:
            renderer = window.view3d.add_overlay(color=color, alpha=alpha)
            result = extract_surface(overlay_grid)
            if result:
                verts, faces, normals = result
                renderer.update_mesh(verts, faces, normals)

    # Show stats in panel
    window.panel.set("Grid", f"{grid.shape[0]}x{grid.shape[1]}x{grid.shape[2]}")
    window.panel.set("Resolution", f"{grid.resolution} mm")
    window.panel.set("Material", f"{grid.count_material():,} voxels")
    window.panel.set("Fill", f"{grid.fill_fraction()*100:.1f}%")
    if result:
        window.panel.set("Triangles", f"{len(faces):,}")

    pyglet.app.run()


def show_mesh(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray,
              title: str = "Mesh Viewer"):
    """Show a triangle mesh directly."""
    window = CNCWindow(width=1024, height=768)
    window.set_caption(title)

    center = (vertices.max(axis=0) + vertices.min(axis=0)) / 2.0
    extent = np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0))
    window.view3d.camera.target = center
    window.view3d.camera.distance = extent * 1.5

    window.view3d.mesh_renderer.update_mesh(vertices, faces, normals)

    window.panel.set("Vertices", f"{len(vertices):,}")
    window.panel.set("Triangles", f"{len(faces):,}")

    pyglet.app.run()
