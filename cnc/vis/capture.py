"""Offscreen rendering and image/animation capture."""

from pathlib import Path

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cnc.vis.camera import ArcballCamera
from cnc.vis.mesh_renderer import MeshRenderer
from cnc.vis.line_renderer import (
    LineRenderer, make_axis_lines, make_grid_lines, make_chuck_lines,
    AXIS_LABEL_POINTS,
)


def _project_to_screen(point_3d, model, view, proj, width, height):
    """Project a 3D world point to 2D screen coordinates."""
    p = np.array([*point_3d, 1.0], dtype=np.float64)
    clip = proj @ view @ model @ p
    if abs(clip[3]) < 1e-10:
        return None
    ndc = clip[:3] / clip[3]
    sx = (ndc[0] * 0.5 + 0.5) * width
    sy = (1.0 - (ndc[1] * 0.5 + 0.5)) * height  # flip Y for image coords
    return (int(sx), int(sy))


def _draw_axis_labels(img, model, view, proj, axis_size):
    """Draw axis name labels (X, Y, Z) on the image."""
    draw = ImageDraw.Draw(img)
    width, height = img.size

    label_colors = {'X': (255, 80, 80), 'Y': (80, 255, 80), 'Z': (80, 80, 255)}

    try:
        font = ImageFont.truetype("consola.ttf", 16)
    except (OSError, IOError):
        try:
            font = ImageFont.truetype("DejaVuSansMono.ttf", 16)
        except (OSError, IOError):
            font = ImageFont.load_default()

    for name, direction in AXIS_LABEL_POINTS.items():
        tip = direction * axis_size * 1.15  # slightly past the axis tip
        screen = _project_to_screen(tip, model, view, proj, width, height)
        if screen is None:
            continue
        sx, sy = screen
        if 0 <= sx < width and 0 <= sy < height:
            draw.text((sx - 4, sy - 8), name, fill=label_colors[name], font=font)

    return img


class OffscreenRenderer:
    """Renders scenes to images without a window."""

    def __init__(self, width: int = 800, height: int = 600):
        self.width = width
        self.height = height
        self.ctx = moderngl.create_standalone_context(require=330)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # Create framebuffer
        self.color_buf = self.ctx.texture((width, height), 4)
        self.depth_buf = self.ctx.depth_renderbuffer((width, height))
        self.fbo = self.ctx.framebuffer(
            color_attachments=[self.color_buf],
            depth_attachment=self.depth_buf,
        )

        self.camera = ArcballCamera(distance=80.0, azimuth=45.0, elevation=30.0)
        self.mesh_renderer = MeshRenderer(self.ctx)
        self.line_renderer = LineRenderer(self.ctx)

        # Model matrix for stock mesh (e.g., workpiece rotation)
        self.model_matrix: np.ndarray = np.eye(4, dtype=np.float32)

        # Overlays that rotate with the stock (use model_matrix)
        self.overlay_renderers: list[tuple[MeshRenderer, dict]] = []
        # Overlays in machine space (use identity) — e.g., tool
        self.machine_overlay_renderers: list[tuple[MeshRenderer, dict]] = []

        self.axis_size = 20.0
        self.grid_z = -15.0  # floor grid Z position (below workpiece)
        self.show_labels = True
        self._scene_lines_dirty = True
        self._chuck_lines: list[tuple[np.ndarray, np.ndarray]] = []
        self._rebuild_scene_lines()

    def _rebuild_scene_lines(self):
        axis_v, axis_c = make_axis_lines(self.axis_size)
        grid_v, grid_c = make_grid_lines(80.0, 10.0, z=self.grid_z)
        parts_v = [axis_v, grid_v]
        parts_c = [axis_c, grid_c]
        for cv, cc in self._chuck_lines:
            parts_v.append(cv)
            parts_c.append(cc)
        verts = np.vstack(parts_v)
        colors = np.vstack(parts_c)
        self.line_renderer.update_lines(verts, colors)
        self._scene_lines_dirty = False

    def add_chuck(self, axis: int = 0, position: float = 0.0,
                  radius: float = 12.0, n_jaws: int = 3,
                  jaw_length: float = 5.0):
        """Add a chuck visualization at the given position along an axis."""
        cv, cc = make_chuck_lines(axis, position, radius, n_jaws, jaw_length)
        self._chuck_lines.append((cv, cc))
        self._scene_lines_dirty = True

    def add_overlay(self, color: tuple = (0.2, 0.8, 0.2),
                    alpha: float = 0.3, machine_space: bool = False) -> MeshRenderer:
        """Add an overlay mesh renderer.

        Args:
            machine_space: If True, rendered with identity model (e.g., tool).
                           If False, rendered with model_matrix (rotates with stock).
        """
        renderer = MeshRenderer(self.ctx)
        target = self.machine_overlay_renderers if machine_space else self.overlay_renderers
        target.append((renderer, {'color': color, 'alpha': alpha}))
        return renderer

    def render_frame(self) -> Image.Image:
        """Render one frame and return as PIL Image."""
        if self._scene_lines_dirty:
            self._rebuild_scene_lines()

        self.fbo.use()
        self.ctx.clear(0.15, 0.15, 0.18, 1.0)

        aspect = self.width / self.height
        view = self.camera.view_matrix()
        proj = self.camera.projection_matrix(aspect)
        identity = np.eye(4, dtype=np.float32)
        cam_pos = self.camera.position

        # Scene lines (grid, axes, chucks) — machine space
        self.line_renderer.render(identity, view, proj)

        # Stock mesh — rotated by model_matrix (workpiece rotation)
        self.mesh_renderer.render(self.model_matrix, view, proj, cam_pos)

        # Overlays that rotate with the stock
        for renderer, params in self.overlay_renderers:
            self.ctx.enable(moderngl.BLEND)
            renderer.render(self.model_matrix, view, proj, cam_pos, **params)
            self.ctx.disable(moderngl.BLEND)

        # Machine-space overlays (tool) — identity model
        for renderer, params in self.machine_overlay_renderers:
            self.ctx.enable(moderngl.BLEND)
            renderer.render(identity, view, proj, cam_pos, **params)
            self.ctx.disable(moderngl.BLEND)

        # Read pixels
        data = self.fbo.read(components=4)
        img = Image.frombytes('RGBA', (self.width, self.height), data)
        img = img.transpose(Image.FLIP_TOP_BOTTOM)

        # Draw axis labels as 2D text overlay
        if self.show_labels:
            img = _draw_axis_labels(img, identity, view, proj, self.axis_size)

        return img

    def save_screenshot(self, path: str | Path) -> Path:
        """Render and save a screenshot."""
        path = Path(path)
        img = self.render_frame()
        img.save(path)
        return path

    def save_turntable(self, path: str | Path, n_frames: int = 36,
                       duration_ms: int = 80) -> Path:
        """Save an animated GIF of a full 360-degree turntable rotation."""
        path = Path(path)
        frames = []
        original_azimuth = self.camera.azimuth

        for i in range(n_frames):
            self.camera.azimuth = original_azimuth + (360.0 * i / n_frames)
            frame = self.render_frame()
            frames.append(frame.convert('RGB'))

        self.camera.azimuth = original_azimuth

        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
        )
        return path

    def release(self):
        self.mesh_renderer.release()
        self.line_renderer.release()
        for r, _ in self.overlay_renderers:
            r.release()
        self.fbo.release()
        self.color_buf.release()
        self.depth_buf.release()
        self.ctx.release()


def capture_grid(grid, path: str = "screenshot.png",
                 turntable: bool = False, **kwargs):
    """Quick helper: render a voxel grid and save to file."""
    from cnc.surface.marching_cubes import extract_surface

    renderer = OffscreenRenderer(width=800, height=600)

    center = grid.origin + grid.size_mm / 2.0
    renderer.camera.target = center
    renderer.camera.distance = float(np.linalg.norm(grid.size_mm)) * 1.5

    result = extract_surface(grid)
    if result:
        verts, faces, normals = result
        renderer.mesh_renderer.update_mesh(verts, faces, normals)

    if turntable:
        out = renderer.save_turntable(path, **kwargs)
    else:
        out = renderer.save_screenshot(path)

    renderer.release()
    return out
