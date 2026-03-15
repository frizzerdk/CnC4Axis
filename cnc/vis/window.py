"""Main application window using pyglet + moderngl."""

import moderngl
import numpy as np
import pyglet
from pyglet import gl
from pyglet.window import key, mouse

from cnc.vis.camera import ArcballCamera
from cnc.vis.mesh_renderer import MeshRenderer
from cnc.vis.line_renderer import LineRenderer, make_axis_lines, make_grid_lines


class Viewport:
    """A 3D viewport that can render meshes, lines, and overlays."""

    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self.camera = ArcballCamera(distance=80.0, azimuth=45.0, elevation=30.0)
        self.mesh_renderer = MeshRenderer(ctx)
        self.line_renderer = LineRenderer(ctx)
        self._setup_scene_lines()

        # Model matrix applied to mesh (e.g., workpiece rotation)
        self.model_matrix: np.ndarray = np.eye(4, dtype=np.float32)

        # Additional mesh renderers for overlays (target shape, tool, etc.)
        self.overlay_renderers: list[tuple[MeshRenderer, dict]] = []

    def _setup_scene_lines(self):
        axis_v, axis_c = make_axis_lines(20.0)
        grid_v, grid_c = make_grid_lines(80.0, 10.0, z=-15.0)
        verts = np.vstack([axis_v, grid_v])
        colors = np.vstack([axis_c, grid_c])
        self.line_renderer.update_lines(verts, colors)

    def add_overlay(self, color: tuple = (0.2, 0.8, 0.2),
                    alpha: float = 0.3) -> MeshRenderer:
        """Add an overlay mesh renderer (e.g., for target shape)."""
        renderer = MeshRenderer(self.ctx)
        self.overlay_renderers.append((renderer, {'color': color, 'alpha': alpha}))
        return renderer

    def render(self, width: int, height: int):
        aspect = width / max(height, 1)
        view = self.camera.view_matrix()
        proj = self.camera.projection_matrix(aspect)
        identity = np.eye(4, dtype=np.float32)
        cam_pos = self.camera.position

        # Lines (grid + axes) — always in world/machine space
        self.line_renderer.render(identity, view, proj)

        # Main mesh (stock) — uses model_matrix (e.g., workpiece rotation)
        self.mesh_renderer.render(self.model_matrix, view, proj, cam_pos)

        # Overlay meshes (target, tool, etc.)
        for renderer, params in self.overlay_renderers:
            self.ctx.enable(moderngl.BLEND)
            renderer.render(self.model_matrix, view, proj, cam_pos, **params)
            self.ctx.disable(moderngl.BLEND)

    def release(self):
        self.mesh_renderer.release()
        self.line_renderer.release()
        for renderer, _ in self.overlay_renderers:
            renderer.release()


class InfoPanel:
    """Simple text overlay showing parameters."""

    def __init__(self, window: pyglet.window.Window):
        self.window = window
        self.entries: dict[str, str] = {}
        self.batch = pyglet.graphics.Batch()
        self.labels: dict[str, pyglet.text.Label] = {}

    def set(self, key_name: str, value: str):
        self.entries[key_name] = value

    def render(self):
        x = 10
        y = self.window.height - 20

        # Recreate labels each frame (simple approach)
        for label in self.labels.values():
            label.delete()
        self.labels.clear()

        self.batch = pyglet.graphics.Batch()
        for i, (k, v) in enumerate(self.entries.items()):
            label = pyglet.text.Label(
                f"{k}: {v}",
                font_name='Consolas',
                font_size=12,
                x=x, y=y - i * 18,
                color=(220, 220, 220, 255),
                batch=self.batch,
            )
            self.labels[k] = label

        self.batch.draw()


class CNCWindow(pyglet.window.Window):
    """Main application window with 3D viewport and info panel."""

    def __init__(self, width=1280, height=800, **kwargs):
        super().__init__(width=width, height=height, caption='CnC Viewer',
                         resizable=True, **kwargs)
        self.ctx = moderngl.create_context(require=330)
        self.ctx.enable(moderngl.DEPTH_TEST)
        # Disable face culling — marching cubes winding may vary
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        self.view3d = Viewport(self.ctx)
        self.panel = InfoPanel(self)

        self._mouse_dragging = False
        self._mouse_panning = False
        self._last_mouse = (0, 0)

        # Callback for key events
        self.on_key_callback = None

    def on_draw(self):
        self.clear()  # pyglet clear — ensures the window buffer is cleared
        self.ctx.clear(0.15, 0.15, 0.18, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.fbo.use()  # ensure we render to the default framebuffer
        self.view3d.render(self.width, self.height)

        # Draw panel overlay (2D, no depth test)
        self.ctx.disable(moderngl.DEPTH_TEST)
        # Restore pyglet GL state for text rendering
        self._restore_pyglet_gl_state()
        self.panel.render()

    def _restore_pyglet_gl_state(self):
        """Restore OpenGL state that pyglet's text rendering expects."""
        gl.glUseProgram(0)
        gl.glBindVertexArray(0)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        if buttons & mouse.LEFT:
            self.view3d.camera.orbit(-dx * 0.5, dy * 0.5)
        elif buttons & mouse.RIGHT:
            self.view3d.camera.pan(dx, dy)

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        factor = 0.9 if scroll_y > 0 else 1.1
        self.view3d.camera.zoom(factor)

    def on_key_press(self, symbol, modifiers):
        if symbol == key.ESCAPE:
            self.close()
        if self.on_key_callback:
            self.on_key_callback(symbol, modifiers)

    def on_resize(self, width, height):
        self.ctx.viewport = (0, 0, width, height)
        return pyglet.event.EVENT_HANDLED

    def release(self):
        self.view3d.release()
