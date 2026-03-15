"""Line renderer for axes, wireframes, and toolpath visualization."""

from pathlib import Path

import moderngl
import numpy as np


SHADER_DIR = Path(__file__).parent / 'shaders'


class LineRenderer:
    """Renders colored lines."""

    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self.program = self._load_program()
        self.vao = None
        self.vbo = None
        self.vertex_count = 0

    def _load_program(self) -> moderngl.Program:
        vert_src = (SHADER_DIR / 'line.vert').read_text()
        frag_src = (SHADER_DIR / 'line.frag').read_text()
        return self.ctx.program(vertex_shader=vert_src, fragment_shader=frag_src)

    def update_lines(self, vertices: np.ndarray, colors: np.ndarray):
        """Upload line data. vertices: (N, 3), colors: (N, 3)."""
        if self.vao:
            self.vao.release()
        if self.vbo:
            self.vbo.release()

        data = np.hstack([
            np.ascontiguousarray(vertices, dtype=np.float32),
            np.ascontiguousarray(colors, dtype=np.float32),
        ])
        self.vbo = self.ctx.buffer(data.tobytes())
        self.vao = self.ctx.vertex_array(
            self.program,
            [(self.vbo, '3f 3f', 'in_position', 'in_color')],
        )
        self.vertex_count = len(vertices)

    def render(self, model: np.ndarray, view: np.ndarray, projection: np.ndarray,
               line_width: float = 1.0):
        if self.vao is None or self.vertex_count == 0:
            return

        # OpenGL expects column-major; numpy is row-major — transpose
        self.program['model'].write(np.ascontiguousarray(model.T, dtype=np.float32).tobytes())
        self.program['view'].write(np.ascontiguousarray(view.T, dtype=np.float32).tobytes())
        self.program['projection'].write(np.ascontiguousarray(projection.T, dtype=np.float32).tobytes())

        self.ctx.line_width = line_width
        self.vao.render(moderngl.LINES)

    def release(self):
        if self.vao:
            self.vao.release()
        if self.vbo:
            self.vbo.release()
        self.program.release()


def make_axis_lines(size: float = 50.0) -> tuple[np.ndarray, np.ndarray]:
    """Create XYZ axis indicator lines."""
    verts = np.array([
        [0, 0, 0], [size, 0, 0],   # X
        [0, 0, 0], [0, size, 0],   # Y
        [0, 0, 0], [0, 0, size],   # Z
    ], dtype=np.float32)
    colors = np.array([
        [1, 0, 0], [1, 0, 0],   # X = red
        [0, 1, 0], [0, 1, 0],   # Y = green
        [0, 0, 1], [0, 0, 1],   # Z = blue
    ], dtype=np.float32)
    return verts, colors


# Axis label endpoints for text overlay projection
AXIS_LABEL_POINTS = {
    'X': np.array([1, 0, 0], dtype=np.float32),
    'Y': np.array([0, 1, 0], dtype=np.float32),
    'Z': np.array([0, 0, 1], dtype=np.float32),
}


def make_chuck_lines(axis: int, position: float, radius: float,
                     n_jaws: int = 3,
                     jaw_length: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Create lines representing a 3-jaw chuck at a given position along an axis.

    Args:
        axis: Which axis the chuck sits on (0=X, 1=Y, 2=Z).
        position: Position along that axis.
        radius: Radius of the workpiece at the chuck.
        n_jaws: Number of jaws (default 3).
        jaw_length: How far the jaws extend beyond the workpiece radius.
    """
    # The two cross-section axes perpendicular to the main axis
    cross = [i for i in range(3) if i != axis]
    ca, cb = cross[0], cross[1]

    lines = []
    color = [0.6, 0.6, 0.0]  # yellow

    for i in range(n_jaws):
        angle = 2 * np.pi * i / n_jaws
        da = np.cos(angle)
        db = np.sin(angle)

        inner = [0.0, 0.0, 0.0]
        outer = [0.0, 0.0, 0.0]
        inner[axis] = position
        outer[axis] = position
        inner[ca] = radius * da
        inner[cb] = radius * db
        outer[ca] = (radius + jaw_length) * da
        outer[cb] = (radius + jaw_length) * db

        # Radial line
        lines.append([list(inner), list(outer)])

        # Cross-bar at the tip
        perp_a = -db
        perp_b = da
        bar_half = jaw_length * 0.4
        p0 = list(outer)
        p1 = list(outer)
        p0[ca] = outer[ca] - perp_a * bar_half
        p0[cb] = outer[cb] - perp_b * bar_half
        p1[ca] = outer[ca] + perp_a * bar_half
        p1[cb] = outer[cb] + perp_b * bar_half
        lines.append([p0, p1])

    # Ring around the chuck
    n_seg = 24
    r_outer = radius + jaw_length
    for i in range(n_seg):
        a0 = 2 * np.pi * i / n_seg
        a1 = 2 * np.pi * (i + 1) / n_seg
        p0 = [0.0, 0.0, 0.0]
        p1 = [0.0, 0.0, 0.0]
        p0[axis] = position
        p1[axis] = position
        p0[ca] = r_outer * np.cos(a0)
        p0[cb] = r_outer * np.sin(a0)
        p1[ca] = r_outer * np.cos(a1)
        p1[cb] = r_outer * np.sin(a1)
        lines.append([p0, p1])

    verts = np.array([p for line in lines for p in line], dtype=np.float32)
    colors = np.array([color] * len(verts), dtype=np.float32)
    return verts, colors


def make_grid_lines(size: float = 100.0, spacing: float = 10.0,
                    z: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Create a floor grid on the XY plane (Z-up convention)."""
    lines = []
    n = int(size / spacing)
    half = n * spacing / 2.0
    color = [0.3, 0.3, 0.3]

    for i in range(-n, n + 1):
        v = i * spacing
        lines.append([[v, -half, z], [v, half, z]])   # lines along Y
        lines.append([[-half, v, z], [half, v, z]])   # lines along X

    verts = np.array([p for line in lines for p in line], dtype=np.float32)
    colors = np.array([color] * len(verts), dtype=np.float32)
    return verts, colors
