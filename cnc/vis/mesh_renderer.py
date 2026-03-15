"""Mesh renderer using moderngl with Phong shading."""

from pathlib import Path

import moderngl
import numpy as np


SHADER_DIR = Path(__file__).parent / 'shaders'


class MeshRenderer:
    """Renders triangle meshes with Phong lighting."""

    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self.vao = None
        self.vbo = None
        self.ibo = None
        self.program = self._load_program()
        self.vertex_count = 0
        self.index_count = 0

    def _load_program(self) -> moderngl.Program:
        vert_src = (SHADER_DIR / 'mesh.vert').read_text()
        frag_src = (SHADER_DIR / 'mesh.frag').read_text()
        return self.ctx.program(vertex_shader=vert_src, fragment_shader=frag_src)

    def update_mesh(self, vertices: np.ndarray, faces: np.ndarray,
                    normals: np.ndarray):
        """Upload new mesh data to the GPU.

        Args:
            vertices: (V, 3) float32 positions.
            faces: (F, 3) int32 triangle indices.
            normals: (V, 3) float32 per-vertex normals.
        """
        # Release old buffers
        if self.vao:
            self.vao.release()
        if self.vbo:
            self.vbo.release()
        if self.ibo:
            self.ibo.release()

        vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        normals = np.ascontiguousarray(normals, dtype=np.float32)
        faces = np.ascontiguousarray(faces, dtype=np.int32)

        # Interleave position + normal
        vertex_data = np.hstack([vertices, normals]).astype(np.float32)
        self.vbo = self.ctx.buffer(vertex_data.tobytes())
        self.ibo = self.ctx.buffer(faces.tobytes())

        self.vao = self.ctx.vertex_array(
            self.program,
            [(self.vbo, '3f 3f', 'in_position', 'in_normal')],
            index_buffer=self.ibo,
            index_element_size=4,
        )
        self.vertex_count = len(vertices)
        self.index_count = len(faces) * 3

    def render(self, model: np.ndarray, view: np.ndarray, projection: np.ndarray,
               camera_pos: np.ndarray, color: tuple = (0.7, 0.5, 0.3),
               alpha: float = 1.0, light_dir: tuple = (0.5, 1.0, 0.8)):
        """Render the mesh."""
        if self.vao is None or self.index_count == 0:
            return

        # OpenGL expects column-major; numpy is row-major — transpose
        self.program['model'].write(np.ascontiguousarray(model.T, dtype=np.float32).tobytes())
        self.program['view'].write(np.ascontiguousarray(view.T, dtype=np.float32).tobytes())
        self.program['projection'].write(np.ascontiguousarray(projection.T, dtype=np.float32).tobytes())

        light = np.array(light_dir, dtype=np.float32)
        light = light / np.linalg.norm(light)
        self.program['light_dir'].write(light.tobytes())
        self.program['light_color'].value = (1.0, 1.0, 1.0)
        self.program['object_color'].value = color
        self.program['camera_pos'].write(np.asarray(camera_pos, dtype=np.float32).tobytes())
        self.program['alpha'].value = alpha

        self.vao.render(moderngl.TRIANGLES)

    def release(self):
        if self.vao:
            self.vao.release()
        if self.vbo:
            self.vbo.release()
        if self.ibo:
            self.ibo.release()
        self.program.release()
