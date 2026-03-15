"""Arcball camera for 3D viewport.

Coordinate convention matches the CNC machine:
  X = left/right, Y = front/back, Z = up/down
  Camera uses Z-up.
"""

import numpy as np


class ArcballCamera:
    """Orbit camera around a target point. Z-up convention."""

    def __init__(self, target: np.ndarray | None = None, distance: float = 100.0,
                 azimuth: float = 45.0, elevation: float = 30.0):
        self.target = np.array(target if target is not None else [0, 0, 0],
                               dtype=np.float64)
        self.distance = distance
        self.azimuth = azimuth    # degrees, horizontal rotation (0=looking along +Y)
        self.elevation = elevation  # degrees, vertical angle above XY plane
        self.fov = 45.0
        self.near = 0.1
        self.far = 10000.0

    @property
    def position(self) -> np.ndarray:
        az = np.radians(self.azimuth)
        el = np.radians(self.elevation)
        # Z-up: camera orbits in XY plane, elevated along Z
        x = self.distance * np.cos(el) * np.sin(az)
        y = self.distance * np.cos(el) * np.cos(az)
        z = self.distance * np.sin(el)
        return self.target + np.array([x, y, z])

    def view_matrix(self) -> np.ndarray:
        return look_at(self.position, self.target, np.array([0, 0, 1]))

    def projection_matrix(self, aspect: float) -> np.ndarray:
        return perspective(self.fov, aspect, self.near, self.far)

    def orbit(self, d_azimuth: float, d_elevation: float):
        self.azimuth += d_azimuth
        self.elevation = np.clip(self.elevation + d_elevation, -89.0, 89.0)

    def zoom(self, factor: float):
        self.distance *= factor
        self.distance = max(1.0, self.distance)

    def pan(self, dx: float, dy: float):
        """Pan the camera target in screen-aligned directions."""
        az = np.radians(self.azimuth)
        # Right vector in XY plane
        right = np.array([np.cos(az), -np.sin(az), 0])
        up = np.array([0, 0, 1])
        scale = self.distance * 0.002
        self.target += right * dx * scale + up * dy * scale


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Create a view matrix looking from eye toward target."""
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    s_len = np.linalg.norm(s)
    if s_len < 1e-10:
        # Looking straight up/down — pick an arbitrary right vector
        s = np.array([1, 0, 0], dtype=np.float64)
    else:
        s = s / s_len
    u = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, 0:3] = s
    m[1, 0:3] = u
    m[2, 0:3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Create a perspective projection matrix."""
    f = 1.0 / np.tan(np.radians(fov_deg) / 2.0)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m
