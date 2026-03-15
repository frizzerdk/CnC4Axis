"""Shared setup for demos."""

import numpy as np

from cnc.machine.config import SNAPMAKER_ARTISAN

AX = SNAPMAKER_ARTISAN.axes
STOCK_RADIUS = 12.0
CHUCK_JAW_LEN = 5.0


def stock_size(length: float = 70.0, cross: float = 30.0) -> tuple[float, float, float]:
    """Build a stock size tuple aligned to the rotary axis."""
    s = [cross, cross, cross]
    s[AX.rotary] = length
    return tuple(s)


def setup_renderer(r, grid, radius=STOCK_RADIUS):
    """Point camera at workpiece center and add chucks at both ends."""
    center = grid.origin + grid.size_mm / 2.0
    r.camera.target = center
    r.camera.distance = float(np.linalg.norm(grid.size_mm)) * 1.8

    ax_min = grid.origin[AX.rotary]
    ax_max = grid.origin[AX.rotary] + grid.size_mm[AX.rotary]
    r.add_chuck(axis=AX.rotary, position=ax_min, radius=radius, jaw_length=CHUCK_JAW_LEN)
    r.add_chuck(axis=AX.rotary, position=ax_max, radius=radius, jaw_length=CHUCK_JAW_LEN)
