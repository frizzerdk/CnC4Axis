"""Abstract tool controller interface."""

from abc import ABC, abstractmethod

import numpy as np


class ToolController(ABC):
    """Abstract interface for controlling a CNC tool.

    Implementations can be keyboard, mouse, scripted path, or G-code replay.
    """

    def __init__(self):
        self.position = np.array([0.0, 0.0, 30.0])  # tool tip in world coords
        self.cutting = False

    @abstractmethod
    def update(self, dt: float):
        """Update tool state. Called each frame."""
        ...

    def move_to(self, position: np.ndarray):
        self.position = np.asarray(position, dtype=np.float64).copy()

    def move_by(self, delta: np.ndarray):
        self.position += np.asarray(delta, dtype=np.float64)

    def set_cutting(self, active: bool):
        self.cutting = active
