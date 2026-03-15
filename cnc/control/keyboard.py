"""Keyboard-based tool controller."""

import numpy as np
from pyglet.window import key

from cnc.control.interface import ToolController


class KeyboardController(ToolController):
    """Move tool with arrow keys, WASD, and space to cut."""

    def __init__(self, move_speed: float = 1.0):
        super().__init__()
        self.move_speed = move_speed
        self._keys_held: set[int] = set()

    def on_key_press(self, symbol: int, modifiers: int):
        self._keys_held.add(symbol)
        if symbol == key.SPACE:
            self.cutting = True

    def on_key_release(self, symbol: int, modifiers: int):
        self._keys_held.discard(symbol)
        if symbol == key.SPACE:
            self.cutting = False

    def update(self, dt: float):
        delta = np.zeros(3)
        speed = self.move_speed

        # Arrow keys: X/Y movement
        if key.LEFT in self._keys_held:
            delta[0] -= speed
        if key.RIGHT in self._keys_held:
            delta[0] += speed
        if key.UP in self._keys_held:
            delta[1] += speed
        if key.DOWN in self._keys_held:
            delta[1] -= speed

        # W/S: Z movement
        if key.W in self._keys_held:
            delta[2] += speed
        if key.S in self._keys_held:
            delta[2] -= speed

        if np.any(delta != 0):
            self.move_by(delta)
