"""G-code simulation player — steps through a program with interpolation."""

import numpy as np

from cnc.gcode.types import GCodeProgram, GMove
from cnc.sim.engine import SimEngine
from cnc.machine.config import SNAPMAKER_ARTISAN


class GCodePlayer:
    """Steps through a G-code program, driving material removal.

    Interpolates tool position between moves at a configurable speed
    multiplier. Passes machine-space coords + A-angle to SimEngine,
    which handles all frame transforms internally.
    """

    def __init__(self, program: GCodeProgram, engine: SimEngine,
                 speed_multiplier: float = 1.0):
        self.program = program
        self.engine = engine
        self.speed_multiplier = speed_multiplier

        # Current state (all in machine space)
        self.move_index: int = 0
        self.t: float = 0.0  # interpolation 0..1 within current move
        self.position: np.ndarray = np.array([0.0, 0.0, 0.0])
        self.a_angle: float = 0.0
        self.paused: bool = False
        self.finished: bool = False

        # Stats
        self.total_voxels_removed: int = 0
        self.elapsed_time: float = 0.0

        # Initialize from first move
        if self.program.moves:
            first = self.program.moves[0]
            self.position = first.target.copy()
            if first.a_angle is not None:
                self.a_angle = first.a_angle

    @property
    def progress(self) -> float:
        n = len(self.program.moves)
        if n == 0:
            return 1.0
        return min(1.0, (self.move_index + self.t) / n)

    @property
    def current_move(self) -> GMove | None:
        if self.move_index < len(self.program.moves):
            return self.program.moves[self.move_index]
        return None

    def step(self, dt: float) -> dict:
        """Advance simulation by dt seconds of real time."""
        if self.finished or self.paused or not self.program.moves:
            return {'voxels_removed': 0, 'cutting': False}

        dt_sim = dt * self.speed_multiplier
        total_removed = 0
        cutting = False

        remaining = dt_sim
        while remaining > 0 and not self.finished:
            if self.move_index >= len(self.program.moves):
                self.finished = True
                break

            move = self.program.moves[self.move_index]
            prev_target = (self.program.moves[self.move_index - 1].target
                           if self.move_index > 0
                           else np.array([0.0, 0.0, 0.0]))

            dist = np.linalg.norm(move.target - prev_target)

            # A-axis rotation distance and time
            a_target = move.a_angle if move.a_angle is not None else self.a_angle
            a_delta = abs(a_target - self.a_angle)
            a_time = a_delta / SNAPMAKER_ARTISAN.max_a_speed if a_delta > 0.01 else 0.0

            if dist < 1e-6 and a_time < 1e-6:
                # Zero-distance, zero-rotation move
                if move.a_angle is not None:
                    self.a_angle = move.a_angle
                self.position = move.target.copy()
                self.move_index += 1
                self.t = 0.0
                continue

            feedrate = move.feedrate if move.feedrate > 0 else 6000.0
            speed = feedrate / 60.0
            linear_time = dist / speed if dist > 1e-6 else 0.0
            # Move takes the longer of linear travel or A rotation
            # (machine moves all axes simultaneously, limited by slowest)
            move_duration = max(linear_time, a_time)

            time_left_in_move = move_duration * (1.0 - self.t)
            if remaining >= time_left_in_move:
                # Complete this move
                remaining -= time_left_in_move
                self.elapsed_time += time_left_in_move

                new_pos = move.target.copy()
                is_cutting = not move.is_rapid

                if move.a_angle is not None:
                    self.a_angle = move.a_angle

                if is_cutting:
                    cutting = True
                    result = self.engine.step(new_pos, self.a_angle, cutting=True)
                    total_removed += result.get('voxels_removed', 0)
                else:
                    # Rapids: update engine position tracking (no cutting)
                    self.engine.step(new_pos, self.a_angle, cutting=False)

                self.position = new_pos
                self.move_index += 1
                self.t = 0.0
            else:
                # Partial move
                dt_frac = remaining / move_duration
                self.t += dt_frac
                self.elapsed_time += remaining

                new_pos = prev_target + (move.target - prev_target) * self.t
                is_cutting = not move.is_rapid

                if move.a_angle is not None:
                    self.a_angle = move.a_angle

                if is_cutting:
                    cutting = True
                    result = self.engine.step(new_pos, self.a_angle, cutting=True)
                    total_removed += result.get('voxels_removed', 0)
                else:
                    # Rapids: update engine tracking (no cutting)
                    self.engine.step(new_pos, self.a_angle, cutting=False)

                self.position = new_pos
                remaining = 0

        self.total_voxels_removed += total_removed
        return {'voxels_removed': total_removed, 'cutting': cutting}

    def jump_to_move(self, index: int):
        index = max(0, min(index, len(self.program.moves) - 1))
        self.move_index = index
        self.t = 0.0
        if index < len(self.program.moves):
            move = self.program.moves[index]
            self.position = move.target.copy()
            if move.a_angle is not None:
                self.a_angle = move.a_angle
        self.finished = False

    def reset(self):
        self.move_index = 0
        self.t = 0.0
        self.position = np.array([0.0, 0.0, 0.0])
        self.a_angle = 0.0
        self.finished = False
        self.total_voxels_removed = 0
        self.elapsed_time = 0.0
        self.engine.reset()
        if self.program.moves:
            first = self.program.moves[0]
            self.position = first.target.copy()
            if first.a_angle is not None:
                self.a_angle = first.a_angle
