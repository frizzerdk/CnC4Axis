"""G-code command types."""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class GMove:
    """A linear move command (G0 or G1).

    Attributes:
        target: Target position [X, Y, Z] in machine coords (mm).
        feedrate: Feed rate in mm/min (0 = rapid / G0).
        a_angle: A-axis angle in degrees (None = unchanged).
        line_number: Original G-code line number for reference.
        raw: Original G-code text.
    """
    target: np.ndarray
    feedrate: float = 0.0
    a_angle: float | None = None
    line_number: int = 0
    raw: str = ""

    @property
    def is_rapid(self) -> bool:
        return self.feedrate == 0.0


@dataclass
class GCodeProgram:
    """A parsed G-code program — a sequence of moves."""
    moves: list[GMove] = field(default_factory=list)
    name: str = "unnamed"

    @property
    def total_distance(self) -> float:
        """Total tool travel distance in mm."""
        return self.cutting_distance + self.rapid_distance

    @property
    def cutting_distance(self) -> float:
        """Total distance of G1 (cutting) moves in mm."""
        dist = 0.0
        for i in range(1, len(self.moves)):
            if not self.moves[i].is_rapid:
                dist += np.linalg.norm(self.moves[i].target - self.moves[i - 1].target)
        return dist

    @property
    def rapid_distance(self) -> float:
        """Total distance of G0 (rapid) moves in mm."""
        dist = 0.0
        for i in range(1, len(self.moves)):
            if self.moves[i].is_rapid:
                dist += np.linalg.norm(self.moves[i].target - self.moves[i - 1].target)
        return dist

    @property
    def cutting_moves(self) -> int:
        """Number of non-rapid moves."""
        return sum(1 for m in self.moves if not m.is_rapid)

    @property
    def cutting_time_seconds(self) -> float:
        """Estimated time for G1 moves (linear feedrate + A rotation)."""
        from cnc.machine.config import SNAPMAKER_ARTISAN
        max_a_speed = SNAPMAKER_ARTISAN.max_a_speed
        t = 0.0
        prev_a = 0.0
        for i in range(1, len(self.moves)):
            cur_a = self.moves[i].a_angle if self.moves[i].a_angle is not None else prev_a
            if self.moves[i].is_rapid:
                prev_a = cur_a
                continue
            d = np.linalg.norm(self.moves[i].target - self.moves[i - 1].target)
            fr = self.moves[i].feedrate if self.moves[i].feedrate > 0 else 600.0
            linear_time = d / (fr / 60.0) if d > 1e-9 else 0.0
            a_time = abs(cur_a - prev_a) / max_a_speed if abs(cur_a - prev_a) > 0.01 else 0.0
            t += max(linear_time, a_time)
            prev_a = cur_a
        return t

    @property
    def rapid_time_seconds(self) -> float:
        """Estimated time for G0 moves (linear rapid + A rotation)."""
        from cnc.machine.config import SNAPMAKER_ARTISAN
        max_a_speed = SNAPMAKER_ARTISAN.max_a_speed
        rapid_speed = SNAPMAKER_ARTISAN.max_feedrate / 60.0
        t = 0.0
        prev_a = 0.0
        for i in range(1, len(self.moves)):
            cur_a = self.moves[i].a_angle if self.moves[i].a_angle is not None else prev_a
            if not self.moves[i].is_rapid:
                prev_a = cur_a
                continue
            d = np.linalg.norm(self.moves[i].target - self.moves[i - 1].target)
            linear_time = d / rapid_speed if d > 1e-9 else 0.0
            a_time = abs(cur_a - prev_a) / max_a_speed if abs(cur_a - prev_a) > 0.01 else 0.0
            t += max(linear_time, a_time)
            prev_a = cur_a
        return t

    def duration_seconds(self) -> float:
        """Estimated total machining time in seconds."""
        return self.cutting_time_seconds + self.rapid_time_seconds
