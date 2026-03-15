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
        dist = 0.0
        for i in range(1, len(self.moves)):
            dist += np.linalg.norm(self.moves[i].target - self.moves[i - 1].target)
        return dist

    @property
    def cutting_moves(self) -> int:
        """Number of non-rapid moves."""
        return sum(1 for m in self.moves if not m.is_rapid)

    def duration_seconds(self) -> float:
        """Estimated total machining time in seconds."""
        t = 0.0
        for i in range(1, len(self.moves)):
            d = np.linalg.norm(self.moves[i].target - self.moves[i - 1].target)
            if d < 1e-9:
                continue
            fr = self.moves[i].feedrate if self.moves[i].feedrate > 0 else 6000.0  # rapid ~6m/min
            t += d / (fr / 60.0)  # fr is mm/min, convert to mm/s
        return t
