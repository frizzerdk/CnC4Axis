"""Machine configuration parameters."""

from dataclasses import dataclass, field


@dataclass
class Axes:
    """Semantic axis mapping — which physical axis serves which role.

    Defines the relationship between machine roles and axis indices (0=X, 1=Y, 2=Z).
    All axis-dependent code should reference these roles, never hardcoded indices.
    """
    rotary: int = 0    # workpiece long axis, A-axis rotation (X)
    cross: int = 1     # cross-feed perpendicular to rotary (Y)
    spindle: int = 2   # tool plunge axis (Z)

    @property
    def names(self) -> dict[int, str]:
        return {self.rotary: 'rotary', self.cross: 'cross', self.spindle: 'spindle'}

    @property
    def cross_section(self) -> tuple[int, int]:
        """The two axes perpendicular to the rotary axis."""
        return (self.cross, self.spindle)


@dataclass
class MachineConfig:
    """Configuration for a specific CNC machine.

    Snapmaker Artisan coordinate conventions:
        X: toolhead left(-) / right(+) along gantry
        Y: bed front(-) / back(+)
        Z: spindle up(+) / down(-), Z=0 at work surface, negative = plunge
        A: rotation in degrees, axis parallel to X
    """
    name: str
    axes: Axes = field(default_factory=Axes)
    work_volume: tuple[float, float, float] = (400.0, 400.0, 400.0)
    max_feedrate: float = 6000.0       # mm/min (linear axes)
    max_a_speed: float = 45.0          # deg/s (A-axis max rotation speed)
    max_spindle_rpm: int = 12000
    safe_retract_z: float = 30.0       # mm above work origin for safe moves

    def __repr__(self):
        return f"MachineConfig({self.name})"


# Snapmaker Artisan with rotary module
# A-axis mounts parallel to X-axis (left-right along gantry)
# Work origin (G54): set by user, typically center of stock
# Z=0 at stock surface, Z negative = plunge into material
SNAPMAKER_ARTISAN = MachineConfig(
    name="Snapmaker Artisan",
    axes=Axes(rotary=0, cross=1, spindle=2),
)
