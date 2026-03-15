"""Machine configuration parameters."""

from dataclasses import dataclass


@dataclass
class MachineConfig:
    """Configuration for a specific CNC machine.

    Coordinate conventions:
        X: toolhead left(-) / right(+) along gantry
        Y: bed front(-) / back(+)
        Z: spindle up(+) / down(-), Z=0 at work surface, negative = plunge
        A: rotation in degrees, axis parallel to X
    """
    name: str
    work_volume: tuple[float, float, float]  # X, Y, Z in mm
    rotary_axis: int  # 0=X, 1=Y, 2=Z — which linear axis the rotary is parallel to
    max_feedrate: float  # mm/min
    max_spindle_rpm: int
    safe_retract_z: float  # mm above work origin for safe moves (positive)

    def __repr__(self):
        return f"MachineConfig({self.name})"


# Snapmaker Artisan with rotary module
# A-axis mounts parallel to X-axis (left-right along gantry)
# Work origin (G54): set by user, typically center of stock
# Z=0 at stock surface, Z negative = plunge into material
SNAPMAKER_ARTISAN = MachineConfig(
    name="Snapmaker Artisan",
    work_volume=(400.0, 400.0, 400.0),
    rotary_axis=0,  # A-axis parallel to X
    max_feedrate=6000.0,
    max_spindle_rpm=12000,
    safe_retract_z=30.0,
)
