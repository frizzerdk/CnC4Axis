"""Coordinate transforms between machine, workpiece, and voxel spaces."""

import numpy as np

from cnc.machine.config import SNAPMAKER_ARTISAN


def rotation_matrix_axis(angle_deg: float, axis: int) -> np.ndarray:
    """3x3 rotation matrix around the given axis (0=X, 1=Y, 2=Z)."""
    a = np.radians(angle_deg)
    c, s = np.cos(a), np.sin(a)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    elif axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    else:
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def machine_to_workpiece(position: np.ndarray, a_angle_deg: float,
                         rotary_axis: int | None = None) -> np.ndarray:
    """Transform a point from machine coords to workpiece coords.

    When the A-axis rotates the workpiece by a_angle_deg, the tool
    appears to rotate by -a_angle_deg relative to the workpiece.
    """
    if rotary_axis is None:
        rotary_axis = SNAPMAKER_ARTISAN.axes.rotary
    rot = rotation_matrix_axis(-a_angle_deg, axis=rotary_axis)
    return rot @ np.asarray(position, dtype=np.float64)


def workpiece_to_machine(position: np.ndarray, a_angle_deg: float,
                         rotary_axis: int | None = None) -> np.ndarray:
    """Transform a point from workpiece coords to machine coords."""
    if rotary_axis is None:
        rotary_axis = SNAPMAKER_ARTISAN.axes.rotary
    rot = rotation_matrix_axis(a_angle_deg, axis=rotary_axis)
    return rot @ np.asarray(position, dtype=np.float64)


def rotate_footprint(offsets: np.ndarray, a_angle_deg: float,
                     rotary_axis: int | None = None) -> np.ndarray:
    """Rotate tool footprint offsets to match the tool orientation in workpiece space.

    The footprint is defined with the spindle along Z (axis 2).
    When the workpiece rotates by A, the tool direction in workpiece space
    is rotation(-A) @ [0,0,1]. The footprint offsets must be rotated
    the same way so they align with the tool's actual cutting direction.

    For 90-degree multiples this is an exact integer permutation.
    For arbitrary angles, offsets are rounded to nearest integer.

    Args:
        offsets: (N, 3) int array of voxel index offsets.
        a_angle_deg: A-axis angle in degrees.
        rotary_axis: Which axis the A-axis rotates around (default: config).

    Returns:
        (N, 3) int array of rotated offsets.
    """
    if rotary_axis is None:
        rotary_axis = SNAPMAKER_ARTISAN.axes.rotary
    angle = a_angle_deg % 360
    if angle == 0.0:
        return offsets

    rot = rotation_matrix_axis(-a_angle_deg, axis=rotary_axis)
    rotated = (rot @ offsets.astype(np.float64).T).T
    return np.round(rotated).astype(np.int64)


def workpiece_model_matrix(a_angle_deg: float,
                           rotary_axis: int | None = None) -> np.ndarray:
    """4x4 model matrix that rotates workpiece geometry into machine space.

    Use this to render the voxel mesh (in workpiece coords) in the machine
    frame where the tool always approaches from Z+.
    """
    if rotary_axis is None:
        rotary_axis = SNAPMAKER_ARTISAN.axes.rotary
    rot3 = rotation_matrix_axis(a_angle_deg, axis=rotary_axis)
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = rot3.astype(np.float32)
    return m
