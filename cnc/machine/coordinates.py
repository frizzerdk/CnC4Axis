"""Coordinate transforms between machine, workpiece, and voxel spaces."""

import numpy as np


def rotation_matrix_y(angle_deg: float) -> np.ndarray:
    """3x3 rotation matrix around the Y axis."""
    a = np.radians(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c],
    ], dtype=np.float64)


def rotation_matrix_axis(angle_deg: float, axis: int = 1) -> np.ndarray:
    """3x3 rotation matrix around the given axis (0=X, 1=Y, 2=Z)."""
    a = np.radians(angle_deg)
    c, s = np.cos(a), np.sin(a)
    if axis == 0:  # X
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    elif axis == 1:  # Y
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    else:  # Z
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def machine_to_workpiece(position: np.ndarray, a_angle_deg: float,
                         rotary_axis: int = 1) -> np.ndarray:
    """Transform a point from machine coords to workpiece coords.

    When the A-axis rotates the workpiece by a_angle_deg, the tool
    appears to rotate by -a_angle_deg relative to the workpiece.
    """
    rot = rotation_matrix_axis(-a_angle_deg, axis=rotary_axis)
    return rot @ np.asarray(position, dtype=np.float64)


def workpiece_to_machine(position: np.ndarray, a_angle_deg: float,
                         rotary_axis: int = 1) -> np.ndarray:
    """Transform a point from workpiece coords to machine coords."""
    rot = rotation_matrix_axis(a_angle_deg, axis=rotary_axis)
    return rot @ np.asarray(position, dtype=np.float64)
