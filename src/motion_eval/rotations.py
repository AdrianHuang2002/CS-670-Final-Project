"""Quaternion helpers. Stored quaternions are (w, x, y, z); SciPy uses (x, y, z, w)."""
import numpy as np
from scipy.spatial.transform import Rotation

# SMPL is Y-up, GMR and MuJoCo are Z-up: (x, y, z) -> (x, -z, y).
Y_UP_TO_Z_UP = Rotation.from_euler("x", 90, degrees=True)


def from_wxyz(quaternions):
    return Rotation.from_quat(np.asarray(quaternions, float).reshape(-1, 4)[:, [1, 2, 3, 0]])


def to_wxyz(rotation, shape):
    return rotation.as_quat()[:, [3, 0, 1, 2]].reshape(shape)


def points_to_z_up(points):
    points = np.asarray(points)
    return Y_UP_TO_Z_UP.apply(points.reshape(-1, 3)).reshape(points.shape)


def quaternions_to_z_up(quaternions):
    return to_wxyz(Y_UP_TO_Z_UP * from_wxyz(quaternions), np.shape(quaternions))


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def heading(quaternion, forward):
    """Horizontal direction (radians) of a body's local forward axis."""
    x, y = from_wxyz(quaternion).apply(forward)[0, :2]
    if np.hypot(x, y) < 1e-6:
        raise ValueError("Forward axis is vertical, so the heading is undefined")
    return float(np.arctan2(y, x))
