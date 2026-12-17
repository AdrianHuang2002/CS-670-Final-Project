"""Motion metrics in SI units. Missing frames are never bridged or filled in."""
import numpy as np

from .common import FPS


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rms(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x * x))) if len(x) else float("nan")


def runs(frames, valid):
    """Positions of each uninterrupted stretch of valid frames."""
    positions = np.flatnonzero(valid)
    breaks = np.flatnonzero(np.diff(np.asarray(frames)[positions]) != 1) + 1
    return [run for run in np.split(positions, breaks) if len(run)]


def derivative(x, frames, valid, order=1):
    """Repeated central differences inside each run; unreliable run ends become NaN."""
    x = np.asarray(x, float)
    result = np.full_like(x, np.nan)
    for run in runs(frames, valid):
        if len(run) < 2 * order + 1:
            continue
        part = x[run]
        for _ in range(order):
            part = np.gradient(part, 1 / FPS, axis=0, edge_order=2)
        result[run] = part
        if order > 1:
            result[run[:order]] = result[run[-order:]] = np.nan
    return result


def mpjpe(predicted, reference, valid):
    """Mean joint distance after moving both pelvises to the origin."""
    error = (predicted - predicted[:, :1]) - (reference - reference[:, :1])
    return float(norm(error)[valid].mean())


def root_errors(predicted, reference, frames, valid, anchor):
    """Root path errors after matching the position at one shared frame."""
    displacement = (predicted - predicted[anchor]) - (reference - reference[anchor])
    velocity = derivative(predicted, frames, valid) - derivative(reference, frames, valid)
    return rms(norm(displacement[valid])), rms(norm(velocity))


def acceleration_error(predicted, reference, frames, valid):
    return rms(norm(derivative(predicted, frames, valid, 2) - derivative(reference, frames, valid, 2)))


def foot_sliding(feet, contacts, frames, valid):
    """Mean horizontal foot speed between consecutive frames in contact."""
    usable = (np.asarray(contacts, bool) & np.asarray(valid, bool)[:, None])
    pairs = usable[1:] & usable[:-1] & (np.diff(frames) == 1)[:, None]
    speed = norm(np.diff(np.asarray(feet, float)[:, :, :2], axis=0)) * FPS
    return float(speed[pairs].mean()) if pairs.any() else float("nan")


def joint_error(predicted, reference, valid):
    difference = (predicted - reference + np.pi) % (2 * np.pi) - np.pi
    return float(np.abs(difference[valid]).mean())


def joint_smoothness(angles, frames, valid):
    """RMS joint acceleration and jerk."""
    angles = np.asarray(angles, float).copy()
    for run in runs(frames, valid):
        angles[run] = np.unwrap(angles[run], axis=0)
    return rms(derivative(angles, frames, valid, 2)), rms(derivative(angles, frames, valid, 3))


def limit_violations(angles, limits, valid, tolerance=1e-5):
    """Share of joint samples outside the robot's limits."""
    outside = (angles < limits[:, 0] - tolerance) | (angles > limits[:, 1] + tolerance)
    return float(outside[valid].mean())
