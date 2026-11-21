"""Time-aware human, robot, and future prediction metrics (SI units)."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def _runs(indices, valid):
    indices = np.asarray(indices, dtype=int)
    valid = np.asarray(valid, dtype=bool)
    if len(indices) != len(valid):
        raise ValueError("index/mask length mismatch")
    loc = np.flatnonzero(valid)
    return [r for r in np.split(loc, np.flatnonzero(np.diff(indices[loc]) != 1) + 1) if len(r)]


def derivative(values, fps, indices=None, valid=None, order=1):
    """Centered finite differences only inside contiguous valid runs."""
    values = np.asarray(values, dtype=float)
    if fps <= 0:
        raise ValueError("FPS must be positive")
    if indices is None:
        indices = np.arange(len(values))
    if valid is None:
        valid = np.ones(len(values), dtype=bool)
    result = np.full_like(values, np.nan, dtype=float)
    for run in _runs(indices, valid):
        if len(run) <= order:
            continue
        part = values[run]
        for _ in range(order):
            part = np.gradient(part, 1 / fps, axis=0, edge_order=2 if len(run) >= 3 else 1)
        result[run] = part
        if order >= 3:
            # Repeated stencils are biased near run boundaries; omit those samples.
            result[run[:order]] = np.nan
            result[run[-order:]] = np.nan
    return result


def rms(values):
    a = np.asarray(values, dtype=float)
    return float(np.sqrt(np.nanmean(a * a))) if np.isfinite(a).any() else float("nan")


def norm_rms(values):
    return rms(np.linalg.norm(values, axis=-1))


def trajectory_length(root, indices=None, valid=None):
    root = np.asarray(root, dtype=float)
    if indices is None:
        indices = np.arange(len(root))
    if valid is None:
        valid = np.ones(len(root), bool)
    return float(sum(np.linalg.norm(np.diff(root[r], axis=0), axis=-1).sum()
                     for r in _runs(indices, valid)))


def root_stats(root, fps, indices=None, valid=None):
    velocity = derivative(root, fps, indices, valid)
    speed = np.linalg.norm(velocity, axis=-1)
    acceleration = derivative(root, fps, indices, valid, order=2)
    finite = speed[np.isfinite(speed)]
    return dict(root_trajectory_m=trajectory_length(root, indices, valid),
                root_speed_mean_mps=float(finite.mean()) if len(finite) else float("nan"),
                root_speed_max_mps=float(finite.max()) if len(finite) else float("nan"),
                root_speed_rms_mps=rms(speed), root_accel_rms_mps2=norm_rms(acceleration))


def stance_from_feet(feet, fps, indices, valid, height_threshold=0.08,
                     speed_threshold=0.30, up_axis=2):
    """Heuristic contact using slow-foot terrain anchors and foot velocity.

    A local low envelope of slow foot samples estimates changing terrain height.
    Estimation is performed separately in every contiguous valid run, so it does
    not bridge invalid gaps or follow both feet upward during a flight phase.
    """
    feet = np.asarray(feet, dtype=float)
    speed = np.linalg.norm(derivative(feet, fps, indices, valid), axis=-1)
    stance = np.zeros(feet.shape[:2], dtype=bool)
    heights = feet[:, :, up_axis]
    radius = max(1, int(round(fps / 2)))
    for run in _runs(indices, valid):
        slow = speed[run] <= speed_threshold
        candidate = np.full(len(run), np.nan)
        for local in range(len(run)):
            if slow[local].any():
                candidate[local] = np.min(heights[run[local], slow[local]])
        local_low = np.full(len(run), np.nan)
        for local in range(len(run)):
            window = candidate[max(0, local - radius):min(len(run), local + radius + 1)]
            if np.isfinite(window).any():
                local_low[local] = np.nanmin(window)
        anchors = np.isfinite(candidate) & (candidate <= local_low + height_threshold)
        if not anchors.any():
            continue
        ground = np.interp(np.arange(len(run)), np.flatnonzero(anchors), candidate[anchors])
        near_ground = np.abs(heights[run] - ground[:, None]) <= height_threshold
        stance[run] = near_ground & slow
    return stance


def contact_stats(stance, fps, indices):
    durations = []
    for foot in range(stance.shape[1]):
        durations.extend(len(r) / fps for r in _runs(indices, stance[:, foot]))
    return dict(stance_fraction=float(np.mean(stance)), contact_count=len(durations),
                contact_mean_seconds=float(np.mean(durations)) if durations else 0.0,
                contact_max_seconds=float(max(durations)) if durations else 0.0,
                flight_fraction=float(np.mean(~stance.any(axis=1))))


def compute_foot_sliding(foot_positions, stance, fps, indices=None, valid=None):
    feet = np.asarray(foot_positions, dtype=float)
    stance = np.asarray(stance, dtype=bool)
    if valid is None:
        valid = np.ones(len(feet), bool)
    speed = np.linalg.norm(derivative(feet, fps, indices, valid), axis=-1)
    chosen = speed[stance & np.asarray(valid)[:, None]]
    return float(np.nanmean(chosen)) if np.isfinite(chosen).any() else float("nan")


def compute_joint_jerk(joint_angles, fps, indices=None, valid=None):
    joint_angles = np.asarray(joint_angles, dtype=float)
    if indices is None:
        indices = np.arange(len(joint_angles))
    if valid is None:
        valid = np.ones(len(joint_angles), bool)
    unwrapped = joint_angles.copy()
    for run in _runs(indices, valid):
        unwrapped[run] = np.unwrap(joint_angles[run], axis=0)
    return norm_rms(derivative(unwrapped, fps, indices, valid, order=3))


def compute_mpjpe(pred_joints, gt_joints, pelvis_index=0):
    """Pelvis-relative MPJPE in meters; no rotation or scale alignment."""
    pred, gt = np.asarray(pred_joints), np.asarray(gt_joints)
    if pred.shape != gt.shape or pred.shape[-1] != 3:
        raise ValueError("joint arrays must have identical (...,J,3) shapes")
    pred_relative = pred - pred[..., pelvis_index:pelvis_index + 1, :]
    gt_relative = gt - gt[..., pelvis_index:pelvis_index + 1, :]
    return float(np.mean(np.linalg.norm(pred_relative - gt_relative, axis=-1)))


def compute_root_trajectory_error(pred_root, gt_root):
    """Mean error after one translation alignment at the first frame."""
    pred, gt = np.asarray(pred_root), np.asarray(gt_root)
    if pred.shape != gt.shape or pred.shape[-1] != 3:
        raise ValueError("root shapes must agree and end in 3")
    return float(np.mean(np.linalg.norm((pred - pred[0]) - (gt - gt[0]), axis=-1)))


def compute_acceleration_error(pred_joints, gt_joints, fps):
    if np.shape(pred_joints) != np.shape(gt_joints):
        raise ValueError("joint shapes must agree")
    error = derivative(np.asarray(pred_joints) - np.asarray(gt_joints), fps, order=2)
    return float(np.nanmean(np.linalg.norm(error, axis=-1)))


def compute_g1_joint_error(pred_q, gt_q):
    pred, gt = np.asarray(pred_q), np.asarray(gt_q)
    if pred.shape != gt.shape:
        raise ValueError("G1 joint shapes must agree")
    return float(np.mean(np.abs((pred - gt + np.pi) % (2 * np.pi) - np.pi)))


def compute_g1_root_error(pred_root, gt_root):
    return compute_root_trajectory_error(pred_root, gt_root)


def quaternion_geodesic_error(pred_wxyz, gt_wxyz):
    pred = Rotation.from_quat(np.asarray(pred_wxyz)[..., [1, 2, 3, 0]])
    gt = Rotation.from_quat(np.asarray(gt_wxyz)[..., [1, 2, 3, 0]])
    return float(np.mean((pred * gt.inv()).magnitude()))
