"""B0/B1/B2 comparison primitives; SI units and explicit sample masks."""
from __future__ import annotations

import numpy as np


def runs(indices, valid):
    indices = np.asarray(indices, int)
    valid = np.asarray(valid, bool)
    if indices.ndim != 1 or valid.shape != indices.shape or np.any(np.diff(indices) <= 0):
        raise ValueError("indices must increase and match validity")
    loc = np.flatnonzero(valid)
    return [x for x in np.split(loc, np.flatnonzero(np.diff(indices[loc]) != 1) + 1) if len(x)]


def derivative(x, fps, indices, valid, order=1):
    """Repeated centered derivatives, with no stencil crossing a missing frame."""
    x = np.asarray(x, float)
    if fps <= 0 or order < 1:
        raise ValueError("positive FPS and derivative order required")
    out = np.full_like(x, np.nan)
    for run in runs(indices, valid):
        if len(run) < max(3, 2 * order + 1):
            continue
        part = x[run]
        for _ in range(order):
            part = np.gradient(part, 1 / fps, axis=0, edge_order=2)
        out[run] = part
        if order > 1:
            out[run[:order]] = np.nan
            out[run[-order:]] = np.nan
    return out


def rms(x):
    a = np.asarray(x, float)
    a = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a * a))) if len(a) else float("nan")


def norm(x):
    return np.linalg.norm(x, axis=-1)


def root_comparison(pred, gt, fps, indices, valid, scale=1.0):
    """One origin alignment per contiguous run; scale is fixed externally."""
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    if pred.shape != gt.shape or pred.ndim != 2 or pred.shape[1] != 3 or scale <= 0:
        raise ValueError("root trajectories must be matched N x 3; scale positive")
    raw, corrected = np.full_like(pred, np.nan), np.full_like(pred, np.nan)
    ends, ends_xy = [], []
    for run in runs(indices, valid):
        p = pred[run] - pred[run[0]]
        g = gt[run] - gt[run[0]]
        raw[run] = p - g
        corrected[run] = p - scale * g
        if len(run) > 1:
            ends.append(norm(p[-1] - g[-1]))
            ends_xy.append(norm((p[-1] - g[-1])[:2]))
    pv = derivative(pred, fps, indices, valid)
    gv = derivative(gt, fps, indices, valid)
    return {
        "root_rmse_raw_m": rms(norm(raw)),
        "root_rmse_scale_corrected_m": rms(norm(corrected)),
        "endpoint_error_raw_m": float(np.mean(ends)) if ends else float("nan"),
        "endpoint_horizontal_error_raw_m": float(np.mean(ends_xy)) if ends_xy else float("nan"),
        "root_velocity_error_raw_mps": float(np.nanmean(norm(pv - gv))),
        "root_velocity_rmse_raw_mps": rms(norm(pv - gv)),
        "root_velocity_rmse_scale_corrected_mps": rms(norm(pv - scale * gv)),
        "root_error_samples": int(np.isfinite(raw).all(axis=1).sum()),
        "root_velocity_samples": int(np.isfinite(pv - gv).all(axis=1).sum()),
    }


def contact_coverage(stance, fps, indices, valid):
    stance = np.asarray(stance, bool) & np.asarray(valid, bool)[:, None]
    n = int(np.sum(valid))
    if n == 0:
        raise ValueError("no valid frames")
    left, right = stance.T
    durations = [len(run) / fps for foot in range(2) for run in runs(indices, stance[:, foot])]
    transitions = sum(int(np.sum(np.diff(indices[run]) == 1)) for foot in range(2)
                      for run in runs(indices, stance[:, foot]))
    return {
        "left_contact_fraction": float(left.sum() / n),
        "right_contact_fraction": float(right.sum() / n),
        "single_support_fraction": float(np.sum(left ^ right) / n),
        "double_support_fraction": float(np.sum(left & right) / n),
        "flight_fraction": float(np.sum(np.asarray(valid) & ~(left | right)) / n),
        "valid_stance_frames": int(stance.sum()),
        "valid_stance_transitions": transitions,
        "contact_bouts": len(durations),
        "contact_duration_mean_s": float(np.mean(durations)) if durations else float("nan"),
        "contact_duration_median_s": float(np.median(durations)) if durations else float("nan"),
        "contact_duration_max_s": float(max(durations)) if durations else float("nan"),
    }


def foot_sliding(feet, stance, fps, indices, valid):
    """Horizontal displacement / dt for pairs of consecutive stance frames."""
    feet = np.asarray(feet, float)
    mask = (np.asarray(stance[1:], bool) & np.asarray(stance[:-1], bool) &
            np.asarray(valid[1:], bool)[:, None] & np.asarray(valid[:-1], bool)[:, None] &
            (np.diff(indices) == 1)[:, None])
    speeds = norm(np.diff(feet[:, :, :2], axis=0)) * fps
    chosen = speeds[mask & np.isfinite(speeds)]
    return float(np.mean(chosen)) if len(chosen) else float("nan"), int(len(chosen)), chosen


def joint_dynamics(q, fps, indices, valid):
    q = np.asarray(q, float).copy()
    for run in runs(indices, valid):
        q[run] = np.unwrap(q[run], axis=0)
    acceleration = derivative(q, fps, indices, valid, 2)
    jerk = derivative(q, fps, indices, valid, 3)
    return acceleration, jerk


def joint_limits(q, limits, limited, valid, tolerance=1e-5):
    q = np.asarray(q, float)
    below = np.maximum(limits[:, 0] - q, 0)
    above = np.maximum(q - limits[:, 1], 0)
    magnitude = np.maximum(below, above) * np.asarray(limited, bool)[None, :]
    hit = (magnitude > tolerance) & np.asarray(valid, bool)[:, None]
    samples = int(np.sum(valid) * np.sum(limited))
    return int(hit.sum()), float(hit.sum() / samples) if samples else float("nan"), float(np.max(magnitude[valid])) if np.any(valid) else float("nan"), samples


def mass_weighted_com(positions, masses):
    positions, masses = np.asarray(positions, float), np.asarray(masses, float)
    if positions.shape[-2] != len(masses) or np.any(masses < 0) or masses.sum() <= 0:
        raise ValueError("invalid link masses/positions")
    return np.sum(positions * masses.reshape((1,) * (positions.ndim - 2) + (-1, 1)), axis=-2) / masses.sum()


def ground_penetration(soles_z, ground_z, valid, tolerance=1e-4):
    """Requires actual sole/collision geometry and a known planar ground."""
    depth = np.maximum(float(ground_z) - np.asarray(soles_z, float), 0)
    samples = depth[np.asarray(valid, bool)]
    return (float(np.max(samples)), float(np.mean(samples > tolerance))) if samples.size else (float("nan"), float("nan"))


def gmr_ground_offset_bias(source_ground_offset_m, effective_root_scale):
    """Vertical bias from subtracting an unscaled offset after GMR root scaling.

    The saved target is ``scale * source_root_z - source_ground_offset``.
    A scale-consistent offset would be ``scale * source_ground_offset``.
    The return value is the upward translation needed to compare the two.
    This diagnostic does not alter any saved motion or account for IK pose.
    """
    if effective_root_scale <= 0:
        raise ValueError("scale must be positive")
    return float((1.0 - effective_root_scale) * source_ground_offset_m)


def pelvis_relative_mpjpe(pred, gt, valid, pelvis=0):
    p, g = np.asarray(pred, float), np.asarray(gt, float)
    if p.shape != g.shape:
        raise ValueError("joint shapes differ")
    e = norm((p - p[:, pelvis:pelvis+1]) - (g - g[:, pelvis:pelvis+1]))
    return float(np.mean(e[valid])) if np.any(valid) else float("nan")


def compare_method_to_b0(human_pred, human_gt, robot_pred, robot_b0, gt_stance,
                         fps, indices, valid_pred, valid_gt, robot_success_pred,
                         robot_success_b0, root_scale=1.0):
    """Shared B1/B2 interface with exact frame alignment and frozen GT contacts.

    Inputs are arrays on the same source-frame index and in the same Z-up,
    right-handed meter/radian convention as B0. The caller must map joint names
    into the B0 order before calling. Robot B0 is a retargeted reference, not
    physically captured robot ground truth.
    """
    hroot, gj = np.asarray(human_pred["root_pos_m"]), np.asarray(human_gt["joints_m"])
    pj = np.asarray(human_pred["joints_m"])
    b0root = np.asarray(human_gt["root_pos_m"])
    pq, bq = np.asarray(robot_pred["joint_pos_rad"]), np.asarray(robot_b0["joint_pos_rad"])
    proot, rroot = np.asarray(robot_pred["root_pos_m"]), np.asarray(robot_b0["root_pos_m"])
    n = len(indices)
    if (any(len(x) != n for x in (hroot, gj, pj, b0root, pq, bq, proot, rroot, gt_stance))
        or pj.shape != gj.shape or pq.shape != bq.shape):
        raise ValueError("frame count or joint ordering/shape mismatch")
    hv = np.asarray(valid_pred,bool) & np.asarray(valid_gt,bool)
    rv = hv & np.asarray(robot_success_pred,bool) & np.asarray(robot_success_b0,bool)
    h_accel_error = derivative(pj, fps, indices, hv, 2) - derivative(gj, fps, indices, hv, 2)
    p_accel,p_jerk = joint_dynamics(pq, fps, indices, rv)
    delta_q = (pq - bq + np.pi) % (2*np.pi) - np.pi
    hs, hn, _ = foot_sliding(np.asarray(human_pred["foot_positions_m"]),gt_stance,fps,indices,hv)
    rs, rn, _ = foot_sliding(np.asarray(robot_pred["foot_positions_m"]),gt_stance,fps,indices,rv)
    return {
        "human_pelvis_relative_mpjpe_m": pelvis_relative_mpjpe(pj,gj,hv),
        "human_joint_accel_error_rms_mps2": rms(norm(h_accel_error)),
        "human_sliding_mps": hs, "human_sliding_samples": hn,
        "robot_joint_position_mae_rad": float(np.mean(np.abs(delta_q[rv]))) if rv.any() else float("nan"),
        "robot_joint_accel_rms_radps2": rms(p_accel),
        "robot_joint_jerk_rms_radps3": rms(p_jerk),
        "robot_sliding_mps": rs, "robot_sliding_samples": rn,
        "valid_human_frames": int(hv.sum()), "valid_robot_frames": int(rv.sum()),
        **{f"human_{k}":v for k,v in root_comparison(hroot,b0root,fps,indices,hv,root_scale).items()},
        **{f"robot_{k}":v for k,v in root_comparison(proot,rroot,fps,indices,rv).items()},
    }
