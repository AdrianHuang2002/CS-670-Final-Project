"""Compare GVHMR and WHAM with the ground truth and with the B0 robot motion."""
import csv
import json

import numpy as np
from scipy.spatial.transform import Rotation

from . import metrics as M
from .common import (FEET, METHODS, MINIMUM_COVERAGE, OUTPUT_DIR, REFERENCE, human_path, load_npz, metrics_path,
                     robot_path, save_json)
from .rotations import heading, wrap

# key: (label, unit, factor to that unit)
METRICS = {
    "human_mpjpe": ("Human MPJPE", "mm", 1000),
    "human_root_error": ("Human root error", "m", 1),
    "human_root_velocity_error": ("Human root velocity error", "m/s", 1),
    "human_acceleration_error": ("Human joint acceleration error", "m/s^2", 1),
    "human_foot_sliding": ("Human foot sliding", "m/s", 1),
    "robot_root_error": ("Robot root error vs. B0", "m", 1),
    "robot_joint_error": ("Robot joint error vs. B0", "rad", 1),
    "robot_joint_acceleration": ("Robot joint acceleration", "rad/s^2", 1),
    "robot_joint_jerk": ("Robot joint jerk", "rad/s^3", 1),
    "robot_foot_sliding": ("Robot foot sliding", "m/s", 1),
    "robot_limit_violations": ("Robot joint-limit violations", "fraction", 1),
}
# B0 is the reference for these, so its own value would always be zero.
ERRORS = [key for key in METRICS if key.endswith("_error") or key == "human_mpjpe"]


def turn(vectors, yaw):
    return np.asarray(vectors) @ Rotation.from_euler("z", yaw).as_matrix().T


def evaluate_motion(human, robot, truth, b0, human_valid, robot_valid):
    """Metrics for one method on fixed sets of frames.

    Each method has its own world. One yaw, taken from the human at the first shared frame,
    turns both the human and the robot. Nothing else is aligned, and the data are not changed.
    """
    frames, anchor = truth["frames"], int(np.flatnonzero(robot_valid)[0])
    forward = (0, 0, 1)  # The SMPL pelvis faces its local +Z axis.
    yaw = float(wrap(heading(truth["quaternions"][anchor, 0], forward) - heading(human["quaternions"][anchor, 0], forward)))
    joints, contacts = turn(human["joints"], yaw), truth["contacts"]
    human_root = M.root_errors(turn(human["root"], yaw), truth["root"], frames, human_valid, anchor)
    robot_root = M.root_errors(turn(robot["root"], yaw), b0["root"], frames, robot_valid, anchor)
    acceleration, jerk = M.joint_smoothness(robot["joint_angles"], frames, robot_valid)
    return {
        "human_mpjpe": M.mpjpe(joints, truth["joints"], human_valid),
        "human_root_error": human_root[0],
        "human_root_velocity_error": human_root[1],
        "human_acceleration_error": M.acceleration_error(joints, truth["joints"], frames, human_valid),
        "human_foot_sliding": M.foot_sliding(joints[:, FEET], contacts, frames, human_valid),
        "robot_root_error": robot_root[0],
        "robot_joint_error": M.joint_error(robot["joint_angles"], b0["joint_angles"], robot_valid),
        "robot_joint_acceleration": acceleration,
        "robot_joint_jerk": jerk,
        "robot_foot_sliding": M.foot_sliding(robot["feet"], contacts, frames, robot_valid),
        "robot_limit_violations": M.limit_violations(robot["joint_angles"], robot["joint_limits"], robot_valid),
    }


def evaluate(sequence):
    humans = {m: load_npz(human_path(m, sequence)) for m in (REFERENCE, *METHODS)}
    robots = {m: load_npz(robot_path(m, sequence)) for m in (REFERENCE, *METHODS)}
    truth, b0 = humans[REFERENCE], robots[REFERENCE]
    if any(not np.array_equal(x["frames"], truth["frames"]) for x in (*humans.values(), *robots.values())):
        raise ValueError(f"{sequence}: files cover different frames; rerun the earlier stages with OVERWRITE=1")
    # Both methods are scored on exactly the same frames.
    human_valid = np.logical_and.reduce([h["valid"] for h in humans.values()])
    robot_valid = np.logical_and.reduce([human_valid, *(r["valid"] for r in robots.values())])
    coverage = float(robot_valid.mean())
    result = {}
    if robot_valid.any():
        for method in (REFERENCE, *METHODS):
            values = evaluate_motion(humans[method], robots[method], truth, b0, human_valid, robot_valid)
            if method == REFERENCE:
                values.update(dict.fromkeys(ERRORS))
            result[method] = {key: None if value is None or not np.isfinite(value) else value
                              for key, value in values.items()}
    included = coverage >= MINIMUM_COVERAGE
    save_json(metrics_path(sequence), dict(
        sequence=sequence, frames=len(robot_valid), shared_frames=int(robot_valid.sum()), coverage=coverage,
        included=included, retargeted_frames={m: int(robots[m]["valid"].sum()) for m in (REFERENCE, *METHODS)},
        metrics=result))
    print(f"{sequence}: {robot_valid.sum()}/{len(robot_valid)} shared frames"
          + ("" if included else "; left out of the averages"), flush=True)


def summarize(names):
    """Average sequences with equal weight and write two CSV files."""
    results = []
    for name in names:
        if metrics_path(name).is_file():
            results.append(json.loads(metrics_path(name).read_text()))
        else:
            print(f"{name}: not evaluated")
    included = [r for r in results if r["included"]]
    if not included:
        raise ValueError("No evaluated sequence has enough shared frames")

    def values(key, method):
        return np.array([np.nan if r["metrics"][method][key] is None else r["metrics"][method][key]
                         for r in included], float)

    first, second = METHODS
    best = values("human_mpjpe", first) < values("human_mpjpe", second)
    rows = []
    for key, (label, unit, factor) in METRICS.items():
        row = dict(metric=label, unit=unit)
        for method in (*METHODS, REFERENCE):
            x = values(key, method) * factor
            known = np.isfinite(x).any()
            row[f"{method}_mean"] = np.nanmean(x) if known else ""
            row[f"{method}_sd"] = np.nanstd(x) if known else ""
        a, b = values(key, first), values(key, second)
        row[f"lower_{first}"], row[f"lower_{second}"] = int((a < b).sum()), int((b < a).sum())
        # How often does this metric prefer the method with the lower MPJPE?
        row["agrees_with_mpjpe"] = int((((a < b) & best) | ((b < a) & ~best)).sum())
        rows.append(row)
    write_csv(OUTPUT_DIR / "summary.csv", rows)
    write_csv(OUTPUT_DIR / "per_sequence.csv", [
        dict(sequence=r["sequence"], method=m, included=r["included"], frames=r["frames"],
             shared_frames=r["shared_frames"], retargeted_frames=r["retargeted_frames"][m],
             **{k: "" if v is None else v for k, v in r["metrics"][m].items()})
        for r in results if r["metrics"] for m in (REFERENCE, *METHODS)])

    print(f"\n{len(included)} of {len(names)} sequences averaged (mean ± SD)")
    for r in results:
        if not r["included"]:
            print(f"Left out: {r['sequence']}, {r['shared_frames']}/{r['frames']} shared frames")
    print(f"\n{'Metric':<40}{'GVHMR':>18}{'WHAM':>18}{'B0':>18}{'Lower G-W':>12}")
    for row in rows:
        cells = [f"{row[f'{m}_mean']:.3f} ± {row[f'{m}_sd']:.3f}" if row[f"{m}_mean"] != "" else "-"
                 for m in (*METHODS, REFERENCE)]
        label = f"{row['metric']} ({row['unit']})"
        print(f"{label:<40}" + "".join(f"{c:>18}" for c in cells) + f"{row[f'lower_{first}']:>8}-{row[f'lower_{second}']}")
    print(f"\nSaved {OUTPUT_DIR / 'summary.csv'} and {OUTPUT_DIR / 'per_sequence.csv'}")


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
