#!/usr/bin/env python3
"""Validate generated human and Unitree G1 ground-truth artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from gt_baseline.pipeline import read_manifest


def csv_ids(path: Path) -> set[str]:
    if not path.is_file():
        raise ValueError(f"missing metrics file: {path}")
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = [row.get("sequence_id") for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate sequence rows in {path}")
    return set(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT / "configs/gt_sequences.yaml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs")
    parser.add_argument("--metrics-dir", type=Path, default=PROJECT / "results/metrics")
    args = parser.parse_args()

    entries = read_manifest(args.manifest)
    expected = {entry if isinstance(entry, str) else entry["id"] for entry in entries}
    human_csv = csv_ids(args.metrics_dir / "gt_human_per_clip.csv")
    robot_csv = csv_ids(args.metrics_dir / "gt_robot_per_clip.csv")
    if human_csv != expected:
        raise ValueError(f"human CSV IDs differ: missing={expected-human_csv}, extra={human_csv-expected}")
    if robot_csv != expected:
        raise ValueError(f"robot CSV IDs differ: missing={expected-robot_csv}, extra={robot_csv-expected}")

    summaries = []
    for sequence_id in sorted(expected):
        human_path = args.output_dir / "gt_human" / f"{sequence_id}.npz"
        robot_path = args.output_dir / "gt_g1" / f"{sequence_id}.npz"
        if not human_path.is_file() or not robot_path.is_file():
            raise ValueError(f"{sequence_id}: missing human or G1 NPZ")
        with np.load(human_path, allow_pickle=False) as human:
            frames = human["frame_indices"]
            fps = float(human["fps"])
            joints = human["joints_m"]
            quats = human["global_quats_wxyz"]
            stance = human["stance"]
            valid = human["validity"].astype(bool)
            if str(human["sequence_id"]) != sequence_id or fps <= 0:
                raise ValueError(f"{sequence_id}: invalid human identity/FPS")
            if not (len(frames) == len(joints) == len(quats) == len(stance) == len(valid)):
                raise ValueError(f"{sequence_id}: inconsistent human frame counts")
            if len(frames) < 2 or not np.all(np.diff(frames) == 1) or not valid.all():
                raise ValueError(f"{sequence_id}: selected frames are not contiguous and valid")
            if not np.allclose(human["timestamps_s"], frames / fps):
                raise ValueError(f"{sequence_id}: incorrect human timestamps")
            if joints.shape[1:] != (24, 3) or quats.shape[1:] != (24, 4):
                raise ValueError(f"{sequence_id}: unexpected SMPL shapes")
            if not np.isfinite(joints).all() or not np.isfinite(human["root_pos_m"]).all():
                raise ValueError(f"{sequence_id}: nonfinite human motion")
            if np.max(np.abs(np.linalg.norm(quats, axis=-1) - 1)) > 1e-5:
                raise ValueError(f"{sequence_id}: nonunit human quaternion")
            human_stance = stance.copy()
        with np.load(robot_path, allow_pickle=False) as robot:
            success = robot["success"].astype(bool)
            qpos = robot["qpos"]
            joint_pos = robot["joint_pos_rad"]
            if str(robot["sequence_id"]) != sequence_id or float(robot["fps"]) != fps:
                raise ValueError(f"{sequence_id}: invalid robot identity/FPS")
            if not np.array_equal(robot["frame_indices"], frames):
                raise ValueError(f"{sequence_id}: human/G1 frame mismatch")
            if not np.array_equal(robot["stance"], human_stance):
                raise ValueError(f"{sequence_id}: robot did not reuse human stance")
            if qpos.shape != (len(frames), 36) or joint_pos.shape != (len(frames), 29):
                raise ValueError(f"{sequence_id}: unexpected G1 shapes")
            if not success.any() or not np.isfinite(qpos[success]).all():
                raise ValueError(f"{sequence_id}: no valid finite G1 frames")
            if np.max(np.abs(np.linalg.norm(robot["root_quat_wxyz"][success], axis=-1) - 1)) > 1e-5:
                raise ValueError(f"{sequence_id}: nonunit G1 root quaternion")
            residual = robot["root_target_residual_m"]
            tolerance = float(robot["root_residual_tolerance_m"])
            if not np.all(residual[success] <= tolerance + 1e-9):
                raise ValueError(f"{sequence_id}: successful G1 frame exceeds root tolerance")
            limits = robot["joint_limits_rad"]
            limited = robot["joint_limited"].astype(bool)
            violations = (((joint_pos < limits[:, 0] - 1e-5) |
                           (joint_pos > limits[:, 1] + 1e-5)) & limited)[success].sum()
            digest = hashlib.sha256(human_path.read_bytes()).hexdigest()
            if str(robot["human_npz_sha256"]) != digest:
                raise ValueError(f"{sequence_id}: stale G1 artifact for human NPZ")
            summaries.append((sequence_id, len(frames), fps, int(success.sum()), int(violations)))

    print("sequence,frames,fps,g1_success,joint_limit_violations")
    for summary in summaries:
        print(",".join(map(str, summary)))
    print(f"validated {len(summaries)} human/G1 sequence pairs")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}")
