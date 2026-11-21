#!/usr/bin/env python3
"""Numerical ground-reference and contact sensitivity analysis of saved B0."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from gt_baseline.evaluation import contact_coverage, foot_sliding, gmr_ground_offset_bias
from gt_baseline.metrics import stance_from_feet

SIX = ("P4_37", "P8_67", "P6_47", "P3_28", "P9_75", "P6_46")
THRESHOLDS = (0.3, 0.5, 0.7, 1.0)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze_ground(sid, base):
    with np.load(PROJECT / "outputs/gt_human" / f"{sid}.npz", allow_pickle=False) as h, \
         np.load(PROJECT / "outputs/gt_g1" / f"{sid}.npz", allow_pickle=False) as r, \
         np.load(base / "diagnostics/com" / f"{sid}.npz", allow_pickle=False) as com, \
         np.load(base / "diagnostics/contact" / f"{sid}.npz", allow_pickle=False) as contact:
        names = list(h["joint_names"].astype(str))
        feet_h = h["joints_m"][:, [names.index("left_foot"), names.index("right_foot")]]
        root_h, root_r = h["root_pos_m"], r["root_pos_m"]
        soles = com["sole_height_m"]
        ground = contact["ground_height_m"]
        offset = float(r["source_ground_offset_m"])
        scale = 0.9
        # Existing pipeline target_xyz adds root-trans minus reconstructed pelvis.
        pelvis_offset = r["smpl_pelvis_anchor_offset_m"]
        target_feet = feet_h + pelvis_offset[:, None, :]
        saved_offset_check = float(np.percentile(target_feet[:, :, 2], 5))
        root_target_expected = scale * root_h.copy()
        root_target_expected[:, 2] -= offset
        residual = np.linalg.norm(r["gmr_root_target_m"] - root_target_expected, axis=1)
        source_axis_error = float(np.max(np.abs(h["source_root_trans_m"][:, 1] - root_h[:, 2])))
        if abs(offset - saved_offset_check) > 1e-6 or np.max(residual) > 1e-5 or source_axis_error > 1e-5:
            raise ValueError(f"{sid}: saved transform and offset do not match code")
        floor_z = float(com["floor_z_m"])
        depth = np.maximum(floor_z - soles, 0)
        corrected_offset = scale * offset
        static_shift = gmr_ground_offset_bias(offset, scale)
        # Diagnostic translation only; it is not a rerun of GMR and not a result.
        translated_depth = np.maximum(floor_z - (soles + static_shift), 0)
        return dict(sequence_id=sid, frames=len(root_h), fps=float(h["fps"]),
            source_up_axis=str(h["source_up_axis"]), world_up_axis=str(h["world_up_axis"]),
            source_y_to_world_z_max_error_m=source_axis_error,
            gmr_effective_pelvis_scale=scale,
            source_ground_offset_m=offset,
            source_ground_offset_recomputed_m=saved_offset_check,
            scale_consistent_offset_m=corrected_offset,
            unscaled_offset_bias_m=static_shift,
            gmr_root_target_max_formula_error_m=float(np.max(residual)),
            human_root_z_min_m=float(np.min(root_h[:, 2])),
            human_root_z_median_m=float(np.median(root_h[:, 2])),
            human_root_z_max_m=float(np.max(root_h[:, 2])),
            human_foot_joint_z_min_m=float(np.min(feet_h[:, :, 2])),
            human_foot_joint_z_median_m=float(np.median(feet_h[:, :, 2])),
            estimated_human_ground_z_median_m=float(np.nanmedian(ground)),
            robot_root_z_min_m=float(np.min(root_r[:, 2])),
            robot_root_z_median_m=float(np.median(root_r[:, 2])),
            robot_root_z_max_m=float(np.max(root_r[:, 2])),
            robot_floor_z_m=floor_z,
            robot_support_z_min_m=float(np.min(soles)),
            robot_support_z_median_m=float(np.median(soles)),
            robot_support_z_max_m=float(np.max(soles)),
            penetration_max_m=float(np.max(depth)),
            penetration_fraction=float(np.mean(depth > 1e-4)),
            diagnostic_translation_only_shift_m=static_shift,
            diagnostic_translated_penetration_max_m=float(np.max(translated_depth)),
            diagnostic_translated_penetration_fraction=float(np.mean(translated_depth > 1e-4)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=PROJECT / "results/evaluation/b0_v2_3")
    parser.add_argument("--output", type=Path, default=PROJECT / "results/evaluation/b0_v2_4")
    args = parser.parse_args()
    base, out = args.base.resolve(), args.output.resolve()
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "contacts").mkdir(exist_ok=True)
    base_provenance = json.loads((base / "provenance.json").read_text())
    ids = set(base_provenance["input_human"])
    if len(ids) != 18:
        raise ValueError("B0 base is not a complete 18-clip evaluation")
    sensitivity = []
    for sid in SIX:
        with np.load(PROJECT / "outputs/gt_human" / f"{sid}.npz", allow_pickle=False) as h, \
             np.load(PROJECT / "outputs/gt_g1" / f"{sid}.npz", allow_pickle=False) as r:
            indices, fps, valid = h["frame_indices"], float(h["fps"]), h["validity"].astype(bool)
            robot_valid = valid & r["success"].astype(bool)
            names = list(h["joint_names"].astype(str))
            human_feet = h["joints_m"][:, [names.index("left_foot"), names.index("right_foot")]]
            if not np.array_equal(indices, r["frame_indices"]) or fps != float(r["fps"]):
                raise ValueError(f"{sid}: frame mismatch")
            for threshold in THRESHOLDS:
                stance = stance_from_feet(human_feet, fps, indices, valid,
                    float(h["contact_height_threshold_m"]), threshold)
                coverage = contact_coverage(stance, fps, indices, valid)
                human_sliding, human_samples, _ = foot_sliding(human_feet, stance, fps, indices, valid)
                robot_sliding, robot_samples, _ = foot_sliding(r["foot_positions_m"], stance, fps, indices, robot_valid)
                row = dict(sequence_id=sid, speed_threshold_mps=threshold,
                    height_threshold_m=float(h["contact_height_threshold_m"]),
                    frames=len(indices), valid_frames=int(valid.sum()), **coverage,
                    human_sliding_mps=human_sliding, human_sliding_samples=human_samples,
                    robot_sliding_mps=robot_sliding, robot_sliding_samples=robot_samples)
                sensitivity.append(row)
                if threshold == 0.3 and not np.array_equal(stance, h["stance"]):
                    raise ValueError(f"{sid}: sensitivity detector does not reproduce canonical mask")
        print(f"sensitivity {sid}: 4 thresholds", flush=True)
    write_csv(out / "metrics/contact_sensitivity.csv", sensitivity)
    ground = [analyze_ground(sid, base) for sid in ("P8_67", "P0_09")]
    write_csv(out / "metrics/ground_reference_analysis.csv", ground)
    # Quantitative metrics must remain byte-identical across versions.
    metric_hashes = {}
    for source in sorted((base / "metrics").glob("*.csv")) + sorted((base / "metrics").glob("*.json")):
        target = out / "metrics" / source.name
        target.write_bytes(source.read_bytes())
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"failed to preserve {source}")
        metric_hashes[source.name] = digest
    for sid in sorted(ids):
        source = base / "contacts" / f"{sid}.npz"
        target = out / "contacts" / source.name
        target.write_bytes(source.read_bytes())
        if hashlib.sha256(source.read_bytes()).digest() != hashlib.sha256(target.read_bytes()).digest():
            raise ValueError(f"failed to preserve canonical contact {sid}")
    provenance = dict(version=out.name, base_version=base.name,
        base_provenance_sha256=hashlib.sha256((base / "provenance.json").read_bytes()).hexdigest(),
        unchanged_metric_sha256=metric_hashes,
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_human_npz_sha256=base_provenance["input_human"],
        original_robot_npz_sha256=base_provenance["input_robot"],
        contact_thresholds_mps=list(THRESHOLDS), source_video_inspection="see figures/contact_sensitivity/source_video")
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(ground, indent=2), flush=True)
    print(f"preserved {len(metric_hashes)} metric files and {len(ids)} canonical contacts")


if __name__ == "__main__":
    main()
