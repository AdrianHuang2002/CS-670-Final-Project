#!/usr/bin/env python3
"""Check complete versioned B0 metrics, contacts, provenance, and figures."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

PROJECT=Path(__file__).resolve().parents[1]


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=PROJECT/"results/evaluation/b0_v2_3")
    args=parser.parse_args()
    out=args.output.resolve()
    provenance=json.loads((out/"provenance.json").read_text())
    ids=set(provenance["input_human"])
    if len(ids)!=18 or ids!=set(provenance["input_robot"]):
        raise ValueError("expected 18 matching input IDs")
    metrics={name:read_rows(out/"metrics"/f"{name}.csv") for name in
             ("human_per_clip","robot_per_clip","root_comparison_per_clip","contact_per_clip","contact_audit")}
    for name,rows in metrics.items():
        if len(rows)!=len(ids) or {r["sequence_id"] for r in rows}!=ids:
            raise ValueError(f"{name}: missing/duplicate/extra rows")
    per_joint=read_rows(out/"metrics/robot_per_joint.csv")
    if len(per_joint)!=len(ids)*29:
        raise ValueError("per-joint row count mismatch")
    total=0
    for sid in sorted(ids):
        hp=PROJECT/"outputs/gt_human"/f"{sid}.npz"
        rp=PROJECT/"outputs/gt_g1"/f"{sid}.npz"
        if hashlib.sha256(hp.read_bytes()).hexdigest()!=provenance["input_human"][sid]:
            raise ValueError(f"{sid}: changed human input")
        if hashlib.sha256(rp.read_bytes()).hexdigest()!=provenance["input_robot"][sid]:
            raise ValueError(f"{sid}: changed robot input")
        with np.load(hp,allow_pickle=False) as h,np.load(rp,allow_pickle=False) as r,\
             np.load(out/"contacts"/f"{sid}.npz",allow_pickle=False) as c:
            if not (np.array_equal(h["frame_indices"],r["frame_indices"]) and
                    np.array_equal(h["frame_indices"],c["frame_indices"]) and
                    np.array_equal(h["stance"],c["left_right_stance"]) and
                    np.array_equal(h["stance"],r["stance"]) and
                    np.array_equal(h["validity"],c["validity"])):
                raise ValueError(f"{sid}: frame/contact correspondence failure")
            if not np.all(r["success"]):
                raise ValueError(f"{sid}: retarget failure")
            total+=len(h["frame_indices"])
        for folder in ("contact","root_trajectory","joint_dynamics","com"):
            if not (out/"diagnostics"/folder/f"{sid}.png").is_file():
                raise ValueError(f"{sid}: missing {folder} plot")
    if total!=5302:
        raise ValueError(f"unexpected frame count {total}")
    for figure in ("root_rmse_by_clip.png","contact_coverage_by_clip.png","robot_quality_by_clip.png"):
        if not (out/"figures"/figure).is_file():
            raise ValueError(f"missing report figure {figure}")
    if len(json.loads((out/"metrics/aggregate_metrics.json").read_text()))!=len(read_rows(out/"metrics/aggregate_metrics.csv")):
        raise ValueError("aggregate CSV/JSON mismatch")
    print(f"validated {len(ids)} sequences, {total} frames, {len(per_joint)} joint rows, {4*len(ids)} plots")


if __name__=="__main__":
    main()
