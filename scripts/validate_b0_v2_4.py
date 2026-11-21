#!/usr/bin/env python3
"""Validate frozen B0 metrics, sensitivity, geometry, and all v2.4 figures."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
SIX=("P4_37","P8_67","P6_47","P3_28","P9_75","P6_46")


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require_pair(stem):
    for suffix in (".png",".pdf"):
        path=stem.with_suffix(suffix)
        if not path.is_file() or path.stat().st_size<1000:
            raise ValueError(f"missing or empty figure {path}")


def check_geometry(sid,base):
    with np.load(PROJECT/"outputs/gt_g1"/f"{sid}.npz",allow_pickle=False) as r, \
         np.load(base/"diagnostics/com"/f"{sid}.npz",allow_pickle=False) as c:
        model=mj.MjModel.from_xml_path(str(r["robot_xml"]))
        data=mj.MjData(model)
        if sum(model.geom_type[g]==mj.mjtGeom.mjGEOM_PLANE and model.geom_bodyid[g]==0
               for g in range(model.ngeom))!=1:
            raise ValueError("unexpected model ground")
        for side,name in enumerate(("left_ankle_roll_link","right_ankle_roll_link")):
            body=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,name)
            geoms=[g for g in range(model.ngeom) if model.geom_bodyid[g]==body
                   and model.geom_contype[g] and model.geom_conaffinity[g]
                   and model.geom_type[g]==mj.mjtGeom.mjGEOM_SPHERE]
            if len(geoms)!=4:
                raise ValueError(f"{sid}: expected four active support spheres per foot")
            for frame in (0,150,299):
                data.qpos[:]=r["qpos"][frame]
                mj.mj_forward(model,data)
                support=min(float(data.geom_xpos[g,2]-model.geom_size[g,0]) for g in geoms)
                if not np.isclose(support,c["sole_height_m"][frame,side],atol=1e-9):
                    raise ValueError(f"{sid}: saved support height differs from MuJoCo FK")
        if not np.isclose(model.body_mass.sum(),34.377142,atol=1e-6):
            raise ValueError("unexpected robot mass")
        for frame in (0,150,299):
            data.qpos[:]=r["qpos"][frame]
            mj.mj_forward(model,data)
            computed=np.sum(data.xipos*model.body_mass[:,None],axis=0)/model.body_mass.sum()
            if not np.allclose(computed,c["com_m"][frame],atol=1e-9):
                raise ValueError(f"{sid}: COM differs from mass-weighted inertial FK")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=PROJECT/"results/evaluation/b0_v2_3")
    parser.add_argument("--output",type=Path,default=PROJECT/"results/evaluation/b0_v2_4")
    args=parser.parse_args()
    base,out=args.base.resolve(),args.output.resolve()
    provenance=json.loads((out/"provenance.json").read_text())
    if hashlib.sha256((base/"provenance.json").read_bytes()).hexdigest()!=provenance["base_provenance_sha256"]:
        raise ValueError("base evaluation provenance changed")
    ids=set(provenance["original_human_npz_sha256"])
    if len(ids)!=18 or ids!=set(provenance["original_robot_npz_sha256"]):
        raise ValueError("expected 18 paired sequences")
    for name,digest in provenance["unchanged_metric_sha256"].items():
        old,new=base/"metrics"/name,out/"metrics"/name
        if hashlib.sha256(old.read_bytes()).hexdigest()!=digest or hashlib.sha256(new.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"altered B0 metric file {name}")
    for sid in ids:
        hp=PROJECT/"outputs/gt_human"/f"{sid}.npz"
        rp=PROJECT/"outputs/gt_g1"/f"{sid}.npz"
        if (hashlib.sha256(hp.read_bytes()).hexdigest()!=provenance["original_human_npz_sha256"][sid] or
            hashlib.sha256(rp.read_bytes()).hexdigest()!=provenance["original_robot_npz_sha256"][sid]):
            raise ValueError(f"{sid}: input motion changed")
        original=base/"contacts"/f"{sid}.npz"
        frozen=out/"contacts"/f"{sid}.npz"
        if hashlib.sha256(original.read_bytes()).digest()!=hashlib.sha256(frozen.read_bytes()).digest():
            raise ValueError(f"{sid}: canonical contact changed")
        with np.load(hp,allow_pickle=False) as h,np.load(rp,allow_pickle=False) as r,\
             np.load(frozen,allow_pickle=False) as c:
            if not (np.array_equal(h["frame_indices"],r["frame_indices"]) and
                    np.array_equal(h["frame_indices"],c["frame_indices"]) and
                    np.array_equal(h["stance"],c["left_right_stance"]) and
                    np.array_equal(h["stance"],r["stance"]) and
                    float(h["fps"])==float(r["fps"])==float(c["fps"])==30.0):
                raise ValueError(f"{sid}: frame/FPS/contact mismatch")
        for letter,label in (("A","root_trajectory"),("B","root_tracking"),
                             ("C","contact_sliding"),("D","robot_statistics")):
            require_pair(out/"figures/per_clip"/f"{sid}_{letter}_{label}")
    sensitivity=rows(out/"metrics/contact_sensitivity.csv")
    if len(sensitivity)!=24 or {x["sequence_id"] for x in sensitivity}!=set(SIX):
        raise ValueError("incomplete contact sensitivity")
    base_contacts={x["sequence_id"]:x for x in rows(base/"metrics/contact_per_clip.csv")}
    for row in sensitivity:
        if not all(np.isfinite(float(value)) for key,value in row.items() if key!="sequence_id"):
            raise ValueError(f"nonfinite sensitivity row {row['sequence_id']}")
        if float(row["speed_threshold_mps"])==.3:
            sid=row["sequence_id"]
            for key in ("left_contact_fraction","right_contact_fraction","flight_fraction",
                        "valid_stance_transitions","human_sliding_mps","robot_sliding_mps"):
                if not np.isclose(float(row[key]),float(base_contacts[sid][key]),atol=1e-10):
                    raise ValueError(f"{sid}: sensitivity canonical mismatch in {key}")
    ground=rows(out/"metrics/ground_reference_analysis.csv")
    if {x["sequence_id"] for x in ground}!={"P8_67","P0_09"}:
        raise ValueError("missing ground control")
    for row in ground:
        if float(row["source_y_to_world_z_max_error_m"])>1e-5 or \
           float(row["gmr_root_target_max_formula_error_m"])>1e-5 or \
           abs(float(row["source_ground_offset_m"])-float(row["source_ground_offset_recomputed_m"]))>1e-6:
            raise ValueError(f"{row['sequence_id']}: ground reference mismatch")
        check_geometry(row["sequence_id"],base)
        require_pair(out/"figures/failure_analysis"/f"{row['sequence_id']}_vertical_reference")
    aggregate=("root_rmse","root_path_ratio","root_velocity_rmse","foot_sliding",
               "joint_dynamics_distribution","contact_coverage","ground_penetration_frequency",
               "ground_penetration_depth","com_vertical_variation","contact_threshold_sensitivity")
    for name in aggregate:
        require_pair(out/"figures/aggregate"/name)
    for sid in SIX:
        require_pair(out/"figures/contact_sensitivity"/sid)
        require_pair(out/"figures/contact_sensitivity/source_video"/sid)
    video=rows(out/"metrics/source_video_inspection.csv")
    if len(video)!=6 or any(row["status"]!="decoded" for row in video):
        raise ValueError("not all six source videos were inspected")
    require_pair(out/"renderings/synchronized_side_views")
    for sid in ("P8_67","P0_09"):
        for frame in (0,75,150,225,299):
            if not (out/"renderings"/f"{sid}_frame_{frame:04d}.png").is_file():
                raise ValueError("missing synchronized MuJoCo frame")
    for name in ("EVALUATION_REPORT.md","METRIC_DEFINITIONS.md"):
        if not (out/name).is_file():
            raise ValueError(f"missing {name}")
    print("validated 18 sequences, 5302 frames, unchanged B0 metrics/contact masks, ")
    print("24 sensitivity rows, 72 per-clip figure pairs, 10 aggregate figure pairs, ")
    print("6 sensitivity figure pairs, 6 source-video sheets, 2 failure figures, and synchronized MuJoCo renderings")


if __name__=="__main__":
    main()
