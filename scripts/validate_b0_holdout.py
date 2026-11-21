#!/usr/bin/env python3
"""Independently validate five isolated unseen B0 clips and original 18 hashes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/"src"))
from gt_baseline.evaluation import foot_sliding, joint_dynamics, joint_limits, rms, root_comparison
from gt_baseline.pipeline import read_manifest


def rows(path):
    with path.open(newline="") as stream:
        data=list(csv.DictReader(stream))
    return {row["sequence_id"]:row for row in data}


def numerical_match(actual, recorded, label, atol=1e-8):
    if not np.isclose(float(actual),float(recorded),atol=atol,rtol=1e-7):
        raise ValueError(f"{label}: recomputed {actual}, recorded {recorded}")


def check_fk(model, q, expected_com, expected_soles, frame, sid):
    data=mj.MjData(model)
    data.qpos[:]=q
    mj.mj_forward(model,data)
    physical_com=np.sum(data.xipos*model.body_mass[:,None],axis=0)/model.body_mass.sum()
    if not np.allclose(physical_com,expected_com,atol=1e-9):
        raise ValueError(f"{sid} frame {frame}: COM FK mismatch")
    for side,body_name in enumerate(("left_ankle_roll_link","right_ankle_roll_link")):
        body=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,body_name)
        geoms=[g for g in range(model.ngeom) if model.geom_bodyid[g]==body
               and model.geom_contype[g] and model.geom_conaffinity[g]
               and model.geom_type[g]==mj.mjtGeom.mjGEOM_SPHERE]
        if len(geoms)!=4:
            raise ValueError(f"{sid}: expected four foot collision spheres")
        support=min(float(data.geom_xpos[g,2]-model.geom_size[g,0]) for g in geoms)
        numerical_match(support,expected_soles[side],f"{sid} frame {frame} sole",1e-9)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=PROJECT/"results/evaluation/b0_holdout_v1")
    args=parser.parse_args()
    out=args.output.resolve()
    analysis=out/"analysis"
    ids=[x if isinstance(x,str) else x["id"] for x in read_manifest(PROJECT/"configs/gt_holdout_sequences.yaml")]
    original=[x if isinstance(x,str) else x["id"] for x in read_manifest(PROJECT/"configs/gt_sequences.yaml")]
    if len(ids)!=5 or set(ids)&set(original):
        raise ValueError("holdout selection is not five unseen clips")
    base=json.loads((PROJECT/"results/evaluation/b0_v2_3/provenance.json").read_text())
    expected_smpl_hashes={
        "male":"ed4d55bb3041fefc6f73b70694d6c8edc1020c0d07340be5cc651cae2c6a6ae3",
        "female":"6d4a1791b6b94880397e1a3a4539b703a228d2150c57de7b288389a8115f4ef0",
        "neutral":"4924f235e63f7c5d5b690acedf736419c2edb846a2d69fc0956169615fa75688"}
    for sid in original:
        for kind,key in (("gt_human","input_human"),("gt_g1","input_robot")):
            path=PROJECT/"outputs"/kind/f"{sid}.npz"
            if hashlib.sha256(path.read_bytes()).hexdigest()!=base[key][sid]:
                raise ValueError(f"original B0 input changed: {sid} {kind}")
    human_legacy=rows(out/"metrics/legacy/gt_human_per_clip.csv")
    robot_legacy=rows(out/"metrics/legacy/gt_robot_per_clip.csv")
    human_v2=rows(analysis/"metrics/human_per_clip.csv")
    robot_v2=rows(analysis/"metrics/robot_per_clip.csv")
    root_v2=rows(analysis/"metrics/root_comparison_per_clip.csv")
    contact_v2=rows(analysis/"metrics/contact_per_clip.csv")
    for name,table in (("human legacy",human_legacy),("robot legacy",robot_legacy),
                       ("human v2",human_v2),("robot v2",robot_v2),
                       ("root v2",root_v2),("contact v2",contact_v2)):
        if set(table)!=set(ids):
            raise ValueError(f"{name}: missing/extra sequence IDs")
        for sid,row in table.items():
            for key,value in row.items():
                if key!="sequence_id" and (not value or not np.isfinite(float(value))):
                    raise ValueError(f"{sid}: invalid metric {name}.{key}={value}")
    summaries=[]
    model_cache={}
    for sid in ids:
        hp=out/"outputs/gt_human"/f"{sid}.npz"
        rp=out/"outputs/gt_g1"/f"{sid}.npz"
        with np.load(hp,allow_pickle=False) as h, np.load(rp,allow_pickle=False) as r, \
             np.load(analysis/"contacts"/f"{sid}.npz",allow_pickle=False) as c, \
             np.load(analysis/"diagnostics/com"/f"{sid}.npz",allow_pickle=False) as com:
            idx=h["frame_indices"]
            fps=float(h["fps"])
            valid=h["validity"].astype(bool)
            success=r["success"].astype(bool)
            both=valid&success
            if (len(idx)!=300 or fps!=30 or float(r["fps"])!=fps or
                not np.array_equal(idx,r["frame_indices"]) or
                not np.array_equal(idx,c["frame_indices"]) or
                not np.all(np.diff(idx)==1) or not valid.all() or
                not np.allclose(h["timestamps_s"],idx/fps) or
                not np.allclose(r["timestamps_s"],idx/fps)):
                raise ValueError(f"{sid}: frame/FPS/validity error")
            if (not np.array_equal(h["stance"],r["stance"]) or
                not np.array_equal(h["stance"],c["left_right_stance"])):
                raise ValueError(f"{sid}: contact mask mismatch")
            if (h["joints_m"].shape!=(300,24,3) or r["qpos"].shape!=(300,36) or
                r["joint_pos_rad"].shape!=(300,29) or not np.isfinite(h["joints_m"]).all() or
                not np.isfinite(r["qpos"][success]).all()):
                raise ValueError(f"{sid}: invalid human/G1 arrays")
            if not np.allclose(h["source_root_trans_m"][:,1],h["root_pos_m"][:,2],atol=1e-7):
                raise ValueError(f"{sid}: SMPL Y-up to GMR Z-up error")
            source_joint=h["source_joints_m"]
            expected_joint=np.stack((source_joint[...,0],-source_joint[...,2],source_joint[...,1]),axis=-1)
            if not np.allclose(expected_joint,h["joints_m"],atol=1e-6):
                raise ValueError(f"{sid}: SMPL joint coordinate conversion error")
            source_quat=h["source_global_quats_wxyz"]
            world_quat=h["global_quats_wxyz"]
            basis=Rotation.from_euler("x",90,degrees=True)
            expected_rotation=basis*Rotation.from_quat(source_quat[0,:, [1,2,3,0]].T)
            observed_rotation=Rotation.from_quat(world_quat[0,:, [1,2,3,0]].T)
            if np.max((expected_rotation*observed_rotation.inv()).magnitude())>1e-6:
                raise ValueError(f"{sid}: SMPL quaternion coordinate conversion error")
            if (str(h["source_up_axis"])!="y" or str(h["world_up_axis"])!="z" or
                str(h["contact_method"])!="slow_foot_local_terrain_v1" or
                float(h["contact_height_threshold_m"])!=.08 or
                float(h["contact_speed_threshold_mps"])!=.3):
                raise ValueError(f"{sid}: protocol setting drift")
            if np.max(np.abs(np.linalg.norm(h["global_quats_wxyz"],axis=-1)-1))>1e-5 or \
               np.max(np.abs(np.linalg.norm(r["root_quat_wxyz"][success],axis=-1)-1))>1e-5:
                raise ValueError(f"{sid}: quaternion norm error")
            expected_root=.9*h["root_pos_m"].copy()
            expected_root[:,2]-=float(r["source_ground_offset_m"])
            if np.max(np.linalg.norm(r["gmr_root_target_m"]-expected_root,axis=1))>1e-5:
                raise ValueError(f"{sid}: GMR root target/scale error")
            if str(r["human_npz_sha256"])!=hashlib.sha256(hp.read_bytes()).hexdigest():
                raise ValueError(f"{sid}: stale GMR output")
            smpl_path=Path(str(h["smpl_model_file"]))
            if hashlib.sha256(smpl_path.read_bytes()).hexdigest()!=expected_smpl_hashes[str(h["gender"]).lower()]:
                raise ValueError(f"{sid}: SMPL model differs from frozen protocol")
            config_path=Path(str(r["gmr_config"]))
            xml_path=Path(str(r["robot_xml"]))
            if (hashlib.sha256(config_path.read_bytes()).hexdigest()!=base["gmr_configs"]["P0_09"]["sha256"] or
                hashlib.sha256(xml_path.read_bytes()).hexdigest()!=base["robot_models"]["P0_09"]["sha256"]):
                raise ValueError(f"{sid}: GMR config or robot model differs from B0")
            roots=root_comparison(r["root_pos_m"],h["root_pos_m"],fps,idx,both,.9)
            for key in ("root_rmse_raw_m","root_rmse_scale_corrected_m",
                        "root_velocity_rmse_raw_mps","root_velocity_rmse_scale_corrected_mps"):
                numerical_match(roots[key],root_v2[sid][key],f"{sid} {key}")
            names=list(h["joint_names"].astype(str))
            feet=h["joints_m"][:,[names.index("left_foot"),names.index("right_foot")]]
            hs,hn,_=foot_sliding(feet,h["stance"],fps,idx,valid)
            rs,rn,_=foot_sliding(r["foot_positions_m"],h["stance"],fps,idx,both)
            numerical_match(hs,contact_v2[sid]["human_sliding_mps"],f"{sid} human slide")
            numerical_match(rs,contact_v2[sid]["robot_sliding_mps"],f"{sid} robot slide")
            if hn!=int(contact_v2[sid]["human_sliding_samples"]) or rn!=int(contact_v2[sid]["robot_sliding_samples"]):
                raise ValueError(f"{sid}: sliding sample count")
            acceleration,jerk=joint_dynamics(r["joint_pos_rad"],fps,idx,both)
            numerical_match(rms(acceleration),robot_v2[sid]["joint_accel_rms_radps2"],f"{sid} accel")
            numerical_match(rms(jerk),robot_v2[sid]["joint_jerk_rms_radps3"],f"{sid} jerk")
            if (np.isfinite(acceleration).sum()!=int(robot_v2[sid]["joint_accel_samples"]) or
                np.isfinite(jerk).sum()!=int(robot_v2[sid]["joint_jerk_samples"])):
                raise ValueError(f"{sid}: derivative sample count")
            count,fraction,magnitude,samples=joint_limits(r["joint_pos_rad"],r["joint_limits_rad"],
                                                            r["joint_limited"],both)
            if count!=int(robot_v2[sid]["joint_limit_violations"]):
                raise ValueError(f"{sid}: joint-limit count")
            numerical_match(fraction,robot_v2[sid]["joint_limit_violation_fraction"],f"{sid} limit fraction")
            xml=str(r["robot_xml"])
            if xml not in model_cache: model_cache[xml]=mj.MjModel.from_xml_path(xml)
            for frame in (0,150,299):
                if success[frame]:
                    check_fk(model_cache[xml],r["qpos"][frame],com["com_m"][frame],
                             com["sole_height_m"][frame],frame,sid)
            floor=float(com["floor_z_m"])
            depth=np.maximum(floor-com["sole_height_m"],0)
            numerical_match(float(np.max(depth[both])),robot_v2[sid]["foot_penetration_max_m"],f"{sid} penetration")
            numerical_match(float(np.mean(depth[both]>1e-4)),robot_v2[sid]["foot_penetration_fraction"],f"{sid} penetration frequency")
            for filename in (f"{sid}_human_gt.png",f"{sid}_g1_gt.png"):
                if not (out/"figures/legacy"/filename).is_file():
                    raise ValueError(f"{sid}: missing stage visualization")
            for folder in ("contact","root_trajectory","joint_dynamics","com"):
                if not (analysis/"diagnostics"/folder/f"{sid}.png").is_file():
                    raise ValueError(f"{sid}: missing analysis visualization {folder}")
            summaries.append(dict(sequence_id=sid,frames=len(idx),fps=fps,
                gmr_success_frames=int(success.sum()),joint_limit_violations=count,
                root_rmse_scale_corrected_m=float(roots["root_rmse_scale_corrected_m"]),
                penetration_max_m=float(np.max(depth[both])),contact_transitions=hn))
    if sum(x["frames"] for x in summaries)!=1500:
        raise ValueError("unexpected holdout frame count")
    (out/"validation_summary.json").write_text(json.dumps(dict(
        passed=True,original_sequence_count=len(original),holdout_sequence_count=len(ids),
        holdout_frames=sum(x["frames"] for x in summaries),sequences=summaries),indent=2))
    print("validated 5 unseen B0 sequences, 1500 frames, original 18 hashes unchanged")
    for summary in summaries: print(summary)


if __name__=="__main__":
    main()
