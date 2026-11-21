#!/usr/bin/env python3
"""Evaluate saved B0 NPZ pairs without rerunning SMPL or GMR."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from gt_baseline.evaluation import (contact_coverage, derivative, foot_sliding,
    joint_dynamics, joint_limits, mass_weighted_com, norm, rms, root_comparison, runs)
from gt_baseline.pipeline import read_manifest

VERSION = "b0_v2_3"
PROBLEM_IDS = {"P4_37", "P8_67", "P6_47", "P3_28", "P9_75", "P6_46"}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def number(x):
    x = float(x)
    return x if math.isfinite(x) else None


def source_revision(path):
    if not path.exists():
        return None
    result = subprocess.run(["git","-C",str(path),"rev-parse","HEAD"],
                            capture_output=True,text=True,check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def stats(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {k: None for k in ("mean", "std", "median", "min", "max", "p05", "p25", "p75", "p95")}
    return dict(mean=float(v.mean()), std=float(v.std()), median=float(np.median(v)),
                min=float(v.min()), max=float(v.max()), p05=float(np.percentile(v, 5)),
                p25=float(np.percentile(v, 25)), p75=float(np.percentile(v, 75)),
                p95=float(np.percentile(v, 95)))


def contact_ground_diagnostic(feet, fps, indices, valid, speed_threshold, height_threshold):
    """Reconstruct the ground envelope used by slow_foot_local_terrain_v1."""
    speed = norm(derivative(feet, fps, indices, valid))
    height = feet[:, :, 2]
    ground = np.full(len(feet), np.nan)
    radius = max(1, round(fps / 2))
    for run in runs(indices, valid):
        slow = speed[run] <= speed_threshold
        candidates = np.array([np.min(height[run[j], slow[j]]) if slow[j].any() else np.nan
                               for j in range(len(run))])
        low = np.array([np.nanmin(candidates[max(0,j-radius):min(len(run),j+radius+1)])
                        if np.isfinite(candidates[max(0,j-radius):min(len(run),j+radius+1)]).any()
                        else np.nan for j in range(len(run))])
        anchor = np.isfinite(candidates) & (candidates <= low + height_threshold)
        if anchor.any():
            ground[run] = np.interp(np.arange(len(run)), np.flatnonzero(anchor), candidates[anchor])
    return ground, speed


def contact_plot(path, feet, stance, indices, fps, valid, ground, speed, height_threshold, speed_threshold):
    t = indices / fps
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True, layout="constrained")
    for side, color in enumerate(("#225ea8", "#e6550d")):
        label = ("left", "right")[side]
        axes[0].plot(t, feet[:, side, 2], color=color, label=f"{label} ankle/foot joint")
        v = derivative(feet[:, side], fps, indices, valid)
        axes[1].plot(t, norm(v[:, :2]), color=color, label=f"{label} horizontal")
        axes[2].plot(t, v[:, 2], color=color, label=f"{label} vertical")
        axes[3].step(t, stance[:, side].astype(float) + side * 1.3, where="mid", color=color, label=label)
    axes[0].plot(t, ground, "k--", linewidth=1, label="estimated ground")
    axes[0].plot(t, ground + height_threshold, "k:", linewidth=1, label="height threshold")
    axes[1].axhline(speed_threshold, color="black", linestyle=":", label="3D speed threshold")
    axes[2].axhline(0, color="black", linewidth=.6)
    flight = valid & ~stance.any(axis=1)
    for run in runs(indices, flight):
        for ax in axes:
            ax.axvspan(t[run[0]], t[run[-1]] + 1/fps, color="gray", alpha=.13)
    for ax, ylabel in zip(axes, ("Height (m)", "Horizontal speed (m/s)",
                                 "Vertical speed (m/s)", "Contact / flight")):
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper right", fontsize=8, ncol=2)
        ax.grid(alpha=.2)
    axes[-1].set_xlabel("Time (s); gray spans = heuristic flight")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def robot_fk(model, qpos, success):
    data = mj.MjData(model)
    com = np.full((len(qpos), 3), np.nan)
    soles = np.full((len(qpos), 2), np.nan)
    masses = model.body_mass.copy()
    foot_geoms = []
    for side in ("left", "right"):
        body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link")
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body
                 and model.geom_contype[g] and model.geom_conaffinity[g]
                 and (model.geom_type[g] == mj.mjtGeom.mjGEOM_BOX or
                      model.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE)]
        foot_geoms.append(geoms)
    floor = [g for g in range(model.ngeom) if model.geom_type[g] == mj.mjtGeom.mjGEOM_PLANE
             and model.geom_bodyid[g] == 0]
    floor_z = float(model.geom_pos[floor[0], 2]) if len(floor) == 1 else None
    for i in np.flatnonzero(success):
        data.qpos[:] = qpos[i]
        mj.mj_forward(model, data)
        com[i] = mass_weighted_com(data.xipos, masses)
        if floor_z is not None:
            for side, geoms in enumerate(foot_geoms):
                # Lowest support point of each active foot collision sphere/box.
                soles[i, side] = min(float(data.geom_xpos[g, 2] -
                    (model.geom_size[g,0] if model.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE
                     else np.sum(np.abs(data.geom_xmat[g].reshape(3,3)[2]) * model.geom_size[g])))
                    for g in geoms) if geoms else np.nan
    return com, soles, floor_z, [len(g) for g in foot_geoms], float(masses.sum())


def evaluate_one(sid, out, model_cache, input_dir):
    hp = input_dir / "gt_human" / f"{sid}.npz"
    rp = input_dir / "gt_g1" / f"{sid}.npz"
    with np.load(hp, allow_pickle=False) as h, np.load(rp, allow_pickle=False) as r:
        idx, fps, valid = h["frame_indices"], float(h["fps"]), h["validity"].astype(bool)
        success = r["success"].astype(bool)
        if (not np.array_equal(idx, r["frame_indices"]) or fps != float(r["fps"]) or
            not np.array_equal(h["stance"], r["stance"]) or
            not np.allclose(h["timestamps_s"], idx/fps) or
            not np.allclose(r["timestamps_s"], idx/fps) or
            not np.all(np.diff(idx) == 1)):
            raise ValueError(f"{sid}: frame/FPS/contact mismatch")
        if not np.all(np.isfinite(h["joints_m"][valid])) or not np.all(np.isfinite(r["qpos"][success])):
            raise ValueError(f"{sid}: nonfinite valid motion")
        if str(r["human_npz_sha256"]) != hashlib.sha256(hp.read_bytes()).hexdigest():
            raise ValueError(f"{sid}: robot output does not match human NPZ")
        names = list(h["joint_names"].astype(str))
        feet_h = h["joints_m"][:, [names.index("left_foot"), names.index("right_foot")]]
        stance = h["stance"].astype(bool)
        both_valid = valid & success
        contact = contact_coverage(stance, fps, idx, valid)
        hs, hn, _ = foot_sliding(feet_h, stance, fps, idx, valid)
        rs, rn, _ = foot_sliding(r["foot_positions_m"], stance, fps, idx, both_valid)
        scale_config = json.loads(Path(str(r["gmr_config"])).read_text())
        scale = float(scale_config["human_scale_table"]["pelvis"])
        # GMR was called without actual_human_height, so ratio is exactly one.
        target = scale * h["root_pos_m"].copy()
        target[:, 2] -= float(r["source_ground_offset_m"])
        target_residual = norm(r["gmr_root_target_m"] - target)
        if np.max(target_residual[both_valid]) > 1e-5:
            raise ValueError(f"{sid}: GMR effective scale/offset does not explain saved targets")
        roots = root_comparison(r["root_pos_m"], h["root_pos_m"], fps, idx, both_valid, scale)
        q = r["joint_pos_rad"]
        acceleration, jerk = joint_dynamics(q, fps, idx, both_valid)
        joint_names = r["joint_names"].astype(str)
        lim_count, lim_fraction, lim_max, lim_samples = joint_limits(
            q, r["joint_limits_rad"], r["joint_limited"], both_valid)
        xml = str(r["robot_xml"])
        if xml not in model_cache:
            model_cache[xml] = mj.MjModel.from_xml_path(xml)
        model = model_cache[xml]
        com, soles, floor_z, foot_counts, mass = robot_fk(model, r["qpos"], both_valid)
        cv = derivative(com, fps, idx, both_valid)
        ca = derivative(com, fps, idx, both_valid, 2)
        com_valid = com[both_valid]
        penetration = np.maximum(floor_z - soles, 0) if floor_z is not None and all(foot_counts) else None
        ground_available = penetration is not None and np.isfinite(penetration[both_valid]).all()
        contact_row = dict(sequence_id=sid, frames=len(idx), fps=fps, **contact,
                           human_sliding_mps=hs, human_sliding_samples=hn,
                           robot_sliding_mps=rs, robot_sliding_samples=rn)
        human_row = dict(sequence_id=sid, frames=len(idx), fps=fps, valid_frames=int(valid.sum()),
                         root_path_m=float(np.sum(norm(np.diff(h["root_pos_m"], axis=0))[valid[1:] & valid[:-1]])),
                         joint_accel_rms_mps2=rms(norm(derivative(h["joints_m"], fps, idx, valid, 2))),
                         sliding_mps=hs, sliding_samples=hn)
        robot_row = dict(sequence_id=sid, frames=len(idx), fps=fps, valid_frames=int(both_valid.sum()),
                         root_path_m=float(np.sum(norm(np.diff(r["root_pos_m"], axis=0))[both_valid[1:] & both_valid[:-1]])),
                         success_fraction=float(success.mean()), joint_accel_rms_radps2=rms(acceleration),
                         joint_jerk_rms_radps3=rms(jerk), joint_accel_samples=int(np.isfinite(acceleration).sum()),
                         joint_jerk_samples=int(np.isfinite(jerk).sum()),
                         sliding_mps=rs, sliding_samples=rn,
                         com_displacement_m=float(norm(com_valid[-1]-com_valid[0])),
                         com_velocity_rms_mps=rms(norm(cv)), com_accel_rms_mps2=rms(norm(ca)),
                         com_vertical_range_m=float(np.ptp(com_valid[:,2])),
                         robot_mass_kg=mass, joint_limit_violations=lim_count,
                         joint_limit_violation_fraction=lim_fraction,
                         joint_limit_max_magnitude_rad=lim_max, joint_limit_samples=lim_samples,
                         foot_penetration_max_m=float(np.nanmax(penetration[both_valid])) if ground_available else float("nan"),
                         foot_penetration_fraction=float(np.mean(penetration[both_valid] > 1e-4)) if ground_available else float("nan"),
                         foot_penetration_samples=int(penetration[both_valid].size) if ground_available else 0)
        root_row = dict(sequence_id=sid, frames=len(idx), valid_frames=int(both_valid.sum()),
                        gmr_effective_pelvis_scale=scale,
                        gmr_height_ratio=1.0, gmr_ground_offset_m=float(r["source_ground_offset_m"]),
                        root_target_max_residual_m=float(np.max(target_residual[both_valid])),
                        root_path_ratio=robot_row["root_path_m"] / human_row["root_path_m"], **roots)
        ground, speed = contact_ground_diagnostic(feet_h, fps, idx, valid,
            float(h["contact_speed_threshold_mps"]), float(h["contact_height_threshold_m"]))
        diag = out / "diagnostics"
        near = np.abs(feet_h[:,:,2] - ground[:,None]) <= float(h["contact_height_threshold_m"])
        slow = speed <= float(h["contact_speed_threshold_mps"])
        flight = valid & ~stance.any(axis=1)
        audit = dict(sequence_id=sid, flight_frames=int(flight.sum()),
            flight_both_feet_high=int(np.sum(flight & ~near.any(axis=1))),
            flight_near_but_fast=int(np.sum(flight & near.any(axis=1) & ~(near & slow).any(axis=1))),
            flight_ground_undefined=int(np.sum(flight & ~np.isfinite(ground))),
            near_ground_either_fraction=float(np.mean(near.any(axis=1))),
            slow_either_fraction=float(np.mean(slow.any(axis=1))),
            both_feet_height_above_ground_median_m=number(np.nanmedian(np.min(feet_h[:,:,2]-ground[:,None],axis=1))))
        np.savez_compressed(diag / "contact" / f"{sid}.npz", frame_indices=idx,
            fps=fps, foot_positions_m=feet_h, stance=stance, validity=valid,
            ground_height_m=ground, foot_speed_3d_mps=speed,
            audit_json=json.dumps(audit),
            height_threshold_m=float(h["contact_height_threshold_m"]),
            speed_threshold_mps=float(h["contact_speed_threshold_mps"]))
        if plt is not None:
            contact_plot(diag / "contact" / f"{sid}.png", feet_h, stance, idx, fps, valid,
                         ground, speed, float(h["contact_height_threshold_m"]),
                         float(h["contact_speed_threshold_mps"]))
        np.savez_compressed(out / "contacts" / f"{sid}.npz", sequence_id=sid,
            frame_indices=idx, fps=fps, validity=valid, left_right_stance=stance,
            source_human_sha256=hashlib.sha256(hp.read_bytes()).hexdigest(),
            method="slow_foot_local_terrain_v1_frozen_b0_v2",
            height_threshold_m=float(h["contact_height_threshold_m"]),
            speed_threshold_mps=float(h["contact_speed_threshold_mps"]))
        t = idx / fps
        np.savez_compressed(diag / "root_trajectory" / f"{sid}.npz", frame_indices=idx,
            fps=fps, human_root_m=h["root_pos_m"], robot_root_m=r["root_pos_m"], scale=scale)
        np.savez_compressed(diag / "joint_dynamics" / f"{sid}.npz", frame_indices=idx,
            fps=fps, acceleration_radps2=acceleration, jerk_radps3=jerk)
        np.savez_compressed(diag / "com" / f"{sid}.npz", frame_indices=idx,
            fps=fps, com_m=com, robot_root_m=r["root_pos_m"], sole_height_m=soles,
            floor_z_m=floor_z if floor_z is not None else float("nan"))
        dynamics_rows = [dict(sequence_id=sid, joint_name=name,
            accel_rms_radps2=rms(acceleration[:,j]), jerk_rms_radps3=rms(jerk[:,j]),
            accel_p95_abs_radps2=number(np.nanpercentile(np.abs(acceleration[:,j]),95)),
            jerk_p95_abs_radps3=number(np.nanpercentile(np.abs(jerk[:,j]),95)),
            accel_samples=int(np.isfinite(acceleration[:,j]).sum()),
            jerk_samples=int(np.isfinite(jerk[:,j]).sum()))
            for j,name in enumerate(joint_names)]
        return human_row, robot_row, root_row, contact_row, dynamics_rows, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "results/evaluation" / VERSION)
    parser.add_argument("--input-dir", type=Path, default=PROJECT / "outputs")
    parser.add_argument("--manifest", type=Path, default=PROJECT / "configs/gt_sequences.yaml")
    args = parser.parse_args()
    out = args.output.resolve()
    input_dir = args.input_dir.resolve()
    implementation_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if out.exists() and (out / "provenance.json").exists():
        previous = json.loads((out / "provenance.json").read_text())
        if previous.get("implementation_sha256") == implementation_hash:
            print(f"skip completed evaluation {out}")
            return
        raise SystemExit(f"Evaluation from different implementation exists: {out}; choose a new --output")
    for folder in ("metrics", "contacts", "diagnostics/contact", "diagnostics/root_trajectory",
                   "diagnostics/joint_dynamics", "diagnostics/com", "figures", "logs"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    manifest = args.manifest.resolve()
    ids = [e if isinstance(e,str) else e["id"] for e in read_manifest(manifest)]
    config = dict(version=out.name, human_contact_method="slow_foot_local_terrain_v1",
                  contact_height_threshold_m=0.08, contact_3d_speed_threshold_mps=0.30,
                  joint_limit_tolerance_rad=1e-5, penetration_tolerance_m=1e-4,
                  contact_source="existing GT human NPZ; frozen canonical masks",
                  sliding="horizontal foot speed over consecutive valid contact frame pairs",
                  derivative="centered finite difference within contiguous valid runs; no smoothing",
                  robot_ground="known MuJoCo plane and four collision sphere geoms per foot",
                  root_alignment="one translation at first valid frame, no fitted scale",
                  scale="GMR config pelvis scale times height ratio 1.0 (no height supplied)",
                  manifest=str(manifest), sequence_ids=ids)
    (out / "evaluation_config.yaml").write_text(json.dumps(config, indent=2))
    hrows, rrows, roots, contacts, per_joint, audits = [], [], [], [], [], []
    model_cache = {}
    checkpoints = out / "metrics/checkpoints"
    checkpoints.mkdir(exist_ok=True)
    for sid in ids:
        checkpoint = checkpoints / f"{sid}.json"
        human_hash = hashlib.sha256((input_dir/"gt_human"/f"{sid}.npz").read_bytes()).hexdigest()
        robot_hash = hashlib.sha256((input_dir/"gt_g1"/f"{sid}.npz").read_bytes()).hexdigest()
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            if (saved["implementation_sha256"] == implementation_hash and
                saved["human_sha256"] == human_hash and saved["robot_sha256"] == robot_hash):
                h,r,root,c,j,audit = (saved[k] for k in ("human","robot","root","contact","joint","audit"))
                print(f"skip completed {sid}",flush=True)
            else:
                raise ValueError(f"{sid}: stale checkpoint; choose a new --output")
        else:
            h,r,root,c,j,audit = evaluate_one(sid,out,model_cache,input_dir)
            checkpoint.write_text(json.dumps(dict(implementation_sha256=implementation_hash,
                human_sha256=human_hash, robot_sha256=robot_hash,
                human=h,robot=r,root=root,contact=c,joint=j,audit=audit),allow_nan=True))
        hrows.append(h); rrows.append(r); roots.append(root); contacts.append(c); per_joint.extend(j); audits.append(audit)
        print(f"{sid}: {h['frames']} frames, flight={c['flight_fraction']:.3f}, jerk={r['joint_jerk_rms_radps3']:.1f}", flush=True)
    mdir = out / "metrics"
    for filename, rows in (("human_per_clip.csv", hrows), ("robot_per_clip.csv",rrows),
                           ("root_comparison_per_clip.csv",roots), ("contact_per_clip.csv",contacts),
                           ("robot_per_joint.csv",per_joint), ("contact_audit.csv",audits)):
        write_csv(mdir / filename, rows)
    aggregate = []
    for group, rows in (("human",hrows),("robot",rrows),("root",roots),("contact",contacts)):
        for key in rows[0]:
            if key in ("sequence_id","frames","fps","valid_frames"):
                continue
            try:
                values = np.asarray([float(row[key]) for row in rows])
            except (ValueError,TypeError):
                continue
            good = np.isfinite(values)
            weights = np.asarray([row.get("valid_frames",row["frames"]) for row in rows],float)
            if "sliding_mps" in key:
                sample_key = "sliding_samples" if key == "sliding_mps" else key.replace("_mps","_samples")
            elif "joint_jerk_rms" in key:
                sample_key = "joint_jerk_samples"
            elif "joint_accel_rms_radps2" in key:
                sample_key = "joint_accel_samples"
            elif "penetration" in key:
                sample_key = "foot_penetration_samples"
            elif "velocity" in key and group == "root":
                sample_key = "root_velocity_samples"
            elif "root_rmse" in key:
                sample_key = "root_error_samples"
            else:
                sample_key = "valid_frames"
            sample_counts = np.asarray([row.get(sample_key, row.get("valid_frames",row["frames"]))
                                        for row in rows],float)
            record = dict(group=group, metric=key, valid_sequences=int(good.sum()),
                          valid_frames=int(weights[good].sum()),
                          valid_metric_samples=int(sample_counts[good].sum()),
                          sequence_weighted=stats(values),
                          frame_weighted_mean=float(np.average(values[good],weights=weights[good])) if good.any() else None,
                          pooled_rms=float(np.sqrt(np.average(values[good]**2,weights=sample_counts[good])))
                          if good.any() and "rms" in key and sample_counts[good].sum() > 0 else None,
                          excluded_sequence_ids=[rows[i]["sequence_id"] for i in range(len(rows)) if not good[i]],
                          exclusion_criterion="nonfinite or unavailable per-clip metric")
            aggregate.append(record)
    (mdir / "aggregate_metrics.json").write_text(json.dumps(aggregate,indent=2,allow_nan=False))
    write_csv(mdir / "aggregate_metrics.csv", [dict(group=x["group"],metric=x["metric"],
        valid_sequences=x["valid_sequences"], valid_frames=x["valid_frames"],
        valid_metric_samples=x["valid_metric_samples"],frame_weighted_mean=x["frame_weighted_mean"],
        pooled_rms=x["pooled_rms"],
        excluded_sequence_ids=";".join(x["excluded_sequence_ids"]),
        **x["sequence_weighted"]) for x in aggregate])
    provenance = dict(version=out.name, manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        source_revisions={"EMDB":source_revision(PROJECT.parent/"EMDB"),
                          "GMR":source_revision(PROJECT.parent/"GMR")},
        gmr_configs={sid:{"path":str(np.load(input_dir/"gt_g1"/f"{sid}.npz",allow_pickle=False)["gmr_config"]),
                          "sha256":str(np.load(input_dir/"gt_g1"/f"{sid}.npz",allow_pickle=False)["gmr_config_sha256"])} for sid in ids},
        robot_models={sid:{"path":str(np.load(input_dir/"gt_g1"/f"{sid}.npz",allow_pickle=False)["robot_xml"]),
                           "sha256":hashlib.sha256(Path(str(np.load(input_dir/"gt_g1"/f"{sid}.npz",allow_pickle=False)["robot_xml"])).read_bytes()).hexdigest()} for sid in ids},
        input_human={sid:hashlib.sha256((input_dir/"gt_human"/f"{sid}.npz").read_bytes()).hexdigest() for sid in ids},
        input_robot={sid:hashlib.sha256((input_dir/"gt_g1"/f"{sid}.npz").read_bytes()).hexdigest() for sid in ids},
        implementation_sha256=implementation_hash)
    (out / "provenance.json").write_text(json.dumps(provenance,indent=2))
    print(f"evaluated {len(ids)} sequences, {sum(r['frames'] for r in hrows)} frames")


if __name__ == "__main__":
    main()
