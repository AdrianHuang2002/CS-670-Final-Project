#!/usr/bin/env python3
"""Visualization-only consolidated figures for the frozen 23-clip B0 protocol."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
from gt_baseline.evaluation import (contact_coverage, derivative, foot_sliding,
                                    joint_dynamics, norm, rms, root_comparison)
from gt_baseline.pipeline import read_manifest
from plot_b0_v2_4 import HUMAN, ROBOT, SCALED, xyz_traj

ORIGINAL = PROJECT / "results/evaluation/b0_v2_4"
HOLDOUT = PROJECT / "results/evaluation/b0_holdout_v1"
FROZEN = PROJECT / "configs/b0_protocol_frozen.yaml"
DEFAULT_OUTPUT = PROJECT / "results/evaluation/b0_final_figures"


def save(fig, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=210, bbox_inches="tight")
    plt.close(fig)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path):
    with path.open(newline="") as stream:
        items = list(csv.DictReader(stream))
    ids = [row["sequence_id"] for row in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate IDs in {path}")
    return {row["sequence_id"]: row for row in items}


def matched(value, recorded, label, atol=1e-7):
    if not np.isclose(float(value), float(recorded), rtol=1e-6, atol=atol):
        raise ValueError(f"{label}: computed {value}, validated CSV {recorded}")


def dataset(group):
    if group == "original":
        return dict(input_dir=PROJECT / "outputs", metrics_dir=ORIGINAL / "metrics",
                    diagnostics=PROJECT / "results/evaluation/b0_v2_3/diagnostics",
                    contacts=ORIGINAL / "contacts", manifest=PROJECT / "configs/gt_sequences.yaml")
    return dict(input_dir=HOLDOUT / "outputs", metrics_dir=HOLDOUT / "analysis/metrics",
                diagnostics=HOLDOUT / "analysis/diagnostics",
                contacts=HOLDOUT / "analysis/contacts",
                manifest=PROJECT / "configs/gt_holdout_sequences.yaml")


def setup_style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "figure.titlesize": 14,
        "savefig.facecolor": "white", "axes.spines.top": False,
        "axes.spines.right": False, "grid.alpha": .22,
    })


def summary_text(group, sid, n, fps, values, kind):
    prefix = f"{sid}  |  {group}  |  {n} frames at {fps:g} FPS"
    if kind == "human":
        return (prefix + "\n" +
            f"Root path {values['root_path_m']:.3f} m  ·  "
            f"joint acceleration RMS {values['joint_accel_rms_mps2']:.3f} m/s²  ·  "
            f"stance sliding {values['sliding_mps']:.3f} m/s  ·  flight {values['flight_fraction']:.1%}")
    return (prefix + "\n" +
        f"3D root RMSE raw / scaled {values['root_rmse_raw_m']:.3f} / {values['root_rmse_scale_corrected_m']:.3f} m  ·  "
        f"path ratio {values['root_path_ratio']:.3f}  ·  scaled velocity RMSE {values['root_velocity_rmse_scale_corrected_mps']:.3f} m/s\n"+
        f"Stance sliding {values['sliding_mps']:.3f} m/s  ·  joint accel / jerk RMS "
        f"{values['joint_accel_rms_radps2']:.2f} rad/s² / {values['joint_jerk_rms_radps3']:.1f} rad/s³  ·  "
        f"COM Z range {values['com_vertical_range_m']:.3f} m  ·  max floor penetration {values['foot_penetration_max_m']:.3f} m")


def finite_rms_by_frame(values):
    values = np.asarray(values, float)
    axes = tuple(range(1, values.ndim))
    counts = np.isfinite(values).sum(axis=axes)
    out = np.sqrt(np.nansum(values * values, axis=axes) / np.maximum(counts, 1))
    out[counts == 0] = np.nan
    return out


def annotate_contact(ax, stance, t):
    ax.step(t, stance[:, 0].astype(float), where="mid", color=HUMAN, label="left contact")
    ax.step(t, stance[:, 1].astype(float) + 1.25, where="mid", color=ROBOT, label="right contact")
    ax.set(yticks=[0, 1, 1.25, 2.25], yticklabels=["L off", "L on", "R off", "R on"],
           ylim=(-.15, 2.45), ylabel="GT-derived contact")
    ax.legend(loc="upper right", ncol=2)


def trajectory_panel(ax, human, robot=None, scale=1.0):
    if robot is None:
        origin = human - human[0]
        ax.plot(origin[:, 0], origin[:, 1], color=HUMAN, lw=1.6, label="SMPL GT")
        ax.scatter(origin[0, 0], origin[0, 1], c=HUMAN, marker="o", s=36)
        ax.scatter(origin[-1, 0], origin[-1, 1], c=HUMAN, marker="X", s=48)
        ax.set(xlabel="Origin-aligned X (m)", ylabel="Origin-aligned Y (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(loc="best")
    else:
        # Reuse the validated trajectory styling and fixed-scale convention.
        xyz_traj(ax, human, robot, scale, "scale")


def foot_stance_speed(feet, stance, fps, indices, valid):
    speed = np.full((len(feet), 2), np.nan)
    contiguous = (np.diff(indices) == 1)[:, None]
    active = (stance[1:] & stance[:-1] & valid[1:, None] & valid[:-1, None] & contiguous)
    horizontal = np.linalg.norm(np.diff(feet[:, :, :2], axis=0), axis=-1) * fps
    speed[1:][active] = horizontal[active]
    return speed


def make_human(group, sid, out, frame, row, contact_row):
    idx, fps, t = frame["indices"], frame["fps"], frame["time"]
    root, joints, feet, stance = frame["human_root"], frame["human_joints"], frame["human_feet"], frame["stance"]
    ground = frame["human_ground"]
    valid = frame["valid"]
    velocity = derivative(root, fps, idx, valid)
    speed = norm(velocity)
    acceleration = derivative(joints, fps, idx, valid, 2)
    acceleration_rms_frame = finite_rms_by_frame(norm(acceleration))
    human_sliding, sliding_samples, _ = foot_sliding(feet, stance, fps, idx, valid)
    coverage = contact_coverage(stance, fps, idx, valid)
    path = float(np.linalg.norm(np.diff(root, axis=0), axis=1).sum())
    values = dict(root_path_m=path,
                  joint_accel_rms_mps2=rms(norm(acceleration)),
                  sliding_mps=human_sliding, flight_fraction=coverage["flight_fraction"])
    for key, recorded in (("root_path_m", row["root_path_m"]),
                          ("joint_accel_rms_mps2", row["joint_accel_rms_mps2"]),
                          ("sliding_mps", contact_row["human_sliding_mps"]),
                          ("flight_fraction", contact_row["flight_fraction"])):
        matched(values[key], recorded, f"{sid} human {key}")
    if sliding_samples != int(contact_row["human_sliding_samples"]):
        raise ValueError(f"{sid}: human sliding sample mismatch")
    fig = plt.figure(figsize=(16, 9.5), layout="constrained")
    grid = fig.add_gridspec(2, 3)
    axes = [fig.add_subplot(grid[i, j]) for i in range(2) for j in range(3)]
    trajectory_panel(axes[0], root)
    axes[0].set_title("A · root trajectory (XY)")
    axes[1].plot(t, speed, color=HUMAN, lw=1.2)
    axes[1].set(xlabel="Time since clip start (s)", ylabel="Root speed (m/s)",
                title="B · root velocity magnitude")
    for side, color, label in ((0, HUMAN, "left foot joint"), (1, ROBOT, "right foot joint")):
        axes[2].plot(t, feet[:, side, 2], color=color, label=label, lw=1.1)
    axes[2].plot(t, ground, color="black", ls=":", label="estimated human ground")
    axes[2].set(xlabel="Time since clip start (s)", ylabel="World Z (m)",
                title="C · SMPL foot joint height")
    axes[2].legend(loc="best")
    annotate_contact(axes[3], stance, t)
    axes[3].set(xlabel="Time since clip start (s)", title="D · canonical heuristic contact")
    axes[4].plot(t, acceleration_rms_frame, color=HUMAN, lw=1.1)
    axes[4].set(xlabel="Time since clip start (s)", ylabel="Joint acceleration RMS (m/s²)",
                title="E · SMPL joint acceleration")
    axes[5].axis("off")
    axes[5].text(0, .98,
        "B0 human ground truth\n\n"
        "Foot height uses the SMPL foot joints.\n"
        "Contact is heuristic GT-derived, not an EMDB label.\n"
        "No motion smoothing or frame-level alignment.\n\n"
        f"Valid stance transitions: {sliding_samples}\n"
        f"Left/right contact: {coverage['left_contact_fraction']:.1%} / {coverage['right_contact_fraction']:.1%}\n"
        f"Joint acceleration RMS: {values['joint_accel_rms_mps2']:.3f} m/s²",
        va="top", fontsize=10, linespacing=1.6)
    for ax in axes[:5]: ax.grid(alpha=.22)
    fig.suptitle(summary_text(group, sid, len(idx), fps, values, "human"),
                 y=.995, fontsize=11)
    fig.get_layout_engine().set(rect=(0, 0, 1, .90))
    target = out / group / f"{sid}_human_gt"
    save(fig, target)
    return dict(path=str(target), values=values, stance_transitions=sliding_samples)


def make_robot(group, sid, out, frame, robot_row, root_row, contact_row, scale):
    idx, fps, t = frame["indices"], frame["fps"], frame["time"]
    human, robot, valid = frame["human_root"], frame["robot_root"], frame["both_valid"]
    stance = frame["stance"]
    feet = frame["robot_feet"]
    soles, floor = frame["robot_soles"], frame["floor_z"]
    com = frame["com"]
    q = frame["q"]
    root_metrics = root_comparison(robot, human, fps, idx, valid, scale)
    for key in ("root_rmse_raw_m", "root_rmse_scale_corrected_m",
                "root_velocity_rmse_scale_corrected_mps"):
        matched(root_metrics[key], root_row[key], f"{sid} {key}")
    root_error = norm((robot - robot[0]) - scale * (human - human[0]))
    velocity_error = norm(derivative(robot, fps, idx, valid) -
                          scale * derivative(human, fps, idx, valid))
    matched(rms(root_error), root_row["root_rmse_scale_corrected_m"], f"{sid} plotted root error")
    matched(rms(velocity_error), root_row["root_velocity_rmse_scale_corrected_mps"],
            f"{sid} plotted velocity error")
    robot_sliding, sliding_samples, _ = foot_sliding(feet, stance, fps, idx, valid)
    matched(robot_sliding, contact_row["robot_sliding_mps"], f"{sid} robot sliding")
    if sliding_samples != int(contact_row["robot_sliding_samples"]):
        raise ValueError(f"{sid}: robot sliding sample mismatch")
    acceleration, jerk = joint_dynamics(q, fps, idx, valid)
    matched(rms(acceleration), robot_row["joint_accel_rms_radps2"], f"{sid} robot acceleration")
    matched(rms(jerk), robot_row["joint_jerk_rms_radps3"], f"{sid} robot jerk")
    depth = np.maximum(floor - soles, 0)
    matched(float(np.max(depth[valid])), robot_row["foot_penetration_max_m"],
            f"{sid} penetration")
    matched(float(np.ptp(com[valid, 2])), robot_row["com_vertical_range_m"],
            f"{sid} COM Z range")
    human_path = float(np.linalg.norm(np.diff(human, axis=0), axis=1).sum())
    robot_path = float(np.linalg.norm(np.diff(robot, axis=0), axis=1).sum())
    matched(robot_path / human_path, root_row["root_path_ratio"], f"{sid} path ratio")
    values = {key: float(root_row[key]) for key in
              ("root_rmse_raw_m", "root_rmse_scale_corrected_m",
               "root_velocity_rmse_scale_corrected_mps", "root_path_ratio")}
    values.update({key: float(robot_row[key]) for key in
                   ("joint_accel_rms_radps2", "joint_jerk_rms_radps3",
                    "com_vertical_range_m", "foot_penetration_max_m")})
    values["sliding_mps"] = robot_sliding
    stance_speed = foot_stance_speed(feet, stance, fps, idx, valid)
    fig = plt.figure(figsize=(17, 13), layout="constrained")
    grid = fig.add_gridspec(3, 3)
    axes = [fig.add_subplot(grid[i, j]) for i in range(3) for j in range(3)]
    trajectory_panel(axes[0], human, robot, scale)
    axes[0].set_title("A · origin-aligned root XY; human × 0.9")
    axes[1].plot(t, root_error, color=ROBOT, lw=1.1)
    axes[1].set(xlabel="Time since clip start (s)", ylabel="3D root position error (m)",
                title="B · fixed-scale root error")
    axes[2].plot(t, velocity_error, color=ROBOT, lw=1.1)
    axes[2].set(xlabel="Time since clip start (s)", ylabel="3D root velocity error (m/s)",
                title="C · fixed-scale velocity error")
    for side, color, label in ((0, HUMAN, "left support"), (1, ROBOT, "right support")):
        axes[3].plot(t, soles[:, side] - floor, color=color, lw=1.1, label=label)
        axes[4].plot(t, stance_speed[:, side], color=color, lw=1.0,
                     label=f"{label} in expected stance")
        axes[8].plot(t, depth[:, side], color=color, lw=1.1, label=label)
    axes[3].axhline(0, color="black", ls=":", label="G1 ground plane")
    axes[3].set(xlabel="Time since clip start (s)", ylabel="Support Z − floor Z (m)",
                title="D · collision-sphere foot support")
    axes[3].legend(loc="best")
    axes[4].set(xlabel="Time since clip start (s)", ylabel="Horizontal toe-link speed (m/s)",
                title="E · canonical-GT expected stance sliding")
    axes[4].legend(loc="best")
    axes[5].plot(t, com[:, 2], color=SCALED, lw=1.2, label="mass-weighted COM")
    axes[5].plot(t, robot[:, 2], color=ROBOT, lw=1.0, alpha=.7, label="G1 root")
    axes[5].set(xlabel="Time since clip start (s)", ylabel="World Z (m)",
                title="F · COM and root height")
    axes[5].legend(loc="best")
    axes[6].plot(t, finite_rms_by_frame(acceleration), color=ROBOT, lw=1.1)
    axes[6].set(xlabel="Time since clip start (s)", ylabel="Joint acceleration RMS (rad/s²)",
                title="G · G1 joint acceleration")
    axes[7].plot(t, finite_rms_by_frame(jerk), color=ROBOT, lw=1.1)
    axes[7].set(xlabel="Time since clip start (s)", ylabel="Joint jerk RMS (rad/s³)",
                title="H · G1 joint jerk")
    axes[8].set(xlabel="Time since clip start (s)", ylabel="Penetration depth (m)",
                title="I · floor penetration")
    axes[8].legend(loc="best")
    for ax in axes: ax.grid(alpha=.22)
    offset_note = ("Frozen B0 ground reference: clip foot offset measured before 0.9 GMR scaling "
                   "and subtracted afterward. No vertical correction applied.")
    fig.suptitle(summary_text(group, sid, len(idx), fps, values, "robot") + "\n" + offset_note,
                 y=.995, fontsize=11)
    fig.get_layout_engine().set(rect=(0, 0, 1, .86))
    target = out / group / f"{sid}_g1_gt"
    save(fig, target)
    return dict(path=str(target), values=values, stance_transitions=sliding_samples)


def load_frame(group, sid, spec, protocol):
    hp = spec["input_dir"] / "gt_human" / f"{sid}.npz"
    rp = spec["input_dir"] / "gt_g1" / f"{sid}.npz"
    contact_path = spec["diagnostics"] / "contact" / f"{sid}.npz"
    com_path = spec["diagnostics"] / "com" / f"{sid}.npz"
    canonical_path = spec["contacts"] / f"{sid}.npz"
    with np.load(hp, allow_pickle=False) as h, np.load(rp, allow_pickle=False) as r, \
         np.load(contact_path, allow_pickle=False) as contact, \
         np.load(com_path, allow_pickle=False) as com, \
         np.load(canonical_path, allow_pickle=False) as canonical:
        idx = h["frame_indices"]
        fps = float(h["fps"])
        if (fps != float(protocol["frame_selection"]["fps"]) or fps != float(r["fps"]) or
            not np.array_equal(idx, r["frame_indices"]) or
            not np.array_equal(idx, contact["frame_indices"]) or
            not np.array_equal(idx, com["frame_indices"]) or
            not np.array_equal(idx, canonical["frame_indices"]) or
            not np.array_equal(h["stance"], r["stance"]) or
            not np.array_equal(h["stance"], canonical["left_right_stance"]) or
            not np.array_equal(h["stance"], contact["stance"])):
            raise ValueError(f"{sid}: frame/FPS/contact mismatch")
        if (str(h["contact_method"]) != protocol["contacts"]["method"] or
            float(h["contact_height_threshold_m"]) != protocol["contacts"]["height_threshold_m"] or
            float(h["contact_speed_threshold_mps"]) != protocol["contacts"]["three_dimensional_speed_threshold_mps"]):
            raise ValueError(f"{sid}: contact protocol drift")
        names = list(h["joint_names"].astype(str))
        human_valid = h["validity"].astype(bool)
        robot_valid = human_valid & r["success"].astype(bool)
        if not np.all(human_valid) or not np.all(robot_valid):
            raise ValueError(f"{sid}: unexpected invalid frame in validated B0 output")
        return dict(indices=idx.copy(), fps=fps, time=(idx - idx[0]) / fps,
                    human_root=h["root_pos_m"].copy(), human_joints=h["joints_m"].copy(),
                    human_feet=h["joints_m"][:, [names.index("left_foot"), names.index("right_foot")]].copy(),
                    human_ground=contact["ground_height_m"].copy(),
                    stance=h["stance"].astype(bool).copy(), valid=human_valid,
                    robot_root=r["root_pos_m"].copy(), robot_feet=r["foot_positions_m"].copy(),
                    robot_soles=com["sole_height_m"].copy(), floor_z=float(com["floor_z_m"]),
                    com=com["com_m"].copy(), q=r["joint_pos_rad"].copy(), both_valid=robot_valid,
                    input_paths=[hp, rp, canonical_path, contact_path, com_path])


def aggregate(out, all_rows):
    ids = [x["sid"] for x in all_rows]
    labels = [sid + ("*" if x["group"] == "holdout" else "")
              for sid, x in zip(ids, all_rows)]
    colors = [HUMAN if x["group"] == "original" else SCALED for x in all_rows]
    x = np.arange(len(ids))
    group_hint = "Left of divider: original 18 · IDs with *: unseen holdout 5"

    def create(name, title, panels):
        fig, axes = plt.subplots(len(panels), 1, figsize=(16, 4.3 * len(panels)),
                                 sharex=True, layout="constrained")
        axes = np.atleast_1d(axes)
        for ax, panel in zip(axes, panels):
            series = panel["series"]
            if len(series) == 1:
                values, label = series[0]
                ax.bar(x, values, color=colors, width=.75, label=label)
            else:
                width = .8 / len(series)
                for j, (values, label) in enumerate(series):
                    ax.bar(x + (j - (len(series)-1)/2)*width, values, width,
                           color=(HUMAN, ROBOT, SCALED)[j], label=label)
            if panel.get("reference") is not None:
                ax.axhline(panel["reference"], color="black", ls=":",
                           label=f"frozen GMR scale {panel['reference']:.1f}")
            ax.axvline(17.5, color="black", alpha=.25, lw=1)
            ax.set(ylabel=panel["ylabel"], title=panel.get("title", ""))
            ax.grid(axis="y", alpha=.22)
            ax.legend(loc="upper left", ncol=3)
        axes[-1].set(xticks=x, xticklabels=labels, xlabel="Sequence ID")
        axes[-1].tick_params(axis="x", rotation=65)
        fig.suptitle(title + "\n" + group_hint, y=.995, fontsize=13)
        fig.get_layout_engine().set(rect=(0, 0, 1, .91))
        save(fig, out / "aggregate" / name)

    def col(table, key):
        return [float(x[table][key]) for x in all_rows]

    create("root_trajectory_errors", "B0 root trajectory error · origin-aligned 3D",
        [dict(series=[(col("root", "root_rmse_raw_m"), "raw RMSE"),
                      (col("root", "root_rmse_scale_corrected_m"), "fixed-scale corrected RMSE")],
              ylabel="Root position RMSE (m)"),
         dict(series=[(col("root", "root_velocity_rmse_raw_mps"), "raw velocity RMSE"),
                      (col("root", "root_velocity_rmse_scale_corrected_mps"), "fixed-scale corrected velocity RMSE")],
              ylabel="Root velocity RMSE (m/s)")])
    create("root_path_ratio", "B0 robot-to-human root path-length ratio",
        [dict(series=[(col("root", "root_path_ratio"), "observed path ratio")],
              ylabel="Path-length ratio", reference=.9)])
    create("foot_sliding", "B0 expected-stance horizontal foot sliding · canonical GT contacts",
        [dict(series=[(col("contact", "human_sliding_mps"), "SMPL human"),
                      (col("contact", "robot_sliding_mps"), "G1 retargeted")],
              ylabel="Mean sliding (m/s)")])
    create("joint_dynamics", "B0 G1 joint dynamics · scalar RMS over valid frame-joint samples",
        [dict(series=[(col("robot", "joint_accel_rms_radps2"), "G1 joint acceleration")],
              ylabel="Acceleration RMS (rad/s²)"),
         dict(series=[(col("robot", "joint_jerk_rms_radps3"), "G1 joint jerk")],
              ylabel="Jerk RMS (rad/s³)")])
    create("contact_coverage", "B0 GT-derived heuristic contact coverage",
        [dict(series=[(col("contact", "left_contact_fraction"), "left"),
                      (col("contact", "right_contact_fraction"), "right"),
                      (col("contact", "flight_fraction"), "neither foot")],
              ylabel="Fraction of valid frames")])
    create("ground_penetration", "B0 G1 collision-sphere floor penetration · frozen ground reference",
        [dict(series=[(col("robot", "foot_penetration_max_m"), "maximum depth")],
              ylabel="Max penetration (m)"),
         dict(series=[(col("robot", "foot_penetration_fraction"), "foot-frame frequency")],
              ylabel="Penetration frequency")])
    create("com_statistics", "B0 G1 mass-weighted COM motion",
        [dict(series=[(col("robot", "com_vertical_range_m"), "vertical range")],
              ylabel="COM Z range (m)"),
         dict(series=[(col("robot", "com_velocity_rms_mps"), "velocity RMS")],
              ylabel="COM speed RMS (m/s)"),
         dict(series=[(col("robot", "com_accel_rms_mps2"), "acceleration RMS")],
              ylabel="COM acceleration RMS (m/s²)")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() and (out / "plot_audit.json").exists():
        raise SystemExit(f"completed figure set exists: {out}; choose a new output version")
    setup_style()
    protocol_bytes = FROZEN.read_bytes()
    protocol_hash = hashlib.sha256(protocol_bytes).hexdigest()
    protocol = yaml.safe_load(protocol_bytes)
    if protocol["gmr"]["pelvis_root_scale"] != .9:
        raise ValueError("unexpected frozen root scale")
    frozen_paths = {**protocol["implementation_sha256"],
        protocol["baseline_manifest"]: protocol["baseline_manifest_sha256"],
        protocol["holdout_manifest"]: protocol["holdout_manifest_sha256"],
        protocol["gmr"]["ik_config"]: protocol["gmr"]["ik_config_sha256"],
        protocol["gmr"]["robot_xml"]: protocol["gmr"]["robot_xml_sha256"]}
    for path, expected in frozen_paths.items():
        if sha(PROJECT / path) != expected:
            raise ValueError(f"frozen protocol file changed: {path}")
    all_rows, input_hashes, figure_values = [], {}, {}
    for group in ("original", "holdout"):
        spec = dataset(group)
        entries = read_manifest(spec["manifest"])
        ids = [e if isinstance(e, str) else e["id"] for e in entries]
        metrics = {name: csv_rows(spec["metrics_dir"] / filename) for name, filename in (
            ("human", "human_per_clip.csv"), ("robot", "robot_per_clip.csv"),
            ("root", "root_comparison_per_clip.csv"), ("contact", "contact_per_clip.csv"))}
        if any(set(table) != set(ids) for table in metrics.values()):
            raise ValueError(f"{group}: metric IDs disagree with frozen manifest")
        for sid in ids:
            frame = load_frame(group, sid, spec, protocol)
            for path in frame["input_paths"]:
                input_hashes[str(path.relative_to(PROJECT))] = sha(path)
            for filename in ("human_per_clip.csv", "robot_per_clip.csv",
                             "root_comparison_per_clip.csv", "contact_per_clip.csv"):
                path = spec["metrics_dir"] / filename
                input_hashes[str(path.relative_to(PROJECT))] = sha(path)
            h = make_human(group, sid, out, frame, metrics["human"][sid], metrics["contact"][sid])
            r = make_robot(group, sid, out, frame, metrics["robot"][sid],
                           metrics["root"][sid], metrics["contact"][sid],
                           float(protocol["gmr"]["pelvis_root_scale"]))
            figure_values[f"{group}/{sid}"] = dict(frames=len(frame["indices"]), fps=frame["fps"],
                                                      human=h, robot=r)
            all_rows.append(dict(group=group, sid=sid,
                human=metrics["human"][sid], robot=metrics["robot"][sid],
                root=metrics["root"][sid], contact=metrics["contact"][sid]))
            print(f"{group} {sid}: consolidated human and G1 figures", flush=True)
    if len(all_rows) != 23 or sum(x["group"] == "original" for x in all_rows) != 18:
        raise ValueError("expected 18 original and five holdout sequences")
    aggregate(out, all_rows)
    if hashlib.sha256(FROZEN.read_bytes()).hexdigest() != protocol_hash:
        raise ValueError("frozen protocol changed during plotting")
    for relative, expected in input_hashes.items():
        if sha(PROJECT / relative) != expected:
            raise ValueError(f"input changed during plotting: {relative}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "plot_audit.json").write_text(json.dumps(dict(
        protocol_sha256=protocol_hash, frozen_file_sha256=frozen_paths,
        input_sha256=input_hashes, figure_values=figure_values,
        aggregate_plot_names=["root_trajectory_errors", "root_path_ratio",
            "foot_sliding", "joint_dynamics", "contact_coverage",
            "ground_penetration", "com_statistics"],
        sequence_count=23, original_count=18, holdout_count=5), indent=2))
    print("generated 46 consolidated figure pairs and seven aggregate figure pairs", flush=True)


if __name__ == "__main__":
    main()
