#!/usr/bin/env python3
"""Plot available human and G1 reference trajectories and stance intervals."""
import argparse
import os
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sequence", required=True)
parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs")
parser.add_argument("--figures-dir", type=Path, default=PROJECT / "results/figures")
args = parser.parse_args()
os.environ.setdefault("MPLCONFIGDIR", "/tmp/cs670_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

human_path = args.output_dir / "gt_human" / f"{args.sequence}.npz"
if not human_path.exists():
    raise SystemExit(f"Missing human reference: {human_path}")
with np.load(human_path, allow_pickle=False) as human:
    t = human["timestamps_s"] - human["timestamps_s"][0]
    root = human["root_pos_m"]
    stance = human["stance"]
    fps = float(human["fps"])
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(root[:, 0], root[:, 1])
    plt.xlabel("World X (m)")
    plt.ylabel("World Y (m)")
    plt.axis("equal")
    plt.title("SMPL root trajectory")
    plt.subplot(1, 2, 2)
    plt.step(t, stance[:, 0].astype(int), where="post", label="left")
    plt.step(t, 1.2 + stance[:, 1].astype(int), where="post", label="right")
    plt.xlabel("Time since clip start (s)")
    plt.yticks([0, 1, 1.2, 2.2], ["L flight", "L stance", "R flight", "R stance"])
    plt.title("Heuristic foot stance")
    plt.tight_layout()
    figures = args.figures_dir
    figures.mkdir(parents=True, exist_ok=True)
    path = figures / f"{args.sequence}_human_gt.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(path)

robot_path = args.output_dir / "gt_g1" / f"{args.sequence}.npz"
if robot_path.exists():
    with np.load(robot_path, allow_pickle=False) as robot:
        q = robot["root_pos_m"]
        ok = robot["success"]
        plt.figure(figsize=(6, 5))
        plt.plot(root[:, 0], root[:, 1], label="human GT")
        plt.plot(q[ok, 0], q[ok, 1], label="G1 retargeted GT")
        plt.xlabel("World X (m)")
        plt.ylabel("World Y (m)")
        plt.axis("equal")
        plt.legend()
        plt.tight_layout()
        path = figures / f"{args.sequence}_g1_gt.png"
        plt.savefig(path, dpi=150)
        plt.close()
        print(path)
