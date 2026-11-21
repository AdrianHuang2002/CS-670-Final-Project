#!/usr/bin/env python3
"""Run EMDB inventory, SMPL human reference, and optional GMR G1 reference."""
import argparse
import csv
import json
import importlib.util
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gt_baseline.emdb import discover, load
from gt_baseline.pipeline import gmr_stage, human_stage, selected_clips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emdb-root", type=Path, default=PROJECT.parent / "EMDB")
    parser.add_argument("--gmr-root", type=Path, default=PROJECT.parent / "GMR")
    parser.add_argument("--smpl-model-dir", type=Path, default=PROJECT / "assets" / "body_models" / "smpl")
    parser.add_argument("--sequence")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--stage", choices=("inventory", "human", "gmr", "all"), default="inventory")
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--max-seconds", type=float, default=10)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs")
    parser.add_argument("--metrics-dir", type=Path, default=PROJECT / "results/metrics")
    parser.add_argument("--figures-dir", type=Path, default=PROJECT / "results/figures")
    parser.add_argument("--source-up", choices=("y", "z"), default="y")
    parser.add_argument("--contact-height", type=float, default=0.08)
    parser.add_argument("--contact-speed", type=float, default=0.30)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.stage == "inventory":
        inventory = discover(args.emdb_root)
        if args.sequence:
            inventory = {args.sequence: inventory[args.sequence]}
        rows = []
        for key, path in inventory.items():
            clip = load(path, args.fps)
            rows.append(dict(sequence_id=key, path=str(path.resolve()), n_frames=len(clip.frame_indices),
                             fps=clip.fps, fps_source=clip.fps_source,
                             valid_frames=int(clip.valid.sum()), gender=clip.data["gender"],
                             emdb1=clip.data["emdb1"], emdb2=clip.data["emdb2"]))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / "emdb_inventory.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} sequences to {path}")
        return
    clips = selected_clips(args.emdb_root, args.sequence, args.manifest, args.fps, args.max_seconds)
    if args.stage == "all" and sys.executable.find("/envs/gmr/") >= 0:
        raise RuntimeError("Run --stage all with the cs670_eval Python; it launches the gmr Python for retargeting")
    for clip in clips:
        human_path = args.output_dir / "gt_human" / f"{clip.sequence_id}.npz"
        if args.stage in ("human", "all"):
            human_path = human_stage(clip, args.output_dir, args.smpl_model_dir,
                                     args.overwrite, args.source_up,
                                     args.contact_height, args.contact_speed,
                                     args.metrics_dir)
            print(f"Human: {human_path}")
            if importlib.util.find_spec("matplotlib") is not None:
                subprocess.run([sys.executable, str(PROJECT / "scripts/plot_gt_results.py"),
                                "--sequence", clip.sequence_id, "--output-dir", str(args.output_dir),
                                "--figures-dir", str(args.figures_dir)],
                               check=True)
        if args.stage == "gmr":
            if not human_path.exists():
                raise FileNotFoundError(f"Human reference missing: {human_path}. Run --stage human first.")
            if sys.executable.find("/envs/gmr/") < 0:
                raise RuntimeError("Run the GMR stage with the gmr Conda environment Python")
            path = gmr_stage(clip, human_path, args.output_dir, args.gmr_root,
                             args.overwrite, args.metrics_dir)
            print(f"G1: {path}")
    if args.stage == "all":
        gmr_python = PROJECT.parent / "miniconda3/envs/gmr/bin/python"
        if not gmr_python.exists():
            raise FileNotFoundError(f"GMR environment Python missing: {gmr_python}")
        command = [str(gmr_python), str(PROJECT / "scripts/run_gmr_gt.py"),
                   "--emdb-root", str(args.emdb_root), "--gmr-root", str(args.gmr_root),
                   "--output-dir", str(args.output_dir), "--fps", str(args.fps),
                   "--max-seconds", str(args.max_seconds),
                   "--metrics-dir", str(args.metrics_dir),
                   "--figures-dir", str(args.figures_dir)]
        if args.sequence:
            command += ["--sequence", args.sequence]
        else:
            command += ["--manifest", str(args.manifest)]
        if args.overwrite:
            command.append("--overwrite")
        subprocess.run(command, check=True)
        if importlib.util.find_spec("matplotlib") is not None:
            for clip in clips:
                subprocess.run([sys.executable, str(PROJECT / "scripts/plot_gt_results.py"),
                                "--sequence", clip.sequence_id, "--output-dir", str(args.output_dir),
                                "--figures-dir", str(args.figures_dir)], check=True)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}")
