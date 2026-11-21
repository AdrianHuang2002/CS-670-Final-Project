#!/usr/bin/env python3
"""Inspect EMDB sequence shape, validity, and video FPS."""
import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from gt_baseline.emdb import discover, load

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--emdb-root", type=Path, default=PROJECT.parent / "EMDB")
parser.add_argument("--sequence", default="P0_09")
parser.add_argument("--fps", type=float, default=30)
args = parser.parse_args()
path = discover(args.emdb_root)[args.sequence]
clip = load(path, args.fps)
print(f"{args.sequence}: {path}")
print(f"frames={len(clip.frame_indices)} valid={clip.valid.sum()} fps={clip.fps:g} ({clip.fps_source})")
for key, value in clip.data.items():
    if isinstance(value, dict):
        print(key, {name: getattr(item, "shape", type(item).__name__) for name, item in value.items()})
    else:
        print(key, getattr(value, "shape", value))
