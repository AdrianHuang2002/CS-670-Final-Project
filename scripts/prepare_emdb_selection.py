#!/usr/bin/env python3
"""Copy the selected EMDB motion annotations and crop P1/12 to walking only."""

from __future__ import annotations

import argparse
import csv
import pickle
import shutil
from pathlib import Path

import numpy as np


SELECTIONS = (
    ("straight_walking", "P0", "09", "Long, straight-line walk", "Basic locomotion baseline"),
    ("straight_walking", "P1", "13", "Very long walk", "Accumulated root drift"),
    ("straight_walking", "P2", "20", "Long walk", "Cross-subject comparison"),
    ("straight_walking", "P4", "35", "Walking along hallway", "Indoor conditions"),
    ("straight_walking", "P7", "55", "Long walk", "Additional subject variability"),
    ("straight_walking", "P8", "65", "Straight-line walk", "Additional walking baseline"),
    ("turning_curved", "P1", "12", "Walking in circle", "Turning with changing pose"),
    ("turning_curved", "P4", "37", "Jogging in circle", "Faster rotational locomotion"),
    ("turning_curved", "P5", "39", "Walking and jogging in circle", "Speed transitions"),
    ("turning_curved", "P6", "47", "Slalom with occlusions", "Vision robustness"),
    ("turning_curved", "P9", "75", "Slalom around tree", "Curved walking"),
    ("turning_curved", "P9", "79", "Walking in rectangle", "Discrete direction changes"),
    ("dynamic_contact", "P0", "00", "Leg raises and jumping", "Flight/contact transitions"),
    ("dynamic_contact", "P2", "17", "Arm/leg movement and jumping", "Fast limb motion"),
    ("dynamic_contact", "P3", "28", "Walking lunges", "Deep knee flexion"),
    ("dynamic_contact", "P6", "46", "Jumping jacks, lunges, squats", "Multiple contact configurations"),
    ("dynamic_contact", "P7", "54", "Crouching, jumping, one-leg balance", "Single-leg support"),
    ("dynamic_contact", "P8", "67", "Sprinting back and forth", "Fast motion and reversals"),
)

# Python slices are end-exclusive. These correspond to source frames 13--214.
P1_12_WALKING_SLICE = slice(13, 215)


def sequence_dir(emdb_root: Path, participant: str, sequence: str) -> Path:
    matches = list((emdb_root / participant).glob(f"{sequence}_*"))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one directory for {participant}/{sequence}, found {matches}"
        )
    return matches[0]


def crop_per_frame(value, frame_slice: slice, original_frames: int):
    """Recursively crop arrays whose first dimension indexes source frames."""
    if isinstance(value, dict):
        return {
            key: crop_per_frame(item, frame_slice, original_frames)
            for key, item in value.items()
        }
    if isinstance(value, np.ndarray) and value.ndim and value.shape[0] == original_frames:
        return value[frame_slice].copy()
    return value


def write_p1_12_crop(source: Path, destination: Path) -> int:
    with source.open("rb") as handle:
        data = pickle.load(handle)

    original_frames = int(data["n_frames"])
    cropped = crop_per_frame(data, P1_12_WALKING_SLICE, original_frames)
    cropped["name"] = f'{data["name"]}_walking_circle_frames_0013_0214'
    cropped["n_frames"] = P1_12_WALKING_SLICE.stop - P1_12_WALKING_SLICE.start

    # invalid_idxs stores frame numbers rather than a per-frame mask.
    invalid = np.asarray(data["bboxes"]["invalid_idxs"])
    keep = (invalid >= P1_12_WALKING_SLICE.start) & (invalid < P1_12_WALKING_SLICE.stop)
    cropped["bboxes"]["invalid_idxs"] = invalid[keep] - P1_12_WALKING_SLICE.start

    with destination.open("wb") as handle:
        pickle.dump(cropped, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return cropped["n_frames"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emdb-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    manifest_rows = []

    for category, participant, sequence, activity, rationale in SELECTIONS:
        source_dir = sequence_dir(args.emdb_root, participant, sequence)
        source = next(source_dir.glob("*_data.pkl"))
        category_dir = args.output / category
        category_dir.mkdir(parents=True, exist_ok=True)

        if (participant, sequence) == ("P1", "12"):
            destination = category_dir / "P1_12_walking_circle_frames_0013_0214_data.pkl"
            n_frames = write_p1_12_crop(source, destination)
            source_frames = "13:215 (end-exclusive)"
        else:
            destination = category_dir / source.name
            shutil.copy2(source, destination)
            with destination.open("rb") as handle:
                n_frames = int(pickle.load(handle)["n_frames"])
            source_frames = "all"

        manifest_rows.append(
            {
                "category": category,
                "sequence": f"{participant}/{sequence}",
                "activity": activity,
                "rationale": rationale,
                "source": str(source),
                "source_frames": source_frames,
                "output": str(destination.relative_to(args.output)),
                "n_frames": n_frames,
                "bytes": destination.stat().st_size,
            }
        )

    manifest_path = args.output / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_rows[0].keys())
        writer.writeheader()
        writer.writerows(manifest_rows)


if __name__ == "__main__":
    main()
