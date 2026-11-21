#!/usr/bin/env python3
"""Inventory EMDB annotation files; does not require a GPU or SMPL model weights.

Only unpickle EMDB data downloaded from the official trusted source.
"""
import argparse
import csv
from pathlib import Path
import pickle
import re

SELECTED = {
    "walking": ["P0_09", "P1_13", "P2_20", "P4_35", "P7_55", "P8_65"],
    "turning": ["P1_12", "P4_37", "P5_39", "P6_47", "P9_75", "P9_79"],
    "dynamic": ["P0_00", "P2_17", "P3_28", "P6_46", "P7_54", "P8_67"],
}
CATEGORY = {seq: group for group, seqs in SELECTED.items() for seq in seqs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="Extracted EMDB root (searched recursively)")
    parser.add_argument("--out", type=Path, default=Path("data/manifests/emdb_inventory.csv"))
    parser.add_argument("--selected-only", action="store_true",
                        help="Only write the 18 candidate sequences")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error(f"EMDB folder does not exist: {args.root}")

    rows = []
    seen = set()
    paths = sorted(args.root.rglob("*_data.pkl"))
    for path in paths:
        match = re.match(r"(P\d+_\d{2})(?:_|$)", path.stem)
        if not match:
            continue
        seq = match.group(1)
        if args.selected_only and seq not in CATEGORY:
            continue
        # The annotation file should be from EMDB's official download.
        with path.open("rb") as stream:
            data = pickle.load(stream)
        smpl = data.get("smpl", {})
        frame_count = int(data.get("n_frames", 0))
        mask = data.get("good_frames_mask")
        n_valid = int(mask.sum()) if mask is not None else None
        img_dir = path.parent / "images"
        rows.append({
            "sequence": seq,
            "category": CATEGORY.get(seq, "other"),
            "participant": seq.split("_")[0],
            "n_frames": frame_count,
            "valid_frames": n_valid,
            "valid_fraction": round(n_valid / frame_count, 4) if n_valid is not None and frame_count else "",
            "emdb1": bool(data.get("emdb1", False)),
            "emdb2": bool(data.get("emdb2", False)),
            "gender": data.get("gender", ""),
            "smpl_root_shape": str(getattr(smpl.get("poses_root"), "shape", None)),
            "smpl_body_shape": str(getattr(smpl.get("poses_body"), "shape", None)),
            "images_dir_exists": img_dir.is_dir(),
            "pkl_path": str(path.resolve()),
        })
        seen.add(seq)

    if not rows:
        raise SystemExit("No EMDB *_data.pkl files found. Check --root and extraction.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Found {len(rows)} annotation files; manifest: {args.out}")
    for seq in sorted(CATEGORY):
        row = next((r for r in rows if r["sequence"] == seq), None)
        if row is None:
            print(f"  MISSING  {seq} ({CATEGORY[seq]})")
        else:
            print(f"  FOUND    {seq} ({CATEGORY[seq]}): {row['n_frames']} frames, "
                  f"valid={row['valid_fraction']}, emdb2={row['emdb2']}")


if __name__ == "__main__":
    main()
