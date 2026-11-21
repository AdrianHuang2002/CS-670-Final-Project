#!/usr/bin/env python3
"""Check final B0 figure inventory and plotted-value provenance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from plot_b0_final_consolidated import (DEFAULT_OUTPUT, FROZEN, PROJECT,
                                         csv_rows, dataset, read_manifest, sha)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def same_number(actual, expected, label):
    check(np.isclose(float(actual), float(expected), rtol=1e-6, atol=1e-7),
          f"{label}: plotted {actual}, validated {expected}")


def check_pair(stem):
    for suffix, header in ((".png", b"\x89PNG\r\n\x1a\n"), (".pdf", b"%PDF-")):
        path = stem.with_suffix(suffix)
        check(path.is_file() and path.stat().st_size > 1000, f"missing/empty {path}")
        with path.open("rb") as stream:
            check(stream.read(len(header)) == header, f"invalid {path}")


def main():
    out = DEFAULT_OUTPUT
    audit = json.loads((out / "plot_audit.json").read_text())
    check(sha(FROZEN) == audit["protocol_sha256"], "frozen protocol hash changed")
    for relative, expected in audit["frozen_file_sha256"].items():
        check(sha(PROJECT / relative) == expected, f"frozen file changed: {relative}")
    for relative, expected in audit["input_sha256"].items():
        check(sha(PROJECT / relative) == expected, f"plot input changed: {relative}")

    expected_values = set()
    for group, count in (("original", 18), ("holdout", 5)):
        spec = dataset(group)
        entries = read_manifest(spec["manifest"])
        ids = [entry if isinstance(entry, str) else entry["id"] for entry in entries]
        check(len(ids) == count and len(set(ids)) == count, f"{group} manifest size")
        expected_names = {f"{sid}_{kind}_gt" for sid in ids for kind in ("human", "g1")}
        for suffix in ("png", "pdf"):
            actual = {path.stem for path in (out / group).glob(f"*.{suffix}")}
            check(actual == expected_names,
                  f"{group} {suffix} names: missing={expected_names-actual}, extra={actual-expected_names}")
        metrics = {name: csv_rows(spec["metrics_dir"] / filename) for name, filename in (
            ("human", "human_per_clip.csv"), ("robot", "robot_per_clip.csv"),
            ("root", "root_comparison_per_clip.csv"), ("contact", "contact_per_clip.csv"))}
        for sid in ids:
            check_pair(out / group / f"{sid}_human_gt")
            check_pair(out / group / f"{sid}_g1_gt")
            key = f"{group}/{sid}"
            expected_values.add(key)
            figure = audit["figure_values"][key]
            human, robot, root, contact = (metrics[k][sid] for k in
                                            ("human", "robot", "root", "contact"))
            check(figure["frames"] == int(human["frames"]) == int(robot["frames"]),
                  f"{key} frame count")
            same_number(figure["fps"], human["fps"], f"{key} FPS")
            hv, rv = figure["human"]["values"], figure["robot"]["values"]
            for col in ("root_path_m", "joint_accel_rms_mps2"):
                same_number(hv[col], human[col], f"{key} human {col}")
            for field, col in (("sliding_mps", "human_sliding_mps"),
                               ("flight_fraction", "flight_fraction")):
                same_number(hv[field], contact[col], f"{key} human {field}")
            for col in ("root_rmse_raw_m", "root_rmse_scale_corrected_m",
                        "root_velocity_rmse_scale_corrected_mps", "root_path_ratio"):
                same_number(rv[col], root[col], f"{key} robot {col}")
            for col in ("joint_accel_rms_radps2", "joint_jerk_rms_radps3",
                        "com_vertical_range_m", "foot_penetration_max_m"):
                same_number(rv[col], robot[col], f"{key} robot {col}")
            same_number(rv["sliding_mps"], contact["robot_sliding_mps"],
                        f"{key} robot sliding")
    check(set(audit["figure_values"]) == expected_values, "audit sequence coverage")
    names = set(audit["aggregate_plot_names"])
    check(len(names) == 7, "aggregate count")
    for suffix in ("png", "pdf"):
        actual = {path.stem for path in (out / "aggregate").glob(f"*.{suffix}")}
        check(actual == names, f"aggregate {suffix} inventory")
    for name in names:
        check_pair(out / "aggregate" / name)
    check((audit["original_count"], audit["holdout_count"], audit["sequence_count"])
          == (18, 5, 23), "audit count")
    print("PASS: 36 original, 10 holdout, 7 aggregate PNG/PDF pairs; "
          "all audited numbers and input/protocol hashes match")


if __name__ == "__main__":
    main()
