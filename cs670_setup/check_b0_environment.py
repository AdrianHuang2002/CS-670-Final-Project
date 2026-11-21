#!/usr/bin/env python3
"""Read-only check against the environments used by frozen B0 v1."""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import subprocess
import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
GMR_REVISION = "fc171c87e6cdf4a9dd2ecb98279d3c400d881eee"
VERSIONS = {
    "eval": {
        "python": "3.10.22",
        "torch": "2.3.1+cpu",
        "numpy": "1.26.4",
        "scipy": "1.14.1",
        "smplx": "0.1.28",
        "opencv-python-headless": "4.10.0.84",
        "Pillow": "12.3.0",
        "PyYAML": "6.0.3",
    },
    "gmr": {
        "python": "3.10.21",
        "torch": "2.13.0",
        "numpy": "2.2.6",
        "scipy": "1.15.3",
        "smplx": "0.1.28",
        "opencv-python": "5.0.0.93",
        "mujoco": "3.12.0",
        "Pillow": "12.3.0",
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=VERSIONS, required=True)
    args = parser.parse_args()
    failures = []

    def check(label: str, actual: str, expected: str) -> None:
        matched = actual == expected
        print(f"{'PASS' if matched else 'FAIL'} {label}: {actual}"
              + ("" if matched else f" (expected {expected})"))
        if not matched:
            failures.append(label)

    print(f"B0 frozen v1 setup check: {args.env}")
    for package, expected in VERSIONS[args.env].items():
        if package == "python":
            actual = ".".join(map(str, sys.version_info[:3]))
        else:
            try:
                actual = metadata.version(package)
            except metadata.PackageNotFoundError:
                actual = "missing"
        check(package, actual, expected)

    protocol = PROJECT / "configs/b0_protocol_frozen.yaml"
    protocol_id = protocol.read_text().splitlines()[0] if protocol.is_file() else "missing"
    check("protocol", protocol_id, "protocol_id: b0_gt_gmr_g1_frozen_v1")
    for label, path in (
        ("EMDB source", PROJECT.parent / "EMDB/P0/09_outdoor_walk/P0_09_outdoor_walk_data.pkl"),
        ("GMR IK config", PROJECT.parent / "GMR/general_motion_retargeting/ik_configs/smplx_to_g1.json"),
        ("G1 XML", PROJECT.parent / "GMR/assets/unitree_g1/g1_mocap_29dof.xml"),
    ):
        check(label, "present" if path.is_file() else "missing", "present")
    model_dir = PROJECT / "assets/body_models/smpl/SMPL_python_v.1.1.0/smpl/models"
    for gender in ("m", "f", "neutral"):
        path = model_dir / f"basicmodel_{gender}_lbs_10_207_0_v1.1.0.pkl"
        check(f"licensed SMPL {gender}", "present" if path.is_file() else "missing", "present")

    try:
        revision = subprocess.check_output(
            ["git", "-C", str(PROJECT.parent / "GMR"), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unavailable"
    check("GMR revision", revision, GMR_REVISION)

    if args.env == "eval":
        ffmpeg = Path(sys.executable).parent / "ffmpeg"
        check("FFmpeg binary", "present" if ffmpeg.is_file() else "missing", "present")

    print(f"{'PASS' if not failures else 'FAIL'}: {len(failures)} setup mismatches")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
