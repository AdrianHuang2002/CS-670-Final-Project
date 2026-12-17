"""Paths, settings, joint names and small file helpers shared by all stages."""
import json
import os
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
WORKSPACE = PROJECT.parent


def _path(variable, default):
    return Path(os.environ.get(variable, default)).resolve()


# Every location can be changed with an environment variable of the same name.
EMDB_DIR = _path("EMDB_DIR", WORKSPACE / "EMDB")
GMR_DIR = _path("GMR_DIR", WORKSPACE / "GMR")
GVHMR_DIR = _path("GVHMR_DIR", PROJECT / "GVHMR")
WHAM_DIR = _path("WHAM_DIR", PROJECT / "WHAM")
SMPL_DIR = _path("SMPL_DIR", PROJECT / "assets/body_models/smpl")
OUTPUT_DIR = _path("OUTPUT_DIR", PROJECT / "outputs")
SEQUENCE_FILE = _path("SEQUENCE_FILE", PROJECT / "configs/sequences.txt")

FPS = 30
# A sequence enters the averages if this share of its frames is valid for both methods.
MINIMUM_COVERAGE = 0.9

# B0 is the reference: the same retargeting, driven by EMDB ground truth.
REFERENCE = "b0"
METHODS = ("gvhmr", "wham")

SMPL_JOINTS = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hand", "right_hand",
)
# SMPL and SMPL-X share the first 22 joints, so only these are compared.
COMMON_JOINTS = SMPL_JOINTS[:22]
COMMON_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
FEET = (COMMON_JOINTS.index("left_foot"), COMMON_JOINTS.index("right_foot"))


def sequences(path=SEQUENCE_FILE):
    """Read {sequence: (first frame, stop frame)} in file order."""
    windows = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].split()
        if not line:
            continue
        name, start, stop = line[0], int(line[1]), int(line[2])
        if name in windows or not 0 <= start < stop:
            raise ValueError(f"Invalid or repeated sequence: {name} {start} {stop}")
        windows[name] = (start, stop)
    return windows


def human_path(method, sequence):
    return OUTPUT_DIR / method / "human" / f"{sequence}.npz"


def robot_path(method, sequence):
    return OUTPUT_DIR / method / "robot" / f"{sequence}.npz"


def native_path(method, sequence):
    """Unmodified output folder of the official GVHMR or WHAM demo."""
    return OUTPUT_DIR / method / "native" / sequence


def video_path(sequence):
    return OUTPUT_DIR / "video" / f"{sequence}.mp4"


def metrics_path(sequence):
    return OUTPUT_DIR / "metrics" / f"{sequence}.json"


def load_npz(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} is missing; run the earlier stage first")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def save_npz(path, **arrays):
    """Write to a temporary file first, so an interrupted run leaves no partial result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
