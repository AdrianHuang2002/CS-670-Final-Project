"""Trusted local EMDB annotations and contiguous window selection."""
from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Clip:
    sequence_id: str
    path: Path
    data: dict
    frame_indices: np.ndarray
    valid: np.ndarray
    fps: float
    fps_source: str


def discover(root: Path) -> dict[str, Path]:
    found = {}
    for path in sorted(root.glob("P*/*/*_data.pkl")):
        match = re.match(r"^(P\d+_\d+)_", path.name)
        if match:
            key = match.group(1)
            if key in found:
                raise ValueError(f"Duplicate EMDB sequence {key}: {found[key]}, {path}")
            found[key] = path
    return found


def video_fps(annotation_path: Path) -> float | None:
    video = annotation_path.with_name(annotation_path.name.replace("_data.pkl", "_video.mp4"))
    if not video.exists():
        return None
    try:
        import cv2
        capture = cv2.VideoCapture(str(video))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        capture.release()
        return fps if np.isfinite(fps) and fps > 0 else None
    except ImportError:
        return None


def load(path: Path, fps: float | None, start: int = 0, stop: int | None = None) -> Clip:
    if not path.is_file():
        raise FileNotFoundError(path)
    # EMDB is a trusted local dataset; never unpickle untrusted input.
    with path.open("rb") as handle:
        data = pickle.load(handle)
    smpl = data["smpl"]
    n = int(data["n_frames"])
    for key, width in (("poses_root", 3), ("poses_body", 69), ("trans", 3)):
        if np.asarray(smpl[key]).shape != (n, width):
            raise ValueError(f"{path}: smpl.{key} must have shape ({n},{width})")
    if np.asarray(smpl["betas"]).shape != (10,):
        raise ValueError(f"{path}: smpl.betas must have shape (10,)")
    mask = np.asarray(data["good_frames_mask"], dtype=bool).copy()
    if mask.shape != (n,):
        raise ValueError(f"{path}: good_frames_mask shape mismatch")
    for key in ("poses_root", "poses_body", "trans"):
        mask &= np.isfinite(smpl[key]).all(axis=1)
    measured = video_fps(path)
    if measured is not None and fps is not None and abs(measured - fps) > 0.1:
        raise ValueError(f"{path}: requested {fps:g} FPS, video reports {measured:g} FPS")
    rate = measured if fps is None else fps
    if rate is None or not np.isfinite(rate) or rate <= 0:
        raise ValueError(f"{path}: no verified FPS; pass --fps explicitly")
    if start < 0 or (stop is not None and (stop > n or stop <= start)):
        raise ValueError(f"{path}: invalid frame range [{start},{stop})")
    indices = np.arange(start, n if stop is None else stop)
    sequence_id = "_".join(path.name.split("_")[:2])
    return Clip(sequence_id, path, data, indices, mask[indices], float(rate),
                "video" if measured is not None else "user")


def contiguous_runs(indices: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
    indices = np.asarray(indices)
    mask = np.asarray(mask, dtype=bool)
    if indices.shape != mask.shape:
        raise ValueError("indices and mask have different lengths")
    good = indices[mask]
    if not len(good):
        return []
    return list(np.split(good, np.flatnonzero(np.diff(good) != 1) + 1))


def select_window(clip: Clip, max_seconds: float, min_seconds: float = 8.0) -> np.ndarray:
    if max_seconds <= 0:
        raise ValueError("max_seconds must be positive")
    runs = contiguous_runs(clip.frame_indices, clip.valid)
    if not runs:
        raise ValueError(f"{clip.sequence_id}: no valid frames")
    longest = max(runs, key=len)
    cap = max(1, int(round(max_seconds * clip.fps)))
    if max_seconds >= min_seconds and len(longest) < int(round(min_seconds * clip.fps)):
        raise ValueError(f"{clip.sequence_id}: no contiguous valid {min_seconds:g}-second window")
    return longest[:cap]
