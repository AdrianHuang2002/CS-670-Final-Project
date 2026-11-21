"""Official SMPL FK and a named-joint adapter for GMR."""
from __future__ import annotations

import pickle
import sys
import types
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


SMPL_NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hand", "right_hand",
)
GMR_NAMES = ("pelvis", "spine3", "left_hip", "right_hip", "left_knee",
             "right_knee", "left_foot", "right_foot", "left_shoulder",
             "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")


class _LegacyCh:
    """Minimal reader for array values stored as chumpy.Ch in SMPL v1.1."""

    def __setstate__(self, state):
        self.__dict__.update(state)

    def __array__(self, dtype=None):
        return np.asarray(self.x, dtype=dtype)


def _plain_arrays(value):
    if isinstance(value, _LegacyCh):
        return np.asarray(value.x)
    if isinstance(value, dict):
        return {key: _plain_arrays(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain_arrays(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_plain_arrays(item) for item in value)
    return value


def _load_model_data(path: Path):
    """Load a trusted licensed SMPL pickle, including the legacy v1.1 format."""
    try:
        with path.open("rb") as handle:
            return pickle.load(handle, encoding="latin1")
    except ModuleNotFoundError as exc:
        if exc.name != "chumpy":
            raise
    chumpy = types.ModuleType("chumpy")
    chumpy_ch = types.ModuleType("chumpy.ch")
    chumpy_ch.Ch = _LegacyCh
    chumpy.ch = chumpy_ch
    previous = {name: sys.modules.get(name) for name in ("chumpy", "chumpy.ch")}
    sys.modules["chumpy"] = chumpy
    sys.modules["chumpy.ch"] = chumpy_ch
    try:
        with path.open("rb") as handle:
            return _plain_arrays(pickle.load(handle, encoding="latin1"))
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def model_file(model_dir: Path, gender: str) -> Path:
    if gender.lower() not in ("male", "female", "neutral"):
        raise ValueError(f"Unsupported SMPL gender {gender!r}")
    model_dir = Path(model_dir)
    if model_dir.is_file():
        return model_dir.resolve()
    legacy_names = {
        "male": "basicmodel_m_lbs_10_207_0_v1.1.0.pkl",
        "female": "basicmodel_f_lbs_10_207_0_v1.1.0.pkl",
        "neutral": "basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl",
    }
    candidates = [model_dir / f"SMPL_{gender.upper()}.pkl"]
    candidates.extend(model_dir.glob(f"**/{legacy_names[gender.lower()]}"))
    matches = [path.resolve() for path in candidates if path.is_file()]
    if not matches:
        path = model_dir / f"SMPL_{gender.upper()}.pkl"
        smplx = model_dir / f"SMPLX_{gender.upper()}.pkl"
        hint = f" Found {smplx.name}, which is a different body model." if smplx.is_file() else ""
        raise FileNotFoundError(
            f"Licensed SMPL model missing: {path}. Obtain it through the official SMPL license "
            f"and pass --smpl-model-dir; SMPL-X model files cannot replace it.{hint}"
        )
    if len(matches) > 1:
        raise ValueError(f"Multiple {gender} SMPL models found under {model_dir}: {matches}")
    return matches[0]


def reconstruct(smpl_data: dict, gender: str, model_dir: Path, frame_indices,
                batch_size: int = 64):
    """Return official SMPL joints and FK orientations in the source frame."""
    import smplx
    import torch
    from smplx.utils import Struct

    path = model_file(model_dir, gender)
    model = smplx.SMPL(str(path), data_struct=Struct(**_load_model_data(path)),
                       gender=gender.lower(), batch_size=batch_size, num_betas=10)
    parents = np.asarray(model.parents.detach().cpu(), dtype=int)[:24]
    poses = np.concatenate((smpl_data["poses_root"], smpl_data["poses_body"]), axis=1)
    if poses.shape[1] != 72:
        raise ValueError("EMDB must contain 24 SMPL axis-angle poses")
    frames = np.asarray(frame_indices, dtype=int)
    positions = np.empty((len(frames), 24, 3), dtype=np.float32)
    global_quats = np.empty((len(frames), 24, 4), dtype=np.float32)
    betas = torch.as_tensor(smpl_data["betas"], dtype=torch.float32)
    with torch.no_grad():
        for offset in range(0, len(frames), batch_size):
            ids = frames[offset:offset + batch_size]
            pose = poses[ids].reshape(-1, 24, 3)
            out = model(global_orient=torch.as_tensor(pose[:, 0], dtype=torch.float32),
                        body_pose=torch.as_tensor(pose[:, 1:].reshape(-1, 69), dtype=torch.float32),
                        transl=torch.as_tensor(smpl_data["trans"][ids], dtype=torch.float32),
                        betas=betas[None].expand(len(ids), -1))
            positions[offset:offset + len(ids)] = out.joints[:, :24].detach().cpu().numpy()
            local = Rotation.from_rotvec(pose.reshape(-1, 3)).as_quat().reshape(len(ids), 24, 4)
            world = np.empty_like(local)
            for j in range(24):
                world[:, j] = local[:, j] if parents[j] < 0 else (
                    Rotation.from_quat(world[:, parents[j]]) * Rotation.from_quat(local[:, j])
                ).as_quat()
            global_quats[offset:offset + len(ids)] = world[:, :, [3, 0, 1, 2]]
    return positions, global_quats


def to_gmr_frame(positions, quats_wxyz, source_up="y"):
    """Convert right-handed SMPL Y-up coordinates to GMR Z-up coordinates."""
    if source_up not in ("y", "z"):
        raise ValueError("source_up must be y or z")
    if source_up == "z":
        return np.asarray(positions), np.asarray(quats_wxyz)
    # +90 degrees about X: (x,y,z) -> (x,-z,y).
    basis = Rotation.from_euler("x", 90, degrees=True)
    xyz = basis.apply(np.asarray(positions).reshape(-1, 3)).reshape(np.shape(positions))
    q = np.asarray(quats_wxyz)
    rot = basis * Rotation.from_quat(q.reshape(-1, 4)[:, [1, 2, 3, 0]])
    world = rot.as_quat()[:, [3, 0, 1, 2]].reshape(q.shape)
    return xyz, world


def frame_for_gmr(positions, quats_wxyz, index: int):
    name_to_index = {name: i for i, name in enumerate(SMPL_NAMES)}
    return {name: (positions[index, name_to_index[name]].copy(),
                   quats_wxyz[index, name_to_index[name]].copy()) for name in GMR_NAMES}
