"""SMPL and SMPL-X forward kinematics with the official models."""
import pickle
import sys
import types
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .common import COMMON_JOINTS, COMMON_PARENTS, GVHMR_DIR, SMPL_DIR, SMPL_JOINTS, WHAM_DIR

_SMPL_FILES = {
    "male": "basicmodel_m_lbs_10_207_0_v1.1.0.pkl",
    "female": "basicmodel_f_lbs_10_207_0_v1.1.0.pkl",
    "neutral": "basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl",
}


class _Chumpy:
    """Stand-in for chumpy arrays, so the SMPL files load without installing chumpy."""

    def __setstate__(self, state):
        self.__dict__.update(state)

    def __array__(self, dtype=None):
        return np.asarray(self.x, dtype=dtype)


def _read_smpl(path):
    """Load a licensed SMPL pickle. Only use files from the official website."""
    names = ("chumpy", "chumpy.ch")
    previous = {name: sys.modules.get(name) for name in names}
    package, module = (types.ModuleType(name) for name in names)
    module.Ch, package.ch = _Chumpy, module
    sys.modules.update({"chumpy": package, "chumpy.ch": module})
    try:
        with Path(path).open("rb") as file:
            data = pickle.load(file, encoding="latin1")
    finally:
        for name, value in previous.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    return {key: np.asarray(value.x) if isinstance(value, _Chumpy) else value for key, value in data.items()}


def smpl_file(gender):
    matches = sorted(SMPL_DIR.glob(f"**/{_SMPL_FILES[gender]}"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {_SMPL_FILES[gender]} under {SMPL_DIR}, found {len(matches)}")
    return matches[0]


def load_model(kind, path=None, gender="neutral"):
    """Return the model, its joint names and its parent indices."""
    import smplx

    if kind == "smpl":
        from smplx.utils import Struct

        path = path or smpl_file(gender)
        model = smplx.SMPL(str(path), data_struct=Struct(**_read_smpl(path)), gender=gender, num_betas=10, batch_size=1)
        names = SMPL_JOINTS
    else:
        from smplx.joint_names import JOINT_NAMES

        path = path or GVHMR_DIR / "inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz"
        model = smplx.SMPLX(str(path), gender=gender, num_betas=10, num_pca_comps=12, flat_hand_mean=False, batch_size=1)
        names = tuple(JOINT_NAMES[:55])
    parents = model.parents.detach().cpu().numpy().astype(int)[: len(names)]
    if tuple(names[:22]) != COMMON_JOINTS or tuple(parents[:22]) != COMMON_PARENTS:
        raise ValueError(f"Unexpected {kind} joint order")
    return model.eval(), names, parents


def global_quaternions(axis_angles, parents):
    """Chain local joint rotations (frames, joints, 3) into world rotations (w, x, y, z)."""
    frames, joints, _ = axis_angles.shape
    local = Rotation.from_rotvec(np.asarray(axis_angles, float).reshape(-1, 3)).as_matrix().reshape(frames, joints, 3, 3)
    world = np.empty_like(local)
    for joint, parent in enumerate(parents):
        if parent >= joint:
            raise ValueError("Parents must come before their children")
        world[:, joint] = local[:, joint] if parent < 0 else world[:, parent] @ local[:, joint]
    return Rotation.from_matrix(world.reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]].reshape(frames, joints, 4)


def forward_kinematics(kind, root, pose, translation, betas, gender="neutral", wham_centering=False, batch=32):
    """Joint positions, world quaternions and root translation in the model's Y-up frame.

    WHAM reports its translation for the hip midpoint of its own joint regressor.
    ``wham_centering`` reproduces that convention and returns the matching SMPL translation.
    """
    import torch

    path = WHAM_DIR / "dataset/body_models/smpl/SMPL_NEUTRAL.pkl" if wham_centering else None
    model, names, parents = load_model(kind, path, gender)
    frames, joints = len(root), len(names)
    positions = np.empty((frames, joints, 3), np.float32)
    quaternions = np.empty((frames, joints, 4), np.float32)
    offsets = np.zeros((frames, 3), np.float32)
    if wham_centering:
        regressor = torch.tensor(np.load(WHAM_DIR / "dataset/body_models/J_regressor_wham.npy"), dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, frames, batch):
            part = slice(start, min(frames, start + batch))
            size = part.stop - part.start
            values = {
                name: torch.tensor(np.array(array[part]), dtype=torch.float32)
                for name, array in dict(global_orient=root, body_pose=pose, transl=translation, betas=betas).items()
            }
            if kind == "smplx":
                # GVHMR predicts the body only. Zero keeps hands, face and eyes at their defaults.
                for name, width in (("left_hand_pose", 12), ("right_hand_pose", 12), ("jaw_pose", 3),
                                    ("leye_pose", 3), ("reye_pose", 3), ("expression", 10)):
                    values[name] = torch.zeros(size, width)
            result = model(**values, return_full_pose=True)
            xyz = result.joints[:, :joints].cpu().numpy()
            if wham_centering:
                hips = torch.einsum("jv,bvk->bjk", regressor, result.vertices)[:, [11, 12]].mean(1)
                offsets[part] = (hips - values["transl"]).cpu().numpy()
                xyz = xyz - offsets[part, None]
            positions[part] = xyz
            quaternions[part] = global_quaternions(result.full_pose.cpu().numpy().reshape(size, joints, 3), parents)
    return positions, quaternions, np.asarray(translation) - offsets
