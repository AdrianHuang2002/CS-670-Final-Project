import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from motion_eval import common, evaluate  # noqa: E402


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Send all outputs to a temporary folder and use two short sequences."""
    listing = tmp_path / "sequences.txt"
    listing.write_text("P0_00 0 60\nP1_11 5 65\n")
    windows = common.sequences(listing)
    monkeypatch.setattr(common, "OUTPUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(evaluate, "OUTPUT_DIR", tmp_path / "outputs")
    from motion_eval import __main__, inference

    for module in (__main__, inference):
        monkeypatch.setattr(module, "sequences", lambda: windows)
    return tmp_path


def motion(count=60, start=0, seed=0):
    """A smooth synthetic human and robot motion, both walking forward."""
    rng = np.random.default_rng(seed)
    time = np.arange(count) / common.FPS
    root = np.stack([time, 0.2 * np.sin(time), 0.9 + 0.01 * np.cos(5 * time)], axis=1)
    offsets = rng.normal(size=(22, 3)) * 0.3
    offsets[0] = 0
    wobble = 0.02 * np.sin(4 * time)[:, None, None] * rng.normal(size=(22, 3)) * (np.arange(22) > 0)[:, None]
    joints = root[:, None] + offsets + wobble
    # Rotate +90 degrees about X, so the pelvis +Z axis is horizontal.
    quaternions = np.tile([np.sqrt(0.5), np.sqrt(0.5), 0, 0], (count, 22, 1))
    frames, valid = np.arange(start, start + count), np.ones(count, bool)
    human = dict(frames=frames, valid=valid, joints=joints, quaternions=quaternions, root=root)
    robot = dict(frames=frames, valid=valid, root=0.9 * root, feet=joints[:, [10, 11]],
                 joint_angles=np.sin(time[:, None] + np.arange(29)), joint_limits=np.tile([-2.0, 2.0], (29, 1)))
    return human, robot
