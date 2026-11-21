import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gt_baseline.metrics import (compute_foot_sliding, compute_joint_jerk, derivative,
                                 root_stats, stance_from_feet, trajectory_length,
                                 compute_mpjpe, compute_root_trajectory_error,
                                 compute_g1_joint_error)
from gt_baseline.emdb import contiguous_runs
from gt_baseline.smpl_motion import GMR_NAMES, SMPL_NAMES, frame_for_gmr, model_file, to_gmr_frame
from gt_baseline.pipeline import valid_npz


def test_constant_speed_and_acceleration():
    t = np.arange(31) / 30
    root = np.stack((2*t, np.zeros_like(t), np.zeros_like(t)), axis=-1)
    stats = root_stats(root, 30)
    assert stats["root_trajectory_m"] == pytest.approx(2)
    assert stats["root_speed_mean_mps"] == pytest.approx(2)
    assert stats["root_accel_rms_mps2"] == pytest.approx(0, abs=1e-12)
    quadratic = np.stack((t*t, np.zeros_like(t), np.zeros_like(t)), axis=-1)
    assert np.linalg.norm(derivative(quadratic, 30, order=2), axis=-1).mean() == pytest.approx(2)


def test_gap_never_bridged():
    root = np.array([[0., 0, 0], [1, 0, 0], [100, 0, 0], [101, 0, 0]])
    valid = np.array([True, True, False, True])
    assert trajectory_length(root, valid=valid) == pytest.approx(1)
    speed = derivative(root, 1, valid=valid)
    assert np.isnan(speed[2:]).all()
    assert [len(x) for x in contiguous_runs(np.arange(4), valid)] == [2, 1]


def test_contact_stationary_and_flight():
    feet = np.zeros((10, 2, 3))
    feet[5:, :, 2] = 1
    idx = np.arange(10)
    stance = stance_from_feet(feet, 30, idx, np.ones(10, bool))
    assert stance[:4].all()
    assert not stance[6:].any()
    assert compute_foot_sliding(feet, stance, 30) == pytest.approx(0)


def test_jerk_and_alignment_policy():
    t = np.arange(41) / 20
    q = (t**3 / 6)[:, None]
    assert compute_joint_jerk(q, 20) == pytest.approx(1, rel=1e-10)
    gt = np.zeros((2, 2, 3))
    pred = gt + [3, 0, 0]
    assert compute_mpjpe(pred, gt) == pytest.approx(0)
    assert compute_root_trajectory_error(np.array([[3, 0, 0], [4, 0, 0]]),
                                         np.array([[0, 0, 0], [0, 0, 0]])) == pytest.approx(0.5)
    assert compute_g1_joint_error(np.array([[np.pi - 0.1]]),
                                  np.array([[-np.pi + 0.1]])) == pytest.approx(0.2)


def test_smpl_named_adapter_and_y_up_conversion():
    pos = np.zeros((1, 24, 3))
    pos[0, SMPL_NAMES.index("left_foot")] = [0, -1, 0]
    quat = np.zeros((1, 24, 4))
    quat[..., 0] = 1
    world_pos, world_quat = to_gmr_frame(pos, quat, "y")
    assert world_pos[0, SMPL_NAMES.index("left_foot"), 2] == pytest.approx(-1)
    np.testing.assert_allclose(world_quat[0, 0], [np.sqrt(.5), np.sqrt(.5), 0, 0], atol=1e-12)
    mapped = frame_for_gmr(world_pos, world_quat, 0)
    assert set(mapped) == set(GMR_NAMES)
    np.testing.assert_allclose(mapped["left_foot"][0], [0, 0, -1], atol=1e-12)


def test_restart_cache_rejects_changed_metadata(tmp_path):
    source = tmp_path / "source.pkl"
    output = tmp_path / "human.npz"
    indices = np.arange(3)
    np.savez(output, sequence_id="P0_09", source_path=str(source.resolve()),
             frame_indices=indices, fps=30., source_up_axis="y",
             contact_height_threshold_m=0.08, joints_m=np.zeros((3, 24, 3)))
    assert valid_npz(output, "P0_09", source, indices, 30,
                     {"source_up_axis": "y", "contact_height_threshold_m": 0.08},
                     ("joints_m",))
    assert not valid_npz(output, "P0_09", source, indices, 30,
                         {"contact_height_threshold_m": 0.10})
    assert not valid_npz(output, "P0_09", source, indices + 1, 30)


def test_legacy_official_smpl_filename_resolution(tmp_path):
    legacy = tmp_path / "package" / "models" / "basicmodel_m_lbs_10_207_0_v1.1.0.pkl"
    legacy.parent.mkdir(parents=True)
    legacy.touch()
    assert model_file(tmp_path, "male") == legacy.resolve()
