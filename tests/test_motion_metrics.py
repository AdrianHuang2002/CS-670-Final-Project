import numpy as np
import pytest

from motion_eval import metrics as M
from motion_eval.common import FPS


def test_derivatives_of_a_parabola():
    frames = np.arange(30)
    x = (frames / FPS) ** 2
    valid = np.ones(30, bool)
    assert np.allclose(M.derivative(x, frames, valid), 2 * frames / FPS)
    second = M.derivative(x, frames, valid, 2)
    assert np.allclose(second[2:-2], 2) and np.isnan(second[[0, 1, -2, -1]]).all()


def test_derivatives_never_cross_a_gap():
    frames = np.arange(20)
    valid = np.ones(20, bool)
    valid[10] = False
    x = np.where(frames < 10, 0.0, 100.0)  # A jump hidden by the missing frame.
    assert np.nanmax(np.abs(M.derivative(x, frames, valid))) == 0
    assert np.isnan(M.derivative(x, frames, valid)[10])


def test_mpjpe_ignores_the_root_position():
    joints = np.random.default_rng(0).normal(size=(5, 22, 3))
    valid = np.ones(5, bool)
    assert M.mpjpe(joints + [3, -2, 1], joints, valid) == pytest.approx(0)
    shifted = joints.copy()
    shifted[:, 1:] += [0, 0, 0.1]
    assert M.mpjpe(shifted, joints, valid) == pytest.approx(0.1 * 21 / 22)


def test_root_error_ignores_the_starting_point():
    frames, valid = np.arange(10), np.ones(10, bool)
    root = np.random.default_rng(0).normal(size=(10, 3))
    assert M.root_errors(root + 5, root, frames, valid, 0) == pytest.approx((0, 0))
    drift = root + np.array([0.01, 0, 0]) * frames[:, None]
    position, velocity = M.root_errors(drift, root, frames, valid, 0)
    assert position == pytest.approx(0.01 * np.sqrt(np.mean(frames ** 2)))
    assert velocity == pytest.approx(0.01 * FPS)


def test_foot_sliding_uses_only_contact_pairs():
    feet = np.zeros((4, 2, 3))
    feet[:, 0, 0] = [0, 0.1, 0.2, 5.0]
    feet[:, 0, 2] = [0, 9, 0, 9]  # Vertical motion is not sliding.
    contacts = np.array([[1, 0], [1, 0], [1, 0], [0, 0]], bool)
    frames, valid = np.arange(4), np.ones(4, bool)
    assert M.foot_sliding(feet, contacts, frames, valid) == pytest.approx(0.1 * FPS)
    assert np.isnan(M.foot_sliding(feet, np.zeros((4, 2), bool), frames, valid))


def test_joint_error_wraps_around():
    a, b = np.full((3, 2), np.pi - 0.01), np.full((3, 2), -np.pi + 0.01)
    assert M.joint_error(a, b, np.ones(3, bool)) == pytest.approx(0.02)


def test_smoothness_of_a_constant_speed_rotation_is_zero():
    angles = np.angle(np.exp(1j * np.arange(40) * 0.3))[:, None]  # Jumps from pi to -pi.
    assert M.joint_smoothness(angles, np.arange(40), np.ones(40, bool)) == pytest.approx((0, 0), abs=1e-6)


def test_limit_violations():
    angles = np.array([[0.0, 1.5], [0.0, 0.5]])
    limits = np.array([[-1.0, 1.0], [-1.0, 1.0]])
    assert M.limit_violations(angles, limits, np.ones(2, bool)) == 0.25
