import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motion_eval import common, rotations
from motion_eval.body_model import global_quaternions
from motion_eval.ground_truth import foot_contacts
from motion_eval.inference import on_all_frames, select_person


def test_default_sequences():
    windows = common.sequences()
    assert len(windows) == 18 and windows["P1_12"] == (13, 215)
    assert sum(stop - start for start, stop in windows.values()) == 5302


@pytest.mark.parametrize("text", ["P0_00 5 5", "P0_00 0 9\nP0_00 0 9"])
def test_invalid_sequences_are_rejected(tmp_path, text):
    (tmp_path / "list.txt").write_text(text)
    with pytest.raises(ValueError):
        common.sequences(tmp_path / "list.txt")


def test_up_axis_conversion():
    assert np.allclose(rotations.points_to_z_up([[1, 2, 3]]), [[1, -3, 2]])
    identity = np.array([[1.0, 0, 0, 0]])
    assert np.allclose(rotations.from_wxyz(rotations.quaternions_to_z_up(identity)).apply([0, 1, 0]), [[0, 0, 1]])


def test_heading():
    quarter_turn = rotations.to_wxyz(Rotation.from_euler("z", [90], degrees=True), (1, 4))[0]
    assert rotations.heading(quarter_turn, (1, 0, 0)) == pytest.approx(np.pi / 2)
    with pytest.raises(ValueError):
        rotations.heading(quarter_turn, (0, 0, 1))


def test_rotations_follow_the_joint_chain():
    local = np.zeros((1, 3, 3))
    local[0, :, 2] = [0.1, 0.2, 0.3]
    world = global_quaternions(local, (-1, 0, 1))
    assert np.allclose(rotations.from_wxyz(world).as_rotvec()[:, 2], [0.1, 0.3, 0.6])


def test_contacts_need_a_slow_foot_near_the_ground():
    feet = np.zeros((60, 2, 3))
    feet[:, 0, 2] = 1.0  # The left foot stands on a step, the right foot is on the ground.
    feet[30:, 1, 0] = np.arange(30) * 0.1  # The right foot then moves at 3 m/s.
    contacts = foot_contacts(feet, np.arange(60), np.ones(60, bool))
    assert contacts[:25, 1].all() and not contacts[32:, 1].any()
    assert not contacts[:10, 0].any() and contacts[50:, 0].all()


def test_largest_person_is_selected():
    people = {1: dict(frame_ids=range(9)), 2: dict(frame_ids=range(5)), 3: dict(frame_ids=[])}
    boxes = lambda size, count: dict(bbox=np.tile([0, 0, size], (count, 1)))  # noqa: E731
    assert select_person(people, {1: boxes(1, 9), 2: boxes(2, 5), 3: boxes(9, 9)}) == 2


def test_missing_frames_stay_missing():
    result = on_all_frames(np.ones((2, 3)), np.array([0, 2]), 4)
    assert np.isfinite(result[[0, 2]]).all() and np.isnan(result[[1, 3]]).all()
