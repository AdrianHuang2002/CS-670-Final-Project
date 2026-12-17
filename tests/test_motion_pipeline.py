import csv
import json

import numpy as np
import pytest
from conftest import motion
from scipy.spatial.transform import Rotation

from motion_eval import common, evaluate, inference
from motion_eval.__main__ import main
from motion_eval.rotations import from_wxyz, to_wxyz


def save(method, sequence, human, robot):
    common.save_npz(common.human_path(method, sequence), **human)
    common.save_npz(common.robot_path(method, sequence), **robot)


def in_other_world(human, robot, yaw=1.0, shift=(4.0, -3.0, 2.0)):
    """The same motion seen from a turned and moved world."""
    turn = Rotation.from_euler("z", yaw)
    move = lambda x: turn.apply(x.reshape(-1, 3)).reshape(x.shape) + shift  # noqa: E731
    quaternions = to_wxyz(turn * from_wxyz(human["quaternions"]), human["quaternions"].shape)
    return (dict(human, joints=move(human["joints"]), root=move(human["root"]), quaternions=quaternions),
            dict(robot, root=move(robot["root"]), feet=move(robot["feet"])))


def test_world_choice_does_not_change_the_errors():
    human, robot = motion()
    truth, valid = dict(human, contacts=np.ones((60, 2), bool)), human["valid"]
    values = evaluate.evaluate_motion(*in_other_world(human, robot), truth, robot, valid, valid)
    for key in evaluate.ERRORS:
        assert values[key] == pytest.approx(0, abs=1e-9), key
    assert values["human_foot_sliding"] > 0


def test_evaluation_and_summary(workspace):
    for sequence, start in (("P0_00", 0), ("P1_11", 5)):
        human, robot = motion(start=start)
        save("b0", sequence, dict(human, contacts=np.ones((60, 2), bool)), robot)
        save("gvhmr", sequence, *in_other_world(human, robot))
        worse = human["joints"].copy()
        worse[:, 5, 0] += 0.1
        valid = human["valid"].copy()
        if sequence == "P1_11":
            valid[20:] = False  # Too few frames, so the sequence is reported but not averaged.
        save("wham", sequence, dict(human, joints=worse, valid=valid), dict(robot, valid=valid))
    assert main(["evaluate"]) == 0 and main(["summary"]) == 0
    report = json.loads(common.metrics_path("P1_11").read_text())
    assert not report["included"] and report["shared_frames"] == 20
    with (workspace / "outputs/summary.csv").open() as file:
        mpjpe = next(csv.DictReader(file))
    assert float(mpjpe["wham_mean"]) == pytest.approx(100 / 22)
    assert (mpjpe["lower_gvhmr"], mpjpe["lower_wham"], mpjpe["b0_mean"]) == ("1", "0", "")
    with (workspace / "outputs/per_sequence.csv").open() as file:
        assert len(list(csv.DictReader(file))) == 6


def test_one_bad_sequence_does_not_stop_the_others(workspace, capsys):
    human, robot = motion(start=5)
    for method in ("b0", "gvhmr", "wham"):
        save(method, "P1_11", dict(human, contacts=np.ones((60, 2), bool)), robot)
    assert main(["evaluate"]) == 1
    assert common.metrics_path("P1_11").is_file()
    assert "FAILED evaluate : P0_00" in capsys.readouterr().err


def test_finished_work_is_skipped(workspace, capsys):
    common.native_path("gvhmr", "P0_00").mkdir(parents=True)
    assert main(["infer", "--method", "gvhmr", "--sequence", "P0_00"]) == 0
    assert "already done" in capsys.readouterr().out


FAKE_GVHMR = """
import argparse, pathlib, torch
p = argparse.ArgumentParser(); p.add_argument('--video'); p.add_argument('--output_root'); a = p.parse_args()
folder = pathlib.Path(a.output_root) / pathlib.Path(a.video).stem
assert (folder / '0_input_video.mp4').resolve() == pathlib.Path(a.video).resolve()
n = FRAMES
torch.save(dict(smpl_params_global=dict(global_orient=torch.zeros(n, 3), body_pose=torch.zeros(n, 63),
           transl=torch.zeros(n, 3), betas=torch.zeros(n, 10))), folder / 'hmr4d_results.pt')
"""


@pytest.mark.parametrize("frames, code", [(60, 0), (59, 1)])
def test_inference_is_kept_only_if_complete(workspace, monkeypatch, frames, code):
    pytest.importorskip("torch")
    demo = workspace / "GVHMR/tools/demo/demo.py"
    demo.parent.mkdir(parents=True)
    demo.write_text(FAKE_GVHMR.replace("FRAMES", str(frames)))
    monkeypatch.setattr(inference, "GVHMR_DIR", workspace / "GVHMR")
    common.video_path("P0_00").parent.mkdir(parents=True)
    common.video_path("P0_00").write_bytes(b"video")
    assert main(["infer", "--method", "gvhmr", "--sequence", "P0_00"]) == code
    assert (common.native_path("gvhmr", "P0_00") / "hmr4d_results.pt").is_file() == (code == 0)


@pytest.mark.parametrize("still, log", [(True, ""), (False, "Only estimate in local coordinates !")])
def test_wham_without_camera_motion_is_rejected(workspace, still, log):
    joblib = pytest.importorskip("joblib")
    camera = np.tile([0.0, 0, 0, 1, 0, 0, 0], (60, 1))
    if not still:
        camera[:, 0] = np.arange(60)
    joblib.dump({0: {}}, workspace / "wham_output.pkl")
    joblib.dump(camera, workspace / "slam_results.pth")
    with pytest.raises(ValueError, match="DPVO"):
        inference.check_native("wham", "P0_00", workspace, log)
