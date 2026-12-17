"""Run the official GVHMR and WHAM demos, then convert their output to one format."""
import os
import shutil
import subprocess
import sys

import numpy as np

from .common import COMMON_JOINTS, GVHMR_DIR, WHAM_DIR, human_path, native_path, save_npz, sequences, video_path
from .body_model import forward_kinematics
from .rotations import points_to_z_up, quaternions_to_z_up


def infer(method, sequence):
    """Needs a GPU. Both models use their released weights and default settings."""
    video, final = video_path(sequence), native_path(method, sequence)
    if not video.is_file():
        raise FileNotFoundError(f"{video} is missing; run the video stage first")
    work = final.with_name(sequence + ".running")
    if work.exists():  # Left over from an interrupted run of this function.
        shutil.rmtree(work)
    result = work / sequence
    result.mkdir(parents=True)
    if method == "gvhmr":
        # GVHMR re-encodes its input unless this file exists. The link keeps the original frames.
        (result / "0_input_video.mp4").symlink_to(video)
        command = ["tools/demo/demo.py", "--video", str(video), "--output_root", str(work)]
        folder = GVHMR_DIR
    else:
        command = ["demo.py", "--video", str(video), "--output_pth", str(work), "--save_pkl"]
        folder = WHAM_DIR
    log = work / "log.txt"
    print(f"Running {method} on {sequence}; log: {log}", flush=True)
    with log.open("w") as file:
        code = subprocess.run([sys.executable, "-u", *command], cwd=folder, stdin=subprocess.DEVNULL,
                              stdout=file, stderr=subprocess.STDOUT, env=os.environ).returncode
    if code:
        raise RuntimeError(f"{method} failed with exit code {code}; see {log}")
    check_native(method, sequence, result, log.read_text(errors="replace"))
    shutil.move(str(log), result / "log.txt")
    if final.exists():
        shutil.rmtree(final)
    result.replace(final)
    work.rmdir()


def check_native(method, sequence, result, log):
    start, stop = sequences()[sequence]
    if method == "gvhmr":
        root, *_ = read_gvhmr(result)
        if len(root) != stop - start:
            raise ValueError(f"GVHMR returned {len(root)} frames, expected {stop - start}")
        return
    import joblib

    if not joblib.load(result / "wham_output.pkl"):
        raise ValueError("WHAM found no person")
    camera = np.asarray(joblib.load(result / "slam_results.pth"))
    standing_still = np.zeros_like(camera)
    standing_still[:, 3] = 1
    # WHAM continues without camera motion if DPVO is missing. Those results are not comparable.
    if "Only estimate in local coordinates" in log or np.allclose(camera, standing_still):
        raise ValueError("WHAM ran without DPVO camera motion; check the DPVO installation")


def read_gvhmr(folder):
    import torch

    prediction = torch.load(folder / "hmr4d_results.pt", map_location="cpu")["smpl_params_global"]
    root, pose, translation, betas = (
        prediction[key].detach().cpu().numpy() for key in ("global_orient", "body_pose", "transl", "betas"))
    return root, pose, translation, betas, np.arange(len(root))


def read_wham(folder):
    import joblib

    people = joblib.load(folder / "wham_output.pkl")
    person = people[select_person(people, joblib.load(folder / "tracking_results.pth"))]
    pose = np.asarray(person["pose_world"])
    return pose[:, :3], pose[:, 3:], np.asarray(person["trans_world"]), np.asarray(person["betas"]), np.asarray(person["frame_ids"])


def select_person(people, tracking):
    """Pick the track with the largest total box area, then the longest. Uses no ground truth."""
    def score(key):
        area = float(np.square(np.asarray(tracking[key]["bbox"])[:, 2] * 200).sum())
        return -area, -len(people[key]["frame_ids"]), str(key)

    candidates = [key for key in people if len(people[key]["frame_ids"])]
    if not candidates:
        raise ValueError("WHAM returned no tracked person")
    return min(candidates, key=score)


def on_all_frames(values, positions, count):
    """Place predicted frames on the full clip; frames without a prediction stay NaN."""
    result = np.full((count, *values.shape[1:]), np.nan, np.float32)
    result[positions] = values
    return result


def adapt(method, sequence):
    """Convert native parameters to Z-up world joints. Nothing is smoothed, scaled or aligned."""
    start, stop = sequences()[sequence]
    count = stop - start
    reader, kind, width = (read_gvhmr, "smplx", 63) if method == "gvhmr" else (read_wham, "smpl", 69)
    root, pose, translation, betas, positions = reader(native_path(method, sequence))
    for values, size in ((root, 3), (pose, width), (translation, 3), (betas, 10)):
        if values.shape != (len(positions), size):
            raise ValueError(f"{method} returned shape {values.shape}, expected {(len(positions), size)}")
    if np.any(np.diff(positions) <= 0) or positions[0] < 0 or positions[-1] >= count:
        raise ValueError(f"{method} returned frame numbers outside the clip or out of order")
    finite = np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in (root, pose, translation, betas)])
    if not finite.any():
        raise ValueError(f"{method} returned no finite frame")
    joints, quaternions, translation = forward_kinematics(
        kind, root[finite], pose[finite], translation[finite], betas[finite], wham_centering=method == "wham")
    positions, common = positions[finite], len(COMMON_JOINTS)
    valid = np.zeros(count, bool)
    valid[positions] = True
    save_npz(
        human_path(method, sequence), frames=np.arange(start, stop), valid=valid,
        joints=on_all_frames(points_to_z_up(joints)[:, :common], positions, count),
        quaternions=on_all_frames(quaternions_to_z_up(quaternions)[:, :common], positions, count),
        root=on_all_frames(points_to_z_up(translation), positions, count),
    )
    print(f"{method} {sequence}: {valid.sum()}/{count} frames", flush=True)
