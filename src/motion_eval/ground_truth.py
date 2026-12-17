"""EMDB ground truth: human motion, foot contacts and the RGB clip for both methods."""
import pickle
import subprocess

import numpy as np

from .body_model import forward_kinematics
from .common import COMMON_JOINTS, EMDB_DIR, FEET, FPS, REFERENCE, human_path, save_npz, sequences, video_path
from .metrics import derivative, norm, runs
from .rotations import points_to_z_up, quaternions_to_z_up

CONTACT_HEIGHT = 0.08  # metres above the estimated ground
CONTACT_SPEED = 0.30  # metres per second


def emdb_folder(sequence):
    participant, number = sequence.split("_")
    matches = sorted((EMDB_DIR / participant).glob(f"{number}_*"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one folder for {sequence} in {EMDB_DIR / participant}, found {len(matches)}")
    return matches[0]


def foot_contacts(feet, frames, valid):
    """A foot is in contact when it is slow and close to the local ground height.

    The ground follows the slowest feet, so it can rise and fall with the terrain.
    This is a rule, not a measured contact.
    """
    speed = norm(derivative_for_contacts(feet, frames, valid))
    height = feet[:, :, 2]
    contact = np.zeros(height.shape, bool)
    radius = FPS // 2
    for run in runs(frames, valid):
        slow = speed[run] <= CONTACT_SPEED
        lowest = np.where(slow, height[run], np.inf).min(axis=1)
        local = np.array([lowest[max(0, i - radius): i + radius + 1].min() for i in range(len(run))])
        anchors = np.isfinite(lowest) & (lowest <= local + CONTACT_HEIGHT)
        if anchors.any():
            ground = np.interp(np.arange(len(run)), np.flatnonzero(anchors), lowest[anchors])
            contact[run] = slow & (np.abs(height[run] - ground[:, None]) <= CONTACT_HEIGHT)
    return contact


def derivative_for_contacts(feet, frames, valid):
    """Foot velocity; unlike the metrics, it also covers runs of only two frames."""
    velocity = derivative(feet, frames, valid)
    for run in runs(frames, valid):
        if len(run) == 2:
            velocity[run] = (feet[run[1]] - feet[run[0]]) * FPS
    return velocity


def human(sequence):
    start, stop = sequences()[sequence]
    folder = emdb_folder(sequence)
    with (folder / f"{folder.parent.name}_{folder.name}_data.pkl").open("rb") as file:
        data = pickle.load(file)  # EMDB is a trusted dataset; never unpickle other files.
    smpl, frames = data["smpl"], np.arange(start, stop)
    if stop > data["n_frames"] or not np.asarray(data["good_frames_mask"])[frames].all():
        raise ValueError(f"{sequence}: the selected window has frames without valid ground truth")
    positions, quaternions, root = forward_kinematics(
        "smpl", smpl["poses_root"][frames], smpl["poses_body"][frames], smpl["trans"][frames],
        np.broadcast_to(smpl["betas"], (len(frames), 10)), gender=data["gender"],
    )
    joints = points_to_z_up(positions)
    valid = np.ones(len(frames), bool)
    save_npz(
        human_path(REFERENCE, sequence), frames=frames, valid=valid,
        joints=joints[:, :len(COMMON_JOINTS)], quaternions=quaternions_to_z_up(quaternions)[:, :len(COMMON_JOINTS)],
        root=points_to_z_up(np.asarray(root, float)), contacts=foot_contacts(joints[:, FEET], frames, valid),
    )


def video(sequence):
    """Encode the selected EMDB frames. The models see only this clip, never the ground truth."""
    start, stop = sequences()[sequence]
    images, output = emdb_folder(sequence) / "images", video_path(sequence)
    missing = [i for i in range(start, stop) if not (images / f"{i:05d}.jpg").is_file()]
    if missing:
        raise FileNotFoundError(f"{sequence}: {len(missing)} images missing, first is {missing[0]:05d}.jpg")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.mp4")
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "warning", "-y", "-framerate", str(FPS), "-start_number", str(start),
        "-i", str(images / "%05d.jpg"), "-frames:v", str(stop - start), "-an", "-c:v", "libx264", "-preset", "fast",
        "-crf", "18", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-threads", "4", "-movflags", "+faststart",
        str(temporary),
    ], check=True)
    count = int(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(temporary),
    ], text=True).strip().strip(","))
    if count != stop - start:
        raise ValueError(f"{sequence}: encoded {count} frames, expected {stop - start}")
    temporary.replace(output)
