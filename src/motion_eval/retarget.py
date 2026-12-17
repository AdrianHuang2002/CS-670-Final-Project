"""Retarget human motion to the Unitree G1 with GMR. All methods use the same settings."""
import sys

import numpy as np

from .common import COMMON_JOINTS, FEET, GMR_DIR, human_path, load_npz, robot_path, save_npz

# Joints read by GMR's smplx_to_g1.json.
GMR_JOINTS = ("pelvis", "spine3", "left_hip", "right_hip", "left_knee", "right_knee", "left_foot", "right_foot",
              "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")
ROOT_TOLERANCE = 0.10  # metres between the solved and the requested root


def retarget(method, sequence):
    if str(GMR_DIR) not in sys.path:
        sys.path.insert(0, str(GMR_DIR))
    import mujoco
    from general_motion_retargeting import GeneralMotionRetargeting

    human = load_npz(human_path(method, sequence))
    positions = np.flatnonzero(human["valid"])
    joints, quaternions, root = (human[key][positions] for key in ("joints", "quaternions", "root"))
    # GMR follows the SMPL translation, which differs from the pelvis joint by a small offset.
    joints = joints + (root - joints[:, 0])[:, None]
    indices = [COMMON_JOINTS.index(name) for name in GMR_JOINTS]

    def target(i):
        return {name: (joints[i, j].copy(), quaternions[i, j].copy()) for name, j in zip(GMR_JOINTS, indices)}

    solver = GeneralMotionRetargeting("smplx", "unitree_g1", verbose=False)
    # One ground height per clip. GMR subtracts it after scaling the root by 0.9, which leaves a
    # vertical offset that depends on the world origin. No metric uses absolute height.
    solver.set_ground_offset(float(np.percentile(joints[:, FEET, 2], 5)))
    model = solver.model
    data = mujoco.MjData(model)
    # Start at the first pelvis target: EMDB origins can be many metres away from the robot's default.
    solver.update_targets(target(0))
    state = solver.configuration.data.qpos.copy()
    state[:3], state[3:7] = solver.scaled_human_data["pelvis"]
    solver.configuration.update(state)

    joint_ids = range(1, model.njnt)
    addresses = [model.jnt_qposadr[j] for j in joint_ids]
    feet_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in ("left_toe_link", "right_toe_link")]
    count = len(human["valid"])
    qpos = np.full((count, model.nq), np.nan)
    feet = np.full((count, 2, 3), np.nan)
    valid = np.zeros(count, bool)
    for i, frame in enumerate(positions):
        try:
            solution = solver.retarget(target(i))
        except (ValueError, RuntimeError, FloatingPointError) as error:
            print(f"{method} {sequence} frame {human['frames'][frame]}: {error}", flush=True)
            continue
        if not np.isfinite(solution).all():
            continue
        data.qpos[:] = solution
        mujoco.mj_forward(model, data)
        qpos[frame], feet[frame] = solution, data.xpos[feet_ids]
        valid[frame] = np.linalg.norm(solution[:3] - solver.scaled_human_data["pelvis"][0]) <= ROOT_TOLERANCE
    if not valid.any():
        raise RuntimeError(f"GMR solved no frame of {method} {sequence}")
    save_npz(
        robot_path(method, sequence), frames=human["frames"], valid=valid, qpos=qpos, root=qpos[:, :3],
        root_quaternion=qpos[:, 3:7], joint_angles=qpos[:, addresses], feet=feet,
        joint_names=np.array([mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joint_ids]),
        joint_limits=model.jnt_range[1:],
    )
    print(f"{method} {sequence}: retargeted {valid.sum()}/{count} frames", flush=True)
