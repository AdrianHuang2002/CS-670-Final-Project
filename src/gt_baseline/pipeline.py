"""Reproducible EMDB ground-truth stages and CSV outputs."""
from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .emdb import Clip, discover, load, select_window
from .metrics import (compute_foot_sliding, compute_joint_jerk, contact_stats,
                      derivative, norm_rms, root_stats, stance_from_feet)
from .smpl_motion import SMPL_NAMES, frame_for_gmr, model_file, reconstruct, to_gmr_frame

PROJECT = Path(__file__).resolve().parents[2]


def selected_clips(emdb_root: Path, sequence: str | None, manifest: Path | None,
                   fps: float | None, max_seconds: float) -> list[Clip]:
    paths = discover(emdb_root)
    if sequence and manifest:
        raise ValueError("Use either --sequence or --manifest")
    if manifest:
        entries = read_manifest(manifest)
    elif sequence:
        entries = [sequence]
    else:
        raise ValueError("Pass --sequence or --manifest")
    clips = []
    for entry in entries:
        key = entry if isinstance(entry, str) else entry["id"]
        if key not in paths:
            raise ValueError(f"Unknown sequence {key}; discoverable IDs: {', '.join(sorted(paths))}")
        start = 0 if isinstance(entry, str) else int(entry.get("start", 0))
        stop = None if isinstance(entry, str) else entry.get("stop")
        clip = load(paths[key], fps, start, stop)
        chosen = select_window(clip, max_seconds,
                               min_seconds=0 if not isinstance(entry, str) and stop is not None else 8)
        # Preserve the source frame index in every downstream artifact.
        clip.frame_indices = chosen
        clip.valid = np.ones(len(chosen), dtype=bool)
        clips.append(clip)
    return clips


def read_manifest(path: Path):
    """Read YAML; use a strict subset parser in the lean GMR environment."""
    try:
        import yaml
        document = yaml.safe_load(path.read_text())
        return document["sequences"]
    except ImportError:
        entries = []
        for raw in path.read_text().splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or line == "sequences:":
                continue
            if line.startswith("- "):
                value = line[2:].strip()
                entries.append({"id": value[4:].strip()} if value.startswith("id: ") else value)
            elif ":" in line and entries and isinstance(entries[-1], dict):
                key, value = line.split(":", 1)
                if key.strip() not in ("start", "stop"):
                    raise ValueError(f"Unsupported manifest key without PyYAML: {key}")
                entries[-1][key.strip()] = int(value.strip())
            else:
                raise ValueError(f"Unsupported YAML syntax without PyYAML: {raw}")
        if not entries:
            raise ValueError(f"No sequences in {path}")
        return entries


def _write_csv(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = []
        if path.exists():
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
        rows = [old for old in rows if old["sequence_id"] != row["sequence_id"]]
        rows.append({key: str(value) for key, value in row.items()})
        fields = list(dict.fromkeys(key for record in rows for key in record))
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)


def _csv_has(path: Path, sequence_id: str) -> bool:
    if not path.exists():
        return False
    with path.open(newline="") as handle:
        return any(row.get("sequence_id") == sequence_id for row in csv.DictReader(handle))


def valid_npz(path: Path, sequence_id: str, source_path: Path, indices, fps: float,
              expected: dict | None = None, required: tuple[str, ...] = ()):
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return (str(data["sequence_id"]) == sequence_id and
                    str(data["source_path"]) == str(source_path.resolve()) and
                    np.array_equal(data["frame_indices"], indices) and
                    abs(float(data["fps"]) - fps) < 1e-6 and
                    all(key in data and str(data[key]) == str(value)
                        for key, value in (expected or {}).items()) and
                    all(key in data and len(data[key]) == len(indices) for key in required))
    except (OSError, ValueError, KeyError):
        return False


def human_stage(clip: Clip, output_dir: Path, model_dir: Path, overwrite=False,
                source_up="y", height_threshold=0.08, speed_threshold=0.30,
                metrics_dir: Path | None = None):
    metrics_dir = metrics_dir or PROJECT / "results/metrics"
    output = output_dir / "gt_human" / f"{clip.sequence_id}.npz"
    model_path = model_file(model_dir, clip.data["gender"])
    contact_method = "slow_foot_local_terrain_v1"
    cache_fields = dict(source_up_axis=source_up, contact_method=contact_method,
                        contact_height_threshold_m=height_threshold,
                        contact_speed_threshold_mps=speed_threshold, smpl_model_file=str(model_path))
    if (valid_npz(output, clip.sequence_id, clip.path, clip.frame_indices, clip.fps,
                  cache_fields, ("joints_m", "stance", "root_pos_m"))
            and _csv_has(metrics_dir / "gt_human_per_clip.csv", clip.sequence_id)
            and not overwrite):
        print(f"skip existing {output}")
        return output
    positions, quats = reconstruct(clip.data["smpl"], clip.data["gender"],
                                    model_dir, clip.frame_indices)
    # World transform also rotates root orientation. Preserve original SMPL values.
    world_pos, world_quat = to_gmr_frame(positions, quats, source_up)
    root = np.asarray(clip.data["smpl"]["trans"][clip.frame_indices], dtype=float)
    if source_up == "y":
        root = Rotation.from_euler("x", 90, degrees=True).apply(root)
    feet = world_pos[:, [SMPL_NAMES.index("left_foot"), SMPL_NAMES.index("right_foot")]]
    median_foot_drop = float(np.median(world_pos[:, 0, 2, None] - feet[:, :, 2]))
    if not 0.3 < median_foot_drop < 1.5:
        raise ValueError(f"{clip.sequence_id}: SMPL foot/pelvis vertical separation "
                         f"{median_foot_drop:.3f} m is implausible; verify --source-up and model assets")
    valid = np.ones(len(clip.frame_indices), bool)
    stance = stance_from_feet(feet, clip.fps, clip.frame_indices, valid,
                              height_threshold, speed_threshold)
    metrics = root_stats(root, clip.fps, clip.frame_indices, valid)
    metrics.update(contact_stats(stance, clip.fps, clip.frame_indices))
    metrics.update(sequence_id=clip.sequence_id, n_frames=len(valid), fps=clip.fps,
                   valid_fraction=float(np.mean(clip.data["good_frames_mask"])),
                   valid_percentage=float(100 * np.mean(clip.data["good_frames_mask"])),
                   joint_accel_rms_mps2=norm_rms(derivative(world_pos, clip.fps, clip.frame_indices, valid, 2)),
                   stance_foot_sliding_mps=compute_foot_sliding(feet, stance, clip.fps, clip.frame_indices, valid))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, sequence_id=clip.sequence_id, source_path=str(clip.path.resolve()),
                        frame_indices=clip.frame_indices, timestamps_s=clip.frame_indices / clip.fps,
                        fps=clip.fps, fps_source=clip.fps_source, joint_names=np.asarray(SMPL_NAMES),
                        root_pos_m=root,
                        joints_m=world_pos, global_quats_wxyz=world_quat,
                        source_joints_m=positions, source_global_quats_wxyz=quats,
                        source_root_rotvec=clip.data["smpl"]["poses_root"][clip.frame_indices],
                        source_root_trans_m=clip.data["smpl"]["trans"][clip.frame_indices],
                        source_up_axis=source_up, world_up_axis="z", stance=stance,
                        validity=valid, contact_height_threshold_m=height_threshold,
                        contact_speed_threshold_mps=speed_threshold,
                        contact_method=contact_method,
                        smpl_model_file=str(model_path),
                        gender=clip.data["gender"], emdb1=clip.data["emdb1"],
                        emdb2=clip.data["emdb2"], camera_intrinsics=clip.data["camera"]["intrinsics"],
                        camera_extrinsics=clip.data["camera"]["extrinsics"][clip.frame_indices])
    _write_csv(metrics_dir / "gt_human_per_clip.csv", metrics)
    return output


def gmr_stage(clip: Clip, human_path: Path, output_dir: Path, gmr_root: Path, overwrite=False,
              metrics_dir: Path | None = None):
    metrics_dir = metrics_dir or PROJECT / "results/metrics"
    import sys
    root = gmr_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import mujoco as mj
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting.params import IK_CONFIG_DICT, ROBOT_XML_DICT

    robot_path = output_dir / "gt_g1" / f"{clip.sequence_id}.npz"
    with np.load(human_path, allow_pickle=False) as human:
        xyz = human["joints_m"]
        human_root = human["root_pos_m"]
        quats = human["global_quats_wxyz"]
        stance = human["stance"]
        indices = human["frame_indices"]
        if not np.array_equal(indices, clip.frame_indices) or abs(float(human["fps"]) - clip.fps) > 1e-6:
            raise ValueError(f"{human_path}: human reference frame selection/FPS differs from requested clip")
    pelvis_offset = human_root - xyz[:, 0]
    target_xyz = xyz + pelvis_offset[:, None, :]
    config_path = Path(IK_CONFIG_DICT["smplx"]["unitree_g1"])
    config = json.loads(config_path.read_text())
    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
    human_hash = hashlib.sha256(human_path.read_bytes()).hexdigest()
    adapter_version = "smpl_named_initialized_root_v2"
    if (valid_npz(robot_path, clip.sequence_id, clip.path, clip.frame_indices, clip.fps,
                  dict(gmr_config_sha256=config_hash, human_npz_sha256=human_hash,
                       adapter_version=adapter_version),
                  ("qpos", "success", "foot_positions_m"))
            and _csv_has(metrics_dir / "gt_robot_per_clip.csv", clip.sequence_id)
            and not overwrite):
        print(f"skip existing {robot_path}")
        return robot_path
    required = {entry[0] for table in ("ik_match_table1", "ik_match_table2")
                for entry in config[table].values()}
    from .smpl_motion import GMR_NAMES
    missing = required - set(GMR_NAMES)
    if missing:
        raise ValueError(f"GMR config requires unmapped SMPL joints: {sorted(missing)}")
    print(f"GMR mapped {len(required)} named SMPL joints; unmapped SMPL joints: {sorted(set(SMPL_NAMES)-required)}")
    retarget = GeneralMotionRetargeting("smplx", "unitree_g1", verbose=False)
    # Frozen B0 convention: this offset is measured before GMR applies its 0.9
    # root scale, then subtracted afterwards. It can shift feet relative to Z=0;
    # see b0_v2_4 ground-reference analysis. Do not change for B0 comparisons.
    foot_z = target_xyz[:, [SMPL_NAMES.index("left_foot"), SMPL_NAMES.index("right_foot")], 2]
    ground_offset = float(np.percentile(foot_z, 5))
    retarget.set_ground_offset(ground_offset)
    model = retarget.model
    data = mj.MjData(model)
    # EMDB world origins can be tens of meters from the MuJoCo default. Seed the
    # floating base from the first pelvis target so IK solves motion, not origin offset.
    retarget.update_targets(frame_for_gmr(target_xyz, quats, 0))
    initial_qpos = retarget.configuration.data.qpos.copy()
    initial_root_pos, initial_root_quat = retarget.scaled_human_data["pelvis"]
    initial_qpos[:3] = initial_root_pos
    initial_qpos[3:7] = initial_root_quat
    retarget.configuration.update(initial_qpos)
    robot_joints = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j) for j in range(1, model.njnt)]
    qadr = np.array([model.jnt_qposadr[j] for j in range(1, model.njnt)])
    ranges = model.jnt_range[1:]
    limited = model.jnt_limited[1:].astype(bool)
    foot_ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
                for name in ("left_toe_link", "right_toe_link")]
    qpos = np.full((len(indices), model.nq), np.nan)
    feet = np.full((len(indices), 2, 3), np.nan)
    root_targets = np.full((len(indices), 3), np.nan)
    root_residuals = np.full(len(indices), np.nan)
    ik_error_primary = np.full(len(indices), np.nan)
    ik_error_secondary = np.full(len(indices), np.nan)
    success = np.zeros(len(indices), bool)
    root_tolerance_m = 0.10
    for i in range(len(indices)):
        try:
            q = retarget.retarget(frame_for_gmr(target_xyz, quats, i))
            if np.shape(q) != (model.nq,) or not np.isfinite(q).all():
                raise ValueError("nonfinite or wrong-size GMR qpos")
            data.qpos[:] = q
            mj.mj_forward(model, data)
            qpos[i] = q
            feet[i] = data.xpos[foot_ids]
            root_targets[i] = retarget.scaled_human_data["pelvis"][0]
            root_residuals[i] = np.linalg.norm(q[:3] - root_targets[i])
            ik_error_primary[i] = retarget.error1()
            ik_error_secondary[i] = retarget.error2()
            success[i] = root_residuals[i] <= root_tolerance_m
            if not success[i]:
                print(f"{clip.sequence_id} frame {indices[i]}: GMR root residual "
                      f"{root_residuals[i]:.3f} m exceeds {root_tolerance_m:.3f} m")
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            print(f"{clip.sequence_id} frame {indices[i]}: GMR failed: {exc}")
    if not success.any():
        raise RuntimeError(f"{clip.sequence_id}: GMR produced no valid frames")
    robot_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(robot_path, sequence_id=clip.sequence_id, source_path=str(clip.path.resolve()),
                        frame_indices=indices, timestamps_s=indices / clip.fps, fps=clip.fps,
                        qpos=qpos, root_pos_m=qpos[:, :3], root_quat_wxyz=qpos[:, 3:7],
                        joint_pos_rad=qpos[:, qadr], joint_names=np.asarray(robot_joints),
                        foot_positions_m=feet, stance=stance, success=success,
                        joint_limits_rad=ranges, joint_limited=limited,
                        gmr_config=str(config_path.resolve()), gmr_config_sha256=config_hash,
                        human_npz_sha256=human_hash,
                        adapter_version=adapter_version,
                        gmr_root_target_m=root_targets, root_target_residual_m=root_residuals,
                        root_residual_tolerance_m=root_tolerance_m,
                        ik_error_primary=ik_error_primary, ik_error_secondary=ik_error_secondary,
                        source_ground_offset_m=ground_offset,
                        smpl_pelvis_anchor_offset_m=pelvis_offset,
                        robot_xml=str(Path(ROBOT_XML_DICT["unitree_g1"]).resolve()),
                        unmapped_smpl_joints=np.asarray(sorted(set(SMPL_NAMES) - required)))
    angles = qpos[:, qadr]
    violations = ((angles < ranges[:, 0] - 1e-5) | (angles > ranges[:, 1] + 1e-5)) & limited
    metrics = root_stats(qpos[:, :3], clip.fps, indices, success)
    metrics.update(sequence_id=clip.sequence_id, fps=clip.fps,
                   retarget_success_fraction=float(success.mean()),
                   retarget_failure_fraction=float(1-success.mean()),
                   retarget_failure_percentage=float(100 * (1-success.mean())),
                   joint_jerk_rms_radps3=compute_joint_jerk(angles, clip.fps, indices, success),
                   stance_foot_sliding_mps=compute_foot_sliding(feet, stance, clip.fps, indices, success),
                   joint_limit_violations=int(violations[success].sum()),
                   joint_limit_violation_fraction=float(violations[success].sum() / (success.sum() * limited.sum())),
                   joint_limit_violation_percentage=float(100 * violations[success].sum() / (success.sum() * limited.sum())))
    _write_csv(metrics_dir / "gt_robot_per_clip.csv", metrics)
    return robot_path
