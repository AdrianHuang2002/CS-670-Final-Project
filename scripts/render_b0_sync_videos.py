#!/usr/bin/env python3
"""Render frozen B0 EMDB/SMPL/G1 motions as synchronized three-panel videos."""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import subprocess
import sys
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import smplx
import torch
from PIL import Image
from smplx.utils import Struct

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from gt_baseline.emdb import discover
from gt_baseline.pipeline import read_manifest
from gt_baseline.smpl_motion import _load_model_data

OUT = PROJECT / "results/evaluation/b0_final_figures/videos"
FFMPEG = PROJECT.parent / "miniconda3/envs/cs670_eval/bin/ffmpeg"
FFPROBE = PROJECT.parent / "miniconda3/envs/cs670_eval/bin/ffprobe"
FROZEN = PROJECT / "configs/b0_protocol_frozen.yaml"
IDS = ("P1_13", "P5_39", "P7_54", "P8_67", "P9_72")
CATEGORIES = {
    "P1_13": "straight walking", "P5_39": "walking / jogging in circle",
    "P7_54": "crouch / jump / one-leg balance",
    "P8_67": "sprinting back and forth", "P9_72": "outdoor jumping (holdout)",
}
TRACKING = {"P1_13", "P8_67"}
PANEL_W, PANEL_H = 640, 360
HEADER_H, FOOTER_H = 44, 26
CANVAS_W, CANVAS_H = PANEL_W * 3, PANEL_H + HEADER_H + FOOTER_H


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_motion(sid: str, sources: dict[str, Path]):
    group = "holdout" if sid == "P9_72" else "original"
    manifest = PROJECT / "configs" / ("gt_holdout_sequences.yaml" if group == "holdout" else "gt_sequences.yaml")
    entries = read_manifest(manifest)
    selected = {entry if isinstance(entry, str) else entry["id"]: entry for entry in entries}
    if sid not in selected:
        raise ValueError(f"{sid} absent from {manifest}")
    base = PROJECT / "results/evaluation/b0_holdout_v1/outputs" if group == "holdout" else PROJECT / "outputs"
    contact_path = (PROJECT / "results/evaluation/b0_holdout_v1/analysis/diagnostics/contact" / f"{sid}.npz"
                    if group == "holdout" else
                    PROJECT / "results/evaluation/b0_v2_3/diagnostics/contact" / f"{sid}.npz")
    com_path = (PROJECT / "results/evaluation/b0_holdout_v1/analysis/diagnostics/com" / f"{sid}.npz"
                if group == "holdout" else
                PROJECT / "results/evaluation/b0_v2_3/diagnostics/com" / f"{sid}.npz")
    hp, rp = base / "gt_human" / f"{sid}.npz", base / "gt_g1" / f"{sid}.npz"
    with np.load(hp, allow_pickle=False) as h, np.load(rp, allow_pickle=False) as r, \
         np.load(contact_path, allow_pickle=False) as c, \
         np.load(com_path, allow_pickle=False) as com:
        indices = h["frame_indices"].astype(int).copy()
        if (len(indices) != 300 or not np.array_equal(indices, r["frame_indices"]) or
            not np.all(np.diff(indices) == 1) or float(h["fps"]) != 30 or
            float(r["fps"]) != 30 or not np.all(h["validity"]) or
            not np.all(r["success"])):
            raise ValueError(f"{sid}: frozen GT frame alignment or validity mismatch")
        if (not np.array_equal(indices, c["frame_indices"]) or float(c["fps"]) != 30 or
            not np.array_equal(indices, com["frame_indices"])):
            raise ValueError(f"{sid}: ground diagnostic frame mismatch")
        source = Path(str(h["source_path"]))
        if source.resolve() != sources[sid].resolve() or source.resolve() != Path(str(r["source_path"])).resolve():
            raise ValueError(f"{sid}: EMDB source does not match saved GT files")
        video = source.with_name(source.name.replace("_data.pkl", "_video.mp4"))
        robot_xml = Path(str(r["robot_xml"]))
        return dict(sid=sid, group=group, manifest=manifest, manifest_entry=selected[sid],
                    human_npz=hp, robot_npz=rp,
                    contact_npz=contact_path, human_ground_z=c["ground_height_m"].copy(),
                    com_npz=com_path,
                    penetration_depth_m=np.maximum(float(com["floor_z_m"]) -
                                                   com["sole_height_m"], 0).max(axis=1),
                    source=source, video=video, model_file=Path(str(h["smpl_model_file"])),
                    gender=str(h["gender"]), indices=indices,
                    timestamps=h["timestamps_s"].copy(), human_root=h["root_pos_m"].copy(),
                    source_joints=h["source_joints_m"].copy(),
                    robot_root=r["root_pos_m"].copy(), qpos=r["qpos"].copy(),
                    robot_xml=robot_xml, fps=30)


def read_annotation(motion):
    # EMDB is a trusted local dataset; pickle is only read from the resolved source.
    with motion["source"].open("rb") as stream:
        annotation = pickle.load(stream)
    entry = motion["manifest_entry"]
    first = 0 if isinstance(entry, str) else int(entry.get("start", 0))
    last = int(annotation["n_frames"]) if isinstance(entry, str) else int(entry.get("stop", annotation["n_frames"]))
    valid = np.asarray(annotation["good_frames_mask"], bool)[first:last].copy()
    smpl = annotation["smpl"]
    for key in ("poses_root", "poses_body", "trans"):
        valid &= np.isfinite(np.asarray(smpl[key])[first:last]).all(axis=1)
    good = np.arange(first, last)[valid]
    runs = np.split(good, np.flatnonzero(np.diff(good) != 1) + 1)
    longest = max(runs, key=len)
    if len(longest) < 240 or not np.array_equal(longest[:300], motion["indices"]):
        raise ValueError(f"{motion['sid']}: saved GT indices disagree with frozen manifest selection")
    video = motion["video"]
    if not video.is_file():
        motion["rgb_status"] = "unavailable"
        return annotation, None
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        motion["rgb_status"] = "decode_failed"
        return annotation, None
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if (count != int(annotation["n_frames"]) or count <= int(motion["indices"][-1]) or
        abs(fps - motion["fps"]) > 1e-4):
        capture.release()
        raise ValueError(f"{motion['sid']}: RGB/SMPL frame count or FPS mismatch: "
                         f"RGB={count}@{fps}, SMPL={annotation['n_frames']}@{motion['fps']}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(motion["indices"][0]))
    motion["rgb_status"] = "decoded"
    motion["source_video_frames"] = count
    motion["source_video_fps"] = fps
    return annotation, capture


def make_mesh_model(motion):
    model_file = motion["model_file"]
    model = smplx.SMPL(str(model_file), data_struct=Struct(**_load_model_data(model_file)),
                       gender=motion["gender"].lower(), batch_size=32, num_betas=10)
    model.eval()
    return model


def mesh_vertices(model, annotation, motion):
    smpl = annotation["smpl"]
    indices = motion["indices"]
    betas = torch.as_tensor(smpl["betas"], dtype=torch.float32)
    out_vertices = np.empty((len(indices), 6890, 3), np.float32)
    max_joint_error = 0.0
    torch.set_num_threads(4)
    with torch.no_grad():
        for start in range(0, len(indices), 32):
            ids = indices[start:start + 32]
            batch = model(global_orient=torch.as_tensor(smpl["poses_root"][ids], dtype=torch.float32),
                          body_pose=torch.as_tensor(smpl["poses_body"][ids], dtype=torch.float32),
                          transl=torch.as_tensor(smpl["trans"][ids], dtype=torch.float32),
                          betas=betas[None].expand(len(ids), -1))
            vertices = batch.vertices.detach().cpu().numpy()
            joints = batch.joints[:, :24].detach().cpu().numpy()
            max_joint_error = max(max_joint_error, float(np.max(np.abs(
                joints - motion["source_joints"][start:start + len(ids)]))))
            # Frozen SMPL Y-up to B0/GMR Z-up convention: (x,y,z)->(x,-z,y).
            out_vertices[start:start + len(ids)] = vertices[:, :, [0, 2, 1]] * [1, -1, 1]
    if max_joint_error > 2e-5:
        raise ValueError(f"{motion['sid']}: display mesh disagrees with saved GT joints: {max_joint_error}")
    return out_vertices, np.asarray(model.faces, np.int32), max_joint_error


def robot_camera(model, data, motion):
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 270.0
    cam.elevation = -12.0
    root = motion["robot_root"]
    if motion["sid"] in TRACKING:
        span = np.linalg.norm(np.ptp(root[:, :2], axis=0))
        cam.distance = max(2.8, min(3.4, 2.6 + .04 * span))
    else:
        span = np.linalg.norm(np.ptp(root[:, :2], axis=0))
        cam.distance = max(2.8, 2.5 + .35 * span)
    return cam


def camera_targets(motion, index):
    root_robot, root_human = motion["robot_root"], motion["human_root"]
    if motion["sid"] in TRACKING:
        return (root_robot[index] - [0, 0, .16],
                root_human[index] - [0, 0, .16])
    return (np.r_[np.mean(root_robot[:, :2], axis=0), np.median(root_robot[:, 2]) - .16],
            np.r_[np.mean(root_human[:, :2], axis=0), np.median(root_human[:, 2]) - .16])


def software_mesh(vertices, faces, scene_camera, human_anchor, robot_anchor, ground_z):
    image = np.full((PANEL_H, PANEL_W, 3), (247, 248, 250), dtype=np.uint8)
    camera_pos = np.mean([scene_camera[0].pos, scene_camera[1].pos], axis=0).astype(float)
    camera_pos += np.asarray(human_anchor) - np.asarray(robot_anchor)
    forward = np.asarray(scene_camera[0].forward, float)
    up = np.asarray(scene_camera[0].up, float)
    right = np.cross(forward, up)
    near = float(scene_camera[0].frustum_near)
    top = float(scene_camera[0].frustum_top)
    focal = (PANEL_H / 2) * near / top

    def project(points):
        relative = np.asarray(points, float) - camera_pos
        depth = relative @ forward
        x = PANEL_W / 2 + focal * (relative @ right) / np.maximum(depth, .01)
        y = PANEL_H / 2 - focal * (relative @ up) / np.maximum(depth, .01)
        return np.column_stack((x, y)), depth

    # Ground grid uses the same uncorrected Z=0 plane as G1.
    center = np.asarray(human_anchor)
    for offset in np.arange(-4, 5):
        a, z = project([[center[0] + offset, center[1] - 4, ground_z],
                        [center[0] + offset, center[1] + 4, ground_z]])
        if np.all(z > 0):
            cv2.line(image, tuple(np.rint(a[0]).astype(int)), tuple(np.rint(a[1]).astype(int)),
                     (224, 227, 231), 1, cv2.LINE_AA)
        a, z = project([[center[0] - 4, center[1] + offset, ground_z],
                        [center[0] + 4, center[1] + offset, ground_z]])
        if np.all(z > 0):
            cv2.line(image, tuple(np.rint(a[0]).astype(int)), tuple(np.rint(a[1]).astype(int)),
                     (224, 227, 231), 1, cv2.LINE_AA)

    xy, depth = project(vertices)
    tri = xy[faces]
    tri_depth = depth[faces]
    cross = ((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) -
             (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0]))
    visible = ((np.min(tri_depth, axis=1) > .05) & (np.abs(cross) > .8) &
               (np.max(tri[:, :, 0], axis=1) >= 0) &
               (np.min(tri[:, :, 0], axis=1) < PANEL_W) &
               (np.max(tri[:, :, 1], axis=1) >= 0) &
               (np.min(tri[:, :, 1], axis=1) < PANEL_H))
    selected = np.flatnonzero(visible)
    selected = selected[np.argsort(np.mean(tri_depth[selected], axis=1))[::-1]]
    # Depth-sorted triangle fill is display-only; no pose filtering or smoothing.
    camera_vertices = vertices - camera_pos
    for face_idx in selected:
        v0, v1, v2 = camera_vertices[faces[face_idx]]
        normal = np.cross(v1 - v0, v2 - v0)
        length = np.linalg.norm(normal)
        if length == 0:
            continue
        normal /= length
        shade = .53 + .27 * abs(np.dot(normal, forward)) + .15 * abs(normal[2])
        color = (int(215 * shade), int(180 * shade), int(130 * shade))
        cv2.fillConvexPoly(image, np.rint(tri[face_idx]).astype(np.int32), color, cv2.LINE_AA)
    return image


def visible_ground_grid(image, scene_camera, center_xy):
    """Draw a Z=0 reference over a translucent floor without masking the robot."""
    camera_pos = np.mean([scene_camera[0].pos, scene_camera[1].pos], axis=0).astype(float)
    forward = np.asarray(scene_camera[0].forward, float)
    up = np.asarray(scene_camera[0].up, float)
    right = np.cross(forward, up)
    focal = (PANEL_H / 2) * float(scene_camera[0].frustum_near) / float(scene_camera[0].frustum_top)

    def project(points):
        relative = np.asarray(points, float) - camera_pos
        depth = relative @ forward
        xy = np.column_stack((PANEL_W / 2 + focal * (relative @ right) / np.maximum(depth, .01),
                              PANEL_H / 2 - focal * (relative @ up) / np.maximum(depth, .01)))
        return xy, depth

    overlay = image.copy()
    cx, cy = center_xy
    for offset in np.arange(-3, 3.01, .5):
        for ends in (((cx + offset, cy - 3, 0), (cx + offset, cy + 3, 0)),
                     ((cx - 3, cy + offset, 0), (cx + 3, cy + offset, 0))):
            xy, depth = project(ends)
            if np.all(depth > .05):
                cv2.line(overlay, tuple(np.rint(xy[0]).astype(int)),
                         tuple(np.rint(xy[1]).astype(int)), (85, 95, 105), 1, cv2.LINE_AA)
    return cv2.addWeighted(overlay, .42, image, .58, 0)


def fit_video(frame):
    height, width = frame.shape[:2]
    # EMDB MP4s are side-by-side: original RGB is the left half; the right
    # half already contains an EMDB overlay and is not the requested RGB panel.
    if width == 1080 and height == 720:
        frame = frame[:, :width // 2]
        width //= 2
    scale = min(PANEL_W / width, PANEL_H / height)
    resized = cv2.resize(frame, (int(round(width * scale)), int(round(height * scale))),
                         interpolation=cv2.INTER_AREA)
    panel = np.full((PANEL_H, PANEL_W, 3), (18, 18, 18), np.uint8)
    x, y = (PANEL_W - resized.shape[1]) // 2, (PANEL_H - resized.shape[0]) // 2
    panel[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return panel


def composed_frame(motion, local_index, rgb, human, robot):
    canvas = np.full((CANVAS_H, CANVAS_W, 3), 245, np.uint8)
    canvas[HEADER_H:HEADER_H + PANEL_H, 0:PANEL_W] = rgb
    canvas[HEADER_H:HEADER_H + PANEL_H, PANEL_W:2 * PANEL_W] = human
    canvas[HEADER_H:HEADER_H + PANEL_H, 2 * PANEL_W:3 * PANEL_W] = robot
    cv2.putText(canvas, f"{motion['sid']}  |  {CATEGORIES[motion['sid']]}",
                (18, 29), cv2.FONT_HERSHEY_SIMPLEX, .72, (18, 18, 18), 2, cv2.LINE_AA)
    text = f"t={local_index / 30:.2f}s  |  kinematic playback  |  30 FPS"
    cv2.putText(canvas, text, (CANVAS_W - 710, 29), cv2.FONT_HERSHEY_SIMPLEX,
                .65, (18, 18, 18), 2, cv2.LINE_AA)
    labels = ("Original EMDB RGB", "GT SMPL mesh (Z-up)", "Unitree G1 (MuJoCo)")
    for column, label in enumerate(labels):
        x = column * PANEL_W
        cv2.rectangle(canvas, (x + 8, HEADER_H + 8), (x + 320, HEADER_H + 35),
                      (248, 248, 248), -1)
        cv2.putText(canvas, label, (x + 16, HEADER_H + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, .52, (20, 20, 20), 1, cv2.LINE_AA)
    source_index = int(motion["indices"][local_index])
    footer = f"source frame {source_index} / {motion['source_video_frames']}  |  source t={source_index / 30:.2f}s"
    if motion["sid"] == "P8_67":
        footer += "  |  frozen floor penetration retained"
    cv2.putText(canvas, footer, (18, CANVAS_H - 7), cv2.FONT_HERSHEY_SIMPLEX,
                .47, (33, 33, 33), 1, cv2.LINE_AA)
    cv2.line(canvas, (PANEL_W, HEADER_H), (PANEL_W, HEADER_H + PANEL_H), (0, 0, 0), 2)
    cv2.line(canvas, (2 * PANEL_W, HEADER_H), (2 * PANEL_W, HEADER_H + PANEL_H), (0, 0, 0), 2)
    if motion["sid"] == "P8_67":
        depth = float(motion["penetration_depth_m"][local_index])
        cv2.rectangle(canvas, (2 * PANEL_W + 8, HEADER_H + PANEL_H - 38),
                      (2 * PANEL_W + 370, HEADER_H + PANEL_H - 8), (245, 245, 245), -1)
        cv2.putText(canvas, f"Z=0 ground | penetration {depth:.3f} m",
                    (2 * PANEL_W + 14, HEADER_H + PANEL_H - 17),
                    cv2.FONT_HERSHEY_SIMPLEX, .51, (20, 20, 185), 2, cv2.LINE_AA)
    return canvas


def ffprobe(path):
    result = subprocess.run([str(FFPROBE), "-v", "error", "-select_streams", "v:0",
                             "-show_entries", "stream=nb_frames,r_frame_rate,width,height",
                             "-of", "json", str(path)], check=True, capture_output=True, text=True)
    return json.loads(result.stdout)["streams"][0]


def encode(motion, annotation, capture, frame_limit=None):
    sid = motion["sid"]
    count = len(motion["indices"]) if frame_limit is None else min(frame_limit, len(motion["indices"]))
    smpl_model = make_mesh_model(motion)
    vertices, faces, joint_error = mesh_vertices(smpl_model, annotation, motion)
    model = mj.MjModel.from_xml_path(str(motion["robot_xml"]))
    if sid == "P8_67":
        floor_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "floor")
        if floor_id < 0:
            raise ValueError("P8_67: G1 XML has no ground plane")
        model.geom_rgba[floor_id, 3] = .18
    data = mj.MjData(model)
    camera = robot_camera(model, data, motion)
    renderer = mj.Renderer(model, height=PANEL_H, width=PANEL_W)
    output = OUT / f"{sid}_b0_sync.mp4"
    temp = OUT / f"{sid}_b0_sync.part.mp4"
    command = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size",
               f"{CANVAS_W}x{CANVAS_H}", "-framerate", "30", "-i", "-",
               "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
               "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        capture_index = int(motion["indices"][0])
        for local_index in range(count):
            source_index = int(motion["indices"][local_index])
            if capture is None:
                rgb = np.full((PANEL_H, PANEL_W, 3), (45, 45, 45), np.uint8)
                cv2.putText(rgb, "Original RGB unavailable", (95, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, .8, (245, 245, 245), 2)
            else:
                if source_index != capture_index:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, source_index)
                ok, raw = capture.read()
                capture_index = source_index + 1
                actual = int(round(capture.get(cv2.CAP_PROP_POS_FRAMES)))
                if not ok or actual != source_index + 1:
                    raise ValueError(f"{sid}: RGB decode failed or shifted at source frame {source_index}")
                rgb = fit_video(raw)
            data.qpos[:] = motion["qpos"][local_index]
            mj.mj_forward(model, data)  # kinematic FK only; no mj_step or controller.
            robot_anchor, human_anchor = camera_targets(motion, local_index)
            camera.lookat[:] = robot_anchor
            renderer.update_scene(data, camera=camera)
            robot = cv2.cvtColor(renderer.render().copy(), cv2.COLOR_RGB2BGR)
            robot = cv2.convertScaleAbs(robot, alpha=1.2, beta=18)
            if sid == "P8_67":
                robot = visible_ground_grid(robot, renderer.scene.camera, robot_anchor[:2])
            human = software_mesh(vertices[local_index], faces, renderer.scene.camera,
                                  human_anchor, robot_anchor,
                                  float(motion["human_ground_z"][local_index]))
            canvas = composed_frame(motion, local_index, rgb, human, robot)
            encoder.stdin.write(canvas.tobytes())
            if local_index % 50 == 0 or local_index == count - 1:
                print(f"{sid}: rendered {local_index + 1}/{count}", flush=True)
        encoder.stdin.close()
        stderr = encoder.stderr.read().decode(errors="replace")
        status = encoder.wait()
        if status:
            raise RuntimeError(f"ffmpeg exited {status}: {stderr}")
    except Exception:
        if encoder.poll() is None:
            encoder.kill()
        encoder.wait()
        temp.unlink(missing_ok=True)
        raise
    finally:
        renderer.close()
        if capture is not None:
            capture.release()
    stream = ffprobe(temp)
    if (int(stream["nb_frames"]) != count or stream["r_frame_rate"] != "30/1" or
        int(stream["width"]) != CANVAS_W or int(stream["height"]) != CANVAS_H):
        temp.unlink(missing_ok=True)
        raise ValueError(f"{sid}: encoded output count/FPS/dimensions mismatch: {stream}")
    temp.replace(output)
    metadata = dict(sequence_id=sid, category=CATEGORIES[sid], split=motion["group"],
                    playback_mode="kinematic MuJoCo FK; no mj_step or physics controller",
                    camera_mode="tracking" if sid in TRACKING else "stable",
                    source_path=str(motion["source"]), rgb_path=str(motion["video"]),
                    rgb_status=motion["rgb_status"],
                    source_video_frames=motion.get("source_video_frames"),
                    source_video_fps=motion.get("source_video_fps"),
                    selected_frame_indices=motion["indices"].tolist(),
                    selected_timestamps_s=motion["timestamps"].tolist(),
                    output_frames=count, output_fps=30, output_width=CANVAS_W,
                    output_height=CANVAS_H, video_path=str(output), video_sha256=sha(output),
                    source_video_bytes=motion["video"].stat().st_size if motion["video"].is_file() else None,
                    human_npz_sha256=sha(motion["human_npz"]), robot_npz_sha256=sha(motion["robot_npz"]),
                    ground_diagnostic_sha256=sha(motion["contact_npz"]),
                    com_diagnostic_sha256=sha(motion["com_npz"]),
                    frozen_protocol_sha256=sha(FROZEN),
                    mesh_vs_saved_joint_max_abs_error_m=joint_error,
                    smpl_orientation="source Y-up to B0 Z-up via (x,y,z)->(x,-z,y)",
                    rgb_crop="left 540x720 half of EMDB side-by-side MP4",
                    ground_reference="frozen B0; no smoothing or vertical correction",
                    floor_visualization=("P8_67 only: in-memory translucent MuJoCo floor and Z=0 grid "
                                         "to expose saved penetration; qpos unchanged" if sid == "P8_67"
                                         else "original MuJoCo floor"),
                    max_saved_floor_penetration_m=float(motion["penetration_depth_m"].max()),
                    robot_xml=str(motion["robot_xml"]))
    (OUT / f"{sid}_b0_sync.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def contact_sheet(ids=IDS):
    samples = (0, 149, 299)
    cell_w, cell_h = 960, 212
    sheet = Image.new("RGB", (cell_w * 3, cell_h * len(ids)), "white")
    for row, sid in enumerate(ids):
        path = OUT / f"{sid}_b0_sync.mp4"
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"cannot read rendered video {path}")
        for col, local_index in enumerate(samples):
            cap.set(cv2.CAP_PROP_POS_FRAMES, local_index)
            ok, frame = cap.read()
            if not ok or int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) != local_index + 1:
                raise ValueError(f"{sid}: contact-sheet frame {local_index} cannot be decoded")
            image = Image.fromarray(cv2.cvtColor(cv2.resize(frame, (cell_w, cell_h)),
                                                cv2.COLOR_BGR2RGB))
            sheet.paste(image, (col * cell_w, row * cell_h))
        cap.release()
    sheet.save(OUT / "b0_sync_contact_sheet.png")
    sheet.save(OUT / "b0_sync_contact_sheet.pdf", resolution=150)
    (OUT / "b0_sync_contact_sheet.json").write_text(json.dumps(dict(
        sequence_ids=list(ids), local_frame_indices=list(samples), fps=30,
        frame_source="decoded final MP4 files"), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+", choices=IDS, default=list(IDS))
    parser.add_argument("--preview-frames", type=int,
                        help="render first N frames for layout validation; writes separate preview files")
    parser.add_argument("--contact-sheet-only", action="store_true")
    args = parser.parse_args()
    if args.contact_sheet_only:
        contact_sheet()
        return
    if not (FFMPEG.is_file() and FFPROBE.is_file()):
        raise FileNotFoundError("existing ffmpeg/ffprobe missing from cs670_eval environment")
    sources = discover(PROJECT.parent / "EMDB")
    OUT.mkdir(parents=True, exist_ok=True)
    for sid in args.ids:
        motion = load_motion(sid, sources)
        annotation, capture = read_annotation(motion)
        if capture is None:
            print(f"{sid}: original RGB unavailable: {motion['video']}; rendering comparison panels", flush=True)
            motion["source_video_frames"] = int(annotation["n_frames"])
        if args.preview_frames is not None:
            # Preview is a separate artifact and never replaces a completed 300-frame video.
            original_out = globals()["OUT"]
            globals()["OUT"] = original_out / "preview"
            globals()["OUT"].mkdir(parents=True, exist_ok=True)
            try:
                encode(motion, annotation, capture, args.preview_frames)
            finally:
                globals()["OUT"] = original_out
        else:
            target = OUT / f"{sid}_b0_sync.mp4"
            if target.exists():
                raise FileExistsError(f"{target} already exists; preserve completed video")
            encode(motion, annotation, capture)
    if args.preview_frames is None and set(args.ids) == set(IDS):
        contact_sheet()


if __name__ == "__main__":
    main()
