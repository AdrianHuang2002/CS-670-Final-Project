#!/usr/bin/env python3
"""Validate frozen-window MP4 timing, RGB synchronization, and render provenance."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_b0_sync_videos import (CANVAS_H, CANVAS_W, FROZEN, HEADER_H, IDS,
                                   OUT, PANEL_H, PANEL_W, PROJECT,
                                   discover, ffprobe, fit_video, load_motion, sha)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def decoded_frame(capture, index, label):
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    actual = int(round(capture.get(cv2.CAP_PROP_POS_FRAMES)))
    check(ok and actual == index + 1, f"{label}: decoded frame {actual-1}, expected {index}")
    return frame


def main():
    sources = discover(PROJECT.parent / "EMDB")
    samples = (0, 149, 299)
    report = {}
    for sid in IDS:
        motion = load_motion(sid, sources)
        path = OUT / f"{sid}_b0_sync.mp4"
        metadata = json.loads((OUT / f"{sid}_b0_sync.json").read_text())
        check(path.is_file() and path.stat().st_size > 100_000, f"{sid}: missing/empty MP4")
        stream = ffprobe(path)
        check((int(stream["nb_frames"]), stream["r_frame_rate"], int(stream["width"]),
               int(stream["height"])) == (300, "30/1", CANVAS_W, CANVAS_H),
              f"{sid}: MP4 frame count/FPS/dimensions mismatch")
        check(metadata["selected_frame_indices"] == motion["indices"].tolist(),
              f"{sid}: selected source frame indices changed")
        check(np.allclose(metadata["selected_timestamps_s"], motion["timestamps"]),
              f"{sid}: saved timestamps changed")
        check(metadata["output_frames"] == 300 and metadata["output_fps"] == 30,
              f"{sid}: output metadata count/FPS")
        check(metadata["rgb_status"] == "decoded" and Path(metadata["rgb_path"]) == motion["video"],
              f"{sid}: original RGB unavailable or mismatched")
        check(metadata["playback_mode"].startswith("kinematic MuJoCo FK"),
              f"{sid}: unexpected playback mode")
        check(metadata["camera_mode"] == ("tracking" if sid in ("P1_13", "P8_67") else "stable"),
              f"{sid}: unexpected camera mode")
        for key, source in (("human_npz_sha256", motion["human_npz"]),
                            ("robot_npz_sha256", motion["robot_npz"]),
                            ("ground_diagnostic_sha256", motion["contact_npz"]),
                            ("com_diagnostic_sha256", motion["com_npz"])):
            check(metadata[key] == sha(source), f"{sid}: input hash mismatch: {source}")
        check(metadata["frozen_protocol_sha256"] == sha(FROZEN), f"{sid}: protocol hash mismatch")
        check(metadata["video_sha256"] == sha(path), f"{sid}: output MP4 hash mismatch")
        check(metadata["mesh_vs_saved_joint_max_abs_error_m"] < 2e-5,
              f"{sid}: SMPL mesh orientation/joint check failed")
        check(np.isclose(metadata["max_saved_floor_penetration_m"],
                         float(motion["penetration_depth_m"].max()), atol=1e-7),
              f"{sid}: ground penetration diagnostic mismatch")
        original = cv2.VideoCapture(str(motion["video"]))
        output = cv2.VideoCapture(str(path))
        rgb_errors = []
        try:
            for local_index in samples:
                source_index = int(motion["indices"][local_index])
                source_frame = decoded_frame(original, source_index, f"{sid} original RGB")
                output_frame = decoded_frame(output, local_index, f"{sid} final MP4")
                expected = fit_video(source_frame)[45:]
                actual = output_frame[HEADER_H + 45:HEADER_H + PANEL_H, :PANEL_W]
                mean_error = float(np.mean(np.abs(expected.astype(np.int16) - actual.astype(np.int16))))
                check(mean_error < 8, f"{sid}: RGB source/output mismatch at {local_index}: {mean_error}")
                rgb_errors.append(mean_error)
        finally:
            original.release()
            output.release()
        report[sid] = dict(frames=300, fps=30, source_indices=[int(motion["indices"][i]) for i in samples],
                           rgb_mean_absolute_errors=rgb_errors,
                           mesh_joint_max_abs_error_m=metadata["mesh_vs_saved_joint_max_abs_error_m"],
                           camera_mode=metadata["camera_mode"],
                           floor_penetration_max_m=metadata["max_saved_floor_penetration_m"])
    sheet = OUT / "b0_sync_contact_sheet.png"
    with Image.open(sheet) as im:
        check(im.size == (2880, 1060), "contact sheet size")
    check((OUT / "b0_sync_contact_sheet.pdf").is_file(), "contact sheet PDF missing")
    sheet_meta = json.loads((OUT / "b0_sync_contact_sheet.json").read_text())
    check(sheet_meta["sequence_ids"] == list(IDS) and
          sheet_meta["local_frame_indices"] == list(samples), "contact sheet mapping")
    (OUT / "validation_report.json").write_text(json.dumps(dict(
        status="PASS", protocol_sha256=sha(FROZEN), contact_sheet_samples=list(samples),
        sequences=report), indent=2))
    print("PASS: five 300-frame, 30-FPS MP4s; RGB source frames agree at start/middle/end; "
          "SMPL vertices match saved joints; G1 and ground provenance intact; contact sheet complete")


if __name__ == "__main__":
    main()
