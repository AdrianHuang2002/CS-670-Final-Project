#!/usr/bin/env python3
"""Synchronized headless MuJoCo side views of P8_67 and P0_09."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parents[1]
IDS = ("P8_67", "P0_09")
FRAMES = (0, 75, 150, 225, 299)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=PROJECT / "results/evaluation/b0_v2_4")
    args = parser.parse_args()
    out = args.output.resolve() / "renderings"
    out.mkdir(parents=True, exist_ok=True)
    motions = {}
    for sid in IDS:
        with np.load(PROJECT / "outputs/gt_g1" / f"{sid}.npz", allow_pickle=False) as d:
            motions[sid] = dict(qpos=d["qpos"].copy(), indices=d["frame_indices"].copy(),
                                fps=float(d["fps"]), xml=str(d["robot_xml"]))
    if motions[IDS[0]]["fps"] != motions[IDS[1]]["fps"]:
        raise ValueError("control and failure sequences have different FPS")
    if any(len(motions[sid]["qpos"]) <= max(FRAMES) for sid in IDS):
        raise ValueError("selected frame out of range")
    if motions[IDS[0]]["xml"] != motions[IDS[1]]["xml"]:
        raise ValueError("different robot models")
    model = mj.MjModel.from_xml_path(motions[IDS[0]]["xml"])
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.distance = 4.2
    camera.elevation = 0
    camera.azimuth = 90
    images = {}
    renderer = mj.Renderer(model, height=540, width=800)
    try:
        for frame in FRAMES:
            for sid in IDS:
                data.qpos[:] = motions[sid]["qpos"][frame]
                mj.mj_forward(model, data)
                camera.lookat[:] = [data.qpos[0], data.qpos[1], 1.0]
                renderer.update_scene(data, camera=camera)
                image = Image.fromarray(renderer.render().copy())
                images[sid, frame] = image
                image.save(out / f"{sid}_frame_{frame:04d}.png")
                print(f"rendered {sid} frame {frame}", flush=True)
    finally:
        renderer.close()
    width, height = 1600, 5 * 590 + 80
    montage = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(montage)
    draw.text((25, 18), "P8_67: persistent ground penetration", fill="black")
    draw.text((825, 18), "P0_09: control", fill="black")
    for j, frame in enumerate(FRAMES):
        y = 70 + j * 590
        for k, sid in enumerate(IDS):
            montage.paste(images[sid, frame], (k * 800, y))
            elapsed = frame / motions[sid]["fps"]
            source_index = int(motions[sid]["indices"][frame])
            draw.text((k * 800 + 24, y + 548),
                      f"{sid} | source frame {source_index} | {elapsed:.2f} s | floor line at Z=0",
                      fill="black")
    montage.save(out / "synchronized_side_views.png")
    montage.save(out / "synchronized_side_views.pdf", resolution=150)
    (out / "rendering_metadata.json").write_text(json.dumps(dict(
        sequence_ids=list(IDS), local_frame_indices=list(FRAMES), fps=motions[IDS[0]]["fps"],
        camera="side view, azimuth 90 deg, elevation 0 deg, distance 4.2 m; XY follows root; fixed look-at Z=1.0 m",
        model_xml=motions[IDS[0]]["xml"], motion_source="saved G1 qpos; no correction"), indent=2))


if __name__ == "__main__":
    main()
