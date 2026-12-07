"""Render actual robot and free-box states recorded by either simulator."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

from holomotion.scripts.evaluation.render_omomo_reference import label
from holomotion.scripts.evaluation.render_omomo_rollout import robot_visuals
from holomotion.src.utils.artifacts import atomic_json, fingerprint


def render(args):
    policy_label = getattr(args, "policy_label", "CPU FP32 ONNX")
    trace = torch.load(args.trace, map_location="cpu", weights_only=False)
    keep = ~np.asarray(
        trace.get("holding", np.zeros(len(trace["next_state"]), bool))
    )
    states = np.asarray(trace["next_state"])[keep]
    boxes = np.asarray(trace["box_state"])[keep]
    frames = np.asarray(trace["reference_frame"])[keep]
    if (
        not len(states)
        or not np.isfinite(np.r_[states.ravel(), boxes.ravel()]).all()
    ):
        raise ValueError("Empty or nonfinite physical playback")
    model = mujoco.MjModel.from_xml_path(str(args.scene.resolve()))
    if model.nq != 40:
        raise ValueError("Expected R1 26-DOF plus a free physical box")
    option = robot_visuals(model, args.robot_urdf)
    data = mujoco.MjData(model)
    cameras = []
    for azimuth in (125, 35):
        camera = mujoco.MjvCamera()
        camera.distance, camera.azimuth, camera.elevation = 2.3, azimuth, -15
        cameras.append(camera)
    snapshots = []
    selected = set(np.linspace(0, len(states) - 1, 6, dtype=int))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        with imageio.get_writer(
            args.output, fps=50, codec="libx264", quality=8
        ) as writer:
            for i, (state, box) in enumerate(zip(states, boxes, strict=True)):
                data.qpos[:] = np.r_[state[:7], state[13:39], box]
                mujoco.mj_kinematics(model, data)
                pictures = []
                for camera in cameras:
                    camera.lookat[:] = np.r_[state[:2], 0.55]
                    renderer.update_scene(
                        data, camera=camera, scene_option=option
                    )
                    pictures.append(renderer.render().copy())
                frame = label(
                    np.concatenate(pictures, axis=1),
                    f"{args.clip} | {args.physics} physical states | "
                    f"{policy_label} | t={frames[i] * 0.02:.2f}s",
                )
                writer.append_data(frame)
                if i in selected:
                    snapshots.append(frame)
    imageio.imwrite(
        args.output.with_suffix(".jpg"), np.concatenate(snapshots, axis=0)
    )
    report = dict(
        physics=args.physics,
        policy=policy_label,
        frames=len(states),
        fps=50,
        trace_sha256=fingerprint(args.trace),
        box_pose="Recorded free physical body; no reference replay",
        renderer="MuJoCo visualization of recorded physical states",
    )
    atomic_json(args.output.with_suffix(".json"), report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--robot-urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--physics", required=True)
    parser.add_argument("--policy-label", default="CPU FP32 ONNX")
    print(json.dumps(render(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
