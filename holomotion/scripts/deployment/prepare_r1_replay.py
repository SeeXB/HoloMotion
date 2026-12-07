"""Convert a simulation rollout into hardware-free R1 replay inputs."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from holomotion.src.deployment.supermimic_r1 import OfflineActor, rotation_wxyz


def select_clip_states(rollout, clip, expected_steps):
    names = rollout["clip_names"]
    if clip is None:
        if len(names) != 1:
            raise ValueError("A multi-clip rollout requires a reference clip")
        clip = names[0]
    if clip not in names:
        raise ValueError(f"Reference clip is absent from rollout: {clip}")
    index = names.index(clip)
    if "clip_id" not in rollout:
        if len(names) != 1:
            raise ValueError("A mixed rollout requires per-frame clip IDs")
        raw = np.asarray(rollout["next_state"])
        frames = np.asarray(rollout["reference_frame"])
        start = 0
    else:
        mask = np.asarray(rollout["clip_id"]) == index
        raw = np.asarray(rollout["next_state"])[mask]
        start = int(rollout["clip_start"][index])
        frames = np.asarray(rollout["reference_frame"])[mask]
    if raw.shape != (expected_steps, 65) or not np.array_equal(
        frames, np.arange(start + 1, start + expected_steps + 1)
    ):
        raise ValueError("Replay must cover every selected clip transition")
    return raw, clip


def main():
    import torch
    from scipy.spatial.transform import Rotation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    actor = OfflineActor(args.bundle)
    source = actor.config.get("replay_validation") or actor.config.get(
        "simulation_evaluation"
    )
    if source is None:
        raise ValueError("Replay requires a bound source rollout")
    expected = source["rollout_sha256"]
    if hashlib.sha256(args.rollout.read_bytes()).hexdigest() != expected:
        raise ValueError("Replay rollout differs from evaluated checkpoint")
    rollout = torch.load(args.rollout, weights_only=False, map_location="cpu")
    if rollout["state_convention"] != (
        "root XYZ, WXYZ, world linear/angular velocities, "
        "named robot joints, joint velocities"
    ):
        raise ValueError("Unexpected simulation state convention")
    raw, clip = select_clip_states(
        rollout, actor.config.get("reference_clip"), len(actor.goals) - 1
    )
    states = np.zeros((len(actor.goals), 65))
    states[0, 3:7] = np.roll(
        Rotation.from_matrix(actor.root_rotation[0]).as_quat(), 1
    )
    states[0, 7:33] = actor.first_q
    states[1:, 3:7] = raw[:, 3:7]
    states[1:, 7:33] = raw[:, 13:39]
    states[1:, 39:65] = raw[:, 39:65]
    for index, state in enumerate(raw, 1):
        states[index, 36:39] = rotation_wxyz(state[3:7]).T @ state[10:13]
    targets = np.asarray([actor.step(state) for state in states])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        states=states,
        targets=targets,
        model_sha256=np.array(actor.config["files"]["policy.onnx"]),
        rollout_sha256=np.array(expected),
        reference_sha256=np.array(actor.config["files"]["reference.npz"]),
        reference_clip=np.array(clip),
    )
    print(f"Wrote {len(states)} replay states; no hardware initialized")


if __name__ == "__main__":
    main()
