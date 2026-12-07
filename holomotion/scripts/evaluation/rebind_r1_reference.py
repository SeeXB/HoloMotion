"""Make an unqualified simulation bundle with new goals and unchanged weights."""

import argparse
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from holomotion.scripts.training.export_supermimic import (
    select_reference_manifest,
)
from holomotion.src.deployment.supermimic_r1 import OfflineActor
from holomotion.src.env.reference_tracking.r1_box_contract import (
    use_evaluation_box,
)
from holomotion.src.env.reference_tracking.task import load_task
from holomotion.src.utils.artifacts import atomic_json, fingerprint


def rebind(training, bundle, source, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty bundle directory")
    output.mkdir(parents=True, exist_ok=True)
    actor = OfflineActor(bundle)
    config = copy.deepcopy(actor.config)
    args = json.loads((training / "specification.json").read_text())[
        "arguments"
    ]
    selected = select_reference_manifest(
        source, config["reference_clip"], output / "reference_selection"
    )
    _, motion, mdp = load_task(
        robot_urdf=Path(args["robot_urdf"]),
        manifest=selected,
        output=output / "kinematics",
        device="cpu",
        profile=args["profile"],
    )
    box_profile = use_evaluation_box(motion)
    goals = motion.goal(
        torch.arange(motion.num_frames), args["goal_frames"]
    ).numpy()
    if mdp.obs_dim != config["obs_dim"] or goals.shape != actor.goals.shape:
        raise ValueError(
            "New reference changes the trained observation/goal contract"
        )
    np.testing.assert_array_equal(motion.q[0].numpy(), actor.first_q)
    if (
        motion.box != config["box"]
        or box_profile["training_box"] != config["training_box"]
    ):
        raise ValueError("Reference rebinding cannot change box physics")
    shutil.copyfile(bundle / "policy.onnx", output / "policy.onnx")
    np.savez_compressed(
        output / "reference.npz",
        goals=goals,
        first_joint_pos=motion.q[0].numpy(),
    )
    np.save(output / "root_rotation.npy", motion.root_R.numpy())
    provenance = dict(
        source_bundle=str(bundle.resolve()),
        source_bundle_manifest_sha256=fingerprint(bundle / "manifest.json"),
        policy_sha256=fingerprint(output / "policy.onnx"),
        source_checkpoint_sha256=config["source_checkpoint_sha256"],
        new_reference_manifest=str(source.resolve()),
        new_reference_manifest_sha256=fingerprint(source),
        policy_weights_unchanged=True,
        training_on_new_reference=False,
        evaluation_only=True,
        real_robot_validated=False,
    )
    original = config.get("simulation_evaluation")
    config.update(
        simulation_passed=False,
        exported_simulation_passed=False,
        simulation_evaluation=None,
        real_robot_validated=False,
        box_profile=box_profile,
        reference_rebinding=provenance,
    )
    if original:
        config["unbound_original_reference_evaluation"] = original
    config["files"] = {
        name: fingerprint(output / name)
        for name in ("policy.onnx", "reference.npz", "root_rotation.npy")
    }
    atomic_json(output / "reference_rebinding.json", provenance)
    atomic_json(output / "manifest.json", config)
    if fingerprint(output / "policy.onnx") != fingerprint(
        bundle / "policy.onnx"
    ):
        raise ValueError("Policy weights changed during reference rebinding")
    OfflineActor(output)
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "bundle", "manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            rebind(args.training, args.bundle, args.manifest, args.output),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
