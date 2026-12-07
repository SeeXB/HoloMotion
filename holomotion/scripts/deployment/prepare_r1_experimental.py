"""Package an unchanged final policy for an explicitly requested R1 trial."""

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from holomotion.src.algo.supermimic.networks import Policy
from holomotion.src.deployment.r1_experiment import qualification
from holomotion.src.deployment.r1_preflight import validate
from holomotion.src.deployment.supermimic_r1 import OfflineActor
from holomotion.src.utils import numpy_pickle
from holomotion.src.utils.artifacts import atomic_json, fingerprint


def prepare(source, training, rollout, evaluation, request, output):
    import onnxruntime as ort

    meta = copy.deepcopy(json.loads((source / "manifest.json").read_text()))
    checkpoint = training / "checkpoint_final.pt"
    if fingerprint(checkpoint) != meta["source_checkpoint_sha256"]:
        raise ValueError("Only the exact final checkpoint may be packaged")
    if (
        meta.get("execution_provider", "CPUExecutionProvider")
        != ("CPUExecutionProvider")
        or meta.get("inference_precision", "fp32") != "fp32"
    ):
        raise ValueError("Expected a CPU FP32 final model")
    if any(
        name in meta
        for name in (
            "grip_preload",
            "arm_reference_assist",
            "source_onnx_blend",
        )
    ):
        raise ValueError("Expected an unchanged actor without assistance")
    user = json.loads(request.read_text())
    if user.get("scope") != "operator_started_trial" or not user.get(
        "user_request"
    ):
        raise ValueError("Missing explicit user request for the trial")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty deployment bundle directory")
    output.mkdir(parents=True, exist_ok=True)
    for name, digest in meta["files"].items():
        src = (source / name).resolve()
        if not src.is_relative_to(source.resolve()):
            raise ValueError("Artifact path leaves the source bundle")
        if fingerprint(src) != digest:
            raise ValueError(f"Source artifact checksum mismatch: {name}")
        dst = output / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
    meta["exported_simulation_passed"] = False
    meta["simulation_passed"] = False
    meta["real_robot_validated"] = False
    meta["inference_precision"] = "fp32"
    meta["execution_provider"] = "CPUExecutionProvider"
    meta["replay_validation"] = dict(
        rollout_sha256=fingerprint(rollout),
        model_sha256=meta["files"]["policy.onnx"],
        reference_sha256=meta["files"]["reference.npz"],
        reference_clip=meta["reference_clip"],
        scope="Replay input binding only; simulation behavior did not pass",
    )
    atomic_json(output / "manifest.json", meta)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "holomotion.scripts.deployment.prepare_r1_replay",
            "--bundle",
            str(output),
            "--rollout",
            str(rollout),
            "--output",
            str(output / "preflight_replay.npz"),
        ],
        check=True,
    )
    actor = OfflineActor(output)
    cp = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False,
        pickle_module=numpy_pickle,
    )
    policy = Policy(
        meta["obs_dim"], meta["goal_dim"], hist=meta["history"], num_j=26
    ).eval()
    policy.load_state_dict(cp["pi"], strict=True)
    with np.load(output / "preflight_replay.npz", allow_pickle=False) as data:
        replay = {name: data[name].copy() for name in data.files}
    expected, maximum = [], 0.0
    with torch.no_grad():
        for index, state in enumerate(replay["states"]):
            target = actor.step(state)
            action = policy(
                torch.from_numpy(actor.history)[None],
                torch.from_numpy(actor.goals[index : index + 1]),
            ).numpy()[0]
            native = (
                np.asarray(meta["default_joint_pos"])
                + np.asarray(meta["action_scale"]) * action
            )
            maximum = max(maximum, float(np.max(abs(native - target))))
            expected.append(native)
    if not np.isfinite(expected).all() or maximum > 2e-4:
        raise RuntimeError(f"Full-clip numerical precision failed: {maximum}")
    replay["targets"] = np.asarray(expected)
    np.savez_compressed(output / "preflight_replay.npz", **replay)
    precision = dict(
        passed=True,
        frames=len(expected),
        maximum_pd_target_error_rad=maximum,
        threshold_rad=2e-4,
        native_runtime=f"PyTorch CPU FP32 {torch.__version__}",
        export_runtime=f"ONNX Runtime CPU FP32 {ort.__version__}",
        scope="Identical physical replay inputs; this is not a behavior gate",
    )
    atomic_json(output / "numerical_precision.json", precision)
    failures = json.loads(evaluation.read_text())
    if failures.get("dual_engine_passed") is not False:
        raise ValueError("Expected the recorded failed final-model evaluation")
    atomic_json(output / "simulation_evaluation_failed.json", failures)
    atomic_json(output / "user_request.json", user)
    meta["numerical_precision_passed"] = True
    meta["deployment_status"] = "user_requested_experimental_trial"
    # A transfer may reset the update clock. Report the checkpoint's own
    # counter without inventing a cumulative lineage for another task.
    meta["training_final_stage_actor_updates"] = cp["schedule"][
        "actor_updates"
    ]
    for name in (
        "preflight_replay.npz",
        "numerical_precision.json",
        "simulation_evaluation_failed.json",
        "user_request.json",
    ):
        meta["files"][name] = fingerprint(output / name)
    atomic_json(output / "manifest.json", meta)
    authorization = dict(
        schema="r1_operator_started_trial_v1",
        robot="r1",
        scope="operator_started_trial",
        acknowledged_simulation_failure=True,
        reference_clip=meta["reference_clip"],
        checkpoint_sha256=meta["source_checkpoint_sha256"],
        model_sha256=meta["files"]["policy.onnx"],
        reference_sha256=meta["files"]["reference.npz"],
        manifest_sha256=fingerprint(output / "manifest.json"),
        user_request=user["user_request"],
        requested_at=user["requested_at"],
        agent_may_start_robot_without_fresh_confirmation=False,
    )
    path = output / "experiment_authorization.json"
    atomic_json(path, authorization)
    qualification(output, meta, path)
    checked = validate(
        output,
        output / "preflight_replay.npz",
        1,
        experimental_authorization=path,
    )
    atomic_json(output / "host_no_action_preflight.json", checked)
    return dict(
        bundle=str(output),
        reference_clip=meta["reference_clip"],
        model_sha256=meta["files"]["policy.onnx"],
        frames=len(expected),
        numerical_precision=precision,
        host_preflight=checked,
        simulation_passed=False,
        robot_actions=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source-bundle",
        "training",
        "physical-rollout",
        "evaluation",
        "user-request",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = prepare(
        args.source_bundle,
        args.training,
        args.physical_rollout,
        args.evaluation,
        args.user_request,
        args.output,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
