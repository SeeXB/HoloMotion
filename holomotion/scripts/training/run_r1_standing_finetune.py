"""Own a short warm-start run and qualify stationary standing plus box lift."""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from holomotion.src.utils.artifacts import atomic_json, fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--robot-urdf", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--clip", default="sub3_largebox_003")
    parser.add_argument("--parent-cumulative-updates", type=int, default=20000)
    parser.add_argument(
        "--toward-robot-m",
        type=float,
        default=0.08018163964151884,
        help=(
            "Standing evaluation fixture shift; use zero for a reference "
            "already aligned to the fixture"
        ),
    )
    parser.add_argument(
        "--reference-description",
        default="Unchanged 003 + 60-second static official Stance",
    )
    parser.add_argument("--resume-unit", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    training = output / "training"
    bundle = output / "bundle"
    python = sys.executable
    common = [
        python,
        "-m",
        "holomotion.scripts.training.train_supermimic",
        "--manifest",
        str(args.manifest.resolve()),
        "--robot-urdf",
        str(args.robot_urdf.resolve()),
        "--finetune-from",
        str(args.checkpoint.resolve()),
        "--physics-backend",
        "isaac_physx",
        "--num-envs",
        "128",
        "--buffer-steps",
        "500",
        "--horizon",
        "24",
        "--wm-batch",
        "256",
        "--pi-batch",
        "512",
        "--pi-microbatch",
        "128",
        "--wm-batches",
        "10",
        "--world-only-updates",
        "50",
        "--lr",
        "0.0002",
        "--amp",
        "none",
        "--seed",
        "42",
        "--no-capture-graph",
        "--checkpoint-minutes",
        "2",
        "--max-actor-updates",
        str(args.updates),
        "--max-vector-steps",
        str(4 * args.updates + 1000),
        "--max-hours",
        "2",
    ]
    jobs = [
        (
            "preflight",
            [
                *common,
                "--output",
                str(output / "preflight"),
                "--preflight-only",
                "--num-envs",
                "2",
                "--warmup-steps",
                "4",
                "--no-compile",
            ],
        ),
        ("training", [*common, "--output", str(training)]),
        (
            "export",
            [
                python,
                "-m",
                "holomotion.scripts.training.export_supermimic",
                "--checkpoint",
                str(training / "checkpoint_final.pt"),
                "--output",
                str(bundle),
                "--clip",
                args.clip,
            ],
        ),
        (
            "onnx_physics",
            [
                python,
                "-m",
                "holomotion.scripts.evaluation.evaluate_supermimic_onnx",
                "--training",
                str(training),
                "--bundle",
                str(bundle),
                "--output",
                str(output / "onnx_physics"),
            ],
        ),
        (
            "standing_hold",
            [
                python,
                "-m",
                "holomotion.scripts.evaluation.evaluate_r1_standing_hold",
                "--training",
                str(training),
                "--bundle",
                str(bundle),
                "--output",
                str(output / "standing_hold"),
                "--hold-seconds",
                "0",
                "10",
                "60",
                "--toward-robot-m",
                str(args.toward_robot_m),
            ],
        ),
    ]
    recipe = dict(
        runtime=str(args.runtime.resolve()),
        parent_checkpoint_sha256=fingerprint(args.checkpoint),
        parent_cumulative_actor_updates=args.parent_cumulative_updates,
        additional_actor_updates=args.updates,
        reference_mix=args.reference_description,
        inference_target="CPU FP32 ONNX",
        interaction_rewards=False,
        robot_actions=False,
        commands={phase: command for phase, command in jobs},
        thaw_after_success=args.resume_unit,
    )
    if args.dry_run:
        print(json.dumps(recipe, indent=2))
        return
    if (output / "status.json").exists():
        raise ValueError("This fine-tuning pipeline has already started")
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "recipe.json", recipe)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(args.runtime.resolve())
    environment["HOLOMOTION_ORT_THREADS"] = "1"
    environment["PYTHONUNBUFFERED"] = "1"
    started = time.monotonic()
    try:
        for phase, command in jobs:
            atomic_json(
                output / "status.json",
                dict(
                    status="running",
                    phase=phase,
                    additional_actor_updates=args.updates,
                    elapsed_s=time.monotonic() - started,
                    robot_actions=False,
                ),
            )
            with (output / f"{phase}.log").open("w") as log:
                subprocess.run(
                    command,
                    cwd=args.runtime,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        hold = json.loads((output / "standing_hold/report.json").read_text())
        exported = json.loads((bundle / "manifest.json").read_text())
        passed = bool(
            exported["simulation_passed"]
            and exported["exported_simulation_passed"]
            and all(trial["standing"]["stable"] for trial in hold["trials"])
            and all(
                not trial["playback"]["failed"]
                and trial["playback"]["box_lift"]["lifted"]
                for trial in hold["trials"]
            )
        )
        atomic_json(
            output / "qualification.json",
            dict(
                passed=passed,
                stationary_standing_passed=all(
                    t["standing"]["stable"] for t in hold["trials"]
                ),
                trials=hold["trials"],
                bundle=str(bundle),
                robot_actions=False,
            ),
        )
        if passed:
            for unit in args.resume_unit:
                subprocess.run(
                    ["systemctl", "--user", "thaw", unit], check=True
                )
        atomic_json(
            output / "status.json",
            dict(
                status="qualified" if passed else "needs_more_training",
                phase="finished",
                additional_actor_updates=args.updates,
                elapsed_s=time.monotonic() - started,
                robot_actions=False,
                old_jobs_resumed=bool(passed and args.resume_unit),
            ),
        )
    except BaseException:
        atomic_json(
            output / "status.json",
            dict(
                status="failed",
                phase=phase,
                error=traceback.format_exc(),
                elapsed_s=time.monotonic() - started,
                robot_actions=False,
            ),
        )
        raise


if __name__ == "__main__":
    main()
