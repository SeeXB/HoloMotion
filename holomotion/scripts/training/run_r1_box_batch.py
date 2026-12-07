"""Own separate R1 box fine-tunes and qualify deployed FP32 in both engines."""

import argparse
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

from holomotion.src.utils.artifacts import atomic_json, fingerprint


def training_command(
    python, manifest, urdf, checkpoint, output, backend, updates
):
    """Keep the successful 003 training settings explicit in each recipe."""
    return [
        str(python),
        "-m",
        "holomotion.scripts.training.train_supermimic",
        "--manifest",
        str(manifest),
        "--robot-urdf",
        str(urdf),
        "--finetune-from",
        str(checkpoint),
        "--output",
        str(output),
        "--physics-backend",
        backend,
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
        "50" if backend == "isaac_physx" else "500",
        "--lr",
        "0.0002" if backend == "isaac_physx" else "0.0001",
        "--amp",
        "none",
        "--seed",
        "42",
        "--checkpoint-minutes",
        "1",
        "--max-actor-updates",
        str(updates),
        "--max-vector-steps",
        str(4 * updates + 1000),
        "--max-hours",
        "2",
        *(["--no-capture-graph"] if backend == "isaac_physx" else []),
    ]


def validate_item(item):
    manifest = json.loads(Path(item["manifest"]).read_text())
    if manifest["robot"] != "r1" or item["clip"] not in manifest["clips"]:
        raise ValueError("Incorrect R1 deployment clip")
    stance = [
        k for k in manifest["clips"] if k.startswith("r1_official_stance_")
    ]
    if len(stance) != 1 or len(manifest["clips"]) != 2:
        raise ValueError(
            "Require one box motion and one official standing clip"
        )
    training_size = np.asarray(manifest["box"]["size_m"])
    np.testing.assert_allclose(training_size[1:], [0.245, 0.27])
    if (
        not np.isfinite(training_size).all()
        or not 0 < training_size[0] < 0.305
    ):
        raise ValueError("Require the user's narrow training box")
    np.testing.assert_allclose(
        manifest["evaluation_box"]["size_m"], [0.305, 0.245, 0.27]
    )
    np.testing.assert_allclose(manifest["box"]["mass_kg"], 0.1)
    imitation_profiles = {
        "default": dict(weight=4, position_std=0.05, orientation_std=0.2),
        "r1_center_precision_v1": dict(
            weight=4, position_std=0.03, orientation_std=0.1
        ),
    }
    imitation_profile = item.get("imitation_profile", "default")
    if imitation_profile not in imitation_profiles:
        raise ValueError("Unknown wrist imitation profile")
    if manifest["motion_imitation"] != imitation_profiles[imitation_profile]:
        raise ValueError("Wrist imitation recipe changed")
    audit = manifest["provenance"]["upper_side_grasp"]
    if not audit["checks_passed"] or audit["interaction_rewards"]:
        raise ValueError("Unvalidated reference or interaction rewards")
    offset = manifest["provenance"].get("phase_only_palm_offset")
    if offset and (
        not offset["checks_passed"]
        or not offset["non_grasp_frames_exact"]
        or offset["interaction_rewards"]
    ):
        raise ValueError("Unvalidated grasp-only offset")
    if offset and not offset.get("training_grasp_contact_consistent", False):
        raise ValueError(
            "Grasp reference does not match the narrow collision box"
        )
    if offset and offset.get("matched_training_box_to_grasp"):
        np.testing.assert_allclose(
            training_size, offset["training_box_size_m"]
        )
        np.testing.assert_allclose(
            training_size[0] - offset["reference_closed_palm_gap_m"],
            0.004,
            atol=1e-7,
        )
    if not 0 < item["carry_threshold_m"] < item["core_threshold_m"]:
        raise ValueError("Invalid task-specific carry intervals")
    return manifest


class Batch:
    def __init__(self, plan):
        self.plan = plan
        self.root = Path(plan["output"])
        self.runtime = Path(plan["runtime"])
        self.started = time.monotonic()
        self.results = []
        self.environment = os.environ.copy()
        self.environment.update(
            PYTHONUNBUFFERED="1",
            PYTHONFAULTHANDLER="1",
            HOLOMOTION_ORT_THREADS="1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )

    def step(self, directory, phase, command, dependencies=()):
        environment = self.environment.copy()
        if phase.startswith("video_"):
            environment.setdefault("MUJOCO_GL", "osmesa")
        else:
            # Loading Mesa before Triton's native extension can crash this
            # runtime. Physics/inference do not create a rendering context.
            environment.pop("MUJOCO_GL", None)
        environment["PYTHONPATH"] = os.pathsep.join(
            map(str, [self.runtime, *dependencies])
        )
        atomic_json(
            directory / "status.json",
            dict(
                status="running",
                phase=phase,
                command=command,
                elapsed_s=time.monotonic() - self.started,
                robot_actions=False,
            ),
        )
        print(json.dumps(dict(clip=directory.name, phase=phase)), flush=True)
        with (directory / f"{phase}.log").open("w") as log:
            subprocess.run(
                command,
                cwd=self.runtime,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    def module(self, name, *args):
        return [
            self.plan["isaac_python"],
            "-m",
            f"holomotion.scripts.{name}",
            *map(str, args),
        ]

    def assess(self, directory, phase, rollout, item, kinematics):
        output = directory / f"{phase}.json"
        self.step(
            directory,
            phase,
            self.module(
                "evaluation.assess_r1_box_stability",
                "--rollout",
                rollout,
                "--manifest",
                item["manifest"],
                "--clip",
                item["clip"],
                "--output",
                output,
                "--kinematics",
                kinematics,
                "--reference-carry-clearance-m",
                item["carry_threshold_m"],
                "--core-reference-clearance-m",
                item["core_threshold_m"],
                *(
                    ["--maximum-core-tilt-deg", item["maximum_core_tilt_deg"]]
                    if "maximum_core_tilt_deg" in item
                    else []
                ),
            ),
        )
        return json.loads(output.read_text())

    def qualify(self, directory, training, item):
        # The user requests the final model only, without checkpoint selection.
        checkpoints = [training / "checkpoint_final.pt"]
        seen, candidates = set(), []
        for checkpoint in checkpoints:
            digest = fingerprint(checkpoint)
            if digest in seen:
                continue
            seen.add(digest)
            tag = checkpoint.stem.removeprefix("checkpoint_")
            preview = directory / f"preview_{tag}"
            bundle = preview / "bundle"
            native = preview / "mujoco"
            isaac = preview / "isaac"
            self.step(
                directory,
                f"export_{tag}",
                self.module(
                    "training.export_supermimic",
                    "--checkpoint",
                    checkpoint,
                    "--output",
                    bundle,
                    "--clip",
                    item["clip"],
                ),
                [self.plan["ort_board"]],
            )
            self.step(
                directory,
                f"mujoco_{tag}",
                self.module(
                    "evaluation.evaluate_r1_mujoco",
                    "--training",
                    training,
                    "--bundle",
                    bundle,
                    "--output",
                    native,
                    "--timestep",
                    ".002",
                    "--iterations",
                    "50",
                    "--motor-mode",
                    "explicit_torque",
                    "--toward-robot-m",
                    str(item.get("toward_robot_m", 0)),
                    "--box-lateral-m",
                    str(item.get("box_lateral_m", 0)),
                ),
                [self.plan["ort_board"], self.plan["native_mujoco"]],
            )
            native_gate = self.assess(
                directory,
                f"mujoco_gate_{tag}",
                native / "rollout_mujoco.pt",
                item,
                native / "scene/scene.xml",
            )
            if (
                checkpoint.name == "checkpoint_final.pt"
                or native_gate["passed"]
            ):
                self.render(
                    directory,
                    f"video_mujoco_{tag}",
                    native / "rollout_mujoco.pt",
                    native / "scene/scene.xml",
                    native / "physical_rollout.mp4",
                    item,
                    "MuJoCo",
                )
            record = dict(
                checkpoint=str(checkpoint),
                checkpoint_sha256=digest,
                bundle=str(bundle),
                mujoco=native_gate,
            )
            candidates.append(record)
            atomic_json(directory / "candidates.json", candidates)
            self.step(
                directory,
                f"isaac_{tag}",
                self.module(
                    "evaluation.evaluate_r1_standing_hold",
                    "--training",
                    training,
                    "--bundle",
                    bundle,
                    "--output",
                    isaac,
                    "--hold-seconds",
                    "0",
                    "10",
                    "60",
                    "--toward-robot-m",
                    str(item.get("toward_robot_m", 0)),
                    "--box-lateral-m",
                    str(item.get("box_lateral_m", 0)),
                ),
                [self.plan["ort_board"]],
            )
            hold = json.loads((isaac / "report.json").read_text())
            gates = []
            for trial in hold["trials"]:
                gates.append(
                    self.assess(
                        directory,
                        f"isaac_gate_{tag}_{trial['name']}",
                        isaac / trial["trace"],
                        item,
                        native / "scene/scene.xml",
                    )
                )
            record.update(
                isaac=gates, standing=[t["standing"] for t in hold["trials"]]
            )
            self.render(
                directory,
                f"video_isaac_{tag}",
                isaac / "hold_0s_rollout.pt",
                native / "scene/scene.xml",
                isaac / "physical_rollout.mp4",
                item,
                "Isaac PhysX",
            )
            atomic_json(directory / "candidates.json", candidates)
            if (
                native_gate["passed"]
                and all(g["passed"] for g in gates)
                and all(t["standing"]["stable"] for t in hold["trials"])
            ):
                return dict(
                    passed=True,
                    selected=record,
                    robot_actions=False,
                    real_robot_validated=False,
                )
        return dict(
            passed=False,
            candidates=candidates,
            robot_actions=False,
            real_robot_validated=False,
        )

    def render(self, directory, phase, trace, scene, output, item, physics):
        self.step(
            directory,
            phase,
            self.module(
                "evaluation.render_r1_physical_trace",
                "--trace",
                trace,
                "--scene",
                scene,
                "--robot-urdf",
                self.plan["robot_urdf"],
                "--output",
                output,
                "--clip",
                item["clip"],
                "--physics",
                physics,
            ),
        )

    def run_item(self, item):
        validate_item(item)
        directory = self.root / item["clip"]
        directory.mkdir()
        isaac_training = directory / "isaac_training"
        mujoco_training = directory / "mujoco_training"
        isaac = training_command(
            self.plan["isaac_python"],
            item["manifest"],
            self.plan["robot_urdf"],
            item["checkpoint"],
            isaac_training,
            "isaac_physx",
            self.plan["isaac_updates"],
        )
        warp = training_command(
            self.plan["warp_python"],
            item["manifest"],
            self.plan["robot_urdf"],
            isaac_training / "checkpoint_final.pt",
            mujoco_training,
            "mujoco_warp",
            self.plan["mujoco_updates"],
        )
        atomic_json(
            directory / "recipe.json",
            {
                **item,
                "commands": dict(isaac=isaac, mujoco=warp),
                "parent_cumulative_actor_updates": item.get(
                    "parent_cumulative_actor_updates", 20000
                ),
                "additional_isaac_updates": self.plan["isaac_updates"],
                "additional_mujoco_updates": self.plan["mujoco_updates"],
                "interaction_rewards": False,
                "robot_actions": False,
            },
        )
        for phase, command, dependencies in (
            ("isaac", isaac, []),
            ("mujoco", warp, [self.plan["warp_dependencies"]]),
        ):
            preflight = [
                *command,
                "--output",
                str(directory / f"{phase}_preflight"),
                "--preflight-only",
                "--num-envs",
                "2",
                "--warmup-steps",
                "4",
                "--no-compile",
            ]
            self.step(directory, f"{phase}_preflight", preflight, dependencies)
            self.step(directory, f"{phase}_training", command, dependencies)
            summary = json.loads(
                (directory / f"{phase}_training/report.json").read_text()
            )
            if (
                summary["clock"]["actor_updates"]
                < self.plan[f"{phase}_updates"]
            ):
                raise RuntimeError(
                    "Training ended before the requested update count"
                )
        qualification = self.qualify(directory, mujoco_training, item)
        atomic_json(directory / "qualification.json", qualification)
        result = dict(
            clip=item["clip"],
            status="qualified"
            if qualification["passed"]
            else "needs_more_training",
            qualification=str(directory / "qualification.json"),
            robot_actions=False,
        )
        atomic_json(directory / "status.json", result)
        return result

    def run(self):
        if self.root.exists():
            raise ValueError("Choose a new batch output directory")
        for path, digest in self.plan["input_sha256"].items():
            if fingerprint(Path(path)) != digest:
                raise ValueError(f"Batch input changed: {path}")
        for item in self.plan["items"]:
            validate_item(item)
        self.root.mkdir(parents=True)
        atomic_json(self.root / "plan.json", self.plan)
        for item in self.plan["items"]:
            atomic_json(
                self.root / "status.json",
                dict(
                    status="running", clip=item["clip"], completed=self.results
                ),
            )
            try:
                result = self.run_item(item)
            except Exception:
                result = dict(
                    clip=item["clip"],
                    status="failed",
                    error=traceback.format_exc(),
                    robot_actions=False,
                )
                atomic_json(self.root / item["clip"] / "failure.json", result)
                atomic_json(self.root / item["clip"] / "status.json", result)
            self.results.append(result)
        status = (
            "qualified"
            if all(r["status"] == "qualified" for r in self.results)
            else "needs_attention"
        )
        atomic_json(
            self.root / "status.json",
            dict(
                status=status,
                results=self.results,
                elapsed_s=time.monotonic() - self.started,
                robot_actions=False,
            ),
        )
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    if Batch(json.loads(args.plan.read_text())).run() != "qualified":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
