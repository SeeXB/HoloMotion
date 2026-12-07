"""Test R1 frame-zero feedback, then resume its complete box motion."""

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

from holomotion.src.utils.artifacts import atomic_json, fingerprint
from holomotion.scripts.evaluation.r1_box_fixture import (
    offset_xy,
    override_box_width,
    yawed_box_quaternion,
)


def evaluate(options, *, launched=None):
    import numpy as np
    import torch

    from holomotion.scripts.training.export_supermimic import (
        select_reference_manifest,
    )
    from holomotion.src.deployment.supermimic_r1 import OfflineActor
    from holomotion.src.env.reference_tracking.box import (
        LiftMeter,
        bottom_clearance,
    )
    from holomotion.src.env.reference_tracking.isaac_backend import (
        IsaacTrackingBackend,
    )
    from holomotion.src.env.reference_tracking.mdp import flatten_state
    from holomotion.src.env.reference_tracking.r1_box_contract import (
        use_evaluation_box,
    )
    from holomotion.src.env.reference_tracking.task import load_task

    torch.manual_seed(options.seed)
    torch.set_num_threads(4)
    torch.cuda.set_device(options.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    actor = OfflineActor(options.bundle)
    model, motion, mdp = load_task(
        robot_urdf=options.robot_urdf,
        manifest=select_reference_manifest(
            options.manifest,
            actor.config.get("reference_clip"),
            options.output / "reference_selection",
        ),
        output=options.output,
        device=options.device,
        profile=options.profile,
    )
    profile = use_evaluation_box(motion)
    np.testing.assert_allclose(
        motion.box["size_m"], actor.config["box"]["size_m"], atol=1e-8
    )
    np.testing.assert_allclose(
        motion.goal(
            torch.arange(motion.num_frames, device=options.device),
            options.goal_frames,
        )
        .cpu()
        .numpy(),
        actor.goals,
        atol=1e-5,
        rtol=1e-5,
    )
    override_box_width(motion, profile, getattr(options, "box_width_m", None))
    # Box reset only. Keep all robot references and goals byte-identical.
    first = motion.clip_start
    fixture_offset = offset_xy(
        motion.root_R[first[0], :2, 0].cpu().numpy(),
        options.toward_robot_m,
        getattr(options, "box_lateral_m", 0.0),
    )
    motion.box_p = motion.box_p.clone()
    motion.box_p[first, :2] += torch.as_tensor(
        fixture_offset,
        device=options.device,
        dtype=motion.box_p.dtype,
    )
    profile["box_center_xy_unchanged"] = bool(np.all(fixture_offset == 0))
    profile["fixture_offset_world_xy_m"] = fixture_offset.tolist()
    profile["initial_box_center_m"] = motion.box_p[first].cpu().tolist()
    yaw = getattr(options, "box_yaw_deg", 0.0)
    if yaw != 0:
        motion.box_quat = motion.box_quat.clone()
        for frame in first:
            motion.box_quat[frame] = torch.as_tensor(
                yawed_box_quaternion(
                    motion.box_quat[frame].cpu().numpy(), yaw
                ),
                device=options.device,
                dtype=motion.box_quat.dtype,
            )
        profile["box_orientation_unchanged"] = False
    profile["initial_box_quaternion_wxyz"] = (
        motion.box_quat[first].cpu().tolist()
    )
    profile["initial_box_yaw_offset_deg"] = yaw
    env = IsaacTrackingBackend(
        model,
        motion,
        mdp,
        1,
        device=options.device,
        evaluation=True,
        capture_graph=False,
        robot_urdf=options.robot_urdf,
        cache_dir=options.output / "isaac_usd",
    )
    ids = torch.zeros(1, dtype=torch.long, device=options.device)
    results = []
    thresholds = dict(
        maximum_height_error_m=0.05,
        maximum_tilt_deg=10.0,
        maximum_horizontal_drift_m=0.05,
        final_window_speed_p95_m_s=0.1,
    )

    def dense_state(state):
        p, rotation, v, angular, q, qd = state
        flat = flatten_state(state)[0].cpu().numpy()
        dense = np.zeros(65)
        dense[3:7] = flat[3:7]
        dense[7:33] = flat[13:39]
        dense[36:39] = (
            (rotation.transpose(-1, -2) @ angular[..., None])[0, :, 0]
            .cpu()
            .numpy()
        )
        dense[39:65] = flat[39:65]
        return dense

    with torch.no_grad():
        for seconds in options.hold_seconds:
            env.done_eval.zero_()
            env.failed_eval.zero_()
            env.reset(ids, motion.clip_start)
            actor.frame, actor.history = 0, None
            actor.previous[:] = 0
            start_state = env.state()
            start_p = start_state[0][0].cpu().numpy()
            trace = {
                key: []
                for key in (
                    "next_state",
                    "action",
                    "box_state",
                    "reference_frame",
                    "holding",
                    "terminated",
                )
            }
            root_samples = []
            failed = False

            def record(state, holding, terminated, trace=trace):
                trace["next_state"].append(flatten_state(state)[0].cpu())
                trace["action"].append(
                    torch.from_numpy(actor.applied_action.copy())
                )
                trace["box_state"].append(
                    torch.cat(
                        (
                            env.box.data.root_pos_w - env.origins,
                            env.box.data.root_quat_w,
                        ),
                        -1,
                    )[0].cpu()
                )
                trace["reference_frame"].append(int(env.f[0]))
                trace["holding"].append(holding)
                trace["terminated"].append(terminated)

            hold_steps = round(seconds / 0.02)
            for step in range(hold_steps):
                target = actor.step(dense_state(env.state()), advance=False)
                env.ctrl.copy_(
                    torch.as_tensor(target, device=options.device)[None]
                )
                env._advance()
                state = env.state()
                if not env._physical_state_valid(state):
                    raise FloatingPointError("Invalid standing physics state")
                env.a_prev.copy_(
                    torch.from_numpy(actor.applied_action).to(options.device)[
                        None
                    ]
                )
                failed = bool(mdp.termination(state, motion.clip_start)[0])
                record(state, True, failed)
                p, rotation, v = state[:3]
                root_samples.append(
                    [
                        *p[0].cpu().tolist(),
                        math.degrees(
                            math.acos(float(rotation[0, 2, 2].clamp(-1, 1)))
                        ),
                        float(v[0].norm()),
                    ]
                )
                if (step + 1) % 500 == 0 or failed:
                    print(
                        json.dumps(
                            dict(
                                hold_requested_s=seconds,
                                hold_elapsed_s=(step + 1) * 0.02,
                                failed=failed,
                            )
                        ),
                        flush=True,
                    )
                if failed:
                    break
            metrics = dict(
                requested_s=seconds,
                executed_s=len(root_samples) * 0.02,
                failed=failed,
            )
            if root_samples:
                values = np.asarray(root_samples)
                metrics.update(
                    maximum_height_error_m=float(
                        abs(values[:, 2] - start_p[2]).max()
                    ),
                    maximum_tilt_deg=float(values[:, 3].max()),
                    maximum_horizontal_drift_m=float(
                        np.linalg.norm(
                            values[:, :2] - start_p[:2], axis=1
                        ).max()
                    ),
                    final_window_speed_p95_m_s=float(
                        np.percentile(values[-500:, 4], 95)
                    ),
                    final_root_position_m=values[-1, :3].tolist(),
                )
                metrics["stable"] = not failed and all(
                    metrics[key] <= limit for key, limit in thresholds.items()
                )
            else:
                metrics["stable"] = not failed
            lift = LiftMeter(1, options.device)
            played_steps = 0
            if not failed:
                for _ in range(len(actor.goals) - 1):
                    if actor.frame != int(env.f[0]):
                        raise ValueError(
                            "Actor and simulator reference clocks diverged"
                        )
                    target = actor.step(dense_state(env.state()))
                    action = torch.from_numpy(actor.applied_action).to(
                        options.device
                    )[None]
                    transition = env.step(action)
                    if actor.compensation is not None:
                        np.testing.assert_allclose(
                            env.ctrl[0].cpu().numpy(),
                            target,
                            atol=2e-6,
                            rtol=1e-6,
                        )
                    state = env.state()
                    failed = bool(transition["term"][0])
                    played_steps += 1
                    lift.update(
                        bottom_clearance(
                            env.box.data.root_pos_w - env.origins,
                            env.box.data.root_quat_w,
                            motion.box["size_m"],
                            vertices=motion.box_vertices,
                        ),
                        torch.ones(1, dtype=torch.bool, device=options.device),
                    )
                    record(state, False, failed)
                    if failed:
                        break
            name = f"hold_{seconds:g}s"
            trace.update(
                {
                    key: torch.stack(value)
                    for key, value in trace.items()
                    if key in {"next_state", "action", "box_state"}
                }
            )
            trace.update(
                control_interval_s=0.02,
                clip_names=motion.names,
                state_convention=(
                    "root XYZ, WXYZ, world linear/angular velocities, "
                    "named robot joints, joint velocities"
                ),
            )
            torch.save(trace, options.output / f"{name}_rollout.pt")
            item = dict(
                name=name,
                standing=metrics,
                playback=dict(
                    planned_steps=len(actor.goals) - 1,
                    executed_steps=played_steps,
                    failed=failed,
                    box_lift=lift.report(
                        torch.tensor([failed], device=options.device)
                    )[0],
                ),
                trace=f"{name}_rollout.pt",
            )
            results.append(item)
            atomic_json(options.output / "partial_results.json", results)
            print(json.dumps(item), flush=True)
    return dict(
        scope="Nominal Isaac PhysX frame-zero hold then full ONNX motion",
        kinematic_compensation=actor.config.get("kinematic_compensation"),
        artifact_sha256=actor.config["files"]["policy.onnx"],
        checkpoint_sha256=actor.config["source_checkpoint_sha256"],
        startup=actor.config["startup"],
        standing_thresholds=thresholds,
        trials=results,
        box_profile=profile,
        toward_robot_m=options.toward_robot_m,
        box_lateral_m=getattr(options, "box_lateral_m", 0.0),
        box_yaw_deg=yaw,
        reset_noise=False,
        observation_noise=False,
        domain_randomization=False,
        real_robot_actions=False,
        physics_status=env.status_summary(),
        elapsed_s=time.monotonic() - launched,
    )


def main():
    from holomotion.src.algo.supermimic.runtime import _supervise

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path)
    parser.add_argument("--box-lateral-m", type=float, default=0.0)
    parser.add_argument("--box-yaw-deg", type=float, default=0.0)
    parser.add_argument("--box-width-m", type=float)
    parser.add_argument(
        "--hold-seconds", nargs="+", type=float, default=[0, 10, 60]
    )
    parser.add_argument(
        "--toward-robot-m", type=float, default=0.08018163964151884
    )
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory")
    if any(not math.isfinite(v) or v < 0 for v in args.hold_seconds):
        parser.error("Hold durations must be finite and nonnegative")
    spec = json.loads((args.training / "specification.json").read_text())
    root = Path(__file__).resolve().parents[3]
    for name, digest in spec["source_sha256"].items():
        if (
            "/env/reference_tracking/" in name
            and fingerprint(root / name) != digest
        ):
            raise ValueError(
                f"Simulation source differs from training: {name}"
            )
    for name, digest in spec["input_sha256"].items():
        if fingerprint(Path(name)) != digest:
            raise ValueError(f"Training input changed: {name}")
    options = SimpleNamespace(
        **{
            **spec["arguments"],
            "physics_backend": "isaac_physx",
            "output": args.output.resolve(),
            "bundle": args.bundle.resolve(),
            "manifest": args.reference_manifest
            or Path(spec["arguments"]["manifest"]),
            "robot_urdf": Path(spec["arguments"]["robot_urdf"]),
            "hold_seconds": args.hold_seconds,
            "toward_robot_m": args.toward_robot_m,
            "box_lateral_m": args.box_lateral_m,
            "box_yaw_deg": args.box_yaw_deg,
            "box_width_m": args.box_width_m,
        }
    )
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(
        args.output / "experiment.json",
        dict(
            arguments={
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            runtime_root=str(root),
            experiment_source_sha256=fingerprint(Path(__file__)),
            deployment_actor_sha256=fingerprint(
                root / "holomotion/src/deployment/supermimic_r1.py"
            ),
            original_physics_source_verified=True,
        ),
    )
    print(
        json.dumps(_supervise(options, training_operation=evaluate), indent=2)
    )


if __name__ == "__main__":
    main()
