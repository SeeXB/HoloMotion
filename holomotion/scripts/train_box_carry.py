"""Train or exercise independent R1 lifting policies in Isaac Lab."""

import argparse
import json
import math
import traceback
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from holomotion.src.algo.cross_scale.exchange import EXPERIMENTS
from holomotion.src.env.box_carrying.config import CarryConfig

ROOT = Path(__file__).resolve().parents[2]


def _populations(args, cache_dir, checkpoint):
    from easydict import EasyDict
    from hydra import compose, initialize_config_dir
    from isaaclab.sim import (
        CollisionPropertiesCfg,
        CuboidCfg,
        SimulationCfg,
        SimulationContext,
    )
    from omegaconf import OmegaConf

    from holomotion.src.env.box_carrying.env import BoxCarryEnv

    with initialize_config_dir(
        config_dir=str(ROOT / "holomotion/config"), version_base=None
    ):
        config = compose(
            config_name="training/motion_tracking/r1_scripted_tracking_v0_1"
        )
    robot = EasyDict(OmegaConf.to_container(config.robot, resolve=False))
    robot.asset.urdf_file = str(ROOT / robot.asset.urdf_file)
    robot.asset.usd_cache_root = str(cache_dir)
    configs = []
    for label, agent_count in (("SoloCarry", 1), ("CoCarry", 2)):
        if args.task not in ("both", "solo" if agent_count == 1 else "co"):
            continue
        if args.evaluate:
            cfg = CarryConfig(**checkpoint["tasks"][label]["config"])
            cfg = replace(cfg, num_envs=args.num_envs)
            if args.seed is not None:
                cfg = replace(cfg, seed=args.seed + agent_count - 1)
        else:
            cfg = CarryConfig(
                args.num_envs, agent_count, args.seed + agent_count - 1
            )
        if args.episode_seconds is not None:
            cfg = replace(cfg, episode_seconds=args.episode_seconds)
        configs.append((label, cfg))
    primary = configs[0][1]
    sim = SimulationContext(
        SimulationCfg(device=args.device, dt=primary.physics_dt)
    )
    width = primary.env_spacing * math.ceil(math.sqrt(primary.num_envs))
    floor = CuboidCfg(
        size=(4 * width + 40, 4 * width + 40, 0.2),
        collision_props=CollisionPropertiesCfg(),
    )
    floor.func("/World/Ground", floor, translation=(0.0, 0.0, -0.1))
    tasks = [
        BoxCarryEnv(
            sim,
            robot,
            cfg,
            label,
            0.0 if label == "SoloCarry" else 2 * width + 4.0,
        )
        for label, cfg in configs
    ]
    sim.reset()
    for task in tasks:
        task.initialize()
    return sim, tasks


def _smoke(sim, tasks, steps):
    from holomotion.src.env.box_carrying.env import step_populations

    targets = [torch.zeros_like(task.actions) for task in tasks]
    first = [task.observe() for task in tasks]
    # Scripted PhysX checks identified lift poses that hold a level box.
    # The learner does not use these poses or their trajectories.
    arm_poses = {
        1: ((-0.873, 0.448, -0.056, 0.152),),
        2: ((-0.937, 0.313, -0.051, -0.297), (-0.948, 0.143, -0.005, -0.233)),
    }
    final_targets = []
    for task, target in zip(tasks, targets, strict=True):
        final = target.clone()
        pose = final.new_tensor(arm_poses[task.cfg.num_agents])
        for side, mirror in (("left", 1), ("right", -1)):
            for joint_index, (joint, sign) in enumerate(
                (
                    ("shoulder_pitch", 1),
                    ("elbow", 1),
                    ("wrist_roll", mirror),
                    ("shoulder_roll", mirror),
                )
            ):
                idx = task.dof_names.index(f"{side}_{joint}_joint")
                final[..., idx] = sign * pose[:, joint_index]
        final_targets.append(final)
    samples = []
    for step in range(steps):
        frac = min(step * tasks[0].cfg.control_dt / 0.96, 1.0)
        gain = 0.5 * (1.0 - math.cos(math.pi * frac))
        samples.append(
            step_populations(
                sim, tasks, [gain * target for target in final_targets]
            )
        )

    for idx, (task, initial) in enumerate(zip(tasks, first, strict=True)):
        trace = [batch[idx] for batch in samples]
        for field in ("actor", "critic", "object_features", "palm_in_box"):
            for sample in trace:
                if not torch.isfinite(
                    getattr(sample.observation, field)
                ).all():
                    raise RuntimeError(
                        f"{task.label} produced non-finite {field}"
                    )
        if any(sample.metrics["invalid"].any() for sample in trace):
            raise RuntimeError(
                f"{task.label} produced an invalid physics state"
            )
        last = trace[-1].observation
        assert last.actor.shape[:2] == (task.cfg.num_envs, task.cfg.num_agents)
        assert last.critic.shape[0] == task.cfg.num_envs
        palm_motion = (
            (last.palm_in_box - initial.palm_in_box).abs().max().item()
        )
        if palm_motion < 0.001:
            raise RuntimeError(f"{task.label} hands did not move")
        min_height = torch.stack(
            [sample.metrics["min_robot_height"] for sample in trace]
        )
        print(
            json.dumps(
                {
                    "task": task.label,
                    "actor_shape": list(last.actor.shape),
                    "critic_shape": list(last.critic.shape),
                    "max_lift_m": max(
                        sample.metrics["lift_m"].max().item()
                        for sample in trace
                    ),
                    "peak_wrist_box_force_n": torch.stack(
                        [sample.observation.support_force for sample in trace]
                    )
                    .amax(dim=(0, 1))
                    .tolist(),
                    "min_robot_height_m": min_height.min().item(),
                    "initial_palm_in_box_m": initial.palm_in_box[0].tolist(),
                    "peak_palm_z_in_box_m": torch.stack(
                        [
                            sample.observation.palm_in_box[..., 2]
                            for sample in trace
                        ]
                    )
                    .amax(dim=(0, 1))
                    .tolist(),
                    "box_stable_successes": torch.stack(
                        [sample.outcome.success for sample in trace]
                    )
                    .any(dim=0)
                    .sum()
                    .item(),
                    "max_hold_steps": torch.stack(
                        [sample.outcome.held_steps for sample in trace]
                    )
                    .amax(dim=0)
                    .tolist(),
                    "final_lift_m": trace[-1].metrics["lift_m"].tolist(),
                    "final_support_force_n": last.support_force.tolist(),
                    "final_box_tilt_rad": trace[-1]
                    .metrics["box_tilt_rad"]
                    .tolist(),
                }
            ),
            flush=True,
        )

        env_id = torch.tensor([0], device=task.device)
        saved = task.progress.clone()
        task.reset(env_id)
        assert task.progress[0] == 0
        torch.testing.assert_close(task.progress[1:], saved[1:])
    print("R1_CARRY_SMOKE_OK", flush=True)


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", choices=("solo", "co", "both"), default="both"
    )
    parser.add_argument(
        "--num-envs", type=int, default=4, help="Parallel worlds per task"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--episode-seconds", type=float)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=150)
    parser.add_argument(
        "--experiment", choices=sorted(EXPERIMENTS), default="cbpc"
    )
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--transfer-weight", type=float, default=0.05)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=16)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.smoke_steps < 1:
        parser.error("--smoke-steps must be positive")
    exp = EXPERIMENTS[args.experiment]
    if not args.smoke:
        if (
            min(
                args.updates,
                args.horizon,
                args.epochs,
                args.batches,
                args.eval_episodes,
            )
            < 1
        ):
            parser.error(
                "Training counts and evaluation episodes must be positive"
            )
        if (
            args.eval_every < 0
            or not math.isfinite(args.transfer_weight)
            or args.transfer_weight <= 0
        ):
            parser.error("Evaluation interval or transfer coefficient invalid")
        if args.evaluate and not args.checkpoint:
            parser.error("--evaluate requires --checkpoint")
        if not args.evaluate:
            if args.output is None:
                parser.error("Training requires --output")
            if exp.independent and args.task == "both":
                parser.error(
                    "Run B1 separately with --task solo and --task co"
                )
            if exp.directions and args.task != "both":
                parser.error("Experience exchange requires --task both")
            if exp.frozen_solo and (args.task != "co" or not args.checkpoint):
                parser.error("B5 needs --task co and a SoloCarry checkpoint")
            if args.checkpoint and not exp.frozen_solo:
                parser.error(
                    "--checkpoint is for evaluation or the B5 frozen actor"
                )
            if any(
                (args.output / name).exists()
                for name in ("metrics.jsonl", "checkpoint.pt")
            ):
                parser.error("Output already has training results")
            args.output.mkdir(parents=True, exist_ok=True)
    if args.num_envs < 1:
        parser.error("Expected at least one environment")
    if args.episode_seconds is not None and (
        not math.isfinite(args.episode_seconds) or args.episode_seconds < 0.02
    ):
        parser.error("An episode must last at least one control step")
    checkpoint = (
        torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        if args.checkpoint
        else None
    )
    if args.evaluate:
        labels = {
            "solo": {"SoloCarry"},
            "co": {"CoCarry"},
            "both": {"SoloCarry", "CoCarry"},
        }
        if not labels[args.task] <= checkpoint["tasks"].keys():
            parser.error("The checkpoint lacks a requested task")
        args.experiment = checkpoint["experiment"]
    elif args.seed is None:
        args.seed = 0
    if exp.frozen_solo and not args.evaluate and not args.smoke:
        if (
            checkpoint["experiment"] != "b1"
            or "SoloCarry" not in checkpoint["tasks"]
        ):
            parser.error("B5 requires a B1 SoloCarry checkpoint")
    app = AppLauncher(args).app
    sim = None
    try:
        torch.manual_seed(
            checkpoint["seed"] if args.seed is None else args.seed
        )
        with TemporaryDirectory(prefix="holomotion-box-carry-usd-") as cache:
            sim, tasks = _populations(args, cache, checkpoint)
            if args.smoke:
                _smoke(sim, tasks, args.smoke_steps)
            else:
                from holomotion.src.algo.cross_scale.coordinator import run

                run(sim, tasks, args, checkpoint)
    except Exception:
        traceback.print_exc()
        app.app.post_quit(1)
        raise
    finally:
        if sim is not None:
            sim.clear_all_callbacks()
            sim.clear_instance()
        app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
