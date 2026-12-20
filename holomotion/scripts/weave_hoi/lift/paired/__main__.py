"""Run the two-G1 WEAVE task using HoloMotion's SuperMimic trainer."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch

from holomotion.scripts.weave_hoi.lift.native import (
    check_storage,
    config,
    storage_options,
)
from holomotion.scripts.weave_hoi.lift.paired.task import (
    PairedLift,
)
from holomotion.scripts.weave_hoi.lift.proxy import connect
from holomotion.scripts.weave_hoi.lift.reference import NAME
from holomotion.scripts.weave_hoi.lift.scene import launch
from holomotion.src.algo.supermimic import training
from holomotion.src.utils.artifacts import atomic_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--joint",
        type=Path,
        help="Rendezvous file shared with the native solo worker",
    )
    parser.add_argument(
        "--resume", type=Path, help="Full co-lift checkpoint with replay"
    )
    parser.add_argument(
        "--shared-world",
        action="store_true",
        help="Share G1 dynamics and contacts with a symmetric box update",
    )
    parser.add_argument(
        "--grasp-dynamics",
        action="store_true",
        help="Use box-relative hand velocity and log-scaled forces",
    )
    parser.add_argument(
        "--grounded-grasp",
        action="store_true",
        help="Favor pre-grasp resets and track upward hand slip",
    )
    parser.add_argument(
        "--wrist-yaw-preview",
        action="store_true",
        help="Include both wrist yaw axes in the five-step PD preview",
    )
    parser.add_argument(
        "--wrist-pitch-preview",
        action="store_true",
        help="Include both wrist pitch axes in the five-step PD preview",
    )
    parser.add_argument("--rolling-replay", action="store_true")
    parser.add_argument(
        "--replay-staging",
        type=Path,
        help="Temporary volume for the second copy during rolling saves",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--print-config", action="store_true")
    storage_options(parser)
    opts = parser.parse_args(argv)
    if opts.smoke and opts.resume:
        parser.error("Smoke runs use a fresh abbreviated schedule")
    cfg = config(
        opts.output,
        opts.device,
        opts.smoke,
        resume=opts.resume,
        max_vector_steps=opts.max_vector_steps,
    )
    check_storage(opts, parser)
    if opts.replay_staging:
        if not opts.rolling_replay or not opts.replay_staging.is_dir():
            parser.error(
                "--replay-staging needs --rolling-replay and a directory"
            )
    task = PairedLift(
        joint=bool(opts.joint),
        rolling_replay=opts.rolling_replay,
        replay_staging=opts.replay_staging,
        replay_dir=opts.replay_dir,
        shared_world=opts.shared_world,
        grasp_dynamics=opts.grasp_dynamics,
        grounded_grasp=opts.grounded_grasp,
        wrist_pitch_preview=opts.wrist_pitch_preview,
        wrist_yaw_preview=opts.wrist_yaw_preview,
    )
    if opts.print_config:
        print(
            json.dumps(
                dict(
                    motion=NAME,
                    agents=task.agents,
                    joint=task.joint,
                    architecture=task.architecture,
                    grounded_grasp=task.grounded_grasp,
                    wrist_pitch_preview=task.wrist_pitch_preview,
                    wrist_yaw_preview=task.wrist_yaw_preview,
                    rolling_replay=opts.rolling_replay,
                    replay_staging=opts.replay_staging,
                    replay_dir=opts.replay_dir,
                    config=asdict(cfg),
                ),
                default=str,
                indent=2,
            )
        )
        return
    if os.environ.get("HOLOMOTION_XMIMIC_JAX") == "1":
        parser.error("The WEAVE task requires the PyTorch learner")
    cfg.output.mkdir(exist_ok=True, parents=True)
    app = launch(cfg.device)
    try:
        if opts.joint:
            opts.joint.parent.mkdir(exist_ok=True, parents=True)
            connect(opts.joint, task.agents)
        report = training.run(cfg, task=task)
        atomic_json(cfg.output / "summary.json", report)
        print("Completed", report["clock"], flush=True)
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        from isaaclab.sim import SimulationContext

        sim = SimulationContext.instance()
        if sim is not None:
            sim.clear_all_callbacks()
            SimulationContext.clear_instance()
        app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
