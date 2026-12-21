"""Run a fresh process for each frozen Actor and disturbance batch."""

import hashlib
import subprocess
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

from holomotion.src.agent.io import digest, read, write

SEEDS = (1729, 31021, 58037)


def dispatch(root):
    from holomotion.src.agent.run import ROLES, isolated

    info = read(root / "run.json")
    assert info["mode"] == "formal" and read(root / "training_done.json")
    engine = root / "engine"
    for seed in (*SEEDS, info["config"]["first_holdout_seed"]):
        procs = {}
        for name in ROLES:
            p = root / "cold" / str(seed) / name
            if read(p / "audit.json"):
                continue
            p.mkdir(exist_ok=True, parents=True)
            cmd = [
                "taskset",
                "-c",
                "24-31" if name == "solo" else "16-23",
                sys.executable,
                "-u",
                # Allow cleanup fixes without changing the frozen engine.
                # Its modules remain first on PYTHONPATH.
                "-P",
                str(Path(__file__).resolve()),
                str(root),
                name,
                str(seed),
            ]
            with (p / "evaluation.log").open("ab") as out:
                procs[name] = subprocess.Popen(
                    cmd,
                    cwd=engine,
                    env=isolated(engine),
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
        codes = {n: proc.wait() for n, proc in procs.items()}
        for role in ROLES:
            report = read(root / "cold" / str(seed) / role / "audit.json")
            if not report or codes.get(role, 0):
                raise RuntimeError(f"Cold eval failed {role} {seed}")
            print(
                "COLD",
                seed,
                role,
                report["successes"],
                report["n"],
                flush=True,
            )


def evaluate_one(root, name, seed):
    import torch

    from holomotion.scripts.weave_hoi.lift import evaluation
    from holomotion.scripts.weave_hoi.lift.native import Clip, config
    from holomotion.scripts.weave_hoi.lift.paired.task import FacingMDP
    from holomotion.scripts.weave_hoi.lift.scene import Physics, launch
    from holomotion.scripts.weave_hoi.lift.supermimic import (
        LiftMDP,
        PreviewActor,
    )
    from holomotion.src.algo.supermimic import networks
    from holomotion.src.utils.artifacts import fingerprint

    folder = root / name
    path = root / "cold" / str(seed) / name
    ck = folder / "checkpoint_step_0010000.pt"
    saved = torch.load(ck, mmap=True, weights_only=False, map_location="cpu")
    spec = saved["specification"]
    assert (
        saved["schedule"]["vector_steps"] == 10000
        and spec["contact_transfer"]["mode"] == "formal"
    )
    for fname, h in spec["input_sha256"].items():
        assert fingerprint(Path(fname)) == h
    for fname, h in spec["source_sha256"].items():
        assert fingerprint(root / "engine" / fname) == h, fname
    assert (
        spec["arguments"]["amp"] == "bf16"
        and spec["arguments"]["num_envs"] == 4096
    )
    device = spec["arguments"]["device"]
    cfg = config(path / "unused_training_output", device)
    app = launch(device)
    try:
        with torch.no_grad():
            torch.set_num_threads(8)
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.manual_seed(cfg.seed)
            networks.AMP_DTYPE = torch.bfloat16
            c = Clip(spec["physics"]["agents"], device)
            mdp = (FacingMDP if name == "co" else LiftMDP)(
                c, c.q.new_tensor(spec["control_offset"])
            )
            assert (
                list(PreviewActor.excluded)
                == spec["actor_preview"]["excluded"]
            )
            assert mdp.drive.scale.tolist() == spec[
                "control_scale"
            ] and digest(c.diagnostics) == digest(spec["reference"])
            actor = PreviewActor(cfg, mdp).to(device)
            actor.load_state_dict(saved["pi"], strict=True)
            actor.eval()
            actor.begin_rollout()
            physics = Physics(c, device, folder / "usd")
            prev = c.q.new_zeros(4096, 41 * mdp.n)
            first = None

            def act(s):
                nonlocal first
                if first is None:
                    first = s.clone()
                f = physics.frame
                obs = mdp.obs((s,), prev, prev[:, :0], f)
                a = actor.rollout_action(obs, mdp.goal(f, cfg.goal_frames))
                prev.copy_(a)
                targets = mdp.drive(a.view(4096, mdp.n, 41))
                return physics.step_targets(c.expand(targets))

            evaluation.EVAL_SEED = seed
            score = evaluation.evaluate(
                physics,
                SimpleNamespace(task=mdp),
                path,
                10000,
                policy_step=act,
            )
            assert score["seed"] == seed and score["n"] == 4096
            write(
                path / "audit.json",
                dict(
                    **score,
                    actor_checkpoint_sha256=fingerprint(ck),
                    initial_sha256=hashlib.sha256(
                        first.cpu().contiguous().numpy().tobytes()
                    ).hexdigest(),
                ),
            )
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        from isaaclab.sim import SimulationContext

        sim = SimulationContext.instance()
        if sim is not None:
            sim.clear_all_callbacks()
            SimulationContext.clear_instance()
        app.close(wait_for_replicator=False)


if __name__ == "__main__":
    evaluate_one(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
