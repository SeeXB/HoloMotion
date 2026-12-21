"""Connect the V11 exchange to the archived V9 training loop."""

import dataclasses
import json
import os
import sys
from pathlib import Path

import torch

from holomotion.scripts.weave_hoi.lift.native import Lift, config
from holomotion.scripts.weave_hoi.lift.paired.task import PairedLift
from holomotion.scripts.weave_hoi.lift.proxy import connect
from holomotion.scripts.weave_hoi.lift.scene import launch
from holomotion.src.agent.coordinator import Transfer
from holomotion.src.agent.io import digest, read, write
from holomotion.src.algo.supermimic import training


class Adapt:
    @classmethod
    def sources(cls, repository):
        here = Path(__file__).resolve().parent
        return [
            *super().sources(repository),
            *sorted(here.glob("*.py")),
            *sorted(here.glob("*.yaml")),
            *sorted(here.glob("prompts/*.md")),
        ]

    def prepare(self, args, reproducibility, hashes):
        obj = super().prepare(args, reproducibility, hashes)
        env = obj["env"]
        mdp = obj["mdp"]
        spec = obj["specification"]
        role = "co" if self.agents == 2 else "solo"
        saved = read(Path(role + "_baseline.json"))
        for k in (
            "actor_preview",
            "reference",
            "actor_frame",
            "paired_world",
            "control_offset",
            "control_scale",
            "input_sha256",
            "generated_model_sha256",
        ):
            if digest(saved.get(k)) != digest(spec.get(k)):
                raise ValueError("V9 mismatch " + k)
        self.exchange = env.exchange = mdp.exchange = Transfer(
            mdp.c, args.output.parent
        )
        spec["agent_config"] = self.exchange.cfg
        spec["contact_transfer"] = dict(
            version="v11_qwen",
            base=spec["contact_transfer"],
            mode=self.exchange.run["mode"],
            config_digest=digest(self.exchange.cfg),
        )
        return obj


class Solo(Adapt, Lift):
    pass


class Co(Adapt, PairedLift):
    pass


def run(root, role, action):
    if not Path(training.__file__).is_relative_to(root / "engine"):
        raise RuntimeError("Unpinned engine")
    assert not any(
        os.environ.get(k)
        for k in ("LLM_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY")
    )
    details = read(root / "run.json")
    smoke = details["mode"] != "formal"
    resume = (
        root / details["resume_folder"] / role / "checkpoint_recovery.pt"
        if action == "resume"
        else None
    )
    dev = "cuda:0" if role == "solo" else "cuda:1"
    args = config(root / role, dev, smoke, resume=resume)
    args = dataclasses.replace(args, max_vector_steps=details["steps"])
    if smoke:
        args = dataclasses.replace(
            args,
            evaluate_steps=details["steps"] + 1,
            checkpoint_steps=details["steps"],
            skip_evaluation=True,
            buffer_steps=max(128, details["steps"]),
        )
        # Keep the full 4096 x 24 policy batch and all V9 compiler options.
    saved = read(Path(role + "_baseline.json"))["arguments"]
    raw = json.loads(json.dumps(dataclasses.asdict(args), default=str))
    diff = {k: [saved[k], v] for k, v in raw.items() if saved[k] != v}
    if not smoke:
        assert set(diff) <= set(
            "max_vector_steps device output resume".split()
        ), diff
        assert (
            args.num_envs,
            args.pi_batch,
            args.pi_microbatch,
            args.hist,
            args.horizon,
            args.seed,
            args.max_vector_steps,
        ) == (4096, 4096, 4096, 8, 24, 1729, 10000)
        assert (
            args.compile
            and args.training_cuda_graph
            and args.warmstart_models is None
        )
    print("V11_CONFIG", role, details["mode"], diff, flush=True)
    if action == "preflight":
        return
    args.output.mkdir(exist_ok=action == "resume", parents=True)
    write(root / (role + "_config.json"), dict(config=raw, v9_diff=diff))
    task = (
        Solo(1, True, True, Path("/dev/shm"))
        if role == "solo"
        else Co(
            joint=True, rolling_replay=True, replay_staging=Path("/dev/shm")
        )
    )
    app = launch(dev)
    try:
        connect(root / details["rendezvous"], task.agents)
        summary = training.run(args, task=task)
        write(args.output / "summary.json", summary)
        write(
            root / (role + "_done.json"),
            dict(step=task.exchange.step, **task.exchange.summary()),
        )
        print("V11_DONE", role, summary["clock"], flush=True)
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
    run(Path(sys.argv[1]), *sys.argv[2:])
