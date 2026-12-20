"""Preflight on reserved physical interventions and learner copies."""

import hashlib
import json
import statistics
from pathlib import Path
from time import perf_counter

import torch

from holomotion.scripts.weave_hoi.lift.collect import H
from holomotion.scripts.weave_hoi.lift.dynamics import Dynamics, validate
from holomotion.scripts.weave_hoi.lift.learner import ENVIRONMENTS, Learner
from holomotion.scripts.weave_hoi.lift.reference import ROBOT
from holomotion.scripts.weave_hoi.lift.weave_rewards import (
    CONFIG,
    MDP,
    SURFACE,
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(path):
    root = Path(__file__).parent
    files = [
        root / name
        for name in (
            "reference.py",
            "retarget.py",
            "scene.py",
            "collect.py",
            "dynamics.py",
            "learner.py",
            "task.py",
            "kinematics.py",
            "weave_rewards.py",
            "physics_rewards.py",
            "proxy.py",
            "accelerate.py",
            "replay.py",
            "runner.py",
            "gate.py",
        )
    ]
    pinned = [
        CONFIG,
        SURFACE,
        ROBOT,
        MDP / "rewards.py",
        MDP / "commands.py",
        MDP / "geometry.py",
        MDP.parent / "env_cfg.py",
    ]
    return {p.name: digest(p) for p in [*files, *pinned, path / "dynamics.pt"]}


def load_model(path, c):
    state = torch.load(
        path / "dynamics.pt", map_location=c.device, weights_only=True
    )
    if state["meta"] != c.diagnostics:
        raise RuntimeError("Mismatched robot, geometry or reference")
    net = Dynamics(c.agents).to(c.device)
    net.load_state_dict(state["state"])
    return net, state["stats"]


def require_both(run):
    for task in ("solo", "co"):
        path = run / task
        certificate = json.loads((path / "qualified.json").read_text())
        if (
            not certificate["passed"]
            or signature(path) != certificate["signature"]
        ):
            raise RuntimeError(
                f"Both tasks must pass. Run qualify for {task}."
            )


def qualify(path, c):
    torch.manual_seed(572)
    torch.cuda.set_device(c.device)
    torch.set_float32_matmul_precision("high")
    net, held = load_model(path, c)
    data = torch.load(
        path / ("extra.pt" if (path / "extra.pt").is_file() else "phys.pt"),
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if data["meta"] != c.diagnostics:
        raise ValueError("Mismatched collection")
    audit = [
        (s.to(c.device), a.to(c.device), t.to(c.device), ms, i)
        for s, a, t, ms, i in data["audit"]
    ]
    scores = validate(net, audit)
    print("AUDIT", scores, flush=True)
    new_scores = None
    if (path / "extend.pt").is_file():
        extended = torch.load(
            path / "extend.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        if extended["meta"] != c.diagnostics:
            raise ValueError("Extended audit mismatched the scene")
        new_scores = validate(
            net,
            [
                (s.to(c.device), a.to(c.device), t.to(c.device), ms, i)
                for s, a, t, ms, i in extended["audit"]
            ],
        )
        print("NEW_AUDIT", new_scores, flush=True)
    learner = Learner(c, net)
    s, a, t, *_ = data["train"][0]
    if len(t) != ENVIRONMENTS:
        raise ValueError("This experiment requires 4096 environments")
    s = s[:, 0].to(c.device)
    t = t.to(c.device)
    lost = torch.zeros(len(t), c.agents, dtype=torch.long, device=c.device)
    times = []
    grads = []
    for _ in range(9):
        torch.cuda.synchronize()
        start = perf_counter()
        loss, grad = learner.imagined(s, t, c.command[t], lost)
        torch.cuda.synchronize()
        times.append((perf_counter() - start) * 1000)
        grads.append(float(grad))
    ms = statistics.median(times[2:])
    # The extra collection may have overlapped fitting. Time against the
    # initial isolated collection, without GPU contention.
    initial = torch.load(
        path / "phys.pt", map_location="cpu", mmap=True, weights_only=True
    )
    phys = statistics.median(x[3] for x in initial["train"]) * H
    ok = (
        scores["passes_dynamics"]
        and (new_scores is None or new_scores["passes_dynamics"])
        and held["passes_dynamics"]
        and ms < phys
        and min(grads) > 0
    )
    result = dict(
        passed=ok,
        signature=signature(path),
        audit=scores,
        additional_audit=new_scores,
        validation=held,
        min_actor_gradient=min(grads),
        imagined_update_ms=ms,
        physical_steps_ms=phys,
        horizon=H,
        environments=ENVIRONMENTS,
        device=c.device,
    )
    (path / "qualified.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    print(
        "QUALIFIED",
        ok,
        "gradient",
        min(grads),
        "imagined ms",
        ms,
        "physical ms",
        phys,
        flush=True,
    )
    if not ok:
        raise RuntimeError("SuperMimic preflight failed")
