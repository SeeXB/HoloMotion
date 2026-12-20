"""Paired physical starts and full-clip scoring."""

import json
import math

import torch

from holomotion.scripts.weave_hoi.lift.dynamics import contact, rows
from holomotion.scripts.weave_hoi.lift.reference import LENGTH, NAME
from holomotion.scripts.weave_hoi.lift.task import matrix
from holomotion.src.env.reference_tracking.rotations import so3_log

EVAL_SEED = 1729
REASONS = (
    "pelvis",
    "pelvis_tilt",
    "limb_height",
    "box_position",
    "box_tilt",
    "lost_contact",
)


def perturbations(c, n):
    rng = torch.Generator(device="cpu").manual_seed(EVAL_SEED)

    def uniform(radius, *dims):
        return (torch.rand(n, *dims, generator=rng) * 2 - 1).to(
            c.device
        ) * radius

    return dict(
        box=uniform(0.01, 2),
        pos=uniform(0.02, c.agents, 2),
        yaw=uniform(math.radians(3), c.agents),
        q=uniform(0.02, c.agents, 53),
    )


@torch.no_grad()
def evaluate(env, agent, path, tick, *, policy_step=None):
    c = env.clip
    n = env.n
    env.reset(env.ids, torch.zeros_like(env.frame), perturbations(c, n))
    s = env.state()
    trace = [s[0].clone()]
    alive = torch.ones(n, dtype=torch.bool, device=c.device)
    supported = torch.zeros_like(alive)
    released = torch.zeros_like(alive)
    lost = env.frame.new_zeros(n, c.agents)
    reasons = env.frame.new_zeros(len(REASONS))
    lengths = env.frame.clone()
    errors = s.new_zeros(n, 3)
    peak = s[:, 2].clone()
    for frame in range(1, LENGTH):
        if policy_step is None:
            obs = agent.task.observe(s, env.frame, env.last_action)
            s = env.step(agent.command(env.frame, agent.actor(obs)))
        else:
            s = policy_step(s)
        if not torch.isfinite(s).all():
            raise FloatingPointError("Evaluation state diverged")
        trace.append(s[0].clone())
        flags, lost = agent.task.failed(s, env.frame, lost)
        reasons += (flags & alive[:, None]).sum(0)
        lengths += alive
        peak = torch.where(alive, torch.maximum(peak, s[:, 2]), peak)
        err = (s[:, :3] - c.box[frame, :3]).norm(dim=-1)
        raw = (s[:, :3] - c.raw_box[frame, :3]).norm(dim=-1)
        angle = so3_log(
            matrix(s).transpose(-1, -2) @ matrix(c.box[frame])
        ).norm(dim=-1)
        errors += (
            torch.stack((err * 100, raw * 100, torch.rad2deg(angle)), -1)
            * alive[:, None]
        )
        alive &= ~flags.any(-1)
        touch = contact(rows(s))
        # Require evidence of an airborne grasp by all participants and
        # a return to the floor followed by release near the reference end.
        clearance = (
            s[:, 2]
            - (matrix(s)[:, 2, :].abs() * s.new_tensor(c.size)).sum(-1) * 0.5
        )
        supported |= alive & (clearance > 0.05) & touch.all(-1).all(-1)
        if frame >= LENGTH - 10:
            released |= alive & (clearance < 0.05) & ~touch.any(-1).any(-1)
        if frame % 8 == 0 and not alive.any():
            break
    success = alive & supported & released
    cm, raw_cm, deg = (errors / lengths.clamp_min(1)[:, None]).mean(0).tolist()
    result = dict(
        motion=NAME,
        update=tick,
        n=n,
        seed=EVAL_SEED,
        agents=c.agents,
        sr=int(success.sum()) / n,
        weave_sr=int(alive.sum()) / n,
        successes=int(success.sum()),
        supported=int(supported.sum()),
        released=int(released.sum()),
        mean_peak_m=float(peak.mean()),
        mean_last_frame=float(lengths.float().mean()),
        mean_cm=cm,
        raw_cm=raw_cm,
        mean_deg=deg,
        failures=dict(zip(REASONS, reasons.tolist(), strict=True)),
    )
    path.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            trace=torch.stack(trace)[: int(lengths[0]) + 1].cpu(),
            sizes=c.size,
            success=success.cpu(),
            frames=lengths.cpu(),
            index=0,
            ref=c.box.cpu(),
        ),
        path / f"trace_{tick:05d}.pt",
    )
    target = path / f"eval_{tick:05d}.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(target)
    print("PHYSICS_EVAL", result, flush=True)
    return result


def sweep(env, agent, path):
    from holomotion.scripts.weave_hoi.lift.learner import SAVE, UPDATES

    for tick in range(SAVE, UPDATES + 1, SAVE):
        if (path / f"eval_{tick:05d}.json").exists():
            continue
        data = torch.load(
            path / f"checkpoint_{tick:05d}.pt",
            map_location=env.device,
            weights_only=True,
        )
        if data["update"] != tick or data["meta"] != env.clip.diagnostics:
            raise ValueError("Mismatched checkpoint")
        agent.actor.load_state_dict(data["model"]["actor"])
        evaluate(env, agent, path, tick)
