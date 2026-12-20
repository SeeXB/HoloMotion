"""Physical episodes and online dynamics updates shared by all three arms."""

import json
import os
from time import perf_counter

import torch
import torch.distributed as dist

from holomotion.scripts.weave_hoi.inputs import DT
from holomotion.scripts.weave_hoi.lift.collect import H
from holomotion.scripts.weave_hoi.lift.dynamics import (
    contact,
    points,
    rows,
    validate,
)
from holomotion.scripts.weave_hoi.lift.gate import (
    load_model,
    require_both,
    signature,
)
from holomotion.scripts.weave_hoi.lift.learner import (
    EVAL,
    MONITOR,
    REPLAY_STEPS,
    ROLLOUT,
    SAVE,
    UPDATES,
    UTD,
    Learner,
    logp,
)
from holomotion.scripts.weave_hoi.lift.physics_rewards import PhysicalRewards
from holomotion.scripts.weave_hoi.lift.proxy import connect, supervise
from holomotion.scripts.weave_hoi.lift.reference import LENGTH
from holomotion.scripts.weave_hoi.lift.replay import Replay, blocks
from holomotion.scripts.weave_hoi.lift.weave_rewards import TERMS


def atomic_save(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def sample_frames(n, device):
    t = torch.randint(LENGTH - 1, (n,), device=device)
    # Maintain full-episode starts even with failure-driven shorter resets.
    t[torch.rand(n, device=device) < 0.15] = 0
    return t


@torch.no_grad()
def reset(env):
    env.reset(env.ids, sample_frames(env.n, env.device))
    env.from_start = env.frame == 0
    return env.state(), env.frame.new_zeros((env.n, env.clip.agents))


@torch.no_grad()
def physical(env, agent, initial, steps_to_collect):
    s, lost = initial
    steps = []
    for _ in range(steps_to_collect):
        t = env.frame.clone()
        previous = env.last_action.clone()
        obs = agent.task.observe(s, t, previous)
        mu = agent.actor(obs)
        sigma = agent.actor.std()
        draw = mu + torch.randn_like(mu) * sigma
        after = env.step(agent.command(t, draw))
        action = env.last_action.clone()
        flags, new_lost = agent.task.failed(after, env.frame, lost)
        fail = flags.any(-1)
        done = fail | (env.frame == LENGTH - 1)
        terms = env.rewards(after, env.frame, action, previous)
        reward = (terms * agent.task.rewards.weights).sum(-1) * DT
        steps.append(
            dict(
                s=s,
                t=t,
                from_start=env.from_start.clone(),
                prev=previous,
                lost=lost,
                obs=obs,
                draw=draw,
                action=action,
                logp=logp(draw, mu, sigma),
                value=agent.value(obs),
                reward=reward,
                reward_terms=terms,
                done=done,
                fail=fail,
                after=after,
            )
        )
        ids = env.ids[done]
        env.reset(ids, sample_frames(len(ids), env.device))
        env.from_start[ids] = env.frame[ids] == 0
        s = env.state() if len(ids) else after
        new_lost[ids] = 0
        lost = new_lost
    batch = {k: torch.stack([x[k] for x in steps]) for k in steps[0]}
    batch["bootstrap"] = agent.value(
        agent.task.observe(s, env.frame, env.last_action)
    )
    if not (
        torch.isfinite(batch["after"]).all()
        and torch.isfinite(batch["reward"]).all()
    ):
        raise FloatingPointError("Nonfinite PhysX state or reward")
    return batch, (s, lost)


def windows(b, size):
    # The final transition may terminate. A reset inside a sequence may not.
    valid = ~b["done"].unfold(0, H, 1)[..., :-1].any(-1)
    if not valid.any():
        raise RuntimeError("No uninterrupted real dynamics windows")
    idx = torch.multinomial(valid.flatten().float(), size, replacement=True)
    j = idx % b["s"].shape[1]
    i = idx // b["s"].shape[1]
    step = i[:, None] + torch.arange(H, device=i.device)
    s = torch.cat((b["s"][i, j][:, None], b["after"][step, j[:, None]]), 1)
    return s, b["action"][step, j[:, None]]


class Online:
    def __init__(self, agent, path):
        self.agent = agent
        self.replay = Replay()
        device = agent.c.device
        data = torch.load(
            path / "phys.pt", mmap=True, map_location="cpu", weights_only=True
        )
        self.anchor = [
            torch.cat([x[k] for x in data["train"][:4]]).to(device)
            for k in (0, 1)
        ]
        self.held = [
            (s.to(device), a.to(device), t.to(device), ms, i)
            for s, a, t, ms, i in data["holdout"]
        ]
        self.stable = {
            k: v.detach().clone() for k, v in agent.world.state_dict().items()
        }

    def update(self, b, block):
        agent = self.agent
        device = b["s"].device
        tick = block.tick
        self.replay.append(b)
        # Sample the current policy (including terminal transitions), older
        # physical episodes, and the qualified offline contact distribution.
        n = block.updates
        fresh = windows(b, n * 512)
        old = self.replay.windows(n * 512)
        ix = torch.randint(len(self.anchor[0]), (n, 1024), device=device)
        samples = [
            torch.cat(
                (x.unflatten(0, (n, 512)), y.unflatten(0, (n, 512)), ref[ix]),
                1,
            )
            for x, y, ref in zip(fresh, old, self.anchor, strict=True)
        ]
        loss = torch.stack(
            [agent.fit_world(s, a) for s, a in zip(*samples, strict=True)]
        ).mean()
        if tick % MONITOR == 0:
            score = validate(agent.world, self.held)
            print("MODEL_MONITOR", tick, score, flush=True)
            if score["passes_dynamics"]:
                self.stable = {
                    k: v.detach().clone()
                    for k, v in agent.world.state_dict().items()
                }
            else:
                agent.world.load_state_dict(self.stable)
                agent.world_opt.state.clear()
                print("RESTORED_VALIDATED_WORLD", tick, flush=True)
        return loss


def imagine(agent, replay, count, n):
    inputs = replay.starts(count * n)
    stats = [
        torch.stack(agent.imagined(*args))
        for args in zip(*(x.chunk(count) for x in inputs), strict=True)
    ]
    return torch.stack(stats).mean(0)


def synchronize():
    torch.cuda.synchronize()
    return perf_counter()


def ankle_error(c, batch):
    t = batch["t"] + 1
    mask = t < 140
    d = (
        points(rows(batch["after"]))[..., 13::2, :]
        - c.points[t][..., 13::2, :]
    )
    e = d.norm(dim=-1).mean((-1, -2))
    return float((e * mask).sum() * 100 / mask.sum().clamp_min(1))


def start_metrics(c, batch):
    """Measure noisy training starts without counting random phase resets."""
    origin = batch["from_start"]
    frame = batch["t"] + 1
    end = origin & batch["done"]
    swing = origin & (frame == 20)
    right = points(rows(batch["after"]))[..., 15, :2]
    distance = (right - c.points[0, :, 15, :2]).norm(dim=-1).mean(-1)
    return dict(
        frame_max=int((frame * origin).amax()),
        completed_episodes=int(end.sum()),
        mean_last_frame=float((frame * end).sum() / end.sum().clamp_min(1))
        if end.any()
        else None,
        step_samples=int(swing.sum()),
        right_ankle_xy_cm=float(
            (distance * swing).sum() * 100 / swing.sum().clamp_min(1)
        )
        if swing.any()
        else None,
        reached_grasp_frame=int(
            (origin & ~batch["fail"] & (frame == 148)).sum()
        ),
    )


def cycle(env, agent, online, state, joint, block):
    tick = block.tick
    start = synchronize()
    b, state = physical(env, agent, state, block.steps)
    elapsed = synchronize() - start
    aux = supervise(env.clip, b, joint)
    end_exchange = synchronize()
    losses = agent.ppo(b, aux)
    dyn_loss = online.update(b, block)
    before_imagine = synchronize()
    imagined = imagine(agent, online.replay, block.imagined, env.n)
    end = synchronize()
    event = dict(
        update=tick,
        real_iterations=block.rounds,
        physical_transitions=block.collected * env.n,
        imagined_transitions=(tick - block.rounds) * H * env.n,
        vector_steps=block.collected,
        replay_steps=online.replay.size,
        updates_in_block=block.updates,
        world_updates=tick,
        imagined_updates=tick - block.rounds,
        physical_s=elapsed,
        exchange_s=end_exchange - start - elapsed,
        ppo_wm_s=before_imagine - end_exchange,
        imagine_s=end - before_imagine,
        seconds_per_update=(end - start) / block.updates,
        reward=float(b["reward"].mean()),
        reward_rates=dict(
            zip(
                TERMS,
                (
                    b["reward_terms"].mean((0, 1)) * agent.task.rewards.weights
                ).tolist(),
                strict=True,
            )
        ),
        leg_residual_rms_rad=float(
            (
                b["action"][..., env.leg_ids]
                - env.clip.command[b["t"] + 1][..., env.leg_ids]
            )
            .square()
            .mean()
            .sqrt()
        ),
        approach_ankle_cm=ankle_error(env.clip, b),
        training_from_frame_zero=start_metrics(env.clip, b),
        failure=float(b["fail"].float().mean()),
        peer_fraction=float(aux[-1]) if aux is not None else 0.0,
        contact=float(contact(rows(b["after"])).float().mean()),
        policy=float(losses[0]),
        value=float(losses[1]),
        kl=float(losses[2]),
        plan=float(losses[3]),
        world=float(dyn_loss),
        actor_grad=float(imagined[1]),
    )
    return event, state


def freeze_config(path, args, c):
    return dict(
        reward_recipe="WEAVE/configs/track/train.yaml",
        reward_names=list(TERMS),
        control_dt=DT,
        meta=c.diagnostics,
        seed=0,
        device=args.device,
        task=args.task,
        group=args.group,
        agents=c.agents,
        environments=4096,
        rollout=ROLLOUT,
        utd=UTD,
        replay_steps=REPLAY_STEPS,
        monitor=MONITOR,
        cuda_graph=True,
        horizon=H,
        budget=UPDATES,
        signature=signature(path),
    )


def train(env, args):
    from holomotion.scripts.weave_hoi.lift.evaluation import evaluate, sweep

    if args.mode == "train":
        require_both(args.run)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0)
    path = args.run / args.task
    joint = args.group == "joint"
    out = args.run / args.group / args.task
    world, _ = load_model(path, env.clip)
    agent = Learner(env.clip, world)
    if args.mode == "eval":
        return sweep(env, agent, out)
    online = Online(agent, path)
    config = freeze_config(path, args, env.clip)
    first = 0
    smoke = args.mode == "smoke"
    env.rewards = PhysicalRewards(env, agent.task.rewards)
    env.rewards.verify = smoke
    env.leg_ids = [
        j
        for j in range(29)
        if any(
            token in env.clip.joints[j]
            for token in ("_hip_", "_ankle_", "_knee_")
        )
    ]
    if not smoke:
        out.mkdir(parents=True, exist_ok=True)
        manifest = out / "config.json"
        if manifest.exists() and args.resume is None:
            raise FileExistsError(
                "Experiment exists. Use --resume at a common checkpoint."
            )
        if args.resume is not None:
            data = torch.load(
                out / f"checkpoint_{args.resume:05d}.pt",
                map_location=env.device,
                weights_only=True,
            )
            if data["config"] != config or data["update"] != args.resume:
                raise ValueError("Resume mismatch")
            agent.restore(data["model"])
            online.stable = data["validated_world"]
            first = args.resume
            torch.set_rng_state(data["cpu_rng"].cpu())
            torch.cuda.set_rng_state(data["gpu_rng"].cpu(), device=env.device)
        manifest.write_text(json.dumps(config, indent=2, allow_nan=False))
    if joint:
        if args.rendezvous is None:
            raise ValueError("Joint requires --rendezvous")
        connect(args.rendezvous, env.clip.agents)
    try:
        state = reset(env)
        elapsed = 0.0 if not first else data["training_seconds"]
        last_log = first // 100
        for block in blocks():
            tick = block.tick
            if tick <= first:
                continue
            if smoke and block.rounds > 4:
                break
            event, state = cycle(env, agent, online, state, joint, block)
            elapsed += event["seconds_per_update"] * block.updates
            event["training_seconds"] = elapsed
            line = json.dumps(event, allow_nan=False)
            if tick <= 40 or tick // 100 > last_log or smoke:
                last_log = tick // 100
                print("CYCLE", line, flush=True)
            if smoke:
                if (joint and not 0 < event["peer_fraction"] <= 0.25) or (
                    not joint and event["peer_fraction"]
                ):
                    raise RuntimeError("Unexpected cross-task supervision")
                if (
                    event["actor_grad"] <= 0
                    or event["imagine_s"]
                    >= event["physical_s"] * block.imagined * H / block.steps
                ):
                    raise RuntimeError("No effective SuperMimic acceleration")
                continue
            with (out / "metrics.jsonl").open("a") as stream:
                stream.write(line + "\n")
            if tick % SAVE == 0:
                atomic_save(
                    dict(
                        training_seconds=elapsed,
                        config=config,
                        model=agent.checkpoint(),
                        update=tick,
                        meta=env.clip.diagnostics,
                        validated_world=online.stable,
                        cpu_rng=torch.get_rng_state(),
                        gpu_rng=torch.cuda.get_rng_state(env.device),
                    ),
                    out / f"checkpoint_{tick:05d}.pt",
                )
                print("SAVED", out, tick, flush=True)
            if tick % EVAL == 0:
                online.replay.mark_reset()
                evaluate(env, agent, out, tick)
                state = reset(env)
        if smoke:
            diff = env.rewards.parity_max
            print(
                "WEAVE_PARITY_MAX",
                dict(zip(TERMS, diff.tolist(), strict=True)),
                flush=True,
            )
            if not torch.isfinite(diff).all() or diff.max() > 1e-3:
                raise RuntimeError("WEAVE reward parity failed")
            print("SMOKE_PASSED", args.task, args.group, flush=True)
        else:
            print("TRAIN_COMPLETE", args.task, args.group, flush=True)
    finally:
        if joint:
            dist.destroy_process_group()
