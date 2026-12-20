"""Build disjoint action-conditioned data from PhysX, with interventions."""

from time import perf_counter

import torch

from holomotion.scripts.weave_hoi.lift.reference import LENGTH, NAME

H = 8


def collect(env, path, rounds=32, seed=9103):
    c = env.clip
    torch.manual_seed(seed)
    n = env.n // 2

    def random(*shape):
        return torch.rand(*shape, device=c.device)

    samples = []
    for i in range(rounds + 4):
        # New initial states and fresh controls in every split. Paired scenes
        # differ only by the test robot's control after the warm-up.
        phase = (145 + random(n) * 181).long()
        phase[: n // 3] = (random(n // 3) * (LENGTH - H - 7)).long()
        phase[n // 3 : n // 2] = (140 + random(n // 2 - n // 3) * 24).long()
        base = phase.repeat(2)
        env.reset(env.ids, base)
        start = perf_counter()
        for _ in range(4):
            env.step(
                c.command[env.frame + 1]
                + 0.025 * torch.randn_like(env.last_action[:n]).repeat(2, 1, 1)
            )
        robot = i % c.agents
        offset = torch.randn_like(env.last_action[:n]) * 0.065
        delta = torch.zeros_like(offset)
        delta[:, robot] = torch.randn_like(delta[:, robot]) * 0.10
        states = [env.paired_intervention() if i >= rounds else env.state()]
        times = env.frame.clone()
        actions = []
        for _ in range(H):
            act = c.command[env.frame + 1] + (
                offset + 0.025 * torch.randn_like(offset)
            ).repeat(2, 1, 1)
            act[n:] += delta
            states.append(env.step(act))
            actions.append(env.last_action)
        torch.cuda.synchronize()
        ms = (perf_counter() - start) * 1000 / (H + 4)
        s = torch.stack(states, 1)
        a = torch.stack(actions, 1)
        if not (torch.isfinite(s).all() and torch.isfinite(a).all()):
            raise FloatingPointError("Invalid simulation transition")
        force = s[:, :, 13:].reshape(*s.shape[:2], c.agents, -1)[..., -12:]
        rate = (force > 1.0).float().mean().item()
        print(
            "COLLECT",
            i,
            round(ms, 2),
            "ms/step",
            "finger",
            round(rate, 4),
            "allHands",
            (force.unflatten(-1, (2, 6)).amax(-1) > 1.0)
            .all(-1)
            .all(-1)
            .sum()
            .item(),
            "intervention mm",
            round(
                (s[:n, -1, :3] - s[n:, -1, :3]).norm(dim=-1).mean().item()
                * 1000,
                3,
            ),
            flush=True,
        )
        samples.append((s.cpu(), a.cpu(), times.cpu(), ms, robot))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            train=samples[:rounds],
            holdout=samples[rounds : rounds + 2],
            audit=samples[rounds + 2 :],
            motion=NAME,
            meta=c.diagnostics,
        ),
        path,
    )
    print("COLLECT_COMPLETE", path, flush=True)
