"""Exact SuperMimic update budgets and recent PhysX state replay."""

from dataclasses import dataclass

import torch

from holomotion.scripts.weave_hoi.lift.collect import H
from holomotion.scripts.weave_hoi.lift.learner import (
    ENVIRONMENTS,
    MONITOR,
    REPLAY_STEPS,
    ROLLOUT,
    UPDATES,
    UTD,
)
from holomotion.scripts.weave_hoi.lift.reference import LENGTH, WINDOW
from holomotion.src.algo.supermimic.schedule import (
    ScheduleConfig,
    UpdateSchedule,
)


@dataclass(frozen=True)
class Block:
    tick: int
    steps: int
    updates: int
    collected: int
    rounds: int

    @property
    def imagined(self):
        # The local PPO/MAPPO pass occupies one policy update.
        return self.updates - 1


def blocks():
    """Group native per-step credits into contiguous on-policy rollouts.

    The world is pretrained and qualified offline. An update interval ends
    exactly on the 400-update monitor, including checkpoint/evaluation ticks.
    Fold a short tail into the last rollout to keep proxy windows intact.
    """
    schedule = UpdateSchedule(
        ScheduleConfig(
            physical_envs=ENVIRONMENTS,
            actor_batch_size=ENVIRONMENTS,
            imagination_horizon=H,
            world_batch_size=2048,
            world_window_length=H,
            world_batches_per_update=1,
            actor_updates_per_vector_step=UTD,
            world_updates_per_vector_step=UTD,
            warmup_vector_steps=0,
        )
    )
    period = MONITOR / schedule.actor_rate
    if period.denominator != 1 or UPDATES % MONITOR:
        raise ValueError("Monitor boundaries must be integral")
    rounds = 0
    interval = int(period)
    while schedule.actor_updates < UPDATES:
        remaining = interval - schedule.vector_steps % interval
        steps = remaining if remaining < ROLLOUT + WINDOW else ROLLOUT
        before = schedule.actor_updates
        for _ in range(steps):
            world, actor = schedule.advance()
            for _ in range(world):
                schedule.complete_world()
            for _ in range(actor):
                schedule.complete_actor()
        rounds += 1
        yield Block(
            schedule.actor_updates,
            steps,
            schedule.actor_updates - before,
            schedule.vector_steps,
            rounds,
        )


class Replay:
    """Only physical states supply PPO or proxy labels."""

    def __init__(self, capacity=REPLAY_STEPS):
        self.capacity = capacity
        self.cursor = 0
        self.size = 0
        self.data = {}

    @torch.no_grad()
    def append(self, batch):
        n = len(batch["t"])
        if n > self.capacity:
            raise ValueError("Rollout does not fit in replay")
        if not self.data:
            for k in ("s", "t", "prev", "lost", "action", "done"):
                x = batch[k]
                self.data[k] = x.new_empty((self.capacity, *x.shape[1:]))
        end = min(self.capacity - self.cursor, n)
        for k, x in self.data.items():
            x[self.cursor : self.cursor + end].copy_(batch[k][:end])
            if end < n:
                x[: n - end].copy_(batch[k][end:])
        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def mark_reset(self):
        if self.size:
            self.data["done"][(self.cursor - 1) % self.capacity].fill_(True)

    def last(self, count):
        t = self.data["t"]
        return (
            torch.arange(count, device=t.device) + self.cursor - count
        ) % self.capacity

    def starts(self, count):
        t = self.data["t"]
        # Before wrapping, occupied rows are exactly [0, size).
        valid = t[: self.size] < LENGTH - H
        if not valid.any():
            raise RuntimeError("No valid imagination starts")
        ix = torch.multinomial(
            valid.flatten().float(), count, replacement=True
        )
        i, j = ix // t.shape[1], ix % t.shape[1]
        return tuple(self.data[k][i, j] for k in ("s", "t", "prev", "lost"))

    def windows(self, count):
        """Use adjacent states from the same episode for targets."""
        if self.size <= H:
            raise ValueError("Insufficient replay")
        done = self.data["done"]
        order = self.last(self.size)
        valid = ~done[order[:-1]].unfold(0, H, 1).any(-1)
        if not valid.any():
            raise RuntimeError("No uninterrupted real dynamics windows")
        ix = torch.multinomial(
            valid.flatten().float(), count, replacement=True
        )
        i, j = ix // done.shape[1], ix % done.shape[1]
        times = order[i[:, None] + torch.arange(H + 1, device=done.device)]
        return self.data["s"][times, j[:, None]], self.data["action"][
            times[:, :-1], j[:, None]
        ]
