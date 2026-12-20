"""Training-only reset and relative hand tracking for the shared-box task."""

import torch
from torch.nn import functional as F

from holomotion.scripts.weave_hoi.lift.dynamics import points, rows
from holomotion.scripts.weave_hoi.lift.patches import BoxTargets
from holomotion.scripts.weave_hoi.lift.task import matrix
from holomotion.src.algo.supermimic.official_return_sampler import (
    OfficialReturnSampler,
)

RECIPE = dict(
    version="grounded_grasp_v1",
    ramp_steps=[2000, 6000],
    reassign_fraction=0.7,
    clearance_m=0.02,
    lag_tolerance_m=0.04,
    slip_tolerance_m=0.05,
    lag=0.12,
    lag_scale_m=0.05,
    slip=0.08,
    slip_scale_m=0.04,
    drift=0.04,
    drift_scale_m=0.02,
    drift_tolerance_m=0.01,
    drift_frames=4,
)


class ApproachSampler(OfficialReturnSampler):
    """Keep the native return estimator. Redistribute only training resets."""

    FORMAT = "weave_approach_sampler_v1"

    def __init__(self, base, clip, max_step_reward):
        if clip.agents != 2 or base.updates or base.pending_steps:
            raise ValueError("Install on a fresh paired scene")
        super().__init__(
            base.cfg,
            base.bin_count,
            base.frame_count,
            base.num_envs,
            max_step_reward,
            device=clip.device,
            frame_to_bin=base.frame_to_bin,
        )
        # Bins starting during the labelled contact interval can put the
        # box directly in mid-air. Keep some of those for learning to land.
        touch = (clip.contacts > 0).any(-1).nonzero().flatten()
        first, last = touch[0], touch[-1]
        idx = torch.arange(self.bin_count, device=clip.device)
        start = torch.searchsorted(self.frame_to_bin, idx)
        self.grasp = ((start >= first) & (start <= last)).float()
        # The two bins ending at the first grasp bin include the descent.
        approach = (idx <= self.frame_to_bin[first]) & (
            idx >= self.frame_to_bin[first] - 1
        )
        self.approach = approach.float() / approach.sum()

    def _distribution(self):
        w = super()._distribution()
        begin, end = RECIPE["ramp_steps"]
        step = (self.updates + 1) * self.cfg.horizon
        progress = min(1.0, max(0.0, (step - begin) / (end - begin)))
        moved = w * self.grasp * (RECIPE["reassign_fraction"] * progress)
        return w - moved + self.approach * moved.sum()

    def summary(self):
        return dict(super().summary(), grounded_grasp=RECIPE)


class SupportTracking:
    """Actor-only tracking error around a moving, tilting box.

    Retain the reference distance between thumb link and surface. The
    gradient flows through both G1s and through their shared box. No new
    measurement, force target or learned contact site is involved.
    """

    def __init__(self, c, exchange=None):
        if c.agents != 2:
            raise ValueError("Expected a paired clip")
        self.exchange = exchange
        patches = BoxTargets(c)
        self.ids = patches.ids
        rot = patches.rot
        # Coordinates in the actual box frame for both facing G1s.
        self.target = patches.target[:, None] * patches.role[:, None, :]
        self.target_z = c.box[:, None, None, 2] + (
            self.target * rot[:, None, None, 2, :]
        ).sum(-1)
        ref = c.points.index_select(-2, self.ids)
        self.marker = (ref - c.box[:, None, None, :3]) @ rot[:, None]
        clearance = (
            c.box[:, 2]
            - (rot[:, 2].abs() * c.box.new_tensor(c.size)).sum(-1) * 0.5
        )
        self.active = patches.support[:, None, :] & (
            clearance[:, None, None] > RECIPE["clearance_m"]
        )

    def residual(self, s, t):
        z = matrix(s)[..., None, None, 2, :]
        root = s[..., None, None, 2]
        anchor = root + (self.target[t] * z).sum(-1)
        expected = root + (self.marker[t] * z).sum(-1)
        measured = points(rows(s)).index_select(-2, self.ids)[..., 2]
        return self.target_z[t] - anchor, measured - expected

    def __call__(self, start, states, frame, survival, done):
        after = states[0].unflatten(0, survival.shape)
        t = (
            frame[None]
            + torch.arange(1, len(after) + 1, device=frame.device)[:, None]
        )
        lag, slip = self.residual(after, t)
        active = self.active[t]

        def huber(x):
            return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")

        cost = RECIPE["lag"] * huber(
            (lag - RECIPE["lag_tolerance_m"]).relu() / RECIPE["lag_scale_m"]
        )
        cost = cost + RECIPE["slip"] * huber(
            (slip - RECIPE["slip_tolerance_m"]).relu() / RECIPE["slip_scale_m"]
        )
        # Detect growth over 80 ms. Use a detached baseline so the actor
        # cannot reduce this penalty by making an earlier grasp worse.
        k = RECIPE["drift_frames"]
        if len(t) > k:
            drift = (
                slip[k:] - slip[:-k].detach() - RECIPE["drift_tolerance_m"]
            ).relu()
            valid = active.unfold(0, k + 1, 1).all(-1)
            extra = (
                RECIPE["drift"]
                * huber(drift / RECIPE["drift_scale_m"])
                * valid
            )
            cost = torch.cat((cost[:k], cost[k:] + extra), 0)
        loss = ((cost * active).mean((-2, -1)) * survival).mean(0)
        if self.exchange is not None:
            loss = loss + self.exchange(start, states, frame, survival, done)
        return loss
