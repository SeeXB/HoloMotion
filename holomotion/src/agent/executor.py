"""Compute a fixed-shape actor-only penalty for GPU graph replay."""

import torch

from holomotion.scripts.weave_hoi.lift.transfer import (
    RECIPE,
    correction_mask,
)
from holomotion.src.agent.policy import (
    CONDITIONS,
    LANES,
    ORIGINS,
    SKILLS,
    SLOTS,
    SOURCES,
    parse_group,
)


class Executor:
    def __init__(self, receiver, device, seed):
        self.receiver = receiver
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(
            seed + 99371 + (receiver == "co")
        )
        self.lane = torch.zeros(SLOTS, dtype=torch.long, device=device)
        self.weights = torch.zeros(SLOTS, 380, device=device)
        self.accept = torch.zeros_like(self.weights)
        self.labels = torch.zeros(SLOTS, 380, 15, device=device)
        self.channel = torch.zeros(SLOTS, 15, device=device)
        self.kind = torch.zeros(SLOTS, len(SKILLS), device=device)
        self.bounds = torch.zeros(SLOTS, 3, 3, device=device)
        self.stats = torch.zeros(SLOTS, 6, dtype=torch.float64, device=device)
        self.rules = []
        self.table = torch.zeros(SLOTS, 380, device=device)

    @torch.no_grad()
    def compile(self, rules, peer):
        self.rules = [
            r for r in rules if r.direction.endswith("_to_" + self.receiver)
        ]
        if len(self.rules) > SLOTS:
            raise ValueError("Slot capacity exceeded")
        lane = torch.zeros(SLOTS, dtype=torch.long)
        weights = torch.zeros(SLOTS, 380)
        prob = torch.zeros_like(weights)
        labels = torch.zeros_like(self.labels)
        chan = torch.zeros(SLOTS, 15)
        kind = torch.zeros(SLOTS, len(SKILLS))
        bounds = torch.zeros(SLOTS, 3, 3)
        coverage = torch.zeros_like(self.table)
        for i, r in enumerate(self.rules):
            donor, s, o, p, source_lane, k = parse_group(r.group_id)
            lane[i] = LANES[self.receiver].index(r.target)
            base = peer[
                SOURCES.index(s),
                ORIGINS.index(o),
                :,
                LANES[donor].index(source_lane),
            ]
            negative = k == "negative"
            n = base[:, 2 if negative else 1]
            dst = labels[i]
            if negative:
                dst[:, :6].copy_(base[:, 18:24] / n[:, None].clamp_min(1e-6))
            else:
                dst.copy_(base[:, 3:18] / n[:, None].clamp_min(1e-6))
            coverage[i].copy_(n > 0)
            j = SKILLS.index(r.skill)
            lo, hi = (
                (0, 3),
                (3, 6),
                (6, 12),
                (12, 13),
                (13, 14),
                (14, 15),
                (3, 6),
                (0, 6),
            )[j]
            chan[i, lo:hi] = 1
            kind[i, j] = 1
            a, b = r.frame_range
            scale = (
                RECIPE["negative"]
                if negative
                else RECIPE["grip"]
                if j in (3, 4)
                else RECIPE["radius"]
                if j == 5
                else RECIPE["positive"]
            )
            weights[i, a : b + 1] = scale * r.weight_multiplier
            prob[i, a : b + 1] = r.accept_probability
            for nidx, c in enumerate(r.conditions):
                bounds[i, nidx] = torch.tensor(
                    [
                        CONDITIONS.index(c.field),
                        ("gt", "ge", "lt", "le").index(c.op) + 1,
                        c.value,
                    ]
                )
        self.lane.copy_(lane)
        self.weights.copy_(weights)
        self.accept.copy_(prob)
        self.labels.copy_(labels)
        self.channel.copy_(chan)
        self.kind.copy_(kind)
        self.bounds.copy_(bounds)
        self.table.copy_(coverage)

    def draw(self, shape):
        # Advance only our own generator, outside a CUDA graph. 'loss' accepts
        # Replay reads an independent draw on each call.
        return torch.rand(
            (*shape, SLOTS), device=self.device, generator=self.rng
        )

    def loss(self, transition, t, survival, draw):
        feat, projected, active, touch, metrics, consecutive = transition
        x = feat.index_select(2, self.lane)
        value = projected.index_select(2, self.lane)
        mask = active.index_select(2, self.lane)
        held = touch.index_select(2, self.lane)
        stable = consecutive.index_select(2, self.lane)
        gate = metrics[..., None, :].expand(-1, -1, SLOTS, -1)
        conditions = torch.cat(
            (
                gate,
                x[..., 14:15] * 2,
                x[..., 13:14] * 5,
                held[..., None],
                x[..., 3:6].norm(dim=-1, keepdim=True) * 20,
            ),
            -1,
        ).detach()
        index, op, b = self.bounds.unbind(-1)
        tested = conditions.gather(-1, index.long().expand(*t.shape, -1, -1))
        ok = (
            (op == 0)
            | ((op == 1) & (tested > b))
            | ((op == 2) & (tested >= b))
            | ((op == 3) & (tested < b))
            | ((op == 4) & (tested <= b))
        ).all(-1)
        ok &= ~(((index == 6) & (op != 0)).any(-1) & ~stable)
        label = self.labels.permute(1, 0, 2)[t]
        w = self.weights.t()[t]
        prob = self.accept.t()[t]
        coverage = self.table.t()[t] > 0
        radius = self.kind[:, 5]
        slip = self.kind[:, 6]
        failure = self.kind[:, 7]
        motion = self.kind[:, 0] + self.kind[:, 1] + self.kind[:, 2]
        # Match only the selected feature. The velocity target is the V9
        # reference-axis velocity lead, not a prediction of another actor.
        diff = (x - label) * self.channel
        dist = diff.norm(dim=-1)
        better = (label * self.channel).norm(dim=-1) + 0.05 < (
            x.detach() * self.channel
        ).norm(dim=-1)
        approach = (motion + slip) * better * dist
        pressure = (
            label[..., 13]
            - x[..., 13]
            - RECIPE["tolerance_n"] / RECIPE["saturation_n"]
        ).relu()
        contact_gap = (label[..., 12] - x[..., 12]).relu()
        weak = (~held) | (x[..., 3:6].detach().norm(dim=-1) > 1)
        loose = (
            x[..., 14] - label[..., 14] - RECIPE["radius_slack"]
        ).relu() * weak
        align = (value * label[..., :6]).sum(-1).relu()
        correction = correction_mask(
            feat[..., :6], active, touch
        ).index_select(2, self.lane)
        fail_gap = align * correction
        force_gap = contact_gap * self.kind[:, 3] + pressure * self.kind[:, 4]
        gap = approach + loose * radius + fail_gap * failure
        huber = torch.where(gap < 1, 0.5 * gap.square(), gap - 0.5)
        cost = huber + force_gap.square()
        grasp = active[..., 1:].any(-1, keepdim=True)
        gain = 1 + (RECIPE["held_box_gain"] - 1) * grasp * (self.lane == 0)
        eligible = (
            mask
            & coverage
            & (w > 0)
            & ((slip == 0) | stable)
            & ((self.kind[:, 2] == 0) | grasp)
        )
        applied = eligible & ok & (draw < prob)
        factor = applied * w * gain * survival[..., None]
        loss = cost * factor
        with torch.no_grad():
            # Exact pre-reduction L2 slope in the selected feature space. This
            # differs from the actor parameter gradient through the rollout.
            slope = (
                gap.clamp(max=1)
                * torch.where(failure.bool(), label[..., :6].norm(dim=-1), 1.0)
                + 2 * force_gap
            )
            live = survival[..., None]
            batch = torch.stack(
                (
                    eligible * live,
                    (eligible & ok) * live,
                    applied * live,
                    (loss > 0) * live,
                    loss,
                    slope * factor,
                ),
                -1,
            ).sum((0, 1))
            self.stats.add_(batch)
        return loss.sum(-1).mean(0)

    def flush(self):
        out = []
        for rule, row in zip(self.rules, self.stats.tolist(), strict=False):
            n, ok, accepted, activated, loss, slope = row
            out.append(
                dict(
                    rule=rule.model_dump(),
                    exposed=n,
                    condition_met=ok,
                    accepted=accepted,
                    active=activated,
                    loss_sum=loss,
                    feature_slope_sum=slope,
                    trigger_rate=activated / n if n else 0.0,
                )
            )
        self.stats.zero_()
        return out
