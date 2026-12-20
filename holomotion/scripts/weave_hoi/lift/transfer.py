"""Frame-aligned, bidirectional transfer from real and imagined transitions."""

import torch
from torch.nn import functional as F

from holomotion.scripts.weave_hoi.inputs import DT
from holomotion.scripts.weave_hoi.lift.dynamics import rows
from holomotion.scripts.weave_hoi.lift.patches import BoxTargets
from holomotion.scripts.weave_hoi.lift.proxy import exchange
from holomotion.scripts.weave_hoi.lift.reference import LENGTH, WINDOW
from holomotion.scripts.weave_hoi.lift.surfaces import MARKERS

RECIPE = dict(
    version="grasp_height_v10",
    markers=list(MARKERS),
    positive=0.02,
    negative=0.015,
    imagined_weight=0.5,
    grip_samples=3,
    minimum_held=2,
    protect_held=True,
    held_box_gain=4.0,
    lead_steps=4,
    grip=0.48,
    saturation_n=5.0,
    tolerance_n=1.0,
    radius=0.04,
    radius_slack=2.0,  # BoxTargets units, 4 cm beyond stable peer grips
    paired_height=0.12,
    height_slack_m=0.02,
    exchange_steps=WINDOW,
)
PHYSX, IMAGINED = range(2)
# Exposure, cost, positive mass/cost/vector, negative mass/direction,
# then stable distance sum, stable mass, stable and unconditional force sums.
FIELDS = (1, 1, 1, 1, 6, 1, 6, 1, 1, 1, 1)


def hand_strength(scene):
    """Each hand's strongest finger reaction, capped at WEAVE saturation."""
    force = rows(scene)[..., -12:].unflatten(-1, (2, 6)).amax(-1)
    return (force / RECIPE["saturation_n"]).clamp(0, 1).flatten(-2)


def motion_error(p, after, t, values, active):
    """First-order box tracking error using only current measured velocities.

    Both twists are in world axes at the box centre. Express their difference
    in the current reference axes, as for dp and log(R_ref^T R) in BoxTargets.
    This linearization does not predict a future pose or read another frame.
    """
    delta = after[..., 7:13] - p.c.box[t, 7:13]
    v, w = (delta.unflatten(-1, (2, 3)) @ p.rot[t]).unbind(-2)
    rate = torch.cat((v / 0.05, w / 0.2), -1)
    lead = RECIPE["lead_steps"] * DT * active[..., 1:].any(-1, keepdim=True)
    box = values[..., 0, :] + lead * rate
    return torch.cat((box.unsqueeze(-2), values[..., 1:, :]), -2)


@torch.no_grad()
def grip_history(active, touch, failed, history=None):
    """Check each scene before combining opposite roles or pooling by frame.

    A single intermittent force reading may be missing. On a reset, erase
    both observations; the new episode must establish its own grasp.
    """
    required = active[..., 1:]
    grasp = required.any(-1)
    held = (touch[..., 1:] | ~required).all(-1)
    ok = failed < 0.5
    recent = torch.cat(
        (
            torch.stack((ok, ok & held & grasp), dim=-1),
            ok[..., None] & required & touch[..., 1:],
        ),
        -1,
    )
    if history is None:
        history = recent.new_zeros(2, *recent.shape[1:])
    seq = torch.cat((history, recent), 0)
    prior, last = seq[:-2], seq[1:-1]
    stable = (
        last[..., 0] & prior[..., 0] & (last[..., 1] | prior[..., 1]) & held
    )
    # Each role must still support the box. An individual hand can supply
    # valid force information even if the peer's other hand is slipping.
    supporting = (required & touch[..., 1:]).unflatten(-1, (-1, 2)).any(-1)
    consistent = (
        recent[..., 2:]
        & (last[..., 2:] | prior[..., 2:])
        & (last[..., 0] & prior[..., 0] & supporting.all(-1))[..., None]
    )
    return (~grasp | stable, consistent), seq[-2:].clone()


@torch.no_grad()
def accumulate(
    bank,
    t,
    values,
    active,
    touch,
    survival,
    failed,
    *,
    stable=None,
    force=None,
    tracking=None,
):
    """Pool evidence by the reference frame at the end of each step."""
    cost = values.norm(dim=-1)
    live = survival[..., None] * active
    failure = failed[..., None] >= 0.5
    if tracking is None:
        tracking = cost[..., :1] <= 1.5
    # All thresholds are in BoxTargets units. A fallen robot with one hand
    # near its goal cannot teach a positive. Ordinary ends aren't falls.
    if stable is None:
        stable, _ = grip_history(active, touch, failed)
    stable, consistent = stable
    good = (
        (cost <= 1.5)
        & (cost[..., :1] <= 1.5)
        & tracking
        & touch
        & ~failure
        & stable[..., None]
    )
    # Do not push a hand away from a successful alternative grasp merely
    # because its thumb link does not coincide with the projected target.
    bad = (cost >= 2.0) | ((~touch | failure) & (cost > 1.0))
    bad[..., 1:] &= ~touch[..., 1:] | failure
    pos, neg = live * good, live * bad
    # Box pose evidence and proximity to a particular thumb position are
    # independent. Never assign a force to the shared box channel.
    if force is None:
        force = torch.zeros_like(cost[..., 1:])
    pressure = F.pad(force, (1, 0))
    reliable = consistent & tracking & (cost[..., :1] <= 1.5) & ~failure
    mass = F.pad(live[..., 1:] * reliable * (force > 0), (1, 0))
    # Average lengths before pooling roles. Opposite signed offsets must
    # not cancel, and tangential drift is independent of this distance.
    radius = values[..., :3].norm(dim=-1)
    data = torch.cat(
        (
            torch.stack((live, live * cost, pos, pos * cost), -1),
            values * pos[..., None],
            neg[..., None],
            values * (neg / cost.clamp_min(1.0))[..., None],
            torch.stack(
                (mass * radius, mass, mass * pressure, live * pressure), -1
            ),
        ),
        -1,
    )
    if values.size(-2) == 5:
        # The two G1s vote for L/R independently, never duplicate the box.
        data = torch.cat(
            (data[..., :1, :], data[..., 1:3, :] + data[..., 3:, :]), -2
        )
    bank.index_add_(0, t.flatten(), data.flatten(0, 1))


def teachers(packet, own):
    """Keep the two sources separate so rollout volume cannot swamp PhysX."""
    (
        total,
        _,
        pos,
        score,
        goal,
        neg,
        direction,
        radius,
        mass,
        strength,
        force,
    ) = packet.split(FIELDS, -1)
    score = score / pos.clamp_min(1e-6)
    goal = goal / pos.clamp_min(1e-6)
    direction = direction / neg.clamp_min(1e-6)
    # Only accept positive donors at least as good as our local phase mean
    # if that phase was observed. A weak policy can still teach a local skill.
    count, cost = own[..., :1], own[..., 1:2]
    better = (count == 0) | (score * count <= cost)

    def weights(mass):
        # Reduce trust when an imagined event is more frequent than in actual
        # experience at this frame. With no real coverage use the half weight.
        real, model = (mass / total.clamp_min(1e-6)).unbind(0)
        excess = (model - real).clamp(0, 1) * (total[PHYSX] > 0)
        mix = torch.stack(
            (torch.ones_like(real), RECIPE["imagined_weight"] * (1 - excess))
        )
        mix = mix * (mass > 0)
        return mix / mix.sum(0).clamp_min(1)

    stable = weights(mass)
    radius = radius / mass.clamp_min(1e-6)
    strength = strength / mass.clamp_min(1e-6)
    # Compare all transitions on both sides. A few strong contacts must
    # not make a mostly unsupported hand a teacher for a stable grasp.
    average = force / total.clamp_min(1e-6)
    observed = total[PHYSX] > 0
    remote = torch.where(observed, average[PHYSX], average)
    advantage = remote - own[..., -1:] / count.clamp_min(1e-6)
    stronger = torch.where(count == 0, 1.0, advantage.clamp(0, 1))
    return torch.cat(
        (
            weights(pos) * better,
            score,
            goal,
            weights(neg),
            direction,
            stable,
            radius,
            stable * stronger,
            strength,
        ),
        -1,
    )


def force_deficit(force, active, peer):
    """Correct weak hands only while a stronger peer has a stable grasp."""
    weight, target = peer[..., 1:, -2:].unbind(-1)
    margin = RECIPE["tolerance_n"] / RECIPE["saturation_n"]
    gap = (target - force - margin).relu()
    return (weight * gap.square() * active[..., 1:]).mean(-1)


@torch.no_grad()
def weak_hands(values, touch):
    sliding = values[..., 1:, 3:].norm(dim=-1) > 1.0
    return ~touch[..., 1:] | sliding


def grip_excess(values, active, touch, peer):
    """Draw only loose hands back inside the peer's stable range."""
    weight, target = peer[..., 1:, -4:-2].unbind(-1)
    radius = values[..., 1:, :3].norm(dim=-1)
    gap = (radius - target - RECIPE["radius_slack"]).relu()
    loss = F.smooth_l1_loss(gap, torch.zeros_like(gap), reduction="none")
    adjust = active[..., 1:] & weak_hands(values, touch)
    return (weight * loss * adjust).mean(-1)


def height_jacobian(p):
    """World vertical displacement of each box anchor per unit pose error.

    For a local box anchor r and world up expressed in reference axes u,
    u·(dp + dtheta × r) = u·dp + (r × u)·dtheta. Pose channels in the
    existing exchange packet are measured in units of 5 cm and 0.2 rad.
    """
    local = p.target[:, None] * p.role[None, :, None]
    anchors = local.flatten(1, 2)
    up = p.rot[:, None, 2, :].expand_as(anchors)
    return torch.cat((0.05 * up, 0.2 * torch.linalg.cross(anchors, up)), -1)


def height_deficit(jacobian, projected, active, peer):
    """Match stable donor motion at the recipient's own grip locations."""
    box = projected[..., 0, :]
    confidence, score = peer[..., 0, :2].unbind(-1)
    better = score + 0.05 < box.detach().norm(dim=-1)
    donor = peer[..., 0, 2:8]
    # The same recipient geometry maps both poses. A solo hand position
    # or short-box lever arm never becomes the goal of the paired actor.
    desired = (jacobian * donor.unsqueeze(-2)).sum(-1).clamp_max(0)
    actual = (jacobian * box.unsqueeze(-2)).sum(-1)
    gap = (desired - actual - RECIPE["height_slack_m"]).relu() / 0.05
    loss = F.smooth_l1_loss(gap, torch.zeros_like(gap), reduction="none")
    return confidence * better * (loss * active[..., 1:]).mean(-1)


@torch.no_grad()
def correction_mask(values, active, touch):
    """Allow a different grasp while the box tracks and the hand holds.

    A marker may be far from the demonstration even with a stable grip.
    Keep teaching the box and any hand losing contact or sliding, without
    asking the opposite hand to undo its successful support.
    """
    tracking = values[..., :1, :].norm(dim=-1) <= 1.5
    adjust = weak_hands(values, touch) | ~tracking
    return torch.cat((active[..., :1], active[..., 1:] & adjust), -1)


def penalties(values, active, peer):
    """Attract to better targets. Suppress only matching bad directions."""
    positive, score, goal, negative, direction = peer[..., :15].split(
        (1, 1, 6, 1, 6), -1
    )
    mask = active[..., None]
    own = values.detach().norm(dim=-1, keepdim=True)
    pos = positive * mask * (score + 0.05 < own)
    distance = (values - goal).norm(dim=-1)
    # A bounded slope, zero at the goal or past it. Opposite mistakes cancel
    # rather than making the policy flee an average error close to zero.
    aligned = (values * direction).sum(-1).relu()
    zero = torch.zeros_like(distance)
    return (
        F.smooth_l1_loss(distance, zero, reduction="none") * pos.squeeze(-1),
        F.smooth_l1_loss(aligned, zero, reduction="none")
        * (negative * mask).squeeze(-1),
    )


class Transfer:
    def __init__(self, clip):
        self.c = clip
        self.p = BoxTargets(clip)
        self.height = height_jacobian(self.p) if clip.agents == 2 else None
        self.bank = clip.q.new_zeros(2, LENGTH, 3, sum(FIELDS))
        self.calls = self.considered = 0
        self.physx_steps = self.imagined_steps = 0
        self.metrics = clip.q.new_zeros(14, dtype=torch.float64)
        self.reset()

    def reset(self):
        self.pending = 0
        self.bank.zero_()
        self.peer = None
        self.grip_history = None

    def state_dict(self):
        return dict(
            recipe=RECIPE,
            calls=self.calls,
            physx_steps=self.physx_steps,
            imagined_steps=self.imagined_steps,
            considered=self.considered,
            metrics=self.metrics.cpu().clone(),
        )

    def load_state_dict(self, x):
        if x["recipe"] != RECIPE:
            raise ValueError("Incompatible contact transfer checkpoint")
        for k in ("calls", "physx_steps", "imagined_steps", "considered"):
            setattr(self, k, x[k])
        self.metrics.copy_(x["metrics"])
        self.reset()

    @torch.no_grad()
    def observe(self, tr):
        width = self.c.states.size(-1)
        t = tr["f"][None] + 1
        start = tr["s"][:, :width]
        after = tr["s1"][None, :, :width]
        values, active, touch = self.p.transitions(start, after, t)
        stable, recent = grip_history(
            active, touch, tr["term"][None], self.grip_history
        )
        # A normal clip end resets the simulator too, but is not a failure.
        boundary = (
            tr["done"] if "done" in tr else tr["term"] | (t[0] == LENGTH - 1)
        )
        self.grip_history = recent & ~boundary[None, :, None]
        accumulate(
            self.bank[PHYSX],
            t,
            motion_error(self.p, after, t, values, active),
            active,
            touch,
            after.new_ones(t.shape),
            tr["term"][None],
            stable=stable,
            force=hand_strength(after),
            tracking=values[..., :1, :].norm(dim=-1) <= 1.5,
        )
        self.physx_steps += t.numel()
        self.pending += 1
        if self.pending < WINDOW:
            return
        # Both ranks call Gloo only on the physical clock, even at warmup.
        other = exchange(self.bank).detach()
        self.peer = teachers(other, self.bank[PHYSX])
        if self.c.agents == 2:
            self.peer = torch.cat((self.peer, self.peer[:, :, 1:]), 2)
        _, _, pos, _, _, neg, _, _, mass, _, _ = other.split(FIELDS, -1)
        self.metrics[0] += ((pos + neg + mass) > 0).any((0, 2)).sum()
        self.bank.zero_()
        self.pending = 0
        self.calls += 1

    def __call__(self, start, states, frame, survival, done):
        # Native SuperMimic already supplies a complete, time-major rollout.
        # Publish detached statistics even on the first update after a reset.
        after = states[0].unflatten(0, survival.shape)
        t = (
            frame[None]
            + torch.arange(1, len(after) + 1, device=frame.device)[:, None]
        )
        values, active, touch = self.p.transitions(start[0], after, t)
        projected = motion_error(self.p, after, t, values, active)
        force = hand_strength(after)
        accumulate(
            self.bank[IMAGINED],
            t,
            projected,
            active,
            touch,
            survival,
            done,
            force=force,
            tracking=values.detach()[..., :1, :].norm(dim=-1) <= 1.5,
        )
        self.imagined_steps += t.numel()
        if self.peer is None:
            return survival.new_zeros(len(frame))
        self.considered += len(frame)
        mask = correction_mask(values, active, touch)
        peer = self.peer[:, t]
        pos, neg = penalties(projected, mask, peer)
        pressure = force_deficit(force, active, peer)
        excess = grip_excess(values, active, touch, peer)
        # Align box motion most strongly during the reference grasp, even
        # when the receiver has lost contact. A second G1 adds no weight.
        grasp = active[..., 1:].any(-1)
        box_gain = 1.0 + (RECIPE["held_box_gain"] - 1.0) * grasp

        def reduce(x):
            # The coefficients are per rollout, not per frame. Keep the full
            # horizon denominator even after failure, and count the box once.
            loss = x[..., 0] * box_gain + x[..., 1:].mean(-1)
            return (loss * survival).mean(1)

        pos = reduce(pos) * RECIPE["positive"]
        pressure = (pressure * survival).mean(1) * RECIPE["grip"]
        excess = (excess * survival).mean(1) * RECIPE["radius"]
        pos = pos + pressure + excess
        if self.height is not None:
            lag = height_deficit(self.height[t], projected, active, peer)
            lag = (lag * survival).mean(1) * RECIPE["paired_height"]
            pos = pos + lag
            with torch.no_grad():
                self.metrics[12] += (lag > 0).any(0).sum()
                self.metrics[13] += lag.sum()
        neg = reduce(neg) * RECIPE["negative"]
        with torch.no_grad():
            used = (pos + neg) > 0
            self.metrics[1] += used.any(0).sum()
            self.metrics[2:4] += used.sum(1)
            self.metrics[4] += (pos > 0).any(0).sum()
            self.metrics[5] += (neg > 0).any(0).sum()
            self.metrics[6] += pos.sum()
            self.metrics[7] += neg.sum()
            self.metrics[8] += (pressure > 0).any(0).sum()
            self.metrics[9] += pressure.sum()
            self.metrics[10] += (excess > 0).any(0).sum()
            self.metrics[11] += excess.sum()
        return (pos + neg).sum(0)

    def summary(self):
        a = self.metrics.tolist()
        return dict(
            version=RECIPE["version"],
            exchanges=self.calls,
            qualified_peer_frames=int(a[0]),
            considered=self.considered,
            physx_steps=self.physx_steps,
            imagined_steps=self.imagined_steps,
            used=int(a[1]),
            physx_used=int(a[2]),
            imagined_used=int(a[3]),
            positive_used=int(a[4]),
            negative_used=int(a[5]),
            positive_loss=a[6] / max(self.considered, 1),
            negative_loss=a[7] / max(self.considered, 1),
            grip_used=int(a[8]),
            grip_loss=a[9] / max(self.considered, 1),
            radius_used=int(a[10]),
            radius_loss=a[11] / max(self.considered, 1),
            height_used=int(a[12]),
            height_loss=a[13] / max(self.considered, 1),
        )
