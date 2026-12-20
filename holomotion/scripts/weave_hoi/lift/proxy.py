"""Exchange frame-aligned measurements, never actions or gradients."""

from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn.functional as F

from holomotion.scripts.weave_hoi.lift.dynamics import contact, points, rows
from holomotion.scripts.weave_hoi.lift.reference import LENGTH, WINDOW
from holomotion.src.env.reference_tracking.rotations import (
    quat_to_mat,
    so3_exp,
    so3_log,
)

FEATURES = 14
SAMPLES = 4096


def axes(c):
    return torch.stack((c.sign, c.sign, torch.ones_like(c.sign)), -1)


def encode(c, s, t):
    """Observed per-end errors relative to the feasible clip, in box axes.

    The two ends share one rotation. Retain both the common translation
    and the differential displacement due to pitch/yaw when converting.
    """
    r = rows(s)
    rotation = quat_to_mat(s[..., 3:7])
    ref = quat_to_mat(c.box[t, 3:7])
    delta = ref.transpose(-2, -1) @ rotation
    ends = (
        s[..., None, :3]
        + c.offset * c.sign[:, None] * rotation[..., None, :, 0]
    )
    dp = (ends - c.proxy[t]) @ ref
    dw = so3_log(delta)[..., None, :].expand_as(dp)
    local = (points(r)[..., :12, :] - ends[..., None, :]) @ rotation.unsqueeze(
        -3
    )
    goal = (
        c.points[t][..., :12, :] - c.proxy[t][..., None, :]
    ) @ ref.unsqueeze(-3)
    gap = (local - goal).unflatten(-2, (2, 6)).mean(-2) * axes(c)[:, None, :]
    return torch.cat((dp, dw, gap.flatten(-2), contact(r).float()), -1)


def fuse(c, x):
    """Recover one rigid pose and pool hands by support quality."""
    if c.agents == 1:
        return x.squeeze(-2)
    center = x[..., :3].mean(-2)
    rotation = x[..., 0, 3:6]
    # The common pose comes from one measured object. Neither end can
    # independently propose a contradictory rotation or a second box.
    hands = x[..., 6:12].unflatten(-1, (2, 3))
    touch = x[..., 12:]
    quality = 2 * touch - hands.norm(dim=-1) / 0.04
    weights = quality.softmax(-2)
    pooled = (hands * weights[..., None]).sum(-3).flatten(-2)
    contacts = (touch * weights).sum(-2)
    return torch.cat((center, rotation, pooled, contacts), -1)


def project(c, fused):
    rot = fused[..., 3:6]
    axis = so3_exp(rot)[..., :, 0]
    residual = axis - torch.tensor([1.0, 0.0, 0.0], device=axis.device)
    dp = (
        fused[..., None, :3]
        + residual[..., None, :] * c.sign[:, None] * c.offset
    )
    return torch.cat((dp, fused[..., None, 3:].expand(*dp.shape[:-1], 11)), -1)


def canonical(c, x):
    sign = axes(c)
    return torch.cat(
        (
            x[..., :3] * sign / 0.05,
            x[..., 3:6] * sign / 0.2,
            x[..., 6:12] / 0.05,
            x[..., 12:],
        ),
        -1,
    )


def connect(path, agents):
    dist.init_process_group(
        "gloo",
        init_method=path.resolve().as_uri(),
        rank=agents - 1,
        world_size=2,
        timeout=timedelta(minutes=20),
    )


def exchange(packet):
    # CPU rendezvous deliberately isolates the tasks' CUDA contexts.
    send = packet.detach().contiguous().cpu()
    recv = [torch.empty_like(send) for _ in range(2)]
    dist.all_gather(recv, send)
    return recv[1 - dist.get_rank()].to(packet.device)


def packet_for(t, x, cost):
    """At most one high-quality, physically uninterrupted window per start."""
    best = cost.new_full((LENGTH,), torch.inf)
    best.scatter_reduce_(0, t, cost, reduce="amin")
    idx = torch.arange(len(t), device=t.device)
    pick = t.new_full((LENGTH,), len(t))
    pick.scatter_reduce_(
        0, t, torch.where(cost == best[t], idx, len(t)), reduce="amin"
    )
    return torch.cat(
        (best[:, None], x[pick.clamp_max(len(t) - 1)].flatten(1)), 1
    )


@torch.no_grad()
def supervise(c, batch, joint):
    s, t, done = batch["s"], batch["t"], batch["done"]
    x = encode(c, s, t)
    fused = fuse(c, x)
    valid = ~done.unfold(0, WINDOW, 1).any(-1)
    err = x[..., :3].norm(dim=-1) / 0.05 + x[..., 3:6].norm(dim=-1) / 0.2
    err += x[..., 6:12].norm(dim=-1) / 0.08
    expected = (c.contacts[t] > 0).unflatten(-1, (2, 6)).any(-1)
    err += 2 * (expected.unsqueeze(-2).float() - x[..., 12:]).abs().mean(-1)
    cost = err.mean(-1).unfold(0, WINDOW, 1).mean(-1)
    cost = cost.masked_fill(~valid, torch.inf).flatten()
    start = t[: valid.shape[0]].flatten()
    samples = fused.unfold(0, WINDOW, 1).transpose(-1, -2).flatten(0, 1)
    own = packet_for(start, samples, cost)
    other = exchange(own) if joint else own
    ok = cost.isfinite()
    if not ok.any():
        return None
    ix = torch.multinomial(ok.float(), SAMPLES, replacement=True)
    frame = start[ix]
    local = own[frame]
    peer = other[frame]
    base = samples[ix, 0]
    proposal = peer[:, 1:].reshape(-1, WINDOW, FEATURES)
    match = (proposal[:, 0, :3] - base[:, :3]).norm(dim=-1) < 0.06
    match &= (proposal[:, 0, 3:6] - base[:, 3:6]).norm(dim=-1) < 0.25
    match &= (proposal[:, 0, 6:12] - base[:, 6:12]).norm(dim=-1) < 0.1
    eligible = match & (peer[:, 0] < 3.0) & (peer[:, 0] <= cost[ix] + 0.15)
    eligible &= (torch.arange(SAMPLES, device=s.device) % 4 == 0) & joint
    source = torch.where(eligible[:, None], peer, local)
    label = source[:, 1:].reshape(-1, WINDOW, FEATURES).clone()
    # Align the donor's initial pose, then follow its measured changes.
    offset = base[:, :12] - label[:, 0, :12]
    label[:, :, :12] += offset[:, None]
    target = canonical(c, project(c, label)).transpose(1, 2).contiguous()
    obs = batch["obs"].flatten(0, 1)[ix]
    return obs, target, eligible.float().mean()


def plan_loss(pred, target):
    return F.smooth_l1_loss(
        pred[..., :12], target[..., :12]
    ) + F.binary_cross_entropy_with_logits(pred[..., 12:], target[..., 12:])
