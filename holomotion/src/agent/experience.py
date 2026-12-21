"""Frame-aligned sufficient statistics. No pooling over robots or hands."""

import torch
from torch.nn import functional as F

from holomotion.scripts.weave_hoi.lift.dynamics import contact, rows
from holomotion.scripts.weave_hoi.lift.patches import BoxTargets
from holomotion.scripts.weave_hoi.lift.transfer import (
    grip_history,
    hand_strength,
    motion_error,
)
from holomotion.src.agent.policy import (
    LANES,
    ORIGINS,
    PHASES,
    SIGNS,
    SOURCES,
    available,
    group_id,
)

# Count, positive count, negative count, 15 positive targets, 6 bad directions,
# nine diagnostics and number of valid consecutive contact pairs.
SHAPE = (2, 2, 380, 5, 34)


def origin(frame, ep_step):
    # Pre-grasp starts still include random reset phases.
    return ((frame.long() - ep_step.long()) > 120).long()


def transition(p, start, after, t):
    values, active, touch = p.transitions(start, after, t)
    projected = motion_error(p, after, t, values, active)
    strength = F.pad(hand_strength(after), (1, 0))
    # Use exactly the V9 lead term for the velocity channel. Pose and velocity
    # remain separately controllable; the contact surrogate is continuous.
    rate = projected - values
    rad = values[..., :3].norm(dim=-1)
    continuous = (strength * 5).clamp(max=1)
    feats = torch.cat(
        (values, rate, torch.stack((continuous, strength, rad), -1)), -1
    )
    pos = values[..., 0, :3].norm(dim=-1) * 5
    angle = values[..., 0, 3:].norm(dim=-1) * (0.2 * 180 / 3.141592653589793)
    lag = (p.c.box[t, 2] - after[..., 2]) * 100
    metrics = torch.stack((lag, pos, angle), -1)
    prev = contact(rows(start)).flatten(-2)
    before = torch.cat((prev[None], touch[:-1, ..., 1:]), 0)
    same = (p.normal[t] == p.normal[t - 1]).all(-1)
    supported = p.support[t] & p.support[t - 1] & same
    consecutive = F.pad(
        before & touch[..., 1:] & supported.repeat(1, 1, p.c.agents), (1, 0)
    )
    return feats, projected, active, touch, metrics, consecutive


class ExperienceBank:
    def __init__(self, c, windows):
        self.p = BoxTargets(c)
        self.local = c.q.new_zeros(SHAPE)
        self.ring = c.q.new_zeros((windows, *SHAPE))
        self.cursor = 0
        self.history = None
        self.name = "solo" if c.agents == 1 else "co"

    @torch.no_grad()
    def add(self, src, frame, age, t, transition, survival, failed, done=None):
        feat, error, active, touch, metrics, consecutive = transition
        fail = failed >= 0.5
        stable, recent = grip_history(
            active, touch, failed, self.history if src == 0 else None
        )
        if src == 0:
            self.history = recent & (~done)[None, :, None]
        # Independent local support can be useful even if another role slipped.
        # Hand quality never requires four contacts. Keep stable grips whose
        # projected thumb is far from a point contact (the V9 radius channel).
        tracking = (feat[..., 0, :6].norm(dim=-1) <= 1.5) & ~fail
        good = torch.cat(
            (
                (tracking & (error[..., 0, :].norm(dim=-1) <= 1.5))[..., None],
                tracking[..., None] & consecutive[..., 1:] & touch[..., 1:],
            ),
            -1,
        )
        bad = (error.norm(dim=-1) >= 2) | (
            (fail[..., None] | ~touch) & (error.norm(dim=-1) > 1)
        )
        bad[..., 1:] &= ~touch[..., 1:] | fail[..., None]
        live = survival[..., None] * active
        pos = live * good
        neg = live * bad
        lag, cm, deg = metrics.unbind(-1)

        def all_lanes(x):
            return x[..., None].expand_as(live)

        quality = torch.stack(
            (
                all_lanes(cm),
                all_lanes(deg),
                all_lanes(lag),
                touch,
                torch.cat((stable[0][..., None], stable[1]), -1),
                feat[..., 3:6].norm(dim=-1) * 20 * consecutive,
                feat[..., 14] * 2,
                all_lanes(fail),
                feat[..., 13] * 5,
                consecutive,
            ),
            -1,
        )
        data = torch.cat(
            (
                torch.stack((live, pos, neg), -1),
                feat * pos[..., None],
                F.normalize(error, dim=-1, eps=1.0) * neg[..., None],
                quality * live[..., None],
            ),
            -1,
        )
        # Preserve local roles and exact frame indices.
        key = origin(frame, age)[None] * 380 + t
        target = self.local[src].view(-1, 5, 34)
        target[:, : data.shape[-2]].index_add_(
            0, key.long().flatten(), data.flatten(0, 1)
        )

    def rotate(self):
        self.ring[self.cursor].copy_(self.local)
        self.cursor = (self.cursor + 1) % len(self.ring)
        self.local.zero_()
        return self.ring.sum(0)

    def state(self):
        return dict(
            local=self.local.cpu(), ring=self.ring.cpu(), cursor=self.cursor
        )

    def restore(self, x):
        self.cursor = x["cursor"]
        self.local.copy_(x["local"])
        self.ring.copy_(x["ring"])
        self.history = (
            None  # Physical episodes always restart at checkpoint load.
        )


def catalogue(packet, donor):
    """Return stratum summaries and sign-specific eligible mass."""
    import numpy as np

    result = {}
    for phase, (a, b) in PHASES.items():
        view = packet[:, :, a : b + 1]
        totals = view.sum(2)
        for si, s in enumerate(SOURCES):
            for oi, o in enumerate(ORIGINS):
                for li, lane in enumerate(LANES[donor]):
                    x = totals[si, oi, li]
                    if x[0] <= 0:
                        continue

                    def avg(i, values=x):
                        return round(float(values[i] / values[0]), 5)

                    is_hand = li > 0
                    for ki, sign in enumerate(SIGNS, 1):
                        if x[ki] <= 0:
                            continue
                        by_frame = view[si, oi, :, li, ki]
                        frames = (np.flatnonzero(by_frame > 0) + a).tolist()
                        top = int(by_frame.argmax())
                        peak = view[si, oi, top, li]
                        key = group_id(donor, s, o, phase, lane, sign)
                        result[key] = dict(
                            donor=donor,
                            source=s,
                            origin=o,
                            phase=phase,
                            lane=lane,
                            sign=sign,
                            skills=list(available(lane, sign)),
                            frames=frames,
                            mass=round(float(x[ki]), 4),
                            population=round(float(x[0]), 4),
                            peak_frame=top + a,
                            peak_mass=round(float(peak[ki]), 4),
                            peak_vector=(
                                peak[3:18] if ki == 1 else peak[18:24]
                            )
                            .astype(float)
                            .__truediv__(peak[ki])
                            .round(4)
                            .tolist(),
                            box_cm=avg(24),
                            rotation_deg=avg(25),
                            lag_cm=avg(26),
                            failure_frequency=avg(31),
                            contact=avg(27) if is_hand else None,
                            stable=avg(28),
                            slip_mm=round(float(x[29] / x[33]), 5)
                            if is_hand and x[33] > 0
                            else None,
                            hand_offset_cm=avg(30) if is_hand else None,
                            grip_n=avg(32) if is_hand else None,
                            frame_coverage=round(len(frames) / (b - a + 1), 3),
                            physical_mass=round(
                                float(totals[0, oi, li, ki]), 3
                            ),
                        )
    return result
