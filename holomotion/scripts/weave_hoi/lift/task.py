"""Full motion tracking. Shared observations, rewards and failures."""

import torch

from holomotion.scripts.weave_hoi.inputs import PREVIEW
from holomotion.scripts.weave_hoi.lift.dynamics import contact, points, rows
from holomotion.scripts.weave_hoi.lift.reference import LENGTH
from holomotion.scripts.weave_hoi.lift.weave_rewards import WeaveRewards
from holomotion.src.env.reference_tracking.rotations import quat_to_mat


def matrix(state):
    return quat_to_mat(state[..., 3:7])


def pose_error(s, ref):
    return torch.cat(
        (
            (s[..., :3] - ref[..., :3]) * 8,
            (matrix(s) - matrix(ref)).flatten(-2) * 2,
            (s[..., 7:13] - ref[..., 7:13]) * 0.3,
        ),
        -1,
    )


class Task:
    def __init__(self, c):
        self.c = c
        self.rewards = WeaveRewards(c)
        t = torch.arange(LENGTH, device=c.device)
        preview = []
        for dt in (1, *PREVIEW):
            f = (t + dt).clamp_max(LENGTH - 1)
            box = torch.cat(
                (
                    (c.box[f, :3] - c.box[t, :3]) * 4,
                    c.box[f, 3:7],
                    c.contacts[f].unflatten(-1, (2, 6)).amax(-1),
                ),
                dim=-1,
            )
            preview.append(
                torch.cat(
                    (c.command[f], box[:, None].expand(-1, c.agents, -1)), -1
                )
            )
        self.preview = torch.cat(preview, -1)
        self.obs_dim = self.observe(c.states[:1], t[:1], c.command[:1]).shape[
            -1
        ]

    def observe(self, s, t, prev, *, raw_action=False):
        c = self.c
        r = rows(s)
        ob = pose_error(s, c.box[t])
        # Each actor sees only its own body, shared object, reference and role.
        shared = torch.cat((ob, t[:, None].float() / LENGTH), -1)[
            :, None
        ].expand(-1, c.agents, -1)
        obs = torch.cat(
            (
                shared,
                pose_error(r, c.root[t]),
                (r[..., 13:66] - c.q[t]) * 4,
                (r[..., 66:119] - c.qd[t]) * 0.15,
                (r[..., 119:167] - c.points[t].flatten(-2)) * 8,
                r[..., 167:175],
                r[..., -12:].clamp(0.0, 5.0) / 5.0,
                prev if raw_action else (prev - c.command[t]) * 4,
                *(() if raw_action else (self.preview[t],)),
                c.sign[None, :, None].expand(len(s), -1, 1),
            ),
            dim=-1,
        )
        return obs if raw_action else obs.clamp(-8.0, 8.0)

    def failed(self, s, t, lost):
        c = self.c
        r = rows(s)
        zerr = (points(r)[..., 12:, 2] - c.points[t][..., 12:, 2]).abs()
        root = (r[..., :3] - c.root[t, :, :3]).norm(dim=-1) > 0.25
        tilt = (
            matrix(r)[..., 2, 2] - matrix(c.root[t])[..., 2, 2]
        ).abs() > 0.8
        obj = (s[:, :3] - c.box[t, :3]).norm(dim=-1) > 0.25
        tip = (matrix(s)[:, 2, 2] - matrix(c.box[t])[:, 2, 2]).abs() > 0.3
        missing = (c.contacts[t] > 0).any(-1, keepdim=True) & ~contact(r).any(
            -1
        )
        lost = (lost + 1) * missing
        flags = torch.stack(
            (
                root.any(-1),
                tilt.any(-1),
                zerr.flatten(1).amax(-1) > 0.25,
                obj,
                tip,
                (lost >= 10).any(-1),
            ),
            dim=-1,
        )
        return flags, lost

    def reward(self, s, t, a, prev, body=None):
        return self.rewards.total(self.rewards.terms(s, t, a, prev, body))
